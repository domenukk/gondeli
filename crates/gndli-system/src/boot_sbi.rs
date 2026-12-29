//! Minimal deterministic RISC-V SBI v0.2/v1.0 `ecall` handler for S-mode Linux boot.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::Address;
use gndli_emu::{CpuState, EmuExit, NondetSource, SoftMmu, SyscallHandler, SyscallKind};
use gndli_sleigh::IsaInfo;

/// Maximum captured SBI console bytes (`4 MiB`, matching `VirtioConsole`).
const MAX_SBI_CONSOLE: usize = 4 * 1024 * 1024;

/// Shared capture buffer used by [`RiscvSbiHandler`] for legacy SBI console / DBCN output.
pub type SbiConsoleLog = Arc<Mutex<Vec<u8>>>;

/// Minimal deterministic RISC-V SBI v0.2/v1.0 `ecall` handler for S-mode Linux boot.
///
/// Implements Base (`0x10`), Legacy console putchar (`0x01`), Legacy set_timer (`0x00`),
/// Legacy shutdown (`0x08`), `TIME` (`0x54494d45`), `DBCN` (`0x4442434e`), `SRST` (`0x53525354`),
/// `HSM` (`0x48534d`), and `RFNC` (`0x52464e43`).
#[derive(Clone, Debug)]
pub struct RiscvSbiHandler {
    console: SbiConsoleLog,
    uart_mmio_base: Option<u64>,
    timer_cmp: Arc<AtomicU64>,
}

impl RiscvSbiHandler {
    /// Construct a new SBI handler writing console output to `console`.
    #[must_use]
    pub fn new(console: SbiConsoleLog, uart_mmio_base: Option<u64>) -> Self {
        Self {
            console,
            uart_mmio_base,
            timer_cmp: Arc::new(AtomicU64::new(u64::MAX)),
        }
    }

    /// Share the `mtimecmp`-equivalent SBI timer comparator with the owning [`crate::Chip`].
    #[must_use]
    pub fn with_timer_cmp(mut self, timer_cmp: Arc<AtomicU64>) -> Self {
        self.timer_cmp = timer_cmp;
        self
    }

    fn emit_byte(&self, byte: u8) {
        let _base = self.uart_mmio_base;
        if let Ok(mut buf) = self.console.lock()
            && buf.len() < MAX_SBI_CONSOLE
        {
            buf.push(byte);
        }
    }
}

impl SyscallHandler for RiscvSbiHandler {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        _addr: Address,
        kind: SyscallKind,
        _nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        if !matches!(kind, SyscallKind::Ecall) {
            return Ok(None);
        }
        let eid = reg_u64(cpu, isa, "a7");
        let fid = reg_u64(cpu, isa, "a6");
        let a0 = reg_u64(cpu, isa, "a0");
        let a1 = reg_u64(cpu, isa, "a1");
        let (err, val, halt): (i64, u64, bool) = match eid {
            0x00 => {
                self.timer_cmp.store(a0, Ordering::Relaxed);
                clear_riscv_stip(mmu, isa);
                (0, 0, false)
            }
            0x01 => {
                self.emit_byte((a0 & 0xff) as u8);
                (0, 0, false)
            }
            0x02 => (-1, 0, false),
            0x08 => (0, 0, true),
            0x10 => match fid {
                0 => (0, 0x0100_0000, false), // SBI v1.0
                1 => (0, 0x474e_444c, false), // impl ID "GNDL"
                2 => (0, 1, false),
                3 => {
                    let supported = matches!(
                        a0,
                        0x10 | 0x00
                            | 0x01
                            | 0x08
                            | 0x5449_4d45
                            | 0x4442_434e
                            | 0x5352_5354
                            | 0x0048_534d
                            | 0x5246_4e43
                            | 0x0073_5049
                    );
                    (0, u64::from(supported), false)
                }
                4..=6 => (0, 0, false),
                _ => (-2, 0, false),
            },
            0x5449_4d45 => {
                self.timer_cmp.store(a0, Ordering::Relaxed);
                clear_riscv_stip(mmu, isa);
                (0, 0, false)
            }
            0x4442_434e => match fid {
                0 => {
                    let n = usize::try_from(a0).unwrap_or(4096).min(4096);
                    let mut tmp = vec![0u8; n];
                    if mmu
                        .read_phys_raw(Address::new(isa.default_space, a1), &mut tmp)
                        .is_ok()
                    {
                        for b in tmp {
                            self.emit_byte(b);
                        }
                        (0, n as u64, false)
                    } else {
                        (-3, 0, false)
                    }
                }
                2 => {
                    self.emit_byte((a0 & 0xff) as u8);
                    (0, 0, false)
                }
                _ => (-2, 0, false),
            },
            0x5352_5354 => (0, 0, true),
            0x0048_534d => match fid {
                2 => (0, if a0 == 0 { 0 } else { 1 }, false),
                _ => (-2, 0, false),
            },
            0x5246_4e43 | 0x0073_5049 => (0, 0, false),
            _ => (-2, 0, false),
        };
        let _r0 = cpu.set_reg(isa, "a0", u128::from(err as u64));
        let _r1 = cpu.set_reg(isa, "a1", u128::from(val));
        if halt {
            cpu.halted = true;
            return Err(EmuExit::Halted);
        }
        Ok(None)
    }
}

fn clear_riscv_stip(mmu: &mut SoftMmu, isa: &IsaInfo) {
    if let Some(sp) = isa
        .spaces
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr"))
        .map(|s| s.id)
    {
        let mut sip_b = [0u8; 8];
        if mmu
            .read_phys_raw(Address::new(sp, 0x144 * 8), &mut sip_b)
            .is_ok()
        {
            let sip = u64::from_le_bytes(sip_b) & !(1 << 5);
            let _w = mmu.write_phys_raw(Address::new(sp, 0x144 * 8), &sip.to_le_bytes());
        }
    }
}

fn reg_u64(cpu: &CpuState, isa: &IsaInfo, name: &str) -> u64 {
    match cpu.get_reg(isa, name) {
        Ok(v) => v as u64,
        Err(_missing) => 0,
    }
}
