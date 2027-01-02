//! Supplemental privileged `CALLOTHER` handlers for full-system boot (`x86_64` I/O ports,
//! MSRs, descriptor-table/interrupt-flag stubs, and `AArch64` cache/hint/sysops).
//!
//! Invoked strictly after [`crate::PrivGuard`] validation in `SysUserOpHandler`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_emu::{EmuExit, SoftMmu, UserOpContext, UserOpOutcome, Value};
use gndli_sleigh::ExecutionFidelity;

use crate::a64_abort_iss::HCR_EL2_TGE;
use crate::mmu::{Aarch64Vmsa, PhysMem, TranslateRequest};
use crate::periph::GICV3_SPURIOUS_IRQ;
use crate::periph::gicv3::{VGIC_ICH_VTR_EL2, VGIC_NUM_LRS, VgicV3};
use crate::periph::pc_legacy::IoPortRouter;
use crate::trust::{AccessKind, SecurityState};

const MSR_FS_BASE: u32 = 0xc000_0100;
const MSR_GS_BASE: u32 = 0xc000_0101;
const MSR_KERNEL_GS_BASE: u32 = 0xc000_0102;
const MSR_TSC: u32 = 0x0000_0010;

pub(crate) const A64_DEFAULT_CNTFRQ_HZ: u64 = 100_000_000;
pub(crate) const HCR_EL2_VM: u64 = 1 << 0;
pub(crate) const HCR_EL2_IMO: u64 = 1 << 4;
const CURRENTEL_SHIFT: u32 = 2;
const CURRENTEL_MASK: u64 = 0x3;
const EXTRA_SYSREGS_CAP: usize = 4096;
const TCR_EPD1: u64 = 1 << 23;
const VTTBR_VMID_SHIFT: u32 = 48;

const PAR_FAULT_BIT: u64 = 1 << 0;
const PAR_FST_SHIFT: u32 = 1;
const PAR_FST_MASK: u64 = 0x3f;
const PAR_PTW_BIT: u64 = 1 << 8;
const PAR_STAGE2_BIT: u64 = 1 << 9;
const PAR_SH_SHIFT: u32 = 7;
const PAR_SH_MASK: u64 = 0x3;
const PAR_NS_BIT: u64 = 1 << 9;
const PAR_PA_MASK: u64 = 0x000f_ffff_ffff_f000;
const PAR_ATTR_SHIFT: u32 = 56;
const PAR_ATTR_DEFAULT_NORMAL_WB: u64 = 0xff;
const MAIR_BYTE_BITS: u32 = 8;
const MAIR_BYTE_MASK: u64 = 0xff;

const KEY_PAN: u32 = encode_a64_sysreg_key(3, 0, 4, 2, 3);
const KEY_UAO: u32 = encode_a64_sysreg_key(3, 0, 4, 2, 4);
const KEY_TCO: u32 = encode_a64_sysreg_key(3, 3, 4, 2, 7);
const PSTATE_PAN_SHIFT: u32 = 22;
const PSTATE_UAO_SHIFT: u32 = 23;
const PSTATE_TCO_SHIFT: u32 = 25;

/// Packed AArch64 system-register key for `CNTFRQ_EL0` (`S3_3_C14_C0_0`).
pub const A64_KEY_CNTFRQ_EL0: u32 = 0x0003_3e00;
const KEY_CNTFRQ_EL0: u32 = A64_KEY_CNTFRQ_EL0;
const KEY_CNTPCT_EL0: u32 = 0x0003_3e01;
const KEY_CNTVCT_EL0: u32 = 0x0003_3e02;
pub(crate) const KEY_CNTVOFF_EL2: u32 = 0x0003_4e03;
const KEY_ICC_PMR_EL1: u32 = 0x0003_0460;
pub(crate) const KEY_ICC_IAR0_EL1: u32 = 0x0003_0c80;
pub(crate) const KEY_ICC_EOIR0_EL1: u32 = 0x0003_0c81;
const KEY_ICC_DIR_EL1: u32 = 0x0003_0cb1;
const KEY_ICC_RPR_EL1: u32 = 0x0003_0cb3;
const KEY_ICC_IAR1_EL1: u32 = 0x0003_0cc0;
const KEY_ICC_EOIR1_EL1: u32 = 0x0003_0cc1;
const KEY_ICC_HPPIR1_EL1: u32 = 0x0003_0cc2;
const KEY_ICC_BPR1_EL1: u32 = 0x0003_0cc3;
const KEY_ICC_CTLR_EL1: u32 = 0x0003_0cc4;
const KEY_ICC_SRE_EL1: u32 = 0x0003_0cc5;
const KEY_ICC_IGRPEN1_EL1: u32 = 0x0003_0cc7;
const KEY_ICC_SRE_EL2: u32 = 0x0003_4c95;
const KEY_ICC_SRE_EL3: u32 = 0x0003_6cc5;
const ICC_SRE_DEFAULT: u64 = 0x7;
const ICC_CTLR_EOIMODE_BIT: u64 = 1 << 1;

const KEY_ICH_AP1R0_EL2: u32 = 0x0003_4c90;
const KEY_ICH_HCR_EL2: u32 = 0x0003_4cb0;
const KEY_ICH_VTR_EL2: u32 = 0x0003_4cb1;
const KEY_ICH_MISR_EL2: u32 = 0x0003_4cb2;
const KEY_ICH_EISR_EL2: u32 = 0x0003_4cb3;
const KEY_ICH_ELRSR_EL2: u32 = 0x0003_4cb5;
const KEY_ICH_VMCR_EL2: u32 = 0x0003_4cb7;
const KEY_ICH_LR0_EL2: u32 = 0x0003_4cc0;
const KEY_ICH_LR3_EL2: u32 = KEY_ICH_LR0_EL2 + (VGIC_NUM_LRS as u32) - 1;
const KEY_VGIC_DIRTY: u32 = 0xffff_a648;
const KEY_VGIC_DEACT_QUEUE: u32 = 0xffff_a649;
const KEY_VGIC_MAINT_ASSERTED: u32 = 0xffff_a64a;
const VGIC_DEACT_VALID_BIT: u64 = 0x8000;
const VGIC_DEACT_LANE_BITS: u32 = 16;
const VGIC_DEACT_PINTID_MASK: u64 = 0x03ff;

/// Read-only [`PhysMem`] adapter backed by `SoftMmu::read_phys_raw`.
pub(crate) struct ReadOnlySoftMmuPhys<'a> {
    pub(crate) mmu: &'a SoftMmu,
    pub(crate) space: AddressSpaceId,
}

impl PhysMem for ReadOnlySoftMmuPhys<'_> {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        self.mmu
            .read_phys_raw(Address::new(self.space, paddr), buf)
            .map_err(|e| e.to_string())
    }

    fn write_phys(&mut self, _paddr: u64, _data: &[u8]) -> Result<(), String> {
        Err("read-only physical memory walk".to_string())
    }
}

/// Snapshot of vGIC maintenance state drained from `extra_sysregs`.
pub(crate) struct VgicMaintSync {
    pub(crate) deact_pintids: [Option<u32>; VGIC_NUM_LRS],
    pub(crate) set_maint: Option<bool>,
}

/// Return `true` if `ctx.next_addr` has an `IRETQ` (`48 cf`) opcode within the next `48` bytes.
pub(crate) fn x86_has_nearby_iretq(ctx: &mut UserOpContext<'_>) -> bool {
    let mut peek = [0u8; 48];
    ctx.mmu.read_bytes(ctx.next_addr, &mut peek).is_ok()
        && peek.windows(2).any(|w| w == [0x48, 0xcf])
}

/// Attempt to handle an `x86_64` platform userop using `io_ports`.
///
/// Returns `Ok(Some(outcome))` if handled, `Ok(None)` to fall through to default dispatch.
pub(crate) fn try_handle_x86_sysop(
    name: &str,
    args: &[Value],
    out_size: Option<u8>,
    ctx: &mut UserOpContext<'_>,
    io_ports: &Arc<Mutex<IoPortRouter>>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    let out_len = out_size.unwrap_or(8);
    let lower = name.to_ascii_lowercase();
    if out_size == Some(8) && (lower == "cpuid" || lower.starts_with("cpuid_")) {
        let leaf = args
            .first()
            .map(|v| v.as_u64() as u32)
            .unwrap_or_else(|| read_reg_u32(ctx, "EAX"));
        let subleaf = read_reg_u32(ctx, "ECX");
        let packed = eval_x86_cpuid(leaf, subleaf);
        let space = ctx.isa.default_space;
        let rsp = match ctx.cpu.get_reg(ctx.isa, "RSP") {
            Ok(v) => v as u64,
            Err(_missing) => 0,
        };
        // Prefer low BDA scratch slot `0x0500`, falling back strictly below the 128-byte SysV red zone.
        let candidates = [0x0000_0500u64, rsp.wrapping_sub(256)];
        for &slot in &candidates {
            if slot >= 0x100
                && ctx
                    .mmu
                    .write_bytes(Address::new(space, slot), &packed)
                    .is_ok()
            {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                return Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                    slot, 8,
                )))));
            }
        }
    }
    match lower.as_str() {
        "in" => {
            let port = args.first().map_or(0, |v| v.as_u64() as u16);
            let sz = out_size.unwrap_or(1).clamp(1, 4);
            let mut router = io_ports
                .lock()
                .map_err(|_| EmuExit::HostTrap("io_ports mutex poisoned".to_string()))?;
            let val = router.port_in(port, sz);
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                u64::from(val),
                out_len,
            )))))
        }
        "out" => {
            let port = args.first().map_or(0, |v| v.as_u64() as u16);
            let val_arg = args.get(1);
            let val = val_arg.map_or(0, |v| v.as_u64() as u32);
            let sz = val_arg.map_or(1, |v| (v.bits() / 8) as u8).clamp(1, 4);
            let mut router = io_ports
                .lock()
                .map_err(|_| EmuExit::HostTrap("io_ports mutex poisoned".to_string()))?;
            router.port_out(port, sz, val);
            let halted = router.reset_requested;
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            if halted {
                ctx.cpu.halted = true;
                Ok(Some(UserOpOutcome::Exit(EmuExit::Halted)))
            } else {
                Ok(Some(UserOpOutcome::Continue(None)))
            }
        }
        "rdmsr" => {
            let msr = args
                .first()
                .map(|v| v.as_u64() as u32)
                .unwrap_or_else(|| read_reg_u32(ctx, "ECX"));
            let val = match msr {
                MSR_FS_BASE => ctx.cpu.seg_bases.fs_base,
                MSR_GS_BASE => ctx.cpu.seg_bases.gs_base,
                MSR_TSC => ctx.cpu.icount,
                _ => {
                    let router = io_ports
                        .lock()
                        .map_err(|_| EmuExit::HostTrap("io_ports mutex poisoned".to_string()))?;
                    router.rdmsr(msr)
                }
            };
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            if out_size.is_some() {
                Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                    val, out_len,
                )))))
            } else {
                let _lo = ctx.cpu.set_reg(ctx.isa, "RAX", u128::from(val as u32));
                let _hi = ctx.cpu.set_reg(ctx.isa, "RDX", u128::from(val >> 32));
                Ok(Some(UserOpOutcome::Continue(None)))
            }
        }
        "wrmsr" | "wrmsrns" => {
            let (msr, val) = if args.len() >= 2 {
                (args[0].as_u64() as u32, args[1].as_u64())
            } else {
                let ecx = read_reg_u32(ctx, "ECX");
                let eax = u64::from(read_reg_u32(ctx, "EAX"));
                let edx = u64::from(read_reg_u32(ctx, "EDX"));
                (ecx, eax | (edx << 32))
            };
            match msr {
                MSR_FS_BASE => ctx.cpu.seg_bases.fs_base = val,
                MSR_GS_BASE => ctx.cpu.seg_bases.gs_base = val,
                _ => {
                    let mut router = io_ports
                        .lock()
                        .map_err(|_| EmuExit::HostTrap("io_ports mutex poisoned".to_string()))?;
                    router.wrmsr(msr, val);
                }
            }
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(None)))
        }
        "swapgs" => {
            let mut router = io_ports
                .lock()
                .map_err(|_| EmuExit::HostTrap("io_ports mutex poisoned".to_string()))?;
            let kgs = router.rdmsr(MSR_KERNEL_GS_BASE);
            let cur = ctx.cpu.seg_bases.gs_base;
            ctx.cpu.seg_bases.gs_base = kgs;
            router.wrmsr(MSR_KERNEL_GS_BASE, cur);
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(None)))
        }
        "cli"
        | "sti"
        | "lgdt"
        | "lidt"
        | "lldt"
        | "ltr"
        | "clts"
        | "lmsw"
        | "wbinvd"
        | "invd"
        | "wbnoinvd"
        | "serialize"
        | "serializing_instruction"
        | "endbr64"
        | "endbr32"
        | "pause"
        | "clac"
        | "stac"
        | "fnsave"
        | "fninit"
        | "finit"
        | "fxsave"
        | "fxrstor"
        | "_fxrstor"
        | "_fxrstor64"
        | "xrstor"
        | "xrstor64"
        | "xrstors"
        | "xrstors64"
        | "xsave"
        | "xsave64"
        | "xsavec"
        | "xsavec64"
        | "xsaveopt"
        | "xsaveopt64"
        | "xsaves"
        | "xsaves64"
        | "fldenv"
        | "ffree"
        | "fastexitmediastate"
        | "clflush"
        | "clflushopt"
        | "cldemote"
        | "clzero"
        | "ibhf"
        | "monitor"
        | "monitorx"
        | "mwait"
        | "mwaitx"
        | "umonitor"
        | "umwait"
        | "tpause"
        | "lock"
        | "unlock"
        | "xacquire"
        | "xrelease"
        | "xsetbv"
        | "globaldescriptortableregister"
        | "interruptdescriptortableregister"
        | "localdescriptortableregister"
        | "taskregister" => {
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            if lower == "cli" {
                let _r = ctx.cpu.set_reg(ctx.isa, "IF", 0);
            } else if lower == "sti" {
                let _r = ctx.cpu.set_reg(ctx.isa, "IF", 1);
            } else if matches!(lower.as_str(), "lidt" | "interruptdescriptortableregister")
                && let Some(arg0) = args.first()
                && out_size.is_none()
            {
                // Ghidra `:LIDT m64` passes `[limit: u16, base_lo48: u48]` loaded from memory.
                // Sign-extending bit 47 reconstructs canonical 4-level x86_64 IDT bases.
                let raw = arg0.as_u64();
                let limit = raw as u16;
                let base = ((raw as i64) >> 16) as u64;
                if let Ok(mut router) = io_ports.lock() {
                    router.idtr_limit = limit;
                    router.idtr_base = base;
                }
            } else if matches!(lower.as_str(), "lgdt" | "globaldescriptortableregister")
                && let Some(arg0) = args.first()
                && out_size.is_none()
            {
                let base = ((arg0.as_u64() as i64) >> 16) as u64;
                if let Ok(mut router) = io_ports.lock() {
                    router.gdtr_base = base;
                }
            } else if matches!(lower.as_str(), "ltr" | "taskregister")
                && let Some(arg0) = args.first()
                && out_size.is_none()
            {
                let sel = arg0.as_u64() as u16;
                if let Ok(mut router) = io_ports.lock() {
                    router.tr_selector = sel;
                }
            }
            Ok(Some(UserOpOutcome::Continue(
                out_size.map(|sz| Value::from_u64(0, sz)),
            )))
        }
        "_fxsave" | "_fxsave64" => {
            if let Some(arg0) = args.first() {
                let addr = arg0.as_u64();
                let mut area = [0u8; 512];
                // FCW = 0x037f, MXCSR = 0x1f80, MXCSR_MASK = 0x0000_ffbf (architectural SSE2 reset).
                area[0..2].copy_from_slice(&0x037fu16.to_le_bytes());
                area[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
                area[28..32].copy_from_slice(&0x0000_ffbfu32.to_le_bytes());
                let space = ctx.isa.default_space;
                let _wr = ctx.mmu.write_bytes(Address::new(space, addr), &area);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(None)))
        }
        "xgetbv" => {
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(
                out_size.map(|sz| Value::from_u64(1, sz)),
            )))
        }
        "sgdt" | "sidt" | "sldt" | "str" | "smsw" | "lar" | "lsl" | "verr" | "verw" | "rdpmc"
        | "rdpkru" | "rdpkru_u32" | "wrpkru" | "segmentlimit" => {
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(
                out_size.map(|sz| Value::from_u64(0, sz)),
            )))
        }
        "rdfsbase" | "readfsbase" => {
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                ctx.cpu.seg_bases.fs_base,
                out_len,
            )))))
        }
        "rdgsbase" | "readgsbase" => {
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                ctx.cpu.seg_bases.gs_base,
                out_len,
            )))))
        }
        "wrfsbase" | "writefsbase" => {
            if let Some(v) = args.first() {
                ctx.cpu.seg_bases.fs_base = v.as_u64();
            }
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(None)))
        }
        "wrgsbase" | "writegsbase" => {
            if let Some(v) = args.first() {
                ctx.cpu.seg_bases.gs_base = v.as_u64();
            }
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            Ok(Some(UserOpOutcome::Continue(None)))
        }
        _ => Ok(None),
    }
}

/// Attempt to handle AArch64/ARM/RISC-V cache-maintenance, hint, and system-barrier userops.
pub(crate) fn try_handle_common_sysop(
    name: &str,
    args: &[Value],
    out_size: Option<u8>,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    if matches!(
        name,
        "UnkSytemRegRead" | "UnkSystemRegRead" | "SystemRegisterRead"
    ) {
        let key = pack_a64_sysreg_key(args);
        let val = read_a64_sysreg(key, ctx, extra_sysregs);
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
            val,
            out_size.unwrap_or(8),
        )))));
    }
    if matches!(
        name,
        "UnkSytemRegWrite" | "UnkSystemRegWrite" | "SystemRegisterWrite"
    ) {
        let key = pack_a64_sysreg_key(args);
        let val = args.get(5).or_else(|| args.last()).map_or(0, Value::as_u64);
        write_a64_sysreg(key, val, ctx, extra_sysregs);
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return Ok(Some(UserOpOutcome::Continue(None)));
    }
    if name == "DC_GZVA" || name == "DC_GVA" {
        if name == "DC_GZVA" {
            let raw_addr = args.first().map_or(0, Value::as_u64);
            let line_addr = raw_addr & !63;
            let zeros = [0u8; 64];
            ctx.mmu
                .write_bytes(Address::new(ctx.isa.default_space, line_addr), &zeros)
                .map_err(|f| f.into_emu_exit())?;
        }
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return Ok(Some(UserOpOutcome::Continue(None)));
    }
    if name.starts_with("DC_") && name != "DC_ZVA" {
        // Unified SoftMMU cache coherency: data cache clean/invalidate ops are behavioral no-ops.
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return Ok(Some(UserOpOutcome::Continue(None)));
    }
    if name.starts_with("IC_") && !matches!(name, "IC_IALLU" | "IC_IALLUIS" | "IC_IVAU") {
        ctx.fidelity.record(name, ExecutionFidelity::Architectural);
        return Ok(Some(UserOpOutcome::FlushIcache));
    }
    if name.starts_with("AT_") {
        let par = eval_a64_at(name, args.first().map_or(0, Value::as_u64), ctx);
        if ctx.isa.registers.by_name("par_el1").is_some() {
            let _w = ctx.cpu.set_reg(ctx.isa, "par_el1", u128::from(par));
        }
        ctx.fidelity.record(name, ExecutionFidelity::Architectural);
        return Ok(Some(UserOpOutcome::Continue(
            out_size.map(|sz| Value::from_u64(par, sz)),
        )));
    }
    if name.starts_with("SYS_")
        || name.starts_with("Hint")
        || name.starts_with("CFP_")
        || name.starts_with("DVP_")
        || name.starts_with("CPP_")
        || name.starts_with("BranchTarget")
        || matches!(
            name,
            "PrefetchMemory"
                | "ErrorSynchronizationBarrier"
                | "ProfilingSynchronizationBarrier"
                | "TraceSynchronizationBarrier"
                | "ConsumptionOfSpeculativeDataBarrier"
                | "PhysicalSpeculativeStoreBypassBarrier"
                | "SpeculativeStoreBypassBarrier"
                | "ClearBranchHistory"
                | "AArch64.ResetControlRegisters"
                | "SystemHintOp_BTI"
                | "SystemHintOp_CSDB"
                | "SystemHintOp_DGH"
                | "SystemHintOp_ESB"
                | "SystemHintOp_NOP"
                | "SystemHintOp_PSB"
                | "SystemHintOp_SB"
                | "SystemHintOp_SEVL"
                | "SystemHintOp_SEV"
                | "SystemHintOp_TSB"
                | "SystemHintOp_WFE"
                | "SystemHintOp_WFI"
                | "SystemHintOp_YIELD"
                | "AArch64.CheckSystemAccess"
                | "pause"
        )
    {
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return Ok(Some(UserOpOutcome::Continue(
            out_size.map(|sz| Value::from_u64(0, sz)),
        )));
    }
    Ok(None)
}

fn read_reg_u32(ctx: &UserOpContext<'_>, name: &str) -> u32 {
    match ctx.cpu.get_reg(ctx.isa, name) {
        Ok(v) => v as u32,
        Err(_missing) => 0,
    }
}

fn read_reg_u64(ctx: &UserOpContext<'_>, name: &str) -> u64 {
    match ctx.cpu.get_reg(ctx.isa, name) {
        Ok(v) => v as u64,
        Err(_missing) => 0,
    }
}

fn a64_current_el(ctx: &UserOpContext<'_>) -> u8 {
    if ctx.isa.registers.by_name("currentel").is_some() {
        ((read_reg_u64(ctx, "currentel") >> CURRENTEL_SHIFT) & CURRENTEL_MASK) as u8
    } else {
        1
    }
}

fn is_a64_vgic_guest_context(ctx: &UserOpContext<'_>) -> bool {
    if ctx.isa.arch != ArchId::Aarch64 || a64_current_el(ctx) != 1 {
        return false;
    }
    let hcr = read_reg_u64(ctx, "hcr_el2");
    (hcr & HCR_EL2_IMO) != 0 && (hcr & HCR_EL2_TGE) == 0
}

fn load_vgic(map: &BTreeMap<u32, u64>) -> VgicV3 {
    let mut lrs = [0u64; VGIC_NUM_LRS];
    for (i, slot) in lrs.iter_mut().enumerate() {
        *slot = map.get(&(KEY_ICH_LR0_EL2 + i as u32)).copied().unwrap_or(0);
    }
    VgicV3 {
        hcr: map.get(&KEY_ICH_HCR_EL2).copied().unwrap_or(0),
        vmcr: map.get(&KEY_ICH_VMCR_EL2).copied().unwrap_or(0),
        ap1r0: map.get(&KEY_ICH_AP1R0_EL2).copied().unwrap_or(0),
        lrs,
    }
}

fn store_vgic(map: &mut BTreeMap<u32, u64>, vgic: &VgicV3) {
    let _p = map.insert(KEY_ICH_HCR_EL2, vgic.hcr);
    let _p = map.insert(KEY_ICH_VMCR_EL2, vgic.vmcr);
    let _p = map.insert(KEY_ICH_AP1R0_EL2, vgic.ap1r0);
    for (i, &lr) in vgic.lrs.iter().enumerate() {
        let _p = map.insert(KEY_ICH_LR0_EL2 + i as u32, lr);
    }
    let _p = map.insert(KEY_VGIC_DIRTY, 1);
}

fn queue_vgic_pintid(map: &mut BTreeMap<u32, u64>, pintid: u32) {
    let mut q = map.get(&KEY_VGIC_DEACT_QUEUE).copied().unwrap_or(0);
    for lane in 0..VGIC_NUM_LRS {
        let shift = (lane as u32) * VGIC_DEACT_LANE_BITS;
        if ((q >> shift) & VGIC_DEACT_VALID_BIT) == 0 {
            q |= (u64::from(pintid) & VGIC_DEACT_PINTID_MASK | VGIC_DEACT_VALID_BIT) << shift;
            let _p = map.insert(KEY_VGIC_DEACT_QUEUE, q);
            return;
        }
    }
}

fn read_a64_sysreg(
    key: u32,
    ctx: &UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> u64 {
    let spurious = u64::from(GICV3_SPURIOUS_IRQ);
    match key {
        KEY_PAN => (read_reg_u64(ctx, "pan") & 1) << PSTATE_PAN_SHIFT,
        KEY_UAO => (read_reg_u64(ctx, "uao") & 1) << PSTATE_UAO_SHIFT,
        KEY_TCO => (read_reg_u64(ctx, "tco") & 1) << PSTATE_TCO_SHIFT,
        KEY_CNTFRQ_EL0 => match extra_sysregs.lock() {
            Ok(g) => g
                .get(&KEY_CNTFRQ_EL0)
                .copied()
                .unwrap_or(A64_DEFAULT_CNTFRQ_HZ),
            Err(_p) => A64_DEFAULT_CNTFRQ_HZ,
        },
        KEY_CNTPCT_EL0 => ctx.cpu.icount,
        KEY_CNTVCT_EL0 => {
            if ctx.isa.arch == ArchId::Aarch64 {
                let off = if ctx.isa.registers.by_name("cntvoff_el2").is_some() {
                    read_reg_u64(ctx, "cntvoff_el2")
                } else {
                    match extra_sysregs.lock() {
                        Ok(g) => g.get(&KEY_CNTVOFF_EL2).copied().unwrap_or(0),
                        Err(_p) => 0,
                    }
                };
                ctx.cpu.icount.wrapping_sub(off)
            } else {
                ctx.cpu.icount
            }
        }
        KEY_ICC_SRE_EL1 | KEY_ICC_SRE_EL2 | KEY_ICC_SRE_EL3 => ICC_SRE_DEFAULT,
        KEY_ICH_VTR_EL2 => VGIC_ICH_VTR_EL2,
        KEY_ICH_MISR_EL2 => extra_sysregs.lock().map_or(0, |g| load_vgic(&g).misr()),
        KEY_ICH_EISR_EL2 => extra_sysregs.lock().map_or(0, |g| load_vgic(&g).eisr()),
        KEY_ICH_ELRSR_EL2 => extra_sysregs.lock().map_or(0, |g| load_vgic(&g).elrsr()),
        _ if is_a64_vgic_guest_context(ctx)
            && matches!(
                key,
                KEY_ICC_IAR1_EL1
                    | KEY_ICC_PMR_EL1
                    | KEY_ICC_IGRPEN1_EL1
                    | KEY_ICC_CTLR_EL1
                    | KEY_ICC_RPR_EL1
                    | KEY_ICC_HPPIR1_EL1
                    | KEY_ICC_BPR1_EL1
            ) =>
        {
            let Ok(mut g) = extra_sysregs.lock() else {
                return if matches!(key, KEY_ICC_IAR1_EL1 | KEY_ICC_HPPIR1_EL1) {
                    spurious
                } else {
                    0
                };
            };
            let mut vgic = load_vgic(&g);
            match key {
                KEY_ICC_IAR1_EL1 => {
                    let id = vgic.ack_virq();
                    if id != GICV3_SPURIOUS_IRQ {
                        store_vgic(&mut g, &vgic);
                    }
                    u64::from(id)
                }
                KEY_ICC_PMR_EL1 => u64::from(vgic.vpmr()),
                KEY_ICC_IGRPEN1_EL1 => u64::from(vgic.veng1()),
                KEY_ICC_CTLR_EL1 => {
                    if vgic.veoim() {
                        ICC_CTLR_EOIMODE_BIT
                    } else {
                        0
                    }
                }
                KEY_ICC_RPR_EL1 => u64::from(vgic.running_priority()),
                KEY_ICC_HPPIR1_EL1 => u64::from(vgic.hppir1()),
                KEY_ICC_BPR1_EL1 => u64::from(vgic.vbpr1()),
                _ => 0,
            }
        }
        KEY_ICC_IAR1_EL1 | KEY_ICC_IAR0_EL1 => match extra_sysregs.lock() {
            Ok(mut g) => g.insert(key, spurious).unwrap_or(spurious),
            Err(_p) => spurious,
        },
        _ => match extra_sysregs.lock() {
            Ok(g) => g.get(&key).copied().unwrap_or(0),
            Err(_p) => 0,
        },
    }
}

fn write_a64_sysreg(
    key: u32,
    val: u64,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) {
    match key {
        KEY_PAN => {
            let bit = (val >> PSTATE_PAN_SHIFT) & 1;
            let prev = read_reg_u64(ctx, "pan") & 1;
            if ctx.isa.registers.by_name("pan").is_some() {
                let _w = ctx.cpu.set_reg(ctx.isa, "pan", u128::from(bit));
            }
            if bit != prev {
                ctx.mmu.flush_all_tlbs();
            }
            return;
        }
        KEY_UAO => {
            if ctx.isa.registers.by_name("uao").is_some() {
                let _w = ctx
                    .cpu
                    .set_reg(ctx.isa, "uao", u128::from((val >> PSTATE_UAO_SHIFT) & 1));
            }
            return;
        }
        KEY_TCO => {
            if ctx.isa.registers.by_name("tco").is_some() {
                let _w = ctx
                    .cpu
                    .set_reg(ctx.isa, "tco", u128::from((val >> PSTATE_TCO_SHIFT) & 1));
            }
            return;
        }
        _ => {}
    }
    if matches!(
        key,
        KEY_ICH_VTR_EL2 | KEY_ICH_MISR_EL2 | KEY_ICH_EISR_EL2 | KEY_ICH_ELRSR_EL2
    ) {
        return;
    }
    let Ok(mut g) = extra_sysregs.lock() else {
        return;
    };
    if is_a64_vgic_guest_context(ctx) {
        let mut vgic = load_vgic(&g);
        let handled = match key {
            KEY_ICC_EOIR1_EL1 => {
                if let Some(pintid) = vgic.eoi_virq(val as u32) {
                    queue_vgic_pintid(&mut g, pintid);
                }
                true
            }
            KEY_ICC_DIR_EL1 => {
                if let Some(pintid) = vgic.dir_virq(val as u32) {
                    queue_vgic_pintid(&mut g, pintid);
                }
                true
            }
            KEY_ICC_PMR_EL1 => {
                vgic.set_vpmr(val as u8);
                true
            }
            KEY_ICC_IGRPEN1_EL1 => {
                vgic.set_veng1((val & 1) != 0);
                true
            }
            KEY_ICC_CTLR_EL1 => {
                vgic.set_veoim((val & ICC_CTLR_EOIMODE_BIT) != 0);
                true
            }
            KEY_ICC_BPR1_EL1 => {
                vgic.set_vbpr1(val as u8);
                true
            }
            _ => false,
        };
        if handled {
            store_vgic(&mut g, &vgic);
            return;
        }
    }
    if g.len() < EXTRA_SYSREGS_CAP || g.contains_key(&key) {
        let _prev = g.insert(key, val);
        if matches!(
            key,
            KEY_ICH_HCR_EL2 | KEY_ICH_VMCR_EL2 | KEY_ICH_AP1R0_EL2 | KEY_ICH_LR0_EL2
                ..=KEY_ICH_LR3_EL2
        ) {
            let _d = g.insert(KEY_VGIC_DIRTY, 1);
        }
    }
}

/// Drain pending `HW=1` physical deactivations and compute PPI 25 assertion updates when dirty.
pub(crate) fn drain_vgic_maintenance(
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> Option<VgicMaintSync> {
    let Ok(mut g) = extra_sysregs.lock() else {
        return None;
    };
    let dirty = g.remove(&KEY_VGIC_DIRTY).is_some();
    let raw_q = g.remove(&KEY_VGIC_DEACT_QUEUE).unwrap_or(0);
    if !dirty && raw_q == 0 {
        return None;
    }
    let mut deact_pintids = [None; VGIC_NUM_LRS];
    for (lane, slot) in deact_pintids.iter_mut().enumerate() {
        let entry = raw_q >> ((lane as u32) * VGIC_DEACT_LANE_BITS);
        if (entry & VGIC_DEACT_VALID_BIT) != 0 {
            *slot = Some((entry & VGIC_DEACT_PINTID_MASK) as u32);
        }
    }
    let set_maint = if dirty {
        let vgic = load_vgic(&g);
        let want = vgic.maintenance_irq_pending();
        let was = g.get(&KEY_VGIC_MAINT_ASSERTED).copied().unwrap_or(0) != 0;
        if want != was || vgic.hcr != 0 {
            let _p = g.insert(KEY_VGIC_MAINT_ASSERTED, u64::from(want));
            Some(want)
        } else {
            None
        }
    } else {
        None
    };
    Some(VgicMaintSync {
        deact_pintids,
        set_maint,
    })
}

/// Return `true` when `extra_sysregs` holds unconsumed vGIC dirty state or a pending `pINTID`.
pub(crate) fn vgic_has_pending_sync(map: &BTreeMap<u32, u64>) -> bool {
    map.contains_key(&KEY_VGIC_DIRTY) || map.contains_key(&KEY_VGIC_DEACT_QUEUE)
}

/// Peek the highest-priority deliverable virtual Group 1 IRQ from `extra_sysregs`.
pub(crate) fn vgic_highest_pending_virq(
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> Option<u32> {
    let Ok(g) = extra_sysregs.lock() else {
        return None;
    };
    if !g.contains_key(&KEY_ICH_HCR_EL2) {
        return None;
    }
    load_vgic(&g).highest_pending_virq()
}

struct AtSpec {
    priv_level: u8,
    is_write: bool,
    use_el2_regs: bool,
    include_stage2: bool,
    use_pan: bool,
}

fn parse_at_spec(name: &str) -> Option<AtSpec> {
    match name {
        "AT_S1E1R" => Some(AtSpec {
            priv_level: 1,
            is_write: false,
            use_el2_regs: false,
            include_stage2: false,
            use_pan: false,
        }),
        "AT_S1E1W" => Some(AtSpec {
            priv_level: 1,
            is_write: true,
            use_el2_regs: false,
            include_stage2: false,
            use_pan: false,
        }),
        "AT_S1E1RP" => Some(AtSpec {
            priv_level: 1,
            is_write: false,
            use_el2_regs: false,
            include_stage2: false,
            use_pan: true,
        }),
        "AT_S1E1WP" => Some(AtSpec {
            priv_level: 1,
            is_write: true,
            use_el2_regs: false,
            include_stage2: false,
            use_pan: true,
        }),
        "AT_S1E0R" => Some(AtSpec {
            priv_level: 0,
            is_write: false,
            use_el2_regs: false,
            include_stage2: false,
            use_pan: false,
        }),
        "AT_S1E0W" => Some(AtSpec {
            priv_level: 0,
            is_write: true,
            use_el2_regs: false,
            include_stage2: false,
            use_pan: false,
        }),
        "AT_S12E1R" => Some(AtSpec {
            priv_level: 1,
            is_write: false,
            use_el2_regs: false,
            include_stage2: true,
            use_pan: false,
        }),
        "AT_S12E1W" => Some(AtSpec {
            priv_level: 1,
            is_write: true,
            use_el2_regs: false,
            include_stage2: true,
            use_pan: false,
        }),
        "AT_S12E0R" => Some(AtSpec {
            priv_level: 0,
            is_write: false,
            use_el2_regs: false,
            include_stage2: true,
            use_pan: false,
        }),
        "AT_S12E0W" => Some(AtSpec {
            priv_level: 0,
            is_write: true,
            use_el2_regs: false,
            include_stage2: true,
            use_pan: false,
        }),
        "AT_S1E2R" => Some(AtSpec {
            priv_level: 2,
            is_write: false,
            use_el2_regs: true,
            include_stage2: false,
            use_pan: false,
        }),
        "AT_S1E2W" => Some(AtSpec {
            priv_level: 2,
            is_write: true,
            use_el2_regs: true,
            include_stage2: false,
            use_pan: false,
        }),
        _ => None,
    }
}

fn eval_a64_at(name: &str, vaddr: u64, ctx: &UserOpContext<'_>) -> u64 {
    let Some(spec) = parse_at_spec(name) else {
        // Unrecognized or unsupported AT_* variant (e.g. AT_S1E3*) fails closed with PAR_EL1.F=1.
        return PAR_FAULT_BIT;
    };
    let mut vmsa = Aarch64Vmsa::new();
    let mair = if spec.use_el2_regs {
        let sctlr = read_reg_u64(ctx, "sctlr_el2");
        vmsa.s1_enabled = (sctlr & 1) != 0;
        vmsa.tcr_el1 = read_reg_u64(ctx, "tcr_el2") | TCR_EPD1;
        vmsa.ttbr0_el1 = read_reg_u64(ctx, "ttbr0_el2");
        vmsa.ttbr1_el1 = 0;
        read_reg_u64(ctx, "mair_el2")
    } else {
        let sctlr = read_reg_u64(ctx, "sctlr_el1");
        vmsa.s1_enabled = (sctlr & 1) != 0;
        vmsa.tcr_el1 = read_reg_u64(ctx, "tcr_el1");
        vmsa.ttbr0_el1 = read_reg_u64(ctx, "ttbr0_el1");
        vmsa.ttbr1_el1 = read_reg_u64(ctx, "ttbr1_el1");
        read_reg_u64(ctx, "mair_el1")
    };
    if spec.include_stage2 {
        let hcr = read_reg_u64(ctx, "hcr_el2");
        let tge_suppresses = (hcr & HCR_EL2_TGE) != 0 && spec.priv_level == 0;
        vmsa.s2_enabled = (hcr & HCR_EL2_VM) != 0 && !tge_suppresses;
        vmsa.vttbr_el2 = read_reg_u64(ctx, "vttbr_el2");
        vmsa.vtcr_el2 = read_reg_u64(ctx, "vtcr_el2");
        vmsa.vmid = (vmsa.vttbr_el2 >> VTTBR_VMID_SHIFT) as u16;
    }
    vmsa.pan = spec.use_pan && (read_reg_u64(ctx, "pan") & 1) != 0;
    let req = TranslateRequest {
        vaddr,
        kind: if spec.is_write {
            AccessKind::Write
        } else {
            AccessKind::Read
        },
        priv_level: spec.priv_level,
        security: SecurityState::NonSecure,
    };
    let mut phys = ReadOnlySoftMmuPhys {
        mmu: ctx.mmu,
        space: ctx.isa.default_space,
    };
    match vmsa.translate_at(req, &mut phys) {
        Ok(res) => {
            let attr = if vmsa.s1_enabled {
                (mair >> (u32::from(res.attr_indx) * MAIR_BYTE_BITS)) & MAIR_BYTE_MASK
            } else {
                PAR_ATTR_DEFAULT_NORMAL_WB
            };
            let ns = if res.security == SecurityState::NonSecure {
                PAR_NS_BIT
            } else {
                0
            };
            let sh = (u64::from(res.sh) & PAR_SH_MASK) << PAR_SH_SHIFT;
            (res.paddr & PAR_PA_MASK) | ns | sh | (attr << PAR_ATTR_SHIFT)
        }
        Err(detail) => {
            let fst = (u64::from(detail.fsc) & PAR_FST_MASK) << PAR_FST_SHIFT;
            let ptw = if detail.s1ptw { PAR_PTW_BIT } else { 0 };
            let s2 = if detail.fault.stage == 2 {
                PAR_STAGE2_BIT
            } else {
                0
            };
            PAR_FAULT_BIT | fst | ptw | s2
        }
    }
}

/// Pack AArch64 `(op0, op1, crn, crm, op2)` coordinates into the 20-bit `extra_sysregs` key.
#[must_use]
pub const fn encode_a64_sysreg_key(op0: u8, op1: u8, crn: u8, crm: u8, op2: u8) -> u32 {
    (((op0 & 0xf) as u32) << 16)
        | (((op1 & 0xf) as u32) << 12)
        | (((crn & 0xf) as u32) << 8)
        | (((crm & 0xf) as u32) << 4)
        | ((op2 & 0xf) as u32)
}

fn pack_a64_sysreg_key(args: &[Value]) -> u32 {
    let b = |i: usize| args.get(i).map_or(0, |v| (v.as_u64() as u8) & 0xf);
    encode_a64_sysreg_key(b(0), b(1), b(2), b(3), b(4))
}

fn eval_x86_cpuid(leaf: u32, subleaf: u32) -> [u8; 16] {
    let (eax, ebx, ecx, edx): (u32, u32, u32, u32) = match leaf {
        0 => (
            0x16,
            u32::from_le_bytes(*b"Genu"),
            u32::from_le_bytes(*b"ntel"),
            u32::from_le_bytes(*b"ineI"),
        ),
        // FPU, PSE, TSC, MSR, PAE, MCE, CX8, APIC, SEP, MTRR, PGE, MCA, CMOV, PAT, PSE36,
        // CLFSH, MMX, FXSR, SSE, SSE2.
        1 => (
            0x0000_06f0,
            0x0001_0800,
            (1 << 0) | (1 << 13) | (1 << 31), // SSE3, CX16, hypervisor-present
            (1 << 0)
                | (1 << 3)
                | (1 << 4)
                | (1 << 5)
                | (1 << 6)
                | (1 << 7)
                | (1 << 8)
                | (1 << 9)
                | (1 << 11)
                | (1 << 12)
                | (1 << 13)
                | (1 << 14)
                | (1 << 15)
                | (1 << 16)
                | (1 << 17)
                | (1 << 19)
                | (1 << 23)
                | (1 << 24)
                | (1 << 25)
                | (1 << 26),
        ),
        // Subleaf 0 EDX bit 14 = SERIALIZE (used by Linux sync_core instead of self-constructed IRETQ).
        7 if subleaf == 0 => (0, 0, 0, 1 << 14),
        7 => (0, 0, 0, 0),
        // TSC / core crystal clock ratio: 25 MHz * 4 / 1 = 100 MHz (matches default chip clock_hz).
        0x15 => (1, 4, 25_000_000, 0),
        // Processor frequency info (base/max/bus = 100 MHz).
        0x16 => (100, 100, 100, 0),
        0x4000_0000 => (
            0x4000_0000,
            u32::from_le_bytes(*b"Gond"),
            u32::from_le_bytes(*b"HV\0\0"),
            u32::from_le_bytes(*b"eli\0"),
        ),
        0x8000_0000 => (0x8000_0008, 0, 0, 0),
        // SYSCALL, NX, PDPE1GB, RDTSCP, LM
        0x8000_0001 => (
            0,
            0,
            (1 << 0) | (1 << 5),
            (1 << 11) | (1 << 20) | (1 << 26) | (1 << 27) | (1 << 29),
        ),
        0x8000_0002 => pack_brand(*b"Gondeli x86_64  "),
        0x8000_0003 => pack_brand(*b"Clean-Room CPU  "),
        0x8000_0004 => pack_brand(*b"v0.1\0\0\0\0\0\0\0\0\0\0\0\0"),
        // 40-bit phys, 48-bit linear
        0x8000_0008 => (0x0000_3028, 0, 0, 0),
        _ => (0, 0, 0, 0),
    };
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&eax.to_le_bytes());
    raw[4..8].copy_from_slice(&ebx.to_le_bytes());
    raw[8..12].copy_from_slice(&edx.to_le_bytes());
    raw[12..16].copy_from_slice(&ecx.to_le_bytes());
    raw
}

fn pack_brand(bytes: [u8; 16]) -> (u32, u32, u32, u32) {
    (
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    )
}
