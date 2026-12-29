//! Real bare-metal multi-arch integration tests using `GONDELI_SLEIGH_DIR`.
//!
//! Skipped cleanly when `GONDELI_SLEIGH_DIR` is unset. SLEIGH compilations are serialized
//! under one `Mutex` so peak RSS stays strictly below `1,024 MiB`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use gndli_sleigh::{CompiledIsa, LanguageRegistry};
use gndli_system::boards::{
    aarch64_virt, aarch64_virt_map, dual_chip_map, dual_chip_soc, read_pl011_tx, read_uart16550_tx,
    riscv64_virt, riscv64_virt_map,
};
use gndli_system::error::SysExit;
use gndli_system::gdb_xml::synthesize_target_xml;
use gndli_system::mmu::ExceptionLevel;
use gndli_system::time::ChipId;
use gndli_system::trust::SecurityState;

static COMPILE_GUARD: Mutex<()> = Mutex::new(());
static REGISTRY: OnceLock<Option<LanguageRegistry>> = OnceLock::new();
static A64_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();
static RV64_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();

fn load_isa(lang_id: &str, compiler_id: Option<&str>) -> Option<Arc<CompiledIsa>> {
    let reg = REGISTRY
        .get_or_init(|| {
            let dir = env::var_os("GONDELI_SLEIGH_DIR")?;
            let path = PathBuf::from(dir);
            if !path.is_dir() {
                panic!("GONDELI_SLEIGH_DIR={} does not exist", path.display());
            }
            let mut r = LanguageRegistry::new();
            let count = r.scan_processors_dir(&path).expect("scan SLEIGH dir");
            assert!(count > 0);
            Some(r)
        })
        .as_ref()?;
    let _guard = COMPILE_GUARD.lock().expect("mutex");
    let isa = reg
        .load_language(lang_id, compiler_id)
        .unwrap_or_else(|e| panic!("failed to load {lang_id}: {e}"));
    Some(Arc::new(isa))
}

fn aarch64_isa() -> Option<Arc<CompiledIsa>> {
    A64_ISA
        .get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default")))
        .clone()
}

fn riscv64_isa() -> Option<Arc<CompiledIsa>> {
    RV64_ISA
        .get_or_init(|| load_isa("RISCV:LE:64:default", Some("gcc")))
        .clone()
}

// AArch64: print "HELLO AARCH64\n" to PL011 (0x0900_0000), enable GICv3 IRQ 27,
// arm ARM Generic Timer (0x0a00_0000) TVAL=100, WFI, SMC #0x1234, BRK #0.
const A64_VIRT: &[u8] = &[
    0x01, 0x20, 0xa1, 0xd2, 0x22, 0x02, 0x00, 0x10, 0x40, 0x14, 0x40, 0x38, 0x60, 0x00, 0x00, 0x34,
    0x20, 0x00, 0x00, 0xb9, 0xfd, 0xff, 0xff, 0x17, 0x03, 0x00, 0xa1, 0xd2, 0x00, 0x00, 0xa1, 0x52,
    0x60, 0x00, 0x01, 0xb9, 0x04, 0x40, 0xa1, 0xd2, 0x80, 0x0c, 0x80, 0x52, 0x80, 0x10, 0x00, 0xb9,
    0x20, 0x00, 0x80, 0x52, 0x80, 0x14, 0x00, 0xb9, 0x7f, 0x20, 0x03, 0xd5, 0x83, 0x46, 0x02, 0xd4,
    0x00, 0x00, 0x20, 0xd4, 0x00, 0x00, 0x00, 0x14, 0x48, 0x45, 0x4c, 0x4c, 0x4f, 0x20, 0x41, 0x41,
    0x52, 0x43, 0x48, 0x36, 0x34, 0x0a, 0x00,
];

// RISC-V: print "HELLO RV64\n" to UART16550 (0x1000_0000), then EBREAK.
const RV64_VIRT: &[u8] = &[
    0xb7, 0x02, 0x00, 0x10, 0x17, 0x03, 0x00, 0x00, 0x13, 0x03, 0x43, 0x02, 0x83, 0x43, 0x03, 0x00,
    0x63, 0x88, 0x03, 0x00, 0x23, 0x80, 0x72, 0x00, 0x13, 0x03, 0x13, 0x00, 0x6f, 0xf0, 0x1f, 0xff,
    0x73, 0x00, 0x10, 0x00, 0x6f, 0xf0, 0xdf, 0xff, 0x48, 0x45, 0x4c, 0x4c, 0x4f, 0x20, 0x52, 0x56,
    0x36, 0x34, 0x0a, 0x00,
];

// Dual-chip AArch64 AP: enable IRQ 40, write "GNDL" to SharedSram+0, ring mailbox doorbell,
// WFI until reply doorbell, ack, print SharedSram+0x10..0x14 to PL011, BRK #0.
const DUAL_A64: &[u8] = &[
    0x01, 0x00, 0xa1, 0xd2, 0x00, 0x20, 0x80, 0x52, 0x20, 0x04, 0x01, 0xb9, 0x02, 0x00, 0xaa, 0xd2,
    0xe0, 0xc8, 0x89, 0x52, 0x80, 0x88, 0xa9, 0x72, 0x40, 0x00, 0x00, 0xb9, 0x03, 0x22, 0xa1, 0xd2,
    0x20, 0x00, 0x80, 0x52, 0x60, 0x0c, 0x00, 0xb9, 0x60, 0x10, 0x40, 0xb9, 0x60, 0x00, 0x00, 0x35,
    0x7f, 0x20, 0x03, 0xd5, 0xfd, 0xff, 0xff, 0x17, 0x60, 0x10, 0x00, 0xb9, 0x04, 0x20, 0xa1, 0xd2,
    0x40, 0x40, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9, 0x40, 0x44, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9,
    0x40, 0x48, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9, 0x40, 0x4c, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9,
    0x00, 0x00, 0x20, 0xd4, 0x00, 0x00, 0x00, 0x14,
];

// Dual-chip RISC-V coproc: WFI until doorbell, ack, XOR 4 bytes SharedSram+0 with 0x20 -> +0x10,
// ring AP doorbell, EBREAK.
const DUAL_RV64: &[u8] = &[
    0xb7, 0x02, 0x10, 0x10, 0x37, 0x03, 0x00, 0x50, 0x83, 0xa3, 0x02, 0x01, 0x63, 0x96, 0x03, 0x00,
    0x73, 0x00, 0x50, 0x10, 0x6f, 0xf0, 0x5f, 0xff, 0x23, 0xa8, 0x72, 0x00, 0x03, 0x4e, 0x03, 0x00,
    0x13, 0x4e, 0x0e, 0x02, 0x23, 0x08, 0xc3, 0x01, 0x03, 0x4e, 0x13, 0x00, 0x13, 0x4e, 0x0e, 0x02,
    0xa3, 0x08, 0xc3, 0x01, 0x03, 0x4e, 0x23, 0x00, 0x13, 0x4e, 0x0e, 0x02, 0x23, 0x09, 0xc3, 0x01,
    0x03, 0x4e, 0x33, 0x00, 0x13, 0x4e, 0x0e, 0x02, 0xa3, 0x09, 0xc3, 0x01, 0x93, 0x0e, 0x10, 0x00,
    0x23, 0xa6, 0xd2, 0x01, 0x73, 0x00, 0x10, 0x00, 0x6f, 0xf0, 0xdf, 0xff,
];

#[test]
fn real_aarch64_virt_uart_timer_irq_and_smc() {
    let Some(isa) = aarch64_isa() else {
        return;
    };
    let mut m = aarch64_virt(isa.clone()).unwrap();
    m.chip_mut(ChipId(0))
        .unwrap()
        .load_bytes(aarch64_virt_map::RAM_BASE, A64_VIRT)
        .unwrap();

    // Also validate target.xml parses as clean XML
    let xml = synthesize_target_xml(isa.info());
    roxmltree::Document::parse(&xml).expect("valid aarch64 target.xml");

    let rep = m.run_quanta(20).unwrap();
    assert!(
        matches!(rep.exit, SysExit::HostTrap { .. }),
        "got {:?}",
        rep.exit
    );
    let tx = read_pl011_tx(&m, ChipId(0), aarch64_virt_map::UART_BASE).unwrap();
    assert_eq!(tx, "HELLO AARCH64\n");
    let chip = m.chip(ChipId(0)).unwrap();
    assert!(chip.irq_count() >= 1);
    let el3 = chip.el3().unwrap();
    assert_eq!(el3.current_el, ExceptionLevel::El3);
    assert_eq!(el3.security, SecurityState::Root);
    assert_eq!(el3.smc_count, 1);
    assert!(rep.fidelity.valid_for_memory_corruption_poc());
}

#[test]
fn real_riscv64_virt_uart_hello() {
    let Some(isa) = riscv64_isa() else {
        return;
    };
    let mut m = riscv64_virt(isa.clone()).unwrap();
    m.chip_mut(ChipId(0))
        .unwrap()
        .load_bytes(riscv64_virt_map::RAM_BASE, RV64_VIRT)
        .unwrap();

    let xml = synthesize_target_xml(isa.info());
    roxmltree::Document::parse(&xml).expect("valid riscv64 target.xml");

    let rep = m.run_quanta(10).unwrap();
    assert!(
        matches!(rep.exit, SysExit::Breakpoint { .. }),
        "got {:?}",
        rep.exit
    );
    let tx = read_uart16550_tx(&m, ChipId(0), riscv64_virt_map::UART_BASE).unwrap();
    assert_eq!(tx, "HELLO RV64\n");
    assert!(rep.fidelity.valid_for_memory_corruption_poc());
}

fn run_dual_chip(
    a64: Arc<CompiledIsa>,
    rv64: Arc<CompiledIsa>,
    mid_flight_check: bool,
) -> (u128, String, [u8; 32]) {
    let mut m = dual_chip_soc(a64, rv64).unwrap();
    m.time_mut().set_quantum_ps(1_000_000).unwrap(); // 1 us = 100 insns/quantum @ 100 MHz
    m.chip_mut(dual_chip_map::AP_CHIP)
        .unwrap()
        .load_bytes(aarch64_virt_map::RAM_BASE, DUAL_A64)
        .unwrap();
    m.chip_mut(dual_chip_map::COPROC_CHIP)
        .unwrap()
        .load_bytes(riscv64_virt_map::RAM_BASE, DUAL_RV64)
        .unwrap();

    let mut snap = None;
    if mid_flight_check {
        // Step AP alone so it writes SharedSram & rings doorbell while coproc hasn't run yet.
        let _ex = m.step_chip(dual_chip_map::AP_CHIP, 15).unwrap();
        snap = Some(m.snapshot().unwrap());
    }

    let finish = |mach: &mut gndli_system::Machine| -> (u128, String, [u8; 32]) {
        for _ in 0..50 {
            let rep = mach.run_quanta(50).unwrap();
            match rep.exit {
                SysExit::Halted => {
                    let tx =
                        read_pl011_tx(mach, dual_chip_map::AP_CHIP, aarch64_virt_map::UART_BASE)
                            .unwrap();
                    return (mach.time().now().as_ps(), tx, mach.state_digest());
                }
                SysExit::Breakpoint { chip, .. } => {
                    mach.chip_mut(chip).unwrap().set_halted(true);
                }
                other => panic!("unexpected dual-chip exit: {other:?}"),
            }
        }
        panic!("dual-chip soc did not halt in time");
    };

    let res_a = finish(&mut m);
    if let Some(s) = snap {
        m.restore(&s).unwrap();
        let res_b = finish(&mut m);
        assert_eq!(res_a, res_b, "mid-flight snapshot/restore diverged!");
    }
    res_a
}

#[test]
fn real_dual_chip_soc_deterministic_and_snapshot_replay() {
    let (Some(a64), Some(rv64)) = (aarch64_isa(), riscv64_isa()) else {
        return;
    };
    let r1 = run_dual_chip(a64.clone(), rv64.clone(), false);
    let r2 = run_dual_chip(a64.clone(), rv64.clone(), false);
    assert_eq!(r1.1, "gndl");
    assert_eq!(r1, r2, "dual-chip runs must be 100% deterministic");

    let r_mid = run_dual_chip(a64, rv64, true);
    assert_eq!(r_mid.1, "gndl");
}
