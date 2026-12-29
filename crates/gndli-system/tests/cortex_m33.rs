//! Comprehensive ARMv8-M / Cortex-M33 integration tests covering `CortexMSysDecoder`,
//! `CortexMScs`, `CortexMDwt`, `CortexMEventHub`, `CortexMExclusiveHub`, `SharedPeripheral`,
//! exception stacking/unstacking, `EXC_RETURN`, `WFE`/`SEV`/`WFI`, `MSPLIM`, dual-core atomics,
//! FPv5-SP-D16, saturating DSP ops, Boot ROM stub breakpoints, and `SharedRamRegion` XIP lockout.

#![forbid(unsafe_code)]

use core::any::Any;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::{PagePerm, SharedRamRegion};
use gndli_sleigh::{Decoder, ExecutionFidelity, LanguageRegistry, RegistryLoadOptions};
use gndli_system::periph::cortex_m::{
    CM_CFSR_STKOF, CM_DWT_BASE, CM_SCS_BASE, CortexMConfig, CortexMEventHub, CortexMExclusiveHub,
    CortexMScs, CortexMSysDecoder, SharedCortexMDwt, SharedCortexMScs, SharedPeripheral,
};
use gndli_system::{BusError, BusTxn, Chip, ChipConfig, ChipId, InitiatorId, Peripheral, SysExit};

const VTOR_BASE: u32 = 0x1000_0000;
const FLASH_ALIAS: u64 = 0x1400_0000;
const FLASH_SIZE: u64 = 0x0001_0000;
const SRAM_BASE: u32 = 0x2000_0000;
const SRAM_SIZE: u64 = 0x0001_0000;
const CODE_BASE: u32 = 0x1000_0200;
const INIT_SP: u32 = 0x2000_8000;
const INIT_PSP: u32 = 0x2000_4000;
const ROM_BASE: u64 = 0x0000_0000;
const ROM_SIZE: u64 = 0x0000_1000;

fn find_ghidra_procs() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("GNDLI_GHIDRA_PROCS") {
        let p = PathBuf::from(env_path);
        if p.is_dir() {
            return Some(p);
        }
    }
    let rel = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../gondeli-tools/ghidra/ghidra_12.2_PUBLIC/Ghidra/Processors");
    if rel.is_dir() { Some(rel) } else { None }
}

fn load_cm33_decoder() -> Option<Arc<dyn Decoder>> {
    let procs = find_ghidra_procs()?;
    let cache = std::env::temp_dir().join("gndli_m33_test_isa_cache");
    let opts = RegistryLoadOptions {
        prefer_sla: true,
        exec_only: false,
        enable_hot_isa: false,
    };
    let isa = LanguageRegistry::load_or_refresh_cached_with_options(
        &procs,
        &cache,
        "ARM:LE:32:v8-m",
        None,
        opts,
    )
    .expect("load ARM:LE:32:v8-m");
    Some(CortexMSysDecoder::wrap(Arc::new(isa)))
}

fn encode_thumb(halfwords: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(halfwords.len() * 2);
    for &hw in halfwords {
        out.extend_from_slice(&hw.to_le_bytes());
    }
    out
}

fn make_chip(
    id: u16,
    dec: Arc<dyn Decoder>,
    event_hub: Option<Arc<CortexMEventHub>>,
    exclusive_hub: Option<Arc<CortexMExclusiveHub>>,
    trap_faults_to_host: bool,
) -> Chip {
    let cfg = ChipConfig::new(ChipId(id), format!("core{id}"));
    let mut chip = Chip::new(cfg, dec).expect("create chip");
    chip.map_ram(
        u64::from(VTOR_BASE),
        FLASH_SIZE,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("map flash");
    chip.map_ram(
        u64::from(SRAM_BASE),
        SRAM_SIZE,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("map sram");
    let cm_cfg = CortexMConfig {
        vtor: VTOR_BASE,
        event_hub,
        exclusive_hub,
        trap_faults_to_host,
        ..CortexMConfig::default()
    };
    chip.enable_cortex_m(cm_cfg).expect("enable cortex-m");
    chip
}

fn write_vector(chip: &mut Chip, exc_num: u32, val: u32) {
    let addr = u64::from(VTOR_BASE) + u64::from(exc_num) * 4;
    chip.load_phys(addr, &val.to_le_bytes())
        .expect("write vector");
}

fn read_u32(chip: &Chip, addr: u64) -> u32 {
    let mut buf = [0u8; 4];
    chip.read_phys(addr, &mut buf).expect("read u32");
    u32::from_le_bytes(buf)
}

fn reg_u32(chip: &Chip, name: &str) -> u32 {
    chip.emu().get_reg(name).expect("get_reg") as u32
}

struct CpuidStub {
    ticks: u32,
}

impl Peripheral for CpuidStub {
    fn name(&self) -> &str {
        "cpuid-stub"
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }
    fn size(&self) -> u64 {
        0x100
    }
    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val = if offset == 0 {
            match txn.initiator {
                InitiatorId::Cpu(cid) => u32::from(cid.0),
                _ => u32::MAX,
            }
        } else {
            self.ticks
        };
        let raw = val.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }
    fn write(&mut self, _offset: u64, _txn: &BusTxn, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }
    fn tick(&mut self, _now: gndli_system::SimTime) -> Result<(), BusError> {
        self.ticks = self.ticks.wrapping_add(1);
        Ok(())
    }
    fn reset(&mut self) -> Result<(), BusError> {
        self.ticks = 0;
        Ok(())
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(self.ticks.to_le_bytes().to_vec())
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        if data.len() == 4 {
            self.ticks = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[test]
fn scs_registers_dwt_and_shared_peripheral_unit() {
    let mut scs = SharedCortexMScs::new("scs0", 0x1000_0000, 4);
    assert_eq!(scs.vtor(), 0x1000_0000);
    assert_eq!(scs.active_exception(), 0);
    assert!(!scs.take_sysreset_req());

    let txn = BusTxn::cpu(
        ChipId(0),
        CM_SCS_BASE + 0x004,
        4,
        gndli_system::AccessKind::Read,
        gndli_system::SecurityState::NonSecure,
        1,
    );
    let mut buf = [0u8; 4];
    scs.read(0x004, &txn, &mut buf).expect("ICTR");
    assert_eq!(u32::from_le_bytes(buf), 7);

    // ACTLR.EXTEXCLALL (bit 29)
    let actlr_val: u32 = 1 << 29;
    scs.write(0x008, &txn, &actlr_val.to_le_bytes())
        .expect("ACTLR write");
    scs.read(0x008, &txn, &mut buf).expect("ACTLR read");
    assert_eq!(u32::from_le_bytes(buf), actlr_val);

    // FPCAR & FPDSCR
    scs.write(0xf38, &txn, &0x2000_1230u32.to_le_bytes())
        .expect("FPCAR write");
    scs.write(0xf3c, &txn, &(1u32 << 24).to_le_bytes())
        .expect("FPDSCR write");
    scs.read(0xf38, &txn, &mut buf).expect("FPCAR read");
    assert_eq!(u32::from_le_bytes(buf), 0x2000_1230);
    scs.read(0xf3c, &txn, &mut buf).expect("FPDSCR read");
    assert_eq!(u32::from_le_bytes(buf), 1u32 << 24);

    // 8-bit strb to NVIC.IPR[11] (0xE000_E40B -> offset 0x40B), masked to top 4 bits (0xf0).
    let txn_b = BusTxn::cpu(
        ChipId(0),
        CM_SCS_BASE + 0x40b,
        1,
        gndli_system::AccessKind::Write,
        gndli_system::SecurityState::NonSecure,
        1,
    );
    scs.write(0x40b, &txn_b, &[0x5f]).expect("IPR[11] strb");
    let mut b1 = [0u8; 1];
    scs.read(0x40b, &txn_b, &mut b1).expect("IPR[11] ldrb");
    assert_eq!(b1[0], 0x50);

    // AIRCR.SYSRESETREQ (wrong key ignored, 0x05fa triggers)
    scs.write(0xd0c, &txn, &0xdead_0004u32.to_le_bytes())
        .expect("bad AIRCR");
    assert!(!scs.take_sysreset_req());
    scs.write(0xd0c, &txn, &0x05fa_0004u32.to_le_bytes())
        .expect("good AIRCR");
    assert!(scs.take_sysreset_req());
    assert!(!scs.take_sysreset_req());

    // SysTick countdown -> pending exception 15
    scs.write(0x014, &txn, &99u32.to_le_bytes()).expect("RVR");
    scs.write(0x018, &txn, &0u32.to_le_bytes()).expect("CVR");
    scs.write(0x010, &txn, &0b111u32.to_le_bytes())
        .expect("CSR");
    scs.tick_systick(100);
    let pend = scs
        .with_lock(CortexMScs::highest_pending_exception)
        .flatten();
    assert_eq!(pend.map(|p| p.exc_num), Some(15));
    scs.read(0x010, &txn, &mut buf).expect("CSR read");
    assert_ne!(u32::from_le_bytes(buf) & (1 << 16), 0);
    scs.read(0x010, &txn, &mut buf).expect("CSR clear on read");
    assert_eq!(u32::from_le_bytes(buf) & (1 << 16), 0);

    // DWT CYCCNT with auto-sync disabled and explicit advance_cycles
    let mut dwt = SharedCortexMDwt::new("dwt1");
    let dwt_txn = BusTxn::cpu(
        ChipId(1),
        CM_DWT_BASE,
        4,
        gndli_system::AccessKind::Write,
        gndli_system::SecurityState::Secure,
        1,
    );
    dwt.write(0x000, &dwt_txn, &1u32.to_le_bytes())
        .expect("enable CYCCNT");
    dwt.set_auto_sync_cycles(false);
    dwt.sync_cycles(12_345, CODE_BASE);
    assert_eq!(dwt.cyccnt(), 0);
    dwt.advance_cycles(800_000);
    assert_eq!(dwt.cyccnt(), 800_000);
    dwt.set_cyccnt(42);
    assert_eq!(dwt.cyccnt(), 42);

    // SharedPeripheral primary vs secondary ownership
    let mut primary = SharedPeripheral::new(CpuidStub { ticks: 0 });
    let mut secondary = primary.share();
    assert!(primary.is_primary());
    assert!(!secondary.is_primary());
    primary.tick(gndli_system::SimTime::ZERO).expect("tick 0");
    secondary.tick(gndli_system::SimTime::ZERO).expect("tick 1");
    let t0 = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        gndli_system::AccessKind::Read,
        gndli_system::SecurityState::Secure,
        1,
    );
    let t1 = BusTxn::cpu(
        ChipId(1),
        0,
        4,
        gndli_system::AccessKind::Read,
        gndli_system::SecurityState::Secure,
        1,
    );
    primary.read(0, &t0, &mut buf).expect("core0 cpuid");
    assert_eq!(u32::from_le_bytes(buf), 0);
    secondary.read(0, &t1, &mut buf).expect("core1 cpuid");
    assert_eq!(u32::from_le_bytes(buf), 1);
    secondary.read(4, &t1, &mut buf).expect("ticks once");
    assert_eq!(u32::from_le_bytes(buf), 1);
}

#[test]
fn reset_primask_cps_apsr_and_special_regs() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let mut chip = make_chip(0, dec, None, None, true);
    write_vector(&mut chip, 0, INIT_SP);
    write_vector(&mut chip, 1, CODE_BASE | 1);

    let code = encode_thumb(&[
        0xf3ef, 0x8010, // mrs r0, primask        -> 0
        0xb672, //         cpsid i                -> primask=1
        0xf3ef, 0x8110, // mrs r1, primask        -> 1
        0xf380, 0x8810, // msr primask, r0        -> primask=0
        0xf3ef, 0x8210, // mrs r2, primask        -> 0
        0xb672, //         cpsid i                -> primask=1
        0xf3ef, 0x8310, // mrs r3, primask        -> 1
        0xf383, 0x8810, // msr primask, r3        -> stays 1
        0xf3ef, 0x8410, // mrs r4, primask        -> 1
        0xb662, //         cpsie i                -> primask=0
        0xf3ef, 0x8510, // mrs r5, primask        -> 0
        // Set all NZCVQ via msr apsr_nzcvq, then clear with msr apsr_nzcvq, 0.
        0xf04f, 0x4678, // mov.w r6, #0xf8000000
        0xf386, 0x8800, // msr apsr_nzcvq, r6
        0xf3ef, 0x8700, // mrs r7, apsr           -> 0xf8000000
        0x2600, //         movs r6, #0
        0xf386, 0x8800, // msr apsr_nzcvq, r6     -> clears old flags!
        0xf3ef, 0x8800, // mrs r8, apsr           -> 0x00000000
        // PSP + CONTROL.SPSEL switch
        0xf244, 0x0900, // movw r9, #0x4000
        0xf2c2, 0x0900, // movt r9, #0x2000       -> 0x20004000
        0xf389, 0x8809, // msr psp, r9
        0x2602, //         movs r6, #2
        0xf386, 0x8814, // msr control, r6        -> SPSEL=1 (SP=PSP)
        0xf3ef, 0x8a09, // mrs r10, psp           -> 0x20004000
        0xf3ef, 0x8b08, // mrs r11, msp           -> INIT_SP
        // BASEPRI / BASEPRI_MAX
        0x2640, //         movs r6, #0x40
        0xf386, 0x8811, // msr basepri, r6
        0x2660, //         movs r6, #0x60
        0xf386, 0x8812, // msr basepri_max, r6    -> stays 0x40 (0x60 >= 0x40)
        0x2620, //         movs r6, #0x20
        0xf386, 0x8812, // msr basepri_max, r6    -> updates to 0x20
        0xf3ef, 0x8c11, // mrs r12, basepri       -> 0x20
    ]);
    chip.load_phys(u64::from(CODE_BASE), &code)
        .expect("load code");
    chip.cortex_m_reset_from_vtor(VTOR_BASE)
        .expect("reset from vtor");
    assert_eq!(reg_u32(&chip, "sp"), INIT_SP);
    assert_eq!(reg_u32(&chip, "lr"), 0xffff_ffff);
    assert_eq!(chip.emu().pc().offset, u64::from(CODE_BASE));

    let exit = chip.run_instructions(32).expect("run");
    assert_eq!(exit, SysExit::QuantumLimit);
    assert_eq!(reg_u32(&chip, "r0"), 0);
    assert_eq!(reg_u32(&chip, "r1"), 1);
    assert_eq!(reg_u32(&chip, "r2"), 0);
    assert_eq!(reg_u32(&chip, "r3"), 1);
    assert_eq!(reg_u32(&chip, "r4"), 1);
    assert_eq!(reg_u32(&chip, "r5"), 0);
    assert_eq!(reg_u32(&chip, "r7"), 0xf800_0000);
    assert_eq!(reg_u32(&chip, "r8"), 0);
    assert_eq!(reg_u32(&chip, "sp"), INIT_PSP);
    assert_eq!(reg_u32(&chip, "r10"), INIT_PSP);
    assert_eq!(reg_u32(&chip, "r11"), INIT_SP);
    assert_eq!(reg_u32(&chip, "r12"), 0x20);
}

#[test]
fn msplim_stack_overflow_traps_stkof() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let mut chip = make_chip(0, dec, None, None, true);
    let code = encode_thumb(&[
        0xf380, 0x880a, // msr msplim, r0
        0xb403, //         push {r0, r1} -> SP drops below MSPLIM!
    ]);
    chip.load_phys(u64::from(CODE_BASE), &code)
        .expect("load code");
    chip.cortex_m_boot_core(VTOR_BASE, 0x2000_0204, CODE_BASE | 1)
        .expect("boot");
    chip.emu_mut().set_reg("r0", 0x2000_0200).expect("set r0");

    let exit = chip.run_instructions(8).expect("run");
    match exit {
        SysExit::HostTrap { reason, .. } => assert!(reason.contains("STKOF"), "got: {reason}"),
        other => panic!("expected STKOF HostTrap, got {other:?}"),
    }
    let cfsr = chip
        .cortex_m_scs()
        .expect("scs")
        .with_lock(CortexMScs::cfsr)
        .unwrap_or(0);
    assert_ne!(cfsr & CM_CFSR_STKOF, 0);
}

#[test]
fn exception_entry_exc_return_fp_and_nesting() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let mut chip = make_chip(0, dec, None, None, true);
    let isr5_addr: u32 = 0x1000_0400;
    let isr1_addr: u32 = 0x1000_0440;
    write_vector(&mut chip, 16 + 5, isr5_addr | 1);
    write_vector(&mut chip, 16 + 1, isr1_addr | 1);

    // Enable CP10/CP11 full access in CPACR so FPCA triggers extended FP stacking.
    let scs = chip.cortex_m_scs().expect("scs");
    let _w = scs.with_lock_mut(|s| {
        let txn = BusTxn::cpu(
            ChipId(0),
            CM_SCS_BASE + 0xd88,
            4,
            gndli_system::AccessKind::Write,
            gndli_system::SecurityState::Secure,
            1,
        );
        s.write_mmio(0xd88, &txn, &0x00f0_0000u32.to_le_bytes())
            .expect("CPACR");
        s.nvic_mut().enable_irq(5);
        s.nvic_mut().enable_irq(1);
        s.nvic_mut().set_priority(5, 0x80);
        s.nvic_mut().set_priority(1, 0x20);
    });

    // Main: vadd.f32 s0, s0, s1 (sets FPCA=1); nop; nop; nop
    let main_code = encode_thumb(&[
        0xee30, 0x0a20, // vadd.f32 s0, s0, s1
        0xbf00, //         nop
        0xbf00, //         nop
    ]);
    // ISR 5: save LR (EXC_RETURN) to r4, clobber r0 and s0, nop, bx lr
    let isr5_code = encode_thumb(&[
        0x4674, //         mov r4, lr
        0x2055, //         movs r0, #0x55
        0xee00, 0x0a10, // vmov s0, r0
        0xbf00, //         nop
        0x4770, //         bx lr
    ]);
    // ISR 1 (higher prio): save LR to r5, movs r1, #0x11, bx lr
    let isr1_code = encode_thumb(&[
        0x4675, //         mov r5, lr
        0x2111, //         movs r1, #0x11
        0x4770, //         bx lr
    ]);
    chip.load_phys(u64::from(CODE_BASE), &main_code)
        .expect("main");
    chip.load_phys(u64::from(isr5_addr), &isr5_code)
        .expect("isr5");
    chip.load_phys(u64::from(isr1_addr), &isr1_code)
        .expect("isr1");

    // Start on 4-byte (not 8-byte) aligned SP to verify xPSR bit 9 alignment padding.
    let unaligned_sp = INIT_SP - 4;
    chip.cortex_m_boot_core(VTOR_BASE, unaligned_sp, CODE_BASE | 1)
        .expect("boot");
    chip.emu_mut().set_reg("r0", 0xaaaa_1111).expect("r0");
    chip.emu_mut().set_reg("r1", 0xbbbb_2222).expect("r1");
    chip.emu_mut()
        .set_reg("s0", u128::from(2.5f32.to_bits()))
        .expect("s0");
    chip.emu_mut()
        .set_reg("s1", u128::from(1.25f32.to_bits()))
        .expect("s1");

    // Execute vadd.f32 -> s0 = 3.75, FPCA = 1.
    let _e = chip.run_instructions(1).expect("step vadd");
    assert_eq!(reg_u32(&chip, "s0"), 3.75f32.to_bits());

    // Pend IRQ 5 and run 2 insns inside ISR 5.
    chip.cortex_m_raise_irq(5);
    let _e = chip.run_instructions(2).expect("enter isr5");
    assert_eq!(chip.cortex_m_ipsr(), 16 + 5);
    assert_eq!(scs.active_exception(), 16 + 5);
    assert_eq!(reg_u32(&chip, "r4"), 0xffff_ffe9); // Thread/MSP/extended FP!
    assert_eq!(reg_u32(&chip, "r0"), 0x55);

    // Preempt ISR 5 with higher-priority IRQ 1.
    chip.cortex_m_raise_irq(1);
    let _e = chip.run_instructions(3).expect("run isr1");
    assert_eq!(reg_u32(&chip, "r5"), 0xffff_fff1); // Handler/MSP/basic (ISR5 hadn't run FP yet)

    // Finish ISR 1 return + ISR 5 + ISR 5 return to main.
    let _e = chip.run_instructions(10).expect("return to main");
    assert_eq!(chip.cortex_m_ipsr(), 0);
    assert_eq!(reg_u32(&chip, "r0"), 0xaaaa_1111);
    assert_eq!(reg_u32(&chip, "r1"), 0xbbbb_2222);
    assert_eq!(reg_u32(&chip, "s0"), 3.75f32.to_bits()); // Restored from extended FP frame!
    assert_eq!(reg_u32(&chip, "sp"), unaligned_sp); // Exact alignment pad restored!
}

#[test]
fn wfe_sev_cross_core_and_wfi_primask() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let hub = Arc::new(CortexMEventHub::new());
    let mut c0 = make_chip(0, Arc::clone(&dec), Some(Arc::clone(&hub)), None, true);
    let mut c1 = make_chip(1, dec, Some(Arc::clone(&hub)), None, true);

    // Core 1: cpsid i; wfe; movs r0, #7
    let c1_code = encode_thumb(&[0xb672, 0xbf20, 0x2007]);
    // Core 0: sev; wfe (consumed immediately!); wfe (sleeps!)
    let c0_code = encode_thumb(&[0xbf40, 0xbf20, 0xbf20, 0x2009]);
    c0.load_phys(u64::from(CODE_BASE), &c0_code).expect("c0");
    c1.load_phys(u64::from(CODE_BASE), &c1_code).expect("c1");
    c0.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot c0");
    c1.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot c1");

    // Core 1 sleeps in WFE with PRIMASK=1.
    let _e = c1.run_instructions(4).expect("c1 sleep");
    assert!(c1.cortex_m_is_wfe());
    assert_eq!(c1.cortex_m_primask(), 1);
    assert_eq!(reg_u32(&c1, "r0"), 0);

    // Core 0 runs SEV (wakes Core 1!) and first WFE (consumes local event), sleeps on second WFE.
    let _e = c0.run_instructions(2).expect("c0 sev+wfe");
    assert!(!c0.cortex_m_is_wfe());
    let _e = c0.run_instructions(2).expect("c0 second wfe");
    assert!(c0.cortex_m_is_wfe());

    // Core 1 wakes despite PRIMASK=1 and sets r0 = 7!
    let _e = c1.run_instructions(2).expect("c1 wake");
    assert!(!c1.cortex_m_is_wfe());
    assert_eq!(reg_u32(&c1, "r0"), 7);

    // WFI with PRIMASK=1 wakes on enabled pending IRQ, delays ISR until CPSIE I.
    let wfi_addr: u32 = 0x1000_0500;
    let isr_addr: u32 = 0x1000_0540;
    write_vector(&mut c0, 16 + 3, isr_addr | 1);
    let _en = c0
        .cortex_m_scs()
        .expect("scs")
        .with_lock_mut(|s| s.enable_irq(3));
    c0.load_phys(
        u64::from(wfi_addr),
        &encode_thumb(&[0xb672, 0xbf30, 0x2105, 0xb662, 0xbf00]),
    )
    .expect("wfi code");
    c0.load_phys(u64::from(isr_addr), &encode_thumb(&[0x2409, 0x4770]))
        .expect("isr code");
    c0.cortex_m_boot_core(VTOR_BASE, INIT_SP, wfi_addr | 1)
        .expect("boot wfi");
    let _e = c0.run_instructions(4).expect("enter wfi");
    assert!(c0.is_waiting_for_irq());
    assert!(!c0.cortex_m_is_wfe());
    c0.cortex_m_raise_irq(3);
    // Run 1 insn: wakes from WFI, executes `movs r1, #5`, does NOT enter ISR yet (PRIMASK=1).
    let _e = c0.run_instructions(1).expect("wake wfi masked");
    assert!(!c0.is_waiting_for_irq());
    assert_eq!(reg_u32(&c0, "r1"), 5);
    assert_eq!(reg_u32(&c0, "r4"), 0);
    // Next insn executes `cpsie i`, which immediately unmasks and enters IRQ 3 (r4 is callee-saved)!
    let _e = c0.run_instructions(10).expect("unmask irq");
    assert_eq!(reg_u32(&c0, "r4"), 9);
    assert_eq!(c0.irq_count(), 1);
    assert_eq!(c0.cortex_m_ipsr(), 0);
}

#[test]
fn dual_core_ldrex_strex_ldaex_stlex_and_stl() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let sram = SharedRamRegion::new(SRAM_SIZE);
    sram.write_bytes_raw(0, &42u32.to_le_bytes())
        .expect("init sram");
    let ex_hub = Arc::new(CortexMExclusiveHub::new());
    let mut c0 = Chip::new(ChipConfig::new(ChipId(0), "c0"), Arc::clone(&dec)).expect("c0");
    let mut c1 = Chip::new(ChipConfig::new(ChipId(1), "c1"), dec).expect("c1");
    for chip in [&mut c0, &mut c1] {
        chip.map_ram(
            u64::from(VTOR_BASE),
            FLASH_SIZE,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("flash");
        chip.attach_shared_ram(u64::from(SRAM_BASE), sram.clone())
            .expect("shared sram");
        let cfg = CortexMConfig {
            vtor: VTOR_BASE,
            exclusive_hub: Some(Arc::clone(&ex_hub)),
            trap_faults_to_host: true,
            ..CortexMConfig::default()
        };
        chip.enable_cortex_m(cfg).expect("cm");
    }

    // ldaex r1, [r0]; stlex r2, r3, [r0]; stlex r4, r3, [r0]
    let c0_code = encode_thumb(&[
        0xe8d0, 0x1fef, // ldaex r1, [r0]
        0xe8c0, 0x3fe2, // stlex r2, r3, [r0]
    ]);
    let c1_code = encode_thumb(&[
        0xe8d0, 0x1fef, // ldaex r1, [r0]
        0xe8c0, 0x3fe2, // stlex r2, r3, [r0]
        0xe8c0, 0x3fe4, // second stlex r4, r3, [r0] -> must fail (1)!
    ]);
    c0.load_phys(u64::from(CODE_BASE), &c0_code).expect("c0");
    c1.load_phys(u64::from(CODE_BASE), &c1_code).expect("c1");
    c0.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot c0");
    c1.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot c1");
    c0.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c0.emu_mut().set_reg("r3", 100).expect("r3");
    c1.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c1.emu_mut().set_reg("r3", 200).expect("r3");

    // Core 0 reserves (ldaex -> 42).
    let _e = c0.run_instructions(1).expect("c0 ldaex");
    assert_eq!(reg_u32(&c0, "r1"), 42);

    // Core 1 runs ldaex + stlex (succeeds -> 0, writes 200) + second stlex (fails -> 1).
    let _e = c1.run_instructions(3).expect("c1 ldaex+stlex");
    assert_eq!(reg_u32(&c1, "r1"), 42);
    assert_eq!(reg_u32(&c1, "r2"), 0);
    assert_eq!(reg_u32(&c1, "r4"), 1);

    // Core 0's stlex must fail (r2 = 1) and leave 200 intact!
    let _e = c0.run_instructions(1).expect("c0 stlex");
    assert_eq!(reg_u32(&c0, "r2"), 1);
    let mut word = [0u8; 4];
    sram.read_bytes_raw(0, &mut word).expect("read");
    assert_eq!(u32::from_le_bytes(word), 200);

    // Core 0 `ldrex` + `strex` (succeeds, Rd=0, writes 300), second `strex` fails (Rd=1).
    let c0_ok = encode_thumb(&[
        0xe850, 0x1f00, // ldrex r1, [r0]
        0xe840, 0x3200, // strex r2, r3, [r0] -> must succeed (0)!
        0xe840, 0x3400, // strex r4, r3, [r0] -> must fail (1)!
    ]);
    c0.load_phys(u64::from(CODE_BASE + 0x20), &c0_ok)
        .expect("c0 ok");
    c0.cortex_m_boot_core(VTOR_BASE, INIT_SP, (CODE_BASE + 0x20) | 1)
        .expect("boot c0 ok");
    c0.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c0.emu_mut().set_reg("r3", 123).expect("r3");
    let _e = c0.run_instructions(3).expect("c0 ldrex+strex ok");
    assert_eq!(reg_u32(&c0, "r1"), 200);
    assert_eq!(reg_u32(&c0, "r2"), 0);
    assert_eq!(reg_u32(&c0, "r4"), 1);
    sram.read_bytes_raw(0, &mut word).expect("read 123");
    assert_eq!(u32::from_le_bytes(word), 123);

    // Core 0 `ldrex`, Core 1 `stl` (store-release) -> Core 0 `strex` must fail!
    let c0_ldst = encode_thumb(&[
        0xe850, 0x1f00, // ldrex r1, [r0]
        0xe840, 0x3200, // strex r2, r3, [r0]
    ]);
    let c1_stl = encode_thumb(&[
        0xe8c0, 0x3faf, // stl r3, [r0]
    ]);
    c0.load_phys(u64::from(CODE_BASE + 0x40), &c0_ldst)
        .expect("c0 ldst");
    c1.load_phys(u64::from(CODE_BASE + 0x40), &c1_stl)
        .expect("c1 stl");
    c0.cortex_m_boot_core(VTOR_BASE, INIT_SP, (CODE_BASE + 0x40) | 1)
        .expect("boot c0");
    c1.cortex_m_boot_core(VTOR_BASE, INIT_SP, (CODE_BASE + 0x40) | 1)
        .expect("boot c1");
    c0.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c0.emu_mut().set_reg("r3", 300).expect("r3");
    c1.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c1.emu_mut().set_reg("r3", 200).expect("r3"); // same value (ABA!)
    let _e = c0.run_instructions(1).expect("c0 ldrex");
    let _e = c1.run_instructions(1).expect("c1 stl");
    let _e = c0.run_instructions(1).expect("c0 strex");
    assert_eq!(reg_u32(&c0, "r2"), 1);

    // Core 0 `ldrex`, Core 1 plain `str` changing value -> Core 0 `strex` must fail!
    c1.load_phys(u64::from(CODE_BASE + 0x60), &encode_thumb(&[0x6003]))
        .expect("c1 str");
    c0.cortex_m_boot_core(VTOR_BASE, INIT_SP, (CODE_BASE + 0x40) | 1)
        .expect("boot c0");
    c1.cortex_m_boot_core(VTOR_BASE, INIT_SP, (CODE_BASE + 0x60) | 1)
        .expect("boot c1");
    c0.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c0.emu_mut().set_reg("r3", 400).expect("r3");
    c1.emu_mut()
        .set_reg("r0", u128::from(SRAM_BASE))
        .expect("r0");
    c1.emu_mut().set_reg("r3", 250).expect("r3");
    let _e = c0.run_instructions(1).expect("c0 ldrex");
    let _e = c1.run_instructions(1).expect("c1 str");
    let _e = c0.run_instructions(1).expect("c0 strex");
    assert_eq!(reg_u32(&c0, "r2"), 1);
    sram.read_bytes_raw(0, &mut word).expect("read");
    assert_eq!(u32::from_le_bytes(word), 250);
}

#[test]
fn fpv5_nan_vcmp_vcvt_u32_minmax_vrintz_and_dsp_sat() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let mut chip = make_chip(0, dec, None, None, true);
    let code = encode_thumb(&[
        // vcmp.f32 s0 (NaN), s1 (1.0); vmrs APSR_nzcv, fpscr; mrs r0, apsr
        0xeeb4, 0x0a60, // vcmpe.f32 s0, s1
        0xeef1, 0xfa10, // vmrs APSR_nzcv, fpscr
        0xf3ef, 0x8000, // mrs r0, apsr -> 0x3000_0000 (C=1, V=1!)
        // vcvt.u32.f32 s2 (3e9) -> s3
        0xeefc, 0x1ac1, // vcvt.u32.f32 s3, s2
        // vmaxnm.f32 s4, s0 (NaN), s1 (1.0) -> 1.0
        0xfe80, 0x2a20, // vmaxnm.f32 s4, s0, s1
        // vminnm.f32 s5, s0 (NaN), s1 (1.0) -> 1.0
        0xfec0, 0x2a60, // vminnm.f32 s5, s0, s1
        // vrintz.f32 s6, s7 (-3.9 -> -3.0)
        0xeeb6, 0x3ae3, // vrintz.f32 s6, s7
        // qadd r1, r2, r3 (0x7fffffff + 1 -> 0x7fffffff)
        0xfa83, 0xf182, // qadd r1, r2, r3
        // ssat r4, #8, r5 (sat_imm=7; 200 -> 127)
        0xf305, 0x0407, // ssat r4, #8, r5
        // cmp r6, #0 (Z=1); itt ne (0xbf1c); movne r7, #9; usatne r8, #7, r5 (both skipped!)
        0x2e00, //         cmp r6, #0
        0xbf1c, //         itt ne
        0x2709, //         movne r7, #9
        0xf385, 0x0807, // usatne r8, #7, r5
        // cmp r6, #0 (Z=1); ite ne (0xbf14); movne r7, #11 (skip); usateq r10, #7, r5 (exec -> 127!)
        0x2e00, //         cmp r6, #0
        0xbf14, //         ite ne
        0x270b, //         movne r7, #11
        0xf385, 0x0a07, // usateq r10, #7, r5
        // cmp r6, #1 (Z=0); ittt ne (0xbf1e); usatne r9, #7, r5; movne r11, #3; movne r12, #4
        0x2e01, //         cmp r6, #1
        0xbf1e, //         ittt ne
        0xf385, 0x0907, // usatne r9, #7, r5 (middle of IT block -> must advance IT state!)
        0xf04f, 0x0b03, // movne.w r11, #3
        0xf04f, 0x0c04, // movne.w r12, #4
        // usat r10, #0, r5 (clamps 200 -> 0)
        0xf385, 0x0a00, // usat r10, #0, r5 -> 0
    ]);
    chip.load_phys(u64::from(CODE_BASE), &code).expect("code");
    chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot");
    chip.emu_mut()
        .set_reg("s0", u128::from(f32::NAN.to_bits()))
        .expect("s0");
    chip.emu_mut()
        .set_reg("s1", u128::from(1.0f32.to_bits()))
        .expect("s1");
    chip.emu_mut()
        .set_reg("s2", u128::from(3_000_000_000.0f32.to_bits()))
        .expect("s2");
    chip.emu_mut()
        .set_reg("s7", u128::from((-3.9f32).to_bits()))
        .expect("s7");
    chip.emu_mut().set_reg("r2", 0x7fff_ffff).expect("r2");
    chip.emu_mut().set_reg("r3", 1).expect("r3");
    chip.emu_mut().set_reg("r5", 200).expect("r5");
    chip.emu_mut().set_reg("r6", 0).expect("r6");
    chip.emu_mut().set_reg("r8", 0x55).expect("r8");

    let exit = chip.run_instructions(23).expect("run");
    assert_eq!(exit, SysExit::QuantumLimit);
    assert_eq!(reg_u32(&chip, "r0"), 0x3000_0000);
    assert_eq!(reg_u32(&chip, "s3"), 3_000_000_000.0f32 as u32);
    assert_eq!(reg_u32(&chip, "s4"), 1.0f32.to_bits());
    assert_eq!(reg_u32(&chip, "s5"), 1.0f32.to_bits());
    assert_eq!(reg_u32(&chip, "s6"), (-3.0f32).to_bits());
    assert_eq!(reg_u32(&chip, "r1"), 0x7fff_ffff);
    assert_eq!(reg_u32(&chip, "r4"), 127);
    assert_eq!(reg_u32(&chip, "r7"), 0);
    assert_eq!(reg_u32(&chip, "r8"), 0x55);
    assert_eq!(reg_u32(&chip, "r9"), 127);
    assert_eq!(reg_u32(&chip, "r10"), 0);
    assert_eq!(reg_u32(&chip, "r11"), 3);
    assert_eq!(reg_u32(&chip, "r12"), 4);
}

#[test]
fn boot_rom_breakpoint_and_xip_lockout_alias() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let flash = SharedRamRegion::new(FLASH_SIZE);
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "c0"), dec).expect("c0");
    chip.map_ram(ROM_BASE, ROM_SIZE, PagePerm::RX | PagePerm::INIT)
        .expect("rom");
    chip.attach_shared_ram(u64::from(VTOR_BASE), flash.clone())
        .expect("flash");
    chip.attach_shared_ram(FLASH_ALIAS, flash.clone())
        .expect("flash alias");
    chip.map_ram(
        u64::from(SRAM_BASE),
        SRAM_SIZE,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("sram");
    let cfg = CortexMConfig {
        vtor: VTOR_BASE,
        trap_faults_to_host: true,
        ..CortexMConfig::default()
    };
    chip.enable_cortex_m(cfg).expect("cm");

    // Put `bx lr` stub at ROM 0x100 and set breakpoint there.
    chip.load_phys(0x100, &encode_thumb(&[0x4770]))
        .expect("rom stub");
    let space = chip.default_space();
    chip.emu_mut().add_breakpoint(Address::new(space, 0x100));

    // Code in SRAM: blx r0 (0x101); ldr r2, [r1] (reads flash alias 0x1400_0000)
    let sram_code = encode_thumb(&[0x4780, 0x680a]);
    chip.load_phys(u64::from(SRAM_BASE), &sram_code)
        .expect("sram code");
    flash
        .write_bytes_raw(0, &0xcafe_babeu32.to_le_bytes())
        .expect("flash data");
    chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, SRAM_BASE | 1)
        .expect("boot");
    chip.emu_mut().set_reg("r0", 0x101).expect("r0");
    chip.emu_mut()
        .set_reg("r1", u128::from(FLASH_ALIAS))
        .expect("r1");

    let exit = chip.run_instructions(4).expect("run to rom bp");
    assert_eq!(
        exit,
        SysExit::Breakpoint {
            chip: ChipId(0),
            addr: Address::new(space, 0x100),
        }
    );
    // Simulate flash_exit_xip: strip READ/WRITE/EXEC on flash, return 0x1234 via lr & !1.
    flash
        .protect_range(0, FLASH_SIZE, PagePerm::empty())
        .expect("lockout");
    chip.emu_mut().set_reg("r0", 0x1234).expect("ret r0");
    let lr = reg_u32(&chip, "lr");
    chip.emu_mut()
        .set_pc(Address::new(space, u64::from(lr & !1)));

    // Next instruction reads flash alias -> must BusFault while locked out!
    let exit2 = chip.run_instructions(2).expect("fault on xip");
    assert!(
        matches!(exit2, SysExit::BusFault { addr, .. } if addr == FLASH_ALIAS),
        "expected BusFault at alias, got {exit2:?}"
    );
    assert_eq!(reg_u32(&chip, "r0"), 0x1234);

    // Re-enter XIP and confirm read succeeds from alias and matches main window.
    flash
        .protect_range(
            0,
            FLASH_SIZE,
            PagePerm::READ | PagePerm::EXEC | PagePerm::INIT,
        )
        .expect("re-enter xip");
    let exit3 = chip.run_instructions(1).expect("read alias");
    assert_eq!(exit3, SysExit::QuantumLimit);
    assert_eq!(reg_u32(&chip, "r2"), 0xcafe_babe);
    assert_eq!(read_u32(&chip, u64::from(VTOR_BASE)), 0xcafe_babe);
}

#[test]
fn psp_exception_return_and_hardfault_escalation() {
    let Some(dec) = load_cm33_decoder() else {
        return;
    };
    let mut chip = make_chip(0, dec, None, None, false);
    let hf_addr: u32 = 0x1000_0600;
    let isr2_addr: u32 = 0x1000_0640;
    write_vector(&mut chip, 3, hf_addr | 1);
    write_vector(&mut chip, 16 + 2, isr2_addr | 1);
    let scs = chip.cortex_m_scs().expect("scs");
    let _en = scs.with_lock_mut(|s| s.enable_irq(2));

    // Switch to PSP, run nop, then read unmapped 0x2008_2000 -> escalates to HardFault!
    let main_code = encode_thumb(&[
        0xf380, 0x8809, // msr psp, r0
        0xf381, 0x8814, // msr control, r1 (SPSEL=1)
        0xbf00, //         nop (IRQ 2 lands here)
        0x6813, //         ldr r3, [r2] (unmapped -> HardFault!)
    ]);
    let isr2_code = encode_thumb(&[
        0x4674, // mov r4, lr (expect 0xFFFF_FFFD)
        0x4770, // bx lr
    ]);
    let hf_code = encode_thumb(&[
        0x25aa, // movs r5, #0xaa
        0xbf00, // nop
    ]);
    chip.load_phys(u64::from(CODE_BASE), &main_code)
        .expect("main");
    chip.load_phys(u64::from(isr2_addr), &isr2_code)
        .expect("isr2");
    chip.load_phys(u64::from(hf_addr), &hf_code).expect("hf");
    chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot");
    chip.emu_mut()
        .set_reg("r0", u128::from(INIT_PSP))
        .expect("r0");
    chip.emu_mut().set_reg("r1", 2).expect("r1");
    chip.emu_mut().set_reg("r2", 0x2008_2000).expect("r2");

    let _e = chip.run_instructions(2).expect("switch psp");
    assert_eq!(reg_u32(&chip, "sp"), INIT_PSP);
    chip.cortex_m_raise_irq(2);
    let _e = chip.run_instructions(6).expect("run isr2 and fault");
    assert_eq!(reg_u32(&chip, "r4"), 0xffff_fffd);
    assert_eq!(reg_u32(&chip, "r5"), 0xaa);
    assert_eq!(chip.cortex_m_ipsr(), 3);
    assert_eq!(scs.with_lock(CortexMScs::bfar), Some(0x2008_2000));
}

#[test]
fn fast_exec_and_jit_parity() {
    let Some(procs) = find_ghidra_procs() else {
        return;
    };
    let cache = std::env::temp_dir().join("gndli_m33_test_isa_cache");
    let isa = LanguageRegistry::load_or_refresh_cached_with_options(
        &procs,
        &cache,
        "ARM:LE:32:v8-m",
        None,
        RegistryLoadOptions::fast_exec(),
    )
    .expect("load fast_exec");
    let dec = CortexMSysDecoder::wrap(Arc::new(isa));

    // Loop + ldrex/strex + mrs/msr primask + vadd.f32 under Tier-0 vs JIT in exec_only+hot_isa mode.
    let code = encode_thumb(&[
        0x2100, //         movs r1, #0
        0x220a, //         movs r2, #10
        0x1889, // loop:   adds r1, r1, r2
        0x3a01, //         subs r2, #1
        0xd1fc, //         bne loop
        0xf3ef, 0x8310, // mrs r3, primask -> 0
        0xb672, //         cpsid i
        0xf3ef, 0x8410, // mrs r4, primask -> 1
        0xf383, 0x8810, // msr primask, r3 -> 0
        0xe850, 0x5f00, // ldrex r5, [r0]
        0x1c6e, //         adds r6, r5, #1
        0xe840, 0x6700, // strex r7, r6, [r0] -> 0
        0xee30, 0x0a20, // vadd.f32 s0, s0, s1
        0xeefc, 0x1ac1, // vcvt.u32.f32 s3, s2
    ]);
    let mut results = Vec::new();
    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm");
        cfg.use_jit = use_jit;
        let mut chip = Chip::new(cfg, Arc::clone(&dec)).expect("chip");
        chip.map_ram(
            u64::from(VTOR_BASE),
            FLASH_SIZE,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("flash");
        chip.map_ram(
            u64::from(SRAM_BASE),
            SRAM_SIZE,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("sram");
        chip.enable_cortex_m(CortexMConfig {
            vtor: VTOR_BASE,
            trap_faults_to_host: true,
            ..CortexMConfig::default()
        })
        .expect("cm");
        chip.load_phys(u64::from(CODE_BASE), &code).expect("code");
        chip.load_phys(u64::from(SRAM_BASE), &99u32.to_le_bytes())
            .expect("sram init");
        chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
            .expect("boot");
        chip.emu_mut()
            .set_reg("r0", u128::from(SRAM_BASE))
            .expect("r0");
        chip.emu_mut()
            .set_reg("s0", u128::from(1.5f32.to_bits()))
            .expect("s0");
        chip.emu_mut()
            .set_reg("s1", u128::from(2.25f32.to_bits()))
            .expect("s1");
        chip.emu_mut()
            .set_reg("s2", u128::from(3_500_000_000.0f32.to_bits()))
            .expect("s2");
        let exit = chip.run_instructions(41).expect("run");
        assert_eq!(exit, SysExit::QuantumLimit, "use_jit={use_jit}");
        results.push([
            reg_u32(&chip, "r1"),
            reg_u32(&chip, "r3"),
            reg_u32(&chip, "r4"),
            reg_u32(&chip, "r5"),
            reg_u32(&chip, "r7"),
            reg_u32(&chip, "s0"),
            reg_u32(&chip, "s3"),
            read_u32(&chip, u64::from(SRAM_BASE)),
        ]);
    }
    assert_eq!(
        results[0],
        [
            55,
            0,
            1,
            99,
            0,
            3.75f32.to_bits(),
            3_500_000_000.0f32 as u32,
            100,
        ]
    );
    assert_eq!(results[0], results[1], "JIT diverged from Tier-0");
}
