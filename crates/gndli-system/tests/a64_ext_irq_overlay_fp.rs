// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end real-`AARCH64.sla` integration tests for:
//! 1. `UserOpOverlayScope::NonBuiltinUserOps` vs `AllUserOps` (`INTERCEPT_CALLOTHER` preservation).
//! 2. `INTERCEPT_A64_FP_CHECK` dynamic JIT elision (`CPACR_EL1.FPEN = 3` native Tier-2 FP execution
//!    vs `FPEN = 0` synchronous `EC = 0x07` trap).
//! 3. `Chip::flush_tlb_range` targeted VA invalidation, top-of-address-space wrap safety, and
//!    `> 256 KiB` full-flush fallback.
//! 4. External AArch64 `IRQ`/`FIQ` signal lines, `ISR_EL1.{F,I}` synchronization, `DAIFClr` unmask
//!    trap delivery inside narrow unmask windows, `set_a64_timer_routes_to_fiq` auto-deassertion
//!    without clobbering concurrent external FIQs, and `Chip::reset` cleanup.

#![cfg(all(feature = "jit", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, SharedRamRegion, UserOpContext, UserOpHandler, UserOpOutcome, Value};
use gndli_jit::{INTERCEPT_A64_FP_CHECK, INTERCEPT_CALLOTHER, JitConfig, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions, UserOpId};
use gndli_system::{
    Aarch64El3, Aarch64SysDecoder, Aarch64VaTranslator, Aarch64Vmsa, Chip, ChipConfig, ChipId,
    ChipTranslator, ExceptionLevel, PhysMem, SecurityState, SparsePhysMem, SysExit,
    UserOpOverlayScope,
};

const DRAM_BASE: u64 = 0x4000_0000;
const DRAM_SIZE: u64 = 0x0010_0000;
const L0_PA: u64 = DRAM_BASE;
const L1_PA: u64 = DRAM_BASE + 0x1000;
const L2_PA: u64 = DRAM_BASE + 0x2000;
const L3_PA: u64 = DRAM_BASE + 0x3000;
const CODE_PA: u64 = DRAM_BASE + 0x4000;
const DATA_A_PA: u64 = DRAM_BASE + 0x5000;
const DATA_B_PA: u64 = DRAM_BASE + 0x6000;
const VBAR_PA: u64 = DRAM_BASE + 0x8000;

const CODE_VA: u64 = 0x0000_0000_0010_0000;
const DATA_VA: u64 = 0x0000_0000_0010_1000;
const VBAR_VA: u64 = 0x0000_0000_0020_0000;

const TCR_4K_48B: u64 = 16;
const DESC_TABLE: u64 = 0x3;
const DESC_PAGE_RWX: u64 = (1 << 10) | 0x3;
const SCTLR_MMU_ON: u64 = 1;
const CPACR_FPEN_FULL: u64 = 3 << 20;
const DAIF_ALL_MASKED: u64 = 0x3c0;
const ISR_F_BIT: u64 = 1 << 6;
const ISR_I_BIT: u64 = 1 << 7;
const EC_FP_SIMD: u64 = 0x07;

const OP_MSR_DAIFCLR_F: u32 = 0xd503_41ff;
const OP_MSR_DAIFSET_IF: u32 = 0xd503_43df;
const OP_MRS_X0_ISR_EL1: u32 = 0xd538_c100;
const OP_MSR_CPACR_X0: u32 = 0xd518_1040;
const OP_ISB: u32 = 0xd503_3fdf;
const OP_FADD_D0_D0_D1: u32 = 0x1e61_2800;
const OP_SUB_X1_X1_1: u32 = 0xd100_0421;
const OP_CBNZ_X1_BACK_8: u32 = 0xb5ff_ffc1;
const OP_MSR_CNTP_CTL_XZR: u32 = 0xd51b_e23f;
const OP_LDR_X0_X2: u32 = 0xf940_0040;
const OP_MRS_X0_IMPDEF: u32 = 0xd53c_fa80; // mrs x0, s3_4_c15_c10_4
const OP_ERET: u32 = 0xd69f_03e0;
const OP_BRK_0: u32 = 0xd420_0000;

fn load_real_a64_isa() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = reg
            .load_language_with_options(
                "AARCH64:LE:64:v8A",
                Some("default"),
                RegistryLoadOptions::fast_exec(),
            )
            .expect("load aarch64");
        Arc::new(isa)
    }))
}

fn write_dram_words(dram: &SharedRamRegion, pa: u64, words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    dram.write_bytes_raw(pa - DRAM_BASE, &bytes)
        .expect("write words");
}

fn write_pte(dram: &SharedRamRegion, pa: u64, val: u64) {
    dram.write_bytes_raw(pa - DRAM_BASE, &val.to_le_bytes())
        .expect("write pte");
}

fn build_real_a64_chip(paged: bool) -> (Chip, SharedRamRegion) {
    let isa = Aarch64SysDecoder::wrap(load_real_a64_isa());
    let mut cfg = ChipConfig::new(ChipId(0), "a64-test");
    cfg.use_jit = true;
    let mut chip = Chip::new(cfg, isa).expect("chip");
    chip.set_use_jit_with_config(JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 3,
        },
        ..JitConfig::default()
    })
    .expect("jit");

    let dram = SharedRamRegion::new(DRAM_SIZE);
    chip.attach_shared_ram(DRAM_BASE, dram.clone())
        .expect("attach shared ram");
    chip.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El1,
        SecurityState::NonSecure,
    )));

    if paged {
        write_pte(&dram, L0_PA, L1_PA | DESC_TABLE);
        write_pte(&dram, L1_PA, L2_PA | DESC_TABLE);
        // L2 index 0 -> 0x0000_0000..0x0020_0000; L2 index 1 -> 0x0020_0000..0x0040_0000.
        let l3_vbar_pa = DRAM_BASE + 0x7000;
        write_pte(&dram, L2_PA, L3_PA | DESC_TABLE);
        write_pte(&dram, L2_PA + 8, l3_vbar_pa | DESC_TABLE);
        write_pte(&dram, L3_PA + (0x100 * 8), CODE_PA | DESC_PAGE_RWX);
        write_pte(&dram, L3_PA + (0x101 * 8), DATA_A_PA | DESC_PAGE_RWX);
        write_pte(&dram, l3_vbar_pa, VBAR_PA | DESC_PAGE_RWX);

        let mut vmsa = Aarch64Vmsa::new();
        vmsa.s1_enabled = true;
        vmsa.ttbr0_el1 = L0_PA;
        vmsa.tcr_el1 = TCR_4K_48B;
        let vmsa_arc = Arc::new(Mutex::new(vmsa));
        chip.set_translator(Some(ChipTranslator::Aarch64(Arc::new(
            Aarch64VaTranslator::new(vmsa_arc),
        ))));
        chip.set_auto_sync_paging(true);
        let emu = chip.emu_mut();
        emu.set_reg("ttbr0_el1", u128::from(L0_PA)).expect("ttbr0");
        emu.set_reg("tcr_el1", u128::from(TCR_4K_48B)).expect("tcr");
        emu.set_reg("sctlr_el1", u128::from(SCTLR_MMU_ON))
            .expect("sctlr");
        emu.set_reg("vbar_el1", u128::from(VBAR_VA)).expect("vbar");
    } else {
        chip.set_auto_sync_paging(true);
        chip.emu_mut()
            .set_reg("vbar_el1", u128::from(VBAR_PA))
            .expect("vbar");
    }

    let space = chip.default_space();
    let start_pc = if paged { CODE_VA } else { CODE_PA };
    {
        let emu = chip.emu_mut();
        emu.set_reg("currentel", 0x4).expect("currentel");
        emu.set_reg("spsel", 1).expect("spsel");
        emu.set_reg("daif", u128::from(DAIF_ALL_MASKED))
            .expect("daif");
        emu.set_reg("cpacr_el1", u128::from(CPACR_FPEN_FULL))
            .expect("cpacr");
        emu.set_reg("sp", u128::from(DRAM_BASE + 0x2_0000))
            .expect("sp");
        emu.set_pc(Address::new(space, start_pc));
    }
    let _synced = chip.sync_a64_generic_timers(0);
    // Prime FP control state so CPACR_EL1.FPEN=3 is reflected before first JIT compile.
    (chip, dram)
}

struct ImpdefCountingOverlay {
    hits: Arc<AtomicUsize>,
    fallback: Box<dyn UserOpHandler>,
}

impl UserOpHandler for ImpdefCountingOverlay {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        if matches!(name, "UnkSytemRegRead" | "UnkSystemRegRead") {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                0x1234_5678_9abc_def0,
                out_size.unwrap_or(8),
            ))));
        }
        self.fallback.handle(user_op, name, args, out_size, ctx)
    }
}

#[test]
fn user_op_overlay_scope_preserves_builtin_jit_lowering() {
    let (mut chip, dram) = build_real_a64_chip(false);
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);

    chip.install_user_op_overlay_scoped(UserOpOverlayScope::NonBuiltinUserOps, move |fallback| {
        Box::new(ImpdefCountingOverlay {
            hits: hits_clone,
            fallback,
        })
    });
    assert_eq!(
        chip.jit().expect("jit").intercept_mask() & INTERCEPT_CALLOTHER,
        0,
        "NonBuiltinUserOps must keep INTERCEPT_CALLOTHER clear"
    );

    write_dram_words(&dram, CODE_PA, &[OP_MRS_X0_IMPDEF, OP_BRK_0]);
    let space = chip.default_space();
    chip.emu_mut()
        .add_breakpoint(Address::new(space, CODE_PA + 4));
    let exit = chip.run_instructions(8).expect("run");
    assert!(
        matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == CODE_PA + 4),
        "got {exit:?}"
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(
        chip.emu().get_reg("x0").expect("x0") as u64,
        0x1234_5678_9abc_def0
    );

    // Switching to AllUserOps must arm INTERCEPT_CALLOTHER.
    let hits2 = Arc::clone(&hits);
    chip.install_user_op_overlay_scoped(UserOpOverlayScope::AllUserOps, move |fallback| {
        Box::new(ImpdefCountingOverlay {
            hits: hits2,
            fallback,
        })
    });
    assert_ne!(
        chip.jit().expect("jit").intercept_mask() & INTERCEPT_CALLOTHER,
        0,
        "AllUserOps must set INTERCEPT_CALLOTHER"
    );
}

#[test]
fn a64_fp_check_elided_when_enabled_and_traps_ec07_when_disabled() {
    let (mut chip, dram) = build_real_a64_chip(false);
    // Run an FP loop with CPACR_EL1.FPEN=3 -> runs natively in Tier-2 with INTERCEPT_A64_FP_CHECK clear.
    write_dram_words(
        &dram,
        CODE_PA,
        &[
            OP_FADD_D0_D0_D1,
            OP_SUB_X1_X1_1,
            OP_CBNZ_X1_BACK_8,
            OP_MSR_CPACR_X0,
            OP_ISB,
            OP_FADD_D0_D0_D1,
            OP_BRK_0,
        ],
    );
    // Put a BRK at the EL1h synchronous vector (VBAR_PA + 0x200) to catch EC=0x07 cleanly.
    write_dram_words(&dram, VBAR_PA + 0x200, &[OP_BRK_0]);
    let space = chip.default_space();
    chip.emu_mut()
        .add_breakpoint(Address::new(space, VBAR_PA + 0x200));
    {
        let emu = chip.emu_mut();
        emu.set_reg("d0", u128::from(1.0f64.to_bits())).expect("d0");
        emu.set_reg("d1", u128::from(0.5f64.to_bits())).expect("d1");
        emu.set_reg("x1", 10).expect("x1");
        emu.set_reg("x0", 0).expect("x0 = CPACR_EL1 FPEN=0");
    }

    let exit = chip.run_instructions(200).expect("run");
    assert!(
        matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == VBAR_PA + 0x200),
        "got {exit:?}"
    );
    // Loop ran 10 iterations of 1.0 + 0.5*10 = 6.0 before FPEN=0 trapped the post-ISB fadd.
    let d0_val = f64::from_bits(chip.emu().get_reg("d0").expect("d0") as u64);
    let x1_val = chip.emu().get_reg("x1").expect("x1") as u64;
    let elr = chip.emu().get_reg("elr_el1").expect("elr_el1") as u64;
    let esr = chip.emu().get_reg("esr_el1").expect("esr_el1") as u64;
    let stats = chip.jit().expect("jit").stats();
    assert!(
        (d0_val - 6.0).abs() < 1e-12,
        "expected 6.0, got {d0_val} (x1={x1_val}, elr={elr:#x}, esr={esr:#x}, icount={}, stats={stats:?})",
        chip.emu().icount()
    );
    // Trapped into EL1h sync handler (VBAR_PA + 0x200) with EC = 0x07.
    let esr = chip.emu().get_reg("esr_el1").expect("esr_el1") as u64;
    assert_eq!(esr >> 26, EC_FP_SIMD, "expected EC=0x07, got {esr:#x}");
    assert_eq!(
        chip.emu().get_reg("elr_el1").expect("elr_el1") as u64,
        CODE_PA + 20,
        "ELR_EL1 must point to the post-ISB trapping fadd"
    );
    assert_ne!(
        chip.jit().expect("jit").intercept_mask() & INTERCEPT_A64_FP_CHECK,
        0,
        "INTERCEPT_A64_FP_CHECK must be armed after FPEN=0"
    );
    assert!(
        chip.jit().expect("jit").stats().tier2_insns > 0,
        "FP loop under FPEN=3 must compile and execute in Tier-2"
    );
}

#[test]
fn flush_tlb_range_invalidates_remapped_va_and_handles_edge_bounds() {
    let (mut chip, dram) = build_real_a64_chip(true);
    let val_a: u64 = 0x1111_2222_3333_4444;
    let val_b: u64 = 0x5555_6666_7777_8888;
    dram.write_bytes_raw(DATA_A_PA - DRAM_BASE, &val_a.to_le_bytes())
        .expect("data_a");
    dram.write_bytes_raw(DATA_B_PA - DRAM_BASE, &val_b.to_le_bytes())
        .expect("data_b");
    write_dram_words(&dram, CODE_PA, &[OP_LDR_X0_X2, OP_BRK_0]);
    chip.emu_mut()
        .set_reg("x2", u128::from(DATA_VA))
        .expect("x2");

    let _exit = chip.run_instructions(8).expect("first load");
    assert_eq!(chip.emu().get_reg("x0").expect("x0") as u64, val_a);

    // Remap DATA_VA -> DATA_B_PA and invalidate only that single 4 KiB page.
    write_pte(&dram, L3_PA + (0x101 * 8), DATA_B_PA | DESC_PAGE_RWX);
    chip.flush_tlb_range(DATA_VA, 0x1000).expect("flush range");
    let space = chip.default_space();
    chip.emu_mut().set_pc(Address::new(space, CODE_VA));
    let _exit = chip.run_instructions(8).expect("second load");
    assert_eq!(
        chip.emu().get_reg("x0").expect("x0") as u64,
        val_b,
        "targeted flush_tlb_range must expose remapped backing page"
    );

    // Boundary checks: zero length, top-of-u64 wrap safety, and > 256 KiB full-flush fallback.
    chip.flush_tlb_range(DATA_VA, 0).expect("len=0");
    chip.flush_tlb_range(u64::MAX - 0xfff, 0x1000)
        .expect("top-page wrap safe");
    chip.flush_tlb_range(DATA_VA, 512 * 1024)
        .expect("large fallback");

    // Sanity check SparsePhysMem unused warning avoidance via a quick 1-page roundtrip.
    let mut phys = SparsePhysMem::new();
    phys.write_u64_le(0x1000, val_b).expect("phys write");
    assert_eq!(phys.read_u64_le(0x1000).expect("phys read"), val_b);
}

#[test]
fn external_fiq_irq_lines_isr_el1_daifclr_unmask_and_timer_routing() {
    let (mut chip, dram) = build_real_a64_chip(false);
    chip.set_a64_timer_routes_to_fiq(Some(30));

    // Main code: read ISR_EL1 (must see F=1), unmask F for 1 insn (`msr daifclr, #1`), remask,
    // then read ISR_EL1 again (after FIQ handler disarms timer and ERETs -> must see 0).
    write_dram_words(
        &dram,
        CODE_PA,
        &[
            OP_MRS_X0_ISR_EL1,
            OP_MSR_DAIFCLR_F,
            OP_MSR_DAIFSET_IF,
            OP_MRS_X0_ISR_EL1,
            OP_BRK_0,
        ],
    );
    // EL1h FIQ vector (VBAR_PA + 0x300): disable CNTP_CTL_EL0 and ERET.
    write_dram_words(&dram, VBAR_PA + 0x300, &[OP_MSR_CNTP_CTL_XZR, OP_ERET]);

    // Arm physical timer already expired while DAIF masks FIQ.
    {
        let emu = chip.emu_mut();
        emu.set_reg("cntp_cval_el0", 0).expect("cval");
        emu.set_reg("cntp_ctl_el0", 1).expect("ctl");
    }
    let pending = chip.sync_a64_generic_timers(10);
    assert!(pending.physical_el1);
    assert_eq!(
        chip.emu().get_reg("isr_el1").expect("isr_el1") as u64,
        ISR_F_BIT,
        "expired timer routed to FIQ must assert ISR_EL1.F"
    );

    let space = chip.default_space();
    chip.emu_mut()
        .add_breakpoint(Address::new(space, CODE_PA + 16));
    let exit = chip.run_instructions(64).expect("run");
    assert!(
        matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == CODE_PA + 16),
        "got {exit:?}"
    );
    assert_eq!(
        chip.irq_count(),
        1,
        "DAIFClr #1 must trap and deliver exactly 1 timer FIQ without spurious re-entry on ERET"
    );
    assert_eq!(
        chip.emu().get_reg("x0").expect("post-eret isr_el1") as u64,
        0,
        "disarming timer inside FIQ handler must clear ISR_EL1.F before post-ERET read"
    );

    // Composability: external FIQ line must NOT be clobbered when timer is disarmed,
    // external IRQ sets ISR_EL1.I independently, and Chip::reset clears both lines.
    chip.set_a64_external_fiq_line(Some(99));
    let _p = chip.sync_a64_generic_timers(100);
    assert_eq!(
        chip.emu().get_reg("isr_el1").expect("ext fiq preserved") as u64,
        ISR_F_BIT,
        "timer deassertion must not clobber a concurrent external FIQ line"
    );
    chip.set_a64_external_irq_line(Some(77));
    assert_eq!(
        chip.emu().get_reg("isr_el1").expect("both F and I") as u64,
        ISR_F_BIT | ISR_I_BIT
    );
    chip.reset().expect("reset");
    assert_eq!(chip.emu().get_reg("isr_el1").expect("cleared") as u64, 0);
}

#[test]
fn a64_timer_icount_shift_and_offset_scaling() {
    let (mut chip, dram) = build_real_a64_chip(false);
    chip.set_a64_timer_icount_shift(7);
    assert_eq!(chip.a64_timer_icount_shift(), 7);
    assert_eq!(chip.a64_timer_ticks(), 0);

    // Run 450 instructions of a 3-insn loop (`isb; sub x1, x1, #1; cbnz x1, -8`); with shift=7
    // (divide by 128), timer advances ~3 ticks.
    write_dram_words(
        &dram,
        CODE_PA,
        &[OP_ISB, OP_SUB_X1_X1_1, OP_CBNZ_X1_BACK_8, OP_BRK_0],
    );
    chip.emu_mut().set_reg("x1", 150).expect("x1");
    let space = chip.default_space();
    chip.emu_mut()
        .add_breakpoint(Address::new(space, CODE_PA + 12));
    let exit = chip.run_instructions(600).expect("run");
    assert!(matches!(exit, SysExit::Breakpoint { .. }), "got {exit:?}");
    let icount = chip.emu().icount();
    assert!(icount >= 256, "expected >= 256 insns, got {icount}");
    assert_eq!(chip.a64_timer_ticks(), icount >> 7);

    // Advancing timer offset (for WFI fast-forward) must not inflate icount and must sync counters.
    let before_icount = chip.emu().icount();
    chip.advance_a64_timer_offset(10_000);
    let ticks = chip.a64_timer_ticks();
    assert_eq!(ticks, (before_icount >> 7) + 10_000);
    assert_eq!(chip.emu().icount(), before_icount);
    let _pending = chip.sync_a64_generic_timers(ticks);
    assert_eq!(
        chip.emu().get_reg("cntpct_el0").expect("cntpct") as u64,
        ticks
    );
    assert_eq!(
        chip.emu().get_reg("cntvct_el0").expect("cntvct") as u64,
        ticks
    );

    // Chip::reset clears the timer offset back to 0 while keeping the configured shift.
    chip.reset().expect("reset");
    assert_eq!(chip.a64_timer_icount_shift(), 7);
    assert_eq!(chip.a64_timer_ticks(), chip.emu().icount() >> 7);
    assert!(chip.a64_timer_ticks() < 10_000);
}

#[test]
fn a64_subpage_ttbr0_pan_ldtr_sttr_and_eretaa_el0_svc_roundtrip() {
    use gndli_emu::{PacAlgorithm, PacConfig, PacKey, PacKeys, pacia};

    let isa = Aarch64SysDecoder::wrap(load_real_a64_isa());
    let mut cfg = ChipConfig::new(ChipId(0), "a64-el0-surt");
    cfg.use_jit = true;
    let mut chip = Chip::new(cfg, isa).expect("chip");
    let dram = SharedRamRegion::new(0x0020_0000);
    chip.attach_shared_ram(DRAM_BASE, dram.clone())
        .expect("attach dram");
    chip.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El1,
        SecurityState::NonSecure,
    )));

    // Configure 16 KiB granule with T0SZ = 21 (43-bit VA, start_level = 1, 128-entry / 1 KiB root)
    // placed at a subpage-aligned (+0x400) offset inside a 16 KiB frame, plus T1SZ = 25 (39-bit VA).
    let surt_frame_pa = DRAM_BASE + 0x1_0000;
    let subroot_pa = surt_frame_pa + 0x400; // subpage index 1 (NOT 16 KiB aligned!)
    let u_l2_pa = DRAM_BASE + 0x1_4000;
    let u_l3_pa = DRAM_BASE + 0x1_8000;
    let u_code_pa = DRAM_BASE + 0x1_c000;
    let u_data_pa = DRAM_BASE + 0x2_0000;
    let k_l1_pa = DRAM_BASE + 0x2_4000;
    let k_l2_pa = DRAM_BASE + 0x2_8000;
    let k_l3_pa = DRAM_BASE + 0x2_c000;
    let k_code_pa = DRAM_BASE + 0x3_0000;
    let k_vbar_pa = DRAM_BASE + 0x3_4000;
    let k_priv_pa = DRAM_BASE + 0x3_8000;

    let u_code_va: u64 = 0x0000_0000_0000_4000; // L3 index 1
    let u_data_va: u64 = 0x0000_0000_0000_8000; // L3 index 2
    let k_code_va: u64 = 0xffff_ff80_0000_4000; // TTBR1 L1=0, L2=0, L3=1
    let k_vbar_va: u64 = 0xffff_ff80_0000_8000; // TTBR1 L3=2
    let k_priv_va: u64 = 0xffff_ff80_0000_c000; // TTBR1 L3=3 (EL1-only)

    // AP[2:1] = 0b01 -> EL1&EL0 RW (PXN implicitly set); AP[2:1] = 0b11 -> EL1&EL0 RO (executable at EL0).
    let desc_u_rx = (1 << 10) | (0b11 << 6) | 0x3;
    let desc_u_rw = (1 << 10) | (0b01 << 6) | (1 << 54) | 0x3;
    let desc_k_rwx = (1 << 10) | (1 << 54) | 0x3; // EL1 RWX, UXN=1

    write_pte(&dram, subroot_pa, u_l2_pa | DESC_TABLE);
    write_pte(&dram, u_l2_pa, u_l3_pa | DESC_TABLE);
    write_pte(&dram, u_l3_pa + 8, u_code_pa | desc_u_rx);
    write_pte(&dram, u_l3_pa + 16, u_data_pa | desc_u_rw);

    write_pte(&dram, k_l1_pa, k_l2_pa | DESC_TABLE);
    write_pte(&dram, k_l2_pa, k_l3_pa | DESC_TABLE);
    write_pte(&dram, k_l3_pa + 8, k_code_pa | desc_k_rwx);
    write_pte(&dram, k_l3_pa + 16, k_vbar_pa | desc_k_rwx);
    write_pte(&dram, k_l3_pa + 24, k_priv_pa | desc_k_rwx);

    let initial_user_word: u64 = 0xfeed_face_cafe_beef;
    let updated_user_word: u64 = 0x1122_3344_5566_7788;
    write_pte(&dram, u_data_pa, initial_user_word);
    write_pte(&dram, k_priv_pa, 0xdead_beef_0000_0001);

    // TCR_EL1: T0SZ=21, TG0=16K (0b10<<14), T1SZ=25 (25<<16), TG1=16K (0b01<<30).
    let tcr_16k = 21u64 | (0b10u64 << 14) | (25u64 << 16) | (0b01u64 << 30);
    let sctlr_en = SCTLR_MMU_ON | (1u64 << 31); // M=1, EnIA=1

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.ttbr0_el1 = subroot_pa;
    vmsa.ttbr1_el1 = k_l1_pa;
    vmsa.tcr_el1 = tcr_16k;
    vmsa.pan = true;
    chip.set_translator(Some(ChipTranslator::Aarch64(Arc::new(
        Aarch64VaTranslator::new(Arc::new(Mutex::new(vmsa))),
    ))));
    chip.set_auto_sync_paging(true);

    // Configure QARMA3 PAC keys so ERETAA authenticates ELR_EL1 against SP_EL1.
    let pac = &mut chip.emu_mut().cpu_mut().pac;
    pac.config = PacConfig {
        algorithm: PacAlgorithm::Qarma3,
        bottom_pac_bit: 47,
        tbi_data: false,
        tbi_inst: false,
    };
    pac.keys = PacKeys {
        apia: PacKey::new(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
        ..PacKeys::default()
    };
    let pac_snapshot = *pac;
    let k_sp: u64 = k_priv_va + 0x2000;
    let u_sp: u64 = u_data_va + 0x2000;
    let signed_u_code = pacia(u_code_va, k_sp, &pac_snapshot);
    assert_ne!(signed_u_code, u_code_va);

    // EL1 code (with PAN=1):
    //   ldtr x3, [x2]       ; reads initial_user_word via EL0 perms under PAN=1
    //   sttr x4, [x2]       ; writes updated_user_word via EL0 perms under PAN=1
    //   eretaa              ; authenticates ELR_EL1 with APIA+SP_EL1 and drops to EL0t
    const OP_LDTR_X3_X2: u32 = 0xf840_0843;
    const OP_STTR_X4_X2: u32 = 0xf800_0844;
    const OP_ERETAA: u32 = 0xd69f_0bff;
    const OP_LDR_X5_X2: u32 = 0xf940_0045;
    const OP_SVC_80: u32 = 0xd400_1001;

    write_dram_words(&dram, k_code_pa, &[OP_LDTR_X3_X2, OP_STTR_X4_X2, OP_ERETAA]);
    // EL0 code: load updated_user_word from u_data_va into x5, then trap back to EL1h via SVC #0x80.
    write_dram_words(&dram, u_code_pa, &[OP_LDR_X5_X2, OP_SVC_80]);
    // Lower-EL sync vector (VBAR_EL1 + 0x400): BRK #0.
    write_dram_words(&dram, k_vbar_pa + 0x400, &[OP_BRK_0]);

    let space = chip.default_space();
    chip.emu_mut()
        .add_breakpoint(Address::new(space, k_vbar_va + 0x400));
    {
        let emu = chip.emu_mut();
        emu.set_reg("ttbr0_el1", u128::from(subroot_pa))
            .expect("ttbr0");
        emu.set_reg("ttbr1_el1", u128::from(k_l1_pa))
            .expect("ttbr1");
        emu.set_reg("tcr_el1", u128::from(tcr_16k)).expect("tcr");
        emu.set_reg("sctlr_el1", u128::from(sctlr_en))
            .expect("sctlr");
        emu.set_reg("vbar_el1", u128::from(k_vbar_va))
            .expect("vbar");
        emu.set_reg("currentel", 0x4).expect("currentel");
        emu.set_reg("spsel", 1).expect("spsel");
        emu.set_reg("pan", 1).expect("pan");
        emu.set_reg("sp", u128::from(k_sp)).expect("sp");
        emu.set_reg("sp_el0", u128::from(u_sp)).expect("sp_el0");
        emu.set_reg("elr_el1", u128::from(signed_u_code))
            .expect("elr");
        emu.set_reg("spsr_el1", 0).expect("spsr EL0t");
        emu.set_reg("x2", u128::from(u_data_va)).expect("x2");
        emu.set_reg("x4", u128::from(updated_user_word))
            .expect("x4");
        emu.set_pc(Address::new(space, k_code_va));
    }

    let exit = chip.run_instructions(64).expect("run");
    assert!(
        matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == k_vbar_va + 0x400),
        "expected Lower-EL sync vector breakpoint, got {exit:?}"
    );
    assert_eq!(
        chip.emu().get_reg("x3").expect("x3") as u64,
        initial_user_word,
        "LDTR must read EL0 page under PAN=1"
    );
    assert_eq!(
        chip.emu().get_reg("x5").expect("x5") as u64,
        updated_user_word,
        "EL0 must observe STTR write through subpage-aligned 1 KiB TTBR0 root"
    );
    assert_eq!(
        chip.emu().get_reg("esr_el1").expect("esr") as u64 >> 26,
        0x15,
        "SVC #0x80 from EL0 must report EC=0x15"
    );
    assert_eq!(
        chip.emu().get_reg("esr_el1").expect("esr") as u64 & 0xffff,
        0x80
    );
    assert_eq!(
        chip.emu().get_reg("elr_el1").expect("elr") as u64,
        u_code_va + 8
    );
    assert_eq!(chip.emu().get_reg("sp").expect("sp") as u64, k_sp);
    assert_eq!(chip.emu().get_reg("sp_el0").expect("sp_el0") as u64, u_sp);

    // Verify STTR on an EL0-RO page faults under PAN=1 (true EL0 write permission check),
    // and plain LDR on an EL0 page still faults (PAN is never bypassed for normal loads).
    const OP_LDR_X3_X2: u32 = 0xf940_0043;
    write_dram_words(&dram, k_code_pa + 16, &[OP_STTR_X4_X2, OP_BRK_0]);
    write_dram_words(&dram, k_code_pa + 24, &[OP_LDR_X3_X2, OP_BRK_0]);
    write_dram_words(&dram, k_vbar_pa + 0x200, &[OP_BRK_0]);
    chip.emu_mut()
        .add_breakpoint(Address::new(space, k_vbar_va + 0x200));
    {
        let emu = chip.emu_mut();
        emu.set_reg("x2", u128::from(u_code_va)).expect("x2 el0 ro");
        emu.set_reg("pan", 1).expect("pan");
        emu.set_pc(Address::new(space, k_code_va + 16));
    }
    let sttr_fault = chip.run_instructions(16).expect("run sttr ro fault");
    assert!(
        matches!(sttr_fault, SysExit::Breakpoint { addr, .. } if addr.offset == k_vbar_va + 0x200),
        "STTR on EL0-RO page must trap to EL1h Data Abort, got {sttr_fault:?}"
    );
    let sttr_esr = chip.emu().get_reg("esr_el1").expect("esr") as u64;
    assert_eq!(sttr_esr >> 26, 0x25, "expected EC=0x25, got {sttr_esr:#x}");
    assert_ne!(sttr_esr & (1 << 6), 0, "STTR fault must set WnR=1");

    {
        let emu = chip.emu_mut();
        emu.set_reg("x2", u128::from(u_data_va)).expect("x2 el0 rw");
        emu.set_reg("pan", 1).expect("pan");
        emu.set_pc(Address::new(space, k_code_va + 24));
    }
    let pan_fault = chip.run_instructions(16).expect("run pan ldr fault");
    assert!(
        matches!(pan_fault, SysExit::Breakpoint { addr, .. } if addr.offset == k_vbar_va + 0x200),
        "plain LDR on EL0 page under PAN=1 must trap to EL1h Data Abort, got {pan_fault:?}"
    );
    let pan_esr = chip.emu().get_reg("esr_el1").expect("esr") as u64;
    assert_eq!(pan_esr >> 26, 0x25, "expected EC=0x25, got {pan_esr:#x}");
}

#[test]
fn a64_shared_system_counter_monotonic_across_smp_chips() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let isa = Aarch64SysDecoder::wrap(load_real_a64_isa());
    let shared = Arc::new(AtomicU64::new(0));
    let mut cpu0 =
        Chip::new(ChipConfig::new(ChipId(0), "a64-smp-0"), Arc::clone(&isa)).expect("c0");
    let mut cpu1 = Chip::new(ChipConfig::new(ChipId(1), "a64-smp-1"), isa).expect("c1");
    let dram = SharedRamRegion::new(0x0002_0000);
    cpu0.attach_shared_ram(DRAM_BASE, dram.clone())
        .expect("ram0");
    cpu1.attach_shared_ram(DRAM_BASE, dram.clone())
        .expect("ram1");
    // Simple NOP loop at DRAM_BASE.
    const OP_NOP: u32 = 0xd503_201f;
    const OP_B_BACK: u32 = 0x17ff_ffff;
    write_dram_words(&dram, DRAM_BASE, &[OP_NOP, OP_B_BACK]);

    for c in [&mut cpu0, &mut cpu1] {
        c.set_auto_sync_paging(true);
        c.set_a64_timer_icount_shift(2);
        c.set_a64_shared_system_counter(Some(Arc::clone(&shared)));
        let sp = c.default_space();
        c.emu_mut().set_pc(Address::new(sp, DRAM_BASE));
    }

    // Advance cpu0 well ahead of cpu1; cpu1 must observe >= cpu0's ticks (never regress).
    let _e0 = cpu0.run_instructions(400).expect("run cpu0");
    let t0 = cpu0.a64_timer_ticks();
    assert!(t0 >= 100, "expected cpu0 ticks >= 100, got {t0}");
    let _p1 = cpu1.sync_a64_generic_timers(shared.load(Ordering::Acquire));
    let t1 = cpu1.a64_timer_ticks();
    assert!(t1 >= t0, "cpu1 timer regressed: {t1} < {t0}");
    assert_eq!(cpu1.emu().get_reg("cntvct_el0").expect("cntvct") as u64, t1);
}
