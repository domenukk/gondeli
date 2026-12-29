// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cortex-M33 JIT fast-path parity & `ChipFastMmio` soundness integration tests:
//! - Conditional `IT`-block returns (`popge {r4, pc}`, `bxeq lr`) and `IT`-block `vcvt.{s,u}32.f32`,
//! - Pure 64-bit `USAT`/`SSAT`/`QADD`/`QDADD`/`QSUB`/`QDSUB` + sticky APSR.Q parity,
//! - Non-strict IEEE-754 float fast path (`strict_softfloat = false`) on normal + subnormal ops,
//! - Cross-page `StoreRamSpan` (`push.w {r4-r7}`) both succeeding and faulting cleanly,
//! - `ChipFastMmio` forwarding live `priv_level()` and bypassing when a user `CodeInjector` is set.

#![forbid(unsafe_code)]

use core::any::Any;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gndli_core::Address;
use gndli_emu::{CodeInjector, PagePerm, SharedRamRegion};
use gndli_sleigh::{Decoder, ExecutionFidelity, LanguageRegistry, RegistryLoadOptions};
use gndli_system::periph::cortex_m::{CortexMConfig, CortexMSysDecoder};
use gndli_system::{BusError, BusTxn, Chip, ChipConfig, ChipId, Peripheral, SysExit};

const VTOR_BASE: u32 = 0x1000_0000;
const FLASH_SIZE: u64 = 0x0001_0000;
const SRAM_BASE: u32 = 0x2000_0000;
const SRAM_SIZE: u64 = 0x0001_0000;
const CODE_BASE: u32 = 0x1000_0200;
const INIT_SP: u32 = 0x2000_7008;
const MMIO_BASE: u64 = 0x4001_0000;
const MMIO_SIZE: u64 = 0x1000;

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

fn load_fast_cm33_decoder() -> Option<Arc<dyn Decoder>> {
    let procs = find_ghidra_procs()?;
    let cache = std::env::temp_dir().join("gndli_m33_test_isa_cache");
    let isa = LanguageRegistry::load_or_refresh_cached_with_options(
        &procs,
        &cache,
        "ARM:LE:32:v8-m",
        None,
        RegistryLoadOptions::fast_exec(),
    )
    .expect("load ARM:LE:32:v8-m fast_exec");
    Some(CortexMSysDecoder::wrap_with_options(
        Arc::new(isa),
        true,
        false,
    ))
}

fn encode_thumb(halfwords: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(halfwords.len() * 2);
    for &hw in halfwords {
        out.extend_from_slice(&hw.to_le_bytes());
    }
    out
}

fn reg_u32(chip: &Chip, name: &str) -> u32 {
    chip.emu().get_reg(name).expect("get_reg") as u32
}

fn read_u32(chip: &Chip, addr: u64) -> u32 {
    let mut buf = [0u8; 4];
    chip.read_phys(addr, &mut buf).expect("read_phys");
    u32::from_le_bytes(buf)
}

#[test]
fn cortex_m33_jit_it_returns_dsp_sat_nonstrict_fp_and_cross_page_span_parity() {
    let Some(dec) = load_fast_cm33_decoder() else {
        return;
    };

    // Main loop calls helper at +0x40 (testing IT conditional `bxeq lr` and `popge {r4, pc}`),
    // runs saturating DSP ops (USAT/SSAT/QADD/QDADD/QSUB/QDSUB), IT-block VCVT, non-strict
    // subnormal float multiply/add/div/sqrt, and a cross-page `push.w {r4, r5, r6, r7}` straddling
    // `0x2000_7000` (INIT_SP = 0x2000_7008 -> writes [0x2000_6ff8..0x2000_7008]).
    let main_code = encode_thumb(&[
        // Loop 40 times so Tier-1 -> Tier-2 promotion and T2 -> IT(T2) chaining both fire.
        0x2028, // 0x00: movs r0, #40
        // loop (0x02):
        0xe92d, 0x00f0, // 0x02: push.w {r4, r5, r6, r7} (crosses 0x2000_7000!)
        0xe8bd, 0x00f0, // 0x06: pop.w  {r4, r5, r6, r7}
        0xfa83, 0xf182, // 0x0a: qadd  r1, r2, r3
        0xfa83, 0xf892, // 0x0e: qdadd r8, r2, r3
        0xfa82, 0xf9a3, // 0x12: qsub  r9, r3, r2
        0xfa82, 0xfab3, // 0x16: qdsub r10, r3, r2
        0xf305, 0x0407, // 0x1a: ssat  r4, #8, r5
        0xf385, 0x0b07, // 0x1e: usat  r11, #7, r5
        0xee20, 0x0a20, // 0x22: vmul.f32 s0, s0, s1 (subnormal-producing/preserving)
        0xee30, 0x0a81, // 0x26: vadd.f32 s0, s0, s2
        0xee80, 0x0a01, // 0x2a: vdiv.f32 s0, s0, s1
        0xeeb1, 0x1ac0, // 0x2e: vsqrt.f32 s3, s0
        0x2805, // 0x32: cmp r0, #5
        0xbfc8, // 0x34: it gt
        0xeefc, 0x2ac1, // 0x36: vcvtgt.u32.f32 s4, s3
        0xf000, 0xf803, // 0x3a: bl +0x44 (calls helper at 0x244)
        0x3801, // 0x3e: subs r0, #1
        0xd1df, // 0x40: bne loop (0x02)
        0xbf00, // 0x42: nop (sentinel end)
        // helper (0x44): tests IT `bxeq lr` (taken on r0==10) and `popge {r4, pc}` (taken on r0>=2)
        0x280a, // 0x44: cmp r0, #10
        0xbf08, // 0x46: it eq
        0x4770, // 0x48: bxeq lr
        0xb510, // 0x4a: push {r4, lr}
        0x2802, // 0x4c: cmp r0, #2
        0xbfa8, // 0x4e: it ge
        0xbd10, // 0x50: popge {r4, pc}
        0xbd10, // 0x52: pop {r4, pc}
    ]);

    let mut snaps = Vec::new();
    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm33");
        cfg.use_jit = use_jit;
        let mut chip = Chip::new(cfg, Arc::clone(&dec)).expect("chip");
        chip.map_ram(
            u64::from(VTOR_BASE),
            FLASH_SIZE,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("flash");
        let sram = SharedRamRegion::new(SRAM_SIZE);
        chip.attach_shared_ram(u64::from(SRAM_BASE), sram)
            .expect("shared sram");
        chip.enable_cortex_m(CortexMConfig {
            vtor: VTOR_BASE,
            trap_faults_to_host: true,
            ..CortexMConfig::default()
        })
        .expect("enable cortex-m");
        // Disable strict softfloat to exercise the non-bailing IEEE-754 JIT float fast path.
        chip.emu_mut().cpu_mut().fp.strict_softfloat = false;

        chip.load_phys(u64::from(CODE_BASE), &main_code)
            .expect("code");
        chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
            .expect("boot");

        chip.emu_mut().set_reg("r2", 0x6000_0000).expect("r2");
        chip.emu_mut().set_reg("r3", 0x3000_0000).expect("r3");
        chip.emu_mut().set_reg("r4", 0x1111_1111).expect("r4");
        chip.emu_mut().set_reg("r5", 200).expect("r5");
        chip.emu_mut().set_reg("r6", 0x3333_3333).expect("r6");
        chip.emu_mut().set_reg("r7", 0x4444_4444).expect("r7");
        // Start s0 at a subnormal f32 so both subnormal and normal arithmetic run.
        chip.emu_mut()
            .set_reg("s0", u128::from(f32::from_bits(0x0000_0100).to_bits()))
            .expect("s0");
        chip.emu_mut()
            .set_reg("s1", u128::from(0.5f32.to_bits()))
            .expect("s1");
        chip.emu_mut()
            .set_reg("s2", u128::from(1.25f32.to_bits()))
            .expect("s2");

        let end_pc = u64::from(CODE_BASE) + 0x42;
        let space = chip.emu().isa_info().default_space;
        chip.emu_mut().add_breakpoint(Address::new(space, end_pc));
        let exit = chip.run_instructions(5_000).expect("run");
        assert!(
            matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == end_pc),
            "use_jit={use_jit} did not reach sentinel end; exit={exit:?}"
        );
        snaps.push([
            reg_u32(&chip, "r0"),
            reg_u32(&chip, "r1"),
            reg_u32(&chip, "r4"),
            reg_u32(&chip, "r8"),
            reg_u32(&chip, "r9"),
            reg_u32(&chip, "r10"),
            reg_u32(&chip, "r11"),
            reg_u32(&chip, "Q"),
            reg_u32(&chip, "s0"),
            reg_u32(&chip, "s3"),
            reg_u32(&chip, "s4"),
            reg_u32(&chip, "sp"),
            read_u32(&chip, u64::from(INIT_SP) - 16),
            read_u32(&chip, u64::from(INIT_SP) - 4),
        ]);
    }
    assert_eq!(snaps[0], snaps[1], "JIT diverged from Tier-0");
    assert_eq!(snaps[0][1], 0x7fff_ffff, "qadd saturated");
    assert_eq!(snaps[0][2], 127, "ssat #8");
    assert_eq!(snaps[0][6], 127, "usat #7");
    assert_eq!(snaps[0][7], 1, "sticky Q flag set");

    // Cross-page StoreRamSpan fault rollback: make the lower page read-only so `push.w {r4-r7}`
    // straddling 0x2000_7000 faults cleanly on both Tier-0 and JIT.
    let fault_code = encode_thumb(&[0xe92d, 0x00f0]); // push.w {r4, r5, r6, r7}
    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm33-fault");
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
        chip.load_phys(u64::from(CODE_BASE), &fault_code)
            .expect("fault code");
        chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
            .expect("boot");
        // Mark [0x2000_6000..0x2000_7000) read-only so the second half of push.w faults.
        let space = chip.emu().isa_info().default_space;
        chip.emu_mut()
            .mmu_mut()
            .protect_range(
                Address::new(space, 0x2000_6000),
                0x1000,
                PagePerm::READ | PagePerm::INIT,
            )
            .expect("ro lower page");
        let exit = chip.run_instructions(4).expect("run fault");
        assert!(
            matches!(exit, SysExit::BusFault { .. }),
            "use_jit={use_jit}: cross-page StoreRamSpan into RO page must BusFault, got {exit:?}"
        );
    }
}

struct PrivEchoPeriph {
    last_write_priv: u8,
}

impl Peripheral for PrivEchoPeriph {
    fn name(&self) -> &str {
        "priv-echo"
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }
    fn size(&self) -> u64 {
        MMIO_SIZE
    }
    fn read(&mut self, _offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val = u32::from(txn.priv_level) | (u32::from(self.last_write_priv) << 8);
        let raw = val.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }
    fn write(&mut self, _offset: u64, txn: &BusTxn, _data: &[u8]) -> Result<(), BusError> {
        self.last_write_priv = txn.priv_level;
        Ok(())
    }
    fn tick(&mut self, _now: gndli_system::SimTime) -> Result<(), BusError> {
        Ok(())
    }
    fn reset(&mut self) -> Result<(), BusError> {
        self.last_write_priv = 0;
        Ok(())
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(vec![self.last_write_priv])
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.last_write_priv = data.first().copied().unwrap_or(0);
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct CountingInjector {
    reads: Arc<AtomicUsize>,
    writes: Arc<AtomicUsize>,
}

impl CodeInjector for CountingInjector {
    fn on_mem_read(&mut self, _addr: Address, _size: u32) {
        self.reads.fetch_add(1, Ordering::Relaxed);
    }
    fn on_mem_write(&mut self, _addr: Address, _size: u32) {
        self.writes.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn chip_fast_mmio_respects_priv_level_and_user_code_injector() {
    let Some(dec) = load_fast_cm33_decoder() else {
        return;
    };
    let code = encode_thumb(&[
        // Privileged MMIO write + read -> priv_level == 1 (r1 == 0x101)
        0x6003, // str r3, [r0]
        0x6801, // ldr r1, [r0]
        // Drop Thread mode to unprivileged (`CONTROL.nPRIV = 1`)
        0xf384, 0x8814, // msr control, r4
        // Unprivileged MMIO write + read -> priv_level == 0 (r2 == 0x000)
        0x6003, // str r3, [r0]
        0x6802, // ldr r2, [r0]
        0xbf00, // nop
    ]);

    // Case 1: JIT with ChipFastMmio active observes live priv_level transition 1 -> 0.
    let mut cfg = ChipConfig::new(ChipId(0), "cm33-fast-mmio");
    cfg.use_jit = true;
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
    chip.map_peripheral(
        MMIO_BASE,
        Box::new(PrivEchoPeriph {
            last_write_priv: 0xff,
        }),
    )
    .expect("attach mmio");
    chip.enable_cortex_m(CortexMConfig {
        vtor: VTOR_BASE,
        trap_faults_to_host: true,
        ..CortexMConfig::default()
    })
    .expect("cm");
    chip.load_phys(u64::from(CODE_BASE), &code).expect("code");
    chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot");
    chip.emu_mut()
        .set_reg("r0", u128::from(MMIO_BASE))
        .expect("r0");
    chip.emu_mut().set_reg("r3", 0xdead_beef).expect("r3");
    chip.emu_mut().set_reg("r4", 1).expect("r4");

    let exit = chip.run_instructions(7).expect("run fast mmio");
    assert_eq!(exit, SysExit::QuantumLimit);
    assert_eq!(
        reg_u32(&chip, "r1"),
        0x0101,
        "privileged ChipFastMmio must pass priv_level=1"
    );
    assert_eq!(
        reg_u32(&chip, "r2"),
        0x0000,
        "unprivileged ChipFastMmio must pass priv_level=0 after MSR CONTROL"
    );

    // Case 2: Installing a user CodeInjector must disable ChipFastMmio so callbacks observe MMIO.
    let reads = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let mut cfg2 = ChipConfig::new(ChipId(0), "cm33-inj-mmio");
    cfg2.use_jit = true;
    let mut chip2 = Chip::new(cfg2, dec).expect("chip2");
    chip2
        .map_ram(
            u64::from(VTOR_BASE),
            FLASH_SIZE,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("flash2");
    chip2
        .map_ram(
            u64::from(SRAM_BASE),
            SRAM_SIZE,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("sram2");
    chip2
        .map_peripheral(
            MMIO_BASE,
            Box::new(PrivEchoPeriph {
                last_write_priv: 0xff,
            }),
        )
        .expect("attach mmio2");
    chip2
        .enable_cortex_m(CortexMConfig {
            vtor: VTOR_BASE,
            trap_faults_to_host: true,
            ..CortexMConfig::default()
        })
        .expect("cm2");
    chip2.set_code_injector(Some(Box::new(CountingInjector {
        reads: Arc::clone(&reads),
        writes: Arc::clone(&writes),
    })));
    chip2.load_phys(u64::from(CODE_BASE), &code).expect("code2");
    chip2
        .cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
        .expect("boot2");
    chip2
        .emu_mut()
        .set_reg("r0", u128::from(MMIO_BASE))
        .expect("r0");
    chip2.emu_mut().set_reg("r3", 0xdead_beef).expect("r3");
    chip2.emu_mut().set_reg("r4", 1).expect("r4");

    let exit2 = chip2.run_instructions(7).expect("run inj mmio");
    assert_eq!(exit2, SysExit::QuantumLimit);
    assert!(
        reads.load(Ordering::Relaxed) >= 2 && writes.load(Ordering::Relaxed) >= 2,
        "user CodeInjector must observe MMIO accesses (reads={}, writes={})",
        reads.load(Ordering::Relaxed),
        writes.load(Ordering::Relaxed)
    );
}

#[test]
fn cortex_m33_ssat16_usat16_t0_vs_jit_parity_and_it_blocks() {
    let Some(dec) = load_fast_cm33_decoder() else {
        return;
    };

    // Case 1: Dual-halfword SSAT16/USAT16 in a hot loop (40 iters so Tier-2 compiles natively),
    // covering positive/negative lane saturation, negative low-lane masking, `rd == rn`,
    // `#1`/`#16`/`#0`/`#15` boundary widths, regular `ssat ... asr #4`, and IT-block skip/take.
    let loop_code = encode_thumb(&[
        0x2428, // 0x00: movs r4, #40 (loop counter)
        // loop (0x02):
        0xf320, 0x0107, // 0x02: ssat16 r1, #8, r0   (0x0100_0005 -> 0x007f_0005, Q=1)
        0xf3a3, 0x0207, // 0x06: usat16 r2, #7, r3   (0xfffe_0005 -> 0x0000_0005, Q=1)
        0xf325, 0x0607, // 0x0a: ssat16 r6, #8, r5   (0x0100_ff00 -> 0x007f_ff80, Q=1)
        0xf327, 0x0800, // 0x0e: ssat16 r8, #1, r7   (0x0005_fffb -> 0x0000_ffff, Q=1)
        0xf3a9, 0x0a0f, // 0x12: usat16 r10, #15, r9 (0x8000_7fff -> 0x0000_7fff, Q=1)
        0xf32b, 0x1b07, // 0x16: ssat   r11, #8, r11, asr #4 (0x0000_0ff0 -> 0x7f, then -> 7)
        0x2c0a, //         0x1a: cmp r4, #10
        0xbf0c, //         0x1c: itt eq
        0xf320, 0x0c03, // 0x1e: ssat16eq r12, #4, r0 (taken once on r4==10: 0x0007_0005)
        0x3400, //         0x22: addseq r4, #0 (verifies IT state advanced after ssat16eq)
        0x3c01, //         0x24: subs r4, #1
        0xd1ec, //         0x26: bne loop (0x02; PC=0x2a, offset=-0x28 -> -20 = 0xec)
        0xbf00, //         0x28: nop (sentinel end)
    ]);

    let mut loop_snaps = Vec::new();
    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm33-sat16");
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
        chip.load_phys(u64::from(CODE_BASE), &loop_code)
            .expect("code");
        chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
            .expect("boot");

        chip.emu_mut().set_reg("r0", 0x0100_0005).expect("r0");
        chip.emu_mut().set_reg("r3", 0xfffe_0005).expect("r3");
        chip.emu_mut().set_reg("r5", 0x0100_ff00).expect("r5");
        chip.emu_mut().set_reg("r7", 0x0005_fffb).expect("r7");
        chip.emu_mut().set_reg("r9", 0x8000_7fff).expect("r9");
        chip.emu_mut().set_reg("r11", 0x0000_0ff0).expect("r11");
        chip.emu_mut().set_reg("r12", 0xdead_beef).expect("r12");
        chip.emu_mut().set_reg("Q", 0).expect("Q");

        let end_pc = u64::from(CODE_BASE) + 0x28;
        let space = chip.emu().isa_info().default_space;
        if use_jit {
            let ssat16_diag =
                chip.diagnose_jit_inst(Address::new(space, u64::from(CODE_BASE) + 2), 1);
            let usat16_diag =
                chip.diagnose_jit_inst(Address::new(space, u64::from(CODE_BASE) + 6), 1);
            assert!(
                ssat16_diag.contains("OK("),
                "ssat16 must lower natively: {ssat16_diag}"
            );
            assert!(
                usat16_diag.contains("OK("),
                "usat16 must lower natively: {usat16_diag}"
            );
        }
        chip.emu_mut().add_breakpoint(Address::new(space, end_pc));
        let exit = chip.run_instructions(2_000).expect("run");
        assert!(
            matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == end_pc),
            "use_jit={use_jit}: did not reach loop end, got {exit:?}"
        );
        loop_snaps.push([
            reg_u32(&chip, "r1"),
            reg_u32(&chip, "r2"),
            reg_u32(&chip, "r6"),
            reg_u32(&chip, "r8"),
            reg_u32(&chip, "r10"),
            reg_u32(&chip, "r11"),
            reg_u32(&chip, "r12"),
            reg_u32(&chip, "Q"),
        ]);
    }
    assert_eq!(loop_snaps[0], loop_snaps[1], "JIT diverged from Tier-0");
    assert_eq!(loop_snaps[0][0], 0x007f_0005, "ssat16 #8");
    assert_eq!(loop_snaps[0][1], 0x0000_0005, "usat16 #7");
    assert_eq!(loop_snaps[0][2], 0x007f_ff80, "ssat16 neg low lane mask");
    assert_eq!(loop_snaps[0][3], 0x0000_ffff, "ssat16 #1");
    assert_eq!(loop_snaps[0][4], 0x0000_7fff, "usat16 #15");
    assert_eq!(loop_snaps[0][6], 0x0007_0005, "IT ssat16eq #4");
    assert_eq!(loop_snaps[0][7], 1, "sticky Q set");

    // Case 2: Non-saturating + skipped IT-block SSAT16/USAT16 must preserve Q=0 and Rd,
    // and in-place `rd == rn` must saturate both lanes cleanly.
    let q_zero_code = encode_thumb(&[
        0xf320, 0x010f, // ssat16 r1, #16, r0 (0x8000_7fff -> 0x8000_7fff, Q stays 0)
        0xf3a2, 0x0300, // usat16 r3, #0, r2  (0x0000_0000 -> 0x0000_0000, Q stays 0)
        0x2c00, //         cmp r4, #0 (Z=1)
        0xbf1c, //         itt ne (both skipped!)
        0xf325, 0x0607, // ssat16ne r6, #8, r5 (would saturate if executed -> must skip!)
        0xf3a5, 0x0707, // usat16ne r7, #7, r5 (would saturate if executed -> must skip!)
        0xf328,
        0x0807, // ssat16 r8, #8, r8   (in-place rd==rn, 0x0010_fff0 -> 0x0010_fff0, Q=0)
        0xbf00, //         nop
    ]);
    let mut q0_snaps = Vec::new();
    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm33-sat16-q0");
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
        chip.load_phys(u64::from(CODE_BASE), &q_zero_code)
            .expect("code");
        chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
            .expect("boot");

        chip.emu_mut().set_reg("r0", 0x8000_7fff).expect("r0");
        chip.emu_mut().set_reg("r2", 0x0000_0000).expect("r2");
        chip.emu_mut().set_reg("r4", 0).expect("r4");
        chip.emu_mut().set_reg("r5", 0x0100_ff00).expect("r5");
        chip.emu_mut().set_reg("r6", 0x1234_5678).expect("r6");
        chip.emu_mut().set_reg("r7", 0x9abc_def0).expect("r7");
        chip.emu_mut().set_reg("r8", 0x0010_fff0).expect("r8");
        chip.emu_mut().set_reg("Q", 0).expect("Q");

        let exit = chip.run_instructions(8).expect("run q0");
        assert_eq!(exit, SysExit::QuantumLimit, "use_jit={use_jit}");
        q0_snaps.push([
            reg_u32(&chip, "r1"),
            reg_u32(&chip, "r3"),
            reg_u32(&chip, "r6"),
            reg_u32(&chip, "r7"),
            reg_u32(&chip, "r8"),
            reg_u32(&chip, "Q"),
        ]);
    }
    assert_eq!(q0_snaps[0], q0_snaps[1], "JIT diverged from Tier-0 on Q=0");
    assert_eq!(
        q0_snaps[0],
        [
            0x8000_7fff,
            0x0000_0000,
            0x1234_5678,
            0x9abc_def0,
            0x0010_fff0,
            0
        ],
        "non-saturating and skipped IT SSAT16/USAT16 must preserve Rd and Q=0"
    );
}

#[test]
fn cortex_m33_msplim_stack_limit_jit_native_and_pre_store_trap() {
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
    .expect("load ARM:LE:32:v8-m");
    // Enable MSPLIM/PSPLIM hardware stack-limit checking!
    let dec = CortexMSysDecoder::wrap_with_options(Arc::new(isa), true, true);

    // Loop 40 times exercising `push {r4, lr}`, `push.w {r4-r7}`, `sub sp, #16`, `add sp, #16`,
    // `pop.w {r4-r7}`, and `pop {r4, r5}` above MSPLIM, then verify zero JIT bailouts AND exact
    // pre-store STKOF trapping when SP drops below MSPLIM.
    let loop_code = encode_thumb(&[
        0xf380, 0x880a, // 0x00: msr msplim, r0
        0x2128, //         0x04: movs r1, #40
        // loop (0x06):
        0xb510, //         0x06: push {r4, lr}
        0xe92d, 0x00f0, // 0x08: push.w {r4, r5, r6, r7}
        0xb084, //         0x0c: sub sp, #16
        0xb004, //         0x0e: add sp, #16
        0xe8bd, 0x00f0, // 0x10: pop.w {r4, r5, r6, r7}
        0xbc30, //         0x14: pop {r4, r5}
        0x3901, //         0x16: subs r1, #1
        0xd1f5, //         0x18: bne loop (0x06)
        0xbf00, //         0x1a: nop (sentinel end)
    ]);

    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm33-msplim-jit");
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
        chip.load_phys(u64::from(CODE_BASE), &loop_code)
            .expect("code");
        chip.cortex_m_boot_core(VTOR_BASE, INIT_SP, CODE_BASE | 1)
            .expect("boot");
        chip.emu_mut()
            .set_reg("r0", u128::from(INIT_SP - 0x100))
            .expect("r0");
        chip.emu_mut().set_reg("r4", 0x1122_3344).expect("r4");
        chip.emu_mut().set_reg("lr", 0x5566_7788).expect("lr");

        let space = chip.emu().isa_info().default_space;
        if use_jit {
            for (name, off) in [
                ("push {r4, lr}", 0x06u32),
                ("push.w {r4-r7}", 0x08u32),
                ("sub sp, #16", 0x0cu32),
                ("add sp, #16", 0x0eu32),
            ] {
                let diag =
                    chip.diagnose_jit_inst(Address::new(space, u64::from(CODE_BASE + off)), 1);
                assert!(
                    diag.contains("OK("),
                    "{name} with check_stack_limit=true must lower natively: {diag}"
                );
            }
        }
        let end_pc = u64::from(CODE_BASE + 0x1a);
        chip.emu_mut().add_breakpoint(Address::new(space, end_pc));
        let exit = chip.run_instructions(2_000).expect("run");
        assert!(
            matches!(exit, SysExit::Breakpoint { addr, .. } if addr.offset == end_pc),
            "use_jit={use_jit}: expected breakpoint at end_pc, got {exit:?}"
        );
        assert_eq!(reg_u32(&chip, "sp"), INIT_SP);
        assert_eq!(reg_u32(&chip, "r5"), 0x5566_7788);
    }

    // Overflow case: warm up JIT on safe pushes, then drop SP past MSPLIM and verify both
    // STKOF trap and untouched guard word below MSPLIM.
    let overflow_code = encode_thumb(&[
        0xf380, 0x880a, // 0x00: msr msplim, r0
        0x2128, //         0x04: movs r1, #40
        // warm loop (0x06):
        0xb403, //         0x06: push {r0, r1}
        0xbc03, //         0x08: pop {r0, r1}
        0x3901, //         0x0a: subs r1, #1
        0xd1fb, //         0x0c: bne warm (0x06)
        // now lower SP to MSPLIM + 4 and push {r0, r1} -> overflows to MSPLIM - 4!
        0xb081, //         0x0e: sub sp, #4 (still >= MSPLIM)
        0xb403, //         0x10: push {r0, r1} -> STKOF!
    ]);
    let limit: u32 = 0x2000_2000;
    let guard_addr = u64::from(limit - 4);
    let sentinel: u32 = 0xdead_beef;
    for use_jit in [false, true] {
        let mut cfg = ChipConfig::new(ChipId(0), "cm33-msplim-ovf");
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
        chip.load_phys(u64::from(CODE_BASE), &overflow_code)
            .expect("code");
        chip.load_phys(guard_addr, &sentinel.to_le_bytes())
            .expect("guard");
        chip.cortex_m_boot_core(VTOR_BASE, limit + 8, CODE_BASE | 1)
            .expect("boot");
        chip.emu_mut().set_reg("r0", u128::from(limit)).expect("r0");

        let exit = chip.run_instructions(2_000).expect("run ovf");
        match exit {
            SysExit::HostTrap { reason, .. } => {
                assert!(
                    reason.contains("STKOF"),
                    "use_jit={use_jit}: expected STKOF, got {reason}"
                );
            }
            other => panic!("use_jit={use_jit}: expected STKOF HostTrap, got {other:?}"),
        }
        assert_eq!(
            read_u32(&chip, guard_addr),
            sentinel,
            "use_jit={use_jit}: STKOF must trap BEFORE clobbering memory below MSPLIM"
        );
    }
}
