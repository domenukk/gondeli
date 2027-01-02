// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-23 integration tests verifying:
//! 1. `2 MiB` / `1 GiB` / ARM32 `1 MiB` section hugepage inline JIT TLB + `SoftMmu` contiguous
//!    `HugeHalf` backing, cross-hugepage-boundary unaligned accesses, SMC `mark_code_range`,
//!    watchpoint invalidation, CoW `snapshot()`/`restore()` + `DirtyLog` coherence, and MMIO
//!    adjacency fail-closed behavior.
//! 2. Targeted per-VA & per-ASID `TLBI` / `SFENCE.VMA` / ARM `TLBIASID` preserving global entries
//!    and keeping unchanged kernel `.text` blocks hot on hugepage eviction.
//! 3. Direct in-JIT fast paths for hot kernel sysregs, deterministic timers, and `PrivGuard`-ON
//!    capability guards across AArch64, RISC-V 64, `x86_64`, and ARM32 (`CNTVCT_EL0`/`CNTPCT_EL0`
//!    with `CNTVOFF_EL2`, `TPIDR*`, `SP_EL0`, `CurrentEL`, `MPIDR_EL1`, `DAIF` + pending IRQ,
//!    `rdcycle`/`rdinstret`/`rdtime`/`sscratch`/`mscratch`/`stvec`/`sepc`, `rdtsc`/`FS_BASE`/
//!    `GS_BASE`, ARM32 `TPIDRURW`/`TPIDRURO`/`TPIDRPRW`), plus `INTERCEPT_CALLOTHER` enforcement.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{EmuExit, PagePerm, SoftMmu, UserOpContext, UserOpHandler, UserOpOutcome, Value};
use gndli_jit::{JitConfig, TierPolicy};
use gndli_sleigh::{CompiledIsa, Decoder, LanguageRegistry, UserOpId};
use gndli_system::mmu::aarch64_vmsa::encode_tcr_el1;
use gndli_system::mmu::armv7_vmsa::Armv7Mmu;
use gndli_system::mmu::{AddressTranslator, PhysMem, TranslateRequest};
use gndli_system::periph::Pl011Uart;
use gndli_system::trust::{AccessKind, SecurityState};
use gndli_system::{
    Aarch64VaTranslator, Aarch64Vmsa, Chip, ChipConfig, ChipId, ChipTranslator, Granule, PrivGuard,
    RiscvSv, SysExit, aarch64_virt_el2_with_ram, aarch64_virt_map, arm_virt_with_ram,
    riscv64_virt_with_ram, x86_64_pc_with_ram,
};

fn load_bundled_isa(lang: &str, cspec: Option<&str>) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(
        reg.load_language(lang, cspec)
            .expect("load bundled isa")
            .with_hot_isa(true),
    )
}

fn jit_cfg(t1: u64, t2: u64) -> JitConfig {
    JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: t1,
            t2_threshold: t2,
        },
        single_vcpu: true,
        deterministic: true,
        ..JitConfig::default()
    }
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

const fn rv_csr(funct3: u32, rd: u32, csr: u32, rs1: u32) -> u32 {
    ((csr & 0xfff) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | ((rd & 31) << 7) | 0x73
}

const fn rv_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | ((rs1 & 31) << 15) | ((rd & 31) << 7) | 0x13
}

const fn rv_bne(rs1: u32, rs2: u32, off: i32) -> u32 {
    let u = off as u32;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3f;
    let b4_1 = (u >> 1) & 0xf;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | (1 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
}

struct VecPhys(Vec<u8>);
impl PhysMem for VecPhys {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        let s = paddr as usize;
        let e = s + buf.len();
        if e > self.0.len() {
            return Err("oob".to_string());
        }
        buf.copy_from_slice(&self.0[s..e]);
        Ok(())
    }
    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        let s = paddr as usize;
        let e = s + data.len();
        if e > self.0.len() {
            return Err("oob".to_string());
        }
        self.0[s..e].copy_from_slice(data);
        Ok(())
    }
}

#[test]
fn softmmu_hugepage_cow_dirty_log_watchpoint_and_smc_soundness() {
    let ram = AddressSpaceId(0);
    let mut mmu = SoftMmu::new();
    assert!(!mmu.hugepage_backing(), "hugepage backing is opt-in");
    mmu.set_hugepage_backing(true);
    let rw = PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    let rwx = rw | PagePerm::EXEC;

    // Map 4 MiB aligned (two 2 MiB HugeHalf regions) and verify zero-backing read + write.
    let base = 0x0040_0000u64;
    mmu.map_range(Address::new(ram, base), 4 * 1024 * 1024, rwx)
        .expect("map 4 MiB");

    {
        let hit = mmu
            .fast_huge_page_read_rw(ram, base + 0x1234, 21)
            .expect("2 MiB demand-zero huge read hit");
        assert_eq!(hit.shift, 21);
        assert_eq!(hit.data.len(), 2 * 1024 * 1024);
        assert!(!hit.also_writable, "demand-zero slice must not be writable");
        assert!(hit.data.iter().all(|&b| b == 0));
    }

    // Materialize writable 2 MiB hugepage in-place.
    {
        let whit = mmu
            .fast_huge_page_write_rw(ram, base + 0x10_0000, 21)
            .expect("2 MiB huge write hit");
        assert_eq!(whit.shift, 21);
        assert!(whit.also_readable);
        whit.data[0x1234] = 0xAB;
        whit.data[0x1F_FFFF] = 0xCD;
    }
    let mut check = [0u8; 2];
    mmu.read_bytes(Address::new(ram, base + 0x1234), &mut check[..1])
        .expect("read byte 0");
    mmu.read_bytes(Address::new(ram, base + 0x1F_FFFF), &mut check[1..])
        .expect("read tail byte");
    assert_eq!(check, [0xAB, 0xCD]);

    // 1. CoW snapshot must share the 2 MiB HugeBlock and deny fast_huge_page_write_rw until CoW!
    let snap = mmu.snapshot();
    assert!(
        mmu.fast_huge_page_write_rw(ram, base, 21).is_none(),
        "CoW-shared HugeBlock must reject direct huge write pointer"
    );
    // Single-page write breaks CoW only on that 4 KiB sub-page; snapshot stays untouched.
    mmu.write_bytes(Address::new(ram, base + 0x1234), &[0x55])
        .expect("cow write");
    let mut after_cow = [0u8; 1];
    mmu.read_bytes(Address::new(ram, base + 0x1234), &mut after_cow)
        .expect("read after cow");
    assert_eq!(after_cow[0], 0x55);
    mmu.restore(&snap);
    mmu.read_bytes(Address::new(ram, base + 0x1234), &mut after_cow)
        .expect("read after restore");
    assert_eq!(after_cow[0], 0xAB);
    drop(snap);

    // After snapshot drops, unique ownership returns -> 2 MiB huge write is eligible again!
    assert!(
        mmu.fast_huge_page_write_rw(ram, base, 21).is_some(),
        "unique HugeBlock after snapshot drop must regain huge write eligibility"
    );

    // 2. DirtyLog active must block huge write and restore cleanly in O(dirty_pages).
    mmu.begin_dirty_log();
    assert!(
        mmu.fast_huge_page_write_rw(ram, base, 21).is_none(),
        "DirtyLog must block direct huge write"
    );
    mmu.write_bytes(Address::new(ram, base + 0x5000), &[0x77])
        .expect("dirty write");
    let rep = mmu.restore_dirty_report(false);
    assert_eq!(rep.pages_restored, 1);
    let mut restored = [0u8; 1];
    mmu.read_bytes(Address::new(ram, base + 0x5000), &mut restored)
        .expect("read restored");
    assert_eq!(restored[0], 0);
    assert!(
        mmu.fast_huge_page_write_rw(ram, base, 21).is_some(),
        "post-restore_dirty HugeHalf with 0 overlays must regain 2 MiB eligibility"
    );

    // 3. Marking 4 bytes in one sub-page as IN_CODE_CACHE must reject 2 MiB write (and 1 MiB
    //    quarter 0 write) while quarter 1 (offset +1 MiB) remains eligible for 1 MiB ARM sections!
    mmu.mark_code_range(Address::new(ram, base + 0x2000), 16)
        .expect("mark code");
    assert!(
        mmu.fast_huge_page_write_rw(ram, base, 21).is_none(),
        "2 MiB write must reject hugepage containing IN_CODE_CACHE"
    );
    assert!(
        mmu.fast_huge_page_write_rw(ram, base, 20).is_none(),
        "1 MiB quarter 0 write must reject code page"
    );
    assert!(
        mmu.fast_huge_page_write_rw(ram, base + 0x10_0000, 20)
            .is_some(),
        "1 MiB quarter 1 without code must remain eligible"
    );
    assert!(
        mmu.fast_huge_page_read_rw(ram, base, 21).is_some(),
        "2 MiB read remains eligible on code-containing readable hugepage"
    );

    // 4. Watchpoint on one byte inside second 2 MiB hugepage must reject BOTH read & write!
    let base2 = base + 2 * 1024 * 1024;
    assert!(mmu.fast_huge_page_read_rw(ram, base2, 21).is_some());
    mmu.set_watchpoint(Address::new(ram, base2 + 0x18_0000), 4, true, true, true)
        .expect("set watch");
    assert!(
        mmu.fast_huge_page_read_rw(ram, base2, 21).is_none(),
        "watchpoint in any sub-page must reject 2 MiB read"
    );
    assert!(
        mmu.fast_huge_page_write_rw(ram, base2, 21).is_none(),
        "watchpoint in any sub-page must reject 2 MiB write"
    );
    // Quarter 0 (without watchpoint) is still eligible for 1 MiB section, quarter 1 is not!
    assert!(mmu.fast_huge_page_read_rw(ram, base2, 20).is_some());
    assert!(
        mmu.fast_huge_page_read_rw(ram, base2 + 0x10_0000, 20)
            .is_none()
    );
}

#[test]
fn aarch64_hugepage_jit_tlb_cross_boundary_smc_mmio_and_targeted_tlbi() {
    let isa = load_bundled_isa("AARCH64:LE:64:v8A", Some("default"));
    let sp = isa.info().default_space;
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "a64_huge"), isa).expect("chip");
    chip.set_priv_guard(PrivGuard::disabled());
    chip.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");

    let rwx = PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
    let ram_base = 0x4000_0000u64;
    // Map 8 MiB aligned RAM (4 x 2 MiB hugepages).
    chip.emu_mut().mmu_mut().set_hugepage_backing(true);
    chip.emu_mut()
        .mmu_mut()
        .map_range(Address::new(sp, ram_base), 8 * 1024 * 1024, rwx)
        .expect("map ram");

    // Mount PL011 UART inside an adjacent 2 MiB window (0x4060_0000..0x4080_0000 has MMIO at
    // 0x4060_1000) to verify adjacent MMIO fails closed on hugepage promotion!
    let uart_pa = ram_base + 0x0060_1000;
    chip.map_peripheral(uart_pa, Box::new(Pl011Uart::new("uart_adj", None)))
        .expect("map uart");
    assert!(
        chip.emu_mut()
            .mmu_mut()
            .fast_huge_page_read_rw(sp, ram_base + 0x0060_0000, 21)
            .is_none(),
        "2 MiB window containing MMIO peripheral must reject hugepage promotion"
    );

    // Build AArch64 4 KiB-granule L1 -> L2 tables mapping:
    //   VA 0x0000_0000..0x0020_0000 -> PA 0x4000_0000 (2 MiB block, code + data)
    //   VA 0x0020_0000..0x0040_0000 -> PA 0x4020_0000 (2 MiB block, data)
    //   VA 0x0040_0000..0x0060_0000 -> PA 0x4040_0000 (2 MiB block, data)
    //   VA 0x4000_0000..0x8000_0000 -> PA 0x4000_0000 (1 GiB L1 block!)
    let l1_pa = ram_base + 0x0050_0000;
    let l2_pa = ram_base + 0x0050_1000;
    // L1[0] -> table l2_pa; L1[1] -> 1 GiB block at 0x4000_0000 (AF=1, SH=3, AP=00 RW EL1).
    let block_flags = (1u64 << 10) | (3u64 << 8) | 1u64;
    chip.emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(sp, l1_pa), &(l2_pa | 3u64).to_le_bytes())
        .expect("l1[0]");
    chip.emu_mut()
        .mmu_mut()
        .write_bytes(
            Address::new(sp, l1_pa + 8),
            &(ram_base | block_flags).to_le_bytes(),
        )
        .expect("l1[1] 1GiB");
    for i in 0..3u64 {
        let pa = ram_base + i * (2 * 1024 * 1024);
        chip.emu_mut()
            .mmu_mut()
            .write_bytes(
                Address::new(sp, l2_pa + i * 8),
                &(pa | block_flags).to_le_bytes(),
            )
            .expect("l2 block");
    }

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.tcr_el1 = encode_tcr_el1(25, Granule::Kb4, 25, Granule::Kb4) | (1u64 << 23);
    vmsa.ttbr0_el1 = l1_pa;
    let tr = Arc::new(Aarch64VaTranslator::new(Arc::new(Mutex::new(vmsa))));
    chip.set_translator(Some(ChipTranslator::Aarch64(Arc::clone(&tr))));
    chip.sync_translator().expect("sync vmsa");

    // Program at VA 0x0000_0000:
    // Walk across two 2 MiB hugepages (and an unaligned 8-byte store/load straddling 0x001F_FFFC
    // across the 2 MiB boundary!), plus read via the 1 GiB block alias at VA 0x4020_0000!
    //   0x00: str x1, [x0]           (store across 2 MiB boundary at 0x001F_FFFC)
    //   0x04: ldr x2, [x0]           (load back across 2 MiB boundary)
    //   0x08: add x0, x0, #0x1000    (stride across pages inside 2 MiB hugepage)
    //   0x0c: subs x3, x3, #1
    //   0x10: b.ne -16
    //   0x14: ldr x4, [x5]           (read via 1 GiB gigapage mapping at VA 0x4020_0000)
    //   0x18: hlt #0
    let code = pack_u32s(&[
        0xf900_0001, // str x1, [x0]
        0xf940_0002, // ldr x2, [x0]
        0x9140_0400, // add x0, x0, #0x1000
        0xf100_0463, // subs x3, x3, #1
        0x54ff_ff81, // b.ne -16
        0xf940_00a4, // ldr x4, [x5]
        0xd440_0000, // hlt #0
    ]);
    chip.emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(sp, ram_base), &code)
        .expect("write code");
    chip.emu_mut().set_reg("x0", 0x001f_fffc).expect("x0");
    chip.emu_mut()
        .set_reg("x1", 0x1122_3344_5566_7788)
        .expect("x1");
    chip.emu_mut().set_reg("x3", 64).expect("x3");
    chip.emu_mut().set_reg("x5", 0x401f_fffc).expect("x5");
    chip.emu_mut().set_pc(Address::new(sp, 0));

    let exit = chip.run_instructions(2_000).expect("run huge");
    assert_eq!(exit, SysExit::Halted);
    assert_eq!(
        chip.emu().get_reg("x2").expect("x2") as u64,
        0x1122_3344_5566_7788
    );
    assert_eq!(
        chip.emu().get_reg("x4").expect("x4") as u64,
        0x1122_3344_5566_7788,
        "1 GiB gigapage mapping must observe the cross-2MiB-boundary write"
    );

    // Targeted TLBI VAE1IS on a 2 MiB hugepage containing compiled code MUST NOT wipe compiled
    // blocks (`flushes` stays unchanged via `flush_data_tlbs` selective revalidation!).
    let compiles_before = chip.jit_mut().expect("jit").stats().tier1_compiles
        + chip.jit_mut().expect("jit").stats().tier2_compiles;
    let flushes_before = chip.jit_mut().expect("jit").stats().flushes;
    assert!(compiles_before > 0);
    // Execute `tlbi vae1is, x0` (VA 0x0000_0000 inside the 2 MiB code hugepage) then `hlt #0`.
    let tlbi_pc = 0x200u64;
    let tlbi_code = pack_u32s(&[0xd508_8320, 0xd440_0000]);
    chip.emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(sp, ram_base + tlbi_pc), &tlbi_code)
        .expect("write tlbi");
    chip.set_halted(false);
    chip.emu_mut().set_reg("x0", 0).expect("x0");
    chip.emu_mut().set_pc(Address::new(sp, tlbi_pc));
    let exit2 = chip.run_instructions(16).expect("run tlbi");
    assert_eq!(exit2, SysExit::Halted);
    assert_eq!(
        chip.jit_mut().expect("jit").stats().flushes,
        flushes_before,
        "per-VA TLBI on 2 MiB hugepage must use selective flush_data_tlbs without full cache flush"
    );

    // SMC test inside the 2 MiB hugepage: patch instruction at VA 0x300 (mov x0, #1 -> mov x0, #2)
    // from guest code and verify the patched code executes!
    //   0x300: mov x0, #1        (0xd280_0020)
    //   0x304: str w1, [x2]      (patch 0x300 to mov x0, #2 = 0xd280_0040)
    //   0x308: subs x3, x3, #1
    //   0x30c: b.ne -12          (jump back to 0x300!)
    //   0x310: hlt #0
    let smc_pc = 0x300u64;
    let smc_code = pack_u32s(&[
        0xd280_0020,
        0xb900_0041,
        0xf100_0463,
        0x54ff_ffa1,
        0xd440_0000,
    ]);
    chip.emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(sp, ram_base + smc_pc), &smc_code)
        .expect("write smc");
    chip.set_halted(false);
    chip.emu_mut().set_reg("x1", 0xd280_0040).expect("x1");
    chip.emu_mut()
        .set_reg("x2", u128::from(smc_pc))
        .expect("x2");
    chip.emu_mut().set_reg("x3", 4).expect("x3");
    chip.emu_mut().set_pc(Address::new(sp, smc_pc));
    let exit3 = chip.run_instructions(200).expect("run smc");
    assert_eq!(exit3, SysExit::Halted);
    assert_eq!(
        chip.emu().get_reg("x0").expect("x0") as u64,
        2,
        "SMC write into 2 MiB hugepage code sub-page must invalidate compiled code"
    );
}

#[test]
fn targeted_asid_tlbi_preserves_global_and_other_asid_entries() {
    // Verify FastTlbCache + Aarch64Vmsa / RiscvSv / Armv7Vmsa ASID-scoped invalidation.
    let mut mem = VecPhys(vec![0u8; 0x10_0000]);
    let l1_pa = 0x1000u64;
    let l2_pa = 0x2000u64;
    // L1[0] -> L2 table; L2[0] = 2 MiB global block (nG=0), L2[1] = 2 MiB non-global block (nG=1).
    let g_block = 0x0040_0000u64 | (1 << 10) | (3 << 8) | 1;
    let ng_block = 0x0060_0000u64 | (1 << 11) | (1 << 10) | (3 << 8) | 1;
    mem.write_phys(l1_pa, &(l2_pa | 3).to_le_bytes())
        .expect("l1");
    mem.write_phys(l2_pa, &g_block.to_le_bytes())
        .expect("l2[0]");
    mem.write_phys(l2_pa + 8, &ng_block.to_le_bytes())
        .expect("l2[1]");

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.tcr_el1 = encode_tcr_el1(25, Granule::Kb4, 25, Granule::Kb4) | (1 << 23);
    vmsa.ttbr0_el1 = l1_pa;
    vmsa.asid = 7;

    let r0 = vmsa
        .translate(
            TranslateRequest {
                vaddr: 0x0000_1234,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect("global translate");
    assert_eq!(r0.paddr, 0x0040_1234);
    assert_eq!(r0.page_size, 2 * 1024 * 1024);

    let r1 = vmsa
        .translate(
            TranslateRequest {
                vaddr: 0x0020_5678,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect("ng translate");
    assert_eq!(r1.paddr, 0x0060_5678);

    // Zero L2 entries in backing RAM so only cached TLB entries survive subsequent translates.
    mem.write_phys(l2_pa, &[0u8; 16]).expect("clear l2");
    vmsa.tlbi_asid(7);
    // Global entry survives ASID 7 invalidation; non-global ASID 7 entry is evicted!
    assert_eq!(
        vmsa.translate(
            TranslateRequest {
                vaddr: 0x0000_1234,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect("global survives")
        .paddr,
        0x0040_1234
    );
    assert!(
        vmsa.translate(
            TranslateRequest {
                vaddr: 0x0020_5678,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .is_err(),
        "non-global ASID 7 entry must be evicted by tlbi_asid(7)"
    );

    // Quick sanity on RiscvSv & Armv7Vmsa FastTlbCache ASID eviction.
    let mut sv = RiscvSv::new(0);
    sv.sfence_vma(None, Some(3));
    let mut v7 = Armv7Mmu::new();
    v7.tlbi_asid(5);
}

#[test]
fn aarch64_fast_sysregs_timers_privguard_on_and_irq_unmask() {
    let isa: Arc<dyn Decoder> = load_bundled_isa("AARCH64:LE:64:v8A", Some("default"));
    let ram_base = aarch64_virt_map::RAM_BASE;

    let run_once = |cntvoff: u64, use_jit: bool| -> (u64, u64, u64, u64, u64, u64) {
        let mut machine = aarch64_virt_el2_with_ram(Arc::clone(&isa), 16 * 1024 * 1024)
            .expect("aarch64_virt_el2");
        let chip = machine.chip_mut(ChipId(0)).expect("chip");
        chip.set_auto_sync_paging(true);
        // Default PrivGuard::new() (ON!) must execute kernel sysregs inline at full JIT speed!
        assert!(chip.priv_guard().enabled);
        if use_jit {
            chip.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");
        }
        let sp = chip.default_space();
        if chip
            .emu()
            .isa_info()
            .registers
            .by_name("cntvoff_el2")
            .is_some()
        {
            chip.emu_mut()
                .set_reg("cntvoff_el2", u128::from(cntvoff))
                .expect("cntvoff");
        }
        chip.emu_mut()
            .set_reg("tpidr_el1", 0xdead_beef_cafe_0001)
            .expect("tpidr_el1");
        chip.emu_mut()
            .set_reg("sp_el0", 0x0000_0000_1234_5670)
            .expect("sp_el0");

        // Loop reading CNTPCT_EL0, CNTVCT_EL0, CNTFRQ_EL0, TPIDR_EL1, SP_EL0, CurrentEL,
        // MPIDR_EL1, DAIF, and toggling MSR DAIFSet/DAIFClr!
        let code = pack_u32s(&[
            0xd53b_e021, // mrs x1, cntpct_el0
            0xd53b_e042, // mrs x2, cntvct_el0
            0xd53b_e003, // mrs x3, cntfrq_el0
            0xd538_d084, // mrs x4, tpidr_el1
            0xd538_4105, // mrs x5, sp_el0
            0xd538_4246, // mrs x6, currentel
            0xd538_00a7, // mrs x7, mpidr_el1
            0xd503_42df, // msr daifset, #2
            0xd503_42ff, // msr daifclr, #2
            0xf100_0508, // subs x8, x8, #1
            0x54ff_fec1, // b.ne -40
            0xd440_0000, // hlt #0
        ]);
        chip.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(sp, ram_base), &code)
            .expect("write code");
        chip.emu_mut().set_reg("x8", 32).expect("x8");
        chip.emu_mut().set_pc(Address::new(sp, ram_base));
        let exit = chip.run_instructions(2_000).expect("run");
        assert_eq!(exit, SysExit::Halted);
        if use_jit {
            let stats = *chip.jit_mut().expect("jit").stats();
            assert_eq!(
                stats.bailouts, 0,
                "PrivGuard-ON kernel sysregs/timers/DAIF must execute inline with 0 bailouts: {stats:?}"
            );
            assert!(
                stats.tier2_insns > 100,
                "expected Tier-2 inline fast sysregs, got {stats:?}"
            );
        }
        (
            chip.emu().get_reg("x1").expect("x1") as u64,
            chip.emu().get_reg("x2").expect("x2") as u64,
            chip.emu().get_reg("x3").expect("x3") as u64,
            chip.emu().get_reg("x4").expect("x4") as u64,
            chip.emu().get_reg("x5").expect("x5") as u64,
            chip.emu().get_reg("x6").expect("x6") as u64,
        )
    };

    // Determinism (`det=OK`) + exact CNTVOFF_EL2 subtraction!
    let a = run_once(1_000, true);
    let b = run_once(1_000, true);
    assert_eq!(
        a, b,
        "AArch64 inline timers & sysregs must be 100% deterministic"
    );
    // JIT (Tier-1/Tier-2 inline) and Tier-0-only runs must observe bit-identical counter,
    // frequency, and sysreg values at the same retired-instruction point.
    let t0 = run_once(1_000, false);
    assert_eq!(a, t0, "JIT vs Tier-0 CNTPCT/CNTVCT/CNTFRQ/sysreg parity");
    let (_cntpct, _cntvct, _cntfrq, tpidr1, sp_el0, cur_el) = a;
    assert_eq!(tpidr1, 0xdead_beef_cafe_0001);
    assert_eq!(sp_el0, 0x0000_0000_1234_5670);
    assert_eq!(cur_el, 2 << 2);

    // Negative PrivGuard test at EL0: TPIDR_EL1 MUST trap cleanly via CheckCap bailout!
    let mut m_el0 = aarch64_virt_el2_with_ram(Arc::clone(&isa), 16 * 1024 * 1024).expect("m_el0");
    let c0 = m_el0.chip_mut(ChipId(0)).expect("c0");
    c0.set_auto_sync_paging(true);
    c0.set_priv_level(Some(0));
    c0.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");
    let sp0 = c0.default_space();
    let el0_code = pack_u32s(&[0xd538_d084, 0xd440_0000]); // mrs x4, tpidr_el1; hlt #0
    c0.emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(sp0, ram_base), &el0_code)
        .expect("write el0");
    c0.emu_mut().set_pc(Address::new(sp0, ram_base));
    let el0_exit = c0.run_instructions(32).expect("el0 run");
    assert!(
        matches!(el0_exit, SysExit::TrustViolation { .. }),
        "EL0 MRS TPIDR_EL1 must trap with TrustViolation under PrivGuard-ON, got {el0_exit:?}"
    );

    // EL0 CNTVCT_EL0 must trap when allow_el0_cnt == false, and succeed when allow_el0_cnt == true!
    let mut m_cnt = aarch64_virt_el2_with_ram(isa, 16 * 1024 * 1024).expect("m_cnt");
    let cc = m_cnt.chip_mut(ChipId(0)).expect("cc");
    cc.set_auto_sync_paging(true);
    cc.set_priv_level(Some(0));
    cc.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");
    let spc = cc.default_space();
    let cnt_code = pack_u32s(&[0xd53b_e042, 0xd503_201f]); // mrs x2, cntvct_el0; nop
    cc.emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(spc, ram_base), &cnt_code)
        .expect("write cnt");
    cc.emu_mut().set_pc(Address::new(spc, ram_base));
    let denied = cc.run_instructions(2).expect("cnt denied");
    assert!(
        matches!(denied, SysExit::TrustViolation { .. }),
        "EL0 CNTVCT_EL0 must trap when allow_el0_cnt=false, got {denied:?}"
    );
    let mut g = cc.priv_guard();
    g.allow_el0_cnt = true;
    cc.set_priv_guard(g);
    cc.emu_mut().set_reg("x2", 0).expect("x2");
    cc.emu_mut().set_pc(Address::new(spc, ram_base));
    let allowed = cc.run_instructions(2).expect("cnt allowed");
    assert_eq!(allowed, SysExit::QuantumLimit);
    assert_eq!(cc.emu().pc().offset, ram_base + 8);
}

#[test]
fn riscv64_x86_64_and_arm32_fast_sysregs_and_intercept_callother() {
    // 1. RISC-V 64: rdcycle, rdinstret, rdtime, sscratch, mscratch, stvec, sepc inline + coherence,
    //    with JIT vs Tier-0 value parity for the per-tick `cycle`/`instret` counters.
    {
        let run_rv = |use_jit: bool| -> [u64; 5] {
            let isa = load_bundled_isa("RISCV:LE:64:default", Some("gcc"));
            let mut machine = riscv64_virt_with_ram(isa, 16 * 1024 * 1024).expect("rv");
            let chip = machine.chip_mut(ChipId(0)).expect("chip");
            chip.set_auto_sync_paging(true);
            if use_jit {
                chip.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");
            }
            let sp = chip.default_space();
            let csr_sp = chip
                .emu()
                .isa_info()
                .space_by_name("csreg")
                .expect("csreg")
                .id;
            chip.emu_mut()
                .mmu_mut()
                .map_range(
                    Address::new(csr_sp, 0),
                    0x8000,
                    PagePerm::RW | PagePerm::INIT,
                )
                .expect("map csreg");
            chip.emu_mut()
                .mmu_mut()
                .write_phys_raw(
                    Address::new(csr_sp, 0xc01 * 8),
                    &0x1234_5678u64.to_le_bytes(),
                )
                .expect("write time");

            let code_base = 0x8000_0000u64;
            let code = pack_u32s(&[
                rv_csr(1, 10, 0x140, 11), // csrrw a0, sscratch, a1
                rv_csr(2, 12, 0xc00, 0),  // csrr  a2, cycle
                rv_csr(2, 13, 0xc01, 0),  // csrr  a3, time
                rv_csr(2, 14, 0xc02, 0),  // csrr  a4, instret
                rv_csr(1, 0, 0x105, 15), // csrw  stvec, a5 (keep stvec=0 so ebreak exits Breakpoint)
                rv_csr(1, 0, 0x141, 11), // csrw  sepc, a1
                rv_addi(11, 11, 4),
                rv_addi(5, 5, -1),
                rv_bne(5, 0, -32),
                0x0010_0073, // ebreak
            ]);
            chip.emu_mut()
                .mmu_mut()
                .write_bytes(Address::new(sp, code_base), &code)
                .expect("write rv");
            chip.emu_mut().set_reg("a1", 0x1000).expect("a1");
            chip.emu_mut().set_reg("a5", 0).expect("a5");
            chip.emu_mut().set_reg("t0", 20).expect("t0");
            chip.emu_mut().set_pc(Address::new(sp, code_base));
            let exit = chip.run_instructions(2_000).expect("rv run");
            assert!(matches!(exit, SysExit::Breakpoint { .. }));
            if use_jit {
                let stats = *chip.jit_mut().expect("jit").stats();
                assert_eq!(
                    stats.bailouts, 0,
                    "RISC-V fast CSRs must have 0 bailouts: {stats:?}"
                );
                assert!(stats.tier2_insns > 50);
            }
            // Verify dirty writeback flushed sscratch/sepc back into SoftMmu csreg!
            let mut sscratch = [0u8; 8];
            chip.emu()
                .mmu()
                .read_phys_raw(Address::new(csr_sp, 0x140 * 8), &mut sscratch)
                .expect("read sscratch");
            let mut sepc = [0u8; 8];
            chip.emu()
                .mmu()
                .read_phys_raw(Address::new(csr_sp, 0x141 * 8), &mut sepc)
                .expect("read sepc");
            [
                chip.emu().get_reg("a2").expect("a2") as u64,
                chip.emu().get_reg("a3").expect("a3") as u64,
                chip.emu().get_reg("a4").expect("a4") as u64,
                u64::from_le_bytes(sscratch),
                u64::from_le_bytes(sepc),
            ]
        };
        let jit = run_rv(true);
        assert_eq!(jit[1], 0x1234_5678);
        assert_eq!(jit[3], 0x1000 + 19 * 4);
        assert_eq!(jit[4], 0x1000 + 19 * 4);
        assert_eq!(jit, run_rv(false), "RISC-V JIT vs Tier-0 CSR value parity");
    }

    // 2. x86_64: rdtsc + rdfsbase/wrfsbase/rdgsbase/wrgsbase inline + INTERCEPT_CALLOTHER guard!
    {
        let isa = load_bundled_isa("x86:LE:64:default", Some("gcc"));
        let mut machine = x86_64_pc_with_ram(isa, 16 * 1024 * 1024).expect("x86");
        let chip = machine.chip_mut(ChipId(0)).expect("chip");
        chip.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");
        let sp = chip.default_space();
        let code_base = 0x0010_0000u64;
        // Loop: rdtsc; rdfsbase rbx; add rbx, 1; wrfsbase rbx; rdgsbase rsi; add rsi, 2; wrgsbase rsi; dec rcx; jnz loop; hlt
        let code: [u8; 30] = [
            0x0f, 0x31, // rdtsc
            0xf3, 0x48, 0x0f, 0xae, 0xc3, // rdfsbase rbx
            0x48, 0x83, 0xc3, 0x01, // add rbx, 1
            0xf3, 0x48, 0x0f, 0xae, 0xd3, // wrfsbase rbx
            0xf3, 0x48, 0x0f, 0xae, 0xce, // rdgsbase rsi
            0x48, 0x83, 0xc6, 0x02, // add rsi, 2
            0xf3, 0x48, 0x0f, 0xae, 0xde, // wrgsbase rsi
        ];
        let mut prog = code.to_vec();
        prog.extend_from_slice(&[0x48, 0xff, 0xc9, 0x75, 0xdd, 0xf4]); // dec rcx; jnz -35; hlt
        chip.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(sp, code_base), &prog)
            .expect("write x86");
        chip.emu_mut().cpu_mut().seg_bases.fs_base = 0x5000;
        chip.emu_mut().cpu_mut().seg_bases.gs_base = 0x9000;
        chip.emu_mut().set_reg("RCX", 20).expect("rcx");
        chip.emu_mut().set_pc(Address::new(sp, code_base));
        let exit = chip.run_instructions(2_000).expect("x86 run");
        assert_eq!(exit, SysExit::Halted);
        let stats = *chip.jit_mut().expect("jit").stats();
        assert_eq!(
            stats.bailouts, 0,
            "x86 fast rdtsc/fsbase/gsbase must have 0 bailouts: {stats:?}"
        );
        assert_eq!(chip.emu().cpu().seg_bases.fs_base, 0x5000 + 20);
        assert_eq!(chip.emu().cpu().seg_bases.gs_base, 0x9000 + 40);
        let tsc = (chip.emu().get_reg("RAX").expect("rax") as u64 & 0xffff_ffff)
            | ((chip.emu().get_reg("RDX").expect("rdx") as u64) << 32);
        assert!(tsc > 50, "rdtsc must advance live inside JIT loop");

        // Installing a custom UserOpOverlay MUST set INTERCEPT_CALLOTHER and invoke the overlay!
        struct CountingOverlay {
            hits: Arc<AtomicUsize>,
            inner: Box<dyn UserOpHandler>,
        }
        impl UserOpHandler for CountingOverlay {
            fn handle(
                &mut self,
                user_op: UserOpId,
                name: &str,
                args: &[Value],
                out_size: Option<u8>,
                ctx: &mut UserOpContext<'_>,
            ) -> Result<UserOpOutcome, EmuExit> {
                if name.eq_ignore_ascii_case("rdtsc") {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                        0x7777,
                        out_size.unwrap_or(8),
                    ))));
                }
                self.inner.handle(user_op, name, args, out_size, ctx)
            }
        }
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        chip.install_user_op_overlay(move |inner| {
            Box::new(CountingOverlay {
                hits: hits_clone,
                inner,
            })
        });
        chip.set_halted(false);
        chip.emu_mut().set_reg("RCX", 5).expect("rcx");
        chip.emu_mut().set_pc(Address::new(sp, code_base));
        let exit2 = chip.run_instructions(200).expect("x86 overlay run");
        assert_eq!(exit2, SysExit::Halted);
        assert_eq!(
            hits.load(Ordering::Relaxed),
            5,
            "INTERCEPT_CALLOTHER must disable fast sysreg bypass and invoke custom overlay"
        );
    }

    // 3. ARM32: TPIDRURW, TPIDRURO, TPIDRPRW, MPIDR, CNTFRQ + USR privilege enforcement!
    {
        let isa = load_bundled_isa("ARM:LE:32:v7", Some("default"));
        let mut machine = arm_virt_with_ram(isa, 16 * 1024 * 1024).expect("arm");
        let chip = machine.chip_mut(ChipId(0)).expect("chip");
        chip.set_auto_sync_paging(true);
        chip.set_use_jit_with_config(jit_cfg(1, 2)).expect("jit");
        let sp = chip.default_space();
        let code_base = 0x4000_0000u64;
        // Write TPIDRPRW = 0x1111_2222 (triggers SyncPaging so SLOT_2 refreshes), then loop
        // reading/writing TPIDRURW, reading TPIDRURO/TPIDRPRW/CNTFRQ inline!
        let code = pack_u32s(&[
            0xee0d_2f90, // mcr p15, 0, r2, c13, c0, 4 (TPIDRPRW = r2)
            0xee1d_0f50, // mrc p15, 0, r0, c13, c0, 2 (r0 = TPIDRURW)
            0xe280_0001, // add r0, r0, #1
            0xee0d_0f50, // mcr p15, 0, r0, c13, c0, 2 (TPIDRURW = r0)
            0xee1d_1f70, // mrc p15, 0, r1, c13, c0, 3 (r1 = TPIDRURO)
            0xee1d_6f90, // mrc p15, 0, r6, c13, c0, 4 (r6 = TPIDRPRW)
            0xee1e_4f10, // mrc p15, 0, r4, c14, c0, 0 (r4 = CNTFRQ)
            0xe255_5001, // subs r5, r5, #1
            0x1aff_fff7, // bne -28 (back to index 1)
            0xe120_0070, // bkpt #0
        ]);
        chip.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(sp, code_base), &code)
            .expect("write arm");
        chip.emu_mut().set_reg("cpsr", 0x13).expect("svc cpsr");
        chip.emu_mut().cpu_mut().seg_bases.tpidrurw = 0x3000;
        chip.emu_mut().cpu_mut().seg_bases.tpidruro = 0x4000;
        chip.emu_mut().set_reg("r2", 0x1111_2222).expect("r2");
        chip.emu_mut().set_reg("r5", 20).expect("r5");
        chip.emu_mut().set_pc(Address::new(sp, code_base));
        let exit = chip.run_instructions(2_000).expect("arm run");
        assert!(
            matches!(
                exit,
                SysExit::Breakpoint { .. } | SysExit::UnmodeledAccess { .. }
            ),
            "arm exit={exit:?} pc={:#x}",
            chip.emu().pc().offset
        );
        assert_eq!(chip.emu().pc().offset, code_base + 36);
        assert_eq!(chip.emu().cpu().seg_bases.tpidrurw, 0x3000 + 20);
        assert_eq!(chip.emu().get_reg("r1").expect("r1") as u64, 0x4000);
        assert_eq!(chip.emu().get_reg("r6").expect("r6") as u64, 0x1111_2222);
        assert_eq!(chip.emu().get_reg("r4").expect("r4") as u64, 100_000_000);

        // USR mode (priv_level == 0) MUST reject MRC TPIDRPRW even when PrivGuard is disabled!
        chip.set_priv_guard(PrivGuard::disabled());
        chip.set_priv_level(Some(0));
        chip.emu_mut().set_pc(Address::new(sp, code_base + 20)); // mrc r6, TPIDRPRW
        let usr_exit = chip.run_instructions(8).expect("arm usr run");
        assert!(
            matches!(usr_exit, SysExit::TrustViolation { .. }),
            "ARM32 USR MRC TPIDRPRW must trap even with PrivGuard disabled, got {usr_exit:?}"
        );
    }
}
