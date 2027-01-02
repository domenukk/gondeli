// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-21 integration tests for:
//! 1. Structural `SoftMmu` VA-vs-PA fault-origin tracking and paged non-identity lazy-MMIO
//!    materialization (read, write, unmapped-VA negative test, and post-translation access fault).
//! 2. Default `PrivGuard::new()` fast path (JIT execution in kernel/user modes while catching all
//!    EL0/U-mode, higher-EL CSR/sysreg, read-only CSR, `strict_all_levels`, and `TVM`/`TRVM` traps).
//! 3. Self-contained offline end-to-end nested pKVM protected guest VM (`EL2` hypervisor stub,
//!    `VBAR_EL2`, `HCR_EL2.VM`, `VTTBR_EL2` Stage-2 isolation, `HVC` hypercalls `__pkvm_init`,
//!    `__pkvm_create_private_mapping`, `__pkvm_host_share_hyp`, `__pkvm_init_vm`,
//!    `__pkvm_vcpu_load`, guest `ERET` -> Stage-2 IPA fault -> `HPFAR_EL2`/`ESR_EL2`) plus
//!    deterministic `CoreFuzzDriver` + `FuzzDriver` CoW snapshot hypercall fuzzing.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{MemAccessFault, MemFaultKind, PagePerm, SoftMmu};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};
use gndli_system::mmu::aarch64_vmsa::encode_vtcr_el2;
use gndli_system::{
    Aarch64Vmsa, Chip, ChipConfig, ChipId, ChipTranslator, CoreFuzzConfig, CoreFuzzDriver,
    ExceptionLevel, FuzzDriver, FuzzOutcome, Granule, InputTarget, LAZY_MMIO_OVERLAY_THRESHOLD,
    Machine, PLIC_BASE, PLIC_SIZE, PrivGuard, RiscvPlic, RiscvSv, RiscvVaTranslator, SysExit,
    aarch64_virt_el2_with_ram, aarch64_virt_map, riscv64_virt_map, riscv64_virt_with_ram,
};

fn load_bundled_isa(lang: &str, cspec: Option<&str>) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(reg.load_language(lang, cspec).expect("load bundled isa"))
}

const A64_NOP: u32 = 0xd503_201f;
const A64_ISB: u32 = 0xd503_3fdf;
const A64_ERET: u32 = 0xd69f_03e0;
const A64_HVC_0: u32 = 0xd400_0002;
const A64_HLT_0: u32 = 0xd440_0000;
const A64_TLBI_VMALLS12E1: u32 = 0xd50c_87df;

const COND_EQ: u32 = 0x0;
const COND_NE: u32 = 0x1;
const COND_CS: u32 = 0x2;
const COND_CC: u32 = 0x3;
const COND_HI: u32 = 0x8;

const fn a64_sys(base: u32, op0: u32, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
    base | ((op0 & 3) << 19)
        | ((op1 & 7) << 16)
        | ((crn & 15) << 12)
        | ((crm & 15) << 8)
        | ((op2 & 7) << 5)
        | (rt & 31)
}
const fn a64_b(rel: i32) -> u32 {
    0x1400_0000 | ((rel as u32) & 0x03ff_ffff)
}

#[derive(Clone, Copy)]
enum Fixup {
    B,
    BCond(u32),
    Cbz(u32),
    Cbnz(u32),
}

#[derive(Default)]
struct A64Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize, Fixup)>,
}

impl A64Asm {
    fn new() -> Self {
        Self::default()
    }
    fn label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }
    fn bind(&mut self, lbl: usize) {
        self.labels[lbl] = Some(self.words.len());
    }
    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }
    fn mov_u64(&mut self, rd: u32, val: u64) {
        self.emit(0xd280_0000 | (u32::from(val as u16) << 5) | (rd & 31));
        for hw in 1..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xffff) as u16;
            if chunk != 0 {
                self.emit(0xf280_0000 | (hw << 21) | (u32::from(chunk) << 5) | (rd & 31));
            }
        }
    }
    fn mov_reg(&mut self, rd: u32, rm: u32) {
        self.emit(0xaa00_03e0 | ((rm & 31) << 16) | (rd & 31));
    }
    fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(0x9100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31));
    }
    fn cmp_imm(&mut self, rn: u32, imm12: u32) {
        self.emit(0xf100_001f | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5));
    }
    fn cmp_reg(&mut self, rn: u32, rm: u32) {
        self.emit(0xeb00_001f | ((rm & 31) << 16) | ((rn & 31) << 5));
    }
    fn lsr_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        self.emit(0xd340_fc00 | ((shift & 63) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    fn and_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8a00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    fn eor_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xca00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    fn ldr(&mut self, rt: u32, rn: u32, off: u32) {
        self.emit(0xf940_0000 | (((off / 8) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }
    fn str(&mut self, rt: u32, rn: u32, off: u32) {
        self.emit(0xf900_0000 | (((off / 8) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }
    fn mrs(&mut self, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) {
        self.emit(a64_sys(0xd520_0000, 3, op1, crn, crm, op2, rt));
    }
    fn msr(&mut self, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) {
        self.emit(a64_sys(0xd500_0000, 3, op1, crn, crm, op2, rt));
    }
    fn msr_u64(&mut self, op1: u32, crn: u32, crm: u32, op2: u32, val: u64) {
        self.mov_u64(0, val);
        self.msr(op1, crn, crm, op2, 0);
    }
    fn inc_mem(&mut self, base: u32, off: u32, tmp: u32) {
        self.ldr(tmp, base, off);
        self.add_imm(tmp, tmp, 1);
        self.str(tmp, base, off);
    }
    fn cmp_u64_b(&mut self, reg: u32, val: u64, cond: u32, lbl: usize) {
        self.mov_u64(14, val);
        self.cmp_reg(reg, 14);
        self.b_cond(cond, lbl);
    }
    fn chk_aligned(&mut self, reg: u32, lbl: usize) {
        self.mov_u64(14, 0xfff);
        self.and_reg(13, reg, 14);
        self.cbnz(13, lbl);
    }
    fn req_init(&mut self, lbl: usize) {
        self.ldr(13, 15, ST_INITIALIZED);
        self.cbz(13, lbl);
    }
    fn fix(&mut self, lbl: usize, kind: Fixup) {
        self.fixups.push((self.words.len(), lbl, kind));
        self.emit(A64_NOP);
    }
    fn b(&mut self, lbl: usize) {
        self.fix(lbl, Fixup::B);
    }
    fn b_cond(&mut self, cond: u32, lbl: usize) {
        self.fix(lbl, Fixup::BCond(cond));
    }
    fn cbz(&mut self, rt: u32, lbl: usize) {
        self.fix(lbl, Fixup::Cbz(rt));
    }
    fn cbnz(&mut self, rt: u32, lbl: usize) {
        self.fix(lbl, Fixup::Cbnz(rt));
    }
    fn finish(mut self) -> Vec<u8> {
        for (pos, lbl, kind) in self.fixups {
            let rel = (self.labels[lbl].expect("unbound") as isize - pos as isize) as i32;
            self.words[pos] = match kind {
                Fixup::B => a64_b(rel),
                Fixup::BCond(c) => 0x5400_0000 | (((rel as u32) & 0x7_ffff) << 5) | (c & 0xf),
                Fixup::Cbz(rt) => 0xb400_0000 | (((rel as u32) & 0x7_ffff) << 5) | (rt & 31),
                Fixup::Cbnz(rt) => 0xb500_0000 | (((rel as u32) & 0x7_ffff) << 5) | (rt & 31),
            };
        }
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

const fn rv_lw(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | ((rs1 & 31) << 15) | (2 << 12) | ((rd & 31) << 7) | 0x03
}
const fn rv_sw(rs2: u32, rs1: u32, imm: i32) -> u32 {
    let i = (imm as u32) & 0xfff;
    ((i >> 5) << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | (2 << 12)
        | ((i & 0x1f) << 7)
        | 0x23
}
const fn rv_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | ((rs1 & 31) << 15) | ((rd & 31) << 7) | 0x13
}
const fn rv_bne(rs1: u32, rs2: u32, off: i32) -> u32 {
    let i = off as u32;
    (((i >> 12) & 1) << 31)
        | (((i >> 5) & 0x3f) << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | (1 << 12)
        | (((i >> 1) & 0xf) << 8)
        | (((i >> 11) & 1) << 7)
        | 0x63
}
const fn rv_csr(funct3: u32, rd: u32, csr: u32, rs1: u32) -> u32 {
    ((csr & 0xfff) << 20) | ((rs1 & 31) << 15) | (funct3 << 12) | ((rd & 31) << 7) | 0x73
}

const RV_SRET: u32 = 0x1020_0073;
const RV_MRET: u32 = 0x3020_0073;
const RV_WFI: u32 = 0x1050_0073;
const RV_SFENCE_VMA: u32 = 0x1200_0073;
const RV_EBREAK: u32 = 0x0010_0073;

fn words_to_le(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn sv39_leaf(pa: u64, r: bool, w: bool, x: bool) -> u64 {
    ((pa >> 12) << 10) | 0xc1u64 | (u64::from(r) << 1) | (u64::from(w) << 2) | (u64::from(x) << 3)
}
fn map_sv39_4k(chip: &mut Chip, [l2, l1, l0]: [u64; 3], va: u64, pa: u64, x: bool) {
    for (p, v) in [
        (l2 + ((va >> 30) & 0x1ff) * 8, ((l1 >> 12) << 10) | 0x01),
        (l1 + ((va >> 21) & 0x1ff) * 8, ((l0 >> 12) << 10) | 0x01),
        (l0 + ((va >> 12) & 0x1ff) * 8, sv39_leaf(pa, true, true, x)),
    ] {
        chip.load_phys(p, &v.to_le_bytes()).expect("sv39 pte");
    }
}
fn map_riscv_csreg(chip: &mut Chip) -> AddressSpaceId {
    let id = chip
        .emu()
        .isa_info()
        .spaces
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr"))
        .expect("csr space")
        .id;
    chip.emu_mut()
        .mmu_mut()
        .map_range(Address::new(id, 0), 0x8000, PagePerm::RW | PagePerm::INIT)
        .expect("csreg");
    id
}
fn read_csr_u64(chip: &Chip, csr_space: AddressSpaceId, csr: u64) -> u64 {
    let mut b = [0u8; 8];
    chip.emu()
        .mmu()
        .read_phys_raw(Address::new(csr_space, csr * 8), &mut b)
        .expect("csr");
    u64::from_le_bytes(b)
}
#[cfg(feature = "jit")]
fn enable_det_t1_jit(chip: &mut Chip, threshold: u64) {
    chip.set_use_jit_with_config(gndli_jit::JitConfig {
        enable_t1: true,
        enable_t2: false,
        policy: gndli_jit::TierPolicy::Deterministic {
            t1_threshold: threshold,
            t2_threshold: u64::MAX,
        },
        single_vcpu: true,
        deterministic: true,
        ..gndli_jit::JitConfig::default()
    })
    .expect("enable jit");
}

#[test]
fn softmmu_tracks_post_translation_phys_fault_origin_precisely() {
    const RAM: AddressSpaceId = AddressSpaceId(0);
    const PT: [u64; 3] = [0x0010_0000, 0x0010_1000, 0x0010_2000];
    const MAPPED_PA: u64 = 0x0010_5000;
    const UNMAPPED_PA: u64 = 0x0c00_2000;
    const VA_MAPPED: u64 = 0xffff_ffc6_0040_1000;
    const VA_UNMAPPED_PA: u64 = 0xffff_ffc6_0040_2000;

    let mut mmu = SoftMmu::new();
    let addr = |o| Address::new(RAM, o);
    mmu.map_range(addr(PT[0]), 0x8000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    let mut wr = |pa: u64, v: u64| mmu.write_phys_raw(addr(pa), &v.to_le_bytes()).expect("pte");
    wr(
        PT[0] + ((VA_MAPPED >> 30) & 0x1ff) * 8,
        ((PT[1] >> 12) << 10) | 0x01,
    );
    wr(
        PT[1] + ((VA_MAPPED >> 21) & 0x1ff) * 8,
        ((PT[2] >> 12) << 10) | 0x01,
    );
    wr(
        PT[2] + ((VA_MAPPED >> 12) & 0x1ff) * 8,
        sv39_leaf(MAPPED_PA, true, true, true),
    );
    wr(
        PT[2] + ((VA_UNMAPPED_PA >> 12) & 0x1ff) * 8,
        sv39_leaf(UNMAPPED_PA, true, true, true),
    );

    let satp = (8u64 << 60) | (PT[0] >> 12);
    let tr = Arc::new(RiscvVaTranslator::new(Arc::new(Mutex::new(RiscvSv::new(
        satp,
    )))));
    tr.ctx.set_ram_space(RAM);
    mmu.set_translator(Some(tr));
    assert!(mmu.paging_enabled() && !mmu.last_fault_is_phys());

    let mut buf = [0u8; 4];
    let fault = |a| MemAccessFault::Fault {
        addr: addr(a),
        kind: MemFaultKind::Unmapped,
    };
    // 1. Post-translation physical unmapped READ records exact original VA.
    let rd = mmu.read_bytes(addr(VA_UNMAPPED_PA + 0x80), &mut buf);
    assert_eq!(rd.unwrap_err(), fault(UNMAPPED_PA + 0x80));
    assert_eq!(mmu.last_phys_fault_va(), Some(addr(VA_UNMAPPED_PA + 0x80)));
    // 2. Unmapped VA numerically aliasing UNMAPPED_PA+0x80 clears post-translation flag.
    let va_rd = mmu.read_bytes(addr(UNMAPPED_PA + 0x80), &mut buf);
    assert_eq!(va_rd.unwrap_err(), fault(UNMAPPED_PA + 0x80));
    assert!(!mmu.last_fault_is_phys() && mmu.last_phys_fault_va().is_none());
    // 3. Post-translation physical unmapped WRITE records exact original VA.
    let wr_res = mmu.write_bytes(addr(VA_UNMAPPED_PA + 0x40), &0x1234u32.to_le_bytes());
    assert_eq!(wr_res.unwrap_err(), fault(UNMAPPED_PA + 0x40));
    assert_eq!(mmu.last_phys_fault_va(), Some(addr(VA_UNMAPPED_PA + 0x40)));
    // 4. Success clears flag; post-translation unmapped FETCH records exact original VA.
    mmu.read_bytes(addr(VA_MAPPED), &mut buf).expect("mapped");
    assert!(!mmu.last_fault_is_phys());
    let fe = mmu.fetch_bytes_mut(addr(VA_UNMAPPED_PA + 0x10), &mut buf, true);
    assert_eq!(fe.unwrap_err(), fault(UNMAPPED_PA + 0x10));
    assert_eq!(mmu.last_phys_fault_va(), Some(addr(VA_UNMAPPED_PA + 0x10)));
}

#[test]
fn paged_non_identity_lazy_mmio_read_write_and_unmapped_va_negative() {
    const { assert!(PLIC_SIZE > LAZY_MMIO_OVERLAY_THRESHOLD) };
    let isa = load_bundled_isa("RISCV:LE:64:default", Some("gcc"));
    let modes: &[bool] = if cfg!(feature = "jit") {
        &[false, true]
    } else {
        &[false]
    };

    for &use_jit in modes {
        let mut m = riscv64_virt_with_ram(Arc::clone(&isa) as _, 0x0020_0000).expect("rv64");
        let chip = m.chip_mut(ChipId(0)).expect("chip");
        chip.map_peripheral(PLIC_BASE, Box::new(RiscvPlic::new("plic")))
            .expect("plic");
        #[cfg(feature = "jit")]
        if use_jit {
            enable_det_t1_jit(chip, 1);
        }
        let csr_space = map_riscv_csreg(chip);

        const RB: u64 = riscv64_virt_map::RAM_BASE;
        const CODE_VA: u64 = 0xffff_ffff_8000_0000;
        const TRAP_VA: u64 = 0xffff_ffff_8000_1000;
        const PLIC_PRIO_VA: u64 = 0xffff_ffc6_0040_0000; // write-first lazy PLIC page 0
        const PLIC_EN_VA: u64 = 0xffff_ffc6_0040_2000; // read-first lazy PLIC page 2
        const UNBACKED_VA: u64 = 0xffff_ffc6_0040_5000; // mapped VA -> unmapped PA 0x2000_0000
        const UNMAPPED_VA_ALIAS: u64 = PLIC_BASE + 0x3080; // numeric PLIC PA, unmapped in Sv39

        let code_pt = [RB + 0x1_0000, RB + 0x1_1000, RB + 0x1_2000];
        let io_pt = [RB + 0x1_0000, RB + 0x1_3000, RB + 0x1_4000];
        map_sv39_4k(chip, code_pt, CODE_VA, RB, true);
        map_sv39_4k(chip, code_pt, TRAP_VA, RB + 0x1000, true);
        map_sv39_4k(chip, io_pt, PLIC_PRIO_VA, PLIC_BASE, false);
        map_sv39_4k(chip, io_pt, PLIC_EN_VA, PLIC_BASE + 0x2000, false);
        map_sv39_4k(chip, io_pt, UNBACKED_VA, 0x2000_0000, false);

        let prog = words_to_le(&[
            rv_sw(11, 10, 4),
            rv_lw(12, 10, 4),
            rv_lw(14, 13, 0x80),
            rv_sw(15, 13, 0x80),
            rv_lw(16, 13, 0x80),
            RV_EBREAK,
        ]);
        chip.load_phys(RB, &prog).expect("prog");
        chip.load_phys(
            RB + 0x1000,
            &words_to_le(&[rv_addi(0, 0, 0), rv_addi(0, 0, 0)]),
        )
        .expect("trap");

        let satp = (8u64 << 60) | (code_pt[0] >> 12);
        let mmu_ref = chip.emu_mut().mmu_mut();
        mmu_ref
            .write_phys_raw(Address::new(csr_space, 0x180 * 8), &satp.to_le_bytes())
            .expect("satp");
        mmu_ref
            .write_phys_raw(Address::new(csr_space, 0x105 * 8), &TRAP_VA.to_le_bytes())
            .expect("stvec");
        let sv = Arc::new(Mutex::new(RiscvSv::new(satp)));
        chip.set_translator(Some(ChipTranslator::from_riscv(sv)));
        chip.set_auto_sync_paging(true);
        chip.set_priv_level(Some(1));
        let sp = chip.default_space();
        for (r, v) in [
            ("a0", PLIC_PRIO_VA),
            ("a1", 5),
            ("a3", PLIC_EN_VA),
            ("a5", 2),
        ] {
            chip.emu_mut().set_reg(r, u128::from(v)).expect(r);
        }
        chip.emu_mut().set_pc(Address::new(sp, CODE_VA));

        assert_eq!(
            chip.run_instructions(5).expect("lazy plic"),
            SysExit::QuantumLimit
        );
        let r = |n| chip.emu().get_reg(n).unwrap();
        assert_eq!(chip.emu().pc().offset, CODE_VA + 20, "use_jit={use_jit}");
        assert_eq!((r("a2"), r("a4"), r("a6")), (5, 0, 2));

        // Negative 1: Unmapped VA aliasing PLIC PA+0x3080 MUST NOT materialize (scause=13).
        chip.load_phys(RB + 0x100, &rv_lw(14, 10, 0).to_le_bytes())
            .expect("neg");
        let run_fault = |chip: &mut Chip, va: u64| {
            chip.emu_mut().set_reg("a0", u128::from(va)).expect("a0");
            chip.emu_mut().set_pc(Address::new(sp, CODE_VA + 0x100));
            assert_eq!(
                chip.run_instructions(1).expect("fault"),
                SysExit::QuantumLimit
            );
            let scause = read_csr_u64(chip, csr_space, 0x142);
            let stval = read_csr_u64(chip, csr_space, 0x143);
            (scause, stval)
        };
        assert_eq!(run_fault(chip, UNMAPPED_VA_ALIAS), (13, UNMAPPED_VA_ALIAS));
        assert_eq!(chip.emu().pc().offset, TRAP_VA + 4, "use_jit={use_jit}");
        assert!(chip.read_phys(UNMAPPED_VA_ALIAS, &mut [0u8; 1]).is_err());

        // Negative 2: Mapped VA -> unmapped non-MMIO PA delivers Load Access Fault (scause=5)
        // with stval == original VA (never leaking post-translation PA).
        assert_eq!(run_fault(chip, UNBACKED_VA + 0x14), (5, UNBACKED_VA + 0x14));
    }
}

// ===========================================================================
// Deliverable 2 Tests: Default PrivGuard-ON Fast Path & Security Enforcement
// ===========================================================================

#[test]
fn priv_guard_default_on_jit_runs_fast_while_catching_all_violations() {
    let rv_isa = load_bundled_isa("RISCV:LE:64:default", Some("gcc"));
    let mut m = riscv64_virt_with_ram(rv_isa as _, 0x0010_0000).expect("rv64");
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    assert!(chip.priv_guard().enabled);
    let _csr = map_riscv_csreg(chip);
    #[cfg(feature = "jit")]
    enable_det_t1_jit(chip, 2);

    const BASE: u64 = riscv64_virt_map::RAM_BASE;
    let sp = chip.default_space();
    chip.load_phys(
        BASE,
        &words_to_le(&[rv_addi(5, 5, -1), rv_bne(5, 0, -4), RV_EBREAK]),
    )
    .expect("loop");

    let check_ok = |chip: &mut Chip, off: u64, insn: u32| {
        chip.load_phys(BASE + off, &insn.to_le_bytes()).expect("ok");
        chip.emu_mut().set_pc(Address::new(sp, BASE + off));
        assert_eq!(chip.run_instructions(1).expect("ok"), SysExit::QuantumLimit);
    };
    let check_denied = |chip: &mut Chip, off: u64, insns: &[u32], tag: &str| {
        for (i, &insn) in insns.iter().enumerate() {
            let addr = BASE + off + (i as u64) * 4;
            chip.load_phys(addr, &insn.to_le_bytes()).expect("insn");
            chip.emu_mut().set_pc(Address::new(sp, addr));
            let ex = chip.run_instructions(2).expect("run");
            assert!(
                matches!(ex, SysExit::TrustViolation { addr: a, .. } if a == addr),
                "{tag} #{i}: {ex:?}"
            );
        }
    };

    // Default `riscv64_virt_with_ram` (NO `set_priv_level`, default S-mode `priv_level() == 1`):
    // MUST fail-closed on M-mode CSRs (`mstatus`/`mtvec`/`mret`) and RO CSR writes (`cycle`/
    // `mvendorid`), while running ALU + S-mode CSR hot loops on JIT!
    check_denied(
        chip,
        0x200,
        &[
            rv_csr(2, 10, 0x300, 0),
            rv_csr(1, 0, 0x305, 10),
            rv_csr(1, 0, 0xf11, 10),
            rv_csr(1, 0, 0xc00, 10),
            RV_MRET,
        ],
        "default-S",
    );
    chip.emu_mut().set_reg("t0", 200).expect("t0");
    chip.emu_mut().set_pc(Address::new(sp, BASE));
    assert_eq!(chip.run_instructions(400).unwrap(), SysExit::QuantumLimit);
    assert_eq!(chip.emu().get_reg("t0").unwrap(), 0);
    #[cfg(feature = "jit")]
    assert!(chip.jit().unwrap().stats().jit_blocks_executed() > 0);
    check_ok(chip, 0x100, rv_csr(2, 10, 0x100, 0));

    // Hot JIT block containing an S-mode CSR (`csrr a0, sstatus`): compiles & runs in S-mode,
    // then MUST trap `TrustViolation` when re-entered in U-mode WITHOUT flushing JIT!
    let csr_loop = words_to_le(&[rv_csr(2, 10, 0x100, 0), rv_addi(5, 5, -1), rv_bne(5, 0, -8)]);
    chip.load_phys(BASE + 0x500, &csr_loop).expect("csr loop");
    chip.emu_mut().set_reg("t0", 16).expect("t0 csr");
    chip.emu_mut().set_pc(Address::new(sp, BASE + 0x500));
    assert_eq!(chip.run_instructions(48).unwrap(), SysExit::QuantumLimit);
    assert_eq!(chip.emu().get_reg("t0").unwrap(), 0);
    chip.set_priv_level(Some(1));
    check_denied(chip, 0x200, &[rv_csr(2, 10, 0x300, 0), RV_MRET], "S-mode");

    // U-mode: re-entering the already-compiled S-mode CSR JIT block traps without JIT flush;
    // normal ALU loop runs on JIT; rdtime OK; S-mode CSRs/RO writes/sret/wfi/sfence trap!
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_reg("t0", 4).expect("t0 u csr");
    chip.emu_mut().set_pc(Address::new(sp, BASE + 0x500));
    let ex_hot = chip.run_instructions(12).expect("u hot csr");
    assert!(matches!(ex_hot, SysExit::TrustViolation { addr, .. } if addr == BASE + 0x500));
    chip.emu_mut().set_reg("t0", 100).expect("t0 u");
    chip.emu_mut().set_pc(Address::new(sp, BASE));
    #[cfg(feature = "jit")]
    let before = chip.jit().unwrap().stats().jit_blocks_executed();
    assert_eq!(chip.run_instructions(200).unwrap(), SysExit::QuantumLimit);
    assert_eq!(chip.emu().get_reg("t0").unwrap(), 0);
    #[cfg(feature = "jit")]
    assert!(chip.jit().unwrap().stats().jit_blocks_executed() > before);
    check_ok(chip, 0x300, rv_csr(2, 10, 0xc01, 0));
    check_denied(
        chip,
        0x320,
        &[
            rv_csr(2, 10, 0x100, 0),
            rv_csr(1, 0, 0x180, 10),
            rv_csr(1, 0, 0xc01, 10),
            RV_SRET,
            RV_WFI,
            RV_SFENCE_VMA,
        ],
        "U-mode",
    );

    // M-mode: mstatus write OK, RO mvendorid write still traps!
    chip.set_priv_level(Some(3));
    check_ok(chip, 0x400, rv_csr(1, 0, 0x300, 10));
    check_denied(chip, 0x404, &[rv_csr(1, 0, 0xf11, 10)], "M-mode RO");

    // Default AArch64 Chip::new (NO `el3`, NO `set_priv_level`) + EL1 TVM/TRVM enforcement.
    let a64_isa = load_bundled_isa("AARCH64:LE:64:v8A", Some("default"));
    let check_a64_pair = |c: &mut Chip, base: u64, words: [u32; 2]| {
        let sp = c.default_space();
        c.load_phys(base, &words_to_le(&words)).expect("a64 insns");
        for off in [0u64, 4] {
            c.emu_mut().set_pc(Address::new(sp, base + off));
            let ex = c.run_instructions(2).expect("a64");
            assert!(matches!(ex, SysExit::TrustViolation { addr, .. } if addr == base + off));
        }
    };
    let mut bare = Chip::new(
        ChipConfig::new(ChipId(0), "a64-bare"),
        Arc::clone(&a64_isa) as _,
    )
    .expect("bare");
    bare.map_ram(0x10_0000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    check_a64_pair(
        &mut bare,
        0x10_0000,
        [
            a64_sys(0xd520_0000, 3, 4, 1, 0, 0, 0), // MRS x0, SCTLR_EL2
            a64_sys(0xd500_0000, 3, 0, 0, 0, 0, 0), // MSR MIDR_EL1, x0 (RO)
        ],
    );
    let mut am = aarch64_virt_el2_with_ram(a64_isa as _, 0x0010_0000).expect("a64");
    let achip = am.chip_mut(ChipId(0)).expect("achip");
    achip.set_priv_level(Some(1));
    achip.set_priv_guard(PrivGuard {
        trap_tvm: true,
        trap_trvm: true,
        strict_all_levels: true,
        ..PrivGuard::new()
    });
    check_a64_pair(
        achip,
        aarch64_virt_map::RAM_BASE,
        [
            a64_sys(0xd500_0000, 3, 0, 1, 0, 0, 0), // MSR SCTLR_EL1, x0 (TVM)
            a64_sys(0xd520_0000, 3, 0, 2, 0, 0, 0), // MRS x0, TTBR0_EL1 (TRVM)
        ],
    );
}

// ===========================================================================
// Deliverable 3: End-to-End Nested pKVM Protected Guest VM & Hypercall Fuzzer
// ===========================================================================

const PKVM_RAM_BASE: u64 = aarch64_virt_map::RAM_BASE;
const PKVM_RAM_SIZE: u64 = 0x0020_0000;
const HYP_BOOT_PA: u64 = PKVM_RAM_BASE;
const HYP_STACK_TOP: u64 = PKVM_RAM_BASE + 0x0000_3f00;
const HYP_VBAR_PA: u64 = PKVM_RAM_BASE + 0x0000_4000;
const HYP_HANDLER_PA: u64 = PKVM_RAM_BASE + 0x0000_6000;
const HYP_STATE_PA: u64 = PKVM_RAM_BASE + 0x0000_8000;
const HOST_S2_L0: u64 = PKVM_RAM_BASE + 0x0001_0000;
const HOST_S2_L3: u64 = PKVM_RAM_BASE + 0x0001_3000;
const GUEST_S2_L0: u64 = PKVM_RAM_BASE + 0x0002_0000;
const GUEST_S2_L3: u64 = PKVM_RAM_BASE + 0x0002_3000;
const HOST_EL1_ENTRY: u64 = PKVM_RAM_BASE + 0x0004_0000;
const HOST_STACK_TOP: u64 = PKVM_RAM_BASE + 0x0004_1f00;
const HOST_SHARED_PA: u64 = PKVM_RAM_BASE + 0x0004_2000;
const HOST_SHARED_PFN: u64 = HOST_SHARED_PA >> 12;
const HOST_FUZZ_ENTRY: u64 = PKVM_RAM_BASE + 0x0004_4000;
const HOST_FUZZ_BUF_PA: u64 = PKVM_RAM_BASE + 0x0004_5000;
const GUEST_CODE_PA: u64 = PKVM_RAM_BASE + 0x0008_0000;
const GUEST_PRIV_PA: u64 = PKVM_RAM_BASE + 0x0008_1000;
const GUEST_CODE_IPA: u64 = PKVM_RAM_BASE + 0x0009_0000;
const GUEST_PRIV_IPA: u64 = PKVM_RAM_BASE + 0x0009_1000;
const GUEST_MMIO_FAULT_IPA: u64 = PKVM_RAM_BASE + 0x0009_5000;

const GUEST_SECRET_MAGIC: u64 = 0x5345_4352_4554_cafe;
const GUEST_XOR_MASK: u64 = 0x1337_0000_0000_1337;
const HOST_VM_EXIT_MAGIC: u64 = 0x4b56_4d32;
const HOST_EACCES_SENTINEL: u64 = 0xdead_eacc;
const PKVM_ERR_PERM: u64 = (-1i64) as u64;
const PKVM_ERR_INVAL: u64 = (-22i64) as u64;
const PKVM_ERR_NOSYS: u64 = (-38i64) as u64;

const HVC_PKVM_INIT: u64 = 1;
const HVC_PKVM_CREATE_PRIVATE_MAPPING: u64 = 2;
const HVC_PKVM_HOST_SHARE_HYP: u64 = 3;
const HVC_PKVM_INIT_VM: u64 = 4;
const HVC_PKVM_VCPU_LOAD: u64 = 5;

const ST_INITIALIZED: u32 = 0x00;
const ST_PRIV_MAP_PHYS: u32 = 0x08;
const ST_SHARED_PFN: u32 = 0x10;
const ST_VM_HANDLE: u32 = 0x18;
const ST_IN_GUEST: u32 = 0x20;
const ST_SAVED_HOST_ELR: u32 = 0x28;
const ST_SAVED_HOST_SPSR: u32 = 0x30;
const ST_SAVED_HOST_VTTBR: u32 = 0x38;
const ST_GUEST_S2_FAULTS: u32 = 0x40;
const ST_GUEST_S2_HPFAR: u32 = 0x48;
const ST_GUEST_S2_ESR: u32 = 0x50;
const ST_GUEST_S2_FAR: u32 = 0x58;
const ST_HOST_S2_VIOLATIONS: u32 = 0x60;
const ST_HOST_S2_HPFAR: u32 = 0x68;
const ST_HOST_S2_ESR: u32 = 0x70;
const ST_HVC_TOTAL: u32 = 0x78;
const ST_HVC_UNKNOWN: u32 = 0x80;

const S2_DESC_TBL: u64 = 0b11;
const S2_DESC_PAGE: u64 = 0b11 | (1 << 10) | (0b11 << 6);
const HCR_EL2_VM: u64 = 1 << 0;
const SPSR_EL1H: u64 = 0x3c5;

const fn expected_hpfar(ipa: u64) -> u64 {
    ((ipa >> 12) << 4) & 0x0000_0fff_ffff_fff0
}
const fn s2_l3_entry_addr(l3_base: u64, ipa: u64) -> u64 {
    l3_base + (((ipa >> 12) & 0x1ff) * 8)
}
fn wr64(chip: &mut Chip, pa: u64, val: u64) {
    chip.load_phys(pa, &val.to_le_bytes()).expect("wr64");
}
fn rd64(chip: &Chip, pa: u64) -> u64 {
    let mut b = [0u8; 8];
    chip.read_phys(pa, &mut b).expect("rd64");
    u64::from_le_bytes(b)
}

fn build_hyp_boot_stub(el1_entry: u64) -> Vec<u8> {
    let mut a = A64Asm::new();
    a.msr_u64(4, 12, 0, 0, HYP_VBAR_PA); // VBAR_EL2
    a.msr_u64(4, 2, 1, 2, encode_vtcr_el2(16, Granule::Kb4, 2)); // VTCR_EL2
    a.msr_u64(4, 2, 1, 0, HOST_S2_L0 | (1u64 << 48)); // VTTBR_EL2 (Host VMID=1)
    a.msr_u64(4, 1, 1, 0, HCR_EL2_VM); // HCR_EL2
    a.msr_u64(4, 4, 1, 0, HOST_STACK_TOP); // SP_EL1
    a.msr_u64(0, 1, 0, 2, 3u64 << 20); // CPACR_EL1 (FPEN=3)
    a.msr_u64(4, 4, 0, 1, el1_entry); // ELR_EL2
    a.msr_u64(4, 4, 0, 0, SPSR_EL1H); // SPSR_EL2
    a.emit(A64_ISB);
    a.emit(A64_ERET);
    a.finish()
}

fn build_hyp_sync_handler() -> Vec<u8> {
    let mut a = A64Asm::new();
    let (l_hvc, l_s2, l_host_s2) = (a.label(), a.label(), a.label());
    let (l_init, l_pmap, l_share, l_vm, l_vcpu) =
        (a.label(), a.label(), a.label(), a.label(), a.label());
    let (l_inval, l_perm, l_nosys, l_ok, l_eret) =
        (a.label(), a.label(), a.label(), a.label(), a.label());

    a.mov_u64(15, HYP_STATE_PA);
    a.mrs(4, 5, 2, 0, 9); // ESR_EL2
    a.lsr_imm(10, 9, 26);
    for (ec, lbl) in [(0x16, l_hvc), (0x24, l_s2), (0x20, l_s2)] {
        a.cmp_imm(10, ec);
        a.b_cond(COND_EQ, lbl);
    }
    a.b(l_nosys);

    // Stage-2 Abort (Protected Guest exit OR Host EL1 isolation violation)
    a.bind(l_s2);
    a.mrs(4, 6, 0, 4, 11); // HPFAR_EL2
    a.mrs(4, 6, 0, 0, 12); // FAR_EL2
    a.ldr(13, 15, ST_IN_GUEST);
    a.cbz(13, l_host_s2);
    a.str(11, 15, ST_GUEST_S2_HPFAR);
    a.str(9, 15, ST_GUEST_S2_ESR);
    a.str(12, 15, ST_GUEST_S2_FAR);
    a.inc_mem(15, ST_GUEST_S2_FAULTS, 13);
    a.mov_u64(13, 0);
    a.str(13, 15, ST_IN_GUEST);
    for (off, crn, crm, op2) in [
        (ST_SAVED_HOST_VTTBR, 2, 1, 0),
        (ST_SAVED_HOST_ELR, 4, 0, 1),
        (ST_SAVED_HOST_SPSR, 4, 0, 0),
    ] {
        a.ldr(13, 15, off);
        a.msr(4, crn, crm, op2, 13);
    }
    a.emit(A64_ISB);
    a.mov_u64(0, HOST_VM_EXIT_MAGIC);
    a.mov_reg(1, 11);
    a.mov_reg(2, 9);
    a.b(l_eret);

    a.bind(l_host_s2);
    a.str(11, 15, ST_HOST_S2_HPFAR);
    a.str(9, 15, ST_HOST_S2_ESR);
    a.inc_mem(15, ST_HOST_S2_VIOLATIONS, 13);
    a.mrs(4, 4, 0, 1, 13);
    a.add_imm(13, 13, 4);
    a.msr(4, 4, 0, 1, 13);
    a.mov_u64(0, HOST_EACCES_SENTINEL);
    a.b(l_eret);

    // HVC Dispatch (x0 = id, x1..x3 = args)
    a.bind(l_hvc);
    a.inc_mem(15, ST_HVC_TOTAL, 13);
    for (id, lbl) in [
        (HVC_PKVM_INIT, l_init),
        (HVC_PKVM_CREATE_PRIVATE_MAPPING, l_pmap),
        (HVC_PKVM_HOST_SHARE_HYP, l_share),
        (HVC_PKVM_INIT_VM, l_vm),
        (HVC_PKVM_VCPU_LOAD, l_vcpu),
    ] {
        a.cmp_imm(0, id as u32);
        a.b_cond(COND_EQ, lbl);
    }
    a.b(l_nosys);

    // 1. __pkvm_init(phys=x1, size=x2)
    a.bind(l_init);
    a.ldr(13, 15, ST_INITIALIZED);
    a.cbnz(13, l_perm);
    a.chk_aligned(1, l_inval);
    a.cbz(2, l_inval);
    a.cmp_u64_b(2, 0x0010_0000, COND_HI, l_inval);
    a.cmp_u64_b(1, PKVM_RAM_BASE, COND_CC, l_inval);
    a.mov_u64(13, 1);
    a.str(13, 15, ST_INITIALIZED);
    a.b(l_ok);

    // 2. __pkvm_create_private_mapping(phys=x1, size=x2)
    a.bind(l_pmap);
    a.req_init(l_perm);
    a.chk_aligned(1, l_inval);
    a.cmp_u64_b(1, HOST_EL1_ENTRY, COND_CC, l_perm);
    a.cmp_u64_b(1, GUEST_CODE_PA, COND_CS, l_perm);
    a.cmp_u64_b(2, 0x1000, COND_CC, l_inval);
    a.cmp_u64_b(2, 0x1_0000, COND_HI, l_inval);
    a.str(1, 15, ST_PRIV_MAP_PHYS);
    a.b(l_ok);

    // 3. __pkvm_host_share_hyp(pfn=x1)
    a.bind(l_share);
    a.req_init(l_perm);
    a.cmp_u64_b(1, HOST_SHARED_PFN, COND_NE, l_perm);
    a.str(1, 15, ST_SHARED_PFN);
    a.b(l_ok);

    // 4. __pkvm_init_vm(vm_handle=x1, guest_s2_l0=x2): revoke Guest pages from Host Stage-2 + TLBI!
    a.bind(l_vm);
    a.req_init(l_perm);
    a.cbz(1, l_inval);
    a.cmp_imm(1, 4);
    a.b_cond(COND_HI, l_inval);
    a.cmp_u64_b(2, GUEST_S2_L0, COND_NE, l_inval);
    a.mov_u64(13, 0);
    for pa in [GUEST_CODE_PA, GUEST_PRIV_PA] {
        a.mov_u64(14, s2_l3_entry_addr(HOST_S2_L3, pa));
        a.str(13, 14, 0);
    }
    a.emit(A64_TLBI_VMALLS12E1);
    a.emit(A64_ISB);
    a.str(1, 15, ST_VM_HANDLE);
    a.mov_reg(0, 1);
    a.b(l_eret);

    // 5. __pkvm_vcpu_load(vm_handle=x1, guest_entry_ipa=x2, vcpu_idx=x3): switch to Guest VMID=2!
    a.bind(l_vcpu);
    a.ldr(13, 15, ST_VM_HANDLE);
    a.cbz(13, l_perm);
    a.cmp_reg(1, 13);
    a.b_cond(COND_NE, l_inval);
    a.cmp_u64_b(2, GUEST_CODE_IPA, COND_NE, l_inval);
    a.cmp_imm(3, 4);
    a.b_cond(COND_CS, l_inval);
    for (off, crn, crm, op2) in [
        (ST_SAVED_HOST_ELR, 4, 0, 1),
        (ST_SAVED_HOST_SPSR, 4, 0, 0),
        (ST_SAVED_HOST_VTTBR, 2, 1, 0),
    ] {
        a.mrs(4, crn, crm, op2, 13);
        a.str(13, 15, off);
    }
    a.mov_u64(13, 1);
    a.str(13, 15, ST_IN_GUEST);
    a.mov_u64(13, GUEST_S2_L0 | (2u64 << 48));
    a.msr(4, 2, 1, 0, 13);
    a.msr(4, 4, 0, 1, 2);
    a.mov_u64(13, SPSR_EL1H);
    a.msr(4, 4, 0, 0, 13);
    a.emit(A64_ISB);
    a.b(l_eret);

    for (lbl, code) in [
        (l_ok, 0),
        (l_inval, PKVM_ERR_INVAL),
        (l_perm, PKVM_ERR_PERM),
    ] {
        a.bind(lbl);
        a.mov_u64(0, code);
        a.b(l_eret);
    }
    a.bind(l_nosys);
    a.inc_mem(15, ST_HVC_UNKNOWN, 13);
    a.mov_u64(0, PKVM_ERR_NOSYS);
    a.bind(l_eret);
    a.emit(A64_ERET);
    a.finish()
}

fn build_protected_guest_code() -> Vec<u8> {
    let mut a = A64Asm::new();
    a.mov_u64(5, GUEST_PRIV_IPA);
    a.ldr(4, 5, 0);
    a.mov_u64(6, GUEST_XOR_MASK);
    a.eor_reg(4, 4, 6);
    a.str(4, 5, 8);
    a.mov_u64(5, GUEST_MMIO_FAULT_IPA);
    a.ldr(4, 5, 0); // Stage-2 Data Abort -> EL2
    a.emit(A64_HLT_0);
    a.finish()
}

fn build_host_e2e_program() -> Vec<u8> {
    let mut a = A64Asm::new();
    for &(id, a1, a2, a3, dst) in &[
        (HVC_PKVM_INIT, HOST_EL1_ENTRY, 0x1_0000, 0, 19u32),
        (
            HVC_PKVM_CREATE_PRIVATE_MAPPING,
            HOST_SHARED_PA,
            0x1000,
            0,
            20,
        ),
        (HVC_PKVM_HOST_SHARE_HYP, HOST_SHARED_PFN, 0, 0, 21),
        (HVC_PKVM_HOST_SHARE_HYP, GUEST_PRIV_PA >> 12, 0, 0, 22),
        (HVC_PKVM_INIT_VM, 1, GUEST_S2_L0, 0, 23),
    ] {
        a.mov_u64(0, id);
        a.mov_u64(1, a1);
        a.mov_u64(2, a2);
        a.mov_u64(3, a3);
        a.emit(A64_HVC_0);
        a.mov_reg(dst, 0);
    }
    a.mov_u64(5, GUEST_PRIV_PA);
    a.mov_u64(6, 0xbaad_f00d_baad_f00d);
    a.mov_u64(7, 0x1111_2222_3333_4444);
    a.ldr(7, 5, 0);
    a.mov_reg(24, 0);
    a.str(6, 5, 0);
    a.mov_reg(25, 0);
    a.mov_u64(0, HVC_PKVM_VCPU_LOAD);
    a.mov_u64(1, 1);
    a.mov_u64(2, GUEST_CODE_IPA);
    a.mov_u64(3, 0);
    a.emit(A64_HVC_0);
    a.mov_reg(26, 0);
    a.mov_reg(27, 1);
    a.mov_reg(28, 2);
    a.emit(A64_HLT_0);
    a.finish()
}

fn build_host_fuzz_harness() -> Vec<u8> {
    let mut a = A64Asm::new();
    a.mov_u64(8, HOST_FUZZ_BUF_PA);
    for r in 0..4u32 {
        a.ldr(r, 8, r * 8);
    }
    a.emit(A64_HVC_0);
    a.mov_reg(19, 0);
    a.mov_u64(5, GUEST_PRIV_PA);
    a.mov_u64(6, 0xdead_beef_cafe_babe);
    a.mov_u64(7, 0);
    a.ldr(7, 5, 0);
    a.str(6, 5, 0);
    a.emit(A64_HLT_0);
    a.finish()
}

fn setup_pkvm_machine(isa: Arc<CompiledIsa>, host_entry: u64, host_code: &[u8]) -> Machine {
    let mut m = aarch64_virt_el2_with_ram(isa as _, PKVM_RAM_SIZE).expect("a64 el2");
    let chip = m.chip_mut(ChipId(0)).expect("chip");

    for (l0, l3) in [(HOST_S2_L0, HOST_S2_L3), (GUEST_S2_L0, GUEST_S2_L3)] {
        wr64(chip, l0, (l0 + 0x1000) | S2_DESC_TBL);
        wr64(chip, l0 + 0x1008, (l0 + 0x2000) | S2_DESC_TBL);
        wr64(chip, l0 + 0x2000, l3 | S2_DESC_TBL);
    }
    let host_pages = [
        HOST_EL1_ENTRY,
        PKVM_RAM_BASE + 0x4_1000,
        HOST_SHARED_PA,
        HOST_FUZZ_ENTRY,
        HOST_FUZZ_BUF_PA,
        GUEST_CODE_PA,
        GUEST_PRIV_PA,
    ];
    for pa in host_pages {
        wr64(chip, s2_l3_entry_addr(HOST_S2_L3, pa), pa | S2_DESC_PAGE);
    }
    for (ipa, pa) in [
        (GUEST_CODE_IPA, GUEST_CODE_PA),
        (GUEST_PRIV_IPA, GUEST_PRIV_PA),
    ] {
        wr64(chip, s2_l3_entry_addr(GUEST_S2_L3, ipa), pa | S2_DESC_PAGE);
    }

    let vec_rel = ((HYP_HANDLER_PA as isize - (HYP_VBAR_PA + 0x400) as isize) / 4) as i32;
    for (pa, bytes) in [
        (HYP_BOOT_PA, build_hyp_boot_stub(host_entry)),
        (HYP_VBAR_PA + 0x400, a64_b(vec_rel).to_le_bytes().to_vec()),
        (HYP_HANDLER_PA, build_hyp_sync_handler()),
        (GUEST_CODE_PA, build_protected_guest_code()),
        (host_entry, host_code.to_vec()),
    ] {
        chip.load_phys(pa, &bytes).expect("load image");
    }
    wr64(chip, GUEST_PRIV_PA, GUEST_SECRET_MAGIC);
    let vmsa = Arc::new(Mutex::new(Aarch64Vmsa::new()));
    chip.set_translator(Some(ChipTranslator::from_aarch64(vmsa)));
    chip.set_auto_sync_paging(true);
    assert!(chip.priv_guard().enabled);
    chip.emu_mut()
        .set_reg("sp", u128::from(HYP_STACK_TOP))
        .expect("sp");
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, HYP_BOOT_PA));
    m
}

fn build_fuzz_corpus() -> Vec<[u8; 32]> {
    let seeds: &[(u64, u64, u64, u64)] = &[
        (HVC_PKVM_INIT, HOST_EL1_ENTRY, 0x1000, 0),
        (HVC_PKVM_INIT, 0x123, 0x1000, 0),
        (HVC_PKVM_CREATE_PRIVATE_MAPPING, HOST_SHARED_PA, 0x1000, 0),
        (HVC_PKVM_CREATE_PRIVATE_MAPPING, HYP_STATE_PA, 0x1000, 0),
        (HVC_PKVM_CREATE_PRIVATE_MAPPING, GUEST_PRIV_PA, 0x1000, 0),
        (HVC_PKVM_CREATE_PRIVATE_MAPPING, HOST_SHARED_PA, 0, 0),
        (HVC_PKVM_CREATE_PRIVATE_MAPPING, HOST_SHARED_PA, u64::MAX, 0),
        (HVC_PKVM_HOST_SHARE_HYP, HOST_SHARED_PFN, 0, 0),
        (HVC_PKVM_HOST_SHARE_HYP, GUEST_PRIV_PA >> 12, 0, 0),
        (HVC_PKVM_HOST_SHARE_HYP, HYP_HANDLER_PA >> 12, 0, 0),
        (HVC_PKVM_INIT_VM, 0, GUEST_S2_L0, 0),
        (HVC_PKVM_INIT_VM, 5, GUEST_S2_L0, 0),
        (HVC_PKVM_INIT_VM, 2, HOST_S2_L0, 0),
        (HVC_PKVM_INIT_VM, 1, GUEST_S2_L0, 0),
        (HVC_PKVM_VCPU_LOAD, 1, GUEST_CODE_IPA, 0),
        (HVC_PKVM_VCPU_LOAD, 1, GUEST_CODE_IPA, 99),
        (HVC_PKVM_VCPU_LOAD, 9, GUEST_CODE_IPA, 0),
        (HVC_PKVM_VCPU_LOAD, 1, HYP_HANDLER_PA, 0),
        (0, 0, 0, 0),
        (0xc600_0000, u64::MAX, 1, 2),
        (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
    ];
    let pack = |(id, a1, a2, a3): (u64, u64, u64, u64)| {
        let mut b = [0u8; 32];
        for (i, v) in [id, a1, a2, a3].into_iter().enumerate() {
            b[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        b
    };
    let mut corpus: Vec<[u8; 32]> = seeds.iter().copied().map(pack).collect();
    let mut rng: u64 = 0x2026_504b_564d_0021;
    let mut next_u64 = || {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    while corpus.len() < 64 {
        let id = match next_u64() % 8 {
            p @ 0..=5 => p,
            6 => 0x8600_0000 | (next_u64() & 0xff),
            _ => next_u64(),
        };
        let a1s = [
            HOST_SHARED_PA,
            GUEST_PRIV_PA,
            HYP_STATE_PA,
            next_u64() & 7,
            next_u64(),
        ];
        let a2s = [
            GUEST_CODE_IPA,
            GUEST_S2_L0,
            (next_u64() & 0x1f) << 12,
            next_u64(),
        ];
        let a1 = a1s[(next_u64() % 5) as usize];
        let a2 = a2s[(next_u64() % 4) as usize];
        corpus.push(pack((id, a1, a2, next_u64() & 0xf)));
    }
    corpus
}

#[test]
fn pkvm_nested_protected_guest_lifecycle_and_stage2_isolation() {
    let isa = load_bundled_isa("AARCH64:LE:64:v8A", Some("default"));
    let host_prog = build_host_e2e_program();

    let run_once = || {
        let mut m = setup_pkvm_machine(Arc::clone(&isa), HOST_EL1_ENTRY, &host_prog);
        let chip = m.chip_mut(ChipId(0)).expect("chip");
        assert_eq!(
            chip.run_instructions(2_000).expect("pkvm e2e"),
            SysExit::Halted
        );
        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El1);
        let r = |n: &str| chip.emu().get_reg(n).expect(n) as u64;
        let st = |off: u32| rd64(chip, HYP_STATE_PA + u64::from(off));
        assert_eq!(
            (r("x19"), r("x20"), r("x21"), r("x22"), r("x23")),
            (0, 0, 0, PKVM_ERR_PERM, 1)
        );
        assert_eq!(
            (r("x24"), r("x25")),
            (HOST_EACCES_SENTINEL, HOST_EACCES_SENTINEL)
        );
        assert_eq!(
            (r("x7"), rd64(chip, GUEST_PRIV_PA)),
            (0x1111_2222_3333_4444, GUEST_SECRET_MAGIC)
        );
        assert_eq!(
            rd64(chip, GUEST_PRIV_PA + 8),
            GUEST_SECRET_MAGIC ^ GUEST_XOR_MASK
        );
        assert_eq!(
            (r("x26"), r("x27")),
            (HOST_VM_EXIT_MAGIC, expected_hpfar(GUEST_MMIO_FAULT_IPA))
        );
        let esr = r("x28");
        assert!((esr >> 26) == 0x24 && (esr & 0x3f) == 0x07 && (esr & (1 << 24)) != 0);
        assert_eq!((st(ST_INITIALIZED), st(ST_GUEST_S2_FAULTS)), (1, 1));
        assert_eq!(
            (st(ST_GUEST_S2_FAR), st(ST_HOST_S2_VIOLATIONS)),
            (GUEST_MMIO_FAULT_IPA, 2)
        );
        assert_eq!(st(ST_HOST_S2_HPFAR), expected_hpfar(GUEST_PRIV_PA));
        assert_eq!(rd64(chip, s2_l3_entry_addr(HOST_S2_L3, GUEST_PRIV_PA)), 0);
        m.state_digest()
    };

    assert_eq!(run_once(), run_once(), "pKVM VM must be deterministic");
}

#[test]
fn pkvm_kvm_nvhe_hypercall_fuzz_driver_cow_determinism_and_isolation() {
    let isa = load_bundled_isa("AARCH64:LE:64:v8A", Some("default"));
    let corpus = build_fuzz_corpus();
    let mem_target = |addr| InputTarget::Memory {
        addr,
        max_len: 32,
        len_reg: None,
        zero_terminate: false,
    };

    let run_campaign = || {
        let mut init = A64Asm::new();
        for (id, a1, a2) in [
            (HVC_PKVM_INIT, HOST_EL1_ENTRY, 0x1_0000),
            (HVC_PKVM_INIT_VM, 1, GUEST_S2_L0),
        ] {
            init.mov_u64(0, id);
            init.mov_u64(1, a1);
            init.mov_u64(2, a2);
            init.emit(A64_HVC_0);
        }
        init.emit(A64_HLT_0);

        let mut m = setup_pkvm_machine(Arc::clone(&isa), HOST_EL1_ENTRY, &init.finish());
        {
            let chip = m.chip_mut(ChipId(0)).expect("chip");
            chip.load_phys(HOST_FUZZ_ENTRY, &build_host_fuzz_harness())
                .expect("fuzz");
            assert_eq!(chip.run_instructions(500).unwrap(), SysExit::Halted);
            assert_eq!(rd64(chip, s2_l3_entry_addr(HOST_S2_L3, GUEST_PRIV_PA)), 0);
            chip.set_halted(false);
            let sp = chip.default_space();
            chip.emu_mut().set_pc(Address::new(sp, HOST_FUZZ_ENTRY));
        }

        let cfg = CoreFuzzConfig::new(ChipId(0), mem_target(HOST_FUZZ_BUF_PA), 500);
        let mut driver = CoreFuzzDriver::from_machine(&mut m, cfg).expect("CoreFuzzDriver");
        let (mut total_cmplog, mut total_dirty) = (0usize, 0usize);
        for (idx, input) in corpus.iter().enumerate() {
            let res = driver.run_one(&mut m, input).expect("run_one");
            assert_eq!(res.outcome, FuzzOutcome::Halted, "input #{idx}: {res:?}");
            total_cmplog += res.cmplog_count;
            total_dirty += res.dirty_pages_restored;
            let chip = m.chip(ChipId(0)).expect("chip");
            assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El1);
            assert_eq!(
                rd64(chip, GUEST_PRIV_PA),
                GUEST_SECRET_MAGIC,
                "input #{idx}"
            );
            assert_eq!(rd64(chip, s2_l3_entry_addr(HOST_S2_L3, GUEST_PRIV_PA)), 0);
        }

        let stats = *driver.stats();
        assert_eq!(stats.executions, corpus.len() as u64);
        assert_eq!((stats.crashes, stats.timeouts, stats.unmodeled), (0, 0, 0));
        assert!(stats.unique_edges >= 8 && total_cmplog > 0 && total_dirty > 0);
        (
            stats,
            *blake3::hash(driver.virgin_map()).as_bytes(),
            m.state_digest(),
        )
    };

    assert_eq!(
        run_campaign(),
        run_campaign(),
        "pKVM fuzzing must be deterministic"
    );

    // Also exercise raw `FuzzDriver` on an AArch64 hypercall-id validator stub.
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "a64-fuzz-emu"), isa).expect("chip");
    let sp = chip.default_space();
    chip.map_ram(0x10_0000, 0x4000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    let mut stub = A64Asm::new();
    let lbl_ok = stub.label();
    stub.mov_u64(8, 0x10_2000);
    stub.ldr(0, 8, 0);
    stub.cmp_imm(0, 5);
    stub.b_cond(COND_HI, lbl_ok);
    stub.add_imm(0, 0, 1);
    stub.bind(lbl_ok);
    stub.emit(A64_HLT_0);
    chip.load_phys(0x10_0000, &stub.finish()).expect("stub");
    chip.emu_mut().set_pc(Address::new(sp, 0x10_0000));
    let mut raw_drv =
        FuzzDriver::from_emulator(chip.emu_mut(), mem_target(0x10_2000), 64, 1024, 128);
    for input in &corpus[..16] {
        assert_eq!(
            raw_drv.run_one(chip.emu_mut(), input).unwrap().outcome,
            FuzzOutcome::Halted
        );
    }
    assert!(raw_drv.stats().crashes == 0 && raw_drv.stats().unique_edges > 0);
}
