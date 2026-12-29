// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tests for [`TwoStageTranslator`], [`RiscvHExtMmu`], and [`SvmNestedMmu`].

use gndli_core::AlignedVpn;
use gndli_system::mmu::PhysMem;
use gndli_system::mmu::x86_paging::{
    CR0_PG, CR4_PAE, CR4_PCIDE, CR4_PGE, EFER_LME, EFER_NXE, PTE_A, PTE_D, PTE_G, PTE_NX, PTE_P,
    PTE_PS, PTE_U, PTE_W,
};
use gndli_system::mmu::{
    AddressTranslator, EFER_SVME, HSTATUS_GVA, HSTATUS_SPV, HSTATUS_SPVP, HgAtpMode,
    INTERCEPT_CPUID, INTERCEPT_HLT, INTERCEPT_IOIO_PROT, INTERCEPT_MSR_PROT, INTERCEPT_VMMCALL,
    INTERCEPT_VMRUN, NPF_ERR_FETCH, NPF_ERR_FINAL_GPA, NPF_ERR_PRESENT, NPF_ERR_S1_WALK,
    NPF_ERR_USER, NPF_ERR_WRITE, RiscvGStage, RiscvHExtMmu, RiscvPriv, SparsePhysMem,
    Stage2FaultPhase, Stage2WalkMem, SvMode, SvmInterceptEvent, SvmNestedMmu, TranslateRequest,
    TranslationFaultKind, TranslationPerms, TwoStageTranslator, VMCB_NP_ENABLE, VMCB_SIZE,
    VMEXIT_CPUID, VMEXIT_EXCP_BASE, VMEXIT_HLT, VMEXIT_INVALID, VMEXIT_IOIO, VMEXIT_MSR,
    VMEXIT_NPF, VMEXIT_VMMCALL, Vmcb, X86Paging, combine_two_stage_perms,
};
use gndli_system::trust::{AccessKind, SecurityState};

const PAGE_4K: u64 = 0x1000;
const PAGE_2M: u64 = 0x0020_0000;
const PAGE_SHIFT: u32 = 12;
const PTE_BYTES: u64 = 8;

const RV_PTE_V: u64 = 1 << 0;
const RV_PTE_R: u64 = 1 << 1;
const RV_PTE_W: u64 = 1 << 2;
const RV_PTE_X: u64 = 1 << 3;
const RV_PTE_U: u64 = 1 << 4;
const RV_PTE_G: u64 = 1 << 5;
const RV_PTE_A: u64 = 1 << 6;
const RV_PTE_D: u64 = 1 << 7;
const RV_PTE_PPN_SHIFT: u32 = 10;

const PRIV_USER: u8 = 0;
const PRIV_SUPERVISOR: u8 = 1;
const PRIV_MACHINE: u8 = 3;

const fn rv_pte(pa: u64, flags: u64) -> u64 {
    ((pa >> PAGE_SHIFT) << RV_PTE_PPN_SHIFT) | flags
}

fn map_rv_gstage_sv39x4_4k(
    mem: &mut SparsePhysMem,
    root_16k: u64,
    l1_tbl: u64,
    l0_tbl: u64,
    gpa: u64,
    hpa: u64,
    flags: u64,
) {
    let i2 = (gpa >> 30) & 0x7ff;
    let i1 = (gpa >> 21) & 0x1ff;
    let i0 = (gpa >> 12) & 0x1ff;
    mem.set_u64_le(root_16k + i2 * PTE_BYTES, rv_pte(l1_tbl, RV_PTE_V));
    mem.set_u64_le(l1_tbl + i1 * PTE_BYTES, rv_pte(l0_tbl, RV_PTE_V));
    mem.set_u64_le(l0_tbl + i0 * PTE_BYTES, rv_pte(hpa, flags));
}

fn map_rv_gstage_sv39x4_2m(
    mem: &mut SparsePhysMem,
    root_16k: u64,
    l1_tbl: u64,
    gpa: u64,
    hpa: u64,
    flags: u64,
) {
    let i2 = (gpa >> 30) & 0x7ff;
    let i1 = (gpa >> 21) & 0x1ff;
    mem.set_u64_le(root_16k + i2 * PTE_BYTES, rv_pte(l1_tbl, RV_PTE_V));
    mem.set_u64_le(l1_tbl + i1 * PTE_BYTES, rv_pte(hpa, flags));
}

#[derive(Clone, Copy)]
struct X86Tables {
    pml4: u64,
    pdpt: u64,
    pd: u64,
    pt: u64,
}

fn map_x86_4k(mem: &mut SparsePhysMem, tbls: X86Tables, va: u64, pa: u64, leaf_flags: u64) {
    let non_leaf = PTE_P | PTE_W | PTE_U | PTE_A;
    let i4 = (va >> 39) & 0x1ff;
    let i3 = (va >> 30) & 0x1ff;
    let i2 = (va >> 21) & 0x1ff;
    let i1 = (va >> 12) & 0x1ff;
    mem.set_u64_le(tbls.pml4 + i4 * PTE_BYTES, tbls.pdpt | non_leaf);
    mem.set_u64_le(tbls.pdpt + i3 * PTE_BYTES, tbls.pd | non_leaf);
    mem.set_u64_le(tbls.pd + i2 * PTE_BYTES, tbls.pt | non_leaf);
    mem.set_u64_le(tbls.pt + i1 * PTE_BYTES, pa | leaf_flags);
}

#[test]
fn two_stage_combines_perms_page_size_and_distinguishes_walk_vs_leaf_faults() {
    let mut mem = SparsePhysMem::new();
    // Guest S1 maps GVA 0x0040_0000 (2 MiB superpage) -> GPA 0x0060_0000 (RWX, U=1).
    // Stage-2 maps S1 tables GPA 0x0001_0000..0x0001_4000 -> HPA 0x0021_0000..0x0021_4000 (RO, U=1)
    // and maps leaf GPA 0x0060_0000 (4 KiB) -> HPA 0x0080_5000 (R+X, no W, U=1).
    const S1_PML4_GPA: u64 = 0x0001_0000;
    const S1_PDPT_GPA: u64 = 0x0001_1000;
    const S1_PD_GPA: u64 = 0x0001_2000;
    const S1_PML4_HPA: u64 = 0x0021_0000;
    const S1_PDPT_HPA: u64 = 0x0021_1000;
    const S1_PD_HPA: u64 = 0x0021_2000;

    const S2_PML4_HPA: u64 = 0x0010_0000;
    const S2_PDPT_HPA: u64 = 0x0010_1000;
    const S2_PD_TBL_HPA: u64 = 0x0010_2000;
    const S2_PT_TBL_HPA: u64 = 0x0010_3000;
    const S2_PT_LEAF_HPA: u64 = 0x0010_5000;

    const GVA: u64 = 0x0040_0123;
    const LEAF_GPA_BASE: u64 = 0x0060_0000;
    const LEAF_HPA_BASE: u64 = 0x0080_5000;

    let ro_u = PTE_P | PTE_U | PTE_A;
    let non_leaf = PTE_P | PTE_W | PTE_U | PTE_A;

    // Populate S1 tables at their translated HPA locations (pre-marked A/D so reads only).
    mem.set_u64_le(
        S1_PML4_HPA + ((GVA >> 39) & 0x1ff) * PTE_BYTES,
        S1_PDPT_GPA | non_leaf,
    );
    mem.set_u64_le(
        S1_PDPT_HPA + ((GVA >> 30) & 0x1ff) * PTE_BYTES,
        S1_PD_GPA | non_leaf,
    );
    mem.set_u64_le(
        S1_PD_HPA + ((GVA >> 21) & 0x1ff) * PTE_BYTES,
        LEAF_GPA_BASE | PTE_P | PTE_W | PTE_U | PTE_PS | PTE_A | PTE_D,
    );

    // Map S1 table pages in Stage-2 as read-only (verifies Stage2WalkMem uses AccessKind::Read).
    let s2_tbls = X86Tables {
        pml4: S2_PML4_HPA,
        pdpt: S2_PDPT_HPA,
        pd: S2_PD_TBL_HPA,
        pt: S2_PT_TBL_HPA,
    };
    map_x86_4k(&mut mem, s2_tbls, S1_PML4_GPA, S1_PML4_HPA, ro_u);
    map_x86_4k(&mut mem, s2_tbls, S1_PDPT_GPA, S1_PDPT_HPA, ro_u);
    map_x86_4k(&mut mem, s2_tbls, S1_PD_GPA, S1_PD_HPA, ro_u);

    // Map final leaf 4 KiB page RO + exec (no W), sharing S2_PD_TBL_HPA (PD index 3 vs 0).
    let s2_leaf_tbls = X86Tables {
        pt: S2_PT_LEAF_HPA,
        ..s2_tbls
    };
    map_x86_4k(&mut mem, s2_leaf_tbls, LEAF_GPA_BASE, LEAF_HPA_BASE, ro_u);

    let mut s1 = X86Paging::new(S1_PML4_GPA);
    s1.update_ad_bits = false;
    let mut s2 = X86Paging::new(S2_PML4_HPA);
    s2.update_ad_bits = false;

    // Directly test Stage2WalkMem read count + PageWalkMemory contract.
    {
        let mut walk_mem =
            Stage2WalkMem::new(&mut s2, &mut mem, PRIV_USER, SecurityState::NonSecure);
        let pml4e = walk_mem
            .read_u64_le(S1_PML4_GPA)
            .expect("read translated S1 PML4E");
        assert_eq!(pml4e, S1_PDPT_GPA | non_leaf);
        assert_eq!(walk_mem.walk_reads(), 1);
        assert!(walk_mem.fault().is_none());
    }

    let mut two = TwoStageTranslator::new(s1, s2);
    let read_req = TranslateRequest {
        vaddr: GVA,
        kind: AccessKind::Read,
        priv_level: PRIV_USER,
        security: SecurityState::NonSecure,
    };
    let res = two
        .translate_detailed(read_req, &mut mem)
        .expect("two-stage read");
    assert_eq!(res.paddr, LEAF_HPA_BASE + 0x123);
    assert_eq!(res.page_size, PAGE_4K);
    assert_eq!(
        res.perms,
        combine_two_stage_perms(
            TranslationPerms::READ
                | TranslationPerms::WRITE
                | TranslationPerms::EXEC
                | TranslationPerms::USER,
            TranslationPerms::READ | TranslationPerms::EXEC | TranslationPerms::USER,
        )
    );
    assert!(!res.perms.contains(TranslationPerms::WRITE));

    // Write to RO Stage-2 leaf produces a Stage-2 Leaf fault with exact IPA.
    let write_req = TranslateRequest {
        vaddr: GVA,
        kind: AccessKind::Write,
        priv_level: PRIV_USER,
        security: SecurityState::NonSecure,
    };
    let leaf_err = two
        .translate_detailed(write_req, &mut mem)
        .expect_err("S2 leaf write fault");
    assert_eq!(leaf_err.fault.stage, 2);
    assert_eq!(leaf_err.fault.vaddr, LEAF_GPA_BASE + 0x123);
    assert_eq!(leaf_err.fault.kind, TranslationFaultKind::PermissionDenied);
    assert_eq!(leaf_err.ipa, Some(LEAF_GPA_BASE + 0x123));
    assert_eq!(leaf_err.s2_phase, Some(Stage2FaultPhase::Leaf));
    assert_eq!(leaf_err.gva, GVA);

    // Unmap S1 PDPT page in Stage-2 -> Stage-2 Stage1Walk fault with exact PDPT descriptor IPA.
    mem.set_u64_le(S2_PT_TBL_HPA + ((S1_PDPT_GPA >> 12) & 0x1ff) * PTE_BYTES, 0);
    two.invalidate_all();
    let walk_err = two
        .translate_detailed(read_req, &mut mem)
        .expect_err("S2 walk fault");
    assert_eq!(walk_err.fault.stage, 2);
    assert_eq!(walk_err.fault.vaddr, S1_PDPT_GPA);
    assert_eq!(walk_err.ipa, Some(S1_PDPT_GPA));
    assert_eq!(walk_err.s2_phase, Some(Stage2FaultPhase::Stage1Walk));
    assert!(walk_err.is_stage1_walk_fault());

    // Verify snapshot/restore roundtrip preserves config.
    let snap = two.snapshot().expect("snapshot");
    two.set_stage2_enabled(false);
    two.restore(&snap).expect("restore");
    assert!(two.stage2_enabled);
    assert_eq!(PAGE_2M.min(PAGE_4K), PAGE_4K);
}

#[test]
fn riscv_hext_sv39_sv39x4_walk_alignment_vmid_hstatus_and_faults() {
    let mut mem = SparsePhysMem::new();

    const G_ROOT_VM1: u64 = 0x0010_0000; // 16 KiB-aligned
    const G_ROOT_VM2: u64 = 0x0011_0000; // 16 KiB-aligned
    const G_L1_TBL: u64 = 0x0012_0000;
    const G_L0_TBL: u64 = 0x0012_1000;
    const G_L1_DATA_VM1: u64 = 0x0012_2000;
    const G_L1_DATA_VM2: u64 = 0x0012_3000;

    const VS_ROOT_GPA: u64 = 0x0001_0000;
    const VS_L1_GPA: u64 = 0x0001_1000;
    const VS_L0_GPA: u64 = 0x0001_2000;
    const VS_ROOT_HPA: u64 = 0x0020_0000;
    const VS_L1_HPA: u64 = 0x0020_1000;
    const VS_L0_HPA: u64 = 0x0020_2000;

    // Use a 41-bit GPA (bit 40 set = 0x0100_0000_0000) to exercise the 16 KiB root table's
    // upper 11-bit index (`0x400`, beyond a 4 KiB 512-entry root!).
    const DATA_GPA: u64 = 0x0100_0020_0000;
    const DATA_HPA_VM1: u64 = 0x0040_0000;
    const DATA_HPA_VM2: u64 = 0x0060_0000;
    const GVA: u64 = 0x0000_0000_8000_1456;

    let g_ro = RV_PTE_V | RV_PTE_R | RV_PTE_U | RV_PTE_A;
    let g_rw = RV_PTE_V | RV_PTE_R | RV_PTE_W | RV_PTE_U | RV_PTE_A | RV_PTE_D;
    let vs_rwx = RV_PTE_V | RV_PTE_R | RV_PTE_W | RV_PTE_X | RV_PTE_A | RV_PTE_D;

    // VS-stage Sv39 tables reside at HPA locations and link via guest-physical (GPA) pointers.
    mem.set_u64_le(
        VS_ROOT_HPA + ((GVA >> 30) & 0x1ff) * PTE_BYTES,
        rv_pte(VS_L1_GPA, RV_PTE_V),
    );
    mem.set_u64_le(
        VS_L1_HPA + ((GVA >> 21) & 0x1ff) * PTE_BYTES,
        rv_pte(VS_L0_GPA, RV_PTE_V),
    );
    mem.set_u64_le(
        VS_L0_HPA + ((GVA >> 12) & 0x1ff) * PTE_BYTES,
        rv_pte(DATA_GPA, vs_rwx),
    );

    // G-stage Sv39x4 for VMID=1 and VMID=2.
    for root in [G_ROOT_VM1, G_ROOT_VM2] {
        map_rv_gstage_sv39x4_4k(
            &mut mem,
            root,
            G_L1_TBL,
            G_L0_TBL,
            VS_ROOT_GPA,
            VS_ROOT_HPA,
            g_ro,
        );
        map_rv_gstage_sv39x4_4k(
            &mut mem, root, G_L1_TBL, G_L0_TBL, VS_L1_GPA, VS_L1_HPA, g_ro,
        );
        map_rv_gstage_sv39x4_4k(
            &mut mem, root, G_L1_TBL, G_L0_TBL, VS_L0_GPA, VS_L0_HPA, g_ro,
        );
    }
    map_rv_gstage_sv39x4_2m(
        &mut mem,
        G_ROOT_VM1,
        G_L1_DATA_VM1,
        DATA_GPA,
        DATA_HPA_VM1,
        g_rw,
    );
    map_rv_gstage_sv39x4_2m(
        &mut mem,
        G_ROOT_VM2,
        G_L1_DATA_VM2,
        DATA_GPA,
        DATA_HPA_VM2,
        g_rw,
    );

    let vsatp = RiscvHExtMmu::encode_vsatp(SvMode::Sv39, 3, VS_ROOT_GPA >> PAGE_SHIFT);
    let hgatp_vm1 = RiscvHExtMmu::encode_hgatp(HgAtpMode::Sv39x4, 1, G_ROOT_VM1 >> PAGE_SHIFT);
    let hgatp_vm2 = RiscvHExtMmu::encode_hgatp(HgAtpMode::Sv39x4, 2, G_ROOT_VM2 >> PAGE_SHIFT);
    let mut mmu = RiscvHExtMmu::new(vsatp, hgatp_vm1);

    let req = TranslateRequest {
        vaddr: GVA,
        kind: AccessKind::Write,
        priv_level: PRIV_SUPERVISOR,
        security: SecurityState::NonSecure,
    };
    let res1 = mmu
        .translate_detailed(req, &mut mem)
        .expect("VM1 translate");
    assert_eq!(res1.paddr, DATA_HPA_VM1 + 0x456);
    assert_eq!(res1.page_size, PAGE_4K);
    assert_eq!(mmu.vmid(), 1);
    assert!(!res1.perms.contains(TranslationPerms::EXEC));

    // Switch VMID -> 2 without flushing; G-stage TLB is VMID-tagged so it resolves DATA_HPA_VM2.
    mmu.set_hgatp(hgatp_vm2);
    let res2 = mmu
        .translate_detailed(req, &mut mem)
        .expect("VM2 translate");
    assert_eq!(res2.paddr, DATA_HPA_VM2 + 0x456);

    // G-stage exec denied (g_rw has X=0) -> stage=2 leaf fault + htval = IPA >> 2.
    let exec_req = TranslateRequest {
        vaddr: GVA,
        kind: AccessKind::Exec,
        priv_level: PRIV_SUPERVISOR,
        security: SecurityState::NonSecure,
    };
    let err = mmu
        .translate_detailed(exec_req, &mut mem)
        .expect_err("G-stage exec fault");
    assert_eq!(err.fault.stage, 2);
    assert_eq!(err.fault.kind, TranslationFaultKind::PermissionDenied);
    assert_eq!(err.ipa, Some(DATA_GPA + 0x456));
    assert_eq!(err.s2_phase, Some(Stage2FaultPhase::Leaf));
    assert_eq!(mmu.last_htval(), (DATA_GPA + 0x456) >> 2);

    // Misaligned 4 KiB-only hgatp root (not 16 KiB-aligned) must fault.
    let bad_hgatp =
        RiscvHExtMmu::encode_hgatp(HgAtpMode::Sv39x4, 1, (G_ROOT_VM1 + PAGE_4K) >> PAGE_SHIFT);
    mmu.set_hgatp(bad_hgatp);
    let align_err = mmu
        .translate_detailed(req, &mut mem)
        .expect_err("misaligned hgatp");
    assert_eq!(align_err.fault.stage, 2);
    assert_eq!(align_err.fault.kind, TranslationFaultKind::ReservedBit);

    // G-stage PTE with U=0 is rejected, and GPA >= 2^41 fails AddressSize.
    let mut gstage = RiscvGStage::new(hgatp_vm1);
    let bad_gpa_req = TranslateRequest {
        vaddr: 1u64 << 41,
        kind: AccessKind::Read,
        priv_level: PRIV_USER,
        security: SecurityState::NonSecure,
    };
    assert_eq!(
        gstage
            .translate(bad_gpa_req, &mut mem)
            .expect_err("42-bit GPA")
            .kind,
        TranslationFaultKind::AddressSize
    );
    map_rv_gstage_sv39x4_2m(
        &mut mem,
        G_ROOT_VM1,
        G_L1_DATA_VM1,
        DATA_GPA,
        DATA_HPA_VM1,
        RV_PTE_V | RV_PTE_R | RV_PTE_A,
    );
    assert_eq!(
        gstage
            .translate(
                TranslateRequest {
                    vaddr: DATA_GPA,
                    kind: AccessKind::Read,
                    priv_level: PRIV_USER,
                    security: SecurityState::NonSecure
                },
                &mut mem
            )
            .expect_err("G-stage U=0")
            .kind,
        TranslationFaultKind::PermissionDenied
    );
    // G-stage PTE with G=1 is reserved.
    map_rv_gstage_sv39x4_2m(
        &mut mem,
        G_ROOT_VM1,
        G_L1_DATA_VM1,
        DATA_GPA,
        DATA_HPA_VM1,
        g_ro | RV_PTE_G,
    );
    assert_eq!(
        gstage
            .translate(
                TranslateRequest {
                    vaddr: DATA_GPA,
                    kind: AccessKind::Read,
                    priv_level: PRIV_USER,
                    security: SecurityState::NonSecure
                },
                &mut mem
            )
            .expect_err("G-stage G=1")
            .kind,
        TranslationFaultKind::ReservedBit
    );

    // Test hstatus SPV/SPVP/GVA transitions and V=0 / M-mode bypass.
    mmu.set_hgatp(hgatp_vm2);
    mmu.trap_to_hs(RiscvPriv::User, true);
    assert!(!mmu.virtualized);
    assert_eq!(
        mmu.hstatus & (HSTATUS_SPV | HSTATUS_SPVP | HSTATUS_GVA),
        HSTATUS_SPV | HSTATUS_GVA
    );
    let bypass = mmu.translate_detailed(req, &mut mem).expect("V=0 bypass");
    assert_eq!(bypass.paddr, GVA);
    assert_eq!(mmu.sret_from_hs(), Some(RiscvPriv::User));
    assert!(mmu.virtualized);
    assert!(!mmu.hstatus_spv());

    let m_req = TranslateRequest {
        vaddr: GVA,
        kind: AccessKind::Read,
        priv_level: PRIV_MACHINE,
        security: SecurityState::NonSecure,
    };
    assert_eq!(
        mmu.translate(m_req, &mut mem).expect("M-mode bypass").paddr,
        GVA
    );

    // HFENCE.GVMA clears VMID=2 entry only.
    mmu.hfence_gvma(None, Some(2));
    assert_eq!(mmu.inner.stage2.tlb_len(), 4);
    mmu.invalidate_va(AlignedVpn::from_va(GVA));
}

#[test]
fn riscv_hext_sv48_and_sv48x4_walk() {
    let mut mem = SparsePhysMem::new();
    const G_ROOT: u64 = 0x0030_0000;
    const G_L2: u64 = 0x0031_0000;
    const G_L1: u64 = 0x0031_1000;
    const G_L0: u64 = 0x0031_2000;
    const VS_ROOT: u64 = 0x0032_0000;
    const VS_L2: u64 = 0x0032_1000;
    const VS_L1: u64 = 0x0032_2000;
    const VS_L0: u64 = 0x0032_3000;
    const GVA: u64 = 0x0000_1234_5678_9abc;
    const GPA: u64 = 0x0000_0000_0040_0000;
    const HPA: u64 = 0x0000_0000_0090_0000;

    // Sv48 VS-stage walk.
    mem.set_u64_le(
        VS_ROOT + ((GVA >> 39) & 0x1ff) * PTE_BYTES,
        rv_pte(VS_L2, RV_PTE_V),
    );
    mem.set_u64_le(
        VS_L2 + ((GVA >> 30) & 0x1ff) * PTE_BYTES,
        rv_pte(VS_L1, RV_PTE_V),
    );
    mem.set_u64_le(
        VS_L1 + ((GVA >> 21) & 0x1ff) * PTE_BYTES,
        rv_pte(VS_L0, RV_PTE_V),
    );
    mem.set_u64_le(
        VS_L0 + ((GVA >> 12) & 0x1ff) * PTE_BYTES,
        rv_pte(GPA, RV_PTE_V | RV_PTE_R | RV_PTE_A),
    );

    // Identity-map VS tables and map GPA -> HPA via Sv48x4 (all in low 4 GiB, root idx 0).
    mem.set_u64_le(G_ROOT, rv_pte(G_L2, RV_PTE_V));
    mem.set_u64_le(G_L2, rv_pte(G_L1, RV_PTE_V));
    for tbl_pa in [VS_ROOT, VS_L2, VS_L1, VS_L0] {
        let l1_idx = (tbl_pa >> 21) & 0x1ff;
        mem.set_u64_le(G_L1 + l1_idx * PTE_BYTES, rv_pte(G_L0, RV_PTE_V));
        let l0_idx = (tbl_pa >> 12) & 0x1ff;
        mem.set_u64_le(
            G_L0 + l0_idx * PTE_BYTES,
            rv_pte(tbl_pa, RV_PTE_V | RV_PTE_R | RV_PTE_U | RV_PTE_A),
        );
    }
    const G_L0_DATA: u64 = 0x0031_3000;
    mem.set_u64_le(
        G_L1 + ((GPA >> 21) & 0x1ff) * PTE_BYTES,
        rv_pte(G_L0_DATA, RV_PTE_V),
    );
    mem.set_u64_le(
        G_L0_DATA + ((GPA >> 12) & 0x1ff) * PTE_BYTES,
        rv_pte(HPA, RV_PTE_V | RV_PTE_R | RV_PTE_U | RV_PTE_A),
    );

    let vsatp = RiscvHExtMmu::encode_vsatp(SvMode::Sv48, 0, VS_ROOT >> PAGE_SHIFT);
    let hgatp = RiscvHExtMmu::encode_hgatp(HgAtpMode::Sv48x4, 7, G_ROOT >> PAGE_SHIFT);
    let mut mmu = RiscvHExtMmu::new(vsatp, hgatp);
    let res = mmu
        .translate(
            TranslateRequest {
                vaddr: GVA,
                kind: AccessKind::Read,
                priv_level: PRIV_SUPERVISOR,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect("Sv48+Sv48x4 walk");
    assert_eq!(res.paddr, HPA + 0xabc);
}

#[test]
fn x86_svm_vmcb_roundtrip_vmrun_intercepts_and_npt_vmexit() {
    let mut mem = SparsePhysMem::new();

    const VMCB_PA: u64 = 0x0001_0000;
    const IOPM_PA: u64 = 0x0002_0000;
    const MSRPM_PA: u64 = 0x0003_0000;
    const G_PML4: u64 = 0x0004_0000;
    const G_PDPT: u64 = 0x0004_1000;
    const G_PD: u64 = 0x0004_2000;
    const G_PT: u64 = 0x0004_3000;
    const N_PML4: u64 = 0x0005_0000;
    const N_PDPT: u64 = 0x0005_1000;
    const N_PD: u64 = 0x0005_2000;
    const N_PT: u64 = 0x0005_3000;

    const GVA: u64 = 0x0000_0000_0000_8220;
    const GPA: u64 = 0x0000_0000_0006_0000;
    const HPA: u64 = 0x0000_0000_0009_0000;
    const COM1_PORT: u16 = 0x03f8;
    const EFER_MSR: u32 = 0xc000_0080;
    const UNMAPPED_MSR: u32 = 0xdead_beef;

    let leaf_rwx = PTE_P | PTE_W | PTE_U | PTE_A | PTE_D;
    let leaf_ro_nx = PTE_P | PTE_U | PTE_A | PTE_NX;

    let g_tbls = X86Tables {
        pml4: G_PML4,
        pdpt: G_PDPT,
        pd: G_PD,
        pt: G_PT,
    };
    let n_tbls = X86Tables {
        pml4: N_PML4,
        pdpt: N_PDPT,
        pd: N_PD,
        pt: N_PT,
    };
    map_x86_4k(&mut mem, g_tbls, GVA, GPA, leaf_rwx);
    for tbl in [G_PML4, G_PDPT, G_PD, G_PT] {
        map_x86_4k(&mut mem, n_tbls, tbl, tbl, leaf_rwx);
    }
    map_x86_4k(&mut mem, n_tbls, GPA, HPA, leaf_ro_nx);

    // Intercept COM1 port 0x3f8 in IOPM and WRMSR (not RDMSR) to IA32_EFER in MSRPM.
    let iopm_off = u64::from(COM1_PORT) / 8;
    let iopm_bit = 1u8 << (COM1_PORT % 8);
    mem.write_slice(IOPM_PA + iopm_off, &[iopm_bit]);
    let efer_wr = Vmcb::msrpm_bit_location(EFER_MSR, true).expect("EFER MSR location");
    mem.write_slice(MSRPM_PA + efer_wr.byte_offset, &[efer_wr.bit_mask]);
    assert!(Vmcb::msrpm_bit_location(UNMAPPED_MSR, false).is_none());

    let mut vmcb = Vmcb::new();
    vmcb.control.intercept_vec3 =
        INTERCEPT_CPUID | INTERCEPT_HLT | INTERCEPT_IOIO_PROT | INTERCEPT_MSR_PROT;
    vmcb.control.intercept_vec4 = INTERCEPT_VMRUN | INTERCEPT_VMMCALL;
    vmcb.control.intercept_exceptions = 1u32 << 14;
    vmcb.control.iopm_base_pa = IOPM_PA;
    vmcb.control.msrpm_base_pa = MSRPM_PA;
    vmcb.control.np_enable = VMCB_NP_ENABLE;
    vmcb.control.n_cr3 = N_PML4;
    vmcb.control.guest_asid = 4;
    vmcb.save.cr0 = CR0_PG;
    vmcb.save.cr3 = G_PML4;
    vmcb.save.cr4 = CR4_PAE;
    vmcb.save.efer = EFER_SVME | EFER_LME | EFER_NXE;
    vmcb.save.rip = 0x1000;

    let raw = vmcb.to_bytes();
    assert_eq!(raw.len(), VMCB_SIZE);
    vmcb.write_to(&mut mem, VMCB_PA).expect("write VMCB");
    let decoded = Vmcb::read_from(&mut mem, VMCB_PA).expect("read VMCB");
    assert_eq!(decoded, vmcb);
    assert!(Vmcb::read_from(&mut mem, VMCB_PA + 1).is_err());

    // Invalid guest_asid == 0 triggers VMEXIT_INVALID on VMRUN.
    let mut bad_vmcb = vmcb;
    bad_vmcb.control.guest_asid = 0;
    let mut bad_svm = SvmNestedMmu::new(bad_vmcb);
    assert_eq!(bad_svm.vmrun().expect_err("asid 0").code, VMEXIT_INVALID);
    assert!(!bad_svm.in_guest);

    let mut svm = SvmNestedMmu::new(vmcb);
    svm.vmrun().expect("valid VMRUN");
    assert!(svm.in_guest);

    // Intercept checks: CPUID, HLT, IOIO, MSR, VMMCALL.
    let cpuid = svm
        .check_intercept(SvmInterceptEvent::Cpuid, &mut mem)
        .expect("cpuid")
        .expect("exit");
    assert_eq!(cpuid.code, VMEXIT_CPUID);
    assert!(!svm.in_guest);

    svm.vmrun().expect("re-enter");
    assert_eq!(
        svm.check_intercept(SvmInterceptEvent::Hlt, &mut mem)
            .expect("hlt")
            .expect("exit")
            .code,
        VMEXIT_HLT
    );
    svm.vmrun().expect("re-enter");
    assert!(
        svm.check_intercept(
            SvmInterceptEvent::Ioio {
                port: 0x0080,
                is_read: true,
                size_bytes: 1
            },
            &mut mem
        )
        .expect("ioio miss")
        .is_none()
    );
    let io_exit = svm
        .check_intercept(
            SvmInterceptEvent::Ioio {
                port: COM1_PORT,
                is_read: true,
                size_bytes: 1,
            },
            &mut mem,
        )
        .expect("ioio hit")
        .expect("exit");
    assert_eq!(io_exit.code, VMEXIT_IOIO);
    assert_eq!(io_exit.info1 >> 16, u64::from(COM1_PORT));
    assert_eq!(io_exit.info1 & 1, 1);

    svm.vmrun().expect("re-enter");
    assert!(
        svm.check_intercept(
            SvmInterceptEvent::Msr {
                msr: EFER_MSR,
                is_write: false
            },
            &mut mem
        )
        .expect("rdmsr")
        .is_none()
    );
    let msr_exit = svm
        .check_intercept(
            SvmInterceptEvent::Msr {
                msr: EFER_MSR,
                is_write: true,
            },
            &mut mem,
        )
        .expect("wrmsr")
        .expect("exit");
    assert_eq!(msr_exit.code, VMEXIT_MSR);
    assert_eq!(msr_exit.info1, 1);
    svm.vmrun().expect("re-enter");
    assert_eq!(
        svm.check_intercept(
            SvmInterceptEvent::Msr {
                msr: UNMAPPED_MSR,
                is_write: false
            },
            &mut mem
        )
        .expect("unmapped msr")
        .expect("exit")
        .code,
        VMEXIT_MSR
    );
    svm.vmrun().expect("re-enter");
    assert_eq!(
        svm.check_intercept(SvmInterceptEvent::Vmmcall, &mut mem)
            .expect("vmmcall")
            .expect("exit")
            .code,
        VMEXIT_VMMCALL
    );

    // NPT read succeeds, write & exec trigger VMEXIT_NPF with exact error bits and GPA.
    svm.vmrun().expect("re-enter");
    let read_res = svm
        .translate(
            TranslateRequest {
                vaddr: GVA,
                kind: AccessKind::Read,
                priv_level: PRIV_SUPERVISOR,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect("NPT read");
    assert_eq!(read_res.paddr, HPA + 0x220);

    let wr_err = svm
        .translate_detailed(
            TranslateRequest {
                vaddr: GVA,
                kind: AccessKind::Write,
                priv_level: PRIV_SUPERVISOR,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect_err("NPT write fault");
    assert_eq!(wr_err.fault.stage, 2);
    let npf_wr = svm.last_vmexit().expect("NPF vmexit");
    assert_eq!(npf_wr.code, VMEXIT_NPF);
    assert_eq!(npf_wr.info2, GPA + 0x220);
    assert_eq!(
        npf_wr.info1,
        NPF_ERR_USER | NPF_ERR_PRESENT | NPF_ERR_FINAL_GPA | NPF_ERR_WRITE
    );

    svm.vmrun().expect("re-enter");
    let _ex_err = svm
        .translate_detailed(
            TranslateRequest {
                vaddr: GVA,
                kind: AccessKind::Exec,
                priv_level: PRIV_SUPERVISOR,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect_err("NPT exec fault");
    let npf_ex = svm.last_vmexit().expect("NPF exec vmexit");
    assert_eq!(npf_ex.code, VMEXIT_NPF);
    assert_eq!(
        npf_ex.info1,
        NPF_ERR_USER | NPF_ERR_PRESENT | NPF_ERR_FINAL_GPA | NPF_ERR_FETCH
    );

    // Unmapped guest page -> intercepted #PF (vector 14 -> VMEXIT_EXCP_BASE + 14).
    svm.vmrun().expect("re-enter");
    let _pf_err = svm
        .translate_detailed(
            TranslateRequest {
                vaddr: 0x0000_0000_0000_f000,
                kind: AccessKind::Read,
                priv_level: PRIV_SUPERVISOR,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect_err("guest #PF");
    let pf_exit = svm.last_vmexit().expect("#PF exit");
    assert_eq!(pf_exit.code, VMEXIT_EXCP_BASE + 14);
    assert_eq!(pf_exit.info2, 0x0000_0000_0000_f000);

    // Unmapped guest PT page in NPT -> NPF with NPF_ERR_S1_WALK.
    mem.set_u64_le(N_PT + ((G_PT >> 12) & 0x1ff) * PTE_BYTES, 0);
    svm.invalidate_all();
    svm.vmrun().expect("re-enter");
    let _walk_err = svm
        .translate_detailed(
            TranslateRequest {
                vaddr: GVA,
                kind: AccessKind::Read,
                priv_level: PRIV_SUPERVISOR,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .expect_err("NPT S1 walk fault");
    let npf_walk = svm.last_vmexit().expect("NPF walk exit");
    assert_eq!(npf_walk.code, VMEXIT_NPF);
    assert_eq!(npf_walk.info2, G_PT + ((GVA >> 12) & 0x1ff) * PTE_BYTES);
    assert_eq!(npf_walk.info1 & NPF_ERR_S1_WALK, NPF_ERR_S1_WALK);
    assert_eq!(npf_walk.info1 & NPF_ERR_PRESENT, 0);
}

#[test]
fn riscv_hext_vmid_switch_and_hfence_gvma_isolate_vs_stage_tlb() {
    let mut mem = SparsePhysMem::new();

    const G_ROOT_A: u64 = 0x0010_0000;
    const G_ROOT_B: u64 = 0x0011_0000;
    const G_L1_A: u64 = 0x0012_0000;
    const G_L0_A: u64 = 0x0012_1000;
    const G_L1_B: u64 = 0x0012_2000;
    const G_L0_B: u64 = 0x0012_3000;

    const VS_ROOT_A_GPA: u64 = 0x0001_0000;
    const VS_L1_A_GPA: u64 = 0x0001_1000;
    const VS_L0_A_GPA: u64 = 0x0001_2000;
    const VS_ROOT_A_HPA: u64 = 0x0020_0000;
    const VS_L1_A_HPA: u64 = 0x0020_1000;
    const VS_L0_A_HPA: u64 = 0x0020_2000;

    const VS_ROOT_B_GPA: u64 = 0x0002_0000;
    const VS_L1_B_GPA: u64 = 0x0002_1000;
    const VS_L0_B_GPA: u64 = 0x0002_2000;
    const VS_ROOT_B_HPA: u64 = 0x0021_0000;
    const VS_L1_B_HPA: u64 = 0x0021_1000;
    const VS_L0_B_HPA: u64 = 0x0021_2000;
    const VS_L0_B_NEW_HPA: u64 = 0x0021_3000;

    const GVA: u64 = 0x0000_0000_0000_1000;
    const GPA_A: u64 = 0x0000_0000_0000_2000;
    const GPA_B: u64 = 0x0000_0000_0000_9000;
    const HPA_A: u64 = 0x0000_0000_0030_2000;
    const HPA_B: u64 = 0x0000_0000_0030_9000;
    const HPA_B_NEW: u64 = 0x0000_0000_0030_a000;

    let g_ro = RV_PTE_V | RV_PTE_R | RV_PTE_U | RV_PTE_A;
    let vs_r = RV_PTE_V | RV_PTE_R | RV_PTE_A;

    // Guest A maps GVA -> GPA_A (with ASID=0, and also tests G=1 global below).
    mem.set_u64_le(VS_ROOT_A_HPA, rv_pte(VS_L1_A_GPA, RV_PTE_V));
    mem.set_u64_le(VS_L1_A_HPA, rv_pte(VS_L0_A_GPA, RV_PTE_V));
    mem.set_u64_le(VS_L0_A_HPA + PTE_BYTES, rv_pte(GPA_A, vs_r));
    for (gpa, hpa) in [
        (VS_ROOT_A_GPA, VS_ROOT_A_HPA),
        (VS_L1_A_GPA, VS_L1_A_HPA),
        (VS_L0_A_GPA, VS_L0_A_HPA),
        (GPA_A, HPA_A),
    ] {
        map_rv_gstage_sv39x4_4k(&mut mem, G_ROOT_A, G_L1_A, G_L0_A, gpa, hpa, g_ro);
    }

    // Guest B maps BOTH GPA_A -> HPA_A (so a stale VS-stage entry would silently hit HPA_A!)
    // and GPA_B -> HPA_B; its VS-stage maps GVA -> GPA_B.
    mem.set_u64_le(VS_ROOT_B_HPA, rv_pte(VS_L1_B_GPA, RV_PTE_V));
    mem.set_u64_le(VS_L1_B_HPA, rv_pte(VS_L0_B_GPA, RV_PTE_V));
    mem.set_u64_le(VS_L0_B_HPA + PTE_BYTES, rv_pte(GPA_B, vs_r));
    for (gpa, hpa) in [
        (VS_ROOT_B_GPA, VS_ROOT_B_HPA),
        (VS_L1_B_GPA, VS_L1_B_HPA),
        (VS_L0_B_GPA, VS_L0_B_HPA),
        (GPA_A, HPA_A),
        (GPA_B, HPA_B),
    ] {
        map_rv_gstage_sv39x4_4k(&mut mem, G_ROOT_B, G_L1_B, G_L0_B, gpa, hpa, g_ro);
    }

    let vs_a = RiscvHExtMmu::encode_vsatp(SvMode::Sv39, 0, VS_ROOT_A_GPA >> PAGE_SHIFT);
    let vs_b = RiscvHExtMmu::encode_vsatp(SvMode::Sv39, 0, VS_ROOT_B_GPA >> PAGE_SHIFT);
    let hg_a = RiscvHExtMmu::encode_hgatp(HgAtpMode::Sv39x4, 1, G_ROOT_A >> PAGE_SHIFT);
    let hg_b = RiscvHExtMmu::encode_hgatp(HgAtpMode::Sv39x4, 2, G_ROOT_B >> PAGE_SHIFT);
    let mut mmu = RiscvHExtMmu::new(vs_a, hg_a);
    let req = TranslateRequest {
        vaddr: GVA,
        kind: AccessKind::Read,
        priv_level: PRIV_SUPERVISOR,
        security: SecurityState::NonSecure,
    };

    assert_eq!(mmu.translate(req, &mut mem).expect("guest A").paddr, HPA_A);

    // 1. Switching VMID (same ASID=0) via set_hgatp must not return Guest A's cached GPA_A.
    mmu.set_hgatp(hg_b);
    mmu.set_vsatp(vs_b);
    assert_eq!(mmu.translate(req, &mut mem).expect("guest B").paddr, HPA_B);

    // 2. Switching via direct field write with G=1 global entry & distinct ASIDs still isolates.
    mem.set_u64_le(VS_L0_A_HPA + PTE_BYTES, rv_pte(GPA_A, vs_r | RV_PTE_G));
    mmu.inner.stage2.hgatp = hg_a;
    mmu.set_vsatp(RiscvHExtMmu::encode_vsatp(
        SvMode::Sv39,
        1,
        VS_ROOT_A_GPA >> PAGE_SHIFT,
    ));
    assert_eq!(
        mmu.translate(req, &mut mem).expect("guest A global").paddr,
        HPA_A
    );
    mmu.inner.stage2.hgatp = hg_b;
    mmu.set_vsatp(RiscvHExtMmu::encode_vsatp(
        SvMode::Sv39,
        2,
        VS_ROOT_B_GPA >> PAGE_SHIFT,
    ));
    mem.set_u64_le(VS_L0_B_HPA + PTE_BYTES, 0);
    let unmapped_err = mmu
        .translate_detailed(req, &mut mem)
        .expect_err("guest B must not inherit guest A G=1 entry");
    assert_eq!(unmapped_err.fault.stage, 1);

    // 3. HFENCE.GVMA flushes VS-stage TLB so remapping VS_L0_B_GPA in G-stage takes effect.
    mem.set_u64_le(VS_L0_B_HPA + PTE_BYTES, rv_pte(GPA_B, vs_r));
    assert_eq!(mmu.translate(req, &mut mem).expect("guest B").paddr, HPA_B);
    mem.set_u64_le(VS_L0_B_NEW_HPA + PTE_BYTES, rv_pte(GPA_A, vs_r));
    map_rv_gstage_sv39x4_4k(&mut mem, G_ROOT_B, G_L1_B, G_L0_B, GPA_A, HPA_B_NEW, g_ro);
    map_rv_gstage_sv39x4_4k(
        &mut mem,
        G_ROOT_B,
        G_L1_B,
        G_L0_B,
        VS_L0_B_GPA,
        VS_L0_B_NEW_HPA,
        g_ro,
    );
    mmu.hfence_gvma(None, Some(2));
    assert_eq!(
        mmu.translate(req, &mut mem)
            .expect("guest B after hfence_gvma")
            .paddr,
        HPA_B_NEW
    );
}

#[test]
fn x86_svm_tlb_ctrl_nonglobal_np_toggle_and_s1_ad_write_npf() {
    let mut mem = SparsePhysMem::new();

    const G_PML4: u64 = 0x0001_0000;
    const G_PDPT: u64 = 0x0001_1000;
    const G_PD: u64 = 0x0001_2000;
    const G_PT: u64 = 0x0001_3000;
    const N_PML4: u64 = 0x0002_0000;
    const N_PDPT: u64 = 0x0002_1000;
    const N_PD: u64 = 0x0002_2000;
    const N_PT: u64 = 0x0002_3000;

    const GVA_GLOBAL: u64 = 0x0000_0000_0000_4000;
    const GVA_LOCAL: u64 = 0x0000_0000_0000_5000;
    const GPA_GLOBAL: u64 = 0x0000_0000_0003_0000;
    const GPA_LOCAL: u64 = 0x0000_0000_0003_1000;
    const HPA_GLOBAL: u64 = 0x0000_0000_0004_0000;
    const HPA_LOCAL: u64 = 0x0000_0000_0004_1000;
    const TLB_CTRL_FLUSH_ASID_NONGLOBAL: u8 = 0x07;
    const CR3_NO_FLUSH: u64 = 1 << 63;

    let g_tbls = X86Tables {
        pml4: G_PML4,
        pdpt: G_PDPT,
        pd: G_PD,
        pt: G_PT,
    };
    let n_tbls = X86Tables {
        pml4: N_PML4,
        pdpt: N_PDPT,
        pd: N_PD,
        pt: N_PT,
    };
    let g_flags = PTE_P | PTE_W | PTE_U | PTE_A | PTE_D;
    map_x86_4k(&mut mem, g_tbls, GVA_GLOBAL, GPA_GLOBAL, g_flags | PTE_G);
    map_x86_4k(&mut mem, g_tbls, GVA_LOCAL, GPA_LOCAL, g_flags);
    for tbl in [G_PML4, G_PDPT, G_PD, G_PT] {
        map_x86_4k(&mut mem, n_tbls, tbl, tbl, g_flags);
    }
    map_x86_4k(&mut mem, n_tbls, GPA_GLOBAL, HPA_GLOBAL, g_flags);
    map_x86_4k(&mut mem, n_tbls, GPA_LOCAL, HPA_LOCAL, g_flags);

    let mut vmcb = Vmcb::new();
    vmcb.control.np_enable = VMCB_NP_ENABLE;
    vmcb.control.n_cr3 = N_PML4;
    vmcb.save.cr4 = CR4_PAE | CR4_PGE | CR4_PCIDE;
    vmcb.save.cr3 = G_PML4 | 1;

    let mut svm = SvmNestedMmu::new(vmcb);
    svm.vmrun().expect("vmrun");

    let req_g = TranslateRequest {
        vaddr: GVA_GLOBAL,
        kind: AccessKind::Read,
        priv_level: PRIV_SUPERVISOR,
        security: SecurityState::NonSecure,
    };
    let req_l = TranslateRequest {
        vaddr: GVA_LOCAL,
        kind: AccessKind::Read,
        priv_level: PRIV_SUPERVISOR,
        security: SecurityState::NonSecure,
    };
    assert_eq!(
        svm.translate(req_g, &mut mem).expect("global").paddr,
        HPA_GLOBAL
    );
    assert_eq!(
        svm.translate(req_l, &mut mem).expect("local").paddr,
        HPA_LOCAL
    );

    // Clear both guest PTEs and re-enter with TLB_CTRL_FLUSH_ASID_NONGLOBAL (0x07) plus a
    // different PCID and CR3.no-flush bit: global stays cached, non-global is flushed.
    mem.set_u64_le(G_PT + ((GVA_GLOBAL >> 12) & 0x1ff) * PTE_BYTES, 0);
    mem.set_u64_le(G_PT + ((GVA_LOCAL >> 12) & 0x1ff) * PTE_BYTES, 0);
    svm.vmcb.control.tlb_control = TLB_CTRL_FLUSH_ASID_NONGLOBAL;
    svm.vmcb.save.cr3 = G_PML4 | 2 | CR3_NO_FLUSH;
    svm.vmrun().expect("vmrun flush nonglobal");
    // Return to PCID 1 with no-flush: its non-global entry was still evicted by 0x07 above.
    svm.vmcb.control.tlb_control = 0;
    svm.vmcb.save.cr3 = G_PML4 | 1 | CR3_NO_FLUSH;
    svm.vmrun().expect("vmrun back to pcid 1");
    assert_eq!(
        svm.translate(req_g, &mut mem).expect("global kept").paddr,
        HPA_GLOBAL
    );
    assert!(svm.translate(req_l, &mut mem).is_err());

    // Toggling np_enable off flushes even global entries.
    svm.vmcb.control.tlb_control = 0;
    svm.vmcb.control.np_enable = 0;
    svm.vmrun().expect("vmrun np off");
    assert!(svm.translate(req_g, &mut mem).is_err());

    // Stage-1 A/D update write against a read-only NPT page sets NPF_ERR_S1_WALK | NPF_ERR_WRITE.
    map_x86_4k(
        &mut mem,
        g_tbls,
        GVA_LOCAL,
        GPA_LOCAL,
        PTE_P | PTE_W | PTE_U,
    );
    map_x86_4k(&mut mem, n_tbls, G_PT, G_PT, PTE_P | PTE_U | PTE_A);
    svm.vmcb.control.np_enable = VMCB_NP_ENABLE;
    svm.vmcb.save.cr4 = CR4_PAE;
    svm.vmcb.save.cr3 = G_PML4;
    svm.update_ad_bits = true;
    svm.vmrun().expect("vmrun ad write");
    let ad_err = svm
        .translate_detailed(req_l, &mut mem)
        .expect_err("S1 A/D write fault on RO NPT page");
    assert_eq!(ad_err.s2_phase, Some(Stage2FaultPhase::Stage1Walk));
    assert_eq!(ad_err.s2_walk_access, Some(AccessKind::Write));
    let npf = svm.last_vmexit().expect("NPF on S1 A/D write");
    assert_eq!(npf.code, VMEXIT_NPF);
    assert_eq!(
        npf.info1,
        NPF_ERR_USER | NPF_ERR_PRESENT | NPF_ERR_S1_WALK | NPF_ERR_WRITE
    );
}
