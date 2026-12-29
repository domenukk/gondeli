//! Offline unit tests for MMU, trust domains, and SMMUv3 in `gndli-system`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_system::iommu::{
    ContextDescriptor, SmmuCommand, SmmuEventKind, SmmuV3, StreamConfig, StreamTableEntry,
};
use gndli_system::mmu::aarch64_vmsa::{encode_tcr_el1, encode_vtcr_el2};
use gndli_system::mmu::armv8m_sau::{
    MPU_CTRL_ENABLE, MPU_CTRL_PRIVDEFENA, SAU_CTRL_ALLNS, SAU_CTRL_ENABLE,
};
use gndli_system::mmu::riscv_sv::{PMP_L, PMP_R, PMP_W, PMP_X};
use gndli_system::mmu::x86_paging::{
    CR0_PG, CR0_WP, CR4_LA57, CR4_PAE, CR4_PGE, CR4_SMAP, CR4_SMEP, EFER_LME, EFER_NXE, PTE_A,
    PTE_D, PTE_G, PTE_NX, PTE_P, PTE_PS, PTE_U, PTE_W,
};
use gndli_system::mmu::{
    Aarch64El3, Aarch64Vmsa, AddressTranslator, Armv8mMpu, ExceptionLevel, Granule, IdauRegion,
    MpuRegion, NoIdau, Pmp, PmpMatch, RiscvPriv, RiscvSv, SMRAMC_D_CLS, SMRAMC_D_LCK,
    SMRAMC_D_OPEN, SMRAMC_G_SMRAME, Sau, SauRegion, SauSecurity, ScrEl3, SmcOutcome, SparsePhysMem,
    SvMode, TableIdau, TranslateRequest, TranslationFaultKind, X86Paging, X86Smm,
};
use gndli_system::trust::{AccessKind, SecurityState};

#[test]
fn x86_paging_4_and_5_level_security() {
    let mut mem = SparsePhysMem::new();
    let pml4 = 0x1000u64;
    let pdpt = 0x2000u64;
    let pd = 0x3000u64;
    let pt = 0x4000u64;
    let page_pa = 0x8000u64;

    // 4-level: map 4K VA 0x1234 -> PA 0x8234 (user, RO, NX, global)
    mem.set_u64_le(pml4, pdpt | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(pdpt, pd | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(pd, pt | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(pt + 8, page_pa | PTE_P | PTE_U | PTE_NX | PTE_G | PTE_A);
    // 2M superpage at PDE[1] (VA 0x20_0000 -> PA 0x40_0000)
    mem.set_u64_le(pd + 8, 0x0040_0000 | PTE_P | PTE_W | PTE_PS | PTE_A | PTE_D);
    // Misaligned 2M superpage at PDE[2]
    mem.set_u64_le(pd + 16, 0x0060_2000 | PTE_P | PTE_W | PTE_PS);
    // 1G superpage at PDPTE[1] (VA 0x4000_0000 -> PA 0x8000_0000)
    mem.set_u64_le(
        pdpt + 8,
        0x8000_0000 | PTE_P | PTE_W | PTE_PS | PTE_A | PTE_D,
    );

    let mut mmu = X86Paging::new(pml4);
    mmu.cr0 = CR0_PG | CR0_WP;
    mmu.cr4 = CR4_PAE | CR4_PGE | CR4_SMEP | CR4_SMAP;
    mmu.efer = EFER_LME | EFER_NXE;

    let req = |va, kind, pl| TranslateRequest {
        vaddr: va,
        kind,
        priv_level: pl,
        security: SecurityState::NonSecure,
    };

    // Non-canonical rejected (4-level)
    let err = mmu
        .translate(req(0x0001_0000_0000_0000, AccessKind::Read, 0), &mut mem)
        .unwrap_err();
    assert_eq!(err.kind, TranslationFaultKind::NonCanonical);

    // User read succeeds
    let r = mmu
        .translate(req(0x1234, AccessKind::Read, 0), &mut mem)
        .unwrap();
    assert_eq!(r.paddr, 0x8234);
    assert_eq!(r.page_size, 4096);
    assert!(r.global);

    // NX blocked
    assert_eq!(
        mmu.translate(req(0x1234, AccessKind::Exec, 0), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::PermissionDenied
    );
    // SMAP blocks supervisor read of user page when AC=0
    assert_eq!(
        mmu.translate(req(0x1234, AccessKind::Read, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::PermissionDenied
    );
    // SMAP allows when AC=1
    mmu.rflags_ac = true;
    assert!(
        mmu.translate(req(0x1234, AccessKind::Read, 1), &mut mem)
            .is_ok()
    );
    // CR0.WP=1 blocks supervisor write to RO page; WP=0 allows
    assert!(
        mmu.translate(req(0x1234, AccessKind::Write, 1), &mut mem)
            .is_err()
    );
    mmu.cr0 &= !CR0_WP;
    assert!(
        mmu.translate(req(0x1234, AccessKind::Write, 1), &mut mem)
            .is_ok()
    );

    // SMEP blocks supervisor exec of user page even without NX
    mem.set_u64_le(pt + 8, page_pa | PTE_P | PTE_U | PTE_A | PTE_G);
    mmu.invlpg(0x1000);
    assert_eq!(
        mmu.translate(req(0x1234, AccessKind::Exec, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::PermissionDenied
    );

    // NX bit with EFER.NXE=0 is a reserved-bit fault
    mem.set_u64_le(pt + 16, 0x9000 | PTE_P | PTE_NX);
    mmu.efer &= !EFER_NXE;
    assert_eq!(
        mmu.translate(req(0x2000, AccessKind::Read, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::ReservedBit
    );

    // 2M & 1G superpages + misaligned 2M
    let r2m = mmu
        .translate(req(0x0020_1234, AccessKind::Read, 1), &mut mem)
        .unwrap();
    assert_eq!((r2m.paddr, r2m.page_size), (0x0040_1234, 2 * 1024 * 1024));
    let r1g = mmu
        .translate(req(0x4000_5678, AccessKind::Read, 1), &mut mem)
        .unwrap();
    assert_eq!(
        (r1g.paddr, r1g.page_size),
        (0x8000_5678, 1024 * 1024 * 1024)
    );
    assert_eq!(
        mmu.translate(req(0x0040_0000, AccessKind::Read, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::MisalignedSuperpage
    );

    // Re-populate global 0x1000 entry, then reload_cr3 keeps it; invlpg removes it
    assert!(
        mmu.translate(req(0x1234, AccessKind::Read, 0), &mut mem)
            .is_ok()
    );
    mmu.reload_cr3(pml4, false);
    assert_eq!(mmu.tlb_len(), 1); // only 0x1000 (G=1) remained
    mmu.invlpg(0x1000);
    assert_eq!(mmu.tlb_len(), 0);

    // 5-level LA57
    let pml5 = 0x1_0000u64;
    mem.set_u64_le(pml5, pml4 | PTE_P | PTE_W | PTE_U);
    mmu.cr4 |= CR4_LA57;
    mmu.cr3 = pml5;
    assert!(mmu.is_canonical(0x00ff_ffff_ffff_f000));
    assert!(!mmu.is_canonical(0x0100_0000_0000_0000));
    let r5 = mmu
        .translate(req(0x0020_0001, AccessKind::Read, 1), &mut mem)
        .unwrap();
    assert_eq!(r5.paddr, 0x0040_0001);
}

#[test]
fn aarch64_vmsa_s1_s2_and_granules() {
    let mut mem = SparsePhysMem::new();
    let af = 1u64 << 10;
    let tbl = 0b11u64;
    let page = 0b11u64 | af;
    let blk = 0b01u64 | af;

    // 4K Stage-1: L0=0x1000, L1=0x2000, L2=0x3000, L3=0x4000 -> IPA 0x5000 (EL1 RWX)
    mem.set_u64_le(0x1000, 0x2000 | tbl);
    mem.set_u64_le(0x2000, 0x3000 | tbl | (1u64 << 63)); // NS table bit propagates!
    mem.set_u64_le(0x3000, 0x4000 | tbl);
    mem.set_u64_le(0x4000 + 8, 0x5000 | page); // VA 0x1000 -> IPA 0x5000

    // 4K Stage-2 (SL0=2 -> start L0=0x1_0000): map 0x1000..0x4000 RW (for S1 tables),
    // and IPA 0x5000 -> PA 0x9000 READ-ONLY (S2AP=01)!
    mem.set_u64_le(0x1_0000, 0x1_1000 | tbl);
    mem.set_u64_le(0x1_1000, 0x1_2000 | tbl);
    mem.set_u64_le(0x1_2000, 0x1_3000 | tbl);
    for p in 1u64..=4 {
        mem.set_u64_le(0x1_3000 + p * 8, (p * 0x1000) | page | (0b11 << 6));
    }
    mem.set_u64_le(0x1_3000 + 5 * 8, 0x9000 | page | (0b01 << 6)); // RO!

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.configure_stage1(0x1000, 16, Granule::Kb4);
    vmsa.configure_stage2(0x1_0000, 16, Granule::Kb4, 2);

    let req = |va, kind| TranslateRequest {
        vaddr: va,
        kind,
        priv_level: 1,
        security: SecurityState::Secure,
    };

    // Read succeeds; NS table bit downgraded security to NonSecure!
    let r = vmsa
        .translate(req(0x1234, AccessKind::Read), &mut mem)
        .unwrap();
    assert_eq!(r.paddr, 0x9234);
    assert_eq!(r.security, SecurityState::NonSecure);

    // S1 allows W, S2 denies W -> Stage2Fault (even from cached TLB!)
    let werr = vmsa
        .translate(req(0x1234, AccessKind::Write), &mut mem)
        .unwrap_err();
    assert_eq!(werr.stage, 2);
    assert_eq!(werr.kind, TranslationFaultKind::Stage2Fault);

    // Invalid T0SZ/T1SZ gap
    assert_eq!(
        vmsa.translate(req(0x00ff_0000_0000_0000, AccessKind::Read), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::NonCanonical
    );

    // S2 fault on S1 page-table walk itself (unmap S1 L3 table IPA 0x4000 from S2)
    mem.set_u64_le(0x1_3000 + 4 * 8, 0);
    vmsa.tlbi_all();
    let terr = vmsa
        .translate(req(0x1234, AccessKind::Read), &mut mem)
        .unwrap_err();
    assert_eq!(terr.stage, 2);
    assert_eq!(terr.kind, TranslationFaultKind::Stage2Fault);

    // 16K & 64K granules (Stage-1 only, block at L2)
    let mut v16 = Aarch64Vmsa::new();
    v16.tcr_el1 = encode_tcr_el1(27, Granule::Kb16, 27, Granule::Kb16) | (1 << 23); // 37-bit VA -> L1
    v16.ttbr0_el1 = 0x2_0000;
    v16.s1_enabled = true;
    mem.set_u64_le(0x2_0000, 0x2_4000 | tbl);
    mem.set_u64_le(0x2_4000, 0x0400_0000 | blk); // 32M block
    let r16 = v16
        .translate(req(0x1234, AccessKind::Read), &mut mem)
        .unwrap();
    assert_eq!(r16.page_size, 32 * 1024 * 1024);

    let mut v64 = Aarch64Vmsa::new();
    v64.tcr_el1 = encode_tcr_el1(22, Granule::Kb64, 22, Granule::Kb64) | (1 << 23); // 42-bit VA -> L2
    v64.vtcr_el2 = encode_vtcr_el2(22, Granule::Kb64, 1);
    v64.ttbr0_el1 = 0x4_0000;
    v64.s1_enabled = true;
    mem.set_u64_le(0x4_0000, 0x2000_0000 | blk); // 512M block
    let r64 = v64
        .translate(req(0xabcd, AccessKind::Read), &mut mem)
        .unwrap();
    assert_eq!(r64.page_size, 512 * 1024 * 1024);
}

#[test]
fn riscv_sv39_sv48_and_pmp_lock() {
    let mut mem = SparsePhysMem::new();
    let v = 1u64;
    let r = 2u64;
    let w = 4u64;
    let a = 1u64 << 6;
    let d = 1u64 << 7;
    let pte = |ppn: u64, flags: u64| (ppn << 10) | flags;

    // Sv39: L2=0x1000, L1=0x2000, L0=0x3000 -> PA 0x8000
    mem.set_u64_le(0x1000, pte(0x2, v));
    mem.set_u64_le(0x2000, pte(0x3, v));
    mem.set_u64_le(0x3000 + 8, pte(0x8, v | r | w | a | d));
    // Reserved R=0, W=1 at index 2
    mem.set_u64_le(0x3000 + 16, pte(0x9, v | w | a));
    // Misaligned 2M superpage at L1[1] (PPN[0] != 0)
    mem.set_u64_le(0x2000 + 8, pte(0x201, v | r | a));

    let mut sv = RiscvSv::new(RiscvSv::encode_satp(SvMode::Sv39, 1, 0x1));
    let req = |va, kind, pl| TranslateRequest {
        vaddr: va,
        kind,
        priv_level: pl,
        security: SecurityState::NonSecure,
    };

    assert_eq!(
        sv.translate(req(0x1234, AccessKind::Write, 1), &mut mem)
            .unwrap()
            .paddr,
        0x8234
    );
    assert_eq!(
        sv.translate(req(1u64 << 40, AccessKind::Read, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::NonCanonical
    );
    assert_eq!(
        sv.translate(req(0x2000, AccessKind::Read, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::ReservedBit
    );
    assert_eq!(
        sv.translate(req(0x0020_0000, AccessKind::Read, 1), &mut mem)
            .unwrap_err()
            .kind,
        TranslationFaultKind::MisalignedSuperpage
    );

    // PMP: TOR + NAPOT + L lock stickiness (incl. predecessor pmpaddr[i-1])
    let mut pmp = Pmp::new();
    // Default deny for S/U, allow for M
    assert!(!pmp.check(0x1000, 4, RiscvPriv::Supervisor, AccessKind::Read));
    assert!(pmp.check(0x1000, 4, RiscvPriv::Machine, AccessKind::Read));

    // Entry 0: NAPOT 4 KiB at 0x1000 (RW, unlocked)
    assert!(pmp.write_addr(0, (0x1000 >> 2) | 0x1ff));
    assert!(pmp.write_cfg(0, PMP_R | PMP_W | PmpMatch::Napot.to_cfg_bits()));
    assert!(pmp.check(0x1000, 4, RiscvPriv::Supervisor, AccessKind::Write));
    assert!(!pmp.check(0x1000, 4, RiscvPriv::Supervisor, AccessKind::Exec));

    // Entry 1 & 2: locked TOR [0x2000, 0x4000) RX only (enforced in M-mode too!)
    assert!(pmp.write_addr(1, 0x2000 >> 2));
    assert!(pmp.write_addr(2, 0x4000 >> 2));
    assert!(pmp.write_cfg(2, PMP_R | PMP_X | PmpMatch::Tor.to_cfg_bits() | PMP_L));
    assert!(!pmp.write_cfg(2, PMP_R | PMP_W | PmpMatch::Tor.to_cfg_bits()));
    assert!(!pmp.write_addr(2, 0x5000 >> 2));
    assert!(!pmp.write_addr(1, 0x1000 >> 2)); // TOR predecessor is also locked!
    assert!(!pmp.check(0x2000, 4, RiscvPriv::Machine, AccessKind::Write));
    assert!(pmp.check(0x2000, 4, RiscvPriv::Machine, AccessKind::Exec));
    pmp.reset();
    assert!(pmp.write_addr(1, 0x1000 >> 2));
}

#[test]
fn armv8m_sau_idau_sg_and_mpu() {
    let mut sau = Sau::new(8);
    // ENABLE=0, ALLNS=0 -> Secure; ALLNS=1 -> NonSecure
    assert_eq!(sau.attribute(0x1000, &NoIdau).security, SauSecurity::Secure);
    sau.ctrl = SAU_CTRL_ALLNS;
    assert_eq!(
        sau.attribute(0x1000, &NoIdau).security,
        SauSecurity::NonSecure
    );

    // ENABLE=1: region 0 NS [0x1000, 0x1fff], region 1 NSC [0x1800, 0x2fff]
    sau.ctrl = SAU_CTRL_ENABLE;
    sau.regions[0] = SauRegion::new(0x1000, 0x1fe0, false, true);
    sau.regions[1] = SauRegion::new(0x1800, 0x2fe0, true, true);
    assert_eq!(
        sau.attribute(0x1000, &NoIdau).security,
        SauSecurity::NonSecure
    );
    assert_eq!(
        sau.attribute(0x2000, &NoIdau).security,
        SauSecurity::NonSecureCallable
    );
    // Overlap [0x1800, 0x1fff] -> Secure!
    assert_eq!(sau.attribute(0x1800, &NoIdau).security, SauSecurity::Secure);
    // Unmatched -> Secure!
    assert_eq!(sau.attribute(0x5000, &NoIdau).security, SauSecurity::Secure);

    // IDAU precedence: Secure cannot be downgraded by SAU NSC!
    let idau = TableIdau {
        regions: vec![IdauRegion {
            start: 0x2000,
            end: 0x2fff,
            security: SauSecurity::Secure,
            exempt: false,
            region: 1,
        }],
    };
    assert_eq!(sau.attribute(0x2000, &idau).security, SauSecurity::Secure);
    assert!(
        sau.check_sg(0x2000, SecurityState::NonSecure, &idau)
            .is_err()
    );

    // Without IDAU override, SG succeeds in NSC and transitions NS -> Secure
    assert_eq!(
        sau.check_sg(0x2000, SecurityState::NonSecure, &NoIdau)
            .unwrap(),
        SecurityState::Secure
    );
    // Direct non-SG exec in NSC fails
    assert!(
        sau.check_access(0x2000, SecurityState::NonSecure, AccessKind::Exec, &NoIdau)
            .is_err()
    );

    // MPU
    let mut mpu = Armv8mMpu::new(8);
    mpu.ctrl = MPU_CTRL_ENABLE | MPU_CTRL_PRIVDEFENA;
    mpu.regions[0] = MpuRegion::new(0x2000_0000, 0x2000_0fe0, 0b11, true, true); // RO, XN
    assert!(
        mpu.check_access(0x2000_0000, false, AccessKind::Read)
            .is_ok()
    );
    assert!(
        mpu.check_access(0x2000_0000, false, AccessKind::Write)
            .is_err()
    );
    assert!(
        mpu.check_access(0x2000_0000, true, AccessKind::Exec)
            .is_err()
    );
}

#[test]
fn x86_smm_d_lck_and_aarch64_el3() {
    let mut smm = X86Smm::new(0x1000_0000, 0x0010_0000);
    assert!(smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_OPEN));
    assert!(smm.check_access(0x000a_0000, 4, AccessKind::Read).is_ok());
    assert!(
        smm.check_access(0x000a_0000, 4, AccessKind::DmaRead)
            .is_err()
    );

    assert!(smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_CLS));
    assert!(smm.check_access(0x000a_0000, 4, AccessKind::Read).is_err());

    assert!(smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_OPEN | SMRAMC_D_LCK));
    assert!(smm.is_locked());
    assert_eq!(smm.smramc() & SMRAMC_D_OPEN, 0);
    // Attempts to unlock or re-open ignored until reset
    assert!(!smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_OPEN));
    assert!(!smm.set_tseg(0, 0));
    assert!(smm.check_access(0x1000_0000, 4, AccessKind::Write).is_err());

    // Enter SMM, access TSEG, RSM restores NonSecure
    let mut regs = BTreeMap::new();
    regs.insert("RAX".into(), 0xdead_beef);
    let entry = smm
        .enter_smm(0x1234, regs, SecurityState::NonSecure)
        .unwrap();
    assert_eq!(entry, 0x0003_8000);
    assert!(smm.check_access(0x1000_0000, 4, AccessKind::Write).is_ok());
    let saved = smm.rsm().unwrap();
    assert_eq!(saved.prev_security, SecurityState::NonSecure);
    assert_eq!(saved.pc, 0x1234);
    assert!(smm.rsm().is_err()); // #UD outside SMM

    // AArch64 EL3
    let mut el3 = Aarch64El3::new(ExceptionLevel::El1, SecurityState::NonSecure);
    el3.vbar_el3 = 0x8000_0000;
    assert!(
        el3.check_sysreg_access(ExceptionLevel::El3, None, "SCR_EL3")
            .is_err()
    );
    assert!(
        el3.check_mmio_access(SecurityState::Secure, 0x1000)
            .is_err()
    );
    let out = el3.smc(0x7, 0x4000_0010).unwrap();
    assert_eq!(out, SmcOutcome::Branch(0x8000_0400));
    assert_eq!(el3.current_el, ExceptionLevel::El3);
    assert_eq!(el3.security, SecurityState::Root);
    assert!(
        el3.check_sysreg_access(ExceptionLevel::El3, Some(SecurityState::Root), "SCR_EL3")
            .is_ok()
    );
    let frame = el3.eret().unwrap();
    assert_eq!(
        (frame.el, frame.security, frame.pc),
        (ExceptionLevel::El1, SecurityState::NonSecure, 0x4000_0010)
    );
    assert!(ScrEl3::NS.contains(ScrEl3::NS));
}

#[test]
fn smmuv3_valid_and_rogue_dma_plus_tlbi() {
    let mut mem = SparsePhysMem::new();
    let af = 1u64 << 10;
    mem.set_u64_le(0x1000, 0x2000 | 0b11);
    mem.set_u64_le(0x2000, 0x3000 | 0b11);
    mem.set_u64_le(0x3000, 0x4000 | 0b11);
    // IOVA 0x0 -> PA 0x8000 RW; IOVA 0x1000 -> PA 0x9000 RO (AP=10)
    mem.set_u64_le(0x4000, 0x8000 | 0b11 | af);
    mem.set_u64_le(0x4008, 0x9000 | 0b11 | af | (0b10 << 6));

    let mut smmu = SmmuV3::new("smmu0", 16);
    // Out-of-range & unconfigured
    assert_eq!(
        smmu.dma_read(99, 0, SecurityState::NonSecure, &mut mem, &mut [0; 4])
            .unwrap_err()
            .kind,
        SmmuEventKind::BadStreamId
    );
    assert_eq!(
        smmu.dma_read(1, 0, SecurityState::NonSecure, &mut mem, &mut [0; 4])
            .unwrap_err()
            .kind,
        SmmuEventKind::UnconfiguredStream
    );

    smmu.configure_stream(2, StreamTableEntry::abort()).unwrap();
    assert_eq!(
        smmu.dma_read(2, 0, SecurityState::NonSecure, &mut mem, &mut [0; 4])
            .unwrap_err()
            .kind,
        SmmuEventKind::SteAbort
    );

    let cd = ContextDescriptor {
        asid: 1,
        ttbr0: 0x1000,
        t0sz: 16,
        granule: Granule::Kb4,
        valid: true,
    };
    smmu.configure_stream(1, StreamTableEntry::from_cd(cd))
        .unwrap();
    smmu.dma_write(1, 0x0, SecurityState::NonSecure, &mut mem, b"ABCD")
        .unwrap();
    let mut out = [0u8; 4];
    smmu.dma_read(1, 0x0, SecurityState::NonSecure, &mut mem, &mut out)
        .unwrap();
    assert_eq!(&out, b"ABCD");
    assert_eq!(smmu.iotlb_len(), 1);

    // Rogue write across RW -> RO boundary: must fail atomically (zero bytes changed!)
    mem.write_slice(0x8ffe, b"XX");
    let err = smmu
        .dma_write(1, 0x0ffe, SecurityState::NonSecure, &mut mem, b"YYYY")
        .unwrap_err();
    assert_eq!(err.kind, SmmuEventKind::PermissionFault);
    assert_eq!([mem.get_u8(0x8ffe), mem.get_u8(0x8fff)], *b"XX");

    // Revoke page in table -> cached IOTLB still hits until TLBI_NH_ALL!
    mem.set_u64_le(0x4000, 0);
    assert!(
        smmu.dma_read(1, 0, SecurityState::NonSecure, &mut mem, &mut out)
            .is_ok()
    );
    smmu.submit_command(SmmuCommand::TlbiNhAll);
    assert_eq!(
        smmu.dma_read(1, 0, SecurityState::NonSecure, &mut mem, &mut out)
            .unwrap_err()
            .kind,
        SmmuEventKind::TranslationFault
    );
    assert!(!smmu.events().is_empty());
    let _cfg = StreamConfig::Bypass;
}

#[test]
fn hugepage_span_invalidation_and_riscv_pmp_cap_and_armv7_mmu() {
    const TWO_MIB: u64 = 2 * 1024 * 1024;
    // 1. RISC-V Sv39 2 MiB megapage: full span without PMP, capped to 4 KiB with enforce_pmp,
    //    and `sfence_vma_span` returns the full evicted (va_base, 2 MiB) span.
    let mut rmem = SparsePhysMem::new();
    let l2 = 0x1000u64;
    let l1 = 0x2000u64;
    rmem.set_u64_le(l2, ((l1 >> 12) << 10) | 0x1); // non-leaf valid
    // L1[1] -> VA 0x20_0000..0x40_0000 -> PA 0x8020_0000 RWX | A | D | V
    rmem.set_u64_le(l1 + 8, ((0x8020_0000u64 >> 12) << 10) | 0xcf);
    let mut sv = RiscvSv::new(RiscvSv::encode_satp(SvMode::Sv39, 1, l2 >> 12));
    let req = TranslateRequest {
        vaddr: 0x20_5000,
        kind: AccessKind::Exec,
        priv_level: 1,
        security: SecurityState::NonSecure,
    };
    let r_no_pmp = sv.translate(req, &mut rmem).unwrap();
    assert_eq!((r_no_pmp.paddr, r_no_pmp.page_size), (0x8020_5000, TWO_MIB));
    sv.enforce_pmp = true;
    sv.pmp.write_addr(0, u64::MAX);
    sv.pmp
        .write_cfg(0, (PmpMatch::Tor as u8) << 3 | PMP_R | PMP_W | PMP_X);
    let r_pmp = sv.translate(req, &mut rmem).unwrap();
    assert_eq!((r_pmp.paddr, r_pmp.page_size), (0x8020_5000, 4096));
    assert_eq!(
        sv.sfence_vma_span(Some(0x3f_f000), None),
        Some((0x20_0000, TWO_MIB))
    );
    assert_eq!(sv.sfence_vma_span(Some(0x20_5000), None), None);

    // 2. AArch64 2 MiB block: `tlbi_va_span` on an interior page returns (0x20_0000, 2 MiB).
    let mut amem = SparsePhysMem::new();
    let af = 1u64 << 10;
    amem.set_u64_le(0x1000, 0x2000 | 0b11);
    amem.set_u64_le(0x2000, 0x3000 | 0b11);
    amem.set_u64_le(0x3008, 0x4020_0000 | 0b01 | af); // 2 MiB block at VA 0x20_0000
    let mut vmsa = Aarch64Vmsa::new();
    vmsa.configure_stage1(0x1000, 16, Granule::Kb4);
    let ar = vmsa.translate(req, &mut amem).unwrap();
    assert_eq!((ar.paddr, ar.page_size), (0x4020_5000, TWO_MIB));
    assert_eq!(vmsa.tlbi_va_span(0x25_1000), Some((0x20_0000, TWO_MIB)));
    assert_eq!(vmsa.tlbi_va_span(0x25_1000), None);

    // 3. x86_64 2 MiB large page: `invlpg_span` returns (0x20_0000, 2 MiB).
    let mut xmem = SparsePhysMem::new();
    xmem.set_u64_le(0x1000, 0x2000 | PTE_P | PTE_W);
    xmem.set_u64_le(0x2000, 0x3000 | PTE_P | PTE_W);
    xmem.set_u64_le(0x3008, 0x0020_0000 | PTE_P | PTE_W | PTE_PS | PTE_A | PTE_D);
    let mut xp = X86Paging::new(0x1000);
    xp.cr0 = CR0_PG;
    xp.cr4 = CR4_PAE;
    xp.efer = EFER_LME;
    let xr = xp.translate(req, &mut xmem).unwrap();
    assert_eq!((xr.paddr, xr.page_size), (0x0020_5000, TWO_MIB));
    assert_eq!(xp.invlpg_span(0x30_0000), Some((0x20_0000, TWO_MIB)));
    assert_eq!(xp.invlpg_span(0x30_0000), None);

    // 4. ARMv7-A short-descriptor MMU: 1 MiB section, 4 KiB small page, and `tlbi_va_span`.
    let mut v7mem = SparsePhysMem::new();
    let l1_base = 0x4000u64;
    let l2_base = 0x8000u64;
    // L1[0xc00] -> VA 0xc000_0000 -> PA 0x4000_0000 1 MiB section, domain 0, AP=01 (RW priv).
    v7mem.write_slice(l1_base + 0xc00 * 4, &(0x4000_0402u32).to_le_bytes());
    // L1[0xc01] -> L2 page table at 0x8000, domain 0.
    v7mem.write_slice(
        l1_base + 0xc01 * 4,
        &((l2_base as u32) | 0b01).to_le_bytes(),
    );
    // L2[2] -> VA 0xc010_2000 -> PA 0x4050_0000 4 KiB small page, AP=01, XN=0.
    v7mem.write_slice(l2_base + 2 * 4, &(0x4050_0012u32).to_le_bytes());
    let mut mmu = gndli_system::Armv7Mmu::new();
    mmu.ttbr0 = l1_base as u32;
    mmu.dacr = 0b01; // domain 0 = client
    mmu.sctlr = gndli_system::ARM_SCTLR_M;
    let sreq = TranslateRequest {
        vaddr: 0xc001_2345,
        kind: AccessKind::Read,
        priv_level: 1,
        security: SecurityState::NonSecure,
    };
    let sr = mmu.translate(sreq, &mut v7mem).unwrap();
    assert_eq!((sr.paddr, sr.page_size), (0x4001_2345, 0x10_0000));
    let preq = TranslateRequest {
        vaddr: 0xc010_2abc,
        kind: AccessKind::Exec,
        priv_level: 1,
        security: SecurityState::NonSecure,
    };
    let pr = mmu.translate(preq, &mut v7mem).unwrap();
    assert_eq!((pr.paddr, pr.page_size), (0x4050_0abc, 4096));
    assert_eq!(
        mmu.tlbi_va_span(0xc00f_f000),
        Some((0xc000_0000, 0x10_0000))
    );
    assert_eq!(mmu.tlbi_va_span(0xc001_0000), None);
}
