// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-5 unit & integration tests for [`RiscvIommu`] (`G18`).

#![forbid(unsafe_code)]

use gndli_system::{
    AccessKind, BusTxn, ChipId, DC_TC_GADE, DC_TC_PDTV, DC_TC_SADE, DC_TC_V, Peripheral, PhysMem,
    RiscvDdtMode, RiscvDeviceContext, RiscvGStageMode, RiscvIommu, RiscvIommuCommand,
    RiscvIommuFaultKind, RiscvS1Mode, SecurityState, SparsePhysMem, attach_riscv_iommu,
    riscv64_virt_with_ram,
};

const PTE_V: u64 = 1 << 0;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;

const fn pte_ptr(pa: u64) -> u64 {
    PTE_V | ((pa >> 12) << 10)
}

const fn pte_leaf(pa: u64, flags: u64) -> u64 {
    PTE_V | flags | ((pa >> 12) << 10)
}

fn write_dc(mem: &mut SparsePhysMem, leaf_table: u64, ddi0: u64, dc: &RiscvDeviceContext) {
    mem.write_phys(leaf_table + ddi0 * 32, &dc.to_bytes())
        .expect("write dc");
}

fn write_ddte(mem: &mut SparsePhysMem, table: u64, idx: u64, next_table: u64) {
    mem.write_u64_le(table + idx * 8, RiscvIommu::encode_ddte(next_table >> 12))
        .expect("write ddte");
}

#[test]
fn ddt_off_bare_and_1_2_3_level_lookup() {
    let mut mem = SparsePhysMem::new();
    let mut iommu = RiscvIommu::new("rv-iommu-0");

    // Off (default): fail closed.
    let err = iommu
        .translate(0, 0x1000, AccessKind::DmaRead, &mut mem)
        .unwrap_err();
    assert_eq!(err.kind, RiscvIommuFaultKind::AllInboundDenied);
    assert_eq!(iommu.fault_count(), 1);
    assert_eq!(iommu.pending_irq(), Some(0));

    // Bare: identity passthrough.
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Bare, 0));
    let tr = iommu
        .translate(42, 0x8000_1234, AccessKind::DmaWrite, &mut mem)
        .expect("bare");
    assert_eq!(tr.paddr, 0x8000_1234);

    // 1-level DDT (7-bit device_id: 0..=127).
    let ddt_l1 = 0x1_0000;
    let dc_bare = RiscvDeviceContext::new_bare();
    write_dc(&mut mem, ddt_l1, 5, &dc_bare);
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl1, ddt_l1 >> 12));
    assert_eq!(
        iommu
            .translate(5, 0x2000, AccessKind::Read, &mut mem)
            .expect("l1 ok")
            .paddr,
        0x2000
    );
    assert_eq!(
        iommu
            .translate(6, 0x2000, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::DdtEntryNotValid
    );
    assert_eq!(
        iommu
            .translate(0x80, 0x2000, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::BadDeviceId
    );

    // 2-level DDT (16-bit device_id).
    let ddt2_root = 0x2_0000;
    let ddt2_leaf = 0x2_1000;
    let dev2: u32 = (3 << 7) | 17;
    write_ddte(&mut mem, ddt2_root, 3, ddt2_leaf);
    write_dc(&mut mem, ddt2_leaf, 17, &dc_bare);
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl2, ddt2_root >> 12));
    let _ev = iommu.execute_command(RiscvIommuCommand::IodirInvalDdt { device_id: None });
    assert_eq!(
        iommu
            .translate(dev2, 0x3000, AccessKind::Read, &mut mem)
            .expect("l2 ok")
            .paddr,
        0x3000
    );
    assert_eq!(
        iommu
            .translate(0x1_0000, 0x3000, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::BadDeviceId
    );

    // 3-level DDT (24-bit device_id).
    let ddt3_root = 0x3_0000;
    let ddt3_mid = 0x3_1000;
    let ddt3_leaf = 0x3_2000;
    let dev3: u32 = (0xab << 16) | (0x12 << 7) | 0x34;
    write_ddte(&mut mem, ddt3_root, 0xab, ddt3_mid);
    write_ddte(&mut mem, ddt3_mid, 0x12, ddt3_leaf);
    write_dc(&mut mem, ddt3_leaf, 0x34, &dc_bare);
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl3, ddt3_root >> 12));
    let _ev = iommu.execute_command(RiscvIommuCommand::IodirInvalDdt { device_id: None });
    assert_eq!(
        iommu
            .translate(dev3, 0x4567, AccessKind::Exec, &mut mem)
            .expect("l3 ok")
            .paddr,
        0x4567
    );
    assert_eq!(
        iommu
            .translate(0x0100_0000, 0x4567, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::BadDeviceId
    );

    // Misconfigured DC (PDTV unsupported) and misaligned iohgatp rejected.
    let bad_dc = RiscvDeviceContext {
        tc: DC_TC_V | DC_TC_PDTV,
        iohgatp: 0,
        ta: 0,
        fsc: 0,
    };
    write_dc(&mut mem, ddt3_leaf, 1, &bad_dc);
    assert_eq!(
        iommu
            .translate(
                (0xab << 16) | (0x12 << 7) | 1,
                0,
                AccessKind::Read,
                &mut mem
            )
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::DdtEntryMisconfigured
    );
    let misaligned_g = RiscvDeviceContext::new(
        0,
        RiscvIommu::encode_iohgatp(RiscvGStageMode::Sv39x4, 1, 0x101),
        0,
        false,
        false,
    );
    write_dc(&mut mem, ddt3_leaf, 2, &misaligned_g);
    assert_eq!(
        iommu
            .translate(
                (0xab << 16) | (0x12 << 7) | 2,
                0,
                AccessKind::Read,
                &mut mem
            )
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::DdtEntryMisconfigured
    );
}

#[test]
fn sv39_sv48_sv39x4_sv48x4_nested_perms_and_ad_updates() {
    let mut mem = SparsePhysMem::new();
    let ddt = 0x10_0000;

    // G-stage Sv39x4 (16 KiB aligned root at 0x20_0000, PPN=0x200).
    let g39_root = 0x20_0000;
    let g39_l1 = 0x21_0000;
    let g39_l0 = 0x21_1000;
    let s39_root_gpa = 0x0040_0000u64;
    let s39_root_spa = 0x30_0000u64;
    let s39_l1_gpa = 0x0040_1000u64;
    let s39_l1_spa = 0x30_1000u64;
    let s39_l0_gpa = 0x0040_2000u64;
    let s39_l0_spa = 0x30_2000u64;
    let data_gpa = 0x0040_3000u64;
    let data_spa = 0x30_5000u64;
    let ro_gpa = 0x0040_4000u64;
    let ro_spa = 0x30_6000u64;
    let nou_gpa = 0x0040_5000u64;
    let nou_spa = 0x30_7000u64;

    // Wire G-stage for 0x0040_0000.. (vpn2=0, vpn1=2, vpn0=0..5).
    mem.write_u64_le(g39_root, pte_ptr(g39_l1)).expect("g39 r");
    mem.write_u64_le(g39_l1 + 2 * 8, pte_ptr(g39_l0))
        .expect("g39 l1");
    mem.write_u64_le(
        g39_l0,
        pte_leaf(s39_root_spa, PTE_R | PTE_W | PTE_U | PTE_A | PTE_D),
    )
    .expect("g s1r");
    mem.write_u64_le(
        g39_l0 + 8,
        pte_leaf(s39_l1_spa, PTE_R | PTE_W | PTE_U | PTE_A | PTE_D),
    )
    .expect("g s1l1");
    mem.write_u64_le(
        g39_l0 + 2 * 8,
        pte_leaf(s39_l0_spa, PTE_R | PTE_W | PTE_U | PTE_A | PTE_D),
    )
    .expect("g s1l0");
    // Data page: G-stage RWX + U (no A/D yet -> exercises GADE).
    mem.write_u64_le(
        g39_l0 + 3 * 8,
        pte_leaf(data_spa, PTE_R | PTE_W | PTE_X | PTE_U),
    )
    .expect("g data");
    // RO page: G-stage R only (even if S1 says RW, write must fail at S2!).
    mem.write_u64_le(g39_l0 + 4 * 8, pte_leaf(ro_spa, PTE_R | PTE_U | PTE_A))
        .expect("g ro");
    // Missing U bit on G-stage leaf must fail Stage2PermissionFault.
    mem.write_u64_le(
        g39_l0 + 5 * 8,
        pte_leaf(nou_spa, PTE_R | PTE_W | PTE_A | PTE_D),
    )
    .expect("g nou");

    // Wire S-stage Sv39 at s39_root_gpa (physical s39_root_spa).
    let iova_rw = 0x0000_0000_0020_0000u64; // vpn2=0, vpn1=1, vpn0=0
    let iova_ro = 0x0000_0000_0020_1000u64; // vpn0=1
    let iova_nou = 0x0000_0000_0020_2000u64; // vpn0=2
    let iova_s1u = 0x0000_0000_0020_3000u64; // vpn0=3 (U=1 rejected for S1 PV=0 DMA)
    mem.write_u64_le(s39_root_spa, pte_ptr(s39_l1_gpa))
        .expect("s1 r");
    mem.write_u64_le(s39_l1_spa + 8, pte_ptr(s39_l0_gpa))
        .expect("s1 l1");
    // No A/D yet -> exercises SADE.
    mem.write_u64_le(s39_l0_spa, pte_leaf(data_gpa, PTE_R | PTE_W))
        .expect("s1 rw");
    mem.write_u64_le(
        s39_l0_spa + 8,
        pte_leaf(ro_gpa, PTE_R | PTE_W | PTE_A | PTE_D),
    )
    .expect("s1 ro");
    mem.write_u64_le(
        s39_l0_spa + 2 * 8,
        pte_leaf(nou_gpa, PTE_R | PTE_W | PTE_A | PTE_D),
    )
    .expect("s1 nou");
    mem.write_u64_le(
        s39_l0_spa + 3 * 8,
        pte_leaf(data_gpa, PTE_R | PTE_U | PTE_A | PTE_D),
    )
    .expect("s1 u");

    let iosatp = RiscvIommu::encode_iosatp(RiscvS1Mode::Sv39, s39_root_gpa >> 12);
    let iohgatp = RiscvIommu::encode_iohgatp(RiscvGStageMode::Sv39x4, 7, g39_root >> 12);
    let dc_noad = RiscvDeviceContext::new(iosatp, iohgatp, 11, false, false);
    let dc_ad = RiscvDeviceContext::new(iosatp, iohgatp, 11, true, true);
    write_dc(&mut mem, ddt, 1, &dc_noad);
    write_dc(&mut mem, ddt, 2, &dc_ad);
    assert_eq!(
        dc_ad.tc & (DC_TC_GADE | DC_TC_SADE),
        DC_TC_GADE | DC_TC_SADE
    );

    let mut iommu = RiscvIommu::new("nested");
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl1, ddt >> 12));

    // Without SADE, A=0 faults.
    assert_eq!(
        iommu
            .translate(1, iova_rw, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage1AccessFault
    );

    // With SADE+GADE: read sets A, write sets D (IOTLB must NOT bypass D check on read->write!).
    let r = iommu
        .translate(2, iova_rw + 0x55, AccessKind::Read, &mut mem)
        .expect("nested read");
    assert_eq!(r.paddr, data_spa + 0x55);
    assert_ne!(mem.read_u64_le(s39_l0_spa).expect("p") & PTE_A, 0);
    assert_eq!(mem.read_u64_le(s39_l0_spa).expect("p") & PTE_D, 0);
    let w = iommu
        .translate(2, iova_rw + 0x55, AccessKind::Write, &mut mem)
        .expect("nested write");
    assert_eq!(w.paddr, data_spa + 0x55);
    assert_ne!(mem.read_u64_le(s39_l0_spa).expect("p") & PTE_D, 0);
    assert_ne!(mem.read_u64_le(g39_l0 + 3 * 8).expect("p") & PTE_D, 0);

    // IOTINVAL.GVMA with non-matching GSCID preserves nested entry; matching GSCID evicts it.
    assert!(iommu.iotlb_len() >= 1);
    assert_eq!(
        iommu.execute_command(RiscvIommuCommand::IotinvalGvma {
            gpa: Some(data_gpa),
            gscid: Some(99),
        }),
        0
    );
    assert!(
        iommu.execute_command(RiscvIommuCommand::IotinvalGvma {
            gpa: Some(data_gpa),
            gscid: Some(7),
        }) >= 1
    );

    // Exec denied by S1 (X=0) even though G-stage has X=1.
    assert_eq!(
        iommu
            .translate(2, iova_rw, AccessKind::Exec, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage1PermissionFault
    );
    // Write denied by G-stage (W=0) even though S1 has W=1.
    assert_eq!(
        iommu
            .translate(2, iova_ro, AccessKind::Write, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage2PermissionFault
    );
    // G-stage U=0 denied.
    assert_eq!(
        iommu
            .translate(2, iova_nou, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage2PermissionFault
    );
    // S-stage U=1 denied for PV=0 DMA.
    assert_eq!(
        iommu
            .translate(2, iova_s1u, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage1PermissionFault
    );
    // Non-canonical Sv39 IOVA denied.
    assert_eq!(
        iommu
            .translate(2, 0x0000_0100_0000_0000, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage1TranslationFault
    );

    // Sv48 + Sv48x4 + 11-bit root index (GPA bit 40 set in Sv39x4 -> index >= 512 in 16 KiB root).
    let g48_root = 0x40_0000; // 16 KiB aligned
    let g48_l2 = 0x41_0000;
    let g48_l1 = 0x41_1000;
    let g48_l0 = 0x41_2000;
    let s48_root = 0x42_0000;
    let s48_l2 = 0x42_1000;
    let s48_l1 = 0x42_2000;
    let s48_l0 = 0x42_3000;
    let high_spa = 0x45_0000u64;
    // 50-bit GPA using root index 0x401 (bit 49 set, testing 11-bit x4 root index!).
    let high_gpa = 0x0002_0080_0000_0000u64; // vpn3 = 0x401 (in bits 49:39)
    mem.write_u64_le(g48_root + 0x401 * 8, pte_ptr(g48_l2))
        .expect("g48 r");
    mem.write_u64_le(g48_l2, pte_ptr(g48_l1)).expect("g48 l2");
    mem.write_u64_le(g48_l1, pte_ptr(g48_l0)).expect("g48 l1");
    mem.write_u64_le(
        g48_l0,
        pte_leaf(high_spa, PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
    )
    .expect("g48 l0");
    // Also identity-map s48 tables at low GPA in g48_root[0] via 1 GiB/512 GiB? Use 512 GiB leaf? No, 4K.
    let dc_g48 = RiscvDeviceContext::new(
        0,
        RiscvIommu::encode_iohgatp(RiscvGStageMode::Sv48x4, 9, g48_root >> 12),
        0,
        false,
        false,
    );
    write_dc(&mut mem, ddt, 3, &dc_g48);
    assert_eq!(
        iommu
            .translate(3, high_gpa + 0x123, AccessKind::Exec, &mut mem)
            .expect("sv48x4")
            .paddr,
        high_spa + 0x123
    );
    // Out-of-range 50-bit GPA (bit 50 set) fails.
    assert_eq!(
        iommu
            .translate(3, 1u64 << 50, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::Stage2TranslationFault
    );

    // Sv48 first-stage-only (negative canonical upper half `0xffff_8000_0000_0000`).
    let high_va = 0xffff_8000_0000_0000u64; // vpn3 = 0x100
    mem.write_u64_le(s48_root + 0x100 * 8, pte_ptr(s48_l2))
        .expect("s48 r");
    mem.write_u64_le(s48_l2, pte_ptr(s48_l1)).expect("s48 l2");
    mem.write_u64_le(s48_l1, pte_ptr(s48_l0)).expect("s48 l1");
    mem.write_u64_le(s48_l0, pte_leaf(high_spa, PTE_R | PTE_W | PTE_A | PTE_D))
        .expect("s48 l0");
    let dc_s48 = RiscvDeviceContext::new(
        RiscvIommu::encode_iosatp(RiscvS1Mode::Sv48, s48_root >> 12),
        0,
        21,
        false,
        false,
    );
    write_dc(&mut mem, ddt, 4, &dc_s48);
    assert_eq!(
        iommu
            .translate(4, high_va + 0x77, AccessKind::Read, &mut mem)
            .expect("sv48")
            .paddr,
        high_spa + 0x77
    );
}

#[test]
fn atomic_dma_bounded_iotlb_invalidations_and_snapshot() {
    let mut mem = SparsePhysMem::new();
    let ddt = 0x50_0000;
    let s_root = 0x51_0000;
    let s_l1 = 0x51_1000;
    let s_l0 = 0x51_2000;
    let p0 = 0x60_0000u64;
    let p1 = 0x60_1000u64;
    let p2 = 0x60_2000u64;
    mem.write_u64_le(s_root, pte_ptr(s_l1)).expect("r");
    mem.write_u64_le(s_l1, pte_ptr(s_l0)).expect("l1");
    mem.write_u64_le(s_l0, pte_leaf(p0, PTE_R | PTE_W | PTE_A | PTE_D))
        .expect("p0");
    // p1 is read-only; p2 is rw (for bounded IOTLB eviction test).
    mem.write_u64_le(s_l0 + 8, pte_leaf(p1, PTE_R | PTE_A))
        .expect("p1");
    mem.write_u64_le(s_l0 + 16, pte_leaf(p2, PTE_R | PTE_W | PTE_A | PTE_D))
        .expect("p2");

    let dc = RiscvDeviceContext::new(
        RiscvIommu::encode_iosatp(RiscvS1Mode::Sv39, s_root >> 12),
        0,
        3,
        false,
        false,
    );
    write_dc(&mut mem, ddt, 1, &dc);
    let mut iommu = RiscvIommu::new("dma").with_capacities(2, 2, 4);
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl1, ddt >> 12));

    // Pre-fill p0 with sentinel; cross-page write into [0xffe, 0x1002) must fault on p1 (RO)
    // and leave p0 completely untouched!
    mem.write_phys(p0 + 0xffe, &[0xaa, 0xbb]).expect("seed");
    let err = iommu
        .dma_write(1, 0xffe, &mut mem, &[0x11, 0x22, 0x33, 0x44])
        .unwrap_err();
    assert_eq!(err.kind, RiscvIommuFaultKind::Stage1PermissionFault);
    let mut check = [0u8; 2];
    mem.read_phys(p0 + 0xffe, &mut check).expect("chk");
    assert_eq!(check, [0xaa, 0xbb]);

    // Same for cross-page read spanning into unmapped page 3 (0x3000): buf stays untouched.
    mem.write_phys(p2 + 0xffe, &[0xde, 0xad]).expect("seed2");
    let mut rbuf = [0x99u8; 4];
    let err = iommu.dma_read(1, 0x2ffe, &mut mem, &mut rbuf).unwrap_err();
    assert_eq!(err.kind, RiscvIommuFaultKind::Stage1TranslationFault);
    assert_eq!(rbuf, [0x99; 4]);

    // Bounded IOTLB cap = 2; translating 3 distinct pages keeps len == 2.
    assert_eq!(iommu.iotlb_capacity(), 2);
    let _t0 = iommu
        .translate(1, 0x0000, AccessKind::Read, &mut mem)
        .expect("t0");
    let _t1 = iommu
        .translate(1, 0x1000, AccessKind::Read, &mut mem)
        .expect("t1");
    let _t2 = iommu
        .translate(1, 0x2000, AccessKind::Read, &mut mem)
        .expect("t2");
    assert_eq!(iommu.iotlb_len(), 2);
    assert!(iommu.iotlb_hits() > 0 || iommu.iotlb_misses() >= 3);

    // IOTINVAL.VMA targeted invalidation by IOVA + PSCID.
    let evicted = iommu.execute_command(RiscvIommuCommand::IotinvalVma {
        iova: Some(0x2000),
        pscid: Some(3),
        gscid: None,
    });
    assert_eq!(evicted, 1);
    assert_eq!(iommu.iotlb_len(), 1);
    assert_eq!(iommu.ddtc_len(), 1);
    assert_eq!(
        iommu.execute_command(RiscvIommuCommand::IodirInvalDdt { device_id: Some(1) }),
        1
    );
    assert_eq!(iommu.ddtc_len(), 0);

    // Deterministic snapshot/restore round-trip + trailing-byte rejection.
    let snap_a = iommu.snapshot().expect("snap_a");
    let snap_b = iommu.snapshot().expect("snap_b");
    assert_eq!(snap_a, snap_b);
    let mut restored = RiscvIommu::new("other");
    restored.restore(&snap_a).expect("restore");
    assert_eq!(restored, iommu);
    let mut bad = snap_a.clone();
    bad.push(0x00);
    assert!(restored.restore(&bad).is_err());

    // MMIO read/write (capabilities, ddtp, RW1C ipsr) + board attach helper.
    let txn = BusTxn::cpu(
        ChipId(0),
        0,
        8,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    let mut cap_bytes = [0u8; 8];
    iommu.read(0x0000, &txn, &mut cap_bytes).expect("cap");
    assert_eq!(u64::from_le_bytes(cap_bytes) & 0xff, 0x10);
    // 32-bit high-half MMIO reads/writes (`icvec`, `ddtp`, `capabilities`).
    let mut cap_hi = [0u8; 4];
    iommu.read(0x0004, &txn, &mut cap_hi).expect("cap hi");
    assert_eq!(u32::from_le_bytes(cap_hi), 0);
    iommu
        .write(0x004c, &txn, &0x1234_5678u32.to_le_bytes())
        .expect("icvec hi w");
    let mut icvec_hi = [0u8; 4];
    iommu.read(0x004c, &txn, &mut icvec_hi).expect("icvec hi r");
    assert_eq!(u32::from_le_bytes(icvec_hi), 0x1234_5678);
    iommu
        .write(0x0014, &txn, &1u32.to_le_bytes())
        .expect("ddtp hi w");
    let mut ddtp_hi = [0u8; 4];
    iommu.read(0x0014, &txn, &mut ddtp_hi).expect("ddtp hi r");
    assert_eq!(u32::from_le_bytes(ddtp_hi), 1);
    // Reserved iohgatp[59:58] rejected; Bare G-stage with non-zero GSCID normalizes IOTLB gscid=0.
    let mut bad_g = RiscvDeviceContext::new_bare();
    bad_g.iohgatp = 1u64 << 58;
    write_dc(&mut mem, ddt, 9, &bad_g);
    iommu.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl1, ddt >> 12));
    assert_eq!(
        iommu
            .translate(9, 0, AccessKind::Read, &mut mem)
            .unwrap_err()
            .kind,
        RiscvIommuFaultKind::DdtEntryMisconfigured
    );
    let mut bare_g_junk = RiscvDeviceContext::new(
        RiscvIommu::encode_iosatp(RiscvS1Mode::Sv39, s_root >> 12),
        0,
        4,
        false,
        false,
    );
    bare_g_junk.iohgatp = 5u64 << 44;
    write_dc(&mut mem, ddt, 10, &bare_g_junk);
    let _tb = iommu
        .translate(10, 0, AccessKind::Read, &mut mem)
        .expect("tb");
    assert!(
        iommu.execute_command(RiscvIommuCommand::IotinvalVma {
            iova: Some(0),
            pscid: Some(4),
            gscid: Some(0),
        }) >= 1
    );
    let _faults = iommu.take_faults();
    assert!(iommu.faults().is_empty());
    assert_eq!(iommu.pending_irq(), None);
}

#[test]
fn attach_helper_mounts_riscv_iommu() {
    let mut m =
        riscv64_virt_with_ram(std::sync::Arc::new(StubDec::new()), 0x10_0000).expect("machine");
    attach_riscv_iommu(&mut m, ChipId(0), "rvi-v1", 0x0310_0000).expect("attach");
    let dev = m
        .chip(ChipId(0))
        .expect("c0")
        .bus()
        .device_as::<RiscvIommu>(0x0310_0000)
        .expect("mounted");
    assert_eq!(dev.ddt_mode(), Some(RiscvDdtMode::Off));
}

struct StubDec(gndli_sleigh::IsaInfo);
impl StubDec {
    fn new() -> Self {
        use gndli_core::{AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
        use gndli_sleigh::{ContextState, IsaInfo, RegisterDef, RegisterMap, SpaceDef};
        let ram = AddressSpaceId(0);
        let reg = AddressSpaceId(1);
        let cst = AddressSpaceId(2);
        Self(IsaInfo {
            language_id: "stub:rv64".into(),
            arch: ArchId::Riscv64,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: ram,
                    name: "ram".into(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: true,
                },
                SpaceDef {
                    id: reg,
                    name: "register".into(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: cst,
                    name: "const".into(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
            ],
            default_space: ram,
            const_space: cst,
            register_space: reg,
            unique_space: reg,
            registers: RegisterMap::new(
                reg,
                vec![RegisterDef {
                    name: "pc".into(),
                    offset: 0,
                    size: 8,
                }],
            ),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: Some("pc".into()),
            stack_pointer: None,
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        })
    }
}
impl gndli_sleigh::Decoder for StubDec {
    fn isa_info(&self) -> &gndli_sleigh::IsaInfo {
        &self.0
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x55; 32]
    }
    fn decode(
        &self,
        addr: gndli_core::Address,
        _bytes: &[u8],
        ctx: gndli_sleigh::ContextState,
    ) -> Result<gndli_sleigh::DecodedInst, gndli_sleigh::SleighError> {
        Ok(gndli_sleigh::DecodedInst {
            addr,
            len: 4,
            mnemonic: "nop".into(),
            operands_text: String::new(),
            ops: Vec::new(),
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}
