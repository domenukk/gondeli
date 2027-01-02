// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end integration tests for Wave 21 deliverables:
//! Intel VMX & 4-level EPT, ARM GICv3 ITS & LPI + PCIe MSI doorbell, `virtio-vsock`,
//! `virtio-9p` (`Mem9pFs` & symlink-jailed `HostDir9pFs`), USB xHCI, and SLiRP/TAP networking.

#![forbid(unsafe_code)]

use std::net::{TcpListener, UdpSocket};

use gndli_system::mmu::x86_paging::{PTE_P, PTE_U, PTE_W};
use gndli_system::periph::virtio::*;
use gndli_system::time::ChipId;
use gndli_system::*;

fn cpu_txn() -> BusTxn {
    BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        0,
    )
}
fn w32(d: &mut dyn Peripheral, o: u64, v: u32) {
    d.write(o, &cpu_txn(), &v.to_le_bytes()).unwrap();
}
fn w64(d: &mut dyn Peripheral, o: u64, v: u64) {
    d.write(o, &cpu_txn(), &v.to_le_bytes()).unwrap();
}
fn r32(d: &mut dyn Peripheral, o: u64) -> u32 {
    let mut b = [0u8; 4];
    d.read(o, &cpu_txn(), &mut b).unwrap();
    u32::from_le_bytes(b)
}
fn setup_vq(m: &mut VirtioMmio, q: u32, base: u64, sz: u32) {
    let (desc, avail, used) = (base, base + 0x1000, base + 0x2000);
    w32(m, VIRTIO_MMIO_REG_QUEUE_SEL, q);
    w32(m, VIRTIO_MMIO_REG_QUEUE_NUM, sz);
    w32(m, VIRTIO_MMIO_REG_QUEUE_DESC_LOW, desc as u32);
    w32(m, VIRTIO_MMIO_REG_QUEUE_DESC_HIGH, (desc >> 32) as u32);
    w32(m, VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, avail as u32);
    w32(m, VIRTIO_MMIO_REG_QUEUE_DRIVER_HIGH, (avail >> 32) as u32);
    w32(m, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, used as u32);
    w32(m, VIRTIO_MMIO_REG_QUEUE_DEVICE_HIGH, (used >> 32) as u32);
    w32(m, VIRTIO_MMIO_REG_QUEUE_READY, 1);
}
fn put_desc(mem: &mut SparsePhysMem, base: u64, i: u16, addr: u64, len: u32, fl: u16, next: u16) {
    let p = base + u64::from(i) * 16;
    mem.write_slice(p, &addr.to_le_bytes());
    mem.write_slice(p + 8, &len.to_le_bytes());
    mem.write_slice(p + 12, &fl.to_le_bytes());
    mem.write_slice(p + 14, &next.to_le_bytes());
}
fn put_rx(mem: &mut SparsePhysMem, base: u64, i: u16, addr: u64, len: u32) {
    put_desc(mem, base, i, addr, len, VRING_DESC_F_WRITE, 0);
}
fn push_avail(mem: &mut SparsePhysMem, base: u64, sz: u16, idx: u16, head: u16) {
    mem.write_slice(base + 4 + u64::from(idx % sz) * 2, &head.to_le_bytes());
    mem.write_slice(base + 2, &idx.wrapping_add(1).to_le_bytes());
}
fn used_entry(mem: &mut SparsePhysMem, base: u64, sz: u16, idx: u16) -> (u32, u32) {
    let mut b = [0u8; 8];
    mem.read_phys(base + 4 + u64::from(idx % sz) * 8, &mut b)
        .unwrap();
    let h = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let l = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    (h, l)
}
fn map_ept(mem: &mut SparsePhysMem, pts: [u64; 4], gpa: u64, hpa: u64, perms: u64) {
    let rwx = EPT_READ | EPT_WRITE | EPT_EXEC;
    mem.set_u64_le(pts[0] + ((gpa >> 39) & 0x1ff) * 8, pts[1] | rwx);
    mem.set_u64_le(pts[1] + ((gpa >> 30) & 0x1ff) * 8, pts[2] | rwx);
    mem.set_u64_le(pts[2] + ((gpa >> 21) & 0x1ff) * 8, pts[3] | rwx);
    let leaf = (hpa & !0xfff) | perms | (6 << 3);
    mem.set_u64_le(pts[3] + ((gpa >> 12) & 0x1ff) * 8, leaf);
}
fn assert_vmx_err<T: core::fmt::Debug>(r: Result<T, VmxError>, exp: u32) {
    match r.unwrap_err() {
        VmxError::VmFailValid { code, .. } => assert_eq!(code, exp),
        other => panic!("expected VmFailValid({exp}), got {other:?}"),
    }
}
fn rd_bytes<const N: usize>(mem: &mut SparsePhysMem, pa: u64) -> [u8; N] {
    let mut b = [0u8; N];
    mem.read_phys(pa, &mut b).unwrap();
    b
}
fn run_its(
    its: &mut GicV3Its,
    mem: &mut SparsePhysMem,
    base: u64,
    off: u64,
    cmds: &[ItsCommand],
) -> usize {
    for (i, c) in cmds.iter().enumerate() {
        mem.write_slice(base + off + (i as u64) * 32, &c.to_bytes());
    }
    w64(its, GITS_CWRITER, off + (cmds.len() as u64) * 32);
    its.process_commands(mem).unwrap()
}
fn xreq(vaddr: u64, kind: AccessKind, priv_level: u8) -> TranslateRequest {
    TranslateRequest {
        vaddr,
        kind,
        priv_level,
        security: SecurityState::NonSecure,
    }
}

#[test]
fn vmx_ept_4k_2m_1g_ad_bits_misconfig_and_invept() {
    let mut mem = SparsePhysMem::new();
    let a = [0x1_0000, 0x1_1000, 0x1_2000, 0x1_3000];
    let b = [0x2_0000, 0x2_1000, 0x2_2000, 0x2_3000];
    let rwx = EPT_READ | EPT_WRITE | EPT_EXEC;
    map_ept(&mut mem, a, 0x2000, 0x8_0000, rwx);
    mem.set_u64_le(a[2] + 8, 0x40_0000 | rwx | EPT_LARGE_PAGE | (6 << 3));
    mem.set_u64_le(a[1] + 8, 0x8000_0000 | rwx | EPT_LARGE_PAGE | (6 << 3));
    map_ept(&mut mem, b, 0x2000, 0x9_0000, rwx);

    let eptp_a = EptTranslator::make_eptp(a[0], true);
    let eptp_b = EptTranslator::make_eptp(b[0], false);
    let mut ept = EptTranslator::new(eptp_a);

    let tr = |e: &mut EptTranslator, m: &mut SparsePhysMem, va, k| {
        e.translate(xreq(va, k, 0), m).unwrap()
    };
    let r4k = tr(&mut ept, &mut mem, 0x2123, AccessKind::Read);
    assert_eq!((r4k.paddr, r4k.page_size), (0x8_0123, 4096));
    assert_ne!(mem.read_u64_le(a[0]).unwrap() & EPT_ACCESSED, 0);
    assert_ne!(mem.read_u64_le(a[3] + 16).unwrap() & EPT_ACCESSED, 0);
    assert_eq!(mem.read_u64_le(a[3] + 16).unwrap() & EPT_DIRTY, 0);
    assert_eq!(
        tr(&mut ept, &mut mem, 0x2123, AccessKind::Write).paddr,
        0x8_0123
    );
    assert_ne!(mem.read_u64_le(a[3] + 16).unwrap() & EPT_DIRTY, 0);

    let r2m = tr(&mut ept, &mut mem, 0x20_0456, AccessKind::Read);
    assert_eq!((r2m.paddr, r2m.page_size), (0x40_0456, 2 * 1024 * 1024));
    let r1g = tr(&mut ept, &mut mem, 0x4000_0789, AccessKind::Read);
    assert_eq!(
        (r1g.paddr, r1g.page_size),
        (0x8000_0789, 1024 * 1024 * 1024)
    );

    ept.set_eptp(eptp_b);
    let pb = tr(&mut ept, &mut mem, 0x2123, AccessKind::Read).paddr;
    assert_eq!((pb, ept.tlb_len()), (0x9_0123, 4));
    ept.invept(InveptType::SingleContext, eptp_a);
    assert_eq!(ept.tlb_len(), 1);
    ept.invept(InveptType::AllContext, 0);
    assert_eq!(ept.tlb_len(), 0);

    mem.set_u64_le(a[3] + 24, 0x8_1000 | EPT_WRITE | (6 << 3));
    ept.set_eptp(eptp_a);
    let mis = ept
        .translate(xreq(0x3000, AccessKind::Read, 0), &mut mem)
        .unwrap_err();
    assert_eq!(mis.kind, TranslationFaultKind::ReservedBit);

    // Audit #3a: toggling EPTP[6] 0 -> 1 on same PML4 without INVEPT sets A on PML4E & PTE.
    ept.set_eptp(eptp_b);
    assert_eq!(
        tr(&mut ept, &mut mem, 0x2000, AccessKind::Read).paddr,
        0x9_0000
    );
    assert_eq!(mem.read_u64_le(b[0]).unwrap() & EPT_ACCESSED, 0);
    ept.set_eptp(EptTranslator::make_eptp(b[0], true));
    assert_eq!(
        tr(&mut ept, &mut mem, 0x2000, AccessKind::Read).paddr,
        0x9_0000
    );
    assert_ne!(mem.read_u64_le(b[0]).unwrap() & EPT_ACCESSED, 0);
    assert_ne!(mem.read_u64_le(b[3] + 16).unwrap() & EPT_ACCESSED, 0);
}

#[test]
fn vmx_vmcs_roundtrip_two_stage_ept_violation_and_snapshot() {
    let mut mem = SparsePhysMem::new();
    let (vmxon_pa, vmcs_pa) = (0x10_0000, 0x10_1000);
    mem.write_slice(vmxon_pa, &DEFAULT_VMCS_REVISION_ID.to_le_bytes());
    mem.write_slice(vmcs_pa, &DEFAULT_VMCS_REVISION_ID.to_le_bytes());

    let ept_pts = [0x30_0000, 0x30_1000, 0x30_2000, 0x30_3000];
    let rwx = EPT_READ | EPT_WRITE | EPT_EXEC;
    for i in 0u64..4 {
        map_ept(
            &mut mem,
            ept_pts,
            0x1_0000 + i * 0x1000,
            0x20_0000 + i * 0x1000,
            rwx,
        );
    }
    map_ept(&mut mem, ept_pts, 0x5_0000, 0x50_0000, EPT_READ | EPT_EXEC);
    mem.set_u64_le(0x20_0000, 0x1_1000 | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(0x20_1000, 0x1_2000 | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(0x20_2000, 0x1_3000 | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(0x20_3000 + 4 * 8, 0x5_0000 | PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(0x20_3000 + 6 * 8, 0x6_0000 | PTE_P | PTE_W | PTE_U);

    let mut vmx = VmxState::new();
    vmx.vmxon(vmxon_pa, &mut mem).unwrap();
    vmx.vmclear(vmcs_pa, &mut mem).unwrap();
    vmx.vmptrld(vmcs_pa, &mut mem).unwrap();
    assert_eq!(vmx.vmptrst().unwrap(), vmcs_pa);
    assert_vmx_err(vmx.vmwrite(VMCS_EXIT_REASON, 1), VMX_ERR_VMWRITE_RO_FIELD);
    assert_eq!(
        vmx.vmread(VMCS_VM_INSTRUCTION_ERROR).unwrap(),
        u64::from(VMX_ERR_VMWRITE_RO_FIELD)
    );
    assert_vmx_err(vmx.vmread(0x9999), VMX_ERR_UNSUPPORTED_VMCS_FIELD);
    assert_vmx_err(vmx.vmresume(), VMX_ERR_VMRESUME_NON_LAUNCHED);

    let eptp = EptTranslator::make_eptp(ept_pts[0], true);
    let ctl2 = u64::from(PROC2_CTL_ENABLE_EPT | PROC2_CTL_ENABLE_VPID);
    let fields = [
        (VMCS_PRIMARY_PROC_CTLS, u64::from(PROC_CTL_SECONDARY_CTLS)),
        (VMCS_SECONDARY_PROC_CTLS, ctl2),
        (VMCS_VPID, 7),
        (VMCS_EPTP, eptp),
        (VMCS_GUEST_CR3, 0x1_0000),
        (VMCS_GUEST_RIP, 0x4000),
        (VMCS_HOST_RIP, 0xffff_8000_0000_1000),
    ];
    for (f, v) in fields {
        vmx.vmwrite(f, v).unwrap();
    }
    vmx.vmlaunch().unwrap();
    assert_eq!(
        vmx.translate(xreq(0x4042, AccessKind::Read, 1), &mut mem)
            .unwrap()
            .paddr,
        0x50_0042
    );

    let e1 = vmx
        .translate_detailed(xreq(0x4042, AccessKind::Write, 1), &mut mem)
        .unwrap_err();
    assert_eq!((e1.ipa, vmx.in_guest), (Some(0x5_0042), false));
    assert_eq!(
        vmx.vmread(VMCS_EXIT_REASON).unwrap(),
        u64::from(VMX_EXIT_EPT_VIOLATION)
    );
    let expected_qual = EPT_QUAL_WRITE
        | EPT_QUAL_EFF_READ
        | EPT_QUAL_EFF_EXEC
        | EPT_QUAL_GLA_VALID
        | EPT_QUAL_FINAL_TRANSLATION;
    let qual = vmx.vmread(VMCS_EXIT_QUALIFICATION).unwrap();
    assert_eq!((qual, qual & EPT_QUAL_EFF_WRITE), (expected_qual, 0));
    assert_eq!(vmx.vmread(VMCS_GUEST_PHYSICAL_ADDRESS).unwrap(), 0x5_0042);
    assert_eq!(vmx.vmread(VMCS_GUEST_LINEAR_ADDRESS).unwrap(), 0x4042);
    assert_vmx_err(vmx.vmlaunch(), VMX_ERR_VMLAUNCH_NON_CLEAR);

    map_ept(&mut mem, ept_pts, 0x6_0000, 0x60_0000, EPT_WRITE);
    vmx.invept(InveptType::SingleContext, eptp).unwrap();
    vmx.invvpid(InvvpidType::IndividualAddress, 7, 0x6000)
        .unwrap();
    vmx.vmresume().unwrap();
    let e2 = vmx
        .translate(xreq(0x6000, AccessKind::Read, 1), &mut mem)
        .unwrap_err();
    assert_eq!(e2.kind, TranslationFaultKind::ReservedBit);
    assert_eq!(
        vmx.vmread(VMCS_EXIT_REASON).unwrap(),
        u64::from(VMX_EXIT_EPT_MISCONFIG)
    );

    mem.set_u64_le(ept_pts[3] + 0x13 * 8, 0);
    vmx.invept(InveptType::AllContext, 0).unwrap();
    vmx.invvpid(InvvpidType::SingleContext, 7, 0).unwrap();
    vmx.vmresume().unwrap();
    let e3 = vmx
        .translate_detailed(xreq(0x4000, AccessKind::Read, 1), &mut mem)
        .unwrap_err();
    let s1q = vmx.vmread(VMCS_EXIT_QUALIFICATION).unwrap();
    assert!(
        e3.ipa.is_some() && (s1q & EPT_QUAL_FINAL_TRANSLATION) == 0 && (s1q & EPT_QUAL_READ) != 0
    );

    let snap = vmx.snapshot_bytes().unwrap();
    let mut r = VmxState::new();
    r.restore_bytes(&snap).unwrap();
    assert_eq!(r.vmptrst().unwrap(), vmcs_pa);
    assert_eq!(r.vmread(VMCS_GUEST_RIP).unwrap(), 0x4000);
    assert_eq!(r.vmread(VMCS_HOST_RIP).unwrap(), 0xffff_8000_0000_1000);

    // Audit #3b/#3c: Stage-1 disabled clears GLA_VALID & FINAL_TRANSLATION; INVEPT uses max_phys_bits.
    r.vmwrite(VMCS_GUEST_CR0, 0).unwrap();
    r.vmresume().unwrap();
    assert!(
        r.translate_detailed(xreq(0x5_0000, AccessKind::Write, 0), &mut mem)
            .is_err()
    );
    let uq = r.vmread(VMCS_EXIT_QUALIFICATION).unwrap();
    assert_eq!(uq & (EPT_QUAL_GLA_VALID | EPT_QUAL_FINAL_TRANSLATION), 0);
    r.inner.stage2.max_phys_bits = 39;
    let hi_eptp = EptTranslator::make_eptp(1u64 << 40, false);
    assert_vmx_err(
        r.invept(InveptType::SingleContext, hi_eptp),
        VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND,
    );
    r.vmxoff().unwrap();
    assert!(!r.vmx_enabled);
}

#[test]
fn gicv3_its_commands_lpi_delivery_and_pci_msi_doorbell() {
    let mut mem = SparsePhysMem::new();
    let mut gic = GicV3::new("gic0");
    let mut redist = gic.redistributor();
    let mut its = GicV3Its::new("its0");
    let rd_base = 0x080a_0000u64;
    its.attach_redistributor(rd_base, gic.clone()).unwrap();

    let (prop_pa, pend_pa, cmdq_pa) = (0x10_0000, 0x11_0000, 0x20_0000);
    w64(&mut redist, 0x0070, prop_pa);
    w64(&mut redist, 0x0078, pend_pa);
    w32(&mut redist, 0x0000, GICR_CTLR_ENABLE_LPIS);
    mem.write_slice(prop_pa, &[0x40 | 1, 0x60 | 1]);
    w64(&mut its, GITS_CBASER, GITS_BASER_VALID | cmdq_pa);
    w32(&mut its, GITS_CTLR, GITS_CTLR_ENABLED);

    let bdf = PciBdf::new(0, 2, 0);
    let (device_id, rd_base, icid, valid) = (u32::from(bdf.to_u16()), rd_base >> 16, 1u16, true);
    let cmds = [
        ItsCommand::Mapd {
            device_id,
            size: 13,
            itt_addr: 0x22_0000,
            valid,
        },
        ItsCommand::Mapc {
            icid,
            rd_base,
            valid,
        },
        ItsCommand::Mapti {
            device_id,
            event_id: 0,
            pintid: 8192,
            icid,
        },
        ItsCommand::Mapi {
            device_id,
            event_id: 8193,
            icid,
        },
        ItsCommand::Inv {
            device_id,
            event_id: 0,
        },
        ItsCommand::Invall { icid },
        ItsCommand::Sync { rd_base },
    ];
    assert_eq!(run_its(&mut its, &mut mem, cmdq_pa, 0, &cmds), cmds.len());
    assert_ne!(r32(&mut its, GITS_CTLR) & GITS_CTLR_QUIESCENT, 0);
    assert_eq!(its.sync_count().unwrap(), 1);

    let dma = BusTxn::dma(ChipId(0), device_id, 0, 4, true, SecurityState::NonSecure);
    its.write(GITS_TRANSLATER, &dma, &0u32.to_le_bytes())
        .unwrap();
    assert_eq!(
        (gic.iar(None).unwrap(), gic.running_priority().unwrap()),
        (8192, 0x40)
    );
    gic.eoir(8192).unwrap();

    let doorbell = 0x0808_0000 + GITS_TRANSLATER;
    let mut pci = PciBus::new("pci0", 1);
    let mut dev = PciDevice::new(0x1af4, 0x1041);
    dev.configure_msi_capability(0x50, doorbell, 8193, true)
        .unwrap();
    pci.add_device(bdf, dev).unwrap();
    pci.attach_its_doorbell(doorbell, its.clone());
    assert!(pci.trigger_device_msi(bdf, 0x50).unwrap());
    assert_eq!(gic.iar(None).unwrap(), 8193);
    gic.eoir(8193).unwrap();

    let more = [
        ItsCommand::Int {
            device_id,
            event_id: 0,
        },
        ItsCommand::Clear {
            device_id,
            event_id: 0,
        },
        ItsCommand::Discard {
            device_id,
            event_id: 0,
        },
    ];
    assert_eq!(
        run_its(&mut its, &mut mem, cmdq_pa, (cmds.len() as u64) * 32, &more),
        3
    );
    assert_eq!(gic.iar(None).unwrap(), GICV3_SPURIOUS_IRQ);
    assert_eq!(its.translate_msi_direct(device_id, 0).unwrap(), None);

    let (is, gs) = (its.snapshot().unwrap(), gic.snapshot().unwrap());
    its.reset().unwrap();
    gic.reset().unwrap();
    its.restore(&is).unwrap();
    gic.restore(&gs).unwrap();
    assert_eq!(
        its.translate_msi_direct(device_id, 8193).unwrap(),
        Some(8193)
    );
    assert_eq!(gic.iar(None).unwrap(), 8193);
    gic.eoir(8193).unwrap();

    // Audit #4: nested LPI preemptions without EOI keep active_stack bounded & restorable.
    for k in 0u32..60 {
        let id = 8200 + k;
        gic.set_lpi_config(id, ((248 - 4 * k) as u8) | 1).unwrap();
        gic.set_lpi_pending(id).unwrap();
        assert_eq!(gic.iar(None).unwrap(), id);
    }
    let gs2 = gic.snapshot().unwrap();
    gic.restore(&gs2).unwrap();
}

fn vsock_pkt(p: (u32, u32), op: u16, fl: u32, cr: (u32, u32), data: &[u8]) -> VirtioVsockPacket {
    VirtioVsockPacket {
        hdr: VirtioVsockHdr {
            src_cid: 3,
            dst_cid: VSOCK_CID_HOST,
            src_port: p.0,
            dst_port: p.1,
            len: data.len() as u32,
            kind: VIRTIO_VSOCK_TYPE_STREAM,
            op,
            flags: fl,
            buf_alloc: cr.0,
            fwd_cnt: cr.1,
        },
        payload: data.to_vec(),
    }
}

struct VsockHarness {
    mmio: VirtioMmio,
    mem: SparsePhysMem,
    tx_idx: u16,
}

impl VsockHarness {
    fn new(name: &str, irq: Option<u32>, be: Box<dyn VsockHostBackend>, rx_cnt: u16) -> Self {
        let mut mmio = VirtioMmio::new(name, irq, Box::new(VirtioVsock::with_backend(3, be)));
        let mut mem = SparsePhysMem::new();
        for (q, b) in [(0, 0x1_0000), (1, 0x2_0000), (2, 0x3_0000)] {
            setup_vq(&mut mmio, q, b, 16);
        }
        for i in 0..rx_cnt {
            put_rx(&mut mem, 0x1_0000, i, 0x4_0000 + u64::from(i) * 256, 256);
            push_avail(&mut mem, 0x1_1000, 16, i, i);
        }
        put_rx(&mut mem, 0x3_0000, 0, 0x5_0000, 16);
        push_avail(&mut mem, 0x3_1000, 16, 0, 0);
        Self {
            mmio,
            mem,
            tx_idx: 0,
        }
    }
    fn send(&mut self, pkt: VirtioVsockPacket) {
        let (w, pa) = (pkt.encode(), 0x6_0000 + u64::from(self.tx_idx) * 256);
        self.mem.write_slice(pa, &w);
        put_desc(
            &mut self.mem,
            0x2_0000,
            self.tx_idx,
            pa,
            w.len() as u32,
            0,
            0,
        );
        push_avail(&mut self.mem, 0x2_1000, 16, self.tx_idx, self.tx_idx);
        self.tx_idx += 1;
        w32(&mut self.mmio, VIRTIO_MMIO_REG_QUEUE_NOTIFY, 1);
        w32(&mut self.mmio, VIRTIO_MMIO_REG_QUEUE_NOTIFY, 0);
        assert!(self.mmio.process_pending(&mut self.mem).unwrap() >= 1);
    }
    fn read_rx(&mut self, u_idx: u16) -> VirtioVsockPacket {
        let (h, l) = used_entry(&mut self.mem, 0x1_2000, 16, u_idx);
        let mut b = vec![0u8; l as usize];
        self.mem
            .read_phys(0x4_0000 + u64::from(h) * 256, &mut b)
            .unwrap();
        VirtioVsockPacket::decode(&b).unwrap()
    }
}

#[test]
fn virtio_vsock_stream_credit_event_host_tcp_and_snapshot() {
    let mut be = LoopbackVsockBackend::new();
    be.register_service(1234, LoopbackVsockService::Echo);
    let mut h = VsockHarness::new("vsock0", Some(40), Box::new(be), 8);
    assert_eq!(
        r32(&mut h.mmio, VIRTIO_MMIO_REG_DEVICE_ID),
        VIRTIO_DEV_VSOCK
    );
    let mut cid = [0u8; 8];
    h.mmio
        .read(VIRTIO_MMIO_REG_CONFIG_BASE, &cpu_txn(), &mut cid)
        .unwrap();
    assert_eq!(u64::from_le_bytes(cid), 3);

    h.send(vsock_pkt(
        (5000, 1234),
        VIRTIO_VSOCK_OP_REQUEST,
        0,
        (4, 0),
        &[],
    ));
    assert_eq!(h.read_rx(0).hdr.op, VIRTIO_VSOCK_OP_RESPONSE);
    h.send(vsock_pkt(
        (5000, 1234),
        VIRTIO_VSOCK_OP_RW,
        0,
        (4, 0),
        b"hello!!!",
    ));
    assert_eq!(h.read_rx(1).payload, b"hell");
    h.send(vsock_pkt(
        (5000, 1234),
        VIRTIO_VSOCK_OP_CREDIT_UPDATE,
        0,
        (64, 4),
        &[],
    ));
    assert_eq!(h.read_rx(2).payload, b"o!!!");
    h.send(vsock_pkt(
        (5000, 1234),
        VIRTIO_VSOCK_OP_CREDIT_REQUEST,
        0,
        (64, 8),
        &[],
    ));
    let cu = h.read_rx(3);
    assert_eq!(
        (cu.hdr.op, cu.hdr.fwd_cnt),
        (VIRTIO_VSOCK_OP_CREDIT_UPDATE, 8)
    );

    h.mmio
        .device_as_mut::<VirtioVsock>()
        .unwrap()
        .push_transport_reset();
    let snap = h.mmio.snapshot().unwrap();
    h.mmio.process_queue(VSOCK_QUEUE_EVENT, &mut h.mem).unwrap();
    let mut ev_raw = [0u8; 4];
    h.mem.read_phys(0x5_0000, &mut ev_raw).unwrap();
    assert_eq!(
        u32::from_le_bytes(ev_raw),
        VIRTIO_VSOCK_EVENT_TRANSPORT_RESET
    );

    let shut = VIRTIO_VSOCK_SHUTDOWN_RCV | VIRTIO_VSOCK_SHUTDOWN_SEND;
    h.send(vsock_pkt(
        (5000, 1234),
        VIRTIO_VSOCK_OP_SHUTDOWN,
        shut,
        (64, 8),
        &[],
    ));
    assert_eq!(h.read_rx(4).hdr.op, VIRTIO_VSOCK_OP_RST);
    assert_eq!(
        h.mmio
            .device_as::<VirtioVsock>()
            .unwrap()
            .connection_count(),
        0
    );
    h.mmio.restore(&snap).unwrap();
    assert_eq!(
        h.mmio
            .device_as::<VirtioVsock>()
            .unwrap()
            .connection_count(),
        1
    );

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = std::thread::spawn(move || {
        use std::io::{Read, Write};
        let (mut s, _) = listener.accept().unwrap();
        let mut buf = [0u8; 16];
        let n = s.read(&mut buf).unwrap();
        s.write_all(&buf[..n]).unwrap();
    });
    let mut fwd = HostSocketVsockBackend::new();
    fwd.register_tcp(8080, addr);
    let mut fh = VsockHarness::new("vsock-tcp", None, Box::new(fwd), 4);
    fh.send(vsock_pkt(
        (9000, 8080),
        VIRTIO_VSOCK_OP_REQUEST,
        0,
        (4096, 0),
        &[],
    ));
    fh.send(vsock_pkt(
        (9000, 8080),
        VIRTIO_VSOCK_OP_RW,
        0,
        (4096, 0),
        b"ping",
    ));
    srv.join().unwrap();
    for _ in 0..50 {
        if fh.mmio.device_as_mut::<VirtioVsock>().unwrap().poll_host() > 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(fh.mmio.process_queue(0, &mut fh.mem).unwrap() >= 1);
    assert_eq!(fh.read_rx(1).payload, b"ping");
    assert_eq!(VIRTIO_VSOCK_HDR_LEN, 44);
}

fn p9_msg(op: u8, tag: u16, body: &[u8]) -> Vec<u8> {
    let mut o = Vec::with_capacity(7 + body.len());
    o.extend_from_slice(&((7 + body.len()) as u32).to_le_bytes());
    o.push(op);
    o.extend_from_slice(&tag.to_le_bytes());
    o.extend_from_slice(body);
    o
}
fn p9_s(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as u16).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
}
fn p9_walk(fid: u32, nfid: u32, names: &[&str]) -> Vec<u8> {
    let mut b = [fid.to_le_bytes(), nfid.to_le_bytes()].concat();
    b.extend_from_slice(&(names.len() as u16).to_le_bytes());
    for n in names {
        p9_s(&mut b, n);
    }
    b
}
fn p9_attach(fid: u32) -> Vec<u8> {
    let mut b = [fid.to_le_bytes(), u32::MAX.to_le_bytes()].concat();
    p9_s(&mut b, "root");
    p9_s(&mut b, "");
    b
}

struct P9Harness {
    mmio: VirtioMmio,
    mem: SparsePhysMem,
    idx: u16,
}

impl P9Harness {
    fn call_ok(&mut self, op: u8, tag: u16, body: &[u8]) -> Vec<u8> {
        let req = p9_msg(op, tag, body);
        self.mem.write_slice(0x2_0000, &req);
        put_desc(
            &mut self.mem,
            0x1_0000,
            0,
            0x2_0000,
            req.len() as u32,
            VRING_DESC_F_NEXT,
            1,
        );
        put_rx(&mut self.mem, 0x1_0000, 1, 0x3_0000, 4096);
        push_avail(&mut self.mem, 0x1_1000, 8, self.idx, 0);
        w32(&mut self.mmio, VIRTIO_MMIO_REG_QUEUE_NOTIFY, 0);
        assert_eq!(self.mmio.process_pending(&mut self.mem).unwrap(), 1);
        let (_, w) = used_entry(&mut self.mem, 0x1_2000, 8, self.idx);
        self.idx = self.idx.wrapping_add(1);
        let mut resp = vec![0u8; w as usize];
        self.mem.read_phys(0x3_0000, &mut resp).unwrap();
        assert_eq!(resp[4], p9_resp_type(op));
        resp
    }
}

fn p9_io_req(fid: u32, off: u64, cnt: u32) -> Vec<u8> {
    [
        fid.to_le_bytes().as_slice(),
        &off.to_le_bytes(),
        &cnt.to_le_bytes(),
    ]
    .concat()
}
fn p9_named(fid: u32, name: &str, tail: &[u32]) -> Vec<u8> {
    let mut b = fid.to_le_bytes().to_vec();
    p9_s(&mut b, name);
    for v in tail {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn virtio_9p_memfs_protocol_and_snapshot() {
    let mut fs = Mem9pFs::new(false);
    fs.add_file("hello.txt", b"initial").unwrap();
    let mut mmio = VirtioMmio::new(
        "9p0",
        Some(41),
        Box::new(Virtio9p::in_memory("hostshare", fs)),
    );
    assert_eq!(r32(&mut mmio, VIRTIO_MMIO_REG_DEVICE_ID), VIRTIO_DEV_9P);
    let mut cfg = [0u8; 16];
    mmio.read(VIRTIO_MMIO_REG_CONFIG_BASE, &cpu_txn(), &mut cfg)
        .unwrap();
    assert_eq!(
        &cfg[2..2 + u16::from_le_bytes([cfg[0], cfg[1]]) as usize],
        b"hostshare"
    );
    setup_vq(&mut mmio, 0, 0x1_0000, 8);
    let mut h = P9Harness {
        mmio,
        mem: SparsePhysMem::new(),
        idx: 0,
    };

    h.call_ok(P9_TVERSION, 1, &p9_named(8192, P9_VERSION_2000L, &[]));
    h.call_ok(P9_TATTACH, 2, &p9_attach(1));
    h.call_ok(P9_TSTATFS, 3, &1u32.to_le_bytes());
    h.call_ok(P9_TMKDIR, 4, &p9_named(1, "sub", &[0o755, 0]));
    h.call_ok(P9_TWALK, 5, &p9_walk(1, 2, &["sub"]));
    h.call_ok(P9_TLCREATE, 6, &p9_named(2, "note.txt", &[2, 0o644, 0]));
    h.call_ok(
        P9_TWRITE,
        7,
        &[p9_io_req(2, 0, 9).as_slice(), b"9p-works!"].concat(),
    );

    let rb = p9_io_req(2, 0, 64);
    assert_eq!(&h.call_ok(P9_TREAD, 8, &rb)[11..], b"9p-works!");
    let gb = [2u32.to_le_bytes().as_slice(), &0x7ffu64.to_le_bytes()].concat();
    let ga = h.call_ok(P9_TGETATTR, 9, &gb);
    assert_eq!(u64::from_le_bytes(ga[56..64].try_into().unwrap()), 9);
    assert!(
        h.call_ok(P9_TREADDIR, 10, &p9_io_req(1, 0, 512))
            .windows(9)
            .any(|w| w == b"hello.txt")
    );

    let (snap, saved_idx) = (h.mmio.snapshot().unwrap(), h.idx);
    h.call_ok(P9_TWALK, 11, &p9_walk(1, 3, &["sub"]));
    h.call_ok(P9_TUNLINKAT, 12, &p9_named(3, "note.txt", &[0]));
    h.call_ok(P9_TUNLINKAT, 13, &p9_named(1, "sub", &[P9_AT_REMOVEDIR]));
    h.call_ok(P9_TCLUNK, 14, &3u32.to_le_bytes());

    h.mmio.restore(&snap).unwrap();
    h.idx = saved_idx;
    h.mem.write_slice(0x1_1002, &saved_idx.to_le_bytes());
    assert_eq!(&h.call_ok(P9_TREAD, 15, &rb)[11..], b"9p-works!");
}

#[test]
fn virtio_9p_hostdir_symlink_escape_and_readonly_enforcement() {
    let base = std::env::temp_dir().join(format!("gndli_w21_9p_{}", std::process::id()));
    if base.exists() {
        std::fs::remove_dir_all(&base).unwrap();
    }
    let (share, outside) = (base.join("share"), base.join("outside_secret.txt"));
    std::fs::create_dir_all(&share).unwrap();
    std::fs::write(&outside, b"TOP_SECRET").unwrap();
    std::fs::write(share.join("ok.txt"), b"safe-data").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, share.join("escape_link")).unwrap();

    let mut dev = Virtio9p::host_dir("share", &share, false).unwrap();
    let ab = p9_attach(1);
    let ok = |d: &mut Virtio9p, op: u8, tag: u16, body: &[u8]| -> Vec<u8> {
        let r = d.handle_request(&p9_msg(op, tag, body));
        assert_eq!(r[4], p9_resp_type(op));
        r
    };
    let err_no = |d: &mut Virtio9p, op: u8, tag: u16, body: &[u8]| -> u32 {
        let r = d.handle_request(&p9_msg(op, tag, body));
        assert_eq!(r[4], P9_RLERROR);
        u32::from_le_bytes(r[7..11].try_into().unwrap())
    };
    let open_req = |f: u32, fl: u32| [f.to_le_bytes(), fl.to_le_bytes()].concat();
    ok(&mut dev, P9_TATTACH, 1, &ab);
    ok(&mut dev, P9_TWALK, 2, &p9_walk(1, 2, &["ok.txt"]));
    ok(&mut dev, P9_TLOPEN, 3, &open_req(2, P9_O_RDONLY));
    assert_eq!(
        &ok(&mut dev, P9_TREAD, 4, &p9_io_req(2, 0, 64))[11..],
        b"safe-data"
    );

    #[cfg(unix)]
    assert_eq!(
        err_no(&mut dev, P9_TWALK, 5, &p9_walk(1, 3, &["escape_link"])),
        P9_ELOOP
    );
    for (tag, names) in [(6, &[".."][..]), (7, &["../outside_secret.txt"][..])] {
        assert_eq!(
            err_no(&mut dev, P9_TWALK, tag, &p9_walk(1, 4, names)),
            P9_EACCES
        );
    }

    let mut ro = Virtio9p::new("ro", Box::new(HostDir9pFs::new(&share, true).unwrap()));
    ok(&mut ro, P9_TATTACH, 1, &ab);
    ok(&mut ro, P9_TWALK, 2, &p9_walk(1, 2, &["ok.txt"]));
    assert_eq!(
        err_no(&mut ro, P9_TLOPEN, 3, &open_req(2, P9_O_WRONLY)),
        P9_EROFS
    );

    // Audit #2: UTF-8 tag boundary, huge nwname rejection, sparse-file write cap, WRONLY file.
    let utf8_dev = Virtio9p::in_memory("🦀".repeat(100), Mem9pFs::new(false));
    assert!(utf8_dev.mount_tag().len() <= 256);
    let huge = [open_req(1, 9).as_slice(), &u16::MAX.to_le_bytes()].concat();
    assert_eq!(err_no(&mut dev, P9_TWALK, 8, &huge), P9_EINVAL);
    let bomb = [p9_io_req(2, u64::MAX - 4, 4).as_slice(), b"boom"].concat();
    assert_eq!(err_no(&mut dev, P9_TWRITE, 9, &bomb), P9_ENOSPC);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let wo = share.join("wo.txt");
        std::fs::write(&wo, b"").unwrap();
        std::fs::set_permissions(&wo, std::fs::Permissions::from_mode(0o200)).unwrap();
        ok(&mut dev, P9_TWALK, 10, &p9_walk(1, 5, &["wo.txt"]));
        ok(&mut dev, P9_TLOPEN, 11, &open_req(5, P9_O_WRONLY));
        std::fs::set_permissions(&wo, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    std::fs::remove_dir_all(&base).unwrap();
}

#[test]
fn usb_xhci_enumeration_descriptor_hid_and_bulk_transfers() {
    let mut mem = SparsePhysMem::new();
    let mut xhci = UsbXhci::new("xhci0", Some(50));
    xhci.attach_device(1, Box::new(UsbHidDevice::new(UsbHidKind::Keyboard)))
        .unwrap();
    xhci.attach_device(2, Box::new(UsbBulkPipeDevice::new(true)))
        .unwrap();
    assert_eq!(
        (r32(&mut xhci, 0x0000) & 0xff, r32(&mut xhci, 0x0014)),
        (0x20, XHCI_DB_BASE as u32)
    );

    let (erst, evr, cmdr) = (0x1_0000u64, 0x1_1000u64, 0x1_2000u64);
    mem.set_u64_le(erst, evr);
    mem.write_slice(erst + 8, &32u32.to_le_bytes());
    for (o, v) in [
        (0x0058, 16),
        (0x1028, 1),
        (0x1020, 2),
        (0x0020, XHCI_CMD_RUN | XHCI_CMD_INTE),
    ] {
        w32(&mut xhci, o, v);
    }
    w64(&mut xhci, 0x0038, cmdr | 1);
    w64(&mut xhci, 0x1030, erst);
    w32(&mut xhci, XHCI_PORTS_BASE, XHCI_PORTSC_PR);
    w32(&mut xhci, XHCI_PORTS_BASE + 0x10, XHCI_PORTSC_PR);
    assert_ne!(
        r32(&mut xhci, XHCI_PORTS_BASE) & (XHCI_PORTSC_PED | XHCI_PORTSC_PRC),
        0
    );
    assert_eq!(xhci.process_pending(&mut mem).unwrap(), 4);
    assert_eq!(xhci.pending_irq(), Some(50));

    let ev_at = |mem: &mut SparsePhysMem, i: u64| XhciTrb::from_bytes(&rd_bytes(mem, evr + i * 16));
    assert_eq!(ev_at(&mut mem, 0).trb_type(), TRB_TYPE_PORT_STATUS_CHANGE);

    let (ctx1, ctx2) = (0x2_0000, 0x2_1000);
    let (ep0_1, ep1i_1, ep0_2, ep1o_2, ep1i_2) = (0x3_0000, 0x3_1000, 0x3_2000, 0x3_3000, 0x3_4000);
    mem.write_slice(ctx1 + 4, &(1u32 << 3).to_le_bytes());
    mem.write_slice(ctx1 + 0x24, &(1u32 << 16).to_le_bytes());
    mem.set_u64_le(ctx1 + 0x48, ep0_1 | 1);
    mem.set_u64_le(ctx1 + 0x28 + 3 * 0x20, ep1i_1 | 1);
    mem.write_slice(ctx2 + 4, &((1u32 << 2) | (1u32 << 3)).to_le_bytes());
    mem.write_slice(ctx2 + 0x24, &(2u32 << 16).to_le_bytes());
    mem.set_u64_le(ctx2 + 0x48, ep0_2 | 1);
    mem.set_u64_le(ctx2 + 0x28 + 2 * 0x20, ep1o_2 | 1);
    mem.set_u64_le(ctx2 + 0x28 + 3 * 0x20, ep1i_2 | 1);

    let trb = |param, status, ty: u8, extra: u32| XhciTrb {
        param,
        status,
        control: extra | (u32::from(ty) << 10) | 1,
    };
    let cmds = [
        trb(0, 0, TRB_TYPE_ENABLE_SLOT, 0),
        trb(0, 0, TRB_TYPE_ENABLE_SLOT, 0),
        trb(ctx1, 0, TRB_TYPE_ADDRESS_DEVICE, 1 << 24),
        trb(ctx2, 0, TRB_TYPE_ADDRESS_DEVICE, 2 << 24),
        trb(ctx1, 0, TRB_TYPE_CONFIGURE_EP, 1 << 24),
        trb(ctx2, 0, TRB_TYPE_CONFIGURE_EP, 2 << 24),
    ];
    for (i, t) in cmds.iter().enumerate() {
        mem.write_slice(cmdr + (i as u64) * 16, &t.to_bytes());
    }
    w32(&mut xhci, XHCI_DB_BASE, 0);
    assert_eq!(xhci.process_pending(&mut mem).unwrap(), 6);
    let e4 = ev_at(&mut mem, 4);
    assert_eq!(
        (e4.trb_type(), (e4.status >> 24) as u8),
        (TRB_TYPE_CMD_COMPLETION, XHCI_CC_SUCCESS)
    );

    let setup = UsbSetupPacket {
        bm_request_type: 0x80,
        b_request: USB_REQ_GET_DESCRIPTOR,
        w_value: u16::from(USB_DESC_DEVICE) << 8,
        w_index: 0,
        w_length: 18,
    };
    let ctrl_trbs = [
        trb(setup.to_u64(), 8, TRB_TYPE_SETUP_STAGE, 0),
        trb(0x4_0000, 18, TRB_TYPE_DATA_STAGE, 1 << 16),
        trb(0, 0, TRB_TYPE_STATUS_STAGE, 1 << 5),
    ];
    for (i, t) in ctrl_trbs.iter().enumerate() {
        mem.write_slice(ep0_1 + (i as u64) * 16, &t.to_bytes());
    }
    w32(&mut xhci, XHCI_DB_BASE + 4, 1);
    assert_eq!(xhci.process_pending(&mut mem).unwrap(), 1);
    let desc: [u8; 18] = rd_bytes(&mut mem, 0x4_0000);
    assert_eq!((desc[0], desc[1]), (18, USB_DESC_DEVICE));

    let rep = [0x02, 0, 0x04, 0, 0, 0, 0, 0];
    xhci.device_mut::<UsbHidDevice>(1)
        .unwrap()
        .push_key_report(rep);
    mem.write_slice(
        ep1i_1,
        &trb(0x4_1000, 8, TRB_TYPE_NORMAL, 1 << 5).to_bytes(),
    );
    w32(&mut xhci, XHCI_DB_BASE + 4, 3);
    assert_eq!(xhci.process_pending(&mut mem).unwrap(), 1);
    assert_eq!(
        (
            rd_bytes::<8>(&mut mem, 0x4_1000),
            ev_at(&mut mem, 11).trb_type()
        ),
        (rep, TRB_TYPE_TRANSFER_EVENT)
    );

    mem.write_slice(0x4_2000, b"xhci-bulk-ok");
    for (pa, buf) in [(ep1o_2, 0x4_2000), (ep1i_2, 0x4_3000)] {
        mem.write_slice(pa, &trb(buf, 12, TRB_TYPE_NORMAL, 1 << 5).to_bytes());
    }
    w32(&mut xhci, XHCI_DB_BASE + 8, 2);
    w32(&mut xhci, XHCI_DB_BASE + 8, 3);
    assert_eq!(xhci.process_pending(&mut mem).unwrap(), 2);
    assert_eq!(&rd_bytes::<12>(&mut mem, 0x4_3000), b"xhci-bulk-ok");

    let snap = xhci.snapshot().unwrap();
    xhci.reset().unwrap();
    xhci.restore(&snap).unwrap();
    assert_eq!(xhci.pending_irq(), Some(50));

    // Audit #1: SETUP + self-LINK transfer ring terminates cleanly; port events stay capped.
    let lr = 0x5_0000u64;
    let audit_trbs = [
        (lr, trb(setup.to_u64(), 8, TRB_TYPE_SETUP_STAGE, 0)),
        (lr + 16, trb(lr, 0, TRB_TYPE_LINK, 0)),
        (
            cmdr + 6 * 16,
            trb(lr | 1, 0, TRB_TYPE_SET_TR_DEQ, (1 << 24) | (1 << 16)),
        ),
    ];
    for (pa, t) in audit_trbs {
        mem.write_slice(pa, &t.to_bytes());
    }
    w32(&mut xhci, XHCI_DB_BASE, 0);
    w32(&mut xhci, XHCI_DB_BASE + 4, 1);
    assert_eq!(xhci.process_pending(&mut mem).unwrap(), 1);
    for _ in 0..300 {
        w32(&mut xhci, XHCI_PORTS_BASE, XHCI_PORTSC_PR);
    }
    let psnap = xhci.snapshot().unwrap();
    xhci.restore(&psnap).unwrap();
}

fn eth_ip4(s: &SlirpNet, dm: [u8; 6], si: [u8; 4], di: [u8; 4], proto: u8, l4: &[u8]) -> Vec<u8> {
    let mut ip = [0u8; 20];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&((20 + l4.len()) as u16).to_be_bytes());
    ip[8] = 64;
    ip[9] = proto;
    ip[12..16].copy_from_slice(&si);
    ip[16..20].copy_from_slice(&di);
    let c = ipv4_checksum(&ip);
    ip[10..12].copy_from_slice(&c.to_be_bytes());
    [
        dm.as_slice(),
        &s.gmac,
        &ETH_TYPE_IPV4.to_be_bytes(),
        &ip,
        l4,
    ]
    .concat()
}
struct SlirpNet {
    gmac: [u8; 6],
    gw_mac: [u8; 6],
    gw_ip: [u8; 4],
    gip: [u8; 4],
}
impl SlirpNet {
    fn udp(&self, si: [u8; 4], di: [u8; 4], sp: u16, dp: u16, data: &[u8]) -> Vec<u8> {
        let len = ((8 + data.len()) as u16).to_be_bytes();
        let mut s = [
            sp.to_be_bytes().as_slice(),
            &dp.to_be_bytes(),
            &len,
            &[0, 0],
            data,
        ]
        .concat();
        let c = transport_checksum(si, di, IP_PROTO_UDP, &s);
        s[6..8].copy_from_slice(&c.to_be_bytes());
        let dm = if di == [255; 4] {
            [0xff; 6]
        } else {
            self.gw_mac
        };
        eth_ip4(self, dm, si, di, IP_PROTO_UDP, &s)
    }
    fn tcp(&self, di: [u8; 4], ports: (u16, u16), sa: (u32, u32), fl: u8, data: &[u8]) -> Vec<u8> {
        let hdr = [5 << 4, fl, 0xff, 0xff, 0, 0, 0, 0];
        let mut s = [
            ports.0.to_be_bytes().as_slice(),
            &ports.1.to_be_bytes(),
            &sa.0.to_be_bytes(),
            &sa.1.to_be_bytes(),
            &hdr,
            data,
        ]
        .concat();
        let c = transport_checksum(self.gip, di, IP_PROTO_TCP, &s);
        s[16..18].copy_from_slice(&c.to_be_bytes());
        eth_ip4(self, self.gw_mac, self.gip, di, IP_PROTO_TCP, &s)
    }
}

#[test]
fn net_bridge_slirp_arp_dhcp_icmp_udp_tcp_and_tap() {
    let n = SlirpNet {
        gmac: [2, 0xaa, 0xbb, 0xcc, 0xdd, 0xee],
        gw_mac: SLIRP_DEFAULT_GATEWAY_MAC,
        gw_ip: SLIRP_DEFAULT_GATEWAY_IP,
        gip: SLIRP_DEFAULT_GUEST_IP,
    };
    let mut slirp = SlirpNatBridge::new(SlirpConfig {
        offline_echo: true,
        ..Default::default()
    });
    let arp = [
        [0xff; 6].as_slice(),
        &n.gmac,
        &ETH_TYPE_ARP.to_be_bytes(),
        &[0, 1, 8, 0, 6, 4, 0, 1],
        &n.gmac,
        &n.gip,
        &[0; 6],
        &n.gw_ip,
    ]
    .concat();
    let send_rx = |s: &mut SlirpNatBridge, f: &[u8]| {
        s.send_guest_frame(f).unwrap();
        s.poll_rx_frames().unwrap()
    };
    let rx = send_rx(&mut slirp, &arp);
    assert_eq!(
        (&rx[0][0..6], &rx[0][6..12], &rx[0][20..22]),
        (n.gmac.as_slice(), n.gw_mac.as_slice(), [0u8, 2].as_slice())
    );

    for (req_t, exp_t) in [(1u8, 2u8), (3u8, 5u8)] {
        let mut b = vec![0u8; 240];
        (b[0], b[1], b[2]) = (1, 1, 6);
        b[4..8].copy_from_slice(&0x1234_5678u32.to_be_bytes());
        b[28..34].copy_from_slice(&n.gmac);
        b[236..240].copy_from_slice(&[99, 130, 83, 99]);
        b.extend_from_slice(&[53, 1, req_t, 255]);
        let resp = send_rx(&mut slirp, &n.udp([0; 4], [255; 4], 68, 67, &b));
        let p = &resp[0][42..];
        assert_eq!(
            (&p[16..20], &p[240..243]),
            (n.gip.as_slice(), [53, 1, exp_t].as_slice())
        );
    }

    let mut icmp = vec![8, 0, 0, 0, 0x12, 0x34, 0, 1, b'p', b'i', b'n', b'g'];
    let ic = ipv4_checksum(&icmp);
    icmp[2..4].copy_from_slice(&ic.to_be_bytes());
    let irx = send_rx(
        &mut slirp,
        &eth_ip4(&n, n.gw_mac, n.gip, n.gw_ip, IP_PROTO_ICMP, &icmp),
    );
    assert_eq!(
        (irx[0][34], ipv4_checksum(&irx[0][34..]), &irx[0][42..]),
        (0, 0, b"ping".as_slice())
    );

    let rem = [93, 184, 216, 34];
    let urx = send_rx(&mut slirp, &n.udp(n.gip, rem, 40000, 5353, b"hello-udp"));
    assert_eq!(&urx[0][42..], b"hello-udp");
    let key = NatKey {
        proto: IP_PROTO_UDP,
        guest_ip: n.gip,
        guest_port: 40000,
        remote_ip: rem,
        remote_port: 5353,
    };
    assert!(slirp.inject_udp_reply(key, b"injected"));
    assert_eq!(&slirp.poll_rx_frames().unwrap()[0][42..], b"injected");

    let tcp_s =
        |s: &mut SlirpNatBridge, sa, fl, d: &[u8]| send_rx(s, &n.tcp(rem, (50000, 80), sa, fl, d));
    let sr = tcp_s(&mut slirp, (1000, 0), TCP_SYN, &[]);
    assert_eq!(sr[0][47], TCP_SYN | TCP_ACK);
    let isn = u32::from_be_bytes(sr[0][38..42].try_into().unwrap());
    assert_eq!(
        &tcp_s(&mut slirp, (1001, isn + 1), TCP_PSH | TCP_ACK, b"GET /")[1][54..],
        b"GET /"
    );
    let fr = tcp_s(&mut slirp, (1006, isn + 6), TCP_FIN | TCP_ACK, &[]);
    assert_eq!(
        (fr[0][47], slirp.tcp_session_count()),
        (TCP_FIN | TCP_ACK, 0)
    );

    let snap = slirp.snapshot_bytes().unwrap();
    let mut slirp2 = SlirpNatBridge::default();
    slirp2.restore_bytes(&snap).unwrap();
    assert_eq!(
        (slirp2.guest_mac(), slirp2.udp_session_count()),
        (n.gmac, 1)
    );

    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    let port = sock.local_addr().unwrap().port();
    let t = std::thread::spawn(move || {
        let mut b = [0u8; 64];
        let (k, src) = sock.recv_from(&mut b).unwrap();
        assert_eq!(sock.send_to(&b[..k], src).unwrap(), k);
    });
    let mut live = SlirpNatBridge::new(SlirpConfig {
        allow_host_sockets: true,
        ..Default::default()
    });
    live.send_guest_frame(&n.udp(n.gip, [127, 0, 0, 1], 44444, port, b"live-udp"))
        .unwrap();
    t.join().unwrap();
    let mut lrx = Vec::new();
    for _ in 0..50 {
        lrx = live.poll_rx_frames().unwrap();
        if !lrx.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(&lrx[0][42..], b"live-udp");

    let mut nic = VirtioNet::new(n.gmac);
    let mut tap_io = InMemoryTapIo::default();
    tap_io.host_rx.push_back(vec![0xaa; 60]);
    let mut tap = TapNetBackend::new(tap_io);
    assert_eq!(pump_virtio_net(&mut nic, &mut tap).unwrap(), (0, 1));
    assert_eq!((nic.rx_pending(), tap.rx_frames()), (1, 1));
    tap.send_guest_frame(&arp).unwrap();
    assert_eq!((tap.tx_frames(), tap.io().host_tx.len()), (1, 1));

    // Audit #4: TapFrameIo returning out-of-bounds length yields Err without panicking.
    struct BadTap;
    impl TapFrameIo for BadTap {
        fn read_frame(&mut self, _: &mut [u8]) -> Result<usize, String> {
            Ok(usize::MAX)
        }
        fn write_frame(&mut self, _: &[u8]) -> Result<usize, String> {
            Ok(0)
        }
    }
    assert!(TapNetBackend::new(BadTap).poll_rx_frames().is_err());
}
