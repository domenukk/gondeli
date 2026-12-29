//! Wave-7 unit & integration tests for `VirtioInput` (keyboard, pointer, tablet, config, statusq,
//! bounds, snapshot/restore) and `VirtioGpu` (all 8 2D formats, sub-rect SG transfer, cursorq,
//! capset/EDID unsupported, 1920x1080 backing, fence echo, IRQ, snapshot/restore).

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use gndli_system::periph::virtio::{
    VIRTIO_MMIO_REG_CONFIG_BASE, VIRTIO_MMIO_REG_DEVICE_ID, VIRTIO_MMIO_REG_INTERRUPT_ACK,
    VIRTIO_MMIO_REG_QUEUE_DESC_LOW, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW,
    VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, VIRTIO_MMIO_REG_QUEUE_NUM, VIRTIO_MMIO_REG_QUEUE_READY,
    VIRTIO_MMIO_REG_QUEUE_SEL,
};
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
use gndli_system::{
    ABS_X, ABS_Y, BTN_LEFT, ChipId, EV_ABS, EV_KEY, EV_LED, EV_REL, EV_REP, EV_SYN, GpuRect,
    MAX_VIRTIO_INPUT_EVENTS, Peripheral, PhysMem, REL_WHEEL, REL_X, REL_Y, SYN_REPORT,
    SparsePhysMem, VIRTIO_DEV_INPUT, VIRTIO_GPU_CMD_GET_CAPSET, VIRTIO_GPU_CMD_GET_CAPSET_INFO,
    VIRTIO_GPU_CMD_GET_DISPLAY_INFO, VIRTIO_GPU_CMD_GET_EDID, VIRTIO_GPU_CMD_MOVE_CURSOR,
    VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
    VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_FLUSH,
    VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT, VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D,
    VIRTIO_GPU_CMD_UPDATE_CURSOR, VIRTIO_GPU_FLAG_FENCE, VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM,
    VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM, VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM,
    VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
    VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM, VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM,
    VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
    VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, VIRTIO_GPU_RESP_ERR_UNSUPP,
    VIRTIO_GPU_RESP_OK_DISPLAY_INFO, VIRTIO_GPU_RESP_OK_NODATA, VIRTIO_INPUT_CFG_ABS_INFO,
    VIRTIO_INPUT_CFG_EV_BITS, VIRTIO_INPUT_CFG_ID_DEVIDS, VIRTIO_INPUT_CFG_ID_NAME,
    VIRTIO_INPUT_CFG_ID_SERIAL, VIRTIO_INPUT_CFG_PROP_BITS, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE,
    VirtioDevice, VirtioGpu, VirtioInput, VirtioInputEvent, VirtioInputKind, VirtioMmio,
    convert_pixel_to_rgba,
};

fn cpu_txn(kind: AccessKind, size: u32) -> BusTxn {
    BusTxn::cpu(ChipId(0), 0, size, kind, SecurityState::NonSecure, 1)
}

fn setup_queue(mmio: &mut VirtioMmio, q_idx: u32, num: u32, desc: u32, avail: u32, used: u32) {
    let wt = cpu_txn(AccessKind::Write, 4);
    for (reg, val) in [
        (VIRTIO_MMIO_REG_QUEUE_SEL, q_idx),
        (VIRTIO_MMIO_REG_QUEUE_NUM, num),
        (VIRTIO_MMIO_REG_QUEUE_DESC_LOW, desc),
        (VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, avail),
        (VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, used),
        (VIRTIO_MMIO_REG_QUEUE_READY, 1),
    ] {
        mmio.write(reg, &wt, &val.to_le_bytes()).unwrap();
    }
}

fn write_desc(
    mem: &mut dyn PhysMem,
    desc_base: u64,
    idx: u16,
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
) {
    let mut raw = [0u8; 16];
    raw[0..8].copy_from_slice(&addr.to_le_bytes());
    raw[8..12].copy_from_slice(&len.to_le_bytes());
    raw[12..14].copy_from_slice(&flags.to_le_bytes());
    raw[14..16].copy_from_slice(&next.to_le_bytes());
    mem.write_phys(desc_base + u64::from(idx) * 16, &raw)
        .unwrap();
}

fn push_avail(mem: &mut dyn PhysMem, avail_base: u64, q_num: u16, avail_idx: u16, head: u16) {
    let slot = u64::from(avail_idx % q_num);
    mem.write_phys(avail_base + 4 + slot * 2, &head.to_le_bytes())
        .unwrap();
    mem.write_phys(avail_base + 2, &avail_idx.wrapping_add(1).to_le_bytes())
        .unwrap();
}

struct UsedEntry {
    id: u32,
    len: u32,
}

fn read_used(mem: &mut dyn PhysMem, used_base: u64, q_num: u16, idx: u16) -> UsedEntry {
    let slot = u64::from(idx % q_num);
    let mut raw = [0u8; 8];
    mem.read_phys(used_base + 4 + slot * 8, &mut raw).unwrap();
    UsedEntry {
        id: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        len: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
    }
}

fn read_input_cfg(mmio: &mut VirtioMmio, select: u8, subsel: u8) -> Vec<u8> {
    let wt = cpu_txn(AccessKind::Write, 2);
    mmio.write(VIRTIO_MMIO_REG_CONFIG_BASE, &wt, &[select, subsel])
        .unwrap();
    let rt = cpu_txn(AccessKind::Read, 1);
    let mut sz = [0u8; 1];
    mmio.read(VIRTIO_MMIO_REG_CONFIG_BASE + 2, &rt, &mut sz)
        .unwrap();
    let mut data = vec![0u8; usize::from(sz[0])];
    if !data.is_empty() {
        mmio.read(VIRTIO_MMIO_REG_CONFIG_BASE + 8, &rt, &mut data)
            .unwrap();
    }
    data
}

fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn send_gpu_cmd(
    mmio: &mut VirtioMmio,
    mem: &mut SparsePhysMem,
    queue_idx: usize,
    desc_base: u64,
    avail_base: u64,
    req: &[u8],
    resp_cap: usize,
) -> Vec<u8> {
    let req_addr = 0x2000_0000u64;
    let resp_addr = 0x2001_0000u64;
    mem.write_phys(req_addr, req).unwrap();
    if resp_cap > 0 {
        write_desc(
            mem,
            desc_base,
            0,
            req_addr,
            req.len() as u32,
            VRING_DESC_F_NEXT,
            1,
        );
        write_desc(
            mem,
            desc_base,
            1,
            resp_addr,
            resp_cap as u32,
            VRING_DESC_F_WRITE,
            0,
        );
    } else {
        write_desc(mem, desc_base, 0, req_addr, req.len() as u32, 0, 0);
    }
    let cur = mmio.queues()[queue_idx].last_avail_idx;
    let q_num = mmio.queues()[queue_idx].num;
    push_avail(mem, avail_base, q_num, cur, 0);
    assert_eq!(mmio.process_queue(queue_idx, mem).unwrap(), 1);
    let mut out = vec![0u8; resp_cap];
    if resp_cap > 0 {
        mem.read_phys(resp_addr, &mut out).unwrap();
    }
    out
}

#[test]
fn virtio_input_keyboard_config_events_irq_status_and_snapshot() {
    let mut mmio = VirtioMmio::new("virtio-kbd", Some(53), Box::new(VirtioInput::keyboard()));
    let mut id_buf = [0u8; 4];
    mmio.read(
        VIRTIO_MMIO_REG_DEVICE_ID,
        &cpu_txn(AccessKind::Read, 4),
        &mut id_buf,
    )
    .unwrap();
    assert_eq!(u32::from_le_bytes(id_buf), VIRTIO_DEV_INPUT);
    assert_eq!(
        read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_ID_NAME, 0),
        b"Gondeli VirtIO Keyboard"
    );
    assert_eq!(
        read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_ID_SERIAL, 0),
        b"gndli-kbd-0"
    );
    let devids = read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_ID_DEVIDS, 0);
    assert_eq!(devids.len(), 8);
    assert_eq!(u16::from_le_bytes([devids[0], devids[1]]), 0x0006);
    assert!(read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_PROP_BITS, 0).is_empty());
    let key_bits = read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_EV_BITS, EV_KEY as u8);
    assert_eq!(key_bits[0] & 1, 0);
    assert_ne!(key_bits[0] & 2, 0);
    assert_ne!(key_bits[30 / 8] & (1 << (30 % 8)), 0);
    assert_ne!(key_bits[248 / 8] & (1 << (248 % 8)), 0);
    assert_eq!(
        read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_EV_BITS, EV_LED as u8),
        vec![0x07]
    );
    assert_eq!(
        read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_EV_BITS, EV_REP as u8),
        vec![0x03]
    );
    assert!(read_input_cfg(&mut mmio, VIRTIO_INPUT_CFG_ABS_INFO, 0).is_empty());

    let mut mem = SparsePhysMem::new();
    setup_queue(&mut mmio, 0, 16, 0x1000, 0x2000, 0x3000);
    setup_queue(&mut mmio, 1, 8, 0x4000, 0x5000, 0x6000);
    write_desc(&mut mem, 0x1000, 0, 0x9000, 4, VRING_DESC_F_WRITE, 0);
    write_desc(&mut mem, 0x1000, 1, 0x9100, 8, VRING_DESC_F_WRITE, 0);
    write_desc(&mut mem, 0x1000, 2, 0x9110, 8, VRING_DESC_F_WRITE, 0);
    for i in 0..3u16 {
        push_avail(&mut mem, 0x2000, 16, i, i);
    }
    assert_eq!(
        VirtioInput::flush_into_virtq(&mut mmio, &mut mem).unwrap(),
        0
    );
    assert_eq!(mmio.pending_irq(), None);

    mmio.device_as_mut::<VirtioInput>().unwrap().push_key(30, 1);
    let snap = mmio.snapshot().unwrap();
    assert_eq!(
        VirtioInput::flush_into_virtq(&mut mmio, &mut mem).unwrap(),
        3
    );
    assert_eq!(mmio.pending_irq(), Some(53));
    let u0 = read_used(&mut mem, 0x3000, 16, 0);
    let u1 = read_used(&mut mem, 0x3000, 16, 1);
    let u2 = read_used(&mut mem, 0x3000, 16, 2);
    assert_eq!(
        [u0.id, u0.len, u1.id, u1.len, u2.id, u2.len],
        [0, 0, 1, 8, 2, 8]
    );
    let mut e1 = [0u8; 8];
    let mut e2 = [0u8; 8];
    mem.read_phys(0x9100, &mut e1).unwrap();
    mem.read_phys(0x9110, &mut e2).unwrap();
    assert_eq!(
        VirtioInputEvent::from_le_bytes(e1),
        VirtioInputEvent::new(EV_KEY, 30, 1)
    );
    assert_eq!(
        VirtioInputEvent::from_le_bytes(e2),
        VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0)
    );

    let led = VirtioInputEvent::new(EV_LED, 1, 1).to_le_bytes();
    mem.write_phys(0x9200, &led).unwrap();
    write_desc(&mut mem, 0x4000, 0, 0x9200, 8, 0, 0);
    push_avail(&mut mem, 0x5000, 8, 0, 0);
    assert_eq!(mmio.process_queue(1, &mut mem).unwrap(), 1);
    assert_eq!(
        mmio.device_as_mut::<VirtioInput>()
            .unwrap()
            .drain_status_events(),
        vec![VirtioInputEvent::new(EV_LED, 1, 1)]
    );

    mmio.restore(&snap).unwrap();
    assert_eq!(mmio.pending_irq(), None);
    assert_eq!(mmio.device_as::<VirtioInput>().unwrap().pending_events(), 2);
    let mut bad = snap;
    bad.push(0xaa);
    assert!(mmio.restore(&bad).is_err());

    let inp = mmio.device_as_mut::<VirtioInput>().unwrap();
    inp.reset();
    for _ in 0..(MAX_VIRTIO_INPUT_EVENTS - 1) {
        assert!(inp.push_event(EV_SYN, SYN_REPORT, 0));
    }
    inp.push_key(30, 1);
    assert_eq!(inp.pending_events(), MAX_VIRTIO_INPUT_EVENTS - 1);
    assert_eq!(inp.dropped_events(), 2);
    assert!(inp.push_event(EV_SYN, SYN_REPORT, 0));
    assert!(!inp.push_event(EV_SYN, SYN_REPORT, 0));
    assert_eq!(inp.dropped_events(), 3);
}

#[test]
fn virtio_input_tablet_and_pointer_presets() {
    let mut tab = VirtioMmio::new(
        "virtio-tablet",
        Some(54),
        Box::new(VirtioInput::tablet(640, 480)),
    );
    let ti_ref = tab.device_as::<VirtioInput>().unwrap();
    assert_eq!(ti_ref.kind(), VirtioInputKind::Tablet);
    assert_eq!(ti_ref.abs_width(), 640);
    assert_eq!(ti_ref.abs_height(), 480);
    assert_eq!(
        read_input_cfg(&mut tab, VIRTIO_INPUT_CFG_PROP_BITS, 0),
        vec![1 << 1]
    );
    assert_eq!(
        le32(
            &read_input_cfg(&mut tab, VIRTIO_INPUT_CFG_ABS_INFO, ABS_X as u8),
            4
        ),
        639
    );
    assert_eq!(
        le32(
            &read_input_cfg(&mut tab, VIRTIO_INPUT_CFG_ABS_INFO, ABS_Y as u8),
            4
        ),
        479
    );
    assert_eq!(
        read_input_cfg(&mut tab, VIRTIO_INPUT_CFG_EV_BITS, EV_ABS as u8)[0] & 3,
        3
    );
    let kb = read_input_cfg(&mut tab, VIRTIO_INPUT_CFG_EV_BITS, EV_KEY as u8);
    assert_ne!(kb[usize::from(BTN_LEFT) / 8] & (1 << (BTN_LEFT % 8)), 0);

    let mut mem = SparsePhysMem::new();
    setup_queue(&mut tab, 0, 16, 0x1000, 0x2000, 0x3000);
    for i in 0..8u16 {
        write_desc(
            &mut mem,
            0x1000,
            i,
            0x9000 + u64::from(i) * 8,
            8,
            VRING_DESC_F_WRITE,
            0,
        );
        push_avail(&mut mem, 0x2000, 16, i, i);
    }
    let ti = tab.device_as_mut::<VirtioInput>().unwrap();
    ti.push_abs(-10, 999);
    ti.push_button(BTN_LEFT, true);
    assert_eq!(
        VirtioInput::flush_into_virtq(&mut tab, &mut mem).unwrap(),
        5
    );
    let mut got = Vec::new();
    for i in 0..5u64 {
        let mut raw = [0u8; 8];
        mem.read_phys(0x9000 + i * 8, &mut raw).unwrap();
        got.push(VirtioInputEvent::from_le_bytes(raw));
    }
    assert_eq!(
        got,
        vec![
            VirtioInputEvent::new(EV_ABS, ABS_X, 0),
            VirtioInputEvent::new(EV_ABS, ABS_Y, 479),
            VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
            VirtioInputEvent::new(EV_KEY, BTN_LEFT, 1),
            VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
        ]
    );

    let mut ptr = VirtioMmio::new("virtio-ptr", Some(54), Box::new(VirtioInput::pointer()));
    assert_eq!(
        read_input_cfg(&mut ptr, VIRTIO_INPUT_CFG_PROP_BITS, 0),
        vec![1 << 0]
    );
    ptr.device_as_mut::<VirtioInput>()
        .unwrap()
        .push_rel(0, 0, 0);
    assert_eq!(ptr.device_as::<VirtioInput>().unwrap().pending_events(), 0);
    ptr.device_as_mut::<VirtioInput>()
        .unwrap()
        .push_rel(12, -5, 1);
    let mut pmem = SparsePhysMem::new();
    setup_queue(&mut ptr, 0, 8, 0x1000, 0x2000, 0x3000);
    for i in 0..4u16 {
        write_desc(
            &mut pmem,
            0x1000,
            i,
            0x8000 + u64::from(i) * 8,
            8,
            VRING_DESC_F_WRITE,
            0,
        );
        push_avail(&mut pmem, 0x2000, 8, i, i);
    }
    assert_eq!(
        VirtioInput::flush_into_virtq(&mut ptr, &mut pmem).unwrap(),
        4
    );
    let mut pgot = Vec::new();
    for i in 0..4u64 {
        let mut raw = [0u8; 8];
        pmem.read_phys(0x8000 + i * 8, &mut raw).unwrap();
        pgot.push(VirtioInputEvent::from_le_bytes(raw));
    }
    assert_eq!(
        pgot,
        vec![
            VirtioInputEvent::new(EV_REL, REL_X, 12),
            VirtioInputEvent::new(EV_REL, REL_Y, -5),
            VirtioInputEvent::new(EV_REL, REL_WHEEL, 1),
            VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
        ]
    );
}

struct FmtCase {
    fmt: u32,
    src: [u8; 4],
    expected: [u8; 4],
}

#[test]
fn virtio_gpu_all_formats_subrect_cursor_caps_edid_and_irq() {
    let cases = [
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM,
            src: [0x33, 0x22, 0x11, 0x44],
            expected: [0x11, 0x22, 0x33, 0x44],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
            src: [0x33, 0x22, 0x11, 0x00],
            expected: [0x11, 0x22, 0x33, 0xff],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM,
            src: [0x44, 0x11, 0x22, 0x33],
            expected: [0x11, 0x22, 0x33, 0x44],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM,
            src: [0x99, 0x11, 0x22, 0x33],
            expected: [0x11, 0x22, 0x33, 0xff],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
            src: [0x11, 0x22, 0x33, 0x44],
            expected: [0x11, 0x22, 0x33, 0x44],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM,
            src: [0x77, 0x33, 0x22, 0x11],
            expected: [0x11, 0x22, 0x33, 0xff],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM,
            src: [0x44, 0x33, 0x22, 0x11],
            expected: [0x11, 0x22, 0x33, 0x44],
        },
        FmtCase {
            fmt: VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM,
            src: [0x11, 0x22, 0x33, 0x00],
            expected: [0x11, 0x22, 0x33, 0xff],
        },
    ];
    for c in cases {
        assert_eq!(
            convert_pixel_to_rgba(c.fmt, c.src),
            c.expected,
            "fmt {}",
            c.fmt
        );
    }

    let mut hd = VirtioMmio::new("gpu", Some(52), Box::new(VirtioGpu::new(1920, 1080)));
    let mut mem = SparsePhysMem::new();
    setup_queue(&mut hd, 0, 16, 0x1000, 0x2000, 0x3000);
    setup_queue(&mut hd, 1, 16, 0x4000, 0x5000, 0x6000);
    hd.write(
        VIRTIO_MMIO_REG_CONFIG_BASE + 4,
        &cpu_txn(AccessKind::Write, 4),
        &1u32.to_le_bytes(),
    )
    .unwrap();

    let mut req = [0u8; 24];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
    req[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
    req[8..16].copy_from_slice(&0x1234_5678u64.to_le_bytes());
    req[16..20].copy_from_slice(&7u32.to_le_bytes());
    let resp = send_gpu_cmd(&mut hd, &mut mem, 0, 0x1000, 0x2000, &req, 24 + 16 * 24);
    assert_eq!(le32(&resp, 0), VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
    assert_eq!(le32(&resp, 4), VIRTIO_GPU_FLAG_FENCE);
    assert_eq!(le64(&resp, 8), 0x1234_5678);
    assert_eq!(le32(&resp, 16), 7);
    assert_eq!(
        [le32(&resp, 32), le32(&resp, 36), le32(&resp, 40)],
        [1920, 1080, 1]
    );
    assert_eq!(hd.pending_irq(), Some(52));

    for unsupp in [
        VIRTIO_GPU_CMD_GET_CAPSET_INFO,
        VIRTIO_GPU_CMD_GET_CAPSET,
        VIRTIO_GPU_CMD_GET_EDID,
    ] {
        let mut r = [0u8; 32];
        r[0..4].copy_from_slice(&unsupp.to_le_bytes());
        assert_eq!(
            le32(
                &send_gpu_cmd(&mut hd, &mut mem, 0, 0x1000, 0x2000, &r, 24),
                0
            ),
            VIRTIO_GPU_RESP_ERR_UNSUPP
        );
    }

    // 2025-entry scatter-gather backing (> legacy 1024 cap) succeeds for 1920x1080.
    let mut hd_c2d = [0u8; 40];
    hd_c2d[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    hd_c2d[24..28].copy_from_slice(&2u32.to_le_bytes());
    hd_c2d[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM.to_le_bytes());
    hd_c2d[32..36].copy_from_slice(&1920u32.to_le_bytes());
    hd_c2d[36..40].copy_from_slice(&1080u32.to_le_bytes());
    let _r = send_gpu_cmd(&mut hd, &mut mem, 0, 0x1000, 0x2000, &hd_c2d, 24);
    let nr = 2025usize;
    let mut big_ab = vec![0u8; 32 + nr * 16];
    big_ab[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    big_ab[24..28].copy_from_slice(&2u32.to_le_bytes());
    big_ab[28..32].copy_from_slice(&(nr as u32).to_le_bytes());
    for i in 0..nr {
        let off = 32 + i * 16;
        big_ab[off..off + 8].copy_from_slice(&(0x4000_0000u64 + (i as u64) * 4096).to_le_bytes());
        big_ab[off + 8..off + 12].copy_from_slice(&4096u32.to_le_bytes());
    }
    assert_eq!(
        le32(
            &send_gpu_cmd(&mut hd, &mut mem, 0, 0x1000, 0x2000, &big_ab, 24),
            0
        ),
        VIRTIO_GPU_RESP_OK_NODATA
    );

    // 4x4 sub-rect SG transfer + dirty rect union + cursorq + snapshot/restore.
    let mut gpu = VirtioMmio::new("gpu", Some(52), Box::new(VirtioGpu::new(4, 4)));
    setup_queue(&mut gpu, 0, 16, 0x1000, 0x2000, 0x3000);
    setup_queue(&mut gpu, 1, 16, 0x4000, 0x5000, 0x6000);
    let mut c2d = [0u8; 40];
    c2d[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    c2d[24..28].copy_from_slice(&1u32.to_le_bytes());
    c2d[28..32].copy_from_slice(&999u32.to_le_bytes());
    c2d[32..36].copy_from_slice(&4u32.to_le_bytes());
    c2d[36..40].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        le32(
            &send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &c2d, 24),
            0
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
    );
    c2d[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM.to_le_bytes());
    assert_eq!(
        le32(
            &send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &c2d, 24),
            0
        ),
        VIRTIO_GPU_RESP_OK_NODATA
    );

    let mut half0 = [0u8; 32];
    let mut half1 = [0u8; 32];
    half0[20..24].copy_from_slice(&[0x30, 0x20, 0x10, 0x00]);
    half1[8..12].copy_from_slice(&[0x03, 0x02, 0x01, 0x55]);
    mem.write_phys(0x10_0000, &half0).unwrap();
    mem.write_phys(0x11_0000, &half1).unwrap();
    let mut ab = [0u8; 64];
    ab[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    ab[24..28].copy_from_slice(&1u32.to_le_bytes());
    ab[28..32].copy_from_slice(&2u32.to_le_bytes());
    ab[32..40].copy_from_slice(&0x10_0000u64.to_le_bytes());
    ab[40..44].copy_from_slice(&32u32.to_le_bytes());
    ab[48..56].copy_from_slice(&0x11_0000u64.to_le_bytes());
    ab[56..60].copy_from_slice(&32u32.to_le_bytes());
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &ab, 24);

    let mut ss = [0u8; 48];
    ss[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
    ss[32..36].copy_from_slice(&4u32.to_le_bytes());
    ss[36..40].copy_from_slice(&4u32.to_le_bytes());
    ss[44..48].copy_from_slice(&1u32.to_le_bytes());
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &ss, 24);

    let mut tr = [0u8; 56];
    tr[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    for (off, v) in [(24, 1u32), (28, 1), (32, 2), (36, 2), (48, 1)] {
        tr[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    tr[40..48].copy_from_slice(&20u64.to_le_bytes());
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &tr, 24);

    for (x, y) in [(1u32, 1u32), (2, 2)] {
        let mut fl = [0u8; 48];
        fl[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
        for (off, v) in [(24, x), (28, y), (32, 1), (36, 1), (40, 1)] {
            fl[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let _r = send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &fl, 24);
    }
    let g = gpu.device_as_mut::<VirtioGpu>().unwrap();
    assert_eq!(g.flush_count(), 2);
    assert_eq!(
        g.dirty_rect(),
        Some(GpuRect {
            x: 1,
            y: 1,
            width: 2,
            height: 2
        })
    );
    assert_eq!(&g.framebuffer()[20..24], &[0x10, 0x20, 0x30, 0xff]);
    assert_eq!(&g.framebuffer()[40..44], &[0x01, 0x02, 0x03, 0xff]);
    assert!(g.take_dirty_rect().is_some());
    assert_eq!(g.dirty_rect(), None);

    gpu.write(
        VIRTIO_MMIO_REG_INTERRUPT_ACK,
        &cpu_txn(AccessKind::Write, 4),
        &1u32.to_le_bytes(),
    )
    .unwrap();
    assert_eq!(gpu.pending_irq(), None);
    let mut uc = [0u8; 56];
    uc[0..4].copy_from_slice(&VIRTIO_GPU_CMD_UPDATE_CURSOR.to_le_bytes());
    for (off, v) in [(28, 15u32), (32, 25), (40, 1), (44, 3), (48, 4)] {
        uc[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 1, 0x4000, 0x5000, &uc, 0);
    assert_eq!(gpu.pending_irq(), Some(52));
    let cur = gpu.device_as::<VirtioGpu>().unwrap().cursor();
    assert!(cur.visible);
    assert_eq!(
        [cur.x, cur.y, cur.resource_id, cur.hot_x, cur.hot_y],
        [15, 25, 1, 3, 4]
    );

    let mut mc = [0u8; 56];
    mc[0..4].copy_from_slice(&VIRTIO_GPU_CMD_MOVE_CURSOR.to_le_bytes());
    mc[28..32].copy_from_slice(&40u32.to_le_bytes());
    mc[32..36].copy_from_slice(&50u32.to_le_bytes());
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 1, 0x4000, 0x5000, &mc, 24);
    let cur2 = gpu.device_as::<VirtioGpu>().unwrap().cursor();
    assert_eq!(
        [cur2.x, cur2.y, cur2.resource_id, cur2.hot_x],
        [40, 50, 1, 3]
    );

    let snap = gpu.snapshot().unwrap();
    let mut db = [0u8; 32];
    db[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING.to_le_bytes());
    db[24..28].copy_from_slice(&1u32.to_le_bytes());
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &db, 24);
    let mut ur = [0u8; 32];
    ur[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
    ur[24..28].copy_from_slice(&1u32.to_le_bytes());
    let _r = send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &ur, 24);
    assert!(!gpu.device_as::<VirtioGpu>().unwrap().cursor().visible);
    assert_eq!(
        le32(
            &send_gpu_cmd(&mut gpu, &mut mem, 0, 0x1000, 0x2000, &ur, 24),
            0
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID
    );
    gpu.restore(&snap).unwrap();
    assert!(gpu.device_as::<VirtioGpu>().unwrap().cursor().visible);
    let mut bad_snap = snap;
    bad_snap.push(1);
    assert!(gpu.restore(&bad_snap).is_err());
}
