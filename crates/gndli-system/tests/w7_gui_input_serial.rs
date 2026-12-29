//! Wave-7 board integration tests: `SimpleFb`, board map disjointness, conditional FDT emission,
//! `x86_64` `virtio_mmio` cmdline, incremental UART RX/TX, `WFI` wake, live GPU IRQ, and
//! `SnapshotV4` full 4 KiB page-span validation.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::periph::virtio::{
    VIRTIO_MMIO_REG_QUEUE_DESC_LOW, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW,
    VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, VIRTIO_MMIO_REG_QUEUE_NOTIFY, VIRTIO_MMIO_REG_QUEUE_NUM,
    VIRTIO_MMIO_REG_QUEUE_READY, VIRTIO_MMIO_REG_QUEUE_SEL,
};
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
use gndli_system::{
    BoardFdtExtras, ChipId, FDT_MAGIC, GicV3, Peripheral, PhysMem, PhysRange, Pl011Uart,
    SimpleFbConfig, SimpleFbFormat, SnapshotV4, SparsePhysMem, SysError, SysExit, Uart16550,
    VIRTIO_GPU_CMD_GET_DISPLAY_INFO, VIRTIO_MMIO_SIZE, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE,
    VirtioConsole, VirtioInput, VirtioMmio, VirtioMmioFdtSlot, VirtioNet, aarch64_virt_map,
    aarch64_virt_with_ram, arm_virt_map, arm_virt_with_ram, attach_virtio_gpu, attach_virtio_input,
    build_aarch64_virt_dtb, build_aarch64_virt_dtb_with_extras, build_arm_virt_dtb,
    build_riscv64_virt_dtb, load_aarch64_linux, load_aarch64_linux_with_extras, load_arm_linux,
    load_arm_linux_with_extras, load_riscv64_linux, load_riscv64_linux_with_extras,
    read_simplefb_rgba, read_simplefb_rgba_with_format, riscv64_virt_map, riscv64_virt_with_ram,
    virtio_mmio_cmdline_args, x86_64_pc_map, x86_64_pc_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

struct W7Dec {
    info: IsaInfo,
}

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

impl W7Dec {
    fn new(arch: ArchId) -> Arc<Self> {
        let regs = ["r0", "r1", "SP", "PC"]
            .iter()
            .enumerate()
            .map(|(i, &name)| RegisterDef {
                name: name.into(),
                offset: (i as u64) * 8,
                size: 8,
            })
            .collect();
        Arc::new(Self {
            info: IsaInfo {
                language_id: format!("w7:{arch:?}"),
                arch,
                endian: Endianness::Little,
                addr_bits: 64,
                spaces: vec![
                    SpaceDef {
                        id: RAM,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: true,
                    },
                    SpaceDef {
                        id: CONST,
                        name: "const".into(),
                        kind: AddressSpaceKind::Constant,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: REG,
                        name: "register".into(),
                        kind: AddressSpaceKind::Register,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                ],
                default_space: RAM,
                const_space: CONST,
                register_space: REG,
                unique_space: REG,
                registers: RegisterMap::new(REG, regs),
                context_fields: Vec::new(),
                user_ops: vec!["halt".into(), "wfi".into()],
                program_counter: Some("PC".into()),
                stack_pointer: Some("SP".into()),
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                max_inst_len: 1,
                unique_base: 0,
                unique_mask: 0,
            },
        })
    }
}

impl Decoder for W7Dec {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x77; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "eof".into(),
        })?;
        let ops = match op {
            0x00 => vec![],
            0x01 => vec![PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(vn(REG, 0, 8)),
                inputs: vec![vn(REG, 0, 8), vn(CONST, 1, 8)],
                target_space: None,
                user_op: None,
            }],
            0x02 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn(CONST, 0, 4)],
                target_space: None,
                user_op: Some(UserOpId(0)),
            }],
            0x03 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn(CONST, 1, 4)],
                target_space: None,
                user_op: Some(UserOpId(1)),
            }],
            0x04 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn(CONST, u64::from(RAM.0), 4), vn(REG, 0, 8), vn(REG, 8, 4)],
                target_space: Some(RAM),
                user_op: None,
            }],
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad op {op:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: "op".into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn wt(size: u32) -> BusTxn {
    BusTxn::cpu(
        ChipId(0),
        0,
        size,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    )
}

fn setup_q0(mmio: &mut VirtioMmio, num: u32, desc: u64, avail: u64, used: u64) {
    let txn = wt(4);
    for (reg, val) in [
        (VIRTIO_MMIO_REG_QUEUE_SEL, 0u32),
        (VIRTIO_MMIO_REG_QUEUE_NUM, num),
        (VIRTIO_MMIO_REG_QUEUE_DESC_LOW, desc as u32),
        (VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, avail as u32),
        (VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, used as u32),
        (VIRTIO_MMIO_REG_QUEUE_READY, 1),
    ] {
        mmio.write(reg, &txn, &val.to_le_bytes()).unwrap();
    }
}

fn write_desc(
    mem: &mut dyn PhysMem,
    base: u64,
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
    mem.write_phys(base + u64::from(idx) * 16, &raw).unwrap();
}

fn push_avail(mem: &mut dyn PhysMem, base: u64, q_num: u16, idx: u16, head: u16) {
    let slot = u64::from(idx % q_num);
    mem.write_phys(base + 4 + slot * 2, &head.to_le_bytes())
        .unwrap();
    mem.write_phys(base + 2, &idx.wrapping_add(1).to_le_bytes())
        .unwrap();
}

fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn read_loaded_dtb(m: &gndli_system::Machine, addr: u64) -> Vec<u8> {
    let mut hdr = [0u8; 8];
    m.chip(ChipId(0))
        .unwrap()
        .read_phys(addr, &mut hdr)
        .unwrap();
    assert_eq!(
        u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]),
        FDT_MAGIC
    );
    let sz = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let mut dtb = vec![0u8; sz];
    m.chip(ChipId(0))
        .unwrap()
        .read_phys(addr, &mut dtb)
        .unwrap();
    dtb
}

#[test]
fn simplefb_xrgb_rgba_and_bounds() {
    let mut m = aarch64_virt_with_ram(W7Dec::new(ArchId::Aarch64), 0x10_0000).unwrap();
    let fb_base = aarch64_virt_map::RAM_BASE + 0x2000;
    m.chip_mut(ChipId(0))
        .unwrap()
        .load_phys(fb_base, &[0x33, 0x22, 0x11, 0x00, 0xaa, 0xbb, 0xcc, 0x44])
        .unwrap();
    let cfg = SimpleFbConfig {
        base: fb_base,
        width: 2,
        height: 1,
    };
    let mut out = Vec::new();
    read_simplefb_rgba(&m, ChipId(0), &cfg, &mut out).unwrap();
    assert_eq!(out, vec![0x11, 0x22, 0x33, 0xff, 0xcc, 0xbb, 0xaa, 0xff]);
    read_simplefb_rgba_with_format(&m, ChipId(0), &cfg, SimpleFbFormat::Rgba8888, &mut out)
        .unwrap();
    assert_eq!(out, vec![0x33, 0x22, 0x11, 0x00, 0xaa, 0xbb, 0xcc, 0x44]);

    for bad in [
        SimpleFbConfig::new(fb_base, 0, 1),
        SimpleFbConfig::new(fb_base, 4096, 1),
        SimpleFbConfig::new(u64::MAX - 2, 2, 1),
        SimpleFbConfig::new(aarch64_virt_map::RAM_BASE + 0x10_0000 - 4, 2, 1),
    ] {
        assert!(read_simplefb_rgba(&m, ChipId(0), &bad, &mut out).is_err());
    }
}

#[test]
fn board_maps_fdt_emission_and_x86_cmdline() {
    let check_disjoint = |slots: &[VirtioMmioFdtSlot]| {
        let mut irqs = BTreeSet::new();
        for (i, a) in slots.iter().enumerate() {
            assert!(irqs.insert(a.irq), "dup IRQ {}", a.irq);
            for b in &slots[i + 1..] {
                assert!(a.base + VIRTIO_MMIO_SIZE <= b.base || b.base + VIRTIO_MMIO_SIZE <= a.base);
            }
        }
    };
    let s = |base, irq| VirtioMmioFdtSlot { base, irq };
    check_disjoint(&[
        s(
            aarch64_virt_map::VIRTIO_BLK_BASE,
            aarch64_virt_map::VIRTIO_BLK_IRQ,
        ),
        s(
            aarch64_virt_map::VIRTIO_RNG_BASE,
            aarch64_virt_map::VIRTIO_RNG_IRQ,
        ),
        s(
            aarch64_virt_map::VIRTIO_CONSOLE_BASE,
            aarch64_virt_map::VIRTIO_CONSOLE_IRQ,
        ),
        s(
            aarch64_virt_map::VIRTIO_NET_BASE,
            aarch64_virt_map::VIRTIO_NET_IRQ,
        ),
        s(
            aarch64_virt_map::VIRTIO_GPU_BASE,
            aarch64_virt_map::VIRTIO_GPU_IRQ,
        ),
        s(
            aarch64_virt_map::VIRTIO_KBD_BASE,
            aarch64_virt_map::VIRTIO_KBD_IRQ,
        ),
        s(
            aarch64_virt_map::VIRTIO_PTR_BASE,
            aarch64_virt_map::VIRTIO_PTR_IRQ,
        ),
    ]);
    check_disjoint(&[
        s(arm_virt_map::VIRTIO_NET_BASE, arm_virt_map::VIRTIO_NET_IRQ),
        s(arm_virt_map::VIRTIO_GPU_BASE, arm_virt_map::VIRTIO_GPU_IRQ),
        s(arm_virt_map::VIRTIO_KBD_BASE, arm_virt_map::VIRTIO_KBD_IRQ),
        s(arm_virt_map::VIRTIO_PTR_BASE, arm_virt_map::VIRTIO_PTR_IRQ),
    ]);
    check_disjoint(&[
        s(
            riscv64_virt_map::VIRTIO_BLK_BASE,
            riscv64_virt_map::VIRTIO_BLK_IRQ,
        ),
        s(
            riscv64_virt_map::VIRTIO_NET_BASE,
            riscv64_virt_map::VIRTIO_NET_IRQ,
        ),
        s(
            riscv64_virt_map::VIRTIO_GPU_BASE,
            riscv64_virt_map::VIRTIO_GPU_IRQ,
        ),
        s(
            riscv64_virt_map::VIRTIO_KBD_BASE,
            riscv64_virt_map::VIRTIO_KBD_IRQ,
        ),
        s(
            riscv64_virt_map::VIRTIO_PTR_BASE,
            riscv64_virt_map::VIRTIO_PTR_IRQ,
        ),
    ]);
    check_disjoint(&[
        s(
            x86_64_pc_map::VIRTIO_BLK_BASE,
            x86_64_pc_map::VIRTIO_BLK_IRQ,
        ),
        s(
            x86_64_pc_map::VIRTIO_NET_BASE,
            x86_64_pc_map::VIRTIO_NET_IRQ,
        ),
        s(
            x86_64_pc_map::VIRTIO_GPU_BASE,
            x86_64_pc_map::VIRTIO_GPU_IRQ,
        ),
        s(
            x86_64_pc_map::VIRTIO_KBD_BASE,
            x86_64_pc_map::VIRTIO_KBD_IRQ,
        ),
        s(
            x86_64_pc_map::VIRTIO_PTR_BASE,
            x86_64_pc_map::VIRTIO_PTR_IRQ,
        ),
    ]);

    let img = vec![0u8; 0x1000];
    let mut ma = aarch64_virt_with_ram(W7Dec::new(ArchId::Aarch64), 0x0200_0000).unwrap();
    let bi = load_aarch64_linux(
        &mut ma,
        &img,
        "ok",
        None,
        aarch64_virt_map::RAM_BASE,
        0x0200_0000,
        false,
    )
    .unwrap();
    let plain = read_loaded_dtb(&ma, bi.boot_param_addr.unwrap());
    assert_eq!(
        plain,
        build_aarch64_virt_dtb(aarch64_virt_map::RAM_BASE, 0x0200_0000, 1, "ok", None, true)
            .unwrap()
    );
    assert!(!has_bytes(&plain, b"virtio_mmio@a014000"));
    assert!(!has_bytes(&plain, b"simple-framebuffer"));

    ma.chip_mut(ChipId(0))
        .unwrap()
        .map_peripheral(
            aarch64_virt_map::VIRTIO_NET_BASE,
            Box::new(VirtioMmio::new(
                "virtio-net",
                Some(aarch64_virt_map::VIRTIO_NET_IRQ),
                Box::new(VirtioNet::default()),
            )),
        )
        .unwrap();
    attach_virtio_gpu(
        &mut ma,
        ChipId(0),
        aarch64_virt_map::VIRTIO_GPU_BASE,
        Some(aarch64_virt_map::VIRTIO_GPU_IRQ),
        320,
        240,
    )
    .unwrap();
    attach_virtio_input(
        &mut ma,
        ChipId(0),
        aarch64_virt_map::VIRTIO_KBD_BASE,
        Some(aarch64_virt_map::VIRTIO_KBD_IRQ),
        VirtioInput::keyboard(),
    )
    .unwrap();
    attach_virtio_input(
        &mut ma,
        ChipId(0),
        aarch64_virt_map::VIRTIO_PTR_BASE,
        Some(aarch64_virt_map::VIRTIO_PTR_IRQ),
        VirtioInput::tablet(320, 240),
    )
    .unwrap();
    let bi2 = load_aarch64_linux_with_extras(
        &mut ma,
        &img,
        "ok",
        None,
        PhysRange {
            base: aarch64_virt_map::RAM_BASE,
            size: 0x0200_0000,
        },
        false,
        &BoardFdtExtras {
            virtio_slots: Vec::new(),
            simplefb: Some(SimpleFbConfig::new(
                aarch64_virt_map::RAM_BASE + 0x0100_0000,
                320,
                240,
            )),
        },
    )
    .unwrap();
    let full = read_loaded_dtb(&ma, bi2.boot_param_addr.unwrap());
    for needle in [
        b"virtio_mmio@a013000".as_slice(),
        b"virtio_mmio@a014000",
        b"virtio_mmio@a015000",
        b"virtio_mmio@a016000",
        b"simple-framebuffer",
        b"reserved-memory",
    ] {
        assert!(has_bytes(&full, needle), "missing {needle:?}");
    }
    assert!(
        build_aarch64_virt_dtb_with_extras(
            0x4000_0000,
            0x100_0000,
            1,
            "",
            None,
            true,
            &BoardFdtExtras {
                virtio_slots: vec![s(0x0a01_8000, 10)],
                simplefb: None
            },
        )
        .is_err()
    );

    let mut mr = riscv64_virt_with_ram(W7Dec::new(ArchId::Riscv64), 0x0200_0000).unwrap();
    let (bir, _) = load_riscv64_linux(
        &mut mr,
        &img,
        "rv",
        None,
        riscv64_virt_map::RAM_BASE,
        0x0200_0000,
    )
    .unwrap();
    assert_eq!(
        read_loaded_dtb(&mr, bir.boot_param_addr.unwrap()),
        build_riscv64_virt_dtb(riscv64_virt_map::RAM_BASE, 0x0200_0000, 1, "rv", None).unwrap()
    );
    attach_virtio_gpu(
        &mut mr,
        ChipId(0),
        riscv64_virt_map::VIRTIO_GPU_BASE,
        Some(riscv64_virt_map::VIRTIO_GPU_IRQ),
        160,
        120,
    )
    .unwrap();
    let (bir2, _) = load_riscv64_linux_with_extras(
        &mut mr,
        &img,
        "rv",
        None,
        riscv64_virt_map::RAM_BASE,
        0x0200_0000,
        &BoardFdtExtras {
            virtio_slots: Vec::new(),
            simplefb: Some(SimpleFbConfig::new(
                riscv64_virt_map::RAM_BASE + 0x0100_0000,
                160,
                120,
            )),
        },
    )
    .unwrap();
    let dtb_r = read_loaded_dtb(&mr, bir2.boot_param_addr.unwrap());
    assert!(has_bytes(&dtb_r, b"virtio_mmio@10005000") && has_bytes(&dtb_r, b"simple-framebuffer"));

    let mut marm = arm_virt_with_ram(W7Dec::new(ArchId::Arm), 0x0400_0000).unwrap();
    let bia = load_arm_linux(
        &mut marm,
        &img,
        "arm",
        None,
        arm_virt_map::RAM_BASE,
        0x0400_0000,
    )
    .unwrap();
    assert_eq!(
        read_loaded_dtb(&marm, bia.boot_param_addr.unwrap()),
        build_arm_virt_dtb(arm_virt_map::RAM_BASE, 0x0400_0000, 1, "arm", None).unwrap()
    );
    attach_virtio_input(
        &mut marm,
        ChipId(0),
        arm_virt_map::VIRTIO_KBD_BASE,
        Some(arm_virt_map::VIRTIO_KBD_IRQ),
        VirtioInput::keyboard(),
    )
    .unwrap();
    let bia2 = load_arm_linux_with_extras(
        &mut marm,
        &img,
        "arm",
        None,
        arm_virt_map::RAM_BASE,
        0x0400_0000,
        &BoardFdtExtras::default(),
    )
    .unwrap();
    assert!(has_bytes(
        &read_loaded_dtb(&marm, bia2.boot_param_addr.unwrap()),
        b"virtio_mmio@a015000"
    ));

    let mut mx = x86_64_pc_with_ram(W7Dec::new(ArchId::X86_64), 0x10_0000).unwrap();
    let base_args = virtio_mmio_cmdline_args(&mx);
    assert!(base_args.contains("virtio_mmio.device=0x1000@0xf0010000:5"));
    assert!(!base_args.contains("0xf0014000"));
    attach_virtio_gpu(
        &mut mx,
        ChipId(0),
        x86_64_pc_map::VIRTIO_GPU_BASE,
        Some(x86_64_pc_map::VIRTIO_GPU_IRQ),
        640,
        480,
    )
    .unwrap();
    attach_virtio_input(
        &mut mx,
        ChipId(0),
        x86_64_pc_map::VIRTIO_KBD_BASE,
        Some(x86_64_pc_map::VIRTIO_KBD_IRQ),
        VirtioInput::keyboard(),
    )
    .unwrap();
    let full_args = virtio_mmio_cmdline_args(&mx);
    assert!(full_args.contains("virtio_mmio.device=0x1000@0xf0014000:9"));
    assert!(full_args.contains("virtio_mmio.device=0x1000@0xf0015000:10"));
}

#[test]
fn uart_rx_tx_virtio_input_and_gpu_irq_wake_wfi() {
    let mut ma = aarch64_virt_with_ram(W7Dec::new(ArchId::Aarch64), 0x10_0000).unwrap();
    let ram = aarch64_virt_map::RAM_BASE;
    ma.chip_mut(ChipId(0))
        .unwrap()
        .load_phys(ram, &[0x03, 0x01, 0x02])
        .unwrap();
    ma.chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<Pl011Uart>(aarch64_virt_map::UART_BASE)
        .unwrap()
        .write(0x038, &wt(4), &(1u32 << 4).to_le_bytes())
        .unwrap();
    let rep1 = ma.run_quanta(1).unwrap();
    assert_eq!(rep1.exit, SysExit::QuantumLimit);
    assert!(rep1.waiting_for_irq && !rep1.halted && ma.is_waiting_for_irq());
    assert_eq!(ma.push_uart_rx(ChipId(0), b"hi").unwrap(), 2);
    assert!(!ma.is_waiting_for_irq());
    let rep2 = ma.run_quanta(2).unwrap();
    assert!(rep2.halted && !rep2.waiting_for_irq);
    assert_eq!(ma.chip(ChipId(0)).unwrap().emu().get_reg("r0").unwrap(), 1);

    ma.chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<Pl011Uart>(aarch64_virt_map::UART_BASE)
        .unwrap()
        .write(0, &wt(1), b"A")
        .unwrap();
    assert_eq!(ma.drain_uart_tx(ChipId(0)).unwrap(), b"A");
    assert!(ma.drain_uart_tx(ChipId(0)).unwrap().is_empty());

    // Ready VirtioConsole RX delivery.
    let mut stage = SparsePhysMem::new();
    write_desc(
        &mut stage,
        ram + 0x4000,
        0,
        ram + 0x7000,
        16,
        VRING_DESC_F_WRITE,
        0,
    );
    push_avail(&mut stage, ram + 0x5000, 8, 0, 0);
    let mut td = [0u8; 16];
    let mut ta = [0u8; 16];
    stage.read_phys(ram + 0x4000, &mut td).unwrap();
    stage.read_phys(ram + 0x5000, &mut ta).unwrap();
    let chip = ma.chip_mut(ChipId(0)).unwrap();
    chip.load_phys(ram + 0x4000, &td).unwrap();
    chip.load_phys(ram + 0x5000, &ta).unwrap();
    setup_q0(
        chip.bus_mut()
            .device_as_mut::<VirtioMmio>(aarch64_virt_map::VIRTIO_CONSOLE_BASE)
            .unwrap(),
        8,
        ram + 0x4000,
        ram + 0x5000,
        ram + 0x6000,
    );
    assert_eq!(ma.push_uart_rx(ChipId(0), b"xy").unwrap(), 2);
    let mut cgot = [0u8; 2];
    ma.chip(ChipId(0))
        .unwrap()
        .read_phys(ram + 0x7000, &mut cgot)
        .unwrap();
    assert_eq!(&cgot, b"xy");
    assert_eq!(
        ma.chip(ChipId(0))
            .unwrap()
            .bus()
            .device_as::<VirtioMmio>(aarch64_virt_map::VIRTIO_CONSOLE_BASE)
            .unwrap()
            .device_as::<VirtioConsole>()
            .unwrap()
            .rx_len(),
        0
    );

    // RISC-V 16550 & x86_64 COM1.
    let mut mr = riscv64_virt_with_ram(W7Dec::new(ArchId::Riscv64), 0x10_0000).unwrap();
    assert_eq!(mr.push_uart_rx(ChipId(0), b"rv").unwrap(), 2);
    mr.chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<Uart16550>(riscv64_virt_map::UART_BASE)
        .unwrap()
        .write(0, &wt(1), b"R")
        .unwrap();
    assert_eq!(mr.drain_uart_tx(ChipId(0)).unwrap(), b"R");
    assert!(mr.drain_uart_tx(ChipId(0)).unwrap().is_empty());

    let mut mx = x86_64_pc_with_ram(W7Dec::new(ArchId::X86_64), 0x10_0000).unwrap();
    assert_eq!(mx.push_uart_rx(ChipId(0), b"pc").unwrap(), 2);
    mx.chip(ChipId(0))
        .unwrap()
        .io_ports()
        .unwrap()
        .lock()
        .unwrap()
        .port_out(x86_64_pc_map::COM1_PORT_BASE, 1, u32::from(b'X'));
    assert_eq!(mx.drain_uart_tx(ChipId(0)).unwrap(), b"X");
    assert!(mx.drain_uart_tx(ChipId(0)).unwrap().is_empty());

    // VirtioInput wakes WFI + raises IRQ on GICv3.
    let mut mi = aarch64_virt_with_ram(W7Dec::new(ArchId::Aarch64), 0x10_0000).unwrap();
    attach_virtio_input(
        &mut mi,
        ChipId(0),
        aarch64_virt_map::VIRTIO_KBD_BASE,
        Some(aarch64_virt_map::VIRTIO_KBD_IRQ),
        VirtioInput::keyboard(),
    )
    .unwrap();
    mi.chip_mut(ChipId(0))
        .unwrap()
        .load_phys(ram, &[0x03, 0x01, 0x02])
        .unwrap();
    let mut istage = SparsePhysMem::new();
    for i in 0..4u16 {
        write_desc(
            &mut istage,
            ram + 0x8000,
            i,
            ram + 0xb000 + u64::from(i) * 8,
            8,
            VRING_DESC_F_WRITE,
            0,
        );
        push_avail(&mut istage, ram + 0x9000, 8, i, i);
    }
    let mut idesc = [0u8; 64];
    let mut iavail = [0u8; 16];
    istage.read_phys(ram + 0x8000, &mut idesc).unwrap();
    istage.read_phys(ram + 0x9000, &mut iavail).unwrap();
    let ichip = mi.chip_mut(ChipId(0)).unwrap();
    ichip.load_phys(ram + 0x8000, &idesc).unwrap();
    ichip.load_phys(ram + 0x9000, &iavail).unwrap();
    setup_q0(
        ichip
            .bus_mut()
            .device_as_mut::<VirtioMmio>(aarch64_virt_map::VIRTIO_KBD_BASE)
            .unwrap(),
        8,
        ram + 0x8000,
        ram + 0x9000,
        ram + 0xa000,
    );
    assert!(mi.run_quanta(1).unwrap().waiting_for_irq);
    assert_eq!(
        mi.send_virtio_input(ChipId(0), aarch64_virt_map::VIRTIO_KBD_BASE, |inp| inp
            .push_key(42, 1))
            .unwrap(),
        2
    );
    assert!(!mi.is_waiting_for_irq());
    assert!(
        mi.chip(ChipId(0))
            .unwrap()
            .bus()
            .device_as::<GicV3>(aarch64_virt_map::GICD_BASE)
            .unwrap()
            .is_pending(aarch64_virt_map::VIRTIO_KBD_IRQ)
            .unwrap()
    );
    assert!(mi.run_quanta(2).unwrap().halted);

    // Live VirtioGpu QueueNotify MMIO store immediately raises GPU IRQ into GicV3.
    let mut mg = aarch64_virt_with_ram(W7Dec::new(ArchId::Aarch64), 0x10_0000).unwrap();
    attach_virtio_gpu(
        &mut mg,
        ChipId(0),
        aarch64_virt_map::VIRTIO_GPU_BASE,
        Some(aarch64_virt_map::VIRTIO_GPU_IRQ),
        64,
        64,
    )
    .unwrap();
    let mut gstage = SparsePhysMem::new();
    let mut gdi = [0u8; 24];
    gdi[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
    write_desc(
        &mut gstage,
        ram + 0x8000,
        0,
        ram + 0xc000,
        24,
        VRING_DESC_F_NEXT,
        1,
    );
    write_desc(
        &mut gstage,
        ram + 0x8000,
        1,
        ram + 0xd000,
        24 + 16 * 24,
        VRING_DESC_F_WRITE,
        0,
    );
    push_avail(&mut gstage, ram + 0x9000, 8, 0, 0);
    let mut gdesc = [0u8; 32];
    let mut gavail = [0u8; 16];
    gstage.read_phys(ram + 0x8000, &mut gdesc).unwrap();
    gstage.read_phys(ram + 0x9000, &mut gavail).unwrap();
    let gchip = mg.chip_mut(ChipId(0)).unwrap();
    gchip.load_phys(ram, &[0x04, 0x02]).unwrap();
    gchip.load_phys(ram + 0x8000, &gdesc).unwrap();
    gchip.load_phys(ram + 0x9000, &gavail).unwrap();
    gchip.load_phys(ram + 0xc000, &gdi).unwrap();
    gchip
        .emu_mut()
        .set_reg(
            "r0",
            u128::from(aarch64_virt_map::VIRTIO_GPU_BASE + VIRTIO_MMIO_REG_QUEUE_NOTIFY),
        )
        .unwrap();
    gchip.emu_mut().set_reg("r1", 0).unwrap();
    setup_q0(
        gchip
            .bus_mut()
            .device_as_mut::<VirtioMmio>(aarch64_virt_map::VIRTIO_GPU_BASE)
            .unwrap(),
        8,
        ram + 0x8000,
        ram + 0x9000,
        ram + 0xa000,
    );
    assert_eq!(gchip.run_instructions(4).unwrap(), SysExit::Halted);
    assert!(
        mg.chip(ChipId(0))
            .unwrap()
            .bus()
            .device_as::<GicV3>(aarch64_virt_map::GICD_BASE)
            .unwrap()
            .is_pending(aarch64_virt_map::VIRTIO_GPU_IRQ)
            .unwrap()
    );
}

#[test]
fn snapshot_v4_rejects_partial_4k_page_tail() {
    let mut m = aarch64_virt_with_ram(W7Dec::new(ArchId::Aarch64), 0x4000).unwrap();
    let ram = aarch64_virt_map::RAM_BASE;
    m.chip_mut(ChipId(0))
        .unwrap()
        .load_phys(ram + 0x1000, &[0xde, 0xad, 0xbe, 0xef])
        .unwrap();
    let mut snap = SnapshotV4::capture(&mut m).unwrap();
    let frame = snap.chips.get_mut(&ChipId(0)).unwrap();
    let perm = frame.ram_ranges[0].2;
    frame.ram_ranges = vec![(ram, 0x1800, perm)];
    let err = snap.apply_to(&mut m).unwrap_err();
    assert!(matches!(err, SysError::Snapshot(_)), "unexpected {err:?}");
}
