//! Regression tests for adversarial review findings (`#412`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::mmu::x86_paging::{PTE_P, PTE_U, PTE_W};
use gndli_system::mmu::{ChipTranslator, X86Paging};
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
use gndli_system::{
    Chip, ChipConfig, ChipId, FdtBuilder, IoApic, KasanBugKind, KasanConfig, KasanShadowCheck,
    KmsanHook, Machine, MmioStubPolicy, Peripheral, RISCV_IMAGE_MAGIC2, SysExit, Uart16550,
    UserProcessChipNode, VirtioDevice, VirtioGpu, VirtualNetSwitch, WorldRuntime,
    aarch64_virt_with_ram, load_aarch64_linux, load_riscv64_linux, riscv64_virt_map,
    riscv64_virt_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const CSREG: AddressSpaceId = AddressSpaceId(3);

fn vn_r(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset: off,
        size,
    }
}

fn vn_c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}

struct RegDecoder {
    info: IsaInfo,
}

impl RegDecoder {
    fn new(arch: ArchId) -> Arc<Self> {
        let regs: Vec<RegisterDef> = [
            ("r0", 0, 8),
            ("r1", 8, 8),
            ("a0", 16, 8),
            ("a1", 24, 8),
            ("SP", 32, 8),
            ("PC", 40, 8),
        ]
        .into_iter()
        .map(|(n, o, s)| RegisterDef {
            name: n.into(),
            offset: o,
            size: s,
        })
        .collect();
        Arc::new(Self {
            info: IsaInfo {
                language_id: format!("reg:{arch:?}"),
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
                    SpaceDef {
                        id: CSREG,
                        name: "csreg".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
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
                user_ops: vec!["halt".into(), "ebreak".into()],
                program_counter: Some("PC".into()),
                stack_pointer: Some("SP".into()),
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                max_inst_len: 4,
                unique_base: 0,
                unique_mask: 0,
            },
        })
    }
}

impl Decoder for RegDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x3c; 32]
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
        // 0x01: 4-byte nop, 0x02: halt, 0x03: store [r0], r1 (1B) + store [r0+1], r1 (1B),
        // 0x04: write csreg[0x180*8] = r0 AND ebreak, 0x05: write [r0], r1 (4B)
        let (mnem, len, ops) = match op {
            0x01 => ("nop4", 4, vec![]),
            0x02 => (
                "hlt",
                1,
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
            ),
            0x03 => (
                "str2",
                1,
                vec![
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![vn_c(0, 4), vn_r(0, 8), vn_r(8, 1)],
                        target_space: Some(RAM),
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![vn_c(0, 4), vn_c(0x1000_0000, 8), vn_r(8, 1)],
                        target_space: Some(RAM),
                        user_op: None,
                    },
                ],
            ),
            0x04 => (
                "csr_brk",
                1,
                vec![
                    PcodeInst {
                        op: PcodeOp::Copy,
                        output: Some(Varnode {
                            space: CSREG,
                            offset: 0x180 * 8,
                            size: 8,
                        }),
                        inputs: vec![vn_r(0, 8)],
                        target_space: None,
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::CallOther,
                        output: None,
                        inputs: vec![vn_c(1, 4)],
                        target_space: None,
                        user_op: Some(UserOpId(1)),
                    },
                ],
            ),
            other => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad op {other:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len,
            mnemonic: mnem.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn fdt_underflow_riscv_image_size_and_align_overflow() {
    // Unmatched end_node() must fail finish().
    let mut fdt = FdtBuilder::new();
    fdt.begin_node("");
    fdt.end_node();
    fdt.end_node();
    assert!(fdt.finish().is_err());

    // RISC-V Image header image_size (.bss tail) is honored for kernel_size & RAM fit check.
    let mut rv_img = vec![0u8; 0x100];
    rv_img[8..16].copy_from_slice(&0x0020_0000u64.to_le_bytes()); // text_offset = 2 MiB
    rv_img[16..24].copy_from_slice(&0x0080_0000u64.to_le_bytes()); // image_size = 8 MiB
    rv_img[0x38..0x3c].copy_from_slice(&RISCV_IMAGE_MAGIC2.to_le_bytes());

    // Too small RAM (4 MiB < 2 MiB + 8 MiB) must be rejected.
    let mut mr_small =
        riscv64_virt_with_ram(RegDecoder::new(ArchId::Riscv64), 0x0040_0000).unwrap();
    assert!(
        load_riscv64_linux(
            &mut mr_small,
            &rv_img,
            "",
            None,
            riscv64_virt_map::RAM_BASE,
            0x0040_0000,
        )
        .is_err()
    );

    // 16 MiB RAM succeeds and kernel_size reflects 8 MiB (so DTB is placed at/after +10 MiB).
    let mut mr_ok = riscv64_virt_with_ram(RegDecoder::new(ArchId::Riscv64), 0x0100_0000).unwrap();
    let (bi, _) = load_riscv64_linux(
        &mut mr_ok,
        &rv_img,
        "",
        None,
        riscv64_virt_map::RAM_BASE,
        0x0100_0000,
    )
    .unwrap();
    assert_eq!(bi.kernel_size, 0x0080_0000);
    assert!(bi.boot_param_addr.unwrap() >= riscv64_virt_map::RAM_BASE + 0x00a0_0000);

    // Overflowing ram_base + ram_size is rejected (no saturating_add wraparound).
    let mut ma = aarch64_virt_with_ram(RegDecoder::new(ArchId::Aarch64), 0x0100_0000).unwrap();
    assert!(
        load_aarch64_linux(
            &mut ma,
            &[0u8; 0x80],
            "",
            None,
            u64::MAX - 0x100,
            0x1000,
            false
        )
        .is_err()
    );
}

#[test]
fn kmsan_copy_shadow_huge_len_and_kasan_scale6_cross_start() {
    let mut kmsan = KmsanHook::default();
    kmsan.mark_uninit(0x1000, 4, 0x42);
    kmsan.mark_uninit(0x2000, 2, 0x99);
    // Huge len runs in O(tracked) without OOM/hang and clears overwritten dst.
    kmsan.copy_shadow(0x1002, 0x1000, 1 << 40);
    assert_eq!(kmsan.check_read(0, 0x1000, 2).unwrap_err().origin, 0x42);
    assert_eq!(kmsan.check_read(0, 0x1002, 4).unwrap_err().origin, 0x42);
    assert!(kmsan.check_read(0, 0x2000, 2).is_ok()); // cleared by overlapping huge copy

    // u64::MAX copy from clean region clears cleanly in O(tracked).
    kmsan.copy_shadow(0x1000, 0x8000_0000_0000_0000, u64::MAX);
    assert_eq!(kmsan.uninit_bytes(), 0);

    // KASAN scale=6 (64-byte granule) partial count 20 classifies as PartialOutOfBounds,
    // and spans starting below region_start crossing into region_start are checked.
    assert_eq!(
        KasanBugKind::from_shadow(20),
        KasanBugKind::PartialOutOfBounds
    );
    let mut kasan = KasanShadowCheck::new(KasanConfig {
        shadow_offset: 0,
        shadow_scale: 6,
        region_start: 0x1000,
        region_end: 0x2000,
        max_reports: 16,
    });
    kasan.poison_local(0x1000, 64, 0xfa);
    let v = kasan.check_local(0x10, 0x0ffc, 8, false).unwrap_err();
    assert_eq!(v.addr, 0x1000);
    assert_eq!(v.kind, KasanBugKind::SlabOutOfBounds);
}

#[test]
fn csr_watchpoint_propagates_breakpoint_and_auto_attach_ignores_fetch_fault() {
    // Non-StepLimit exit (Breakpoint) on a CSR-watched instruction must NOT be swallowed.
    let dec = RegDecoder::new(ArchId::Riscv64);
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "rv"), dec).unwrap();
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.emu_mut()
        .mmu_mut()
        .map_range(
            Address::new(CSREG, 0),
            0x8000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
    chip.emu_mut()
        .mmu_mut()
        .set_watchpoint(Address::new(CSREG, 0x180 * 8), 8, false, true, true)
        .unwrap();
    chip.set_auto_sync_paging(true);
    chip.load_phys(0x1000, &[0x04]).unwrap(); // write satp + ebreak
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let ex = chip.run_instructions(10).unwrap();
    assert!(matches!(ex, SysExit::Breakpoint { .. }), "got {ex:?}");

    // Cross-page fetch fault (no Load/Store in decoded ops) must NOT auto-attach a stub.
    chip.set_mmio_stub_policy(MmioStubPolicy::auto_zero());
    chip.load_phys(0x1ffe, &[0x01, 0x01]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1ffe));
    let _ex2 = chip.run_instructions(10).unwrap();
    assert!(!chip.bus().contains(0x2000));
}

#[test]
fn captured_va_mapped_to_ram_does_not_misdispatch_to_mmio() {
    // Map VA 0x1000_0000 -> RAM PA 0x0012_0000, while UART sits at PA 0x1000_0000.
    // Writing VA 0x0020_0000 (mapped to UART PA 0x1000_0000) + VA 0x1000_0000 (mapped to RAM)
    // in one instruction must only write the UART byte, never the RAM byte.
    let dec = RegDecoder::new(ArchId::X86_64);
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "x86"), dec).unwrap();
    chip.map_ram(0x0010_0000, 0x0003_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.map_peripheral(0x1000_0000, Box::new(Uart16550::new("uart0", None)))
        .unwrap();

    let (pml4, pdpt, pd0, pt_code, pt_mmio, pt_ram) = (
        0x0010_1000u64,
        0x0010_2000,
        0x0010_3000,
        0x0010_4000,
        0x0010_5000,
        0x0010_7000,
    );
    let f = PTE_P | PTE_W | PTE_U;
    let w64 = |c: &mut Chip, a: u64, v: u64| c.load_phys(a, &v.to_le_bytes()).unwrap();
    w64(&mut chip, pml4, pdpt | f);
    w64(&mut chip, pdpt, pd0 | f);
    // pd0[0] -> pt_code: VA 0x0010_0000 (index 256) -> PA 0x0010_0000
    w64(&mut chip, pd0, pt_code | f);
    w64(&mut chip, pt_code + 256 * 8, 0x0010_0000 | f);
    // pd0[1] -> pt_mmio: VA 0x0020_0000 (index 0) -> PA 0x1000_0000 (UART)
    w64(&mut chip, pd0 + 8, pt_mmio | f);
    w64(&mut chip, pt_mmio, 0x1000_0000 | f);
    // pd0[128] -> pt_ram: VA 0x1000_0000 (index 0) -> PA 0x0012_0000 (RAM!)
    w64(&mut chip, pd0 + 128 * 8, pt_ram | f);
    w64(&mut chip, pt_ram, 0x0012_0000 | f);

    chip.load_phys(0x0010_0000, &[0x03, 0x02]).unwrap();
    chip.emu_mut().set_reg("r0", 0x0020_0000).unwrap();
    chip.emu_mut().set_reg("r1", u128::from(b'K')).unwrap();
    chip.set_translator(Some(ChipTranslator::from_x86(Arc::new(Mutex::new(
        X86Paging::new(pml4),
    )))));
    chip.emu_mut().set_pc(Address::new(RAM, 0x0010_0000));
    assert_eq!(chip.run_instructions(10).unwrap(), SysExit::Halted);
    let tx = chip
        .bus()
        .device_as::<Uart16550>(0x1000_0000)
        .unwrap()
        .tx_string();
    assert_eq!(tx, "K", "RAM store at VA 0x1000_0000 leaked into UART PA");
    let mut ram_b = [0u8; 1];
    chip.read_phys(0x0012_0000, &mut ram_b).unwrap();
    assert_eq!(ram_b[0], b'K');
}

#[test]
fn world_reset_clears_user_nodes_and_periph_snapshot_bounds() {
    let dec = RegDecoder::new(ArchId::X86_64);
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), &[0x02])
        .unwrap();
    emu.set_pc(Address::new(RAM, 0x1000));
    let mut unode = UserProcessChipNode::new(ChipId(0), "u0", emu);
    assert!(unode.send_ipc(b"hi".to_vec()));
    let mut world = WorldRuntime::new();
    world.add_user_node("u0", unode).unwrap();
    world.add_machine("m0", Machine::new()).unwrap();
    let _rep = world.run_quanta(2).unwrap();
    assert!(world.user_node("u0").unwrap().is_halted());
    world.reset().unwrap();
    assert!(!world.user_node("u0").unwrap().is_halted());
    assert_eq!(world.user_node_mut("u0").unwrap().pop_ipc(), None);

    // Reject trailing bytes / corrupt snapshots on IoApic, VirtioGpu, VirtualNetSwitch.
    let mut ioapic = IoApic::new("ioapic", 0);
    let txn = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    ioapic.write(0, &txn, &0u32.to_le_bytes()).unwrap();
    let mut bad = ioapic.snapshot().unwrap();
    bad.push(0);
    assert!(ioapic.restore(&bad).is_err());

    let mut gpu = VirtioGpu::new(4096, 4096);
    assert_eq!((gpu.width(), gpu.height()), (2048, 2048));
    assert!(gpu.restore(&[0xff]).is_err());

    let mut sw = VirtualNetSwitch::new("sw");
    assert!(sw.restore_bytes(&[0xff]).is_err());
}
