//! Tests for Wave-2 `G19` `attack` simulator, `G18` `ParallelMttcg`, `G29` `kmemleak` /
//! kernel-syms, `G23` `world_taint`, `code_paging_token` split, and board attachment helpers.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::PagePerm;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::mmu::{ChipTranslator, RiscvSv, SvMode};
use gndli_system::trust::SecurityState;
use gndli_system::{
    Chip, ChipConfig, ChipId, CtTrace, CtVerify, DmaToctouDetector, DmaTransferSpec, EccResult,
    GlitchKind, HsiaoEcc72, KernelSymsFormat, KmemleakTracker, Machine, ParallelMttcg, RevizorMrt,
    RowhammerModel, RowhammerPattern, SnapshotGlitchSweep, SparseTaintPlane, SpecTraceOp,
    SpeculationSim, StaleIotlbProbe, TransientKind, VcpuCluster, VcpuState, WeakMemEngine,
    WorldGateTaintPolicy, WorldRuntime, WorldTaintTracker, aarch64_virt_with_ram,
    attach_dart_iommu, attach_riscv_iommu, attach_virtio_gpu, attach_vtd_iommu,
    build_aarch64_virt_dtb, detect_kernel_syms_format, lookup_kernel_symbol, parse_system_map,
    riscv64_virt_with_ram, x86_64_pc_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

struct ToyDec {
    info: IsaInfo,
}

impl ToyDec {
    fn new(arch: ArchId) -> Arc<Self> {
        let regs = vec![
            RegisterDef {
                name: "r0".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "SP".into(),
                offset: 8,
                size: 8,
            },
            RegisterDef {
                name: "PC".into(),
                offset: 16,
                size: 8,
            },
        ];
        Arc::new(Self {
            info: IsaInfo {
                language_id: format!("w2:{arch:?}"),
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
                user_ops: vec!["halt".into()],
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

impl Decoder for ToyDec {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x91; 32]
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
        // 0x00=nop, 0x01=r0+=1, 0x02=halt
        let ops = match op {
            0x00 => vec![],
            0x01 => vec![PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(Varnode {
                    space: REG,
                    offset: 0,
                    size: 8,
                }),
                inputs: vec![
                    Varnode {
                        space: REG,
                        offset: 0,
                        size: 8,
                    },
                    Varnode {
                        space: CONST,
                        offset: 1,
                        size: 8,
                    },
                ],
                target_space: None,
                user_op: None,
            }],
            0x02 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![Varnode {
                    space: CONST,
                    offset: 0,
                    size: 4,
                }],
                target_space: None,
                user_op: Some(UserOpId(0)),
            }],
            other => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad op {other:#x}"),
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

#[test]
fn hsiao_ecc_rowhammer_speculation_toctou_weakmem_iotlb_ct_revizor() {
    // Exhaustive single-bit correction across all 72 bits + double-bit detection.
    let word = 0xdead_beef_cafe_1234u64;
    let chk = HsiaoEcc72::encode(word);
    assert_eq!(HsiaoEcc72::decode(word, chk), EccResult::Clean(word));
    for b in 0..64u8 {
        match HsiaoEcc72::decode(word ^ (1u64 << b), chk) {
            EccResult::CorrectedSingle {
                data, bit_index, ..
            } => {
                assert_eq!(data, word);
                assert_eq!(bit_index, b);
            }
            other => panic!("bit {b}: expected CorrectedSingle, got {other:?}"),
        }
    }
    for b in 0..8u8 {
        match HsiaoEcc72::decode(word, chk ^ (1u8 << b)) {
            EccResult::CorrectedSingle {
                data, bit_index, ..
            } => {
                assert_eq!(data, word);
                assert_eq!(bit_index, 64 + b);
            }
            other => panic!("check bit {b}: expected CorrectedSingle, got {other:?}"),
        }
    }
    assert!(matches!(
        HsiaoEcc72::decode(word ^ (1 << 3) ^ (1 << 41), chk),
        EccResult::Uncorrectable { .. }
    ));

    // Rowhammer patterns
    for pat in [
        RowhammerPattern::SingleSided,
        RowhammerPattern::DoubleSided,
        RowhammerPattern::HalfDouble,
        RowhammerPattern::Blacksmith,
        RowhammerPattern::Drama,
    ] {
        let mut rh = RowhammerModel::new(pat, 100);
        assert!(rh.activate(10, 100).iter().any(|f| f.victim_row == 11));
        assert!(!rh.flips().is_empty());
    }

    // SpeculationSim (including window=1 adjacent load)
    let sim1 = SpeculationSim::new(1);
    assert_eq!(
        sim1.scan(&[
            SpecTraceOp::CondBranch { pc: 0x100 },
            SpecTraceOp::Load {
                pc: 0x104,
                secret_dependent_addr: true,
            },
        ])
        .len(),
        1
    );
    assert!(
        SpeculationSim::new(0)
            .scan(&[
                SpecTraceOp::CondBranch { pc: 0x100 },
                SpecTraceOp::Load {
                    pc: 0x104,
                    secret_dependent_addr: true,
                },
            ])
            .is_empty()
    );
    let sim = SpeculationSim::new(3);
    let leaky = sim.scan(&[
        SpecTraceOp::CondBranch { pc: 0x100 },
        SpecTraceOp::Load {
            pc: 0x104,
            secret_dependent_addr: true,
        },
    ]);
    assert_eq!(leaky.len(), 1);
    assert_eq!(leaky[0].kind, TransientKind::SpectreV1);
    let safe = sim.scan(&[
        SpecTraceOp::CondBranch { pc: 0x100 },
        SpecTraceOp::Barrier,
        SpecTraceOp::Load {
            pc: 0x108,
            secret_dependent_addr: true,
        },
    ]);
    assert!(safe.is_empty());

    // DMA-TOCTOU
    let mut toctou = DmaToctouDetector::new();
    assert!(toctou.record_cpu_read(0x10, 0x5000, 1).is_none());
    toctou.record_dma_write(0x5000);
    let f = toctou.record_cpu_read(0x14, 0x5000, 2).unwrap();
    assert_eq!((f.first_val, f.second_val), (1, 2));

    // WeakMemEngine store-buffer forwarding (TSO SB litmus)
    let mut wm = WeakMemEngine::new();
    wm.push_store(ChipId(0), 0x100, 1);
    wm.push_store(ChipId(1), 0x108, 1);
    assert_eq!(wm.load_forwarded(ChipId(0), 0x100), 1);
    assert_eq!(wm.load_forwarded(ChipId(0), 0x108), 0); // buffered, not yet visible
    assert_eq!(wm.load_forwarded(ChipId(1), 0x100), 0);
    wm.fence(ChipId(0));
    assert_eq!(wm.load_forwarded(ChipId(1), 0x100), 1);

    // StaleIotlbProbe
    let mut iotlb = StaleIotlbProbe::default();
    iotlb.record_fill(1, 0x1000, 0x9000);
    assert_eq!(iotlb.check_dma(1, 0x1000), None);
    iotlb.record_unmap(1, 0x1000);
    assert_eq!(iotlb.check_dma(1, 0x1000), Some(0x9000));
    iotlb.record_tlbi(Some((1, 0x1000)));
    assert_eq!(iotlb.check_dma(1, 0x1000), None);

    // CtVerify & RevizorMrt
    let t1 = CtTrace {
        pcs: vec![1, 2],
        mem_addrs: vec![0x10],
    };
    let t2 = CtTrace {
        pcs: vec![1, 2],
        mem_addrs: vec![0x20],
    };
    assert!(CtVerify::verify(&t1, &t1).is_none());
    let leak = CtVerify::verify(&t1, &t2).unwrap();
    assert!(!leak.is_control_flow && leak.left == 0x10 && leak.right == 0x20);
    let h = [0xaa; 32];
    let viol = RevizorMrt::check(&[h, h], &[t1, t2]).unwrap();
    assert_eq!((viol.input_a, viol.input_b), (0, 1));
}

#[test]
fn glitch_sweep_mttcg_kmemleak_world_taint_and_code_token() {
    // SnapshotGlitchSweep: flip bit 0 of r0 (or skip halt) so r0 reaches 2.
    let dec = ToyDec::new(ArchId::X86_64);
    let mut m = Machine::new();
    let mut c = Chip::new(ChipConfig::new(ChipId(0), "c0"), dec.clone()).unwrap();
    c.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    c.load_phys(0x1000, &[0x01, 0x02, 0x01, 0x02]).unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x1000));
    m.add_chip(c).unwrap();
    let hits = SnapshotGlitchSweep::run(
        &mut m,
        ChipId(0),
        3,
        10,
        &[GlitchKind::InstructionSkip { insn_len: 1 }],
        |mach| mach.chip(ChipId(0)).unwrap().emu().get_reg("r0").unwrap() == 2,
    )
    .unwrap();
    assert!(hits.iter().any(|h| h.step_offset == 1 && h.pc == 0x1001));
    // Machine restored to baseline after sweep (including on error).
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().get_reg("r0").unwrap(), 0);
    assert!(
        SnapshotGlitchSweep::run(
            &mut m,
            ChipId(99),
            1,
            1,
            &[GlitchKind::InstructionSkip { insn_len: 1 }],
            |_| false,
        )
        .is_err()
    );
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().get_reg("r0").unwrap(), 0);
    let _ttd = m.start_ttd(1).unwrap();
    let mut mttcg_via_machine = Machine::new_parallel_mttcg();
    assert_eq!(mttcg_via_machine.vcpu_count(), 0);
    mttcg_via_machine.sync_cluster_topology(&VcpuCluster::new(100));

    // ParallelMttcg (2 OS threads, secondary brought up via power_on_vcpu)
    let make_chip = |id: u16| {
        let mut ch = Chip::new(ChipConfig::new(ChipId(id), format!("v{id}")), dec.clone()).unwrap();
        ch.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        ch.load_phys(0x1000, &[0x01, 0x01, 0x01, 0x02]).unwrap();
        ch.emu_mut().set_pc(Address::new(RAM, 0x1000));
        ch
    };
    let mut mttcg = ParallelMttcg::new();
    let cluster = VcpuCluster::new(100);
    mttcg.sync_cluster_topology(&cluster);
    mttcg.add_vcpu(0, make_chip(0), VcpuState::Running).unwrap();
    mttcg.add_vcpu(1, make_chip(1), VcpuState::Off).unwrap();
    mttcg.power_on_vcpu(1, 0x1000).unwrap();
    let rep = mttcg.run_rounds(5, 2).unwrap();
    assert_eq!(rep.per_vcpu_state[&0], VcpuState::Halted);
    assert_eq!(rep.per_vcpu_state[&1], VcpuState::Halted);
    assert_eq!(mttcg.vcpu(0).unwrap().emu().get_reg("r0").unwrap(), 3);
    assert_eq!(mttcg.vcpu(1).unwrap().emu().get_reg("r0").unwrap(), 3);

    // KmemleakTracker + kernel-syms 4-byte magic detection
    let mut km = KmemleakTracker::new(8);
    km.add_root(0x1000, 16);
    assert!(km.alloc(0x1200, 32, 0xaaa, 1)); // reachable via root (interior ptr +8)
    assert!(km.alloc(0x1300, 32, 0xbbb, 1)); // leaked
    let chip0 = m.chip_mut(ChipId(0)).unwrap();
    chip0.load_phys(0x1000, &0x1208u64.to_le_bytes()).unwrap();
    let scan = chip0.scan_kmemleak(&km, &[]);
    assert_eq!(scan.reachable_count, 1);
    assert_eq!(scan.leaks.len(), 1);
    assert_eq!(scan.leaks[0].addr, 0x1300);

    assert_eq!(
        detect_kernel_syms_format(b"\x7fELF..."),
        KernelSymsFormat::Elf
    );
    assert_eq!(
        detect_kernel_syms_format(&[0x1f, 0x8b, 0x08]),
        KernelSymsFormat::GzipCompressed
    );
    assert_eq!(
        detect_kernel_syms_format(&[0x9f, 0xeb, 1, 0]),
        KernelSymsFormat::Btf
    );
    let smap = "ffffffff80001000 T _start\nffffffff80002000 T start_kernel [core]\n";
    assert_eq!(
        detect_kernel_syms_format(smap.as_bytes()),
        KernelSymsFormat::SystemMap
    );
    assert_eq!(
        detect_kernel_syms_format(format!("\n  \n{smap}").as_bytes()),
        KernelSymsFormat::SystemMap
    );
    // Page-aligned scan: root straddling into unmapped 0x2000 still scans mapped prefix 0x1ff0..0x2000.
    let mut km_page = KmemleakTracker::new(8);
    km_page.add_root(0x1ff0, 32);
    assert!(km_page.alloc(0x1400, 16, 0xccc, 1));
    chip0.load_phys(0x1ff0, &0x1400u64.to_le_bytes()).unwrap();
    let scan_page = chip0.scan_kmemleak(&km_page, &[]);
    assert_eq!(scan_page.reachable_count, 1);
    assert!(scan_page.leaks.is_empty());
    let syms = parse_system_map(smap, 64);
    let (sym, off) = lookup_kernel_symbol(&syms, 0xffff_ffff_8000_2014).unwrap();
    assert_eq!(
        (sym.name.as_str(), off, sym.module.as_deref()),
        ("start_kernel", 0x14, Some("core"))
    );

    // WorldTaintTracker (audit + strict NS -> Secure denial)
    let mut src = SparseTaintPlane::new();
    let mut dst = SparseTaintPlane::new();
    src.taint_range(0x100, 4, 0x0f);
    let mut strict = WorldTaintTracker::new(WorldGateTaintPolicy::strict_world_gate());
    let spec = DmaTransferSpec {
        stream_id: 1,
        is_write: true,
        from_security: SecurityState::NonSecure,
        to_security: SecurityState::Secure,
        src_addr: 0x100,
        dst_addr: 0x200,
        len: 4,
    };
    assert!(WorldRuntime::propagate_dma_taint(&mut strict, spec, &src, &mut dst).is_err());
    assert!(dst.is_empty());
    let mut audit = WorldTaintTracker::default();
    let ev = WorldRuntime::propagate_dma_taint(&mut audit, spec, &src, &mut dst)
        .unwrap()
        .unwrap();
    assert_eq!((ev.tainted_bytes, ev.combined_mask), (4, 0x0f));
    assert_eq!(dst.get(0x202), 0x0f);

    // Board attach helpers
    let mut ma = aarch64_virt_with_ram(ToyDec::new(ArchId::Aarch64), 0x10_0000).unwrap();
    attach_virtio_gpu(&mut ma, ChipId(0), 0x0a01_4000, Some(52), 64, 64).unwrap();
    attach_dart_iommu(&mut ma, ChipId(0), "dart0", 0x0906_0000, 12).unwrap();
    let mut mr = riscv64_virt_with_ram(ToyDec::new(ArchId::Riscv64), 0x10_0000).unwrap();
    attach_riscv_iommu(&mut mr, ChipId(0), "rvi0", 0x0300_0000).unwrap();
    let mut mx = x86_64_pc_with_ram(ToyDec::new(ArchId::X86_64), 0x10_0000).unwrap();
    attach_vtd_iommu(&mut mx, ChipId(0), "vtd0", 0xfed9_0000).unwrap();

    // RISC-V code_paging_token ignores SUM/MXR flips while paging_token changes!
    let sv = Arc::new(Mutex::new(RiscvSv::new(RiscvSv::encode_satp(
        SvMode::Sv39,
        1,
        0x80000,
    ))));
    let tr = ChipTranslator::from_riscv(Arc::clone(&sv));
    let (pt0, ct0) = (tr.paging_token(), tr.code_paging_token());
    sv.lock().unwrap().sum = true;
    assert_ne!(tr.paging_token(), pt0);
    assert_eq!(tr.code_paging_token(), ct0);
    sv.lock().unwrap().satp = RiscvSv::encode_satp(SvMode::Sv39, 2, 0x80000);
    let ct1 = tr.code_paging_token();
    assert_ne!(ct1, ct0);
    // Simultaneous satp bit-1 and enforce_pmp flip must not trivially cancel.
    {
        let mut g = sv.lock().unwrap();
        g.satp ^= 1 << 1;
        g.enforce_pmp = !g.enforce_pmp;
    }
    assert_ne!(tr.code_paging_token(), ct1);

    // EL2 AArch64 DTB includes GICv3 maintenance interrupt PPI 9 (<1 9 0x04>); EL1 omits it.
    let ppi9_be: [u8; 12] = [0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0, 4];
    let dtb_el1 = build_aarch64_virt_dtb(0x4000_0000, 0x100_0000, 1, "", None, true).unwrap();
    let dtb_el2 = build_aarch64_virt_dtb(0x4000_0000, 0x100_0000, 1, "", None, false).unwrap();
    assert!(!dtb_el1.windows(12).any(|w| w == ppi9_be));
    assert!(dtb_el2.windows(12).any(|w| w == ppi9_be));

    // x86_64 8259A PIC ICW1..4 vector base remapping, PIT IRQ 0, COM1 IRQ 4, and LAPIC vector.
    let mut iop = gndli_system::IoPortRouter::new();
    iop.port_out(0x20, 1, 0x11); // ICW1: init + ICW4 needed (cascade)
    iop.port_out(0x21, 1, 0x30); // ICW2: master vector base = 0x30
    iop.port_out(0x21, 1, 0x04); // ICW3: slave on IRQ2
    iop.port_out(0x21, 1, 0x01); // ICW4: 8086 mode
    iop.port_out(0x21, 1, 0xee); // OCW1: unmask IRQ0 (PIT) and IRQ4 (COM1)
    iop.tick(gndli_system::SimTime::from_ms(100)); // 100 ms -> PIT wrap
    assert_eq!(iop.take_pending_pic_vector(), Some(0x30));
    iop.port_out(0x3f9, 1, 0x02); // COM1 IER_ETBEI -> THRE IRQ 4
    assert!(iop.has_pending_pic_irq());
    assert_eq!(iop.take_pending_pic_vector(), Some(0x34));
    iop.port_out(0x3f9, 1, 0x00);
    assert!(!iop.has_pending_pic_irq());

    // `arm_virt` preset, DTB builder, and `load_arm_linux`.
    let mut marm = gndli_system::arm_virt_with_ram(ToyDec::new(ArchId::Arm), 0x0400_0000).unwrap();
    let img = vec![0x00u8; 0x1000];
    let bi = gndli_system::load_arm_linux(
        &mut marm,
        &img,
        "console=ttyAMA0",
        Some(b"initrd"),
        gndli_system::arm_virt_map::RAM_BASE,
        0x0400_0000,
    )
    .unwrap();
    assert_eq!(
        bi.entry_pc,
        gndli_system::arm_virt_map::RAM_BASE + gndli_system::ARM_IMAGE_TEXT_OFFSET
    );
    assert!(bi.boot_param_addr.is_some());
    assert!(bi.initrd_range.is_some());
    let adtb = gndli_system::build_arm_virt_dtb(
        gndli_system::arm_virt_map::RAM_BASE,
        0x0400_0000,
        1,
        "ok",
        None,
    )
    .unwrap();
    assert_eq!(&adtb[0..4], &gndli_system::FDT_MAGIC.to_be_bytes());
}
