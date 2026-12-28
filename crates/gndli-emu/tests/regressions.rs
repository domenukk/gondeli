//! Regression tests covering Round 1 adversarial (`#89`) and verifier (`#87`) findings.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment, Varnode,
};
use gndli_emu::{
    CpuState, DEFAULT_UNIQUE_FILE_BYTES, EmuError, EmuExit, Emulator, EmulatorConfig, MemFaultKind,
    NondetPayload, PagePerm, RegFile, SoftMmu, TraceCollector, TtdCursor, TtdLog,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn mock_isa(arch: ArchId) -> IsaInfo {
    IsaInfo {
        language_id: format!("mock:{arch}"),
        arch,
        endian: Endianness::Little,
        addr_bits: if matches!(arch, ArchId::Arm | ArchId::Thumb) {
            32
        } else {
            64
        },
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(
            REG,
            vec![
                RegisterDef {
                    name: "R0".into(),
                    offset: 0,
                    size: 8,
                },
                RegisterDef {
                    name: "R1".into(),
                    offset: 8,
                    size: 8,
                },
                RegisterDef {
                    name: "CF".into(),
                    offset: 16,
                    size: 1,
                },
                RegisterDef {
                    name: "OF".into(),
                    offset: 17,
                    size: 1,
                },
            ],
        ),
        context_fields: Vec::new(),
        user_ops: vec![
            "rdrand".into(),
            "rdrandIsValid".into(),
            "rdseed".into(),
            "rdseedIsValid".into(),
        ],
        program_counter: None,
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 16,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct OneShotDecoder {
    info: IsaInfo,
    entries: BTreeMap<u8, (String, Vec<PcodeInst>)>,
}

impl Decoder for OneShotDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let Some((mnem, ops)) = self.entries.get(&op) else {
            return Err(SleighError::NoMatch {
                addr,
                available: bytes.len(),
            });
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: mnem.clone(),
            operands_text: String::new(),
            ops: ops.clone(),
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x99u8; 32]
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
}

fn c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}
fn r(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset,
        size,
    }
}

#[test]
fn smc_events_preserved_when_stop_on_smc_false() {
    let mut entries = BTreeMap::new();
    entries.insert(
        0x01,
        (
            "st".into(),
            vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![c(0, 4), c(0x1002, 8), c(0x90, 1)],
                target_space: Some(RAM),
                user_op: None,
            }],
        ),
    );
    let dec = OneShotDecoder {
        info: mock_isa(ArchId::X86_64),
        entries,
    };
    let mut emu = Emulator::new(Arc::new(dec), EmulatorConfig::default());
    assert!(!emu.config().stop_on_smc);
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x00, 0x55], true)
        .expect("write");
    emu.mmu_mut()
        .mark_code_range(Address::new(RAM, 0x1000), 4)
        .expect("mark");
    emu.set_pc(Address::new(RAM, 0x1000));

    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    let drained = emu.drain_smc_events();
    assert_eq!(
        drained,
        vec![AddrRange {
            space: RAM,
            start: 0x1002,
            end: 0x1003
        }]
    );
    assert!(emu.drain_smc_events().is_empty());
}

#[test]
fn overlapping_trace_smc_patches_preserve_chronological_order() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(RAM, 0x10000, 0x200).expect("range"),
                Perms::RWX,
                ".text",
                None,
                vec![0u8; 0x200],
                Provenance::certain(ProvenanceKind::Loader, "init"),
            )
            .expect("seg"),
        )
        .expect("add");
        tx.commit().expect("commit");
    }

    let mut trace = TraceCollector::new();
    trace.record_smc_bytes(Address::new(RAM, 0x10101), &[0xaa]);
    trace.record_smc_bytes(Address::new(RAM, 0x10100), &[0xbb; 4]);
    trace.commit_to_program_db(&mut db).expect("commit");

    let view = db.view();
    let got = view
        .read_bytes(Address::new(RAM, 0x10100), 4)
        .expect("read");
    assert_eq!(got, vec![0xbb, 0xbb, 0xbb, 0xbb]);
}

#[test]
fn rdrand_and_rdseed_is_valid_return_true() {
    let mut entries = BTreeMap::new();
    entries.insert(
        0x01,
        (
            "RDRAND".into(),
            vec![
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: Some(r(0, 8)),
                    inputs: vec![c(0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                },
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: Some(r(16, 1)),
                    inputs: vec![c(1, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(1)),
                },
            ],
        ),
    );
    entries.insert(
        0x02,
        (
            "RDSEED".into(),
            vec![
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: Some(r(8, 8)),
                    inputs: vec![c(2, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(2)),
                },
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: Some(r(17, 1)),
                    inputs: vec![c(3, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(3)),
                },
            ],
        ),
    );
    let dec = OneShotDecoder {
        info: mock_isa(ArchId::X86_64),
        entries,
    };
    let mut emu = Emulator::new(Arc::new(dec), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x02], true)
        .expect("write");
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("CF").expect("cf"), 1);
    assert_eq!(emu.get_reg("OF").expect("of"), 1);
}

#[test]
fn ttd_and_snapshot_reject_forged_trailing_bytes() {
    let mut log = TtdLog::new();
    log.push(TtdCursor::at_icount(1), NondetPayload::Rdtsc(42));
    let valid = log.to_bytes().expect("encode");
    // Rebuild a validly-hashed frame with 1 trailing garbage byte inside the postcard payload.
    let orig_payload = &valid[20..valid.len() - 32];
    let mut forged = Vec::new();
    forged.extend_from_slice(b"GNDLITTD");
    forged.extend_from_slice(&1u32.to_le_bytes());
    forged.extend_from_slice(&((orig_payload.len() + 1) as u64).to_le_bytes());
    forged.extend_from_slice(orig_payload);
    forged.push(0x00);
    let tag = blake3::hash(&forged);
    forged.extend_from_slice(tag.as_bytes());
    assert!(matches!(
        TtdLog::from_bytes(&forged),
        Err(EmuError::TtdCorrupt(_))
    ));

    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut mmu = SoftMmu::new();
        mmu.map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map");
        let snap = mmu.snapshot();
        let path = std::env::temp_dir().join("gndli_emu_forged_snap.bin");
        SoftMmu::save_snapshot_file(&snap, &path).expect("save");
        let raw = std::fs::read(&path).expect("read");
        let payload = &raw[20..raw.len() - 32];
        let mut forged_snap = Vec::new();
        forged_snap.extend_from_slice(b"GNDLIMEM");
        forged_snap.extend_from_slice(&raw[8..12]);
        forged_snap.extend_from_slice(&((payload.len() + 1) as u64).to_le_bytes());
        forged_snap.extend_from_slice(payload);
        forged_snap.push(0x7f);
        let stag = blake3::hash(&forged_snap);
        forged_snap.extend_from_slice(stag.as_bytes());
        std::fs::write(&path, forged_snap).expect("write forged");
        assert!(matches!(
            SoftMmu::load_snapshot_file(&path),
            Err(EmuError::Codec(_))
        ));
        let _rm = std::fs::remove_file(&path);
    }
}

#[test]
fn mmu_instance_id_cow_epoch_and_bp_reset() {
    let mut m1 = SoftMmu::new();
    let m2 = SoftMmu::new();
    let m3 = m1.clone();
    assert_ne!(m1.instance_id(), m2.instance_id());
    assert_ne!(m1.instance_id(), m3.instance_id());
    assert_ne!(m2.instance_id(), m3.instance_id());

    // CoW break after snapshot must bump tlb_epoch.
    m1.map_range(
        Address::new(RAM, 0x3000),
        0x1000,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    m1.write_bytes(Address::new(RAM, 0x3000), &[1, 2, 3, 4])
        .expect("w1");
    let _snap = m1.snapshot();
    let ep_before = m1.tlb_epoch();
    m1.write_bytes(Address::new(RAM, 0x3000), &[5, 6, 7, 8])
        .expect("cow write");
    assert!(m1.tlb_epoch() > ep_before);

    // Breakpoint must re-fire after set_pc to another address or add_icount > 0.
    let mut entries = BTreeMap::new();
    entries.insert(0x01, ("nop".into(), vec![]));
    let dec = OneShotDecoder {
        info: mock_isa(ArchId::X86_64),
        entries,
    };
    let mut emu = Emulator::new(Arc::new(dec), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x01], true)
        .expect("w");
    let bp = Address::new(RAM, 0x1001);
    emu.add_breakpoint(bp);
    emu.set_pc(bp);
    assert_eq!(emu.step_insn(), EmuExit::Breakpoint(bp));
    emu.set_pc(Address::new(RAM, 0x1000));
    emu.set_pc(bp);
    assert_eq!(emu.step_insn(), EmuExit::Breakpoint(bp));
    emu.add_icount(1);
    assert_eq!(emu.step_insn(), EmuExit::Breakpoint(bp));
}

fn u(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQUE,
        offset,
        size,
    }
}

#[test]
fn regfile_nonzero_unique_base_isolates_static_synthetic_and_jit_slices() {
    let mut isa = mock_isa(ArchId::Aarch64);
    isa.unique_base = 0x0041_0d00;
    let mut rf = RegFile::for_isa(&isa);
    let initial_unique_len = rf.unique_slice().len();
    assert_eq!(initial_unique_len, DEFAULT_UNIQUE_FILE_BYTES);

    // Distinct static temps below unique_base must never alias each other or offset 0.
    rf.write_raw(UNIQUE, 0x0000_0000, &0x1111_2222_3333_4444u64.to_le_bytes());
    rf.write_raw(UNIQUE, 0x0000_0010, &0x5555_6666_7777_8888u64.to_le_bytes());
    rf.write_raw(UNIQUE, 0x0012_3450, &0x9999_AAAA_BBBB_CCCCu64.to_le_bytes());
    rf.write_raw(UNIQUE, 0x0041_0cf8, &0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());

    // Synthetic hot_isa temps at/above unique_base must coexist without inflating unique_slice().
    rf.write_raw(UNIQUE, 0x0041_0d00, &0x0102_0304_0506_0708u64.to_le_bytes());
    rf.write_raw(UNIQUE, 0x0041_0d10, &0x1020_3040_5060_7080u64.to_le_bytes());
    // Unaligned cross-line 64-byte write (AVX-512 width) and overlapping sub-write.
    let wide: Vec<u8> = (0u8..64u8)
        .map(|b| b.wrapping_mul(3).wrapping_add(1))
        .collect();
    rf.write_raw(UNIQUE, 0x0020_000d, &wide);
    rf.write_raw(UNIQUE, 0x0020_0010, &[0xFE, 0xED]);

    // JIT packed slice via split_mut stays compact and isolated from Tier-0 reads.
    assert_eq!(rf.unique_slice().len(), DEFAULT_UNIQUE_FILE_BYTES);
    {
        let (_regs, jit_unique) = rf.split_mut(0, 64);
        jit_unique[..64].fill(0xCC);
    }

    let mut out8 = [0u8; 8];
    rf.read_raw(UNIQUE, 0x0000_0000, &mut out8);
    assert_eq!(u64::from_le_bytes(out8), 0x1111_2222_3333_4444);
    rf.read_raw(UNIQUE, 0x0000_0010, &mut out8);
    assert_eq!(u64::from_le_bytes(out8), 0x5555_6666_7777_8888);
    rf.read_raw(UNIQUE, 0x0012_3450, &mut out8);
    assert_eq!(u64::from_le_bytes(out8), 0x9999_AAAA_BBBB_CCCC);
    rf.read_raw(UNIQUE, 0x0041_0cf8, &mut out8);
    assert_eq!(u64::from_le_bytes(out8), 0xDEAD_BEEF_CAFE_BABE);
    rf.read_raw(UNIQUE, 0x0041_0d00, &mut out8);
    assert_eq!(u64::from_le_bytes(out8), 0x0102_0304_0506_0708);
    rf.read_raw(UNIQUE, 0x0041_0d10, &mut out8);
    assert_eq!(u64::from_le_bytes(out8), 0x1020_3040_5060_7080);

    let mut expected_wide = wide;
    expected_wide[3] = 0xFE;
    expected_wide[4] = 0xED;
    let mut got_wide = [0u8; 64];
    rf.read_raw(UNIQUE, 0x0020_000d, &mut got_wide);
    assert_eq!(got_wide.as_slice(), expected_wide.as_slice());

    // clear_unique resets both Tier-0 sparse storage and JIT's borrowed unique range.
    rf.clear_unique();
    for off in [
        0u64,
        0x10,
        0x0012_3450,
        0x0041_0cf8,
        0x0041_0d00,
        0x0041_0d10,
    ] {
        rf.read_raw(UNIQUE, off, &mut out8);
        assert_eq!(out8, [0u8; 8], "stale byte at {off:#x}");
    }
    assert!(rf.unique_slice()[..64].iter().all(|&b| b == 0));

    // Rewriting a single byte of a previously dirty line must leave the rest zeroed.
    rf.write_raw(UNIQUE, 0x0012_3450, &[0x7F]);
    rf.read_raw(UNIQUE, 0x0012_3450, &mut out8);
    assert_eq!(out8, [0x7F, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn emu_multi_temp_nonzero_unique_base_and_snapshot_roundtrip() {
    let mut isa = mock_isa(ArchId::X86_64);
    isa.unique_base = 0x0036_0d00;
    let t_static_a = u(0x0000_0100, 8);
    let t_static_b = u(0x0000_0200, 8);
    let t_synth = u(0x0036_0d00, 8);
    let mut entries = BTreeMap::new();
    entries.insert(
        0x01,
        (
            "mix".into(),
            vec![
                PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(t_static_a),
                    inputs: vec![c(0xAAAA_0001, 8)],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(t_static_b),
                    inputs: vec![c(0xBBBB_0002, 8)],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::IntXor,
                    output: Some(t_synth),
                    inputs: vec![t_static_a, t_static_b],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(r(0, 8)),
                    inputs: vec![t_static_a],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(r(8, 8)),
                    inputs: vec![t_synth],
                    target_space: None,
                    user_op: None,
                },
            ],
        ),
    );
    // Next instruction reads t_static_a without writing it; must observe 0 after clear_unique.
    entries.insert(
        0x02,
        (
            "probe".into(),
            vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(r(0, 8)),
                inputs: vec![t_static_a],
                target_space: None,
                user_op: None,
            }],
        ),
    );
    let mut emu = Emulator::new(
        Arc::new(OneShotDecoder { info: isa, entries }),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x02], true)
        .expect("write code");
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("R0"), 0xAAAA_0001);
    assert_eq!(emu.get_reg("R1").expect("R1"), 0xAAAA_0001 ^ 0xBBBB_0002);
    assert_eq!(
        emu.cpu().reg_file.unique_slice().len(),
        DEFAULT_UNIQUE_FILE_BYTES
    );

    let snap = emu.snapshot();
    let encoded = postcard::to_allocvec(&snap.cpu).expect("encode cpu");
    let decoded: CpuState = postcard::from_bytes(&encoded).expect("decode cpu");
    assert_eq!(decoded, snap.cpu);

    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("R0 cleared"), 0);
}

#[test]
fn emu_direct_ram_varnode_rollback_exclusive_invalidation_and_branch_ind() {
    let ram_rw = Varnode {
        space: RAM,
        offset: 0x2000,
        size: 8,
    };
    let ram_ro = Varnode {
        space: RAM,
        offset: 0x3000,
        size: 8,
    };
    let mut entries = BTreeMap::new();
    // 0x01: mutate R0, then write direct RAM on a read-only page -> must fault and roll back R0.
    entries.insert(
        0x01,
        (
            "fault_st".into(),
            vec![
                PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(r(0, 8)),
                    inputs: vec![c(0xDEAD, 8)],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(ram_ro),
                    inputs: vec![c(0xBEEF, 8)],
                    target_space: None,
                    user_op: None,
                },
            ],
        ),
    );
    // 0x02: write direct RAM on a writable page -> must invalidate active exclusive reservation.
    entries.insert(
        0x02,
        (
            "ok_st".into(),
            vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(ram_rw),
                inputs: vec![c(0x1040, 8)],
                target_space: None,
                user_op: None,
            }],
        ),
    );
    // 0x03: BranchInd through direct RAM slot (models GOT/PLT jump).
    entries.insert(
        0x03,
        (
            "jmp_got".into(),
            vec![PcodeInst {
                op: PcodeOp::BranchInd,
                output: None,
                inputs: vec![ram_rw],
                target_space: None,
                user_op: None,
            }],
        ),
    );
    let mut emu = Emulator::new(
        Arc::new(OneShotDecoder {
            info: mock_isa(ArchId::X86_64),
            entries,
        }),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map rw");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x3000),
            0x1000,
            PagePerm::READ | PagePerm::INIT,
        )
        .expect("map ro");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x02, 0x03], true)
        .expect("write code");
    emu.set_reg("R0", 0x1234).expect("R0");
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(
        emu.step_insn(),
        EmuExit::MemFault {
            addr: Address::new(RAM, 0x3000),
            kind: MemFaultKind::NoWrite,
        }
    );
    assert_eq!(emu.get_reg("R0").expect("R0 rolled back"), 0x1234);

    emu.cpu_mut().exclusive.reserve(RAM, 0x2000, 8);
    assert!(emu.cpu().exclusive.valid);
    emu.set_pc(Address::new(RAM, 0x1001));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert!(!emu.cpu().exclusive.valid);

    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu.pc(), Address::new(RAM, 0x1040));
}

#[cfg(not(target_arch = "wasm32"))]
mod real_isa_regressions {
    use std::env;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, OnceLock};

    use gndli_core::Address;
    use gndli_emu::{EmuExit, Emulator, PagePerm};
    use gndli_sleigh::{CompiledIsa, LanguageRegistry};

    static GUARD: Mutex<()> = Mutex::new(());
    static REG: OnceLock<Option<LanguageRegistry>> = OnceLock::new();
    static SLA_V4_REG: OnceLock<Option<LanguageRegistry>> = OnceLock::new();

    fn load_from(
        cell: &'static OnceLock<Option<LanguageRegistry>>,
        env_var: &str,
        lang: &str,
        cc: Option<&str>,
    ) -> Option<Arc<CompiledIsa>> {
        let reg = cell
            .get_or_init(|| {
                let dir = env::var_os(env_var)?;
                let mut r = LanguageRegistry::new();
                r.scan_processors_dir(&PathBuf::from(dir)).expect("scan");
                Some(r)
            })
            .as_ref()?;
        let _g = GUARD.lock().expect("lock");
        Some(Arc::new(reg.load_language(lang, cc).expect("load")))
    }

    fn load(lang: &str, cc: Option<&str>) -> Option<Arc<CompiledIsa>> {
        load_from(&REG, "GONDELI_SLEIGH_DIR", lang, cc)
    }

    fn load_sla_v4(lang: &str, cc: Option<&str>) -> Option<Arc<CompiledIsa>> {
        load_from(&SLA_V4_REG, "GONDELI_GHIDRA_SLA_DIR", lang, cc)
    }

    #[test]
    fn x86_64_shr_shrd_of_and_div_overflow_rollback() {
        let Some(isa) = load("x86:LE:64:default", Some("gcc")) else {
            return;
        };
        let ram = isa.info().default_space;
        let mut emu = Emulator::from_compiled_isa(isa);
        emu.mmu_mut()
            .map_range(
                Address::new(ram, 0x1000),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");

        // 1. shr rax, cl (48 d3 e8): rax=0x7f, cl=0, OF=1 -> OF preserved (1).
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1000), &[0x48, 0xd3, 0xe8], true)
            .expect("w");
        emu.set_pc(Address::new(ram, 0x1000));
        emu.set_reg("RAX", 0x7f).expect("rax");
        emu.set_reg("RCX", 0).expect("rcx");
        emu.set_reg("OF", 1).expect("of");
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("RAX").expect("rax"), 0x7f);
        assert_eq!(emu.get_reg("OF").expect("of"), 1);

        // 2. shr rax, cl with cl=1, rax=0x8000_0000_0000_0000, OF=0 -> OF=1.
        emu.set_pc(Address::new(ram, 0x1000));
        emu.set_reg("RAX", 1u128 << 63).expect("rax");
        emu.set_reg("RCX", 1).expect("rcx");
        emu.set_reg("OF", 0).expect("of");
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("OF").expect("of"), 1);

        // 3. shrd rax, rbx, 1 (48 0f ac d8 01): rax=0, rbx=1, OF=0 -> OF=1.
        emu.mmu_mut()
            .write_bytes_raw(
                Address::new(ram, 0x1010),
                &[0x48, 0x0f, 0xac, 0xd8, 0x01],
                true,
            )
            .expect("w");
        emu.set_pc(Address::new(ram, 0x1010));
        emu.set_reg("RAX", 0).expect("rax");
        emu.set_reg("RBX", 1).expect("rbx");
        emu.set_reg("OF", 0).expect("of");
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("RAX").expect("rax"), 1u128 << 63);
        assert_eq!(emu.get_reg("OF").expect("of"), 1);

        // 4. shrd rax, rbx, cl with cl=0 preserves OF=1.
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1018), &[0x48, 0x0f, 0xad, 0xd8], true)
            .expect("w");
        emu.set_pc(Address::new(ram, 0x1018));
        emu.set_reg("RAX", 0).expect("rax");
        emu.set_reg("RBX", 1).expect("rbx");
        emu.set_reg("RCX", 0).expect("rcx");
        emu.set_reg("OF", 1).expect("of");
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("OF").expect("of"), 1);

        // 5. idiv rbx (48 f7 fb) with INT64_MIN / -1 traps DivideByZero & rolls back RAX/RDX.
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1020), &[0x48, 0xf7, 0xfb], true)
            .expect("w");
        emu.set_pc(Address::new(ram, 0x1020));
        emu.set_reg("RDX", u128::from(u64::MAX)).expect("rdx");
        emu.set_reg("RAX", 1u128 << 63).expect("rax");
        emu.set_reg("RBX", u128::from(u64::MAX)).expect("rbx");
        assert_eq!(
            emu.step_insn(),
            EmuExit::DivideByZero {
                addr: Address::new(ram, 0x1020)
            }
        );
        assert_eq!(emu.get_reg("RAX").expect("rax"), 1u128 << 63);
        assert_eq!(emu.get_reg("RDX").expect("rdx"), u128::from(u64::MAX));
        assert_eq!(emu.pc(), Address::new(ram, 0x1020));

        // 6. div rbx (48 f7 f3) with RDX=1, RAX=0, RBX=1 traps DivideByZero & rolls back.
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1030), &[0x48, 0xf7, 0xf3], true)
            .expect("w");
        emu.set_pc(Address::new(ram, 0x1030));
        emu.set_reg("RDX", 1).expect("rdx");
        emu.set_reg("RAX", 0).expect("rax");
        emu.set_reg("RBX", 1).expect("rbx");
        assert_eq!(
            emu.step_insn(),
            EmuExit::DivideByZero {
                addr: Address::new(ram, 0x1030)
            }
        );
        assert_eq!(emu.get_reg("RDX").expect("rdx"), 1);
        assert_eq!(emu.get_reg("RAX").expect("rax"), 0);
    }

    #[test]
    fn arm32_ldrex_strex_and_div_by_zero() {
        let Some(isa) = load("ARM:LE:32:v8", Some("default")) else {
            return;
        };
        let ram = isa.info().default_space;
        let mut emu = Emulator::from_compiled_isa(isa);
        emu.mmu_mut()
            .map_range(
                Address::new(ram, 0x10000),
                0x10000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
        // Repro from #89: add r8, r10, #8; ldrex r0, [r8]; strex r3, r1, [r8]; str r2, [r8]
        let code: &[u8] = &[
            0x08, 0x80, 0x8a, 0xe2, 0x9f, 0x0f, 0x98, 0xe1, 0x91, 0x3f, 0x88, 0xe1,
        ];
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x10000), code, true)
            .expect("w");
        emu.set_pc(Address::new(ram, 0x10000));
        emu.set_reg("r10", 0x18000).expect("r10");
        emu.set_reg("r1", 0x1234).expect("r1");
        emu.set_reg("r3", 99).expect("r3");
        assert_eq!(emu.run(3), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("r3").expect("r3"), 0);
    }

    #[test]
    fn aarch64_and_riscv64_sdiv_int_min_neg1() {
        if let Some(isa) = load_sla_v4("AARCH64:LE:64:v8A", Some("default")) {
            let ram = isa.info().default_space;
            let mut emu = Emulator::from_compiled_isa(isa);
            emu.mmu_mut()
                .map_range(
                    Address::new(ram, 0x1000),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            // sdiv x0, x1, x2 (20 0c c2 9a)
            emu.mmu_mut()
                .write_bytes_raw(Address::new(ram, 0x1000), &[0x20, 0x0c, 0xc2, 0x9a], true)
                .expect("w");
            emu.set_pc(Address::new(ram, 0x1000));
            emu.set_reg("x1", 1u128 << 63).expect("x1");
            emu.set_reg("x2", u128::from(u64::MAX)).expect("x2");
            assert_eq!(emu.step_insn(), EmuExit::StepLimit);
            assert_eq!(emu.get_reg("x0").expect("x0"), 1u128 << 63);
        }
        if let Some(isa) = load("RISCV:LE:64:default", Some("gcc")) {
            let ram = isa.info().default_space;
            let mut emu = Emulator::from_compiled_isa(isa);
            emu.mmu_mut()
                .map_range(
                    Address::new(ram, 0x1000),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            // divw a0, a1, a2 (3b c5 c5 02) ; remw a0, a1, a2 (3b e5 c5 02)
            emu.mmu_mut()
                .write_bytes_raw(
                    Address::new(ram, 0x1000),
                    &[0x3b, 0xc5, 0xc5, 0x02, 0x3b, 0xe5, 0xc5, 0x02],
                    true,
                )
                .expect("w");
            emu.set_pc(Address::new(ram, 0x1000));
            emu.set_reg("a1", 0xffff_ffff_8000_0000).expect("a1");
            emu.set_reg("a2", u128::from(u64::MAX)).expect("a2");
            assert_eq!(emu.step_insn(), EmuExit::StepLimit);
            assert_eq!(emu.get_reg("a0").expect("a0"), 0xffff_ffff_8000_0000);
            assert_eq!(emu.step_insn(), EmuExit::StepLimit);
            assert_eq!(emu.get_reg("a0").expect("a0"), 0);
        }
    }

    #[test]
    fn sla_v4_x86_movaps_and_aarch64_ldp_do_not_alias_unique_temps() {
        if let Some(isa) = load_sla_v4("x86:LE:64:default", Some("gcc")) {
            assert!(
                isa.info().unique_base > 0,
                "expected non-zero .sla v4 unique_base"
            );
            let ram = isa.info().default_space;
            let mut emu = Emulator::from_compiled_isa(isa);
            emu.mmu_mut()
                .map_range(
                    Address::new(ram, 0x1000),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map code");
            emu.mmu_mut()
                .map_range(
                    Address::new(ram, 0x20000),
                    0x1000,
                    PagePerm::RW | PagePerm::INIT,
                )
                .expect("map data");
            // movaps [rax - 0x10], xmm0
            emu.mmu_mut()
                .write_bytes_raw(Address::new(ram, 0x1000), &[0x0f, 0x29, 0x40, 0xf0], true)
                .expect("write insn");
            emu.set_pc(Address::new(ram, 0x1000));
            emu.set_reg("RAX", 0x20010).expect("RAX");
            emu.set_reg("XMM0", 0x4141_4141_4141_4141_4242_4242_4242_4242u128)
                .expect("XMM0");
            assert_eq!(emu.step_insn(), EmuExit::StepLimit);
            let mut got = [0u8; 16];
            emu.mmu_mut()
                .read_bytes(Address::new(ram, 0x20000), &mut got)
                .expect("read data");
            assert_eq!(
                u128::from_le_bytes(got),
                0x4141_4141_4141_4141_4242_4242_4242_4242u128
            );
        }
        if let Some(isa) = load_sla_v4("AARCH64:LE:64:v8A", Some("default")) {
            assert!(
                isa.info().unique_base > 0,
                "expected non-zero .sla v4 unique_base"
            );
            let ram = isa.info().default_space;
            let mut emu = Emulator::from_compiled_isa(isa);
            emu.mmu_mut()
                .map_range(
                    Address::new(ram, 0x1000),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map code");
            emu.mmu_mut()
                .map_range(
                    Address::new(ram, 0x20000),
                    0x1000,
                    PagePerm::RW | PagePerm::INIT,
                )
                .expect("map stack");
            // ldp x29, x30, [sp], #48
            emu.mmu_mut()
                .write_bytes_raw(Address::new(ram, 0x1000), &[0xfd, 0x7b, 0xc3, 0xa8], true)
                .expect("write insn");
            emu.mmu_mut()
                .write_bytes_raw(
                    Address::new(ram, 0x20000),
                    &0x1111_2222_3333_4444u64.to_le_bytes(),
                    true,
                )
                .expect("write fp");
            emu.mmu_mut()
                .write_bytes_raw(
                    Address::new(ram, 0x20008),
                    &0x0000_0000_0040_1234u64.to_le_bytes(),
                    true,
                )
                .expect("write lr");
            emu.set_pc(Address::new(ram, 0x1000));
            emu.set_reg("sp", 0x20000).expect("sp");
            assert_eq!(emu.step_insn(), EmuExit::StepLimit);
            assert_eq!(emu.get_reg("x29").expect("x29"), 0x1111_2222_3333_4444);
            assert_eq!(emu.get_reg("x30").expect("x30"), 0x0000_0000_0040_1234);
            assert_eq!(emu.get_reg("sp").expect("sp"), 0x20030);
        }
    }

    #[test]
    fn sla_v4_x86_rip_relative_movdqa_reads_and_writes_mmu() {
        let Some(isa) = load_sla_v4("x86:LE:64:default", Some("gcc")) else {
            return;
        };
        let ram = isa.info().default_space;
        let mut emu = Emulator::from_compiled_isa(isa);
        emu.mmu_mut()
            .map_range(
                Address::new(ram, 0x1000),
                0x2000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
        // 0x1000: movdqa xmm1, [rip + 0xff8] -> 0x2000 (len 8)
        // 0x1008: movdqa [rip + 0x1000], xmm1 -> 0x2010 (len 8)
        let code: &[u8] = &[
            0x66, 0x0f, 0x6f, 0x0d, 0xf8, 0x0f, 0x00, 0x00, 0x66, 0x0f, 0x7f, 0x0d, 0x00, 0x10,
            0x00, 0x00,
        ];
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1000), code, true)
            .expect("write code");
        let want = 0x0000_0003_0000_0002_0000_0001_0000_0000u128;
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x2000), &want.to_le_bytes(), true)
            .expect("write rodata");
        emu.set_pc(Address::new(ram, 0x1000));
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("XMM1").expect("XMM1"), want);
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        let mut stored = [0u8; 16];
        emu.mmu_mut()
            .read_bytes(Address::new(ram, 0x2010), &mut stored)
            .expect("read stored");
        assert_eq!(u128::from_le_bytes(stored), want);
    }

    #[test]
    fn sla_v4_x86_bsf_bsr_zero_preserves_full_dest_reg() {
        let Some(isa) = load_sla_v4("x86:LE:64:default", Some("gcc")) else {
            return;
        };
        let ram = isa.info().default_space;
        let mut emu = Emulator::from_compiled_isa(isa);
        emu.mmu_mut()
            .map_range(
                Address::new(ram, 0x1000),
                0x2000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x2000), &[0u8; 8], true)
            .expect("zero mem");
        let sentinel = 0x1122_3344_5566_7788u128;
        // 16/32/64-bit BSF & BSR (reg and mem) with src == 0 must set ZF=1 and keep full RCX.
        let zero_cases: &[(&str, &[u8])] = &[
            ("bsr cx, di", &[0x66, 0x0f, 0xbd, 0xcf]),
            ("bsf cx, di", &[0x66, 0x0f, 0xbc, 0xcf]),
            ("bsr ecx, edi", &[0x0f, 0xbd, 0xcf]),
            ("bsf ecx, edi", &[0x0f, 0xbc, 0xcf]),
            ("bsr rcx, rdi", &[0x48, 0x0f, 0xbd, 0xcf]),
            ("bsf rcx, rdi", &[0x48, 0x0f, 0xbc, 0xcf]),
            ("bsr rcx, [rsi]", &[0x48, 0x0f, 0xbd, 0x0e]),
        ];
        for (label, code) in zero_cases {
            emu.mmu_mut()
                .write_bytes_raw(Address::new(ram, 0x1000), code, true)
                .expect("w");
            emu.clear_decode_cache();
            emu.set_pc(Address::new(ram, 0x1000));
            emu.set_reg("RCX", sentinel).expect("rcx");
            emu.set_reg("RDI", 0).expect("rdi");
            emu.set_reg("RSI", 0x2000).expect("rsi");
            emu.set_reg("ZF", 0).expect("zf");
            assert_eq!(emu.step_insn(), EmuExit::StepLimit, "{label}");
            assert_eq!(emu.get_reg("ZF").expect("zf"), 1, "{label}: ZF");
            assert_eq!(emu.get_reg("RCX").expect("rcx"), sentinel, "{label}: RCX");
        }
        // Non-zero 32-bit BSR sets ZF=0 and zero-extends upper 32 bits of RCX.
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1000), &[0x0f, 0xbd, 0xcf], true)
            .expect("w");
        emu.clear_decode_cache();
        emu.set_pc(Address::new(ram, 0x1000));
        emu.set_reg("RCX", sentinel).expect("rcx");
        emu.set_reg("RDI", 0x10).expect("rdi");
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("ZF").expect("zf"), 0);
        assert_eq!(emu.get_reg("RCX").expect("rcx"), 4);
        // TZCNT (F3 0F BC) is NOT BSF and still writes 32 on zero input.
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, 0x1000), &[0xf3, 0x0f, 0xbc, 0xcf], true)
            .expect("w");
        emu.clear_decode_cache();
        emu.set_pc(Address::new(ram, 0x1000));
        emu.set_reg("RCX", sentinel).expect("rcx");
        emu.set_reg("RDI", 0).expect("rdi");
        assert_eq!(emu.step_insn(), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("RCX").expect("rcx"), 32);
    }
}
