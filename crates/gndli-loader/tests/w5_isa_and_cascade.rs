// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-5 integration tests for `IsaFeatureProfile` container detection, `LoadReport.isa_features`,
//! `decode_wal_stream_prefix`, and the 17-function / 18-basic-block `BSim` / `BinDiff` cascade.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FuncId, IsaFeatureProfile, Perms,
    ProgramDb, ProgramError, Provenance, ProvenanceKind, Relocation, Segment, SymbolKind, WalOp,
    WalRecord, decode_wal_stream, decode_wal_stream_prefix, encode_wal_record,
};
use gndli_loader::{
    BasicBlockFeatures, BlockMatchStage, BsimDiffOptions, BsimVector, CascadeInput, CascadeStage,
    FidEntry, FidIndex, FunctionFeatures, FunctionSig, FunctionSigInput, LiftedFunctionFeatures,
    LoadOptions, MaskRule, SppHash, bindiff_cascade, compute_call_seq_hash,
    detect_from_elf_notes_or_flags, diff_basic_blocks, diff_programs_bsim_with_features,
    extract_program_features, load_bytes,
};

fn build_elf64_le_with_note_and_flags(
    e_machine: u16,
    e_flags: u32,
    note_payload: Option<&[u8]>,
    attr_section: Option<&[u8]>,
) -> Vec<u8> {
    let mut buf = vec![0u8; 64];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[48..52].copy_from_slice(&e_flags.to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());

    let mut ph_count = 0u16;
    if let Some(note) = note_payload {
        let phoff = 64u64;
        buf[32..40].copy_from_slice(&phoff.to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        ph_count = 1;
        buf[56..58].copy_from_slice(&ph_count.to_le_bytes());
        let note_off = 64 + 56u64;
        buf.resize(note_off as usize, 0);
        // PT_NOTE = 4
        buf[64..68].copy_from_slice(&4u32.to_le_bytes());
        buf[72..80].copy_from_slice(&note_off.to_le_bytes());
        buf[96..104].copy_from_slice(&(note.len() as u64).to_le_bytes());
        buf[104..112].copy_from_slice(&(note.len() as u64).to_le_bytes());
        buf[112..120].copy_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(note);
    }

    if let Some(attr) = attr_section {
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let attr_off = buf.len() as u64;
        buf.extend_from_slice(attr);
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let shoff = buf.len() as u64;
        buf[40..48].copy_from_slice(&shoff.to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&2u16.to_le_bytes());
        // Null section + attributes section.
        buf.resize(buf.len() + 128, 0);
        let s1 = shoff as usize + 64;
        buf[s1 + 4..s1 + 8].copy_from_slice(&0x7000_0003u32.to_le_bytes());
        buf[s1 + 24..s1 + 32].copy_from_slice(&attr_off.to_le_bytes());
        buf[s1 + 32..s1 + 40].copy_from_slice(&(attr.len() as u64).to_le_bytes());
        buf[s1 + 48..s1 + 56].copy_from_slice(&1u64.to_le_bytes());
    }
    let _unused = ph_count;
    buf
}

fn push_gnu_prop_note_u32(out: &mut Vec<u8>, props: &[(u32, u32)]) {
    let mut desc = Vec::new();
    for &(pr_type, val) in props {
        desc.extend_from_slice(&pr_type.to_le_bytes());
        desc.extend_from_slice(&4u32.to_le_bytes());
        desc.extend_from_slice(&val.to_le_bytes());
        desc.extend_from_slice(&0u32.to_le_bytes()); // 8-byte align on ELF64
    }
    out.extend_from_slice(&4u32.to_le_bytes()); // namesz
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&5u32.to_le_bytes()); // NT_GNU_PROPERTY_TYPE_0
    out.extend_from_slice(b"GNU\0");
    out.extend_from_slice(&desc);
}

#[test]
fn detects_isa_features_from_elf_notes_flags_attributes_and_load_report() {
    // AArch64 with PAC + BTI + Android MTE.
    let mut a64_notes = Vec::new();
    push_gnu_prop_note_u32(&mut a64_notes, &[(0xc000_0000, 0x3)]);
    // Android MEMTAG note (n_type = 4, name = "Android\0", desc = 1).
    a64_notes.extend_from_slice(&8u32.to_le_bytes());
    a64_notes.extend_from_slice(&4u32.to_le_bytes());
    a64_notes.extend_from_slice(&4u32.to_le_bytes());
    a64_notes.extend_from_slice(b"Android\0");
    a64_notes.extend_from_slice(&1u32.to_le_bytes());
    let a64_elf = build_elf64_le_with_note_and_flags(183, 0, Some(&a64_notes), None);
    let a64_prof = detect_from_elf_notes_or_flags(&a64_elf, ArchId::Aarch64);
    assert!(a64_prof.contains(
        IsaFeatureProfile::PAC
            | IsaFeatureProfile::BTI
            | IsaFeatureProfile::MTE
            | IsaFeatureProfile::FLOAT32
            | IsaFeatureProfile::FLOAT64
            | IsaFeatureProfile::ATOMICS
    ));
    let (_db, rep) = load_bytes(&a64_elf, &LoadOptions::default()).expect("load a64");
    assert_eq!(rep.isa_features, a64_prof);

    // x86_64 with CET + AVX2 + AVX512.
    let mut x64_notes = Vec::new();
    push_gnu_prop_note_u32(&mut x64_notes, &[(0xc000_0002, 0x3), (0xc000_8002, 1 << 3)]);
    let x64_elf = build_elf64_le_with_note_and_flags(62, 0, Some(&x64_notes), None);
    let x64_prof = detect_from_elf_notes_or_flags(&x64_elf, ArchId::X86_64);
    assert!(
        x64_prof
            .contains(IsaFeatureProfile::CET | IsaFeatureProfile::AVX2 | IsaFeatureProfile::AVX512)
    );

    // RISC-V 64 with RVC + double-float flags and `.riscv.attributes` adding RVV + AES + SHA.
    let isa_str = b"rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_v1p0_zknd1p0_zknh1p0\0";
    let mut file_sub = Vec::new();
    file_sub.push(1u8); // Tag_file
    file_sub.extend_from_slice(&((5 + 1 + isa_str.len()) as u32).to_le_bytes());
    file_sub.push(5u8); // Tag_RISCV_arch
    file_sub.extend_from_slice(isa_str);
    let vendor = b"riscv\0";
    let mut attr = Vec::new();
    attr.push(b'A');
    attr.extend_from_slice(&((4 + vendor.len() + file_sub.len()) as u32).to_le_bytes());
    attr.extend_from_slice(vendor);
    attr.extend_from_slice(&file_sub);
    let rv_elf = build_elf64_le_with_note_and_flags(243, 0x5, None, Some(&attr));
    let rv_prof = detect_from_elf_notes_or_flags(&rv_elf, ArchId::Riscv64);
    assert!(rv_prof.contains(
        IsaFeatureProfile::RVC
            | IsaFeatureProfile::FLOAT32
            | IsaFeatureProfile::FLOAT64
            | IsaFeatureProfile::ATOMICS
            | IsaFeatureProfile::RVV
            | IsaFeatureProfile::AES
            | IsaFeatureProfile::SHA
    ));

    // Truncated / non-ELF input degrades cleanly to arch default.
    assert_eq!(
        detect_from_elf_notes_or_flags(b"\x7fELF", ArchId::Riscv64),
        IsaFeatureProfile::empty()
    );
}

#[test]
fn wal_prefix_decodes_valid_frames_and_flags_truncated_tail() {
    let rec1 = WalRecord {
        seq: 1,
        parent_digest: [0x11; 32],
        new_digest: [0x22; 32],
        ops: vec![WalOp::SetArch(ArchId::X86_64)],
    };
    let rec2 = WalRecord {
        seq: 2,
        parent_digest: [0x22; 32],
        new_digest: [0x33; 32],
        ops: vec![WalOp::SetEndian(Endianness::Little)],
    };
    let f1 = encode_wal_record(&rec1).expect("f1");
    let f2 = encode_wal_record(&rec2).expect("f2");
    let mut stream = Vec::new();
    stream.extend_from_slice(&f1);
    stream.extend_from_slice(&f2[..f2.len() - 7]);

    assert!(matches!(
        decode_wal_stream(&stream),
        Err(ProgramError::WalTruncated { .. })
    ));
    let prefix = decode_wal_stream_prefix(&stream).expect("prefix");
    assert!(prefix.truncated_tail);
    assert_eq!(prefix.valid_bytes, f1.len());
    assert_eq!(prefix.records, vec![rec1]);

    // Corrupted checksum in complete frame still fails closed.
    let mut bad = f1.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xff;
    assert!(matches!(
        decode_wal_stream_prefix(&bad),
        Err(ProgramError::WalCorruption { .. })
    ));

    // Short corrupt tail with bad magic or bad version must fail closed, not truncate.
    assert!(matches!(
        decode_wal_stream_prefix(b"BAD"),
        Err(ProgramError::WalCorruption { .. })
    ));
    assert!(matches!(
        decode_wal_stream_prefix(b"GWAL\x99\x00"),
        Err(ProgramError::WalCorruption { .. })
    ));
    let valid_short = decode_wal_stream_prefix(b"GWA").expect("valid short prefix");
    assert!(valid_short.truncated_tail && valid_short.valid_bytes == 0);
}

#[test]
fn cascade_17_fn_stages_match_evolved_binaries_deterministically() {
    assert_eq!(CascadeStage::ALL.len(), 17);
    let uniq: BTreeSet<CascadeStage> = CascadeStage::ALL.into_iter().collect();
    assert_eq!(uniq.len(), 17);

    let bsim_v = BsimVector::from_features(&["add", "xor", "mul"], &[], &[0x1234], &["cfg_tag"]);
    let make_prog = |side_b: bool| -> (ProgramDb, BTreeMap<FuncId, FunctionFeatures>) {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let prov = Provenance::certain(ProvenanceKind::Loader, "test");
        let base = if side_b { 0x8000u64 } else { 0x1000u64 };
        let mut code = vec![0u8; 0x1000];
        // f01: ExactHash
        code[0x00..0x08].copy_from_slice(&[0x55, 0x48, 0x89, 0xe5, 0x31, 0xc0, 0x5d, 0xc3]);
        // f02: MaskedHash
        code[0x40..0x46].copy_from_slice(if side_b {
            &[0xe8, 0xaa, 0xbb, 0xcc, 0xdd, 0xc3]
        } else {
            &[0xe8, 0x11, 0x22, 0x33, 0x44, 0xc3]
        });
        // f10a / f10b: DuplicateHashContext (identical bytes in both pairs on each side!)
        let dup_bytes = [0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90];
        code[0x240..0x248].copy_from_slice(&dup_bytes);
        code[0x280..0x288].copy_from_slice(&dup_bytes);
        // f03..f17: distinct byte patterns
        for k in 0..24usize {
            let off = 0x300 + k * 0x40;
            code[off] = if side_b {
                0xa0 + k as u8
            } else {
                0x20 + k as u8
            };
            code[off + 1..off + 4].fill(0x55u8.wrapping_add(k as u8));
        }

        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, base, 0x1000).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                code,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add seg");
        let add = |tx: &mut gndli_core::ProgramTx<'_>, off: u64, name: &str, sz: u64| {
            tx.add_function(
                Address::new(DEFAULT_RAM_SPACE, base + off),
                name,
                Some(sz),
                None,
                prov.clone(),
            )
            .expect("fn")
        };
        let f_exact = add(&mut tx, 0x00, "sub_1", 8);
        let f_masked = add(&mut tx, 0x40, "sub_2", 6);
        let f_dup1 = add(&mut tx, 0x240, "sub_d1", 8);
        let f_dup2 = add(&mut tx, 0x280, "sub_d2", 8);
        let f_name = add(&mut tx, 0x300, "dispatch_packet", 4);
        let f_fid = add(&mut tx, 0x340, "sub_4", 4);
        let f_fid_struct = add(&mut tx, 0x380, "sub_5", 4);
        let f_md = add(&mut tx, 0x3c0, "sub_6", 4);
        let f_cfg = add(&mut tx, 0x400, "sub_7", 4);
        let f_spp = add(&mut tx, 0x440, "sub_8", 4);
        let f_cg = add(&mut tx, 0x480, "sub_9", 4);
        let f_cseq = add(&mut tx, 0x4c0, "sub_11", 4);
        let f_relaxed = add(&mut tx, 0x500, "sub_12", 4);
        let f_str = add(&mut tx, 0x540, "sub_13", 4);
        let f_const = add(&mut tx, 0x580, "sub_14", 4);
        let f_callee = add(&mut tx, 0x5c0, "sub_15", 4);
        let f_bsim = add(&mut tx, 0x600, "sub_16", 4);
        let f_greedy = add(&mut tx, 0x640, "sub_17", 48);
        let _rev = tx.commit().expect("commit");

        let mut feats = BTreeMap::new();
        // f_exact calls f_dup1 (disambiguating duplicate) & f_cg (via f_masked? wait keep 1 free callee on f_name -> f_cg).
        feats.insert(
            f_exact,
            FunctionFeatures {
                callees: vec![f_dup1, f_dup2, f_relaxed],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_masked,
            FunctionFeatures {
                mask_rules: vec![MaskRule::zero_bytes("disp", 1, 4)],
                callees: vec![f_dup1, f_relaxed],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_dup1,
            FunctionFeatures {
                callers: vec![f_exact, f_masked],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_dup2,
            FunctionFeatures {
                callers: vec![f_exact],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_name,
            FunctionFeatures {
                callees: vec![f_cg],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_cg,
            FunctionFeatures {
                callers: vec![f_name],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_fid,
            FunctionFeatures {
                sig: Some(FunctionSig::compute(&FunctionSigInput {
                    bytes: if side_b {
                        b"FID_B_UNIQUE_0123"
                    } else {
                        b"FID_A_UNIQUE_0123"
                    },
                    mask_rules: &[],
                    mnemonics: &[
                        "push", "mov", "sub", "cmp", "je", "call", "add", "pop", "ret",
                    ],
                    cfg_edge_counts: &[(1, 3), (2, 1)],
                    call_target_count: 1,
                    string_ref_count: 0,
                })),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_fid_struct,
            FunctionFeatures {
                sig: Some(FunctionSig::compute(&FunctionSigInput {
                    bytes: if side_b { b"STRUCT_B" } else { b"STRUCT_A" },
                    mask_rules: &[],
                    mnemonics: &["sub", "cmp", "jne", "add", "ret"],
                    cfg_edge_counts: &[(2, 4)],
                    call_target_count: 0,
                    string_ref_count: 0,
                })),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_md,
            FunctionFeatures {
                md_index: Some(0x9e37_79b9_7f4a_7c15),
                block_count: 7,
                edge_count: 10,
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_cfg,
            FunctionFeatures {
                block_count: 9,
                edge_count: 14,
                sig: Some(FunctionSig::compute(&FunctionSigInput {
                    bytes: if side_b { b"CFG_B" } else { b"CFG_A" },
                    mask_rules: &[],
                    mnemonics: &[],
                    cfg_edge_counts: &[(1, 5), (3, 9)],
                    call_target_count: 0,
                    string_ref_count: 0,
                })),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_spp,
            FunctionFeatures {
                spp: Some(SppHash::from_tokens(if side_b {
                    &["ret", "xor", "add", "mov"]
                } else {
                    &["mov", "add", "xor", "ret"]
                })),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_cseq,
            FunctionFeatures {
                call_seq_hash: Some([0x77; 32]),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_relaxed,
            FunctionFeatures {
                callers: vec![f_exact, f_masked],
                block_count: 4,
                edge_count: 5,
                loop_count: 1,
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_str,
            FunctionFeatures {
                string_refs: BTreeSet::from(["banner_ok".to_string()]),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_const,
            FunctionFeatures {
                constants: BTreeSet::from([0x1337_cafe_u64]),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_callee,
            FunctionFeatures {
                callee_names: BTreeSet::from(["hmac_sha256".to_string()]),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_bsim,
            FunctionFeatures {
                bsim: Some(bsim_v.clone()),
                block_count: 3,
                ..FunctionFeatures::default()
            },
        );
        feats.insert(f_greedy, FunctionFeatures::default());
        (db, feats)
    };

    let (da, fa) = make_prog(false);
    let (db, fb) = make_prog(true);
    let mut fid = FidIndex::new();
    fid.insert(FidEntry {
        name: "lib_helper".to_string(),
        library: Some("libx".to_string()),
        arch: Some("x86_64".to_string()),
        sig: FunctionSig::compute(&FunctionSigInput {
            bytes: b"FID_REF_BYTES_000",
            mask_rules: &[],
            mnemonics: &[
                "push", "mov", "sub", "cmp", "je", "call", "add", "pop", "ret",
            ],
            cfg_edge_counts: &[(1, 3), (2, 1)],
            call_target_count: 1,
            string_ref_count: 0,
        }),
    });

    let r1 = bindiff_cascade(
        &CascadeInput {
            view: &da.view(),
            features: &fa,
        },
        &CascadeInput {
            view: &db.view(),
            features: &fb,
        },
        Some(&fid),
    );
    let r2 = bindiff_cascade(
        &CascadeInput {
            view: &da.view(),
            features: &fa,
        },
        &CascadeInput {
            view: &db.view(),
            features: &fb,
        },
        Some(&fid),
    );
    assert_eq!(r1, r2);
    assert!(
        r1.unmatched_a.is_empty(),
        "unmatched_a: {:?}",
        r1.unmatched_a
    );
    assert!(
        r1.unmatched_b.is_empty(),
        "unmatched_b: {:?}",
        r1.unmatched_b
    );
    for stage in CascadeStage::ALL {
        assert!(
            r1.stage_counts.contains_key(&stage),
            "missing CascadeStage::{stage:?}; counts={:?}",
            r1.stage_counts
        );
    }
}

#[test]
fn cascade_18_bb_stages_match_deterministically() {
    assert_eq!(BlockMatchStage::ALL.len(), 18);
    let uniq: BTreeSet<BlockMatchStage> = BlockMatchStage::ALL.into_iter().collect();
    assert_eq!(uniq.len(), 18);

    let ram = |o| Address::new(DEFAULT_RAM_SPACE, o);
    let mk = |side_b: bool| -> Vec<BasicBlockFeatures> {
        let off = if side_b { 0x5000u64 } else { 0x1000u64 };
        vec![
            // 1: ExactBytes (also branch anchor for 14=DominatorTree, 15=BranchEdgeKind, 16=CfgProp, 17=LengthAndDegree)
            BasicBlockFeatures {
                id: 1,
                addr: ram(off),
                byte_len: 8,
                bytes_hash: Some([0x10; 32]),
                succs: vec![15, 16],
                edge_kinds: vec![2, 0],
                ..BasicBlockFeatures::default()
            },
            // 2: MaskedBytes
            BasicBlockFeatures {
                id: 2,
                addr: ram(off + 0x10),
                byte_len: 6,
                masked_bytes_hash: Some([0x20; 32]),
                ..BasicBlockFeatures::default()
            },
            // 3: MnemonicSequence (same order)
            BasicBlockFeatures {
                id: 3,
                addr: ram(off + 0x20),
                mnemonics: vec!["push".into(), "mov".into(), "sub".into()],
                ..BasicBlockFeatures::default()
            },
            // 4: SppUnique (reordered mnemonics)
            BasicBlockFeatures {
                id: 4,
                addr: ram(off + 0x30),
                mnemonics: if side_b {
                    vec!["xor".into(), "add".into(), "shl".into()]
                } else {
                    vec!["shl".into(), "xor".into(), "add".into()]
                },
                ..BasicBlockFeatures::default()
            },
            // 5: EntryExit (entry)
            BasicBlockFeatures {
                id: 5,
                addr: ram(off + 0x40),
                is_entry: true,
                succs: vec![17, 17],
                ..BasicBlockFeatures::default()
            },
            // 6: SelfLoop
            BasicBlockFeatures {
                id: 6,
                addr: ram(off + 0x50),
                preds: vec![6],
                succs: vec![6],
                ..BasicBlockFeatures::default()
            },
            // 7: CallTargetUnique (>= 2 callees)
            BasicBlockFeatures {
                id: 7,
                addr: ram(off + 0x60),
                callees: BTreeSet::from(["alloc".into(), "free".into()]),
                ..BasicBlockFeatures::default()
            },
            // 8: StringUnique (>= 2 strings)
            BasicBlockFeatures {
                id: 8,
                addr: ram(off + 0x70),
                string_refs: BTreeSet::from(["s1".into(), "s2".into()]),
                ..BasicBlockFeatures::default()
            },
            // 9: ConstantUnique (>= 2 constants)
            BasicBlockFeatures {
                id: 9,
                addr: ram(off + 0x80),
                constants: BTreeSet::from([0x1111, 0x2222]),
                ..BasicBlockFeatures::default()
            },
            // 10: StringConstant (single string)
            BasicBlockFeatures {
                id: 10,
                addr: ram(off + 0x90),
                string_refs: BTreeSet::from(["only_one".into()]),
                ..BasicBlockFeatures::default()
            },
            // 11: MdIndexTopDown
            BasicBlockFeatures {
                id: 11,
                addr: ram(off + 0xa0),
                md_index_top_down: Some(0xabc1),
                ..BasicBlockFeatures::default()
            },
            // 12: MdIndexBottomUp
            BasicBlockFeatures {
                id: 12,
                addr: ram(off + 0xb0),
                md_index_bottom_up: Some(0xdef2),
                ..BasicBlockFeatures::default()
            },
            // 13: LoopHeader
            BasicBlockFeatures {
                id: 13,
                addr: ram(off + 0xc0),
                is_loop_header: true,
                loop_depth: 2,
                ..BasicBlockFeatures::default()
            },
            // 14: DominatorTree (idom = 2, already matched)
            BasicBlockFeatures {
                id: 14,
                addr: ram(off + 0xd0),
                idom: Some(2),
                ..BasicBlockFeatures::default()
            },
            // 15: BranchEdgeKind (from 1 with edge_kind = 2)
            BasicBlockFeatures {
                id: 15,
                addr: ram(off + 0xe0),
                preds: vec![1],
                ..BasicBlockFeatures::default()
            },
            // 16: CfgPropagation (sole remaining free succ of 1 after 15 matches)
            BasicBlockFeatures {
                id: 16,
                addr: ram(off + 0xf0),
                preds: vec![1],
                ..BasicBlockFeatures::default()
            },
            // 17 & 18: two free succs of 2 so CfgPropagation skips them; 17 uses LengthAndDegree
            // (different mnemonics so MnemonicSequence/SppUnique skip it), 18 uses GreedySimilarity.
            BasicBlockFeatures {
                id: 17,
                addr: ram(off + 0x100),
                byte_len: 16,
                mnemonics: if side_b {
                    vec!["nop".into(), "nop".into()]
                } else {
                    vec!["hlt".into(), "hlt".into()]
                },
                preds: vec![5, 5],
                succs: vec![170, 171],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 18,
                addr: ram(off + 0x110),
                byte_len: 24,
                callees: BTreeSet::from(["exit".into()]),
                ..BasicBlockFeatures::default()
            },
            // Extra unshared pair for id 19/20 so block 17's succs 170/171 stay distinct;
            // actually block 5 had succs [17, 17], which would be unique for CfgPropagation —
            // add block 19 as second exit-less succ? No: give 17 & 20 as succs of 1? Wait: let's
            // check: block 5's succs=[17, 17] -> deduplicated unique -> CfgPropagation! Fix below.
        ]
    };
    let mut ba = mk(false);
    let mut bb = mk(true);
    // Give block 5 two distinct free successors (17 and 19) so CfgPropagation does NOT match 17!
    ba[4].succs = vec![17, 19];
    bb[4].succs = vec![17, 19];
    ba[16].preds = vec![5];
    bb[16].preds = vec![5];
    ba[16].succs = Vec::new();
    bb[16].succs = Vec::new();
    ba.push(BasicBlockFeatures {
        id: 19,
        addr: ram(0x1120),
        byte_len: 4,
        preds: vec![5],
        ..BasicBlockFeatures::default()
    });
    bb.push(BasicBlockFeatures {
        id: 19,
        addr: ram(0x5120),
        byte_len: 99,
        preds: vec![5],
        ..BasicBlockFeatures::default()
    });

    let r1 = diff_basic_blocks(&ba, &bb);
    let r2 = diff_basic_blocks(&ba, &bb);
    assert_eq!(r1, r2);
    for stage in BlockMatchStage::ALL {
        assert!(
            r1.stage_counts.contains_key(&stage),
            "missing BlockMatchStage::{stage:?}; counts={:?}",
            r1.stage_counts
        );
    }
}

fn encode_x86_call_rel32(site: u64, target: u64) -> [u8; 5] {
    let rel = (target.wrapping_sub(site.wrapping_add(5)) as i64) as i32;
    let b = rel.to_le_bytes();
    [0xe8, b[0], b[1], b[2], b[3]]
}

#[test]
fn extract_features_populates_call_sequence_and_ro_constants_without_fabricating_cfg() {
    let ram = |off: u64| Address::new(DEFAULT_RAM_SPACE, off);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");

    assert_eq!(compute_call_seq_hash(&["malloc"]), None);
    assert_eq!(compute_call_seq_hash(&["sub_1000", "malloc"]), None);
    assert_ne!(
        compute_call_seq_hash(&["malloc", "free"]),
        compute_call_seq_hash(&["free", "malloc"])
    );
    assert_eq!(
        compute_call_seq_hash(&["malloc@GLIBC_2.2.5", "free@plt"]),
        compute_call_seq_hash(&["_malloc", "KERNEL32.dll!free"])
    );

    let build_prog = |reverse_ids: bool, malloc_name: &str, free_name: &str| {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut text = vec![0x90u8; 0x200];
        // Caller at 0x1000 calls malloc (0x1080) then free (0x10a0), plus import reloc at 0x1010.
        text[0x00..0x05].copy_from_slice(&encode_x86_call_rel32(0x1000, 0x1080));
        text[0x05..0x0a].copy_from_slice(&encode_x86_call_rel32(0x1005, 0x10a0));
        text[0x0a] = 0xc3;
        text[0x80] = 0xc3;
        text[0xa0] = 0xc3;
        // Const function at 0x1040 (relocations into .rodata / .data).
        text[0x40..0x60].fill(0x90);

        let mut rodata = vec![0u8; 0x80];
        // 0x5000: 4-byte scalar symbol 0x6a09_e667 (SHA-256 H0)
        rodata[0x00..0x04].copy_from_slice(&0x6a09_e667u32.to_le_bytes());
        // 0x5008: unlabelled 8-byte aligned scalar 0x9e37_79b9_7f4a_7c15
        rodata[0x08..0x10].copy_from_slice(&0x9e37_79b9_7f4a_7c15u64.to_le_bytes());
        // 0x5010: small trivial constant 0x42 (must be ignored)
        rodata[0x10..0x14].copy_from_slice(&0x42u32.to_le_bytes());
        // 0x5018: pointer into .text (0x1000, must be ignored)
        rodata[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
        // 0x5020: ASCII string (must go to string_refs, not constants)
        rodata[0x20..0x2c].copy_from_slice(b"hello_world\0");
        // 0x5030: 16-byte aggregate symbol (must be ignored)
        rodata[0x30..0x38].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

        let mut data = vec![0u8; 0x20];
        // 0x6000: writable mutable value (must be ignored)
        data[0x00..0x08].copy_from_slice(&0xfeed_face_cafe_babe_u64.to_le_bytes());

        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, text.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add text");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x5000, rodata.len() as u64).expect("r"),
                Perms::READ,
                ".rodata",
                Some(0x200),
                false,
                rodata,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add rodata");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x6000, data.len() as u64).expect("r"),
                Perms::RW,
                ".data",
                Some(0x280),
                false,
                data,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add data");

        let (f_malloc, f_free) = if reverse_ids {
            let ff = tx
                .add_function(ram(0x10a0), free_name, Some(1), None, prov.clone())
                .expect("free");
            let fm = tx
                .add_function(ram(0x1080), malloc_name, Some(1), None, prov.clone())
                .expect("malloc");
            (fm, ff)
        } else {
            let fm = tx
                .add_function(ram(0x1080), malloc_name, Some(1), None, prov.clone())
                .expect("malloc");
            let ff = tx
                .add_function(ram(0x10a0), free_name, Some(1), None, prov.clone())
                .expect("free");
            (fm, ff)
        };
        let f_caller = tx
            .add_function(ram(0x1000), "sub_1000", Some(0x10), None, prov.clone())
            .expect("caller");
        let f_const = tx
            .add_function(ram(0x1040), "sub_1040", Some(0x20), None, prov.clone())
            .expect("const_fn");

        let _s_u32 = tx
            .add_symbol(
                "sha_h0",
                ram(0x5000),
                4,
                SymbolKind::Data,
                None,
                prov.clone(),
            )
            .expect("sym");
        let _s_small = tx
            .add_symbol(
                "small_k",
                ram(0x5010),
                4,
                SymbolKind::Data,
                None,
                prov.clone(),
            )
            .expect("sym");
        let _s_agg = tx
            .add_symbol(
                "big_tbl",
                ram(0x5030),
                16,
                SymbolKind::Data,
                None,
                prov.clone(),
            )
            .expect("sym");
        let s_imp = tx
            .add_symbol(
                "flush_log@GLIBC_2.2.5",
                ram(0),
                0,
                SymbolKind::Import,
                None,
                prov.clone(),
            )
            .expect("imp");

        tx.put_relocation(Relocation {
            addr: ram(0x100b),
            size: 4,
            kind: "R_X86_64_PLT32".to_string(),
            target_symbol: Some(s_imp),
            target_addr: None,
            addend: -4,
            provenance: prov.clone(),
        })
        .expect("rel imp");

        for (idx, target_off) in [0x5000u64, 0x5008, 0x5010, 0x5018, 0x5020, 0x5030, 0x6000]
            .into_iter()
            .enumerate()
        {
            tx.put_relocation(Relocation {
                addr: ram(0x1040 + (idx as u64) * 4),
                size: 4,
                kind: "R_X86_64_PC32".to_string(),
                target_symbol: None,
                target_addr: Some(ram(target_off)),
                addend: -4,
                provenance: prov.clone(),
            })
            .expect("rel data");
        }
        let _rev = tx.commit().expect("commit");
        (db, f_caller, f_malloc, f_free, f_const)
    };

    let (db_a, ca, ma, fa, ka) = build_prog(false, "malloc@GLIBC_2.2.5", "free@GLIBC_2.2.5");
    let (db_b, cb, mb, fb, _kb) = build_prog(true, "_malloc", "KERNEL32.dll!free");

    let feats_a = extract_program_features(&db_a.view());
    let feats_b = extract_program_features(&db_b.view());

    // Callees preserve call-site order independent of FuncId numbering.
    assert_eq!(feats_a[&ca].callees, vec![ma, fa]);
    assert_eq!(feats_b[&cb].callees, vec![mb, fb]);
    assert!(feats_a[&ca].callee_names.contains("flush_log@GLIBC_2.2.5"));
    assert_eq!(
        feats_a[&ca].call_seq_hash,
        compute_call_seq_hash(&["malloc", "free", "flush_log"])
    );
    assert_eq!(feats_a[&ca].call_seq_hash, feats_b[&cb].call_seq_hash);

    // Relocation-backed read-only scalar constants extracted cleanly; noise/strings/ptrs excluded.
    let kf = &feats_a[&ka];
    assert!(kf.constants.contains(&0x6a09_e667));
    assert!(kf.constants.contains(&0x9e37_79b9_7f4a_7c15));
    assert!(!kf.constants.contains(&0x42));
    assert!(!kf.constants.contains(&0x1000));
    assert!(!kf.constants.contains(&0x1122_3344_5566_7788));
    assert!(!kf.constants.contains(&0xfeed_face_cafe_babe));
    assert_eq!(kf.constants.len(), 2);
    assert!(kf.string_refs.contains("hello_world"));

    // Intra-procedural CFG facts are NOT fabricated from ProgramView alone.
    for feat in feats_a.values() {
        assert_eq!(feat.md_index, None);
        assert_eq!(feat.sig, None);
        assert_eq!(feat.block_count, 0);
        assert_eq!(feat.edge_count, 0);
        assert_eq!(feat.loop_count, 0);
    }
}

#[test]
fn diff_programs_bsim_with_features_injects_lifted_signals_and_zero_is_absent() {
    let ram = |off: u64| Address::new(DEFAULT_RAM_SPACE, off);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");

    let build_side = |base: u64, byte_bias: u8| {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut text = vec![0x90u8; 0x100];
        let mut ids = Vec::new();
        let mut tx = db.begin();
        for idx in 0..5usize {
            let off = idx * 0x10;
            // Distinct 3-byte bodies (< MIN_SPP_TOKENS=4) and distinct bytes across sides.
            text[off] = 0x50u8.wrapping_add((idx as u8) * 3).wrapping_add(byte_bias);
            text[off + 1] = 0x58u8.wrapping_add((idx as u8) * 5).wrapping_add(byte_bias);
            text[off + 2] = 0xc3;
            let addr = ram(base + off as u64);
            let fid = tx
                .add_function(
                    addr,
                    format!("sub_{:x}", addr.offset),
                    Some(3),
                    None,
                    prov.clone(),
                )
                .expect("fn");
            ids.push(fid);
        }
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, base, text.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add seg");
        let _rev = tx.commit().expect("commit");
        (db, ids)
    };

    let (db_a, ids_a) = build_side(0x1000, 0);
    let (db_b, ids_b) = build_side(0x2000, 1);

    let mut lifted_a: BTreeMap<u64, LiftedFunctionFeatures> = BTreeMap::new();
    let mut lifted_b: BTreeMap<u64, LiftedFunctionFeatures> = BTreeMap::new();
    for (base, map) in [(0x1000u64, &mut lifted_a), (0x2000u64, &mut lifted_b)] {
        map.insert(
            base,
            LiftedFunctionFeatures {
                md_index: Some(0xabc1_def2_3456_7890),
                block_count: 6,
                edge_count: 8,
                ..LiftedFunctionFeatures::default()
            },
        );
        map.insert(
            base + 0x10,
            LiftedFunctionFeatures {
                cfg_edge_hash: Some([0x5a; 32]),
                block_count: 5,
                edge_count: 7,
                ..LiftedFunctionFeatures::default()
            },
        );
        map.insert(
            base + 0x20,
            LiftedFunctionFeatures {
                call_sequence: vec![
                    "open_ctx".to_string(),
                    "seal_ctx".to_string(),
                    "close_ctx".to_string(),
                ],
                ..LiftedFunctionFeatures::default()
            },
        );
        map.insert(
            base + 0x30,
            LiftedFunctionFeatures {
                constants: BTreeSet::from([0x1337_cafe_u64, 0xdead_beef_u64]),
                ..LiftedFunctionFeatures::default()
            },
        );
        // Zero sentinels must be treated as absent (not match MdIndex / CfgEdgeHash).
        map.insert(
            base + 0x40,
            LiftedFunctionFeatures {
                md_index: Some(0),
                cfg_edge_hash: Some([0u8; 32]),
                ..LiftedFunctionFeatures::default()
            },
        );
    }

    let va = db_a.view();
    let vb = db_b.view();
    let r1 = diff_programs_bsim_with_features(
        &va,
        &vb,
        &lifted_a,
        &lifted_b,
        &BsimDiffOptions::default(),
    );
    let r2 = diff_programs_bsim_with_features(
        &va,
        &vb,
        &lifted_a,
        &lifted_b,
        &BsimDiffOptions::default(),
    );
    assert_eq!(r1, r2);

    let stage_of = |a: FuncId, b: FuncId| {
        r1.cascade
            .matched
            .iter()
            .find(|m| m.func_a == a && m.func_b == b)
            .map(|m| m.stage)
    };
    assert_eq!(stage_of(ids_a[0], ids_b[0]), Some(CascadeStage::MdIndex));
    assert_eq!(
        stage_of(ids_a[1], ids_b[1]),
        Some(CascadeStage::CfgEdgeHash)
    );
    assert_eq!(
        stage_of(ids_a[2], ids_b[2]),
        Some(CascadeStage::CallSequence)
    );
    assert_eq!(
        stage_of(ids_a[3], ids_b[3]),
        Some(CascadeStage::ConstantJaccard)
    );
    assert!(!matches!(
        stage_of(ids_a[4], ids_b[4]),
        Some(CascadeStage::MdIndex | CascadeStage::CfgEdgeHash)
    ));
}
