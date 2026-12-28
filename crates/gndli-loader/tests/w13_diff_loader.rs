// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for `gndli-loader`: bounded scaling, provenance-preserving migration,
//! unified `text_diff` / `ProgramDiffSummary`, BSim/FID accuracy, declarative `LoadRecipe.hooks`,
//! container `inspect_private_headers`, and typed `asar` parsing.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, Annotation, ArchId, Confidence,
    DEFAULT_RAM_SPACE, Endianness, FieldDef, FuncId, Perms, ProgramDb, ProgramTx, Provenance,
    ProvenanceKind, Segment, SpaceInfo, SymbolKind, TypeDef,
};
use gndli_loader::{
    BasicBlockFeatures, BlockMatchStage, BsimDiffOptions, BsimVector, CascadeInput, CascadeStage,
    DiffMatchKind, DiffMode, DiffOutcome, FidIndex, FunctionFeatures, HookAction, HookRule,
    HookSelector, LiftedFunctionFeatures, LoadOptions, LoadRecipe, LoaderError,
    MIGRATION_STATUS_KEY, MigrationOptions, MigrationStatus, PrivateHeaders, ProgramDiffSummary,
    apply_migration, apply_migration_with_block_mappings, bindiff_cascade,
    block_span_mappings_from_diff, compute_byte_signatures, compute_call_seq_hash,
    compute_cfg_edge_hash, compute_topological_md_index, diff_basic_blocks, diff_programs,
    diff_programs_bsim, diff_programs_bsim_with_features, diff_programs_with_mode,
    enrich_basic_block_features, inspect_private_headers, is_placeholder_name, plan_migration,
    provenance_kind_rank, types_optionally_equal, types_structurally_equal, unified_hunk_diff,
    unified_line_diff,
};

fn ram(offset: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, offset)
}

fn prov(kind: ProvenanceKind, bps: u16, note: &str) -> Provenance {
    Provenance::new(kind, Confidence::new_clamped(bps), 0, note).expect("prov")
}

fn add_text_seg(tx: &mut ProgramTx<'_>, va: u64, bytes: Vec<u8>, p: Provenance) {
    let range = AddrRange::from_len(DEFAULT_RAM_SPACE, va, bytes.len() as u64).expect("range");
    let seg = Segment::new(range, Perms::RX, ".text", Some(0), false, bytes, p).expect("seg");
    tx.add_segment(seg).expect("add_segment");
}

fn add_fn(tx: &mut ProgramTx<'_>, va: u64, name: &str, sz: u64, p: &Provenance) -> FuncId {
    tx.add_function(ram(va), name, Some(sz), None, p.clone())
        .expect("add_fn")
}

fn add_fn_sym(tx: &mut ProgramTx<'_>, va: u64, name: &str, sz: u64, p: &Provenance) -> FuncId {
    let id = add_fn(tx, va, name, sz, p);
    let _s = tx
        .add_symbol(name, ram(va), sz, SymbolKind::Function, None, p.clone())
        .expect("add_sym");
    id
}

fn w16(buf: &mut [u8], pos: usize, v: u16) {
    buf[pos..pos + 2].copy_from_slice(&v.to_le_bytes());
}

fn w32(buf: &mut [u8], pos: usize, v: u32) {
    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
}

fn w64(buf: &mut [u8], pos: usize, v: u64) {
    buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
}

// ---------------------------------------------------------------------------
// Task 1: Bounded O(N*M) scaling in diff.rs, bsim.rs, and bsim_spp.rs
// ---------------------------------------------------------------------------

#[test]
fn task1_fast_diff_bounds_quadratic_similarity_and_reports_truncation() {
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "scale");
    let count = 600usize;
    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx_a = db_a.begin();
        let mut tx_b = db_b.begin();
        for idx in 0..count {
            let oa = 0x10_0000u64 + (idx as u64) * 0x40;
            let ob = 0x20_0000u64 + (idx as u64) * 0x40;
            let sz = 32u64 + ((idx % 4) as u64) * 4;
            let _fa = add_fn(&mut tx_a, oa, &format!("sub_{oa:x}"), sz, &p_loader);
            let _fb = add_fn(&mut tx_b, ob, &format!("sub_{ob:x}"), sz, &p_loader);
        }
        let _ra = tx_a.commit().expect("ca");
        let _rb = tx_b.commit().expect("cb");
    }

    let (va, vb) = (db_a.view(), db_b.view());
    let empty = BTreeMap::new();
    let d1 = diff_programs(&va, &vb, &empty, &empty);
    let d2 = diff_programs(&va, &vb, &empty, &empty);
    assert_eq!(d1, d2, "bounded similarity pass must remain deterministic");
    assert!(d1.truncated_stages.contains(&DiffMatchKind::CfgSimilarity));
    assert!(!d1.matched.is_empty());
    assert_eq!(d1.summary("a", "b").truncated_stages, vec!["CfgSimilarity"]);
}

#[test]
fn task1_bsim_cascade_bounds_jaccard_composite_and_greedy_stages() {
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "scale");
    let count = 600usize;
    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut feat_a: BTreeMap<FuncId, FunctionFeatures> = BTreeMap::new();
    let mut feat_b: BTreeMap<FuncId, FunctionFeatures> = BTreeMap::new();

    {
        let mut tx_a = db_a.begin();
        let mut tx_b = db_b.begin();
        for idx in 0..count {
            let oa = 0x10_0000u64 + (idx as u64) * 0x40;
            let ob = 0x20_0000u64 + (idx as u64) * 0x40;
            let fa = add_fn(&mut tx_a, oa, &format!("sub_{oa:x}"), 48, &p_loader);
            let fb = add_fn(&mut tx_b, ob, &format!("sub_{ob:x}"), 48, &p_loader);

            let mut bins_a = vec![0u32; 64];
            let mut bins_b = vec![0u32; 64];
            bins_a[0] = 10;
            bins_b[1] = 10;

            let _pa = feat_a.insert(
                fa,
                FunctionFeatures {
                    string_refs: BTreeSet::from(["stop".to_string(), format!("sa_{idx}")]),
                    constants: BTreeSet::from([0x1337_u64, 0x10_0000 + idx as u64]),
                    callee_names: BTreeSet::from(["common_fn".to_string(), format!("ca_{idx}")]),
                    bsim: (idx < 590).then_some(BsimVector { bins: bins_a }),
                    ..FunctionFeatures::default()
                },
            );
            let _pb = feat_b.insert(
                fb,
                FunctionFeatures {
                    string_refs: BTreeSet::from(["stop".to_string(), format!("sb_{idx}")]),
                    constants: BTreeSet::from([0x1337_u64, 0x20_0000 + idx as u64]),
                    callee_names: BTreeSet::from(["common_fn".to_string(), format!("cb_{idx}")]),
                    bsim: (idx < 590).then_some(BsimVector { bins: bins_b }),
                    ..FunctionFeatures::default()
                },
            );
        }
        let _ra = tx_a.commit().expect("ca");
        let _rb = tx_b.commit().expect("cb");
    }

    let (va, vb) = (db_a.view(), db_b.view());
    let in_a = CascadeInput {
        view: &va,
        features: &feat_a,
    };
    let in_b = CascadeInput {
        view: &vb,
        features: &feat_b,
    };
    let r1 = bindiff_cascade(&in_a, &in_b, None);
    let r2 = bindiff_cascade(&in_a, &in_b, None);
    assert_eq!(r1, r2, "truncated cascade must remain deterministic");
    for stage in [
        CascadeStage::StringJaccard,
        CascadeStage::ConstantJaccard,
        CascadeStage::CalleeNames,
        CascadeStage::BsimComposite,
        CascadeStage::GreedyFallback,
    ] {
        assert!(
            r1.truncated_stages.contains(&stage),
            "expected {stage:?} in truncated_stages: {:?}",
            r1.truncated_stages
        );
    }
}

#[test]
fn task1_basic_block_diff_bounds_large_unmatched_cfg() {
    let count = 350u64;
    let mut blocks_a = Vec::with_capacity(count as usize);
    let mut blocks_b = Vec::with_capacity(count as usize);
    for idx in 0..count {
        blocks_a.push(BasicBlockFeatures {
            id: idx + 1,
            addr: ram(0x1000 + idx * 16),
            byte_len: 16,
            string_refs: BTreeSet::from(["shared_stop".to_string(), format!("a_{idx}")]),
            ..BasicBlockFeatures::default()
        });
        blocks_b.push(BasicBlockFeatures {
            id: idx + 1001,
            addr: ram(0x8000 + idx * 16),
            byte_len: 16,
            string_refs: BTreeSet::from(["shared_stop".to_string(), format!("b_{idx}")]),
            ..BasicBlockFeatures::default()
        });
    }
    let rep1 = diff_basic_blocks(&blocks_a, &blocks_b);
    let rep2 = diff_basic_blocks(&blocks_a, &blocks_b);
    assert_eq!(rep1, rep2);
    assert!(
        rep1.truncated_stages
            .contains(&BlockMatchStage::StringConstant)
    );
    assert!(
        rep1.truncated_stages
            .contains(&BlockMatchStage::GreedySimilarity)
    );
}

// ---------------------------------------------------------------------------
// Task 2: apply_migration provenance, dedup, authority, symbols, interior anns
// ---------------------------------------------------------------------------

#[test]
fn task2_migration_preserves_provenance_rank_dedups_prefix_and_relocates_interior_anns() {
    let ordered = [
        ProvenanceKind::Loader,
        ProvenanceKind::Disassembler,
        ProvenanceKind::SignatureMatch,
        ProvenanceKind::StaticAnalysis,
        ProvenanceKind::DynamicTrace,
        ProvenanceKind::Agent,
        ProvenanceKind::User,
    ];
    for pair in ordered.windows(2) {
        assert!(provenance_kind_rank(pair[1]) > provenance_kind_rank(pair[0]));
    }

    let p_loader = prov(ProvenanceKind::Loader, 10_000, "elf");
    let p_agent_hi = prov(ProvenanceKind::Agent, 10_000, "agent");
    let p_user_lo = prov(ProvenanceKind::User, 7_500, "analyst");
    let p_user_hi = prov(ProvenanceKind::User, 9_000, "analyst_v1");

    let code_exact_1: [u8; 16] = [
        0x55, 0x48, 0x89, 0xe5, 0x89, 0xf8, 0x01, 0xf0, 0x83, 0xc0, 0x07, 0x5d, 0xc3, 0x90, 0x90,
        0x90,
    ];
    let code_exact_2: [u8; 16] = [
        0x55, 0x48, 0x89, 0xe5, 0x89, 0xf8, 0x29, 0xf0, 0x83, 0xe8, 0x03, 0x5d, 0xc3, 0x90, 0x90,
        0x90,
    ];
    let code_mod_v1: [u8; 12] = [
        0x55, 0x48, 0x89, 0xe5, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x5d, 0xc3, 0x90,
    ];
    let code_mod_v2: [u8; 14] = [
        0x55, 0x48, 0x89, 0xe5, 0xb8, 0x02, 0x00, 0x00, 0x00, 0x90, 0x90, 0x5d, 0xc3, 0x90,
    ];

    let mut text_v1 = vec![0x90u8; 0x100];
    text_v1[0x00..0x10].copy_from_slice(&code_exact_1);
    text_v1[0x40..0x50].copy_from_slice(&code_exact_2);
    text_v1[0x80..0x80 + code_mod_v1.len()].copy_from_slice(&code_mod_v1);

    let mut text_v2 = vec![0x90u8; 0x100];
    text_v2[0x00..0x10].copy_from_slice(&code_exact_1);
    text_v2[0x40..0x50].copy_from_slice(&code_exact_2);
    text_v2[0x80..0x80 + code_mod_v2.len()].copy_from_slice(&code_mod_v2);

    let mut db_v1 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_v2 = ProgramDb::new(ArchId::X86_64, Endianness::Little);

    let (v2_f1, v2_f2, v2_f3) = {
        let mut tx1 = db_v1.begin();
        add_text_seg(&mut tx1, 0x1000, text_v1, p_loader.clone());
        let _f1 = add_fn_sym(&mut tx1, 0x1000, "human_exact", 16, &p_user_hi);
        let _f2 = add_fn(&mut tx1, 0x1040, "agent_guess", 16, &p_agent_hi);
        let _f3 = add_fn(
            &mut tx1,
            0x1080,
            "modified_fn",
            code_mod_v1.len() as u64,
            &p_user_hi,
        );
        for (off, key, txt) in [
            (0x1082u64, "comment.prefix", "inside prologue"),
            (0x108au64, "comment.epilogue", "epilogue ret"),
            (0x1086u64, "comment.changed_mid", "old immediate"),
        ] {
            tx1.put_annotation(Annotation {
                addr: ram(off),
                key: key.to_string(),
                text: txt.to_string(),
                provenance: p_user_hi.clone(),
            })
            .expect("ann");
        }
        let _r1 = tx1.commit().expect("c1");

        let mut tx2 = db_v2.begin();
        add_text_seg(&mut tx2, 0x1000, text_v2, p_loader.clone());
        let f1 = add_fn_sym(&mut tx2, 0x1000, "agent_override_me", 16, &p_agent_hi);
        let f2 = add_fn(&mut tx2, 0x1040, "human_protected", 16, &p_user_lo);
        let f3 = add_fn(
            &mut tx2,
            0x1080,
            "modified_fn",
            code_mod_v2.len() as u64,
            &p_loader,
        );
        let _r2 = tx2.commit().expect("c2");
        (f1, f2, f3)
    };

    let (v1, v2) = (db_v1.view(), db_v2.view());
    let diff = diff_programs_bsim(&v1, &v2, &BsimDiffOptions::default());
    let opts = MigrationOptions::default();
    let plan = plan_migration(&v1, &v2, &diff, &opts);
    assert_eq!(
        plan.entry_for(v2_f3).map(|e| e.status),
        Some(MigrationStatus::ModifiedWithPrior)
    );

    let tail_hash = *blake3::hash(&[0x5d, 0xc3, 0x90]).as_bytes();
    let bb_a = vec![BasicBlockFeatures {
        id: 1,
        addr: ram(0x1089),
        byte_len: 3,
        bytes_hash: Some(tail_hash),
        is_exit: true,
        ..BasicBlockFeatures::default()
    }];
    let bb_b = vec![BasicBlockFeatures {
        id: 2,
        addr: ram(0x108b),
        byte_len: 3,
        bytes_hash: Some(tail_hash),
        is_exit: true,
        ..BasicBlockFeatures::default()
    }];
    let spans = block_span_mappings_from_diff(&diff_basic_blocks(&bb_a, &bb_b), &bb_a);
    assert_eq!(spans.len(), 1);
    let map = BTreeMap::from([(v2_f3, spans)]);

    let rep = apply_migration_with_block_mappings(&v1, &mut db_v2, &plan, &map, &opts)
        .expect("apply v1->v2");
    assert_eq!(rep.functions_renamed, 1);
    assert!(rep.skipped_lower_confidence >= 1);

    let v2_after = db_v2.view();
    let f1_after = v2_after.function(v2_f1).expect("f1_after");
    assert_eq!(f1_after.name, "human_exact");
    assert_eq!(f1_after.provenance.kind, ProvenanceKind::User);
    assert_eq!(f1_after.provenance.source_note, "migrated:analyst_v1");

    let f2_after = v2_after.function(v2_f2).expect("f2_after");
    assert_eq!(f2_after.name, "human_protected");
    assert_eq!(f2_after.provenance.kind, ProvenanceKind::User);

    assert_eq!(
        v2_after
            .annotation(ram(0x1082), "comment.prefix")
            .map(|a| a.text.as_str()),
        Some("inside prologue")
    );
    assert_eq!(
        v2_after
            .annotation(ram(0x108c), "comment.epilogue")
            .map(|a| a.text.as_str()),
        Some("epilogue ret")
    );
    assert!(
        v2_after
            .annotation(ram(0x1086), "comment.changed_mid")
            .is_none()
    );
    assert_eq!(
        v2_after
            .annotation(ram(0x1000), MIGRATION_STATUS_KEY)
            .map(|a| a.text.as_str()),
        Some("identical_closed")
    );

    // Re-migrate v2 -> v3 and confirm `"migrated:"` prefix is NOT duplicated.
    let mut db_v3 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let v3_f1 = {
        let mut tx3 = db_v3.begin();
        add_text_seg(&mut tx3, 0x1000, code_exact_1.to_vec(), p_loader.clone());
        let f = tx3
            .add_function(ram(0x1000), "sub_1000", Some(16), None, p_loader)
            .expect("f");
        let _r = tx3.commit().expect("c3");
        f
    };
    let v3_before = db_v3.view();
    let diff23 = diff_programs_bsim(&v2_after, &v3_before, &BsimDiffOptions::default());
    let plan23 = plan_migration(&v2_after, &v3_before, &diff23, &opts);
    let _rep23 = apply_migration(&v2_after, &mut db_v3, &plan23, &opts).expect("v2->v3");
    let v3_after = db_v3.view();
    let f1_v3 = v3_after.function(v3_f1).expect("f1_v3");
    assert_eq!(f1_v3.name, "human_exact");
    assert_eq!(f1_v3.provenance.kind, ProvenanceKind::User);
    assert_eq!(f1_v3.provenance.source_note, "migrated:analyst_v1");
}

#[test]
fn task2_indexed_symbol_migration_handles_hundreds_of_symbols() {
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "elf");
    let p_user = prov(ProvenanceKind::User, 9_500, "analyst");
    let count = 200usize;
    let mut text = vec![0x90u8; count * 16];
    for idx in 0..count {
        let base = idx * 16;
        text[base] = 0xb8;
        text[base + 1..base + 5].copy_from_slice(&(idx as u32 + 1).to_le_bytes());
        text[base + 5] = 0xc3;
    }

    let mut db_old = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_new = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut txo = db_old.begin();
        add_text_seg(&mut txo, 0x10_0000, text.clone(), p_loader.clone());
        let mut txn = db_new.begin();
        add_text_seg(&mut txn, 0x20_0000, text, p_loader.clone());
        for idx in 0..count {
            let oa = 0x10_0000 + (idx as u64) * 16;
            let ob = 0x20_0000 + (idx as u64) * 16;
            let _fo = add_fn_sym(&mut txo, oa, &format!("user_fn_{idx}"), 16, &p_user);
            let _fn = add_fn_sym(&mut txn, ob, &format!("sub_{ob:x}"), 16, &p_loader);
        }
        let _ro = txo.commit().expect("co");
        let _rn = txn.commit().expect("cn");
    }

    let (vo, vn) = (db_old.view(), db_new.view());
    let diff = diff_programs_bsim(&vo, &vn, &BsimDiffOptions::default());
    let opts = MigrationOptions::default();
    let plan = plan_migration(&vo, &vn, &diff, &opts);
    let rep = apply_migration(&vo, &mut db_new, &plan, &opts).expect("apply");
    assert_eq!(rep.functions_renamed, count);
    assert_eq!(rep.symbols_updated, count);
    let vn_after = db_new.view();
    assert!(
        vn_after
            .symbols()
            .all(|s| s.provenance.kind == ProvenanceKind::User)
    );
}

// ---------------------------------------------------------------------------
// Task 3: Shared text_diff, types_structurally_equal, ProgramDiffSummary
// ---------------------------------------------------------------------------

#[test]
fn task3_text_diff_hunks_and_large_lcs_fallback() {
    assert_eq!(unified_line_diff("a\nb\n", "a\nb\n", "v1", "v2"), "");
    assert_eq!(unified_line_diff("a\nb\n", "a\nb", "v1", "v2"), "");

    let old = "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9\nl10\n";
    let new = "l1\nl2_mod\nl3\nl4\nl5\nl6\nl7\nl8\nl9_mod\nl10\n";
    let d = unified_hunk_diff(old, new, "a.c", "b.c", 1);
    assert!(d.contains("--- a.c\n+++ b.c\n"));
    assert_eq!(
        d.matches("@@ ").count(),
        2,
        "distant edits emit 2 hunks:\n{d}"
    );
    assert!(d.contains("-l2\n+l2_mod\n"));
    assert!(d.contains("-l9\n+l9_mod\n"));

    let big_a: String = (0..1_500).map(|i| format!("old_{i}\n")).collect();
    let big_b: String = (0..1_500).map(|i| format!("new_{i}\n")).collect();
    let big_diff = unified_line_diff(&big_a, &big_b, "big_a", "big_b");
    assert!(big_diff.contains("@@ -1,1500 +1,1500 @@"));
}

#[test]
fn task3_structural_type_equality_and_program_diff_summary_preserve_address_spaces() {
    let p_loader = prov(ProvenanceKind::Loader, 9_000, "test");
    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);

    let define_node = |tx: &mut ProgramTx<'_>, u32_ty| {
        let node = tx.declare_struct("Node");
        let ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node,
                size: 8,
            })
            .expect("ptr");
        tx.define_struct(
            node,
            vec![
                FieldDef {
                    name: "val".to_string(),
                    offset: 0,
                    ty: u32_ty,
                },
                FieldDef {
                    name: "next".to_string(),
                    offset: 8,
                    ty: ptr,
                },
            ],
            16,
            8,
            false,
        )
        .expect("def");
        node
    };

    let (sig_a, sig_b_same, sig_b_diff) = {
        let alt = SpaceInfo::new(
            AddressSpaceId(1),
            "alt_ram",
            AddressSpaceKind::Ram,
            8,
            1,
            false,
            false,
        )
        .expect("alt space");
        let mut txa = db_a.begin();
        txa.add_space(alt.clone()).expect("add_space a");
        let u32_a = txa
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let node_a = define_node(&mut txa, u32_a);
        let _f1 = txa
            .add_function(
                Address::new(AddressSpaceId(0), 0x1000),
                "fn_ram",
                Some(16),
                Some(node_a),
                p_loader.clone(),
            )
            .expect("fa1");
        let _f2 = txa
            .add_function(
                Address::new(AddressSpaceId(1), 0x1000),
                "fn_s1",
                Some(16),
                Some(u32_a),
                p_loader.clone(),
            )
            .expect("fa2");
        let _ra = txa.commit().expect("ca");

        let mut txb = db_b.begin();
        txb.add_space(alt).expect("add_space b");
        let u64_b = txb
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .expect("u64");
        let u32_b = txb
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let node_b = define_node(&mut txb, u32_b);
        let _f1 = txb
            .add_function(
                Address::new(AddressSpaceId(0), 0x1000),
                "fn_ram_renamed",
                Some(16),
                Some(node_b),
                p_loader.clone(),
            )
            .expect("fb1");
        let _f2 = txb
            .add_function(
                Address::new(AddressSpaceId(1), 0x1000),
                "fn_s1",
                Some(16),
                Some(u64_b),
                p_loader,
            )
            .expect("fb2");
        let _rb = txb.commit().expect("cb");
        (node_a, node_b, u64_b)
    };

    let (va, vb) = (db_a.view(), db_b.view());
    assert_ne!(sig_a, sig_b_same);
    assert!(types_structurally_equal(
        va.types(),
        sig_a,
        vb.types(),
        sig_b_same
    ));
    assert!(!types_structurally_equal(
        va.types(),
        sig_a,
        vb.types(),
        sig_b_diff
    ));
    assert!(types_optionally_equal(va.types(), None, vb.types(), None));
    assert!(!types_optionally_equal(
        va.types(),
        Some(sig_a),
        vb.types(),
        None
    ));

    let summary = ProgramDiffSummary::from_views_by_address("r1", "r2", &va, &vb);
    assert_eq!(summary.matched_functions, 2);
    assert_eq!(summary.renamed_functions, 1);
    assert_eq!(summary.retyped_functions, 1);
    assert_eq!(summary.invariant_struct_count, 1);
    assert_eq!(summary.struct_drift_count, 0);
    assert!(summary.format_text().contains("r1 -> r2"));
}

// ---------------------------------------------------------------------------
// Task 4: BSim / FID accuracy, Fast Pass 3, placeholder filter, BB enrichment
// ---------------------------------------------------------------------------

#[test]
fn task4_fast_pass3_runs_on_byte_only_sigs_and_placeholder_filters_hex_addrs() {
    for p in ["", "sub_401000", "FUN_0010", "0x401000", "0XdeadBEEF"] {
        assert!(is_placeholder_name(p), "expected placeholder: {p}");
    }
    for n in ["0x", "0x123g", "memcpy"] {
        assert!(!is_placeholder_name(n), "expected non-placeholder: {n}");
    }

    assert!(compute_call_seq_hash(&["0x401000", "0x402000", "sub_1000"]).is_none());
    let h1 = compute_call_seq_hash(&["0x401000", "malloc", "free"]);
    let h2 = compute_call_seq_hash(&["malloc", "0Xdeadbeef", "free"]);
    assert!(h1.is_some());
    assert_eq!(h1, h2);

    let p_loader = prov(ProvenanceKind::Loader, 8_000, "test");
    let fn_a: [u8; 20] = [
        0x00, 0x01, 0x80, 0xd2, 0x21, 0x02, 0x80, 0xd2, 0x00, 0x00, 0x01, 0x8b, 0x00, 0x04, 0x00,
        0x91, 0xc0, 0x03, 0x5f, 0xd6,
    ];
    let fn_b: [u8; 20] = [
        0xe0, 0x05, 0x80, 0xd2, 0xa1, 0x06, 0x80, 0xd2, 0x00, 0x00, 0x01, 0x8b, 0x00, 0x10, 0x00,
        0x91, 0xc0, 0x03, 0x5f, 0xd6,
    ];

    let mut db_a = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    let mut db_b = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    {
        let mut txa = db_a.begin();
        add_text_seg(&mut txa, 0x1000, fn_a.to_vec(), p_loader.clone());
        let _fa = txa
            .add_function(ram(0x1000), "sub_1000", Some(20), None, p_loader.clone())
            .expect("fa");
        let _ra = txa.commit().expect("ca");

        let mut txb = db_b.begin();
        add_text_seg(&mut txb, 0x2000, fn_b.to_vec(), p_loader.clone());
        let _fb = txb
            .add_function(ram(0x2000), "sub_2000", Some(20), None, p_loader)
            .expect("fb");
        let _rb = txb.commit().expect("cb");
    }

    let (va, vb) = (db_a.view(), db_b.view());
    let d_byte = diff_programs(
        &va,
        &vb,
        &compute_byte_signatures(&va),
        &compute_byte_signatures(&vb),
    );
    assert_eq!(d_byte.matched.len(), 1);
    assert_eq!(d_byte.matched[0].kind, DiffMatchKind::FidStructural);

    let DiffOutcome::Fast(d_fast) = diff_programs_with_mode(&va, &vb, DiffMode::Fast) else {
        panic!("expected DiffOutcome::Fast");
    };
    assert_eq!(d_fast.matched.len(), 1);
    assert_eq!(d_fast.matched[0].kind, DiffMatchKind::FidStructural);
}

#[test]
fn task4_lifted_bb_enrichment_md_index_cfg_hash_and_fid_helpers() {
    let make_loop_cfg = |base: u64, off: u64| {
        vec![
            BasicBlockFeatures {
                id: 1 + off,
                addr: ram(base),
                byte_len: 12,
                mnemonics: vec!["COPY".to_string(), "INT_ADD".to_string()],
                succs: vec![2 + off],
                callees: BTreeSet::from(["0x401000".to_string(), "puts".to_string()]),
                is_entry: true,
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 2 + off,
                addr: ram(base + 0x20),
                byte_len: 16,
                mnemonics: vec!["INT_LESS".to_string(), "CBRANCH".to_string()],
                preds: vec![1 + off, 3 + off],
                succs: vec![3 + off, 4 + off],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 3 + off,
                addr: ram(base + 0x40),
                byte_len: 16,
                mnemonics: vec!["INT_ADD".to_string(), "BRANCH".to_string()],
                preds: vec![2 + off],
                succs: vec![2 + off],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 4 + off,
                addr: ram(base + 0x60),
                byte_len: 8,
                mnemonics: vec!["RETURN".to_string()],
                preds: vec![2 + off],
                is_exit: true,
                ..BasicBlockFeatures::default()
            },
        ]
    };

    let mut cfg_a = make_loop_cfg(0x1000, 0);
    let mut cfg_b = make_loop_cfg(0x9000, 100);
    enrich_basic_block_features(&mut cfg_a);
    enrich_basic_block_features(&mut cfg_b);

    assert_eq!(cfg_a[0].callees, BTreeSet::from(["puts".to_string()]));
    assert_eq!(cfg_a[0].idom, None);
    assert_eq!(cfg_a[1].idom, Some(1));
    assert_eq!(cfg_a[2].idom, Some(2));
    assert_eq!(cfg_a[3].idom, Some(2));
    assert!(cfg_a[1].is_loop_header);
    assert_eq!(cfg_a[1].loop_depth, 1);
    assert_eq!(cfg_a[2].loop_depth, 1);
    assert_eq!(cfg_a[3].loop_depth, 0);
    assert!(cfg_a[1].md_index_top_down.is_some());
    assert!(cfg_a[1].md_index_bottom_up.is_some());
    assert_eq!(cfg_a[1].edge_kinds, vec![2, 3]);

    let (md_a, md_b) = (
        compute_topological_md_index(&cfg_a),
        compute_topological_md_index(&cfg_b),
    );
    assert!(md_a.is_some());
    assert_eq!(md_a, md_b);
    let (edge_a, edge_b) = (compute_cfg_edge_hash(&cfg_a), compute_cfg_edge_hash(&cfg_b));
    assert!(edge_a.is_some());
    assert_eq!(edge_a, edge_b);

    let p_loader = prov(ProvenanceKind::Loader, 8_000, "test");
    let lib_code: [u8; 24] = [
        0x55, 0x48, 0x89, 0xe5, 0x48, 0x85, 0xff, 0x74, 0x0c, 0x8b, 0x07, 0x01, 0xf0, 0x83, 0xc0,
        0x2a, 0x5d, 0xc3, 0x31, 0xc0, 0x5d, 0xc3, 0x90, 0x90,
    ];
    let mut db_ref = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_tgt = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut txr = db_ref.begin();
        add_text_seg(&mut txr, 0x1000, lib_code.to_vec(), p_loader.clone());
        let _fr = txr
            .add_function(
                ram(0x1000),
                "custom_crc32",
                Some(24),
                None,
                p_loader.clone(),
            )
            .expect("fr");
        let _rr = txr.commit().expect("cr");

        let mut txt = db_tgt.begin();
        add_text_seg(&mut txt, 0x4000, lib_code.to_vec(), p_loader.clone());
        let _ft = txt
            .add_function(ram(0x4000), "sub_4000", Some(24), None, p_loader)
            .expect("ft");
        let _rt = txt.commit().expect("ct");
    }

    let (v_ref, v_tgt) = (db_ref.view(), db_tgt.view());
    let fid = FidIndex::from_program_view(&v_ref, Some("libfoo"));
    assert_eq!(fid.len(), 1);
    assert_eq!(
        fid.lookup_exact_hash(&fid.entries()[0].sig.exact_bytes_hash)
            .len(),
        1
    );

    let dem = fid.demarcate_program(&v_tgt, 8_000);
    assert_eq!(dem.matches.len(), 1);
    assert_eq!(dem.matches[0].matched_name, "custom_crc32");

    let lifted_a = BTreeMap::from([(
        0x1000u64,
        LiftedFunctionFeatures {
            md_index: md_a,
            cfg_edge_hash: edge_a,
            call_sequence: vec!["0x9999".to_string(), "puts".to_string(), "free".to_string()],
            ..LiftedFunctionFeatures::default()
        },
    )]);
    let lifted_b = BTreeMap::from([(
        0x4000u64,
        LiftedFunctionFeatures {
            md_index: md_b,
            cfg_edge_hash: edge_b,
            call_sequence: vec!["puts".to_string(), "0xabcd".to_string(), "free".to_string()],
            ..LiftedFunctionFeatures::default()
        },
    )]);
    let fid_opts = fid.as_bsim_options();
    let rep = diff_programs_bsim_with_features(&v_ref, &v_tgt, &lifted_a, &lifted_b, &fid_opts);
    assert_eq!(rep.cascade.matched.len(), 1);
    let rep_opt = diff_programs_bsim(&v_ref, &v_tgt, &fid_opts);
    assert_eq!(rep_opt.cascade.matched.len(), 1);
}

// ---------------------------------------------------------------------------
// Task 5: Declarative HookRule in LoadRecipe
// ---------------------------------------------------------------------------

#[test]
fn task5_load_recipe_hooks_backwards_compat_roundtrip_and_validation() {
    let base_recipe = LoadRecipe::from_options(LoadOptions::default());
    let serialized = serde_json::to_string(&base_recipe).expect("ser base");
    let legacy_json = serialized.replace(",\"hooks\":[]", "");
    assert!(!legacy_json.contains("\"hooks\""));
    let legacy: LoadRecipe = serde_json::from_str(&legacy_json).expect("legacy recipe");
    assert!(legacy.hooks.is_empty());

    let mk = |name: &str, selector: HookSelector, action: HookAction, enabled: bool| HookRule {
        name: name.to_string(),
        selector,
        action,
        enabled,
    };
    let pat = |s: &str, align: Option<u32>, exec: bool| HookSelector::BytePattern {
        pattern: s.to_string(),
        align,
        executable_only: exec,
    };
    let recipe = base_recipe
        .with_hook(mk(
            "bypass",
            HookSelector::Symbol("verify_sig".into()),
            HookAction::ReturnConst(1),
            true,
        ))
        .with_hook(mk(
            "nop_sleep",
            HookSelector::Address(0x401234),
            HookAction::Nop,
            true,
        ))
        .with_hook(mk(
            "pat_trap",
            pat("48 89 ?? 4? c3", Some(4), true),
            HookAction::Trap("hit".into()),
            true,
        ))
        .with_hook(mk(
            "str_lua",
            HookSelector::StringXref("expired".into()),
            HookAction::LuaScript("return 0".into()),
            false,
        ))
        .with_hook(mk(
            "fid_mc",
            HookSelector::FidHash("a".repeat(64)),
            HookAction::SimProc("memcpy".into()),
            true,
        ));

    recipe.validate_hooks().expect("all hooks valid");
    let decoded: LoadRecipe =
        serde_json::from_str(&serde_json::to_string(&recipe).expect("ser")).expect("de");
    assert_eq!(decoded, recipe);

    let bad_rules = [
        mk("   ", HookSelector::Address(0x1000), HookAction::Nop, true),
        mk(
            "bad_align",
            pat("90", Some(3), false),
            HookAction::Nop,
            true,
        ),
        mk("all_wild", pat("?? ??", None, false), HookAction::Nop, true),
        mk("odd_tok", pat("48 9", None, false), HookAction::Nop, true),
        mk(
            "bad_fid",
            HookSelector::FidHash("deadbeef".into()),
            HookAction::Nop,
            true,
        ),
        mk(
            "nul_lua",
            HookSelector::Address(0x1000),
            HookAction::LuaScript("return\0 0".into()),
            true,
        ),
        mk(
            "empty_sim",
            HookSelector::Symbol("foo".into()),
            HookAction::SimProc(String::new()),
            true,
        ),
    ];
    for rule in bad_rules {
        assert!(
            rule.validate().is_err(),
            "expected error for `{}`",
            rule.name
        );
    }
}

// ---------------------------------------------------------------------------
// Task 6: inspect_private_headers (ELF, PE, Mach-O, errors)
// ---------------------------------------------------------------------------

fn build_elf64_with_dynamic() -> Vec<u8> {
    let mut buf = vec![0u8; 0x500];
    let base_va = 0x40_0000u64;
    buf[0..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
    w16(&mut buf, 16, 3);
    w16(&mut buf, 18, 62);
    w32(&mut buf, 20, 1);
    w64(&mut buf, 24, base_va);
    w64(&mut buf, 32, 64);
    w16(&mut buf, 52, 64);
    w16(&mut buf, 54, 56);
    w16(&mut buf, 56, 5);

    let interp = b"/lib64/ld-linux-x86-64.so.2\0";
    buf[0x200..0x200 + interp.len()].copy_from_slice(interp);
    let dynstr = b"\0libc.so.6\0libdemo.so.1\0/opt/lib\0";
    buf[0x240..0x240 + dynstr.len()].copy_from_slice(dynstr);

    let dyn_entries: &[(u64, u64)] = &[
        (5, base_va + 0x240),
        (10, dynstr.len() as u64),
        (1, 1),
        (14, 11),
        (29, 24),
        (12, base_va + 0x100),
        (13, base_va + 0x120),
        (35, 16),
        (36, base_va + 0x400),
        (37, 8),
        (0, 0),
    ];
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        w64(&mut buf, 0x300 + i * 16, tag);
        w64(&mut buf, 0x300 + i * 16 + 8, val);
    }
    let phdrs = [
        (1u32, 5u32, 0u64, base_va, 0x500u64),
        (3, 4, 0x200, base_va + 0x200, interp.len() as u64),
        (
            2,
            6,
            0x300,
            base_va + 0x300,
            (dyn_entries.len() * 16) as u64,
        ),
        (0x6474_e552, 4, 0x300, base_va + 0x300, 0x100),
        (0x6474_e554, 4, 0x400, base_va + 0x400, 0x20),
    ];
    for (idx, (pt, pf, off, va, sz)) in phdrs.into_iter().enumerate() {
        let p = 64 + idx * 56;
        w32(&mut buf, p, pt);
        w32(&mut buf, p + 4, pf);
        w64(&mut buf, p + 8, off);
        w64(&mut buf, p + 16, va);
        w64(&mut buf, p + 24, va);
        w64(&mut buf, p + 32, sz);
        w64(&mut buf, p + 40, sz);
        w64(&mut buf, p + 48, 0x1000);
    }
    buf
}

fn build_pe64_with_data_dirs() -> Vec<u8> {
    let mut buf = vec![0u8; 0x400];
    buf[0..2].copy_from_slice(b"MZ");
    w32(&mut buf, 0x3c, 0x80);
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    w16(&mut buf, 0x84, 0x8664);
    w16(&mut buf, 0x86, 1);
    w16(&mut buf, 0x94, 128);
    w16(&mut buf, 0x96, 0x0022);
    let opt = 0x98;
    w16(&mut buf, opt, 0x020b);
    w32(&mut buf, opt + 16, 0x1000);
    w64(&mut buf, opt + 24, 0x0001_4000_0000);
    w32(&mut buf, opt + 32, 0x1000);
    w32(&mut buf, opt + 36, 0x0200);
    w32(&mut buf, opt + 56, 0x2000);
    w32(&mut buf, opt + 60, 0x0200);
    w16(&mut buf, opt + 68, 3);
    w32(&mut buf, opt + 108, 2);
    w32(&mut buf, opt + 112, 0x1800);
    w32(&mut buf, opt + 116, 0x40);
    w32(&mut buf, opt + 120, 0x1900);
    w32(&mut buf, opt + 124, 0x28);
    let sec = opt + 128;
    buf[sec..sec + 5].copy_from_slice(b".text");
    w32(&mut buf, sec + 8, 0x0200);
    w32(&mut buf, sec + 12, 0x1000);
    w32(&mut buf, sec + 16, 0x0200);
    w32(&mut buf, sec + 20, 0x0200);
    w32(&mut buf, sec + 36, 0x6000_0020);
    buf
}

fn build_macho64_with_load_commands() -> Vec<u8> {
    let dylib_name = b"/usr/lib/libSystem.B.dylib\0";
    let dylib_len = (24 + dylib_name.len()).div_ceil(8) * 8;
    let mut buf = vec![0u8; 0x300];
    w32(&mut buf, 0, 0xfeed_facf);
    w32(&mut buf, 4, 0x0100_000c);
    w32(&mut buf, 12, 2);
    w32(&mut buf, 16, 4);
    w32(&mut buf, 20, (72 + 24 + 24 + dylib_len) as u32);
    let mut pos = 32usize;
    w32(&mut buf, pos, 0x19);
    w32(&mut buf, pos + 4, 72);
    buf[pos + 8..pos + 14].copy_from_slice(b"__TEXT");
    w64(&mut buf, pos + 24, 0x1_0000_0000);
    w64(&mut buf, pos + 32, 0x4000);
    pos += 72;
    w32(&mut buf, pos, 0x1b);
    w32(&mut buf, pos + 4, 24);
    buf[pos + 8..pos + 24].copy_from_slice(&[
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ]);
    pos += 24;
    w32(&mut buf, pos, 0x8000_0028);
    w32(&mut buf, pos + 4, 24);
    w64(&mut buf, pos + 8, 0x200);
    pos += 24;
    w32(&mut buf, pos, 0x0c);
    w32(&mut buf, pos + 4, dylib_len as u32);
    w32(&mut buf, pos + 8, 24);
    buf[pos + 24..pos + 24 + dylib_name.len()].copy_from_slice(dylib_name);
    buf
}

#[test]
fn task6_inspect_private_headers_elf_pe_macho_and_errors() {
    assert!(matches!(
        inspect_private_headers(&[]),
        Err(LoaderError::EmptyInput)
    ));
    assert!(matches!(
        inspect_private_headers(&[0x90, 0x90, 0x90, 0xc3]),
        Err(LoaderError::UnsupportedFormat { .. })
    ));

    let elf_hdrs = inspect_private_headers(&build_elf64_with_dynamic()).expect("elf");
    let PrivateHeaders::Elf(elf) = &elf_hdrs else {
        panic!("expected PrivateHeaders::Elf");
    };
    assert!(elf.is_64 && elf.is_little_endian);
    assert_eq!(elf.program_headers.len(), 5);
    assert_eq!(elf.program_headers[0].kind, "LOAD");
    assert_eq!(elf.program_headers[0].flags_str, "r-x");
    assert_eq!(
        elf.program_headers[1].interpreter.as_deref(),
        Some("/lib64/ld-linux-x86-64.so.2")
    );
    assert_eq!(elf.program_headers[3].kind, "GNU_RELRO");
    assert_eq!(elf.program_headers[4].kind, "GNU_SFRAME");
    assert!(
        elf.dynamic
            .iter()
            .any(|d| d.tag_name == "NEEDED" && d.string_value.as_deref() == Some("libc.so.6"))
    );
    assert!(
        elf.dynamic
            .iter()
            .any(|d| d.tag_name == "SONAME" && d.string_value.as_deref() == Some("libdemo.so.1"))
    );
    assert!(
        elf.dynamic
            .iter()
            .any(|d| d.tag_name == "RUNPATH" && d.string_value.as_deref() == Some("/opt/lib"))
    );
    for tag in ["INIT", "FINI", "RELR", "RELRSZ", "RELRENT"] {
        assert!(
            elf.dynamic.iter().any(|d| d.tag_name == tag),
            "missing {tag}"
        );
    }
    let decoded: PrivateHeaders =
        serde_json::from_str(&serde_json::to_string(&elf_hdrs).expect("ser")).expect("de");
    assert_eq!(decoded, elf_hdrs);

    let PrivateHeaders::Pe(pe) = inspect_private_headers(&build_pe64_with_data_dirs()).expect("pe")
    else {
        panic!("expected PrivateHeaders::Pe");
    };
    assert!(pe.is_64 && pe.optional_header.magic == 0x020b);
    assert_eq!(pe.optional_header.base_of_data, None);
    assert_eq!(pe.optional_header.subsystem_name, "WINDOWS_CUI");
    assert_eq!(pe.data_directories.len(), 2);
    assert_eq!(pe.data_directories[0].name, "Export");
    assert_eq!(pe.data_directories[1].name, "Import");
    assert_eq!(pe.data_directories[1].size, 0x28);

    let PrivateHeaders::MachO(macho) =
        inspect_private_headers(&build_macho64_with_load_commands()).expect("macho")
    else {
        panic!("expected PrivateHeaders::MachO");
    };
    assert!(macho.is_64 && macho.is_little_endian);
    assert_eq!(macho.load_commands.len(), 4);
    assert_eq!(macho.load_commands[0].name, "LC_SEGMENT_64");
    assert!(
        macho.load_commands[0]
            .detail
            .as_deref()
            .is_some_and(|d| d.contains("segname=__TEXT"))
    );
    assert_eq!(
        macho.load_commands[1].detail.as_deref(),
        Some("01234567-89AB-CDEF-FEDC-BA9876543210")
    );
    assert_eq!(macho.load_commands[2].name, "LC_MAIN");
    assert_eq!(
        macho.load_commands[3].detail.as_deref(),
        Some("/usr/lib/libSystem.B.dylib")
    );
}

// ---------------------------------------------------------------------------
// Task 7: Typed JSON parsing in polyglot/runtimes.rs (asar)
// ---------------------------------------------------------------------------

#[cfg(feature = "polyglot")]
#[test]
fn task7_typed_asar_header_parses_valid_and_rejects_malformed() {
    use gndli_loader::parse_asar;

    let wrap_asar = |json: &str, payload: &[u8]| -> Vec<u8> {
        let jbytes = json.as_bytes();
        let pad = (4 - (jbytes.len() % 4)) % 4;
        let inner = 4 + jbytes.len() + pad;
        let outer = inner + 4;
        let mut out = Vec::with_capacity(8 + outer + payload.len());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(outer as u32).to_le_bytes());
        out.extend_from_slice(&(inner as u32).to_le_bytes());
        out.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
        out.extend_from_slice(jbytes);
        out.resize(out.len() + pad, 0);
        out.extend_from_slice(payload);
        out
    };

    let ok_json = r#"{"files":{"app":{"files":{"index.js":{"offset":"0","size":5},"extra.bin":{"offset":5,"size":3},"native.node":{"size":10,"unpacked":true}}}}}"#;
    let info = parse_asar(&wrap_asar(ok_json, b"12345abc")).expect("valid asar");
    assert_eq!(info.entries.len(), 3);
    assert_eq!(info.entries[0].path, "app/extra.bin");
    assert_eq!(info.entries[0].offset, Some(5));
    assert_eq!(info.entries[1].path, "app/index.js");
    assert_eq!(info.entries[1].offset, Some(0));
    assert_eq!(info.entries[2].path, "app/native.node");
    assert!(info.entries[2].unpacked);

    for bad in [
        r#"{"files":{"..":{"offset":"0","size":1}}}"#,
        r#"{"files":{"a.js":{"offset":"100","size":1}}}"#,
        r#"{"files":null}"#,
    ] {
        assert!(parse_asar(&wrap_asar(bad, b"x")).is_err());
    }
}
