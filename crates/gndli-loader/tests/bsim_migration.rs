//! Deterministic integration tests for `diff_programs_bsim`, `diff_programs_with_mode`,
//! cross-store `StructDriftAnalyzer`, and `v1 -> v2` epistemic migration (`plan_migration` /
//! `apply_migration`).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, FieldDef,
    Function, ParamDef, Perms, ProgramDb, Provenance, ProvenanceKind, Relocation, Segment,
    SymbolKind, TypeDef,
};
use gndli_loader::{
    BsimDiffOptions, BsimVector, CascadeStage, DiffMode, DiffOutcome, FunctionFeatures,
    MIGRATION_STATUS_KEY, MigrationOptions, MigrationStatus, StructDrift, StructDriftAnalyzer,
    apply_migration, diff_programs_bsim, diff_programs_with_mode, extract_program_features,
    plan_migration, types_structurally_equal,
};

fn ram(offset: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, offset)
}

fn prov(kind: ProvenanceKind, bps: u16, note: &str) -> Provenance {
    Provenance::new(kind, Confidence::new_clamped(bps), 0, note).expect("prov")
}

fn rel32_call(from: u64, to: u64) -> [u8; 5] {
    let disp = (to as i64 - (from as i64 + 5)) as i32;
    let d = disp.to_le_bytes();
    [0xe8, d[0], d[1], d[2], d[3]]
}

#[test]
fn bsim_auto_diff_masks_calls_extracts_strings_and_merges_features() {
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "test");

    // Program A:
    //   0x1000 leaf_a (16 bytes, unique exact)
    //   0x1020 caller_a (calls 0x1000 via e8 rel32, plus padding)
    //   0x1040 str_user_a (stripped, reloc points to "magic_banner_v1")
    //   0x1060 tweaked_a (stripped, x86_64 code)
    let mut text_a = vec![0x90u8; 0x200];
    let leaf_bytes = [
        0x55, 0x48, 0x89, 0xe5, 0x8d, 0x47, 0x2a, 0x0f, 0xaf, 0xc7, 0x35, 0x34, 0x12, 0x00, 0x00,
        0xc3,
    ];
    text_a[0x00..0x10].copy_from_slice(&leaf_bytes);
    let mut caller_a = vec![0x55, 0x48, 0x89, 0xe5];
    caller_a.extend_from_slice(&rel32_call(0x1024, 0x1000));
    caller_a.extend_from_slice(&[0x5d, 0xc3, 0x66, 0x90]);
    text_a[0x20..0x20 + caller_a.len()].copy_from_slice(&caller_a);
    let str_a = [
        0x48, 0x8d, 0x3d, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,
    ];
    text_a[0x40..0x40 + str_a.len()].copy_from_slice(&str_a);
    let tweak_a = [
        0x53, 0x48, 0x83, 0xec, 0x10, 0x48, 0x89, 0xfb, 0x0f, 0xb6, 0x03, 0x34, 0x55, 0x0f, 0xb6,
        0x4b, 0x01, 0x01, 0xc8, 0x48, 0x83, 0xc4, 0x10, 0x5b, 0xc3,
    ];
    text_a[0x60..0x60 + tweak_a.len()].copy_from_slice(&tweak_a);

    let mut ro_a = vec![0u8; 64];
    ro_a[0..16].copy_from_slice(b"magic_banner_v1\0");

    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let (fa_leaf, fa_caller, fa_str, fa_tweak) = {
        let mut tx = db_a.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, text_a.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text_a,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x5000, ro_a.len() as u64).expect("r"),
                Perms::READ,
                ".rodata",
                Some(0x200),
                false,
                ro_a,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let f1 = tx
            .add_function(ram(0x1000), "sub_1000", Some(16), None, p_loader.clone())
            .expect("f1");
        let f2 = tx
            .add_function(
                ram(0x1020),
                "sub_1020",
                Some(caller_a.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f2");
        let f3 = tx
            .add_function(
                ram(0x1040),
                "sub_1040",
                Some(str_a.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f3");
        let f4 = tx
            .add_function(
                ram(0x1060),
                "sub_1060",
                Some(tweak_a.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f4");
        tx.put_relocation(Relocation {
            addr: ram(0x1043),
            size: 4,
            kind: "R_X86_64_PC32".to_string(),
            target_symbol: None,
            target_addr: Some(ram(0x5000)),
            addend: -4,
            provenance: p_loader.clone(),
        })
        .expect("rel");
        let _rev = tx.commit().expect("commit");
        (f1, f2, f3, f4)
    };

    // Program B: functions shifted to different offsets so `e8 rel32` differs,
    // `str_user_b` has an extra nop so only StringJaccard matches it,
    // `tweaked_b` tweaks one immediate byte (0x55 -> 0x77) so only BsimComposite matches it.
    let mut text_b = vec![0x90u8; 0x300];
    text_b[0x100..0x110].copy_from_slice(&leaf_bytes); // 0x2100
    let mut caller_b = vec![0x55, 0x48, 0x89, 0xe5];
    caller_b.extend_from_slice(&rel32_call(0x2004, 0x2100)); // different displacement!
    caller_b.extend_from_slice(&[0x5d, 0xc3, 0x66, 0x90]);
    text_b[0x00..caller_b.len()].copy_from_slice(&caller_b); // 0x2000
    let str_b = [
        0x48, 0x8d, 0x3d, 0x11, 0x22, 0x33, 0x44, 0xb8, 0x02, 0x00, 0x00, 0x00, 0x90, 0xc3,
    ];
    text_b[0x40..0x40 + str_b.len()].copy_from_slice(&str_b); // 0x2040
    let mut tweak_b = tweak_a;
    tweak_b[12] = 0x77;
    text_b[0x80..0x80 + tweak_b.len()].copy_from_slice(&tweak_b); // 0x2080

    let mut ro_b = vec![0u8; 64];
    ro_b[16..32].copy_from_slice(b"magic_banner_v1\0");

    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let (fb_leaf, fb_caller, fb_str, fb_tweak) = {
        let mut tx = db_b.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, text_b.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text_b,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x6000, ro_b.len() as u64).expect("r"),
                Perms::READ,
                ".rodata",
                Some(0x300),
                false,
                ro_b,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let f1 = tx
            .add_function(ram(0x2100), "sub_2100", Some(16), None, p_loader.clone())
            .expect("f1");
        let f2 = tx
            .add_function(
                ram(0x2000),
                "sub_2000",
                Some(caller_b.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f2");
        let f3 = tx
            .add_function(
                ram(0x2040),
                "sub_2040",
                Some(str_b.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f3");
        let f4 = tx
            .add_function(
                ram(0x2080),
                "sub_2080",
                Some(tweak_b.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f4");
        tx.put_relocation(Relocation {
            addr: ram(0x2043),
            size: 4,
            kind: "R_X86_64_PC32".to_string(),
            target_symbol: None,
            target_addr: Some(ram(0x6010)),
            addend: -4,
            provenance: p_loader.clone(),
        })
        .expect("rel");
        let _rev = tx.commit().expect("commit");
        (f1, f2, f3, f4)
    };

    let va = db_a.view();
    let vb = db_b.view();

    let feats_a = extract_program_features(&va);
    assert!(feats_a[&fa_caller].callees.contains(&fa_leaf));
    assert!(feats_a[&fa_str].string_refs.contains("magic_banner_v1"));
    assert!(feats_a[&fa_tweak].bsim.is_some());

    let report = diff_programs_bsim(&va, &vb, &BsimDiffOptions::default());
    let stage_of = |a, b| {
        report
            .cascade
            .matched
            .iter()
            .find(|m| m.func_a == a && m.func_b == b)
            .map(|m| m.stage)
    };
    assert_eq!(stage_of(fa_leaf, fb_leaf), Some(CascadeStage::ExactHash));
    assert_eq!(
        stage_of(fa_caller, fb_caller),
        Some(CascadeStage::MaskedHash)
    );
    assert_eq!(stage_of(fa_str, fb_str), Some(CascadeStage::StringJaccard));
    assert_eq!(
        stage_of(fa_tweak, fb_tweak),
        Some(CascadeStage::BsimComposite)
    );
    assert!(report.cascade.unmatched_a.is_empty());
    assert!(report.cascade.unmatched_b.is_empty());

    // `diff_programs_with_mode` dispatches both Fast and Bsim cleanly.
    let fast = diff_programs_with_mode(&va, &vb, DiffMode::Fast);
    assert_eq!(fast.mode(), DiffMode::Fast);
    let bsim_out = diff_programs_with_mode(&va, &vb, DiffMode::Bsim);
    assert_eq!(bsim_out.mode(), DiffMode::Bsim);
    assert_eq!(bsim_out.matched_count(), 4);
    assert_eq!(DiffOutcome::Bsim(report.clone()), bsim_out);

    // Caller-supplied pre-lifted BsimVector overrides auto-extracted vector.
    let custom_vec = BsimVector::from_features(&["custom_op"], &[], &[], &["custom_s"]);
    let mut extra_a = BTreeMap::new();
    extra_a.insert(
        fa_tweak,
        FunctionFeatures {
            bsim: Some(custom_vec.clone()),
            string_refs: BTreeSet::from(["merged_tag".to_string()]),
            ..FunctionFeatures::default()
        },
    );
    let mut extra_b = BTreeMap::new();
    extra_b.insert(
        fb_tweak,
        FunctionFeatures {
            bsim: Some(custom_vec),
            string_refs: BTreeSet::from(["merged_tag".to_string()]),
            ..FunctionFeatures::default()
        },
    );
    let merged_rep = diff_programs_bsim(
        &va,
        &vb,
        &BsimDiffOptions {
            features_a: Some(&extra_a),
            features_b: Some(&extra_b),
            fid: None,
        },
    );
    let m = merged_rep
        .cascade
        .matched
        .iter()
        .find(|m| m.func_a == fa_tweak && m.func_b == fb_tweak)
        .expect("matched with merged features");
    assert_eq!(m.stage, CascadeStage::StringJaccard);
    assert_eq!(m.bsim_cosine_bps, Some(10_000));
}

#[test]
fn cross_store_struct_drift_handles_renumbered_and_recursive_types() {
    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);

    let (a_node, a_hdr) = {
        let mut tx = db_a.begin();
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("t");
        let u64_t = tx
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .expect("t");
        let node = tx.declare_struct("Node");
        let node_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node,
                size: 8,
            })
            .expect("p");
        tx.define_struct(
            node,
            vec![
                FieldDef {
                    name: "val".to_string(),
                    offset: 0,
                    ty: u32_t,
                },
                FieldDef {
                    name: "next".to_string(),
                    offset: 8,
                    ty: node_ptr,
                },
            ],
            16,
            8,
            false,
        )
        .expect("def");
        let hdr = tx
            .intern_type(TypeDef::Struct {
                name: "Hdr".to_string(),
                fields: vec![
                    FieldDef {
                        name: "magic".to_string(),
                        offset: 0,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "len".to_string(),
                        offset: 8,
                        ty: u64_t,
                    },
                ],
                size: 16,
                align: 8,
                is_packed: false,
            })
            .expect("hdr");
        let _rev = tx.commit().expect("c");
        (node, hdr)
    };

    // Insert filler dummy types in `db_b` so every TypeId differs from `db_a`.
    let (b_node, b_hdr) = {
        let mut tx = db_b.begin();
        let _d1 = tx.intern_type(TypeDef::Bool).expect("d1");
        let _d2 = tx.intern_type(TypeDef::Float { bits: 32 }).expect("d2");
        let u64_t = tx
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .expect("t");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("t");
        let node = tx.declare_struct("Node");
        let node_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node,
                size: 8,
            })
            .expect("p");
        tx.define_struct(
            node,
            vec![
                FieldDef {
                    name: "val".to_string(),
                    offset: 0,
                    ty: u32_t,
                },
                FieldDef {
                    name: "next".to_string(),
                    offset: 8,
                    ty: node_ptr,
                },
            ],
            16,
            8,
            false,
        )
        .expect("def");
        // Shift `len` by +4 bytes due to inserted `flags` field.
        let hdr = tx
            .intern_type(TypeDef::Struct {
                name: "Hdr".to_string(),
                fields: vec![
                    FieldDef {
                        name: "magic".to_string(),
                        offset: 0,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "flags".to_string(),
                        offset: 4,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "len".to_string(),
                        offset: 12,
                        ty: u64_t,
                    },
                ],
                size: 20,
                align: 4,
                is_packed: true,
            })
            .expect("hdr");
        let _rev = tx.commit().expect("c");
        (node, hdr)
    };

    assert_ne!(a_node, b_node);
    assert!(types_structurally_equal(
        db_a.view().types(),
        a_node,
        db_b.view().types(),
        b_node
    ));
    assert_eq!(
        StructDriftAnalyzer::compare_in_stores(
            db_a.view().types(),
            a_node,
            db_b.view().types(),
            b_node
        ),
        StructDrift::Invariant
    );
    assert_eq!(
        StructDriftAnalyzer::compare_in_stores(
            db_a.view().types(),
            a_hdr,
            db_b.view().types(),
            b_hdr
        ),
        StructDrift::LayoutShifted {
            pivot_offset: 8,
            delta_bytes: 4,
            shifted_fields: vec!["len".to_string()],
        }
    );
}

#[test]
fn epistemic_migration_four_states_confidence_and_idempotency() {
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "loader");
    let p_user = prov(ProvenanceKind::User, 9_800, "analyst");
    let p_low = prov(ProvenanceKind::Agent, 6_500, "guess");
    let p_high = prov(ProvenanceKind::User, 10_000, "verified_v2");

    // 1. identical_fn: exact bytes -> IdenticalClosed (copies name, entry+interior comment, sig, noreturn, cc, recursive struct)
    // 2. callee_sig_changed: exact bytes -> contract_changed (signature changed) -> ModifiedWithPrior
    // 3. caller_reopen: exact masked bytes, calls callee_sig_changed -> CallerReopenOnContractChange
    // 4. kept_high_conf: exact bytes, new has higher-conf non-placeholder name -> NOT overwritten
    // 5. modified_named: matched by Name, body changed -> ModifiedWithPrior (entry comment copied, interior skipped)
    // 6. net_new: only in B -> NetNew
    let b_ident = [
        0x55, 0x48, 0x89, 0xe5, 0xb8, 0x2a, 0x00, 0x00, 0x00, 0x5d, 0xc3, 0x90,
    ];
    let b_callee = [
        0x55, 0x48, 0x89, 0xe5, 0x89, 0xf8, 0x83, 0xc0, 0x07, 0x5d, 0xc3, 0x90,
    ];
    let mut b_caller_a = vec![0x55, 0x48, 0x89, 0xe5];
    b_caller_a.extend_from_slice(&rel32_call(0x1044, 0x1020));
    b_caller_a.extend_from_slice(&[0x5d, 0xc3]);
    let b_keep = [
        0x48, 0x31, 0xc0, 0x48, 0xff, 0xc0, 0x48, 0x01, 0xf8, 0xc3, 0x66, 0x90,
    ];
    let b_mod_a = [0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90];
    let b_mod_b = [0xb8, 0x02, 0x00, 0x00, 0x00, 0x90, 0xc3, 0x90, 0x90, 0x90];
    let b_new = [0x31, 0xc0, 0xf7, 0xd0, 0x0f, 0xc8, 0xc3];

    let mut text_a = vec![0x90u8; 0x200];
    text_a[0x00..b_ident.len()].copy_from_slice(&b_ident);
    text_a[0x20..0x20 + b_callee.len()].copy_from_slice(&b_callee);
    text_a[0x40..0x40 + b_caller_a.len()].copy_from_slice(&b_caller_a);
    text_a[0x60..0x60 + b_keep.len()].copy_from_slice(&b_keep);
    text_a[0x80..0x80 + b_mod_a.len()].copy_from_slice(&b_mod_a);

    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db_a.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, text_a.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text_a,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let i32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .expect("i32");
        let rec = tx.declare_struct("ListItem");
        let rec_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: rec,
                size: 8,
            })
            .expect("ptr");
        tx.define_struct(
            rec,
            vec![FieldDef {
                name: "next".to_string(),
                offset: 0,
                ty: rec_ptr,
            }],
            8,
            8,
            false,
        )
        .expect("def");
        let sig_1 = tx
            .intern_type(TypeDef::FuncProto {
                ret: i32_t,
                params: vec![ParamDef {
                    name: Some("x".to_string()),
                    ty: i32_t,
                }],
                variadic: false,
                calling_conv: Some("SysV".to_string()),
            })
            .expect("sig1");

        let mut f_ident =
            Function::new(tx.alloc_func_id(), ram(0x1000), "panic_die", p_user.clone())
                .with_size(Some(b_ident.len() as u64))
                .with_signature(Some(sig_1))
                .with_noreturn(true)
                .with_calling_conv(Some("SysV".to_string()));
        f_ident.provenance = p_user.clone();
        tx.put_function(f_ident).expect("fi");
        let _s = tx
            .add_symbol(
                "panic_die",
                ram(0x1000),
                b_ident.len() as u64,
                SymbolKind::Function,
                None,
                p_user.clone(),
            )
            .expect("si");
        tx.put_annotation(Annotation {
            addr: ram(0x1000),
            key: "comment".to_string(),
            text: "entry comment".to_string(),
            provenance: p_user.clone(),
        })
        .expect("a1");
        tx.put_annotation(Annotation {
            addr: ram(0x1004),
            key: "comment".to_string(),
            text: "interior comment".to_string(),
            provenance: p_user.clone(),
        })
        .expect("a2");

        let _fc = tx
            .add_function(
                ram(0x1020),
                "compute_v",
                Some(b_callee.len() as u64),
                Some(sig_1),
                p_user.clone(),
            )
            .expect("fc");
        let _fcr = tx
            .add_function(
                ram(0x1040),
                "dispatch_v",
                Some(b_caller_a.len() as u64),
                None,
                p_user.clone(),
            )
            .expect("fcr");
        let _fk = tx
            .add_function(
                ram(0x1060),
                "low_conf_guess",
                Some(b_keep.len() as u64),
                None,
                p_low.clone(),
            )
            .expect("fk");
        tx.put_annotation(Annotation {
            addr: ram(0x1060),
            key: "comment".to_string(),
            text: "stale comment".to_string(),
            provenance: p_low.clone(),
        })
        .expect("ak");

        let _fm = tx
            .add_function(
                ram(0x1080),
                "format_msg",
                Some(b_mod_a.len() as u64),
                None,
                p_user.clone(),
            )
            .expect("fm");
        tx.put_annotation(Annotation {
            addr: ram(0x1080),
            key: "comment".to_string(),
            text: "mod entry".to_string(),
            provenance: p_user.clone(),
        })
        .expect("am1");
        tx.put_annotation(Annotation {
            addr: ram(0x1084),
            key: "comment".to_string(),
            text: "mod interior must not copy".to_string(),
            provenance: p_user.clone(),
        })
        .expect("am2");
        let _rev = tx.commit().expect("ca");
    }

    let mut b_caller_b = vec![0x55, 0x48, 0x89, 0xe5];
    b_caller_b.extend_from_slice(&rel32_call(0x2084, 0x2030));
    b_caller_b.extend_from_slice(&[0x5d, 0xc3]);

    let mut text_b = vec![0x90u8; 0x300];
    text_b[0x10..0x10 + b_ident.len()].copy_from_slice(&b_ident); // 0x2010
    text_b[0x30..0x30 + b_callee.len()].copy_from_slice(&b_callee); // 0x2030
    text_b[0x80..0x80 + b_caller_b.len()].copy_from_slice(&b_caller_b); // 0x2080
    text_b[0xa0..0xa0 + b_keep.len()].copy_from_slice(&b_keep); // 0x20a0
    text_b[0xc0..0xc0 + b_mod_b.len()].copy_from_slice(&b_mod_b); // 0x20c0
    text_b[0xf0..0xf0 + b_new.len()].copy_from_slice(&b_new); // 0x20f0

    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let (fb_ident, fb_callee, fb_caller, fb_keep, fb_mod, fb_new) = {
        let mut tx = db_b.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, text_b.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text_b,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let i32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .expect("i32");
        // Changed signature: 2 params instead of 1!
        let sig_2 = tx
            .intern_type(TypeDef::FuncProto {
                ret: i32_t,
                params: vec![
                    ParamDef {
                        name: Some("x".to_string()),
                        ty: i32_t,
                    },
                    ParamDef {
                        name: Some("y".to_string()),
                        ty: i32_t,
                    },
                ],
                variadic: false,
                calling_conv: Some("SysV".to_string()),
            })
            .expect("sig2");

        let f1 = tx
            .add_function(
                ram(0x2010),
                "sub_2010",
                Some(b_ident.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f1");
        let f2 = tx
            .add_function(
                ram(0x2030),
                "sub_2030",
                Some(b_callee.len() as u64),
                Some(sig_2),
                p_loader.clone(),
            )
            .expect("f2");
        let f3 = tx
            .add_function(
                ram(0x2080),
                "sub_2080",
                Some(b_caller_b.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f3");
        let f4 = tx
            .add_function(
                ram(0x20a0),
                "authoritative_name",
                Some(b_keep.len() as u64),
                None,
                p_high.clone(),
            )
            .expect("f4");
        tx.put_annotation(Annotation {
            addr: ram(0x20a0),
            key: "comment".to_string(),
            text: "verified v2 comment".to_string(),
            provenance: p_high.clone(),
        })
        .expect("ak");
        let f5 = tx
            .add_function(
                ram(0x20c0),
                "format_msg",
                Some(b_mod_b.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f5");
        let f6 = tx
            .add_function(
                ram(0x20f0),
                "sub_20f0",
                Some(b_new.len() as u64),
                None,
                p_loader.clone(),
            )
            .expect("f6");
        let _rev = tx.commit().expect("cb");
        (f1, f2, f3, f4, f5, f6)
    };

    let va = db_a.view();
    let vb = db_b.view();
    let diff1 = diff_programs_bsim(&va, &vb, &BsimDiffOptions::default());
    let diff2 = diff_programs_bsim(&va, &vb, &BsimDiffOptions::default());
    assert_eq!(diff1, diff2, "BSim diff must be deterministic");

    let opts = MigrationOptions::default();
    let plan1 = plan_migration(&va, &vb, &diff1, &opts);
    let plan2 = plan_migration(&va, &vb, &diff1, &opts);
    assert_eq!(plan1, plan2, "MigrationPlan must be deterministic");

    assert_eq!(
        plan1.entry_for(fb_ident).expect("e1").status,
        MigrationStatus::IdenticalClosed
    );
    assert_eq!(
        plan1.entry_for(fb_callee).expect("e2").status,
        MigrationStatus::ModifiedWithPrior
    );
    assert!(plan1.entry_for(fb_callee).expect("e2").contract_changed);
    let e_caller = plan1.entry_for(fb_caller).expect("e3");
    assert_eq!(
        e_caller.status,
        MigrationStatus::CallerReopenOnContractChange
    );
    assert_eq!(e_caller.changed_callees, vec![fb_callee]);
    assert_eq!(
        plan1.entry_for(fb_keep).expect("e4").status,
        MigrationStatus::IdenticalClosed
    );
    assert_eq!(
        plan1.entry_for(fb_mod).expect("e5").status,
        MigrationStatus::ModifiedWithPrior
    );
    assert_eq!(
        plan1.entry_for(fb_new).expect("e6").status,
        MigrationStatus::NetNew
    );

    let applied = apply_migration(&va, &mut db_b, &plan1, &opts).expect("apply");
    assert_eq!(applied.functions_renamed, 3); // panic_die, compute_v, dispatch_v
    assert_eq!(applied.signatures_copied, 1); // panic_die
    assert!(applied.skipped_lower_confidence >= 2); // authoritative_name + verified comment
    assert!(applied.types_copied >= 2); // ListItem + Pointer + FuncProto

    let v2 = db_b.view();
    let fi = v2.function(fb_ident).expect("fi");
    assert_eq!(fi.name, "panic_die");
    assert!(fi.is_noreturn);
    assert_eq!(fi.calling_conv.as_deref(), Some("SysV"));
    assert!(fi.signature.is_some());
    assert_eq!(
        v2.annotation(ram(0x2010), "comment").expect("c").text,
        "entry comment"
    );
    assert_eq!(
        v2.annotation(ram(0x2014), "comment").expect("ci").text,
        "interior comment"
    );
    assert!(
        v2.symbols_at(ram(0x2010))
            .iter()
            .any(|s| s.name == "panic_die")
    );
    assert!(v2.types().iter().any(|(_, d)| matches!(
        d,
        TypeDef::Struct { name, .. } if name == "ListItem"
    )));

    // Higher-confidence symbol and comment preserved untouched.
    assert_eq!(v2.function(fb_keep).expect("fk").name, "authoritative_name");
    assert_eq!(
        v2.annotation(ram(0x20a0), "comment").expect("ck").text,
        "verified v2 comment"
    );

    // Modified function gets entry comment, NOT shifted interior comment.
    assert_eq!(
        v2.annotation(ram(0x20c0), "comment").expect("cm").text,
        "mod entry"
    );
    assert!(v2.annotation(ram(0x20c4), "comment").is_none());

    // Status annotations recorded.
    assert_eq!(
        v2.annotation(ram(0x2080), MIGRATION_STATUS_KEY)
            .expect("st")
            .text,
        "caller_reopen_on_contract_change"
    );
    assert_eq!(
        v2.annotation(ram(0x20f0), MIGRATION_STATUS_KEY)
            .expect("st")
            .text,
        "net_new"
    );

    // Idempotent second run.
    let applied2 = apply_migration(&va, &mut db_b, &plan1, &opts).expect("apply2");
    assert_eq!(applied2.functions_renamed, 0);
    assert_eq!(applied2.symbols_updated, 0);
    assert_eq!(applied2.signatures_copied, 0);
    assert_eq!(applied2.annotations_copied, 0);
    assert_eq!(applied2.types_copied, 0);
    assert_eq!(applied2.status_annotations_written, 0);
    assert_eq!(applied2.revision, applied.revision);
}

#[test]
fn migration_struct_drift_reopens_caller_and_min_conf_filters() {
    let p_user = prov(ProvenanceKind::User, 9_500, "analyst");
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "loader");

    let callee_code = [0x48, 0x8b, 0x47, 0x04, 0x48, 0x01, 0xc0, 0xc3];
    let mut caller_a = vec![0x55, 0x48, 0x89, 0xe5];
    caller_a.extend_from_slice(&rel32_call(0x1024, 0x1000));
    caller_a.extend_from_slice(&[0x5d, 0xc3]);

    let mut text_a = vec![0x90u8; 0x100];
    text_a[0x00..callee_code.len()].copy_from_slice(&callee_code);
    text_a[0x20..0x20 + caller_a.len()].copy_from_slice(&caller_a);
    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db_a.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, text_a.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text_a,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let pkt = tx
            .intern_type(TypeDef::Struct {
                name: "Pkt".to_string(),
                fields: vec![
                    FieldDef {
                        name: "a".to_string(),
                        offset: 0,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "b".to_string(),
                        offset: 4,
                        ty: u32_t,
                    },
                ],
                size: 8,
                align: 4,
                is_packed: false,
            })
            .expect("pkt");
        let pkt_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: pkt,
                size: 8,
            })
            .expect("ptr");
        let sig = tx
            .intern_type(TypeDef::FuncProto {
                ret: u32_t,
                params: vec![ParamDef {
                    name: Some("p".to_string()),
                    ty: pkt_ptr,
                }],
                variadic: false,
                calling_conv: None,
            })
            .expect("sig");
        let _f1 = tx
            .add_function(
                ram(0x1000),
                "read_pkt",
                Some(callee_code.len() as u64),
                Some(sig),
                p_user.clone(),
            )
            .expect("f1");
        let _f2 = tx
            .add_function(
                ram(0x1020),
                "handle_pkt",
                Some(caller_a.len() as u64),
                None,
                p_user.clone(),
            )
            .expect("f2");
        let _rev = tx.commit().expect("ca");
    }

    let mut caller_b = vec![0x55, 0x48, 0x89, 0xe5];
    caller_b.extend_from_slice(&rel32_call(0x2044, 0x2000));
    caller_b.extend_from_slice(&[0x5d, 0xc3]);
    let mut text_b = vec![0x90u8; 0x100];
    text_b[0x00..callee_code.len()].copy_from_slice(&callee_code);
    text_b[0x40..0x40 + caller_b.len()].copy_from_slice(&caller_b);
    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let (fb_callee, fb_caller) = {
        let mut tx = db_b.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, text_b.len() as u64).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text_b,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        // Insert `pad` at offset 4 -> shifts `b` from 4 to 8 (LayoutShifted).
        let pkt = tx
            .intern_type(TypeDef::Struct {
                name: "Pkt".to_string(),
                fields: vec![
                    FieldDef {
                        name: "a".to_string(),
                        offset: 0,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "pad".to_string(),
                        offset: 4,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "b".to_string(),
                        offset: 8,
                        ty: u32_t,
                    },
                ],
                size: 12,
                align: 4,
                is_packed: false,
            })
            .expect("pkt");
        let pkt_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: pkt,
                size: 8,
            })
            .expect("ptr");
        let sig = tx
            .intern_type(TypeDef::FuncProto {
                ret: u32_t,
                params: vec![ParamDef {
                    name: Some("p".to_string()),
                    ty: pkt_ptr,
                }],
                variadic: false,
                calling_conv: None,
            })
            .expect("sig");
        let f1 = tx
            .add_function(
                ram(0x2000),
                "sub_2000",
                Some(callee_code.len() as u64),
                Some(sig),
                p_loader.clone(),
            )
            .expect("f1");
        let f2 = tx
            .add_function(
                ram(0x2040),
                "sub_2040",
                Some(caller_b.len() as u64),
                None,
                prov(ProvenanceKind::User, 10_000, "explicit_user_placeholder"),
            )
            .expect("f2");
        let _rev = tx.commit().expect("cb");
        (f1, f2)
    };

    let va = db_a.view();
    let vb = db_b.view();
    let diff = diff_programs_bsim(&va, &vb, &BsimDiffOptions::default());
    assert_eq!(diff.struct_drifts.len(), 1);
    let plan = plan_migration(&va, &vb, &diff, &MigrationOptions::default());
    assert_eq!(
        plan.entry_for(fb_callee).expect("e1").status,
        MigrationStatus::ModifiedWithPrior
    );
    assert_eq!(
        plan.entry_for(fb_caller).expect("e2").status,
        MigrationStatus::CallerReopenOnContractChange
    );

    // A User-authored placeholder at higher confidence (10_000 vs 9_500*9_700/10_000) is kept.
    let rep = apply_migration(&va, &mut db_b, &plan, &MigrationOptions::default()).expect("apply");
    assert_eq!(rep.functions_renamed, 1); // only read_pkt
    assert_eq!(
        db_b.view().function(fb_caller).expect("fc").name,
        "sub_2040"
    );

    // Threshold strictly above 9_700 turns the MaskedHash match into NetNew.
    let strict = MigrationOptions {
        min_match_confidence_bps: 9_900,
        ..MigrationOptions::default()
    };
    let strict_plan = plan_migration(&va, &vb, &diff, &strict);
    assert_eq!(
        strict_plan.entry_for(fb_caller).expect("e2").status,
        MigrationStatus::NetNew
    );
}
