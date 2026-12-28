//! Gate-R tests for [`FactStore`] / [`FleetIndex`] persistence, live/snapshot-seeded concolic
//! execution ([`concolic_from_emu`] / [`concolic_from_snapshot`]) with replay verification, and
//! real-ISA `gndli_ir::fmt` rendering under `.sla` v4.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use std::time::Instant;

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE, Perms, RevisionId};
use gndli_decomp::classify_exemption;
use gndli_emu::{Emulator, PagePerm};
use gndli_ir::{
    IrFormatOptions, MidFunc, OptConfig, build_mid_func, format_decoded_inst, format_mid_func,
    format_mid_func_view,
};
use gndli_lift::{Lifter, LruLiftCache, lift_function};
use gndli_loader::{LoadOptions, load_file};
use gndli_query::{
    Atom, BitwuzlaCliSolver, FACT_STORE_MAGIC, FactStore, FleetEntryMeta, FleetIndex,
    FleetManifest, FleetQuery, LiveSeedState, LiveSymbexConfig, MAX_SYMBOLIC_MEM_BYTES,
    PureRustBvSolver, QueryBudget, QueryError, STORE_FORMAT_VERSION, SolverResult, SymArena,
    SymBinaryOp, SymSolver, SymTarget, SymbolicMemRange, Z3CliSolver, compute_binary_digest,
    compute_binary_digest_with_spec, concolic_from_emu, concolic_from_snapshot,
    extract_facts_with_isa,
};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("gndli_qtest_{tag}_{}_{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

fn build_frame(
    magic: &[u8; 8],
    version: u16,
    reserved: u16,
    flags: u32,
    payload: &[u8],
) -> Vec<u8> {
    let len = payload.len() as u64;
    let mut h = blake3::Hasher::new();
    h.update(magic);
    h.update(&version.to_le_bytes());
    h.update(&reserved.to_le_bytes());
    h.update(&flags.to_le_bytes());
    h.update(&len.to_le_bytes());
    h.update(payload);
    let digest = h.finalize();
    let mut out = Vec::with_capacity(56 + payload.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&reserved.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(digest.as_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn sample_store(seq: u64) -> FactStore {
    let rev = RevisionId {
        seq,
        digest: [seq as u8; 32],
    };
    let mut s = FactStore::new(rev);
    let _a = s.insert_fact("edge", vec![Atom::Uint(1), Atom::Uint(2)]);
    let _b = s.insert_fact("edge", vec![Atom::Uint(2), Atom::Uint(3)]);
    let _c = s.insert_fact(
        "meta",
        vec![
            Atom::Int(-42),
            Atom::Uint(u128::MAX),
            Atom::Str("hello".into()),
            Atom::Addr(Address::new(DEFAULT_RAM_SPACE, 0x401000)),
            Atom::Bool(true),
        ],
    );
    s
}

#[test]
fn fact_store_roundtrip_determinism_and_error_cases() {
    let s1 = sample_store(7);
    let mut s2 = FactStore::new(RevisionId {
        seq: 7,
        digest: [7u8; 32],
    });
    // Insert in reverse order to confirm byte-identical serialization.
    let _c = s2.insert_fact(
        "meta",
        vec![
            Atom::Int(-42),
            Atom::Uint(u128::MAX),
            Atom::Str("hello".into()),
            Atom::Addr(Address::new(DEFAULT_RAM_SPACE, 0x401000)),
            Atom::Bool(true),
        ],
    );
    let _b = s2.insert_fact("edge", vec![Atom::Uint(2), Atom::Uint(3)]);
    let _a = s2.insert_fact("edge", vec![Atom::Uint(1), Atom::Uint(2)]);

    let b1 = s1.to_bytes().expect("encode s1");
    let b2 = s2.to_bytes().expect("encode s2");
    assert_eq!(
        b1, b2,
        "FactStore::to_bytes must be insertion-order independent"
    );

    let decoded = FactStore::from_bytes(&b1).expect("decode");
    assert_eq!(decoded, s1);
    assert_eq!(decoded.digest(), s1.digest());

    // Empty store round-trips cleanly.
    let empty = FactStore::default();
    let eb = empty.to_bytes().expect("encode empty");
    assert_eq!(FactStore::from_bytes(&eb).expect("decode empty"), empty);

    // Path save/load round-trip and limit enforcement.
    let dir = temp_dir("store");
    let path = dir.join("nested").join("facts.gfs");
    s1.save_to_path(&path).expect("save");
    assert_eq!(FactStore::load_from_path(&path).expect("load"), s1);
    assert!(matches!(
        FactStore::load_from_path_with_limit(&path, b1.len() - 1),
        Err(QueryError::CodecError(_))
    ));
    assert!(matches!(
        FactStore::load_from_path(dir.join("missing.gfs")),
        Err(QueryError::CodecError(_))
    ));

    // Truncated / empty / trailing / oversized.
    assert!(FactStore::from_bytes(&[]).is_err());
    assert!(FactStore::from_bytes(&b1[..55]).is_err());
    assert!(FactStore::from_bytes(&b1[..b1.len() - 1]).is_err());
    let mut with_tail = b1.clone();
    with_tail.push(0);
    assert!(FactStore::from_bytes(&with_tail).is_err());
    assert!(FactStore::from_bytes_with_limit(&b1, b1.len() - 1).is_err());
    assert!(s1.to_bytes_with_limit(b1.len() - 1).is_err());

    // Bad magic, version, reserved, flags, checksum, payload bitflip.
    let mut bad = b1.clone();
    bad[0] ^= 0xff;
    assert!(FactStore::from_bytes(&bad).is_err());

    let mut bad = b1.clone();
    bad[16] ^= 0x01; // checksum byte
    assert!(FactStore::from_bytes(&bad).is_err());

    let mut bad = b1.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01; // payload byte
    assert!(FactStore::from_bytes(&bad).is_err());

    let payload = &b1[56..];
    assert!(
        FactStore::from_bytes(&build_frame(
            FACT_STORE_MAGIC,
            STORE_FORMAT_VERSION + 1,
            0,
            0,
            payload
        ))
        .is_err()
    );
    assert!(
        FactStore::from_bytes(&build_frame(
            FACT_STORE_MAGIC,
            STORE_FORMAT_VERSION,
            1,
            0,
            payload
        ))
        .is_err()
    );
    assert!(
        FactStore::from_bytes(&build_frame(
            FACT_STORE_MAGIC,
            STORE_FORMAT_VERSION,
            0,
            2,
            payload
        ))
        .is_err()
    );

    // Cross-magic rejection (FleetManifest passed to FactStore).
    let mf_bytes = FleetManifest::default()
        .to_bytes()
        .expect("encode manifest");
    assert!(FactStore::from_bytes(&mf_bytes).is_err());

    // Trailing byte inside postcard payload.
    let mut trailing_payload = payload.to_vec();
    trailing_payload.push(0xaa);
    let framed = build_frame(
        FACT_STORE_MAGIC,
        STORE_FORMAT_VERSION,
        0,
        0,
        &trailing_payload,
    );
    assert!(FactStore::from_bytes(&framed).is_err());

    // Valid BLAKE3 frame with duplicate relation names must fail loudly.
    let dup_wire = (
        RevisionId::default(),
        vec![
            ("a", vec![vec![Atom::Uint(1)]]),
            ("a", vec![vec![Atom::Uint(2)]]),
        ],
    );
    let dup_payload = postcard::to_allocvec(&dup_wire).expect("postcard");
    let dup_frame = build_frame(FACT_STORE_MAGIC, STORE_FORMAT_VERSION, 0, 0, &dup_payload);
    assert!(matches!(
        FactStore::from_bytes(&dup_frame),
        Err(QueryError::CodecError(_))
    ));

    // Valid BLAKE3 frame with mixed arity must fail loudly with ArityMismatch.
    let mixed_wire = (
        RevisionId::default(),
        vec![(
            "a",
            vec![vec![Atom::Uint(1)], vec![Atom::Uint(1), Atom::Uint(2)]],
        )],
    );
    let mixed_payload = postcard::to_allocvec(&mixed_wire).expect("postcard");
    let mixed_frame = build_frame(FACT_STORE_MAGIC, STORE_FORMAT_VERSION, 0, 0, &mixed_payload);
    assert!(matches!(
        FactStore::from_bytes(&mixed_frame),
        Err(QueryError::ArityMismatch { .. })
    ));

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn fleet_index_incremental_dedup_prune_and_corruption() {
    let dir = temp_dir("fleet");
    assert!(FleetIndex::open_readonly(&dir).is_err());

    let mut idx = FleetIndex::open(&dir).expect("open fresh");
    assert!(idx.is_empty());

    let s_a = sample_store(1);
    let s_b = sample_store(2);
    let d_a = compute_binary_digest(b"binary-a");
    let d_a_copy = compute_binary_digest(b"binary-a-alias");
    let d_b = compute_binary_digest_with_spec(b"binary-b", [0x11; 32]);
    let d_b_new_spec = compute_binary_digest_with_spec(b"binary-b", [0x22; 32]);
    assert_ne!(d_b, d_b_new_spec);

    let (got, hit) = idx
        .get_or_extract("alpha", d_a, || Ok(s_a.clone()))
        .expect("insert alpha");
    assert!(!hit);
    assert_eq!(got, s_a);

    // Identical FactStore under a traversal-like label deduplicates without escaping `dir`.
    let traversal = "../../etc/shadow";
    let (got2, hit2) = idx
        .get_or_extract(traversal, d_a_copy, || Ok(s_a.clone()))
        .expect("insert alias");
    assert!(!hit2);
    assert_eq!(got2, s_a);

    let _meta_b = idx.put("beta", d_b, &s_b).expect("put beta");
    idx.save().expect("save");
    let digest_before = idx.manifest_digest();

    // Only 2 content-addressed `.gfs` blobs should exist (alpha + alias deduplicated).
    let gfs_count = fs::read_dir(dir.join("stores"))
        .expect("stores dir")
        .count();
    assert_eq!(gfs_count, 2);

    // Reopen read-only and verify FleetQuery matches before and after persistence.
    let ro = FleetIndex::open_readonly(&dir).expect("open ro");
    assert_eq!(ro.manifest_digest(), digest_before);
    assert_eq!(ro.len(), 3);
    let loaded = ro.load_all().expect("load_all");
    let refs_loaded: Vec<(String, &FactStore)> =
        loaded.iter().map(|(l, s)| (l.clone(), s)).collect();
    let orig = vec![
        (traversal.to_string(), &s_a),
        ("alpha".to_string(), &s_a),
        ("beta".to_string(), &s_b),
    ];
    let fq = FleetQuery::new(QueryBudget::default());
    let q = "reach(X, Y) :- edge(X, Y). reach(X, Z) :- edge(X, Y), reach(Y, Z). ?- reach(X, Y).";
    assert_eq!(
        fq.run_query(&orig, q).expect("orig query"),
        fq.run_query(&refs_loaded, q).expect("loaded query")
    );

    // Incremental reuse: unchanged alpha hits cache; spec-changed beta misses and updates.
    let mut rw = FleetIndex::open(&dir).expect("reopen rw");
    let (cached, hit) = rw
        .get_or_extract("alpha", d_a, || {
            panic!("must not re-extract unchanged binary")
        })
        .expect("alpha hit");
    assert!(hit);
    assert_eq!(cached, s_a);

    let s_b2 = sample_store(99);
    let (updated, hit_b) = rw
        .get_or_extract("beta", d_b_new_spec, || Ok(s_b2.clone()))
        .expect("beta miss");
    assert!(!hit_b);
    assert_eq!(updated, s_b2);
    assert!(rw.remove(traversal));
    rw.save().expect("save updated");
    assert_eq!(rw.prune_unreferenced().expect("prune"), 1);

    // Corrupting a `.gfs` blob fails loudly.
    let alpha_digest = rw.entries()["alpha"].fact_digest;
    let alpha_blob = dir.join("stores").join(format!(
        "{}.gfs",
        blake3::Hash::from_bytes(alpha_digest).to_hex()
    ));
    let mut raw = fs::read(&alpha_blob).expect("read blob");
    let last = raw.len() - 1;
    raw[last] ^= 0x80;
    fs::write(&alpha_blob, &raw).expect("write corrupt");
    assert!(matches!(
        rw.get_if_fresh("alpha", d_a),
        Err(QueryError::CodecError(_))
    ));

    // Swapping a `.gfs` blob with a different valid FactStore fails loudly (digest mismatch).
    s_b2.save_to_path(&alpha_blob).expect("swap blob");
    assert!(matches!(
        rw.get_if_fresh("alpha", d_a),
        Err(QueryError::CodecError(_))
    ));

    // Corrupting `manifest.gfi` fails loudly on open.
    fs::write(dir.join("manifest.gfi"), b"corrupt").expect("corrupt manifest");
    assert!(matches!(
        FleetIndex::open(&dir),
        Err(QueryError::CodecError(_))
    ));

    // Mismatched map key vs entry.label fails loudly on encode.
    let mut bad_mf = FleetManifest::default();
    let _prev = bad_mf.entries.insert(
        "key_a".into(),
        FleetEntryMeta {
            label: "key_b".into(),
            binary_digest: [0; 32],
            fact_digest: [0; 32],
            fact_count: 0,
            revision: RevisionId::default(),
        },
    );
    assert!(matches!(bad_mf.to_bytes(), Err(QueryError::CodecError(_))));

    let _rm = fs::remove_dir_all(&dir);
}

fn resolve_sla_dir() -> Option<PathBuf> {
    env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

fn load_x86_64_sla4(sleigh_dir: &Path) -> Arc<CompiledIsa> {
    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa = LanguageRegistry::load_or_refresh_cached(
        sleigh_dir,
        &cache_dir,
        "x86:LE:64:default",
        Some("gcc"),
    )
    .expect("load x86_64 .sla v4");
    if sleigh_dir.join("x86/data/languages/x86-64.sla").is_file() {
        assert_eq!(isa.backend_tag(), gndli_sleigh::sla_v4::SLA_V4_BACKEND_TAG);
    }
    Arc::new(isa)
}

fn has_z3() -> bool {
    match Command::new("z3").arg("-version").output() {
        Ok(out) => out.status.success(),
        Err(_err) => false,
    }
}

fn has_bitwuzla() -> bool {
    match Command::new("bitwuzla").arg("--version").output() {
        Ok(out) => out.status.success(),
        Err(_err) => false,
    }
}

#[test]
fn live_symbex_from_emu_and_snapshot_multi_branch_mem_and_replay() {
    let Some(sleigh_dir) = resolve_sla_dir() else {
        return;
    };
    let isa = load_x86_64_sla4(&sleigh_dir);
    let ram = isa.info().default_space;

    // 0x1000..0x1015: executed concretely before snapshotting.
    // 0x1015: snapshot PC (multi-branch check over [rdi] bytes + concrete stack [rsp-8] == 0x5a).
    // 0x1034: winning `ret` target.
    // 0x1035: `xor eax, eax; ret` failure block.
    let code: Vec<u8> = vec![
        0x48, 0xc7, 0xc7, 0x00, 0x00, 0x02, 0x00, // 0x1000: mov rdi, 0x20000
        0xc7, 0x07, 0x00, 0x00, 0x00, 0x00, // 0x1007: mov dword ptr [rdi], 0
        0xc7, 0x44, 0x24, 0xf8, 0x5a, 0x00, 0x00, 0x00, // 0x100d: mov dword ptr [rsp-8], 0x5a
        0x90, // 0x1015: nop (snapshot PC)
        0x0f, 0xb6, 0x07, // 0x1016: movzx eax, byte ptr [rdi]
        0x3c, 0x47, // 0x1019: cmp al, 0x47 ('G')
        0x75, 0x18, // 0x101b: jne 0x1035
        0x0f, 0xb6, 0x47, 0x01, // 0x101d: movzx eax, byte ptr [rdi+1]
        0x33, 0x44, 0x24, 0xf8, // 0x1021: xor eax, dword ptr [rsp-8]
        0x83, 0xf8, 0x1b, // 0x1025: cmp eax, 0x1b (0x41 ^ 0x5a)
        0x75, 0x0b, // 0x1028: jne 0x1035
        0x8b, 0x47, 0x04, // 0x102a: mov eax, dword ptr [rdi+4]
        0x3d, 0xde, 0xc0, 0x37, 0x13, // 0x102d: cmp eax, 0x1337c0de
        0x75, 0x01, // 0x1032: jne 0x1035
        0xc3, // 0x1034: ret (WIN)
        0x31, 0xc0, // 0x1035: xor eax, eax (FAIL)
        0xc3, // 0x1037: ret
    ];

    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1000), &code, true)
        .expect("write code");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x20000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x70000),
            0x2000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map stack");
    emu.set_reg("RSP", 0x71000).expect("set rsp");
    emu.set_pc(Address::new(ram, 0x1000));

    // Advance concretely to the mid-execution snapshot point 0x1015.
    let _exit = emu.run(3);
    assert_eq!(emu.pc(), Address::new(ram, 0x1015));
    assert_eq!(emu.get_reg("RDI").expect("rdi"), 0x20000);
    let digest_before = emu.state_digest();

    let sym_ranges = vec![SymbolicMemRange::with_label(
        Address::new(ram, 0x20000),
        8,
        "inp",
    )];
    let win_addr = Address::new(ram, 0x1034);
    let cfg = LiveSymbexConfig::default();

    let mut solvers: Vec<(&str, Box<dyn SymSolver>)> =
        vec![("pure", Box::new(PureRustBvSolver::default()))];
    if has_z3() {
        solvers.push(("z3", Box::new(Z3CliSolver::from_path())));
    }
    if has_bitwuzla() {
        solvers.push(("bitwuzla", Box::new(BitwuzlaCliSolver::from_path())));
    }

    for (name, solver) in &solvers {
        let rep = concolic_from_emu(
            &emu,
            &isa,
            &[],
            &sym_ranges,
            SymTarget::Site(win_addr),
            solver.as_ref(),
            &cfg,
        )
        .expect("concolic_from_emu");
        assert_eq!(
            emu.state_digest(),
            digest_before,
            "{name}: emulator mutated"
        );
        assert!(
            !rep.witnesses.is_empty(),
            "{name}: expected at least one witness reaching {win_addr} (report={:?})",
            rep.report
        );
        let lw = rep
            .verified_witnesses()
            .next()
            .unwrap_or_else(|| panic!("{name}: no replay-verified witness: {:?}", rep.witnesses));
        assert_eq!(
            lw.replay.as_ref().expect("replay").reached_addr,
            Some(win_addr)
        );
        let bytes = &lw.mem_writes[0].bytes;
        assert_eq!(bytes[0], 0x47, "{name}: byte 0");
        assert_eq!(bytes[1], 0x41, "{name}: byte 1");
        assert_eq!(
            &bytes[4..8],
            &0x1337_c0de_u32.to_le_bytes(),
            "{name}: dword [4..8]"
        );
    }

    // Snapshot round-trip via JSON + `concolic_from_snapshot`.
    let seed = LiveSeedState::from_emu(
        &emu,
        &[
            (Address::new(ram, 0x1000), code.len() as u64),
            (Address::new(ram, 0x20000), 16),
            (Address::new(ram, 0x70ff0), 32),
        ],
        Vec::<String>::new(),
        sym_ranges,
    )
    .expect("from_emu");
    let seed_json = serde_json::to_string(&seed).expect("serialize seed");
    let seed_back: LiveSeedState = serde_json::from_str(&seed_json).expect("deserialize seed");
    let snap_rep = concolic_from_snapshot(
        &seed_back,
        &isa,
        SymTarget::Site(win_addr),
        &PureRustBvSolver::default(),
        &cfg,
    )
    .expect("concolic_from_snapshot");
    assert!(snap_rep.verified_witnesses().next().is_some());

    // Error paths: unknown register, arch mismatch, oversized symbolic memory, u64 overflow.
    assert!(matches!(
        concolic_from_emu(
            &emu,
            &isa,
            &["NO_SUCH_REG"],
            &[],
            SymTarget::Return,
            &PureRustBvSolver::default(),
            &cfg,
        ),
        Err(QueryError::SolverError(_))
    ));
    let mut bad_arch = seed_back.clone();
    bad_arch.arch = ArchId::Aarch64;
    assert!(matches!(
        concolic_from_snapshot(
            &bad_arch,
            &isa,
            SymTarget::Return,
            &PureRustBvSolver::default(),
            &cfg
        ),
        Err(QueryError::SolverError(_))
    ));
    assert!(matches!(
        concolic_from_emu(
            &emu,
            &isa,
            &[],
            &[SymbolicMemRange::new(
                Address::new(ram, 0x20000),
                (MAX_SYMBOLIC_MEM_BYTES + 1) as u32
            )],
            SymTarget::Return,
            &PureRustBvSolver::default(),
            &cfg,
        ),
        Err(QueryError::BudgetExhausted { .. })
    ));
    assert!(matches!(
        concolic_from_emu(
            &emu,
            &isa,
            &[],
            &[SymbolicMemRange::new(Address::new(ram, u64::MAX - 2), 8)],
            SymTarget::Return,
            &PureRustBvSolver::default(),
            &cfg,
        ),
        Err(QueryError::SolverError(_))
    ));

    // Real-ISA `gndli_ir::fmt` smoke test under `.sla` v4.
    let mut db = gndli_core::ProgramDb::new(ArchId::X86_64, gndli_core::Endianness::Little);
    let mut tx = db.begin();
    let range = gndli_core::AddrRange::from_len(ram, 0x1000, code.len() as u64).unwrap();
    let seg = gndli_core::Segment::new(
        range,
        gndli_core::Perms::RX,
        ".text",
        None,
        false,
        code.clone(),
        gndli_core::Provenance::certain(gndli_core::ProvenanceKind::Loader, "test"),
    )
    .unwrap();
    tx.add_segment(seg).unwrap();
    let _rev = tx.commit().unwrap();
    let view = db.view();
    let lifter = Lifter::from_compiled_isa(Arc::clone(&isa), LruLiftCache::new(1024));
    let lifted = lift_function(&lifter, &view, Address::new(ram, 0x1015), None).expect("lift");
    let mid = build_mid_func(&lifted, &isa, &view, &OptConfig::default()).expect("mid");
    let opts = IrFormatOptions::default();
    let printed = format_mid_func(&mid, Some(isa.info()), Some(&view), &opts);
    assert_eq!(
        printed,
        format_mid_func(&mid, Some(isa.info()), Some(&view), &opts)
    );
    assert!(printed.contains("fn sub_1015("));
    assert!(printed.contains("0x1015"));
    let structured = format_mid_func_view(&mid, Some(isa.info()), Some(&view), &opts);
    assert!(!structured.blocks.is_empty());
    let decoded = isa
        .decode(
            Address::new(ram, 0x1016),
            &code[0x16..],
            isa.default_context(),
        )
        .expect("decode");
    let pcode_txt = format_decoded_inst(&decoded, Some(isa.info()), &opts);
    assert!(pcode_txt.contains("0x1016:") && pcode_txt.contains("LOAD"));

    // Symbolic register test + unreachable target test.
    let mut reg_seed = LiveSeedState::new(ArchId::X86_64, Address::new(ram, 0x1000));
    let reg_code: Vec<u8> = vec![
        0x48, 0x81, 0xfe, 0x78, 0x56, 0x34, 0x12, // cmp rsi, 0x12345678
        0x75, 0x01, // jne 0x100a
        0xc3, // ret (WIN at 0x1009)
        0xc3, // ret (FAIL at 0x100a)
    ];
    reg_seed.mem_slices.push(gndli_query::LiveMemSlice::new(
        Address::new(ram, 0x1000),
        reg_code,
    ));
    reg_seed.regs = BTreeMap::from([("RSP".into(), 0x71000u128)]);
    reg_seed.symbolic_regs.insert("RSI".into());
    let rrep = concolic_from_snapshot(
        &reg_seed,
        &isa,
        SymTarget::Site(Address::new(ram, 0x1009)),
        &PureRustBvSolver::default(),
        &cfg,
    )
    .expect("reg symbex");
    let rw = rrep
        .verified_witnesses()
        .next()
        .expect("verified reg witness");
    assert_eq!(rw.reg_assignments.get("RSI").copied(), Some(0x1234_5678));

    // `SymTarget::Return` reaches one of the `ret` instructions and replays cleanly.
    let ret_rep = concolic_from_snapshot(
        &reg_seed,
        &isa,
        SymTarget::Return,
        &PureRustBvSolver::default(),
        &cfg,
    )
    .expect("return symbex");
    assert!(ret_rep.verified_witnesses().next().is_some());

    // Unreachable target (`rsi == 1 && rsi == 2`) yields zero witnesses.
    let mut unsat_seed = LiveSeedState::new(ArchId::X86_64, Address::new(ram, 0x1000));
    let unsat_code: Vec<u8> = vec![
        0x48, 0x83, 0xfe, 0x01, // 0x1000: cmp rsi, 1
        0x75, 0x07, // 0x1004: jne 0x100d
        0x48, 0x83, 0xfe, 0x02, // 0x1006: cmp rsi, 2
        0x75, 0x01, // 0x100a: jne 0x100d
        0xc3, // 0x100c: ret (UNREACHABLE)
        0xc3, // 0x100d: ret (FAIL)
    ];
    unsat_seed.mem_slices.push(gndli_query::LiveMemSlice::new(
        Address::new(ram, 0x1000),
        unsat_code,
    ));
    unsat_seed.symbolic_regs.insert("RSI".into());
    let urep = concolic_from_snapshot(
        &unsat_seed,
        &isa,
        SymTarget::Site(Address::new(ram, 0x100c)),
        &PureRustBvSolver::default(),
        &cfg,
    )
    .expect("unsat symbex");
    assert!(urep.witnesses.is_empty());
}

#[test]
fn fleet_index_corpus_all19_and_varied_determinism() {
    let Some(sleigh_dir) = resolve_sla_dir() else {
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repo root")
        .to_path_buf();
    let isa = load_x86_64_sla4(&sleigh_dir);
    let mut bins: Vec<(String, PathBuf)> = Vec::new();
    for (prefix, sub) in [
        ("all19/O0", "eval/corpus_out/gcc/O0"),
        ("all19/O2", "eval/corpus_out/gcc/O2"),
        ("varied/O2", "eval/corpus_varied_out/gcc/O2"),
    ] {
        let dir = repo_root.join(sub);
        if !dir.is_dir() {
            continue;
        }
        let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
            .expect("read corpus dir")
            .filter_map(|e| {
                // HYGIENE: skip unreadable directory entries in corpus scan helper
                e.ok().map(|de| de.path())
            })
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|s| s.to_str()) == Some("elf")
                    && !p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.ends_with(".stripped.elf"))
            })
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("bin");
            bins.push((format!("{prefix}/{name}"), p));
        }
    }
    if bins.is_empty() {
        return;
    }

    let idx_dir = temp_dir("fleet_corpus");
    let mut idx = FleetIndex::open(&idx_dir).expect("open");
    let spec_digest = isa.spec_digest();
    let opt_cfg = OptConfig {
        verify_after_build: false,
        enable_egraph: false,
        ..OptConfig::default()
    };

    let t_cold = Instant::now();
    let mut cold_stores: Vec<(String, FactStore)> = Vec::with_capacity(bins.len());
    let mut digests: Vec<(String, [u8; 32])> = Vec::with_capacity(bins.len());
    for (label, path) in &bins {
        let raw = fs::read(path).expect("read elf");
        let bd = compute_binary_digest_with_spec(&raw, spec_digest);
        digests.push((label.clone(), bd));
        let (store, hit) = idx
            .get_or_extract(label, bd, || {
                let (db, _) = load_file(path, &LoadOptions::default())
                    .map_err(|err| QueryError::CodecError(err.to_string()))?;
                let view = db.view();
                let lifter = Lifter::from_compiled_isa(Arc::clone(&isa), LruLiftCache::new(16_384));
                let mut mids: Vec<MidFunc> = Vec::new();
                for f in view.functions() {
                    if classify_exemption(f, &view).is_none()
                        && view
                            .segment_at(f.entry)
                            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                        && let Ok(lf) = lift_function(&lifter, &view, f.entry, None)
                        && !lf.blocks.is_empty()
                        && let Ok(mf) = build_mid_func(&lf, &isa, &view, &opt_cfg)
                    {
                        mids.push(mf);
                    }
                }
                let pairs: Vec<(&MidFunc, Option<&gndli_decomp::DecompileOutput>)> =
                    mids.iter().map(|m| (m, None)).collect();
                Ok(extract_facts_with_isa(&view, Some(&isa), &pairs))
            })
            .expect("extract");
        assert!(!hit, "cold run must miss for {label}");
        cold_stores.push((label.clone(), store));
    }
    idx.save().expect("save");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let t_warm = Instant::now();
    let mut warm_idx = FleetIndex::open(&idx_dir).expect("reopen");
    let mut warm_stores: Vec<(String, FactStore)> = Vec::with_capacity(bins.len());
    for (label, bd) in &digests {
        let (store, hit) = warm_idx
            .get_or_extract(label, *bd, || panic!("warm run must hit for {label}"))
            .expect("warm load");
        assert!(hit);
        warm_stores.push((label.clone(), store));
    }
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold_stores, warm_stores);

    let fq = FleetQuery::new(QueryBudget::default());
    let cold_refs: Vec<(String, &FactStore)> =
        cold_stores.iter().map(|(l, s)| (l.clone(), s)).collect();
    let warm_refs: Vec<(String, &FactStore)> =
        warm_stores.iter().map(|(l, s)| (l.clone(), s)).collect();
    let t_q = Instant::now();
    let cold_findings = fq.run_cwe_suite(&cold_refs).expect("cold cwe");
    let warm_findings = fq.run_cwe_suite(&warm_refs).expect("warm cwe");
    let q_ms = t_q.elapsed().as_secs_f64() * 1000.0 / 2.0;
    assert_eq!(cold_findings, warm_findings);
    let _total_facts: usize = cold_stores.iter().map(|(_, s)| s.len()).sum();
    let _total_findings: usize = cold_findings.values().map(Vec::len).sum();
    let _fleet_timing_ok =
        FleetQuery::is_parallel_enabled() || (cold_ms >= 0.0 && warm_ms >= 0.0 && q_ms >= 0.0);

    let _rm = fs::remove_dir_all(&idx_dir);
}

#[test]
fn sla_v4_riscv64_addiw_unique_subslice_and_cwe190() {
    let Some(sleigh_dir) = resolve_sla_dir() else {
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repo root")
        .to_path_buf();
    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sleigh_dir,
            &cache_dir,
            "RISCV:LE:64:default",
            Some("gcc"),
        )
        .expect("load riscv64"),
    );
    if sleigh_dir
        .join("RISCV/data/languages/riscv64.sla")
        .is_file()
    {
        assert_eq!(isa.backend_tag(), gndli_sleigh::sla_v4::SLA_V4_BACKEND_TAG);
    }
    let opt_cfg = OptConfig {
        verify_after_build: false,
        enable_egraph: false,
        ..OptConfig::default()
    };
    for opt in ["O0", "O2"] {
        let bin = repo_root
            .join("eval/corpus_out/riscv64-linux-gnu-gcc")
            .join(opt)
            .join("16_cwe190_int_overflow.elf");
        if !bin.is_file() {
            continue;
        }
        let (db, _) = load_file(&bin, &LoadOptions::default()).expect("load riscv64 elf");
        let view = db.view();
        let lifter = Lifter::from_compiled_isa(Arc::clone(&isa), LruLiftCache::new(16_384));
        let mut mids: Vec<MidFunc> = Vec::new();
        for f in view.functions() {
            if classify_exemption(f, &view).is_none()
                && view
                    .segment_at(f.entry)
                    .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                && let Ok(lf) = lift_function(&lifter, &view, f.entry, None)
                && !lf.blocks.is_empty()
                && let Ok(mf) = build_mid_func(&lf, &isa, &view, &opt_cfg)
            {
                mids.push(mf);
            }
        }
        let pairs: Vec<(&MidFunc, Option<&gndli_decomp::DecompileOutput>)> =
            mids.iter().map(|m| (m, None)).collect();
        let store = extract_facts_with_isa(&view, Some(&isa), &pairs);
        let findings = gndli_query::run_cwe_suite(&store, &QueryBudget::default()).expect("cwe");
        assert!(
            findings.iter().any(|f| f.rule_id == "CWE-190"),
            "riscv64 {opt} 16_cwe190 must report CWE-190 under .sla v4"
        );
    }
}

#[test]
fn bitwuzla_cli_solver_bv_abv_unsat_and_missing_binary() {
    let mut arena = SymArena::default();
    let x = arena.var("x", 8).unwrap();
    let c1 = arena.bv_const(8, 0x5a).unwrap();
    let c2 = arena.bv_const(8, 0x1b).unwrap();
    let xor = arena.binary(SymBinaryOp::BitXor, x, c1).unwrap();
    let eq = arena.binary(SymBinaryOp::Eq, xor, c2).unwrap();

    // Missing executable fails closed with `Unknown`.
    let missing = BitwuzlaCliSolver::new("/nonexistent/bitwuzla-binary");
    assert!(matches!(
        missing.check_sat(&arena, &[eq], 500),
        SolverResult::Unknown(_)
    ));

    // SMT-LIB2 identifier injection is rejected before spawning.
    let bad_var = arena.var("x|) (exit) (|", 8).unwrap();
    let bad_eq = arena.binary(SymBinaryOp::Eq, bad_var, c1).unwrap();
    let solver = BitwuzlaCliSolver::from_path();
    assert!(matches!(
        solver.check_sat(&arena, &[bad_eq], 500),
        SolverResult::Unknown(_)
    ));

    if !has_bitwuzla() {
        return;
    }

    // QF_BV sat
    match solver.check_sat(&arena, &[eq], 2_000) {
        SolverResult::Sat(model) => assert_eq!(model.get("x").copied(), Some(0x41)),
        other => panic!("expected sat from bitwuzla, got {other:?}"),
    }

    // QF_BV unsat
    let ne = arena.binary(SymBinaryOp::Ne, xor, c2).unwrap();
    assert_eq!(
        solver.check_sat(&arena, &[eq, ne], 2_000),
        SolverResult::Unsat
    );

    // QF_ABV sat (array select)
    let arr = arena.array_var("mem").unwrap();
    let idx = arena.bv_const(64, 0x10).unwrap();
    let sel = arena.select(arr, idx).unwrap();
    let target = arena.bv_const(8, 0x42).unwrap();
    let aeq = arena.binary(SymBinaryOp::Eq, sel, target).unwrap();
    match solver.check_sat(&arena, &[aeq], 2_000) {
        SolverResult::Sat(model) => {
            let val = model
                .get("mem[0x10]")
                .or_else(|| model.get("mem[default]"))
                .copied();
            assert_eq!(val, Some(0x42));
        }
        other => panic!("expected QF_ABV sat from bitwuzla, got {other:?}"),
    }
}
