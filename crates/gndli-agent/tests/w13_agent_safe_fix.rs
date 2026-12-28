// SPDX-License-Identifier: MIT OR Apache-2.0
//! Targeted Wave-13 Layer-5 regression tests for `gndli-agent` security (`--secure` /
//! `--no-decompile`), spec fixups, deobfuscation, `jj` VCS, wavefront preservation, sanitizers,
//! full-system boot, `G19` attack engines, and `cit-lua` bridge fixes.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{
    AnalysisPolicy, DecompilePolicy, EmuRunRequest, MutationOp, ProjectSession, ReixFuncInput,
    ReixReader, ReixWriter, SandboxMode, SessionRegistry, SysBootRequest, WavefrontConfig,
    WorldIsaCache, load_world_from_spec_with_cache, write_world_file_atomic,
};
use gndli_core::{
    AddrRange, Address, ArchId, Confidence, DEFAULT_RAM_SPACE, DecodeProblemKind,
    DecodeProblemReport, Endianness, FixupId, FixupStatus, LoaderFixupKind, LoaderFixupRequest,
    SpecFixupKind, SpecFixupRequest,
};
use gndli_loader::{LoadOptions, MIGRATION_STATUS_KEY, MigrationStatus, PatchMode};
use gndli_sleigh::CompileConfig;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w13_agent_{tag}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Minimal self-contained synthetic little-endian ISA for offline deterministic tests.
///
/// Opcodes:
/// - `0x01`: `nop` (1B)
/// - `0x02`: `ret` (1B)
/// - `0x03`: `add_r0` (`r0 = r0 + 1`, 1B)
/// - `0x04`: `ld_stack` (`r1 = *[ram]:8 (sp - 8)`, 1B) — uninitialized stack read under MSan
/// - `0x05`: `st_r2` (`*[ram]:8 r2 = r0`, 1B)
/// - `0x06`: `ld_r2` (`r1 = *[ram]:8 r2`, 1B)
/// - `0x07`: `cbranch_r0` (if `r0 != 0` jump `inst_next + 1`, 1B)
/// - `0x08`: `lfence` (barrier, 1B)
/// - `0x09`: `tlbi` (TLB invalidate, 1B)
/// - `0x0a`: `halt` (`goto inst_start`, 1B)
const MINI_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x00 size=8 [ r0 r1 r2 r3 sp pc ];
define token op8 (8) op = (0,7);
:nop        is op=0x01 { r0 = r0; }
:ret        is op=0x02 { return [pc]; }
:add_r0     is op=0x03 { r0 = r0 + 1; }
:ld_stack   is op=0x04 { local p:8 = sp - 8; r1 = *[ram]:8 p; }
:st_r2      is op=0x05 { *[ram]:8 r2 = r0; }
:ld_r2      is op=0x06 { r1 = *[ram]:8 r2; }
:cbranch_r0 is op=0x07 { if (r0 != 0) goto inst_next; }
:lfence     is op=0x08 { r0 = r0; }
:tlbi       is op=0x09 { r0 = r0; }
:api_const  is op=0x0b { *[ram]:8 r2 = 0xec0e4e8e:8; }
"#;

fn mini_isa_config() -> CompileConfig {
    CompileConfig {
        language_id: "MINI:LE:64:default".to_string(),
        arch: Some(ArchId::X86_64),
        endian_override: Some(Endianness::Little),
        ..CompileConfig::default()
    }
}

fn new_mini_session(code: &[u8], base: u64) -> ProjectSession {
    let sess = ProjectSession::new();
    let opts = LoadOptions {
        arch: Some(ArchId::X86_64),
        endian: Some(Endianness::Little),
        base_addr: Some(base),
        entry_points: vec![base],
        ..LoadOptions::default()
    };
    let (_rep, _isa_ok, _note) = sess.load_binary_bytes(code, &opts, false).expect("load");
    let _isa = sess
        .load_isa_slaspec_str("mini.slaspec", MINI_SLASPEC, mini_isa_config())
        .expect("load mini slaspec");
    sess
}

#[test]
fn task1_world_spec_jit_bypass_rejected_in_secure_mode() {
    let spec_json = r#"{
        "machines": [{
            "name": "m0",
            "chips": [{
                "id": 0,
                "name": "cpu0",
                "isa": "x86:LE:64:default",
                "use_jit": true
            }]
        }]
    }"#;

    let mut secure_cache = WorldIsaCache::with_sandbox(None, None, SandboxMode::Secure);
    let err = load_world_from_spec_with_cache(spec_json, &mut secure_cache)
        .expect_err("WorldSpec with use_jit=true must be rejected in Secure mode");
    let msg = err.to_string();
    assert!(
        msg.contains("JIT") || msg.contains("sandbox violation"),
        "unexpected error: {msg}"
    );

    let sess = ProjectSession::new();
    sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
    let err2 = sess
        .world_load_spec(spec_json, None, None)
        .expect_err("session.world_load_spec must reject use_jit=true in Secure mode");
    assert!(
        err2.to_string().contains("JIT") || err2.to_string().contains("sandbox violation"),
        "unexpected error: {err2}"
    );
}

#[cfg(unix)]
#[test]
fn task1_input_symlink_ancestors_and_output_dirs_rejected() {
    let root = unique_temp_dir("sym_anc");
    let real_dir = root.join("real");
    let link_dir = root.join("link_dir");
    fs::create_dir_all(&real_dir).expect("mkdir");
    let target_file = real_dir.join("prog.bin");
    fs::write(&target_file, b"\x90\xc3").expect("write");
    std::os::unix::fs::symlink(&real_dir, &link_dir).expect("symlink");

    let via_link = link_dir.join("prog.bin");
    assert!(SandboxMode::Secure.check_regular_input(&via_link).is_err());
    assert!(SandboxMode::Secure.check_regular_dir(&link_dir).is_err());

    let sess = ProjectSession::new();
    sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
    let opts = LoadOptions {
        arch: Some(ArchId::X86_64),
        endian: Some(Endianness::Little),
        base_addr: Some(0x1000),
        ..LoadOptions::default()
    };
    assert!(
        sess.load_binary_file(&via_link, &opts, false).is_err(),
        "load_binary_file must reject symlink ancestor in Secure mode"
    );

    // Output helpers (`write_world_file_atomic`, `SessionRegistry`) reject symlink ancestors too.
    assert!(
        write_world_file_atomic(&link_dir.join("snap.bin"), b"snap", SandboxMode::Standard)
            .is_err()
    );
    let reg = SessionRegistry::new(link_dir.join("sub/sessions.json"));
    assert!(reg.register_auto_port("t1", 1, None, 1).is_err());

    #[cfg(feature = "lua")]
    {
        let lua_file = real_dir.join("hook.lua");
        fs::write(&lua_file, "print('hi')").expect("write lua");
        assert!(
            gndli_agent::read_lua_script_file(
                &link_dir.join("hook.lua"),
                SandboxMode::Standard,
                false,
            )
            .is_err(),
            "read_lua_script_file must reject symlink ancestors"
        );
    }

    fs::remove_dir_all(&root).expect("cleanup");
}

#[test]
fn task1_gdb_serve_rejected_in_secure_mode() {
    let sess = new_mini_session(&[0x01, 0x02], 0x1000);
    sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");

    let emu_err = sess
        .emu_serve_gdb(&EmuRunRequest::default(), "127.0.0.1:0", false, |_, _| {
            Ok(())
        })
        .expect_err("emu_serve_gdb must reject Secure mode");
    assert!(
        emu_err.to_string().contains("sandbox violation"),
        "unexpected error: {emu_err}"
    );

    let sys_req = SysBootRequest {
        board: "aarch64_virt".to_string(),
        quanta: 1,
        ..SysBootRequest::default()
    };
    let sys_err = sess
        .sys_serve_gdb(&sys_req, "127.0.0.1:0", |_, _| Ok(()))
        .expect_err("sys_serve_gdb must reject Secure mode");
    assert!(
        sys_err.to_string().contains("sandbox violation"),
        "unexpected error: {sys_err}"
    );
}

#[test]
fn task1_no_decompile_clears_cache_and_reix_policy_strips_c() {
    let sess = new_mini_session(&[0x01, 0x02], 0x1000);
    let fid = sess.resolve_function("0x1000").expect("func").id;
    let _out = sess.decompile_function(fid).expect("decompile");
    assert!(sess.is_decompile_cached(fid).expect("cached"));

    sess.set_decompile_policy(DecompilePolicy::Forbidden)
        .expect("forbid");
    assert!(
        !sess.is_decompile_cached(fid).expect("cleared"),
        "decomp_cache must be cleared on transition to Forbidden"
    );
    assert!(sess.decompile_function(fid).is_err());

    let root = unique_temp_dir("reix_pol");
    let reix_path = root.join("idx.reix");
    let mut writer =
        ReixWriter::create(&reix_path, AnalysisPolicy::default()).expect("create reix");
    writer
        .write_function(ReixFuncInput {
            target_id: "t0".to_string(),
            func_id: 1,
            entry: 0x1000,
            size: 2,
            name: "foo".to_string(),
            stack_locals: Vec::new(),
            source_c_path: None,
            callees: Vec::new(),
            decompiled_c: Some("int foo(void) { return 0; }".to_string()),
        })
        .expect("add");
    let _rep = writer.finish().expect("finish");

    let mut reader = ReixReader::open(&reix_path).expect("open");
    let allowed = reader
        .query_code_by_addr_with_policy(0x1000, AnalysisPolicy::default())
        .expect("allowed");
    assert_eq!(allowed.len(), 1);
    assert!(!allowed[0].decompiled_c_zlib.is_empty());

    let forbidden_pol = AnalysisPolicy {
        decompile: DecompilePolicy::Forbidden,
        ..AnalysisPolicy::default()
    };
    let stripped_addr = reader
        .query_code_by_addr_with_policy(0x1000, forbidden_pol)
        .expect("stripped addr");
    assert!(stripped_addr[0].decompiled_c_zlib.is_empty());
    let stripped_name = reader
        .query_code_by_name_with_policy("foo", forbidden_pol)
        .expect("stripped name");
    assert!(stripped_name[0].decompiled_c_zlib.is_empty());

    fs::remove_dir_all(&root).expect("cleanup");
}

#[cfg(feature = "vcs-jj")]
#[test]
fn task2_vcs_preserves_patch_bytes_and_diffs_without_blobs_and_handles_conflicted_main() {
    use gndli_agent::{JjProjectRepo, RevisionDiffOptions, VcsIdentity};
    use gndli_core::{Perms, ProgramDb, Provenance, ProvenanceKind, Segment, TargetId};

    let root = unique_temp_dir("vcs_p0");
    let raw_blob = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
    let tid = TargetId::new("ap").expect("tid");

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::new(ProvenanceKind::Loader, Confidence::MAX, 1, "test").expect("p");
    {
        let mut tx = db.begin();
        let seg = Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, raw_blob.len() as u64).expect("r"),
            Perms::RWX,
            ".text",
            Some(0),
            false,
            raw_blob.clone(),
            prov.clone(),
        )
        .expect("seg");
        tx.add_segment(seg).expect("add seg");
        let _fid = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x1000),
                "sub_1000",
                Some(8),
                None,
                prov.clone(),
            )
            .expect("fn");
        let _rev = tx.commit().expect("commit");
    }

    let mut repo = JjProjectRepo::init(&root, "w13_proj", VcsIdentity::default()).expect("init");
    let c1 = repo
        .commit_target(&tid, &db, Some(&raw_blob), "initial")
        .expect("c1");

    // Patch bytes in place AND add an inline segment with `zero_fill = true` + non-empty bytes.
    {
        let mut tx = db.begin();
        tx.patch_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1002), &[0xaa, 0xbb])
            .expect("patch");
        let inline_seg = Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 16).expect("r2"),
            Perms::RW,
            ".inline_zf",
            None,
            true,
            vec![0xde, 0xad, 0xbe, 0xef],
            prov.clone(),
        )
        .expect("seg2");
        tx.add_segment(inline_seg).expect("add inline");
        let mut f = tx.snapshot().functions.values().next().expect("fn").clone();
        f.name = "renamed_fn".to_string();
        tx.put_function(f).expect("rename");
        let _rev = tx.commit().expect("commit2");
    }
    let c2 = repo
        .commit_target(&tid, &db, None, "patched and renamed")
        .expect("c2");

    // Reload from disk and verify patched bytes and inline zero_fill bytes survived!
    let (reloaded, _man) = repo.load_target_db(&tid).expect("reload");
    let v = reloaded.view();
    assert_eq!(
        v.read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1000), 8)
            .expect("read patched"),
        vec![0x01, 0x02, 0xaa, 0xbb, 0x05, 0x06, 0x07, 0x08],
        "patch_bytes must not be dropped on jj commit"
    );
    assert_eq!(
        v.read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x2000), 4)
            .expect("read inline"),
        vec![0xde, 0xad, 0xbe, 0xef],
        "inline AddSegment payload with zero_fill=true must survive jj commit"
    );

    // Delete `blobs/` and verify Layer 1/2 `diff_revs_with_sandbox` still succeeds cleanly!
    fs::remove_dir_all(root.join("blobs")).expect("rm blobs");
    let diff = repo
        .diff_revs_with_sandbox(
            &c1.commit_id,
            &c2.commit_id,
            AnalysisPolicy::default(),
            RevisionDiffOptions::default(),
            None,
            SandboxMode::Secure,
        )
        .expect("metadata diff without blobs/ must succeed");
    assert_eq!(diff.layer2.len(), 1);
    assert_eq!(diff.layer2[0].renamed_functions.len(), 1);
    assert_eq!(diff.layer2[0].renamed_functions[0].2, "renamed_fn");

    // Verify conflicted `main` bookmark reports structured conflict sides cleanly instead of
    // misleading "revision `main` not found".
    let bare_remote = root.join("origin.git");
    fs::create_dir_all(bare_remote.join("objects/info")).expect("git obj");
    fs::create_dir_all(bare_remote.join("objects/pack")).expect("git pack");
    fs::create_dir_all(bare_remote.join("refs/heads")).expect("git heads");
    fs::create_dir_all(bare_remote.join("refs/tags")).expect("git tags");
    fs::write(bare_remote.join("HEAD"), "ref: refs/heads/main\n").expect("HEAD");
    fs::write(
        bare_remote.join("config"),
        "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = true\n",
    )
    .expect("config");

    let peer_dir = root.join("peer");
    let mut peer =
        JjProjectRepo::init(&peer_dir, "w13_proj", VcsIdentity::default()).expect("peer init");
    let _pc1 = peer
        .commit_target(&tid, &db, Some(&raw_blob), "peer initial")
        .expect("pc1");
    peer.add_remote("origin", &bare_remote.display().to_string())
        .expect("peer add remote");
    peer.push("origin", "main").expect("peer push");

    repo.add_remote("origin", &bare_remote.display().to_string())
        .expect("repo add remote");
    let _fetched = repo.fetch("origin").expect("repo fetch");
    let bookmarks = repo.list_bookmarks();
    let main_bm = bookmarks
        .iter()
        .find(|b| b.name == "main" && b.remote.is_none())
        .expect("local main bookmark");
    assert!(main_bm.conflicted, "local main should be conflicted");
    assert!(
        main_bm.conflict_sides.len() >= 2,
        "expected >= 2 conflict sides, got {:?}",
        main_bm.conflict_sides
    );
    let resolve_err = repo
        .resolve_rev("main")
        .expect_err("conflicted main must fail with structured conflict message");
    let resolve_msg = resolve_err.to_string();
    assert!(
        resolve_msg.contains("conflicted") && resolve_msg.contains("sides:"),
        "expected structured conflict error, got: {resolve_msg}"
    );

    fs::remove_dir_all(&root).expect("cleanup");
}

#[test]
fn task2_wavefront_skips_identical_closed_and_preserves_completed_on_rename_comment() {
    // Two functions: 0x1000 (3B) and 0x1010 (3B).
    let mut code = vec![0x01u8; 0x20];
    code[0x00] = 0x03;
    code[0x01] = 0x03;
    code[0x02] = 0x02;
    code[0x10] = 0x03;
    code[0x11] = 0x03;
    code[0x12] = 0x02;
    let sess = new_mini_session(&code, 0x1000);
    let _add = sess
        .apply_mutation(&MutationOp::AddFunction {
            addr: "0x1010".to_string(),
            name: Some("closed_fn".to_string()),
            size: Some(3),
        })
        .expect("add fn");
    let _mark_closed = sess
        .apply_mutation(&MutationOp::SetComment {
            addr: "0x1010".to_string(),
            text: MigrationStatus::IdenticalClosed.as_str().to_string(),
            key: Some(MIGRATION_STATUS_KEY.to_string()),
        })
        .expect("mark closed");

    // Wavefront should only schedule 0x1000 (skipping IdenticalClosed 0x1010).
    let batch = sess
        .wavefront_next(WavefrontConfig::default(), false)
        .expect("wf1")
        .expect("batch1");
    assert_eq!(batch.items.len(), 1);
    assert_eq!(batch.items[0].entry.offset, 0x1000);
    let _done = sess
        .wavefront_complete(&batch.token, false)
        .expect("complete");

    // Pure comment and pure symbol rename must NOT wipe completed wavefront entries!
    let _c = sess
        .apply_mutation(&MutationOp::SetComment {
            addr: "0x1000".to_string(),
            text: "analyst note".to_string(),
            key: None,
        })
        .expect("comment");
    let _r = sess
        .apply_mutation(&MutationOp::SetSymbol {
            addr: "0x1000".to_string(),
            name: "main_renamed".to_string(),
            kind: Some("function".to_string()),
            size: None,
        })
        .expect("rename");
    let next = sess
        .wavefront_next(WavefrontConfig::default(), false)
        .expect("wf2");
    assert!(
        next.is_none(),
        "completed wavefront entries must be preserved across pure comment/rename bumps"
    );
}

#[test]
fn task3_spec_fixups_no_fake_applied_and_unpack_key_and_rebase_preserve_anchors() {
    let sess = new_mini_session(&[0x01, 0x02, 0xaa ^ 0x55, 0xbb ^ 0x55], 0x1000);
    let _prob = sess
        .report_decode_problem(DecodeProblemReport {
            id: FixupId(0),
            target_id: None,
            addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
            func_id: None,
            raw_bytes: vec![0xff],
            kind: DecodeProblemKind::UnknownOpcode,
            detail: "unknown op".to_string(),
            suggested_loader_fixup: None,
            suggested_spec_fixup: None,
            reported_by: "test".to_string(),
        })
        .expect("report");

    // 1. AddInstruction without SpecModel -> Pending (unsupported), NOT Applied, NOT unblocked!
    let rec_add = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::AddInstruction {
                mnemonic: "custom_op".to_string(),
                encoding_hex: "ff".to_string(),
                semantics: "r0 = 0;".to_string(),
            },
            reason: "missing op".to_string(),
            sample_addr: Some(Address::new(DEFAULT_RAM_SPACE, 0x1000)),
            sample_bytes: vec![0xff],
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(8_000),
        })
        .expect("submit add");
    let res_add = sess
        .apply_fixup_and_reload(rec_add.id, None, None)
        .expect("apply add");
    assert_eq!(res_add.status, FixupStatus::Pending);
    assert!(res_add.summary.contains("unsupported"));
    assert!(res_add.unblocked_funcs.is_empty());

    // 2. RegisterAlias without SpecModel -> Pending (unsupported).
    let rec_alias = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::RegisterAlias {
                alias: "my_csr".to_string(),
                canonical: "r0".to_string(),
                size_bytes: 8,
            },
            reason: "alias".to_string(),
            sample_addr: None,
            sample_bytes: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(8_000),
        })
        .expect("submit alias");
    let res_alias = sess
        .apply_fixup_and_reload(rec_alias.id, None, None)
        .expect("apply alias");
    assert_eq!(res_alias.status, FixupStatus::Pending);

    // 3. Partial PatchSleighOverlay -> Pending; comment-prefixed full PatchSleighOverlay -> Applied!
    let rec_partial = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::PatchSleighOverlay {
                language_id: "MINI:LE:64:default".to_string(),
                slaspec_snippet: ":foo is op=0xfe { r0 = 1; }".to_string(),
            },
            reason: "partial".to_string(),
            sample_addr: None,
            sample_bytes: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(8_000),
        })
        .expect("submit partial");
    let res_partial = sess
        .apply_fixup_and_reload(rec_partial.id, None, None)
        .expect("apply partial");
    assert_eq!(res_partial.status, FixupStatus::Pending);

    let commented_sla = format!("# Leading header comment\n\n{MINI_SLASPEC}");
    let rec_full = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::PatchSleighOverlay {
                language_id: "MINI:LE:64:default".to_string(),
                slaspec_snippet: commented_sla,
            },
            reason: "comment-prefixed standalone spec".to_string(),
            sample_addr: None,
            sample_bytes: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
        })
        .expect("submit full");
    let res_full = sess
        .apply_fixup_and_reload(rec_full.id, None, None)
        .expect("apply full");
    assert_eq!(res_full.status, FixupStatus::Applied);
    assert_eq!(
        sess.current_isa().expect("isa").expect("some").info().arch,
        ArchId::X86_64,
        "preserved CompileConfig must keep ArchId::X86_64"
    );

    // 4. UnpackRegion forwards `key`/`params` (XOR key `[0x55]`).
    let rec_unpack = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::UnpackRegion {
                source: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1002, 2).expect("rng"),
                dest: Some(Address::new(DEFAULT_RAM_SPACE, 0x1002)),
                transform: "xor".to_string(),
                max_bytes: 64,
                key: vec![0x55],
                params: BTreeMap::new(),
            },
            reason: "xor unpack".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("submit unpack");
    let res_unpack = sess
        .apply_fixup_and_reload(rec_unpack.id, None, None)
        .expect("apply unpack");
    assert_eq!(res_unpack.status, FixupStatus::Applied);
    assert_eq!(
        sess.view()
            .expect("v")
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1002), 2)
            .expect("read"),
        vec![0xaa, 0xbb]
    );

    // 5. Rebase preserves annotations & symbols via FileBytesAnchor / rebase_anchor!
    let _c = sess
        .apply_mutation(&MutationOp::SetComment {
            addr: "0x1000".to_string(),
            text: "survives rebase".to_string(),
            key: Some("comment".to_string()),
        })
        .expect("comment");
    let _s = sess
        .apply_mutation(&MutationOp::SetSymbol {
            addr: "0x1000".to_string(),
            name: "anchored_entry".to_string(),
            kind: Some("function".to_string()),
            size: None,
        })
        .expect("sym");
    let rec_rb = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::Rebase {
                space: DEFAULT_RAM_SPACE,
                new_base: 0x4000,
            },
            reason: "rebase to 0x4000".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("submit rebase");
    let res_rb = sess
        .apply_fixup_and_reload(rec_rb.id, None, None)
        .expect("apply rebase");
    assert_eq!(res_rb.status, FixupStatus::Applied);
    let view_rb = sess.view().expect("v_rb");
    assert!(
        view_rb
            .annotations()
            .any(|a| a.addr.offset == 0x4000 && a.text == "survives rebase"),
        "annotation must be preserved at rebased address 0x4000"
    );
    assert!(
        view_rb
            .symbols()
            .any(|s| s.addr.offset == 0x4000 && s.name == "anchored_entry"),
        "symbol must be preserved at rebased address 0x4000"
    );
}

#[test]
fn task3_mutation_ops_and_export_patched_binary_and_api_hash_scan() {
    let sess = new_mini_session(&[0x0b, 0x01, 0x01, 0x01, 0x01, 0x02], 0x1000);
    let batch = sess
        .batch_mutate(&[
            MutationOp::PatchBytes {
                addr: "0x1001".to_string(),
                bytes_hex: "03".to_string(),
            },
            MutationOp::NopRange {
                addr: "0x1002".to_string(),
                len: 2,
            },
            MutationOp::PutIndirectEdge {
                from: "0x1000".to_string(),
                to: "0x1004".to_string(),
            },
            MutationOp::AddFunction {
                addr: "0x1004".to_string(),
                name: Some("helper_fn".to_string()),
                size: Some(2),
            },
        ])
        .expect("batch");
    assert_eq!(batch.applied, 4);

    let root = unique_temp_dir("patch_exp");
    let out_bin = root.join("patched.bin");
    let exp = sess
        .export_patched_binary(&out_bin, PatchMode::InPlace)
        .expect("export patched");
    assert!(exp.patch_count >= 1);
    assert_eq!(exp.bytes_written, 6);
    let written = fs::read(&out_bin).expect("read patched");
    assert_eq!(written[0], 0x0b);
    assert_eq!(written[1], 0x03);
    assert_eq!(written[2], 0x90);
    assert_eq!(written[3], 0x90);
    fs::remove_dir_all(&root).expect("cleanup");

    // Verify `scan_func_api_hashes` resolves ROR13 `0xec0e4e8e` (LoadLibraryA) + annotates!
    let custom = vec!["MyCustomApi".to_string()];
    let hits = sess
        .scan_func_api_hashes("0x1000", Some(&custom), None, true)
        .expect("api hash scan");
    assert!(
        hits.iter().any(|h| h.hash == 0xec0e_4e8e),
        "expected 0xec0e4e8e (LoadLibraryA) hit in {hits:?}"
    );
    assert!(
        sess.view()
            .expect("v")
            .annotations()
            .any(|a| a.key.starts_with("api_hash.")),
        "expected api_hash annotation committed to ProgramDb"
    );
}

#[test]
fn task4_sanitizers_default_redzone_comma_modes_alloc_fn_msan_stack_and_g19() {
    let sess = new_mini_session(&[0x01, 0x02], 0x1000);

    // Comma-separated modes + default Redzone + alloc_fns override + JIT-eligible ASan!
    let asan_jit = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x03, 0x01]),
            base: Some(0x1000),
            entry: Some(0x1000),
            max_insns: 2,
            use_jit: true,
            linux_user: Some(false),
            sanitize: Some("asan,lsan".to_string()),
            alloc_fns: vec!["0x2000=malloc".to_string()],
            ..EmuRunRequest::default()
        })
        .expect("asan+lsan jit");
    assert!(
        asan_jit.jit_used,
        "asan+lsan must stay JIT-eligible instead of forcing Tier-0"
    );
    assert!(
        asan_jit.alloc_hooks_installed.unwrap_or(0) >= 1,
        "asan/lsan with alloc_fns must auto-enable Redzone and install override hook"
    );

    // MSan maps unused stack below SP without PagePerm::INIT -> reading [sp - 8] traps!
    let mut regs = BTreeMap::new();
    let _p = regs.insert(
        "sp".to_string(),
        u128::from(gndli_agent::gndli_emu::DEFAULT_STACK_TOP - 0x100),
    );
    let msan_res = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x04, 0x01]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs,
            max_insns: 2,
            linux_user: Some(false),
            sanitize: Some("msan".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("msan stack");
    assert!(
        msan_res.exit.to_ascii_lowercase().contains("uninit")
            || msan_res.exit.to_ascii_lowercase().contains("sanitizer")
            || msan_res.exit.to_ascii_lowercase().contains("msan"),
        "expected uninit stack trap under msan, got exit={}",
        msan_res.exit
    );

    // G19 engines: dma_toctou, stale_iotlb, speculation must NOT fabricate hits on single-CPU ops!
    let mut r_mem = BTreeMap::new();
    let _r2 = r_mem.insert("r2".to_string(), 0x1100);
    let _r0 = r_mem.insert("r0".to_string(), 1);
    let dma = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x06, 0x05, 0x06]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs: r_mem.clone(),
            max_insns: 3,
            linux_user: Some(false),
            attack: Some("dma_toctou".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("dma_toctou");
    let dma_rep = dma.attack_report.expect("dma rep");
    assert_eq!(dma_rep["mode"], "dma_toctou");
    assert_eq!(
        dma_rep["finding_count"], 0,
        "single-CPU stores must not fabricate DMA TOCTOU findings"
    );

    let iotlb = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x05, 0x05, 0x06, 0x09]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs: r_mem.clone(),
            max_insns: 4,
            linux_user: Some(false),
            attack: Some("stale_iotlb".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("stale_iotlb");
    let iotlb_rep = iotlb.attack_report.expect("iotlb rep");
    assert_eq!(iotlb_rep["mode"], "stale_iotlb");
    assert_eq!(
        iotlb_rep["hit_count"], 0,
        "ordinary CPU stores/reads must not fabricate stale IOTLB hits"
    );
    assert_eq!(iotlb_rep["tlbis"], 1);

    let spec = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x07, 0x06, 0x06, 0x08]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs: r_mem.clone(),
            max_insns: 4,
            linux_user: Some(false),
            attack: Some("speculation".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("speculation");
    let spec_rep = spec.attack_report.expect("spec rep");
    assert_eq!(spec_rep["mode"], "speculation");
    assert!(spec_rep["trace_ops"].as_u64().unwrap_or(0) >= 3);
    assert_eq!(
        spec_rep["finding_count"], 0,
        "independent loads after CBranch must not fabricate Spectre findings"
    );

    let rev = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x01, 0x01]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs: r_mem,
            max_insns: 2,
            linux_user: Some(false),
            taint_regs: vec!["r0".to_string()],
            attack: Some("revizor".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("revizor");
    let rev_rep = rev.attack_report.expect("revizor rep");
    assert_eq!(rev_rep["mode"], "revizor");
    assert_eq!(rev_rep["verified"], true);
}

#[cfg(feature = "lua")]
#[test]
fn task4_lua_bridge_nul_reject_peripheral_single_exec_and_jit_addr_hook() {
    use gndli_agent::{DEFAULT_LUA_FUEL, LoadedLuaScript};

    // 1. Embedded NUL rejected in `from_source`.
    let nul_err = LoadedLuaScript::from_source(
        Some("bad.lua".to_string()),
        "print('a\0b')".to_string(),
        DEFAULT_LUA_FUEL,
        SandboxMode::Standard,
        false,
    )
    .err()
    .expect("embedded NUL must be rejected");
    assert!(nul_err.to_string().contains("NUL"));

    // 2. Peripheral script calling `periph.raise_irq` at top level loads cleanly without error!
    let periph_src = r#"
periph_name = "demo_dev"
periph_base = 0x61000000
periph_size = 0x1000
print("periph_init_once")
periph.raise_irq(7)
function on_read(off, sz) return 0x42 end
function on_write(off, sz, val) end
"#;
    let periph_script = LoadedLuaScript::from_source(
        Some("periph.lua".to_string()),
        periph_src.to_string(),
        DEFAULT_LUA_FUEL,
        SandboxMode::Standard,
        false,
    )
    .expect("peripheral script calling periph.raise_irq at top level must load");
    assert!(periph_script.has_peripheral());
    // Must not have executed top-level `print("periph_init_once")` during load!
    assert_eq!(
        periph_script.engine().take_output().expect("out"),
        "",
        "peripheral script must not execute top-level body twice"
    );

    // 3. Exact-address hook routes to `LuaHookRegistry::run_jit` when `use_jit: true`!
    let hook_src = r#"
gndli.hook_addr(0x1001, function(emu, pc)
    print("hit_jit_hook")
end)
"#;
    let hook_script = LoadedLuaScript::from_source(
        Some("addr_hook.lua".to_string()),
        hook_src.to_string(),
        DEFAULT_LUA_FUEL,
        SandboxMode::Standard,
        false,
    )
    .expect("hook script");
    let sess = new_mini_session(&[0x03, 0x03, 0x01], 0x1000);
    let outcome = sess
        .emu_run_with_lua(
            EmuRunRequest {
                raw_bytes: Some(vec![0x03, 0x03, 0x01]),
                base: Some(0x1000),
                entry: Some(0x1000),
                max_insns: 3,
                use_jit: true,
                linux_user: Some(false),
                ..EmuRunRequest::default()
            },
            &hook_script,
        )
        .expect("emu with jit hook");
    assert!(
        outcome.summary.jit_used,
        "exact-address Lua hook with use_jit=true must route through run_jit"
    );
    assert!(
        outcome.lua.output.contains("hit_jit_hook"),
        "expected hook output, got: {:?}",
        outcome.lua.output
    );
}

#[test]
fn task3_deobf_dyn_probe_extracts_elf_init_array_and_auto_spawns_emu() {
    // Minimal synthetic ELF64 (LE, x86_64) with 1 PT_LOAD (`seg_0`) + `.init_array` section.
    let mut elf = vec![0u8; 0x300];
    // ELF64 header
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x40_0100u64.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[40..48].copy_from_slice(&0x180u64.to_le_bytes()); // e_shoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum (NULL, .init_array, .shstrtab)
    elf[62..64].copy_from_slice(&2u16.to_le_bytes()); // e_shstrndx

    // PT_LOAD at offset 64 covering [0x0..0x180) at vaddr 0x400000
    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&7u32.to_le_bytes()); // PF_R|PF_W|PF_X
    elf[ph + 8..ph + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
    elf[ph + 16..ph + 24].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_vaddr
    elf[ph + 24..ph + 32].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_paddr
    elf[ph + 32..ph + 40].copy_from_slice(&0x180u64.to_le_bytes()); // p_filesz
    elf[ph + 40..ph + 48].copy_from_slice(&0x180u64.to_le_bytes()); // p_memsz
    elf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align

    // Code at 0x100 (`0x400100`): mini ISA `nop; ret`
    elf[0x100] = 0x01;
    elf[0x101] = 0x02;
    // `.init_array` bytes at 0x120 (1 pointer -> 0x400100)
    elf[0x120..0x128].copy_from_slice(&0x40_0100u64.to_le_bytes());
    // `.shstrtab` bytes at 0x140: "\0.init_array\0.shstrtab\0"
    let shstrtab = b"\0.init_array\0.shstrtab\0";
    elf[0x140..0x140 + shstrtab.len()].copy_from_slice(shstrtab);

    // Section headers at 0x180 (3 * 64B = 0xc0 -> ends at 0x240)
    let sh1 = 0x180 + 64; // .init_array (name_off = 1)
    elf[sh1..sh1 + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[sh1 + 4..sh1 + 8].copy_from_slice(&14u32.to_le_bytes()); // SHT_INIT_ARRAY
    elf[sh1 + 16..sh1 + 24].copy_from_slice(&0x40_0120u64.to_le_bytes());
    elf[sh1 + 24..sh1 + 32].copy_from_slice(&0x120u64.to_le_bytes());
    elf[sh1 + 32..sh1 + 40].copy_from_slice(&8u64.to_le_bytes());

    let sh2 = 0x180 + 128; // .shstrtab (name_off = 13)
    elf[sh2..sh2 + 4].copy_from_slice(&13u32.to_le_bytes());
    elf[sh2 + 4..sh2 + 8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB
    elf[sh2 + 24..sh2 + 32].copy_from_slice(&0x140u64.to_le_bytes());
    elf[sh2 + 32..sh2 + 40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes());

    let sess = ProjectSession::new();
    let (_rep, _ok, _note) = sess
        .load_binary_bytes(&elf, &LoadOptions::default(), false)
        .expect("load elf");
    let _isa = sess
        .load_isa_slaspec_str("mini.slaspec", MINI_SLASPEC, mini_isa_config())
        .expect("load mini");

    // `inner.emu` is None — `deobf_dyn_probe_dto` must extract `.init_array` from raw ELF
    // sections (even though PT_LOAD is named `seg_0`), auto-spawn a temporary Emulator, and
    // compute `structuring_score`!
    let dto = sess
        .deobf_dyn_probe_dto(Some("0x400100"), true, 64, false)
        .expect("deobf_dyn_probe_dto");
    assert_eq!(dto.init_array_pointers, vec!["0x400100".to_string()]);
    assert!(
        dto.wx_oep.is_some(),
        "deobf_dyn_probe_dto must auto-spawn Emulator instead of returning None"
    );
    assert!(dto.structuring_score.is_some());
}
