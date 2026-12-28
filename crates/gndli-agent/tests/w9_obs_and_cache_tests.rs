// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-9 Phase-B regressions (`#1125`/`#1127`):
//! - `P1-1`: `EmuRunSummary.taint_sinks` wired to unified `BitExact` `ShadowState` + `ViolationRing`.
//! - `P1-2`: `tsan`/`ubsan`/`lsan` sanitizers, `deep_alloc_detect`, and `alloc_hooks_installed`.
//! - `P1-3`: MCP `project.load` `lift_cache_dir` + `project.save_lift_cache` + sandbox checks.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::{
    EmuRunRequest, McpProfile, McpServer, ProjectSession, SandboxMode, TaintMemRange,
};
use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FuncId, Function, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment, Symbol, SymbolId, SymbolKind,
};
use gndli_sleigh::CompileConfig;
use serde_json::{Value, json};

static SEQ: AtomicU64 = AtomicU64::new(0);

const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x2000;
const BRK_ADDR: u64 = 0x1040;
const STRIPPED_ALLOC_ADDR: u64 = 0x1020;
const RANGE_LEN: usize = 8;

const OBS_TOY_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x0 size=8 [ pc sp r0 r1 ];
define token opbyte (8)
    op = (0,7)
;
:nop is op=0x90 { }
:mov_r1_r0 is op=0x01 { r1 = r0; }
:xor_r1_r1 is op=0x02 { r1 = r1 ^ r1; }
:st_data_r0 is op=0x03 { *[ram]:8 0x2000:8 = r0; }
:ld_r1_data is op=0x04 { r1 = *[ram]:8 0x2000:8; }
:ld_r1_r0 is op=0x05 { r1 = *[ram]:8 r0; }
:align16_r0 is op=0x06 { r0 = (r0 + 15) & 0xfffffffffffffff0; }
:call_brk is op=0x07 { call 0x1040; }
:mfence is op=0x08 { }
:ld_row0 is op=0x09 { r1 = *[ram]:8 0x2000:8; }
:ld_row2 is op=0x0a { r1 = *[ram]:8 0x6000:8; }
:br_skip_if_r0 is op=0x0b { if (r0 != 0) goto 0x1068; }
:jmp_self is op=0x0c { goto 0x1070; }
:jmp_over_null is op=0x0d { goto 0x0002; }
:ret is op=0xc3 { return [r0]; }
"#;

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("gndli-w9-obs-{tag}-{}-{n}", std::process::id()));
        let _rm = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        Self(dir)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _rm = fs::remove_dir_all(&self.0);
    }
}

fn build_obs_session(with_malloc_sym: bool, with_brk_and_stripped: bool) -> Arc<ProjectSession> {
    let sess = Arc::new(ProjectSession::new());
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "w9-test");
    let mut tx = db.begin();
    let mut text = vec![0x90u8; 0x80];
    // Stripped malloc-like helper at 0x1020: align16_r0; call_brk; ret
    let strip_off = usize::try_from(STRIPPED_ALLOC_ADDR - CODE_BASE).expect("off");
    text[strip_off] = 0x06;
    text[strip_off + 1] = 0x07;
    text[strip_off + 2] = 0xc3;
    // brk stub at 0x1040: ret
    let brk_off = usize::try_from(BRK_ADDR - CODE_BASE).expect("off");
    text[brk_off] = 0xc3;
    // 0x1050: st_data_r0; ld_r1_data
    text[0x50] = 0x03;
    text[0x51] = 0x04;
    // 0x1058: ld_r1_data
    text[0x58] = 0x04;

    tx.add_segment(Segment {
        name: ".text".to_string(),
        range: AddrRange::new(DEFAULT_RAM_SPACE, CODE_BASE, CODE_BASE + 0x80).expect("range"),
        perms: Perms::RX,
        file_offset: None,
        initialized_len: 0x80,
        zero_fill: false,
        bytes: text.into(),
        provenance: prov.clone(),
    })
    .expect("text seg");
    tx.add_segment(Segment {
        name: ".data".to_string(),
        range: AddrRange::new(DEFAULT_RAM_SPACE, DATA_BASE, DATA_BASE + 0x5000).expect("range"),
        perms: Perms::RW,
        file_offset: None,
        initialized_len: 0x5000,
        zero_fill: false,
        bytes: vec![0u8; 0x5000].into(),
        provenance: prov.clone(),
    })
    .expect("data seg");

    if with_malloc_sym {
        tx.put_symbol(Symbol {
            id: SymbolId(1),
            name: "malloc".to_string(),
            addr: Address::new(DEFAULT_RAM_SPACE, CODE_BASE + 0x10),
            size: 4,
            kind: SymbolKind::Function,
            ty: None,
            provenance: prov.clone(),
        })
        .expect("malloc sym");
    }
    if with_brk_and_stripped {
        tx.put_symbol(Symbol {
            id: SymbolId(2),
            name: "brk".to_string(),
            addr: Address::new(DEFAULT_RAM_SPACE, BRK_ADDR),
            size: 1,
            kind: SymbolKind::Function,
            ty: None,
            provenance: prov.clone(),
        })
        .expect("brk sym");
        tx.put_function(Function {
            id: FuncId(10),
            entry: Address::new(DEFAULT_RAM_SPACE, STRIPPED_ALLOC_ADDR),
            name: "sub_1020".to_string(),
            size: Some(3),
            signature: None,
            is_noreturn: false,
            is_thunk: false,
            calling_conv: None,
            provenance: prov,
        })
        .expect("stripped fn");
    }
    let _rev = tx.commit().expect("commit");
    let _r = sess.load_db(db, None).expect("load_db");
    let _isa = sess
        .load_isa_slaspec_str("obs-toy", OBS_TOY_SLASPEC, CompileConfig::default())
        .expect("compile isa");
    sess
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": name, "arguments": args}
    });
    let resp: Value = serde_json::from_str(&srv.handle_request_str(&req.to_string()).expect("rpc"))
        .expect("json");
    let res = &resp["result"];
    let is_err = res["isError"].as_bool().unwrap_or(false);
    let text = res["content"][0]["text"].as_str().unwrap_or("{}");
    let payload: Value = serde_json::from_str(text).unwrap_or_else(|_e| json!({"text": text}));
    (payload, is_err)
}

#[test]
fn taint_sinks_track_bitexact_propagation_and_scrubbing() {
    let sess = build_obs_session(false, false);

    // Invalid register / empty memory range rejected cleanly.
    assert!(
        sess.emu_run(EmuRunRequest {
            taint: true,
            taint_regs: vec!["no_such_reg".to_string()],
            max_insns: 1,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .is_err()
    );
    assert!(
        sess.emu_run(EmuRunRequest {
            taint: true,
            taint_sink_mem: vec![TaintMemRange {
                addr: DATA_BASE,
                len: 0
            }],
            max_insns: 1,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .is_err()
    );
    assert!(
        sess.emu_run(EmuRunRequest {
            taint: true,
            taint_mem: vec![TaintMemRange {
                addr: u64::MAX,
                len: 2,
            }],
            max_insns: 1,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .is_err()
    );

    // mov_r1_r0 propagates taint from r0 -> r1.
    let hit = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x01]),
            base: Some(CODE_BASE),
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            taint: true,
            taint_regs: vec!["r0".to_string()],
            taint_sink_regs: vec!["r1".to_string()],
            ..EmuRunRequest::default()
        })
        .expect("taint hit");
    assert_eq!(hit.taint_sinks, 1);

    // mov_r1_r0; xor_r1_r1 scrubs taint on r1 via BitExact Kleene cancellation.
    let cleared = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x01, 0x02]),
            base: Some(CODE_BASE),
            max_insns: 2,
            reset: true,
            linux_user: Some(false),
            taint: true,
            taint_regs: vec!["r0".to_string()],
            taint_sink_regs: vec!["r1".to_string()],
            ..EmuRunRequest::default()
        })
        .expect("taint cleared");
    assert_eq!(cleared.taint_sinks, 0);

    // Memory round-trip (using mapped .text/.data): st_data_r0 -> ld_r1_data taints DATA_BASE and r1.
    let mem_hit = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x50),
            max_insns: 2,
            reset: true,
            linux_user: Some(false),
            taint: true,
            taint_regs: vec!["r0".to_string()],
            taint_sink_regs: vec!["r1".to_string()],
            taint_sink_mem: vec![TaintMemRange {
                addr: DATA_BASE,
                len: RANGE_LEN,
            }],
            ..EmuRunRequest::default()
        })
        .expect("mem taint hit");
    assert_eq!(mem_hit.taint_sinks, 2);

    // Memory source -> register sink (without needing explicit `taint: true`).
    let from_mem = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x58),
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            taint_mem: vec![TaintMemRange {
                addr: DATA_BASE,
                len: RANGE_LEN,
            }],
            taint_sink_regs: vec!["r1".to_string()],
            ..EmuRunRequest::default()
        })
        .expect("from mem");
    assert_eq!(from_mem.taint_sinks, 1);
}

#[test]
fn sanitizers_and_alloc_hook_counts_and_deep_detect() {
    let bare = build_obs_session(false, false);

    // Invalid sanitizer and lsan + native rejected.
    assert!(
        bare.emu_run(EmuRunRequest {
            sanitize: Some("bogus".to_string()),
            max_insns: 1,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .is_err()
    );
    assert!(
        bare.emu_run(EmuRunRequest {
            sanitize: Some("lsan".to_string()),
            alloc_mode: Some("native".to_string()),
            max_insns: 1,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .is_err()
    );

    // tsan, ubsan, and lsan run cleanly on a nop; lsan auto-enables drop-in allocator (0 hooks on bare DB).
    for mode in ["tsan", "ubsan", "lsan"] {
        let sum = bare
            .emu_run(EmuRunRequest {
                raw_bytes: Some(vec![0x90]),
                base: Some(CODE_BASE),
                max_insns: 1,
                reset: true,
                linux_user: Some(false),
                sanitize: Some(mode.to_string()),
                ..EmuRunRequest::default()
            })
            .expect(mode);
        assert_eq!(sum.sanitize.as_deref(), Some(mode));
        assert_eq!(sum.sanitizer_findings, 0, "mode={mode}");
        if mode == "lsan" {
            assert_eq!(sum.alloc_hooks_installed, Some(0));
        } else {
            assert_eq!(sum.alloc_hooks_installed, None);
        }
    }

    // UBSan flags a null-pointer dereference when page 0 is mapped (ld_r1_r0 with r0 = 0).
    let ubsan_hit = bare
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x05]),
            base: Some(0),
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            sanitize: Some("ubsan".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("ubsan null");
    assert!(
        ubsan_hit.sanitizer_findings >= 1,
        "expected UBSan null-pointer finding: {:?}",
        ubsan_hit.sanitizer_reports
    );

    // Symbol-based hook count reported when `malloc` is present.
    let sym = build_obs_session(true, false);
    let sym_sum = sym
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x90]),
            base: Some(CODE_BASE),
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            alloc_mode: Some("redzone".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("sym alloc");
    assert_eq!(sym_sum.alloc_hooks_installed, Some(1));

    // Stripped allocator `sub_1020` (align16 + call brk) is missed without deep_alloc_detect
    // and installed when deep_alloc_detect is enabled.
    let stripped = build_obs_session(false, true);
    let no_deep = stripped
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE),
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            alloc_mode: Some("redzone".to_string()),
            deep_alloc_detect: false,
            ..EmuRunRequest::default()
        })
        .expect("no deep");
    assert_eq!(no_deep.alloc_hooks_installed, Some(0));

    let with_deep = stripped
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE),
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            alloc_mode: Some("redzone".to_string()),
            deep_alloc_detect: true,
            ..EmuRunRequest::default()
        })
        .expect("with deep");
    assert_eq!(with_deep.alloc_hooks_installed, Some(1));
}

#[test]
fn mcp_packed_lift_cache_load_save_and_sandbox() {
    let tmp = TmpDir::new("mcp-cache");
    let cache_dir = tmp.0.join("shards");
    let mut srv = McpServer::new().with_profile(McpProfile::V2Compact);

    let (ld, err) = call_tool(
        &mut srv,
        1,
        "project",
        json!({
            "action": "load",
            "hex": "90c3",
            "base": "0x1000",
            "arch": "x86_64",
            "auto_isa": false,
            "lift_cache_dir": cache_dir.to_str().expect("utf8")
        }),
    );
    assert!(!err, "project.load failed: {ld}");

    let (info, err) = call_tool(&mut srv, 2, "project", json!({"action": "info"}));
    assert!(!err, "project.info failed: {info}");
    assert_eq!(info["packed_lift_cache"], true);
    assert!(info["lift_cache_stats"].is_object());

    let (saved, err) = call_tool(&mut srv, 3, "project", json!({"action": "save_lift_cache"}));
    assert!(!err, "save_lift_cache failed: {saved}");
    assert_eq!(saved["active"], true);

    // Secure MCP rejects save_lift_cache and symlinked lift_cache_dir.
    let mut sec = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_sandbox(SandboxMode::Secure);
    let (_v, err) = call_tool(&mut sec, 4, "project", json!({"action": "save_lift_cache"}));
    assert!(err, "secure save_lift_cache must fail");

    #[cfg(unix)]
    {
        let real_dir = tmp.0.join("real");
        fs::create_dir_all(&real_dir).expect("real");
        let link_dir = tmp.0.join("link");
        std::os::unix::fs::symlink(&real_dir, &link_dir).expect("symlink");
        let (_v, err) = call_tool(
            &mut sec,
            5,
            "project",
            json!({
                "action": "load",
                "hex": "90c3",
                "base": "0x1000",
                "arch": "x86_64",
                "auto_isa": false,
                "lift_cache_dir": link_dir.to_str().expect("utf8")
            }),
        );
        assert!(err, "secure symlink lift_cache_dir must fail");

        // Symlinked ancestor component rejected under Secure mode.
        let nested = link_dir.join("shards");
        let (_v, err) = call_tool(
            &mut sec,
            6,
            "project",
            json!({
                "action": "load",
                "hex": "90c3",
                "base": "0x1000",
                "arch": "x86_64",
                "auto_isa": false,
                "lift_cache_dir": nested.to_str().expect("utf8")
            }),
        );
        assert!(err, "secure symlink ancestor in lift_cache_dir must fail");

        // Symlinked shard entry inside a regular directory rejected under Secure mode.
        let victim = tmp.0.join("secret.txt");
        fs::write(&victim, b"secret").expect("write victim");
        let dir_with_link = tmp.0.join("dir_with_link");
        fs::create_dir_all(&dir_with_link).expect("mkdir");
        std::os::unix::fs::symlink(&victim, dir_with_link.join("shard_00.glsh"))
            .expect("symlink shard");
        let (_v, err) = call_tool(
            &mut sec,
            7,
            "project",
            json!({
                "action": "load",
                "hex": "90c3",
                "base": "0x1000",
                "arch": "x86_64",
                "auto_isa": false,
                "lift_cache_dir": dir_with_link.to_str().expect("utf8")
            }),
        );
        assert!(err, "secure symlinked shard_00.glsh must fail");
    }

    // Empty lift_cache_dir path rejected by enable_packed_lift_cache and set_lift_cache_dir.
    let direct = ProjectSession::new();
    assert!(direct.enable_packed_lift_cache("", None).is_err());
    assert!(direct.set_lift_cache_dir(Some(PathBuf::new())).is_err());
}

#[test]
fn g19_attack_modes_rowhammer_weakmem_glitch_and_ct() {
    const HAMMER_PAIRS: usize = 20;
    let sess = Arc::new(ProjectSession::new());
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "w10-g19");
    let mut tx = db.begin();
    let mut text = vec![0x90u8; 0x100];
    // 0x1000: alternating row 1 (0x2000 >> 13 = 1) and row 3 (0x6000 >> 13 = 3) hammering row 2.
    for i in 0..HAMMER_PAIRS {
        text[i * 2] = 0x09;
        text[i * 2 + 1] = 0x0a;
    }
    // 0x1050: st_data_r0; ld_r1_data; mfence; ld_r1_data
    text[0x50] = 0x03;
    text[0x51] = 0x04;
    text[0x52] = 0x08;
    text[0x53] = 0x04;
    // 0x1060: br_skip_if_r0 (to 0x1068); nop...
    text[0x60] = 0x0b;
    // 0x1070: jmp_self (infinite loop at 0x1070 unless glitched past to 0x1071)
    text[0x70] = 0x0c;
    // 0x1080: mov_r1_r0; nop (constant-time)
    text[0x80] = 0x01;

    tx.add_segment(Segment {
        name: ".text".to_string(),
        range: AddrRange::new(DEFAULT_RAM_SPACE, CODE_BASE, CODE_BASE + 0x100).expect("range"),
        perms: Perms::RX,
        file_offset: None,
        initialized_len: 0x100,
        zero_fill: false,
        bytes: text.into(),
        provenance: prov.clone(),
    })
    .expect("text");
    tx.add_segment(Segment {
        name: ".data".to_string(),
        range: AddrRange::new(DEFAULT_RAM_SPACE, DATA_BASE, DATA_BASE + 0x5000).expect("range"),
        perms: Perms::RW,
        file_offset: None,
        initialized_len: 0x5000,
        zero_fill: false,
        bytes: vec![0u8; 0x5000].into(),
        provenance: prov,
    })
    .expect("data");
    let _rev = tx.commit().expect("commit");
    let _r = sess.load_db(db, None).expect("load_db");
    let _isa = sess
        .load_isa_slaspec_str("obs-toy", OBS_TOY_SLASPEC, CompileConfig::default())
        .expect("isa");

    // Unsupported mode and `ct` without `taint_regs` fail loudly.
    assert!(
        sess.emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x80),
            max_insns: 1,
            linux_user: Some(false),
            attack: Some("spectre-v1".to_string()),
            ..EmuRunRequest::default()
        })
        .is_err()
    );
    assert!(
        sess.emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x80),
            max_insns: 1,
            linux_user: Some(false),
            attack: Some("ct".to_string()),
            ..EmuRunRequest::default()
        })
        .is_err()
    );

    // Rowhammer: 20 alternating pairs of rows 1 and 3 trigger real double-sided flips on row 2.
    let rh = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE),
            max_insns: (HAMMER_PAIRS * 2) as u64,
            linux_user: Some(false),
            attack: Some("rowhammer".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("rowhammer");
    let rh_rep = rh.attack_report.expect("rh report");
    assert_eq!(rh_rep["mode"], "rowhammer");
    assert_eq!(rh_rep["activations"], (HAMMER_PAIRS * 2) as u64);
    assert!(rh_rep["flip_count"].as_u64().unwrap_or(0) >= 1, "{rh_rep}");

    // WeakMem: store + load (forwarded) + mfence + load (not forwarded).
    let wm = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x50),
            max_insns: 4,
            linux_user: Some(false),
            attack: Some("weakmem".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("weakmem");
    let wm_rep = wm.attack_report.expect("wm report");
    assert_eq!(wm_rep["stores_buffered"], 1);
    assert_eq!(wm_rep["forwarded_loads"], 1);
    assert_eq!(wm_rep["fences"], 1);

    // Glitch: skipping `jmp_self` at 0x1070 escapes the loop and records a hit.
    let gl = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x70),
            max_insns: 4,
            linux_user: Some(false),
            attack: Some("glitch".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("glitch");
    let gl_rep = gl.attack_report.expect("gl report");
    assert_eq!(gl_rep["mode"], "glitch");
    assert!(gl_rep["hit_count"].as_u64().unwrap_or(0) >= 1, "{gl_rep}");

    // CT: secret-dependent branch reports a control-flow leak; straight-line code passes.
    let ct_leak = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x60),
            max_insns: 2,
            linux_user: Some(false),
            taint_regs: vec!["r0".to_string()],
            attack: Some("ct".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("ct leak");
    let ctl_rep = ct_leak.attack_report.expect("ct leak report");
    assert_eq!(ctl_rep["verified_constant_time"], false);
    assert_eq!(ctl_rep["leak"]["is_control_flow"], true);

    let ct_ok = sess
        .emu_run(EmuRunRequest {
            entry: Some(CODE_BASE + 0x80),
            max_insns: 2,
            linux_user: Some(false),
            taint_regs: vec!["r0".to_string()],
            attack: Some("ct".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("ct ok");
    let cto_rep = ct_ok.attack_report.expect("ct ok report");
    assert_eq!(cto_rep["verified_constant_time"], true);
    assert!(cto_rep["leak"].is_null());

    // Glitch on a 200-insn nop sled (> DEFAULT_GLITCH_TAIL_INSNS) must yield 0 false positives.
    const NOP_SLED_LEN: usize = 200;
    let sled = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x90u8; NOP_SLED_LEN]),
            base: Some(CODE_BASE),
            max_insns: NOP_SLED_LEN as u64,
            linux_user: Some(false),
            attack: Some("glitch".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("nop sled glitch");
    let sled_rep = sled.attack_report.expect("sled report");
    assert_eq!(sled_rep["hit_count"], 0, "{sled_rep}");

    // Glitch replay with UBSan active must not pollute baseline sanitizer_findings:
    // At base 0x0: `0x00: jmp_over_null (to 0x02); 0x01: ld_r1_r0 (r0=0 -> null deref); 0x02: nop`.
    // Baseline executes 0x00 -> 0x02 (0 UBSan findings); skipping 0x00 falls into 0x01 (null deref).
    let mut page0 = vec![0x90u8; 8];
    page0[0] = 0x0d;
    page0[1] = 0x05;
    let iso = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(page0),
            base: Some(0),
            max_insns: 3,
            linux_user: Some(false),
            sanitize: Some("ubsan".to_string()),
            attack: Some("glitch".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("glitch ubsan isolation");
    assert_eq!(
        iso.sanitizer_findings, 0,
        "glitch replay polluted baseline: {:?}",
        iso.sanitizer_reports
    );
    let iso_rep = iso.attack_report.expect("iso report");
    assert!(iso_rep["hit_count"].as_u64().unwrap_or(0) >= 1, "{iso_rep}");
}
