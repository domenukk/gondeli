// SPDX-License-Identifier: MIT OR Apache-2.0
//! Follow-up Wave-13 Layer-5 adversarial regression tests covering BLOCKERs #1–#3 and
//! MAJORs #4–#13 from `#1484`.

use std::collections::BTreeMap;

use gndli_agent::{EmuRunRequest, MutationOp, ProjectSession, SysBootRequest};
use gndli_core::{
    AddrRange, Address, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, FixupId, FixupStatus,
    LoaderFixupKind, LoaderFixupRequest, Perms, SpecFixupKind, SpecFixupRequest,
};
use gndli_loader::{LoadOptions, PatchMode};
use gndli_sleigh::CompileConfig;

/// Synthetic little-endian ISA supporting data-dependent loads, secret-dependent memory accesses,
/// and register mutations for `Revizor`, `Speculation`, `SanitizerTrap`, and live-emu invalidation.
///
/// Opcodes:
/// - `0x01`: `nop` (1B)
/// - `0x02`: `ret` (1B)
/// - `0x03`: `inc_r0` (`r0 = r0 + 1`, 1B)
/// - `0x04`: `ld_stack` (`r1 = *[ram]:8 (sp - 8)`, 1B) — uninitialized stack read under MSan
/// - `0x05`: `ld_by_r0` (`r1 = *[ram]:8 (r2 + (r0 << 3))`, 1B) — secret-dependent address load
/// - `0x06`: `cbranch_r0` (if `r0 != 0` goto `inst_next`, 1B)
/// - `0x07`: `ld_r2_to_r3` (`r3 = *[ram]:8 r2`, 1B)
/// - `0x08`: `ld_by_r3` (`r1 = *[ram]:8 (r2 + r3)`, 1B) — dependent second load for SpectreV1
/// - `0x09`: `ld_r2_indep` (`r1 = *[ram]:8 r2`, 1B) — independent load
/// - `0x0a`: `inc_r0_10` (`r0 = r0 + 10`, 1B)
const EXT_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x00 size=8 [ r0 r1 r2 r3 sp pc ];
define token op8 (8) op = (0,7);
:nop         is op=0x01 { r0 = r0; }
:ret         is op=0x02 { return [pc]; }
:inc_r0      is op=0x03 { r0 = r0 + 1; }
:ld_stack    is op=0x04 { local p:8 = sp - 8; r1 = *[ram]:8 p; }
:ld_by_r0    is op=0x05 { local p:8 = r2 + (r0 << 3); r1 = *[ram]:8 p; }
:cbranch_r0  is op=0x06 { if (r0 != 0) goto inst_next; }
:ld_r2_to_r3 is op=0x07 { r3 = *[ram]:8 r2; }
:ld_by_r3    is op=0x08 { local p:8 = r2 + r3; r1 = *[ram]:8 p; }
:ld_r2_indep is op=0x09 { r1 = *[ram]:8 r2; }
:inc_r0_10   is op=0x0a { r0 = r0 + 10; }
"#;

fn new_ext_session(code: &[u8], base: u64) -> ProjectSession {
    let sess = ProjectSession::new();
    let opts = LoadOptions {
        arch: Some(ArchId::X86_64),
        endian: Some(Endianness::Little),
        base_addr: Some(base),
        entry_points: vec![base],
        ..LoadOptions::default()
    };
    let (_rep, _ok, _note) = sess.load_binary_bytes(code, &opts, false).expect("load");
    let cfg = CompileConfig {
        language_id: "EXT:LE:64:default".to_string(),
        arch: Some(ArchId::X86_64),
        endian_override: Some(Endianness::Little),
        ..CompileConfig::default()
    };
    let _isa = sess
        .load_isa_slaspec_str("ext.slaspec", EXT_SLASPEC, cfg)
        .expect("slaspec");
    sess
}

#[test]
fn b1_revizor_detects_real_leak_when_baseline_and_alt_match_contract() {
    // `ld_by_r0` reads `r2 + (r0 << 3)` -> both r0=0 and r0=1 finish at the exact same PC and
    // StepLimit exit (equal contract), but access different memory addresses (0x1100 vs 0x1108)!
    let sess = new_ext_session(&[0x05, 0x01], 0x1000);
    let mut regs = BTreeMap::new();
    let _r0 = regs.insert("r0".to_string(), 0);
    let _r2 = regs.insert("r2".to_string(), 0x1100);
    let rep = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x05, 0x01]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs,
            max_insns: 2,
            linux_user: Some(false),
            taint_regs: vec!["r0".to_string()],
            attack: Some("revizor".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("revizor leak");
    let atk = rep.attack_report.expect("attack_report");
    assert_eq!(atk["mode"], "revizor");
    assert_eq!(
        atk["contract_matched"], true,
        "identical exit + PC must yield contract_matched=true: {atk}"
    );
    assert_eq!(
        atk["verified"], false,
        "secret-dependent load address must fail RevizorMrt verification: {atk}"
    );
    assert!(
        !atk["violation"].is_null(),
        "expected non-null RevizorViolation: {atk}"
    );
}

#[test]
fn b2_speculation_distinguishes_dependent_load_from_independent_loads() {
    let sess = new_ext_session(&[0x01], 0x1000);
    let mut regs = BTreeMap::new();
    let _r0 = regs.insert("r0".to_string(), 1);
    let _r2 = regs.insert("r2".to_string(), 0x1100);

    // Independent loads after CBranch (`cbranch_r0; ld_r2_indep; ld_r2_indep`) -> 0 findings!
    let clean = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x06, 0x09, 0x09]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs: regs.clone(),
            max_insns: 3,
            linux_user: Some(false),
            attack: Some("speculation".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("clean spec");
    assert_eq!(clean.attack_report.expect("rep")["finding_count"], 0);

    // Load-to-load pointer-dependent chain (`cbranch_r0; ld_r2_to_r3; ld_by_r3`) -> SpectreV1!
    let leak = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x06, 0x07, 0x08]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs,
            max_insns: 3,
            linux_user: Some(false),
            attack: Some("speculation".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("leak spec");
    let leak_rep = leak.attack_report.expect("rep");
    assert!(
        leak_rep["finding_count"].as_u64().unwrap_or(0) >= 1,
        "dependent speculative load chain must report SpectreV1: {leak_rep}"
    );
}

#[test]
fn b3_unpack_region_enforces_max_bytes_and_blocks_params_override() {
    let sess = new_ext_session(&[0x55; 64], 0x1000);

    // 1. Non-inflate `xor` producing 64B must be rejected when `max_bytes == 16`.
    let rec1 = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::UnpackRegion {
                source: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 64).expect("r"),
                dest: Some(Address::new(DEFAULT_RAM_SPACE, 0x1000)),
                transform: "xor".to_string(),
                max_bytes: 16,
                key: vec![0x55],
                params: BTreeMap::new(),
            },
            reason: "exceeds max_bytes".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("submit1");
    let res1 = sess
        .apply_fixup_and_reload(rec1.id, None, None)
        .expect("apply1");
    assert_eq!(res1.status, FixupStatus::Rejected);
    assert!(res1.summary.contains("max_bytes"));

    // 2. `params["max_bytes"]` larger than `UnpackRegion::max_bytes` must be rejected!
    let mut params = BTreeMap::new();
    let _p = params.insert("max_bytes".to_string(), "67108864".to_string());
    let rec2 = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::UnpackRegion {
                source: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 8).expect("r"),
                dest: Some(Address::new(DEFAULT_RAM_SPACE, 0x1000)),
                transform: "xor".to_string(),
                max_bytes: 16,
                key: vec![0x55],
                params,
            },
            reason: "params max_bytes bypass".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("submit2");
    let res2 = sess
        .apply_fixup_and_reload(rec2.id, None, None)
        .expect("apply2");
    assert_eq!(res2.status, FixupStatus::Rejected);
    assert!(res2.summary.contains("max_bytes"));
}

#[test]
fn m4_byte_patch_invalidates_live_emulator_and_m7_surfaces_sanitizer_trap() {
    let sess = new_ext_session(&[0x03, 0x01], 0x1000);
    let mut regs = BTreeMap::new();
    let _r0 = regs.insert("r0".to_string(), 0);
    let run1 = sess
        .emu_run(EmuRunRequest {
            entry: Some(0x1000),
            regs: regs.clone(),
            max_insns: 1,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .expect("run1");
    assert_eq!(run1.regs.get("r0").map(String::as_str), Some("0x1"));

    // Patch opcode 0x03 (`r0 += 1`) -> 0x0a (`r0 += 10`). Next `emu_run` with `reset: false`
    // must execute the NEW patched byte (not stale live `inner.emu`).
    let _mut_res = sess
        .apply_mutation(&MutationOp::PatchBytes {
            addr: "0x1000".to_string(),
            bytes_hex: "0a".to_string(),
        })
        .expect("patch");
    let run2 = sess
        .emu_run(EmuRunRequest {
            entry: Some(0x1000),
            regs,
            max_insns: 1,
            reset: false,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .expect("run2");
    assert_eq!(
        run2.regs.get("r0").map(String::as_str),
        Some("0xa"),
        "PatchBytes must invalidate stale live emulator state"
    );

    // M7: MSan uninit stack trap must report `sanitizer_findings >= 1` and non-empty report!
    let mut sp_regs = BTreeMap::new();
    let _sp = sp_regs.insert(
        "sp".to_string(),
        u128::from(gndli_agent::gndli_emu::DEFAULT_STACK_TOP - 0x100),
    );
    let msan = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x04, 0x01]),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs: sp_regs,
            max_insns: 2,
            linux_user: Some(false),
            sanitize: Some("msan".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("msan");
    assert!(
        msan.sanitizer_findings >= 1,
        "EmuExit::SanitizerTrap must increment sanitizer_findings (exit={})",
        msan.exit
    );
    assert!(
        !msan.sanitizer_reports.is_empty(),
        "EmuExit::SanitizerTrap must populate sanitizer_reports"
    );
}

#[test]
fn m5_rebase_preserves_functions_without_symbols_and_m11_overlay_keeps_own_endian() {
    let sess = new_ext_session(&[0x01, 0x02, 0x03, 0x02], 0x1000);
    // Rebase with a non-Loader function (via `SetPrototype` changing provenance to Agent) and
    // ZERO annotations or non-Loader symbols!
    let _proto = sess
        .apply_mutation(&MutationOp::SetPrototype {
            func: Some("0x1000".to_string()),
            addr: None,
            ret: gndli_agent::TypeSpec::Text("u64".to_string()),
            params: Vec::new(),
            variadic: false,
            calling_conv: None,
        })
        .expect("proto");
    // Also add a second function via `AddEntryPoint` (agent provenance) at 0x1002.
    let ep_rec = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::AddEntryPoint {
                addr: Address::new(DEFAULT_RAM_SPACE, 0x1002),
                name: Some("second_fn".to_string()),
            },
            reason: "ep".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("ep");
    let _ep_res = sess
        .apply_fixup_and_reload(ep_rec.id, None, None)
        .expect("apply ep");
    let rb = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::Rebase {
                space: DEFAULT_RAM_SPACE,
                new_base: 0x5000,
            },
            reason: "rebase".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("rb");
    let rb_res = sess
        .apply_fixup_and_reload(rb.id, None, None)
        .expect("apply rb");
    assert_eq!(rb_res.status, FixupStatus::Applied);
    assert!(
        sess.view()
            .expect("v")
            .functions()
            .any(|f| f.entry.offset == 0x5002 && f.name == "second_fn"),
        "preserved function must survive Rebase"
    );

    // M11: Standalone big-endian `PatchSleighOverlay` must NOT be overridden with prior LE endian!
    let be_sla = r#"
define endian=big;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x00 size=8 [ r0 pc ];
define token op8 (8) op = (0,7);
:nop is op=0x01 { r0 = r0; }
"#;
    let ov_rec = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::PatchSleighOverlay {
                language_id: "EXT:BE:64:default".to_string(),
                slaspec_snippet: be_sla.to_string(),
            },
            reason: "switch to big endian spec".to_string(),
            sample_addr: None,
            sample_bytes: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
        })
        .expect("ov");
    let ov_res = sess
        .apply_fixup_and_reload(ov_rec.id, None, None)
        .expect("apply ov");
    assert_eq!(ov_res.status, FixupStatus::Applied);
    assert_eq!(
        sess.current_isa()
            .expect("isa")
            .expect("some")
            .info()
            .endian,
        Endianness::Big,
        "standalone big-endian PatchSleighOverlay must preserve its own define endian=big"
    );
}

#[test]
fn m6_export_patched_binary_rejects_unbacked_segment_in_place_and_avoids_grow_collision() {
    let sess = new_ext_session(&[0x01, 0x02, 0x03, 0x04], 0x1000);
    // Add an unbacked segment (`file_offset: None`) via StewardBarrier.
    let seg_rec = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::AddSegment {
                name: ".extra".to_string(),
                range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x3000, 4).expect("r"),
                perms: Perms::RWX,
                file_offset: None,
                bytes: vec![0xaa, 0xbb, 0xcc, 0xdd],
                zero_fill: false,
            },
            reason: "unbacked".to_string(),
            evidence_addrs: Vec::new(),
            requested_by: "test".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .expect("add seg");
    let _res = sess
        .apply_fixup_and_reload(seg_rec.id, None, None)
        .expect("apply");

    // InPlace must NOT silently drop the unbacked `.extra` segment!
    let in_place_err = sess
        .diff_program_patch_ops(PatchMode::InPlace)
        .expect_err("InPlace must reject unbacked non-empty segments");
    assert!(in_place_err.to_string().contains("GrowSegment"));

    // GrowSegment appends cleanly past EOF with zero overlapping offsets.
    let grow_ops = sess
        .diff_program_patch_ops(PatchMode::GrowSegment)
        .expect("grow ops");
    assert_eq!(grow_ops.len(), 1);
    assert_eq!(grow_ops[0].offset, 4);
    assert_eq!(grow_ops[0].bytes, vec![0xaa, 0xbb, 0xcc, 0xdd]);
}

#[test]
fn m10_sys_boot_validates_num_cpus_dtb_and_exec_mode() {
    let sess = new_ext_session(&[0x01], 0x1000);

    // Reject `num_cpus == 0` and `num_cpus > MAX_AARCH64_SMP_CPUS` before ISA loading.
    let err_zero = sess
        .sys_boot(SysBootRequest {
            board: "aarch64_virt".to_string(),
            num_cpus: Some(0),
            quanta: 1,
            ..SysBootRequest::default()
        })
        .expect_err("num_cpus=0 must error");
    assert!(
        err_zero.to_string().contains("num_cpus"),
        "expected num_cpus validation error, got: {err_zero}"
    );

    let err_over = sess
        .sys_boot(SysBootRequest {
            board: "aarch64_virt_el2".to_string(),
            num_cpus: Some(gndli_agent::gndli_system::boot::MAX_AARCH64_SMP_CPUS + 1),
            quanta: 1,
            ..SysBootRequest::default()
        })
        .expect_err("num_cpus > MAX must error");
    assert!(
        err_over.to_string().contains("num_cpus"),
        "expected num_cpus upper-bound validation error, got: {err_over}"
    );

    // Reject `dtb` without `kernel`.
    let err_dtb = sess
        .sys_boot(SysBootRequest {
            board: "aarch64_virt".to_string(),
            dtb: Some(vec![0xd0, 0x0d, 0xfe, 0xed]),
            quanta: 1,
            ..SysBootRequest::default()
        })
        .expect_err("dtb without kernel must error");
    assert!(
        err_dtb.to_string().contains("dtb"),
        "expected dtb validation error, got: {err_dtb}"
    );

    // Reject `dtb` on `x86_64_pc` even when `kernel` is provided.
    let err_x86_dtb = sess
        .sys_boot(SysBootRequest {
            board: "x86_64_pc".to_string(),
            kernel: Some(vec![0x90; 16]),
            dtb: Some(vec![0xd0, 0x0d, 0xfe, 0xed]),
            quanta: 1,
            ..SysBootRequest::default()
        })
        .expect_err("dtb on x86_64_pc must error");
    assert!(
        err_x86_dtb.to_string().contains("dtb"),
        "expected x86_64_pc dtb rejection, got: {err_x86_dtb}"
    );

    // Reject `exec_mode` on non-AArch64 boards.
    let err_exec = sess
        .sys_boot(SysBootRequest {
            board: "x86_64_pc".to_string(),
            exec_mode: Some("el2".to_string()),
            quanta: 1,
            ..SysBootRequest::default()
        })
        .expect_err("exec_mode on x86_64_pc must error");
    assert!(
        err_exec.to_string().contains("exec_mode"),
        "expected exec_mode validation error, got: {err_exec}"
    );
}

#[test]
fn m13_emu_replay_guard_resets_linux_user_stdin_across_ct_replays() {
    // Mini X86_64 SLA with a real `syscall` userop doing `read(0, RSP, 1)` -> branch on `RAX == 0`
    // -> `write(1, RSP, 1)` -> `exit(0)`. With `stdin = b"AB"`, without `EmuReplayGuard` resetting
    // `LinuxUserEnv` per replay, baseline consumes 'A', secret-0 replay consumes 'B' (RAX=1),
    // and secret-1 replay hits EOF (RAX=0) causing a false-positive constant-time divergence!
    const LINUX_SLA: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x00 size=8 [ RAX RBX RCX RDX RSI RDI RBP RSP R8 R9 R10 RIP ];
define pcodeop syscall;
define token op8 (8) op = (0,7);
:prep_read is op=0x01 {
    RAX = 0:8;
    RDI = 0:8;
    RSI = RSP;
    RDX = 1:8;
}
:do_sys is op=0x02 { syscall(); }
:branch_eof is op=0x03 {
    if (RAX == 0) goto <eof_lbl>;
    RCX = 1:8;
    goto inst_next;
<eof_lbl>
    RCX = 2:8;
}
:prep_write is op=0x04 {
    RAX = 1:8;
    RDI = 1:8;
    RSI = RSP;
    RDX = 1:8;
}
:prep_exit is op=0x05 {
    RAX = 60:8;
    RDI = 0:8;
}
"#;
    let sess = ProjectSession::new();
    let code = [0x01u8, 0x02, 0x03, 0x04, 0x02, 0x05, 0x02];
    let opts = LoadOptions {
        arch: Some(ArchId::X86_64),
        endian: Some(Endianness::Little),
        base_addr: Some(0x1000),
        entry_points: vec![0x1000],
        ..LoadOptions::default()
    };
    let (_rep, _ok, _note) = sess.load_binary_bytes(&code, &opts, false).expect("load");
    let cfg = CompileConfig {
        language_id: "X86_64_MINI:LE:64:default".to_string(),
        arch: Some(ArchId::X86_64),
        endian_override: Some(Endianness::Little),
        ..CompileConfig::default()
    };
    let _isa = sess
        .load_isa_slaspec_str("x86_64_mini.slaspec", LINUX_SLA, cfg)
        .expect("compile");

    let mut regs = BTreeMap::new();
    let _rsp = regs.insert(
        "RSP".to_string(),
        u128::from(gndli_agent::gndli_emu::DEFAULT_STACK_TOP - 0x100),
    );
    let summary = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(code.to_vec()),
            base: Some(0x1000),
            entry: Some(0x1000),
            regs,
            stdin: b"AB".to_vec(),
            max_insns: 32,
            linux_user: Some(true),
            taint_regs: vec!["RBX".to_string()],
            attack: Some("ct".to_string()),
            ..EmuRunRequest::default()
        })
        .expect("emu_run with linux_user + ct");
    assert_eq!(summary.stdout, "A");
    assert_eq!(summary.exit_code, Some(0));
    let rep = summary.attack_report.expect("ct attack_report");
    assert_eq!(rep["mode"], "ct");
    assert_eq!(
        rep["verified_constant_time"], true,
        "EmuReplayGuard must reset LinuxUserEnv stdin per replay (got {rep})"
    );
}

#[cfg(feature = "lua")]
#[test]
fn m8_lua_periph_probe_blocks_closure_breakout_and_nested_fake_defs() {
    use gndli_agent::{DEFAULT_LUA_FUEL, LoadedLuaScript, SandboxMode};

    // Closure breakout attempt `end\nprint('ESCAPED')\nlocal _ = function()` MUST NOT execute
    // during `from_source` — it must fail with a Lua syntax error!
    let breakout = r#"
function on_read(off, sz) return 0 end
function on_write(off, sz, val) end
end
print("ESCAPED")
local _ = function()
"#;
    let err = LoadedLuaScript::from_source(
        Some("breakout.lua".to_string()),
        breakout.to_string(),
        DEFAULT_LUA_FUEL,
        SandboxMode::Standard,
        false,
    )
    .err()
    .expect("closure breakout syntax must fail");
    assert!(!err.to_string().is_empty());

    // Indented `periph_base = ...` inside `if false then` must not be misread as top-level,
    // and same-line `; function on_block()` must not bypass peripheral-mixing rejection!
    let mixed_same_line = "function on_read(o, s) return 0 end; function on_write(o, s, v) end; function on_block() end";
    let mix_err = LoadedLuaScript::from_source(
        Some("mixed.lua".to_string()),
        mixed_same_line.to_string(),
        DEFAULT_LUA_FUEL,
        SandboxMode::Standard,
        false,
    )
    .err()
    .expect("same-line mixed peripheral + on_block must be rejected");
    assert!(mix_err.to_string().contains("cannot mix"));
}
