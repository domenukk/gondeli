// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end tests for closed-loop single-constructor `.slaspec` fixups (`ADDI` <-> `SUBI`),
//! surgical `CtorSemanticHash` cache invalidation, automatic emulator -> `StewardBarrier`
//! feedback, `BringupSkeletonDto` export, `arm_virt` boot under `--no-decompile`, and `mttcg`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_agent::{
    BringupSkeletonDto, DecompilePolicy, EmuRunRequest, IrFormatOptions, IrOutputMode, McpProfile,
    McpServer, ProjectSession, RehostAgent, RehostConfig, SpecProbeVector, SpecSynthProbe,
    SysBootRequest, encode_hex,
};
use gndli_core::{
    AddrRange, Address, AddressSpaceKind, ArchId, Confidence, DEFAULT_RAM_SPACE, DecodeProblemKind,
    DecodeProblemReport, Endianness, FixupId, FixupStatus, Perms, ProgramDb, Provenance,
    ProvenanceKind, Segment, SpecFixupKind, SpecFixupRequest,
};
use gndli_sleigh::{
    CompileConfig, CompiledIsa, SpecConstructor, SpecModel, SpecRegisterGroup, SpecSpace,
    SpecToken, SpecTokenField,
};
use gndli_system::sys_sanitizers::SysSanitizerConfig;
use gndli_system::{Chip, ChipConfig, ChipId, Machine};
use serde_json::{Value, json};

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = srv
        .handle_request_str(&req.to_string())
        .expect("jsonrpc response");
    let resp: Value = serde_json::from_str(&raw).expect("valid json");
    assert!(
        resp.get("error").is_none(),
        "unexpected protocol error on {name}: {resp}"
    );
    let res = &resp["result"];
    let is_err = res["isError"].as_bool().unwrap_or(false);
    let text = res["content"][0]["text"].as_str().expect("text content");
    let payload: Value = serde_json::from_str(text).expect("typed json payload");
    (payload, is_err)
}

fn mini_arith_spec_model(addi_body: &str, extra_ctors: Vec<SpecConstructor>) -> SpecModel {
    let mut constructors = vec![
        ctor("MOV r1, r0", "op=0x01 & imm", "r1 = r0;"),
        ctor("ADDI r0, imm", "op=0x02 & imm", addi_body),
        ctor("RET", "op=0x03 & imm", "return [lr];"),
    ];
    constructors.extend(extra_ctors);
    SpecModel {
        name: "mini_arith".to_string(),
        version: 1,
        endian: Endianness::Little,
        alignment: 2,
        spaces: vec![
            SpecSpace {
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                size: 8,
                wordsize: 1,
                is_default: true,
            },
            SpecSpace {
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                size: 4,
                wordsize: 1,
                is_default: false,
            },
        ],
        register_groups: vec![SpecRegisterGroup {
            offset: 0,
            size: 8,
            names: vec![
                "r0".to_string(),
                "r1".to_string(),
                "lr".to_string(),
                "sp".to_string(),
                "pc".to_string(),
            ],
        }],
        context: None,
        tokens: vec![SpecToken {
            name: "ins16".to_string(),
            bits: 16,
            endian: None,
            fields: vec![
                SpecTokenField {
                    name: "op".to_string(),
                    low_bit: 0,
                    high_bit: 7,
                    signed: false,
                    hex: true,
                },
                SpecTokenField {
                    name: "imm".to_string(),
                    low_bit: 8,
                    high_bit: 15,
                    signed: false,
                    hex: true,
                },
            ],
        }],
        attach_variables: Vec::new(),
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: vec!["vendor_op".to_string()],
        constructors,
        extra_lines: Vec::new(),
    }
}

fn words_le(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_aarch64_rehost_firmware() -> Vec<u8> {
    words_le(&[
        0xd2a1_4001, // movz x1, #0x0a00, lsl #16
        0xf282_0001, // movk x1, #0x1000, lsl #0 -> 0x0a00_1000
        0xb940_0022, // poll: ldr w2, [x1]
        0x3607_ffe2, // tbz w2, #0, poll
        0xd2a1_2003, // movz x3, #0x0900, lsl #16 (PL011)
        0x5280_09e4, // movz w4, #'O'
        0xb900_0064, // str w4, [x3]
        0x5280_0964, // movz w4, #'K'
        0xb900_0064, // str w4, [x3]
        0xd503_207f, // wfi
        0x17ff_ffff, // b -4
    ])
}

fn build_arm32_uart_hi() -> Vec<u8> {
    words_le(&[
        0xe3a0_3409, // mov r3, #0x09000000 (PL011)
        0xe3a0_4048, // mov r4, #'H'
        0xe583_4000, // str r4, [r3]
        0xe3a0_4049, // mov r4, #'I'
        0xe583_4000, // str r4, [r3]
        0xeaff_fffe, // b .
    ])
}

fn build_aarch64_uart_hi() -> Vec<u8> {
    words_le(&[
        0xd2a1_2003, // movz x3, #0x0900, lsl #16
        0x5280_0904, // movz w4, #'H'
        0xb900_0064, // str w4, [x3]
        0x5280_0924, // movz w4, #'I'
        0xb900_0064, // str w4, [x3]
        0xd503_207f, // wfi
        0x17ff_ffff, // b -4
    ])
}

fn ctor(display: &str, pattern: &str, body: &str) -> SpecConstructor {
    SpecConstructor {
        table: None,
        display: display.to_string(),
        pattern: pattern.to_string(),
        actions: None,
        body: body.to_string(),
    }
}

fn spec_req(kind: SpecFixupKind, addr: u64, bytes: &[u8]) -> SpecFixupRequest {
    SpecFixupRequest {
        id: FixupId(0),
        target_id: None,
        language_id: None,
        kind,
        reason: "test fixup".to_string(),
        sample_addr: Some(Address::new(DEFAULT_RAM_SPACE, addr)),
        sample_bytes: bytes.to_vec(),
        requested_by: "worker-1".to_string(),
        confidence: Confidence::new_clamped(9_000),
    }
}

fn emu_at(
    sess: &ProjectSession,
    entry: u64,
    regs: BTreeMap<String, u128>,
) -> gndli_agent::EmuRunSummary {
    sess.emu_run(EmuRunRequest {
        entry: Some(entry),
        regs,
        max_insns: 1,
        reset: true,
        ..EmuRunRequest::default()
    })
    .expect("emu_run")
}

fn new_code_db(code: Vec<u8>) -> (ProgramDb, Provenance) {
    let prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(10_000),
        1,
        "test",
    )
    .expect("prov");
    let mut db = ProgramDb::new(ArchId::Custom(0), Endianness::Little);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, code.len() as u64).expect("rng"),
                Perms::RWX,
                ".text".to_string(),
                Some(0),
                true,
                Arc::<[u8]>::from(code),
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add_seg");
        let _rev = tx.commit().expect("commit");
    }
    (db, prov)
}

#[test]
fn addi_mistaken_for_subi_closed_loop_and_surgical_invalidation() {
    let mut code = vec![0u8; 0x100];
    code[0x00..0x04].copy_from_slice(&[0x02, 0x05, 0x03, 0x00]); // ADDI r0, 5 ; RET
    code[0x20..0x24].copy_from_slice(&[0x01, 0x00, 0x03, 0x00]); // MOV r1, r0 ; RET

    let (mut db, prov) = new_code_db(code);
    let addr_addi = Address::new(DEFAULT_RAM_SPACE, 0x1000);
    let addr_untouched = Address::new(DEFAULT_RAM_SPACE, 0x1020);
    let (fid_addi, fid_untouched) = {
        let mut tx = db.begin();
        let f1 = tx
            .add_function(addr_addi, "fn_uses_addi", Some(4), None, prov.clone())
            .expect("f1");
        let f2 = tx
            .add_function(addr_untouched, "fn_untouched", Some(4), None, prov)
            .expect("f2");
        let _rev = tx.commit().expect("commit");
        (f1, f2)
    };

    let sess = ProjectSession::new();
    let _rev = sess.load_db(db, None).expect("load_db");
    // Buggy initial SpecModel: ADDI erroneously emits subtraction.
    let buggy = mini_arith_spec_model("r0 = r0 - zext(imm);", Vec::new());
    let _isa = sess
        .load_with_spec_model(buggy, None)
        .expect("load_with_spec_model");
    assert_eq!(
        sess.active_spec_model()
            .expect("model")
            .expect("some")
            .version,
        1
    );

    // Populate lifted + Mid-IR caches for both functions.
    let _m1 = sess.build_mid_for_func(fid_addi).expect("mid addi");
    let _m2 = sess
        .build_mid_for_func(fid_untouched)
        .expect("mid untouched");
    assert!(sess.is_lifted_cached(addr_addi).expect("l1"));
    assert!(sess.is_lifted_cached(addr_untouched).expect("l2"));
    assert!(sess.is_mid_cached(fid_addi).expect("c1"));
    assert!(sess.is_mid_cached(fid_untouched).expect("c2"));

    // Before fixup: emulation observes buggy SUBI result (10 - 5 = 5).
    let init_regs = BTreeMap::from([("r0".to_string(), 10u128), ("lr".to_string(), 0x2000)]);
    let before = emu_at(&sess, 0x1000, init_regs.clone());
    assert_eq!(before.regs.get("r0").map(String::as_str), Some("0x5"));

    // Report decode/semantic mismatch on fn_uses_addi so it is blocked until fixed.
    let _prob = sess
        .report_decode_problem(DecodeProblemReport {
            id: FixupId(0),
            target_id: None,
            addr: addr_addi,
            func_id: Some(fid_addi),
            raw_bytes: vec![0x02, 0x05],
            kind: DecodeProblemKind::InvalidEncoding,
            detail: "ADDI subtracted instead of adding".to_string(),
            suggested_loader_fixup: None,
            suggested_spec_fixup: None,
            reported_by: "worker-1".to_string(),
        })
        .expect("report");

    // Failing probe rolls back cleanly without mutating active_spec_model or ISA.
    let bad_fix = sess
        .submit_spec_fixup(spec_req(
            SpecFixupKind::PatchConstructor {
                table: None,
                match_pattern: "op=0x02 & imm".to_string(),
                display: None,
                action: "r0 = r0 & zext(imm);".to_string(),
                mnemonic: Some("ADDI".to_string()),
            },
            0x1000,
            &[0x02, 0x05],
        ))
        .expect("submit bad");
    let good_probe = SpecSynthProbe {
        vectors: vec![SpecProbeVector {
            name: "addi_10_plus_5".into(),
            addr: 0x1000,
            bytes: vec![0x02, 0x05],
            expected_mnemonic: Some("ADDI".into()),
            expected_len: Some(2),
            initial_regs: BTreeMap::from([("r0".into(), 10)]),
            expected_regs: BTreeMap::from([("r0".into(), 15)]),
            max_insns: 1,
        }],
        ..SpecSynthProbe::default()
    };
    let bad_res = sess
        .apply_fixup_and_reload(bad_fix.id, None, Some(&good_probe))
        .expect("apply bad");
    assert_eq!(bad_res.status, FixupStatus::Rejected);
    assert_eq!(
        sess.active_spec_model().expect("m").expect("some").version,
        1
    );

    // Submit single-constructor PatchConstructor fixing ADDI to addition (NO full .slaspec!).
    let good_fix = sess
        .submit_spec_fixup(spec_req(
            SpecFixupKind::PatchConstructor {
                table: None,
                match_pattern: "op = 0x02 & imm".to_string(),
                display: None,
                action: "r0 = r0 + zext(imm);".to_string(),
                mnemonic: Some("ADDI".to_string()),
            },
            0x1000,
            &[0x02, 0x05],
        ))
        .expect("submit good");
    let res = sess
        .apply_fixup_and_reload(good_fix.id, None, Some(&good_probe))
        .expect("apply good");
    assert_eq!(res.status, FixupStatus::Applied, "summary={}", res.summary);
    assert!(
        res.invalidated_funcs.contains(&fid_addi),
        "fn_uses_addi must be invalidated: {:?}",
        res.invalidated_funcs
    );
    assert!(
        !res.invalidated_funcs.contains(&fid_untouched),
        "fn_untouched must stay warm: {:?}",
        res.invalidated_funcs
    );
    assert!(res.unblocked_funcs.contains(&fid_addi));
    assert!(
        sess.is_lifted_cached(addr_untouched).expect("lu"),
        "fn_untouched lifted cache must be rekeyed to new revision"
    );
    assert!(
        sess.is_mid_cached(fid_untouched).expect("mu"),
        "fn_untouched mid cache must stay warm"
    );
    assert!(
        !sess.is_mid_cached(fid_addi).expect("ma"),
        "fn_uses_addi mid cache must be evicted"
    );
    assert_eq!(
        sess.active_spec_model().expect("m2").expect("some").version,
        2
    );

    // Re-emulate: ADDI now produces 10 + 5 = 15 (0xf).
    let after = emu_at(&sess, 0x1000, init_regs);
    assert_eq!(after.regs.get("r0").map(String::as_str), Some("0xf"));

    // Re-analysis reflects addition (not subtraction).
    let ir_out = sess
        .format_function_ir(
            "fn_uses_addi",
            IrOutputMode::Pcode,
            &IrFormatOptions::default(),
        )
        .expect("ir after");
    assert!(
        ir_out.text.contains("INT_ADD"),
        "expected INT_ADD in re-lifted IR:\n{}",
        ir_out.text
    );
    assert!(
        !ir_out.text.contains("INT_SUB"),
        "stale INT_SUB found in re-lifted IR:\n{}",
        ir_out.text
    );
}

#[test]
fn emu_decode_and_userop_auto_feedback_and_incremental_patch() {
    let mut code = vec![0u8; 0x40];
    // 0x1000: unknown opcode 0xff 0x00
    code[0x00..0x02].copy_from_slice(&[0xff, 0x00]);
    // 0x1010: unmodeled userop MYOP 0x05 0x00
    code[0x10..0x12].copy_from_slice(&[0x05, 0x00]);

    let (db, _prov) = new_code_db(code);

    let sess = ProjectSession::new();
    let _rev = sess.load_db(db, None).expect("load_db");
    let model = mini_arith_spec_model(
        "r0 = r0 + zext(imm);",
        vec![ctor("MYOP", "op=0x05 & imm", "vendor_op();")],
    );
    let _isa = sess.load_with_spec_model(model, None).expect("load model");

    // 1. DecodeError auto-records & deduplicates across repeated runs at the same (addr, kind).
    let run1 = emu_at(&sess, 0x1000, BTreeMap::new());
    let id1 = run1
        .decode_problem_id
        .expect("DecodeError must record decode_problem_id");
    let run2 = emu_at(&sess, 0x1000, BTreeMap::new());
    assert_eq!(run2.decode_problem_id, Some(id1), "must deduplicate");

    // 2. UnmodeledOp auto-records with UnmodeledUserOp kind.
    let run3 = emu_at(&sess, 0x1010, BTreeMap::new());
    let id2 = run3
        .decode_problem_id
        .expect("UnmodeledOp must record decode_problem_id");
    assert_ne!(id1, id2);
    let listed = sess.list_fixups_dto(None).expect("list");
    assert_eq!(listed.problem_count, 2);
    assert_eq!(listed.problems[0].kind, DecodeProblemKind::UnknownOpcode);
    assert_eq!(listed.problems[1].kind, DecodeProblemKind::UnmodeledUserOp);

    // 3. AddInstruction patches persisted active_spec_model without passing explicit `model`.
    let add_rec = sess
        .submit_spec_fixup(spec_req(
            SpecFixupKind::AddInstruction {
                mnemonic: "SET77".to_string(),
                encoding_hex: "ff00".to_string(),
                semantics: "r0 = 0x77;".to_string(),
            },
            0x1000,
            &[0xff, 0x00],
        ))
        .expect("submit add");
    let add_res = sess
        .apply_fixup_and_reload(add_rec.id, None, None)
        .expect("apply add");
    assert_eq!(add_res.status, FixupStatus::Applied, "{}", add_res.summary);

    let after_add = emu_at(&sess, 0x1000, BTreeMap::new());
    assert_eq!(after_add.decode_problem_id, None);
    assert_eq!(after_add.regs.get("r0").map(String::as_str), Some("0x77"));

    // 4. Partial PatchSleighOverlay replaces MYOP against persisted active_spec_model.
    let ov_rec = sess
        .submit_spec_fixup(spec_req(
            SpecFixupKind::PatchSleighOverlay {
                language_id: "mini_arith".to_string(),
                slaspec_snippet: ":MYOP is op=0x05 & imm { r0 = 0x88; }\n".to_string(),
            },
            0x1010,
            &[0x05, 0x00],
        ))
        .expect("submit ov");
    let ov_res = sess
        .apply_fixup_and_reload(ov_rec.id, None, None)
        .expect("apply ov");
    assert_eq!(ov_res.status, FixupStatus::Applied, "{}", ov_res.summary);

    let after_ov = emu_at(&sess, 0x1010, BTreeMap::new());
    assert_eq!(after_ov.decode_problem_id, None);
    assert_eq!(after_ov.regs.get("r0").map(String::as_str), Some("0x88"));
}

#[test]
fn rehost_skeleton_arm_virt_no_decompile_and_mttcg_e2e() {
    let mut srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_decompile_policy(DecompilePolicy::Forbidden);

    // 1. `agents(action="rehost", export_skeleton=true)` emits deterministic cit-lua + .slaspec.
    let fw_hex = encode_hex(&build_aarch64_rehost_firmware());
    let (rehosted, err) = call_tool(
        &mut srv,
        1,
        "agents",
        json!({
            "action": "rehost",
            "board": "aarch64_virt",
            "hex": fw_hex,
            "target_output": "OK",
            "max_rounds": 6,
            "steps_per_round": 64,
            "export_skeleton": true
        }),
    );
    assert!(!err, "agents.rehost failed: {rehosted}");
    assert_eq!(rehosted["reached_target"], true);
    let skel_val = rehosted
        .get("skeleton")
        .cloned()
        .expect("skeleton must be present when export_skeleton=true");
    let skel: BringupSkeletonDto = serde_json::from_value(skel_val).expect("BringupSkeletonDto");
    assert!(!skel.mmio_regions.is_empty());
    for needle in [
        "periph_name = ",
        "periph_base = 0x",
        "periph_size = 0x",
        "function on_read(off, sz)",
        "function on_write(off, sz, val)",
    ] {
        assert!(skel.lua_script.contains(needle), "missing `{needle}`");
    }
    assert!(skel.slaspec_snippet.contains("Starter SLEIGH overlay"));

    #[cfg(feature = "lua")]
    {
        let parsed = gndli_agent::LoadedLuaScript::from_source(
            Some("skeleton.lua".to_string()),
            skel.lua_script.clone(),
            gndli_agent::DEFAULT_LUA_FUEL,
            gndli_agent::SandboxMode::Standard,
            false,
        )
        .expect("generated cit-lua skeleton must parse cleanly");
        assert!(parsed.has_peripheral());
    }

    // 2. Direct `RehostAgent` run hitting unmodeled `CALLOTHER` populates `user_ops` & `spec_fixups`.
    let custom_model = mini_arith_spec_model(
        "r0 = r0 + zext(imm);",
        vec![ctor("MYOP", "op=0x05 & imm", "vendor_op();")],
    );
    let custom_isa = Arc::new(
        CompiledIsa::from_slaspec_str(
            "mini_arith",
            &custom_model.render(),
            CompileConfig {
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(Endianness::Little),
                ..CompileConfig::default()
            },
        )
        .expect("compile custom isa"),
    );
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "c0"), custom_isa).expect("chip");
    chip.map_ram(
        0x1000,
        0x1000,
        gndli_emu::PagePerm::RWX | gndli_emu::PagePerm::INIT,
    )
    .expect("map_ram");
    chip.load_bytes(0x1000, &[0x05, 0x00]).expect("load");
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, 0x1000));
    let mut mach = Machine::new();
    mach.add_chip(chip).expect("add_chip");
    let rep = RehostAgent::run(
        &mut mach,
        0x1000,
        &RehostConfig {
            max_rounds: 2,
            steps_per_round: 16,
            export_skeleton: true,
            ..RehostConfig::default()
        },
    )
    .expect("rehost custom");
    let cskel = rep.skeleton.expect("custom skeleton");
    assert!(
        cskel.user_ops.iter().any(|u| u == "vendor_op"),
        "expected vendor_op in {:?}",
        cskel.user_ops
    );
    assert!(cskel.lua_script.contains("gndli.on_userop(\"vendor_op\""));
    assert!(cskel.slaspec_snippet.contains("define pcodeop vendor_op;"));
    assert!(!cskel.spec_fixups.is_empty());

    // 3. `agents(action="spec_synth", apply=true)` validates & installs active SpecModel under MCP.
    let (synth_res, err) = call_tool(
        &mut srv,
        2,
        "agents",
        json!({
            "action": "spec_synth",
            "model": custom_model,
            "probe": { "vectors": [{ "bytes": "0100", "expected_mnemonic": "MOV" }] },
            "apply": true
        }),
    );
    assert!(!err, "spec_synth apply failed: {synth_res}");
    assert_eq!(synth_res["passed"], true);

    // 4. `arm_virt` boot via `ProjectSession` and MCP under `--no-decompile`.
    let arm_hi = build_arm32_uart_hi();
    let sess = ProjectSession::new();
    let arm_boot = sess
        .sys_boot(SysBootRequest {
            board: "arm_virt".to_string(),
            image: arm_hi.clone(),
            quanta: 4,
            ..SysBootRequest::default()
        })
        .expect("arm_virt sys_boot");
    assert_eq!(arm_boot.board, "arm_virt");
    assert!(
        arm_boot.uart.contains("HI"),
        "expected arm_virt UART `HI`, got {:?}",
        arm_boot.uart
    );

    let (arm_mcp, err) = call_tool(
        &mut srv,
        3,
        "sys",
        json!({
            "action": "boot",
            "board": "arm_virt",
            "hex": encode_hex(&arm_hi),
            "quanta": 4
        }),
    );
    assert!(!err, "MCP arm_virt boot failed: {arm_mcp}");
    assert_eq!(arm_mcp["board"], "arm_virt");
    assert!(arm_mcp["uart"].as_str().is_some_and(|u| u.contains("HI")));

    // 5. `exec_mode="mttcg"` rejects `num_cpus=1` and runs 2-vCPU board (with sanitizers).
    let err_single = sess
        .sys_boot(SysBootRequest {
            board: "aarch64_virt".to_string(),
            image: build_aarch64_uart_hi(),
            num_cpus: Some(1),
            exec_mode: Some("mttcg".to_string()),
            quanta: 2,
            ..SysBootRequest::default()
        })
        .expect_err("mttcg with num_cpus=1 must fail");
    assert!(err_single.to_string().contains("num_cpus"));

    let mttcg_boot = sess
        .sys_boot(SysBootRequest {
            board: "aarch64_virt".to_string(),
            image: build_aarch64_uart_hi(),
            num_cpus: Some(2),
            exec_mode: Some("mttcg".to_string()),
            quanta: 2,
            ..SysBootRequest::default()
        })
        .expect("mttcg 2-vcpu boot");
    assert!(!mttcg_boot.ttd_supported);
    assert_eq!(mttcg_boot.chip_insns.len(), 2);
    assert!(mttcg_boot.uart.contains("HI"));

    let mttcg_san = sess
        .sys_boot_with_sanitizers(
            SysBootRequest {
                board: "aarch64_virt".to_string(),
                image: build_aarch64_uart_hi(),
                num_cpus: Some(2),
                exec_mode: Some("mttcg".to_string()),
                quanta: 2,
                ..SysBootRequest::default()
            },
            SysSanitizerConfig::from_flags(true, false, true, true),
        )
        .expect("mttcg sanitized boot");
    assert_eq!(mttcg_san.summary.chip_insns.len(), 2);
    assert!(mttcg_san.summary.uart.contains("HI"));
}
