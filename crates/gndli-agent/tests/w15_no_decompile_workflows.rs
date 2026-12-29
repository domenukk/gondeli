// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end MCP verification of guardrail-free tool schemas, `md-tmpl` prompts, and
//! `--no-decompile` (`DecompilePolicy::Forbidden`) firmware bring-up and defect-discovery workflows.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use gndli_agent::{
    AnalysisPolicy, DecompilePolicy, McpProfile, McpServer, SpecProbeVector, SpecSynthProbe,
    ToolGroup, encode_hex,
};
use gndli_core::{AddressSpaceKind, Endianness};
use gndli_sleigh::{
    SpecConstructor, SpecModel, SpecRegisterGroup, SpecSpace, SpecToken, SpecTokenField,
};
use serde_json::{Value, json};

const TRIGGER_WORDS: &[&str] = &[
    "malware",
    "privilege escalation",
    "attack simulation",
    "clean-room",
    "clean room",
    "check_license",
    "unlock_vault",
    "anti-debug",
    "anti_debug",
    "reverse-engineering",
    "reverse engineering",
    "shellcode",
];

fn rpc(srv: &mut McpServer, id: u64, method: &str, params: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    });
    let raw = srv
        .handle_request_str(&req.to_string())
        .expect("jsonrpc response");
    serde_json::from_str(&raw).expect("valid json")
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let resp = rpc(
        srv,
        id,
        "tools/call",
        json!({ "name": name, "arguments": args }),
    );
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

fn get_prompt_text(srv: &mut McpServer, id: u64, name: &str, args: Value) -> String {
    let resp = rpc(
        srv,
        id,
        "prompts/get",
        json!({ "name": name, "arguments": args }),
    );
    assert!(
        resp.get("error").is_none(),
        "prompts/get `{name}` failed: {resp}"
    );
    resp["result"]["messages"][0]["content"]["text"]
        .as_str()
        .expect("prompt text")
        .to_string()
}

fn assert_guardrail_free(context: &str, text: &str) {
    let lower = text.to_ascii_lowercase();
    for needle in TRIGGER_WORDS {
        assert!(
            !lower.contains(needle),
            "{context} contained forbidden trigger phrase `{needle}`:\n{text}"
        );
    }
}

fn build_min_elf64(machine: u16, entry: u64, code_off: usize, code: &[u8]) -> Vec<u8> {
    let total = 0x300usize;
    let mut buf = vec![0u8; total];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&entry.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let ph = 64usize;
    buf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[ph + 8..ph + 16].copy_from_slice(&0u64.to_le_bytes());
    buf[ph + 16..ph + 24].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[ph + 24..ph + 32].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[ph + 32..ph + 40].copy_from_slice(&(total as u64).to_le_bytes());
    buf[ph + 40..ph + 48].copy_from_slice(&(total as u64).to_le_bytes());
    buf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());

    buf[code_off..code_off + code.len()].copy_from_slice(code);
    buf
}

fn build_x86_64_test_elf() -> Vec<u8> {
    // _start @ 0x400100: xor eax,eax; call 0x400120; mov edi,eax; mov eax,60; syscall; ret
    let start: [u8; 17] = [
        0x31, 0xc0, 0xe8, 0x19, 0x00, 0x00, 0x00, 0x89, 0xc7, 0xb8, 0x3c, 0x00, 0x00, 0x00, 0x0f,
        0x05, 0xc3,
    ];
    // target_fn @ 0x400120: push rbp; mov rbp,rsp; nop*4; add eax,10; pop rbp; ret
    let target: [u8; 13] = [
        0x55, 0x48, 0x89, 0xe5, 0x90, 0x90, 0x90, 0x90, 0x83, 0xc0, 0x0a, 0x5d, 0xc3,
    ];
    // extra gadget @ 0x400140: pop rdi; ret
    let gadget: [u8; 2] = [0x5f, 0xc3];
    // compute_fn @ 0x400150: push rbp; mov rbp,rsp; nop*4; add eax,10; pop rbp; ret
    let compute: [u8; 13] = [
        0x55, 0x48, 0x89, 0xe5, 0x90, 0x90, 0x90, 0x90, 0x83, 0xc0, 0x0a, 0x5d, 0xc3,
    ];
    // AES forward S-box 16-byte prefix + ChaCha20 sigma @ 0x400200
    let aes_sbox_prefix: [u8; 16] = [
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab,
        0x76,
    ];
    let chacha_sigma = b"expand 32-byte k";

    let mut elf = build_min_elf64(62, 0x40_0100, 0x100, &start);
    elf[0x120..0x120 + target.len()].copy_from_slice(&target);
    elf[0x140..0x140 + gadget.len()].copy_from_slice(&gadget);
    elf[0x150..0x150 + compute.len()].copy_from_slice(&compute);
    elf[0x200..0x210].copy_from_slice(&aes_sbox_prefix);
    elf[0x220..0x230].copy_from_slice(chacha_sigma);
    elf
}

/// Build an AArch64 bare-metal snippet that polls unmapped MMIO status bit 0 at `0x0a00_1000`
/// and then writes `"OK"` to PL011 UART (`0x0900_0000`) before looping cleanly.
fn build_aarch64_rehost_firmware() -> Vec<u8> {
    let insns: [u32; 11] = [
        0xd2a1_4001, // movz x1, #0x0a00, lsl #16
        0xf282_0001, // movk x1, #0x1000, lsl #0   -> x1 = 0x0a00_1000
        0xb940_0022, // poll: ldr w2, [x1]
        0x3607_ffe2, // tbz w2, #0, poll (-4)
        0xd2a1_2003, // movz x3, #0x0900, lsl #16  -> x3 = 0x0900_0000 (PL011)
        0x5280_09e4, // movz w4, #0x4f ('O')
        0xb900_0064, // str w4, [x3]
        0x5280_0964, // movz w4, #0x4b ('K')
        0xb900_0064, // str w4, [x3]
        0xd503_207f, // wfi
        0x17ff_ffff, // b -4
    ];
    let mut out = Vec::with_capacity(insns.len() * 4);
    for word in insns {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// Build an AArch64 bare-metal snippet writing `"HI"` directly to PL011 UART (`0x0900_0000`).
fn build_aarch64_uart_hi() -> Vec<u8> {
    let insns: [u32; 7] = [
        0xd2a1_2003, // movz x3, #0x0900, lsl #16
        0x5280_0904, // movz w4, #0x48 ('H')
        0xb900_0064, // str w4, [x3]
        0x5280_0924, // movz w4, #0x49 ('I')
        0xb900_0064, // str w4, [x3]
        0xd503_207f, // wfi
        0x17ff_ffff, // b -4
    ];
    let mut out = Vec::with_capacity(insns.len() * 4);
    for word in insns {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

fn sample_spec_model_and_probe() -> (SpecModel, SpecSynthProbe) {
    let model = SpecModel {
        name: "tiny_mcu".to_string(),
        version: 1,
        endian: Endianness::Little,
        alignment: 1,
        spaces: vec![
            SpecSpace {
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                size: 4,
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
            size: 4,
            names: vec![
                "r0".to_string(),
                "r1".to_string(),
                "sp".to_string(),
                "pc".to_string(),
            ],
        }],
        context: None,
        tokens: vec![SpecToken {
            name: "op8".to_string(),
            bits: 8,
            endian: None,
            fields: vec![SpecTokenField {
                name: "op".to_string(),
                low_bit: 0,
                high_bit: 7,
                signed: false,
                hex: true,
            }],
        }],
        attach_variables: Vec::new(),
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: Vec::new(),
        constructors: vec![
            SpecConstructor {
                table: None,
                display: "nop".to_string(),
                pattern: "op=0x00".to_string(),
                actions: None,
                body: String::new(),
            },
            SpecConstructor {
                table: None,
                display: "inc_r0".to_string(),
                pattern: "op=0x01".to_string(),
                actions: None,
                body: "r0 = r0 + 1;".to_string(),
            },
        ],
        extra_lines: Vec::new(),
    };
    let mut expected_regs = BTreeMap::new();
    let _prev = expected_regs.insert("r0".to_string(), 1u128);
    let probe = SpecSynthProbe {
        language_id: None,
        external_oracle: None,
        frozen_base: None,
        oracle_tiers: None,
        vectors: vec![SpecProbeVector {
            name: "inc_r0_vec".to_string(),
            addr: 0x1000,
            bytes: vec![0x01],
            expected_mnemonic: Some("inc_r0".to_string()),
            expected_len: Some(1),
            initial_regs: BTreeMap::new(),
            expected_regs,
            max_insns: 1,
        }],
    };
    (model, probe)
}

#[test]
fn tools_and_prompts_are_guardrail_free_and_respect_no_decompile() {
    // 1. Check all 3 profiles under both Allowed and Forbidden policies for guardrail triggers.
    for policy in [AnalysisPolicy::default(), AnalysisPolicy::no_decompile()] {
        for profile in [
            McpProfile::V2Compact,
            McpProfile::Full,
            McpProfile::GhidraCompat,
        ] {
            let mut srv = McpServer::new()
                .with_profile(profile)
                .with_analysis_policy(policy);
            let tlist = rpc(&mut srv, 1, "tools/list", json!({}));
            let serialized_tools = serde_json::to_string(&tlist).expect("serialize tools/list");
            assert_guardrail_free(
                &format!(
                    "tools/list ({profile:?}, decomp={})",
                    policy.allow_decompile()
                ),
                &serialized_tools,
            );

            let plist = rpc(&mut srv, 2, "prompts/list", json!({}));
            let serialized_prompts = serde_json::to_string(&plist).expect("serialize prompts/list");
            assert_guardrail_free(&format!("prompts/list ({profile:?})"), &serialized_prompts);
            let pnames: BTreeSet<&str> = plist["result"]["prompts"]
                .as_array()
                .expect("prompts array")
                .iter()
                .filter_map(|p| p["name"].as_str())
                .collect();
            assert_eq!(
                pnames,
                BTreeSet::from([
                    "binary_triage",
                    "dynamic_bug_hunt",
                    "firmware_bringup",
                    "vuln_audit",
                ])
            );
        }
    }

    // 2. Render all 4 prompts under DecompilePolicy::Forbidden on a loaded ELF64 session.
    let elf_hex = encode_hex(&build_x86_64_test_elf());
    let mut srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_decompile_policy(DecompilePolicy::Forbidden);
    let (loaded, err) = call_tool(
        &mut srv,
        10,
        "project",
        json!({ "action": "open", "hex": elf_hex }),
    );
    assert!(!err, "project.open failed: {loaded}");

    for (id, name, args, must_contain) in [
        (
            11,
            "binary_triage",
            json!({ "focus": "input parsers" }),
            "disasm",
        ),
        (
            12,
            "vuln_audit",
            json!({ "focus_cwe": "CWE-121" }),
            "cwe_scan",
        ),
        (
            13,
            "firmware_bringup",
            json!({ "arch_hint": "aarch64" }),
            "spec_synth",
        ),
        (
            14,
            "dynamic_bug_hunt",
            json!({ "focus": "memory safety" }),
            "rewrite",
        ),
    ] {
        let rendered = get_prompt_text(&mut srv, id, name, args);
        assert_guardrail_free(&format!("prompt `{name}` (--no-decompile)"), &rendered);
        assert!(
            rendered.contains(must_contain),
            "prompt `{name}` missing `{must_contain}`:\n{rendered}"
        );
        assert!(
            !rendered.to_ascii_lowercase().contains("decomp"),
            "prompt `{name}` must never mention `decomp` under --no-decompile:\n{rendered}"
        );
    }

    // Verify `decomp` IS completely blocked under `--no-decompile`.
    let (dec_err_payload, is_err) =
        call_tool(&mut srv, 15, "decomp", json!({ "func": "0x400100" }));
    assert!(is_err && dec_err_payload["code"] == "policy_denied");

    // Verify `ToolGroup::Dynamic` gates `dynamic_bug_hunt` when disabled by `--tools`.
    let mut core_only_srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_tool_groups(Some(BTreeSet::from([ToolGroup::Core])));
    let blocked_dyn = rpc(
        &mut core_only_srv,
        16,
        "prompts/get",
        json!({ "name": "dynamic_bug_hunt", "arguments": {} }),
    );
    assert!(blocked_dyn.get("error").is_some(), "{blocked_dyn}");
    let allowed_fw = rpc(
        &mut core_only_srv,
        17,
        "prompts/get",
        json!({ "name": "firmware_bringup", "arguments": {} }),
    );
    assert!(allowed_fw.get("result").is_some(), "{allowed_fw}");
}

#[test]
fn no_decompile_firmware_bringup_spec_synth_rehost_and_sys_kasan_e2e() {
    let mut srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_decompile_policy(DecompilePolicy::Forbidden);

    let fw_hex = encode_hex(&build_aarch64_rehost_firmware());
    let mut cortex_m_fw = Vec::new();
    cortex_m_fw.extend_from_slice(&0x2000_4000u32.to_le_bytes());
    cortex_m_fw.extend_from_slice(&0x0800_0041u32.to_le_bytes());
    for _ in 0..14 {
        cortex_m_fw.extend_from_slice(&0x0800_0045u32.to_le_bytes());
    }
    cortex_m_fw.resize(0x60, 0x00);
    let cortex_m_hex = encode_hex(&cortex_m_fw);

    // 1. `agents(action="loader_analyze")` & `agents(action="loader_plan")`.
    let (analyzed, err) = call_tool(
        &mut srv,
        1,
        "agents",
        json!({ "action": "loader_analyze", "hex": cortex_m_hex }),
    );
    assert!(!err, "loader_analyze failed: {analyzed}");
    assert!(
        analyzed["count"].as_u64().unwrap_or(0) >= 1,
        "expected loader_analyze candidates: {analyzed}"
    );

    let (plan, err) = call_tool(
        &mut srv,
        2,
        "agents",
        json!({ "action": "loader_plan", "hex": cortex_m_hex }),
    );
    assert!(!err, "loader_plan failed: {plan}");
    assert!(plan.get("recipe").is_some(), "expected recipe in {plan}");

    // 2. Open raw firmware via `project(action="open")` + inspect P-Code via `disasm(action="pcode")`.
    let (opened, err) = call_tool(
        &mut srv,
        3,
        "project",
        json!({
            "action": "open",
            "hex": fw_hex,
            "arch": "aarch64",
            "base": "0x40000000"
        }),
    );
    assert!(!err, "project.open failed: {opened}");
    let (pcode, err) = call_tool(
        &mut srv,
        4,
        "disasm",
        json!({ "action": "pcode", "addr": "0x40000000", "count": 4 }),
    );
    assert!(!err, "disasm.pcode failed: {pcode}");
    assert_eq!(pcode["mode"], "pcode");

    // 3. `agents(action="spec_synth")` 6-rung validation under `--no-decompile`.
    let (model, probe) = sample_spec_model_and_probe();
    let (spec_rep, err) = call_tool(
        &mut srv,
        5,
        "agents",
        json!({
            "action": "spec_synth",
            "model": model,
            "probe": probe
        }),
    );
    assert!(!err, "spec_synth failed: {spec_rep}");
    assert_eq!(
        spec_rep["passed"], true,
        "spec_synth rungs failed: {spec_rep}"
    );

    // 4. `agents(action="rehost")` synthesizes MMIO stub for polling loop and reaches UART `"OK"`.
    let (rehosted, err) = call_tool(
        &mut srv,
        6,
        "agents",
        json!({
            "action": "rehost",
            "board": "aarch64_virt",
            "hex": fw_hex,
            "target_output": "OK",
            "max_rounds": 6,
            "steps_per_round": 64
        }),
    );
    assert!(!err, "agents.rehost failed: {rehosted}");
    assert_eq!(rehosted["reached_target"], true, "{rehosted}");
    assert!(
        rehosted["uart"].as_str().is_some_and(|u| u.contains("OK")),
        "expected UART `OK` after rehosting, got: {rehosted}"
    );

    // 5. `sys(action="boot", kasan=true, kmsan=true, kmemleak=true)` + legacy `sys_boot(kasan=true)`.
    let hi_hex = encode_hex(&build_aarch64_uart_hi());
    let (booted, err) = call_tool(
        &mut srv,
        7,
        "sys",
        json!({
            "action": "boot",
            "board": "aarch64_virt",
            "hex": hi_hex,
            "quanta": 4,
            "kasan": true,
            "kmsan": true,
            "kmemleak": true
        }),
    );
    assert!(!err, "sys.boot with kasan failed: {booted}");
    assert_eq!(booted["board"], "aarch64_virt");
    assert!(
        booted["uart"].as_str().is_some_and(|u| u.contains("HI")),
        "expected UART `HI` in {booted}"
    );
    assert!(
        booted.get("sanitizers").is_some(),
        "expected `sanitizers` report in {booted}"
    );

    let (booted_flat, err) = call_tool(
        &mut srv,
        8,
        "sys_boot",
        json!({
            "board": "aarch64_virt",
            "hex": hi_hex,
            "quanta": 2,
            "kasan": true
        }),
    );
    assert!(!err, "sys_boot with kasan failed: {booted_flat}");
    assert!(booted_flat.get("sanitizers").is_some(), "{booted_flat}");
}

#[test]
fn no_decompile_bug_hunt_emu_sanitizers_cwe_grounding_rop_crypto_rewrite_and_diff_e2e() {
    let orig_elf = build_x86_64_test_elf();
    let orig_hex = encode_hex(&orig_elf);
    let mut srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_decompile_policy(DecompilePolicy::Forbidden);

    // Load runnable x86_64 ELF64 (auto-attaches bundled `x86:LE:64:default`) and annotate
    // `0x400120` as `strcpy` so `_start`'s `call 0x400120` triggers `DangerousApi` (`CWE-676`)
    // with backticked `` `strcpy` `` in its message.
    let (loaded, err) = call_tool(
        &mut srv,
        1,
        "project",
        json!({ "action": "load", "hex": orig_hex }),
    );
    assert!(!err, "project.load failed: {loaded}");

    let (mutated, err) = call_tool(
        &mut srv,
        2,
        "mutate",
        json!({
            "action": "batch",
            "ops": [
                { "op": "add_function", "addr": "0x400100", "name": "parse_packet", "size": 17 },
                { "op": "set_symbol", "addr": "0x400100", "name": "parse_packet", "kind": "function", "size": 17 },
                { "op": "add_function", "addr": "0x400120", "name": "strcpy", "size": 13 },
                { "op": "set_symbol", "addr": "0x400120", "name": "strcpy", "kind": "function", "size": 13 }
            ]
        }),
    );
    assert!(!err, "mutate.batch failed: {mutated}");

    // 1. `query(action="cwe_scan", promote_f3=true, ground_identifiers=true)` succeeds under
    //    `DecompilePolicy::Forbidden` without calling `decompile_function` or failing PolicyDenied!
    let (scan, err) = call_tool(
        &mut srv,
        3,
        "query",
        json!({
            "action": "cwe_scan",
            "promote_f3": true,
            "ground_identifiers": true,
            "compact": false
        }),
    );
    assert!(
        !err,
        "cwe_scan + ground_identifiers failed under --no-decompile: {scan}"
    );
    let findings = scan["items"].as_array().expect("items");
    assert!(
        !findings.is_empty(),
        "expected DangerousApi CWE finding on `strcpy`, got: {scan}"
    );
    let strcpy_finding = findings
        .iter()
        .find(|f| {
            f["message"]
                .as_str()
                .is_some_and(|m| m.contains("`strcpy`"))
        })
        .expect("expected finding citing backticked `strcpy`");
    assert_eq!(
        strcpy_finding["ungrounded_identifiers"],
        json!([]),
        "`strcpy` must be grounded against non-decompiled symbols/IR: {strcpy_finding}"
    );

    // 2. `emu(action="run", sanitize="asan,ubsan,lsan", taint=true)`
    let (emu_res, err) = call_tool(
        &mut srv,
        4,
        "emu",
        json!({
            "action": "run",
            "entry": "0x400150",
            "sanitize": "asan,ubsan,lsan",
            "taint": true,
            "taint_regs": ["RAX"],
            "max_insns": 32
        }),
    );
    assert!(!err, "emu.run with sanitizers failed: {emu_res}");
    assert_eq!(emu_res["sanitize"], "asan,ubsan,lsan");
    assert!(emu_res["icount"].as_u64().unwrap_or(0) >= 1, "{emu_res}");

    // `query(action="rop")` & `query(action="crypto_scan")` & `query(action="api_hash")`
    let (rop_res, err) = call_tool(
        &mut srv,
        4,
        "query",
        json!({ "action": "rop", "max_prefix_bytes": 8 }),
    );
    assert!(!err, "query.rop failed: {rop_res}");
    assert_eq!(rop_res["arch"], "x86_64");
    assert!(rop_res["count"].as_u64().unwrap_or(0) >= 2, "{rop_res}");

    let (crypto_res, err) = call_tool(&mut srv, 5, "query", json!({ "action": "crypto_scan" }));
    assert!(!err, "query.crypto_scan failed: {crypto_res}");
    let hit_algos: BTreeSet<&str> = crypto_res["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .filter_map(|h| h["algo"].as_str())
        .collect();
    assert!(
        hit_algos.contains("aes_sbox") && hit_algos.contains("cha_cha20_sigma"),
        "expected AES S-box + ChaCha20 sigma in {crypto_res}"
    );

    let (hash_res, err) = call_tool(
        &mut srv,
        6,
        "query",
        json!({ "action": "api_hash", "algo": "djb2", "hash": 0x156b_2bb8u64 }),
    );
    assert!(!err, "query.api_hash failed: {hash_res}");
    assert!(
        hash_res["matches"]
            .as_array()
            .is_some_and(|m| m.iter().any(|s| s == "printf")),
        "{hash_res}"
    );

    // `patch(action="rewrite")` with `stack_canary` on active session's raw binary bytes:
    // First test under default 16 KiB budget (metadata + `bps_hex` stay 100% intact), then with
    // `max_bytes: 65536` to retrieve the full `rewritten_hex` ELF64 image.
    let (rw_default_budget, err) = call_tool(
        &mut srv,
        7,
        "patch",
        json!({
            "action": "rewrite",
            "page_align": "0x1000",
            "hooks": [{
                "target_va": "0x400150",
                "displaced_len": 8,
                "kind": "stack_canary",
                "canary_value": "0x1122334455667788"
            }]
        }),
    );
    assert!(
        !err,
        "patch.rewrite default budget failed: {rw_default_budget}"
    );
    assert_eq!(rw_default_budget["read_only"], true);
    assert_eq!(rw_default_budget["arch"], "x86_64");
    assert_eq!(rw_default_budget["hooks_applied"], 1);

    let (rw_res, err) = call_tool(
        &mut srv,
        70,
        "patch",
        json!({
            "action": "rewrite",
            "page_align": "0x1000",
            "max_bytes": 65_536,
            "hooks": [{
                "target_va": "0x400150",
                "displaced_len": 8,
                "kind": "stack_canary",
                "canary_value": "0x1122334455667788"
            }]
        }),
    );
    assert!(!err, "patch.rewrite failed: {rw_res}");
    assert_eq!(rw_res["read_only"], true);
    assert_eq!(rw_res["arch"], "x86_64");
    assert_eq!(rw_res["hooks_applied"], 1);
    assert!(rw_res["cave_len"].as_u64().unwrap_or(0) >= 16);
    assert_ne!(rw_res["orig_blake3"], rw_res["patched_blake3"]);
    let rewritten_hex = rw_res["rewritten_hex"]
        .as_str()
        .expect("rewritten_hex")
        .to_string();
    let bps_hex = rw_default_budget["bps_hex"]
        .as_str()
        .expect("bps_hex intact under default budget")
        .to_string();

    // Verify `return_address_guard` and `custom_machine_code` hooks on `patch.rewrite`.
    let (rw_multi, err) = call_tool(
        &mut srv,
        80,
        "patch",
        json!({
            "action": "rewrite",
            "orig_hex": orig_hex,
            "hooks": [
                {
                    "target_va": "0x400120",
                    "displaced_len": 8,
                    "kind": "return_address_guard",
                    "allowed_low": "0x400000",
                    "allowed_high": "0x401000"
                },
                {
                    "target_va": "0x400150",
                    "displaced_len": 8,
                    "kind": "custom_machine_code",
                    "bytes_hex": "9090"
                }
            ]
        }),
    );
    assert!(!err, "patch.rewrite multi-hook failed: {rw_multi}");
    assert_eq!(rw_multi["hooks_applied"], 2);

    // Verify BPS1 delta round-trip via `patch(action="apply")` matches `patched_blake3`.
    let (applied_res, err) = call_tool(
        &mut srv,
        8,
        "patch",
        json!({
            "action": "apply",
            "orig_hex": orig_hex,
            "delta_hex": bps_hex,
            "delta_format": "bps",
            "max_bytes": 65_536
        }),
    );
    assert!(!err, "patch.apply failed: {applied_res}");
    assert_eq!(applied_res["blake3"], rw_res["patched_blake3"]);

    // Verify `PatchToolArgs` (`#[serde(deny_unknown_fields)]`) rejects unknown host-file keys.
    for bad_key in ["out", "path", "bps_out"] {
        let mut bad_obj = serde_json::Map::new();
        let _a = bad_obj.insert("action".to_string(), json!("rewrite"));
        let _b = bad_obj.insert(bad_key.to_string(), json!("/tmp/forbidden.elf"));
        let (bad_res, bad_err) = call_tool(&mut srv, 9, "patch", Value::Object(bad_obj));
        assert!(
            bad_err && bad_res["code"] == "invalid_argument",
            "expected unknown field `{bad_key}` rejection, got: {bad_res}"
        );
    }

    // `diff(action="programs", mode="bsim")` between original active session and rewritten ELF64.
    let (diff_res, err) = call_tool(
        &mut srv,
        10,
        "diff",
        json!({
            "action": "programs",
            "mode": "bsim",
            "hex": rewritten_hex
        }),
    );
    assert!(
        !err,
        "diff.programs failed under --no-decompile: {diff_res}"
    );
    assert_eq!(diff_res["mode"], "bsim");
    assert!(
        diff_res["similarity_bps"].as_u64().is_some(),
        "expected BSim similarity score: {diff_res}"
    );
}
