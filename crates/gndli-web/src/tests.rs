//! Unit and optional real-corpus integration tests for `gndli-web`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::sync::Mutex;

use gndli_core::{Address, AddressSpaceId, ArchId, DEFAULT_RAM_SPACE};
use gndli_sleigh::{CompileConfig, CompiledIsa, LanguageRegistry};
use serde_json::{Value, json};

use crate::abi;
use crate::format::{decode_hex, encode_hex, parse_address_str, parse_qualified_address_str};
use crate::{CRATE_NAME, DIRECT_DEPS, LAYER, MAX_WASM_ALLOC, Workbench, crate_version};

pub(crate) const TINY_SLASPEC: &str = r#"
define endian=little;
define alignment=1;

define space ram type=ram_space size=4 default;
define space register type=register_space size=4;

define register offset=0x00 size=4 [ r0 r1 sp pc ];
define register offset=0x20 size=4 [ contextreg ];

define token op8(8)
    op=(0,7)
;

:nop is op=0x00 { }

:inc_r0 is op=0x01 {
    r0 = r0 + 1;
}

:add_r0_r1 is op=0x02 {
    r0 = r0 + r1;
}

:ret is op=0x03 {
    local dst:4 = *[ram]:4 sp;
    sp = sp + 4;
    return [dst];
}
"#;

pub(crate) fn call(wb: &mut Workbench, op: &str, params: Value) -> Value {
    let req = json!({ "op": op, "params": params }).to_string();
    let resp = wb.dispatch_json(&req);
    serde_json::from_str(&resp).expect("dispatcher must always emit valid JSON")
}

#[test]
fn smoke_metadata_gndli_web() {
    assert_eq!(CRATE_NAME, "gndli-web");
    assert_eq!(LAYER, 5);
    assert!(!crate_version().is_empty());
    assert_eq!(DIRECT_DEPS.len(), 10);
    assert!(DIRECT_DEPS.contains(&"gndli-core"));
    assert!(DIRECT_DEPS.contains(&"gndli-loader"));
    assert!(DIRECT_DEPS.contains(&"gndli-sleigh"));
    assert!(DIRECT_DEPS.contains(&"gndli-lift"));
    assert!(DIRECT_DEPS.contains(&"gndli-ir"));
    assert!(DIRECT_DEPS.contains(&"gndli-decomp"));
    assert!(DIRECT_DEPS.contains(&"gndli-emu"));
    assert!(DIRECT_DEPS.contains(&"gndli-jit"));
    assert!(DIRECT_DEPS.contains(&"gndli-system"));
    assert!(DIRECT_DEPS.contains(&"gndli-query"));
}

#[test]
fn format_helpers_roundtrip() {
    assert_eq!(encode_hex(&[0x00, 0x0f, 0xa5, 0xff]), "000fa5ff");
    assert_eq!(
        decode_hex("0x00 0f\nA5ff", 16).expect("valid hex"),
        vec![0x00, 0x0f, 0xa5, 0xff]
    );
    assert!(decode_hex("abc", 16).is_err());
    assert!(decode_hex("zz", 16).is_err());
    assert!(decode_hex("001122", 2).is_err());

    assert_eq!(parse_address_str("0x1000").expect("hex"), 0x1000);
    assert_eq!(parse_address_str("s0:0x20").expect("spaced"), 0x20);
    assert_eq!(parse_address_str("4096").expect("dec"), 4096);
    assert!(parse_address_str("s1:0x1000").is_err());
    assert!(parse_address_str("s:0x10").is_err());
    assert!(parse_address_str("s99999:0x10").is_err());
    assert_eq!(
        parse_qualified_address_str("s2:0x1000", DEFAULT_RAM_SPACE).expect("qualified"),
        Address::new(AddressSpaceId(2), 0x1000)
    );
    assert!(parse_address_str("").is_err());
    assert!(parse_address_str("0x").is_err());
}

#[test]
fn rpc_error_handling_and_empty_state() {
    let mut wb = Workbench::new();
    let info = call(&mut wb, "info", json!({}));
    assert_eq!(info["ok"], true);
    assert_eq!(info["data"]["loaded"], false);
    assert_eq!(info["data"]["isa_loaded"], false);

    // Malformed JSON and invalid params must not panic.
    let bad: Value = serde_json::from_str(&wb.dispatch_json("{not-json")).expect("valid json");
    assert_eq!(bad["ok"], false);
    assert!(wb.last_error().is_some());

    let bad_params: Value =
        serde_json::from_str(&wb.dispatch_json(r#"{"op":"info","params":123}"#)).expect("json");
    assert_eq!(bad_params["ok"], false);

    // Deeply nested `params` must be rejected (bounded skip), while moderate nesting is accepted.
    let nested = |depth: usize| {
        format!(
            r#"{{"op":"info","params":{}1{}}}"#,
            r#"{"a":"#.repeat(depth),
            "}".repeat(depth)
        )
    };
    let deep: Value = serde_json::from_str(&wb.dispatch_json(&nested(500))).expect("json");
    assert_eq!(deep["ok"], false);
    let deep_arr: Value = serde_json::from_str(&wb.dispatch_json(&format!(
        r#"{{"op":"info","params":{{"a":{}{}}}}}"#,
        "[".repeat(300),
        "]".repeat(300)
    )))
    .expect("json");
    assert_eq!(deep_arr["ok"], false);
    let moderate: Value = serde_json::from_str(&wb.dispatch_json(&nested(64))).expect("json");
    assert_eq!(moderate["ok"], true);

    let unknown = call(&mut wb, "does_not_exist", json!({}));
    assert_eq!(unknown["ok"], false);

    let no_bin = call(&mut wb, "list_functions", json!({}));
    assert_eq!(no_bin["ok"], false);

    // Truncated / unrecognized binary without arch fails cleanly.
    let trunc = wb.load_binary_bytes(b"\x7fELF\x02", None);
    assert!(trunc.is_err());
    let empty = wb.load_binary_bytes(&[], None);
    assert!(empty.is_err());
    let bad_gisa = wb.load_isa_gisa(b"not-a-gisa");
    assert!(bad_gisa.is_err());

    // Inline `.slaspec` must reject `@include` directives (no native filesystem read oracle).
    for bad_spec in [
        "@include \"/etc/passwd\"\n",
        "   @include\"/etc/passwd\"",
        "define endian=little;\r\n\t@INCLUDE \"foo.sinc\"",
    ] {
        let err = wb
            .load_isa_slaspec(bad_spec)
            .expect_err("expected @include rejection");
        assert!(err.to_string().contains("@include"), "err={err}");
    }
    // Commented `@include` lines remain harmless.
    let commented = format!("# @include \"/etc/passwd\"\n{TINY_SLASPEC}");
    assert!(wb.load_isa_slaspec(&commented).is_ok());
}

#[test]
fn synthetic_workbench_end_to_end() {
    let mut wb = Workbench::new();
    // Compile tiny ISA and roundtrip through .gisa bytes via load_isa.
    let isa = CompiledIsa::from_slaspec_str(
        "tiny.slaspec",
        TINY_SLASPEC,
        CompileConfig {
            language_id: "tiny:LE:32:default".to_string(),
            arch: Some(ArchId::Custom(7)),
            ..CompileConfig::default()
        },
    )
    .expect("compile tiny slaspec");
    let gisa_bytes = isa.to_bytes().expect("serialize gisa");

    let isa_resp = call(
        &mut wb,
        "load_isa",
        json!({ "bytes_hex": encode_hex(&gisa_bytes) }),
    );
    assert_eq!(isa_resp["ok"], true, "isa_resp={isa_resp}");
    assert_eq!(isa_resp["data"]["language_id"], "tiny:LE:32:default");

    // Also test load_isa_slaspec directly.
    let inline = wb
        .load_isa_slaspec(TINY_SLASPEC)
        .expect("inline slaspec compile");
    assert_eq!(inline.addr_bits, 32);

    // Re-install the named ISA for deterministic language_id check.
    wb.load_isa_gisa(&gisa_bytes).expect("reload gisa");

    // Load raw 4-byte program: inc_r0; add_r0_r1; nop; ret.
    let code = [0x01u8, 0x02, 0x00, 0x03];
    let load_resp = call(
        &mut wb,
        "load_binary",
        json!({
            "bytes_hex": encode_hex(&code),
            "arch": "custom(7)",
            "endian": "little",
            "base": "0x1000",
            "format": "raw",
        }),
    );
    assert_eq!(load_resp["ok"], true, "load_resp={load_resp}");
    assert_eq!(load_resp["data"]["base_addr"], "0x1000");

    // Add a function symbol at 0x1000 and verify revision increments.
    let sym_resp = call(
        &mut wb,
        "set_symbol",
        json!({ "addr": "0x1000", "name": "entry_fn", "kind": "function" }),
    );
    assert_eq!(sym_resp["ok"], true, "sym_resp={sym_resp}");
    let rev1 = sym_resp["data"]["revision"].as_u64().expect("rev u64");
    assert!(rev1 >= 1);

    // Add a comment and verify revision increments further and digest changes.
    let cmt_resp = call(
        &mut wb,
        "set_comment",
        json!({ "addr": "0x1001", "text": "combine r0 and r1" }),
    );
    assert_eq!(cmt_resp["ok"], true, "cmt_resp={cmt_resp}");
    let rev2 = cmt_resp["data"]["revision"].as_u64().expect("rev2");
    assert_eq!(rev2, rev1 + 1);
    assert_ne!(cmt_resp["data"]["digest"], sym_resp["data"]["digest"]);

    // Non-existent address space prefix must not silently alias default RAM space.
    let bad_space = call(
        &mut wb,
        "set_comment",
        json!({ "addr": "s9:0x1001", "text": "wrong space" }),
    );
    assert_eq!(bad_space["ok"], false);

    // List functions / segments / symbols.
    let funcs = call(&mut wb, "list_functions", json!({ "limit": 10 }));
    assert_eq!(funcs["ok"], true);
    assert_eq!(funcs["data"]["total"], 1);
    assert_eq!(funcs["data"]["items"][0]["name"], "entry_fn");

    let segs = call(&mut wb, "list_segments", json!({}));
    assert_eq!(segs["ok"], true);
    assert_eq!(segs["data"]["total"], 1);

    let syms = call(&mut wb, "list_symbols", json!({ "filter": "entry" }));
    assert_eq!(syms["ok"], true);
    assert_eq!(syms["data"]["total"], 1);

    // Disasm includes comment at 0x1001.
    let dis = call(&mut wb, "disasm", json!({ "func": "entry_fn" }));
    assert_eq!(dis["ok"], true, "dis={dis}");
    assert_eq!(dis["data"]["count"], 4);
    assert_eq!(dis["data"]["instructions"][0]["mnemonic"], "inc_r0");
    assert_eq!(
        dis["data"]["instructions"][1]["comment"],
        "combine r0 and r1"
    );

    // Mid-IR summary.
    let ir = call(&mut wb, "mid_ir", json!({ "func": "entry_fn" }));
    assert_eq!(ir["ok"], true, "ir={ir}");
    assert!(ir["data"]["block_count"].as_u64().unwrap_or(0) >= 1);
    assert!(
        ir["data"]["text"]
            .as_str()
            .is_some_and(|t| t.contains("entry_fn"))
    );

    // Decompile (C and Rust).
    let dec_c = call(
        &mut wb,
        "decompile",
        json!({ "func": "entry_fn", "format": "c" }),
    );
    assert_eq!(dec_c["ok"], true, "dec_c={dec_c}");
    assert_eq!(dec_c["data"]["format"], "c");
    assert!(
        dec_c["data"]["code"]
            .as_str()
            .is_some_and(|s| s.contains("entry_fn"))
    );
    assert!(dec_c["data"]["source_map"].is_array());
    assert!(dec_c["data"]["metrics"].is_object());

    let dec_rs = call(
        &mut wb,
        "decompile",
        json!({ "func": "entry_fn", "format": "rs" }),
    );
    assert_eq!(dec_rs["ok"], true, "dec_rs={dec_rs}");
    assert_eq!(dec_rs["data"]["format"], "rs");
    assert!(
        dec_rs["data"]["code"]
            .as_str()
            .is_some_and(|s| s.contains("pub fn entry_fn"))
    );

    let dec_bad = call(
        &mut wb,
        "decompile",
        json!({ "func": "entry_fn", "format": "py" }),
    );
    assert_eq!(dec_bad["ok"], false);

    // Run GNDQL query.
    let q = call(
        &mut wb,
        "run_gndql",
        json!({ "query": "select A, N from function(A, N, _, _)." }),
    );
    assert_eq!(q["ok"], true, "q={q}");
    assert_eq!(q["data"]["row_count"], 1);
    assert_eq!(q["data"]["rows"][0][1], "entry_fn");

    // Run CWE scan (raw segment is RWX -> at least CWE-693/RWX F1 finding).
    let cwe = call(&mut wb, "cwe_scan", json!({}));
    assert_eq!(cwe["ok"], true, "cwe={cwe}");
    let findings = cwe["data"]["findings"].as_array().expect("findings array");
    assert!(!findings.is_empty(), "expected RWX finding on raw segment");
    for f in findings {
        assert_eq!(f["fidelity"], "F1");
    }

    // Export SARIF 2.1.0 via `cwe_sarif`.
    let sarif = call(&mut wb, "cwe_sarif", json!({ "binary_uri": "sample.bin" }));
    assert_eq!(sarif["ok"], true, "sarif={sarif}");
    assert_eq!(sarif["data"]["version"], "2.1.0");
    assert!(sarif["data"]["$schema"].is_string());
    let results = sarif["data"]["runs"][0]["results"]
        .as_array()
        .expect("sarif results");
    assert_eq!(results.len(), findings.len());

    // Rename function symbol updates list_functions.
    let rename = call(
        &mut wb,
        "set_symbol",
        json!({ "addr": "0x1000", "name": "renamed_fn" }),
    );
    assert_eq!(rename["ok"], true);
    let funcs2 = call(&mut wb, "list_functions", json!({}));
    assert_eq!(funcs2["data"]["items"][0]["name"], "renamed_fn");

    // Reset clears everything cleanly.
    let reset = call(&mut wb, "reset", json!({}));
    assert_eq!(reset["ok"], true);
    let info_after = call(&mut wb, "info", json!({}));
    assert_eq!(info_after["data"]["loaded"], false);
    assert_eq!(info_after["data"]["isa_loaded"], false);
}

pub(crate) static ABI_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn abi_allocation_bounds_and_safety_guards() {
    let _guard = ABI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let baseline = abi::live_allocation_count();

    // Zero and oversized allocations return null.
    assert!(abi::alloc_raw(0).is_null());
    assert!(abi::alloc_raw(MAX_WASM_ALLOC + 1).is_null());
    assert!(abi::alloc_raw(usize::MAX).is_null());

    // Null / forged / zero reads return None.
    assert!(abi::read_caller_bytes(ptr::null(), 10).is_none());
    assert!(abi::read_caller_bytes(ptr::null(), 0).is_none());
    let stack_buf = [1u8, 2, 3, 4];
    assert!(abi::read_caller_bytes(stack_buf.as_ptr(), 4).is_none());

    // Forged / null dealloc is a safe no-op.
    abi::dealloc_raw(ptr::null_mut(), 16);
    abi::dealloc_raw(stack_buf.as_ptr().cast_mut(), 4);

    // Valid allocation, write, subslice read, and OOB rejection.
    let p = abi::alloc_raw(32);
    assert!(!p.is_null());
    assert!(abi::write_test_bytes(p, b"hello world"));
    assert_eq!(abi::read_caller_bytes(p, 5), Some(b"hello".to_vec()));
    assert_eq!(
        abi::read_caller_bytes(p.wrapping_add(6), 5),
        Some(b"world".to_vec())
    );
    assert!(abi::read_caller_bytes(p, 33).is_none());
    assert!(abi::read_caller_bytes(p, MAX_WASM_ALLOC).is_none());
    assert!(abi::read_caller_bytes(p, usize::MAX).is_none());

    // Mismatched-length dealloc is ignored (allocation stays live).
    abi::dealloc_raw(p, 16);
    assert_eq!(abi::read_caller_bytes(p, 5), Some(b"hello".to_vec()));

    // Exact dealloc frees; double-free and UAF read are safe no-ops.
    abi::dealloc_raw(p, 32);
    abi::dealloc_raw(p, 32);
    assert!(abi::read_caller_bytes(p, 5).is_none());

    // Global ABI helpers + invalid UTF-8 + catch_unwind guard.
    assert_eq!(abi::init_workbench(), 1);
    let bad_utf8: Value =
        serde_json::from_str(&abi::dispatch_utf8_bytes(&[0xff, 0xfe])).expect("json");
    assert_eq!(bad_utf8["ok"], false);
    let ok_info: Value =
        serde_json::from_str(&abi::dispatch_utf8_bytes(br#"{"op":"info"}"#)).expect("json");
    assert_eq!(ok_info["ok"], true);
    let bad_bin: Value = serde_json::from_str(&abi::load_binary_raw(b"\x7fELF")).expect("json");
    assert_eq!(bad_bin["ok"], false);
    let bad_isa: Value = serde_json::from_str(&abi::load_isa_raw(b"bad")).expect("json");
    assert_eq!(bad_isa["ok"], false);
    let caught = abi::guard_abi(0u64, || panic!("deliberate abi boundary panic"));
    assert_eq!(caught, 0);

    assert_eq!(abi::live_allocation_count(), baseline);
}

#[test]
fn real_elf_and_gisa_when_sleigh_dir_set() {
    let Some(sleigh_dir) = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from) else {
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf();
    let elf_path = repo_root.join("eval/corpus_out/gcc/O2/01_control_flow.elf");
    let cwe_elf_path = repo_root.join("eval/corpus_out/gcc/O2/17_cwe134_format_string.elf");
    if !elf_path.is_file() {
        return;
    }

    let cache_path = env::temp_dir().join("gndli_query_test_x86_64.gisa");
    let isa = LanguageRegistry::load_or_refresh_cached_at(
        &sleigh_dir,
        &cache_path,
        "x86:LE:64:default",
        Some("gcc"),
    )
    .expect("load x86_64");
    let gisa_bytes = isa.to_bytes().expect("serialize gisa");

    let mut wb = Workbench::new();
    let isa_info = wb.load_isa_gisa(&gisa_bytes).expect("load x86_64 gisa");
    assert_eq!(isa_info.arch, "x86_64");

    let elf_bytes = fs::read(&elf_path).expect("read 01_control_flow.elf");
    let bin_info = wb.load_binary_bytes(&elf_bytes, None).expect("load elf");
    assert_eq!(bin_info.format, "ELF");
    assert_eq!(bin_info.arch, "x86_64");

    let funcs = call(&mut wb, "list_functions", json!({ "limit": 50 }));
    assert!(funcs["data"]["total"].as_u64().unwrap_or(0) > 0);

    let dec_c = call(
        &mut wb,
        "decompile",
        json!({ "func": "main", "format": "c" }),
    );
    assert_eq!(dec_c["ok"], true, "dec_c={dec_c}");
    assert!(
        dec_c["data"]["source_map"]
            .as_array()
            .is_some_and(|s| !s.is_empty())
    );
    let dec_rs = call(
        &mut wb,
        "decompile",
        json!({ "func": "main", "format": "rs" }),
    );
    assert_eq!(dec_rs["ok"], true, "dec_rs={dec_rs}");

    let ir = call(&mut wb, "mid_ir", json!({ "func": "main" }));
    assert_eq!(ir["ok"], true, "ir={ir}");
    assert!(ir["data"]["block_count"].as_u64().unwrap_or(0) >= 1);

    if cwe_elf_path.is_file() {
        let cwe_bytes = fs::read(&cwe_elf_path).expect("read 17_cwe134");
        wb.load_binary_bytes(&cwe_bytes, None)
            .expect("load 17_cwe134");
        let scan = call(&mut wb, "cwe_scan", json!({}));
        assert_eq!(scan["ok"], true, "scan={scan}");
        let findings = scan["data"]["findings"].as_array().expect("findings");
        assert!(
            findings
                .iter()
                .any(|f| f["cwe"].as_str() == Some("CWE-134")),
            "expected CWE-134 finding, got {findings:?}"
        );
    }
}

#[test]
fn rpc_emu_run_step_regs_and_ttd_seek() {
    let mut wb = Workbench::new();
    let loaded = call(
        &mut wb,
        "load_isa_slaspec",
        json!({ "name": "tiny.slaspec", "slaspec": TINY_SLASPEC }),
    );
    assert_eq!(loaded["ok"], true, "load_isa_slaspec={loaded}");

    // Error when no emulator active yet.
    assert_eq!(call(&mut wb, "emu_regs", json!({}))["ok"], false);
    assert_eq!(
        call(&mut wb, "ttd_seek", json!({ "action": "reverse_step" }))["ok"],
        false
    );

    // 4x inc_r0 (0x01), starting r0=10 -> after 2 steps r0=12, after 3rd r0=13.
    let run = call(
        &mut wb,
        "emu_run",
        json!({
            "hex": "01010101",
            "base": "0x1000",
            "regs": { "r0": 10 },
            "max_insns": 2,
            "record_ttd": true,
            "reset": true
        }),
    );
    assert_eq!(run["ok"], true, "emu_run={run}");
    assert_eq!(run["data"]["icount"], 2);
    assert_eq!(run["data"]["pc"], "0x1002");
    assert_eq!(run["data"]["regs"]["r0"], "0xc");
    assert_eq!(run["data"]["ttd_active"], true);

    let step = call(&mut wb, "emu_step", json!({ "count": 1 }));
    assert_eq!(step["ok"], true, "emu_step={step}");
    assert_eq!(step["data"]["icount"], 3);
    assert_eq!(step["data"]["regs"]["r0"], "0xd");

    let regs = call(&mut wb, "emu_regs", json!({}));
    assert_eq!(regs["ok"], true);
    assert_eq!(regs["data"]["regs"]["r0"], "0xd");

    // Reverse step 1 -> icount 2, r0=0xc.
    let rev = call(
        &mut wb,
        "ttd_seek",
        json!({ "action": "reverse_step", "count": 1 }),
    );
    assert_eq!(rev["ok"], true, "reverse_step={rev}");
    assert_eq!(rev["data"]["icount"], 2);
    assert_eq!(rev["data"]["regs"]["r0"], "0xc");

    // Seek back to icount 0 -> r0=0xa, pc=0x1000.
    let seek = call(
        &mut wb,
        "ttd_seek",
        json!({ "action": "seek", "icount": 0 }),
    );
    assert_eq!(seek["ok"], true, "seek={seek}");
    assert_eq!(seek["data"]["icount"], 0);
    assert_eq!(seek["data"]["pc"], "0x1000");
    assert_eq!(seek["data"]["regs"]["r0"], "0xa");
}

#[test]
fn workbench_policy_is_monotonic_and_survives_reset() {
    let mut wb = Workbench::new();
    let info0 = call(&mut wb, "info", json!({}));
    assert_eq!(info0["data"]["policy"]["decompile"], "allowed");

    let tighten = call(&mut wb, "set_policy", json!({ "no_decompile": true }));
    assert_eq!(tighten["ok"], true, "{tighten}");
    assert_eq!(tighten["data"]["decompile"], "forbidden");

    let downgrade = call(&mut wb, "set_policy", json!({ "no_decompile": false }));
    assert_eq!(downgrade["ok"], false, "downgrade must fail: {downgrade}");

    let reset = call(&mut wb, "reset", json!({}));
    assert_eq!(reset["ok"], true);
    let info1 = call(&mut wb, "info", json!({}));
    assert_eq!(
        info1["data"]["policy"]["decompile"], "forbidden",
        "reset must not clear --no-decompile policy"
    );

    let dec = call(&mut wb, "decompile", json!({ "addr": "0x1000" }));
    assert_eq!(dec["ok"], false);
    assert!(
        dec["error"].as_str().unwrap_or("").contains("no-decompile"),
        "expected policy denial, got {dec}"
    );

    // Disassembly and Mid-IR remain permitted when only decompilation is forbidden
    // (failing only with `no binary loaded`, not policy denial).
    let ir = call(&mut wb, "mid_ir", json!({ "addr": "0x1000" }));
    assert_eq!(ir["ok"], false);
    assert!(
        !ir["error"].as_str().unwrap_or("").contains("policy"),
        "mid_ir should not be blocked: {ir}"
    );

    // Disabling IR output blocks `mid_ir` and cannot be re-enabled.
    let no_ir = call(&mut wb, "set_policy", json!({ "allow_ir_output": false }));
    assert_eq!(no_ir["ok"], true);
    let ir2 = call(&mut wb, "mid_ir", json!({ "addr": "0x1000" }));
    assert!(ir2["error"].as_str().unwrap_or("").contains("policy"));
    let re_ir = call(&mut wb, "set_policy", json!({ "allow_ir_output": true }));
    assert_eq!(re_ir["ok"], false);

    // Unknown policy keys (e.g. `decompile` instead of `no_decompile`) must fail loudly.
    let mut wb2 = Workbench::new();
    let bad_key = call(&mut wb2, "set_policy", json!({ "decompile": "forbidden" }));
    assert_eq!(bad_key["ok"], false, "unknown key must fail: {bad_key}");
    assert!(
        bad_key["error"]
            .as_str()
            .unwrap_or("")
            .contains("unknown policy field"),
        "{bad_key}"
    );
    let bad_null = call(&mut wb2, "set_policy", json!({ "no_decompile": null }));
    assert_eq!(bad_null["ok"], false, "null bool must fail: {bad_null}");
    assert_eq!(
        call(&mut wb2, "info", json!({}))["data"]["policy"]["decompile"],
        "allowed"
    );

    // ABI `init_workbench_slot` preserves active policy restrictions across re-init
    // (tested on a local slot so we never mutate the process-global `WORKBENCH`).
    let mut local_slot = None;
    assert_eq!(abi::init_workbench_slot(&mut local_slot), 1);
    let wb_ref = local_slot.as_mut().expect("initialized");
    let set_resp = call(wb_ref, "set_policy", json!({ "no_decompile": true }));
    assert_eq!(set_resp["ok"], true);
    assert_eq!(abi::init_workbench_slot(&mut local_slot), 1);
    let wb_after = local_slot.as_mut().expect("re-initialized");
    let info_after = call(wb_after, "info", json!({}));
    assert_eq!(info_after["data"]["policy"]["decompile"], "forbidden");
}

#[test]
fn abi_alloc_zeroed_and_provenance_lookup() {
    let _guard = ABI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let baseline = abi::live_allocation_count();

    // Dirty and free a buffer first, then re-allocate to verify `alloc_zeroed`.
    let dirty = abi::alloc_raw(64);
    assert!(!dirty.is_null());
    assert!(abi::write_test_bytes(dirty, &[0xaau8; 64]));
    abi::dealloc_raw(dirty, 64);

    let p = abi::alloc_raw(64);
    assert!(!p.is_null());
    assert_eq!(abi::read_caller_bytes(p, 64), Some(vec![0u8; 64]));

    // Reading, writing, and freeing via provenance-stripped pointers must derive provenance
    // strictly from the stored allocation entry and still reject out-of-bounds slices.
    let base_addr = p.addr();
    let no_prov_mut = ptr::without_provenance_mut::<u8>(base_addr);
    let no_prov_const = ptr::without_provenance::<u8>(base_addr);
    assert!(abi::write_test_bytes(
        ptr::without_provenance_mut::<u8>(base_addr + 8),
        b"gondeli"
    ));
    assert_eq!(
        abi::read_caller_bytes(ptr::without_provenance::<u8>(base_addr + 8), 7),
        Some(b"gondeli".to_vec())
    );
    assert_eq!(abi::read_caller_bytes(no_prov_const, 8), Some(vec![0u8; 8]));
    assert!(abi::read_caller_bytes(ptr::without_provenance::<u8>(base_addr + 60), 8).is_none());
    assert!(abi::read_caller_bytes(ptr::without_provenance::<u8>(base_addr + 64), 1).is_none());
    if base_addr > 0 {
        assert!(abi::read_caller_bytes(ptr::without_provenance::<u8>(base_addr - 1), 2).is_none());
    }

    // Mismatched length via provenance-stripped pointer is ignored; exact length frees it.
    abi::dealloc_raw(no_prov_mut, 32);
    assert_eq!(
        abi::read_caller_bytes(ptr::without_provenance::<u8>(base_addr + 8), 7),
        Some(b"gondeli".to_vec())
    );
    abi::dealloc_raw(no_prov_mut, 64);
    assert!(abi::read_caller_bytes(no_prov_const, 1).is_none());
    assert_eq!(abi::live_allocation_count(), baseline);
}

#[test]
fn emu_run_max_base_address_does_not_panic() {
    let mut wb = Workbench::new();
    let loaded = call(
        &mut wb,
        "load_isa_slaspec",
        json!({ "name": "tiny.slaspec", "slaspec": TINY_SLASPEC }),
    );
    assert_eq!(loaded["ok"], true, "{loaded}");

    for (hex, base) in [
        ("00", "0xffffffffffffffff"),
        ("0001", "0xffffffffffffffff"),
        ("00", "0xfffffffffffffffe"),
    ] {
        let resp = call(
            &mut wb,
            "emu_run",
            json!({
                "hex": hex,
                "base": base,
                "max_insns": 1,
                "reset": true
            }),
        );
        assert!(resp.get("ok").is_some(), "expected JSON envelope: {resp}");
    }
}

#[test]
fn fact_store_enforces_analysis_policy() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec(TINY_SLASPEC).expect("load tiny isa");
    let code = [0x01u8, 0x02, 0x00, 0x03];
    let load_resp = call(
        &mut wb,
        "load_binary",
        json!({
            "bytes_hex": encode_hex(&code),
            "arch": "custom(7)",
            "endian": "little",
            "base": "0x1000",
            "format": "raw",
        }),
    );
    assert_eq!(load_resp["ok"], true, "{load_resp}");
    let sym = call(
        &mut wb,
        "set_symbol",
        json!({ "addr": "0x1000", "name": "entry_fn", "kind": "function" }),
    );
    assert_eq!(sym["ok"], true, "{sym}");

    let query = json!({ "query": "select A, N from function(A, N, _, _)." });
    // Default policy allows GNDQL and CWE scan (and populates cached_facts).
    assert_eq!(call(&mut wb, "run_gndql", query.clone())["ok"], true);
    assert_eq!(call(&mut wb, "cwe_scan", json!({}))["ok"], true);

    // `--no-decompile` alone still permits fact extraction (no decompilation is performed).
    assert_eq!(
        call(&mut wb, "set_policy", json!({ "no_decompile": true }))["ok"],
        true
    );
    assert_eq!(call(&mut wb, "run_gndql", query.clone())["ok"], true);
    assert_eq!(call(&mut wb, "cwe_scan", json!({}))["ok"], true);

    // Disabling IR output rejects GNDQL, CWE scan, and SARIF even after cache warm-up.
    assert_eq!(
        call(&mut wb, "set_policy", json!({ "allow_ir_output": false }))["ok"],
        true
    );
    for (op, params) in [
        ("run_gndql", query.clone()),
        ("cwe_scan", json!({})),
        ("cwe_sarif", json!({})),
    ] {
        let resp = call(&mut wb, op, params);
        assert_eq!(resp["ok"], false, "{op} must be denied: {resp}");
        assert!(
            resp["error"].as_str().unwrap_or("").contains("policy"),
            "{op} expected policy error, got {resp}"
        );
    }

    // Disabling disassembly also rejects GNDQL, CWE scan, and SARIF.
    let mut wb2 = Workbench::new();
    wb2.load_isa_slaspec(TINY_SLASPEC).expect("load tiny isa");
    assert_eq!(
        call(
            &mut wb2,
            "load_binary",
            json!({
                "bytes_hex": encode_hex(&code),
                "arch": "custom(7)",
                "endian": "little",
                "base": "0x1000",
                "format": "raw",
            }),
        )["ok"],
        true
    );
    assert_eq!(
        call(&mut wb2, "set_policy", json!({ "allow_disasm": false }))["ok"],
        true
    );
    for (op, params) in [
        ("run_gndql", query),
        ("cwe_scan", json!({})),
        ("cwe_sarif", json!({})),
    ] {
        let resp = call(&mut wb2, op, params);
        assert_eq!(resp["ok"], false, "{op} must be denied: {resp}");
        assert!(
            resp["error"].as_str().unwrap_or("").contains("policy"),
            "{op} expected policy error, got {resp}"
        );
    }
}

#[test]
fn load_isa_slaspec_multifile_pspec_cspec_overlay_and_include_safety() {
    let mut wb = Workbench::new();
    let defs_sinc = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0x00 size=4 [ r0 r1 sp pc ];
define register offset=0x20 size=4 [ contextreg ];
define pcodeop custom_barrier;
"#;
    let root_spec = r#"
@include "defs.sinc" # trailing comment
define token op8(8) op=(0,7);
:nop is op=0x00 { custom_barrier(); }
"#;
    let pspec = r#"<processor_spec><programcounter register="pc"/></processor_spec>"#;
    let cspec = r#"<compiler_spec><stackpointer register="sp" space="ram"/></compiler_spec>"#;
    let overlay = json!({
        "name": "tiny-overlay",
        "version": 1,
        "entries": {
            "custom_barrier": {
                "id": "ovl.tiny.barrier",
                "name": "custom_barrier",
                "fidelity": "Stubbed",
                "description": "no-op barrier",
                "fixup_pcode": null
            }
        }
    });

    let ok = call(
        &mut wb,
        "load_isa_slaspec",
        json!({
            "name": "root.slaspec",
            "slaspec": root_spec,
            "files": { "defs.sinc": defs_sinc },
            "pspec_xml": pspec,
            "cspec_xml": cspec,
            "overlay": overlay,
            "language_id": "tiny_multi:LE:32:default",
        }),
    );
    assert_eq!(ok["ok"], true, "multifile slaspec failed: {ok}");
    assert_eq!(ok["data"]["language_id"], "tiny_multi:LE:32:default");
    assert_eq!(ok["data"]["user_op_count"], 1);
    let isa = wb.isa().expect("loaded isa");
    assert_eq!(isa.info().program_counter.as_deref(), Some("pc"));
    assert_eq!(isa.info().stack_pointer.as_deref(), Some("sp"));
    assert_eq!(isa.overlay().name, "tiny-overlay");

    // Missing include target or path traversal must be rejected before host filesystem fallback.
    let missing = call(
        &mut wb,
        "load_isa_slaspec",
        json!({
            "name": "root.slaspec",
            "slaspec": "@include \"missing.sinc\"\n",
            "files": { "defs.sinc": defs_sinc },
        }),
    );
    assert_eq!(missing["ok"], false, "missing include must fail: {missing}");
    let traversal = call(
        &mut wb,
        "load_isa_slaspec",
        json!({
            "name": "root.slaspec",
            "slaspec": "@include \"../etc/passwd\"\n",
            "files": { "defs.sinc": defs_sinc },
        }),
    );
    assert_eq!(
        traversal["ok"], false,
        "traversal include must fail: {traversal}"
    );
}
