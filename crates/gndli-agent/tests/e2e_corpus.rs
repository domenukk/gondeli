//! Real corpus E2E integration tests for `gndli-agent` (gated on `GONDELI_SLEIGH_DIR`).
//!
//! Skipped cleanly when `GONDELI_SLEIGH_DIR` is unset. Compilations reuse a `.gisa` cache
//! directory in the OS temp directory so peak RSS stays strictly below `1,024 MiB`.

#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};

use gndli_agent::{McpServer, ProjectSession};

// RISC-V 64: print "HELLO RV64\n" to UART16550 (0x1000_0000), then EBREAK.
const RV64_HELLO_HEX: &str = "b70200101703000013034302834303006388030023807200130313006ff01fff730010006ff0dfff48454c4c4f20525636340a00";

fn sleigh_dir() -> Option<PathBuf> {
    let dir = env::var_os("GONDELI_SLEIGH_DIR")?;
    let p = PathBuf::from(dir);
    if p.is_dir() { Some(p) } else { None }
}

fn cache_dir() -> PathBuf {
    env::temp_dir().join("gndli-agent-test-gisa-cache")
}

fn corpus_bin(opt: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("eval")
        .join("corpus_out")
        .join("gcc")
        .join(opt)
        .join(name)
}

fn call(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = srv.handle_request_str(&req.to_string()).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert!(v.get("error").is_none(), "JSON-RPC error on {name}: {v}");
    let is_err = v["result"]["isError"].as_bool().unwrap_or(false);
    let text = v["result"]["content"][0]["text"].as_str().unwrap();
    let payload: Value = serde_json::from_str(text).unwrap();
    (payload, is_err)
}

#[test]
fn real_mcp_e2e_cwe134_and_sys_boot() {
    let Some(sdir) = sleigh_dir() else {
        return;
    };
    let cdir = cache_dir();
    let bin = corpus_bin("O2", "17_cwe134_format_string.elf");
    assert!(bin.is_file(), "missing corpus binary {}", bin.display());

    let sess = Arc::new(ProjectSession::with_paths(Some(sdir), Some(cdir)));
    let mut srv = McpServer::with_session(sess);

    // 1. load_binary
    let (loaded, err) = call(
        &mut srv,
        1,
        "load_binary",
        json!({ "path": bin.to_string_lossy() }),
    );
    assert!(!err, "load_binary failed: {loaded}");
    assert_eq!(loaded["format"], "ELF");
    assert_eq!(loaded["isa_loaded"], true);
    let rev_after_load = loaded["revision"].as_u64().unwrap();

    // 2. list_functions
    let (fns, err) = call(&mut srv, 2, "list_functions", json!({ "limit": 50 }));
    assert!(!err, "list_functions failed: {fns}");
    let items = fns["items"].as_array().unwrap();
    assert!(!items.is_empty());
    let target_fn = items
        .iter()
        .find_map(|f| {
            let n = f["name"].as_str()?;
            if n.contains("format") || n.contains("log") || n == "main" {
                Some((n.to_string(), f["entry"].as_str()?.to_string()))
            } else {
                None
            }
        })
        .unwrap_or_else(|| {
            (
                items[0]["name"].as_str().unwrap().to_string(),
                items[0]["entry"].as_str().unwrap().to_string(),
            )
        });

    // 3. cwe_scan (strictly F1 hit!)
    let (scan, err) = call(&mut srv, 3, "cwe_scan", json!({}));
    assert!(!err, "cwe_scan failed: {scan}");
    let findings = scan["items"].as_array().unwrap();
    assert!(
        findings
            .iter()
            .any(|f| f["cwe"] == "CWE-134" || f["rule_id"].as_str().unwrap_or("").contains("134")),
        "expected CWE-134 finding, got {findings:?}"
    );
    for f in findings {
        assert_eq!(f["fidelity"], "F1");
    }

    // 4. decompile (C + Rust + slicing + tight budget)
    let (dec, err) = call(
        &mut srv,
        4,
        "decompile",
        json!({ "func": target_fn.0, "format": "c" }),
    );
    assert!(!err, "decompile failed: {dec}");
    assert!(!dec["code"].as_str().unwrap().is_empty());
    let smap = dec["source_map"].as_array().unwrap();
    assert!(!smap.is_empty());

    let (dec_rs, err) = call(
        &mut srv,
        5,
        "decompile",
        json!({ "func": target_fn.0, "format": "rs", "slice_index": 0, "max_slice_ops": 16 }),
    );
    assert!(!err, "decompile rs/slice failed: {dec_rs}");
    assert!(dec_rs["slice_count"].as_u64().unwrap() >= 1);

    // 5. set_comment & source_overlay roundtrip
    let first_line = smap[0][0].as_u64().unwrap();
    let first_addr = smap[0][1].as_str().unwrap().to_string();
    let (cmt, err) = call(
        &mut srv,
        6,
        "set_comment",
        json!({ "addr": first_addr, "text": "verified_overlay_note" }),
    );
    assert!(!err, "set_comment failed: {cmt}");
    assert_eq!(cmt["revision"].as_u64().unwrap(), rev_after_load + 1);

    let (ov_line, err) = call(
        &mut srv,
        7,
        "source_overlay",
        json!({ "func": target_fn.0, "line": first_line }),
    );
    assert!(!err, "source_overlay(line) failed: {ov_line}");
    let comments = ov_line["line"]["comments"].as_array().unwrap();
    assert!(
        comments
            .iter()
            .any(|c| c["text"] == "verified_overlay_note"),
        "expected overlay comment on line {first_line}, got {ov_line}"
    );

    let (ov_addr, err) = call(
        &mut srv,
        8,
        "source_overlay",
        json!({ "func": target_fn.0, "addr": first_addr }),
    );
    assert!(!err, "source_overlay(addr) failed: {ov_addr}");
    assert!(
        ov_addr["matching_lines"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_u64() == Some(first_line))
    );

    // 6. verify_rungs (F0 pass!)
    let (ver, err) = call(&mut srv, 9, "verify_rungs", json!({ "rungs": ["f0"] }));
    assert!(!err, "verify_rungs failed: {ver}");
    assert_eq!(ver["outcomes"][0]["rung"], "F0");
    assert_eq!(ver["outcomes"][0]["status"], "Pass");
    assert_eq!(ver["outcomes"][0]["verified"], true);

    // 7. export_c (read-only deterministic across 2 calls!)
    let (exp1, err) = call(&mut srv, 10, "export_c", json!({ "max_bytes": 65536 }));
    assert!(!err, "export_c #1 failed: {exp1}");
    let (exp2, err) = call(&mut srv, 11, "export_c", json!({ "max_bytes": 65536 }));
    assert!(!err, "export_c #2 failed: {exp2}");
    assert_eq!(exp1["read_only"], true);
    assert_eq!(exp1["source_digest"], exp2["source_digest"]);
    assert_eq!(exp1["header_digest"], exp2["header_digest"]);

    // 8. wavefront_next + wavefront_complete
    let (wf, err) = call(&mut srv, 12, "wavefront_next", json!({}));
    assert!(!err, "wavefront_next failed: {wf}");
    if let Some(tok) = wf["token"].as_str() {
        let (wfc, err) = call(&mut srv, 13, "wavefront_complete", json!({ "token": tok }));
        assert!(!err, "wavefront_complete failed: {wfc}");
    }

    // 9. sys_boot on riscv64_virt ("HELLO RV64\n")
    let (sys, err) = call(
        &mut srv,
        14,
        "sys_boot",
        json!({
            "board": "riscv64_virt",
            "hex": RV64_HELLO_HEX,
            "quanta": 10
        }),
    );
    assert!(!err, "sys_boot failed: {sys}");
    assert_eq!(sys["uart"], "HELLO RV64\n");
    assert_eq!(sys["valid_for_memory_corruption_poc"], true);
}

#[test]
fn real_void_ptr_deref_rejected_on_struct_corpus() {
    let Some(sdir) = sleigh_dir() else {
        return;
    };
    let cdir = cache_dir();
    let mut checked = 0usize;
    for (opt, file, func) in [
        ("O2", "04_nested_structs.elf", "score_record"),
        ("O0", "04_nested_structs.elf", "score_record"),
        ("O0", "05_linked_list.elf", "reverse_list"),
        ("O2", "05_linked_list.elf", "reverse_list"),
    ] {
        let bin = corpus_bin(opt, file);
        if !bin.is_file() {
            continue;
        }
        let sess = Arc::new(ProjectSession::with_paths(
            Some(sdir.clone()),
            Some(cdir.clone()),
        ));
        let mut srv = McpServer::with_session(Arc::clone(&sess));
        let (ld, err) = call(
            &mut srv,
            1,
            "load_binary",
            json!({ "path": bin.to_string_lossy() }),
        );
        assert!(!err, "load {file} ({opt}) failed: {ld}");
        if sess.resolve_function(func).is_err() {
            continue;
        }
        let rev = sess.revision().unwrap();
        let (res, is_err) = call(
            &mut srv,
            2,
            "set_prototype",
            json!({
                "func": func,
                "ret": "int",
                "params": [{"name": "p", "type": "void *"}]
            }),
        );
        assert!(
            is_err,
            "expected void* deref rejection on {file} ({opt}) `{func}`, got {res}"
        );
        assert_eq!(res["code"], "synthetic_void_ptr_deref");
        assert_eq!(sess.revision().unwrap(), rev);
        checked += 1;
    }
    assert!(
        checked >= 2,
        "expected at least 2 corpus functions verified, got {checked}"
    );

    // Also run deobf_probe on 13_cff_obfuscated.elf.
    let cff_bin = corpus_bin("O0", "13_cff_obfuscated.elf");
    if cff_bin.is_file() {
        let sess = Arc::new(ProjectSession::with_paths(Some(sdir), Some(cdir)));
        let mut srv = McpServer::with_session(sess);
        let (_, err) = call(
            &mut srv,
            1,
            "load_binary",
            json!({ "path": cff_bin.to_string_lossy() }),
        );
        assert!(!err);
        let (fns, err) = call(&mut srv, 2, "list_functions", json!({ "limit": 20 }));
        assert!(!err);
        if let Some(fname) = fns["items"].as_array().and_then(|arr| {
            arr.iter().find_map(|f| {
                let n = f["name"].as_str()?;
                if !n.starts_with('_')
                    && n != "register_tm_clones"
                    && n != "deregister_tm_clones"
                    && n != "frame_dummy"
                {
                    Some(n.to_string())
                } else {
                    None
                }
            })
        }) {
            let (rep, err) = call(&mut srv, 3, "deobf_probe", json!({ "func": fname }));
            assert!(!err, "deobf_probe failed: {rep}");
            assert!(rep["blocks_before"].as_u64().unwrap() >= 1);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn real_mcp_smc_symbiosis_commit_updates_decompile() {
    let Some(sdir) = sleigh_dir() else {
        return;
    };
    let cdir = cache_dir();
    let tmp = env::temp_dir().join(format!("gndli_agent_smc_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");
    let asm_path = tmp.join("smc.s");
    let elf_path = tmp.join("smc.elf");
    let asm = concat!(
        ".text\n",
        ".globl _start, target\n",
        ".type target, @function\n",
        "_start:\n",
        "    call target\n",
        "    lea target(%rip), %rax\n",
        "    movl $0x1337c0de, 1(%rax)\n",
        "    call target\n",
        "    hlt\n",
        "target:\n",
        "    movl $0x11111111, %eax\n",
        "    ret\n",
        ".size target, .-target\n",
    );
    std::fs::write(&asm_path, asm).expect("write asm");
    let status = match std::process::Command::new("gcc")
        .args([
            "-nostdlib",
            "-no-pie",
            "-Wl,-N",
            asm_path.to_str().expect("utf8"),
            "-o",
            elf_path.to_str().expect("utf8"),
        ])
        .status()
    {
        Ok(st) => st,
        Err(_err) => {
            let _rm = std::fs::remove_dir_all(&tmp);
            return;
        }
    };
    assert!(status.success(), "gcc failed to build SMC ELF");

    let sess = Arc::new(ProjectSession::with_paths(Some(sdir), Some(cdir)));
    let mut srv = McpServer::with_session(sess);
    let (loaded, err) = call(
        &mut srv,
        1,
        "load_binary",
        json!({ "path": elf_path.to_string_lossy() }),
    );
    assert!(!err, "load_binary failed: {loaded}");

    // Before SMC emulation, `target` returns 0x11111111 (286331153).
    let (before, err) = call(
        &mut srv,
        2,
        "decompile",
        json!({ "func": "target", "format": "c" }),
    );
    assert!(!err, "decompile before failed: {before}");
    let code_before = before["code"].as_str().unwrap_or("");
    assert!(
        code_before.contains("286331153") || code_before.contains("11111111"),
        "unexpected pre-SMC code:\n{code_before}"
    );

    // Run `emu_run` (default trace mode) -> must detect SMC event and return RAX=0x1337c0de.
    let (emu, err) = call(&mut srv, 3, "emu_run", json!({ "max_insns": 100 }));
    assert!(!err, "emu_run failed: {emu}");
    assert_eq!(emu["regs"]["RAX"].as_str(), Some("0x1337c0de"), "emu={emu}");
    assert!(
        emu["smc_events"].as_u64().unwrap_or(0) >= 1,
        "expected smc_events >= 1, got {emu}"
    );

    // Also verify `record_ttd: true` captures SMC events (via `mark_executed_code: true`).
    let (emu_ttd, err) = call(
        &mut srv,
        4,
        "emu_run",
        json!({ "max_insns": 100, "reset": true, "record_ttd": true }),
    );
    assert!(!err, "emu_run ttd failed: {emu_ttd}");
    assert!(
        emu_ttd["smc_events"].as_u64().unwrap_or(0) >= 1,
        "expected smc_events >= 1 under record_ttd, got {emu_ttd}"
    );

    // Commit SMC pages to ProgramDb and verify post-commit decompile sees 0x1337c0de (322420958).
    let (committed, err) = call(&mut srv, 5, "symbiosis_commit", json!({}));
    assert!(!err, "symbiosis_commit failed: {committed}");
    assert!(
        committed["smc_pages"].as_u64().unwrap_or(0) >= 1,
        "expected smc_pages >= 1, got {committed}"
    );

    let (after, err) = call(
        &mut srv,
        6,
        "decompile",
        json!({ "func": "target", "format": "c" }),
    );
    assert!(!err, "decompile after failed: {after}");
    let code_after = after["code"].as_str().unwrap_or("");
    assert!(
        code_after.contains("322420958") || code_after.to_ascii_lowercase().contains("1337c0de"),
        "expected patched constant 0x1337c0de in post-SMC code:\n{code_after}"
    );
    assert!(
        !code_after.contains("286331153") && !code_after.contains("11111111"),
        "stale decoy constant remained in post-SMC code:\n{code_after}"
    );

    let _rm = std::fs::remove_dir_all(&tmp);
}
