//! End-to-end tests for the `gndli` CLI binary.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_core::{ArchId, Endianness, FileWal, ProgramDb};
use serde_json::Value;

fn gndli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gndli")
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_cli_e2e_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a tiny valid 64-bit little-endian x86_64 ELF executable containing a single `PT_LOAD`
/// segment.
fn minimal_elf64(code: &[u8]) -> Vec<u8> {
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let total = ehdr_size + phdr_size + code.len();
    let mut buf = vec![0u8; total];

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&2u16.to_le_bytes());
    buf[18..20].copy_from_slice(&62u16.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    let base = 0x0040_0000u64;
    let entry = base + (ehdr_size + phdr_size) as u64;
    buf[24..32].copy_from_slice(&entry.to_le_bytes());
    buf[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes());
    buf[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    buf[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    buf[56..58].copy_from_slice(&1u16.to_le_bytes());

    let ph = ehdr_size;
    buf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
    buf[ph + 16..ph + 24].copy_from_slice(&base.to_le_bytes());
    buf[ph + 24..ph + 32].copy_from_slice(&base.to_le_bytes());
    buf[ph + 32..ph + 40].copy_from_slice(&(total as u64).to_le_bytes());
    buf[ph + 40..ph + 48].copy_from_slice(&(total as u64).to_le_bytes());
    buf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());

    buf[ehdr_size + phdr_size..].copy_from_slice(code);
    buf
}

#[test]
fn cli_info_load_wal_and_diff() {
    let dir = temp_dir("basic");
    let elf_a = dir.join("a.elf");
    let elf_b = dir.join("b.elf");
    let wal_path = dir.join("a.wal");
    fs::write(&elf_a, minimal_elf64(&[0x31, 0xc0, 0xc3])).unwrap();
    fs::write(&elf_b, minimal_elf64(&[0xb8, 0x2a, 0, 0, 0, 0xc3])).unwrap();

    // info --json
    let out = Command::new(gndli_bin())
        .args(["info", elf_a.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let info: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(info["format"], "ELF");
    assert_eq!(info["arch"], "x86_64");
    assert_eq!(info["endian"], "little");
    assert!(info["segments"].as_u64().unwrap() >= 1);

    // load --wal and verify WAL replay
    let out = Command::new(gndli_bin())
        .args([
            "load",
            elf_a.to_str().unwrap(),
            "--wal",
            wal_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let wal = FileWal::open(&wal_path).unwrap();
    let replayed = ProgramDb::with_wal(ArchId::X86_64, Endianness::Little, wal).unwrap();
    assert!(replayed.revision().seq >= 1);

    // diff identical (no .symtab size on minimal ELF -> ExactName match at 9500 bps)
    let out = Command::new(gndli_bin())
        .args([
            "diff",
            elf_a.to_str().unwrap(),
            elf_a.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let diff: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(diff["similarity_bps"].as_u64().unwrap() >= 9_500);
    assert_eq!(diff["matched_count"], 1);
    assert_eq!(diff["unmatched_a_count"], 0);
    assert_eq!(diff["unmatched_b_count"], 0);

    // diff distinct still succeeds cleanly
    let out = Command::new(gndli_bin())
        .args(["diff", elf_a.to_str().unwrap(), elf_b.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());

    // invalid subcommand -> exit 2
    let out = Command::new(gndli_bin())
        .arg("not-a-command")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // missing binary -> exit 1
    let out = Command::new(gndli_bin())
        .args(["info", "/nonexistent/gondeli/binary"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));

    // non-regular file -> exit 1 without OOM
    #[cfg(unix)]
    {
        let out = Command::new(gndli_bin())
            .args(["info", "/dev/zero"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_mcp_initialize_and_tools_list() {
    let mut child = Command::new(gndli_bin())
        .args(["mcp", "--max-bytes", "32768"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let payload = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
        "{\"bad_json\n",
    );
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(payload.as_bytes()).unwrap();
    }

    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.is_empty()).collect();
    // Notification returns no response -> 4 responses total.
    assert_eq!(lines.len(), 4, "stdout: {stdout}");

    let init: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(init["id"], 1);
    assert!(init["result"]["serverInfo"]["name"].is_string());

    let ping: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(ping["id"], 2);
    assert!(ping["result"].is_object());

    let tools: Value = serde_json::from_str(lines[2]).unwrap();
    assert_eq!(tools["id"], 3);
    let list = tools["result"]["tools"].as_array().unwrap();
    assert!(list.len() >= 25, "expected >=25 tools, got {}", list.len());

    let parse_err: Value = serde_json::from_str(lines[3]).unwrap();
    assert_eq!(parse_err["error"]["code"], -32_700);
}

#[test]
fn cli_sleigh_backed_commands_when_env_set() {
    let Ok(sleigh_dir) = std::env::var("GONDELI_SLEIGH_DIR") else {
        return;
    };
    if sleigh_dir.trim().is_empty() {
        return;
    }

    let dir = temp_dir("sleigh");
    let cache = dir.join("gisa_cache");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let corpus_cwe = repo_root.join("eval/corpus_out/gcc/O2/17_cwe134_format_string.elf");
    let target = if corpus_cwe.is_file() {
        corpus_cwe
    } else {
        let p = dir.join("tiny.elf");
        fs::write(&p, minimal_elf64(&[0x31, 0xc0, 0xc3])).unwrap();
        p
    };
    let target_str = target.to_str().unwrap();
    let cache_str = cache.to_str().unwrap();

    // disasm --json
    let out = Command::new(gndli_bin())
        .args([
            "disasm",
            target_str,
            "--count",
            "8",
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "disasm stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dis: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(dis["count"].as_u64().unwrap() >= 1);

    // decompile --format export-c --out
    let export_dir = dir.join("export");
    let out = Command::new(gndli_bin())
        .args([
            "decompile",
            target_str,
            "--format",
            "export-c",
            "--out",
            export_dir.to_str().unwrap(),
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "decompile stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(export_dir.join("gndli_export.h").is_file());
    assert!(export_dir.join("gndli_export.c").is_file());

    // query --cwe-scan --json
    let out = Command::new(gndli_bin())
        .args([
            "query",
            target_str,
            "--cwe-scan",
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "query stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let q: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(q["findings"].is_array());

    // query --cwe-scan --z3 --json reports z3_used=false + diagnostic note honestly
    let out = Command::new(gndli_bin())
        .args([
            "query",
            target_str,
            "--cwe-scan",
            "--z3",
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "query --z3 stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let qz: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(qz["z3_requested"], true);
    assert_eq!(qz["z3_used"], false);
    assert!(qz["z3_note"].as_str().is_some_and(|s| s.contains("SMT")));

    // query --cwe-scan --z3 (text) emits diagnostic note on stderr
    let out = Command::new(gndli_bin())
        .args([
            "query",
            target_str,
            "--cwe-scan",
            "--z3",
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("SMT"));

    // query --symbex-target runs bounded concolic execution (pure Rust solver without --z3)
    if target.file_name().and_then(|n| n.to_str()) == Some("17_cwe134_format_string.elf") {
        let out = Command::new(gndli_bin())
            .args([
                "query",
                target_str,
                "--symbex-target",
                "main",
                "--sleigh-dir",
                &sleigh_dir,
                "--cache",
                cache_str,
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "symbex stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let sx: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(sx["mode"], "symbex");
        assert_eq!(sx["solver"], "pure_rust");
        assert!(sx["paths_explored"].as_u64().unwrap() >= 1);
    }

    // verify --rungs f0 --json
    let out = Command::new(gndli_bin())
        .args([
            "verify",
            target_str,
            "--rungs",
            "f0",
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "verify stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(v["outcomes"].is_array());

    // sys riscv64_virt (minimal 1-quantum boot smoke test)
    let out = Command::new(gndli_bin())
        .args([
            "sys",
            "riscv64_virt",
            "--quanta",
            "1",
            "--sleigh-dir",
            &sleigh_dir,
            "--cache",
            cache_str,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "sys stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let sys: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(sys["board"], "riscv64_virt");

    fs::remove_dir_all(&dir).unwrap();
}
