// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14C end-to-end tests for on-demand Ghidra `12.2` spec auto-fetching inside
//! `gndli-agent` (`ProjectSession` and `WorldIsaCache`), covering `--secure`, `GONDELI_OFFLINE=1`,
//! `GONDELI_NO_AUTO_FETCH=1`, explicit non-empty `sleigh_dir`, tamper rejection, and bundled
//! Tier-1 fallback coexistence once an XDG spec directory exists.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::gndli_loader::{BinaryFormat, LoadOptions, custom_arch_id_from_language};
use gndli_agent::gndli_sleigh::{ENV_NO_AUTO_FETCH, ENV_OFFLINE, ENV_SPEC_BASE_URL};
use gndli_agent::{AgentError, ProjectSession, SandboxMode, WorldIsaCache};
use gndli_core::{ArchId, Endianness};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const CHILD_MODE_ENV: &str = "GNDLI_W14C_AGENT_CHILD";
const CHILD_XDG_ENV: &str = "GNDLI_W14C_AGENT_XDG";
const CHILD_EXPLICIT_ENV: &str = "GNDLI_W14C_AGENT_EXPLICIT";

fn make_tmp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14c_agent_{tag}_{}_{seq}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clear stale tmp");
    }
    fs::create_dir_all(&dir).expect("create tmp");
    dir
}

fn copy_dir_without_sla(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    let mut entries: Vec<_> = fs::read_dir(src)
        .expect("read src")
        .collect::<Result<Vec<_>, _>>()
        .expect("dir entry");
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_without_sla(&sp, &dp);
        } else if !name_str.ends_with(".sla") && !name_str.ends_with(".sla.lock") {
            let _n = fs::copy(&sp, &dp).expect("copy spec file");
        }
    }
}

fn host_processors_dir() -> Option<PathBuf> {
    ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"]
        .into_iter()
        .find_map(|key| std::env::var_os(key).filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

fn raw_opts(arch: ArchId) -> LoadOptions {
    LoadOptions {
        arch: Some(arch),
        endian: Some(Endianness::Little),
        base_addr: Some(0x1000),
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    }
}

fn spawn_child(
    test_name: &str,
    mode: &str,
    xdg: &Path,
    base_url: Option<&str>,
    extra_envs: &[(&str, &str)],
    explicit_dir: Option<&Path>,
) {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    let _a = cmd
        .arg("--exact")
        .arg(test_name)
        .arg("--nocapture")
        .env_remove("GONDELI_SLEIGH_DIR")
        .env_remove("GONDELI_GHIDRA_SLA_DIR")
        .env_remove(ENV_OFFLINE)
        .env_remove(ENV_NO_AUTO_FETCH)
        .env_remove(ENV_SPEC_BASE_URL)
        .env("XDG_DATA_HOME", xdg)
        .env("HOME", xdg)
        .env(CHILD_MODE_ENV, mode)
        .env(CHILD_XDG_ENV, xdg);
    if let Some(url) = base_url {
        let _e = cmd.env(ENV_SPEC_BASE_URL, url);
    }
    if let Some(dir) = explicit_dir {
        let _e = cmd.env(CHILD_EXPLICIT_ENV, dir);
    }
    for (k, v) in extra_envs {
        let _e = cmd.env(k, v);
    }
    let output = cmd.output().expect("run child test");
    assert!(
        output.status.success(),
        "child mode={mode} failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn run_policy_child(mode: &str, xdg: &Path) {
    let bpf_arch = custom_arch_id_from_language("BPF:LE:32:default");
    let specs_dir = xdg.join("gndli/specs");
    match mode {
        "secure" => {
            let sess = ProjectSession::new();
            sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
            let (_rep, loaded, note) = sess
                .load_binary_bytes(&[0u8; 8], &raw_opts(bpf_arch), true)
                .expect("load bpf");
            assert!(!loaded);
            assert!(note.is_some());
            let err = sess.ensure_isa().expect_err("secure must block autofetch");
            assert!(
                matches!(err, AgentError::NoIsaLoaded(ref m) if m.contains("--secure")),
                "err={err}"
            );
            let mut world = WorldIsaCache::with_sandbox(None, None, SandboxMode::Secure);
            assert!(world.resolve("BPF:LE:32:default").is_err());
            assert!(!specs_dir.exists(), "secure must not write XDG specs");
        }
        "offline" | "no_auto" => {
            let sess = ProjectSession::new();
            let (_rep, loaded, _note) = sess
                .load_binary_bytes(&[0u8; 8], &raw_opts(bpf_arch), true)
                .expect("load bpf");
            assert!(!loaded);
            let err = sess.ensure_isa().expect_err("offline must block autofetch");
            assert!(
                matches!(err, AgentError::NoIsaLoaded(ref m) if m.contains("GONDELI_OFFLINE")),
                "err={err}"
            );
            let mut world = WorldIsaCache::new(None, None);
            assert!(world.resolve("BPF:LE:32:default").is_err());
            assert!(!specs_dir.exists(), "{mode} must not write XDG specs");
        }
        "explicit_empty" => {
            let explicit = PathBuf::from(std::env::var_os(CHILD_EXPLICIT_ENV).expect("explicit"));
            let sess = ProjectSession::with_paths(Some(explicit.clone()), None);
            let (_rep, loaded, _note) = sess
                .load_binary_bytes(&[0u8; 8], &raw_opts(bpf_arch), true)
                .expect("load bpf");
            assert!(!loaded);
            assert!(sess.ensure_isa().is_err());
            let mut world = WorldIsaCache::new(Some(explicit), None);
            assert!(world.resolve("BPF:LE:32:default").is_err());
            assert!(
                !specs_dir.exists(),
                "explicit sleigh_dir must not autofetch"
            );
        }
        other => panic!("unknown mode {other}"),
    }
}

#[test]
fn agent_autofetch_respects_secure_offline_and_explicit_sleigh_dir() {
    if let Ok(mode) = std::env::var(CHILD_MODE_ENV) {
        let xdg = PathBuf::from(std::env::var_os(CHILD_XDG_ENV).expect("xdg"));
        run_policy_child(&mode, &xdg);
        return;
    }

    let root = make_tmp_dir("policy");
    let explicit = root.join("empty_sleigh");
    fs::create_dir_all(&explicit).expect("mkdir explicit");
    let dummy_url = format!("file://{}", root.join("mirror").display());
    for (mode, extra, exp) in [
        ("secure", vec![], None),
        ("offline", vec![(ENV_OFFLINE, "1")], None),
        ("no_auto", vec![(ENV_NO_AUTO_FETCH, "1")], None),
        ("explicit_empty", vec![], Some(explicit.as_path())),
    ] {
        let xdg = root.join(format!("xdg_{mode}"));
        spawn_child(
            "agent_autofetch_respects_secure_offline_and_explicit_sleigh_dir",
            mode,
            &xdg,
            Some(&dummy_url),
            &extra,
            exp,
        );
    }
    fs::remove_dir_all(&root).expect("cleanup");
}

fn run_e2e_child(mode: &str, xdg: &Path) {
    let bpf_arch = custom_arch_id_from_language("BPF:LE:32:default");
    let specs_dir = xdg.join("gndli/specs");
    match mode {
        "tamper" => {
            let sess = ProjectSession::new();
            let (_rep, loaded, note) = sess
                .load_binary_bytes(&[0u8; 8], &raw_opts(bpf_arch), true)
                .expect("load bpf");
            assert!(!loaded);
            let msg = note.expect("expected tamper note");
            assert!(
                msg.contains("BLAKE3") || msg.contains("auto-fetch"),
                "msg={msg}"
            );
            assert!(!specs_dir.exists(), "tamper must not leave files in XDG");
        }
        "ok" => {
            // 1. ProjectSession auto-fetches BPF and compiles `.slaspec` on the fly.
            let sess = ProjectSession::new();
            let (_rep, loaded, note) = sess
                .load_binary_bytes(&[0u8; 8], &raw_opts(bpf_arch), true)
                .expect("load bpf");
            assert!(loaded, "expected BPF auto-fetch, note={note:?}");
            let isa = sess.ensure_isa().expect("bpf isa");
            assert_eq!(isa.info().language_id, "BPF:LE:32:default");
            assert!(
                specs_dir
                    .join("BPF/data/languages/BPF_le.slaspec")
                    .is_file()
            );
            assert!(!specs_dir.join("BPF/data/languages/BPF_le.sla").exists());

            // 2. Bundled Tier-1 ISA (x86-64) still resolves cleanly after XDG dir exists!
            let x64_sess = ProjectSession::new();
            let (_r2, loaded_x64, note_x64) = x64_sess
                .load_binary_bytes(&[0xc3], &raw_opts(ArchId::X86_64), true)
                .expect("load x64");
            assert!(loaded_x64, "expected bundled x64, note={note_x64:?}");
            assert!(
                !specs_dir.join("x86").exists(),
                "bundled ISA must not fetch"
            );

            // 3. WorldIsaCache auto-fetches 6502 on demand into the same XDG store.
            let mut world = WorldIsaCache::new(None, None);
            let dec = world
                .resolve("6502:LE:16:default")
                .expect("world resolve 6502");
            assert_eq!(dec.isa_info().language_id, "6502:LE:16:default");
            assert!(specs_dir.join("6502/data/languages/6502.slaspec").is_file());
        }
        other => panic!("unknown e2e mode {other}"),
    }
}

#[test]
fn agent_autofetch_end_to_end_with_file_mirror() {
    if let Ok(mode) = std::env::var(CHILD_MODE_ENV) {
        let xdg = PathBuf::from(std::env::var_os(CHILD_XDG_ENV).expect("xdg"));
        run_e2e_child(&mode, &xdg);
        return;
    }

    let Some(src_procs) = host_processors_dir() else {
        return;
    };
    let root = make_tmp_dir("e2e");
    let mirror = root.join("mirror");
    for fam in ["BPF", "6502"] {
        copy_dir_without_sla(
            &src_procs.join(fam).join("data").join("languages"),
            &mirror.join(fam).join("data").join("languages"),
        );
    }

    let bad_mirror = root.join("bad_mirror");
    copy_dir_without_sla(
        &src_procs.join("BPF/data/languages"),
        &bad_mirror.join("BPF/data/languages"),
    );
    let pspec = bad_mirror.join("BPF/data/languages/BPF.pspec");
    let mut bytes = fs::read(&pspec).expect("read pspec");
    bytes[0] ^= 0x01;
    fs::write(&pspec, &bytes).expect("write tampered pspec");

    let bad_url = format!("file://{}", bad_mirror.display());
    spawn_child(
        "agent_autofetch_end_to_end_with_file_mirror",
        "tamper",
        &root.join("xdg_tamper"),
        Some(&bad_url),
        &[],
        None,
    );

    let ok_url = format!("file://{}", mirror.display());
    spawn_child(
        "agent_autofetch_end_to_end_with_file_mirror",
        "ok",
        &root.join("xdg_ok"),
        Some(&ok_url),
        &[],
        None,
    );

    // Also verify `--secure` blocks auto-fetch even when pointed at the valid mirror!
    spawn_child(
        "agent_autofetch_respects_secure_offline_and_explicit_sleigh_dir",
        "secure",
        &root.join("xdg_secure_valid"),
        Some(&ok_url),
        &[],
        None,
    );

    fs::remove_dir_all(&root).expect("cleanup");
}
