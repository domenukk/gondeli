// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13B regression tests for the compiled-in Tier-1 `gndli-specs` fallback: in-memory
//! `.sla` v4 decoding for every bundled processor, `ProjectSession` auto-ISA loading with no
//! SLEIGH directory (including `--secure`), zero host writes, and preserved explicit overrides.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::gndli_loader::{BinaryFormat, LoadOptions};
use gndli_agent::session::{
    bundled_has_language, bundled_language_ids, bundled_resolve_language_id, bundled_specs_enabled,
    discover_xdg_specs_dir, load_bundled_isa,
};
use gndli_agent::{AgentError, ProjectSession, SandboxMode};
use gndli_core::ArchId;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// One representative language per bundled `.sla` file.
const PRIMARY_SLA_LANGS: &[&str] = &[
    "x86:LE:64:default",
    "x86:LE:32:default",
    "AARCH64:LE:64:v8A",
    "AARCH64:BE:64:v8A",
    "ARM:LE:32:v8",
    "ARM:LE:32:v8-m",
    "ARM:LE:32:v7",
    "RISCV:LE:32:default",
    "RISCV:LE:64:default",
    "MIPS:LE:32:default",
    "MIPS:BE:32:default",
    "MIPS:LE:64:default",
    "MIPS:BE:64:default",
];

fn temp_dir(tag: &str) -> PathBuf {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w13b_specs_{tag}_{}_{seq}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clear stale temp dir");
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// `true` when the host environment provides any SLEIGH directory that outranks the bundle.
fn host_specs_present() -> bool {
    ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"]
        .iter()
        .any(|var| std::env::var_os(var).is_some_and(|v| !v.is_empty()))
        || discover_xdg_specs_dir().is_some()
}

fn raw_opts(arch: ArchId) -> LoadOptions {
    LoadOptions {
        arch: Some(arch),
        base_addr: Some(0x1000),
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    }
}

#[test]
fn bundled_catalog_decodes_every_tier1_sla_in_memory() {
    assert!(bundled_specs_enabled());
    let ids = bundled_language_ids();
    assert!(ids.windows(2).all(|w| w[0] < w[1]), "ids must be sorted");
    for lang in PRIMARY_SLA_LANGS {
        assert!(bundled_has_language(lang), "{lang} missing from bundle");
        assert!(ids.contains(lang));
        let isa = load_bundled_isa(lang, None).expect("decode bundled sla");
        assert_eq!(isa.info().language_id, *lang);
        assert!(!isa.info().registers.is_empty(), "{lang} has no registers");
        let again = load_bundled_isa(lang, None).expect("cached bundled sla");
        assert!(Arc::ptr_eq(&isa, &again), "{lang} must be shared");
    }

    // Unknown compiler IDs fall back to the language's default compiler.
    let gcc = load_bundled_isa("x86:LE:64:default", Some("gcc")).expect("gcc cspec");
    assert_eq!(gcc.info().language_id, "x86:LE:64:default");
    let fallback = load_bundled_isa("x86:LE:64:default", Some("no-such-cc")).expect("default cc");
    assert_eq!(fallback.info().language_id, "x86:LE:64:default");

    // Alias resolution by case-insensitive ID and processor name.
    assert_eq!(
        bundled_resolve_language_id("aarch64:le:64:v8a"),
        Some("AARCH64:LE:64:v8A")
    );
    assert!(bundled_resolve_language_id("RISCV").is_some());
    assert_eq!(bundled_resolve_language_id("z80:LE:16:default"), None);

    // Non-Tier-1 languages fail cleanly instead of touching the filesystem.
    assert!(!bundled_has_language("z80:LE:16:default"));
    assert!(matches!(
        load_bundled_isa("z80:LE:16:default", None),
        Err(AgentError::NoIsaLoaded(_))
    ));
}

#[test]
fn session_auto_loads_bundled_isa_without_host_specs_or_writes() {
    if host_specs_present() {
        return;
    }
    let cache = temp_dir("cache");
    // push rbp; mov rbp, rsp; ret
    let code = [0x55u8, 0x48, 0x89, 0xe5, 0xc3];
    for mode in [SandboxMode::Standard, SandboxMode::Secure] {
        let session = ProjectSession::with_paths(None, Some(cache.clone()));
        session.set_sandbox_mode(mode).expect("sandbox mode");
        let (_report, isa_loaded, note) = session
            .load_binary_bytes(&code, &raw_opts(ArchId::X86_64), true)
            .expect("load raw x86-64");
        assert!(isa_loaded, "mode={mode:?} note={note:?}");
        assert!(note.is_none(), "mode={mode:?} note={note:?}");
        let isa = session.ensure_isa().expect("ensure isa");
        assert_eq!(isa.info().language_id, "x86:LE:64:default");
    }
    // The bundle is decoded from read-only memory: no `.gisa` cache files are written.
    let written: Vec<_> = fs::read_dir(&cache).expect("read cache dir").collect();
    assert!(written.is_empty(), "unexpected cache writes: {written:?}");
    fs::remove_dir_all(&cache).expect("cleanup");

    // AArch64 / RISC-V / MIPS raw images resolve through the same fallback.
    for (arch, code, lang) in [
        (
            ArchId::Aarch64,
            vec![0xc0, 0x03, 0x5f, 0xd6],
            "AARCH64:LE:64:v8A",
        ),
        (
            ArchId::Riscv64,
            vec![0x67, 0x80, 0x00, 0x00],
            "RISCV:LE:64:default",
        ),
    ] {
        let session = ProjectSession::with_paths(None, None);
        let (_report, isa_loaded, note) = session
            .load_binary_bytes(&code, &raw_opts(arch), true)
            .expect("load raw image");
        assert!(isa_loaded, "{lang}: note={note:?}");
        assert_eq!(session.ensure_isa().expect("isa").info().language_id, lang);
    }
}

#[test]
fn explicit_invalid_sleigh_dir_still_fails_without_bundled_fallback() {
    let base = temp_dir("missing");
    let missing = base.join("does_not_exist");
    let session = ProjectSession::with_paths(Some(missing), None);
    let (_report, isa_loaded, note) = session
        .load_binary_bytes(&[0xc3], &raw_opts(ArchId::X86_64), true)
        .expect("load raw x86-64");
    assert!(!isa_loaded);
    let note = note.expect("missing-dir note");
    assert!(note.contains("does not exist"), "note={note}");
    assert!(session.ensure_isa().is_err());
    fs::remove_dir_all(&base).expect("cleanup");
}
