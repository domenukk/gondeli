// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exhaustive Ghidra 12.2 `.sla` v4 `LanguageRegistry` verification matrix.
//!
//! Scans `GONDELI_GHIDRA_SLA_DIR` via [`gndli_sleigh::LanguageRegistry`], loads every registered
//! language ID (and every declared `.cspec` compiler spec for that language) backed by a `.sla`
//! file, verifies it loaded through the `.sla` v4 backend (never silently falling back), checks
//! basic ISA metadata invariants, and drops each [`gndli_sleigh::CompiledIsa`] immediately so
//! peak RSS stays comfortably below `512 MiB`.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::{Path, PathBuf};

use gndli_sleigh::sla_v4::SLA_V4_BACKEND_TAG;
use gndli_sleigh::{CompileConfig, CompiledIsa, LanguageRegistry, infer_arch_id};

fn collect_sla_paths(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_err) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("sla") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

#[derive(Debug)]
struct LangFailure {
    language_id: String,
    reason: String,
}

#[derive(Debug)]
struct CspecFailure {
    language_id: String,
    compiler_id: String,
    reason: String,
}

#[derive(Debug, Default)]
struct LoadSummary {
    total_lang_ids: usize,
    with_sla_lang_ids: usize,
    without_sla_lang_ids: usize,
    loaded_lang_ids: usize,
    failed_lang_ids: Vec<LangFailure>,
    total_cspec_pairs: usize,
    loaded_cspec_pairs: usize,
    failed_cspec_pairs: Vec<CspecFailure>,
    unique_sla_loaded: BTreeSet<String>,
    processors_seen: BTreeSet<String>,
    fallback_lang_ids: Vec<String>,
    custom_arch_collisions: BTreeMap<u32, Vec<String>>,
}

#[test]
fn verify_all_ghidra_sla_v4_registry_languages() {
    let Some(dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let root = PathBuf::from(dir);
    assert!(
        root.is_dir(),
        "GONDELI_GHIDRA_SLA_DIR is not a directory: {}",
        root.display()
    );

    let disk_slas = collect_sla_paths(&root);
    let mut disk_dirs = BTreeSet::new();
    for p in &disk_slas {
        if let Ok(rel) = p.strip_prefix(&root)
            && let Some(first) = rel.components().next()
        {
            let _ins = disk_dirs.insert(first.as_os_str().to_string_lossy().into_owned());
        }
    }

    let mut reg = LanguageRegistry::new();
    let registered = reg
        .scan_processors_dir(&root)
        .expect("scan_processors_dir must succeed");
    assert!(registered > 0, "expected >= 1 registered language");

    let mut summary = LoadSummary::default();
    let mut without_sla_names = Vec::new();
    let defs: Vec<_> = reg.list().cloned().collect();
    summary.total_lang_ids = defs.len();

    for def in &defs {
        let _ins = summary.processors_seen.insert(def.processor.clone());
        let arch = infer_arch_id(def);
        if let gndli_core::ArchId::Custom(id) = arch {
            summary
                .custom_arch_collisions
                .entry(id)
                .or_default()
                .push(def.id.clone());
        }
        if !reg.has_sla_file(&def.id) {
            summary.without_sla_lang_ids += 1;
            without_sla_names.push(def.id.clone());
            continue;
        }
        summary.with_sla_lang_ids += 1;

        match reg.load_language(&def.id, None) {
            Ok(isa) => {
                if isa.backend_tag() != SLA_V4_BACKEND_TAG {
                    summary.fallback_lang_ids.push(format!(
                        "{} (backend={})",
                        def.id,
                        isa.backend_tag()
                    ));
                }
                let info = isa.info();
                assert!(
                    !info.spaces.is_empty(),
                    "{}: expected at least one address space",
                    def.id
                );
                assert_eq!(info.endian, def.endian, "{}: endian mismatch", def.id);
                summary.loaded_lang_ids += 1;
                let _s = summary.unique_sla_loaded.insert(def.sla_file.clone());
                drop(isa);
            }
            Err(err) => {
                summary.failed_lang_ids.push(LangFailure {
                    language_id: def.id.clone(),
                    reason: err.to_string(),
                });
            }
        }

        // Also validate every explicitly declared compiler spec (`.cspec`).
        for cc in &def.compilers {
            summary.total_cspec_pairs += 1;
            match reg.load_language(&def.id, Some(&cc.id)) {
                Ok(isa) => {
                    assert!(
                        !isa.info().spaces.is_empty(),
                        "{}@{}: invalid metadata",
                        def.id,
                        cc.id
                    );
                    summary.loaded_cspec_pairs += 1;
                    drop(isa);
                }
                Err(err) => {
                    summary.failed_cspec_pairs.push(CspecFailure {
                        language_id: def.id.clone(),
                        compiler_id: cc.id.clone(),
                        reason: err.to_string(),
                    });
                }
            }
        }
    }

    let collisions: Vec<_> = summary
        .custom_arch_collisions
        .iter()
        .filter(|(_, ids)| ids.len() > 1)
        .collect();

    let _summary_stats = (
        disk_slas.len(),
        disk_dirs.len(),
        summary.total_lang_ids,
        summary.processors_seen.len(),
        summary.with_sla_lang_ids,
        without_sla_names.len(),
        summary.loaded_lang_ids,
        summary.unique_sla_loaded.len(),
        summary.fallback_lang_ids.len(),
        summary.loaded_cspec_pairs,
        summary.total_cspec_pairs,
        collisions.len(),
    );

    assert!(
        summary.fallback_lang_ids.is_empty(),
        "unexpected .slaspec fallbacks: {:?}",
        summary.fallback_lang_ids
    );
    assert!(
        collisions.is_empty(),
        "BLAKE3 ArchId::Custom collisions: {collisions:?}"
    );
    assert!(
        summary.failed_lang_ids.is_empty(),
        "{} language ID(s) failed to load: {:?}",
        summary.failed_lang_ids.len(),
        summary
            .failed_lang_ids
            .iter()
            .map(|f| format!("{}: {}", f.language_id, f.reason))
            .collect::<Vec<_>>()
    );
    assert!(
        summary.failed_cspec_pairs.is_empty(),
        "{} (lang, cspec) pair(s) failed to load: {:?}",
        summary.failed_cspec_pairs.len(),
        summary
            .failed_cspec_pairs
            .iter()
            .map(|f| format!("{}@{}: {}", f.language_id, f.compiler_id, f.reason))
            .collect::<Vec<_>>()
    );
    // Also directly verify any `.sla` files on disk not referenced by an active `*.ldefs`
    // entry (e.g. legacy `avr8e.sla` / `CR16B.sla` in Ghidra 12.2) so all 137/137 `.sla`
    // files are exercised end-to-end.
    let mut unreferenced_loaded = Vec::new();
    let mut unreferenced_failed = Vec::new();
    for path in &disk_slas {
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if summary.unique_sla_loaded.contains(fname) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        match CompiledIsa::from_sla_path(path, CompileConfig::default()) {
            Ok(isa) => {
                assert_eq!(isa.backend_tag(), SLA_V4_BACKEND_TAG, "{rel}");
                assert!(!isa.info().spaces.is_empty(), "{rel}");
                unreferenced_loaded.push(rel);
                drop(isa);
            }
            Err(err) => {
                unreferenced_failed.push(LangFailure {
                    language_id: rel,
                    reason: err.to_string(),
                });
            }
        }
    }
    let total_sla_verified = summary.unique_sla_loaded.len() + unreferenced_loaded.len();
    assert_eq!(
        total_sla_verified,
        disk_slas.len(),
        "unreferenced .sla load mismatch: loaded={unreferenced_loaded:?}"
    );
    assert!(
        unreferenced_failed.is_empty(),
        "unreferenced .sla load failure(s): {unreferenced_failed:?}"
    );
    assert_eq!(total_sla_verified, disk_slas.len());
}
