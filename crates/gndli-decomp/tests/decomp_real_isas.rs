//! Real 4-ISA end-to-end decompilation tests across `eval/corpus_out/`.
//!
//! Gracefully skipped when `GONDELI_SLEIGH_DIR` is unset or `eval/corpus_out/` is absent.
//! Compiles and drops each ISA sequentially so peak RSS stays well below 1,024 MiB.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gndli_core::Perms;
use gndli_decomp::{DecompileConfig, Decompiler, ExportConfig, classify_exemption, export_tu};
use gndli_lift::{Lifter, LruLiftCache, lift_function};
use gndli_loader::{LoadOptions, load_file};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

struct ArchTarget {
    tag: &'static str,
    lang_id: &'static str,
    compiler_id: Option<&'static str>,
    corpus_dir: &'static str,
}

const TARGETS: &[ArchTarget] = &[
    ArchTarget {
        tag: "x86_64",
        lang_id: "x86:LE:64:default",
        compiler_id: Some("gcc"),
        corpus_dir: "gcc",
    },
    ArchTarget {
        tag: "aarch64",
        lang_id: "AARCH64:LE:64:v8A",
        compiler_id: Some("default"),
        corpus_dir: "aarch64-linux-gnu-gcc",
    },
    ArchTarget {
        tag: "arm",
        lang_id: "ARM:LE:32:v8",
        compiler_id: Some("default"),
        corpus_dir: "arm-linux-gnueabihf-gcc",
    },
    ArchTarget {
        tag: "riscv64",
        lang_id: "RISCV:LE:64:default",
        compiler_id: Some("default"),
        corpus_dir: "riscv64-linux-gnu-gcc",
    },
];

fn load_isa(registry: &LanguageRegistry, target: &ArchTarget) -> Arc<CompiledIsa> {
    let isa = match registry.load_language(target.lang_id, target.compiler_id) {
        Ok(c) => c,
        Err(_err) => registry
            .load_language(target.lang_id, None)
            .expect("load language with default compiler"),
    };
    Arc::new(isa)
}

#[test]
fn decompile_real_four_isas_corpus() {
    let Ok(sleigh_dir) = std::env::var("GONDELI_SLEIGH_DIR") else {
        return;
    };
    let sleigh_path = PathBuf::from(sleigh_dir);
    if !sleigh_path.is_dir() {
        return;
    }
    let corpus_root = repo_root().join("eval").join("corpus_out");
    if !corpus_root.is_dir() {
        return;
    }

    let mut registry = LanguageRegistry::new();
    let count = registry
        .scan_processors_dir(&sleigh_path)
        .expect("scan Processors dir");
    assert!(count > 0);

    let bins = [
        "01_control_flow.elf",
        "02_loops.elf",
        "03_switches.elf",
        "04_nested_structs.elf",
        "10_recursion.elf",
        "13_cff_obfuscated.elf",
        "14_crypto_crc_tea.elf",
    ];
    let has_gcc = Command::new("gcc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    let mut total_decompiled = 0usize;
    let mut total_loc = 0u64;

    for target in TARGETS {
        let isa = load_isa(&registry, target);
        let lifter = Lifter::from_compiled_isa(Arc::clone(&isa), LruLiftCache::new(65_536));
        let decompiler = Decompiler::new(DecompileConfig::default());

        for bin_name in bins {
            let elf_path = corpus_root
                .join(target.corpus_dir)
                .join("O2")
                .join(bin_name);
            if !elf_path.is_file() {
                continue;
            }
            let (db, _rep) = load_file(&elf_path, &LoadOptions::default()).expect("load ELF");
            let view = db.view();

            let mut lifted = BTreeMap::new();
            for f in view.functions() {
                if classify_exemption(f, &view).is_some() {
                    continue;
                }
                if !view
                    .segment_at(f.entry)
                    .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                {
                    continue;
                }
                if let Ok(lf) = lift_function(&lifter, &view, f.entry, None)
                    && !lf.blocks.is_empty()
                {
                    lifted.insert(f.entry, lf);
                }
            }
            assert!(
                !lifted.is_empty(),
                "{}/{}: expected at least one lifted user function",
                target.tag,
                bin_name
            );

            let out1 = decompiler
                .decompile_program_wavefront(&lifted, &isa, &view)
                .expect("decompile wavefront");
            let out2 = decompiler
                .decompile_program_wavefront(&lifted, &isa, &view)
                .expect("decompile wavefront (determinism check)");

            assert_eq!(out1.len(), lifted.len());
            for (&addr, r1) in &out1 {
                let r2 = &out2[&addr];
                assert_eq!(r1.c_code, r2.c_code, "C determinism mismatch at {addr}");
                assert_eq!(
                    r1.rs_code, r2.rs_code,
                    "Rust determinism mismatch at {addr}"
                );
                assert!(r1.source_map.is_valid(r1.c_code.len()));
                assert!(!r1.c_code.trim().is_empty());
                total_decompiled += 1;
                total_loc += u64::from(r1.metrics.loc);
            }

            if has_gcc && target.tag == "x86_64" && bin_name == "01_control_flow.elf" {
                let asts: Vec<_> = out1.values().map(|o| o.ast.clone()).collect();
                let tu = export_tu(&view, &asts, &ExportConfig::default()).expect("export TU");
                let tmp = std::env::temp_dir()
                    .join(format!("gndli_real_x86_cf_{}.c", std::process::id()));
                std::fs::write(&tmp, &tu.source).expect("write temp C");
                let gcc_out = Command::new("gcc")
                    .args(["-std=c11", "-fsyntax-only"])
                    .arg(&tmp)
                    .output()
                    .expect("run gcc");
                let _rm = std::fs::remove_file(&tmp);
                assert!(
                    gcc_out.status.success(),
                    "gcc syntax-only failed on exported 01_control_flow:\n{}",
                    String::from_utf8_lossy(&gcc_out.stderr)
                );
            }
        }
    }

    assert!(
        total_decompiled >= 20,
        "expected >= 20 real functions decompiled, got {total_decompiled}"
    );
    assert!(total_loc > 0);
}
