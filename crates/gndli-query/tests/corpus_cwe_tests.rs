//! Optional real-corpus CWE scan test (runs when `GONDELI_SLEIGH_DIR` is set).

use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::Perms;
use gndli_decomp::classify_exemption;
use gndli_ir::{MidFunc, OptConfig, build_mid_func};
use gndli_lift::{Lifter, LruLiftCache, lift_function};
use gndli_loader::{LoadOptions, load_file};
use gndli_query::{Finding, FindingFidelity, QueryBudget, extract_facts_with_isa, run_cwe_suite};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

fn scan_binary(isa: &Arc<CompiledIsa>, bin: &std::path::Path) -> (Vec<Finding>, [u8; 32]) {
    let (db, _) = load_file(bin, &LoadOptions::default()).expect("load ELF");
    let view = db.view();
    let lifter = Lifter::from_compiled_isa(Arc::clone(isa), LruLiftCache::new(32_768));
    let opt_cfg = OptConfig {
        verify_after_build: false,
        enable_egraph: false,
        ..OptConfig::default()
    };
    let mut mids: Vec<MidFunc> = Vec::new();
    for f in view.functions() {
        if classify_exemption(f, &view).is_none()
            && view
                .segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
            && let Ok(lf) = lift_function(&lifter, &view, f.entry, None)
            && !lf.blocks.is_empty()
            && let Ok(mf) = build_mid_func(&lf, isa, &view, &opt_cfg)
        {
            mids.push(mf);
        }
    }
    let pairs: Vec<(&MidFunc, Option<&gndli_decomp::DecompileOutput>)> =
        mids.iter().map(|m| (m, None)).collect();
    let store = extract_facts_with_isa(&view, Some(isa), &pairs);
    let findings = run_cwe_suite(&store, &QueryBudget::default()).expect("cwe suite");
    (findings, store.digest())
}

#[test]
fn real_corpus_cwe_scan_when_sleigh_dir_set() {
    let Some(sleigh_dir) = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from) else {
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf();
    let corpus_dir = repo_root.join("eval/corpus_out/gcc/O0");
    if !corpus_dir.is_dir() {
        return;
    }

    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sleigh_dir,
            &cache_dir,
            "x86:LE:64:default",
            Some("gcc"),
        )
        .expect("load x86_64"),
    );

    let vuln_cases = [
        ("15_cwe121_stack_overflow.elf", "CWE-121"),
        ("16_cwe190_int_overflow.elf", "CWE-190"),
        ("17_cwe134_format_string.elf", "CWE-134"),
        ("18_cwe416_uaf_pattern.elf", "CWE-416"),
        ("19_cwe078_cmd_injection.elf", "CWE-078"),
    ];
    let core_cwes = ["CWE-121", "CWE-190", "CWE-134", "CWE-416", "CWE-078"];

    for (name, expected_cwe) in vuln_cases {
        let path = corpus_dir.join(name);
        if !path.is_file() {
            continue;
        }
        let (findings, d1) = scan_binary(&isa, &path);
        let (_findings2, d2) = scan_binary(&isa, &path);
        assert_eq!(d1, d2, "non-deterministic FactStore digest on {name}");
        for f in &findings {
            assert_eq!(f.fidelity, FindingFidelity::F1);
        }
        let matched: Vec<&str> = findings
            .iter()
            .filter(|f| core_cwes.contains(&f.rule_id.as_str()))
            .map(|f| f.rule_id.as_str())
            .collect();
        assert!(
            matched.contains(&expected_cwe),
            "expected {expected_cwe} on {name}, got {matched:?}"
        );
    }

    for clean in [
        "01_control_flow.elf",
        "02_loops.elf",
        "14_crypto_crc_tea.elf",
    ] {
        let path = corpus_dir.join(clean);
        if !path.is_file() {
            continue;
        }
        let (findings, _) = scan_binary(&isa, &path);
        let fp: Vec<&str> = findings
            .iter()
            .filter(|f| core_cwes.contains(&f.rule_id.as_str()))
            .map(|f| f.rule_id.as_str())
            .collect();
        assert!(fp.is_empty(), "false positive core CWE on {clean}: {fp:?}");
    }
}

#[test]
fn tail_call_double_free_o2_and_safe_variants() {
    let Some(sleigh_dir) = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from) else {
        return;
    };
    if !sleigh_dir.is_dir() {
        return;
    }
    let tmp = env::temp_dir().join(format!("gndli_query_tail_uaf_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let compile_ok = |name: &str, src: &str| -> Option<PathBuf> {
        let c_path = tmp.join(format!("{name}.c"));
        let bin_path = tmp.join(name);
        std::fs::write(&c_path, src).expect("write c");
        let status = match std::process::Command::new("gcc")
            .args([
                "-O2",
                "-fno-builtin",
                "-Wno-use-after-free",
                "-g",
                c_path.to_str().expect("utf8"),
                "-o",
                bin_path.to_str().expect("utf8"),
            ])
            .status()
        {
            Ok(st) => st,
            Err(_err) => return None,
        };
        status.success().then_some(bin_path)
    };

    let vuln_src = concat!(
        "#include <stdlib.h>\n",
        "__attribute__((noinline)) void dbl(int flag) {\n",
        "    int *p = (int *)malloc(16); if (!p) return; free(p); if (flag) free(p);\n",
        "}\n",
        "int main(int argc, char **argv) { (void)argv; dbl(argc > 99); return 0; }\n",
    );
    let safe_two_src = concat!(
        "#include <stdlib.h>\n",
        "__attribute__((noinline)) void two_free_safe(int *a, int *b) {\n",
        "    free(a); free(b);\n",
        "}\n",
        "__attribute__((noinline)) void two_malloc_safe(int flag) {\n",
        "    int *p = (int *)malloc(16); int *q = (int *)malloc(16);\n",
        "    free(p); if (flag) free(q); else free(q);\n",
        "}\n",
        "int main(int argc, char **argv) {\n",
        "    (void)argv; two_malloc_safe(argc);\n",
        "    two_free_safe(malloc(8), malloc(8)); return 0;\n",
        "}\n",
    );

    let Some(vuln_bin) = compile_ok("dbl_tail", vuln_src) else {
        let _rm = std::fs::remove_dir_all(&tmp);
        return;
    };
    let safe_bin = compile_ok("safe_tail", safe_two_src).expect("compile safe");

    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sleigh_dir,
            &cache_dir,
            "x86:LE:64:default",
            Some("gcc"),
        )
        .expect("load x86_64"),
    );

    let (vuln_findings, _) = scan_binary(&isa, &vuln_bin);
    assert!(
        vuln_findings.iter().any(|f| f.rule_id == "CWE-416"),
        "expected CWE-416 on O2 tail-call double-free, got {vuln_findings:?}"
    );
    let (safe_findings, _) = scan_binary(&isa, &safe_bin);
    let safe_uaf: Vec<&str> = safe_findings
        .iter()
        .filter(|f| f.rule_id == "CWE-416")
        .map(|f| f.message.as_str())
        .collect();
    assert!(
        safe_uaf.is_empty(),
        "unexpected CWE-416 FP on distinct-pointer tail frees: {safe_uaf:?}"
    );

    let _rm = std::fs::remove_dir_all(&tmp);
}
