//! CLI helper for decompiling functions from a binary with `gndli-decomp`.
//!
//! Usage:
//! `decompile --binary <path> [--processors-dir <dir>] [--cache <file|dir>]`
//! `          [--lang <id>] [--compiler <id>] [--func <name|addr|all>]`
//! `          [--format <c|rs|json|export-c>] [--out <dir>] [--prefix <str>]`
//!
//! Output in `--format json` and `--format export-c` is 100% deterministic (omits
//! wall-clock timestamps so consecutive runs are byte-identical).

#[cfg(target_arch = "wasm32")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("decompile example is only supported on host targets".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;

    use gndli_core::{Address, Perms};
    use gndli_decomp::{
        DecompMetrics, DecompileConfig, DecompileOutput, Decompiler, ExportConfig, ExportRsOptions,
        F0Status, SourceMap, StructuringStats, classify_exemption, export_rs_tu, export_tu,
    };
    use gndli_lift::{Lifter, LruLiftCache, lift_function};
    use gndli_loader::{LoadOptions, load_file};
    use gndli_sleigh::{CompiledIsa, LanguageRegistry};
    use serde::Serialize;

    #[derive(Serialize)]
    struct JsonFunc {
        name: String,
        address: u64,
        size: u64,
        c_code: String,
        rs_code: String,
        source_map: SourceMap,
        metrics: DecompMetrics,
        struct_stats: StructuringStats,
        diagnostics: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    }

    #[derive(Serialize)]
    struct JsonOutput {
        binary: String,
        functions: Vec<JsonFunc>,
    }

    #[derive(Serialize)]
    struct FlatF0Entry {
        func_id: u64,
        name: String,
        entry: u64,
        status: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        symbol: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        exemption_kind: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        evidence: Option<String>,
    }

    #[derive(Serialize)]
    struct FlatF0 {
        exported: usize,
        exempt: usize,
        entries: Vec<FlatF0Entry>,
    }

    let mut binary: Option<PathBuf> = None;
    let mut processors_dir: Option<PathBuf> = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from);
    let mut cache_path: Option<PathBuf> = None;
    let mut lang: Option<String> = None;
    let mut compiler: Option<String> = None;
    let mut func_sel = "all".to_string();
    let mut format = "c".to_string();
    let mut out_dir: Option<PathBuf> = None;
    let mut prefix: Option<String> = Some("gndli_".to_string());

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--binary" => binary = Some(PathBuf::from(args.next().ok_or("missing --binary")?)),
            "--processors-dir" => {
                processors_dir = Some(PathBuf::from(
                    args.next().ok_or("missing --processors-dir")?,
                ));
            }
            "--cache" => cache_path = Some(PathBuf::from(args.next().ok_or("missing --cache")?)),
            "--lang" => lang = Some(args.next().ok_or("missing --lang")?),
            "--compiler" => compiler = Some(args.next().ok_or("missing --compiler")?),
            "--func" => func_sel = args.next().ok_or("missing --func")?,
            "--format" => format = args.next().ok_or("missing --format")?,
            "--out" => out_dir = Some(PathBuf::from(args.next().ok_or("missing --out")?)),
            "--prefix" => {
                let p = args.next().ok_or("missing --prefix")?;
                prefix = if p.is_empty() { None } else { Some(p) };
            }
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }

    let bin_path = binary.ok_or("missing required --binary <path>")?;
    let (db, _report) = load_file(&bin_path, &LoadOptions::default())?;
    let view = db.view();

    let (lang_id, default_compiler) = match lang {
        Some(l) => (l, compiler.as_deref()),
        None => infer_lang_id(view.arch()),
    };

    let resolved_cache = cache_path.as_ref().map(|cp| {
        if cp.is_dir() || (cp.extension().is_none() && !cp.is_file()) {
            let safe = lang_id.replace(':', "_");
            cp.join(format!("{safe}.gisa"))
        } else {
            cp.clone()
        }
    });

    let isa = match (&resolved_cache, &processors_dir) {
        (Some(cp), Some(dir)) => {
            match LanguageRegistry::load_or_refresh_cached_at(dir, cp, &lang_id, default_compiler) {
                Ok(c) => c,
                Err(_err) => LanguageRegistry::load_or_refresh_cached_at(dir, cp, &lang_id, None)?,
            }
        }
        (Some(cp), None) if cp.is_file() => CompiledIsa::from_bytes(&fs::read(cp)?)?,
        _ => {
            let dir = processors_dir.ok_or("set --processors-dir or GONDELI_SLEIGH_DIR")?;
            let mut reg = LanguageRegistry::new();
            let _count = reg.scan_processors_dir(&dir)?;
            match reg.load_language(&lang_id, default_compiler) {
                Ok(c) => c,
                Err(_err) => reg.load_language(&lang_id, None)?,
            }
        }
    };

    let isa_arc = Arc::new(isa);
    let lifter = Lifter::from_compiled_isa(Arc::clone(&isa_arc), LruLiftCache::new(65_536));

    // Select target functions deterministically.
    let target_addr_filter = parse_optional_addr(&func_sel)?;
    let mut selected_entries: Vec<(Address, String, u64)> = Vec::new();
    for f in view.functions() {
        let matches = if func_sel == "all" {
            classify_exemption(f, &view).is_none()
        } else if let Some(a) = target_addr_filter {
            f.entry.offset == a
        } else {
            f.name == func_sel
        };
        if matches {
            let tgt_name = view
                .function_at(f.entry)
                .map_or_else(|| f.name.clone(), |func| func.name.clone());
            let is_exec = view
                .segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE));
            if is_exec {
                selected_entries.push((f.entry, tgt_name, f.size.unwrap_or(0)));
            }
        }
    }
    if selected_entries.is_empty()
        && let Some(a) = target_addr_filter
        && let Some(sp) = view.default_space()
    {
        selected_entries.push((Address::new(sp.id, a), format!("sub_{a:x}"), 0));
    }
    selected_entries.sort_by_key(|(addr, _, _)| *addr);
    selected_entries.dedup_by_key(|(addr, _, _)| *addr);

    let mut lifted_map = BTreeMap::new();
    let mut lift_errors: BTreeMap<Address, String> = BTreeMap::new();
    let mut meta_map: BTreeMap<Address, (String, u64)> = BTreeMap::new();
    for (entry, name, size) in selected_entries {
        meta_map.insert(entry, (name, size));
        match lift_function(&lifter, &view, entry, None) {
            Ok(lf) if !lf.blocks.is_empty() => {
                lifted_map.insert(entry, lf);
            }
            Ok(_) => {
                lift_errors.insert(entry, "lifted zero basic blocks".to_string());
            }
            Err(err) => {
                lift_errors.insert(entry, format!("lift failed: {err}"));
            }
        }
    }

    let cfg = DecompileConfig {
        emit_rust: format == "rs" || format == "json",
        ..DecompileConfig::default()
    };
    let decompiler = Decompiler::new(cfg);
    let results: BTreeMap<Address, DecompileOutput> =
        decompiler.decompile_program_wavefront(&lifted_map, &isa_arc, &view)?;

    match format.as_str() {
        "c" => {
            let mut text = String::new();
            for out in results.values() {
                text.push_str(&out.c_code);
                text.push('\n');
            }
            write_or_stdout(out_dir.as_deref(), "output.c", &text)?;
        }
        "rs" => {
            let mut text = String::new();
            for out in results.values() {
                text.push_str(&out.rs_code);
                text.push('\n');
            }
            write_or_stdout(out_dir.as_deref(), "output.rs", &text)?;
        }
        "json" => {
            let mut functions = Vec::new();
            for (addr, (name, size)) in &meta_map {
                if let Some(out) = results.get(addr) {
                    functions.push(JsonFunc {
                        name: name.clone(),
                        address: addr.offset,
                        size: *size,
                        c_code: out.c_code.clone(),
                        rs_code: out.rs_code.clone(),
                        source_map: out.source_map.clone(),
                        metrics: out.metrics.clone(),
                        struct_stats: out.struct_stats,
                        diagnostics: out
                            .diagnostics
                            .iter()
                            .map(|d| format!("[{}] {}", d.code, d.message))
                            .collect(),
                        error: None,
                    });
                } else {
                    functions.push(JsonFunc {
                        name: name.clone(),
                        address: addr.offset,
                        size: *size,
                        c_code: String::new(),
                        rs_code: String::new(),
                        source_map: SourceMap::default(),
                        metrics: DecompMetrics::default(),
                        struct_stats: StructuringStats::default(),
                        diagnostics: Vec::new(),
                        error: Some(
                            lift_errors
                                .get(addr)
                                .cloned()
                                .unwrap_or_else(|| "decompilation failed".to_string()),
                        ),
                    });
                }
            }
            let payload = JsonOutput {
                binary: bin_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("binary")
                    .to_string(),
                functions,
            };
            let json = serde_json::to_string(&payload)?;
            write_or_stdout(out_dir.as_deref(), "output.json", &format!("{json}\n"))?;
        }
        "export-c" => {
            let asts: Vec<_> = results.values().map(|o| o.ast.clone()).collect();
            let exp_cfg = ExportConfig {
                fn_prefix: prefix,
                standalone_source: true,
                ..ExportConfig::default()
            };
            let tu = export_tu(&view, &asts, &exp_cfg)?;
            let flat = FlatF0 {
                exported: tu.accounting.exported_count(),
                exempt: tu.accounting.exempt_count(),
                entries: tu
                    .accounting
                    .entries
                    .values()
                    .map(|e| match &e.status {
                        F0Status::Exported { symbol } => FlatF0Entry {
                            func_id: e.func_id.0,
                            name: e.name.clone(),
                            entry: e.entry.offset,
                            status: "exported",
                            symbol: Some(symbol.clone()),
                            exemption_kind: None,
                            evidence: None,
                        },
                        F0Status::Exempt { kind, evidence } => FlatF0Entry {
                            func_id: e.func_id.0,
                            name: e.name.clone(),
                            entry: e.entry.offset,
                            status: "exempt",
                            symbol: None,
                            exemption_kind: Some(format!("{kind:?}")),
                            evidence: Some(evidence.clone()),
                        },
                    })
                    .collect(),
            };
            let acct_json = serde_json::to_string_pretty(&flat)?;
            if let Some(dir) = out_dir {
                fs::create_dir_all(&dir)?;
                fs::write(dir.join("gndli_export.h"), &tu.header)?;
                fs::write(dir.join("gndli_export.c"), &tu.source)?;
                fs::write(dir.join("f0_accounting.json"), format!("{acct_json}\n"))?;
            } else {
                print!("{}", tu.source);
            }
        }
        "export-rs" => {
            let asts: Vec<_> = results.values().map(|o| o.ast.clone()).collect();
            let rs_opts = ExportRsOptions {
                fn_prefix: prefix,
                emit_main_wrapper: true,
                emit_globals: true,
            };
            let tu = export_rs_tu(&view, &asts, &rs_opts)?;
            let flat = FlatF0 {
                exported: tu.accounting.exported_count(),
                exempt: tu.accounting.exempt_count(),
                entries: tu
                    .accounting
                    .entries
                    .values()
                    .map(|e| match &e.status {
                        F0Status::Exported { symbol } => FlatF0Entry {
                            func_id: e.func_id.0,
                            name: e.name.clone(),
                            entry: e.entry.offset,
                            status: "exported",
                            symbol: Some(symbol.clone()),
                            exemption_kind: None,
                            evidence: None,
                        },
                        F0Status::Exempt { kind, evidence } => FlatF0Entry {
                            func_id: e.func_id.0,
                            name: e.name.clone(),
                            entry: e.entry.offset,
                            status: "exempt",
                            symbol: None,
                            exemption_kind: Some(format!("{kind:?}")),
                            evidence: Some(evidence.clone()),
                        },
                    })
                    .collect(),
            };
            let acct_json = serde_json::to_string_pretty(&flat)?;
            if let Some(dir) = out_dir {
                fs::create_dir_all(&dir)?;
                fs::write(dir.join("gndli_export.rs"), &tu.source)?;
                fs::write(dir.join("f0_accounting.json"), format!("{acct_json}\n"))?;
            } else {
                print!("{}", tu.source);
            }
        }
        other => {
            return Err(format!(
                "unknown --format `{other}` (expected c|rs|json|export-c|export-rs)"
            )
            .into());
        }
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn write_or_stdout(
    out_dir: Option<&std::path::Path>,
    filename: &str,
    content: &str,
) -> std::io::Result<()> {
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join(filename), content)
    } else {
        print!("{content}");
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_optional_addr(s: &str) -> Result<Option<u64>, std::num::ParseIntError> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map(Some)
    } else {
        Ok(None)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn infer_lang_id(arch: gndli_core::ArchId) -> (String, Option<&'static str>) {
    match arch {
        gndli_core::ArchId::X86_64 => ("x86:LE:64:default".to_string(), Some("gcc")),
        gndli_core::ArchId::X86 => ("x86:LE:32:default".to_string(), Some("gcc")),
        gndli_core::ArchId::Aarch64 => ("AARCH64:LE:64:v8A".to_string(), Some("default")),
        gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb => {
            ("ARM:LE:32:v8".to_string(), Some("default"))
        }
        gndli_core::ArchId::Riscv64 => ("RISCV:LE:64:default".to_string(), Some("default")),
        gndli_core::ArchId::Riscv32 => ("RISCV:LE:32:default".to_string(), Some("default")),
        other => (format!("{other:?}"), None),
    }
}
