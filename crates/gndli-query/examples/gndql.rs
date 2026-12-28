//! CLI helper for running `GNDQL` queries, CWE scans, bounded concolic exploration, and F0
//! verification against binaries (or standalone `GNDQL` programs).
//!
//! Usage:
//! `gndql [--query <src|@file>] [--cwe-scan] [--promote-f3] [--binary <path>]`
//! `      [--processors-dir <dir>] [--cache <file|dir>] [--lang <id>] [--compiler <id>]`
//! `      [--func <name|addr|all>] [--symbex-target <0xaddr>] [--z3] [--z3-path <path>]`
//! `      [--verify-f0] [--json]`

#[cfg(target_arch = "wasm32")]
fn main() {
    println!("gndql example is only supported on host targets");
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;

    use gndli_core::{Address, DEFAULT_RAM_SPACE, Perms};
    use gndli_decomp::{F0Accounting, F0Entry, F0Status, classify_exemption, sanitize_c_ident};
    use gndli_ir::{MidFunc, OptConfig, build_mid_func};
    use gndli_lift::{Lifter, LruLiftCache, lift_function};
    use gndli_loader::{LoadOptions, load_file};
    use gndli_query::{
        ConcolicConfig, ConcolicEngine, ConcolicReport, CpgSlice, CpgSliceConfig, FactStore,
        Finding, PromotionConfig, PromotionResult, PureRustBvSolver, QueryBudget, QueryResult,
        RungOutcome, SymSolver, SymTarget, Z3CliSolver, cpg_seeds_at_addr, extract_cpg_slice,
        extract_facts_with_isa, promote_cwe_findings, run_cwe_suite, run_query, verify_f0,
    };
    use gndli_sleigh::{CompiledIsa, LanguageRegistry};
    use serde::Serialize;

    #[derive(Serialize)]
    struct CliOutput {
        #[serde(skip_serializing_if = "Option::is_none")]
        binary: Option<String>,
        fact_count: usize,
        fact_digest: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        queries: Vec<QueryResult>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        findings: Vec<Finding>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        promotions: Vec<PromotionResult>,
        #[serde(skip_serializing_if = "Option::is_none")]
        symbex: Option<ConcolicReport>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cpg_slice: Option<CpgSlice>,
        #[serde(skip_serializing_if = "Option::is_none")]
        f0: Option<RungOutcome>,
    }

    let mut query_arg: Option<String> = None;
    let mut cwe_scan = false;
    let mut promote_f3 = false;
    let mut binary: Option<PathBuf> = None;
    let mut processors_dir: Option<PathBuf> = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from);
    let mut cache_path: Option<PathBuf> = None;
    let mut lang: Option<String> = None;
    let mut compiler: Option<String> = None;
    let mut func_sel = "all".to_string();
    let mut symbex_target: Option<u64> = None;
    let mut cpg_slice_target: Option<u64> = None;
    let mut use_z3 = false;
    let mut z3_path = "z3".to_string();
    let mut do_verify_f0 = false;
    let mut json_mode = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--query" => query_arg = Some(args.next().ok_or("missing --query")?),
            "--cwe-scan" => cwe_scan = true,
            "--promote-f3" => promote_f3 = true,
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
            "--symbex-target" => {
                let raw = args.next().ok_or("missing --symbex-target")?;
                let parsed = parse_hex_or_dec(&raw)?;
                symbex_target = Some(parsed);
            }
            "--cpg-slice" => {
                let raw = args.next().ok_or("missing --cpg-slice")?;
                let parsed = parse_hex_or_dec(&raw)?;
                cpg_slice_target = Some(parsed);
            }
            "--z3" => use_z3 = true,
            "--z3-path" => {
                use_z3 = true;
                z3_path = args.next().ok_or("missing --z3-path")?;
            }
            "--verify-f0" => do_verify_f0 = true,
            "--json" => json_mode = true,
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }

    let mut mid_funcs: Vec<MidFunc> = Vec::new();
    let mut store = FactStore::default();
    let mut binary_label: Option<String> = None;
    let mut f0_outcome: Option<RungOutcome> = None;
    let mut loaded_db: Option<gndli_core::ProgramDb> = None;
    let mut loaded_isa: Option<Arc<CompiledIsa>> = None;

    if let Some(ref bin_path) = binary {
        binary_label = Some(
            bin_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("binary")
                .to_string(),
        );
        let (db, _report) = load_file(bin_path, &LoadOptions::default())?;
        let view = db.view();
        let (inferred_lang, inferred_cc) = infer_lang_id(view.arch());
        let lang_id = lang.clone().unwrap_or(inferred_lang);
        let default_cc = compiler.as_deref().or(inferred_cc);
        let cc_tag = default_cc.unwrap_or("none").replace(':', "_");
        let isa = if let Some(ref dir) = processors_dir
            && let Some(ref cp) = cache_path
            && (cp.is_dir() || (cp.extension().is_none() && !cp.is_file()))
        {
            match LanguageRegistry::load_or_refresh_cached(dir, cp, &lang_id, default_cc) {
                Ok(c) => c,
                Err(_err) => LanguageRegistry::load_or_refresh_cached(dir, cp, &lang_id, None)?,
            }
        } else {
            let resolved_cache = cache_path.as_ref().map(|cp| {
                if cp.is_dir() || (cp.extension().is_none() && !cp.is_file()) {
                    let v4 = cp.join(format!(
                        "{}__{}.gndli-isa",
                        lang_id.replace(':', "_"),
                        default_cc.unwrap_or("default").replace(':', "_")
                    ));
                    if v4.is_file() {
                        v4
                    } else {
                        cp.join(format!("{}__{cc_tag}.gisa", lang_id.replace(':', "_")))
                    }
                } else {
                    cp.clone()
                }
            });
            if let Some(ref cp) = resolved_cache
                && cp.is_file()
            {
                let cached = CompiledIsa::from_bytes(&fs::read(cp)?)?;
                if let Some(ref dir) = processors_dir
                    && cached.backend_tag() != gndli_sleigh::sla_v4::SLA_V4_BACKEND_TAG
                {
                    let mut reg = LanguageRegistry::new();
                    let _count = reg.scan_processors_dir(dir)?;
                    if reg.has_sla_file(&lang_id) {
                        let compiled = match reg.load_language(&lang_id, default_cc) {
                            Ok(c) => c,
                            Err(_err) => reg.load_language(&lang_id, None)?,
                        };
                        fs::write(cp, compiled.to_bytes()?)?;
                        compiled
                    } else {
                        cached
                    }
                } else {
                    cached
                }
            } else {
                let dir = processors_dir
                    .as_ref()
                    .ok_or("set --processors-dir or GONDELI_SLEIGH_DIR")?;
                let mut reg = LanguageRegistry::new();
                let _count = reg.scan_processors_dir(dir)?;
                let compiled = match reg.load_language(&lang_id, default_cc) {
                    Ok(c) => c,
                    Err(_err) => reg.load_language(&lang_id, None)?,
                };
                if let Some(ref cp) = resolved_cache {
                    if let Some(parent) = cp.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(cp, compiled.to_bytes()?)?;
                }
                compiled
            }
        };
        let isa_arc = Arc::new(isa);
        let lifter = Lifter::from_compiled_isa(Arc::clone(&isa_arc), LruLiftCache::new(65_536));
        let opt_cfg = OptConfig {
            verify_after_build: false,
            enable_egraph: false,
            ..OptConfig::default()
        };

        let target_addr_filter = if func_sel.starts_with("0x") || func_sel.starts_with("0X") {
            Some(parse_hex_or_dec(&func_sel)?)
        } else {
            None
        };
        let mut selected: Vec<Address> = Vec::new();
        for f in view.functions() {
            let wanted = if func_sel == "all" {
                classify_exemption(f, &view).is_none()
            } else if let Some(a) = target_addr_filter {
                f.entry.offset == a
            } else {
                f.name == func_sel
            };
            if wanted
                && view
                    .segment_at(f.entry)
                    .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
            {
                selected.push(f.entry);
            }
        }
        selected.sort();
        selected.dedup();

        let mut lifted_addrs = BTreeMap::new();
        for entry in selected {
            if let Ok(lf) = lift_function(&lifter, &view, entry, None)
                && !lf.blocks.is_empty()
                && let Ok(mf) = build_mid_func(&lf, &isa_arc, &view, &opt_cfg)
            {
                lifted_addrs.insert(entry, mf.name.clone());
                mid_funcs.push(mf);
            }
        }
        let pairs: Vec<(&MidFunc, Option<&gndli_decomp::DecompileOutput>)> =
            mid_funcs.iter().map(|m| (m, None)).collect();
        store = extract_facts_with_isa(&view, Some(&isa_arc), &pairs);

        if do_verify_f0 {
            let mut accounting = F0Accounting::default();
            for f in view.functions() {
                let status = if let Some(sym) = lifted_addrs.get(&f.entry) {
                    F0Status::Exported {
                        symbol: sanitize_c_ident(sym, &format!("sub_{:x}", f.entry.offset)),
                    }
                } else if let Some((kind, evidence)) = classify_exemption(f, &view) {
                    F0Status::Exempt { kind, evidence }
                } else {
                    // Omit unlifted non-exempt functions so `verify_f0` fails honestly.
                    continue;
                };
                accounting.entries.insert(
                    f.id,
                    F0Entry {
                        func_id: f.id,
                        name: f.name.clone(),
                        entry: f.entry,
                        status,
                    },
                );
            }
            f0_outcome = Some(verify_f0(&view, &accounting));
        }
        drop(view);
        loaded_db = Some(db);
        loaded_isa = Some(isa_arc);
    }

    let budget = QueryBudget::default();
    let mut queries = Vec::new();
    if let Some(ref q) = query_arg {
        let src = if let Some(path) = q.strip_prefix('@') {
            fs::read_to_string(path)?
        } else {
            q.clone()
        };
        queries = run_query(&store, &src, &budget)?;
    }

    let mut findings = if cwe_scan {
        run_cwe_suite(&store, &budget)?
    } else {
        Vec::new()
    };

    let mut promotions = Vec::new();
    if promote_f3
        && !findings.is_empty()
        && let (Some(db), Some(isa_arc)) = (&loaded_db, &loaded_isa)
    {
        let solver: Box<dyn SymSolver> = if use_z3 {
            Box::new(Z3CliSolver::new(&z3_path))
        } else {
            Box::new(PureRustBvSolver::default())
        };
        let view = db.view();
        let refs: Vec<&MidFunc> = mid_funcs.iter().collect();
        promotions = promote_cwe_findings(
            &view,
            isa_arc,
            &refs,
            &findings,
            solver.as_ref(),
            &PromotionConfig::default(),
        );
        findings = promotions.iter().map(|p| p.finding.clone()).collect();
    }

    let symbex = if let Some(tgt_off) = symbex_target {
        let solver: Box<dyn SymSolver> = if use_z3 {
            Box::new(Z3CliSolver::new(&z3_path))
        } else {
            Box::new(PureRustBvSolver::default())
        };
        let engine = ConcolicEngine::new(ConcolicConfig::default());
        let tgt = SymTarget::Site(Address::new(DEFAULT_RAM_SPACE, tgt_off));
        let mut combined = None;
        for mf in &mid_funcs {
            let covers = mf
                .blocks
                .values()
                .any(|b| b.origin_range.start <= tgt_off && tgt_off < b.origin_range.end);
            if covers || mid_funcs.len() == 1 {
                let rep = engine.explore(mf, tgt, solver.as_ref())?;
                combined = Some(rep);
                break;
            }
        }
        combined
    } else {
        None
    };

    let cpg_slice = cpg_slice_target.and_then(|tgt_off| {
        let cfg = CpgSliceConfig::default();
        for mf in &mid_funcs {
            let addr = Address::new(mf.default_space, tgt_off);
            let seeds = cpg_seeds_at_addr(mf, addr);
            if !seeds.is_empty() {
                return Some(extract_cpg_slice(mf, &seeds, &cfg));
            }
        }
        None
    });

    let digest = store.digest();
    let mut digest_hex = String::with_capacity(64);
    for b in digest {
        use core::fmt::Write as _;
        let _w = write!(digest_hex, "{b:02x}");
    }

    if json_mode {
        let out = CliOutput {
            binary: binary_label,
            fact_count: store.len(),
            fact_digest: digest_hex,
            queries,
            findings,
            promotions,
            symbex,
            cpg_slice,
            f0: f0_outcome,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("facts: {} (digest {})", store.len(), &digest_hex[..16]);
        for qr in &queries {
            println!("columns: {}", qr.columns.join(", "));
            for row in &qr.rows {
                let vals: Vec<String> = row.iter().map(ToString::to_string).collect();
                println!("  {}", vals.join("\t"));
            }
        }
        for f in &findings {
            println!(
                "[{}][{}][{}] {} (fn={})",
                f.fidelity, f.severity, f.rule_id, f.message, f.func_addr
            );
        }
        if let Some(ref rep) = symbex {
            println!(
                "symbex: paths={} witnesses={} exhausted={}",
                rep.paths_explored,
                rep.witnesses.len(),
                rep.budget_exhausted
            );
            for w in &rep.witnesses {
                println!("  witness: {:?}", w.model);
            }
        }
        if let Some(ref slice) = cpg_slice {
            println!(
                "cpg_slice: func={} nodes={} edges={} truncated={}",
                slice.func_addr,
                slice.nodes.len(),
                slice.edges.len(),
                slice.truncated
            );
        }
        if let Some(ref f0) = f0_outcome {
            println!("F0: {:?}", f0.status);
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_hex_or_dec(s: &str) -> Result<u64, std::num::ParseIntError> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse::<u64>()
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
