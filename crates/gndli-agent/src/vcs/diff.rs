//! 4-layer revision diff (`diff-rev`):
//!
//! - **Layer 1:** TOML shard delta (added/removed/modified shard paths & table keys)
//! - **Layer 2:** `ProgramDb` semantic delta (added/removed/renamed functions, symbols, comments,
//!   and struct layout drift via [`gndli_loader::analyze_struct_drift`])
//! - **Layer 3:** optional Mid-IR / SSA delta (allowed under `--no-decompile`)
//! - **Layer 4:** optional decompiled C11 / Rust delta (rejected with `PolicyDenied` when
//!   [`AnalysisPolicy::allow_decompile`] is `false`!)

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_core::{AnalysisPolicy, ProgramError, ProgramView};
use gndli_ir::IrFormatOptions;
pub use gndli_loader::unified_line_diff;
use gndli_loader::{StructDriftEntry, analyze_struct_drift, types_optionally_equal};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::session::ProjectSession;
use crate::session_ir::IrOutputMode;
use crate::vcs::layout::{ShardTree, deserialize_tree_to_program_with_options, parse_shard_toml};

/// Options controlling [`diff_revisions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionDiffOptions {
    /// Include Layer 3 Mid-IR / SSA unified diff (allowed under `--no-decompile`).
    pub include_ir: bool,
    /// Include Layer 4 decompiled C11 unified diff (rejected under `--no-decompile`).
    pub include_c: bool,
    /// Include Layer 4 decompiled Rust unified diff (rejected under `--no-decompile`).
    pub include_rs: bool,
}

/// Key-level delta for a single modified TOML shard (Layer 1).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardKeyDelta {
    /// Keys added in `b`.
    pub added: Vec<String>,
    /// Keys removed from `a`.
    pub removed: Vec<String>,
    /// Keys present in both with different serialized values.
    pub modified: Vec<String>,
}

/// Layer 1: TOML shard-file delta between two revisions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layer1ShardDelta {
    /// Newly added tracked files.
    pub added_files: Vec<String>,
    /// Removed tracked files.
    pub removed_files: Vec<String>,
    /// Modified tracked files mapped to their key-level deltas (empty for non-shard files).
    pub modified_files: BTreeMap<String, ShardKeyDelta>,
}

/// Layer 2: `ProgramDb` semantic delta for one target binary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layer2SemanticDelta {
    /// Target identifier.
    pub target_id: String,
    /// Function entries added (`(hex_addr, name)`).
    pub added_functions: Vec<(String, String)>,
    /// Function entries removed (`(hex_addr, name)`).
    pub removed_functions: Vec<(String, String)>,
    /// Functions renamed at the same address (`(hex_addr, old_name, new_name)`).
    pub renamed_functions: Vec<(String, String, String)>,
    /// Symbols added/removed/renamed counts `(added, removed, modified)`.
    pub symbol_counts: (usize, usize, usize),
    /// Annotations added/removed/modified counts `(added, removed, modified)`.
    pub annotation_counts: (usize, usize, usize),
    /// Named struct layout drifts from `StructDriftAnalyzer`.
    pub struct_drifts: Vec<StructDriftEntry>,
    /// Count of shared named structs that remained invariant.
    pub invariant_struct_count: usize,
}

/// Layer 3: Mid-IR / SSA diff for a single function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layer3IrDelta {
    /// Target identifier.
    pub target_id: String,
    /// Function entry hex address.
    pub addr: String,
    /// Function name in revision `b`.
    pub name: String,
    /// Compact unified line diff.
    pub unified_diff: String,
}

/// Layer 4: Decompiled C11 or Rust diff for a single function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layer4DecompDelta {
    /// Target identifier.
    pub target_id: String,
    /// Function entry hex address.
    pub addr: String,
    /// Function name in revision `b`.
    pub name: String,
    /// Language (`"c"` or `"rs"`).
    pub lang: String,
    /// Compact unified line diff.
    pub unified_diff: String,
}

/// Combined 4-layer revision diff returned by [`diff_revisions`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionDiff {
    /// Source revision specifier/ID.
    pub rev_a: String,
    /// Destination revision specifier/ID.
    pub rev_b: String,
    /// Layer 1 TOML shard delta (always populated).
    pub layer1: Layer1ShardDelta,
    /// Layer 2 semantic delta per target (always populated).
    pub layer2: Vec<Layer2SemanticDelta>,
    /// Layer 3 Mid-IR diffs (populated when `opts.include_ir`).
    pub layer3_ir: Vec<Layer3IrDelta>,
    /// Layer 4 decompiled C11/Rust diffs (populated when `opts.include_c` / `opts.include_rs`).
    pub layer4_decomp: Vec<Layer4DecompDelta>,
    /// Informational notes (e.g., Layer 3/4 skipped for targets without a loaded ISA).
    pub notes: Vec<String>,
}

/// Compute a Layer 1 [`Layer1ShardDelta`] across two [`ShardTree`]s.
pub fn diff_shard_trees(a: &ShardTree, b: &ShardTree) -> Result<Layer1ShardDelta, AgentError> {
    let mut delta = Layer1ShardDelta::default();
    let mut all: BTreeSet<&str> = BTreeSet::new();
    for k in a.keys().chain(b.keys()) {
        let _ins = all.insert(k.as_str());
    }
    for path in all {
        match (a.get(path), b.get(path)) {
            (None, Some(_)) => delta.added_files.push(path.to_owned()),
            (Some(_), None) => delta.removed_files.push(path.to_owned()),
            (Some(ba), Some(bb)) if ba != bb => {
                let mut kd = ShardKeyDelta::default();
                if path.contains("/shards/") && path.ends_with(".toml") {
                    let ma = parse_shard_toml(ba, path)?;
                    let mb = parse_shard_toml(bb, path)?;
                    let mut ks: BTreeSet<&str> = BTreeSet::new();
                    for k in ma.keys().chain(mb.keys()) {
                        let _ins = ks.insert(k.as_str());
                    }
                    for k in ks {
                        match (ma.get(k), mb.get(k)) {
                            (None, Some(_)) => kd.added.push(k.to_owned()),
                            (Some(_), None) => kd.removed.push(k.to_owned()),
                            (Some(va), Some(vb)) if va != vb => kd.modified.push(k.to_owned()),
                            _ => {}
                        }
                    }
                }
                let _p = delta.modified_files.insert(path.to_owned(), kd);
            }
            _ => {}
        }
    }
    Ok(delta)
}

/// One revision side supplied to [`diff_revisions`].
#[derive(Clone, Copy, Debug)]
pub struct RevisionSide<'a> {
    /// Revision specifier or commit ID label.
    pub rev: &'a str,
    /// Materialized tracked TOML shard tree for this revision.
    pub tree: &'a ShardTree,
}

pub(crate) fn resolve_sleigh_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit
        && !dir.as_os_str().is_empty()
    {
        return Some(dir.to_path_buf());
    }
    for key in ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"] {
        if let Some(val) = std::env::var_os(key)
            && !val.is_empty()
        {
            return Some(PathBuf::from(val));
        }
    }
    None
}

fn resolve_diff_autofetch_dir(
    db_a: &gndli_core::ProgramDb,
    db_b: Option<&gndli_core::ProgramDb>,
    sandbox: crate::sandbox::SandboxMode,
    detail: &mut Option<String>,
) -> Option<PathBuf> {
    let Ok((lang_a, _cc_a)) = crate::codec::infer_language_id(db_a.arch(), db_a.endian()) else {
        return None;
    };
    if crate::session::bundled_has_language(&lang_a) {
        return None;
    }
    let dir_a = match crate::session::resolve_or_autofetch_xdg_specs_for_lang(&lang_a, sandbox) {
        Ok(Some(dir)) => dir,
        Ok(None) => return None,
        Err(msg) => {
            *detail = Some(msg);
            return None;
        }
    };
    if let Some(other) = db_b
        && let Ok((lang_b, _cc_b)) = crate::codec::infer_language_id(other.arch(), other.endian())
        && !crate::session::bundled_has_language(&lang_b)
        && let Err(msg) = crate::session::resolve_or_autofetch_xdg_specs_for_lang(&lang_b, sandbox)
    {
        *detail = Some(msg);
    }
    Some(dir_a)
}

fn collect_candidate_addrs(
    sem: &Layer2SemanticDelta,
    va: &ProgramView,
    vb: &ProgramView,
) -> BTreeSet<String> {
    let mut addrs: BTreeSet<String> = sem
        .renamed_functions
        .iter()
        .map(|(addr, _, _)| addr.clone())
        .collect();
    for fb in vb.functions() {
        if addrs.len() >= 32 {
            break;
        }
        if let Some(fa) = va.function_at(fb.entry)
            && (!types_optionally_equal(va.types(), fa.signature, vb.types(), fb.signature)
                || fa.calling_conv != fb.calling_conv
                || fa.is_noreturn != fb.is_noreturn
                || fa.is_thunk != fb.is_thunk)
        {
            let _ins = addrs.insert(format!("{:#x}", fb.entry.offset));
        }
    }
    if addrs.is_empty() {
        for fb in vb.functions().take(16) {
            if va.function_at(fb.entry).is_some() {
                let _ins = addrs.insert(format!("{:#x}", fb.entry.offset));
            }
        }
    }
    addrs
}

/// Compute the 4-layer revision diff between `a` and `b`, enforcing `policy` upfront
/// (`--no-decompile` blocks `include_c`/`include_rs` while permitting `include_ir`!).
///
/// When `sleigh_dir` is `None`, falls back to `GONDELI_SLEIGH_DIR` and then
/// `GONDELI_GHIDRA_SLA_DIR` (matching [`ProjectSession`]).
pub fn diff_revisions(
    a: RevisionSide<'_>,
    b: RevisionSide<'_>,
    project_root: Option<&Path>,
    policy: AnalysisPolicy,
    opts: RevisionDiffOptions,
    sleigh_dir: Option<&Path>,
) -> Result<RevisionDiff, AgentError> {
    diff_revisions_with_sandbox(
        a,
        b,
        project_root,
        policy,
        opts,
        sleigh_dir,
        crate::sandbox::SandboxMode::Standard,
    )
}

pub(crate) fn diff_revisions_with_sandbox(
    a: RevisionSide<'_>,
    b: RevisionSide<'_>,
    project_root: Option<&Path>,
    policy: AnalysisPolicy,
    opts: RevisionDiffOptions,
    sleigh_dir: Option<&Path>,
    sandbox: crate::sandbox::SandboxMode,
) -> Result<RevisionDiff, AgentError> {
    let (rev_a, tree_a) = (a.rev, a.tree);
    let (rev_b, tree_b) = (b.rev, b.tree);
    if opts.include_ir {
        policy.check_ir_output("diff-rev --ir")?;
    }
    if opts.include_c {
        policy.check_decompile("diff-rev --c")?;
    }
    if opts.include_rs {
        policy.check_decompile("diff-rev --rs")?;
    }

    let layer1 = diff_shard_trees(tree_a, tree_b)?;
    let mut targets: BTreeSet<String> = BTreeSet::new();
    for path in tree_a.keys().chain(tree_b.keys()) {
        let parts: Vec<&str> = path.split('/').collect();
        if parts.len() >= 3 && parts[0] == "targets" && parts[2] == "manifest.toml" {
            let _ins = targets.insert(parts[1].to_owned());
        }
    }

    let mut out = RevisionDiff {
        rev_a: rev_a.to_owned(),
        rev_b: rev_b.to_owned(),
        layer1,
        ..RevisionDiff::default()
    };

    let resolved_sleigh = if opts.include_ir || opts.include_c || opts.include_rs {
        let resolved = resolve_sleigh_dir(sleigh_dir);
        if sandbox.is_secure()
            && let Some(ref sd) = resolved
            && std::fs::symlink_metadata(sd).is_ok()
        {
            sandbox.check_regular_dir(sd)?;
        }
        resolved
    } else {
        None
    };

    for tid in targets {
        let has_a = tree_a.contains_key(&format!("targets/{tid}/manifest.toml"));
        let has_b = tree_b.contains_key(&format!("targets/{tid}/manifest.toml"));
        if !has_a || !has_b {
            out.notes.push(format!(
                "target `{tid}` present only on one side (a={has_a}, b={has_b})"
            ));
            continue;
        }
        let needs_bytes = opts.include_ir || opts.include_c || opts.include_rs;
        let (db_a, _ma) =
            deserialize_tree_to_program_with_options(tree_a, &tid, project_root, !needs_bytes)?;
        let (db_b, _mb) =
            deserialize_tree_to_program_with_options(tree_b, &tid, project_root, !needs_bytes)?;
        let va = db_a.view();
        let vb = db_b.view();
        let sem = diff_semantic_views(&tid, &va, &vb);

        if opts.include_ir || opts.include_c || opts.include_rs {
            let same_isa = db_a.arch() == db_b.arch() && db_a.endian() == db_b.endian();
            let mut fetch_detail: Option<String> = None;
            let effective_sd = if let Some(ref sd) = resolved_sleigh {
                Some(sd.clone())
            } else {
                resolve_diff_autofetch_dir(
                    &db_a,
                    if same_isa { None } else { Some(&db_b) },
                    sandbox,
                    &mut fetch_detail,
                )
            };
            let Some(ref sd) = effective_sd else {
                let extra = fetch_detail
                    .as_deref()
                    .map_or_else(String::new, |msg| format!("; {msg}"));
                out.notes.push(format!(
                    "target `{tid}`: skipped Layer 3/4 (no SLEIGH processor dir configured{extra}; \
                     pass --sleigh-dir or set GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR)"
                ));
                out.layer2.push(sem);
                continue;
            };
            let candidate_addrs = collect_candidate_addrs(&sem, &va, &vb);
            if candidate_addrs.is_empty() {
                out.layer2.push(sem);
                continue;
            }
            let sa = ProjectSession::with_paths(Some(sd.clone()), None);
            let sb = ProjectSession::with_paths(Some(sd.clone()), None);
            sa.set_sandbox_mode(sandbox)?;
            sb.set_sandbox_mode(sandbox)?;
            sa.set_analysis_policy(policy)?;
            sb.set_analysis_policy(policy)?;
            let _ra = sa.load_db(db_a, None)?;
            let _rb = sb.load_db(db_b, None)?;
            match sa.ensure_isa() {
                Ok(isa_a) => {
                    if same_isa {
                        sb.lock()?.isa = Some(Arc::clone(&isa_a));
                    } else if let Err(err) = sb.ensure_isa() {
                        out.notes.push(format!(
                            "target `{tid}`: skipped Layer 3/4 (failed to load revision-b ISA from `{}`: {err})",
                            sd.display()
                        ));
                        out.layer2.push(sem);
                        continue;
                    }
                }
                Err(err) => {
                    out.notes.push(format!(
                        "target `{tid}`: skipped Layer 3/4 (failed to load ISA from `{}`: {err})",
                        sd.display()
                    ));
                    out.layer2.push(sem);
                    continue;
                }
            }
            for addr in &candidate_addrs {
                match diff_session_function_layers(&tid, &sa, &sb, addr, policy, opts) {
                    Ok((ir_delta, decomp_deltas)) => {
                        if let Some(ir_d) = ir_delta
                            && !ir_d.unified_diff.is_empty()
                        {
                            out.layer3_ir.push(ir_d);
                        }
                        for dd in decomp_deltas {
                            if !dd.unified_diff.is_empty() {
                                out.layer4_decomp.push(dd);
                            }
                        }
                    }
                    Err(err @ AgentError::Core(ProgramError::PolicyDenied(_))) => {
                        return Err(err);
                    }
                    Err(err) => {
                        out.notes.push(format!(
                            "target `{tid}`: Layer 3/4 skipped for `{addr}`: {err}"
                        ));
                    }
                }
            }
        }

        out.layer2.push(sem);
    }

    Ok(out)
}

/// Compute Layer 3 (Mid-IR) and/or Layer 4 (C11/Rust) diffs directly across two loaded
/// [`ProjectSession`]s for `func_selector`, enforcing `policy` upfront.
pub fn diff_session_function_layers(
    target_id: &str,
    sess_a: &ProjectSession,
    sess_b: &ProjectSession,
    func_selector: &str,
    policy: AnalysisPolicy,
    opts: RevisionDiffOptions,
) -> Result<(Option<Layer3IrDelta>, Vec<Layer4DecompDelta>), AgentError> {
    if opts.include_ir {
        policy.check_ir_output("diff-rev --ir")?;
    }
    if opts.include_c {
        policy.check_decompile("diff-rev --c")?;
    }
    if opts.include_rs {
        policy.check_decompile("diff-rev --rs")?;
    }
    let mut ir_delta = None;
    if opts.include_ir {
        let ir_a = sess_a.format_function_ir(
            func_selector,
            IrOutputMode::Opt,
            &IrFormatOptions::default(),
        )?;
        let ir_b = sess_b.format_function_ir(
            func_selector,
            IrOutputMode::Opt,
            &IrFormatOptions::default(),
        )?;
        ir_delta = Some(Layer3IrDelta {
            target_id: target_id.to_owned(),
            addr: ir_b.entry.clone(),
            name: ir_b.func.clone(),
            unified_diff: unified_line_diff(&ir_a.text, &ir_b.text, "a/ir", "b/ir"),
        });
    }
    let mut decomp_deltas = Vec::new();
    if opts.include_c || opts.include_rs {
        let fa = sess_a.resolve_function(func_selector)?;
        let fb = sess_b.resolve_function(func_selector)?;
        let da = sess_a.decompile_function(fa.id)?;
        let db = sess_b.decompile_function(fb.id)?;
        if opts.include_c {
            decomp_deltas.push(Layer4DecompDelta {
                target_id: target_id.to_owned(),
                addr: format!("{:#x}", fb.entry.offset),
                name: fb.name.clone(),
                lang: "c".to_owned(),
                unified_diff: unified_line_diff(&da.c_code, &db.c_code, "a/func.c", "b/func.c"),
            });
        }
        if opts.include_rs {
            decomp_deltas.push(Layer4DecompDelta {
                target_id: target_id.to_owned(),
                addr: format!("{:#x}", fb.entry.offset),
                name: fb.name.clone(),
                lang: "rs".to_owned(),
                unified_diff: unified_line_diff(&da.rs_code, &db.rs_code, "a/func.rs", "b/func.rs"),
            });
        }
    }
    Ok((ir_delta, decomp_deltas))
}

fn diff_semantic_views(target_id: &str, va: &ProgramView, vb: &ProgramView) -> Layer2SemanticDelta {
    let fa: BTreeMap<_, _> = va.functions().map(|f| (f.entry, f.name.as_str())).collect();
    let fb: BTreeMap<_, _> = vb.functions().map(|f| (f.entry, f.name.as_str())).collect();
    let mut added_functions = Vec::new();
    let mut removed_functions = Vec::new();
    let mut renamed_functions = Vec::new();
    let mut fkeys: BTreeSet<_> = fa.keys().copied().collect();
    fkeys.extend(fb.keys().copied());
    for addr in fkeys {
        match (fa.get(&addr), fb.get(&addr)) {
            (None, Some(&nb)) => {
                added_functions.push((format!("{:#x}", addr.offset), nb.to_owned()))
            }
            (Some(&na), None) => {
                removed_functions.push((format!("{:#x}", addr.offset), na.to_owned()));
            }
            (Some(&na), Some(&nb)) if na != nb => {
                renamed_functions.push((
                    format!("{:#x}", addr.offset),
                    na.to_owned(),
                    nb.to_owned(),
                ));
            }
            _ => {}
        }
    }

    let sa: BTreeMap<_, _> = va
        .symbols()
        .map(|s| ((s.addr, s.id), (s.name.as_str(), s.kind, s.size)))
        .collect();
    let sb: BTreeMap<_, _> = vb
        .symbols()
        .map(|s| ((s.addr, s.id), (s.name.as_str(), s.kind, s.size)))
        .collect();
    let symbol_counts = count_map_delta(&sa, &sb);

    let aa: BTreeMap<_, _> = va
        .annotations()
        .map(|a| ((a.addr, a.key.as_str()), a.text.as_str()))
        .collect();
    let ab: BTreeMap<_, _> = vb
        .annotations()
        .map(|a| ((a.addr, a.key.as_str()), a.text.as_str()))
        .collect();
    let annotation_counts = count_map_delta(&aa, &ab);

    let (struct_drifts, invariant_struct_count) = analyze_struct_drift(va, vb);

    Layer2SemanticDelta {
        target_id: target_id.to_owned(),
        added_functions,
        removed_functions,
        renamed_functions,
        symbol_counts,
        annotation_counts,
        struct_drifts,
        invariant_struct_count,
    }
}

fn count_map_delta<K: Ord, V: PartialEq>(
    a: &BTreeMap<K, V>,
    b: &BTreeMap<K, V>,
) -> (usize, usize, usize) {
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut modified = 0usize;
    for (k, va) in a {
        match b.get(k) {
            None => removed += 1,
            Some(vb) if va != vb => modified += 1,
            Some(_) => {}
        }
    }
    for k in b.keys() {
        if !a.contains_key(k) {
            added += 1;
        }
    }
    (added, removed, modified)
}
