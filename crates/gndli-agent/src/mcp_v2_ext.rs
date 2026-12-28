//! Extended strongly-typed MCP v2 composite tool handlers (`diff`, `fuzz`, `source`, `sarif`,
//! `api_hash`, `symbex_snapshot`) and thin re-exported helpers bridging `gndli-sleigh`,
//! `gndli-loader`, and `gndli-query` for `gndli-cli`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use gndli_core::{Address, FastSet, FuncId, Perms, SourceCopyleftKind, SourceRole, new_fast_set};
use gndli_lift::{BlockKey, CfgEdgeKind, LiftedFunction, Lifter, lift_function};
use gndli_loader::{
    BasicBlockFeatures, BsimDiffOptions, DiffMode, LiftedFunctionFeatures, LoadOptions,
    compute_byte_signatures, diff_basic_blocks, diff_programs, diff_programs_bsim,
    diff_programs_bsim_with_features, load_bytes,
};
use gndli_query::{
    ApiHashAlgo, Finding, LiveConcolicReport, LiveSymbexConfig, MAX_SOURCE_BYTES, PromotionConfig,
    SarifLog, SourceAuditInput, SourceCheckHint, SourceMountEntry, SourceMountRegistry,
    SourceScope, SourceSpan, audit_source_vs_binary, callee_names_from_view, classify_source_line,
    findings_to_sarif_log, resolve_api_hash,
};
use serde::Serialize;

use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_tools::{SourceOverlayToolResponse, resolve_smt_backend, tool_source_overlay};
use crate::mcp_tools_args::SourceOverlayArgs;
use crate::mcp_tools_dto::{
    ApiHashResponse, DiffBlocksResponse, DiffBsimMatchDto, DiffBsimResponse, DiffFastMatchDto,
    DiffFastResponse, DiffMigrateResponse, SourceAuditDto, SourceAuditFindingDto, SourceMountDto,
    SourceMountListDto, SourceUnmountDto,
};
use crate::mcp_types::PathRemapEntry;
use crate::mcp_v2_args::{DiffAction, DiffArgs, FuzzArgs, QueryArgs, SourceAction, SourceArgs};
use crate::sandbox::SandboxMode;
use crate::session::{AgentWorkspace, ProjectSession, read_regular_file_bounded_checked};
use crate::session_fuzz::{FuzzRunRequest, FuzzRunSummary};
use crate::session_gate::AuditSourcesExtDto;
use crate::session_types::SourceResolveDto;

/// Maximum fuzz iterations permitted via a single MCP `fuzz` tool call.
const MCP_MAX_FUZZ_ITERS: u64 = 100_000;

/// Default fuzz iterations when omitted.
const DEFAULT_MCP_FUZZ_ITERS: u64 = 1_000;

/// Default maximum instructions per fuzz iteration.
const DEFAULT_FUZZ_INSNS_PER_ITER: u64 = 10_000;

/// Default mutated input buffer size for MCP fuzzing.
const DEFAULT_FUZZ_INPUT_MAX_LEN: usize = 64;

/// Maximum source files scanned during a single `source-audit` walk.
const MAX_AUDIT_SOURCE_FILES: usize = 256;

/// Maximum binary functions audited during a single `source-audit` call.
const MAX_AUDIT_FUNCTIONS: usize = 256;

/// Maximum concolic paths permitted in `symbex_snapshot`.
const MAX_LIVE_SYMBEX_PATHS: usize = 10_000;

/// Maximum number of `path_remap` rules accepted on a single `SourceMount` operation.
pub const MAX_PATH_REMAPS: usize = 256;

/// Polymorphic strongly-typed response for `diff` actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum DiffToolResponse {
    Migrate(Box<DiffMigrateResponse>),
    Blocks(Box<DiffBlocksResponse>),
    Bsim(DiffBsimResponse),
    Fast(DiffFastResponse),
}

/// Polymorphic strongly-typed response for `source` actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum SourceToolResponse {
    Overlay(Box<SourceOverlayToolResponse>),
    Mount(SourceMountDto),
    Unmount(SourceUnmountDto),
    List(SourceMountListDto),
    Audit(SourceAuditDto),
    AuditExt(AuditSourcesExtDto),
    Resolve(SourceResolveDto),
}

/// Parse and syntactically validate a single `FROM=TO` compile-path remap specification.
///
/// Root-confinement and normalization checks are additionally enforced by
/// [`SourceMountRegistry::mount`].
pub fn parse_path_remap_entry(raw: &str) -> Result<(String, String), AgentError> {
    let Some((from, to)) = raw.split_once('=') else {
        return Err(AgentError::InvalidArgument(format!(
            "invalid path_remap `{raw}` (expected FROM=TO)"
        )));
    };
    if from.trim().is_empty() {
        return Err(AgentError::InvalidArgument(
            "path_remap `from` prefix must not be empty".to_string(),
        ));
    }
    if from.contains('\0') || to.contains('\0') {
        return Err(AgentError::InvalidArgument(
            "path_remap entries must not contain NUL bytes".to_string(),
        ));
    }
    Ok((from.to_string(), to.to_string()))
}

fn parse_exclude_roles(
    exclude_role: Option<&str>,
    exclude_roles: Option<&[String]>,
) -> Result<Vec<SourceRole>, AgentError> {
    let mut excl = Vec::new();
    if let Some(r) = exclude_role {
        excl.push(parse_source_role(r)?);
    }
    if let Some(list) = exclude_roles {
        for raw in list {
            excl.push(parse_source_role(raw)?);
        }
    }
    Ok(excl)
}

/// Convert CWE findings into a strongly-typed OASIS SARIF 2.1.0 [`SarifLog`].
#[must_use]
pub fn findings_sarif(tool_version: &str, binary_uri: &str, findings: &[Finding]) -> SarifLog {
    findings_to_sarif_log(tool_version, binary_uri, findings)
}

/// Parse a CLI/MCP [`SourceRole`] name.
pub fn parse_source_role(raw: &str) -> Result<SourceRole, AgentError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "first_party" | "first-party" | "first" => Ok(SourceRole::FirstParty),
        "third_party" | "third-party" | "third" => Ok(SourceRole::ThirdParty),
        "generated" | "gen" => Ok(SourceRole::Generated),
        "leak" => Ok(SourceRole::Leak),
        "unknown" => Ok(SourceRole::Unknown),
        other => Err(AgentError::InvalidArgument(format!(
            "unknown source role `{other}` (expected first_party|third_party|generated|leak|unknown)"
        ))),
    }
}

/// Parse a CLI/MCP [`SourceCopyleftKind`] license category name.
pub fn parse_source_license(raw: &str) -> Result<SourceCopyleftKind, AgentError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "permissive" => Ok(SourceCopyleftKind::Permissive),
        "weak_copyleft" | "weak-copyleft" => Ok(SourceCopyleftKind::WeakCopyleft),
        "strong_copyleft" | "strong-copyleft" => Ok(SourceCopyleftKind::StrongCopyleft),
        "proprietary" => Ok(SourceCopyleftKind::Proprietary),
        "unknown" => Ok(SourceCopyleftKind::Unknown),
        other => Err(AgentError::InvalidArgument(format!(
            "unknown source license `{other}` (expected permissive|weak_copyleft|strong_copyleft|proprietary|unknown)"
        ))),
    }
}

impl ProjectSession {
    /// Run a CWE scan (with optional F3 promotion) and emit a typed OASIS SARIF 2.1.0 [`SarifLog`].
    pub fn cwe_scan_sarif(
        &self,
        tool_version: &str,
        binary_uri: &str,
        promote_f3: bool,
        use_z3: bool,
    ) -> Result<SarifLog, AgentError> {
        let backend = if use_z3 {
            crate::sandbox::SmtBackend::Z3
        } else {
            crate::sandbox::SmtBackend::PureRust
        };
        self.cwe_scan_sarif_with_solver(tool_version, binary_uri, promote_f3, backend)
    }

    /// Run a CWE scan with an explicit [`crate::SmtBackend`] and emit a typed [`SarifLog`].
    pub fn cwe_scan_sarif_with_solver(
        &self,
        tool_version: &str,
        binary_uri: &str,
        promote_f3: bool,
        backend: crate::sandbox::SmtBackend,
    ) -> Result<SarifLog, AgentError> {
        let findings = if promote_f3 {
            self.cwe_scan_promoted_with_solver(backend, PromotionConfig::default())?
                .0
        } else {
            self.cwe_scan()?
        };
        Ok(findings_to_sarif_log(tool_version, binary_uri, &findings))
    }

    /// Register a reversible external [`SourceMountEntry`] (never copies files into `ProgramDb`).
    pub fn mount_source(&self, entry: SourceMountEntry) -> Result<SourceMountDto, AgentError> {
        if entry.path_remap.len() > MAX_PATH_REMAPS {
            return Err(AgentError::InvalidArgument(format!(
                "`path_remap` exceeds maximum of {MAX_PATH_REMAPS} entries"
            )));
        }
        let mut inner = self.lock()?;
        if inner.sandbox_mode.is_secure() {
            let candidate: std::path::PathBuf = Path::new(&entry.root_label).components().collect();
            match fs::symlink_metadata(&candidate) {
                Ok(_) => inner.sandbox_mode.check_regular_dir(&candidate)?,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(AgentError::Io(err)),
            }
        }
        let mount_id = entry.id.clone();
        inner
            .source_mounts
            .mount(entry.clone())
            .map_err(|err| AgentError::InvalidArgument(err.to_string()))?;
        let stored = inner.source_mounts.get(&mount_id).cloned().unwrap_or(entry);
        Ok(SourceMountDto {
            mounted: stored,
            count: inner.source_mounts.entries().len(),
        })
    }

    /// Remove a previously registered external source mount by `id`.
    pub fn unmount_source(&self, id: &str) -> Result<SourceUnmountDto, AgentError> {
        let mut inner = self.lock()?;
        let removed = inner
            .source_mounts
            .unmount(id)
            .map_err(|err| AgentError::NotFound {
                kind: "source_mount",
                id: err.to_string(),
            })?;
        Ok(SourceUnmountDto {
            unmounted: removed.id,
            count: inner.source_mounts.entries().len(),
        })
    }

    /// List currently registered external source mounts, filtering out `exclude_roles`.
    pub fn list_source_mounts(
        &self,
        exclude_roles: &[SourceRole],
    ) -> Result<SourceMountListDto, AgentError> {
        let inner = self.lock()?;
        let excluded: FastSet<SourceRole> = {
            let mut s = new_fast_set();
            s.extend(exclude_roles.iter().copied());
            s
        };
        let mounts: Vec<SourceMountEntry> = inner
            .source_mounts
            .entries()
            .into_iter()
            .filter(|e| !excluded.contains(&e.role))
            .cloned()
            .collect();
        Ok(SourceMountListDto {
            scope: format!("{:?}", inner.source_mounts.scope()).to_ascii_lowercase(),
            count: mounts.len(),
            mounts,
        })
    }

    /// Audit external source lines under `root` against lifted binary `MidFunc`s with explicit
    /// compile-path `path_remap` rules applied via [`SourceMountRegistry::resolve_path`] to bridge
    /// compile-time DWARF line annotations and on-disk source files (`C3`).
    pub fn audit_sources_with_remap_dto(
        &self,
        root: &Path,
        role: SourceRole,
        func_selector: Option<&str>,
        exclude_roles: &[SourceRole],
        path_remap: Vec<(String, String)>,
    ) -> Result<SourceAuditDto, AgentError> {
        if path_remap.len() > MAX_PATH_REMAPS {
            return Err(AgentError::InvalidArgument(format!(
                "`path_remap` exceeds maximum of {MAX_PATH_REMAPS} entries"
            )));
        }
        let sandbox = self.sandbox_mode()?;
        if sandbox.is_secure() {
            sandbox.check_regular_dir(root)?;
        }
        let mut registry = SourceMountRegistry::default().with_scope(SourceScope::Both);
        for &r in exclude_roles {
            registry.exclude_role(r);
        }
        registry
            .mount(SourceMountEntry {
                id: "audit".to_string(),
                root_label: root.display().to_string(),
                role,
                license: SourceCopyleftKind::Unknown,
                path_remap,
            })
            .map_err(|err| AgentError::InvalidArgument(err.to_string()))?;
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let callees = callee_names_from_view(&view);

        // Index DWARF line annotations after resolving each compile-time path through `path_remap`.
        let mut remapped_dwarf_pcs: BTreeMap<(String, u32), Address> = BTreeMap::new();
        if !registry.is_role_excluded(role) {
            for ann in view.annotations() {
                if ann.key != "dwarf.line" {
                    continue;
                }
                if let Some((raw_file, line_str)) = ann.text.rsplit_once(':')
                    && let Ok(line_no) = line_str.trim().parse::<u32>()
                    && let Ok(resolved) = registry.resolve_path("audit", raw_file.trim())
                {
                    let _prev = remapped_dwarf_pcs
                        .entry((resolved, line_no))
                        .or_insert(ann.addr);
                }
            }
        }

        let mut target_fids: Vec<(Address, FuncId)> = if let Some(sel) = func_selector {
            let f = crate::session_mut::resolve_func_in_view(&view, sel, inner.default_space())?;
            vec![(f.entry, f.id)]
        } else {
            let mut v: Vec<(Address, FuncId)> = view
                .functions()
                .filter(|f| {
                    view.segment_at(f.entry)
                        .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                })
                .map(|f| (f.entry, f.id))
                .collect();
            v.sort();
            v
        };
        target_fids.truncate(MAX_AUDIT_FUNCTIONS);

        let mut checks = Vec::new();
        let mut files_scanned = 0usize;
        if !registry.is_role_excluded(role) && root.is_dir() {
            let default_pc = target_fids
                .first()
                .map_or(Address::new(inner.default_space(), 0), |(a, _)| *a);
            let ctx = SourceHintWalkCtx {
                root,
                role,
                default_pc,
                sandbox,
                registry: &registry,
                dwarf_pcs: &remapped_dwarf_pcs,
            };
            collect_source_hints(&ctx, root, &mut files_scanned, &mut checks)?;
        }

        let mut findings = Vec::new();
        let mut funcs_audited = 0usize;
        let has_isa = inner.isa.is_some()
            || inner.resolved_sleigh_dir().is_some()
            || inner.cache_dir.is_some();
        if has_isa {
            for (_entry, fid) in target_fids {
                if let Ok(mid) = inner.mid_for_func(fid)
                    && !mid.blocks.is_empty()
                {
                    funcs_audited += 1;
                    let input = SourceAuditInput {
                        checks: checks.clone(),
                        secret_params: Vec::new(),
                        callee_names: callees.clone(),
                    };
                    findings.extend(audit_source_vs_binary(&mid, &input, &registry));
                }
            }
        }
        let items: Vec<SourceAuditFindingDto> = findings
            .iter()
            .map(|f| SourceAuditFindingDto {
                id: f.id.clone(),
                rule_id: f.rule_id.clone(),
                cwe: f.cwe.clone(),
                severity: f.severity.to_string(),
                fidelity: f.fidelity.to_string(),
                site_addr: format_hex_addr(f.site_addr.offset),
                message: f.message.clone(),
            })
            .collect();
        Ok(SourceAuditDto {
            root: root.display().to_string(),
            files_scanned,
            hints_collected: checks.len(),
            functions_audited: funcs_audited,
            finding_count: items.len(),
            findings: items,
        })
    }

    /// Legacy untyped compatibility wrapper for `gndli-cli`; prefer [`Self::audit_sources_with_remap_dto`].
    pub fn audit_sources(
        &self,
        root: &Path,
        role: SourceRole,
        func_selector: Option<&str>,
        exclude_roles: &[SourceRole],
        // HYGIENE: compat shim required by unowned `crates/gndli-cli/src/commands_v2.rs:281`.
    ) -> Result<serde_json::Value, AgentError> {
        self.audit_sources_with_remap(root, role, func_selector, exclude_roles, Vec::new())
    }

    /// Legacy untyped compatibility wrapper for `gndli-cli`; prefer [`Self::audit_sources_with_remap_dto`].
    pub fn audit_sources_with_remap(
        &self,
        root: &Path,
        role: SourceRole,
        func_selector: Option<&str>,
        exclude_roles: &[SourceRole],
        path_remap: Vec<(String, String)>,
        // HYGIENE: compat shim required by unowned `crates/gndli-cli/src/commands_v2.rs:281`.
    ) -> Result<serde_json::Value, AgentError> {
        Ok(serde_json::to_value(self.audit_sources_with_remap_dto(
            root,
            role,
            func_selector,
            exclude_roles,
            path_remap,
        )?)?)
    }
}

struct SourceHintWalkCtx<'a> {
    root: &'a Path,
    role: SourceRole,
    default_pc: Address,
    sandbox: SandboxMode,
    registry: &'a SourceMountRegistry,
    dwarf_pcs: &'a BTreeMap<(String, u32), Address>,
}

fn collect_source_hints(
    ctx: &SourceHintWalkCtx<'_>,
    dir: &Path,
    files_scanned: &mut usize,
    out: &mut Vec<SourceCheckHint>,
) -> Result<(), AgentError> {
    if *files_scanned >= MAX_AUDIT_SOURCE_FILES {
        return Ok(());
    }
    let mut entries: Vec<_> = fs::read_dir(dir)?.flatten().collect();
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        if *files_scanned >= MAX_AUDIT_SOURCE_FILES {
            break;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_source_hints(ctx, &path, files_scanned, out)?;
        } else if meta.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            if !matches!(
                ext.as_deref(),
                Some("c" | "h" | "cc" | "cpp" | "hpp" | "rs" | "go")
            ) {
                continue;
            }
            let raw = read_regular_file_bounded_checked(&path, MAX_SOURCE_BYTES, ctx.sandbox)?;
            let Ok(text) = String::from_utf8(raw) else {
                continue;
            };
            *files_scanned += 1;
            let rel = path
                .strip_prefix(ctx.root)
                .unwrap_or(&path)
                .display()
                .to_string();
            let resolved_file = match ctx.registry.resolve_path("audit", &rel) {
                Ok(resolved) => resolved,
                Err(_err) => rel.clone(),
            };
            for (idx, line) in text.lines().enumerate() {
                if let Some(kind) = classify_source_line(line) {
                    let line_no = (idx + 1) as u32;
                    let (pc, unverified_source) =
                        match ctx.dwarf_pcs.get(&(resolved_file.clone(), line_no)) {
                            Some(&matched_pc) => (matched_pc, false),
                            None => (ctx.default_pc, true),
                        };
                    out.push(SourceCheckHint {
                        pc,
                        span: SourceSpan {
                            file: resolved_file.clone(),
                            line: line_no,
                            col: 1,
                            role: ctx.role,
                            unverified_source,
                        },
                        source_line: line.trim().to_string(),
                        kind,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Diff two workspace targets or the active target against another binary input.
pub(crate) fn handle_diff_tool(
    workspace: &AgentWorkspace,
    args: &DiffArgs,
    sandbox: SandboxMode,
) -> Result<DiffToolResponse, AgentError> {
    let sess_a = match args.target_a.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(tid) => workspace
            .get_session(tid)
            .ok_or_else(|| AgentError::NotFound {
                kind: "target",
                id: tid.to_string(),
            })?,
        None => workspace.active_session(),
    };
    let view_a = sess_a.view()?;
    let (label_b, db_b_owned, sess_b_opt) =
        if let Some(tid) = args.target_b.as_deref().filter(|s| !s.trim().is_empty()) {
            let sb = workspace
                .get_session(tid)
                .ok_or_else(|| AgentError::NotFound {
                    kind: "target",
                    id: tid.to_string(),
                })?;
            (tid.to_string(), None, Some(sb))
        } else {
            let bytes = args.input.read_bytes_checked(sandbox)?;
            let (db, _rep) = load_bytes(&bytes, &LoadOptions::default())?;
            ("inline".to_string(), Some(db), None)
        };
    let view_b = match (&db_b_owned, &sess_b_opt) {
        (Some(db), _) => db.view(),
        (_, Some(sb)) => sb.view()?,
        _ => return Err(AgentError::NoProjectLoaded),
    };
    let mode_raw = args.mode.as_deref().unwrap_or("fast");
    let mode = DiffMode::parse(mode_raw).ok_or_else(|| {
        AgentError::InvalidArgument(format!(
            "invalid diff mode `{mode_raw}` (expected fast|bsim)"
        ))
    })?;
    let label_a = args
        .target_a
        .as_deref()
        .unwrap_or_else(|| workspace.active_id())
        .to_string();

    if args.action == DiffAction::Migrate {
        let target_sess = sess_b_opt.ok_or_else(|| {
            AgentError::InvalidArgument(
                "diff.migrate requires `target_b` referencing a named workspace session"
                    .to_string(),
            )
        })?;
        let report = diff_programs_bsim(&view_a, &view_b, &BsimDiffOptions::default());
        let opts = args.options.clone().unwrap_or_default();
        let dry_run = args.dry_run.unwrap_or(false);
        let (plan, applied) = target_sess.migrate_from(&view_a, &report, &opts, dry_run)?;
        return Ok(DiffToolResponse::Migrate(Box::new(DiffMigrateResponse {
            action: "migrate",
            mode: "bsim",
            target_a: label_a,
            target_b: label_b,
            dry_run,
            similarity_bps: report.cascade.similarity_bps,
            struct_drifts: report.struct_drifts,
            invariant_struct_count: report.invariant_struct_count,
            plan,
            applied,
        })));
    }
    if args.action == DiffAction::DiffBlocks {
        let fa_sel = args
            .func_a
            .as_ref()
            .or(args.func.as_ref())
            .map(|s| s.as_str())
            .ok_or_else(|| {
                AgentError::InvalidArgument("diff.diff_blocks requires `func_a`".to_string())
            })?;
        let fb_sel = args
            .func_b
            .as_ref()
            .or(args.cand_func.as_ref())
            .map(|s| s.as_str())
            .unwrap_or(fa_sel);
        let lifted_a = lift_func_for_diff(&sess_a, &view_a, fa_sel)?;
        let lifted_b = match sess_b_opt {
            Some(ref sb) => lift_func_for_diff(sb, &view_b, fb_sel)?,
            None => lift_func_for_diff(&sess_a, &view_b, fb_sel)?,
        };
        let bbs_a = lifted_to_bb_features(&lifted_a, &view_a);
        let bbs_b = lifted_to_bb_features(&lifted_b, &view_b);
        let report = diff_basic_blocks(&bbs_a, &bbs_b);
        return Ok(DiffToolResponse::Blocks(Box::new(DiffBlocksResponse {
            action: "diff_blocks",
            target_a: label_a,
            target_b: label_b,
            func_a: fa_sel.to_string(),
            func_b: fb_sel.to_string(),
            blocks_a: bbs_a.len(),
            blocks_b: bbs_b.len(),
            report,
        })));
    }

    if mode == DiffMode::Bsim {
        let use_lifted = args.use_lifted.unwrap_or(false);
        let report = if use_lifted {
            let lifted_a = extract_lifted_bsim_features(&sess_a, &view_a)?;
            let lifted_b = match sess_b_opt {
                Some(ref sb) => extract_lifted_bsim_features(sb, &view_b)?,
                None => extract_lifted_bsim_features(&sess_a, &view_b)?,
            };
            diff_programs_bsim_with_features(
                &view_a,
                &view_b,
                &lifted_a,
                &lifted_b,
                &BsimDiffOptions::default(),
            )
        } else {
            diff_programs_bsim(&view_a, &view_b, &BsimDiffOptions::default())
        };
        let matched: Vec<DiffBsimMatchDto> = report
            .cascade
            .matched
            .iter()
            .map(|m| DiffBsimMatchDto {
                addr_a: format_hex_addr(m.addr_a.offset),
                name_a: m.name_a.clone(),
                addr_b: format_hex_addr(m.addr_b.offset),
                name_b: m.name_b.clone(),
                stage: format!("{:?}", m.stage),
                confidence_bps: m.confidence.bps(),
            })
            .collect();
        return Ok(DiffToolResponse::Bsim(DiffBsimResponse {
            mode: "bsim",
            target_a: label_a,
            target_b: label_b,
            similarity_bps: report.cascade.similarity_bps,
            matched_count: report.cascade.matched.len(),
            unmatched_a_count: report.cascade.unmatched_a.len(),
            unmatched_b_count: report.cascade.unmatched_b.len(),
            invariant_struct_count: report.invariant_struct_count,
            struct_drifts: report.struct_drifts,
            matched,
        }));
    }

    let sigs_a = compute_byte_signatures(&view_a);
    let sigs_b = compute_byte_signatures(&view_b);
    let diff = diff_programs(&view_a, &view_b, &sigs_a, &sigs_b);
    let matched: Vec<DiffFastMatchDto> = diff
        .matched
        .iter()
        .map(|m| DiffFastMatchDto {
            addr_a: format_hex_addr(m.addr_a.offset),
            name_a: m.name_a.clone(),
            addr_b: format_hex_addr(m.addr_b.offset),
            name_b: m.name_b.clone(),
            kind: format!("{:?}", m.kind),
            confidence_bps: m.confidence.bps(),
        })
        .collect();
    Ok(DiffToolResponse::Fast(DiffFastResponse {
        mode: "fast",
        target_a: label_a,
        target_b: label_b,
        similarity_bps: diff.similarity_bps,
        matched_count: diff.matched.len(),
        unmatched_a_count: diff.unmatched_a.len(),
        unmatched_b_count: diff.unmatched_b.len(),
        matched,
    }))
}

/// Run a bounded deterministic coverage-guided fuzz campaign on the active target.
pub(crate) fn handle_fuzz_tool(
    workspace: &AgentWorkspace,
    args: &FuzzArgs,
) -> Result<FuzzRunSummary, AgentError> {
    let sess = workspace.active_session();
    let max_iters = args
        .max_iters
        .unwrap_or(DEFAULT_MCP_FUZZ_ITERS)
        .min(MCP_MAX_FUZZ_ITERS);
    let mut stop_at = Vec::new();
    if let Some(ref list) = args.stop_at {
        for addr in list {
            stop_at.push(addr.parse_u64()?);
        }
    }
    let req = FuzzRunRequest {
        entry: match args.entry.as_ref() {
            Some(a) => Some(a.parse_u64()?),
            None => None,
        },
        stop_at,
        input_at: match args.input_at.as_ref() {
            Some(a) => Some(a.parse_u64()?),
            None => None,
        },
        input_max_len: args.input_max_len.unwrap_or(DEFAULT_FUZZ_INPUT_MAX_LEN),
        max_iters,
        max_insns_per_iter: args
            .max_insns_per_iter
            .unwrap_or(DEFAULT_FUZZ_INSNS_PER_ITER),
        seed: args.seed.unwrap_or(FuzzRunRequest::default().seed),
        use_jit: args.use_jit.unwrap_or(false) || args.jit.unwrap_or(false),
        from_snapshot: args.from_snapshot.as_deref().map(std::path::PathBuf::from),
        at: match args.at.as_ref() {
            Some(a) => Some(a.parse_u64()?),
            None => None,
        },
        run_until: match args.run_until.as_ref() {
            Some(a) => Some(a.parse_u64()?),
            None => None,
        },
        input_len_reg: args.input_len_reg.clone(),
        enable_cmplog: args.enable_cmplog.unwrap_or(true),
        enable_splice: args.enable_splice.unwrap_or(true),
        stop_on_first_crash: args.stop_on_first_crash.unwrap_or(false),
    };
    sess.fuzz_run(&req)
}

/// Handle `source` overlay and `SourceMount` actions.
pub(crate) fn handle_source_tool(
    workspace: &AgentWorkspace,
    args: &SourceArgs,
) -> Result<SourceToolResponse, AgentError> {
    let sess = workspace.active_session();
    match args.action {
        SourceAction::Overlay => {
            let ov = tool_source_overlay(
                &sess,
                &SourceOverlayArgs {
                    func: args.func.clone(),
                    line: args.line,
                    addr: args.addr.clone(),
                    budget: args.budget,
                },
            )?;
            Ok(SourceToolResponse::Overlay(Box::new(ov)))
        }
        SourceAction::Mount => {
            let root = args.root.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("source.mount requires `root`".to_string())
            })?;
            let id = args.id.clone().unwrap_or_else(|| "default".to_string());
            let role = match args.role.as_deref() {
                Some(r) => parse_source_role(r)?,
                None => SourceRole::FirstParty,
            };
            let license = match args.license.as_deref() {
                Some(l) => parse_source_license(l)?,
                None => SourceCopyleftKind::Unknown,
            };
            let path_remap = match args.path_remap.as_deref() {
                Some(entries) => PathRemapEntry::validate_list(entries)?,
                None => Vec::new(),
            };
            Ok(SourceToolResponse::Mount(sess.mount_source(
                SourceMountEntry {
                    id,
                    root_label: root.to_string(),
                    role,
                    license,
                    path_remap,
                },
            )?))
        }
        SourceAction::Unmount => {
            let id = args.id.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("source.unmount requires `id`".to_string())
            })?;
            Ok(SourceToolResponse::Unmount(sess.unmount_source(id)?))
        }
        SourceAction::List => {
            let excl =
                parse_exclude_roles(args.exclude_role.as_deref(), args.exclude_roles.as_deref())?;
            Ok(SourceToolResponse::List(sess.list_source_mounts(&excl)?))
        }
        SourceAction::Audit => {
            let root = args.root.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("source.audit requires `root`".to_string())
            })?;
            let role = match args.role.as_deref() {
                Some(r) => parse_source_role(r)?,
                None => SourceRole::FirstParty,
            };
            let excl =
                parse_exclude_roles(args.exclude_role.as_deref(), args.exclude_roles.as_deref())?;
            let path_remap = match args.path_remap.as_deref() {
                Some(entries) => PathRemapEntry::validate_list(entries)?,
                None => Vec::new(),
            };
            Ok(SourceToolResponse::Audit(
                sess.audit_sources_with_remap_dto(
                    Path::new(root),
                    role,
                    args.func.as_ref().map(|f| f.as_str()),
                    &excl,
                    path_remap,
                )?,
            ))
        }
        SourceAction::AuditExt => {
            let r8 = args.r8_mapping.as_deref().map(Path::new);
            let excl =
                parse_exclude_roles(args.exclude_role.as_deref(), args.exclude_roles.as_deref())?;
            Ok(SourceToolResponse::AuditExt(sess.audit_sources_ext_dto(
                r8,
                None,
                &[],
                args.supply_chain.as_ref(),
                args.func.as_ref().map(|f| f.as_str()),
                &excl,
            )?))
        }
        SourceAction::Resolve => {
            let selector = args.selector.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument(
                    "source.resolve requires `selector` (`@file:line` or `@Struct.field`)"
                        .to_string(),
                )
            })?;
            let excl =
                parse_exclude_roles(args.exclude_role.as_deref(), args.exclude_roles.as_deref())?;
            Ok(SourceToolResponse::Resolve(
                sess.resolve_source_selector_dto(selector, &excl)?,
            ))
        }
    }
}

/// Handle SARIF 2.1.0 export of CWE scan findings using strongly-typed [`SarifLog`].
pub(crate) fn handle_sarif_export(
    session: &ProjectSession,
    binary_uri: Option<&str>,
    promote_f3: Option<bool>,
    use_z3: Option<bool>,
    z3: Option<bool>,
    use_bitwuzla: Option<bool>,
    bitwuzla: Option<bool>,
) -> Result<SarifLog, AgentError> {
    let uri = binary_uri.unwrap_or("binary");
    let promote = promote_f3.unwrap_or(false);
    let backend = resolve_smt_backend(use_z3, z3, use_bitwuzla, bitwuzla)?;
    session.cwe_scan_sarif_with_solver(crate::crate_version(), uri, promote, backend)
}

/// Handle snapshot- or live-emulator-seeded concolic symbolic execution (`query.symbex_snapshot`).
pub(crate) fn handle_query_symbex_snapshot(
    session: &ProjectSession,
    args: &QueryArgs,
) -> Result<LiveConcolicReport, AgentError> {
    let backend = resolve_smt_backend(args.use_z3, args.z3, args.use_bitwuzla, args.bitwuzla)?;
    let target_addr = args.addr.as_ref().map(|a| a.as_str());
    let mut cfg = LiveSymbexConfig::default();
    if let Some(vr) = args.verify_replay {
        cfg.verify_replay = vr;
    }
    if let Some(mp) = args.max_paths {
        cfg.concolic.max_paths = mp.clamp(1, MAX_LIVE_SYMBEX_PATHS);
    }
    if let Some(ref seed) = args.seed {
        return session.symbex_from_snapshot_with_solver(
            seed,
            args.target_block,
            target_addr,
            backend,
            &cfg,
        );
    }
    let sym_regs_owned = args.symbolic_regs.clone().unwrap_or_default();
    let sym_regs: Vec<&str> = sym_regs_owned.iter().map(String::as_str).collect();
    let sym_mem = args.symbolic_mem_ranges.clone().unwrap_or_default();
    session.symbex_from_emu_with_solver(
        &sym_regs,
        &sym_mem,
        args.target_block,
        target_addr,
        backend,
        &cfg,
    )
}

/// Handle extra `query` actions (`api_hash`).
pub(crate) fn handle_query_extra(args: &QueryArgs) -> Result<ApiHashResponse, AgentError> {
    let algo_raw = args.algo.as_deref().unwrap_or("ror13");
    let algo = match algo_raw.trim().to_ascii_lowercase().as_str() {
        "ror13" => ApiHashAlgo::Ror13,
        "djb2" => ApiHashAlgo::Djb2,
        "fnv1a" | "fnv1a32" => ApiHashAlgo::Fnv1a32,
        "murmur3" | "murmur3_32" => ApiHashAlgo::Murmur3_32,
        other => {
            return Err(AgentError::InvalidArgument(format!(
                "unknown api_hash algo `{other}` (expected ror13|djb2|fnv1a32|murmur3_32)"
            )));
        }
    };
    let hash_u64 = args.hash.ok_or_else(|| {
        AgentError::InvalidArgument("query.api_hash requires integer `hash`".to_string())
    })?;
    let hash = u32::try_from(hash_u64)
        .map_err(|_err| AgentError::InvalidArgument("`hash` must fit in u32".to_string()))?;
    let matches = resolve_api_hash(algo, hash);
    Ok(ApiHashResponse {
        algo: algo_raw.to_string(),
        hash: format!("0x{hash:08x}"),
        matches,
    })
}

fn lift_func_for_diff(
    sess: &ProjectSession,
    view: &gndli_core::ProgramView,
    selector: &str,
) -> Result<LiftedFunction, AgentError> {
    let default_space = view
        .default_space()
        .map_or(gndli_core::DEFAULT_RAM_SPACE, |s| s.id);
    let frec = crate::session_mut::resolve_func_in_view(view, selector, default_space)?;
    let mut inner = sess.lock()?;
    let isa = inner.ensure_isa()?;
    let lifter = Lifter::from_compiled_isa_arc(isa, std::sync::Arc::clone(&inner.lift_cache));
    Ok(lift_function(&lifter, view, frec.entry, None)?)
}

fn extract_lifted_bsim_features(
    sess: &ProjectSession,
    view: &gndli_core::ProgramView,
) -> Result<BTreeMap<u64, LiftedFunctionFeatures>, AgentError> {
    let mut out = BTreeMap::new();
    let mut inner = sess.lock()?;
    let isa = inner.ensure_isa()?;
    let const_space = isa.info().const_space;
    let lifter = Lifter::from_compiled_isa_arc(isa, std::sync::Arc::clone(&inner.lift_cache));
    for f in view.functions() {
        if !view
            .segment_at(f.entry)
            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
        {
            continue;
        }
        let Ok(lf) = lift_function(&lifter, view, f.entry, None) else {
            continue;
        };
        let block_count = u32::try_from(lf.blocks.len()).unwrap_or(u32::MAX);
        let mut edge_count = 0u32;
        let mut edge_hasher = blake3::Hasher::new();
        let _d = edge_hasher.update(b"gndli::cfg_edges::v1\0");
        let mut md_acc: u64 = 0xcbf2_9ce4_8422_2325;
        let mut call_sequence = Vec::new();
        let mut mnemonics = Vec::new();
        let mut constants = BTreeSet::new();
        for (idx, bb) in lf.blocks.values().enumerate() {
            let deg = bb.edges.len() as u64;
            md_acc ^= ((idx as u64) << 16) ^ deg;
            md_acc = md_acc.wrapping_mul(0x0100_0000_01b3);
            for inst in &bb.insts {
                mnemonics.push(inst.decoded.mnemonic.to_ascii_lowercase());
                for op in &inst.decoded.ops {
                    for inp in &op.inputs {
                        if inp.space == const_space
                            && inp.offset > 0xff
                            && inp.offset != u64::MAX
                            && inp.offset != u64::from(u32::MAX)
                            && constants.len() < 1_024
                        {
                            let _ins = constants.insert(inp.offset);
                        }
                    }
                }
            }
            for e in &bb.edges {
                if e.kind == CfgEdgeKind::Call {
                    if let Some(t) = e.target
                        && let Some(label) = view
                            .function_at(t)
                            .map(|tf| tf.name.clone())
                            .or_else(|| view.symbols_at(t).first().map(|s| s.name.clone()))
                    {
                        call_sequence.push(label);
                    }
                } else {
                    edge_count = edge_count.saturating_add(1);
                    let src_rel = bb.range.start.wrapping_sub(f.entry.offset);
                    let dst_rel = e
                        .target
                        .map_or(u64::MAX, |t| t.offset.wrapping_sub(f.entry.offset));
                    let _u1 = edge_hasher.update(&src_rel.to_le_bytes());
                    let _u2 = edge_hasher.update(&dst_rel.to_le_bytes());
                }
            }
        }
        let cfg_edge_hash = (edge_count > 0).then(|| *edge_hasher.finalize().as_bytes());
        let md_index = (block_count > 0).then_some(md_acc.max(1));
        let _prev = out.insert(
            f.entry.offset,
            LiftedFunctionFeatures {
                md_index,
                cfg_edge_hash,
                block_count,
                edge_count,
                loop_count: 0,
                call_sequence,
                call_seq_hash: None,
                constants,
                string_refs: BTreeSet::new(),
                mnemonics,
                bsim: None,
                spp: None,
                sig: None,
            },
        );
    }
    Ok(out)
}

fn resolve_bb_target_id(
    key_to_id: &BTreeMap<BlockKey, u64>,
    target: Address,
    ctx: gndli_sleigh::ContextState,
) -> Option<u64> {
    if let Some(&id) = key_to_id.get(&(target, ctx)) {
        return Some(id);
    }
    key_to_id
        .iter()
        .find(|&(&(addr, _), _)| addr == target)
        .map(|(_, &id)| id)
}

fn lifted_to_bb_features(
    lf: &LiftedFunction,
    view: &gndli_core::ProgramView,
) -> Vec<BasicBlockFeatures> {
    let mut key_to_id: BTreeMap<BlockKey, u64> = BTreeMap::new();
    for (idx, &key) in lf.blocks.keys().enumerate() {
        let _prev = key_to_id.insert(key, idx as u64);
    }
    let mut preds_map: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (&key, bb) in &lf.blocks {
        let src_id = key_to_id.get(&key).copied().unwrap_or(0);
        for e in &bb.edges {
            if e.kind != CfgEdgeKind::Call
                && let Some(t) = e.target
                && let Some(dst_id) =
                    resolve_bb_target_id(&key_to_id, t, e.target_context.unwrap_or(key.1))
            {
                preds_map.entry(dst_id).or_default().push(src_id);
            }
        }
    }
    let mut out = Vec::with_capacity(lf.blocks.len());
    for (&key, bb) in &lf.blocks {
        let start = key.0;
        let id = key_to_id.get(&key).copied().unwrap_or(0);
        let mut raw_bytes = Vec::new();
        let mut mnemonics = Vec::new();
        for inst in &bb.insts {
            mnemonics.push(inst.decoded.mnemonic.to_ascii_lowercase());
            if let Ok(bs) = view.read_bytes(inst.decoded.addr, usize::from(inst.decoded.len)) {
                raw_bytes.extend_from_slice(&bs);
            }
        }
        let byte_len = u32::try_from(raw_bytes.len()).unwrap_or(u32::MAX);
        let bytes_hash = (!raw_bytes.is_empty()).then(|| *blake3::hash(&raw_bytes).as_bytes());
        let mut succs = Vec::new();
        let mut callees = BTreeSet::new();
        for e in &bb.edges {
            if e.kind == CfgEdgeKind::Call {
                if let Some(t) = e.target
                    && let Some(label) = view
                        .function_at(t)
                        .map(|tf| tf.name.clone())
                        .or_else(|| view.symbols_at(t).first().map(|s| s.name.clone()))
                {
                    let _ins = callees.insert(label);
                }
            } else if let Some(t) = e.target
                && let Some(dst_id) =
                    resolve_bb_target_id(&key_to_id, t, e.target_context.unwrap_or(key.1))
            {
                succs.push(dst_id);
            }
        }
        let is_exit = succs.is_empty();
        let mut preds = preds_map.remove(&id).unwrap_or_default();
        preds.sort_unstable();
        preds.dedup();
        out.push(BasicBlockFeatures {
            id,
            addr: start,
            byte_len,
            bytes_hash,
            mnemonics,
            spp: None,
            preds,
            succs,
            string_refs: BTreeSet::new(),
            constants: BTreeSet::new(),
            callees,
            is_entry: key == (lf.entry, lf.entry_context),
            is_exit,
            ..BasicBlockFeatures::default()
        });
    }
    out
}
