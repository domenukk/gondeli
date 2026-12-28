// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scoped base `G30` source-vs-binary audit: source tree walk, compile-path remapped DWARF line
//! linking (`C3`), and lifted `MidFunc` UB-elision / dead-zeroize / constant-time checks.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use gndli_core::{Address, FuncId, Perms, SourceCopyleftKind, SourceRole};
use gndli_query::{
    MAX_SOURCE_BYTES, SourceAuditInput, SourceCheckHint, SourceMountEntry, SourceMountRegistry,
    SourceSpan, audit_source_vs_binary, callee_names_from_view, classify_source_line,
};

use super::dto::SourceAuditScope;
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_tools_dto::{SourceAuditDto, SourceAuditFindingDto};
use crate::mcp_v2_ext::MAX_PATH_REMAPS;
use crate::sandbox::SandboxMode;
use crate::session::{ProjectSession, read_regular_file_bounded_checked};

/// Maximum source files scanned during a single `source-audit` walk.
const MAX_AUDIT_SOURCE_FILES: usize = 256;

/// Maximum binary functions audited during a single `source-audit` call.
const MAX_AUDIT_FUNCTIONS: usize = 256;

/// Identifier of the ephemeral mount confining every audited path beneath `root`.
pub(crate) const AUDIT_MOUNT_ID: &str = "audit";

/// `ProgramView` annotation key carrying `file:line` DWARF line records.
pub(crate) const DWARF_LINE_KEY: &str = "dwarf.line";

/// Source file extensions classified by the audit walk.
const AUDITED_SOURCE_EXTENSIONS: &[&str] = &["c", "h", "cc", "cpp", "hpp", "rs", "go"];

/// Inputs for [`ProjectSession::audit_sources_scoped`].
pub(crate) struct ScopedAuditArgs<'a> {
    pub(crate) root: &'a Path,
    pub(crate) role: SourceRole,
    pub(crate) func_selector: Option<&'a str>,
    pub(crate) exclude_roles: &'a [SourceRole],
    pub(crate) path_remap: Vec<(String, String)>,
    pub(crate) scope: SourceAuditScope,
}

/// Result of [`ProjectSession::audit_sources_scoped`].
pub(crate) struct ScopedAuditOutcome {
    pub(crate) audit: SourceAuditDto,
    pub(crate) hints_verified: usize,
    pub(crate) registry: SourceMountRegistry,
}

/// Build the scoped registry holding the single [`AUDIT_MOUNT_ID`] mount for `root`.
pub(crate) fn build_audit_registry(
    root: &Path,
    role: SourceRole,
    exclude_roles: &[SourceRole],
    path_remap: Vec<(String, String)>,
    scope: SourceAuditScope,
) -> Result<SourceMountRegistry, AgentError> {
    if path_remap.len() > MAX_PATH_REMAPS {
        return Err(AgentError::InvalidArgument(format!(
            "`path_remap` exceeds maximum of {MAX_PATH_REMAPS} entries"
        )));
    }
    let mut registry = SourceMountRegistry::default().with_scope(scope.to_source_scope());
    for &r in exclude_roles {
        registry.exclude_role(r);
    }
    registry
        .mount(SourceMountEntry {
            id: AUDIT_MOUNT_ID.to_string(),
            root_label: root.display().to_string(),
            role,
            license: SourceCopyleftKind::Unknown,
            path_remap,
        })
        .map_err(|err| AgentError::InvalidArgument(err.to_string()))?;
    Ok(registry)
}

/// Borrowed `file:line` pair parsed from a DWARF line annotation body.
pub(crate) struct DwarfLineRef<'a> {
    pub(crate) file: &'a str,
    pub(crate) line: u32,
}

/// Owned resolved `(file, line)` key used to link source lines to DWARF program counters.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ResolvedLineKey {
    file: String,
    line: u32,
}

/// Function entry selected for the lifted binary audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AuditTarget {
    entry: Address,
    id: FuncId,
}

/// Parse a `file:line` DWARF line annotation body.
pub(crate) fn split_dwarf_line(text: &str) -> Option<DwarfLineRef<'_>> {
    let (raw_file, line_str) = text.rsplit_once(':')?;
    match line_str.trim().parse::<u32>() {
        Ok(line) => Some(DwarfLineRef {
            file: raw_file.trim(),
            line,
        }),
        Err(_malformed) => None,
    }
}

impl ProjectSession {
    /// Scoped base audit shared by `source.audit` and `source.audit_tiers` (`C3`: every DWARF
    /// compile path and on-disk source path is resolved through `path_remap`).
    pub(crate) fn audit_sources_scoped(
        &self,
        args: ScopedAuditArgs<'_>,
    ) -> Result<ScopedAuditOutcome, AgentError> {
        let sandbox = self.sandbox_mode()?;
        if sandbox.is_secure() && args.scope.includes_source() {
            sandbox.check_regular_dir(args.root)?;
        }
        let root = args.root;
        let role = args.role;
        let registry =
            build_audit_registry(root, role, args.exclude_roles, args.path_remap, args.scope)?;
        let source_visible = args.scope.includes_source() && !registry.is_role_excluded(role);
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let callees = callee_names_from_view(&view);

        // Index DWARF line annotations after resolving each compile-time path through `path_remap`.
        let mut remapped_dwarf_pcs: BTreeMap<ResolvedLineKey, Address> = BTreeMap::new();
        if source_visible {
            for ann in view.annotations() {
                if ann.key != DWARF_LINE_KEY {
                    continue;
                }
                if let Some(rec) = split_dwarf_line(&ann.text)
                    && let Ok(resolved) = registry.resolve_path(AUDIT_MOUNT_ID, rec.file)
                {
                    let key = ResolvedLineKey {
                        file: resolved,
                        line: rec.line,
                    };
                    let _prev = remapped_dwarf_pcs.entry(key).or_insert(ann.addr);
                }
            }
        }

        let mut targets: Vec<AuditTarget> = if let Some(sel) = args.func_selector {
            let f = crate::session_mut::resolve_func_in_view(&view, sel, inner.default_space())?;
            vec![AuditTarget {
                entry: f.entry,
                id: f.id,
            }]
        } else {
            let mut v: Vec<AuditTarget> = view
                .functions()
                .filter(|f| {
                    view.segment_at(f.entry)
                        .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                })
                .map(|f| AuditTarget {
                    entry: f.entry,
                    id: f.id,
                })
                .collect();
            v.sort();
            v
        };
        targets.truncate(MAX_AUDIT_FUNCTIONS);

        let mut checks = Vec::new();
        let mut files_scanned = 0usize;
        if source_visible && root.is_dir() {
            let default_pc = targets
                .first()
                .map_or(Address::new(inner.default_space(), 0), |t| t.entry);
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
        let hints_verified = checks.iter().filter(|h| !h.span.unverified_source).count();

        let mut findings = Vec::new();
        let mut funcs_audited = 0usize;
        let has_isa = inner.isa.is_some()
            || inner.resolved_sleigh_dir().is_some()
            || inner.cache_dir.is_some();
        if has_isa && args.scope.includes_binary_comparison() {
            for target in targets {
                if let Ok(mid) = inner.mid_for_func(target.id)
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
        Ok(ScopedAuditOutcome {
            audit: SourceAuditDto {
                root: root.display().to_string(),
                files_scanned,
                hints_collected: checks.len(),
                functions_audited: funcs_audited,
                finding_count: items.len(),
                findings: items,
            },
            hints_verified,
            registry,
        })
    }
}

struct SourceHintWalkCtx<'a> {
    root: &'a Path,
    role: SourceRole,
    default_pc: Address,
    sandbox: SandboxMode,
    registry: &'a SourceMountRegistry,
    dwarf_pcs: &'a BTreeMap<ResolvedLineKey, Address>,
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
    let mut entries = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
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
            if !ext
                .as_deref()
                .is_some_and(|e| AUDITED_SOURCE_EXTENSIONS.contains(&e))
            {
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
            let resolved_file = match ctx.registry.resolve_path(AUDIT_MOUNT_ID, &rel) {
                Ok(resolved) => resolved,
                Err(_err) => rel.clone(),
            };
            for (idx, line) in text.lines().enumerate() {
                if let Some(kind) = classify_source_line(line) {
                    let line_no = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
                    let key = ResolvedLineKey {
                        file: resolved_file.clone(),
                        line: line_no,
                    };
                    let matched = ctx.dwarf_pcs.get(&key).copied();
                    let pc = matched.unwrap_or(ctx.default_pc);
                    let unverified_source = matched.is_none();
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
