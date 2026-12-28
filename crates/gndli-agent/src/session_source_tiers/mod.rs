// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scoped `G30` source audit pipeline (`A3.2`) wiring Tier-A ingestion
//! ([`DefaultTierAIngestor`] / [`ingest_tier_a_into`]), opt-in Tier-B hermetic builds
//! (`TierBRunner` / `parse_compile_commands_json`, denied under `--secure`),
//! [`SourceToBinaryAligner`], [`LayoutDriftChecker::check_struct`], and [`link_jni_natives`]
//! into [`ProjectSession`].

#![forbid(unsafe_code)]

mod audit;
mod dto;
pub mod mcp_args;
#[cfg(not(target_arch = "wasm32"))]
mod tier_b;

use std::path::Path;

use gndli_core::{AddressSpaceId, DEFAULT_RAM_SPACE, ProgramView, SourceRole};
use gndli_query::{
    DefaultTierAIngestor, DexNativeMethod, DwarfLineRecord, GoPclnEntry, LayoutDriftChecker,
    MacroCatalog, RegisteredNativeBinding, SourceMountRegistry, SourceSpanIndex,
    SourceToBinaryAligner, TierABundle, TierAIngestStats, ingest_tier_a_into, link_jni_natives,
};

pub(crate) use audit::ScopedAuditArgs;
pub use dto::{
    AlignmentReportDto, DexNativeArg, DwarfLineArg, GoPclnArg, JniLinkDto, JniLinkInput,
    LayoutReportDto, RegisteredNativeArg, SourceAlignArg, SourceAuditScope, SourceTierAuditDto,
    SourceTierReportDto, SourceTierRequest, SourceTierStage, TierAInput, TierAReportDto,
    TierBEntryDto, TierBReportDto, TierBRequest,
};
/// Re-exported source-side struct layout consumed by `--layouts` / MCP `layouts`.
pub use gndli_query::SourceStructLayout;

use crate::codec::{format_hex_addr, parse_qualified_address};
use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::mcp_tools_dto::SourceAuditDto;
use crate::mcp_v2_ext::parse_source_role;
use crate::sandbox::SandboxMode;
use crate::session::ProjectSession;
use audit::{AUDIT_MOUNT_ID, DWARF_LINE_KEY, split_dwarf_line};

/// Maximum DWARF line annotations harvested from the loaded binary for Tier-A.
const MAX_TIER_A_BINARY_RECORDS: usize = 65_536;

/// Maximum records accepted in a supplied Tier-A bundle.
const MAX_TIER_A_SUPPLIED_RECORDS: usize = 65_536;

/// Maximum explicit alignment requests per audit.
const MAX_ALIGN_REQUESTS: usize = 1_024;

/// Maximum source struct layouts checked per audit.
const MAX_LAYOUT_CHECKS: usize = 4_096;

/// Maximum DEX methods plus `RegisterNatives` bindings accepted per audit.
const MAX_JNI_INPUTS: usize = 65_536;

/// Fail closed unless Tier-B is explicitly opted into outside `--secure`.
pub(crate) fn check_tier_b_allowed(
    req: &TierBRequest,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    if sandbox.is_secure() {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}Tier-B compile execution (--allow-tier-b) is forbidden in --secure mode"
        )));
    }
    if !req.allow_untrusted_build {
        return Err(AgentError::InvalidArgument(
            "Tier-B compile_commands.json execution requires explicit --allow-tier-b".to_string(),
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn run_tier_b_stage(
    root: &Path,
    req: &TierBRequest,
    sandbox: SandboxMode,
) -> Result<TierBReportDto, AgentError> {
    tier_b::run_tier_b(root, req, sandbox)
}

#[cfg(target_arch = "wasm32")]
fn run_tier_b_stage(
    root: &Path,
    req: &TierBRequest,
    sandbox: SandboxMode,
) -> Result<TierBReportDto, AgentError> {
    check_tier_b_allowed(req, sandbox)?;
    let _unused = root;
    Err(AgentError::Unsupported(
        "Tier-B hermetic builds require a native Linux host with bwrap".to_string(),
    ))
}

fn validate_request(req: &SourceTierRequest, sandbox: SandboxMode) -> Result<(), AgentError> {
    if let Some(ref tb) = req.tier_b {
        check_tier_b_allowed(tb, sandbox)?;
    }
    if let Some(ref ta) = req.tier_a
        && ta.record_count() > MAX_TIER_A_SUPPLIED_RECORDS
    {
        return Err(AgentError::InvalidArgument(format!(
            "Tier-A bundle exceeds maximum of {MAX_TIER_A_SUPPLIED_RECORDS} records"
        )));
    }
    if req.align.len() > MAX_ALIGN_REQUESTS {
        return Err(AgentError::InvalidArgument(format!(
            "alignment requests exceed maximum of {MAX_ALIGN_REQUESTS}"
        )));
    }
    if req.layouts.len() > MAX_LAYOUT_CHECKS {
        return Err(AgentError::InvalidArgument(format!(
            "layout checks exceed maximum of {MAX_LAYOUT_CHECKS}"
        )));
    }
    if let Some(ref jni) = req.jni
        && jni.dex_methods.len().saturating_add(jni.registered.len()) > MAX_JNI_INPUTS
    {
        return Err(AgentError::InvalidArgument(format!(
            "JNI inputs exceed maximum of {MAX_JNI_INPUTS} entries"
        )));
    }
    Ok(())
}

/// Accumulated Tier-A indices consumed by later stages.
struct TierAState {
    report: TierAReportDto,
    span_index: SourceSpanIndex,
    layouts: Vec<SourceStructLayout>,
}

fn add_stats(acc: &mut TierAIngestStats, next: TierAIngestStats) {
    acc.spans_inserted = acc.spans_inserted.saturating_add(next.spans_inserted);
    acc.macros_inserted = acc.macros_inserted.saturating_add(next.macros_inserted);
    acc.layouts_inserted = acc.layouts_inserted.saturating_add(next.layouts_inserted);
    acc.rejected_paths = acc.rejected_paths.saturating_add(next.rejected_paths);
}

fn binary_dwarf_records(view: &ProgramView) -> Vec<DwarfLineRecord> {
    view.annotations()
        .filter(|ann| ann.key == DWARF_LINE_KEY)
        .filter_map(|ann| {
            split_dwarf_line(&ann.text).map(|rec| DwarfLineRecord {
                pc: ann.addr,
                file: rec.file.to_string(),
                line: rec.line,
                col: 0,
                inline_caller: None,
            })
        })
        .take(MAX_TIER_A_BINARY_RECORDS)
        .collect()
}

fn supplied_bundle(
    input: &TierAInput,
    role: SourceRole,
    space: AddressSpaceId,
) -> Result<TierABundle, AgentError> {
    let mut go_pclntab = Vec::with_capacity(input.go_pclntab.len());
    for e in &input.go_pclntab {
        go_pclntab.push(GoPclnEntry {
            pc: parse_qualified_address(&e.pc, space)?,
            name: e.name.clone(),
            file: e.file.clone(),
            line: e.line,
        });
    }
    let mut dwarf_lines = Vec::with_capacity(input.dwarf_lines.len());
    for d in &input.dwarf_lines {
        dwarf_lines.push(DwarfLineRecord {
            pc: parse_qualified_address(&d.pc, space)?,
            file: d.file.clone(),
            line: d.line,
            col: d.col,
            inline_caller: None,
        });
    }
    Ok(TierABundle {
        mount_id: Some(AUDIT_MOUNT_ID.to_string()),
        role,
        unverified_source: input.unverified_source,
        go_pclntab,
        dwarf_lines,
        debug_macros: input.debug_macros.clone(),
        btf_types: input.btf_types.clone(),
    })
}

fn run_tier_a(
    view: &ProgramView,
    req: &SourceTierRequest,
    registry: &SourceMountRegistry,
    space: AddressSpaceId,
) -> Result<TierAState, AgentError> {
    let mut span_index = SourceSpanIndex::new();
    let mut macros = MacroCatalog::new();
    let mut layouts = Vec::new();
    let mut stats = TierAIngestStats::default();
    let binary = TierABundle {
        mount_id: Some(AUDIT_MOUNT_ID.to_string()),
        role: req.role,
        unverified_source: false,
        dwarf_lines: binary_dwarf_records(view),
        ..TierABundle::default()
    };
    let binary_dwarf_records = binary.dwarf_lines.len();
    add_stats(
        &mut stats,
        ingest_tier_a_into(
            &DefaultTierAIngestor,
            &binary,
            registry,
            &mut span_index,
            &mut macros,
            &mut layouts,
        )?,
    );
    let mut supplied_records = 0usize;
    if let Some(ref input) = req.tier_a {
        supplied_records = input.record_count();
        let bundle = supplied_bundle(input, req.role, space)?;
        add_stats(
            &mut stats,
            ingest_tier_a_into(
                &DefaultTierAIngestor,
                &bundle,
                registry,
                &mut span_index,
                &mut macros,
                &mut layouts,
            )?,
        );
    }
    Ok(TierAState {
        report: TierAReportDto {
            stats,
            binary_dwarf_records,
            supplied_records,
            indexed_pcs: span_index.len(),
            macros: macros.len(),
        },
        span_index,
        layouts,
    })
}

fn run_alignment(
    view: &ProgramView,
    req: &SourceTierRequest,
    registry: &SourceMountRegistry,
    span_index: &SourceSpanIndex,
    space: AddressSpaceId,
) -> Result<Vec<AlignmentReportDto>, AgentError> {
    let mut out = Vec::with_capacity(req.align.len());
    for a in &req.align {
        let func = crate::session_mut::resolve_func_in_view(view, &a.func, space)?;
        let file = registry
            .resolve_path(AUDIT_MOUNT_ID, &a.file)
            .map_err(|err| AgentError::InvalidArgument(err.to_string()))?;
        let outcome = SourceToBinaryAligner::align_function(
            func.entry,
            &file,
            a.line,
            a.unverified_source,
            span_index,
            registry.excluded_roles(),
        );
        out.push(AlignmentReportDto {
            file,
            line: a.line,
            func: a.func.clone(),
            entry: format_hex_addr(func.entry.offset),
            status: outcome.status,
            matched_pc: outcome.matched_pc.map(|pc| format_hex_addr(pc.offset)),
            reason: outcome.reason,
        });
    }
    Ok(out)
}

fn run_layout_drift(view: &ProgramView, layouts: &[SourceStructLayout]) -> Vec<LayoutReportDto> {
    layouts
        .iter()
        .take(MAX_LAYOUT_CHECKS)
        .map(|layout| LayoutReportDto {
            name: layout.name.clone(),
            report: LayoutDriftChecker::check_struct(layout, view.types()),
        })
        .collect()
}

fn run_jni_link(
    view: &ProgramView,
    input: &JniLinkInput,
    default_role: SourceRole,
    registry: &SourceMountRegistry,
    space: AddressSpaceId,
) -> Result<Vec<JniLinkDto>, AgentError> {
    let mut dex = Vec::with_capacity(input.dex_methods.len());
    for d in &input.dex_methods {
        dex.push(DexNativeMethod {
            class_name: d.class_name.clone(),
            method_name: d.method_name.clone(),
            descriptor: d.descriptor.clone(),
            file: d.file.clone(),
            line: d.line,
            role: match d.role.as_deref() {
                Some(raw) => parse_source_role(raw)?,
                None => default_role,
            },
        });
    }
    let mut registered = Vec::with_capacity(input.registered.len());
    for r in &input.registered {
        registered.push(RegisteredNativeBinding {
            class_name: r.class_name.clone(),
            method_name: r.method_name.clone(),
            descriptor: r.descriptor.clone(),
            fn_ptr: parse_qualified_address(&r.fn_ptr, space)?,
        });
    }
    Ok(link_jni_natives(&dex, view, &registered, registry)
        .into_iter()
        .map(|link| JniLinkDto {
            class_name: link.dex.class_name,
            method_name: link.dex.method_name,
            descriptor: link.dex.descriptor,
            native_addr: format_hex_addr(link.native_addr.offset),
            native_symbol: link.native_symbol,
            kind: link.kind,
            unverified_source: link.unverified_source,
        })
        .collect())
}

fn default_space_of(view: &ProgramView) -> AddressSpaceId {
    view.default_space().map_or(DEFAULT_RAM_SPACE, |s| s.id)
}

impl ProjectSession {
    /// Audit external source lines under `root` against lifted binary `MidFunc`s with explicit
    /// compile-path `path_remap` rules applied via `SourceMountRegistry::resolve_path` to bridge
    /// compile-time DWARF line annotations and on-disk source files (`C3`).
    pub fn audit_sources_with_remap_dto(
        &self,
        root: &Path,
        role: SourceRole,
        func_selector: Option<&str>,
        exclude_roles: &[SourceRole],
        path_remap: Vec<(String, String)>,
    ) -> Result<SourceAuditDto, AgentError> {
        Ok(self
            .audit_sources_scoped(ScopedAuditArgs {
                root,
                role,
                func_selector,
                exclude_roles,
                path_remap,
                scope: SourceAuditScope::Both,
            })?
            .audit)
    }

    /// Run the full scoped source audit (`--scope binary|source|both`): base audit, Tier-A
    /// debug-info ingestion, opt-in Tier-B hermetic builds (denied under `--secure`),
    /// `SourceToBinaryAligner` alignment, `LayoutDriftChecker` layout checks, and JNI linking.
    pub fn source_audit_tiers_dto(
        &self,
        req: &SourceTierRequest,
    ) -> Result<SourceTierAuditDto, AgentError> {
        let sandbox = self.sandbox_mode()?;
        validate_request(req, sandbox)?;
        let base = self.audit_sources_scoped(ScopedAuditArgs {
            root: &req.root,
            role: req.role,
            func_selector: req.func.as_deref(),
            exclude_roles: &req.exclude_roles,
            path_remap: req.path_remap.clone(),
            scope: req.scope,
        })?;
        let mut tiers = SourceTierReportDto::default();
        let view = self.view()?;
        let space = default_space_of(&view);

        let mut tier_a = None;
        if req.scope.includes_source() {
            let state = run_tier_a(&view, req, &base.registry, space)?;
            tiers.tier_a = Some(state.report.clone());
            tier_a = Some(state);
            if let Some(ref tb) = req.tier_b {
                tiers.tier_b = Some(run_tier_b_stage(&req.root, tb, sandbox)?);
            }
        } else {
            tiers.skipped_stages.extend([
                SourceTierStage::SourceWalk,
                SourceTierStage::TierA,
                SourceTierStage::TierB,
            ]);
        }

        match tier_a {
            Some(state) if req.scope.includes_binary_comparison() => {
                tiers.alignments =
                    run_alignment(&view, req, &base.registry, &state.span_index, space)?;
                let mut layouts = state.layouts;
                layouts.extend(req.layouts.iter().cloned());
                tiers.layouts = run_layout_drift(&view, &layouts);
                if let Some(ref jni) = req.jni {
                    tiers.jni_links = run_jni_link(&view, jni, req.role, &base.registry, space)?;
                }
            }
            _ => tiers.skipped_stages.extend([
                SourceTierStage::BinaryAudit,
                SourceTierStage::Alignment,
                SourceTierStage::LayoutDrift,
                SourceTierStage::JniLink,
            ]),
        }

        Ok(SourceTierAuditDto {
            scope: req.scope,
            audit: base.audit,
            hints_verified: base.hints_verified,
            tiers,
        })
    }
}
