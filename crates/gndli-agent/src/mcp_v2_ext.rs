//! Extended strongly-typed MCP v2 composite tool handlers (`fuzz`, `source`, `sarif`,
//! `api_hash`, `symbex_snapshot`) and thin re-exported helpers bridging `gndli-sleigh`,
//! `gndli-loader`, and `gndli-query` for `gndli-cli`.

use std::fs;
use std::path::Path;

use gndli_core::{FastSet, SourceCopyleftKind, SourceRole, new_fast_set};
use gndli_query::{
    ApiHashAlgo, Finding, LiveConcolicReport, LiveSymbexConfig, PromotionConfig, SarifLog,
    SourceMountEntry, findings_to_sarif_log, resolve_api_hash,
};
use serde::Serialize;

use crate::codec::{encode_hex, format_hex_addr, parse_arch};
use crate::error::AgentError;
pub(crate) use crate::mcp_diff::handle_diff_tool;
use crate::mcp_tools::{SourceOverlayToolResponse, resolve_smt_backend, tool_source_overlay};
use crate::mcp_tools_args::SourceOverlayArgs;
use crate::mcp_tools_dto::{
    ApiHashResponse, CryptoHitItemDto, CryptoScanResponse, RopGadgetItemDto, RopScanResponse,
    SourceAuditDto, SourceMountDto, SourceMountListDto, SourceUnmountDto,
};
use crate::mcp_types::PathRemapEntry;
use crate::mcp_v2_args::{FuzzArgs, QueryArgs, SourceAction, SourceArgs};
use crate::sandbox::SandboxMode;
use crate::session::{AgentWorkspace, ProjectSession};
use crate::session_fuzz::{FuzzRunRequest, FuzzRunSummary};
use crate::session_gate::AuditSourcesExtDto;
use crate::session_overlay_ext::OverlayEnrichDto;
use crate::session_source_tiers::SourceTierAuditDto;
use crate::session_types::SourceResolveDto;

/// Maximum fuzz iterations permitted via a single MCP `fuzz` tool call.
const MCP_MAX_FUZZ_ITERS: u64 = 100_000;

/// Default fuzz iterations when omitted.
const DEFAULT_MCP_FUZZ_ITERS: u64 = 1_000;

/// Default maximum instructions per fuzz iteration.
const DEFAULT_FUZZ_INSNS_PER_ITER: u64 = 10_000;

/// Default mutated input buffer size for MCP fuzzing.
const DEFAULT_FUZZ_INPUT_MAX_LEN: usize = 64;

/// Maximum concolic paths permitted in `symbex_snapshot`.
const MAX_LIVE_SYMBEX_PATHS: usize = 10_000;

/// Maximum number of `path_remap` rules accepted on a single `SourceMount` operation.
pub const MAX_PATH_REMAPS: usize = 256;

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
    AuditTiers(Box<SourceTierAuditDto>),
    OverlayEnrich(Box<OverlayEnrichDto>),
}

/// Parse and syntactically validate a single `FROM=TO` compile-path remap specification.
///
/// Root-confinement and normalization checks are additionally enforced by
/// [`gndli_query::SourceMountRegistry::mount`].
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

/// Handle `source` overlay and `SourceMount` actions under the effective `sandbox`.
pub(crate) fn handle_source_tool(
    workspace: &AgentWorkspace,
    args: &SourceArgs,
    sandbox: SandboxMode,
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
        SourceAction::AuditTiers => {
            let root = args.root.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("source.audit_tiers requires `root`".to_string())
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
            let req = args.tiers.to_request(
                Path::new(root),
                role,
                args.func.as_ref().map(|f| f.as_str()),
                excl,
                path_remap,
            );
            if let Some(ref tb) = req.tier_b {
                crate::session_source_tiers::check_tier_b_allowed(tb, sandbox)?;
            }
            Ok(SourceToolResponse::AuditTiers(Box::new(
                sess.source_audit_tiers_dto(&req)?,
            )))
        }
        SourceAction::OverlayEnrich => {
            let sel = args.func.as_ref().map(|f| f.as_str()).ok_or_else(|| {
                AgentError::InvalidArgument("source.overlay_enrich requires `func`".to_string())
            })?;
            Ok(SourceToolResponse::OverlayEnrich(Box::new(
                sess.source_overlay_enriched_dto(sel, &args.enrich.to_request())?,
            )))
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

/// Maximum `--max-prefix` byte window accepted by `query.rop`.
const MAX_ROP_PREFIX_BYTES: usize = 64;

/// Maximum `--max-gadgets` result cap accepted by `query.rop`.
const MAX_ROP_GADGETS: usize = 100_000;

/// Maximum hits returned by `query.crypto_scan`.
const MAX_CRYPTO_HITS: usize = 100_000;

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

/// Handle `query(action="rop")` wrapping [`gndli_loader::scan_gadgets_view`] on the active `ProgramView`.
pub(crate) fn handle_query_rop(
    session: &ProjectSession,
    args: &QueryArgs,
) -> Result<RopScanResponse, AgentError> {
    let view = session.view()?;
    let arch_id = match args.query.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(override_arch) => parse_arch(override_arch)?,
        None => view.arch(),
    };
    let gadget_arch = gndli_loader::GadgetArch::from_arch_id(arch_id).ok_or_else(|| {
        AgentError::Unsupported(format!(
            "query.rop is unsupported for architecture `{arch_id}` (expected x86_64, aarch64, riscv32, or riscv64)"
        ))
    })?;
    let mut cfg = gndli_loader::GadgetScanConfig::for_arch(gadget_arch);
    if let Some(prefix) = args.max_prefix_bytes {
        if !(1..=MAX_ROP_PREFIX_BYTES).contains(&prefix) {
            return Err(AgentError::InvalidArgument(format!(
                "`max_prefix_bytes` must be in 1..={MAX_ROP_PREFIX_BYTES}"
            )));
        }
        cfg.max_prefix_bytes = prefix;
    }
    if let Some(cap) = args.max_gadgets.or(args.limit) {
        if !(1..=MAX_ROP_GADGETS).contains(&cap) {
            return Err(AgentError::InvalidArgument(format!(
                "`max_gadgets` must be in 1..={MAX_ROP_GADGETS}"
            )));
        }
        cfg.max_gadgets = cap;
    }
    if let Some(exec_only) = args.executable_only {
        cfg.executable_only = exec_only;
    }
    if let Some(dedup) = args.dedup {
        cfg.deduplicate_bytes = dedup;
    }
    let raw = gndli_loader::scan_gadgets_view(&view, &cfg);
    let gadgets: Vec<RopGadgetItemDto> = raw
        .into_iter()
        .map(|g| RopGadgetItemDto {
            addr: format_hex_addr(g.addr.offset),
            kind: g.kind,
            tail_mnemonic: g.tail_mnemonic,
            bytes_hex: encode_hex(&g.bytes),
            tail_offset: g.tail_offset,
            disassembly_hint: g.disassembly_hint,
        })
        .collect();
    Ok(RopScanResponse {
        arch: gadget_arch.as_str(),
        executable_only: cfg.executable_only,
        max_prefix_bytes: cfg.max_prefix_bytes,
        count: gadgets.len(),
        gadgets,
    })
}

/// Handle `query(action="crypto_scan")` wrapping [`gndli_loader::scan_crypto_view`] on the active `ProgramView`.
pub(crate) fn handle_query_crypto_scan(
    session: &ProjectSession,
    args: &QueryArgs,
) -> Result<CryptoScanResponse, AgentError> {
    let view = session.view()?;
    let mut cfg = gndli_loader::CryptoScanConfig::default();
    if let Some(exec_only) = args.executable_only {
        cfg.executable_only = exec_only;
    }
    if let Some(limit) = args.limit {
        if !(1..=MAX_CRYPTO_HITS).contains(&limit) {
            return Err(AgentError::InvalidArgument(format!(
                "`limit` must be in 1..={MAX_CRYPTO_HITS}"
            )));
        }
        cfg.max_hits = limit;
    }
    let raw = gndli_loader::scan_crypto_view(&view, &cfg);
    let hits: Vec<CryptoHitItemDto> = raw
        .into_iter()
        .map(|h| CryptoHitItemDto {
            addr: format_hex_addr(h.addr.offset),
            algo: h.algo,
            name: h.name,
            endian: h.endian.to_string(),
            len: h.len,
        })
        .collect();
    Ok(CryptoScanResponse {
        executable_only: cfg.executable_only,
        count: hits.len(),
        hits,
    })
}
