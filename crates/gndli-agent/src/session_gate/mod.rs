//! Gate P+ integration wrappers wiring `gndli-query` (`VerifyRecompEngine`, `deobf_dyn`,
//! `taint_concolic`, `fleet`, `source_mount_tier`, `source_mount_ext`) and optional
//! `gndli-loader::polyglot` into [`ProjectSession`] (keeping `wasm32-unknown-unknown` clean).

mod deobf;
mod dto;

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{Address, BlockId, Perms, SourceRole};
use gndli_query::{
    BinaryFlagEvidence, BuildProfile, ConfigFlagInferrer, MacroCatalog, MiscompileCheck, R8Mapping,
    SourceScope, SupplyChainInput, SymTarget, TaintConcolicConfig, audit_miscompile,
    audit_supply_chain, taint_concolic_from_emu,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_query::{FleetIndex, fleet_cwe_suite, fleet_query};
#[cfg(not(target_arch = "wasm32"))]
use gndli_query::{QueryBudget, VerifyRecompConfig, VerifyRecompEngine, VerifyRecompInputs};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

pub use dto::{
    AuditSourcesExtDto, DeobfDynProbeDto, FleetCweScanDto, FleetDirResultDto, FleetQueryDto,
    R8MappingSummaryDto, TaintConcolicDto, WxOepDto,
};

use crate::codec::{format_hex_addr, parse_qualified_address};
use crate::error::AgentError;
#[cfg(not(target_arch = "wasm32"))]
use crate::error::SANDBOX_VIOLATION_PREFIX;
use crate::sandbox::SmtBackend;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::DEFAULT_LIFT_CACHE_CAP;
use crate::session::{
    DecompileAllOptions, ProjectSession, SessionInner, read_regular_file_bounded_checked,
};
use crate::session_mut::resolve_func_in_view;

/// Parse a CLI/MCP recompilation profile selector (`faithful`, `c11`, `rust2024`).
pub fn parse_build_profile(raw: &str) -> Result<BuildProfile, AgentError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "faithful" => Ok(BuildProfile::Faithful),
        "c11" | "strict-c11" | "strict_iso_c11" => Ok(BuildProfile::StrictIsoC11),
        "rust2024" | "rust" | "rs" => Ok(BuildProfile::Rust2024),
        other => Err(AgentError::InvalidArgument(format!(
            "invalid recompilation profile `{other}` (expected faithful|c11|rust2024)"
        ))),
    }
}

/// Inspect optional polyglot runtime containers (Android APK/DEX/AXML/ARSC, Wasm, Hermes,
/// Dart AOT, IL2CPP, Electron ASAR, Python `.pyc`) returning a strongly-typed inspection report.
#[cfg(feature = "polyglot")]
#[must_use]
pub fn inspect_polyglot_bytes_dto(
    bytes: &[u8],
) -> Option<Result<gndli_loader::RuntimeInspection, AgentError>> {
    let _kind = gndli_loader::polyglot::detect_runtime(bytes)?;
    Some(gndli_loader::polyglot::inspect_runtime(bytes).map_err(AgentError::Loader))
}

/// Inspect optional polyglot runtime containers (Android APK/DEX/AXML/ARSC, Wasm, Hermes,
/// Dart AOT, IL2CPP, Electron ASAR, Python `.pyc`) when the `polyglot` feature is enabled.
#[cfg(feature = "polyglot")]
// HYGIENE: compat wrapper removed in w13-mcp-typed
#[must_use]
pub fn inspect_polyglot_bytes(bytes: &[u8]) -> Option<Result<Value, AgentError>> {
    inspect_polyglot_bytes_dto(bytes)
        .map(|res| res.and_then(|rep| serde_json::to_value(rep).map_err(AgentError::Json)))
}

impl ProjectSession {
    /// Run host-only sandboxed L0/L1/L2 recompilation verification via `VerifyRecompEngine`,
    /// returning the strongly-typed [`gndli_query::VerifyRecompReport`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn verify_recomp_dto(
        &self,
        profile: BuildProfile,
        unverified_source: bool,
        cc_path: Option<PathBuf>,
        rustc_sysroot: Option<PathBuf>,
    ) -> Result<gndli_query::VerifyRecompReport, AgentError> {
        let _span = tracing::debug_span!("verify_recomp", ?profile).entered();
        let (sandbox, policy, revision, big_endian) = {
            let inner = self.lock()?;
            let view = inner.view()?;
            (
                inner.sandbox_mode,
                inner.analysis_policy,
                view.revision(),
                view.endian() == gndli_core::Endianness::Big,
            )
        };
        policy.check_decompile("verify_recomp")?;
        if sandbox.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}recompilation verification (--recomp) is forbidden in --secure mode"
            )));
        }
        let source = match profile {
            BuildProfile::Rust2024 => self.export_rs(None, None)?.source,
            BuildProfile::Faithful | BuildProfile::StrictIsoC11 => self.export_c(None)?.source,
        };
        let mut cfg = VerifyRecompConfig {
            profile,
            secure: false,
            policy: policy.decompile,
            big_endian,
            unverified_source,
            ..VerifyRecompConfig::default()
        };
        if let Some(cc) = cc_path {
            cfg.cc_path = cc;
        }
        if rustc_sysroot.is_some() {
            cfg.rustc_sysroot = rustc_sysroot;
        }
        let engine = VerifyRecompEngine::new(cfg);
        let inputs = VerifyRecompInputs {
            revision,
            ..VerifyRecompInputs::default()
        };
        Ok(engine.verify_source(&source, &inputs)?)
    }

    /// Run host-only sandboxed L0/L1/L2 recompilation verification via `VerifyRecompEngine`.
    ///
    /// Strictly respects `SandboxMode::Secure` (compilation/exec denied) and
    /// `DecompilePolicy::Forbidden` (`--no-decompile` denies C/Rust export & recompilation).
    #[cfg(not(target_arch = "wasm32"))]
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn verify_recomp(
        &self,
        profile: BuildProfile,
        unverified_source: bool,
        cc_path: Option<PathBuf>,
        rustc_sysroot: Option<PathBuf>,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.verify_recomp_dto(
            profile,
            unverified_source,
            cc_path,
            rustc_sysroot,
        )?)?)
    }

    /// `wasm32` stub returning [`AgentError::Unsupported`].
    #[cfg(target_arch = "wasm32")]
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn verify_recomp(
        &self,
        _profile: BuildProfile,
        _unverified_source: bool,
        _cc_path: Option<PathBuf>,
        _rustc_sysroot: Option<PathBuf>,
    ) -> Result<Value, AgentError> {
        Err(AgentError::Unsupported(
            "VerifyRecompEngine is unsupported on wasm32".to_string(),
        ))
    }

    /// Run dynamic/structural 7-stage deobfuscation telemetry returning a strongly-typed
    /// [`DeobfDynProbeDto`], extracting `.init_array`/`.eh_frame` from raw ELF sections (with
    /// segment fallback), auto-spawning or snapshotting an isolated emulator, and optionally
    /// committing dirty overlay/OEP pages back into `ProgramDb` when `commit_overlay` is `true`.
    pub fn deobf_dyn_probe_dto(
        &self,
        func_selector: Option<&str>,
        run_init_array: bool,
        eh_frame_max_stub: u64,
        commit_overlay: bool,
    ) -> Result<DeobfDynProbeDto, AgentError> {
        let mut inner = self.lock()?;
        if commit_overlay {
            self.in_flight.ensure_idle("commit deobf overlay")?;
        }
        deobf::run_deobf_dyn_probe(
            &mut inner,
            func_selector,
            run_init_array,
            eh_frame_max_stub,
            commit_overlay,
        )
    }

    /// Run dynamic/structural 7-stage deobfuscation telemetry via `gndli_query::deobf_dyn`.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn deobf_dyn_probe(
        &self,
        func_selector: Option<&str>,
        run_init_array: bool,
        eh_frame_max_stub: u64,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.deobf_dyn_probe_dto(
            func_selector,
            run_init_array,
            eh_frame_max_stub,
            false,
        )?)?)
    }

    /// Run `Taint -> Concolic` exploration with LUT auto-concretization on the active emulator,
    /// returning a strongly-typed [`TaintConcolicDto`].
    pub fn taint_concolic_dto(
        &self,
        target_addr: Option<&str>,
        target_block: Option<u64>,
        backend: SmtBackend,
        config: &TaintConcolicConfig,
    ) -> Result<TaintConcolicDto, AgentError> {
        let mut inner = self.lock()?;
        let solver = backend.build_solver(inner.sandbox_mode)?;
        let default_space = inner.default_space();
        let isa = inner.ensure_isa()?;
        let target = if let Some(bid) = target_block {
            SymTarget::Block(BlockId(bid))
        } else if let Some(a_str) = target_addr {
            SymTarget::Site(parse_qualified_address(a_str, default_space)?)
        } else {
            SymTarget::Return
        };
        let shadow = inner
            .emu
            .as_mut()
            .ok_or(AgentError::NoEmulator)?
            .shadow_mut()
            .clone();
        let shadow_mode = shadow.mode();
        let emu = inner.emu.as_ref().ok_or(AgentError::NoEmulator)?;
        let report = taint_concolic_from_emu(emu, &shadow, &isa, target, solver.as_ref(), config)?;
        let note = (!shadow_mode.is_enabled()).then(|| {
            "shadow taint mode is Off; run emu_run with taint=true to enable BitExact shadow tracking before taint_concolic"
                .to_string()
        });
        Ok(TaintConcolicDto {
            report,
            shadow_mode: format!("{shadow_mode:?}"),
            note,
        })
    }

    /// Run `Taint -> Concolic` exploration with LUT auto-concretization on the active emulator.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn taint_concolic(
        &self,
        target_addr: Option<&str>,
        target_block: Option<u64>,
        backend: SmtBackend,
        config: &TaintConcolicConfig,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.taint_concolic_dto(
            target_addr,
            target_block,
            backend,
            config,
        )?)?)
    }

    /// Return the sorted `(offset, has_breakpoint)` pairs for allocator hooks currently installed
    /// on the active emulator (empty when no emulator or allocator router is attached).
    pub fn emu_alloc_hooks(&self) -> Result<Vec<(u64, bool)>, AgentError> {
        let inner = self.lock()?;
        let Some(ref emu) = inner.emu else {
            return Ok(Vec::new());
        };
        let Some(router) = emu.extras().and_then(|e| e.alloc_router.as_ref()) else {
            return Ok(Vec::new());
        };
        let space = router.config().space;
        Ok(router
            .hook_addresses()
            .into_iter()
            .map(|off| (off, emu.has_breakpoint(Address::new(space, off))))
            .collect())
    }

    /// Execute a fleet-wide GNDQL query or CWE scan over a read-only persisted [`FleetIndex`],
    /// returning a strongly-typed [`FleetDirResultDto`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn fleet_query_dir_dto(
        &self,
        index_dir: &Path,
        expr: Option<&str>,
        cwe_scan: bool,
    ) -> Result<FleetDirResultDto, AgentError> {
        let sandbox = self.sandbox_mode()?;
        sandbox.check_regular_dir(index_dir)?;
        let idx = FleetIndex::open_readonly(index_dir)?;
        let loaded = idx.load_all()?;
        let refs: Vec<(String, &gndli_query::FactStore)> =
            loaded.iter().map(|(k, s)| (k.clone(), s)).collect();
        let budget = QueryBudget::default();
        if cwe_scan || expr.is_none() {
            let results = fleet_cwe_suite(&refs, &budget)?;
            Ok(FleetDirResultDto::CweScan(FleetCweScanDto {
                mode: "fleet_cwe_scan".to_string(),
                target_count: refs.len(),
                results,
            }))
        } else {
            let q = expr.unwrap_or_default();
            let results = fleet_query(&refs, q, &budget)?;
            Ok(FleetDirResultDto::Query(FleetQueryDto {
                mode: "fleet_query".to_string(),
                target_count: refs.len(),
                results,
            }))
        }
    }

    /// `wasm32` stub returning [`AgentError::Unsupported`].
    #[cfg(target_arch = "wasm32")]
    pub fn fleet_query_dir_dto(
        &self,
        _index_dir: &Path,
        _expr: Option<&str>,
        _cwe_scan: bool,
    ) -> Result<FleetDirResultDto, AgentError> {
        Err(AgentError::Unsupported(
            "FleetIndex directory queries are unsupported on wasm32".to_string(),
        ))
    }

    /// Execute a fleet-wide GNDQL query or CWE scan over a read-only persisted [`FleetIndex`].
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn fleet_query_dir(
        &self,
        index_dir: &Path,
        expr: Option<&str>,
        cwe_scan: bool,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(
            self.fleet_query_dir_dto(index_dir, expr, cwe_scan)?,
        )?)
    }

    /// Extended `G30` `SourceMount` audit returning a strongly-typed [`AuditSourcesExtDto`].
    pub fn audit_sources_ext_dto(
        &self,
        r8_mapping_path: Option<&Path>,
        macros: Option<&MacroCatalog>,
        miscompile_checks: &[MiscompileCheck],
        supply_chain: Option<&SupplyChainInput>,
        func_selector: Option<&str>,
        exclude_roles: &[SourceRole],
    ) -> Result<AuditSourcesExtDto, AgentError> {
        let sandbox = self.sandbox_mode()?;
        let r8_summary = if let Some(p) = r8_mapping_path {
            let raw = read_regular_file_bounded_checked(p, 16 * 1024 * 1024, sandbox)?;
            let text = String::from_utf8(raw)
                .map_err(|_| AgentError::InvalidArgument("R8 mapping must be UTF-8".to_string()))?;
            let parsed = R8Mapping::parse(&text, SourceRole::FirstParty, true)?;
            Some(R8MappingSummaryDto {
                path: p.display().to_string(),
                classes: parsed.classes.len(),
            })
        } else {
            None
        };

        let mut inner = self.lock()?;
        let mut registry = inner.source_mounts.clone().with_scope(SourceScope::Both);
        for &r in exclude_roles {
            registry.exclude_role(r);
        }
        let view = inner.view()?;
        let evidence = BinaryFlagEvidence::from_view(&view);
        let default_macros = MacroCatalog::default();
        let config_flags =
            ConfigFlagInferrer::infer(macros.unwrap_or(&default_macros), &evidence, &registry);

        let mut miscompile_findings = Vec::new();
        if !miscompile_checks.is_empty() {
            let targets: Vec<gndli_core::FuncId> = if let Some(sel) = func_selector {
                vec![resolve_func_in_view(&view, sel, inner.default_space())?.id]
            } else {
                view.functions()
                    .filter(|f| {
                        view.segment_at(f.entry)
                            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                    })
                    .map(|f| f.id)
                    .take(128)
                    .collect()
            };
            for fid in targets {
                if let Ok(mid) = inner.mid_for_func(fid) {
                    miscompile_findings.extend(audit_miscompile(
                        &mid,
                        miscompile_checks,
                        &registry,
                    ));
                }
            }
        }

        let supply_chain_findings = supply_chain
            .map(|sc| audit_supply_chain(sc, &registry))
            .unwrap_or_default();

        Ok(AuditSourcesExtDto {
            mounted_sources: registry.entries().len(),
            r8_mapping: r8_summary,
            config_flags,
            miscompile_findings,
            supply_chain_findings,
        })
    }

    /// Extended `G30` `SourceMount` audit supporting R8/ProGuard mappings, `ConfigFlagInferrer`,
    /// `audit_miscompile`, and `audit_supply_chain`.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn audit_sources_ext(
        &self,
        r8_mapping_path: Option<&Path>,
        macros: Option<&MacroCatalog>,
        miscompile_checks: &[MiscompileCheck],
        supply_chain: Option<&SupplyChainInput>,
        func_selector: Option<&str>,
        exclude_roles: &[SourceRole],
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.audit_sources_ext_dto(
            r8_mapping_path,
            macros,
            miscompile_checks,
            supply_chain,
            func_selector,
            exclude_roles,
        )?)?)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn check_secure_lift_cache_dir(
    path: &Path,
    sandbox: crate::sandbox::SandboxMode,
) -> Result<(), AgentError> {
    use crate::sandbox::{NoSymlinkPathError, validate_no_symlink_path};
    let validated = validate_no_symlink_path(path, false).map_err(|err| match err {
        NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}symlink component `{}` in lift_cache_dir is forbidden in --secure mode",
            p.display()
        )),
        NoSymlinkPathError::ParentAfterMissing(p) => AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}refusing `..` after missing component in lift_cache_dir `{}`",
            p.display()
        )),
        NoSymlinkPathError::NotADirectory(p) => AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}non-directory component `{}` in lift_cache_dir is forbidden in --secure mode",
            p.display()
        )),
        NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
    })?;
    if validated.missing.is_empty() && !validated.existing.as_os_str().is_empty() {
        sandbox.check_regular_dir(&validated.existing)?;
        for entry_res in std::fs::read_dir(&validated.existing)? {
            let entry = entry_res?;
            if entry.file_type()?.is_symlink() {
                return Err(AgentError::InvalidArgument(format!(
                    "{SANDBOX_VIOLATION_PREFIX}symlink entry `{}` inside lift_cache_dir is forbidden in --secure mode",
                    entry.path().display()
                )));
            }
        }
    }
    Ok(())
}

impl ProjectSession {
    /// Open and attach a persistent [`gndli_lift::PackedShardCache`] at `dir` (replaces the
    /// default in-memory LRU instruction lift cache for this session).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn enable_packed_lift_cache(
        &self,
        dir: impl AsRef<Path>,
        shard_count: Option<usize>,
    ) -> Result<(), AgentError> {
        self.enable_packed_lift_cache_in_sandbox(
            dir.as_ref(),
            shard_count,
            crate::sandbox::SandboxMode::Standard,
        )
    }

    pub(crate) fn set_lift_cache_dir_in_sandbox(
        &self,
        dir: Option<PathBuf>,
        caller_sandbox: crate::sandbox::SandboxMode,
    ) -> Result<(), AgentError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = (dir, caller_sandbox);
            Err(AgentError::Unsupported(
                "persistent packed lift cache is unsupported on wasm32".to_string(),
            ))
        }
        #[cfg(not(target_arch = "wasm32"))]
        match dir {
            Some(path) => self.enable_packed_lift_cache_in_sandbox(&path, None, caller_sandbox),
            None => {
                let mut inner = self.lock()?;
                inner.lift_cache = Arc::new(gndli_lift::LruLiftCache::new(DEFAULT_LIFT_CACHE_CAP));
                inner.packed_lift_cache = None;
                Ok(())
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn enable_packed_lift_cache_in_sandbox(
        &self,
        path: &Path,
        shard_count: Option<usize>,
        caller_sandbox: crate::sandbox::SandboxMode,
    ) -> Result<(), AgentError> {
        if path.as_os_str().is_empty() {
            return Err(AgentError::InvalidArgument(
                "lift_cache_dir must not be empty".to_string(),
            ));
        }
        let mut inner = self.lock()?;
        let sandbox = crate::sandbox::strict_meet_sandbox(caller_sandbox, inner.sandbox_mode);
        if sandbox.is_secure() {
            check_secure_lift_cache_dir(path, sandbox)?;
        }
        let cache = match shard_count {
            Some(n) => gndli_lift::PackedShardCache::open(path, n)?,
            None => gndli_lift::PackedShardCache::open_default(path)?,
        };
        // A4.1: display-free (exec-only) ISAs key lifts on their semantic digest so display-only
        // `.slaspec` edits keep cached lifts; display-rendering ISAs keep exact `spec_digest` keys.
        if let Some(isa) = inner.isa.as_deref().filter(|i| i.is_exec_only()) {
            let _storage_digest = cache.bind_isa(isa);
        }
        let arc = Arc::new(cache);
        inner.lift_cache = Arc::clone(&arc) as Arc<dyn gndli_lift::LiftCache>;
        inner.packed_lift_cache = Some(arc);
        Ok(())
    }

    /// Flush dirty shards of the attached [`gndli_lift::PackedShardCache`] to disk (returns `0`
    /// when using the in-memory LRU lift cache).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_lift_cache(&self) -> Result<usize, AgentError> {
        self.save_lift_cache_in_sandbox(crate::sandbox::SandboxMode::Standard)
    }

    pub(crate) fn save_lift_cache_in_sandbox(
        &self,
        caller_sandbox: crate::sandbox::SandboxMode,
    ) -> Result<usize, AgentError> {
        let inner = self.lock()?;
        let sandbox = crate::sandbox::strict_meet_sandbox(caller_sandbox, inner.sandbox_mode);
        sandbox.check_host_write("save lift cache")?;
        #[cfg(target_arch = "wasm32")]
        {
            Err(AgentError::Unsupported(
                "persistent packed lift cache is unsupported on wasm32".to_string(),
            ))
        }
        #[cfg(not(target_arch = "wasm32"))]
        match inner.packed_lift_cache {
            Some(ref cache) => Ok(cache.save()?),
            None => Ok(0),
        }
    }

    /// Set or clear a persistent [`gndli_lift::PackedShardCache`] directory (passing `None`
    /// restores the default in-memory LRU lift cache).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_lift_cache_dir(&self, dir: Option<PathBuf>) -> Result<(), AgentError> {
        match dir {
            Some(path) => self.enable_packed_lift_cache(path, None),
            None => {
                let mut inner = self.lock()?;
                inner.lift_cache = Arc::new(gndli_lift::LruLiftCache::new(DEFAULT_LIFT_CACHE_CAP));
                inner.packed_lift_cache = None;
                Ok(())
            }
        }
    }

    /// Return `true` when a persistent [`gndli_lift::PackedShardCache`] is currently attached.
    pub fn is_packed_lift_cache_active(&self) -> Result<bool, AgentError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(self.lock()?.packed_lift_cache.is_some())
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(false)
        }
    }

    /// Return a snapshot of the active instruction lift cache counters.
    pub fn lift_cache_stats(&self) -> Result<gndli_lift::LiftStats, AgentError> {
        Ok(self.lock()?.lift_cache.stats())
    }

    /// Build a populated [`crate::ReixFuncInput`] for `func_id` (deriving `callees` and
    /// `stack_locals` when an ISA is available, and `decompiled_c` when `include_decompiled`
    /// is `true` and [`gndli_core::AnalysisPolicy::allow_decompile`] permits it).
    pub fn build_reix_func_input(
        &self,
        target_id: &str,
        func_id: gndli_core::FuncId,
        include_decompiled: bool,
    ) -> Result<crate::reix::ReixFuncInput, AgentError> {
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let frec = view
            .function(func_id)
            .ok_or_else(|| AgentError::NotFound {
                kind: "function",
                id: func_id.to_string(),
            })?
            .clone();
        let mut callees: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let mut stack_locals: Vec<crate::reix::ReixLocal> = Vec::new();
        let mut decompiled_c: Option<String> = None;

        for edge in view.indirect_edges() {
            let in_fn = edge.from == frec.entry
                || frec.size.is_some_and(|sz| {
                    edge.from.space == frec.entry.space
                        && edge.from.offset >= frec.entry.offset
                        && edge.from.offset < frec.entry.offset.saturating_add(sz)
                });
            if in_fn {
                let label = view
                    .function_at(edge.to)
                    .map(|f| f.name.clone())
                    .unwrap_or_else(|| format_hex_addr(edge.to.offset));
                let _ins = callees.insert(label);
            }
        }

        let isa_ready = inner.isa.is_some()
            || inner.resolved_sleigh_dir().is_some()
            || inner.cache_dir.is_some();
        if isa_ready
            && view
                .segment_at(frec.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
        {
            if let Ok(lifted) = inner.lift_at(frec.entry) {
                for bb in lifted.blocks.values() {
                    for edge in &bb.edges {
                        if edge.kind == gndli_lift::CfgEdgeKind::Call
                            && let Some(t) = edge.target
                        {
                            let label = view
                                .function_at(t)
                                .map(|f| f.name.clone())
                                .or_else(|| view.symbols_at(t).first().map(|s| s.name.clone()))
                                .unwrap_or_else(|| format_hex_addr(t.offset));
                            let _ins = callees.insert(label);
                        }
                    }
                }
            }
            if let Ok(mid) = inner.mid_for_func(func_id) {
                for slot in &mid.slots {
                    let name = slot
                        .name_hint
                        .clone()
                        .unwrap_or_else(|| format!("var_{}", slot.id.0));
                    let type_label = match slot.ty {
                        gndli_ir::InferredType::Concrete(tid) => {
                            crate::types_parse::format_type_brief(view.types(), tid, 0)
                        }
                        _ => format!("u{}", slot.size.saturating_mul(8)),
                    };
                    stack_locals.push(crate::reix::ReixLocal {
                        name,
                        stack_offset: slot.stack_offset,
                        size: slot.size,
                        type_label,
                    });
                }
                stack_locals.sort();
            }
            if include_decompiled
                && inner.analysis_policy.allow_decompile()
                && gndli_decomp::classify_exemption(&frec, &view).is_none()
                && let Ok(out) = inner.decompile_func_with_rust(func_id, false)
            {
                decompiled_c = Some(out.c_code.clone());
            }
        }

        Ok(crate::reix::ReixFuncInput {
            target_id: target_id.to_string(),
            func_id: frec.id.0,
            entry: frec.entry.offset,
            size: frec.size.unwrap_or(0),
            name: frec.name,
            stack_locals,
            source_c_path: None,
            callees: callees.into_iter().collect(),
            decompiled_c,
        })
    }
}

pub(crate) fn decompile_program_wavefront_inner(
    inner: &mut SessionInner,
    opts: DecompileAllOptions,
) -> Result<BTreeMap<Address, Arc<gndli_decomp::DecompileOutput>>, AgentError> {
    inner.analysis_policy.check_decompile("decompile")?;
    let view = inner.view()?;
    let rev = view.revision();
    let closed_addrs = crate::wavefront::collect_identical_closed_addrs(&view);
    let mut results: BTreeMap<Address, Arc<gndli_decomp::DecompileOutput>> = BTreeMap::new();
    let mut func_ids: Vec<(Address, gndli_core::FuncId)> = Vec::new();
    for f in view.functions() {
        let eligible = (opts.include_crt || gndli_decomp::classify_exemption(f, &view).is_none())
            && view
                .segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE));
        if !eligible {
            continue;
        }
        if closed_addrs.contains(&f.entry) {
            // Skip re-lifting/re-decompiling `IdenticalClosed` functions; surface any already
            // cached output carried forward from the prior revision.
            if let Some(cached) = inner.decomp_cache.get(&(rev, f.id))
                && (!opts.emit_rust || inner.decomp_cache_has_rust.contains(&(rev, f.id)))
            {
                let _prev = results.insert(f.entry, Arc::clone(cached));
            }
            continue;
        }
        func_ids.push((f.entry, f.id));
    }
    func_ids.sort();
    let mut lifted_map: BTreeMap<Address, gndli_lift::LiftedFunction> = BTreeMap::new();
    let mut entry_to_fid: BTreeMap<Address, gndli_core::FuncId> = BTreeMap::new();
    for (entry, fid) in func_ids {
        if let Ok(lf) = inner.lift_at(entry) {
            let _p1 = lifted_map.insert(entry, (*lf).clone());
            let _p2 = entry_to_fid.insert(entry, fid);
        }
    }
    if lifted_map.is_empty() {
        return Ok(results);
    }
    let isa = inner.ensure_isa()?;
    let raw_outputs = if inner.decompiler.config().emit_rust == opts.emit_rust {
        inner
            .decompiler
            .decompile_program_wavefront(&lifted_map, &isa, &view)?
    } else {
        let mut cfg = inner.decompiler.config().clone();
        cfg.emit_rust = opts.emit_rust;
        let dec = gndli_decomp::Decompiler::new(cfg);
        dec.decompile_program_wavefront(&lifted_map, &isa, &view)?
    };
    for (entry, out) in raw_outputs {
        let arc = Arc::new(out);
        if let Some(&fid) = entry_to_fid.get(&entry) {
            let _prev = inner.decomp_cache.insert((rev, fid), Arc::clone(&arc));
            if opts.emit_rust {
                let _ins = inner.decomp_cache_has_rust.insert((rev, fid));
            } else {
                let _rem = inner.decomp_cache_has_rust.remove(&(rev, fid));
            }
        }
        let _prev = results.insert(entry, arc);
    }
    Ok(results)
}

/// Sanitize a `.gisa` cache filename component (strips `/`, `\`, `..`, `:`, and NUL).
pub(crate) fn sanitize_cache_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().all(|c| c == '_') {
        "unknown".to_string()
    } else {
        out
    }
}

#[cfg(not(target_arch = "wasm32"))]
static GISA_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
fn map_gisa_path_err(err: crate::sandbox::NoSymlinkPathError) -> AgentError {
    use crate::sandbox::NoSymlinkPathError;
    match err {
        NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(format!(
            "refusing to write `.gisa` cache into symlink parent directory `{}`",
            p.display()
        )),
        NoSymlinkPathError::ParentAfterMissing(p) => AgentError::InvalidArgument(format!(
            "refusing `..` after missing component in `.gisa` cache path `{}`",
            p.display()
        )),
        NoSymlinkPathError::NotADirectory(p) => AgentError::InvalidArgument(format!(
            "refusing to write `.gisa` cache through non-directory `{}`",
            p.display()
        )),
        NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_gisa_real_dir(dir: &Path) -> Result<(), AgentError> {
    let meta = std::fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(AgentError::InvalidArgument(format!(
            "refusing to write `.gisa` cache into symlink parent directory `{}`",
            dir.display()
        )));
    }
    Ok(())
}

/// Atomically write `encoded` `.gisa` bytes to `target`, refusing symlinks on `target` and its
/// ancestors (and creating missing parent directories step-by-step without traversing `..`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn write_gisa_atomic_no_symlink(
    target: &Path,
    encoded: &[u8],
) -> Result<(), AgentError> {
    let clean_target: PathBuf = target.components().collect();
    if let Ok(meta) = std::fs::symlink_metadata(&clean_target)
        && meta.file_type().is_symlink()
    {
        return Err(AgentError::InvalidArgument(format!(
            "refusing to write symlink `.gisa` cache file `{}`",
            target.display()
        )));
    }
    let _validated_target =
        crate::sandbox::validate_no_symlink_path(target, false).map_err(map_gisa_path_err)?;
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let validated_parent =
        crate::sandbox::validate_no_symlink_path(parent, true).map_err(map_gisa_path_err)?;
    let mut step = validated_parent.existing;
    verify_gisa_real_dir(&step)?;
    for seg in &validated_parent.missing {
        step.push(seg);
        match std::fs::create_dir(&step) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(AgentError::Io(err)),
        }
        verify_gisa_real_dir(&step)?;
    }
    let _post =
        crate::sandbox::validate_no_symlink_path(&step, false).map_err(map_gisa_path_err)?;
    let file_name = clean_target.file_name().ok_or_else(|| {
        AgentError::InvalidArgument(format!(
            "`.gisa` cache path `{}` has no file name",
            target.display()
        ))
    })?;
    let resolved_target = step.join(file_name);
    let pid = std::process::id();
    let mut tmp_opt: Option<(PathBuf, std::fs::File)> = None;
    for _attempt in 0..64 {
        let seq = GISA_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = step.join(format!(".gndli-isa-{pid}-{seq}.gisa.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => {
                tmp_opt = Some((cand, f));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(AgentError::Io(err)),
        }
    }
    let (tmp, mut file) = tmp_opt.ok_or_else(|| {
        AgentError::InvalidArgument("failed to create temporary `.gisa` cache file".to_string())
    })?;
    if let Err(err) = file
        .write_all(encoded)
        .and_then(|()| file.flush())
        .and_then(|()| file.sync_data())
    {
        let _rm = std::fs::remove_file(&tmp);
        return Err(AgentError::Io(err));
    }
    drop(file);
    if (std::fs::symlink_metadata(&clean_target).is_ok_and(|meta| meta.file_type().is_symlink()))
        || (std::fs::symlink_metadata(&resolved_target)
            .is_ok_and(|meta| meta.file_type().is_symlink()))
    {
        let _rm = std::fs::remove_file(&tmp);
        return Err(AgentError::InvalidArgument(format!(
            "refusing to write symlink `.gisa` cache file `{}`",
            target.display()
        )));
    }
    if let Err(err) = std::fs::rename(&tmp, &resolved_target) {
        let _rm = std::fs::remove_file(&tmp);
        return Err(AgentError::Io(err));
    }
    Ok(())
}

/// Re-key `(from_rev, k)` entries onto `to_rev` inside a [`gndli_core::FastSet`].
pub(crate) fn rekey_rev_set<K: Eq + std::hash::Hash>(
    set: &mut gndli_core::FastSet<(gndli_core::RevisionId, K)>,
    from_rev: gndli_core::RevisionId,
    to_rev: gndli_core::RevisionId,
    mut keep: impl FnMut(&K) -> bool,
) {
    let mut next = gndli_core::new_fast_set();
    for (rev, k) in std::mem::take(set) {
        if !keep(&k) {
            continue;
        }
        if rev == to_rev || rev == from_rev {
            let _ins = next.insert((to_rev, k));
        }
    }
    *set = next;
}

/// Re-key `(from_rev, k)` entries onto `to_rev` so existing `(to_rev, k)` entries always win
/// deterministically regardless of [`gndli_core::FastMap`] iteration order.
pub(crate) fn rekey_rev_map<K: Eq + std::hash::Hash, V>(
    map: &mut gndli_core::FastMap<(gndli_core::RevisionId, K), V>,
    from_rev: gndli_core::RevisionId,
    to_rev: gndli_core::RevisionId,
    mut keep: impl FnMut(&K) -> bool,
) {
    let mut next = gndli_core::new_fast_map_with_capacity(map.len());
    for ((rev, k), val) in std::mem::take(map) {
        if !keep(&k) {
            continue;
        }
        if rev == to_rev {
            let _prev = next.insert((to_rev, k), val);
        } else if rev == from_rev {
            let _ent = next.entry((to_rev, k)).or_insert(val);
        }
    }
    *map = next;
}

#[cfg(test)]
mod rekey_tests {
    use super::*;
    use gndli_core::{FuncId, RevisionId};

    #[test]
    fn rekey_rev_map_prefers_to_rev_over_from_rev() {
        let r_old = RevisionId {
            seq: 1,
            digest: [1u8; 32],
        };
        let r_from = RevisionId {
            seq: 2,
            digest: [2u8; 32],
        };
        let r_to = RevisionId {
            seq: 3,
            digest: [3u8; 32],
        };
        let mut map = gndli_core::new_fast_map();
        for i in 0..64u64 {
            let _o = map.insert((r_old, FuncId(i)), "stale");
            let _f = map.insert((r_from, FuncId(i)), "from");
            if i % 2 == 0 {
                let _t = map.insert((r_to, FuncId(i)), "to");
            }
        }
        rekey_rev_map(&mut map, r_from, r_to, |fid| fid.0 % 4 != 3);
        for i in 0..64u64 {
            let got = map.get(&(r_to, FuncId(i))).copied();
            if i % 4 == 3 {
                assert_eq!(got, None);
            } else if i % 2 == 0 {
                assert_eq!(got, Some("to"), "key={i}");
            } else {
                assert_eq!(got, Some("from"), "key={i}");
            }
        }
        assert!(map.keys().all(|(r, _)| *r == r_to));
    }

    #[cfg(unix)]
    #[test]
    fn lift_cache_and_gisa_reject_missing_dotdot_symlink_escape() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "gndli_session_gate_sym_{}_{nanos}",
            std::process::id()
        ));
        let work = base.join("work");
        let outside = base.join("outside");
        let real_dir = work.join("real_dir");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, work.join("link_dir")).unwrap();

        let escape_cache = work.join("missing/../link_dir/escaped_cache");
        assert!(
            check_secure_lift_cache_dir(&escape_cache, crate::sandbox::SandboxMode::Secure)
                .is_err()
        );
        assert!(
            check_secure_lift_cache_dir(
                &work.join("real_dir/../link_dir/escaped_cache"),
                crate::sandbox::SandboxMode::Secure,
            )
            .is_err()
        );
        assert!(
            check_secure_lift_cache_dir(
                &work.join("real_dir/../ok_cache"),
                crate::sandbox::SandboxMode::Secure,
            )
            .is_ok()
        );

        let escape_gisa = work.join("missing/../link_dir/escaped_dir/x.gisa");
        assert!(write_gisa_atomic_no_symlink(&escape_gisa, b"gisa").is_err());
        assert!(!work.join("missing").exists());
        assert!(!outside.join("escaped_dir").exists());

        let ok_gisa = work.join("real_dir/../ok/sub/x.gisa");
        write_gisa_atomic_no_symlink(&ok_gisa, b"gisa").unwrap();
        assert_eq!(std::fs::read(work.join("ok/sub/x.gisa")).unwrap(), b"gisa");

        std::fs::remove_dir_all(&base).unwrap();
    }
}
