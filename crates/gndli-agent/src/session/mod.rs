//! Transactional [`ProjectSession`] and multi-session [`AgentWorkspace`] manager.
//!
//! Strict lock discipline: every [`ProjectSession`] guards its mutable state behind a single
//! `Mutex<SessionInner>`. When compiling a SLEIGH `.slaspec` on demand, the global
//! `SLEIGH_COMPILE_LOCK` is acquired **only** while holding (or outside of) `SessionInner` and
//! never acquires any session mutex — establishing a total lock order `SessionInner ->
//! SLEIGH_COMPILE_LOCK` with zero possibility of AB-BA deadlock.

mod dto;
mod loader;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gndli_core::{
    Address, AddressSpaceId, AnalysisPolicy, DEFAULT_RAM_SPACE, FuncId, Perms, ProgramDb,
    ProgramView, RevisionId,
};
use gndli_decomp::{DecompileOutput, Decompiler, StaticStdlibMode, classify_exemption};
use gndli_emu::{EmuSnapshot, Emulator, LinuxUserEnv, TraceCollector, TtdSession};
use gndli_ir::{CallTarget, EffectOp, MidFunc, OptConfig, build_mid_func};
use gndli_jit::JitEngine;
#[cfg(not(target_arch = "wasm32"))]
use gndli_lift::PackedShardCache;
use gndli_lift::{CfgEdgeKind, LiftCache, LiftedFunction, Lifter, LruLiftCache, lift_function};
use gndli_loader::{LoadOptions, LoadReport, load_bytes};
use gndli_query::{FactStore, Finding, SourceMountRegistry, extract_facts_with_isa};
use gndli_sleigh::{CompileConfig, CompiledIsa, SpecModel};
use gndli_system::Machine;
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

pub use dto::{
    IsaFeaturesDto, LoadedProjectInfoDto, ProjectCountsDto, ProjectFidelityDto, ProjectInfoDto,
};
#[cfg(not(target_arch = "wasm32"))]
pub use loader::load_language_from_default_sources;
pub use loader::{
    bundled_has_language, bundled_language_ids, bundled_resolve_language_id, bundled_specs_enabled,
    default_xdg_specs_dir, discover_xdg_specs_dir, load_bundled_isa,
};
pub(crate) use loader::{
    load_isa_into_cache, load_isa_into_cache_opts, read_regular_file_bounded_checked,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use loader::{resolve_or_autofetch_xdg_specs_for_lang, try_load_language_from_dir};

use crate::agents::{ClaimGuard, SpecSynthAgent, SpecSynthProbe, WavefrontScheduler};
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::sandbox::SandboxMode;

pub use crate::session_mut::{BatchMutationOutcome, MutationOp, MutationOutcome, OpSummary};
pub use crate::session_ops::{DisasmLine, StringEntry};
pub use crate::session_ws::{AgentWorkspace, WorkspaceSession};

/// Maximum binary size accepted by `load_binary` (`256 MiB`).
pub const MAX_LOAD_BYTES: usize = 256 * 1024 * 1024;

/// Maximum single `read_bytes` length (`4 KiB`).
pub const MAX_READ_BYTES: usize = 4_096;

/// Default LRU instruction lift cache capacity.
pub const DEFAULT_LIFT_CACHE_CAP: usize = 65_536;

/// Default active session identifier inside [`AgentWorkspace`].
pub const DEFAULT_SESSION_ID: &str = "default";

/// Options controlling [`ProjectSession::decompile_program_wavefront`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecompileAllOptions {
    /// Emit Rust pseudocode (`rs_code`) in addition to ISO C11 (`c_code`).
    pub emit_rust: bool,
    /// Include functions flagged as exempt CRT/thunk/stub by [`classify_exemption`].
    pub include_crt: bool,
}

/// Global lock serializing SLEIGH `.slaspec` compilations so concurrent callers never exceed RSS caps.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) static SLEIGH_COMPILE_LOCK: Mutex<()> = Mutex::new(());

/// Internal mutable state owned by [`ProjectSession`].
pub(crate) struct SessionInner {
    pub(crate) db: Option<ProgramDb>,
    pub(crate) load_report: Option<LoadReport>,
    pub(crate) isa: Option<Arc<CompiledIsa>>,
    pub(crate) active_spec_model: Option<SpecModel>,
    pub(crate) isa_cache: gndli_core::FastMap<String, Arc<CompiledIsa>>,
    pub(crate) sleigh_dir: Option<PathBuf>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) type_archive_dir: Option<PathBuf>,
    pub(crate) lift_cache: Arc<dyn LiftCache>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) packed_lift_cache: Option<Arc<PackedShardCache>>,
    pub(crate) decompiler: Decompiler,
    pub(crate) decomp_cache: gndli_core::FastMap<(RevisionId, FuncId), Arc<DecompileOutput>>,
    pub(crate) decomp_cache_has_rust: gndli_core::FastSet<(RevisionId, FuncId)>,
    pub(crate) mid_cache: gndli_core::FastMap<(RevisionId, FuncId), Arc<MidFunc>>,
    pub(crate) lifted_cache: gndli_core::FastMap<(RevisionId, Address), Arc<LiftedFunction>>,
    pub(crate) facts_cache: Option<(RevisionId, Arc<FactStore>)>,
    pub(crate) findings_cache: Option<(RevisionId, Vec<Finding>)>,
    pub(crate) emu: Option<Emulator>,
    pub(crate) jit: Option<JitEngine>,
    pub(crate) linux_env: Option<Arc<Mutex<LinuxUserEnv>>>,
    pub(crate) emu_stdout: Vec<u8>,
    pub(crate) emu_stderr: Vec<u8>,
    pub(crate) emu_exit_code: Option<i32>,
    pub(crate) trace: TraceCollector,
    pub(crate) ttd: Option<TtdSession>,
    pub(crate) ttd_hits: BTreeMap<Address, u64>,
    pub(crate) snapshots: BTreeMap<String, EmuSnapshot>,
    pub(crate) machine: Option<Machine>,
    pub(crate) machine_board: Option<String>,
    pub(crate) world: crate::session_world::WorldSessionState,
    pub(crate) wavefront: Option<(RevisionId, WavefrontScheduler)>,
    pub(crate) active_claims: gndli_core::FastMap<String, ClaimGuard>,
    pub(crate) sandbox_mode: SandboxMode,
    pub(crate) analysis_policy: AnalysisPolicy,
    pub(crate) raw_image_bytes: Option<Vec<u8>>,
    pub(crate) load_options: Option<LoadOptions>,
    pub(crate) fixups: crate::fixup::StewardBarrier,
    pub(crate) strace_log: Arc<Mutex<Vec<String>>>,
    pub(crate) source_mounts: SourceMountRegistry,
}

impl SessionInner {
    fn new(sleigh_dir: Option<PathBuf>, cache_dir: Option<PathBuf>) -> Self {
        Self {
            db: None,
            load_report: None,
            isa: None,
            active_spec_model: None,
            isa_cache: gndli_core::new_fast_map(),
            sleigh_dir,
            cache_dir,
            type_archive_dir: None,
            lift_cache: Arc::new(LruLiftCache::new(DEFAULT_LIFT_CACHE_CAP)),
            #[cfg(not(target_arch = "wasm32"))]
            packed_lift_cache: None,
            decompiler: Decompiler::default(),
            decomp_cache: gndli_core::new_fast_map(),
            decomp_cache_has_rust: gndli_core::new_fast_set(),
            mid_cache: gndli_core::new_fast_map(),
            lifted_cache: gndli_core::new_fast_map(),
            facts_cache: None,
            findings_cache: None,
            emu: None,
            jit: None,
            linux_env: None,
            emu_stdout: Vec::new(),
            emu_stderr: Vec::new(),
            emu_exit_code: None,
            trace: TraceCollector::new(),
            ttd: None,
            ttd_hits: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            machine: None,
            machine_board: None,
            world: crate::session_world::WorldSessionState::default(),
            wavefront: None,
            active_claims: gndli_core::new_fast_map(),
            sandbox_mode: SandboxMode::Standard,
            analysis_policy: AnalysisPolicy::default(),
            raw_image_bytes: None,
            load_options: None,
            fixups: crate::fixup::StewardBarrier::new(),
            strace_log: Arc::new(Mutex::new(Vec::new())),
            source_mounts: SourceMountRegistry::default(),
        }
    }

    pub(crate) fn clear_exec_runtime(&mut self) {
        self.emu = None;
        self.jit = None;
        self.linux_env = None;
        self.emu_stdout.clear();
        self.emu_stderr.clear();
        self.emu_exit_code = None;
        self.trace.clear();
        self.ttd = None;
        self.ttd_hits.clear();
        self.snapshots.clear();
    }

    pub(crate) fn clear_project_caches(&mut self) {
        self.decomp_cache.clear();
        self.decomp_cache_has_rust.clear();
        self.mid_cache.clear();
        self.lifted_cache.clear();
        self.facts_cache = None;
        self.findings_cache = None;
        self.wavefront = None;
        self.active_claims.clear();
        self.clear_exec_runtime();
    }

    pub(crate) fn prune_stale_caches(&mut self, keep_rev: RevisionId) {
        self.decomp_cache.retain(|&(r, _), _| r == keep_rev);
        self.decomp_cache_has_rust.retain(|&(r, _)| r == keep_rev);
        self.mid_cache.retain(|&(r, _), _| r == keep_rev);
        self.lifted_cache.retain(|&(r, _), _| r == keep_rev);
        self.prune_query_caches(keep_rev);
    }

    /// Carry forward `decomp_cache`, `mid_cache`, and `lifted_cache` across a comment-only
    /// revision bump so `set_comment` does not wipe cached decompilation or Mid-IR artifacts.
    pub(crate) fn rekey_decomp_caches(&mut self, from_rev: RevisionId, to_rev: RevisionId) {
        if from_rev == to_rev {
            return;
        }
        crate::session_gate::rekey_rev_map(&mut self.decomp_cache, from_rev, to_rev, |_| true);
        crate::session_gate::rekey_rev_set(
            &mut self.decomp_cache_has_rust,
            from_rev,
            to_rev,
            |_| true,
        );
        crate::session_gate::rekey_rev_map(&mut self.mid_cache, from_rev, to_rev, |_| true);
        crate::session_gate::rekey_rev_map(&mut self.lifted_cache, from_rev, to_rev, |_| true);
        self.prune_query_caches(to_rev);
    }

    /// Carry forward `decomp_cache`, `mid_cache`, and `lifted_cache` across a revision bump,
    /// evicting only functions listed in `dirty_funcs` (plus their callers).
    pub(crate) fn rekey_caches_except(
        &mut self,
        from_rev: RevisionId,
        to_rev: RevisionId,
        dirty_funcs: &BTreeSet<FuncId>,
    ) {
        if from_rev == to_rev {
            for fid in dirty_funcs {
                let _r1 = self.decomp_cache.remove(&(to_rev, *fid));
                let _rr = self.decomp_cache_has_rust.remove(&(to_rev, *fid));
                let _r2 = self.mid_cache.remove(&(to_rev, *fid));
            }
            self.facts_cache = None;
            self.findings_cache = None;
            return;
        }
        crate::session_gate::rekey_rev_map(&mut self.decomp_cache, from_rev, to_rev, |fid| {
            !dirty_funcs.contains(fid)
        });
        crate::session_gate::rekey_rev_set(
            &mut self.decomp_cache_has_rust,
            from_rev,
            to_rev,
            |fid| !dirty_funcs.contains(fid),
        );
        crate::session_gate::rekey_rev_map(&mut self.mid_cache, from_rev, to_rev, |fid| {
            !dirty_funcs.contains(fid)
        });
        // Symbol/prototype updates never alter raw instruction bytes, so lifted CFGs remain valid.
        crate::session_gate::rekey_rev_map(&mut self.lifted_cache, from_rev, to_rev, |_| true);
        self.prune_query_caches(to_rev);
    }

    /// Return all cached caller [`FuncId`]s that directly or indirectly call any address in
    /// `target_addrs` at `rev`.
    pub(crate) fn collect_callers_of(
        &self,
        rev: RevisionId,
        view: &ProgramView,
        target_addrs: &BTreeSet<Address>,
    ) -> BTreeSet<FuncId> {
        let mut callers = BTreeSet::new();
        if target_addrs.is_empty() {
            return callers;
        }
        let mut entry_to_fid: gndli_core::FastMap<Address, FuncId> = gndli_core::new_fast_map();
        for f in view.functions() {
            let _prev = entry_to_fid.insert(f.entry, f.id);
        }
        for (&(r, entry), lifted) in &self.lifted_cache {
            if r != rev {
                continue;
            }
            let Some(&fid) = entry_to_fid.get(&entry) else {
                continue;
            };
            let calls_target = lifted.blocks.values().any(|bb| {
                bb.edges.iter().any(|e| {
                    e.kind == CfgEdgeKind::Call
                        && e.target.is_some_and(|t| target_addrs.contains(&t))
                })
            });
            if calls_target {
                let _ins = callers.insert(fid);
            }
        }
        for (&(r, fid), mid) in &self.mid_cache {
            if r != rev || callers.contains(&fid) {
                continue;
            }
            let calls_target = mid.effects.iter().any(|eff| match eff {
                EffectOp::Call {
                    target: CallTarget::Direct(t),
                    ..
                } => target_addrs.contains(t),
                _ => false,
            });
            if calls_target {
                let _ins = callers.insert(fid);
            }
        }
        for edge in view.indirect_edges() {
            if !target_addrs.contains(&edge.to) {
                continue;
            }
            for f in view.functions() {
                if edge.from == f.entry {
                    let _ins = callers.insert(f.id);
                    break;
                }
                if let Some(sz) = f.size
                    && edge.from.space == f.entry.space
                    && edge.from.offset >= f.entry.offset
                    && edge.from.offset < f.entry.offset.saturating_add(sz)
                {
                    let _ins = callers.insert(f.id);
                    break;
                }
            }
        }
        callers
    }

    fn prune_query_caches(&mut self, keep_rev: RevisionId) {
        if self
            .facts_cache
            .as_ref()
            .is_some_and(|(r, _)| *r != keep_rev)
        {
            self.facts_cache = None;
        }
        if self
            .findings_cache
            .as_ref()
            .is_some_and(|(r, _)| *r != keep_rev)
        {
            self.findings_cache = None;
        }
    }

    pub(crate) fn view(&self) -> Result<ProgramView, AgentError> {
        self.db
            .as_ref()
            .map(ProgramDb::view)
            .ok_or(AgentError::NoProjectLoaded)
    }

    pub(crate) fn default_space(&self) -> AddressSpaceId {
        self.db
            .as_ref()
            .and_then(|db| db.default_space().map(|s| s.id))
            .unwrap_or(DEFAULT_RAM_SPACE)
    }

    pub(crate) fn ensure_isa(&mut self) -> Result<Arc<CompiledIsa>, AgentError> {
        if let Some(ref isa) = self.isa {
            return Ok(Arc::clone(isa));
        }
        let db = self.db.as_ref().ok_or(AgentError::NoProjectLoaded)?;
        let isa = load_isa_into_cache(self, db.arch(), db.endian())?;
        self.isa = Some(Arc::clone(&isa));
        Ok(isa)
    }

    pub(crate) fn explicit_sleigh_dir(&self) -> Option<PathBuf> {
        self.sleigh_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| {
                env::var_os("GONDELI_SLEIGH_DIR")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .or_else(|| {
                env::var_os("GONDELI_GHIDRA_SLA_DIR")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
    }

    pub(crate) fn resolved_sleigh_dir(&self) -> Option<PathBuf> {
        self.explicit_sleigh_dir().or_else(|| {
            if self.sandbox_mode.is_secure() {
                None
            } else {
                discover_xdg_specs_dir()
            }
        })
    }

    pub(crate) fn can_auto_fetch_language(&self, lang_id: &str) -> bool {
        !self.sandbox_mode.is_secure()
            && self.explicit_sleigh_dir().is_none()
            && !gndli_sleigh::is_spec_auto_fetch_disabled()
            && default_xdg_specs_dir().is_some()
            && gndli_sleigh::resolve_family_for_lang_or_arch(lang_id).is_some()
    }

    pub(crate) fn lift_at(&mut self, entry: Address) -> Result<Arc<LiftedFunction>, AgentError> {
        let view = self.view()?;
        let rev = view.revision();
        if let Some(cached) = self.lifted_cache.get(&(rev, entry)) {
            return Ok(Arc::clone(cached));
        }
        let isa = self.ensure_isa()?;
        let lifter = Lifter::from_compiled_isa_arc(isa, Arc::clone(&self.lift_cache));
        let lifted = Arc::new(lift_function(&lifter, &view, entry, None)?);
        let _prev = self.lifted_cache.insert((rev, entry), Arc::clone(&lifted));
        Ok(lifted)
    }

    pub(crate) fn mid_for_func(&mut self, func_id: FuncId) -> Result<Arc<MidFunc>, AgentError> {
        let view = self.view()?;
        let rev = view.revision();
        if let Some(cached) = self.mid_cache.get(&(rev, func_id)) {
            return Ok(Arc::clone(cached));
        }
        let func = view
            .function(func_id)
            .ok_or_else(|| AgentError::NotFound {
                kind: "function",
                id: func_id.to_string(),
            })?
            .clone();
        let lifted = self.lift_at(func.entry)?;
        let isa = self.ensure_isa()?;
        let mut cfg = OptConfig {
            verify_after_build: false,
            enable_egraph: false,
            ..OptConfig::default()
        };
        let mid = match build_mid_func(&lifted, &isa, &view, &cfg) {
            Ok(m) => m,
            Err(_first) => {
                cfg.enable_stack_promo = false;
                build_mid_func(&lifted, &isa, &view, &cfg)?
            }
        };
        let arc = Arc::new(mid);
        let _prev = self.mid_cache.insert((rev, func_id), Arc::clone(&arc));
        Ok(arc)
    }

    pub(crate) fn set_static_stdlib_mode(&mut self, mode: StaticStdlibMode) {
        if self.decompiler.config().static_stdlib_mode == mode {
            return;
        }
        let mut cfg = self.decompiler.config().clone();
        cfg.static_stdlib_mode = mode;
        self.decompiler = Decompiler::new(cfg);
        self.decomp_cache.clear();
        self.decomp_cache_has_rust.clear();
    }

    pub(crate) fn decompile_func_with_rust(
        &mut self,
        func_id: FuncId,
        emit_rust: bool,
    ) -> Result<Arc<DecompileOutput>, AgentError> {
        self.analysis_policy.check_decompile("decompile")?;
        let view = self.view()?;
        let rev = view.revision();
        if let Some(cached) = self.decomp_cache.get(&(rev, func_id))
            && (!emit_rust || self.decomp_cache_has_rust.contains(&(rev, func_id)))
        {
            return Ok(Arc::clone(cached));
        }
        let func = view
            .function(func_id)
            .ok_or_else(|| AgentError::NotFound {
                kind: "function",
                id: func_id.to_string(),
            })?
            .clone();
        let lifted = self.lift_at(func.entry)?;
        let isa = self.ensure_isa()?;
        let out = if self.decompiler.config().emit_rust == emit_rust {
            Arc::new(self.decompiler.decompile_function(&lifted, &isa, &view)?)
        } else {
            let mut cfg = self.decompiler.config().clone();
            cfg.emit_rust = emit_rust;
            let dec = Decompiler::new(cfg);
            Arc::new(dec.decompile_function(&lifted, &isa, &view)?)
        };
        let _prev = self.decomp_cache.insert((rev, func_id), Arc::clone(&out));
        if emit_rust {
            let _ins = self.decomp_cache_has_rust.insert((rev, func_id));
        }
        Ok(out)
    }

    pub(crate) fn decompile_program_inner(
        &mut self,
        opts: DecompileAllOptions,
    ) -> Result<BTreeMap<Address, Arc<DecompileOutput>>, AgentError> {
        crate::session_gate::decompile_program_wavefront_inner(self, opts)
    }

    pub(crate) fn ensure_facts(&mut self) -> Result<Arc<FactStore>, AgentError> {
        let view = self.view()?;
        let rev = view.revision();
        if let Some((cached_rev, ref store)) = self.facts_cache
            && cached_rev == rev
        {
            return Ok(Arc::clone(store));
        }
        let mut mids: Vec<Arc<MidFunc>> = Vec::new();
        let isa_opt = if self.isa.is_some()
            || self.resolved_sleigh_dir().is_some()
            || self.cache_dir.is_some()
        {
            match self.ensure_isa() {
                Ok(isa) => Some(isa),
                Err(err) => {
                    if view.functions().next().is_some() {
                        return Err(err);
                    }
                    None
                }
            }
        } else {
            None
        };

        if isa_opt.is_some() {
            let mut func_ids: Vec<(Address, FuncId)> = view
                .functions()
                .filter(|f| {
                    classify_exemption(f, &view).is_none()
                        && view
                            .segment_at(f.entry)
                            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                })
                .map(|f| (f.entry, f.id))
                .collect();
            func_ids.sort();
            for (_entry, fid) in func_ids {
                if let Ok(mf) = self.mid_for_func(fid)
                    && !mf.blocks.is_empty()
                {
                    mids.push(mf);
                }
            }
        }

        let pairs: Vec<(&MidFunc, Option<&DecompileOutput>)> =
            mids.iter().map(|m| (m.as_ref(), None)).collect();
        let store = Arc::new(extract_facts_with_isa(&view, isa_opt.as_deref(), &pairs));
        self.facts_cache = Some((rev, Arc::clone(&store)));
        Ok(store)
    }
}

/// Thread-safe, transactional binary analysis session wrapping `ProgramDb`, caches,
/// decompiler, emulator/TTD, system machine, and wavefront claims.
pub struct ProjectSession {
    inner: Mutex<SessionInner>,
    pub(crate) sf_decomp: crate::cache_sf::SingleFlightDecompileCache,
    pub(crate) in_flight: crate::session_reg::InFlightCounter,
}

impl std::fmt::Debug for ProjectSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectSession").finish_non_exhaustive()
    }
}

impl Default for ProjectSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjectSession {
    /// Create an empty session with no loaded binary or ISA.
    #[must_use]
    pub fn new() -> Self {
        Self::with_paths(None, None)
    }

    /// Create an empty session with explicit optional SLEIGH processors and `.gisa` cache dirs.
    #[must_use]
    pub fn with_paths(sleigh_dir: Option<PathBuf>, cache_dir: Option<PathBuf>) -> Self {
        Self {
            inner: Mutex::new(SessionInner::new(sleigh_dir, cache_dir)),
            sf_decomp: crate::cache_sf::SingleFlightDecompileCache::new(),
            in_flight: crate::session_reg::InFlightCounter::new(),
        }
    }

    pub(crate) fn lock(&self) -> Result<std::sync::MutexGuard<'_, SessionInner>, AgentError> {
        self.inner
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))
    }

    /// Set or clear the Ghidra `Processors/` SLEIGH directory used for on-demand ISA loading.
    pub fn set_sleigh_dir(&self, dir: Option<PathBuf>) -> Result<(), AgentError> {
        self.lock()?.sleigh_dir = dir;
        Ok(())
    }

    /// Set or clear the `.gisa` cache directory (or explicit `.gisa` file path).
    pub fn set_cache_dir(&self, dir: Option<PathBuf>) -> Result<(), AgentError> {
        self.lock()?.cache_dir = dir;
        Ok(())
    }

    /// Monotonically update the active [`SandboxMode`] enforced by this session (rejects
    /// downgrading from [`SandboxMode::Secure`] back to [`SandboxMode::Standard`]).
    pub fn set_sandbox_mode(&self, mode: SandboxMode) -> Result<(), AgentError> {
        let mut inner = self.lock()?;
        inner.sandbox_mode = inner.sandbox_mode.merge(mode).map_err(|msg| {
            AgentError::InvalidArgument(format!("{}{msg}", crate::error::SANDBOX_VIOLATION_PREFIX))
        })?;
        Ok(())
    }

    /// Return the active [`SandboxMode`] for this session.
    pub fn sandbox_mode(&self) -> Result<SandboxMode, AgentError> {
        Ok(self.lock()?.sandbox_mode)
    }

    /// Return coalesced executed block address ranges `(start, end)` from the active trace.
    pub fn executed_block_ranges(&self) -> Result<Vec<(u64, u64)>, AgentError> {
        let inner = self.lock()?;
        Ok(inner
            .trace
            .executed_block_ranges()
            .into_iter()
            .map(|r| (r.start, r.end))
            .collect())
    }

    /// Return `true` when `func_id` currently has a cached decompilation at the active revision.
    pub fn is_decompile_cached(&self, func_id: FuncId) -> Result<bool, AgentError> {
        let inner = self.lock()?;
        let rev = inner.view()?.revision();
        Ok(inner.decomp_cache.contains_key(&(rev, func_id)))
    }

    /// Return `true` when `func_id` currently has a cached `MidFunc` at the active revision.
    pub fn is_mid_cached(&self, func_id: FuncId) -> Result<bool, AgentError> {
        let inner = self.lock()?;
        let rev = inner.view()?.revision();
        Ok(inner.mid_cache.contains_key(&(rev, func_id)))
    }

    /// Attach an already-constructed [`ProgramDb`] (primarily for embedding and offline tests).
    pub fn load_db(
        &self,
        db: ProgramDb,
        report: Option<LoadReport>,
    ) -> Result<RevisionId, AgentError> {
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("load database")?;
        inner.clear_project_caches();
        let rev = db.revision();
        inner.db = Some(db);
        inner.load_report = report;
        inner.raw_image_bytes = None;
        inner.load_options = None;
        inner.isa = None;
        inner.active_spec_model = None;
        Ok(rev)
    }

    /// Insert a pre-built [`MidFunc`] into the revision-keyed cache (useful for offline testing).
    pub fn cache_mid_func(&self, func_id: FuncId, mid: MidFunc) -> Result<(), AgentError> {
        let mut inner = self.lock()?;
        let rev = inner.view()?.revision();
        let _prev = inner.mid_cache.insert((rev, func_id), Arc::new(mid));
        Ok(())
    }

    /// Load a binary image from `bytes` via `gndli-loader` and optionally resolve its ISA.
    pub fn load_binary_bytes(
        &self,
        bytes: &[u8],
        options: &LoadOptions,
        auto_isa: bool,
    ) -> Result<(LoadReport, bool, Option<String>), AgentError> {
        self.in_flight.ensure_idle("reload binary")?;
        let _span =
            tracing::debug_span!("load_binary_bytes", bytes = bytes.len(), auto_isa).entered();
        if bytes.len() > MAX_LOAD_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "binary exceeds maximum size of {MAX_LOAD_BYTES} bytes"
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        let sandbox = self.sandbox_mode()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(pdb) = gndli_loader::optional_pdb_path(options) {
                sandbox.check_regular_input(pdb)?;
            }
            for ta_path in &options.type_archive_paths {
                sandbox.check_regular_input(ta_path)?;
            }
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "polyglot"))]
        let (mut db, mut report) = load_bytes(bytes, options)?;
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "polyglot")))]
        let (db, report) = load_bytes(bytes, options)?;
        #[cfg(not(target_arch = "wasm32"))]
        if gndli_loader::optional_pdb_path(options).is_some()
            || !options.type_archive_paths.is_empty()
        {
            gndli_loader::apply_optional_pdb_and_type_archives(&mut db, &mut report, options)?;
        }
        #[cfg(feature = "polyglot")]
        if gndli_loader::polyglot::detect_runtime(bytes).is_some()
            && let Ok(inspection) = gndli_loader::polyglot::inspect_runtime(bytes)
            && let Ok(seeded) = gndli_loader::polyglot::seed_inspection_into(&mut db, &inspection)
            && seeded.symbols_added > 0
        {
            report.revision = db.view().revision();
            report.symbol_count = db.view().symbols().count();
        }
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("reload binary")?;
        inner.clear_project_caches();
        inner.db = Some(db);
        inner.load_report = Some(report.clone());
        inner.raw_image_bytes = Some(bytes.to_vec());
        inner.load_options = Some(options.clone());
        inner.isa = None;
        inner.active_spec_model = None;

        let mut isa_loaded = false;
        let mut isa_note = None;
        if auto_isa
            && (inner.resolved_sleigh_dir().is_some()
                || inner.cache_dir.is_some()
                || crate::codec::infer_language_id_for_format(
                    report.format,
                    report.arch,
                    report.endian,
                )
                .map(|sel| {
                    let key = format!(
                        "{}::{}",
                        sel.language_id,
                        sel.compiler_id.as_deref().unwrap_or("default")
                    );
                    bundled_has_language(&sel.language_id)
                        || inner.can_auto_fetch_language(&sel.language_id)
                        || inner.isa_cache.contains_key(&key)
                        || (sel.compiler_id.is_some()
                            && inner
                                .isa_cache
                                .contains_key(&format!("{}::default", sel.language_id)))
                })
                .unwrap_or(false))
        {
            match inner.ensure_isa() {
                Ok(_) => isa_loaded = true,
                Err(err) => isa_note = Some(err.to_string()),
            }
        } else if auto_isa {
            isa_note = Some(
                "ISA not loaded (set sleigh_dir, GONDELI_SLEIGH_DIR, or load a .gisa cache)"
                    .to_string(),
            );
        }
        Ok((report, isa_loaded, isa_note))
    }

    /// Load a binary image from `path` on disk.
    pub fn load_binary_file(
        &self,
        path: &Path,
        options: &LoadOptions,
        auto_isa: bool,
    ) -> Result<(LoadReport, bool, Option<String>), AgentError> {
        let sandbox = self.sandbox_mode()?;
        let bytes = read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, sandbox)?;
        self.load_binary_bytes(&bytes, options, auto_isa)
    }

    /// Load a precompiled `.gisa` byte blob directly as the active ISA.
    pub fn load_isa_gisa_bytes(&self, bytes: &[u8]) -> Result<Arc<CompiledIsa>, AgentError> {
        let isa = Arc::new(CompiledIsa::from_bytes(bytes)?.with_hot_isa(true));
        let mut inner = self.lock()?;
        let lid = isa.info().language_id.clone();
        let _prev = inner
            .isa_cache
            .insert(format!("{lid}::default"), Arc::clone(&isa));
        inner.isa = Some(Arc::clone(&isa));
        inner.active_spec_model = None;
        inner.clear_project_caches();
        Ok(isa)
    }

    /// Load a precompiled `.gisa` file from disk.
    pub fn load_isa_gisa_file(&self, path: &Path) -> Result<Arc<CompiledIsa>, AgentError> {
        let sandbox = self.sandbox_mode()?;
        let bytes = read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, sandbox)?;
        self.load_isa_gisa_bytes(&bytes)
    }

    /// Compile a single self-contained `.slaspec` string and attach it as the active ISA.
    pub fn load_isa_slaspec_str(
        &self,
        name: &str,
        source: &str,
        config: CompileConfig,
    ) -> Result<Arc<CompiledIsa>, AgentError> {
        if crate::spec_synth::contains_sleigh_include(source) {
            return Err(AgentError::InvalidArgument(
                "inline self-contained `.slaspec` may not contain `@include` directives"
                    .to_string(),
            ));
        }
        let isa = Arc::new(CompiledIsa::from_slaspec_str(name, source, config)?);
        let mut inner = self.lock()?;
        let lid = isa.info().language_id.clone();
        let _prev = inner
            .isa_cache
            .insert(format!("{lid}::default"), Arc::clone(&isa));
        inner.isa = Some(Arc::clone(&isa));
        inner.active_spec_model = None;
        inner.clear_project_caches();
        Ok(isa)
    }

    /// Compile an already-validated [`SpecModel`], install it as the active ISA, and persist it
    /// for incremental [`gndli_core::SpecFixupKind::PatchConstructor`] fixups.
    pub(crate) fn install_validated_spec_model(
        &self,
        model: SpecModel,
    ) -> Result<Arc<CompiledIsa>, AgentError> {
        let slaspec = model.render();
        if crate::spec_synth::contains_sleigh_include(&slaspec) {
            return Err(AgentError::InvalidArgument(
                "SpecModel may not contain `@include` directives".to_string(),
            ));
        }
        let mut inner = self.lock()?;
        let cfg = crate::fixup::preserved_compile_config(
            &inner,
            Some(model.name.as_str()),
            Some(model.endian),
            true,
        );
        let isa = Arc::new(CompiledIsa::from_slaspec_str(&model.name, &slaspec, cfg)?);
        let lid = isa.info().language_id.clone();
        let _prev1 = inner.isa_cache.insert(lid.clone(), Arc::clone(&isa));
        let _prev2 = inner
            .isa_cache
            .insert(format!("{lid}::default"), Arc::clone(&isa));
        inner.isa = Some(Arc::clone(&isa));
        inner.active_spec_model = Some(model);
        inner.clear_project_caches();
        Ok(isa)
    }

    // PUBLIC-SDK: validate, compile, and persist a declarative SpecModel as the active session ISA.
    /// Validate `model` through [`SpecSynthAgent::validate_spec_model`], compile and attach it as
    /// the active session ISA, and persist it for incremental single-constructor fixups.
    pub fn load_with_spec_model(
        &self,
        model: SpecModel,
        probe: Option<&SpecSynthProbe>,
    ) -> Result<Arc<CompiledIsa>, AgentError> {
        if let Some(p) = probe {
            let report = SpecSynthAgent::validate_spec_model(&model, p);
            if !report.passed {
                let detail = report
                    .rungs
                    .iter()
                    .find(|r| !r.passed)
                    .map_or_else(|| "validation failed".to_string(), |r| r.detail.clone());
                return Err(AgentError::InvalidArgument(format!(
                    "SpecSynthAgent rejected model at rung {:?}: {detail}",
                    report.failed_rung
                )));
            }
        }
        self.install_validated_spec_model(model)
    }

    // PUBLIC-SDK: inspect the persisted synthesized SpecModel backing incremental fixups.
    /// Return a clone of the active persisted [`SpecModel`], if any.
    pub fn active_spec_model(&self) -> Result<Option<SpecModel>, AgentError> {
        Ok(self.lock()?.active_spec_model.clone())
    }

    /// Return a cheap immutable [`ProgramView`] pinned to the current committed revision.
    pub fn view(&self) -> Result<ProgramView, AgentError> {
        self.lock()?.view()
    }

    /// Return the current committed [`RevisionId`].
    pub fn revision(&self) -> Result<RevisionId, AgentError> {
        Ok(self.view()?.revision())
    }

    /// Return the active [`CompiledIsa`], loading it on demand if configured.
    pub fn ensure_isa(&self) -> Result<Arc<CompiledIsa>, AgentError> {
        self.lock()?.ensure_isa()
    }

    /// Return the active [`CompiledIsa`] without triggering compilation, if already loaded.
    pub fn current_isa(&self) -> Result<Option<Arc<CompiledIsa>>, AgentError> {
        Ok(self.lock()?.isa.clone())
    }

    /// Return a strongly-typed summary of the active project.
    pub fn project_info_dto(&self) -> Result<ProjectInfoDto, AgentError> {
        let inner = self.lock()?;
        let Some(ref db) = inner.db else {
            return Ok(ProjectInfoDto::Unloaded {
                loaded: false,
                isa_loaded: inner.isa.is_some(),
                language_id: inner.isa.as_ref().map(|i| i.info().language_id.clone()),
            });
        };
        let view = db.view();
        let rev = view.revision();
        let format = inner
            .load_report
            .as_ref()
            .map_or_else(|| "unknown".to_string(), |r| r.format.to_string());
        let base_addr = inner
            .load_report
            .as_ref()
            .map(|r| format_hex_addr(r.base_addr));
        let entry_points: Vec<String> = inner
            .load_report
            .as_ref()
            .map(|r| {
                r.entry_points
                    .iter()
                    .map(|a| format_hex_addr(a.offset))
                    .collect()
            })
            .unwrap_or_default();
        let emu_hits = inner
            .emu
            .as_ref()
            .map_or(0u64, |e| e.fidelity().counts().values().copied().sum());
        let sys_valid_poc = inner
            .machine
            .as_ref()
            .map(|m| m.fidelity_report().valid_for_memory_corruption_poc());

        let isa_features = inner.load_report.as_ref().map_or_else(
            || gndli_core::IsaFeatureProfile::from_arch_default(view.arch()),
            |r| r.isa_features,
        );
        Ok(ProjectInfoDto::Loaded(Box::new(LoadedProjectInfoDto {
            loaded: true,
            revision: rev.seq,
            digest: rev.digest_hex(),
            arch: view.arch().to_string(),
            endian: view.endian().to_string(),
            isa_features: IsaFeaturesDto {
                bits: isa_features.bits(),
                names: isa_features
                    .names()
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                display: isa_features.to_string(),
            },
            format,
            base_addr,
            entry_points,
            isa_loaded: inner.isa.is_some(),
            language_id: inner.isa.as_ref().map(|i| i.info().language_id.clone()),
            counts: ProjectCountsDto {
                segments: view.segments().count(),
                functions: view.functions().count(),
                symbols: view.symbols().count(),
                types: view.types().len(),
                annotations: view.annotations().count(),
                relocations: view.relocations().count(),
                indirect_edges: view.indirect_edges().count(),
            },
            fidelity: ProjectFidelityDto {
                emu_fidelity_hits: emu_hits,
                sys_board: inner.machine_board.clone(),
                sys_valid_for_memory_corruption_poc: sys_valid_poc,
            },
            cached_findings: inner
                .findings_cache
                .as_ref()
                .filter(|(r, _)| *r == rev)
                .map(|(_, v)| v.len()),
            ttd_active: inner.ttd.is_some(),
            snapshots: inner.snapshots.len(),
        })))
    }

    /// Return a structured JSON summary of the active project.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn project_info(&self) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.project_info_dto()?)?)
    }
}
