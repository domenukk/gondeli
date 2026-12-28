//! Safe, deterministic, `wasm32`-portable reverse-engineering workbench engine.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{
    Address, AnalysisPolicy, ArchId, DEFAULT_RAM_SPACE, DecompilePolicy, Perms, ProgramDb,
    ProgramView, RevisionId,
};
use gndli_decomp::{DecompileConfig, DecompileOutput, Decompiler, classify_exemption};
use gndli_ir::{MidFunc, OptConfig, build_mid_func};
use gndli_lift::{LiftCache, Lifter, LruLiftCache, lift_function};
use gndli_loader::{BinaryFormat, LoadOptions, LoadReport, load_bytes};
use gndli_query::{FactStore, extract_facts_with_isa};
use gndli_sleigh::{CompileConfig, CompiledIsa, SystemOverlaySpec, parse_cspec, parse_pspec};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::emu::WebEmuState;
use crate::error::WebError;
use crate::format::{
    decode_hex, encode_hex, format_address, format_hex_u64, parse_arch, parse_endian,
};
use crate::jit_bridge::WebJitState;
use crate::probe::probe_binary_bytes;
use crate::rpc_types::{
    InfoResponse, LoadBinaryParams, LoadBinaryResponse, LoadDiagnosticDto, LoadIsaParams,
    LoadIsaResponse, LoadIsaSlaspecParams, PolicyDto, ProbeBinaryParams, ProbeResponse,
    ResetResponse, RpcOpPeek, SetPolicyParams, parse_rpc_params, parse_set_policy_params,
    serialize_err_envelope, serialize_ok_envelope,
};
use crate::sys::{StagedSlot, WebSysState};
use crate::world::WebWorldState;

/// Maximum permitted binary or `.gisa` input size (128 MiB).
pub const MAX_INPUT_BYTES: usize = 128 * 1024 * 1024;

/// Default bounded instruction capacity for the in-memory [`LruLiftCache`].
pub const DEFAULT_LIFT_CACHE_CAPACITY: usize = 16_384;

/// Default pagination page size for list endpoints.
pub const DEFAULT_PAGE_LIMIT: usize = 200;

/// Hard maximum pagination page size for list endpoints.
pub const MAX_PAGE_LIMIT: usize = 2_000;

/// Default instruction count returned by linear disassembly.
pub const DEFAULT_DISASM_COUNT: usize = 128;

/// Hard maximum instruction count returned by a single `disasm` call.
pub const MAX_DISASM_COUNT: usize = 4_096;

/// Hard maximum number of functions lifted when building the CPG [`FactStore`].
pub const MAX_FACT_FUNCTIONS: usize = 512;

/// Hard maximum result rows returned by a single `run_gndql` call.
pub const MAX_QUERY_RESULTS: usize = 10_000;

/// Maximum virtual include files permitted in a single `load_isa_slaspec` request.
const MAX_SLASPEC_FILES: usize = 256;

/// Length in bytes of the `@include` SLEIGH preprocessor directive prefix.
const INCLUDE_DIRECTIVE_LEN: usize = 8;

/// Default annotation key used for user-authored address comments.
pub(crate) const DEFAULT_COMMENT_KEY: &str = "comment";

/// Provenance note recorded on transactional edits originating in the web workbench.
pub(crate) const WEB_PROVENANCE_NOTE: &str = "gndli-web";

#[derive(Debug)]
pub(crate) struct CachedFacts {
    revision: RevisionId,
    isa_digest: Option<[u8; 32]>,
    pub(crate) functions_analyzed: usize,
    pub(crate) store: FactStore,
}

struct IsaMeta {
    language_id: String,
    arch: String,
    addr_bits: u32,
    digest: String,
}

struct SlaspecLoadOpts<'a> {
    arch: Option<ArchId>,
    language_id: Option<&'a str>,
    files: Option<&'a BTreeMap<String, String>>,
    pspec_xml: Option<&'a str>,
    cspec_xml: Option<&'a str>,
    overlay: Option<SystemOverlaySpec>,
}

/// Self-contained, deterministic reverse-engineering workbench session.
///
/// Works identically on native targets and `wasm32-unknown-unknown` with zero `unsafe` code.
#[derive(Debug)]
pub struct Workbench {
    pub(crate) db: Option<ProgramDb>,
    pub(crate) isa: Option<Arc<CompiledIsa>>,
    isa_hot_isa: bool,
    isa_exec_only: bool,
    pub(crate) lift_cache: Arc<LruLiftCache>,
    pub(crate) decompiler: Decompiler,
    load_report: Option<LoadReport>,
    pub(crate) overlay_comments: BTreeMap<String, String>,
    last_error: Option<String>,
    pub(crate) cached_facts: Option<CachedFacts>,
    pub(crate) emu_state: WebEmuState,
    pub(crate) sys_state: WebSysState,
    pub(crate) world_state: WebWorldState,
    pub(crate) jit_state: WebJitState,
    pub(crate) pending_blob: Option<Vec<u8>>,
    pub(crate) policy: AnalysisPolicy,
}

impl Default for Workbench {
    fn default() -> Self {
        Self::new()
    }
}

impl Workbench {
    /// Create a fresh, empty [`Workbench`] with a bounded LRU lift cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            db: None,
            isa: None,
            isa_hot_isa: false,
            isa_exec_only: false,
            lift_cache: Arc::new(LruLiftCache::new(DEFAULT_LIFT_CACHE_CAPACITY)),
            decompiler: Decompiler::new(DecompileConfig::default()),
            load_report: None,
            overlay_comments: BTreeMap::new(),
            last_error: None,
            cached_facts: None,
            emu_state: WebEmuState::default(),
            sys_state: WebSysState::default(),
            world_state: WebWorldState::default(),
            jit_state: WebJitState::new(),
            pending_blob: None,
            policy: AnalysisPolicy::new(),
        }
    }

    /// Return a copy of this workbench initialized with `policy` (e.g., `--no-decompile`).
    #[must_use]
    pub const fn with_policy(mut self, policy: AnalysisPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Return the active [`AnalysisPolicy`] governing disassembly, IR, and decompilation.
    #[must_use]
    pub const fn policy(&self) -> AnalysisPolicy {
        self.policy
    }

    /// Monotonically tighten the active [`AnalysisPolicy`], rejecting any attempt to relax an
    /// already-active restriction (such as re-enabling decompilation once forbidden).
    pub fn set_policy(&mut self, next: AnalysisPolicy) -> Result<(), WebError> {
        self.policy = self.policy.merge(next)?;
        if !self.policy.allow_disasm || !self.policy.allow_ir_output {
            self.cached_facts = None;
        }
        Ok(())
    }

    /// Return the most recent error message recorded by [`Self::dispatch_json`], if any.
    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Borrow the currently loaded [`ProgramDb`], if any.
    #[must_use]
    pub fn db(&self) -> Option<&ProgramDb> {
        self.db.as_ref()
    }

    /// Borrow the currently loaded [`CompiledIsa`], if any.
    #[must_use]
    pub fn isa(&self) -> Option<&Arc<CompiledIsa>> {
        self.isa.as_ref()
    }

    /// Borrow the latest [`LoadReport`], if a binary has been loaded.
    #[must_use]
    pub fn load_report(&self) -> Option<&LoadReport> {
        self.load_report.as_ref()
    }

    /// Borrow the optional source overlay comments keyed by formatted hex address.
    #[must_use]
    pub fn overlay_comments(&self) -> &BTreeMap<String, String> {
        &self.overlay_comments
    }

    /// Take any pending raw binary output produced by the latest RPC call (e.g. `sys_snapshot`).
    pub fn take_pending_blob(&mut self) -> Option<Vec<u8>> {
        self.pending_blob.take()
    }

    /// Encode the latest full-system `VirtioGpu` or `SimpleFb` frame as raw `GDFB` bytes.
    pub fn take_sys_frame_gdfb(&mut self) -> Option<Vec<u8>> {
        self.sys_state.encode_latest_gdfb()
    }

    /// Probe raw ELF, PE, Mach-O, Wasm, Linux kernel, or raw firmware bytes without requiring
    /// a loaded SLEIGH ISA or modifying workbench state.
    pub fn probe_binary(&self, bytes: &[u8]) -> Result<ProbeResponse, WebError> {
        probe_binary_bytes(bytes)
    }

    /// Load an ELF, PE, Mach-O, or raw binary from `bytes` using optional JSON [`LoadOptions`].
    pub fn load_binary_bytes(
        &mut self,
        bytes: &[u8],
        opts_json: Option<&str>,
    ) -> Result<LoadBinaryResponse, WebError> {
        if bytes.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: bytes.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        let dto = match opts_json {
            Some(raw) if !raw.trim().is_empty() => serde_json::from_str::<LoadBinaryParams>(raw)?,
            _ => LoadBinaryParams::default(),
        };
        let options = build_load_options(&dto)?;
        self.load_binary_with_options(bytes, &options)
    }

    fn load_binary_with_options(
        &mut self,
        bytes: &[u8],
        options: &LoadOptions,
    ) -> Result<LoadBinaryResponse, WebError> {
        if bytes.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: bytes.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        let (db, report) = load_bytes(bytes, options)?;
        let summary = LoadBinaryResponse {
            format: report.format.to_string(),
            arch: report.arch.to_string(),
            endian: report.endian.to_string(),
            base_addr: format_hex_u64(report.base_addr),
            base_offset: report.base_addr,
            entry_points: report
                .entry_points
                .iter()
                .map(|a| format_address(*a))
                .collect(),
            segment_count: report.segment_count,
            symbol_count: report.symbol_count,
            function_count: report.function_count,
            reloc_count: report.reloc_count,
            revision: report.revision.seq,
            digest: report.revision.digest_hex(),
            diagnostics: report
                .diagnostics
                .iter()
                .map(|d| LoadDiagnosticDto {
                    severity: format!("{:?}", d.severity).to_ascii_lowercase(),
                    kind: format!("{:?}", d.kind),
                    addr: d.addr.map(format_address),
                    message: d.message.clone(),
                })
                .collect(),
        };
        self.db = Some(db);
        self.load_report = Some(report);
        self.overlay_comments.clear();
        self.cached_facts = None;
        self.lift_cache.invalidate_all();
        self.emu_state.clear();
        self.jit_state.invalidate_on_reset();
        Ok(summary)
    }

    /// Load a precompiled `.gisa` specification blob with `hot_isa` enabled for fast decoding.
    pub fn load_isa_gisa(&mut self, bytes: &[u8]) -> Result<LoadIsaResponse, WebError> {
        self.load_isa_gisa_with_options(bytes, true, false)
    }

    /// Load a precompiled `.gisa` specification blob with explicit `hot_isa` and `exec_only`
    /// flags.
    pub fn load_isa_gisa_with_options(
        &mut self,
        bytes: &[u8],
        enable_hot_isa: bool,
        exec_only: bool,
    ) -> Result<LoadIsaResponse, WebError> {
        if bytes.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: bytes.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        let mut isa = CompiledIsa::from_bytes_with_hot_isa(bytes, enable_hot_isa)?;
        if exec_only {
            isa = isa.as_exec_only();
        }
        let active_hot = isa.hot_isa_enabled();
        Ok(self.install_isa(isa, active_hot, exec_only))
    }

    /// Compile and load a self-contained inline `.slaspec` specification string.
    pub fn load_isa_slaspec(&mut self, slaspec: &str) -> Result<LoadIsaResponse, WebError> {
        self.load_isa_slaspec_named("inline.slaspec", slaspec, None, None)
    }

    /// Compile and load an inline `.slaspec` specification with explicit metadata.
    pub fn load_isa_slaspec_named(
        &mut self,
        name: &str,
        slaspec: &str,
        arch: Option<ArchId>,
        language_id: Option<&str>,
    ) -> Result<LoadIsaResponse, WebError> {
        self.load_isa_slaspec_with_opts(
            name,
            slaspec,
            SlaspecLoadOpts {
                arch,
                language_id,
                files: None,
                pspec_xml: None,
                cspec_xml: None,
                overlay: None,
            },
        )
    }

    fn load_isa_slaspec_with_opts(
        &mut self,
        name: &str,
        slaspec: &str,
        opts: SlaspecLoadOpts<'_>,
    ) -> Result<LoadIsaResponse, WebError> {
        if slaspec.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: slaspec.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        if slaspec.trim().is_empty() {
            return Err(WebError::invalid_param(
                "slaspec",
                "specification text is empty",
            ));
        }

        let processor_spec = match opts.pspec_xml {
            Some(xml) if !xml.trim().is_empty() => {
                if xml.len() > MAX_INPUT_BYTES {
                    return Err(WebError::InputTooLarge {
                        len: xml.len(),
                        max: MAX_INPUT_BYTES,
                    });
                }
                Some(parse_pspec(xml)?)
            }
            _ => None,
        };
        let compiler_spec = match opts.cspec_xml {
            Some(xml) if !xml.trim().is_empty() => {
                if xml.len() > MAX_INPUT_BYTES {
                    return Err(WebError::InputTooLarge {
                        len: xml.len(),
                        max: MAX_INPUT_BYTES,
                    });
                }
                Some(parse_cspec(xml)?)
            }
            _ => None,
        };

        let config = CompileConfig {
            language_id: opts.language_id.unwrap_or_default().to_string(),
            arch: opts.arch,
            processor_spec,
            compiler_spec,
            ..CompileConfig::default()
        };

        let mut isa = match opts.files {
            Some(extra) if !extra.is_empty() => {
                if extra.len() > MAX_SLASPEC_FILES {
                    return Err(WebError::invalid_param(
                        "files",
                        format!("file map exceeds {MAX_SLASPEC_FILES} entries"),
                    ));
                }
                if !is_safe_virtual_path(name) {
                    return Err(WebError::invalid_param(
                        "name",
                        "root specification path must be a relative virtual path",
                    ));
                }
                let mut total_bytes = slaspec.len();
                let mut all_files = BTreeMap::new();
                for (path, content) in extra {
                    if !is_safe_virtual_path(path) {
                        return Err(WebError::invalid_param(
                            "files",
                            format!("invalid virtual include path `{path}`"),
                        ));
                    }
                    total_bytes = total_bytes.saturating_add(content.len());
                    if total_bytes > MAX_INPUT_BYTES {
                        return Err(WebError::InputTooLarge {
                            len: total_bytes,
                            max: MAX_INPUT_BYTES,
                        });
                    }
                    let _prev = all_files.insert(path.clone(), content.clone());
                }
                let _root = all_files.insert(name.to_string(), slaspec.to_string());
                validate_in_memory_includes(&all_files)?;
                CompiledIsa::from_sources(name, &all_files, config)?
            }
            _ => {
                if contains_include_directive(slaspec) {
                    return Err(WebError::invalid_param(
                        "slaspec",
                        "`@include` directives are disallowed in inline specifications",
                    ));
                }
                CompiledIsa::from_slaspec_str(name, slaspec, config)?
            }
        };

        if let Some(overlay) = opts.overlay {
            isa = isa.with_overlay(overlay)?;
        }
        isa = isa.with_hot_isa(true);
        let active_hot = isa.hot_isa_enabled();
        Ok(self.install_isa(isa, active_hot, false))
    }

    fn install_isa(&mut self, isa: CompiledIsa, hot_isa: bool, exec_only: bool) -> LoadIsaResponse {
        let info = isa.info();
        let digest = encode_hex(&isa.spec_digest());
        let summary = LoadIsaResponse {
            language_id: info.language_id.clone(),
            arch: info.arch.to_string(),
            endian: info.endian.to_string(),
            addr_bits: info.addr_bits,
            register_count: info.registers.len(),
            user_op_count: info.user_ops.len(),
            spec_digest: digest,
            hot_isa,
            exec_only,
        };
        let arc = Arc::new(isa);
        self.world_state.register_isa(&arc);
        self.isa = Some(arc);
        self.isa_hot_isa = hot_isa;
        self.isa_exec_only = exec_only;
        self.cached_facts = None;
        self.lift_cache.invalidate_all();
        self.emu_state.clear();
        // Drop any running full-system machine tied to the replaced ISA while keeping staged blobs.
        self.sys_state.stop(false);
        self.jit_state.invalidate_on_reset();
        summary
    }

    /// Dispatch a single JSON RPC request `{ "op": "...", "params": { ... } }` and return
    /// a deterministic `{ "ok": true, "data": ... }` or `{ "ok": false, "error": "..." }` string.
    ///
    /// This method never panics on malformed input.
    #[must_use]
    pub fn dispatch_json(&mut self, req_json: &str) -> String {
        self.dispatch_json_with_bin(req_json, None)
    }

    /// Dispatch a JSON RPC request accompanied by an optional raw binary slice (avoiding hex
    /// inflation for `.gisa`, binaries, kernels, initrds, DTBs, snapshots, and serial RX).
    #[must_use]
    pub fn dispatch_json_with_bin(&mut self, req_json: &str, bin: Option<&[u8]>) -> String {
        match self.dispatch_inner(req_json, bin) {
            Ok(serialized) => {
                self.last_error = None;
                serialized
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                serialize_err_envelope(&msg)
            }
        }
    }

    fn dispatch_inner(&mut self, req_json: &str, bin: Option<&[u8]>) -> Result<String, WebError> {
        let peek = RpcOpPeek::parse(req_json)?;
        match peek.op.as_str() {
            "info" => Ok(serialize_ok_envelope(&self.op_info())),
            "probe_binary" => run_op(self, req_json, |wb, p| wb.op_probe_binary(&p, bin)),
            "load_binary" => run_op(self, req_json, |wb, p| wb.op_load_binary(&p, bin)),
            "load_isa" => run_op(self, req_json, |wb, p| wb.op_load_isa(p, bin)),
            "load_isa_slaspec" => run_op(self, req_json, Self::op_load_isa_slaspec),
            "list_functions" | "list_functions_page" => {
                run_op(self, req_json, |wb, p| wb.op_list_functions(&p))
            }
            "list_segments" => Ok(serialize_ok_envelope(&self.op_list_segments()?)),
            "list_symbols" => run_op(self, req_json, |wb, p| wb.op_list_symbols(&p)),
            "disasm" => run_op(self, req_json, |wb, p| wb.op_disasm(&p)),
            "mid_ir" => run_op(self, req_json, |wb, p| wb.op_mid_ir(&p)),
            "decompile" => run_op(self, req_json, |wb, p| wb.op_decompile(&p)),
            "decompile_batch" => run_op(self, req_json, |wb, p| wb.op_decompile_batch(&p)),
            "run_gndql" => run_op(self, req_json, |wb, p| wb.op_run_gndql(&p)),
            "cwe_scan" => run_op(self, req_json, |wb, p| wb.op_cwe_scan(&p)),
            "cwe_sarif" => run_op(self, req_json, |wb, p| wb.op_cwe_sarif(&p)),
            "set_comment" => run_op(self, req_json, |wb, p| wb.op_set_comment(&p)),
            "set_symbol" => run_op(self, req_json, |wb, p| wb.op_set_symbol(&p)),
            "emu_run" => run_op(self, req_json, |wb, p| wb.op_emu_run(&p)),
            "emu_step" => run_op(self, req_json, |wb, p| wb.op_emu_step(&p)),
            "emu_regs" => Ok(serialize_ok_envelope(&self.op_emu_regs()?)),
            "ttd_seek" => run_op(self, req_json, |wb, p| wb.op_ttd_seek(&p)),
            "sys_upload_kernel" => run_op(self, req_json, |wb, p| {
                wb.op_sys_upload(StagedSlot::Kernel, &p, bin)
            }),
            "sys_upload_initrd" => run_op(self, req_json, |wb, p| {
                wb.op_sys_upload(StagedSlot::Initrd, &p, bin)
            }),
            "sys_upload_dtb" => run_op(self, req_json, |wb, p| {
                wb.op_sys_upload(StagedSlot::Dtb, &p, bin)
            }),
            "sys_boot" => run_op(self, req_json, |wb, p| wb.op_sys_boot(&p)),
            "sys_run" => run_op(self, req_json, |wb, p| wb.op_sys_run(&p)),
            "sys_serial_write" => run_op(self, req_json, |wb, p| wb.op_sys_serial_write(&p, bin)),
            "sys_input_key" => run_op(self, req_json, |wb, p| wb.op_sys_input_key(&p)),
            "sys_input_pointer" => run_op(self, req_json, |wb, p| wb.op_sys_input_pointer(&p)),
            "sys_regs" => Ok(serialize_ok_envelope(&self.op_sys_regs()?)),
            "sys_snapshot" => run_op(self, req_json, |wb, p| wb.op_sys_snapshot(&p)),
            "sys_restore" => run_op(self, req_json, |wb, p| wb.op_sys_restore(&p, bin)),
            "sys_reset" => Ok(serialize_ok_envelope(&self.op_sys_reset()?)),
            "sys_stop" => run_op(self, req_json, |wb, p| Ok(wb.op_sys_stop(&p))),
            "world_from_spec" => run_op(self, req_json, Self::op_world_from_spec),
            "world_status" => Ok(serialize_ok_envelope(&self.op_world_status())),
            "world_start" => Ok(serialize_ok_envelope(&self.op_world_start()?)),
            "world_stop" => Ok(serialize_ok_envelope(&self.op_world_stop()?)),
            "world_reset" => Ok(serialize_ok_envelope(&self.op_world_reset()?)),
            "world_destroy" => Ok(serialize_ok_envelope(&self.op_world_destroy())),
            "world_run_quanta" => run_op(self, req_json, |wb, p| wb.op_world_run_quanta(&p)),
            "world_step_world" => run_op(self, req_json, |wb, p| wb.op_world_step_world(&p)),
            "world_step_machine" => run_op(self, req_json, |wb, p| wb.op_world_step_machine(&p)),
            "world_step_chip" => run_op(self, req_json, |wb, p| wb.op_world_step_chip(&p)),
            "world_pause_machine" => run_op(self, req_json, |wb, p| wb.op_world_pause_machine(&p)),
            "world_resume_machine" => {
                run_op(self, req_json, |wb, p| wb.op_world_resume_machine(&p))
            }
            "world_pause_cluster" => run_op(self, req_json, |wb, p| wb.op_world_pause_cluster(&p)),
            "world_resume_cluster" => {
                run_op(self, req_json, |wb, p| wb.op_world_resume_cluster(&p))
            }
            "world_pause_chip" => run_op(self, req_json, |wb, p| wb.op_world_pause_chip(&p)),
            "world_resume_chip" => run_op(self, req_json, |wb, p| wb.op_world_resume_chip(&p)),
            "world_set_link_profile" => run_op(self, req_json, Self::op_world_set_link_profile),
            "world_snapshot" => run_op(self, req_json, |wb, p| wb.op_world_snapshot(&p)),
            "world_restore" => run_op(self, req_json, |wb, p| wb.op_world_restore(&p)),
            "world_list_snapshots" => Ok(serialize_ok_envelope(&self.op_world_list_snapshots())),
            "world_snapshot_machine" => {
                run_op(self, req_json, |wb, p| wb.op_world_snapshot_machine(&p))
            }
            "world_restore_machine" => {
                run_op(self, req_json, |wb, p| wb.op_world_restore_machine(&p))
            }
            "world_snapshot_cluster" => {
                run_op(self, req_json, |wb, p| wb.op_world_snapshot_cluster(&p))
            }
            "world_restore_cluster" => {
                run_op(self, req_json, |wb, p| wb.op_world_restore_cluster(&p))
            }
            "world_snapshot_chip" => run_op(self, req_json, |wb, p| wb.op_world_snapshot_chip(&p)),
            "world_restore_chip" => run_op(self, req_json, |wb, p| wb.op_world_restore_chip(&p)),
            "world_snapshot_export" => {
                run_op(self, req_json, |wb, p| wb.op_world_snapshot_export(&p))
            }
            "world_snapshot_import" => {
                run_op(self, req_json, |wb, p| wb.op_world_snapshot_import(&p, bin))
            }
            "world_serial_drain" => run_op(self, req_json, |wb, p| wb.op_world_serial_drain(&p)),
            "world_serial_write" => {
                run_op(self, req_json, |wb, p| wb.op_world_serial_write(&p, bin))
            }
            "world_frame" => run_op(self, req_json, |wb, p| wb.op_world_frame(&p)),
            "world_load_chip_image" => {
                run_op(self, req_json, |wb, p| wb.op_world_load_chip_image(&p, bin))
            }
            "set_policy" => {
                let p = parse_set_policy_params(req_json)?;
                Ok(serialize_ok_envelope(&self.op_set_policy(&p)?))
            }
            "reset" => Ok(serialize_ok_envelope(&self.op_reset())),
            other => Err(WebError::UnknownOp(other.to_string())),
        }
    }

    fn op_info(&self) -> InfoResponse {
        let isa_meta = self.isa.as_ref().map(|isa| {
            let info = isa.info();
            IsaMeta {
                language_id: info.language_id.clone(),
                arch: info.arch.to_string(),
                addr_bits: info.addr_bits,
                digest: encode_hex(&isa.spec_digest()),
            }
        });
        let policy = PolicyDto {
            decompile: self.policy.decompile.as_str(),
            allow_ir_output: self.policy.allow_ir_output,
            allow_disasm: self.policy.allow_disasm,
        };

        let mut resp = InfoResponse {
            version: crate::crate_version(),
            loaded: false,
            revision: None,
            digest: None,
            arch: None,
            endian: None,
            format: None,
            base_addr: None,
            entry_points: Vec::new(),
            function_count: 0,
            symbol_count: 0,
            segment_count: 0,
            annotation_count: 0,
            reloc_count: 0,
            isa_loaded: self.isa.is_some(),
            isa_language_id: isa_meta.as_ref().map(|m| m.language_id.clone()),
            isa_arch: isa_meta.as_ref().map(|m| m.arch.clone()),
            isa_addr_bits: isa_meta.as_ref().map(|m| m.addr_bits),
            isa_digest: isa_meta.map(|m| m.digest),
            isa_hot_isa: self.isa_hot_isa,
            isa_exec_only: self.isa_exec_only,
            emu_active: self.emu_state.emu.is_some(),
            ttd_active: self.emu_state.ttd.is_some(),
            sys_active: self.sys_state.machine.is_some(),
            world_active: self.world_state.is_active(),
            jit_smc_epoch: self.jit_state.smc_epoch(),
            policy,
            last_error: self.last_error.clone(),
        };

        if let Some(db) = &self.db {
            let view = db.view();
            let rev = view.revision();
            resp.loaded = true;
            resp.revision = Some(rev.seq);
            resp.digest = Some(rev.digest_hex());
            resp.arch = Some(view.arch().to_string());
            resp.endian = Some(view.endian().to_string());
            resp.format = self.load_report.as_ref().map(|r| r.format.to_string());
            resp.base_addr = self
                .load_report
                .as_ref()
                .map(|r| format_hex_u64(r.base_addr));
            resp.entry_points = self
                .load_report
                .as_ref()
                .map(|r| r.entry_points.iter().map(|a| format_address(*a)).collect())
                .unwrap_or_default();
            resp.function_count = view.functions().count();
            resp.symbol_count = view.symbols().count();
            resp.segment_count = view.segments().count();
            resp.annotation_count = view.annotations().count();
            resp.reloc_count = view.relocations().count();
        }
        resp
    }

    fn op_probe_binary(
        &self,
        params: &ProbeBinaryParams,
        bin: Option<&[u8]>,
    ) -> Result<ProbeResponse, WebError> {
        if let Some(raw) = bin {
            return probe_binary_bytes(raw);
        }
        let hex = params
            .bytes_hex
            .as_deref()
            .or(params.hex.as_deref())
            .ok_or_else(|| {
                WebError::invalid_param("bytes_hex", "expected binary payload or `bytes_hex`")
            })?;
        let bytes = decode_hex(hex, MAX_INPUT_BYTES)?;
        probe_binary_bytes(&bytes)
    }

    fn op_set_policy(&mut self, params: &SetPolicyParams) -> Result<PolicyDto, WebError> {
        let mut next = self.policy;
        if let Some(flag) = params.no_decompile {
            next.decompile = if flag {
                DecompilePolicy::Forbidden
            } else {
                DecompilePolicy::Allowed
            };
        }
        if let Some(flag) = params.allow_ir_output {
            next.allow_ir_output = flag;
        }
        if let Some(flag) = params.allow_disasm {
            next.allow_disasm = flag;
        }
        self.set_policy(next)?;
        Ok(PolicyDto {
            decompile: self.policy.decompile.as_str(),
            allow_ir_output: self.policy.allow_ir_output,
            allow_disasm: self.policy.allow_disasm,
        })
    }

    fn op_load_binary(
        &mut self,
        params: &LoadBinaryParams,
        bin: Option<&[u8]>,
    ) -> Result<LoadBinaryResponse, WebError> {
        let owned;
        let bytes = if let Some(raw) = bin {
            raw
        } else {
            let hex = params
                .bytes_hex
                .as_deref()
                .or(params.hex.as_deref())
                .ok_or_else(|| {
                    WebError::invalid_param(
                        "bytes_hex",
                        "expected hexadecimal string (`bytes_hex`)",
                    )
                })?;
            owned = decode_hex(hex, MAX_INPUT_BYTES)?;
            &owned
        };
        let options = build_load_options(params)?;
        self.load_binary_with_options(bytes, &options)
    }

    fn op_load_isa(
        &mut self,
        params: LoadIsaParams,
        bin: Option<&[u8]>,
    ) -> Result<LoadIsaResponse, WebError> {
        if bin.is_none() && params.slaspec.is_some() {
            return self.op_load_isa_slaspec(LoadIsaSlaspecParams {
                slaspec: params.slaspec,
                name: params.name,
                arch: params.arch,
                language_id: params.language_id,
                files: params.files,
                pspec_xml: params.pspec_xml,
                cspec_xml: params.cspec_xml,
                overlay: params.overlay,
            });
        }
        let enable_hot_isa = params.hot_isa.unwrap_or(true);
        let exec_only = params.exec_only.unwrap_or(false);
        if let Some(raw) = bin {
            return self.load_isa_gisa_with_options(raw, enable_hot_isa, exec_only);
        }
        let hex = params
            .bytes_hex
            .as_deref()
            .or(params.hex.as_deref())
            .ok_or_else(|| {
                WebError::invalid_param("bytes_hex", "expected hexadecimal .gisa string")
            })?;
        let bytes = decode_hex(hex, MAX_INPUT_BYTES)?;
        self.load_isa_gisa_with_options(&bytes, enable_hot_isa, exec_only)
    }

    fn op_load_isa_slaspec(
        &mut self,
        params: LoadIsaSlaspecParams,
    ) -> Result<LoadIsaResponse, WebError> {
        let slaspec = params
            .slaspec
            .as_deref()
            .ok_or_else(|| WebError::invalid_param("slaspec", "expected string"))?;
        let name = params.name.as_deref().unwrap_or("inline.slaspec");
        let arch = match params.arch.as_deref() {
            Some(s) => Some(parse_arch(s)?),
            None => None,
        };
        self.load_isa_slaspec_with_opts(
            name,
            slaspec,
            SlaspecLoadOpts {
                arch,
                language_id: params.language_id.as_deref(),
                files: params.files.as_ref(),
                pspec_xml: params.pspec_xml.as_deref(),
                cspec_xml: params.cspec_xml.as_deref(),
                overlay: params.overlay,
            },
        )
    }

    fn op_reset(&mut self) -> ResetResponse {
        self.db = None;
        self.isa = None;
        self.isa_hot_isa = false;
        self.isa_exec_only = false;
        self.load_report = None;
        self.overlay_comments.clear();
        self.last_error = None;
        self.cached_facts = None;
        self.pending_blob = None;
        self.lift_cache.invalidate_all();
        self.jit_state
            .reset(&mut self.emu_state, &mut self.sys_state);
        self.emu_state.clear();
        self.sys_state.clear();
        self.world_state.clear_all();
        ResetResponse { reset: true }
    }

    pub(crate) fn require_view(&self) -> Result<ProgramView, WebError> {
        self.db
            .as_ref()
            .map(ProgramDb::view)
            .ok_or(WebError::NoBinaryLoaded)
    }

    pub(crate) fn require_isa(&self) -> Result<Arc<CompiledIsa>, WebError> {
        self.isa
            .as_ref()
            .map(Arc::clone)
            .ok_or(WebError::NoIsaLoaded)
    }

    pub(crate) fn comment_at(&self, view: &ProgramView, addr: Address) -> Option<String> {
        if let Some(ann) = view.annotation(addr, DEFAULT_COMMENT_KEY) {
            return Some(ann.text.clone());
        }
        self.overlay_comments.get(&format_address(addr)).cloned()
    }

    pub(crate) fn ensure_fact_store(&mut self) -> Result<&CachedFacts, WebError> {
        self.policy.check_disasm("fact_store")?;
        self.policy.check_ir_output("fact_store")?;
        let view = self.require_view()?;
        let revision = view.revision();
        let isa_digest = self.isa.as_ref().map(|isa| isa.spec_digest());

        let is_fresh = self
            .cached_facts
            .as_ref()
            .is_some_and(|c| c.revision == revision && c.isa_digest == isa_digest);
        if is_fresh && let Some(ref cached) = self.cached_facts {
            return Ok(cached);
        }

        let (store, functions_analyzed) = if let Some(ref isa) = self.isa {
            let lifter =
                Lifter::from_compiled_isa_arc(Arc::clone(isa), Arc::clone(&self.lift_cache));
            let opt_cfg = OptConfig {
                verify_after_build: false,
                enable_egraph: false,
                ..OptConfig::default()
            };
            let mut mids: Vec<MidFunc> = Vec::new();
            let mut funcs: Vec<_> = view.functions().collect();
            funcs.sort_by_key(|f| (f.entry, f.id));
            for func in funcs {
                if mids.len() >= MAX_FACT_FUNCTIONS {
                    break;
                }
                if classify_exemption(func, &view).is_some() {
                    continue;
                }
                let is_exec = view
                    .segment_at(func.entry)
                    .is_some_and(|s| s.perms.contains(Perms::EXECUTE));
                if !is_exec {
                    continue;
                }
                let Ok(lifted) = lift_function(&lifter, &view, func.entry, None) else {
                    continue;
                };
                if lifted.blocks.is_empty() {
                    continue;
                }
                if let Ok(mid) = build_mid_func(&lifted, isa, &view, &opt_cfg) {
                    mids.push(mid);
                }
            }
            let analyzed = mids.len();
            let pairs: Vec<(&MidFunc, Option<&DecompileOutput>)> =
                mids.iter().map(|m| (m, None)).collect();
            (extract_facts_with_isa(&view, Some(isa), &pairs), analyzed)
        } else {
            (extract_facts_with_isa(&view, None, &[]), 0)
        };

        self.cached_facts = Some(CachedFacts {
            revision,
            isa_digest,
            functions_analyzed,
            store,
        });
        match self.cached_facts.as_ref() {
            Some(cached) => Ok(cached),
            None => Err(WebError::InvalidRequest(
                "fact cache unexpectedly empty".to_string(),
            )),
        }
    }
}

pub(crate) fn default_space_id(db: &ProgramDb) -> gndli_core::AddressSpaceId {
    db.default_space().map_or(DEFAULT_RAM_SPACE, |s| s.id)
}

fn run_op<P, R>(
    wb: &mut Workbench,
    req_json: &str,
    handler: impl FnOnce(&mut Workbench, P) -> Result<R, WebError>,
) -> Result<String, WebError>
where
    P: Default + DeserializeOwned,
    R: Serialize,
{
    let params: P = parse_rpc_params(req_json)?;
    Ok(serialize_ok_envelope(&handler(wb, params)?))
}

/// Reject SLEIGH `@include` directives (matching `wazabin-sleigh`'s preprocessor line scan)
/// so inline specifications cannot read host filesystem paths on native targets.
fn contains_include_directive(slaspec: &str) -> bool {
    slaspec.split(['\n', '\r']).any(|raw_line| {
        let trimmed = raw_line.trim_start();
        let code = trimmed.split('#').next().unwrap_or("");
        code.len() >= INCLUDE_DIRECTIVE_LEN
            && code.as_bytes()[..INCLUDE_DIRECTIVE_LEN].eq_ignore_ascii_case(b"@include")
    })
}

/// Verify that a virtual `.slaspec` / `.sinc` path is strictly relative without traversal segments.
fn is_safe_virtual_path(path: &str) -> bool {
    if path.is_empty()
        || path.trim() != path
        || path.starts_with('/')
        || path.starts_with('\\')
        || path.contains('\\')
        || path.contains(':')
        || path.chars().any(char::is_control)
    {
        return false;
    }
    path.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

/// Verify that every `@include` directive across all in-memory virtual files resolves strictly to
/// another key already present in `all_files`, preventing host filesystem fallback reads.
fn validate_in_memory_includes(all_files: &BTreeMap<String, String>) -> Result<(), WebError> {
    for (file_path, content) in all_files {
        let parent_dir = file_path.rsplit_once('/').map_or("", |(dir, _)| dir);
        for raw_line in content.split(['\n', '\r']) {
            let trimmed = raw_line.trim_start();
            let code = trimmed.split('#').next().unwrap_or("");
            if code.len() < INCLUDE_DIRECTIVE_LEN
                || !code.as_bytes()[..INCLUDE_DIRECTIVE_LEN].eq_ignore_ascii_case(b"@include")
            {
                continue;
            }
            let raw_rest = code[INCLUDE_DIRECTIVE_LEN..].trim();
            let target = raw_rest.trim_matches('"');
            if !is_safe_virtual_path(target) {
                return Err(WebError::invalid_param(
                    "slaspec",
                    format!("unsafe `@include` target `{target}` in `{file_path}`"),
                ));
            }
            let resolved = if parent_dir.is_empty() {
                target.to_string()
            } else {
                format!("{parent_dir}/{target}")
            };
            if !all_files.contains_key(&resolved) {
                return Err(WebError::invalid_param(
                    "slaspec",
                    format!("`@include` target `{resolved}` missing from `files` map"),
                ));
            }
        }
    }
    Ok(())
}

fn build_load_options(dto: &LoadBinaryParams) -> Result<LoadOptions, WebError> {
    let mut opts = LoadOptions::default();
    if let Some(v) = dto.base_addr.as_ref().or(dto.base.as_ref()) {
        opts.base_addr = Some(v.into_u64("base")?);
    }
    if let Some(ref arch_str) = dto.arch
        && !arch_str.trim().is_empty()
    {
        opts.arch = Some(parse_arch(arch_str)?);
    }
    if let Some(ref endian_str) = dto.endian
        && !endian_str.trim().is_empty()
    {
        opts.endian = Some(parse_endian(endian_str)?);
    }
    if let Some(ref fmt_str) = dto.format
        && !fmt_str.trim().is_empty()
    {
        opts.format_override = Some(parse_format(fmt_str)?);
    }
    if let Some(load_dwarf) = dto.load_dwarf {
        opts.load_dwarf = load_dwarf;
    }
    if let Some(ref entries) = dto.entry_points {
        for v in entries {
            opts.entry_points.push(v.into_u64("entry_points")?);
        }
    }
    Ok(opts)
}

fn parse_format(raw: &str) -> Result<BinaryFormat, WebError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "elf" => Ok(BinaryFormat::Elf),
        "pe" => Ok(BinaryFormat::Pe),
        "macho" | "mach-o" | "mach_o" => Ok(BinaryFormat::MachO),
        "raw" => Ok(BinaryFormat::Raw),
        _ => Err(WebError::invalid_param(
            "format",
            format!("expected `elf`, `pe`, `macho`, or `raw`, got `{raw}`"),
        )),
    }
}
