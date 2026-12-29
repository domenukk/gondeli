//! `CompiledIsa`, `IsaInfo`, and `CONTRACT_W1` invariant enforcement.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use serde::{Deserialize, Serialize};

use crate::asm::sleigh_index::SleighAsmIndex;
use crate::backend::{Decoder, RawDecoded, SleighBackend};
use crate::cache::{
    CachedBackendOwned, CachedBackendRef, CachedIsaEnvelopeRef, RecordedCompilerId,
    compute_spec_digest, decode_envelope, encode_envelope,
};
use crate::context::{ContextFieldDef, ContextState, default_context_from_fields, noflow_mask};
use crate::error::SleighError;
use crate::hash::{CtorKey, CtorSemanticHash, combine_ctor_semantic_hashes};
use crate::hot_isa::HotIsaDecoder;
use crate::model::{
    CallingConvSpec, CompilerSpec, DecodedInst, PcodeOp, ProcessorSpec, RegisterMap, SpaceDef,
    UserOpId,
};
use crate::overlay::{CallFixup, CallOtherFixup, ExecutionFidelity, SystemOverlaySpec};
pub use crate::registry::{LanguageRegistry, RegistryLoadOptions, infer_arch_id};
use crate::sla_v4::{CompiledSleighTables, RootLutOffsets, SLA_V4_BACKEND_TAG, SlaV4Backend};
use crate::wazabin::{WAZABIN_BACKEND_TAG, WazabinBackend};

/// Static architectural metadata exposed by [`Decoder::isa_info`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaInfo {
    /// Optional language identifier (e.g. `x86:LE:64:default`).
    pub language_id: String,
    /// High-level architecture classification.
    pub arch: ArchId,
    /// Default byte order.
    pub endian: Endianness,
    /// Address width of the default space in bits.
    pub addr_bits: u32,
    /// All address spaces sorted by `AddressSpaceId`.
    pub spaces: Vec<SpaceDef>,
    /// Default code/data address space.
    pub default_space: AddressSpaceId,
    /// Constant address space (for immediates and relative branch offsets).
    pub const_space: AddressSpaceId,
    /// Register address space (if declared; falls back to `default_space`).
    pub register_space: AddressSpaceId,
    /// Unique temporary address space (if declared; falls back to `default_space`).
    pub unique_space: AddressSpaceId,
    /// Sorted register map supporting alias and overlap queries.
    pub registers: RegisterMap,
    /// Context register bitfields.
    pub context_fields: Vec<ContextFieldDef>,
    /// `define pcodeop` userop names indexed by `UserOpId.0`.
    pub user_ops: Vec<String>,
    /// Program counter register name (from `.pspec` if loaded).
    pub program_counter: Option<String>,
    /// Stack pointer register name (from `.cspec` if loaded).
    pub stack_pointer: Option<String>,
    /// Default decode context seeded from field defaults and `.pspec` `<context_set>`.
    pub default_context: ContextState,
    /// Bitmask of all `noflow` context fields.
    pub noflow_mask: ContextState,
    /// Conservative maximum single-instruction fetch length in bytes.
    pub max_inst_len: u8,
    /// Base offset for `unique` temporaries.
    pub unique_base: u64,
    /// Bitmask for `unique` packet isolation (`0` for Wave 1 ISAs).
    pub unique_mask: u32,
}

impl IsaInfo {
    /// Looks up a space definition by ID.
    pub fn space(&self, id: AddressSpaceId) -> Option<&SpaceDef> {
        match self.spaces.binary_search_by_key(&id, |s| s.id) {
            Ok(idx) => Some(&self.spaces[idx]),
            Err(_insert_pos) => None,
        }
    }

    /// Looks up a space definition by name.
    pub fn space_by_name(&self, name: &str) -> Option<&SpaceDef> {
        self.spaces.iter().find(|s| s.name == name)
    }

    /// Looks up a context field definition by name.
    pub fn context_field(&self, name: &str) -> Option<&ContextFieldDef> {
        self.context_fields.iter().find(|f| f.name == name)
    }

    /// Returns the name of `user_op`, if valid.
    pub fn user_op_name(&self, user_op: UserOpId) -> Option<&str> {
        self.user_ops.get(user_op.0 as usize).map(String::as_str)
    }

    /// Returns the program counter varnode, if declared and resolvable.
    pub fn pc_varnode(&self) -> Option<Varnode> {
        self.program_counter
            .as_deref()
            .and_then(|name| self.registers.varnode_by_name(name))
    }

    /// Returns the stack pointer varnode, if declared and resolvable.
    pub fn sp_varnode(&self) -> Option<Varnode> {
        self.stack_pointer
            .as_deref()
            .and_then(|name| self.registers.varnode_by_name(name))
    }

    /// Helper that sets a named context field on `ctx`.
    pub fn set_context_field(
        &self,
        ctx: &mut ContextState,
        name: &str,
        value: u64,
    ) -> Result<(), SleighError> {
        let field = self
            .context_field(name)
            .ok_or_else(|| SleighError::UnknownContextField(name.to_string()))?;
        ctx.set(field, value)
    }

    /// Helper that reads a named context field from `ctx`.
    pub fn get_context_field(&self, ctx: ContextState, name: &str) -> Result<u64, SleighError> {
        let field = self
            .context_field(name)
            .ok_or_else(|| SleighError::UnknownContextField(name.to_string()))?;
        ctx.get(field)
    }
}

/// Complete deterministic metadata serialized alongside a compiled backend.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IsaMetadata {
    pub info: IsaInfo,
    pub overlay: SystemOverlaySpec,
    pub processor_spec: Option<ProcessorSpec>,
    pub compiler_spec: Option<CompilerSpec>,
    pub tracked_regs: BTreeMap<Varnode, u64>,
    pub calling_convs: BTreeMap<String, CallingConvSpec>,
    pub default_calling_conv: Option<String>,
    pub call_fixups: Vec<CallFixup>,
    pub call_other_fixups: Vec<CallOtherFixup>,
}

const fn default_true() -> bool {
    true
}

/// Optional build configuration when compiling or loading a SLEIGH specification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompileConfig {
    /// Logical language ID (defaults to filename stem when empty).
    #[serde(default)]
    pub language_id: String,
    /// Architecture classification (`Custom(0)` if omitted).
    #[serde(default)]
    pub arch: Option<ArchId>,
    /// Preprocessor `@define` macros.
    #[serde(default)]
    pub defines: BTreeMap<String, String>,
    /// Optional parsed `.pspec` metadata.
    #[serde(default)]
    pub processor_spec: Option<ProcessorSpec>,
    /// Optional parsed `.cspec` metadata.
    #[serde(default)]
    pub compiler_spec: Option<CompilerSpec>,
    /// Optional system overlay (defaults to `SystemOverlaySpec::default_overlay_for(arch)`).
    #[serde(default)]
    pub overlay: Option<SystemOverlaySpec>,
    /// Explicit endianness override (e.g. from `.ldefs`).
    #[serde(default)]
    pub endian_override: Option<Endianness>,
    /// When `true` (default), prefer a sibling precompiled `.sla` v4 file when available.
    #[serde(default = "default_true")]
    pub prefer_sla: bool,
    /// When `true`, skip constructing and storing display print pieces (P-Code only).
    #[serde(default)]
    pub exec_only: bool,
    /// When `true`, invoke the fast `hot_isa` pre-decoder before SLEIGH (default `true` for
    /// [`CompiledIsa::from_sla_bytes_exec_only`], opt-in `false` for full decode).
    #[serde(default)]
    pub enable_hot_isa: bool,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            language_id: String::new(),
            arch: None,
            defines: BTreeMap::new(),
            processor_spec: None,
            compiler_spec: None,
            overlay: None,
            endian_override: None,
            prefer_sla: true,
            exec_only: false,
            enable_hot_isa: false,
        }
    }
}

impl CompileConfig {
    /// Returns a configuration optimized for fast execution/lifting (P-Code only, `hot_isa` on).
    #[must_use]
    pub fn fast_exec() -> Self {
        Self {
            exec_only: true,
            enable_hot_isa: true,
            ..Self::default()
        }
    }

    /// Returns a copy of this configuration with `enable_hot_isa` updated.
    #[must_use]
    pub const fn with_hot_isa(mut self, enable: bool) -> Self {
        self.enable_hot_isa = enable;
        self
    }

    /// Returns a copy of this configuration with `exec_only` updated.
    #[must_use]
    pub const fn with_exec_only(mut self, enable: bool) -> Self {
        self.exec_only = enable;
        self
    }
}

/// Compiled, immutable, thread-safe (`Send + Sync`), `Arc`-shareable SLEIGH ISA.
#[derive(Clone)]
pub struct CompiledIsa {
    backend: Arc<dyn SleighBackend>,
    meta: Arc<IsaMetadata>,
    hot_isa: Option<Arc<HotIsaDecoder>>,
    long_mode_field: Option<ContextFieldDef>,
    exec_only: bool,
    compiler_id: RecordedCompilerId,
    spec_digest: [u8; 32],
    asm_index: Arc<OnceLock<SleighAsmIndex>>,
}

impl std::fmt::Debug for CompiledIsa {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledIsa")
            .field("language_id", &self.meta.info.language_id)
            .field("arch", &self.meta.info.arch)
            .field("backend", &self.backend.backend_tag())
            .field("spaces", &self.meta.info.spaces.len())
            .field("registers", &self.meta.info.registers.len())
            .field("user_ops", &self.meta.info.user_ops.len())
            .finish_non_exhaustive()
    }
}

impl CompiledIsa {
    /// Loads a precompiled Ghidra `.sla` v4 specification from raw bytes.
    ///
    /// Works identically on native hosts and `wasm32-unknown-unknown`.
    pub fn from_sla_bytes(bytes: &[u8], config: CompileConfig) -> Result<Self, SleighError> {
        let backend = SlaV4Backend::from_sla_bytes_with_options(bytes, config.exec_only)?;
        Self::assemble(Arc::new(backend), "sla_v4".to_string(), config)
    }

    /// Loads a precompiled Ghidra `.sla` v4 specification in execution-only mode (skipping
    /// display print pieces and enabling the fast `hot_isa` pre-decoder by default).
    pub fn from_sla_bytes_exec_only(
        bytes: &[u8],
        mut config: CompileConfig,
    ) -> Result<Self, SleighError> {
        config.exec_only = true;
        config.enable_hot_isa = true;
        Self::from_sla_bytes(bytes, config)
    }

    /// Loads a precompiled Ghidra `.sla` v4 specification file from disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_sla_path(path: &Path, config: CompileConfig) -> Result<Self, SleighError> {
        let bytes = std::fs::read(path)?;
        let backend = SlaV4Backend::from_sla_bytes_with_options(&bytes, config.exec_only)?;
        let default_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("sla_v4")
            .to_string();
        Self::assemble(Arc::new(backend), default_id, config)
    }

    /// Compiles a `.slaspec` file from disk using `config`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_slaspec_path(path: &Path, config: CompileConfig) -> Result<Self, SleighError> {
        let backend = WazabinBackend::compile_from_path(path, &config.defines)?;
        let default_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom")
            .to_string();
        Self::assemble(Arc::new(backend), default_id, config)
    }

    /// Compiles a `.slaspec` from an in-memory map of virtual path -> source text.
    ///
    /// Works identically on native hosts and `wasm32-unknown-unknown`.
    pub fn from_sources(
        root_path: &str,
        files: &BTreeMap<String, String>,
        config: CompileConfig,
    ) -> Result<Self, SleighError> {
        let backend = WazabinBackend::compile_from_sources(root_path, files, &config.defines)?;
        let default_id = root_path
            .rsplit('/')
            .next()
            .unwrap_or(root_path)
            .trim_end_matches(".slaspec")
            .to_string();
        Self::assemble(Arc::new(backend), default_id, config)
    }

    /// Convenience constructor compiling a single self-contained `.slaspec` string.
    pub fn from_slaspec_str(
        name: &str,
        source: &str,
        config: CompileConfig,
    ) -> Result<Self, SleighError> {
        let mut files = BTreeMap::new();
        files.insert(name.to_string(), source.to_string());
        Self::from_sources(name, &files, config)
    }

    pub(crate) fn assemble(
        backend: Arc<dyn SleighBackend>,
        default_language_id: String,
        config: CompileConfig,
    ) -> Result<Self, SleighError> {
        let arch = config.arch.unwrap_or(ArchId::Custom(0));
        let language_id = if config.language_id.is_empty() {
            default_language_id
        } else {
            config.language_id
        };
        let endian = config.endian_override.unwrap_or({
            if backend.is_big_endian() {
                Endianness::Big
            } else {
                Endianness::Little
            }
        });
        let big_endian = endian == Endianness::Big;

        let mut spaces = backend.spaces().to_vec();
        for sp in &mut spaces {
            sp.big_endian = big_endian;
        }
        spaces.sort_by_key(|s| s.id);

        let default_space = backend.default_space();
        let const_space = spaces
            .iter()
            .find(|s| s.kind == AddressSpaceKind::Constant)
            .map_or(AddressSpaceId(0), |s| s.id);
        let register_space = spaces
            .iter()
            .find(|s| s.kind == AddressSpaceKind::Register)
            .map_or(default_space, |s| s.id);
        let unique_space = spaces
            .iter()
            .find(|s| s.kind == AddressSpaceKind::Unique)
            .map_or(default_space, |s| s.id);
        let addr_bits = spaces
            .iter()
            .find(|s| s.id == default_space)
            .map_or(64, |s| u32::from(s.addr_bytes) * 8);

        let mut registers = RegisterMap::new(register_space, backend.registers().to_vec());
        let mut context_fields = backend.context_fields().to_vec();
        context_fields.sort_by(|a, b| {
            (a.low_bit, a.high_bit, a.name.as_str()).cmp(&(b.low_bit, b.high_bit, b.name.as_str()))
        });
        let mut default_context = default_context_from_fields(&context_fields)?;
        let noflow = noflow_mask(&context_fields)?;

        let mut program_counter = None;
        let mut tracked_regs = BTreeMap::new();
        if let Some(pspec) = &config.processor_spec {
            program_counter = pspec.program_counter.clone();
            for (alias, canonical) in &pspec.register_aliases {
                let _added = registers.add_alias(alias.clone(), canonical);
            }
            for entry in &pspec.context_set {
                if let Some(field) = context_fields.iter_mut().find(|f| f.name == entry.name) {
                    field.default_value = entry.value;
                    default_context.set(field, entry.value)?;
                }
            }
            for entry in &pspec.tracked_set {
                if let Some(vn) = registers.varnode_by_name(&entry.name) {
                    tracked_regs.insert(vn, entry.value);
                }
            }
        }

        let mut stack_pointer = None;
        let mut calling_convs = BTreeMap::new();
        let mut default_calling_conv = None;
        let mut call_fixups = Vec::new();
        let mut call_other_fixups = Vec::new();
        if let Some(cspec) = &config.compiler_spec {
            stack_pointer = cspec.stack_pointer.as_ref().map(|sp| sp.register.clone());
            calling_convs = cspec.prototypes.clone();
            default_calling_conv = cspec.default_proto.as_ref().map(|p| p.name.clone());
            call_fixups = cspec.call_fixups.clone();
            call_other_fixups = cspec.call_other_fixups.clone();
        }

        let overlay = config
            .overlay
            .unwrap_or_else(|| SystemOverlaySpec::default_overlay_for(arch));

        let max_inst_len = match arch {
            ArchId::X86 | ArchId::X86_64 => 15,
            ArchId::Aarch64 | ArchId::Arm | ArchId::Thumb | ArchId::Riscv32 | ArchId::Riscv64 => 4,
            _ => backend.max_inst_len(),
        };

        let mut user_ops = backend.user_ops().to_vec();
        crate::hot_isa::riscv64_rvv::register_user_op(arch, endian, addr_bits, &mut user_ops);

        let info = IsaInfo {
            language_id,
            arch,
            endian,
            addr_bits,
            spaces,
            default_space,
            const_space,
            register_space,
            unique_space,
            registers,
            context_fields,
            user_ops,
            program_counter,
            stack_pointer,
            default_context,
            noflow_mask: noflow,
            max_inst_len,
            unique_base: backend.unique_base(),
            unique_mask: backend.unique_mask(),
        };

        let meta = IsaMetadata {
            info,
            overlay,
            processor_spec: config.processor_spec,
            compiler_spec: config.compiler_spec,
            tracked_regs,
            calling_convs,
            default_calling_conv,
            call_fixups,
            call_other_fixups,
        };

        let exec_only = config.exec_only || backend.is_exec_only();
        let hot_isa =
            HotIsaDecoder::build_for_config(&meta.info, config.enable_hot_isa).map(Arc::new);
        let long_mode_field = (meta.info.arch == ArchId::X86_64)
            .then(|| meta.info.context_field("longMode").cloned())
            .flatten();
        let base_digest =
            compute_spec_digest(backend.backend_tag(), &backend.spec_fingerprint(), &meta)?;
        let spec_digest = finalize_spec_digest(base_digest, exec_only);
        Ok(Self {
            backend,
            meta: Arc::new(meta),
            hot_isa,
            long_mode_field,
            exec_only,
            compiler_id: RecordedCompilerId::Default,
            spec_digest,
            asm_index: Arc::new(OnceLock::new()),
        })
    }

    /// Returns a cloned `CompiledIsa` sharing the compiled backend, with `overlay`
    /// attached and `spec_digest` recomputed.
    pub fn with_overlay(&self, overlay: SystemOverlaySpec) -> Result<Self, SleighError> {
        let mut meta = (*self.meta).clone();
        meta.overlay = overlay;
        let base_digest = compute_spec_digest(
            self.backend.backend_tag(),
            &self.backend.spec_fingerprint(),
            &meta,
        )?;
        let spec_digest = finalize_spec_digest(base_digest, self.exec_only);
        Ok(Self {
            backend: Arc::clone(&self.backend),
            meta: Arc::new(meta),
            hot_isa: self.hot_isa.as_ref().map(Arc::clone),
            long_mode_field: self.long_mode_field.clone(),
            exec_only: self.exec_only,
            compiler_id: self.compiler_id.clone(),
            spec_digest,
            asm_index: Arc::clone(&self.asm_index),
        })
    }

    /// Returns a cloned `CompiledIsa` sharing the compiled backend with `hot_isa` toggled.
    #[must_use]
    pub fn with_hot_isa(&self, enable: bool) -> Self {
        let hot_isa = if self.hot_isa_enabled() == enable {
            self.hot_isa.as_ref().map(Arc::clone)
        } else {
            HotIsaDecoder::build_for_config(&self.meta.info, enable).map(Arc::new)
        };
        Self {
            backend: Arc::clone(&self.backend),
            meta: Arc::clone(&self.meta),
            hot_isa,
            long_mode_field: self.long_mode_field.clone(),
            exec_only: self.exec_only,
            compiler_id: self.compiler_id.clone(),
            spec_digest: self.spec_digest,
            asm_index: Arc::clone(&self.asm_index),
        }
    }

    /// Returns a cloned `CompiledIsa` sharing the compiled backend with `exec_only` enabled
    /// (display strings suppressed on decode and `spec_digest` domain-separated accordingly).
    #[must_use]
    pub fn as_exec_only(&self) -> Self {
        if self.exec_only {
            return self.clone();
        }
        Self {
            backend: Arc::clone(&self.backend),
            meta: Arc::clone(&self.meta),
            hot_isa: self.hot_isa.as_ref().map(Arc::clone),
            long_mode_field: self.long_mode_field.clone(),
            exec_only: true,
            compiler_id: self.compiler_id.clone(),
            spec_digest: finalize_spec_digest(self.spec_digest, true),
            asm_index: Arc::clone(&self.asm_index),
        }
    }

    /// Serializes this compiled ISA (pre-parsed backend + metadata + overlay + decode flags)
    /// into a single-layer, versioned, BLAKE3-checksummed byte blob.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SleighError> {
        let backend_tag = self.backend.backend_tag();
        if let Some(tables) = self.backend.sla_tables() {
            let envelope = CachedIsaEnvelopeRef {
                backend_tag,
                spec_digest: self.spec_digest,
                exec_only: self.exec_only,
                enable_hot_isa: self.hot_isa_enabled(),
                metadata: self.meta.as_ref(),
                backend: CachedBackendRef::SlaV4(tables.as_ref()),
            };
            return encode_envelope(&envelope, &self.compiler_id);
        }
        let backend_bytes = self.backend.serialize_backend()?;
        let envelope = CachedIsaEnvelopeRef {
            backend_tag,
            spec_digest: self.spec_digest,
            exec_only: self.exec_only,
            enable_hot_isa: self.hot_isa.is_some(),
            metadata: self.meta.as_ref(),
            backend: CachedBackendRef::Wazabin(&backend_bytes),
        };
        encode_envelope(&envelope, &self.compiler_id)
    }

    /// Restores a compiled ISA from a blob produced by [`Self::to_bytes`], rejecting
    /// corrupted checksums, unknown versions, or unsupported backends, and preserving
    /// `exec_only`, `hot_isa`, and recorded `compiler_id` settings with a single BLAKE3 check.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SleighError> {
        let decoded = decode_envelope(bytes)?;
        let mut envelope = decoded.envelope;
        let backend: Arc<dyn SleighBackend> =
            match (envelope.backend_tag.as_str(), envelope.backend) {
                (WAZABIN_BACKEND_TAG, CachedBackendOwned::Wazabin(raw)) => {
                    Arc::new(WazabinBackend::from_bytes(&raw)?)
                }
                (SLA_V4_BACKEND_TAG, CachedBackendOwned::SlaV4(tables)) => {
                    Arc::new(SlaV4Backend::from_tables(*tables)?)
                }
                (other, _) => return Err(SleighError::UnsupportedBackend(other.to_string())),
            };
        let info = &mut envelope.metadata.info;
        crate::hot_isa::riscv64_rvv::register_user_op(
            info.arch,
            info.endian,
            info.addr_bits,
            &mut info.user_ops,
        );
        let exec_only = envelope.exec_only || backend.is_exec_only();
        let hot_isa =
            HotIsaDecoder::build_for_config(&envelope.metadata.info, envelope.enable_hot_isa)
                .map(Arc::new);
        let long_mode_field = (envelope.metadata.info.arch == ArchId::X86_64)
            .then(|| envelope.metadata.info.context_field("longMode").cloned())
            .flatten();
        Ok(Self {
            backend,
            meta: Arc::new(envelope.metadata),
            hot_isa,
            long_mode_field,
            exec_only,
            compiler_id: decoded.compiler_id,
            spec_digest: envelope.spec_digest,
            asm_index: Arc::new(OnceLock::new()),
        })
    }

    /// Restores a compiled ISA from a `.gisa` blob and explicitly sets `hot_isa` state.
    pub fn from_bytes_with_hot_isa(bytes: &[u8], enable: bool) -> Result<Self, SleighError> {
        let isa = Self::from_bytes(bytes)?;
        Ok(isa.with_hot_isa(enable))
    }

    /// Returns static architectural metadata.
    pub fn info(&self) -> &IsaInfo {
        &self.meta.info
    }

    /// Returns the wire-format identifier of the active SLEIGH backend.
    #[must_use]
    pub fn backend_tag(&self) -> &'static str {
        self.backend.backend_tag()
    }

    /// Returns the default decode context state.
    pub fn default_context(&self) -> ContextState {
        self.meta.info.default_context
    }

    /// Returns the register map.
    pub fn registers(&self) -> &RegisterMap {
        &self.meta.info.registers
    }

    /// Returns the `define pcodeop` names indexed by `UserOpId.0`.
    pub fn user_ops(&self) -> &[String] {
        &self.meta.info.user_ops
    }

    /// Returns the attached system overlay specification.
    pub fn overlay(&self) -> &SystemOverlaySpec {
        &self.meta.overlay
    }

    /// Returns the honest [`ExecutionFidelity`] for `user_op` (defaulting to `Unmodeled`).
    pub fn user_op_fidelity(&self, user_op: UserOpId) -> ExecutionFidelity {
        match self.meta.info.user_op_name(user_op) {
            Some(name) => self.meta.overlay.fidelity_of(name),
            None => ExecutionFidelity::Unmodeled,
        }
    }

    /// Returns initial tracked-register assumptions from `.pspec` `<tracked_set>`.
    pub fn tracked_regs(&self) -> &BTreeMap<Varnode, u64> {
        &self.meta.tracked_regs
    }

    /// Returns the parsed `.pspec`, if attached.
    pub fn processor_spec(&self) -> Option<&ProcessorSpec> {
        self.meta.processor_spec.as_ref()
    }

    /// Returns the parsed `.cspec`, if attached.
    pub fn compiler_spec(&self) -> Option<&CompilerSpec> {
        self.meta.compiler_spec.as_ref()
    }

    /// Returns the explicit compiler ID recorded when this ISA was loaded, or `None` when
    /// loaded with the default compiler, built directly, or decoded from a legacy `flags == 0` blob.
    #[must_use]
    pub fn compiler_id(&self) -> Option<&str> {
        self.compiler_id.as_deref()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_compiler_id(mut self, compiler_id: Option<&str>) -> Self {
        self.compiler_id = RecordedCompilerId::from_option(compiler_id);
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn matches_cached_compiler_id(&self, requested: Option<&str>) -> bool {
        self.compiler_id.matches_requested(requested)
    }

    /// Returns all calling convention prototypes keyed by name.
    pub fn calling_convs(&self) -> &BTreeMap<String, CallingConvSpec> {
        &self.meta.calling_convs
    }

    /// Returns the default calling convention prototype, if any.
    pub fn default_calling_conv(&self) -> Option<&CallingConvSpec> {
        self.meta
            .default_calling_conv
            .as_deref()
            .and_then(|name| self.meta.calling_convs.get(name))
    }

    /// Returns parsed `.cspec` call fixups.
    pub fn call_fixups(&self) -> &[CallFixup] {
        &self.meta.call_fixups
    }

    /// Returns parsed `.cspec` `CALLOTHER` fixups.
    pub fn call_other_fixups(&self) -> &[CallOtherFixup] {
        &self.meta.call_other_fixups
    }

    /// Returns the underlying context register width in bytes.
    pub fn context_len(&self) -> usize {
        self.backend.context_len()
    }

    /// Returns the canonical 256-bit digest.
    pub fn spec_digest(&self) -> [u8; 32] {
        self.spec_digest
    }

    /// Returns `true` when loaded in execution-only mode (display formatting skipped).
    #[must_use]
    pub const fn is_exec_only(&self) -> bool {
        self.exec_only
    }

    /// Returns a cloned `Arc` handle to the decoded `.sla` v4 tables (`O(1)`), or `None`
    /// when backed by a `.slaspec` compiler backend.
    #[must_use]
    pub fn sla_tables(&self) -> Option<Arc<CompiledSleighTables>> {
        self.backend.sla_tables()
    }

    pub(crate) fn sleigh_asm_index(&self) -> Result<&SleighAsmIndex, SleighError> {
        let Some(tables) = self.backend.sla_tables() else {
            return Err(SleighError::UnsupportedSpec(
                "inverse assembler requires a .sla v4 / .gisa-backed CompiledIsa".to_string(),
            ));
        };
        if self.exec_only || tables.is_exec_only() {
            return Err(SleighError::UnsupportedSpec(
                "inverse assembler requires display tables (exec_only ISA unsupported)".to_string(),
            ));
        }
        Ok(self
            .asm_index
            .get_or_init(|| SleighAsmIndex::build(tables.spec())))
    }

    /// Returns `true` when the fast `hot_isa` pre-decoder is active for this ISA.
    #[must_use]
    pub fn hot_isa_enabled(&self) -> bool {
        self.hot_isa.as_ref().is_some_and(|h| h.is_hot_enabled())
    }

    /// Attempts to decode one instruction strictly via the `hot_isa` pre-decoder, returning
    /// `None` if `hot_isa` is disabled or does not handle the opcode/context.
    #[must_use]
    pub fn decode_hot_only(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Option<DecodedInst> {
        let hot = self.hot_isa.as_ref().filter(|h| h.is_hot_enabled())?;
        hot.decode(addr, bytes, ctx, self.exec_only)
    }

    /// Returns `(context_entry_count, stage2_page_count)` for the `.sla` v4 2-stage root LUT.
    #[must_use]
    pub fn root_lut_stats(&self) -> Option<(usize, usize)> {
        self.backend.root_lut_stats()
    }

    /// Returns the instruction byte offsets indexed by each context entry of the `.sla` v4 root LUT.
    #[must_use]
    pub fn root_lut_offsets(&self) -> Vec<RootLutOffsets> {
        self.backend
            .sla_tables()
            .map_or_else(Vec::new, |t| t.root_lut_offsets())
    }

    /// Verifies that any accelerated root LUT matches raw decision-tree dispatch at `(bytes, ctx)`.
    #[must_use]
    pub fn verify_root_lut_at(&self, bytes: &[u8], ctx: ContextState) -> Option<bool> {
        self.backend.verify_root_lut_at(bytes, ctx)
    }

    /// Computes deterministic per-constructor semantic hashes (independent of display print pieces).
    #[must_use]
    pub fn ctor_semantic_hashes(&self) -> BTreeMap<(u32, u32), CtorSemanticHash> {
        self.backend.ctor_semantic_hashes()
    }

    /// Returns the ordered [`CtorKey`]s matched while decoding one instruction (bypassing `hot_isa`),
    /// or `None` when the backend does not expose constructor keys or decoding fails.
    #[must_use]
    pub fn matched_constructors(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Option<Vec<CtorKey>> {
        if bytes.is_empty() {
            return None;
        }
        let slice = match self.meta.info.arch {
            ArchId::X86 | ArchId::X86_64 if bytes.len() > 15 => &bytes[..15],
            _ => bytes,
        };
        self.backend.matched_constructors(addr, slice, ctx)
    }

    /// Computes a single 256-bit semantic digest across all constructors (ignoring display pieces).
    #[must_use]
    pub fn spec_semantic_digest(&self) -> [u8; 32] {
        combine_ctor_semantic_hashes(&self.ctor_semantic_hashes())
    }

    /// Decodes one instruction at `addr` from `bytes` under `ctx`, enforcing every
    /// `CONTRACT_W1` §3 invariant and normalizing `noflow` context clearing.
    pub fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        if bytes.is_empty() {
            return Err(SleighError::NoMatch { addr, available: 0 });
        }
        let slice = match self.meta.info.arch {
            ArchId::X86 | ArchId::X86_64 if bytes.len() > 15 => &bytes[..15],
            _ => bytes,
        };
        if let Some(ref hot) = self.hot_isa
            && let Some(inst) = hot.decode(addr, slice, ctx, self.exec_only)
        {
            return Ok(inst);
        }
        let is_x64_long = self
            .long_mode_field
            .as_ref()
            .is_some_and(|field| ctx.get(field).is_ok_and(|v| v == 1));
        if is_x64_long && crate::x86_quirks::x64_is_invalid_legacy_opcode(slice) {
            return Err(SleighError::NoMatch {
                addr,
                available: slice.len(),
            });
        }
        let mut raw = match self.backend.decode_raw(addr, slice, ctx) {
            Ok(r) => r,
            Err(SleighError::NoMatch { .. }) if is_x64_long => {
                if let Some(fixed) = crate::x86_quirks::decode_x64_movsxd_with_addrsize(
                    self.backend.as_ref(),
                    addr,
                    slice,
                    ctx,
                )? {
                    fixed
                } else {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: slice.len(),
                    });
                }
            }
            Err(err) => return Err(err),
        };
        if matches!(self.meta.info.arch, ArchId::X86 | ArchId::X86_64) {
            crate::x86_quirks::patch_x86_bsf_bsr_zero_dest(
                &mut raw.ops,
                &self.meta.info,
                slice,
                is_x64_long,
            );
        }
        if matches!(self.meta.info.arch, ArchId::Riscv32 | ArchId::Riscv64) {
            crate::hot_isa::riscv64_rvc::patch_rvc_indirect_branch(
                &mut raw.ops,
                &self.meta.info,
                slice,
                raw.len,
            );
        }
        if self.meta.info.arch == ArchId::Aarch64 && slice.len() >= 4 {
            let word = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            // Upstream Ghidra 12.2 `AARCH64base.sinc:5726` emits `*(addrReg + 4) = Rt2_GPR64`
            // for 64-bit `STLXP Ws, Xt1, Xt2, [Xn]` instead of `addrReg + 8`.
            if (word & 0xffe0_8000) == 0xc820_8000 {
                let const_sp = self.meta.info.const_space;
                let mut add_idx_by_out: Vec<(Varnode, usize)> = Vec::new();
                for (i, inst) in raw.ops.iter().enumerate() {
                    if inst.op == PcodeOp::IntAdd
                        && let Some(out) = inst.output
                        && let Some(c) = inst.inputs.get(1)
                        && c.space == const_sp
                        && c.offset == 4
                    {
                        add_idx_by_out.push((out, i));
                    }
                }
                let mut patch_indices = Vec::new();
                for inst in &raw.ops {
                    if inst.op == PcodeOp::Store
                        && inst.inputs.get(2).is_some_and(|v| v.size == 8)
                        && let Some(&ptr_vn) = inst.inputs.get(1)
                    {
                        for &(out, idx) in &add_idx_by_out {
                            if out == ptr_vn {
                                patch_indices.push(idx);
                            }
                        }
                    }
                }
                for idx in patch_indices {
                    if let Some(c) = raw.ops[idx].inputs.get_mut(1) {
                        c.offset = 8;
                    }
                }
            }
        }
        if self.exec_only {
            raw.mnemonic.clear();
            raw.operands_text.clear();
        }
        self.validate_and_finalize(addr, slice.len(), ctx, raw)
    }

    fn validate_and_finalize(
        &self,
        addr: Address,
        available: usize,
        ctx: ContextState,
        raw: RawDecoded,
    ) -> Result<DecodedInst, SleighError> {
        let info = &self.meta.info;
        if raw.len == 0 {
            return Err(SleighError::InvariantViolation {
                addr,
                detail: "decoded instruction has len == 0".to_string(),
            });
        }
        let total_len = usize::from(raw.len) + usize::from(raw.delay_slot_bytes);
        if total_len > available {
            return Err(SleighError::InvariantViolation {
                addr,
                detail: format!(
                    "decoded instruction length {} (+ delay slot {}) exceeds {} available byte(s)",
                    raw.len, raw.delay_slot_bytes, available
                ),
            });
        }

        let op_count = raw.ops.len();
        for (op_idx, inst) in raw.ops.iter().enumerate() {
            if let Some(out) = inst.output {
                validate_varnode(addr, info, out, op_idx, "output")?;
            }
            for &inp in &inst.inputs {
                validate_varnode(addr, info, inp, op_idx, "input")?;
            }

            match inst.op {
                PcodeOp::Load => {
                    validate_mem_space(addr, info, inst.target_space, op_idx, "Load")?;
                    if inst.inputs.len() != 2 || inst.output.is_none() {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!("op {op_idx}: Load must have 2 inputs and 1 output"),
                        });
                    }
                    if inst.inputs[0].space != info.const_space {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!(
                                "op {op_idx}: Load inputs[0] must be in Constant space"
                            ),
                        });
                    }
                }
                PcodeOp::Store => {
                    validate_mem_space(addr, info, inst.target_space, op_idx, "Store")?;
                    if inst.inputs.len() != 3 || inst.output.is_some() {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!("op {op_idx}: Store must have 3 inputs and no output"),
                        });
                    }
                    if inst.inputs[0].space != info.const_space {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!(
                                "op {op_idx}: Store inputs[0] must be in Constant space"
                            ),
                        });
                    }
                }
                PcodeOp::CallOther => {
                    let uid = inst
                        .user_op
                        .ok_or_else(|| SleighError::InvariantViolation {
                            addr,
                            detail: format!("op {op_idx}: CallOther missing resolved user_op"),
                        })?;
                    if (uid.0 as usize) >= info.user_ops.len() {
                        return Err(SleighError::UnknownUserOp(uid.0));
                    }
                    let Some(first) = inst.inputs.first() else {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!("op {op_idx}: CallOther missing userop-id input"),
                        });
                    };
                    if first.space != info.const_space {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!(
                                "op {op_idx}: CallOther inputs[0] must be in Constant space"
                            ),
                        });
                    }
                }
                PcodeOp::Branch | PcodeOp::CBranch => {
                    if inst.op == PcodeOp::CBranch && inst.inputs.len() < 2 {
                        return Err(SleighError::InvariantViolation {
                            addr,
                            detail: format!("op {op_idx}: CBranch missing condition operand"),
                        });
                    }
                    let target =
                        inst.inputs
                            .first()
                            .ok_or_else(|| SleighError::InvariantViolation {
                                addr,
                                detail: format!(
                                    "op {op_idx}: {:?} missing target operand",
                                    inst.op
                                ),
                            })?;
                    if let Some(sp) = info.space(target.space)
                        && sp.kind == AddressSpaceKind::Constant
                    {
                        let delta = sign_extend_offset(target.offset, target.size);
                        let resolved = i128::from(op_idx as u64) + i128::from(delta);
                        if resolved < 0 || resolved > i128::from(op_count as u64) {
                            return Err(SleighError::InvariantViolation {
                                addr,
                                detail: format!(
                                    "op {op_idx}: relative {:?} delta {delta} resolves to {resolved}, outside 0..={op_count}",
                                    inst.op
                                ),
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        // Normalize `noflow` fields back to defaults, then apply any `globalset`
        // overrides targeting the fall-through address.
        let fallthrough_offset = addr
            .offset
            .wrapping_add(u64::from(raw.len))
            .wrapping_add(u64::from(raw.delay_slot_bytes));
        let mut next_context = ctx.apply_noflow_clear(info.noflow_mask, info.default_context);
        let context_commits = if raw.context_effects.is_empty() {
            Vec::new()
        } else {
            let mut non_fallthrough: BTreeMap<u64, (ContextState, ContextState)> = BTreeMap::new();
            for eff in raw.context_effects {
                if eff.target_offset == fallthrough_offset {
                    next_context = next_context.apply_commit(eff.mask, eff.value);
                } else {
                    let entry = non_fallthrough
                        .entry(eff.target_offset)
                        .or_insert((ContextState::ZERO, ContextState::ZERO));
                    entry.0 = entry.0.bitor(eff.mask);
                    entry.1 = entry.1.apply_commit(eff.mask, eff.value);
                }
            }
            non_fallthrough
                .into_iter()
                .map(|(offset, (mask, value))| {
                    (
                        Address {
                            space: addr.space,
                            offset,
                        },
                        mask,
                        value,
                    )
                })
                .collect()
        };

        Ok(DecodedInst {
            addr,
            len: raw.len,
            mnemonic: raw.mnemonic,
            operands_text: raw.operands_text,
            ops: raw.ops,
            delay_slot_bytes: raw.delay_slot_bytes,
            next_context,
            context_commits,
        })
    }
}

impl Decoder for CompiledIsa {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        CompiledIsa::decode(self, addr, bytes, ctx)
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.spec_digest
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.meta.info
    }
}

fn finalize_spec_digest(base: [u8; 32], exec_only: bool) -> [u8; 32] {
    if !exec_only {
        return base;
    }
    let mut h = blake3::Hasher::new();
    h.update(b"gndli-sleigh-exec-only-v1\0");
    h.update(&base);
    *h.finalize().as_bytes()
}

fn validate_varnode(
    addr: Address,
    info: &IsaInfo,
    vn: Varnode,
    op_idx: usize,
    role: &'static str,
) -> Result<(), SleighError> {
    if vn.size == 0 {
        return Err(SleighError::InvariantViolation {
            addr,
            detail: format!("op {op_idx}: {role} varnode has size == 0"),
        });
    }
    if info.space(vn.space).is_none() {
        return Err(SleighError::UnknownSpace(vn.space));
    }
    Ok(())
}

fn validate_mem_space(
    addr: Address,
    info: &IsaInfo,
    target_space: Option<AddressSpaceId>,
    op_idx: usize,
    label: &'static str,
) -> Result<(), SleighError> {
    let sp_id = target_space.ok_or_else(|| SleighError::InvariantViolation {
        addr,
        detail: format!("op {op_idx}: {label} missing explicit target_space"),
    })?;
    let sp = info.space(sp_id).ok_or(SleighError::UnknownSpace(sp_id))?;
    if sp.kind == AddressSpaceKind::Constant {
        return Err(SleighError::InvariantViolation {
            addr,
            detail: format!("op {op_idx}: {label} targets Constant space"),
        });
    }
    Ok(())
}

fn sign_extend_offset(raw: u64, size_bytes: u32) -> i64 {
    if size_bytes >= 8 || size_bytes == 0 {
        raw as i64
    } else {
        let bits = size_bytes * 8;
        let shift = 64 - bits;
        ((raw << shift) as i64) >> shift
    }
}
