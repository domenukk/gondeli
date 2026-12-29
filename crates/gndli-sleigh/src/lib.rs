//! Layer 1 pure-Rust SLEIGH compiler, decoder, metadata reader, and system overlays.
//!
//! `gndli-sleigh` hides its underlying SLEIGH backend behind a private trait so
//! zero third-party types leak to downstream crates (`gndli-lift`, `gndli-ir`,
//! `gndli-emu`). All public collections and digest computations are deterministic
//! (`BTreeMap`/`BTreeSet` and sorted vectors) and compile cleanly on
//! `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 1;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-sleigh";

/// Direct internal workspace dependencies of `gndli-sleigh`.
pub const DIRECT_DEPS: &[&str] = &[gndli_core::CRATE_NAME];

/// Return the crate package version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub mod asm;
mod backend;
pub mod cache;
pub mod context;
pub mod disasm;
pub mod error;
pub mod hash;
pub mod hot_isa;
pub mod isa;
#[cfg(test)]
mod isa_tests;
pub mod meta_xml;
pub mod model;
pub mod overlay;
pub mod registry;
pub mod sla_v4;
pub mod spec_fetch;
pub mod spec_model;
mod wazabin;
mod x86_quirks;

pub use asm::{
    AssembledCode, Assembler, MAX_NOP_SLED_BYTES, MAX_RELAX_PASSES, MiniAssembler, SleighAssembler,
    SymResolver, emit_detour, emit_nop_sled,
};
pub use backend::Decoder;
pub use cache::{CACHE_FORMAT_VERSION, CACHE_MAGIC};
pub use context::{
    ContextFieldDef, ContextState, MAX_CONTEXT_BITS, MAX_CONTEXT_BYTES,
    default_context_from_fields, noflow_mask,
};
pub use disasm::{
    DisasmDetail, DisasmInsn, DisasmIter, DisasmMode, DisasmOperand, DisasmOptions, DisasmSyntax,
    Disassembler, InsnGroup, OperandAccess,
};
pub use error::SleighError;
pub use hash::{
    CtorSemanticDiff, CtorSemanticHash, combine_ctor_semantic_hashes, diff_ctor_semantic_hashes,
    hash_spec_model_constructors,
};
pub use isa::{CompileConfig, CompiledIsa, IsaInfo};
pub use meta_xml::{parse_cspec, parse_ldefs, parse_pspec};
pub use model::{
    CallingConvSpec, CompilerRef, CompilerSpec, ContextSetEntry, DecodedInst, DefaultMemoryBlock,
    DefaultSymbol, LanguageDef, ParamEntry, PcodeInst, PcodeOp, ProcessorSpec, RegisterDef,
    RegisterMap, SpaceDef, StackPointerSpec, StorageLocation, TrackedSetEntry, UserOpId,
};
pub use overlay::{CallFixup, CallOtherFixup, ExecutionFidelity, OverlayEntry, SystemOverlaySpec};
pub use registry::{LanguageRegistry, RegistryLoadOptions, infer_arch_id};
pub use sla_v4::RootLutOffsets;
pub use spec_fetch::{
    DEFAULT_SPEC_MAX_DEPTH, DEFAULT_SPEC_MAX_FILE_BYTES, DEFAULT_SPEC_MAX_FILES,
    DEFAULT_SPEC_MAX_TOTAL_BYTES, SPEC_MANIFEST_VERSION, SPEC_TREE_HASH_DOMAIN, SpecBundleFormat,
    SpecFetchError, SpecFetchLimits, SpecInstallReport, SpecManifest, SpecManifestEntry,
    SpecVerifyReport, VerifiedSpecBundle, blake3_hex, build_spec_manifest, compute_tree_blake3,
    detect_bundle_format, extract_and_verify_bundle_bytes, format_spec_manifest,
    parse_blake3_digest, parse_spec_manifest, verify_single_file_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use spec_fetch::{
    install_spec_bundle, install_spec_bundle_bytes, install_spec_dir, verify_spec_dir,
};
pub use spec_model::{
    SpecAttachNames, SpecAttachValues, SpecAttachVariables, SpecConstructor, SpecContext,
    SpecContextField, SpecModel, SpecRegisterGroup, SpecSpace, SpecToken, SpecTokenField,
};
