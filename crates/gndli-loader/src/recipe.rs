//! Load options, recipes, format/packer metadata, diagnostics, and reports.

#[cfg(any(feature = "pdb", not(target_arch = "wasm32")))]
use std::path::PathBuf;

use core::fmt;

use gndli_core::{
    Address, AddressSpaceId, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, IsaFeatureProfile,
    Perms, RevisionId,
};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;

/// Maximum byte length permitted in a declarative [`HookSelector::BytePattern`].
const MAX_HOOK_PATTERN_BYTES: usize = 4_096;

/// Expected hex character count for a 32-byte BLAKE3 [`HookSelector::FidHash`].
const FID_HASH_HEX_LEN: usize = 64;

/// Bitmask selecting ARM/Thumb SLEIGH `contextreg` bit 0 (`TMode`).
pub const ARM_TMODE_MASK: [u32; 4] = [1, 0, 0, 0];

/// Context value selecting Thumb mode (`TMode = 1`) for `ARM_TMODE_MASK`.
pub const ARM_TMODE_THUMB: [u32; 4] = [1, 0, 0, 0];

/// Context value selecting ARM (A32) mode (`TMode = 0`) for `ARM_TMODE_MASK`.
pub const ARM_TMODE_ARM: [u32; 4] = [0, 0, 0, 0];

/// Recognized binary container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BinaryFormat {
    /// Executable and Linkable Format (ELF32 / ELF64).
    Elf,
    /// Portable Executable (PE32 / PE32+).
    Pe,
    /// Mach Object (Mach-O 32 / 64).
    MachO,
    /// Unstructured flat binary / firmware blob.
    Raw,
    /// Format could not be determined.
    Unknown,
}

impl fmt::Display for BinaryFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Elf => "ELF",
            Self::Pe => "PE",
            Self::MachO => "Mach-O",
            Self::Raw => "raw",
            Self::Unknown => "unknown",
        };
        f.write_str(label)
    }
}

/// Configuration controlling how a binary is parsed and mapped into [`gndli_core::ProgramDb`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadOptions {
    /// Optional base address override.
    ///
    /// For ELF/PE/Mach-O images, shifts mapped virtual addresses by `base - default_base`
    /// (most commonly used to rebase PIE executables or DLLs). For raw binaries, sets the
    /// start offset of the mapped segment (defaulting to `0`).
    pub base_addr: Option<u64>,
    /// Optional architecture override (required when loading unrecognized raw blobs via
    /// [`crate::load_bytes`]).
    pub arch: Option<ArchId>,
    /// Optional endianness override (defaults to container endianness or architecture default).
    pub endian: Option<Endianness>,
    /// Target address space for mapped segments and entities (defaults to [`DEFAULT_RAM_SPACE`]).
    pub space: AddressSpaceId,
    /// Whether to parse DWARF debug sections (subprograms, types, and line table).
    pub load_dwarf: bool,
    /// Whether to import DWARF line-table `file:line` annotations when `load_dwarf` is `true`.
    pub load_dwarf_lines: bool,
    /// Whether uninitialized `.bss` tails (`p_memsz > p_filesz` / virtual size > raw size)
    /// are marked `zero_fill = true` so reads return zeros instead of `Unmapped`.
    pub zero_fill_bss: bool,
    /// When `true`, unsupported or out-of-range relocations return [`crate::LoaderError`]
    /// instead of emitting a non-fatal warning diagnostic.
    pub strict_relocs: bool,
    /// Additional caller-supplied entry-point virtual offsets (already in the loaded address
    /// space; normalized for Thumb LSB when loading ARM/Thumb).
    pub entry_points: Vec<u64>,
    /// Default permissions applied when loading raw blobs (defaults to `Perms::RWX`).
    pub raw_perms: Perms,
    /// Optional explicit format override (e.g., force [`BinaryFormat::Raw`] on a blob that
    /// starts with container magic bytes).
    pub format_override: Option<BinaryFormat>,
    /// When `true` (default), automatically unpack recognized UPX-packed binaries using the
    /// pure-Rust NRV2B/2D/2E unpacker. Failures degrade gracefully by loading the packed image
    /// and emitting a [`DiagnosticKind::PackerDetected`] warning.
    #[serde(default = "default_true")]
    pub unpack_upx: bool,
    /// When `true`, run language-specific metadata seeders (Go `.gopclntab`, Rust panic
    /// locations, C++ Itanium RTTI, MSVC RTTI, Python `PyMethodDef`, and JNI `RegisterNatives`)
    /// after loading container segments and symbols (defaults to `false`).
    #[serde(default)]
    pub seed_language_metadata: bool,
    /// Optional path to a sidecar Windows PDB file loaded automatically by [`crate::load_file`]
    /// and [`crate::load_file_with_recipe`] when the `pdb` feature is enabled.
    #[cfg(feature = "pdb")]
    #[serde(default)]
    pub pdb_path: Option<PathBuf>,
    /// Optional paths to C header (`.h`) or Ghidra type archive (`.gdt`) files imported
    /// automatically by [`crate::load_file`] and [`crate::load_file_with_recipe`] in order.
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(default)]
    pub type_archive_paths: Vec<PathBuf>,
}

const fn default_true() -> bool {
    true
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            base_addr: None,
            arch: None,
            endian: None,
            space: DEFAULT_RAM_SPACE,
            load_dwarf: true,
            load_dwarf_lines: true,
            zero_fill_bss: true,
            strict_relocs: false,
            entry_points: Vec::new(),
            raw_perms: Perms::RWX,
            format_override: None,
            unpack_upx: true,
            seed_language_metadata: false,
            #[cfg(feature = "pdb")]
            pdb_path: None,
            #[cfg(not(target_arch = "wasm32"))]
            type_archive_paths: Vec::new(),
        }
    }
}

impl LoadOptions {
    /// Create a default [`LoadOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the base load address.
    #[must_use]
    pub const fn with_base_addr(mut self, base_addr: u64) -> Self {
        self.base_addr = Some(base_addr);
        self
    }

    /// Override the target architecture.
    #[must_use]
    pub const fn with_arch(mut self, arch: ArchId) -> Self {
        self.arch = Some(arch);
        self
    }

    /// Override the target endianness.
    #[must_use]
    pub const fn with_endian(mut self, endian: Endianness) -> Self {
        self.endian = Some(endian);
        self
    }

    /// Toggle DWARF debug import.
    #[must_use]
    pub const fn with_load_dwarf(mut self, enabled: bool) -> Self {
        self.load_dwarf = enabled;
        self
    }

    /// Toggle DWARF line-table annotation import.
    #[must_use]
    pub const fn with_load_dwarf_lines(mut self, enabled: bool) -> Self {
        self.load_dwarf_lines = enabled;
        self
    }

    /// Toggle `.bss` zero-fill semantics.
    #[must_use]
    pub const fn with_zero_fill_bss(mut self, enabled: bool) -> Self {
        self.zero_fill_bss = enabled;
        self
    }

    /// Toggle strict relocation validation.
    #[must_use]
    pub const fn with_strict_relocs(mut self, strict: bool) -> Self {
        self.strict_relocs = strict;
        self
    }

    /// Append an extra entry-point offset hint.
    #[must_use]
    pub fn with_entry_point(mut self, offset: u64) -> Self {
        self.entry_points.push(offset);
        self
    }

    /// Toggle automatic UPX unpacking (fail-closed on unsupported or corrupt payloads).
    #[must_use]
    pub const fn with_unpack_upx(mut self, enabled: bool) -> Self {
        self.unpack_upx = enabled;
        self
    }

    /// Toggle post-load language-specific metadata seeding (Go/Rust/C++/MSVC/Python/JNI).
    #[must_use]
    pub const fn with_seed_language_metadata(mut self, enabled: bool) -> Self {
        self.seed_language_metadata = enabled;
        self
    }

    /// Attach an optional Windows PDB sidecar file for [`crate::load_file`] (requires `pdb`).
    #[cfg(feature = "pdb")]
    #[must_use]
    pub fn with_pdb_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.pdb_path = Some(path.into());
        self
    }

    /// Append a C header (`.h`) or Ghidra type archive (`.gdt`) file to import on [`crate::load_file`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_type_archive_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.type_archive_paths.push(path.into());
        self
    }
}

/// Declarative recipe describing a single raw or multi-region memory load.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadRegion {
    /// Human-readable name for the mapped segment.
    pub name: String,
    /// Byte offset inside the input buffer where initialized bytes begin.
    pub file_offset: u64,
    /// Number of bytes to copy from the input buffer (`0` for pure `.bss`/SRAM).
    pub file_len: u64,
    /// Virtual start offset in `space`.
    pub vaddr: u64,
    /// Total virtual size in bytes (must be `>= file_len` and `> 0`).
    pub mem_len: u64,
    /// Memory permissions.
    pub perms: Perms,
    /// Whether bytes in `[file_len, mem_len)` read as zeros.
    pub zero_fill: bool,
    /// Target address space (defaults to [`DEFAULT_RAM_SPACE`]).
    pub space: AddressSpaceId,
}

/// Selector identifying where a declarative [`HookRule`] attaches when loading or emulating.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HookSelector {
    /// Match by exact or demangled symbol name.
    Symbol(String),
    /// Match a fixed virtual address offset.
    Address(u64),
    /// Match a masked-byte / wildcard-nibble pattern (e.g. `"48 89 ?? 4? c3"`).
    BytePattern {
        /// Whitespace-separated hex/wildcard byte tokens (or contiguous even-length nibbles).
        pattern: String,
        /// Optional required match alignment in bytes (must be a non-zero power of two).
        #[serde(default)]
        align: Option<u32>,
        /// When `true`, scan only executable segments.
        #[serde(default)]
        executable_only: bool,
    },
    /// Match functions referencing the specified string literal.
    StringXref(String),
    /// Match functions matching the 64-hex-character BLAKE3 FID exact-byte hash.
    FidHash(String),
}

/// Action executed when a declarative [`HookRule`] triggers during emulation or patching.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HookAction {
    /// Immediately return a constant integer value using the target's calling convention.
    ReturnConst(u64),
    /// Replace or skip the matched instruction/call with a no-op.
    Nop,
    /// Stop execution with a diagnostic trap message.
    Trap(String),
    /// Execute an inline Lua handler script.
    LuaScript(String),
    /// Dispatch to a named built-in simulated procedure (e.g. `"memcpy"`).
    SimProc(String),
}

/// Declarative hook rule attached to a [`LoadRecipe`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HookRule {
    /// Human-readable hook identifier.
    pub name: String,
    /// Selector locating the hook target.
    pub selector: HookSelector,
    /// Action executed when the hook triggers.
    pub action: HookAction,
    /// Whether this hook is active (defaults to `true` when omitted during deserialization).
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl HookRule {
    /// Validate selector and action syntax without touching any target binary.
    pub fn validate(&self) -> Result<(), LoaderError> {
        if self.name.trim().is_empty() {
            return Err(LoaderError::InvalidConfig {
                reason: "hook rule name must not be empty".to_string(),
            });
        }
        match &self.selector {
            HookSelector::Symbol(sym) if sym.trim().is_empty() => {
                return Err(LoaderError::InvalidConfig {
                    reason: format!("hook `{}` has empty symbol selector", self.name),
                });
            }
            HookSelector::StringXref(text) if text.is_empty() => {
                return Err(LoaderError::InvalidConfig {
                    reason: format!("hook `{}` has empty string_xref selector", self.name),
                });
            }
            HookSelector::BytePattern { pattern, align, .. } => {
                if let Some(a) = align
                    && (*a == 0 || !a.is_power_of_two())
                {
                    return Err(LoaderError::InvalidConfig {
                        reason: format!(
                            "hook `{}` alignment {a} must be a non-zero power of two",
                            self.name
                        ),
                    });
                }
                validate_byte_pattern_syntax(&self.name, pattern)?;
            }
            HookSelector::FidHash(hash) => {
                let hex = hash
                    .strip_prefix("0x")
                    .or_else(|| hash.strip_prefix("0X"))
                    .unwrap_or(hash);
                if hex.len() != FID_HASH_HEX_LEN || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(LoaderError::InvalidConfig {
                        reason: format!(
                            "hook `{}` fid_hash must be {FID_HASH_HEX_LEN} hex characters",
                            self.name
                        ),
                    });
                }
            }
            HookSelector::Symbol(_) | HookSelector::Address(_) | HookSelector::StringXref(_) => {}
        }
        match &self.action {
            HookAction::SimProc(proc_name) if proc_name.trim().is_empty() => {
                Err(LoaderError::InvalidConfig {
                    reason: format!("hook `{}` has empty sim_proc name", self.name),
                })
            }
            HookAction::LuaScript(script) if script.bytes().any(|b| b == 0) => {
                Err(LoaderError::InvalidConfig {
                    reason: format!("hook `{}` lua_script contains embedded NUL byte", self.name),
                })
            }
            HookAction::ReturnConst(_)
            | HookAction::Nop
            | HookAction::Trap(_)
            | HookAction::LuaScript(_)
            | HookAction::SimProc(_) => Ok(()),
        }
    }
}

fn validate_byte_pattern_syntax(rule_name: &str, pattern: &str) -> Result<(), LoaderError> {
    let mut byte_count = 0usize;
    let mut has_concrete_nibble = false;
    for raw_tok in pattern.split_whitespace() {
        let tok = raw_tok
            .strip_prefix("0x")
            .or_else(|| raw_tok.strip_prefix("0X"))
            .unwrap_or(raw_tok);
        if tok.is_empty() || !tok.len().is_multiple_of(2) {
            return Err(LoaderError::InvalidConfig {
                reason: format!(
                    "hook `{rule_name}` byte pattern token `{raw_tok}` must have even length"
                ),
            });
        }
        for b in tok.bytes() {
            if b == b'?' {
                continue;
            }
            if b.is_ascii_hexdigit() {
                has_concrete_nibble = true;
                continue;
            }
            return Err(LoaderError::InvalidConfig {
                reason: format!(
                    "hook `{rule_name}` byte pattern contains invalid character `{}`",
                    char::from(b)
                ),
            });
        }
        byte_count = byte_count.saturating_add(tok.len() / 2);
        if byte_count > MAX_HOOK_PATTERN_BYTES {
            return Err(LoaderError::InvalidConfig {
                reason: format!(
                    "hook `{rule_name}` byte pattern exceeds {MAX_HOOK_PATTERN_BYTES} bytes"
                ),
            });
        }
    }
    if byte_count == 0 {
        return Err(LoaderError::InvalidConfig {
            reason: format!("hook `{rule_name}` byte pattern must not be empty"),
        });
    }
    if !has_concrete_nibble {
        return Err(LoaderError::InvalidConfig {
            reason: format!(
                "hook `{rule_name}` byte pattern must contain at least one non-wildcard nibble"
            ),
        });
    }
    Ok(())
}

/// Reproducible, serializable specification for loading a container or custom firmware layout.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadRecipe {
    /// Optional human-readable recipe label.
    pub label: Option<String>,
    /// Expected or forced container format (`None` auto-detects).
    pub format: Option<BinaryFormat>,
    /// Shared load options (arch, endian, base override, DWARF, entry hints).
    pub options: LoadOptions,
    /// Optional explicit memory regions. When non-empty and `format` is `None` or
    /// `Some(BinaryFormat::Raw)`, these regions are mapped instead of a single flat blob.
    pub regions: Vec<LoadRegion>,
    /// Optional named symbols to seed after mapping `(name, vaddr, is_function)`.
    pub symbols: Vec<(String, u64, bool)>,
    /// Optional declarative hook rules resolved by downstream emulation or patching layers.
    #[serde(default)]
    pub hooks: Vec<HookRule>,
}

impl LoadRecipe {
    /// Construct a recipe wrapping `options` with automatic format detection.
    #[must_use]
    pub const fn from_options(options: LoadOptions) -> Self {
        Self {
            label: None,
            format: None,
            options,
            regions: Vec::new(),
            symbols: Vec::new(),
            hooks: Vec::new(),
        }
    }

    /// Construct a single-region flat raw firmware recipe.
    #[must_use]
    pub fn raw_flat(
        base_addr: u64,
        arch: ArchId,
        endian: Endianness,
        perms: Perms,
        entry_points: Vec<u64>,
    ) -> Self {
        Self {
            label: None,
            format: Some(BinaryFormat::Raw),
            options: LoadOptions {
                base_addr: Some(base_addr),
                arch: Some(arch),
                endian: Some(endian),
                entry_points,
                raw_perms: perms,
                format_override: Some(BinaryFormat::Raw),
                ..LoadOptions::default()
            },
            regions: Vec::new(),
            symbols: Vec::new(),
            hooks: Vec::new(),
        }
    }

    /// Append a declarative [`HookRule`] to this recipe.
    #[must_use]
    pub fn with_hook(mut self, rule: HookRule) -> Self {
        self.hooks.push(rule);
        self
    }

    /// Validate all declarative [`HookRule`] entries attached to this recipe.
    pub fn validate_hooks(&self) -> Result<(), LoaderError> {
        for rule in &self.hooks {
            rule.validate()?;
        }
        Ok(())
    }
}

/// Result of lightweight packer / compression / encryption detection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PackerInfo {
    /// No packer signature or high-entropy anomaly detected.
    None,
    /// UPX header or section signature detected.
    Upx {
        /// Optional UPX format version byte parsed from `p_info` / `l_info`.
        version_hint: Option<u8>,
        /// Optional UPX compression method byte (`l_method`).
        method_hint: Option<u8>,
        /// Byte offset of the matched `UPX!` magic (or `0` when matched via `UPX0`/`UPX1` sections only).
        header_offset: u64,
    },
    /// High Shannon entropy suggesting compression, packing, or encryption.
    HighEntropy {
        /// Maximum observed Shannon entropy in bits per byte (`0.0..=8.0`).
        ratio: f64,
        /// Name of the highest-entropy section, if evaluated per section.
        max_section: Option<String>,
    },
}

/// Severity attached to a [`LoadDiagnostic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    /// Informational note (e.g., stripped symbol table).
    Note,
    /// Recoverable warning (e.g., unsupported relocation, malformed DWARF DIE, packer detected).
    Warning,
}

/// Structured category for a [`LoadDiagnostic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DiagnosticKind {
    /// Unsupported, unknown, or out-of-range relocation skipped (non-strict mode).
    UnsupportedRelocation,
    /// Binary lacks a static symbol table (`.symtab`).
    StrippedSymbols,
    /// Packer signature or high-entropy payload detected.
    PackerDetected,
    /// Recoverable issue while reading DWARF debug info or line tables.
    Dwarf,
    /// Informational note or recoverable warning emitted while importing a `.h`/`.gdt` type archive.
    TypeArchive,
    /// Segment or section skipped or adjusted (e.g., empty `PT_LOAD`, fallback to sections).
    SegmentNote,
    /// Constructor pointer (`.init_array` / `.preinit_array`) was null, sentinel, or unmapped.
    ConstructorNote,
    /// ARM/Thumb mapping symbol note (e.g., unaligned or out-of-section).
    MappingNote,
    /// General informational or warning diagnostic.
    General,
}

/// Explicit, non-silent diagnostic emitted during loading.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LoadDiagnostic {
    /// Diagnostic severity.
    pub severity: DiagnosticSeverity,
    /// Structured kind.
    pub kind: DiagnosticKind,
    /// Optional address associated with the diagnostic.
    pub addr: Option<Address>,
    /// Human-readable message.
    pub message: String,
}

impl LoadDiagnostic {
    /// Construct an informational note diagnostic.
    #[must_use]
    pub fn note(kind: DiagnosticKind, addr: Option<Address>, message: impl Into<String>) -> Self {
        Self {
            severity: DiagnosticSeverity::Note,
            kind,
            addr,
            message: message.into(),
        }
    }

    /// Construct a warning diagnostic.
    #[must_use]
    pub fn warning(
        kind: DiagnosticKind,
        addr: Option<Address>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: DiagnosticSeverity::Warning,
            kind,
            addr,
            message: message.into(),
        }
    }
}

/// Ranked heuristic candidate produced by [`crate::detect_raw_hints`].
///
/// Raw-firmware sniffing is strictly advisory and intentionally caps confidence below
/// [`Confidence::MAX`] so callers never mistake a heuristic for container metadata.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RawHint {
    /// Candidate architecture.
    pub arch: ArchId,
    /// Candidate endianness.
    pub endian: Endianness,
    /// Candidate base address inferred from vector table or alignment (if any).
    pub base_addr: Option<u64>,
    /// Candidate entry-point address (Thumb LSB cleared for Cortex-M reset vectors).
    pub entry_point: Option<u64>,
    /// Heuristic confidence in basis points (capped well below `10_000`).
    pub confidence: Confidence,
    /// Human-readable summary of matched evidence.
    pub reason: String,
}

/// ELF auxiliary-vector metadata derived from program headers and effective load addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ElfAuxvInfo {
    /// Rebased virtual address of the program header table (`AT_PHDR`).
    pub phdr_vaddr: u64,
    /// Size in bytes of one program header entry (`AT_PHENT`).
    pub phent: u64,
    /// Number of program header entries (`AT_PHNUM`).
    pub phnum: u64,
    /// Rebased primary entry-point virtual address (`AT_ENTRY`).
    pub entry: u64,
    /// Effective base load address (`AT_BASE` / lowest mapped segment offset).
    pub base: u64,
}

/// Parsed ELF `.gnu_debuglink` section referencing an external debug-info file.
///
/// `filename` is untrusted container metadata; callers must validate it as a plain basename before
/// opening any path on disk.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GnuDebugLink {
    /// Debug-info filename stored in `.gnu_debuglink`.
    pub filename: String,
    /// IEEE CRC32 checksum of the referenced debug-info file.
    pub crc32: u32,
}

/// Resolved ELF dynamic symbol version entry (`SHT_GNU_VERSYM` + `VERNEED`/`VERDEF`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ElfSymbolVersion {
    /// Zero-based index inside `.dynsym`.
    pub sym_index: usize,
    /// Unversioned symbol name.
    pub symbol: String,
    /// Version tag string (e.g., `"GLIBC_2.2.5"`).
    pub version: String,
    /// Optional providing shared-object filename from `SHT_GNU_VERNEED` (`vn_file`).
    pub file: Option<String>,
    /// `true` when `VERSYM_HIDDEN` (`0x8000`) is set.
    pub hidden: bool,
    /// `true` for default-version defined symbols (formatted with `@@` rather than `@`).
    pub is_default: bool,
}

impl ElfSymbolVersion {
    /// Format as `symbol@@version` for default definitions or `symbol@version` otherwise.
    #[must_use]
    pub fn display_name(&self) -> String {
        if self.is_default {
            format!("{}@@{}", self.symbol, self.version)
        } else {
            format!("{}@{}", self.symbol, self.version)
        }
    }
}

/// Summary returned after committing a loaded binary into [`gndli_core::ProgramDb`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadReport {
    /// Detected or forced binary format.
    pub format: BinaryFormat,
    /// Resolved target architecture.
    pub arch: ArchId,
    /// Resolved byte order.
    pub endian: Endianness,
    /// Normalized entry points (primary container entry first, followed by constructors and
    /// caller hints, deduplicated deterministically).
    pub entry_points: Vec<Address>,
    /// Effective base address of the loaded image (lowest mapped virtual address, or `0` if none).
    pub base_addr: u64,
    /// Number of segments inserted by this load.
    pub segment_count: usize,
    /// Number of symbols inserted by this load.
    pub symbol_count: usize,
    /// Number of functions inserted or updated by this load.
    pub function_count: usize,
    /// Number of relocations recorded by this load.
    pub reloc_count: usize,
    /// Packer / entropy detection result.
    pub packer: PackerInfo,
    /// Non-fatal diagnostics recorded while loading.
    pub diagnostics: Vec<LoadDiagnostic>,
    /// Committed [`gndli_core::ProgramDb`] revision produced by this load.
    pub revision: RevisionId,
    /// Optional ELF auxiliary-vector metadata (populated for ELF images).
    #[serde(default)]
    pub auxv: Option<ElfAuxvInfo>,
    /// Detected architectural extensions and security-mitigation flags.
    #[serde(default)]
    pub isa_features: IsaFeatureProfile,
    /// Optional raw GNU Build-ID bytes extracted from ELF `.note.gnu.build-id` / `PT_NOTE`.
    #[serde(default)]
    pub build_id: Option<Vec<u8>>,
    /// Optional ELF `.gnu_debuglink` filename and CRC32 checksum.
    #[serde(default)]
    pub gnu_debuglink: Option<GnuDebugLink>,
    /// Resolved ELF dynamic symbol version entries (`.gnu.version` / `VERNEED` / `VERDEF`).
    #[serde(default)]
    pub symbol_versions: Vec<ElfSymbolVersion>,
}
