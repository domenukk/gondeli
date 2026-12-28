// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room C-header (`.h`) and Ghidra type-archive (`.gdt`) importer.
//!
//! Operates strictly on in-memory slices (with `#[cfg(not(target_arch = "wasm32"))]` bounded
//! regular-file wrappers), uses deterministic `BTreeMap`/`BTreeSet` iteration order so assigned
//! [`TypeId`]s are reproducible and compatible with persisted-ID WAL/VCS replay, and reuses
//! existing concrete named aggregates for idempotent re-imports.

mod c_decl;
mod c_header;
mod c_lexer;
mod gdt;
mod gdt_db4;

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read as _;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gndli_core::{
    ArchId, DEFAULT_RAM_SPACE, FastMap, ProgramDb, ProgramTx, Provenance, ProvenanceKind,
    SymbolKind, TypeDef, TypeId, new_fast_map,
};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::recipe::{BinaryFormat, DiagnosticKind, LoadDiagnostic};

/// Maximum on-disk type-archive file size accepted by [`import_type_archive_file`] (`64 MiB`).
pub const MAX_ARCHIVE_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum uncompressed `.gdt` payload size (`64 MiB`, matching `.sla` v4 inflate cap).
pub const DEFAULT_MAX_GDT_UNCOMPRESSED: usize = 64 * 1024 * 1024;

/// Default maximum types interned from a single type archive.
pub const DEFAULT_MAX_ARCHIVE_TYPES: usize = 250_000;

/// Default maximum non-fatal diagnostic entries retained per import.
pub const DEFAULT_MAX_ARCHIVE_DIAGNOSTICS: usize = 256;

/// Recognized type-archive input container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypeArchiveFormat {
    /// Plain-text C header file (`.h`).
    CHeader,
    /// Ghidra packed database type archive (`.gdt`).
    GhidraGdt,
}

/// Target C ABI scalar/pointer width model used when resolving `long`, `wchar_t`, and pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DataModel {
    /// Pointer width in bytes (typically `4` or `8`).
    pub pointer_bytes: u32,
    /// Width of `long` / `unsigned long` in bytes (`4` for ILP32/LLP64, `8` for LP64).
    pub long_bytes: u32,
    /// Width of `wchar_t` in bytes (`2` on Windows, `4` on Unix/SysV).
    pub wchar_bytes: u32,
}

impl DataModel {
    /// Standard 64-bit Unix LP64 model (`ptr=8, long=8, wchar=4`).
    #[must_use]
    pub const fn lp64() -> Self {
        Self {
            pointer_bytes: 8,
            long_bytes: 8,
            wchar_bytes: 4,
        }
    }

    /// Standard 64-bit Windows LLP64 model (`ptr=8, long=4, wchar=2`).
    #[must_use]
    pub const fn llp64() -> Self {
        Self {
            pointer_bytes: 8,
            long_bytes: 4,
            wchar_bytes: 2,
        }
    }

    /// Standard 32-bit Unix ILP32 model (`ptr=4, long=4, wchar=4`).
    #[must_use]
    pub const fn ilp32() -> Self {
        Self {
            pointer_bytes: 4,
            long_bytes: 4,
            wchar_bytes: 4,
        }
    }

    /// Standard 32-bit Windows ILP32 model (`ptr=4, long=4, wchar=2`).
    #[must_use]
    pub const fn ilp32_win() -> Self {
        Self {
            pointer_bytes: 4,
            long_bytes: 4,
            wchar_bytes: 2,
        }
    }

    /// Select the default ABI data model for `(format, pointer_bytes)`.
    #[must_use]
    pub const fn for_target_with_ptr(format: BinaryFormat, pointer_bytes: u32) -> Self {
        match (format, pointer_bytes >= 8) {
            (BinaryFormat::Pe, true) => Self::llp64(),
            (BinaryFormat::Pe, false) => Self::ilp32_win(),
            (_, true) => Self::lp64(),
            (_, false) => Self {
                pointer_bytes: if pointer_bytes == 0 { 4 } else { pointer_bytes },
                long_bytes: 4,
                wchar_bytes: 4,
            },
        }
    }

    /// Select the default ABI data model for `(format, arch)`.
    #[must_use]
    pub fn for_target(format: BinaryFormat, arch: ArchId) -> Self {
        let ptr = u32::from(arch.default_pointer_bytes().unwrap_or(8));
        Self::for_target_with_ptr(format, ptr)
    }
}

impl Default for DataModel {
    fn default() -> Self {
        Self::lp64()
    }
}

/// Configuration controlling C-header and `.gdt` type-archive imports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeArchiveOptions {
    /// Optional explicit ABI data model (overrides archive metadata / target defaults).
    #[serde(default)]
    pub data_model: Option<DataModel>,
    /// Hard upper bound on total types interned during a single import.
    #[serde(default = "default_max_types")]
    pub max_types: usize,
    /// When `true` (default), attach imported function prototypes to matching untyped
    /// `Function` and `Import`/`Function` `Symbol` records in `ProgramDb` (never overwriting
    /// existing signatures).
    #[serde(default = "default_true")]
    pub apply_to_functions: bool,
    /// Optional maximum uncompressed payload size for `.gdt` archives (default `64 MiB`).
    #[serde(default = "default_max_uncompressed")]
    pub max_uncompressed_bytes: usize,
    /// Maximum non-fatal diagnostics collected in [`ArchiveImportStats::diagnostics`].
    #[serde(default = "default_max_diagnostics")]
    pub max_diagnostics: usize,
}

const fn default_max_types() -> usize {
    DEFAULT_MAX_ARCHIVE_TYPES
}

const fn default_true() -> bool {
    true
}

const fn default_max_uncompressed() -> usize {
    DEFAULT_MAX_GDT_UNCOMPRESSED
}

const fn default_max_diagnostics() -> usize {
    DEFAULT_MAX_ARCHIVE_DIAGNOSTICS
}

impl Default for TypeArchiveOptions {
    fn default() -> Self {
        Self {
            data_model: None,
            max_types: DEFAULT_MAX_ARCHIVE_TYPES,
            apply_to_functions: true,
            max_uncompressed_bytes: DEFAULT_MAX_GDT_UNCOMPRESSED,
            max_diagnostics: DEFAULT_MAX_ARCHIVE_DIAGNOSTICS,
        }
    }
}

impl TypeArchiveOptions {
    /// Create default [`TypeArchiveOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the target ABI [`DataModel`].
    #[must_use]
    pub const fn with_data_model(mut self, model: DataModel) -> Self {
        self.data_model = Some(model);
        self
    }

    /// Control whether imported prototypes are applied to matching untyped functions/symbols.
    #[must_use]
    pub const fn with_apply_to_functions(mut self, enabled: bool) -> Self {
        self.apply_to_functions = enabled;
        self
    }

    /// Cap the total number of newly interned types for a single archive import.
    #[must_use]
    pub const fn with_max_types(mut self, max_types: usize) -> Self {
        self.max_types = max_types;
        self
    }
}

/// Summary counters and metadata returned after importing a type archive.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveImportStats {
    /// Detected archive format.
    pub format: TypeArchiveFormat,
    /// Optional archive label extracted from `.gdt` metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_name: Option<String>,
    /// Optional Ghidra `Language ID` stored inside the archive's `DataTypeManager` table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language_id: Option<String>,
    /// Optional Ghidra `Compiler Spec ID` stored inside the archive's `DataTypeManager` table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiler_spec_id: Option<String>,
    /// Effective ABI data model used while interning types.
    pub data_model: DataModel,
    /// Count of newly inserted type entries (`TypeId`s not already present).
    pub types_interned: usize,
    /// Count of lookups that reused an existing identical `TypeId`.
    pub types_reused: usize,
    /// Count of `struct` aggregates newly defined (or finalized from `Opaque`).
    pub structs_defined: usize,
    /// Count of `union` aggregates newly defined (or finalized from `Opaque`).
    pub unions_defined: usize,
    /// Count of `enum` types processed.
    pub enums_defined: usize,
    /// Count of `typedef` aliases processed.
    pub typedefs_defined: usize,
    /// Count of function prototypes parsed and interned.
    pub prototypes_parsed: usize,
    /// Count of previously untyped `Function` records populated from imported prototypes.
    pub functions_typed: usize,
    /// Count of previously untyped `Symbol` records populated from imported prototypes.
    pub symbols_typed: usize,
    /// Count of items skipped due to unsupported builtins, cycles, or archive caps.
    pub skipped_items: usize,
    /// Bounded non-fatal diagnostics recorded during import.
    pub diagnostics: Vec<LoadDiagnostic>,
}

impl ArchiveImportStats {
    pub(crate) fn new(format: TypeArchiveFormat, data_model: DataModel) -> Self {
        Self {
            format,
            archive_name: None,
            language_id: None,
            compiler_spec_id: None,
            data_model,
            types_interned: 0,
            types_reused: 0,
            structs_defined: 0,
            unions_defined: 0,
            enums_defined: 0,
            typedefs_defined: 0,
            prototypes_parsed: 0,
            functions_typed: 0,
            symbols_typed: 0,
            skipped_items: 0,
            diagnostics: Vec::new(),
        }
    }

    pub(crate) fn push_diag(&mut self, max_diags: usize, diag: LoadDiagnostic) {
        if self.diagnostics.len() < max_diags {
            self.diagnostics.push(diag);
        }
    }

    pub(crate) fn push_warn(&mut self, max_diags: usize, msg: impl Into<String>) {
        self.push_diag(
            max_diags,
            LoadDiagnostic::warning(DiagnosticKind::TypeArchive, None, msg),
        );
    }
}

/// Metadata for a single imported function prototype.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedPrototype {
    /// Prototype function name.
    pub name: String,
    /// Interned `TypeDef::FuncProto` identifier.
    pub type_id: TypeId,
    /// Whether the prototype accepts variadic arguments (`...`).
    pub variadic: bool,
    /// Optional calling convention tag (e.g. `"__stdcall"`, `"__cdecl"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calling_conv: Option<String>,
    /// Whether the prototype is annotated as `noreturn`.
    pub noreturn: bool,
}

/// Deterministic result of importing a type archive into a [`ProgramDb`] or [`ProgramTx`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeArchiveIndex {
    /// Import summary counters and diagnostics.
    pub stats: ArchiveImportStats,
    /// Map of imported named type -> deterministic [`TypeId`].
    pub named_types: BTreeMap<String, TypeId>,
    /// Map of imported function prototype name -> [`ImportedPrototype`].
    pub prototypes: BTreeMap<String, ImportedPrototype>,
}

/// Sniff whether `bytes` starts with a Ghidra `.gdt` header or looks like a UTF-8 C header.
#[must_use]
pub fn detect_type_archive_format(bytes: &[u8]) -> Option<TypeArchiveFormat> {
    if bytes.is_empty() {
        return None;
    }
    if gdt_db4::has_gdt_magic(bytes) {
        return Some(TypeArchiveFormat::GhidraGdt);
    }
    if core::str::from_utf8(bytes).is_ok() && !bytes.contains(&0) {
        return Some(TypeArchiveFormat::CHeader);
    }
    None
}

/// Detect the format of `bytes` and atomically import its types into `db`.
pub fn import_type_archive_bytes(
    db: &mut ProgramDb,
    bytes: &[u8],
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    match detect_type_archive_format(bytes) {
        Some(TypeArchiveFormat::GhidraGdt) => import_gdt_bytes(db, bytes, options),
        Some(TypeArchiveFormat::CHeader) => {
            let text = core::str::from_utf8(bytes).map_err(|err| {
                LoaderError::TypeArchive(format!("C header is not valid UTF-8: {err}"))
            })?;
            import_c_header_str(db, text, options)
        }
        None => Err(LoaderError::TypeArchive(
            "unrecognized type archive format (expected Ghidra .gdt or UTF-8 C .h header)"
                .to_string(),
        )),
    }
}

/// Parse a C header string and atomically commit its types and prototypes into `db`.
pub fn import_c_header_str(
    db: &mut ProgramDb,
    source: &str,
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    let mut tx = db.begin();
    let index = import_c_header_into_tx(&mut tx, source, options)?;
    let _rev = tx.commit()?;
    Ok(index)
}

/// Parse a C header string and stage its types and prototypes into an open [`ProgramTx`].
pub fn import_c_header_into_tx(
    tx: &mut ProgramTx<'_>,
    source: &str,
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    let mut index = c_header::parse_and_import_c_header(tx, source, options)?;
    if options.apply_to_functions && !index.prototypes.is_empty() {
        apply_prototypes_to_tx(tx, &index.prototypes, &mut index.stats)?;
    }
    Ok(index)
}

/// Parse a Ghidra `.gdt` archive and atomically commit its types and prototypes into `db`.
pub fn import_gdt_bytes(
    db: &mut ProgramDb,
    bytes: &[u8],
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let mut tx = db.begin();
    let index = import_gdt_into_tx(&mut tx, bytes, options)?;
    let _rev = tx.commit()?;
    Ok(index)
}

/// Parse a Ghidra `.gdt` archive and stage its types and prototypes into an open [`ProgramTx`].
pub fn import_gdt_into_tx(
    tx: &mut ProgramTx<'_>,
    bytes: &[u8],
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    let mut index = gdt::parse_and_import_gdt(tx, bytes, options)?;
    if options.apply_to_functions && !index.prototypes.is_empty() {
        apply_prototypes_to_tx(tx, &index.prototypes, &mut index.stats)?;
    }
    Ok(index)
}

/// Read a bounded, regular, non-symlink `.h` or `.gdt` file and import it into `db`.
#[cfg(not(target_arch = "wasm32"))]
pub fn import_type_archive_file(
    db: &mut ProgramDb,
    path: impl AsRef<Path>,
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    let bytes = read_bounded_archive_file(path.as_ref())?;
    import_type_archive_bytes(db, &bytes, options)
}

/// Read a bounded, regular, non-symlink archive file (rejecting symlinks, directories, FIFOs).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_bounded_archive_file(path: &Path) -> Result<Vec<u8>, LoaderError> {
    let lmeta = std::fs::symlink_metadata(path)?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return Err(LoaderError::TypeArchive(format!(
            "type archive path `{}` must be a regular non-symlink file",
            path.display()
        )));
    }
    let file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() > MAX_ARCHIVE_FILE_BYTES {
        return Err(LoaderError::TypeArchive(format!(
            "type archive `{}` ({} B) exceeds maximum size of {MAX_ARCHIVE_FILE_BYTES} B",
            path.display(),
            meta.len()
        )));
    }
    let cap = usize::try_from(meta.len())
        .unwrap_or(1024 * 1024)
        .min(1024 * 1024);
    let mut buf = Vec::with_capacity(cap);
    let limit = MAX_ARCHIVE_FILE_BYTES.saturating_add(1);
    let _read = file.take(limit).read_to_end(&mut buf)?;
    if (buf.len() as u64) > MAX_ARCHIVE_FILE_BYTES {
        return Err(LoaderError::TypeArchive(format!(
            "type archive `{}` grew past maximum size of {MAX_ARCHIVE_FILE_BYTES} B",
            path.display()
        )));
    }
    Ok(buf)
}

/// Infer the fallback pointer width in bytes for `tx` from `arch` or the default RAM space.
pub(crate) fn default_ptr_for_tx(tx: &ProgramTx<'_>) -> u32 {
    let snap = tx.snapshot();
    if let Some(p) = snap.arch.default_pointer_bytes() {
        return u32::from(p);
    }
    if let Some(sp) = snap.spaces.get(&DEFAULT_RAM_SPACE)
        && sp.addr_bytes > 0
    {
        return u32::from(sp.addr_bytes);
    }
    snap.spaces
        .values()
        .find(|s| s.is_default && s.addr_bytes > 0)
        .map_or(8, |s| u32::from(s.addr_bytes))
}

/// Cached index of existing named and structural types in `ProgramTx` so imports remain
/// deterministic, idempotent, and enforce `max_types` strictly on *newly* inserted entries.
pub(crate) struct ExistingNameCache {
    pub(crate) concrete: BTreeMap<String, TypeId>,
    pub(crate) opaque: BTreeMap<String, TypeId>,
    defs: FastMap<TypeDef, TypeId>,
    pub(crate) existing_count: usize,
}

impl ExistingNameCache {
    pub(crate) fn from_tx(tx: &ProgramTx<'_>) -> Self {
        let mut concrete = BTreeMap::new();
        let mut opaque = BTreeMap::new();
        let mut defs = new_fast_map();
        let store = &tx.snapshot().types;
        for (id, def) in store.iter() {
            if !matches!(def, TypeDef::Opaque { .. }) {
                let _d = defs.entry(def.clone()).or_insert(id);
            }
            match def {
                TypeDef::Struct { name, .. }
                | TypeDef::Union { name, .. }
                | TypeDef::Enum { name, .. }
                | TypeDef::Typedef { name, .. }
                    if !name.is_empty() =>
                {
                    let _prev = concrete.entry(name.clone()).or_insert(id);
                }
                TypeDef::Opaque { name } if !name.is_empty() => {
                    let _prev = opaque.entry(name.clone()).or_insert(id);
                }
                _ => {}
            }
        }
        Self {
            concrete,
            opaque,
            defs,
            existing_count: store.len(),
        }
    }

    /// Look up an existing `TypeId` by name, preferring concrete definitions over `Opaque`.
    pub(crate) fn lookup(&self, name: &str) -> Option<TypeId> {
        self.concrete
            .get(name)
            .copied()
            .or_else(|| self.opaque.get(name).copied())
    }

    /// Intern `def`, checking for structural reuse *before* enforcing `max_types` on new entries.
    pub(crate) fn intern_tracked(
        &mut self,
        tx: &mut ProgramTx<'_>,
        def: TypeDef,
        stats: &mut ArchiveImportStats,
        max_types: usize,
    ) -> Result<Option<TypeId>, LoaderError> {
        if !matches!(def, TypeDef::Opaque { .. })
            && let Some(&existing) = self.defs.get(&def)
        {
            stats.types_reused += 1;
            return Ok(Some(existing));
        }
        if stats.types_interned >= max_types {
            stats.skipped_items += 1;
            return Ok(None);
        }
        let before = tx.snapshot().types.len();
        let id = tx.intern_type(def.clone())?;
        let after = tx.snapshot().types.len();
        if !matches!(def, TypeDef::Opaque { .. }) {
            let _d = self.defs.entry(def.clone()).or_insert(id);
        }
        if after > before {
            stats.types_interned += 1;
            self.existing_count = after;
            match def {
                TypeDef::Struct { name, .. }
                | TypeDef::Union { name, .. }
                | TypeDef::Enum { name, .. }
                | TypeDef::Typedef { name, .. }
                    if !name.is_empty() =>
                {
                    let _prev = self.concrete.entry(name).or_insert(id);
                }
                _ => {}
            }
        } else {
            stats.types_reused += 1;
        }
        Ok(Some(id))
    }

    /// Outcome of resolving or creating an aggregate forward-declaration slot.
    pub(crate) fn declare_aggregate_slot(
        &mut self,
        tx: &mut ProgramTx<'_>,
        name: &str,
        is_union: bool,
        stats: &mut ArchiveImportStats,
        max_types: usize,
    ) -> Option<AggregateSlot> {
        if !name.is_empty() {
            if let Some(&id) = self.concrete.get(name) {
                let matches_kind = matches!(
                    (tx.snapshot().types.get(id), is_union),
                    (Some(TypeDef::Union { .. }), true) | (Some(TypeDef::Struct { .. }), false)
                );
                if matches_kind {
                    stats.types_reused += 1;
                    return Some(AggregateSlot {
                        id,
                        already_concrete: true,
                    });
                }
            }
            if let Some(&id) = self.opaque.get(name) {
                stats.types_reused += 1;
                return Some(AggregateSlot {
                    id,
                    already_concrete: false,
                });
            }
        }
        if stats.types_interned >= max_types {
            stats.skipped_items += 1;
            return None;
        }
        let id = if is_union {
            tx.declare_union(name.to_string())
        } else {
            tx.declare_struct(name.to_string())
        };
        stats.types_interned += 1;
        self.existing_count = tx.snapshot().types.len();
        if !name.is_empty() {
            let _prev = self.opaque.insert(name.to_string(), id);
        }
        Some(AggregateSlot {
            id,
            already_concrete: false,
        })
    }

    pub(crate) fn mark_concrete(&mut self, tx: &ProgramTx<'_>, name: &str, id: TypeId) {
        if !name.is_empty() {
            let _old = self.opaque.remove(name);
            let _prev = self.concrete.insert(name.to_string(), id);
        }
        if let Some(def) = tx.snapshot().types.get(id)
            && !matches!(def, TypeDef::Opaque { .. })
        {
            let _d = self.defs.entry(def.clone()).or_insert(id);
        }
    }
}

/// Slot returned by [`ExistingNameCache::declare_aggregate_slot`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct AggregateSlot {
    pub(crate) id: TypeId,
    pub(crate) already_concrete: bool,
}

/// Return `true` when `token` denotes a PE ordinal import (e.g. `#123`, `123`, or `Ordinal_42`)
/// rather than a named symbol.
fn is_ordinal_token(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if let Some(rest) = token.strip_prefix('#') {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = token.strip_prefix("Ordinal_") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    token.bytes().all(|b| b.is_ascii_digit())
}

/// Strip import-thunk wrappers (`imp.`, `DLL!`, `__imp_`) and ELF version / PLT / stdcall-arity
/// suffixes (`@@GLIBC_*`, `@GLIBC_*`, `@plt`, `@16`) while retaining any leading `_`.
///
/// When `name` contains multiple `!` separators, the component after the final `!` is kept.
/// Pure ordinal tokens (e.g. `KERNEL32.dll!#123`, `KERNEL32.dll!Ordinal_42`) remain module-qualified
/// so ordinals from distinct DLLs cannot collide. MSVC-mangled names starting with `?` are not
/// split at `@`.
fn strip_import_and_version(name: &str) -> &str {
    let mut s = name.strip_prefix("imp.").unwrap_or(name);
    if let Some((_dll, tail)) = s.rsplit_once('!')
        && !tail.is_empty()
        && !is_ordinal_token(tail)
    {
        s = tail.strip_prefix("imp.").unwrap_or(tail);
    }
    s = s.strip_prefix("__imp_").unwrap_or(s);
    if !s.starts_with('?')
        && let Some((base, _suffix)) = s.split_once('@')
        && !base.is_empty()
    {
        s = base;
    }
    s
}

/// Normalize a dynamic import, IAT thunk, Mach-O leading-underscore, or PLT symbol name for
/// prototype lookup (`foo@plt`, `foo@GLIBC_*`, `foo@@GLIBC_*`, `imp.foo`, `__imp_foo`,
/// `__imp__foo`, `DLL!foo`, `_foo`).
pub(crate) fn normalize_symbol_for_lookup(name: &str) -> &str {
    let base = strip_import_and_version(name);
    base.strip_prefix('_')
        .filter(|rest| !rest.is_empty())
        .unwrap_or(base)
}

fn lookup_prototype<'a>(
    prototypes: &'a BTreeMap<String, ImportedPrototype>,
    name: &str,
) -> Option<&'a ImportedPrototype> {
    if name.is_empty() {
        return None;
    }
    if let Some(proto) = prototypes.get(name) {
        return Some(proto);
    }
    let base = strip_import_and_version(name);
    if base != name
        && !base.is_empty()
        && let Some(proto) = prototypes.get(base)
    {
        return Some(proto);
    }
    let stripped = normalize_symbol_for_lookup(name);
    if stripped != name && stripped != base && !stripped.is_empty() {
        return prototypes.get(stripped);
    }
    None
}

fn apply_prototypes_to_tx(
    tx: &mut ProgramTx<'_>,
    prototypes: &BTreeMap<String, ImportedPrototype>,
    stats: &mut ArchiveImportStats,
) -> Result<(), LoaderError> {
    let prov = Provenance::certain(ProvenanceKind::Loader, "type_archive");
    let pending_funcs: Vec<gndli_core::Function> = tx
        .snapshot()
        .functions
        .values()
        .filter(|f| f.signature.is_none())
        .filter_map(|f| {
            let proto = lookup_prototype(prototypes, &f.name)?;
            let mut updated = f.clone();
            updated.signature = Some(proto.type_id);
            if proto.noreturn {
                updated.is_noreturn = true;
            }
            if updated.calling_conv.is_none()
                && let Some(ref cc) = proto.calling_conv
                && !cc.is_empty()
            {
                updated.calling_conv = Some(cc.clone());
            }
            updated.provenance = prov.clone();
            Some(updated)
        })
        .collect();
    for func in pending_funcs {
        tx.put_function(func)?;
        stats.functions_typed += 1;
    }

    let pending_syms: Vec<gndli_core::Symbol> = tx
        .snapshot()
        .symbols
        .values()
        .filter(|s| s.ty.is_none() && matches!(s.kind, SymbolKind::Function | SymbolKind::Import))
        .filter_map(|s| {
            let proto = lookup_prototype(prototypes, &s.name)?;
            let mut updated = s.clone();
            updated.ty = Some(proto.type_id);
            updated.provenance = prov.clone();
            Some(updated)
        })
        .collect();
    for sym in pending_syms {
        tx.put_symbol(sym)?;
        stats.symbols_typed += 1;
    }
    Ok(())
}

/// Round `val` up to the next multiple of `align` (saturating on overflow).
pub(crate) const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

/// Clamp `raw` into a valid non-zero power-of-two alignment in `1..=64`.
pub(crate) fn sanitize_align(raw: i32, fallback: u32) -> u32 {
    if raw <= 0 {
        return fallback.clamp(1, 64).next_power_of_two().min(64);
    }
    let u = (raw as u32).clamp(1, 64);
    if u.is_power_of_two() {
        u
    } else {
        u.next_power_of_two().min(64)
    }
}
