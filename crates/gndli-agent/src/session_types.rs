// SPDX-License-Identifier: MIT OR Apache-2.0
//! Session-level C-header / `.gdt` type-archive import, auto-wiring, custom-ISA discovery,
//! `LoaderAgent::recommend_load_plan` MCP handlers, and `@file:line` / `@Struct.field` resolution.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use gndli_core::{Address, ArchId, Endianness, SourceRole};
#[cfg(not(target_arch = "wasm32"))]
use gndli_loader::MAX_ARCHIVE_FILE_BYTES;
use gndli_loader::{
    ArchiveImportStats, BinaryFormat, DataModel, TypeArchiveFormat, TypeArchiveOptions,
    detect_type_archive_format, import_c_header_str, import_type_archive_bytes,
};
use gndli_query::{
    LayoutDriftChecker, SourceMountRegistry, SourceSpan, SourceSpanChain, SourceSpanIndex,
    parse_file_line_selector, parse_struct_field_selector,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_sleigh::{LanguageRegistry, infer_arch_id};
use serde::{Deserialize, Serialize};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

use crate::codec::{
    LanguageSelection, format_hex_addr, infer_language_id_for_format, known_custom_language_id,
};
use crate::error::AgentError;
#[cfg(not(target_arch = "wasm32"))]
use crate::sandbox::SandboxMode;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::read_regular_file_bounded_checked;
use crate::session::{ProjectSession, SessionInner};
use crate::types_parse::format_type_brief;

/// Well-known relative subdirectories under a Ghidra `Features/` tree or flat archive dir.
#[cfg(not(target_arch = "wasm32"))]
const GHIDRA_ARCHIVE_REL_DIRS: &[&str] = &[
    "",
    "Base/data/typeinfo/generic",
    "Base/data/typeinfo/win32",
    "Base/data/typeinfo/mac_10.9",
    "Base/data/typeinfo/golang",
    "Rust/data/typeinfo",
    "generic",
    "win32",
    "mac_10.9",
    "golang",
];

/// Well-known Ghidra type-archive filenames added for Go / Rust runtime markers.
pub(crate) fn runtime_extra_archives(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let is_go = bytes.windows(10).any(|w| w == b".gopclntab")
        || bytes.windows(10).any(|w| w == b"runtime.go")
        || bytes.windows(14).any(|w| w == b"\xff Go buildinf:");
    if is_go {
        out.push("golang_1.23_anybit_any.gdt".to_string());
    }
    let is_rust = bytes.windows(13).any(|w| w == b"rust_begin_un")
        || bytes.windows(12).any(|w| w == b"core::panick");
    if is_rust {
        out.push("rust-common.gdt".to_string());
    }
    out
}

/// Resolve each requested `.gdt` filename against `type_archive_dir` (and optional sibling
/// `../Features` of `sleigh_dir`), preserving deterministic request order and skipping duplicates.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn resolve_archive_paths(
    names: &[String],
    type_archive_dir: Option<&Path>,
    sleigh_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(d) = type_archive_dir
        && d.is_dir()
    {
        roots.push(d.to_path_buf());
    }
    if let Some(sd) = sleigh_dir {
        let sibling = sd.join("../Features");
        if sibling.is_dir() {
            roots.push(sibling);
        }
    }
    let mut resolved = Vec::new();
    let mut seen = BTreeSet::new();
    for name in names {
        if !seen.insert(name.as_str()) {
            continue;
        }
        'search: for root in &roots {
            for rel in GHIDRA_ARCHIVE_REL_DIRS {
                let cand = if rel.is_empty() {
                    root.join(name)
                } else {
                    root.join(rel).join(name)
                };
                if cand.is_file() {
                    resolved.push(cand);
                    break 'search;
                }
            }
        }
    }
    resolved
}

/// Scan `sleigh_dir` to resolve an `ArchId::Custom(id)` to its registered Ghidra language ID.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_custom_language_in_dir(
    sleigh_dir: &Path,
    arch: ArchId,
) -> Option<CustomLangMatch> {
    let mut reg = LanguageRegistry::new();
    if reg.scan_processors_dir(sleigh_dir).is_err() {
        return None;
    }
    for def in reg.list() {
        if infer_arch_id(def) == arch {
            return Some(CustomLangMatch {
                language_id: def.id.clone(),
                compiler_id: def.compilers.first().map(|c| c.id.clone()),
            });
        }
    }
    None
}

/// Result of resolving an `ArchId::Custom` against a scanned [`LanguageRegistry`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub(crate) struct CustomLangMatch {
    pub(crate) language_id: String,
    pub(crate) compiler_id: Option<String>,
}

/// Resolve language ID + compiler ID for `(format, arch, endian)`, falling back to scanning
/// `sleigh_dir` for arbitrary `ArchId::Custom` entries not in the static table.
pub(crate) fn resolve_language_selection(
    format: BinaryFormat,
    arch: ArchId,
    endian: Endianness,
    sleigh_dir: Option<&Path>,
) -> Result<LanguageSelection, AgentError> {
    if let Ok(sel) = infer_language_id_for_format(format, arch, endian) {
        return Ok(sel);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(sd) = sleigh_dir
        && sd.is_dir()
        && let Some(found) = resolve_custom_language_in_dir(sd, arch)
    {
        return Ok(LanguageSelection {
            language_id: found.language_id,
            compiler_id: found.compiler_id,
            preferred_archives: Vec::new(),
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _unused = sleigh_dir;
    infer_language_id_for_format(format, arch, endian)
}

fn infer_session_ptr_bytes(inner: &SessionInner) -> u32 {
    if let Some(ref db) = inner.db {
        if let Some(p) = db.arch().default_pointer_bytes() {
            return u32::from(p);
        }
        if let ArchId::Custom(id) = db.arch()
            && let Some(lang) = known_custom_language_id(id)
        {
            if lang.contains(":16:") {
                return 2;
            }
            if lang.contains(":32:") {
                return 4;
            }
            if lang.contains(":64:") {
                return 8;
            }
        }
        if let Some(sp) = db.default_space()
            && sp.addr_bytes > 0
        {
            return u32::from(sp.addr_bytes);
        }
    }
    if let Some(ref isa) = inner.isa
        && isa.info().addr_bits > 0
    {
        return isa.info().addr_bits.div_ceil(8).clamp(1, 64);
    }
    8
}

fn default_options_for_session(
    inner: &SessionInner,
    archive_fmt: Option<TypeArchiveFormat>,
) -> TypeArchiveOptions {
    if archive_fmt == Some(TypeArchiveFormat::GhidraGdt) {
        // Leave `data_model: None` so `.gdt` `DataTypeManager` metadata governs scalar widths.
        return TypeArchiveOptions::new();
    }
    let format = inner
        .load_report
        .as_ref()
        .map_or(BinaryFormat::Unknown, |r| r.format);
    let ptr = infer_session_ptr_bytes(inner);
    TypeArchiveOptions::new().with_data_model(DataModel::for_target_with_ptr(format, ptr))
}

fn classify_dwarf_file_role(mounts: &SourceMountRegistry, file: &str) -> SourceRole {
    let norm_file = file.replace('\\', "/");
    let mut best_len = 0usize;
    let mut best_role = SourceRole::FirstParty;
    for entry in mounts.entries() {
        let root = entry.root_label.replace('\\', "/");
        let root_trim = root.trim_end_matches('/');
        if !root_trim.is_empty()
            && (norm_file == root_trim
                || (norm_file.starts_with(root_trim)
                    && norm_file.as_bytes().get(root_trim.len()) == Some(&b'/')))
            && root_trim.len() > best_len
        {
            best_len = root_trim.len();
            best_role = entry.role;
        }
        for (from_prefix, _to_prefix) in &entry.path_remap {
            let from_norm = from_prefix.replace('\\', "/");
            let from_trim = from_norm.trim_end_matches('/');
            if !from_trim.is_empty()
                && (norm_file == from_trim
                    || (norm_file.starts_with(from_trim)
                        && norm_file.as_bytes().get(from_trim.len()) == Some(&b'/')))
                && from_trim.len() > best_len
            {
                best_len = from_trim.len();
                best_role = entry.role;
            }
        }
    }
    best_role
}

#[cfg(not(target_arch = "wasm32"))]
fn read_archive_file_checked(path: &Path, sandbox: SandboxMode) -> Result<Vec<u8>, AgentError> {
    let lmeta = std::fs::symlink_metadata(path)?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        if sandbox.is_secure() {
            sandbox.check_regular_input(path)?;
        }
        return Err(AgentError::InvalidArgument(format!(
            "type archive path `{}` must be a regular non-symlink file",
            path.display()
        )));
    }
    let cap = usize::try_from(MAX_ARCHIVE_FILE_BYTES).unwrap_or(64 * 1024 * 1024);
    read_regular_file_bounded_checked(path, cap, sandbox)
}

fn refresh_caches_after_type_import(
    inner: &mut SessionInner,
    base_rev: gndli_core::RevisionId,
    new_rev: gndli_core::RevisionId,
) {
    if base_rev == new_rev {
        return;
    }
    // Raw instruction bytes did not change; keep lifted CFGs while dropping stale IR/decomp.
    crate::session_gate::rekey_rev_map(&mut inner.lifted_cache, base_rev, new_rev, |_| true);
    inner.decomp_cache.clear();
    inner.decomp_cache_has_rust.clear();
    inner.mid_cache.clear();
    inner.facts_cache = None;
    inner.findings_cache = None;
}

impl ProjectSession {
    /// Set or clear the directory searched for matching `.gdt` / `.h` type archives on auto-load.
    pub fn set_type_archive_dir(&self, dir: Option<PathBuf>) -> Result<(), AgentError> {
        self.lock()?.type_archive_dir = dir;
        Ok(())
    }

    /// Return the configured type-archive search directory, if any.
    pub fn type_archive_dir(&self) -> Result<Option<PathBuf>, AgentError> {
        Ok(self.lock()?.type_archive_dir.clone())
    }

    /// Import a C header (`.h`) or Ghidra type archive (`.gdt`) from in-memory `bytes` into the
    /// active `ProgramDb`, returning deterministic counters and diagnostics.
    pub fn import_type_archive_bytes(
        &self,
        bytes: &[u8],
        options: Option<&TypeArchiveOptions>,
    ) -> Result<ArchiveImportStats, AgentError> {
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("import type archive")?;
        let detected = detect_type_archive_format(bytes);
        let eff_opts = options
            .cloned()
            .unwrap_or_else(|| default_options_for_session(&inner, detected));
        let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
        let base_rev = db.revision();
        let index = import_type_archive_bytes(db, bytes, &eff_opts)?;
        let new_rev = db.revision();
        refresh_caches_after_type_import(&mut inner, base_rev, new_rev);
        Ok(index.stats)
    }

    /// Import a C header string into the active `ProgramDb`.
    pub fn import_c_header(
        &self,
        source: &str,
        options: Option<&TypeArchiveOptions>,
    ) -> Result<ArchiveImportStats, AgentError> {
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("import C header")?;
        let eff_opts = options.cloned().unwrap_or_else(|| {
            default_options_for_session(&inner, Some(TypeArchiveFormat::CHeader))
        });
        let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
        let base_rev = db.revision();
        let index = import_c_header_str(db, source, &eff_opts)?;
        let new_rev = db.revision();
        refresh_caches_after_type_import(&mut inner, base_rev, new_rev);
        Ok(index.stats)
    }

    /// Session-derived default [`TypeArchiveOptions`] for `archive_fmt`: the loaded target's
    /// data model for C headers / unknown formats, and `data_model: None` for `.gdt` archives.
    pub(crate) fn default_type_archive_options(
        &self,
        archive_fmt: Option<TypeArchiveFormat>,
    ) -> Result<TypeArchiveOptions, AgentError> {
        let inner = self.lock()?;
        Ok(default_options_for_session(&inner, archive_fmt))
    }

    /// Read a bounded regular non-symlink `.h` / `.gdt` file under the strict meet of
    /// `caller_sandbox` and this session's [`SandboxMode`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_type_archive_file_in_sandbox(
        &self,
        path: &Path,
        caller_sandbox: SandboxMode,
    ) -> Result<Vec<u8>, AgentError> {
        let sandbox = crate::sandbox::strict_meet_sandbox(caller_sandbox, self.sandbox_mode()?);
        read_archive_file_checked(path, sandbox)
    }

    /// Read a bounded regular non-symlink `.h` or `.gdt` file and import it into the active DB.
    ///
    /// Rejects symlinks unconditionally (matching [`gndli_loader::import_type_archive_file`]) and
    /// surfaces a `sandbox_violation` error code when [`SandboxMode::Secure`] is active.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn import_type_archive_file(
        &self,
        path: &Path,
        options: Option<&TypeArchiveOptions>,
    ) -> Result<ArchiveImportStats, AgentError> {
        let sandbox = self.sandbox_mode()?;
        let bytes = read_archive_file_checked(path, sandbox)?;
        self.import_type_archive_bytes(&bytes, options)
    }

    /// Auto-select and import matching `.gdt` archives for the currently loaded binary from
    /// `type_archive_dir` (or sibling `../Features` of the configured `sleigh_dir`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn auto_load_type_archives(
        &self,
        type_archive_dir: Option<&Path>,
    ) -> Result<Vec<ArchiveImportStats>, AgentError> {
        let (names, sleigh_dir, configured_dir, sandbox) = {
            let inner = self.lock()?;
            let db = inner.db.as_ref().ok_or(AgentError::NoProjectLoaded)?;
            let format = inner
                .load_report
                .as_ref()
                .map_or(BinaryFormat::Unknown, |r| r.format);
            let mut names = match resolve_language_selection(
                format,
                db.arch(),
                db.endian(),
                inner.resolved_sleigh_dir().as_deref(),
            ) {
                Ok(sel) => sel.preferred_archives,
                Err(_err) => Vec::new(),
            };
            if let Some(ref raw) = inner.raw_image_bytes {
                names.extend(runtime_extra_archives(raw));
            }
            (
                names,
                inner.resolved_sleigh_dir(),
                inner.type_archive_dir.clone(),
                inner.sandbox_mode,
            )
        };
        let search_dir = type_archive_dir.or(configured_dir.as_deref());
        if let Some(sd) = search_dir
            && sandbox.is_secure()
        {
            sandbox.check_regular_dir(sd)?;
        }
        let paths = resolve_archive_paths(&names, search_dir, sleigh_dir.as_deref());
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            out.push(self.import_type_archive_file(&p, None)?);
        }
        Ok(out)
    }
}

/// Resolved function reference inside [`SourceResolveDto::FileLine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFuncRefDto {
    /// Function name.
    pub name: String,
    /// Hex function entry address.
    pub entry: String,
}

/// Strongly-typed result returned by [`ProjectSession::resolve_source_selector_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceResolveDto {
    /// Resolution of an `@file:line` selector.
    FileLine {
        /// Original selector string.
        selector: String,
        /// Matched file suffix.
        file: String,
        /// Matched 1-based line number.
        line: u32,
        /// Matching hex PC addresses.
        addresses: Vec<String>,
        /// Deduplicated functions enclosing the matching addresses.
        functions: Vec<SourceFuncRefDto>,
        /// `true` when at least one address matched.
        matched: bool,
    },
    /// Resolution of an `@Struct.field` selector.
    StructField {
        /// Original selector string.
        selector: String,
        /// Target struct name.
        #[serde(rename = "struct")]
        struct_name: String,
        /// Target field name.
        field: String,
        /// Interned struct `TypeId` when matched.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        type_id: Option<u64>,
        /// Field byte offset when matched.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        offset: Option<u64>,
        /// Field `TypeId` when matched.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field_type_id: Option<u64>,
        /// Brief formatted field type when matched.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field_type: Option<String>,
        /// Optional field byte size when matched.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field_size: Option<Option<u64>>,
        /// `true` when the struct field was found.
        matched: bool,
    },
}

impl ProjectSession {
    /// Resolve a `G30` source selector (`@file:line` or `@Struct.field`) against the active
    /// `ProgramDb`, returning a strongly-typed [`SourceResolveDto`].
    pub fn resolve_source_selector_dto(
        &self,
        selector: &str,
        exclude_roles: &[SourceRole],
    ) -> Result<SourceResolveDto, AgentError> {
        let inner = self.lock()?;
        let view = inner.view()?;
        let mut excluded: BTreeSet<SourceRole> = exclude_roles.iter().copied().collect();
        for role in [
            SourceRole::FirstParty,
            SourceRole::ThirdParty,
            SourceRole::Generated,
            SourceRole::Leak,
            SourceRole::Unknown,
        ] {
            if inner.source_mounts.is_role_excluded(role) {
                let _ins = excluded.insert(role);
            }
        }

        if let Some((file, line)) = parse_file_line_selector(selector) {
            let mut index = SourceSpanIndex::default();
            for ann in view.annotations() {
                if ann.key != "dwarf.line" {
                    continue;
                }
                if let Some((f, l_str)) = ann.text.rsplit_once(':')
                    && let Ok(l_num) = l_str.trim().parse::<u32>()
                {
                    let role = classify_dwarf_file_role(&inner.source_mounts, f);
                    index.insert(SourceSpanChain {
                        pc: ann.addr,
                        frames: vec![SourceSpan {
                            file: f.to_string(),
                            line: l_num,
                            col: 1,
                            role,
                            unverified_source: false,
                        }],
                        spelling_span: None,
                        expansion_span: None,
                        icf_group: None,
                    });
                }
            }
            let pcs: Vec<Address> = index.pcs_for_file_line_filtered(file, line, &excluded);
            let addrs: Vec<String> = pcs.iter().map(|a| format_hex_addr(a.offset)).collect();
            let funcs: Vec<SourceFuncRefDto> = pcs
                .iter()
                .filter_map(|pc| {
                    view.functions().find(|f| {
                        f.entry == *pc
                            || f.size.is_some_and(|sz| {
                                f.entry.space == pc.space
                                    && pc.offset >= f.entry.offset
                                    && pc.offset < f.entry.offset.saturating_add(sz)
                            })
                    })
                })
                .map(|f| {
                    (
                        f.id.0,
                        SourceFuncRefDto {
                            name: f.name.clone(),
                            entry: format_hex_addr(f.entry.offset),
                        },
                    )
                })
                .collect::<BTreeMap<u64, SourceFuncRefDto>>()
                .into_values()
                .collect();
            return Ok(SourceResolveDto::FileLine {
                selector: selector.to_string(),
                file: file.to_string(),
                line,
                addresses: addrs,
                functions: funcs,
                matched: !pcs.is_empty(),
            });
        }

        if let Some((st_name, field_name)) = parse_struct_field_selector(selector) {
            if let Some((tid, field)) =
                LayoutDriftChecker::lookup_struct_field(selector, view.types())
            {
                let field_type = format_type_brief(view.types(), field.ty, 0);
                let field_size = view.types().size_of(field.ty).unwrap_or(None);
                return Ok(SourceResolveDto::StructField {
                    selector: selector.to_string(),
                    struct_name: st_name.to_string(),
                    field: field_name.to_string(),
                    type_id: Some(tid.0),
                    offset: Some(field.offset),
                    field_type_id: Some(field.ty.0),
                    field_type: Some(field_type),
                    field_size: Some(field_size),
                    matched: true,
                });
            }
            return Ok(SourceResolveDto::StructField {
                selector: selector.to_string(),
                struct_name: st_name.to_string(),
                field: field_name.to_string(),
                type_id: None,
                offset: None,
                field_type_id: None,
                field_type: None,
                field_size: None,
                matched: false,
            });
        }

        Err(AgentError::InvalidArgument(format!(
            "invalid source selector `{selector}` (expected `@file:line` or `@Struct.field`)"
        )))
    }

    /// Resolve a `G30` source selector (`@file:line` or `@Struct.field`) against the active
    /// `ProgramDb` (`dwarf.line` annotations + `TypeStore`), respecting `exclude_roles`.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn resolve_source_selector(
        &self,
        selector: &str,
        exclude_roles: &[SourceRole],
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(
            self.resolve_source_selector_dto(selector, exclude_roles)?,
        )?)
    }
}
