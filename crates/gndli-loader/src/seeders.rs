//! Language-specific symbol/function seeders: Go `.gopclntab`, Rust/C++ demangling, and C++
//! vtable scanning.
//!
//! Strictly bounds-checked, deterministic, `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean.

use gndli_core::{
    Address, AddressSpaceId, Annotation, Confidence, Endianness, FastMap, FastSet, Perms,
    ProgramDb, ProgramView, Provenance, ProvenanceKind, SymbolKind, read_u32_be, read_u32_le,
    read_u64_be, read_u64_le,
};
use object::{File, Object, ObjectSection, ObjectSegment, SectionKind};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
pub use crate::seeders_ext::{
    CppRttiInfo, JNI_SIGNATURE_KEY, JniNativeMethodEntry, PyMethodDefEntry, RUST_PANIC_LOC_KEY,
    RustPanicLocation, is_valid_jni_signature, resolve_itanium_rtti, scan_cpp_rtti,
    scan_jni_native_methods, scan_py_method_defs, scan_rust_panic_locations,
    seed_jni_native_methods_into, seed_py_method_defs_into, seed_rust_panic_locations,
};
pub use crate::seeders_msvc::{
    LIB_BOUNDARY_KEY, LibraryDemarcation, LibraryMatch, LibraryRegion, MSVC_RTTI_KEY, MsvcRttiInfo,
    MsvcTypeKind, demangle_msvc_rtti_name, demarcate_library_functions, resolve_msvc_rtti,
    scan_msvc_rtti, seed_library_demarcations, seed_msvc_rtti_into,
};

/// Go 1.18–1.19 `.gopclntab` magic (`0xfffffff0`).
pub const GOPCLNTAB_MAGIC_118: u32 = 0xffff_fff0;

/// Go 1.20+ `.gopclntab` magic (`0xfffffff1`).
pub const GOPCLNTAB_MAGIC_120: u32 = 0xffff_fff1;

/// Maximum number of functions parsed from a single `.gopclntab` (OOM/DoS guard).
const MAX_GOPCLNTAB_FUNCS: usize = 500_000;

/// Maximum length of a single symbol name decoded from `.gopclntab` or passed to a demangler.
const MAX_SYMBOL_NAME_LEN: usize = 4_096;

/// Maximum length of a demangled symbol string accepted from `cpp_demangle` / `rustc-demangle`.
const MAX_DEMANGLED_NAME_LEN: usize = 65_536;

/// Annotation key storing the primary raw mangled symbol name at an address when
/// [`demangle_program_symbols`] renames symbols in place. Per-symbol raw names are also preserved
/// under `symbol.mangled.<symbol_id>` so colliding addresses (e.g., imports at `0` or aliases)
/// never overwrite one another.
pub const SYMBOL_MANGLED_KEY: &str = "symbol.mangled";

/// Single function entry extracted from a Go `.gopclntab` section.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GoFuncEntry {
    /// Resolved entry virtual address (or `entry_off` if `text_start` was 0 and no hint was given).
    pub entry_va: u64,
    /// Optional byte size derived from adjacent `ftab` entries.
    pub size: Option<u64>,
    /// Function name from `funcnametab`.
    pub name: String,
}

/// Parsed summary of a Go 1.18+ `.gopclntab` table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GopclntabReport {
    /// Header magic (`GOPCLNTAB_MAGIC_118` or `GOPCLNTAB_MAGIC_120`).
    pub magic: u32,
    /// Detected table endianness.
    pub endian: Endianness,
    /// Instruction quantum (`minLC`: 1, 2, or 4).
    pub min_lc: u8,
    /// Pointer size in bytes (4 or 8).
    pub ptr_size: u8,
    /// Effective `text_start` base used to resolve function `entry_va`s.
    pub text_start: u64,
    /// Extracted function entries in ascending `ftab` order.
    pub functions: Vec<GoFuncEntry>,
}

pub(crate) fn read_u32_end(data: &[u8], off: usize, endian: Endianness) -> Option<u32> {
    match endian {
        Endianness::Little => read_u32_le(data, off),
        Endianness::Big => read_u32_be(data, off),
    }
}

pub(crate) fn read_ptr_end(
    data: &[u8],
    off: usize,
    ptr_size: u8,
    endian: Endianness,
) -> Option<u64> {
    if ptr_size == 8 {
        match endian {
            Endianness::Little => read_u64_le(data, off),
            Endianness::Big => read_u64_be(data, off),
        }
    } else {
        read_u32_end(data, off, endian).map(u64::from)
    }
}

/// Parse a Go 1.18–1.19 (`0xfffffff0`) or Go 1.20+ (`0xfffffff1`) `.gopclntab` buffer.
///
/// When the header's `textStart` field is `0` (common in Go 1.20+ ELFs where `runtime.moduledata`
/// supplies the base at link/load time), `text_start_hint` is added to each `entryOff` if provided.
pub fn parse_gopclntab(
    data: &[u8],
    text_start_hint: Option<u64>,
) -> Result<GopclntabReport, LoaderError> {
    if data.len() < 8 {
        return Err(LoaderError::Seeder(
            "gopclntab truncated before 8-byte preamble".to_string(),
        ));
    }
    let le_magic = read_u32_le(data, 0)
        .ok_or_else(|| LoaderError::Seeder("gopclntab missing magic".to_string()))?;
    let be_magic = read_u32_be(data, 0)
        .ok_or_else(|| LoaderError::Seeder("gopclntab missing magic".to_string()))?;

    let (magic, endian) = if le_magic == GOPCLNTAB_MAGIC_118 || le_magic == GOPCLNTAB_MAGIC_120 {
        (le_magic, Endianness::Little)
    } else if be_magic == GOPCLNTAB_MAGIC_118 || be_magic == GOPCLNTAB_MAGIC_120 {
        (be_magic, Endianness::Big)
    } else {
        return Err(LoaderError::Seeder(format!(
            "unsupported gopclntab magic {le_magic:#010x}"
        )));
    };
    let (min_lc, ptr_size) = (data[6], data[7]);
    if data[4] != 0 || data[5] != 0 || !matches!(min_lc, 1 | 2 | 4) || !matches!(ptr_size, 4 | 8) {
        return Err(LoaderError::Seeder(
            "invalid gopclntab header flags".to_string(),
        ));
    }

    let ps = usize::from(ptr_size);
    let header_len = 8 + 8 * ps;
    if data.len() < header_len {
        return Err(LoaderError::Seeder(format!(
            "gopclntab truncated: need {header_len}-byte header, got {}",
            data.len()
        )));
    }

    let field = |idx: usize| -> Result<u64, LoaderError> {
        read_ptr_end(data, 8 + idx * ps, ptr_size, endian)
            .ok_or_else(|| LoaderError::Seeder(format!("truncated gopclntab header field {idx}")))
    };
    let nfunc_u64 = field(0)?;
    let _nfiles = field(1)?;
    let hdr_text_start = field(2)?;
    let funcname_off_u64 = field(3)?;
    let _cu_off = field(4)?;
    let _filetab_off = field(5)?;
    let _pctab_off = field(6)?;
    let pcln_off_u64 = field(7)?;

    if nfunc_u64 > MAX_GOPCLNTAB_FUNCS as u64 {
        return Err(LoaderError::Seeder(format!(
            "gopclntab nfunc {nfunc_u64} exceeds limit {MAX_GOPCLNTAB_FUNCS}"
        )));
    }
    let nfunc = usize::try_from(nfunc_u64)
        .map_err(|_err| LoaderError::Seeder("gopclntab nfunc exceeds usize".to_string()))?;
    let funcname_off = usize::try_from(funcname_off_u64).map_err(|_err| {
        LoaderError::Seeder("gopclntab funcnameOffset exceeds usize".to_string())
    })?;
    let pcln_off = usize::try_from(pcln_off_u64)
        .map_err(|_err| LoaderError::Seeder("gopclntab pclnOffset exceeds usize".to_string()))?;

    if funcname_off > data.len() || pcln_off > data.len() {
        return Err(LoaderError::Seeder(
            "gopclntab section offset exceeds table length".to_string(),
        ));
    }

    // In Go 1.18+, each `functab` entry is two `u32` fields (`entryoff`, `funcoff`) = 8 bytes.
    let ftab_bytes = nfunc
        .checked_mul(8)
        .ok_or_else(|| LoaderError::Seeder("gopclntab ftab size overflow".to_string()))?;
    let ftab_end = pcln_off
        .checked_add(ftab_bytes)
        .ok_or_else(|| LoaderError::Seeder("gopclntab ftab end overflow".to_string()))?;
    if ftab_end > data.len() {
        return Err(LoaderError::Seeder(format!(
            "gopclntab ftab [{pcln_off:#x}, {ftab_end:#x}) exceeds length {:#x}",
            data.len()
        )));
    }

    let text_start = if hdr_text_start != 0 {
        hdr_text_start
    } else {
        text_start_hint.unwrap_or(0)
    };

    let has_sentinel = ftab_end.checked_add(4).is_some_and(|e| e <= data.len());
    let mut functions = Vec::with_capacity(nfunc.min(4_096));

    for i in 0..nfunc {
        let entry_pos = pcln_off + i * 8;
        let entry_off = read_u32_end(data, entry_pos, endian)
            .ok_or_else(|| LoaderError::Seeder("truncated ftab entryoff".to_string()))?;
        let func_off = read_u32_end(data, entry_pos + 4, endian)
            .ok_or_else(|| LoaderError::Seeder("truncated ftab funcoff".to_string()))?;

        let func_pos = pcln_off
            .checked_add(func_off as usize)
            .ok_or_else(|| LoaderError::Seeder("gopclntab _func offset overflow".to_string()))?;
        let name_field_pos = func_pos
            .checked_add(4)
            .ok_or_else(|| LoaderError::Seeder("gopclntab _func nameoff overflow".to_string()))?;
        let name_off_raw = read_u32_end(data, name_field_pos, endian)
            .ok_or_else(|| LoaderError::Seeder(format!("truncated _func record at index {i}")))?
            as i32;
        if name_off_raw < 0 {
            continue;
        }
        let Some(name_start) = funcname_off.checked_add(name_off_raw as usize) else {
            continue;
        };
        if name_start >= data.len() {
            continue;
        }
        let max_end = name_start
            .saturating_add(MAX_SYMBOL_NAME_LEN)
            .min(data.len());
        let slice = &data[name_start..max_end];
        let Some(nul) = slice.iter().position(|&b| b == 0) else {
            continue;
        };
        if nul == 0 {
            continue;
        }
        let name = String::from_utf8_lossy(&slice[..nul]).into_owned();
        let entry_va = text_start
            .checked_add(u64::from(entry_off))
            .ok_or_else(|| LoaderError::Seeder("gopclntab entry VA overflow".to_string()))?;

        let size = if i + 1 < nfunc || has_sentinel {
            read_u32_end(data, pcln_off + (i + 1) * 8, endian)
                .and_then(|next_off| next_off.checked_sub(entry_off))
                .filter(|&d| d > 0)
                .map(u64::from)
        } else {
            None
        };

        functions.push(GoFuncEntry {
            entry_va,
            size,
            name,
        });
    }

    Ok(GopclntabReport {
        magic,
        endian,
        min_lc,
        ptr_size,
        text_start,
        functions,
    })
}

/// Locate `.gopclntab` (or `__gopclntab` on Mach-O) inside a raw binary container and parse it.
///
/// Returns `Ok(None)` when the binary contains no `.gopclntab` section.
pub fn extract_gopclntab_from_bytes(
    file_bytes: &[u8],
) -> Result<Option<GopclntabReport>, LoaderError> {
    let file = File::parse(file_bytes)
        .map_err(|err| LoaderError::Seeder(format!("failed parsing container: {err}")))?;
    let mut pclntab_data: Option<&[u8]> = None;
    let mut text_va: Option<u64> = None;
    let mut fallback_text_va: Option<u64> = None;

    for sec in file.sections() {
        let Ok(name) = sec.name() else {
            continue;
        };
        if name == ".gopclntab" || name == "__gopclntab" {
            let data = sec.data().map_err(|err| {
                LoaderError::Seeder(format!("failed reading {name} section: {err}"))
            })?;
            pclntab_data = Some(data);
        } else if (name == ".text" || name == "__text") && text_va.is_none() {
            text_va = Some(sec.address());
        } else if sec.kind() == SectionKind::Text && fallback_text_va.is_none() {
            fallback_text_va = Some(sec.address());
        }
    }
    let text_va = text_va
        .or(fallback_text_va)
        .or_else(|| file.segments().find(|s| s.size() > 0).map(|s| s.address()));
    let Some(data) = pclntab_data else {
        return Ok(None);
    };
    parse_gopclntab(data, text_va).map(Some)
}

/// Seed Go functions extracted from `file_bytes`'s `.gopclntab` into `db` (skipping entries that
/// already have a named function at the target address). Returns the number of inserted functions.
pub fn seed_gopclntab_into(
    db: &mut ProgramDb,
    file_bytes: &[u8],
    space: AddressSpaceId,
    rebase_delta: i128,
) -> Result<usize, LoaderError> {
    let Some(report) = extract_gopclntab_from_bytes(file_bytes)? else {
        return Ok(0);
    };
    let mut existing: FastSet<Address> = db.view().functions().map(|f| f.entry).collect();
    let prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(9_500),
        0,
        "gopclntab",
    )?;
    let mut tx = db.begin();
    let mut added = 0usize;
    for entry in &report.functions {
        let shifted = i128::from(entry.entry_va) + rebase_delta;
        let Ok(va) = u64::try_from(shifted) else {
            continue;
        };
        let addr = Address::new(space, va);
        if !existing.insert(addr) {
            continue;
        }
        let _sym_id = tx.add_symbol(
            entry.name.clone(),
            addr,
            entry.size.unwrap_or(0),
            SymbolKind::Function,
            None,
            prov.clone(),
        )?;
        let _func_id = tx.add_function(addr, entry.name.clone(), entry.size, None, prov.clone())?;
        added += 1;
    }
    if added > 0 {
        let _rev = tx.commit()?;
    }
    Ok(added)
}

// ---------------------------------------------------------------------------
// Rust & C++ demangling
// ---------------------------------------------------------------------------

/// Source language detected by [`demangle_symbol`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SymbolLang {
    /// Rust (legacy or v0 mangling).
    Rust,
    /// C++ (Itanium ABI mangling).
    Cpp,
}

/// Demangled symbol returned by [`demangle_symbol`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DemangledSymbol {
    /// Original mangled symbol name.
    pub raw: String,
    /// Human-readable demangled name (Rust trailing disambiguator hash stripped).
    pub demangled: String,
    /// Detected language mangling scheme.
    pub lang: SymbolLang,
}

/// Bounded `fmt::Write` sink that aborts formatting before allocating past `limit` bytes (guards
/// against exponential `S_`-DAG expansion bombs in mangled C++ / Rust identifiers).
struct BoundedWriter {
    buf: String,
    limit: usize,
}

impl BoundedWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buf: String::new(),
            limit,
        }
    }
}

impl core::fmt::Write for BoundedWriter {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        if self
            .buf
            .len()
            .checked_add(s.len())
            .is_none_or(|n| n > self.limit)
        {
            return Err(core::fmt::Error);
        }
        self.buf.push_str(s);
        Ok(())
    }
}

fn try_demangle_rust(candidate: &str, core: &str, raw: &str) -> Option<DemangledSymbol> {
    if let Ok(dem) = rustc_demangle::try_demangle(candidate) {
        let mut out = BoundedWriter::new(MAX_DEMANGLED_NAME_LEN);
        if core::fmt::write(&mut out, format_args!("{dem:#}")).is_ok()
            && !out.buf.is_empty()
            && out.buf != core
        {
            return Some(DemangledSymbol {
                raw: raw.to_string(),
                demangled: out.buf,
                lang: SymbolLang::Rust,
            });
        }
    }
    None
}

fn try_demangle_cpp(candidate: &str, core: &str, raw: &str) -> Option<DemangledSymbol> {
    if let Ok(sym) = cpp_demangle::Symbol::new(candidate) {
        let mut out = BoundedWriter::new(MAX_DEMANGLED_NAME_LEN);
        if sym
            .structured_demangle(&mut out, &cpp_demangle::DemangleOptions::default())
            .is_ok()
            && !out.buf.is_empty()
            && out.buf != core
        {
            return Some(DemangledSymbol {
                raw: raw.to_string(),
                demangled: out.buf,
                lang: SymbolLang::Cpp,
            });
        }
    }
    None
}

/// Attempt to demangle a Rust (legacy/v0) or C++ (Itanium ABI) symbol name.
///
/// Handles Mach-O leading-underscore prefixes (`__Z...`, `___Z...`, `____Z..._block_invoke`,
/// `__ZN...`, `___ZN...`, `__R...`, `___R...`) and strips trailing ELF `@VER`/`@@VER` suffixes
/// before demangling while keeping the unmodified input in [`DemangledSymbol::raw`].
///
/// Returns `None` for unmangled names, oversized inputs (`> 4096` bytes), or unsupported schemes.
#[must_use]
pub fn demangle_symbol(raw: &str) -> Option<DemangledSymbol> {
    if raw.is_empty() || raw.len() > MAX_SYMBOL_NAME_LEN {
        return None;
    }
    // Strip trailing version suffix (e.g. `@@CXXABI_1.3`) when inspecting.
    let core = raw.split('@').next().unwrap_or(raw);
    if core.is_empty() {
        return None;
    }

    // Try Rust first (`rustc-demangle` accepts `_R`/`__R` v0 and `_ZN`/`__ZN` legacy).
    if let Some(dem) = try_demangle_rust(core, core, raw) {
        return Some(dem);
    }
    // Mach-O extra leading underscore on `__ZN...` / `__R...` (never use unbounded trimming).
    if (core.starts_with("___ZN") || core.starts_with("___R"))
        && let Some(stripped) = core.strip_prefix("__")
        && let Some(dem) = try_demangle_rust(stripped, core, raw)
    {
        return Some(dem);
    }

    // Try C++ Itanium ABI (`_Z...`, `__Z...`, `___Z..._block_invoke`, `____Z..._block_invoke`).
    if (core.starts_with("_Z")
        || core.starts_with("__Z")
        || core.starts_with("___Z")
        || core.starts_with("____Z"))
        && let Some(dem) = try_demangle_cpp(core, core, raw)
    {
        return Some(dem);
    }
    // Mach-O leading-underscore `___Z<encoding>` without a `_block_invoke` suffix.
    if core.starts_with("___Z")
        && let Some(stripped) = core.strip_prefix("__")
        && let Some(dem) = try_demangle_cpp(stripped, core, raw)
    {
        return Some(dem);
    }

    None
}

struct PendingDemangle {
    sym: gndli_core::Symbol,
    dem: DemangledSymbol,
    matches_func: bool,
}

/// Demangle all Rust and C++ symbols (and matching function names) inside `db` in place,
/// preserving every original mangled identifier under `symbol.mangled.<symbol_id>` as well as
/// [`SYMBOL_MANGLED_KEY`] (`"symbol.mangled"`, preferring the function-matching symbol at each
/// address).
///
/// This is intentionally **not** invoked automatically by [`crate::load_bytes`] so raw symbol
/// lookup and C-identifier validity remain intact for query/decompiler pipelines; display-only
/// callers such as `objdump -C` can call [`demangle_symbol`] directly without mutating `db`.
///
/// Returns the number of symbols updated. Idempotent on subsequent calls.
pub fn demangle_program_symbols(db: &mut ProgramDb) -> Result<usize, LoaderError> {
    let (updates, func_updates, existing_primary) = {
        let view = db.view();
        let mut updates = Vec::new();
        let mut existing_primary: FastSet<Address> = FastSet::default();
        for sym in view.symbols() {
            let per_sym_key = format!("{SYMBOL_MANGLED_KEY}.{}", sym.id.0);
            if view.annotation(sym.addr, &per_sym_key).is_some() {
                continue;
            }
            if let Some(dem) = demangle_symbol(&sym.name) {
                if view.annotation(sym.addr, SYMBOL_MANGLED_KEY).is_some() {
                    existing_primary.insert(sym.addr);
                }
                let matches_func = view
                    .function_at(sym.addr)
                    .is_some_and(|func| func.name == sym.name);
                updates.push(PendingDemangle {
                    sym: sym.clone(),
                    dem,
                    matches_func,
                });
            }
        }
        if updates.is_empty() {
            return Ok(0);
        }

        // Collect functions whose name matches a demangled symbol at the same address (deduped).
        let mut func_updates = Vec::new();
        let mut seen_funcs = FastSet::default();
        for item in &updates {
            if item.matches_func
                && let Some(func) = view.function_at(item.sym.addr)
                && seen_funcs.insert(func.id)
            {
                let mut updated_fn = func.clone();
                updated_fn.name = item.dem.demangled.clone();
                func_updates.push(updated_fn);
            }
        }
        (updates, func_updates, existing_primary)
    };

    // Choose the primary `symbol.mangled` value per address deterministically, preferring the
    // symbol whose raw name matches the function at that address.
    let mut primary_by_addr: std::collections::BTreeMap<Address, String> =
        std::collections::BTreeMap::new();
    for item in &updates {
        if item.matches_func && !existing_primary.contains(&item.sym.addr) {
            primary_by_addr
                .entry(item.sym.addr)
                .or_insert_with(|| item.dem.raw.clone());
        }
    }
    for item in &updates {
        if !existing_primary.contains(&item.sym.addr) {
            primary_by_addr
                .entry(item.sym.addr)
                .or_insert_with(|| item.dem.raw.clone());
        }
    }

    let prov = Provenance::certain(ProvenanceKind::Loader, "demangler");
    let mut tx = db.begin();
    let mut count = 0usize;
    for item in updates {
        let mut sym = item.sym;
        let addr = sym.addr;
        let sym_id = sym.id.0;
        sym.name = item.dem.demangled;
        tx.put_symbol(sym)?;
        tx.put_annotation(Annotation {
            addr,
            key: format!("{SYMBOL_MANGLED_KEY}.{sym_id}"),
            text: item.dem.raw,
            provenance: prov.clone(),
        })?;
        count += 1;
    }
    for (addr, raw_name) in primary_by_addr {
        tx.put_annotation(Annotation {
            addr,
            key: SYMBOL_MANGLED_KEY.to_string(),
            text: raw_name,
            provenance: prov.clone(),
        })?;
    }
    for func in func_updates {
        tx.put_function(func)?;
    }
    let _rev = tx.commit()?;
    Ok(count)
}

// ---------------------------------------------------------------------------
// C++ vtable scanner
// ---------------------------------------------------------------------------

/// Candidate C++ virtual-method table discovered by [`scan_vtables`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VtableCandidate {
    /// Address of the first virtual-method pointer in the table.
    pub addr: Address,
    /// Consecutive pointer entries resolving to executable function entry addresses.
    pub entries: Vec<Address>,
    /// Optional RTTI pointer immediately preceding `addr` (`addr - ptr_size`), if non-null and
    /// pointing into a readable non-executable segment.
    pub rtti_ptr: Option<Address>,
    /// `true` when the containing segment is strictly read-only (`READ && !WRITE`); `false` for
    /// writable segments such as ELF PIE `GNU_RELRO` (`.data.rel.ro`).
    pub is_readonly: bool,
    /// Heuristic confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Scan readable non-executable segments for aligned pointer runs of length `>= min_len.max(2)`
/// where every entry resolves to an executable function entry address in `view`.
///
/// Includes writable non-executable segments (such as PIE `GNU_RELRO` / `.data.rel.ro`) in
/// addition to strictly read-only segments; use [`scan_vtables_with_options`] to restrict strictly
/// to `READ && !WRITE` segments.
#[must_use]
pub fn scan_vtables(view: &ProgramView, min_len: usize) -> Vec<VtableCandidate> {
    scan_vtables_with_options(view, min_len, true)
}

/// Configurable variant of [`scan_vtables`].
#[must_use]
pub fn scan_vtables_with_options(
    view: &ProgramView,
    min_len: usize,
    include_writable: bool,
) -> Vec<VtableCandidate> {
    let min_entries = min_len.max(2);
    let ptr_bytes = usize::from(view.arch().default_pointer_bytes().unwrap_or(8));
    if ptr_bytes != 4 && ptr_bytes != 8 {
        return Vec::new();
    }
    let endian = view.endian();

    let exec_funcs: FastSet<Address> = view
        .functions()
        .filter(|f| {
            f.entry.offset != 0
                && view
                    .permissions_at(f.entry)
                    .is_some_and(|p| p.contains(Perms::EXECUTE))
        })
        .map(|f| f.entry)
        .collect();
    if exec_funcs.is_empty() {
        return Vec::new();
    }

    // Index resolved relocation targets so rebased PIE vtables (`R_*_RELATIVE`) are recognized.
    let reloc_targets: FastMap<Address, Address> = view
        .relocations()
        .filter_map(|r| r.target_addr.map(|t| (r.addr, t)))
        .collect();

    let mut out = Vec::new();
    for seg in view.segments() {
        if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::EXECUTE) {
            continue;
        }
        let is_readonly = !seg.perms.contains(Perms::WRITE);
        if !is_readonly && !include_writable {
            continue;
        }
        let data = seg.bytes.as_ref();
        if data.len() < ptr_bytes * min_entries {
            continue;
        }

        // Advance `start_off` to pointer alignment in virtual address space.
        let rem = (seg.range.start as usize) % ptr_bytes;
        let mut off = if rem == 0 { 0 } else { ptr_bytes - rem };

        let read_slot = |slot_off: usize| -> Option<Address> {
            let slot_va = seg.range.start.checked_add(slot_off as u64)?;
            let slot_addr = Address::new(seg.range.space, slot_va);
            if let Some(&target) = reloc_targets.get(&slot_addr) {
                return Some(target);
            }
            let raw = read_ptr_end(data, slot_off, ptr_bytes as u8, endian)?;
            let norm = if matches!(
                view.arch(),
                gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
            ) {
                raw & !1
            } else {
                raw
            };
            (norm != 0).then_some(Address::new(seg.range.space, norm))
        };

        while off + ptr_bytes <= data.len() {
            let Some(first) = read_slot(off) else {
                off += ptr_bytes;
                continue;
            };
            if !exec_funcs.contains(&first) {
                off += ptr_bytes;
                continue;
            }
            let run_start = off;
            let mut entries = vec![first];
            off += ptr_bytes;
            while off + ptr_bytes <= data.len() {
                let Some(next) = read_slot(off) else {
                    break;
                };
                if !exec_funcs.contains(&next) {
                    break;
                }
                entries.push(next);
                off += ptr_bytes;
            }
            if entries.len() < min_entries {
                continue;
            }
            let addr = Address::new(seg.range.space, seg.range.start + run_start as u64);
            let rtti_ptr = run_start.checked_sub(ptr_bytes).and_then(|r_off| {
                let cand = read_slot(r_off)?;
                let perms = view.permissions_at(cand)?;
                (perms.contains(Perms::READ) && !perms.contains(Perms::EXECUTE)).then_some(cand)
            });
            let mut bps: u16 = if is_readonly { 7_800 } else { 6_800 };
            if rtti_ptr.is_some() {
                bps = bps.saturating_add(1_000);
            }
            if entries.len() >= 3 {
                bps = bps.saturating_add(400);
            }
            out.push(VtableCandidate {
                addr,
                entries,
                rtti_ptr,
                is_readonly,
                confidence: Confidence::new_clamped(bps.min(9_200)),
            });
        }
    }

    out.sort_by_key(|c| c.addr);
    out
}

/// Summary counters returned by [`seed_language_metadata`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageSeedReport {
    /// Functions seeded from Go `.gopclntab`.
    pub go_funcs: usize,
    /// Rust panic `Location` annotations seeded.
    pub rust_panic_locs: usize,
    /// C++ Itanium RTTI records discovered across scanned vtables.
    pub cpp_rtti_found: usize,
    /// MSVC RTTI records seeded into `ProgramDb`.
    pub msvc_rtti_seeded: usize,
    /// Python `PyMethodDef` functions seeded.
    pub py_methods: usize,
    /// JNI `RegisterNatives` functions seeded.
    pub jni_methods: usize,
}

impl LanguageSeedReport {
    /// Total number of entities written into `ProgramDb` across all seeders.
    #[must_use]
    pub const fn total_seeded(self) -> usize {
        self.go_funcs
            + self.rust_panic_locs
            + self.msvc_rtti_seeded
            + self.py_methods
            + self.jni_methods
    }
}

/// Run the full suite of clean-room language metadata seeders against `db` (and raw `file_bytes`
/// for Go `.gopclntab`): Go, Rust panic locations, C++ Itanium RTTI, MSVC RTTI, Python
/// `PyMethodDef`, and JNI `RegisterNatives`.
pub fn seed_language_metadata(
    db: &mut ProgramDb,
    file_bytes: &[u8],
    space: AddressSpaceId,
    rebase_delta: i128,
    min_vtable_len: usize,
    image_base_hint: Option<u64>,
) -> Result<LanguageSeedReport, LoaderError> {
    let go_funcs = seed_gopclntab_into(db, file_bytes, space, rebase_delta)?;
    let rust_panic_locs = seed_rust_panic_locations(db)?;
    let cpp_rtti_found = {
        let view = db.view();
        scan_cpp_rtti(&view, min_vtable_len).len()
    };
    let msvc_rtti_seeded = seed_msvc_rtti_into(db, min_vtable_len, image_base_hint)?;
    let py_methods = seed_py_method_defs_into(db)?;
    let jni_methods = seed_jni_native_methods_into(db)?;
    Ok(LanguageSeedReport {
        go_funcs,
        rust_panic_locs,
        cpp_rtti_found,
        msvc_rtti_seeded,
        py_methods,
        jni_methods,
    })
}
