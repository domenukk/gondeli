//! Extended language-specific metadata scanners and seeders:
//!
//! - Rust `core::panic::Location` descriptors
//! - C++ Itanium ABI RTTI (`std::type_info`) descriptors linked from vtables
//! - CPython `PyMethodDef` native-extension tables
//! - JNI `JNINativeMethod` (`RegisterNatives`) tables
//!
//! Strictly bounds-checked, deterministic (`BTreeMap`/`BTreeSet`), `#![forbid(unsafe_code)]`,
//! and `wasm32-unknown-unknown`-clean.

use gndli_core::{
    Address, Annotation, ArchId, Confidence, Endianness, FastMap, FastSet, Perms, ProgramDb,
    ProgramView, Provenance, ProvenanceKind, SymbolKind, new_fast_set,
};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::seeders::{read_ptr_end, read_u32_end, scan_vtables};

/// Hard ceiling on hits returned by a single scanner (DoS guard).
const MAX_SEEDER_HITS: usize = 50_000;

/// Maximum byte length of a Rust panic source path.
const MAX_RUST_PATH_LEN: usize = 512;

/// Maximum line number accepted for a heuristic Rust panic `Location`.
const MAX_RUST_LINE: u32 = 2_000_000;

/// Maximum column number accepted for a heuristic Rust panic `Location`.
const MAX_RUST_COL: u32 = 100_000;

/// Maximum length of a Python or JNI method identifier.
const MAX_METHOD_NAME_LEN: usize = 128;

/// Maximum length of a Python `ml_doc` docstring scanned from memory.
const MAX_PY_DOC_LEN: usize = 4_096;

/// Maximum length of a JVM method descriptor string.
const MAX_JNI_SIG_LEN: usize = 512;

/// Valid CPython `METH_*` bitmask (`VARARGS | KEYWORDS | NOARGS | O | CLASS | STATIC | COEXIST | FASTCALL | METHOD`).
const PY_METH_VALID_MASK: u32 =
    0x0001 | 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0020 | 0x0040 | 0x0080 | 0x0200;

/// CPython calling-convention bits (at least one must be set on a valid `PyMethodDef`).
const PY_METH_CALL_MASK: u32 = 0x0001 | 0x0002 | 0x0004 | 0x0008 | 0x0080 | 0x0200;

/// Annotation key written by [`seed_rust_panic_locations`].
pub const RUST_PANIC_LOC_KEY: &str = "rust.panic_location";

/// Annotation key written by [`seed_jni_native_methods_into`].
pub const JNI_SIGNATURE_KEY: &str = "jni.signature";

// ---------------------------------------------------------------------------
// Shared pointer/string helpers
// ---------------------------------------------------------------------------

struct ScanIndex {
    ptr_bytes: usize,
    endian: Endianness,
    arch: ArchId,
    relocs: FastMap<Address, Address>,
    exec_funcs: FastSet<Address>,
}

impl ScanIndex {
    fn new(view: &ProgramView) -> Option<Self> {
        let ptr_bytes = usize::from(view.arch().default_pointer_bytes().unwrap_or(8));
        if ptr_bytes != 4 && ptr_bytes != 8 {
            return None;
        }
        let relocs = view
            .relocations()
            .filter_map(|r| r.target_addr.map(|t| (r.addr, t)))
            .collect();
        let exec_funcs = view
            .functions()
            .filter(|f| {
                f.entry.offset != 0
                    && view
                        .permissions_at(f.entry)
                        .is_some_and(|p| p.contains(Perms::EXECUTE))
            })
            .map(|f| f.entry)
            .collect();
        Some(Self {
            ptr_bytes,
            endian: view.endian(),
            arch: view.arch(),
            relocs,
            exec_funcs,
        })
    }

    fn read_ptr_at(&self, view: &ProgramView, addr: Address) -> Option<Address> {
        if let Some(&target) = self.relocs.get(&addr) {
            return Some(target);
        }
        let Ok(buf) = view.read_bytes(addr, self.ptr_bytes) else {
            return None;
        };
        let raw = read_ptr_end(&buf, 0, self.ptr_bytes as u8, self.endian)?;
        (raw != 0).then_some(Address::new(addr.space, raw))
    }

    fn read_raw_word(&self, data: &[u8], off: usize) -> Option<u64> {
        read_ptr_end(data, off, self.ptr_bytes as u8, self.endian)
    }

    fn read_slot_ptr(
        &self,
        seg_space: gndli_core::AddressSpaceId,
        seg_start: u64,
        data: &[u8],
        off: usize,
        is_code: bool,
    ) -> Option<Address> {
        let va = seg_start.checked_add(off as u64)?;
        let slot_addr = Address::new(seg_space, va);
        let raw_addr = if let Some(&target) = self.relocs.get(&slot_addr) {
            target
        } else {
            let raw = self.read_raw_word(data, off)?;
            if raw == 0 {
                return None;
            }
            Address::new(seg_space, raw)
        };
        if is_code && matches!(self.arch, ArchId::Arm | ArchId::Thumb) {
            Some(Address::new(raw_addr.space, raw_addr.offset & !1))
        } else {
            Some(raw_addr)
        }
    }

    fn is_zero_slot(
        &self,
        seg_space: gndli_core::AddressSpaceId,
        seg_start: u64,
        data: &[u8],
        off: usize,
    ) -> bool {
        let Some(va) = seg_start.checked_add(off as u64) else {
            return false;
        };
        if self.relocs.contains_key(&Address::new(seg_space, va)) {
            return false;
        }
        self.read_raw_word(data, off) == Some(0)
    }
}

fn is_readable_data(view: &ProgramView, addr: Address) -> bool {
    view.permissions_at(addr)
        .is_some_and(|p| p.contains(Perms::READ) && !p.contains(Perms::EXECUTE))
}

fn is_executable_code(view: &ProgramView, addr: Address) -> bool {
    addr.offset != 0
        && view
            .permissions_at(addr)
            .is_some_and(|p| p.contains(Perms::EXECUTE))
}

fn read_cstr_data(view: &ProgramView, addr: Address, max_len: usize) -> Option<String> {
    if !is_readable_data(view, addr) {
        return None;
    }
    let seg = view.segment_at(addr)?;
    let avail = seg.range.end.saturating_sub(addr.offset);
    let cap = usize::try_from(avail.min((max_len + 1) as u64)).unwrap_or(0);
    if cap == 0 {
        return None;
    }
    let Ok(buf) = view.read_bytes(addr, cap) else {
        return None;
    };
    let nul = buf.iter().position(|&b| b == 0)?;
    if nul == 0 || nul > max_len {
        return None;
    }
    let Ok(text) = core::str::from_utf8(&buf[..nul]) else {
        return None;
    };
    Some(text.to_string())
}

fn read_sized_utf8_data(view: &ProgramView, addr: Address, len: usize) -> Option<String> {
    if len == 0 || !is_readable_data(view, addr) {
        return None;
    }
    let Ok(buf) = view.read_bytes(addr, len) else {
        return None;
    };
    let Ok(text) = core::str::from_utf8(&buf) else {
        return None;
    };
    Some(text.to_string())
}

fn aligned_start(seg_start: u64, align: usize) -> usize {
    let rem = (seg_start as usize) % align;
    if rem == 0 { 0 } else { align - rem }
}

// ---------------------------------------------------------------------------
// 1. Rust panic `core::panic::Location` scanner
// ---------------------------------------------------------------------------

/// Candidate Rust `core::panic::Location<'static>` discovered in read-only/data memory.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RustPanicLocation {
    /// Address of the `Location` struct.
    pub addr: Address,
    /// Referenced Rust source file path (ending in `.rs`).
    pub file: String,
    /// 1-based source line number.
    pub line: u32,
    /// 1-based source column number.
    pub col: u32,
    /// Heuristic confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

fn is_plausible_rust_source_path(path: &str) -> bool {
    if path.len() < 4 || path.len() > MAX_RUST_PATH_LEN || !path.ends_with(".rs") {
        return false;
    }
    let stem = &path[..path.len() - 3];
    if stem.is_empty() || stem.ends_with('/') || stem.ends_with('\\') {
        return false;
    }
    path.bytes().all(|b| {
        (0x21..=0x7e).contains(&b) && !matches!(b, b'"' | b'\'' | b'<' | b'>' | b'|' | b'*' | b'?')
    })
}

/// Scan readable non-executable segments for Rust `core::panic::Location<'static>` records
/// `(file_ptr, file_len, line, col)` (and reordered `(line, col, file_ptr, file_len)`).
#[must_use]
pub fn scan_rust_panic_locations(view: &ProgramView) -> Vec<RustPanicLocation> {
    let Some(idx) = ScanIndex::new(view) else {
        return Vec::new();
    };
    let ps = idx.ptr_bytes;
    let rec_size = ps * 2 + 8;
    let mut out = Vec::new();
    let mut seen = new_fast_set();

    for seg in view.segments() {
        if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::EXECUTE) {
            continue;
        }
        let is_ro = !seg.perms.contains(Perms::WRITE);
        let data = seg.bytes.as_ref();
        if data.len() < rec_size {
            continue;
        }
        let mut off = aligned_start(seg.range.start, ps);
        while off + rec_size <= data.len() && out.len() < MAX_SEEDER_HITS {
            // Layout A (standard `rustc` alignment-descending): (ptr, len, line, col).
            let candidate = try_parse_rust_loc(
                view,
                &idx,
                seg.range.space,
                seg.range.start,
                data,
                off,
                false,
            )
            .or_else(|| {
                try_parse_rust_loc(
                    view,
                    &idx,
                    seg.range.space,
                    seg.range.start,
                    data,
                    off,
                    true,
                )
            });
            if let Some((file, line, col)) = candidate {
                let addr = Address::new(seg.range.space, seg.range.start + off as u64);
                if seen.insert(addr) {
                    let mut bps = if is_ro { 8_200u16 } else { 7_600u16 };
                    if file.contains('/') || file.contains('\\') {
                        bps = bps.saturating_add(600);
                    }
                    out.push(RustPanicLocation {
                        addr,
                        file,
                        line,
                        col,
                        confidence: Confidence::new_clamped(bps.min(9_200)),
                    });
                    off += rec_size;
                    continue;
                }
            }
            off += ps;
        }
    }
    out.sort_by_key(|l| l.addr);
    out
}

fn try_parse_rust_loc(
    view: &ProgramView,
    idx: &ScanIndex,
    space: gndli_core::AddressSpaceId,
    seg_start: u64,
    data: &[u8],
    off: usize,
    line_first: bool,
) -> Option<(String, u32, u32)> {
    let ps = idx.ptr_bytes;
    let (ptr_off, len_off, line_off, col_off) = if line_first {
        (off + 8, off + 8 + ps, off, off + 4)
    } else {
        (off, off + ps, off + ps * 2, off + ps * 2 + 4)
    };
    let line = read_u32_end(data, line_off, idx.endian)?;
    let col = read_u32_end(data, col_off, idx.endian)?;
    if line == 0 || line > MAX_RUST_LINE || col == 0 || col > MAX_RUST_COL {
        return None;
    }
    let len_u64 = idx.read_raw_word(data, len_off)?;
    if !(4..=MAX_RUST_PATH_LEN as u64).contains(&len_u64) {
        return None;
    }
    let len = len_u64 as usize;
    let ptr = idx.read_slot_ptr(space, seg_start, data, ptr_off, false)?;
    let file = read_sized_utf8_data(view, ptr, len)?;
    if !is_plausible_rust_source_path(&file) {
        return None;
    }
    Some((file, line, col))
}

/// Annotate every discovered [`RustPanicLocation`] inside `db` under [`RUST_PANIC_LOC_KEY`].
///
/// Idempotent on subsequent calls; returns the number of annotations written.
pub fn seed_rust_panic_locations(db: &mut ProgramDb) -> Result<usize, LoaderError> {
    let locs = {
        let view = db.view();
        scan_rust_panic_locations(&view)
    };
    if locs.is_empty() {
        return Ok(0);
    }
    let mut tx = db.begin();
    let mut written = 0usize;
    for loc in locs {
        let text = format!("{}:{}:{}", loc.file, loc.line, loc.col);
        if let Some(existing) = tx
            .snapshot()
            .annotations
            .get(&(loc.addr, RUST_PANIC_LOC_KEY.to_string()))
            && (existing.text == text
                || existing.provenance.confidence >= loc.confidence
                || existing.provenance.kind == ProvenanceKind::User)
        {
            continue;
        }
        let prov = Provenance::new(
            ProvenanceKind::Loader,
            loc.confidence,
            0,
            "rust-panic-location",
        )?;
        tx.put_annotation(Annotation {
            addr: loc.addr,
            key: RUST_PANIC_LOC_KEY.to_string(),
            text,
            provenance: prov,
        })?;
        written += 1;
    }
    if written > 0 {
        let _rev = tx.commit()?;
    }
    Ok(written)
}

// ---------------------------------------------------------------------------
// 2. C++ Itanium ABI RTTI (`std::type_info`) resolver
// ---------------------------------------------------------------------------

/// Resolved C++ Itanium ABI `std::type_info` record attached to a vtable.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CppRttiInfo {
    /// Address of the `std::type_info` (`_ZTI...`) object.
    pub rtti_addr: Address,
    /// Optional address of the owning vtable's first virtual-method slot.
    pub vtable_addr: Option<Address>,
    /// Raw NUL-terminated Itanium type-name string (`_ZTS...`), with leading `'*'` preserved if present.
    pub raw_name: String,
    /// Demangled C++ type name (e.g., `"Widget"` or `"foo::Bar"`).
    pub demangled_name: String,
    /// Optional single-inheritance base `type_info` pointer (word 2 for `__si_class_type_info`).
    pub base_rtti: Option<Address>,
    /// Confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

fn demangle_itanium_type_name(raw: &str) -> Option<String> {
    let trimmed = raw.strip_prefix('*').unwrap_or(raw);
    if trimmed.is_empty() || trimmed.len() > 2_048 {
        return None;
    }
    // Reject strings containing whitespace or control characters.
    if !trimmed.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return None;
    }
    let sym_name = format!("_ZTS{trimmed}");
    let sym = match cpp_demangle::Symbol::new(sym_name.as_str()) {
        Ok(s) => s,
        Err(_err) => return None,
    };
    let text = match sym.demangle(&cpp_demangle::DemangleOptions::default()) {
        Ok(t) => t,
        Err(_err) => return None,
    };
    let stripped = text
        .strip_prefix("typeinfo name for ")
        .unwrap_or(&text)
        .trim();
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
    }
}

/// Attempt to resolve a C++ Itanium ABI `std::type_info` object at `rtti_addr`.
#[must_use]
pub fn resolve_itanium_rtti(
    view: &ProgramView,
    rtti_addr: Address,
    vtable_addr: Option<Address>,
) -> Option<CppRttiInfo> {
    let idx = ScanIndex::new(view)?;
    resolve_itanium_rtti_with_index(view, &idx, rtti_addr, vtable_addr)
}

fn resolve_itanium_rtti_with_index(
    view: &ProgramView,
    idx: &ScanIndex,
    rtti_addr: Address,
    vtable_addr: Option<Address>,
) -> Option<CppRttiInfo> {
    if !is_readable_data(view, rtti_addr) {
        return None;
    }
    let ps = idx.ptr_bytes as u64;
    let name_slot = rtti_addr.checked_add(ps)?;
    let name_ptr = idx.read_ptr_at(view, name_slot)?;
    let raw_name = read_cstr_data(view, name_ptr, 2_048)?;
    let demangled_name = demangle_itanium_type_name(&raw_name)?;

    // Optional single-inheritance base pointer at word 2 (only accept if it itself points to a
    // readable `type_info` with a valid demangled name, avoiding false positives on vmi flags).
    let base_rtti = rtti_addr.checked_add(ps * 2).and_then(|slot| {
        let cand = idx.read_ptr_at(view, slot)?;
        if cand == rtti_addr || !is_readable_data(view, cand) {
            return None;
        }
        let b_name_ptr = idx.read_ptr_at(view, cand.checked_add(ps)?)?;
        let b_raw = read_cstr_data(view, b_name_ptr, 2_048)?;
        let _dem = demangle_itanium_type_name(&b_raw)?;
        Some(cand)
    });

    let mut bps = 8_600u16;
    if vtable_addr.is_some() {
        bps = bps.saturating_add(400);
    }
    if base_rtti.is_some() {
        bps = bps.saturating_add(300);
    }
    Some(CppRttiInfo {
        rtti_addr,
        vtable_addr,
        raw_name,
        demangled_name,
        base_rtti,
        confidence: Confidence::new_clamped(bps.min(9_500)),
    })
}

/// Discover C++ Itanium RTTI descriptors linked from vtables detected by [`scan_vtables`].
#[must_use]
pub fn scan_cpp_rtti(view: &ProgramView, min_vtable_len: usize) -> Vec<CppRttiInfo> {
    let Some(idx) = ScanIndex::new(view) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = new_fast_set();
    for vt in scan_vtables(view, min_vtable_len) {
        let Some(rtti_addr) = vt.rtti_ptr else {
            continue;
        };
        if let Some(info) = resolve_itanium_rtti_with_index(view, &idx, rtti_addr, Some(vt.addr))
            && seen.insert((info.rtti_addr, info.vtable_addr))
        {
            out.push(info);
        }
    }
    out.sort_by_key(|r| (r.rtti_addr, r.vtable_addr));
    out
}

// ---------------------------------------------------------------------------
// 3. CPython `PyMethodDef` table scanner
// ---------------------------------------------------------------------------

/// Single entry recovered from a CPython `PyMethodDef` table.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PyMethodDefEntry {
    /// Address of the `PyMethodDef` struct.
    pub addr: Address,
    /// Exposed Python method name (`ml_name`).
    pub name: String,
    /// Target C implementation address (`ml_meth`).
    pub func_addr: Address,
    /// Calling convention flags (`ml_flags`, `METH_*`).
    pub flags: u32,
    /// Optional docstring (`ml_doc`).
    pub doc: Option<String>,
    /// `true` when the enclosing table terminated with `{ NULL, NULL, 0, NULL }`.
    pub sentinel_terminated: bool,
    /// Heuristic confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

fn is_ascii_ident(s: &str, allow_dollar: bool) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    let valid_first =
        first.is_ascii_alphabetic() || first == b'_' || (allow_dollar && first == b'$');
    if !valid_first {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || (allow_dollar && b == b'$'))
}

/// Scan readable non-executable segments for CPython `PyMethodDef` tables
/// (`{ ml_name, ml_meth, ml_flags, ml_doc }`).
///
/// Requires either a `{ NULL, NULL, 0, NULL }` sentinel terminator or at least `2` consecutive
/// valid entries to avoid false positives.
#[must_use]
pub fn scan_py_method_defs(view: &ProgramView) -> Vec<PyMethodDefEntry> {
    let Some(idx) = ScanIndex::new(view) else {
        return Vec::new();
    };
    let ps = idx.ptr_bytes;
    let entry_size = ps * 4;
    let mut out = Vec::new();

    for seg in view.segments() {
        if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::EXECUTE) {
            continue;
        }
        let data = seg.bytes.as_ref();
        if data.len() < entry_size {
            continue;
        }
        let mut off = aligned_start(seg.range.start, ps);
        while off + entry_size <= data.len() && out.len() < MAX_SEEDER_HITS {
            let mut run = Vec::new();
            let mut cur = off;
            while cur + entry_size <= data.len() && run.len() < 4_096 {
                let Some(parsed) =
                    parse_py_entry(view, &idx, seg.range.space, seg.range.start, data, cur)
                else {
                    break;
                };
                run.push((cur, parsed));
                cur += entry_size;
            }
            if run.is_empty() {
                off += ps;
                continue;
            }
            let sentinel_flags_zero = cur + ps * 2 + 4 <= data.len()
                && seg
                    .range
                    .start
                    .checked_add((cur + ps * 2) as u64)
                    .is_some_and(|va| !idx.relocs.contains_key(&Address::new(seg.range.space, va)))
                && read_u32_end(data, cur + ps * 2, idx.endian) == Some(0);
            let sentinel = cur + entry_size <= data.len()
                && idx.is_zero_slot(seg.range.space, seg.range.start, data, cur)
                && idx.is_zero_slot(seg.range.space, seg.range.start, data, cur + ps)
                && sentinel_flags_zero
                && idx.is_zero_slot(seg.range.space, seg.range.start, data, cur + ps * 3);
            if sentinel || run.len() >= 2 {
                for (e_off, (name, func_addr, flags, doc)) in run {
                    let mut bps = 7_400u16;
                    if sentinel {
                        bps = bps.saturating_add(900);
                    }
                    if idx.exec_funcs.contains(&func_addr) {
                        bps = bps.saturating_add(600);
                    }
                    if doc.is_some() {
                        bps = bps.saturating_add(300);
                    }
                    out.push(PyMethodDefEntry {
                        addr: Address::new(seg.range.space, seg.range.start + e_off as u64),
                        name,
                        func_addr,
                        flags,
                        doc,
                        sentinel_terminated: sentinel,
                        confidence: Confidence::new_clamped(bps.min(9_400)),
                    });
                    if out.len() >= MAX_SEEDER_HITS {
                        break;
                    }
                }
                off = if sentinel { cur + entry_size } else { cur };
            } else {
                off += ps;
            }
        }
    }
    out.sort_by_key(|e| e.addr);
    out
}

fn parse_py_entry(
    view: &ProgramView,
    idx: &ScanIndex,
    space: gndli_core::AddressSpaceId,
    seg_start: u64,
    data: &[u8],
    off: usize,
) -> Option<(String, Address, u32, Option<String>)> {
    let ps = idx.ptr_bytes;
    let name_ptr = idx.read_slot_ptr(space, seg_start, data, off, false)?;
    let func_ptr = idx.read_slot_ptr(space, seg_start, data, off + ps, true)?;
    if !is_executable_code(view, func_ptr) {
        return None;
    }
    let flags = read_u32_end(data, off + ps * 2, idx.endian)?;
    if flags == 0 || (flags & !PY_METH_VALID_MASK) != 0 || (flags & PY_METH_CALL_MASK) == 0 {
        return None;
    }
    let doc = if idx.is_zero_slot(space, seg_start, data, off + ps * 3) {
        None
    } else {
        let doc_ptr = idx.read_slot_ptr(space, seg_start, data, off + ps * 3, false)?;
        let text = read_cstr_data(view, doc_ptr, MAX_PY_DOC_LEN)?;
        if !text
            .bytes()
            .all(|b| b >= 0x20 || matches!(b, b'\t' | b'\n' | b'\r'))
        {
            return None;
        }
        Some(text)
    };
    let name = read_cstr_data(view, name_ptr, MAX_METHOD_NAME_LEN)?;
    if !is_ascii_ident(&name, false) {
        return None;
    }
    Some((name, func_ptr, flags, doc))
}

// ---------------------------------------------------------------------------
// 4. JNI `JNINativeMethod` (`RegisterNatives`) scanner
// ---------------------------------------------------------------------------

/// Single entry recovered from a JNI `JNINativeMethod` array (`{ name, signature, fnPtr }`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct JniNativeMethodEntry {
    /// Address of the `JNINativeMethod` struct.
    pub addr: Address,
    /// Java native method name.
    pub name: String,
    /// Validated JVM method descriptor (e.g., `"(Ljava/lang/String;I)Z"`).
    pub signature: String,
    /// Native implementation function pointer (`fnPtr`).
    pub func_addr: Address,
    /// Heuristic confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Return `true` when `sig` is a syntactically valid JVM method descriptor (`(Args)Ret`).
#[must_use]
pub fn is_valid_jni_signature(sig: &str) -> bool {
    let bytes = sig.as_bytes();
    if bytes.len() < 3 || bytes.len() > MAX_JNI_SIG_LEN || bytes[0] != b'(' {
        return false;
    }
    let mut i = 1usize;
    while i < bytes.len() && bytes[i] != b')' {
        let Some(next) = parse_jvm_field_type(bytes, i) else {
            return false;
        };
        i = next;
    }
    if i >= bytes.len() || bytes[i] != b')' {
        return false;
    }
    i += 1;
    if i >= bytes.len() {
        return false;
    }
    if bytes[i] == b'V' {
        return i + 1 == bytes.len();
    }
    parse_jvm_field_type(bytes, i) == Some(bytes.len())
}

fn parse_jvm_field_type(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut dims = 0usize;
    while i < bytes.len() && bytes[i] == b'[' {
        dims += 1;
        if dims > 16 {
            return None;
        }
        i += 1;
    }
    let &tag = bytes.get(i)?;
    match tag {
        b'B' | b'C' | b'D' | b'F' | b'I' | b'J' | b'S' | b'Z' => Some(i + 1),
        b'L' => {
            i += 1;
            let cls_start = i;
            let mut prev_slash = true;
            while i < bytes.len() && bytes[i] != b';' {
                let b = bytes[i];
                if b == b'/' {
                    if prev_slash {
                        return None;
                    }
                    prev_slash = true;
                } else if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'-') {
                    prev_slash = false;
                } else {
                    return None;
                }
                i += 1;
            }
            if i == cls_start || prev_slash || bytes.get(i) != Some(&b';') {
                return None;
            }
            Some(i + 1)
        }
        _ => None,
    }
}

/// Scan readable non-executable segments for JNI `JNINativeMethod` tables passed to
/// `RegisterNatives` (`{ name, signature, fnPtr }`).
#[must_use]
pub fn scan_jni_native_methods(view: &ProgramView) -> Vec<JniNativeMethodEntry> {
    let Some(idx) = ScanIndex::new(view) else {
        return Vec::new();
    };
    let ps = idx.ptr_bytes;
    let entry_size = ps * 3;
    let mut out = Vec::new();

    for seg in view.segments() {
        if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::EXECUTE) {
            continue;
        }
        let data = seg.bytes.as_ref();
        if data.len() < entry_size {
            continue;
        }
        let mut off = aligned_start(seg.range.start, ps);
        while off + entry_size <= data.len() && out.len() < MAX_SEEDER_HITS {
            if let Some((name, signature, func_addr)) =
                parse_jni_entry(view, &idx, seg.range.space, seg.range.start, data, off)
            {
                let mut bps = 8_200u16;
                if idx.exec_funcs.contains(&func_addr) {
                    bps = bps.saturating_add(700);
                }
                if signature.contains('L') || signature.len() > 4 {
                    bps = bps.saturating_add(300);
                }
                out.push(JniNativeMethodEntry {
                    addr: Address::new(seg.range.space, seg.range.start + off as u64),
                    name,
                    signature,
                    func_addr,
                    confidence: Confidence::new_clamped(bps.min(9_400)),
                });
                off += entry_size;
                continue;
            }
            off += ps;
        }
    }
    out.sort_by_key(|e| e.addr);
    out
}

fn parse_jni_entry(
    view: &ProgramView,
    idx: &ScanIndex,
    space: gndli_core::AddressSpaceId,
    seg_start: u64,
    data: &[u8],
    off: usize,
) -> Option<(String, String, Address)> {
    let ps = idx.ptr_bytes;
    let name_ptr = idx.read_slot_ptr(space, seg_start, data, off, false)?;
    let sig_ptr = idx.read_slot_ptr(space, seg_start, data, off + ps, false)?;
    let fn_ptr = idx.read_slot_ptr(space, seg_start, data, off + ps * 2, true)?;
    if !is_executable_code(view, fn_ptr) {
        return None;
    }
    let signature = read_cstr_data(view, sig_ptr, MAX_JNI_SIG_LEN)?;
    if !is_valid_jni_signature(&signature) {
        return None;
    }
    let name = read_cstr_data(view, name_ptr, MAX_METHOD_NAME_LEN)?;
    if !is_ascii_ident(&name, true) {
        return None;
    }
    Some((name, signature, fn_ptr))
}

/// Seed discovered CPython `PyMethodDef` handlers as function symbols/entries in `db` (skipping
/// addresses that already carry an equal/higher-confidence non-placeholder symbol).
pub fn seed_py_method_defs_into(db: &mut ProgramDb) -> Result<usize, LoaderError> {
    let entries = {
        let view = db.view();
        scan_py_method_defs(&view)
    };
    if entries.is_empty() {
        return Ok(0);
    }
    let mut tx = db.begin();
    let mut added = 0usize;
    for entry in entries {
        let sym_name = format!("py_{}", entry.name);
        if seed_named_target(
            &mut tx,
            entry.func_addr,
            &sym_name,
            entry.confidence,
            "pymethoddef",
        )? {
            added += 1;
        }
        if let Some(doc) = entry.doc
            && !tx
                .snapshot()
                .annotations
                .contains_key(&(entry.func_addr, "comment".to_string()))
        {
            let prov = Provenance::new(ProvenanceKind::Loader, entry.confidence, 0, "pymethoddef")?;
            tx.put_annotation(Annotation {
                addr: entry.func_addr,
                key: "comment".to_string(),
                text: doc,
                provenance: prov,
            })?;
        }
    }
    let _rev = tx.commit()?;
    Ok(added)
}

/// Seed discovered JNI `JNINativeMethod` handlers as function symbols/entries (plus
/// [`JNI_SIGNATURE_KEY`] annotations) in `db`.
pub fn seed_jni_native_methods_into(db: &mut ProgramDb) -> Result<usize, LoaderError> {
    let entries = {
        let view = db.view();
        scan_jni_native_methods(&view)
    };
    if entries.is_empty() {
        return Ok(0);
    }
    let mut tx = db.begin();
    let mut added = 0usize;
    for entry in entries {
        let sym_name = format!("jni_{}", entry.name);
        if seed_named_target(
            &mut tx,
            entry.func_addr,
            &sym_name,
            entry.confidence,
            "jni-register-natives",
        )? {
            added += 1;
        }
        let skip_sig = tx
            .snapshot()
            .annotations
            .get(&(entry.func_addr, JNI_SIGNATURE_KEY.to_string()))
            .is_some_and(|existing| {
                existing.text == entry.signature
                    || existing.provenance.confidence >= entry.confidence
                    || existing.provenance.kind == ProvenanceKind::User
            });
        if !skip_sig {
            let prov = Provenance::new(
                ProvenanceKind::Loader,
                entry.confidence,
                0,
                "jni-register-natives",
            )?;
            tx.put_annotation(Annotation {
                addr: entry.func_addr,
                key: JNI_SIGNATURE_KEY.to_string(),
                text: entry.signature,
                provenance: prov,
            })?;
        }
    }
    let _rev = tx.commit()?;
    Ok(added)
}

fn is_placeholder(name: &str) -> bool {
    name.is_empty()
        || name.starts_with("sub_")
        || name.starts_with("fun_")
        || name.starts_with("FUN_")
        || name.starts_with("entry_")
}

fn seed_named_target(
    tx: &mut gndli_core::ProgramTx<'_>,
    addr: Address,
    name: &str,
    conf: Confidence,
    note: &str,
) -> Result<bool, LoaderError> {
    let already_same = tx
        .snapshot()
        .symbols
        .values()
        .any(|s| s.addr == addr && s.name == name)
        || tx
            .snapshot()
            .functions
            .values()
            .any(|f| f.entry == addr && f.name == name);
    let has_strong_sym = tx
        .snapshot()
        .symbols
        .values()
        .any(|s| s.addr == addr && !is_placeholder(&s.name) && s.provenance.confidence >= conf);
    let has_strong_fn =
        tx.snapshot().functions.values().any(|f| {
            f.entry == addr && !is_placeholder(&f.name) && f.provenance.confidence >= conf
        });
    if already_same || has_strong_sym || has_strong_fn {
        return Ok(false);
    }
    let prov = Provenance::new(ProvenanceKind::Loader, conf, 0, note)?;
    let _sid = tx.add_symbol(
        name.to_string(),
        addr,
        0,
        SymbolKind::Function,
        None,
        prov.clone(),
    )?;
    let existing_fn = tx
        .snapshot()
        .functions
        .values()
        .find(|f| f.entry == addr)
        .cloned();
    match existing_fn {
        Some(mut func)
            if is_placeholder(&func.name) && func.provenance.kind != ProvenanceKind::User =>
        {
            func.name = name.to_string();
            func.provenance = prov;
            tx.put_function(func)?;
        }
        None => {
            let _fid = tx.add_function(addr, name.to_string(), None, None, prov)?;
        }
        Some(_) => {}
    }
    Ok(true)
}
