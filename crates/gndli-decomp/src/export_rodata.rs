//! Read-only segment materialization and constant-address rewriting for [`crate::export`].
//!
//! When exported C11 functions reference raw constant addresses inside a read-only,
//! non-writable, non-executable initialized segment (such as `.rodata` arrays, TEA keys,
//! lookup tables, or one-past-the-end pointers), this module emits the segment bytes as a
//! `static const uint8_t gndli_rodata_<start>[N]` array and rewrites matching literals to
//! point into that array so compiled C11 binaries execute without dereferencing raw ELF VAs.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, AddressSpaceId, FastSet, Perms, ProgramView, Symbol, SymbolKind, new_fast_set,
};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
};

/// Maximum single RO segment size materialized inline into an exported C11 TU (1 MiB).
const MAX_RODATA_SEGMENT_BYTES: usize = 1_048_576;

/// Minimum virtual address eligible for `.rodata` pointer rewriting (avoids colliding with
/// small integer loop bounds or counts).
const MIN_RODATA_ADDR: u64 = 0x100;

/// Maximum recursive traversal depth.
const MAX_DEPTH: usize = 256;

/// Return `true` if `name` is an ARM/AArch64 ELF mapping symbol (`$a`, `$t`, `$d`, `$x`, or
/// `$<kind>.*`).
#[must_use]
pub fn is_mapping_symbol_name(name: &str) -> bool {
    let base = name.split('@').next().unwrap_or(name);
    matches!(base, "$a" | "$t" | "$d" | "$x")
        || base.starts_with("$a.")
        || base.starts_with("$t.")
        || base.starts_with("$d.")
        || base.starts_with("$x.")
}

/// Return `true` if `sym` is an architectural mapping marker symbol.
#[must_use]
pub fn is_mapping_symbol(sym: &Symbol) -> bool {
    sym.kind == SymbolKind::Mapping || is_mapping_symbol_name(&sym.name)
}

#[derive(Clone, Debug)]
struct RoSpan {
    space: AddressSpaceId,
    start: u64,
    end: u64, // inclusive of initialized_len (so one-past-the-end matches)
    name: String,
    bytes: Vec<u8>,
    writable: bool,
    word_relocs: bool,
    /// True when carved out of the post-text tail of a merged `RX` `PT_LOAD` segment.
    from_exec: bool,
}

/// Resolved relocation entry inside a pointer-width-relocated materialized data span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RelocWord {
    /// Address of an exported or external function symbol.
    Func(String),
    /// Byte offset inside another (or the same) materialized span (`is_mut` = `static mut` in Rust).
    SpanOff {
        span: String,
        offset: u64,
        is_mut: bool,
        word_relocs: bool,
    },
    /// Unresolved CRT/internal relocation initialized to zero.
    Zero,
}

/// Materialized data segment span shared by C11 and Rust exporters.
#[derive(Clone, Debug)]
pub(crate) struct MaterializedSpan {
    pub(crate) name: String,
    pub(crate) bytes: Vec<u8>,
    pub(crate) writable: bool,
    pub(crate) word_relocs: bool,
    /// Map of word index -> resolved relocation target.
    pub(crate) relocs: BTreeMap<usize, RelocWord>,
}

/// Rust-oriented variant of [`materialize_rodata`] returning structured span records so
/// [`crate::export_rs`] can emit valid Edition 2024 `static` / `static mut` declarations.
pub(crate) fn materialize_rodata_spans(
    view: &ProgramView,
    emitted_names: &BTreeMap<Address, String>,
    funcs: &mut [AstFunc],
) -> (Vec<MaterializedSpan>, BTreeSet<String>, usize, bool) {
    let ptr_bytes_u8 = view.default_space().map_or(8u8, |s| s.addr_bytes.max(1));
    let ptr_bytes = usize::from(ptr_bytes_u8);
    let ptr_bits = u16::from(ptr_bytes_u8) * 8;
    let min_bits = ptr_bits.min(32);
    let is_le = view.endian() == gndli_core::Endianness::Little;

    let has_separate_ro = view.segments().any(|s| {
        s.perms.contains(Perms::READ)
            && !s.perms.contains(Perms::EXECUTE)
            && !s.perms.contains(Perms::WRITE)
            && s.range.start >= MIN_RODATA_ADDR
            && s.initialized_len > 0
    });
    let mut candidates: Vec<RoSpan> = Vec::new();
    for seg in view.segments() {
        if !seg.perms.contains(Perms::READ) || seg.initialized_len == 0 {
            continue;
        }
        let Ok(len) = usize::try_from(seg.initialized_len) else {
            continue;
        };
        if len > MAX_RODATA_SEGMENT_BYTES || len > seg.bytes.len() {
            continue;
        }
        let writable = seg.perms.contains(Perms::WRITE);
        let seg_end = seg.range.start.saturating_add(seg.initialized_len);
        if seg.perms.contains(Perms::EXECUTE) {
            // Binaries linked with `-z noseparate-code` (default on ARM/AArch64/RISC-V) pack
            // `.rodata` right after `.text`/`.fini` inside the single `RX` `PT_LOAD` segment.
            if has_separate_ro || writable {
                continue;
            }
            let fn_end = view
                .functions()
                .filter_map(|f| {
                    let sz = f.size.unwrap_or(0);
                    let entry = f.entry.offset & !1;
                    (sz > 0
                        && f.entry.space == seg.range.space
                        && entry >= seg.range.start
                        && entry < seg_end)
                        .then_some(entry.saturating_add(sz))
                })
                .max()
                .unwrap_or(0);
            let sym_end = view
                .symbols()
                .filter_map(|s| {
                    let off = s.addr.offset & !1;
                    if s.addr.space != seg.range.space || off < seg.range.start || off >= seg_end {
                        return None;
                    }
                    let is_code_map = s.name == "$a"
                        || s.name == "$t"
                        || s.name == "$x"
                        || s.name.starts_with("$a.")
                        || s.name.starts_with("$t.")
                        || s.name.starts_with("$x.");
                    let is_code_sym = s.kind == SymbolKind::Function
                        || is_code_map
                        || matches!(s.name.as_str(), "_fini" | "_etext" | "__etext" | "etext");
                    if !is_code_sym {
                        return None;
                    }
                    let step = if s.size > 0 {
                        s.size
                    } else if s.name == "$a" || s.name.starts_with("$a.") {
                        4
                    } else if s.name == "$t" || s.name.starts_with("$t.") {
                        2
                    } else {
                        0
                    };
                    Some(off.saturating_add(step))
                })
                .max()
                .unwrap_or(0);
            let text_end = fn_end
                .max(sym_end)
                .max(MIN_RODATA_ADDR)
                .max(seg.range.start);
            if text_end >= seg_end {
                continue;
            }
            let rel = (text_end - seg.range.start) as usize;
            if rel >= len {
                continue;
            }
            candidates.push(RoSpan {
                space: seg.range.space,
                start: text_end,
                end: seg_end,
                name: format!("gndli_rodata_{text_end:x}"),
                bytes: seg.bytes[rel..len].to_vec(),
                writable: false,
                word_relocs: false,
                from_exec: true,
            });
            continue;
        }
        if seg.range.start < MIN_RODATA_ADDR {
            continue;
        }
        let prefix = if writable {
            "gndli_data"
        } else {
            "gndli_rodata"
        };
        candidates.push(RoSpan {
            space: seg.range.space,
            start: seg.range.start,
            end: seg_end,
            name: format!("{prefix}_{:x}", seg.range.start),
            bytes: seg.bytes[..len].to_vec(),
            writable,
            word_relocs: false,
            from_exec: false,
        });
    }
    if candidates.is_empty() {
        return (Vec::new(), BTreeSet::new(), ptr_bytes, is_le);
    }

    let local_data: FastSet<u64> = view
        .symbols()
        .filter(|sym| {
            matches!(sym.kind, SymbolKind::Data)
                && !sym.name.is_empty()
                && !sym.name.starts_with('.')
                && !is_mapping_symbol(sym)
                && sym.addr.offset >= MIN_RODATA_ADDR
                && {
                    let base = sym.name.split('@').next().unwrap_or(&sym.name);
                    let clean = crate::ast::sanitize_c_ident(base, "");
                    !crate::calls_fmt::is_libc_data_global(base)
                        && !crate::export::is_crt_global(&clean)
                }
        })
        .map(|sym| sym.addr.offset)
        .collect();
    let mut raw_addrs: FastSet<u64> = new_fast_set();
    let mut ptr_width_addrs: FastSet<u64> = new_fast_set();
    for f in funcs.iter() {
        collect_raw_addrs_stmts(&f.body, min_bits, &local_data, &mut raw_addrs, 0);
        collect_raw_addrs_stmts(&f.body, ptr_bits, &local_data, &mut ptr_width_addrs, 0);
    }
    let mut active_indices: BTreeSet<usize> = BTreeSet::new();
    for &addr in &raw_addrs {
        if let Some(idx) = candidates
            .iter()
            .position(|c| !c.writable && !c.from_exec && addr >= c.start && addr <= c.end)
        {
            active_indices.insert(idx);
        }
    }
    for &addr in &ptr_width_addrs {
        if let Some(idx) = candidates
            .iter()
            .position(|c| (c.writable || c.from_exec) && addr >= c.start && addr <= c.end)
        {
            active_indices.insert(idx);
        }
    }
    if active_indices.is_empty() {
        return (Vec::new(), BTreeSet::new(), ptr_bytes, is_le);
    }
    // Transitively activate any candidate segment referenced by a relative relocation inside an
    // already-active segment (e.g. `.data.rel.ro` tables holding pointers to `.rodata` strings).
    if matches!(ptr_bytes, 4 | 8) {
        let mut work: Vec<usize> = active_indices.iter().copied().collect();
        while let Some(cur_idx) = work.pop() {
            let span = &candidates[cur_idx];
            for rel in view.relocations() {
                if rel.addr.space != span.space
                    || rel.addr.offset < span.start
                    || rel.addr.offset.saturating_add(ptr_bytes as u64) > span.end
                {
                    continue;
                }
                let off = (rel.addr.offset - span.start) as usize;
                if !off.is_multiple_of(ptr_bytes) {
                    continue;
                }
                if let Some(taddr) =
                    reloc_target_offset(rel, &span.bytes[off..off + ptr_bytes], is_le)
                    && let Some(target_idx) = candidates.iter().position(|c| {
                        c.space == rel.addr.space && taddr >= c.start && taddr <= c.end
                    })
                    && active_indices.insert(target_idx)
                {
                    work.push(target_idx);
                }
            }
        }
    }
    let mut active: Vec<RoSpan> = active_indices
        .into_iter()
        .map(|i| candidates[i].clone())
        .collect();
    // Pre-mark which spans will be emitted as `word_relocs` arrays so cross-span pointer casts
    // know whether the target array has element type `uint8_t` or `uintptr_t`.
    if matches!(ptr_bytes, 4 | 8) {
        for span in &mut active {
            if span.start % (ptr_bytes as u64) != 0 {
                continue;
            }
            let has_rel = view.relocations().any(|rel| {
                rel.addr.space == span.space
                    && rel.addr.offset >= span.start
                    && rel.addr.offset.saturating_add(ptr_bytes as u64) <= span.end
                    && ((rel.addr.offset - span.start) as usize).is_multiple_of(ptr_bytes)
                    && is_word_relocation(rel)
            });
            if has_rel {
                span.word_relocs = true;
            }
        }
    }
    // Order non-relocated `.rodata` spans before relocated `.data.rel.ro` spans so C11 static
    // initializers referencing earlier byte arrays never need forward declarations.
    active.sort_by_key(|s| (s.word_relocs, s.writable, s.start));
    let span_meta: Vec<(AddressSpaceId, u64, u64, String, bool, bool)> = active
        .iter()
        .map(|s| {
            (
                s.space,
                s.start,
                s.end,
                s.name.clone(),
                s.writable || s.word_relocs,
                s.word_relocs,
            )
        })
        .collect();
    let mut span_relocs: Vec<BTreeMap<usize, RelocWord>> = vec![BTreeMap::new(); active.len()];
    let mut extra_ext_syms: BTreeSet<String> = BTreeSet::new();
    if matches!(ptr_bytes, 4 | 8) {
        for (idx, span) in active.iter().enumerate() {
            if !span.word_relocs {
                continue;
            }
            for rel in view.relocations() {
                if rel.addr.space != span.space
                    || rel.addr.offset < span.start
                    || rel.addr.offset.saturating_add(ptr_bytes as u64) > span.end
                    || !is_word_relocation(rel)
                {
                    continue;
                }
                let off = (rel.addr.offset - span.start) as usize;
                if !off.is_multiple_of(ptr_bytes) {
                    continue;
                }
                let word_idx = off / ptr_bytes;
                let rw = resolve_reloc_word(
                    view,
                    emitted_names,
                    &span_meta,
                    rel,
                    &span.bytes[off..off + ptr_bytes],
                    is_le,
                    &mut extra_ext_syms,
                );
                span_relocs[idx].insert(word_idx, rw);
            }
        }
    }
    let mut str_to_span: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut all_strs: BTreeSet<String> = BTreeSet::new();
    for f in funcs.iter() {
        collect_strs_stmts(&f.body, &mut all_strs, 0);
    }
    for s in all_strs {
        let mut needle = s.as_bytes().to_vec();
        needle.push(0);
        for (idx, span) in active.iter().enumerate() {
            if span.writable {
                continue;
            }
            if let Some(pos) = find_subslice(&span.bytes, &needle) {
                let s_start = span.start.saturating_add(pos as u64);
                let s_end = s_start.saturating_add(needle.len() as u64);
                if raw_addrs.iter().any(|&a| (s_start..=s_end).contains(&a)) {
                    str_to_span.entry(s.clone()).or_insert((idx, pos as u64));
                    break;
                }
            }
        }
    }
    let rctx = RewriteCtx {
        spans: &active,
        strs: &str_to_span,
        local_data: &local_data,
        ptr_bits,
        min_bits,
    };
    for f in funcs.iter_mut() {
        rewrite_stmts(&mut f.body, &rctx, 0);
    }
    let out = active
        .into_iter()
        .zip(span_relocs)
        .map(|(s, relocs)| MaterializedSpan {
            name: s.name,
            bytes: s.bytes,
            writable: s.writable,
            word_relocs: s.word_relocs,
            relocs,
        })
        .collect();
    (out, extra_ext_syms, ptr_bytes, is_le)
}

/// Collect referenced RO (and pointer-width-referenced initialized writable) segments across
/// `funcs`, rewrite matching constant addresses (and sibling string literals sharing a
/// referenced range with a raw end pointer) into array references, and return the C11
/// `static [const] uint8_t` / `static [const] uintptr_t` declarations section plus any external
/// function symbols referenced by relocated function-pointer slots.
pub(crate) fn materialize_rodata(
    view: &ProgramView,
    emitted_names: &BTreeMap<Address, String>,
    funcs: &mut [AstFunc],
) -> (String, BTreeSet<String>) {
    let (spans, extra_ext_syms, ptr_bytes, is_le) =
        materialize_rodata_spans(view, emitted_names, funcs);
    if spans.is_empty() {
        return (String::new(), extra_ext_syms);
    }
    let mut out = String::new();
    for span in &spans {
        let qual = if span.writable { "" } else { "const " };
        if span.word_relocs {
            let word_count = span.bytes.len().div_ceil(ptr_bytes);
            let _ok = writeln!(
                out,
                "static {qual}uintptr_t {}[{word_count}] = {{",
                span.name
            );
            for w in 0..word_count {
                let item = match span.relocs.get(&w) {
                    Some(RelocWord::Func(sym)) => format!("(uintptr_t)&{sym}"),
                    Some(RelocWord::SpanOff {
                        span: tgt,
                        offset: 0,
                        ..
                    }) => format!("(uintptr_t){tgt}"),
                    Some(RelocWord::SpanOff {
                        span: tgt,
                        offset,
                        word_relocs: true,
                        ..
                    }) => format!("(uintptr_t)((const uint8_t *){tgt} + {offset})"),
                    Some(RelocWord::SpanOff {
                        span: tgt,
                        offset,
                        word_relocs: false,
                        ..
                    }) => format!("(uintptr_t)({tgt} + {offset})"),
                    Some(RelocWord::Zero) => "0".to_string(),
                    None => {
                        let mut raw = 0u64;
                        let base = w * ptr_bytes;
                        for b in 0..ptr_bytes {
                            let byte = span.bytes.get(base + b).copied().unwrap_or(0);
                            let shift = if is_le {
                                b * 8
                            } else {
                                (ptr_bytes - 1 - b) * 8
                            };
                            raw |= u64::from(byte) << shift;
                        }
                        format!("0x{raw:x}ULL")
                    }
                };
                if w % 4 == 0 {
                    out.push_str("    ");
                }
                let _ok = write!(out, "{item},");
                if w % 4 == 3 || w + 1 == word_count {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            out.push_str("};\n");
            continue;
        }
        let _ok = writeln!(
            out,
            "static {qual}uint8_t {}[{}] = {{",
            span.name,
            span.bytes.len()
        );
        for chunk in span.bytes.chunks(16) {
            out.push_str("    ");
            for (i, b) in chunk.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                let _ok = write!(out, "0x{b:02x},");
            }
            out.push('\n');
        }
        out.push_str("};\n");
    }
    (out, extra_ext_syms)
}

fn is_word_relocation(rel: &gndli_core::Relocation) -> bool {
    rel.kind.contains("RELATIVE")
        || rel.kind.contains("Relative")
        || rel.target_addr.is_some()
        || rel.target_symbol.is_some()
}

fn reloc_target_offset(rel: &gndli_core::Relocation, raw_bytes: &[u8], is_le: bool) -> Option<u64> {
    if let Some(taddr) = rel.target_addr {
        return Some(taddr.offset);
    }
    if rel.kind.contains("RELATIVE") || rel.kind.contains("Relative") {
        let mut raw = 0u64;
        for (i, &b) in raw_bytes.iter().enumerate() {
            let shift = if is_le {
                i * 8
            } else {
                (raw_bytes.len() - 1 - i) * 8
            };
            raw |= u64::from(b) << shift;
        }
        return Some(raw);
    }
    None
}

fn resolve_reloc_word(
    view: &ProgramView,
    emitted_names: &BTreeMap<Address, String>,
    span_meta: &[(AddressSpaceId, u64, u64, String, bool, bool)],
    rel: &gndli_core::Relocation,
    raw_bytes: &[u8],
    is_le: bool,
    extra_ext_syms: &mut BTreeSet<String>,
) -> RelocWord {
    if let Some(taddr_off) = reloc_target_offset(rel, raw_bytes, is_le) {
        let cand = Address::new(rel.addr.space, taddr_off);
        // On ARM32/Thumb-2, relative relocations targeting Thumb functions set bit 0 (`entry | 1`)
        // while `emitted_names` is keyed by the even-aligned function entry (`entry & !1`).
        let arm_cand = matches!(
            view.arch(),
            gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
        )
        .then(|| Address::new(rel.addr.space, taddr_off & !1));
        if let Some(sym) = emitted_names
            .get(&cand)
            .or_else(|| arm_cand.and_then(|c| emitted_names.get(&c)))
        {
            return RelocWord::Func(sym.clone());
        }
        for (sp, start, end, name, is_mut, word_relocs) in span_meta {
            if *sp == rel.addr.space && taddr_off >= *start && taddr_off <= *end {
                return RelocWord::SpanOff {
                    span: name.clone(),
                    offset: taddr_off - *start,
                    is_mut: *is_mut,
                    word_relocs: *word_relocs,
                };
            }
        }
    }
    if let Some(sid) = rel.target_symbol
        && let Some(sym) = view.symbol(sid)
        && !sym.name.is_empty()
        && !is_mapping_symbol(sym)
    {
        let base = sym.name.split('@').next().unwrap_or(&sym.name);
        if !base.is_empty()
            && !crate::lower_fields::is_weak_crt_symbol(base)
            && !crate::calls_fmt::is_libc_data_global(base)
            && matches!(sym.kind, SymbolKind::Function | SymbolKind::Import)
        {
            let clean = crate::ast::sanitize_c_ident(base, "ext_fn");
            extra_ext_syms.insert(clean.clone());
            return RelocWord::Func(clean);
        }
    }
    RelocWord::Zero
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn collect_raw_addrs_stmts(
    stmts: &[AstStmt],
    min_bits: u16,
    local_data: &FastSet<u64>,
    out: &mut FastSet<u64>,
    depth: usize,
) {
    if depth > MAX_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                collect_raw_addrs_expr(e, min_bits, local_data, out);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                collect_raw_addrs_expr(lhs, min_bits, local_data, out);
                collect_raw_addrs_expr(rhs, min_bits, local_data, out);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                collect_raw_addrs_expr(e, min_bits, local_data, out);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_raw_addrs_expr(cond, min_bits, local_data, out);
                collect_raw_addrs_stmts(then_body, min_bits, local_data, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_raw_addrs_stmts(eb, min_bits, local_data, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_raw_addrs_expr(cond, min_bits, local_data, out);
                collect_raw_addrs_stmts(body, min_bits, local_data, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_raw_addrs_stmts(
                        core::slice::from_ref(i),
                        min_bits,
                        local_data,
                        out,
                        depth + 1,
                    );
                }
                if let Some(c) = cond {
                    collect_raw_addrs_expr(c, min_bits, local_data, out);
                }
                if let Some(st) = step {
                    collect_raw_addrs_stmts(
                        core::slice::from_ref(st),
                        min_bits,
                        local_data,
                        out,
                        depth + 1,
                    );
                }
                collect_raw_addrs_stmts(body, min_bits, local_data, out, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_raw_addrs_expr(selector, min_bits, local_data, out);
                for arm in arms {
                    collect_raw_addrs_stmts(&arm.body, min_bits, local_data, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_raw_addrs_stmts(d, min_bits, local_data, out, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => {
                collect_raw_addrs_stmts(inner, min_bits, local_data, out, depth + 1);
            }
            _ => {}
        }
    }
}

fn is_stack_frame_expr(expr: &AstExpr) -> bool {
    match &expr.kind {
        AstExprKind::Var(n) => n == "stack_frame",
        AstExprKind::Cast { expr: inner, .. } => is_stack_frame_expr(inner),
        _ => false,
    }
}

fn collect_raw_addrs_expr(
    root: &AstExpr,
    min_bits: u16,
    local_data: &FastSet<u64>,
    out: &mut FastSet<u64>,
) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::IntLit(v)
                if e.ty.bit_width() >= min_bits
                    && *v >= u128::from(MIN_RODATA_ADDR)
                    && *v <= u128::from(u64::MAX) =>
            {
                out.insert(*v as u64);
            }
            AstExprKind::Global { addr, .. } if local_data.contains(&addr.offset) => {
                out.insert(addr.offset);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } if matches!(&arg.kind, AstExprKind::Global { addr, .. } if local_data.contains(&addr.offset)) => {
                if let AstExprKind::Global { addr, .. } = &arg.kind {
                    out.insert(addr.offset);
                }
            }
            AstExprKind::Binary { op, lhs, rhs } => {
                // Never treat a literal operand of scalar bitwise/multiplicative/shift arithmetic
                // (e.g. `*(uint16_t *)p ^ 0x2164`) as a `.rodata` pointer!
                let non_ptr_lit_op = matches!(
                    op,
                    AstBinaryOp::BitXor
                        | AstBinaryOp::BitAnd
                        | AstBinaryOp::BitOr
                        | AstBinaryOp::Mul
                        | AstBinaryOp::Div
                        | AstBinaryOp::Rem
                );
                if !(non_ptr_lit_op && matches!(lhs.kind, AstExprKind::IntLit(_))) {
                    stack.push(lhs);
                }
                if !matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
                    && !(matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
                        && is_stack_frame_expr(lhs))
                    && !(non_ptr_lit_op && matches!(rhs.kind, AstExprKind::IntLit(_)))
                {
                    stack.push(rhs);
                }
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => stack.push(arg),
            AstExprKind::Index { base, index } => {
                stack.push(base);
                stack.push(index);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
            }
            AstExprKind::Call { callee, args, .. } => {
                if !matches!(callee.kind, AstExprKind::Global { .. }) {
                    stack.push(callee);
                }
                stack.extend(args.iter());
            }
            _ => {}
        }
    }
}

fn collect_strs_stmts(stmts: &[AstStmt], out: &mut BTreeSet<String>, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => collect_strs_expr(e, out),
            AstStmtKind::Assign { lhs, rhs } => {
                collect_strs_expr(lhs, out);
                collect_strs_expr(rhs, out);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => collect_strs_expr(e, out),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_strs_expr(cond, out);
                collect_strs_stmts(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_strs_stmts(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_strs_expr(cond, out);
                collect_strs_stmts(body, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_strs_stmts(core::slice::from_ref(i), out, depth + 1);
                }
                if let Some(c) = cond {
                    collect_strs_expr(c, out);
                }
                if let Some(st) = step {
                    collect_strs_stmts(core::slice::from_ref(st), out, depth + 1);
                }
                collect_strs_stmts(body, out, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_strs_expr(selector, out);
                for arm in arms {
                    collect_strs_stmts(&arm.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_strs_stmts(d, out, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => collect_strs_stmts(inner, out, depth + 1),
            _ => {}
        }
    }
}

fn collect_strs_expr(root: &AstExpr, out: &mut BTreeSet<String>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::StrLit(s) => {
                out.insert(s.clone());
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => stack.push(arg),
            AstExprKind::Binary { lhs, rhs, .. }
            | AstExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
            }
            AstExprKind::Call { callee, args, .. } => {
                if !matches!(callee.kind, AstExprKind::Global { .. }) {
                    stack.push(callee);
                }
                stack.extend(args.iter());
            }
            _ => {}
        }
    }
}

struct RewriteCtx<'a> {
    spans: &'a [RoSpan],
    strs: &'a BTreeMap<String, (usize, u64)>,
    local_data: &'a FastSet<u64>,
    ptr_bits: u16,
    min_bits: u16,
}

fn rewrite_stmts(stmts: &mut [AstStmt], ctx: &RewriteCtx<'_>, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                rewrite_expr(e, ctx, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_expr(lhs, ctx, 0);
                rewrite_expr(rhs, ctx, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                rewrite_expr(e, ctx, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, ctx, 0);
                rewrite_stmts(then_body, ctx, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, ctx, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                rewrite_expr(cond, ctx, 0);
                rewrite_stmts(body, ctx, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_stmts(core::slice::from_mut(i), ctx, depth + 1);
                }
                if let Some(c) = cond {
                    rewrite_expr(c, ctx, 0);
                }
                if let Some(st) = step {
                    rewrite_stmts(core::slice::from_mut(st), ctx, depth + 1);
                }
                rewrite_stmts(body, ctx, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_expr(selector, ctx, 0);
                for arm in arms {
                    rewrite_stmts(&mut arm.body, ctx, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_stmts(d, ctx, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => {
                rewrite_stmts(inner, ctx, depth + 1);
            }
            _ => {}
        }
    }
}

fn make_rodata_ptr_expr(
    span: &RoSpan,
    delta: u64,
    ptr_bits: u16,
    origin: Option<Address>,
) -> AstExpr {
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: span.bytes.len() as u64,
    };
    let raw_base = AstExpr::new(
        AstExprKind::Global {
            name: span.name.clone(),
            addr: Address::new(span.space, span.start),
        },
        arr_ty,
        origin,
    );
    // For `uintptr_t` relocation arrays, cast to `const uint8_t *` before adding a byte `delta`
    // so C pointer arithmetic advances by bytes rather than pointer-sized words.
    let base = if span.word_relocs && delta != 0 {
        let bptr = if span.writable {
            AstType::ptr(AstType::uint(8))
        } else {
            AstType::const_ptr(AstType::uint(8))
        };
        AstExpr::new(
            AstExprKind::Cast {
                target: bptr.clone(),
                expr: Box::new(raw_base),
            },
            bptr,
            origin,
        )
    } else {
        raw_base
    };
    let ptr_ty = if span.writable {
        AstType::ptr(AstType::uint(8))
    } else {
        AstType::const_ptr(AstType::uint(8))
    };
    let addr_expr = if delta == 0 {
        base
    } else {
        AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs: Box::new(base),
                rhs: Box::new(AstExpr::int_lit(u128::from(delta), ptr_bits, false, origin)),
            },
            ptr_ty.clone(),
            origin,
        )
    };
    if ptr_bits < 64 {
        // Keep pointer width native (`const uint8_t *` / `uint8_t *`) instead of truncating to
        // `uint32_t` so 32-bit guest exports (e.g. ARM32) do not truncate host pointers on LP64.
        return AstExpr::new(
            AstExprKind::Cast {
                target: ptr_ty.clone(),
                expr: Box::new(addr_expr),
            },
            ptr_ty,
            origin,
        );
    }
    AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(ptr_bits),
            expr: Box::new(addr_expr),
        },
        AstType::uint(ptr_bits),
        origin,
    )
}

fn rewrite_expr(expr: &mut AstExpr, ctx: &RewriteCtx<'_>, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    let origin = expr.origin_addr;
    if let AstExprKind::Unary {
        op: AstUnaryOp::AddrOf,
        arg,
    } = &expr.kind
        && let AstExprKind::Global { addr, .. } = &arg.kind
        && ctx.local_data.contains(&addr.offset)
        && let Some(span) = ctx
            .spans
            .iter()
            .find(|c| addr.space == c.space && addr.offset >= c.start && addr.offset <= c.end)
    {
        let ptr = make_rodata_ptr_expr(span, addr.offset - span.start, ctx.ptr_bits, origin);
        let orig_ty = expr.ty.clone();
        *expr = AstExpr::new(
            AstExprKind::Cast {
                target: orig_ty.clone(),
                expr: Box::new(ptr),
            },
            orig_ty,
            origin,
        );
        return;
    }
    if let AstExprKind::Global { addr, .. } = &expr.kind
        && ctx.local_data.contains(&addr.offset)
        && let Some(span) = ctx.spans.iter().find(|c| {
            addr.space == c.space
                && addr.offset >= c.start
                && if matches!(expr.ty, AstType::Array { .. }) {
                    addr.offset <= c.end
                } else {
                    addr.offset < c.end
                }
        })
    {
        let ptr = make_rodata_ptr_expr(span, addr.offset - span.start, ctx.ptr_bits, origin);
        let orig_ty = expr.ty.clone();
        if matches!(orig_ty, AstType::Array { .. }) {
            *expr = AstExpr::new(
                AstExprKind::Cast {
                    target: orig_ty.clone(),
                    expr: Box::new(ptr),
                },
                orig_ty,
                origin,
            );
        } else {
            let pty = if span.writable {
                AstType::ptr(orig_ty.clone())
            } else {
                AstType::const_ptr(orig_ty.clone())
            };
            *expr = AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg: Box::new(AstExpr::new(
                        AstExprKind::Cast {
                            target: pty.clone(),
                            expr: Box::new(ptr),
                        },
                        pty,
                        origin,
                    )),
                },
                orig_ty,
                origin,
            );
        }
        return;
    }
    match &mut expr.kind {
        AstExprKind::IntLit(v)
            if expr.ty.bit_width() >= ctx.min_bits
                && *v >= u128::from(MIN_RODATA_ADDR)
                && *v <= u128::from(u64::MAX) =>
        {
            let addr = *v as u64;
            let is_ptr_w = expr.ty.bit_width() >= ctx.ptr_bits || expr.ty.is_ptr();
            if let Some(span) = ctx.spans.iter().find(|c| {
                addr >= c.start && addr <= c.end && ((!c.writable && !c.from_exec) || is_ptr_w)
            }) {
                *expr = make_rodata_ptr_expr(span, addr - span.start, ctx.ptr_bits, origin);
            }
        }
        AstExprKind::StrLit(s) => {
            if let Some(&(idx, delta)) = ctx.strs.get(s.as_str()) {
                let ptr = make_rodata_ptr_expr(&ctx.spans[idx], delta, ctx.ptr_bits, origin);
                *expr = AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::c_str(),
                        expr: Box::new(ptr),
                    },
                    AstType::c_str(),
                    origin,
                );
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let non_ptr_lit_op = matches!(
                op,
                AstBinaryOp::BitXor
                    | AstBinaryOp::BitAnd
                    | AstBinaryOp::BitOr
                    | AstBinaryOp::Mul
                    | AstBinaryOp::Div
                    | AstBinaryOp::Rem
            );
            let skip_rhs_stack =
                matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub) && is_stack_frame_expr(lhs);
            if !(non_ptr_lit_op && matches!(lhs.kind, AstExprKind::IntLit(_))) {
                rewrite_expr(lhs, ctx, depth + 1);
            }
            if !matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
                && !skip_rhs_stack
                && !(non_ptr_lit_op && matches!(rhs.kind, AstExprKind::IntLit(_)))
            {
                rewrite_expr(rhs, ctx, depth + 1);
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => {
            rewrite_expr(arg, ctx, depth + 1);
        }
        AstExprKind::Index { base, index } => {
            rewrite_expr(base, ctx, depth + 1);
            rewrite_expr(index, ctx, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, ctx, depth + 1);
            rewrite_expr(then_expr, ctx, depth + 1);
            rewrite_expr(else_expr, ctx, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            if !matches!(callee.kind, AstExprKind::Global { .. }) {
                rewrite_expr(callee, ctx, depth + 1);
            }
            for a in args {
                rewrite_expr(a, ctx, depth + 1);
            }
        }
        _ => {}
    }
}
