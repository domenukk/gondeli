//! Code Property Graph (CPG) fact extractor over [`ProgramView`], [`MidFunc`], and
//! optional [`DecompileOutput`] / [`CompiledIsa`].

use gndli_core::{Address, FastMap, FastSet, Perms, ProgramView, new_fast_map, new_fast_set};
use gndli_decomp::{DecompileOutput, read_ro_c_string};
use gndli_ir::{MidFunc, PureExpr};
use gndli_sleigh::CompiledIsa;
use serde::{Deserialize, Serialize};

use crate::datalog::{FactStore, QueryBudget, QueryResult, run_query};
use crate::error::QueryError;
use crate::facts_flow::extract_function_facts;
use crate::value::Atom;

/// Maximum number of standalone read-only string literals emitted during section scanning.
const MAX_SCANNED_STRINGS: usize = 10_000;

/// Maximum string literal length emitted into `string_lit` / `string_ref`.
const MAX_EMITTED_STR_LEN: usize = 256;

/// Declarative taint-tracking specification compiled into and executed as `GNDQL`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintSpec {
    /// Human-readable taint rule name.
    pub name: String,
    /// Normalized source callee names (e.g. `"fgets"`, `"getenv"`, `"read"`, `"recv"`),
    /// or `"param"` to seed from formal function parameters.
    pub sources: Vec<String>,
    /// Normalized sink callee names (e.g. `"system"`, `"strcpy"`, `"printf"`).
    pub sinks: Vec<String>,
    /// Normalized sanitizer callee names whose outputs break taint propagation.
    pub sanitizers: Vec<String>,
    /// Maximum intra-procedural dataflow hops (capped at `64`).
    pub max_hops: usize,
}

impl TaintSpec {
    /// Generate a self-contained, stratified `GNDQL` query realizing this taint configuration.
    #[must_use]
    pub fn to_gndql(&self) -> String {
        let mut src = String::with_capacity(512);
        let hops = self.max_hops.clamp(1, 64);

        let sanitized_pat = self
            .sanitizers
            .iter()
            .map(|s| normalize_callee_name(s))
            .collect::<Vec<_>>()
            .join("|");
        if sanitized_pat.is_empty() {
            src.push_str("rule taint__san(F, V) :- call_ret(F, _, V), 1 = 0.\n");
        } else {
            src.push_str(&format!(
                "rule taint__san(F, V) :- call_norm(F, S, N), call_ret(F, S, V), matches_any(N, {sanitized_pat:?}).\n"
            ));
        }

        let mut call_sources = Vec::new();
        let mut include_params = false;
        for s in &self.sources {
            if s.eq_ignore_ascii_case("param") || s.eq_ignore_ascii_case("params") {
                include_params = true;
            } else {
                call_sources.push(normalize_callee_name(s));
            }
        }
        if include_params {
            src.push_str(
                "rule taint__reach(F, V, 0) :- def(F, V, _, \"param\"), not taint__san(F, V).\n",
            );
        }
        if !call_sources.is_empty() {
            let pat = call_sources.join("|");
            src.push_str(&format!(
                "rule taint__reach(F, V, 0) :- call_norm(F, S, N), call_ret(F, S, V), matches_any(N, {pat:?}), not taint__san(F, V).\n"
            ));
            // Also seed out-parameter buffers for common input APIs like fgets/read/recv/scanf.
            src.push_str(&format!(
                "rule taint__reach(F, V, 0) :- call_norm(F, S, N), call_arg(F, S, 0, false, _, E, _, _), expr_uses_val(F, E, V), matches_any(N, {pat:?}), not taint__san(F, V).\n"
            ));
            src.push_str(&format!(
                "rule taint__reach(F, V, 0) :- call_norm(F, S, N), call_arg(F, S, 1, false, _, E, _, _), expr_uses_val(F, E, V), matches_any(N, {pat:?}), not taint__san(F, V).\n"
            ));
        }

        if hops >= 64 {
            src.push_str("rule taint__flow(F, V) :- taint__reach(F, V, 0).\n");
            src.push_str(
                "rule taint__flow(F, D) :- taint__flow(F, S), dataflow(F, S, D), not taint__san(F, D).\n",
            );
        } else {
            src.push_str("rule taint__flow(F, V) :- taint__reach(F, V, _).\n");
            for step in 0..hops {
                let next = step + 1;
                src.push_str(&format!(
                    "rule taint__reach(F, D, {next}) :- taint__reach(F, S, {step}), dataflow(F, S, D), not taint__san(F, D).\n"
                ));
            }
        }

        // Propagate taint from a call's tainted argument into its target slot (e.g. snprintf).
        src.push_str(
            "rule taint__slot(F, Slot) :- taint__flow(F, V), expr_uses_val(F, E, V), call_arg(F, S, _, false, _, E, _, _), call_norm(F, S, N), not taint__san_call(F, S), matches_any(N, \"snprintf|sprintf|strcpy|strncpy|strcat|strncat|memcpy|memmove\"), call_arg(F, S, 0, false, _, DstE, \"stack_addr\", _), expr_uses_slot(F, DstE, Slot).\n",
        );
        if sanitized_pat.is_empty() {
            src.push_str("rule taint__san_call(F, S) :- call_norm(F, S, _), 1 = 0.\n");
        } else {
            src.push_str(&format!(
                "rule taint__san_call(F, S) :- call_norm(F, S, N), matches_any(N, {sanitized_pat:?}).\n"
            ));
        }

        let sink_pat = self
            .sinks
            .iter()
            .map(|s| normalize_callee_name(s))
            .collect::<Vec<_>>()
            .join("|");
        if sink_pat.is_empty() {
            src.push_str("rule taint__hit(F, S, N, 0) :- call_norm(F, S, N), 1 = 0.\n");
        } else {
            src.push_str(&format!(
                "rule taint__hit(F, S, N, Idx) :- call_norm(F, S, N), matches_any(N, {sink_pat:?}), call_arg(F, S, Idx, false, _, E, _, _), expr_uses_val(F, E, V), taint__flow(F, V).\n"
            ));
            src.push_str(&format!(
                "rule taint__hit(F, S, N, Idx) :- call_norm(F, S, N), matches_any(N, {sink_pat:?}), call_arg(F, S, Idx, false, _, E, _, _), expr_uses_slot(F, E, Slot), taint__slot(F, Slot).\n"
            ));
        }
        src.push_str("select F, S, N, Idx from taint__hit(F, S, N, Idx).\n");
        src
    }

    /// Compile this taint specification to `GNDQL` and run it against `store`.
    pub fn run(&self, store: &FactStore, budget: &QueryBudget) -> Result<QueryResult, QueryError> {
        let gndql = self.to_gndql();
        let mut results = run_query(store, &gndql, budget)?;
        Ok(results.pop().unwrap_or(QueryResult {
            columns: vec![
                "F".to_string(),
                "S".to_string(),
                "N".to_string(),
                "Idx".to_string(),
            ],
            rows: Vec::new(),
        }))
    }
}

/// Normalize a symbol or PLT stub name into its canonical base libc/function identifier.
///
/// Examples:
/// - `"printf@plt"` -> `"printf"`
/// - `"strcpy@@GLIBC_2.2.5"` -> `"strcpy"`
/// - `"__isoc99_scanf"` -> `"scanf"`
/// - `"__snprintf_chk"` -> `"snprintf"`
/// - `"__printf_chk@plt"` -> `"printf"`
/// - `"imp.memcpy"` -> `"memcpy"`
#[must_use]
pub fn normalize_callee_name(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(before_at) = s.split('@').next() {
        s = before_at;
    }
    for prefix in ["plt.sec.", "plt.", "imp.", "j_", "__imp_"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    for prefix in ["__isoc99_", "__isoc23_", "__isoc2x_", "__libc_", "__GI_"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    if let Some(inner) = s.strip_prefix("__").and_then(|r| r.strip_suffix("_chk")) {
        s = inner;
    }
    if let Some(rest) = s.strip_prefix('_')
        && !rest.starts_with('_')
        && is_known_c_symbol(rest)
    {
        s = rest;
    }
    s.to_string()
}

fn is_known_c_symbol(name: &str) -> bool {
    matches!(
        name,
        "printf"
            | "fprintf"
            | "sprintf"
            | "snprintf"
            | "vprintf"
            | "vfprintf"
            | "vsprintf"
            | "vsnprintf"
            | "dprintf"
            | "syslog"
            | "scanf"
            | "sscanf"
            | "fscanf"
            | "strcpy"
            | "strncpy"
            | "strcat"
            | "strncat"
            | "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "gets"
            | "fgets"
            | "malloc"
            | "calloc"
            | "realloc"
            | "free"
            | "alloca"
            | "system"
            | "popen"
            | "execve"
            | "execl"
            | "execlp"
            | "execvp"
            | "getenv"
            | "read"
            | "write"
            | "recv"
            | "recvfrom"
            | "strtol"
            | "strtoul"
            | "atoi"
            | "atol"
            | "mktemp"
            | "tmpnam"
            | "puts"
            | "strcmp"
            | "strncmp"
            | "strlen"
    )
}

/// Format [`Perms`] as compact uppercase permission letters (e.g. `"RWX"`, `"RX"`, `"RW"`, `"R"`).
#[must_use]
pub fn format_perms(perms: Perms) -> String {
    let mut out = String::with_capacity(3);
    if perms.contains(Perms::READ) {
        out.push('R');
    }
    if perms.contains(Perms::WRITE) {
        out.push('W');
    }
    if perms.contains(Perms::EXECUTE) {
        out.push('X');
    }
    if out.is_empty() {
        out.push_str("---");
    }
    out
}

/// Extract deterministic Code Property Graph (CPG) facts from `view` and the supplied
/// `(MidFunc, Option<&DecompileOutput>)` slices into a revision-keyed [`FactStore`].
#[must_use]
pub fn extract_facts(
    view: &ProgramView,
    funcs: &[(&MidFunc, Option<&DecompileOutput>)],
) -> FactStore {
    extract_facts_with_isa(view, None, funcs)
}

/// Extract deterministic CPG facts, additionally using `isa` (when supplied) to resolve
/// `CALLOTHER` userop names/fidelities and decode stripped PLT stubs.
#[must_use]
pub fn extract_facts_with_isa(
    view: &ProgramView,
    isa: Option<&CompiledIsa>,
    funcs: &[(&MidFunc, Option<&DecompileOutput>)],
) -> FactStore {
    let mut store = FactStore::new(view.revision());

    // 1. Program-level functions.
    let mut seen_fn_addrs: FastSet<Address> = new_fast_set();
    for f in view.functions() {
        let _ins = seen_fn_addrs.insert(f.entry);
        let _added = store.insert_fact(
            "function",
            vec![
                Atom::Addr(f.entry),
                Atom::Str(f.name.clone()),
                Atom::Uint(u128::from(f.size.unwrap_or(0))),
                Atom::Bool(f.is_noreturn),
            ],
        );
    }

    // 2. Symbols.
    for sym in view.symbols() {
        let _added = store.insert_fact(
            "symbol",
            vec![
                Atom::Addr(sym.addr),
                Atom::Str(sym.name.clone()),
                Atom::Str(sym.kind.to_string()),
            ],
        );
    }

    // 3. Segments + read-only string literal scan.
    let mut emitted_strings = 0usize;
    let mut string_cache: FastMap<Address, String> = new_fast_map();
    for seg in view.segments() {
        let _added = store.insert_fact(
            "segment",
            vec![
                Atom::Addr(seg.range.start_addr()),
                Atom::Addr(seg.range.end_addr()),
                Atom::Str(format_perms(seg.perms)),
                Atom::Str(seg.name.clone()),
            ],
        );
        let is_ro_data = seg.perms.contains(Perms::READ)
            && !seg.perms.contains(Perms::WRITE)
            && (!seg.perms.contains(Perms::EXECUTE) || seg.name.contains("rodata"));
        if is_ro_data && emitted_strings < MAX_SCANNED_STRINGS {
            scan_segment_strings(
                seg.range.space,
                seg.range.start,
                seg.bytes.as_ref(),
                &mut store,
                &mut string_cache,
                &mut emitted_strings,
            );
        }
    }

    // 4. Per-function CFG, SSA, dataflow, call, memory, stack, and metric facts.
    let mut sorted_funcs: Vec<(&MidFunc, Option<&DecompileOutput>)> = funcs.to_vec();
    sorted_funcs.sort_by_key(|(f, _)| (f.entry_addr, f.name.as_str()));
    for (mid, decomp) in sorted_funcs {
        if seen_fn_addrs.insert(mid.entry_addr) {
            let span: u64 = mid
                .blocks
                .values()
                .map(|b| b.origin_range.len())
                .fold(0u64, u64::saturating_add);
            let _added = store.insert_fact(
                "function",
                vec![
                    Atom::Addr(mid.entry_addr),
                    Atom::Str(mid.name.clone()),
                    Atom::Uint(u128::from(span)),
                    Atom::Bool(false),
                ],
            );
        }
        extract_function_facts(view, isa, mid, decomp, &mut string_cache, &mut store);
        emit_expr_string_refs(view, mid, &mut string_cache, &mut store);
    }

    store
}

fn scan_segment_strings(
    space: gndli_core::AddressSpaceId,
    base: u64,
    bytes: &[u8],
    store: &mut FactStore,
    cache: &mut FastMap<Address, String>,
    emitted: &mut usize,
) {
    let mut i = 0usize;
    while i < bytes.len() && *emitted < MAX_SCANNED_STRINGS {
        if bytes[i] == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i] != 0 && (i - start) < MAX_EMITTED_STR_LEN {
            i += 1;
        }
        let terminated = i < bytes.len() && bytes[i] == 0;
        let len = i - start;
        if terminated && len >= 2 {
            let slice = &bytes[start..i];
            if let Ok(text) = core::str::from_utf8(slice) {
                let printable = text.chars().all(|c| {
                    c == '\n' || c == '\r' || c == '\t' || (!c.is_control() && c != '\u{007f}')
                });
                if printable {
                    let addr = Address::new(space, base.saturating_add(start as u64));
                    let _added = store.insert_fact(
                        "string_lit",
                        vec![Atom::Addr(addr), Atom::Str(text.to_string())],
                    );
                    cache.insert(addr, text.to_string());
                    *emitted += 1;
                }
            }
        }
        while i < bytes.len() && bytes[i] != 0 {
            i += 1;
        }
    }
}

fn emit_expr_string_refs(
    view: &ProgramView,
    mid: &MidFunc,
    cache: &mut FastMap<Address, String>,
    store: &mut FactStore,
) {
    for block in mid.blocks.values() {
        for &eid in &block.effects {
            let Some(eff) = mid.effects.get(eid.index()) else {
                continue;
            };
            let site = mid
                .origin_addrs
                .get(eid.index())
                .copied()
                .flatten()
                .unwrap_or_else(|| block.origin_range.start_addr());
            eff.for_each_expr(|root| {
                let mut stack = vec![root];
                let mut visited = new_fast_set();
                while let Some(ex_id) = stack.pop() {
                    if !visited.insert(ex_id) {
                        continue;
                    }
                    let Some(expr) = mid.exprs.get(ex_id.index()) else {
                        continue;
                    };
                    let candidate = match expr {
                        PureExpr::GlobalAddr { addr, .. } => Some(*addr),
                        PureExpr::Const { value, bits } if *bits >= 32 => {
                            match u64::try_from(*value) {
                                Ok(off) => Some(Address::new(mid.default_space, off)),
                                Err(_overflow) => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some(addr) = candidate
                        && let Some(text) = lookup_ro_string(view, addr, cache)
                    {
                        let _s = store.insert_fact(
                            "string_lit",
                            vec![Atom::Addr(addr), Atom::Str(text.clone())],
                        );
                        let _r = store.insert_fact(
                            "string_ref",
                            vec![
                                Atom::Addr(mid.entry_addr),
                                Atom::Addr(site),
                                Atom::Addr(addr),
                                Atom::Str(text),
                            ],
                        );
                    }
                    expr.for_each_child(|c| stack.push(c));
                }
            });
        }
    }
}

pub(crate) fn lookup_ro_string(
    view: &ProgramView,
    addr: Address,
    cache: &mut FastMap<Address, String>,
) -> Option<String> {
    if let Some(s) = cache.get(&addr) {
        return Some(s.clone());
    }
    let found = read_ro_c_string(view, addr).or_else(|| read_non_writable_c_string(view, addr))?;
    let truncated: String = found.chars().take(MAX_EMITTED_STR_LEN).collect();
    cache.insert(addr, truncated.clone());
    Some(truncated)
}

/// Fallback reader for merged `READ | EXECUTE` (non-writable) ELF load segments on `aarch64`/`arm`
/// where `.rodata` shares a single `RX` `PT_LOAD` segment with `.text`.
fn read_non_writable_c_string(view: &ProgramView, addr: Address) -> Option<String> {
    let seg = view.segment_at(addr)?;
    if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
        return None;
    }
    let rel = addr.offset.checked_sub(seg.range.start)?;
    if rel >= seg.initialized_len {
        return None;
    }
    let start = match usize::try_from(rel) {
        Ok(i) => i,
        Err(_err) => return None,
    };
    let bytes = seg.bytes.as_ref();
    if start >= bytes.len() {
        return None;
    }
    let limit = (bytes.len() - start).min(MAX_EMITTED_STR_LEN);
    let slice = &bytes[start..start + limit];
    let nul_pos = slice.iter().position(|&b| b == 0)?;
    if nul_pos == 0 {
        return None;
    }
    let text = match core::str::from_utf8(&slice[..nul_pos]) {
        Ok(s) => s,
        Err(_err) => return None,
    };
    let printable = text
        .chars()
        .all(|c| c == '\n' || c == '\r' || c == '\t' || (!c.is_control() && c != '\u{007f}'));
    if !printable {
        return None;
    }
    Some(text.to_string())
}
