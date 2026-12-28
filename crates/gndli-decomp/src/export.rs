//! Deterministic compilable ISO C11 translation-unit & header exporter with evidence-backed
//! F0 symbol accounting (for L0/L1/L2 recompilation gates).

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, FuncId, Function, Perms, ProgramView, ProvenanceKind, SymbolKind, TypeDef,
};
use serde::{Deserialize, Serialize};

use crate::ast::{
    AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar, sanitize_c_ident,
};
use crate::error::DecompError;
use crate::export_rodata::{is_mapping_symbol, is_mapping_symbol_name, materialize_rodata};
pub use crate::export_types::{emit_types_topo, format_store_type, type_id_to_ast};
use crate::print_c::{PrintCConfig, emit_c_func, format_c_signature, prefixed_name};

/// Known compiler-runtime / CRT startup function names that are exempt from F0 export.
const COMPILER_RUNTIME_NAMES: &[&str] = &[
    "_start",
    "_init",
    "_fini",
    "__libc_start_main",
    "__libc_csu_init",
    "__libc_csu_fini",
    "register_tm_clones",
    "deregister_tm_clones",
    "__do_global_dtors_aux",
    "frame_dummy",
    "call_weak_fn",
    "_dl_relocate_static_pie",
    "__gmon_start__",
    "__stack_chk_fail",
    "__cxa_finalize",
    "__cxa_atexit",
    "atexit",
    "_Exit",
    "__aeabi_unwind_cpp_pr0",
    "__aeabi_unwind_cpp_pr1",
    "__aeabi_uidiv",
    "__aeabi_uidivmod",
    "__aeabi_idiv",
    "__aeabi_idivmod",
    "__aeabi_idiv0",
    "__aeabi_ldiv0",
    "__udivsi3",
    "__divsi3",
    "__umodsi3",
    "__modsi3",
    "__x86_return_thunk",
];

/// Policy controlling how statically linked CRT/libc function bodies are handled during
/// decompilation and translation-unit export.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum StaticStdlibMode {
    /// Emit all functions verbatim (default; preserves full self-contained recompilation).
    #[default]
    Keep,
    /// Skip emitting known CRT/libc bodies as [`ExemptionKind::LibraryFid`] and leave callers
    /// referencing their `extern` declarations.
    Extern,
    /// Same body omission as [`Self::Extern`], signalling idiomatic stdlib prototypes at call sites.
    Idiomatic,
}

/// Evidence-backed reason why a `ProgramDb` function was exempted from C11 export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExemptionKind {
    /// Forwarding thunk or PLT stub (`Function::is_thunk`).
    Thunk,
    /// Imported external symbol (`SymbolKind::Import` or unmapped entry).
    External,
    /// Matched to a known runtime/library function via FID (`ProvenanceKind::SignatureMatch`).
    LibraryFid,
    /// Unreachable / zero-size dead routine with no entry code.
    DeadCode,
    /// Entry lies inside non-executable data segment.
    DataInCode,
    /// Standard CRT / compiler runtime entry or trampoline.
    CompilerRuntime,
}

/// F0 accounting status for a single [`FuncId`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum F0Status {
    /// Function emitted into the exported C11 translation unit under `symbol`.
    Exported {
        /// Emitted C symbol name (including optional prefix).
        symbol: String,
    },
    /// Function omitted with an evidence-backed [`ExemptionKind`] derived from `ProgramView`.
    Exempt {
        /// Classification category.
        kind: ExemptionKind,
        /// Short machine-derived justification citing `ProgramView` facts.
        evidence: String,
    },
}

/// Single entry inside [`F0Accounting`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct F0Entry {
    /// Originating `ProgramDb` function ID.
    pub func_id: FuncId,
    /// Original `ProgramDb` function name.
    pub name: String,
    /// Function entry address.
    pub entry: Address,
    /// Exported or exempt status.
    pub status: F0Status,
}

/// Complete F0 accounting table mapping every `ProgramDb` function to `Exported` or `Exempt`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct F0Accounting {
    /// Entries keyed deterministically by [`FuncId`].
    pub entries: BTreeMap<FuncId, F0Entry>,
}

impl F0Accounting {
    /// Count of functions marked [`F0Status::Exported`].
    #[must_use]
    pub fn exported_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.status, F0Status::Exported { .. }))
            .count()
    }

    /// Count of functions marked [`F0Status::Exempt`].
    #[must_use]
    pub fn exempt_count(&self) -> usize {
        self.entries.len().saturating_sub(self.exported_count())
    }
}

/// Options controlling [`export_tu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportConfig {
    /// Optional prefix prepended to emitted function definitions (e.g. `"gndli_"` to avoid
    /// libc collisions during L1 link harnesses).
    pub fn_prefix: Option<String>,
    /// Include guard macro name for the generated header (default `"GNDLI_EXPORT_H"`).
    pub header_guard: String,
    /// Header filename included by the `.c` translation unit (default `"gndli_export.h"`).
    pub header_name: String,
    /// Whether the `.c` file should `#include` `header_name` instead of inlining header content.
    pub standalone_source: bool,
    /// Emit `(void)param;` lines to stay clean under `-Wunused-parameter -Werror`.
    pub silence_unused_params: bool,
    /// Emit `extern` global data declarations for named `SymbolKind::Data` symbols.
    pub emit_globals: bool,
    /// Policy for omitting known statically linked CRT/libc bodies (default [`StaticStdlibMode::Keep`]).
    #[serde(default)]
    pub static_stdlib_mode: StaticStdlibMode,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            fn_prefix: Some("gndli_".to_string()),
            header_guard: "GNDLI_EXPORT_H".to_string(),
            header_name: "gndli_export.h".to_string(),
            standalone_source: true,
            silence_unused_params: true,
            emit_globals: true,
            static_stdlib_mode: StaticStdlibMode::Keep,
        }
    }
}

/// Complete deterministic output of [`export_tu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTu {
    /// Compilable ISO C11 header content (`.h`).
    pub header: String,
    /// Compilable ISO C11 translation unit content (`.c`).
    pub source: String,
    /// Complete F0 accounting mapping every `ProgramDb` function.
    pub accounting: F0Accounting,
}

pub(crate) fn is_known_static_stdlib_name(raw_name: &str) -> bool {
    let base = raw_name.split('@').next().unwrap_or(raw_name);
    if base.is_empty() || base == "main" {
        return false;
    }
    COMPILER_RUNTIME_NAMES.contains(&base) || crate::calls_fmt::is_builtin_libc_name(base)
}

/// Classify whether a `ProgramDb` [`Function`] qualifies for an evidence-backed F0 exemption.
#[must_use]
pub fn classify_exemption(func: &Function, view: &ProgramView) -> Option<(ExemptionKind, String)> {
    if func.is_thunk {
        return Some((
            ExemptionKind::Thunk,
            "ProgramDb Function::is_thunk".to_string(),
        ));
    }
    if func.provenance.kind == ProvenanceKind::SignatureMatch {
        return Some((
            ExemptionKind::LibraryFid,
            format!(
                "ProvenanceKind::SignatureMatch ({})",
                func.provenance.source_note
            ),
        ));
    }
    let syms = view.symbols_at(func.entry);
    if syms.iter().any(|s| s.kind == SymbolKind::Import) {
        return Some((
            ExemptionKind::External,
            "SymbolKind::Import at entry address".to_string(),
        ));
    }
    if is_mapping_symbol_name(&func.name) {
        return Some((
            ExemptionKind::DataInCode,
            format!("ELF mapping symbol `{}`", func.name),
        ));
    }
    let base_name = func.name.split('@').next().unwrap_or(&func.name);
    if COMPILER_RUNTIME_NAMES.contains(&base_name)
        || crate::stdlib_archive::classify_crt_boilerplate(base_name).is_some()
    {
        return Some((
            ExemptionKind::CompilerRuntime,
            format!("compiler/CRT runtime symbol `{base_name}`"),
        ));
    }
    match view.segment_at(func.entry) {
        None => Some((
            ExemptionKind::External,
            format!("entry {} is unmapped", func.entry),
        )),
        Some(seg) if !seg.perms.contains(Perms::EXECUTE) => Some((
            ExemptionKind::DataInCode,
            format!(
                "entry {} lies in non-executable segment `{}` ({})",
                func.entry, seg.name, seg.perms
            ),
        )),
        Some(_) => None,
    }
}

/// Export a set of decompiled [`AstFunc`]s together with `view`'s types, globals, forward
/// prototypes, and [`F0Accounting`] as byte-identical ISO C11 header + source.
pub fn export_tu(
    view: &ProgramView,
    funcs: &[AstFunc],
    config: &ExportConfig,
) -> Result<ExportedTu, DecompError> {
    let prefix = config.fn_prefix.as_deref();

    // Sort exported functions deterministically by entry address then name (omitting known
    // statically linked CRT/libc bodies when `static_stdlib_mode != Keep`).
    let mut sorted_funcs: Vec<&AstFunc> = funcs
        .iter()
        .filter(|f| {
            config.static_stdlib_mode == StaticStdlibMode::Keep
                || !is_known_static_stdlib_name(&f.original_name)
        })
        .collect();
    sorted_funcs.sort_by(|a, b| a.entry.cmp(&b.entry).then_with(|| a.name.cmp(&b.name)));

    // Map original function name -> unique emitted symbol name.
    let mut emitted_names: BTreeMap<Address, String> = BTreeMap::new();
    let mut used_syms: BTreeSet<String> = BTreeSet::new();
    let mut rename_map: BTreeMap<String, String> = BTreeMap::new();
    for f in &sorted_funcs {
        let base = sanitize_c_ident(&f.name, &format!("sub_{:x}", f.entry.offset));
        let mut sym = prefixed_name(&base, prefix);
        if !used_syms.insert(sym.clone()) {
            let mut idx = 2u32;
            loop {
                let candidate = format!("{sym}_{idx}");
                if used_syms.insert(candidate.clone()) {
                    sym = candidate;
                    break;
                }
                idx += 1;
            }
        }
        emitted_names.insert(f.entry, sym.clone());
        rename_map.insert(f.name.clone(), sym);
    }

    // Build shared header declarations (types + globals + prototypes).
    let mut decls = String::with_capacity(2_048);
    decls.push_str("#include <stdint.h>\n");
    decls.push_str("#include <stdbool.h>\n");
    decls.push_str("#include <stddef.h>\n");
    decls.push_str(crate::print_c_fmt::UNALIGNED_TYPEDEFS_C);
    decls.push('\n');

    let type_section = emit_types_topo(view.types())?;
    if !type_section.is_empty() {
        decls.push_str("/* Types */\n");
        decls.push_str(&type_section);
        decls.push('\n');
    }

    // Clone functions in deterministic order and rewrite referenced `.rodata` / relocated data spans.
    let mut prepared_funcs: Vec<AstFunc> = sorted_funcs.iter().map(|f| (*f).clone()).collect();
    let (rodata_section, reloc_ext_syms) =
        materialize_rodata(view, &emitted_names, &mut prepared_funcs);
    crate::export_ptr32::widen_32bit_ptr_locals(view, &mut prepared_funcs);
    let stack_args_section =
        crate::export_stack_args::instrument_stack_args(view, &emitted_names, &mut prepared_funcs);
    let prepared_refs: Vec<&AstFunc> = prepared_funcs.iter().collect();

    if config.emit_globals {
        let mut referenced_globals = BTreeSet::new();
        for f in &prepared_funcs {
            collect_referenced_globals_stmts(&f.body, &mut referenced_globals, 0);
        }
        let globals_section = emit_global_decls(view, &used_syms, &referenced_globals);
        if !globals_section.is_empty() {
            decls.push_str("/* Globals */\n");
            decls.push_str(&globals_section);
            decls.push('\n');
        }
    }

    // Emit forward prototypes for all exported functions.
    if !prepared_funcs.is_empty() {
        decls.push_str("/* Exported function prototypes */\n");
        for f in &prepared_funcs {
            let sym = &emitted_names[&f.entry];
            let sig = format_c_signature(&f.ret_ty, sym, &f.params, f.variadic);
            let _ok = writeln!(decls, "{sig};");
        }
        decls.push('\n');
    }

    // Collect external callee prototypes referenced by exported function bodies (including
    // `&ext_fn` from rewritten GOT loads and relocated function-pointer tables).
    let (ext_protos, ext_param_tys) = collect_external_prototypes(
        view,
        &prepared_refs,
        &used_syms,
        &rename_map,
        &reloc_ext_syms,
    );
    if !ext_protos.is_empty() {
        decls.push_str("/* External callee prototypes */\n");
        for proto in ext_protos {
            let iname = proto
                .split('(')
                .next()
                .and_then(|h| h.split_whitespace().last())
                .unwrap_or("")
                .trim_start_matches('*');
            if let Some(def) = crate::stdlib_archive::format_c_compiler_rt_shim(iname) {
                let _ok = writeln!(decls, "{def}");
            } else if proto.contains("intrinsic_") {
                if let Some(def) = crate::lower_float::c_simd_intrinsic_def(iname) {
                    let _ok = writeln!(decls, "{def}");
                } else if proto.starts_with("void ") {
                    let _ok = writeln!(decls, "static inline {proto} {{}}");
                } else {
                    let _ok = writeln!(decls, "static inline {proto} {{ return 0; }}");
                }
            } else {
                let _ok = writeln!(decls, "extern {proto};");
            }
        }
        decls.push('\n');
    }

    let guard = sanitize_c_ident(&config.header_guard, "GNDLI_EXPORT_H");
    let mut header = String::with_capacity(decls.len() + 128);
    header.push_str("/* Generated deterministically by gndli-decomp. Do not edit. */\n");
    let _ok = writeln!(header, "#ifndef {guard}");
    let _ok = writeln!(header, "#define {guard}\n");
    header.push_str(&decls);
    let _ok = writeln!(header, "#endif /* {guard} */");

    let mut source =
        String::with_capacity(decls.len() + rodata_section.len() + prepared_funcs.len() * 256);
    source.push_str("/* Generated deterministically by gndli-decomp. Do not edit. */\n");
    if config.standalone_source {
        source.push_str(&decls);
    } else {
        let _ok = writeln!(source, "#include \"{}\"\n", config.header_name);
    }
    if !rodata_section.is_empty() {
        source.push_str("/* Read-only data */\n");
        source.push_str(&rodata_section);
        source.push('\n');
    }

    let print_cfg = PrintCConfig {
        fn_prefix: None,
        is_static: false,
        silence_unused_params: config.silence_unused_params,
        unaligned_mem_access: true,
    };
    let mut funcs_body = String::with_capacity(prepared_funcs.len() * 256);
    for mut cloned in prepared_funcs {
        let sym = &emitted_names[&cloned.entry];
        cloned.name = sym.clone();
        rewrite_internal_calls(
            &mut cloned.body,
            &emitted_names,
            &rename_map,
            &ext_param_tys,
            0,
        );
        let (code, _smap) = emit_c_func(&cloned, &print_cfg);
        funcs_body.push_str(&code);
        funcs_body.push('\n');
    }
    let helpers = crate::lower_float::emit_used_bitcast_helpers(&funcs_body);
    if !helpers.is_empty() {
        source.push_str("/* IEEE-754 bitcast helpers */\n");
        source.push_str(&helpers);
        source.push('\n');
    }
    if !stack_args_section.is_empty() {
        source.push_str("/* Caller stack-argument forwarding */\n");
        source.push_str(&stack_args_section);
        source.push('\n');
    }
    source.push_str(&funcs_body);

    // Build complete F0 accounting over every function in `ProgramView`.
    let mut accounting = F0Accounting::default();
    for db_func in view.functions() {
        let status = if let Some(sym) = emitted_names.get(&db_func.entry) {
            F0Status::Exported {
                symbol: sym.clone(),
            }
        } else if config.static_stdlib_mode != StaticStdlibMode::Keep
            && is_known_static_stdlib_name(&db_func.name)
        {
            F0Status::Exempt {
                kind: ExemptionKind::LibraryFid,
                evidence: format!(
                    "StaticStdlibMode::{:?} omitted known CRT/libc symbol `{}`",
                    config.static_stdlib_mode, db_func.name
                ),
            }
        } else if let Some((kind, evidence)) = classify_exemption(db_func, view) {
            F0Status::Exempt { kind, evidence }
        } else {
            F0Status::Exempt {
                kind: ExemptionKind::DeadCode,
                evidence: "function not included in exported slice".to_string(),
            }
        };
        accounting.entries.insert(
            db_func.id,
            F0Entry {
                func_id: db_func.id,
                name: db_func.name.clone(),
                entry: db_func.entry,
                status,
            },
        );
    }

    Ok(ExportedTu {
        header,
        source,
        accounting,
    })
}

fn emit_global_decls(
    view: &ProgramView,
    reserved_syms: &BTreeSet<String>,
    referenced_globals: &BTreeSet<String>,
) -> String {
    let mut out = String::new();
    let mut emitted = BTreeSet::new();
    for sym in view.symbols() {
        if (!matches!(sym.kind, SymbolKind::Data | SymbolKind::Import)
            && !crate::calls_fmt::is_libc_data_global(&sym.name))
            || sym.name.is_empty()
            || sym.name.starts_with('.')
            || is_mapping_symbol(sym)
        {
            continue;
        }
        let base_name = sym.name.split('@').next().unwrap_or(&sym.name);
        if sym.kind == SymbolKind::Import && !crate::calls_fmt::is_libc_data_global(base_name) {
            continue;
        }
        let clean = sanitize_c_ident(base_name, &format!("g_{:x}", sym.addr.offset));
        if !referenced_globals.contains(&clean) || is_crt_global(&clean) {
            continue;
        }
        if reserved_syms.contains(&clean) || !emitted.insert(clean.clone()) {
            continue;
        }
        let size = sym.size.max(1);
        let decl = if matches!(clean.as_str(), "stdout" | "stderr" | "stdin" | "optarg") {
            format!("void *{clean}")
        } else if matches!(clean.as_str(), "environ" | "__environ") {
            format!("char **{clean}")
        } else if let Some(tid) = sym.ty {
            let ast_ty = type_id_to_ast(view.types(), tid);
            if ast_ty == AstType::Void {
                format!("uint8_t {clean}[{size}]")
            } else {
                crate::print_c::format_c_decl(&ast_ty, &clean)
            }
        } else {
            match size {
                1 => format!("uint8_t {clean}"),
                2 => format!("uint16_t {clean}"),
                4 => format!("uint32_t {clean}"),
                8 => format!("uint64_t {clean}"),
                n => format!("uint8_t {clean}[{n}]"),
            }
        };
        let _ok = writeln!(out, "extern {decl};");
    }
    out
}

type ExtParamMap = BTreeMap<String, Vec<AstType>>;

pub(crate) fn collect_external_prototypes_raw(
    view: &ProgramView,
    funcs: &[&AstFunc],
    exported_syms: &BTreeSet<String>,
    rename_map: &BTreeMap<String, String>,
    extra_syms: &BTreeSet<String>,
) -> BTreeMap<String, (AstType, Vec<AstType>, bool)> {
    let mut calls: BTreeMap<String, (AstType, Vec<AstType>, bool)> = BTreeMap::new();
    for f in funcs {
        collect_calls_in_stmts(&f.body, &mut calls, exported_syms, rename_map, view, 0);
    }
    let abi = crate::calls::AbiInfo::builtin_for_view(view);
    let abi_bits = abi.ptr_bits;
    for raw in extra_syms {
        let clean = sanitize_c_ident(raw, "ext_fn");
        if exported_syms.contains(&clean) || calls.contains_key(&clean) {
            continue;
        }
        let proto = crate::calls::resolve_known_proto(view, None, &clean, &abi)
            .map(|p| {
                (
                    p.ret_ty,
                    p.params.into_iter().map(|v| v.ty).collect(),
                    p.variadic,
                )
            })
            .unwrap_or_else(|| (AstType::uint(abi_bits), Vec::new(), false));
        calls.insert(clean, proto);
    }
    calls
}

fn collect_external_prototypes(
    view: &ProgramView,
    funcs: &[&AstFunc],
    exported_syms: &BTreeSet<String>,
    rename_map: &BTreeMap<String, String>,
    extra_syms: &BTreeSet<String>,
) -> (Vec<String>, ExtParamMap) {
    let calls = collect_external_prototypes_raw(view, funcs, exported_syms, rename_map, extra_syms);
    let mut param_map = BTreeMap::new();
    let protos = calls
        .into_iter()
        .map(|(name, (ret, args, variadic))| {
            param_map.insert(name.clone(), args.clone());
            let params: Vec<AstVar> = args
                .into_iter()
                .enumerate()
                .map(|(i, ty)| AstVar {
                    name: format!("a{}", i + 1),
                    ty,
                    type_id: None,
                    stack_offset: None,
                })
                .collect();
            format_c_signature(&ret, &name, &params, variadic)
        })
        .collect();
    (protos, param_map)
}

fn collect_calls_in_stmts(
    stmts: &[AstStmt],
    out: &mut BTreeMap<String, (AstType, Vec<AstType>, bool)>,
    exported_syms: &BTreeSet<String>,
    rename_map: &BTreeMap<String, String>,
    view: &ProgramView,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                collect_calls_in_expr(e, out, exported_syms, rename_map, view);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                collect_calls_in_expr(lhs, out, exported_syms, rename_map, view);
                collect_calls_in_expr(rhs, out, exported_syms, rename_map, view);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                collect_calls_in_expr(e, out, exported_syms, rename_map, view);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_calls_in_expr(cond, out, exported_syms, rename_map, view);
                collect_calls_in_stmts(then_body, out, exported_syms, rename_map, view, depth + 1);
                if let Some(eb) = else_body {
                    collect_calls_in_stmts(eb, out, exported_syms, rename_map, view, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_calls_in_expr(cond, out, exported_syms, rename_map, view);
                collect_calls_in_stmts(body, out, exported_syms, rename_map, view, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_calls_in_stmts(
                        core::slice::from_ref(i),
                        out,
                        exported_syms,
                        rename_map,
                        view,
                        depth + 1,
                    );
                }
                if let Some(c) = cond {
                    collect_calls_in_expr(c, out, exported_syms, rename_map, view);
                }
                if let Some(st) = step {
                    collect_calls_in_stmts(
                        core::slice::from_ref(st),
                        out,
                        exported_syms,
                        rename_map,
                        view,
                        depth + 1,
                    );
                }
                collect_calls_in_stmts(body, out, exported_syms, rename_map, view, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_calls_in_expr(selector, out, exported_syms, rename_map, view);
                for arm in arms {
                    collect_calls_in_stmts(
                        &arm.body,
                        out,
                        exported_syms,
                        rename_map,
                        view,
                        depth + 1,
                    );
                }
                if let Some(d) = default {
                    collect_calls_in_stmts(d, out, exported_syms, rename_map, view, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => {
                collect_calls_in_stmts(inner, out, exported_syms, rename_map, view, depth + 1);
            }
            _ => {}
        }
    }
}

fn collect_calls_in_expr(
    root: &AstExpr,
    out: &mut BTreeMap<String, (AstType, Vec<AstType>, bool)>,
    exported_syms: &BTreeSet<String>,
    rename_map: &BTreeMap<String, String>,
    view: &ProgramView,
) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Call {
                callee,
                args,
                target_addr,
            } => {
                if let AstExprKind::Global { name, .. } = &callee.kind {
                    if name.starts_with("__builtin_")
                        || crate::lower_float::is_bitcast_helper(name)
                        || crate::export_stack_args::is_stack_arg_helper(name)
                        || is_mapping_symbol_name(name)
                    {
                        stack.extend(args.iter());
                        continue;
                    }
                    let mapped = rename_map.get(name).unwrap_or(name);
                    if !exported_syms.contains(mapped) {
                        let clean = sanitize_c_ident(mapped, "ext_fn");
                        if !exported_syms.contains(&clean) {
                            if let Some(existing) = out.get_mut(&clean) {
                                // If two call sites to an unknown external callee disagree on
                                // arity (e.g. ARM helper stubs), widen the declaration to
                                // accept the common prefix variadically (or K&R unprototyped
                                // when min arity is 0, which is valid ISO C11).
                                if !existing.2 && args.len() != existing.1.len() {
                                    let min_len = args.len().min(existing.1.len());
                                    existing.1.truncate(min_len);
                                    existing.2 = true;
                                }
                            } else {
                                let abi = crate::calls::AbiInfo::builtin_for_view(view);
                                let proto = lookup_db_proto(view, *target_addr, &clean)
                                    .or_else(|| {
                                        crate::calls::resolve_known_proto(
                                            view,
                                            *target_addr,
                                            &clean,
                                            &abi,
                                        )
                                        .map(|p| {
                                            (
                                                p.ret_ty,
                                                p.params.into_iter().map(|v| v.ty).collect(),
                                                p.variadic,
                                            )
                                        })
                                    })
                                    .unwrap_or_else(|| {
                                        let variadic =
                                            crate::calls::variadic_fmt_arg_index(&clean).is_some();
                                        let arg_tys = if variadic {
                                            let idx = crate::calls::variadic_fmt_arg_index(&clean)
                                                .unwrap_or(0);
                                            let mut v = Vec::new();
                                            for i in 0..idx {
                                                v.push(args.get(i).map_or_else(
                                                    || AstType::ptr(AstType::Void),
                                                    |a| a.ty.clone(),
                                                ));
                                            }
                                            v.push(AstType::c_str());
                                            v
                                        } else {
                                            args.iter().map(|a| a.ty.clone()).collect()
                                        };
                                        (e.ty.clone(), arg_tys, variadic)
                                    });
                                out.insert(clean, proto);
                            }
                        }
                    }
                }
                stack.extend(args.iter());
            }
            AstExprKind::Unary { op, arg } => {
                if *op == crate::ast::AstUnaryOp::AddrOf
                    && let AstExprKind::Global { name, addr } = &arg.kind
                    && view.relocations().any(|r| {
                        r.addr == *addr
                            && r.target_symbol.is_some_and(|sid| {
                                view.symbol(sid)
                                    .is_none_or(|sym| sym.kind != SymbolKind::Data)
                            })
                    })
                {
                    let mapped = rename_map.get(name).unwrap_or(name);
                    let base_name = mapped.split('@').next().unwrap_or(mapped);
                    let clean = sanitize_c_ident(base_name, "ext_fn");
                    if !exported_syms.contains(&clean)
                        && !crate::calls_fmt::is_libc_data_global(&clean)
                        && !out.contains_key(&clean)
                    {
                        let abi = crate::calls::AbiInfo::builtin_for_view(view);
                        let abi_bits = abi.ptr_bits;
                        let proto = crate::calls::resolve_known_proto(view, None, &clean, &abi)
                            .map(|p| {
                                (
                                    p.ret_ty,
                                    p.params.into_iter().map(|v| v.ty).collect(),
                                    p.variadic,
                                )
                            })
                            .unwrap_or_else(|| (AstType::uint(abi_bits), Vec::new(), false));
                        out.insert(clean, proto);
                    }
                }
                stack.push(arg);
            }
            AstExprKind::Cast { expr: arg, .. } | AstExprKind::Member { base: arg, .. } => {
                stack.push(arg);
            }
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
            _ => {}
        }
    }
}

fn lookup_db_proto(
    view: &ProgramView,
    target_addr: Option<Address>,
    name: &str,
) -> Option<(AstType, Vec<AstType>, bool)> {
    let func = target_addr
        .and_then(|a| view.function_at(a))
        .or_else(|| view.function_by_name(name))?;
    let sig_id = func.signature?;
    let TypeDef::FuncProto {
        ret,
        params,
        variadic,
        ..
    } = view.get_type(sig_id)?
    else {
        return None;
    };
    if crate::calls_fmt::is_by_val_aggregate(view.types(), *ret)
        || params
            .iter()
            .any(|p| crate::calls_fmt::is_by_val_aggregate(view.types(), p.ty))
    {
        return None;
    }
    let ret_ty = type_id_to_ast(view.types(), *ret);
    let arg_tys = params
        .iter()
        .map(|p| type_id_to_ast(view.types(), p.ty))
        .collect();
    Some((ret_ty, arg_tys, *variadic))
}

pub(crate) fn rewrite_internal_calls(
    stmts: &mut [AstStmt],
    by_addr: &BTreeMap<Address, String>,
    by_name: &BTreeMap<String, String>,
    ext_params: &BTreeMap<String, Vec<AstType>>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                rewrite_calls_expr(e, by_addr, by_name, ext_params, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_calls_expr(lhs, by_addr, by_name, ext_params, 0);
                rewrite_calls_expr(rhs, by_addr, by_name, ext_params, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                rewrite_calls_expr(e, by_addr, by_name, ext_params, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_calls_expr(cond, by_addr, by_name, ext_params, 0);
                rewrite_internal_calls(then_body, by_addr, by_name, ext_params, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_internal_calls(eb, by_addr, by_name, ext_params, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                rewrite_calls_expr(cond, by_addr, by_name, ext_params, 0);
                rewrite_internal_calls(body, by_addr, by_name, ext_params, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_internal_calls(
                        core::slice::from_mut(i),
                        by_addr,
                        by_name,
                        ext_params,
                        depth + 1,
                    );
                }
                if let Some(c) = cond {
                    rewrite_calls_expr(c, by_addr, by_name, ext_params, 0);
                }
                if let Some(st) = step {
                    rewrite_internal_calls(
                        core::slice::from_mut(st),
                        by_addr,
                        by_name,
                        ext_params,
                        depth + 1,
                    );
                }
                rewrite_internal_calls(body, by_addr, by_name, ext_params, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_calls_expr(selector, by_addr, by_name, ext_params, 0);
                for arm in arms {
                    rewrite_internal_calls(&mut arm.body, by_addr, by_name, ext_params, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_internal_calls(d, by_addr, by_name, ext_params, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => {
                rewrite_internal_calls(inner, by_addr, by_name, ext_params, depth + 1);
            }
            _ => {}
        }
    }
}

fn rewrite_calls_expr(
    expr: &mut AstExpr,
    by_addr: &BTreeMap<Address, String>,
    by_name: &BTreeMap<String, String>,
    ext_params: &BTreeMap<String, Vec<AstType>>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    match &mut expr.kind {
        AstExprKind::Call {
            callee,
            args,
            target_addr,
        } => {
            for a in args.iter_mut() {
                rewrite_calls_expr(a, by_addr, by_name, ext_params, depth + 1);
            }
            if let AstExprKind::Global { name, addr } = &mut callee.kind {
                let lookup_addr = target_addr.unwrap_or(*addr);
                if let Some(new_name) = by_addr.get(&lookup_addr).or_else(|| by_name.get(name)) {
                    *name = new_name.clone();
                } else {
                    *name = sanitize_c_ident(name, "ext_fn");
                    if let Some(ptys) = ext_params.get(name.as_str()) {
                        for (arg, pty) in args.iter_mut().zip(ptys.iter()) {
                            let a_ptr = arg.ty.is_ptr() || matches!(arg.ty, AstType::Array { .. });
                            let p_ptr = pty.is_ptr();
                            if (a_ptr || p_ptr) && arg.ty != *pty {
                                let origin = arg.origin_addr;
                                let prev = arg.clone();
                                *arg = AstExpr::new(
                                    AstExprKind::Cast {
                                        target: pty.clone(),
                                        expr: Box::new(prev),
                                    },
                                    pty.clone(),
                                    origin,
                                );
                            }
                        }
                    }
                }
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => {
            rewrite_calls_expr(arg, by_addr, by_name, ext_params, depth + 1);
        }
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            rewrite_calls_expr(lhs, by_addr, by_name, ext_params, depth + 1);
            rewrite_calls_expr(rhs, by_addr, by_name, ext_params, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_calls_expr(cond, by_addr, by_name, ext_params, depth + 1);
            rewrite_calls_expr(then_expr, by_addr, by_name, ext_params, depth + 1);
            rewrite_calls_expr(else_expr, by_addr, by_name, ext_params, depth + 1);
        }
        _ => {}
    }
}

pub(crate) fn is_crt_global(name: &str) -> bool {
    matches!(
        name,
        "__dso_handle"
            | "__TMC_END__"
            | "__bss_start"
            | "_edata"
            | "_end"
            | "_DYNAMIC"
            | "_GLOBAL_OFFSET_TABLE_"
            | "_IO_stdin_used"
            | "__init_array_start"
            | "__init_array_end"
            | "__fini_array_start"
            | "__fini_array_end"
            | "data_start"
            | "__data_start"
            | "completed_0"
            | "__abi_tag"
    )
}

pub(crate) fn collect_referenced_globals_stmts(
    stmts: &[AstStmt],
    out: &mut BTreeSet<String>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                collect_referenced_globals_expr(e, out);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                collect_referenced_globals_expr(lhs, out);
                collect_referenced_globals_expr(rhs, out);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                collect_referenced_globals_expr(e, out);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_referenced_globals_expr(cond, out);
                collect_referenced_globals_stmts(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_referenced_globals_stmts(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_referenced_globals_expr(cond, out);
                collect_referenced_globals_stmts(body, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_referenced_globals_stmts(core::slice::from_ref(i), out, depth + 1);
                }
                if let Some(c) = cond {
                    collect_referenced_globals_expr(c, out);
                }
                if let Some(st) = step {
                    collect_referenced_globals_stmts(core::slice::from_ref(st), out, depth + 1);
                }
                collect_referenced_globals_stmts(body, out, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_referenced_globals_expr(selector, out);
                for arm in arms {
                    collect_referenced_globals_stmts(&arm.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_referenced_globals_stmts(d, out, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => collect_referenced_globals_stmts(inner, out, depth + 1),
            _ => {}
        }
    }
}

fn collect_referenced_globals_expr(root: &AstExpr, out: &mut BTreeSet<String>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Global { name, .. } => {
                out.insert(sanitize_c_ident(name, "g"));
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
            AstExprKind::Call { args, .. } => {
                // Skip callee global (handled by prototype emitter).
                stack.extend(args.iter());
            }
            _ => {}
        }
    }
}
