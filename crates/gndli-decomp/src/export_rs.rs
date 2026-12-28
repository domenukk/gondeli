//! Deterministic compilable Rust Edition 2024 translation-unit exporter with evidence-backed
//! F0 symbol accounting (for L0/L1/L2-Rust recompilation gates).

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, ProgramView, SymbolKind, TypeDef, TypeId, TypeStore};
use serde::{Deserialize, Serialize};

use crate::ast::{AstFunc, AstType, sanitize_c_ident};
use crate::error::DecompError;
use crate::export::{
    ExemptionKind, F0Accounting, F0Entry, F0Status, classify_exemption,
    collect_external_prototypes_raw, collect_referenced_globals_stmts, is_crt_global,
    rewrite_internal_calls,
};
use crate::export_rodata::{
    MaterializedSpan, RelocWord, is_mapping_symbol, materialize_rodata_spans,
};
use crate::export_stack_args::instrument_stack_args_rs;
use crate::export_types::type_id_to_ast;
use crate::print_c::prefixed_name;
use crate::print_rs::{PrintRsOptions, emit_rs_func_with_opts, format_rs_type, sanitize_rs_ident};

/// Options controlling [`export_rs_tu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportRsOptions {
    /// Optional prefix prepended to emitted function definitions (default `Some("gndli_")`).
    pub fn_prefix: Option<String>,
    /// Emit a Rust `fn main()` entry wrapper calling the exported `main` function (if present).
    pub emit_main_wrapper: bool,
    /// Emit `extern "C"` declarations for referenced named data globals.
    pub emit_globals: bool,
}

impl Default for ExportRsOptions {
    fn default() -> Self {
        Self {
            fn_prefix: Some("gndli_".to_string()),
            emit_main_wrapper: true,
            emit_globals: true,
        }
    }
}

/// Complete deterministic output of [`export_rs_tu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedRsTu {
    /// Compilable Rust Edition 2024 source code.
    pub source: String,
    /// Complete F0 accounting mapping every `ProgramDb` function.
    pub accounting: F0Accounting,
}

/// Export a set of decompiled [`AstFunc`]s as a byte-identical, standalone Rust Edition 2024 file
/// together with its [`F0Accounting`] table.
pub fn export_rs_tu(
    view: &ProgramView,
    funcs: &[AstFunc],
    opts: &ExportRsOptions,
) -> Result<ExportedRsTu, DecompError> {
    let prefix = opts.fn_prefix.as_deref();
    let mut sorted_funcs: Vec<&AstFunc> = funcs.iter().collect();
    sorted_funcs.sort_by(|a, b| a.entry.cmp(&b.entry).then_with(|| a.name.cmp(&b.name)));

    let mut emitted_names: BTreeMap<Address, String> = BTreeMap::new();
    let mut used_syms: BTreeSet<String> = BTreeSet::new();
    let mut rename_map: BTreeMap<String, String> = BTreeMap::new();
    for f in &sorted_funcs {
        let base = sanitize_c_ident(&f.name, &format!("sub_{:x}", f.entry.offset));
        let mut sym = prefixed_name(&base, prefix);
        if !used_syms.insert(sym.clone()) {
            let mut idx = 2u32;
            loop {
                let cand = format!("{sym}_{idx}");
                if used_syms.insert(cand.clone()) {
                    sym = cand;
                    break;
                }
                idx += 1;
            }
        }
        emitted_names.insert(f.entry, sym.clone());
        rename_map.insert(f.name.clone(), sym);
    }

    let mut prepared_funcs: Vec<AstFunc> = sorted_funcs.iter().map(|f| (*f).clone()).collect();
    let (spans, reloc_ext_syms, ptr_bytes, is_le) =
        materialize_rodata_spans(view, &emitted_names, &mut prepared_funcs);
    crate::export_ptr32::widen_32bit_ptr_locals(view, &mut prepared_funcs);
    let stack_args_rs = instrument_stack_args_rs(view, &emitted_names, &mut prepared_funcs);
    let prepared_refs: Vec<&AstFunc> = prepared_funcs.iter().collect();

    let ext_calls = collect_external_prototypes_raw(
        view,
        &prepared_refs,
        &used_syms,
        &rename_map,
        &reloc_ext_syms,
    );
    let ext_param_tys: BTreeMap<String, Vec<AstType>> = ext_calls
        .iter()
        .map(|(k, (_, pt, _))| (k.clone(), pt.clone()))
        .collect();

    let mut out = String::with_capacity(4_096);
    out.push_str("// Generated deterministically by gndli-decomp. Do not edit.\n");
    out.push_str(
        "#![allow(unused_mut, unused_variables, unused_assignments, dead_code, \
         non_snake_case, non_camel_case_types, non_upper_case_globals, \
         unreachable_code, unreachable_patterns, unused_parens, unused_braces, \
         unused_unsafe, improper_ctypes, clippy::all)]\n\n",
    );

    // 1. Emit `#[repr(C)]` types & enum constants in topological order.
    let (type_section, enum_consts) = emit_rs_types(view.types())?;
    if !type_section.is_empty() {
        out.push_str("// Types\n");
        out.push_str(&type_section);
        out.push('\n');
    }

    // 2. Collect materialized data spans and external globals.
    let mut mut_statics = BTreeSet::new();
    let mut const_statics = BTreeSet::new();
    let mut global_tys = BTreeMap::new();
    let mut reloc_inits: Vec<(String, usize, RelocWord)> = Vec::new();
    if !spans.is_empty() {
        out.push_str("// Materialized data segments\n");
        for span in &spans {
            emit_rs_span(
                &mut out,
                span,
                ptr_bytes,
                is_le,
                &mut mut_statics,
                &mut const_statics,
                &mut global_tys,
                &mut reloc_inits,
            );
        }
        out.push('\n');
    }

    let mut ext_globals_rs = String::new();
    if opts.emit_globals {
        let mut referenced = BTreeSet::new();
        for f in &prepared_funcs {
            collect_referenced_globals_stmts(&f.body, &mut referenced, 0);
        }
        let mut emitted_g = BTreeSet::new();
        for sym in view.symbols() {
            let base_name = sym.name.split('@').next().unwrap_or(&sym.name);
            let is_libc_data = crate::calls_fmt::is_libc_data_global(base_name);
            if (!matches!(sym.kind, SymbolKind::Data) && !is_libc_data)
                || sym.name.is_empty()
                || sym.name.starts_with('.')
                || is_mapping_symbol(sym)
            {
                continue;
            }
            let clean = sanitize_c_ident(base_name, &format!("g_{:x}", sym.addr.offset));
            if !referenced.contains(&clean)
                || is_crt_global(&clean)
                || used_syms.contains(&clean)
                || mut_statics.contains(&clean)
                || const_statics.contains(&clean)
                || !emitted_g.insert(clean.clone())
            {
                continue;
            }
            let size = sym.size.max(1);
            let ast_ty = if matches!(clean.as_str(), "stdout" | "stderr" | "stdin" | "optarg") {
                AstType::ptr(AstType::uint(8))
            } else if let Some(tid) = sym.ty {
                let t = type_id_to_ast(view.types(), tid);
                if t == AstType::Void {
                    AstType::Array {
                        elem: Box::new(AstType::uint(8)),
                        len: size,
                    }
                } else {
                    t
                }
            } else {
                match size {
                    1 => AstType::uint(8),
                    2 => AstType::uint(16),
                    4 => AstType::uint(32),
                    8 => AstType::uint(64),
                    n => AstType::Array {
                        elem: Box::new(AstType::uint(8)),
                        len: n,
                    },
                }
            };
            let _ok = writeln!(
                ext_globals_rs,
                "    static mut {}: {};",
                sanitize_rs_ident(&clean),
                format_rs_type(&ast_ty)
            );
            mut_statics.insert(clean.clone());
            global_tys.insert(clean, ast_ty);
        }
    }

    // 3. Emit Edition 2024 `unsafe extern "C"` block.
    if !ext_calls.is_empty() || !ext_globals_rs.is_empty() {
        out.push_str("// External ABI declarations\n");
        out.push_str("unsafe extern \"C\" {\n");
        out.push_str(&ext_globals_rs);
        for (name, (ret_ty, params, variadic)) in &ext_calls {
            if name.starts_with("intrinsic_")
                || crate::stdlib_archive::rs_compiler_rt_shim_body(name).is_some()
            {
                continue;
            }
            let _ok = write!(out, "    fn {}(", sanitize_rs_ident(name));
            for (i, pty) in params.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ok = write!(out, "a{}: {}", i + 1, format_rs_type(pty));
            }
            if *variadic {
                if !params.is_empty() {
                    out.push_str(", ");
                }
                out.push_str("...");
            }
            out.push(')');
            if *ret_ty != AstType::Void {
                let _ok = write!(out, " -> {}", format_rs_type(ret_ty));
            }
            out.push_str(";\n");
        }
        out.push_str("}\n\n");
    }
    for (name, (ret_ty, params, _)) in &ext_calls {
        let rt_body = crate::stdlib_archive::rs_compiler_rt_shim_body(name);
        if !name.starts_with("intrinsic_") && rt_body.is_none() {
            continue;
        }
        let _ok = write!(out, "unsafe fn {}(", sanitize_rs_ident(name));
        for (i, pty) in params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ok = write!(out, "_a{}: {}", i + 1, format_rs_type(pty));
        }
        out.push(')');
        if let Some(body) = rt_body.or_else(|| crate::lower_float::rs_simd_intrinsic_body(name))
            && *ret_ty != AstType::Void
            && params.len() == 2
        {
            let _ok = writeln!(out, " -> {} {body}", format_rs_type(ret_ty));
        } else if *ret_ty == AstType::Void {
            out.push_str(" {}\n");
        } else {
            let _ok = writeln!(
                out,
                " -> {} {{ {} }}",
                format_rs_type(ret_ty),
                crate::print_rs::default_rs_value(ret_ty)
            );
        }
    }

    if !stack_args_rs.is_empty() {
        out.push_str("// Caller stack-argument forwarding\n");
        out.push_str(&stack_args_rs);
        out.push('\n');
    }

    // 4. Build symbol/signature maps for `emit_rs_func_with_opts`.
    let mut fn_syms: BTreeSet<String> = used_syms.clone();
    fn_syms.extend(ext_calls.keys().cloned());
    let mut fn_sigs: BTreeMap<String, (AstType, Vec<AstType>, bool)> = ext_calls;
    for f in &prepared_funcs {
        let sym = &emitted_names[&f.entry];
        fn_sigs.insert(
            sym.clone(),
            (
                f.ret_ty.clone(),
                f.params.iter().map(|p| p.ty.clone()).collect(),
                f.variadic,
            ),
        );
    }

    // 5. Emit all exported functions.
    let mut main_entry: Option<(String, AstFunc)> = None;
    for mut cloned in prepared_funcs {
        let sym = emitted_names[&cloned.entry].clone();
        if cloned.name == "main" {
            main_entry = Some((sym.clone(), cloned.clone()));
        }
        cloned.name = sym.clone();
        rewrite_internal_calls(
            &mut cloned.body,
            &emitted_names,
            &rename_map,
            &ext_param_tys,
            0,
        );
        let p_opts = PrintRsOptions {
            extern_c: true,
            exact_wrapping: true,
            emit_name: Some(sym),
            wrap_unsafe: true,
            mut_statics: mut_statics.clone(),
            const_statics: const_statics.clone(),
            fn_syms: fn_syms.clone(),
            fn_sigs: fn_sigs.clone(),
            global_tys: global_tys.clone(),
            enum_consts: enum_consts.clone(),
            ptr_bits: (ptr_bytes.saturating_mul(8)).min(usize::from(u16::MAX)) as u16,
        };
        let (code, _smap) = emit_rs_func_with_opts(&cloned, &p_opts);
        out.push_str(&code);
        out.push('\n');
    }

    // 6. Emit optional runtime relocation initializer & `fn main()` wrapper.
    if opts.emit_main_wrapper
        && let Some((main_sym, main_fn)) = main_entry
        && main_sym != "main"
    {
        out.push_str("fn main() {\n");
        if !reloc_inits.is_empty() {
            out.push_str("    unsafe {\n");
            for (arr, widx, rw) in &reloc_inits {
                let rhs = match rw {
                    RelocWord::Func(sym) => {
                        format!("{} as *const () as usize", sanitize_rs_ident(sym))
                    }
                    RelocWord::SpanOff {
                        span: tgt,
                        offset,
                        is_mut,
                        ..
                    } => {
                        let raw = if *is_mut { "&raw mut" } else { "&raw const" };
                        format!("({raw} {tgt}).cast::<u8>().wrapping_add({offset}usize) as usize")
                    }
                    RelocWord::Zero => "0usize".to_string(),
                };
                let _ok = writeln!(
                    out,
                    "        (&raw mut {arr}).cast::<usize>().add({widx}).write({rhs});"
                );
            }
            out.push_str("    }\n");
        }
        let call = match main_fn.params.len() {
            0 => format!("{main_sym}()"),
            1 => format!("{main_sym}(0)"),
            _ => format!("{main_sym}(0, core::ptr::null_mut())"),
        };
        if main_fn.ret_ty == AstType::Void {
            let _ok = writeln!(out, "    {call};");
        } else {
            let _ok = writeln!(out, "    std::process::exit({call} as i32);");
        }
        out.push_str("}\n");
    }

    // 7. Build complete F0 accounting over every function in `ProgramView`.
    let mut accounting = F0Accounting::default();
    for db_func in view.functions() {
        let status = if let Some(sym) = emitted_names.get(&db_func.entry) {
            F0Status::Exported {
                symbol: sym.clone(),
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

    Ok(ExportedRsTu {
        source: out,
        accounting,
    })
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal formatter populating static tracking maps
fn emit_rs_span(
    out: &mut String,
    span: &MaterializedSpan,
    ptr_bytes: usize,
    is_le: bool,
    mut_statics: &mut BTreeSet<String>,
    const_statics: &mut BTreeSet<String>,
    global_tys: &mut BTreeMap<String, AstType>,
    reloc_inits: &mut Vec<(String, usize, RelocWord)>,
) {
    let mut_needed = span.writable || span.word_relocs;
    let kw = if mut_needed { "static mut" } else { "static" };
    if mut_needed {
        mut_statics.insert(span.name.clone());
    } else {
        const_statics.insert(span.name.clone());
    }
    if span.word_relocs {
        let word_count = span.bytes.len().div_ceil(ptr_bytes);
        global_tys.insert(
            span.name.clone(),
            AstType::Array {
                elem: Box::new(AstType::uint(64)),
                len: word_count as u64,
            },
        );
        let _ok = writeln!(out, "{kw} {}: [usize; {word_count}] = [", span.name);
        for w in 0..word_count {
            let item = match span.relocs.get(&w) {
                Some(RelocWord::Zero) => "0usize".to_string(),
                Some(rw) => {
                    reloc_inits.push((span.name.clone(), w, rw.clone()));
                    "0usize".to_string()
                }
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
                    format!("0x{raw:x}usize")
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
        out.push_str("];\n");
        return;
    }
    global_tys.insert(
        span.name.clone(),
        AstType::Array {
            elem: Box::new(AstType::uint(8)),
            len: span.bytes.len() as u64,
        },
    );
    let _ok = writeln!(out, "{kw} {}: [u8; {}] = [", span.name, span.bytes.len());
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
    out.push_str("];\n");
}

fn emit_rs_types(store: &TypeStore) -> Result<(String, BTreeSet<String>), DecompError> {
    let mut tag_names: BTreeMap<TypeId, (&'static str, String)> = BTreeMap::new();
    let mut used = BTreeSet::new();
    for (id, def) in store.iter() {
        let (kind, raw) = match def {
            TypeDef::Struct { name, .. } => ("struct", name.as_str()),
            TypeDef::Union { name, .. } => ("union", name.as_str()),
            TypeDef::Enum { name, .. } => ("enum", name.as_str()),
            TypeDef::Opaque { name } => ("opaque", name.as_str()),
            _ => continue,
        };
        if kind == "enum" {
            let fallback = format!("gndli_enum_{}", id.0);
            let mut clean = sanitize_rs_ident(if raw.is_empty() { &fallback } else { raw });
            if !used.insert(clean.clone()) {
                clean = format!("{clean}_{}", id.0);
                used.insert(clean.clone());
            }
            tag_names.insert(id, (kind, clean));
            continue;
        }
        let fallback = format!("gndli_{kind}_{}", id.0);
        let mut clean = sanitize_rs_ident(if raw.is_empty() { &fallback } else { raw });
        if !used.insert(clean.clone()) {
            clean = format!("{clean}_{}", id.0);
            used.insert(clean.clone());
        }
        tag_names.insert(id, (kind, clean));
    }

    let mut out = String::new();
    let mut enum_consts = BTreeSet::new();
    for (id, def) in store.iter() {
        match def {
            TypeDef::Struct { fields, .. } => {
                let (_, name) = &tag_names[&id];
                out.push_str("#[repr(C)]\n#[derive(Clone, Copy)]\n");
                let _ok = writeln!(out, "pub struct {name} {{");
                if fields.is_empty() {
                    out.push_str("    pub _empty: u8,\n");
                } else {
                    let mut used_f = BTreeSet::new();
                    for field in fields {
                        let base = if field.name.is_empty() {
                            format!("field_{:x}", field.offset)
                        } else {
                            sanitize_rs_ident(&field.name)
                        };
                        let mut fname = base.clone();
                        let mut suf = 2u32;
                        while !used_f.insert(fname.clone()) {
                            fname = format!("{base}_{suf}");
                            suf += 1;
                        }
                        let fty = format_rs_store_ty(store, &tag_names, field.ty, 0);
                        let _ok = writeln!(out, "    pub {fname}: {fty},");
                    }
                }
                out.push_str("}\n");
            }
            TypeDef::Union { fields, .. } => {
                let (_, name) = &tag_names[&id];
                out.push_str("#[repr(C)]\n#[derive(Clone, Copy)]\n");
                let _ok = writeln!(out, "pub union {name} {{");
                if fields.is_empty() {
                    out.push_str("    pub _empty: u8,\n");
                } else {
                    let mut used_f = BTreeSet::new();
                    for (idx, field) in fields.iter().enumerate() {
                        let base = if field.name.is_empty() {
                            format!("member_{idx}")
                        } else {
                            sanitize_rs_ident(&field.name)
                        };
                        let mut fname = base.clone();
                        let mut suf = 2u32;
                        while !used_f.insert(fname.clone()) {
                            fname = format!("{base}_{suf}");
                            suf += 1;
                        }
                        let fty = format_rs_store_ty(store, &tag_names, field.ty, 0);
                        let _ok = writeln!(out, "    pub {fname}: {fty},");
                    }
                }
                out.push_str("}\n");
            }
            TypeDef::Opaque { .. } => {
                let (_, name) = &tag_names[&id];
                out.push_str("#[repr(C)]\n#[derive(Clone, Copy)]\n");
                let _ok = writeln!(out, "pub struct {name} {{ pub _opaque: [u8; 0] }}");
            }
            TypeDef::Enum { variants, .. } => {
                let (_, name) = &tag_names[&id];
                let _ok = writeln!(out, "pub type {name} = i32;");
                for (vname, val) in variants {
                    if vname.is_empty() {
                        continue;
                    }
                    let clean = sanitize_rs_ident(vname);
                    if enum_consts.insert(clean.clone()) {
                        let _ok = writeln!(out, "pub const {clean}: i32 = {}i32;", *val as i32);
                    }
                }
            }
            TypeDef::Typedef { name, target } if !name.is_empty() && !name.starts_with('_') => {
                let clean = sanitize_rs_ident(name);
                if !matches!(
                    clean.as_str(),
                    "u8" | "u16"
                        | "u32"
                        | "u64"
                        | "u128"
                        | "i8"
                        | "i16"
                        | "i32"
                        | "i64"
                        | "i128"
                        | "f32"
                        | "f64"
                        | "bool"
                        | "usize"
                        | "isize"
                        | "size_t"
                        | "ptrdiff_t"
                        | "intptr_t"
                        | "uintptr_t"
                ) && used.insert(clean.clone())
                {
                    let rty = format_rs_store_ty(store, &tag_names, *target, 0);
                    let _ok = writeln!(out, "pub type {clean} = {rty};");
                }
            }
            _ => {}
        }
    }
    Ok((out, enum_consts))
}

fn format_rs_store_ty(
    store: &TypeStore,
    tag_names: &BTreeMap<TypeId, (&'static str, String)>,
    id: TypeId,
    depth: usize,
) -> String {
    if depth > 32 {
        return "*mut ()".to_string();
    }
    match store.get(id) {
        None | Some(TypeDef::Void) => "()".to_string(),
        Some(TypeDef::Bool) => "bool".to_string(),
        Some(TypeDef::Int { bits, signed }) => format_rs_type(&AstType::Int {
            bits: (*bits).min(u32::from(u16::MAX)) as u16,
            signed: *signed,
        }),
        Some(TypeDef::Float { bits }) => format_rs_type(&AstType::Float {
            bits: (*bits).min(u32::from(u16::MAX)) as u16,
        }),
        Some(TypeDef::Pointer { pointee, .. }) => {
            format!(
                "*mut {}",
                format_rs_store_ty(store, tag_names, *pointee, depth + 1)
            )
        }
        Some(TypeDef::Array { elem, len }) => {
            let safe_len = (*len).max(1);
            format!(
                "[{}; {safe_len}]",
                format_rs_store_ty(store, tag_names, *elem, depth + 1)
            )
        }
        Some(TypeDef::Struct { .. } | TypeDef::Union { .. } | TypeDef::Opaque { .. }) => tag_names
            .get(&id)
            .map_or_else(|| "u8".to_string(), |(_, n)| n.clone()),
        Some(TypeDef::Enum { .. }) => "i32".to_string(),
        Some(TypeDef::FuncProto { .. }) => "*mut ()".to_string(),
        Some(TypeDef::Typedef { target, .. }) => {
            format_rs_store_ty(store, tag_names, *target, depth + 1)
        }
    }
}
