//! Layer 2 hybrid SAILR structurer, call-graph ABI/prototype recovery, typed pre-emission
//! AST, deterministic ISO C11 / Rust pseudocode emitter, and compilable TU exporter.
//!
//! `gndli-decomp` is strictly deterministic (`BTreeMap`/`BTreeSet` only — 100% byte-identical
//! output across consecutive runs), forbids `unsafe` code, and never depends on Layer 3
//! crates (`gndli-emu`, `gndli-jit`, `gndli-system`).

#![forbid(unsafe_code)]

pub mod ast;
mod ast_bit_simplify;
mod ast_cleanup;
mod ast_flow_bits;
mod ast_loops;
mod ast_masks;
mod ast_polish;
mod ast_readability;
mod ast_simplify;
mod ast_struct_opt;
mod ast_switch;
pub mod calls;
mod calls_fmt;
pub mod deopt;
mod display_align_opt;
mod display_bias_opt;
mod display_c_types;
mod display_cf_opt;
mod display_expr_extra;
mod display_expr_opt;
mod display_idioms;
mod display_pair_opt;
mod display_ptr_opt;
mod display_ptr_retype;
mod display_refine;
mod display_ro;
mod display_rs_types;
mod display_slots;
mod display_spill_narrow;
mod display_spill_opt;
mod display_spill_promote;
mod display_struct_stores;
mod display_syms;
mod display_type_opt;
mod display_w12;
mod display_w12_div;
mod display_w12_ptr;
pub mod error;
pub mod export;
mod export_ptr32;
mod export_ptr32_ext;
mod export_ptr32_got;
mod export_ptr32_ip;
mod export_rodata;
pub mod export_rs;
mod export_stack_args;
mod export_stack_stage;
mod export_types;
mod jump_table;
mod lower_ast;
mod lower_effects;
mod lower_effects_field;
mod lower_expr;
mod lower_expr_bin;
mod lower_fields;
mod lower_float;
mod lower_narrow;
pub mod mirror;
pub mod mirror_ir;
pub mod pipeline;
pub mod print_c;
mod print_c_cast;
mod print_c_fmt;
pub mod print_rs;
mod print_rs_bounds;
mod print_rs_bounds_inv;
mod print_rs_bounds_loop;
mod print_rs_call;
mod print_rs_cast;
mod print_rs_expr;
mod print_rs_idioms;
mod print_rs_prec;
mod print_rs_readable;
mod print_rs_retype;
mod print_rs_w12;
mod print_rs_wrap;
mod rust_cf_polish;
mod rust_cf_rotate;
mod rust_goto_lower;
mod rust_sm_opt;
mod rust_sm_util;
mod rust_stmt_opt;
mod rust_stmt_sink;
pub mod slice;
mod source_map;
pub mod stdlib_archive;
mod strip_goto;
mod strip_goto_const;
mod strip_goto_dup;
mod strip_goto_ext;
mod strip_goto_loops;
mod struct_promote;
mod struct_promote_check;
mod struct_promote_retype;
pub mod structure;
mod structure_rules;
mod structure_util;
pub mod synth_dwarf;
pub mod vtable_promote;
mod vtable_promote_check;
#[cfg(test)]
mod w10_audit_d2_tests;
#[cfg(test)]
mod w10_audit_tests;
#[cfg(test)]
mod w10_reaudit_tests;
#[cfg(test)]
mod w10_soundness_tests;
#[cfg(test)]
mod w12_audit_tests;
#[cfg(test)]
mod w12_rs_tests;
#[cfg(test)]
mod w12_soundness_tests;
#[cfg(test)]
mod w7_soundness_tests;
#[cfg(test)]
mod w9_soundness_tests;

pub use ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstSwitchArm, AstType,
    AstUnaryOp, AstVar, DecompMetrics, PolishConfig, compute_metrics, polish_ast, read_ro_c_string,
    sanitize_c_ident,
};
pub use calls::{
    AbiInfo, RecoveredProto, TrivialKind, classify_trivial_lifted, infer_proto_from_lifted,
    infer_proto_from_mid, is_scanf_family, parse_format_string, recover_variadic_args,
    resolve_known_proto, tarjan_call_graph_wavefront, variadic_fmt_arg_index,
};
pub use deopt::{DeoptCandidate, DeoptConfig, DeoptReport, run_deopt_passes};
pub use error::DecompError;
pub use export::{
    ExemptionKind, ExportConfig, ExportedTu, F0Accounting, F0Entry, F0Status, StaticStdlibMode,
    classify_exemption, emit_types_topo, export_tu, type_id_to_ast,
};
pub use export_rs::{ExportRsOptions, ExportedRsTu, export_rs_tu};
pub use mirror::{
    CfgMirror, CondAtom, CondExpr, JumpTableHint, MirrorNode, MirrorTerm, NodeId, PhiConstHint,
    Region, SwitchArm, VarKey,
};
pub use mirror_ir::{MirroredMidFunc, mirror_mid_func};
pub use pipeline::{
    DecompDiagnostic, DecompileConfig, DecompileOutput, Decompiler, MAX_BAND_B_ITERS,
};
pub use print_c::{
    PrintCConfig, SourceMap, SourceSpan, emit_c_func, escape_c_string, format_c_decl,
    format_c_expr, format_c_int_literal, format_c_signature, format_c_type,
};
pub use print_rs::{PrintRsOptions, emit_rs_func, emit_rs_func_with_opts, format_rs_type};
pub use slice::{
    FuncSlice, SliceBlockDesc, SliceBudget, slice_blocks, slice_function, slice_lifted_function,
    slice_mid_function,
};
pub use structure::{StructuredCfg, StructuringConfig, StructuringStats, structure_cfg};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 2;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-decomp";

/// Direct internal workspace dependencies of `gndli-decomp`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
    gndli_ir::CRATE_NAME,
];

// PUBLIC-SDK: entry point for GDB/IDE debug sidecars (`add-symbol-file`) of decompiled code.
/// Synthesize a debug-only ELF (`.symtab` + DWARF v4 `.debug_line`) mapping `func`'s address
/// range to the lines of `output.c_code` saved as `source_filename`.
///
/// Callers must gate this on `DecompilePolicy::Allowed`, as it exposes decompiler output.
pub fn synth_debug_sidecar(
    output: &DecompileOutput,
    target: synth_dwarf::SynthTarget,
    source_filename: &str,
    func: synth_dwarf::SynthFuncRange<'_>,
) -> Result<Vec<u8>, synth_dwarf::SynthDwarfError> {
    synth_dwarf::synth_dwarf_from_source_map(&output.source_map, target, source_filename, func)
}

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_decomp() {
        assert_eq!(CRATE_NAME, "gndli-decomp");
        assert_eq!(LAYER, 2);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 4);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_sleigh::CRATE_NAME.is_empty());
        assert!(!gndli_lift::CRATE_NAME.is_empty());
        assert!(!gndli_ir::CRATE_NAME.is_empty());
    }
}
