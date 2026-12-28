//! Layer 2 Mid-IR SSA, memory heritage, stack-slot promotion, optimization passes, bounded e-graph
//! simplification, constraint-based type inference, variable coalescing, and CFF unflattening.
//!
//! `gndli-ir` is strictly deterministic (`BTreeMap`/`BTreeSet` and dense `Vec` arenas only),
//! forbids `unsafe` code, and compiles unconditionally on `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]

pub mod cff;
pub mod dom;
pub mod egraph;
pub mod error;
pub mod fmt;
pub mod ir;
mod ir_meta;
mod ir_ops;
pub mod lower;
mod lower_call;
mod lower_ops;
mod lower_util;
pub mod merge;
pub mod opt;
mod opt_analysis;
mod opt_idioms;
mod opt_magic_add;
mod opt_mul_div;
pub mod opt_rules;
pub mod plt;
pub mod simba;
pub mod ssa;
mod ssa_slots;
pub mod stack;
pub mod types;
mod types_ptr;
pub mod verify;

use gndli_core::ProgramView;
use gndli_lift::LiftedFunction;
use gndli_sleigh::{CompiledIsa, CompilerSpec, IsaInfo};

pub use cff::{CffConfig, CffResult, compute_indirect_bps, unflatten_cff};
pub use dom::{DomTree, NaturalLoop, prune_unreachable};
pub use egraph::{EgraphConfig, EgraphResult, run_egraph_pass, simplify_expr_egraph};
pub use error::IrError;
pub use fmt::{
    DEFAULT_MAX_EXPR_DEPTH, FormattedDiagnostic, FormattedEffect, FormattedHighVar,
    FormattedMemPhi, FormattedMidBlock, FormattedMidFunc, FormattedPcodeOp, FormattedPhi,
    FormattedSlot, FormattedTerminator, FormattedValue, IrFormatOptions, format_decoded_inst,
    format_mid_func, format_mid_func_view, format_pcode_opcode, format_pcode_ops,
    format_pcode_ops_view,
};
pub use gndli_core::BlockId;
pub use ir::{
    BinaryOp, CallTarget, CastKind, EffectId, EffectOp, ExprId, HighVar, HighVarId, InferredType,
    IrDiagnostic, IrDiagnosticKind, LoadGuard, MemVer, MidBlock, MidFunc, PhiNode, PureExpr,
    SlotId, SlotInfo, Terminator, TypeLock, UnaryOp, ValueId, ValueInfo, ValueOrigin,
    ValuePlacement, bit_mask, mask_u128, sext_u128,
};
pub use lower::{
    ResolvedSwitch, lower_function, lower_function_with_info, lower_function_with_switches,
};
pub use lower_call::{is_aarch64_byref_agg, is_aarch64_hfa};
pub use lower_util::is_win64_cc_name;
pub use merge::{Liveness, MergeStats, compute_liveness, merge_variables};
pub use opt::{
    KnownBits, OptConfig, OptStats, build_def_expr_map, collect_expr_vals, compute_known_bits,
    eliminate_dead_code, optimize_func,
};
pub use opt_idioms::verify_signed_magic;
pub use plt::{resolve_plt_symbol_name, resolve_plt_symbol_name_with};
pub use simba::{MAX_SIMBA_VARS, SimbaConfig, SimbaResult, run_simba_pass, simplify_expr_simba};
pub use ssa::{construct_ssa, ensure_entry_preheader, promote_slots, rebuild_memory_ssa};
pub use stack::{
    DwarfLocalInfo, StackPromoStats, block_stack_offsets, parse_dwarf_locals, promote_stack_slots,
    promote_stack_slots_with_isa, promote_stack_slots_with_view,
};
pub use types::{
    TypeStats, infer_expr_type, infer_types, inferred_from_type_id, meet_type, specificity_rank,
    validate_no_synthetic_void_ptr_deref,
};
pub use verify::verify_func;

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 2;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-ir";

/// Direct internal workspace dependencies of `gndli-ir`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Lower, optimize, promote stack slots, infer types, coalesce variables, and verify a single
/// [`LiftedFunction`] into a [`MidFunc`].
pub fn build_mid_func(
    lifted: &LiftedFunction,
    isa: &CompiledIsa,
    view: &ProgramView,
    config: &OptConfig,
) -> Result<MidFunc, IrError> {
    let mut func = lower::lower_function_with_info(lifted, isa.info(), isa.compiler_spec(), view)?;
    run_pipeline_with_isa(&mut func, view, Some(isa), config)?;
    Ok(func)
}

/// Variant of [`build_mid_func`] accepting resolved indirect-jump switch descriptors applied
/// before SSA construction so newly discovered switch-case blocks integrate cleanly into SSA.
pub fn build_mid_func_with_switches(
    lifted: &LiftedFunction,
    isa: &CompiledIsa,
    view: &ProgramView,
    switches: &[ResolvedSwitch],
    config: &OptConfig,
) -> Result<MidFunc, IrError> {
    let mut func = lower::lower_function_with_switches(
        lifted,
        isa.info(),
        isa.compiler_spec(),
        view,
        switches,
    )?;
    run_pipeline_with_isa(&mut func, view, Some(isa), config)?;
    Ok(func)
}

/// Variant of [`build_mid_func`] accepting an explicit [`IsaInfo`] and optional [`CompilerSpec`].
pub fn build_mid_func_with_info(
    lifted: &LiftedFunction,
    info: &IsaInfo,
    cspec: Option<&CompilerSpec>,
    view: &ProgramView,
    config: &OptConfig,
) -> Result<MidFunc, IrError> {
    let mut func = lower::lower_function_with_info(lifted, info, cspec, view)?;
    run_pipeline(&mut func, view, config)?;
    Ok(func)
}

/// Execute the configured optimization, stack-promotion, CFF, type-inference, merge, and
/// verification pipeline on an already-lowered SSA [`MidFunc`].
pub fn run_pipeline(
    func: &mut MidFunc,
    view: &ProgramView,
    config: &OptConfig,
) -> Result<(), IrError> {
    run_pipeline_with_isa(func, view, None, config)
}

fn run_pipeline_with_isa(
    func: &mut MidFunc,
    view: &ProgramView,
    isa: Option<&CompiledIsa>,
    config: &OptConfig,
) -> Result<(), IrError> {
    // 1. Pre-stack cleanup (propagates constants/copies so affine SP chains are crisp, while
    //    keeping SP updates alive until `promote_stack_slots` checks call-site SP windows).
    let pre_cfg = OptConfig {
        max_iters: 3,
        enable_egraph: false,
        enable_cse: false,
        enable_dce: false,
        ..config.clone()
    };
    let _pre_stats = opt::optimize_func(func, &pre_cfg)?;
    if plt::fold_ro_code_loads(func, view) > 0 {
        let _pre_stats2 = opt::optimize_func(func, &pre_cfg)?;
    }

    // 2. Affine stack-pointer tracking & non-escaping slot promotion.
    if config.enable_stack_promo {
        let _stack_stats = stack::promote_stack_slots_with_isa(func, Some(view), isa)?;
    }

    // 3. Main fixpoint optimization pass (const/copy prop, flags, idioms, e-graph, CSE, DCE).
    let _opt_stats = opt::optimize_func(func, config)?;

    // 4. Optional ISA-neutral CFF unflattening followed by cleanup.
    if config.enable_cff {
        let cff_res = cff::unflatten_cff(func, &config.cff)?;
        if cff_res.dispatchers_unflattened > 0 {
            let _post_stats = opt::optimize_func(func, config)?;
        }
    }

    // 5. Constraint-based lattice type inference & pointer/field-access recovery.
    if config.enable_types {
        let _type_stats = types::infer_types(func, view)?;
    }

    // 6. Liveness-based `HighVar` coalescing & `Implied`/`Explicit` classification.
    if config.enable_merge {
        let _merge_stats = merge::merge_variables(func)?;
    }

    // 7. Final structural, SSA, dominance, and width verification.
    if config.verify_after_build {
        func.verify()?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_ir() {
        assert_eq!(CRATE_NAME, "gndli-ir");
        assert_eq!(LAYER, 2);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 3);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_sleigh::CRATE_NAME.is_empty());
        assert!(!gndli_lift::CRATE_NAME.is_empty());
    }
}
