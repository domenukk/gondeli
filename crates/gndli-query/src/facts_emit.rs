//! Individual effect, terminator, and expression-use emission helpers for [`crate::facts_flow`].

use std::collections::BTreeMap;

use gndli_core::{Address, BlockId, FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_ir::{
    BinaryOp, CallTarget, CastKind, EffectId, EffectOp, ExprId, InferredType, MidFunc, PureExpr,
    Terminator, UnaryOp,
};

use crate::datalog::FactStore;
use crate::facts::{lookup_ro_string, normalize_callee_name};
use crate::facts_flow::{FnCtx, collect_direct_vals};
use crate::value::Atom;

pub(crate) fn emit_expr_uses(
    mid: &MidFunc,
    root: ExprId,
    visited_roots: &mut FastSet<ExprId>,
    bb_id: BlockId,
    store: &mut FactStore,
) {
    let mut stack = vec![root];
    let mut seen = new_fast_set();
    let emit_root_map = visited_roots.insert(root);
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(expr) = mid.exprs.get(id.index()) else {
            continue;
        };
        match expr {
            PureExpr::Value(v) => {
                let _u = store.insert_fact(
                    "use_val",
                    vec![
                        Atom::Addr(mid.entry_addr),
                        Atom::Uint(u128::from(v.0)),
                        Atom::Uint(u128::from(bb_id.0)),
                    ],
                );
                if emit_root_map {
                    let _eu = store.insert_fact(
                        "expr_uses_val",
                        vec![
                            Atom::Addr(mid.entry_addr),
                            Atom::Uint(u128::from(root.0)),
                            Atom::Uint(u128::from(v.0)),
                        ],
                    );
                }
            }
            PureExpr::AddrOf { slot, .. } if emit_root_map => {
                let _es = store.insert_fact(
                    "expr_uses_slot",
                    vec![
                        Atom::Addr(mid.entry_addr),
                        Atom::Uint(u128::from(root.0)),
                        Atom::Uint(u128::from(slot.0)),
                    ],
                );
            }
            _ => {}
        }
        expr.for_each_child(|c| stack.push(c));
    }
}

pub(crate) fn emit_terminator_facts(
    ctx: &FnCtx<'_>,
    bb_id: BlockId,
    term: &Terminator,
    site: Address,
    string_cache: &mut FastMap<Address, String>,
    store: &mut FactStore,
) {
    let fn_addr = ctx.mid.entry_addr;
    let mut add_edge = |dst: BlockId, kind: &str| {
        let _e = store.insert_fact(
            "cfg_edge",
            vec![
                Atom::Addr(fn_addr),
                Atom::Uint(u128::from(bb_id.0)),
                Atom::Uint(u128::from(dst.0)),
                Atom::Str(kind.to_string()),
            ],
        );
    };
    match term {
        Terminator::Jump(dst) => add_edge(*dst, "jump"),
        Terminator::Branch {
            then_bb, else_bb, ..
        } => {
            add_edge(*then_bb, "cond_true");
            add_edge(*else_bb, "cond_false");
        }
        Terminator::Switch { cases, default, .. } => {
            for &dst in cases.values() {
                add_edge(dst, "switch");
            }
            add_edge(*default, "switch_default");
        }
        Terminator::Indirect(target_expr) => {
            if let Some((raw_name, callee_addr)) = ctx.resolve_tail_call(*target_expr, site) {
                let _i = store.insert_fact(
                    "indirect_flow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Addr(site),
                        Atom::Str("call".to_string()),
                        Atom::Bool(true),
                    ],
                );
                let norm = normalize_callee_name(&raw_name);
                let _ce = store.insert_fact(
                    "call_edge",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Addr(site),
                        Atom::Str(raw_name.clone()),
                        Atom::Addr(callee_addr),
                    ],
                );
                let _cn = store.insert_fact(
                    "call_norm",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Addr(site),
                        Atom::Str(norm.clone()),
                    ],
                );
                let abi_args = ctx.latest_abi_arg_exprs(bb_id);
                let tail_consts = ctx.tail_arg_consts(bb_id);
                emit_call_arg_facts(
                    ctx,
                    site,
                    &raw_name,
                    &norm,
                    &abi_args,
                    Some(&tail_consts),
                    string_cache,
                    store,
                );
            } else {
                let resolved = !ctx.view.indirect_edges_from(site).is_empty();
                let _i = store.insert_fact(
                    "indirect_flow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Addr(site),
                        Atom::Str("branch".to_string()),
                        Atom::Bool(resolved),
                    ],
                );
            }
        }
        Terminator::Return(_) | Terminator::Trap(_) => {}
    }
}

pub(crate) fn emit_effect_facts(
    ctx: &FnCtx<'_>,
    bb_id: BlockId,
    eid: EffectId,
    eff: &EffectOp,
    site: Address,
    string_cache: &mut FastMap<Address, String>,
    store: &mut FactStore,
) {
    let fn_addr = ctx.mid.entry_addr;
    match eff {
        EffectOp::Assign { dst, expr } => {
            let op_kind = expr_op_kind(ctx.mid, *expr);
            let _d = store.insert_fact(
                "def",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Uint(u128::from(dst.0)),
                    Atom::Uint(u128::from(bb_id.0)),
                    Atom::Str(op_kind.to_string()),
                ],
            );
            for src_val in collect_direct_vals(ctx.mid, *expr) {
                let _df = store.insert_fact(
                    "dataflow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(src_val.0)),
                        Atom::Uint(u128::from(dst.0)),
                    ],
                );
            }
            if let Some((arith_kind, both_non_const)) = detect_overflow_arith(ctx, *expr) {
                let _ao = store.insert_fact(
                    "arith_overflow_op",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(dst.0)),
                        Atom::Addr(site),
                        Atom::Str(arith_kind.to_string()),
                        Atom::Bool(both_non_const),
                    ],
                );
            }
        }
        EffectOp::Load {
            dst, addr, size, ..
        } => {
            let is_stack = ctx.is_stack_expr(*addr);
            let has_guard = ctx.guarded_effects.contains(&eid);
            let _d = store.insert_fact(
                "def",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Uint(u128::from(dst.0)),
                    Atom::Uint(u128::from(bb_id.0)),
                    Atom::Str("load".to_string()),
                ],
            );
            let _l = store.insert_fact(
                "load",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Uint(u128::from(*size)),
                    Atom::Bool(is_stack),
                    Atom::Bool(has_guard),
                ],
            );
            if let Some(off) = ctx.eval_sp_offset(*addr, 0)
                && let Some(writers) = ctx.stack_off_stores.get(&off)
                && writers.len() == 1
                && let Some(&w) = writers.iter().next()
            {
                let _df = store.insert_fact(
                    "dataflow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(w.0)),
                        Atom::Uint(u128::from(dst.0)),
                    ],
                );
            }
        }
        EffectOp::Store { addr, size, .. } => {
            let is_stack = ctx.is_stack_expr(*addr);
            let has_guard = ctx.guarded_effects.contains(&eid);
            let _s = store.insert_fact(
                "store",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Uint(u128::from(*size)),
                    Atom::Bool(is_stack),
                    Atom::Bool(has_guard),
                ],
            );
        }
        EffectOp::LoadSlot { dst, slot, .. } => {
            let _d = store.insert_fact(
                "def",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Uint(u128::from(dst.0)),
                    Atom::Uint(u128::from(bb_id.0)),
                    Atom::Str("load_slot".to_string()),
                ],
            );
            if let Some(writers) = ctx.slot_stores.get(slot)
                && writers.len() == 1
                && let Some(&w) = writers.iter().next()
            {
                let _df = store.insert_fact(
                    "dataflow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(w.0)),
                        Atom::Uint(u128::from(dst.0)),
                    ],
                );
            }
        }
        EffectOp::StoreSlot { .. } | EffectOp::Nop => {}
        EffectOp::Call {
            target, args, rets, ..
        } => {
            let (raw_name, callee_addr, resolved) = ctx.resolve_call_target(target, site);
            if matches!(target, CallTarget::Indirect(_)) {
                let _i = store.insert_fact(
                    "indirect_flow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Addr(site),
                        Atom::Str("call".to_string()),
                        Atom::Bool(resolved),
                    ],
                );
            }
            let _ce = store.insert_fact(
                "call_edge",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Str(raw_name.clone()),
                    Atom::Addr(callee_addr),
                ],
            );
            let norm = normalize_callee_name(&raw_name);
            let _cn = store.insert_fact(
                "call_norm",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Str(norm.clone()),
                ],
            );
            for &ret_val in rets {
                let _d = store.insert_fact(
                    "def",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(ret_val.0)),
                        Atom::Uint(u128::from(bb_id.0)),
                        Atom::Str("call_ret".to_string()),
                    ],
                );
                let _cr = store.insert_fact(
                    "call_ret",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Addr(site),
                        Atom::Uint(u128::from(ret_val.0)),
                    ],
                );
            }
            // Emit call arguments in positional ABI order (skipping AArch64 `hiddenret` `x8`).
            let trimmed = ctx.strip_hiddenret_arg(bb_id, site, args);
            let arg_map: BTreeMap<usize, ExprId> = trimmed.iter().copied().enumerate().collect();
            emit_call_arg_facts(
                ctx,
                site,
                &raw_name,
                &norm,
                &arg_map,
                None,
                string_cache,
                store,
            );
        }
        EffectOp::CallOther { user_op, dst, .. } => {
            if let Some(d) = dst {
                let _df = store.insert_fact(
                    "def",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(d.0)),
                        Atom::Uint(u128::from(bb_id.0)),
                        Atom::Str("call_other".to_string()),
                    ],
                );
            }
            let (name, fidelity) = if let Some(isa) = ctx.isa {
                let n = isa
                    .info()
                    .user_op_name(*user_op)
                    .map_or_else(|| format!("userop_{}", user_op.0), str::to_string);
                let fid = isa.overlay().fidelity_of(&n).to_string();
                (n, fid)
            } else {
                (format!("userop_{}", user_op.0), "unmodeled".to_string())
            };
            let _uo = store.insert_fact(
                "user_op",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Str(name),
                    Atom::Str(fidelity),
                ],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)] // HYGIENE: shared call-site fact emitter for direct calls and tail calls
fn emit_call_arg_facts(
    ctx: &FnCtx<'_>,
    site: Address,
    raw_name: &str,
    norm: &str,
    args: &BTreeMap<usize, ExprId>,
    tail_consts: Option<&BTreeMap<usize, u128>>,
    string_cache: &mut FastMap<Address, String>,
    store: &mut FactStore,
) {
    let fn_addr = ctx.mid.entry_addr;
    let is_tail_call = tail_consts.is_some();
    let mut emitted_origins: FastMap<usize, String> = new_fast_map();
    for (&arg_idx, &arg_expr) in args {
        let (is_const, const_val, origin_kind, str_text, slot_size) =
            ctx.classify_arg(arg_expr, string_cache);
        emitted_origins.insert(arg_idx, origin_kind.to_string());
        let _ca = store.insert_fact(
            "call_arg",
            vec![
                Atom::Addr(fn_addr),
                Atom::Addr(site),
                Atom::Uint(arg_idx as u128),
                Atom::Bool(is_const),
                Atom::Uint(const_val),
                Atom::Uint(u128::from(arg_expr.0)),
                Atom::Str(origin_kind.to_string()),
                Atom::Str(str_text),
            ],
        );
        if let Some(sz) = slot_size {
            let _cs = store.insert_fact(
                "call_arg_slot_size",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Uint(arg_idx as u128),
                    Atom::Uint(u128::from(sz)),
                ],
            );
        }
    }
    if let Some(tconsts) = tail_consts {
        for (&arg_idx, &cval) in tconsts {
            if emitted_origins.contains_key(&arg_idx) {
                continue;
            }
            let (origin_kind, str_text) = match u64::try_from(cval) {
                Ok(off) => {
                    let addr = Address::new(ctx.mid.default_space, off);
                    match lookup_ro_string(ctx.view, addr, string_cache) {
                        Some(s) => ("const_str", s),
                        None => ("const", String::new()),
                    }
                }
                Err(_err) => ("const", String::new()),
            };
            emitted_origins.insert(arg_idx, origin_kind.to_string());
            let _ca = store.insert_fact(
                "call_arg",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Uint(arg_idx as u128),
                    Atom::Bool(true),
                    Atom::Uint(cval),
                    Atom::Uint(u128::from(u32::MAX - 1)),
                    Atom::Str(origin_kind.to_string()),
                    Atom::Str(str_text),
                ],
            );
        }
    }
    if let Some(fmt_idx) = format_arg_index(raw_name, norm) {
        if let Some(origin) = emitted_origins.get(&fmt_idx) {
            let _fc = store.insert_fact(
                "format_call",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Str(norm.to_string()),
                    Atom::Bool(origin == "const_str"),
                    Atom::Str(origin.clone()),
                ],
            );
        } else {
            let _fc = store.insert_fact(
                "format_call",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(site),
                    Atom::Str(norm.to_string()),
                    Atom::Bool(false),
                    Atom::Str("param".to_string()),
                ],
            );
        }
    }
    if !emitted_origins.contains_key(&0)
        && matches!(norm, "system" | "popen" | "execve" | "free" | "gets")
        && (is_tail_call || !ctx.mid.params.is_empty())
    {
        let _ca = store.insert_fact(
            "call_arg",
            vec![
                Atom::Addr(fn_addr),
                Atom::Addr(site),
                Atom::Uint(0),
                Atom::Bool(false),
                Atom::Uint(0),
                Atom::Uint(u128::from(u32::MAX)),
                Atom::Str("param".to_string()),
                Atom::Str(String::new()),
            ],
        );
        if let Some(&p0) = ctx.mid.params.first() {
            let _eu = store.insert_fact(
                "expr_uses_val",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Uint(u128::from(u32::MAX)),
                    Atom::Uint(u128::from(p0.0)),
                ],
            );
        }
    }
}

fn format_arg_index(raw_name: &str, norm: &str) -> Option<usize> {
    let base = raw_name.split('@').next().unwrap_or(raw_name);
    let is_chk = base.starts_with("__") && base.ends_with("_chk");
    if is_chk {
        match norm {
            "printf" | "vprintf" => Some(1),
            "fprintf" | "vfprintf" | "dprintf" | "syslog" => Some(2),
            "sprintf" | "vsprintf" => Some(3),
            "snprintf" | "vsnprintf" => Some(4),
            _ => None,
        }
    } else {
        match norm {
            "printf" | "vprintf" => Some(0),
            "fprintf" | "sprintf" | "vfprintf" | "vsprintf" | "dprintf" | "syslog" => Some(1),
            "snprintf" | "vsnprintf" => Some(2),
            _ => None,
        }
    }
}

fn expr_op_kind(mid: &MidFunc, id: ExprId) -> &'static str {
    let Some(expr) = mid.exprs.get(id.index()) else {
        return "other";
    };
    match expr {
        PureExpr::Const { .. } => "const",
        PureExpr::Value(_) => "copy",
        PureExpr::AddrOf { .. } => "addr_of",
        PureExpr::GlobalAddr { .. } => "global_addr",
        PureExpr::PtrAdd { .. } => "ptr_add",
        PureExpr::PtrSub { .. } => "ptr_sub",
        PureExpr::FieldAccess { .. } => "field_access",
        PureExpr::Select { .. } => "select",
        PureExpr::Extract { .. } => "extract",
        PureExpr::Insert { .. } => "insert",
        PureExpr::Concat { .. } => "concat",
        PureExpr::Cast { kind, .. } => match kind {
            CastKind::Trunc => "trunc",
            CastKind::ZExt => "zext",
            CastKind::SExt => "sext",
            _ => "cast",
        },
        PureExpr::Unary { op, .. } => match op {
            UnaryOp::Neg => "neg",
            UnaryOp::BitNot => "bitnot",
            UnaryOp::BoolNot => "boolnot",
            _ => "unary",
        },
        PureExpr::Binary { op, .. } => match op {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Shl => "shl",
            BinaryOp::LShr => "lshr",
            BinaryOp::AShr => "ashr",
            BinaryOp::BitAnd => "bitand",
            BinaryOp::BitOr => "bitor",
            BinaryOp::BitXor => "bitxor",
            BinaryOp::UDiv | BinaryOp::SDiv => "div",
            BinaryOp::URem | BinaryOp::SRem => "rem",
            _ if op.is_int_cmp() => "cmp",
            _ => "binary",
        },
        PureExpr::Unknown { .. } => "unknown",
    }
}

fn detect_overflow_arith(ctx: &FnCtx<'_>, id: ExprId) -> Option<(&'static str, bool)> {
    match ctx.mid.exprs.get(id.index())? {
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let kind = match op {
                BinaryOp::Mul => "mul",
                BinaryOp::Add => "add",
                BinaryOp::Shl => "shl",
                _ => return None,
            };
            let l_const = ctx.eval_const(*lhs, 0).is_some();
            let r_const = ctx.eval_const(*rhs, 0).is_some();
            if l_const && r_const {
                return None;
            }
            Some((kind, !l_const && !r_const))
        }
        PureExpr::Cast {
            kind: CastKind::Trunc,
            src,
            bits,
        } => {
            let src_bits = ctx.mid.expr_bits(*src)?;
            if *bits < src_bits && ctx.eval_const(*src, 0).is_none() {
                Some(("trunc", false))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(crate) fn format_inferred_type(ty: &InferredType) -> String {
    match ty {
        InferredType::Concrete(tid) => tid.to_string(),
        InferredType::Unknown(b) => format!("unk{b}"),
        InferredType::Int { bits, signed } => match signed {
            Some(true) => format!("i{bits}"),
            Some(false) => format!("u{bits}"),
            None => format!("int{bits}"),
        },
        InferredType::Uint(b) => format!("u{b}"),
        InferredType::Sint(b) => format!("i{b}"),
        InferredType::Float(b) => format!("f{b}"),
        InferredType::Bool => "bool".to_string(),
        InferredType::Ptr(inner) => format!("*{}", format_inferred_type(inner)),
        InferredType::Void => "void".to_string(),
    }
}
