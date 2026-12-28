//! Value, slot, high-variable, type-lattice, and diagnostic metadata types for [`crate::MidFunc`].

use gndli_core::{Address, AddressSpaceId, BlockId, ProgramView, TypeDef, TypeId, Varnode};
use serde::{Deserialize, Serialize};

use crate::ir::{EffectId, HighVarId, SlotId, ValueId};

/// Inferred type lattice element used during type propagation and decompilation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InferredType {
    /// Concrete `ProgramDb` type referenced by [`TypeId`].
    Concrete(TypeId),
    /// Unknown scalar of `bits` bit-width.
    Unknown(u32),
    /// Integer of `bits` bit-width with optional signedness.
    Int {
        /// Bit-width.
        bits: u32,
        /// `Some(true)` for signed, `Some(false)` for unsigned, `None` for unresolved.
        signed: Option<bool>,
    },
    /// Unsigned integer of `bits` bit-width.
    Uint(u32),
    /// Signed integer of `bits` bit-width.
    Sint(u32),
    /// Floating-point scalar of `bits` bit-width.
    Float(u32),
    /// Boolean predicate type.
    Bool,
    /// Pointer to another inferred type.
    Ptr(Box<InferredType>),
    /// The incomplete `void` type.
    Void,
}

/// Strength of a type annotation on a value or stack slot.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum TypeLock {
    /// Automatically inferred; may be refined to a more specific type.
    #[default]
    Soft,
    /// Locked from authoritative `User`, `Agent`, or `DWARF` provenance; never downgraded.
    Hard,
}

/// Provenance explaining where an SSA [`ValueId`] originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ValueOrigin {
    /// Formal function parameter (`0`-based index).
    Param(usize),
    /// Live-in register/storage value observed before any local definition.
    LiveIn(Varnode),
    /// Defined by an [`crate::ir::EffectOp`].
    Effect(EffectId),
    /// Defined by a [`crate::ir::PhiNode`] in `BlockId`.
    Phi(BlockId),
    /// Return value of a [`crate::ir::EffectOp::Call`].
    CallRet {
        /// Call effect identifier.
        call: EffectId,
        /// Zero-based return index.
        index: usize,
    },
    /// Synthetic compiler/pass-introduced temporary.
    Synthetic,
}

/// Expression emission hint assigned by [`crate::merge`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ValuePlacement {
    /// Materialize as an explicit local variable.
    #[default]
    Explicit,
    /// Single-use pure expression with no intervening alias hazard; safe to inline.
    Implied,
}

/// Metadata accompanying an SSA [`ValueId`] in [`crate::ir::MidFunc::values`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueInfo {
    /// Explicit bit-width (`> 0`).
    pub bits: u16,
    /// Optional originating SLEIGH [`Varnode`] (e.g., canonical parent register).
    pub source: Option<Varnode>,
    /// Optional human-readable hint (e.g., register or DWARF variable name).
    pub name_hint: Option<String>,
    /// Inferred or locked type.
    pub ty: InferredType,
    /// Whether `ty` is `Hard`-locked against refinement overrides.
    pub type_lock: TypeLock,
    /// Definition origin.
    pub origin: ValueOrigin,
    /// Whether `gndli-decomp` may inline this value or must materialize it.
    pub placement: ValuePlacement,
    /// Assigned coalesced high-level variable, if merged.
    pub high_var: Option<HighVarId>,
}

impl ValueInfo {
    /// Construct a fresh [`ValueInfo`] with `InferredType::Unknown(bits)` and `Explicit` placement.
    #[must_use]
    pub fn new(bits: u16, origin: ValueOrigin) -> Self {
        Self {
            bits,
            source: None,
            name_hint: None,
            ty: InferredType::Unknown(u32::from(bits)),
            type_lock: TypeLock::Soft,
            origin,
            placement: ValuePlacement::Explicit,
            high_var: None,
        }
    }

    /// Return `true` when this value is marked [`ValuePlacement::Implied`].
    #[must_use]
    pub const fn is_implied(&self) -> bool {
        matches!(self.placement, ValuePlacement::Implied)
    }
}

/// Metadata describing a stack-frame slot promoted by [`crate::stack`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotInfo {
    /// Slot identifier matching its index in [`crate::ir::MidFunc::slots`].
    pub id: SlotId,
    /// Signed byte offset relative to the function's entry stack pointer.
    pub stack_offset: i64,
    /// Slot width in bytes (`> 0`).
    pub size: u32,
    /// `true` if the slot's address escapes (cannot be safely promoted out of `MemorySSA`).
    pub escaped: bool,
    /// Inferred or locked slot type.
    pub ty: InferredType,
    /// Type lock strength.
    pub type_lock: TypeLock,
    /// Optional human-readable name hint.
    pub name_hint: Option<String>,
    /// Coalesced high-level variable tied to this slot, if merged.
    pub high_var: Option<HighVarId>,
}

/// Guard recording an escaping or non-constant indexed memory access.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LoadGuard {
    /// Effect performing or exposing the guarded access.
    pub effect: EffectId,
    /// Address space guarded (typically the stack backing `ram` space).
    pub space: AddressSpaceId,
    /// Optional minimum stack offset relative to entry SP (`None` = unbounded below).
    pub min_offset: Option<i64>,
    /// Optional maximum stack offset relative to entry SP (`None` = unbounded above).
    pub max_offset: Option<i64>,
    /// Explanation of why the guard was recorded.
    pub reason: String,
}

/// Coalesced high-level variable combining non-interfering SSA [`ValueId`]s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HighVar {
    /// Identifier matching its index in [`crate::ir::MidFunc::high_vars`].
    pub id: HighVarId,
    /// Optional name hint.
    pub name_hint: Option<String>,
    /// Bit-width of the variable.
    pub bits: u16,
    /// Merged inferred type.
    pub ty: InferredType,
    /// Sorted list of member SSA values.
    pub members: Vec<ValueId>,
    /// Optional address-tied stack slot.
    pub slot: Option<SlotId>,
    /// `true` if any member is a formal parameter.
    pub is_param: bool,
    /// `true` if any member is a function return value.
    pub is_return: bool,
}

/// Category of non-fatal diagnostic emitted by `gndli-ir` passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IrDiagnosticKind {
    /// Bounded e-graph hit `node_limit`, `iter_limit`, or `time_limit`.
    RewriteBudgetExhausted,
    /// A pointer typed as `void *` was dereferenced at a fixed offset.
    SyntheticVoidPtrDeref,
    /// A stack address escaped or was indexed dynamically.
    StackEscape,
    /// An indirect branch target could not be statically resolved.
    UnresolvedIndirect,
    /// A branch referenced a block not present in the lifted CFG.
    MissingBlockTarget,
    /// Control-flow flattening dispatcher was detected and rewired.
    CffUnflattened,
    /// A `PcodeOp` had fewer operands than expected or a degenerate shape.
    MalformedPcode,
    /// A fixpoint loop reached its maximum iteration cap.
    PassLimitReached,
    /// The lifted function contained no reachable blocks or entry was absent.
    EmptyFunction,
}

impl IrDiagnosticKind {
    /// Return a stable snake_case label for this diagnostic category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RewriteBudgetExhausted => "rewrite_budget_exhausted",
            Self::SyntheticVoidPtrDeref => "synthetic_void_ptr_deref",
            Self::StackEscape => "stack_escape",
            Self::UnresolvedIndirect => "unresolved_indirect",
            Self::MissingBlockTarget => "missing_block_target",
            Self::CffUnflattened => "cff_unflattened",
            Self::MalformedPcode => "malformed_pcode",
            Self::PassLimitReached => "pass_limit_reached",
            Self::EmptyFunction => "empty_function",
        }
    }
}

/// Structured non-fatal diagnostic recorded on [`crate::ir::MidFunc::diagnostics`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IrDiagnostic {
    /// Diagnostic category.
    pub kind: IrDiagnosticKind,
    /// Optional originating guest address.
    pub addr: Option<Address>,
    /// Human-readable message.
    pub message: String,
}

impl IrDiagnostic {
    /// Construct a new [`IrDiagnostic`].
    #[must_use]
    pub fn new(kind: IrDiagnosticKind, addr: Option<Address>, message: impl Into<String>) -> Self {
        Self {
            kind,
            addr,
            message: message.into(),
        }
    }
}

const MAX_TYPE_DEPTH: usize = 8;

pub(crate) fn format_inferred_type(
    ty: &InferredType,
    view: Option<&ProgramView>,
    depth: usize,
) -> String {
    if depth >= MAX_TYPE_DEPTH {
        return "...".to_string();
    }
    match ty {
        InferredType::Concrete(tid) => format_type_id(*tid, view, depth),
        InferredType::Unknown(b) => format!("?{b}"),
        InferredType::Int {
            bits: b,
            signed: Some(true),
        }
        | InferredType::Sint(b) => format!("i{b}"),
        InferredType::Int {
            bits: b,
            signed: Some(false),
        }
        | InferredType::Uint(b) => format!("u{b}"),
        InferredType::Int {
            bits: b,
            signed: None,
        } => format!("int{b}"),
        InferredType::Float(b) => format!("f{b}"),
        InferredType::Bool => "bool".to_string(),
        InferredType::Ptr(inner) => {
            format!("ptr<{}>", format_inferred_type(inner, view, depth + 1))
        }
        InferredType::Void => "void".to_string(),
    }
}

fn format_type_id(tid: TypeId, view: Option<&ProgramView>, depth: usize) -> String {
    let Some(td) = (depth < MAX_TYPE_DEPTH)
        .then(|| view.and_then(|v| v.get_type(tid)))
        .flatten()
    else {
        return format!("type#{tid}");
    };
    match td {
        TypeDef::Void => "void".to_string(),
        TypeDef::Bool => "bool".to_string(),
        TypeDef::Int { bits, signed: true } => format!("i{bits}"),
        TypeDef::Int {
            bits,
            signed: false,
        } => format!("u{bits}"),
        TypeDef::Float { bits } => format!("f{bits}"),
        TypeDef::Pointer { pointee, .. } => {
            format!("ptr<{}>", format_type_id(*pointee, view, depth + 1))
        }
        TypeDef::Array { elem, len } => {
            format!("[{}; {len}]", format_type_id(*elem, view, depth + 1))
        }
        TypeDef::Struct { name, .. } => tagged_name("struct", name, tid),
        TypeDef::Union { name, .. } => tagged_name("union", name, tid),
        TypeDef::Enum { name, .. } => tagged_name("enum", name, tid),
        TypeDef::FuncProto { .. } => format!("fn#{tid}"),
        TypeDef::Typedef { name, .. } => {
            if name.is_empty() {
                format!("typedef#{tid}")
            } else {
                name.clone()
            }
        }
        TypeDef::Opaque { name } => {
            if name.is_empty() {
                format!("opaque#{tid}")
            } else {
                name.clone()
            }
        }
    }
}

fn tagged_name(kind: &str, name: &str, tid: TypeId) -> String {
    if name.is_empty() {
        format!("{kind}#{tid}")
    } else {
        format!("{kind} {name}")
    }
}

#[cfg(test)]
mod fmt_tests {
    use std::collections::BTreeMap;

    use gndli_core::{AddrRange, Address, AddressSpaceId, BlockId, DEFAULT_RAM_SPACE, Varnode};
    use gndli_sleigh::{PcodeInst, PcodeOp, UserOpId};

    use crate::fmt::{
        FormattedMidFunc, FormattedPcodeOp, IrFormatOptions, format_mid_func, format_mid_func_view,
        format_pcode_ops, format_pcode_ops_view,
    };
    use crate::ir::{
        BinaryOp, EffectOp, MemVer, MidBlock, MidFunc, PhiNode, PureExpr, SlotId, Terminator,
        UnaryOp, ValueId,
    };
    use crate::ir_meta::{
        InferredType, IrDiagnosticKind, SlotInfo, TypeLock, ValueInfo, ValueOrigin,
    };

    fn sample_func() -> MidFunc {
        let ram = DEFAULT_RAM_SPACE;
        let mut f = MidFunc {
            name: "check_key".into(),
            entry_addr: Address::new(ram, 0x401000),
            addr_bits: 64,
            big_endian: false,
            entry: BlockId(0),
            entry_mem: MemVer(0),
            mem_versions: 1,
            values: Vec::new(),
            exprs: Vec::new(),
            effects: Vec::new(),
            origin_addrs: Vec::new(),
            slots: vec![SlotInfo {
                id: SlotId(0),
                stack_offset: -16,
                size: 8,
                escaped: false,
                ty: InferredType::Ptr(Box::new(InferredType::Sint(8))),
                type_lock: TypeLock::Soft,
                name_hint: Some("buf".into()),
                high_var: None,
            }],
            load_guards: Vec::new(),
            high_vars: Vec::new(),
            blocks: BTreeMap::new(),
            params: Vec::new(),
            returns: Vec::new(),
            diagnostics: Vec::new(),
            sp_reg: None,
            fp_reg: None,
            extrapop: 8,
            stack_growth_positive: false,
            default_space: ram,
            register_space: AddressSpaceId(1),
            unique_space: AddressSpaceId(2),
            const_space: AddressSpaceId(3),
        };
        let mut p = ValueInfo::new(64, ValueOrigin::Param(0));
        p.name_hint = Some("key".into());
        p.ty = InferredType::Uint(64);
        p.type_lock = TypeLock::Hard;
        let v0 = f.alloc_value(p);
        f.params.push(v0);
        let mut vi1 = ValueInfo::new(64, ValueOrigin::Synthetic);
        vi1.ty = InferredType::Uint(64);
        let v1 = f.alloc_value(vi1);
        let mut vi2 = ValueInfo::new(1, ValueOrigin::Synthetic);
        vi2.ty = InferredType::Bool;
        let v2 = f.alloc_value(vi2);
        let mut vi3 = ValueInfo::new(64, ValueOrigin::Phi(BlockId(2)));
        vi3.ty = InferredType::Sint(64);
        let v3 = f.alloc_value(vi3);
        f.returns.push(v3);
        let v4 = f.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
        let (ev0, emask, etgt) = (
            f.value_expr(v0),
            f.const_expr(64, 0x5a),
            f.const_expr(64, 0x1f),
        );
        let exor = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::BitXor,
            bits: 64,
            lhs: ev0,
            rhs: emask,
        });
        let eff0 = f.alloc_effect(
            EffectOp::Assign {
                dst: v1,
                expr: exor,
            },
            Some(Address::new(ram, 0x401000)),
        );
        let eff_nop = f.alloc_effect(EffectOp::Nop, None);
        let ev1 = f.value_expr(v1);
        let ecmp = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Eq,
            bits: 1,
            lhs: ev1,
            rhs: etgt,
        });
        let eff1 = f.alloc_effect(
            EffectOp::Assign {
                dst: v2,
                expr: ecmp,
            },
            Some(Address::new(ram, 0x401004)),
        );
        let eone = f.const_expr(64, 1);
        let eff2 = f.alloc_effect(
            EffectOp::Assign {
                dst: v4,
                expr: eone,
            },
            Some(Address::new(ram, 0x401008)),
        );
        let (ev2, ev3) = (f.value_expr(v2), f.value_expr(v3));
        f.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![eff0, eff_nop, eff1],
                term: Terminator::Branch {
                    cond: ev2,
                    then_bb: BlockId(1),
                    else_bb: BlockId(2),
                },
                origin_range: AddrRange::new(ram, 0x401000, 0x401008).unwrap(),
                is_internal: false,
            },
        );
        f.blocks.insert(
            BlockId(1),
            MidBlock {
                id: BlockId(1),
                phis: vec![],
                mem_phi: None,
                effects: vec![eff2],
                term: Terminator::Jump(BlockId(2)),
                origin_range: AddrRange::new(ram, 0x401008, 0x401010).unwrap(),
                is_internal: true,
            },
        );
        f.blocks.insert(
            BlockId(2),
            MidBlock {
                id: BlockId(2),
                phis: vec![PhiNode {
                    dst: v3,
                    incoming: vec![(BlockId(0), v0), (BlockId(1), v4)],
                }],
                mem_phi: Some((MemVer(0), vec![(BlockId(0), MemVer(0))])),
                effects: vec![],
                term: Terminator::Return(vec![ev3]),
                origin_range: AddrRange::new(ram, 0x401010, 0x401014).unwrap(),
                is_internal: false,
            },
        );
        f.push_diag(
            IrDiagnosticKind::UnresolvedIndirect,
            Some(Address::new(ram, 0x401010)),
            "note",
        );
        f
    }

    #[test]
    fn mid_func_deterministic_options_and_json() {
        let f = sample_func();
        let opts = IrFormatOptions::default();
        let a = format_mid_func(&f, None, None, &opts);
        assert_eq!(a, format_mid_func(&f, None, None, &opts));
        assert!(a.contains("fn check_key(v0[key]: u64) -> i64 @ 0x401000"));
        assert!(a.contains("v1: u64 = (v0[key] xor 0x5a:i64)  ; @ 0x401000"));
        assert!(
            !a.contains("nop")
                && a.contains("internal")
                && a.contains("slot s0[buf]")
                && a.contains("sp-0x10")
        );
        assert!(
            a.contains("phi(bb#0: v0[key], bb#1: v4)")
                && a.contains("\nbb#0:")
                && a.contains("diag[unresolved_indirect]")
        );

        let view = format_mid_func_view(&f, None, None, &opts);
        let back: FormattedMidFunc =
            serde_json::from_str(&serde_json::to_string(&view).unwrap()).unwrap();
        assert_eq!(view, back);
        assert_eq!((back.blocks.len(), back.blocks[0].effects.len()), (3, 2));

        let min = IrFormatOptions {
            include_types: false,
            include_names: false,
            include_addrs: false,
            include_mem_ssa: false,
            include_slots: false,
            include_diagnostics: false,
            include_nops: true,
            ..IrFormatOptions::default()
        };
        let mt = format_mid_func(&f, None, None, &min);
        assert!(
            mt.contains("nop")
                && !mt.contains("[key]")
                && !mt.contains("mem_phi")
                && !mt.contains("slot s0")
        );
    }

    #[test]
    fn pcode_ops_and_deep_expr_bound() {
        let vn = |s, o, sz| Varnode {
            space: AddressSpaceId(s),
            offset: o,
            size: sz,
        };
        let ops = vec![
            PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(vn(1, 0, 8)),
                inputs: vec![vn(1, 0, 8), vn(3, 4, 8)],
                target_space: None,
                user_op: None,
            },
            PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn(3, 7, 4), vn(1, 8, 4)],
                target_space: None,
                user_op: Some(UserOpId(7)),
            },
        ];
        let txt = format_pcode_ops(&ops, None, &IrFormatOptions::default());
        assert!(txt.contains("[00] s1[0x0:8] = INT_ADD s1[0x0:8], s3[0x4:8]"));
        assert!(txt.contains("[01] CALLOTHER userop#7(s1[0x8:4])"));
        let view = format_pcode_ops_view(&ops, None);
        assert_eq!(
            view,
            serde_json::from_str::<Vec<FormattedPcodeOp>>(&serde_json::to_string(&view).unwrap())
                .unwrap()
        );

        let mut f = sample_func();
        let mut cur = f.const_expr(64, 1);
        for _ in 0..400 {
            cur = f.alloc_expr(PureExpr::Unary {
                op: UnaryOp::BitNot,
                bits: 64,
                arg: cur,
            });
        }
        let eid = f.alloc_effect(
            EffectOp::Assign {
                dst: ValueId(1),
                expr: cur,
            },
            None,
        );
        f.blocks.get_mut(&BlockId(0)).unwrap().effects.push(eid);
        assert!(
            format_mid_func(
                &f,
                None,
                None,
                &IrFormatOptions {
                    max_expr_depth: 500,
                    ..Default::default()
                }
            )
            .contains("not(")
        );

        // Depth-64 shared-ExprId diamond DAG (2^64 paths) must terminate cleanly via node budget.
        let mut dag = sample_func();
        let mut dcur = dag.const_expr(64, 1);
        for _ in 0..64 {
            dcur = dag.alloc_expr(PureExpr::Binary {
                op: BinaryOp::Add,
                bits: 64,
                lhs: dcur,
                rhs: dcur,
            });
        }
        let deid = dag.alloc_effect(
            EffectOp::Assign {
                dst: ValueId(1),
                expr: dcur,
            },
            None,
        );
        dag.blocks.get_mut(&BlockId(0)).unwrap().effects.push(deid);
        let rendered = format_mid_func(
            &dag,
            None,
            None,
            &IrFormatOptions {
                max_expr_depth: 128,
                ..Default::default()
            },
        );
        assert!(rendered.len() < 128 * 1024);
    }
}
