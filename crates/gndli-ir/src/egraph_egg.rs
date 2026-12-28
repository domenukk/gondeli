//! `egg 0.11` width-tagged equality-saturation backend (non-`wasm32` hosts).

use core::fmt;
use core::str::FromStr;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

use egg::{
    Analysis, Applier, AstSize, DidMerge, EGraph, Extractor, Id, Language, PatternAst, RecExpr,
    Rewrite, Runner, StopReason, Subst, Var, define_language,
};

use super::{DefExprMap, EgraphConfig, EgraphResult};
use crate::ir::{BinaryOp, ExprId, MidFunc, PureExpr, UnaryOp, ValueId, bit_mask, mask_u128};
use crate::opt_rules::{eval_binary_const, eval_unary_const};

/// Width-tagged literal leaf `(bits, value)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstLit {
    pub bits: u16,
    pub value: u128,
}

impl fmt::Display for ConstLit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "c{}:{}", self.bits, self.value)
    }
}

impl FromStr for ConstLit {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s.strip_prefix('c').ok_or("missing c prefix")?;
        let (b, v) = rest.split_once(':').ok_or("missing colon")?;
        let bits = b.parse::<u16>().map_err(|_e| "bad bits")?;
        let value = v.parse::<u128>().map_err(|_e| "bad value")?;
        Ok(Self { bits, value })
    }
}

/// Width-tagged opaque/SSA leaf `(bits, index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymLit {
    pub bits: u16,
    pub kind: u8, // 0 = ValueId, 1 = opaque ExprId
    pub id: u32,
}

impl fmt::Display for SymLit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tag = if self.kind == 0 { 'v' } else { 'o' };
        write!(f, "{tag}{}:{}", self.bits, self.id)
    }
}

impl FromStr for SymLit {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (kind, rest) = if let Some(r) = s.strip_prefix('v') {
            (0, r)
        } else if let Some(r) = s.strip_prefix('o') {
            (1, r)
        } else {
            return Err("bad sym prefix");
        };
        let (b, v) = rest.split_once(':').ok_or("missing colon")?;
        let bits = b.parse::<u16>().map_err(|_e| "bad bits")?;
        let id = v.parse::<u32>().map_err(|_e| "bad id")?;
        Ok(Self { bits, kind, id })
    }
}

define_language! {
    pub enum BvLang {
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "*" = Mul([Id; 2]),
        "&" = BitAnd([Id; 2]),
        "|" = BitOr([Id; 2]),
        "^" = BitXor([Id; 2]),
        "<<" = Shl([Id; 2]),
        ">>u" = LShr([Id; 2]),
        ">>s" = AShr([Id; 2]),
        "~" = BitNot(Id),
        "neg" = Neg(Id),
        "!" = BoolNot(Id),
        "&&" = BoolAnd([Id; 2]),
        "||" = BoolOr([Id; 2]),
        "bxor" = BoolXor([Id; 2]),
        "==" = Eq([Id; 2]),
        "!=" = Ne([Id; 2]),
        Const(ConstLit),
        Sym(SymLit),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BvData {
    pub bits: u16,
    pub const_val: Option<u128>,
}

#[derive(Default)]
pub struct BvAnalysis;

impl Analysis<BvLang> for BvAnalysis {
    type Data = BvData;

    fn make(egraph: &mut EGraph<BvLang, Self>, enode: &BvLang, _id: Id) -> Self::Data {
        let d = |id: &Id| egraph[*id].data;
        match enode {
            BvLang::Const(c) => BvData {
                bits: c.bits,
                const_val: Some(mask_u128(c.value, c.bits)),
            },
            BvLang::Sym(s) => BvData {
                bits: s.bits,
                const_val: None,
            },
            BvLang::BitNot(a) => {
                let da = d(a);
                BvData {
                    bits: da.bits,
                    const_val: da
                        .const_val
                        .and_then(|v| eval_unary_const(UnaryOp::BitNot, da.bits, da.bits, v)),
                }
            }
            BvLang::Neg(a) => {
                let da = d(a);
                BvData {
                    bits: da.bits,
                    const_val: da
                        .const_val
                        .and_then(|v| eval_unary_const(UnaryOp::Neg, da.bits, da.bits, v)),
                }
            }
            BvLang::BoolNot(a) => {
                let da = d(a);
                BvData {
                    bits: 1,
                    const_val: da.const_val.map(|v| u128::from(v == 0)),
                }
            }
            BvLang::BoolAnd([a, b])
            | BvLang::BoolOr([a, b])
            | BvLang::BoolXor([a, b])
            | BvLang::Eq([a, b])
            | BvLang::Ne([a, b]) => {
                let da = d(a);
                let db = d(b);
                let bop = match enode {
                    BvLang::BoolAnd(_) => BinaryOp::BoolAnd,
                    BvLang::BoolOr(_) => BinaryOp::BoolOr,
                    BvLang::BoolXor(_) => BinaryOp::BoolXor,
                    BvLang::Eq(_) => BinaryOp::Eq,
                    _ => BinaryOp::Ne,
                };
                let cv = match (da.const_val, db.const_val) {
                    (Some(va), Some(vb)) => eval_binary_const(bop, 1, da.bits, va, db.bits, vb),
                    _ => None,
                };
                BvData {
                    bits: 1,
                    const_val: cv,
                }
            }
            BvLang::Add([a, b])
            | BvLang::Sub([a, b])
            | BvLang::Mul([a, b])
            | BvLang::BitAnd([a, b])
            | BvLang::BitOr([a, b])
            | BvLang::BitXor([a, b])
            | BvLang::Shl([a, b])
            | BvLang::LShr([a, b])
            | BvLang::AShr([a, b]) => {
                let da = d(a);
                let db = d(b);
                let bits = da.bits;
                let bop = match enode {
                    BvLang::Add(_) => BinaryOp::Add,
                    BvLang::Sub(_) => BinaryOp::Sub,
                    BvLang::Mul(_) => BinaryOp::Mul,
                    BvLang::BitAnd(_) => BinaryOp::BitAnd,
                    BvLang::BitOr(_) => BinaryOp::BitOr,
                    BvLang::BitXor(_) => BinaryOp::BitXor,
                    BvLang::Shl(_) => BinaryOp::Shl,
                    BvLang::LShr(_) => BinaryOp::LShr,
                    _ => BinaryOp::AShr,
                };
                let cv = match (da.const_val, db.const_val) {
                    (Some(va), Some(vb)) if da.bits == db.bits => {
                        eval_binary_const(bop, bits, bits, va, bits, vb)
                    }
                    _ => None,
                };
                BvData {
                    bits,
                    const_val: cv,
                }
            }
        }
    }

    fn merge(&mut self, to: &mut Self::Data, from: Self::Data) -> DidMerge {
        let mut merged = DidMerge(false, false);
        if to.const_val.is_none() && from.const_val.is_some() {
            to.const_val = from.const_val;
            merged.0 = true;
        }
        if from.const_val.is_none() && to.const_val.is_some() {
            merged.1 = true;
        }
        merged
    }

    fn modify(egraph: &mut EGraph<BvLang, Self>, id: Id) {
        let data = egraph[id].data;
        if let Some(val) = data.const_val {
            let c_id = egraph.add(BvLang::Const(ConstLit {
                bits: data.bits,
                value: mask_u128(val, data.bits),
            }));
            let _union = egraph.union(id, c_id);
        }
    }
}

/// Applier synthesizing a constant at the matched e-class's bit-width.
struct EmitConst {
    kind: ConstKind,
}

#[derive(Clone, Copy)]
enum ConstKind {
    Zero,
    AllOnes,
}

impl Applier<BvLang, BvAnalysis> for EmitConst {
    fn apply_one(
        &self,
        egraph: &mut EGraph<BvLang, BvAnalysis>,
        eclass: Id,
        _subst: &Subst,
        _searcher_ast: Option<&PatternAst<BvLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let bits = egraph[eclass].data.bits;
        let value = match self.kind {
            ConstKind::Zero => 0,
            ConstKind::AllOnes => bit_mask(bits),
        };
        let id = egraph.add(BvLang::Const(ConstLit { bits, value }));
        if egraph.union(eclass, id) {
            vec![eclass]
        } else {
            Vec::new()
        }
    }
}

/// Applier emitting `(?x ^ ?y) + ((?x & ?y) * 2)` -> `?x + ?y` etc. using runtime `Const` match.
struct IsConst {
    var: Var,
    target: u128,
    signed_all_ones: bool,
}

impl IsConst {
    fn check(&self, egraph: &EGraph<BvLang, BvAnalysis>, subst: &Subst) -> bool {
        let d = egraph[subst[self.var]].data;
        let Some(v) = d.const_val else {
            return false;
        };
        if self.signed_all_ones {
            v == bit_mask(d.bits)
        } else {
            d.bits > 0 && self.target <= bit_mask(d.bits) && v == self.target
        }
    }
}

fn is_const(
    name: &str,
    target: u128,
) -> impl Fn(&mut EGraph<BvLang, BvAnalysis>, Id, &Subst) -> bool {
    let pred = IsConst {
        var: name.parse::<Var>().expect("valid var"),
        target,
        signed_all_ones: false,
    };
    move |eg, _id, subst| pred.check(eg, subst)
}

fn is_all_ones(name: &str) -> impl Fn(&mut EGraph<BvLang, BvAnalysis>, Id, &Subst) -> bool {
    let pred = IsConst {
        var: name.parse::<Var>().expect("valid var"),
        target: 0,
        signed_all_ones: true,
    };
    move |eg, _id, subst| pred.check(eg, subst)
}

/// Applier emitting `(+ ?x 1)` with width matched to the e-class.
struct EmitAddOne {
    x: Var,
}

impl Applier<BvLang, BvAnalysis> for EmitAddOne {
    fn apply_one(
        &self,
        egraph: &mut EGraph<BvLang, BvAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&PatternAst<BvLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let bits = egraph[eclass].data.bits;
        let one = egraph.add(BvLang::Const(ConstLit {
            bits,
            value: mask_u128(1, bits),
        }));
        let res = egraph.add(BvLang::Add([subst[self.x], one]));
        if egraph.union(eclass, res) {
            vec![eclass]
        } else {
            Vec::new()
        }
    }
}

/// Applier emitting `(- ?x 1)` with width matched to the e-class.
struct EmitSubOne {
    x: Var,
}

impl Applier<BvLang, BvAnalysis> for EmitSubOne {
    fn apply_one(
        &self,
        egraph: &mut EGraph<BvLang, BvAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&PatternAst<BvLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let bits = egraph[eclass].data.bits;
        let one = egraph.add(BvLang::Const(ConstLit {
            bits,
            value: mask_u128(1, bits),
        }));
        let res = egraph.add(BvLang::Sub([subst[self.x], one]));
        if egraph.union(eclass, res) {
            vec![eclass]
        } else {
            Vec::new()
        }
    }
}

/// Applier emitting `(* ?x 2)` from `(<< ?x 1)` when `bits >= 2`.
struct EmitMulTwo {
    x: Var,
}

impl Applier<BvLang, BvAnalysis> for EmitMulTwo {
    fn apply_one(
        &self,
        egraph: &mut EGraph<BvLang, BvAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&PatternAst<BvLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let bits = egraph[eclass].data.bits;
        let two = egraph.add(BvLang::Const(ConstLit {
            bits,
            value: mask_u128(2, bits),
        }));
        let res = egraph.add(BvLang::Mul([subst[self.x], two]));
        if egraph.union(eclass, res) {
            vec![eclass]
        } else {
            Vec::new()
        }
    }
}

fn rules() -> &'static [Rewrite<BvLang, BvAnalysis>] {
    static RULES: OnceLock<Vec<Rewrite<BvLang, BvAnalysis>>> = OnceLock::new();
    RULES.get_or_init(|| {
        use egg::rewrite as rw;
        let vx: Var = "?x".parse().expect("var");
        vec![
            // Commutativity (essential for MBA normalization).
            rw!("add-comm"; "(+ ?x ?y)" => "(+ ?y ?x)"),
            rw!("mul-comm"; "(* ?x ?y)" => "(* ?y ?x)"),
            rw!("and-comm"; "(& ?x ?y)" => "(& ?y ?x)"),
            rw!("or-comm"; "(| ?x ?y)" => "(| ?y ?x)"),
            rw!("xor-comm"; "(^ ?x ?y)" => "(^ ?y ?x)"),
            rw!("band-comm"; "(&& ?x ?y)" => "(&& ?y ?x)"),
            rw!("bor-comm"; "(|| ?x ?y)" => "(|| ?y ?x)"),
            rw!("bxor-comm"; "(bxor ?x ?y)" => "(bxor ?y ?x)"),
            // Basic identities & cancellations.
            rw!("add-zero"; "(+ ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("sub-zero"; "(- ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("mul-zero"; "(* ?x ?c)" => { EmitConst { kind: ConstKind::Zero } } if is_const("?c", 0)),
            rw!("mul-one"; "(* ?x ?c)" => "?x" if is_const("?c", 1)),
            rw!("and-zero"; "(& ?x ?c)" => { EmitConst { kind: ConstKind::Zero } } if is_const("?c", 0)),
            rw!("and-ones"; "(& ?x ?c)" => "?x" if is_all_ones("?c")),
            rw!("or-zero"; "(| ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("or-ones"; "(| ?x ?c)" => { EmitConst { kind: ConstKind::AllOnes } } if is_all_ones("?c")),
            rw!("xor-zero"; "(^ ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("xor-ones"; "(^ ?x ?c)" => "(~ ?x)" if is_all_ones("?c")),
            rw!("shl-zero"; "(<< ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("lshr-zero"; "(>>u ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("ashr-zero"; "(>>s ?x ?c)" => "?x" if is_const("?c", 0)),
            rw!("sub-self"; "(- ?x ?x)" => { EmitConst { kind: ConstKind::Zero } }),
            rw!("xor-self"; "(^ ?x ?x)" => { EmitConst { kind: ConstKind::Zero } }),
            rw!("and-self"; "(& ?x ?x)" => "?x"),
            rw!("or-self"; "(| ?x ?x)" => "?x"),
            rw!("and-not"; "(& ?x (~ ?x))" => { EmitConst { kind: ConstKind::Zero } }),
            rw!("or-not"; "(| ?x (~ ?x))" => { EmitConst { kind: ConstKind::AllOnes } }),
            rw!("add-neg"; "(+ ?x (neg ?x))" => { EmitConst { kind: ConstKind::Zero } }),
            rw!("not-not"; "(~ (~ ?x))" => "?x"),
            rw!("neg-neg"; "(neg (neg ?x))" => "?x"),
            rw!("bnot-bnot"; "(! (! ?x))" => "?x"),
            rw!("xor-cancel"; "(^ (^ ?x ?y) ?y)" => "?x"),
            rw!("add-sub-cancel"; "(- (+ ?x ?y) ?y)" => "?x"),
            rw!("sub-add-cancel"; "(+ (- ?x ?y) ?y)" => "?x"),
            rw!("add-neg-sub"; "(+ ?x (neg ?y))" => "(- ?x ?y)"),
            rw!("sub-neg-add"; "(- ?x (neg ?y))" => "(+ ?x ?y)"),
            rw!("neg-not"; "(neg (~ ?x))" => { EmitAddOne { x: vx } }),
            rw!("not-neg"; "(~ (neg ?x))" => { EmitSubOne { x: vx } }),
            rw!("not-add-one"; "(+ (~ ?x) ?c)" => "(neg ?x)" if is_const("?c", 1)),
            // Absorption & bitwise identities.
            rw!("and-or-abs"; "(& ?x (| ?x ?y))" => "?x"),
            rw!("or-and-abs"; "(| ?x (& ?x ?y))" => "?x"),
            rw!("demorgan-or"; "(~ (| (~ ?x) (~ ?y)))" => "(& ?x ?y)"),
            rw!("demorgan-and"; "(~ (& (~ ?x) (~ ?y)))" => "(| ?x ?y)"),
            rw!("xor-not-not"; "(^ (~ ?x) (~ ?y))" => "(^ ?x ?y)"),
            rw!("or-and-not"; "(| (& ?x ?y) (& ?x (~ ?y)))" => "?x"),
            rw!("xor-expand-back"; "(| (& ?x (~ ?y)) (& (~ ?x) ?y))" => "(^ ?x ?y)"),
            rw!("or-not-and"; "(& (| ?x (~ ?y)) ?y)" => "(& ?x ?y)"),
            rw!("xor-and"; "(& (^ ?x ?y) ?x)" => "(& ?x (~ ?y))"),
            // Core MBA identities.
            rw!("mba-or-sub-and"; "(- (| ?x ?y) (& ?x ?y))" => "(^ ?x ?y)"),
            rw!("mba-or-add-and"; "(+ (| ?x ?y) (& ?x ?y))" => "(+ ?x ?y)"),
            rw!("mba-xor-add-and"; "(+ (^ ?x ?y) (& ?x ?y))" => "(| ?x ?y)"),
            rw!("mba-xor-add-2and-mul"; "(+ (^ ?x ?y) (* ?c (& ?x ?y)))" => "(+ ?x ?y)" if is_const("?c", 2)),
            rw!("mba-xor-add-2and-shl"; "(+ (^ ?x ?y) (<< (& ?x ?y) ?c))" => "(+ ?x ?y)" if is_const("?c", 1)),
            rw!("mba-xor-add-and-and"; "(+ (^ ?x ?y) (+ (& ?x ?y) (& ?x ?y)))" => "(+ ?x ?y)"),
            rw!("mba-add-sub-or"; "(- (+ ?x ?y) (| ?x ?y))" => "(& ?x ?y)"),
            rw!("mba-or-sub-y"; "(- (| ?x ?y) ?y)" => "(& ?x (~ ?y))"),
            rw!("mba-x-sub-and"; "(- ?x (& ?x ?y))" => "(& ?x (~ ?y))"),
            rw!("add-self-mul2"; "(+ ?x ?x)" => { EmitMulTwo { x: vx } }),
            rw!("shl1-mul2"; "(<< ?x ?c)" => { EmitMulTwo { x: vx } } if is_const("?c", 1)),
            // Boolean / flag identities.
            rw!("band-self"; "(&& ?x ?x)" => "?x"),
            rw!("bor-self"; "(|| ?x ?x)" => "?x"),
            rw!("band-not"; "(&& ?x (! ?x))" => { EmitConst { kind: ConstKind::Zero } }),
            rw!("bor-not"; "(|| ?x (! ?x))" => { EmitConst { kind: ConstKind::AllOnes } }),
            rw!("b-demorgan-and"; "(! (&& ?x ?y))" => "(|| (! ?x) (! ?y))"),
            rw!("b-demorgan-or"; "(! (|| ?x ?y))" => "(&& (! ?x) (! ?y))"),
            rw!("b-not-eq"; "(! (== ?x ?y))" => "(!= ?x ?y)"),
            rw!("b-not-ne"; "(! (!= ?x ?y))" => "(== ?x ?y)"),
            rw!("b-eq-ne-or"; "(|| (== ?x ?y) (!= ?x ?y))" => { EmitConst { kind: ConstKind::AllOnes } }),
            // Shift & mask.
            rw!("and-mask-dup"; "(& (& ?x ?y) ?y)" => "(& ?x ?y)"),
        ]
    })
}

const MIN_EGRAPH_TREE_NODES: usize = 3;
const EGRAPH_SENTINEL_SECS: u64 = 3_600;

/// Compute the saturating tree [`AstSize`] of `rec` rooted at `root` (matching `egg::AstSize`
/// rather than the memoized DAG slice length `rec.as_ref().len()`).
fn rec_tree_size(rec: &RecExpr<BvLang>, root: Id) -> usize {
    let nodes = rec.as_ref();
    let mut sizes = vec![0usize; nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        let mut total = 1usize;
        for &child in node.children() {
            total = total.saturating_add(sizes[usize::from(child)]);
        }
        sizes[idx] = total;
    }
    sizes[usize::from(root)]
}

pub fn simplify_with_nodes(
    func: &mut MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cfg: &EgraphConfig,
) -> (EgraphResult, usize) {
    let Some(root_bits) = func.expr_bits(root) else {
        return (
            EgraphResult {
                expr: root,
                simplified: false,
                budget_exhausted: false,
                before_cost: 0,
                after_cost: 0,
            },
            1,
        );
    };
    if root_bits == 0 || root_bits > 128 {
        return (
            EgraphResult {
                expr: root,
                simplified: false,
                budget_exhausted: false,
                before_cost: 1,
                after_cost: 1,
            },
            1,
        );
    }

    let mut rec = RecExpr::default();
    let mut opaques: Vec<ExprId> = Vec::new();
    let mut opaque_map: BTreeMap<ExprId, u32> = BTreeMap::new();
    let mut memo: BTreeMap<ExprId, Id> = BTreeMap::new();
    let mut truncated = false;
    let root_id = lower_to_egg(
        func,
        root,
        defs,
        cfg.inline_depth,
        cfg.max_input_nodes,
        &mut rec,
        &mut opaques,
        &mut opaque_map,
        &mut memo,
        &mut truncated,
    );
    let before_dag = rec.as_ref().len();
    let before_cost = rec_tree_size(&rec, root_id);
    if truncated || before_cost < MIN_EGRAPH_TREE_NODES {
        return (
            EgraphResult {
                expr: root,
                simplified: false,
                budget_exhausted: truncated,
                before_cost,
                after_cost: before_cost,
            },
            before_dag.max(1),
        );
    }

    // Use a large sentinel wall-clock ceiling so `egg` stops strictly on deterministic
    // `node_limit`, `iter_limit`, or full saturation regardless of host CPU load.
    let runner = Runner::<BvLang, BvAnalysis>::default()
        .with_node_limit(cfg.node_limit)
        .with_iter_limit(cfg.iter_limit)
        .with_time_limit(Duration::from_secs(EGRAPH_SENTINEL_SECS))
        .with_expr(&rec)
        .run(rules());
    let nodes_used = runner.egraph.total_number_of_nodes().max(before_dag);

    let budget_exhausted = matches!(
        runner.stop_reason,
        Some(StopReason::NodeLimit(_) | StopReason::IterationLimit(_) | StopReason::TimeLimit(_))
    );

    let eclass = runner.egraph.find(runner.roots[0]);
    let extractor = Extractor::new(&runner.egraph, AstSize);
    let (after_cost, best) = extractor.find_best(eclass);

    if after_cost < before_cost {
        let mut built_cache: BTreeMap<Id, ExprId> = BTreeMap::new();
        let last = Id::from(best.as_ref().len() - 1);
        if let Some(new_expr) = rebuild_from_egg(func, &best, last, &opaques, &mut built_cache)
            && func.expr_bits(new_expr) == Some(root_bits)
        {
            return (
                EgraphResult {
                    expr: new_expr,
                    simplified: true,
                    budget_exhausted,
                    before_cost,
                    after_cost,
                },
                nodes_used,
            );
        }
    }

    (
        EgraphResult {
            expr: root,
            simplified: false,
            budget_exhausted,
            before_cost,
            after_cost,
        },
        nodes_used,
    )
}

#[allow(clippy::too_many_arguments)] // HYGIENE: recursive bounded tree conversion state
fn lower_to_egg(
    func: &MidFunc,
    id: ExprId,
    defs: &DefExprMap,
    depth: usize,
    max_nodes: usize,
    rec: &mut RecExpr<BvLang>,
    opaques: &mut Vec<ExprId>,
    opaque_map: &mut BTreeMap<ExprId, u32>,
    memo: &mut BTreeMap<ExprId, Id>,
    truncated: &mut bool,
) -> Id {
    if let Some(&cached) = memo.get(&id) {
        return cached;
    }
    let bits = func.expr_bits(id).unwrap_or(1);
    if rec.as_ref().len() >= max_nodes {
        *truncated = true;
        return add_opaque(bits, id, rec, opaques, opaque_map);
    }
    if bits == 0 || bits > 128 {
        return add_opaque(bits.max(1), id, rec, opaques, opaque_map);
    }
    let res = match &func.exprs[id.index()] {
        PureExpr::Const { value, .. } => rec.add(BvLang::Const(ConstLit {
            bits,
            value: mask_u128(*value, bits),
        })),
        PureExpr::Value(v) => {
            if let Some(&d) = defs.get(v)
                && d != id
            {
                if depth == 0 {
                    *truncated = true;
                    rec.add(BvLang::Sym(SymLit {
                        bits,
                        kind: 0,
                        id: v.0,
                    }))
                } else {
                    lower_to_egg(
                        func,
                        d,
                        defs,
                        depth - 1,
                        max_nodes,
                        rec,
                        opaques,
                        opaque_map,
                        memo,
                        truncated,
                    )
                }
            } else {
                rec.add(BvLang::Sym(SymLit {
                    bits,
                    kind: 0,
                    id: v.0,
                }))
            }
        }
        PureExpr::Unary { op, .. }
            if depth == 0 && matches!(op, UnaryOp::BitNot | UnaryOp::Neg | UnaryOp::BoolNot) =>
        {
            *truncated = true;
            add_opaque(bits, id, rec, opaques, opaque_map)
        }
        PureExpr::Binary { op, .. }
            if depth == 0
                && matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::LShr
                        | BinaryOp::AShr
                        | BinaryOp::BoolAnd
                        | BinaryOp::BoolOr
                        | BinaryOp::BoolXor
                        | BinaryOp::Eq
                        | BinaryOp::Ne
                ) =>
        {
            *truncated = true;
            add_opaque(bits, id, rec, opaques, opaque_map)
        }
        PureExpr::Unary { op, arg, .. } if depth > 0 => {
            let ab = func.expr_bits(*arg).unwrap_or(0);
            let ok_unary = match op {
                UnaryOp::BitNot | UnaryOp::Neg => ab == bits,
                // `BvLang::BoolNot` produces a 1-bit result and `bnot-bnot` rewrites
                // `(! (! x)) => x`, which is only sound on 1-bit booleans.
                UnaryOp::BoolNot => bits == 1 && ab == 1,
                _ => false,
            };
            if ok_unary {
                let a = lower_to_egg(
                    func,
                    *arg,
                    defs,
                    depth - 1,
                    max_nodes,
                    rec,
                    opaques,
                    opaque_map,
                    memo,
                    truncated,
                );
                let node = match op {
                    UnaryOp::BitNot => BvLang::BitNot(a),
                    UnaryOp::Neg => BvLang::Neg(a),
                    UnaryOp::BoolNot => BvLang::BoolNot(a),
                    _ => unreachable!(),
                };
                rec.add(node)
            } else {
                add_opaque(bits, id, rec, opaques, opaque_map)
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } if depth > 0 => {
            let lb = func.expr_bits(*lhs).unwrap_or(0);
            let rb = func.expr_bits(*rhs).unwrap_or(0);
            let ok_same_w = match op {
                BinaryOp::Eq | BinaryOp::Ne => lb == rb && lb > 0 && bits == 1,
                BinaryOp::BoolAnd | BinaryOp::BoolOr | BinaryOp::BoolXor => {
                    lb == 1 && rb == 1 && bits == 1
                }
                _ => lb == rb && lb == bits,
            };
            if ok_same_w
                && matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::LShr
                        | BinaryOp::AShr
                        | BinaryOp::BoolAnd
                        | BinaryOp::BoolOr
                        | BinaryOp::BoolXor
                        | BinaryOp::Eq
                        | BinaryOp::Ne
                )
            {
                let a = lower_to_egg(
                    func,
                    *lhs,
                    defs,
                    depth - 1,
                    max_nodes,
                    rec,
                    opaques,
                    opaque_map,
                    memo,
                    truncated,
                );
                let b = lower_to_egg(
                    func,
                    *rhs,
                    defs,
                    depth - 1,
                    max_nodes,
                    rec,
                    opaques,
                    opaque_map,
                    memo,
                    truncated,
                );
                let node = match op {
                    BinaryOp::Add => BvLang::Add([a, b]),
                    BinaryOp::Sub => BvLang::Sub([a, b]),
                    BinaryOp::Mul => BvLang::Mul([a, b]),
                    BinaryOp::BitAnd => BvLang::BitAnd([a, b]),
                    BinaryOp::BitOr => BvLang::BitOr([a, b]),
                    BinaryOp::BitXor => BvLang::BitXor([a, b]),
                    BinaryOp::Shl => BvLang::Shl([a, b]),
                    BinaryOp::LShr => BvLang::LShr([a, b]),
                    BinaryOp::AShr => BvLang::AShr([a, b]),
                    BinaryOp::BoolAnd => BvLang::BoolAnd([a, b]),
                    BinaryOp::BoolOr => BvLang::BoolOr([a, b]),
                    BinaryOp::BoolXor => BvLang::BoolXor([a, b]),
                    BinaryOp::Eq => BvLang::Eq([a, b]),
                    BinaryOp::Ne => BvLang::Ne([a, b]),
                    _ => unreachable!(),
                };
                rec.add(node)
            } else {
                add_opaque(bits, id, rec, opaques, opaque_map)
            }
        }
        _ => add_opaque(bits, id, rec, opaques, opaque_map),
    };
    memo.insert(id, res);
    res
}

fn add_opaque(
    bits: u16,
    id: ExprId,
    rec: &mut RecExpr<BvLang>,
    opaques: &mut Vec<ExprId>,
    opaque_map: &mut BTreeMap<ExprId, u32>,
) -> Id {
    let idx = if let Some(&existing) = opaque_map.get(&id) {
        existing
    } else {
        let n = opaques.len() as u32;
        opaques.push(id);
        opaque_map.insert(id, n);
        n
    };
    rec.add(BvLang::Sym(SymLit {
        bits,
        kind: 1,
        id: idx,
    }))
}

fn rebuild_from_egg(
    func: &mut MidFunc,
    rec: &RecExpr<BvLang>,
    id: Id,
    opaques: &[ExprId],
    cache: &mut BTreeMap<Id, ExprId>,
) -> Option<ExprId> {
    if let Some(&e) = cache.get(&id) {
        return Some(e);
    }
    let mut work: Vec<(Id, bool)> = vec![(id, false)];
    while let Some((cur, ready)) = work.pop() {
        if cache.contains_key(&cur) {
            continue;
        }
        if !ready {
            work.push((cur, true));
            for &c in rec[cur].children().iter().rev() {
                if !cache.contains_key(&c) {
                    work.push((c, false));
                }
            }
            continue;
        }
        let out = match &rec[cur] {
            BvLang::Const(c) => func.const_expr(c.bits, c.value),
            BvLang::Sym(s) => {
                if s.kind == 0 {
                    func.value_expr(ValueId(s.id))
                } else {
                    *opaques.get(s.id as usize)?
                }
            }
            BvLang::BitNot(a) => {
                let na = cache[a];
                let bits = func.expr_bits(na)?;
                func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::BitNot,
                    bits,
                    arg: na,
                })
            }
            BvLang::Neg(a) => {
                let na = cache[a];
                let bits = func.expr_bits(na)?;
                func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::Neg,
                    bits,
                    arg: na,
                })
            }
            BvLang::BoolNot(a) => {
                let na = cache[a];
                func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::BoolNot,
                    bits: 1,
                    arg: na,
                })
            }
            BvLang::Add([a, b])
            | BvLang::Sub([a, b])
            | BvLang::Mul([a, b])
            | BvLang::BitAnd([a, b])
            | BvLang::BitOr([a, b])
            | BvLang::BitXor([a, b])
            | BvLang::Shl([a, b])
            | BvLang::LShr([a, b])
            | BvLang::AShr([a, b]) => {
                let na = cache[a];
                let nb = cache[b];
                let bits = func.expr_bits(na)?;
                if func.expr_bits(nb)? != bits {
                    return None;
                }
                let op = match &rec[cur] {
                    BvLang::Add(_) => BinaryOp::Add,
                    BvLang::Sub(_) => BinaryOp::Sub,
                    BvLang::Mul(_) => BinaryOp::Mul,
                    BvLang::BitAnd(_) => BinaryOp::BitAnd,
                    BvLang::BitOr(_) => BinaryOp::BitOr,
                    BvLang::BitXor(_) => BinaryOp::BitXor,
                    BvLang::Shl(_) => BinaryOp::Shl,
                    BvLang::LShr(_) => BinaryOp::LShr,
                    _ => BinaryOp::AShr,
                };
                func.alloc_expr(PureExpr::Binary {
                    op,
                    bits,
                    lhs: na,
                    rhs: nb,
                })
            }
            BvLang::BoolAnd([a, b])
            | BvLang::BoolOr([a, b])
            | BvLang::BoolXor([a, b])
            | BvLang::Eq([a, b])
            | BvLang::Ne([a, b]) => {
                let na = cache[a];
                let nb = cache[b];
                let op = match &rec[cur] {
                    BvLang::BoolAnd(_) => BinaryOp::BoolAnd,
                    BvLang::BoolOr(_) => BinaryOp::BoolOr,
                    BvLang::BoolXor(_) => BinaryOp::BoolXor,
                    BvLang::Eq(_) => BinaryOp::Eq,
                    _ => BinaryOp::Ne,
                };
                func.alloc_expr(PureExpr::Binary {
                    op,
                    bits: 1,
                    lhs: na,
                    rhs: nb,
                })
            }
        };
        cache.insert(cur, out);
    }
    cache.get(&id).copied()
}
