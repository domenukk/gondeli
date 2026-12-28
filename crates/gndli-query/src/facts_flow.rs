//! Per-function CFG, SSA, dataflow, call, PLT, indirect-target, and UAF fact extraction.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, FastMap, FastSet, ProgramView, SymbolKind,
    new_fast_map, new_fast_set,
};
use gndli_decomp::{AbiInfo, DecompileOutput};
use gndli_ir::{
    BinaryOp, CallTarget, CastKind, EffectId, EffectOp, ExprId, MidFunc, PureExpr, SlotId, ValueId,
    ValueOrigin,
};
use gndli_sleigh::CompiledIsa;

use crate::datalog::FactStore;
use crate::facts::lookup_ro_string;
use crate::facts_emit::{
    emit_effect_facts, emit_expr_uses, emit_terminator_facts, format_inferred_type,
};
use crate::facts_plt::{
    decode_tail_arg_consts, read_ro_word, resolve_plt_name, tail_free_matches_prior_free,
};
use crate::facts_uaf::emit_post_call_reachability;
use crate::value::Atom;

/// Compact per-function analysis state used during fact extraction.
pub(crate) struct FnCtx<'a> {
    pub(crate) view: &'a ProgramView,
    pub(crate) isa: Option<&'a CompiledIsa>,
    pub(crate) mid: &'a MidFunc,
    def_expr: FastMap<ValueId, ExprId>,
    /// Value -> resolved constant integer/address (via copy/const/slot/GOT propagation).
    const_vals: FastMap<ValueId, u128>,
    /// Value -> resolved stack offset relative to entry SP.
    sp_offsets: FastMap<ValueId, i64>,
    /// Slot -> latest known SSA values stored into it.
    pub(crate) slot_stores: BTreeMap<SlotId, BTreeSet<ValueId>>,
    /// Affine stack offset -> SSA values stored into it (captures unpromoted/volatile locals).
    pub(crate) stack_off_stores: BTreeMap<i64, BTreeSet<ValueId>>,
    /// Resolved symbol address for known values loaded from GOT or volatile function pointers.
    sym_vals: FastMap<ValueId, (String, Address)>,
    /// Resolved relocation target symbol name indexed by GOT/reloc address.
    reloc_names: FastMap<Address, String>,
    /// Effects covered by a `LoadGuard`.
    pub(crate) guarded_effects: FastSet<EffectId>,
}

pub(crate) fn extract_function_facts(
    view: &ProgramView,
    isa: Option<&CompiledIsa>,
    mid: &MidFunc,
    decomp: Option<&DecompileOutput>,
    string_cache: &mut FastMap<Address, String>,
    store: &mut FactStore,
) {
    let mut ctx = FnCtx::new(view, isa, mid);
    ctx.precompute();
    let fn_addr = mid.entry_addr;

    // 1. Decompiler metrics (when available).
    if let Some(out) = decomp {
        let _ins = store.insert_fact(
            "metric",
            vec![
                Atom::Addr(fn_addr),
                Atom::Uint(u128::from(out.metrics.goto_count)),
                Atom::Uint(u128::from(out.metrics.loc)),
                Atom::Uint(u128::from(out.metrics.cyclomatic_complexity)),
                Atom::Uint(u128::from(out.metrics.void_ptr_deref_count)),
                Atom::Bool(out.metrics.collapsed_empty),
            ],
        );
    }

    // 2. Stack slots.
    for slot in &mid.slots {
        let _ins = store.insert_fact(
            "stack_slot",
            vec![
                Atom::Addr(fn_addr),
                Atom::Uint(u128::from(slot.id.0)),
                Atom::Int(i128::from(slot.stack_offset)),
                Atom::Uint(u128::from(slot.size)),
                Atom::Bool(slot.escaped),
            ],
        );
    }

    // 3. Value types and entry defs (params / live-ins).
    let entry_bb = mid.entry.0;
    for (idx, info) in mid.values.iter().enumerate() {
        let vid = ValueId(idx as u32);
        let _t = store.insert_fact(
            "type_of",
            vec![
                Atom::Addr(fn_addr),
                Atom::Uint(u128::from(vid.0)),
                Atom::Str(format_inferred_type(&info.ty)),
            ],
        );
        match info.origin {
            ValueOrigin::Param(_) => {
                let _d = store.insert_fact(
                    "def",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(vid.0)),
                        Atom::Uint(u128::from(entry_bb)),
                        Atom::Str("param".to_string()),
                    ],
                );
            }
            ValueOrigin::LiveIn(_) => {
                let _d = store.insert_fact(
                    "def",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(vid.0)),
                        Atom::Uint(u128::from(entry_bb)),
                        Atom::Str("live_in".to_string()),
                    ],
                );
            }
            _ => {}
        }
    }

    // 4. Blocks, CFG edges, phis, effects, calls, loads, stores, userops.
    let mut visited_exprs = new_fast_set();
    for (&bb_id, block) in &mid.blocks {
        let _b = store.insert_fact(
            "block",
            vec![
                Atom::Addr(fn_addr),
                Atom::Uint(u128::from(bb_id.0)),
                Atom::Addr(block.origin_range.start_addr()),
                Atom::Addr(block.origin_range.end_addr()),
            ],
        );
        emit_terminator_facts(
            &ctx,
            bb_id,
            &block.term,
            block.origin_range.start_addr(),
            string_cache,
            store,
        );
        for phi in &block.phis {
            let _d = store.insert_fact(
                "def",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Uint(u128::from(phi.dst.0)),
                    Atom::Uint(u128::from(bb_id.0)),
                    Atom::Str("phi".to_string()),
                ],
            );
            for &(_, inc) in &phi.incoming {
                let _u = store.insert_fact(
                    "use_val",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(inc.0)),
                        Atom::Uint(u128::from(bb_id.0)),
                    ],
                );
                let _df = store.insert_fact(
                    "dataflow",
                    vec![
                        Atom::Addr(fn_addr),
                        Atom::Uint(u128::from(inc.0)),
                        Atom::Uint(u128::from(phi.dst.0)),
                    ],
                );
            }
        }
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
                emit_expr_uses(mid, root, &mut visited_exprs, bb_id, store);
            });
            emit_effect_facts(&ctx, bb_id, eid, eff, site, string_cache, store);
        }
        block.term.for_each_expr(|root| {
            emit_expr_uses(mid, root, &mut visited_exprs, bb_id, store);
        });
    }

    // 5. Intra-procedural `call_after_call` and reachable `use_after_call` (for CWE-416).
    emit_post_call_reachability(&ctx, store);
}

impl<'a> FnCtx<'a> {
    fn new(view: &'a ProgramView, isa: Option<&'a CompiledIsa>, mid: &'a MidFunc) -> Self {
        let mut reloc_names = new_fast_map();
        for reloc in view.relocations() {
            if let Some(sid) = reloc.target_symbol
                && let Some(sym) = view.symbol(sid)
                && !sym.name.is_empty()
            {
                reloc_names.insert(reloc.addr, sym.name.clone());
            }
        }
        let mut guarded_effects = new_fast_set();
        for g in &mid.load_guards {
            guarded_effects.insert(g.effect);
        }
        Self {
            view,
            isa,
            mid,
            def_expr: new_fast_map(),
            const_vals: new_fast_map(),
            sp_offsets: new_fast_map(),
            slot_stores: BTreeMap::new(),
            stack_off_stores: BTreeMap::new(),
            sym_vals: new_fast_map(),
            reloc_names,
            guarded_effects,
        }
    }

    fn precompute(&mut self) {
        // Seed entry stack pointer offset at 0.
        for (idx, info) in self.mid.values.iter().enumerate() {
            let vid = ValueId(idx as u32);
            if matches!(info.origin, ValueOrigin::LiveIn(_))
                && self.mid.sp_reg.is_some()
                && info.source == self.mid.sp_reg
            {
                self.sp_offsets.insert(vid, 0);
            }
        }

        // Fixed-point propagate constants, affine SP offsets, slot stores, and GOT/symbol ptrs.
        let mut slot_consts: FastMap<SlotId, u128> = new_fast_map();
        let mut slot_syms: FastMap<SlotId, (String, Address)> = new_fast_map();
        let mut stack_off_consts: FastMap<i64, u128> = new_fast_map();
        let mut stack_off_syms: FastMap<i64, (String, Address)> = new_fast_map();

        for _iter in 0..4 {
            let mut changed = false;
            for block in self.mid.blocks.values() {
                for &eid in &block.effects {
                    let Some(eff) = self.mid.effects.get(eid.index()) else {
                        continue;
                    };
                    match eff {
                        EffectOp::Assign { dst, expr } => {
                            self.def_expr.insert(*dst, *expr);
                            if let Some(c) = self.eval_const(*expr, 0)
                                && self.const_vals.insert(*dst, c) != Some(c)
                            {
                                changed = true;
                            }
                            if let Some(off) = self.eval_sp_offset(*expr, 0)
                                && self.sp_offsets.insert(*dst, off) != Some(off)
                            {
                                changed = true;
                            }
                            if let Some(sym) = self.eval_sym_ptr(*expr, 0)
                                && self.sym_vals.insert(*dst, sym.clone()).as_ref() != Some(&sym)
                            {
                                changed = true;
                            }
                        }
                        EffectOp::StoreSlot { slot, val, .. } => {
                            let vals = collect_direct_vals(self.mid, *val);
                            let entry = self.slot_stores.entry(*slot).or_default();
                            for v in vals {
                                let _ins = entry.insert(v);
                            }
                            if let Some(c) = self.eval_const(*val, 0) {
                                slot_consts.insert(*slot, c);
                            } else {
                                slot_consts.remove(slot);
                            }
                            if let Some(sym) = self.eval_sym_ptr(*val, 0) {
                                slot_syms.insert(*slot, sym);
                            } else {
                                slot_syms.remove(slot);
                            }
                        }
                        EffectOp::LoadSlot { dst, slot, .. } => {
                            if let Some(&c) = slot_consts.get(slot)
                                && self.slot_stores.get(slot).is_none_or(|s| s.len() <= 1)
                                && self.const_vals.insert(*dst, c) != Some(c)
                            {
                                changed = true;
                            }
                            if let Some(sym) = slot_syms.get(slot).cloned()
                                && self.sym_vals.insert(*dst, sym.clone()).as_ref() != Some(&sym)
                            {
                                changed = true;
                            }
                        }
                        EffectOp::Store { addr, val, .. } => {
                            if let Some(off) = self.eval_sp_offset(*addr, 0) {
                                let vals = collect_direct_vals(self.mid, *val);
                                let entry = self.stack_off_stores.entry(off).or_default();
                                for v in vals {
                                    let _ins = entry.insert(v);
                                }
                                if let Some(c) = self.eval_const(*val, 0) {
                                    stack_off_consts.insert(off, c);
                                }
                                if let Some(sym) = self.eval_sym_ptr(*val, 0) {
                                    stack_off_syms.insert(off, sym);
                                }
                            }
                        }
                        EffectOp::Load {
                            dst, addr, size, ..
                        } => {
                            if let Some(off) = self.eval_sp_offset(*addr, 0) {
                                if let Some(sym) = stack_off_syms.get(&off).cloned()
                                    && self.sym_vals.insert(*dst, sym.clone()).as_ref()
                                        != Some(&sym)
                                {
                                    changed = true;
                                }
                                if let Some(&c) = stack_off_consts.get(&off)
                                    && self.stack_off_stores.get(&off).is_none_or(|s| s.len() <= 1)
                                    && self.const_vals.insert(*dst, c) != Some(c)
                                {
                                    changed = true;
                                }
                            }
                            // Load from a GOT slot with a known relocation resolves the target symbol.
                            if let Some(target_c) = self.eval_const(*addr, 0)
                                && let Ok(off) = u64::try_from(target_c)
                            {
                                let target_addr = Address::new(self.mid.default_space, off);
                                if let Some(name) = self.reloc_names.get(&target_addr).cloned() {
                                    let sym = (name, target_addr);
                                    if self.sym_vals.insert(*dst, sym.clone()).as_ref()
                                        != Some(&sym)
                                    {
                                        changed = true;
                                    }
                                } else if let Some(word) = self.read_ro_word(target_addr, *size) {
                                    // Constant-fold 4/8-byte loads from non-writable literal pools
                                    // (e.g. ARM/Thumb-2 PC-relative `.word` GOT/string offsets).
                                    if self.const_vals.insert(*dst, word) != Some(word) {
                                        changed = true;
                                    }
                                    if let Ok(woff) = u64::try_from(word) {
                                        let wa = Address::new(self.mid.default_space, woff);
                                        let resolved = self.resolve_addr_name(wa).or_else(|| {
                                            self.resolve_addr_name(Address::new(
                                                self.mid.default_space,
                                                woff & !1,
                                            ))
                                        });
                                        if let Some(name) = resolved {
                                            let sym = (name, wa);
                                            if self.sym_vals.insert(*dst, sym.clone()).as_ref()
                                                != Some(&sym)
                                            {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        EffectOp::Call { .. } | EffectOp::CallOther { .. } | EffectOp::Nop => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    pub(crate) fn eval_const(&self, id: ExprId, depth: usize) -> Option<u128> {
        if depth > 16 {
            return None;
        }
        match self.mid.exprs.get(id.index())? {
            PureExpr::Const { value, bits } => Some(gndli_ir::mask_u128(*value, *bits)),
            PureExpr::GlobalAddr { addr, .. } => Some(u128::from(addr.offset)),
            PureExpr::Value(v) => self.const_vals.get(v).copied(),
            PureExpr::Cast {
                src, kind, bits, ..
            } => {
                let c = self.eval_const(*src, depth + 1)?;
                let sb = self.mid.expr_bits(*src)?;
                match kind {
                    CastKind::ZExt
                    | CastKind::Trunc
                    | CastKind::Bitcast
                    | CastKind::IntToPtr
                    | CastKind::PtrToInt => Some(gndli_ir::mask_u128(c, *bits)),
                    CastKind::SExt => Some(gndli_ir::mask_u128(
                        gndli_ir::sext_u128(c, sb) as u128,
                        *bits,
                    )),
                    _ => None,
                }
            }
            PureExpr::Extract { low_bit, bits, src } => {
                let c = self.eval_const(*src, depth + 1)?;
                if *low_bit >= 128 {
                    Some(0)
                } else {
                    Some(gndli_ir::mask_u128(c >> low_bit, *bits))
                }
            }
            PureExpr::Binary { op, bits, lhs, rhs } => {
                let l = self.eval_const(*lhs, depth + 1)?;
                let r = self.eval_const(*rhs, depth + 1)?;
                let res = match op {
                    BinaryOp::Add => l.wrapping_add(r),
                    BinaryOp::Sub => l.wrapping_sub(r),
                    BinaryOp::BitAnd => l & r,
                    BinaryOp::BitOr => l | r,
                    BinaryOp::BitXor => l ^ r,
                    BinaryOp::Shl => {
                        if r >= 128 {
                            0
                        } else {
                            l.wrapping_shl(r as u32)
                        }
                    }
                    _ => return None,
                };
                Some(gndli_ir::mask_u128(res, *bits))
            }
            PureExpr::PtrSub { base, offset, .. } => {
                let b = self.eval_const(*base, depth + 1)?;
                Some(b.wrapping_add(i128::from(*offset) as u128))
            }
            _ => None,
        }
    }

    pub(crate) fn eval_sp_offset(&self, id: ExprId, depth: usize) -> Option<i64> {
        if depth > 16 {
            return None;
        }
        match self.mid.exprs.get(id.index())? {
            PureExpr::AddrOf { slot, .. } => {
                self.mid.slots.get(slot.index()).map(|s| s.stack_offset)
            }
            PureExpr::Value(v) => self.sp_offsets.get(v).copied(),
            PureExpr::Cast {
                src,
                kind: CastKind::Bitcast | CastKind::IntToPtr | CastKind::PtrToInt | CastKind::ZExt,
                ..
            } => self.eval_sp_offset(*src, depth + 1),
            PureExpr::PtrSub { base, offset, .. } => {
                let b = self.eval_sp_offset(*base, depth + 1)?;
                b.checked_add(*offset)
            }
            PureExpr::Binary { op, lhs, rhs, .. } => match op {
                BinaryOp::Add => {
                    if let (Some(b), Some(c)) = (
                        self.eval_sp_offset(*lhs, depth + 1),
                        self.eval_const(*rhs, depth + 1),
                    ) {
                        b.checked_add(c as i64)
                    } else if let (Some(c), Some(b)) = (
                        self.eval_const(*lhs, depth + 1),
                        self.eval_sp_offset(*rhs, depth + 1),
                    ) {
                        b.checked_add(c as i64)
                    } else {
                        None
                    }
                }
                BinaryOp::Sub => {
                    let b = self.eval_sp_offset(*lhs, depth + 1)?;
                    let c = self.eval_const(*rhs, depth + 1)?;
                    b.checked_sub(c as i64)
                }
                BinaryOp::BitAnd => self.eval_sp_offset(*lhs, depth + 1),
                _ => None,
            },
            _ => None,
        }
    }

    fn eval_sym_ptr(&self, id: ExprId, depth: usize) -> Option<(String, Address)> {
        if depth > 12 {
            return None;
        }
        match self.mid.exprs.get(id.index())? {
            PureExpr::GlobalAddr { addr, .. } => self.resolve_addr_name(*addr).map(|n| (n, *addr)),
            PureExpr::Const { value, bits } if *bits >= 32 => {
                let off = u64::try_from(*value).ok()?; // HYGIENE: u128 constant outside u64 cannot be an address
                let addr = Address::new(self.mid.default_space, off);
                self.resolve_addr_name(addr).map(|n| (n, addr))
            }
            PureExpr::Value(v) => self.sym_vals.get(v).cloned(),
            PureExpr::Cast { src, .. } | PureExpr::Extract { src, .. } => {
                self.eval_sym_ptr(*src, depth + 1)
            }
            PureExpr::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
                ..
            } => {
                if let Some(m) = self.eval_const(*rhs, depth + 1)
                    && (m & !3u128) != 0
                {
                    self.eval_sym_ptr(*lhs, depth + 1)
                } else if let Some(m) = self.eval_const(*lhs, depth + 1)
                    && (m & !3u128) != 0
                {
                    self.eval_sym_ptr(*rhs, depth + 1)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn read_ro_word(&self, addr: Address, size: u32) -> Option<u128> {
        read_ro_word(self.view, addr, size)
    }

    pub(crate) fn resolve_addr_name(&self, addr: Address) -> Option<String> {
        if let Some(f) = self.view.function_at(addr)
            && !is_mapping_name(&f.name)
            && !f.name.is_empty()
        {
            return Some(f.name.clone());
        }
        for sym in self.view.symbols_at(addr) {
            if !sym.name.is_empty()
                && !is_mapping_name(&sym.name)
                && matches!(
                    sym.kind,
                    SymbolKind::Function
                        | SymbolKind::Import
                        | SymbolKind::Export
                        | SymbolKind::Unknown
                )
            {
                return Some(sym.name.clone());
            }
        }
        if let Some(name) = self.reloc_names.get(&addr) {
            return Some(name.clone());
        }
        self.resolve_plt_name(addr)
    }

    pub(crate) fn resolve_plt_name(&self, addr: Address) -> Option<String> {
        let isa = self.isa?;
        resolve_plt_name(self.view, isa, &self.reloc_names, addr)
    }

    /// Strip a leading AArch64 `hiddenret` (`x8`/`w8`) scratch register that `gndli-ir` inserts
    /// at index 0 of `EffectOp::Call::args` whenever `x8` was written before a call.
    pub(crate) fn strip_hiddenret_arg<'b>(
        &self,
        bb_id: BlockId,
        site: Address,
        args: &'b [ExprId],
    ) -> &'b [ExprId] {
        let Some(isa) = self.isa else {
            return args;
        };
        if isa.info().arch != ArchId::Aarch64 {
            return args;
        }
        let Some(&first) = args.first() else {
            return args;
        };
        if let Some(PureExpr::Value(vid)) = self.mid.exprs.get(first.index())
            && let Some(vn) = self.mid.values.get(vid.index()).and_then(|v| v.source)
            && let Some(x8) = isa.info().registers.varnode_by_name("x8")
            && vn.space == x8.space
            && vn.offset == x8.offset
        {
            return &args[1..];
        }
        // When `gndli-ir` folded `x8` (`hiddenret`) into a non-`Value` expression (const/stack),
        // confirm directly against the raw decoded `x0` value right before `site` so a real
        // `printf(buf, "literal")` is never misclassified as shifted.
        if args.len() >= 2
            && let Some(c1) = self.eval_const(args[1], 0)
            && let Some(block) = self.mid.blocks.get(&bb_id)
            && site.offset > block.origin_range.start
            && site.offset <= block.origin_range.end
            && let Ok(prefix) = AddrRange::new(site.space, block.origin_range.start, site.offset)
        {
            let raw = decode_tail_arg_consts(self.view, isa, &[prefix]);
            if raw.get(&0).copied() == Some(c1) && self.eval_const(first, 0) != Some(c1) {
                return &args[1..];
            }
        }
        args
    }

    /// Recover constant integer/pointer values assigned to ABI argument registers along `bb_id`
    /// (and its unique predecessor for PLT stub blocks) from raw bytes when `gndli-ir` DCE'd them.
    pub(crate) fn tail_arg_consts(&self, bb_id: BlockId) -> BTreeMap<usize, u128> {
        let Some(isa) = self.isa else {
            return BTreeMap::new();
        };
        let ranges = self.tail_block_ranges(bb_id);
        decode_tail_arg_consts(self.view, isa, &ranges)
    }

    pub(crate) fn tail_free_is_double(&self, free_site: Address, path: &[BlockId]) -> bool {
        const MAX_TAIL_PATH_BLOCKS: usize = 8;
        let Some(isa) = self.isa else {
            return false;
        };
        if path.is_empty() || path.len() > MAX_TAIL_PATH_BLOCKS {
            return false;
        }
        let mut ranges: Vec<AddrRange> = Vec::with_capacity(path.len());
        for &bb in path {
            let Some(block) = self.mid.blocks.get(&bb) else {
                return false;
            };
            if !ranges.contains(&block.origin_range) {
                ranges.push(block.origin_range);
            }
        }
        tail_free_matches_prior_free(self.view, isa, &ranges, free_site)
    }

    fn tail_block_ranges(&self, bb_id: BlockId) -> Vec<AddrRange> {
        let mut ranges = Vec::new();
        let preds = self.mid.predecessors();
        if let Some(ps) = preds.get(&bb_id)
            && ps.len() == 1
            && let Some(pb) = self.mid.blocks.get(&ps[0])
        {
            ranges.push(pb.origin_range);
        }
        if let Some(b) = self.mid.blocks.get(&bb_id) {
            ranges.push(b.origin_range);
        }
        ranges
    }

    pub(crate) fn resolve_tail_call(
        &self,
        target_expr: ExprId,
        site: Address,
    ) -> Option<(String, Address)> {
        let (raw, addr, resolved) =
            self.resolve_call_target(&CallTarget::Indirect(target_expr), site);
        if resolved {
            return Some((raw, addr));
        }
        if let Some(name) = self.resolve_plt_name(site) {
            return Some((name, site));
        }
        if site != self.mid.entry_addr
            && let Some(name) = self.resolve_addr_name(site)
        {
            return Some((name, site));
        }
        None
    }

    /// Collect the latest `ExprId` written to each integer ABI argument register reaching the
    /// terminator of `bb_id` (falling back to a unique predecessor for inlined PLT stub blocks).
    pub(crate) fn latest_abi_arg_exprs(&self, bb_id: BlockId) -> BTreeMap<usize, ExprId> {
        let mut out = BTreeMap::new();
        let Some(isa) = self.isa else {
            return out;
        };
        let abi = AbiInfo::from_isa(isa, None);
        let arg_vns: Vec<(usize, AddressSpaceId, u64)> = abi
            .int_arg_regs
            .iter()
            .enumerate()
            .filter_map(|(idx, name)| {
                isa.info()
                    .registers
                    .varnode_by_name(name)
                    .map(|vn| (idx, vn.space, vn.offset))
            })
            .collect();
        let preds = self.mid.predecessors();
        let mut blocks_to_scan = vec![bb_id];
        if let Some(ps) = preds.get(&bb_id)
            && ps.len() == 1
        {
            blocks_to_scan.insert(0, ps[0]);
        }
        for scan_bb in blocks_to_scan {
            let Some(block) = self.mid.blocks.get(&scan_bb) else {
                continue;
            };
            for &eid in &block.effects {
                if let Some(EffectOp::Assign { dst, expr }) = self.mid.effects.get(eid.index())
                    && let Some(info) = self.mid.values.get(dst.index())
                    && let Some(vn) = info.source
                {
                    for &(idx, sp, off) in &arg_vns {
                        if vn.space == sp && vn.offset == off {
                            out.insert(idx, *expr);
                        }
                    }
                }
            }
        }
        out
    }

    pub(crate) fn resolve_call_target(
        &self,
        target: &CallTarget,
        site: Address,
    ) -> (String, Address, bool) {
        match target {
            CallTarget::Direct(addr) => {
                let name = self
                    .resolve_addr_name(*addr)
                    .unwrap_or_else(|| format!("sub_{:x}", addr.offset));
                (name, *addr, true)
            }
            CallTarget::Indirect(expr) => {
                let edges = self.view.indirect_edges_from(site);
                if let Some(edge) = edges.first() {
                    let name = self
                        .resolve_addr_name(edge.to)
                        .unwrap_or_else(|| format!("sub_{:x}", edge.to.offset));
                    return (name, edge.to, true);
                }
                if let Some((name, addr)) = self.eval_sym_ptr(*expr, 0) {
                    return (name, addr, true);
                }
                ("<indirect>".to_string(), Address::default(), false)
            }
        }
    }

    pub(crate) fn classify_arg(
        &self,
        expr_id: ExprId,
        string_cache: &mut FastMap<Address, String>,
    ) -> (bool, u128, &'static str, String, Option<u32>) {
        if let Some((slot_id, delta)) = self.direct_stack_slot_offset(expr_id, 0) {
            let size = self.mid.slots.get(slot_id.index()).and_then(|s| {
                let eff_off = s.stack_offset.checked_add(delta)?;
                if !s.escaped && delta == 0 {
                    Some(s.size)
                } else if !s.escaped && delta > 0 {
                    let rem = i64::from(s.size).checked_sub(delta)?;
                    if rem > 0 {
                        // HYGIENE: rem bounded by 1..=u32::MAX
                        u32::try_from(rem).ok()
                    } else {
                        None
                    }
                } else {
                    self.infer_stack_span_at(eff_off)
                }
            });
            return (false, 0, "stack_addr", String::new(), size);
        }
        if let Some(off) = self.eval_sp_offset(expr_id, 0) {
            let size = self.infer_stack_span_at(off);
            return (false, 0, "stack_addr", String::new(), size);
        }
        if let Some(c) = self.eval_const(expr_id, 0) {
            if let Ok(off) = u64::try_from(c) {
                let addr = Address::new(self.mid.default_space, off);
                if let Some(s) = lookup_ro_string(self.view, addr, string_cache) {
                    return (true, c, "const_str", s, None);
                }
                if matches!(
                    self.mid.exprs.get(expr_id.index()),
                    Some(PureExpr::GlobalAddr { .. })
                ) {
                    return (true, c, "global", String::new(), None);
                }
            }
            return (true, c, "const", String::new(), None);
        }
        if let Some(PureExpr::Value(vid)) = self.mid.exprs.get(expr_id.index()) {
            let origin = self.mid.values.get(vid.index()).map(|v| v.origin);
            let kind = match origin {
                Some(ValueOrigin::Param(_)) => "param",
                Some(ValueOrigin::CallRet { .. }) => "call_ret",
                Some(ValueOrigin::LiveIn(_)) => "param",
                Some(ValueOrigin::Effect(_)) => "expr",
                Some(ValueOrigin::Phi(_)) => "expr",
                Some(ValueOrigin::Synthetic) | None => "unknown",
            };
            return (false, 0, kind, String::new(), None);
        }
        if matches!(
            self.mid.exprs.get(expr_id.index()),
            Some(PureExpr::Unknown { .. })
        ) {
            return (false, 0, "unknown", String::new(), None);
        }
        (false, 0, "expr", String::new(), None)
    }

    fn direct_stack_slot_offset(&self, id: ExprId, depth: usize) -> Option<(SlotId, i64)> {
        if depth > 16 {
            return None;
        }
        match self.mid.exprs.get(id.index())? {
            PureExpr::AddrOf { slot, .. } => Some((*slot, 0)),
            PureExpr::Cast { src, .. } => self.direct_stack_slot_offset(*src, depth + 1),
            PureExpr::PtrSub { base, offset, .. } => {
                let (slot, d) = self.direct_stack_slot_offset(*base, depth + 1)?;
                Some((slot, d.checked_add(*offset)?))
            }
            PureExpr::Binary { op, lhs, rhs, .. } => match op {
                BinaryOp::Add => {
                    if let (Some((slot, d)), Some(c)) = (
                        self.direct_stack_slot_offset(*lhs, depth + 1),
                        self.eval_const(*rhs, depth + 1),
                    ) {
                        Some((slot, d.checked_add(c as i64)?))
                    } else if let (Some(c), Some((slot, d))) = (
                        self.eval_const(*lhs, depth + 1),
                        self.direct_stack_slot_offset(*rhs, depth + 1),
                    ) {
                        Some((slot, d.checked_add(c as i64)?))
                    } else {
                        None
                    }
                }
                BinaryOp::Sub => {
                    let (slot, d) = self.direct_stack_slot_offset(*lhs, depth + 1)?;
                    let c = self.eval_const(*rhs, depth + 1)?;
                    Some((slot, d.checked_sub(c as i64)?))
                }
                _ => None,
            },
            PureExpr::Value(v) => {
                let def = self.def_expr.get(v).copied()?;
                self.direct_stack_slot_offset(def, depth + 1)
            }
            _ => None,
        }
    }

    fn infer_stack_span_at(&self, off: i64) -> Option<u32> {
        if let Some(slot) = self
            .mid
            .slots
            .iter()
            .find(|s| s.stack_offset == off && !s.escaped)
        {
            return Some(slot.size);
        }
        // For escaped array buffers, `SlotInfo.size` is typically the scalar element width (e.g. 1).
        // Estimate the contiguous frame span from `off` to the next higher *non-escaped* slot or 0.
        if off < 0 {
            let next = self
                .mid
                .slots
                .iter()
                .filter(|s| !s.escaped && s.stack_offset > off)
                .map(|s| s.stack_offset)
                .min()
                .unwrap_or(0);
            let diff = next.checked_sub(off)?;
            if diff > 0 && diff <= 65_536 {
                return u32::try_from(diff).ok(); // HYGIENE: diff bounded by 1..=65536
            }
        }
        None
    }

    pub(crate) fn is_stack_expr(&self, id: ExprId) -> bool {
        self.direct_stack_slot_offset(id, 0).is_some() || self.eval_sp_offset(id, 0).is_some()
    }
}

fn is_mapping_name(name: &str) -> bool {
    matches!(name, "$a" | "$t" | "$d" | "$x")
        || name.starts_with("$a.")
        || name.starts_with("$t.")
        || name.starts_with("$d.")
        || name.starts_with("$x.")
}

pub(crate) fn collect_direct_vals(mid: &MidFunc, root: ExprId) -> BTreeSet<ValueId> {
    let mut out = BTreeSet::new();
    let mut stack = vec![root];
    let mut seen = new_fast_set();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(expr) = mid.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Value(v) = expr {
            out.insert(*v);
        }
        expr.for_each_child(|c| stack.push(c));
    }
    out
}
