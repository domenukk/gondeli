//! Branchless flat and event-driven dirty-bitset combinational evaluators for [`super::RtlSim`].

#![forbid(unsafe_code)]

use super::ecp5_cells::{
    Ccu2cOp, Dpr16x4Cell, FAST_SPECIAL_TAG, FAST_WIRE_TABLE_LEN, FastCcu2c16, FastOp16, FastOp32,
    FastOpKind, Mult18x18Cell, TristateNet, WireId, eval_ccu2c_notify, eval_ccu2c16_notify,
};
use super::sim::CombinationalLoopHook;
use super::sim_dirty::{
    COMB_INLINE_INDEX_MASK, COMB_INLINE_MULTI_TAG, COMB_INLINE_NONE, DirtyTargets,
    FAST_BITSET_L0_LEN, FAST_BITSET_L1_LEN, NonCombDirtyTargets, WIRE_FLAG_NON_COMB_MASK,
    WireFanout, notify_wire_changed, notify_wire_non_comb, notify_wire_non_comb_if_any,
};

const WORD_BITS_SHIFT: usize = 6;
const WORD_BITS_MASK: usize = 63;
const FAST_L0_INDEX_MASK: usize = FAST_BITSET_L0_LEN - 1;
const FAST_L1_INDEX_MASK: usize = FAST_BITSET_L1_LEN - 1;

/// Compiled descriptor for a single cyclic strongly connected component (e.g., ring oscillator).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoopScc {
    pub loop_id: u32,
    pub rep_wire: WireId,
    pub rep_wire_valid: bool,
    pub exec_op_idx: u32,
    pub ops_start: u32,
    pub ops_len: u32,
}

/// Topologically ordered condensed execution ops (`u16` zero-bounds-check fast path or `u32`).
#[derive(Clone, Debug)]
pub(crate) enum FastExecOps {
    U16 {
        ops: Vec<FastOp16>,
        ccu2cs: Vec<FastCcu2c16>,
    },
    U32 {
        ops: Vec<FastOp32>,
    },
}

impl FastExecOps {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::U16 { ops, .. } => ops.len(),
            Self::U32 { ops } => ops.len(),
        }
    }
}

/// Read-only cell tables and configuration borrowed during combinational evaluation.
pub(crate) struct CombEvalCtx<'a> {
    pub ccu2cs: &'a [Ccu2cOp],
    pub dprams: &'a [Dpr16x4Cell],
    pub mults: &'a [Mult18x18Cell],
    pub tristates: &'a [TristateNet],
    pub loop_sccs: &'a [LoopScc],
    pub loop_ops: &'a [FastOp32],
    pub fanout: &'a WireFanout,
    pub sink_wire: WireId,
    pub max_delta: u32,
    pub cycles: u64,
    pub active_l1_words: usize,
}

/// Mutable state for cyclic SCC evaluation (settled flags + optional hook).
pub(crate) struct LoopRuntime<'a> {
    pub settled: &'a mut [bool],
    pub hook: &'a mut Option<Box<dyn CombinationalLoopHook>>,
}

struct FastTables<'a> {
    ops: &'a [FastOp16],
    ccu2cs: &'a [FastCcu2c16],
    inline_arr: &'a [u32; FAST_WIRE_TABLE_LEN],
    flag_arr: &'a [u8; FAST_WIRE_TABLE_LEN],
}

/// Evaluate only combinational nodes marked dirty in `dst` in strict ascending topological order.
///
/// Returns `true` if any wire inside a cyclic SCC changed during this pass.
pub(crate) fn eval_dirty_pass(
    exec: &FastExecOps,
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
) -> bool {
    match exec {
        FastExecOps::U16 { ops, ccu2cs } => {
            if let (Ok(wire_arr), Ok(inline_arr), Ok(flag_arr), Ok(l0_arr), Ok(l1_arr)) = (
                <&mut [u8; FAST_WIRE_TABLE_LEN]>::try_from(&mut wires[..FAST_WIRE_TABLE_LEN]),
                <&[u32; FAST_WIRE_TABLE_LEN]>::try_from(
                    &ctx.fanout.comb_inline[..FAST_WIRE_TABLE_LEN],
                ),
                <&[u8; FAST_WIRE_TABLE_LEN]>::try_from(&ctx.fanout.flags[..FAST_WIRE_TABLE_LEN]),
                <&mut [u64; FAST_BITSET_L0_LEN]>::try_from(&mut dst.dirty_l0[..FAST_BITSET_L0_LEN]),
                <&mut [u64; FAST_BITSET_L1_LEN]>::try_from(&mut dst.dirty_l1[..FAST_BITSET_L1_LEN]),
            ) {
                let tables = FastTables {
                    ops,
                    ccu2cs,
                    inline_arr,
                    flag_arr,
                };
                eval_dirty_u16_fast(
                    &tables,
                    wire_arr,
                    l0_arr,
                    l1_arr,
                    ctx,
                    &mut dst.non_comb,
                    loops,
                )
            } else {
                false
            }
        }
        FastExecOps::U32 { ops } => eval_dirty_u32(ops, wires, ctx, dst, loops),
    }
}

/// Evaluate every combinational node once in strict topological order and notify non-comb targets.
///
/// Returns `true` if any wire inside a cyclic SCC changed during this pass.
pub(crate) fn eval_full_pass(
    exec: &FastExecOps,
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
) -> bool {
    dst.dirty_l0.fill(0);
    dst.dirty_l1.fill(0);
    match exec {
        FastExecOps::U16 { ops, ccu2cs } => {
            if let Ok(wire_arr) =
                <&mut [u8; FAST_WIRE_TABLE_LEN]>::try_from(&mut wires[..FAST_WIRE_TABLE_LEN])
            {
                eval_full_u16(ops, ccu2cs, wire_arr, ctx, dst, loops)
            } else {
                false
            }
        }
        FastExecOps::U32 { ops } => eval_full_u32(ops, wires, ctx, dst, loops),
    }
}

#[inline(always)]
fn set_fast_bit(
    l0: &mut [u64; FAST_BITSET_L0_LEN],
    l1: &mut [u64; FAST_BITSET_L1_LEN],
    op_idx: u32,
) {
    let word = ((op_idx as usize) >> WORD_BITS_SHIFT) & FAST_L0_INDEX_MASK;
    let prev = l0[word];
    l0[word] = prev | (1u64 << ((op_idx as usize) & WORD_BITS_MASK));
    if prev == 0 {
        l1[(word >> WORD_BITS_SHIFT) & FAST_L1_INDEX_MASK] |= 1u64 << (word & WORD_BITS_MASK);
    }
}

#[inline(always)]
fn set_fast_word_mask(
    l0: &mut [u64; FAST_BITSET_L0_LEN],
    l1: &mut [u64; FAST_BITSET_L1_LEN],
    word: u32,
    mask: u64,
) {
    let wi = (word as usize) & FAST_L0_INDEX_MASK;
    let prev = l0[wi];
    l0[wi] = prev | mask;
    if prev == 0 {
        l1[(wi >> WORD_BITS_SHIFT) & FAST_L1_INDEX_MASK] |= 1u64 << (wi & WORD_BITS_MASK);
    }
}

#[inline(always)]
fn notify_fast_u16(
    out_u16: u16,
    t: &FastTables<'_>,
    l0_arr: &mut [u64; FAST_BITSET_L0_LEN],
    l1_arr: &mut [u64; FAST_BITSET_L1_LEN],
    ctx: &CombEvalCtx<'_>,
    non_comb: &mut NonCombDirtyTargets<'_>,
) {
    let out = usize::from(out_u16);
    let entry = t.inline_arr[out];
    if entry != COMB_INLINE_NONE {
        if (entry & COMB_INLINE_MULTI_TAG) == 0 {
            set_fast_bit(l0_arr, l1_arr, entry - 1);
        } else {
            let r = ctx.fanout.comb_word_ranges[(entry & COMB_INLINE_INDEX_MASK) as usize];
            for &m in &ctx.fanout.comb_word_masks[r.start as usize..r.end as usize] {
                set_fast_word_mask(l0_arr, l1_arr, m.word, m.mask);
            }
        }
    }
    let flags = t.flag_arr[out];
    if (flags & WIRE_FLAG_NON_COMB_MASK) != 0 {
        notify_wire_non_comb(out, flags, ctx.fanout, non_comb);
    }
}

fn eval_dirty_u16_fast(
    t: &FastTables<'_>,
    wires: &mut [u8; FAST_WIRE_TABLE_LEN],
    l0_arr: &mut [u64; FAST_BITSET_L0_LEN],
    l1_arr: &mut [u64; FAST_BITSET_L1_LEN],
    ctx: &CombEvalCtx<'_>,
    non_comb: &mut NonCombDirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
) -> bool {
    let active_l1 = ctx.active_l1_words.min(FAST_BITSET_L1_LEN);
    let mut loop_changed = false;

    for l1_idx in 0..active_l1 {
        loop {
            let l1_word = l1_arr[l1_idx];
            if l1_word == 0 {
                break;
            }
            let l1_bit = l1_word.trailing_zeros() as usize;
            let word_idx = ((l1_idx << WORD_BITS_SHIFT) | l1_bit) & FAST_L0_INDEX_MASK;
            loop {
                let w0 = l0_arr[word_idx];
                if w0 == 0 {
                    break;
                }
                let bit = w0.trailing_zeros() as usize;
                l0_arr[word_idx] = w0 & (w0 - 1);
                let op_idx = (word_idx << WORD_BITS_SHIFT) | bit;
                let op = t.ops[op_idx];
                if op.inputs[0] != FAST_SPECIAL_TAG {
                    let idx = wires[usize::from(op.inputs[0])]
                        | (wires[usize::from(op.inputs[1])] << 1)
                        | (wires[usize::from(op.inputs[2])] << 2)
                        | (wires[usize::from(op.inputs[3])] << 3);
                    let val = ((op.init_or_kind >> idx) & 1) as u8;
                    let out = usize::from(op.out_or_idx);
                    if wires[out] != val {
                        wires[out] = val;
                        notify_fast_u16(op.out_or_idx, t, l0_arr, l1_arr, ctx, non_comb);
                    }
                } else if op.init_or_kind == u16::from(FastOpKind::Ccu2c as u8) {
                    let _c =
                        eval_ccu2c16_notify(&t.ccu2cs[usize::from(op.out_or_idx)], wires, |w| {
                            notify_fast_u16(w as u16, t, l0_arr, l1_arr, ctx, non_comb)
                        });
                } else {
                    let mut dst = DirtyTargets {
                        dirty_l0: l0_arr.as_mut_slice(),
                        dirty_l1: l1_arr.as_mut_slice(),
                        non_comb: NonCombDirtyTargets {
                            dff_queues: non_comb.dff_queues,
                            bram_queues: non_comb.bram_queues,
                            async_rst_dirty: non_comb.async_rst_dirty,
                            pll_dirty: non_comb.pll_dirty,
                        },
                    };
                    if exec_special_u16(op, t.ccu2cs, wires, ctx, &mut dst, loops, true) {
                        loop_changed = true;
                    }
                }
            }
            l1_arr[l1_idx] &= !(1u64 << l1_bit);
        }
    }
    loop_changed
}

fn eval_full_u16(
    ops: &[FastOp16],
    ccu2cs: &[FastCcu2c16],
    wires: &mut [u8; FAST_WIRE_TABLE_LEN],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
) -> bool {
    let mut loop_changed = false;
    for &op in ops {
        if op.inputs[0] != FAST_SPECIAL_TAG {
            let idx = wires[usize::from(op.inputs[0])]
                | (wires[usize::from(op.inputs[1])] << 1)
                | (wires[usize::from(op.inputs[2])] << 2)
                | (wires[usize::from(op.inputs[3])] << 3);
            let val = ((op.init_or_kind >> idx) & 1) as u8;
            let out = usize::from(op.out_or_idx);
            if wires[out] != val {
                wires[out] = val;
                notify_wire_non_comb_if_any(
                    WireId::from(op.out_or_idx),
                    ctx.fanout,
                    &mut dst.non_comb,
                );
            }
        } else if exec_special_u16(op, ccu2cs, wires, ctx, dst, loops, false) {
            loop_changed = true;
        }
    }
    loop_changed
}

#[inline(never)]
fn exec_special_u16(
    op: FastOp16,
    ccu2cs: &[FastCcu2c16],
    wires: &mut [u8; FAST_WIRE_TABLE_LEN],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
    propagate_comb: bool,
) -> bool {
    let idx = usize::from(op.out_or_idx);
    match op.init_or_kind as u8 {
        k if k == FastOpKind::Ccu2c as u8 => {
            if propagate_comb {
                let _c = eval_ccu2c16_notify(&ccu2cs[idx], wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = eval_ccu2c16_notify(&ccu2cs[idx], wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        k if k == FastOpKind::DprRead as u8 => {
            if propagate_comb {
                let _c = ctx.dprams[idx].eval_read_notify(wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = ctx.dprams[idx].eval_read_notify(wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        k if k == FastOpKind::MultComb as u8 => {
            if propagate_comb {
                let _c = ctx.mults[idx].eval_comb_notify(wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = ctx.mults[idx].eval_comb_notify(wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        k if k == FastOpKind::Tristate as u8 => {
            if propagate_comb {
                let _c = ctx.tristates[idx].eval_notify(wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = ctx.tristates[idx].eval_notify(wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        _ => exec_loop_scc(idx, wires, ctx, dst, loops, propagate_comb),
    }
}

fn eval_dirty_u32(
    ops: &[FastOp32],
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
) -> bool {
    let mut loop_changed = false;
    for l1_idx in 0..ctx.active_l1_words {
        while dst.dirty_l1[l1_idx] != 0 {
            let l1_bit = dst.dirty_l1[l1_idx].trailing_zeros() as usize;
            let word_idx = (l1_idx << WORD_BITS_SHIFT) | l1_bit;
            while dst.dirty_l0[word_idx] != 0 {
                let bit = dst.dirty_l0[word_idx].trailing_zeros() as usize;
                dst.dirty_l0[word_idx] &= dst.dirty_l0[word_idx] - 1;
                let op_idx = (word_idx << WORD_BITS_SHIFT) | bit;
                let op = ops[op_idx];
                if op.kind == FastOpKind::Lut4 {
                    let idx = wires[op.inputs[0] as usize]
                        | (wires[op.inputs[1] as usize] << 1)
                        | (wires[op.inputs[2] as usize] << 2)
                        | (wires[op.inputs[3] as usize] << 3);
                    let val = ((op.init >> idx) & 1) as u8;
                    let out = op.out_or_idx as usize;
                    if wires[out] != val {
                        wires[out] = val;
                        notify_wire_changed(op.out_or_idx, ctx.fanout, dst);
                    }
                } else if exec_special_u32(op, wires, ctx, dst, loops, true) {
                    loop_changed = true;
                }
            }
            dst.dirty_l1[l1_idx] &= !(1u64 << l1_bit);
        }
    }
    loop_changed
}

fn eval_full_u32(
    ops: &[FastOp32],
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
) -> bool {
    let mut loop_changed = false;
    for &op in ops {
        if op.kind == FastOpKind::Lut4 {
            let idx = wires[op.inputs[0] as usize]
                | (wires[op.inputs[1] as usize] << 1)
                | (wires[op.inputs[2] as usize] << 2)
                | (wires[op.inputs[3] as usize] << 3);
            let val = ((op.init >> idx) & 1) as u8;
            let out = op.out_or_idx as usize;
            if wires[out] != val {
                wires[out] = val;
                notify_wire_non_comb_if_any(op.out_or_idx, ctx.fanout, &mut dst.non_comb);
            }
        } else if exec_special_u32(op, wires, ctx, dst, loops, false) {
            loop_changed = true;
        }
    }
    loop_changed
}

#[inline(never)]
fn exec_special_u32(
    op: FastOp32,
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
    propagate_comb: bool,
) -> bool {
    let idx = op.out_or_idx as usize;
    match op.kind {
        FastOpKind::Lut4 => false,
        FastOpKind::Ccu2c => {
            if propagate_comb {
                let _c = eval_ccu2c_notify(&ctx.ccu2cs[idx], wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = eval_ccu2c_notify(&ctx.ccu2cs[idx], wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        FastOpKind::DprRead => {
            if propagate_comb {
                let _c = ctx.dprams[idx].eval_read_notify(wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = ctx.dprams[idx].eval_read_notify(wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        FastOpKind::MultComb => {
            if propagate_comb {
                let _c = ctx.mults[idx].eval_comb_notify(wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = ctx.mults[idx].eval_comb_notify(wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        FastOpKind::Tristate => {
            if propagate_comb {
                let _c = ctx.tristates[idx].eval_notify(wires, |w| {
                    notify_wire_changed(w, ctx.fanout, dst);
                });
            } else {
                let _c = ctx.tristates[idx].eval_notify(wires, |w| {
                    notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
                });
            }
            false
        }
        FastOpKind::Loop => exec_loop_scc(idx, wires, ctx, dst, loops, propagate_comb),
    }
}

pub(crate) fn exec_loop_scc_with_sample(
    scc_idx: usize,
    hooked: Option<bool>,
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loop_settled: &mut [bool],
    propagate_comb: bool,
) -> bool {
    let scc = ctx.loop_sccs[scc_idx];
    let s = scc.ops_start as usize;
    let e = s + scc.ops_len as usize;
    let mut loop_changed = false;
    if let Some(bit) = hooked {
        if scc.rep_wire_valid {
            let val = u8::from(bit);
            let w_idx = scc.rep_wire as usize;
            if wires[w_idx] != val {
                wires[w_idx] = val;
                loop_changed = true;
                if propagate_comb {
                    notify_wire_changed(scc.rep_wire, ctx.fanout, dst);
                } else {
                    notify_wire_non_comb_if_any(scc.rep_wire, ctx.fanout, &mut dst.non_comb);
                }
            }
        }
        for &op in &ctx.loop_ops[s + 1..e] {
            if exec_loop_member_op(op, wires, ctx, dst, propagate_comb) {
                loop_changed = true;
            }
        }
        loop_settled[scc_idx] = true;
    } else {
        loop_settled[scc_idx] = false;
        for _ in 0..ctx.max_delta {
            for &op in &ctx.loop_ops[s..e] {
                if exec_loop_member_op(op, wires, ctx, dst, propagate_comb) {
                    loop_changed = true;
                }
            }
        }
    }
    loop_changed
}

fn exec_loop_scc(
    scc_idx: usize,
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    loops: &mut LoopRuntime<'_>,
    propagate_comb: bool,
) -> bool {
    let scc = ctx.loop_sccs[scc_idx];
    let hooked = loops
        .hook
        .as_mut()
        .and_then(|hook| hook.sample(ctx.cycles, scc.loop_id));
    exec_loop_scc_with_sample(
        scc_idx,
        hooked,
        wires,
        ctx,
        dst,
        loops.settled,
        propagate_comb,
    )
}

#[inline]
fn exec_loop_member_op(
    op: FastOp32,
    wires: &mut [u8],
    ctx: &CombEvalCtx<'_>,
    dst: &mut DirtyTargets<'_>,
    propagate_comb: bool,
) -> bool {
    let notify = |w: WireId, dst: &mut DirtyTargets<'_>| {
        if propagate_comb {
            notify_wire_changed(w, ctx.fanout, dst);
        } else {
            notify_wire_non_comb_if_any(w, ctx.fanout, &mut dst.non_comb);
        }
    };
    match op.kind {
        FastOpKind::Lut4 => {
            if op.out_or_idx == ctx.sink_wire {
                return false;
            }
            let idx = wires[op.inputs[0] as usize]
                | (wires[op.inputs[1] as usize] << 1)
                | (wires[op.inputs[2] as usize] << 2)
                | (wires[op.inputs[3] as usize] << 3);
            let val = ((op.init >> idx) & 1) as u8;
            let out = op.out_or_idx as usize;
            if wires[out] != val {
                wires[out] = val;
                notify(op.out_or_idx, dst);
                true
            } else {
                false
            }
        }
        FastOpKind::Ccu2c => {
            let mut changed = false;
            let _any = eval_ccu2c_notify(&ctx.ccu2cs[op.out_or_idx as usize], wires, |w| {
                if w != ctx.sink_wire {
                    changed = true;
                    notify(w, dst);
                }
            });
            changed
        }
        FastOpKind::DprRead => {
            let mut changed = false;
            let _any = ctx.dprams[op.out_or_idx as usize].eval_read_notify(wires, |w| {
                if w != ctx.sink_wire {
                    changed = true;
                    notify(w, dst);
                }
            });
            changed
        }
        FastOpKind::MultComb => {
            let mut changed = false;
            let _any = ctx.mults[op.out_or_idx as usize].eval_comb_notify(wires, |w| {
                if w != ctx.sink_wire {
                    changed = true;
                    notify(w, dst);
                }
            });
            changed
        }
        FastOpKind::Tristate => {
            let mut changed = false;
            let _any = ctx.tristates[op.out_or_idx as usize].eval_notify(wires, |w| {
                if w != ctx.sink_wire {
                    changed = true;
                    notify(w, dst);
                }
            });
            changed
        }
        FastOpKind::Loop => false,
    }
}
