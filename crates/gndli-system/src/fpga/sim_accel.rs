//! Compilation pass lowering levelized netlists into branchless ops, CSR fanouts, and dirty queues.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::ecp5_bram::{Dp16kdPortCfg, Dp16kdRegMode};
use super::ecp5_cells::{
    Ccu2cOp, CombOp, CtrlMux, DFF_FLAG_USE_PRELOAD, DffCell, Dp16kdCell, Dpr16x4Cell,
    FAST_SPECIAL_TAG, FAST_WIRE_TABLE_LEN, FastCcu2c16, FastDff, FastOp32, FastOpKind,
    Mult18x18Cell, PllCell, TristateNet, WIRE_UNCONN, WireId, lower_comb_op_fast32, pack_fast_op16,
    remap_out_wire,
};
use super::sim::{AsyncResetGroup, ClockDomain, EvalSegment};
use super::sim_dirty::{
    BramEdgeQueue, BramQueueEntry, BramQueueLocs, CsrEdge, DffEdgeQueue, SeqCsrEdge,
    SeqFanoutTarget, SeqWordCsrIndex, TwoLevelBitset, WIRE_FLAG_ASYNC_RST, WIRE_FLAG_HAS_BRAM,
    WIRE_FLAG_HAS_COMB, WIRE_FLAG_HAS_DFF, WIRE_FLAG_PLL, WireFanout, build_comb_fanout,
};
use super::sim_eval::{FastExecOps, LoopScc};
use super::sim_levelize::{visit_op_inputs, visit_op_outputs};

/// Inputs consumed by [`build_sim_accel`].
pub(crate) struct AccelBuildInput<'a> {
    pub wire_count: usize,
    pub comb_ops: &'a [CombOp],
    pub eval_segments: &'a [EvalSegment],
    pub ccu2cs: &'a mut [Ccu2cOp],
    pub dffs: &'a mut [DffCell],
    pub dprams: &'a mut [Dpr16x4Cell],
    pub brams: &'a mut [Dp16kdCell],
    pub mults: &'a mut [Mult18x18Cell],
    pub plls: &'a [PllCell],
    pub tristates: &'a [TristateNet],
    pub async_rst_groups: &'a [AsyncResetGroup],
    pub async_brams: &'a [u32],
    pub gsr_wire: Option<WireId>,
    pub clock_domains: &'a mut [ClockDomain],
}

/// Output acceleration structures stored directly on [`super::RtlSim`].
pub(crate) struct BuiltSimAccel {
    pub sink_wire: WireId,
    pub use_fast_u16: bool,
    pub exec_ops: FastExecOps,
    pub loop_sccs: Vec<LoopScc>,
    pub loop_ops: Vec<FastOp32>,
    pub dpr_exec_op: Vec<u32>,
    pub tristate_exec_op: Vec<u32>,
    pub fanout: WireFanout,
    pub dff_queues: Vec<DffEdgeQueue>,
    pub dff_queue_loc: Vec<SeqFanoutTarget>,
    pub bram_queues: Vec<BramEdgeQueue>,
    pub bram_queue_locs: Vec<BramQueueLocs>,
    pub bram_addr_buses: Vec<[WireId; 14]>,
}

/// Lower levelized combinational ops and build per-wire fanouts and per-clock-edge dirty queues.
pub(crate) fn build_sim_accel(input: AccelBuildInput<'_>) -> BuiltSimAccel {
    let sink_wire = input.wire_count as WireId;
    let total_slots = input.wire_count + 1;
    let mut flags = vec![0u8; total_slots];

    let lowered = lower_exec_ops(&input, sink_wire, &mut flags);

    let bram_addr_buses = intern_bram_addr_buses(input.brams);

    let built_dffs = build_dff_queues(
        input.dffs,
        input.clock_domains,
        sink_wire,
        total_slots,
        &mut flags,
    );
    let built_brams = build_bram_queues(
        input.brams,
        input.clock_domains,
        sink_wire,
        total_slots,
        &mut flags,
    );

    mark_control_wire_flags(&input, sink_wire, &mut flags);

    bind_all_output_sinks(
        sink_wire,
        input.ccu2cs,
        input.dffs,
        input.dprams,
        input.brams,
        input.mults,
    );

    let max_u16 = usize::from(FAST_SPECIAL_TAG);
    let use_fast_u16 = input.wire_count < max_u16
        && lowered.ops32.len() < max_u16
        && input.ccu2cs.len() < max_u16
        && input.dprams.len() < max_u16
        && input.mults.len() < max_u16
        && input.tristates.len() < max_u16
        && lowered.loop_sccs.len() < max_u16;

    let exec_ops = if use_fast_u16 {
        let ops = lowered.ops32.into_iter().map(pack_fast_op16).collect();
        let ccu2cs = input.ccu2cs.iter().map(FastCcu2c16::from_op).collect();
        FastExecOps::U16 { ops, ccu2cs }
    } else {
        FastExecOps::U32 { ops: lowered.ops32 }
    };

    let fanout_table_len = if use_fast_u16 {
        FAST_WIRE_TABLE_LEN
    } else {
        total_slots
    };
    if flags.len() < fanout_table_len {
        flags.resize(fanout_table_len, 0);
    }
    let comb_built = build_comb_fanout(fanout_table_len, lowered.comb_edges);

    let fanout = WireFanout {
        flags,
        comb_inline: comb_built.inline,
        comb_word_ranges: comb_built.ranges,
        comb_word_masks: comb_built.masks,
        dff: built_dffs.fanout,
        bram: built_brams.fanout,
    };

    BuiltSimAccel {
        sink_wire,
        use_fast_u16,
        exec_ops,
        loop_sccs: lowered.loop_sccs,
        loop_ops: lowered.loop_ops,
        dpr_exec_op: lowered.dpr_exec_op,
        tristate_exec_op: lowered.tristate_exec_op,
        fanout,
        dff_queues: built_dffs.queues,
        dff_queue_loc: built_dffs.locs,
        bram_queues: built_brams.queues,
        bram_queue_locs: built_brams.locs,
        bram_addr_buses,
    }
}

struct LoweredExecOps {
    ops32: Vec<FastOp32>,
    loop_sccs: Vec<LoopScc>,
    loop_ops: Vec<FastOp32>,
    dpr_exec_op: Vec<u32>,
    tristate_exec_op: Vec<u32>,
    comb_edges: Vec<CsrEdge>,
}

fn lower_exec_ops(
    input: &AccelBuildInput<'_>,
    sink_wire: WireId,
    flags: &mut [u8],
) -> LoweredExecOps {
    let comb_ops = input.comb_ops;
    let eval_segments = input.eval_segments;
    let ccu2cs = &*input.ccu2cs;
    let dprams = &*input.dprams;
    let mults = &*input.mults;
    let tristates = input.tristates;
    let mut ops32 = Vec::with_capacity(comb_ops.len());
    let mut loop_sccs = Vec::new();
    let mut loop_ops = Vec::new();
    let mut dpr_exec_op = vec![0u32; dprams.len()];
    let mut tristate_exec_op = vec![0u32; tristates.len()];
    let mut comb_edges = Vec::with_capacity(comb_ops.len() * 4);

    for &seg in eval_segments {
        match seg {
            EvalSegment::Acyclic { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for &op in &comb_ops[s..e] {
                    let exec_idx = ops32.len() as u32;
                    record_special_exec_idx(op, exec_idx, &mut dpr_exec_op, &mut tristate_exec_op);
                    visit_op_inputs(op, ccu2cs, dprams, mults, tristates, |w| {
                        if w >= 2 && w < sink_wire {
                            comb_edges.push(CsrEdge {
                                key: w,
                                target: exec_idx,
                            });
                            flags[w as usize] |= WIRE_FLAG_HAS_COMB;
                        }
                    });
                    ops32.push(lower_comb_op_fast32(op, sink_wire));
                }
            }
            EvalSegment::Loop {
                start,
                len,
                loop_id,
                rep_wire,
            } => {
                let s = start as usize;
                let e = s + len as usize;
                let exec_idx = ops32.len() as u32;
                let scc_idx = loop_sccs.len() as u32;
                let ops_start = loop_ops.len() as u32;
                let mut internal_outs = BTreeSet::new();
                if rep_wire >= 2 && rep_wire < sink_wire {
                    let _ins = internal_outs.insert(rep_wire);
                }
                for &op in &comb_ops[s..e] {
                    record_special_exec_idx(op, exec_idx, &mut dpr_exec_op, &mut tristate_exec_op);
                    visit_op_outputs(op, ccu2cs, dprams, mults, tristates, |w| {
                        if w >= 2 && w < sink_wire {
                            let _ins = internal_outs.insert(w);
                        }
                    });
                    loop_ops.push(lower_comb_op_fast32(op, sink_wire));
                }
                for &op in &comb_ops[s..e] {
                    visit_op_inputs(op, ccu2cs, dprams, mults, tristates, |w| {
                        if w >= 2 && w < sink_wire && !internal_outs.contains(&w) {
                            comb_edges.push(CsrEdge {
                                key: w,
                                target: exec_idx,
                            });
                            flags[w as usize] |= WIRE_FLAG_HAS_COMB;
                        }
                    });
                }
                loop_sccs.push(LoopScc {
                    loop_id,
                    rep_wire: remap_out_wire(rep_wire, sink_wire),
                    rep_wire_valid: rep_wire >= 2 && rep_wire < sink_wire,
                    exec_op_idx: exec_idx,
                    ops_start,
                    ops_len: len,
                });
                ops32.push(FastOp32 {
                    inputs: [0; 4],
                    out_or_idx: scc_idx,
                    init: 0,
                    kind: FastOpKind::Loop,
                });
            }
        }
    }

    LoweredExecOps {
        ops32,
        loop_sccs,
        loop_ops,
        dpr_exec_op,
        tristate_exec_op,
        comb_edges,
    }
}

#[inline]
fn record_special_exec_idx(
    op: CombOp,
    exec_idx: u32,
    dpr_exec_op: &mut [u32],
    tristate_exec_op: &mut [u32],
) {
    match op {
        CombOp::DprRead(idx) => dpr_exec_op[idx as usize] = exec_idx,
        CombOp::Tristate(idx) => tristate_exec_op[idx as usize] = exec_idx,
        _ => {}
    }
}

fn intern_bram_addr_buses(brams: &mut [Dp16kdCell]) -> Vec<[WireId; 14]> {
    let mut map: BTreeMap<[WireId; 14], u32> = BTreeMap::new();
    let mut buses: Vec<[WireId; 14]> = Vec::new();
    let mut intern = |addr: [WireId; 14]| -> u32 {
        if let Some(&id) = map.get(&addr) {
            return id;
        }
        let id = buses.len() as u32;
        buses.push(addr);
        let _prev = map.insert(addr, id);
        id
    };
    for bram in brams {
        bram.port_a.addr_bus_id = intern(bram.port_a.addr);
        bram.port_b.addr_bus_id = intern(bram.port_b.addr);
    }
    buses
}

struct BuiltDffQueues {
    queues: Vec<DffEdgeQueue>,
    locs: Vec<SeqFanoutTarget>,
    fanout: SeqWordCsrIndex,
}

fn build_dff_queues(
    dffs: &[DffCell],
    clock_domains: &mut [ClockDomain],
    sink_wire: WireId,
    total_slots: usize,
    flags: &mut [u8],
) -> BuiltDffQueues {
    let mut by_clk: BTreeMap<WireId, usize> = BTreeMap::new();
    for (dom_idx, dom) in clock_domains.iter().enumerate() {
        let _prev = by_clk.insert(dom.wire, dom_idx);
    }
    let mut rising_lists: Vec<Vec<FastDff>> = vec![Vec::new(); clock_domains.len()];
    let mut falling_lists: Vec<Vec<FastDff>> = vec![Vec::new(); clock_domains.len()];
    for (idx, ff) in dffs.iter().enumerate() {
        if let Some(&dom_idx) = by_clk.get(&ff.clk) {
            let fast = FastDff::from_cell(idx as u32, ff, sink_wire);
            if ff.clk_inv {
                falling_lists[dom_idx].push(fast);
            } else {
                rising_lists[dom_idx].push(fast);
            }
        }
    }

    let mut queues = Vec::new();
    let mut locs = vec![SeqFanoutTarget::NONE; dffs.len()];
    let mut edges = Vec::with_capacity(dffs.len() * 3);

    for (dom_idx, dom) in clock_domains.iter_mut().enumerate() {
        let mut r_dffs = std::mem::take(&mut rising_lists[dom_idx]);
        if !r_dffs.is_empty() {
            r_dffs.sort_unstable_by_key(|ff| (ff.lsr_wire, ff.ce_wire, ff.dff_idx));
            let q_idx = queues.len() as u32;
            dom.rising_dff_queue = Some(q_idx);
            register_dff_queue(q_idx, &r_dffs, sink_wire, &mut locs, &mut edges, flags);
            let len = r_dffs.len();
            queues.push(DffEdgeQueue {
                dffs: r_dffs,
                dirty: TwoLevelBitset::new(len),
            });
        }
        let mut f_dffs = std::mem::take(&mut falling_lists[dom_idx]);
        if !f_dffs.is_empty() {
            f_dffs.sort_unstable_by_key(|ff| (ff.lsr_wire, ff.ce_wire, ff.dff_idx));
            let q_idx = queues.len() as u32;
            dom.falling_dff_queue = Some(q_idx);
            register_dff_queue(q_idx, &f_dffs, sink_wire, &mut locs, &mut edges, flags);
            let len = f_dffs.len();
            queues.push(DffEdgeQueue {
                dffs: f_dffs,
                dirty: TwoLevelBitset::new(len),
            });
        }
    }

    BuiltDffQueues {
        queues,
        locs,
        fanout: SeqWordCsrIndex::from_edges(total_slots, edges),
    }
}

fn register_dff_queue(
    queue_idx: u32,
    dffs: &[FastDff],
    sink_wire: WireId,
    locs: &mut [SeqFanoutTarget],
    edges: &mut Vec<SeqCsrEdge>,
    flags: &mut [u8],
) {
    let mut push = |w: WireId, target: SeqFanoutTarget| {
        if w >= 2 && w < sink_wire {
            edges.push(SeqCsrEdge { key: w, target });
            flags[w as usize] |= WIRE_FLAG_HAS_DFF;
        }
    };
    for (local_idx, ff) in dffs.iter().enumerate() {
        let target = SeqFanoutTarget {
            queue_idx,
            local_idx: local_idx as u32,
        };
        locs[ff.dff_idx as usize] = target;
        push(ff.di, target);
        push(ff.ce_wire, target);
        push(ff.lsr_wire, target);
        if (ff.flags & DFF_FLAG_USE_PRELOAD) != 0 {
            push(ff.preload, target);
        }
    }
}

struct BuiltBramQueues {
    queues: Vec<BramEdgeQueue>,
    locs: Vec<BramQueueLocs>,
    fanout: SeqWordCsrIndex,
}

fn build_bram_queues(
    brams: &[Dp16kdCell],
    clock_domains: &mut [ClockDomain],
    sink_wire: WireId,
    total_slots: usize,
    flags: &mut [u8],
) -> BuiltBramQueues {
    let mut queues = Vec::new();
    let mut locs = vec![
        BramQueueLocs {
            port_a: SeqFanoutTarget::NONE,
            port_b: SeqFanoutTarget::NONE,
        };
        brams.len()
    ];
    let mut edges = Vec::with_capacity(brams.len() * 16);

    for dom in clock_domains.iter_mut() {
        let clk_wire = dom.wire;
        for is_rising in [true, false] {
            let mut entries = Vec::new();
            for (bram_idx, bram) in brams.iter().enumerate() {
                let hit_a = bram.port_a.clk == clk_wire && bram.port_a.clk_inv != is_rising;
                let hit_b = bram.port_b.clk == clk_wire && bram.port_b.clk_inv != is_rising;
                if hit_a || hit_b {
                    entries.push(BramQueueEntry {
                        bram_idx: bram_idx as u32,
                        hit_a,
                        hit_b,
                    });
                }
            }
            if entries.is_empty() {
                continue;
            }
            entries.sort_unstable_by_key(|e| {
                let b = &brams[e.bram_idx as usize];
                (b.port_a.addr_bus_id, b.port_b.addr_bus_id, e.bram_idx)
            });
            let queue_idx = queues.len() as u32;
            if is_rising {
                dom.rising_bram_queue = Some(queue_idx);
            } else {
                dom.falling_bram_queue = Some(queue_idx);
            }
            for (local_idx, entry) in entries.iter().enumerate() {
                let target = SeqFanoutTarget {
                    queue_idx,
                    local_idx: local_idx as u32,
                };
                let bram = &brams[entry.bram_idx as usize];
                if entry.hit_a {
                    locs[entry.bram_idx as usize].port_a = target;
                    register_bram_port_wires(&bram.port_a, target, sink_wire, &mut edges, flags);
                    if bram.is_pdp_write() && !bram.port_a.we_always_false {
                        for &w in &bram.port_b.di {
                            push_bram_wire(w, target, sink_wire, &mut edges, flags);
                        }
                    }
                }
                if entry.hit_b {
                    locs[entry.bram_idx as usize].port_b = target;
                    register_bram_port_wires(&bram.port_b, target, sink_wire, &mut edges, flags);
                }
            }
            let len = entries.len();
            queues.push(BramEdgeQueue {
                entries,
                dirty: TwoLevelBitset::new(len),
            });
        }
    }

    BuiltBramQueues {
        queues,
        locs,
        fanout: SeqWordCsrIndex::from_edges(total_slots, edges),
    }
}

#[inline]
fn push_bram_wire(
    w: WireId,
    target: SeqFanoutTarget,
    sink_wire: WireId,
    edges: &mut Vec<SeqCsrEdge>,
    flags: &mut [u8],
) {
    if w >= 2 && w < sink_wire {
        edges.push(SeqCsrEdge { key: w, target });
        flags[w as usize] |= WIRE_FLAG_HAS_BRAM;
    }
}

fn register_bram_port_wires(
    port: &Dp16kdPortCfg,
    target: SeqFanoutTarget,
    sink_wire: WireId,
    edges: &mut Vec<SeqCsrEdge>,
    flags: &mut [u8],
) {
    let port_always_idle = matches!(port.ce, CtrlMux::Const0)
        && port.rst_always_false
        && port.reg_mode == Dp16kdRegMode::NoReg;
    if port_always_idle {
        return;
    }
    for &w in &port.addr {
        push_bram_wire(w, target, sink_wire, edges, flags);
    }
    if !port.we_always_false {
        for &w in &port.di {
            push_bram_wire(w, target, sink_wire, edges, flags);
        }
        push_bram_wire(port.we_flat.wire, target, sink_wire, edges, flags);
    }
    if !port.ce_always_true {
        push_bram_wire(port.ce_flat.wire, target, sink_wire, edges, flags);
    }
    if port.reg_mode == Dp16kdRegMode::OutReg {
        push_bram_wire(port.oce_flat.wire, target, sink_wire, edges, flags);
    }
    if !port.rst_always_false {
        push_bram_wire(port.rst_flat.wire, target, sink_wire, edges, flags);
    }
    if !port.cs_always_match {
        for cs in &port.cs_flat {
            push_bram_wire(cs.wire, target, sink_wire, edges, flags);
        }
    }
}

fn mark_control_wire_flags(input: &AccelBuildInput<'_>, sink_wire: WireId, flags: &mut [u8]) {
    let mut set_flag = |w: WireId, bit: u8| {
        if w >= 2 && w < sink_wire {
            flags[w as usize] |= bit;
        }
    };
    if let Some(w) = input.gsr_wire {
        set_flag(w, WIRE_FLAG_ASYNC_RST);
    }
    for group in input.async_rst_groups {
        if let Some(w) = group.cond.wire() {
            set_flag(w, WIRE_FLAG_ASYNC_RST);
        }
        for &ff_idx in &group.dff_indices {
            let ff = &input.dffs[ff_idx as usize];
            if ff.use_preload {
                set_flag(ff.preload, WIRE_FLAG_ASYNC_RST);
            }
        }
    }
    for &bram_idx in input.async_brams {
        let b = &input.brams[bram_idx as usize];
        if let Some(w) = b.port_a.rst.wire() {
            set_flag(w, WIRE_FLAG_ASYNC_RST);
        }
        if let Some(w) = b.port_b.rst.wire() {
            set_flag(w, WIRE_FLAG_ASYNC_RST);
        }
    }
    for pll in input.plls {
        if pll.pllrst_ena {
            set_flag(pll.rst, WIRE_FLAG_PLL);
        }
        if pll.refclk >= 2 && pll.refclk != WIRE_UNCONN {
            set_flag(pll.clki, WIRE_FLAG_PLL);
        }
    }
}

fn bind_all_output_sinks(
    sink_wire: WireId,
    ccu2cs: &mut [Ccu2cOp],
    dffs: &mut [DffCell],
    dprams: &mut [Dpr16x4Cell],
    brams: &mut [Dp16kdCell],
    mults: &mut [Mult18x18Cell],
) {
    for c in ccu2cs {
        c.s0 = remap_out_wire(c.s0, sink_wire);
        c.s1 = remap_out_wire(c.s1, sink_wire);
        c.cout = remap_out_wire(c.cout, sink_wire);
    }
    for ff in dffs {
        ff.q = remap_out_wire(ff.q, sink_wire);
    }
    for dpr in dprams {
        dpr.bind_output_sink(sink_wire);
    }
    for bram in brams {
        bram.bind_output_sink(sink_wire);
    }
    for mult in mults {
        mult.bind_output_sink(sink_wire);
    }
}
