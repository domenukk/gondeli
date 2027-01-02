//! Iterative Tarjan SCC levelization for combinational netlist operations.

#![forbid(unsafe_code)]

use super::ecp5_cells::{
    Ccu2cOp, CombOp, Dpr16x4Cell, Mult18x18Cell, TristateNet, WIRE_UNCONN, WireId,
};
use super::sim::EvalSegment;

const NO_PRODUCER: u32 = u32::MAX;

pub(crate) struct LevelizedOps {
    pub comb_ops: Vec<CombOp>,
    pub eval_segments: Vec<EvalSegment>,
    pub loop_op_count: usize,
}

pub(crate) fn visit_op_outputs(
    op: CombOp,
    ccu2cs: &[Ccu2cOp],
    dprams: &[Dpr16x4Cell],
    mults: &[Mult18x18Cell],
    tristates: &[TristateNet],
    mut f: impl FnMut(WireId),
) {
    match op {
        CombOp::Lut4 { out, .. }
        | CombOp::Lut2 { out, .. }
        | CombOp::Pfumx { out, .. }
        | CombOp::L6Mux21 { out, .. }
        | CombOp::Gate { out, .. } => f(out),
        CombOp::Ccu2c(idx) => {
            let c = &ccu2cs[idx as usize];
            f(c.s0);
            f(c.s1);
            f(c.cout);
        }
        CombOp::DprRead(idx) => {
            for &w in &dprams[idx as usize].do_wires {
                f(w);
            }
        }
        CombOp::MultComb(idx) => {
            let m = &mults[idx as usize];
            for &w in &m.p {
                f(w);
            }
            f(m.signed_p);
        }
        CombOp::Tristate(idx) => f(tristates[idx as usize].wire),
    }
}

pub(crate) fn visit_op_inputs(
    op: CombOp,
    ccu2cs: &[Ccu2cOp],
    dprams: &[Dpr16x4Cell],
    mults: &[Mult18x18Cell],
    tristates: &[TristateNet],
    mut f: impl FnMut(WireId),
) {
    match op {
        CombOp::Lut4 { inputs, .. } => {
            for &w in &inputs {
                f(w);
            }
        }
        CombOp::Lut2 { a, b, .. } => {
            f(a);
            f(b);
        }
        CombOp::Pfumx { alut, blut, c0, .. } => {
            f(alut);
            f(blut);
            f(c0);
        }
        CombOp::L6Mux21 { d0, d1, sd, .. } => {
            f(d0);
            f(d1);
            f(sd);
        }
        CombOp::Gate { a, b, c, .. } => {
            f(a);
            f(b);
            f(c);
        }
        CombOp::Ccu2c(idx) => {
            let c = &ccu2cs[idx as usize];
            for w in [c.cin, c.a0, c.b0, c.c0, c.d0, c.a1, c.b1, c.c1, c.d1] {
                f(w);
            }
        }
        CombOp::DprRead(idx) => {
            for &w in &dprams[idx as usize].rad {
                f(w);
            }
        }
        CombOp::MultComb(idx) => {
            let m = &mults[idx as usize];
            if m.reg_out_cfg.is_none() && m.reg_pipe_cfg.is_none() {
                if m.reg_a_cfg.is_none() {
                    for &w in &m.a {
                        f(w);
                    }
                    for &w in &m.sria {
                        f(w);
                    }
                    f(m.signed_a);
                    f(m.source_a);
                }
                if m.reg_b_cfg.is_none() {
                    for &w in &m.b {
                        f(w);
                    }
                    for &w in &m.srib {
                        f(w);
                    }
                    f(m.signed_b);
                    f(m.source_b);
                }
            }
        }
        CombOp::Tristate(idx) => {
            for drv in &tristates[idx as usize].drivers {
                f(drv.data);
                f(drv.enable);
            }
        }
    }
}

fn primary_output_wire(
    op: CombOp,
    ccu2cs: &[Ccu2cOp],
    dprams: &[Dpr16x4Cell],
    mults: &[Mult18x18Cell],
    tristates: &[TristateNet],
) -> WireId {
    let mut found = WIRE_UNCONN;
    visit_op_outputs(op, ccu2cs, dprams, mults, tristates, |w| {
        if found == WIRE_UNCONN && w >= 2 && w != WIRE_UNCONN {
            found = w;
        }
    });
    found
}

/// Iterative Tarjan SCC ordering over `consumer -> producer` dependency edges so SCCs are emitted
/// directly in topological evaluation order without recursion-depth risk.
pub(crate) fn levelize_ops(
    raw_ops: Vec<CombOp>,
    wire_count: usize,
    ccu2cs: &[Ccu2cOp],
    dprams: &[Dpr16x4Cell],
    mults: &[Mult18x18Cell],
    tristates: &[TristateNet],
) -> LevelizedOps {
    let n = raw_ops.len();
    if n == 0 {
        return LevelizedOps {
            comb_ops: Vec::new(),
            eval_segments: Vec::new(),
            loop_op_count: 0,
        };
    }

    let mut producer = vec![NO_PRODUCER; wire_count];
    for (op_idx, &op) in raw_ops.iter().enumerate() {
        visit_op_outputs(op, ccu2cs, dprams, mults, tristates, |w| {
            if w >= 2 && (w as usize) < wire_count {
                producer[w as usize] = op_idx as u32;
            }
        });
    }

    let mut adj_offsets = vec![0u32; n + 1];
    let mut has_self_loop = vec![false; n];
    let mut adj_targets: Vec<u32> = Vec::with_capacity(n * 4);
    for (op_idx, &op) in raw_ops.iter().enumerate() {
        adj_offsets[op_idx] = adj_targets.len() as u32;
        visit_op_inputs(op, ccu2cs, dprams, mults, tristates, |w| {
            if w >= 2 && (w as usize) < wire_count {
                let prod = producer[w as usize];
                if prod != NO_PRODUCER {
                    if prod == op_idx as u32 {
                        has_self_loop[op_idx] = true;
                    } else {
                        adj_targets.push(prod);
                    }
                }
            }
        });
    }
    adj_offsets[n] = adj_targets.len() as u32;

    struct Frame {
        node: usize,
        edge_pos: usize,
    }

    const UNVISITED: u32 = u32::MAX;
    let mut disc = vec![UNVISITED; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n);
    let mut call_stack: Vec<Frame> = Vec::new();
    let mut timer = 0u32;

    let mut sorted_ops: Vec<CombOp> = Vec::with_capacity(n);
    let mut segments: Vec<EvalSegment> = Vec::new();
    let mut loop_op_count = 0usize;
    let mut next_loop_id = 0u32;
    let mut scc_buf: Vec<usize> = Vec::new();

    for start_node in 0..n {
        if disc[start_node] != UNVISITED {
            continue;
        }
        disc[start_node] = timer;
        low[start_node] = timer;
        timer += 1;
        tarjan_stack.push(start_node);
        on_stack[start_node] = true;
        call_stack.push(Frame {
            node: start_node,
            edge_pos: adj_offsets[start_node] as usize,
        });

        while let Some(frame) = call_stack.last_mut() {
            let u = frame.node;
            let end_edge = adj_offsets[u + 1] as usize;
            if frame.edge_pos < end_edge {
                let v = adj_targets[frame.edge_pos] as usize;
                frame.edge_pos += 1;
                if disc[v] == UNVISITED {
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    call_stack.push(Frame {
                        node: v,
                        edge_pos: adj_offsets[v] as usize,
                    });
                } else if on_stack[v] && disc[v] < low[u] {
                    low[u] = disc[v];
                }
            } else {
                let u_low = low[u];
                let _popped = call_stack.pop();
                if let Some(parent) = call_stack.last()
                    && u_low < low[parent.node]
                {
                    low[parent.node] = u_low;
                }
                if u_low == disc[u] {
                    scc_buf.clear();
                    while let Some(member) = tarjan_stack.pop() {
                        on_stack[member] = false;
                        scc_buf.push(member);
                        if member == u {
                            break;
                        }
                    }
                    let is_cycle = scc_buf.len() > 1 || has_self_loop[scc_buf[0]];
                    let seg_start = sorted_ops.len() as u32;
                    if is_cycle {
                        scc_buf.sort_unstable();
                        for &member in &scc_buf {
                            sorted_ops.push(raw_ops[member]);
                        }
                        let len = scc_buf.len() as u32;
                        let rep_wire = primary_output_wire(
                            raw_ops[scc_buf[0]],
                            ccu2cs,
                            dprams,
                            mults,
                            tristates,
                        );
                        segments.push(EvalSegment::Loop {
                            start: seg_start,
                            len,
                            loop_id: next_loop_id,
                            rep_wire,
                        });
                        next_loop_id = next_loop_id.saturating_add(1);
                        loop_op_count += scc_buf.len();
                    } else {
                        sorted_ops.push(raw_ops[scc_buf[0]]);
                        if let Some(EvalSegment::Acyclic { len, .. }) = segments.last_mut() {
                            *len += 1;
                        } else {
                            segments.push(EvalSegment::Acyclic {
                                start: seg_start,
                                len: 1,
                            });
                        }
                    }
                }
            }
        }
    }

    LevelizedOps {
        comb_ops: sorted_ops,
        eval_segments: segments,
        loop_op_count,
    }
}
