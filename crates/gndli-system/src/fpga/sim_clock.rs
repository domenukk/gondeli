//! Clock edge detection, event-driven sequential sampling/commit, PLL, and OSCG stepping.

#![forbid(unsafe_code)]

use super::FpgaError;
use super::ecp5_cells::{
    Dp16kdEdgeSample, Dp16kdRegMode, FastBramSample, MultEdgeSample, PendingBramRead, WireId,
    write_wire, write_wire_changed,
};
use super::sim::{ClockEdge, OscgEdge, PendingDff, PrimaryClockBinding, RtlSim};
use super::sim_dirty::{DirtyTargets, NonCombDirtyTargets, notify_wire_changed};

impl RtlSim {
    /// Detect rising and falling transitions on all clock domains since the last tick and commit
    /// every active sequential element atomically (Verilog non-blocking `<=` semantics).
    pub fn tick_clocks(&mut self) {
        self.scratch_edges.clear();
        for dom_idx in 0..self.clock_domains.len() {
            let wire = self.clock_domains[dom_idx].wire;
            let cur = self.wires[wire as usize];
            let prev = self.prev_clk[dom_idx];
            if cur != prev {
                self.prev_clk[dom_idx] = cur;
                if self.fanout.flags[wire as usize] != 0 {
                    self.notify_wire(wire);
                }
                self.scratch_edges.push(ClockEdge {
                    dom_idx,
                    is_rising: cur != 0,
                });
            }
        }
        if self.scratch_edges.is_empty() {
            return;
        }
        let _changed = self.sample_and_commit_scratch_edges();
        self.trigger_plls_for_scratch_edges();
        self.eval_comb_if_dirty();
    }

    /// Drive a rising edge on the named clock port or net (returning it low first if already high),
    /// cascading any `EHXPLLL` whose `CLKI` is that wire.
    pub fn step_clock_posedge(&mut self, clk_net_or_port: &str) -> Result<(), FpgaError> {
        let wire = self.resolve_clock_wire(clk_net_or_port)?;
        self.pulse_wire_posedge(wire, true);
        self.cycles = self.cycles.saturating_add(1);
        Ok(())
    }

    /// Emit a single rising edge directly on one named clock port or net without cascading PLLs.
    pub fn step_clock_by_name(&mut self, name: &str) -> Result<(), FpgaError> {
        let wire = self.resolve_clock_wire(name)?;
        self.pulse_wire_posedge(wire, false);
        Ok(())
    }

    /// Advance one full cycle: toggle every primary input clock `0 -> 1 -> 0` (with PLL
    /// multiplication) and tick every `OSCG` divider.
    pub fn tick_cycle(&mut self) {
        self.eval_comb_if_dirty();
        self.scratch_edges.clear();
        for i in 0..self.primary_clocks.len() {
            let PrimaryClockBinding { wire, dom_idx } = self.primary_clocks[i];
            if self.wires[wire as usize] != 1 {
                self.wires[wire as usize] = 1;
                if self.fanout.flags[wire as usize] != 0 {
                    self.notify_wire(wire);
                }
            }
            if self.prev_clk[dom_idx] == 0 {
                self.prev_clk[dom_idx] = 1;
                let dom = &self.clock_domains[dom_idx];
                if dom.has_rising || !dom.pll_indices.is_empty() {
                    self.scratch_edges.push(ClockEdge {
                        dom_idx,
                        is_rising: true,
                    });
                }
            }
        }
        if !self.scratch_edges.is_empty() {
            let _changed = self.sample_and_commit_scratch_edges();
            self.trigger_plls_for_scratch_edges();
            self.eval_comb_if_dirty();
        }

        self.scratch_edges.clear();
        for i in 0..self.primary_clocks.len() {
            let PrimaryClockBinding { wire, dom_idx } = self.primary_clocks[i];
            if self.wires[wire as usize] != 0 {
                self.wires[wire as usize] = 0;
                if self.fanout.flags[wire as usize] != 0 {
                    self.notify_wire(wire);
                }
            }
            if self.prev_clk[dom_idx] != 0 {
                self.prev_clk[dom_idx] = 0;
                if self.clock_domains[dom_idx].has_falling {
                    self.scratch_edges.push(ClockEdge {
                        dom_idx,
                        is_rising: false,
                    });
                }
            }
        }
        if !self.scratch_edges.is_empty() {
            let _changed = self.sample_and_commit_scratch_edges();
        }
        self.eval_comb_if_dirty();

        self.scratch_oscg_edges.clear();
        for i in 0..self.oscgs.len() {
            let oscg = &mut self.oscgs[i];
            oscg.counter = oscg.counter.saturating_add(1);
            if oscg.counter >= oscg.half_period {
                oscg.counter = 0;
                oscg.level ^= 1;
                let wire = oscg.osc;
                let level = oscg.level;
                write_wire(&mut self.wires, wire, level);
                self.scratch_oscg_edges.push(OscgEdge {
                    dom_idx: self.oscg_dom[i],
                    wire,
                    is_rising: level != 0,
                });
            }
        }
        self.commit_oscg_edges();
        self.cycles = self.cycles.saturating_add(1);
    }

    /// Explicitly step `clki_edges` primary-clock rising edges (with PLL cascades) and optionally
    /// toggle every `OSCG` oscillator once.
    pub fn step_domain_cycle(&mut self, clki_edges: u32, oscg_toggle: bool) {
        let count = self.primary_clocks.len();
        for _ in 0..clki_edges {
            for i in 0..count {
                let wire = self.primary_clocks[i].wire;
                self.pulse_wire_posedge(wire, true);
            }
            self.cycles = self.cycles.saturating_add(1);
        }
        if oscg_toggle {
            self.scratch_oscg_edges.clear();
            for i in 0..self.oscgs.len() {
                let oscg = &mut self.oscgs[i];
                oscg.level ^= 1;
                let wire = oscg.osc;
                let level = oscg.level;
                write_wire(&mut self.wires, wire, level);
                self.scratch_oscg_edges.push(OscgEdge {
                    dom_idx: self.oscg_dom[i],
                    wire,
                    is_rising: level != 0,
                });
            }
            self.commit_oscg_edges();
        }
    }

    fn pulse_wire_posedge(&mut self, wire: WireId, cascade_pll: bool) {
        self.eval_comb_if_dirty();
        if self.wires[wire as usize] != 0 {
            if write_wire_changed(&mut self.wires, wire, 0) && self.fanout.flags[wire as usize] != 0
            {
                self.notify_wire(wire);
            }
            self.scratch_edges.clear();
            if let Some(&dom_idx) = self.clock_domain_by_wire.get(&wire) {
                self.prev_clk[dom_idx] = 0;
                if self.clock_domains[dom_idx].has_falling {
                    self.scratch_edges.push(ClockEdge {
                        dom_idx,
                        is_rising: false,
                    });
                    let _changed = self.sample_and_commit_scratch_edges();
                }
            }
            self.eval_comb_if_dirty();
        }
        let rose = write_wire_changed(&mut self.wires, wire, 1);
        if rose && self.fanout.flags[wire as usize] != 0 {
            self.notify_wire(wire);
        }
        self.scratch_edges.clear();
        if let Some(&dom_idx) = self.clock_domain_by_wire.get(&wire) {
            self.prev_clk[dom_idx] = 1;
            if self.clock_domains[dom_idx].has_rising {
                self.scratch_edges.push(ClockEdge {
                    dom_idx,
                    is_rising: true,
                });
                let _changed = self.sample_and_commit_scratch_edges();
            }
        }
        if cascade_pll {
            self.trigger_plls_on_wire(wire);
        }
        self.eval_comb_if_dirty();
    }

    fn trigger_plls_for_scratch_edges(&mut self) {
        if self.plls.is_empty() {
            return;
        }
        self.scratch_pll_triggers.clear();
        for &ClockEdge { dom_idx, is_rising } in &self.scratch_edges {
            if !is_rising {
                continue;
            }
            for &pll_idx in &self.clock_domains[dom_idx].pll_indices {
                self.scratch_pll_triggers.push(pll_idx);
            }
        }
        self.fire_triggered_plls();
    }

    fn trigger_plls_on_wire(&mut self, wire: WireId) {
        if self.plls.is_empty() {
            return;
        }
        self.scratch_pll_triggers.clear();
        for (pll_idx, pll) in self.plls.iter().enumerate() {
            if pll.clki == wire {
                self.scratch_pll_triggers.push(pll_idx as u32);
            }
        }
        self.fire_triggered_plls();
    }

    fn fire_triggered_plls(&mut self) {
        let trigger_count = self.scratch_pll_triggers.len();
        for ti in 0..trigger_count {
            let pll_idx = self.scratch_pll_triggers[ti] as usize;
            let out_drives_logic = self.pll_out_drives_logic[pll_idx];
            let clkop_dom = self.pll_clkop_dom[pll_idx];
            {
                let mut dst = DirtyTargets {
                    dirty_l0: &mut self.dirty_comb.l0,
                    dirty_l1: &mut self.dirty_comb.l1,
                    non_comb: NonCombDirtyTargets {
                        dff_queues: &mut self.dff_queues,
                        bram_queues: &mut self.bram_queues,
                        async_rst_dirty: &mut self.async_rst_dirty,
                        pll_dirty: &mut self.pll_dirty,
                    },
                };
                let pll = &mut self.plls[pll_idx];
                if pll.is_reset(&self.wires) {
                    if pll.forced_lock.is_none() {
                        pll.lock_counter = 0;
                        pll.locked = false;
                    }
                } else if pll.forced_lock.is_none() && !pll.locked {
                    pll.lock_counter = pll.lock_counter.saturating_add(1);
                    if pll.lock_counter >= pll.lock_delay_cycles {
                        pll.locked = true;
                    }
                }
                let _changed = pll.sync_lock_wires_notify(&mut self.wires, |w| {
                    notify_wire_changed(w, &self.fanout, &mut dst);
                });
            }
            let pll = &self.plls[pll_idx];
            let locked = pll.effective_lock(&self.wires);
            let enabled = pll.clkop_enabled && self.wires[pll.enclkop as usize] != 0;
            let emit_edges = if locked && enabled { pll.mult } else { 0 };
            let out_wires = [pll.clkop, pll.clkintfb, pll.clkos, pll.clkos2, pll.clkos3];

            for _ in 0..emit_edges {
                self.eval_comb_if_dirty();
                self.drive_pll_out_wires(out_wires, 1, out_drives_logic);
                if let Some(dom_idx) = clkop_dom {
                    self.prev_clk[dom_idx] = 1;
                    if self.clock_domains[dom_idx].has_rising {
                        self.scratch_edges.clear();
                        self.scratch_edges.push(ClockEdge {
                            dom_idx,
                            is_rising: true,
                        });
                        let _changed = self.sample_and_commit_scratch_edges();
                    }
                }
                self.eval_comb_if_dirty();
                self.drive_pll_out_wires(out_wires, 0, out_drives_logic);
                if let Some(dom_idx) = clkop_dom {
                    self.prev_clk[dom_idx] = 0;
                    if self.clock_domains[dom_idx].has_falling {
                        self.scratch_edges.clear();
                        self.scratch_edges.push(ClockEdge {
                            dom_idx,
                            is_rising: false,
                        });
                        let _changed = self.sample_and_commit_scratch_edges();
                    }
                }
            }
        }
    }

    #[inline]
    fn drive_pll_out_wires(&mut self, wires: [WireId; 5], level: u8, notify: bool) {
        if !notify {
            for w in wires {
                write_wire(&mut self.wires, w, level);
            }
            return;
        }
        let mut dst = DirtyTargets {
            dirty_l0: &mut self.dirty_comb.l0,
            dirty_l1: &mut self.dirty_comb.l1,
            non_comb: NonCombDirtyTargets {
                dff_queues: &mut self.dff_queues,
                bram_queues: &mut self.bram_queues,
                async_rst_dirty: &mut self.async_rst_dirty,
                pll_dirty: &mut self.pll_dirty,
            },
        };
        for w in wires {
            if write_wire_changed(&mut self.wires, w, level) && self.fanout.flags[w as usize] != 0 {
                notify_wire_changed(w, &self.fanout, &mut dst);
            }
        }
    }

    fn commit_oscg_edges(&mut self) {
        if self.scratch_oscg_edges.is_empty() {
            return;
        }
        self.scratch_edges.clear();
        for i in 0..self.scratch_oscg_edges.len() {
            let edge = self.scratch_oscg_edges[i];
            if edge.wire >= 2
                && edge.wire < self.sink_wire
                && self.fanout.flags[edge.wire as usize] != 0
            {
                self.notify_wire(edge.wire);
            }
            if let Some(dom_idx) = edge.dom_idx {
                self.prev_clk[dom_idx] = u8::from(edge.is_rising);
                let active = if edge.is_rising {
                    self.clock_domains[dom_idx].has_rising
                } else {
                    self.clock_domains[dom_idx].has_falling
                };
                if active {
                    self.scratch_edges.push(ClockEdge {
                        dom_idx,
                        is_rising: edge.is_rising,
                    });
                }
            }
        }
        if !self.scratch_edges.is_empty() {
            let _changed = self.sample_and_commit_scratch_edges();
        }
        self.eval_comb_if_dirty();
    }

    fn sample_and_commit_scratch_edges(&mut self) -> bool {
        let pre_settled = self.apply_async_resets();
        self.scratch_dffs.clear();
        self.scratch_dprs.clear();
        self.scratch_brams.clear();
        self.scratch_bram_reads.clear();
        self.scratch_mults.clear();

        let mut bram_epoch = 0u32;
        let single_edge = self.scratch_edges.len() == 1;

        for edge_idx in 0..self.scratch_edges.len() {
            let ClockEdge { dom_idx, is_rising } = self.scratch_edges[edge_idx];
            let dom = &self.clock_domains[dom_idx];
            if (is_rising && !dom.has_rising) || (!is_rising && !dom.has_falling) {
                continue;
            }
            let clk_wire = dom.wire;
            let dff_q_opt = if is_rising {
                dom.rising_dff_queue
            } else {
                dom.falling_dff_queue
            };
            if let Some(q_idx) = dff_q_opt {
                let queue = &mut self.dff_queues[q_idx as usize];
                let wires = &self.wires;
                let dff_q = &self.dff_q;
                let scratch_dffs = &mut self.scratch_dffs;
                queue.dirty.drain_ascending(|local_idx| {
                    let ff = queue.dffs[local_idx];
                    let cur_q = dff_q[ff.dff_idx as usize];
                    let next_q = ff.sample(wires, cur_q);
                    if next_q != cur_q {
                        scratch_dffs.push(PendingDff {
                            index: ff.dff_idx,
                            q_wire: ff.q,
                            next_q,
                        });
                    }
                });
            }

            for &dpr_idx in &dom.dpr_indices {
                let dpr = &self.dprams[dpr_idx as usize];
                if dpr.wck_inv != is_rising
                    && let Some(sample) = dpr.sample_write(dpr_idx, &self.wires)
                {
                    self.scratch_dprs.push(sample);
                }
            }

            let bram_q_opt = if is_rising {
                dom.rising_bram_queue
            } else {
                dom.falling_bram_queue
            };
            if let Some(q_idx) = bram_q_opt
                && !self.bram_queues[q_idx as usize].dirty.is_empty()
            {
                if bram_epoch == 0 {
                    self.bram_addr_epoch = self.bram_addr_epoch.wrapping_add(1);
                    if self.bram_addr_epoch == 0 {
                        for entry in &mut self.bram_addr_cache {
                            entry.epoch = 0;
                        }
                        self.bram_addr_epoch = 1;
                    }
                    bram_epoch = self.bram_addr_epoch;
                }
                let queue = &mut self.bram_queues[q_idx as usize];
                let brams = &self.brams;
                let wires = &self.wires;
                let buses = &self.bram_addr_buses;
                let cache = &mut self.bram_addr_cache;
                let scratch_brams = &mut self.scratch_brams;
                let scratch_reads = &mut self.scratch_bram_reads;
                queue.dirty.drain_ascending(|local_idx| {
                    let entry = queue.entries[local_idx];
                    let bram_idx = entry.bram_idx;
                    let bram = &brams[bram_idx as usize];
                    if single_edge
                        && (entry.hit_a ^ entry.hit_b)
                        && !bram.is_pdp_write()
                        && !bram.is_pdp_read()
                    {
                        let is_port_b = entry.hit_b;
                        let reg_mode = if is_port_b {
                            bram.port_b.reg_mode
                        } else {
                            bram.port_a.reg_mode
                        };
                        if reg_mode == Dp16kdRegMode::NoReg {
                            match bram
                                .sample_single_noreg_tdp(is_port_b, wires, buses, cache, bram_epoch)
                            {
                                FastBramSample::NoOp => return,
                                FastBramSample::FastRead { new_val } => {
                                    scratch_reads.push(PendingBramRead {
                                        bram_idx,
                                        is_port_b,
                                        new_val,
                                    });
                                    return;
                                }
                                FastBramSample::FullSample(ps) => {
                                    let mut full = Dp16kdEdgeSample {
                                        index: bram_idx,
                                        ..Dp16kdEdgeSample::default()
                                    };
                                    if is_port_b {
                                        full.port_b = ps;
                                    } else {
                                        full.port_a = ps;
                                    }
                                    scratch_brams.push(full);
                                    return;
                                }
                            }
                        }
                    }

                    let dst_entry = if !single_edge
                        && let Some(existing) =
                            scratch_brams.iter_mut().find(|s| s.index == bram_idx)
                    {
                        existing
                    } else {
                        scratch_brams.push(Dp16kdEdgeSample {
                            index: bram_idx,
                            ..Dp16kdEdgeSample::default()
                        });
                        let last = scratch_brams.len() - 1;
                        &mut scratch_brams[last]
                    };
                    if entry.hit_a {
                        dst_entry.port_a = bram.sample_port_a(wires, buses, cache, bram_epoch);
                        if bram.is_pdp_write() && dst_entry.port_a.we {
                            dst_entry.pdp_di_b = bram.sample_pdp_di_b(wires);
                        }
                    }
                    if entry.hit_b {
                        dst_entry.port_b = bram.sample_port_b(wires, buses, cache, bram_epoch);
                    }
                });
            }

            if is_rising && !dom.mult_indices.is_empty() {
                for &mult_idx in &dom.mult_indices {
                    let mult = &self.mults[mult_idx as usize];
                    let cfgs = [
                        mult.reg_a_cfg,
                        mult.reg_b_cfg,
                        mult.reg_pipe_cfg,
                        mult.reg_out_cfg,
                    ];
                    let mut mask = 0u8;
                    for (bit, cfg) in cfgs.iter().enumerate() {
                        if cfg.is_some_and(|s| s.clk == clk_wire) {
                            mask |= 1u8 << bit;
                        }
                    }
                    if mask != 0 {
                        let entry = if !single_edge
                            && let Some(existing) =
                                self.scratch_mults.iter_mut().find(|s| s.index == mult_idx)
                        {
                            existing
                        } else {
                            let mut ce_mask = 0u8;
                            let mut rst_mask = 0u8;
                            for (bit, cfg) in cfgs.iter().enumerate() {
                                if let Some(s) = cfg {
                                    if self.wires[s.ce as usize] != 0 {
                                        ce_mask |= 1u8 << bit;
                                    }
                                    if self.wires[s.rst as usize] != 0 {
                                        rst_mask |= 1u8 << bit;
                                    }
                                }
                            }
                            self.scratch_mults.push(MultEdgeSample {
                                index: mult_idx,
                                clk_mask: 0,
                                raw_a: mult.read_raw_a(&self.wires),
                                raw_sa: self.wires[mult.signed_a as usize],
                                raw_b: mult.read_raw_b(&self.wires),
                                raw_sb: self.wires[mult.signed_b as usize],
                                ce_mask,
                                rst_mask,
                            });
                            let last = self.scratch_mults.len() - 1;
                            &mut self.scratch_mults[last]
                        };
                        entry.clk_mask |= mask;
                    }
                }
            }
        }

        // Commit all sampled writes only after sampling finishes across all active domains.
        let mut changed = false;
        let sink_wire = self.sink_wire;
        {
            let mut dst = DirtyTargets {
                dirty_l0: &mut self.dirty_comb.l0,
                dirty_l1: &mut self.dirty_comb.l1,
                non_comb: NonCombDirtyTargets {
                    dff_queues: &mut self.dff_queues,
                    bram_queues: &mut self.bram_queues,
                    async_rst_dirty: &mut self.async_rst_dirty,
                    pll_dirty: &mut self.pll_dirty,
                },
            };
            for item in &self.scratch_dffs {
                self.dff_q[item.index as usize] = item.next_q;
                if item.q_wire != sink_wire {
                    let w = item.q_wire as usize;
                    if self.wires[w] != item.next_q {
                        self.wires[w] = item.next_q;
                        notify_wire_changed(item.q_wire, &self.fanout, &mut dst);
                        changed = true;
                    }
                }
            }
            for item in &self.scratch_dprs {
                let slot = &mut self.dprams[item.index as usize].mem[usize::from(item.addr)];
                if *slot != item.data {
                    *slot = item.data;
                    super::sim_dirty::set_bitset_bit(
                        dst.dirty_l0,
                        dst.dirty_l1,
                        self.dpr_exec_op[item.index as usize],
                    );
                    changed = true;
                }
            }
            for item in &self.scratch_bram_reads {
                if self.brams[item.bram_idx as usize].commit_fast_read_notify(
                    item.is_port_b,
                    item.new_val,
                    &mut self.wires,
                    |w| notify_wire_changed(w, &self.fanout, &mut dst),
                ) {
                    changed = true;
                }
            }
            for item in &self.scratch_brams {
                let res =
                    self.brams[item.index as usize].commit_notify(item, &mut self.wires, |w| {
                        notify_wire_changed(w, &self.fanout, &mut dst)
                    });
                if res.output_changed {
                    changed = true;
                }
                if res.keep_a_dirty {
                    let loc = self.bram_queue_locs[item.index as usize].port_a;
                    if loc.is_valid() {
                        dst.non_comb.bram_queues[loc.queue_idx as usize]
                            .dirty
                            .set(loc.local_idx);
                    }
                }
                if res.keep_b_dirty {
                    let loc = self.bram_queue_locs[item.index as usize].port_b;
                    if loc.is_valid() {
                        dst.non_comb.bram_queues[loc.queue_idx as usize]
                            .dirty
                            .set(loc.local_idx);
                    }
                }
            }
            for item in &self.scratch_mults {
                if self.mults[item.index as usize].commit_notify(item, &mut self.wires, |w| {
                    notify_wire_changed(w, &self.fanout, &mut dst);
                }) {
                    changed = true;
                }
            }
        }
        let post_settled = if changed || pre_settled {
            self.apply_async_resets()
        } else {
            false
        };
        pre_settled || changed || post_settled
    }

    fn resolve_clock_wire(&self, name: &str) -> Result<WireId, FpgaError> {
        if let Some(port) = self.ports.get(name)
            && port.wires.len() == 1
        {
            return Ok(port.wires[0]);
        }
        if let Some(wires) = self.netnames.get(name)
            && wires.len() == 1
        {
            return Ok(wires[0]);
        }
        Err(FpgaError::UnknownClock(name.to_string()))
    }
}
