//! Event-driven, topologically levelized, zero-allocation-per-tick gate-level RTL simulator.
//!
//! Uses iterative Tarjan strongly-connected-component decomposition, branchless 4-input LUT
//! lowering, 2-level hierarchical dirty-bitset topological propagation, and per-clock-edge
//! event-driven sequential queues so only affected combinational cones, flip-flops, and block RAMs
//! execute on each tick while preserving 100% bit-exact gate-level semantics.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::FpgaError;
use super::ecp5_cells::{
    BramAddrCacheEntry, Ccu2cOp, CtrlMux, DffCell, Dp16kdCell, Dp16kdEdgeSample, Dpr16x4Cell,
    DprWriteSample, FastOp32, Mult18x18Cell, MultEdgeSample, OscgCell, PendingBramRead, PllCell,
    TristateNet, WIRE_ONE, WIRE_ZERO, WireId, write_wire, write_wire_changed,
};
use super::sim_compile::compile_module;
use super::sim_dirty::{
    BramEdgeQueue, BramQueueLocs, DffEdgeQueue, DirtyTargets, NonCombDirtyTargets, SeqFanoutTarget,
    TwoLevelBitset, WireFanout, notify_wire_changed,
};
use super::sim_eval::{
    CombEvalCtx, FastExecOps, LoopRuntime, LoopScc, eval_dirty_pass, eval_full_pass,
    exec_loop_scc_with_sample,
};
use super::yosys::{YosysModule, YosysNetlist, YosysPortDir};

const MAX_ASYNC_SETTLE_ITERS: usize = 8;
pub(crate) const DEFAULT_MAX_LOOP_DELTA: u32 = 1;

/// Optional deterministic or entropy-injecting hook for breaking combinational loop SCCs.
pub trait CombinationalLoopHook: Send + Sync {
    /// Sample an override value for `loop_id` at simulation `cycle`.
    ///
    /// Returning `Some(bit)` forces the representative output wire of the SCC before propagating
    /// its remaining cells; returning `None` falls back to bounded delta-cycle evaluation.
    fn sample(&mut self, cycle: u64, loop_id: u32) -> Option<bool>;
}

/// Summary statistics for a compiled [`RtlSim`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtlSimStats {
    /// Total primitive cells compiled (excluding ignored metadata such as `$scopeinfo`).
    pub cell_count: usize,
    /// Total combinational evaluation operations (acyclic + cyclic).
    pub comb_op_count: usize,
    /// Number of combinational operations belonging to cyclic SCCs.
    pub loop_op_count: usize,
    /// Number of flip-flops (`TRELLIS_FF` and generic `$_DFF_*` / `$_SDFF_*` / `$_ADFF_*`).
    pub dff_count: usize,
    /// Number of `DP16KD` block RAMs.
    pub bram_count: usize,
    /// Number of `TRELLIS_DPR16X4` distributed RAMs.
    pub dpram_count: usize,
    /// Number of `MULT18X18D` multiplier blocks.
    pub mult_count: usize,
    /// Number of `EHXPLLL` phase-locked loops.
    pub pll_count: usize,
    /// Number of `OSCG` internal oscillators.
    pub oscg_count: usize,
    /// Number of resolved tristate nets (`inout` ports, `$_TBUF_`, `BB`, `TRELLIS_IO`).
    pub tristate_count: usize,
    /// Total compact wire slots (including constants `0` and `1`).
    pub wire_count: usize,
    /// Number of distinct non-constant clock domains.
    pub clock_domain_count: usize,
    /// Compact wire IDs for each clock domain.
    pub clock_domain_wires: Vec<WireId>,
    /// Total clock cycles advanced via stepping calls.
    pub cycles: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct PortBinding {
    pub dir: YosysPortDir,
    pub wires: Vec<WireId>,
}

/// Port direction and bit width metadata returned by [`RtlSim::port_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortInfo {
    /// Port direction.
    pub dir: YosysPortDir,
    /// Port width in bits.
    pub width: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PrimaryClockBinding {
    pub wire: WireId,
    pub dom_idx: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct ClockDomain {
    pub wire: WireId,
    pub rising_dff_queue: Option<u32>,
    pub falling_dff_queue: Option<u32>,
    pub rising_bram_queue: Option<u32>,
    pub falling_bram_queue: Option<u32>,
    pub dpr_indices: Vec<u32>,
    pub mult_indices: Vec<u32>,
    pub pll_indices: Vec<u32>,
    pub has_rising: bool,
    pub has_falling: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct AsyncResetGroup {
    pub cond: CtrlMux,
    pub dff_indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EvalSegment {
    Acyclic {
        start: u32,
        len: u32,
    },
    Loop {
        start: u32,
        len: u32,
        loop_id: u32,
        rep_wire: WireId,
    },
}

pub(crate) struct PendingDff {
    pub index: u32,
    pub q_wire: WireId,
    pub next_q: u8,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ClockEdge {
    pub dom_idx: usize,
    pub is_rising: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OscgEdge {
    pub dom_idx: Option<usize>,
    pub wire: WireId,
    pub is_rising: bool,
}

/// Compiled, deterministic, snapshot-able gate-level RTL simulator.
pub struct RtlSim {
    pub(crate) topology_digest: [u8; 32],
    pub(crate) wire_count: usize,
    pub(crate) sink_wire: WireId,
    pub(crate) cell_count: usize,
    pub(crate) comb_op_count: usize,
    pub(crate) loop_op_count: usize,
    pub(crate) ports: BTreeMap<String, PortBinding>,
    pub(crate) netnames: BTreeMap<String, Vec<WireId>>,
    pub(crate) exec_ops: FastExecOps,
    pub(crate) loop_sccs: Vec<LoopScc>,
    pub(crate) loop_scc_settled: Vec<bool>,
    pub(crate) loop_ops: Vec<FastOp32>,
    pub(crate) dpr_exec_op: Vec<u32>,
    pub(crate) tristate_exec_op: Vec<u32>,
    pub(crate) fanout: WireFanout,
    pub(crate) dirty_comb: TwoLevelBitset,
    pub(crate) has_loops: bool,
    pub(crate) ccu2cs: Vec<Ccu2cOp>,
    pub(crate) dffs: Vec<DffCell>,
    pub(crate) dff_queues: Vec<DffEdgeQueue>,
    pub(crate) dff_queue_loc: Vec<SeqFanoutTarget>,
    pub(crate) async_rst_groups: Vec<AsyncResetGroup>,
    pub(crate) dff_q: Vec<u8>,
    pub(crate) dprams: Vec<Dpr16x4Cell>,
    pub(crate) brams: Vec<Dp16kdCell>,
    pub(crate) bram_queues: Vec<BramEdgeQueue>,
    pub(crate) bram_queue_locs: Vec<BramQueueLocs>,
    pub(crate) bram_addr_buses: Vec<[WireId; 14]>,
    pub(crate) bram_addr_cache: Vec<BramAddrCacheEntry>,
    pub(crate) bram_addr_epoch: u32,
    pub(crate) async_brams: Vec<u32>,
    pub(crate) mults: Vec<Mult18x18Cell>,
    pub(crate) plls: Vec<PllCell>,
    pub(crate) pll_clkop_dom: Vec<Option<usize>>,
    pub(crate) pll_out_drives_logic: Vec<bool>,
    pub(crate) oscgs: Vec<OscgCell>,
    pub(crate) oscg_dom: Vec<Option<usize>>,
    pub(crate) tristates: Vec<TristateNet>,
    pub(crate) tristate_by_wire: BTreeMap<WireId, u32>,
    pub(crate) gsr_wire: Option<WireId>,
    pub(crate) has_const_async_rst: bool,
    pub(crate) gsr_active: bool,
    pub(crate) clock_domains: Vec<ClockDomain>,
    pub(crate) clock_domain_by_wire: BTreeMap<WireId, usize>,
    pub(crate) primary_clocks: Vec<PrimaryClockBinding>,
    pub(crate) wires: Vec<u8>,
    pub(crate) prev_clk: Vec<u8>,
    pub(crate) full_comb_dirty: bool,
    pub(crate) async_rst_dirty: bool,
    pub(crate) pll_dirty: bool,
    pub(crate) loops_unstable: bool,
    pub(crate) cycles: u64,
    pub(crate) max_loop_delta: u32,
    pub(crate) loop_hook: Option<Box<dyn CombinationalLoopHook>>,
    // Pre-allocated scratch buffers for zero-allocation clock ticking.
    pub(crate) scratch_dffs: Vec<PendingDff>,
    pub(crate) scratch_dprs: Vec<DprWriteSample>,
    pub(crate) scratch_brams: Vec<Dp16kdEdgeSample>,
    pub(crate) scratch_bram_reads: Vec<PendingBramRead>,
    pub(crate) scratch_mults: Vec<MultEdgeSample>,
    pub(crate) scratch_edges: Vec<ClockEdge>,
    pub(crate) scratch_pll_triggers: Vec<u32>,
    pub(crate) scratch_oscg_edges: Vec<OscgEdge>,
}

impl core::fmt::Debug for RtlSim {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RtlSim")
            .field("stats", &self.stats())
            .field("has_loop_hook", &self.loop_hook.is_some())
            .finish()
    }
}

impl RtlSim {
    /// Compile the top-level module of a parsed [`YosysNetlist`].
    pub fn from_netlist(netlist: &YosysNetlist) -> Result<Self, FpgaError> {
        let (_name, module) = netlist.top_module()?;
        Self::from_module(module)
    }

    /// Compile a single [`YosysModule`] into a flat, topologically levelized simulator.
    pub fn from_module(module: &YosysModule) -> Result<Self, FpgaError> {
        compile_module(module)
    }

    /// Restore all FFs to `REGSET`, all BRAMs/DPRAMs to their initial `INITVAL`, and clear clocks.
    pub fn reset(&mut self) {
        self.wires[..=self.wire_count].fill(0);
        self.wires[WIRE_ONE as usize] = 1;
        for (idx, ff) in self.dffs.iter().enumerate() {
            self.dff_q[idx] = ff.regset;
            self.wires[ff.q as usize] = ff.regset;
        }
        for dpr in &mut self.dprams {
            dpr.mem = dpr.init;
        }
        for bram in &mut self.brams {
            bram.reset();
            bram.drive_outputs(&mut self.wires);
        }
        for mult in &mut self.mults {
            mult.reset();
        }
        for pll in &mut self.plls {
            pll.reset();
            let _changed = pll.sync_lock_wires_notify(&mut self.wires, |_w| {});
        }
        for oscg in &mut self.oscgs {
            oscg.reset();
            write_wire(&mut self.wires, oscg.osc, 0);
        }
        for ts in &mut self.tristates {
            ts.pull_up = false;
            ts.ext_drive_low = false;
            ts.ext_override = None;
        }
        self.prev_clk.fill(0);
        self.cycles = 0;
        self.gsr_active = self.gsr_wire.is_some_and(|w| self.wires[w as usize] == 0);
        self.dirty_comb.clear_all();
        self.loop_scc_settled.fill(false);
        self.mark_all_seq_dirty();
        self.full_comb_dirty = true;
        self.async_rst_dirty = true;
        self.pll_dirty = true;
        self.loops_unstable = self.has_loops;
        self.eval_comb();
    }

    /// Install or remove a pluggable [`CombinationalLoopHook`].
    pub fn set_loop_hook(&mut self, hook: Option<Box<dyn CombinationalLoopHook>>) {
        self.loop_hook = hook;
        if self.has_loops {
            self.loops_unstable = true;
            self.loop_scc_settled.fill(false);
            for scc in &self.loop_sccs {
                self.dirty_comb.set(scc.exec_op_idx);
            }
        }
    }

    /// Configure the number of delta passes run over each cyclic SCC when no hook overrides it.
    pub fn set_max_delta_passes(&mut self, passes: u32) {
        self.max_loop_delta = passes.max(1);
        if self.has_loops {
            self.loops_unstable = true;
            self.loop_scc_settled.fill(false);
            for scc in &self.loop_sccs {
                self.dirty_comb.set(scc.exec_op_idx);
            }
        }
    }

    /// Return the exact count of combinational operations inside cyclic SCCs.
    #[must_use]
    pub const fn comb_loop_cell_count(&self) -> usize {
        self.loop_op_count
    }

    /// Return the total number of cycles stepped since creation or last [`Self::reset`].
    #[must_use]
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Return `true` if top-level `port` exists.
    #[must_use]
    pub fn has_port(&self, port: &str) -> bool {
        self.ports.contains_key(port)
    }

    /// Return direction and width metadata for top-level `port`.
    #[must_use]
    pub fn port_info(&self, port: &str) -> Option<PortInfo> {
        self.ports.get(port).map(|p| PortInfo {
            dir: p.dir,
            width: p.wires.len(),
        })
    }

    /// Return compilation and runtime statistics.
    #[must_use]
    pub fn stats(&self) -> RtlSimStats {
        RtlSimStats {
            cell_count: self.cell_count,
            comb_op_count: self.comb_op_count,
            loop_op_count: self.loop_op_count,
            dff_count: self.dffs.len(),
            bram_count: self.brams.len(),
            dpram_count: self.dprams.len(),
            mult_count: self.mults.len(),
            pll_count: self.plls.len(),
            oscg_count: self.oscgs.len(),
            tristate_count: self.tristates.len(),
            wire_count: self.wire_count,
            clock_domain_count: self.clock_domains.len(),
            clock_domain_wires: self.clock_domains.iter().map(|d| d.wire).collect(),
            cycles: self.cycles,
        }
    }

    /// Drive an input or inout port from the low bits of `val` and propagate combinational logic.
    pub fn set_input(&mut self, port: &str, val: u64) -> Result<(), FpgaError> {
        self.set_input_deferred(port, val)?;
        self.eval_comb_if_dirty();
        Ok(())
    }

    /// Drive an input or inout port without immediately invoking [`Self::eval_comb`].
    pub fn set_input_deferred(&mut self, port: &str, val: u64) -> Result<(), FpgaError> {
        let binding = self
            .ports
            .get(port)
            .ok_or_else(|| FpgaError::UnknownPort(port.to_string()))?;
        if binding.dir == YosysPortDir::Output {
            return Err(FpgaError::PortDirectionMismatch {
                port: port.to_string(),
                expected: "input or inout",
            });
        }
        let dir = binding.dir;
        let bit_count = binding.wires.len();
        for bit in 0..bit_count {
            let wire = self.ports[port].wires[bit];
            let bit_val = if bit < u64::BITS as usize {
                ((val >> bit) & 1) != 0
            } else {
                false
            };
            if dir == YosysPortDir::Inout
                && let Some(&ts_idx) = self.tristate_by_wire.get(&wire)
            {
                let ts = &mut self.tristates[ts_idx as usize];
                if ts.ext_override != Some(bit_val) {
                    ts.ext_override = Some(bit_val);
                    self.dirty_comb.set(self.tristate_exec_op[ts_idx as usize]);
                }
            } else if write_wire_changed(&mut self.wires, wire, u8::from(bit_val)) {
                self.notify_wire(wire);
            }
        }
        Ok(())
    }

    /// Drive a single bit of an input or inout port and propagate combinational logic.
    pub fn set_input_bit(&mut self, port: &str, bit: usize, val: bool) -> Result<(), FpgaError> {
        self.set_input_bit_deferred(port, bit, val)?;
        self.eval_comb_if_dirty();
        Ok(())
    }

    /// Drive a single bit of an input or inout port without invoking [`Self::eval_comb`].
    pub fn set_input_bit_deferred(
        &mut self,
        port: &str,
        bit: usize,
        val: bool,
    ) -> Result<(), FpgaError> {
        let binding = self
            .ports
            .get(port)
            .ok_or_else(|| FpgaError::UnknownPort(port.to_string()))?;
        if binding.dir == YosysPortDir::Output {
            return Err(FpgaError::PortDirectionMismatch {
                port: port.to_string(),
                expected: "input or inout",
            });
        }
        let dir = binding.dir;
        let wire = *binding
            .wires
            .get(bit)
            .ok_or_else(|| FpgaError::PortBitOutOfRange {
                port: port.to_string(),
                bit,
                width: binding.wires.len(),
            })?;
        if dir == YosysPortDir::Inout
            && let Some(&ts_idx) = self.tristate_by_wire.get(&wire)
        {
            let ts = &mut self.tristates[ts_idx as usize];
            if ts.ext_override != Some(val) {
                ts.ext_override = Some(val);
                self.dirty_comb.set(self.tristate_exec_op[ts_idx as usize]);
            }
        } else if write_wire_changed(&mut self.wires, wire, u8::from(val)) {
            self.notify_wire(wire);
        }
        Ok(())
    }

    /// Configure external open-drain pull-down and pull-up state on a tristate `inout` pin.
    ///
    /// Clears any prior `set_input` / `set_input_bit` override on that pin.
    pub fn set_inout_pull(
        &mut self,
        port: &str,
        bit: usize,
        drive_low: bool,
        pull_up: bool,
    ) -> Result<(), FpgaError> {
        let binding = self
            .ports
            .get(port)
            .ok_or_else(|| FpgaError::UnknownPort(port.to_string()))?;
        if binding.dir != YosysPortDir::Inout {
            return Err(FpgaError::PortDirectionMismatch {
                port: port.to_string(),
                expected: "inout",
            });
        }
        let wire = *binding
            .wires
            .get(bit)
            .ok_or_else(|| FpgaError::PortBitOutOfRange {
                port: port.to_string(),
                bit,
                width: binding.wires.len(),
            })?;
        if let Some(&ts_idx) = self.tristate_by_wire.get(&wire) {
            let ts = &mut self.tristates[ts_idx as usize];
            if ts.ext_override.is_some() || ts.ext_drive_low != drive_low || ts.pull_up != pull_up {
                ts.ext_override = None;
                ts.ext_drive_low = drive_low;
                ts.pull_up = pull_up;
                self.dirty_comb.set(self.tristate_exec_op[ts_idx as usize]);
            }
        }
        self.eval_comb_if_dirty();
        Ok(())
    }

    /// Read the low up-to-64 bits of any top-level port (LSB-first).
    pub fn get_output(&self, port: &str) -> Result<u64, FpgaError> {
        let binding = self
            .ports
            .get(port)
            .ok_or_else(|| FpgaError::UnknownPort(port.to_string()))?;
        let mut acc = 0u64;
        for (bit, &wire) in binding.wires.iter().enumerate().take(u64::BITS as usize) {
            acc |= u64::from(self.wires[wire as usize]) << bit;
        }
        Ok(acc)
    }

    /// Read a single bit of any top-level port.
    pub fn get_output_bit(&self, port: &str, bit: usize) -> Result<bool, FpgaError> {
        let binding = self
            .ports
            .get(port)
            .ok_or_else(|| FpgaError::UnknownPort(port.to_string()))?;
        let &wire = binding
            .wires
            .get(bit)
            .ok_or_else(|| FpgaError::PortBitOutOfRange {
                port: port.to_string(),
                bit,
                width: binding.wires.len(),
            })?;
        Ok(self.wires[wire as usize] != 0)
    }

    /// Read a named internal net vector as LSB-first booleans.
    pub fn read_net_by_name(&self, name: &str) -> Result<Vec<bool>, FpgaError> {
        let wires = self
            .netnames
            .get(name)
            .ok_or_else(|| FpgaError::UnknownNet(name.to_string()))?;
        Ok(wires.iter().map(|&w| self.wires[w as usize] != 0).collect())
    }

    /// Read the low up-to-64 bits of a named internal net as an integer.
    pub fn read_net_u64(&self, name: &str) -> Result<u64, FpgaError> {
        let wires = self
            .netnames
            .get(name)
            .ok_or_else(|| FpgaError::UnknownNet(name.to_string()))?;
        let mut acc = 0u64;
        for (bit, &wire) in wires.iter().enumerate().take(u64::BITS as usize) {
            acc |= u64::from(self.wires[wire as usize]) << bit;
        }
        Ok(acc)
    }

    /// Return the number of `DP16KD` block RAM instances.
    #[must_use]
    pub fn bram_count(&self) -> usize {
        self.brams.len()
    }

    /// Return the instance name of `DP16KD` `idx`, if in range.
    #[must_use]
    pub fn bram_name(&self, idx: usize) -> Option<&str> {
        self.brams.get(idx).map(|b| b.name.as_str())
    }

    /// Read the low 8 data bits of all 2,048 words of `DP16KD` `idx`.
    #[must_use]
    pub fn bram_read_bytes(&self, idx: usize) -> Option<Vec<u8>> {
        self.brams.get(idx).map(Dp16kdCell::read_bytes)
    }

    /// Borrow the raw 2,048 9-bit words of `DP16KD` `idx`.
    #[must_use]
    pub fn bram_read_words(&self, idx: usize) -> Option<&[u16]> {
        self.brams.get(idx).map(|b| b.mem.as_slice())
    }

    /// Force the `LOCK` output of every `EHXPLLL` instance and propagate combinational logic.
    pub fn drive_pll_lock(&mut self, locked: bool) {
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
        for pll in &mut self.plls {
            pll.forced_lock = Some(locked);
            let _changed = pll.sync_lock_wires_notify(&mut self.wires, |w| {
                notify_wire_changed(w, &self.fanout, &mut dst);
            });
        }
        self.eval_comb_if_dirty();
    }

    /// Clear any manual override installed by [`Self::drive_pll_lock`].
    pub fn clear_pll_lock_override(&mut self) {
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
        for pll in &mut self.plls {
            pll.forced_lock = None;
            let _changed = pll.sync_lock_wires_notify(&mut self.wires, |w| {
                notify_wire_changed(w, &self.fanout, &mut dst);
            });
        }
        self.eval_comb_if_dirty();
    }

    /// Set the automatic lock delay (in `CLKI` rising edges while `!RST`) for all `EHXPLLL` cells.
    pub fn set_pll_lock_delay(&mut self, cycles: u32) {
        for pll in &mut self.plls {
            pll.lock_delay_cycles = cycles;
        }
    }

    /// Override the toggle divisor (`>= 2`) for all `OSCG` instances.
    pub fn set_oscg_divisor(&mut self, div: u32) {
        for oscg in &mut self.oscgs {
            oscg.set_divisor(div);
        }
    }

    #[inline]
    pub(crate) fn notify_wire(&mut self, wire: WireId) {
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
        notify_wire_changed(wire, &self.fanout, &mut dst);
    }

    pub(crate) fn mark_all_seq_dirty(&mut self) {
        for q in &mut self.dff_queues {
            q.dirty.set_all();
        }
        for q in &mut self.bram_queues {
            q.dirty.set_all();
        }
    }

    fn sync_plls(&mut self) {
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
        for pll in &mut self.plls {
            if pll.is_reset(&self.wires) && pll.forced_lock.is_none() {
                pll.lock_counter = 0;
                pll.locked = false;
            }
            let _changed = pll.sync_lock_wires_notify(&mut self.wires, |w| {
                notify_wire_changed(w, &self.fanout, &mut dst);
            });
        }
    }

    /// Evaluate only dirty combinational sub-cones (or active cyclic SCCs) in topological order.
    #[inline]
    pub(crate) fn eval_comb_if_dirty(&mut self) {
        if self.full_comb_dirty {
            self.eval_comb();
            return;
        }
        let loop_active = self.has_loops && (self.loops_unstable || self.loop_hook.is_some());
        if self.dirty_comb.is_empty() && !self.async_rst_dirty && !self.pll_dirty {
            if !loop_active {
                return;
            }
            if self.loop_hook.is_some() {
                self.eval_hooked_loops_fast();
                return;
            }
        }
        self.eval_comb_dirty_slow(loop_active);
    }

    /// Fast path when no acyclic wire is dirty and only hooked cyclic SCCs need sampling.
    fn eval_hooked_loops_fast(&mut self) {
        let scc_count = self.loop_sccs.len();
        let mut any_changed = false;
        let mut next_unhandled = scc_count;

        for idx in 0..scc_count {
            let scc = self.loop_sccs[idx];
            let hooked = self
                .loop_hook
                .as_mut()
                .and_then(|hook| hook.sample(self.cycles, scc.loop_id));
            if let Some(bit) = hooked
                && self.loop_scc_settled[idx]
                && (!scc.rep_wire_valid || (self.wires[scc.rep_wire as usize] != 0) == bit)
            {
                continue;
            }
            let ctx = CombEvalCtx {
                ccu2cs: &self.ccu2cs,
                dprams: &self.dprams,
                mults: &self.mults,
                tristates: &self.tristates,
                loop_sccs: &self.loop_sccs,
                loop_ops: &self.loop_ops,
                fanout: &self.fanout,
                sink_wire: self.sink_wire,
                max_delta: self.max_loop_delta,
                cycles: self.cycles,
                active_l1_words: self.dirty_comb.active_l1_words,
            };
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
            if exec_loop_scc_with_sample(
                idx,
                hooked,
                &mut self.wires,
                &ctx,
                &mut dst,
                &mut self.loop_scc_settled,
                true,
            ) {
                any_changed = true;
            }
            if !self.dirty_comb.is_empty() || self.async_rst_dirty || self.pll_dirty {
                next_unhandled = idx + 1;
                break;
            }
        }

        if next_unhandled < scc_count {
            for idx in next_unhandled..scc_count {
                self.dirty_comb.set(self.loop_sccs[idx].exec_op_idx);
            }
            self.eval_comb_dirty_slow_with_initial(false, any_changed);
            return;
        }
        if !self.dirty_comb.is_empty() || self.async_rst_dirty || self.pll_dirty {
            self.eval_comb_dirty_slow_with_initial(false, any_changed);
            return;
        }
        self.loops_unstable = any_changed;
    }

    #[inline(never)]
    fn eval_comb_dirty_slow(&mut self, loop_active: bool) {
        self.eval_comb_dirty_slow_with_initial(loop_active, false);
    }

    fn eval_comb_dirty_slow_with_initial(&mut self, loop_active: bool, initial_loop_changed: bool) {
        if self.pll_dirty {
            self.pll_dirty = false;
            self.sync_plls();
        }

        let mut loop_changed = initial_loop_changed;
        let mut mark_loops = loop_active;
        for _ in 0..MAX_ASYNC_SETTLE_ITERS {
            if mark_loops {
                for scc in &self.loop_sccs {
                    self.dirty_comb.set(scc.exec_op_idx);
                }
            }
            if !self.dirty_comb.is_empty() {
                let ctx = CombEvalCtx {
                    ccu2cs: &self.ccu2cs,
                    dprams: &self.dprams,
                    mults: &self.mults,
                    tristates: &self.tristates,
                    loop_sccs: &self.loop_sccs,
                    loop_ops: &self.loop_ops,
                    fanout: &self.fanout,
                    sink_wire: self.sink_wire,
                    max_delta: self.max_loop_delta,
                    cycles: self.cycles,
                    active_l1_words: self.dirty_comb.active_l1_words,
                };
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
                let mut loops = LoopRuntime {
                    settled: &mut self.loop_scc_settled,
                    hook: &mut self.loop_hook,
                };
                let pass_loop_changed =
                    eval_dirty_pass(&self.exec_ops, &mut self.wires, &ctx, &mut dst, &mut loops);
                loop_changed = pass_loop_changed || initial_loop_changed;
            }
            if !self.apply_async_resets() {
                break;
            }
            mark_loops = loop_active || loop_changed;
        }
        self.loops_unstable = loop_changed;
    }

    /// Evaluate the complete flat levelized combinational netlist and enforce asynchronous resets.
    pub fn eval_comb(&mut self) {
        self.wires[WIRE_ZERO as usize] = 0;
        self.wires[WIRE_ONE as usize] = 1;
        self.pll_dirty = false;
        self.sync_plls();

        let mut loop_changed = false;
        for _ in 0..MAX_ASYNC_SETTLE_ITERS {
            let ctx = CombEvalCtx {
                ccu2cs: &self.ccu2cs,
                dprams: &self.dprams,
                mults: &self.mults,
                tristates: &self.tristates,
                loop_sccs: &self.loop_sccs,
                loop_ops: &self.loop_ops,
                fanout: &self.fanout,
                sink_wire: self.sink_wire,
                max_delta: self.max_loop_delta,
                cycles: self.cycles,
                active_l1_words: self.dirty_comb.active_l1_words,
            };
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
            let mut loops = LoopRuntime {
                settled: &mut self.loop_scc_settled,
                hook: &mut self.loop_hook,
            };
            loop_changed =
                eval_full_pass(&self.exec_ops, &mut self.wires, &ctx, &mut dst, &mut loops);
            if !self.apply_async_resets() {
                break;
            }
        }
        self.full_comb_dirty = false;
        self.loops_unstable = loop_changed;
    }

    #[inline]
    pub(crate) fn apply_async_resets(&mut self) -> bool {
        if !self.async_rst_dirty && !self.gsr_active && !self.has_const_async_rst {
            return false;
        }
        self.apply_async_resets_slow()
    }

    #[cold]
    #[inline(never)]
    fn apply_async_resets_slow(&mut self) -> bool {
        self.async_rst_dirty = false;
        let mut changed = false;
        let gsr_active = self.gsr_wire.is_some_and(|w| self.wires[w as usize] == 0);
        self.gsr_active = gsr_active;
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
        if gsr_active {
            for (idx, ff) in self.dffs.iter().enumerate() {
                if ff.gsr_enabled && self.dff_q[idx] != ff.regset {
                    self.dff_q[idx] = ff.regset;
                    let loc = self.dff_queue_loc[idx];
                    if loc.is_valid() {
                        dst.non_comb.dff_queues[loc.queue_idx as usize]
                            .dirty
                            .set(loc.local_idx);
                    }
                    if ff.q != self.sink_wire && self.wires[ff.q as usize] != ff.regset {
                        self.wires[ff.q as usize] = ff.regset;
                        notify_wire_changed(ff.q, &self.fanout, &mut dst);
                    }
                    changed = true;
                }
            }
            for (b_idx, bram) in self.brams.iter_mut().enumerate() {
                if bram.gsr_enabled
                    && (bram.latch_a != 0
                        || bram.oreg_a != 0
                        || bram.latch_b != 0
                        || bram.oreg_b != 0)
                {
                    let _any = bram.clear_outputs_notify(&mut self.wires, |w| {
                        notify_wire_changed(w, &self.fanout, &mut dst);
                    });
                    mark_bram_locs_dirty(self.bram_queue_locs[b_idx], dst.non_comb.bram_queues);
                    changed = true;
                }
            }
        }
        for group in &self.async_rst_groups {
            if !group.cond.eval(&self.wires) {
                continue;
            }
            for &idx in &group.dff_indices {
                let ff = &self.dffs[idx as usize];
                let target = ff.sr_val(&self.wires);
                if self.dff_q[idx as usize] != target {
                    self.dff_q[idx as usize] = target;
                    let loc = self.dff_queue_loc[idx as usize];
                    if loc.is_valid() {
                        dst.non_comb.dff_queues[loc.queue_idx as usize]
                            .dirty
                            .set(loc.local_idx);
                    }
                    if ff.q != self.sink_wire && self.wires[ff.q as usize] != target {
                        self.wires[ff.q as usize] = target;
                        notify_wire_changed(ff.q, &self.fanout, &mut dst);
                    }
                    changed = true;
                }
            }
        }
        for &idx in &self.async_brams {
            if self.brams[idx as usize].apply_async_reset_notify(&mut self.wires, |w| {
                notify_wire_changed(w, &self.fanout, &mut dst);
            }) {
                mark_bram_locs_dirty(self.bram_queue_locs[idx as usize], dst.non_comb.bram_queues);
                changed = true;
            }
        }
        changed
    }
}

#[inline]
pub(crate) fn mark_bram_locs_dirty(locs: BramQueueLocs, queues: &mut [BramEdgeQueue]) {
    if locs.port_a.is_valid() {
        queues[locs.port_a.queue_idx as usize]
            .dirty
            .set(locs.port_a.local_idx);
    }
    if locs.port_b.is_valid() {
        queues[locs.port_b.queue_idx as usize]
            .dirty
            .set(locs.port_b.local_idx);
    }
}
