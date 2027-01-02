//! Compilation of a [`YosysModule`] into a flat, levelized [`RtlSim`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::FpgaError;
use super::ecp5_cells::{
    BramAddrCacheEntry, Ccu2cOp, CombOp, CtrlMux, DffCell, Dp16kdCell, Dpr16x4Cell,
    FAST_WIRE_TABLE_LEN, GateKind, Mult18x18Cell, OscgCell, PllCell, TristateDriver, TristateNet,
    WIRE_ONE, WIRE_UNCONN, WIRE_ZERO, WireId, parse_opt_u64, resolve_ctrl_mux,
};
use super::sim::{
    AsyncResetGroup, ClockDomain, DEFAULT_MAX_LOOP_DELTA, PortBinding, PrimaryClockBinding, RtlSim,
};
use super::sim_accel::{AccelBuildInput, build_sim_accel};
use super::sim_dirty::TwoLevelBitset;
use super::sim_levelize::levelize_ops;
use super::yosys::{YosysBit, YosysCell, YosysModule, YosysParam, YosysPortDir};

struct WireAllocator {
    net_to_wire: BTreeMap<u32, WireId>,
    next_wire: WireId,
}

impl WireAllocator {
    fn new() -> Self {
        Self {
            net_to_wire: BTreeMap::new(),
            next_wire: 2,
        }
    }

    fn alloc_bit_in(&mut self, bit: YosysBit) -> WireId {
        match bit {
            YosysBit::Zero | YosysBit::X | YosysBit::Z => WIRE_ZERO,
            YosysBit::One => WIRE_ONE,
            YosysBit::Net(id) => self.intern(id),
        }
    }

    fn alloc_bit_out(&mut self, bit: YosysBit) -> WireId {
        match bit {
            YosysBit::Zero | YosysBit::One | YosysBit::X | YosysBit::Z => WIRE_UNCONN,
            YosysBit::Net(id) => self.intern(id),
        }
    }

    fn intern(&mut self, net_id: u32) -> WireId {
        if let Some(&wire) = self.net_to_wire.get(&net_id) {
            return wire;
        }
        let wire = self.next_wire;
        self.next_wire = self.next_wire.saturating_add(1);
        let _prev = self.net_to_wire.insert(net_id, wire);
        wire
    }
}

struct BuildState {
    alloc: WireAllocator,
    raw_ops: Vec<CombOp>,
    ccu2cs: Vec<Ccu2cOp>,
    dffs: Vec<DffCell>,
    dprams: Vec<Dpr16x4Cell>,
    brams: Vec<Dp16kdCell>,
    mults: Vec<Mult18x18Cell>,
    plls: Vec<PllCell>,
    oscgs: Vec<OscgCell>,
    tristates: Vec<TristateNet>,
    tristate_by_wire: BTreeMap<WireId, u32>,
    gsr_wire: Option<WireId>,
    cell_count: usize,
}

impl BuildState {
    fn ensure_tristate(&mut self, wire: WireId) -> u32 {
        if let Some(&idx) = self.tristate_by_wire.get(&wire) {
            return idx;
        }
        let idx = self.tristates.len() as u32;
        self.tristates.push(TristateNet {
            wire,
            drivers: Vec::new(),
            pull_up: false,
            ext_drive_low: false,
            ext_override: None,
        });
        let _prev = self.tristate_by_wire.insert(wire, idx);
        idx
    }

    fn pin_in(&mut self, cell: &YosysCell, pin: &str, default: WireId) -> WireId {
        match cell.connections.get(pin).and_then(|bits| bits.first()) {
            Some(&bit) => self.alloc.alloc_bit_in(bit),
            None => default,
        }
    }

    fn pin_out(&mut self, cell: &YosysCell, pin: &str) -> WireId {
        match cell.connections.get(pin).and_then(|bits| bits.first()) {
            Some(&bit) => self.alloc.alloc_bit_out(bit),
            None => WIRE_UNCONN,
        }
    }

    fn lookup_in(&self, cell: &YosysCell, pin: &str) -> WireId {
        match cell.connections.get(pin).and_then(|bits| bits.first()) {
            Some(YosysBit::One) => WIRE_ONE,
            Some(YosysBit::Net(id)) => self.alloc.net_to_wire.get(id).copied().unwrap_or(WIRE_ZERO),
            _ => WIRE_ZERO,
        }
    }

    fn lookup_out(&self, cell: &YosysCell, pin: &str) -> WireId {
        match cell.connections.get(pin).and_then(|bits| bits.first()) {
            Some(YosysBit::Net(id)) => self
                .alloc
                .net_to_wire
                .get(id)
                .copied()
                .unwrap_or(WIRE_UNCONN),
            _ => WIRE_UNCONN,
        }
    }

    fn pin_bus4_in(&mut self, cell: &YosysCell, pin: &str) -> [WireId; 4] {
        let mut out = [WIRE_ZERO; 4];
        if let Some(bits) = cell.connections.get(pin) {
            for (i, slot) in out.iter_mut().enumerate() {
                if let Some(&bit) = bits.get(i) {
                    *slot = self.alloc.alloc_bit_in(bit);
                }
            }
        }
        out
    }

    fn pin_bus4_out(&mut self, cell: &YosysCell, pin: &str) -> [WireId; 4] {
        let mut out = [WIRE_UNCONN; 4];
        if let Some(bits) = cell.connections.get(pin) {
            for (i, slot) in out.iter_mut().enumerate() {
                if let Some(&bit) = bits.get(i) {
                    *slot = self.alloc.alloc_bit_out(bit);
                }
            }
        }
        out
    }
}

/// Compile a single [`YosysModule`] into a flat, topologically levelized simulator.
pub(crate) fn compile_module(module: &YosysModule) -> Result<RtlSim, FpgaError> {
    let mut st = BuildState {
        alloc: WireAllocator::new(),
        raw_ops: Vec::new(),
        ccu2cs: Vec::new(),
        dffs: Vec::new(),
        dprams: Vec::new(),
        brams: Vec::new(),
        mults: Vec::new(),
        plls: Vec::new(),
        oscgs: Vec::new(),
        tristates: Vec::new(),
        tristate_by_wire: BTreeMap::new(),
        gsr_wire: None,
        cell_count: 0,
    };

    // Pre-intern all net IDs in deterministic ascending order.
    let mut all_nets = BTreeSet::new();
    for port in module.ports.values() {
        for &bit in &port.bits {
            if let YosysBit::Net(id) = bit {
                let _ins = all_nets.insert(id);
            }
        }
    }
    for cell in module.cells.values() {
        for bits in cell.connections.values() {
            for &bit in bits {
                if let YosysBit::Net(id) = bit {
                    let _ins = all_nets.insert(id);
                }
            }
        }
    }
    for nn in module.netnames.values() {
        for &bit in &nn.bits {
            if let YosysBit::Net(id) = bit {
                let _ins = all_nets.insert(id);
            }
        }
    }
    for net_id in all_nets {
        let _w = st.alloc.intern(net_id);
    }

    let mut ports = BTreeMap::new();
    let mut input_wires = BTreeSet::new();
    for (name, port) in &module.ports {
        let wires: Vec<WireId> = port
            .bits
            .iter()
            .map(|&b| st.alloc.alloc_bit_in(b))
            .collect();
        if port.direction == YosysPortDir::Input {
            for &w in &wires {
                if w >= 2 {
                    let _ins = input_wires.insert(w);
                }
            }
        } else if port.direction == YosysPortDir::Inout {
            for &w in &wires {
                if w >= 2 {
                    let _idx = st.ensure_tristate(w);
                }
            }
        }
        let _prev = ports.insert(
            name.clone(),
            PortBinding {
                dir: port.direction,
                wires,
            },
        );
    }

    for (cell_name, cell) in &module.cells {
        lower_cell(&mut st, cell_name, cell)?;
    }

    // Emit one ResolveTristate op per tristate net after collecting all drivers.
    for idx in 0..st.tristates.len() {
        st.raw_ops.push(CombOp::Tristate(idx as u32));
    }

    let mut netnames = BTreeMap::new();
    for (name, nn) in &module.netnames {
        let wires: Vec<WireId> = nn.bits.iter().map(|&b| st.alloc.alloc_bit_in(b)).collect();
        let _prev = netnames.insert(name.clone(), wires);
    }

    let wire_count = st.alloc.next_wire as usize;
    let levelized = levelize_ops(
        st.raw_ops,
        wire_count,
        &st.ccu2cs,
        &st.dprams,
        &st.mults,
        &st.tristates,
    );
    let comb_ops = levelized.comb_ops;
    let eval_segments = levelized.eval_segments;
    let comb_op_count = comb_ops.len();
    let loop_op_count = levelized.loop_op_count;
    let has_loops = loop_op_count > 0;

    let mut async_map: BTreeMap<CtrlMux, Vec<u32>> = BTreeMap::new();
    for (i, ff) in st.dffs.iter().enumerate() {
        if ff.async_sr && ff.lsr != CtrlMux::Const0 {
            async_map.entry(ff.lsr).or_default().push(i as u32);
        }
    }
    let async_rst_groups: Vec<AsyncResetGroup> = async_map
        .into_iter()
        .map(|(cond, dff_indices)| AsyncResetGroup { cond, dff_indices })
        .collect();
    let async_brams: Vec<u32> = st
        .brams
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            (b.async_rst && (!b.port_a.rst_always_false || !b.port_b.rst_always_false))
                .then_some(i as u32)
        })
        .collect();
    let has_const_async_rst = async_rst_groups.iter().any(|g| g.cond == CtrlMux::Const1)
        || async_brams.iter().any(|&i| {
            let b = &st.brams[i as usize];
            b.port_a.rst == CtrlMux::Const1 || b.port_b.rst == CtrlMux::Const1
        });

    let built_clocks = build_clock_domains(
        &st.dffs, &st.dprams, &st.brams, &st.mults, &st.plls, &st.oscgs,
    );
    let mut clock_domains = built_clocks.domains;
    let clock_domain_by_wire = built_clocks.by_wire;
    let primary_clocks: Vec<PrimaryClockBinding> = clock_domains
        .iter()
        .enumerate()
        .filter(|(_, d)| input_wires.contains(&d.wire))
        .map(|(dom_idx, d)| PrimaryClockBinding {
            wire: d.wire,
            dom_idx,
        })
        .collect();
    let pll_clkop_dom: Vec<Option<usize>> = st
        .plls
        .iter()
        .map(|pll| clock_domain_by_wire.get(&pll.clkop).copied())
        .collect();
    let oscg_dom: Vec<Option<usize>> = st
        .oscgs
        .iter()
        .map(|oscg| clock_domain_by_wire.get(&oscg.osc).copied())
        .collect();

    let accel = build_sim_accel(AccelBuildInput {
        wire_count,
        comb_ops: &comb_ops,
        eval_segments: &eval_segments,
        ccu2cs: &mut st.ccu2cs,
        dffs: &mut st.dffs,
        dprams: &mut st.dprams,
        brams: &mut st.brams,
        mults: &mut st.mults,
        plls: &st.plls,
        tristates: &st.tristates,
        async_rst_groups: &async_rst_groups,
        async_brams: &async_brams,
        gsr_wire: st.gsr_wire,
        clock_domains: &mut clock_domains,
    });

    let pll_out_drives_logic: Vec<bool> = st
        .plls
        .iter()
        .map(|pll| {
            [pll.clkop, pll.clkintfb, pll.clkos, pll.clkos2, pll.clkos3]
                .into_iter()
                .any(|w| w >= 2 && w < accel.sink_wire && accel.fanout.flags[w as usize] != 0)
        })
        .collect();

    let dff_q = vec![0u8; st.dffs.len()];
    let prev_clk = vec![0u8; clock_domains.len()];
    let wire_buf_len = if accel.use_fast_u16 {
        FAST_WIRE_TABLE_LEN
    } else {
        wire_count + 1
    };
    let mut wires = vec![0u8; wire_buf_len];
    wires[WIRE_ONE as usize] = 1;
    let dirty_comb = TwoLevelBitset::new_padded(accel.exec_ops.len(), accel.use_fast_u16);
    let loop_scc_settled = vec![false; accel.loop_sccs.len()];
    let bram_addr_cache = vec![BramAddrCacheEntry::default(); accel.bram_addr_buses.len()];

    let topology_digest = compute_topology_digest(&TopologySummary {
        wire_count,
        cell_count: st.cell_count,
        comb_op_count,
        loop_op_count,
        dff_count: st.dffs.len(),
        dpram_count: st.dprams.len(),
        mult_count: st.mults.len(),
        pll_count: st.plls.len(),
        oscg_count: st.oscgs.len(),
        tristate_count: st.tristates.len(),
        ports: &ports,
        brams: &st.brams,
    });

    let mut sim = RtlSim {
        topology_digest,
        wire_count,
        sink_wire: accel.sink_wire,
        cell_count: st.cell_count,
        comb_op_count,
        loop_op_count,
        ports,
        netnames,
        exec_ops: accel.exec_ops,
        loop_sccs: accel.loop_sccs,
        loop_scc_settled,
        loop_ops: accel.loop_ops,
        dpr_exec_op: accel.dpr_exec_op,
        tristate_exec_op: accel.tristate_exec_op,
        fanout: accel.fanout,
        dirty_comb,
        has_loops,
        ccu2cs: st.ccu2cs,
        dffs: st.dffs,
        dff_queues: accel.dff_queues,
        dff_queue_loc: accel.dff_queue_loc,
        async_rst_groups,
        dff_q,
        dprams: st.dprams,
        brams: st.brams,
        bram_queues: accel.bram_queues,
        bram_queue_locs: accel.bram_queue_locs,
        bram_addr_buses: accel.bram_addr_buses,
        bram_addr_cache,
        bram_addr_epoch: 0,
        async_brams,
        mults: st.mults,
        plls: st.plls,
        pll_clkop_dom,
        pll_out_drives_logic,
        oscgs: st.oscgs,
        oscg_dom,
        tristates: st.tristates,
        tristate_by_wire: st.tristate_by_wire,
        gsr_wire: st.gsr_wire,
        has_const_async_rst,
        gsr_active: false,
        clock_domains,
        clock_domain_by_wire,
        primary_clocks,
        wires,
        prev_clk,
        full_comb_dirty: true,
        async_rst_dirty: true,
        pll_dirty: true,
        loops_unstable: has_loops,
        cycles: 0,
        max_loop_delta: DEFAULT_MAX_LOOP_DELTA,
        loop_hook: None,
        scratch_dffs: Vec::new(),
        scratch_dprs: Vec::new(),
        scratch_brams: Vec::new(),
        scratch_bram_reads: Vec::new(),
        scratch_mults: Vec::new(),
        scratch_edges: Vec::new(),
        scratch_pll_triggers: Vec::new(),
        scratch_oscg_edges: Vec::new(),
    };
    sim.scratch_dffs.reserve(sim.dffs.len());
    sim.scratch_dprs.reserve(sim.dprams.len());
    sim.scratch_brams.reserve(sim.brams.len());
    sim.scratch_bram_reads.reserve(sim.brams.len());
    sim.scratch_mults.reserve(sim.mults.len());
    sim.scratch_edges.reserve(sim.clock_domains.len());
    sim.scratch_pll_triggers.reserve(sim.plls.len());
    sim.scratch_oscg_edges.reserve(sim.oscgs.len());
    sim.reset();
    Ok(sim)
}

fn lower_cell(st: &mut BuildState, name: &str, cell: &YosysCell) -> Result<(), FpgaError> {
    match cell.cell_type.as_str() {
        "$scopeinfo" => return Ok(()),
        "LUT4" => {
            let init = parse_opt_u64(name, cell, "INIT", 0)? as u16;
            let inputs = [
                st.pin_in(cell, "A", WIRE_ZERO),
                st.pin_in(cell, "B", WIRE_ZERO),
                st.pin_in(cell, "C", WIRE_ZERO),
                st.pin_in(cell, "D", WIRE_ZERO),
            ];
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::Lut4 { init, inputs, out });
        }
        "LUT2" => {
            let init = (parse_opt_u64(name, cell, "INIT", 0)? & 0xF) as u8;
            let a = st.pin_in(cell, "A", WIRE_ZERO);
            let b = st.pin_in(cell, "B", WIRE_ZERO);
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::Lut2 { init, a, b, out });
        }
        "INV" => {
            let a = st.pin_in(cell, "A", WIRE_ZERO);
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::Gate {
                kind: GateKind::Not,
                a,
                b: WIRE_ZERO,
                c: WIRE_ZERO,
                out,
            });
        }
        "VHI" => {
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::Gate {
                kind: GateKind::Buf,
                a: WIRE_ONE,
                b: WIRE_ZERO,
                c: WIRE_ZERO,
                out,
            });
        }
        "VLO" => {
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::Gate {
                kind: GateKind::Buf,
                a: WIRE_ZERO,
                b: WIRE_ZERO,
                c: WIRE_ZERO,
                out,
            });
        }
        "PFUMX" => {
            let alut = st.pin_in(cell, "ALUT", WIRE_ZERO);
            let blut = st.pin_in(cell, "BLUT", WIRE_ZERO);
            let c0 = st.pin_in(cell, "C0", WIRE_ZERO);
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::Pfumx {
                alut,
                blut,
                c0,
                out,
            });
        }
        "L6MUX21" => {
            let d0 = st.pin_in(cell, "D0", WIRE_ZERO);
            let d1 = st.pin_in(cell, "D1", WIRE_ZERO);
            let sd = st.pin_in(cell, "SD", WIRE_ZERO);
            let out = st.pin_out(cell, "Z");
            st.raw_ops.push(CombOp::L6Mux21 { d0, d1, sd, out });
        }
        "CCU2C" => {
            let init0 = parse_opt_u64(name, cell, "INIT0", 0)? as u16;
            let init1 = parse_opt_u64(name, cell, "INIT1", 0)? as u16;
            let inject1_0 = cell
                .parameters
                .get("INJECT1_0")
                .and_then(YosysParam::as_trimmed_str)
                .unwrap_or("YES")
                == "YES";
            let inject1_1 = cell
                .parameters
                .get("INJECT1_1")
                .and_then(YosysParam::as_trimmed_str)
                .unwrap_or("YES")
                == "YES";
            let op = Ccu2cOp {
                init0,
                init1,
                inject1_0,
                inject1_1,
                cin: st.pin_in(cell, "CIN", WIRE_ZERO),
                a0: st.pin_in(cell, "A0", WIRE_ZERO),
                b0: st.pin_in(cell, "B0", WIRE_ZERO),
                c0: st.pin_in(cell, "C0", WIRE_ZERO),
                d0: st.pin_in(cell, "D0", WIRE_ZERO),
                a1: st.pin_in(cell, "A1", WIRE_ZERO),
                b1: st.pin_in(cell, "B1", WIRE_ZERO),
                c1: st.pin_in(cell, "C1", WIRE_ZERO),
                d1: st.pin_in(cell, "D1", WIRE_ZERO),
                s0: st.pin_out(cell, "S0"),
                s1: st.pin_out(cell, "S1"),
                cout: st.pin_out(cell, "COUT"),
            };
            let idx = st.ccu2cs.len() as u32;
            st.ccu2cs.push(op);
            st.raw_ops.push(CombOp::Ccu2c(idx));
        }
        "TRELLIS_FF" => {
            let clk = st.pin_in(cell, "CLK", WIRE_ZERO);
            let clk_inv = cell
                .parameters
                .get("CLKMUX")
                .and_then(YosysParam::as_trimmed_str)
                == Some("INV");
            let ce = resolve_ctrl_mux(
                cell.parameters.get("CEMUX"),
                st.pin_in(cell, "CE", WIRE_ONE),
                true,
            );
            let lsr = resolve_ctrl_mux(
                cell.parameters.get("LSRMUX"),
                st.pin_in(cell, "LSR", WIRE_ZERO),
                false,
            );
            let di = st.pin_in(cell, "DI", WIRE_ZERO);
            let preload = st.pin_in(cell, "M", WIRE_ZERO);
            let use_preload = cell
                .parameters
                .get("LSRMODE")
                .and_then(YosysParam::as_trimmed_str)
                == Some("PRLD");
            let q = st.pin_out(cell, "Q");
            let regset = u8::from(
                cell.parameters
                    .get("REGSET")
                    .and_then(YosysParam::as_trimmed_str)
                    == Some("SET"),
            );
            let async_sr = cell
                .parameters
                .get("SRMODE")
                .and_then(YosysParam::as_trimmed_str)
                == Some("ASYNC");
            let gsr_enabled = cell
                .parameters
                .get("GSR")
                .and_then(YosysParam::as_trimmed_str)
                != Some("DISABLED");
            st.dffs.push(DffCell {
                clk,
                clk_inv,
                ce,
                lsr,
                di,
                preload,
                use_preload,
                q,
                regset,
                async_sr,
                gsr_enabled,
            });
        }
        "TRELLIS_DPR16X4" => {
            let init_raw = parse_opt_u64(name, cell, "INITVAL", 0)?;
            let mut init = [0u8; 16];
            for (i, slot) in init.iter_mut().enumerate() {
                *slot = ((init_raw >> (i * 4)) & 0xF) as u8;
            }
            let wck = st.pin_in(cell, "WCK", WIRE_ZERO);
            let wck_inv = cell
                .parameters
                .get("WCKMUX")
                .and_then(YosysParam::as_trimmed_str)
                == Some("INV");
            let wre = resolve_ctrl_mux(
                cell.parameters.get("WREMUX"),
                st.pin_in(cell, "WRE", WIRE_ZERO),
                false,
            );
            let dpr = Dpr16x4Cell {
                di: st.pin_bus4_in(cell, "DI"),
                wad: st.pin_bus4_in(cell, "WAD"),
                rad: st.pin_bus4_in(cell, "RAD"),
                do_wires: st.pin_bus4_out(cell, "DO"),
                do_active_mask: 0x0F,
                wck,
                wck_inv,
                wre_flat: wre.flatten(),
                init,
                mem: init,
            };
            let idx = st.dprams.len() as u32;
            st.dprams.push(dpr);
            st.raw_ops.push(CombOp::DprRead(idx));
        }
        "DP16KD" => {
            let bram = Dp16kdCell::from_yosys(
                name,
                cell,
                &mut |pin| st.lookup_in(cell, pin),
                &mut |pin| st.lookup_out(cell, pin),
            )?;
            st.brams.push(bram);
        }
        "MULT18X18D" => {
            let mult = Mult18x18Cell::from_yosys(
                name,
                cell,
                &mut |pin| st.lookup_in(cell, pin),
                &mut |pin| st.lookup_out(cell, pin),
            )?;
            let idx = st.mults.len() as u32;
            st.mults.push(mult);
            st.raw_ops.push(CombOp::MultComb(idx));
        }
        "EHXPLLL" => {
            let pll =
                PllCell::from_yosys(name, cell, &mut |pin| st.lookup_in(cell, pin), &mut |pin| {
                    st.lookup_out(cell, pin)
                })?;
            st.plls.push(pll);
        }
        "OSCG" => {
            let oscg = OscgCell::from_yosys(name, cell, &mut |pin| st.pin_out(cell, pin))?;
            st.oscgs.push(oscg);
        }
        "$_TBUF_" => {
            let a = st.pin_in(cell, "A", WIRE_ZERO);
            let e = st.pin_in(cell, "E", WIRE_ZERO);
            let y = st.pin_out(cell, "Y");
            if y >= 2 && y != WIRE_UNCONN {
                let idx = st.ensure_tristate(y) as usize;
                st.tristates[idx].drivers.push(TristateDriver {
                    data: a,
                    enable: e,
                    enable_active_low: false,
                });
            }
        }
        "BB" | "TRELLIS_IO" => {
            let dir = if cell.cell_type == "BB" {
                "BIDIR"
            } else {
                cell.parameters
                    .get("DIR")
                    .and_then(YosysParam::as_trimmed_str)
                    .unwrap_or("INPUT")
            };
            let b_wire = st.pin_in(cell, "B", WIRE_ZERO);
            let i_wire = st.pin_in(cell, "I", WIRE_ZERO);
            let t_wire = st.pin_in(cell, "T", WIRE_ZERO);
            let o_wire = st.pin_out(cell, "O");
            if matches!(dir, "OUTPUT" | "BIDIR") && b_wire >= 2 {
                let idx = st.ensure_tristate(b_wire) as usize;
                st.tristates[idx].drivers.push(TristateDriver {
                    data: i_wire,
                    enable: t_wire,
                    enable_active_low: true,
                });
            }
            if matches!(dir, "INPUT" | "BIDIR") && o_wire >= 2 && o_wire != WIRE_UNCONN {
                st.raw_ops.push(CombOp::Gate {
                    kind: GateKind::Buf,
                    a: b_wire,
                    b: WIRE_ZERO,
                    c: WIRE_ZERO,
                    out: o_wire,
                });
            }
        }
        "GSR" => {
            let w = st.pin_in(cell, "GSR", WIRE_ONE);
            if w >= 2 {
                st.gsr_wire = Some(w);
            }
        }
        "PUR" => {}
        "$_NOT_" => push_gate(st, cell, GateKind::Not, false),
        "$_BUF_" => push_gate(st, cell, GateKind::Buf, false),
        "$_AND_" => push_gate(st, cell, GateKind::And, true),
        "$_OR_" => push_gate(st, cell, GateKind::Or, true),
        "$_XOR_" => push_gate(st, cell, GateKind::Xor, true),
        "$_NAND_" => push_gate(st, cell, GateKind::Nand, true),
        "$_NOR_" => push_gate(st, cell, GateKind::Nor, true),
        "$_XNOR_" => push_gate(st, cell, GateKind::Xnor, true),
        "$_ANDNOT_" => push_gate(st, cell, GateKind::AndNot, true),
        "$_ORNOT_" => push_gate(st, cell, GateKind::OrNot, true),
        "$_MUX_" => {
            let a = st.pin_in(cell, "A", WIRE_ZERO);
            let b = st.pin_in(cell, "B", WIRE_ZERO);
            let c = st.pin_in(cell, "S", WIRE_ZERO);
            let out = st.pin_out(cell, "Y");
            st.raw_ops.push(CombOp::Gate {
                kind: GateKind::Mux,
                a,
                b,
                c,
                out,
            });
        }
        "$_DFF_P_" => push_generic_dff(st, cell, false, CtrlMux::Const1, CtrlMux::Const0, 0, false),
        "$_DFF_N_" => push_generic_dff(st, cell, true, CtrlMux::Const1, CtrlMux::Const0, 0, false),
        "$_DFFE_PP_" => {
            let e = CtrlMux::Direct(st.pin_in(cell, "E", WIRE_ZERO));
            push_generic_dff(st, cell, false, e, CtrlMux::Const0, 0, false);
        }
        "$_SDFF_PP0_" => {
            let r = CtrlMux::Direct(st.pin_in(cell, "R", WIRE_ZERO));
            push_generic_dff(st, cell, false, CtrlMux::Const1, r, 0, false);
        }
        "$_SDFF_PP1_" => {
            let r = CtrlMux::Direct(st.pin_in(cell, "R", WIRE_ZERO));
            push_generic_dff(st, cell, false, CtrlMux::Const1, r, 1, false);
        }
        "$_ADFF_PP0_" => {
            let r = CtrlMux::Direct(st.pin_in(cell, "R", WIRE_ZERO));
            push_generic_dff(st, cell, false, CtrlMux::Const1, r, 0, true);
        }
        "$_ADFF_PP1_" => {
            let r = CtrlMux::Direct(st.pin_in(cell, "R", WIRE_ZERO));
            push_generic_dff(st, cell, false, CtrlMux::Const1, r, 1, true);
        }
        other => {
            return Err(FpgaError::UnsupportedCell {
                cell: name.to_string(),
                cell_type: other.to_string(),
            });
        }
    }
    st.cell_count += 1;
    Ok(())
}

fn push_gate(st: &mut BuildState, cell: &YosysCell, kind: GateKind, has_b: bool) {
    let a = st.pin_in(cell, "A", WIRE_ZERO);
    let b = if has_b {
        st.pin_in(cell, "B", WIRE_ZERO)
    } else {
        WIRE_ZERO
    };
    let out = st.pin_out(cell, "Y");
    st.raw_ops.push(CombOp::Gate {
        kind,
        a,
        b,
        c: WIRE_ZERO,
        out,
    });
}

fn push_generic_dff(
    st: &mut BuildState,
    cell: &YosysCell,
    clk_inv: bool,
    ce: CtrlMux,
    lsr: CtrlMux,
    regset: u8,
    async_sr: bool,
) {
    let clk = st.pin_in(cell, "C", WIRE_ZERO);
    let di = st.pin_in(cell, "D", WIRE_ZERO);
    let q = st.pin_out(cell, "Q");
    st.dffs.push(DffCell {
        clk,
        clk_inv,
        ce,
        lsr,
        di,
        preload: WIRE_ZERO,
        use_preload: false,
        q,
        regset,
        async_sr,
        gsr_enabled: false,
    });
}

struct BuiltClocks {
    domains: Vec<ClockDomain>,
    by_wire: BTreeMap<WireId, usize>,
}

#[inline]
fn mark_domain_edge(dom: &mut ClockDomain, clk_inv: bool) {
    if clk_inv {
        dom.has_falling = true;
    } else {
        dom.has_rising = true;
    }
}

fn ensure_domain(
    wire: WireId,
    map: &mut BTreeMap<WireId, usize>,
    domains: &mut Vec<ClockDomain>,
) -> Option<usize> {
    if wire < 2 || wire == WIRE_UNCONN {
        return None;
    }
    if let Some(&idx) = map.get(&wire) {
        return Some(idx);
    }
    let idx = domains.len();
    domains.push(ClockDomain {
        wire,
        rising_dff_queue: None,
        falling_dff_queue: None,
        rising_bram_queue: None,
        falling_bram_queue: None,
        dpr_indices: Vec::new(),
        mult_indices: Vec::new(),
        pll_indices: Vec::new(),
        has_rising: false,
        has_falling: false,
    });
    let _prev = map.insert(wire, idx);
    Some(idx)
}

fn build_clock_domains(
    dffs: &[DffCell],
    dprams: &[Dpr16x4Cell],
    brams: &[Dp16kdCell],
    mults: &[Mult18x18Cell],
    plls: &[PllCell],
    oscgs: &[OscgCell],
) -> BuiltClocks {
    let mut map: BTreeMap<WireId, usize> = BTreeMap::new();
    let mut domains: Vec<ClockDomain> = Vec::new();

    for (pll_idx, pll) in plls.iter().enumerate() {
        if let Some(dom) = ensure_domain(pll.clki, &mut map, &mut domains) {
            domains[dom].pll_indices.push(pll_idx as u32);
        }
        let _o = ensure_domain(pll.clkop, &mut map, &mut domains);
    }
    for oscg in oscgs {
        let _o = ensure_domain(oscg.osc, &mut map, &mut domains);
    }
    for ff in dffs {
        if let Some(dom) = ensure_domain(ff.clk, &mut map, &mut domains) {
            mark_domain_edge(&mut domains[dom], ff.clk_inv);
        }
    }
    for (idx, dpr) in dprams.iter().enumerate() {
        if let Some(dom) = ensure_domain(dpr.wck, &mut map, &mut domains) {
            domains[dom].dpr_indices.push(idx as u32);
            mark_domain_edge(&mut domains[dom], dpr.wck_inv);
        }
    }
    for bram in brams {
        if let Some(dom) = ensure_domain(bram.port_a.clk, &mut map, &mut domains) {
            mark_domain_edge(&mut domains[dom], bram.port_a.clk_inv);
        }
        if let Some(dom) = ensure_domain(bram.port_b.clk, &mut map, &mut domains) {
            mark_domain_edge(&mut domains[dom], bram.port_b.clk_inv);
        }
    }
    for (idx, mult) in mults.iter().enumerate() {
        for clk in mult.stage_clocks().into_iter().flatten() {
            if let Some(dom) = ensure_domain(clk, &mut map, &mut domains) {
                if domains[dom].mult_indices.last().copied() != Some(idx as u32) {
                    domains[dom].mult_indices.push(idx as u32);
                }
                domains[dom].has_rising = true;
            }
        }
    }
    BuiltClocks {
        domains,
        by_wire: map,
    }
}

struct TopologySummary<'a> {
    wire_count: usize,
    cell_count: usize,
    comb_op_count: usize,
    loop_op_count: usize,
    dff_count: usize,
    dpram_count: usize,
    mult_count: usize,
    pll_count: usize,
    oscg_count: usize,
    tristate_count: usize,
    ports: &'a BTreeMap<String, PortBinding>,
    brams: &'a [Dp16kdCell],
}

fn compute_topology_digest(s: &TopologySummary<'_>) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for val in [
        s.wire_count,
        s.cell_count,
        s.comb_op_count,
        s.loop_op_count,
        s.dff_count,
        s.dpram_count,
        s.brams.len(),
        s.mult_count,
        s.pll_count,
        s.oscg_count,
        s.tristate_count,
    ] {
        let _h = h.update(&(val as u64).to_le_bytes());
    }
    for (name, binding) in s.ports {
        let _h = h.update(name.as_bytes());
        let dir_byte = match binding.dir {
            YosysPortDir::Input => 1u8,
            YosysPortDir::Output => 2u8,
            YosysPortDir::Inout => 3u8,
        };
        let _h = h.update(&[dir_byte]);
        for &w in &binding.wires {
            let _h = h.update(&w.to_le_bytes());
        }
    }
    for bram in s.brams {
        let _h = h.update(bram.name.as_bytes());
    }
    *h.finalize().as_bytes()
}
