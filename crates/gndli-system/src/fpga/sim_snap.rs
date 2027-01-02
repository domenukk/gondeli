//! Deterministic `postcard` snapshot/restore and BLAKE3 state digest for [`RtlSim`].

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::ecp5_cells::{
    Dp16kdCell, Dp16kdSnapshot, Mult18x18Cell, Mult18x18Snapshot, OscgCell, OscgSnapshot, PllCell,
    PllSnapshot, TristateNet, TristateSnapshot, WIRE_ONE, WIRE_ZERO,
};
use super::sim::RtlSim;
use super::{FpgaError, postcard_decode, postcard_encode};

const SIM_SNAP_MAGIC: [u8; 4] = *b"GRTL";
const SIM_SNAP_VERSION: u16 = 1;

#[derive(Serialize, Deserialize)]
struct RtlSimSnapshot {
    magic: [u8; 4],
    version: u16,
    topology_digest: [u8; 32],
    cycles: u64,
    wires: Vec<u8>,
    dff_q: Vec<u8>,
    prev_clk: Vec<u8>,
    dprams: Vec<[u8; 16]>,
    brams: Vec<Dp16kdSnapshot>,
    mults: Vec<Mult18x18Snapshot>,
    plls: Vec<PllSnapshot>,
    oscgs: Vec<OscgSnapshot>,
    tristates: Vec<TristateSnapshot>,
}

impl RtlSim {
    /// Serialize complete dynamic simulator state via `postcard`.
    pub fn snapshot(&self) -> Result<Vec<u8>, FpgaError> {
        let snap = RtlSimSnapshot {
            magic: SIM_SNAP_MAGIC,
            version: SIM_SNAP_VERSION,
            topology_digest: self.topology_digest,
            cycles: self.cycles,
            wires: self.wires[..self.wire_count].to_vec(),
            dff_q: self.dff_q.clone(),
            prev_clk: self.prev_clk.clone(),
            dprams: self.dprams.iter().map(|d| d.mem).collect(),
            brams: self.brams.iter().map(Dp16kdCell::snapshot).collect(),
            mults: self.mults.iter().map(Mult18x18Cell::snapshot).collect(),
            plls: self.plls.iter().map(PllCell::snapshot).collect(),
            oscgs: self.oscgs.iter().map(OscgCell::snapshot).collect(),
            tristates: self.tristates.iter().map(TristateNet::snapshot).collect(),
        };
        postcard_encode(&snap)
    }

    /// Restore dynamic simulator state from bytes produced by [`Self::snapshot`].
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), FpgaError> {
        let snap: RtlSimSnapshot = postcard_decode(bytes)?;
        if snap.magic != SIM_SNAP_MAGIC || snap.version != SIM_SNAP_VERSION {
            return Err(FpgaError::SnapshotMismatch(
                "invalid RtlSim snapshot header".to_string(),
            ));
        }
        if snap.topology_digest != self.topology_digest {
            return Err(FpgaError::SnapshotMismatch(
                "snapshot topology digest does not match this compiled netlist".to_string(),
            ));
        }
        if snap.wires.len() != self.wire_count
            || snap.dff_q.len() != self.dff_q.len()
            || snap.prev_clk.len() != self.prev_clk.len()
            || snap.dprams.len() != self.dprams.len()
            || snap.brams.len() != self.brams.len()
            || snap.mults.len() != self.mults.len()
            || snap.plls.len() != self.plls.len()
            || snap.oscgs.len() != self.oscgs.len()
            || snap.tristates.len() != self.tristates.len()
        {
            return Err(FpgaError::SnapshotMismatch(
                "snapshot element count mismatch".to_string(),
            ));
        }
        for (bram, bsnap) in self.brams.iter_mut().zip(&snap.brams) {
            bram.restore(bsnap)?;
        }
        self.cycles = snap.cycles;
        for (dst, &src) in self.wires[..self.wire_count].iter_mut().zip(&snap.wires) {
            *dst = src & 1;
        }
        self.wires[WIRE_ZERO as usize] = 0;
        self.wires[WIRE_ONE as usize] = 1;
        self.wires[self.sink_wire as usize] = 0;
        for (dst, &src) in self.dff_q.iter_mut().zip(&snap.dff_q) {
            *dst = src & 1;
        }
        for (dst, &src) in self.prev_clk.iter_mut().zip(&snap.prev_clk) {
            *dst = src & 1;
        }
        for (dpr, mem) in self.dprams.iter_mut().zip(snap.dprams) {
            dpr.mem = mem;
        }
        for (mult, msnap) in self.mults.iter_mut().zip(snap.mults) {
            mult.restore(msnap);
        }
        for (pll, psnap) in self.plls.iter_mut().zip(snap.plls) {
            pll.restore(psnap);
        }
        for (oscg, osnap) in self.oscgs.iter_mut().zip(snap.oscgs) {
            oscg.restore(osnap);
        }
        for (ts, tsnap) in self.tristates.iter_mut().zip(snap.tristates) {
            ts.restore(tsnap);
        }
        self.gsr_active = self.gsr_wire.is_some_and(|w| self.wires[w as usize] == 0);
        self.dirty_comb.clear_all();
        self.loop_scc_settled.fill(false);
        self.mark_all_seq_dirty();
        self.full_comb_dirty = true;
        self.async_rst_dirty = true;
        self.pll_dirty = true;
        self.loops_unstable = self.has_loops;
        Ok(())
    }

    /// Compute a deterministic BLAKE3 digest covering the entire simulator state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        let _h = h.update(&self.topology_digest);
        let _h = h.update(&self.cycles.to_le_bytes());
        let _h = h.update(&self.wires[..self.wire_count]);
        let _h = h.update(&self.dff_q);
        let _h = h.update(&self.prev_clk);
        for dpr in &self.dprams {
            let _h = h.update(&dpr.mem);
        }
        for bram in &self.brams {
            for &word in &bram.mem {
                let _h = h.update(&word.to_le_bytes());
            }
            let _h = h.update(&bram.latch_a.to_le_bytes());
            let _h = h.update(&bram.oreg_a.to_le_bytes());
            let _h = h.update(&bram.latch_b.to_le_bytes());
            let _h = h.update(&bram.oreg_b.to_le_bytes());
        }
        for mult in &self.mults {
            let _h = h.update(&mult.reg_a.to_le_bytes());
            let _h = h.update(&[mult.reg_sa]);
            let _h = h.update(&mult.reg_b.to_le_bytes());
            let _h = h.update(&[mult.reg_sb]);
            let _h = h.update(&mult.reg_pipe.to_le_bytes());
            let _h = h.update(&[mult.reg_sp]);
            let _h = h.update(&mult.reg_out.to_le_bytes());
            let _h = h.update(&[mult.reg_so]);
        }
        for pll in &self.plls {
            let _h = h.update(&pll.lock_delay_cycles.to_le_bytes());
            let _h = h.update(&pll.lock_counter.to_le_bytes());
            let _h = h.update(&[u8::from(pll.locked), opt_bool_tag(pll.forced_lock)]);
        }
        for oscg in &self.oscgs {
            let _h = h.update(&oscg.div.to_le_bytes());
            let _h = h.update(&oscg.half_period.to_le_bytes());
            let _h = h.update(&oscg.counter.to_le_bytes());
            let _h = h.update(&[oscg.level]);
        }
        for ts in &self.tristates {
            let _h = h.update(&[
                u8::from(ts.pull_up),
                u8::from(ts.ext_drive_low),
                opt_bool_tag(ts.ext_override),
            ]);
        }
        *h.finalize().as_bytes()
    }
}

#[inline]
fn opt_bool_tag(val: Option<bool>) -> u8 {
    match val {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    }
}
