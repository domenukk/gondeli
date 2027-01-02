//! Lattice ECP5 `DP16KD` dual-port / pseudo-dual-port 18 Kb block RAM model.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::FpgaError;
use super::ecp5_cells::{
    CtrlMux, CtrlWire, WIRE_UNCONN, WIRE_ZERO, WireId, read_bus_18, resolve_ctrl_mux, write_bus_18,
};
use super::yosys::{YosysCell, YosysParam, parse_dp16kd_init_row, parse_yosys_param_u64};

/// Number of `INITVAL_00..3F` rows inside one ECP5 `DP16KD` block RAM.
pub const DP16KD_ROWS: usize = 64;
/// Number of 9-bit words per `DP16KD` block RAM (`64 * 32 = 2048` words = `18,432` bits).
pub const DP16KD_WORDS_9BIT: usize = 2_048;

const DP16KD_WORDS_PER_ROW: usize = 32;
const WORD9_MASK: u16 = 0x01FF;
const WORD18_MASK: u32 = 0x0003_FFFF;

/// Supported per-port data widths for an ECP5 `DP16KD` block RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dp16kdWidth {
    /// `16384 x 1` (parity bits skipped).
    W1,
    /// `8192 x 2` (parity bits skipped).
    W2,
    /// `4096 x 4` (parity bits skipped).
    W4,
    /// `2048 x 9`.
    W9,
    /// `1024 x 18` (byte enables on `AD[1:0]`).
    W18,
    /// `512 x 36` pseudo-dual-port (port A writes `{DIB, DIA}` with `ADA[3:0]`; port B reads `{DOB, DOA}`).
    W36,
}

impl Dp16kdWidth {
    pub(crate) fn from_u64(cell: &str, param: &str, value: u64) -> Result<Self, FpgaError> {
        match value {
            1 => Ok(Self::W1),
            2 => Ok(Self::W2),
            4 => Ok(Self::W4),
            9 => Ok(Self::W9),
            18 => Ok(Self::W18),
            36 => Ok(Self::W36),
            other => Err(FpgaError::InvalidParam {
                cell: cell.to_string(),
                param: param.to_string(),
                detail: format!("unsupported DP16KD data width {other}"),
            }),
        }
    }
}

/// Write-mode output behavior for an ECP5 `DP16KD` port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dp16kdWriteMode {
    /// Output holds its previous value during a write.
    Normal,
    /// Output reflects the newly written word during a write.
    WriteThrough,
    /// Output captures the pre-write memory word during a write.
    ReadBeforeWrite,
}

impl Dp16kdWriteMode {
    fn from_param(cell: &str, param: &str, value: Option<&YosysParam>) -> Result<Self, FpgaError> {
        match value
            .and_then(YosysParam::as_trimmed_str)
            .unwrap_or("NORMAL")
        {
            "NORMAL" => Ok(Self::Normal),
            "WRITETHROUGH" => Ok(Self::WriteThrough),
            "READBEFOREWRITE" => Ok(Self::ReadBeforeWrite),
            other => Err(FpgaError::InvalidParam {
                cell: cell.to_string(),
                param: param.to_string(),
                detail: format!("unsupported DP16KD write mode `{other}`"),
            }),
        }
    }
}

/// Output register mode for an ECP5 `DP16KD` port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dp16kdRegMode {
    /// Output comes directly from the synchronous sense latch.
    NoReg,
    /// Output passes through an additional `OCE`-gated pipeline register.
    OutReg,
}

impl Dp16kdRegMode {
    fn from_param(cell: &str, param: &str, value: Option<&YosysParam>) -> Result<Self, FpgaError> {
        match value
            .and_then(YosysParam::as_trimmed_str)
            .unwrap_or("NOREG")
        {
            "NOREG" => Ok(Self::NoReg),
            "OUTREG" => Ok(Self::OutReg),
            other => Err(FpgaError::InvalidParam {
                cell: cell.to_string(),
                param: param.to_string(),
                detail: format!("unsupported DP16KD reg mode `{other}`"),
            }),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dp16kdPortCfg {
    pub width: Dp16kdWidth,
    pub write_mode: Dp16kdWriteMode,
    pub reg_mode: Dp16kdRegMode,
    pub cs_decode: u8,
    pub clk: WireId,
    pub clk_inv: bool,
    pub ce: CtrlMux,
    pub rst: CtrlMux,
    pub ce_flat: CtrlWire,
    pub oce_flat: CtrlWire,
    pub we_flat: CtrlWire,
    pub rst_flat: CtrlWire,
    pub cs_flat: [CtrlWire; 3],
    pub ce_always_true: bool,
    pub we_always_false: bool,
    pub rst_always_false: bool,
    pub cs_always_match: bool,
    pub addr_bus_id: u32,
    pub addr: [WireId; 14],
    pub di: [WireId; 18],
    pub do_wires: [WireId; 18],
    pub do_active_mask: u32,
}

impl Dp16kdPortCfg {
    pub(crate) fn bind_output_sink(&mut self, sink_wire: WireId) {
        let mut mask = 0u32;
        for (i, slot) in self.do_wires.iter_mut().enumerate() {
            if *slot >= 2 && *slot < sink_wire {
                mask |= 1u32 << i;
            } else {
                *slot = sink_wire;
            }
        }
        self.do_active_mask = mask;
    }

    #[inline(always)]
    pub(crate) fn eval_ce(&self, wires: &[u8]) -> bool {
        self.ce_always_true || self.ce_flat.eval(wires)
    }

    #[inline(always)]
    pub(crate) fn eval_we(&self, wires: &[u8]) -> bool {
        !self.we_always_false && self.we_flat.eval(wires)
    }

    #[inline(always)]
    pub(crate) fn eval_rst(&self, wires: &[u8]) -> bool {
        !self.rst_always_false && self.rst_flat.eval(wires)
    }

    #[inline(always)]
    pub(crate) fn eval_cs_match(&self, wires: &[u8]) -> bool {
        if self.cs_always_match {
            return true;
        }
        let cs_val = u8::from(self.cs_flat[0].eval(wires))
            | (u8::from(self.cs_flat[1].eval(wires)) << 1)
            | (u8::from(self.cs_flat[2].eval(wires)) << 2);
        cs_val == self.cs_decode
    }
}

/// Per-edge cached decoded 14-bit address for shared `DP16KD` address buses.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BramAddrCacheEntry {
    pub epoch: u32,
    pub addr: u16,
}

/// Outcome of fast single-port `NoReg` `DP16KD` sampling.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FastBramSample {
    /// Port is idle or read word equals current output latch (nothing to commit).
    NoOp,
    /// Read word changed on a single-port `NoReg` non-PDP read.
    FastRead { new_val: u32 },
    /// Write, reset, or complex mode requiring full double-buffered commit.
    FullSample(Dp16kdPortSample),
}

/// Compact pending single-port `NoReg` read commit for a `DP16KD`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingBramRead {
    pub bram_idx: u32,
    pub is_port_b: bool,
    pub new_val: u32,
}

/// Summary returned by [`Dp16kdCell::commit_notify`] for dirty-queue retention.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BramCommitResult {
    pub output_changed: bool,
    pub keep_a_dirty: bool,
    pub keep_b_dirty: bool,
}

#[derive(Clone, Copy)]
struct PdpReadPair {
    lo: u32,
    hi: u32,
}

#[inline]
pub(crate) fn read_cached_bram_addr(
    bus_id: u32,
    buses: &[[WireId; 14]],
    cache: &mut [BramAddrCacheEntry],
    epoch: u32,
    wires: &[u8],
) -> u16 {
    let entry = &mut cache[bus_id as usize];
    if entry.epoch == epoch {
        return entry.addr;
    }
    let bus = &buses[bus_id as usize];
    let mut addr = 0u16;
    for (i, &w) in bus.iter().enumerate() {
        addr |= u16::from(wires[w as usize]) << i;
    }
    entry.epoch = epoch;
    entry.addr = addr;
    addr
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Dp16kdPortSample {
    pub active: bool,
    pub addr: u16,
    pub di: u32,
    pub ce: bool,
    pub oce: bool,
    pub we: bool,
    pub rst: bool,
    pub cs_match: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Dp16kdEdgeSample {
    pub index: u32,
    pub port_a: Dp16kdPortSample,
    pub port_b: Dp16kdPortSample,
    pub pdp_di_b: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Dp16kdSnapshot {
    pub mem: Vec<u16>,
    pub latch_a: u32,
    pub oreg_a: u32,
    pub latch_b: u32,
    pub oreg_b: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Dp16kdCell {
    pub name: String,
    pub port_a: Dp16kdPortCfg,
    pub port_b: Dp16kdPortCfg,
    pub async_rst: bool,
    pub gsr_enabled: bool,
    pub init: Vec<u16>,
    pub mem: Vec<u16>,
    pub latch_a: u32,
    pub oreg_a: u32,
    pub latch_b: u32,
    pub oreg_b: u32,
}

impl Dp16kdCell {
    pub(crate) fn from_yosys(
        name: &str,
        cell: &YosysCell,
        resolve_in: &mut impl FnMut(&str) -> WireId,
        resolve_out: &mut impl FnMut(&str) -> WireId,
    ) -> Result<Self, FpgaError> {
        let port_a = parse_dp16kd_port(name, cell, 'A', resolve_in, resolve_out)?;
        let port_b = parse_dp16kd_port(name, cell, 'B', resolve_in, resolve_out)?;
        let async_rst = cell
            .parameters
            .get("RESETMODE")
            .and_then(YosysParam::as_trimmed_str)
            == Some("ASYNC");
        let gsr_enabled = cell
            .parameters
            .get("GSR")
            .and_then(YosysParam::as_trimmed_str)
            != Some("DISABLED");

        let mut init = vec![0u16; DP16KD_WORDS_9BIT];
        for row_idx in 0..DP16KD_ROWS {
            let key = format!("INITVAL_{row_idx:02X}");
            if let Some(param) = cell.parameters.get(&key) {
                let mut row_words = [0u16; DP16KD_WORDS_PER_ROW];
                parse_dp16kd_init_row(param, &mut row_words).map_err(|err| {
                    FpgaError::InvalidParam {
                        cell: name.to_string(),
                        param: key,
                        detail: err.to_string(),
                    }
                })?;
                let base = row_idx * DP16KD_WORDS_PER_ROW;
                init[base..base + DP16KD_WORDS_PER_ROW].copy_from_slice(&row_words);
            }
        }
        let mem = init.clone();
        Ok(Self {
            name: name.to_string(),
            port_a,
            port_b,
            async_rst,
            gsr_enabled,
            init,
            mem,
            latch_a: 0,
            oreg_a: 0,
            latch_b: 0,
            oreg_b: 0,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.mem.copy_from_slice(&self.init);
        self.latch_a = 0;
        self.oreg_a = 0;
        self.latch_b = 0;
        self.oreg_b = 0;
    }

    pub(crate) fn bind_output_sink(&mut self, sink_wire: WireId) {
        self.port_a.bind_output_sink(sink_wire);
        self.port_b.bind_output_sink(sink_wire);
    }

    fn drive_outputs_diff(
        &self,
        prev_a: u32,
        prev_b: u32,
        wires: &mut [u8],
        on_change: &mut impl FnMut(WireId),
    ) -> bool {
        let ca = write_bus_18_diff(
            &self.port_a.do_wires,
            self.port_a.do_active_mask,
            prev_a,
            self.current_out_a(),
            wires,
            on_change,
        );
        let cb = write_bus_18_diff(
            &self.port_b.do_wires,
            self.port_b.do_active_mask,
            prev_b,
            self.current_out_b(),
            wires,
            on_change,
        );
        ca || cb
    }

    pub(crate) fn clear_outputs_notify(
        &mut self,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> bool {
        let prev_a = self.current_out_a();
        let prev_b = self.current_out_b();
        self.latch_a = 0;
        self.oreg_a = 0;
        self.latch_b = 0;
        self.oreg_b = 0;
        self.drive_outputs_diff(prev_a, prev_b, wires, &mut on_change)
    }

    pub(crate) fn is_pdp_write(&self) -> bool {
        self.port_a.width == Dp16kdWidth::W36
    }

    pub(crate) fn is_pdp_read(&self) -> bool {
        self.port_b.width == Dp16kdWidth::W36
    }

    #[inline(always)]
    fn current_out_a(&self) -> u32 {
        match self.port_a.reg_mode {
            Dp16kdRegMode::NoReg => self.latch_a,
            Dp16kdRegMode::OutReg => self.oreg_a,
        }
    }

    #[inline(always)]
    fn current_out_b(&self) -> u32 {
        match self.port_b.reg_mode {
            Dp16kdRegMode::NoReg => self.latch_b,
            Dp16kdRegMode::OutReg => self.oreg_b,
        }
    }

    pub(crate) fn sample_port_a(
        &self,
        wires: &[u8],
        buses: &[[WireId; 14]],
        cache: &mut [BramAddrCacheEntry],
        epoch: u32,
    ) -> Dp16kdPortSample {
        sample_dp_port(&self.port_a, wires, buses, cache, epoch)
    }

    pub(crate) fn sample_port_b(
        &self,
        wires: &[u8],
        buses: &[[WireId; 14]],
        cache: &mut [BramAddrCacheEntry],
        epoch: u32,
    ) -> Dp16kdPortSample {
        sample_dp_port(&self.port_b, wires, buses, cache, epoch)
    }

    /// Fast path for a single-port `NoReg` non-PDP clock edge (avoids sample/commit overhead on
    /// idle ports and unchanged reads).
    #[inline]
    pub(crate) fn sample_single_noreg_tdp(
        &self,
        is_port_b: bool,
        wires: &[u8],
        buses: &[[WireId; 14]],
        cache: &mut [BramAddrCacheEntry],
        epoch: u32,
    ) -> FastBramSample {
        let (cfg, cur_latch) = if is_port_b {
            (&self.port_b, self.latch_b)
        } else {
            (&self.port_a, self.latch_a)
        };
        if cfg.eval_rst(wires) {
            return if cur_latch == 0 {
                FastBramSample::NoOp
            } else {
                FastBramSample::FullSample(Dp16kdPortSample {
                    active: true,
                    rst: true,
                    ..Dp16kdPortSample::default()
                })
            };
        }
        if !cfg.eval_ce(wires) || !cfg.eval_cs_match(wires) {
            return FastBramSample::NoOp;
        }
        let addr = read_cached_bram_addr(cfg.addr_bus_id, buses, cache, epoch, wires);
        if cfg.eval_we(wires) {
            return FastBramSample::FullSample(Dp16kdPortSample {
                active: true,
                addr,
                di: read_bus_18(&cfg.di, wires),
                ce: true,
                oce: cfg.oce_flat.eval(wires),
                we: true,
                rst: false,
                cs_match: true,
            });
        }
        let new_val = read_dp_word(&self.mem, cfg.width, addr);
        if new_val == cur_latch {
            FastBramSample::NoOp
        } else {
            FastBramSample::FastRead { new_val }
        }
    }

    pub(crate) fn sample_pdp_di_b(&self, wires: &[u8]) -> u32 {
        read_bus_18(&self.port_b.di, wires)
    }

    pub(crate) fn apply_async_reset_notify(
        &mut self,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> bool {
        if !self.async_rst {
            return false;
        }
        let rst_a = self.port_a.eval_rst(wires);
        let rst_b = self.port_b.eval_rst(wires);
        if !rst_a && !rst_b {
            return false;
        }
        let prev_a = self.current_out_a();
        let prev_b = self.current_out_b();
        let mut changed = false;
        if rst_a && (self.latch_a != 0 || self.oreg_a != 0) {
            self.latch_a = 0;
            self.oreg_a = 0;
            changed = true;
        }
        if rst_b {
            if self.latch_b != 0 || self.oreg_b != 0 {
                self.latch_b = 0;
                self.oreg_b = 0;
                changed = true;
            }
            if self.is_pdp_read() && (self.latch_a != 0 || self.oreg_a != 0) {
                self.latch_a = 0;
                self.oreg_a = 0;
                changed = true;
            }
        }
        if changed {
            let _any = self.drive_outputs_diff(prev_a, prev_b, wires, &mut on_change);
        }
        changed
    }

    pub(crate) fn commit_fast_read_notify(
        &mut self,
        is_port_b: bool,
        new_val: u32,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> bool {
        if is_port_b {
            let prev = self.latch_b;
            self.latch_b = new_val;
            write_bus_18_diff(
                &self.port_b.do_wires,
                self.port_b.do_active_mask,
                prev,
                new_val,
                wires,
                &mut on_change,
            )
        } else {
            let prev = self.latch_a;
            self.latch_a = new_val;
            write_bus_18_diff(
                &self.port_a.do_wires,
                self.port_a.do_active_mask,
                prev,
                new_val,
                wires,
                &mut on_change,
            )
        }
    }

    pub(crate) fn commit_notify(
        &mut self,
        sample: &Dp16kdEdgeSample,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> BramCommitResult {
        let prev_out_a = self.current_out_a();
        let prev_out_b = self.current_out_b();
        let mem_changed = if self.is_pdp_write() || self.is_pdp_read() {
            self.commit_pdp(sample)
        } else {
            self.commit_tdp(sample)
        };
        let output_changed = self.drive_outputs_diff(prev_out_a, prev_out_b, wires, &mut on_change);
        let outreg_a_pending = sample.port_a.active
            && self.port_a.reg_mode == Dp16kdRegMode::OutReg
            && self.oreg_a != self.latch_a
            && sample.port_a.oce;
        let outreg_b_pending = sample.port_b.active
            && self.port_b.reg_mode == Dp16kdRegMode::OutReg
            && sample.port_b.oce
            && (self.oreg_b != self.latch_b || (self.is_pdp_read() && self.oreg_a != self.latch_a));
        BramCommitResult {
            output_changed,
            keep_a_dirty: mem_changed || outreg_a_pending,
            keep_b_dirty: mem_changed || outreg_b_pending,
        }
    }

    fn commit_pdp(&mut self, sample: &Dp16kdEdgeSample) -> bool {
        let sa = sample.port_a;
        let sb = sample.port_b;
        let prev_latch_a = self.latch_a;
        let prev_latch_b = self.latch_b;

        let read_pair = if sb.active && !sb.rst && sb.ce && sb.cs_match {
            if self.is_pdp_read() {
                let base = ((sb.addr >> 5) as usize) * 4;
                let lo = u32::from(self.mem[base]) | (u32::from(self.mem[base + 1]) << 9);
                let hi = u32::from(self.mem[base + 2]) | (u32::from(self.mem[base + 3]) << 9);
                Some(PdpReadPair { lo, hi })
            } else {
                let hi = read_dp_word(&self.mem, self.port_b.width, sb.addr);
                Some(PdpReadPair {
                    lo: prev_latch_a,
                    hi,
                })
            }
        } else {
            None
        };

        let mut mem_changed = false;
        if sa.active && !sa.rst && sa.ce && sa.cs_match && sa.we {
            let base = ((sa.addr >> 5) as usize) * 4;
            let be = sa.addr & 0x0F;
            let words = [
                (sa.di as u16) & WORD9_MASK,
                ((sa.di >> 9) as u16) & WORD9_MASK,
                (sample.pdp_di_b as u16) & WORD9_MASK,
                ((sample.pdp_di_b >> 9) as u16) & WORD9_MASK,
            ];
            for lane in 0..4usize {
                if (be & (1u16 << lane)) != 0 && self.mem[base + lane] != words[lane] {
                    self.mem[base + lane] = words[lane];
                    mem_changed = true;
                }
            }
        }

        if sb.active {
            if sb.rst {
                self.latch_b = 0;
                self.oreg_b = 0;
                if self.is_pdp_read() {
                    self.latch_a = 0;
                    self.oreg_a = 0;
                }
            } else {
                if let Some(pair) = read_pair {
                    if self.is_pdp_read() {
                        self.latch_a = pair.lo;
                    }
                    self.latch_b = pair.hi;
                }
                if self.port_b.reg_mode == Dp16kdRegMode::OutReg && sb.oce {
                    self.oreg_b = prev_latch_b;
                    if self.is_pdp_read() {
                        self.oreg_a = prev_latch_a;
                    }
                }
            }
        }
        mem_changed
    }

    fn commit_tdp(&mut self, sample: &Dp16kdEdgeSample) -> bool {
        let sa = sample.port_a;
        let sb = sample.port_b;
        let prev_latch_a = self.latch_a;
        let prev_latch_b = self.latch_b;
        let a_enabled = sa.active && !sa.rst && sa.ce && sa.cs_match;
        let b_enabled = sb.active && !sb.rst && sb.ce && sb.cs_match;
        let old_a = if a_enabled {
            read_dp_word(&self.mem, self.port_a.width, sa.addr)
        } else {
            0
        };
        let old_b = if b_enabled {
            read_dp_word(&self.mem, self.port_b.width, sb.addr)
        } else {
            0
        };

        let wr_a = if a_enabled && sa.we {
            write_dp_word(&mut self.mem, self.port_a.width, sa.addr, sa.di)
        } else {
            WriteOutcome::NONE
        };
        let wr_b = if b_enabled && sb.we {
            write_dp_word(&mut self.mem, self.port_b.width, sb.addr, sb.di)
        } else {
            WriteOutcome::NONE
        };

        if sa.active {
            let new_a =
                if a_enabled && sa.we && self.port_a.write_mode == Dp16kdWriteMode::WriteThrough {
                    read_dp_word(&self.mem, self.port_a.width, sa.addr)
                } else {
                    old_a
                };
            update_tdp_port_regs(
                &self.port_a,
                TdpUpdate {
                    sample: sa,
                    wrote: wr_a.wrote,
                    old_word: old_a,
                    new_word: new_a,
                    prev_latch: prev_latch_a,
                },
                &mut self.latch_a,
                &mut self.oreg_a,
            );
        }
        if sb.active {
            let new_b =
                if b_enabled && sb.we && self.port_b.write_mode == Dp16kdWriteMode::WriteThrough {
                    read_dp_word(&self.mem, self.port_b.width, sb.addr)
                } else {
                    old_b
                };
            update_tdp_port_regs(
                &self.port_b,
                TdpUpdate {
                    sample: sb,
                    wrote: wr_b.wrote,
                    old_word: old_b,
                    new_word: new_b,
                    prev_latch: prev_latch_b,
                },
                &mut self.latch_b,
                &mut self.oreg_b,
            );
        }
        wr_a.mem_changed || wr_b.mem_changed
    }

    pub(crate) fn drive_outputs(&self, wires: &mut [u8]) {
        write_bus_18(&self.port_a.do_wires, self.current_out_a(), wires);
        write_bus_18(&self.port_b.do_wires, self.current_out_b(), wires);
    }

    pub(crate) fn snapshot(&self) -> Dp16kdSnapshot {
        Dp16kdSnapshot {
            mem: self.mem.clone(),
            latch_a: self.latch_a,
            oreg_a: self.oreg_a,
            latch_b: self.latch_b,
            oreg_b: self.oreg_b,
        }
    }

    pub(crate) fn restore(&mut self, snap: &Dp16kdSnapshot) -> Result<(), FpgaError> {
        if snap.mem.len() != DP16KD_WORDS_9BIT {
            return Err(FpgaError::SnapshotMismatch(format!(
                "DP16KD `{}` expected {} words, got {}",
                self.name,
                DP16KD_WORDS_9BIT,
                snap.mem.len()
            )));
        }
        self.mem.copy_from_slice(&snap.mem);
        self.latch_a = snap.latch_a & WORD18_MASK;
        self.oreg_a = snap.oreg_a & WORD18_MASK;
        self.latch_b = snap.latch_b & WORD18_MASK;
        self.oreg_b = snap.oreg_b & WORD18_MASK;
        Ok(())
    }

    pub(crate) fn read_bytes(&self) -> Vec<u8> {
        self.mem.iter().map(|&w| (w & 0x00FF) as u8).collect()
    }
}

struct TdpUpdate {
    sample: Dp16kdPortSample,
    wrote: bool,
    old_word: u32,
    new_word: u32,
    prev_latch: u32,
}

fn update_tdp_port_regs(cfg: &Dp16kdPortCfg, upd: TdpUpdate, latch: &mut u32, oreg: &mut u32) {
    let sample = upd.sample;
    if sample.rst {
        *latch = 0;
        *oreg = 0;
        return;
    }
    if sample.ce && sample.cs_match {
        if sample.we {
            match cfg.write_mode {
                Dp16kdWriteMode::Normal => {
                    if !upd.wrote && cfg.width != Dp16kdWidth::W18 {
                        *latch = upd.old_word;
                    }
                }
                Dp16kdWriteMode::ReadBeforeWrite => {
                    *latch = upd.old_word;
                }
                Dp16kdWriteMode::WriteThrough => {
                    *latch = upd.new_word;
                }
            }
        } else {
            *latch = upd.old_word;
        }
    }
    if cfg.reg_mode == Dp16kdRegMode::OutReg && sample.oce {
        *oreg = upd.prev_latch;
    }
}

fn read_dp_word(mem: &[u16], width: Dp16kdWidth, addr: u16) -> u32 {
    let byte_idx = (addr >> 3) as usize;
    match width {
        Dp16kdWidth::W1 => u32::from((mem[byte_idx] >> (addr & 7)) & 1),
        Dp16kdWidth::W2 => u32::from((mem[byte_idx] >> (addr & 6)) & 0x3),
        Dp16kdWidth::W4 => u32::from((mem[byte_idx] >> (addr & 4)) & 0xF),
        Dp16kdWidth::W9 => u32::from(mem[byte_idx] & WORD9_MASK),
        Dp16kdWidth::W18 | Dp16kdWidth::W36 => {
            let base = byte_idx & !1;
            u32::from(mem[base] & WORD9_MASK) | (u32::from(mem[base + 1] & WORD9_MASK) << 9)
        }
    }
}

#[derive(Clone, Copy)]
struct WriteOutcome {
    wrote: bool,
    mem_changed: bool,
}

impl WriteOutcome {
    const NONE: Self = Self {
        wrote: false,
        mem_changed: false,
    };
}

#[inline]
fn write_bus_18_diff(
    bus: &[WireId; 18],
    active_mask: u32,
    prev: u32,
    next: u32,
    wires: &mut [u8],
    on_change: &mut impl FnMut(WireId),
) -> bool {
    let mut diff = (prev ^ next) & active_mask;
    if diff == 0 {
        return false;
    }
    let mut changed = false;
    while diff != 0 {
        let bit = diff.trailing_zeros() as usize;
        diff &= diff - 1;
        let wire = bus[bit];
        let val = ((next >> bit) & 1) as u8;
        if wires[wire as usize] != val {
            wires[wire as usize] = val;
            on_change(wire);
            changed = true;
        }
    }
    changed
}

fn write_dp_word(mem: &mut [u16], width: Dp16kdWidth, addr: u16, di: u32) -> WriteOutcome {
    let byte_idx = (addr >> 3) as usize;
    match width {
        Dp16kdWidth::W1 => {
            let shift = addr & 7;
            let next = (mem[byte_idx] & !(1u16 << shift)) | (((di & 1) as u16) << shift);
            let mem_changed = mem[byte_idx] != next;
            mem[byte_idx] = next;
            WriteOutcome {
                wrote: true,
                mem_changed,
            }
        }
        Dp16kdWidth::W2 => {
            let shift = addr & 6;
            let next = (mem[byte_idx] & !(0x3u16 << shift)) | (((di & 0x3) as u16) << shift);
            let mem_changed = mem[byte_idx] != next;
            mem[byte_idx] = next;
            WriteOutcome {
                wrote: true,
                mem_changed,
            }
        }
        Dp16kdWidth::W4 => {
            let shift = addr & 4;
            let next = (mem[byte_idx] & !(0xFu16 << shift)) | (((di & 0xF) as u16) << shift);
            let mem_changed = mem[byte_idx] != next;
            mem[byte_idx] = next;
            WriteOutcome {
                wrote: true,
                mem_changed,
            }
        }
        Dp16kdWidth::W9 => {
            let next = (di as u16) & WORD9_MASK;
            let mem_changed = mem[byte_idx] != next;
            mem[byte_idx] = next;
            WriteOutcome {
                wrote: true,
                mem_changed,
            }
        }
        Dp16kdWidth::W18 | Dp16kdWidth::W36 => {
            let base = byte_idx & !1;
            let be = addr & 0x3;
            let mut mem_changed = false;
            if (be & 0x1) != 0 {
                let next = (di as u16) & WORD9_MASK;
                if mem[base] != next {
                    mem[base] = next;
                    mem_changed = true;
                }
            }
            if (be & 0x2) != 0 {
                let next = ((di >> 9) as u16) & WORD9_MASK;
                if mem[base + 1] != next {
                    mem[base + 1] = next;
                    mem_changed = true;
                }
            }
            WriteOutcome {
                wrote: be != 0,
                mem_changed,
            }
        }
    }
}

fn parse_dp16kd_port(
    cell_name: &str,
    cell: &YosysCell,
    side: char,
    resolve_in: &mut impl FnMut(&str) -> WireId,
    resolve_out: &mut impl FnMut(&str) -> WireId,
) -> Result<Dp16kdPortCfg, FpgaError> {
    let dw_key = format!("DATA_WIDTH_{side}");
    let dw_val = match cell.parameters.get(&dw_key) {
        Some(p) => parse_yosys_param_u64(p).map_err(|err| FpgaError::InvalidParam {
            cell: cell_name.to_string(),
            param: dw_key.clone(),
            detail: err.to_string(),
        })?,
        None => 18,
    };
    let width = Dp16kdWidth::from_u64(cell_name, &dw_key, dw_val)?;
    let wm_key = format!("WRITEMODE_{side}");
    let write_mode = Dp16kdWriteMode::from_param(cell_name, &wm_key, cell.parameters.get(&wm_key))?;
    let rm_key = format!("REGMODE_{side}");
    let reg_mode = Dp16kdRegMode::from_param(cell_name, &rm_key, cell.parameters.get(&rm_key))?;
    let cs_key = format!("CSDECODE_{side}");
    let cs_decode = match cell.parameters.get(&cs_key) {
        Some(p) => {
            (parse_yosys_param_u64(p).map_err(|err| FpgaError::InvalidParam {
                cell: cell_name.to_string(),
                param: cs_key.clone(),
                detail: err.to_string(),
            })? & 0x7) as u8
        }
        None => 0,
    };
    let clk = resolve_in(&format!("CLK{side}"));
    let clk_inv = cell
        .parameters
        .get(&format!("CLK{side}MUX"))
        .and_then(YosysParam::as_trimmed_str)
        == Some("INV");
    let ce = resolve_ctrl_mux(
        cell.parameters.get(&format!("CE{side}MUX")),
        resolve_in(&format!("CE{side}")),
        false,
    );
    let oce = resolve_ctrl_mux(
        cell.parameters.get(&format!("OCE{side}MUX")),
        resolve_in(&format!("OCE{side}")),
        false,
    );
    let we = resolve_ctrl_mux(
        cell.parameters.get(&format!("WE{side}MUX")),
        resolve_in(&format!("WE{side}")),
        false,
    );
    let rst = resolve_ctrl_mux(
        cell.parameters.get(&format!("RST{side}MUX")),
        resolve_in(&format!("RST{side}")),
        false,
    );
    let cs = [
        resolve_ctrl_mux(
            cell.parameters.get(&format!("CS{side}0MUX")),
            resolve_in(&format!("CS{side}0")),
            false,
        ),
        resolve_ctrl_mux(
            cell.parameters.get(&format!("CS{side}1MUX")),
            resolve_in(&format!("CS{side}1")),
            false,
        ),
        resolve_ctrl_mux(
            cell.parameters.get(&format!("CS{side}2MUX")),
            resolve_in(&format!("CS{side}2")),
            false,
        ),
    ];
    let mut addr = [WIRE_ZERO; 14];
    for (i, slot) in addr.iter_mut().enumerate() {
        *slot = resolve_in(&format!("AD{side}{i}"));
    }
    let mut di = [WIRE_ZERO; 18];
    let mut do_wires = [WIRE_UNCONN; 18];
    for i in 0..18usize {
        di[i] = resolve_in(&format!("DI{side}{i}"));
        do_wires[i] = resolve_out(&format!("DO{side}{i}"));
    }
    let ce_flat = ce.flatten();
    let oce_flat = oce.flatten();
    let we_flat = we.flatten();
    let rst_flat = rst.flatten();
    let cs_flat = [cs[0].flatten(), cs[1].flatten(), cs[2].flatten()];
    let ce_always_true = matches!(ce, CtrlMux::Const1)
        || (ce_flat.wire == WIRE_ZERO && ce_flat.inv == 1)
        || (ce_flat.wire == super::ecp5_cells::WIRE_ONE && ce_flat.inv == 0);
    let we_always_false = matches!(we, CtrlMux::Const0)
        || (we_flat.wire == WIRE_ZERO && we_flat.inv == 0)
        || (we_flat.wire == super::ecp5_cells::WIRE_ONE && we_flat.inv == 1);
    let rst_always_false = matches!(rst, CtrlMux::Const0)
        || (rst_flat.wire == WIRE_ZERO && rst_flat.inv == 0)
        || (rst_flat.wire == super::ecp5_cells::WIRE_ONE && rst_flat.inv == 1);
    let cs_all_const = cs_flat
        .iter()
        .all(|c| c.wire == WIRE_ZERO || c.wire == super::ecp5_cells::WIRE_ONE);
    let cs_always_match = cs_all_const && {
        let const_cs = |c: CtrlWire| -> u8 {
            let raw = u8::from(c.wire == super::ecp5_cells::WIRE_ONE);
            raw ^ c.inv
        };
        let val = const_cs(cs_flat[0]) | (const_cs(cs_flat[1]) << 1) | (const_cs(cs_flat[2]) << 2);
        val == cs_decode
    };

    Ok(Dp16kdPortCfg {
        width,
        write_mode,
        reg_mode,
        cs_decode,
        clk,
        clk_inv,
        ce,
        rst,
        ce_flat,
        oce_flat,
        we_flat,
        rst_flat,
        cs_flat,
        ce_always_true,
        we_always_false,
        rst_always_false,
        cs_always_match,
        addr_bus_id: 0,
        addr,
        di,
        do_wires,
        do_active_mask: WORD18_MASK,
    })
}

fn sample_dp_port(
    cfg: &Dp16kdPortCfg,
    wires: &[u8],
    buses: &[[WireId; 14]],
    cache: &mut [BramAddrCacheEntry],
    epoch: u32,
) -> Dp16kdPortSample {
    let rst = cfg.eval_rst(wires);
    let ce = cfg.eval_ce(wires);
    let oce = cfg.oce_flat.eval(wires);
    if rst {
        return Dp16kdPortSample {
            active: true,
            addr: 0,
            di: 0,
            ce,
            oce,
            we: false,
            rst: true,
            cs_match: false,
        };
    }
    let cs_match = cfg.eval_cs_match(wires);
    let enabled = ce && cs_match;
    let we = enabled && cfg.eval_we(wires);
    let addr = if enabled {
        read_cached_bram_addr(cfg.addr_bus_id, buses, cache, epoch, wires)
    } else {
        0
    };
    let di = if we { read_bus_18(&cfg.di, wires) } else { 0 };
    Dp16kdPortSample {
        active: true,
        addr,
        di,
        ce,
        oce,
        we,
        rst: false,
        cs_match,
    }
}
