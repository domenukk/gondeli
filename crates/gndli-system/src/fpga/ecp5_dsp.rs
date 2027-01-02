//! Lattice ECP5 `MULT18X18D` 18x18 signed/unsigned multiplier primitive model.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::FpgaError;
use super::ecp5_cells::{WIRE_ONE, WIRE_UNCONN, WIRE_ZERO, WireId, read_bus_18};
use super::yosys::{YosysCell, YosysParam};

pub(crate) const WORD18_MASK: u32 = 0x0003_FFFF;
const WORD36_MASK: u64 = 0x000F_FFFF_FFFF;
const SIGN_BIT_18: u32 = 1 << 17;
const SIGN_EXT_18: i64 = 1i64 << 18;

#[derive(Clone, Copy, Debug)]
pub(crate) struct MultRegStage {
    pub clk: WireId,
    pub ce: WireId,
    pub rst: WireId,
}

#[derive(Clone, Debug)]
pub(crate) struct Mult18x18Cell {
    pub a: [WireId; 18],
    pub b: [WireId; 18],
    pub sria: [WireId; 18],
    pub srib: [WireId; 18],
    pub signed_a: WireId,
    pub signed_b: WireId,
    pub source_a: WireId,
    pub source_b: WireId,
    pub p: [WireId; 36],
    pub p_active_mask: u64,
    pub signed_p: WireId,
    pub signed_p_active: bool,
    pub reg_a_cfg: Option<MultRegStage>,
    pub reg_b_cfg: Option<MultRegStage>,
    pub reg_pipe_cfg: Option<MultRegStage>,
    pub reg_out_cfg: Option<MultRegStage>,
    pub reg_a: u32,
    pub reg_sa: u8,
    pub reg_b: u32,
    pub reg_sb: u8,
    pub reg_pipe: u64,
    pub reg_sp: u8,
    pub reg_out: u64,
    pub reg_so: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Mult18x18Snapshot {
    pub reg_a: u32,
    pub reg_sa: u8,
    pub reg_b: u32,
    pub reg_sb: u8,
    pub reg_pipe: u64,
    pub reg_sp: u8,
    pub reg_out: u64,
    pub reg_so: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MultEdgeSample {
    pub index: u32,
    pub clk_mask: u8,
    pub raw_a: u32,
    pub raw_sa: u8,
    pub raw_b: u32,
    pub raw_sb: u8,
    pub ce_mask: u8,
    pub rst_mask: u8,
}

struct MultCombOut {
    val: u64,
    signed: u8,
}

struct MultInVal {
    val: u32,
    signed: bool,
}

impl Mult18x18Cell {
    pub(crate) fn from_yosys(
        cell_name: &str,
        cell: &YosysCell,
        resolve_in: &mut impl FnMut(&str) -> WireId,
        resolve_out: &mut impl FnMut(&str) -> WireId,
    ) -> Result<Self, FpgaError> {
        let mut a = [WIRE_ZERO; 18];
        let mut b = [WIRE_ZERO; 18];
        let mut sria = [WIRE_ZERO; 18];
        let mut srib = [WIRE_ZERO; 18];
        for i in 0..18usize {
            a[i] = resolve_in(&format!("A{i}"));
            b[i] = resolve_in(&format!("B{i}"));
            sria[i] = resolve_in(&format!("SRIA{i}"));
            srib[i] = resolve_in(&format!("SRIB{i}"));
        }
        let mut p = [WIRE_UNCONN; 36];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = resolve_out(&format!("P{i}"));
        }
        let reg_a_cfg = parse_mult_stage(cell_name, cell, "REG_INPUTA", resolve_in)?;
        let reg_b_cfg = parse_mult_stage(cell_name, cell, "REG_INPUTB", resolve_in)?;
        let reg_pipe_cfg = parse_mult_stage(cell_name, cell, "REG_PIPELINE", resolve_in)?;
        let reg_out_cfg = parse_mult_stage(cell_name, cell, "REG_OUTPUT", resolve_in)?;
        Ok(Self {
            a,
            b,
            sria,
            srib,
            signed_a: resolve_in("SIGNEDA"),
            signed_b: resolve_in("SIGNEDB"),
            source_a: resolve_in("SOURCEA"),
            source_b: resolve_in("SOURCEB"),
            p,
            p_active_mask: WORD36_MASK,
            signed_p: resolve_out("SIGNEDP"),
            signed_p_active: true,
            reg_a_cfg,
            reg_b_cfg,
            reg_pipe_cfg,
            reg_out_cfg,
            reg_a: 0,
            reg_sa: 0,
            reg_b: 0,
            reg_sb: 0,
            reg_pipe: 0,
            reg_sp: 0,
            reg_out: 0,
            reg_so: 0,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.reg_a = 0;
        self.reg_sa = 0;
        self.reg_b = 0;
        self.reg_sb = 0;
        self.reg_pipe = 0;
        self.reg_sp = 0;
        self.reg_out = 0;
        self.reg_so = 0;
    }

    pub(crate) fn stage_clocks(&self) -> [Option<WireId>; 4] {
        [
            self.reg_a_cfg.map(|s| s.clk),
            self.reg_b_cfg.map(|s| s.clk),
            self.reg_pipe_cfg.map(|s| s.clk),
            self.reg_out_cfg.map(|s| s.clk),
        ]
    }

    pub(crate) fn read_raw_a(&self, wires: &[u8]) -> u32 {
        if wires[self.source_a as usize] != 0 {
            read_bus_18(&self.sria, wires)
        } else {
            read_bus_18(&self.a, wires)
        }
    }

    pub(crate) fn read_raw_b(&self, wires: &[u8]) -> u32 {
        if wires[self.source_b as usize] != 0 {
            read_bus_18(&self.srib, wires)
        } else {
            read_bus_18(&self.b, wires)
        }
    }

    pub(crate) fn bind_output_sink(&mut self, sink_wire: WireId) {
        let mut mask = 0u64;
        for (i, slot) in self.p.iter_mut().enumerate() {
            if *slot >= 2 && *slot < sink_wire {
                mask |= 1u64 << i;
            } else {
                *slot = sink_wire;
            }
        }
        self.p_active_mask = mask;
        if self.signed_p >= 2 && self.signed_p < sink_wire {
            self.signed_p_active = true;
        } else {
            self.signed_p = sink_wire;
            self.signed_p_active = false;
        }
    }

    pub(crate) fn eval_comb_notify(
        &self,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> bool {
        let out = self.compute_comb_output(wires);
        let mut changed = false;
        let mut active = self.p_active_mask;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let w = self.p[bit];
            let new_bit = ((out.val >> bit) & 1) as u8;
            if wires[w as usize] != new_bit {
                wires[w as usize] = new_bit;
                on_change(w);
                changed = true;
            }
        }
        if self.signed_p_active && wires[self.signed_p as usize] != out.signed {
            wires[self.signed_p as usize] = out.signed;
            on_change(self.signed_p);
            changed = true;
        }
        changed
    }

    fn compute_comb_output(&self, wires: &[u8]) -> MultCombOut {
        let op_a = if self.reg_a_cfg.is_some() {
            MultInVal {
                val: self.reg_a,
                signed: self.reg_sa != 0,
            }
        } else {
            MultInVal {
                val: self.read_raw_a(wires),
                signed: wires[self.signed_a as usize] != 0,
            }
        };
        let op_b = if self.reg_b_cfg.is_some() {
            MultInVal {
                val: self.reg_b,
                signed: self.reg_sb != 0,
            }
        } else {
            MultInVal {
                val: self.read_raw_b(wires),
                signed: wires[self.signed_b as usize] != 0,
            }
        };
        let pipe = if self.reg_pipe_cfg.is_some() {
            MultCombOut {
                val: self.reg_pipe,
                signed: self.reg_sp,
            }
        } else {
            MultCombOut {
                val: mul_18x18(op_a.val, op_b.val, op_a.signed, op_b.signed),
                signed: u8::from(op_a.signed || op_b.signed),
            }
        };
        if self.reg_out_cfg.is_some() {
            MultCombOut {
                val: self.reg_out,
                signed: self.reg_so,
            }
        } else {
            pipe
        }
    }

    pub(crate) fn commit_notify(
        &mut self,
        sample: &MultEdgeSample,
        wires: &mut [u8],
        on_change: impl FnMut(WireId),
    ) -> bool {
        let prev_a = MultInVal {
            val: self.reg_a,
            signed: self.reg_sa != 0,
        };
        let prev_b = MultInVal {
            val: self.reg_b,
            signed: self.reg_sb != 0,
        };
        let prev_pipe = MultCombOut {
            val: self.reg_pipe,
            signed: self.reg_sp,
        };

        if (sample.clk_mask & 1) != 0 {
            if (sample.rst_mask & 1) != 0 {
                self.reg_a = 0;
                self.reg_sa = 0;
            } else if (sample.ce_mask & 1) != 0 {
                self.reg_a = sample.raw_a;
                self.reg_sa = sample.raw_sa;
            }
        }
        if (sample.clk_mask & 2) != 0 {
            if (sample.rst_mask & 2) != 0 {
                self.reg_b = 0;
                self.reg_sb = 0;
            } else if (sample.ce_mask & 2) != 0 {
                self.reg_b = sample.raw_b;
                self.reg_sb = sample.raw_sb;
            }
        }
        let in_a = if self.reg_a_cfg.is_some() {
            prev_a
        } else {
            MultInVal {
                val: sample.raw_a,
                signed: sample.raw_sa != 0,
            }
        };
        let in_b = if self.reg_b_cfg.is_some() {
            prev_b
        } else {
            MultInVal {
                val: sample.raw_b,
                signed: sample.raw_sb != 0,
            }
        };
        let prod = MultCombOut {
            val: mul_18x18(in_a.val, in_b.val, in_a.signed, in_b.signed),
            signed: u8::from(in_a.signed || in_b.signed),
        };

        if (sample.clk_mask & 4) != 0 {
            if (sample.rst_mask & 4) != 0 {
                self.reg_pipe = 0;
                self.reg_sp = 0;
            } else if (sample.ce_mask & 4) != 0 {
                self.reg_pipe = prod.val;
                self.reg_sp = prod.signed;
            }
        }
        let out_in = if self.reg_pipe_cfg.is_some() {
            prev_pipe
        } else {
            prod
        };
        if (sample.clk_mask & 8) != 0 {
            if (sample.rst_mask & 8) != 0 {
                self.reg_out = 0;
                self.reg_so = 0;
            } else if (sample.ce_mask & 8) != 0 {
                self.reg_out = out_in.val;
                self.reg_so = out_in.signed;
            }
        }
        self.eval_comb_notify(wires, on_change)
    }

    pub(crate) fn snapshot(&self) -> Mult18x18Snapshot {
        Mult18x18Snapshot {
            reg_a: self.reg_a,
            reg_sa: self.reg_sa,
            reg_b: self.reg_b,
            reg_sb: self.reg_sb,
            reg_pipe: self.reg_pipe,
            reg_sp: self.reg_sp,
            reg_out: self.reg_out,
            reg_so: self.reg_so,
        }
    }

    pub(crate) fn restore(&mut self, snap: Mult18x18Snapshot) {
        self.reg_a = snap.reg_a & WORD18_MASK;
        self.reg_sa = snap.reg_sa & 1;
        self.reg_b = snap.reg_b & WORD18_MASK;
        self.reg_sb = snap.reg_sb & 1;
        self.reg_pipe = snap.reg_pipe & WORD36_MASK;
        self.reg_sp = snap.reg_sp & 1;
        self.reg_out = snap.reg_out & WORD36_MASK;
        self.reg_so = snap.reg_so & 1;
    }
}

fn parse_mult_stage(
    cell_name: &str,
    cell: &YosysCell,
    prefix: &str,
    resolve_in: &mut impl FnMut(&str) -> WireId,
) -> Result<Option<MultRegStage>, FpgaError> {
    let clk_key = format!("{prefix}_CLK");
    let clk_name = cell
        .parameters
        .get(&clk_key)
        .and_then(YosysParam::as_trimmed_str)
        .unwrap_or("NONE");
    if clk_name == "NONE" {
        return Ok(None);
    }
    if !matches!(clk_name, "CLK0" | "CLK1" | "CLK2" | "CLK3") {
        return Err(FpgaError::InvalidParam {
            cell: cell_name.to_string(),
            param: clk_key,
            detail: format!("unsupported clock select `{clk_name}`"),
        });
    }
    let ce_name = cell
        .parameters
        .get(&format!("{prefix}_CE"))
        .and_then(YosysParam::as_trimmed_str)
        .unwrap_or("CE0");
    let rst_name = cell
        .parameters
        .get(&format!("{prefix}_RST"))
        .and_then(YosysParam::as_trimmed_str)
        .unwrap_or("RST0");
    let clk = resolve_in(clk_name);
    let ce = if cell.connections.contains_key(ce_name) {
        resolve_in(ce_name)
    } else {
        WIRE_ONE
    };
    let rst = resolve_in(rst_name);
    Ok(Some(MultRegStage { clk, ce, rst }))
}

#[inline]
fn mul_18x18(raw_a: u32, raw_b: u32, signed_a: bool, signed_b: bool) -> u64 {
    let a = if signed_a && (raw_a & SIGN_BIT_18) != 0 {
        i64::from(raw_a) - SIGN_EXT_18
    } else {
        i64::from(raw_a)
    };
    let b = if signed_b && (raw_b & SIGN_BIT_18) != 0 {
        i64::from(raw_b) - SIGN_EXT_18
    } else {
        i64::from(raw_b)
    };
    (a.wrapping_mul(b) as u64) & WORD36_MASK
}
