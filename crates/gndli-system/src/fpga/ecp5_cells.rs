//! Compiled Lattice ECP5 and generic Yosys gate-level primitive cell models.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::FpgaError;
use super::yosys::{YosysCell, YosysParam, parse_yosys_param_u64};

/// Compact signal wire identifier inside an [`super::RtlSim`].
pub type WireId = u32;
/// Reserved wire index permanently driven to logic `0`.
pub const WIRE_ZERO: WireId = 0;
/// Reserved wire index permanently driven to logic `1`.
pub const WIRE_ONE: WireId = 1;
/// Sentinel wire index indicating an unconnected output pin.
pub const WIRE_UNCONN: WireId = u32::MAX;

const DEFAULT_PLL_LOCK_DELAY: u32 = 1;
const DEFAULT_OSCG_DIV: u32 = 128;

/// Length of the fixed-size wire table enabling compile-time bounds-check elimination on `u16` wires.
pub(crate) const FAST_WIRE_TABLE_LEN: usize = 65_536;
/// Sentinel stored in `FastOp16::inputs[0]` to mark a non-LUT4 operation.
pub(crate) const FAST_SPECIAL_TAG: u16 = u16::MAX;

// 4-input LUT truth-table basis masks for index `a | (b << 1) | (c << 2) | (d << 3)`.
const LUT_MASK_A: u16 = 0xAAAA;
const LUT_MASK_B: u16 = 0xCCCC;
const LUT_MASK_C: u16 = 0xF0F0;
const LUT_NOT_A: u16 = !LUT_MASK_A;
const LUT_BUF_A: u16 = LUT_MASK_A;
const LUT_AND_AB: u16 = LUT_MASK_A & LUT_MASK_B;
const LUT_OR_AB: u16 = LUT_MASK_A | LUT_MASK_B;
const LUT_XOR_AB: u16 = LUT_MASK_A ^ LUT_MASK_B;
const LUT_NAND_AB: u16 = !LUT_AND_AB;
const LUT_NOR_AB: u16 = !LUT_OR_AB;
const LUT_XNOR_AB: u16 = !LUT_XOR_AB;
const LUT_ANDNOT_AB: u16 = LUT_MASK_A & !LUT_MASK_B;
const LUT_ORNOT_AB: u16 = LUT_MASK_A | !LUT_MASK_B;
const LUT_MUX_ABC: u16 = (!LUT_MASK_C & LUT_MASK_A) | (LUT_MASK_C & LUT_MASK_B);

/// Bitflag in [`FastDff::flags`]: invert `LSR` wire.
pub(crate) const DFF_FLAG_LSR_INV: u8 = 1 << 0;
/// Bitflag in [`FastDff::flags`]: invert `CE` wire.
pub(crate) const DFF_FLAG_CE_INV: u8 = 1 << 1;
/// Bitflag in [`FastDff::flags`]: load `preload` (`M`) instead of `REGSET` when `LSR` asserts.
pub(crate) const DFF_FLAG_USE_PRELOAD: u8 = 1 << 2;
/// Bitflag in [`FastDff::flags`]: `REGSET` value (`1` = SET, `0` = RESET).
pub(crate) const DFF_FLAG_REGSET: u8 = 1 << 3;

/// Operation discriminant for uniform lowered combinational ops.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastOpKind {
    Lut4 = 0,
    Ccu2c = 1,
    DprRead = 2,
    MultComb = 3,
    Tristate = 4,
    Loop = 5,
}

/// Uniform 24-byte lowered combinational op supporting arbitrary `u32` wire counts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastOp32 {
    pub inputs: [WireId; 4],
    pub out_or_idx: u32,
    pub init: u16,
    pub kind: FastOpKind,
}

/// Ultra-compact 12-byte lowered combinational op for netlists with `< 65,535` wires.
///
/// When `inputs[0] != FAST_SPECIAL_TAG`, this is a branchless 4-input LUT (`init_or_kind` = truth
/// table, `out_or_idx` = output wire). Otherwise `init_or_kind` encodes [`FastOpKind`] as `u16`
/// and `out_or_idx` holds the primitive table or loop index.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastOp16 {
    pub inputs: [u16; 4],
    pub out_or_idx: u16,
    pub init_or_kind: u16,
}

/// Compact `u16`-indexed `CCU2C` carry-chain slice for zero-bounds-check evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastCcu2c16 {
    pub init0: u16,
    pub init1: u16,
    pub cin: u16,
    pub a0: u16,
    pub b0: u16,
    pub c0: u16,
    pub d0: u16,
    pub a1: u16,
    pub b1: u16,
    pub c1: u16,
    pub d1: u16,
    pub s0: u16,
    pub s1: u16,
    pub cout: u16,
    pub inject1_0: bool,
    pub inject1_1: bool,
}

impl FastCcu2c16 {
    pub(crate) fn from_op(op: &Ccu2cOp) -> Self {
        Self {
            init0: op.init0,
            init1: op.init1,
            cin: op.cin as u16,
            a0: op.a0 as u16,
            b0: op.b0 as u16,
            c0: op.c0 as u16,
            d0: op.d0 as u16,
            a1: op.a1 as u16,
            b1: op.b1 as u16,
            c1: op.c1 as u16,
            d1: op.d1 as u16,
            s0: op.s0 as u16,
            s1: op.s1 as u16,
            cout: op.cout as u16,
            inject1_0: op.inject1_0,
            inject1_1: op.inject1_1,
        }
    }
}

/// Lower any primitive [`CombOp`] into a uniform [`FastOp32`] with output remapped to `sink_wire`.
pub(crate) fn lower_comb_op_fast32(op: CombOp, sink_wire: WireId) -> FastOp32 {
    match op {
        CombOp::Lut4 { init, inputs, out } => FastOp32 {
            inputs,
            out_or_idx: remap_out_wire(out, sink_wire),
            init,
            kind: FastOpKind::Lut4,
        },
        CombOp::Lut2 { init, a, b, out } => FastOp32 {
            inputs: [a, b, WIRE_ZERO, WIRE_ZERO],
            out_or_idx: remap_out_wire(out, sink_wire),
            init: u16::from(init & 0x0F),
            kind: FastOpKind::Lut4,
        },
        CombOp::Pfumx {
            alut,
            blut,
            c0,
            out,
        } => FastOp32 {
            inputs: [blut, alut, c0, WIRE_ZERO],
            out_or_idx: remap_out_wire(out, sink_wire),
            init: LUT_MUX_ABC,
            kind: FastOpKind::Lut4,
        },
        CombOp::L6Mux21 { d0, d1, sd, out } => FastOp32 {
            inputs: [d0, d1, sd, WIRE_ZERO],
            out_or_idx: remap_out_wire(out, sink_wire),
            init: LUT_MUX_ABC,
            kind: FastOpKind::Lut4,
        },
        CombOp::Gate { kind, a, b, c, out } => {
            let (init, inputs) = match kind {
                GateKind::Not => (LUT_NOT_A, [a, WIRE_ZERO, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Buf => (LUT_BUF_A, [a, WIRE_ZERO, WIRE_ZERO, WIRE_ZERO]),
                GateKind::And => (LUT_AND_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Or => (LUT_OR_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Xor => (LUT_XOR_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Nand => (LUT_NAND_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Nor => (LUT_NOR_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Xnor => (LUT_XNOR_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::AndNot => (LUT_ANDNOT_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::OrNot => (LUT_ORNOT_AB, [a, b, WIRE_ZERO, WIRE_ZERO]),
                GateKind::Mux => (LUT_MUX_ABC, [a, b, c, WIRE_ZERO]),
            };
            FastOp32 {
                inputs,
                out_or_idx: remap_out_wire(out, sink_wire),
                init,
                kind: FastOpKind::Lut4,
            }
        }
        CombOp::Ccu2c(idx) => FastOp32 {
            inputs: [WIRE_ZERO; 4],
            out_or_idx: idx,
            init: 0,
            kind: FastOpKind::Ccu2c,
        },
        CombOp::DprRead(idx) => FastOp32 {
            inputs: [WIRE_ZERO; 4],
            out_or_idx: idx,
            init: 0,
            kind: FastOpKind::DprRead,
        },
        CombOp::MultComb(idx) => FastOp32 {
            inputs: [WIRE_ZERO; 4],
            out_or_idx: idx,
            init: 0,
            kind: FastOpKind::MultComb,
        },
        CombOp::Tristate(idx) => FastOp32 {
            inputs: [WIRE_ZERO; 4],
            out_or_idx: idx,
            init: 0,
            kind: FastOpKind::Tristate,
        },
    }
}

/// Convert a [`FastOp32`] into a 12-byte [`FastOp16`] (caller ensures all indices `< u16::MAX`).
pub(crate) fn pack_fast_op16(op: FastOp32) -> FastOp16 {
    if op.kind == FastOpKind::Lut4 {
        FastOp16 {
            inputs: [
                op.inputs[0] as u16,
                op.inputs[1] as u16,
                op.inputs[2] as u16,
                op.inputs[3] as u16,
            ],
            out_or_idx: op.out_or_idx as u16,
            init_or_kind: op.init,
        }
    } else {
        FastOp16 {
            inputs: [FAST_SPECIAL_TAG, 0, 0, 0],
            out_or_idx: op.out_or_idx as u16,
            init_or_kind: u16::from(op.kind as u8),
        }
    }
}

/// Remap constant or unconnected output wires to the dedicated dummy sink wire slot.
#[inline(always)]
pub(crate) const fn remap_out_wire(wire: WireId, sink_wire: WireId) -> WireId {
    if wire >= 2 && wire < sink_wire {
        wire
    } else {
        sink_wire
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateKind {
    Not,
    Buf,
    And,
    Or,
    Xor,
    Nand,
    Nor,
    Xnor,
    AndNot,
    OrNot,
    Mux,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CombOp {
    Lut4 {
        init: u16,
        inputs: [WireId; 4],
        out: WireId,
    },
    Lut2 {
        init: u8,
        a: WireId,
        b: WireId,
        out: WireId,
    },
    Pfumx {
        alut: WireId,
        blut: WireId,
        c0: WireId,
        out: WireId,
    },
    L6Mux21 {
        d0: WireId,
        d1: WireId,
        sd: WireId,
        out: WireId,
    },
    Gate {
        kind: GateKind,
        a: WireId,
        b: WireId,
        c: WireId,
        out: WireId,
    },
    Ccu2c(u32),
    DprRead(u32),
    MultComb(u32),
    Tristate(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ccu2cOp {
    pub init0: u16,
    pub init1: u16,
    pub inject1_0: bool,
    pub inject1_1: bool,
    pub cin: WireId,
    pub a0: WireId,
    pub b0: WireId,
    pub c0: WireId,
    pub d0: WireId,
    pub a1: WireId,
    pub b1: WireId,
    pub c1: WireId,
    pub d1: WireId,
    pub s0: WireId,
    pub s1: WireId,
    pub cout: WireId,
}

#[inline]
pub(crate) fn write_wire(wires: &mut [u8], wire: WireId, val: u8) {
    if wire >= 2 && wire != WIRE_UNCONN {
        wires[wire as usize] = val & 1;
    }
}

#[inline]
pub(crate) fn write_wire_changed(wires: &mut [u8], wire: WireId, val: u8) -> bool {
    if wire >= 2 && wire != WIRE_UNCONN {
        let bit = val & 1;
        let slot = &mut wires[wire as usize];
        if *slot != bit {
            *slot = bit;
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn eval_ccu2c_notify(
    op: &Ccu2cOp,
    wires: &mut [u8],
    mut on_change: impl FnMut(WireId),
) -> bool {
    let a0 = wires[op.a0 as usize];
    let b0 = wires[op.b0 as usize];
    let c0 = wires[op.c0 as usize];
    let d0 = wires[op.d0 as usize];
    let cin = wires[op.cin as usize];
    let idx4_0 = (d0 << 3) | (c0 << 2) | (b0 << 1) | a0;
    let lut4_0 = ((op.init0 >> idx4_0) & 1) as u8;
    let lut2_0 = ((op.init0 >> ((b0 << 1) | a0)) & 1) as u8;
    let (gated_cin_0, gated_lut2_0) = if op.inject1_0 {
        (0u8, 0u8)
    } else {
        (cin, lut2_0)
    };
    let s0 = lut4_0 ^ gated_cin_0;
    let cout_0 = ((lut4_0 ^ 1) & gated_lut2_0) | (lut4_0 & cin);

    let a1 = wires[op.a1 as usize];
    let b1 = wires[op.b1 as usize];
    let c1 = wires[op.c1 as usize];
    let d1 = wires[op.d1 as usize];
    let idx4_1 = (d1 << 3) | (c1 << 2) | (b1 << 1) | a1;
    let lut4_1 = ((op.init1 >> idx4_1) & 1) as u8;
    let lut2_1 = ((op.init1 >> ((b1 << 1) | a1)) & 1) as u8;
    let (gated_cin_1, gated_lut2_1) = if op.inject1_1 {
        (0u8, 0u8)
    } else {
        (cout_0, lut2_1)
    };
    let s1 = lut4_1 ^ gated_cin_1;
    let cout = ((lut4_1 ^ 1) & gated_lut2_1) | (lut4_1 & cout_0);

    let mut changed = false;
    if wires[op.s0 as usize] != s0 {
        wires[op.s0 as usize] = s0;
        on_change(op.s0);
        changed = true;
    }
    if wires[op.s1 as usize] != s1 {
        wires[op.s1 as usize] = s1;
        on_change(op.s1);
        changed = true;
    }
    if wires[op.cout as usize] != cout {
        wires[op.cout as usize] = cout;
        on_change(op.cout);
        changed = true;
    }
    changed
}

#[inline(always)]
pub(crate) fn eval_ccu2c16_notify(
    op: &FastCcu2c16,
    wires: &mut [u8; FAST_WIRE_TABLE_LEN],
    mut on_change: impl FnMut(WireId),
) -> bool {
    let a0 = wires[usize::from(op.a0)];
    let b0 = wires[usize::from(op.b0)];
    let c0 = wires[usize::from(op.c0)];
    let d0 = wires[usize::from(op.d0)];
    let cin = wires[usize::from(op.cin)];
    let idx4_0 = (d0 << 3) | (c0 << 2) | (b0 << 1) | a0;
    let lut4_0 = ((op.init0 >> idx4_0) & 1) as u8;
    let lut2_0 = ((op.init0 >> ((b0 << 1) | a0)) & 1) as u8;
    let (gated_cin_0, gated_lut2_0) = if op.inject1_0 {
        (0u8, 0u8)
    } else {
        (cin, lut2_0)
    };
    let s0 = lut4_0 ^ gated_cin_0;
    let cout_0 = ((lut4_0 ^ 1) & gated_lut2_0) | (lut4_0 & cin);

    let a1 = wires[usize::from(op.a1)];
    let b1 = wires[usize::from(op.b1)];
    let c1 = wires[usize::from(op.c1)];
    let d1 = wires[usize::from(op.d1)];
    let idx4_1 = (d1 << 3) | (c1 << 2) | (b1 << 1) | a1;
    let lut4_1 = ((op.init1 >> idx4_1) & 1) as u8;
    let lut2_1 = ((op.init1 >> ((b1 << 1) | a1)) & 1) as u8;
    let (gated_cin_1, gated_lut2_1) = if op.inject1_1 {
        (0u8, 0u8)
    } else {
        (cout_0, lut2_1)
    };
    let s1 = lut4_1 ^ gated_cin_1;
    let cout = ((lut4_1 ^ 1) & gated_lut2_1) | (lut4_1 & cout_0);

    let mut changed = false;
    let s0_idx = usize::from(op.s0);
    if wires[s0_idx] != s0 {
        wires[s0_idx] = s0;
        on_change(WireId::from(op.s0));
        changed = true;
    }
    let s1_idx = usize::from(op.s1);
    if wires[s1_idx] != s1 {
        wires[s1_idx] = s1;
        on_change(WireId::from(op.s1));
        changed = true;
    }
    let cout_idx = usize::from(op.cout);
    if wires[cout_idx] != cout {
        wires[cout_idx] = cout;
        on_change(WireId::from(op.cout));
        changed = true;
    }
    changed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CtrlMux {
    Const0,
    Const1,
    Direct(WireId),
    Invert(WireId),
}

/// Branchless flattened control-mux wire (`(wires[wire] ^ inv) != 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CtrlWire {
    pub wire: WireId,
    pub inv: u8,
}

impl CtrlWire {
    #[inline(always)]
    pub(crate) fn eval(self, wires: &[u8]) -> bool {
        (wires[self.wire as usize] ^ self.inv) != 0
    }
}

impl CtrlMux {
    #[inline]
    pub(crate) const fn wire(self) -> Option<WireId> {
        match self {
            Self::Const0 | Self::Const1 => None,
            Self::Direct(w) | Self::Invert(w) => Some(w),
        }
    }

    #[inline]
    pub(crate) const fn flatten(self) -> CtrlWire {
        match self {
            Self::Const0 => CtrlWire {
                wire: WIRE_ZERO,
                inv: 0,
            },
            Self::Const1 => CtrlWire {
                wire: WIRE_ONE,
                inv: 0,
            },
            Self::Direct(w) => CtrlWire { wire: w, inv: 0 },
            Self::Invert(w) => CtrlWire { wire: w, inv: 1 },
        }
    }

    #[inline]
    pub(crate) fn eval(self, wires: &[u8]) -> bool {
        match self {
            Self::Const0 => false,
            Self::Const1 => true,
            Self::Direct(w) => wires[w as usize] != 0,
            Self::Invert(w) => wires[w as usize] == 0,
        }
    }
}

pub(crate) fn resolve_ctrl_mux(
    param: Option<&YosysParam>,
    wire: WireId,
    default_const_one: bool,
) -> CtrlMux {
    match param.and_then(YosysParam::as_trimmed_str) {
        Some("1") => CtrlMux::Const1,
        Some("0") => CtrlMux::Const0,
        Some("INV") => CtrlMux::Invert(wire),
        Some(_) => CtrlMux::Direct(wire),
        None => {
            if default_const_one {
                CtrlMux::Const1
            } else {
                CtrlMux::Direct(wire)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DffCell {
    pub clk: WireId,
    pub clk_inv: bool,
    pub ce: CtrlMux,
    pub lsr: CtrlMux,
    pub di: WireId,
    pub preload: WireId,
    pub use_preload: bool,
    pub q: WireId,
    pub regset: u8,
    pub async_sr: bool,
    pub gsr_enabled: bool,
}

impl DffCell {
    #[inline]
    pub(crate) fn sr_val(&self, wires: &[u8]) -> u8 {
        if self.use_preload {
            wires[self.preload as usize]
        } else {
            self.regset
        }
    }
}

/// Compact, branchless flip-flop descriptor stored contiguously per clock-edge queue.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastDff {
    pub dff_idx: u32,
    pub di: WireId,
    pub q: WireId,
    pub ce_wire: WireId,
    pub lsr_wire: WireId,
    pub preload: WireId,
    pub flags: u8,
}

impl FastDff {
    pub(crate) fn from_cell(dff_idx: u32, ff: &DffCell, sink_wire: WireId) -> Self {
        let ce = ff.ce.flatten();
        let lsr = ff.lsr.flatten();
        let mut flags = 0u8;
        if lsr.inv != 0 {
            flags |= DFF_FLAG_LSR_INV;
        }
        if ce.inv != 0 {
            flags |= DFF_FLAG_CE_INV;
        }
        if ff.use_preload {
            flags |= DFF_FLAG_USE_PRELOAD;
        }
        if ff.regset != 0 {
            flags |= DFF_FLAG_REGSET;
        }
        Self {
            dff_idx,
            di: ff.di,
            q: remap_out_wire(ff.q, sink_wire),
            ce_wire: ce.wire,
            lsr_wire: lsr.wire,
            preload: ff.preload,
            flags,
        }
    }

    #[inline(always)]
    pub(crate) fn sample(&self, wires: &[u8], cur_q: u8) -> u8 {
        let lsr = wires[self.lsr_wire as usize] ^ (self.flags & DFF_FLAG_LSR_INV);
        if lsr != 0 {
            if (self.flags & DFF_FLAG_USE_PRELOAD) != 0 {
                wires[self.preload as usize]
            } else {
                u8::from((self.flags & DFF_FLAG_REGSET) != 0)
            }
        } else {
            let ce = wires[self.ce_wire as usize] ^ u8::from((self.flags & DFF_FLAG_CE_INV) != 0);
            if ce != 0 {
                wires[self.di as usize]
            } else {
                cur_q
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Dpr16x4Cell {
    pub di: [WireId; 4],
    pub wad: [WireId; 4],
    pub rad: [WireId; 4],
    pub do_wires: [WireId; 4],
    pub do_active_mask: u8,
    pub wck: WireId,
    pub wck_inv: bool,
    pub wre_flat: CtrlWire,
    pub init: [u8; 16],
    pub mem: [u8; 16],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DprWriteSample {
    pub index: u32,
    pub addr: u8,
    pub data: u8,
}

impl Dpr16x4Cell {
    pub(crate) fn bind_output_sink(&mut self, sink_wire: WireId) {
        let mut mask = 0u8;
        for (i, slot) in self.do_wires.iter_mut().enumerate() {
            if *slot >= 2 && *slot < sink_wire {
                mask |= 1u8 << i;
            } else {
                *slot = sink_wire;
            }
        }
        self.do_active_mask = mask;
    }

    #[inline]
    pub(crate) fn eval_read_notify(
        &self,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> bool {
        let addr = (wires[self.rad[0] as usize]
            | (wires[self.rad[1] as usize] << 1)
            | (wires[self.rad[2] as usize] << 2)
            | (wires[self.rad[3] as usize] << 3)) as usize;
        let val = self.mem[addr];
        let mut changed = false;
        let mut mask = self.do_active_mask;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = self.do_wires[bit];
            let new_bit = (val >> bit) & 1;
            if wires[w as usize] != new_bit {
                wires[w as usize] = new_bit;
                on_change(w);
                changed = true;
            }
        }
        changed
    }

    #[inline]
    pub(crate) fn sample_write(&self, index: u32, wires: &[u8]) -> Option<DprWriteSample> {
        if !self.wre_flat.eval(wires) {
            return None;
        }
        let addr = wires[self.wad[0] as usize]
            | (wires[self.wad[1] as usize] << 1)
            | (wires[self.wad[2] as usize] << 2)
            | (wires[self.wad[3] as usize] << 3);
        let data = wires[self.di[0] as usize]
            | (wires[self.di[1] as usize] << 1)
            | (wires[self.di[2] as usize] << 2)
            | (wires[self.di[3] as usize] << 3);
        Some(DprWriteSample { index, addr, data })
    }
}

#[inline]
pub(crate) fn read_bus_18(bus: &[WireId; 18], wires: &[u8]) -> u32 {
    let mut acc = 0u32;
    for (i, &w) in bus.iter().enumerate() {
        acc |= u32::from(wires[w as usize]) << i;
    }
    acc
}

#[inline]
pub(crate) fn write_bus_18(bus: &[WireId; 18], val: u32, wires: &mut [u8]) {
    for (i, &w) in bus.iter().enumerate() {
        write_wire(wires, w, ((val >> i) & 1) as u8);
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TristateDriver {
    pub data: WireId,
    pub enable: WireId,
    pub enable_active_low: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TristateSnapshot {
    pub pull_up: bool,
    pub ext_drive_low: bool,
    pub ext_override: Option<bool>,
}

#[derive(Clone, Debug)]
pub(crate) struct TristateNet {
    pub wire: WireId,
    pub drivers: Vec<TristateDriver>,
    pub pull_up: bool,
    pub ext_drive_low: bool,
    pub ext_override: Option<bool>,
}

impl TristateNet {
    #[inline]
    pub(crate) fn eval_notify(&self, wires: &mut [u8], mut on_change: impl FnMut(WireId)) -> bool {
        let resolved = if let Some(forced) = self.ext_override {
            u8::from(forced)
        } else {
            let mut any_low = self.ext_drive_low;
            let mut any_high = false;
            for drv in &self.drivers {
                let en_raw = wires[drv.enable as usize] != 0;
                let enabled = if drv.enable_active_low {
                    !en_raw
                } else {
                    en_raw
                };
                if enabled {
                    if wires[drv.data as usize] == 0 {
                        any_low = true;
                    } else {
                        any_high = true;
                    }
                }
            }
            if any_low {
                0
            } else if any_high || self.pull_up {
                1
            } else {
                0
            }
        };
        if write_wire_changed(wires, self.wire, resolved) {
            on_change(self.wire);
            true
        } else {
            false
        }
    }

    pub(crate) fn snapshot(&self) -> TristateSnapshot {
        TristateSnapshot {
            pull_up: self.pull_up,
            ext_drive_low: self.ext_drive_low,
            ext_override: self.ext_override,
        }
    }

    pub(crate) fn restore(&mut self, snap: TristateSnapshot) {
        self.pull_up = snap.pull_up;
        self.ext_drive_low = snap.ext_drive_low;
        self.ext_override = snap.ext_override;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PllSnapshot {
    pub lock_delay_cycles: u32,
    pub lock_counter: u32,
    pub locked: bool,
    pub forced_lock: Option<bool>,
}

#[derive(Clone, Debug)]
pub(crate) struct PllCell {
    pub clki: WireId,
    pub rst: WireId,
    pub pllrst_ena: bool,
    pub enclkop: WireId,
    pub clkop: WireId,
    pub clkos: WireId,
    pub clkos2: WireId,
    pub clkos3: WireId,
    pub clkintfb: WireId,
    pub lock: WireId,
    pub intlock: WireId,
    pub refclk: WireId,
    pub clkop_enabled: bool,
    pub mult: u32,
    pub lock_delay_cycles: u32,
    pub lock_counter: u32,
    pub locked: bool,
    pub forced_lock: Option<bool>,
}

impl PllCell {
    pub(crate) fn from_yosys(
        cell_name: &str,
        cell: &YosysCell,
        resolve_in: &mut impl FnMut(&str) -> WireId,
        resolve_out: &mut impl FnMut(&str) -> WireId,
    ) -> Result<Self, FpgaError> {
        let clki_div = parse_opt_u64(cell_name, cell, "CLKI_DIV", 1)?.max(1);
        let clkfb_div = parse_opt_u64(cell_name, cell, "CLKFB_DIV", 1)?.max(1);
        let mult = u32::try_from((clkfb_div / clki_div).max(1)).unwrap_or(1);
        let clkop_enabled = cell
            .parameters
            .get("CLKOP_ENABLE")
            .and_then(YosysParam::as_trimmed_str)
            != Some("DISABLED");
        let pllrst_ena = cell
            .parameters
            .get("PLLRST_ENA")
            .and_then(YosysParam::as_trimmed_str)
            == Some("ENABLED");
        let enclkop = if cell.connections.contains_key("ENCLKOP") {
            resolve_in("ENCLKOP")
        } else {
            WIRE_ONE
        };
        Ok(Self {
            clki: resolve_in("CLKI"),
            rst: resolve_in("RST"),
            pllrst_ena,
            enclkop,
            clkop: resolve_out("CLKOP"),
            clkos: resolve_out("CLKOS"),
            clkos2: resolve_out("CLKOS2"),
            clkos3: resolve_out("CLKOS3"),
            clkintfb: resolve_out("CLKINTFB"),
            lock: resolve_out("LOCK"),
            intlock: resolve_out("INTLOCK"),
            refclk: resolve_out("REFCLK"),
            clkop_enabled,
            mult,
            lock_delay_cycles: DEFAULT_PLL_LOCK_DELAY,
            lock_counter: 0,
            locked: false,
            forced_lock: None,
        })
    }

    pub(crate) fn is_reset(&self, wires: &[u8]) -> bool {
        self.pllrst_ena && wires[self.rst as usize] != 0
    }

    pub(crate) fn effective_lock(&self, wires: &[u8]) -> bool {
        if let Some(forced) = self.forced_lock {
            forced
        } else {
            self.locked && !self.is_reset(wires)
        }
    }

    pub(crate) fn sync_lock_wires_notify(
        &self,
        wires: &mut [u8],
        mut on_change: impl FnMut(WireId),
    ) -> bool {
        let locked = u8::from(self.effective_lock(wires));
        let mut changed = false;
        if write_wire_changed(wires, self.lock, locked) {
            on_change(self.lock);
            changed = true;
        }
        if write_wire_changed(wires, self.intlock, locked) {
            on_change(self.intlock);
            changed = true;
        }
        let ref_val = wires[self.clki as usize];
        if write_wire_changed(wires, self.refclk, ref_val) {
            on_change(self.refclk);
            changed = true;
        }
        changed
    }

    pub(crate) fn reset(&mut self) {
        self.lock_counter = 0;
        self.locked = false;
        self.forced_lock = None;
    }

    pub(crate) fn snapshot(&self) -> PllSnapshot {
        PllSnapshot {
            lock_delay_cycles: self.lock_delay_cycles,
            lock_counter: self.lock_counter,
            locked: self.locked,
            forced_lock: self.forced_lock,
        }
    }

    pub(crate) fn restore(&mut self, snap: PllSnapshot) {
        self.lock_delay_cycles = snap.lock_delay_cycles;
        self.lock_counter = snap.lock_counter;
        self.locked = snap.locked;
        self.forced_lock = snap.forced_lock;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct OscgSnapshot {
    pub div: u32,
    pub half_period: u32,
    pub counter: u32,
    pub level: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct OscgCell {
    pub osc: WireId,
    pub div: u32,
    pub half_period: u32,
    pub counter: u32,
    pub level: u8,
}

impl OscgCell {
    pub(crate) fn from_yosys(
        cell_name: &str,
        cell: &YosysCell,
        resolve_out: &mut impl FnMut(&str) -> WireId,
    ) -> Result<Self, FpgaError> {
        let div_u64 = parse_opt_u64(cell_name, cell, "DIV", u64::from(DEFAULT_OSCG_DIV))?.max(2);
        let div = u32::try_from(div_u64).unwrap_or(DEFAULT_OSCG_DIV);
        Ok(Self {
            osc: resolve_out("OSC"),
            div,
            half_period: (div / 2).max(1),
            counter: 0,
            level: 0,
        })
    }

    pub(crate) fn set_divisor(&mut self, div: u32) {
        let clamped = div.max(2);
        self.div = clamped;
        self.half_period = (clamped / 2).max(1);
        self.counter = 0;
    }

    pub(crate) fn reset(&mut self) {
        self.counter = 0;
        self.level = 0;
    }

    pub(crate) fn snapshot(&self) -> OscgSnapshot {
        OscgSnapshot {
            div: self.div,
            half_period: self.half_period,
            counter: self.counter,
            level: self.level,
        }
    }

    pub(crate) fn restore(&mut self, snap: OscgSnapshot) {
        self.div = snap.div.max(2);
        self.half_period = snap.half_period.max(1);
        self.counter = snap.counter;
        self.level = snap.level & 1;
    }
}

pub(crate) fn parse_opt_u64(
    cell_name: &str,
    cell: &YosysCell,
    key: &str,
    default: u64,
) -> Result<u64, FpgaError> {
    match cell.parameters.get(key) {
        Some(param) => parse_yosys_param_u64(param).map_err(|err| FpgaError::InvalidParam {
            cell: cell_name.to_string(),
            param: key.to_string(),
            detail: err.to_string(),
        }),
        None => Ok(default),
    }
}

pub(crate) use super::ecp5_bram::{
    BramAddrCacheEntry, Dp16kdCell, Dp16kdEdgeSample, Dp16kdSnapshot, FastBramSample,
    PendingBramRead,
};
pub use super::ecp5_bram::{
    DP16KD_ROWS, DP16KD_WORDS_9BIT, Dp16kdRegMode, Dp16kdWidth, Dp16kdWriteMode,
};
pub(crate) use super::ecp5_dsp::{Mult18x18Cell, Mult18x18Snapshot, MultEdgeSample};
