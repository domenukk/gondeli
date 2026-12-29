// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure instruction-classification and symbolic stack-delta helpers for [`super::decoder`].

#![forbid(unsafe_code)]

use gndli_core::{AddressSpaceId, Varnode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp, UserOpId};

/// Kind of Thumb-2 exclusive or store-release access decoded by [`classify_thumb32_exclusive`].
#[derive(Clone, Copy)]
pub(super) enum ExclusiveKind {
    Load,
    Store,
    StoreRelease,
}

/// Decoded Thumb-2 exclusive/release instruction metadata.
#[derive(Clone, Copy)]
pub(super) struct ExclusiveInfo {
    pub(super) is_store: ExclusiveKind,
    pub(super) rn: u8,
    pub(super) extra: u64,
}

struct SpOffset {
    vn: Varnode,
    delta: i64,
}

fn varnodes_overlap(a: Varnode, b: Varnode) -> bool {
    if a.space != b.space {
        return false;
    }
    let a_end = a.offset.saturating_add(u64::from(a.size));
    let b_end = b.offset.saturating_add(u64::from(b.size));
    a.offset < b_end && b.offset < a_end
}

fn lookup_sp_offset(entries: &[SpOffset], vn: Varnode) -> Option<i64> {
    entries.iter().find(|e| e.vn == vn).map(|e| e.delta)
}

fn set_sp_offset(entries: &mut Vec<SpOffset>, out: Varnode, delta: Option<i64>) {
    entries.retain(|e| !varnodes_overlap(e.vn, out));
    if let Some(d) = delta {
        entries.push(SpOffset { vn: out, delta: d });
    }
}

fn const_i64(vn: Varnode, const_space: AddressSpaceId) -> Option<i64> {
    if vn.space != const_space || vn.size == 0 || vn.size > 8 {
        return None;
    }
    let bits = vn.size * 8;
    let val = if bits == 64 {
        vn.offset as i64
    } else {
        let sh = 64 - bits;
        ((vn.offset << sh) as i64) >> sh
    };
    Some(val)
}

/// Traces straight-line P-Code ops (`Copy`, `IntAdd`, `IntSub` with constants) starting from
/// `sp_vn => 0` and returns the net constant byte delta applied to `sp_vn` when unambiguous.
pub(super) fn trace_sp_const_delta(
    ops: &[PcodeInst],
    sp_vn: Varnode,
    const_space: AddressSpaceId,
) -> Option<i64> {
    let mut entries = Vec::with_capacity(8);
    entries.push(SpOffset {
        vn: sp_vn,
        delta: 0,
    });
    for op in ops {
        if matches!(
            op.op,
            PcodeOp::Branch | PcodeOp::CBranch | PcodeOp::CallOther
        ) {
            return None;
        }
        let Some(out) = op.output else {
            continue;
        };
        let next = match op.op {
            PcodeOp::Copy if op.inputs.len() == 1 => lookup_sp_offset(&entries, op.inputs[0]),
            PcodeOp::IntAdd if op.inputs.len() == 2 => {
                if let (Some(d), Some(k)) = (
                    lookup_sp_offset(&entries, op.inputs[0]),
                    const_i64(op.inputs[1], const_space),
                ) {
                    d.checked_add(k)
                } else if let (Some(k), Some(d)) = (
                    const_i64(op.inputs[0], const_space),
                    lookup_sp_offset(&entries, op.inputs[1]),
                ) {
                    d.checked_add(k)
                } else {
                    None
                }
            }
            PcodeOp::IntSub if op.inputs.len() == 2 => {
                if let (Some(d), Some(k)) = (
                    lookup_sp_offset(&entries, op.inputs[0]),
                    const_i64(op.inputs[1], const_space),
                ) {
                    d.checked_sub(k)
                } else {
                    None
                }
            }
            _ => None,
        };
        set_sp_offset(&mut entries, out, next);
    }
    lookup_sp_offset(&entries, sp_vn)
}

pub(super) fn ensure_userop(isa: &mut IsaInfo, name: &str) -> UserOpId {
    let idx = isa
        .user_ops
        .iter()
        .position(|existing| existing == name)
        .unwrap_or_else(|| {
            let next = isa.user_ops.len();
            isa.user_ops.push(name.to_string());
            next
        });
    UserOpId(idx as u32)
}

pub(super) fn has_relative_branch_to_end(d: &DecodedInst, const_space: AddressSpaceId) -> bool {
    let orig_len = d.ops.len() as i64;
    for (idx, op) in d.ops.iter().enumerate() {
        if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
            && let Some(target) = op.inputs.first()
            && target.space == const_space
        {
            let rel = target.offset as i64;
            if (idx as i64).wrapping_add(rel) >= orig_len {
                return true;
            }
        }
    }
    false
}

pub(super) const fn is_thumb32_logical_s(hw1: u16, hw2: u16) -> bool {
    if (hw2 & 0x8000) != 0 || (hw1 & 0x0010) == 0 {
        return false;
    }
    let op = (hw1 >> 5) & 0xf;
    let is_mod_imm = (hw1 & 0xfa00) == 0xf000;
    let is_shifted_reg = (hw1 & 0xfe00) == 0xea00;
    (is_mod_imm || is_shifted_reg) && op <= 4
}

pub(super) const fn classify_thumb32_exclusive(hw1: u16, hw2: u16) -> Option<ExclusiveInfo> {
    let rn = (hw1 & 0xf) as u8;
    let rn64 = rn as u64;
    let hi = hw1 >> 4;
    let op2 = (hw2 >> 4) & 0xf;
    match hi {
        // `LDREX Rt, [Rn, #imm8*4]`
        0xe85 if (hw2 & 0x0f00) == 0x0f00 => {
            let imm8 = (hw2 & 0xff) as u64;
            let rt = ((hw2 >> 12) & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Load,
                rn,
                extra: 4 | (rn64 << 4) | (rt << 8) | ((imm8 << 2) << 16),
            })
        }
        // `STREX Rd, Rt, [Rn, #imm8*4]`
        0xe84 => {
            let imm8 = (hw2 & 0xff) as u64;
            let rt = ((hw2 >> 12) & 0xf) as u64;
            let rd = ((hw2 >> 8) & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Store,
                rn,
                extra: 4 | (rn64 << 4) | (rt << 8) | (rd << 12) | ((imm8 << 2) << 16),
            })
        }
        // `LDREXB`/`LDREXH`/`LDAEXB`/`LDAEXH`/`LDAEX`
        0xe8d if (hw2 & 0x0f0f) == 0x0f0f => {
            let width = match op2 {
                0x4 | 0xc => 1u64,
                0x5 | 0xd => 2u64,
                0xe => 4u64,
                _ => return None,
            };
            let rt = ((hw2 >> 12) & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Load,
                rn,
                extra: width | (rn64 << 4) | (rt << 8),
            })
        }
        // `STREXB`/`STREXH`/`STLEXB`/`STLEXH`/`STLEX` and `STLB`/`STLH`/`STL`
        0xe8c if (hw2 & 0x0f00) == 0x0f00 => {
            if matches!(op2, 0x8..=0xa) && (hw2 & 0xf) == 0xf {
                return Some(ExclusiveInfo {
                    is_store: ExclusiveKind::StoreRelease,
                    rn,
                    extra: 0,
                });
            }
            let width = match op2 {
                0x4 | 0xc => 1u64,
                0x5 | 0xd => 2u64,
                0xe => 4u64,
                _ => return None,
            };
            let rt = ((hw2 >> 12) & 0xf) as u64;
            let rd = (hw2 & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Store,
                rn,
                extra: width | (rn64 << 4) | (rt << 8) | (rd << 12),
            })
        }
        _ => None,
    }
}

pub(super) const fn is_vfp_thumb32(hw1: u16, hw2: u16) -> bool {
    let cp = (hw2 >> 8) & 0xf;
    if cp != 0xa && cp != 0xb {
        return false;
    }
    matches!(hw1 >> 8, 0xec..=0xef | 0xfc..=0xff)
}

pub(super) const fn is_vcmp_f(hw1: u16, hw2: u16) -> bool {
    let is_reg = (hw1 & 0xffbf) == 0xeeb4 && (hw2 & 0x0e50) == 0x0a40;
    let is_zero = (hw1 & 0xffbf) == 0xeeb5 && (hw2 & 0x0e7f) == 0x0a40;
    is_reg || is_zero
}

pub(super) const fn is_vcvt_f32_to_i32(hw1: u16, hw2: u16) -> bool {
    let std_cvt = (hw1 & 0xffbe) == 0xeebc && (hw2 & 0x0f50) == 0x0a40;
    let dir_cvt = (hw1 & 0xffbc) == 0xfebc && (hw2 & 0x0f50) == 0x0a40;
    std_cvt || dir_cvt
}
