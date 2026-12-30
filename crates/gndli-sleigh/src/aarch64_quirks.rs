//! Clean-room `aarch64` (A64) post-decode architectural quirk fixes for upstream Ghidra SLEIGH
//! specs (`AARCH64base.sinc` / `AARCH64.sla`):
//! - Patch 64-bit `STLXP Ws, Xt1, Xt2, [Xn]` where Ghidra 12.2 `AARCH64base.sinc:5726` emits
//!   `*(addrReg + 4) = Rt2_GPR64` instead of `addrReg + 8`.
//! - Enforce ARMv8/v9 architectural rule (C1.2.4): every write to a 32-bit general-purpose
//!   register `W0..W30` must zero-extend bits `[63:32]` of the enclosing 64-bit `X0..X30`.
//!   Ghidra's `AARCH64.sla` omits the 64-bit zero-extension on several ARMv8.1/v8.3/v8.4
//!   instructions (`ldaprb`/`ldaprh`/`ldapr`, `ldapurb`/`ldapurh`/`ldapur`, 32-bit LSE
//!   `ldumax`/`ldsmax`/`ldumin`/`ldsmin`/`cas*`, etc.), leaving stale upper-32 bits in `Xn`.

use gndli_core::{AddressSpaceId, Varnode};

use crate::isa::IsaInfo;
use crate::model::{PcodeInst, PcodeOp};

const A64_X_NAMES: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];

const A64_W_NAMES: [&str; 31] = [
    "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11", "w12", "w13", "w14",
    "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27",
    "w28", "w29", "w30",
];

/// Cached `X0..X30` / `W0..W30` register table for `O(1)` AArch64 32-bit write detection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Aarch64GprTable {
    reg_space: AddressSpaceId,
    x_offsets: [u64; 31],
    contiguous_base: Option<u64>,
}

impl Aarch64GprTable {
    /// Build the lookup table if the ISA exposes standard 64-bit `x0..x30` with matching low
    /// 32-bit `w0..w30` aliases at the same offsets.
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let reg_space = info.register_space;
        let mut x_offsets = [0u64; 31];
        for i in 0..31 {
            let x = info.registers.varnode_by_name(A64_X_NAMES[i])?;
            let w = info.registers.varnode_by_name(A64_W_NAMES[i])?;
            if x.space != reg_space || w.space != reg_space || x.size != 8 || w.size != 4 {
                return None;
            }
            if x.offset != w.offset {
                return None;
            }
            x_offsets[i] = x.offset;
        }
        let base = x_offsets[0];
        let contiguous = x_offsets
            .iter()
            .enumerate()
            .all(|(i, &off)| off == base.wrapping_add((i as u64) * 8));
        Some(Self {
            reg_space,
            x_offsets,
            contiguous_base: contiguous.then_some(base),
        })
    }

    /// If `vn` is a 4-byte `w0..w30` varnode, return `(reg_index, enclosing_x_varnode)`.
    #[inline]
    fn match_wreg(&self, vn: Varnode) -> Option<(usize, Varnode)> {
        if vn.space != self.reg_space || vn.size != 4 {
            return None;
        }
        let idx = if let Some(base) = self.contiguous_base {
            let rel = vn.offset.checked_sub(base)?;
            if rel >= 31 * 8 || (rel & 7) != 0 {
                return None;
            }
            (rel >> 3) as usize
        } else {
            self.x_offsets.iter().position(|&off| off == vn.offset)?
        };
        Some((
            idx,
            Varnode {
                space: self.reg_space,
                offset: self.x_offsets[idx],
                size: 8,
            },
        ))
    }

    /// Returns `true` if `vn` writes the upper 32 bits of `x[idx]` (either full 8-byte `x[idx]`
    /// or its upper half at `x[idx].offset + 4`).
    #[inline]
    fn writes_upper_x(&self, vn: Varnode, idx: usize) -> bool {
        if vn.space != self.reg_space {
            return false;
        }
        let x_off = self.x_offsets[idx];
        let hi_start = x_off.saturating_add(4);
        let hi_end = x_off.saturating_add(8);
        let vn_end = vn.offset.saturating_add(u64::from(vn.size));
        vn.offset < hi_end && vn_end > hi_start
    }
}

/// Apply all clean-room AArch64 post-decode quirk fixes to `ops`.
pub(crate) fn patch_aarch64_post_decode(
    ops: &mut Vec<PcodeInst>,
    info: &IsaInfo,
    gprs: Option<&Aarch64GprTable>,
    slice: &[u8],
) {
    if slice.len() >= 4 {
        let word = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
        patch_stlxp_second_store_offset(ops, info.const_space, word);
    }
    if let Some(table) = gprs {
        patch_a64_wreg_zero_extend(ops, info.const_space, table);
    }
}

/// Upstream Ghidra 12.2 `AARCH64base.sinc:5726` emits `*(addrReg + 4) = Rt2_GPR64` for 64-bit
/// `STLXP Ws, Xt1, Xt2, [Xn]` instead of `addrReg + 8`.
fn patch_stlxp_second_store_offset(ops: &mut [PcodeInst], const_sp: AddressSpaceId, word: u32) {
    if (word & 0xffe0_8000) != 0xc820_8000 {
        return;
    }
    let mut add_idx_by_out: Vec<(Varnode, usize)> = Vec::new();
    for (i, inst) in ops.iter().enumerate() {
        if inst.op == PcodeOp::IntAdd
            && let Some(out) = inst.output
            && let Some(c) = inst.inputs.get(1)
            && c.space == const_sp
            && c.offset == 4
        {
            add_idx_by_out.push((out, i));
        }
    }
    let mut patch_indices = Vec::new();
    for inst in ops.iter() {
        if inst.op == PcodeOp::Store
            && inst.inputs.get(2).is_some_and(|v| v.size == 8)
            && let Some(&ptr_vn) = inst.inputs.get(1)
        {
            for &(out, idx) in &add_idx_by_out {
                if out == ptr_vn {
                    patch_indices.push(idx);
                }
            }
        }
    }
    for idx in patch_indices {
        if let Some(c) = ops[idx].inputs.get_mut(1) {
            c.offset = 8;
        }
    }
}

fn patch_a64_wreg_zero_extend(
    ops: &mut Vec<PcodeInst>,
    const_sp: AddressSpaceId,
    gprs: &Aarch64GprTable,
) {
    let mut has_w_write = false;
    for inst in ops.iter() {
        if let Some(out) = inst.output
            && gprs.match_wreg(out).is_some()
        {
            has_w_write = true;
            break;
        }
    }
    if !has_w_write {
        return;
    }

    let mut i = 0usize;
    while i < ops.len() {
        let Some(out) = ops[i].output else {
            i += 1;
            continue;
        };
        let Some((reg_idx, x_vn)) = gprs.match_wreg(out) else {
            i += 1;
            continue;
        };
        // Skip if any later op in this instruction already updates the upper 32 bits of `x[reg_idx]`.
        let upper_written_later = ops[i + 1..].iter().any(|later| {
            later
                .output
                .is_some_and(|o| gprs.writes_upper_x(o, reg_idx))
        });
        if upper_written_later {
            i += 1;
            continue;
        }
        // In-place upgrade for `Copy(wN, v4)` / `IntZExt(wN, v)` -> `IntZExt(xN, v)` preserves
        // op count and every relative branch target.
        if matches!(ops[i].op, PcodeOp::Copy | PcodeOp::IntZExt) {
            ops[i].op = PcodeOp::IntZExt;
            ops[i].output = Some(x_vn);
            i += 1;
            continue;
        }
        // Otherwise insert `xN = IntZExt(wN)` right after `i` and adjust any relative P-code
        // branches that span across the insertion point.
        let insert_at = i + 1;
        adjust_relative_branches_for_insert(ops, const_sp, insert_at);
        ops.insert(
            insert_at,
            PcodeInst {
                op: PcodeOp::IntZExt,
                output: Some(x_vn),
                inputs: vec![out],
                target_space: None,
                user_op: None,
            },
        );
        i = insert_at + 1;
    }
}

fn adjust_relative_branches_for_insert(
    ops: &mut [PcodeInst],
    const_sp: AddressSpaceId,
    insert_at: usize,
) {
    let ins = insert_at as i64;
    for (idx, inst) in ops.iter_mut().enumerate() {
        if !matches!(inst.op, PcodeOp::Branch | PcodeOp::CBranch) {
            continue;
        }
        let Some(target) = inst.inputs.first_mut() else {
            continue;
        };
        if target.space != const_sp {
            continue;
        }
        let cur = idx as i64;
        let rel = sext_const(target.offset, target.size);
        let dest = cur + rel;
        let new_rel = if cur < ins && dest >= ins {
            rel + 1
        } else if cur >= ins && dest < ins {
            rel - 1
        } else {
            rel
        };
        if new_rel != rel {
            target.offset = mask_const(new_rel, target.size);
        }
    }
}

fn sext_const(val: u64, size: u32) -> i64 {
    let bits = (size.min(8)) * 8;
    if bits == 64 {
        val as i64
    } else {
        let shift = 64 - bits;
        ((val << shift) as i64) >> shift
    }
}

fn mask_const(val: i64, size: u32) -> u64 {
    let bits = (size.min(8)) * 8;
    if bits == 64 {
        val as u64
    } else {
        (val as u64) & ((1u64 << bits) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{RegisterDef, RegisterMap};

    const REG: AddressSpaceId = AddressSpaceId(4);
    const CONST: AddressSpaceId = AddressSpaceId(3);
    const UNIQ: AddressSpaceId = AddressSpaceId(2);

    fn make_gpr_table() -> Aarch64GprTable {
        let mut defs = Vec::with_capacity(62);
        for i in 0..31u64 {
            let off = 0x4000 + i * 8;
            defs.push(RegisterDef {
                name: A64_X_NAMES[i as usize].to_owned(),
                offset: off,
                size: 8,
            });
            defs.push(RegisterDef {
                name: A64_W_NAMES[i as usize].to_owned(),
                offset: off,
                size: 4,
            });
        }
        let info = IsaInfo {
            language_id: "test-a64".to_owned(),
            arch: gndli_core::ArchId::Aarch64,
            endian: gndli_core::Endianness::Little,
            addr_bits: 64,
            spaces: Vec::new(),
            default_space: AddressSpaceId(0),
            const_space: CONST,
            register_space: REG,
            unique_space: UNIQ,
            registers: RegisterMap::new(REG, defs),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: None,
            stack_pointer: None,
            default_context: Default::default(),
            noflow_mask: Default::default(),
            max_inst_len: 4,
            unique_base: 0x1000,
            unique_mask: 0,
        };
        Aarch64GprTable::build(&info).expect("a64 gpr table")
    }

    #[test]
    fn upgrades_copy_and_zext_to_wreg_in_place() {
        let gprs = make_gpr_table();
        let w9 = Varnode {
            space: REG,
            offset: 0x4000 + 9 * 8,
            size: 4,
        };
        let x9 = Varnode {
            space: REG,
            offset: 0x4000 + 9 * 8,
            size: 8,
        };
        let tmp = Varnode {
            space: UNIQ,
            offset: 0x100,
            size: 4,
        };
        let mut ops = vec![PcodeInst {
            op: PcodeOp::Copy,
            output: Some(w9),
            inputs: vec![tmp],
            target_space: None,
            user_op: None,
        }];
        patch_a64_wreg_zero_extend(&mut ops, CONST, &gprs);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].op, PcodeOp::IntZExt);
        assert_eq!(ops[0].output, Some(x9));
    }

    #[test]
    fn skips_when_upper_x_already_written_and_adjusts_branches_on_insert() {
        let gprs = make_gpr_table();
        let w1 = Varnode {
            space: REG,
            offset: 0x4000 + 8,
            size: 4,
        };
        let x1 = Varnode {
            space: REG,
            offset: 0x4000 + 8,
            size: 8,
        };
        let cond = Varnode {
            space: UNIQ,
            offset: 0x200,
            size: 1,
        };
        // CBranch at 0 jumps +2 (to op 2); op 1 writes w1 via IntAdd -> insert IntZExt at 2,
        // shifting CBranch offset to +3 so it still targets the original op 2 (now at index 3).
        let mut ops = vec![
            PcodeInst {
                op: PcodeOp::CBranch,
                output: None,
                inputs: vec![
                    Varnode {
                        space: CONST,
                        offset: 2,
                        size: 4,
                    },
                    cond,
                ],
                target_space: None,
                user_op: None,
            },
            PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(w1),
                inputs: vec![w1, w1],
                target_space: None,
                user_op: None,
            },
            PcodeInst {
                op: PcodeOp::Copy,
                output: Some(cond),
                inputs: vec![cond],
                target_space: None,
                user_op: None,
            },
        ];
        patch_a64_wreg_zero_extend(&mut ops, CONST, &gprs);
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[0].inputs[0].offset, 3);
        assert_eq!(ops[2].op, PcodeOp::IntZExt);
        assert_eq!(ops[2].output, Some(x1));
        assert_eq!(ops[2].inputs, vec![w1]);

        // If `x1` is already written afterwards, no extra op or upgrade is emitted.
        let mut already = vec![
            PcodeInst {
                op: PcodeOp::Copy,
                output: Some(w1),
                inputs: vec![w1],
                target_space: None,
                user_op: None,
            },
            PcodeInst {
                op: PcodeOp::IntZExt,
                output: Some(x1),
                inputs: vec![w1],
                target_space: None,
                user_op: None,
            },
        ];
        patch_a64_wreg_zero_extend(&mut already, CONST, &gprs);
        assert_eq!(already.len(), 2);
        assert_eq!(already[0].op, PcodeOp::Copy);
        assert_eq!(already[0].output, Some(w1));
    }
}
