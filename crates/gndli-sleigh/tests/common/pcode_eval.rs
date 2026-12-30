//! Shared concrete P-Code evaluator for `hot_isa` differential parity tests.

use std::collections::BTreeMap;

use gndli_core::{Address, Varnode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeOp};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Load(u16, u64, u32),
    Store(u16, u64, u32, u64),
    Branch(u16, u64),
    CBranch(u16, u64, u64),
    BranchInd(u64),
    Call(u16, u64),
    CallInd(u64),
    Return(u16, u64, u32),
    CallOther(String, Vec<u64>, u64),
    SpaceWrite(u16, u64, u32, u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalOutcome {
    pub regs: BTreeMap<u64, u8>,
    pub effects: Vec<Effect>,
}

const fn mask_size(v: u64, size: u32) -> u64 {
    if size >= 8 || size == 0 {
        v
    } else {
        v & ((1u64 << (size * 8)) - 1)
    }
}

fn sext(v: u64, size: u32) -> i128 {
    let bits = size.clamp(1, 8) * 8;
    let shift = 64 - bits;
    ((v << shift) as i64 >> shift) as i128
}

/// Deterministic mini concrete P-Code interpreter ignoring `unique` temps and verifying
/// every modified register byte, flag, memory load/store, and control-flow target.
pub fn eval_pcode_semantic(
    info: &IsaInfo,
    inst: &DecodedInst,
    seed: u64,
    is_rv: bool,
) -> EvalOutcome {
    let mut regs: BTreeMap<u64, u8> = BTreeMap::new();
    let mut uniq: BTreeMap<u64, u8> = BTreeMap::new();
    let mut effects = Vec::new();
    let zero_off = if is_rv {
        info.registers.varnode_by_name("zero").map(|v| v.offset)
    } else {
        info.registers.varnode_by_name("xzr").map(|v| v.offset)
    };
    let flag_offs: Vec<u64> = [
        "NG",
        "ZR",
        "CY",
        "OV",
        "CF",
        "PF",
        "AF",
        "ZF",
        "SF",
        "OF",
        "tmpNG",
        "tmpZR",
        "tmpCY",
        "tmpOV",
        "shift_carry",
        "TB",
    ]
    .iter()
    .filter_map(|n| info.registers.varnode_by_name(n).map(|v| v.offset))
    .collect();
    let synth = |tag: u64, off: u64| -> u8 {
        if tag == 1
            && let Some(zo) = zero_off
            && off >= zo
            && off < zo + 8
        {
            return 0;
        }
        let mut z = off
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(tag.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add(seed);
        z = (z ^ (z >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let b = (z ^ (z >> 27)) as u8;
        if tag == 1 && flag_offs.contains(&off) {
            b & 1
        } else {
            b
        }
    };
    let read_vn128 = |vn: Varnode, regs: &BTreeMap<u64, u8>, uniq: &BTreeMap<u64, u8>| -> u128 {
        if vn.space == info.const_space {
            return u128::from(mask_size(vn.offset, vn.size));
        }
        let mut acc = 0u128;
        for i in 0..u64::from(vn.size.min(16)) {
            let b = if vn.space == info.register_space {
                regs.get(&(vn.offset + i))
                    .copied()
                    .unwrap_or_else(|| synth(1, vn.offset + i))
            } else if vn.space == info.unique_space {
                uniq.get(&(vn.offset + i)).copied().unwrap_or(0)
            } else {
                synth(u64::from(vn.space.0) + 10, vn.offset + i)
            };
            acc |= u128::from(b) << (i * 8);
        }
        acc
    };
    let read_vn = |vn: Varnode, regs: &BTreeMap<u64, u8>, uniq: &BTreeMap<u64, u8>| -> u64 {
        read_vn128(vn, regs, uniq) as u64
    };
    let write_vn128 = |vn: Varnode,
                       val: u128,
                       regs: &mut BTreeMap<u64, u8>,
                       uniq: &mut BTreeMap<u64, u8>,
                       effects: &mut Vec<Effect>| {
        let map = if vn.space == info.register_space {
            regs
        } else if vn.space == info.unique_space {
            uniq
        } else {
            effects.push(Effect::SpaceWrite(
                vn.space.0,
                vn.offset,
                vn.size,
                mask_size(val as u64, vn.size),
            ));
            return;
        };
        for i in 0..u64::from(vn.size.min(16)) {
            let off = vn.offset + i;
            if vn.space == info.register_space
                && let Some(zo) = zero_off
                && off >= zo
                && off < zo + 8
            {
                continue;
            }
            let _prev = map.insert(off, ((val >> (i * 8)) & 0xff) as u8);
        }
    };
    let write_vn = |vn: Varnode,
                    val: u64,
                    regs: &mut BTreeMap<u64, u8>,
                    uniq: &mut BTreeMap<u64, u8>,
                    effects: &mut Vec<Effect>| {
        write_vn128(vn, u128::from(val), regs, uniq, effects);
    };

    let mut load_seq = 0u64;
    let mut ip = 0usize;
    let mut steps = 0usize;
    while ip < inst.ops.len() && steps < 256 {
        steps += 1;
        let op = &inst.ops[ip];
        ip += 1;
        match op.op {
            PcodeOp::Copy
            | PcodeOp::IntZExt
            | PcodeOp::IntSExt
            | PcodeOp::Int2Comp
            | PcodeOp::IntNegate
            | PcodeOp::PopCount
            | PcodeOp::LzCount
            | PcodeOp::BoolNegate => {
                if let Some(out) = op.output {
                    if out.size > 8
                        && matches!(op.op, PcodeOp::Copy | PcodeOp::IntZExt | PcodeOp::IntSExt)
                    {
                        let v = match op.op {
                            PcodeOp::IntSExt => sext(
                                mask_size(read_vn(op.inputs[0], &regs, &uniq), op.inputs[0].size),
                                op.inputs[0].size,
                            ) as u128,
                            _ => read_vn128(op.inputs[0], &regs, &uniq),
                        };
                        write_vn128(out, v, &mut regs, &mut uniq, &mut effects);
                    } else {
                        let a = mask_size(read_vn(op.inputs[0], &regs, &uniq), op.inputs[0].size);
                        let v = match op.op {
                            PcodeOp::Copy | PcodeOp::IntZExt => a,
                            PcodeOp::IntSExt => {
                                mask_size(sext(a, op.inputs[0].size) as u64, out.size)
                            }
                            PcodeOp::Int2Comp => mask_size(a.wrapping_neg(), out.size),
                            PcodeOp::IntNegate => mask_size(!a, out.size),
                            PcodeOp::PopCount => u64::from(a.count_ones()),
                            PcodeOp::LzCount => {
                                let bits = op.inputs[0].size.clamp(1, 8) * 8;
                                u64::from(a.leading_zeros().saturating_sub(64 - bits))
                            }
                            _ => u64::from((a & 1) == 0),
                        };
                        write_vn(out, v, &mut regs, &mut uniq, &mut effects);
                    }
                }
            }
            PcodeOp::SubPiece => {
                let a = read_vn128(op.inputs[0], &regs, &uniq);
                let sh = (read_vn(op.inputs[1], &regs, &uniq) * 8) as u32;
                let v = if sh >= 128 { 0 } else { a >> sh };
                if let Some(out) = op.output {
                    write_vn128(out, v, &mut regs, &mut uniq, &mut effects);
                }
            }
            PcodeOp::IntAdd
            | PcodeOp::IntSub
            | PcodeOp::IntMult
            | PcodeOp::IntDiv
            | PcodeOp::IntSDiv
            | PcodeOp::IntRem
            | PcodeOp::IntSRem
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntXor => {
                if let Some(out) = op.output {
                    if op.op == PcodeOp::IntMult && out.size > 8 {
                        let a = read_vn128(op.inputs[0], &regs, &uniq);
                        let b = read_vn128(op.inputs[1], &regs, &uniq);
                        write_vn128(out, a.wrapping_mul(b), &mut regs, &mut uniq, &mut effects);
                    } else {
                        let sz = op.inputs[0].size;
                        let a = mask_size(read_vn(op.inputs[0], &regs, &uniq), sz);
                        let b = mask_size(read_vn(op.inputs[1], &regs, &uniq), op.inputs[1].size);
                        let r = match op.op {
                            PcodeOp::IntAdd => a.wrapping_add(b),
                            PcodeOp::IntSub => a.wrapping_sub(b),
                            PcodeOp::IntMult => a.wrapping_mul(b),
                            PcodeOp::IntDiv => a.checked_div(b).unwrap_or(0),
                            PcodeOp::IntRem => a.checked_rem(b).unwrap_or(0),
                            PcodeOp::IntSDiv => {
                                let sa = sext(a, sz);
                                let sb = sext(b, op.inputs[1].size);
                                if sb == 0 {
                                    0
                                } else {
                                    sa.wrapping_div(sb) as u64
                                }
                            }
                            PcodeOp::IntSRem => {
                                let sa = sext(a, sz);
                                let sb = sext(b, op.inputs[1].size);
                                if sb == 0 {
                                    0
                                } else {
                                    sa.wrapping_rem(sb) as u64
                                }
                            }
                            PcodeOp::IntAnd => a & b,
                            PcodeOp::IntOr => a | b,
                            _ => a ^ b,
                        };
                        write_vn(
                            out,
                            mask_size(r, out.size),
                            &mut regs,
                            &mut uniq,
                            &mut effects,
                        );
                    }
                }
            }
            PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
                let a = mask_size(read_vn(op.inputs[0], &regs, &uniq), op.inputs[0].size);
                let b = read_vn(op.inputs[1], &regs, &uniq) as u32;
                if let Some(out) = op.output {
                    let v = if b >= out.size * 8 {
                        if op.op == PcodeOp::IntSRight && sext(a, op.inputs[0].size) < 0 {
                            mask_size(u64::MAX, out.size)
                        } else {
                            0
                        }
                    } else {
                        match op.op {
                            PcodeOp::IntLeft => mask_size(a.wrapping_shl(b), out.size),
                            PcodeOp::IntRight => mask_size(a.wrapping_shr(b), out.size),
                            _ => mask_size(
                                (sext(a, op.inputs[0].size) as i64).wrapping_shr(b) as u64,
                                out.size,
                            ),
                        }
                    };
                    write_vn(out, v, &mut regs, &mut uniq, &mut effects);
                }
            }
            PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntSLess
            | PcodeOp::IntSLessEqual => {
                let a = mask_size(read_vn(op.inputs[0], &regs, &uniq), op.inputs[0].size);
                let b = mask_size(read_vn(op.inputs[1], &regs, &uniq), op.inputs[1].size);
                let res = match op.op {
                    PcodeOp::IntEqual => a == b,
                    PcodeOp::IntNotEqual => a != b,
                    PcodeOp::IntLess => a < b,
                    PcodeOp::IntLessEqual => a <= b,
                    PcodeOp::IntSLess => sext(a, op.inputs[0].size) < sext(b, op.inputs[1].size),
                    _ => sext(a, op.inputs[0].size) <= sext(b, op.inputs[1].size),
                };
                if let Some(out) = op.output {
                    write_vn(out, u64::from(res), &mut regs, &mut uniq, &mut effects);
                }
            }
            PcodeOp::IntCarry => {
                let a = mask_size(read_vn(op.inputs[0], &regs, &uniq), op.inputs[0].size);
                let b = mask_size(read_vn(op.inputs[1], &regs, &uniq), op.inputs[1].size);
                let bits = op.inputs[0].size * 8;
                let carry = (u128::from(a) + u128::from(b)) >= (1u128 << bits);
                if let Some(out) = op.output {
                    write_vn(out, u64::from(carry), &mut regs, &mut uniq, &mut effects);
                }
            }
            PcodeOp::IntSCarry | PcodeOp::IntSBorrow => {
                let a = sext(read_vn(op.inputs[0], &regs, &uniq), op.inputs[0].size);
                let b = sext(read_vn(op.inputs[1], &regs, &uniq), op.inputs[1].size);
                let ov = if op.op == PcodeOp::IntSCarry {
                    let r = sext(a.wrapping_add(b) as u64, op.inputs[0].size);
                    (a < 0 && b < 0 && r >= 0) || (a >= 0 && b >= 0 && r < 0)
                } else {
                    let r = sext(a.wrapping_sub(b) as u64, op.inputs[0].size);
                    (a < 0 && b >= 0 && r >= 0) || (a >= 0 && b < 0 && r < 0)
                };
                if let Some(out) = op.output {
                    write_vn(out, u64::from(ov), &mut regs, &mut uniq, &mut effects);
                }
            }
            PcodeOp::BoolAnd | PcodeOp::BoolOr | PcodeOp::BoolXor => {
                let a = (read_vn(op.inputs[0], &regs, &uniq) & 1) != 0;
                let b = (read_vn(op.inputs[1], &regs, &uniq) & 1) != 0;
                let r = match op.op {
                    PcodeOp::BoolAnd => a && b,
                    PcodeOp::BoolOr => a || b,
                    _ => a ^ b,
                };
                if let Some(out) = op.output {
                    write_vn(out, u64::from(r), &mut regs, &mut uniq, &mut effects);
                }
            }
            PcodeOp::Load => {
                let sp = op.target_space.expect("load sp");
                let ptr = read_vn(op.inputs[1], &regs, &uniq);
                let out = op.output.expect("load out");
                effects.push(Effect::Load(sp.0, ptr, out.size));
                load_seq += 1;
                let mut val = 0u64;
                for i in 0..u64::from(out.size.min(8)) {
                    val |= u64::from(synth(100 + load_seq, ptr.wrapping_add(i))) << (i * 8);
                }
                write_vn(out, val, &mut regs, &mut uniq, &mut effects);
            }
            PcodeOp::Store => {
                let sp = op.target_space.expect("store sp");
                let ptr = read_vn(op.inputs[1], &regs, &uniq);
                let val = mask_size(read_vn(op.inputs[2], &regs, &uniq), op.inputs[2].size);
                effects.push(Effect::Store(sp.0, ptr, op.inputs[2].size, val));
            }
            PcodeOp::Branch => {
                let t = op.inputs[0];
                if t.space == info.const_space {
                    let delta = sext(t.offset, t.size) as i64;
                    ip = ((ip as i64 - 1) + delta) as usize;
                } else {
                    effects.push(Effect::Branch(t.space.0, t.offset));
                }
            }
            PcodeOp::CBranch => {
                let t = op.inputs[0];
                let c = (read_vn(op.inputs[1], &regs, &uniq) & 1) != 0;
                if t.space == info.const_space {
                    if c {
                        let delta = sext(t.offset, t.size) as i64;
                        ip = ((ip as i64 - 1) + delta) as usize;
                    }
                } else {
                    effects.push(Effect::CBranch(t.space.0, t.offset, u64::from(c)));
                }
            }
            PcodeOp::BranchInd => {
                effects.push(Effect::BranchInd(read_vn(op.inputs[0], &regs, &uniq)));
            }
            PcodeOp::Call => effects.push(Effect::Call(op.inputs[0].space.0, op.inputs[0].offset)),
            PcodeOp::CallInd => effects.push(Effect::CallInd(read_vn(op.inputs[0], &regs, &uniq))),
            PcodeOp::Return => {
                let t = op.inputs[0];
                effects.push(Effect::Return(t.space.0, read_vn(t, &regs, &uniq), t.size));
            }
            PcodeOp::CallOther => {
                let uid = op.user_op.expect("uid");
                let name = info.user_op_name(uid).unwrap_or("?").to_string();
                let args: Vec<u64> = op.inputs[1..]
                    .iter()
                    .map(|&vn| mask_size(read_vn(vn, &regs, &uniq), vn.size))
                    .collect();
                let ret_val = u64::from(synth(200, u64::from(uid.0))) | 0xdead_0000;
                effects.push(Effect::CallOther(name, args, ret_val));
                if let Some(out) = op.output {
                    write_vn(
                        out,
                        mask_size(ret_val, out.size),
                        &mut regs,
                        &mut uniq,
                        &mut effects,
                    );
                }
            }
            other => panic!("unexpected opcode {other:?}"),
        }
    }
    regs.retain(|&off, val| *val != synth(1, off));
    EvalOutcome { regs, effects }
}

pub struct ParityCheckOpts {
    pub check_display: bool,
    pub is_rv: bool,
}

pub fn assert_hot_matches_ref(
    label: &str,
    info: &IsaInfo,
    addr: Address,
    raw: &[u8],
    hot: &DecodedInst,
    reference: &DecodedInst,
    opts: ParityCheckOpts,
) {
    assert_eq!(hot.addr, reference.addr, "{label}: addr mismatch");
    assert_eq!(hot.len, reference.len, "{label} {raw:02x?}: len mismatch");
    assert_eq!(
        hot.delay_slot_bytes, reference.delay_slot_bytes,
        "{label} {raw:02x?}: delay_slot mismatch"
    );
    assert_eq!(
        hot.next_context, reference.next_context,
        "{label} {raw:02x?}: next_context mismatch"
    );
    assert_eq!(
        hot.context_commits, reference.context_commits,
        "{label} {raw:02x?}: context_commits mismatch"
    );
    if opts.check_display {
        assert_eq!(
            hot.mnemonic, reference.mnemonic,
            "{label} @ {addr} {raw:02x?}: mnem (hot=`{} {}` ref=`{} {}`)",
            hot.mnemonic, hot.operands_text, reference.mnemonic, reference.operands_text
        );
        assert_eq!(
            hot.operands_text, reference.operands_text,
            "{label} @ {addr} {raw:02x?}: operands (hot=`{} {}` ref=`{} {}`)",
            hot.mnemonic, hot.operands_text, reference.mnemonic, reference.operands_text
        );
    }
    for seed in [0u64, 0x1234_5678_9abc_def0, 0xffff_ffff_ffff_ffff] {
        assert_eq!(
            eval_pcode_semantic(info, hot, seed, opts.is_rv),
            eval_pcode_semantic(info, reference, seed, opts.is_rv),
            "{label} @ {addr} {raw:02x?} `{}` `{}` seed={seed:#x}\n  hot={:?}\n  ref={:?}",
            reference.mnemonic,
            reference.operands_text,
            hot.ops,
            reference.ops
        );
    }
}
