#![forbid(unsafe_code)]
//! Architectural x86/x86-64 AVX2 gathers (`vpgather*`/`vgather*`), SSE4.1 `mpsadbw`/`vmpsadbw`,
//! SSE4.2 `crc32` & `pcmp{e,i}str{i,m}` / `vpcmp{e,i}str{i,m}_avx`, `xsave`/`xrstor`, and legacy
//! SSE2/MMX (`pshufw`, `movdq2q`, `maskmovdqu`) `CALLOTHER` user-op evaluators.

use gndli_core::{Address, ArchId, Varnode};
use gndli_sleigh::{DecodedInst, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp};

use crate::error::EmuExit;
use crate::overlay_avx::{
    AvxOpIo, BITS_PER_BYTE, BYTE_BYTES, DWORD_BYTES, MSB_U8, QWORD_BYTES, WORD_BYTES,
    XMM_LANE_BYTES, arg_or_zero, enclosing_vec_varnode, ensure_xcr0, read_lane_u64,
    read_reg_u32_or_zero, set_opt_reg, ternary_imm_args, unary_src, vec_bank_layout, vec_reg_index,
    write_lane_u64,
};
use crate::overlay_handlers::{
    FXSAVE_AREA_BYTES, UserOpContext, UserOpOutcome, eval_fxrstor, eval_fxsave,
};
use crate::value::{MAX_VALUE_BYTES, Value, sign_extend_u64, validate_width};

/// Reversed CRC-32C (Castagnoli) polynomial used by SSE4.2 `CRC32`.
const CRC32C_POLY_REV: u32 = 0x82f6_3b78;

/// `PCMP*STR*` `imm8` bit 0: `0` = bytes (`16` lanes), `1` = words (`8` lanes).
const PCMPSTR_WORD_BIT: u8 = 0x01;
/// `PCMP*STR*` `imm8` bit 1: `0` = unsigned, `1` = signed.
const PCMPSTR_SIGNED_BIT: u8 = 0x02;
/// `PCMP*STR*` `imm8` shift for aggregation mode (`bits [3:2]`).
const PCMPSTR_AGG_SHIFT: u8 = 2;
/// `PCMP*STR*` `imm8` shift for polarity mode (`bits [5:4]`).
const PCMPSTR_POL_SHIFT: u8 = 4;
/// `PCMP*STR*` `imm8` 2-bit field mask.
const PCMPSTR_TWO_BIT_MASK: u8 = 0x03;
/// `PCMP*STR*` `imm8` bit 6: MSB index (`*STRI`) or unit mask (`*STRM`).
const PCMPSTR_OUT_SEL_BIT: u8 = 0x40;
/// `PCMP*STR*` aggregation modes.
const PCMPSTR_AGG_EQUAL_ANY: u8 = 0;
const PCMPSTR_AGG_RANGES: u8 = 1;
const PCMPSTR_AGG_EQUAL_EACH: u8 = 2;
/// `PCMP*STR*` polarity modes.
const PCMPSTR_POL_NEG: u8 = 1;
const PCMPSTR_POL_MASKED_NEG: u8 = 3;
/// Maximum `PCMP*STR*` lanes in 128-bit register (`16` bytes or `8` words).
const PCMPSTR_MAX_LANES: usize = XMM_LANE_BYTES;
/// Bit count of a `u16` result mask.
const U16_BITS: u32 = 16;

/// `MPSADBW` number of 4-byte SAD groups computed per 128-bit lane.
const MPSADBW_GROUPS: usize = 8;
/// `MPSADBW` window width in bytes.
const MPSADBW_WINDOW_BYTES: usize = 4;
/// `MPSADBW` per-lane offset control mask for `src2` (`bits [1:0]`).
const MPSADBW_SRC2_MASK: u8 = 0x03;
/// `MPSADBW` per-lane offset control mask for `src1` (`bit 2`).
const MPSADBW_SRC1_BIT: u8 = 0x04;
/// `MPSADBW` bit stride between 128-bit lanes in `imm8`.
const MPSADBW_LANE_SHIFT: usize = 3;

/// `PSHUFW` number of 16-bit words in an `MM` register.
const MMX_WORD_LANES: usize = QWORD_BYTES / WORD_BYTES;
/// 2-bit lane selector mask.
const TWO_BIT_MASK: u8 = 0x03;

/// `XSAVE` header size in bytes (offsets `512..576`).
const XSAVE_HEADER_BYTES: usize = 64;
/// `XSAVE` byte offset of `YMM_Hi128` region (`512 + 64 = 576`).
const XSAVE_YMM_HI_OFF: u64 = (FXSAVE_AREA_BYTES + XSAVE_HEADER_BYTES) as u64;
/// `XSAVE` feature bitmap mask covering x87 (`bit 0`) and SSE (`bit 1`).
const XSAVE_LEGACY_MASK: u64 = 0x3;
/// `XSAVE` feature bitmap bit for AVX `YMM_Hi128` (`bit 2`).
const XSAVE_YMM_BIT: u64 = 0x4;
/// Shift to place `EDX` in the upper 32 bits of the `XSAVE` `RFBM`.
const EDX_HIGH_SHIFT: u32 = 32;

/// Element-width descriptor for the 8 AVX2 gather userops.
#[derive(Clone, Copy)]
pub(crate) struct GatherSpec {
    pub(crate) name: &'static str,
    idx_bytes: usize,
    data_bytes: usize,
}

/// VSIB addressing inputs recovered from Ghidra 12.2's preceding P-Code ops.
#[derive(Clone, Copy)]
struct GatherVsib {
    base_disp_vn: Option<Varnode>,
    idx_vn: Varnode,
    scale: u64,
}

/// Lookup element widths for a Ghidra 12.2 AVX2 gather userop name.
#[inline]
pub(crate) fn gather_spec(name: &str) -> Option<GatherSpec> {
    match name {
        "vpgatherdd" | "vpgatherdd_avx2" => Some(GatherSpec {
            name: "vpgatherdd",
            idx_bytes: DWORD_BYTES,
            data_bytes: DWORD_BYTES,
        }),
        "vgatherdps" | "vgatherdps_avx2" => Some(GatherSpec {
            name: "vgatherdps",
            idx_bytes: DWORD_BYTES,
            data_bytes: DWORD_BYTES,
        }),
        "vpgatherdq" | "vpgatherdq_avx2" => Some(GatherSpec {
            name: "vpgatherdq",
            idx_bytes: DWORD_BYTES,
            data_bytes: QWORD_BYTES,
        }),
        "vgatherdpd" | "vgatherdpd_avx2" => Some(GatherSpec {
            name: "vgatherdpd",
            idx_bytes: DWORD_BYTES,
            data_bytes: QWORD_BYTES,
        }),
        "vpgatherqd" | "vpgatherqd_avx2" => Some(GatherSpec {
            name: "vpgatherqd",
            idx_bytes: QWORD_BYTES,
            data_bytes: DWORD_BYTES,
        }),
        "vgatherqps" | "vgatherqps_avx2" => Some(GatherSpec {
            name: "vgatherqps",
            idx_bytes: QWORD_BYTES,
            data_bytes: DWORD_BYTES,
        }),
        "vpgatherqq" | "vpgatherqq_avx2" => Some(GatherSpec {
            name: "vpgatherqq",
            idx_bytes: QWORD_BYTES,
            data_bytes: QWORD_BYTES,
        }),
        "vgatherqpd" | "vgatherqpd_avx2" => Some(GatherSpec {
            name: "vgatherqpd",
            idx_bytes: QWORD_BYTES,
            data_bytes: QWORD_BYTES,
        }),
        _ => None,
    }
}

/// Recover `(base_disp_vn, idx_vn, scale)` from the VSIB computation emitted by Ghidra 12.2
/// immediately before `CALLOTHER v{p}gather*(dst, mask)`.
fn parse_gather_vsib(isa: &IsaInfo, ops_before: &[PcodeInst]) -> Option<GatherVsib> {
    let mut mult_pos: Option<usize> = None;
    for (i, op) in ops_before.iter().enumerate().rev() {
        if op.op == PcodeOp::IntMult
            && op.inputs.len() >= 2
            && op.inputs[1].space == isa.const_space
            && matches!(op.inputs[1].offset, 1 | 2 | 4 | 8)
            && vec_reg_index(isa, op.inputs[0]).is_some()
        {
            mult_pos = Some(i);
            break;
        }
    }
    let m_idx = mult_pos?;
    let mult_op = &ops_before[m_idx];
    let idx_vn = mult_op.inputs[0];
    let scale = mult_op.inputs[1].offset;
    let scaled_vn = mult_op.output?;
    let mut base_disp_vn = None;
    for op in &ops_before[m_idx + 1..] {
        if op.op == PcodeOp::IntAdd && op.inputs.len() >= 2 {
            if op.inputs[1] == scaled_vn {
                base_disp_vn = Some(op.inputs[0]);
                break;
            }
            if op.inputs[0] == scaled_vn {
                base_disp_vn = Some(op.inputs[1]);
                break;
            }
        }
    }
    Some(GatherVsib {
        base_disp_vn,
        idx_vn,
        scale,
    })
}

/// Execute an AVX2 gather `CALLOTHER` directly inside `Emulator::exec_pcode_op` using the VSIB
/// address terms emitted earlier in `decoded.ops` (Ghidra 12.2 omits the VSIB operand from the
/// `CALLOTHER` argument list).
pub(crate) fn exec_avx_gather(
    spec: GatherSpec,
    inst: &PcodeInst,
    decoded: &DecodedInst,
    op_idx: usize,
    io: &mut dyn AvxOpIo,
) -> Result<(), EmuExit> {
    let name = spec.name;
    let Some(out_vn) = inst.output else {
        return Err(EmuExit::HostTrap(format!(
            "{}: `{name}` missing output varnode",
            io.addr()
        )));
    };
    if inst.inputs.len() < 3 {
        return Err(EmuExit::HostTrap(format!(
            "{}: `{name}` missing dst/mask operands",
            io.addr()
        )));
    }
    let dst_vn = inst.inputs[1];
    let mask_vn = inst.inputs[2];
    let isa = io.isa();
    let Some(vsib) = parse_gather_vsib(isa, &decoded.ops[..op_idx]) else {
        return Err(EmuExit::HostTrap(format!(
            "{}: `{name}` failed to recover VSIB address operands",
            io.addr()
        )));
    };
    if let (Some(di), Some(mi), Some(ii)) = (
        vec_reg_index(isa, dst_vn),
        vec_reg_index(isa, mask_vn),
        vec_reg_index(isa, vsib.idx_vn),
    ) && (di == mi || di == ii || mi == ii)
    {
        return Err(EmuExit::HostTrap(format!(
            "{}: `{name}` #UD overlapping dst/mask/index registers",
            io.addr()
        )));
    }
    let out_len = validate_width(out_vn.size as usize)
        .map_err(|e| EmuExit::HostTrap(format!("{}: {e}", io.addr())))?;
    let default_space = isa.default_space;
    let is_32bit = isa.arch == ArchId::X86;
    let full_mask_vn = enclosing_vec_varnode(isa, mask_vn);

    let dst_val = io.read_vn(dst_vn)?;
    let mask_val = io.read_vn(mask_vn)?;
    let idx_val = io.read_vn(vsib.idx_vn)?;
    let base_addr = match vsib.base_disp_vn {
        Some(vn) => io.read_vn(vn)?.as_u64(),
        None => 0,
    };

    let lanes = (idx_val.len() / spec.idx_bytes).min(dst_val.len() / spec.data_bytes);
    let dst_b = dst_val.as_le_bytes();
    let mask_b = mask_val.as_le_bytes();
    let idx_b = idx_val.as_le_bytes();
    // Unused upper lanes (e.g. `vpgatherqd`/`vgatherqps` 128-bit `[127:64]`) stay zeroed.
    let mut out = Value::zero(out_len);
    for lane in 0..lanes {
        let off = lane * spec.data_bytes;
        if off + spec.data_bytes > usize::from(out_len) {
            break;
        }
        let active = (mask_b.get(off + spec.data_bytes - 1).copied().unwrap_or(0) & MSB_U8) != 0;
        if active {
            let raw_idx = read_lane_u64(idx_b, lane * spec.idx_bytes, spec.idx_bytes);
            let signed_idx = sign_extend_u64(raw_idx, spec.idx_bytes as u32) as u64;
            let mut eff = base_addr.wrapping_add(signed_idx.wrapping_mul(vsib.scale));
            if is_32bit {
                eff &= u64::from(u32::MAX);
            }
            let mut buf = [0u8; QWORD_BYTES];
            io.read_mem(
                Address::new(default_space, eff),
                &mut buf[..spec.data_bytes],
                spec.data_bytes as u32,
            )?;
            out.as_le_bytes_mut()[off..off + spec.data_bytes]
                .copy_from_slice(&buf[..spec.data_bytes]);
        } else if off + spec.data_bytes <= dst_b.len() {
            out.as_le_bytes_mut()[off..off + spec.data_bytes]
                .copy_from_slice(&dst_b[off..off + spec.data_bytes]);
        }
    }

    io.write_vn(out_vn, &out)?;
    if let Some(full_mask) = full_mask_vn
        && let Ok(mask_len) = validate_width(full_mask.size as usize)
    {
        io.write_vn(full_mask, &Value::zero(mask_len))?;
    }
    io.record_arch(name);
    Ok(())
}

/// Dispatch SSE4.2 (`crc32`, `pcmp{e,i}str{i,m}`), `mpsadbw`, `xsave`/`xrstor`, and legacy
/// SSE2/MMX (`pshufw`, `movdq2q`, `maskmovdqu`) userops.
pub(crate) fn try_handle_avx_ext_userop(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    match name {
        "crc32" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let acc = arg_or_zero(args, 0, DWORD_BYTES as u8).as_u64() as u32;
            let src = arg_or_zero(args, 1, BYTE_BYTES as u8);
            let res = eval_crc32c(acc, src.as_le_bytes());
            Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                u64::from(res),
                out_len,
            )))))
        }
        "pcmpestri" | "vpcmpestri_avx" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pcmpstr(
                args, true, false, out_len, ctx,
            )))))
        }
        "pcmpestrm" | "vpcmpestrm_avx" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pcmpstr(
                args, true, true, out_len, ctx,
            )))))
        }
        "pcmpistri" | "vpcmpistri_avx" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pcmpstr(
                args, false, false, out_len, ctx,
            )))))
        }
        "pcmpistrm" | "vpcmpistrm_avx" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pcmpstr(
                args, false, true, out_len, ctx,
            )))))
        }
        "mpsadbw" | "vmpsadbw_avx" | "vmpsadbw_avx2" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(Some(UserOpOutcome::Continue(Some(eval_mpsadbw(
                args, out_len,
            )))))
        }
        "pshufw" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pshufw(
                args, out_len,
            )))))
        }
        "movdq2q" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let src = unary_src(args, QWORD_BYTES as u8);
            Ok(Some(UserOpOutcome::Continue(Some(src.zext(out_len)))))
        }
        "maskmovdqu" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let src = arg_or_zero(args, 0, out_len);
            Ok(Some(UserOpOutcome::Continue(Some(src.zext(out_len)))))
        }
        "xsave" | "xsave64" => eval_xsave(name, args, ctx).map(Some),
        "xrstor" | "xrstor64" => eval_xrstor(name, args, ctx).map(Some),
        _ => Ok(None),
    }
}

fn eval_crc32c(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= u32::from(byte);
        for _bit in 0..BITS_PER_BYTE {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY_REV;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

fn read_pcmpstr_elem(buf: &[u8], idx: usize, is_word: bool, is_signed: bool) -> i32 {
    if is_word {
        let raw = read_lane_u64(buf, idx * WORD_BYTES, WORD_BYTES) as u16;
        if is_signed {
            i32::from(raw as i16)
        } else {
            i32::from(raw)
        }
    } else {
        let raw = buf.get(idx).copied().unwrap_or(0);
        if is_signed {
            i32::from(raw as i8)
        } else {
            i32::from(raw)
        }
    }
}

fn implicit_str_len(elems: &[i32; PCMPSTR_MAX_LANES], lanes: usize) -> usize {
    for (i, &val) in elems.iter().enumerate().take(lanes) {
        if val == 0 {
            return i;
        }
    }
    lanes
}

fn explicit_str_len(val: Value, lanes: usize) -> usize {
    let signed = sign_extend_u64(val.as_u64(), val.len().min(QWORD_BYTES) as u32);
    signed.unsigned_abs().min(lanes as u64) as usize
}

fn eval_pcmpstr(
    args: &[Value],
    explicit: bool,
    return_mask: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Value {
    let s1 = arg_or_zero(args, 0, XMM_LANE_BYTES as u8);
    let s2 = arg_or_zero(args, 1, XMM_LANE_BYTES as u8);
    let imm = args.get(2).map_or(0, |v| v.as_u64() as u8);
    let is_word = (imm & PCMPSTR_WORD_BIT) != 0;
    let is_signed = (imm & PCMPSTR_SIGNED_BIT) != 0;
    let elem_bytes = if is_word { WORD_BYTES } else { BYTE_BYTES };
    let lanes = XMM_LANE_BYTES / elem_bytes;

    let mut a = [0i32; PCMPSTR_MAX_LANES];
    let mut b = [0i32; PCMPSTR_MAX_LANES];
    let s1b = s1.as_le_bytes();
    let s2b = s2.as_le_bytes();
    for i in 0..lanes {
        a[i] = read_pcmpstr_elem(s1b, i, is_word, is_signed);
        b[i] = read_pcmpstr_elem(s2b, i, is_word, is_signed);
    }
    let len1 = if explicit {
        explicit_str_len(arg_or_zero(args, 3, DWORD_BYTES as u8), lanes)
    } else {
        implicit_str_len(&a, lanes)
    };
    let len2 = if explicit {
        explicit_str_len(arg_or_zero(args, 4, DWORD_BYTES as u8), lanes)
    } else {
        implicit_str_len(&b, lanes)
    };

    let agg = (imm >> PCMPSTR_AGG_SHIFT) & PCMPSTR_TWO_BIT_MASK;
    let mut int_res1 = 0u16;
    for j in 0..lanes {
        let hit = match agg {
            PCMPSTR_AGG_EQUAL_ANY => j < len2 && a[..len1].contains(&b[j]),
            PCMPSTR_AGG_RANGES => {
                j < len2 && (0..(len1 / 2)).any(|k| b[j] >= a[k * 2] && b[j] <= a[k * 2 + 1])
            }
            PCMPSTR_AGG_EQUAL_EACH => {
                (j >= len1 && j >= len2) || (j < len1 && j < len2 && a[j] == b[j])
            }
            // Equal ordered (substring): compares valid prefix of `s1` against `s2[j..]`.
            _ => {
                let mut ok = true;
                for k in 0..(lanes - j) {
                    if k >= len1 {
                        break;
                    }
                    if j + k >= len2 || a[k] != b[j + k] {
                        ok = false;
                        break;
                    }
                }
                ok
            }
        };
        if hit {
            int_res1 |= 1u16 << j;
        }
    }

    let full_mask = if lanes >= U16_BITS as usize {
        u16::MAX
    } else {
        (1u16 << lanes) - 1
    };
    let pol = (imm >> PCMPSTR_POL_SHIFT) & PCMPSTR_TWO_BIT_MASK;
    let int_res2 = match pol {
        PCMPSTR_POL_NEG => (!int_res1) & full_mask,
        PCMPSTR_POL_MASKED_NEG => {
            let valid_mask = if len2 >= U16_BITS as usize {
                u16::MAX
            } else {
                (1u16 << len2) - 1
            };
            int_res1 ^ valid_mask
        }
        _ => int_res1,
    };

    set_opt_reg(ctx, "CF", u64::from(int_res2 != 0));
    set_opt_reg(ctx, "ZF", u64::from(len2 < lanes));
    set_opt_reg(ctx, "SF", u64::from(len1 < lanes));
    set_opt_reg(ctx, "OF", u64::from(int_res2 & 1));
    set_opt_reg(ctx, "AF", 0);
    set_opt_reg(ctx, "PF", 0);

    let out_sel = (imm & PCMPSTR_OUT_SEL_BIT) != 0;
    if return_mask {
        let mut out = Value::zero(out_len);
        if out_sel {
            let ob = out.as_le_bytes_mut();
            for j in 0..lanes {
                if (int_res2 & (1u16 << j)) != 0 {
                    write_lane_u64(ob, j * elem_bytes, elem_bytes, u64::MAX);
                }
            }
        } else {
            write_lane_u64(out.as_le_bytes_mut(), 0, WORD_BYTES, u64::from(int_res2));
        }
        out
    } else {
        let idx = if int_res2 == 0 {
            lanes as u64
        } else if out_sel {
            u64::from((U16_BITS - 1) - int_res2.leading_zeros())
        } else {
            u64::from(int_res2.trailing_zeros())
        };
        Value::from_u64(idx, out_len)
    }
}

fn eval_mpsadbw(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for chunk in 0..(total / XMM_LANE_BYTES) {
        let base = chunk * XMM_LANE_BYTES;
        let ctl = t.imm >> (chunk * MPSADBW_LANE_SHIFT);
        let blk2_off = usize::from(ctl & MPSADBW_SRC2_MASK) * MPSADBW_WINDOW_BYTES;
        let blk1_off = usize::from((ctl & MPSADBW_SRC1_BIT) != 0) * MPSADBW_WINDOW_BYTES;
        for i in 0..MPSADBW_GROUPS {
            let mut sum = 0u16;
            for k in 0..MPSADBW_WINDOW_BYTES {
                let a = lb.get(base + blk1_off + i + k).copied().unwrap_or(0);
                let b = rb.get(base + blk2_off + k).copied().unwrap_or(0);
                sum += u16::from(a.abs_diff(b));
            }
            write_lane_u64(ob, base + i * WORD_BYTES, WORD_BYTES, u64::from(sum));
        }
    }
    out
}

fn eval_pshufw(args: &[Value], out_len: u8) -> Value {
    let src = if args.len() >= 3 {
        args[1]
    } else {
        arg_or_zero(args, 0, QWORD_BYTES as u8)
    };
    let imm = if args.len() >= 3 {
        args[2].as_u64() as u8
    } else {
        args.get(1).map_or(0, |v| v.as_u64() as u8)
    };
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..MMX_WORD_LANES {
        let sel = usize::from((imm >> (i * WORD_BYTES)) & TWO_BIT_MASK);
        let word = read_lane_u64(sb, sel * WORD_BYTES, WORD_BYTES);
        write_lane_u64(ob, i * WORD_BYTES, WORD_BYTES, word);
    }
    out
}

fn xsave_rfbm(ctx: &mut UserOpContext<'_>) -> u64 {
    let eax = u64::from(read_reg_u32_or_zero(ctx, "EAX"));
    let edx = u64::from(read_reg_u32_or_zero(ctx, "EDX"));
    let mask = (edx << EDX_HIGH_SHIFT) | eax;
    mask & ensure_xcr0(ctx)
}

fn eval_xsave(
    name: &str,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let Some(arg0) = args.first() else {
        return Err(EmuExit::HostTrap(format!(
            "{name} at {} missing destination pointer argument",
            ctx.addr
        )));
    };
    let addr = arg0.as_u64();
    let rfbm = xsave_rfbm(ctx);
    let saved_legacy = (rfbm & XSAVE_LEGACY_MASK) != 0;
    if saved_legacy {
        let _saved = eval_fxsave(name, args, ctx)?;
    }
    let sp = ctx.isa.default_space;
    let mut header = [0u8; XSAVE_HEADER_BYTES];
    header[..QWORD_BYTES].copy_from_slice(&rfbm.to_le_bytes());
    ctx.mmu
        .write_bytes(
            Address::new(sp, addr.wrapping_add(FXSAVE_AREA_BYTES as u64)),
            &header,
        )
        .map_err(|f| f.into_emu_exit())?;
    if (rfbm & XSAVE_YMM_BIT) != 0
        && let Some(layout) = vec_bank_layout(ctx.isa)
    {
        for idx in 0..layout.reg_count {
            let hi_vn = Varnode {
                space: ctx.isa.register_space,
                offset: layout.base_offset + idx * layout.stride + XMM_LANE_BYTES as u64,
                size: XMM_LANE_BYTES as u32,
            };
            let val = match ctx.cpu.read_varnode(hi_vn) {
                Ok(v) => v,
                Err(_missing) => Value::zero(XMM_LANE_BYTES as u8),
            };
            let off = XSAVE_YMM_HI_OFF + idx * XMM_LANE_BYTES as u64;
            ctx.mmu
                .write_bytes(Address::new(sp, addr.wrapping_add(off)), val.as_le_bytes())
                .map_err(|f| f.into_emu_exit())?;
        }
    }
    if !saved_legacy {
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    }
    Ok(UserOpOutcome::Continue(None))
}

fn eval_xrstor(
    name: &str,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let Some(arg0) = args.first() else {
        return Err(EmuExit::HostTrap(format!(
            "{name} at {} missing source pointer argument",
            ctx.addr
        )));
    };
    let addr = arg0.as_u64();
    let rfbm = xsave_rfbm(ctx);
    let sp = ctx.isa.default_space;
    let mut bv_bytes = [0u8; QWORD_BYTES];
    ctx.mmu
        .read_bytes(
            Address::new(sp, addr.wrapping_add(FXSAVE_AREA_BYTES as u64)),
            &mut bv_bytes,
        )
        .map_err(|f| f.into_emu_exit())?;
    let xstate_bv = u64::from_le_bytes(bv_bytes);
    let saved_legacy = (rfbm & XSAVE_LEGACY_MASK) != 0;
    if saved_legacy {
        let _restored = eval_fxrstor(name, args, ctx)?;
    }
    if (rfbm & XSAVE_YMM_BIT) != 0
        && let Some(layout) = vec_bank_layout(ctx.isa)
    {
        let restore_ymm = (xstate_bv & XSAVE_YMM_BIT) != 0;
        for idx in 0..layout.reg_count {
            let mut val = Value::zero(XMM_LANE_BYTES as u8);
            if restore_ymm {
                let off = XSAVE_YMM_HI_OFF + idx * XMM_LANE_BYTES as u64;
                ctx.mmu
                    .read_bytes(
                        Address::new(sp, addr.wrapping_add(off)),
                        val.as_le_bytes_mut(),
                    )
                    .map_err(|f| f.into_emu_exit())?;
            }
            let hi_vn = Varnode {
                space: ctx.isa.register_space,
                offset: layout.base_offset + idx * layout.stride + XMM_LANE_BYTES as u64,
                size: XMM_LANE_BYTES as u32,
            };
            let _updated = ctx.cpu.write_varnode(hi_vn, &val);
        }
    }
    if !saved_legacy {
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    }
    Ok(UserOpOutcome::Continue(None))
}
