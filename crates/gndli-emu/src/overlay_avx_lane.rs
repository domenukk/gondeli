#![forbid(unsafe_code)]
//! Unpack, shuffle, align, blend, pack, extend, permute, broadcast, insert/extract, move, masked
//! load, and F16C conversion evaluators for [`crate::overlay_avx`].

use rustc_apfloat::ieee::{Half, Single};
use rustc_apfloat::{Float, FloatConvert, Round};

use crate::overlay_avx::{
    BYTE_BYTES, DWORD_BYTES, MSB_U8, MXCSR_RC_MASK, MXCSR_RC_SHIFT, QWORD_BYTES, WORD_BYTES,
    XMM_LANE_BYTES, arg_or_zero, binary_args, read_lane_u64, read_reg_u32_or_zero,
    ternary_imm_args, ternary_vec_args, unary_src, write_lane_u64,
};
use crate::overlay_handlers::UserOpContext;
use crate::state::RoundingMode;
use crate::value::{MAX_VALUE_BYTES, Value, sign_extend_u64};

const PSHUFB_INDEX_MASK: u8 = 0x0f;
const PERM2_ZERO_LO_BIT: u8 = 0x08;
const PERM2_ZERO_HI_BIT: u8 = 0x80;
const F16C_USE_MXCSR_RC_BIT: u8 = 0x04;

pub(crate) fn eval_unpck_inlane(args: &[Value], elem: usize, high: bool, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let mut out = Value::zero(out_len);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    let lane_count = (total / XMM_LANE_BYTES).max(1);
    let lane_bytes = total.min(XMM_LANE_BYTES);
    let half = lane_bytes / 2;
    let src_bias = if high { half } else { 0 };
    for lane in 0..lane_count {
        let base = lane * XMM_LANE_BYTES;
        if base + lane_bytes > total {
            break;
        }
        for i in 0..(half / elem) {
            let s = base + src_bias + i * elem;
            let d0 = base + i * 2 * elem;
            copy_elem(ob, d0, lb, s, elem);
            copy_elem(ob, d0 + elem, rb, s, elem);
        }
    }
    out
}

pub(crate) fn eval_pshufb_inlane(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = pair.lhs.as_le_bytes();
    let cb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        for i in 0..XMM_LANE_BYTES {
            let ctl = cb.get(base + i).copied().unwrap_or(0);
            ob[base + i] = if (ctl & MSB_U8) != 0 {
                0
            } else {
                sb.get(base + usize::from(ctl & PSHUFB_INDEX_MASK))
                    .copied()
                    .unwrap_or(0)
            };
        }
    }
    out
}

pub(crate) fn eval_pshufd_inlane(args: &[Value], out_len: u8) -> Value {
    let src = arg_or_zero(args, 0, out_len);
    let imm = args.get(1).map_or(0, |v| v.as_u64() as u8);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        for i in 0..4usize {
            let sel = usize::from((imm >> (i * 2)) & 0x3);
            copy_elem(
                ob,
                base + i * DWORD_BYTES,
                sb,
                base + sel * DWORD_BYTES,
                DWORD_BYTES,
            );
        }
    }
    out
}

pub(crate) fn eval_pshuf_words_inlane(args: &[Value], high: bool, out_len: u8) -> Value {
    let src = arg_or_zero(args, 0, out_len);
    let imm = args.get(1).map_or(0, |v| v.as_u64() as u8);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = src.as_le_bytes();
    let mut out = src.zext(out_len);
    let ob = out.as_le_bytes_mut();
    let bias = if high { QWORD_BYTES } else { 0 };
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES + bias;
        for i in 0..4usize {
            let sel = usize::from((imm >> (i * 2)) & 0x3);
            copy_elem(
                ob,
                base + i * WORD_BYTES,
                sb,
                base + sel * WORD_BYTES,
                WORD_BYTES,
            );
        }
    }
    out
}

pub(crate) fn eval_vshufps(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        for i in 0..4usize {
            let sel = usize::from((t.imm >> (i * 2)) & 0x3);
            let src = if i < 2 { lb } else { rb };
            copy_elem(
                ob,
                base + i * DWORD_BYTES,
                src,
                base + sel * DWORD_BYTES,
                DWORD_BYTES,
            );
        }
    }
    out
}

pub(crate) fn eval_vshufpd(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        let sel0 = usize::from((t.imm >> (lane * 2)) & 0x1);
        let sel1 = usize::from((t.imm >> (lane * 2 + 1)) & 0x1);
        copy_elem(ob, base, lb, base + sel0 * QWORD_BYTES, QWORD_BYTES);
        copy_elem(
            ob,
            base + QWORD_BYTES,
            rb,
            base + sel1 * QWORD_BYTES,
            QWORD_BYTES,
        );
    }
    out
}

pub(crate) fn eval_palignr_inlane(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let shift = usize::from(t.imm);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lane_bytes = total.min(XMM_LANE_BYTES);
    let lane_count = (total / XMM_LANE_BYTES).max(1);
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..lane_count {
        let base = lane * XMM_LANE_BYTES;
        if base + lane_bytes > total {
            break;
        }
        let mut concat = [0u8; XMM_LANE_BYTES * 2];
        for i in 0..lane_bytes {
            concat[i] = rb.get(base + i).copied().unwrap_or(0);
            concat[lane_bytes + i] = lb.get(base + i).copied().unwrap_or(0);
        }
        for i in 0..lane_bytes {
            if shift + i < lane_bytes * 2 {
                ob[base + i] = concat[shift + i];
            }
        }
    }
    out
}

pub(crate) fn eval_blend_imm(
    args: &[Value],
    elem: usize,
    repeat_per_xmm: bool,
    out_len: u8,
) -> Value {
    let t = ternary_imm_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let per_xmm = XMM_LANE_BYTES / elem;
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let bit_idx = if repeat_per_xmm { i % per_xmm } else { i };
        let src = if bit_idx < 8 && ((t.imm >> bit_idx) & 1) != 0 {
            rb
        } else {
            lb
        };
        copy_elem(ob, i * elem, src, i * elem, elem);
    }
    out
}

pub(crate) fn eval_blend_var(args: &[Value], elem: usize, out_len: u8) -> Value {
    let t = ternary_vec_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let s1 = t.src1.as_le_bytes();
    let s2 = t.src2.as_le_bytes();
    let mb = t.mask.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let off = i * elem;
        let src = if (mb.get(off + elem - 1).copied().unwrap_or(0) & MSB_U8) != 0 {
            s2
        } else {
            s1
        };
        copy_elem(ob, off, src, off, elem);
    }
    out
}

pub(crate) fn eval_pack_inlane(
    args: &[Value],
    in_elem: usize,
    signed_out: bool,
    out_len: u8,
) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let out_elem = in_elem / 2;
    let lane_bytes = total.min(XMM_LANE_BYTES);
    let lane_count = (total / XMM_LANE_BYTES).max(1);
    let half_elems = lane_bytes / in_elem;
    let sz = in_elem as u32;
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..lane_count {
        let base = lane * XMM_LANE_BYTES;
        if base + lane_bytes > total {
            break;
        }
        for i in 0..half_elems {
            let va = sign_extend_u64(read_lane_u64(lb, base + i * in_elem, in_elem), sz);
            let vb = sign_extend_u64(read_lane_u64(rb, base + i * in_elem, in_elem), sz);
            write_lane_u64(
                ob,
                base + i * out_elem,
                out_elem,
                sat_pack(va, out_elem, signed_out),
            );
            write_lane_u64(
                ob,
                base + (half_elems + i) * out_elem,
                out_elem,
                sat_pack(vb, out_elem, signed_out),
            );
        }
    }
    out
}

fn sat_pack(val: i64, out_elem: usize, signed_out: bool) -> u64 {
    if out_elem == BYTE_BYTES {
        if signed_out {
            val.clamp(i64::from(i8::MIN), i64::from(i8::MAX)) as i8 as u8 as u64
        } else {
            val.clamp(0, i64::from(u8::MAX)) as u64
        }
    } else if signed_out {
        val.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16 as u16 as u64
    } else {
        val.clamp(0, i64::from(u16::MAX)) as u64
    }
}

pub(crate) fn eval_pmovext(
    args: &[Value],
    src_elem: usize,
    dst_elem: usize,
    signed: bool,
    out_len: u8,
) -> Value {
    let src = unary_src(args, XMM_LANE_BYTES as u8);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sz = src_elem as u32;
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / dst_elem) {
        let raw = read_lane_u64(sb, i * src_elem, src_elem);
        let ext = if signed {
            sign_extend_u64(raw, sz) as u64
        } else {
            raw
        };
        write_lane_u64(ob, i * dst_elem, dst_elem, ext);
    }
    out
}

fn copy_xmm_sel(dst: &mut [u8], lb: &[u8], rb: &[u8], sel: u8, zero: bool) {
    if zero {
        dst.fill(0);
        return;
    }
    let src = if (sel & 0x2) == 0 { lb } else { rb };
    let off = if (sel & 0x1) == 0 { 0 } else { XMM_LANE_BYTES };
    copy_elem(dst, 0, src, off, XMM_LANE_BYTES);
}

pub(crate) fn eval_vperm2x128(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    if total >= XMM_LANE_BYTES {
        copy_xmm_sel(
            &mut ob[..XMM_LANE_BYTES],
            lb,
            rb,
            t.imm & 0x3,
            (t.imm & PERM2_ZERO_LO_BIT) != 0,
        );
    }
    if total >= XMM_LANE_BYTES * 2 {
        copy_xmm_sel(
            &mut ob[XMM_LANE_BYTES..XMM_LANE_BYTES * 2],
            lb,
            rb,
            (t.imm >> 4) & 0x3,
            (t.imm & PERM2_ZERO_HI_BIT) != 0,
        );
    }
    out
}

pub(crate) fn eval_vpermd(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lanes = total / DWORD_BYTES;
    let idx_mask = lanes.saturating_sub(1);
    let ib = pair.lhs.as_le_bytes();
    let sb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let sel = (read_lane_u64(ib, i * DWORD_BYTES, DWORD_BYTES) as usize) & idx_mask;
        copy_elem(ob, i * DWORD_BYTES, sb, sel * DWORD_BYTES, DWORD_BYTES);
    }
    out
}

pub(crate) fn eval_vpermq(args: &[Value], out_len: u8) -> Value {
    let src = arg_or_zero(args, 0, out_len);
    let imm = args.get(1).map_or(0, |v| v.as_u64() as u8);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / QWORD_BYTES).min(4) {
        let sel = usize::from((imm >> (i * 2)) & 0x3);
        copy_elem(ob, i * QWORD_BYTES, sb, sel * QWORD_BYTES, QWORD_BYTES);
    }
    out
}

pub(crate) fn eval_vpermilps(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = pair.lhs.as_le_bytes();
    let cb = pair.rhs.as_le_bytes();
    let is_imm = pair.rhs.len() < XMM_LANE_BYTES;
    let imm = pair.rhs.as_u64() as u8;
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        for i in 0..4usize {
            let sel = if is_imm {
                usize::from((imm >> (i * 2)) & 0x3)
            } else {
                (read_lane_u64(cb, base + i * DWORD_BYTES, DWORD_BYTES) as usize) & 0x3
            };
            copy_elem(
                ob,
                base + i * DWORD_BYTES,
                sb,
                base + sel * DWORD_BYTES,
                DWORD_BYTES,
            );
        }
    }
    out
}

pub(crate) fn eval_vpermilpd(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = pair.lhs.as_le_bytes();
    let cb = pair.rhs.as_le_bytes();
    let is_imm = pair.rhs.len() < XMM_LANE_BYTES;
    let imm = pair.rhs.as_u64() as u8;
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        for i in 0..2usize {
            let sel = if is_imm {
                usize::from((imm >> (lane * 2 + i)) & 0x1)
            } else {
                ((read_lane_u64(cb, base + i * QWORD_BYTES, QWORD_BYTES) >> 1) as usize) & 0x1
            };
            copy_elem(
                ob,
                base + i * QWORD_BYTES,
                sb,
                base + sel * QWORD_BYTES,
                QWORD_BYTES,
            );
        }
    }
    out
}

pub(crate) fn eval_broadcast(args: &[Value], elem: usize, out_len: u8) -> Value {
    let src = unary_src(args, elem as u8);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        copy_elem(ob, i * elem, sb, 0, elem.min(sb.len()));
    }
    out
}

pub(crate) fn eval_vpinsr(args: &[Value], elem: usize, out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let mut out = t.lhs.zext(out_len);
    let idx = usize::from(t.imm) & ((XMM_LANE_BYTES / elem) - 1);
    let vb = t.rhs.as_le_bytes();
    copy_elem(out.as_le_bytes_mut(), idx * elem, vb, 0, elem.min(vb.len()));
    out
}

pub(crate) fn eval_vpextr(args: &[Value], elem: usize, out_len: u8) -> Value {
    let src = arg_or_zero(args, 0, XMM_LANE_BYTES as u8);
    let imm = args.get(1).map_or(0, |v| v.as_u64() as u8);
    let idx = usize::from(imm) & ((XMM_LANE_BYTES / elem) - 1);
    Value::from_u64(read_lane_u64(src.as_le_bytes(), idx * elem, elem), out_len)
}

pub(crate) fn eval_vinsertps(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let mut out = t.lhs.zext(out_len);
    let rb = t.rhs.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    let count_s = if rb.len() >= XMM_LANE_BYTES {
        usize::from((t.imm >> 6) & 0x3)
    } else {
        0
    };
    let count_d = usize::from((t.imm >> 4) & 0x3);
    copy_elem(
        ob,
        count_d * DWORD_BYTES,
        rb,
        count_s * DWORD_BYTES,
        DWORD_BYTES,
    );
    for i in 0..4usize {
        if ((t.imm >> i) & 0x1) != 0 {
            write_lane_u64(ob, i * DWORD_BYTES, DWORD_BYTES, 0);
        }
    }
    out
}

pub(crate) fn eval_vinsert128(args: &[Value], out_len: u8) -> Value {
    let t = ternary_imm_args(args, out_len);
    let mut out = t.lhs.zext(out_len);
    let dst_off = if (t.imm & 0x1) == 0 {
        0
    } else {
        XMM_LANE_BYTES
    };
    let rb = t.rhs.as_le_bytes();
    copy_elem(
        out.as_le_bytes_mut(),
        dst_off,
        rb,
        0,
        XMM_LANE_BYTES.min(rb.len()),
    );
    out
}

pub(crate) fn eval_vextract128(args: &[Value], out_len: u8) -> Value {
    let src = arg_or_zero(args, 0, (XMM_LANE_BYTES * 2) as u8);
    let imm = args.get(1).map_or(0, |v| v.as_u64() as u8);
    let src_off = if (imm & 0x1) == 0 { 0 } else { XMM_LANE_BYTES };
    src.subpiece(src_off as u64, out_len)
}

pub(crate) fn eval_vmovhlps(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    copy_elem(ob, 0, pair.rhs.as_le_bytes(), QWORD_BYTES, QWORD_BYTES);
    copy_elem(
        ob,
        QWORD_BYTES,
        pair.lhs.as_le_bytes(),
        QWORD_BYTES,
        QWORD_BYTES,
    );
    out
}

pub(crate) fn eval_vmovlhps(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    copy_elem(ob, 0, pair.lhs.as_le_bytes(), 0, QWORD_BYTES);
    copy_elem(ob, QWORD_BYTES, pair.rhs.as_le_bytes(), 0, QWORD_BYTES);
    out
}

pub(crate) fn eval_vmov_half(args: &[Value], high: bool, out_len: u8) -> Value {
    if args.len() == 1 || usize::from(out_len) <= QWORD_BYTES {
        let src = unary_src(args, XMM_LANE_BYTES as u8);
        let off = if high { QWORD_BYTES } else { 0 };
        return Value::from_u64(read_lane_u64(src.as_le_bytes(), off, QWORD_BYTES), out_len);
    }
    let pair = binary_args(args, out_len);
    let mut out = pair.lhs.zext(out_len);
    let dst_off = if high { QWORD_BYTES } else { 0 };
    copy_elem(
        out.as_le_bytes_mut(),
        dst_off,
        pair.rhs.as_le_bytes(),
        0,
        QWORD_BYTES,
    );
    out
}

pub(crate) fn eval_vmovsdup(args: &[Value], odd: bool, out_len: u8) -> Value {
    let src = unary_src(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    let pick_off = if odd { DWORD_BYTES } else { 0 };
    for q in 0..(total / QWORD_BYTES) {
        let base = q * QWORD_BYTES;
        copy_elem(ob, base, sb, base + pick_off, DWORD_BYTES);
        copy_elem(ob, base + DWORD_BYTES, sb, base + pick_off, DWORD_BYTES);
    }
    out
}

pub(crate) fn eval_vmovddup(args: &[Value], out_len: u8) -> Value {
    let src = unary_src(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        copy_elem(ob, base, sb, base, QWORD_BYTES);
        copy_elem(ob, base + QWORD_BYTES, sb, base, QWORD_BYTES);
    }
    out
}

pub(crate) fn eval_passthrough(args: &[Value], out_len: u8) -> Value {
    unary_src(args, out_len).zext(out_len)
}

pub(crate) fn eval_vmaskmov_load(args: &[Value], elem: usize, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let mb = pair.lhs.as_le_bytes();
    let sb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let off = i * elem;
        if (mb.get(off + elem - 1).copied().unwrap_or(0) & MSB_U8) != 0 {
            copy_elem(ob, off, sb, off, elem);
        }
    }
    out
}

pub(crate) fn eval_vcvtph2ps(args: &[Value], out_len: u8) -> Value {
    let src = unary_src(args, XMM_LANE_BYTES as u8);
    let sb = src.as_le_bytes();
    let lanes = (usize::from(out_len) / DWORD_BYTES).min(sb.len() / WORD_BYTES);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let hbits = read_lane_u64(sb, i * WORD_BYTES, WORD_BYTES);
        let mut loses_info = false;
        let single: Single = Half::from_bits(u128::from(hbits))
            .convert(&mut loses_info)
            .value;
        write_lane_u64(ob, i * DWORD_BYTES, DWORD_BYTES, single.to_bits() as u64);
    }
    out
}

pub(crate) fn eval_vcvtps2ph(args: &[Value], out_len: u8, ctx: &UserOpContext<'_>) -> Value {
    let src = arg_or_zero(args, 0, XMM_LANE_BYTES as u8);
    let imm = args.get(1).map_or(0, |v| v.as_u64() as u8);
    let round = if (imm & F16C_USE_MXCSR_RC_BIT) != 0 {
        let mxcsr = read_reg_u32_or_zero(ctx, "MXCSR");
        let code = if mxcsr == 0 {
            match ctx.cpu.fp.rounding_mode {
                RoundingMode::TowardNegative => 1,
                RoundingMode::TowardPositive => 2,
                RoundingMode::TowardZero => 3,
                RoundingMode::NearestTiesToEven | RoundingMode::NearestTiesToAway => 0,
            }
        } else {
            (mxcsr >> MXCSR_RC_SHIFT) & MXCSR_RC_MASK
        };
        round_from_rc(code)
    } else {
        round_from_rc(u32::from(imm) & MXCSR_RC_MASK)
    };
    let sb = src.as_le_bytes();
    let lanes = (sb.len() / DWORD_BYTES).min(usize::from(out_len) / WORD_BYTES);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let fbits = read_lane_u64(sb, i * DWORD_BYTES, DWORD_BYTES);
        let mut loses_info = false;
        let half: Half = Single::from_bits(u128::from(fbits))
            .convert_r(round, &mut loses_info)
            .value;
        write_lane_u64(ob, i * WORD_BYTES, WORD_BYTES, half.to_bits() as u64);
    }
    out
}

const fn round_from_rc(code: u32) -> Round {
    match code {
        1 => Round::TowardNegative,
        2 => Round::TowardPositive,
        3 => Round::TowardZero,
        _ => Round::NearestTiesToEven,
    }
}

#[inline]
fn copy_elem(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, len: usize) {
    if len > 0 && dst_off + len <= dst.len() && src_off + len <= src.len() {
        dst[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
    }
}
