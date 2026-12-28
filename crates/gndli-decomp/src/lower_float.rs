//! IEEE-754 float/integer bitcast helpers and pure SSE/SIMD lane-shuffle lowering.
//!
//! In `gndli-ir` (as in P-Code / machine registers), registers hold untyped bit vectors:
//! floating-point operations (`FAdd`, `FMul`, `IntToFloat`, `FCmp`, ...) interpret the raw
//! IEEE-754 bit patterns of their operands and write raw IEEE-754 bit patterns back.
//! Emitting union-based ISO C11 bitcast helpers (`gndli_u64_to_f64`, `gndli_f64_to_u64`,
//! `gndli_u32_to_f32`, `gndli_f32_to_u32`) preserves exact bit-level semantics without
//! violating strict aliasing or triggering `-Wstrict-aliasing`.

use gndli_core::Address;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::lower_expr::make_builtin_call;

/// Names of the four inline C11 IEEE-754 bitcast helpers emitted on demand by [`crate::export`].
pub(crate) const HELPER_U32_TO_F32: &str = "gndli_u32_to_f32";
pub(crate) const HELPER_F32_TO_U32: &str = "gndli_f32_to_u32";
pub(crate) const HELPER_U64_TO_F64: &str = "gndli_u64_to_f64";
pub(crate) const HELPER_F64_TO_U64: &str = "gndli_f64_to_u64";

/// Return `true` if `name` is one of the compiler-internal bitcast helpers emitted by `export`.
#[must_use]
pub(crate) fn is_bitcast_helper(name: &str) -> bool {
    matches!(
        name,
        HELPER_U32_TO_F32 | HELPER_F32_TO_U32 | HELPER_U64_TO_F64 | HELPER_F64_TO_U64
    )
}

/// Emit the ISO C11 `static inline` definitions for any bitcast helpers actually referenced
/// inside `body_text` (keeping exported TUs minimal and free of `-Wunused-function`).
#[must_use]
pub(crate) fn emit_used_bitcast_helpers(body_text: &str) -> String {
    let mut out = String::new();
    let table: [(&str, &str); 4] = [
        (
            HELPER_U32_TO_F32,
            "static inline float gndli_u32_to_f32(uint32_t u) { union { uint32_t u; float f; } v = { u }; return v.f; }\n",
        ),
        (
            HELPER_F32_TO_U32,
            "static inline uint32_t gndli_f32_to_u32(float f) { union { float f; uint32_t u; } v = { f }; return v.u; }\n",
        ),
        (
            HELPER_U64_TO_F64,
            "static inline double gndli_u64_to_f64(uint64_t u) { union { uint64_t u; double f; } v = { u }; return v.f; }\n",
        ),
        (
            HELPER_F64_TO_U64,
            "static inline uint64_t gndli_f64_to_u64(double f) { union { double f; uint64_t u; } v = { f }; return v.u; }\n",
        ),
    ];
    for (name, def) in table {
        if body_text.contains(name) {
            out.push_str(def);
        }
    }
    out
}

/// Reinterpret `expr` as an IEEE-754 floating-point value of width `bits` (`32` or `64`).
///
/// Unwraps an immediately preceding inverse bitcast to avoid redundant round-trips.
#[must_use]
pub(crate) fn as_float_bits(expr: AstExpr, bits: u16, origin: Option<Address>) -> AstExpr {
    let fbits = if bits <= 32 { 32 } else { 64 };
    if matches!(expr.ty, AstType::Float { bits: b } if b == fbits) {
        return expr;
    }
    let inv = if fbits == 32 {
        HELPER_F32_TO_U32
    } else {
        HELPER_F64_TO_U64
    };
    if let AstExprKind::Call {
        callee, mut args, ..
    } = expr.kind.clone()
        && let AstExprKind::Global { name, .. } = callee.kind
        && name == inv
        && args.len() == 1
    {
        return args.remove(0);
    }
    // If `expr` is already a float of a different width, fall back to standard numeric cast.
    if let AstType::Float { .. } = expr.ty {
        return AstExpr::new(
            AstExprKind::Cast {
                target: AstType::Float { bits: fbits },
                expr: Box::new(expr),
            },
            AstType::Float { bits: fbits },
            origin,
        );
    }
    let (helper, uty) = if fbits == 32 {
        (HELPER_U32_TO_F32, AstType::uint(32))
    } else {
        (HELPER_U64_TO_F64, AstType::uint(64))
    };
    let arg = if expr.ty == uty {
        expr
    } else {
        AstExpr::new(
            AstExprKind::Cast {
                target: uty.clone(),
                expr: Box::new(expr),
            },
            uty,
            origin,
        )
    };
    make_builtin_call(helper, vec![arg], AstType::Float { bits: fbits }, origin)
}

/// If `expr` has type `AstType::Float { bits }`, reinterpret its raw IEEE-754 bits as an
/// unsigned integer (`uint32_t` or `uint64_t`); otherwise return `expr` unchanged.
#[must_use]
pub(crate) fn float_to_int_bits(expr: AstExpr, origin: Option<Address>) -> AstExpr {
    let AstType::Float { bits } = expr.ty else {
        return expr;
    };
    let fbits = if bits <= 32 { 32 } else { 64 };
    let inv = if fbits == 32 {
        HELPER_U32_TO_F32
    } else {
        HELPER_U64_TO_F64
    };
    if let AstExprKind::Call {
        callee, mut args, ..
    } = expr.kind.clone()
        && let AstExprKind::Global { name, .. } = callee.kind
        && name == inv
        && args.len() == 1
    {
        return args.remove(0);
    }
    let (helper, uty) = if fbits == 32 {
        (HELPER_F32_TO_U32, AstType::uint(32))
    } else {
        (HELPER_F64_TO_U64, AstType::uint(64))
    };
    make_builtin_call(helper, vec![expr], uty, origin)
}

/// Lower a `gndli-ir` `CastKind` with accurate C11 sign-extension, zero-extension, and
/// IEEE-754 float/int semantics.
#[must_use]
pub(crate) fn lower_cast_expr(
    kind: gndli_ir::CastKind,
    bits: u16,
    src_bits: u16,
    inner: AstExpr,
    origin: Option<Address>,
) -> AstExpr {
    use gndli_ir::CastKind;
    let sbits = src_bits.clamp(8, 128);
    let dbits = bits.clamp(1, 128);
    let is_promoted_compound = |e: &AstExpr| {
        matches!(
            e.kind,
            AstExprKind::Binary { .. } | AstExprKind::Unary { .. }
        )
    };
    match kind {
        CastKind::SExt => {
            let mut val = float_to_int_bits(inner, origin);
            if sbits < dbits
                && (!matches!(val.ty, AstType::Int { signed: true, bits: b } if b == sbits)
                    || (sbits < 32 && is_promoted_compound(&val)))
            {
                let st = AstType::sint(sbits);
                val = AstExpr::new(
                    AstExprKind::Cast {
                        target: st.clone(),
                        expr: Box::new(val),
                    },
                    st,
                    origin,
                );
            }
            let target = AstType::sint(dbits);
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::ZExt => {
            let mut val = float_to_int_bits(inner, origin);
            if sbits < dbits
                && (!matches!(val.ty, AstType::Int { signed: false, bits: b } if b == sbits)
                    || (sbits < 32 && is_promoted_compound(&val)))
            {
                let ut = AstType::uint(sbits);
                val = AstExpr::new(
                    AstExprKind::Cast {
                        target: ut.clone(),
                        expr: Box::new(val),
                    },
                    ut,
                    origin,
                );
            }
            let target = AstType::uint(dbits);
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::IntToFloat => {
            // Machine `INT2FLOAT` takes a signed two's-complement integer in P-Code.
            let mut val = float_to_int_bits(inner, origin);
            if !matches!(val.ty, AstType::Int { signed: true, bits: b } if b == sbits) {
                let st = AstType::sint(sbits);
                val = AstExpr::new(
                    AstExprKind::Cast {
                        target: st.clone(),
                        expr: Box::new(val),
                    },
                    st,
                    origin,
                );
            }
            let target = AstType::Float {
                bits: dbits.max(32),
            };
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::FloatToFloat => {
            let val = as_float_bits(inner, sbits, origin);
            let target = AstType::Float {
                bits: dbits.max(32),
            };
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::FloatToInt => {
            let val = as_float_bits(inner, sbits, origin);
            let target = AstType::sint(dbits);
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::Bitcast => {
            let val = float_to_int_bits(inner, origin);
            let target = AstType::uint(dbits);
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::Trunc | CastKind::PtrToInt => {
            let val = float_to_int_bits(inner, origin);
            let target = AstType::uint(dbits);
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
        CastKind::IntToPtr => {
            let val = float_to_int_bits(inner, origin);
            let target = AstType::ptr(AstType::uint(8));
            AstExpr::new(
                AstExprKind::Cast {
                    target: target.clone(),
                    expr: Box::new(val),
                },
                target,
                origin,
            )
        }
    }
}

/// Coerce `rhs` to match `lhs_ty` when crossing between `AstType::Float` and integer/raw-bit
/// storage (via exact IEEE-754 bitcast helpers).
#[must_use]
pub(crate) fn coerce_float_assign(
    rhs: AstExpr,
    lhs_ty: &AstType,
    origin: Option<Address>,
) -> AstExpr {
    match (lhs_ty, &rhs.ty) {
        (AstType::Float { bits }, t) if !matches!(t, AstType::Float { .. }) => {
            as_float_bits(rhs, *bits, origin)
        }
        (t, AstType::Float { .. })
            if t.is_int_or_bool() || matches!(t, AstType::Unknown { .. }) =>
        {
            float_to_int_bits(rhs, origin)
        }
        _ => rhs,
    }
}

/// Wrap sub-32-bit `UnaryOp::BitNot` so C integer promotion to `int` cannot leak sign bits
/// `0xffffffXX` when widened to a wider unsigned type (e.g. `uint8_t` inserted into `uint64_t`).
#[must_use]
pub(crate) fn lower_bitnot_expr(inner: AstExpr, bits: u16, origin: Option<Address>) -> AstExpr {
    let val = float_to_int_bits(inner, origin);
    if bits < 32 {
        let promoted = AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::BitNot,
                arg: Box::new(val),
            },
            AstType::sint(32),
            origin,
        );
        let ut = AstType::uint(bits.max(1));
        AstExpr::new(
            AstExprKind::Cast {
                target: ut.clone(),
                expr: Box::new(promoted),
            },
            ut,
            origin,
        )
    } else {
        AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::BitNot,
                arg: Box::new(val),
            },
            AstType::uint(bits),
            origin,
        )
    }
}

/// Lower constant-immediate x86 SSE lane shuffles (`pshuflw`, `pshufhw`, `pshufd`) into pure
/// 128-bit integer expressions using standard shifts and masks.
#[must_use]
pub(crate) fn lower_sse_shuffle(
    op_name: &str,
    src: AstExpr,
    imm8: u8,
    origin: Option<Address>,
) -> Option<AstExpr> {
    let u128_ty = AstType::uint(128);
    let s = AstExpr::new(
        AstExprKind::Cast {
            target: u128_ty.clone(),
            expr: Box::new(float_to_int_bits(src, origin)),
        },
        u128_ty.clone(),
        origin,
    );
    let mk_const = |v: u128| AstExpr::int_lit(v, 128, false, origin);
    let mk_bin = |op: AstBinaryOp, lhs: AstExpr, rhs: AstExpr| {
        AstExpr::new(
            AstExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            u128_ty.clone(),
            origin,
        )
    };
    let (lane_bits, base_bit, keep_mask): (u32, u32, u128) = match op_name {
        "pshuflw" | "vpshuflw" => (16, 0, u128::from(u64::MAX) << 64),
        "pshufhw" | "vpshufhw" => (16, 64, u128::from(u64::MAX)),
        "pshufd" | "vpshufd" => (32, 0, 0),
        _ => return None,
    };
    let lane_mask = (1u128 << lane_bits) - 1;
    let mut acc: Option<AstExpr> = None;
    for k in 0..4u32 {
        let sel = u32::from((imm8 >> (k * 2)) & 3);
        let src_shift = base_bit + sel * lane_bits;
        let dst_shift = base_bit + k * lane_bits;
        let shifted = if src_shift == 0 {
            s.clone()
        } else {
            mk_bin(
                AstBinaryOp::Shr,
                s.clone(),
                AstExpr::int_lit(u128::from(src_shift), 32, false, origin),
            )
        };
        let masked = mk_bin(AstBinaryOp::BitAnd, shifted, mk_const(lane_mask));
        let placed = if dst_shift == 0 {
            masked
        } else {
            mk_bin(
                AstBinaryOp::Shl,
                masked,
                AstExpr::int_lit(u128::from(dst_shift), 32, false, origin),
            )
        };
        acc = Some(match acc {
            None => placed,
            Some(prev) => mk_bin(AstBinaryOp::BitOr, prev, placed),
        });
    }
    let mut result = acc?;
    if keep_mask != 0 {
        let kept = mk_bin(AstBinaryOp::BitAnd, s, mk_const(keep_mask));
        result = mk_bin(AstBinaryOp::BitOr, kept, result);
    }
    Some(result)
}

/// Emit a semantics-preserving C11 `static inline` definition for a known SSE2/SIMD packed-shift
/// `intrinsic_*` call (returning `None` for unknown intrinsics).
pub(crate) fn c_simd_intrinsic_def(name: &str) -> Option<String> {
    let raw = name.strip_prefix("intrinsic_")?;
    let base = raw.strip_prefix('v').unwrap_or(raw);
    let body = match base {
        "psllw" => {
            "if (c >= 16) return 0; unsigned __int128 r = 0; for (int i = 0; i < 128; i += 16) r |= ((unsigned __int128)(uint16_t)((uint32_t)(uint16_t)(v >> i) << c)) << i; return r;"
        }
        "psrlw" => {
            "if (c >= 16) return 0; unsigned __int128 r = 0; for (int i = 0; i < 128; i += 16) r |= ((unsigned __int128)((uint16_t)(v >> i) >> c)) << i; return r;"
        }
        "pslld" => {
            "if (c >= 32) return 0; unsigned __int128 r = 0; for (int i = 0; i < 128; i += 32) r |= ((unsigned __int128)((uint32_t)(v >> i) << c)) << i; return r;"
        }
        "psrld" => {
            "if (c >= 32) return 0; unsigned __int128 r = 0; for (int i = 0; i < 128; i += 32) r |= ((unsigned __int128)((uint32_t)(v >> i) >> c)) << i; return r;"
        }
        "psllq" => {
            "if (c >= 64) return 0; return ((unsigned __int128)((uint64_t)(v >> 64) << c) << 64) | (unsigned __int128)((uint64_t)v << c);"
        }
        "psrlq" => {
            "if (c >= 64) return 0; return ((unsigned __int128)((uint64_t)(v >> 64) >> c) << 64) | (unsigned __int128)((uint64_t)v >> c);"
        }
        "pslldq" => "uint64_t b = c & 0xff; return b >= 16 ? 0 : (v << (b * 8));",
        "psrldq" => "uint64_t b = c & 0xff; return b >= 16 ? 0 : (v >> (b * 8));",
        _ => return None,
    };
    Some(format!(
        "static inline unsigned __int128 {name}(unsigned __int128 v, uint64_t c) {{ {body} }}"
    ))
}

/// Emit a semantics-preserving Rust Edition 2024 `unsafe fn` body for a known SSE2/SIMD
/// packed-shift `intrinsic_*` call (returning `None` for unknown intrinsics).
pub(crate) fn rs_simd_intrinsic_body(name: &str) -> Option<&'static str> {
    let raw = name.strip_prefix("intrinsic_")?;
    let base = raw.strip_prefix('v').unwrap_or(raw);
    match base {
        "psllw" => Some(
            "{ let v = _a1 as u128; let c = _a2 as u64; if c >= 16 { return 0; } let mut r = 0u128; let mut i = 0u32; while i < 128 { r |= ((((v >> i) as u16) << c) as u128) << i; i += 16; } r }",
        ),
        "psrlw" => Some(
            "{ let v = _a1 as u128; let c = _a2 as u64; if c >= 16 { return 0; } let mut r = 0u128; let mut i = 0u32; while i < 128 { r |= ((((v >> i) as u16) >> c) as u128) << i; i += 16; } r }",
        ),
        "pslld" => Some(
            "{ let v = _a1 as u128; let c = _a2 as u64; if c >= 32 { return 0; } let mut r = 0u128; let mut i = 0u32; while i < 128 { r |= ((((v >> i) as u32) << c) as u128) << i; i += 32; } r }",
        ),
        "psrld" => Some(
            "{ let v = _a1 as u128; let c = _a2 as u64; if c >= 32 { return 0; } let mut r = 0u128; let mut i = 0u32; while i < 128 { r |= ((((v >> i) as u32) >> c) as u128) << i; i += 32; } r }",
        ),
        "psllq" => Some(
            "{ let v = _a1 as u128; let c = _a2 as u64; if c >= 64 { return 0; } ((((v >> 64) as u64) << c) as u128) << 64 | (((v as u64) << c) as u128) }",
        ),
        "psrlq" => Some(
            "{ let v = _a1 as u128; let c = _a2 as u64; if c >= 64 { return 0; } ((((v >> 64) as u64) >> c) as u128) << 64 | (((v as u64) >> c) as u128) }",
        ),
        "pslldq" => Some(
            "{ let b = (_a2 as u64) & 0xff; if b >= 16 { 0 } else { (_a1 as u128) << (b * 8) } }",
        ),
        "psrldq" => Some(
            "{ let b = (_a2 as u64) & 0xff; if b >= 16 { 0 } else { (_a1 as u128) >> (b * 8) } }",
        ),
        _ => None,
    }
}
