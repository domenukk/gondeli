//! Clean-room AArch64 Cryptography Extension (`FEAT_SHA1`, `FEAT_SHA256`, `FEAT_SHA512`,
//! `FEAT_AES`, `FEAT_PMULL`) `CALLOTHER` userop semantics for `AARCH64.sla` `NEON_*` ops.

use gndli_sleigh::ExecutionFidelity;

use crate::error::EmuExit;
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::value::Value;

/// Standard FIPS-197 AES SubBytes S-box.
const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

/// Standard FIPS-197 AES InvSubBytes inverse S-box.
const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

#[derive(Clone, Copy)]
enum Sha1RoundKind {
    Choose,
    Parity,
    Majority,
}

/// Attempt to handle an AArch64 Cryptography Extension `NEON_*` `CALLOTHER` userop.
pub(super) fn try_handle_a64_crypto(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    let res = match name {
        "NEON_sha1c" => eval_sha1_round(args, Sha1RoundKind::Choose, out_len),
        "NEON_sha1p" => eval_sha1_round(args, Sha1RoundKind::Parity, out_len),
        "NEON_sha1m" => eval_sha1_round(args, Sha1RoundKind::Majority, out_len),
        "NEON_sha1su0" => eval_sha1su0(args, out_len),
        "NEON_sha1su1" => eval_sha1su1(args, out_len),
        "NEON_sha256h" => eval_sha256_hash(args, true, out_len),
        "NEON_sha256h2" => eval_sha256_hash(args, false, out_len),
        "NEON_sha256su0" => eval_sha256su0(args, out_len),
        "NEON_sha256su1" => eval_sha256su1(args, out_len),
        "NEON_sha512h" => eval_sha512h(args, out_len),
        "NEON_sha512h2" => eval_sha512h2(args, out_len),
        "NEON_sha512su0" => eval_sha512su0(args, out_len),
        "NEON_sha512su1" => eval_sha512su1(args, out_len),
        "NEON_aese" => eval_aes_round(args, false, out_len),
        "NEON_aesd" => eval_aes_round(args, true, out_len),
        "NEON_aesmc" => eval_aes_mix(args, false, out_len),
        "NEON_aesimc" => eval_aes_mix(args, true, out_len),
        "NEON_pmul" => eval_pmul(args, out_len),
        "NEON_pmull" => eval_pmull(args, false, out_len),
        "NEON_pmull2" => eval_pmull(args, true, out_len),
        _ => return Ok(None),
    };
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    Ok(Some(UserOpOutcome::Continue(Some(res))))
}

fn read_bytes16(val: Option<&Value>) -> [u8; 16] {
    let mut out = [0u8; 16];
    if let Some(v) = val {
        let src = v.as_le_bytes();
        let n = src.len().min(16);
        out[..n].copy_from_slice(&src[..n]);
    }
    out
}

fn read_u32x4(val: Option<&Value>) -> [u32; 4] {
    let b = read_bytes16(val);
    [
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
    ]
}

fn read_u64x2(val: Option<&Value>) -> [u64; 2] {
    let b = read_bytes16(val);
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
    ]
}

fn value_from_bytes16(bytes: [u8; 16], out_len: u8) -> Value {
    let mut out = Value::zero(out_len);
    let dst = out.as_le_bytes_mut();
    let n = dst.len().min(16);
    dst[..n].copy_from_slice(&bytes[..n]);
    out
}

fn value_from_u32x4(lanes: [u32; 4], out_len: u8) -> Value {
    let mut bytes = [0u8; 16];
    for (idx, word) in lanes.iter().enumerate() {
        bytes[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    value_from_bytes16(bytes, out_len)
}

fn value_from_u64x2(lanes: [u64; 2], out_len: u8) -> Value {
    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&lanes[0].to_le_bytes());
    bytes[8..16].copy_from_slice(&lanes[1].to_le_bytes());
    value_from_bytes16(bytes, out_len)
}

fn eval_sha1_round(args: &[Value], kind: Sha1RoundKind, out_len: u8) -> Value {
    let mut x = read_u32x4(args.first());
    let mut y = args.get(1).map_or(0u32, |v| v.as_u64() as u32);
    let w = read_u32x4(args.get(2));
    for word in w {
        let t = match kind {
            Sha1RoundKind::Choose => ((x[2] ^ x[3]) & x[1]) ^ x[3],
            Sha1RoundKind::Parity => x[1] ^ x[2] ^ x[3],
            Sha1RoundKind::Majority => (x[1] & x[2]) | ((x[1] | x[2]) & x[3]),
        };
        let next_a = y
            .wrapping_add(x[0].rotate_left(5))
            .wrapping_add(t)
            .wrapping_add(word);
        let rot_b = x[1].rotate_left(30);
        y = x[3];
        x = [next_a, x[0], rot_b, x[2]];
    }
    value_from_u32x4(x, out_len)
}

fn eval_sha1su0(args: &[Value], out_len: u8) -> Value {
    let x = read_u32x4(args.first());
    let y = read_u32x4(args.get(1));
    let z = read_u32x4(args.get(2));
    value_from_u32x4(
        [
            x[2] ^ x[0] ^ z[0],
            x[3] ^ x[1] ^ z[1],
            y[0] ^ x[2] ^ z[2],
            y[1] ^ x[3] ^ z[3],
        ],
        out_len,
    )
}

fn eval_sha1su1(args: &[Value], out_len: u8) -> Value {
    let x = read_u32x4(args.first());
    let y = read_u32x4(args.get(1));
    let r0 = (x[0] ^ y[1]).rotate_left(1);
    let r1 = (x[1] ^ y[2]).rotate_left(1);
    let r2 = (x[2] ^ y[3]).rotate_left(1);
    let r3 = (x[3] ^ r0).rotate_left(1);
    value_from_u32x4([r0, r1, r2, r3], out_len)
}

fn eval_sha256_hash(args: &[Value], part1: bool, out_len: u8) -> Value {
    let vd = read_u32x4(args.first());
    let vn = read_u32x4(args.get(1));
    let w = read_u32x4(args.get(2));
    // ARMv8 ARM: SHA256H passes (V[d], V[n], TRUE), while SHA256H2 swaps to (V[n], V[d], FALSE).
    let (mut x, mut y) = if part1 { (vd, vn) } else { (vn, vd) };
    for word in w {
        let ch = ((y[1] ^ y[2]) & y[0]) ^ y[2];
        let maj = (x[0] & x[1]) | ((x[0] | x[1]) & x[2]);
        let s1 = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
        let s0 = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
        let t1 = y[3].wrapping_add(ch).wrapping_add(s1).wrapping_add(word);
        let new_e = x[3].wrapping_add(t1);
        let new_a = t1.wrapping_add(maj).wrapping_add(s0);
        x = [new_a, x[0], x[1], x[2]];
        y = [new_e, y[0], y[1], y[2]];
    }
    value_from_u32x4(if part1 { x } else { y }, out_len)
}

fn eval_sha256su0(args: &[Value], out_len: u8) -> Value {
    let x = read_u32x4(args.first());
    let y = read_u32x4(args.get(1));
    let t = [x[1], x[2], x[3], y[0]];
    let mut res = [0u32; 4];
    for idx in 0..4 {
        let elt = t[idx];
        let s0 = elt.rotate_right(7) ^ elt.rotate_right(18) ^ (elt >> 3);
        res[idx] = x[idx].wrapping_add(s0);
    }
    value_from_u32x4(res, out_len)
}

fn eval_sha256su1(args: &[Value], out_len: u8) -> Value {
    let x = read_u32x4(args.first());
    let y = read_u32x4(args.get(1));
    let z = read_u32x4(args.get(2));
    let t0 = [y[1], y[2], y[3], z[0]];
    let sigma1 = |v: u32| v.rotate_right(17) ^ v.rotate_right(19) ^ (v >> 10);
    let d0 = x[0].wrapping_add(t0[0]).wrapping_add(sigma1(z[2]));
    let d1 = x[1].wrapping_add(t0[1]).wrapping_add(sigma1(z[3]));
    let d2 = x[2].wrapping_add(t0[2]).wrapping_add(sigma1(d0));
    let d3 = x[3].wrapping_add(t0[3]).wrapping_add(sigma1(d1));
    value_from_u32x4([d0, d1, d2, d3], out_len)
}

const fn sha512_big_sigma0(v: u64) -> u64 {
    v.rotate_right(28) ^ v.rotate_right(34) ^ v.rotate_right(39)
}

const fn sha512_big_sigma1(v: u64) -> u64 {
    v.rotate_right(14) ^ v.rotate_right(18) ^ v.rotate_right(41)
}

const fn sha512_small_sigma0(v: u64) -> u64 {
    v.rotate_right(1) ^ v.rotate_right(8) ^ (v >> 7)
}

const fn sha512_small_sigma1(v: u64) -> u64 {
    v.rotate_right(19) ^ v.rotate_right(61) ^ (v >> 6)
}

fn eval_sha512h(args: &[Value], out_len: u8) -> Value {
    let vd = read_u64x2(args.first());
    let vn = read_u64x2(args.get(1));
    let vm = read_u64x2(args.get(2));
    let ch0 = (vm[1] & vn[0]) ^ (!vm[1] & vn[1]);
    let hi = ch0
        .wrapping_add(sha512_big_sigma1(vm[1]))
        .wrapping_add(vd[1]);
    let e_next = hi.wrapping_add(vm[0]);
    let ch1 = (e_next & vm[1]) ^ (!e_next & vn[0]);
    let lo = ch1
        .wrapping_add(sha512_big_sigma1(e_next))
        .wrapping_add(vd[0]);
    value_from_u64x2([lo, hi], out_len)
}

fn eval_sha512h2(args: &[Value], out_len: u8) -> Value {
    let vd = read_u64x2(args.first());
    let vn = read_u64x2(args.get(1));
    let vm = read_u64x2(args.get(2));
    let maj0 = (vn[1] & vn[0]) | ((vn[1] | vn[0]) & vm[0]);
    let hi = maj0
        .wrapping_add(sha512_big_sigma0(vm[0]))
        .wrapping_add(vd[1]);
    let maj1 = (hi & vm[0]) | ((hi | vm[0]) & vn[1]);
    let lo = maj1.wrapping_add(sha512_big_sigma0(hi)).wrapping_add(vd[0]);
    value_from_u64x2([lo, hi], out_len)
}

fn eval_sha512su0(args: &[Value], out_len: u8) -> Value {
    let vd = read_u64x2(args.first());
    let vn = read_u64x2(args.get(1));
    let r0 = vd[0].wrapping_add(sha512_small_sigma0(vd[1]));
    let r1 = vd[1].wrapping_add(sha512_small_sigma0(vn[0]));
    value_from_u64x2([r0, r1], out_len)
}

fn eval_sha512su1(args: &[Value], out_len: u8) -> Value {
    let vd = read_u64x2(args.first());
    let vn = read_u64x2(args.get(1));
    let vm = read_u64x2(args.get(2));
    let r0 = vd[0]
        .wrapping_add(vm[0])
        .wrapping_add(sha512_small_sigma1(vn[0]));
    let r1 = vd[1]
        .wrapping_add(vm[1])
        .wrapping_add(sha512_small_sigma1(vn[1]));
    value_from_u64x2([r0, r1], out_len)
}

fn eval_aes_round(args: &[Value], decrypt: bool, out_len: u8) -> Value {
    let vd = read_bytes16(args.first());
    let vn = read_bytes16(args.get(1));
    let mut state = [0u8; 16];
    for idx in 0..16 {
        state[idx] = vd[idx] ^ vn[idx];
    }
    let sbox = if decrypt { &AES_INV_SBOX } else { &AES_SBOX };
    let mut out = [0u8; 16];
    for col in 0..4usize {
        for row in 0..4usize {
            let src_col = if decrypt {
                (col + 4 - row) & 3
            } else {
                (col + row) & 3
            };
            out[col * 4 + row] = sbox[usize::from(state[src_col * 4 + row])];
        }
    }
    value_from_bytes16(out, out_len)
}

const fn gf_mul_aes(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = (a & 0x80) != 0;
        a <<= 1;
        if hi {
            a ^= 0x1b;
        }
        b >>= 1;
        i += 1;
    }
    p
}

fn eval_aes_mix(args: &[Value], inverse: bool, out_len: u8) -> Value {
    // AARCH64.sla emits `NEON_aesmc(vd, vn)` / `NEON_aesimc(vd, vn)`; architectural source is `vn`.
    let src = read_bytes16(args.get(1).or_else(|| args.first()));
    let mut out = [0u8; 16];
    for col in 0..4usize {
        let base = col * 4;
        let s0 = src[base];
        let s1 = src[base + 1];
        let s2 = src[base + 2];
        let s3 = src[base + 3];
        if inverse {
            out[base] = gf_mul_aes(s0, 0x0e)
                ^ gf_mul_aes(s1, 0x0b)
                ^ gf_mul_aes(s2, 0x0d)
                ^ gf_mul_aes(s3, 0x09);
            out[base + 1] = gf_mul_aes(s0, 0x09)
                ^ gf_mul_aes(s1, 0x0e)
                ^ gf_mul_aes(s2, 0x0b)
                ^ gf_mul_aes(s3, 0x0d);
            out[base + 2] = gf_mul_aes(s0, 0x0d)
                ^ gf_mul_aes(s1, 0x09)
                ^ gf_mul_aes(s2, 0x0e)
                ^ gf_mul_aes(s3, 0x0b);
            out[base + 3] = gf_mul_aes(s0, 0x0b)
                ^ gf_mul_aes(s1, 0x0d)
                ^ gf_mul_aes(s2, 0x09)
                ^ gf_mul_aes(s3, 0x0e);
        } else {
            out[base] = gf_mul_aes(s0, 2) ^ gf_mul_aes(s1, 3) ^ s2 ^ s3;
            out[base + 1] = s0 ^ gf_mul_aes(s1, 2) ^ gf_mul_aes(s2, 3) ^ s3;
            out[base + 2] = s0 ^ s1 ^ gf_mul_aes(s2, 2) ^ gf_mul_aes(s3, 3);
            out[base + 3] = gf_mul_aes(s0, 3) ^ s1 ^ s2 ^ gf_mul_aes(s3, 2);
        }
    }
    value_from_bytes16(out, out_len)
}

const fn clmul8(a: u8, b: u8) -> u16 {
    let mut acc = 0u16;
    let mut bit = 0u32;
    while bit < 8 {
        if ((b >> bit) & 1) != 0 {
            acc ^= (a as u16) << bit;
        }
        bit += 1;
    }
    acc
}

const fn clmul64(a: u64, b: u64) -> u128 {
    let mut acc = 0u128;
    let mut bit = 0u32;
    while bit < 64 {
        if ((b >> bit) & 1) != 0 {
            acc ^= (a as u128) << bit;
        }
        bit += 1;
    }
    acc
}

fn eval_pmul(args: &[Value], out_len: u8) -> Value {
    let a = read_bytes16(args.first());
    let b = read_bytes16(args.get(1));
    let mut out = [0u8; 16];
    let n = usize::from(out_len).min(16);
    for idx in 0..n {
        out[idx] = clmul8(a[idx], b[idx]) as u8;
    }
    value_from_bytes16(out, out_len)
}

fn eval_pmull(args: &[Value], high_half: bool, out_len: u8) -> Value {
    let a = read_bytes16(args.first());
    let b = read_bytes16(args.get(1));
    let elem = args.get(2).map_or(1usize, |v| v.as_u64() as usize);
    let off = if high_half { 8usize } else { 0usize };
    if elem == 8 {
        let lhs = u64::from_le_bytes([
            a[off],
            a[off + 1],
            a[off + 2],
            a[off + 3],
            a[off + 4],
            a[off + 5],
            a[off + 6],
            a[off + 7],
        ]);
        let rhs = u64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ]);
        let prod = clmul64(lhs, rhs);
        return value_from_bytes16(prod.to_le_bytes(), out_len);
    }
    let mut out = [0u8; 16];
    for idx in 0..8usize {
        let prod = clmul8(a[off + idx], b[off + idx]);
        out[idx * 2..idx * 2 + 2].copy_from_slice(&prod.to_le_bytes());
    }
    value_from_bytes16(out, out_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn val_u32x4(words: [u32; 4]) -> Value {
        value_from_u32x4(words, 16)
    }

    fn val_u64x2(words: [u64; 2]) -> Value {
        value_from_u64x2(words, 16)
    }

    fn val_bytes16(bytes: [u8; 16]) -> Value {
        value_from_bytes16(bytes, 16)
    }

    #[test]
    fn a64_sha1_matches_fips_180_4_abc() {
        // FIPS 180-4 SHA-1("abc") = a9993e36 4706816a ba3e2571 7850c26c 9cd0d89d.
        let mut w = [[0u32; 4]; 20];
        w[0] = [0x6162_6380, 0, 0, 0];
        w[3] = [0, 0, 0, 24];
        for i in 4..20 {
            let su0 = eval_sha1su0(
                &[
                    val_u32x4(w[i - 4]),
                    val_u32x4(w[i - 3]),
                    val_u32x4(w[i - 2]),
                ],
                16,
            );
            let su1 = eval_sha1su1(&[su0, val_u32x4(w[i - 1])], 16);
            w[i] = read_u32x4(Some(&su1));
        }
        let h0 = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        let e0 = 0xc3d2_e1f0u32;
        let mut abcd = h0;
        let mut e = e0;
        let k = [0x5a82_7999u32, 0x6ed9_eba1, 0x8f1b_bcdc, 0xca62_c1d6];
        for (idx, &blk) in w.iter().enumerate() {
            let ki = k[idx / 5];
            let wk = [
                blk[0].wrapping_add(ki),
                blk[1].wrapping_add(ki),
                blk[2].wrapping_add(ki),
                blk[3].wrapping_add(ki),
            ];
            let next_e = abcd[0].rotate_left(30); // sha1h s_out, s_in
            let kind = match idx / 5 {
                0 => Sha1RoundKind::Choose,
                1 | 3 => Sha1RoundKind::Parity,
                _ => Sha1RoundKind::Majority,
            };
            let next_abcd = eval_sha1_round(
                &[
                    val_u32x4(abcd),
                    Value::from_u64(u64::from(e), 4),
                    val_u32x4(wk),
                ],
                kind,
                16,
            );
            abcd = read_u32x4(Some(&next_abcd));
            e = next_e;
        }
        let digest = [
            abcd[0].wrapping_add(h0[0]),
            abcd[1].wrapping_add(h0[1]),
            abcd[2].wrapping_add(h0[2]),
            abcd[3].wrapping_add(h0[3]),
            e.wrapping_add(e0),
        ];
        assert_eq!(
            digest,
            [
                0xa999_3e36,
                0x4706_816a,
                0xba3e_2571,
                0x7850_c26c,
                0x9cd0_d89d
            ]
        );
    }

    #[test]
    fn a64_sha256_matches_fips_180_4_abc() {
        // FIPS 180-4 SHA-256("abc") = ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad.
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut w = [[0u32; 4]; 16];
        w[0] = [0x6162_6380, 0, 0, 0];
        w[3] = [0, 0, 0, 24];
        for i in 4..16 {
            let su0 = eval_sha256su0(&[val_u32x4(w[i - 4]), val_u32x4(w[i - 3])], 16);
            let su1 = eval_sha256su1(&[su0, val_u32x4(w[i - 2]), val_u32x4(w[i - 1])], 16);
            w[i] = read_u32x4(Some(&su1));
        }
        let h_lo = [0x6a09_e667u32, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a];
        let h_hi = [0x510e_527fu32, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
        let mut abcd = h_lo;
        let mut efgh = h_hi;
        for (i, &blk) in w.iter().enumerate() {
            let wk = [
                blk[0].wrapping_add(K[i * 4]),
                blk[1].wrapping_add(K[i * 4 + 1]),
                blk[2].wrapping_add(K[i * 4 + 2]),
                blk[3].wrapping_add(K[i * 4 + 3]),
            ];
            let next_abcd =
                eval_sha256_hash(&[val_u32x4(abcd), val_u32x4(efgh), val_u32x4(wk)], true, 16);
            let next_efgh = eval_sha256_hash(
                &[val_u32x4(efgh), val_u32x4(abcd), val_u32x4(wk)],
                false,
                16,
            );
            abcd = read_u32x4(Some(&next_abcd));
            efgh = read_u32x4(Some(&next_efgh));
        }
        let digest = [
            abcd[0].wrapping_add(h_lo[0]),
            abcd[1].wrapping_add(h_lo[1]),
            abcd[2].wrapping_add(h_lo[2]),
            abcd[3].wrapping_add(h_lo[3]),
            efgh[0].wrapping_add(h_hi[0]),
            efgh[1].wrapping_add(h_hi[1]),
            efgh[2].wrapping_add(h_hi[2]),
            efgh[3].wrapping_add(h_hi[3]),
        ];
        assert_eq!(
            digest,
            [
                0xba78_16bf,
                0x8f01_cfea,
                0x4141_40de,
                0x5dae_2223,
                0xb003_61a3,
                0x9617_7a9c,
                0xb410_ff61,
                0xf200_15ad,
            ]
        );
    }

    #[test]
    fn a64_sha512_aes128_and_pmull_match_architectural_vectors() {
        // FIPS 197 Appendix B AES-128 single-block encrypt & decrypt roundtrip.
        let pt: [u8; 16] = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let rk: [[u8; 16]; 11] = [
            [
                0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
                0x4f, 0x3c,
            ],
            [
                0xa0, 0xfa, 0xfe, 0x17, 0x88, 0x54, 0x2c, 0xb1, 0x23, 0xa3, 0x39, 0x39, 0x2a, 0x6c,
                0x76, 0x05,
            ],
            [
                0xf2, 0xc2, 0x95, 0xf2, 0x7a, 0x96, 0xb9, 0x43, 0x59, 0x35, 0x80, 0x7a, 0x73, 0x59,
                0xf6, 0x7f,
            ],
            [
                0x3d, 0x80, 0x47, 0x7d, 0x47, 0x16, 0xfe, 0x3e, 0x1e, 0x23, 0x7e, 0x44, 0x6d, 0x7a,
                0x88, 0x3b,
            ],
            [
                0xef, 0x44, 0xa5, 0x41, 0xa8, 0x52, 0x5b, 0x7f, 0xb6, 0x71, 0x25, 0x3b, 0xdb, 0x0b,
                0xad, 0x00,
            ],
            [
                0xd4, 0xd1, 0xc6, 0xf8, 0x7c, 0x83, 0x9d, 0x87, 0xca, 0xf2, 0xb8, 0xbc, 0x11, 0xf9,
                0x15, 0xbc,
            ],
            [
                0x6d, 0x88, 0xa3, 0x7a, 0x11, 0x0b, 0x3e, 0xfd, 0xdb, 0xf9, 0x86, 0x41, 0xca, 0x00,
                0x93, 0xfd,
            ],
            [
                0x4e, 0x54, 0xf7, 0x0e, 0x5f, 0x5f, 0xc9, 0xf3, 0x84, 0xa6, 0x4f, 0xb2, 0x4e, 0xa6,
                0xdc, 0x4f,
            ],
            [
                0xea, 0xd2, 0x73, 0x21, 0xb5, 0x8d, 0xba, 0xd2, 0x31, 0x2b, 0xf5, 0x60, 0x7f, 0x8d,
                0x29, 0x2f,
            ],
            [
                0xac, 0x77, 0x66, 0xf3, 0x19, 0xfa, 0xdc, 0x21, 0x28, 0xd1, 0x29, 0x41, 0x57, 0x5c,
                0x00, 0x6e,
            ],
            [
                0xd0, 0x14, 0xf9, 0xa8, 0xc9, 0xee, 0x25, 0x89, 0xe1, 0x3f, 0x0c, 0xc8, 0xb6, 0x63,
                0x0c, 0xa6,
            ],
        ];
        let mut st = val_bytes16(pt);
        for key in &rk[..9] {
            st = eval_aes_round(&[st, val_bytes16(*key)], false, 16);
            st = eval_aes_mix(&[Value::zero(16), st], false, 16);
        }
        st = eval_aes_round(&[st, val_bytes16(rk[9])], false, 16);
        let mut ct = read_bytes16(Some(&st));
        for idx in 0..16 {
            ct[idx] ^= rk[10][idx];
        }
        assert_eq!(
            ct,
            [
                0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
                0x0b, 0x32
            ]
        );
        // Decrypt via AESD + AESIMC (using InvMixColumns on intermediate round keys).
        let mut dst = val_bytes16(ct);
        dst = eval_aes_round(&[dst, val_bytes16(rk[10])], true, 16);
        for idx in (1..=9).rev() {
            dst = eval_aes_mix(&[Value::zero(16), dst], true, 16);
            let ik = eval_aes_mix(&[Value::zero(16), val_bytes16(rk[idx])], true, 16);
            dst = eval_aes_round(&[dst, ik], true, 16);
        }
        let mut rt = read_bytes16(Some(&dst));
        for idx in 0..16 {
            rt[idx] ^= rk[0][idx];
        }
        assert_eq!(rt, pt);

        // PMULL 64x64 -> 128 (`0x8000_0000_0000_0001 * 0x0000_0000_0000_0003`).
        let pm = eval_pmull(
            &[
                val_u64x2([0x8000_0000_0000_0001, 0]),
                val_u64x2([3, 0]),
                Value::from_u64(8, 1),
            ],
            false,
            16,
        );
        assert_eq!(
            u128::from_le_bytes(read_bytes16(Some(&pm))),
            (0x8000_0000_0000_0001u128) ^ (0x8000_0000_0000_0001u128 << 1)
        );
    }

    #[test]
    fn a64_sha512_matches_fips_180_4_abc() {
        const K: [u64; 80] = [
            0x428a_2f98_d728_ae22,
            0x7137_4491_23ef_65cd,
            0xb5c0_fbcf_ec4d_3b2f,
            0xe9b5_dba5_8189_dbbc,
            0x3956_c25b_f348_b538,
            0x59f1_11f1_b605_d019,
            0x923f_82a4_af19_4f9b,
            0xab1c_5ed5_da6d_8118,
            0xd807_aa98_a303_0242,
            0x1283_5b01_4570_6fbe,
            0x2431_85be_4ee4_b28c,
            0x550c_7dc3_d5ff_b4e2,
            0x72be_5d74_f27b_896f,
            0x80de_b1fe_3b16_96b1,
            0x9bdc_06a7_25c7_1235,
            0xc19b_f174_cf69_2694,
            0xe49b_69c1_9ef1_4ad2,
            0xefbe_4786_384f_25e3,
            0x0fc1_9dc6_8b8c_d5b5,
            0x240c_a1cc_77ac_9c65,
            0x2de9_2c6f_592b_0275,
            0x4a74_84aa_6ea6_e483,
            0x5cb0_a9dc_bd41_fbd4,
            0x76f9_88da_8311_53b5,
            0x983e_5152_ee66_dfab,
            0xa831_c66d_2db4_3210,
            0xb003_27c8_98fb_213f,
            0xbf59_7fc7_beef_0ee4,
            0xc6e0_0bf3_3da8_8fc2,
            0xd5a7_9147_930a_a725,
            0x06ca_6351_e003_826f,
            0x1429_2967_0a0e_6e70,
            0x27b7_0a85_46d2_2ffc,
            0x2e1b_2138_5c26_c926,
            0x4d2c_6dfc_5ac4_2aed,
            0x5338_0d13_9d95_b3df,
            0x650a_7354_8baf_63de,
            0x766a_0abb_3c77_b2a8,
            0x81c2_c92e_47ed_aee6,
            0x9272_2c85_1482_353b,
            0xa2bf_e8a1_4cf1_0364,
            0xa81a_664b_bc42_3001,
            0xc24b_8b70_d0f8_9791,
            0xc76c_51a3_0654_be30,
            0xd192_e819_d6ef_5218,
            0xd699_0624_5565_a910,
            0xf40e_3585_5771_202a,
            0x106a_a070_32bb_d1b8,
            0x19a4_c116_b8d2_d0c8,
            0x1e37_6c08_5141_ab53,
            0x2748_774c_df8e_eb99,
            0x34b0_bcb5_e19b_48a8,
            0x391c_0cb3_c5c9_5a63,
            0x4ed8_aa4a_e341_8acb,
            0x5b9c_ca4f_7763_e373,
            0x682e_6ff3_d6b2_b8a3,
            0x748f_82ee_5def_b2fc,
            0x78a5_636f_4317_2f60,
            0x84c8_7814_a1f0_ab72,
            0x8cc7_0208_1a64_39ec,
            0x90be_fffa_2363_1e28,
            0xa450_6ceb_de82_bde9,
            0xbef9_a3f7_b2c6_7915,
            0xc671_78f2_e372_532b,
            0xca27_3ece_ea26_619c,
            0xd186_b8c7_21c0_c207,
            0xeada_7dd6_cde0_eb1e,
            0xf57d_4f7f_ee6e_d178,
            0x06f0_67aa_7217_6fba,
            0x0a63_7dc5_a2c8_98a6,
            0x113f_9804_bef9_0dae,
            0x1b71_0b35_131c_471b,
            0x28db_77f5_2304_7d84,
            0x32ca_ab7b_40c7_2493,
            0x3c9e_be0a_15c9_bebc,
            0x431d_67c4_9c10_0d4c,
            0x4cc5_d4be_cb3e_42b6,
            0x597f_299c_fc65_7e2a,
            0x5fcb_6fab_3ad6_faec,
            0x6c44_198c_4a47_5817,
        ];
        let mut w = [[0u64; 2]; 40];
        w[0] = [0x6162_6380_0000_0000, 0];
        w[7] = [0, 24];
        for i in 8..40 {
            let su0 = eval_sha512su0(&[val_u64x2(w[i - 8]), val_u64x2(w[i - 7])], 16);
            // W[t-7..t-6] = ext(w[i-4], w[i-3], 8) = [w[i-4][1], w[i-3][0]]
            let w_m7_m6 = [w[i - 4][1], w[i - 3][0]];
            let su1 = eval_sha512su1(&[su0, val_u64x2(w[i - 1]), val_u64x2(w_m7_m6)], 16);
            w[i] = read_u64x2(Some(&su1));
        }
        let iv: [u64; 8] = [
            0x6a09_e667_f3bc_c908,
            0xbb67_ae85_84ca_a73b,
            0x3c6e_f372_fe94_f82b,
            0xa54f_f53a_5f1d_36f1,
            0x510e_527f_ade6_82d1,
            0x9b05_688c_2b3e_6c1f,
            0x1f83_d9ab_fb41_bd6b,
            0x5be0_cd19_137e_2179,
        ];
        // ARMv8 SHA-512 state pairs in Q registers: [b,a], [d,c], [f,e], [h,g] ->
        // Actually per ARMv8 manual: q0=[b,a], q1=[d,c], q2=[f,e], q3=[h,g] (hi=even, lo=odd):
        let mut ab = [iv[1], iv[0]]; // [b, a]
        let mut cd = [iv[3], iv[2]]; // [d, c]
        let mut ef = [iv[5], iv[4]]; // [f, e]
        let mut gh = [iv[7], iv[6]]; // [h, g]
        for (i, &blk) in w.iter().enumerate() {
            // Pair of message+K words: [W[2i+1]+K[2i+1], W[2i]+K[2i]]
            let wk_hi = blk[0].wrapping_add(K[i * 2]);
            let wk_lo = blk[1].wrapping_add(K[i * 2 + 1]);
            let h_in = [gh[1].wrapping_add(wk_lo), gh[0].wrapping_add(wk_hi)];
            // m = [d, e] = [cd[0], ef[1]], n = [f, g] = [ef[0], gh[1]]
            let t1_pair = read_u64x2(Some(&eval_sha512h(
                &[
                    val_u64x2(h_in),
                    val_u64x2([ef[0], gh[1]]),
                    val_u64x2([cd[0], ef[1]]),
                ],
                16,
            )));
            let new_ef = [
                cd[0].wrapping_add(t1_pair[1]),
                cd[1].wrapping_add(t1_pair[0]),
            ];
            // h2: vd = t1_pair, vn = [c, b] = [cd[1], ab[0]], vm = [a, _] = [ab[1], 0]
            let new_ab = read_u64x2(Some(&eval_sha512h2(
                &[
                    val_u64x2(t1_pair),
                    val_u64x2([cd[1], ab[0]]),
                    val_u64x2([ab[1], 0]),
                ],
                16,
            )));
            gh = ef;
            ef = new_ef;
            cd = ab;
            ab = [new_ab[1], new_ab[0]];
        }
        let digest = [
            ab[1].wrapping_add(iv[0]),
            ab[0].wrapping_add(iv[1]),
            cd[1].wrapping_add(iv[2]),
            cd[0].wrapping_add(iv[3]),
            ef[1].wrapping_add(iv[4]),
            ef[0].wrapping_add(iv[5]),
            gh[1].wrapping_add(iv[6]),
            gh[0].wrapping_add(iv[7]),
        ];
        assert_eq!(
            digest,
            [
                0xddaf_35a1_9361_7aba,
                0xcc41_7349_ae20_4131,
                0x12e6_fa4e_89a9_7ea2,
                0x0a9e_eee6_4b55_d39a,
                0x2192_992a_274f_c1a8,
                0x36ba_3c23_a3fe_ebbd,
                0x454d_4423_643c_e80e,
                0x2a9a_c94f_a54c_a49f,
            ]
        );
    }
}
