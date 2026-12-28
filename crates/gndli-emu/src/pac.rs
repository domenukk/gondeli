// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room AArch64 `FEAT_PAC` (`QARMA5-64` and `QARMA3-64`) pointer-authentication helpers.
//!
//! Implements the public 64-bit tweakable block cipher QARMA-64 with S-box `sigma_0` and
//! diffusion matrix `M_{4,2}` (Avanzi, IACR ToSC 2017) for both `r = 5` (`FEAT_PACQARMA5`)
//! and `r = 3` (`FEAT_PACQARMA3`), plus pointer signing (`PACIA`/`PACIB`/`PACDA`/`PACDB`),
//! generic authentication (`PACGA`), authentication (`AUTIA`/`AUTIB`/`AUTDA`/`AUTDB`), and
//! stripping (`XPACI`/`XPACD`).

use serde::{Deserialize, Serialize};

/// Pseudo-reflector key tweak constant `alpha` (hex digits of `sqrt(2)` fractional part).
const QARMA_ALPHA: u64 = 0xc0ac_29b7_c97c_50dd;

/// Round constants `c[0..8]` (hex digits of `pi - 3`, `c[0] = 0`).
const ROUND_CONSTANTS: [u64; 8] = [
    0x0000_0000_0000_0000,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
    0x4528_21e6_38d0_1377,
    0xbe54_66cf_34e9_0c6c,
    0x3f84_d5b5_b547_0917,
    0x9216_d5d9_8979_fb1b,
];

/// Involutory 4-bit S-box `sigma_0` used by `FEAT_PACQARMA5` and `FEAT_PACQARMA3`.
const SBOX_0: [u8; 16] = [0, 14, 2, 10, 9, 15, 8, 11, 6, 4, 3, 7, 13, 12, 1, 5];

/// Cell permutation `tau` mapping nibble positions in forward rounds.
const CELL_SHUFFLE: [usize; 16] = [0, 11, 6, 13, 10, 1, 12, 7, 5, 14, 3, 8, 15, 4, 9, 2];

/// Inverse cell permutation `tau^-1` for backward rounds.
const CELL_SHUFFLE_INV: [usize; 16] = [0, 5, 15, 10, 13, 8, 2, 7, 11, 14, 4, 1, 6, 3, 9, 12];

/// Tweak cell permutation `h`.
const TWEAK_SHUFFLE: [usize; 16] = [6, 5, 14, 15, 0, 1, 2, 3, 7, 12, 13, 4, 8, 9, 10, 11];

/// Inverse tweak cell permutation `h^-1`.
const TWEAK_SHUFFLE_INV: [usize; 16] = [4, 5, 6, 7, 11, 1, 0, 8, 12, 13, 14, 15, 9, 10, 2, 3];

/// Bitmask of tweak cells updated by the 4-bit LFSR `omega` (`{0, 1, 3, 4, 8, 11, 13}`).
const TWEAK_LFSR_MASK: u16 =
    (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 8) | (1 << 11) | (1 << 13);

/// Pointer authentication algorithm variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PacAlgorithm {
    /// 5-round QARMA-64-`sigma_0` (`FEAT_PACQARMA5`).
    #[default]
    Qarma5,
    /// 3-round QARMA-64-`sigma_0` (`FEAT_PACQARMA3`).
    Qarma3,
}

impl PacAlgorithm {
    /// Return the round parameter `r` (`5` for QARMA5, `3` for QARMA3).
    #[inline]
    #[must_use]
    pub const fn rounds(self) -> usize {
        match self {
            Self::Qarma5 => 5,
            Self::Qarma3 => 3,
        }
    }
}

/// 128-bit pointer-authentication key pair (`hi` = `AP*KeyHi_EL1`, `lo` = `AP*KeyLo_EL1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PacKey {
    /// Upper 64 bits (`w0` whitening key / `AP*KeyHi_EL1`).
    pub hi: u64,
    /// Lower 64 bits (`k0` core key / `AP*KeyLo_EL1`).
    pub lo: u64,
}

impl PacKey {
    /// Construct a [`PacKey`] from `(hi, lo)` 64-bit halves.
    #[must_use]
    pub const fn new(hi: u64, lo: u64) -> Self {
        Self { hi, lo }
    }
}

/// Architectural key bank holding the five `FEAT_PAC` 128-bit keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PacKeys {
    /// Instruction pointer key A (`APIAKey`).
    pub apia: PacKey,
    /// Instruction pointer key B (`APIBKey`).
    pub apib: PacKey,
    /// Data pointer key A (`APDAKey`).
    pub apda: PacKey,
    /// Data pointer key B (`APDBKey`).
    pub apdb: PacKey,
    /// Generic authentication key (`APGAKey`).
    pub apga: PacKey,
}

/// Translation-geometry settings governing which upper pointer bits carry the PAC field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PacConfig {
    /// Underlying QARMA round variant (`Qarma5` or `Qarma3`).
    pub algorithm: PacAlgorithm,
    /// Lowest bit index occupied by the PAC field (`64 - TxSZ`, clamped to `0..=52`; default `48`).
    pub bottom_pac_bit: u8,
    /// When `true`, data pointers preserve the top-byte tag (`bits[63:56]`) and store PAC in
    /// `bits[54:bottom_pac_bit]`.
    pub tbi_data: bool,
    /// When `true`, instruction pointers preserve `bits[63:56]` and store PAC in
    /// `bits[54:bottom_pac_bit]`.
    pub tbi_inst: bool,
}

impl Default for PacConfig {
    fn default() -> Self {
        Self {
            algorithm: PacAlgorithm::Qarma5,
            bottom_pac_bit: 48,
            tbi_data: false,
            tbi_inst: false,
        }
    }
}

impl PacConfig {
    #[inline]
    const fn top_bit(self, is_data: bool) -> u32 {
        let tbi = if is_data {
            self.tbi_data
        } else {
            self.tbi_inst
        };
        if tbi { 55 } else { 63 }
    }

    #[inline]
    const fn bottom_bit(self) -> u32 {
        let b = self.bottom_pac_bit as u32;
        if b > 52 { 52 } else { b }
    }
}

/// Per-vCPU pointer-authentication state (keys + geometry configuration).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PacState {
    /// Architectural 128-bit `FEAT_PAC` keys.
    pub keys: PacKeys,
    /// Active PAC field geometry and QARMA variant.
    pub config: PacConfig,
}

struct QarmaSchedule {
    w0: u64,
    w1: u64,
    k0: u64,
    k1: u64,
}

/// Compute the 64-bit QARMA-64-`sigma_0` encryption of `plaintext` under `tweak` and `key`
/// using `algorithm` (`r = 5` for QARMA5, `r = 3` for QARMA3).
#[must_use]
pub fn qarma64(plaintext: u64, tweak: u64, key: PacKey, algorithm: PacAlgorithm) -> u64 {
    let w0 = key.hi;
    let w1 = w0.rotate_right(1) ^ (w0 >> 63);
    let sched = QarmaSchedule {
        w0,
        w1,
        k0: key.lo,
        k1: key.lo,
    };
    qarma64_with_schedule(plaintext, tweak, sched, algorithm.rounds())
}

fn qarma64_with_schedule(plaintext: u64, tweak: u64, sched: QarmaSchedule, r: usize) -> u64 {
    let QarmaSchedule { w0, w1, k0, k1 } = sched;

    let mut state = plaintext ^ w0;
    let mut t = tweak;

    // Forward rounds `0..=r-1`.
    for &rc in &ROUND_CONSTANTS[..r] {
        state ^= k0 ^ t ^ rc;
        if rc != 0 {
            state = mix_columns(shuffle_cells(state, &CELL_SHUFFLE));
        }
        state = sub_cells(state);
        t = update_tweak_fwd(t);
    }

    // Central pseudo-reflector (round `r` forward, middle `M`, round `r` backward).
    state ^= w1 ^ t;
    state = mix_columns(shuffle_cells(state, &CELL_SHUFFLE));
    state = sub_cells(state);

    state = shuffle_cells(state, &CELL_SHUFFLE);
    state = mix_columns(state);
    state ^= k1;
    state = shuffle_cells(state, &CELL_SHUFFLE_INV);

    state = sub_cells(state);
    state = shuffle_cells(mix_columns(state), &CELL_SHUFFLE_INV);
    state ^= w0 ^ t;

    // Backward rounds `r-1..=0`.
    let k_back = k0 ^ QARMA_ALPHA;
    for i in (0..r).rev() {
        t = update_tweak_bwd(t);
        state = sub_cells(state);
        if i != 0 {
            state = shuffle_cells(mix_columns(state), &CELL_SHUFFLE_INV);
        }
        state ^= k_back ^ t ^ ROUND_CONSTANTS[i];
    }

    state ^ w1
}

/// Strip the PAC field from `ptr`, restoring canonical sign-extension of bit 55 (preserving the
/// top-byte tag when TBI is enabled for instruction/data pointers).
#[must_use]
pub const fn strip_pac(ptr: u64, is_data: bool, cfg: PacConfig) -> u64 {
    let bottom = cfg.bottom_bit();
    let top = cfg.top_bit(is_data);
    let pac_mask = pac_field_mask(bottom, top);
    if (ptr & (1u64 << 55)) != 0 {
        ptr | pac_mask
    } else {
        ptr & !pac_mask
    }
}

/// Sign `ptr` with `modifier` and `key`, inserting the authentication code into the upper PAC
/// bits (leaving bit 55 intact and preserving `bits[63:56]` when TBI is enabled).
///
/// If the incoming pointer's PAC bits are not canonical (not all equal to bit 55), flips bit
/// `top_bit` of the generated PAC so subsequent authentication rejects the corrupted pointer.
#[must_use]
pub fn add_pac(ptr: u64, modifier: u64, key: PacKey, is_data: bool, cfg: PacConfig) -> u64 {
    let bottom = cfg.bottom_bit();
    let top = cfg.top_bit(is_data);
    let pac_mask = pac_field_mask(bottom, top);
    let ext_one = (ptr & (1u64 << 55)) != 0;
    let ext_ptr = if ext_one {
        ptr | pac_mask
    } else {
        ptr & !pac_mask
    };
    let mut pac = qarma64(ext_ptr, modifier, key, cfg.algorithm);
    let canonical = if ext_one {
        (ptr & pac_mask) == pac_mask
    } else {
        (ptr & pac_mask) == 0
    };
    if !canonical {
        // Corrupt the top-most PAC bit (below bit 55 if TBI is enabled).
        let flip_bit = if top == 55 { 54 } else { 63 };
        pac ^= 1u64 << flip_bit;
    }
    (ptr & !pac_mask) | (pac & pac_mask)
}

/// Authenticate `ptr` with `modifier` and `key`.
///
/// Returns the canonical stripped pointer on success. On mismatch, places the 2-bit `error_code`
/// (`0b01` for A-keys, `0b10` for B-keys) into `bits[54:53]` so dereferencing faults cleanly.
#[must_use]
pub fn auth_pac(
    ptr: u64,
    modifier: u64,
    key: PacKey,
    is_data: bool,
    error_code: u8,
    cfg: PacConfig,
) -> u64 {
    let bottom = cfg.bottom_bit();
    let top = cfg.top_bit(is_data);
    let pac_mask = pac_field_mask(bottom, top);
    let ext_one = (ptr & (1u64 << 55)) != 0;
    let original = if ext_one {
        ptr | pac_mask
    } else {
        ptr & !pac_mask
    };
    let expected = qarma64(original, modifier, key, cfg.algorithm);
    if (ptr & pac_mask) == (expected & pac_mask) {
        original
    } else {
        let code = u64::from(error_code & 0b11);
        (original & !(0b11u64 << 53)) | (code << 53)
    }
}

/// Compute `PACIA` (`add_pac` with `APIAKey`).
#[must_use]
pub fn pacia(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    add_pac(ptr, modifier, state.keys.apia, false, state.config)
}

/// Compute `PACIB` (`add_pac` with `APIBKey`).
#[must_use]
pub fn pacib(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    add_pac(ptr, modifier, state.keys.apib, false, state.config)
}

/// Compute `PACDA` (`add_pac` with `APDAKey`).
#[must_use]
pub fn pacda(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    add_pac(ptr, modifier, state.keys.apda, true, state.config)
}

/// Compute `PACDB` (`add_pac` with `APDBKey`).
#[must_use]
pub fn pacdb(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    add_pac(ptr, modifier, state.keys.apdb, true, state.config)
}

/// Compute `AUTIA` (`auth_pac` with `APIAKey`, error code `0b01`).
#[must_use]
pub fn autia(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    auth_pac(ptr, modifier, state.keys.apia, false, 0b01, state.config)
}

/// Compute `AUTIB` (`auth_pac` with `APIBKey`, error code `0b10`).
#[must_use]
pub fn autib(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    auth_pac(ptr, modifier, state.keys.apib, false, 0b10, state.config)
}

/// Compute `AUTDA` (`auth_pac` with `APDAKey`, error code `0b01`).
#[must_use]
pub fn autda(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    auth_pac(ptr, modifier, state.keys.apda, true, 0b01, state.config)
}

/// Compute `AUTDB` (`auth_pac` with `APDBKey`, error code `0b10`).
#[must_use]
pub fn autdb(ptr: u64, modifier: u64, state: &PacState) -> u64 {
    auth_pac(ptr, modifier, state.keys.apdb, true, 0b10, state.config)
}

/// Compute `PACGA` (upper 32 bits of QARMA-64 over `(operand1, operand2)` with `APGAKey`,
/// lower 32 bits zero).
#[must_use]
pub fn pacga(operand1: u64, operand2: u64, state: &PacState) -> u64 {
    qarma64(operand1, operand2, state.keys.apga, state.config.algorithm) & 0xffff_ffff_0000_0000
}

/// Compute `XPACI` (strip PAC bits from an instruction pointer).
#[must_use]
pub const fn xpaci(ptr: u64, state: &PacState) -> u64 {
    strip_pac(ptr, false, state.config)
}

/// Compute `XPACD` (strip PAC bits from a data pointer).
#[must_use]
pub const fn xpacd(ptr: u64, state: &PacState) -> u64 {
    strip_pac(ptr, true, state.config)
}

/// Try to evaluate an AArch64 `FEAT_PAC` SLEIGH `CALLOTHER` userop, returning `Some(result)`
/// when `name` matches a supported PAC userop.
#[must_use]
pub fn try_eval_pac_userop(name: &str, arg0: u64, arg1: u64, state: &PacState) -> Option<u64> {
    match name {
        "pacia" | "PACIA" => Some(pacia(arg0, arg1, state)),
        "paciza" | "PACIZA" => Some(pacia(arg0, 0, state)),
        "pacib" | "PACIB" => Some(pacib(arg0, arg1, state)),
        "pacizb" | "PACIZB" => Some(pacib(arg0, 0, state)),
        "pacda" | "PACDA" => Some(pacda(arg0, arg1, state)),
        "pacdza" | "PACDZA" => Some(pacda(arg0, 0, state)),
        "pacdb" | "PACDB" => Some(pacdb(arg0, arg1, state)),
        "pacdzb" | "PACDZB" => Some(pacdb(arg0, 0, state)),
        "pacga" | "PACGA" => Some(pacga(arg0, arg1, state)),
        "AuthIA" | "AUTIA" => Some(autia(arg0, arg1, state)),
        "AuthIB" | "AUTIB" => Some(autib(arg0, arg1, state)),
        "AuthDA" | "AUTDA" => Some(autda(arg0, arg1, state)),
        "AuthDB" | "AUTDB" => Some(autdb(arg0, arg1, state)),
        "xpac" => Some(strip_pac(arg0, arg1 != 0, state.config)),
        "xpaci" | "XPACI" => Some(xpaci(arg0, state)),
        "xpacd" | "XPACD" => Some(xpacd(arg0, state)),
        _ => None,
    }
}

#[inline]
const fn pac_field_mask(bottom: u32, top: u32) -> u64 {
    let span = top - bottom + 1;
    let full = if span >= 64 {
        u64::MAX
    } else {
        ((1u64 << span) - 1) << bottom
    };
    full & !(1u64 << 55)
}

#[inline]
const fn get_nibble(x: u64, idx: usize) -> u8 {
    ((x >> ((15 - idx) * 4)) & 0x0f) as u8
}

#[inline]
const fn set_nibble(val: u8, idx: usize) -> u64 {
    (val as u64) << ((15 - idx) * 4)
}

#[inline]
const fn rol4(v: u8, n: u32) -> u8 {
    let v = v & 0x0f;
    ((v << n) | (v >> (4 - n))) & 0x0f
}

#[inline]
fn sub_cells(state: u64) -> u64 {
    let mut out = 0u64;
    for i in 0..16 {
        let nib = usize::from(get_nibble(state, i));
        out |= set_nibble(SBOX_0[nib], i);
    }
    out
}

#[inline]
fn shuffle_cells(state: u64, perm: &[usize; 16]) -> u64 {
    let mut out = 0u64;
    for (dst, &src) in perm.iter().enumerate() {
        out |= set_nibble(get_nibble(state, src), dst);
    }
    out
}

#[inline]
fn mix_columns(state: u64) -> u64 {
    let mut out = 0u64;
    for col in 0..4 {
        let a = get_nibble(state, col);
        let b = get_nibble(state, col + 4);
        let c = get_nibble(state, col + 8);
        let d = get_nibble(state, col + 12);
        let o0 = rol4(b, 1) ^ rol4(c, 2) ^ rol4(d, 1);
        let o1 = rol4(a, 1) ^ rol4(c, 1) ^ rol4(d, 2);
        let o2 = rol4(a, 2) ^ rol4(b, 1) ^ rol4(d, 1);
        let o3 = rol4(a, 1) ^ rol4(b, 2) ^ rol4(c, 1);
        out |= set_nibble(o0, col)
            | set_nibble(o1, col + 4)
            | set_nibble(o2, col + 8)
            | set_nibble(o3, col + 12);
    }
    out
}

#[inline]
fn update_tweak_fwd(tweak: u64) -> u64 {
    let mut out = 0u64;
    for (dst, &src) in TWEAK_SHUFFLE.iter().enumerate() {
        let mut nib = get_nibble(tweak, src);
        if (TWEAK_LFSR_MASK & (1u16 << dst)) != 0 {
            let b0 = nib & 1;
            let b1 = (nib >> 1) & 1;
            nib = ((b0 ^ b1) << 3) | (nib >> 1);
        }
        out |= set_nibble(nib, dst);
    }
    out
}

#[inline]
fn update_tweak_bwd(tweak: u64) -> u64 {
    let mut out = 0u64;
    for (dst, &src) in TWEAK_SHUFFLE_INV.iter().enumerate() {
        let mut nib = get_nibble(tweak, src);
        if (TWEAK_LFSR_MASK & (1u16 << src)) != 0 {
            let b3 = (nib >> 3) & 1;
            let b0 = nib & 1;
            nib = ((nib << 1) & 0x0e) | (b3 ^ b0);
        }
        out |= set_nibble(nib, dst);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qarma5_matches_avanzi_official_vector() {
        let key = PacKey::new(0x84be_85ce_9804_e94b, 0xec28_02d4_e0a4_88e9);
        let pt = 0xfb62_3599_da6e_8127;
        let tweak = 0x477d_469d_ec0b_8762;
        assert_eq!(
            qarma64(pt, tweak, key, PacAlgorithm::Qarma5),
            0x3ee9_9a6c_82af_0c38
        );
    }

    #[test]
    fn qarma_tweak_and_mix_are_invertible() {
        let t = 0x0123_4567_89ab_cdef;
        assert_eq!(update_tweak_bwd(update_tweak_fwd(t)), t);
        assert_eq!(mix_columns(mix_columns(t)), t);
        assert_eq!(sub_cells(sub_cells(t)), t);
        assert_eq!(
            shuffle_cells(shuffle_cells(t, &CELL_SHUFFLE), &CELL_SHUFFLE_INV),
            t
        );
        // QARMA decryption equals encryption with swapped `(w1, w0)`, `k0 ^ alpha`, `M(k0)`.
        for alg in [PacAlgorithm::Qarma5, PacAlgorithm::Qarma3] {
            let key = PacKey::new(0x84be_85ce_9804_e94b, 0xec28_02d4_e0a4_88e9);
            let pt = 0xfb62_3599_da6e_8127;
            let tweak = 0x477d_469d_ec0b_8762;
            let ct = qarma64(pt, tweak, key, alg);
            let w1 = key.hi.rotate_right(1) ^ (key.hi >> 63);
            let dec = QarmaSchedule {
                w0: w1,
                w1: key.hi,
                k0: key.lo ^ QARMA_ALPHA,
                k1: mix_columns(key.lo),
            };
            assert_eq!(qarma64_with_schedule(ct, tweak, dec, alg.rounds()), pt);
        }
    }

    #[test]
    fn pac_sign_auth_strip_roundtrip_and_tamper() {
        let mut state = PacState::default();
        state.keys.apia = PacKey::new(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
        state.keys.apda = PacKey::new(0xaaaa_bbbb_cccc_dddd, 0x0102_0304_0506_0708);
        state.keys.apga = PacKey::new(0xdead_beef_cafe_babe, 0x1234_5678_9abc_def0);

        for &alg in &[PacAlgorithm::Qarma5, PacAlgorithm::Qarma3] {
            for &tbi in &[false, true] {
                state.config.algorithm = alg;
                state.config.tbi_inst = tbi;
                state.config.tbi_data = tbi;

                let user_ptr = if tbi {
                    0xab00_0000_0040_1234
                } else {
                    0x0000_0000_0040_1234
                };
                let kern_ptr = if tbi {
                    0x55ff_ffff_8000_4000
                } else {
                    0xffff_ffff_8000_4000
                };
                let sp = 0x0000_7fff_ffff_e000;

                for ptr in [user_ptr, kern_ptr] {
                    let signed_i = pacia(ptr, sp, &state);
                    assert_ne!(signed_i, ptr);
                    if tbi {
                        assert_eq!(signed_i >> 56, ptr >> 56);
                    }
                    assert_eq!(xpaci(signed_i, &state), ptr);
                    assert_eq!(autia(signed_i, sp, &state), ptr);
                    // Wrong modifier corrupts bits [54:53] with 0b01.
                    let bad = autia(signed_i, sp ^ 0x10, &state);
                    assert_ne!(bad, ptr);
                    assert_eq!((bad >> 53) & 0b11, 0b01);

                    let signed_d = pacda(ptr, sp, &state);
                    assert_eq!(xpacd(signed_d, &state), ptr);
                    assert_eq!(autda(signed_d, sp, &state), ptr);
                    // Tampered PAC fails.
                    let tampered = signed_d ^ (1u64 << 49);
                    assert_ne!(autda(tampered, sp, &state), ptr);
                }

                // Non-canonical input pointer is tagged with an invalid PAC.
                let non_canon = user_ptr ^ (1u64 << 50);
                let signed_bad = pacia(non_canon, sp, &state);
                assert_ne!(autia(signed_bad, sp, &state), xpaci(non_canon, &state));

                // PACGA produces only upper 32 bits.
                let ga = pacga(0x1234, 0x5678, &state);
                assert_eq!(ga & 0xffff_ffff, 0);
                assert_ne!(ga, 0);
            }
        }
    }

    #[test]
    fn bottom_pac_bit_clamps_to_52_avoiding_error_code_collision() {
        let mut state = PacState::default();
        state.keys.apia = PacKey::new(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
        let cfg52 = PacConfig {
            algorithm: PacAlgorithm::Qarma5,
            bottom_pac_bit: 52,
            tbi_data: true,
            tbi_inst: true,
        };
        assert_eq!(cfg52.bottom_bit(), 52);
        for raw in [52u8, 53, 54, 60, 255] {
            for &tbi in &[false, true] {
                let cfg = PacConfig {
                    algorithm: PacAlgorithm::Qarma5,
                    bottom_pac_bit: raw,
                    tbi_data: tbi,
                    tbi_inst: tbi,
                };
                assert_eq!(cfg.bottom_bit(), 52);
                state.config = cfg;
                let base_cfg = PacConfig {
                    tbi_data: tbi,
                    tbi_inst: tbi,
                    ..cfg52
                };
                // Bit 53 must be treated as part of the PAC field, never a VA payload bit.
                let dirty_b53 = (1u64 << 53) | 0x0000_0000_0040_1000;
                assert_eq!(
                    strip_pac(dirty_b53, false, cfg),
                    strip_pac(dirty_b53, false, base_cfg)
                );
                assert_eq!(strip_pac(dirty_b53, false, cfg) & (0b111u64 << 52), 0);
                let canon = 0x0000_0000_0040_1000;
                let signed = pacia(canon, 0x1234, &state);
                assert_eq!(autia(signed, 0x1234, &state), canon);
                let bad_a = autia(signed, 0x5678, &state);
                assert_ne!(bad_a, canon);
                assert_eq!((bad_a >> 53) & 0b11, 0b01);
                let bad_b = autib(signed, 0x5678, &state);
                assert_ne!(bad_b, canon);
                assert_eq!((bad_b >> 53) & 0b11, 0b10);
            }
        }
    }
}
