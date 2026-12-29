// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room pure-Rust LZMA1 range-coder decompressor for UPX `M_LZMA` blocks.
//!
//! Enforces strict [`MAX_UNPACK_BYTES`] output bounds, validates `(lc, lp, pb)` properties
//! (`lc <= 8`, `lp <= 4`, `pb <= 4`, `lc + lp <= 8`), uses zero `unsafe`, and never panics on
//! truncated or adversarial streams.

use crate::error::LoaderError;
use crate::upx::MAX_UNPACK_BYTES;

/// Total probability scale (`2^11 = 2048`) of the standard LZMA1 adaptive binary range coder.
const BIT_MODEL_TOTAL: u32 = 1 << NUM_BIT_MODEL_TOTAL_BITS;
/// Number of probability precision bits (`11`).
const NUM_BIT_MODEL_TOTAL_BITS: u32 = 11;
/// Initial probability value (`0.5` = `1024`).
const PROB_INIT: u16 = (BIT_MODEL_TOTAL / 2) as u16;
/// Adaptation rate shift (`5`).
const NUM_MOVE_BITS: u32 = 5;
/// Range coder renormalization threshold (`2^24`).
const TOP_VALUE: u32 = 1 << 24;
/// Number of Markov states in LZMA1 (`12`).
const NUM_STATES: usize = 12;
/// Maximum `pos_bits` parameter (`4`, yielding at most 16 position states).
const MAX_PB: u8 = 4;
/// Maximum `lit_pos_bits` parameter (`4`).
const MAX_LP: u8 = 4;
/// Maximum `lit_context_bits` parameter (`8`).
const MAX_LC: u8 = 8;
/// Maximum combined `lc + lp` permitted to bound literal coder table size (`<= 256` sub-coders).
const MAX_LC_PLUS_LP: u8 = 8;
/// Maximum encoded properties byte (`(4 * 5 + 4) * 9 + 8 = 224`).
const MAX_PROPS_BYTE: u8 = 224;
/// Number of position states cap (`1 << 4 = 16`).
const MAX_POS_STATES: usize = 1 << MAX_PB;
/// Minimum LZMA match length (`2`).
const MATCH_MIN_LEN: usize = 2;
/// Number of low length symbols (`8`).
const LEN_LOW_SYMBOLS: usize = 8;
/// Number of mid length symbols (`8`).
const LEN_MID_SYMBOLS: usize = 8;
/// Number of length-to-position-slot buckets (`4`).
const NUM_LEN_TO_POS_STATES: usize = 4;
/// Number of bits in a distance `pos_slot` (`6`).
const POS_SLOT_BITS: usize = 6;
/// First distance slot requiring extra direct/reverse bits (`4`).
const START_POS_MODEL_INDEX: usize = 4;
/// Last distance slot using the special reverse-bit tree (`13`).
const END_POS_MODEL_INDEX: usize = 14;
/// Number of distance values covered by the special reverse-bit tree (`128`).
const NUM_FULL_DISTANCES: usize = 1 << (END_POS_MODEL_INDEX / 2);
/// Number of alignment bits decoded via reverse-bit tree (`4`).
const NUM_ALIGN_BITS: usize = 4;
/// Number of low-bit coder entries (`1 << 3 = 8`).
const LEN_LOW_BITS: usize = 3;
/// Number of mid-bit coder entries (`1 << 3 = 8`).
const LEN_MID_BITS: usize = 3;
/// Number of high-bit coder entries (`1 << 8 = 256`).
const LEN_HIGH_BITS: usize = 8;
/// Size of one literal sub-coder probability array (`0x300 = 768`).
const LIT_CODER_SIZE: usize = 0x300;
/// Pre-allocation cap for the output buffer (1 MiB) to avoid large upfront allocations on bombs.
const INITIAL_OUT_CAP: usize = 1024 * 1024;
/// Number of bytes in a standard LZMA1 range-coder prologue (`0x00` + 4 big-endian code bytes).
const RAW_RC_INIT_BYTES: usize = 5;
/// Number of bytes in a UPX LZMA block header (`b0`, `b1`) plus 4 code bytes (leading `0x00` elided).
const UPX_LZMA_MIN_BYTES: usize = 6;
/// End-of-stream distance sentinel (`u32::MAX`).
const LZMA_EOS_DIST: u32 = u32::MAX;

/// Validated LZMA1 model parameters `(lc, lp, pb)`.
// PUBLIC-SDK: parameters passed to `decompress_lzma_raw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LzmaProps {
    /// Literal context bits (`0..=8`).
    pub lc: u8,
    /// Literal position bits (`0..=4`).
    pub lp: u8,
    /// Position state bits (`0..=4`).
    pub pb: u8,
}

impl LzmaProps {
    /// Construct and validate explicit `(lc, lp, pb)` parameters.
    pub fn new(lc: u8, lp: u8, pb: u8) -> Result<Self, LoaderError> {
        if lc > MAX_LC || lp > MAX_LP || pb > MAX_PB || lc.saturating_add(lp) > MAX_LC_PLUS_LP {
            return Err(LoaderError::UpxUnpack(format!(
                "invalid LZMA properties (lc={lc}, lp={lp}, pb={pb})"
            )));
        }
        Ok(Self { lc, lp, pb })
    }

    /// Decode a standard single-byte LZMA1 properties octet `(pb * 5 + lp) * 9 + lc`.
    pub fn from_byte(props: u8) -> Result<Self, LoaderError> {
        if props > MAX_PROPS_BYTE {
            return Err(LoaderError::UpxUnpack(format!(
                "invalid LZMA properties byte {props:#04x}"
            )));
        }
        let lc = props % 9;
        let rem = props / 9;
        let lp = rem % 5;
        let pb = rem / 5;
        Self::new(lc, lp, pb)
    }

    /// Encode into the standard single-byte LZMA1 properties octet.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        (self.pb * 5 + self.lp) * 9 + self.lc
    }
}

struct RangeDecoder<'a> {
    src: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(src: &'a [u8], elided_leading_zero: bool) -> Result<Self, LoaderError> {
        let mut dec = Self {
            src,
            pos: 0,
            range: u32::MAX,
            code: 0,
        };
        if !elided_leading_zero {
            let lead = dec.read_byte()?;
            if lead != 0 {
                return Err(LoaderError::UpxUnpack(format!(
                    "invalid LZMA range-coder lead byte {lead:#04x}"
                )));
            }
        }
        for _ in 0..4 {
            dec.code = (dec.code << 8) | u32::from(dec.read_byte()?);
        }
        Ok(dec)
    }

    fn read_byte(&mut self) -> Result<u8, LoaderError> {
        let Some(&b) = self.src.get(self.pos) else {
            return Err(LoaderError::UpxUnpack(
                "truncated LZMA range-coder stream".to_string(),
            ));
        };
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn normalize(&mut self) -> Result<(), LoaderError> {
        if self.range < TOP_VALUE {
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(self.read_byte()?);
        }
        Ok(())
    }

    fn decode_bit(&mut self, prob: &mut u16) -> Result<u32, LoaderError> {
        let p = u32::from(*prob);
        let bound = (self.range >> NUM_BIT_MODEL_TOTAL_BITS) * p;
        let bit = if self.code < bound {
            self.range = bound;
            *prob = (p + ((BIT_MODEL_TOTAL - p) >> NUM_MOVE_BITS)) as u16;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob = (p - (p >> NUM_MOVE_BITS)) as u16;
            1
        };
        self.normalize()?;
        Ok(bit)
    }

    fn decode_direct_bits(&mut self, count: usize) -> Result<u32, LoaderError> {
        let mut res = 0u32;
        for _ in 0..count {
            self.range >>= 1;
            let t = self.code.wrapping_sub(self.range) >> 31;
            self.code = self.code.wrapping_sub(self.range & t.wrapping_sub(1));
            res = (res << 1) | (1 - t);
            self.normalize()?;
        }
        Ok(res)
    }

    fn decode_bit_tree(&mut self, probs: &mut [u16], num_bits: usize) -> Result<u32, LoaderError> {
        let mut m = 1usize;
        for _ in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m])? as usize;
            m = (m << 1) | bit;
        }
        Ok((m - (1usize << num_bits)) as u32)
    }

    fn decode_reverse_bit_tree(
        &mut self,
        probs: &mut [u16],
        num_bits: usize,
    ) -> Result<u32, LoaderError> {
        let mut m = 1usize;
        let mut sym = 0u32;
        for i in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m])?;
            m = (m << 1) | (bit as usize);
            sym |= bit << i;
        }
        Ok(sym)
    }
}

struct LenDecoder {
    choice: u16,
    choice2: u16,
    low: [[u16; 1 << LEN_LOW_BITS]; MAX_POS_STATES],
    mid: [[u16; 1 << LEN_MID_BITS]; MAX_POS_STATES],
    high: [u16; 1 << LEN_HIGH_BITS],
}

impl LenDecoder {
    fn new() -> Self {
        Self {
            choice: PROB_INIT,
            choice2: PROB_INIT,
            low: [[PROB_INIT; 1 << LEN_LOW_BITS]; MAX_POS_STATES],
            mid: [[PROB_INIT; 1 << LEN_MID_BITS]; MAX_POS_STATES],
            high: [PROB_INIT; 1 << LEN_HIGH_BITS],
        }
    }

    fn decode(
        &mut self,
        rc: &mut RangeDecoder<'_>,
        pos_state: usize,
    ) -> Result<usize, LoaderError> {
        if rc.decode_bit(&mut self.choice)? == 0 {
            let v = rc.decode_bit_tree(&mut self.low[pos_state], LEN_LOW_BITS)?;
            return Ok(MATCH_MIN_LEN + v as usize);
        }
        if rc.decode_bit(&mut self.choice2)? == 0 {
            let v = rc.decode_bit_tree(&mut self.mid[pos_state], LEN_MID_BITS)?;
            return Ok(MATCH_MIN_LEN + LEN_LOW_SYMBOLS + v as usize);
        }
        let v = rc.decode_bit_tree(&mut self.high, LEN_HIGH_BITS)?;
        Ok(MATCH_MIN_LEN + LEN_LOW_SYMBOLS + LEN_MID_SYMBOLS + v as usize)
    }
}

const fn next_state_literal(state: usize) -> usize {
    if state < 4 {
        0
    } else if state < 10 {
        state - 3
    } else {
        state - 6
    }
}

const fn next_state_match(state: usize) -> usize {
    if state < 7 { 7 } else { 10 }
}

const fn next_state_rep(state: usize) -> usize {
    if state < 7 { 8 } else { 11 }
}

const fn next_state_short_rep(state: usize) -> usize {
    if state < 7 { 9 } else { 11 }
}

/// Decompress a UPX `M_LZMA` block (2-byte `(pb << 3 | lp, lc)` header + range-coder bytes with
/// the leading `0x00` carry byte elided) into at most `expected_len` bytes.
// PUBLIC-SDK: decodes UPX-framed `M_LZMA` compressed blocks.
pub fn decompress_upx_lzma(src: &[u8], expected_len: usize) -> Result<Vec<u8>, LoaderError> {
    if expected_len > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "requested LZMA block size {expected_len} exceeds limit {MAX_UNPACK_BYTES}"
        )));
    }
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    if src.len() < UPX_LZMA_MIN_BYTES {
        return Err(LoaderError::UpxUnpack(
            "truncated UPX LZMA header/stream".to_string(),
        ));
    }
    let pb = (src[0] >> 3) & 0x07;
    let lp = src[0] & 0x07;
    let lc = src[1];
    let props = LzmaProps::new(lc, lp, pb)?;
    decompress_inner(&src[2..], props, expected_len, true)
}

/// Decompress a raw LZMA1 stream (starting with the standard 5-byte `0x00` + BE32 range-coder
/// header, matching `lzma.FORMAT_RAW` / LZMA SDK) with explicit `props` into at most
/// `expected_len` bytes.
// PUBLIC-SDK: decodes raw LZMA1 streams with explicit `(lc, lp, pb)` properties.
pub fn decompress_lzma_raw(
    src: &[u8],
    props: LzmaProps,
    expected_len: usize,
) -> Result<Vec<u8>, LoaderError> {
    let validated = LzmaProps::new(props.lc, props.lp, props.pb)?;
    if expected_len > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "requested LZMA block size {expected_len} exceeds limit {MAX_UNPACK_BYTES}"
        )));
    }
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    if src.len() < RAW_RC_INIT_BYTES {
        return Err(LoaderError::UpxUnpack(
            "truncated raw LZMA1 range-coder prologue".to_string(),
        ));
    }
    decompress_inner(src, validated, expected_len, false)
}

fn decompress_inner(
    src: &[u8],
    props: LzmaProps,
    expected_len: usize,
    elided_leading_zero: bool,
) -> Result<Vec<u8>, LoaderError> {
    let mut rc = RangeDecoder::new(src, elided_leading_zero)?;
    let pos_mask = (1usize << props.pb) - 1;
    let lp_mask = (1usize << props.lp) - 1;
    let lc_shift = 8u32 - u32::from(props.lc);
    let num_lit_coders = 1usize << (usize::from(props.lc) + usize::from(props.lp));

    let mut lit_probs = vec![PROB_INIT; num_lit_coders * LIT_CODER_SIZE];
    let mut is_match = [[PROB_INIT; MAX_POS_STATES]; NUM_STATES];
    let mut is_rep = [PROB_INIT; NUM_STATES];
    let mut is_rep_g0 = [PROB_INIT; NUM_STATES];
    let mut is_rep_g1 = [PROB_INIT; NUM_STATES];
    let mut is_rep_g2 = [PROB_INIT; NUM_STATES];
    let mut is_rep0_long = [[PROB_INIT; MAX_POS_STATES]; NUM_STATES];
    let mut pos_slot_dec = [[PROB_INIT; 1 << POS_SLOT_BITS]; NUM_LEN_TO_POS_STATES];
    let mut pos_dec = [PROB_INIT; NUM_FULL_DISTANCES];
    let mut align_dec = [PROB_INIT; 1 << NUM_ALIGN_BITS];
    let mut match_len_dec = LenDecoder::new();
    let mut rep_len_dec = LenDecoder::new();

    let mut out = Vec::with_capacity(expected_len.min(INITIAL_OUT_CAP));
    let mut state = 0usize;
    let mut rep = [0u32; 4];

    while out.len() < expected_len {
        let pos_state = out.len() & pos_mask;
        if rc.decode_bit(&mut is_match[state][pos_state])? == 0 {
            let prev_byte = out.last().copied().unwrap_or(0);
            let lit_state =
                ((out.len() & lp_mask) << props.lc) | (usize::from(prev_byte) >> lc_shift);
            let probs =
                &mut lit_probs[lit_state * LIT_CODER_SIZE..(lit_state + 1) * LIT_CODER_SIZE];
            let mut symbol = 1usize;
            if state >= 7 {
                let dist = (rep[0] as usize).saturating_add(1);
                let mut match_byte = if dist <= out.len() {
                    out[out.len() - dist]
                } else {
                    0
                };
                while symbol < 0x100 {
                    let match_bit = usize::from((match_byte >> 7) & 1);
                    match_byte <<= 1;
                    let idx = ((1 + match_bit) << 8) + symbol;
                    let bit = rc.decode_bit(&mut probs[idx])? as usize;
                    symbol = (symbol << 1) | bit;
                    if match_bit != bit {
                        break;
                    }
                }
            }
            while symbol < 0x100 {
                let bit = rc.decode_bit(&mut probs[symbol])? as usize;
                symbol = (symbol << 1) | bit;
            }
            out.push((symbol - 0x100) as u8);
            state = next_state_literal(state);
            continue;
        }

        let len = if rc.decode_bit(&mut is_rep[state])? != 0 {
            if rc.decode_bit(&mut is_rep_g0[state])? == 0 {
                if rc.decode_bit(&mut is_rep0_long[state][pos_state])? == 0 {
                    state = next_state_short_rep(state);
                    1usize
                } else {
                    state = next_state_rep(state);
                    rep_len_dec.decode(&mut rc, pos_state)?
                }
            } else {
                let dist = if rc.decode_bit(&mut is_rep_g1[state])? == 0 {
                    rep[1]
                } else if rc.decode_bit(&mut is_rep_g2[state])? == 0 {
                    let d = rep[2];
                    rep[2] = rep[1];
                    d
                } else {
                    let d = rep[3];
                    rep[3] = rep[2];
                    rep[2] = rep[1];
                    d
                };
                rep[1] = rep[0];
                rep[0] = dist;
                state = next_state_rep(state);
                rep_len_dec.decode(&mut rc, pos_state)?
            }
        } else {
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            let match_len = match_len_dec.decode(&mut rc, pos_state)?;
            state = next_state_match(state);
            let len_state = (match_len - MATCH_MIN_LEN).min(NUM_LEN_TO_POS_STATES - 1);
            let pos_slot =
                rc.decode_bit_tree(&mut pos_slot_dec[len_state], POS_SLOT_BITS)? as usize;
            let dist = if pos_slot < START_POS_MODEL_INDEX {
                pos_slot as u32
            } else {
                let num_direct = (pos_slot >> 1) - 1;
                let base = (2 | (pos_slot & 1)) << num_direct;
                if pos_slot < END_POS_MODEL_INDEX {
                    let tree_off = base - pos_slot;
                    let tree_end = tree_off + (1usize << num_direct);
                    let rev =
                        rc.decode_reverse_bit_tree(&mut pos_dec[tree_off..tree_end], num_direct)?;
                    (base as u32).wrapping_add(rev)
                } else {
                    let hi = rc.decode_direct_bits(num_direct - NUM_ALIGN_BITS)?;
                    let lo = rc.decode_reverse_bit_tree(&mut align_dec, NUM_ALIGN_BITS)?;
                    (base as u32)
                        .wrapping_add(hi << NUM_ALIGN_BITS)
                        .wrapping_add(lo)
                }
            };
            if dist == LZMA_EOS_DIST {
                break;
            }
            rep[0] = dist;
            match_len
        };

        let distance = (rep[0] as usize).checked_add(1).ok_or_else(|| {
            LoaderError::UpxUnpack("LZMA back-reference distance overflow".to_string())
        })?;
        if distance > out.len() {
            return Err(LoaderError::UpxUnpack(format!(
                "LZMA back-reference distance {distance} exceeds output length {}",
                out.len()
            )));
        }
        let end = out
            .len()
            .checked_add(len)
            .ok_or_else(|| LoaderError::UpxUnpack("LZMA output length overflow".to_string()))?;
        if end > expected_len || end > MAX_UNPACK_BYTES {
            return Err(LoaderError::UpxUnpack(format!(
                "LZMA match overflows expected output length ({expected_len} bytes)"
            )));
        }
        for _ in 0..len {
            let b = out[out.len() - distance];
            out.push(b);
        }
    }
    Ok(out)
}
