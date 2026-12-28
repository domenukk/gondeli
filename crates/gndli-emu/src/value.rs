//! Stack-allocated arbitrary-width (`1..=64` byte) values and integer P-Code ALU ops.
//!
//! [`Value`] stores bytes internally in **little-endian magnitude order** inside an
//! inline `[u8; 64]` buffer (covering up to 512-bit AVX-512 `ZMM` registers with zero
//! heap allocation). Bytes past `len` are always zero. Conversion to and from guest
//! byte order happens strictly at [`crate::state::CpuState`] and [`crate::SoftMmu`]
//! boundaries using [`gndli_core::Endianness`].

use core::cmp::Ordering;

use gndli_core::Endianness;
use serde::{Deserialize, Serialize};

use crate::error::EmuError;

/// Maximum byte width supported inline by [`Value`] (512 bits).
pub const MAX_VALUE_BYTES: usize = 64;

/// Fixed-capacity arbitrary-width integer/bit-vector value (`1..=64` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Value {
    bytes: [u8; MAX_VALUE_BYTES],
    len: u8,
}

impl Serialize for Value {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.as_le_bytes())
    }
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw: Vec<u8> = Deserialize::deserialize(deserializer)?;
        Self::from_le_bytes(&raw).map_err(serde::de::Error::custom)
    }
}

impl Value {
    /// Construct a zero value of `len` bytes (`1..=64`, clamped if called internally).
    #[inline]
    #[must_use]
    pub const fn zero(len: u8) -> Self {
        Self {
            bytes: [0u8; MAX_VALUE_BYTES],
            len,
        }
    }

    /// Construct a validated zero value of `len` bytes (`1..=64`).
    pub fn try_zero(len: usize) -> Result<Self, EmuError> {
        validate_width(len)?;
        Ok(Self::zero(len as u8))
    }

    /// Construct a `Value` from an unsigned `u64`, zero-extending or truncating to `len` bytes.
    #[inline]
    #[must_use]
    pub fn from_u64(val: u64, len: u8) -> Self {
        let mut out = Self::zero(len);
        let src = val.to_le_bytes();
        let copy_len = usize::from(len).min(8).min(MAX_VALUE_BYTES);
        out.bytes[..copy_len].copy_from_slice(&src[..copy_len]);
        out
    }

    /// Construct a `Value` from an unsigned `u128`, zero-extending or truncating to `len` bytes.
    #[must_use]
    pub fn from_u128(val: u128, len: u8) -> Self {
        let mut out = Self::zero(len);
        let src = val.to_le_bytes();
        let copy_len = usize::from(len).min(16).min(MAX_VALUE_BYTES);
        out.bytes[..copy_len].copy_from_slice(&src[..copy_len]);
        out
    }

    /// Construct a `Value` from a signed `i128`, sign-extending or truncating to `len` bytes.
    #[must_use]
    pub fn from_i128(val: i128, len: u8) -> Self {
        let mut out = Self::zero(len);
        let src = val.to_le_bytes();
        let n = usize::from(len).min(MAX_VALUE_BYTES);
        let copy_len = n.min(16);
        out.bytes[..copy_len].copy_from_slice(&src[..copy_len]);
        if val < 0 && n > 16 {
            out.bytes[16..n].fill(0xff);
        }
        out
    }

    /// Construct a `Value` from a little-endian byte slice (`1..=64` bytes).
    #[inline]
    pub fn from_le_bytes(src: &[u8]) -> Result<Self, EmuError> {
        validate_width(src.len())?;
        let mut out = Self::zero(src.len() as u8);
        out.bytes[..src.len()].copy_from_slice(src);
        Ok(out)
    }

    /// Construct a `Value` from raw bytes encoded in `endian` order (`1..=64` bytes).
    #[inline]
    pub fn from_guest_bytes(src: &[u8], endian: Endianness) -> Result<Self, EmuError> {
        validate_width(src.len())?;
        let mut out = Self::zero(src.len() as u8);
        let n = src.len();
        match endian {
            Endianness::Little => out.bytes[..n].copy_from_slice(src),
            Endianness::Big => {
                for (i, &b) in src.iter().enumerate() {
                    out.bytes[n - 1 - i] = b;
                }
            }
        }
        Ok(out)
    }

    /// Write this value's bytes into `dst` (must have `dst.len() == self.len()`) in `endian` order.
    #[inline]
    pub fn write_guest_bytes(&self, dst: &mut [u8], endian: Endianness) {
        let n = self.len();
        debug_assert_eq!(dst.len(), n);
        match endian {
            Endianness::Little => dst.copy_from_slice(&self.bytes[..n]),
            Endianness::Big => {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = self.bytes[n - 1 - i];
                }
            }
        }
    }

    /// Width in bytes (`1..=64`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Width in bits (`8..=512`).
    #[must_use]
    pub const fn bits(&self) -> u32 {
        (self.len as u32) * 8
    }

    /// Returns `true` if `len == 0` (never true for validated values).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the active little-endian byte slice (`&bytes[..len]`).
    #[inline]
    #[must_use]
    pub fn as_le_bytes(&self) -> &[u8] {
        &self.bytes[..self.len()]
    }

    /// Borrow the active little-endian byte slice mutably.
    #[inline]
    pub fn as_le_bytes_mut(&mut self) -> &mut [u8] {
        let n = self.len();
        &mut self.bytes[..n]
    }

    /// Convert the low `min(len, 8)` bytes to `u64` (zero-extended).
    #[inline]
    #[must_use]
    pub fn as_u64(&self) -> u64 {
        let mut buf = [0u8; 8];
        let n = self.len().min(8);
        buf[..n].copy_from_slice(&self.bytes[..n]);
        u64::from_le_bytes(buf)
    }

    /// Convert the low `min(len, 16)` bytes to `u128` (zero-extended).
    #[must_use]
    pub fn as_u128(&self) -> u128 {
        let mut buf = [0u8; 16];
        let n = self.len().min(16);
        buf[..n].copy_from_slice(&self.bytes[..n]);
        u128::from_le_bytes(buf)
    }

    /// Sign-extend the value into `i128` (truncating if wider than 16 bytes).
    #[must_use]
    pub fn as_i128_signed(&self) -> i128 {
        let n = self.len();
        if n >= 16 {
            return self.as_u128() as i128;
        }
        let raw = self.as_u128();
        let shift = 128 - (n * 8);
        ((raw << shift) as i128) >> shift
    }

    /// Sign-extend the value into `i64` (truncating if wider than 8 bytes).
    #[must_use]
    pub fn as_i64_signed(&self) -> i64 {
        let n = self.len();
        if n >= 8 {
            return self.as_u64() as i64;
        }
        let raw = self.as_u64();
        let shift = 64 - (n * 8);
        ((raw << shift) as i64) >> shift
    }

    /// Return `true` if every active byte is `0`.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.as_le_bytes().iter().all(|&b| b == 0)
    }

    /// Return `true` if the most-significant bit is `1`.
    #[must_use]
    pub fn sign_bit(&self) -> bool {
        let n = self.len();
        n > 0 && (self.bytes[n - 1] & 0x80) != 0
    }

    /// Return bit `idx` (`0` = LSB); returns `false` when `idx >= self.bits()`.
    #[must_use]
    pub fn bit(&self, idx: u32) -> bool {
        let byte_idx = (idx / 8) as usize;
        if byte_idx >= self.len() {
            return false;
        }
        ((self.bytes[byte_idx] >> (idx % 8)) & 1) != 0
    }

    /// Set bit `idx` (`0` = LSB); ignores indices `>= self.bits()`.
    pub fn set_bit(&mut self, idx: u32, one: bool) {
        let byte_idx = (idx / 8) as usize;
        if byte_idx >= self.len() {
            return;
        }
        let mask = 1u8 << (idx % 8);
        if one {
            self.bytes[byte_idx] |= mask;
        } else {
            self.bytes[byte_idx] &= !mask;
        }
    }

    /// Construct a 1-byte (or `len`-byte) boolean value (`0` or `1`).
    #[must_use]
    pub fn from_bool(b: bool, len: u8) -> Self {
        Self::from_u64(u64::from(b), len)
    }

    /// Unsigned comparison of two same-width (or differing-width, zero-extended) values.
    #[must_use]
    pub fn cmp_unsigned(&self, rhs: &Self) -> Ordering {
        let n = self.len().max(rhs.len());
        for i in (0..n).rev() {
            let a = if i < self.len() { self.bytes[i] } else { 0 };
            let b = if i < rhs.len() { rhs.bytes[i] } else { 0 };
            match a.cmp(&b) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    /// Signed two's-complement comparison of two values (each at its own sign bit).
    #[must_use]
    pub fn cmp_signed(&self, rhs: &Self) -> Ordering {
        match (self.sign_bit(), rhs.sign_bit()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (a_neg, b_neg) => {
                let a_fill = if a_neg { 0xff } else { 0x00 };
                let b_fill = if b_neg { 0xff } else { 0x00 };
                let n = self.len().max(rhs.len());
                for i in (0..n).rev() {
                    let a = if i < self.len() {
                        self.bytes[i]
                    } else {
                        a_fill
                    };
                    let b = if i < rhs.len() { rhs.bytes[i] } else { b_fill };
                    match a.cmp(&b) {
                        Ordering::Equal => {}
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
        }
    }

    /// Zero-extend (or truncate) `self` to `out_len` bytes.
    #[must_use]
    pub fn zext(&self, out_len: u8) -> Self {
        let mut out = Self::zero(out_len);
        let n = self.len().min(usize::from(out_len)).min(MAX_VALUE_BYTES);
        out.bytes[..n].copy_from_slice(&self.bytes[..n]);
        out
    }

    /// Sign-extend (or truncate) `self` to `out_len` bytes.
    #[must_use]
    pub fn sext(&self, out_len: u8) -> Self {
        let mut out = Self::zero(out_len);
        let dst_n = usize::from(out_len).min(MAX_VALUE_BYTES);
        let src_n = self.len();
        let copy_n = src_n.min(dst_n);
        out.bytes[..copy_n].copy_from_slice(&self.bytes[..copy_n]);
        if self.sign_bit() && dst_n > src_n {
            out.bytes[src_n..dst_n].fill(0xff);
        }
        out
    }

    /// Wrapping addition returning `(sum, unsigned_carry)` at width `self.len()`.
    #[must_use]
    pub fn add_with_carry(&self, rhs: &Self) -> (Self, bool) {
        let n = self.len();
        let mut out = Self::zero(self.len);
        let mut carry = 0u16;
        for i in 0..n {
            let b = if i < rhs.len() { rhs.bytes[i] } else { 0 };
            let sum = u16::from(self.bytes[i]) + u16::from(b) + carry;
            out.bytes[i] = sum as u8;
            carry = sum >> 8;
        }
        (out, carry != 0)
    }

    /// Wrapping addition at width `self.len()`.
    #[must_use]
    pub fn wrapping_add(&self, rhs: &Self) -> Self {
        self.add_with_carry(rhs).0
    }

    /// Signed addition overflow (`IntSCarry`): `(!(a ^ b) & (a ^ (a + b))) >> (bits - 1) & 1`.
    #[must_use]
    pub fn scarry(&self, rhs: &Self) -> bool {
        let sum = self.wrapping_add(rhs);
        let a_s = self.sign_bit();
        let b_s = rhs.zext(self.len).sign_bit();
        let r_s = sum.sign_bit();
        (a_s == b_s) && (a_s != r_s)
    }

    /// Wrapping subtraction returning `(diff, unsigned_borrow)` at width `self.len()`.
    #[must_use]
    pub fn sub_with_borrow(&self, rhs: &Self) -> (Self, bool) {
        let n = self.len();
        let mut out = Self::zero(self.len);
        let mut borrow = 0i16;
        for i in 0..n {
            let a = i16::from(self.bytes[i]);
            let b = i16::from(if i < rhs.len() { rhs.bytes[i] } else { 0 });
            let diff = a - b - borrow;
            if diff < 0 {
                out.bytes[i] = (diff + 256) as u8;
                borrow = 1;
            } else {
                out.bytes[i] = diff as u8;
                borrow = 0;
            }
        }
        (out, borrow != 0)
    }

    /// Wrapping subtraction at width `self.len()`.
    #[must_use]
    pub fn wrapping_sub(&self, rhs: &Self) -> Self {
        self.sub_with_borrow(rhs).0
    }

    /// Signed subtraction overflow (`IntSBorrow`): `((a ^ b) & (a ^ (a - b))) >> (bits - 1) & 1`.
    #[must_use]
    pub fn sborrow(&self, rhs: &Self) -> bool {
        let diff = self.wrapping_sub(rhs);
        let a_s = self.sign_bit();
        let b_s = rhs.zext(self.len).sign_bit();
        let r_s = diff.sign_bit();
        (a_s != b_s) && (a_s != r_s)
    }

    /// Two's-complement negation (`0 - self`).
    #[must_use]
    pub fn wrapping_neg(&self) -> Self {
        Self::zero(self.len).wrapping_sub(self)
    }

    /// Bitwise NOT (`!self`).
    #[must_use]
    pub fn bitnot(&self) -> Self {
        let mut out = Self::zero(self.len);
        for i in 0..self.len() {
            out.bytes[i] = !self.bytes[i];
        }
        out
    }

    /// Bitwise XOR.
    #[must_use]
    pub fn bitxor(&self, rhs: &Self) -> Self {
        let mut out = Self::zero(self.len);
        for i in 0..self.len() {
            let b = if i < rhs.len() { rhs.bytes[i] } else { 0 };
            out.bytes[i] = self.bytes[i] ^ b;
        }
        out
    }

    /// Bitwise AND.
    #[must_use]
    pub fn bitand(&self, rhs: &Self) -> Self {
        let mut out = Self::zero(self.len);
        for i in 0..self.len() {
            let b = if i < rhs.len() { rhs.bytes[i] } else { 0 };
            out.bytes[i] = self.bytes[i] & b;
        }
        out
    }

    /// Bitwise OR.
    #[must_use]
    pub fn bitor(&self, rhs: &Self) -> Self {
        let mut out = Self::zero(self.len);
        for i in 0..self.len() {
            let b = if i < rhs.len() { rhs.bytes[i] } else { 0 };
            out.bytes[i] = self.bytes[i] | b;
        }
        out
    }

    /// Extract unsigned shift count saturating above `self.bits()` (checking high bytes).
    fn shift_amount(&self, rhs: &Self) -> u32 {
        let bits = self.bits();
        let cap = u64::from(bits);
        for &b in rhs.as_le_bytes().iter().skip(8) {
            if b != 0 {
                return bits;
            }
        }
        let low = rhs.as_u64();
        if low >= cap { bits } else { low as u32 }
    }

    /// Logical shift left (in SLEIGH P-Code, `shift >= bits` yields `0`).
    #[must_use]
    pub fn shl(&self, rhs: &Self) -> Self {
        let bits = self.bits();
        let shift = self.shift_amount(rhs);
        let mut out = Self::zero(self.len);
        if shift >= bits {
            return out;
        }
        let n = self.len();
        let byte_shift = (shift / 8) as usize;
        let bit_shift = shift % 8;
        if bit_shift == 0 {
            for i in byte_shift..n {
                out.bytes[i] = self.bytes[i - byte_shift];
            }
        } else {
            for i in byte_shift..n {
                let lo = self.bytes[i - byte_shift] << bit_shift;
                let hi = if i > byte_shift {
                    self.bytes[i - byte_shift - 1] >> (8 - bit_shift)
                } else {
                    0
                };
                out.bytes[i] = lo | hi;
            }
        }
        out
    }

    /// Logical shift right (in SLEIGH P-Code, `shift >= bits` yields `0`).
    #[must_use]
    pub fn lshr(&self, rhs: &Self) -> Self {
        let bits = self.bits();
        let shift = self.shift_amount(rhs);
        let mut out = Self::zero(self.len);
        if shift >= bits {
            return out;
        }
        let n = self.len();
        let byte_shift = (shift / 8) as usize;
        let bit_shift = shift % 8;
        if bit_shift == 0 {
            for i in 0..(n - byte_shift) {
                out.bytes[i] = self.bytes[i + byte_shift];
            }
        } else {
            for i in 0..(n - byte_shift) {
                let lo = self.bytes[i + byte_shift] >> bit_shift;
                let hi = if i + byte_shift + 1 < n {
                    self.bytes[i + byte_shift + 1] << (8 - bit_shift)
                } else {
                    0
                };
                out.bytes[i] = lo | hi;
            }
        }
        out
    }

    /// Arithmetic shift right (in SLEIGH P-Code, `shift >= bits` yields `0` or all-`1`s).
    #[must_use]
    pub fn ashr(&self, rhs: &Self) -> Self {
        let bits = self.bits();
        let shift = self.shift_amount(rhs);
        let neg = self.sign_bit();
        let n = self.len();
        let mut out = Self::zero(self.len);
        if shift >= bits {
            if neg {
                out.bytes[..n].fill(0xff);
            }
            return out;
        }
        if !neg {
            return self.lshr(rhs);
        }
        let byte_shift = (shift / 8) as usize;
        let bit_shift = shift % 8;
        for (i, slot) in out.bytes.iter_mut().enumerate().take(n) {
            let src_idx = i + byte_shift;
            let lo_byte = if src_idx < n {
                self.bytes[src_idx]
            } else {
                0xff
            };
            if bit_shift == 0 {
                *slot = lo_byte;
            } else {
                let hi_byte = if src_idx + 1 < n {
                    self.bytes[src_idx + 1]
                } else {
                    0xff
                };
                *slot = (lo_byte >> bit_shift) | (hi_byte << (8 - bit_shift));
            }
        }
        out
    }

    /// Wrapping multiplication at width `self.len()`.
    #[must_use]
    pub fn wrapping_mul(&self, rhs: &Self) -> Self {
        let n = self.len();
        if n <= 8 && rhs.len() <= 8 {
            return Self::from_u64(self.as_u64().wrapping_mul(rhs.as_u64()), self.len);
        }
        if n <= 16 && rhs.len() <= 16 {
            return Self::from_u128(self.as_u128().wrapping_mul(rhs.as_u128()), self.len);
        }
        let mut out = Self::zero(self.len);
        let rn = rhs.len();
        for i in 0..n {
            let a = u32::from(self.bytes[i]);
            if a == 0 {
                continue;
            }
            let mut carry = 0u32;
            let max_j = (n - i).min(rn);
            for j in 0..max_j {
                let prod = a * u32::from(rhs.bytes[j]) + u32::from(out.bytes[i + j]) + carry;
                out.bytes[i + j] = prod as u8;
                carry = prod >> 8;
            }
            let mut k = i + max_j;
            while carry != 0 && k < n {
                let sum = u32::from(out.bytes[k]) + carry;
                out.bytes[k] = sum as u8;
                carry = sum >> 8;
                k += 1;
            }
        }
        out
    }

    /// Unsigned division and remainder returning `None` if `rhs == 0`.
    #[must_use]
    pub fn udiv_rem(&self, rhs: &Self) -> Option<(Self, Self)> {
        let d = rhs.zext(self.len);
        if d.is_zero() {
            return None;
        }
        let n = self.len();
        if n <= 8 {
            let a = self.as_u64();
            let b = d.as_u64();
            return Some((
                Self::from_u64(a / b, self.len),
                Self::from_u64(a % b, self.len),
            ));
        }
        if n <= 16 {
            let a = self.as_u128();
            let b = d.as_u128();
            return Some((
                Self::from_u128(a / b, self.len),
                Self::from_u128(a % b, self.len),
            ));
        }
        // Binary restoring long division for 17..=64 byte operands.
        let mut q = Self::zero(self.len);
        let mut r = Self::zero(self.len);
        let total_bits = self.bits();
        for bit_idx in (0..total_bits).rev() {
            r.shl1_in_place(self.bit(bit_idx));
            if r.cmp_unsigned(&d) != Ordering::Less {
                r = r.wrapping_sub(&d);
                q.set_bit(bit_idx, true);
            }
        }
        Some((q, r))
    }

    /// Signed two's-complement division and remainder (truncated toward zero).
    ///
    /// Returns `None` on division by zero or signed overflow (`INT_MIN / -1`).
    #[must_use]
    pub fn sdiv_rem(&self, rhs: &Self) -> Option<(Self, Self)> {
        let d = rhs.sext(self.len);
        if d.is_zero() {
            return None;
        }
        if self.is_int_min() && d.is_all_ones() {
            return None;
        }
        let a_neg = self.sign_bit();
        let b_neg = d.sign_bit();
        let abs_a = if a_neg { self.wrapping_neg() } else { *self };
        let abs_b = if b_neg { d.wrapping_neg() } else { d };
        let (uq, ur) = abs_a.udiv_rem(&abs_b)?;
        let q = if a_neg ^ b_neg { uq.wrapping_neg() } else { uq };
        let r = if a_neg { ur.wrapping_neg() } else { ur };
        Some((q, r))
    }

    /// Return `true` if `self` equals the minimum signed value (`0x8000...00`).
    #[must_use]
    pub fn is_int_min(&self) -> bool {
        let n = self.len();
        if n == 0 || self.bytes[n - 1] != 0x80 {
            return false;
        }
        self.bytes[..n - 1].iter().all(|&b| b == 0)
    }

    /// Return `true` if every active byte is `0xff` (`-1` in two's complement).
    #[must_use]
    pub fn is_all_ones(&self) -> bool {
        self.as_le_bytes().iter().all(|&b| b == 0xff)
    }

    fn shl1_in_place(&mut self, carry_in: bool) {
        let mut carry = u8::from(carry_in);
        let n = self.len();
        for slot in &mut self.bytes[..n] {
            let next = (*slot >> 7) & 1;
            *slot = (*slot << 1) | carry;
            carry = next;
        }
    }

    /// Concatenate `high || low` into a value of `out_len` bytes (SLEIGH `Piece`).
    #[must_use]
    pub fn piece(high: &Self, low: &Self, out_len: u8) -> Self {
        let mut out = Self::zero(out_len);
        let dst_n = usize::from(out_len).min(MAX_VALUE_BYTES);
        let lo_n = low.len().min(dst_n);
        out.bytes[..lo_n].copy_from_slice(&low.bytes[..lo_n]);
        if lo_n < dst_n {
            let hi_n = high.len().min(dst_n - lo_n);
            out.bytes[lo_n..lo_n + hi_n].copy_from_slice(&high.bytes[..hi_n]);
        }
        out
    }

    /// Extract `out_len` bytes starting at `byte_offset` from the least-significant byte
    /// (SLEIGH `SubPiece`).
    #[must_use]
    pub fn subpiece(&self, byte_offset: u64, out_len: u8) -> Self {
        let mut out = Self::zero(out_len);
        let Ok(off) = usize::try_from(byte_offset) else {
            return out;
        };
        if off >= self.len() {
            return out;
        }
        let avail = self.len() - off;
        let copy_n = avail.min(usize::from(out_len)).min(MAX_VALUE_BYTES);
        out.bytes[..copy_n].copy_from_slice(&self.bytes[off..off + copy_n]);
        out
    }

    /// Count of `1` bits in `self`, returned as a value of `out_len` bytes.
    #[must_use]
    pub fn popcount(&self, out_len: u8) -> Self {
        let count: u64 = self
            .as_le_bytes()
            .iter()
            .map(|b| u64::from(b.count_ones()))
            .sum();
        Self::from_u64(count, out_len)
    }

    /// Count of leading `0` bits in `self`, returned as a value of `out_len` bytes.
    #[must_use]
    pub fn lzcount(&self, out_len: u8) -> Self {
        let mut count = 0u64;
        for &b in self.as_le_bytes().iter().rev() {
            if b == 0 {
                count += 8;
            } else {
                count += u64::from(b.leading_zeros());
                break;
            }
        }
        Self::from_u64(count, out_len)
    }

    /// Insert `bit_width` low bits of `src` into `self` starting at `lsb_bit` (SLEIGH `Insert`).
    #[must_use]
    pub fn insert_bits(&self, src: &Self, lsb_bit: u32, bit_width: u32) -> Self {
        let mut out = *self;
        let total = self.bits();
        let src_bits = src.bits();
        let width = bit_width.min(src_bits);
        for i in 0..width {
            let Some(dst_bit) = lsb_bit.checked_add(i) else {
                break;
            };
            if dst_bit >= total {
                break;
            }
            out.set_bit(dst_bit, src.bit(i));
        }
        out
    }

    /// Extract `bit_width` bits starting at `lsb_bit`, zero-extending to `out_len` bytes
    /// (SLEIGH `ZPull` / `Extract`).
    #[must_use]
    pub fn zpull_bits(&self, lsb_bit: u32, bit_width: u32, out_len: u8) -> Self {
        let mut out = Self::zero(out_len);
        let max_bits = out.bits();
        let width = bit_width.min(max_bits);
        for i in 0..width {
            let Some(src_bit) = lsb_bit.checked_add(i) else {
                break;
            };
            if src_bit >= self.bits() {
                break;
            }
            out.set_bit(i, self.bit(src_bit));
        }
        out
    }

    /// Extract `bit_width` bits starting at `lsb_bit`, sign-extending from the extracted
    /// top bit to `out_len` bytes (SLEIGH `SPull`).
    #[must_use]
    pub fn spull_bits(&self, lsb_bit: u32, bit_width: u32, out_len: u8) -> Self {
        let mut out = self.zpull_bits(lsb_bit, bit_width, out_len);
        let width = bit_width.min(out.bits());
        if width > 0 && out.bit(width - 1) {
            for i in width..out.bits() {
                out.set_bit(i, true);
            }
        }
        out
    }
}

/// Validate that `width` is in `1..=MAX_VALUE_BYTES`.
pub fn validate_width(width: usize) -> Result<u8, EmuError> {
    if width == 0 || width > MAX_VALUE_BYTES {
        return Err(EmuError::InvalidWidth {
            width,
            reason: format!("expected 1..={MAX_VALUE_BYTES} bytes"),
        });
    }
    Ok(width as u8)
}

/// Sign-extend an unsigned `raw` constant of `size_bytes` (`1..=8`) to `i64`.
#[must_use]
pub const fn sign_extend_u64(raw: u64, size_bytes: u32) -> i64 {
    if size_bytes == 0 || size_bytes >= 8 {
        raw as i64
    } else {
        let shift = 64 - (size_bytes * 8);
        ((raw << shift) as i64) >> shift
    }
}
