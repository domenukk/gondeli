//! Dynamic SLEIGH context register fields and `ContextState` bit operations.
//!
//! `ContextState` stores up to 16 bytes (128 bits) of decoder mode state
//! (covering all Wave 1 ISAs as well as 12-byte targets such as PA-RISC and
//! Hexagon). Bytes map directly to `words` in little-endian lane order:
//! byte `b` sits at `words[b / 4]` bits `(b % 4) * 8 .. +8`, so bit index `i`
//! (`0..128`) lives at byte `i / 8`, mask `1 << (i % 8)`.
//!
//! Within a single SLEIGH context field `(low_bit, high_bit)` (inclusive),
//! SLEIGH treats the context register as big-endian: `low_bit` is the field's
//! most-significant bit and `high_bit` is its least-significant bit. For
//! example, in x86-64 `addrsize=(4,5)` with value `2` (`0b10`) sets bit 4 to
//! `1` and bit 5 to `0`, matching the overlapping alias `bit64=(4,4)`.

use serde::{Deserialize, Serialize};

use crate::error::SleighError;

/// Maximum context register size supported by [`ContextState`], in bytes.
pub const MAX_CONTEXT_BYTES: usize = 16;

/// Maximum context register size supported by [`ContextState`], in bits.
pub const MAX_CONTEXT_BITS: u8 = 128;

/// Compact ISA decoder mode state (e.g. ARM `TMode`, x86 `longMode`/`addrsize`/`opsize`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct ContextState {
    /// Four 32-bit lanes encoding up to 16 context bytes in deterministic layout.
    pub words: [u32; 4],
}

impl ContextState {
    /// Zero-initialized context state.
    pub const ZERO: Self = Self { words: [0; 4] };

    /// Constructs a `ContextState` from raw 32-bit words.
    pub const fn from_words(words: [u32; 4]) -> Self {
        Self { words }
    }

    /// Returns `true` if every bit is zero.
    pub const fn is_zero(self) -> bool {
        self.words[0] == 0 && self.words[1] == 0 && self.words[2] == 0 && self.words[3] == 0
    }

    /// Encodes `self` into 16 canonical context bytes (matching `words[i].to_le_bytes()`).
    pub const fn to_bytes(self) -> [u8; MAX_CONTEXT_BYTES] {
        let w0 = self.words[0].to_le_bytes();
        let w1 = self.words[1].to_le_bytes();
        let w2 = self.words[2].to_le_bytes();
        let w3 = self.words[3].to_le_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
            w3[0], w3[1], w3[2], w3[3],
        ]
    }

    /// Decodes a `ContextState` from up to 16 canonical context bytes (zero-padded).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SleighError> {
        if bytes.len() > MAX_CONTEXT_BYTES {
            return Err(SleighError::ContextTooWide {
                actual: bytes.len(),
                max: MAX_CONTEXT_BYTES,
            });
        }
        let mut buf = [0u8; MAX_CONTEXT_BYTES];
        buf[..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            words: [
                u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
                u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
                u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
                u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            ],
        })
    }

    /// Reads the unsigned value of `field` using SLEIGH context bit numbering.
    pub fn get(self, field: &ContextFieldDef) -> Result<u64, SleighError> {
        field.validate()?;
        let mut value = 0u64;
        for bit in field.low_bit..=field.high_bit {
            value <<= 1;
            if self.bit(bit) {
                value |= 1;
            }
        }
        Ok(value)
    }

    /// Sets `field` to `value` using SLEIGH context bit numbering.
    ///
    /// Returns [`SleighError::InvalidContextField`] if `field` is malformed or
    /// `value` does not fit within `field.width()` bits.
    pub fn set(&mut self, field: &ContextFieldDef, mut value: u64) -> Result<(), SleighError> {
        field.validate()?;
        let width = field.width();
        if width < 64 && value >= (1u64 << width) {
            return Err(SleighError::InvalidContextField {
                name: field.name.clone(),
                reason: format!("value {value:#x} does not fit in {width} bit(s)"),
            });
        }
        for bit in (field.low_bit..=field.high_bit).rev() {
            self.set_bit(bit, (value & 1) == 1);
            value >>= 1;
        }
        Ok(())
    }

    /// Returns a copy with `field` updated to `value`.
    pub fn with_field(mut self, field: &ContextFieldDef, value: u64) -> Result<Self, SleighError> {
        self.set(field, value)?;
        Ok(self)
    }

    /// Clears bits selected by `noflow_mask` back to their values in `defaults`.
    pub const fn apply_noflow_clear(self, noflow_mask: Self, defaults: Self) -> Self {
        Self {
            words: [
                (self.words[0] & !noflow_mask.words[0])
                    | (defaults.words[0] & noflow_mask.words[0]),
                (self.words[1] & !noflow_mask.words[1])
                    | (defaults.words[1] & noflow_mask.words[1]),
                (self.words[2] & !noflow_mask.words[2])
                    | (defaults.words[2] & noflow_mask.words[2]),
                (self.words[3] & !noflow_mask.words[3])
                    | (defaults.words[3] & noflow_mask.words[3]),
            ],
        }
    }

    /// Applies a masked context commit `(mask, value)`, replacing only masked bits.
    pub const fn apply_commit(self, mask: Self, value: Self) -> Self {
        Self {
            words: [
                (self.words[0] & !mask.words[0]) | (value.words[0] & mask.words[0]),
                (self.words[1] & !mask.words[1]) | (value.words[1] & mask.words[1]),
                (self.words[2] & !mask.words[2]) | (value.words[2] & mask.words[2]),
                (self.words[3] & !mask.words[3]) | (value.words[3] & mask.words[3]),
            ],
        }
    }

    /// Returns the bitwise OR of two context masks/states.
    pub const fn bitor(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] | other.words[0],
                self.words[1] | other.words[1],
                self.words[2] | other.words[2],
                self.words[3] | other.words[3],
            ],
        }
    }

    /// Reads a single raw bit at index `bit` (`0..128`); returns `false` if out of range.
    pub const fn bit(self, bit: u8) -> bool {
        if bit >= MAX_CONTEXT_BITS {
            return false;
        }
        let word = (bit / 32) as usize;
        let shift = bit % 32;
        ((self.words[word] >> shift) & 1) != 0
    }

    /// Writes a single raw bit at index `bit` (`0..128`); ignores out-of-range indices.
    pub fn set_bit(&mut self, bit: u8, one: bool) {
        if bit >= MAX_CONTEXT_BITS {
            return;
        }
        let word = (bit / 32) as usize;
        let mask = 1u32 << (bit % 32);
        if one {
            self.words[word] |= mask;
        } else {
            self.words[word] &= !mask;
        }
    }
}

/// Definition of one named bitfield inside a SLEIGH `contextreg`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextFieldDef {
    /// Declared SLEIGH field name (e.g. `longMode`, `TMode`, `MXL`).
    pub name: String,
    /// Lowest bit index in SLEIGH numbering (inclusive; field MSB).
    pub low_bit: u8,
    /// Highest bit index in SLEIGH numbering (inclusive; field LSB).
    pub high_bit: u8,
    /// If `true`, the field is marked `noflow` and resets to default after one instruction.
    pub noflow: bool,
    /// Default value (typically `0`, or seeded from `.pspec` `<context_set>`).
    pub default_value: u64,
}

impl ContextFieldDef {
    /// Width of the field in bits (returns `0` if `low_bit > high_bit`).
    pub const fn width(&self) -> u8 {
        if self.low_bit > self.high_bit {
            0
        } else {
            self.high_bit - self.low_bit + 1
        }
    }

    /// Validates that the field bounds lie within `0..128` and fit in `u64`.
    pub fn validate(&self) -> Result<(), SleighError> {
        if self.low_bit > self.high_bit {
            return Err(SleighError::InvalidContextField {
                name: self.name.clone(),
                reason: format!("low_bit {} > high_bit {}", self.low_bit, self.high_bit),
            });
        }
        if self.high_bit >= MAX_CONTEXT_BITS {
            return Err(SleighError::InvalidContextField {
                name: self.name.clone(),
                reason: format!(
                    "high_bit {} exceeds maximum bit index {}",
                    self.high_bit,
                    MAX_CONTEXT_BITS - 1
                ),
            });
        }
        if self.width() > 64 {
            return Err(SleighError::InvalidContextField {
                name: self.name.clone(),
                reason: format!("width {} exceeds 64 bits", self.width()),
            });
        }
        Ok(())
    }

    /// Returns a [`ContextState`] bitmask with `1` in every bit occupied by this field.
    pub fn mask(&self) -> Result<ContextState, SleighError> {
        self.validate()?;
        let mut state = ContextState::ZERO;
        for bit in self.low_bit..=self.high_bit {
            state.set_bit(bit, true);
        }
        Ok(state)
    }
}

/// Computes the combined bitmask of all `noflow` fields.
pub fn noflow_mask(fields: &[ContextFieldDef]) -> Result<ContextState, SleighError> {
    let mut mask = ContextState::ZERO;
    for field in fields {
        if field.noflow {
            mask = mask.bitor(field.mask()?);
        }
    }
    Ok(mask)
}

/// Builds a default [`ContextState`] from each field's `default_value`.
pub fn default_context_from_fields(
    fields: &[ContextFieldDef],
) -> Result<ContextState, SleighError> {
    let mut ctx = ContextState::ZERO;
    for field in fields {
        if field.default_value != 0 {
            ctx.set(field, field.default_value)?;
        }
    }
    Ok(ctx)
}
