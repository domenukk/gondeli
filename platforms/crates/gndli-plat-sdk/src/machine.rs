// SPDX-License-Identifier: MIT OR Apache-2.0
//! Machine execution trait, error type, input bitmask, and per-opcode cycle table.

use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::platform::{PlatformId, PlatformSpec};

/// Unified error type returned by platform machines and framing helpers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PlatformError {
    /// The requested platform has no runnable core in this workspace (`CatalogOnly`).
    #[error("platform `{0}` is catalog-only and has no runnable core yet")]
    NotImplemented(PlatformId),
    /// The supplied ROM image failed validation (bad header, length, or size cap).
    #[error("invalid ROM: {0}")]
    InvalidRom(String),
    /// The supplied ROM uses a cartridge mapper not supported by this core.
    #[error("unsupported cartridge mapper: {0}")]
    UnsupportedMapper(u16),
    /// Execution encountered an undocumented or illegal opcode.
    #[error("illegal opcode 0x{opcode:04X} at PC 0x{pc:04X}")]
    InvalidOpcode {
        /// Program counter where the invalid opcode was fetched.
        pc: u16,
        /// Raw opcode value (8-bit or 16-bit depending on ISA).
        opcode: u16,
    },
    /// The guest call stack overflowed or underflowed.
    #[error("guest call stack error: {0}")]
    StackError(&'static str),
    /// A serialized snapshot was malformed, truncated, or mismatched.
    #[error("invalid snapshot: {0}")]
    InvalidSnapshot(&'static str),
    /// A binary `GDFB` or `GDAU` frame violated magic, alignment, or size bounds.
    #[error("invalid media frame: {0}")]
    InvalidFrame(&'static str),
}

/// Platform-agnostic 32-bit controller button bitmask.
///
/// Bits `0..=15` represent standard gamepad controls and also serve directly as
/// hex keypad keys `0x0..=0xF` on CHIP-8 / SUPER-CHIP when accessed via
/// [`ButtonMask::hex_key`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ButtonMask(u32);

impl ButtonMask {
    /// Empty button mask (no buttons pressed).
    pub const EMPTY: Self = Self(0);
    /// D-pad up.
    pub const UP: u32 = 1 << 0;
    /// D-pad down.
    pub const DOWN: u32 = 1 << 1;
    /// D-pad left.
    pub const LEFT: u32 = 1 << 2;
    /// D-pad right.
    pub const RIGHT: u32 = 1 << 3;
    /// Primary action button A.
    pub const A: u32 = 1 << 4;
    /// Secondary action button B.
    pub const B: u32 = 1 << 5;
    /// Select / mode button.
    pub const SELECT: u32 = 1 << 6;
    /// Start / pause button.
    pub const START: u32 = 1 << 7;
    /// Auxiliary action button X.
    pub const X: u32 = 1 << 8;
    /// Auxiliary action button Y.
    pub const Y: u32 = 1 << 9;
    /// Left shoulder trigger.
    pub const L: u32 = 1 << 10;
    /// Right shoulder trigger.
    pub const R: u32 = 1 << 11;

    /// Constructs a button mask from raw bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the underlying raw 32-bit mask.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if all bits in `flag` are currently set.
    #[must_use]
    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }

    /// Returns a copy with the specified bit set or cleared.
    #[must_use]
    pub const fn with(self, flag: u32, pressed: bool) -> Self {
        if pressed {
            Self(self.0 | flag)
        } else {
            Self(self.0 & !flag)
        }
    }

    /// Returns `true` if hex keypad key `key & 0xF` is pressed (bit `0..=15`).
    #[must_use]
    pub const fn hex_key(self, key: u8) -> bool {
        ((self.0 >> (key & 0x0F)) & 1) != 0
    }

    /// Returns the lower 16 bits representing a 16-key hexadecimal keypad.
    #[must_use]
    pub const fn hex_keypad_u16(self) -> u16 {
        self.0 as u16
    }

    /// Constructs a mask from a 16-key hexadecimal keypad bitfield.
    #[must_use]
    pub const fn from_hex_keypad_u16(keys: u16) -> Self {
        Self(keys as u32)
    }
}

/// Per-opcode base cycle counts and optional page-cross / taken-branch penalties.
///
/// A value of `0` in `base` denotes an unimplemented or illegal opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CycleTable {
    base: [u8; 256],
    extra: [u8; 256],
}

impl CycleTable {
    /// Creates a new cycle table from base cycles and optional extra penalty cycles.
    #[must_use]
    pub const fn new(base: [u8; 256], extra: [u8; 256]) -> Self {
        Self { base, extra }
    }

    /// Returns the base cycle count for `opcode` (`0` if illegal/unimplemented).
    #[must_use]
    pub const fn base(&self, opcode: u8) -> u8 {
        self.base[opcode as usize]
    }

    /// Returns the extra cycle count (e.g. page cross or taken branch) for `opcode`.
    #[must_use]
    pub const fn extra(&self, opcode: u8) -> u8 {
        self.extra[opcode as usize]
    }

    /// Returns the total cycle count for `opcode`, adding `extra` when `penalty` is `true`.
    #[must_use]
    pub const fn cycles(&self, opcode: u8, penalty: bool) -> u32 {
        let b = self.base[opcode as usize] as u32;
        if penalty {
            b + self.extra[opcode as usize] as u32
        } else {
            b
        }
    }

    /// Returns the number of implemented (non-zero base cycle) opcodes in the table.
    #[must_use]
    pub const fn implemented_count(&self) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < 256 {
            if self.base[i] != 0 {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Returns `true` if the table has at least two distinct non-zero base cycle counts
    /// (guarding against flat dummy timings such as `3` everywhere).
    #[must_use]
    pub const fn is_non_flat(&self) -> bool {
        let mut first = 0u8;
        let mut i = 0usize;
        while i < 256 {
            let v = self.base[i];
            if v != 0 {
                if first == 0 {
                    first = v;
                } else if v != first {
                    return true;
                }
            }
            i += 1;
        }
        false
    }
}

/// Deterministic runnable machine interface implemented by platform cores.
pub trait PlatformMachine: Send {
    /// Returns the static specification for this machine's platform.
    fn spec(&self) -> &PlatformSpec;

    /// Resets the machine back to its deterministic power-on/post-boot state.
    ///
    /// Previously loaded ROM data (if any) is preserved unless documented otherwise.
    fn reset(&mut self);

    /// Validates and loads a ROM image, resetting execution state.
    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError>;

    /// Advances the machine by one atomic cycle tick, returning cycles elapsed.
    fn step_cycle(&mut self) -> Result<u32, PlatformError>;

    /// Advances the machine by one nominal display frame, returning cycles elapsed.
    fn step_frame(&mut self) -> Result<u64, PlatformError>;

    /// Returns the current packed RGBA8888 framebuffer (`width * height * 4` bytes).
    fn framebuffer_rgba(&self) -> &[u8];

    /// Drains all buffered interleaved 16-bit signed PCM audio samples since the previous drain.
    ///
    /// Samples are formatted with [`Self::audio_channels`] interleaved channels at
    /// `self.spec().audio_hz` Hz (`samples.len() % self.audio_channels() as usize == 0`).
    fn drain_audio_i16(&mut self) -> Vec<i16>;

    /// Returns the number of interleaved PCM audio channels emitted by
    /// [`Self::drain_audio_i16`] (`1` = mono, `2` = stereo).
    fn audio_channels(&self) -> u16 {
        self.spec().audio_channels
    }

    /// Updates the current controller / keypad input state.
    fn set_buttons(&mut self, mask: ButtonMask);

    /// Serializes the full mutable machine state into a deterministic byte blob.
    fn snapshot(&self) -> Vec<u8>;

    /// Restores mutable machine state from a previously captured snapshot.
    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError>;
}
