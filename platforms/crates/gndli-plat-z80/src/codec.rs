// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic binary snapshot encoding/decoding and FNV-1a ROM hashing helpers.

use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

/// Computes the 64-bit FNV-1a digest of `bytes`.
#[must_use]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

pub(crate) fn push_bool(out: &mut Vec<u8>, v: bool) {
    out.push(u8::from(v));
}

pub(crate) fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Bounds-checked sequential reader over a snapshot byte slice.
pub(crate) struct SnapReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SnapReader<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn take_slice(&mut self, len: usize) -> Result<&'a [u8], PlatformError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(PlatformError::InvalidSnapshot("snapshot length overflow"))?;
        if end > self.data.len() {
            return Err(PlatformError::InvalidSnapshot("truncated snapshot"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn take_u8(&mut self) -> Result<u8, PlatformError> {
        let s = self.take_slice(1)?;
        Ok(s[0])
    }

    pub(crate) fn take_bool(&mut self) -> Result<bool, PlatformError> {
        match self.take_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PlatformError::InvalidSnapshot("invalid boolean byte")),
        }
    }

    pub(crate) fn take_u16(&mut self) -> Result<u16, PlatformError> {
        let s = self.take_slice(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    pub(crate) fn take_u32(&mut self) -> Result<u32, PlatformError> {
        let s = self.take_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub(crate) fn take_u64(&mut self) -> Result<u64, PlatformError> {
        let s = self.take_slice(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    pub(crate) fn copy_into(&mut self, dst: &mut [u8]) -> Result<(), PlatformError> {
        let src = self.take_slice(dst.len())?;
        dst.copy_from_slice(src);
        Ok(())
    }

    pub(crate) fn expect_magic(&mut self, magic: [u8; 4]) -> Result<(), PlatformError> {
        let got = self.take_slice(4)?;
        if got != magic {
            return Err(PlatformError::InvalidSnapshot("snapshot magic mismatch"));
        }
        Ok(())
    }

    pub(crate) fn expect_version(&mut self, version: u8) -> Result<(), PlatformError> {
        if self.take_u8()? != version {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported snapshot version",
            ));
        }
        Ok(())
    }

    pub(crate) fn ensure_eof(&self) -> Result<(), PlatformError> {
        if self.pos != self.data.len() {
            return Err(PlatformError::InvalidSnapshot("trailing bytes in snapshot"));
        }
        Ok(())
    }
}
