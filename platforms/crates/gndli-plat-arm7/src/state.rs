// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic little-endian snapshot encoding/decoding helpers and FNV-1a hashing.

use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

/// Computes a deterministic 64-bit FNV-1a hash over `bytes`.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Append-only little-endian binary writer for snapshots.
pub struct StateWriter {
    buf: Vec<u8>,
}

impl StateWriter {
    /// Creates a writer pre-allocated with `capacity` bytes.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Appends a single byte.
    pub fn push_u8(&mut self, val: u8) {
        self.buf.push(val);
    }

    /// Appends a boolean encoded as `0` or `1`.
    pub fn push_bool(&mut self, val: bool) {
        self.buf.push(u8::from(val));
    }

    /// Appends a little-endian `u16`.
    pub fn push_u16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a little-endian `u32`.
    pub fn push_u32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    pub fn push_u64(&mut self, val: u64) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends a raw byte slice without a length prefix.
    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Consumes the writer and returns the accumulated byte buffer.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }
}

/// Cursor-based little-endian binary reader for snapshots.
pub struct StateReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> StateReader<'a> {
    /// Creates a new reader starting at offset 0 of `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Returns the number of unread bytes remaining.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Reads an exact slice of `len` bytes.
    pub fn read_slice(&mut self, len: usize) -> Result<&'a [u8], PlatformError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(PlatformError::InvalidSnapshot("snapshot length overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(PlatformError::InvalidSnapshot("snapshot truncated"))?;
        self.pos = end;
        Ok(slice)
    }

    /// Copies exactly `dst.len()` bytes into `dst`.
    pub fn read_into(&mut self, dst: &mut [u8]) -> Result<(), PlatformError> {
        let slice = self.read_slice(dst.len())?;
        dst.copy_from_slice(slice);
        Ok(())
    }

    /// Reads a single byte.
    pub fn read_u8(&mut self) -> Result<u8, PlatformError> {
        let slice = self.read_slice(1)?;
        Ok(slice[0])
    }

    /// Reads a boolean (`0` or `1`).
    pub fn read_bool(&mut self) -> Result<bool, PlatformError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PlatformError::InvalidSnapshot("invalid boolean byte")),
        }
    }

    /// Reads a little-endian `u16`.
    pub fn read_u16(&mut self) -> Result<u16, PlatformError> {
        let slice = self.read_slice(2)?;
        Ok(u16::from_le_bytes([slice[0], slice[1]]))
    }

    /// Reads a little-endian `u32`.
    pub fn read_u32(&mut self) -> Result<u32, PlatformError> {
        let slice = self.read_slice(4)?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    /// Reads a little-endian `u64`.
    pub fn read_u64(&mut self) -> Result<u64, PlatformError> {
        let slice = self.read_slice(8)?;
        Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    }

    /// Verifies that no trailing unread bytes remain.
    pub fn finish(self) -> Result<(), PlatformError> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(PlatformError::InvalidSnapshot(
                "snapshot has trailing unexpected bytes",
            ))
        }
    }
}
