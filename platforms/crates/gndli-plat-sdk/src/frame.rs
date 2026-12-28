// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded binary `GDFB` framebuffer and `GDAU` PCM audio wire framing.
//!
//! Wire layout (all multi-byte integers are little-endian):
//! - `GDFB`: `"GDFB"` (4B) | `width: u32` (4B) | `height: u32` (4B) | `rgba: u8[w * h * 4]`
//! - `GDAU`: `"GDAU"` (4B) | `sample_rate: u32` (4B) | `channels: u16` (2B) |
//!   `reserved: u16` (2B, must be `0`) | `pcm: i16[]`

use alloc::vec::Vec;

use crate::machine::{ButtonMask, PlatformError};

/// Four-byte magic prefix for a Gondeli RGBA framebuffer packet.
pub const GDFB_MAGIC: [u8; 4] = *b"GDFB";
/// Header length in bytes for `GDFB`.
pub const GDFB_HEADER_LEN: usize = 12;
/// Maximum allowed framebuffer dimension (width or height) in pixels.
pub const MAX_GDFB_DIM: u32 = 4_096;
/// Maximum allowed RGBA payload length in bytes (16 MiB).
pub const MAX_GDFB_RGBA_BYTES: usize = 16 * 1024 * 1024;

/// Four-byte magic prefix for a Gondeli PCM audio packet.
pub const GDAU_MAGIC: [u8; 4] = *b"GDAU";
/// Header length in bytes for `GDAU`.
pub const GDAU_HEADER_LEN: usize = 12;
/// Maximum allowed audio sample rate in Hz.
pub const MAX_GDAU_RATE: u32 = 192_000;
/// Maximum allowed interleaved audio channel count.
pub const MAX_GDAU_CHANNELS: u16 = 8;
/// Maximum allowed interleaved `i16` sample count per packet (512 KiB payload).
pub const MAX_GDAU_SAMPLES: usize = 262_144;

/// Four-byte magic prefix for a Gondeli controller input packet.
pub const GDIN_MAGIC: [u8; 4] = *b"GDIN";
/// Fixed byte length for a `GDIN` input packet.
pub const GDIN_FRAME_LEN: usize = 12;

/// Packed RGBA8888 framebuffer packet (`GDFB`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdfbFrame {
    /// Width in pixels (`1..=MAX_GDFB_DIM`).
    pub width: u32,
    /// Height in pixels (`1..=MAX_GDFB_DIM`).
    pub height: u32,
    /// Packed RGBA8888 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

impl GdfbFrame {
    /// Validates and constructs a new `GDFB` frame.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, PlatformError> {
        let expected = checked_rgba_len(width, height)?;
        if rgba.len() != expected {
            return Err(PlatformError::InvalidFrame(
                "GDFB RGBA length does not match width * height * 4",
            ));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Encodes a `GDFB` frame directly from dimensions and an RGBA slice.
    pub fn encode_slice(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, PlatformError> {
        let expected = checked_rgba_len(width, height)?;
        if rgba.len() != expected {
            return Err(PlatformError::InvalidFrame(
                "GDFB RGBA length does not match width * height * 4",
            ));
        }
        let mut out = Vec::with_capacity(GDFB_HEADER_LEN + expected);
        out.extend_from_slice(&GDFB_MAGIC);
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(rgba);
        Ok(out)
    }

    /// Encodes this frame into its bounded binary representation.
    pub fn encode(&self) -> Result<Vec<u8>, PlatformError> {
        Self::encode_slice(self.width, self.height, &self.rgba)
    }

    /// Decodes a `GDFB` frame from raw bytes with strict bounds checking.
    pub fn decode(bytes: &[u8]) -> Result<Self, PlatformError> {
        if bytes.len() < GDFB_HEADER_LEN {
            return Err(PlatformError::InvalidFrame(
                "GDFB packet shorter than header",
            ));
        }
        if bytes[0..4] != GDFB_MAGIC {
            return Err(PlatformError::InvalidFrame("GDFB magic mismatch"));
        }
        let width = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let height = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let expected = checked_rgba_len(width, height)?;
        let payload = &bytes[GDFB_HEADER_LEN..];
        if payload.len() != expected {
            return Err(PlatformError::InvalidFrame(
                "GDFB payload size does not match header dimensions",
            ));
        }
        Ok(Self {
            width,
            height,
            rgba: payload.to_vec(),
        })
    }
}

fn checked_rgba_len(width: u32, height: u32) -> Result<usize, PlatformError> {
    if width == 0 || height == 0 {
        return Err(PlatformError::InvalidFrame(
            "GDFB dimensions must be non-zero",
        ));
    }
    if width > MAX_GDFB_DIM || height > MAX_GDFB_DIM {
        return Err(PlatformError::InvalidFrame(
            "GDFB dimension exceeds MAX_GDFB_DIM",
        ));
    }
    let pixels = (width as u64)
        .checked_mul(height as u64)
        .ok_or(PlatformError::InvalidFrame("GDFB pixel count overflow"))?;
    let bytes = pixels
        .checked_mul(4)
        .ok_or(PlatformError::InvalidFrame("GDFB byte count overflow"))?;
    let len =
        usize::try_from(bytes).map_err(|_| PlatformError::InvalidFrame("GDFB length overflow"))?;
    if len > MAX_GDFB_RGBA_BYTES {
        return Err(PlatformError::InvalidFrame(
            "GDFB RGBA payload exceeds MAX_GDFB_RGBA_BYTES",
        ));
    }
    Ok(len)
}

/// Interleaved signed 16-bit PCM audio packet (`GDAU`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdauFrame {
    /// Sample rate in Hz (`1..=MAX_GDAU_RATE`).
    pub sample_rate: u32,
    /// Interleaved channel count (`1..=MAX_GDAU_CHANNELS`).
    pub channels: u16,
    /// Interleaved signed 16-bit PCM samples (`pcm.len() % channels == 0`).
    pub pcm: Vec<i16>,
}

impl GdauFrame {
    /// Validates and constructs a new `GDAU` frame.
    pub fn new(sample_rate: u32, channels: u16, pcm: Vec<i16>) -> Result<Self, PlatformError> {
        validate_gdau_meta(sample_rate, channels, pcm.len())?;
        Ok(Self {
            sample_rate,
            channels,
            pcm,
        })
    }

    /// Encodes a `GDAU` frame directly from metadata and an `i16` sample slice.
    pub fn encode_slice(
        sample_rate: u32,
        channels: u16,
        pcm: &[i16],
    ) -> Result<Vec<u8>, PlatformError> {
        validate_gdau_meta(sample_rate, channels, pcm.len())?;
        let mut out = Vec::with_capacity(GDAU_HEADER_LEN + pcm.len() * 2);
        out.extend_from_slice(&GDAU_MAGIC);
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        for &sample in pcm {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        Ok(out)
    }

    /// Encodes this frame into its bounded binary representation.
    pub fn encode(&self) -> Result<Vec<u8>, PlatformError> {
        Self::encode_slice(self.sample_rate, self.channels, &self.pcm)
    }

    /// Decodes a `GDAU` frame from raw bytes with strict bounds checking.
    pub fn decode(bytes: &[u8]) -> Result<Self, PlatformError> {
        if bytes.len() < GDAU_HEADER_LEN {
            return Err(PlatformError::InvalidFrame(
                "GDAU packet shorter than header",
            ));
        }
        if bytes[0..4] != GDAU_MAGIC {
            return Err(PlatformError::InvalidFrame("GDAU magic mismatch"));
        }
        let sample_rate = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let channels = u16::from_le_bytes([bytes[8], bytes[9]]);
        let reserved = u16::from_le_bytes([bytes[10], bytes[11]]);
        if reserved != 0 {
            return Err(PlatformError::InvalidFrame(
                "GDAU reserved header bytes must be zero",
            ));
        }
        let payload = &bytes[GDAU_HEADER_LEN..];
        if !payload.len().is_multiple_of(2) {
            return Err(PlatformError::InvalidFrame(
                "GDAU payload byte length must be even",
            ));
        }
        let sample_count = payload.len() / 2;
        validate_gdau_meta(sample_rate, channels, sample_count)?;
        let mut pcm = Vec::with_capacity(sample_count);
        for &chunk in payload.as_chunks::<2>().0 {
            pcm.push(i16::from_le_bytes(chunk));
        }
        Ok(Self {
            sample_rate,
            channels,
            pcm,
        })
    }
}

fn validate_gdau_meta(
    sample_rate: u32,
    channels: u16,
    sample_count: usize,
) -> Result<(), PlatformError> {
    if sample_rate == 0 || sample_rate > MAX_GDAU_RATE {
        return Err(PlatformError::InvalidFrame(
            "GDAU sample_rate out of valid range",
        ));
    }
    if channels == 0 || channels > MAX_GDAU_CHANNELS {
        return Err(PlatformError::InvalidFrame(
            "GDAU channel count out of valid range",
        ));
    }
    if sample_count > MAX_GDAU_SAMPLES {
        return Err(PlatformError::InvalidFrame(
            "GDAU sample count exceeds MAX_GDAU_SAMPLES",
        ));
    }
    if !sample_count.is_multiple_of(channels as usize) {
        return Err(PlatformError::InvalidFrame(
            "GDAU sample count not aligned to channel count",
        ));
    }
    Ok(())
}

/// Fixed 12-byte controller input packet (`GDIN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdinFrame {
    /// Pressed controller/keypad button bitmask.
    pub buttons: ButtonMask,
}

impl GdinFrame {
    /// Constructs a `GDIN` input packet for `buttons`.
    #[must_use]
    pub const fn new(buttons: ButtonMask) -> Self {
        Self { buttons }
    }

    /// Encodes this packet into its 12-byte wire representation.
    #[must_use]
    pub fn encode(self) -> [u8; GDIN_FRAME_LEN] {
        let mut out = [0u8; GDIN_FRAME_LEN];
        out[0..4].copy_from_slice(&GDIN_MAGIC);
        out[4..8].copy_from_slice(&self.buttons.bits().to_le_bytes());
        out
    }

    /// Decodes a `GDIN` packet, rejecting bad length, magic, or non-zero reserved bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, PlatformError> {
        if bytes.len() != GDIN_FRAME_LEN {
            return Err(PlatformError::InvalidFrame("GDIN packet must be 12 bytes"));
        }
        if bytes[0..4] != GDIN_MAGIC {
            return Err(PlatformError::InvalidFrame("GDIN magic mismatch"));
        }
        let reserved = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if reserved != 0 {
            return Err(PlatformError::InvalidFrame(
                "GDIN reserved bytes must be zero",
            ));
        }
        let bits = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Ok(Self {
            buttons: ButtonMask::from_bits(bits),
        })
    }
}
