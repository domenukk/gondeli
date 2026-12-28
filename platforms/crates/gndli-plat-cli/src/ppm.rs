// SPDX-License-Identifier: MIT OR Apache-2.0
//! Binary Netpbm `P6` PPM framebuffer encoder.

use std::path::Path;

use gndli_plat_sdk::{MAX_GDFB_DIM, MAX_GDFB_RGBA_BYTES};

use crate::CliError;
use crate::io_safe::write_bytes_atomic_no_symlink;

/// Encodes packed RGBA8888 pixels into a binary `P6` PPM byte buffer (dropping alpha).
pub fn encode_ppm_p6(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CliError> {
    if width == 0 || height == 0 || width > MAX_GDFB_DIM || height > MAX_GDFB_DIM {
        return Err(CliError::new(format!(
            "PPM dimensions {width}x{height} out of range 1..={MAX_GDFB_DIM}"
        )));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| CliError::new("PPM pixel count overflow"))?;
    let expected_rgba = pixels
        .checked_mul(4)
        .ok_or_else(|| CliError::new("PPM RGBA length overflow"))?;
    if expected_rgba > MAX_GDFB_RGBA_BYTES {
        return Err(CliError::new(format!(
            "PPM RGBA length {expected_rgba} exceeds {MAX_GDFB_RGBA_BYTES}-byte cap"
        )));
    }
    if rgba.len() != expected_rgba {
        return Err(CliError::new(format!(
            "PPM RGBA length mismatch: expected {expected_rgba}, got {}",
            rgba.len()
        )));
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + pixels * 3);
    out.extend_from_slice(header.as_bytes());
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&px[0..3]);
    }
    Ok(out)
}

/// Encodes `rgba` as a binary `P6` PPM and writes it atomically while rejecting symlinks.
pub fn write_ppm_safe(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), CliError> {
    let ppm = encode_ppm_p6(width, height, rgba)?;
    write_bytes_atomic_no_symlink(path, &ppm)
}
