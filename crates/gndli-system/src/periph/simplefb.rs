//! RAM-backed `simple-framebuffer` (`CONFIG_FB_SIMPLE`) capture helper.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and bounds-checked against configured
//! chip RAM ranges so reads never cross into unmapped memory or MMIO apertures.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::error::SysError;
use crate::machine::Machine;
use crate::time::ChipId;

/// Maximum width or height accepted by [`SimpleFbLimits::DEFAULT`] (`2048` pixels).
pub const MAX_SIMPLEFB_DIM: u32 = 2048;

/// Maximum framebuffer byte length accepted by [`SimpleFbLimits::DEFAULT`] (`16 MiB`).
pub const MAX_SIMPLEFB_BYTES: usize = 16 * 1024 * 1024;

/// Configurable geometry and byte-size ceiling for RAM-backed framebuffer capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimpleFbLimits {
    /// Maximum allowed width or height in pixels.
    pub max_dim: u32,
    /// Maximum allowed total byte length (`width * height * 4`).
    pub max_bytes: usize,
}

impl SimpleFbLimits {
    /// Default bounds (`2048` px per axis, `16 MiB` total).
    pub const DEFAULT: Self = Self {
        max_dim: MAX_SIMPLEFB_DIM,
        max_bytes: MAX_SIMPLEFB_BYTES,
    };

    /// High-resolution bounds supporting mobile Retina and 4K UHD panels (`4096` px, `64 MiB`).
    pub const UHD_4K: Self = Self {
        max_dim: 4096,
        max_bytes: 64 * 1024 * 1024,
    };
}

impl Default for SimpleFbLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Pixel format stored by the guest inside a RAM-backed simple framebuffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimpleFbFormat {
    /// Little-endian `XRGB8888` (`[B, G, R, X]` in memory; Linux `simple-framebuffer` `x8r8g8b8`).
    #[default]
    Xrgb8888,
    /// Byte-order `RGBA8888` (`[R, G, B, A]` in memory).
    Rgba8888,
}

impl SimpleFbFormat {
    /// Return the Devicetree `simple-framebuffer` `format` property string.
    #[must_use]
    pub const fn fdt_name(self) -> &'static str {
        match self {
            Self::Xrgb8888 => "x8r8g8b8",
            Self::Rgba8888 => "a8b8g8r8",
        }
    }
}

/// Geometry and guest physical base address for a RAM-backed linear framebuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimpleFbConfig {
    /// Guest physical base address of pixel `(0, 0)` in RAM.
    pub base: u64,
    /// Framebuffer width in pixels.
    pub width: u32,
    /// Framebuffer height in pixels.
    pub height: u32,
}

impl SimpleFbConfig {
    /// Construct a new `SimpleFbConfig`.
    #[must_use]
    pub const fn new(base: u64, width: u32, height: u32) -> Self {
        Self {
            base,
            width,
            height,
        }
    }

    /// Return bytes per horizontal scanline (`width * 4`), or `None` on overflow.
    #[must_use]
    pub const fn stride_bytes(&self) -> Option<u32> {
        self.width.checked_mul(4)
    }

    /// Return total framebuffer size in bytes under [`SimpleFbLimits::DEFAULT`].
    #[must_use]
    pub const fn byte_len(&self) -> Option<usize> {
        self.byte_len_with_limits(SimpleFbLimits::DEFAULT)
    }

    /// Return total framebuffer size in bytes under explicit `limits`, or `None` if invalid.
    #[must_use]
    pub const fn byte_len_with_limits(&self, limits: SimpleFbLimits) -> Option<usize> {
        if self.width == 0
            || self.height == 0
            || self.width > limits.max_dim
            || self.height > limits.max_dim
        {
            return None;
        }
        let Some(pixels) = (self.width as usize).checked_mul(self.height as usize) else {
            return None;
        };
        let Some(bytes) = pixels.checked_mul(4) else {
            return None;
        };
        if bytes > limits.max_bytes {
            return None;
        }
        Some(bytes)
    }

    /// Validate geometry and physical address span under [`SimpleFbLimits::DEFAULT`].
    pub fn validate(&self) -> Result<usize, SysError> {
        self.validate_with_limits(SimpleFbLimits::DEFAULT)
    }

    /// Validate geometry and physical address span under explicit `limits`.
    pub fn validate_with_limits(&self, limits: SimpleFbLimits) -> Result<usize, SysError> {
        let len = self.byte_len_with_limits(limits).ok_or_else(|| {
            SysError::InvalidConfig(format!(
                "invalid simple-framebuffer dimensions {}x{}",
                self.width, self.height
            ))
        })?;
        if self.base.checked_add(len as u64).is_none() {
            return Err(SysError::InvalidConfig(format!(
                "simple-framebuffer range {:#x}+{len:#x} overflows u64",
                self.base
            )));
        }
        Ok(len)
    }
}

/// Read a guest RAM-backed `XRGB8888` (`x8r8g8b8`) framebuffer into `out` as `RGBA8888` bytes.
pub fn read_simplefb_rgba(
    machine: &Machine,
    chip_id: ChipId,
    cfg: &SimpleFbConfig,
    out: &mut Vec<u8>,
) -> Result<(), SysError> {
    read_simplefb_rgba_with_limits(
        machine,
        chip_id,
        cfg,
        SimpleFbFormat::Xrgb8888,
        SimpleFbLimits::DEFAULT,
        out,
    )
}

/// Read a guest RAM-backed framebuffer in `format` into `out` as `RGBA8888` bytes.
pub fn read_simplefb_rgba_with_format(
    machine: &Machine,
    chip_id: ChipId,
    cfg: &SimpleFbConfig,
    format: SimpleFbFormat,
    out: &mut Vec<u8>,
) -> Result<(), SysError> {
    read_simplefb_rgba_with_limits(machine, chip_id, cfg, format, SimpleFbLimits::DEFAULT, out)
}

/// Read a guest RAM-backed framebuffer in `format` under explicit `limits` into `out` as `RGBA8888`.
pub fn read_simplefb_rgba_with_limits(
    machine: &Machine,
    chip_id: ChipId,
    cfg: &SimpleFbConfig,
    format: SimpleFbFormat,
    limits: SimpleFbLimits,
    out: &mut Vec<u8>,
) -> Result<(), SysError> {
    let len = cfg.validate_with_limits(limits)?;
    let end = cfg.base + (len as u64);
    let chip = machine
        .chip(chip_id)
        .ok_or(SysError::UnknownChip(chip_id))?;
    let in_ram =
        chip.ram_ranges()
            .iter()
            .any(|&(b, s, _)| cfg.base >= b && end <= b.saturating_add(s))
            || chip.emu().mmu().shared_ram_regions().iter().any(|att| {
                att.space == chip.default_space() && cfg.base >= att.base && end <= att.end
            });
    if !in_ram {
        return Err(SysError::InvalidConfig(format!(
            "simple-framebuffer range {:#x}+{len:#x} falls outside {chip_id} RAM",
            cfg.base
        )));
    }
    out.resize(len, 0);
    chip.read_phys(cfg.base, out)?;
    match format {
        SimpleFbFormat::Xrgb8888 => {
            for px in out.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
                px[3] = 0xff;
            }
        }
        SimpleFbFormat::Rgba8888 => {}
    }
    Ok(())
}
