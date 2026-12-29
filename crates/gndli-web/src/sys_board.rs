//! Board descriptors, bounds constants, and wire/param helpers for [`crate::sys`].

#![forbid(unsafe_code)]

use gndli_system::{
    aarch64_virt_map, arm_virt_map, cortex_m33_map, riscv64_virt_map, x86_64_pc_map,
};

use crate::engine::MAX_INPUT_BYTES;
use crate::error::WebError;
use crate::format::decode_hex;

/// Default guest RAM size for in-browser full-system VMs (`32 MiB`).
pub(crate) const DEFAULT_WEB_SYS_RAM_MB: u64 = 32;

/// Hard maximum guest RAM size for in-browser full-system VMs (`128 MiB`).
pub(crate) const MAX_WEB_SYS_RAM_MB: u64 = 128;

/// Maximum quanta executed in a single `sys_run` slice (`10_000`).
pub(crate) const MAX_WEB_SYS_QUANTA: u64 = 10_000;

/// Maximum instructions executed in a single `sys_run` slice (`10_000_000`).
pub(crate) const MAX_WEB_SYS_INSNS: u64 = 10_000_000;

/// Default framebuffer dimensions when GPU/SimpleFb is enabled.
pub(crate) const DEFAULT_FB_WIDTH: u32 = 640;
pub(crate) const DEFAULT_FB_HEIGHT: u32 = 480;

/// Hard maximum framebuffer dimensions (`1920x1080`, `<= 16 MiB` RGBA8888).
pub(crate) const MAX_FB_WIDTH: u32 = 1_920;
pub(crate) const MAX_FB_HEIGHT: u32 = 1_080;
pub(crate) const MAX_GDFB_RGBA_BYTES: usize = 16 * 1024 * 1024;
const GDFB_HEADER_BYTES: usize = 12;
const GDFB_MAGIC: [u8; 4] = *b"GDFB";

/// Normalized `VirtioInput::tablet` resolution matching `GDPT` `0..=32767` coordinates.
pub(crate) const TABLET_ABS_DIM: u32 = 32_768;

/// Minimum Linux/kernel headroom reserved below an auto-placed `SimpleFb` buffer (`2 MiB`).
pub(crate) const SIMPLEFB_HEADROOM_BYTES: u64 = 2 * 1024 * 1024;

/// Minimum SRAM headroom reserved below an auto-placed `SimpleFb` buffer on `cortex_m33_tz` (`16 KiB`).
pub(crate) const CORTEX_M33_SIMPLEFB_HEADROOM_BYTES: u64 = 16 * 1024;

/// Maximum serial write bytes accepted in a single `sys_serial_write` call (`64 KiB`).
pub(crate) const MAX_SERIAL_WRITE_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SysBoard {
    Aarch64Virt,
    Riscv64Virt,
    ArmVirt,
    X86_64Pc,
    CortexM33Tz,
}

pub(crate) struct BoardVirtioSlots {
    pub(crate) gpu_base: u64,
    pub(crate) gpu_irq: u32,
    pub(crate) kbd_base: u64,
    pub(crate) kbd_irq: u32,
    pub(crate) ptr_base: u64,
    pub(crate) ptr_irq: u32,
}

impl SysBoard {
    pub(crate) fn parse(raw: &str) -> Result<Self, WebError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "aarch64_virt" | "aarch64-virt" | "arm64_virt" => Ok(Self::Aarch64Virt),
            "riscv64_virt" | "riscv64-virt" | "rv64_virt" => Ok(Self::Riscv64Virt),
            "arm_virt" | "arm-virt" | "arm32_virt" => Ok(Self::ArmVirt),
            "x86_64_pc" | "x86-64-pc" | "x86_64" | "pc" => Ok(Self::X86_64Pc),
            "cortex_m33_tz" | "cortex-m33-tz" | "cm33" => Ok(Self::CortexM33Tz),
            other => Err(WebError::invalid_param(
                "board",
                format!(
                    "unsupported board `{other}` (expected `aarch64_virt`, `riscv64_virt`, `arm_virt`, `x86_64_pc`, or `cortex_m33_tz`)"
                ),
            )),
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Aarch64Virt => "aarch64_virt",
            Self::Riscv64Virt => "riscv64_virt",
            Self::ArmVirt => "arm_virt",
            Self::X86_64Pc => "x86_64_pc",
            Self::CortexM33Tz => "cortex_m33_tz",
        }
    }

    pub(crate) const fn default_load_addr(self) -> u64 {
        match self {
            Self::Aarch64Virt => aarch64_virt_map::RAM_BASE,
            Self::Riscv64Virt => riscv64_virt_map::RAM_BASE,
            Self::ArmVirt => arm_virt_map::RAM_BASE,
            Self::X86_64Pc => x86_64_pc_map::RAM_BASE,
            Self::CortexM33Tz => cortex_m33_map::FLASH_BASE,
        }
    }

    pub(crate) const fn default_cmdline(self) -> &'static str {
        match self {
            Self::Aarch64Virt => "console=ttyAMA0 earlycon=pl011,0x09000000 loglevel=8",
            Self::Riscv64Virt => "console=ttyS0 earlycon=sbi loglevel=8",
            Self::ArmVirt => "console=ttyAMA0 earlycon=pl011,0x09000000 loglevel=8",
            Self::X86_64Pc => "console=ttyS0,115200n8 earlycon=uart,io,0x3f8,115200n8 loglevel=8",
            Self::CortexM33Tz => "",
        }
    }

    pub(crate) const fn virtio_slots(self) -> Option<BoardVirtioSlots> {
        match self {
            Self::Aarch64Virt => Some(BoardVirtioSlots {
                gpu_base: aarch64_virt_map::VIRTIO_GPU_BASE,
                gpu_irq: aarch64_virt_map::VIRTIO_GPU_IRQ,
                kbd_base: aarch64_virt_map::VIRTIO_KBD_BASE,
                kbd_irq: aarch64_virt_map::VIRTIO_KBD_IRQ,
                ptr_base: aarch64_virt_map::VIRTIO_PTR_BASE,
                ptr_irq: aarch64_virt_map::VIRTIO_PTR_IRQ,
            }),
            Self::Riscv64Virt => Some(BoardVirtioSlots {
                gpu_base: riscv64_virt_map::VIRTIO_GPU_BASE,
                gpu_irq: riscv64_virt_map::VIRTIO_GPU_IRQ,
                kbd_base: riscv64_virt_map::VIRTIO_KBD_BASE,
                kbd_irq: riscv64_virt_map::VIRTIO_KBD_IRQ,
                ptr_base: riscv64_virt_map::VIRTIO_PTR_BASE,
                ptr_irq: riscv64_virt_map::VIRTIO_PTR_IRQ,
            }),
            Self::ArmVirt => Some(BoardVirtioSlots {
                gpu_base: arm_virt_map::VIRTIO_GPU_BASE,
                gpu_irq: arm_virt_map::VIRTIO_GPU_IRQ,
                kbd_base: arm_virt_map::VIRTIO_KBD_BASE,
                kbd_irq: arm_virt_map::VIRTIO_KBD_IRQ,
                ptr_base: arm_virt_map::VIRTIO_PTR_BASE,
                ptr_irq: arm_virt_map::VIRTIO_PTR_IRQ,
            }),
            Self::X86_64Pc => Some(BoardVirtioSlots {
                gpu_base: x86_64_pc_map::VIRTIO_GPU_BASE,
                gpu_irq: x86_64_pc_map::VIRTIO_GPU_IRQ,
                kbd_base: x86_64_pc_map::VIRTIO_KBD_BASE,
                kbd_irq: x86_64_pc_map::VIRTIO_KBD_IRQ,
                ptr_base: x86_64_pc_map::VIRTIO_PTR_BASE,
                ptr_irq: x86_64_pc_map::VIRTIO_PTR_IRQ,
            }),
            Self::CortexM33Tz => None,
        }
    }
}

pub(crate) fn parse_dim(
    raw: Option<u64>,
    key: &'static str,
    default: u32,
    max: u32,
) -> Result<u32, WebError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let val =
        u32::try_from(raw).map_err(|_err| WebError::invalid_param(key, "dimension overflow"))?;
    if val == 0 || val > max {
        return Err(WebError::invalid_param(
            key,
            format!("must be between 1 and {max}"),
        ));
    }
    Ok(val)
}

pub(crate) fn clamp_opt_i32(raw: Option<i64>) -> i32 {
    let Some(val) = raw else {
        return 0;
    };
    let clamped = val.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    i32::try_from(clamped).unwrap_or_default()
}

pub(crate) fn map_pointer_button(raw: u64) -> Result<u16, WebError> {
    match raw {
        0 => Ok(0x110), // BTN_LEFT
        1 => Ok(0x112), // BTN_MIDDLE
        2 => Ok(0x111), // BTN_RIGHT
        3 => Ok(0x113), // BTN_SIDE
        4 => Ok(0x114), // BTN_EXTRA
        0x100..=0xffff => u16::try_from(raw)
            .map_err(|_err| WebError::invalid_param("button", "button code out of range")),
        other => Err(WebError::invalid_param(
            "button",
            format!("expected button 0..=4 or evdev code >= 0x100, got {other}"),
        )),
    }
}

pub(crate) fn resolve_binary_payload(
    primary_hex: Option<&str>,
    fallback_hex: Option<&str>,
    bin: Option<&[u8]>,
    hex_key: &'static str,
) -> Result<Vec<u8>, WebError> {
    if let Some(raw) = bin {
        return Ok(raw.to_vec());
    }
    let hex = primary_hex.or(fallback_hex).ok_or_else(|| {
        WebError::invalid_param(hex_key, "expected binary payload or hexadecimal string")
    })?;
    decode_hex(hex, MAX_INPUT_BYTES)
}

pub(crate) fn encode_gdfb_bytes(width: u32, height: u32, rgba: &[u8]) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || width > MAX_FB_WIDTH || height > MAX_FB_HEIGHT {
        return None;
    }
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if expected > MAX_GDFB_RGBA_BYTES || rgba.len() != expected {
        return None;
    }
    let mut out = Vec::with_capacity(GDFB_HEADER_BYTES + expected);
    out.extend_from_slice(&GDFB_MAGIC);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(rgba);
    Some(out)
}

pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
