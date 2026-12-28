// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room parser for generic Android `boot.img` (v0–v4, `ANDROID!` magic) and
//! `vendor_boot` (v3–v4, `VNDRBOOT` magic) container headers and page-aligned slices.
//!
//! Strictly bounds-checked using `u64` checked arithmetic before indexing, `#![forbid(unsafe_code)]`,
//! zero-copy for kernel/ramdisk/DTB slices, and `wasm32-unknown-unknown`-clean.

use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::fw_containers::{fw_err, read_cstr_lossy, read_u32_le, read_u64_le};

/// 8-byte magic string for Android `boot.img` headers.
pub const ANDROID_BOOT_MAGIC: &[u8; 8] = b"ANDROID!";

/// 8-byte magic string for Android `vendor_boot` headers.
pub const VENDOR_BOOT_MAGIC: &[u8; 8] = b"VNDRBOOT";

/// Fixed page size (4 KiB) mandated by Android `boot.img` v3 and v4.
pub const ANDROID_BOOT_V3_PAGE_SIZE: u32 = 4096;

/// Minimum accepted power-of-two page size for v0–v2 boot images and `vendor_boot`.
const MIN_BOOT_PAGE_SIZE: u32 = 2048;

/// Maximum accepted power-of-two page size (16 MiB).
const MAX_BOOT_PAGE_SIZE: u32 = 16 * 1024 * 1024;

const BOOT_HDR_V0_SIZE: u32 = 1632;
const BOOT_HDR_V1_SIZE: u32 = 1648;
const BOOT_HDR_V2_SIZE: u32 = 1660;
const BOOT_HDR_V3_SIZE: u32 = 1580;
const BOOT_HDR_V4_SIZE: u32 = 1584;

const VENDOR_BOOT_HDR_V3_SIZE: u32 = 2112;
const VENDOR_BOOT_HDR_V4_SIZE: u32 = 2128;

/// Validated byte range of an embedded boot-image section inside the input slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AndroidBootSlice {
    /// Byte offset from the start of the container.
    pub offset: usize,
    /// Exact payload length in bytes (excluding trailing page padding).
    pub size: usize,
}

/// Owned, serializable header metadata parsed from an Android `boot.img` (v0–v4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AndroidBootHeader {
    /// Header format version (`0..=4`).
    pub header_version: u32,
    /// Declared header size in bytes (1632 for v0, explicit field for v1–v4).
    pub header_size: u32,
    /// Flash page size in bytes (always 4096 for v3–v4).
    pub page_size: u32,
    /// Packed OS version / patch-level field.
    pub os_version: u32,
    /// Optional 32-bit kernel load address (v0–v2).
    pub kernel_addr: Option<u32>,
    /// Optional 32-bit ramdisk load address (v0–v2).
    pub ramdisk_addr: Option<u32>,
    /// Optional 32-bit second-stage bootloader load address (v0–v2).
    pub second_addr: Option<u32>,
    /// Optional 32-bit tags/ATAGS load address (v0–v2).
    pub tags_addr: Option<u32>,
    /// Optional 64-bit DTB load address (v2).
    pub dtb_addr: Option<u64>,
    /// Optional 16-byte product name (v0–v2).
    pub name: String,
    /// Kernel command line (`cmdline` concatenated with `extra_cmdline` when non-empty).
    pub cmdline: String,
    /// Optional 32-byte digest/ID field (v0–v2).
    pub id: [u8; 32],
    /// Validated kernel slice offset/size (`None` when `kernel_size == 0`).
    pub kernel_range: Option<AndroidBootSlice>,
    /// Validated ramdisk slice offset/size (`None` when `ramdisk_size == 0`).
    pub ramdisk_range: Option<AndroidBootSlice>,
    /// Validated second-stage slice offset/size (`None` when absent or `0`).
    pub second_range: Option<AndroidBootSlice>,
    /// Validated recovery DTBO slice offset/size (v1–v2, `None` when absent or `0`).
    pub recovery_dtbo_range: Option<AndroidBootSlice>,
    /// Validated DTB slice offset/size (v2, `None` when absent or `0`).
    pub dtb_range: Option<AndroidBootSlice>,
    /// Validated trailing boot-signature slice offset/size (v4, `None` when absent or `0`).
    pub signature_range: Option<AndroidBootSlice>,
}

/// Parsed Android `boot.img` borrowing its kernel, ramdisk, and optional DTB slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AndroidBootImage<'a> {
    /// Parsed header metadata and validated offsets.
    pub header: AndroidBootHeader,
    /// Borrowed kernel payload slice (empty if `kernel_size == 0`).
    pub kernel: &'a [u8],
    /// Borrowed ramdisk payload slice (empty if `ramdisk_size == 0`).
    pub ramdisk: &'a [u8],
    /// Borrowed DTB payload slice when present (v2 with `dtb_size > 0`).
    pub dtb: Option<&'a [u8]>,
}

/// Owned, serializable header metadata parsed from an Android `vendor_boot` (v3–v4) image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VendorBootHeader {
    /// Header format version (`3` or `4`).
    pub header_version: u32,
    /// Declared header size in bytes (`>= 2112` for v3, `>= 2128` for v4).
    pub header_size: u32,
    /// Flash page size in bytes.
    pub page_size: u32,
    /// Physical kernel load address.
    pub kernel_addr: u32,
    /// Physical ramdisk load address.
    pub ramdisk_addr: u32,
    /// Physical kernel tags load address.
    pub tags_addr: u32,
    /// Physical DTB load address.
    pub dtb_addr: u64,
    /// Optional product name (up to 16 bytes).
    pub name: String,
    /// Vendor kernel command line (up to 2048 bytes).
    pub cmdline: String,
    /// Validated vendor ramdisk slice (`None` when `vendor_ramdisk_size == 0`).
    pub vendor_ramdisk_range: Option<AndroidBootSlice>,
    /// Validated DTB slice (`None` when `dtb_size == 0`).
    pub dtb_range: Option<AndroidBootSlice>,
    /// v4 vendor ramdisk table entry count (`0` for v3).
    pub vendor_ramdisk_table_entry_num: u32,
    /// v4 vendor ramdisk table entry size (`0` for v3).
    pub vendor_ramdisk_table_entry_size: u32,
    /// Validated v4 vendor ramdisk table slice (`None` for v3 or size `0`).
    pub vendor_ramdisk_table_range: Option<AndroidBootSlice>,
    /// Validated v4 bootconfig slice (`None` for v3 or size `0`).
    pub bootconfig_range: Option<AndroidBootSlice>,
}

/// Parsed Android `vendor_boot` image borrowing its vendor ramdisk and optional DTB slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VendorBootImage<'a> {
    /// Parsed `vendor_boot` header metadata.
    pub header: VendorBootHeader,
    /// Borrowed vendor ramdisk bytes (empty if `vendor_ramdisk_size == 0`).
    pub vendor_ramdisk: &'a [u8],
    /// Borrowed DTB bytes when `dtb_size > 0`.
    pub dtb: Option<&'a [u8]>,
}

/// Fast check whether `bytes` begins with `ANDROID!`.
#[must_use]
pub fn looks_like_android_boot(bytes: &[u8]) -> bool {
    bytes.len() >= 44 && bytes.starts_with(ANDROID_BOOT_MAGIC)
}

/// Fast check whether `bytes` begins with `VNDRBOOT`.
#[must_use]
pub fn looks_like_vendor_boot(bytes: &[u8]) -> bool {
    bytes.len() >= 44 && bytes.starts_with(VENDOR_BOOT_MAGIC)
}

/// Parse an Android `boot.img` (v0–v4) header and validate all embedded payload ranges.
pub fn parse_android_boot(bytes: &[u8]) -> Result<AndroidBootImage<'_>, LoaderError> {
    if bytes.len() < 44 {
        return Err(fw_err("Android boot image truncated before magic/version"));
    }
    if !bytes.starts_with(ANDROID_BOOT_MAGIC) {
        return Err(fw_err(
            "invalid Android boot image magic (expected `ANDROID!`)",
        ));
    }
    let header_version = read_u32_le(bytes, 40)?;
    match header_version {
        0..=2 => parse_android_boot_v0_v2(bytes, header_version),
        3..=4 => parse_android_boot_v3_v4(bytes, header_version),
        other => Err(fw_err(format!(
            "unsupported Android boot image header version {other}"
        ))),
    }
}

/// Parse an Android `vendor_boot` (v3–v4) header and validate all embedded payload ranges.
pub fn parse_vendor_boot(bytes: &[u8]) -> Result<VendorBootImage<'_>, LoaderError> {
    if bytes.len() < 16 {
        return Err(fw_err("vendor_boot image truncated before magic/version"));
    }
    if !bytes.starts_with(VENDOR_BOOT_MAGIC) {
        return Err(fw_err("invalid vendor_boot magic (expected `VNDRBOOT`)"));
    }
    let header_version = read_u32_le(bytes, 8)?;
    let min_hdr = match header_version {
        3 => VENDOR_BOOT_HDR_V3_SIZE,
        4 => VENDOR_BOOT_HDR_V4_SIZE,
        other => {
            return Err(fw_err(format!(
                "unsupported vendor_boot header version {other} (expected 3 or 4)"
            )));
        }
    };
    if bytes.len() < min_hdr as usize {
        return Err(fw_err(format!(
            "vendor_boot v{header_version} header truncated (need {min_hdr} bytes, got {})",
            bytes.len()
        )));
    }
    let page_size = read_u32_le(bytes, 12)?;
    validate_page_size(page_size, MIN_BOOT_PAGE_SIZE, "vendor_boot")?;
    let kernel_addr = read_u32_le(bytes, 16)?;
    let ramdisk_addr = read_u32_le(bytes, 20)?;
    let vendor_ramdisk_size = read_u32_le(bytes, 24)?;
    let cmdline = read_cstr_lossy(&bytes[28..2076]);
    let tags_addr = read_u32_le(bytes, 2076)?;
    let name = read_cstr_lossy(&bytes[2080..2096]);
    let header_size = read_u32_le(bytes, 2096)?;
    let max_hdr = page_size.max(65_536);
    if header_size < min_hdr || header_size > max_hdr {
        return Err(fw_err(format!(
            "vendor_boot v{header_version} header_size {header_size} out of range {min_hdr}..={max_hdr}"
        )));
    }
    if bytes.len() < header_size as usize {
        return Err(fw_err("vendor_boot truncated before declared header_size"));
    }
    let dtb_size = read_u32_le(bytes, 2100)?;
    let dtb_addr = read_u64_le(bytes, 2104)?;

    let (table_size, table_num, table_entry_size, bootconfig_size) = if header_version == 4 {
        (
            read_u32_le(bytes, 2112)?,
            read_u32_le(bytes, 2116)?,
            read_u32_le(bytes, 2120)?,
            read_u32_le(bytes, 2124)?,
        )
    } else {
        (0, 0, 0, 0)
    };
    if header_version == 4 && table_num > 0 {
        let min_table = u64::from(table_num)
            .checked_mul(u64::from(table_entry_size))
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing vendor_boot ramdisk table size".to_string(),
            })?;
        if min_table > u64::from(table_size) {
            return Err(fw_err(format!(
                "vendor_boot ramdisk table entries ({min_table} bytes) exceed table_size {table_size}"
            )));
        }
    }

    let page = u64::from(page_size);
    let mut cursor = align_up_u64(u64::from(header_size), page)?;
    let vendor_ramdisk_range = take_paged_section(
        bytes,
        &mut cursor,
        u64::from(vendor_ramdisk_size),
        page,
        "vendor_ramdisk",
    )?;
    let dtb_range = take_paged_section(bytes, &mut cursor, u64::from(dtb_size), page, "dtb")?;
    let vendor_ramdisk_table_range = take_paged_section(
        bytes,
        &mut cursor,
        u64::from(table_size),
        page,
        "vendor_ramdisk_table",
    )?;
    let bootconfig_range = take_paged_section(
        bytes,
        &mut cursor,
        u64::from(bootconfig_size),
        page,
        "bootconfig",
    )?;

    let vendor_ramdisk = slice_bytes(bytes, vendor_ramdisk_range);
    let dtb = dtb_range.map(|r| &bytes[r.offset..r.offset + r.size]);

    Ok(VendorBootImage {
        header: VendorBootHeader {
            header_version,
            header_size,
            page_size,
            kernel_addr,
            ramdisk_addr,
            tags_addr,
            dtb_addr,
            name,
            cmdline,
            vendor_ramdisk_range,
            dtb_range,
            vendor_ramdisk_table_entry_num: table_num,
            vendor_ramdisk_table_entry_size: table_entry_size,
            vendor_ramdisk_table_range,
            bootconfig_range,
        },
        vendor_ramdisk,
        dtb,
    })
}

fn parse_android_boot_v0_v2(
    bytes: &[u8],
    header_version: u32,
) -> Result<AndroidBootImage<'_>, LoaderError> {
    let min_hdr = match header_version {
        0 => BOOT_HDR_V0_SIZE,
        1 => BOOT_HDR_V1_SIZE,
        _ => BOOT_HDR_V2_SIZE,
    };
    if bytes.len() < min_hdr as usize {
        return Err(fw_err(format!(
            "Android boot v{header_version} header truncated (need {min_hdr} bytes, got {})",
            bytes.len()
        )));
    }
    let kernel_size = read_u32_le(bytes, 8)?;
    let kernel_addr = read_u32_le(bytes, 12)?;
    let ramdisk_size = read_u32_le(bytes, 16)?;
    let ramdisk_addr = read_u32_le(bytes, 20)?;
    let second_size = read_u32_le(bytes, 24)?;
    let second_addr = read_u32_le(bytes, 28)?;
    let tags_addr = read_u32_le(bytes, 32)?;
    let page_size = read_u32_le(bytes, 36)?;
    validate_page_size(page_size, min_hdr, "Android boot")?;
    let os_version = read_u32_le(bytes, 44)?;
    let name = read_cstr_lossy(&bytes[48..64]);
    let cmd_base = read_cstr_lossy(&bytes[64..576]);
    let mut id = [0u8; 32];
    id.copy_from_slice(&bytes[576..608]);
    let cmd_extra = read_cstr_lossy(&bytes[608..1632]);
    let cmdline = if cmd_extra.is_empty() {
        cmd_base
    } else if cmd_base.is_empty() {
        cmd_extra
    } else {
        format!("{cmd_base} {cmd_extra}")
    };

    let (dtbo_size, header_size) = if header_version >= 1 {
        let ds = read_u32_le(bytes, 1632)?;
        let hs = read_u32_le(bytes, 1644)?;
        if hs < min_hdr || hs > page_size {
            return Err(fw_err(format!(
                "Android boot v{header_version} header_size {hs} out of range {min_hdr}..={page_size}"
            )));
        }
        if bytes.len() < hs as usize {
            return Err(fw_err(format!(
                "Android boot v{header_version} truncated before declared header_size {hs}"
            )));
        }
        (ds, hs)
    } else {
        (0, BOOT_HDR_V0_SIZE)
    };
    let (dtb_size, dtb_addr) = if header_version >= 2 {
        (read_u32_le(bytes, 1648)?, Some(read_u64_le(bytes, 1652)?))
    } else {
        (0, None)
    };

    let page = u64::from(page_size);
    let mut cursor = page;
    let kernel_range =
        take_paged_section(bytes, &mut cursor, u64::from(kernel_size), page, "kernel")?;
    let ramdisk_range =
        take_paged_section(bytes, &mut cursor, u64::from(ramdisk_size), page, "ramdisk")?;
    let second_range =
        take_paged_section(bytes, &mut cursor, u64::from(second_size), page, "second")?;
    let recovery_dtbo_range = take_paged_section(
        bytes,
        &mut cursor,
        u64::from(dtbo_size),
        page,
        "recovery_dtbo",
    )?;
    let dtb_range = take_paged_section(bytes, &mut cursor, u64::from(dtb_size), page, "dtb")?;

    let kernel = slice_bytes(bytes, kernel_range);
    let ramdisk = slice_bytes(bytes, ramdisk_range);
    let dtb = dtb_range.map(|r| &bytes[r.offset..r.offset + r.size]);

    Ok(AndroidBootImage {
        header: AndroidBootHeader {
            header_version,
            header_size,
            page_size,
            os_version,
            kernel_addr: Some(kernel_addr),
            ramdisk_addr: Some(ramdisk_addr),
            second_addr: Some(second_addr),
            tags_addr: Some(tags_addr),
            dtb_addr,
            name,
            cmdline,
            id,
            kernel_range,
            ramdisk_range,
            second_range,
            recovery_dtbo_range,
            dtb_range,
            signature_range: None,
        },
        kernel,
        ramdisk,
        dtb,
    })
}

fn parse_android_boot_v3_v4(
    bytes: &[u8],
    header_version: u32,
) -> Result<AndroidBootImage<'_>, LoaderError> {
    let min_hdr = if header_version == 3 {
        BOOT_HDR_V3_SIZE
    } else {
        BOOT_HDR_V4_SIZE
    };
    if bytes.len() < min_hdr as usize {
        return Err(fw_err(format!(
            "Android boot v{header_version} header truncated (need {min_hdr} bytes, got {})",
            bytes.len()
        )));
    }
    let kernel_size = read_u32_le(bytes, 8)?;
    let ramdisk_size = read_u32_le(bytes, 12)?;
    let os_version = read_u32_le(bytes, 16)?;
    let header_size = read_u32_le(bytes, 20)?;
    if header_size < min_hdr || header_size > ANDROID_BOOT_V3_PAGE_SIZE {
        return Err(fw_err(format!(
            "Android boot v{header_version} header_size {header_size} out of range {min_hdr}..={ANDROID_BOOT_V3_PAGE_SIZE}"
        )));
    }
    if bytes.len() < header_size as usize {
        return Err(fw_err(format!(
            "Android boot v{header_version} truncated before declared header_size {header_size}"
        )));
    }
    let cmdline = read_cstr_lossy(&bytes[44..1580]);
    let signature_size = if header_version == 4 {
        read_u32_le(bytes, 1580)?
    } else {
        0
    };

    let page = u64::from(ANDROID_BOOT_V3_PAGE_SIZE);
    let mut cursor = page;
    let kernel_range =
        take_paged_section(bytes, &mut cursor, u64::from(kernel_size), page, "kernel")?;
    let ramdisk_range =
        take_paged_section(bytes, &mut cursor, u64::from(ramdisk_size), page, "ramdisk")?;
    let signature_range = take_paged_section(
        bytes,
        &mut cursor,
        u64::from(signature_size),
        page,
        "boot_signature",
    )?;

    let kernel = slice_bytes(bytes, kernel_range);
    let ramdisk = slice_bytes(bytes, ramdisk_range);

    Ok(AndroidBootImage {
        header: AndroidBootHeader {
            header_version,
            header_size,
            page_size: ANDROID_BOOT_V3_PAGE_SIZE,
            os_version,
            kernel_addr: None,
            ramdisk_addr: None,
            second_addr: None,
            tags_addr: None,
            dtb_addr: None,
            name: String::new(),
            cmdline,
            id: [0u8; 32],
            kernel_range,
            ramdisk_range,
            second_range: None,
            recovery_dtbo_range: None,
            dtb_range: None,
            signature_range,
        },
        kernel,
        ramdisk,
        dtb: None,
    })
}

fn validate_page_size(page_size: u32, min_hdr: u32, label: &str) -> Result<(), LoaderError> {
    if !page_size.is_power_of_two()
        || !(MIN_BOOT_PAGE_SIZE..=MAX_BOOT_PAGE_SIZE).contains(&page_size)
        || page_size < min_hdr
    {
        return Err(fw_err(format!(
            "{label} invalid page_size {page_size} (must be power of two in {}..={MAX_BOOT_PAGE_SIZE})",
            MIN_BOOT_PAGE_SIZE.max(min_hdr)
        )));
    }
    Ok(())
}

fn align_up_u64(value: u64, page: u64) -> Result<u64, LoaderError> {
    if value == 0 {
        return Ok(0);
    }
    let pages = value.div_ceil(page);
    pages
        .checked_mul(page)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "aligning Android boot section size".to_string(),
        })
}

fn take_paged_section(
    bytes: &[u8],
    cursor: &mut u64,
    size: u64,
    page: u64,
    name: &str,
) -> Result<Option<AndroidBootSlice>, LoaderError> {
    if size == 0 {
        return Ok(None);
    }
    let start = *cursor;
    let end = start
        .checked_add(size)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: format!("computing end offset of Android boot section `{name}`"),
        })?;
    let input_len = bytes.len() as u64;
    if end > input_len {
        return Err(LoaderError::TruncatedSegment {
            name: name.to_string(),
            offset: start,
            end,
            input_len,
        });
    }
    let padded = align_up_u64(size, page)?;
    *cursor = start
        .checked_add(padded)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: format!("advancing cursor past Android boot section `{name}`"),
        })?;
    let off_u = usize::try_from(start).map_err(|_err| LoaderError::AddressOverflow {
        context: format!("converting `{name}` offset to usize"),
    })?;
    let size_u = usize::try_from(size).map_err(|_err| LoaderError::AddressOverflow {
        context: format!("converting `{name}` size to usize"),
    })?;
    Ok(Some(AndroidBootSlice {
        offset: off_u,
        size: size_u,
    }))
}

fn slice_bytes(bytes: &[u8], range: Option<AndroidBootSlice>) -> &[u8] {
    match range {
        Some(r) => &bytes[r.offset..r.offset + r.size],
        None => &[],
    }
}
