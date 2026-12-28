// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room firmware container parsers and Mach-O extensions.
//!
//! All parsers are `#![forbid(unsafe_code)]`, `wasm32-unknown-unknown`-clean, deterministic
//! (`BTreeMap`/`BTreeSet`), and strictly bounded against truncated headers, integer overflows,
//! indefinite-length BER encodings, and decompression/allocation bombs:
//! - [`hex_srec_uf2`]: Intel HEX (`00..=05`), Motorola S-Record (`S0..S9`), and UF2 (512-byte
//!   blocks with family ID metadata).
//! - [`asn1_im4p`]: ASN.1 DER `IM4P` image-payload container and bounded `complzss` LZSS
//!   decompressor (`MAX_LZSS_OUT = 256 MiB`, Adler-32 verified).
//! - [`android_boot`]: Android `boot.img` (v0–v4, `ANDROID!`) and `vendor_boot` (v3–v4,
//!   `VNDRBOOT`) header/slice parsers.
//! - [`ftab`]: Generic `FTAB` table-of-contents container (`rkosftab` magic at offset `0x20`).
//! - [`fwsg_mbn`]: Generic `FWSG` v1 trailing segment-table loader and `MBN` (v3/v5/v6) image
//!   header parser.
//! - [`macho_ext`]: Mach-O `MH_FILESET` (`LC_FILESET_ENTRY`) enumeration/seeding and
//!   `LC_DYLD_CHAINED_FIXUPS` header/starts/imports parsing.

#![forbid(unsafe_code)]

use core::fmt;

use gndli_core::{ArchId, Confidence, Endianness};
use serde::{Deserialize, Serialize};

use crate::detect::{detect_format, detect_raw_arch_hints_only};
use crate::error::LoaderError;
use crate::recipe::{BinaryFormat, RawHint};

pub mod android_boot;
pub mod asn1_im4p;
pub mod ftab;
pub mod fwsg_mbn;
pub mod hex_srec_uf2;
pub mod macho_ext;

pub use android_boot::{
    ANDROID_BOOT_MAGIC, ANDROID_BOOT_V3_PAGE_SIZE, AndroidBootHeader, AndroidBootImage,
    AndroidBootSlice, VENDOR_BOOT_MAGIC, VendorBootHeader, VendorBootImage,
    looks_like_android_boot, looks_like_vendor_boot, parse_android_boot, parse_vendor_boot,
};
pub use asn1_im4p::{
    COMPLZSS_HEADER_LEN, COMPLZSS_MAGIC, ComplzssHeader, Im4pImage, Im4pMetadata, MAX_LZSS_OUT,
    decompress_complzss, decompress_complzss_bounded, looks_like_complzss, looks_like_im4p,
    parse_complzss_header, parse_im4p, parse_im4p_metadata,
};
pub use ftab::{
    FTAB_ENTRY_SIZE, FTAB_HEADER_LEN, FTAB_MAGIC, FTAB_MAGIC_OFFSET, FtabEntry, FtabImage,
    MAX_FTAB_ENTRIES, looks_like_ftab, parse_ftab,
};
pub use fwsg_mbn::{
    FWSG_ENTRY_SIZE, FWSG_MAGIC, FWSG_PERM_EXEC, FWSG_PERM_READ, FWSG_PERM_WRITE,
    FWSG_TRAILER_SIZE, FWSG_VERSION_1, FwsgImage, FwsgSegment, FwsgSegmentSpec, MAX_FWSG_SEGMENTS,
    MBN_V3_V5_HEADER_SIZE, MBN_V6_HEADER_SIZE, MbnHeader, MbnVersion, encode_fwsg_v1,
    looks_like_fwsg, looks_like_mbn, parse_fwsg, parse_mbn,
};
pub use hex_srec_uf2::{
    IntelHexImage, MAX_UF2_BLOCKS, SrecImage, UF2_BLOCK_SIZE, UF2_FLAG_EXTENSION_TAGS,
    UF2_FLAG_FAMILY_ID_PRESENT, UF2_FLAG_FILE_CONTAINER, UF2_FLAG_MD5_PRESENT,
    UF2_FLAG_NOT_MAIN_FLASH, UF2_MAGIC_END, UF2_MAGIC_START0, UF2_MAGIC_START1, UF2_MAX_PAYLOAD,
    Uf2BlockInfo, Uf2FamilyInfo, Uf2Image, looks_like_ihex, looks_like_srec, looks_like_uf2,
    parse_intel_hex, parse_motorola_srec, parse_uf2, uf2_family_arch_hint,
};
pub use macho_ext::{
    ChainedFixupsHeader, ChainedFixupsInfo, ChainedImport, ChainedSegmentStarts,
    DYLD_CHAINED_IMPORT, DYLD_CHAINED_IMPORT_ADDEND, DYLD_CHAINED_IMPORT_ADDEND64,
    DYLD_CHAINED_PTR_START_MULTI, DYLD_CHAINED_PTR_START_NONE, FilesetEntry, FilesetImage,
    FilesetSeedCtx, FilesetSeedStats, LC_DYLD_CHAINED_FIXUPS, LC_FILESET_ENTRY, MH_FILESET,
    looks_like_macho_fileset, parse_macho_chained_fixups, parse_macho_fileset,
    seed_macho_fileset_into,
};

/// Upper bound (`256 MiB`) enforced on decoded firmware container payloads.
pub const MAX_FW_CONTAINER_BYTES: usize = 256 * 1024 * 1024;

/// Maximum input size parsed eagerly when synthesizing a [`RawHint`] for text/UF2 containers.
const MAX_HINT_PARSE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum `complzss` output size decompressed eagerly during heuristic sniffing (16 MiB).
const MAX_HINT_LZSS_BYTES: usize = 16 * 1024 * 1024;

/// Maximum confidence (in basis points) emitted by firmware-container raw hints (matches
/// `detect::MAX_RAW_HINT_BPS`).
const CONTAINER_HINT_CONFIDENCE_BPS: u16 = 8_000;

/// Recognized firmware container wrapper kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FirmwareContainerKind {
    /// Intel HEX ASCII record stream (types `00..=05`).
    IntelHex,
    /// Motorola S-Record ASCII stream (`S0..S9`).
    MotorolaSrec,
    /// UF2 512-byte block firmware stream.
    Uf2,
    /// ASN.1 DER `IM4P` image payload wrapper.
    Im4p,
    /// Raw `complzss` LZSS-compressed firmware payload.
    Complzss,
    /// Android `boot.img` (v0–v4, `ANDROID!`).
    AndroidBoot,
    /// Android `vendor_boot` (v3–v4, `VNDRBOOT`).
    AndroidVendorBoot,
    /// Generic `FTAB` table-of-contents container (`rkosftab` magic at offset `0x20`).
    Ftab,
    /// Generic `FWSG` v1 trailing segment-table container.
    Fwsg,
    /// MBN (v3/v5/v6) multi-segment boot image.
    Mbn,
    /// Mach-O `MH_FILESET` collection (`filetype == 0xc`).
    MachoFileset,
}

impl FirmwareContainerKind {
    /// Short canonical identifier for this container kind.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::IntelHex => "ihex",
            Self::MotorolaSrec => "srec",
            Self::Uf2 => "uf2",
            Self::Im4p => "im4p",
            Self::Complzss => "complzss",
            Self::AndroidBoot => "android-boot",
            Self::AndroidVendorBoot => "android-vendor-boot",
            Self::Ftab => "ftab",
            Self::Fwsg => "fwsg",
            Self::Mbn => "mbn",
            Self::MachoFileset => "macho-fileset",
        }
    }
}

impl fmt::Display for FirmwareContainerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// High-level summary returned by [`inspect_firmware_container`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareContainerSummary {
    /// Detected container format.
    pub kind: FirmwareContainerKind,
    /// Best-effort inferred target architecture, when determinable from metadata or payload.
    pub arch_hint: Option<ArchId>,
    /// Best-effort inferred byte order, when determinable.
    pub endian_hint: Option<Endianness>,
    /// Declared or inferred primary load/base address, if present.
    pub base_addr: Option<u64>,
    /// Declared or inferred entry-point address, if present.
    pub entry_point: Option<u64>,
    /// Number of logical segments/regions or entries inside the container.
    pub region_count: usize,
    /// Total payload byte length inside the container (compressed size for `complzss`).
    pub payload_bytes: u64,
    /// Concise human-readable description suitable for diagnostics and load plans.
    pub description: String,
}

#[derive(Clone, Copy)]
struct ArchHintPair {
    arch: ArchId,
    endian: Endianness,
}

/// Fast magic/header sniff for supported firmware container formats.
///
/// Order avoids misclassifying unambiguous binary formats (ELF/Mach-O/PE, Android boot, UF2,
/// `complzss`, `IM4P`, `FWSG`) as text records or magicless `MBN` headers.
#[must_use]
pub fn detect_firmware_container(bytes: &[u8]) -> Option<FirmwareContainerKind> {
    if bytes.is_empty() {
        return None;
    }
    if looks_like_macho_fileset(bytes) {
        return Some(FirmwareContainerKind::MachoFileset);
    }
    if looks_like_android_boot(bytes) {
        return Some(FirmwareContainerKind::AndroidBoot);
    }
    if looks_like_vendor_boot(bytes) {
        return Some(FirmwareContainerKind::AndroidVendorBoot);
    }
    if looks_like_complzss(bytes) {
        return Some(FirmwareContainerKind::Complzss);
    }
    if looks_like_im4p(bytes) {
        return Some(FirmwareContainerKind::Im4p);
    }
    if looks_like_uf2(bytes) {
        return Some(FirmwareContainerKind::Uf2);
    }
    if looks_like_fwsg(bytes) {
        return Some(FirmwareContainerKind::Fwsg);
    }
    if matches!(
        detect_format(bytes),
        BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
    ) || bytes.starts_with(b"\0asm")
    {
        return None;
    }
    if looks_like_ftab(bytes) {
        return Some(FirmwareContainerKind::Ftab);
    }
    if looks_like_ihex(bytes) {
        return Some(FirmwareContainerKind::IntelHex);
    }
    if looks_like_srec(bytes) {
        return Some(FirmwareContainerKind::MotorolaSrec);
    }
    if looks_like_mbn(bytes) {
        return Some(FirmwareContainerKind::Mbn);
    }
    None
}

/// Detect, validate, and summarize the firmware container in `bytes`.
///
/// Returns `Ok(None)` when `bytes` does not match any supported firmware container signature, and
/// `Err` when a matched signature fails strict structural validation.
pub fn inspect_firmware_container(
    bytes: &[u8],
) -> Result<Option<FirmwareContainerSummary>, LoaderError> {
    let Some(kind) = detect_firmware_container(bytes) else {
        return Ok(None);
    };
    let summary = match kind {
        FirmwareContainerKind::IntelHex => {
            let img = parse_intel_hex(bytes)?;
            let probe = probe_payload_arch(&img.data);
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: img.regions.first().map(|r| r.vaddr),
                entry_point: img.start_addr,
                region_count: img.regions.len(),
                payload_bytes: img.data.len() as u64,
                description: format!(
                    "Intel HEX image ({} record(s), {} region(s), {} payload bytes)",
                    img.record_count,
                    img.regions.len(),
                    img.data.len()
                ),
            }
        }
        FirmwareContainerKind::MotorolaSrec => {
            let img = parse_motorola_srec(bytes)?;
            let probe = probe_payload_arch(&img.data);
            let hdr_note = img
                .header
                .as_deref()
                .map_or_else(String::new, |h| format!(", header=`{h}`"));
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: img.regions.first().map(|r| r.vaddr),
                entry_point: img.start_addr,
                region_count: img.regions.len(),
                payload_bytes: img.data.len() as u64,
                description: format!(
                    "Motorola S-Record image ({} record(s), {} region(s), {} payload bytes{hdr_note})",
                    img.record_count,
                    img.regions.len(),
                    img.data.len()
                ),
            }
        }
        FirmwareContainerKind::Uf2 => {
            let img = parse_uf2(bytes)?;
            let fam = img
                .family_ids
                .iter()
                .copied()
                .find_map(uf2_family_arch_hint);
            let probe = fam
                .map(|f| ArchHintPair {
                    arch: f.arch,
                    endian: f.endian,
                })
                .or_else(|| probe_payload_arch(&img.data));
            let fam_note = match fam {
                Some(f) => format!(", family={} ({:#010x})", f.label, f.family_id),
                None => img
                    .family_ids
                    .iter()
                    .next()
                    .map_or_else(String::new, |id| format!(", family={id:#010x}")),
            };
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: (!img.regions.is_empty()).then_some(u64::from(img.base_addr)),
                entry_point: None,
                region_count: img.regions.len(),
                payload_bytes: img.data.len() as u64,
                description: format!(
                    "UF2 image ({} block(s), {} region(s), {} payload bytes{fam_note})",
                    img.total_blocks,
                    img.regions.len(),
                    img.data.len()
                ),
            }
        }
        FirmwareContainerKind::Im4p => {
            let img = parse_im4p(bytes)?;
            let probe = if img.is_complzss {
                probe_complzss_arch(img.payload)
            } else {
                probe_payload_arch(img.payload)
            };
            let comp_note = if img.is_complzss { ", complzss" } else { "" };
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: None,
                entry_point: None,
                region_count: 1,
                payload_bytes: img.payload.len() as u64,
                description: format!(
                    "IM4P container (type=`{}`, desc=`{}`, {} bytes{comp_note})",
                    img.payload_type,
                    img.description,
                    img.payload.len()
                ),
            }
        }
        FirmwareContainerKind::Complzss => {
            let hdr = parse_complzss_header(bytes)?;
            let probe = probe_complzss_arch(bytes);
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: None,
                entry_point: None,
                region_count: 1,
                payload_bytes: u64::from(hdr.compressed_size),
                description: format!(
                    "complzss LZSS payload (v{}, {} -> {} bytes, adler32={:#010x})",
                    hdr.version, hdr.compressed_size, hdr.uncompressed_size, hdr.adler32
                ),
            }
        }
        FirmwareContainerKind::AndroidBoot => {
            let img = parse_android_boot(bytes)?;
            let probe = probe_payload_arch(img.kernel);
            let mut region_count = 0usize;
            if img.header.kernel_range.is_some() {
                region_count += 1;
            }
            if img.header.ramdisk_range.is_some() {
                region_count += 1;
            }
            if img.header.dtb_range.is_some() {
                region_count += 1;
            }
            let base = img.header.kernel_addr.map(u64::from);
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: base,
                entry_point: base,
                region_count,
                payload_bytes: img.kernel.len() as u64,
                description: format!(
                    "Android boot.img v{} (page={}, kernel={} B, ramdisk={} B, dtb={} B)",
                    img.header.header_version,
                    img.header.page_size,
                    img.kernel.len(),
                    img.ramdisk.len(),
                    img.dtb.map_or(0, <[u8]>::len)
                ),
            }
        }
        FirmwareContainerKind::AndroidVendorBoot => {
            let img = parse_vendor_boot(bytes)?;
            let probe = probe_payload_arch(img.vendor_ramdisk);
            let region_count = usize::from(img.header.vendor_ramdisk_range.is_some())
                + usize::from(img.header.dtb_range.is_some());
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: Some(u64::from(img.header.ramdisk_addr)),
                entry_point: None,
                region_count,
                payload_bytes: img.vendor_ramdisk.len() as u64,
                description: format!(
                    "Android vendor_boot v{} (page={}, ramdisk={} B, dtb={} B)",
                    img.header.header_version,
                    img.header.page_size,
                    img.vendor_ramdisk.len(),
                    img.dtb.map_or(0, <[u8]>::len)
                ),
            }
        }
        FirmwareContainerKind::Ftab => {
            let img = parse_ftab(bytes)?;
            let probe = img
                .entry_bytes(bytes, b"rkos")
                .or_else(|| {
                    img.entries.first().and_then(|e| {
                        let s = e.offset as usize;
                        bytes.get(s..s.saturating_add(e.len as usize))
                    })
                })
                .and_then(probe_payload_arch);
            let total_bytes: u64 = img.entries.iter().map(|e| u64::from(e.len)).sum();
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: None,
                entry_point: None,
                region_count: img.entries.len(),
                payload_bytes: total_bytes,
                description: format!(
                    "FTAB container (gen={}, valid={}, {} entry/entries, {} payload bytes)",
                    img.generation,
                    img.valid,
                    img.entries.len(),
                    total_bytes
                ),
            }
        }
        FirmwareContainerKind::Fwsg => {
            let img = parse_fwsg(bytes)?;
            let probe = img.segments.first().and_then(|seg| {
                let start = usize::try_from(seg.file_offset).unwrap_or(bytes.len());
                let len = usize::try_from(seg.file_size).unwrap_or(0);
                bytes
                    .get(start..start.saturating_add(len))
                    .and_then(probe_payload_arch)
            });
            let total_bytes: u64 = img.segments.iter().map(|s| s.file_size).sum();
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: Some(img.base_addr),
                entry_point: Some(img.base_addr),
                region_count: img.segments.len(),
                payload_bytes: total_bytes,
                description: format!(
                    "FWSG v{} segment trailer ({} segment(s), base={:#x})",
                    img.version,
                    img.segments.len(),
                    img.base_addr
                ),
            }
        }
        FirmwareContainerKind::Mbn => {
            let hdr = parse_mbn(bytes)?;
            let code_start = usize::try_from(hdr.code_offset).unwrap_or(bytes.len());
            let code_len = hdr.code_size as usize;
            let probe = bytes
                .get(code_start..code_start.saturating_add(code_len))
                .and_then(probe_payload_arch);
            let ver = match hdr.version {
                MbnVersion::V3 => 3,
                MbnVersion::V5 => 5,
                MbnVersion::V6 => 6,
            };
            FirmwareContainerSummary {
                kind,
                arch_hint: probe.map(|p| p.arch),
                endian_hint: probe.map(|p| p.endian),
                base_addr: (hdr.version == MbnVersion::V3).then_some(u64::from(hdr.image_dest_ptr)),
                entry_point: (hdr.version == MbnVersion::V3)
                    .then_some(u64::from(hdr.image_dest_ptr)),
                region_count: 1,
                payload_bytes: u64::from(hdr.code_size),
                description: format!(
                    "MBN v{ver} image (id={}, code={} B, total={} B)",
                    hdr.image_id, hdr.code_size, hdr.total_size
                ),
            }
        }
        FirmwareContainerKind::MachoFileset => {
            let Some(fs) = parse_macho_fileset(bytes)? else {
                return Ok(None);
            };
            let arch = macho_cputype_arch(fs.cputype);
            FirmwareContainerSummary {
                kind,
                arch_hint: arch,
                endian_hint: Some(fs.endian),
                base_addr: fs.entries.iter().map(|e| e.vmaddr).min(),
                entry_point: None,
                region_count: fs.entries.len(),
                payload_bytes: bytes.len() as u64,
                description: format!(
                    "Mach-O MH_FILESET ({} entry/entries, cputype={:#x})",
                    fs.entries.len(),
                    fs.cputype
                ),
            }
        }
    };
    Ok(Some(summary))
}

/// Synthesize a [`RawHint`] when `bytes` is a recognized firmware container with an inferable
/// architecture (used by [`crate::detect_raw_hints`] and downstream `LoaderAgent` plans).
pub(crate) fn firmware_container_raw_hint(bytes: &[u8]) -> Option<RawHint> {
    let kind = detect_firmware_container(bytes)?;
    if kind == FirmwareContainerKind::MachoFileset {
        return None;
    }
    if matches!(
        kind,
        FirmwareContainerKind::IntelHex
            | FirmwareContainerKind::MotorolaSrec
            | FirmwareContainerKind::Uf2
    ) && bytes.len() > MAX_HINT_PARSE_BYTES
    {
        return None;
    }
    let Ok(Some(summary)) = inspect_firmware_container(bytes) else {
        return None;
    };
    let arch = summary.arch_hint?;
    let endian = summary
        .endian_hint
        .or_else(|| arch.default_endianness())
        .unwrap_or(Endianness::Little);
    Some(RawHint {
        arch,
        endian,
        base_addr: summary.base_addr,
        entry_point: summary.entry_point,
        confidence: Confidence::new_clamped(CONTAINER_HINT_CONFIDENCE_BPS),
        reason: summary.description,
    })
}

fn probe_complzss_arch(bytes: &[u8]) -> Option<ArchHintPair> {
    let Ok(hdr) = parse_complzss_header(bytes) else {
        return None;
    };
    if (hdr.uncompressed_size as usize) > MAX_HINT_LZSS_BYTES {
        return None;
    }
    let Ok(decoded) = decompress_complzss_bounded(bytes, MAX_HINT_LZSS_BYTES) else {
        return None;
    };
    probe_payload_arch(&decoded)
}

fn probe_payload_arch(payload: &[u8]) -> Option<ArchHintPair> {
    if payload.len() < 4 {
        return None;
    }
    // Linux arm64 Image header magic `ARM\x64` at offset 0x38.
    if payload.get(0x38..0x3c) == Some(b"ARM\x64".as_slice()) {
        return Some(ArchHintPair {
            arch: ArchId::Aarch64,
            endian: Endianness::Little,
        });
    }
    // ELF header check.
    if payload.len() >= 20 && payload.starts_with(b"\x7fELF") {
        let endian = match payload[5] {
            1 => Endianness::Little,
            2 => Endianness::Big,
            _ => return None,
        };
        let machine = endian.read_u16([payload[18], payload[19]]);
        let arch = match machine {
            3 => ArchId::X86,
            62 => ArchId::X86_64,
            40 => ArchId::Arm,
            183 => ArchId::Aarch64,
            243 if payload[4] == 1 => ArchId::Riscv32,
            243 if payload[4] == 2 => ArchId::Riscv64,
            8 if payload[4] == 1 => ArchId::Mips32,
            8 if payload[4] == 2 => ArchId::Mips64,
            _ => return None,
        };
        return Some(ArchHintPair { arch, endian });
    }
    // Thin Mach-O header check.
    if payload.len() >= 8 {
        let magic = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
        let endian = match magic {
            0xfeed_face | 0xfeed_facf => Some(Endianness::Big),
            0xcefa_edfe | 0xcffa_edfe => Some(Endianness::Little),
            _ => None,
        };
        if let Some(endian) = endian {
            let cputype = endian.read_u32([payload[4], payload[5], payload[6], payload[7]]);
            if let Some(arch) = macho_cputype_arch(cputype) {
                return Some(ArchHintPair { arch, endian });
            }
        }
    }
    // Fallback to raw prologue/vector-table hints (without re-entering container sniffing).
    detect_raw_arch_hints_only(payload)
        .into_iter()
        .next()
        .map(|h| ArchHintPair {
            arch: h.arch,
            endian: h.endian,
        })
}

const fn macho_cputype_arch(cputype: u32) -> Option<ArchId> {
    match cputype {
        0x0000_0007 => Some(ArchId::X86),
        0x0100_0007 => Some(ArchId::X86_64),
        0x0000_000c => Some(ArchId::Arm),
        0x0100_000c | 0x0200_000c => Some(ArchId::Aarch64),
        _ => None,
    }
}

pub(crate) fn fw_err(msg: impl Into<String>) -> LoaderError {
    LoaderError::Transform(msg.into())
}

pub(crate) fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, LoaderError> {
    if off.checked_add(core::mem::size_of::<u32>()).is_none() {
        return Err(LoaderError::AddressOverflow {
            context: format!("reading u32_le at {off:#x}"),
        });
    }
    gndli_core::read_u32_le(bytes, off)
        .ok_or_else(|| fw_err(format!("truncated u32_le at offset {off:#x}")))
}

pub(crate) fn read_u32_be(bytes: &[u8], off: usize) -> Result<u32, LoaderError> {
    if off.checked_add(core::mem::size_of::<u32>()).is_none() {
        return Err(LoaderError::AddressOverflow {
            context: format!("reading u32_be at {off:#x}"),
        });
    }
    gndli_core::read_u32_be(bytes, off)
        .ok_or_else(|| fw_err(format!("truncated u32_be at offset {off:#x}")))
}

pub(crate) fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, LoaderError> {
    if off.checked_add(core::mem::size_of::<u64>()).is_none() {
        return Err(LoaderError::AddressOverflow {
            context: format!("reading u64_le at {off:#x}"),
        });
    }
    gndli_core::read_u64_le(bytes, off)
        .ok_or_else(|| fw_err(format!("truncated u64_le at offset {off:#x}")))
}

pub(crate) fn read_cstr_lossy(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}
