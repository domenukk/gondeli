//! Format sniffing, Shannon entropy calculation, UPX detection, and raw-firmware heuristics.

use std::collections::BTreeMap;

use gndli_core::{ArchId, Confidence, Endianness, read_u32_le};

use crate::fw_containers::firmware_container_raw_hint;
use crate::recipe::{BinaryFormat, PackerInfo, RawHint};

/// Default Shannon entropy threshold (bits/byte) above which a section or image is flagged.
pub const HIGH_ENTROPY_THRESHOLD: f64 = 7.2;

/// Minimum byte length required before flagging high entropy (avoids noise on tiny buffers).
pub const MIN_ENTROPY_SAMPLE_LEN: usize = 256;

/// Maximum confidence ever assigned to a raw-firmware heuristic (`80.00%`).
const MAX_RAW_HINT_BPS: u16 = 8_000;

/// Maximum number of prefix bytes scanned for raw prologue heuristics.
const PROLOGUE_SCAN_LIMIT: usize = 64 * 1024;

/// Maximum number of bytes scanned when searching for the `UPX!` trailer/header magic.
const UPX_SCAN_LIMIT: usize = 16 * 1024 * 1024;

/// Sniff the container format from leading magic bytes.
///
/// Returns [`BinaryFormat::Unknown`] for empty input, and [`BinaryFormat::Raw`] for non-empty
/// inputs that do not match a recognized ELF, PE, or Mach-O signature.
#[must_use]
pub fn detect_format(bytes: &[u8]) -> BinaryFormat {
    if bytes.is_empty() {
        return BinaryFormat::Unknown;
    }
    if bytes.starts_with(b"\x7fELF") {
        return BinaryFormat::Elf;
    }
    if is_macho_magic(bytes) {
        return BinaryFormat::MachO;
    }
    if is_pe_signature(bytes) {
        return BinaryFormat::Pe;
    }
    BinaryFormat::Raw
}

fn is_macho_magic(bytes: &[u8]) -> bool {
    let Some(magic_slice) = bytes.get(0..4) else {
        return false;
    };
    let Ok(magic_arr) = <[u8; 4]>::try_from(magic_slice) else {
        return false;
    };
    let magic = u32::from_be_bytes(magic_arr);
    match magic {
        0xfeed_face // MH_MAGIC (32-bit BE)
            | 0xcefa_edfe // MH_CIGAM (32-bit LE)
            | 0xfeed_facf // MH_MAGIC_64 (64-bit BE)
            | 0xcffa_edfe // MH_CIGAM_64 (64-bit LE)
            | 0xbeba_feca // FAT_CIGAM
            | 0xcafe_babf // FAT_MAGIC_64
            | 0xbfba_feca => true, // FAT_CIGAM_64
        // Disambiguate `FAT_MAGIC` (0xcafebabe) from Java `.class` (major version >= 45).
        0xcafe_babe => !crate::patch_va::is_java_class_magic(bytes),
        _ => false,
    }
}

fn is_pe_signature(bytes: &[u8]) -> bool {
    if !bytes.starts_with(b"MZ") {
        return false;
    }
    let Some(lfanew_slice) = bytes.get(0x3c..0x40) else {
        return false;
    };
    let Ok(lfanew_arr) = <[u8; 4]>::try_from(lfanew_slice) else {
        return false;
    };
    let lfanew = u32::from_le_bytes(lfanew_arr) as usize;
    bytes.get(lfanew..lfanew.saturating_add(4)) == Some(b"PE\0\0".as_slice())
}

/// Compute the Shannon entropy of `bytes` in bits per byte (`0.0..=8.0`).
///
/// Returns `0.0` for empty slices.
#[must_use]
pub fn shannon_entropy(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &byte in bytes {
        counts[usize::from(byte)] += 1;
    }
    let len = bytes.len() as f64;
    let mut entropy = 0.0_f64;
    for &count in &counts {
        if count > 0 {
            let p = (count as f64) / len;
            entropy -= p * p.log2();
        }
    }
    entropy.clamp(0.0, 8.0)
}

/// Inspect `bytes` (and optional parsed section names) for UPX headers or `UPX0`/`UPX1` sections.
///
/// Performs safe, bounds-checked validation of the UPX `l_info` / `p_info` structures when
/// `UPX!` magic is present, never panicking on truncated headers.
#[must_use]
pub fn detect_upx(bytes: &[u8], section_names: &[&str]) -> Option<PackerInfo> {
    const MAGIC: &[u8; 4] = b"UPX!";

    let scan = bytes.get(..bytes.len().min(UPX_SCAN_LIMIT))?;
    let mut fallback_offset: Option<u64> = None;

    for (idx, window) in scan.windows(4).enumerate() {
        if window != MAGIC {
            continue;
        }
        // Standard UPX `l_info` (12 bytes):
        //   l_checksum: u32 (offset -4), l_magic: "UPX!" (0..4),
        //   l_lsize: u16 (4..6), l_version: u8 (6), l_format: u8 (7)
        // Followed by `p_info` (12 bytes) or PackHeader (`p_progid`, `p_filesize`, `p_blocksize`).
        // Also recognize `PackHeader` directly starting with `UPX!`:
        //   magic: "UPX!" (0..4), version: u8 (4), format: u8 (5), method: u8 (6), level: u8 (7).
        if let Some(info) = parse_upx_pack_header(bytes, idx) {
            return Some(info);
        }
        if let Some(info) = parse_upx_l_info(bytes, idx) {
            return Some(info);
        }
        if fallback_offset.is_none() {
            fallback_offset = Some(idx as u64);
        }
    }

    let has_upx_sections = section_names.iter().any(|name| {
        let trimmed = name.trim_end_matches('\0');
        matches!(trimmed, "UPX0" | "UPX1" | "UPX2" | ".UPX0" | ".UPX1")
    });

    if let Some(offset) = fallback_offset {
        // Require either UPX section markers or trailing tail/header placement to avoid spurious
        // matches on raw text unless paired with valid structure; report `UPX!` only if the
        // marker appears alongside a UPX section name or at a plausible `UPX!` magic offset.
        let near_boundary = offset == 0 || (bytes.len() as u64).saturating_sub(offset) <= 64;
        if has_upx_sections || near_boundary {
            return Some(PackerInfo::Upx {
                version_hint: bytes.get(offset as usize + 4).copied(),
                method_hint: None,
                header_offset: offset,
            });
        }
    }

    if has_upx_sections {
        return Some(PackerInfo::Upx {
            version_hint: None,
            method_hint: None,
            header_offset: 0,
        });
    }

    None
}

fn parse_upx_pack_header(bytes: &[u8], idx: usize) -> Option<PackerInfo> {
    // UPX PackHeader: magic(4), version(1), format(1), method(1), level(1),
    // u_adler(4), c_adler(4), u_len(4), c_len(4), u_file_size(4), filter(1), filter_cto(1),
    // n_mru(1), header_checksum(1) -> 32 bytes (or 24 bytes for older versions).
    let hdr = bytes.get(idx..idx.checked_add(24)?)?;
    let version = hdr[4];
    let format = hdr[5];
    let method = hdr[6];
    let level = hdr[7];
    // UPX versions in the wild are roughly 1..=16; format 1..=40; compression methods 2..=15;
    // compression level 1..=10.
    let valid_version = (1..=32).contains(&version);
    let valid_format = (1..=64).contains(&format);
    let valid_method = (2..=32).contains(&method);
    let valid_level = (1..=10).contains(&level);
    if !(valid_version && valid_format && valid_method && valid_level) {
        return None;
    }
    let u_len = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let c_len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    if u_len == 0 || c_len == 0 {
        return None;
    }
    Some(PackerInfo::Upx {
        version_hint: Some(version),
        method_hint: Some(method),
        header_offset: idx as u64,
    })
}

fn parse_upx_l_info(bytes: &[u8], idx: usize) -> Option<PackerInfo> {
    // `l_info` starts at `idx - 4` (l_checksum) and `l_magic` is at `idx`.
    let _checksum = idx.checked_sub(4)?;
    let tail = bytes.get(idx..idx.checked_add(20)?)?;
    let l_lsize = u16::from_le_bytes([tail[4], tail[5]]);
    let l_version = tail[6];
    let l_format = tail[7];
    let p_filesize = u32::from_le_bytes([tail[12], tail[13], tail[14], tail[15]]);
    let p_blocksize = u32::from_le_bytes([tail[16], tail[17], tail[18], tail[19]]);
    if l_lsize == 0 || !(1..=32).contains(&l_version) || !(1..=64).contains(&l_format) {
        return None;
    }
    if p_filesize == 0 || p_blocksize == 0 {
        return None;
    }
    Some(PackerInfo::Upx {
        version_hint: Some(l_version),
        method_hint: None,
        header_offset: idx as u64,
    })
}

/// Detect packer signatures (UPX) or high-entropy payloads across `bytes` and optional
/// `(section_name, section_bytes)` pairs.
#[must_use]
pub fn detect_packer(bytes: &[u8], sections: &[(&str, &[u8])]) -> PackerInfo {
    let names: Vec<&str> = sections.iter().map(|(name, _)| *name).collect();
    if let Some(upx) = detect_upx(bytes, &names) {
        return upx;
    }

    let mut max_entropy = if bytes.len() >= MIN_ENTROPY_SAMPLE_LEN {
        shannon_entropy(bytes)
    } else {
        0.0
    };
    let mut max_section: Option<String> = None;

    for &(name, data) in sections {
        if data.len() < MIN_ENTROPY_SAMPLE_LEN {
            continue;
        }
        let ent = shannon_entropy(data);
        if ent > max_entropy {
            max_entropy = ent;
            max_section = Some(name.to_string());
        }
    }

    if max_entropy >= HIGH_ENTROPY_THRESHOLD {
        PackerInfo::HighEntropy {
            ratio: max_entropy,
            max_section,
        }
    } else {
        PackerInfo::None
    }
}

/// Produce ranked heuristic architecture/entry candidates for a raw firmware blob.
///
/// Covers Cortex-M and ARM32/Cortex-R vector tables, ARM32/Thumb-2, AArch64, RISC-V (32/64),
/// MIPS (32/64 LE/BE), x86/x86_64, PowerPC (32/64 BE), and Xtensa (LE) prologue/return signatures.
/// Never assigns full confidence (`<= 8_000` bps), deduplicates by `(arch, endian)` keeping the
/// highest-confidence candidate, and sorts deterministically by descending confidence, then
/// ascending `(arch, endian, base_addr, entry_point)`.
#[must_use]
pub fn detect_raw_hints(bytes: &[u8]) -> Vec<RawHint> {
    detect_raw_hints_inner(bytes, true)
}

pub(crate) fn detect_raw_arch_hints_only(bytes: &[u8]) -> Vec<RawHint> {
    detect_raw_hints_inner(bytes, false)
}

fn detect_raw_hints_inner(bytes: &[u8], include_containers: bool) -> Vec<RawHint> {
    if bytes.len() < 8 {
        return Vec::new();
    }
    let mut best: BTreeMap<(ArchId, Endianness), RawHint> = BTreeMap::new();
    let mut push = |hint: Option<RawHint>| {
        let Some(h) = hint else {
            return;
        };
        let key = (h.arch, h.endian);
        match best.get_mut(&key) {
            Some(cur) if cur.confidence >= h.confidence => {}
            Some(cur) => *cur = h,
            None => {
                let _prev = best.insert(key, h);
            }
        }
    };

    if include_containers {
        push(firmware_container_raw_hint(bytes));
    }

    push(score_cortex_m_vector_table(bytes));
    push(score_arm32_vector_table(bytes));
    push(score_arm32_prologues(bytes, Endianness::Little));
    push(score_arm32_prologues(bytes, Endianness::Big));
    push(score_thumb_prologues(bytes));
    push(score_aarch64_prologues(bytes));
    push(score_riscv_prologues(bytes));
    push(score_mips_prologues(bytes, Endianness::Little));
    push(score_mips_prologues(bytes, Endianness::Big));
    push(score_x86_64_prologues(bytes));
    push(score_x86_prologues(bytes));
    push(score_powerpc_be_prologues(bytes));
    push(score_xtensa_le_prologues(bytes));

    let mut hints: Vec<RawHint> = best.into_values().collect();
    hints.sort_by(|a, b| {
        b.confidence
            .cmp(&a.confidence)
            .then_with(|| a.arch.cmp(&b.arch))
            .then_with(|| a.endian.cmp(&b.endian))
            .then_with(|| a.base_addr.cmp(&b.base_addr))
            .then_with(|| a.entry_point.cmp(&b.entry_point))
    });
    hints
}

/// Compute the deterministic `ArchId::Custom` hash matching `gndli_sleigh::infer_arch_id`.
#[must_use]
pub fn custom_arch_id_from_language(language_id: &str) -> ArchId {
    let hash = blake3::hash(language_id.as_bytes());
    let b = hash.as_bytes();
    ArchId::Custom(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn score_cortex_m_vector_table(bytes: &[u8]) -> Option<RawHint> {
    // ARM Cortex-M vector table:
    //   [0]: Initial MSP (4- or 8-byte aligned, typically in SRAM 0x2000_0000..0x3FFF_FFFF
    //        or 0x1000_0000..0x20FF_FFFF, non-zero, not 0xFFFF_FFFF)
    //   [1]: Reset_Handler (odd / Thumb bit 0 set, typically in Flash/Code 0x0000_0000..0x1FFF_FFFF)
    //   [2..16]: NMI, HardFault, MemManage, ... (either 0 for reserved or odd Thumb pointers in same region)
    let sp = read_u32_le(bytes, 0)?;
    let reset = read_u32_le(bytes, 4)?;
    if sp == 0 || sp == u32::MAX || (sp & 0x3) != 0 {
        return None;
    }
    if (reset & 1) == 0 || reset == u32::MAX {
        return None;
    }
    let reset_addr = reset & !1;
    let sp_in_sram = (0x1000_0000..0x4000_0000).contains(&sp);
    let reset_in_code =
        reset_addr < 0x2000_0000 || (0x6000_0000..0xa000_0000).contains(&reset_addr);
    if !reset_in_code {
        return None;
    }

    let mut score: u16 = 2_000;
    if sp_in_sram {
        score = score.saturating_add(1_500);
    }
    if (sp & 0x7) == 0 {
        score = score.saturating_add(300);
    }

    let region_mask = reset_addr & 0xfff0_0000;
    let mut valid_vectors = 1u16;
    let mut invalid_vectors = 0u16;
    let max_vecs = (bytes.len() / 4).min(16);
    for idx in 2..max_vecs {
        let Some(vec_word) = read_u32_le(bytes, idx * 4) else {
            break;
        };
        let is_reserved = matches!(idx, 7..=10 | 13);
        if vec_word == 0 {
            if is_reserved {
                score = score.saturating_add(250);
            }
            continue;
        }
        if (vec_word & 1) == 1 && (vec_word & 0xfff0_0000) == region_mask {
            valid_vectors = valid_vectors.saturating_add(1);
            if !is_reserved {
                score = score.saturating_add(300);
            }
        } else {
            invalid_vectors = invalid_vectors.saturating_add(1);
            if !is_reserved {
                score = score.saturating_sub(500);
            }
        }
    }

    if valid_vectors < 2 || invalid_vectors > 3 || score < 3_000 {
        return None;
    }
    let inferred_base = u64::from(reset_addr & 0xffff_0000);
    Some(RawHint {
        arch: ArchId::Thumb,
        endian: Endianness::Little,
        base_addr: Some(inferred_base),
        entry_point: Some(u64::from(reset_addr)),
        confidence: Confidence::new_clamped(score.min(MAX_RAW_HINT_BPS)),
        reason: format!(
            "Cortex-M vector table (SP={sp:#010x}, Reset={reset:#010x}, {valid_vectors} matching Thumb vectors)"
        ),
    })
}

fn score_aarch64_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan_len = bytes.len().min(PROLOGUE_SCAN_LIMIT);
    let mut hits = 0u32;
    let mut rets = 0u32;
    for chunk in bytes[..scan_len].as_chunks::<4>().0 {
        let insn = u32::from_le_bytes(*chunk);
        // `stp x29, x30, [sp, #-imm]!` -> mask 0xffc0_7fff == 0xa980_7bfd (with negative imm7 bit 21)
        if (insn & 0xffc0_7fff) == 0xa980_7bfd && (insn & (1 << 21)) != 0 {
            hits += 1;
        } else if (insn & 0xffc0_7fff) == 0xa900_7bfd {
            // `stp x29, x30, [sp, #imm]`
            hits += 1;
        } else if insn == 0xd65f_03c0 {
            // `ret`
            rets += 1;
        } else if insn == 0xd503_233f || insn == 0xd503_237f {
            // `paciasp` / `pacibsp`
            hits += 1;
        }
    }
    if hits == 0 || (hits + rets) < 2 {
        return None;
    }
    let score = (2_000u32 + hits.saturating_mul(600) + rets.saturating_mul(400))
        .min(u32::from(MAX_RAW_HINT_BPS)) as u16;
    Some(RawHint {
        arch: ArchId::Aarch64,
        endian: Endianness::Little,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!("AArch64 prologue/return patterns ({hits} prologues, {rets} `ret`)"),
    })
}

fn score_riscv_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan_len = bytes.len().min(PROLOGUE_SCAN_LIMIT);
    let mut hits = 0u32;
    let mut rets = 0u32;
    let mut rv32_saves = 0u32;
    let mut rv64_saves = 0u32;
    for chunk in bytes[..scan_len].as_chunks::<2>().0 {
        let half = u16::from_le_bytes(*chunk);
        if half == 0x8082 {
            // `c.ret` (`c.jr ra`)
            rets += 1;
        } else if (half & 0xef83) == 0x6101 && half != 0x6101 {
            // `c.addi16sp`
            hits += 1;
        }
    }
    for chunk in bytes[..scan_len].as_chunks::<4>().0 {
        let insn = u32::from_le_bytes(*chunk);
        if insn == 0x0000_8067 {
            // `ret` (`jalr x0, 0(x1)`)
            rets += 1;
        } else if (insn & 0x800f_ffff) == 0x8001_0113 {
            // `addi sp, sp, -imm`
            hits += 1;
        } else if (insn & 0x01ff_f07f) == 0x0011_2023 {
            // `sw ra, imm(sp)` (RV32)
            rv32_saves += 1;
            hits += 1;
        } else if (insn & 0x01ff_f07f) == 0x0011_3023 {
            // `sd ra, imm(sp)` (RV64)
            rv64_saves += 1;
            hits += 1;
        }
    }
    if hits < 2 || rets == 0 {
        return None;
    }
    let arch = if rv32_saves > rv64_saves {
        ArchId::Riscv32
    } else {
        ArchId::Riscv64
    };
    let score = (1_800u32 + hits.saturating_mul(500) + rets.saturating_mul(400))
        .min(u32::from(MAX_RAW_HINT_BPS - 1_000)) as u16;
    Some(RawHint {
        arch,
        endian: Endianness::Little,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!("RISC-V stack/return patterns ({hits} sp-adjust, {rets} `ret`)"),
    })
}

fn score_arm32_vector_table(bytes: &[u8]) -> Option<RawHint> {
    if bytes.len() < 32 {
        return None;
    }
    let mut matches = 0u32;
    for idx in 0..8 {
        let word = read_u32_le(bytes, idx * 4)?;
        let top = word & 0xff00_0000;
        // `b <rel24>` (0xea...) or `ldr pc, [pc, #imm]` (0xe59f_f...)
        if top == 0xea00_0000 || (word & 0xffff_f000) == 0xe59f_f000 {
            matches += 1;
        }
    }
    if matches < 5 {
        return None;
    }
    let score = (3_000u32 + matches.saturating_mul(600)).min(u32::from(MAX_RAW_HINT_BPS)) as u16;
    Some(RawHint {
        arch: ArchId::Arm,
        endian: Endianness::Little,
        base_addr: Some(0),
        entry_point: Some(0),
        confidence: Confidence::new_clamped(score),
        reason: format!("ARM32 exception vector table ({matches}/8 branch/ldr-pc slots)"),
    })
}

fn score_arm32_prologues(bytes: &[u8], endian: Endianness) -> Option<RawHint> {
    let scan_len = bytes.len().min(PROLOGUE_SCAN_LIMIT);
    let mut pushes = 0u32;
    let mut rets = 0u32;
    for chunk in bytes[..scan_len].as_chunks::<4>().0 {
        let w = endian.read_u32(*chunk);
        if (w & 0xffff_4000) == 0xe92d_4000 && (w & 0x3fff) != 0 {
            // `push {..., lr}` (`stmdb sp!, {..., lr}`)
            pushes += 1;
        } else if w == 0xe12f_ff1e || (w & 0xffff_8000) == 0xe8bd_8000 {
            // `bx lr` or `pop {..., pc}`
            rets += 1;
        }
    }
    if pushes == 0 || rets == 0 || (pushes + rets) < 3 {
        return None;
    }
    let score = (1_900u32 + pushes.saturating_mul(600) + rets.saturating_mul(400))
        .min(u32::from(MAX_RAW_HINT_BPS - 1_000)) as u16;
    Some(RawHint {
        arch: ArchId::Arm,
        endian,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "ARM32/Cortex-R {endian} prologue/return patterns ({pushes} push-lr, {rets} ret)"
        ),
    })
}

fn score_thumb_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan_len = bytes.len().min(PROLOGUE_SCAN_LIMIT);
    let halves: &[[u8; 2]] = bytes[..scan_len].as_chunks::<2>().0;
    let mut pushes = 0u32;
    let mut pops = 0u32;
    let mut bx_lr = 0u32;
    let mut i = 0usize;
    while i < halves.len() {
        let h = u16::from_le_bytes(halves[i]);
        if (h & 0xff00) == 0xb500 && (h & 0x00ff) != 0 {
            // `push {r..., lr}` (16-bit Thumb)
            pushes += 1;
        } else if h == 0xe92d && i + 1 < halves.len() {
            let h2 = u16::from_le_bytes(halves[i + 1]);
            if (h2 & 0x4000) != 0 && (h2 & 0xa000) == 0 {
                // `push.w {..., lr}` (32-bit Thumb-2)
                pushes += 1;
                i += 2;
                continue;
            }
        } else if (h & 0xff00) == 0xbd00 && (h & 0x00ff) != 0 {
            // `pop {r..., pc}`
            pops += 1;
        } else if h == 0x4770 {
            // `bx lr`
            bx_lr += 1;
        }
        i += 1;
    }
    let rets = pops + bx_lr;
    if pushes < 2 || rets < 2 {
        return None;
    }
    let score = (1_600u32 + pushes.saturating_mul(400) + rets.saturating_mul(300))
        .min(u32::from(MAX_RAW_HINT_BPS - 1_500)) as u16;
    Some(RawHint {
        arch: ArchId::Thumb,
        endian: Endianness::Little,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "Thumb/Thumb-2 prologue/return patterns ({pushes} push-lr, {rets} pop-pc/bx-lr)"
        ),
    })
}

fn score_mips_prologues(bytes: &[u8], endian: Endianness) -> Option<RawHint> {
    let scan_len = bytes.len().min(PROLOGUE_SCAN_LIMIT);
    let mut hits32 = 0u32;
    let mut hits64 = 0u32;
    let mut rets = 0u32;
    for chunk in bytes[..scan_len].as_chunks::<4>().0 {
        let w = endian.read_u32(*chunk);
        if (w & 0xffff_8000) == 0x27bd_8000 || (w & 0xffff_0000) == 0xafbf_0000 {
            // `addiu $sp, $sp, -imm` / `sw $ra, imm($sp)`
            hits32 += 1;
        } else if (w & 0xffff_8000) == 0x67bd_8000 || (w & 0xffff_0000) == 0xffbf_0000 {
            // `daddiu $sp, $sp, -imm` / `sd $ra, imm($sp)`
            hits64 += 1;
        } else if (w & 0xffff_0000) == 0x3c1c_0000 {
            // `lui $gp, imm`
            hits32 += 1;
        } else if w == 0x03e0_0008 {
            // `jr $ra`
            rets += 1;
        }
    }
    let total_hits = hits32 + hits64;
    if total_hits < 2 || rets == 0 {
        return None;
    }
    let arch = if hits64 > hits32 {
        ArchId::Mips64
    } else {
        ArchId::Mips32
    };
    let score = (2_000u32 + total_hits.saturating_mul(600) + rets.saturating_mul(500))
        .min(u32::from(MAX_RAW_HINT_BPS - 1_000)) as u16;
    Some(RawHint {
        arch,
        endian,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "MIPS {endian} prologue/return patterns ({total_hits} prologues, {rets} `jr $ra`)"
        ),
    })
}

fn score_x86_64_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan = &bytes[..bytes.len().min(PROLOGUE_SCAN_LIMIT)];
    let mut strong = 0u32;
    let mut sub_rsp = 0u32;
    let mut rets = 0u32;
    for (i, &b) in scan.iter().enumerate() {
        if b == 0xc3 {
            rets += 1;
        }
        if scan.get(i..i + 4) == Some(&[0x55, 0x48, 0x89, 0xe5])
            || scan.get(i..i + 4) == Some(&[0xf3, 0x0f, 0x1e, 0xfa])
        {
            // `push rbp; mov rbp, rsp` or `endbr64`
            strong += 1;
        } else if scan.get(i..i + 3) == Some(&[0x48, 0x83, 0xec])
            || scan.get(i..i + 3) == Some(&[0x48, 0x81, 0xec])
        {
            // `sub rsp, imm`
            sub_rsp += 1;
        }
    }
    let total = strong + sub_rsp;
    if rets == 0 || (strong == 0 && sub_rsp < 2) || total < 2 {
        return None;
    }
    let score =
        (1_800u32 + strong.saturating_mul(750) + sub_rsp.saturating_mul(350) + rets.min(8) * 150)
            .min(u32::from(MAX_RAW_HINT_BPS - 800)) as u16;
    Some(RawHint {
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "x86_64 prologue/return patterns ({strong} frame/endbr64, {sub_rsp} sub-rsp, {rets} `ret`)"
        ),
    })
}

fn score_x86_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan = &bytes[..bytes.len().min(PROLOGUE_SCAN_LIMIT)];
    let mut strong = 0u32;
    let mut sub_esp = 0u32;
    let mut rets = 0u32;
    for (i, &b) in scan.iter().enumerate() {
        if b == 0xc3 {
            rets += 1;
        }
        if scan.get(i..i + 3) == Some(&[0x55, 0x89, 0xe5])
            || scan.get(i..i + 4) == Some(&[0xf3, 0x0f, 0x1e, 0xfb])
        {
            // `push ebp; mov ebp, esp` or `endbr32`
            strong += 1;
        } else if scan.get(i..i + 2) == Some(&[0x83, 0xec]) && (i == 0 || scan[i - 1] != 0x48) {
            // `sub esp, imm8` (excluding `48 83 ec` x86_64 `sub rsp`)
            sub_esp += 1;
        }
    }
    let total = strong + sub_esp;
    if rets == 0 || (strong == 0 && sub_esp < 3) || total < 2 {
        return None;
    }
    let score =
        (1_600u32 + strong.saturating_mul(650) + sub_esp.saturating_mul(250) + rets.min(8) * 120)
            .min(u32::from(MAX_RAW_HINT_BPS - 1_200)) as u16;
    Some(RawHint {
        arch: ArchId::X86,
        endian: Endianness::Little,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "x86 prologue/return patterns ({strong} frame/endbr32, {sub_esp} sub-esp, {rets} `ret`)"
        ),
    })
}

fn score_powerpc_be_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan_len = bytes.len().min(PROLOGUE_SCAN_LIMIT);
    let mut hits32 = 0u32;
    let mut hits64 = 0u32;
    let mut blr = 0u32;
    for chunk in bytes[..scan_len].as_chunks::<4>().0 {
        let w = u32::from_be_bytes(*chunk);
        if w == 0x7c08_02a6 || w == 0x7c08_03a6 || (w & 0xffff_8000) == 0x9421_8000 {
            // `mflr r0`, `mtlr r0`, or `stwu r1, -imm(r1)`
            hits32 += 1;
        } else if (w & 0xffff_8000) == 0xf821_8000 {
            // `stdu r1, -imm(r1)`
            hits64 += 1;
        } else if w == 0x4e80_0020 {
            // `blr`
            blr += 1;
        }
    }
    let total = hits32 + hits64;
    if total < 2 || blr == 0 {
        return None;
    }
    let lang = if hits64 > 0 && hits64 >= hits32 / 2 {
        "PowerPC:BE:64:default"
    } else {
        "PowerPC:BE:32:default"
    };
    let score = (2_000u32 + total.saturating_mul(600) + blr.saturating_mul(500))
        .min(u32::from(MAX_RAW_HINT_BPS - 1_000)) as u16;
    Some(RawHint {
        arch: custom_arch_id_from_language(lang),
        endian: Endianness::Big,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "PowerPC BE ({lang}) prologue/return patterns ({total} prologues, {blr} `blr`)"
        ),
    })
}

fn score_xtensa_le_prologues(bytes: &[u8]) -> Option<RawHint> {
    let scan = &bytes[..bytes.len().min(PROLOGUE_SCAN_LIMIT)];
    let mut entries = 0u32;
    let mut retw = 0u32;
    for i in 0..scan.len() {
        if i + 3 <= scan.len()
            && scan[i] == 0x36
            && (scan[i + 1] & 0x0f) == 0x01
            && (scan[i + 1] >> 4) != 0
            && scan[i + 2] <= 0x0f
        {
            // `entry sp, imm12` (Xtensa windowed ABI, 24-bit LE).
            entries += 1;
        }
        if scan.get(i..i + 2) == Some(&[0x1d, 0xf0]) {
            // `retw.n` (16-bit narrow windowed return, 0xf01d LE).
            retw += 1;
        }
    }
    if entries < 2 || retw == 0 {
        return None;
    }
    let score = (1_800u32 + entries.saturating_mul(600) + retw.saturating_mul(450))
        .min(u32::from(MAX_RAW_HINT_BPS - 1_200)) as u16;
    Some(RawHint {
        arch: custom_arch_id_from_language("Xtensa:LE:32:default"),
        endian: Endianness::Little,
        base_addr: None,
        entry_point: None,
        confidence: Confidence::new_clamped(score),
        reason: format!(
            "Xtensa LE prologue/return patterns ({entries} `entry sp`, {retw} `retw.n`)"
        ),
    })
}
