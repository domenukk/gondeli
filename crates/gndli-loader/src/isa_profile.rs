// SPDX-License-Identifier: MIT OR Apache-2.0
//! Container-level [`IsaFeatureProfile`] detection from ELF flags, GNU/Android notes, dynamic
//! entries, architecture attribute sections, and Mach-O CPU subtypes.

use gndli_core::{ArchId, Endianness, IsaFeatureProfile};
use object::elf::{
    ELFCLASS32, ELFCLASS64, ELFDATA2LSB, ELFDATA2MSB, PT_DYNAMIC, PT_NOTE, SHT_NOTE,
};

use crate::recipe::BinaryFormat;

const NT_GNU_PROPERTY_TYPE_0: u32 = 5;
const NT_ANDROID_MEMTAG: u32 = 4;

const GNU_PROPERTY_AARCH64_FEATURE_1_AND: u32 = 0xc000_0000;
const GNU_PROPERTY_AARCH64_FEATURE_PAUTH: u32 = 0xc000_0001;
const GNU_PROPERTY_AARCH64_FEATURE_1_BTI: u32 = 1 << 0;
const GNU_PROPERTY_AARCH64_FEATURE_1_PAC: u32 = 1 << 1;

const GNU_PROPERTY_X86_FEATURE_1_AND: u32 = 0xc000_0002;
const GNU_PROPERTY_X86_FEATURE_1_IBT: u32 = 1 << 0;
const GNU_PROPERTY_X86_FEATURE_1_SHSTK: u32 = 1 << 1;
const GNU_PROPERTY_X86_ISA_1_NEEDED: u32 = 0xc000_8002;
const GNU_PROPERTY_X86_ISA_1_USED: u32 = 0xc001_0002;
const GNU_PROPERTY_X86_ISA_1_V3: u32 = 1 << 2;
const GNU_PROPERTY_X86_ISA_1_V4: u32 = 1 << 3;
const GNU_PROPERTY_X86_FEATURE_2_NEEDED: u32 = 0xc000_8001;
const GNU_PROPERTY_X86_FEATURE_2_USED: u32 = 0xc001_0001;
const GNU_PROPERTY_X86_FEATURE_2_X87: u32 = 1 << 2;
const GNU_PROPERTY_X86_FEATURE_2_SSE: u32 = 1 << 3;
const GNU_PROPERTY_X86_FEATURE_2_SSE2: u32 = 1 << 4;

const DT_NULL: u64 = 0;
const DT_AARCH64_BTI_PLT: u64 = 0x7000_0001;
const DT_AARCH64_PAC_PLT: u64 = 0x7000_0003;
const DT_AARCH64_MEMTAG_MODE: u64 = 0x7000_0009;

const EF_ARM_ABI_FLOAT_HARD: u32 = 0x0000_0400;
const EF_RISCV_RVC: u32 = 0x0000_0001;
const EF_RISCV_FLOAT_ABI_MASK: u32 = 0x0000_0006;
const EF_RISCV_FLOAT_ABI_SINGLE: u32 = 0x0000_0002;
const EF_RISCV_FLOAT_ABI_DOUBLE: u32 = 0x0000_0004;
const EF_RISCV_FLOAT_ABI_QUAD: u32 = 0x0000_0006;
const EF_RISCV_CHERIABI: u32 = 0x0001_0000;
const EF_AARCH64_CHERI_PURECAP: u32 = 0x0001_0000;
const EF_MIPS_ABI_MASK: u32 = 0x0000_f000;
const EF_MIPS_ABI_CHERIABI: u32 = 0x0000_c000;

const SHT_PROC_ATTRIBUTES: u32 = 0x7000_0003;
const CPU_SUBTYPE_MASK: u32 = 0x00ff_ffff;
const CPU_SUBTYPE_ARM64E: u32 = 2;
const MAX_ELF_TABLE_ENTRIES: usize = 4_096;
const MAX_NOTE_BYTES: usize = 256 * 1024;
const MAX_DYN_ENTRIES: usize = 4_096;
const MAX_ATTR_BYTES: usize = 64 * 1024;

struct ElfHeaderMeta {
    is_64: bool,
    endian: Endianness,
    e_phoff: u64,
    e_shoff: u64,
    e_flags: u32,
    e_phentsize: usize,
    e_phnum: usize,
    e_shentsize: usize,
    e_shnum: usize,
}

/// Detect an [`IsaFeatureProfile`] from raw ELF `e_flags`, `PT_NOTE`/`SHT_NOTE` GNU/Android
/// property notes, `PT_DYNAMIC` tags, and RISC-V/ARM attribute sections.
///
/// Always begins from [`IsaFeatureProfile::from_arch_default`] and ignores truncated or malformed
/// optional sections/notes rather than failing, so callers get a conservative deterministic union.
#[must_use]
pub fn detect_from_elf_notes_or_flags(bytes: &[u8], arch: ArchId) -> IsaFeatureProfile {
    let mut profile = IsaFeatureProfile::from_arch_default(arch);
    if bytes.len() < 16 || !bytes.starts_with(b"\x7fELF") {
        return profile;
    }
    let is_64 = match bytes[4] {
        ELFCLASS32 => false,
        ELFCLASS64 => true,
        _ => return profile,
    };
    let endian = match bytes[5] {
        ELFDATA2LSB => Endianness::Little,
        ELFDATA2MSB => Endianness::Big,
        _ => return profile,
    };
    let Some(hdr) = parse_elf_header(bytes, is_64, endian) else {
        return profile;
    };

    profile |= flags_to_profile(arch, hdr.e_flags);
    profile |= scan_program_headers(bytes, &hdr, arch);
    profile |= scan_section_headers(bytes, &hdr, arch);
    profile
}

fn scan_program_headers(bytes: &[u8], hdr: &ElfHeaderMeta, arch: ArchId) -> IsaFeatureProfile {
    let min_ent = if hdr.is_64 { 56usize } else { 32usize };
    if hdr.e_phnum == 0 || hdr.e_phentsize < min_ent {
        return IsaFeatureProfile::empty();
    }
    let mut out = IsaFeatureProfile::empty();
    let count = hdr.e_phnum.min(MAX_ELF_TABLE_ENTRIES);
    for idx in 0..count {
        let Some(off_u64) = hdr
            .e_phoff
            .checked_add((idx as u64).saturating_mul(hdr.e_phentsize as u64))
        else {
            break;
        };
        let Some(base) = bounded_slice(bytes, off_u64, min_ent as u64, min_ent) else {
            break;
        };
        let Some(p_type) = read_u32(base, 0, hdr.endian) else {
            break;
        };
        let (p_offset, p_filesz, p_align) = if hdr.is_64 {
            let (Some(o), Some(s), Some(a)) = (
                read_u64(base, 8, hdr.endian),
                read_u64(base, 32, hdr.endian),
                read_u64(base, 48, hdr.endian),
            ) else {
                break;
            };
            (o, s, a)
        } else {
            let (Some(o), Some(s), Some(a)) = (
                read_u32(base, 4, hdr.endian),
                read_u32(base, 16, hdr.endian),
                read_u32(base, 28, hdr.endian),
            ) else {
                break;
            };
            (u64::from(o), u64::from(s), u64::from(a))
        };
        if p_type == PT_NOTE
            && let Some(region) = bounded_slice(bytes, p_offset, p_filesz, MAX_NOTE_BYTES)
        {
            out |= parse_notes(region, hdr.is_64, hdr.endian, p_align, arch);
        } else if p_type == PT_DYNAMIC
            && let Some(region) = bounded_slice(bytes, p_offset, p_filesz, MAX_DYN_ENTRIES * 16)
        {
            out |= parse_dynamic(region, hdr.is_64, hdr.endian, arch);
        }
    }
    out
}

fn scan_section_headers(bytes: &[u8], hdr: &ElfHeaderMeta, arch: ArchId) -> IsaFeatureProfile {
    let min_ent = if hdr.is_64 { 64usize } else { 40usize };
    if hdr.e_shnum == 0 || hdr.e_shentsize < min_ent {
        return IsaFeatureProfile::empty();
    }
    let mut out = IsaFeatureProfile::empty();
    let count = hdr.e_shnum.min(MAX_ELF_TABLE_ENTRIES);
    for idx in 0..count {
        let Some(off_u64) = hdr
            .e_shoff
            .checked_add((idx as u64).saturating_mul(hdr.e_shentsize as u64))
        else {
            break;
        };
        let Some(base) = bounded_slice(bytes, off_u64, min_ent as u64, min_ent) else {
            break;
        };
        let Some(sh_type) = read_u32(base, 4, hdr.endian) else {
            break;
        };
        let (sh_offset, sh_size, sh_align) = if hdr.is_64 {
            let (Some(o), Some(s), Some(a)) = (
                read_u64(base, 24, hdr.endian),
                read_u64(base, 32, hdr.endian),
                read_u64(base, 48, hdr.endian),
            ) else {
                break;
            };
            (o, s, a)
        } else {
            let (Some(o), Some(s), Some(a)) = (
                read_u32(base, 16, hdr.endian),
                read_u32(base, 20, hdr.endian),
                read_u32(base, 32, hdr.endian),
            ) else {
                break;
            };
            (u64::from(o), u64::from(s), u64::from(a))
        };
        if sh_type == SHT_NOTE
            && let Some(region) = bounded_slice(bytes, sh_offset, sh_size, MAX_NOTE_BYTES)
        {
            out |= parse_notes(region, hdr.is_64, hdr.endian, sh_align, arch);
        } else if sh_type == SHT_PROC_ATTRIBUTES
            && let Some(region) = bounded_slice(bytes, sh_offset, sh_size, MAX_ATTR_BYTES)
        {
            out |= parse_build_attributes(region, hdr.endian, arch);
        }
    }
    out
}

fn parse_notes(
    region: &[u8],
    is_64: bool,
    endian: Endianness,
    align_hint: u64,
    arch: ArchId,
) -> IsaFeatureProfile {
    let mut out = IsaFeatureProfile::empty();
    let note_align = if is_64 && align_hint == 8 {
        8usize
    } else {
        4usize
    };
    let prop_align = if is_64 { 8usize } else { 4usize };
    let mut pos = 0usize;
    while pos.saturating_add(12) <= region.len() {
        let (Some(namesz), Some(descsz), Some(n_type)) = (
            read_u32(region, pos, endian),
            read_u32(region, pos + 4, endian),
            read_u32(region, pos + 8, endian),
        ) else {
            break;
        };
        let Ok(nlen) = usize::try_from(namesz) else {
            break;
        };
        let Ok(dlen) = usize::try_from(descsz) else {
            break;
        };
        let name_start = pos + 12;
        let Some(name_end) = name_start.checked_add(nlen) else {
            break;
        };
        let Some(desc_start) = align_up(name_end, note_align) else {
            break;
        };
        let Some(desc_end) = desc_start.checked_add(dlen) else {
            break;
        };
        if desc_end > region.len() {
            break;
        }
        let name = &region[name_start..name_end];
        let desc = &region[desc_start..desc_end];
        if (name == b"GNU\0" || name == b"GNU") && n_type == NT_GNU_PROPERTY_TYPE_0 {
            out |= parse_gnu_properties(desc, endian, prop_align, arch);
        } else if (name == b"Android\0" || name == b"Android")
            && n_type == NT_ANDROID_MEMTAG
            && arch == ArchId::Aarch64
            && desc.iter().any(|&b| b != 0)
        {
            out |= IsaFeatureProfile::MTE;
        }
        let Some(next) = align_up(desc_end, note_align) else {
            break;
        };
        if next <= pos {
            break;
        }
        pos = next;
    }
    out
}

fn parse_gnu_properties(
    desc: &[u8],
    endian: Endianness,
    prop_align: usize,
    arch: ArchId,
) -> IsaFeatureProfile {
    let mut out = IsaFeatureProfile::empty();
    let mut pos = 0usize;
    while pos.saturating_add(8) <= desc.len() {
        let (Some(pr_type), Some(pr_datasz)) =
            (read_u32(desc, pos, endian), read_u32(desc, pos + 4, endian))
        else {
            break;
        };
        let Ok(dlen) = usize::try_from(pr_datasz) else {
            break;
        };
        let d_start = pos + 8;
        let Some(d_end) = d_start.checked_add(dlen) else {
            break;
        };
        if d_end > desc.len() {
            break;
        }
        let data = &desc[d_start..d_end];
        match arch {
            ArchId::Aarch64 => {
                if pr_type == GNU_PROPERTY_AARCH64_FEATURE_1_AND
                    && let Some(bits) = read_u32(data, 0, endian)
                {
                    if (bits & GNU_PROPERTY_AARCH64_FEATURE_1_BTI) != 0 {
                        out |= IsaFeatureProfile::BTI;
                    }
                    if (bits & GNU_PROPERTY_AARCH64_FEATURE_1_PAC) != 0 {
                        out |= IsaFeatureProfile::PAC;
                    }
                } else if pr_type == GNU_PROPERTY_AARCH64_FEATURE_PAUTH {
                    out |= IsaFeatureProfile::PAC;
                }
            }
            ArchId::X86 | ArchId::X86_64 => {
                if pr_type == GNU_PROPERTY_X86_FEATURE_1_AND
                    && let Some(bits) = read_u32(data, 0, endian)
                {
                    if (bits & (GNU_PROPERTY_X86_FEATURE_1_IBT | GNU_PROPERTY_X86_FEATURE_1_SHSTK))
                        != 0
                    {
                        out |= IsaFeatureProfile::CET;
                    }
                } else if (pr_type == GNU_PROPERTY_X86_ISA_1_NEEDED
                    || pr_type == GNU_PROPERTY_X86_ISA_1_USED)
                    && let Some(bits) = read_u32(data, 0, endian)
                {
                    if (bits & GNU_PROPERTY_X86_ISA_1_V3) != 0 {
                        out |= IsaFeatureProfile::AVX2;
                    }
                    if (bits & GNU_PROPERTY_X86_ISA_1_V4) != 0 {
                        out |= IsaFeatureProfile::AVX2 | IsaFeatureProfile::AVX512;
                    }
                } else if (pr_type == GNU_PROPERTY_X86_FEATURE_2_NEEDED
                    || pr_type == GNU_PROPERTY_X86_FEATURE_2_USED)
                    && let Some(bits) = read_u32(data, 0, endian)
                {
                    if (bits & (GNU_PROPERTY_X86_FEATURE_2_X87 | GNU_PROPERTY_X86_FEATURE_2_SSE))
                        != 0
                    {
                        out |= IsaFeatureProfile::FLOAT32;
                    }
                    if (bits & (GNU_PROPERTY_X86_FEATURE_2_X87 | GNU_PROPERTY_X86_FEATURE_2_SSE2))
                        != 0
                    {
                        out |= IsaFeatureProfile::FLOAT64;
                    }
                }
            }
            _ => {}
        }
        let Some(next) = align_up(d_end, prop_align) else {
            break;
        };
        if next <= pos {
            break;
        }
        pos = next;
    }
    out
}

fn parse_dynamic(
    region: &[u8],
    is_64: bool,
    endian: Endianness,
    arch: ArchId,
) -> IsaFeatureProfile {
    if arch != ArchId::Aarch64 {
        return IsaFeatureProfile::empty();
    }
    let mut out = IsaFeatureProfile::empty();
    let stride = if is_64 { 16usize } else { 8usize };
    let count = (region.len() / stride).min(MAX_DYN_ENTRIES);
    for idx in 0..count {
        let base = idx * stride;
        let (tag, val) = if is_64 {
            let (Some(t), Some(v)) = (
                read_u64(region, base, endian),
                read_u64(region, base + 8, endian),
            ) else {
                break;
            };
            (t, v)
        } else {
            let (Some(t), Some(v)) = (
                read_u32(region, base, endian),
                read_u32(region, base + 4, endian),
            ) else {
                break;
            };
            (u64::from(t), u64::from(v))
        };
        if tag == DT_NULL {
            break;
        }
        if tag == DT_AARCH64_BTI_PLT {
            out |= IsaFeatureProfile::BTI;
        } else if tag == DT_AARCH64_PAC_PLT {
            out |= IsaFeatureProfile::PAC;
        } else if tag == DT_AARCH64_MEMTAG_MODE && val != 0 {
            out |= IsaFeatureProfile::MTE;
        }
    }
    out
}

fn parse_build_attributes(region: &[u8], endian: Endianness, arch: ArchId) -> IsaFeatureProfile {
    if region.first().copied() != Some(b'A') {
        return IsaFeatureProfile::empty();
    }
    let mut out = IsaFeatureProfile::empty();
    let mut pos = 1usize;
    while pos.saturating_add(4) <= region.len() {
        let Some(sec_len_u32) = read_u32(region, pos, endian) else {
            break;
        };
        let sec_len = sec_len_u32 as usize;
        if sec_len < 5 {
            break;
        }
        let Some(sec_end) = pos.checked_add(sec_len) else {
            break;
        };
        if sec_end > region.len() {
            break;
        }
        let body = &region[pos + 4..sec_end];
        let Some(nul) = body.iter().position(|&b| b == 0) else {
            break;
        };
        let vendor = &body[..nul];
        let sub = &body[nul + 1..];
        if vendor == b"riscv" && matches!(arch, ArchId::Riscv32 | ArchId::Riscv64) {
            out |= parse_riscv_attrs(sub, endian);
        } else if vendor == b"aeabi" && matches!(arch, ArchId::Arm | ArchId::Thumb) {
            out |= parse_arm_aeabi_attrs(sub, endian);
        }
        pos = sec_end;
    }
    out
}

fn parse_riscv_attrs(mut data: &[u8], endian: Endianness) -> IsaFeatureProfile {
    let mut out = IsaFeatureProfile::empty();
    while data.len() >= 5 {
        let sub_tag = data[0];
        let Some(sub_len_u32) = read_u32(data, 1, endian) else {
            break;
        };
        let sub_len = sub_len_u32 as usize;
        if sub_len < 5 || sub_len > data.len() {
            break;
        }
        let payload = &data[5..sub_len];
        data = &data[sub_len..];
        if sub_tag != 1 {
            continue;
        }
        let mut p = 0usize;
        while p < payload.len() {
            let Some((tag, next_p)) = read_uleb128(payload, p) else {
                break;
            };
            p = next_p;
            // Even tags carry ULEB128 values; odd tags carry NTBS strings (except Tag_RISCV_stack_align=4, etc.).
            if tag == 5 || (tag & 1) == 1 {
                let Some(nul) = payload[p..].iter().position(|&b| b == 0) else {
                    break;
                };
                if tag == 5
                    && let Ok(isa_str) = core::str::from_utf8(&payload[p..p + nul])
                {
                    out |= parse_riscv_isa_string(isa_str);
                }
                p += nul + 1;
            } else {
                let Some((_val, next_p)) = read_uleb128(payload, p) else {
                    break;
                };
                p = next_p;
            }
        }
    }
    out
}

fn parse_riscv_isa_string(isa: &str) -> IsaFeatureProfile {
    let mut out = IsaFeatureProfile::empty();
    let lower = isa.trim().to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix("rv32") {
        r
    } else if let Some(r) = lower.strip_prefix("rv64") {
        r
    } else if let Some(r) = lower.strip_prefix("rv128") {
        r
    } else {
        return out;
    };
    let mut parts = rest.split('_');
    if let Some(base) = parts.next() {
        let mut in_ver = false;
        for ch in base.chars() {
            if ch.is_ascii_digit() {
                in_ver = true;
                continue;
            }
            if in_ver && ch == 'p' {
                continue;
            }
            in_ver = false;
            match ch {
                'g' => {
                    out |= IsaFeatureProfile::ATOMICS
                        | IsaFeatureProfile::FLOAT32
                        | IsaFeatureProfile::FLOAT64;
                }
                'a' => out |= IsaFeatureProfile::ATOMICS,
                'f' => out |= IsaFeatureProfile::FLOAT32,
                'd' | 'q' => out |= IsaFeatureProfile::FLOAT32 | IsaFeatureProfile::FLOAT64,
                'c' => out |= IsaFeatureProfile::RVC,
                'v' => out |= IsaFeatureProfile::RVV,
                _ => {}
            }
        }
    }
    for ext in parts {
        let stem = strip_ext_version(ext);
        if stem == "g" {
            out |= IsaFeatureProfile::ATOMICS
                | IsaFeatureProfile::FLOAT32
                | IsaFeatureProfile::FLOAT64;
        } else if stem == "a" || matches!(stem, "zaamo" | "zalrsc" | "zacas" | "zabha") {
            out |= IsaFeatureProfile::ATOMICS;
        } else if stem == "f" || matches!(stem, "zfa" | "zfh" | "zfhmin") {
            out |= IsaFeatureProfile::FLOAT32;
        } else if stem == "d" || stem == "q" {
            out |= IsaFeatureProfile::FLOAT32 | IsaFeatureProfile::FLOAT64;
        } else if stem == "c" || matches!(stem, "zca" | "zcb" | "zcd" | "zcf" | "zcmp" | "zcmt") {
            out |= IsaFeatureProfile::RVC;
        } else if stem == "v" || stem.starts_with("zve") || stem.starts_with("zvl") {
            out |= IsaFeatureProfile::RVV;
        } else if stem == "zkn" || stem == "zk" {
            out |= IsaFeatureProfile::AES | IsaFeatureProfile::SHA;
        } else if stem == "zknd" || stem == "zkne" || stem == "zvkned" {
            out |= IsaFeatureProfile::AES;
        } else if stem == "zknh" || stem == "zvknha" || stem == "zvknhb" {
            out |= IsaFeatureProfile::SHA;
        } else if stem.starts_with("xcheri") {
            out |= IsaFeatureProfile::CHERI;
        }
    }
    out
}

fn strip_ext_version(ext: &str) -> &str {
    let bytes = ext.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1].is_ascii_digit() {
        end -= 1;
    }
    if end > 1 && bytes[end - 1] == b'p' && bytes[end - 2].is_ascii_digit() {
        end -= 1;
        while end > 0 && bytes[end - 1].is_ascii_digit() {
            end -= 1;
        }
    }
    &ext[..end]
}

fn parse_arm_aeabi_attrs(mut data: &[u8], endian: Endianness) -> IsaFeatureProfile {
    let mut out = IsaFeatureProfile::empty();
    while data.len() >= 5 {
        let sub_tag = data[0];
        let Some(sub_len_u32) = read_u32(data, 1, endian) else {
            break;
        };
        let sub_len = sub_len_u32 as usize;
        if sub_len < 5 || sub_len > data.len() {
            break;
        }
        let payload = &data[5..sub_len];
        data = &data[sub_len..];
        if sub_tag != 1 {
            continue;
        }
        let mut p = 0usize;
        while p < payload.len() {
            let Some((tag, next_p)) = read_uleb128(payload, p) else {
                break;
            };
            p = next_p;
            let is_str = tag == 4 || tag == 5 || tag == 67 || (tag >= 32 && (tag & 1) == 1);
            if is_str {
                let Some(nul) = payload[p..].iter().position(|&b| b == 0) else {
                    break;
                };
                p += nul + 1;
            } else {
                let Some((val, next_p)) = read_uleb128(payload, p) else {
                    break;
                };
                p = next_p;
                if tag == 9 && val >= 2 {
                    out |= IsaFeatureProfile::THUMB2;
                } else if tag == 10 && val >= 1 {
                    out |= IsaFeatureProfile::FLOAT32;
                    if matches!(val, 2 | 3 | 5 | 6 | 7) {
                        out |= IsaFeatureProfile::FLOAT64;
                    }
                }
            }
        }
    }
    out
}

fn parse_elf_header(bytes: &[u8], is_64: bool, endian: Endianness) -> Option<ElfHeaderMeta> {
    if is_64 {
        if bytes.len() < 64 {
            return None;
        }
        Some(ElfHeaderMeta {
            is_64,
            endian,
            e_phoff: read_u64(bytes, 32, endian)?,
            e_shoff: read_u64(bytes, 40, endian)?,
            e_flags: read_u32(bytes, 48, endian)?,
            e_phentsize: usize::from(read_u16(bytes, 54, endian)?),
            e_phnum: usize::from(read_u16(bytes, 56, endian)?),
            e_shentsize: usize::from(read_u16(bytes, 58, endian)?),
            e_shnum: usize::from(read_u16(bytes, 60, endian)?),
        })
    } else {
        if bytes.len() < 52 {
            return None;
        }
        Some(ElfHeaderMeta {
            is_64,
            endian,
            e_phoff: u64::from(read_u32(bytes, 28, endian)?),
            e_shoff: u64::from(read_u32(bytes, 32, endian)?),
            e_flags: read_u32(bytes, 36, endian)?,
            e_phentsize: usize::from(read_u16(bytes, 42, endian)?),
            e_phnum: usize::from(read_u16(bytes, 44, endian)?),
            e_shentsize: usize::from(read_u16(bytes, 46, endian)?),
            e_shnum: usize::from(read_u16(bytes, 48, endian)?),
        })
    }
}

fn flags_to_profile(arch: ArchId, e_flags: u32) -> IsaFeatureProfile {
    let mut out = IsaFeatureProfile::empty();
    match arch {
        ArchId::Arm | ArchId::Thumb if (e_flags & EF_ARM_ABI_FLOAT_HARD) != 0 => {
            out |= IsaFeatureProfile::FLOAT32 | IsaFeatureProfile::FLOAT64;
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            if (e_flags & EF_RISCV_RVC) != 0 {
                out |= IsaFeatureProfile::RVC;
            }
            match e_flags & EF_RISCV_FLOAT_ABI_MASK {
                EF_RISCV_FLOAT_ABI_SINGLE => out |= IsaFeatureProfile::FLOAT32,
                EF_RISCV_FLOAT_ABI_DOUBLE | EF_RISCV_FLOAT_ABI_QUAD => {
                    out |= IsaFeatureProfile::FLOAT32 | IsaFeatureProfile::FLOAT64;
                }
                _ => {}
            }
            if (e_flags & EF_RISCV_CHERIABI) != 0 {
                out |= IsaFeatureProfile::CHERI;
            }
        }
        ArchId::Aarch64 if (e_flags & EF_AARCH64_CHERI_PURECAP) != 0 => {
            out |= IsaFeatureProfile::CHERI;
        }
        ArchId::Mips32 | ArchId::Mips64 if (e_flags & EF_MIPS_ABI_MASK) == EF_MIPS_ABI_CHERIABI => {
            out |= IsaFeatureProfile::CHERI;
        }
        _ => {}
    }
    out
}

pub(crate) fn detect_from_object(
    bytes: &[u8],
    format: BinaryFormat,
    arch: ArchId,
) -> IsaFeatureProfile {
    match format {
        BinaryFormat::Elf => detect_from_elf_notes_or_flags(bytes, arch),
        BinaryFormat::MachO => detect_from_macho(bytes, arch),
        BinaryFormat::Pe | BinaryFormat::Raw | BinaryFormat::Unknown => {
            IsaFeatureProfile::from_arch_default(arch)
        }
    }
}

fn detect_from_macho(bytes: &[u8], arch: ArchId) -> IsaFeatureProfile {
    let mut profile = IsaFeatureProfile::from_arch_default(arch);
    let Some(magic_raw) = bytes.get(0..4) else {
        return profile;
    };
    let magic = u32::from_be_bytes([magic_raw[0], magic_raw[1], magic_raw[2], magic_raw[3]]);
    let endian = match magic {
        0xfeed_face | 0xfeed_facf => Endianness::Big,
        0xcefa_edfe | 0xcffa_edfe => Endianness::Little,
        _ => return profile,
    };
    if arch == ArchId::Aarch64
        && let Some(sub) = read_u32(bytes, 8, endian)
        && (sub & CPU_SUBTYPE_MASK) == CPU_SUBTYPE_ARM64E
    {
        profile |= IsaFeatureProfile::PAC;
    }
    profile
}

fn bounded_slice(bytes: &[u8], offset: u64, size: u64, cap: usize) -> Option<&[u8]> {
    let Ok(start) = usize::try_from(offset) else {
        return None;
    };
    let Ok(raw_len) = usize::try_from(size) else {
        return None;
    };
    let len = raw_len.min(cap);
    let end = start.checked_add(len)?;
    bytes.get(start..end)
}

const fn align_up(val: usize, align: usize) -> Option<usize> {
    if align <= 1 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

fn read_uleb128(data: &[u8], mut pos: usize) -> Option<(u64, usize)> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while pos < data.len() && shift < 64 {
        let byte = data[pos];
        pos += 1;
        result |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Some((result, pos));
        }
        shift += 7;
    }
    None
}

fn read_u16(bytes: &[u8], off: usize, endian: Endianness) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(endian.read_u16([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize, endian: Endianness) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(endian.read_u32([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize, endian: Endianness) -> Option<u64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(endian.read_u64([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}
