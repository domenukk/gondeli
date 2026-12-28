//! Container-specific patching helpers for ELF32/64, PE32/32+, and Mach-O 32/64.

use gndli_core::{
    Endianness, align_up_saturating, read_u16_be, read_u16_le, read_u32_be, read_u32_le,
    read_u64_be, read_u64_le, write_u16_be, write_u16_le, write_u32_be, write_u32_le, write_u64_be,
    write_u64_le,
};
use object::elf::{ELFCLASS32, ELFCLASS64, ELFDATA2LSB, ELFDATA2MSB, PF_R, PF_X, PT_LOAD, PT_NOTE};
use sha2::{Digest, Sha256};

use crate::error::LoaderError;
#[cfg(not(target_arch = "wasm32"))]
use crate::patch::STREAM_CHUNK_BYTES;
use crate::patch::{MAX_PATCH_FILE_BYTES, MachoAdhocStatus, PatchOp, PtNoteConversion};
use crate::patch_ext::parse_macho_fat;
#[cfg(not(target_arch = "wasm32"))]
use crate::patch_ext::{is_thin_macho_magic, thin_macho_min_hdr_len};
#[cfg(not(target_arch = "wasm32"))]
use crate::patch_va::{MAX_FAT_HDR_BYTES, parse_macho_fat_header_slices};
use crate::patch_va::{is_macho_fat, touched_fat_slice_indices, verify_macho_adhoc_slice};
use crate::recipe::{BinaryFormat, DiagnosticKind, LoadDiagnostic};

pub(crate) const PN_XNUM: u16 = 0xffff;
const PT_GNU_PROPERTY: u32 = 0x6474_e553;
const LC_CODE_SIGNATURE: u32 = 0x0000_001d;
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xfade_0cc0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xfade_0c02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_HASHTYPE_SHA256: u8 = 2;
const CS_CODEDIRECTORY_MIN_LEN: usize = 44;

// ---------------------------------------------------------------------------
// ELF32 / ELF64 helpers
// ---------------------------------------------------------------------------

pub(crate) struct ElfPhdrTable {
    pub(crate) is_64: bool,
    pub(crate) endian: Endianness,
    pub(crate) phoff: usize,
    pub(crate) phentsize: usize,
    pub(crate) phnum: usize,
}

pub(crate) fn read_u16_end(b: &[u8], off: usize, e: Endianness) -> Option<u16> {
    match e {
        Endianness::Little => read_u16_le(b, off),
        Endianness::Big => read_u16_be(b, off),
    }
}

pub(crate) fn read_u32_end(b: &[u8], off: usize, e: Endianness) -> Option<u32> {
    match e {
        Endianness::Little => read_u32_le(b, off),
        Endianness::Big => read_u32_be(b, off),
    }
}

pub(crate) fn read_u64_end(b: &[u8], off: usize, e: Endianness) -> Option<u64> {
    match e {
        Endianness::Little => read_u64_le(b, off),
        Endianness::Big => read_u64_be(b, off),
    }
}

pub(crate) fn write_u16_end(b: &mut [u8], off: usize, v: u16, e: Endianness) -> Option<()> {
    match e {
        Endianness::Little => write_u16_le(b, off, v),
        Endianness::Big => write_u16_be(b, off, v),
    }
}

pub(crate) fn write_u32_end(b: &mut [u8], off: usize, v: u32, e: Endianness) -> Option<()> {
    match e {
        Endianness::Little => write_u32_le(b, off, v),
        Endianness::Big => write_u32_be(b, off, v),
    }
}

pub(crate) fn write_u64_end(b: &mut [u8], off: usize, v: u64, e: Endianness) -> Option<()> {
    match e {
        Endianness::Little => write_u64_le(b, off, v),
        Endianness::Big => write_u64_be(b, off, v),
    }
}

pub(crate) fn parse_elf_phdr_table(bytes: &[u8]) -> Result<ElfPhdrTable, LoaderError> {
    if bytes.len() < 52 || !bytes.starts_with(b"\x7fELF") {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: "invalid or truncated ELF header".to_string(),
        });
    }
    let endian = match bytes[5] {
        ELFDATA2LSB => Endianness::Little,
        ELFDATA2MSB => Endianness::Big,
        other => {
            return Err(LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: format!("invalid ELF data encoding {other}"),
            });
        }
    };
    let (is_64, phoff_u64, phentsize, phnum_raw, shoff_u64) = match bytes[4] {
        ELFCLASS32 => (
            false,
            u64::from(read_u32_end(bytes, 28, endian).ok_or_else(|| elf_trunc("e_phoff"))?),
            usize::from(read_u16_end(bytes, 42, endian).ok_or_else(|| elf_trunc("e_phentsize"))?),
            read_u16_end(bytes, 44, endian).ok_or_else(|| elf_trunc("e_phnum"))?,
            u64::from(read_u32_end(bytes, 32, endian).ok_or_else(|| elf_trunc("e_shoff"))?),
        ),
        ELFCLASS64 => {
            if bytes.len() < 64 {
                return Err(elf_trunc("ELF64 header"));
            }
            (
                true,
                read_u64_end(bytes, 32, endian).ok_or_else(|| elf_trunc("e_phoff"))?,
                usize::from(
                    read_u16_end(bytes, 54, endian).ok_or_else(|| elf_trunc("e_phentsize"))?,
                ),
                read_u16_end(bytes, 56, endian).ok_or_else(|| elf_trunc("e_phnum"))?,
                read_u64_end(bytes, 40, endian).ok_or_else(|| elf_trunc("e_shoff"))?,
            )
        }
        other => {
            return Err(LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: format!("invalid ELF class {other}"),
            });
        }
    };
    let phnum = if phnum_raw == PN_XNUM {
        if shoff_u64 == 0 {
            return Err(LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: "ELF PN_XNUM requires non-zero e_shoff".to_string(),
            });
        }
        let (shent_off, min_shent, info_off) = if is_64 {
            (58, 64usize, 44)
        } else {
            (46, 40usize, 28)
        };
        let shentsize = usize::from(
            read_u16_end(bytes, shent_off, endian).ok_or_else(|| elf_trunc("e_shentsize"))?,
        );
        if shentsize < min_shent {
            return Err(LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: format!("ELF PN_XNUM e_shentsize {shentsize} < {min_shent}"),
            });
        }
        let sh0 = usize::try_from(shoff_u64).map_err(|_err| elf_trunc("PN_XNUM shoff"))?;
        if sh0.checked_add(min_shent).is_none_or(|e| e > bytes.len()) {
            return Err(elf_trunc("PN_XNUM section header 0"));
        }
        let sh_info = read_u32_end(bytes, sh0 + info_off, endian)
            .ok_or_else(|| elf_trunc("PN_XNUM sh_info"))?;
        usize::try_from(sh_info).map_err(|_err| elf_trunc("PN_XNUM count"))?
    } else {
        usize::from(phnum_raw)
    };
    let min_ent = if is_64 { 56 } else { 32 };
    if phnum > 0 && phentsize < min_ent {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: format!("ELF e_phentsize {phentsize} < {min_ent}"),
        });
    }
    let phoff = usize::try_from(phoff_u64).map_err(|_err| elf_trunc("e_phoff"))?;
    let total = phnum
        .checked_mul(phentsize)
        .and_then(|n| phoff.checked_add(n))
        .ok_or_else(|| elf_trunc("program header table overflow"))?;
    if total > bytes.len() {
        return Err(elf_trunc("program header table"));
    }
    Ok(ElfPhdrTable {
        is_64,
        endian,
        phoff,
        phentsize,
        phnum,
    })
}

fn elf_trunc(what: &str) -> LoaderError {
    LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: format!("truncated ELF {what}"),
    }
}

pub(crate) fn read_phdr_bounds(
    bytes: &[u8],
    tbl: &ElfPhdrTable,
    idx: usize,
) -> Result<(u32, u64, u64, u64, u64), LoaderError> {
    let base = tbl.phoff + idx * tbl.phentsize;
    let p_type = read_u32_end(bytes, base, tbl.endian).ok_or_else(|| elf_trunc("p_type"))?;
    if tbl.is_64 {
        let p_offset =
            read_u64_end(bytes, base + 8, tbl.endian).ok_or_else(|| elf_trunc("p_offset"))?;
        let p_vaddr =
            read_u64_end(bytes, base + 16, tbl.endian).ok_or_else(|| elf_trunc("p_vaddr"))?;
        let p_filesz =
            read_u64_end(bytes, base + 32, tbl.endian).ok_or_else(|| elf_trunc("p_filesz"))?;
        let p_memsz =
            read_u64_end(bytes, base + 40, tbl.endian).ok_or_else(|| elf_trunc("p_memsz"))?;
        Ok((p_type, p_offset, p_vaddr, p_filesz, p_memsz))
    } else {
        let p_offset = u64::from(
            read_u32_end(bytes, base + 4, tbl.endian).ok_or_else(|| elf_trunc("p_offset"))?,
        );
        let p_vaddr = u64::from(
            read_u32_end(bytes, base + 8, tbl.endian).ok_or_else(|| elf_trunc("p_vaddr"))?,
        );
        let p_filesz = u64::from(
            read_u32_end(bytes, base + 16, tbl.endian).ok_or_else(|| elf_trunc("p_filesz"))?,
        );
        let p_memsz = u64::from(
            read_u32_end(bytes, base + 20, tbl.endian).ok_or_else(|| elf_trunc("p_memsz"))?,
        );
        Ok((p_type, p_offset, p_vaddr, p_filesz, p_memsz))
    }
}

/// Translate a virtual address `va` to its backing file offset inside an ELF32/ELF64 image.
///
/// Returns `Ok(None)` if `va` is unmapped or falls inside an uninitialized `.bss` tail.
pub fn va_to_file_offset(elf_bytes: &[u8], va: u64) -> Result<Option<u64>, LoaderError> {
    let tbl = parse_elf_phdr_table(elf_bytes)?;
    for idx in 0..tbl.phnum {
        let (p_type, p_offset, p_vaddr, p_filesz, _p_memsz) =
            read_phdr_bounds(elf_bytes, &tbl, idx)?;
        if p_type != PT_LOAD || p_filesz == 0 {
            continue;
        }
        let end = p_vaddr.saturating_add(p_filesz);
        if va >= p_vaddr && va < end {
            return Ok(p_offset.checked_add(va - p_vaddr));
        }
    }
    Ok(None)
}

/// Append `payload` to an ELF32/ELF64 image and convert an existing `PT_NOTE` program header into
/// a new `PT_LOAD` segment with `PF_R | PF_X` permissions.
///
/// Pads the appended payload and chooses a fresh virtual address above all existing `PT_LOAD`
/// segments so `(file_offset % page_align) == (vaddr % page_align) == 0`.
pub fn convert_pt_note_to_pt_load(
    elf_bytes: &[u8],
    payload: &[u8],
    align: u64,
) -> Result<(Vec<u8>, PtNoteConversion), LoaderError> {
    if payload.is_empty() {
        return Err(LoaderError::Patch(
            "PT_NOTE -> PT_LOAD payload must be non-empty".to_string(),
        ));
    }
    let page_align = if align == 0 { 0x1000 } else { align };
    if page_align < 0x1000 || !page_align.is_power_of_two() {
        return Err(LoaderError::Patch(format!(
            "alignment {page_align:#x} must be a power of two >= 0x1000"
        )));
    }
    let tbl = parse_elf_phdr_table(elf_bytes)?;

    let mut gnu_prop_offsets = Vec::new();
    let mut note_indices = Vec::new();
    let mut max_vaddr_end = 0u64;

    for idx in 0..tbl.phnum {
        let (p_type, p_offset, p_vaddr, _p_filesz, p_memsz) =
            read_phdr_bounds(elf_bytes, &tbl, idx)?;
        if p_type == PT_LOAD {
            let end = p_vaddr.checked_add(p_memsz).ok_or_else(|| {
                LoaderError::Patch("existing PT_LOAD vaddr + memsz overflow".to_string())
            })?;
            max_vaddr_end = max_vaddr_end.max(end);
        } else if p_type == PT_NOTE {
            note_indices.push((idx, p_offset));
        } else if p_type == PT_GNU_PROPERTY {
            gnu_prop_offsets.push(p_offset);
        }
    }

    let phdr_index = note_indices
        .iter()
        .find(|&&(_, off)| !gnu_prop_offsets.contains(&off))
        .or_else(|| note_indices.first())
        .map(|&(idx, _)| idx)
        .ok_or_else(|| {
            LoaderError::Patch(
                "ELF image contains no PT_NOTE program header to convert".to_string(),
            )
        })?;

    let file_offset = align_up_saturating(elf_bytes.len() as u64, page_align);
    let payload_len = payload.len() as u64;
    let new_file_len = file_offset
        .checked_add(payload_len)
        .ok_or_else(|| LoaderError::Patch("new ELF file size overflow".to_string()))?;
    if new_file_len > MAX_PATCH_FILE_BYTES {
        return Err(LoaderError::Patch(format!(
            "new ELF size {new_file_len:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
        )));
    }
    let segment_vaddr = align_up_saturating(max_vaddr_end.max(page_align), page_align);
    if segment_vaddr.checked_add(payload_len).is_none() {
        return Err(LoaderError::Patch("new PT_LOAD vaddr overflow".to_string()));
    }
    if !tbl.is_64
        && (new_file_len > u64::from(u32::MAX)
            || segment_vaddr.saturating_add(payload_len) > u64::from(u32::MAX))
    {
        return Err(LoaderError::Patch(
            "converted PT_LOAD exceeds 32-bit ELF address space".to_string(),
        ));
    }

    let mut out = elf_bytes.to_vec();
    out.resize(file_offset as usize, 0);
    out.extend_from_slice(payload);

    let base = tbl.phoff + phdr_index * tbl.phentsize;
    let flags = PF_R | PF_X;
    let e = tbl.endian;
    if tbl.is_64 {
        let _a = write_u32_end(&mut out, base, PT_LOAD, e);
        let _b = write_u32_end(&mut out, base + 4, flags, e);
        let _c = write_u64_end(&mut out, base + 8, file_offset, e);
        let _d = write_u64_end(&mut out, base + 16, segment_vaddr, e);
        let _f = write_u64_end(&mut out, base + 24, segment_vaddr, e);
        let _g = write_u64_end(&mut out, base + 32, payload_len, e);
        let _h = write_u64_end(&mut out, base + 40, payload_len, e);
        let _i = write_u64_end(&mut out, base + 48, page_align, e);
    } else {
        let _a = write_u32_end(&mut out, base, PT_LOAD, e);
        let _b = write_u32_end(&mut out, base + 4, file_offset as u32, e);
        let _c = write_u32_end(&mut out, base + 8, segment_vaddr as u32, e);
        let _d = write_u32_end(&mut out, base + 12, segment_vaddr as u32, e);
        let _f = write_u32_end(&mut out, base + 16, payload_len as u32, e);
        let _g = write_u32_end(&mut out, base + 20, payload_len as u32, e);
        let _h = write_u32_end(&mut out, base + 24, flags, e);
        let _i = write_u32_end(&mut out, base + 28, page_align as u32, e);
    }

    Ok((
        out,
        PtNoteConversion {
            segment_vaddr,
            file_offset,
            payload_len,
            phdr_index,
        },
    ))
}

// ---------------------------------------------------------------------------
// PE32 / PE32+ checksum & Authenticode clearing
// ---------------------------------------------------------------------------

/// Streaming 32-bit folded PE checksum calculator (`CheckSumMappedFile` algorithm).
#[derive(Clone, Debug)]
pub struct PeChecksumStream {
    checksum_offset: u64,
    pos: u64,
    sum: u64,
    pending: Option<u8>,
}

impl PeChecksumStream {
    /// Create a new stream that skips the 4-byte `OptionalHeader.CheckSum` field at `checksum_offset`.
    #[must_use]
    pub const fn new(checksum_offset: u64) -> Self {
        Self {
            checksum_offset,
            pos: 0,
            sum: 0,
            pending: None,
        }
    }

    /// Feed the next contiguous chunk of PE image bytes.
    pub fn update(&mut self, chunk: &[u8]) {
        for &raw in chunk {
            let in_field = self.pos >= self.checksum_offset
                && self.pos < self.checksum_offset.saturating_add(4);
            let byte = if in_field { 0 } else { raw };
            self.pos += 1;
            if let Some(lo) = self.pending.take() {
                let word = u64::from(u16::from_le_bytes([lo, byte]));
                self.sum += word;
                self.sum = (self.sum & 0xffff) + (self.sum >> 16);
            } else {
                self.pending = Some(byte);
            }
        }
    }

    /// Finalize the 32-bit PE checksum (padding a trailing odd byte with `0` and adding total size).
    #[must_use]
    pub fn finish(mut self) -> u32 {
        if let Some(lo) = self.pending.take() {
            self.sum += u64::from(lo);
            self.sum = (self.sum & 0xffff) + (self.sum >> 16);
        }
        let folded = ((self.sum & 0xffff) + (self.sum >> 16)) as u32;
        folded.wrapping_add(self.pos as u32)
    }
}

/// Compute the 32-bit folded PE checksum over `bytes`, ignoring the 4-byte checksum field at
/// `checksum_offset`.
#[must_use]
pub fn pe_checksum(bytes: &[u8], checksum_offset: usize) -> u32 {
    let mut stream = PeChecksumStream::new(checksum_offset as u64);
    stream.update(bytes);
    stream.finish()
}

pub(crate) struct PeHeaderOffsets {
    pub(crate) checksum_offset: u64,
    pub(crate) security_dir_offset: Option<u64>,
}

fn parse_pe_header_at(pe_hdr: &[u8], lfanew: u64, total_len: u64) -> Option<PeHeaderOffsets> {
    if pe_hdr.len() < 24 || &pe_hdr[0..4] != b"PE\0\0" {
        return None;
    }
    let opt_size = usize::from(read_u16_le(pe_hdr, 20)?);
    let opt = pe_hdr.get(24..)?;
    if opt_size < 68 || opt.len() < 68 {
        return None;
    }
    let dd_rel = match read_u16_le(opt, 0)? {
        0x010b => 96usize,  // PE32
        0x020b => 112usize, // PE32+
        _ => return None,
    };
    let opt_file_off = lfanew.checked_add(24)?;
    let checksum_offset = opt_file_off.checked_add(64)?;
    if checksum_offset.checked_add(4)? > total_len {
        return None;
    }
    let security_dir_offset = if opt_size >= dd_rel + 40
        && let Some(num_rva) = read_u32_le(opt, dd_rel - 4)
        && num_rva > 4
    {
        let sec_off = opt_file_off.checked_add((dd_rel + 32) as u64)?;
        (sec_off.checked_add(8)? <= total_len).then_some(sec_off)
    } else {
        None
    };
    Some(PeHeaderOffsets {
        checksum_offset,
        security_dir_offset,
    })
}

pub(crate) fn find_pe_offsets(
    header: &[u8],
    total_len: u64,
) -> Result<Option<PeHeaderOffsets>, LoaderError> {
    if header.len() < 0x40 || !header.starts_with(b"MZ") {
        return Ok(None);
    }
    let Some(lfanew) = read_u32_le(header, 0x3c).map(u64::from) else {
        return Ok(None);
    };
    let Ok(pe_off) = usize::try_from(lfanew) else {
        return Ok(None);
    };
    let Some(pe_hdr) = header.get(pe_off..) else {
        return Ok(None);
    };
    Ok(parse_pe_header_at(pe_hdr, lfanew, total_len))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn is_pe_signature_file(
    file: &mut std::fs::File,
    total_len: u64,
) -> Result<bool, LoaderError> {
    use std::io::{Read, Seek, SeekFrom};
    if total_len < 0x40 {
        return Ok(false);
    }
    let mut dos = [0u8; 0x40];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut dos)?;
    if &dos[..2] != b"MZ" {
        return Ok(false);
    }
    let lfanew = u64::from(read_u32_le(&dos, 0x3c).unwrap_or(0));
    if lfanew.checked_add(4).is_none_or(|end| end > total_len) {
        return Ok(false);
    }
    let mut sig = [0u8; 4];
    file.seek(SeekFrom::Start(lfanew))?;
    file.read_exact(&mut sig)?;
    Ok(&sig == b"PE\0\0")
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn find_pe_offsets_file(
    file: &mut std::fs::File,
    total_len: u64,
) -> Result<Option<PeHeaderOffsets>, LoaderError> {
    use std::io::{Read, Seek, SeekFrom};
    if total_len < 0x40 {
        return Ok(None);
    }
    let mut dos = [0u8; 0x40];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut dos)?;
    if &dos[..2] != b"MZ" {
        return Ok(None);
    }
    let lfanew = u64::from(read_u32_le(&dos, 0x3c).unwrap_or(0));
    if lfanew >= total_len {
        return Ok(None);
    }
    let read_len = (total_len - lfanew).min(4096) as usize;
    let mut pe_hdr = vec![0u8; read_len];
    file.seek(SeekFrom::Start(lfanew))?;
    file.read_exact(&mut pe_hdr)?;
    Ok(parse_pe_header_at(&pe_hdr, lfanew, total_len))
}

/// Clear a non-zero PE32/PE32+ Authenticode `SECURITY` data directory entry (index 4) and return
/// an explicit warning diagnostic when modified.
pub fn strip_pe_authenticode(bytes: &mut [u8]) -> Result<Option<LoadDiagnostic>, LoaderError> {
    let total = bytes.len() as u64;
    let Some(offsets) = find_pe_offsets(bytes, total)? else {
        return Ok(None);
    };
    let Some(sec_off) = offsets.security_dir_offset else {
        return Ok(None);
    };
    let s = sec_off as usize;
    if bytes[s..s + 8] == [0u8; 8] {
        return Ok(None);
    }
    bytes[s..s + 8].fill(0);
    Ok(Some(LoadDiagnostic::warning(
        DiagnosticKind::General,
        None,
        "cleared PE Authenticode SECURITY data directory entry after patching",
    )))
}

pub(crate) fn update_pe_checksum_in_memory(bytes: &mut [u8]) -> Result<(), LoaderError> {
    let total = bytes.len() as u64;
    let Some(offsets) = find_pe_offsets(bytes, total)? else {
        return Ok(());
    };
    let cksum = pe_checksum(bytes, offsets.checksum_offset as usize);
    let _w = write_u32_le(bytes, offsets.checksum_offset as usize, cksum);
    Ok(())
}

// ---------------------------------------------------------------------------
// Mach-O 32/64 pure-Rust SHA-256 ad-hoc CodeDirectory re-sign & verify
// ---------------------------------------------------------------------------

struct CodeDirectoryInfo {
    flags: u32,
    hashes_file_offset: u64,
    n_code_slots: u32,
    code_limit: u32,
    hash_type: u8,
    hash_size: u8,
    page_size_bytes: u64,
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_MACHO_HEADER_BYTES: u64 = 16 * 1024 * 1024;

enum MachoKind {
    Thin(Endianness, usize),
    Fat,
    Other,
}

fn macho_kind(bytes: &[u8]) -> MachoKind {
    match read_u32_be(bytes, 0).unwrap_or(0) {
        0xfeed_face => MachoKind::Thin(Endianness::Big, 28),
        0xcefa_edfe => MachoKind::Thin(Endianness::Little, 28),
        0xfeed_facf => MachoKind::Thin(Endianness::Big, 32),
        0xcffa_edfe => MachoKind::Thin(Endianness::Little, 32),
        _ if is_macho_fat(bytes) => MachoKind::Fat,
        _ => MachoKind::Other,
    }
}

pub(crate) fn macho_parse_err(reason: impl Into<String>) -> LoaderError {
    LoaderError::Parse {
        format: BinaryFormat::MachO,
        reason: reason.into(),
    }
}

fn macho_warn(msg: impl Into<String>) -> Vec<LoadDiagnostic> {
    vec![LoadDiagnostic::warning(DiagnosticKind::General, None, msg)]
}

fn check_adhoc_sha256(cd: &CodeDirectoryInfo) -> Option<Vec<LoadDiagnostic>> {
    if (cd.flags & CS_ADHOC) == 0 {
        return Some(macho_warn(
            "Mach-O carries a non-ad-hoc signature; cannot re-sign without signing identity",
        ));
    }
    if cd.hash_type != CS_HASHTYPE_SHA256 || cd.hash_size != 32 {
        return Some(macho_warn(format!(
            "Mach-O CodeDirectory uses hashType={} hashSize={}; only SHA-256 ad-hoc re-sign is supported",
            cd.hash_type, cd.hash_size
        )));
    }
    None
}

fn locate_macho_code_sig(bytes: &[u8]) -> Result<Option<(u64, u64)>, LoaderError> {
    let MachoKind::Thin(endian, hdr_len) = macho_kind(bytes) else {
        return Err(macho_parse_err("expected a thin Mach-O 32/64 header"));
    };
    if bytes.len() < hdr_len {
        return Err(macho_parse_err(format!(
            "truncated Mach-O header (need {hdr_len} bytes, got {})",
            bytes.len()
        )));
    }
    let ncmds = read_u32_end(bytes, 16, endian).unwrap_or(0);
    let sizeofcmds = usize::try_from(read_u32_end(bytes, 20, endian).unwrap_or(0))
        .map_err(|_err| macho_parse_err("Mach-O sizeofcmds exceeds usize"))?;
    let cmds_end = hdr_len
        .checked_add(sizeofcmds)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| macho_parse_err("Mach-O load commands extend past file header"))?;
    let mut pos = hdr_len;
    for _ in 0..ncmds {
        if pos.checked_add(8).is_none_or(|e| e > cmds_end) {
            return Err(macho_parse_err("truncated Mach-O load command"));
        }
        let cmd = read_u32_end(bytes, pos, endian).unwrap_or(0);
        let cmdsize = usize::try_from(read_u32_end(bytes, pos + 4, endian).unwrap_or(0))
            .map_err(|_err| macho_parse_err("Mach-O cmdsize exceeds usize"))?;
        let next_pos = pos
            .checked_add(cmdsize)
            .filter(|&e| cmdsize >= 8 && e <= cmds_end)
            .ok_or_else(|| macho_parse_err("invalid Mach-O load command size"))?;
        if cmd == LC_CODE_SIGNATURE {
            if cmdsize < 16 {
                return Err(macho_parse_err("truncated LC_CODE_SIGNATURE"));
            }
            let dataoff = u64::from(read_u32_end(bytes, pos + 8, endian).unwrap_or(0));
            let datasize = u64::from(read_u32_end(bytes, pos + 12, endian).unwrap_or(0));
            return Ok(Some((dataoff, datasize)));
        }
        pos = next_pos;
    }
    Ok(None)
}

fn parse_code_directory(
    sig_blob: &[u8],
    dataoff: u64,
    file_len: u64,
) -> Result<Option<CodeDirectoryInfo>, LoaderError> {
    if sig_blob.len() < 12 || read_u32_be(sig_blob, 0) != Some(CSMAGIC_EMBEDDED_SIGNATURE) {
        return Err(LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: "invalid CS_SuperBlob magic in LC_CODE_SIGNATURE".to_string(),
        });
    }
    let count = usize::try_from(read_u32_be(sig_blob, 8).unwrap_or(0))
        .map_err(|_err| macho_parse_err("CS_SuperBlob count exceeds usize"))?;
    let table_end = count
        .checked_mul(8)
        .and_then(|n| 12usize.checked_add(n))
        .ok_or_else(|| LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: "CS_SuperBlob index overflow".to_string(),
        })?;
    if table_end > sig_blob.len() {
        return Err(LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: "truncated CS_SuperBlob index table".to_string(),
        });
    }
    let mut cd_rel = None;
    for i in 0..count {
        let slot_type = read_u32_be(sig_blob, 12 + i * 8).unwrap_or(u32::MAX);
        let slot_off = read_u32_be(sig_blob, 16 + i * 8).unwrap_or(0) as usize;
        if slot_type == CSSLOT_CODEDIRECTORY {
            cd_rel = Some(slot_off);
            break;
        }
    }
    let Some(cd_off) = cd_rel else {
        return Ok(None);
    };
    if cd_off.checked_add(44).is_none_or(|e| e > sig_blob.len())
        || read_u32_be(sig_blob, cd_off) != Some(CSMAGIC_CODEDIRECTORY)
    {
        return Err(macho_parse_err(
            "invalid or truncated CS_CodeDirectory blob",
        ));
    }
    let flags = read_u32_be(sig_blob, cd_off + 12).unwrap_or(0);
    let hash_off = usize::try_from(read_u32_be(sig_blob, cd_off + 16).unwrap_or(0))
        .map_err(|_err| macho_parse_err("CodeDirectory hashOffset exceeds usize"))?;
    if hash_off < CS_CODEDIRECTORY_MIN_LEN {
        return Err(macho_parse_err(format!(
            "CodeDirectory hashOffset {hash_off} overlaps {CS_CODEDIRECTORY_MIN_LEN}-byte header"
        )));
    }
    let n_code_slots = read_u32_be(sig_blob, cd_off + 28).unwrap_or(0);
    let code_limit = read_u32_be(sig_blob, cd_off + 32).unwrap_or(0);
    let hash_size = sig_blob[cd_off + 36];
    let hash_type = sig_blob[cd_off + 37];
    let page_log2 = sig_blob[cd_off + 39];

    if page_log2 > 20 {
        return Err(macho_parse_err(format!(
            "unsupported CodeDirectory pageSize exponent {page_log2}"
        )));
    }
    let page_size_bytes = if page_log2 == 0 {
        u64::from(code_limit).max(1)
    } else {
        1u64 << page_log2
    };
    if u64::from(code_limit) > dataoff || u64::from(code_limit) > file_len {
        return Err(macho_parse_err(
            "CodeDirectory codeLimit exceeds LC_CODE_SIGNATURE offset",
        ));
    }
    let expected_slots = if code_limit == 0 {
        0u64
    } else {
        u64::from(code_limit).div_ceil(page_size_bytes)
    };
    if u64::from(n_code_slots) < expected_slots {
        return Err(macho_parse_err(format!(
            "CodeDirectory nCodeSlots ({n_code_slots}) < required {expected_slots} for codeLimit {code_limit:#x}"
        )));
    }
    let hashes_rel = cd_off
        .checked_add(hash_off)
        .ok_or_else(|| macho_parse_err("CodeDirectory hashOffset overflow"))?;
    let hashes_len = u64::from(n_code_slots)
        .checked_mul(u64::from(hash_size))
        .ok_or_else(|| macho_parse_err("CodeDirectory hash table size overflow"))?;
    if (hashes_rel as u64)
        .checked_add(hashes_len)
        .is_none_or(|e| e > sig_blob.len() as u64)
    {
        return Err(macho_parse_err(
            "CodeDirectory code-slot hashes extend past signature blob",
        ));
    }
    Ok(Some(CodeDirectoryInfo {
        flags,
        hashes_file_offset: dataoff
            .checked_add(hashes_rel as u64)
            .ok_or_else(|| macho_parse_err("CodeDirectory hashes file offset overflow"))?,
        n_code_slots,
        code_limit,
        hash_type,
        hash_size,
        page_size_bytes,
    }))
}

/// Recompute SHA-256 code-page digests inside an ad-hoc signed Mach-O 32/64 binary (thin or
/// universal/fat across all slices).
///
/// For universal (Fat) Mach-O containers (`FAT_MAGIC`/`FAT_CIGAM`/`FAT_MAGIC_64`/`FAT_CIGAM_64`),
/// validates the fat header (failing loudly on malformed headers) and re-signs every slice in
/// place. Use [`crate::patch::resign_macho_adhoc_slice`] to target a single slice and repack via
/// [`crate::patch::repack_macho_fat`].
///
/// If a thin image (or slice) is unsigned, non-ad-hoc signed, or uses a non-SHA-256
/// `CodeDirectory`, leaves its bytes unchanged and returns an explicit [`LoadDiagnostic`] warning.
pub fn resign_macho_adhoc(bytes: &mut [u8]) -> Result<Vec<LoadDiagnostic>, LoaderError> {
    resign_macho_adhoc_for_patches(bytes, &[])
}

struct PendingResign {
    dst: usize,
    digests: Vec<u8>,
    warnings: Vec<LoadDiagnostic>,
}

fn uncovered_sig_warnings(
    limit: u64,
    dataoff: u64,
    sig_end: u64,
    total_len: u64,
) -> Vec<LoadDiagnostic> {
    let gap = dataoff.saturating_sub(limit);
    let trailing = total_len.saturating_sub(sig_end);
    if gap == 0 && trailing == 0 {
        return Vec::new();
    }
    macho_warn(format!(
        "Mach-O has uncovered unsigned bytes (gap={gap} byte(s) in [{limit:#x}, {dataoff:#x}), {trailing} trailing byte(s) past LC_CODE_SIGNATURE end {sig_end:#x}); existing CodeDirectory does not cover them"
    ))
}

pub(crate) fn resign_macho_adhoc_for_patches(
    bytes: &mut [u8],
    patches: &[PatchOp],
) -> Result<Vec<LoadDiagnostic>, LoaderError> {
    if matches!(macho_kind(bytes), MachoKind::Fat) {
        let (_is_64, slices) = parse_macho_fat(bytes)?;
        let indices = touched_fat_slice_indices(&slices, patches)?;
        // Compute all slice digests before mutating `bytes` so a later failing slice never leaves
        // earlier slices partially re-signed.
        let mut pending = Vec::with_capacity(indices.len());
        let mut warnings = Vec::new();
        for idx in indices {
            let desc = slices[idx];
            let start = usize::try_from(desc.offset)
                .map_err(|_err| LoaderError::Patch("MachOFat slice offset overflow".to_string()))?;
            let end = usize::try_from(desc.offset.saturating_add(desc.size))
                .map_err(|_err| LoaderError::Patch("MachOFat slice end overflow".to_string()))?;
            let mut plan = plan_macho_adhoc_resign_thin(&bytes[start..end])?;
            for w in &mut plan.warnings {
                w.message = format!("fat slice {idx}: {}", w.message);
            }
            warnings.append(&mut plan.warnings);
            if !plan.digests.is_empty() {
                plan.dst = start.checked_add(plan.dst).ok_or_else(|| {
                    LoaderError::Patch("MachOFat digest offset overflow".to_string())
                })?;
                pending.push(plan);
            }
        }
        for plan in pending {
            bytes[plan.dst..plan.dst + plan.digests.len()].copy_from_slice(&plan.digests);
        }
        return Ok(warnings);
    }
    resign_macho_adhoc_thin(bytes)
}

fn plan_macho_adhoc_resign_thin(bytes: &[u8]) -> Result<PendingResign, LoaderError> {
    let Some((dataoff, datasize)) = locate_macho_code_sig(bytes)? else {
        return Ok(PendingResign {
            dst: 0,
            digests: Vec::new(),
            warnings: macho_warn("Mach-O has no LC_CODE_SIGNATURE; ad-hoc re-sign skipped"),
        });
    };
    let end = dataoff.checked_add(datasize).ok_or_else(|| {
        LoaderError::Patch("LC_CODE_SIGNATURE offset + size overflow".to_string())
    })?;
    if end > bytes.len() as u64 {
        return Err(LoaderError::Patch(
            "LC_CODE_SIGNATURE extends past end of Mach-O".to_string(),
        ));
    }
    let Some(cd) = parse_code_directory(
        &bytes[dataoff as usize..end as usize],
        dataoff,
        bytes.len() as u64,
    )?
    else {
        return Ok(PendingResign {
            dst: 0,
            digests: Vec::new(),
            warnings: macho_warn(
                "Mach-O LC_CODE_SIGNATURE lacks a CodeDirectory slot; ad-hoc re-sign skipped",
            ),
        });
    };
    if let Some(warnings) = check_adhoc_sha256(&cd) {
        return Ok(PendingResign {
            dst: 0,
            digests: Vec::new(),
            warnings,
        });
    }

    let limit = u64::from(cd.code_limit);
    let mut digests = Vec::with_capacity((cd.n_code_slots as usize).min(4_096) * 32);
    for slot in 0..cd.n_code_slots {
        let start = u64::from(slot)
            .checked_mul(cd.page_size_bytes)
            .ok_or_else(|| macho_parse_err("CodeDirectory slot offset overflow"))?;
        if start >= limit {
            break;
        }
        let chunk_end = start.saturating_add(cd.page_size_bytes).min(limit);
        let digest = Sha256::digest(&bytes[start as usize..chunk_end as usize]);
        digests.extend_from_slice(&digest);
    }
    Ok(PendingResign {
        dst: cd.hashes_file_offset as usize,
        digests,
        warnings: uncovered_sig_warnings(limit, dataoff, end, bytes.len() as u64),
    })
}

pub(crate) fn resign_macho_adhoc_thin(
    bytes: &mut [u8],
) -> Result<Vec<LoadDiagnostic>, LoaderError> {
    let plan = plan_macho_adhoc_resign_thin(bytes)?;
    if !plan.digests.is_empty() {
        bytes[plan.dst..plan.dst + plan.digests.len()].copy_from_slice(&plan.digests);
    }
    Ok(plan.warnings)
}

/// Verify an ad-hoc SHA-256 `CodeDirectory` inside a thin Mach-O 32/64 or single-slice universal
/// (Fat) Mach-O image.
///
/// Fails loudly on multi-slice Fat Mach-O images (use [`crate::patch::verify_macho_adhoc_slice`]
/// with an explicit slice index) and on malformed headers.
pub fn verify_macho_adhoc(bytes: &[u8]) -> Result<MachoAdhocStatus, LoaderError> {
    verify_macho_adhoc_slice(bytes, None)
}

pub(crate) fn verify_macho_adhoc_thin(bytes: &[u8]) -> Result<MachoAdhocStatus, LoaderError> {
    let Some((dataoff, datasize)) = locate_macho_code_sig(bytes)? else {
        return Ok(MachoAdhocStatus::NotSigned);
    };
    let end = dataoff.checked_add(datasize).ok_or_else(|| {
        LoaderError::Patch("LC_CODE_SIGNATURE offset + size overflow".to_string())
    })?;
    if end > bytes.len() as u64 {
        return Err(LoaderError::Patch(
            "LC_CODE_SIGNATURE extends past end of Mach-O".to_string(),
        ));
    }
    let Some(cd) = parse_code_directory(
        &bytes[dataoff as usize..end as usize],
        dataoff,
        bytes.len() as u64,
    )?
    else {
        return Ok(MachoAdhocStatus::NotSigned);
    };
    if (cd.flags & CS_ADHOC) == 0 {
        return Ok(MachoAdhocStatus::NonAdhoc);
    }
    if cd.hash_type != CS_HASHTYPE_SHA256 || cd.hash_size != 32 {
        return Ok(MachoAdhocStatus::UnsupportedHash {
            hash_type: cd.hash_type,
        });
    }
    let limit = u64::from(cd.code_limit);
    let mut verified = 0u32;
    for slot in 0..cd.n_code_slots {
        let start = u64::from(slot)
            .checked_mul(cd.page_size_bytes)
            .ok_or_else(|| macho_parse_err("CodeDirectory slot offset overflow"))?;
        if start >= limit {
            break;
        }
        let chunk_end = start.saturating_add(cd.page_size_bytes).min(limit);
        let actual: [u8; 32] = Sha256::digest(&bytes[start as usize..chunk_end as usize]).into();
        let off = match usize::try_from(cd.hashes_file_offset) {
            Ok(base) => (slot as usize)
                .checked_mul(32)
                .and_then(|d| base.checked_add(d)),
            Err(_err) => None,
        }
        .ok_or_else(|| macho_parse_err("CodeDirectory hash index overflow"))?;
        if bytes[off..off + 32] != actual {
            return Ok(MachoAdhocStatus::Invalid { slot });
        }
        verified += 1;
    }
    let gap_bytes = dataoff.saturating_sub(limit);
    let trailing_bytes = (bytes.len() as u64).saturating_sub(end);
    if gap_bytes > 0 || trailing_bytes > 0 {
        return Ok(MachoAdhocStatus::UncoveredBytes {
            slots_verified: verified,
            gap_bytes,
            trailing_bytes,
        });
    }
    Ok(MachoAdhocStatus::Valid {
        slots_verified: verified,
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_fat_macho_file_patches(
    file: &mut std::fs::File,
    file_len: u64,
    patches: &[PatchOp],
) -> Result<(), LoaderError> {
    use std::io::Seek;
    let parsed = read_and_validate_fat_file(file, file_len)?;
    let _indices = touched_fat_slice_indices(&parsed.slices, patches)?;
    file.seek(std::io::SeekFrom::Start(0))?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_and_validate_fat_file(
    file: &mut std::fs::File,
    file_len: u64,
) -> Result<crate::patch_va::ParsedFatHeader, LoaderError> {
    use std::io::{Read, Seek, SeekFrom};
    let hdr_len = file_len.min(MAX_FAT_HDR_BYTES as u64) as usize;
    let mut hdr = vec![0u8; hdr_len];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut hdr)?;
    let parsed = parse_macho_fat_header_slices(&hdr, file_len)?;
    for (i, slice) in parsed.slices.iter().enumerate() {
        let mut sm = [0u8; 4];
        file.seek(SeekFrom::Start(slice.offset))?;
        file.read_exact(&mut sm)?;
        let Some((_se, is_64)) = is_thin_macho_magic(&sm) else {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} does not begin with thin Mach-O magic"
            )));
        };
        let min_hdr = thin_macho_min_hdr_len(is_64) as u64;
        if slice.size < min_hdr {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} truncated ({} bytes < {min_hdr}-byte Mach-O header)",
                slice.size
            )));
        }
    }
    Ok(parsed)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resign_macho_file_streaming(
    file: &mut std::fs::File,
    file_len: u64,
    patches: &[PatchOp],
) -> Result<Vec<LoadDiagnostic>, LoaderError> {
    use std::io::{Read, Seek, SeekFrom};

    // Read 8 bytes so `0xcafebabe` Java `.class` (bytes 6..8 >= 45) is disambiguated.
    let mut magic = [0u8; 8];
    let magic_len = file_len.min(8) as usize;
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut magic[..magic_len])?;
    if matches!(macho_kind(&magic[..magic_len]), MachoKind::Fat) {
        let parsed = read_and_validate_fat_file(file, file_len)?;
        let indices = touched_fat_slice_indices(&parsed.slices, patches)?;
        let mut warnings = Vec::new();
        for idx in indices {
            let slice = parsed.slices[idx];
            let mut sw = resign_thin_macho_file_streaming(file, slice.offset, slice.size)?;
            for w in &mut sw {
                w.message = format!("fat slice {idx}: {}", w.message);
            }
            warnings.append(&mut sw);
        }
        return Ok(warnings);
    }
    resign_thin_macho_file_streaming(file, 0, file_len)
}

#[cfg(not(target_arch = "wasm32"))]
fn resign_thin_macho_file_streaming(
    file: &mut std::fs::File,
    base_off: u64,
    slice_len: u64,
) -> Result<Vec<LoadDiagnostic>, LoaderError> {
    use std::io::{Read, Seek, SeekFrom, Write};

    let mut pre = [0u8; 32];
    let pre_len = slice_len.min(32) as usize;
    file.seek(SeekFrom::Start(base_off))?;
    file.read_exact(&mut pre[..pre_len])?;
    let (endian, hdr_len) = match macho_kind(&pre[..pre_len]) {
        MachoKind::Thin(e, h) if pre_len >= h => (e, h),
        MachoKind::Thin(_, h) => {
            return Err(macho_parse_err(format!(
                "truncated Mach-O header (need {h} bytes, got {pre_len})"
            )));
        }
        _ => return Err(macho_parse_err("expected a thin Mach-O 32/64 header")),
    };
    let sizeofcmds = u64::from(read_u32_end(&pre, 20, endian).unwrap_or(0));
    let total_hdr = (hdr_len as u64)
        .checked_add(sizeofcmds)
        .ok_or_else(|| macho_parse_err("Mach-O header size overflow"))?;
    if total_hdr > slice_len || total_hdr > MAX_MACHO_HEADER_BYTES {
        return Err(macho_parse_err(
            "Mach-O load commands extend past file or exceed 16 MiB",
        ));
    }
    let mut hdr = vec![0u8; total_hdr as usize];
    file.seek(SeekFrom::Start(base_off))?;
    file.read_exact(&mut hdr)?;
    let Some((dataoff, datasize)) = locate_macho_code_sig(&hdr)? else {
        return Ok(macho_warn(
            "Mach-O has no LC_CODE_SIGNATURE; ad-hoc re-sign skipped",
        ));
    };
    let end = dataoff.checked_add(datasize).ok_or_else(|| {
        LoaderError::Patch("LC_CODE_SIGNATURE offset + size overflow".to_string())
    })?;
    if end > slice_len || datasize > MAX_MACHO_HEADER_BYTES {
        return Err(LoaderError::Patch(
            "LC_CODE_SIGNATURE out of bounds or exceeds 16 MiB".to_string(),
        ));
    }
    let sig_file_off = base_off
        .checked_add(dataoff)
        .ok_or_else(|| LoaderError::Patch("LC_CODE_SIGNATURE file offset overflow".to_string()))?;
    let mut sig_blob = vec![0u8; datasize as usize];
    file.seek(SeekFrom::Start(sig_file_off))?;
    file.read_exact(&mut sig_blob)?;
    let Some(cd) = parse_code_directory(&sig_blob, dataoff, slice_len)? else {
        return Ok(macho_warn(
            "Mach-O LC_CODE_SIGNATURE lacks a CodeDirectory slot; ad-hoc re-sign skipped",
        ));
    };
    if let Some(warnings) = check_adhoc_sha256(&cd) {
        return Ok(warnings);
    }

    let limit = u64::from(cd.code_limit);
    let mut chunk_buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut digests = Vec::with_capacity((cd.n_code_slots as usize).min(4_096) * 32);
    file.seek(SeekFrom::Start(base_off))?;
    for slot in 0..cd.n_code_slots {
        let start = u64::from(slot)
            .checked_mul(cd.page_size_bytes)
            .ok_or_else(|| macho_parse_err("CodeDirectory slot offset overflow"))?;
        if start >= limit {
            break;
        }
        let mut remaining = (limit - start).min(cd.page_size_bytes);
        let mut hasher = Sha256::new();
        while remaining > 0 {
            let take = remaining.min(chunk_buf.len() as u64) as usize;
            file.read_exact(&mut chunk_buf[..take])?;
            hasher.update(&chunk_buf[..take]);
            remaining -= take as u64;
        }
        digests.extend_from_slice(&hasher.finalize());
    }
    let hashes_off = base_off
        .checked_add(cd.hashes_file_offset)
        .ok_or_else(|| LoaderError::Patch("CodeDirectory hashes offset overflow".to_string()))?;
    file.seek(SeekFrom::Start(hashes_off))?;
    file.write_all(&digests)?;
    Ok(uncovered_sig_warnings(limit, dataoff, end, slice_len))
}
