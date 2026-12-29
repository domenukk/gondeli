//! Clean-room pure-Rust UPX unpacker for NRV2B, NRV2D, NRV2E, and LZMA1 streams.
//!
//! Implements 32-bit little-endian NRV bitstream framing, pure-Rust LZMA1 range-coder decoding,
//! Adler-32 checksum verification, x86 `E8`/`E9`/`Jcc`, ARM32 LE/BE `BL`, and AArch64 LE/BE `BL`
//! branch unfiltering, and multi-format reconstruction for ELF32/ELF64 (including `AArch64`),
//! PE32/PE32+, and thin Mach-O 64 (`x86_64`/`arm64`) with strict bounds checking
//! (`MAX_UNPACK_BYTES = 128 MiB`) and zero `unsafe`.

use object::elf::{ELFCLASS32, ELFCLASS64, ELFDATA2LSB, ELFDATA2MSB, PT_LOAD};

use crate::error::LoaderError;
use crate::upx_fmt::{is_pe_container, macho64_endian, unpack_macho64, unpack_pe};
pub use crate::upx_lzma::{LzmaProps, decompress_lzma_raw, decompress_upx_lzma};

/// Maximum decompressed output accepted by [`unpack_upx`] (128 MiB bomb guard).
pub const MAX_UNPACK_BYTES: usize = 128 * 1024 * 1024;

/// Maximum number of `b_info` blocks processed in a single ELF/Mach-O reconstruction.
pub(crate) const MAX_UPX_BLOCKS: usize = 65_536;

/// Stored (uncompressed) block marker inside UPX ELF `b_info`.
pub const M_STORED: u8 = 0;

/// NRV2B 32-bit little-endian compression method identifier.
pub const M_NRV2B_LE32: u8 = 2;

/// NRV2D 32-bit little-endian compression method identifier.
pub const M_NRV2D_LE32: u8 = 5;

/// NRV2E 32-bit little-endian compression method identifier.
pub const M_NRV2E_LE32: u8 = 8;

/// LZMA compression method identifier (supported via pure-Rust LZMA1 range decoder).
pub const M_LZMA: u8 = 14;

/// UPX magic tag.
pub(crate) const UPX_MAGIC: &[u8; 4] = b"UPX!";

/// Result returned by [`unpack_upx`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpxUnpackResult {
    /// Reconstructed uncompressed image bytes.
    pub bytes: Vec<u8>,
    /// UPX `PackHeader` format version byte.
    pub version: u8,
    /// UPX `PackHeader` executable format identifier.
    pub format: u8,
    /// Primary compression method identifier from `PackHeader`.
    pub method: u8,
    /// Number of `b_info` blocks unpacked.
    pub block_count: usize,
    /// Whether the reconstructed block stream matched `PackHeader.u_adler`.
    pub checksum_verified: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PackHeader {
    pub(crate) version: u8,
    pub(crate) format: u8,
    pub(crate) method: u8,
    pub(crate) u_adler: u32,
    pub(crate) c_adler: u32,
    pub(crate) u_len: u32,
    pub(crate) c_len: u32,
    pub(crate) u_file_size: u32,
    pub(crate) filter: u8,
    pub(crate) filter_cto: u8,
    pub(crate) header_offset: usize,
}

pub(crate) const fn is_supported_method(method: u8) -> bool {
    matches!(
        method,
        M_STORED | M_NRV2B_LE32 | M_NRV2D_LE32 | M_NRV2E_LE32 | M_LZMA
    )
}

/// Update a running RFC 1950 Adler-32 checksum with `data` (pass `1` initially).
#[must_use]
pub fn adler32_update(state: u32, data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = state & 0xffff;
    let mut s2 = (state >> 16) & 0xffff;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

/// Bounded 32-bit little-endian interleaved bit/byte reader for NRV bitstreams.
struct BitReaderLe32<'a> {
    src: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReaderLe32<'a> {
    const fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn get_bit(&mut self) -> Result<u32, LoaderError> {
        if self.bit_count == 0 {
            let end = self
                .pos
                .checked_add(4)
                .ok_or_else(|| LoaderError::UpxUnpack("bitstream offset overflow".to_string()))?;
            let word = self
                .src
                .get(self.pos..end)
                .ok_or_else(|| LoaderError::UpxUnpack("truncated NRV bit buffer".to_string()))?;
            self.bit_buf = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            self.pos = end;
            self.bit_count = 32;
        }
        let bit = self.bit_buf >> 31;
        self.bit_buf <<= 1;
        self.bit_count -= 1;
        Ok(bit)
    }

    fn get_byte(&mut self) -> Result<u8, LoaderError> {
        let b = *self
            .src
            .get(self.pos)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated NRV literal byte".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_ss11(&mut self, initial: u32) -> Result<u32, LoaderError> {
        let mut val = initial;
        loop {
            let bit = self.get_bit()?;
            val = val
                .checked_mul(2)
                .and_then(|v| v.checked_add(bit))
                .ok_or_else(|| LoaderError::UpxUnpack("NRV SS11 integer overflow".to_string()))?;
            if self.get_bit()? != 0 {
                return Ok(val);
            }
        }
    }

    fn read_ss12(&mut self) -> Result<u32, LoaderError> {
        let mut val = 1u32;
        loop {
            let bit = self.get_bit()?;
            val = val
                .checked_mul(2)
                .and_then(|v| v.checked_add(bit))
                .ok_or_else(|| LoaderError::UpxUnpack("NRV SS12 integer overflow".to_string()))?;
            if self.get_bit()? != 0 {
                return Ok(val);
            }
            let extra = self.get_bit()?;
            val = (val - 1)
                .checked_mul(2)
                .and_then(|v| v.checked_add(extra))
                .ok_or_else(|| LoaderError::UpxUnpack("NRV SS12 integer overflow".to_string()))?;
        }
    }
}

fn copy_match(
    dst: &mut Vec<u8>,
    dist: usize,
    len: usize,
    max_len: usize,
) -> Result<(), LoaderError> {
    if dist == 0 || dist > dst.len() {
        return Err(LoaderError::UpxUnpack(format!(
            "NRV back-reference distance {dist} exceeds output length {}",
            dst.len()
        )));
    }
    let end = dst
        .len()
        .checked_add(len)
        .ok_or_else(|| LoaderError::UpxUnpack("NRV output size overflow".to_string()))?;
    if end > max_len {
        return Err(LoaderError::UpxUnpack(format!(
            "NRV decompressed output exceeds expected limit ({max_len} bytes)"
        )));
    }
    for _ in 0..len {
        let src_idx = dst.len() - dist;
        let byte = dst[src_idx];
        dst.push(byte);
    }
    Ok(())
}

/// Decompress a single NRV2B-LE32 block into at most `expected_len` bytes.
pub fn decompress_nrv2b(src: &[u8], expected_len: usize) -> Result<Vec<u8>, LoaderError> {
    if expected_len > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "requested block size {expected_len} exceeds limit {MAX_UNPACK_BYTES}"
        )));
    }
    let mut reader = BitReaderLe32::new(src);
    let mut dst = Vec::with_capacity(expected_len.min(1024 * 1024));
    let mut last_off = 1u32;

    loop {
        while reader.get_bit()? != 0 {
            if dst.len() >= expected_len {
                return Err(LoaderError::UpxUnpack(
                    "NRV2B literal overflows declared output size".to_string(),
                ));
            }
            dst.push(reader.get_byte()?);
        }
        let code = reader.read_ss11(1)?;
        let m_off = if code == 2 {
            last_off
        } else {
            let low = u32::from(reader.get_byte()?);
            let raw = (code - 3)
                .checked_mul(256)
                .and_then(|v| v.checked_add(low))
                .ok_or_else(|| LoaderError::UpxUnpack("NRV2B offset overflow".to_string()))?;
            if raw == u32::MAX {
                break;
            }
            let off = raw + 1;
            last_off = off;
            off
        };

        let mut m_len = reader.get_bit()?;
        m_len = m_len * 2 + reader.get_bit()?;
        if m_len == 0 {
            m_len = reader.read_ss11(1)? + 2;
        }
        let extra = u32::from(m_off > 0xd00);
        let total = usize::try_from(m_len + 1 + extra)
            .map_err(|_err| LoaderError::UpxUnpack("NRV2B match length overflow".to_string()))?;
        copy_match(&mut dst, m_off as usize, total, expected_len)?;
    }
    Ok(dst)
}

/// Decompress a single NRV2D-LE32 block into at most `expected_len` bytes.
pub fn decompress_nrv2d(src: &[u8], expected_len: usize) -> Result<Vec<u8>, LoaderError> {
    if expected_len > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "requested block size {expected_len} exceeds limit {MAX_UNPACK_BYTES}"
        )));
    }
    let mut reader = BitReaderLe32::new(src);
    let mut dst = Vec::with_capacity(expected_len.min(1024 * 1024));
    let mut last_off = 1u32;

    loop {
        while reader.get_bit()? != 0 {
            if dst.len() >= expected_len {
                return Err(LoaderError::UpxUnpack(
                    "NRV2D literal overflows declared output size".to_string(),
                ));
            }
            dst.push(reader.get_byte()?);
        }
        let code = reader.read_ss12()?;
        let (m_off, mut m_len) = if code == 2 {
            (last_off, reader.get_bit()?)
        } else {
            let low = u32::from(reader.get_byte()?);
            let raw = (code - 3)
                .checked_mul(256)
                .and_then(|v| v.checked_add(low))
                .ok_or_else(|| LoaderError::UpxUnpack("NRV2D offset overflow".to_string()))?;
            if raw == u32::MAX {
                break;
            }
            let len_hi = (!raw) & 1;
            let off = (raw >> 1) + 1;
            last_off = off;
            (off, len_hi)
        };

        m_len = m_len * 2 + reader.get_bit()?;
        if m_len == 0 {
            m_len = reader.read_ss11(1)? + 2;
        }
        let extra = u32::from(m_off > 0x500);
        let total = usize::try_from(m_len + 1 + extra)
            .map_err(|_err| LoaderError::UpxUnpack("NRV2D match length overflow".to_string()))?;
        copy_match(&mut dst, m_off as usize, total, expected_len)?;
    }
    Ok(dst)
}

/// Decompress a single NRV2E-LE32 block into at most `expected_len` bytes.
pub fn decompress_nrv2e(src: &[u8], expected_len: usize) -> Result<Vec<u8>, LoaderError> {
    if expected_len > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "requested block size {expected_len} exceeds limit {MAX_UNPACK_BYTES}"
        )));
    }
    let mut reader = BitReaderLe32::new(src);
    let mut dst = Vec::with_capacity(expected_len.min(1024 * 1024));
    let mut last_off = 1u32;

    loop {
        while reader.get_bit()? != 0 {
            if dst.len() >= expected_len {
                return Err(LoaderError::UpxUnpack(
                    "NRV2E literal overflows declared output size".to_string(),
                ));
            }
            dst.push(reader.get_byte()?);
        }
        let code = reader.read_ss12()?;
        let (m_off, len_flag) = if code == 2 {
            (last_off, reader.get_bit()?)
        } else {
            let low = u32::from(reader.get_byte()?);
            let raw = (code - 3)
                .checked_mul(256)
                .and_then(|v| v.checked_add(low))
                .ok_or_else(|| LoaderError::UpxUnpack("NRV2E offset overflow".to_string()))?;
            if raw == u32::MAX {
                break;
            }
            let flag = (!raw) & 1;
            let off = (raw >> 1) + 1;
            last_off = off;
            (off, flag)
        };

        let m_len = if len_flag != 0 {
            1 + reader.get_bit()?
        } else if reader.get_bit()? != 0 {
            3 + reader.get_bit()?
        } else {
            reader.read_ss11(1)? + 3
        };
        let extra = u32::from(m_off > 0x500);
        let total = usize::try_from(m_len + 1 + extra)
            .map_err(|_err| LoaderError::UpxUnpack("NRV2E match length overflow".to_string()))?;
        copy_match(&mut dst, m_off as usize, total, expected_len)?;
    }
    Ok(dst)
}

pub(crate) fn decompress_block(
    method: u8,
    src: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, LoaderError> {
    match method {
        M_STORED => {
            if src.len() != expected_len {
                return Err(LoaderError::UpxUnpack(format!(
                    "stored block size mismatch: got {}, expected {expected_len}",
                    src.len()
                )));
            }
            Ok(src.to_vec())
        }
        M_NRV2B_LE32 => decompress_nrv2b(src, expected_len),
        M_NRV2D_LE32 => decompress_nrv2d(src, expected_len),
        M_NRV2E_LE32 => decompress_nrv2e(src, expected_len),
        M_LZMA => decompress_upx_lzma(src, expected_len),
        other => Err(LoaderError::UnsupportedUpxMethod(other)),
    }
}

/// Apply UPX inverse branch filter (`ftid`) to an unpacked block buffer.
pub fn unfilter_block(
    buf: &mut [u8],
    ftid: u8,
    cto8: u8,
    addvalue: u32,
) -> Result<(), LoaderError> {
    match ftid {
        0x00 => Ok(()),
        // x86 CALL/JMP (E8/E9) 32-bit LE displacement unfilter (filter 0x26).
        0x26 => {
            if buf.len() < 5 {
                return Ok(());
            }
            let limit = buf.len() - 4;
            let mut i = 0usize;
            while i < limit {
                if buf[i] == 0xe8 || buf[i] == 0xe9 {
                    let pos = i + 1;
                    let val =
                        u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    let rel = val.wrapping_sub(pos as u32).wrapping_sub(addvalue);
                    buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
                    i += 5;
                } else {
                    i += 1;
                }
            }
            Ok(())
        }
        // x86 CALL/JMP (E8/E9) + Jcc (0F 8x) with CTO tag byte and BE 24-bit target (0x46 / 0x49).
        0x46 | 0x49 => {
            let allow_jcc = ftid == 0x49;
            let mut i = 0usize;
            while i + 5 <= buf.len() {
                if (buf[i] == 0xe8 || buf[i] == 0xe9) && buf[i + 1] == cto8 {
                    let pos = i + 1;
                    let abs = (u32::from(buf[pos + 1]) << 16)
                        | (u32::from(buf[pos + 2]) << 8)
                        | u32::from(buf[pos + 3]);
                    let rel = abs.wrapping_sub(pos as u32).wrapping_sub(addvalue);
                    buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
                    i += 5;
                } else if allow_jcc
                    && i + 6 <= buf.len()
                    && buf[i] == 0x0f
                    && (buf[i + 1] & 0xf0) == 0x80
                    && buf[i + 2] == cto8
                {
                    let pos = i + 2;
                    let abs = (u32::from(buf[pos + 1]) << 16)
                        | (u32::from(buf[pos + 2]) << 8)
                        | u32::from(buf[pos + 3]);
                    let rel = abs.wrapping_sub(pos as u32).wrapping_sub(addvalue);
                    buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
                    i += 6;
                } else {
                    i += 1;
                }
            }
            Ok(())
        }
        // ARM32 little-endian `BL` (0xEBxxxxxx) 24-bit word-offset unfilter.
        0x50 => {
            let mut i = 0usize;
            while i + 4 <= buf.len() {
                let word = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
                if (word >> 24) == 0xeb {
                    let target = word & 0x00ff_ffff;
                    let rel = target.wrapping_sub((i as u32) / 4) & 0x00ff_ffff;
                    let patched = (word & 0xff00_0000) | rel;
                    buf[i..i + 4].copy_from_slice(&patched.to_le_bytes());
                }
                i += 4;
            }
            Ok(())
        }
        // ARM32 big-endian `BL` (0xEBxxxxxx) 24-bit word-offset unfilter.
        0x51 => {
            let mut i = 0usize;
            while i + 4 <= buf.len() {
                let word = u32::from_be_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
                if (word >> 24) == 0xeb {
                    let target = word & 0x00ff_ffff;
                    let rel = target.wrapping_sub((i as u32) / 4) & 0x00ff_ffff;
                    let patched = (word & 0xff00_0000) | rel;
                    buf[i..i + 4].copy_from_slice(&patched.to_be_bytes());
                }
                i += 4;
            }
            Ok(())
        }
        // AArch64 little-endian `BL` (0x94xxxxxx, 26-bit signed word offset) unfilter.
        0x52 => {
            let mut i = 0usize;
            let base_words = addvalue / 4;
            while i + 4 <= buf.len() {
                let word = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
                if (word >> 26) == 0x25 {
                    let target = word & 0x03ff_ffff;
                    let rel =
                        target.wrapping_sub((i as u32) / 4).wrapping_sub(base_words) & 0x03ff_ffff;
                    let patched = (word & 0xfc00_0000) | rel;
                    buf[i..i + 4].copy_from_slice(&patched.to_le_bytes());
                }
                i += 4;
            }
            Ok(())
        }
        // AArch64 big-endian `BL` (0x94xxxxxx, 26-bit signed word offset) unfilter.
        0x53 => {
            let mut i = 0usize;
            let base_words = addvalue / 4;
            while i + 4 <= buf.len() {
                let word = u32::from_be_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
                if (word >> 26) == 0x25 {
                    let target = word & 0x03ff_ffff;
                    let rel =
                        target.wrapping_sub((i as u32) / 4).wrapping_sub(base_words) & 0x03ff_ffff;
                    let patched = (word & 0xfc00_0000) | rel;
                    buf[i..i + 4].copy_from_slice(&patched.to_be_bytes());
                }
                i += 4;
            }
            Ok(())
        }
        other => Err(LoaderError::UpxUnpack(format!(
            "unsupported UPX branch filter {other:#04x}"
        ))),
    }
}

/// Unpack a UPX-compressed ELF (32/64, including `AArch64`), PE32/PE32+, or thin Mach-O 64
/// (`x86_64`/`arm64`) binary using pure-Rust NRV2B/2D/2E or LZMA1 decompression.
pub fn unpack_upx(bytes: &[u8]) -> Result<UpxUnpackResult, LoaderError> {
    if bytes.len() < 48 {
        return Err(LoaderError::UpxUnpack(
            "input too small to contain UPX headers".to_string(),
        ));
    }
    if is_pe_container(bytes) {
        return unpack_pe(bytes);
    }
    if macho64_endian(bytes).is_some() {
        return unpack_macho64(bytes);
    }
    let (header, overlay_offset) = parse_tail_pack_header(bytes)?;
    if !is_supported_method(header.method) || header.method == M_STORED {
        return Err(LoaderError::UnsupportedUpxMethod(header.method));
    }

    let total_size = usize::try_from(header.u_file_size.max(header.u_len))
        .map_err(|_err| LoaderError::UpxUnpack("uncompressed size overflow".to_string()))?;
    if total_size == 0 || total_size > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "uncompressed size {total_size} outside 1..={MAX_UNPACK_BYTES}"
        )));
    }

    if !bytes.starts_with(b"\x7fELF") {
        return Err(LoaderError::UpxUnpack(
            "only UPX-packed ELF, PE32/PE32+, and thin Mach-O 64 containers are supported"
                .to_string(),
        ));
    }

    // Parse `l_info` immediately preceding `overlay_offset` (12 bytes: checksum, magic, lsize, ver, fmt).
    let l_off = overlay_offset.checked_sub(12).ok_or_else(|| {
        LoaderError::UpxUnpack("UPX overlay_offset precedes l_info header".to_string())
    })?;
    let l_info = bytes
        .get(l_off..l_off + 12)
        .ok_or_else(|| LoaderError::UpxUnpack("truncated UPX l_info header".to_string()))?;
    if &l_info[4..8] != UPX_MAGIC {
        return Err(LoaderError::UpxUnpack(
            "missing UPX! magic in l_info header".to_string(),
        ));
    }
    let l_lsize = usize::from(u16::from_le_bytes([l_info[8], l_info[9]]));
    if l_lsize == 0 {
        return Err(LoaderError::UpxUnpack(
            "UPX l_info declares zero loader size".to_string(),
        ));
    }

    // Skip `p_info` (12 bytes: p_progid, p_filesize, p_blocksize) right at `overlay_offset`.
    let p_info = bytes
        .get(overlay_offset..overlay_offset.saturating_add(12))
        .ok_or_else(|| LoaderError::UpxUnpack("truncated UPX p_info header".to_string()))?;
    let p_filesize = usize::try_from(u32::from_le_bytes([
        p_info[4], p_info[5], p_info[6], p_info[7],
    ]))
    .map_err(|_err| LoaderError::UpxUnpack("p_filesize overflow".to_string()))?;
    if p_filesize != 0 && p_filesize != total_size {
        return Err(LoaderError::UpxUnpack(format!(
            "p_filesize ({p_filesize}) disagrees with PackHeader size ({total_size})"
        )));
    }

    let mut cursor = overlay_offset + 12;
    let mut output = vec![0u8; total_size];
    let mut adler = 1u32;
    let mut block_count = 0usize;

    // Block 0: original ELF header + program header table starting at file offset 0.
    let data0 = read_and_unpack_block(bytes, &mut cursor, header.header_offset, 0)?;
    block_count += 1;
    adler = adler32_update(adler, &data0);
    if data0.len() > total_size {
        return Err(LoaderError::UpxUnpack(
            "initial ELF header block exceeds declared file size".to_string(),
        ));
    }
    output[..data0.len()].copy_from_slice(&data0);

    let pt_loads = parse_elf_pt_loads(&data0, total_size)?;

    // Build ordered list of Phase-1 target file intervals (remaining PT_LOAD bytes after block 0).
    let mut covered: Vec<ByteInterval> = Vec::new();
    let mut phase1_spans: Vec<(usize, usize)> = Vec::new();
    for &(off, fsz, _vaddr) in &pt_loads {
        let end = off.checked_add(fsz).ok_or_else(|| {
            LoaderError::UpxUnpack("unpacked ELF PT_LOAD offset overflow".to_string())
        })?;
        if end > total_size {
            return Err(LoaderError::UpxUnpack(format!(
                "unpacked ELF PT_LOAD [{off:#x}, {end:#x}) exceeds total size {total_size:#x}"
            )));
        }
        covered.push(ByteInterval { start: off, end });
        let start = if off == 0 { data0.len().min(end) } else { off };
        if start < end {
            phase1_spans.push((start, end - start));
        }
    }
    covered.push(ByteInterval {
        start: 0,
        end: data0.len(),
    });

    // Unpack Phase-1 blocks covering every PT_LOAD span.
    for (span_start, span_len) in phase1_spans {
        let mut filled = 0usize;
        while filled < span_len {
            if block_count >= MAX_UPX_BLOCKS {
                return Err(LoaderError::UpxUnpack(
                    "exceeded maximum UPX block count".to_string(),
                ));
            }
            let data = read_and_unpack_block(bytes, &mut cursor, header.header_offset, 0)?;
            block_count += 1;
            let remaining = span_len - filled;
            if data.len() > remaining {
                return Err(LoaderError::UpxUnpack(format!(
                    "phase-1 block ({}) exceeds remaining PT_LOAD span ({remaining})",
                    data.len()
                )));
            }
            let dst_off = span_start + filled;
            output[dst_off..dst_off + data.len()].copy_from_slice(&data);
            adler = adler32_update(adler, &data);
            filled += data.len();
        }
    }

    // Compute Phase-2 uncovered gaps inside [0, total_size) in ascending order.
    let gaps = compute_gaps(total_size, &mut covered);
    if !gaps.is_empty() {
        // Advance past the 4-byte-aligned loader stub (`l_lsize` bytes).
        let aligned = (cursor + 3) & !3;
        cursor = aligned.checked_add(l_lsize).ok_or_else(|| {
            LoaderError::UpxUnpack("loader stub skip offset overflow".to_string())
        })?;
        for gap in gaps {
            let (gap_start, gap_len) = (gap.start, gap.end - gap.start);
            let mut filled = 0usize;
            while filled < gap_len {
                if block_count >= MAX_UPX_BLOCKS {
                    return Err(LoaderError::UpxUnpack(
                        "exceeded maximum UPX block count".to_string(),
                    ));
                }
                let data = read_and_unpack_block(bytes, &mut cursor, header.header_offset, 0)?;
                block_count += 1;
                let remaining = gap_len - filled;
                if data.len() > remaining {
                    return Err(LoaderError::UpxUnpack(format!(
                        "phase-2 block ({}) exceeds remaining gap ({remaining})",
                        data.len()
                    )));
                }
                let dst_off = gap_start + filled;
                output[dst_off..dst_off + data.len()].copy_from_slice(&data);
                adler = adler32_update(adler, &data);
                filled += data.len();
            }
        }
    }

    if adler != header.u_adler {
        return Err(LoaderError::UpxUnpack(format!(
            "Adler-32 checksum mismatch: computed {adler:#010x}, expected {:#010x}",
            header.u_adler
        )));
    }

    Ok(UpxUnpackResult {
        bytes: output,
        version: header.version,
        format: header.format,
        method: header.method,
        block_count,
        checksum_verified: true,
    })
}

pub(crate) fn read_and_unpack_block(
    bytes: &[u8],
    cursor: &mut usize,
    limit: usize,
    addvalue: u32,
) -> Result<Vec<u8>, LoaderError> {
    let hdr_end = cursor
        .checked_add(12)
        .ok_or_else(|| LoaderError::UpxUnpack("b_info cursor overflow".to_string()))?;
    if hdr_end > limit || hdr_end > bytes.len() {
        return Err(LoaderError::UpxUnpack(
            "truncated UPX b_info block header".to_string(),
        ));
    }
    let h = &bytes[*cursor..hdr_end];
    let sz_unc = usize::try_from(u32::from_le_bytes([h[0], h[1], h[2], h[3]]))
        .map_err(|_err| LoaderError::UpxUnpack("b_info sz_unc overflow".to_string()))?;
    let sz_cpr = usize::try_from(u32::from_le_bytes([h[4], h[5], h[6], h[7]]))
        .map_err(|_err| LoaderError::UpxUnpack("b_info sz_cpr overflow".to_string()))?;
    let method = h[8];
    let ftid = h[9];
    let cto8 = h[10];
    if sz_unc == 0 || sz_unc > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "invalid b_info sz_unc {sz_unc}"
        )));
    }
    let payload_end = hdr_end
        .checked_add(sz_cpr)
        .ok_or_else(|| LoaderError::UpxUnpack("b_info payload overflow".to_string()))?;
    if payload_end > limit || payload_end > bytes.len() {
        return Err(LoaderError::UpxUnpack(format!(
            "truncated UPX block payload at {hdr_end:#x} (need {sz_cpr} bytes)"
        )));
    }
    let mut data = decompress_block(method, &bytes[hdr_end..payload_end], sz_unc)?;
    if data.len() != sz_unc {
        return Err(LoaderError::UpxUnpack(format!(
            "decompressed block length mismatch: got {}, expected {sz_unc}",
            data.len()
        )));
    }
    if ftid != 0 {
        unfilter_block(&mut data, ftid, cto8, addvalue)?;
    }
    *cursor = payload_end;
    Ok(data)
}

pub(crate) fn parse_pack_header_at(
    bytes: &[u8],
    hdr_off: usize,
) -> Result<PackHeader, LoaderError> {
    let hdr = bytes
        .get(hdr_off..hdr_off.saturating_add(32))
        .ok_or_else(|| LoaderError::UpxUnpack("truncated PackHeader".to_string()))?;
    if &hdr[0..4] != UPX_MAGIC {
        return Err(LoaderError::UpxUnpack(
            "UPX! PackHeader magic not found".to_string(),
        ));
    }
    Ok(PackHeader {
        version: hdr[4],
        format: hdr[5],
        method: hdr[6],
        u_adler: u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]),
        c_adler: u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]),
        u_len: u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]),
        c_len: u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]),
        u_file_size: u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]),
        filter: hdr[28],
        filter_cto: hdr[29],
        header_offset: hdr_off,
    })
}

pub(crate) fn parse_tail_pack_header(bytes: &[u8]) -> Result<(PackHeader, usize), LoaderError> {
    // UPX appends a 32-byte `PackHeader` followed by a 4-byte LE `overlay_offset` at EOF.
    let len = bytes.len();
    let hdr_off = len
        .checked_sub(36)
        .ok_or_else(|| LoaderError::UpxUnpack("missing trailing PackHeader".to_string()))?;
    let header = parse_pack_header_at(bytes, hdr_off)?;
    let overlay_offset = usize::try_from(u32::from_le_bytes([
        bytes[len - 4],
        bytes[len - 3],
        bytes[len - 2],
        bytes[len - 1],
    ]))
    .map_err(|_err| LoaderError::UpxUnpack("overlay_offset overflow".to_string()))?;
    if overlay_offset >= hdr_off {
        return Err(LoaderError::UpxUnpack(
            "overlay_offset points past PackHeader".to_string(),
        ));
    }
    Ok((header, overlay_offset))
}

fn parse_elf_pt_loads(
    header_bytes: &[u8],
    total_size: usize,
) -> Result<Vec<(usize, usize, u64)>, LoaderError> {
    if header_bytes.len() < 52 || !header_bytes.starts_with(b"\x7fELF") {
        return Err(LoaderError::UpxUnpack(
            "unpacked initial block is not a valid ELF header".to_string(),
        ));
    }
    let class = header_bytes[4];
    let le = match header_bytes[5] {
        ELFDATA2LSB => true,
        ELFDATA2MSB => false,
        other => {
            return Err(LoaderError::UpxUnpack(format!(
                "invalid unpacked ELF data encoding {other}"
            )));
        }
    };
    let r16 = |off: usize| -> Result<u16, LoaderError> {
        let s = header_bytes
            .get(off..off + 2)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated unpacked ELF header".to_string()))?;
        Ok(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let r32 = |off: usize| -> Result<u32, LoaderError> {
        let s = header_bytes
            .get(off..off + 4)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated unpacked ELF header".to_string()))?;
        Ok(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };
    let r64 = |off: usize| -> Result<u64, LoaderError> {
        let s = header_bytes
            .get(off..off + 8)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated unpacked ELF header".to_string()))?;
        Ok(if le {
            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
        } else {
            u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
        })
    };

    let (is_64, phoff, phent, phnum) = match class {
        ELFCLASS32 => (
            false,
            r32(28)? as usize,
            usize::from(r16(42)?),
            usize::from(r16(44)?),
        ),
        ELFCLASS64 => {
            if header_bytes.len() < 64 {
                return Err(LoaderError::UpxUnpack(
                    "truncated unpacked ELF64 header".to_string(),
                ));
            }
            (
                true,
                usize::try_from(r64(32)?)
                    .map_err(|_err| LoaderError::UpxUnpack("e_phoff overflow".to_string()))?,
                usize::from(r16(54)?),
                usize::from(r16(56)?),
            )
        }
        other => {
            return Err(LoaderError::UpxUnpack(format!(
                "invalid unpacked ELF class {other}"
            )));
        }
    };

    let min_ent = if is_64 { 56 } else { 32 };
    if phent < min_ent {
        return Err(LoaderError::UpxUnpack(format!(
            "unpacked ELF e_phentsize {phent} too small"
        )));
    }
    let mut loads = Vec::new();
    for idx in 0..phnum {
        let base = idx
            .checked_mul(phent)
            .and_then(|o| phoff.checked_add(o))
            .ok_or_else(|| LoaderError::UpxUnpack("phdr table overflow".to_string()))?;
        if r32(base)? != PT_LOAD {
            continue;
        }
        let (p_offset, p_vaddr, p_filesz) = if is_64 {
            (
                usize::try_from(r64(base + 8)?)
                    .map_err(|_err| LoaderError::UpxUnpack("p_offset overflow".to_string()))?,
                r64(base + 16)?,
                usize::try_from(r64(base + 32)?)
                    .map_err(|_err| LoaderError::UpxUnpack("p_filesz overflow".to_string()))?,
            )
        } else {
            (
                r32(base + 4)? as usize,
                u64::from(r32(base + 8)?),
                r32(base + 16)? as usize,
            )
        };
        if p_filesz == 0 {
            continue;
        }
        if p_offset.saturating_add(p_filesz) > total_size {
            return Err(LoaderError::UpxUnpack(
                "unpacked PT_LOAD extends past declared file size".to_string(),
            ));
        }
        loads.push((p_offset, p_filesz, p_vaddr));
    }
    loads.sort_by_key(|&(off, _, _)| off);
    Ok(loads)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ByteInterval {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

pub(crate) fn compute_gaps(total_size: usize, covered: &mut [ByteInterval]) -> Vec<ByteInterval> {
    covered.sort();
    let mut gaps = Vec::new();
    let mut pos = 0usize;
    for span in covered.iter() {
        if span.start > pos {
            gaps.push(ByteInterval {
                start: pos,
                end: span.start,
            });
        }
        if span.end > pos {
            pos = span.end;
        }
    }
    if pos < total_size {
        gaps.push(ByteInterval {
            start: pos,
            end: total_size,
        });
    }
    gaps
}
