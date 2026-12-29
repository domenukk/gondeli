// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-format UPX container unpackers for PE32/PE32+ and thin Mach-O 64 (`x86_64` / `arm64`).
//!
//! Shares the strict [`MAX_UNPACK_BYTES`] bomb guard, Adler-32 checksum verification, block
//! decompressors (`NRV2B`/`NRV2D`/`NRV2E`/`LZMA`), and branch unfilters with [`crate::upx`].

use gndli_core::{Endianness, read_u16_le, read_u32_le};

use crate::error::LoaderError;
use crate::patch_fmt::{read_u32_end, read_u64_end};
use crate::upx::{
    ByteInterval, MAX_UNPACK_BYTES, MAX_UPX_BLOCKS, PackHeader, UPX_MAGIC, UpxUnpackResult,
    adler32_update, compute_gaps, decompress_block, is_supported_method, parse_pack_header_at,
    parse_tail_pack_header, read_and_unpack_block, unfilter_block,
};

/// Minimum DOS header size in a PE image.
const PE_DOS_HDR_MIN: usize = 0x40;
/// Offset of `e_lfanew` inside the DOS header.
const PE_LFANEW_OFF: usize = 0x3c;
/// Size of `IMAGE_NT_HEADERS` signature + `IMAGE_FILE_HEADER` (4 + 20 bytes).
const PE_COFF_HDR_LEN: usize = 24;
/// Offset of `NumberOfSections` relative to `PE\0\0`.
const PE_NUM_SECTIONS_OFF: usize = 6;
/// Offset of `SizeOfOptionalHeader` relative to `PE\0\0`.
const PE_OPT_SIZE_OFF: usize = 20;
/// PE32 `OptionalHeader.Magic`.
const PE_OPT_MAGIC_32: u16 = 0x010b;
/// PE32+ `OptionalHeader.Magic`.
const PE_OPT_MAGIC_64: u16 = 0x020b;
/// Length of one `IMAGE_SECTION_HEADER` entry.
const PE_SECTION_HDR_LEN: usize = 40;
/// Offset of `SizeOfRawData` inside `IMAGE_SECTION_HEADER`.
const PE_SEC_RAW_SIZE_OFF: usize = 16;
/// Offset of `PointerToRawData` inside `IMAGE_SECTION_HEADER`.
const PE_SEC_RAW_PTR_OFF: usize = 20;
/// Maximum prefix bytes scanned when searching for an embedded `UPX!` `PackHeader` in a PE image.
const PE_PACK_HEADER_SCAN_LIMIT: usize = 16 * 1024 * 1024;
/// Byte length of a standard UPX `PackHeader` (v10+).
const PACK_HEADER_LEN: usize = 32;
/// Byte length of UPX `l_info` and `p_info` framing headers.
const UPX_INFO_LEN: usize = 12;

/// Thin Mach-O 64-bit big-endian magic (`MH_MAGIC_64`).
const MH_MAGIC_64: u32 = 0xfeed_facf;
/// Thin Mach-O 64-bit little-endian magic (`MH_CIGAM_64`, read as BE bytes).
const MH_CIGAM_64_BE: u32 = 0xcffa_edfe;
/// Mach-O `mach_header_64` length in bytes.
const MACHO64_HDR_LEN: usize = 32;
/// Mach-O `CPU_TYPE_X86_64` (`CPU_TYPE_X86 | CPU_ARCH_ABI64`).
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
/// Mach-O `CPU_TYPE_ARM64` (`CPU_TYPE_ARM | CPU_ARCH_ABI64`).
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
/// Mach-O `LC_SEGMENT_64` load-command identifier.
const LC_SEGMENT_64: u32 = 0x19;
/// Minimum byte length of an `LC_SEGMENT_64` load command.
const LC_SEGMENT_64_MIN_LEN: usize = 72;
/// Offset of `fileoff` inside `segment_command_64`.
const SEG64_FILEOFF_OFF: usize = 40;
/// Offset of `filesize` inside `segment_command_64`.
const SEG64_FILESIZE_OFF: usize = 48;

struct PeSection {
    name: [u8; 8],
    raw_ptr: usize,
    raw_size: usize,
}

impl PeSection {
    fn is_upx1(&self) -> bool {
        self.name.starts_with(b"UPX1") || self.name.starts_with(b".UPX1")
    }
}

struct MachoSpan {
    fileoff: usize,
    filesize: usize,
}

#[derive(Clone, Copy)]
struct FileSpan {
    start: usize,
    len: usize,
}

/// Return `true` when `bytes` begins with a valid `MZ` + `PE\0\0` signature.
pub(crate) fn is_pe_container(bytes: &[u8]) -> bool {
    if bytes.len() < PE_DOS_HDR_MIN || !bytes.starts_with(b"MZ") {
        return false;
    }
    let Some(lfanew) = read_u32_le(bytes, PE_LFANEW_OFF) else {
        return false;
    };
    let off = lfanew as usize;
    bytes.get(off..off.saturating_add(4)) == Some(b"PE\0\0".as_slice())
}

/// Return `Some(Endianness)` when `bytes` begins with a thin 64-bit Mach-O header.
pub(crate) fn macho64_endian(bytes: &[u8]) -> Option<Endianness> {
    let magic_bytes = bytes.get(0..4)?;
    let magic = u32::from_be_bytes([
        magic_bytes[0],
        magic_bytes[1],
        magic_bytes[2],
        magic_bytes[3],
    ]);
    match magic {
        MH_MAGIC_64 => Some(Endianness::Big),
        MH_CIGAM_64_BE => Some(Endianness::Little),
        _ => None,
    }
}

fn parse_pe_sections(bytes: &[u8]) -> Result<Vec<PeSection>, LoaderError> {
    let lfanew = usize::try_from(
        read_u32_le(bytes, PE_LFANEW_OFF)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated PE e_lfanew".to_string()))?,
    )
    .map_err(|_err| LoaderError::UpxUnpack("PE e_lfanew exceeds usize".to_string()))?;
    let pe_hdr = bytes
        .get(lfanew..)
        .ok_or_else(|| LoaderError::UpxUnpack("PE e_lfanew extends past EOF".to_string()))?;
    if pe_hdr.len() < PE_COFF_HDR_LEN || &pe_hdr[..4] != b"PE\0\0" {
        return Err(LoaderError::UpxUnpack(
            "missing PE\\0\\0 header".to_string(),
        ));
    }
    let num_sections = usize::from(
        read_u16_le(pe_hdr, PE_NUM_SECTIONS_OFF)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated PE NumberOfSections".to_string()))?,
    );
    let opt_size =
        usize::from(read_u16_le(pe_hdr, PE_OPT_SIZE_OFF).ok_or_else(|| {
            LoaderError::UpxUnpack("truncated PE SizeOfOptionalHeader".to_string())
        })?);
    let opt = pe_hdr
        .get(PE_COFF_HDR_LEN..PE_COFF_HDR_LEN.saturating_add(opt_size))
        .ok_or_else(|| LoaderError::UpxUnpack("truncated PE OptionalHeader".to_string()))?;
    let magic = read_u16_le(opt, 0)
        .ok_or_else(|| LoaderError::UpxUnpack("truncated PE OptionalHeader magic".to_string()))?;
    if magic != PE_OPT_MAGIC_32 && magic != PE_OPT_MAGIC_64 {
        return Err(LoaderError::UpxUnpack(format!(
            "unsupported PE OptionalHeader magic {magic:#06x} (expected PE32 or PE32+)"
        )));
    }
    let sec_table_off = lfanew
        .checked_add(PE_COFF_HDR_LEN)
        .and_then(|v| v.checked_add(opt_size))
        .ok_or_else(|| LoaderError::UpxUnpack("PE section table offset overflow".to_string()))?;
    let mut sections = Vec::with_capacity(num_sections.min(128));
    for idx in 0..num_sections {
        let base = sec_table_off
            .checked_add(idx.saturating_mul(PE_SECTION_HDR_LEN))
            .ok_or_else(|| LoaderError::UpxUnpack("PE section header overflow".to_string()))?;
        let sh = bytes
            .get(base..base + PE_SECTION_HDR_LEN)
            .ok_or_else(|| LoaderError::UpxUnpack("truncated PE section header".to_string()))?;
        let mut name = [0u8; 8];
        name.copy_from_slice(&sh[..8]);
        let raw_size = read_u32_le(sh, PE_SEC_RAW_SIZE_OFF).unwrap_or(0) as usize;
        let raw_ptr = read_u32_le(sh, PE_SEC_RAW_PTR_OFF).unwrap_or(0) as usize;
        sections.push(PeSection {
            name,
            raw_ptr,
            raw_size,
        });
    }
    Ok(sections)
}

fn find_pe_pack_headers(bytes: &[u8]) -> Vec<PackHeader> {
    let mut found = Vec::new();
    let scan_end = bytes.len().min(PE_PACK_HEADER_SCAN_LIMIT);
    let Some(scan) = bytes.get(..scan_end) else {
        return found;
    };
    for (idx, win) in scan.windows(4).enumerate() {
        if win != UPX_MAGIC {
            continue;
        }
        if let Ok(hdr) = parse_pack_header_at(bytes, idx) {
            found.push(hdr);
        }
    }
    found
}

fn verify_and_decompress_pe_payload(
    hdr: PackHeader,
    payload: &[u8],
) -> Result<UpxUnpackResult, LoaderError> {
    if !is_supported_method(hdr.method) {
        return Err(LoaderError::UnsupportedUpxMethod(hdr.method));
    }
    if hdr.c_adler != 0 && adler32_update(1, payload) != hdr.c_adler {
        return Err(LoaderError::UpxUnpack(
            "PE UPX compressed payload Adler-32 mismatch".to_string(),
        ));
    }
    let u_len = usize::try_from(hdr.u_len)
        .map_err(|_err| LoaderError::UpxUnpack("PE UPX u_len overflow".to_string()))?;
    if u_len == 0 || u_len > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "PE UPX uncompressed size {u_len} outside 1..={MAX_UNPACK_BYTES}"
        )));
    }
    let mut unpacked = decompress_block(hdr.method, payload, u_len)?;
    if unpacked.len() != u_len {
        return Err(LoaderError::UpxUnpack(format!(
            "PE UPX decompressed length mismatch: got {}, expected {u_len}",
            unpacked.len()
        )));
    }
    if hdr.filter != 0 {
        unfilter_block(&mut unpacked, hdr.filter, hdr.filter_cto, 0)?;
    }
    let actual_adler = adler32_update(1, &unpacked);
    if actual_adler != hdr.u_adler {
        return Err(LoaderError::UpxUnpack(format!(
            "PE UPX Adler-32 mismatch: computed {actual_adler:#010x}, expected {:#010x}",
            hdr.u_adler
        )));
    }
    Ok(UpxUnpackResult {
        bytes: unpacked,
        version: hdr.version,
        format: hdr.format,
        method: hdr.method,
        block_count: 1,
        checksum_verified: true,
    })
}

/// Unpack a UPX-packed PE32 or PE32+ executable image.
pub(crate) fn unpack_pe(bytes: &[u8]) -> Result<UpxUnpackResult, LoaderError> {
    let sections = parse_pe_sections(bytes)?;
    let headers = find_pe_pack_headers(bytes);
    if headers.is_empty() {
        return Err(LoaderError::UpxUnpack(
            "no UPX! PackHeader found in PE image".to_string(),
        ));
    }
    let mut last_err: Option<LoaderError> = None;
    for hdr in headers {
        let u_check = hdr.u_file_size.max(hdr.u_len) as usize;
        if u_check == 0 || u_check > MAX_UNPACK_BYTES {
            last_err = Some(LoaderError::UpxUnpack(format!(
                "PE UPX uncompressed size {u_check} outside 1..={MAX_UNPACK_BYTES}"
            )));
            continue;
        }
        let c_len = hdr.c_len as usize;
        if c_len == 0 || c_len > bytes.len() {
            last_err = Some(LoaderError::UpxUnpack(format!(
                "PE UPX compressed size {c_len} out of bounds"
            )));
            continue;
        }
        let mut candidate_offsets = Vec::new();
        for sec in &sections {
            if sec.is_upx1() && sec.raw_size >= c_len {
                candidate_offsets.push(sec.raw_ptr);
            }
        }
        candidate_offsets.push(hdr.header_offset.saturating_add(PACK_HEADER_LEN));
        for sec in &sections {
            if !sec.is_upx1() && sec.raw_size >= c_len {
                candidate_offsets.push(sec.raw_ptr);
            }
        }
        candidate_offsets.sort_unstable();
        candidate_offsets.dedup();

        for off in candidate_offsets {
            let Some(payload) = bytes.get(off..off.saturating_add(c_len)) else {
                continue;
            };
            match verify_and_decompress_pe_payload(hdr, payload) {
                Ok(res) => return Ok(res),
                Err(err) => last_err = Some(err),
            }
        }
    }
    Err(last_err.unwrap_or_else(|| {
        LoaderError::UpxUnpack("failed to locate valid UPX payload in PE image".to_string())
    }))
}

fn parse_macho64_segments(
    header_bytes: &[u8],
    total_size: usize,
) -> Result<Vec<MachoSpan>, LoaderError> {
    let endian = macho64_endian(header_bytes).ok_or_else(|| {
        LoaderError::UpxUnpack(
            "unpacked initial block is not a valid thin Mach-O 64 header".to_string(),
        )
    })?;
    if header_bytes.len() < MACHO64_HDR_LEN {
        return Err(LoaderError::UpxUnpack(
            "truncated unpacked Mach-O 64 header".to_string(),
        ));
    }
    let cputype = read_u32_end(header_bytes, 4, endian).unwrap_or(0);
    if cputype != CPU_TYPE_X86_64 && cputype != CPU_TYPE_ARM64 {
        return Err(LoaderError::UpxUnpack(format!(
            "unsupported Mach-O 64 cputype {cputype:#010x} (expected x86_64 or arm64)"
        )));
    }
    let ncmds = read_u32_end(header_bytes, 16, endian).unwrap_or(0) as usize;
    let sizeofcmds = read_u32_end(header_bytes, 20, endian).unwrap_or(0) as usize;
    let cmds_end = MACHO64_HDR_LEN
        .checked_add(sizeofcmds)
        .filter(|&e| e <= header_bytes.len())
        .ok_or_else(|| {
            LoaderError::UpxUnpack("unpacked Mach-O load commands extend past block 0".to_string())
        })?;
    let mut cursor = MACHO64_HDR_LEN;
    let mut spans = Vec::new();
    for _ in 0..ncmds {
        if cursor + 8 > cmds_end {
            return Err(LoaderError::UpxUnpack(
                "truncated Mach-O load command header".to_string(),
            ));
        }
        let cmd = read_u32_end(header_bytes, cursor, endian).unwrap_or(0);
        let cmdsize = read_u32_end(header_bytes, cursor + 4, endian).unwrap_or(0) as usize;
        if cmdsize < 8 || cursor.saturating_add(cmdsize) > cmds_end {
            return Err(LoaderError::UpxUnpack(
                "invalid Mach-O load command size".to_string(),
            ));
        }
        if cmd == LC_SEGMENT_64 && cmdsize >= LC_SEGMENT_64_MIN_LEN {
            let fileoff = usize::try_from(
                read_u64_end(header_bytes, cursor + SEG64_FILEOFF_OFF, endian).unwrap_or(0),
            )
            .map_err(|_err| LoaderError::UpxUnpack("Mach-O fileoff overflow".to_string()))?;
            let filesize = usize::try_from(
                read_u64_end(header_bytes, cursor + SEG64_FILESIZE_OFF, endian).unwrap_or(0),
            )
            .map_err(|_err| LoaderError::UpxUnpack("Mach-O filesize overflow".to_string()))?;
            if filesize > 0 {
                if fileoff.saturating_add(filesize) > total_size {
                    return Err(LoaderError::UpxUnpack(
                        "unpacked Mach-O LC_SEGMENT_64 extends past declared file size".to_string(),
                    ));
                }
                spans.push(MachoSpan { fileoff, filesize });
            }
        }
        cursor += cmdsize;
    }
    spans.sort_by_key(|s| s.fileoff);
    Ok(spans)
}

/// Unpack a UPX-packed thin Mach-O 64 (`x86_64` or `arm64`) binary using the standard UPX
/// `l_info` / `p_info` / `b_info` block layout.
pub(crate) fn unpack_macho64(bytes: &[u8]) -> Result<UpxUnpackResult, LoaderError> {
    let endian = macho64_endian(bytes)
        .ok_or_else(|| LoaderError::UpxUnpack("expected thin Mach-O 64 header".to_string()))?;
    if bytes.len() < MACHO64_HDR_LEN {
        return Err(LoaderError::UpxUnpack(
            "truncated Mach-O 64 header".to_string(),
        ));
    }
    let outer_cpu = read_u32_end(bytes, 4, endian).unwrap_or(0);
    if outer_cpu != CPU_TYPE_X86_64 && outer_cpu != CPU_TYPE_ARM64 {
        return Err(LoaderError::UpxUnpack(format!(
            "unsupported Mach-O 64 cputype {outer_cpu:#010x} (expected x86_64 or arm64)"
        )));
    }
    let (header, overlay_offset) = parse_tail_pack_header(bytes)?;
    if !is_supported_method(header.method) || header.method == crate::upx::M_STORED {
        return Err(LoaderError::UnsupportedUpxMethod(header.method));
    }
    let total_size = usize::try_from(header.u_file_size.max(header.u_len))
        .map_err(|_err| LoaderError::UpxUnpack("uncompressed size overflow".to_string()))?;
    if total_size == 0 || total_size > MAX_UNPACK_BYTES {
        return Err(LoaderError::UpxUnpack(format!(
            "uncompressed size {total_size} outside 1..={MAX_UNPACK_BYTES}"
        )));
    }
    let l_off = overlay_offset.checked_sub(UPX_INFO_LEN).ok_or_else(|| {
        LoaderError::UpxUnpack("UPX overlay_offset precedes l_info header".to_string())
    })?;
    let l_info = bytes
        .get(l_off..l_off + UPX_INFO_LEN)
        .ok_or_else(|| LoaderError::UpxUnpack("truncated UPX l_info header".to_string()))?;
    if &l_info[4..8] != UPX_MAGIC {
        return Err(LoaderError::UpxUnpack(
            "missing UPX! magic in Mach-O l_info header".to_string(),
        ));
    }
    let l_lsize = usize::from(u16::from_le_bytes([l_info[8], l_info[9]]));
    if l_lsize == 0 {
        return Err(LoaderError::UpxUnpack(
            "UPX Mach-O l_info declares zero loader size".to_string(),
        ));
    }
    let p_info = bytes
        .get(overlay_offset..overlay_offset.saturating_add(UPX_INFO_LEN))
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

    let mut cursor = overlay_offset + UPX_INFO_LEN;
    let mut output = vec![0u8; total_size];
    let mut adler = 1u32;
    let mut block_count = 0usize;

    let data0 = read_and_unpack_block(bytes, &mut cursor, header.header_offset, 0)?;
    block_count += 1;
    adler = adler32_update(adler, &data0);
    if data0.len() > total_size {
        return Err(LoaderError::UpxUnpack(
            "initial Mach-O header block exceeds declared file size".to_string(),
        ));
    }
    output[..data0.len()].copy_from_slice(&data0);

    let segments = parse_macho64_segments(&data0, total_size)?;
    let mut covered: Vec<ByteInterval> = vec![ByteInterval {
        start: 0,
        end: data0.len(),
    }];
    let mut phase1_spans: Vec<FileSpan> = Vec::new();
    for seg in segments {
        let end = seg
            .fileoff
            .checked_add(seg.filesize)
            .ok_or_else(|| LoaderError::UpxUnpack("Mach-O segment offset overflow".to_string()))?;
        covered.push(ByteInterval {
            start: seg.fileoff,
            end,
        });
        let start = if seg.fileoff == 0 {
            data0.len().min(end)
        } else {
            seg.fileoff
        };
        if start < end {
            phase1_spans.push(FileSpan {
                start,
                len: end - start,
            });
        }
    }

    for span in phase1_spans {
        let (span_start, span_len) = (span.start, span.len);
        let mut filled = 0usize;
        while filled < span_len {
            if block_count >= MAX_UPX_BLOCKS {
                return Err(LoaderError::UpxUnpack(
                    "exceeded maximum UPX block count".to_string(),
                ));
            }
            let data = read_and_unpack_block(bytes, &mut cursor, header.header_offset, 0)?;
            block_count += 1;
            if data.len() > span_len - filled {
                return Err(LoaderError::UpxUnpack(
                    "Mach-O phase-1 block exceeds remaining segment span".to_string(),
                ));
            }
            output[span_start + filled..span_start + filled + data.len()].copy_from_slice(&data);
            adler = adler32_update(adler, &data);
            filled += data.len();
        }
    }

    let gaps = compute_gaps(total_size, &mut covered);
    if !gaps.is_empty() {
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
                if data.len() > gap_len - filled {
                    return Err(LoaderError::UpxUnpack(
                        "Mach-O phase-2 block exceeds remaining gap".to_string(),
                    ));
                }
                output[gap_start + filled..gap_start + filled + data.len()].copy_from_slice(&data);
                adler = adler32_update(adler, &data);
                filled += data.len();
            }
        }
    }

    if adler != header.u_adler {
        return Err(LoaderError::UpxUnpack(format!(
            "Mach-O UPX Adler-32 mismatch: computed {adler:#010x}, expected {:#010x}",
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
