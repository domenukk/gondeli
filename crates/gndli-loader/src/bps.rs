//! Clean-room `IPS` and `BPS1` binary delta patch creation and application.
//!
//! Both formats are strictly bounds-checked, deterministic, `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean. `BPS1` verifies source, target, and patch CRC32 checksums and
//! enforces [`MAX_BPS_OUTPUT`] (256 MiB) before allocating the output buffer.

use std::collections::BTreeMap;

use crate::error::LoaderError;

/// Maximum target output size accepted by [`apply_bps`] and [`apply_ips`] (256 MiB bomb guard).
pub const MAX_BPS_OUTPUT: usize = 256 * 1024 * 1024;

/// Maximum metadata payload size accepted inside a `BPS1` patch (4 MiB).
const MAX_BPS_METADATA: usize = 4 * 1024 * 1024;

/// Maximum `IPS` 24-bit record offset (`0xFF_FFFF`).
const MAX_IPS_OFFSET: usize = 0x00ff_ffff;

/// Maximum `IPS` single non-RLE record length (`u16::MAX`).
const MAX_IPS_RECORD_LEN: usize = u16::MAX as usize;

/// `IPS` magic header bytes.
const IPS_MAGIC: &[u8; 5] = b"PATCH";

/// `IPS` end-of-file marker bytes.
const IPS_EOF: &[u8; 3] = b"EOF";

/// 24-bit offset whose big-endian encoding spells ASCII `EOF` (`0x45_4f46`).
const IPS_EOF_OFFSET: usize = 0x45_4f46;

/// `BPS1` magic header bytes.
const BPS_MAGIC: &[u8; 4] = b"BPS1";

/// Size of the `BPS1` trailing CRC32 footer (source, target, patch).
const BPS_FOOTER_LEN: usize = 12;

/// Minimum match length emitted by [`encode_bps`] using `SourceCopy`.
const BPS_MIN_MATCH: usize = 8;

/// Cap indexed match positions per 8-byte key to keep [`encode_bps`] bounded in time/memory.
const BPS_MAX_CHAIN: usize = 16;

/// Compute the standard IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`, reflected) of `data`.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Update an existing IEEE 802.3 CRC32 accumulator with `data`.
#[must_use]
pub fn crc32_update(initial: u32, data: &[u8]) -> u32 {
    let mut crc = !initial;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// IPS (International Patching System)
// ---------------------------------------------------------------------------

/// Encode an `IPS` delta patch transforming `source` into `target`.
///
/// Supports RLE encoding for runs of at least 8 identical bytes. Returns [`LoaderError::Delta`] if
/// `target` exceeds the 24-bit `IPS` offset space (16 MiB - 1) or if `target` is shorter than
/// `source` (standard `IPS` without truncation extension cannot shrink files; use `BPS1`).
pub fn encode_ips(source: &[u8], target: &[u8]) -> Result<Vec<u8>, LoaderError> {
    if target.len() > MAX_IPS_OFFSET {
        return Err(LoaderError::Delta(format!(
            "IPS target length {} exceeds 24-bit address limit {MAX_IPS_OFFSET}",
            target.len()
        )));
    }
    if target.len() < source.len() {
        return Err(LoaderError::Delta(
            "IPS format does not support shrinking target below source length; use BPS1"
                .to_string(),
        ));
    }

    let mut out = Vec::from(*IPS_MAGIC);
    let mut i = 0usize;
    let n = target.len();

    while i < n {
        if i < source.len() && source[i] == target[i] {
            i += 1;
            continue;
        }
        // `0x454f46` spells ASCII `EOF`; back up by 1 byte if a hunk would start there.
        if i == IPS_EOF_OFFSET {
            i -= 1;
        }

        // Check for a profitable RLE run (at least 8 identical bytes, capped at `u16::MAX`).
        let run_byte = target[i];
        let mut run_len = 1usize;
        while i + run_len < n && run_len < MAX_IPS_RECORD_LEN && target[i + run_len] == run_byte {
            run_len += 1;
        }
        if run_len >= 8 {
            write_u24_be(&mut out, i as u32);
            out.extend_from_slice(&0u16.to_be_bytes());
            out.extend_from_slice(&(run_len as u16).to_be_bytes());
            out.push(run_byte);
            i += run_len;
            continue;
        }

        // Otherwise coalesce differing bytes (bridging tiny matching gaps <= 5 bytes, since a new
        // IPS record header costs 5 bytes).
        let start = i;
        while i < n && (i - start) < MAX_IPS_RECORD_LEN {
            let differs = i >= source.len() || source[i] != target[i];
            if differs {
                // Break before a long RLE run if we already have pending bytes, except right at
                // `IPS_EOF_OFFSET` (which would re-trigger the `i -= 1` backup and loop forever).
                if i > start && i != IPS_EOF_OFFSET {
                    let b = target[i];
                    let mut r = 1usize;
                    while i + r < n && r < 14 && target[i + r] == b {
                        r += 1;
                    }
                    if r >= 14 {
                        break;
                    }
                }
                i += 1;
                continue;
            }
            let mut same = 0usize;
            while i + same < n
                && i + same < source.len()
                && source[i + same] == target[i + same]
                && same < 6
            {
                same += 1;
            }
            if same >= 6 || (i + same - start) > MAX_IPS_RECORD_LEN {
                break;
            }
            i += same;
        }

        // Trim trailing equal bytes that were bridged without a following diff.
        let mut end = i;
        while end > start + 1 && end <= source.len() && source[end - 1] == target[end - 1] {
            end -= 1;
        }
        let len = end - start;
        write_u24_be(&mut out, start as u32);
        out.extend_from_slice(&(len as u16).to_be_bytes());
        out.extend_from_slice(&target[start..end]);
        i = end;
    }

    out.extend_from_slice(IPS_EOF);
    Ok(out)
}

/// Apply an `IPS` delta patch (including RLE records and optional 3-byte truncation suffix) to
/// `source`, returning the patched byte vector.
pub fn apply_ips(source: &[u8], patch: &[u8]) -> Result<Vec<u8>, LoaderError> {
    if patch.len() < IPS_MAGIC.len() + IPS_EOF.len() || &patch[..5] != IPS_MAGIC {
        return Err(LoaderError::Delta(
            "invalid IPS patch: missing `PATCH` header".to_string(),
        ));
    }
    if source.len() > MAX_BPS_OUTPUT {
        return Err(LoaderError::Delta(format!(
            "IPS source length {} exceeds limit {MAX_BPS_OUTPUT}",
            source.len()
        )));
    }

    let mut out = source.to_vec();
    let mut pos = IPS_MAGIC.len();

    loop {
        let header = patch.get(pos..pos.saturating_add(3)).ok_or_else(|| {
            LoaderError::Delta("truncated IPS patch: missing record offset or `EOF`".to_string())
        })?;
        pos += 3;
        if header == IPS_EOF {
            let rem = patch.len() - pos;
            if rem == 0 {
                return Ok(out);
            }
            if rem == 3 {
                let trunc_len = usize::from(patch[pos]) << 16
                    | usize::from(patch[pos + 1]) << 8
                    | usize::from(patch[pos + 2]);
                if trunc_len > out.len() {
                    return Err(LoaderError::Delta(format!(
                        "IPS truncation length {trunc_len} exceeds patched output length {}",
                        out.len()
                    )));
                }
                out.truncate(trunc_len);
                return Ok(out);
            }
            return Err(LoaderError::Delta(format!(
                "IPS patch contains {rem} unexpected trailing byte(s) after `EOF`"
            )));
        }

        let offset =
            (usize::from(header[0]) << 16) | (usize::from(header[1]) << 8) | usize::from(header[2]);
        let size_bytes = patch.get(pos..pos.saturating_add(2)).ok_or_else(|| {
            LoaderError::Delta("truncated IPS patch: missing record size".to_string())
        })?;
        pos += 2;
        let size = usize::from(u16::from_be_bytes([size_bytes[0], size_bytes[1]]));

        if size == 0 {
            let rle_hdr = patch.get(pos..pos.saturating_add(3)).ok_or_else(|| {
                LoaderError::Delta("truncated IPS patch: missing RLE record payload".to_string())
            })?;
            pos += 3;
            let rle_len = usize::from(u16::from_be_bytes([rle_hdr[0], rle_hdr[1]]));
            let fill = rle_hdr[2];
            if rle_len == 0 {
                return Err(LoaderError::Delta(
                    "invalid IPS RLE record with length 0".to_string(),
                ));
            }
            let end = offset
                .checked_add(rle_len)
                .ok_or_else(|| LoaderError::Delta("IPS RLE end offset overflow".to_string()))?;
            if end > MAX_BPS_OUTPUT {
                return Err(LoaderError::Delta(format!(
                    "IPS RLE record end {end} exceeds limit {MAX_BPS_OUTPUT}"
                )));
            }
            if end > out.len() {
                out.resize(end, 0);
            }
            out[offset..end].fill(fill);
        } else {
            let data = patch.get(pos..pos.saturating_add(size)).ok_or_else(|| {
                LoaderError::Delta(format!(
                    "truncated IPS patch: expected {size} payload bytes at {pos:#x}"
                ))
            })?;
            pos += size;
            let end = offset
                .checked_add(size)
                .ok_or_else(|| LoaderError::Delta("IPS record end offset overflow".to_string()))?;
            if end > MAX_BPS_OUTPUT {
                return Err(LoaderError::Delta(format!(
                    "IPS record end {end} exceeds limit {MAX_BPS_OUTPUT}"
                )));
            }
            if end > out.len() {
                out.resize(end, 0);
            }
            out[offset..end].copy_from_slice(data);
        }
    }
}

fn write_u24_be(out: &mut Vec<u8>, val: u32) {
    out.push(((val >> 16) & 0xff) as u8);
    out.push(((val >> 8) & 0xff) as u8);
    out.push((val & 0xff) as u8);
}

// ---------------------------------------------------------------------------
// BPS1 (Beat Patch System v1)
// ---------------------------------------------------------------------------

/// `BPS1` action opcodes.
const BPS_SOURCE_READ: u64 = 0;
const BPS_TARGET_READ: u64 = 1;
const BPS_SOURCE_COPY: u64 = 2;
const BPS_TARGET_COPY: u64 = 3;

fn encode_varint(mut data: u64, out: &mut Vec<u8>) {
    loop {
        let x = (data & 0x7f) as u8;
        data >>= 7;
        if data == 0 {
            out.push(0x80 | x);
            break;
        }
        out.push(x);
        data -= 1;
    }
}

fn decode_varint(src: &[u8], pos: &mut usize) -> Result<u64, LoaderError> {
    let mut data = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *src.get(*pos).ok_or_else(|| {
            LoaderError::Delta("truncated BPS1 variable-length integer".to_string())
        })?;
        *pos += 1;
        let term = (byte & 0x80) != 0;
        let chunk = u64::from(byte & 0x7f);
        if shift >= 64 {
            return Err(LoaderError::Delta("BPS1 varint shift overflow".to_string()));
        }
        let shifted = chunk
            .checked_shl(shift)
            .ok_or_else(|| LoaderError::Delta("BPS1 varint overflow".to_string()))?;
        // Reject non-zero bits shifted off the top of `u64`.
        if (shifted >> shift) != chunk {
            return Err(LoaderError::Delta("BPS1 varint value overflow".to_string()));
        }
        data = data
            .checked_add(shifted)
            .ok_or_else(|| LoaderError::Delta("BPS1 varint addition overflow".to_string()))?;
        if term {
            return Ok(data);
        }
        shift += 7;
        if shift >= 64 {
            return Err(LoaderError::Delta(
                "BPS1 varint continuation overflow".to_string(),
            ));
        }
        data = data
            .checked_add(1u64 << shift)
            .ok_or_else(|| LoaderError::Delta("BPS1 varint bias overflow".to_string()))?;
    }
}

fn encode_signed_delta(delta: i128, out: &mut Vec<u8>) -> Result<(), LoaderError> {
    let encoded = if delta < 0 {
        let mag = u64::try_from(-delta)
            .map_err(|_err| LoaderError::Delta("BPS1 signed delta out of range".to_string()))?;
        mag.checked_shl(1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| LoaderError::Delta("BPS1 signed delta overflow".to_string()))?
    } else {
        let mag = u64::try_from(delta)
            .map_err(|_err| LoaderError::Delta("BPS1 signed delta out of range".to_string()))?;
        mag.checked_shl(1)
            .ok_or_else(|| LoaderError::Delta("BPS1 signed delta overflow".to_string()))?
    };
    encode_varint(encoded, out);
    Ok(())
}

fn apply_signed_delta(
    cursor: usize,
    raw: u64,
    limit: usize,
    label: &str,
) -> Result<usize, LoaderError> {
    let negative = (raw & 1) != 0;
    let mag = raw >> 1;
    let next = if negative {
        i128::try_from(cursor)
            .unwrap_or(0)
            .checked_sub(i128::from(mag))
    } else {
        i128::try_from(cursor)
            .unwrap_or(0)
            .checked_add(i128::from(mag))
    };
    let next = next.ok_or_else(|| LoaderError::Delta(format!("BPS1 {label} cursor overflow")))?;
    if next < 0 {
        return Err(LoaderError::Delta(format!(
            "BPS1 {label} cursor underflowed below 0"
        )));
    }
    let next_u = usize::try_from(next)
        .map_err(|_err| LoaderError::Delta(format!("BPS1 {label} cursor exceeds usize")))?;
    if next_u > limit {
        return Err(LoaderError::Delta(format!(
            "BPS1 {label} cursor {next_u} exceeds bound {limit}"
        )));
    }
    Ok(next_u)
}

fn emit_bps_command(action: u64, len: usize, out: &mut Vec<u8>) {
    let cmd = ((len as u64 - 1) << 2) | (action & 0x3);
    encode_varint(cmd, out);
}

fn flush_target_read(
    target: &[u8],
    pending_start: &mut Option<usize>,
    end: usize,
    out: &mut Vec<u8>,
) {
    if let Some(start) = pending_start.take()
        && end > start
    {
        emit_bps_command(BPS_TARGET_READ, end - start, out);
        out.extend_from_slice(&target[start..end]);
    }
}

/// Encode a `BPS1` delta patch transforming `source` into `target`, with optional UTF-8/byte
/// `metadata` embedded in the header.
///
/// Uses `SourceRead` for matching same-offset runs, `SourceCopy` via a deterministic 8-byte
/// `BTreeMap` index for relocated blocks, and `TargetRead` for literal spans.
pub fn encode_bps(source: &[u8], target: &[u8], metadata: &[u8]) -> Result<Vec<u8>, LoaderError> {
    if target.len() > MAX_BPS_OUTPUT {
        return Err(LoaderError::Delta(format!(
            "BPS1 target length {} exceeds limit {MAX_BPS_OUTPUT}",
            target.len()
        )));
    }
    if metadata.len() > MAX_BPS_METADATA {
        return Err(LoaderError::Delta(format!(
            "BPS1 metadata length {} exceeds limit {MAX_BPS_METADATA}",
            metadata.len()
        )));
    }

    let mut out = Vec::from(*BPS_MAGIC);
    encode_varint(source.len() as u64, &mut out);
    encode_varint(target.len() as u64, &mut out);
    encode_varint(metadata.len() as u64, &mut out);
    out.extend_from_slice(metadata);

    // Build a bounded deterministic 8-byte lookup index over `source` for `SourceCopy`.
    let mut index: BTreeMap<[u8; BPS_MIN_MATCH], Vec<usize>> = BTreeMap::new();
    if source.len() >= BPS_MIN_MATCH {
        let mut s = 0usize;
        while s + BPS_MIN_MATCH <= source.len() {
            let mut key = [0u8; BPS_MIN_MATCH];
            key.copy_from_slice(&source[s..s + BPS_MIN_MATCH]);
            let bucket = index.entry(key).or_default();
            if bucket.len() < BPS_MAX_CHAIN {
                bucket.push(s);
            }
            s += BPS_MIN_MATCH;
        }
    }

    let mut out_pos = 0usize;
    let mut src_rel_off = 0usize;
    let mut pending_lit: Option<usize> = None;

    while out_pos < target.len() {
        // Prefer `SourceRead` whenever bytes match at the same offset.
        if out_pos < source.len() && source[out_pos] == target[out_pos] {
            let mut len = 1usize;
            while out_pos + len < target.len()
                && out_pos + len < source.len()
                && source[out_pos + len] == target[out_pos + len]
            {
                len += 1;
            }
            // Only break a pending literal run if the match is at least 4 bytes.
            if pending_lit.is_none() || len >= 4 {
                flush_target_read(target, &mut pending_lit, out_pos, &mut out);
                emit_bps_command(BPS_SOURCE_READ, len, &mut out);
                out_pos += len;
                continue;
            }
        }

        // Check for a relocated `SourceCopy` match of at least `BPS_MIN_MATCH` bytes.
        if out_pos + BPS_MIN_MATCH <= target.len() && !index.is_empty() {
            let mut key = [0u8; BPS_MIN_MATCH];
            key.copy_from_slice(&target[out_pos..out_pos + BPS_MIN_MATCH]);
            if let Some(cands) = index.get(&key) {
                let mut best_src = 0usize;
                let mut best_len = 0usize;
                for &cand in cands {
                    let mut len = BPS_MIN_MATCH;
                    while cand + len < source.len()
                        && out_pos + len < target.len()
                        && source[cand + len] == target[out_pos + len]
                    {
                        len += 1;
                    }
                    if len > best_len {
                        best_len = len;
                        best_src = cand;
                    }
                }
                if best_len >= BPS_MIN_MATCH {
                    flush_target_read(target, &mut pending_lit, out_pos, &mut out);
                    emit_bps_command(BPS_SOURCE_COPY, best_len, &mut out);
                    let delta = (best_src as i128) - (src_rel_off as i128);
                    encode_signed_delta(delta, &mut out)?;
                    src_rel_off = best_src + best_len;
                    out_pos += best_len;
                    continue;
                }
            }
        }

        if pending_lit.is_none() {
            pending_lit = Some(out_pos);
        }
        out_pos += 1;
    }

    flush_target_read(target, &mut pending_lit, out_pos, &mut out);

    let src_crc = crc32(source);
    let dst_crc = crc32(target);
    out.extend_from_slice(&src_crc.to_le_bytes());
    out.extend_from_slice(&dst_crc.to_le_bytes());
    let patch_crc = crc32(&out);
    out.extend_from_slice(&patch_crc.to_le_bytes());
    Ok(out)
}

/// Apply and CRC32-verify a `BPS1` delta patch against `source`.
///
/// Enforces [`MAX_BPS_OUTPUT`] before allocating the output vector and rejects any patch, source,
/// or target CRC32 mismatch as well as out-of-bounds cursors or overflowing varints.
pub fn apply_bps(source: &[u8], patch: &[u8]) -> Result<Vec<u8>, LoaderError> {
    if patch.len() < BPS_MAGIC.len() + BPS_FOOTER_LEN || &patch[..4] != BPS_MAGIC {
        return Err(LoaderError::Delta(
            "invalid BPS1 patch: missing `BPS1` header or footer".to_string(),
        ));
    }

    let body_end = patch.len() - BPS_FOOTER_LEN;
    let expected_src_crc = u32::from_le_bytes([
        patch[body_end],
        patch[body_end + 1],
        patch[body_end + 2],
        patch[body_end + 3],
    ]);
    let expected_dst_crc = u32::from_le_bytes([
        patch[body_end + 4],
        patch[body_end + 5],
        patch[body_end + 6],
        patch[body_end + 7],
    ]);
    let expected_patch_crc = u32::from_le_bytes([
        patch[body_end + 8],
        patch[body_end + 9],
        patch[body_end + 10],
        patch[body_end + 11],
    ]);

    let actual_patch_crc = crc32(&patch[..patch.len() - 4]);
    if actual_patch_crc != expected_patch_crc {
        return Err(LoaderError::Delta(format!(
            "BPS1 patch CRC32 mismatch: expected {expected_patch_crc:#010x}, got {actual_patch_crc:#010x}"
        )));
    }

    let body = &patch[..body_end];
    let mut pos = BPS_MAGIC.len();
    let src_size = decode_varint(body, &mut pos)?;
    let dst_size = decode_varint(body, &mut pos)?;
    let meta_size = decode_varint(body, &mut pos)?;

    if dst_size > MAX_BPS_OUTPUT as u64 {
        return Err(LoaderError::Delta(format!(
            "BPS1 target size {dst_size} exceeds limit {MAX_BPS_OUTPUT}"
        )));
    }
    if meta_size > MAX_BPS_METADATA as u64 {
        return Err(LoaderError::Delta(format!(
            "BPS1 metadata size {meta_size} exceeds limit {MAX_BPS_METADATA}"
        )));
    }
    if src_size != source.len() as u64 {
        return Err(LoaderError::Delta(format!(
            "BPS1 source size mismatch: patch expects {src_size}, got {}",
            source.len()
        )));
    }
    let actual_src_crc = crc32(source);
    if actual_src_crc != expected_src_crc {
        return Err(LoaderError::Delta(format!(
            "BPS1 source CRC32 mismatch: expected {expected_src_crc:#010x}, got {actual_src_crc:#010x}"
        )));
    }

    let meta_len = usize::try_from(meta_size)
        .map_err(|_err| LoaderError::Delta("BPS1 metadata size exceeds usize".to_string()))?;
    pos = pos
        .checked_add(meta_len)
        .filter(|&end| end <= body.len())
        .ok_or_else(|| LoaderError::Delta("truncated BPS1 metadata section".to_string()))?;

    let target_len = usize::try_from(dst_size)
        .map_err(|_err| LoaderError::Delta("BPS1 target size exceeds usize".to_string()))?;
    // Cap initial pre-allocation to avoid OOM if a huge patch claims a large output that fails early.
    let mut out = Vec::with_capacity(target_len.min(1024 * 1024));
    let mut src_rel = 0usize;
    let mut dst_rel = 0usize;

    while pos < body.len() {
        let cmd = decode_varint(body, &mut pos)?;
        let action = cmd & 0x3;
        let len_u64 = (cmd >> 2)
            .checked_add(1)
            .ok_or_else(|| LoaderError::Delta("BPS1 command length overflow".to_string()))?;
        let len = usize::try_from(len_u64)
            .map_err(|_err| LoaderError::Delta("BPS1 command length exceeds usize".to_string()))?;
        let next_out = out
            .len()
            .checked_add(len)
            .ok_or_else(|| LoaderError::Delta("BPS1 output length overflow".to_string()))?;
        if next_out > target_len {
            return Err(LoaderError::Delta(format!(
                "BPS1 action overflows declared target size {target_len}"
            )));
        }

        match action {
            BPS_SOURCE_READ => {
                let start = out.len();
                let end = start + len;
                let slice = source.get(start..end).ok_or_else(|| {
                    LoaderError::Delta(format!(
                        "BPS1 SourceRead [{start:#x}, {end:#x}) exceeds source length {}",
                        source.len()
                    ))
                })?;
                out.extend_from_slice(slice);
            }
            BPS_TARGET_READ => {
                let end = pos.checked_add(len).ok_or_else(|| {
                    LoaderError::Delta("BPS1 TargetRead offset overflow".to_string())
                })?;
                let slice = body.get(pos..end).ok_or_else(|| {
                    LoaderError::Delta("truncated BPS1 TargetRead payload".to_string())
                })?;
                out.extend_from_slice(slice);
                pos = end;
            }
            BPS_SOURCE_COPY => {
                let delta = decode_varint(body, &mut pos)?;
                src_rel = apply_signed_delta(src_rel, delta, source.len(), "source")?;
                let end = src_rel.checked_add(len).ok_or_else(|| {
                    LoaderError::Delta("BPS1 SourceCopy end overflow".to_string())
                })?;
                let slice = source.get(src_rel..end).ok_or_else(|| {
                    LoaderError::Delta("BPS1 SourceCopy exceeds source buffer".to_string())
                })?;
                out.extend_from_slice(slice);
                src_rel = end;
            }
            BPS_TARGET_COPY => {
                let delta = decode_varint(body, &mut pos)?;
                dst_rel = apply_signed_delta(dst_rel, delta, out.len(), "target")?;
                for _ in 0..len {
                    if dst_rel >= out.len() {
                        return Err(LoaderError::Delta(
                            "BPS1 TargetCopy reads past current output cursor".to_string(),
                        ));
                    }
                    let byte = out[dst_rel];
                    out.push(byte);
                    dst_rel += 1;
                }
            }
            _ => unreachable!("masked to 2 bits"),
        }
    }

    if out.len() != target_len {
        return Err(LoaderError::Delta(format!(
            "BPS1 output length mismatch: expected {target_len}, produced {}",
            out.len()
        )));
    }
    let actual_dst_crc = crc32(&out);
    if actual_dst_crc != expected_dst_crc {
        return Err(LoaderError::Delta(format!(
            "BPS1 target CRC32 mismatch: expected {expected_dst_crc:#010x}, got {actual_dst_crc:#010x}"
        )));
    }
    Ok(out)
}
