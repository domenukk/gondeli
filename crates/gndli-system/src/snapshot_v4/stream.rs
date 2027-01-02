//! Single-pass streaming multi-GiB `MEMUSNP1` v4 file encoder and decoder (host targets only).
//!
//! Writes bounded `FRAME_SHARED_RAM_CHUNK` batches and optional `FRAME_EXT_STATE` attachments
//! directly through a `BufWriter` + incremental `blake3::Hasher` without buffering the full
//! snapshot in memory. On load, verifies the trailing 32-byte BLAKE3 digest and EOF strictly
//! before mutating [`Machine`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use gndli_emu::{PAGE_SIZE, PagePerm, SharedRamRestoreBuilder, SharedRamSnapshot};
use serde::Serialize;

use super::{
    ChipFrameV4, DecodedMachineParts, ExtStateFrameV4, FRAME_CHIP, FRAME_END, FRAME_EXT_STATE,
    FRAME_FABRIC_FW, FRAME_FIDELITY, FRAME_IOMMU, FRAME_MEM_PAGE, FRAME_PREFIX_LEN,
    FRAME_RUN_STATE, FRAME_SHARED_RAM, FRAME_SHARED_RAM_CHUNK, FRAME_SMMU, FRAME_TIME, HEADER_LEN,
    MAX_DECOMPRESSED_FRAME_BYTES, MAX_VALID_PFN, MEMUSNP_FLAG_DEFLATE, MEMUSNP_FLAG_QUIESCED,
    MEMUSNP_FLAG_STREAMING, MEMUSNP_MAGIC, MEMUSNP_VERSION, MemPageFrameV4, RunStateFrameV4,
    STREAM_SHARED_RAM_CHUNK_PAGES, SharedRamChunkFrameV4, SmmuFrameV4, SnapshotCompression,
    SnapshotLimits, SnapshotStreamStats, TRAILER_LEN, apply_machine_parts, capture_fabric_firewall,
    capture_iommus, capture_smmus, collect_chip_frame_and_pages, decode_exact, ensure_quiesced,
    prepare_quiesce, validate_chip_frame, validate_flags,
};
use crate::error::SysError;
use crate::fidelity::FidelityRecorder;
use crate::machine::Machine;
use crate::snapshot_io::{open_snapshot_readonly, write_snapshot_stream_atomic};
use crate::time::{ChipId, TimeDomainSnapshot};

const STREAM_IO_BUF_BYTES: usize = 256 * 1024;
const MAX_EXT_STATE_TAG_BYTES: usize = 256;

struct StreamWriter<'a, W: Write> {
    inner: BufWriter<&'a mut W>,
    hasher: blake3::Hasher,
    compression: SnapshotCompression,
    limits: SnapshotLimits,
    bytes_written: u64,
    frames_written: u32,
}

impl<'a, W: Write> StreamWriter<'a, W> {
    fn new(
        writer: &'a mut W,
        flags: u32,
        compression: SnapshotCompression,
        limits: SnapshotLimits,
    ) -> Result<Self, SysError> {
        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(MEMUSNP_MAGIC);
        hdr[8..12].copy_from_slice(&MEMUSNP_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&flags.to_le_bytes());
        let mut hasher = blake3::Hasher::new();
        hasher.update(&hdr);
        let mut inner = BufWriter::with_capacity(STREAM_IO_BUF_BYTES, writer);
        inner.write_all(&hdr)?;
        Ok(Self {
            inner,
            hasher,
            compression,
            limits,
            bytes_written: HEADER_LEN as u64,
            frames_written: 0,
        })
    }

    fn write_typed<T: Serialize>(&mut self, kind: u8, value: &T) -> Result<(), SysError> {
        let raw = postcard::to_allocvec(value).map_err(|e| SysError::Snapshot(e.to_string()))?;
        self.write_raw(kind, &raw)
    }

    fn write_raw(&mut self, kind: u8, raw_body: &[u8]) -> Result<(), SysError> {
        let encoded;
        let body: &[u8] = if kind == FRAME_END || self.compression == SnapshotCompression::None {
            raw_body
        } else {
            encoded = compress_frame(raw_body)?;
            &encoded
        };
        let len = u32::try_from(body.len())
            .map_err(|_| SysError::Snapshot("MEMUSNP1 streaming frame exceeds u32".to_string()))?;
        let next_frames = self
            .frames_written
            .checked_add(1)
            .filter(|&c| c <= self.limits.max_frame_count)
            .ok_or_else(|| {
                SysError::Snapshot(format!(
                    "MEMUSNP1 frame count exceeds limit {}",
                    self.limits.max_frame_count
                ))
            })?;
        let next_total = self
            .bytes_written
            .checked_add(FRAME_PREFIX_LEN as u64)
            .and_then(|v| v.checked_add(u64::from(len)))
            .and_then(|v| v.checked_add(TRAILER_LEN as u64))
            .ok_or_else(|| SysError::Snapshot("MEMUSNP1 streaming size overflow".to_string()))?;
        if next_total > self.limits.max_snapshot_bytes {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 snapshot exceeds limit {}",
                self.limits.max_snapshot_bytes
            )));
        }
        let mut prefix = [0u8; FRAME_PREFIX_LEN];
        prefix[0] = kind;
        prefix[1..5].copy_from_slice(&len.to_le_bytes());
        self.hasher.update(&prefix);
        self.hasher.update(body);
        self.inner.write_all(&prefix)?;
        self.inner.write_all(body)?;
        self.bytes_written = self
            .bytes_written
            .saturating_add(FRAME_PREFIX_LEN as u64)
            .saturating_add(u64::from(len));
        self.frames_written = next_frames;
        Ok(())
    }

    fn finish(mut self, shared_ram_chunks: u64) -> Result<SnapshotStreamStats, SysError> {
        self.write_raw(FRAME_END, &[])?;
        let digest = *self.hasher.finalize().as_bytes();
        self.inner.write_all(&digest)?;
        self.inner.flush()?;
        Ok(SnapshotStreamStats {
            bytes_written: self.bytes_written.saturating_add(TRAILER_LEN as u64),
            frames_written: self.frames_written,
            shared_ram_chunks,
            blake3_digest: digest,
        })
    }
}

#[cfg(feature = "snapshot-deflate")]
fn compress_frame(raw: &[u8]) -> Result<Vec<u8>, SysError> {
    use flate2::{Compression, write::DeflateEncoder};

    let mut enc = DeflateEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
    enc.write_all(raw)?;
    Ok(enc.finish()?)
}

#[cfg(not(feature = "snapshot-deflate"))]
fn compress_frame(_raw: &[u8]) -> Result<Vec<u8>, SysError> {
    let _guard = MAX_DECOMPRESSED_FRAME_BYTES;
    Err(SysError::Snapshot(
        "DEFLATE snapshots require building gndli-system with the `snapshot-deflate` feature"
            .to_string(),
    ))
}

#[cfg(feature = "snapshot-deflate")]
fn decompress_frame(encoded: &[u8]) -> Result<Vec<u8>, SysError> {
    use flate2::read::DeflateDecoder;

    let mut dec = DeflateDecoder::new(encoded).take(MAX_DECOMPRESSED_FRAME_BYTES as u64 + 1);
    let mut out = Vec::new();
    let _n = dec.read_to_end(&mut out)?;
    if out.len() > MAX_DECOMPRESSED_FRAME_BYTES {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 decompressed frame exceeds {MAX_DECOMPRESSED_FRAME_BYTES} bytes"
        )));
    }
    Ok(out)
}

#[cfg(not(feature = "snapshot-deflate"))]
fn decompress_frame(_encoded: &[u8]) -> Result<Vec<u8>, SysError> {
    Err(SysError::Snapshot(
        "cannot decode DEFLATE snapshot without the `snapshot-deflate` feature".to_string(),
    ))
}

/// Capture `machine` (plus optional tagged board-level `ext_state` blobs) as a crash-safe,
/// atomic, single-pass streaming `MEMUSNP1` v4 file at `path`.
// PUBLIC-SDK: re-exported by `gndli_system` for external board streaming snapshots.
pub fn save_machine_stream_file(
    machine: &mut Machine,
    path: &Path,
    ext_state: &BTreeMap<String, Vec<u8>>,
    compression: SnapshotCompression,
    limits: SnapshotLimits,
) -> Result<SnapshotStreamStats, SysError> {
    let flags = match compression {
        SnapshotCompression::None => MEMUSNP_FLAG_QUIESCED | MEMUSNP_FLAG_STREAMING,
        SnapshotCompression::Deflate => {
            #[cfg(feature = "snapshot-deflate")]
            {
                MEMUSNP_FLAG_QUIESCED | MEMUSNP_FLAG_STREAMING | MEMUSNP_FLAG_DEFLATE
            }
            #[cfg(not(feature = "snapshot-deflate"))]
            {
                return Err(SysError::Snapshot(
                    "DEFLATE snapshots require the `snapshot-deflate` feature".to_string(),
                ));
            }
        }
    };
    let ticket = prepare_quiesce(machine)?;
    ensure_quiesced(machine, &ticket, "2-phase quiesce check failed")?;

    let mut stats = SnapshotStreamStats::default();
    write_snapshot_stream_atomic(path, |file| {
        let mut sw = StreamWriter::new(file, flags, compression, limits)?;
        let time = machine.time().snapshot();
        sw.write_typed(FRAME_TIME, &time)?;
        sw.write_typed(FRAME_FIDELITY, machine.fidelity_recorder())?;
        for id in machine.chip_ids() {
            let mut chips = BTreeMap::new();
            let mut pages = Vec::new();
            collect_chip_frame_and_pages(machine, id, &mut chips, &mut pages)?;
            if let Some(frame) = chips.get(&id) {
                sw.write_typed(FRAME_CHIP, frame)?;
            }
            for page in &pages {
                sw.write_typed(FRAME_MEM_PAGE, page)?;
            }
        }
        for (name, data) in capture_smmus(machine)? {
            sw.write_typed(FRAME_SMMU, &SmmuFrameV4 { name, data })?;
        }
        for (name, data) in capture_iommus(machine)? {
            sw.write_typed(FRAME_IOMMU, &SmmuFrameV4 { name, data })?;
        }
        if let Some(fw) = capture_fabric_firewall(machine)? {
            sw.write_raw(FRAME_FABRIC_FW, &fw)?;
        }
        let shared_names: Vec<String> =
            machine.shared_rams_iter().map(|(n, _)| n.clone()).collect();
        let mut total_chunks = 0u64;
        for name in shared_names {
            if let Some(region) = machine.shared_ram(&name) {
                let snap = region.snapshot();
                let count = snap.for_each_chunk(STREAM_SHARED_RAM_CHUNK_PAGES, |chunk| {
                    sw.write_typed(
                        FRAME_SHARED_RAM_CHUNK,
                        &SharedRamChunkFrameV4 {
                            name: name.clone(),
                            chunk: chunk.clone(),
                        },
                    )
                })?;
                total_chunks = total_chunks.saturating_add(count);
            }
        }
        if machine.is_paused() || !machine.paused_chips_ref().is_empty() {
            sw.write_typed(
                FRAME_RUN_STATE,
                &RunStateFrameV4 {
                    paused: machine.is_paused(),
                    paused_chips: machine.paused_chips_ref().clone(),
                },
            )?;
        }
        for (tag, data) in ext_state {
            if tag.is_empty() || tag.len() > MAX_EXT_STATE_TAG_BYTES {
                return Err(SysError::Snapshot(format!(
                    "invalid MEMUSNP1 ext_state tag length {}",
                    tag.len()
                )));
            }
            sw.write_typed(
                FRAME_EXT_STATE,
                &ExtStateFrameV4 {
                    tag: tag.clone(),
                    data: data.clone(),
                },
            )?;
        }
        ensure_quiesced(machine, &ticket, "2-phase quiesce violated during capture")?;
        stats = sw.finish(total_chunks)?;
        Ok(())
    })?;
    Ok(stats)
}

#[derive(Default)]
struct ParsedStream {
    time: Option<TimeDomainSnapshot>,
    fidelity: Option<FidelityRecorder>,
    chips: BTreeMap<ChipId, ChipFrameV4>,
    total_ram_bytes: u64,
    pages: Vec<MemPageFrameV4>,
    smmus: BTreeMap<String, Vec<u8>>,
    iommus: BTreeMap<String, Vec<u8>>,
    fabric_firewall: Option<Vec<u8>>,
    shared_builders: BTreeMap<String, SharedRamRestoreBuilder>,
    shared_complete: BTreeMap<String, SharedRamSnapshot>,
    ext_state: BTreeMap<String, Vec<u8>>,
    run_state: RunStateFrameV4,
    saw_run_state: bool,
    saw_end: bool,
}

impl ParsedStream {
    fn ingest(&mut self, kind: u8, body: &[u8], limits: SnapshotLimits) -> Result<(), SysError> {
        if self.saw_end {
            return Err(SysError::Snapshot(
                "MEMUSNP1 trailing frame after FRAME_END".to_string(),
            ));
        }
        match kind {
            FRAME_TIME => {
                if self.time.is_some() {
                    return Err(SysError::Snapshot("duplicate time frame".to_string()));
                }
                self.time = Some(decode_exact(body, "time")?);
            }
            FRAME_FIDELITY => {
                if self.fidelity.is_some() {
                    return Err(SysError::Snapshot("duplicate fidelity frame".to_string()));
                }
                self.fidelity = Some(decode_exact(body, "fidelity")?);
            }
            FRAME_CHIP => {
                let chip: ChipFrameV4 = decode_exact(body, "chip")?;
                let chip_ram = validate_chip_frame(&chip, limits.max_total_ram_bytes)?;
                self.total_ram_bytes = self
                    .total_ram_bytes
                    .checked_add(chip_ram)
                    .filter(|&t| t <= limits.max_total_ram_bytes)
                    .ok_or_else(|| {
                        SysError::Snapshot(format!(
                            "cumulative ram_ranges exceed limit {}",
                            limits.max_total_ram_bytes
                        ))
                    })?;
                if self.chips.insert(chip.chip_id, chip).is_some() {
                    return Err(SysError::Snapshot("duplicate chip frame".to_string()));
                }
            }
            FRAME_MEM_PAGE => {
                let page: MemPageFrameV4 = decode_exact(body, "mem_page")?;
                if page.data.len() != PAGE_SIZE || page.pfn >= MAX_VALID_PFN {
                    return Err(SysError::Snapshot(format!(
                        "mem_page frame invalid (len={}, pfn={:#x})",
                        page.data.len(),
                        page.pfn
                    )));
                }
                self.pages.push(page);
            }
            FRAME_SMMU => {
                let frame: SmmuFrameV4 = decode_exact(body, "smmu")?;
                if self.smmus.insert(frame.name, frame.data).is_some() {
                    return Err(SysError::Snapshot("duplicate SMMU frame".to_string()));
                }
            }
            FRAME_IOMMU => {
                let frame: SmmuFrameV4 = decode_exact(body, "iommu")?;
                if self.iommus.insert(frame.name, frame.data).is_some() {
                    return Err(SysError::Snapshot("duplicate IOMMU frame".to_string()));
                }
            }
            FRAME_FABRIC_FW => {
                if self.fabric_firewall.is_some() {
                    return Err(SysError::Snapshot(
                        "duplicate fabric_firewall frame".to_string(),
                    ));
                }
                self.fabric_firewall = Some(body.to_vec());
            }
            FRAME_SHARED_RAM => {
                let frame: SmmuFrameV4 = decode_exact(body, "shared_ram")?;
                if self.shared_builders.contains_key(&frame.name)
                    || self.shared_complete.contains_key(&frame.name)
                {
                    return Err(SysError::Snapshot("duplicate shared_ram frame".to_string()));
                }
                let snap = SharedRamSnapshot::from_bytes(&frame.data)?;
                let _prev = self.shared_complete.insert(frame.name, snap);
            }
            FRAME_SHARED_RAM_CHUNK => {
                let frame: SharedRamChunkFrameV4 = decode_exact(body, "shared_ram_chunk")?;
                if self.shared_complete.contains_key(&frame.name) {
                    return Err(SysError::Snapshot(
                        "mixed legacy and chunked shared_ram frames".to_string(),
                    ));
                }
                let def_perm = PagePerm::from_bits_retain(frame.chunk.default_perm);
                let builder = self
                    .shared_builders
                    .entry(frame.name)
                    .or_insert_with(|| SharedRamRestoreBuilder::new(frame.chunk.size, def_perm));
                builder.push_chunk(frame.chunk)?;
            }
            FRAME_RUN_STATE => {
                if self.saw_run_state {
                    return Err(SysError::Snapshot("duplicate run_state frame".to_string()));
                }
                self.run_state = decode_exact(body, "run_state")?;
                self.saw_run_state = true;
            }
            FRAME_EXT_STATE => {
                let frame: ExtStateFrameV4 = decode_exact(body, "ext_state")?;
                if frame.tag.is_empty() || frame.tag.len() > MAX_EXT_STATE_TAG_BYTES {
                    return Err(SysError::Snapshot("invalid ext_state tag".to_string()));
                }
                if self.ext_state.insert(frame.tag, frame.data).is_some() {
                    return Err(SysError::Snapshot("duplicate ext_state frame".to_string()));
                }
            }
            FRAME_END => {
                if !body.is_empty() {
                    return Err(SysError::Snapshot(
                        "FRAME_END must have empty body".to_string(),
                    ));
                }
                self.saw_end = true;
            }
            other => {
                return Err(SysError::Snapshot(format!(
                    "unknown MEMUSNP1 frame kind {other}"
                )));
            }
        }
        Ok(())
    }
}

/// Read, BLAKE3-verify, and apply a `MEMUSNP1` v4 snapshot file (streaming or legacy) to
/// `machine` using explicit [`SnapshotLimits`].
///
/// `on_pre_apply` executes **after** the entire file's BLAKE3 checksum passes and **before**
/// mutating chips, allowing board wrappers to pre-attach matching translators (for example on
/// secondary SMP cores) from the verified [`ChipFrameV4`] map. Returns the verified
/// `FRAME_EXT_STATE` attachments keyed by tag.
// PUBLIC-SDK: re-exported by `gndli_system` for external board streaming snapshots.
pub fn load_machine_stream_file<F>(
    machine: &mut Machine,
    path: &Path,
    limits: SnapshotLimits,
    mut on_pre_apply: F,
) -> Result<BTreeMap<String, Vec<u8>>, SysError>
where
    F: FnMut(
        &mut Machine,
        &BTreeMap<ChipId, ChipFrameV4>,
        &BTreeMap<String, Vec<u8>>,
    ) -> Result<(), SysError>,
{
    let file = open_snapshot_readonly(path)?;
    let meta = file.metadata()?;
    if meta.len() > limits.max_snapshot_bytes {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 file length {} exceeds limit {}",
            meta.len(),
            limits.max_snapshot_bytes
        )));
    }
    let mut reader = BufReader::with_capacity(STREAM_IO_BUF_BYTES, file);
    let mut hdr = [0u8; HEADER_LEN];
    reader.read_exact(&mut hdr)?;
    if &hdr[0..8] != MEMUSNP_MAGIC {
        return Err(SysError::Snapshot("invalid MEMUSNP1 magic".to_string()));
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != MEMUSNP_VERSION {
        return Err(SysError::Snapshot(format!(
            "unsupported MEMUSNP1 version {version} (expected {MEMUSNP_VERSION})"
        )));
    }
    let flags = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    validate_flags(flags, true)?;
    let is_streaming = (flags & MEMUSNP_FLAG_STREAMING) != 0;
    let is_deflate = (flags & MEMUSNP_FLAG_DEFLATE) != 0;
    let hdr_frames = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let hdr_payload_len = u64::from_le_bytes([
        hdr[20], hdr[21], hdr[22], hdr[23], hdr[24], hdr[25], hdr[26], hdr[27],
    ]);
    if is_streaming && (hdr_frames != 0 || hdr_payload_len != 0) {
        return Err(SysError::Snapshot(
            "MEMUSNP1 streaming header must leave frame_count and payload_len zero".to_string(),
        ));
    }
    if !is_streaming && hdr_frames > limits.max_frame_count {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 frame count {hdr_frames} exceeds limit {}",
            limits.max_frame_count
        )));
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr);
    let mut parsed = ParsedStream::default();
    let mut payload_read = 0u64;
    let mut frames_read = 0u32;
    let mut raw_buf = Vec::new();
    let max_frame_wire = if is_streaming || is_deflate {
        MAX_DECOMPRESSED_FRAME_BYTES
    } else {
        usize::try_from(limits.max_snapshot_bytes).unwrap_or(usize::MAX)
    };

    loop {
        if !is_streaming && frames_read == hdr_frames {
            break;
        }
        if frames_read >= limits.max_frame_count {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 frame count exceeds limit {}",
                limits.max_frame_count
            )));
        }
        let mut prefix = [0u8; FRAME_PREFIX_LEN];
        reader.read_exact(&mut prefix)?;
        let kind = prefix[0];
        let body_len = u32::from_le_bytes([prefix[1], prefix[2], prefix[3], prefix[4]]);
        let body_usize = body_len as usize;
        if body_usize > max_frame_wire {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 frame {frames_read} length {body_len} exceeds limit {max_frame_wire}"
            )));
        }
        let next_payload = payload_read
            .checked_add(FRAME_PREFIX_LEN as u64)
            .and_then(|v| v.checked_add(u64::from(body_len)))
            .ok_or_else(|| SysError::Snapshot("MEMUSNP1 payload length overflow".to_string()))?;
        let next_total = (HEADER_LEN as u64)
            .checked_add(next_payload)
            .and_then(|v| v.checked_add(TRAILER_LEN as u64))
            .ok_or_else(|| SysError::Snapshot("MEMUSNP1 total length overflow".to_string()))?;
        if next_total > limits.max_snapshot_bytes {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 stream exceeds limit {}",
                limits.max_snapshot_bytes
            )));
        }
        raw_buf.resize(body_usize, 0);
        reader.read_exact(&mut raw_buf)?;
        hasher.update(&prefix);
        hasher.update(&raw_buf);
        payload_read = next_payload;
        frames_read = frames_read.saturating_add(1);

        let decoded_buf;
        let body: &[u8] = if kind == FRAME_END || !is_deflate {
            &raw_buf
        } else {
            decoded_buf = decompress_frame(&raw_buf)?;
            &decoded_buf
        };
        parsed.ingest(kind, body, limits)?;
        if is_streaming && parsed.saw_end {
            break;
        }
    }

    if !is_streaming && payload_read != hdr_payload_len {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 payload length mismatch: expected {hdr_payload_len}, read {payload_read}"
        )));
    }
    if !parsed.saw_end {
        return Err(SysError::Snapshot(
            "MEMUSNP1 missing terminating FRAME_END".to_string(),
        ));
    }
    let mut trailer = [0u8; TRAILER_LEN];
    reader.read_exact(&mut trailer)?;
    let mut trailing_probe = [0u8; 1];
    if reader.read(&mut trailing_probe)? != 0 {
        return Err(SysError::Snapshot(
            "MEMUSNP1 contains unexpected trailing bytes after BLAKE3 trailer".to_string(),
        ));
    }
    if hasher.finalize() != blake3::Hash::from_bytes(trailer) {
        return Err(SysError::Snapshot(
            "MEMUSNP1 BLAKE3 checksum mismatch".to_string(),
        ));
    }

    let time = parsed
        .time
        .ok_or_else(|| SysError::Snapshot("MEMUSNP1 missing time frame".to_string()))?;
    let fidelity = parsed
        .fidelity
        .ok_or_else(|| SysError::Snapshot("MEMUSNP1 missing fidelity frame".to_string()))?;
    let mut decoded_shared = parsed.shared_complete;
    for (name, builder) in parsed.shared_builders {
        let _prev = decoded_shared.insert(name, builder.finish());
    }

    on_pre_apply(machine, &parsed.chips, &parsed.ext_state)?;
    apply_machine_parts(
        machine,
        &DecodedMachineParts {
            flags,
            time: &time,
            fidelity: &fidelity,
            chips: &parsed.chips,
            pages: &parsed.pages,
            smmus: &parsed.smmus,
            iommus: &parsed.iommus,
            fabric_firewall: parsed.fabric_firewall.as_deref(),
            decoded_shared: &decoded_shared,
            paused: parsed.run_state.paused,
            paused_chips: &parsed.run_state.paused_chips,
        },
        limits,
        true,
    )?;
    Ok(parsed.ext_state)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use gndli_emu::{PAGE_SIZE, SharedRamRegion};

    use super::{load_machine_stream_file, save_machine_stream_file};
    use crate::machine::Machine;
    use crate::snapshot_v4::{SnapshotCompression, SnapshotLimits, SnapshotV4};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_snap_path(label: &str) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "gndli-stream-snap-{}-{n}-{label}.snap",
            std::process::id()
        ))
    }

    fn machine_with_ram(size: u64) -> (Machine, SharedRamRegion) {
        let mut m = Machine::new();
        let ram = SharedRamRegion::new(size);
        m.add_shared_ram("dram", ram.clone()).expect("add ram");
        (m, ram)
    }

    #[test]
    fn streaming_multi_chunk_roundtrip_and_corruption_guards() {
        let (mut src, src_ram) = machine_with_ram(4 * 1024 * 1024);
        for pfn in [0u64, 1, 511, 512, 600] {
            let mut page = [0u8; PAGE_SIZE];
            page[0..8].copy_from_slice(&(pfn ^ 0xdead_beef).to_le_bytes());
            src_ram
                .write_bytes_raw(pfn * PAGE_SIZE as u64, &page)
                .expect("write page");
        }
        let expected_digest = src_ram.content_digest();
        let mut ext = BTreeMap::new();
        assert!(
            ext.insert("board-v1".to_string(), vec![1, 2, 3, 4, 5])
                .is_none()
        );

        let path = temp_snap_path("raw");
        let stats = save_machine_stream_file(
            &mut src,
            &path,
            &ext,
            SnapshotCompression::None,
            SnapshotLimits::default(),
        )
        .expect("save raw");
        assert!(stats.shared_ram_chunks >= 1);

        let (mut dst, dst_ram) = machine_with_ram(4 * 1024 * 1024);
        let got_ext =
            load_machine_stream_file(&mut dst, &path, SnapshotLimits::default(), |_, _, _| Ok(()))
                .expect("load raw");
        assert_eq!(got_ext, ext);
        assert_eq!(dst_ram.content_digest(), expected_digest);

        // Corrupt trailing digest: must fail without mutating or poisoning dst.
        dst_ram.write_bytes_raw(0, &[0x99; 8]).expect("mutate");
        let mutated_digest = dst_ram.content_digest();
        let mut raw = fs::read(&path).expect("read");
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&path, &raw).expect("write corrupt");
        assert!(
            load_machine_stream_file(&mut dst, &path, SnapshotLimits::default(), |_, _, _| Ok(()))
                .is_err()
        );
        assert_eq!(dst_ram.content_digest(), mutated_digest);
        assert!(dst.poison_reason().is_none());

        // Restore valid trailer then append a trailing byte: must fail.
        raw[last] ^= 0x01;
        fs::write(&path, &raw).expect("restore");
        let mut f = OpenOptions::new().append(true).open(&path).expect("append");
        f.write_all(&[0xaa]).expect("write extra");
        drop(f);
        assert!(
            load_machine_stream_file(&mut dst, &path, SnapshotLimits::default(), |_, _, _| Ok(()))
                .is_err()
        );
        fs::remove_file(&path).expect("remove temp snapshot");
    }

    #[test]
    fn streaming_loader_reads_legacy_v4_file() {
        let (mut src, src_ram) = machine_with_ram(1024 * 1024);
        src_ram.write_bytes_raw(4096, &[0x42; 64]).expect("write");
        let path = temp_snap_path("legacy");
        SnapshotV4::capture(&mut src)
            .expect("capture")
            .save_file(&path)
            .expect("save legacy");
        let (mut dst, dst_ram) = machine_with_ram(1024 * 1024);
        let ext =
            load_machine_stream_file(&mut dst, &path, SnapshotLimits::default(), |_, _, _| Ok(()))
                .expect("load legacy");
        assert!(ext.is_empty());
        assert_eq!(dst_ram.content_digest(), src_ram.content_digest());
        fs::remove_file(&path).expect("remove temp snapshot");
    }

    #[cfg(feature = "snapshot-deflate")]
    #[test]
    fn streaming_deflate_roundtrip_multi_chunk() {
        let (mut src, src_ram) = machine_with_ram(4 * 1024 * 1024);
        let pattern = [0x5au8; PAGE_SIZE];
        for pfn in 0..600u64 {
            src_ram
                .write_bytes_raw(pfn * PAGE_SIZE as u64, &pattern)
                .expect("write");
        }
        let path = temp_snap_path("deflate");
        let stats = save_machine_stream_file(
            &mut src,
            &path,
            &BTreeMap::new(),
            SnapshotCompression::Deflate,
            SnapshotLimits::default(),
        )
        .expect("save deflate");
        assert!(stats.shared_ram_chunks >= 2);
        assert!(
            stats.bytes_written < 200_000,
            "expected strong deflate compression"
        );

        let (mut dst, dst_ram) = machine_with_ram(4 * 1024 * 1024);
        let _ext =
            load_machine_stream_file(&mut dst, &path, SnapshotLimits::default(), |_, _, _| Ok(()))
                .expect("load deflate");
        assert_eq!(dst_ram.content_digest(), src_ram.content_digest());
        fs::remove_file(&path).expect("remove temp snapshot");
    }
}
