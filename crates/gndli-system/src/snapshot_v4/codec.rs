//! In-memory byte-slice encoder and decoder for `MEMUSNP1` v4 snapshots (`<= 512 MiB`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_emu::PAGE_SIZE;
use serde::Serialize;

use super::{
    ChipFrameV4, FRAME_CHIP, FRAME_END, FRAME_FABRIC_FW, FRAME_FIDELITY, FRAME_IOMMU,
    FRAME_MEM_PAGE, FRAME_PREFIX_LEN, FRAME_RUN_STATE, FRAME_SHARED_RAM, FRAME_SMMU, FRAME_TIME,
    HEADER_LEN, MAX_FRAME_COUNT, MAX_SNAPSHOT_BYTES, MAX_TOTAL_RAM_BYTES, MAX_VALID_PFN,
    MEMUSNP_MAGIC, MEMUSNP_VERSION, MemPageFrameV4, RunStateFrameV4, SmmuFrameV4, SnapshotV4,
    TRAILER_LEN, decode_exact, validate_chip_frame, validate_flags,
};
use crate::error::SysError;
use crate::fidelity::FidelityRecorder;
use crate::time::TimeDomainSnapshot;

impl SnapshotV4 {
    /// Encode into a framed, BLAKE3-checksummed `MEMUSNP1` v4 byte stream.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SysError> {
        let mut payload = Vec::new();
        let mut frame_count = 0u32;

        push_frame(&mut payload, &mut frame_count, FRAME_TIME, &self.time)?;
        push_frame(
            &mut payload,
            &mut frame_count,
            FRAME_FIDELITY,
            &self.fidelity,
        )?;
        for frame in self.chips.values() {
            push_frame(&mut payload, &mut frame_count, FRAME_CHIP, frame)?;
        }
        for page in &self.pages {
            push_frame(&mut payload, &mut frame_count, FRAME_MEM_PAGE, page)?;
        }
        for (name, data) in &self.smmus {
            let smmu = SmmuFrameV4 {
                name: name.clone(),
                data: data.clone(),
            };
            push_frame(&mut payload, &mut frame_count, FRAME_SMMU, &smmu)?;
        }
        for (name, data) in &self.iommus {
            let frame = SmmuFrameV4 {
                name: name.clone(),
                data: data.clone(),
            };
            push_frame(&mut payload, &mut frame_count, FRAME_IOMMU, &frame)?;
        }
        if let Some(ref fw) = self.fabric_firewall {
            push_raw_frame(&mut payload, &mut frame_count, FRAME_FABRIC_FW, fw)?;
        }
        for (name, data) in &self.shared_rams {
            let frame = SmmuFrameV4 {
                name: name.clone(),
                data: data.clone(),
            };
            push_frame(&mut payload, &mut frame_count, FRAME_SHARED_RAM, &frame)?;
        }
        if self.paused || !self.paused_chips.is_empty() {
            let rs = RunStateFrameV4 {
                paused: self.paused,
                paused_chips: self.paused_chips.clone(),
            };
            push_frame(&mut payload, &mut frame_count, FRAME_RUN_STATE, &rs)?;
        }
        push_raw_frame(&mut payload, &mut frame_count, FRAME_END, &[])?;

        let total = HEADER_LEN
            .checked_add(payload.len())
            .and_then(|v| v.checked_add(TRAILER_LEN))
            .ok_or_else(|| SysError::Snapshot("MEMUSNP1 size overflow".to_string()))?;
        if total > MAX_SNAPSHOT_BYTES {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 snapshot size {total} exceeds limit {MAX_SNAPSHOT_BYTES}"
            )));
        }

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(MEMUSNP_MAGIC);
        out.extend_from_slice(&MEMUSNP_VERSION.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&frame_count.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        let digest = blake3::hash(&out);
        out.extend_from_slice(digest.as_bytes());
        Ok(out)
    }

    /// Decode and validate a `MEMUSNP1` v4 byte stream, verifying magic, version, size bounds,
    /// BLAKE3 checksum, frame counts, and absence of trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SysError> {
        if bytes.len() > MAX_SNAPSHOT_BYTES {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 snapshot exceeds {MAX_SNAPSHOT_BYTES} bytes"
            )));
        }
        if bytes.len() < HEADER_LEN + TRAILER_LEN {
            return Err(SysError::Snapshot(
                "MEMUSNP1 snapshot truncated below header+trailer".to_string(),
            ));
        }
        if &bytes[0..8] != MEMUSNP_MAGIC {
            return Err(SysError::Snapshot("invalid MEMUSNP1 magic".to_string()));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != MEMUSNP_VERSION {
            return Err(SysError::Snapshot(format!(
                "unsupported MEMUSNP1 version {version} (expected {MEMUSNP_VERSION})"
            )));
        }
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        validate_flags(flags, false)?;
        let frame_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        if frame_count > MAX_FRAME_COUNT {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 frame count {frame_count} exceeds cap {MAX_FRAME_COUNT}"
            )));
        }
        let payload_len_u64 = u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]);
        let payload_len = usize::try_from(payload_len_u64)
            .map_err(|_| SysError::Snapshot("MEMUSNP1 payload_len overflow".to_string()))?;
        let expected_total = HEADER_LEN
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(TRAILER_LEN))
            .ok_or_else(|| SysError::Snapshot("MEMUSNP1 total length overflow".to_string()))?;
        if expected_total != bytes.len() {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 length mismatch: header implies {expected_total}, got {}",
                bytes.len()
            )));
        }
        let body_end = HEADER_LEN + payload_len;
        let tag_arr: [u8; 32] = bytes[body_end..]
            .try_into()
            .map_err(|_| SysError::Snapshot("MEMUSNP1 trailer length mismatch".to_string()))?;
        if blake3::hash(&bytes[..body_end]) != blake3::Hash::from_bytes(tag_arr) {
            return Err(SysError::Snapshot(
                "MEMUSNP1 BLAKE3 checksum mismatch".to_string(),
            ));
        }
        decode_payload(flags, frame_count, &bytes[HEADER_LEN..body_end])
    }
}

fn decode_payload(flags: u32, frame_count: u32, payload: &[u8]) -> Result<SnapshotV4, SysError> {
    let mut cursor = 0usize;
    let mut time: Option<TimeDomainSnapshot> = None;
    let mut fidelity: Option<FidelityRecorder> = None;
    let mut chips = BTreeMap::new();
    let mut total_ram_bytes = 0u64;
    let mut pages = Vec::new();
    let mut smmus = BTreeMap::new();
    let mut iommus = BTreeMap::new();
    let mut fabric_firewall: Option<Vec<u8>> = None;
    let mut shared_rams = BTreeMap::new();
    let mut run_state = RunStateFrameV4::default();
    let mut saw_run_state = false;
    let mut saw_end = false;

    for idx in 0..frame_count {
        if cursor + FRAME_PREFIX_LEN > payload.len() {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 frame {idx} prefix truncated"
            )));
        }
        let kind = payload[cursor];
        let len = u32::from_le_bytes([
            payload[cursor + 1],
            payload[cursor + 2],
            payload[cursor + 3],
            payload[cursor + 4],
        ]) as usize;
        cursor += FRAME_PREFIX_LEN;
        let frame_end = cursor
            .checked_add(len)
            .filter(|&e| e <= payload.len())
            .ok_or_else(|| SysError::Snapshot(format!("MEMUSNP1 frame {idx} body truncated")))?;
        let fbody = &payload[cursor..frame_end];
        cursor = frame_end;

        if saw_end {
            return Err(SysError::Snapshot(
                "MEMUSNP1 trailing frame after FRAME_END".to_string(),
            ));
        }
        match kind {
            FRAME_TIME => {
                if time.is_some() {
                    return Err(SysError::Snapshot("duplicate time frame".to_string()));
                }
                time = Some(decode_exact(fbody, "time")?);
            }
            FRAME_FIDELITY => {
                if fidelity.is_some() {
                    return Err(SysError::Snapshot("duplicate fidelity frame".to_string()));
                }
                fidelity = Some(decode_exact(fbody, "fidelity")?);
            }
            FRAME_CHIP => {
                let chip: ChipFrameV4 = decode_exact(fbody, "chip")?;
                let chip_ram = validate_chip_frame(&chip, MAX_TOTAL_RAM_BYTES)?;
                total_ram_bytes = total_ram_bytes
                    .checked_add(chip_ram)
                    .filter(|&t| t <= MAX_TOTAL_RAM_BYTES)
                    .ok_or_else(|| {
                        SysError::Snapshot(format!(
                            "cumulative ram_ranges exceed limit {MAX_TOTAL_RAM_BYTES}"
                        ))
                    })?;
                if chips.insert(chip.chip_id, chip).is_some() {
                    return Err(SysError::Snapshot("duplicate chip frame".to_string()));
                }
            }
            FRAME_MEM_PAGE => {
                let page: MemPageFrameV4 = decode_exact(fbody, "mem_page")?;
                if page.data.len() != PAGE_SIZE || page.pfn >= MAX_VALID_PFN {
                    return Err(SysError::Snapshot(format!(
                        "mem_page frame invalid (len={}, pfn={:#x})",
                        page.data.len(),
                        page.pfn
                    )));
                }
                pages.push(page);
            }
            FRAME_SMMU => {
                let smmu: SmmuFrameV4 = decode_exact(fbody, "smmu")?;
                if smmus.insert(smmu.name, smmu.data).is_some() {
                    return Err(SysError::Snapshot("duplicate SMMU frame".to_string()));
                }
            }
            FRAME_IOMMU => {
                let frame: SmmuFrameV4 = decode_exact(fbody, "iommu")?;
                if iommus.insert(frame.name, frame.data).is_some() {
                    return Err(SysError::Snapshot("duplicate IOMMU frame".to_string()));
                }
            }
            FRAME_FABRIC_FW => {
                if fabric_firewall.is_some() {
                    return Err(SysError::Snapshot(
                        "duplicate fabric_firewall frame".to_string(),
                    ));
                }
                fabric_firewall = Some(fbody.to_vec());
            }
            FRAME_SHARED_RAM => {
                let frame: SmmuFrameV4 = decode_exact(fbody, "shared_ram")?;
                if shared_rams.insert(frame.name, frame.data).is_some() {
                    return Err(SysError::Snapshot("duplicate shared_ram frame".to_string()));
                }
            }
            FRAME_RUN_STATE => {
                if saw_run_state {
                    return Err(SysError::Snapshot("duplicate run_state frame".to_string()));
                }
                run_state = decode_exact(fbody, "run_state")?;
                saw_run_state = true;
            }
            FRAME_END => {
                if !fbody.is_empty() {
                    return Err(SysError::Snapshot(
                        "FRAME_END must have empty body".to_string(),
                    ));
                }
                saw_end = true;
            }
            other => {
                return Err(SysError::Snapshot(format!(
                    "unknown MEMUSNP1 frame kind {other}"
                )));
            }
        }
    }
    if cursor != payload.len() {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 has {} unconsumed trailing byte(s)",
            payload.len() - cursor
        )));
    }
    if !saw_end {
        return Err(SysError::Snapshot(
            "MEMUSNP1 missing terminating FRAME_END".to_string(),
        ));
    }
    let time = time.ok_or_else(|| SysError::Snapshot("MEMUSNP1 missing time frame".into()))?;
    let fidelity =
        fidelity.ok_or_else(|| SysError::Snapshot("MEMUSNP1 missing fidelity frame".into()))?;

    Ok(SnapshotV4 {
        flags,
        time,
        fidelity,
        chips,
        pages,
        smmus,
        iommus,
        fabric_firewall,
        shared_rams,
        paused: run_state.paused,
        paused_chips: run_state.paused_chips,
    })
}

fn push_frame<T: Serialize>(
    out: &mut Vec<u8>,
    frame_count: &mut u32,
    kind: u8,
    value: &T,
) -> Result<(), SysError> {
    let body = postcard::to_allocvec(value).map_err(|e| SysError::Snapshot(e.to_string()))?;
    push_raw_frame(out, frame_count, kind, &body)
}

fn push_raw_frame(
    out: &mut Vec<u8>,
    frame_count: &mut u32,
    kind: u8,
    body: &[u8],
) -> Result<(), SysError> {
    let len = u32::try_from(body.len())
        .map_err(|_| SysError::Snapshot("MEMUSNP1 frame exceeds u32 length".to_string()))?;
    let next_count = frame_count
        .checked_add(1)
        .filter(|&c| c <= MAX_FRAME_COUNT)
        .ok_or_else(|| SysError::Snapshot("MEMUSNP1 frame count overflow".to_string()))?;
    let next_len = out
        .len()
        .checked_add(FRAME_PREFIX_LEN)
        .and_then(|v| v.checked_add(body.len()))
        .ok_or_else(|| SysError::Snapshot("MEMUSNP1 payload overflow".to_string()))?;
    if HEADER_LEN + next_len + TRAILER_LEN > MAX_SNAPSHOT_BYTES {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 snapshot exceeds limit {MAX_SNAPSHOT_BYTES}"
        )));
    }
    out.push(kind);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(body);
    *frame_count = next_count;
    Ok(())
}
