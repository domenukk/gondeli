// SPDX-License-Identifier: MIT OR Apache-2.0
//! BLAKE3-authenticated `GNDLSNP1` emulator snapshot save, validation, and atomic load.

#![forbid(unsafe_code)]

use std::path::Path;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind};
use gndli_emu::{CpuState, Emulator, PagePerm, ShadowCallStack};
use gndli_sleigh::IsaInfo;
use serde::{Deserialize, Serialize};

use crate::config::{FuzzError, read_regular_file_bounded, write_file_atomic_no_symlink};

pub(crate) const SNAPSHOT_MAGIC: &[u8; 8] = b"GNDLSNP1";
pub(crate) const SNAPSHOT_VERSION: u32 = 1;
const SNAPSHOT_TAG_LEN: usize = 32;
const MAX_SNAPSHOT_BYTES: u64 = 128 * 1024 * 1024;
const MAX_SNAPSHOT_REGIONS: usize = 65_536;

#[derive(Serialize, Deserialize)]
pub(crate) struct SnapshotRegion {
    pub(crate) space: u16,
    pub(crate) addr: u64,
    pub(crate) perm_bits: u8,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct SnapshotPayload {
    pub(crate) cpu: CpuState,
    pub(crate) shadow_stack: ShadowCallStack,
    pub(crate) regions: Vec<SnapshotRegion>,
}

/// Save a BLAKE3-authenticated `GNDLSNP1` emulator snapshot covering `regions`.
pub fn save_emu_snapshot(
    path: &Path,
    emu: &mut Emulator,
    regions: &[(AddressSpaceId, u64, usize, PagePerm)],
) -> Result<(), FuzzError> {
    let mut saved = Vec::with_capacity(regions.len());
    for &(space, addr, len, perm) in regions {
        let mut buf = vec![0u8; len];
        emu.mmu_mut()
            .read_bytes(Address::new(space, addr), &mut buf)
            .map_err(|f| FuzzError::Snapshot(format!("read snapshot region {addr:#x}: {f}")))?;
        saved.push(SnapshotRegion {
            space: space.0,
            addr,
            perm_bits: perm.bits(),
            bytes: buf,
        });
    }
    let payload = SnapshotPayload {
        cpu: emu.cpu().clone(),
        shadow_stack: emu.shadow_stack().clone(),
        regions: saved,
    };
    let body = postcard::to_allocvec(&payload)
        .map_err(|e| FuzzError::Snapshot(format!("encode snapshot: {e}")))?;
    let mut out = Vec::with_capacity(SNAPSHOT_MAGIC.len() + 4 + body.len() + SNAPSHOT_TAG_LEN);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    out.extend_from_slice(&body);
    let tag = blake3::hash(&out);
    out.extend_from_slice(tag.as_bytes());
    write_file_atomic_no_symlink(path, &out, "snapshot")
}

struct ValidatedRegion {
    base: Address,
    perm: PagePerm,
    bytes: Vec<u8>,
}

struct ValidatedSnapshot {
    cpu: CpuState,
    shadow_stack: ShadowCallStack,
    regions: Vec<ValidatedRegion>,
}

fn validate_snapshot_payload(
    info: &IsaInfo,
    payload: SnapshotPayload,
) -> Result<ValidatedSnapshot, FuzzError> {
    if payload.regions.len() > MAX_SNAPSHOT_REGIONS {
        return Err(FuzzError::Snapshot(format!(
            "snapshot region count {} exceeds cap {MAX_SNAPSHOT_REGIONS}",
            payload.regions.len()
        )));
    }
    let pc_space = info
        .spaces
        .iter()
        .find(|s| s.id == payload.cpu.pc.space && s.kind == AddressSpaceKind::Ram);
    if pc_space.is_none() {
        return Err(FuzzError::Snapshot(format!(
            "snapshot PC references unknown or non-RAM address space {}",
            payload.cpu.pc.space.0
        )));
    }
    let mut regions = Vec::with_capacity(payload.regions.len());
    for (idx, reg) in payload.regions.into_iter().enumerate() {
        let space_id = AddressSpaceId(reg.space);
        let Some(space_def) = info.spaces.iter().find(|s| s.id == space_id) else {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} references unknown address space {}",
                reg.space
            )));
        };
        if space_def.kind != AddressSpaceKind::Ram {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} targets non-RAM address space `{}` ({}, kind={})",
                space_def.name, reg.space, space_def.kind
            )));
        }
        if space_def.addr_bytes == 0 || space_def.addr_bytes > 8 {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} targets space `{}` with invalid addr_bytes {}",
                space_def.name, space_def.addr_bytes
            )));
        }
        let len = reg.bytes.len() as u64;
        if reg.addr.checked_add(len).is_none() {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} range {:#x}+{len:#x} overflows u64",
                reg.addr
            )));
        }
        let space_limit = 1u128 << (u32::from(space_def.addr_bytes) * 8);
        let end = u128::from(reg.addr) + u128::from(len);
        if end > space_limit || (len == 0 && u128::from(reg.addr) >= space_limit) {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} range {:#x}+{len:#x} exceeds {}-byte space `{}`",
                reg.addr, space_def.addr_bytes, space_def.name
            )));
        }
        let Some(raw_perm) = PagePerm::from_bits(reg.perm_bits) else {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} has invalid permission bits {:#x}",
                reg.perm_bits
            )));
        };
        if raw_perm.contains(PagePerm::IN_CODE_CACHE) {
            return Err(FuzzError::Snapshot(format!(
                "snapshot region {idx} sets internal IN_CODE_CACHE permission bit"
            )));
        }
        regions.push(ValidatedRegion {
            base: Address::new(space_id, reg.addr),
            perm: raw_perm | PagePerm::INIT,
            bytes: reg.bytes,
        });
    }
    Ok(ValidatedSnapshot {
        cpu: payload.cpu,
        shadow_stack: payload.shadow_stack,
        regions,
    })
}

fn apply_snapshot_regions(
    emu: &mut Emulator,
    regions: &[ValidatedRegion],
) -> Result<(), FuzzError> {
    for reg in regions {
        if reg.bytes.is_empty() {
            continue;
        }
        emu.mmu_mut()
            .map_range(reg.base, reg.bytes.len() as u64, reg.perm)
            .map_err(|f| {
                FuzzError::Snapshot(format!("map snapshot region {:#x}: {f}", reg.base.offset))
            })?;
        emu.mmu_mut()
            .write_bytes_raw(reg.base, &reg.bytes, true)
            .map_err(|f| {
                FuzzError::Snapshot(format!("write snapshot region {:#x}: {f}", reg.base.offset))
            })?;
    }
    Ok(())
}

/// Load and verify a BLAKE3-authenticated `GNDLSNP1` snapshot into `emu`.
///
/// Rejects symlinks, non-regular files, open-time replacements, oversized/corrupt payloads,
/// unknown or non-RAM address spaces, out-of-range offsets, and invalid permission bits.
/// Validation and application are atomic: any error leaves `emu` unchanged.
pub fn load_emu_snapshot(path: &Path, emu: &mut Emulator) -> Result<(), FuzzError> {
    let raw =
        read_regular_file_bounded(path, MAX_SNAPSHOT_BYTES, "snapshot").map_err(
            |err| match err {
                FuzzError::Config(msg) => FuzzError::Snapshot(msg),
                other => other,
            },
        )?;
    let header_len = SNAPSHOT_MAGIC.len() + 4;
    if raw.len() < header_len + SNAPSHOT_TAG_LEN {
        return Err(FuzzError::Snapshot("snapshot file truncated".to_string()));
    }
    let split = raw.len() - SNAPSHOT_TAG_LEN;
    let (data, tag) = raw.split_at(split);
    if &data[..SNAPSHOT_MAGIC.len()] != SNAPSHOT_MAGIC {
        return Err(FuzzError::Snapshot("invalid snapshot magic".to_string()));
    }
    let mut ver_bytes = [0u8; 4];
    ver_bytes.copy_from_slice(&data[SNAPSHOT_MAGIC.len()..header_len]);
    let ver = u32::from_le_bytes(ver_bytes);
    if ver != SNAPSHOT_VERSION {
        return Err(FuzzError::Snapshot(format!(
            "unsupported snapshot version {ver}"
        )));
    }
    let expected = blake3::hash(data);
    if expected.as_bytes() != tag {
        return Err(FuzzError::Snapshot(
            "snapshot checksum mismatch".to_string(),
        ));
    }
    let (payload, trailing): (SnapshotPayload, &[u8]) =
        postcard::take_from_bytes(&data[header_len..])
            .map_err(|e| FuzzError::Snapshot(format!("decode snapshot: {e}")))?;
    if !trailing.is_empty() {
        return Err(FuzzError::Snapshot(format!(
            "snapshot payload has {} trailing byte(s)",
            trailing.len()
        )));
    }
    let validated = validate_snapshot_payload(emu.isa_info(), payload)?;
    let rollback = emu.snapshot();
    if let Err(err) = apply_snapshot_regions(emu, &validated.regions) {
        emu.restore(&rollback);
        return Err(err);
    }
    *emu.cpu_mut() = validated.cpu;
    *emu.shadow_stack_mut() = validated.shadow_stack;
    emu.clear_decode_cache();
    Ok(())
}
