//! `MEMUSNP1` v4 framed, BLAKE3-checksummed machine snapshots (`P1-14`) with optional streaming
//! multi-GiB chunked shared-RAM encoding (`FRAME_SHARED_RAM_CHUNK`) and extensible board state
//! (`FRAME_EXT_STATE`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean (`save_file`, `load_file`, and streaming
//! file helpers are gated on `#[cfg(not(target_arch = "wasm32"))]`), uses
//! `postcard::take_from_bytes` rejecting trailing bytes, and performs a 2-phase quiesce barrier
//! before capturing [`Machine`] state.

#![forbid(unsafe_code)]

mod codec;
#[cfg(not(target_arch = "wasm32"))]
mod stream;

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, AddressSpaceId, MmuMode};
#[cfg(not(target_arch = "wasm32"))]
use gndli_emu::SharedRamChunk;
use gndli_emu::{
    CpuState, FidelityTracker, PAGE_SIZE, PagePerm, ShadowCallStack, SharedRamRegion,
    SharedRamSnapshot,
};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
pub use self::stream::{load_machine_stream_file, save_machine_stream_file};
use crate::chip::ChipStateParts;
use crate::error::SysError;
use crate::fidelity::FidelityRecorder;
use crate::machine::Machine;
use crate::mmio_intercept::MmioTelemetry;
use crate::priv_guard::PrivGuard;
use crate::time::{ChipId, TimeDomainSnapshot};
use crate::trust::SecurityState;
use crate::world::snapshot::{PfnSpan, ZERO_PAGE, ZeroPageCache, merge_pfn_spans};

/// Canonical 8-byte file/stream magic for `MEMUSNP1` v4 snapshots.
pub const MEMUSNP_MAGIC: &[u8; 8] = b"MEMUSNP1";

/// Canonical `MEMUSNP1` format version (`4`).
pub const MEMUSNP_VERSION: u32 = 4;

/// Default maximum accepted snapshot byte length (`512 MiB`).
pub const MAX_SNAPSHOT_BYTES: usize = 512 * 1024 * 1024;

/// Default maximum cumulative guest RAM window bytes declared across all chips (`512 MiB`).
pub const MAX_TOTAL_RAM_BYTES: u64 = MAX_SNAPSHOT_BYTES as u64;

/// Header flag bit indicating 2-phase quiesce verification succeeded.
pub const MEMUSNP_FLAG_QUIESCED: u32 = 1 << 0;

/// Header flag bit indicating each frame body is DEFLATE-compressed (requires `snapshot-deflate`).
pub const MEMUSNP_FLAG_DEFLATE: u32 = 1 << 1;

/// Header flag bit indicating a single-pass streaming payload terminated by `FRAME_END`
/// (`frame_count` and `payload_len` in the header are `0`; verified strictly by EOF and BLAKE3).
pub const MEMUSNP_FLAG_STREAMING: u32 = 1 << 2;

/// Header size in bytes: `magic(8) + version(4) + flags(4) + frame_count(4) + payload_len(8)`.
pub(super) const HEADER_LEN: usize = 28;
/// BLAKE3 checksum trailer size in bytes.
pub(super) const TRAILER_LEN: usize = 32;
/// Per-frame prefix size in bytes: `kind(1) + body_len(4)`.
pub(super) const FRAME_PREFIX_LEN: usize = 5;
/// Default hard cap on decoded frame count to prevent pre-allocation abuse.
pub(super) const MAX_FRAME_COUNT: u32 = 1 << 20;
/// Hard cap on RAM ranges recorded per chip frame.
const MAX_RAM_RANGES_PER_CHIP: usize = 4_096;
/// Exclusive upper bound on valid shifted 4 KiB page frame numbers (`pfn << 12` fits in `u64`).
pub(super) const MAX_VALID_PFN: u64 = 1u64 << 52;
/// Maximum uncompressed size of any single streaming frame (`32 MiB`, zip-bomb guard).
#[cfg(not(target_arch = "wasm32"))]
pub(super) const MAX_DECOMPRESSED_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Pages packed into each streamed `FRAME_SHARED_RAM_CHUNK` (`512` = `2 MiB` raw uniform data).
#[cfg(not(target_arch = "wasm32"))]
pub(super) const STREAM_SHARED_RAM_CHUNK_PAGES: usize = 512;

pub(super) const FRAME_TIME: u8 = 1;
pub(super) const FRAME_FIDELITY: u8 = 2;
pub(super) const FRAME_CHIP: u8 = 3;
pub(super) const FRAME_SMMU: u8 = 4;
pub(super) const FRAME_MEM_PAGE: u8 = 5;
pub(super) const FRAME_IOMMU: u8 = 6;
pub(super) const FRAME_FABRIC_FW: u8 = 7;
pub(super) const FRAME_SHARED_RAM: u8 = 8;
pub(super) const FRAME_RUN_STATE: u8 = 9;
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FRAME_SHARED_RAM_CHUNK: u8 = 10;
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FRAME_EXT_STATE: u8 = 11;
pub(super) const FRAME_END: u8 = 0xff;

/// Configurable size and frame-count limits governing streaming snapshot capture and restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotLimits {
    /// Maximum total encoded snapshot byte size (header + payload + BLAKE3 trailer).
    pub max_snapshot_bytes: u64,
    /// Maximum cumulative per-chip `ram_ranges` bytes declared across all chips.
    pub max_total_ram_bytes: u64,
    /// Maximum total number of frames allowed inside a single snapshot stream.
    pub max_frame_count: u32,
}

impl Default for SnapshotLimits {
    fn default() -> Self {
        Self {
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES as u64,
            max_total_ram_bytes: MAX_TOTAL_RAM_BYTES,
            max_frame_count: MAX_FRAME_COUNT,
        }
    }
}

impl SnapshotLimits {
    /// Preset sized for multi-GiB full-system machines (`16 GiB` encoded, `64 GiB` RAM windows,
    /// `16M` frames).
    #[must_use]
    pub const fn large_system() -> Self {
        Self {
            max_snapshot_bytes: 16 * 1024 * 1024 * 1024,
            max_total_ram_bytes: 64 * 1024 * 1024 * 1024,
            max_frame_count: 1 << 24,
        }
    }
}

/// Frame-level payload compression applied by streaming `MEMUSNP1` snapshots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnapshotCompression {
    /// Store uncompressed `postcard` frame payloads.
    #[default]
    None,
    /// Store fast DEFLATE-compressed frame payloads (requires the `snapshot-deflate` feature).
    Deflate,
}

/// Summary returned after writing a streaming `MEMUSNP1` snapshot file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotStreamStats {
    /// Total bytes written on disk (including header and 32-byte BLAKE3 trailer).
    pub bytes_written: u64,
    /// Total encoded frames emitted (including `FRAME_END`).
    pub frames_written: u32,
    /// Total `FRAME_SHARED_RAM_CHUNK` frames emitted across all shared RAM regions.
    pub shared_ram_chunks: u64,
    /// Final 256-bit BLAKE3 digest written to the snapshot trailer.
    pub blake3_digest: [u8; 32],
}

/// Result of the 2-phase quiesce verification performed prior to capturing a snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuiesceCheck {
    /// Chips checked in Phase 1 (ascending deterministic order).
    pub prepared_chips: Vec<ChipId>,
    /// `true` iff every chip passed both Phase 1 (prepare) and Phase 2 (verify).
    pub all_quiesced: bool,
    /// Diagnostic explanation when `all_quiesced` is `false`.
    pub reason: Option<String>,
}

/// Phase-1 quiesce reservation tracking each chip's instruction count at barrier entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuiesceTicket {
    icounts: BTreeMap<ChipId, u64>,
}

/// Perform Phase 1 of the 2-phase quiesce barrier on `machine`.
///
/// Rejects poisoned machines, chips with unconsumed pending sysops, active MMIO capture, or
/// peripherals that do not support deterministic snapshots.
pub fn prepare_quiesce(machine: &Machine) -> Result<QuiesceTicket, SysError> {
    if let Some(reason) = machine.poison_reason() {
        return Err(SysError::Poisoned(reason.to_string()));
    }
    let mut icounts = BTreeMap::new();
    for id in machine.chip_ids() {
        let chip = machine.chip(id).ok_or(SysError::UnknownChip(id))?;
        if !chip.bus().ttd_supported() {
            return Err(SysError::Snapshot(format!(
                "quiesce prepare failed: {id} has a peripheral without snapshot support"
            )));
        }
        if !chip.is_quiesced() {
            return Err(SysError::Snapshot(format!(
                "quiesce prepare failed: {id} has in-flight sysop or MMIO capture"
            )));
        }
        let _prev = icounts.insert(id, chip.emu().icount());
    }
    Ok(QuiesceTicket { icounts })
}

/// Perform Phase 2 of the 2-phase quiesce barrier, ensuring no chip progressed or entered an
/// in-flight transaction since [`prepare_quiesce`].
pub fn verify_quiesced(machine: &Machine, ticket: &QuiesceTicket) -> QuiesceCheck {
    let prepared_chips: Vec<ChipId> = ticket.icounts.keys().copied().collect();
    if let Some(reason) = machine.poison_reason() {
        return QuiesceCheck {
            prepared_chips,
            all_quiesced: false,
            reason: Some(format!("machine poisoned during quiesce: {reason}")),
        };
    }
    for (&id, &expected_icount) in &ticket.icounts {
        let Some(chip) = machine.chip(id) else {
            return QuiesceCheck {
                prepared_chips,
                all_quiesced: false,
                reason: Some(format!("{id} disappeared during quiesce")),
            };
        };
        if !chip.is_quiesced() {
            return QuiesceCheck {
                prepared_chips,
                all_quiesced: false,
                reason: Some(format!("{id} became busy during quiesce")),
            };
        }
        if chip.emu().icount() != expected_icount {
            return QuiesceCheck {
                prepared_chips,
                all_quiesced: false,
                reason: Some(format!(
                    "{id} icount drifted from {expected_icount} to {}",
                    chip.emu().icount()
                )),
            };
        }
    }
    QuiesceCheck {
        prepared_chips,
        all_quiesced: true,
        reason: None,
    }
}

/// Serializable architectural + peripheral state of one [`crate::Chip`] inside [`SnapshotV4`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChipFrameV4 {
    /// Chip identifier.
    pub chip_id: ChipId,
    /// Active [`MmuMode`] raw index (`0..16`).
    pub mmu_mode: u8,
    /// Serialized architectural CPU state.
    pub cpu: CpuState,
    /// Serialized shadow call stack.
    pub shadow_stack: ShadowCallStack,
    /// Serialized emulator fidelity tracker.
    pub emu_fidelity: FidelityTracker,
    /// Per-peripheral snapshots keyed by MMIO base address.
    pub bus: BTreeMap<u64, Vec<u8>>,
    /// Optional serialized [`crate::BusFirewall`].
    pub firewall: Option<Vec<u8>>,
    /// Bus fidelity recorder.
    pub bus_fidelity: FidelityRecorder,
    /// Active [`SecurityState`].
    pub security: SecurityState,
    /// Optional AArch64 EL3 snapshot.
    pub el3: Option<Vec<u8>>,
    /// Optional ARMv8-M SAU snapshot.
    pub sau: Option<Vec<u8>>,
    /// Optional `x86_64` SMM snapshot.
    pub smm: Option<Vec<u8>>,
    /// Optional tagged live MMU translator snapshot.
    pub translator: Option<(u8, Vec<u8>)>,
    /// Optional explicit privilege-level override.
    pub priv_level_override: Option<u8>,
    /// Privilege guard configuration.
    pub priv_guard: PrivGuard,
    /// Optional IRQ handler vector address.
    pub irq_vector: Option<u64>,
    /// Whether executing inside an IRQ handler.
    pub in_irq: bool,
    /// Whether sleeping in `WFI`/`WFE`.
    pub waiting_for_irq: bool,
    /// Whether halted.
    pub halted: bool,
    /// Queued pending IRQ lines.
    pub pending_irqs: BTreeSet<u32>,
    /// Most recently delivered IRQ line.
    pub last_delivered_irq: Option<u32>,
    /// Total delivered IRQ count.
    pub irq_count: u64,
    /// Nested IRQ return stack.
    pub irq_return_stack: Vec<u64>,
    /// Total retired cycles/instructions.
    pub cycles: u64,
    /// Mapped guest RAM windows `(base, size, perm_bits)`.
    pub ram_ranges: Vec<(u64, u64, u8)>,
    /// Auxiliary architecture system registers (`extra_sysregs`).
    pub extra_sysregs: BTreeMap<u32, u64>,
    /// Optional serialized `x86_64` [`crate::IoPortRouter`].
    pub io_ports: Option<Vec<u8>>,
    /// Whether automatic guest paging-register synchronization is active.
    pub auto_sync_paging: bool,
    /// RISC-V `stimecmp` / timer compare register.
    pub riscv_timer_cmp: u64,
    /// Active physical watchpoint addresses tracking `x86_64` `IRETQ` frames.
    pub x86_iret_watches: Vec<u64>,
    /// Unmapped MMIO telemetry recorded on this chip.
    pub mmio_telemetry: MmioTelemetry,
    /// Optional serialized AArch64 guarded-mode extension (`Aarch64GuardedExt`).
    pub guarded_ext: Option<Vec<u8>>,
}

/// One non-zero 4 KiB physical RAM page frame inside [`SnapshotV4`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemPageFrameV4 {
    /// Owning chip identifier.
    pub chip_id: ChipId,
    /// Guest address space identifier.
    pub space: AddressSpaceId,
    /// Shifted 4 KiB page frame number (`addr >> 12`).
    pub pfn: u64,
    /// Raw 4 KiB page payload.
    pub data: Vec<u8>,
}

/// One named `SmmuV3` / `SharedIommu` / legacy `SharedRamRegion` state frame inside [`SnapshotV4`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmuFrameV4 {
    /// Registered object name.
    pub name: String,
    /// Serialized bytes.
    pub data: Vec<u8>,
}

/// One named streaming [`SharedRamChunk`] frame (`FRAME_SHARED_RAM_CHUNK`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SharedRamChunkFrameV4 {
    pub(super) name: String,
    pub(super) chunk: SharedRamChunk,
}

/// One tagged opaque board-level state attachment (`FRAME_EXT_STATE`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ExtStateFrameV4 {
    pub(super) tag: String,
    pub(super) data: Vec<u8>,
}

/// Machine pause/run-state frame stored inside [`SnapshotV4`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct RunStateFrameV4 {
    pub(super) paused: bool,
    pub(super) paused_chips: BTreeSet<ChipId>,
}

/// In-memory representation of a decoded `MEMUSNP1` v4 framed snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotV4 {
    /// Header flags (includes [`MEMUSNP_FLAG_QUIESCED`]).
    pub flags: u32,
    /// Virtual time domain snapshot.
    pub time: TimeDomainSnapshot,
    /// Machine-level fidelity recorder.
    pub fidelity: FidelityRecorder,
    /// Per-chip state frames keyed by [`ChipId`].
    pub chips: BTreeMap<ChipId, ChipFrameV4>,
    /// Non-zero physical RAM page frames.
    pub pages: Vec<MemPageFrameV4>,
    /// Named SMMU state frames keyed by name.
    pub smmus: BTreeMap<String, Vec<u8>>,
    /// Named unified [`crate::SharedIommu`] state frames keyed by name.
    pub iommus: BTreeMap<String, Vec<u8>>,
    /// Optional serialized [`crate::SharedFabricFirewall`] state.
    pub fabric_firewall: Option<Vec<u8>>,
    /// Named serialized [`gndli_emu::SharedRamSnapshot`] frames keyed by name.
    pub shared_rams: BTreeMap<String, Vec<u8>>,
    /// Whether the machine was paused at capture time.
    pub paused: bool,
    /// Set of individually paused chips at capture time.
    pub paused_chips: BTreeSet<ChipId>,
}

pub(super) struct DecodedMachineParts<'a> {
    pub(super) flags: u32,
    pub(super) time: &'a TimeDomainSnapshot,
    pub(super) fidelity: &'a FidelityRecorder,
    pub(super) chips: &'a BTreeMap<ChipId, ChipFrameV4>,
    pub(super) pages: &'a [MemPageFrameV4],
    pub(super) smmus: &'a BTreeMap<String, Vec<u8>>,
    pub(super) iommus: &'a BTreeMap<String, Vec<u8>>,
    pub(super) fabric_firewall: Option<&'a [u8]>,
    pub(super) decoded_shared: &'a BTreeMap<String, SharedRamSnapshot>,
    pub(super) paused: bool,
    pub(super) paused_chips: &'a BTreeSet<ChipId>,
}

impl SnapshotV4 {
    /// Capture a complete `MEMUSNP1` v4 snapshot of `machine` after a 2-phase quiesce check.
    pub fn capture(machine: &mut Machine) -> Result<Self, SysError> {
        let ticket = prepare_quiesce(machine)?;
        ensure_quiesced(machine, &ticket, "2-phase quiesce check failed")?;

        let time = machine.time().snapshot();
        let fidelity = machine.fidelity_recorder().clone();
        let mut chips = BTreeMap::new();
        let mut pages = Vec::new();
        for id in machine.chip_ids() {
            collect_chip_frame_and_pages(machine, id, &mut chips, &mut pages)?;
        }
        let smmus = capture_smmus(machine)?;
        let iommus = capture_iommus(machine)?;
        let fabric_firewall = capture_fabric_firewall(machine)?;
        let mut shared_rams = BTreeMap::new();
        for (name, region) in machine.shared_rams_iter() {
            let bytes = region.snapshot().to_bytes()?;
            let _prev = shared_rams.insert(name.clone(), bytes);
        }
        let paused = machine.is_paused();
        let paused_chips = machine.paused_chips_ref().clone();
        ensure_quiesced(machine, &ticket, "2-phase quiesce violated during capture")?;

        Ok(Self {
            flags: MEMUSNP_FLAG_QUIESCED,
            time,
            fidelity,
            chips,
            pages,
            smmus,
            iommus,
            fabric_firewall,
            shared_rams,
            paused,
            paused_chips,
        })
    }

    /// Apply this snapshot to `machine` using [`SnapshotLimits::default`].
    pub fn apply_to(&self, machine: &mut Machine) -> Result<(), SysError> {
        self.apply_to_with_limits(machine, SnapshotLimits::default())
    }

    /// Apply this snapshot to `machine` using explicit [`SnapshotLimits`].
    ///
    /// If restoration fails mid-way, `machine` is latched as poisoned (`SysError::Poisoned`)
    /// until a clean `reset()` or subsequent successful restore.
    pub fn apply_to_with_limits(
        &self,
        machine: &mut Machine,
        limits: SnapshotLimits,
    ) -> Result<(), SysError> {
        let mut decoded_shared = BTreeMap::new();
        for (name, bytes) in &self.shared_rams {
            let sram = SharedRamSnapshot::from_bytes(bytes)?;
            let _prev = decoded_shared.insert(name.clone(), sram);
        }
        apply_machine_parts(
            machine,
            &DecodedMachineParts {
                flags: self.flags,
                time: &self.time,
                fidelity: &self.fidelity,
                chips: &self.chips,
                pages: &self.pages,
                smmus: &self.smmus,
                iommus: &self.iommus,
                fabric_firewall: self.fabric_firewall.as_deref(),
                decoded_shared: &decoded_shared,
                paused: self.paused,
                paused_chips: &self.paused_chips,
            },
            limits,
            false,
        )
    }

    /// Atomically write this `MEMUSNP1` v4 snapshot to `path` (host targets only), rejecting
    /// symlinks and non-regular destinations.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_file(&self, path: &std::path::Path) -> Result<(), SysError> {
        let bytes = self.to_bytes()?;
        crate::snapshot_io::write_snapshot_atomic(path, &bytes)
    }

    /// Read, regular-file & size-check (`<= MAX_SNAPSHOT_BYTES`), and decode a `MEMUSNP1` v4
    /// snapshot from `path` (host targets only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_file(path: &std::path::Path) -> Result<Self, SysError> {
        use std::io::Read;

        let file = crate::snapshot_io::open_snapshot_readonly(path)?;
        let meta = file.metadata()?;
        if meta.len() > MAX_SNAPSHOT_BYTES as u64 {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 file length {} exceeds limit {MAX_SNAPSHOT_BYTES}",
                meta.len()
            )));
        }
        let cap = (meta.len() as usize).min(MAX_SNAPSHOT_BYTES);
        let mut bytes = Vec::with_capacity(cap);
        let _read = file
            .take(MAX_SNAPSHOT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_SNAPSHOT_BYTES {
            return Err(SysError::Snapshot(format!(
                "MEMUSNP1 file grew past limit {MAX_SNAPSHOT_BYTES}"
            )));
        }
        Self::from_bytes(&bytes)
    }
}

/// Convenience helper: capture `machine` with 2-phase quiesce and encode as `MEMUSNP1` v4 bytes.
pub fn save_machine_bytes(machine: &mut Machine) -> Result<Vec<u8>, SysError> {
    SnapshotV4::capture(machine)?.to_bytes()
}

/// Convenience helper: decode `MEMUSNP1` v4 bytes and apply them to `machine`.
pub fn load_machine_bytes(machine: &mut Machine, bytes: &[u8]) -> Result<(), SysError> {
    SnapshotV4::from_bytes(bytes)?.apply_to(machine)
}

pub(super) fn ensure_quiesced(
    machine: &Machine,
    ticket: &QuiesceTicket,
    label: &str,
) -> Result<(), SysError> {
    let check = verify_quiesced(machine, ticket);
    if !check.all_quiesced {
        return Err(SysError::Snapshot(format!(
            "{label}: {}",
            check.reason.unwrap_or_else(|| "unknown".to_string())
        )));
    }
    Ok(())
}

pub(super) fn collect_chip_frame_and_pages(
    machine: &mut Machine,
    id: ChipId,
    chips: &mut BTreeMap<ChipId, ChipFrameV4>,
    pages: &mut Vec<MemPageFrameV4>,
) -> Result<(), SysError> {
    let chip = machine.chip_mut(id).ok_or(SysError::UnknownChip(id))?;
    let space = chip.default_space();
    let spans = merge_pfn_spans(
        chip.ram_ranges()
            .iter()
            .filter_map(|&(base, size, _perm)| pfn_range_for(base, size))
            .map(|(start, end)| PfnSpan { start, end })
            .collect(),
    );
    let mmu = chip.emu().mmu();
    let allocated_pfns = mmu.non_zero_mapped_pfns_in_space(space);
    if !allocated_pfns.is_empty() {
        let mut zero_cache = ZeroPageCache::new();
        for span in spans {
            let lo = allocated_pfns.partition_point(|&p| p < span.start);
            for &pfn in &allocated_pfns[lo..] {
                if pfn >= span.end {
                    break;
                }
                if let Some(slice) = mmu.page_data_slice(space, pfn)
                    && !zero_cache.is_zero(slice)
                {
                    pages.push(MemPageFrameV4 {
                        chip_id: id,
                        space,
                        pfn,
                        data: slice.to_vec(),
                    });
                }
            }
        }
    }
    let parts = chip.export_v4_frame()?;
    let _prev = chips.insert(id, parts);
    Ok(())
}

pub(super) fn capture_smmus(machine: &Machine) -> Result<BTreeMap<String, Vec<u8>>, SysError> {
    let mut smmus = BTreeMap::new();
    for (name, smmu) in machine.smmus_iter() {
        let bytes = smmu.snapshot_bytes().map_err(SysError::Snapshot)?;
        let _prev = smmus.insert(name.clone(), bytes);
    }
    Ok(smmus)
}

pub(super) fn capture_iommus(machine: &Machine) -> Result<BTreeMap<String, Vec<u8>>, SysError> {
    let mut iommus = BTreeMap::new();
    for (name, iommu) in machine.iommus_iter() {
        let bytes = iommu.snapshot_bytes().map_err(SysError::Snapshot)?;
        let _prev = iommus.insert(name.clone(), bytes);
    }
    Ok(iommus)
}

pub(super) fn capture_fabric_firewall(machine: &Machine) -> Result<Option<Vec<u8>>, SysError> {
    match machine.fabric_firewall() {
        Some(fw) => Ok(Some(fw.snapshot_bytes().map_err(SysError::Snapshot)?)),
        None => Ok(None),
    }
}

pub(super) fn apply_machine_parts(
    machine: &mut Machine,
    parts: &DecodedMachineParts<'_>,
    limits: SnapshotLimits,
    allow_stream_flags: bool,
) -> Result<(), SysError> {
    let mut mutated = false;
    let res = (|| -> Result<(), SysError> {
        validate_flags(parts.flags, allow_stream_flags)?;
        let chip_ids = machine.chip_ids();
        let pages_by_chip = validate_apply_inputs(machine, &chip_ids, parts, limits)?;
        let smmu_names: Vec<String> = machine.smmus_iter().map(|(n, _)| n.clone()).collect();
        for name in &smmu_names {
            if !parts.smmus.contains_key(name) {
                return Err(SysError::Snapshot(format!(
                    "missing v4 frame for SMMU `{name}`"
                )));
            }
        }
        let iommu_names: Vec<String> = machine.iommus_iter().map(|(n, _)| n.clone()).collect();
        let shared_names: Vec<String> =
            machine.shared_rams_iter().map(|(n, _)| n.clone()).collect();

        mutated = true;
        machine.time_mut().restore(parts.time);
        apply_chips_and_pages(machine, &chip_ids, parts.chips, &pages_by_chip)?;
        apply_fabric_and_shared(machine, &smmu_names, &iommu_names, &shared_names, parts)?;
        machine.set_paused_state(parts.paused, parts.paused_chips.clone());
        *machine.fidelity_recorder_mut() = parts.fidelity.clone();
        Ok(())
    })();

    match res {
        Ok(()) => {
            machine.clear_poison();
            Ok(())
        }
        Err(err) => {
            if mutated {
                machine.set_poisoned(err.to_string());
            }
            Err(err)
        }
    }
}

type ChipPageIndex<'a> = BTreeMap<ChipId, BTreeMap<(AddressSpaceId, u64), &'a [u8]>>;

fn validate_apply_inputs<'a>(
    machine: &Machine,
    chip_ids: &[ChipId],
    parts: &DecodedMachineParts<'a>,
    limits: SnapshotLimits,
) -> Result<ChipPageIndex<'a>, SysError> {
    let chip_id_set: BTreeSet<ChipId> = chip_ids.iter().copied().collect();
    let mut pages_by_chip: ChipPageIndex<'a> = BTreeMap::new();
    for page in parts.pages {
        if page.data.len() != PAGE_SIZE {
            return Err(SysError::Snapshot(format!(
                "invalid page length {} for {} pfn {:#x}",
                page.data.len(),
                page.chip_id,
                page.pfn
            )));
        }
        if !chip_id_set.contains(&page.chip_id) {
            return Err(SysError::Snapshot(format!(
                "mem_page frame references unknown chip {}",
                page.chip_id
            )));
        }
        let _prev = pages_by_chip
            .entry(page.chip_id)
            .or_default()
            .insert((page.space, page.pfn), page.data.as_slice());
    }
    let mut total_ram_bytes = 0u64;
    for frame in parts.chips.values() {
        let chip_ram = validate_chip_frame(frame, limits.max_total_ram_bytes)?;
        total_ram_bytes = total_ram_bytes
            .checked_add(chip_ram)
            .filter(|&t| t <= limits.max_total_ram_bytes)
            .ok_or_else(|| {
                SysError::Snapshot(format!(
                    "cumulative ram_ranges exceed limit {}",
                    limits.max_total_ram_bytes
                ))
            })?;
    }
    for &id in chip_ids {
        let frame = parts
            .chips
            .get(&id)
            .ok_or_else(|| SysError::Snapshot(format!("missing v4 frame for {id}")))?;
        let _mode = MmuMode::new(frame.mmu_mode)
            .map_err(|e| SysError::Snapshot(format!("invalid MmuMode for {id}: {e}")))?;
        let chip = machine.chip(id).ok_or(SysError::UnknownChip(id))?;
        let space = chip.default_space();
        if chip.el3().is_some() != frame.el3.is_some()
            || chip.sau().is_some() != frame.sau.is_some()
            || chip.smm().is_some() != frame.smm.is_some()
            || chip.translator().is_some() != frame.translator.is_some()
            || chip.io_ports().is_some() != frame.io_ports.is_some()
            || chip.guarded_ext().is_some() != frame.guarded_ext.is_some()
        {
            return Err(SysError::Snapshot(format!(
                "subsystem attachment mismatch during v4 restore for {id}"
            )));
        }
        if let Some(rmap) = pages_by_chip.get(&id) {
            validate_chip_page_bounds(id, space, frame, rmap)?;
        }
    }
    Ok(pages_by_chip)
}

fn validate_chip_page_bounds(
    id: ChipId,
    space: AddressSpaceId,
    frame: &ChipFrameV4,
    rmap: &BTreeMap<(AddressSpaceId, u64), &[u8]>,
) -> Result<(), SysError> {
    for &(pg_space, pfn) in rmap.keys() {
        if pg_space != space {
            return Err(SysError::Snapshot(format!(
                "page space {} does not match {id} default space {}",
                pg_space.0, space.0
            )));
        }
        if pfn >= MAX_VALID_PFN {
            return Err(SysError::Snapshot(format!("invalid PFN {pfn:#x} for {id}")));
        }
        let pa = pfn << 12;
        let Some(pa_end) = pa.checked_add((PAGE_SIZE - 1) as u64) else {
            return Err(SysError::Snapshot(format!(
                "page {pa:#x} overflows 4 KiB span for {id}"
            )));
        };
        let in_ram = frame.ram_ranges.iter().any(|&(b, s, _)| {
            s >= PAGE_SIZE as u64
                && pa >= b
                && b.checked_add(s - 1).is_some_and(|end| pa_end <= end)
        });
        if !in_ram {
            return Err(SysError::Snapshot(format!(
                "page {pa:#x} falls outside {id} RAM ranges"
            )));
        }
    }
    Ok(())
}

fn apply_chips_and_pages(
    machine: &mut Machine,
    chip_ids: &[ChipId],
    chips: &BTreeMap<ChipId, ChipFrameV4>,
    pages_by_chip: &ChipPageIndex<'_>,
) -> Result<(), SysError> {
    for &id in chip_ids {
        let frame = chips
            .get(&id)
            .ok_or_else(|| SysError::Snapshot(format!("missing v4 frame for {id}")))?;
        let mode = MmuMode::new(frame.mmu_mode)
            .map_err(|e| SysError::Snapshot(format!("invalid MmuMode for {id}: {e}")))?;
        let chip = machine.chip_mut(id).ok_or(SysError::UnknownChip(id))?;
        let space = chip.default_space();
        let restored_pages = pages_by_chip.get(&id);
        let allocated_pfns = chip.emu().mmu().non_zero_mapped_pfns_in_space(space);
        for &(base, size, perm_bits) in &frame.ram_ranges {
            let perm = PagePerm::from_bits_truncate(perm_bits);
            let already = chip
                .ram_ranges()
                .iter()
                .any(|&(b, s, _)| b == base && s == size);
            if !already {
                chip.map_ram(base, size, perm)?;
            }
        }
        let mut stale_pfns = Vec::new();
        if !allocated_pfns.is_empty() {
            let spans = merge_pfn_spans(
                frame
                    .ram_ranges
                    .iter()
                    .filter_map(|&(base, size, _perm)| pfn_range_for(base, size))
                    .map(|(start, end)| PfnSpan { start, end })
                    .collect(),
            );
            let mmu = chip.emu().mmu();
            let mut zero_cache = ZeroPageCache::new();
            for span in spans {
                let lo = allocated_pfns.partition_point(|&p| p < span.start);
                for &pfn in &allocated_pfns[lo..] {
                    if pfn >= span.end {
                        break;
                    }
                    let has_snap = restored_pages.is_some_and(|m| m.contains_key(&(space, pfn)));
                    if !has_snap
                        && let Some(slice) = mmu.page_data_slice(space, pfn)
                        && !zero_cache.is_zero(slice)
                    {
                        stale_pfns.push(pfn);
                    }
                }
            }
        }
        for pfn in stale_pfns {
            chip.emu_mut()
                .mmu_mut()
                .write_phys_raw(Address::new(space, pfn << 12), &ZERO_PAGE)
                .map_err(|e| SysError::Snapshot(e.to_string()))?;
        }
        if let Some(rmap) = restored_pages {
            for (&(pg_space, pfn), data) in rmap {
                chip.emu_mut()
                    .mmu_mut()
                    .write_phys_raw(Address::new(pg_space, pfn << 12), data)
                    .map_err(|e| SysError::Snapshot(e.to_string()))?;
            }
        }
        chip.import_v4_frame(ChipStateParts { frame, mode })?;
    }
    Ok(())
}

fn apply_fabric_and_shared(
    machine: &mut Machine,
    smmu_names: &[String],
    iommu_names: &[String],
    shared_names: &[String],
    parts: &DecodedMachineParts<'_>,
) -> Result<(), SysError> {
    for name in smmu_names {
        let bytes = parts
            .smmus
            .get(name)
            .ok_or_else(|| SysError::Snapshot(format!("missing v4 frame for SMMU `{name}`")))?;
        if let Some(smmu) = machine.smmu_mut(name) {
            smmu.restore_bytes(bytes).map_err(SysError::Snapshot)?;
        }
    }
    for name in iommu_names {
        if let Some(iommu) = machine.iommu_mut(name) {
            if let Some(bytes) = parts.iommus.get(name) {
                iommu.restore_bytes(bytes).map_err(SysError::Snapshot)?;
            } else {
                iommu.reset()?;
            }
        }
    }
    if let Some(fw) = machine.fabric_firewall() {
        if let Some(fw_bytes) = parts.fabric_firewall {
            fw.restore_bytes(fw_bytes).map_err(SysError::Snapshot)?;
        } else {
            fw.reset();
        }
    }
    for name in shared_names {
        if let Some(region) = machine.shared_ram(name) {
            if let Some(sram_snap) = parts.decoded_shared.get(name) {
                region.restore(sram_snap)?;
            } else {
                let empty =
                    SharedRamRegion::with_perm(region.size(), region.default_perm()).snapshot();
                region.restore(&empty)?;
            }
        }
    }
    for id in machine.chip_ids() {
        if let Some(chip) = machine.chip_mut(id) {
            let _smc = chip.sync_shared_ram_smc()?;
            let _guarded_wps = chip.sync_guarded_ext_watchpoints()?;
        }
    }
    let _carveouts = machine.sync_firewall_ram_carveouts()?;
    Ok(())
}

pub(super) fn validate_flags(flags: u32, allow_stream_flags: bool) -> Result<(), SysError> {
    let allowed = if allow_stream_flags {
        MEMUSNP_FLAG_QUIESCED | MEMUSNP_FLAG_DEFLATE | MEMUSNP_FLAG_STREAMING
    } else {
        MEMUSNP_FLAG_QUIESCED
    };
    if (flags & !allowed) != 0 {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 reserved flag bits set: {flags:#x}"
        )));
    }
    Ok(())
}

/// Compute the half-open PFN range `[start_pfn, end_pfn)` covering `[base, base + size)`,
/// preserving the final page when `base + size == u64::MAX`.
pub(super) fn pfn_range_for(base: u64, size: u64) -> Option<(u64, u64)> {
    if size == 0 {
        return None;
    }
    let start_pfn = base >> 12;
    let last_byte = base.saturating_add(size - 1);
    let end_pfn = (last_byte >> 12) + 1;
    Some((start_pfn, end_pfn))
}

pub(super) fn validate_chip_frame(
    frame: &ChipFrameV4,
    max_total_ram_bytes: u64,
) -> Result<u64, SysError> {
    let _mode = MmuMode::new(frame.mmu_mode)
        .map_err(|e| SysError::Snapshot(format!("invalid MmuMode: {e}")))?;
    if let Some(lvl) = frame.priv_level_override
        && lvl > 3
    {
        return Err(SysError::Snapshot(format!(
            "invalid priv_level_override {lvl} (expected 0..=3)"
        )));
    }
    if frame.ram_ranges.len() > MAX_RAM_RANGES_PER_CHIP {
        return Err(SysError::Snapshot(format!(
            "ram_ranges count {} exceeds limit {MAX_RAM_RANGES_PER_CHIP}",
            frame.ram_ranges.len()
        )));
    }
    let mut intervals = Vec::with_capacity(frame.ram_ranges.len());
    let mut total = 0u64;
    for &(base, size, _perm) in &frame.ram_ranges {
        let end = base.checked_add(size).ok_or_else(|| {
            SysError::Snapshot(format!("invalid ram_range ({base:#x}, {size:#x})"))
        })?;
        if size == 0 || size > max_total_ram_bytes {
            return Err(SysError::Snapshot(format!(
                "invalid ram_range ({base:#x}, {size:#x})"
            )));
        }
        total = total
            .checked_add(size)
            .filter(|&t| t <= max_total_ram_bytes)
            .ok_or_else(|| {
                SysError::Snapshot(format!(
                    "chip {} ram_ranges exceed cumulative limit {max_total_ram_bytes}",
                    frame.chip_id
                ))
            })?;
        intervals.push((base, end));
    }
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(SysError::Snapshot(format!(
                "chip {} has overlapping ram_ranges ({:#x}..{:#x} and {:#x}..{:#x})",
                frame.chip_id, pair[0].0, pair[0].1, pair[1].0, pair[1].1
            )));
        }
    }
    Ok(total)
}

pub(crate) fn decode_exact<T: for<'de> Deserialize<'de>>(
    bytes: &[u8],
    label: &str,
) -> Result<T, SysError> {
    let (val, trailing): (T, &[u8]) = postcard::take_from_bytes(bytes)
        .map_err(|e| SysError::Snapshot(format!("invalid {label} frame: {e}")))?;
    if !trailing.is_empty() {
        return Err(SysError::Snapshot(format!(
            "{label} frame has {} unexpected trailing byte(s)",
            trailing.len()
        )));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::{MAX_VALID_PFN, pfn_range_for};

    #[test]
    fn pfn_range_for_preserves_final_u64_max_page() {
        assert_eq!(pfn_range_for(0x1000, 0), None);
        assert_eq!(pfn_range_for(0x1000, 0x1000), Some((1, 2)));
        assert_eq!(pfn_range_for(0x1000, 0x1001), Some((1, 3)));
        let last_base = u64::MAX - 0xfff;
        assert_eq!(
            pfn_range_for(last_base, 0xfff),
            Some((MAX_VALID_PFN - 1, MAX_VALID_PFN))
        );
        assert_eq!(
            pfn_range_for(last_base, u64::MAX),
            Some((MAX_VALID_PFN - 1, MAX_VALID_PFN))
        );
    }
}
