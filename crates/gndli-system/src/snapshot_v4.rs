//! `MEMUSNP1` v4 framed, BLAKE3-checksummed streaming machine snapshots (`P1-14`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean (`save_file`/`load_file` are gated on
//! `#[cfg(not(target_arch = "wasm32"))]`), bounded to [`MAX_SNAPSHOT_BYTES`] (`512 MiB`),
//! uses `postcard::take_from_bytes` rejecting trailing bytes, and performs a 2-phase quiesce
//! barrier before capturing [`Machine`] state.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, AddressSpaceId, MmuMode};
use gndli_emu::{
    CpuState, FidelityTracker, PAGE_SIZE, PagePerm, ShadowCallStack, SharedRamRegion,
    SharedRamSnapshot,
};
use serde::{Deserialize, Serialize};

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

/// Maximum accepted snapshot byte length (`512 MiB`).
pub const MAX_SNAPSHOT_BYTES: usize = 512 * 1024 * 1024;

/// Maximum cumulative guest RAM window bytes declared across all chips in a snapshot (`512 MiB`).
pub const MAX_TOTAL_RAM_BYTES: u64 = MAX_SNAPSHOT_BYTES as u64;

/// Header flag bit indicating 2-phase quiesce verification succeeded.
pub const MEMUSNP_FLAG_QUIESCED: u32 = 1 << 0;

/// Header size in bytes: `magic(8) + version(4) + flags(4) + frame_count(4) + payload_len(8)`.
const HEADER_LEN: usize = 28;
/// BLAKE3 checksum trailer size in bytes.
const TRAILER_LEN: usize = 32;
/// Per-frame prefix size in bytes: `kind(1) + body_len(4)`.
const FRAME_PREFIX_LEN: usize = 5;
/// Hard cap on decoded frame count to prevent pre-allocation abuse.
const MAX_FRAME_COUNT: u32 = 1 << 20;
/// Hard cap on RAM ranges recorded per chip frame.
const MAX_RAM_RANGES_PER_CHIP: usize = 4_096;
/// Exclusive upper bound on valid shifted 4 KiB page frame numbers (`pfn << 12` fits in `u64`).
const MAX_VALID_PFN: u64 = 1u64 << 52;

const FRAME_TIME: u8 = 1;
const FRAME_FIDELITY: u8 = 2;
const FRAME_CHIP: u8 = 3;
const FRAME_SMMU: u8 = 4;
const FRAME_MEM_PAGE: u8 = 5;
const FRAME_IOMMU: u8 = 6;
const FRAME_FABRIC_FW: u8 = 7;
const FRAME_SHARED_RAM: u8 = 8;
const FRAME_RUN_STATE: u8 = 9;
const FRAME_END: u8 = 0xff;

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

/// One named `SmmuV3` state frame inside [`SnapshotV4`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmuFrameV4 {
    /// Registered SMMU name.
    pub name: String,
    /// Serialized `SmmuV3` bytes.
    pub data: Vec<u8>,
}

/// Machine pause/run-state frame stored inside [`SnapshotV4`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct RunStateFrameV4 {
    paused: bool,
    paused_chips: BTreeSet<ChipId>,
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

impl SnapshotV4 {
    /// Capture a complete `MEMUSNP1` v4 snapshot of `machine` after a 2-phase quiesce check.
    pub fn capture(machine: &mut Machine) -> Result<Self, SysError> {
        let ticket = prepare_quiesce(machine)?;
        let check = verify_quiesced(machine, &ticket);
        if !check.all_quiesced {
            return Err(SysError::Snapshot(format!(
                "2-phase quiesce check failed: {}",
                check.reason.unwrap_or_else(|| "unknown".to_string())
            )));
        }

        let time = machine.time().snapshot();
        let fidelity = machine.fidelity_recorder().clone();
        let mut chips = BTreeMap::new();
        let mut pages = Vec::new();

        for id in machine.chip_ids() {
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
        }

        let mut smmus = BTreeMap::new();
        for (name, smmu) in machine.smmus_iter() {
            let bytes = smmu.snapshot_bytes().map_err(SysError::Snapshot)?;
            let _prev = smmus.insert(name.clone(), bytes);
        }
        let mut iommus = BTreeMap::new();
        for (name, iommu) in machine.iommus_iter() {
            let bytes = iommu.snapshot_bytes().map_err(SysError::Snapshot)?;
            let _prev = iommus.insert(name.clone(), bytes);
        }
        let fabric_firewall = match machine.fabric_firewall() {
            Some(fw) => Some(fw.snapshot_bytes().map_err(SysError::Snapshot)?),
            None => None,
        };
        let mut shared_rams = BTreeMap::new();
        for (name, region) in machine.shared_rams_iter() {
            let bytes = region.snapshot().to_bytes()?;
            let _prev = shared_rams.insert(name.clone(), bytes);
        }
        let paused = machine.is_paused();
        let paused_chips = machine.paused_chips_ref().clone();

        // Confirm quiesce still holds after serialization of in-memory state.
        let post = verify_quiesced(machine, &ticket);
        if !post.all_quiesced {
            return Err(SysError::Snapshot(format!(
                "2-phase quiesce violated during capture: {}",
                post.reason.unwrap_or_else(|| "unknown".to_string())
            )));
        }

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

    /// Apply this snapshot to `machine`.
    ///
    /// If restoration fails mid-way (for example on a corrupt peripheral payload on chip 2),
    /// `machine` is latched as poisoned (`SysError::Poisoned`) until a clean `reset()` or
    /// subsequent successful restore.
    pub fn apply_to(&self, machine: &mut Machine) -> Result<(), SysError> {
        let mut mutated = false;
        let res = (|| -> Result<(), SysError> {
            validate_flags(self.flags)?;
            let chip_ids = machine.chip_ids();
            let chip_id_set: BTreeSet<ChipId> = chip_ids.iter().copied().collect();
            let mut pages_by_chip: BTreeMap<ChipId, BTreeMap<(AddressSpaceId, u64), &[u8]>> =
                BTreeMap::new();
            for page in &self.pages {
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
            for frame in self.chips.values() {
                let chip_ram = validate_chip_frame(frame)?;
                total_ram_bytes = total_ram_bytes
                    .checked_add(chip_ram)
                    .filter(|&t| t <= MAX_TOTAL_RAM_BYTES)
                    .ok_or_else(|| {
                        SysError::Snapshot(format!(
                            "cumulative ram_ranges exceed limit {MAX_TOTAL_RAM_BYTES}"
                        ))
                    })?;
            }
            for &id in &chip_ids {
                let frame = self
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
                    for &(pg_space, pfn) in rmap.keys() {
                        if pg_space != space {
                            return Err(SysError::Snapshot(format!(
                                "page space {} does not match {id} default space {}",
                                pg_space.0, space.0
                            )));
                        }
                        if pfn >= MAX_VALID_PFN {
                            return Err(SysError::Snapshot(format!(
                                "invalid PFN {pfn:#x} for {id}"
                            )));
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
                }
            }
            let smmu_names: Vec<String> = machine.smmus_iter().map(|(n, _)| n.clone()).collect();
            for name in &smmu_names {
                if !self.smmus.contains_key(name) {
                    return Err(SysError::Snapshot(format!(
                        "missing v4 frame for SMMU `{name}`"
                    )));
                }
            }
            let iommu_names: Vec<String> = machine.iommus_iter().map(|(n, _)| n.clone()).collect();
            let shared_names: Vec<String> =
                machine.shared_rams_iter().map(|(n, _)| n.clone()).collect();
            let mut decoded_shared = BTreeMap::new();
            for (name, bytes) in &self.shared_rams {
                let sram = SharedRamSnapshot::from_bytes(bytes)?;
                let _prev = decoded_shared.insert(name.clone(), sram);
            }

            mutated = true;
            machine.time_mut().restore(&self.time);

            for id in chip_ids {
                let frame = self
                    .chips
                    .get(&id)
                    .ok_or_else(|| SysError::Snapshot(format!("missing v4 frame for {id}")))?;
                let mode = MmuMode::new(frame.mmu_mode)
                    .map_err(|e| SysError::Snapshot(format!("invalid MmuMode for {id}: {e}")))?;
                let chip = machine.chip_mut(id).ok_or(SysError::UnknownChip(id))?;
                let space = chip.default_space();
                let restored_pages = pages_by_chip.get(&id);
                let allocated_pfns = chip.emu().mmu().non_zero_mapped_pfns_in_space(space);
                // Ensure every snapshot RAM window is mapped and collect stale non-zero pages.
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
                            let has_snap =
                                restored_pages.is_some_and(|m| m.contains_key(&(space, pfn)));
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
                let parts = ChipStateParts { frame, mode };
                chip.import_v4_frame(parts)?;
            }

            for name in smmu_names {
                let bytes = self.smmus.get(&name).ok_or_else(|| {
                    SysError::Snapshot(format!("missing v4 frame for SMMU `{name}`"))
                })?;
                if let Some(smmu) = machine.smmu_mut(&name) {
                    smmu.restore_bytes(bytes).map_err(SysError::Snapshot)?;
                }
            }
            for name in iommu_names {
                if let Some(iommu) = machine.iommu_mut(&name) {
                    if let Some(bytes) = self.iommus.get(&name) {
                        iommu.restore_bytes(bytes).map_err(SysError::Snapshot)?;
                    } else {
                        iommu.reset()?;
                    }
                }
            }
            if let Some(fw) = machine.fabric_firewall() {
                if let Some(ref fw_bytes) = self.fabric_firewall {
                    fw.restore_bytes(fw_bytes).map_err(SysError::Snapshot)?;
                } else {
                    fw.reset();
                }
            }
            for name in shared_names {
                if let Some(region) = machine.shared_ram(&name) {
                    if let Some(sram_snap) = decoded_shared.get(&name) {
                        region.restore(sram_snap)?;
                    } else {
                        let empty =
                            SharedRamRegion::with_perm(region.size(), region.default_perm())
                                .snapshot();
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
            machine.set_paused_state(self.paused, self.paused_chips.clone());
            *machine.fidelity_recorder_mut() = self.fidelity.clone();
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
        validate_flags(flags)?;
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

        let payload = &bytes[HEADER_LEN..body_end];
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
                .ok_or_else(|| {
                    SysError::Snapshot(format!("MEMUSNP1 frame {idx} body truncated"))
                })?;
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
                    let chip_ram = validate_chip_frame(&chip)?;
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

        Ok(Self {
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

    /// Atomically write this `MEMUSNP1` v4 snapshot to `path` (host targets only), rejecting
    /// symlinks and non-regular destinations.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_file(&self, path: &std::path::Path) -> Result<(), SysError> {
        let bytes = self.to_bytes()?;
        crate::snapshot_io::write_snapshot_atomic(path, &bytes)
    }

    /// Read, regular-file & size-check (`<= MAX_SNAPSHOT_BYTES`), and decode a `MEMUSNP1` v4
    /// snapshot from `path` (host targets only).
    ///
    /// Rejects symlinks, device files (e.g. `/dev/zero`), and FIFOs, and bounds the read with
    /// `Read::take(MAX_SNAPSHOT_BYTES + 1)` so growing files cannot cause unbounded allocation.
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

fn validate_flags(flags: u32) -> Result<(), SysError> {
    if (flags & !MEMUSNP_FLAG_QUIESCED) != 0 {
        return Err(SysError::Snapshot(format!(
            "MEMUSNP1 reserved flag bits set: {flags:#x}"
        )));
    }
    Ok(())
}

/// Compute the half-open PFN range `[start_pfn, end_pfn)` covering `[base, base + size)`,
/// preserving the final page when `base + size == u64::MAX`.
fn pfn_range_for(base: u64, size: u64) -> Option<(u64, u64)> {
    if size == 0 {
        return None;
    }
    let start_pfn = base >> 12;
    let last_byte = base.saturating_add(size - 1);
    let end_pfn = (last_byte >> 12) + 1;
    Some((start_pfn, end_pfn))
}

fn validate_chip_frame(frame: &ChipFrameV4) -> Result<u64, SysError> {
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
        if size == 0 || size > MAX_TOTAL_RAM_BYTES {
            return Err(SysError::Snapshot(format!(
                "invalid ram_range ({base:#x}, {size:#x})"
            )));
        }
        total = total
            .checked_add(size)
            .filter(|&t| t <= MAX_TOTAL_RAM_BYTES)
            .ok_or_else(|| {
                SysError::Snapshot(format!(
                    "chip {} ram_ranges exceed cumulative limit {MAX_TOTAL_RAM_BYTES}",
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
