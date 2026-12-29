// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared IOMMU MMIO write-privilege gate and SMMUv3 guest-RAM table/ring helpers.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::iommu::{
    ContextDescriptor, SmmuCommand, SmmuEvent, SmmuEventKind, StreamConfig, StreamTableEntry,
};
use crate::mmu::{
    Aarch64Vmsa, AddressTranslator, Granule, PhysMem, TranslateRequest, TranslationFaultKind,
    TranslationPerms, TranslationResult,
};
use crate::trust::{AccessKind, BusTxn, SecurityState, security_dominates};

const CMDQ_CFGI_STE: u8 = 0x03;
const CMDQ_CFGI_ALL: u8 = 0x04;
const CMDQ_TLBI_NH_ALL: u8 = 0x10;
const CMDQ_TLBI_S12_VMALL: u8 = 0x28;
const CMDQ_SYNC: u8 = 0x46;

const MAX_QUEUE_LOG2SIZE: u32 = 20;
const MAX_CMDQ_BATCH: usize = 65_536;

/// Reusable MMIO write privilege and security gate shared across IOMMU and firewall models.
///
/// Defaults to requiring supervisor privilege (`priv_level >= 1`) in `NonSecure` or higher
/// while permitting supervisor writes to designated maintenance registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IommuMmioGate {
    /// Minimum architectural security domain required for configuration writes.
    pub required_security: SecurityState,
    /// Minimum privilege level required for configuration writes (`1` = supervisor/EL1).
    pub min_priv_level: u8,
    /// When `true`, supervisor callers (`priv_level >= 1`) in a security domain dominating
    /// `required_security` may write maintenance registers (such as TLB invalidation, `CMDQ_PROD`,
    /// `EVENTQ_CONS`, or RW1C status bits) even when configuration registers require a higher
    /// privilege level (such as `EL2`).
    pub supervisor_maint_allowed: bool,
}

impl Default for IommuMmioGate {
    fn default() -> Self {
        Self {
            required_security: SecurityState::NonSecure,
            min_priv_level: 1,
            supervisor_maint_allowed: true,
        }
    }
}

impl IommuMmioGate {
    /// Lock configuration writes to hypervisor privilege (`EL2`, `priv_level >= 2`).
    #[must_use]
    pub const fn locked_el2() -> Self {
        Self {
            required_security: SecurityState::NonSecure,
            min_priv_level: 2,
            supervisor_maint_allowed: true,
        }
    }

    /// Lock configuration writes to `Secure` (or `Root`) supervisor privilege.
    #[must_use]
    pub const fn locked_secure() -> Self {
        Self {
            required_security: SecurityState::Secure,
            min_priv_level: 1,
            supervisor_maint_allowed: true,
        }
    }

    /// Verify that `txn` is permitted to write MMIO address `addr` on `component`.
    pub fn check_write(
        &self,
        txn: &BusTxn,
        addr: u64,
        is_maint: bool,
        component: &str,
    ) -> Result<(), BusError> {
        let sec_ok = security_dominates(txn.security, self.required_security);
        if sec_ok
            && (txn.priv_level >= self.min_priv_level
                || (is_maint && self.supervisor_maint_allowed && txn.priv_level >= 1))
        {
            return Ok(());
        }
        Err(BusError::TrustViolation {
            addr,
            reason: format!(
                "{component} MMIO write denied for priv={} security={} (requires priv>={}, security={})",
                txn.priv_level, txn.security, self.min_priv_level, self.required_security
            ),
        })
    }
}

/// Fault returned while walking an SMMUv3 guest-RAM stream table or context descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmmuWalkError {
    /// Classification mapped into an [`SmmuEvent`].
    pub kind: SmmuEventKind,
    /// Human-readable diagnostic message.
    pub detail: String,
}

/// Batch of commands fetched from an SMMUv3 guest-RAM command queue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CmdqBatch {
    /// Maintenance commands requiring execution on the SMMU caches.
    pub commands: Vec<SmmuCommand>,
    /// Total 16-byte queue entries consumed (including `CMD_SYNC` and ignored opcodes).
    pub processed: usize,
    /// `true` if an unrecognized command opcode was encountered.
    pub unknown_opcode: bool,
}

/// Guest-RAM table and ring registers for an SMMUv3 bank (`STRTAB`, `CMDQ`, `EVENTQ`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmuRamTables {
    /// `STRTAB_BASE` register (64-byte aligned base in bits `[51:6]`).
    pub strtab_base: u64,
    /// `STRTAB_BASE_CFG` register (`FMT[17:16]`, `SPLIT[10:6]`, `LOG2SIZE[5:0]`).
    pub strtab_base_cfg: u32,
    /// `CMDQ_BASE` register (32-byte aligned base in bits `[51:5]`, `LOG2SIZE[4:0]`).
    pub cmdq_base: u64,
    /// `CMDQ_PROD` producer index with wrap bit.
    pub cmdq_prod: u32,
    /// `CMDQ_CONS` consumer index with wrap bit.
    pub cmdq_cons: u32,
    /// `EVENTQ_BASE` register (32-byte aligned base in bits `[51:5]`, `LOG2SIZE[4:0]`).
    pub eventq_base: u64,
    /// `EVENTQ_PROD` producer index with wrap bit.
    pub eventq_prod: u32,
    /// `EVENTQ_CONS` consumer index with wrap bit.
    pub eventq_cons: u32,
}

impl SmmuRamTables {
    /// Return the masked 64-byte-aligned stream-table base address.
    #[must_use]
    pub const fn strtab_base_addr(&self) -> u64 {
        self.strtab_base & 0x000f_ffff_ffff_ffc0
    }

    /// Return the masked 32-byte-aligned command-queue base address.
    #[must_use]
    pub const fn cmdq_base_addr(&self) -> u64 {
        self.cmdq_base & 0x000f_ffff_ffff_ffe0
    }

    /// Return `CMDQ_BASE.LOG2SIZE` (`[4:0]`).
    #[must_use]
    pub const fn cmdq_log2size(&self) -> u32 {
        (self.cmdq_base & 0x1f) as u32
    }

    /// Return the masked 32-byte-aligned event-queue base address.
    #[must_use]
    pub const fn eventq_base_addr(&self) -> u64 {
        self.eventq_base & 0x000f_ffff_ffff_ffe0
    }

    /// Return `EVENTQ_BASE.LOG2SIZE` (`[4:0]`).
    #[must_use]
    pub const fn eventq_log2size(&self) -> u32 {
        (self.eventq_base & 0x1f) as u32
    }

    /// Walk guest RAM `STRTAB -> STE -> CD` for `stream_id` (1-level linear or 2-level) using
    /// `SecurityState::NonSecure` for nested CD walks.
    pub fn walk_strtab(
        &self,
        stream_id: u32,
        mem: &mut dyn PhysMem,
    ) -> Result<StreamTableEntry, SmmuWalkError> {
        self.walk_strtab_with_security(stream_id, SecurityState::NonSecure, mem)
    }

    /// Walk guest RAM `STRTAB -> STE -> CD` for `stream_id` using `security` for nested CD walks.
    pub fn walk_strtab_with_security(
        &self,
        stream_id: u32,
        security: SecurityState,
        mem: &mut dyn PhysMem,
    ) -> Result<StreamTableEntry, SmmuWalkError> {
        walk_strtab_raw(
            self.strtab_base,
            self.strtab_base_cfg,
            stream_id,
            security,
            mem,
        )
    }

    /// Drain pending 16-byte commands from guest-RAM `CMDQ` between `cmdq_cons` and `cmdq_prod`.
    pub fn fetch_cmdq(&mut self, mem: &mut dyn PhysMem) -> CmdqBatch {
        fetch_cmdq_raw(self.cmdq_base, self.cmdq_prod, &mut self.cmdq_cons, mem)
    }

    /// Append one 32-byte event record to guest-RAM `EVENTQ` if configured and non-full.
    pub fn push_event_ram(&mut self, ev: &SmmuEvent, mem: &mut dyn PhysMem) -> bool {
        push_event_raw(
            self.eventq_base,
            self.eventq_cons,
            &mut self.eventq_prod,
            ev,
            mem,
        )
    }

    /// Read a bank-relative `STRTAB`/`CMDQ`/`EVENTQ` register (`0x0080..=0x00ac`).
    #[must_use]
    pub const fn read_reg(&self, offset: u64) -> Option<u64> {
        match offset {
            0x0080 => Some(self.strtab_base),
            0x0084 => Some(self.strtab_base >> 32),
            0x0088 => Some(self.strtab_base_cfg as u64),
            0x0090 => Some(self.cmdq_base),
            0x0094 => Some(self.cmdq_base >> 32),
            0x0098 => Some(self.cmdq_prod as u64),
            0x009c => Some(self.cmdq_cons as u64),
            0x00a0 => Some(self.eventq_base),
            0x00a4 => Some(self.eventq_base >> 32),
            0x00a8 => Some(self.eventq_prod as u64),
            0x00ac => Some(self.eventq_cons as u64),
            _ => None,
        }
    }

    /// Write a bank-relative `STRTAB`/`CMDQ`/`EVENTQ` register (`0x0080..=0x00ac`).
    pub fn write_reg(&mut self, offset: u64, data: &[u8]) -> bool {
        match offset {
            0x0080 => self.strtab_base = merge_u64(self.strtab_base, data),
            0x0084 => self.strtab_base = set_hi32(self.strtab_base, data),
            0x0088 => self.strtab_base_cfg = read_le_u32(data),
            0x0090 => self.cmdq_base = merge_u64(self.cmdq_base, data),
            0x0094 => self.cmdq_base = set_hi32(self.cmdq_base, data),
            0x0098 => self.cmdq_prod = read_le_u32(data),
            0x009c => self.cmdq_cons = read_le_u32(data),
            0x00a0 => self.eventq_base = merge_u64(self.eventq_base, data),
            0x00a4 => self.eventq_base = set_hi32(self.eventq_base, data),
            0x00a8 => self.eventq_prod = read_le_u32(data),
            0x00ac => self.eventq_cons = read_le_u32(data),
            _ => return false,
        }
        true
    }
}

/// Secure-world MMIO register bank for [`crate::iommu::SmmuV3`] (mapped at `0x8000` base).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmuSecureBank {
    /// `S_CR0` Secure control register (`0x8020`, mirrored at `S_CR0ACK` `0x8024`).
    pub s_cr0: u32,
    /// `S_STRTAB_BASE` (`0x8080`/`0x8084`).
    pub s_strtab_base: u64,
    /// `S_STRTAB_BASE_CFG` (`0x8088`).
    pub s_strtab_base_cfg: u32,
    /// `S_CMDQ_BASE` (`0x8090`/`0x8094`).
    pub s_cmdq_base: u64,
    /// `S_CMDQ_PROD` (`0x8098`).
    pub s_cmdq_prod: u32,
    /// `S_CMDQ_CONS` (`0x809c`).
    pub s_cmdq_cons: u32,
    /// `S_EVENTQ_BASE` (`0x80a0`/`0x80a4`).
    pub s_eventq_base: u64,
    /// `S_EVENTQ_PROD` (`0x80a8`).
    pub s_eventq_prod: u32,
    /// `S_EVENTQ_CONS` (`0x80ac`).
    pub s_eventq_cons: u32,
    /// Set to `true` once `S_INIT.INV_ALL` (`0x803c` bit 0) has been triggered.
    pub s_init_done: bool,
}

impl SmmuSecureBank {
    /// Walk the Secure stream table for `stream_id` using `SecurityState::Secure` for nested CD walks.
    pub fn walk_strtab(
        &self,
        stream_id: u32,
        mem: &mut dyn PhysMem,
    ) -> Result<StreamTableEntry, SmmuWalkError> {
        self.walk_strtab_with_security(stream_id, SecurityState::Secure, mem)
    }

    /// Walk the Secure stream table for `stream_id` using `security` for nested CD walks.
    pub fn walk_strtab_with_security(
        &self,
        stream_id: u32,
        security: SecurityState,
        mem: &mut dyn PhysMem,
    ) -> Result<StreamTableEntry, SmmuWalkError> {
        walk_strtab_raw(
            self.s_strtab_base,
            self.s_strtab_base_cfg,
            stream_id,
            security,
            mem,
        )
    }

    /// Drain pending commands from the Secure command queue.
    pub fn fetch_cmdq(&mut self, mem: &mut dyn PhysMem) -> CmdqBatch {
        fetch_cmdq_raw(
            self.s_cmdq_base,
            self.s_cmdq_prod,
            &mut self.s_cmdq_cons,
            mem,
        )
    }

    /// Read a Secure-bank register at `offset` (relative to `0x8000`).
    #[must_use]
    pub const fn read_reg(&self, rel: u64) -> u64 {
        match rel {
            0x0000 => (1 << 27) | (1 << 25) | 0b11, // S_IDR0
            0x0004 => (1 << 31) | 0x0000_0008,      // S_IDR1: SECURE_IMPL | SIDSIZE=8
            0x0020 | 0x0024 => self.s_cr0 as u64,   // S_CR0 / S_CR0ACK
            0x003c => 0,                            // S_INIT auto-clears after completion
            0x0080 => self.s_strtab_base,
            0x0084 => self.s_strtab_base >> 32,
            0x0088 => self.s_strtab_base_cfg as u64,
            0x0090 => self.s_cmdq_base,
            0x0094 => self.s_cmdq_base >> 32,
            0x0098 => self.s_cmdq_prod as u64,
            0x009c => self.s_cmdq_cons as u64,
            0x00a0 => self.s_eventq_base,
            0x00a4 => self.s_eventq_base >> 32,
            0x00a8 => self.s_eventq_prod as u64,
            0x00ac => self.s_eventq_cons as u64,
            _ => 0,
        }
    }

    /// Write a Secure-bank register at `rel` (`offset - 0x8000`).
    ///
    /// Returns `true` when `S_INIT.INV_ALL` (`0x803c` bit 0) was written and caches must be flushed.
    pub fn write_reg(&mut self, rel: u64, data: &[u8]) -> bool {
        match rel {
            0x0020 => self.s_cr0 = read_le_u32(data),
            0x003c => {
                if (read_le_u32(data) & 1) != 0 {
                    self.s_init_done = true;
                    return true;
                }
            }
            0x0080 => self.s_strtab_base = merge_u64(self.s_strtab_base, data),
            0x0084 => self.s_strtab_base = set_hi32(self.s_strtab_base, data),
            0x0088 => self.s_strtab_base_cfg = read_le_u32(data),
            0x0090 => self.s_cmdq_base = merge_u64(self.s_cmdq_base, data),
            0x0094 => self.s_cmdq_base = set_hi32(self.s_cmdq_base, data),
            0x0098 => self.s_cmdq_prod = read_le_u32(data),
            0x009c => self.s_cmdq_cons = read_le_u32(data),
            0x00a0 => self.s_eventq_base = merge_u64(self.s_eventq_base, data),
            0x00a4 => self.s_eventq_base = set_hi32(self.s_eventq_base, data),
            0x00a8 => self.s_eventq_prod = read_le_u32(data),
            0x00ac => self.s_eventq_cons = read_le_u32(data),
            _ => {}
        }
        false
    }
}

/// Cached SMMUv3 IOTLB entry (keyed by `(stream_id, security, iova_base >> 12)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IotlbEntry {
    pub(crate) iova_base: u64,
    pub(crate) pa_base: u64,
    pub(crate) page_size: u64,
    pub(crate) perms: TranslationPerms,
    pub(crate) security: SecurityState,
    pub(crate) vmid: u16,
    /// `true` only for pure Stage-2 entries (preserved by `TLBI_NH_ALL`); `false` for Stage-1 and
    /// nested combined Stage-1+2 entries.
    pub(crate) is_stage2: bool,
}

/// Look up an existing IOTLB entry covering `(stream_id, security, iova)` across supported spans.
pub(crate) fn lookup_iotlb(
    iotlb: &BTreeMap<(u32, SecurityState, u64), IotlbEntry>,
    stream_id: u32,
    security: SecurityState,
    iova: u64,
) -> Option<IotlbEntry> {
    const SHIFTS: [u32; 7] = [12, 14, 16, 21, 25, 29, 30];
    for shift in SHIFTS {
        let base_vpn = (iova & !((1u64 << shift) - 1)) >> 12;
        if let Some(&entry) = iotlb.get(&(stream_id, security, base_vpn))
            && entry.page_size == (1u64 << shift)
        {
            return Some(entry);
        }
    }
    None
}

/// Validate permissions for an IOTLB hit and build its [`TranslationResult`].
pub(crate) fn check_iotlb_hit(
    entry: IotlbEntry,
    iova: u64,
    is_write: bool,
) -> Result<TranslationResult, SmmuWalkError> {
    if is_write && !entry.perms.contains(TranslationPerms::WRITE) {
        return Err(walk_err(
            SmmuEventKind::PermissionFault,
            "IOTLB denied DMA write to read-only page",
        ));
    }
    if !is_write && !entry.perms.contains(TranslationPerms::READ) {
        return Err(walk_err(
            SmmuEventKind::PermissionFault,
            "IOTLB denied DMA read",
        ));
    }
    Ok(TranslationResult {
        paddr: entry.pa_base | (iova & (entry.page_size - 1)),
        perms: entry.perms,
        security: entry.security,
        page_size: entry.page_size,
        global: true,
    })
}

/// Mutable register state passed to the SMMUv3 MMIO write helper.
pub(crate) struct SmmuMmioRegs<'a> {
    pub(crate) name: &'a str,
    pub(crate) enabled: &'a mut bool,
    pub(crate) cr0: &'a mut u32,
    pub(crate) cr2: &'a mut u32,
    pub(crate) gerrorn: &'a mut u32,
    pub(crate) mmio_gate: IommuMmioGate,
    pub(crate) ram_tables: &'a mut SmmuRamTables,
    pub(crate) secure_bank: &'a mut SmmuSecureBank,
}

/// Read-only register snapshot passed to [`smmu_mmio_read`].
pub(crate) struct SmmuMmioReadView<'a> {
    pub(crate) cr0: u32,
    pub(crate) cr2: u32,
    pub(crate) gerror: u32,
    pub(crate) gerrorn: u32,
    pub(crate) event_len: usize,
    pub(crate) ram_tables: &'a SmmuRamTables,
    pub(crate) secure_bank: &'a SmmuSecureBank,
}

/// Read an SMMUv3 MMIO register across Non-Secure and Secure (`0x8000+`) banks.
pub(crate) fn smmu_mmio_read(
    view: SmmuMmioReadView<'_>,
    offset: u64,
    txn: &BusTxn,
    buf: &mut [u8],
) {
    let val = if let Some(rel) = offset.checked_sub(0x8000) {
        if matches!(txn.security, SecurityState::Secure | SecurityState::Root) {
            view.secure_bank.read_reg(rel)
        } else {
            0
        }
    } else {
        match offset {
            0x0000 => (1 << 27) | (1 << 25) | 0b11,
            0x0004 => 0x0000_0008,
            0x0020 | 0x0024 => u64::from(view.cr0),
            0x0028 => u64::from(view.cr2),
            0x0060 => u64::from(view.gerror),
            0x0064 => u64::from(view.gerrorn),
            0x00a8 if view.ram_tables.eventq_base_addr() == 0 => view.event_len as u64,
            _ => view.ram_tables.read_reg(offset).unwrap_or(0),
        }
    };
    write_le_u64(val, buf);
}

/// Write an SMMUv3 MMIO register; returns `Ok(true)` if `S_INIT.INV_ALL` triggered a flush.
pub(crate) fn smmu_mmio_write(
    regs: SmmuMmioRegs<'_>,
    offset: u64,
    txn: &BusTxn,
    data: &[u8],
) -> Result<bool, BusError> {
    if let Some(rel) = offset.checked_sub(0x8000) {
        if !matches!(txn.security, SecurityState::Secure | SecurityState::Root)
            || txn.priv_level < 1
        {
            return Err(BusError::TrustViolation {
                addr: txn.addr,
                reason: format!(
                    "{} Secure bank write requires Secure/Root priv>=1 (got {} priv={})",
                    regs.name, txn.security, txn.priv_level
                ),
            });
        }
        return Ok(regs.secure_bank.write_reg(rel, data));
    }
    let is_maint = matches!(offset, 0x0064 | 0x0098 | 0x00ac);
    regs.mmio_gate
        .check_write(txn, txn.addr, is_maint, regs.name)?;
    match offset {
        0x0020 => {
            let val = read_le_u32(data);
            *regs.cr0 = val;
            *regs.enabled = (val & 1) != 0;
        }
        0x0028 => *regs.cr2 = read_le_u32(data),
        0x0064 => *regs.gerrorn = read_le_u32(data),
        _ => {
            let _handled = regs.ram_tables.write_reg(offset, data);
        }
    }
    Ok(false)
}

/// Security scope limiting which cached STEs and IOTLB entries an SMMU command may invalidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CmdScope {
    /// Commands submitted through the Non-Secure `CMDQ`.
    NonSecure,
    /// Commands submitted through the Secure `S_CMDQ`.
    Secure,
    /// Host-initiated maintenance or `S_INIT.INV_ALL` (all security domains).
    All,
}

impl CmdScope {
    pub(crate) const fn matches_security(self, sec: SecurityState) -> bool {
        match self {
            Self::All => true,
            Self::NonSecure => matches!(sec, SecurityState::NonSecure),
            Self::Secure => matches!(sec, SecurityState::Secure | SecurityState::Root),
        }
    }

    pub(crate) const fn matches_bank(self, is_secure_bank: bool) -> bool {
        match self {
            Self::All => true,
            Self::NonSecure => !is_secure_bank,
            Self::Secure => is_secure_bank,
        }
    }
}

/// Flush queued fault events into guest-RAM `EVENTQ`, returning the number of events written.
pub(crate) fn flush_events_ram(
    ram_tables: &mut SmmuRamTables,
    events: &mut VecDeque<SmmuEvent>,
    mem: &mut dyn PhysMem,
) -> usize {
    let mut written = 0usize;
    while let Some(ev) = events.front() {
        if !ram_tables.push_event_ram(ev, mem) {
            break;
        }
        let _popped = events.pop_front();
        written += 1;
    }
    written
}

/// Resolve and translate a stream through `streams` or guest-RAM `STRTAB`/`ram_streams`.
pub(crate) fn resolve_and_translate(
    streams: &mut BTreeMap<u32, StreamTableEntry>,
    ram_streams: &mut BTreeMap<(bool, u32), StreamTableEntry>,
    ram_tables: &SmmuRamTables,
    secure_bank: &SmmuSecureBank,
    req: SmmuTranslateReq,
    mem: &mut dyn PhysMem,
) -> Result<SteTranslation, SmmuWalkError> {
    if let Some(ste) = streams.get_mut(&req.stream_id) {
        return translate_with_ste(
            ste,
            req.stream_id,
            req.iova,
            req.is_write,
            req.security,
            mem,
        );
    }
    let use_secure = matches!(req.security, SecurityState::Secure | SecurityState::Root)
        && secure_bank.s_strtab_base != 0;
    if !use_secure && ram_tables.strtab_base == 0 {
        return Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            format!("no STE configured for stream_id {}", req.stream_id),
        ));
    }
    let key = (use_secure, req.stream_id);
    if let std::collections::btree_map::Entry::Vacant(slot) = ram_streams.entry(key) {
        let walked = if use_secure {
            secure_bank.walk_strtab_with_security(req.stream_id, req.security, mem)?
        } else {
            ram_tables.walk_strtab_with_security(req.stream_id, req.security, mem)?
        };
        let _inserted = slot.insert(walked);
    }
    match ram_streams.get_mut(&key) {
        Some(ste) => translate_with_ste(
            ste,
            req.stream_id,
            req.iova,
            req.is_write,
            req.security,
            mem,
        ),
        None => Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            format!("no STE configured for stream_id {}", req.stream_id),
        )),
    }
}

/// Packed translation request passed to [`resolve_and_translate`].
#[derive(Clone, Copy)]
pub(crate) struct SmmuTranslateReq {
    pub(crate) stream_id: u32,
    pub(crate) iova: u64,
    pub(crate) is_write: bool,
    pub(crate) security: SecurityState,
}

/// Flush any underlying VMSA TLB inside `ste` (optionally limited to Stage-1/Nested and `scope`).
pub(crate) fn flush_ste_tlb(ste: &mut StreamTableEntry, stage1_only: bool, scope: CmdScope) {
    let flush = |v: &mut Aarch64Vmsa| match scope {
        CmdScope::All => v.tlbi_all(),
        CmdScope::NonSecure | CmdScope::Secure => {
            v.tlbi_matching_security(|s| scope.matches_security(s));
        }
    };
    match &mut ste.config {
        StreamConfig::Stage1(v) | StreamConfig::Nested(v) => flush(v),
        StreamConfig::Stage2(v) if !stage1_only => flush(v),
        StreamConfig::Stage2(_) | StreamConfig::Abort | StreamConfig::Bypass => {}
    }
}

/// Output of translating one address through a resolved [`StreamTableEntry`].
pub(crate) struct SteTranslation {
    pub(crate) result: TranslationResult,
    pub(crate) vmid: u16,
    pub(crate) is_stage2: bool,
    pub(crate) cacheable: bool,
}

/// Translate `(iova, is_write, security)` using `ste` against `mem`.
pub(crate) fn translate_with_ste(
    ste: &mut StreamTableEntry,
    stream_id: u32,
    iova: u64,
    is_write: bool,
    security: SecurityState,
    mem: &mut dyn PhysMem,
) -> Result<SteTranslation, SmmuWalkError> {
    if !ste.valid {
        return Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            format!("STE invalid for stream_id {stream_id}"),
        ));
    }
    let vmid = ste.vmid;
    let req = TranslateRequest {
        vaddr: iova,
        kind: if is_write {
            AccessKind::DmaWrite
        } else {
            AccessKind::DmaRead
        },
        priv_level: 1,
        security,
    };
    let (res, is_stage2) = match &mut ste.config {
        StreamConfig::Abort => {
            return Err(walk_err(SmmuEventKind::SteAbort, "STE configured to Abort"));
        }
        StreamConfig::Bypass => {
            return Ok(SteTranslation {
                result: TranslationResult {
                    paddr: iova,
                    perms: TranslationPerms::READ | TranslationPerms::WRITE,
                    security,
                    page_size: 4096,
                    global: true,
                },
                vmid,
                is_stage2: false,
                cacheable: false,
            });
        }
        StreamConfig::Stage1(vmsa) => {
            if ste.cd.is_some_and(|cd| !cd.valid) {
                return Err(walk_err(
                    SmmuEventKind::BadCd,
                    "context descriptor marked invalid",
                ));
            }
            vmsa.s1_enabled = true;
            vmsa.s2_enabled = false;
            (vmsa.translate(req, mem), false)
        }
        StreamConfig::Stage2(vmsa) => {
            vmsa.s1_enabled = false;
            vmsa.s2_enabled = true;
            (vmsa.translate(req, mem), true)
        }
        StreamConfig::Nested(vmsa) => {
            if ste.cd.is_some_and(|cd| !cd.valid) {
                return Err(walk_err(
                    SmmuEventKind::BadCd,
                    "context descriptor marked invalid",
                ));
            }
            vmsa.s1_enabled = true;
            vmsa.s2_enabled = true;
            (vmsa.translate(req, mem), false)
        }
    };
    match res {
        Ok(result) => Ok(SteTranslation {
            result,
            vmid,
            is_stage2,
            cacheable: true,
        }),
        Err(fault) => {
            let kind = match fault.kind {
                TranslationFaultKind::PermissionDenied => SmmuEventKind::PermissionFault,
                TranslationFaultKind::Stage2Fault if fault.detail.contains("permission") => {
                    SmmuEventKind::PermissionFault
                }
                TranslationFaultKind::AccessFlag => SmmuEventKind::AccessFault,
                TranslationFaultKind::ExternalAbort => SmmuEventKind::ExternalAbort,
                _ => SmmuEventKind::TranslationFault,
            };
            Err(walk_err(kind, fault.detail))
        }
    }
}

/// Read up to 4 little-endian bytes, zero-padded.
#[must_use]
pub(crate) fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    let n = data.len().min(4);
    raw[..n].copy_from_slice(&data[..n]);
    u32::from_le_bytes(raw)
}

/// Write a little-endian `u64` into `buf` (truncating or zero-padding to `buf.len()`).
pub(crate) fn write_le_u64(val: u64, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    let n = buf.len().min(8);
    buf[..n].copy_from_slice(&raw[..n]);
    if n < buf.len() {
        buf[n..].fill(0);
    }
}

fn merge_u64(cur: u64, data: &[u8]) -> u64 {
    if data.len() >= 8 {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&data[..8]);
        u64::from_le_bytes(raw)
    } else {
        (cur & 0xffff_ffff_0000_0000) | u64::from(read_le_u32(data))
    }
}

fn set_hi32(cur: u64, data: &[u8]) -> u64 {
    (cur & 0xffff_ffff) | (u64::from(read_le_u32(data)) << 32)
}

fn walk_err(kind: SmmuEventKind, detail: impl Into<String>) -> SmmuWalkError {
    SmmuWalkError {
        kind,
        detail: detail.into(),
    }
}

fn walk_strtab_raw(
    strtab_base: u64,
    cfg: u32,
    stream_id: u32,
    security: SecurityState,
    mem: &mut dyn PhysMem,
) -> Result<StreamTableEntry, SmmuWalkError> {
    let base = strtab_base & 0x000f_ffff_ffff_ffc0;
    if base == 0 {
        return Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            "STRTAB_BASE is zero",
        ));
    }
    let log2size = cfg & 0x3f;
    if log2size < 32 && u64::from(stream_id) >= (1u64 << log2size) {
        return Err(walk_err(
            SmmuEventKind::BadStreamId,
            format!("stream_id {stream_id} exceeds STRTAB LOG2SIZE {log2size}"),
        ));
    }
    let fmt = (cfg >> 16) & 0b11;
    let ste_pa = match fmt {
        0 => base
            .checked_add(u64::from(stream_id) * 64)
            .ok_or_else(|| walk_err(SmmuEventKind::AddressOverflow, "STE address overflow"))?,
        1 => {
            let split = (cfg >> 6) & 0x1f;
            if split == 0 || split > 24 {
                return Err(walk_err(
                    SmmuEventKind::UnconfiguredStream,
                    format!("invalid 2-level STRTAB SPLIT {split}"),
                ));
            }
            let l1_idx = u64::from(stream_id >> split);
            let l2_idx = u64::from(stream_id & ((1u32 << split) - 1));
            let l1_pa = base.checked_add(l1_idx * 8).ok_or_else(|| {
                walk_err(SmmuEventKind::AddressOverflow, "L1STD address overflow")
            })?;
            let l1std = mem
                .read_u64_le(l1_pa)
                .map_err(|e| walk_err(SmmuEventKind::ExternalAbort, e))?;
            let span = (l1std & 0x1f) as u32;
            if span == 0 {
                return Err(walk_err(
                    SmmuEventKind::UnconfiguredStream,
                    format!("L1STD span=0 for stream_id {stream_id}"),
                ));
            }
            let l2_entries = 1u64 << (span - 1).min(31);
            if l2_idx >= l2_entries {
                return Err(walk_err(
                    SmmuEventKind::UnconfiguredStream,
                    format!("L2 STE index {l2_idx} exceeds span {l2_entries}"),
                ));
            }
            let l2_base = l1std & 0x000f_ffff_ffff_ffc0;
            l2_base.checked_add(l2_idx * 64).ok_or_else(|| {
                walk_err(SmmuEventKind::AddressOverflow, "L2 STE address overflow")
            })?
        }
        other => {
            return Err(walk_err(
                SmmuEventKind::UnconfiguredStream,
                format!("reserved STRTAB_BASE_CFG.FMT {other}"),
            ));
        }
    };
    decode_ste(ste_pa, stream_id, security, mem)
}

fn decode_ste(
    ste_pa: u64,
    stream_id: u32,
    security: SecurityState,
    mem: &mut dyn PhysMem,
) -> Result<StreamTableEntry, SmmuWalkError> {
    let mut raw = [0u8; 64];
    mem.read_phys(ste_pa, &mut raw)
        .map_err(|e| walk_err(SmmuEventKind::ExternalAbort, e))?;
    let dw = |i: usize| -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&raw[i * 8..(i + 1) * 8]);
        u64::from_le_bytes(b)
    };
    let dw0 = dw(0);
    if (dw0 & 1) == 0 {
        return Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            format!("STE invalid (V=0) for stream_id {stream_id}"),
        ));
    }
    let cfg = (dw0 >> 1) & 0b111;
    let cd_ptr = dw0 & 0x000f_ffff_ffff_ffc0;
    let dw2 = dw(2);
    let dw3 = dw(3);
    let vmid = (dw2 & 0xffff) as u16;
    match cfg {
        0b000 => Ok(StreamTableEntry::abort()),
        0b100 => Ok(StreamTableEntry::bypass()),
        0b101 => {
            let (cd, affd) = decode_cd(cd_ptr, mem)?;
            let mut ste = StreamTableEntry::from_cd(cd);
            if let StreamConfig::Stage1(vmsa) = &mut ste.config {
                vmsa.check_af = !affd;
            }
            ste.vmid = vmid;
            Ok(ste)
        }
        0b110 => {
            let vmsa = build_stage2_vmsa(vmid, dw2, dw3)?;
            Ok(StreamTableEntry {
                config: StreamConfig::Stage2(Box::new(vmsa)),
                cd: None,
                vmid,
                valid: true,
            })
        }
        0b111 => {
            let mut vmsa = build_stage2_vmsa(vmid, dw2, dw3)?;
            vmsa.s1_enabled = false;
            let cd_req = TranslateRequest {
                vaddr: cd_ptr,
                kind: AccessKind::DmaRead,
                priv_level: 1,
                security,
            };
            let cd_pa = vmsa
                .translate(cd_req, mem)
                .map_err(|f| walk_err(SmmuEventKind::TranslationFault, f.detail))?
                .paddr;
            let (cd, affd) = decode_cd(cd_pa, mem)?;
            vmsa.configure_stage1(cd.ttbr0 | (u64::from(cd.asid) << 48), cd.t0sz, cd.granule);
            vmsa.asid = cd.asid;
            vmsa.check_af = vmsa.check_af && !affd;
            Ok(StreamTableEntry {
                config: StreamConfig::Nested(Box::new(vmsa)),
                cd: Some(cd),
                vmid,
                valid: true,
            })
        }
        other => Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            format!("reserved STE.Config {other:#b} for stream_id {stream_id}"),
        )),
    }
}

fn build_stage2_vmsa(vmid: u16, dw2: u64, dw3: u64) -> Result<Aarch64Vmsa, SmmuWalkError> {
    let s2t0sz = ((dw2 >> 32) & 0x3f) as u8;
    if !(16..=39).contains(&s2t0sz) {
        return Err(walk_err(
            SmmuEventKind::UnconfiguredStream,
            format!("invalid STE S2T0SZ {s2t0sz}"),
        ));
    }
    let s2sl0 = ((dw2 >> 38) & 0b11) as u8;
    let granule = decode_granule((dw2 >> 44) & 0b11)
        .ok_or_else(|| walk_err(SmmuEventKind::UnconfiguredStream, "reserved STE S2TG"))?;
    let s2ttb = dw3 & 0x000f_ffff_ffff_fff0;
    let mut vmsa = Aarch64Vmsa::new();
    vmsa.configure_stage2(s2ttb | (u64::from(vmid) << 48), s2t0sz, granule, s2sl0);
    vmsa.vmid = vmid;
    vmsa.check_af = (dw2 & (1 << 54)) == 0;
    Ok(vmsa)
}

fn decode_cd(
    cd_pa: u64,
    mem: &mut dyn PhysMem,
) -> Result<(ContextDescriptor, bool), SmmuWalkError> {
    if cd_pa == 0 {
        return Err(walk_err(SmmuEventKind::BadCd, "CD pointer is zero"));
    }
    let cd0 = mem
        .read_u64_le(cd_pa)
        .map_err(|e| walk_err(SmmuEventKind::ExternalAbort, e))?;
    let cd1_pa = cd_pa
        .checked_add(8)
        .ok_or_else(|| walk_err(SmmuEventKind::AddressOverflow, "CD address overflow"))?;
    let cd1 = mem
        .read_u64_le(cd1_pa)
        .map_err(|e| walk_err(SmmuEventKind::ExternalAbort, e))?;
    if (cd0 & (1 << 31)) == 0 {
        return Err(walk_err(SmmuEventKind::BadCd, "CD invalid (V=0)"));
    }
    let t0sz = (cd0 & 0x3f) as u8;
    if !(16..=39).contains(&t0sz) {
        return Err(walk_err(
            SmmuEventKind::BadCd,
            format!("invalid CD T0SZ {t0sz}"),
        ));
    }
    let granule = decode_granule((cd0 >> 6) & 0b11)
        .ok_or_else(|| walk_err(SmmuEventKind::BadCd, "reserved CD TG0"))?;
    let asid = (cd0 >> 48) as u16;
    let ttbr0 = cd1 & 0x000f_ffff_ffff_fff0;
    let affd = (cd0 & (1 << 46)) != 0;
    Ok((
        ContextDescriptor {
            asid,
            ttbr0,
            t0sz,
            granule,
            valid: true,
        },
        affd,
    ))
}

const fn decode_granule(tg: u64) -> Option<Granule> {
    match tg & 0b11 {
        0b00 => Some(Granule::Kb4),
        0b01 => Some(Granule::Kb64),
        0b10 => Some(Granule::Kb16),
        _ => None,
    }
}

fn fetch_cmdq_raw(cmdq_base: u64, prod: u32, cons: &mut u32, mem: &mut dyn PhysMem) -> CmdqBatch {
    let mut batch = CmdqBatch::default();
    let base = cmdq_base & 0x000f_ffff_ffff_ffe0;
    let log2size = (cmdq_base & 0x1f) as u32;
    if base == 0 || log2size > MAX_QUEUE_LOG2SIZE {
        return batch;
    }
    let size = 1u32 << log2size;
    let idx_mask = size - 1;
    let wrap_mask = (1u32 << (log2size + 1)) - 1;
    let cap = (size as usize).min(MAX_CMDQ_BATCH);
    while (*cons & wrap_mask) != (prod & wrap_mask) && batch.processed < cap {
        let idx = u64::from(*cons & idx_mask);
        let Some(entry_pa) = base.checked_add(idx * 16) else {
            break;
        };
        let w0 = match mem.read_u64_le(entry_pa) {
            Ok(v) => v,
            Err(_err) => break,
        };
        let opcode = (w0 & 0xff) as u8;
        match opcode {
            CMDQ_CFGI_STE => batch.commands.push(SmmuCommand::CfgiSte {
                stream_id: (w0 >> 32) as u32,
            }),
            CMDQ_CFGI_ALL => batch.commands.push(SmmuCommand::CfgiAll),
            CMDQ_TLBI_NH_ALL => batch.commands.push(SmmuCommand::TlbiNhAll),
            CMDQ_TLBI_S12_VMALL => batch.commands.push(SmmuCommand::TlbiS12Vmall {
                vmid: ((w0 >> 32) & 0xffff) as u16,
            }),
            CMDQ_SYNC => {}
            _ => batch.unknown_opcode = true,
        }
        *cons = cons.wrapping_add(1) & wrap_mask;
        batch.processed += 1;
    }
    batch
}

fn push_event_raw(
    eventq_base: u64,
    cons: u32,
    prod: &mut u32,
    ev: &SmmuEvent,
    mem: &mut dyn PhysMem,
) -> bool {
    let base = eventq_base & 0x000f_ffff_ffff_ffe0;
    let log2size = (eventq_base & 0x1f) as u32;
    if base == 0 || log2size > MAX_QUEUE_LOG2SIZE {
        return false;
    }
    let size = 1u32 << log2size;
    let idx_mask = size - 1;
    let wrap_mask = (1u32 << (log2size + 1)) - 1;
    let p = *prod & wrap_mask;
    let c = cons & wrap_mask;
    if (p & idx_mask) == (c & idx_mask) && (p & size) != (c & size) {
        return false;
    }
    let idx = u64::from(p & idx_mask);
    let Some(entry_pa) = base.checked_add(idx * 32) else {
        return false;
    };
    let code: u8 = match ev.kind {
        SmmuEventKind::BadStreamId => 0x02,
        SmmuEventKind::SteAbort => 0x03,
        SmmuEventKind::UnconfiguredStream => 0x04,
        SmmuEventKind::BadCd => 0x0a,
        SmmuEventKind::TranslationFault => 0x10,
        SmmuEventKind::AddressOverflow => 0x11,
        SmmuEventKind::AccessFault => 0x12,
        SmmuEventKind::PermissionFault => 0x13,
        SmmuEventKind::ExternalAbort => 0x14,
    };
    let w0 = u64::from(code) | (u64::from(ev.stream_id) << 32);
    let w1 = if ev.is_write { 0u64 } else { 1u64 << 33 };
    let mut rec = [0u8; 32];
    rec[0..8].copy_from_slice(&w0.to_le_bytes());
    rec[8..16].copy_from_slice(&w1.to_le_bytes());
    rec[16..24].copy_from_slice(&ev.iova.to_le_bytes());
    rec[24..32].copy_from_slice(&ev.seq.to_le_bytes());
    match mem.write_phys(entry_pa, &rec) {
        Ok(()) => {
            *prod = p.wrapping_add(1) & wrap_mask;
            true
        }
        Err(_err) => false,
    }
}
