//! Clean-room ARM SMMUv3 IOMMU model (`StreamID -> STE -> CD -> Stage-1/2`, IOTLB, CMDQ, EventQ).
//!
//! Reuses [`Aarch64Vmsa`] for Stage-1, Stage-2, and Nested page walks, caches translations
//! in a deterministic `BTreeMap` IOTLB, records faults in a bounded `EventQueue`, executes
//! `CMDQ` shootdowns (`TLBI_NH_ALL`, `TLBI_S12_VMALL`, `CFGI_STE`, `CFGI_ALL`), and gates
//! DMA reads/writes against rogue or unconfigured streams.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
pub use crate::iommu_walk::IommuMmioGate;
use crate::iommu_walk::{
    CmdScope, IotlbEntry, SmmuMmioReadView, SmmuMmioRegs, SmmuRamTables, SmmuSecureBank,
    SmmuTranslateReq, check_iotlb_hit, flush_events_ram, flush_ste_tlb, lookup_iotlb,
    resolve_and_translate, smmu_mmio_read, smmu_mmio_write,
};
use crate::mmu::{Aarch64Vmsa, Granule, PhysMem, TranslationPerms, TranslationResult};
use crate::trust::{BusTxn, SecurityState};

/// Default maximum `StreamID` accepted (inclusive).
pub const DEFAULT_MAX_STREAM_ID: u32 = 255;

/// Default bounded capacity of the SMMUv3 fault event queue.
pub const DEFAULT_EVENT_QUEUE_CAP: usize = 256;

/// Default MMIO aperture size of [`SmmuV3`] (`64 KiB`).
pub const SMMUV3_MMIO_SIZE: u64 = 0x1_0000;

/// Stage-1 Context Descriptor (`CD`) metadata paired with a [`StreamTableEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextDescriptor {
    /// Address space identifier for Stage-1 IOTLB tagging.
    pub asid: u16,
    /// Stage-1 `TTBR0` base physical/IPA address.
    pub ttbr0: u64,
    /// `T0SZ` (`16..=39`).
    pub t0sz: u8,
    /// Stage-1 translation granule.
    pub granule: Granule,
    /// `true` if the context descriptor is valid.
    pub valid: bool,
}

/// Stream Table Entry (`STE`) translation configuration mode.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamConfig {
    /// Reject all transactions from this stream with a fault event (fail-closed default).
    #[default]
    Abort,
    /// Identity-map all transactions without translation.
    Bypass,
    /// Stage-1 translation via [`Aarch64Vmsa`].
    Stage1(Box<Aarch64Vmsa>),
    /// Stage-2 translation via [`Aarch64Vmsa`].
    Stage2(Box<Aarch64Vmsa>),
    /// Nested Stage-1 + Stage-2 translation via [`Aarch64Vmsa`].
    Nested(Box<Aarch64Vmsa>),
}

/// Stream Table Entry (`STE`) keyed by `StreamID`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamTableEntry {
    /// Translation mode and underlying page-table state.
    pub config: StreamConfig,
    /// Optional Stage-1 Context Descriptor.
    pub cd: Option<ContextDescriptor>,
    /// Stage-2 VMID associated with this stream.
    pub vmid: u16,
    /// Whether this STE is valid/active (`false` aborts transactions).
    pub valid: bool,
}

impl StreamTableEntry {
    /// Construct an `Abort` STE.
    #[must_use]
    pub fn abort() -> Self {
        Self {
            config: StreamConfig::Abort,
            cd: None,
            vmid: 0,
            valid: true,
        }
    }

    /// Construct a `Bypass` STE.
    #[must_use]
    pub fn bypass() -> Self {
        Self {
            config: StreamConfig::Bypass,
            cd: None,
            vmid: 0,
            valid: true,
        }
    }

    /// Construct a `Stage1` STE from a [`ContextDescriptor`].
    #[must_use]
    pub fn from_cd(cd: ContextDescriptor) -> Self {
        let mut vmsa = Aarch64Vmsa::new();
        vmsa.configure_stage1(cd.ttbr0 | (u64::from(cd.asid) << 48), cd.t0sz, cd.granule);
        vmsa.asid = cd.asid;
        Self {
            config: StreamConfig::Stage1(Box::new(vmsa)),
            cd: Some(cd),
            vmid: 0,
            valid: true,
        }
    }
}

/// SMMUv3 Command Queue (`CMDQ`) maintenance operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmmuCommand {
    /// Invalidate all non-hyp Stage-1 IOTLB entries (`CMD_TLBI_NH_ALL`).
    TlbiNhAll,
    /// Invalidate all Stage-1 and Stage-2 IOTLB entries for `vmid` (`CMD_TLBI_S12_VMALL`).
    TlbiS12Vmall {
        /// Target VMID.
        vmid: u16,
    },
    /// Invalidate cached configuration and IOTLB entries for `stream_id` (`CMD_CFGI_STE`).
    CfgiSte {
        /// Target `StreamID`.
        stream_id: u32,
    },
    /// Invalidate all cached STE/CD/IOTLB entries.
    CfgiAll,
}

/// Classification of an SMMUv3 fault event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmmuEventKind {
    /// `StreamID` exceeded `max_stream_id` (`C_BAD_STREAMID`).
    BadStreamId,
    /// No valid STE exists for `StreamID` (`C_BAD_STE`).
    UnconfiguredStream,
    /// STE is configured as [`StreamConfig::Abort`].
    SteAbort,
    /// Context descriptor is missing or marked invalid (`C_BAD_CD`).
    BadCd,
    /// Page-table translation failed (`F_TRANSLATION` / `F_ADDR_SIZE`).
    TranslationFault,
    /// Translation succeeded but lacked required permission (`F_PERMISSION`).
    PermissionFault,
    /// Access flag was clear (`F_ACCESS`).
    AccessFault,
    /// IOVA + length overflowed `u64`.
    AddressOverflow,
    /// Backing physical memory error during walk or DMA transfer.
    ExternalAbort,
}

/// One fault event appended to [`SmmuV3`]'s bounded event queue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmuEvent {
    /// Monotonic event sequence number.
    pub seq: u64,
    /// Originating DMA stream identifier.
    pub stream_id: u32,
    /// Faulting I/O virtual address.
    pub iova: u64,
    /// `true` for a DMA write, `false` for a DMA read.
    pub is_write: bool,
    /// Fault classification.
    pub kind: SmmuEventKind,
    /// Human-readable fault detail.
    pub detail: String,
}

/// Clean-room ARM SMMUv3 IOMMU controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmuV3 {
    name: String,
    max_stream_id: u32,
    enabled: bool,
    cr0: u32,
    #[serde(default)]
    cr2: u32,
    #[serde(default)]
    gerror: u32,
    #[serde(default)]
    gerrorn: u32,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
    #[serde(default)]
    ram_tables: SmmuRamTables,
    #[serde(default)]
    secure_bank: SmmuSecureBank,
    #[serde(default)]
    ram_streams: BTreeMap<(bool, u32), StreamTableEntry>,
    streams: BTreeMap<u32, StreamTableEntry>,
    iotlb: BTreeMap<(u32, SecurityState, u64), IotlbEntry>,
    events: VecDeque<SmmuEvent>,
    max_events: usize,
    dropped_events: u64,
    next_event_seq: u64,
    irq_id: Option<u32>,
}

impl Default for SmmuV3 {
    fn default() -> Self {
        Self::new("smmuv3", DEFAULT_MAX_STREAM_ID)
    }
}

impl SmmuV3 {
    /// Create a new enabled SMMUv3 accepting `StreamID` in `0..=max_stream_id`.
    #[must_use]
    pub fn new(name: impl Into<String>, max_stream_id: u32) -> Self {
        Self {
            name: name.into(),
            max_stream_id,
            enabled: true,
            cr0: 0x0d, // SMMUEN | EVENTQEN | CMDQEN
            cr2: 0,
            gerror: 0,
            gerrorn: 0,
            mmio_gate: IommuMmioGate::default(),
            ram_tables: SmmuRamTables::default(),
            secure_bank: SmmuSecureBank::default(),
            ram_streams: BTreeMap::new(),
            streams: BTreeMap::new(),
            iotlb: BTreeMap::new(),
            events: VecDeque::new(),
            max_events: DEFAULT_EVENT_QUEUE_CAP,
            dropped_events: 0,
            next_event_seq: 0,
            irq_id: None,
        }
    }

    /// Configure the MMIO write-privilege gate for the Non-Secure register bank.
    pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
        self.mmio_gate = gate;
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub const fn mmio_gate(&self) -> IommuMmioGate {
        self.mmio_gate
    }

    /// Return the current Secure-bank `S_CR0` register value.
    #[must_use]
    pub const fn secure_cr0(&self) -> u32 {
        self.secure_bank.s_cr0
    }

    /// Fetch and execute pending 16-byte commands from the Non-Secure guest-RAM `CMDQ`, scoped
    /// strictly to Non-Secure streams and IOTLB entries.
    pub fn process_ns_cmdq(&mut self, mem: &mut dyn PhysMem) -> usize {
        let batch = self.ram_tables.fetch_cmdq(mem);
        if batch.unknown_opcode {
            self.gerror ^= 1;
        }
        for cmd in batch.commands {
            self.execute_command(cmd, CmdScope::NonSecure);
        }
        batch.processed
    }

    /// Fetch and execute pending 16-byte commands from the Secure guest-RAM `S_CMDQ`, scoped
    /// strictly to Secure/Root streams and IOTLB entries.
    pub fn process_secure_cmdq(&mut self, mem: &mut dyn PhysMem) -> usize {
        let batch = self.secure_bank.fetch_cmdq(mem);
        for cmd in batch.commands {
            self.execute_command(cmd, CmdScope::Secure);
        }
        batch.processed
    }

    /// Fetch and execute pending 16-byte commands from guest-RAM `CMDQ` and `S_CMDQ` separately
    /// without merging Non-Secure commands into the Secure privilege context.
    pub fn process_cmdq(&mut self, mem: &mut dyn PhysMem) -> usize {
        self.process_ns_cmdq(mem) + self.process_secure_cmdq(mem)
    }

    /// Flush queued fault events into the configured guest-RAM `EVENTQ` ring.
    pub fn flush_events_to_ram(&mut self, mem: &mut dyn PhysMem) -> usize {
        flush_events_ram(&mut self.ram_tables, &mut self.events, mem)
    }

    /// Configure the optional fault-event IRQ line.
    pub fn set_irq_id(&mut self, irq_id: Option<u32>) {
        self.irq_id = irq_id;
    }

    /// Configure the bounded capacity of the fault event queue (clamped to `>= 1`),
    /// evicting oldest queued entries if the queue currently exceeds `cap`.
    pub fn set_max_events(&mut self, cap: usize) {
        self.max_events = cap.max(1);
        while self.events.len() > self.max_events {
            let _dropped = self.events.pop_front();
            self.dropped_events = self.dropped_events.saturating_add(1);
        }
    }

    /// Enable or disable SMMU translation globally (`false` = bypass all streams).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if enabled {
            self.cr0 |= 1;
        } else {
            self.cr0 &= !1;
        }
    }

    /// Return whether the SMMU is globally enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Return the maximum valid `StreamID` (inclusive).
    #[must_use]
    pub const fn max_stream_id(&self) -> u32 {
        self.max_stream_id
    }

    /// Install or replace the STE for `stream_id` (invalidating its IOTLB entries).
    pub fn configure_stream(
        &mut self,
        stream_id: u32,
        ste: StreamTableEntry,
    ) -> Result<(), SmmuEvent> {
        if stream_id > self.max_stream_id {
            let ev = self.push_event(
                stream_id,
                0,
                false,
                SmmuEventKind::BadStreamId,
                format!("stream_id {stream_id} exceeds max {}", self.max_stream_id),
            );
            return Err(ev);
        }
        let _prev = self.streams.insert(stream_id, ste);
        let _r_ns = self.ram_streams.remove(&(false, stream_id));
        let _r_s = self.ram_streams.remove(&(true, stream_id));
        self.iotlb.retain(|&(sid, _, _), _| sid != stream_id);
        Ok(())
    }

    /// Remove the STE for `stream_id` and flush its IOTLB entries.
    pub fn remove_stream(&mut self, stream_id: u32) -> Option<StreamTableEntry> {
        let _r_ns = self.ram_streams.remove(&(false, stream_id));
        let _r_s = self.ram_streams.remove(&(true, stream_id));
        self.iotlb.retain(|&(sid, _, _), _| sid != stream_id);
        self.streams.remove(&stream_id)
    }

    /// Execute a [`SmmuCommand`] immediately on the IOTLB and stream TLBs across all domains.
    pub fn submit_command(&mut self, cmd: SmmuCommand) {
        self.execute_command(cmd, CmdScope::All);
    }

    fn execute_command(&mut self, cmd: SmmuCommand, scope: CmdScope) {
        match cmd {
            SmmuCommand::TlbiNhAll => {
                // Invalidate Stage-1 (and nested combined) entries only; keep pure Stage-2 entries.
                self.iotlb
                    .retain(|&(_, sec, _), e| e.is_stage2 || !scope.matches_security(sec));
                for ste in self.streams.values_mut() {
                    flush_ste_tlb(ste, true, scope);
                }
                for (&(is_sec, _), ste) in &mut self.ram_streams {
                    if scope.matches_bank(is_sec) {
                        flush_ste_tlb(ste, true, scope);
                    }
                }
            }
            SmmuCommand::TlbiS12Vmall { vmid } => {
                self.iotlb
                    .retain(|&(_, sec, _), e| e.vmid != vmid || !scope.matches_security(sec));
                for ste in self.streams.values_mut() {
                    if ste.vmid == vmid {
                        flush_ste_tlb(ste, false, scope);
                    }
                }
                for (&(is_sec, _), ste) in &mut self.ram_streams {
                    if scope.matches_bank(is_sec) && ste.vmid == vmid {
                        flush_ste_tlb(ste, false, scope);
                    }
                }
            }
            SmmuCommand::CfgiSte { stream_id } => {
                self.iotlb
                    .retain(|&(sid, sec, _), _| sid != stream_id || !scope.matches_security(sec));
                if scope.matches_bank(false) {
                    let _r_ns = self.ram_streams.remove(&(false, stream_id));
                }
                if scope.matches_bank(true) {
                    let _r_s = self.ram_streams.remove(&(true, stream_id));
                }
                if let Some(ste) = self.streams.get_mut(&stream_id) {
                    flush_ste_tlb(ste, false, scope);
                }
            }
            SmmuCommand::CfgiAll => {
                self.iotlb
                    .retain(|&(_, sec, _), _| !scope.matches_security(sec));
                self.ram_streams
                    .retain(|&(is_sec, _), _| !scope.matches_bank(is_sec));
                for ste in self.streams.values_mut() {
                    flush_ste_tlb(ste, false, scope);
                }
            }
        }
    }

    /// Borrow all pending fault events.
    #[must_use]
    pub const fn events(&self) -> &VecDeque<SmmuEvent> {
        &self.events
    }

    /// Drain and return all queued fault events in FIFO order.
    pub fn drain_events(&mut self) -> Vec<SmmuEvent> {
        self.events.drain(..).collect()
    }

    /// Return the number of events dropped because the event queue reached capacity.
    #[must_use]
    pub const fn dropped_events(&self) -> u64 {
        self.dropped_events
    }

    /// Return the current number of cached IOTLB entries.
    #[must_use]
    pub fn iotlb_len(&self) -> usize {
        self.iotlb.len()
    }

    /// Translate one DMA address for `stream_id`.
    pub fn translate(
        &mut self,
        stream_id: u32,
        iova: u64,
        is_write: bool,
        security: SecurityState,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, SmmuEvent> {
        if !self.enabled {
            return Ok(TranslationResult {
                paddr: iova,
                perms: TranslationPerms::READ | TranslationPerms::WRITE,
                security,
                page_size: 4096,
                global: true,
            });
        }
        if stream_id > self.max_stream_id {
            return Err(self.push_event(
                stream_id,
                iova,
                is_write,
                SmmuEventKind::BadStreamId,
                format!("stream_id {stream_id} > max {}", self.max_stream_id),
            ));
        }
        if let Some(entry) = lookup_iotlb(&self.iotlb, stream_id, security, iova) {
            return check_iotlb_hit(entry, iova, is_write)
                .map_err(|err| self.push_event(stream_id, iova, is_write, err.kind, err.detail));
        }
        let req = SmmuTranslateReq {
            stream_id,
            iova,
            is_write,
            security,
        };
        let out = resolve_and_translate(
            &mut self.streams,
            &mut self.ram_streams,
            &self.ram_tables,
            &self.secure_bank,
            req,
            mem,
        )
        .map_err(|err| self.push_event(stream_id, iova, is_write, err.kind, err.detail))?;
        if out.cacheable {
            let iova_base = iova & !(out.result.page_size - 1);
            let pa_base = out.result.paddr & !(out.result.page_size - 1);
            let _prev = self.iotlb.insert(
                (stream_id, security, iova_base >> 12),
                IotlbEntry {
                    iova_base,
                    pa_base,
                    page_size: out.result.page_size,
                    perms: out.result.perms,
                    security: out.result.security,
                    vmid: out.vmid,
                    is_stage2: out.is_stage2,
                },
            );
        }
        Ok(out.result)
    }

    /// Check whether `self` is enabled and `stream_id` is in range, then translate.
    fn ext_abort(&mut self, req: SmmuTranslateReq, off: usize, detail: String) -> SmmuEvent {
        self.push_event(
            req.stream_id,
            req.iova + off as u64,
            req.is_write,
            SmmuEventKind::ExternalAbort,
            detail,
        )
    }

    /// Perform an SMMU-gated DMA read of `buf.len()` bytes starting at `iova` (atomic on page checks).
    pub fn dma_read(
        &mut self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), SmmuEvent> {
        let req = SmmuTranslateReq {
            stream_id,
            iova,
            is_write: false,
            security,
        };
        let mut off = 0usize;
        for (pa, n) in self.prepare_dma(req, buf.len() as u64, mem)? {
            mem.read_phys(pa, &mut buf[off..off + n])
                .map_err(|e| self.ext_abort(req, off, e))?;
            off += n;
        }
        Ok(())
    }

    /// Perform an SMMU-gated DMA write of `data` starting at `iova` (atomic: zero bytes
    /// written if **any** spanned page faults or denies write permission!).
    pub fn dma_write(
        &mut self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), SmmuEvent> {
        let req = SmmuTranslateReq {
            stream_id,
            iova,
            is_write: true,
            security,
        };
        let mut off = 0usize;
        for (pa, n) in self.prepare_dma(req, data.len() as u64, mem)? {
            mem.write_phys(pa, &data[off..off + n])
                .map_err(|e| self.ext_abort(req, off, e))?;
            off += n;
        }
        Ok(())
    }

    fn prepare_dma(
        &mut self,
        req: SmmuTranslateReq,
        len: u64,
        mem: &mut dyn PhysMem,
    ) -> Result<Vec<(u64, usize)>, SmmuEvent> {
        let Some(end) = req.iova.checked_add(len) else {
            return Err(self.push_event(
                req.stream_id,
                req.iova,
                req.is_write,
                SmmuEventKind::AddressOverflow,
                format!("DMA overflow {:#x}+{len}", req.iova),
            ));
        };
        let mut spans = Vec::new();
        let mut cur = req.iova;
        while cur < end {
            let tr = self.translate(req.stream_id, cur, req.is_write, req.security, mem)?;
            let take = (end - cur).min(tr.page_size - (cur & (tr.page_size - 1))) as usize;
            spans.push((tr.paddr, take));
            cur += take as u64;
        }
        Ok(spans)
    }

    fn push_event(
        &mut self,
        stream_id: u32,
        iova: u64,
        is_write: bool,
        kind: SmmuEventKind,
        detail: impl Into<String>,
    ) -> SmmuEvent {
        let seq = self.next_event_seq;
        self.next_event_seq = self.next_event_seq.wrapping_add(1);
        let ev = SmmuEvent {
            seq,
            stream_id,
            iova,
            is_write,
            kind,
            detail: detail.into(),
        };
        while self.events.len() >= self.max_events {
            let _dropped = self.events.pop_front();
            self.dropped_events = self.dropped_events.saturating_add(1);
        }
        self.events.push_back(ev.clone());
        ev
    }

    /// Serialize complete SMMUv3 state.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    /// Restore complete SMMUv3 state.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        let mut decoded: Self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        if decoded.max_events == 0 {
            return Err("corrupt SmmuV3 snapshot: max_events must be >= 1".to_string());
        }
        while decoded.events.len() > decoded.max_events {
            let _dropped = decoded.events.pop_front();
        }
        *self = decoded;
        Ok(())
    }
}

impl Peripheral for SmmuV3 {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        SMMUV3_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let view = SmmuMmioReadView {
            cr0: self.cr0,
            cr2: self.cr2,
            gerror: self.gerror,
            gerrorn: self.gerrorn,
            event_len: self.events.len(),
            ram_tables: &self.ram_tables,
            secure_bank: &self.secure_bank,
        };
        smmu_mmio_read(view, offset, txn, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let regs = SmmuMmioRegs {
            name: &self.name,
            enabled: &mut self.enabled,
            cr0: &mut self.cr0,
            cr2: &mut self.cr2,
            gerrorn: &mut self.gerrorn,
            mmio_gate: self.mmio_gate,
            ram_tables: &mut self.ram_tables,
            secure_bank: &mut self.secure_bank,
        };
        if smmu_mmio_write(regs, offset, txn, data)? {
            self.submit_command(SmmuCommand::CfgiAll);
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if !self.events.is_empty() {
            self.irq_id
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.enabled = true;
        self.cr0 = 0x0d;
        self.cr2 = 0;
        self.gerror = 0;
        self.gerrorn = 0;
        self.mmio_gate = IommuMmioGate::default();
        self.ram_tables = SmmuRamTables::default();
        self.secure_bank = SmmuSecureBank::default();
        self.streams.clear();
        self.ram_streams.clear();
        self.iotlb.clear();
        self.events.clear();
        self.dropped_events = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        self.snapshot_bytes().map_err(|msg| BusError::DeviceFault {
            component: self.name.clone(),
            msg,
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.restore_bytes(data)
            .map_err(|msg| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg,
            })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Shared handle to a single live [`SmmuV3`] instance backed by `Arc<Mutex<SmmuV3>>`.
///
/// Shares one live instance between the bus-mapped MMIO window and [`crate::Machine`] DMA calls;
/// snapshot/restore replace full serialized state idempotently for deterministic TTD.
#[derive(Clone, Debug)]
pub struct SharedSmmu {
    name: String,
    inner: Arc<Mutex<SmmuV3>>,
}

impl SharedSmmu {
    /// Create a new shared, enabled [`SmmuV3`] accepting `StreamID` in `0..=max_stream_id`.
    #[must_use]
    pub fn new(name: impl Into<String>, max_stream_id: u32) -> Self {
        Self::from_smmu(SmmuV3::new(name, max_stream_id))
    }

    /// Wrap an existing [`SmmuV3`] in a shared handle, reusing its name.
    #[must_use]
    pub fn from_smmu(smmu: SmmuV3) -> Self {
        let name = smmu.name.clone();
        Self {
            name,
            inner: Arc::new(Mutex::new(smmu)),
        }
    }

    /// Return a cloned handle pointing to the same [`SmmuV3`] under a distinct name.
    #[must_use]
    pub fn share_named(&self, name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            inner: Arc::clone(&self.inner),
        }
    }

    /// Return `true` if `self` and `other` reference the exact same underlying [`SmmuV3`].
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Return the underlying shared `Arc<Mutex<SmmuV3>>`.
    #[must_use]
    pub const fn inner(&self) -> &Arc<Mutex<SmmuV3>> {
        &self.inner
    }

    /// Acquire the underlying [`SmmuV3`] mutex, recovering cleanly if previously poisoned.
    pub fn lock(&self) -> MutexGuard<'_, SmmuV3> {
        match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Inspect the underlying [`SmmuV3`] under its mutex.
    pub fn with<R>(&self, f: impl FnOnce(&SmmuV3) -> R) -> R {
        f(&self.lock())
    }

    /// Mutate the underlying [`SmmuV3`] under its mutex.
    pub fn with_mut<R>(&self, f: impl FnOnce(&mut SmmuV3) -> R) -> R {
        f(&mut self.lock())
    }

    /// Configure the optional fault-event IRQ line.
    pub fn set_irq_id(&self, irq_id: Option<u32>) {
        self.lock().set_irq_id(irq_id);
    }

    /// Configure the MMIO write-privilege gate for the Non-Secure register bank.
    pub fn set_mmio_gate(&self, gate: IommuMmioGate) {
        self.lock().set_mmio_gate(gate);
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub fn mmio_gate(&self) -> IommuMmioGate {
        self.lock().mmio_gate()
    }

    /// Return the current Secure-bank `S_CR0` register value.
    #[must_use]
    pub fn secure_cr0(&self) -> u32 {
        self.lock().secure_cr0()
    }

    /// Fetch and execute pending commands from the Non-Secure guest-RAM `CMDQ`.
    pub fn process_ns_cmdq(&self, mem: &mut dyn PhysMem) -> usize {
        self.lock().process_ns_cmdq(mem)
    }

    /// Fetch and execute pending commands from the Secure guest-RAM `S_CMDQ`.
    pub fn process_secure_cmdq(&self, mem: &mut dyn PhysMem) -> usize {
        self.lock().process_secure_cmdq(mem)
    }

    /// Fetch and execute pending commands from guest-RAM `CMDQ` and `S_CMDQ` separately.
    pub fn process_cmdq(&self, mem: &mut dyn PhysMem) -> usize {
        self.lock().process_cmdq(mem)
    }

    /// Flush queued fault events into the configured guest-RAM `EVENTQ` ring.
    pub fn flush_events_to_ram(&self, mem: &mut dyn PhysMem) -> usize {
        self.lock().flush_events_to_ram(mem)
    }

    /// Configure the bounded capacity of the fault event queue (clamped to `>= 1`).
    pub fn set_max_events(&self, cap: usize) {
        self.lock().set_max_events(cap);
    }

    /// Enable or disable SMMU translation globally (`false` = bypass all streams).
    pub fn set_enabled(&self, enabled: bool) {
        self.lock().set_enabled(enabled);
    }

    /// Return whether the SMMU is globally enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.lock().is_enabled()
    }

    /// Return the maximum valid `StreamID` (inclusive).
    #[must_use]
    pub fn max_stream_id(&self) -> u32 {
        self.lock().max_stream_id()
    }

    /// Install or replace the STE for `stream_id` (invalidating its IOTLB entries).
    pub fn configure_stream(&self, stream_id: u32, ste: StreamTableEntry) -> Result<(), SmmuEvent> {
        self.lock().configure_stream(stream_id, ste)
    }

    /// Remove the STE for `stream_id` and flush its IOTLB entries.
    #[must_use]
    pub fn remove_stream(&self, stream_id: u32) -> Option<StreamTableEntry> {
        self.lock().remove_stream(stream_id)
    }

    /// Execute a [`SmmuCommand`] immediately on the IOTLB and stream TLBs.
    pub fn submit_command(&self, cmd: SmmuCommand) {
        self.lock().submit_command(cmd);
    }

    /// Return a cloned snapshot of all pending fault events in FIFO order.
    #[must_use]
    pub fn events(&self) -> Vec<SmmuEvent> {
        self.lock().events().iter().cloned().collect()
    }

    /// Drain and return all queued fault events in FIFO order.
    pub fn drain_events(&self) -> Vec<SmmuEvent> {
        self.lock().drain_events()
    }

    /// Return the number of events dropped because the event queue reached capacity.
    #[must_use]
    pub fn dropped_events(&self) -> u64 {
        self.lock().dropped_events()
    }

    /// Return the current number of cached IOTLB entries.
    #[must_use]
    pub fn iotlb_len(&self) -> usize {
        self.lock().iotlb_len()
    }

    /// Translate one DMA address for `stream_id`.
    pub fn translate(
        &self,
        stream_id: u32,
        iova: u64,
        is_write: bool,
        security: SecurityState,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, SmmuEvent> {
        self.lock()
            .translate(stream_id, iova, is_write, security, mem)
    }

    /// Perform an SMMU-gated DMA read of `buf.len()` bytes starting at `iova`.
    pub fn dma_read(
        &self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), SmmuEvent> {
        self.lock().dma_read(stream_id, iova, security, mem, buf)
    }

    /// Perform an SMMU-gated DMA write of `data` starting at `iova`.
    pub fn dma_write(
        &self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), SmmuEvent> {
        self.lock().dma_write(stream_id, iova, security, mem, data)
    }

    /// Serialize complete SMMUv3 state.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        self.lock().snapshot_bytes()
    }

    /// Restore complete SMMUv3 state.
    pub fn restore_bytes(&self, data: &[u8]) -> Result<(), String> {
        self.lock().restore_bytes(data)
    }

    fn lock_bus(&self) -> Result<MutexGuard<'_, SmmuV3>, BusError> {
        self.inner.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })
    }
}

impl From<SmmuV3> for SharedSmmu {
    fn from(smmu: SmmuV3) -> Self {
        Self::from_smmu(smmu)
    }
}

impl Peripheral for SharedSmmu {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        SMMUV3_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        self.lock_bus()?.read(offset, txn, buf)
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.lock_bus()?.write(offset, txn, data)
    }

    fn pending_irq(&self) -> Option<u32> {
        match self.inner.lock() {
            Ok(guard) => guard.pending_irq(),
            Err(_poisoned) => None,
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.lock_bus()?.reset()
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        self.lock_bus()?.snapshot()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.lock_bus()?.restore(data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
