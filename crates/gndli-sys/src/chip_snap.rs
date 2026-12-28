//! CoW-backed [`ChipSnapshot`] capture and restore for [`Chip`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;

use gndli_core::{Address, ArchId};
use gndli_emu::{DirtyRestoreReport, EmuSnapshot};

use crate::chip::{Chip, ChipStateParts, UserWatchpoint};
use crate::error::SysError;
use crate::fidelity::FidelityRecorder;
use crate::mmio_intercept::MmioTelemetry;
use crate::periph::pc_legacy::IoPortRouter;
use crate::priv_guard::PrivGuard;
use crate::snapshot_v4::{ChipFrameV4, decode_exact};
use crate::time::ChipId;
use crate::trust::SecurityState;

/// Complete, CoW-backed snapshot of a single [`Chip`].
#[derive(Clone, Debug)]
pub struct ChipSnapshot {
    emu: EmuSnapshot,
    bus: BTreeMap<u64, Vec<u8>>,
    firewall: Option<Vec<u8>>,
    fidelity: FidelityRecorder,
    security: SecurityState,
    el3: Option<Vec<u8>>,
    sau: Option<Vec<u8>>,
    smm: Option<Vec<u8>>,
    translator: Option<(u8, Vec<u8>)>,
    priv_level_override: Option<u8>,
    priv_guard: PrivGuard,
    irq_vector: Option<u64>,
    in_irq: bool,
    waiting_for_irq: bool,
    halted: bool,
    pending_irqs: BTreeSet<u32>,
    last_delivered_irq: Option<u32>,
    irq_count: u64,
    irq_return_stack: Vec<u64>,
    cycles: u64,
    mmio_telemetry: MmioTelemetry,
    io_ports: Option<Vec<u8>>,
    auto_sync_paging: bool,
    extra_sysregs: BTreeMap<u32, u64>,
    riscv_timer_cmp: u64,
    x86_iret_watches: Vec<u64>,
    guarded_ext: Option<Vec<u8>>,
}

impl ChipSnapshot {
    /// Borrow per-peripheral snapshot bytes keyed by MMIO base address.
    #[must_use]
    pub const fn bus_snapshots(&self) -> &BTreeMap<u64, Vec<u8>> {
        &self.bus
    }

    /// Mutably borrow per-peripheral snapshot bytes keyed by MMIO base address.
    pub fn bus_snapshots_mut(&mut self) -> &mut BTreeMap<u64, Vec<u8>> {
        &mut self.bus
    }
}

/// Lightweight, single-core baseline snapshot for sub-100us dirty-page CoW restore.
///
/// Captures the target chip's CPU registers, shadow stack, and control flags without serializing
/// peer chips or flushing compiled JIT code unless guest execution dirtied code pages.
#[derive(Clone, Debug)]
pub struct FastCoreSnapshot {
    pub(crate) chip_id: ChipId,
    pub(crate) epoch: u64,
    pub(crate) emu: EmuSnapshot,
    pub(crate) security: SecurityState,
    pub(crate) el3: Option<Vec<u8>>,
    pub(crate) sau: Option<Vec<u8>>,
    pub(crate) smm: Option<Vec<u8>>,
    pub(crate) translator: Option<(u8, Vec<u8>)>,
    pub(crate) io_ports: Option<Vec<u8>>,
    pub(crate) priv_guard: PrivGuard,
    pub(crate) last_paging_token: u64,
    pub(crate) last_code_paging_token: u64,
    pub(crate) x86_iret_watches: Vec<u64>,
    pub(crate) priv_level_override: Option<u8>,
    pub(crate) in_irq: bool,
    pub(crate) waiting_for_irq: bool,
    pub(crate) halted: bool,
    pub(crate) pending_irqs: BTreeSet<u32>,
    pub(crate) last_delivered_irq: Option<u32>,
    pub(crate) irq_count: u64,
    pub(crate) irq_return_stack: Vec<u64>,
    pub(crate) cycles: u64,
    pub(crate) extra_sysregs: BTreeMap<u32, u64>,
    pub(crate) riscv_timer_cmp: u64,
    pub(crate) bus: Option<BTreeMap<u64, Vec<u8>>>,
    pub(crate) user_watchpoints: BTreeMap<u64, UserWatchpoint>,
    pub(crate) guarded_ext: Option<Vec<u8>>,
}

impl Chip {
    /// Capture a lightweight baseline for fast dirty-page CoW fuzzing restore.
    ///
    /// Enables `SoftMmu` dirty-page tracking on this chip's RAM. When `include_peripherals` is
    /// `true`, peripheral register states are also serialized so MMIO side effects are rolled back.
    pub fn capture_fast_core_snapshot(
        &mut self,
        include_peripherals: bool,
    ) -> Result<FastCoreSnapshot, SysError> {
        let bus = if include_peripherals {
            Some(self.bus.snapshot_all()?)
        } else {
            None
        };
        let extra_sysregs = match self.extra_sysregs.lock() {
            Ok(g) => g.clone(),
            Err(_poisoned) => BTreeMap::new(),
        };
        let el3 = match &self.el3 {
            Some(e) => Some(e.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let sau = match &self.sau {
            Some(s) => Some(s.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let smm = match &self.smm {
            Some(s) => Some(s.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let translator = match &self.translator {
            Some(t) => Some(t.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let io_ports = match &self.io_ports {
            Some(r) => {
                let g = r
                    .lock()
                    .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))?;
                Some(postcard::to_allocvec(&*g).map_err(|e| SysError::Snapshot(e.to_string()))?)
            }
            None => None,
        };
        let guarded_ext = match &self.guarded_ext {
            Some(g) => Some(g.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let emu = self.emu.snapshot();
        // Reuse the active dirty-log baseline epoch when no guest pages have been modified and no
        // SMC events are queued since the active baseline, keeping back-to-back captures compatible
        // with `O(dirty_pages)` restores of the original snapshot. (Note: matches `restore_dirty_from`
        // contract; `SoftMmu` policy flags and MTE tags are not tracked by `DirtyLog`.)
        let reuse_epoch = self.fast_snap_active_epoch != 0
            && self.emu.mmu().dirty_log().is_active()
            && self.emu.mmu().dirty_log().is_empty()
            && !self.emu.mmu().has_smc_events();
        let epoch = if reuse_epoch {
            self.fast_snap_active_epoch
        } else {
            self.emu.mmu_mut().begin_dirty_log();
            self.fast_snap_counter = self.fast_snap_counter.wrapping_add(1).max(1);
            let next = self.fast_snap_counter;
            self.fast_snap_active_epoch = next;
            next
        };
        Ok(FastCoreSnapshot {
            chip_id: self.id,
            epoch,
            emu,
            security: self.security,
            el3,
            sau,
            smm,
            translator,
            io_ports,
            priv_guard: self.priv_guard,
            last_paging_token: self.last_paging_token,
            last_code_paging_token: self.last_code_paging_token,
            x86_iret_watches: self.x86_iret_watches.clone(),
            priv_level_override: self.priv_level_override,
            in_irq: self.in_irq,
            waiting_for_irq: self.waiting_for_irq,
            halted: self.halted,
            pending_irqs: self.pending_irqs.clone(),
            last_delivered_irq: self.last_delivered_irq,
            irq_count: self.irq_count,
            irq_return_stack: self.irq_return_stack.clone(),
            cycles: self.cycles,
            extra_sysregs,
            riscv_timer_cmp: self.riscv_timer_cmp.load(Ordering::Relaxed),
            bus,
            user_watchpoints: self.user_watchpoints.clone(),
            guarded_ext,
        })
    }

    /// Restore this chip from a [`FastCoreSnapshot`] in `O(dirty_pages)` time when the snapshot
    /// matches the active dirty-log baseline, or via a full CoW restore on baseline mismatch.
    ///
    /// Preserves compiled JIT blocks when no dirty-page code modification occurred, keeping
    /// per-iteration restore latency well below `100 us`. Returns the number of dirty RAM pages
    /// restored (see [`Self::restore_fast_core_snapshot_report`] for code-page flush telemetry).
    pub fn restore_fast_core_snapshot(
        &mut self,
        snap: &FastCoreSnapshot,
    ) -> Result<usize, SysError> {
        Ok(self.restore_fast_core_snapshot_report(snap)?.pages_restored)
    }

    /// Restore this chip from a [`FastCoreSnapshot`] and return a [`DirtyRestoreReport`]
    /// indicating how many dirty pages were restored and whether any code page was touched
    /// (triggering a full JIT + decode-cache flush, including JIT-drained mid-run SMC and
    /// newly-written/executed RWX pages).
    pub fn restore_fast_core_snapshot_report(
        &mut self,
        snap: &FastCoreSnapshot,
    ) -> Result<DirtyRestoreReport, SysError> {
        if snap.chip_id != self.id {
            return Err(SysError::Snapshot(format!(
                "FastCoreSnapshot belongs to {}, cannot restore into {}",
                snap.chip_id, self.id
            )));
        }
        if self.guarded_ext.is_some() != snap.guarded_ext.is_some() {
            return Err(SysError::Snapshot(
                "guarded_ext attachment mismatch during fast restore".to_string(),
            ));
        }
        let had_smc = self.emu.mmu().has_smc_events();
        let baseline_matches = snap.epoch != 0
            && self.fast_snap_active_epoch == snap.epoch
            && self.emu.mmu().dirty_log().is_active();
        let report = if baseline_matches {
            let mut rep = self.emu.restore_dirty_from(&snap.emu, true);
            rep.touched_code_page |= had_smc;
            rep
        } else {
            self.emu.restore(&snap.emu);
            self.emu.mmu_mut().begin_dirty_log();
            self.fast_snap_active_epoch = snap.epoch;
            DirtyRestoreReport {
                pages_restored: 0,
                touched_code_page: true,
            }
        };
        if let Some(ref bus_snap) = snap.bus {
            self.bus.restore_all(bus_snap)?;
        }
        let prev_priv = self.priv_level();
        let prev_sec = self.security;
        let prev_paging_token = self.last_paging_token;
        let prev_code_token = self.last_code_paging_token;
        match (&mut self.el3, &snap.el3) {
            (Some(e), Some(b)) => e.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "EL3 attachment mismatch during fast restore".to_string(),
                ));
            }
        }
        match (&mut self.sau, &snap.sau) {
            (Some(s), Some(b)) => s.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "SAU attachment mismatch during fast restore".to_string(),
                ));
            }
        }
        match (&mut self.smm, &snap.smm) {
            (Some(s), Some(b)) => s.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "SMM attachment mismatch during fast restore".to_string(),
                ));
            }
        }
        match (&self.translator, &snap.translator) {
            (Some(t), Some((tag, b))) => t.restore(*tag, b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "translator attachment mismatch during fast restore".to_string(),
                ));
            }
        }
        match (&mut self.guarded_ext, &snap.guarded_ext) {
            (Some(g), Some(b)) => g.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "guarded_ext attachment mismatch during fast restore".to_string(),
                ));
            }
        }
        if self.guarded_ext.is_some() || !self.guarded_ro_carveouts.is_empty() {
            let _guarded_wps = self.sync_guarded_ext_watchpoints()?;
        }
        let mut paging_changed = false;
        let mut code_paging_changed = false;
        self.security = snap.security;
        self.priv_level_override = snap.priv_level_override;
        if self.priv_guard != snap.priv_guard {
            self.priv_guard = snap.priv_guard;
            self.priv_flags_atomic
                .store(snap.priv_guard.to_flags(), Ordering::Relaxed);
        }
        let mode_changed = prev_sec != self.security || prev_priv != self.priv_level();
        if mode_changed {
            self.sync_mmu_mode();
        }
        if let Some(ref tr) = self.translator {
            tr.set_exec_ctx(self.priv_level(), self.security);
            let status = tr.paging_status();
            self.emu.mmu_mut().set_paging_enabled(status.enabled);
            paging_changed =
                status.token != prev_paging_token || prev_paging_token != snap.last_paging_token;
            code_paging_changed = status.code_token != prev_code_token
                || prev_code_token != snap.last_code_paging_token;
            self.last_paging_token = snap.last_paging_token;
            self.last_code_paging_token = snap.last_code_paging_token;
            if paging_changed {
                self.emu.mmu_mut().flush_all_tlbs();
            }
        } else {
            self.last_paging_token = snap.last_paging_token;
            self.last_code_paging_token = snap.last_code_paging_token;
        }
        self.in_irq = snap.in_irq;
        self.waiting_for_irq = snap.waiting_for_irq;
        self.halted = snap.halted;
        self.emu.cpu_mut().halted = snap.halted;
        if !self.pending_irqs.is_empty() || !snap.pending_irqs.is_empty() {
            self.pending_irqs.clone_from(&snap.pending_irqs);
        }
        self.last_delivered_irq = snap.last_delivered_irq;
        self.irq_count = snap.irq_count;
        if !self.irq_return_stack.is_empty() || !snap.irq_return_stack.is_empty() {
            self.irq_return_stack.clone_from(&snap.irq_return_stack);
        }
        self.cycles = snap.cycles;
        self.ignore_watch_once = false;
        self.irq_unmask_trap.store(false, Ordering::Release);
        if self.emu.isa_info().arch == ArchId::Aarch64 {
            self.a64_sync_dirty.store(true, Ordering::Release);
            self.refresh_a64_fp_trap_flag();
        }
        if self.user_watchpoints != snap.user_watchpoints || !snap.user_watchpoints.is_empty() {
            let old_wps: Vec<UserWatchpoint> = self.user_watchpoints.values().copied().collect();
            self.user_watchpoints.clone_from(&snap.user_watchpoints);
            for old in old_wps {
                if !self
                    .user_watchpoints
                    .get(&old.addr)
                    .is_some_and(|w| *w == old)
                {
                    self.reapply_watchpoints_in_range(old.addr, old.len)?;
                }
            }
            for wp in snap.user_watchpoints.values() {
                self.reapply_watchpoints_in_range(wp.addr, wp.len)?;
            }
        }
        if self.x86_iret_watches != snap.x86_iret_watches {
            let old_iret = self.x86_iret_watches.clone();
            self.x86_iret_watches.clone_from(&snap.x86_iret_watches);
            for pa in old_iret {
                let _re = self.reapply_watchpoints_in_range(pa, 1);
            }
            let space = self.default_space();
            for &pa in &snap.x86_iret_watches {
                let _arm = self.emu.mmu_mut().set_watchpoint(
                    gndli_core::Address::new(space, pa),
                    1,
                    true,
                    false,
                    true,
                );
            }
        }
        let io_ports_arc = self.io_ports.clone();
        match (&io_ports_arc, &snap.io_ports) {
            (Some(r), Some(b)) => {
                let (decoded, trailing): (IoPortRouter, &[u8]) =
                    postcard::take_from_bytes(b).map_err(|e| SysError::Snapshot(e.to_string()))?;
                if !trailing.is_empty() || decoded.cmos_ram_len_invalid() {
                    return Err(SysError::Snapshot(
                        "invalid IoPortRouter snapshot during fast restore".to_string(),
                    ));
                }
                let changed = {
                    let g = r
                        .lock()
                        .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))?;
                    *g != decoded
                };
                if changed {
                    self.clear_x86_iret_breakpoints();
                    *r.lock()
                        .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))? =
                        decoded;
                    self.sync_x86_iret_breakpoints();
                }
            }
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "io_ports attachment mismatch during fast restore".to_string(),
                ));
            }
        }
        self.riscv_timer_cmp
            .store(snap.riscv_timer_cmp, Ordering::Relaxed);
        if let Ok(mut pending) = self.sysop_pending.lock() {
            *pending = None;
        }
        self.mmio_capture.capturing.store(false, Ordering::Release);
        if let Ok(mut g) = self.extra_sysregs.lock()
            && *g != snap.extra_sysregs
        {
            g.clone_from(&snap.extra_sysregs);
        }
        if report.touched_code_page {
            self.flush_jit_full()?;
        } else if (paging_changed || code_paging_changed)
            && let Some(jit) = self.jit.as_mut()
        {
            let _flushed = jit.flush_data_tlbs(&self.emu)?;
        }
        Ok(report)
    }

    /// Capture a complete CoW-backed snapshot of this chip and all mapped peripherals.
    pub fn snapshot(&mut self) -> Result<ChipSnapshot, SysError> {
        let bus = self.bus.snapshot_all()?;
        let firewall = match self.bus.firewall() {
            Some(fw) => {
                Some(postcard::to_allocvec(fw).map_err(|e| SysError::Snapshot(e.to_string()))?)
            }
            None => None,
        };
        let el3 = match &self.el3 {
            Some(e) => Some(e.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let sau = match &self.sau {
            Some(s) => Some(s.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let smm = match &self.smm {
            Some(s) => Some(s.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let translator = match &self.translator {
            Some(t) => Some(t.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        Ok(ChipSnapshot {
            emu: self.emu.snapshot(),
            bus,
            firewall,
            fidelity: self.bus.fidelity().clone(),
            security: self.security,
            el3,
            sau,
            smm,
            translator,
            priv_level_override: self.priv_level_override,
            priv_guard: self.priv_guard,
            irq_vector: self.irq_vector,
            in_irq: self.in_irq,
            waiting_for_irq: self.waiting_for_irq,
            halted: self.halted,
            pending_irqs: self.pending_irqs.clone(),
            last_delivered_irq: self.last_delivered_irq,
            irq_count: self.irq_count,
            irq_return_stack: self.irq_return_stack.clone(),
            cycles: self.cycles,
            mmio_telemetry: self.mmio_telemetry.clone(),
            io_ports: match &self.io_ports {
                Some(r) => {
                    let g = r
                        .lock()
                        .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))?;
                    Some(
                        postcard::to_allocvec(&*g)
                            .map_err(|e| SysError::Snapshot(e.to_string()))?,
                    )
                }
                None => None,
            },
            auto_sync_paging: self.auto_sync_paging,
            extra_sysregs: match self.extra_sysregs.lock() {
                Ok(g) => g.clone(),
                Err(_p) => BTreeMap::new(),
            },
            riscv_timer_cmp: self.riscv_timer_cmp.load(Ordering::Relaxed),
            x86_iret_watches: self.x86_iret_watches.clone(),
            guarded_ext: match &self.guarded_ext {
                Some(g) => Some(g.snapshot().map_err(SysError::Snapshot)?),
                None => None,
            },
        })
    }

    /// Restore this chip and all mapped peripherals from `snap`.
    pub fn restore(&mut self, snap: &ChipSnapshot) -> Result<(), SysError> {
        self.emu.restore(&snap.emu);
        self.bus.restore_all(&snap.bus)?;
        if let Some(ref fw_bytes) = snap.firewall {
            let fw =
                postcard::from_bytes(fw_bytes).map_err(|e| SysError::Snapshot(e.to_string()))?;
            self.bus.set_firewall(Some(fw));
        } else {
            self.bus.set_firewall(None);
        }
        *self.bus.fidelity_mut() = snap.fidelity.clone();
        self.security = snap.security;
        match (&mut self.el3, &snap.el3) {
            (Some(e), Some(b)) => e.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "EL3 attachment mismatch during restore".to_string(),
                ));
            }
        }
        match (&mut self.sau, &snap.sau) {
            (Some(s), Some(b)) => s.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "SAU attachment mismatch during restore".to_string(),
                ));
            }
        }
        match (&mut self.smm, &snap.smm) {
            (Some(s), Some(b)) => s.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "SMM attachment mismatch during restore".to_string(),
                ));
            }
        }
        match (&self.translator, &snap.translator) {
            (Some(t), Some((tag, b))) => t.restore(*tag, b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "translator attachment mismatch during restore".to_string(),
                ));
            }
        }
        self.priv_level_override = snap.priv_level_override;
        self.priv_guard = snap.priv_guard;
        self.priv_flags_atomic
            .store(snap.priv_guard.to_flags(), Ordering::Relaxed);
        self.sync_mmu_mode();
        if let Some(ref tr) = self.translator {
            let status = tr.paging_status();
            self.last_paging_token = status.token;
            self.last_code_paging_token = status.code_token;
            self.emu.mmu_mut().set_paging_enabled(status.enabled);
        }
        self.emu.mmu_mut().flush_all_tlbs();
        self.emu.clear_decode_cache();
        self.irq_vector = snap.irq_vector;
        self.in_irq = snap.in_irq;
        self.waiting_for_irq = snap.waiting_for_irq;
        self.halted = snap.halted;
        self.pending_irqs = snap.pending_irqs.clone();
        self.last_delivered_irq = snap.last_delivered_irq;
        self.irq_count = snap.irq_count;
        self.irq_return_stack = snap.irq_return_stack.clone();
        self.cycles = snap.cycles;
        self.mmio_telemetry = snap.mmio_telemetry.clone();
        let prev_sync = self.auto_sync_paging;
        self.auto_sync_paging = snap.auto_sync_paging;
        if prev_sync != self.auto_sync_paging {
            self.reinstall_user_op_handler_pub();
        }
        if let Ok(mut g) = self.extra_sysregs.lock() {
            *g = snap.extra_sysregs.clone();
        }
        self.riscv_timer_cmp
            .store(snap.riscv_timer_cmp, Ordering::Relaxed);
        self.x86_iret_watches = snap.x86_iret_watches.clone();
        self.clear_x86_iret_breakpoints();
        let io_ports_arc = self.io_ports.clone();
        match (&io_ports_arc, &snap.io_ports) {
            (Some(r), Some(b)) => {
                let (decoded, trailing): (IoPortRouter, &[u8]) =
                    postcard::take_from_bytes(b).map_err(|e| SysError::Snapshot(e.to_string()))?;
                if !trailing.is_empty() || decoded.cmos_ram_len_invalid() {
                    return Err(SysError::Snapshot(
                        "invalid IoPortRouter snapshot".to_string(),
                    ));
                }
                *r.lock()
                    .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))? =
                    decoded;
            }
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "io_ports attachment mismatch during restore".to_string(),
                ));
            }
        }
        self.sync_x86_iret_breakpoints();
        match (&mut self.guarded_ext, &snap.guarded_ext) {
            (Some(g), Some(b)) => g.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "guarded_ext attachment mismatch during restore".to_string(),
                ));
            }
        }
        let _guarded_wps = self.sync_guarded_ext_watchpoints()?;
        self.ignore_watch_once = false;
        self.fast_snap_active_epoch = 0;
        self.irq_unmask_trap.store(false, Ordering::Release);
        if self.emu.isa_info().arch == ArchId::Aarch64 {
            self.a64_sync_dirty.store(true, Ordering::Release);
            self.refresh_a64_fp_trap_flag();
        }
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush()?;
        }
        Ok(())
    }

    pub(crate) fn export_v4_frame(&mut self) -> Result<ChipFrameV4, SysError> {
        let es = self.emu.snapshot();
        let bus = self.bus.snapshot_all()?;
        let firewall = match self.bus.firewall() {
            Some(fw) => {
                Some(postcard::to_allocvec(fw).map_err(|e| SysError::Snapshot(e.to_string()))?)
            }
            None => None,
        };
        let el3 = match &self.el3 {
            Some(e) => Some(e.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let sau = match &self.sau {
            Some(s) => Some(s.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let smm = match &self.smm {
            Some(s) => Some(s.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let translator = match &self.translator {
            Some(t) => Some(t.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let io_ports = match &self.io_ports {
            Some(r) => {
                let g = r
                    .lock()
                    .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))?;
                Some(postcard::to_allocvec(&*g).map_err(|e| SysError::Snapshot(e.to_string()))?)
            }
            None => None,
        };
        let guarded_ext = match &self.guarded_ext {
            Some(g) => Some(g.snapshot().map_err(SysError::Snapshot)?),
            None => None,
        };
        let extra_sysregs = match self.extra_sysregs.lock() {
            Ok(g) => g.clone(),
            Err(_p) => BTreeMap::new(),
        };
        Ok(ChipFrameV4 {
            chip_id: self.id,
            mmu_mode: self.mmu_mode().raw(),
            cpu: es.cpu,
            shadow_stack: es.shadow_stack,
            emu_fidelity: es.fidelity,
            bus,
            firewall,
            bus_fidelity: self.bus.fidelity().clone(),
            security: self.security,
            el3,
            sau,
            smm,
            translator,
            priv_level_override: self.priv_level_override,
            priv_guard: self.priv_guard,
            irq_vector: self.irq_vector,
            in_irq: self.in_irq,
            waiting_for_irq: self.waiting_for_irq,
            halted: self.halted,
            pending_irqs: self.pending_irqs.clone(),
            last_delivered_irq: self.last_delivered_irq,
            irq_count: self.irq_count,
            irq_return_stack: self.irq_return_stack.clone(),
            cycles: self.cycles,
            ram_ranges: self
                .ram_ranges
                .iter()
                .map(|&(b, s, p)| (b, s, p.bits()))
                .collect(),
            extra_sysregs,
            io_ports,
            auto_sync_paging: self.auto_sync_paging,
            riscv_timer_cmp: self.riscv_timer_cmp.load(Ordering::Relaxed),
            x86_iret_watches: self.x86_iret_watches.clone(),
            mmio_telemetry: self.mmio_telemetry.clone(),
            guarded_ext,
        })
    }

    pub(crate) fn import_v4_frame(&mut self, parts: ChipStateParts<'_>) -> Result<(), SysError> {
        let f = parts.frame;
        self.bus.restore_all(&f.bus)?;
        if let Some(ref fw_bytes) = f.firewall {
            let fw = decode_exact(fw_bytes, "firewall")?;
            self.bus.set_firewall(Some(fw));
        } else {
            self.bus.set_firewall(None);
        }
        match (&mut self.el3, &f.el3) {
            (Some(e), Some(b)) => e.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "EL3 attachment mismatch during v4 restore".to_string(),
                ));
            }
        }
        match (&mut self.sau, &f.sau) {
            (Some(s), Some(b)) => s.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "SAU attachment mismatch during v4 restore".to_string(),
                ));
            }
        }
        match (&mut self.smm, &f.smm) {
            (Some(s), Some(b)) => s.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "SMM attachment mismatch during v4 restore".to_string(),
                ));
            }
        }
        match (&self.translator, &f.translator) {
            (Some(t), Some((tag, b))) => t.restore(*tag, b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "translator attachment mismatch during v4 restore".to_string(),
                ));
            }
        }
        let mut es = self.emu.snapshot();
        es.cpu = f.cpu.clone();
        es.shadow_stack = f.shadow_stack.clone();
        es.fidelity = f.emu_fidelity.clone();
        self.emu.restore(&es);
        *self.bus.fidelity_mut() = f.bus_fidelity.clone();
        self.security = f.security;
        self.priv_level_override = f.priv_level_override;
        self.set_priv_guard(f.priv_guard);
        self.irq_vector = f.irq_vector;
        self.in_irq = f.in_irq;
        self.waiting_for_irq = f.waiting_for_irq;
        self.halted = f.halted;
        self.pending_irqs = f.pending_irqs.clone();
        self.last_delivered_irq = f.last_delivered_irq;
        self.irq_count = f.irq_count;
        self.irq_return_stack = f.irq_return_stack.clone();
        self.cycles = f.cycles;
        self.mmio_telemetry = f.mmio_telemetry.clone();
        self.auto_sync_paging = f.auto_sync_paging;
        if let Ok(mut g) = self.extra_sysregs.lock() {
            g.clone_from(&f.extra_sysregs);
        }
        self.riscv_timer_cmp
            .store(f.riscv_timer_cmp, Ordering::Relaxed);
        let old_iret_watches = self.x86_iret_watches.clone();
        self.x86_iret_watches.clone_from(&f.x86_iret_watches);
        for pa in old_iret_watches {
            let _re = self.reapply_watchpoints_in_range(pa, 1);
        }
        let dspace = self.default_space();
        for &pa in &f.x86_iret_watches {
            let _arm =
                self.emu
                    .mmu_mut()
                    .set_watchpoint(Address::new(dspace, pa), 1, true, false, true);
        }
        self.clear_x86_iret_breakpoints();
        match (&self.io_ports, &f.io_ports) {
            (Some(r), Some(b)) => {
                let decoded: IoPortRouter = decode_exact(b, "io_ports")?;
                if decoded.cmos_ram_len_invalid() {
                    return Err(SysError::Snapshot(
                        "invalid IoPortRouter snapshot during v4 restore".to_string(),
                    ));
                }
                *r.lock()
                    .map_err(|_| SysError::Snapshot("io_ports mutex poisoned".to_string()))? =
                    decoded;
            }
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "io_ports attachment mismatch during v4 restore".to_string(),
                ));
            }
        }
        self.sync_x86_iret_breakpoints();
        match (&mut self.guarded_ext, &f.guarded_ext) {
            (Some(g), Some(b)) => g.restore(b).map_err(SysError::Snapshot)?,
            (None, None) => {}
            _ => {
                return Err(SysError::Snapshot(
                    "guarded_ext attachment mismatch during v4 restore".to_string(),
                ));
            }
        }
        let _guarded_wps = self.sync_guarded_ext_watchpoints()?;
        self.reinstall_user_op_handler_pub();
        self.ignore_watch_once = false;
        self.fast_snap_active_epoch = 0;
        self.irq_unmask_trap.store(false, Ordering::Release);
        if self.emu.isa_info().arch == ArchId::Aarch64 {
            self.a64_sync_dirty.store(true, Ordering::Release);
            self.refresh_a64_fp_trap_flag();
        }
        self.emu.set_mmu_mode(parts.mode);
        if let Some(ref tr) = self.translator {
            tr.set_exec_ctx(self.priv_level(), self.security);
            let status = tr.paging_status();
            self.last_paging_token = status.token;
            self.last_code_paging_token = status.code_token;
            self.emu.mmu_mut().set_paging_enabled(status.enabled);
        } else {
            self.last_paging_token = 0;
            self.last_code_paging_token = 0;
            self.emu.mmu_mut().set_paging_enabled(false);
        }
        self.priv_level_atomic
            .store(self.priv_level(), Ordering::Relaxed);
        self.emu.mmu_mut().flush_all_tlbs();
        self.emu.clear_decode_cache();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush()?;
        }
        Ok(())
    }
}
