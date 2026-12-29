//! MMIO access capture state, [`CodeInjector`] bridge, and watchpoint-backed MMIO dispatch
//! shared between [`crate::Chip`] execution and TTD record/replay.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, FastSet};
use gndli_emu::{CodeInjector, CpuState, EmuExit, NondetPayload, TtdSession};
use gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};

use crate::bus::{BusError, checked_end};
use crate::chip::Chip;
use crate::chip_ttd::MmioReplayCursor;
use crate::error::{SysError, SysExit};
use crate::periph::VirtioMmio;
use crate::time::ChipId;
use crate::trust::{AccessKind, BusTxn};

#[derive(Default)]
pub(crate) struct MmioCaptureState {
    pub(crate) capturing: AtomicBool,
    pub(crate) reads: Mutex<Vec<(Address, u32)>>,
    pub(crate) writes: Mutex<Vec<(Address, u32)>>,
}

pub(crate) struct MmioBridgeInjector {
    pub(crate) capture: Arc<MmioCaptureState>,
    pub(crate) inner: Option<Box<dyn CodeInjector>>,
}

pub(crate) enum MmioDispatchMode<'a> {
    Live,
    Record(&'a mut TtdSession),
    Replay(&'a MmioReplayCursor),
}

impl CodeInjector for MmioBridgeInjector {
    #[inline]
    fn is_active(&self) -> bool {
        self.capture.capturing.load(Ordering::Acquire)
            || self.inner.as_deref().is_some_and(CodeInjector::is_active)
    }

    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_insn_start(addr, decoded, cpu);
        }
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_edge(from, to, is_indirect);
        }
    }

    fn on_cmp(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_cmp(addr, op, lhs, rhs, width);
        }
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        self.on_mem_read_atomic(addr, size, false);
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if self.capture.capturing.load(Ordering::Relaxed)
            && let Ok(mut r) = self.capture.reads.lock()
        {
            r.push((addr, size));
        }
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_mem_read_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        self.on_mem_write_atomic(addr, size, false);
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if self.capture.capturing.load(Ordering::Relaxed)
            && let Ok(mut w) = self.capture.writes.lock()
        {
            w.push((addr, size));
        }
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_mem_write_atomic(addr, size, is_atomic);
        }
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_pcode_op(addr, inst, effective_addr);
        }
    }
}

impl Chip {
    pub(crate) fn dispatch_mmio_instruction_with_mode(
        &mut self,
        first_addr: u64,
        first_is_write: bool,
        mut mode: MmioDispatchMode<'_>,
    ) -> Result<EmuExit, SysExit> {
        let space = self.default_space();
        let pc = self.emu.pc();
        let ctx = self.emu.context();
        let decoded = self
            .emu
            .decode_at(pc, ctx)
            .map_err(|exit| SysExit::EmuExit {
                chip: self.id,
                exit,
            })?;
        let load_sizes: Vec<usize> = decoded
            .ops
            .iter()
            .filter(|op| op.op == PcodeOp::Load && op.target_space == Some(space))
            .filter_map(|op| op.output.map(|v| (v.size as usize).clamp(1, 64)))
            .collect();
        let store_sizes: Vec<usize> = decoded
            .ops
            .iter()
            .filter(|op| op.op == PcodeOp::Store && op.target_space == Some(space))
            .filter_map(|op| op.inputs.get(2).map(|v| (v.size as usize).clamp(1, 64)))
            .collect();

        // Fast path: single-load or single-store MMIO instruction fully covered by one device.
        // Avoids cloning `EmuSnapshot` (and full `SoftMmu` CoW metadata) when no multi-access
        // straddle rollback is possible (only if the access is NOT straddling).
        let is_single_op = (load_sizes.len() + store_sizes.len()) == 1;
        let single_sz = load_sizes
            .first()
            .or_else(|| store_sizes.first())
            .copied()
            .unwrap_or(64) as u64;
        let cannot_straddle = is_single_op
            && self.bus.fully_covered_single(first_addr, single_sz)
            && (single_sz <= 1
                || self.bus.fully_covered_single(
                    first_addr.saturating_sub(single_sz - 1),
                    single_sz.saturating_mul(2) - 1,
                )
                || {
                    let lo = first_addr.saturating_sub(single_sz - 1);
                    let pre_len = first_addr - lo;
                    !self
                        .ram_ranges
                        .iter()
                        .any(|&(rb, rs, _)| lo < rb.saturating_add(rs) && rb < first_addr)
                        && (pre_len == 0 || !self.bus.overlaps_any(lo, pre_len))
                });
        let pre_step_snap = if cannot_straddle {
            None
        } else {
            Some(self.emu.snapshot())
        };
        let mut cleared: Vec<(u64, u64)> = Vec::new();
        let fast_mmio_wp = cannot_straddle
            && self.user_watchpoints.is_empty()
            && self.bus.stub_overrides().is_empty()
            && self.guarded_ext.is_none();
        let mut preloaded: FastSet<(u64, usize)> = FastSet::default();
        let mut load_idx = 0usize;
        let mut store_idx = 0usize;
        let mut cur_addr = first_addr;
        let mut cur_is_write = first_is_write;
        let mut restored_pre_snap = false;

        let priv_lvl = self.priv_level();
        let guarded_lvl = self.active_guarded_level();
        let result = (|| -> Result<EmuExit, SysExit> {
            for _attempt in 0..16 {
                if !cur_is_write {
                    let sz = load_sizes
                        .get(load_idx)
                        .copied()
                        .or_else(|| load_sizes.last().copied())
                        .unwrap_or(4);
                    if !self.bus.fully_covered_single(cur_addr, sz as u64) {
                        if let Some(ref snap) = pre_step_snap {
                            self.emu.restore(snap);
                            restored_pre_snap = true;
                        }
                        return Err(SysExit::BusFault {
                            chip: self.id,
                            addr: cur_addr,
                            reason: format!(
                                "straddling or partial MMIO read at {cur_addr:#x}+{sz}"
                            ),
                        });
                    }
                    if !preloaded.contains(&(cur_addr, sz)) {
                        let mut buf = [0u8; 64];
                        match &mut mode {
                            MmioDispatchMode::Live => {
                                let txn = BusTxn::cpu(
                                    self.id,
                                    cur_addr,
                                    sz as u32,
                                    AccessKind::Read,
                                    self.security,
                                    priv_lvl,
                                )
                                .with_guarded_level(guarded_lvl);
                                self.bus
                                    .read(&txn, &mut buf[..sz])
                                    .map_err(|e| map_bus_err(self.id, txn, e))?;
                            }
                            MmioDispatchMode::Record(ttd) => {
                                let txn = BusTxn::cpu(
                                    self.id,
                                    cur_addr,
                                    sz as u32,
                                    AccessKind::Read,
                                    self.security,
                                    priv_lvl,
                                )
                                .with_guarded_level(guarded_lvl);
                                self.bus
                                    .read(&txn, &mut buf[..sz])
                                    .map_err(|e| map_bus_err(self.id, txn, e))?;
                                let _seq = ttd.record_external_event(NondetPayload::MmioRead {
                                    space,
                                    addr: cur_addr,
                                    data: buf[..sz].to_vec(),
                                });
                            }
                            MmioDispatchMode::Replay(cursor) => {
                                cursor
                                    .next_mmio_read(space, cur_addr, &mut buf[..sz])
                                    .map_err(|reason| SysExit::HostTrap {
                                        chip: Some(self.id),
                                        reason,
                                    })?;
                            }
                        }
                        set_mmio_watchpoint(
                            self.emu.mmu_mut(),
                            Address::new(space, cur_addr),
                            sz as u64,
                            true,
                            true,
                            false,
                            fast_mmio_wp,
                        );
                        let _wr = self
                            .emu
                            .mmu_mut()
                            .write_phys_raw(Address::new(space, cur_addr), &buf[..sz]);
                        // Keep WRITE_WATCH active so RMW instructions still trap on their write.
                        set_mmio_watchpoint(
                            self.emu.mmu_mut(),
                            Address::new(space, cur_addr),
                            sz as u64,
                            false,
                            true,
                            true,
                            fast_mmio_wp,
                        );
                        cleared.push((cur_addr, sz as u64));
                        let _ins = preloaded.insert((cur_addr, sz));
                        load_idx += 1;
                    }
                } else {
                    let sz = store_sizes
                        .get(store_idx)
                        .copied()
                        .or_else(|| store_sizes.last().copied())
                        .unwrap_or(4);
                    if !self.bus.fully_covered_single(cur_addr, sz as u64) {
                        if let Some(ref snap) = pre_step_snap {
                            self.emu.restore(snap);
                            restored_pre_snap = true;
                        }
                        return Err(SysExit::BusFault {
                            chip: self.id,
                            addr: cur_addr,
                            reason: format!(
                                "straddling or partial MMIO write at {cur_addr:#x}+{sz}"
                            ),
                        });
                    }
                    let txn = BusTxn::cpu(
                        self.id,
                        cur_addr,
                        sz as u32,
                        AccessKind::Write,
                        self.security,
                        priv_lvl,
                    )
                    .with_guarded_level(guarded_lvl);
                    self.bus
                        .check_access(&txn)
                        .map_err(|e| map_bus_err(self.id, txn, e))?;
                    set_mmio_watchpoint(
                        self.emu.mmu_mut(),
                        Address::new(space, cur_addr),
                        sz as u64,
                        false,
                        true,
                        false,
                        fast_mmio_wp,
                    );
                    cleared.push((cur_addr, sz as u64));
                    store_idx += 1;
                }

                if let Ok(mut r) = self.mmio_capture.reads.lock() {
                    r.clear();
                }
                if let Ok(mut w) = self.mmio_capture.writes.lock() {
                    w.clear();
                }
                self.mmio_capture.capturing.store(true, Ordering::Release);
                let step_exit = self.step_insn_bypassing_bp(None);
                self.mmio_capture.capturing.store(false, Ordering::Release);
                let reads = match self.mmio_capture.reads.lock() {
                    Ok(mut r) => std::mem::take(&mut *r),
                    Err(_poisoned) => Vec::new(),
                };
                let writes = match self.mmio_capture.writes.lock() {
                    Ok(mut w) => std::mem::take(&mut *w),
                    Err(_poisoned) => Vec::new(),
                };

                if let EmuExit::Watchpoint {
                    addr: next_addr,
                    is_write: next_w,
                } = step_exit
                    && next_addr.space == space
                    && self.bus.contains_or_stub(next_addr.offset)
                {
                    cur_addr = next_addr.offset;
                    cur_is_write = next_w;
                    continue;
                }

                for (r_addr, r_size) in reads {
                    if r_addr.space != space {
                        continue;
                    }
                    let sz_u64 = u64::from(r_size);
                    let Some(r_pa) = self.translate_captured_va(r_addr.offset, false) else {
                        continue;
                    };
                    if self.bus.overlaps_any(r_pa, sz_u64)
                        && !self.bus.fully_covered_single(r_pa, sz_u64)
                    {
                        if let Some(ref snap) = pre_step_snap {
                            self.emu.restore(snap);
                            restored_pre_snap = true;
                        }
                        return Err(SysExit::BusFault {
                            chip: self.id,
                            addr: r_pa,
                            reason: format!("straddling RAM/MMIO read at {r_pa:#x}+{r_size}"),
                        });
                    }
                }

                for (w_addr, w_size) in writes {
                    if w_addr.space != space {
                        continue;
                    }
                    let sz_u64 = u64::from(w_size);
                    let Some(w_pa) = self.translate_captured_va(w_addr.offset, true) else {
                        continue;
                    };
                    if self.bus.overlaps_any(w_pa, sz_u64) {
                        if !self.bus.fully_covered_single(w_pa, sz_u64) {
                            if let Some(ref snap) = pre_step_snap {
                                self.emu.restore(snap);
                                restored_pre_snap = true;
                            }
                            return Err(SysExit::BusFault {
                                chip: self.id,
                                addr: w_pa,
                                reason: format!("straddling RAM/MMIO write at {w_pa:#x}+{w_size}"),
                            });
                        }
                        let sz = (w_size as usize).clamp(1, 64);
                        let mut buf = [0u8; 64];
                        let w_pa_addr = Address::new(space, w_pa);
                        let _clr_r = self
                            .emu
                            .mmu_mut()
                            .set_watchpoint(w_pa_addr, sz as u64, true, false, false);
                        let _rd = self.emu.mmu_mut().read_phys_raw(w_pa_addr, &mut buf[..sz]);
                        cleared.push((w_pa, sz as u64));
                        if !matches!(mode, MmioDispatchMode::Replay(_)) {
                            let txn = BusTxn::cpu(
                                self.id,
                                w_pa,
                                sz as u32,
                                AccessKind::Write,
                                self.security,
                                priv_lvl,
                            )
                            .with_guarded_level(guarded_lvl);
                            self.bus
                                .write(&txn, &buf[..sz])
                                .map_err(|e| map_bus_err(self.id, txn, e))?;
                            self.service_virtio_at(w_pa, space)
                                .map_err(|e| map_bus_err(self.id, txn, e))?;
                        }
                    }
                }
                return Ok(step_exit);
            }
            Err(SysExit::HostTrap {
                chip: Some(self.id),
                reason: format!("MMIO instruction at {pc} exceeded 16 watchpoint retries"),
            })
        })();

        if !restored_pre_snap {
            if fast_mmio_wp {
                let mmu = self.emu.mmu_mut();
                for (base, len) in cleared {
                    set_mmio_watchpoint(
                        mmu,
                        Address::new(space, base),
                        len,
                        true,
                        true,
                        true,
                        true,
                    );
                }
            } else {
                for (base, len) in cleared {
                    let _re = self.reapply_watchpoints_in_range(base, len);
                }
            }
        }
        result
    }

    pub(crate) fn service_virtio_at(
        &mut self,
        addr: u64,
        space: gndli_core::AddressSpaceId,
    ) -> Result<(), BusError> {
        let mut found: Option<u64> = None;
        self.bus.for_each_mapping_range(|base, size| {
            if found.is_none() && addr >= base && addr < base.saturating_add(size) {
                found = Some(base);
            }
        });
        let Some(base) = found else {
            return Ok(());
        };
        let has_pending = self
            .bus
            .device_as::<VirtioMmio>(base)
            .is_some_and(VirtioMmio::has_pending_notify);
        if !has_pending {
            return Ok(());
        }
        let processed = self.process_virtio_dma(base, space, |v, mem| v.process_pending(mem))?;
        let raised_irq = if processed > 0 {
            self.bus
                .device_as::<VirtioMmio>(base)
                .and_then(crate::bus::Peripheral::pending_irq)
        } else {
            None
        };
        if let Some(irq) = raised_irq {
            self.propagate_bus_irq(irq)?;
        }
        Ok(())
    }

    /// Clear watchpoint bits across `[start, start + len)` and restore every overlapping
    /// remaining user watchpoint, bus peripheral MMIO aperture, and stub override clamped
    /// to that interval.
    pub(crate) fn reapply_watchpoints_in_range(
        &mut self,
        start: u64,
        len: u64,
    ) -> Result<(), SysError> {
        if len == 0 {
            return Ok(());
        }
        let end = checked_end(start, len)?;
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .set_watchpoint(Address::new(space, start), len, true, true, false)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))?;

        for wp in self.user_watchpoints.values() {
            let wp_end = wp.addr.saturating_add(wp.len);
            let lo = start.max(wp.addr);
            let hi = end.min(wp_end);
            if lo < hi {
                self.emu
                    .mmu_mut()
                    .set_watchpoint(Address::new(space, lo), hi - lo, wp.read, wp.write, true)
                    .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
            }
        }
        let mut err: Option<SysError> = None;
        let mmu = self.emu.mmu_mut();
        self.bus.for_each_mapping_range(|base, size| {
            if err.is_some() {
                return;
            }
            let m_end = base.saturating_add(size);
            let lo = start.max(base);
            let hi = end.min(m_end);
            if lo < hi
                && let Err(f) =
                    mmu.set_watchpoint(Address::new(space, lo), hi - lo, true, true, true)
            {
                err = Some(SysError::InvalidConfig(f.to_string()));
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        for stub in self.bus.stub_overrides() {
            let s_end = stub.start.saturating_add(stub.size);
            let lo = start.max(stub.start);
            let hi = end.min(s_end);
            if lo < hi {
                self.emu
                    .mmu_mut()
                    .set_watchpoint(Address::new(space, lo), hi - lo, true, true, true)
                    .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
            }
        }
        self.reapply_firewall_carveouts_in_range(start, end)?;
        Ok(())
    }
}

#[inline]
fn set_mmio_watchpoint(
    mmu: &mut gndli_emu::SoftMmu,
    addr: Address,
    len: u64,
    read: bool,
    write: bool,
    enabled: bool,
    transient: bool,
) {
    if transient
        && matches!(
            mmu.set_watchpoint_transient(addr, len, read, write, enabled),
            Ok(true)
        )
    {
        return;
    }
    let _res = mmu.set_watchpoint(addr, len, read, write, enabled);
}

/// Fast synchronous MMIO hook bypassing full JIT exit / watchpoint toggling for simple
/// single-scalar reads and writes on non-VirtIO, non-PPB peripherals.
#[cfg(any(feature = "jit", feature = "wasm-jit"))]
pub(crate) struct ChipFastMmio<'a> {
    pub(crate) allow_fast_mmio: bool,
    pub(crate) chip_id: crate::ChipId,
    pub(crate) bus: &'a mut crate::bus::BusRouter,
    pub(crate) security: crate::SecurityState,
    pub(crate) priv_lvl: u8,
    pub(crate) is_cortex_m: bool,
    pub(crate) has_virtio: bool,
    pub(crate) sanitizer: Option<&'a Arc<Mutex<crate::kmemleak::SysSanitizerSuite>>>,
}

#[cfg(any(feature = "jit", feature = "wasm-jit"))]
impl gndli_jit::JitMmioHook for ChipFastMmio<'_> {
    fn try_read(&mut self, addr: u64, size: u32) -> Option<u64> {
        if !self.allow_fast_mmio || self.has_virtio || (self.is_cortex_m && addr >= 0xE000_0000) {
            return None;
        }
        if !matches!(size, 1 | 2 | 4 | 8) || !self.bus.fully_covered_single(addr, u64::from(size)) {
            return None;
        }
        let txn = BusTxn::cpu(
            self.chip_id,
            addr,
            size,
            AccessKind::Read,
            self.security,
            self.priv_lvl,
        );
        let mut buf = [0u8; 8];
        match self.bus.read(&txn, &mut buf[..size as usize]) {
            Ok(()) => Some(u64::from_le_bytes(buf)),
            Err(_err) => None,
        }
    }

    fn try_write(&mut self, addr: u64, value: u64, size: u32) -> bool {
        if !self.allow_fast_mmio || self.has_virtio || (self.is_cortex_m && addr >= 0xE000_0000) {
            return false;
        }
        if !matches!(size, 1 | 2 | 4 | 8) || !self.bus.fully_covered_single(addr, u64::from(size)) {
            return false;
        }
        let txn = BusTxn::cpu(
            self.chip_id,
            addr,
            size,
            AccessKind::Write,
            self.security,
            self.priv_lvl,
        );
        let bytes = value.to_le_bytes();
        self.bus.write(&txn, &bytes[..size as usize]).is_ok()
    }

    fn observes_ram(&self) -> bool {
        self.sanitizer.is_some()
    }

    fn on_ram_read(&mut self, pc: u64, addr: u64, size: u32, is_atomic: bool) {
        if let Some(suite) = self.sanitizer
            && let Ok(mut guard) = suite.lock()
        {
            guard.record_read(self.chip_id, pc, addr, size, is_atomic);
        }
    }

    fn on_ram_write(&mut self, pc: u64, addr: u64, size: u32, is_atomic: bool) {
        if let Some(suite) = self.sanitizer
            && let Ok(mut guard) = suite.lock()
        {
            guard.record_write(self.chip_id, pc, addr, size, is_atomic);
        }
    }
}

impl Chip {
    /// Install an internal [`CodeInjector`] (such as `SysSanitizerInjector`) while leaving
    /// `has_user_code_injector` untouched so fast MMIO bridging stays accurate.
    pub(crate) fn set_internal_code_injector(&mut self, injector: Option<Box<dyn CodeInjector>>) {
        self.emu
            .set_code_injector(Some(Box::new(MmioBridgeInjector {
                capture: Arc::clone(&self.mmio_capture),
                inner: injector,
            })));
    }

    /// Diagnose how Tier-2 JIT lowering classifies a single instruction at `(addr, ctx_w0)`.
    #[must_use]
    pub fn diagnose_jit_inst(&mut self, addr: Address, ctx_w0: u32) -> String {
        match self.jit.as_ref() {
            Some(jit) => jit.diagnose_inst_lowering(&mut self.emu, addr, ctx_w0),
            None => String::from("jit_disabled"),
        }
    }

    /// Execute one JIT slice on `self`, enabling the direct single-scalar MMIO hook when paging,
    /// user watchpoints, user code injectors, stub overrides, VirtIO, and guarded extensions are
    /// inactive, and attaching the active [`crate::kmemleak::SysSanitizerSuite`] RAM observer when
    /// per-access sanitizer hooks (`KASAN`/`KMSAN`/`KTSAN`) are enabled.
    pub(crate) fn run_jit_slice(&mut self, max_insns: u64) -> Result<EmuExit, SysError> {
        let san_active = self.sync_sanitizer_jit()?;
        #[cfg(any(feature = "jit", feature = "wasm-jit"))]
        let priv_lvl = self.priv_level();
        #[cfg(not(any(feature = "jit", feature = "wasm-jit")))]
        let _unused_san = san_active;
        let Some(jit) = self.jit.as_mut() else {
            return Ok(self.emu.run(max_insns));
        };
        #[cfg(any(feature = "jit", feature = "wasm-jit"))]
        {
            #[cfg(target_family = "wasm")]
            if san_active {
                let _unused_jit = jit;
                return Ok(self.emu.run(max_insns));
            }
            let allow_fast_mmio = !self.has_user_code_injector
                && !self.has_virtio_device
                && self.user_watchpoints.is_empty()
                && self.guarded_ext.is_none()
                && self.bus.stub_overrides().is_empty()
                && !self.emu.mmu().paging_enabled();
            let sanitizer = if san_active {
                self.sanitizer_suite.as_ref()
            } else {
                None
            };
            if allow_fast_mmio || sanitizer.is_some() {
                let mut hook = ChipFastMmio {
                    allow_fast_mmio,
                    chip_id: self.id,
                    has_virtio: self.has_virtio_device,
                    bus: &mut self.bus,
                    security: self.security,
                    priv_lvl,
                    is_cortex_m: self.cortex_m_rt.is_some(),
                    sanitizer,
                };
                return jit
                    .run_with_mmio(&mut self.emu, max_insns, &mut hook)
                    .map_err(SysError::from);
            }
        }
        jit.run(&mut self.emu, max_insns).map_err(SysError::from)
    }
}

#[derive(Clone, Copy)]
struct PendingHostVirtq {
    base: u64,
    queue_idx: u16,
}

fn map_bus_err(chip: ChipId, txn: BusTxn, err: BusError) -> SysExit {
    match err {
        BusError::TrustViolation { addr, reason } => SysExit::TrustViolation {
            chip,
            addr,
            initiator: txn.initiator,
            security: txn.security,
            reason,
        },
        BusError::Unmodeled { addr, component } => SysExit::UnmodeledAccess {
            chip,
            addr,
            size: txn.size,
            component,
        },
        BusError::PluginPanic { component } => SysExit::HostTrap {
            chip: Some(chip),
            reason: format!("plugin `{component}` panicked"),
        },
        other => SysExit::BusFault {
            chip,
            addr: txn.addr,
            reason: other.to_string(),
        },
    }
}

impl Chip {
    pub(crate) fn gic(&self) -> Option<&crate::periph::GicV3> {
        self.gic_base
            .and_then(|b| self.bus.device_as::<crate::periph::GicV3>(b))
    }

    #[inline]
    pub(crate) fn read_cached_reg(&self, slot: crate::chip_traps_a64::CachedRegSlot) -> u64 {
        if slot.size == 0 {
            return 0;
        }
        let mut buf = [0u8; 8];
        let n = usize::from(slot.size).min(8);
        self.emu.cpu().reg_file.read_raw(
            self.emu.isa_info().register_space,
            slot.offset,
            &mut buf[..n],
        );
        u64::from_le_bytes(buf)
    }

    #[inline]
    pub(crate) fn read_cached_cpsr(&self) -> u64 {
        self.read_cached_reg(self.irq_regs.cpsr)
    }

    fn propagate_bus_irq(&mut self, irq: u32) -> Result<(), BusError> {
        if let Some(gb) = self.gic_base {
            if let Some(gic) = self.bus.device_as::<crate::periph::GicV3>(gb) {
                gic.set_pending(irq)?;
                if !(self.auto_sync_paging
                    && matches!(
                        self.emu.isa_info().arch,
                        gndli_core::ArchId::Aarch64
                            | gndli_core::ArchId::Arm
                            | gndli_core::ArchId::Thumb
                    ))
                    && let Some(top) = crate::bus::Peripheral::pending_irq(gic)
                {
                    let _ins = self.pending_irqs.insert(top);
                }
            }
        } else {
            let _ins = self.pending_irqs.insert(irq);
        }
        Ok(())
    }

    pub(crate) fn flush_host_virtio_queues(&mut self) -> Result<usize, SysError> {
        let mut items = [PendingHostVirtq {
            base: 0,
            queue_idx: 0,
        }; 16];
        let mut count = 0usize;
        let mut overflow = Vec::new();
        self.bus.for_each_device(|base, dev| {
            if let Some(virtio) = dev.as_any().downcast_ref::<VirtioMmio>()
                && let Some(q_idx) = virtio.pending_host_queue()
            {
                let item = PendingHostVirtq {
                    base,
                    queue_idx: q_idx,
                };
                if count < items.len() {
                    items[count] = item;
                    count += 1;
                } else {
                    overflow.push(item);
                }
            }
        });
        if count == 0 && overflow.is_empty() {
            return Ok(0);
        }
        let space = self.default_space();
        let mut total = 0usize;
        for &item in items[..count].iter().chain(overflow.iter()) {
            total += self.process_virtio_dma(item.base, space, |v, mem| {
                v.process_queue(usize::from(item.queue_idx), mem)
            })?;
        }
        if total > 0 {
            self.waiting_for_irq = false;
        }
        Ok(total)
    }

    pub(crate) fn poll_peripheral_irqs(&mut self) -> Result<(), SysError> {
        let _flushed = self.flush_host_virtio_queues()?;
        let gic_base = self.gic_base;
        let mut raw_irqs = [0u32; 32];
        let mut raw_len = 0usize;
        let mut overflow = Vec::new();
        self.bus.for_each_device(|base, dev| {
            if Some(base) == gic_base {
                return;
            }
            if let Some(irq) = dev.pending_irq() {
                let irqs = dev.pending_irqs();
                if irqs.len() <= 1 {
                    if raw_len < raw_irqs.len() {
                        raw_irqs[raw_len] = irq;
                        raw_len += 1;
                    } else {
                        overflow.push(irq);
                    }
                } else {
                    for id in irqs {
                        if raw_len < raw_irqs.len() {
                            raw_irqs[raw_len] = id;
                            raw_len += 1;
                        } else {
                            overflow.push(id);
                        }
                    }
                }
            }
        });
        for &irq in raw_irqs[..raw_len].iter().chain(overflow.iter()) {
            self.propagate_bus_irq(irq)?;
        }
        if self.auto_sync_paging && self.emu.isa_info().arch == gndli_core::ArchId::Riscv64 {
            self.sync_riscv_plic();
        }
        if self.waiting_for_irq
            && self.emu.isa_info().arch == gndli_core::ArchId::X86_64
            && let Some(ref router) = self.io_ports
            && let Ok(guard) = router.lock()
            && guard.has_pending_pic_irq()
        {
            self.waiting_for_irq = false;
        }
        Ok(())
    }

    pub(crate) fn deliver_pending_irq_if_ready(&mut self) {
        if self.cortex_m_rt.is_some() || self.pending_irqs.is_empty() || self.halted {
            return;
        }
        self.waiting_for_irq = false;
        let Some(&irq) = self.pending_irqs.first() else {
            return;
        };
        if let Some(vec_addr) = self.irq_vector {
            if self.in_irq {
                return;
            }
            let _removed = self.pending_irqs.remove(&irq);
            let ret_pc = self.emu.pc().offset;
            self.irq_return_stack.push(ret_pc);
            if let Some(el3) = &mut self.el3 {
                el3.elr_el1 = ret_pc;
                el3.spsr_el1 = u64::from(el3.current_el.as_u8()) << 2;
            }
            let space = self.default_space();
            self.emu.set_pc(Address::new(space, vec_addr));
            self.in_irq = true;
            self.last_delivered_irq = Some(irq);
            self.irq_count = self.irq_count.saturating_add(1);
        } else {
            let _removed = self.pending_irqs.remove(&irq);
            self.last_delivered_irq = Some(irq);
            self.irq_count = self.irq_count.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ToggleInjector(bool);

    impl CodeInjector for ToggleInjector {
        fn is_active(&self) -> bool {
            self.0
        }
    }

    struct DefaultActiveInjector;

    impl CodeInjector for DefaultActiveInjector {}

    #[test]
    fn mmio_bridge_injector_is_active_tracks_capture_and_inner() {
        let capture = Arc::new(MmioCaptureState::default());
        let mut bridge = MmioBridgeInjector {
            capture: Arc::clone(&capture),
            inner: None,
        };
        assert!(!bridge.is_active());

        capture.capturing.store(true, Ordering::Release);
        assert!(bridge.is_active());
        capture.capturing.store(false, Ordering::Release);
        assert!(!bridge.is_active());

        bridge.inner = Some(Box::new(ToggleInjector(false)));
        assert!(!bridge.is_active());
        capture.capturing.store(true, Ordering::Release);
        assert!(bridge.is_active());
        capture.capturing.store(false, Ordering::Release);

        bridge.inner = Some(Box::new(ToggleInjector(true)));
        assert!(bridge.is_active());

        bridge.inner = Some(Box::new(DefaultActiveInjector));
        assert!(bridge.is_active());
    }
}
