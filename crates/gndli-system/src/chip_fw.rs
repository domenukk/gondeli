//! Firewall RAM carveout watchpoints, VirtIO DMA routing, shared-RAM SMC sync, and
//! opt-in guarded-mode extension helpers for [`Chip`].

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::Address;
use gndli_emu::{EmuExit, SharedRamRegion};
use gndli_sleigh::PcodeOp;

use crate::bus::{BusError, checked_end};
use crate::chip::Chip;
use crate::error::{SysError, SysExit};
use crate::firewall_ip::{FirewalledPhysMem, IommuPhysMem, VirtioDmaConfig};
use crate::mmu::{Aarch64GuardedExt, Armv7LpaeMmu, ChipTranslator, GuardedLevel, SoftMmuPhys};
use crate::periph::VirtioMmio;
use crate::sys_userops::A64_KEY_CNTFRQ_EL0;
use crate::trust::{AccessKind, BusTxn, FirewallRange, InitiatorId};
use crate::world_taint::WorldTaintTracker;

/// MMIO apertures strictly larger than `1 MiB` defer SoftMMU watchpoint page materialization
/// until first guest touch so multi-gigabyte PCIe/SoC regions map in `O(1)` time and memory.
pub const LAZY_MMIO_OVERLAY_THRESHOLD: u64 = 1024 * 1024;

pub(crate) struct A64FpMaskGuard {
    pub(crate) mask: Arc<std::sync::atomic::AtomicU8>,
    pub(crate) saved: u8,
}

impl Drop for A64FpMaskGuard {
    fn drop(&mut self) {
        self.mask
            .store(self.saved, std::sync::atomic::Ordering::Release);
    }
}

impl Chip {
    /// Update this chip's nominal clock frequency in Hz (clamped to `>= 1`).
    pub fn set_clock_hz(&mut self, clock_hz: u64) {
        self.clock_hz = clock_hz.max(1);
    }

    /// Attach or detach the opt-in [`Aarch64GuardedExt`] guarded-mode extension, automatically
    /// arming (or clearing) write watchpoints for its `ro_ranges` over mapped RAM.
    pub fn set_guarded_ext(&mut self, ext: Option<Aarch64GuardedExt>) {
        self.guarded_ext = ext;
        let _armed = self.sync_guarded_ext_watchpoints();
    }

    /// Return the active [`GuardedLevel`] of the attached guarded extension, or
    /// [`GuardedLevel::None`] when detached or disabled.
    /// Return the active [`GuardedLevel`] on this chip (`GuardedLevel::None` when disabled).
    #[must_use]
    pub fn active_guarded_level(&self) -> GuardedLevel {
        self.guarded_ext
            .as_ref()
            .map_or(GuardedLevel::None, Aarch64GuardedExt::active_guarded_level)
    }

    /// Configure the AArch64 `CNTFRQ_EL0` generic-timer frequency reported to guest `MRS` reads
    /// (updating both `extra_sysregs` for `SystemRegisterRead` userops and the architectural
    /// `cntfrq_el0` SLEIGH register when present).
    pub fn set_a64_cntfrq_hz(&mut self, hz: u64) {
        self.set_a64_sysreg(A64_KEY_CNTFRQ_EL0, hz);
        if self
            .emu
            .isa_info()
            .registers
            .by_name("cntfrq_el0")
            .is_some()
        {
            let _w = self.emu.set_reg("cntfrq_el0", u128::from(hz));
        }
    }

    /// Set a synthetic/IMPDEF AArch64 system register keyed by [`crate::encode_a64_sysreg_key`].
    pub fn set_a64_sysreg(&mut self, key: u32, val: u64) {
        if let Ok(mut guard) = self.extra_sysregs.lock() {
            let _prev = guard.insert(key, val);
        }
    }

    /// Read a synthetic/IMPDEF AArch64 system register keyed by [`crate::encode_a64_sysreg_key`].
    #[must_use]
    pub fn a64_sysreg(&self, key: u32) -> Option<u64> {
        match self.extra_sysregs.lock() {
            Ok(guard) => guard.get(&key).copied(),
            Err(_poisoned) => None,
        }
    }

    pub(crate) fn check_peripheral_no_ram_overlap(
        &self,
        base: u64,
        size: u64,
    ) -> Result<(), crate::error::SysError> {
        let end = checked_end(base, size)?;
        if self
            .ram_ranges
            .iter()
            .any(|&(rb, rs, _)| base < rb.saturating_add(rs) && rb < end)
        {
            return Err(crate::error::SysError::Bus(BusError::Overlap {
                start: base,
                size,
                existing: "mapped RAM/SRAM".to_string(),
            }));
        }
        let space = self.default_space();
        if self
            .emu
            .mmu()
            .shared_ram_regions()
            .iter()
            .any(|att| att.space == space && base < att.end && att.base < end)
        {
            return Err(crate::error::SysError::Bus(BusError::Overlap {
                start: base,
                size,
                existing: "shared RAM".to_string(),
            }));
        }
        Ok(())
    }

    pub(crate) fn install_mmio_overlay_impl(
        &mut self,
        base: u64,
        size: u64,
    ) -> Result<(), crate::error::SysError> {
        if size > LAZY_MMIO_OVERLAY_THRESHOLD {
            self.has_lazy_mmio_aperture = true;
            return Ok(());
        }
        let space = self.default_space();
        let perms = gndli_emu::PagePerm::RW
            | gndli_emu::PagePerm::INIT
            | gndli_emu::PagePerm::READ_WATCH
            | gndli_emu::PagePerm::WRITE_WATCH;
        self.emu
            .mmu_mut()
            .map_range(Address::new(space, base), size, perms)
            .map_err(|f| crate::error::SysError::InvalidConfig(f.to_string()))
    }

    pub(crate) fn try_materialize_lazy_mmio_page(
        &mut self,
        fault_addr: Address,
        fault_is_phys: bool,
    ) -> bool {
        if !self.has_lazy_mmio_aperture || fault_addr.space != self.default_space() {
            return false;
        }
        let space = self.default_space();
        if self.emu.mmu().paging_enabled() {
            if !fault_is_phys {
                return false;
            }
            if let Some(ChipTranslator::Aarch64(ref tr)) = self.translator
                && tr.ctx.peek_last_a64_fault().is_some()
            {
                return false;
            }
        }
        let pa = fault_addr.offset;
        let Some((map_base, map_size)) = self.bus.covering_range_or_stub(pa) else {
            return false;
        };
        let mut probe = [0u8; 1];
        if self
            .emu
            .mmu()
            .read_phys_raw(Address::new(space, pa), &mut probe)
            .is_ok()
        {
            return false;
        }
        let page_mask = (gndli_emu::PAGE_SIZE as u64) - 1;
        let page_lo = pa & !page_mask;
        let page_hi = page_lo.saturating_add(gndli_emu::PAGE_SIZE as u64);
        let lo = page_lo.max(map_base);
        let hi = page_hi.min(map_base.saturating_add(map_size));
        if hi <= lo {
            return false;
        }
        let perms = gndli_emu::PagePerm::RW
            | gndli_emu::PagePerm::INIT
            | gndli_emu::PagePerm::READ_WATCH
            | gndli_emu::PagePerm::WRITE_WATCH;
        self.emu
            .mmu_mut()
            .map_range(Address::new(space, lo), hi - lo, perms)
            .is_ok()
    }

    /// Synchronize write watchpoints for the attached [`Aarch64GuardedExt`]'s `ro_ranges`
    /// independently of any [`crate::BusFirewall`] rules.
    pub fn sync_guarded_ext_watchpoints(&mut self) -> Result<usize, SysError> {
        let old = std::mem::take(&mut self.guarded_ro_carveouts);
        for range in old {
            self.reapply_watchpoints_in_range(range.start, range.size)?;
        }
        let ranges: Vec<FirewallRange> = self.guarded_ext.as_ref().map_or_else(Vec::new, |ext| {
            ext.ro_ranges()
                .iter()
                .map(|r| FirewallRange {
                    start: r.start,
                    size: r.size,
                })
                .collect()
        });
        let armed = self.arm_backing_watchpoints(&ranges, false, true)?;
        let count = armed.len();
        self.guarded_ro_carveouts = armed;
        Ok(count)
    }

    /// Install a live [`Armv7LpaeMmu`] translator onto this chip's `SoftMmu`, retaining it in
    /// `self.translator` so `sync_mmu_mode()` updates PL/security and snapshots preserve it.
    pub fn set_armv7_lpae_translator(
        &mut self,
        mmu: Arc<Mutex<Armv7LpaeMmu>>,
    ) -> Result<(), SysError> {
        let tr = ChipTranslator::from_armv7_lpae(mmu);
        let enabled = tr.is_enabled();
        self.set_translator(Some(tr));
        self.emu.mmu_mut().set_paging_enabled(enabled);
        self.emu.mmu_mut().flush_all_tlbs();
        self.flush_jit_full()
    }

    /// Borrow the attached [`Aarch64GuardedExt`], if any.
    #[must_use]
    pub const fn guarded_ext(&self) -> Option<&Aarch64GuardedExt> {
        self.guarded_ext.as_ref()
    }

    /// Mutably borrow the attached [`Aarch64GuardedExt`], if any.
    pub fn guarded_ext_mut(&mut self) -> Option<&mut Aarch64GuardedExt> {
        self.guarded_ext.as_mut()
    }

    /// Attach an optional [`WorldTaintTracker`] used for DMA boundary events on this chip.
    pub fn set_taint_tracker(&mut self, tracker: Option<Arc<Mutex<WorldTaintTracker>>>) {
        self.taint_tracker = tracker;
    }

    /// Borrow the optional [`WorldTaintTracker`] attached to this chip.
    #[must_use]
    pub const fn taint_tracker(&self) -> Option<&Arc<Mutex<WorldTaintTracker>>> {
        self.taint_tracker.as_ref()
    }

    /// Configure DMA translation/firewall routing for the [`VirtioMmio`] mapped at `mmio_base`.
    pub fn set_virtio_dma_config(&mut self, mmio_base: u64, config: Option<VirtioDmaConfig>) {
        if let Some(cfg) = config {
            let _prev = self.virtio_dma.insert(mmio_base, cfg);
        } else {
            let _prev = self.virtio_dma.remove(&mmio_base);
        }
    }

    /// Return the effective [`VirtioDmaConfig`] for the [`VirtioMmio`] at `mmio_base`, checking
    /// the device itself first and then the chip-level table.
    #[must_use]
    pub fn virtio_dma_config(&self, mmio_base: u64) -> Option<VirtioDmaConfig> {
        if let Some(virtio) = self.bus.device_as::<VirtioMmio>(mmio_base)
            && let Some(cfg) = virtio.dma_config()
        {
            return Some(cfg.clone());
        }
        self.virtio_dma.get(&mmio_base).cloned()
    }

    /// Attach a coherent [`SharedRamRegion`] into this chip's default address space at `base`,
    /// rejecting overlaps with mapped peripherals.
    pub fn attach_shared_ram(
        &mut self,
        base: u64,
        region: SharedRamRegion,
    ) -> Result<(), SysError> {
        let size = region.size();
        let _end = checked_end(base, size)?;
        if self.bus.overlaps_any(base, size) {
            return Err(SysError::Bus(BusError::Overlap {
                start: base,
                size,
                existing: "mapped peripheral".to_string(),
            }));
        }
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .attach_shared_ram(space, base, region)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
        if self.guarded_ext.is_some() {
            let _armed = self.sync_guarded_ext_watchpoints()?;
        }
        self.flush_jit_full()?;
        self.emu.mmu_mut().flush_all_tlbs();
        Ok(())
    }

    /// Detach a [`SharedRamRegion`] mapped at `base` in this chip's default address space.
    pub fn detach_shared_ram(&mut self, base: u64) -> Result<Option<SharedRamRegion>, SysError> {
        let space = self.default_space();
        let removed = self.emu.mmu_mut().detach_shared_ram(space, base);
        if removed.is_some() {
            self.flush_jit_full()?;
            self.emu.mmu_mut().flush_all_tlbs();
        }
        Ok(removed)
    }

    /// Flush this chip's decode cache and JIT engine if any attached [`SharedRamRegion`]
    /// experienced a cross-core code-page modification since the previous check.
    pub fn sync_shared_ram_smc(&mut self) -> Result<bool, SysError> {
        if self.emu.mmu_mut().has_shared_ram_smc_since() {
            self.flush_jit_full()?;
            self.emu.mmu_mut().flush_all_tlbs();
            return Ok(true);
        }
        Ok(false)
    }

    /// Synchronize read/write watchpoints for protected fabric-firewall RAM carveouts.
    ///
    /// Only ranges overlapping mapped RAM (and not mapped MMIO) are armed, leaving unprotected
    /// DRAM on the full-speed JIT path. Returns the number of armed carveout ranges.
    pub fn set_firewall_carveouts(&mut self, ranges: &[FirewallRange]) -> Result<usize, SysError> {
        let old = std::mem::take(&mut self.firewall_carveouts);
        for range in old {
            self.reapply_watchpoints_in_range(range.start, range.size)?;
        }
        let armed = self.arm_backing_watchpoints(ranges, true, true)?;
        let count = armed.len();
        self.firewall_carveouts = armed;
        Ok(count)
    }

    fn arm_backing_watchpoints(
        &mut self,
        ranges: &[FirewallRange],
        read: bool,
        write: bool,
    ) -> Result<Vec<FirewallRange>, SysError> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let space = self.default_space();
        let mut backing_ranges: Vec<FirewallRange> = self
            .ram_ranges
            .iter()
            .map(|&(rb, rs, _)| FirewallRange {
                start: rb,
                size: rs,
            })
            .collect();
        for att in self.emu.mmu().shared_ram_regions() {
            if att.space == space && att.end > att.base {
                backing_ranges.push(FirewallRange {
                    start: att.base,
                    size: att.end - att.base,
                });
            }
        }
        let mut armed = Vec::new();
        for &range in ranges {
            if range.size == 0 {
                continue;
            }
            let Some(r_end) = range.start.checked_add(range.size) else {
                continue;
            };
            let mut overlaps = Vec::new();
            for &br in &backing_ranges {
                let lo = range.start.max(br.start);
                let hi = r_end.min(br.start.saturating_add(br.size));
                if lo < hi {
                    overlaps.push(FirewallRange {
                        start: lo,
                        size: hi - lo,
                    });
                }
            }
            for ov in overlaps {
                self.emu
                    .mmu_mut()
                    .set_watchpoint(Address::new(space, ov.start), ov.size, read, write, true)
                    .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
                armed.push(ov);
            }
        }
        if !armed.is_empty() {
            self.emu.mmu_mut().flush_all_tlbs();
            if let Some(jit) = self.jit.as_mut() {
                let _flushed = jit.flush_data_tlbs(&self.emu)?;
            }
        }
        Ok(armed)
    }

    /// Return `true` if `addr` falls within any armed firewall or guarded-extension RO carveout.
    #[must_use]
    pub fn is_firewall_carveout(&self, addr: u64) -> bool {
        self.firewall_carveouts
            .iter()
            .chain(self.guarded_ro_carveouts.iter())
            .any(|r| addr >= r.start && addr < r.start.saturating_add(r.size))
    }

    pub(crate) fn reapply_firewall_carveouts_in_range(
        &mut self,
        start: u64,
        end: u64,
    ) -> Result<(), SysError> {
        let space = self.default_space();
        for (ranges, read) in [
            (&self.firewall_carveouts, true),
            (&self.guarded_ro_carveouts, false),
        ] {
            for r in ranges {
                let r_end = r.start.saturating_add(r.size);
                let lo = start.max(r.start);
                let hi = end.min(r_end);
                if lo < hi {
                    self.emu
                        .mmu_mut()
                        .set_watchpoint(Address::new(space, lo), hi - lo, read, true, true)
                        .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
                }
            }
        }
        Ok(())
    }

    /// Evaluate a CPU watchpoint inside a firewall RAM carveout (or `Aarch64GuardedExt`
    /// `ro_ranges`), mirroring `dispatch_mmio_instruction_with_mode`'s multi-attempt retry loop:
    /// checks only the trapped access's address and direction (`Read` vs `Write`), clears only
    /// that direction's watchpoint, steps the instruction (handling multi-access ops like
    /// `STP`/`LDP` and 2-address load+store ops like `CALL [ro]`/`PUSH [ro]`/`MOVS` without
    /// false `TrustViolation`s), and unconditionally re-arms all cleared watchpoints.
    pub(crate) fn handle_firewall_carveout_watchpoint(
        &mut self,
        first_addr: u64,
        first_is_write: bool,
    ) -> Result<EmuExit, SysExit> {
        const MAX_CARVEOUT_ATTEMPTS: usize = 32;
        struct ClearedCarveoutSpan {
            addr: u64,
            len: u64,
            is_write: bool,
        }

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
        let load_sizes: Vec<u64> = decoded
            .ops
            .iter()
            .filter(|op| op.op == PcodeOp::Load && op.target_space == Some(space))
            .filter_map(|op| op.output.map(|v| u64::from(v.size.clamp(1, 64))))
            .collect();
        let store_sizes: Vec<u64> = decoded
            .ops
            .iter()
            .filter(|op| op.op == PcodeOp::Store && op.target_space == Some(space))
            .filter_map(|op| op.inputs.get(2).map(|v| u64::from(v.size.clamp(1, 64))))
            .collect();
        let priv_lvl = self.guarded_ext.as_ref().map_or_else(
            || self.priv_level(),
            |g| g.effective_priv_level(self.priv_level()),
        );
        let guarded_lvl = self.active_guarded_level();

        let mut cleared: Vec<ClearedCarveoutSpan> = Vec::new();
        let mut load_idx = 0usize;
        let mut store_idx = 0usize;
        let mut cur_addr = first_addr;
        let mut cur_is_write = first_is_write;

        let result = (|| -> Result<EmuExit, SysExit> {
            for _attempt in 0..MAX_CARVEOUT_ATTEMPTS {
                let cur_len = if cur_is_write {
                    let sz = store_sizes
                        .get(store_idx)
                        .copied()
                        .or_else(|| store_sizes.last().copied())
                        .unwrap_or(64);
                    store_idx = store_idx.saturating_add(1);
                    sz
                } else {
                    let sz = load_sizes
                        .get(load_idx)
                        .copied()
                        .or_else(|| load_sizes.last().copied())
                        .unwrap_or(64);
                    load_idx = load_idx.saturating_add(1);
                    sz
                };
                if cleared
                    .iter()
                    .any(|c| c.addr == cur_addr && c.is_write == cur_is_write && c.len >= cur_len)
                {
                    return Err(SysExit::BusFault {
                        chip: self.id,
                        addr: cur_addr,
                        reason: format!(
                            "repeated carveout watchpoint without progress at {cur_addr:#x}+{cur_len}"
                        ),
                    });
                }
                if cur_addr.checked_add(cur_len).is_none() {
                    return Err(SysExit::BusFault {
                        chip: self.id,
                        addr: cur_addr,
                        reason: format!("overflowing carveout access at {cur_addr:#x}+{cur_len}"),
                    });
                }
                if self.bus.overlaps_any(cur_addr, cur_len) {
                    return Err(SysExit::BusFault {
                        chip: self.id,
                        addr: cur_addr,
                        reason: format!("straddling RAM/MMIO access at {cur_addr:#x}+{cur_len}"),
                    });
                }
                let kind = if cur_is_write {
                    AccessKind::Write
                } else {
                    AccessKind::Read
                };
                let txn = BusTxn::cpu(
                    self.id,
                    cur_addr,
                    cur_len as u32,
                    kind,
                    self.security,
                    priv_lvl,
                )
                .with_guarded_level(guarded_lvl)
                .with_initiator_pc(pc.offset);
                if cur_is_write
                    && let Some(ref ext) = self.guarded_ext
                    && let Err(reason) = ext.check_phys_write(cur_addr, cur_len)
                {
                    return Err(SysExit::TrustViolation {
                        chip: self.id,
                        addr: cur_addr,
                        initiator: txn.initiator,
                        security: txn.security,
                        reason,
                    });
                }
                if let Some(fw) = self.bus.fabric_firewall()
                    && let Err(reason) = fw.check(&txn)
                {
                    return Err(SysExit::TrustViolation {
                        chip: self.id,
                        addr: cur_addr,
                        initiator: txn.initiator,
                        security: txn.security,
                        reason,
                    });
                }
                self.emu
                    .mmu_mut()
                    .set_watchpoint(
                        Address::new(space, cur_addr),
                        cur_len,
                        !cur_is_write,
                        cur_is_write,
                        false,
                    )
                    .map_err(|f| SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("failed to clear carveout watchpoint: {f}"),
                    })?;
                cleared.push(ClearedCarveoutSpan {
                    addr: cur_addr,
                    len: cur_len,
                    is_write: cur_is_write,
                });
                let step_exit = self.step_insn_bypassing_bp(None);
                if let EmuExit::Watchpoint {
                    addr: next_addr,
                    is_write: next_w,
                } = step_exit
                    && next_addr.space == space
                    && !self.bus.contains_or_stub(next_addr.offset)
                    && self.is_firewall_carveout(next_addr.offset)
                {
                    if self.is_user_watchpoint(next_addr.offset, next_w) {
                        if !self.ignore_watch_once {
                            self.ignore_watch_once = true;
                            return Ok(step_exit);
                        }
                        self.ignore_watch_once = false;
                    }
                    cur_addr = next_addr.offset;
                    cur_is_write = next_w;
                    continue;
                }
                return Ok(step_exit);
            }
            Err(SysExit::BusFault {
                chip: self.id,
                addr: cur_addr,
                reason: format!("carveout instruction exceeded {MAX_CARVEOUT_ATTEMPTS} retries"),
            })
        })();

        for span in cleared {
            self.reapply_watchpoints_in_range(span.addr, span.len)
                .map_err(|e| SysExit::HostTrap {
                    chip: Some(self.id),
                    reason: format!("failed to re-arm carveout watchpoint: {e}"),
                })?;
        }
        result
    }

    /// Process a [`VirtioMmio`] at `mmio_base` routing all descriptor/buffer DMA through the
    /// configured optional [`VirtioDmaConfig`] (`SharedIommu` + `SharedFabricFirewall`) and
    /// chip-level fabric firewall.
    pub(crate) fn process_virtio_dma<F>(
        &mut self,
        mmio_base: u64,
        space: gndli_core::AddressSpaceId,
        f: F,
    ) -> Result<usize, BusError>
    where
        F: FnOnce(&mut VirtioMmio, &mut dyn crate::mmu::PhysMem) -> Result<usize, BusError>,
    {
        let cfg = self.virtio_dma_config(mmio_base);
        let fabric_fw = self.bus.fabric_firewall().cloned();
        let chip_id = self.id;
        let chip_sec = self.security;
        let taint = self.taint_tracker.clone();
        let Some(virtio) = self.bus.device_as_mut::<VirtioMmio>(mmio_base) else {
            return Ok(0);
        };
        let mut raw = SoftMmuPhys {
            mmu: self.emu.mmu_mut(),
            space,
        };
        if cfg.is_none() && fabric_fw.is_none() && taint.is_none() {
            return f(virtio, &mut raw);
        }
        let stream_id = cfg.as_ref().map_or(0, |c| c.stream_id);
        let dma_sec = cfg.as_ref().map_or(chip_sec, |c| c.security);
        let iommu_req = cfg.as_ref().is_some_and(|c| c.iommu_required);
        let iommu = cfg.as_ref().and_then(|c| c.iommu.as_ref());
        let dev_fw = cfg.as_ref().and_then(|c| c.firewall.as_ref());
        let mut fw_mem = FirewalledPhysMem::new(
            &mut raw,
            InitiatorId::Dma {
                chip: chip_id,
                stream_id,
            },
            dma_sec,
            0,
        )
        .with_stream_id(stream_id)
        .with_target_security(chip_sec);
        if let Some(fw_ref) = dev_fw {
            fw_mem = fw_mem.with_firewall(fw_ref);
            if let Some(fab_ref) = fabric_fw.as_ref() {
                fw_mem = fw_mem.with_secondary_firewall(fab_ref);
            }
        } else if let Some(fab_ref) = fabric_fw.as_ref() {
            fw_mem = fw_mem.with_firewall(fab_ref);
        }
        if let Some(t) = taint {
            fw_mem = fw_mem.with_taint(t);
        }
        fw_mem.enable_staging();
        let res = if iommu.is_some() || iommu_req {
            let mut iommu_mem =
                IommuPhysMem::new(iommu, iommu_req, stream_id, dma_sec, &mut fw_mem);
            f(virtio, &mut iommu_mem)
        } else {
            f(virtio, &mut fw_mem)
        }?;
        fw_mem.commit().map_err(|msg| BusError::DeviceFault {
            component: format!("virtio-dma@{mmio_base:#x}"),
            msg,
        })?;
        Ok(res)
    }

    /// Handle `EmuExit::MemFault`: materialize post-translation lazy MMIO overlays directly from
    /// physical addresses, deliver architectural traps using the original faulting VA, or apply
    /// unmapped-MMIO policy. Returns `Ok(None)` to retry or `Ok(Some(exit))` to stop.
    pub(crate) fn handle_mem_fault_exit(
        &mut self,
        addr: Address,
        kind: gndli_emu::MemFaultKind,
        auto_state: &mut (u64, u32),
        irq_state_dirty: &mut bool,
    ) -> Result<Option<SysExit>, SysError> {
        let phys_fault_va = self.emu.mmu().last_phys_fault_va();
        self.emu.mmu_mut().clear_last_phys_fault();
        let fault_is_phys = phys_fault_va.is_some();
        if kind == gndli_emu::MemFaultKind::Unmapped
            && self.try_materialize_lazy_mmio_page(addr, fault_is_phys)
        {
            return Ok(None);
        }
        let trap_addr = phys_fault_va.unwrap_or(addr);
        if self.sync_guest_paging_regs()?
            || self.try_exec_a64_unpriv_ldst_under_pan(kind)
            || self.try_deliver_riscv_trap(trap_addr, kind, fault_is_phys)
            || self.try_deliver_a64_abort(trap_addr, kind)
            || self.try_deliver_arm_abort(trap_addr, kind)
            || self.try_deliver_x86_pf(trap_addr, kind)
        {
            *irq_state_dirty = true;
            return Ok(None);
        }
        if kind == gndli_emu::MemFaultKind::Unmapped {
            if let Err(sys_exit) = self.handle_unmapped_mem_fault(addr, auto_state) {
                return Ok(Some(sys_exit));
            }
            return Ok(None);
        }
        Ok(Some(SysExit::BusFault {
            chip: self.id,
            addr: addr.offset,
            reason: format!("memory fault ({kind})"),
        }))
    }

    pub(crate) fn insn_priv_check_required(&self) -> bool {
        if !self.priv_guard.enabled {
            return false;
        }
        let lvl = self.priv_level();
        // Two-level privilege architectures (Cortex-M, ARM/Thumb, x86/x86_64) permit all
        // kernel/ring-0/SVC instructions in `PrivGuard`; never single-step or gate kernel code
        // unless `strict_all_levels` is explicitly enabled.
        if (self.cortex_m_rt.is_some()
            || matches!(
                self.emu.isa_info().arch,
                gndli_core::ArchId::X86
                    | gndli_core::ArchId::X86_64
                    | gndli_core::ArchId::Arm
                    | gndli_core::ArchId::Thumb
            ))
            && !self.priv_guard.strict_all_levels
            && lvl >= 1
        {
            return false;
        }
        if self.has_a64_priv_hook {
            true
        } else {
            lvl == 0
                || (self.priv_guard.strict_all_levels && lvl < 3)
                || ((self.el3.is_some() || self.priv_level_override.is_some()) && lvl < 3)
        }
    }

    pub(crate) fn sync_priv_flags(&self) {
        let mut flags = self.priv_guard.to_flags();
        if self.insn_priv_check_required() {
            flags |= crate::priv_guard::FLAG_INSN_PRIV_ACTIVE;
        }
        self.priv_flags_atomic
            .store(flags, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn needs_insn_priv_check(&self) -> bool {
        if self.has_a64_priv_hook {
            return false;
        }
        self.insn_priv_check_required()
    }

    pub(crate) fn check_priv_before_step(&mut self) -> Option<crate::error::SysExit> {
        let pc = self.emu.pc();
        let ctx = self.emu.context();
        let decoded = match self.emu.decode_at(pc, ctx) {
            Ok(d) => d,
            Err(_exit) => return None,
        };
        match self
            .priv_guard
            .check_decoded(self.emu.isa_info(), self.priv_level(), &decoded)
        {
            Ok(()) => None,
            Err(v) => Some(crate::error::SysExit::TrustViolation {
                chip: self.id,
                addr: pc.offset,
                initiator: InitiatorId::Cpu(self.id),
                security: self.security,
                reason: v.reason,
            }),
        }
    }
}
