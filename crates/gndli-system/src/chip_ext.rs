//! Extended [`Chip`] helpers for unmapped MMIO interception, dynamic peripheral attachment,
//! runtime JIT toggling, VirtIO RX servicing, and `x86_64` I/O port/MSR access.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, AlignedVpn, ArchId, MmuMode};
use gndli_emu::EmuExit;
use gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine};
use gndli_sleigh::PcodeOp;

use crate::a64_abort_iss::HCR_EL2_TGE;
use crate::bus::Peripheral;
use crate::chip::Chip;
use crate::error::{SysError, SysExit};
use crate::mmio_intercept::{
    MmioStubKind, MmioStubPolicy, SynthesizedPeripheral, UnmappedMmioEvent,
};
use crate::mmu::{AddressTranslator, ChipTranslator, ExceptionLevel, TranslateRequest};
use crate::periph::VirtioMmio;
use crate::periph::pc_legacy::IoPortRouter;
use crate::sys_userops::{
    A64_DEFAULT_CNTFRQ_HZ, A64_KEY_CNTFRQ_EL0, HCR_EL2_VM, KEY_CNTVOFF_EL2, ReadOnlySoftMmuPhys,
};
use crate::trust::AccessKind;

const HCR_EL2_TVM: u64 = 1 << 26;
const HCR_EL2_TRVM: u64 = 1 << 30;
const TCR_A1_SHIFT: u32 = 22;
const TCR_EPD1: u64 = 1 << 23;
const TTBR_ASID_SHIFT: u32 = 48;
const VTTBR_VMID_SHIFT: u32 = 48;

fn translate_ro_addr<T: AddressTranslator>(
    inner: &Mutex<T>,
    req: TranslateRequest,
    phys: &mut ReadOnlySoftMmuPhys<'_>,
) -> Option<u64> {
    match inner.lock() {
        Ok(mut g) => match g.translate(req, phys) {
            Ok(r) => Some(r.paddr),
            Err(_fault) => None,
        },
        Err(_poisoned) => None,
    }
}

impl Chip {
    /// Enable or disable the optional `gndli-jit` engine on this chip after construction.
    pub fn set_use_jit(&mut self, enable: bool) -> Result<(), SysError> {
        if enable {
            if self.jit.is_none() {
                let mut jit = JitEngine::new(JitConfig::default())?;
                if self.has_user_op_overlay() {
                    let mask = jit.intercept_mask() | INTERCEPT_CALLOTHER;
                    jit.set_intercept_mask(mask);
                    let _epoch = jit.bump_callother_epoch();
                }
                self.jit = Some(jit);
                self.sanitizer_hooks_active = false;
                let _active = self.sync_sanitizer_jit()?;
            }
        } else {
            self.jit = None;
        }
        Ok(())
    }

    /// Enable the optional `gndli-jit` engine with an explicit [`JitConfig`].
    pub fn set_use_jit_with_config(&mut self, config: JitConfig) -> Result<(), SysError> {
        let mut jit = JitEngine::new(config)?;
        if self.has_user_op_overlay() {
            let mask = jit.intercept_mask() | INTERCEPT_CALLOTHER;
            jit.set_intercept_mask(mask);
            let _epoch = jit.bump_callother_epoch();
        }
        self.jit = Some(jit);
        self.sanitizer_hooks_active = false;
        let _active = self.sync_sanitizer_jit()?;
        Ok(())
    }

    /// Clear the emulator decode cache and discard all compiled JIT blocks (used when guest RAM
    /// or the attached translator instance is replaced, e.g. `reset` or TTD checkpoint seek).
    pub(crate) fn flush_jit_full(&mut self) -> Result<(), SysError> {
        self.emu.clear_decode_cache();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush()?;
        }
        Ok(())
    }

    /// Invalidate cached TLB entries covering `vpn` across all modes, returning `Some((va_base,
    /// span_len))` when the architectural translator evicted a cached entry (expanding to the
    /// largest evicted superpage or larger-granule entry so sibling sub-pages are never left
    /// stale), or `None` on an architectural TLB miss (still evicting `vpn` from `SoftMmu`).
    pub(crate) fn invalidate_vpn_span(&mut self, vpn: AlignedVpn) -> Option<(u64, u64)> {
        const PAGE: u64 = AlignedVpn::PAGE_SIZE;
        let evicted = self
            .translator
            .as_ref()
            .and_then(|tr| tr.invalidate_va_span(vpn));
        let mmu = self.emu.mmu_mut();
        match evicted {
            Some((va_base, size)) => {
                let span_len = size.max(PAGE);
                if span_len > 64 * 1024 {
                    mmu.flush_all_tlbs();
                } else {
                    let mut off = 0u64;
                    while off < span_len {
                        mmu.invalidate_vpn(AlignedVpn::from_va(va_base.wrapping_add(off)));
                        off += PAGE;
                    }
                }
                Some((va_base, span_len))
            }
            None => {
                mmu.invalidate_vpn(vpn);
                None
            }
        }
    }

    /// Handle a per-VA guest TLB shootdown (`INVLPG` / `TLBI VA*` / `SFENCE.VMA va`), keeping
    /// JIT code-cache coherence even when the architectural TLB was previously cleared by a
    /// `flush_data_tlbs` call while hugepage sibling blocks stayed cached.
    pub(crate) fn flush_tlb_vpn(&mut self, aligned: AlignedVpn) -> Result<(), SysError> {
        let has_translator = self.translator.is_some();
        let span = self.invalidate_vpn_span(aligned);
        if let Some(jit) = self.jit.as_mut() {
            match span {
                Some((va_base, span_len)) => {
                    let _inv = jit.invalidate_range(va_base, span_len)?;
                }
                None if !has_translator => {
                    let _inv = jit.invalidate_range(aligned.0, AlignedVpn::PAGE_SIZE)?;
                }
                None => {
                    let _inv = jit.flush_data_tlbs(&self.emu)?;
                }
            }
        }
        Ok(())
    }

    /// Invalidate cached TLB entries covering `vpn` inside `mode`, flushing all sibling sub-pages
    /// when the architectural translator evicts a superpage or larger-granule entry.
    pub(crate) fn invalidate_vpn_in_mode_span(&mut self, mode: MmuMode, vpn: AlignedVpn) {
        const PAGE: u64 = AlignedVpn::PAGE_SIZE;
        let evicted = self
            .translator
            .as_ref()
            .and_then(|tr| tr.invalidate_va_span(vpn));
        let (va_base, span_len) =
            evicted.map_or((vpn.0, PAGE), |(base, size)| (base, size.max(PAGE)));
        let mmu = self.emu.mmu_mut();
        if span_len > 64 * 1024 {
            mmu.flush_all_tlbs();
        } else {
            let mut off = 0u64;
            while off < span_len {
                mmu.invalidate_vpn_in_mode(mode, AlignedVpn::from_va(va_base.wrapping_add(off)));
                off += PAGE;
            }
        }
    }

    /// Borrow the active [`MmioStubPolicy`].
    #[must_use]
    pub const fn mmio_stub_policy(&self) -> &MmioStubPolicy {
        self.mmio_telemetry.policy()
    }

    /// Replace the active [`MmioStubPolicy`] governing unmapped data MMIO faults.
    pub fn set_mmio_stub_policy(&mut self, policy: MmioStubPolicy) {
        self.mmio_telemetry.set_policy(policy);
    }

    /// Return the most recently recorded [`UnmappedMmioEvent`], if any.
    #[must_use]
    pub const fn last_unmapped_mmio(&self) -> Option<&UnmappedMmioEvent> {
        self.mmio_telemetry.last()
    }

    /// Return all deduplicated [`UnmappedMmioEvent`]s in ascending `(addr, is_write)` order.
    #[must_use]
    pub fn unmapped_mmio_events(&self) -> Vec<UnmappedMmioEvent> {
        self.mmio_telemetry.events()
    }

    /// Drain and return all deduplicated [`UnmappedMmioEvent`]s.
    pub fn take_unmapped_mmio_events(&mut self) -> Vec<UnmappedMmioEvent> {
        self.mmio_telemetry.take_events()
    }

    /// Clear recorded unmapped MMIO telemetry while keeping the configured [`MmioStubPolicy`].
    pub fn clear_unmapped_mmio_events(&mut self) {
        self.mmio_telemetry.clear();
    }

    /// Dynamically attach a [`SynthesizedPeripheral`] at `[base, base + size)`.
    pub fn attach_synthesized_mmio(
        &mut self,
        name: impl Into<String>,
        base: u64,
        size: u64,
        kind: MmioStubKind,
    ) -> Result<(), SysError> {
        self.map_peripheral(base, Box::new(SynthesizedPeripheral::new(name, size, kind)))?;
        self.emu.clear_decode_cache();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush()?;
        }
        Ok(())
    }

    /// Unmap the peripheral whose base address equals `base`, clearing its SoftMMU watchpoint
    /// overlay and restoring any overlapping stub overrides or user watchpoints.
    pub fn unmap_peripheral(&mut self, base: u64) -> Result<Option<Box<dyn Peripheral>>, SysError> {
        let Some(dev) = self.bus.unmap(base) else {
            return Ok(None);
        };
        let size = dev.size();
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .unmap_range(Address::new(space, base), size)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
        let end = base.saturating_add(size);
        let stubs: Vec<(u64, u64)> = self
            .bus
            .stub_overrides()
            .iter()
            .map(|s| (s.start, s.start.saturating_add(s.size)))
            .collect();
        for (ss, se) in stubs {
            let lo = base.max(ss);
            let hi = end.min(se);
            if lo < hi {
                self.reinstall_mmio_overlay_span(lo, hi - lo)?;
            }
        }
        self.reapply_watchpoints_in_range(base, size)?;
        self.emu.clear_decode_cache();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush()?;
        }
        Ok(Some(dev))
    }

    /// Atomically replace any peripheral mounted at `base` with `device` (or mount if absent).
    pub fn replace_peripheral(
        &mut self,
        base: u64,
        device: Box<dyn Peripheral>,
    ) -> Result<Option<Box<dyn Peripheral>>, SysError> {
        let prev = self.unmap_peripheral(base)?;
        if let Err(err) = self.map_peripheral(base, device) {
            if let Some(old) = prev {
                let _restore = self.map_peripheral(base, old);
            }
            return Err(err);
        }
        self.emu.clear_decode_cache();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush()?;
        }
        Ok(prev)
    }

    /// Service pending RX/TX queues across all mapped [`VirtioMmio`] devices.
    pub fn service_all_virtio(&mut self) -> Result<usize, SysError> {
        let space = self.default_space();
        let bases: Vec<u64> = self.bus.mappings_info().iter().map(|m| m.base).collect();
        let mut total = 0usize;
        for base in bases {
            let pending = self
                .bus
                .device_as::<VirtioMmio>(base)
                .is_some_and(VirtioMmio::has_pending_notify);
            if pending {
                total += self.process_virtio_dma(base, space, |v, mem| v.process_pending(mem))?;
            }
        }
        total += self.flush_host_virtio_queues()?;
        Ok(total)
    }

    /// Attach or detach the optional `x86_64` [`IoPortRouter`] (COM1, PIC, PIT, CMOS, MSRs).
    pub fn set_io_ports(&mut self, router: Option<Arc<Mutex<IoPortRouter>>>) {
        self.io_ports = router;
        self.reinstall_user_op_handler_pub();
    }

    /// Borrow the shared `x86_64` [`IoPortRouter`], if attached.
    #[must_use]
    pub const fn io_ports(&self) -> Option<&Arc<Mutex<IoPortRouter>>> {
        self.io_ports.as_ref()
    }

    /// Return captured legacy COM1 (`0x3f8`) TX output when an [`IoPortRouter`] is attached.
    #[must_use]
    pub fn com1_tx_string(&self) -> Option<String> {
        let router = self.io_ports.as_ref()?;
        match router.lock() {
            Ok(g) => Some(g.com1_tx_string()),
            Err(_poisoned) => None,
        }
    }

    /// Advance legacy I/O port timers (PIT) and architectural cycle/time counters to `now`.
    pub fn tick_platform(&mut self, now: crate::time::SimTime) {
        self.tick_io_ports(now);
    }

    pub(crate) fn tick_io_ports(&mut self, now: crate::time::SimTime) {
        if let Some(ref router) = self.io_ports
            && let Ok(mut g) = router.lock()
        {
            g.tick(now);
        }
        self.tick_arch_counters(now);
    }

    pub(crate) fn tick_arch_counters(&mut self, now: crate::time::SimTime) {
        if !self.auto_sync_paging {
            return;
        }
        match self.emu.isa_info().arch {
            ArchId::Aarch64 => {
                let freq_hz = self
                    .a64_sysreg(A64_KEY_CNTFRQ_EL0)
                    .unwrap_or(A64_DEFAULT_CNTFRQ_HZ);
                let phys_ticks = crate::time::VirtualTimeDomain::ps_to_cycles(now.as_ps(), freq_hz)
                    .max(self.emu.icount());
                let virt_ticks = phys_ticks.wrapping_sub(self.read_a64_cntvoff());
                if self
                    .emu
                    .isa_info()
                    .registers
                    .by_name("cntpct_el0")
                    .is_some()
                {
                    let _w = self.emu.set_reg("cntpct_el0", u128::from(phys_ticks));
                }
                if self
                    .emu
                    .isa_info()
                    .registers
                    .by_name("cntvct_el0")
                    .is_some()
                {
                    let _w = self.emu.set_reg("cntvct_el0", u128::from(virt_ticks));
                }
                self.tick_a64_timer_and_gic(phys_ticks);
            }
            ArchId::Riscv64 => {
                let csr_space = self
                    .emu
                    .isa_info()
                    .spaces
                    .iter()
                    .find(|s| {
                        s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr")
                    })
                    .map(|s| s.id);
                if let Some(sp) = csr_space {
                    let cyc = self.emu.icount();
                    let tm = crate::time::VirtualTimeDomain::ps_to_cycles(now.as_ps(), 10_000_000)
                        .max(cyc / 10);
                    let _w1 = self
                        .emu
                        .mmu_mut()
                        .write_phys_raw(Address::new(sp, 0xc00 * 8), &cyc.to_le_bytes());
                    let _w2 = self
                        .emu
                        .mmu_mut()
                        .write_phys_raw(Address::new(sp, 0xc01 * 8), &tm.to_le_bytes());
                    let _w3 = self
                        .emu
                        .mmu_mut()
                        .write_phys_raw(Address::new(sp, 0xc02 * 8), &cyc.to_le_bytes());
                    self.update_riscv_timer(tm);
                }
            }
            ArchId::Arm | ArchId::Thumb => {
                let ticks = crate::time::VirtualTimeDomain::ps_to_cycles(
                    now.as_ps(),
                    crate::sys_userops_arm::ARM_DEFAULT_CNTFRQ,
                )
                .max(self.emu.icount());
                self.tick_arm_timer_and_gic(ticks);
            }
            ArchId::X86_64 => self.try_deliver_x86_irq(),
            _ => {}
        }
    }

    /// Handle a watchpoint on RISC-V `csreg` (`satp`/`sstatus` writes, `sepc` reads for `sret`).
    pub(crate) fn try_handle_csr_watchpoint(
        &mut self,
        addr: Address,
        is_write: bool,
    ) -> Result<Option<EmuExit>, SysError> {
        if !self.auto_sync_paging {
            return Ok(None);
        }
        let is_csr = self.emu.isa_info().spaces.iter().any(|s| {
            s.id == addr.space
                && (s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr"))
        });
        if !is_csr {
            return Ok(None);
        }
        let base = addr.offset & !7;
        if !is_write && base == 0x141 * 8 {
            let pc = self.emu.pc();
            let ctx = self.emu.context();
            let is_sret = self
                .emu
                .decode_at(pc, ctx)
                .is_ok_and(|d| d.mnemonic.eq_ignore_ascii_case("sret"));
            if is_sret && self.try_riscv_sret() {
                self.emu.add_icount(1);
                self.cycles = self.cycles.saturating_add(1);
                self.try_deliver_riscv_timer_irq();
                return Ok(Some(EmuExit::StepLimit));
            }
            let wp_addr = Address::new(addr.space, base);
            let _clr = self
                .emu
                .mmu_mut()
                .set_watchpoint(wp_addr, 1, true, false, false);
            let step_exit = self.emu.step_insn();
            let _set = self
                .emu
                .mmu_mut()
                .set_watchpoint(wp_addr, 1, true, false, true);
            return Ok(Some(step_exit));
        }
        if !is_write {
            return Ok(None);
        }
        let wp_addr = Address::new(addr.space, base);
        let _clr = self
            .emu
            .mmu_mut()
            .set_watchpoint(wp_addr, 8, false, true, false);
        let step_exit = self.emu.step_insn();
        let _set = self
            .emu
            .mmu_mut()
            .set_watchpoint(wp_addr, 8, false, true, true);
        let _changed = self.sync_guest_paging_regs()?;
        self.try_deliver_riscv_timer_irq();
        Ok(Some(step_exit))
    }

    /// Handle minimal AArch64 SMCCC/PSCI 1.1 `HVC`/`SMC` firmware calls when `auto_sync_paging`
    /// is active and `VBAR_ELx == 0`.
    pub(crate) fn try_handle_psci(&mut self, next_addr: u64) -> Option<Option<SysExit>> {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Aarch64 {
            return None;
        }
        let fid = self.read_reg_u64_opt("x0") as u32;
        let arg1 = self.read_reg_u64_opt("x1");
        let (ret, halt): (i64, bool) = match fid {
            0x8000_0000 => (0x0001_0002, false), // SMCCC_VERSION 1.2
            0x8000_0001 => {
                // SMCCC_ARCH_FEATURES
                let ok = arg1 == 0x8000_0000 || arg1 == 0x8000_0001;
                (if ok { 0 } else { -1 }, false)
            }
            0x8400_0000 => (0x0001_0001, false), // PSCI_VERSION 1.1
            0x8400_0002 => (0, true),            // PSCI_CPU_OFF (power down calling vCPU)
            0x8400_0008 | 0x8400_0009 => (0, true), // SYSTEM_OFF / SYSTEM_RESET
            0x8400_000a => {
                // PSCI_FEATURES
                let sup = matches!(
                    arg1 as u32,
                    0x8400_0000
                        | 0x8400_0002
                        | 0x8400_0008
                        | 0x8400_0009
                        | 0xc400_0003
                        | 0xc400_0004
                );
                (if sup { 0 } else { -1 }, false)
            }
            0xc400_0003 | 0x8400_0003 => (-2, false), // CPU_ON (single core -> INVALID_PARAMETERS)
            0xc400_0004 | 0x8400_0004 => (if arg1 == 0 { 0 } else { 1 }, false), // AFFINITY_INFO
            _ => (-1, false),
        };
        let _w = self.emu.set_reg("x0", u128::from(ret as u64));
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, next_addr));
        if halt {
            self.halted = true;
            self.emu.cpu_mut().halted = true;
            Some(Some(SysExit::Halted))
        } else {
            Some(None)
        }
    }

    /// Scan this chip's physical `SoftMmu` with `tracker` for unreachable kernel allocations,
    /// using this chip's ISA byte order.
    #[must_use]
    pub fn scan_kmemleak(
        &self,
        tracker: &crate::kmemleak::KmemleakTracker,
        reg_roots: &[u64],
    ) -> crate::kmemleak::KmemleakReport {
        tracker.scan_with_endian(
            self.emu.mmu(),
            self.default_space(),
            self.emu.isa_info().endian,
            reg_roots,
        )
    }

    /// Scan this chip's `SoftMmu` with `tracker`, translating virtual-address spans through the
    /// attached [`ChipTranslator`] when paging is enabled (using this chip's ISA byte order).
    #[must_use]
    pub fn scan_kmemleak_virtual(
        &self,
        tracker: &crate::kmemleak::KmemleakTracker,
        reg_roots: &[u64],
    ) -> crate::kmemleak::KmemleakReport {
        let mmu = self.emu.mmu();
        let space = self.default_space();
        let endian = self.emu.isa_info().endian;
        let priv_level = self.priv_level();
        let security = self.security;
        let tr = self.translator.as_ref();
        tracker.scan_with_endian_and_translator(mmu, space, endian, reg_roots, |va| {
            if !mmu.paging_enabled() {
                return Some(va);
            }
            let req = TranslateRequest {
                vaddr: va,
                kind: AccessKind::Read,
                priv_level,
                security,
            };
            let mut phys = ReadOnlySoftMmuPhys { mmu, space };
            match tr? {
                ChipTranslator::X86(t) => translate_ro_addr(&t.inner, req, &mut phys),
                ChipTranslator::Aarch64(t) => translate_ro_addr(&t.inner, req, &mut phys),
                ChipTranslator::Riscv(t) => translate_ro_addr(&t.inner, req, &mut phys),
                ChipTranslator::Armv7(t) => translate_ro_addr(&t.inner, req, &mut phys),
                ChipTranslator::Armv7Lpae(t) => translate_ro_addr(&t.inner, req, &mut phys),
            }
        })
    }

    /// Inject an AArch64 physical FIQ, honoring `HCR_EL2.FMO`/`TGE` routing and `DAIF.F`.
    pub fn inject_a64_fiq(&mut self) -> bool {
        self.try_deliver_a64_fiq()
    }

    /// Inject an AArch64 SError with syndrome `iss`, honoring `HCR_EL2.AMO`/`TGE` and `DAIF.A`.
    pub fn inject_a64_serror(&mut self, iss: u32) -> bool {
        self.try_deliver_a64_serror(iss)
    }

    pub(crate) fn read_a64_cntvoff(&self) -> u64 {
        if self
            .emu
            .isa_info()
            .registers
            .by_name("cntvoff_el2")
            .is_some()
        {
            self.read_reg_u64_opt("cntvoff_el2")
        } else {
            match self.extra_sysregs.lock() {
                Ok(g) => g.get(&KEY_CNTVOFF_EL2).copied().unwrap_or(0),
                Err(_p) => 0,
            }
        }
    }

    pub(crate) fn sync_a64_hcr_priv_guard(&mut self) {
        if self.emu.isa_info().arch != ArchId::Aarch64
            || self.emu.isa_info().registers.by_name("hcr_el2").is_none()
        {
            return;
        }
        let hcr = self.read_reg_u64_opt("hcr_el2");
        let trap_tvm = (hcr & HCR_EL2_TVM) != 0;
        let trap_trvm = (hcr & HCR_EL2_TRVM) != 0;
        let mut guard = self.priv_guard();
        if guard.trap_tvm != trap_tvm || guard.trap_trvm != trap_trvm {
            guard.trap_tvm = trap_tvm;
            guard.trap_trvm = trap_trvm;
            self.set_priv_guard(guard);
        }
    }

    /// Recompute cached AArch64 `CPACR_EL1`/`CPTR_EL2` FP-trap state (useful after direct host
    /// register writes outside `MSR`).
    pub fn sync_a64_fp_trap(&mut self) {
        self.refresh_a64_fp_trap_flag();
    }

    /// Enable or disable automatic mirroring of guest paging control registers (`CR0`/`CR3`/`CR4`,
    /// `SCTLR_EL1`/`TCR_EL1`/`TTBR0_EL1`/`TTBR1_EL1`, RISC-V `satp`/`sstatus`) into the attached
    /// live [`ChipTranslator`] (enabled automatically by `load_*_linux`).
    pub fn set_auto_sync_paging(&mut self, enable: bool) {
        self.auto_sync_paging = enable;
        self.reinstall_user_op_handler_pub();
    }

    /// Return whether automatic guest paging-register synchronization is enabled.
    #[must_use]
    pub const fn auto_sync_paging(&self) -> bool {
        self.auto_sync_paging
    }

    /// Mirror guest architectural paging registers into the attached [`ChipTranslator`] when
    /// [`Self::auto_sync_paging`] is enabled. Returns `Ok(true)` if the translator changed.
    pub(crate) fn sync_guest_paging_regs(&mut self) -> Result<bool, SysError> {
        if !self.auto_sync_paging {
            return Ok(false);
        }
        let Some(translator) = self.translator.as_ref() else {
            return Ok(false);
        };
        let mut changed = false;
        let mut pan_changed = false;
        let mut sync_hcr_guard = false;
        match translator {
            ChipTranslator::X86(tr) => {
                let cr0 = self.read_reg_u64_opt("CR0");
                let cr3 = self.read_reg_u64_opt("CR3");
                let cr4 = self.read_reg_u64_opt("CR4");
                let efer = self
                    .io_ports
                    .as_ref()
                    .and_then(|r| match r.lock() {
                        Ok(g) => Some(g.rdmsr(0xc000_0080)),
                        Err(_p) => None,
                    })
                    .unwrap_or(0x0d01);
                if let Ok(mut g) = tr.inner.lock()
                    && (g.cr0 != cr0 || g.cr3 != cr3 || g.cr4 != cr4 || g.efer != efer)
                {
                    g.cr0 = cr0;
                    g.cr4 = cr4;
                    g.efer = efer;
                    // Flush internal software TLB on any CR0/CR3/CR4/EFER change (WP/SMEP/SMAP/NXE).
                    g.reload_cr3(cr3, true);
                    changed = true;
                }
            }
            ChipTranslator::Aarch64(tr) => {
                let cur_el = self.priv_level();
                let in_el2 = self
                    .el3
                    .as_ref()
                    .is_some_and(|e| e.current_el == ExceptionLevel::El2);
                let regs = &self.emu.isa_info().registers;
                let has_hcr = regs.by_name("hcr_el2").is_some();
                let has_s2_regs = has_hcr
                    && regs.by_name("vttbr_el2").is_some()
                    && regs.by_name("vtcr_el2").is_some();
                sync_hcr_guard = has_hcr;
                let (sctlr, tcr, ttbr0, ttbr1) = if in_el2 {
                    let s2 = self.read_reg_u64_opt("sctlr_el2");
                    let t2 = self.read_reg_u64_opt("tcr_el2");
                    let b2 = self.read_reg_u64_opt("ttbr0_el2");
                    // EL2 non-VHE uses TTBR0_EL2 only (disable TTBR1 via EPD1 bit 23).
                    (s2, t2 | TCR_EPD1, b2, 0)
                } else {
                    (
                        self.read_reg_u64_opt("sctlr_el1"),
                        self.read_reg_u64_opt("tcr_el1"),
                        self.read_reg_u64_opt("ttbr0_el1"),
                        self.read_reg_u64_opt("ttbr1_el1"),
                    )
                };
                let s1_en = (sctlr & 1) != 0;
                let a1 = ((tcr >> TCR_A1_SHIFT) & 1) != 0;
                let asid = if a1 {
                    (ttbr1 >> TTBR_ASID_SHIFT) as u16
                } else {
                    (ttbr0 >> TTBR_ASID_SHIFT) as u16
                };
                let hcr_el2 = if has_hcr {
                    self.read_reg_u64_opt("hcr_el2")
                } else {
                    0
                };
                let (vttbr, vtcr) = if has_s2_regs {
                    (
                        self.read_reg_u64_opt("vttbr_el2"),
                        self.read_reg_u64_opt("vtcr_el2"),
                    )
                } else {
                    (0, 0)
                };
                let s2_en = has_s2_regs
                    && (hcr_el2 & HCR_EL2_VM) != 0
                    && cur_el < 2
                    && !((hcr_el2 & HCR_EL2_TGE) != 0 && cur_el == 0);
                let vmid = (vttbr >> VTTBR_VMID_SHIFT) as u16;
                let pan = cur_el == 1 && (self.read_reg_u64_opt("pan") & 1) != 0;
                if let Ok(mut g) = tr.inner.lock() {
                    let s1_diff = g.s1_enabled != s1_en
                        || g.tcr_el1 != tcr
                        || g.ttbr0_el1 != ttbr0
                        || g.ttbr1_el1 != ttbr1
                        || g.asid != asid;
                    let s2_state_diff = has_s2_regs && g.s2_enabled != s2_en;
                    let s2_regs_diff = has_s2_regs
                        && (g.vttbr_el2 != vttbr || g.vtcr_el2 != vtcr || g.vmid != vmid);
                    let pan_diff = g.pan != pan;
                    if s1_diff {
                        g.s1_enabled = s1_en;
                        g.tcr_el1 = tcr;
                        g.ttbr0_el1 = ttbr0;
                        g.ttbr1_el1 = ttbr1;
                        g.asid = asid;
                    }
                    if has_s2_regs {
                        g.s2_enabled = s2_en;
                        g.vttbr_el2 = vttbr;
                        g.vtcr_el2 = vtcr;
                        g.vmid = vmid;
                    }
                    if pan_diff {
                        g.pan = pan;
                        pan_changed = true;
                    }
                    let s2_active_diff = s2_state_diff || (s2_en && s2_regs_diff);
                    if s1_diff || s2_active_diff || pan_diff {
                        g.tlbi_all();
                        changed = true;
                    }
                }
            }
            ChipTranslator::Riscv(tr) => {
                let csr_space = self
                    .emu
                    .isa_info()
                    .spaces
                    .iter()
                    .find(|s| {
                        s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr")
                    })
                    .map(|s| s.id);
                if let Some(sp) = csr_space {
                    let mut satp_b = [0u8; 8];
                    let mut sstatus_b = [0u8; 8];
                    let ok1 = self
                        .emu
                        .mmu()
                        .read_phys_raw(Address::new(sp, 0x180 * 8), &mut satp_b)
                        .is_ok();
                    let _ok2 = self
                        .emu
                        .mmu()
                        .read_phys_raw(Address::new(sp, 0x100 * 8), &mut sstatus_b);
                    if ok1 {
                        let satp = u64::from_le_bytes(satp_b);
                        let sstatus = u64::from_le_bytes(sstatus_b);
                        let sum = (sstatus & (1 << 18)) != 0;
                        let mxr = (sstatus & (1 << 19)) != 0;
                        if let Ok(mut g) = tr.inner.lock()
                            && (g.satp != satp || g.sum != sum || g.mxr != mxr)
                        {
                            g.satp = satp;
                            g.sum = sum;
                            g.mxr = mxr;
                            g.sfence_vma(None, None);
                            changed = true;
                        }
                    }
                }
            }
            ChipTranslator::Armv7(tr) => {
                use crate::sys_userops_arm::{
                    ARM_CP15_CONTEXTIDR, ARM_CP15_DACR, ARM_CP15_SCTLR, ARM_CP15_TTBCR,
                    ARM_CP15_TTBR0, ARM_CP15_TTBR1,
                };
                if let Ok(sr) = self.extra_sysregs.lock() {
                    let sctlr = sr.get(&ARM_CP15_SCTLR).copied().unwrap_or(0) as u32;
                    let ttbr0 = sr.get(&ARM_CP15_TTBR0).copied().unwrap_or(0) as u32;
                    let ttbr1 = sr.get(&ARM_CP15_TTBR1).copied().unwrap_or(0) as u32;
                    let ttbcr = sr.get(&ARM_CP15_TTBCR).copied().unwrap_or(0) as u32;
                    let dacr = sr.get(&ARM_CP15_DACR).copied().unwrap_or(0) as u32;
                    let contextidr = sr.get(&ARM_CP15_CONTEXTIDR).copied().unwrap_or(0) as u32;
                    if let Ok(mut g) = tr.inner.lock()
                        && (g.sctlr != sctlr
                            || g.ttbr0 != ttbr0
                            || g.ttbr1 != ttbr1
                            || g.ttbcr != ttbcr
                            || g.dacr != dacr
                            || g.contextidr != contextidr)
                    {
                        g.sctlr = sctlr;
                        g.ttbr0 = ttbr0;
                        g.ttbr1 = ttbr1;
                        g.ttbcr = ttbcr;
                        g.dacr = dacr;
                        g.contextidr = contextidr;
                        g.tlbi_all();
                        changed = true;
                    }
                }
            }
            ChipTranslator::Armv7Lpae(tr) => {
                use crate::sys_userops_arm::{
                    ARM_CP15_CONTEXTIDR, ARM_CP15_SCTLR, ARM_CP15_TTBCR, ARM_CP15_TTBR0,
                    ARM_CP15_TTBR1,
                };
                if let Ok(sr) = self.extra_sysregs.lock() {
                    let sctlr = sr.get(&ARM_CP15_SCTLR).copied().unwrap_or(0) as u32;
                    let ttbr0 = sr.get(&ARM_CP15_TTBR0).copied().unwrap_or(0);
                    let ttbr1 = sr.get(&ARM_CP15_TTBR1).copied().unwrap_or(0);
                    let ttbcr = sr.get(&ARM_CP15_TTBCR).copied().unwrap_or(0) as u32;
                    let contextidr = sr.get(&ARM_CP15_CONTEXTIDR).copied().unwrap_or(0) as u32;
                    if let Ok(mut g) = tr.inner.lock()
                        && (g.sctlr != sctlr
                            || g.ttbr0 != ttbr0
                            || g.ttbr1 != ttbr1
                            || g.ttbcr != ttbcr
                            || g.contextidr != contextidr)
                    {
                        g.sctlr = sctlr;
                        g.ttbr0 = ttbr0;
                        g.ttbr1 = ttbr1;
                        g.ttbcr = ttbcr;
                        g.contextidr = contextidr;
                        g.tlbi_all();
                        changed = true;
                    }
                }
            }
        }
        if sync_hcr_guard {
            self.sync_a64_hcr_priv_guard();
        }
        if pan_changed {
            self.flush_all_tlbs()?;
        } else if changed {
            self.sync_translator()?;
        }
        Ok(changed)
    }

    /// Pull guest `ELR_ELx` / `SPSR_ELx` from `CpuState` into `self.el3` before `ERET` when
    /// the guest has written a non-zero return address into the architectural register.
    pub(crate) fn sync_aarch64_eret_regs(&mut self) {
        let Some(cur_el) = self.el3.as_ref().map(|e| e.current_el) else {
            return;
        };
        let (elr_name, spsr_name) = match cur_el {
            ExceptionLevel::El1 => ("elr_el1", "spsr_el1"),
            ExceptionLevel::El2 => ("elr_el2", "spsr_el2"),
            ExceptionLevel::El3 => ("elr_el3", "spsr_el3"),
            ExceptionLevel::El0 => return,
        };
        let elr = self.read_reg_u64_opt(elr_name);
        let spsr = self.read_reg_u64_opt(spsr_name);
        if let Some(el3) = self.el3.as_mut() {
            match cur_el {
                ExceptionLevel::El1 => {
                    if elr != 0 {
                        el3.elr_el1 = elr;
                        el3.spsr_el1 = spsr;
                    } else if spsr != 0 {
                        el3.spsr_el1 = spsr;
                    }
                }
                ExceptionLevel::El2 => {
                    if elr != 0 {
                        el3.elr_el2 = elr;
                        el3.spsr_el2 = spsr;
                    } else if spsr != 0 {
                        el3.spsr_el2 = spsr;
                    }
                }
                ExceptionLevel::El3 => {
                    if elr != 0 {
                        el3.elr_el3 = elr;
                        el3.spsr_el3 = spsr;
                    } else if spsr != 0 {
                        el3.spsr_el3 = spsr;
                    }
                }
                ExceptionLevel::El0 => {}
            }
        }
    }

    /// Translate a captured virtual address (`MmioCaptureState`) to a physical address.
    ///
    /// Unlike `EmuExit::Watchpoint.addr` (which `SoftMmu` already reports as a physical address),
    /// `CodeInjector` read/write callbacks record virtual addresses. When paging is enabled, this
    /// returns the translated physical address directly without falling back to the raw VA when
    /// it maps to non-MMIO RAM.
    pub(crate) fn translate_captured_va(&mut self, va: u64, is_write: bool) -> Option<u64> {
        self.translate_va_any(va, is_write)
    }

    /// Convert a single-step `EmuExit` produced while handling a CSR or `IRETQ` watchpoint into
    /// an optional [`SysExit`] so non-`StepLimit` stops are never swallowed.
    pub(crate) fn map_watchpoint_step_exit(
        &mut self,
        exit: EmuExit,
    ) -> Result<Option<SysExit>, SysError> {
        match exit {
            EmuExit::StepLimit => Ok(None),
            EmuExit::Halted => {
                self.halted = true;
                Ok(Some(SysExit::Halted))
            }
            EmuExit::Breakpoint(addr) => {
                if self.try_deliver_x86_bp(addr.offset) {
                    Ok(None)
                } else {
                    Ok(Some(SysExit::Breakpoint {
                        chip: self.id,
                        addr,
                    }))
                }
            }
            EmuExit::HostTrap(ref msg) if msg == crate::chip_ops::SYSOP_TRAP_SENTINEL => {
                if let Some(op) = self.take_pending_sysop() {
                    let stop = self.apply_sysop(op);
                    self.sync_translator()?;
                    return Ok(stop);
                }
                Ok(None)
            }
            other => Ok(Some(SysExit::EmuExit {
                chip: self.id,
                exit: other,
            })),
        }
    }

    pub(crate) fn read_reg_u64_opt(&self, name: &str) -> u64 {
        match self.emu.get_reg(name) {
            Ok(v) => v as u64,
            Err(_missing) => 0,
        }
    }

    /// Record an unmapped data memory fault and apply [`MmioStubPolicy`].
    ///
    /// Returns `Ok(())` when a synthesized peripheral was auto-attached and the caller should
    /// retry the faulting instruction (bounded to 16 retries per instruction count).
    pub(crate) fn handle_unmapped_mem_fault(
        &mut self,
        fault_addr: Address,
        auto_state: &mut (u64, u32),
    ) -> Result<(), SysExit> {
        let pc = self.emu.pc();
        let default_space = self.default_space();
        if fault_addr.space != default_space || fault_addr.offset == pc.offset {
            return Err(SysExit::BusFault {
                chip: self.id,
                addr: fault_addr.offset,
                reason: "memory fault (unmapped)".to_string(),
            });
        }
        let Some((is_write, size, value)) =
            self.inspect_faulting_mem_insn(pc, default_space, fault_addr.offset)
        else {
            return Err(SysExit::BusFault {
                chip: self.id,
                addr: fault_addr.offset,
                reason: "memory fault (unmapped)".to_string(),
            });
        };
        let event = self.mmio_telemetry.record(UnmappedMmioEvent {
            chip: self.id,
            pc: pc.offset,
            addr: fault_addr.offset,
            size,
            is_write,
            value,
            count: 1,
        });
        match self.mmio_telemetry.policy().clone() {
            MmioStubPolicy::Trap => Err(SysExit::BusFault {
                chip: self.id,
                addr: event.addr,
                reason: "memory fault (unmapped)".to_string(),
            }),
            MmioStubPolicy::TrapAsUnmodeled => Err(SysExit::UnmodeledAccess {
                chip: self.id,
                addr: event.addr,
                size: event.size,
                component: "unmapped_mmio".to_string(),
            }),
            MmioStubPolicy::AutoAttach {
                default_kind,
                default_size,
                align,
            } => {
                let cur_ic = self.emu.icount();
                if auto_state.0 != cur_ic {
                    *auto_state = (cur_ic, 0);
                }
                if auto_state.1 >= 16 {
                    return Err(SysExit::BusFault {
                        chip: self.id,
                        addr: event.addr,
                        reason: "memory fault (unmapped; retry limit)".to_string(),
                    });
                }
                let min_sz = u64::from(event.size.max(1));
                let sz = default_size.max(min_sz);
                let base = if align > 1 && align.is_power_of_two() {
                    event.addr & !(align - 1)
                } else {
                    event.addr
                };
                let adj_sz = sz.max(event.addr.saturating_sub(base).saturating_add(min_sz));
                let name = format!("synth-mmio-{base:#x}");
                if self
                    .attach_synthesized_mmio(name, base, adj_sz, default_kind.clone())
                    .is_ok()
                {
                    auto_state.1 += 1;
                    return Ok(());
                }
                let exact_name = format!("synth-mmio-{:#x}", event.addr);
                if self
                    .attach_synthesized_mmio(exact_name, event.addr, min_sz, default_kind)
                    .is_ok()
                {
                    auto_state.1 += 1;
                    return Ok(());
                }
                Err(SysExit::BusFault {
                    chip: self.id,
                    addr: event.addr,
                    reason: "memory fault (unmapped; auto-stub overlap)".to_string(),
                })
            }
        }
    }

    pub(crate) fn inspect_faulting_mem_insn(
        &mut self,
        pc: Address,
        default_space: AddressSpaceId,
        fault_offset: u64,
    ) -> Option<(bool, u32, u64)> {
        let ctx = self.emu.context();
        let Ok(decoded) = self.emu.decode_at(pc, ctx) else {
            return None;
        };
        // Reject faults landing inside the instruction's own fetch span (e.g. cross-page fetch).
        let insn_end = pc.offset.saturating_add(u64::from(decoded.len.max(1)));
        if fault_offset >= pc.offset && fault_offset < insn_end {
            return None;
        }
        let mut first_op: Option<(bool, u32, u64)> = None;
        for inst in &decoded.ops {
            if inst.target_space != Some(default_space) {
                continue;
            }
            if inst.op == PcodeOp::Store
                && let Some(val_vn) = inst.inputs.get(2)
            {
                let sz = val_vn.size.clamp(1, 64);
                let val = self.read_varnode_if_simple(*val_vn);
                if let Some(ptr_vn) = inst.inputs.get(1)
                    && self.read_varnode_if_simple(*ptr_vn) == fault_offset
                {
                    return Some((true, sz, val));
                }
                if first_op.is_none() {
                    first_op = Some((true, sz, val));
                }
            } else if inst.op == PcodeOp::Load
                && let Some(out) = inst.output
            {
                let sz = out.size.clamp(1, 64);
                if let Some(ptr_vn) = inst.inputs.get(1)
                    && self.read_varnode_if_simple(*ptr_vn) == fault_offset
                {
                    return Some((false, sz, 0));
                }
                if first_op.is_none() {
                    first_op = Some((false, sz, 0));
                }
            }
        }
        first_op
    }

    fn read_varnode_if_simple(&self, vn: gndli_core::Varnode) -> u64 {
        let isa = self.emu.isa_info();
        let Some(sp) = isa.spaces.iter().find(|s| s.id == vn.space) else {
            return 0;
        };
        match sp.kind {
            AddressSpaceKind::Constant => vn.offset,
            AddressSpaceKind::Register => match self.emu.cpu().read_varnode(vn) {
                Ok(v) => v.as_u64(),
                Err(_err) => 0,
            },
            _ => 0,
        }
    }

    /// Compute a canonical 256-bit BLAKE3 state digest of this chip (CPU, RAM, peripherals, IRQ).
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-system-chip-v1\0");
        h.update(&self.id.0.to_le_bytes());
        h.update(&self.emu.state_digest());
        h.update(&self.cycles.to_le_bytes());
        h.update(&[
            u8::from(self.halted),
            u8::from(self.waiting_for_irq),
            u8::from(self.in_irq),
        ]);
        h.update(&self.irq_count.to_le_bytes());
        for &irq in &self.pending_irqs {
            h.update(&irq.to_le_bytes());
        }
        if let Ok(snaps) = self.bus.snapshot_all() {
            for (base, bytes) in snaps {
                h.update(&base.to_le_bytes());
                h.update(&(bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
        }
        if let Ok(sec_b) = postcard::to_allocvec(&self.security) {
            h.update(&sec_b);
        }
        if let Some(ref e) = self.el3
            && let Ok(b) = e.snapshot()
        {
            h.update(&b);
        }
        if let Some(ref s) = self.sau
            && let Ok(b) = s.snapshot()
        {
            h.update(&b);
        }
        if let Some(ref s) = self.smm
            && let Ok(b) = s.snapshot()
        {
            h.update(&b);
        }
        if let Some(ref t) = self.translator
            && let Ok((tag, b)) = t.snapshot()
        {
            h.update(&[tag]);
            h.update(&(b.len() as u64).to_le_bytes());
            h.update(&b);
        }
        if let Some(fw) = self.bus.firewall()
            && let Ok(b) = postcard::to_allocvec(fw)
        {
            h.update(&b);
        }
        if let Ok(b) = postcard::to_allocvec(self.bus.fidelity()) {
            h.update(&b);
        }
        if let Some(ref r) = self.io_ports
            && let Ok(g) = r.lock()
            && let Ok(b) = postcard::to_allocvec(&*g)
        {
            h.update(&b);
        }
        if let Ok(g) = self.extra_sysregs.lock()
            && !g.is_empty()
            && let Ok(b) = postcard::to_allocvec(&*g)
        {
            h.update(&b);
        }
        if let Some(ref g) = self.guarded_ext
            && let Ok(b) = g.snapshot()
        {
            h.update(b"guarded_ext\0");
            h.update(&(b.len() as u64).to_le_bytes());
            h.update(&b);
        }
        *h.finalize().as_bytes()
    }
}
