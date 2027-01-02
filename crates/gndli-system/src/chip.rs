//! Single processor/core complex ([`Chip`]), MMIO overlay, and CoW snapshots.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, MmuMode};
use gndli_emu::{
    CodeInjector, DefaultUserOpHandler, EmuExit, Emulator, PagePerm, TtdSession, UserOpHandler,
};
use gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine};
use gndli_sleigh::Decoder;
use serde::{Deserialize, Serialize};

use crate::a64_sys_dec::{A64_DAIF_WR_USEROP_NAME, A64_PRIV_CHECK_USEROP_NAME};
use crate::arm_sys_dec::ARM_SYS_USEROP_NAME;
use crate::bus::{BusError, BusRouter, Peripheral, checked_end};
use crate::chip_fw::A64FpMaskGuard;
use crate::chip_ops::{
    MmioBridgeInjector, MmioCaptureState, MmioDispatchMode, PendingSysOp, SYSOP_TRAP_SENTINEL,
    SysUserOpHandler,
};
use crate::chip_overlay::UserOpOverlayScope;
pub use crate::chip_snap::{ChipSnapshot, FastCoreSnapshot};
pub use crate::chip_traps::RiscvCsrHandler;
use crate::chip_traps_a64::CachedIrqRegs;
use crate::error::{SysError, SysExit};
use crate::fidelity::StubOverride;
use crate::firewall_ip::VirtioDmaConfig;
use crate::mmio_intercept::MmioTelemetry;
use crate::mmu::{Aarch64El3, Aarch64GuardedExt, ChipTranslator, Sau, X86Smm};
use crate::periph::GicV3;
use crate::periph::pc_legacy::IoPortRouter;
use crate::priv_guard::{PRIV_CHECK_USEROP_NAME, PrivGuard};
use crate::priv_tables::PrivCheckDecoder;
use crate::snapshot_v4::ChipFrameV4;
use crate::time::ChipId;
use crate::trust::{FirewallRange, SecurityState};
use crate::world_taint::WorldTaintTracker;

pub(crate) struct ChipStateParts<'a> {
    pub(crate) frame: &'a ChipFrameV4,
    pub(crate) mode: MmuMode,
}

/// Static configuration for constructing a [`Chip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChipConfig {
    /// Unique identifier within the owning [`crate::Machine`].
    pub id: ChipId,
    /// Human-readable chip name (e.g. `ap0`, `coproc1`).
    pub name: String,
    /// Nominal clock frequency in Hz (used to translate quanta to instruction budgets).
    pub clock_hz: u64,
    /// Initial [`SecurityState`].
    pub initial_security: SecurityState,
    /// Optional physical address jumped to when delivering an unmasked IRQ.
    pub irq_vector: Option<u64>,
    /// Enable optional `gndli-jit` execution acceleration (Tier-0 used when `false`).
    pub use_jit: bool,
    /// When `true` (default), `SMC`/`HVC` with `VBAR_ELx == 0` returns [`SysExit::HostTrap`].
    pub trap_on_unhandled_smc: bool,
}

impl ChipConfig {
    /// Construct a default configuration for `(id, name)` at `100 MHz` (`NonSecure`).
    #[must_use]
    pub fn new(id: ChipId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            clock_hz: 100_000_000,
            initial_security: SecurityState::NonSecure,
            irq_vector: None,
            use_jit: false,
            trap_on_unhandled_smc: true,
        }
    }
}

/// User-installed watchpoint descriptor (kept distinct from internal MMIO watchpoints).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserWatchpoint {
    /// Inclusive start offset.
    pub addr: u64,
    /// Byte length.
    pub len: u64,
    /// Trigger on read.
    pub read: bool,
    /// Trigger on write.
    pub write: bool,
}

/// Single processor/core complex inside a [`crate::Machine`].
pub struct Chip {
    pub(crate) id: ChipId,
    name: String,
    pub(crate) clock_hz: u64,
    pub(crate) emu: Emulator,
    pub(crate) jit: Option<JitEngine>,
    pub(crate) bus: BusRouter,
    pub(crate) security: SecurityState,
    pub(crate) el3: Option<Aarch64El3>,
    pub(crate) sau: Option<Sau>,
    pub(crate) smm: Option<X86Smm>,
    pub(crate) translator: Option<ChipTranslator>,
    pub(crate) priv_level_override: Option<u8>,
    pub(crate) priv_guard: PrivGuard,
    pub(crate) priv_level_atomic: Arc<AtomicU8>,
    pub(crate) priv_flags_atomic: Arc<AtomicU8>,
    pub(crate) ram_ranges: Vec<(u64, u64, PagePerm)>,
    pub(crate) base_domain: Option<SecurityState>,
    pub(crate) last_paging_token: u64,
    pub(crate) last_code_paging_token: u64,
    pub(crate) gic_base: Option<u64>,
    pub(crate) irq_vector: Option<u64>,
    pub(crate) in_irq: bool,
    pub(crate) waiting_for_irq: bool,
    pub(crate) wfe_yields: bool,
    pub(crate) halted: bool,
    pub(crate) trap_on_unhandled_smc: bool,
    pub(crate) pending_irqs: BTreeSet<u32>,
    pub(crate) last_delivered_irq: Option<u32>,
    pub(crate) irq_count: u64,
    pub(crate) irq_return_stack: Vec<u64>,
    pub(crate) cycles: u64,
    pub(crate) user_watchpoints: BTreeMap<u64, UserWatchpoint>,
    pub(crate) ignore_watch_once: bool,
    pub(crate) mmio_capture: Arc<MmioCaptureState>,
    pub(crate) sysop_pending: Arc<Mutex<Option<PendingSysOp>>>,
    pub(crate) mmio_telemetry: MmioTelemetry,
    pub(crate) io_ports: Option<Arc<Mutex<IoPortRouter>>>,
    pub(crate) auto_sync_paging: bool,
    pub(crate) extra_sysregs: Arc<Mutex<BTreeMap<u32, u64>>>,
    pub(crate) riscv_timer_cmp: Arc<AtomicU64>,
    pub(crate) riscv_mmode: crate::chip_traps::RiscvMmodeState,
    pub(crate) x86_iret_watches: Vec<u64>,
    pub(crate) fast_snap_counter: u64,
    pub(crate) fast_snap_active_epoch: u64,
    pub(crate) user_op_overlay_sys: Option<Arc<Mutex<SysUserOpHandler>>>,
    pub(crate) user_op_overlay_intercepts_builtins: bool,
    pub(crate) irq_regs: CachedIrqRegs,
    pub(crate) irq_unmask_trap: Arc<AtomicBool>,
    pub(crate) has_irq_unmask_hook: bool,
    pub(crate) has_a64_priv_hook: bool,
    pub(crate) a64_fp_ctl_dirty: Arc<AtomicBool>,
    pub(crate) a64_sync_dirty: Arc<AtomicBool>,
    pub(crate) a64_fp_trap_mask: Arc<AtomicU8>,
    pub(crate) a64_fp_trap_active: bool,
    pub(crate) a64_ext_irq_pending: Option<u32>,
    pub(crate) a64_ext_fiq_pending: Option<u32>,
    pub(crate) a64_timer_fiq_id: Option<u32>,
    pub(crate) a64_timer_fiq_asserted: bool,
    pub(crate) a64_timer_icount_shift: u32,
    pub(crate) a64_timer_offset_ticks: u64,
    pub(crate) a64_shared_counter: Option<Arc<AtomicU64>>,
    pub(crate) virtio_dma: BTreeMap<u64, VirtioDmaConfig>,
    pub(crate) firewall_carveouts: Vec<FirewallRange>,
    pub(crate) guarded_ro_carveouts: Vec<FirewallRange>,
    pub(crate) guarded_ext: Option<Aarch64GuardedExt>,
    pub(crate) taint_tracker: Option<Arc<Mutex<WorldTaintTracker>>>,
    pub(crate) cortex_m_rt: Option<Arc<crate::periph::cortex_m::CortexMRuntime>>,
    pub(crate) has_user_code_injector: bool,
    pub(crate) has_virtio_device: bool,
    pub(crate) has_lazy_mmio_aperture: bool,
    pub(crate) sanitizer_suite: Option<Arc<Mutex<crate::kmemleak::SysSanitizerSuite>>>,
    pub(crate) sanitizer_hooks_active: bool,
}

impl core::fmt::Debug for Chip {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Chip")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("clock_hz", &self.clock_hz)
            .field("security", &self.security)
            .field("halted", &self.halted)
            .field("waiting_for_irq", &self.waiting_for_irq)
            .field("pc", &self.emu.pc())
            .finish_non_exhaustive()
    }
}

impl Chip {
    /// Construct a new [`Chip`] wrapping `decoder` with `config`.
    pub fn new(config: ChipConfig, decoder: Arc<dyn Decoder>) -> Result<Self, SysError> {
        let decoder = PrivCheckDecoder::wrap(decoder);
        let mut emu = Emulator::new(decoder, gndli_emu::EmulatorConfig::default());
        let jit = if config.use_jit {
            Some(JitEngine::new(JitConfig::default())?)
        } else {
            None
        };
        let mmio_capture = Arc::new(MmioCaptureState::default());
        let sysop_pending = Arc::new(Mutex::new(None));
        emu.set_code_injector(Some(Box::new(MmioBridgeInjector {
            capture: Arc::clone(&mmio_capture),
            inner: None,
        })));
        let priv_guard = PrivGuard::new();
        let priv_level_atomic = Arc::new(AtomicU8::new(1));
        let priv_flags_atomic = Arc::new(AtomicU8::new(priv_guard.to_flags()));
        let irq_regs = CachedIrqRegs::from_isa(emu.isa_info());
        let user_ops = &emu.isa_info().user_ops;
        let has_irq_unmask_hook = user_ops
            .iter()
            .any(|u| u == A64_DAIF_WR_USEROP_NAME || u == ARM_SYS_USEROP_NAME);
        let has_a64_priv_hook = user_ops
            .iter()
            .any(|u| u == A64_PRIV_CHECK_USEROP_NAME || u == PRIV_CHECK_USEROP_NAME);
        let mut chip = Self {
            id: config.id,
            name: config.name,
            clock_hz: config.clock_hz.max(1),
            emu,
            jit,
            bus: BusRouter::new(),
            security: config.initial_security,
            el3: None,
            sau: None,
            smm: None,
            translator: None,
            priv_level_override: None,
            priv_guard,
            priv_level_atomic,
            priv_flags_atomic,
            ram_ranges: Vec::new(),
            base_domain: None,
            last_paging_token: 0,
            last_code_paging_token: 0,
            gic_base: None,
            irq_vector: config.irq_vector,
            in_irq: false,
            waiting_for_irq: false,
            wfe_yields: false,
            halted: false,
            trap_on_unhandled_smc: config.trap_on_unhandled_smc,
            pending_irqs: BTreeSet::new(),
            last_delivered_irq: None,
            irq_count: 0,
            irq_return_stack: Vec::new(),
            cycles: 0,
            user_watchpoints: BTreeMap::new(),
            ignore_watch_once: false,
            mmio_capture,
            sysop_pending,
            mmio_telemetry: MmioTelemetry::new(),
            io_ports: None,
            auto_sync_paging: false,
            extra_sysregs: Arc::new(Mutex::new(BTreeMap::new())),
            riscv_timer_cmp: Arc::new(AtomicU64::new(u64::MAX)),
            riscv_mmode: crate::chip_traps::RiscvMmodeState::default(),
            x86_iret_watches: Vec::new(),
            fast_snap_counter: 0,
            fast_snap_active_epoch: 0,
            user_op_overlay_sys: None,
            user_op_overlay_intercepts_builtins: false,
            irq_regs,
            irq_unmask_trap: Arc::new(AtomicBool::new(false)),
            has_irq_unmask_hook,
            has_a64_priv_hook,
            a64_fp_ctl_dirty: Arc::new(AtomicBool::new(false)),
            a64_sync_dirty: Arc::new(AtomicBool::new(true)),
            a64_fp_trap_mask: Arc::new(AtomicU8::new(0)),
            a64_fp_trap_active: false,
            a64_ext_irq_pending: None,
            a64_ext_fiq_pending: None,
            a64_timer_fiq_id: None,
            a64_timer_fiq_asserted: false,
            a64_timer_icount_shift: 0,
            a64_timer_offset_ticks: 0,
            a64_shared_counter: None,
            virtio_dma: BTreeMap::new(),
            firewall_carveouts: Vec::new(),
            guarded_ro_carveouts: Vec::new(),
            guarded_ext: None,
            taint_tracker: None,
            cortex_m_rt: None,
            has_user_code_injector: false,
            has_virtio_device: false,
            has_lazy_mmio_aperture: false,
            sanitizer_suite: None,
            sanitizer_hooks_active: false,
        };
        chip.sync_mmu_mode();
        chip.reinstall_user_op_handler();
        Ok(chip)
    }

    pub(crate) fn reinstall_user_op_handler_pub(&mut self) {
        self.reinstall_user_op_handler();
    }

    pub(crate) fn reinstall_mmio_overlay_span(
        &mut self,
        base: u64,
        size: u64,
    ) -> Result<(), SysError> {
        self.install_mmio_overlay(base, size)
    }

    pub(crate) fn build_sys_user_op_handler(&self) -> SysUserOpHandler {
        SysUserOpHandler {
            default: DefaultUserOpHandler,
            pending: Arc::clone(&self.sysop_pending),
            has_el3: self.el3.is_some(),
            has_sau: self.sau.is_some(),
            has_smm: self.smm.is_some(),
            priv_level: Arc::clone(&self.priv_level_atomic),
            priv_flags: Arc::clone(&self.priv_flags_atomic),
            io_ports: self.io_ports.clone(),
            auto_sync_paging: self.auto_sync_paging,
            extra_sysregs: Arc::clone(&self.extra_sysregs),
            irq_unmask_trap: Arc::clone(&self.irq_unmask_trap),
            a64_fp_ctl_dirty: Arc::clone(&self.a64_fp_ctl_dirty),
            a64_sync_dirty: Arc::clone(&self.a64_sync_dirty),
            has_a64_sync_hook: self
                .emu
                .isa_info()
                .user_ops
                .iter()
                .any(|n| n == crate::a64_sys_dec::A64_SYNC_DIRTY_USEROP_NAME),
            a64_fp_trap_mask: Arc::clone(&self.a64_fp_trap_mask),
            daif_slot: self.irq_regs.daif,
            cortex_m_rt: self.cortex_m_rt.clone(),
        }
    }

    fn reinstall_user_op_handler(&mut self) {
        if let Some(ref shared) = self.user_op_overlay_sys {
            if let Ok(mut guard) = shared.lock() {
                guard.has_el3 = self.el3.is_some();
                guard.has_sau = self.sau.is_some();
                guard.has_smm = self.smm.is_some();
                guard.io_ports = self.io_ports.clone();
                guard.auto_sync_paging = self.auto_sync_paging;
                guard.cortex_m_rt = self.cortex_m_rt.clone();
            }
            return;
        }
        let handler = self.build_sys_user_op_handler();
        self.emu.set_user_op_handler(Box::new(handler));
    }

    /// Install a custom [`UserOpHandler`] overlay wrapping this chip's live internal
    /// `SysUserOpHandler` as its fallback.
    ///
    /// The closure `make` receives a live fallback handle (preserving `PrivGuard`, CP15, MSR,
    /// CSR, `syscall`/`sysret`/`swapgs`, `SMC`/`HVC`, and `PSCI`/`SBI`, and staying synchronized
    /// across `set_el3`, `set_sau`, `set_smm`, `set_io_ports`, `set_auto_sync_paging`, and
    /// `Chip::restore`). `PrivGuard` checks execute before the overlay, while internal synthetic
    /// `__gndli_*` ops and unprivileged CPL3/PL0/U-mode privileged ops bypass the overlay and
    /// route directly to `SysUserOpHandler`. If a [`JitEngine`] is attached, sets
    /// [`INTERCEPT_CALLOTHER`] and bumps its `CALLOTHER` epoch.
    pub fn install_user_op_overlay<F>(&mut self, make: F)
    where
        F: FnOnce(Box<dyn UserOpHandler>) -> Box<dyn UserOpHandler>,
    {
        self.install_user_op_overlay_scoped(UserOpOverlayScope::AllUserOps, make);
    }

    /// Remove any overlay installed by [`Self::install_user_op_overlay`] and restore the bare
    /// internal `SysUserOpHandler`.
    pub fn clear_user_op_overlay(&mut self) {
        if self.user_op_overlay_sys.take().is_some() {
            self.user_op_overlay_intercepts_builtins = false;
            let handler = self.build_sys_user_op_handler();
            self.emu.set_user_op_handler(Box::new(handler));
            if let Some(jit) = self.jit.as_mut() {
                if !self.sanitizer_hooks_active {
                    let mask = jit.intercept_mask() & !INTERCEPT_CALLOTHER;
                    jit.set_intercept_mask(mask);
                }
                let _epoch = jit.bump_callother_epoch();
            }
        }
    }

    /// Return `true` if a custom `UserOpHandler` overlay is currently installed on this chip.
    #[must_use]
    pub const fn has_user_op_overlay(&self) -> bool {
        self.user_op_overlay_sys.is_some()
    }

    /// Return `true` if the installed `UserOpHandler` overlay requires `INTERCEPT_CALLOTHER`.
    #[must_use]
    pub(crate) const fn overlay_requires_callother_intercept(&self) -> bool {
        self.user_op_overlay_sys.is_some() && self.user_op_overlay_intercepts_builtins
    }

    /// Return the chip's [`ChipId`].
    #[must_use]
    pub const fn id(&self) -> ChipId {
        self.id
    }

    /// Return the chip's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the chip's clock frequency in Hz.
    #[must_use]
    pub const fn clock_hz(&self) -> u64 {
        self.clock_hz
    }

    /// Return the chip's default address space.
    #[must_use]
    pub const fn default_space(&self) -> AddressSpaceId {
        self.emu.isa_info().default_space
    }

    /// Borrow the underlying [`Emulator`].
    #[must_use]
    pub const fn emu(&self) -> &Emulator {
        &self.emu
    }

    /// Mutably borrow the underlying [`Emulator`].
    pub fn emu_mut(&mut self) -> &mut Emulator {
        &mut self.emu
    }

    /// Borrow the optional [`JitEngine`].
    #[must_use]
    pub const fn jit(&self) -> Option<&JitEngine> {
        self.jit.as_ref()
    }

    /// Mutably borrow the optional [`JitEngine`].
    pub fn jit_mut(&mut self) -> Option<&mut JitEngine> {
        self.jit.as_mut()
    }

    /// Borrow the chip's [`BusRouter`].
    #[must_use]
    pub const fn bus(&self) -> &BusRouter {
        &self.bus
    }

    /// Mutably borrow the chip's [`BusRouter`].
    pub fn bus_mut(&mut self) -> &mut BusRouter {
        &mut self.bus
    }

    /// Return the active [`SecurityState`].
    #[must_use]
    pub const fn security(&self) -> SecurityState {
        self.security
    }

    /// Set the active [`SecurityState`].
    pub fn set_security(&mut self, security: SecurityState) {
        self.security = security;
        self.sync_mmu_mode();
    }

    /// Attach or detach a live [`ChipTranslator`] (x86 paging, AArch64 VMSA, or RISC-V Sv/PMP),
    /// wiring it into [`gndli_emu::SoftMmu`] and flushing all TLBs.
    pub fn set_translator(&mut self, translator: Option<ChipTranslator>) {
        match translator {
            Some(tr) => {
                tr.set_ram_space(self.default_space());
                tr.set_exec_ctx(self.priv_level(), self.security);
                self.last_paging_token = tr.paging_token();
                self.last_code_paging_token = tr.code_paging_token();
                let va = tr.as_va_translator();
                self.translator = Some(tr);
                self.emu.mmu_mut().set_translator(Some(va));
            }
            None => {
                self.translator = None;
                self.last_paging_token = 0;
                self.last_code_paging_token = 0;
                self.emu.mmu_mut().set_translator(None);
            }
        }
        self.emu.clear_decode_cache();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush();
        }
    }

    /// Borrow the attached live [`ChipTranslator`], if any.
    #[must_use]
    pub const fn translator(&self) -> Option<&ChipTranslator> {
        self.translator.as_ref()
    }

    /// Override the architectural privilege level passed to the live MMU (`0` = user,
    /// `1` = supervisor, `2` = EL2, `3` = EL3/M). Pass `None` to derive from `el3` or default `1`.
    /// Values greater than `3` are clamped to `3`.
    pub fn set_priv_level(&mut self, level: Option<u8>) {
        self.priv_level_override = level.map(|l| l.min(3));
        self.sync_mmu_mode();
    }

    /// Synchronize `SoftMmu::paging_enabled`, privilege/security context, and JIT code cache
    /// after updating guest paging registers (`CR0`/`CR3`/`ASID`/`satp`).
    pub fn sync_translator(&mut self) -> Result<(), SysError> {
        let priv_lvl = self.priv_level();
        let sec = self.security;
        let Some(status) = self.translator.as_ref().map(|tr| {
            tr.set_exec_ctx(priv_lvl, sec);
            tr.paging_status()
        }) else {
            return Ok(());
        };
        if status.token != self.last_paging_token {
            self.last_paging_token = status.token;
            if let Some(ref tr) = self.translator {
                tr.invalidate_all();
            }
            self.emu.mmu_mut().set_paging_enabled(status.enabled);
            self.emu.mmu_mut().flush_all_tlbs();
            if status.code_token != self.last_code_paging_token {
                self.last_code_paging_token = status.code_token;
                if let Some(jit) = self.jit.as_mut() {
                    let _flushed = jit.flush_data_tlbs(&self.emu)?;
                }
            }
        } else {
            self.emu.mmu_mut().set_paging_enabled(status.enabled);
        }
        Ok(())
    }

    /// Flush architectural and `SoftMmu` TLBs and selectively revalidate JIT code mappings.
    pub fn flush_all_tlbs(&mut self) -> Result<(), SysError> {
        if let Some(ref tr) = self.translator {
            tr.invalidate_all();
            let status = tr.paging_status();
            self.last_paging_token = status.token;
            self.last_code_paging_token = status.code_token;
            self.emu.mmu_mut().set_paging_enabled(status.enabled);
        }
        self.emu.mmu_mut().flush_all_tlbs();
        if let Some(jit) = self.jit.as_mut() {
            let _flushed = jit.flush_data_tlbs(&self.emu)?;
        }
        Ok(())
    }

    /// Attach an [`Aarch64El3`] world-gate (enabling `SMC`/`HVC`/`ERET` interception).
    pub fn set_el3(&mut self, el3: Option<Aarch64El3>) {
        if let Some(ref e) = el3 {
            self.security = e.security;
        }
        self.el3 = el3;
        self.sync_mmu_mode();
        self.reinstall_user_op_handler();
    }

    /// Borrow the attached [`Aarch64El3`], if any.
    #[must_use]
    pub const fn el3(&self) -> Option<&Aarch64El3> {
        self.el3.as_ref()
    }

    /// Mutably borrow the attached [`Aarch64El3`], if any.
    pub fn el3_mut(&mut self) -> Option<&mut Aarch64El3> {
        self.el3.as_mut()
    }

    /// Attach an ARMv8-M [`Sau`] (enabling `SG` gate interception).
    pub fn set_sau(&mut self, sau: Option<Sau>) {
        self.sau = sau;
        self.reinstall_user_op_handler();
    }

    /// Borrow the attached [`Sau`], if any.
    #[must_use]
    pub const fn sau(&self) -> Option<&Sau> {
        self.sau.as_ref()
    }

    /// Mutably borrow the attached [`Sau`], if any.
    pub fn sau_mut(&mut self) -> Option<&mut Sau> {
        self.sau.as_mut()
    }

    /// Attach an `x86_64` [`X86Smm`] controller.
    pub fn set_smm(&mut self, smm: Option<X86Smm>) {
        self.smm = smm;
        self.reinstall_user_op_handler();
    }

    /// Borrow the attached [`X86Smm`], if any.
    #[must_use]
    pub const fn smm(&self) -> Option<&X86Smm> {
        self.smm.as_ref()
    }

    /// Mutably borrow the attached [`X86Smm`], if any.
    pub fn smm_mut(&mut self) -> Option<&mut X86Smm> {
        self.smm.as_mut()
    }

    /// Configure the base address of a mapped [`GicV3`] used to arbitrate peripheral IRQs.
    pub fn set_gic_base(&mut self, base: Option<u64>) {
        self.gic_base = base;
    }

    /// Return the configured [`GicV3`] MMIO base address, if any.
    #[must_use]
    pub const fn gic_base(&self) -> Option<u64> {
        self.gic_base
    }

    /// Configure the IRQ handler vector address (set to `None` to wake `WFI` without branching).
    pub fn set_irq_vector(&mut self, vector: Option<u64>) {
        self.irq_vector = vector;
    }

    /// Configure whether unhandled `SMC`/`HVC` (`VBAR_ELx == 0`) traps immediately.
    pub fn set_trap_on_unhandled_smc(&mut self, trap: bool) {
        self.trap_on_unhandled_smc = trap;
    }

    /// Install an optional downstream [`CodeInjector`] while keeping MMIO bridging intact.
    pub fn set_code_injector(&mut self, injector: Option<Box<dyn CodeInjector>>) {
        self.has_user_code_injector = injector.is_some();
        self.emu
            .set_code_injector(Some(Box::new(MmioBridgeInjector {
                capture: Arc::clone(&self.mmio_capture),
                inner: injector,
            })));
    }

    /// Map flat guest RAM `[base, base + size)` directly into SoftMMU with `perms`.
    pub fn map_ram(&mut self, base: u64, size: u64, perms: PagePerm) -> Result<(), SysError> {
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
            .map_range(Address::new(space, base), size, perms)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
        if !self
            .ram_ranges
            .iter()
            .any(|&(b, s, _)| b == base && s == size)
        {
            self.ram_ranges.push((base, size, perms));
        }
        if self.guarded_ext.is_some() {
            let _guarded_wps = self.sync_guarded_ext_watchpoints()?;
        }
        Ok(())
    }

    /// Write raw bytes into guest physical RAM starting at `base`, bypassing paging and watchpoints.
    pub fn load_phys(&mut self, base: u64, data: &[u8]) -> Result<(), SysError> {
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .write_phys_raw(Address::new(space, base), data)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))
    }

    /// Read raw bytes from guest physical RAM starting at `base`, bypassing paging and watchpoints.
    pub fn read_phys(&self, base: u64, buf: &mut [u8]) -> Result<(), SysError> {
        let space = self.default_space();
        self.emu
            .mmu()
            .read_phys_raw(Address::new(space, base), buf)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))
    }

    /// Write raw bytes into guest RAM starting at `base`.
    pub fn load_bytes(&mut self, base: u64, data: &[u8]) -> Result<(), SysError> {
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .write_bytes(Address::new(space, base), data)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))
    }

    /// Read raw bytes from guest RAM starting at `base`.
    pub fn read_ram(&mut self, base: u64, buf: &mut [u8]) -> Result<(), SysError> {
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .read_bytes(Address::new(space, base), buf)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))
    }

    /// Mount an MMIO [`Peripheral`] onto the chip's [`BusRouter`] and install SoftMMU
    /// read/write watchpoint overlays so guest `Load`/`Store` instructions route through it.
    pub fn map_peripheral(
        &mut self,
        base: u64,
        device: Box<dyn Peripheral>,
    ) -> Result<(), SysError> {
        let size = device.size();
        self.check_peripheral_no_ram_overlap(base, size)?;
        if device.as_any().is::<crate::periph::VirtioMmio>() {
            self.has_virtio_device = true;
        }
        self.bus.map(base, device)?;
        self.install_mmio_overlay_impl(base, size)
    }

    /// Register an explicit [`StubOverride`] and install its SoftMMU watchpoint overlay.
    pub fn add_stub_override(&mut self, stub: StubOverride) -> Result<(), SysError> {
        let (start, size) = (stub.start, stub.size);
        let already_mapped = self.bus.contains(start);
        self.bus.add_stub_override(stub)?;
        if !already_mapped {
            self.install_mmio_overlay(start, size)?;
        }
        Ok(())
    }

    fn install_mmio_overlay(&mut self, base: u64, size: u64) -> Result<(), SysError> {
        self.install_mmio_overlay_impl(base, size)
    }

    /// Register a debugger/user watchpoint (separate from internal MMIO overlay watchpoints).
    pub fn add_watchpoint(
        &mut self,
        addr: u64,
        len: u64,
        read: bool,
        write: bool,
    ) -> Result<(), SysError> {
        let _end = checked_end(addr, len)?;
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .set_watchpoint(Address::new(space, addr), len, read, write, true)
            .map_err(|f| SysError::InvalidConfig(f.to_string()))?;
        let prev = self.user_watchpoints.insert(
            addr,
            UserWatchpoint {
                addr,
                len,
                read,
                write,
            },
        );
        if let Some(old) = prev {
            self.reapply_watchpoints_in_range(old.addr, old.len)?;
        }
        Ok(())
    }

    /// Remove a previously registered user watchpoint, preserving all overlapping MMIO
    /// overlays, stub overrides, and remaining user watchpoints.
    pub fn remove_watchpoint(&mut self, addr: u64) -> Result<bool, SysError> {
        let Some(wp) = self.user_watchpoints.remove(&addr) else {
            return Ok(false);
        };
        self.reapply_watchpoints_in_range(wp.addr, wp.len)?;
        Ok(true)
    }

    /// Return `true` if `addr` hits a user-installed watchpoint.
    #[must_use]
    pub fn is_user_watchpoint(&self, addr: u64, is_write: bool) -> bool {
        self.user_watchpoints.values().any(|wp| {
            let matches_dir = if is_write { wp.write } else { wp.read };
            matches_dir && addr >= wp.addr && addr < wp.addr.saturating_add(wp.len)
        })
    }

    /// Raise an interrupt line `irq` on this chip (routing through `GicV3` if configured).
    pub fn raise_irq(&mut self, irq: u32) -> Result<(), SysError> {
        if let Some(gic_base) = self.gic_base
            && let Some(gic) = self.bus.device_as::<GicV3>(gic_base)
        {
            gic.set_pending(irq)?;
            if let Some(top) = gic.pending_irq() {
                let _ins = self.pending_irqs.insert(top);
            }
            return Ok(());
        }
        let _ins = self.pending_irqs.insert(irq);
        Ok(())
    }

    /// Return `true` if the chip is halted.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    /// Set the halted flag explicitly.
    pub fn set_halted(&mut self, halted: bool) {
        self.halted = halted;
        self.emu.cpu_mut().halted = halted;
    }

    /// Return `true` if the chip is currently sleeping in `WFI`/`WFE`.
    #[must_use]
    pub const fn is_waiting_for_irq(&self) -> bool {
        self.waiting_for_irq
    }

    /// Return the most recently delivered IRQ number, if any.
    #[must_use]
    pub const fn last_delivered_irq(&self) -> Option<u32> {
        self.last_delivered_irq
    }

    /// Return total delivered IRQ count.
    #[must_use]
    pub const fn irq_count(&self) -> u64 {
        self.irq_count
    }

    /// Return total executed instructions / cycles on this chip.
    #[must_use]
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Return the active architectural privilege level (`0` = user, `1` = supervisor,
    /// `2` = EL2/HS, `3` = EL3/M).
    #[must_use]
    pub fn priv_level(&self) -> u8 {
        if let Some(lvl) = self.priv_level_override {
            lvl
        } else if let Some(ref el3) = self.el3 {
            el3.current_el.as_u8()
        } else {
            1
        }
    }

    /// Execute up to `max_insns` instructions on this chip, bridging MMIO accesses and
    /// privileged system `CALLOTHER` ops cleanly.
    pub fn run_instructions(&mut self, max_insns: u64) -> Result<SysExit, SysError> {
        self.run_instructions_traced(max_insns, None)
    }

    pub(crate) fn step_insn_bypassing_bp(&mut self, ttd: Option<&mut TtdSession>) -> EmuExit {
        let pc = self.emu.pc();
        let had_bp = self.emu.remove_breakpoint(pc);
        let exit = match ttd {
            Some(session) => session.record_run(&mut self.emu, 1),
            None => self.emu.step_insn(),
        };
        if had_bp {
            self.emu.add_breakpoint(pc);
        }
        exit
    }

    /// Execute up to `max_insns` instructions, optionally recording execution and MMIO reads
    /// into `ttd` (JIT acceleration is automatically bypassed while `ttd.is_some()`).
    pub fn run_instructions_traced(
        &mut self,
        max_insns: u64,
        mut ttd: Option<&mut TtdSession>,
    ) -> Result<SysExit, SysError> {
        if self.halted {
            return Ok(SysExit::Halted);
        }
        self.sync_mmu_mode();
        if !self.sync_guest_paging_regs()? {
            self.sync_translator()?;
        }
        self.a64_sync_dirty.store(false, Ordering::Release);
        let arch = self.emu.isa_info().arch;
        let is_a64 = arch == gndli_core::ArchId::Aarch64;
        let is_arm = matches!(arch, gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb);
        if is_a64 {
            self.try_deliver_a64_irq();
            let _wake = self.has_masked_pending_a64_irq();
        } else if is_arm {
            self.try_deliver_arm_irq();
            let _wake = self.has_masked_pending_arm_irq();
        } else if arch == gndli_core::ArchId::Riscv64 {
            self.try_deliver_riscv_timer_irq();
        } else if arch == gndli_core::ArchId::X86_64 {
            self.try_deliver_x86_irq();
        }
        self.deliver_pending_irq_if_ready();
        if self.waiting_for_irq {
            return Ok(SysExit::QuantumLimit);
        }
        let default_space = self.default_space();
        let mut remaining = max_insns;
        let mut auto_state = (u64::MAX, 0u32);
        let mut irq_state_dirty = true;
        let mut masked_a64 = false;
        let mut masked_arm = false;
        if is_a64 && self.a64_fp_ctl_dirty.load(Ordering::Acquire) {
            self.refresh_a64_fp_trap_flag();
        }
        while remaining > 0 {
            let before = self.emu.icount();
            if irq_state_dirty {
                if is_a64 {
                    masked_a64 = self.has_masked_pending_a64_irq();
                    self.irq_unmask_trap.store(masked_a64, Ordering::Release);
                } else if is_arm {
                    masked_arm = self.has_masked_pending_arm_irq();
                    self.irq_unmask_trap.store(masked_arm, Ordering::Release);
                }
                irq_state_dirty = false;
            }
            let step_a64_irq = masked_a64 && !self.has_irq_unmask_hook;
            let step_arm_irq =
                masked_arm && (!self.has_irq_unmask_hook || self.is_arm_in_it_block());
            let step_a64_fp = is_a64
                && !self.has_irq_unmask_hook
                && self.a64_fp_trap_active
                && self.a64_fp_trap_target_el().is_some();
            let stepped_one =
                self.needs_insn_priv_check() || step_a64_irq || step_arm_irq || step_a64_fp;
            let mut exit = if stepped_one {
                if let Some(violation) = self.check_priv_before_step() {
                    return Ok(violation);
                }
                if step_a64_fp && self.try_trap_a64_fp_before_step() {
                    remaining = remaining.saturating_sub(1);
                    self.cycles = self.cycles.saturating_add(1);
                    irq_state_dirty = true;
                    continue;
                }
                if let Some(session) = ttd.as_deref_mut() {
                    session.record_run(&mut self.emu, 1)
                } else {
                    self.emu.step_insn()
                }
            } else if let Some(session) = ttd.as_deref_mut() {
                session.record_run(&mut self.emu, remaining)
            } else if self.jit.is_some() {
                self.run_jit_slice(remaining)?
            } else {
                self.emu.run(remaining)
            };
            let used = self.emu.icount().saturating_sub(before);
            self.cycles = self.cycles.saturating_add(used);
            remaining = remaining.saturating_sub(used);

            let mut fp_mask_guard: Option<A64FpMaskGuard> = None;
            'dispatch: loop {
                match exit {
                    EmuExit::StepLimit => {
                        if step_a64_irq {
                            self.try_deliver_a64_irq();
                            irq_state_dirty = true;
                        }
                        if step_arm_irq {
                            self.try_deliver_arm_irq();
                            irq_state_dirty = true;
                        }
                        if !stepped_one || remaining == 0 || used == 0 {
                            return Ok(SysExit::QuantumLimit);
                        }
                    }
                    EmuExit::Halted => {
                        if self.insn_priv_check_required()
                            && let Some(violation) = self.check_priv_before_step()
                        {
                            let cpu = self.emu.cpu_mut();
                            cpu.halted = false;
                            cpu.icount = cpu.icount.saturating_sub(1);
                            self.cycles = self.cycles.saturating_sub(1);
                            return Ok(violation);
                        }
                        self.halted = true;
                        return Ok(SysExit::Halted);
                    }
                    EmuExit::Breakpoint(addr) => {
                        if self.try_deliver_x86_bp(addr.offset) {
                            break 'dispatch;
                        }
                        return Ok(SysExit::Breakpoint {
                            chip: self.id,
                            addr,
                        });
                    }
                    EmuExit::Watchpoint { addr, is_write } => {
                        if addr.space == default_space
                            && self.is_user_watchpoint(addr.offset, is_write)
                        {
                            if !self.ignore_watch_once {
                                self.ignore_watch_once = true;
                                return Ok(SysExit::EmuExit {
                                    chip: self.id,
                                    exit: EmuExit::Watchpoint { addr, is_write },
                                });
                            }
                            self.ignore_watch_once = false;
                        }
                        if addr.space != default_space
                            && let Some(step) = self.try_handle_csr_watchpoint(addr, is_write)?
                        {
                            remaining = remaining.saturating_sub(1);
                            if let Some(sys_exit) = self.map_watchpoint_step_exit(step)? {
                                return Ok(sys_exit);
                            }
                            break 'dispatch;
                        }
                        if addr.space == default_space
                            && !is_write
                            && let Some(step) = self.try_handle_x86_iret_watch(addr.offset)
                        {
                            remaining = remaining.saturating_sub(1);
                            if let Some(sys_exit) = self.map_watchpoint_step_exit(step)? {
                                return Ok(sys_exit);
                            }
                            break 'dispatch;
                        }
                        // SoftMmu reports `EmuExit::Watchpoint.addr` as a physical address under paging.
                        if addr.space == default_space && self.bus.contains_or_stub(addr.offset) {
                            let mmio_before = self.emu.icount();
                            let mmio_mode = match ttd.as_deref_mut() {
                                Some(session) => MmioDispatchMode::Record(session),
                                None => MmioDispatchMode::Live,
                            };
                            let step_exit = match self.dispatch_mmio_instruction_with_mode(
                                addr.offset,
                                is_write,
                                mmio_mode,
                            ) {
                                Ok(e) => e,
                                Err(e)
                                    if self.try_deliver_riscv_mmode_sys_exit(
                                        &e,
                                        is_write,
                                        &mut remaining,
                                        &mut irq_state_dirty,
                                    ) =>
                                {
                                    break 'dispatch;
                                }
                                Err(sys_exit) => return Ok(sys_exit),
                            };
                            if let Some(session) = ttd.as_deref_mut() {
                                session.sync_after_external_step(&mut self.emu);
                            }
                            let mmio_used = self.emu.icount().saturating_sub(mmio_before).max(1);
                            self.cycles = self.cycles.saturating_add(mmio_used);
                            remaining = remaining.saturating_sub(mmio_used);
                            if is_a64 {
                                self.try_deliver_a64_irq();
                            } else if is_arm {
                                self.try_deliver_arm_irq();
                            } else if arch == gndli_core::ArchId::Riscv64 {
                                self.sync_riscv_plic();
                                self.try_deliver_riscv_timer_irq();
                            }
                            irq_state_dirty = true;
                            if let Some(sys_exit) = self.finish_mmio_step_exit(step_exit) {
                                return Ok(sys_exit);
                            }
                        } else if addr.space == default_space
                            && self.is_firewall_carveout(addr.offset)
                        {
                            let fw_before = self.emu.icount();
                            let step_exit = match self
                                .handle_firewall_carveout_watchpoint(addr.offset, is_write)
                            {
                                Ok(e) => e,
                                Err(e)
                                    if self.try_deliver_riscv_mmode_sys_exit(
                                        &e,
                                        is_write,
                                        &mut remaining,
                                        &mut irq_state_dirty,
                                    ) =>
                                {
                                    break 'dispatch;
                                }
                                Err(sys_exit) => return Ok(sys_exit),
                            };
                            if let Some(session) = ttd.as_deref_mut() {
                                session.sync_after_external_step(&mut self.emu);
                            }
                            let fw_used = self
                                .emu
                                .icount()
                                .saturating_sub(fw_before)
                                .max(u64::from(matches!(step_exit, EmuExit::StepLimit)));
                            remaining = remaining.saturating_sub(fw_used);
                            self.cycles = self.cycles.saturating_add(fw_used);
                            if let Some(sys_exit) = self.map_watchpoint_step_exit(step_exit)? {
                                return Ok(sys_exit);
                            }
                        } else {
                            return Ok(SysExit::EmuExit {
                                chip: self.id,
                                exit: EmuExit::Watchpoint { addr, is_write },
                            });
                        }
                    }
                    EmuExit::HostTrap(ref msg) if msg == SYSOP_TRAP_SENTINEL => {
                        if let Some(op) = self.take_pending_sysop() {
                            if matches!(op, PendingSysOp::A64FpCheck) && fp_mask_guard.is_none() {
                                irq_state_dirty = true;
                                if self.try_trap_a64_fp_before_step() {
                                    break 'dispatch;
                                }
                                // Undo the synthetic icount increment from the deferred A64FpCheck exit.
                                self.emu.cpu_mut().icount = self.emu.icount().saturating_sub(1);
                                let saved = self.a64_fp_trap_mask.swap(0, Ordering::AcqRel);
                                fp_mask_guard = Some(A64FpMaskGuard {
                                    mask: Arc::clone(&self.a64_fp_trap_mask),
                                    saved,
                                });
                                let step_exit = self.step_insn_bypassing_bp(ttd.as_deref_mut());
                                if matches!(step_exit, EmuExit::StepLimit) {
                                    break 'dispatch;
                                }
                                self.cycles = self.cycles.saturating_sub(1);
                                exit = step_exit;
                                continue 'dispatch;
                            }
                            let needs_sync = !matches!(
                                op,
                                PendingSysOp::ArmSysInsn { .. }
                                    | PendingSysOp::X86Swapgs { .. }
                                    | PendingSysOp::X86CliIret { .. }
                                    | PendingSysOp::Wfi { .. }
                                    | PendingSysOp::Yield { .. }
                                    | PendingSysOp::PrivViolation { .. }
                                    | PendingSysOp::A64Brk { .. }
                                    | PendingSysOp::RiscvEbreak
                                    | PendingSysOp::CheckIrq { .. }
                                    | PendingSysOp::A64FpCtlWr { .. }
                                    | PendingSysOp::A64FpCheck
                                    | PendingSysOp::A64PrivCheck
                            );
                            let stop = self.apply_sysop(op);
                            irq_state_dirty = true;
                            if needs_sync {
                                self.sync_translator()?;
                            }
                            if let Some(s) = stop {
                                return Ok(s);
                            }
                        }
                    }
                    EmuExit::UnmodeledOp { name, addr, .. } => {
                        return Ok(SysExit::UnmodeledAccess {
                            chip: self.id,
                            addr: addr.offset,
                            size: 0,
                            component: name,
                        });
                    }
                    EmuExit::MemFault { addr, kind } => {
                        if let Some(sys_exit) = self.handle_mem_fault_exit(
                            addr,
                            kind,
                            &mut auto_state,
                            &mut irq_state_dirty,
                        )? {
                            return Ok(sys_exit);
                        }
                        break 'dispatch;
                    }
                    EmuExit::DecodeError { addr, msg } if is_a64 => {
                        match self.try_handle_a64_decode_error(addr.offset) {
                            crate::chip_traps_a64::GuardedInsnOutcome::Handled => {
                                irq_state_dirty = true;
                            }
                            crate::chip_traps_a64::GuardedInsnOutcome::HostTrap(trap) => {
                                return Ok(trap);
                            }
                            crate::chip_traps_a64::GuardedInsnOutcome::NotHandled => {
                                return Ok(SysExit::EmuExit {
                                    chip: self.id,
                                    exit: EmuExit::DecodeError { addr, msg },
                                });
                            }
                        }
                    }
                    other => {
                        return Ok(SysExit::EmuExit {
                            chip: self.id,
                            exit: other,
                        });
                    }
                }
                break 'dispatch;
            }
        }
        Ok(SysExit::QuantumLimit)
    }
}
