// SPDX-License-Identifier: MIT OR Apache-2.0
//! Public accessors, configuration, registration hooks, and snapshot/restore APIs for [`Emulator`].

use std::collections::BTreeSet;

use gndli_core::{AddrRange, Address, MmuMode, ShadowTagMode};
use gndli_sleigh::{ContextState, Decoder, IsaInfo, SystemOverlaySpec};

use super::{EmuSnapshot, Emulator, EmulatorConfig};
use crate::alloc_wire::EmuExtras;
use crate::error::EmuError;
use crate::mem::{DirtyRestoreReport, SoftMmu};
use crate::overlay_handlers::{FidelityTracker, NondetSource, SyscallHandler, UserOpHandler};
use crate::sanitizer::{AsanLite, CodeInjector, ShadowCallStack};
use crate::shadow::ShadowState;
use crate::state::{CpuState, VcpuAbiState};

impl Emulator {
    /// Borrow optional lazily attached [`EmuExtras`] (`alloc_router`, `vmi`, `asan_and_taint`).
    #[must_use]
    pub fn extras(&self) -> Option<&EmuExtras> {
        self.extras.as_deref()
    }

    /// Mutably borrow (or lazily allocate) [`EmuExtras`].
    pub fn extras_mut(&mut self) -> &mut EmuExtras {
        self.extras.get_or_insert_with(Box::default)
    }

    /// Return `true` when a [`crate::AllocHookRouter`] is attached.
    #[must_use]
    pub fn has_alloc_router(&self) -> bool {
        self.extras
            .as_deref()
            .is_some_and(|e| e.alloc_router.is_some())
    }

    /// Replace the runtime configuration (propagating `msan_uninit` to [`SoftMmu`] and
    /// `shadow_stack_max_depth` to [`ShadowCallStack`]).
    pub fn set_config(&mut self, config: EmulatorConfig) {
        self.config = config;
        self.mmu.set_check_uninit(config.sanitizers.msan_uninit);
        self.shadow_stack
            .set_max_depth(config.sanitizers.shadow_stack_max_depth);
        if config.sanitizers.asan_heap && self.asan.is_none() {
            self.asan = Some(AsanLite::new(
                self.info.default_space,
                0x6000_0000,
                0x0400_0000,
                config.sanitizers.asan_redzone,
                config.sanitizers.asan_quarantine_limit,
            ));
        } else if !config.sanitizers.asan_heap {
            self.asan = None;
        }
    }

    /// Borrow the active [`EmulatorConfig`].
    #[must_use]
    pub const fn config(&self) -> &EmulatorConfig {
        &self.config
    }

    /// Borrow the underlying [`Decoder`].
    #[must_use]
    pub fn decoder(&self) -> &dyn Decoder {
        self.decoder.as_ref()
    }

    /// Borrow static ISA metadata.
    #[must_use]
    pub const fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    /// Return the canonical 256-bit SLEIGH specification + overlay digest.
    #[must_use]
    pub const fn spec_digest(&self) -> [u8; 32] {
        self.spec_digest
    }

    /// Borrow the active [`SystemOverlaySpec`].
    #[must_use]
    pub const fn overlay(&self) -> &SystemOverlaySpec {
        &self.overlay
    }

    /// Replace the active [`SystemOverlaySpec`] (splicing any `fixup_pcode` entries on
    /// `CALLOTHER` instructions) and clear the decode cache.
    pub fn set_overlay(&mut self, overlay: SystemOverlaySpec) {
        self.fixup_userop_mask = super::decode::build_fixup_userop_mask(&self.info, &overlay);
        self.overlay = overlay;
        self.decode_cache.clear();
    }

    /// Borrow architectural [`CpuState`].
    #[must_use]
    pub const fn cpu(&self) -> &CpuState {
        &self.cpu
    }

    /// Mutably borrow architectural [`CpuState`].
    pub fn cpu_mut(&mut self) -> &mut CpuState {
        &mut self.cpu
    }

    /// Borrow [`SoftMmu`].
    #[must_use]
    pub const fn mmu(&self) -> &SoftMmu {
        &self.mmu
    }

    /// Mutably borrow [`SoftMmu`].
    pub fn mmu_mut(&mut self) -> &mut SoftMmu {
        &mut self.mmu
    }

    /// Return the active [`SoftMmu`] translation/privilege mode (`0..NB_MMU_MODES`).
    #[must_use]
    pub const fn mmu_mode(&self) -> MmuMode {
        self.mmu.current_mmu_mode()
    }

    /// Switch the active [`SoftMmu`] translation/privilege mode without flushing other modes'
    /// `SoftMmu` TLB entries.
    pub fn set_mmu_mode(&mut self, mode: MmuMode) {
        self.mmu.set_mmu_mode(mode);
    }

    /// Return the active [`ShadowTagMode`] (`Off` by default).
    #[must_use]
    pub const fn shadow_mode(&self) -> ShadowTagMode {
        self.shadow.mode()
    }

    /// Switch the active [`ShadowTagMode`], clearing prior shadow tags.
    pub fn set_shadow_mode(&mut self, mode: ShadowTagMode) {
        self.shadow.set_mode(mode);
    }

    /// Return the 64-bit register shadow nonzero bucket mask (`0` = all registers clean).
    #[inline]
    #[must_use]
    pub const fn reg_shadow_nonzero_mask(&self) -> u64 {
        self.shadow.reg_shadow_nonzero_mask()
    }

    /// Borrow the unified [`ShadowState`].
    #[must_use]
    pub const fn shadow(&self) -> &ShadowState {
        &self.shadow
    }

    /// Mutably borrow the unified [`ShadowState`].
    pub fn shadow_mut(&mut self) -> &mut ShadowState {
        &mut self.shadow
    }

    /// Return disjoint mutable slices `(regs, unique, mmu)` sized to at least `min_regs` and
    /// `min_unique` bytes so `gndli-jit` never aliases [`CpuState`].
    pub fn split_for_jit_mut(
        &mut self,
        min_regs: usize,
        min_unique: usize,
    ) -> (&mut [u8], &mut [u8], &mut SoftMmu) {
        let (regs, unique) = self.cpu.reg_file.split_mut(min_regs, min_unique);
        (regs, unique, &mut self.mmu)
    }

    /// Return disjoint mutable borrows `(regs, unique, mmu, shadow)` for inline-shadow JIT calls.
    pub fn split_for_jit_with_shadow_mut(
        &mut self,
        min_regs: usize,
        min_unique: usize,
    ) -> (&mut [u8], &mut [u8], &mut SoftMmu, &mut ShadowState) {
        let (regs, unique) = self.cpu.reg_file.split_mut(min_regs, min_unique);
        (regs, unique, &mut self.mmu, &mut self.shadow)
    }

    /// Return the compact `#[repr(C)]` vCPU ABI header.
    #[must_use]
    pub fn abi_state(&self) -> VcpuAbiState {
        self.cpu.abi_state()
    }

    /// Current guest program counter.
    #[must_use]
    pub const fn pc(&self) -> Address {
        self.cpu.pc
    }

    /// Set the guest program counter and synchronize the architectural PC register.
    pub fn set_pc(&mut self, addr: Address) {
        if addr != self.cpu.pc {
            self.ignore_bp_once = false;
        }
        self.cpu.pc = addr;
        self.cpu.sync_pc_to_reg();
    }

    /// Synchronize `cpu.pc` into the architectural PC register.
    pub fn sync_pc_to_reg(&mut self) {
        self.cpu.sync_pc_to_reg();
    }

    /// Current SLEIGH decoder context state.
    #[must_use]
    pub const fn context(&self) -> ContextState {
        self.cpu.context
    }

    /// Set the SLEIGH decoder context state.
    pub fn set_context(&mut self, ctx: ContextState) {
        self.cpu.context = ctx;
    }

    /// Total retired guest instructions (and `REP` iterations).
    #[must_use]
    pub const fn icount(&self) -> u64 {
        self.cpu.icount
    }

    /// Increment `icount` by `n` (used by `gndli-jit` after executing compiled blocks).
    pub fn add_icount(&mut self, n: u64) {
        if n > 0 {
            self.ignore_bp_once = false;
        }
        self.cpu.icount = self.cpu.icount.saturating_add(n);
    }

    /// Read a named register as `u128`.
    pub fn get_reg(&self, name: &str) -> Result<u128, EmuError> {
        self.cpu.get_reg(&self.info, name)
    }

    /// Write a named register from `u128`.
    pub fn set_reg(&mut self, name: &str, val: u128) -> Result<(), EmuError> {
        self.cpu.set_reg(&self.info, name, val)
    }

    /// Install a custom [`UserOpHandler`].
    pub fn set_user_op_handler(&mut self, handler: Box<dyn UserOpHandler>) {
        self.user_op_handler = handler;
    }

    /// Install a pluggable [`SyscallHandler`].
    pub fn set_syscall_handler(&mut self, handler: Option<Box<dyn SyscallHandler>>) {
        self.syscall_handler = handler;
    }

    /// Replace the attached [`SyscallHandler`], returning the previous one.
    pub fn take_syscall_handler(&mut self) -> Option<Box<dyn SyscallHandler>> {
        self.syscall_handler.take()
    }

    /// Install or replace the TTD [`NondetSource`], returning the previous one.
    pub fn swap_nondet_source(
        &mut self,
        source: Option<Box<dyn NondetSource>>,
    ) -> Option<Box<dyn NondetSource>> {
        std::mem::replace(&mut self.nondet, source)
    }

    /// Return `true` when a TTD [`NondetSource`] is attached (inline JIT counters must defer to it).
    #[must_use]
    pub fn has_nondet_source(&self) -> bool {
        self.nondet.is_some()
    }

    /// Install an optional [`CodeInjector`] instrumentation callback.
    pub fn set_code_injector(&mut self, injector: Option<Box<dyn CodeInjector>>) {
        self.injector = injector;
    }

    /// Attach or replace the [`AsanLite`] allocator tracker.
    pub fn set_asan(&mut self, asan: Option<AsanLite>) {
        self.asan = asan;
    }

    /// Mutably borrow the attached [`AsanLite`] tracker, if any.
    pub fn asan_mut(&mut self) -> Option<&mut AsanLite> {
        self.asan.as_mut()
    }

    /// Borrow the [`ShadowCallStack`].
    #[must_use]
    pub const fn shadow_stack(&self) -> &ShadowCallStack {
        &self.shadow_stack
    }

    /// Mutably borrow the [`ShadowCallStack`].
    pub fn shadow_stack_mut(&mut self) -> &mut ShadowCallStack {
        &mut self.shadow_stack
    }

    /// Borrow the accumulated [`FidelityTracker`].
    #[must_use]
    pub const fn fidelity(&self) -> &FidelityTracker {
        &self.fidelity
    }

    /// Register a software breakpoint at `addr`.
    pub fn add_breakpoint(&mut self, addr: Address) {
        if self.breakpoints.insert(addr) {
            self.breakpoints_epoch = self.breakpoints_epoch.wrapping_add(1);
        }
    }

    /// Remove a software breakpoint at `addr`.
    pub fn remove_breakpoint(&mut self, addr: Address) -> bool {
        let removed = self.breakpoints.remove(&addr);
        if removed {
            self.breakpoints_epoch = self.breakpoints_epoch.wrapping_add(1);
        }
        removed
    }

    /// Return `true` if a breakpoint is installed at `addr`.
    #[inline]
    #[must_use]
    pub fn has_breakpoint(&self, addr: Address) -> bool {
        !self.breakpoints.is_empty() && self.breakpoints.contains(&addr)
    }

    /// Return a monotonic epoch incremented whenever [`Self::breakpoints`] changes.
    #[inline]
    #[must_use]
    pub const fn breakpoints_epoch(&self) -> u64 {
        self.breakpoints_epoch
    }

    /// Borrow the deterministic breakpoint set.
    #[must_use]
    pub const fn breakpoints(&self) -> &BTreeSet<Address> {
        &self.breakpoints
    }

    /// Drain queued self-modifying code ranges from [`SoftMmu`].
    pub fn drain_smc_events(&mut self) -> Vec<AddrRange> {
        self.mmu.drain_smc_events()
    }

    /// Clear the internal decoded-instruction cache.
    pub fn clear_decode_cache(&mut self) {
        self.decode_cache.clear();
    }

    /// Take a complete `< 1 ms` CoW snapshot of CPU, SoftMMU, shadow stack, `asan`, `extras`
    /// metadata (`alloc_router`, `user_sanitizers`, `asan_and_taint`), and fidelity state.
    pub fn snapshot(&mut self) -> EmuSnapshot {
        self.cpu.reg_file.clear_unique();
        if self.shadow.mode().is_enabled() {
            self.shadow.clear_unique();
        }
        EmuSnapshot {
            cpu: self.cpu.clone(),
            mem: self.mmu.snapshot(),
            shadow_stack: self.shadow_stack.clone(),
            fidelity: self.fidelity.clone(),
            shadow: self
                .shadow
                .mode()
                .is_enabled()
                .then(|| self.shadow.snapshot()),
            asan: self.asan.clone(),
            extras: self.extras.as_deref().map(EmuExtras::snapshot),
        }
    }

    fn restore_aux_state(&mut self, snap: &EmuSnapshot) {
        match &snap.shadow {
            Some(s) => self.shadow.restore(s),
            None if self.shadow.mode().is_enabled() => self.shadow.set_mode(ShadowTagMode::Off),
            None => {}
        }
        if snap.asan.is_some() || self.asan.is_some() {
            self.asan.clone_from(&snap.asan);
        }
        match &snap.extras {
            Some(ex_snap) => self.extras_mut().restore_from(ex_snap),
            None => {
                if let Some(ex) = self.extras.as_deref_mut() {
                    ex.alloc_router = None;
                    ex.user_sanitizers = None;
                    ex.asan_and_taint = None;
                    if ex.violation_ring.is_none() && ex.vmi.is_none() {
                        self.extras = None;
                    }
                }
            }
        }
        if !self.fidelity.counts().is_empty() || !snap.fidelity.counts().is_empty() {
            self.fidelity.clone_from(&snap.fidelity);
        }
        self.ignore_bp_once = false;
    }

    /// Restore CPU, SoftMMU, shadow stack, shadow state, `asan`, `extras`, and fidelity state
    /// from `snap` (preserving live `violation_ring` and `vmi` bus handles if attached).
    pub fn restore(&mut self, snap: &EmuSnapshot) {
        self.cpu.clone_from(&snap.cpu);
        self.mmu.restore(&snap.mem);
        self.shadow_stack.clone_from(&snap.shadow_stack);
        self.restore_aux_state(snap);
    }

    /// Restore CPU, dirty `SoftMmu` pages (in `O(dirty_pages)` time), shadow stack, and any
    /// enabled auxiliary state (`shadow`, `asan`, `extras`, and `fidelity`) from `snap`.
    ///
    /// Clears `ignore_bp_once` directly without bumping `icount`, and skips cloning auxiliary
    /// structures when they are disabled/empty on both `self` and `snap`. Keeps `SoftMmu`'s dirty
    /// log active when `keep_active` is `true`.
    pub fn restore_dirty_from(
        &mut self,
        snap: &EmuSnapshot,
        keep_active: bool,
    ) -> DirtyRestoreReport {
        self.cpu.clone_from(&snap.cpu);
        let report = self.mmu.restore_dirty_report(keep_active);
        self.mmu.restore_metadata_from(&snap.mem);
        if !self.shadow_stack.is_empty() || !snap.shadow_stack.is_empty() {
            self.shadow_stack.clone_from(&snap.shadow_stack);
        }
        self.restore_aux_state(snap);
        report
    }

    /// Compute a canonical 256-bit BLAKE3 digest of architectural CPU + memory state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-emu-state-v1\0");
        hasher.update(&self.cpu.arch_digest());
        hasher.update(&self.mmu.content_digest());
        *hasher.finalize().as_bytes()
    }
}
