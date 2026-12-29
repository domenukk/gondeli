//! Zero-import Wasm-in-Wasm JIT linear-memory runtime bridge for [`crate::Workbench`].
//!
//! Strictly `#![forbid(unsafe_code)]`. Manages the stable linear-memory control block
//! (`WasmJitCtxBuf`), descriptor (`WasmJitInfo`), and 256-entry direct-mapped software TLB
//! (`[WasmTlbEntry; 256]`) so compiled guest `.wasm` modules instantiated by the JS Web Worker
//! can execute directly against `gndli_web.wasm`'s exported `WebAssembly.Memory`.

#![forbid(unsafe_code)]

use core::fmt;

#[cfg(any(target_arch = "wasm32", test))]
use gndli_core::{Address, AddressSpaceId, Endianness, ShadowTagMode};
#[cfg(any(target_arch = "wasm32", test))]
use gndli_emu::{EmuExit, Emulator, MemAccessFault, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};
#[cfg(any(target_arch = "wasm32", test))]
use gndli_jit::{
    JitExitReason, STORE_STATUS_ABORT, STORE_STATUS_OK, STORE_STATUS_SMC, WASM_TLB_PERM_READ,
    WASM_TLB_PERM_WRITE, WasmCodeRange, WasmCompileOptions, compile_block_for_host,
};
use gndli_jit::{WASM_TLB_ENTRIES, WasmTlbEntry, wasm_ctx_off};
#[cfg(any(target_arch = "wasm32", test))]
use gndli_sleigh::IsaInfo;
use gndli_system::ChipId;
#[cfg(any(target_arch = "wasm32", test))]
use gndli_system::SysExit;

use crate::emu::WebEmuState;
#[cfg(any(target_arch = "wasm32", test))]
use crate::format::format_hex_u64;
#[cfg(any(target_arch = "wasm32", test))]
use crate::rpc_types::{JitSyncOutData, serialize_err_envelope, serialize_ok_envelope};
use crate::sys::WebSysState;

/// Target kind constant for user-mode [`WebEmuState`].
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const JIT_TARGET_EMU: u32 = 0;

/// Target kind constant for full-system [`WebSysState`] chip 0.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const JIT_TARGET_SYS: u32 = 1;

/// Minimum pre-allocated guest register file size (`64 KiB`, covers AVX-512 and all SLEIGH regs).
const DEFAULT_JIT_REGS_BYTES: usize = 64 * 1024;

/// Minimum pre-allocated packed `unique` scratch arena size (`32 KiB`).
const DEFAULT_JIT_UNIQUE_BYTES: usize = 32 * 1024;

/// Hard upper bound for dynamically sized register / `unique` buffers (`16 MiB`).
#[cfg(any(target_arch = "wasm32", test))]
const MAX_JIT_BUF_BYTES: usize = 16 * 1024 * 1024;

/// `sync_in` return code: runtime ready for compiled Wasm block execution.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const SYNC_IN_OK: i32 = 0;

/// `sync_in` return code: invalid target kind or no active emulator/ISA/machine.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const SYNC_IN_NO_TARGET: i32 = -1;

/// `sync_in` return code: target is halted, waiting for IRQ, or uses unsupported endianness.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const SYNC_IN_UNAVAILABLE: i32 = -2;

/// `sync_in` return code: TTD recording or shadow taint is active; caller should use Tier-0.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const SYNC_IN_FALLBACK_TIER0: i32 = -3;

/// Fixed 40-byte little-endian descriptor exposed via `gndli_jit_info_ptr()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct WasmJitInfo {
    pub(crate) ctx_ptr: u32,
    pub(crate) regs_ptr: u32,
    pub(crate) unique_ptr: u32,
    pub(crate) tlb_ptr: u32,
    pub(crate) regs_len: u32,
    pub(crate) tlb_gen: u32,
    pub(crate) pc_lo: u32,
    pub(crate) pc_hi: u32,
    pub(crate) ctx_w0: u32,
    pub(crate) smc_epoch: u32,
}

const _: () = assert!(core::mem::size_of::<WasmJitInfo>() == 40);

/// Fixed 48-byte, 8-byte-aligned `WasmJitCtx` buffer matching `gndli_jit::wasm_ctx_off`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(8))]
pub(crate) struct WasmJitCtxBuf {
    pub(crate) next_pc: u64,
    pub(crate) insns_executed: u64,
    pub(crate) icount_budget: u64,
    pub(crate) unique_base: u32,
    pub(crate) exit_reason: u32,
    pub(crate) next_ctx_w0: u32,
    pub(crate) smc_pending: u32,
    pub(crate) tlb_base: u32,
    pub(crate) reserved: u32,
}

const _: () = {
    assert!(core::mem::size_of::<WasmJitCtxBuf>() == wasm_ctx_off::SIZE_WITH_TLB as usize);
    assert!(core::mem::offset_of!(WasmJitCtxBuf, next_pc) == wasm_ctx_off::NEXT_PC as usize);
    assert!(
        core::mem::offset_of!(WasmJitCtxBuf, insns_executed)
            == wasm_ctx_off::INSNS_EXECUTED as usize
    );
    assert!(
        core::mem::offset_of!(WasmJitCtxBuf, icount_budget) == wasm_ctx_off::ICOUNT_BUDGET as usize
    );
    assert!(
        core::mem::offset_of!(WasmJitCtxBuf, unique_base) == wasm_ctx_off::UNIQUE_BASE as usize
    );
    assert!(
        core::mem::offset_of!(WasmJitCtxBuf, exit_reason) == wasm_ctx_off::EXIT_REASON as usize
    );
    assert!(
        core::mem::offset_of!(WasmJitCtxBuf, next_ctx_w0) == wasm_ctx_off::NEXT_CTX_W0 as usize
    );
    assert!(
        core::mem::offset_of!(WasmJitCtxBuf, smc_pending) == wasm_ctx_off::SMC_PENDING as usize
    );
    assert!(core::mem::offset_of!(WasmJitCtxBuf, tlb_base) == wasm_ctx_off::TLB_BASE as usize);
};

#[cfg(any(target_arch = "wasm32", test))]
struct StepOutcome {
    exit: String,
    done: bool,
    halted: bool,
    stepped: bool,
    stepped_insns: u64,
    error: Option<String>,
}

/// Stable linear-memory runtime state for the browser Wasm-in-Wasm JIT bridge.
///
/// The boxed `info`, `ctx`, and `tlb` buffers are never reallocated after construction so their
/// linear-memory addresses remain stable for the lifetime of the [`crate::Workbench`].
pub(crate) struct WebJitState {
    info: Box<WasmJitInfo>,
    ctx: Box<WasmJitCtxBuf>,
    tlb: Box<[WasmTlbEntry; WASM_TLB_ENTRIES]>,
    in_flight: bool,
    active_target: u32,
    #[cfg(any(target_arch = "wasm32", test))]
    default_space: AddressSpaceId,
    #[cfg(any(target_arch = "wasm32", test))]
    active_regs_len: usize,
    #[cfg(any(target_arch = "wasm32", test))]
    active_unique_len: usize,
    required_regs_len: usize,
    required_unique_len: usize,
    mmu_tlb_epoch: u64,
    tlb_target: Option<u32>,
    smc_epoch: u32,
    smc_dirty: bool,
    #[cfg(any(target_arch = "wasm32", test))]
    smc_bumped_this_flight: bool,
    tlb_gen: u32,
    compiled_blocks: u64,
    pending_fault: Option<String>,
    stdout_cursor: usize,
    stderr_cursor: usize,
    #[cfg(any(target_arch = "wasm32", test))]
    last_budget_in: u64,
}

impl Default for WebJitState {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for WebJitState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebJitState")
            .field("in_flight", &self.in_flight)
            .field("active_target", &self.active_target)
            .field("smc_epoch", &self.smc_epoch)
            .field("tlb_gen", &self.tlb_gen)
            .field("compiled_blocks", &self.compiled_blocks)
            .finish()
    }
}

impl WebJitState {
    /// Allocate a fresh JIT bridge with stable boxed linear-memory buffers.
    #[must_use]
    pub(crate) fn new() -> Self {
        let mut state = Self {
            info: Box::new(WasmJitInfo::default()),
            ctx: Box::new(WasmJitCtxBuf::default()),
            tlb: Box::new([WasmTlbEntry::INVALID; WASM_TLB_ENTRIES]),
            in_flight: false,
            active_target: 0,
            #[cfg(any(target_arch = "wasm32", test))]
            default_space: AddressSpaceId(0),
            #[cfg(any(target_arch = "wasm32", test))]
            active_regs_len: 0,
            #[cfg(any(target_arch = "wasm32", test))]
            active_unique_len: 0,
            required_regs_len: DEFAULT_JIT_REGS_BYTES,
            required_unique_len: DEFAULT_JIT_UNIQUE_BYTES,
            mmu_tlb_epoch: u64::MAX,
            tlb_target: None,
            smc_epoch: 0,
            smc_dirty: false,
            #[cfg(any(target_arch = "wasm32", test))]
            smc_bumped_this_flight: false,
            tlb_gen: 0,
            compiled_blocks: 0,
            pending_fault: None,
            stdout_cursor: 0,
            stderr_cursor: 0,
            #[cfg(any(target_arch = "wasm32", test))]
            last_budget_in: 0,
        };
        state.refresh_static_ptrs();
        state
    }

    /// Return the current monotonic SMC invalidation epoch.
    #[must_use]
    pub(crate) const fn smc_epoch(&self) -> u32 {
        self.smc_epoch
    }

    /// Return the linear-memory byte address of [`WasmJitInfo`] (`0` if pointer exceeds `u32`).
    #[cfg(any(target_arch = "wasm32", test))]
    #[must_use]
    pub(crate) fn info_ptr_u32(&self) -> u32 {
        let addr = core::ptr::from_ref::<WasmJitInfo>(self.info.as_ref()).addr();
        u32::try_from(addr).unwrap_or(0)
    }

    /// Return the linear-memory byte address of [`WasmJitCtxBuf`] (`0` if pointer exceeds `u32`).
    #[cfg(any(target_arch = "wasm32", test))]
    #[must_use]
    pub(crate) fn ctx_ptr_u32(&self) -> u32 {
        let addr = core::ptr::from_ref::<WasmJitCtxBuf>(self.ctx.as_ref()).addr();
        u32::try_from(addr).unwrap_or(0)
    }

    /// Borrow the descriptor snapshot (used by native unit tests).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn info_snapshot(&self) -> WasmJitInfo {
        *self.info
    }

    /// Mutably borrow the control context buffer (used by native unit tests simulating a block).
    #[cfg(test)]
    pub(crate) fn ctx_mut(&mut self) -> &mut WasmJitCtxBuf {
        &mut self.ctx
    }

    /// Bump the SMC epoch (wrapping past zero is fine; JS compares `!==`), flushing the TLB.
    pub(crate) fn bump_smc_epoch(&mut self) {
        self.smc_epoch = self.smc_epoch.wrapping_add(1);
        self.info.smc_epoch = self.smc_epoch;
        self.smc_dirty = false;
        self.flush_tlb();
    }

    /// Invalidate cached TLB/code-cache metadata when the underlying guest state is reset or
    /// replaced (e.g. `emu_run { reset: true }`, `ttd_seek`, `load_binary`, `load_isa`, `sys_*`).
    pub(crate) fn invalidate_on_reset(&mut self) {
        self.in_flight = false;
        self.pending_fault = None;
        self.stdout_cursor = 0;
        self.stderr_cursor = 0;
        self.mmu_tlb_epoch = u64::MAX;
        self.tlb_target = None;
        self.bump_smc_epoch();
    }

    /// Explicitly reset JIT state, clearing `IN_CODE_CACHE` bits on any active emulator/machine.
    pub(crate) fn reset(&mut self, emu_state: &mut WebEmuState, sys_state: &mut WebSysState) {
        if let Some(ref mut emu) = emu_state.emu {
            let space = emu.isa_info().default_space;
            emu.mmu_mut().clear_all_code_bits(space);
            let _drained = emu.drain_smc_events();
        }
        if let Some(ref mut machine) = sys_state.machine
            && let Some(chip) = machine.chip_mut(ChipId(0))
        {
            let space = chip.default_space();
            chip.emu_mut().mmu_mut().clear_all_code_bits(space);
            let _drained = chip.emu_mut().drain_smc_events();
        }
        self.compiled_blocks = 0;
        self.required_regs_len = DEFAULT_JIT_REGS_BYTES;
        self.required_unique_len = DEFAULT_JIT_UNIQUE_BYTES;
        self.invalidate_on_reset();
    }

    fn refresh_static_ptrs(&mut self) {
        let ctx_addr = core::ptr::from_ref::<WasmJitCtxBuf>(self.ctx.as_ref()).addr();
        let tlb_addr =
            core::ptr::from_ref::<[WasmTlbEntry; WASM_TLB_ENTRIES]>(self.tlb.as_ref()).addr();
        self.info.ctx_ptr = u32::try_from(ctx_addr).unwrap_or(0);
        self.info.tlb_ptr = u32::try_from(tlb_addr).unwrap_or(0);
        self.info.smc_epoch = self.smc_epoch;
        self.info.tlb_gen = self.tlb_gen;
    }

    fn flush_tlb(&mut self) {
        self.tlb.fill(WasmTlbEntry::INVALID);
        self.tlb_gen = self.tlb_gen.wrapping_add(1);
        self.info.tlb_gen = self.tlb_gen;
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn invalidate_tlb_range(&mut self, addr: u64, len: u64, paging_enabled: bool) {
        if len == 0 {
            return;
        }
        if paging_enabled {
            self.flush_tlb();
            return;
        }
        let first_vpn = addr >> PAGE_SHIFT;
        let last_vpn = addr.saturating_add(len.saturating_sub(1)) >> PAGE_SHIFT;
        let span = last_vpn.saturating_sub(first_vpn);
        if span >= WASM_TLB_ENTRIES as u64 {
            self.flush_tlb();
            return;
        }
        for vpn in first_vpn..=last_vpn {
            self.tlb[WasmTlbEntry::slot_index(vpn)] = WasmTlbEntry::INVALID;
        }
        self.tlb_gen = self.tlb_gen.wrapping_add(1);
        self.info.tlb_gen = self.tlb_gen;
    }

    /// Synchronize guest state into linear-memory `WasmJitCtxBuf` + `WasmJitInfo` before running
    /// compiled Wasm blocks.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn sync_in(
        &mut self,
        target_kind: u32,
        budget: u64,
        emu_state: &mut WebEmuState,
        sys_state: &mut WebSysState,
    ) -> i32 {
        self.in_flight = false;
        self.pending_fault = None;
        self.smc_dirty = false;
        self.smc_bumped_this_flight = false;
        self.refresh_static_ptrs();

        let (emu, is_sys) = match target_kind {
            JIT_TARGET_EMU => {
                if emu_state.ttd.is_some() {
                    return SYNC_IN_FALLBACK_TIER0;
                }
                let Some(ref mut emu) = emu_state.emu else {
                    return SYNC_IN_NO_TARGET;
                };
                if emu.cpu().halted || emu_state.exit_code.is_some() {
                    return SYNC_IN_UNAVAILABLE;
                }
                (emu, false)
            }
            JIT_TARGET_SYS => {
                let Some(ref mut machine) = sys_state.machine else {
                    return SYNC_IN_NO_TARGET;
                };
                let Some(chip) = machine.chip_mut(ChipId(0)) else {
                    return SYNC_IN_NO_TARGET;
                };
                if chip.is_halted() || chip.is_waiting_for_irq() {
                    return SYNC_IN_UNAVAILABLE;
                }
                (chip.emu_mut(), true)
            }
            _ => return SYNC_IN_NO_TARGET,
        };

        if emu.isa_info().endian != Endianness::Little {
            return SYNC_IN_UNAVAILABLE;
        }
        if emu.shadow_mode() != ShadowTagMode::Off {
            return SYNC_IN_FALLBACK_TIER0;
        }

        let space = emu.isa_info().default_space;
        let pc = emu.pc().offset;
        let ctx_w0 = emu.context().words[0];
        let min_regs = isa_min_regs_bytes(emu.isa_info()).max(self.required_regs_len);
        let min_unique = self.required_unique_len;

        // Pre-size `regs` and `unique` strictly here so their addresses stay immovable across
        // the entire `sync_in .. sync_out` window (never resized inside `mem_*` / `compile`).
        let (regs, unique, mmu) = emu.split_for_jit_mut(min_regs, min_unique);
        let regs_addr = regs.as_ptr().addr();
        let unique_addr = unique.as_ptr().addr();
        let regs_len = regs.len();
        let unique_len = unique.len();

        let cur_epoch = mmu.tlb_epoch();
        if self.tlb_target != Some(target_kind) || self.mmu_tlb_epoch != cur_epoch {
            self.flush_tlb();
            self.mmu_tlb_epoch = cur_epoch;
            self.tlb_target = Some(target_kind);
        }

        let had_smc = !mmu.drain_smc_events().is_empty();
        if had_smc {
            mmu.clear_all_code_bits(space);
            emu.clear_decode_cache();
            self.bump_smc_epoch();
        }

        let regs_ptr = u32::try_from(regs_addr).unwrap_or(0);
        let unique_ptr = u32::try_from(unique_addr).unwrap_or(0);
        let tlb_ptr = self.info.tlb_ptr;

        self.ctx.next_pc = pc;
        self.ctx.insns_executed = 0;
        self.ctx.icount_budget = budget;
        self.ctx.unique_base = unique_ptr;
        self.ctx.exit_reason = JitExitReason::NextBlock as u32;
        self.ctx.next_ctx_w0 = ctx_w0;
        self.ctx.smc_pending = 0;
        self.ctx.tlb_base = tlb_ptr;
        self.ctx.reserved = 0;

        self.info.regs_ptr = regs_ptr;
        self.info.unique_ptr = unique_ptr;
        self.info.regs_len = u32::try_from(regs_len).unwrap_or(u32::MAX);
        self.info.pc_lo = pc as u32;
        self.info.pc_hi = (pc >> 32) as u32;
        self.info.ctx_w0 = ctx_w0;
        self.info.smc_epoch = self.smc_epoch;
        self.info.tlb_gen = self.tlb_gen;

        self.active_target = if is_sys {
            JIT_TARGET_SYS
        } else {
            JIT_TARGET_EMU
        };
        self.default_space = space;
        self.active_regs_len = regs_len;
        self.active_unique_len = unique_len;
        self.last_budget_in = budget;
        self.in_flight = true;

        if !is_sys {
            self.stdout_cursor = emu_state.stdout.len();
            self.stderr_cursor = emu_state.stderr.len();
        }

        SYNC_IN_OK
    }

    /// Compile the guest block or superblock starting at `(pc_lo, pc_hi, ctx_w0)` to `.wasm`
    /// bytes, marking all covered guest pages `IN_CODE_CACHE` for SMC tracking.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn compile(
        &mut self,
        pc_lo: u32,
        pc_hi: u32,
        ctx_w0: u32,
        emu_state: &mut WebEmuState,
        sys_state: &mut WebSysState,
    ) -> Option<Vec<u8>> {
        let entry_pc = u64::from(pc_lo) | (u64::from(pc_hi) << 32);
        let target = self.active_target;
        let emu = active_emu_mut(target, emu_state, sys_state)?;
        if emu.isa_info().endian != Endianness::Little {
            return None;
        }
        let space = emu.isa_info().default_space;
        let opts = WasmCompileOptions::fast();
        let unit = match compile_block_for_host(emu, entry_pc, ctx_w0, opts) {
            Ok(u) if !u.wasm_bytes.is_empty() => u,
            Ok(_empty) => return None,
            Err(_err) => return None,
        };

        let need_regs = usize::try_from(unit.min_regs_bytes).unwrap_or(usize::MAX);
        let need_unique = usize::try_from(unit.min_unique_bytes).unwrap_or(usize::MAX);
        let avail_regs = if self.in_flight {
            self.active_regs_len
        } else {
            self.required_regs_len
        };
        let avail_unique = if self.in_flight {
            self.active_unique_len
        } else {
            self.required_unique_len
        };
        if need_regs > avail_regs || need_unique > avail_unique {
            if need_regs <= MAX_JIT_BUF_BYTES && need_unique <= MAX_JIT_BUF_BYTES {
                self.required_regs_len = self
                    .required_regs_len
                    .max(need_regs.next_multiple_of(PAGE_SIZE));
                self.required_unique_len = self
                    .required_unique_len
                    .max(need_unique.next_multiple_of(PAGE_SIZE));
                // Bump epoch so the Worker exits cleanly to `sync_out` + next `sync_in` (which
                // resizes `reg_file` safely) instead of permanently rejecting this block.
                self.bump_smc_epoch();
            }
            return None;
        }

        let paging_enabled = emu.mmu().paging_enabled();
        if !mark_covered_code(emu, space, &unit.covered_ranges) {
            // Partial marking may have added `IN_CODE_CACHE` on earlier ranges; flush so the
            // software TLB cannot retain writable fast-path entries for those pages.
            self.flush_tlb();
            self.mmu_tlb_epoch = emu.mmu().tlb_epoch();
            return None;
        }
        for range in &unit.covered_ranges {
            self.invalidate_tlb_range(range.start, range.len, paging_enabled);
        }
        self.mmu_tlb_epoch = emu.mmu().tlb_epoch();
        self.compiled_blocks = self.compiled_blocks.saturating_add(1);
        Some(unit.wasm_bytes)
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn verify_ctx(&self, ctx_base: u32) -> bool {
        if !self.in_flight {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let expected = self.ctx_ptr_u32();
            expected != 0 && ctx_base == expected
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let expected = self.ctx_ptr_u32();
            expected == 0 || ctx_base == expected
        }
    }

    /// Slow-path `env.mem_load(ctx_base, addr, size) -> i64` helper called by compiled blocks.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn mem_load(
        &mut self,
        ctx_base: u32,
        addr: i64,
        size: i32,
        emu_state: &mut WebEmuState,
        sys_state: &mut WebSysState,
    ) -> i64 {
        if !self.verify_ctx(ctx_base) {
            self.ctx.exit_reason = JitExitReason::Fault as u32;
            return 0;
        }
        let sz = match size {
            1 | 2 | 4 | 8 => size as usize,
            _ => {
                self.ctx.exit_reason = JitExitReason::Fault as u32;
                self.pending_fault = Some(format!("invalid JIT load size {size}"));
                return 0;
            }
        };
        let is_sys = self.active_target == JIT_TARGET_SYS;
        let Some(emu) = active_emu_mut(self.active_target, emu_state, sys_state) else {
            self.ctx.exit_reason = JitExitReason::Fault as u32;
            return 0;
        };
        let guest_addr = addr as u64;
        let guest = Address::new(self.default_space, guest_addr);
        let mmu = emu.mmu_mut();
        let epoch_before = mmu.tlb_epoch();
        let mut buf = [0u8; 8];
        match mmu.read_bytes(guest, &mut buf[..sz]) {
            Ok(()) => {
                let epoch_after = mmu.tlb_epoch();
                if epoch_after != epoch_before || epoch_after != self.mmu_tlb_epoch {
                    self.flush_tlb();
                    self.mmu_tlb_epoch = epoch_after;
                }
                let page_off = guest_addr & PAGE_MASK;
                if page_off + (sz as u64) <= PAGE_SIZE as u64 {
                    let vpn = guest_addr >> PAGE_SHIFT;
                    if let Some(page) = mmu.resolve_wasm_tlb_page(self.default_space, vpn, false)
                        && let Ok(host_base) = u32::try_from(page.host_ptr.addr())
                    {
                        self.install_tlb_entry(vpn, host_base, WASM_TLB_PERM_READ);
                    }
                }
                u64::from_le_bytes(buf) as i64
            }
            Err(err) => {
                self.record_mem_error(err, is_sys);
                0
            }
        }
    }

    /// Slow-path `env.mem_store(ctx_base, addr, val, size) -> i32` helper called by compiled blocks.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn mem_store(
        &mut self,
        ctx_base: u32,
        addr: i64,
        val: i64,
        size: i32,
        emu_state: &mut WebEmuState,
        sys_state: &mut WebSysState,
    ) -> i32 {
        if !self.verify_ctx(ctx_base) {
            self.ctx.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT as i32;
        }
        let sz = match size {
            1 | 2 | 4 | 8 => size as usize,
            _ => {
                self.ctx.exit_reason = JitExitReason::Fault as u32;
                self.pending_fault = Some(format!("invalid JIT store size {size}"));
                return STORE_STATUS_ABORT as i32;
            }
        };
        let is_sys = self.active_target == JIT_TARGET_SYS;
        let Some(emu) = active_emu_mut(self.active_target, emu_state, sys_state) else {
            self.ctx.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT as i32;
        };
        let guest_addr = addr as u64;
        let guest = Address::new(self.default_space, guest_addr);
        let bytes = (val as u64).to_le_bytes();
        let mmu = emu.mmu_mut();
        let epoch_before = mmu.tlb_epoch();
        match mmu.write_bytes(guest, &bytes[..sz]) {
            Ok(()) => {
                let epoch_after = mmu.tlb_epoch();
                if epoch_after != epoch_before || epoch_after != self.mmu_tlb_epoch {
                    self.flush_tlb();
                    self.mmu_tlb_epoch = epoch_after;
                }
                if mmu.has_smc_events() {
                    let _drained = mmu.drain_smc_events();
                    mmu.clear_all_code_bits(self.default_space);
                    emu.clear_decode_cache();
                    self.ctx.smc_pending = 1;
                    self.smc_dirty = true;
                    self.smc_bumped_this_flight = true;
                    self.bump_smc_epoch();
                    return STORE_STATUS_SMC as i32;
                }
                let page_off = guest_addr & PAGE_MASK;
                if page_off + (sz as u64) <= PAGE_SIZE as u64 {
                    let vpn = guest_addr >> PAGE_SHIFT;
                    if let Some(page) = mmu.resolve_wasm_tlb_page(self.default_space, vpn, true)
                        && page.writable
                        && let Ok(host_base) = u32::try_from(page.host_mut_ptr.addr())
                    {
                        let perms = WasmTlbEntry::perm_flags_from_rw(page.readable, true);
                        self.install_tlb_entry(vpn, host_base, perms);
                    }
                }
                STORE_STATUS_OK as i32
            }
            Err(err) => {
                let epoch_after = mmu.tlb_epoch();
                if epoch_after != epoch_before {
                    self.flush_tlb();
                    self.mmu_tlb_epoch = epoch_after;
                }
                self.record_mem_error(err, is_sys);
                STORE_STATUS_ABORT as i32
            }
        }
    }

    /// Slow-path `env.bailout(ctx_base, inst_pc) -> i32` helper called by compiled blocks.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn bailout(&mut self, ctx_base: u32, inst_pc: i64) -> i32 {
        if !self.verify_ctx(ctx_base) {
            return JitExitReason::Fault as i32;
        }
        self.ctx.next_pc = inst_pc as u64;
        self.ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
        JitExitReason::BailoutToInterp as i32
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn install_tlb_entry(&mut self, vpn: u64, host_page_base: u32, perms: u32) {
        let entry = WasmTlbEntry::from_page(vpn, host_page_base, perms);
        if entry.tag_vpn == 0 {
            return;
        }
        let slot = WasmTlbEntry::slot_index(vpn);
        let prev = self.tlb[slot];
        // Preserve an existing WRITE bit on the same page+mapping during a subsequent read fill.
        if prev.tag_vpn == entry.tag_vpn && prev.host_delta == entry.host_delta {
            let combined = prev.perm_flags | entry.perm_flags;
            self.tlb[slot] = WasmTlbEntry {
                perm_flags: combined & (WASM_TLB_PERM_READ | WASM_TLB_PERM_WRITE),
                ..entry
            };
        } else {
            self.tlb[slot] = entry;
        }
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn record_mem_error(&mut self, err: MemAccessFault, is_sys: bool) {
        if is_sys {
            // In full-system mode, MMIO peripherals and guest page-table faults must be handled
            // by `Chip::run_instructions(1)` on `sync_out` after rolling back this instruction.
            self.ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return;
        }
        match err {
            MemAccessFault::Watchpoint { addr, is_write } => {
                self.ctx.exit_reason = JitExitReason::Breakpoint as u32;
                let kind = if is_write { "write" } else { "read" };
                self.pending_fault = Some(format!("{kind} watchpoint at {addr}"));
            }
            MemAccessFault::Fault { addr, kind } => {
                self.ctx.exit_reason = JitExitReason::Fault as u32;
                self.pending_fault = Some(format!("memory fault ({kind}) at {addr}"));
            }
        }
    }

    /// Commit updated guest state from `WasmJitCtxBuf` back into `emu_state`/`sys_state`, stepping
    /// one Tier-0 instruction on bailout (or zero-progress budget exhaustion), and return the typed
    /// [`JitSyncOutData`] payload.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn sync_out(
        &mut self,
        emu_state: &mut WebEmuState,
        sys_state: &mut WebSysState,
    ) -> Result<JitSyncOutData, &'static str> {
        let target = self.active_target;
        let is_sys = target == JIT_TARGET_SYS;
        if !self.in_flight {
            return Err("gndli_jit_sync_out called without an active sync_in");
        }
        self.in_flight = false;

        let next_pc = self.ctx.next_pc;
        let insns_executed = self.ctx.insns_executed.min(self.last_budget_in);
        let max_remaining = self.last_budget_in.saturating_sub(insns_executed);
        let mut budget_remaining = self.ctx.icount_budget.min(max_remaining);
        let reason_raw = self.ctx.exit_reason;
        let reason = JitExitReason::from_u32(reason_raw);
        let next_ctx_w0 = self.ctx.next_ctx_w0;
        let smc_pending = self.ctx.smc_pending != 0;

        let Some(emu) = active_emu_mut(target, emu_state, sys_state) else {
            return Err("JIT target disappeared before sync_out");
        };
        let space = self.default_space;
        if insns_executed > 0 {
            emu.add_icount(insns_executed);
        }
        emu.set_pc(Address::new(space, next_pc));
        let mut dec_ctx = emu.context();
        dec_ctx.words[0] = next_ctx_w0;
        emu.set_context(dec_ctx);

        let drained_smc = !emu.drain_smc_events().is_empty();
        let unrecorded_pending = smc_pending && !self.smc_bumped_this_flight;
        if unrecorded_pending || drained_smc || self.smc_dirty {
            emu.mmu_mut().clear_all_code_bits(space);
            emu.clear_decode_cache();
            self.bump_smc_epoch();
        }
        self.smc_bumped_this_flight = false;
        self.ctx.smc_pending = 0;

        let need_step = budget_remaining > 0
            && (reason == JitExitReason::BailoutToInterp
                || (reason == JitExitReason::BudgetExhausted && insns_executed == 0));

        let outcome = if need_step {
            let res = step_one_tier0(is_sys, emu_state, sys_state);
            if let Some(emu) = active_emu_mut(target, emu_state, sys_state)
                && !emu.drain_smc_events().is_empty()
            {
                emu.mmu_mut().clear_all_code_bits(space);
                emu.clear_decode_cache();
                self.bump_smc_epoch();
            }
            res
        } else {
            classify_jit_exit(reason, self.pending_fault.take())
        };

        if outcome.stepped_insns > 0 {
            budget_remaining = budget_remaining.saturating_sub(outcome.stepped_insns);
        } else if outcome.stepped {
            budget_remaining = budget_remaining.saturating_sub(1);
        }

        if is_sys {
            sys_state.total_insns = sys_state
                .total_insns
                .saturating_add(insns_executed)
                .saturating_add(outcome.stepped_insns);
        } else {
            emu_state.last_exit = Some(outcome.exit.clone());
            emu_state.sync_linux_streams();
        }

        struct FinalCursor {
            pc: u64,
            ctx_w0: u32,
            icount: u64,
        }
        let cursor = if let Some(emu) = active_emu_mut(target, emu_state, sys_state) {
            FinalCursor {
                pc: emu.pc().offset,
                ctx_w0: emu.context().words[0],
                icount: emu.icount(),
            }
        } else {
            FinalCursor {
                pc: next_pc,
                ctx_w0: next_ctx_w0,
                icount: 0,
            }
        };

        self.info.pc_lo = cursor.pc as u32;
        self.info.pc_hi = (cursor.pc >> 32) as u32;
        self.info.ctx_w0 = cursor.ctx_w0;
        self.info.smc_epoch = self.smc_epoch;
        self.info.tlb_gen = self.tlb_gen;

        struct StreamDelta {
            exit_code: Option<i32>,
            stdout_len: usize,
            stderr_len: usize,
            stdout_delta: String,
            stderr_delta: String,
        }
        let streams = if is_sys {
            StreamDelta {
                exit_code: None,
                stdout_len: 0,
                stderr_len: 0,
                stdout_delta: String::new(),
                stderr_delta: String::new(),
            }
        } else {
            let so_start = self.stdout_cursor.min(emu_state.stdout.len());
            let se_start = self.stderr_cursor.min(emu_state.stderr.len());
            let stdout_delta = String::from_utf8_lossy(&emu_state.stdout[so_start..]).into_owned();
            let stderr_delta = String::from_utf8_lossy(&emu_state.stderr[se_start..]).into_owned();
            self.stdout_cursor = emu_state.stdout.len();
            self.stderr_cursor = emu_state.stderr.len();
            StreamDelta {
                exit_code: emu_state.exit_code,
                stdout_len: emu_state.stdout.len(),
                stderr_len: emu_state.stderr.len(),
                stdout_delta,
                stderr_delta,
            }
        };

        let insns = insns_executed.saturating_add(outcome.stepped_insns);
        Ok(JitSyncOutData {
            target_kind: target,
            exit: outcome.exit,
            exit_reason: reason_raw,
            done: outcome.done,
            halted: outcome.halted,
            insns,
            insns_executed,
            stepped: outcome.stepped,
            stepped_insns: outcome.stepped_insns,
            icount: cursor.icount,
            budget_remaining,
            pc: format_hex_u64(cursor.pc),
            pc_lo: cursor.pc as u32,
            pc_hi: (cursor.pc >> 32) as u32,
            ctx_w0: cursor.ctx_w0,
            smc_epoch: self.smc_epoch,
            tlb_gen: self.tlb_gen,
            compiled_blocks: self.compiled_blocks,
            exit_code: streams.exit_code,
            stdout_len: streams.stdout_len,
            stderr_len: streams.stderr_len,
            stdout_delta: streams.stdout_delta,
            stderr_delta: streams.stderr_delta,
            error: outcome.error,
        })
    }

    /// Execute [`Self::sync_out`] and serialize directly into the standard JSON RPC envelope.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn sync_out_json(
        &mut self,
        emu_state: &mut WebEmuState,
        sys_state: &mut WebSysState,
    ) -> String {
        match self.sync_out(emu_state, sys_state) {
            Ok(data) => serialize_ok_envelope(&data),
            Err(err) => serialize_err_envelope(err),
        }
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn active_emu_mut<'a>(
    target_kind: u32,
    emu_state: &'a mut WebEmuState,
    sys_state: &'a mut WebSysState,
) -> Option<&'a mut Emulator> {
    match target_kind {
        JIT_TARGET_EMU => emu_state.emu.as_mut(),
        JIT_TARGET_SYS => sys_state
            .machine
            .as_mut()
            .and_then(|m| m.chip_mut(ChipId(0)))
            .map(gndli_system::Chip::emu_mut),
        _ => None,
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn isa_min_regs_bytes(isa: &IsaInfo) -> usize {
    let mut max_end = DEFAULT_JIT_REGS_BYTES;
    for rdef in isa.registers.all() {
        let end = usize::try_from(rdef.end_offset()).unwrap_or(MAX_JIT_BUF_BYTES);
        if end > max_end {
            max_end = end;
        }
    }
    max_end.next_multiple_of(PAGE_SIZE).min(MAX_JIT_BUF_BYTES)
}

#[cfg(any(target_arch = "wasm32", test))]
fn mark_covered_code(emu: &mut Emulator, space: AddressSpaceId, ranges: &[WasmCodeRange]) -> bool {
    let mmu = emu.mmu_mut();
    for range in ranges {
        if range.len == 0 {
            continue;
        }
        if mmu
            .mark_code_range(Address::new(space, range.start), range.len)
            .is_err()
        {
            return false;
        }
    }
    true
}

#[cfg(any(target_arch = "wasm32", test))]
fn classify_jit_exit(reason: JitExitReason, fault: Option<String>) -> StepOutcome {
    match reason {
        JitExitReason::NextBlock => StepOutcome {
            exit: "next_block".to_string(),
            done: false,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: None,
        },
        JitExitReason::BudgetExhausted => StepOutcome {
            exit: "step_limit".to_string(),
            done: false,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: None,
        },
        JitExitReason::Smc => StepOutcome {
            exit: "smc".to_string(),
            done: false,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: None,
        },
        JitExitReason::Halt => StepOutcome {
            exit: "halted".to_string(),
            done: true,
            halted: true,
            stepped: false,
            stepped_insns: 0,
            error: None,
        },
        JitExitReason::Syscall => StepOutcome {
            exit: "syscall".to_string(),
            done: false,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: None,
        },
        JitExitReason::Breakpoint => StepOutcome {
            exit: fault.clone().unwrap_or_else(|| "breakpoint".to_string()),
            done: true,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: fault,
        },
        JitExitReason::Panic => StepOutcome {
            exit: "panic".to_string(),
            done: true,
            halted: true,
            stepped: false,
            stepped_insns: 0,
            error: Some("internal JIT helper panic caught".to_string()),
        },
        JitExitReason::BailoutToInterp => StepOutcome {
            exit: "bailout".to_string(),
            done: false,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: None,
        },
        JitExitReason::Fault => StepOutcome {
            exit: fault.clone().unwrap_or_else(|| "fault".to_string()),
            done: true,
            halted: false,
            stepped: false,
            stepped_insns: 0,
            error: fault,
        },
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn step_one_tier0(
    is_sys: bool,
    emu_state: &mut WebEmuState,
    sys_state: &mut WebSysState,
) -> StepOutcome {
    if is_sys {
        let Some(ref mut machine) = sys_state.machine else {
            return StepOutcome {
                exit: "no_machine".to_string(),
                done: true,
                halted: true,
                stepped: false,
                stepped_insns: 0,
                error: Some("no active system machine".to_string()),
            };
        };
        let Some(chip) = machine.chip_mut(ChipId(0)) else {
            return StepOutcome {
                exit: "no_chip".to_string(),
                done: true,
                halted: true,
                stepped: false,
                stepped_insns: 0,
                error: Some("missing chip 0".to_string()),
            };
        };
        let before = chip.emu().icount();
        match chip.run_instructions(1) {
            Ok(sys_exit) => {
                let delta = chip.emu().icount().saturating_sub(before).max(1);
                let halted = chip.is_halted() || matches!(sys_exit, SysExit::Halted);
                let waiting = chip.is_waiting_for_irq();
                let done = halted || waiting || !matches!(sys_exit, SysExit::QuantumLimit);
                StepOutcome {
                    exit: sys_exit.to_string(),
                    done,
                    halted,
                    stepped: true,
                    stepped_insns: delta,
                    error: None,
                }
            }
            Err(err) => StepOutcome {
                exit: format!("sys_error: {err}"),
                done: true,
                halted: true,
                stepped: false,
                stepped_insns: 0,
                error: Some(err.to_string()),
            },
        }
    } else {
        let Some(ref mut emu) = emu_state.emu else {
            return StepOutcome {
                exit: "no_emulator".to_string(),
                done: true,
                halted: true,
                stepped: false,
                stepped_insns: 0,
                error: Some("no active emulator".to_string()),
            };
        };
        let before = emu.icount();
        let exit = emu.step_insn();
        let delta = emu.icount().saturating_sub(before);
        match exit {
            EmuExit::StepLimit => StepOutcome {
                exit: "step_limit".to_string(),
                done: false,
                halted: false,
                stepped: true,
                stepped_insns: delta.max(1),
                error: None,
            },
            EmuExit::SelfModifyingCode { .. } => StepOutcome {
                exit: "smc".to_string(),
                done: false,
                halted: false,
                stepped: true,
                stepped_insns: delta.max(1),
                error: None,
            },
            EmuExit::Halted => StepOutcome {
                exit: "halted".to_string(),
                done: true,
                halted: true,
                stepped: true,
                stepped_insns: delta,
                error: None,
            },
            EmuExit::SyscallExit(code) => {
                emu_state.exit_code = Some(code);
                StepOutcome {
                    exit: format!("syscall_exit({code})"),
                    done: true,
                    halted: true,
                    stepped: true,
                    stepped_insns: delta.max(1),
                    error: None,
                }
            }
            other => {
                let msg = other.to_string();
                StepOutcome {
                    exit: msg.clone(),
                    done: true,
                    halted: false,
                    stepped: delta > 0,
                    stepped_insns: delta,
                    error: Some(msg),
                }
            }
        }
    }
}
