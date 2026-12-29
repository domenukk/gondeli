// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end `cit::wasm::WasmJitArena` execution engine for `wasm32` hosts.
//!
//! Compiles hot guest superblocks into `.wasm` modules, publishes them into `__indirect_function_table`
//! via `cit::wasm::WasmJitArena`, and executes them directly from Rust via `call_indirect` with
//! zero per-block JavaScript crossings, an inline 256-entry linear-memory software TLB covering
//! both `SoftMmu` and `SharedRamRegion` pages, and synchronous [`JitMmioHook`] fast paths.

#![cfg(all(feature = "cit-runtime", target_family = "wasm"))]

use core::cell::Cell;
use core::ptr;
use std::panic::{AssertUnwindSafe, catch_unwind};

use cit::FunctionKind;
use cit::wasm::{WasmJitArena, WasmJitSlot, is_wasm_jit_available};
use gndli_core::{
    AddrRange, Address, AddressSpaceId, FastMap, FastSet, new_fast_map, new_fast_set,
};
use gndli_emu::{
    EmuExit, Emulator, MemAccessFault, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, SharedRamEpochs, SoftMmu,
};

use crate::abi::{
    JitExitReason, JitMmioHook, JitStats, STORE_STATUS_ABORT, STORE_STATUS_OK, STORE_STATUS_SMC,
};
use crate::error::JitError;
use crate::helpers_direct::{SharedDirectState, SharedTlbToken, collect_shared_slots};
use crate::tiering::{JitConfig, TierPolicy};

use super::superblock::compile_built_unit_for_host;
use super::{
    WASM_TLB_ENTRIES, WasmCodeRange, WasmCompileOptions, WasmHelperIndices, WasmTlbEntry,
    wasm_ctx_off,
};

const L1_SIZE: usize = 4_096;
const L1_MASK: usize = L1_SIZE - 1;
const MAX_CACHED_SLOTS: usize = 16_384;
const MAX_HIT_ENTRIES: usize = 32_768;
const MAX_CHAIN_STEPS: usize = 16_384;
const MIN_CHAIN_REGS_BYTES: usize = 8_192;
const MIN_CHAIN_UNIQ_BYTES: usize = 8_192;
const PAGE_OFF_MASK: usize = PAGE_SIZE - 1;

/// 48-byte, 8-byte-aligned `WasmJitCtx` buffer matching [`wasm_ctx_off`].
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default)]
struct WasmJitCtxBuf {
    next_pc: u64,
    insns_executed: u64,
    icount_budget: u64,
    unique_base: u32,
    exit_reason: u32,
    next_ctx_w0: u32,
    smc_pending: u32,
    tlb_base: u32,
    reserved: u32,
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

#[derive(Clone, Copy, Default)]
struct WasmL1Entry {
    pc: u64,
    ctx_w0: u32,
    table_index: u32,
    min_regs_bytes: usize,
    min_unique_bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct WasmBlockKey {
    pc: u64,
    ctx_w0: u32,
}

struct CompiledWasmSlot {
    slot: WasmJitSlot,
    min_regs_bytes: usize,
    min_unique_bytes: usize,
    covered_ranges: Vec<WasmCodeRange>,
}

struct ActiveWasmHost {
    mmu: *mut SoftMmu,
    default_space: AddressSpaceId,
    tlb: *mut WasmTlbEntry,
    shared_direct: *mut SharedDirectState<'static>,
    mmio: Option<*mut dyn JitMmioHook>,
    pending_exit: Option<EmuExit>,
}

thread_local! {
    static ACTIVE_HOST: Cell<*mut ActiveWasmHost> = const { Cell::new(ptr::null_mut()) };
}

struct ActiveHostGuard {
    prev: *mut ActiveWasmHost,
}

impl ActiveHostGuard {
    fn push(host: *mut ActiveWasmHost) -> Self {
        let prev = ACTIVE_HOST.with(|cell| cell.replace(host));
        Self { prev }
    }
}

impl Drop for ActiveHostGuard {
    fn drop(&mut self) {
        ACTIVE_HOST.with(|cell| cell.set(self.prev));
    }
}

#[inline]
const fn l1_slot(pc: u64, ctx_w0: u32) -> usize {
    let mix = (pc >> 1) ^ (pc >> 13) ^ (ctx_w0 as u64).wrapping_mul(0x9e37_79b9);
    (mix as usize) & L1_MASK
}

#[inline]
fn install_wasm_tlb_entry(tlb: *mut WasmTlbEntry, vpn: u64, host_base: usize, perm_flags: u32) {
    let Ok(base32) = u32::try_from(host_base) else {
        return;
    };
    let entry = WasmTlbEntry::from_page(vpn, base32, perm_flags);
    if entry.tag_vpn != 0 {
        let idx = WasmTlbEntry::slot_index(vpn);
        // SAFETY: `tlb` points to `WASM_TLB_ENTRIES` exclusively owned entries for this call.
        unsafe {
            ptr::write(tlb.add(idx), entry);
        }
    }
}

#[inline]
fn invalidate_wasm_tlb_all(tlb: *mut WasmTlbEntry) {
    // SAFETY: `tlb` points to `WASM_TLB_ENTRIES` exclusively owned entries for this call.
    unsafe {
        for idx in 0..WASM_TLB_ENTRIES {
            ptr::write(tlb.add(idx), WasmTlbEntry::INVALID);
        }
    }
}

#[inline]
fn invalidate_wasm_tlb_range(tlb: *mut WasmTlbEntry, start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let first = start >> PAGE_SHIFT;
    let last = start.saturating_add(len).saturating_sub(1) >> PAGE_SHIFT;
    if last.saturating_sub(first) >= WASM_TLB_ENTRIES as u64 {
        invalidate_wasm_tlb_all(tlb);
        return;
    }
    for vpn in first..=last {
        let idx = WasmTlbEntry::slot_index(vpn);
        // SAFETY: `tlb` points to `WASM_TLB_ENTRIES` exclusively owned entries.
        unsafe {
            ptr::write(tlb.add(idx), WasmTlbEntry::INVALID);
        }
    }
}

fn try_shared_load(
    host: &mut ActiveWasmHost,
    guest_addr: u64,
    page_off: usize,
    sz: usize,
) -> Option<u64> {
    // SAFETY: `host.shared_direct` is valid for the duration of `ActiveHostGuard`.
    let shared = unsafe { &mut *host.shared_direct };
    let page = shared.lookup(host.default_space, guest_addr)?;
    if !page.readable {
        return None;
    }
    let mut buf = [0u8; 8];
    // SAFETY: `shared` holds the exclusive direct guard over this 4 KiB page and `page_off + sz <= 4096`.
    unsafe {
        ptr::copy_nonoverlapping(page.host_data.add(page_off), buf.as_mut_ptr(), sz);
    }
    let perms = WasmTlbEntry::perm_flags_from_rw(true, page.writable);
    install_wasm_tlb_entry(
        host.tlb,
        guest_addr >> PAGE_SHIFT,
        page.host_data.addr(),
        perms,
    );
    shared.tlb_populated = true;
    Some(u64::from_le_bytes(buf))
}

fn try_shared_store(
    host: &mut ActiveWasmHost,
    guest_addr: u64,
    page_off: usize,
    bytes: &[u8],
) -> bool {
    // SAFETY: `host.shared_direct` is valid for the duration of `ActiveHostGuard`.
    let shared = unsafe { &mut *host.shared_direct };
    let Some(page) = shared.lookup(host.default_space, guest_addr) else {
        return false;
    };
    if !page.writable {
        return false;
    }
    // SAFETY: `shared` holds the exclusive direct guard and `page_off + bytes.len() <= 4096`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), page.host_data.add(page_off), bytes.len());
    }
    let perms = WasmTlbEntry::perm_flags_from_rw(page.readable, true);
    install_wasm_tlb_entry(
        host.tlb,
        guest_addr >> PAGE_SHIFT,
        page.host_data.addr(),
        perms,
    );
    shared.tlb_populated = true;
    true
}

fn with_shared_released<R>(
    host: &mut ActiveWasmHost,
    f: impl FnOnce(&mut ActiveWasmHost) -> R,
) -> R {
    // SAFETY: `host.shared_direct` is valid for the duration of `ActiveHostGuard`.
    let had = unsafe { (*host.shared_direct).is_active() };
    if had {
        // SAFETY: releasing guards before re-entrant `SoftMmu` or MMIO hooks avoids deadlock.
        unsafe {
            (*host.shared_direct).release();
        }
    }
    let out = f(host);
    if had {
        // SAFETY: re-acquiring guards after slow path completes.
        let ok = unsafe { (*host.shared_direct).reacquire() };
        if !ok {
            invalidate_wasm_tlb_all(host.tlb);
        }
    }
    out
}

extern "C" fn wasm_helper_mem_load(ctx_base: i32, addr: i64, size: i32) -> i64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let host_ptr = ACTIVE_HOST.with(Cell::get);
        if host_ptr.is_null() {
            return 0i64;
        }
        // SAFETY: `ctx_base` and `host_ptr` are live exclusive pointers owned by `run_wasm`.
        let ctx = unsafe { &mut *(ctx_base as usize as *mut WasmJitCtxBuf) };
        // SAFETY: `host_ptr` is exclusively active for this synchronous Wasm call.
        let host = unsafe { &mut *host_ptr };
        let sz = size as usize;
        if !matches!(sz, 1 | 2 | 4 | 8) {
            ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return 0;
        }
        let guest_addr = addr as u64;
        let page_off = (guest_addr as usize) & PAGE_OFF_MASK;
        if page_off + sz <= PAGE_SIZE {
            // Fast path 1: direct `SoftMmu` page read + TLB fill.
            let vpn = guest_addr >> PAGE_SHIFT;
            // SAFETY: `host.mmu` is exclusively borrowed for this JIT slice.
            let mmu = unsafe { &mut *host.mmu };
            if let Some(hit) = mmu.fast_page_read_rw(host.default_space, vpn) {
                let mut buf = [0u8; 8];
                buf[..sz].copy_from_slice(&hit.page.data[page_off..page_off + sz]);
                let mut host_base = hit.page.data.as_ptr().addr();
                let mut writable = hit.also_writable;
                if writable {
                    if let Some((wpage, true)) = mmu.fast_page_write_rw(host.default_space, vpn) {
                        host_base = wpage.data.as_mut_ptr().addr();
                    } else {
                        writable = false;
                    }
                }
                let perms = WasmTlbEntry::perm_flags_from_rw(true, writable);
                install_wasm_tlb_entry(host.tlb, vpn, host_base, perms);
                ctx.exit_reason = 0;
                return u64::from_le_bytes(buf) as i64;
            }
            // Fast path 2: cooperative `SharedRamRegion` page read + TLB fill.
            if let Some(val) = try_shared_load(host, guest_addr, page_off, sz) {
                ctx.exit_reason = 0;
                return val as i64;
            }
            // Fast path 3: direct single-scalar MMIO hook (e.g. `ChipFastMmio`).
            if let Some(mmio_ptr) = host.mmio {
                // SAFETY: `mmio_ptr` is exclusively borrowed for this slice; `try_read` does not
                // block on `SharedRamRegion` locks.
                let mmio = unsafe { &mut *mmio_ptr };
                if let Some(val) = mmio.try_read(guest_addr, sz as u32) {
                    ctx.exit_reason = 0;
                    return val as i64;
                }
            }
        }
        // Slow path: release shared guards and delegate to `SoftMmu::read_bytes`.
        let mut buf = [0u8; 8];
        let read_res = with_shared_released(host, |h| {
            // SAFETY: `h.mmu` is exclusively borrowed.
            let mmu = unsafe { &mut *h.mmu };
            mmu.read_bytes(Address::new(h.default_space, guest_addr), &mut buf[..sz])
        });
        match read_res {
            Ok(()) => {
                ctx.exit_reason = 0;
                u64::from_le_bytes(buf) as i64
            }
            Err(MemAccessFault::Watchpoint { .. }) => {
                ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
                0
            }
            Err(MemAccessFault::Fault { addr, kind }) => {
                host.pending_exit = Some(EmuExit::MemFault { addr, kind });
                ctx.exit_reason = JitExitReason::Fault as u32;
                0
            }
        }
    }));
    match res {
        Ok(v) => v,
        Err(_panic_payload) => {
            if ctx_base != 0 {
                // SAFETY: recording panic exit into live `ctx`.
                unsafe {
                    (*(ctx_base as usize as *mut WasmJitCtxBuf)).exit_reason =
                        JitExitReason::Panic as u32;
                }
            }
            0
        }
    }
}

extern "C" fn wasm_helper_mem_store(ctx_base: i32, addr: i64, val: i64, size: i32) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let host_ptr = ACTIVE_HOST.with(Cell::get);
        if host_ptr.is_null() {
            return STORE_STATUS_ABORT as i32;
        }
        // SAFETY: `ctx_base` and `host_ptr` are live exclusive pointers owned by `run_wasm`.
        let ctx = unsafe { &mut *(ctx_base as usize as *mut WasmJitCtxBuf) };
        // SAFETY: `host_ptr` is exclusively active for this synchronous Wasm call.
        let host = unsafe { &mut *host_ptr };
        let sz = size as usize;
        if !matches!(sz, 1 | 2 | 4 | 8) {
            ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return STORE_STATUS_ABORT as i32;
        }
        let guest_addr = addr as u64;
        let bytes = (val as u64).to_le_bytes();
        let page_off = (guest_addr as usize) & PAGE_OFF_MASK;
        if page_off + sz <= PAGE_SIZE {
            let vpn = guest_addr >> PAGE_SHIFT;
            // Fast path 1: direct `SoftMmu` writable non-code page + TLB fill.
            // SAFETY: `host.mmu` is exclusively borrowed.
            let mmu = unsafe { &mut *host.mmu };
            let epoch_before = mmu.tlb_epoch();
            if let Some((wpage, also_readable)) = mmu.fast_page_write_rw(host.default_space, vpn) {
                wpage.data[page_off..page_off + sz].copy_from_slice(&bytes[..sz]);
                let host_base = wpage.data.as_mut_ptr().addr();
                if mmu.tlb_epoch() != epoch_before {
                    invalidate_wasm_tlb_range(host.tlb, guest_addr & PAGE_MASK, PAGE_SIZE as u64);
                }
                let perms = WasmTlbEntry::perm_flags_from_rw(also_readable, true);
                install_wasm_tlb_entry(host.tlb, vpn, host_base, perms);
                return STORE_STATUS_OK as i32;
            }
            // Fast path 2: cooperative `SharedRamRegion` writable page + TLB fill.
            if try_shared_store(host, guest_addr, page_off, &bytes[..sz]) {
                return STORE_STATUS_OK as i32;
            }
            // Fast path 3: direct single-scalar MMIO write (guards released so DMA can lock RAM).
            if host.mmio.is_some() {
                let handled = with_shared_released(host, |h| {
                    let Some(mmio_ptr) = h.mmio else {
                        return false;
                    };
                    // SAFETY: `mmio_ptr` is exclusively borrowed for this slice.
                    unsafe { (*mmio_ptr).try_write(guest_addr, val as u64, sz as u32) }
                });
                if handled {
                    return STORE_STATUS_OK as i32;
                }
            }
        }
        // Slow path: release shared guards and delegate to `SoftMmu::write_bytes`.
        let write_res = with_shared_released(host, |h| {
            // SAFETY: `h.mmu` is exclusively borrowed.
            let mmu = unsafe { &mut *h.mmu };
            let smc_before = mmu.has_smc_events();
            let r = mmu.write_bytes(Address::new(h.default_space, guest_addr), &bytes[..sz]);
            let smc_hit = !smc_before && mmu.has_smc_events();
            (r, smc_hit)
        });
        match write_res {
            (Ok(()), true) => {
                invalidate_wasm_tlb_range(host.tlb, guest_addr, sz as u64);
                ctx.smc_pending = 1;
                STORE_STATUS_SMC as i32
            }
            (Ok(()), false) => STORE_STATUS_OK as i32,
            (Err(MemAccessFault::Watchpoint { .. }), _) => {
                ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
                STORE_STATUS_ABORT as i32
            }
            (Err(MemAccessFault::Fault { addr, kind }), _) => {
                host.pending_exit = Some(EmuExit::MemFault { addr, kind });
                ctx.exit_reason = JitExitReason::Fault as u32;
                STORE_STATUS_ABORT as i32
            }
        }
    }));
    match res {
        Ok(v) => v,
        Err(_panic_payload) => {
            if ctx_base != 0 {
                // SAFETY: recording panic exit into live `ctx`.
                unsafe {
                    (*(ctx_base as usize as *mut WasmJitCtxBuf)).exit_reason =
                        JitExitReason::Panic as u32;
                }
            }
            STORE_STATUS_ABORT as i32
        }
    }
}

extern "C" fn wasm_helper_bailout(ctx_base: i32, inst_pc: i64) -> i32 {
    if ctx_base != 0 {
        // SAFETY: `ctx_base` points to the live `WasmJitCtxBuf` for this synchronous call.
        let ctx = unsafe { &mut *(ctx_base as usize as *mut WasmJitCtxBuf) };
        ctx.next_pc = inst_pc as u64;
        ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
    }
    JitExitReason::BailoutToInterp as i32
}

/// Live `cit::wasm::WasmJitArena` execution state embedded in [`crate::JitEngine`] on `wasm32`.
pub(crate) struct WasmJitExec {
    arena: WasmJitArena,
    ctx: Box<WasmJitCtxBuf>,
    tlb: Box<[WasmTlbEntry; WASM_TLB_ENTRIES]>,
    l1: Box<[WasmL1Entry]>,
    slots: FastMap<WasmBlockKey, CompiledWasmSlot>,
    hits: FastMap<WasmBlockKey, u32>,
    rejected: FastSet<WasmBlockKey>,
    last_mmu_id: Option<u64>,
    last_mmu_tlb_epoch: u64,
    last_shared_epochs: Option<SharedRamEpochs>,
    shared_tlb_token: Option<SharedTlbToken>,
    last_strict_fp: bool,
}

impl Default for WasmJitExec {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmJitExec {
    pub(crate) fn new() -> Self {
        Self {
            arena: WasmJitArena::new(),
            ctx: Box::new(WasmJitCtxBuf::default()),
            tlb: Box::new([WasmTlbEntry::INVALID; WASM_TLB_ENTRIES]),
            l1: vec![WasmL1Entry::default(); L1_SIZE].into_boxed_slice(),
            slots: new_fast_map(),
            hits: new_fast_map(),
            rejected: new_fast_set(),
            last_mmu_id: None,
            last_mmu_tlb_epoch: 0,
            last_shared_epochs: None,
            shared_tlb_token: None,
            last_strict_fp: true,
        }
    }

    #[inline]
    pub(crate) fn invalidate_all_tlb(&mut self) {
        self.tlb.fill(WasmTlbEntry::INVALID);
        self.shared_tlb_token = None;
    }

    pub(crate) fn flush_all(&mut self, stats: &mut JitStats) -> usize {
        self.l1.fill(WasmL1Entry::default());
        self.hits.clear();
        self.rejected.clear();
        self.invalidate_all_tlb();
        let count = self.slots.len();
        if count > 0 {
            let drained: Vec<WasmJitSlot> = core::mem::take(&mut self.slots)
                .into_values()
                .map(|c| c.slot)
                .collect();
            WasmJitSlot::drop_batch(drained);
            stats.flushes = stats.flushes.saturating_add(1);
            stats.active_slots = 0;
        }
        count
    }

    pub(crate) fn invalidate_range(&mut self, start: u64, len: u64, stats: &mut JitStats) -> usize {
        if len == 0 {
            return 0;
        }
        invalidate_wasm_tlb_range(self.tlb.as_mut_ptr(), start, len);
        let end = start.saturating_add(len);
        let mut to_remove = Vec::new();
        for (&key, entry) in &self.slots {
            let overlaps = entry.covered_ranges.iter().any(|r| {
                let r_end = r.start.saturating_add(r.len);
                r.start < end && start < r_end
            });
            if overlaps {
                to_remove.push(key);
            }
        }
        self.rejected.retain(|k| k.pc < start || k.pc >= end);
        if to_remove.is_empty() {
            return 0;
        }
        self.l1.fill(WasmL1Entry::default());
        let mut revoked = Vec::with_capacity(to_remove.len());
        for key in to_remove {
            if let Some(entry) = self.slots.remove(&key) {
                revoked.push(entry.slot);
            }
        }
        let n = revoked.len();
        WasmJitSlot::drop_batch(revoked);
        stats.smc_invalidations = stats.smc_invalidations.saturating_add(n as u64);
        stats.active_slots = self.slots.len();
        n
    }

    fn helper_indices() -> WasmHelperIndices {
        WasmHelperIndices {
            mem_load: (wasm_helper_mem_load as *const ()).addr() as u32,
            mem_store: (wasm_helper_mem_store as *const ()).addr() as u32,
            bailout: (wasm_helper_bailout as *const ()).addr() as u32,
        }
    }

    fn lookup_l1_or_map(&mut self, key: WasmBlockKey) -> Option<WasmL1Entry> {
        let idx = l1_slot(key.pc, key.ctx_w0);
        let cached = self.l1[idx];
        if cached.table_index != 0 && cached.pc == key.pc && cached.ctx_w0 == key.ctx_w0 {
            return Some(cached);
        }
        let entry = self.slots.get(&key)?;
        let table_index = entry.slot.resolve_verified_typed(FunctionKind::User2)?;
        let l1_entry = WasmL1Entry {
            pc: key.pc,
            ctx_w0: key.ctx_w0,
            table_index,
            min_regs_bytes: entry.min_regs_bytes,
            min_unique_bytes: entry.min_unique_bytes,
        };
        self.l1[idx] = l1_entry;
        Some(l1_entry)
    }

    fn try_compile_and_publish(
        &mut self,
        emu: &mut Emulator,
        key: WasmBlockKey,
        strict_fp: bool,
        stats: &mut JitStats,
    ) -> Result<WasmL1Entry, JitError> {
        if self.slots.len() >= MAX_CACHED_SLOTS {
            self.flush_all(stats);
        }
        let mut opts = WasmCompileOptions::fast();
        opts.helpers = Self::helper_indices();
        opts.strict_fp = strict_fp;
        let has_shared = emu.mmu().has_shared_ram();
        if has_shared {
            emu.mmu_mut().set_mark_shared_code_on_fetch(true);
        }
        let compiled_res = compile_built_unit_for_host(emu, key.pc, key.ctx_w0, opts);
        if has_shared {
            emu.mmu_mut().set_mark_shared_code_on_fetch(false);
        }
        let compiled = compiled_res?;
        let mut published = self
            .arena
            .publish(&compiled.module)
            .map_err(|err| JitError::WasmBuild(err.to_string()))?;
        let Some(slot) = published.pop() else {
            return Err(JitError::WasmBuild(String::from(
                "cit WasmJitArena::publish returned zero slots",
            )));
        };
        let table_index = slot
            .resolve_verified_typed(FunctionKind::User2)
            .ok_or_else(|| {
                JitError::WasmBuild(String::from(
                    "published WasmJitSlot failed CPT verification",
                ))
            })?;
        let min_regs_bytes = (compiled.unit.min_regs_bytes as usize).max(64);
        let min_unique_bytes = (compiled.unit.min_unique_bytes as usize).max(64);
        self.slots.insert(
            key,
            CompiledWasmSlot {
                slot,
                min_regs_bytes,
                min_unique_bytes,
                covered_ranges: compiled.unit.covered_ranges,
            },
        );
        stats.wasm_compiles = stats.wasm_compiles.saturating_add(1);
        stats.tier2_compiles = stats.tier2_compiles.saturating_add(1);
        stats.active_slots = self.slots.len();
        let l1_entry = WasmL1Entry {
            pc: key.pc,
            ctx_w0: key.ctx_w0,
            table_index,
            min_regs_bytes,
            min_unique_bytes,
        };
        self.l1[l1_slot(key.pc, key.ctx_w0)] = l1_entry;
        Ok(l1_entry)
    }

    /// Executes up to `max_insns` instructions using live `cit::wasm` JIT modules via
    /// `__indirect_function_table` `call_indirect`, falling back cleanly to Tier-0 when no host
    /// compiler is registered.
    pub(crate) fn run<'m>(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
        config: &JitConfig,
        mut mmio: Option<&mut (dyn JitMmioHook + 'm)>,
        stats: &mut JitStats,
    ) -> Result<Option<EmuExit>, JitError> {
        if !is_wasm_jit_available() || (!config.enable_t1 && !config.enable_t2) {
            return Ok(None);
        }
        let default_space = emu.isa_info().default_space;
        let mmu_id = emu.mmu().instance_id();
        if self.last_mmu_id != Some(mmu_id) {
            self.flush_all(stats);
            self.last_mmu_id = Some(mmu_id);
            self.last_mmu_tlb_epoch = emu.mmu().data_tlb_epoch();
            self.last_shared_epochs = None;
        }
        let cur_strict_fp = emu.cpu().fp.strict_softfloat;
        if self.last_strict_fp != cur_strict_fp {
            self.flush_all(stats);
            self.last_strict_fp = cur_strict_fp;
        }
        let raw_threshold = match config.policy {
            TierPolicy::Deterministic { t1_threshold, .. } => t1_threshold,
            TierPolicy::Adaptive { t1_warmup, .. } => t1_warmup,
        };
        let hot_threshold = u32::try_from(raw_threshold.clamp(1, 8)).unwrap_or(4);
        let shared_slots = collect_shared_slots(emu.mmu(), config.single_vcpu);
        let mut shared_direct = SharedDirectState::new_lazy(shared_slots.as_slice());

        let mut remaining = max_insns;
        while remaining > 0 {
            self.sync_epochs_and_smc(emu, &mut shared_direct, stats);
            let pc_addr = emu.pc();
            let shadow_active = emu.shadow_mode().is_enabled()
                && (emu.reg_shadow_nonzero_mask() != 0
                    || emu.shadow().plane.allocated_pages() != 0);
            if shadow_active
                || emu.has_breakpoint(pc_addr)
                || emu.cpu().exclusive.valid
                || pc_addr.space != default_space
                || emu.mmu().paging_enabled()
            {
                shared_direct.release();
                if let Some(exit) = self.step_tier0_one(emu, &mut remaining, stats) {
                    return Ok(Some(exit));
                }
                continue;
            }

            let ctx_state = emu.context();
            let key = WasmBlockKey {
                pc: pc_addr.offset,
                ctx_w0: ctx_state.words[0],
            };
            let entry = if let Some(hit) = self.lookup_l1_or_map(key) {
                stats.cache_hits = stats.cache_hits.saturating_add(1);
                stats.l1_hits = stats.l1_hits.saturating_add(1);
                Some(hit)
            } else {
                stats.cache_misses = stats.cache_misses.saturating_add(1);
                stats.l1_misses = stats.l1_misses.saturating_add(1);
                if self.rejected.contains(&key) {
                    None
                } else {
                    if self.hits.len() >= MAX_HIT_ENTRIES {
                        self.hits.clear();
                    }
                    let count = self.hits.entry(key).or_insert(0);
                    *count = count.saturating_add(1);
                    if *count >= hot_threshold {
                        shared_direct.release();
                        match self.try_compile_and_publish(emu, key, cur_strict_fp, stats) {
                            Ok(compiled) => Some(compiled),
                            Err(JitError::UnsupportedBlock { .. }) => {
                                self.rejected.insert(key);
                                None
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        None
                    }
                }
            };

            let Some(mut cur_entry) = entry else {
                shared_direct.release();
                if let Some(exit) = self.step_tier0_one(emu, &mut remaining, stats) {
                    return Ok(Some(exit));
                }
                continue;
            };

            // Acquire cooperative shared-RAM guards before entering compiled Wasm blocks.
            let ok = shared_direct.ensure_acquired();
            let cur_token = shared_direct.token();
            if !ok {
                let _epoch_changed = shared_direct.take_epoch_changed();
                self.invalidate_all_tlb();
            } else if let Some(prev) = self.shared_tlb_token {
                if cur_token == Some(prev) {
                    shared_direct.tlb_populated = true;
                } else {
                    self.invalidate_all_tlb();
                }
            }

            let req_regs = cur_entry.min_regs_bytes.max(MIN_CHAIN_REGS_BYTES);
            let req_uniq = cur_entry.min_unique_bytes.max(MIN_CHAIN_UNIQ_BYTES);
            let (raw_reason, total_retired, final_pc, final_ctx_w0, pending_exit, smc_events) = {
                let (regs, unique, mmu, _shadow) =
                    emu.split_for_jit_with_shadow_mut(req_regs, req_uniq);
                let regs_base = regs.as_mut_ptr().addr() as i32;
                let regs_len = regs.len();
                let uniq_base = unique.as_mut_ptr().addr() as u32;
                let uniq_len = unique.len();
                let ctx_base = (&raw mut *self.ctx).addr() as i32;
                let tlb_ptr = self.tlb.as_mut_ptr();
                let tlb_base = tlb_ptr.addr() as u32;

                // SAFETY: Lifetime-erased pointer strictly scoped by `ActiveHostGuard`.
                let shared_erased: *mut SharedDirectState<'static> =
                    (&raw mut shared_direct).cast();
                let mmio_erased: Option<*mut dyn JitMmioHook> = mmio.as_deref_mut().map(|h| {
                    let raw: *mut (dyn JitMmioHook + '_) = h;
                    // SAFETY: Lifetime-erased pointer strictly scoped by `ActiveHostGuard`.
                    unsafe {
                        core::mem::transmute::<*mut (dyn JitMmioHook + '_), *mut dyn JitMmioHook>(
                            raw,
                        )
                    }
                });
                let mut host_state = ActiveWasmHost {
                    mmu: mmu as *mut SoftMmu,
                    default_space,
                    tlb: tlb_ptr,
                    shared_direct: shared_erased,
                    mmio: mmio_erased,
                    pending_exit: None,
                };
                let _guard = ActiveHostGuard::push(&raw mut host_state);

                let mut cur_pc = key.pc;
                let mut cur_w0 = key.ctx_w0;
                let mut chain_retired = 0u64;
                let mut chain_rem = remaining;
                let mut last_reason = JitExitReason::NextBlock as u32;
                self.ctx.unique_base = uniq_base;
                self.ctx.tlb_base = tlb_base;

                for _ in 0..MAX_CHAIN_STEPS {
                    self.ctx.next_pc = cur_pc;
                    self.ctx.insns_executed = 0;
                    self.ctx.icount_budget = chain_rem;
                    self.ctx.exit_reason = 0;
                    self.ctx.next_ctx_w0 = cur_w0;
                    self.ctx.smc_pending = 0;

                    // SAFETY: `cur_entry.table_index` was verified via `WasmJitArena` CPT for
                    // `FunctionKind::User2` (`extern "C" fn(i32, i32) -> i32`); `regs_base`,
                    // `ctx_base`, `uniq_base`, and `tlb_base` are valid disjoint linear-memory
                    // buffers owned for this synchronous call.
                    let func: extern "C" fn(i32, i32) -> i32 =
                        unsafe { core::mem::transmute(cur_entry.table_index as usize) };
                    last_reason = func(regs_base, ctx_base) as u32;
                    stats.wasm_entries = stats.wasm_entries.saturating_add(1);
                    stats.tier2_entries = stats.tier2_entries.saturating_add(1);
                    let ret = self.ctx.insns_executed;
                    chain_retired = chain_retired.saturating_add(ret);
                    chain_rem = chain_rem.saturating_sub(ret);
                    cur_pc = self.ctx.next_pc;
                    cur_w0 = self.ctx.next_ctx_w0;

                    if last_reason != JitExitReason::NextBlock as u32 || chain_rem == 0 {
                        break;
                    }
                    let slot_idx = l1_slot(cur_pc, cur_w0);
                    let next_l1 = self.l1[slot_idx];
                    if next_l1.table_index != 0
                        && next_l1.pc == cur_pc
                        && next_l1.ctx_w0 == cur_w0
                        && next_l1.min_regs_bytes <= regs_len
                        && next_l1.min_unique_bytes <= uniq_len
                    {
                        stats.cache_hits = stats.cache_hits.saturating_add(1);
                        stats.l1_hits = stats.l1_hits.saturating_add(1);
                        cur_entry = next_l1;
                        continue;
                    }
                    let next_key = WasmBlockKey {
                        pc: cur_pc,
                        ctx_w0: cur_w0,
                    };
                    if let Some(found) = self.slots.get(&next_key)
                        && found.min_regs_bytes <= regs_len
                        && found.min_unique_bytes <= uniq_len
                        && let Some(tidx) = found.slot.resolve_verified_typed(FunctionKind::User2)
                    {
                        let refilled = WasmL1Entry {
                            pc: cur_pc,
                            ctx_w0: cur_w0,
                            table_index: tidx,
                            min_regs_bytes: found.min_regs_bytes,
                            min_unique_bytes: found.min_unique_bytes,
                        };
                        self.l1[slot_idx] = refilled;
                        stats.cache_hits = stats.cache_hits.saturating_add(1);
                        stats.l1_misses = stats.l1_misses.saturating_add(1);
                        cur_entry = refilled;
                        continue;
                    }
                    break;
                }
                drop(_guard);
                let pex = host_state.pending_exit.take();
                let smc = mmu.drain_smc_events();
                (last_reason, chain_retired, cur_pc, cur_w0, pex, smc)
            };

            if shared_direct.take_epoch_changed() {
                shared_direct.tlb_populated = false;
                self.invalidate_all_tlb();
            } else if shared_direct.tlb_populated {
                if let Some(tok) = shared_direct.token() {
                    self.shared_tlb_token = Some(tok);
                } else {
                    shared_direct.tlb_populated = false;
                    self.invalidate_all_tlb();
                }
            }

            if total_retired > 0 {
                emu.add_icount(total_retired);
                remaining = remaining.saturating_sub(total_retired);
                stats.tier2_insns = stats.tier2_insns.saturating_add(total_retired);
            }

            let mut updated_ctx = ctx_state;
            updated_ctx.words[0] = final_ctx_w0;
            emu.set_context(updated_ctx);
            emu.set_pc(Address::new(default_space, final_pc));

            if !smc_events.is_empty() {
                for ev in &smc_events {
                    self.invalidate_range(ev.start, ev.len(), stats);
                }
            }

            match JitExitReason::from_u32(raw_reason) {
                JitExitReason::NextBlock | JitExitReason::BudgetExhausted => {
                    if JitExitReason::from_u32(raw_reason) == JitExitReason::BudgetExhausted
                        && remaining > 0
                        && total_retired == 0
                    {
                        shared_direct.release();
                        if let Some(exit) = self.step_tier0_one(emu, &mut remaining, stats) {
                            return Ok(Some(exit));
                        }
                    }
                }
                JitExitReason::Smc => {
                    if let Some(ev) = smc_events.first() {
                        self.invalidate_range(ev.start, ev.len(), stats);
                    } else {
                        self.flush_all(stats);
                    }
                }
                JitExitReason::BailoutToInterp => {
                    stats.bailouts = stats.bailouts.saturating_add(1);
                    if remaining > 0 {
                        shared_direct.release();
                        if let Some(exit) = self.step_tier0_one(emu, &mut remaining, stats) {
                            return Ok(Some(exit));
                        }
                    }
                }
                JitExitReason::Breakpoint => {
                    if let Some(exit) = pending_exit {
                        return Ok(Some(exit));
                    }
                    return Ok(Some(EmuExit::Breakpoint(Address::new(
                        default_space,
                        final_pc,
                    ))));
                }
                JitExitReason::Fault => {
                    if let Some(exit) = pending_exit {
                        return Ok(Some(exit));
                    }
                    return Err(JitError::Internal(format!(
                        "Wasm JIT fault at {final_pc:#x} without pending_exit"
                    )));
                }
                JitExitReason::Halt => return Ok(Some(EmuExit::Halted)),
                JitExitReason::Syscall => {
                    return Ok(Some(EmuExit::HostTrap(String::from("syscall"))));
                }
                JitExitReason::Panic => {
                    return Err(JitError::Internal(format!(
                        "Wasm JIT helper panicked near {final_pc:#x}"
                    )));
                }
            }
        }
        Ok(Some(EmuExit::StepLimit))
    }

    fn sync_epochs_and_smc(
        &mut self,
        emu: &mut Emulator,
        shared_direct: &mut SharedDirectState<'_>,
        stats: &mut JitStats,
    ) {
        let cur_tlb = emu.mmu().data_tlb_epoch();
        if cur_tlb != self.last_mmu_tlb_epoch {
            self.invalidate_all_tlb();
            self.last_mmu_tlb_epoch = cur_tlb;
        }
        if !shared_direct.is_active()
            && (emu.mmu().has_shared_ram() || self.last_shared_epochs.is_some())
        {
            let cur = emu.mmu().shared_ram_epochs();
            if let Some(prev) = self.last_shared_epochs {
                if cur.smc_epoch != prev.smc_epoch {
                    self.flush_all(stats);
                } else if cur.data_version != prev.data_version {
                    self.invalidate_all_tlb();
                }
            }
            self.last_shared_epochs = emu.mmu().has_shared_ram().then_some(cur);
        }
        if emu.mmu().has_smc_events() {
            let smc: Vec<AddrRange> = emu.mmu_mut().drain_smc_events();
            for ev in &smc {
                self.invalidate_range(ev.start, ev.len(), stats);
            }
        }
    }

    fn step_tier0_one(
        &mut self,
        emu: &mut Emulator,
        remaining: &mut u64,
        stats: &mut JitStats,
    ) -> Option<EmuExit> {
        let before = emu.icount();
        let exit = emu.step_insn();
        let delta = emu.icount().saturating_sub(before);
        stats.tier0_insns = stats.tier0_insns.saturating_add(delta);
        *remaining = remaining.saturating_sub(delta.max(1));
        if emu.mmu().has_smc_events() {
            let smc = emu.mmu_mut().drain_smc_events();
            for ev in &smc {
                self.invalidate_range(ev.start, ev.len(), stats);
            }
        }
        if matches!(exit, EmuExit::StepLimit) {
            None
        } else {
            Some(exit)
        }
    }
}
