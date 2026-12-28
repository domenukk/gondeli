//! Thin zero-glue `wasm32` linear-memory C ABI exports for [`crate::Workbench`].
//!
//! All `unsafe` code in `gndli-web` is strictly confined to this module. Every allocation
//! handed out by `alloc_raw` is tracked in a deterministic [`std::collections::BTreeMap`] so double-frees,
//! forged pointers, mismatched lengths, and out-of-bounds caller slices are rejected safely
//! without undefined behavior.

#[cfg(any(target_arch = "wasm32", test))]
use std::alloc::{Layout, alloc_zeroed, dealloc};
#[cfg(any(target_arch = "wasm32", test))]
use std::collections::BTreeMap;
#[cfg(any(target_arch = "wasm32", test))]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(any(target_arch = "wasm32", test))]
use std::ptr;
#[cfg(any(target_arch = "wasm32", test))]
use std::slice;
#[cfg(any(target_arch = "wasm32", test))]
use std::sync::{Mutex, MutexGuard};

#[cfg(any(target_arch = "wasm32", test))]
use crate::engine::Workbench;
#[cfg(target_arch = "wasm32")]
use crate::jit_bridge::SYNC_IN_NO_TARGET;
#[cfg(any(target_arch = "wasm32", test))]
use crate::rpc_types::{serialize_err_envelope, serialize_ok_envelope};

/// Maximum permitted single linear-memory allocation (128 MiB).
pub const MAX_WASM_ALLOC: usize = 128 * 1024 * 1024;

#[cfg(any(target_arch = "wasm32", test))]
#[derive(Clone, Copy)]
struct AllocEntry {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `AllocEntry` values are stored exclusively inside `ALLOCATIONS` behind a `Mutex`.
// All accesses (`read_caller_bytes`, test writes) and releases (`dealloc_raw`) synchronize on
// that mutex, and each allocation pointer is uniquely owned until removed.
#[cfg(any(target_arch = "wasm32", test))]
unsafe impl Send for AllocEntry {}

#[cfg(any(target_arch = "wasm32", test))]
static ALLOCATIONS: Mutex<BTreeMap<usize, AllocEntry>> = Mutex::new(BTreeMap::new());

#[cfg(any(target_arch = "wasm32", test))]
static WORKBENCH: Mutex<Option<Workbench>> = Mutex::new(None);

#[cfg(any(target_arch = "wasm32", test))]
fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Allocate `len` zeroed, unaligned (`align = 1`) bytes and record the region (with its original
/// allocation provenance) for bounds-checked ABI use.
///
/// Returns a null pointer when `len == 0`, `len > MAX_WASM_ALLOC`, or allocation fails.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
pub(crate) fn alloc_raw(len: usize) -> *mut u8 {
    if len == 0 || len > MAX_WASM_ALLOC {
        return ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 1) else {
        return ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero size (`1..=MAX_WASM_ALLOC`) and valid alignment `1`.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return ptr::null_mut();
    }
    let mut table = lock_unpoisoned(&ALLOCATIONS);
    let _prev = table.insert(raw.addr(), AllocEntry { ptr: raw, len });
    raw
}

/// Release a buffer previously returned by [`alloc_raw`].
///
/// Null pointers, zero/oversized lengths, unknown addresses, double-frees, and mismatched
/// lengths are ignored safely without calling the global allocator.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn dealloc_raw(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 || len > MAX_WASM_ALLOC {
        return;
    }
    let addr = ptr.addr();
    let removed = {
        let mut table = lock_unpoisoned(&ALLOCATIONS);
        match table.get(&addr).copied() {
            Some(entry) if entry.len == len => table.remove(&addr),
            _ => None,
        }
    };
    let Some(entry) = removed else {
        return;
    };
    if let Ok(layout) = Layout::from_size_align(entry.len, 1) {
        // SAFETY: `entry.ptr` is the original pointer returned by `alloc_zeroed(layout)` with
        // matching size `entry.len` and alignment `1`, preserving original provenance, and it has
        // just been removed from `ALLOCATIONS`, preventing double-free.
        unsafe { dealloc(entry.ptr, layout) };
    }
}

/// Copy `[ptr, ptr + len)` into an owned `Vec<u8>` if it lies wholly within a live allocation
/// handed out by [`alloc_raw`].
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn read_caller_bytes(ptr: *const u8, len: usize) -> Option<Vec<u8>> {
    if ptr.is_null() || len == 0 || len > MAX_WASM_ALLOC {
        return None;
    }
    let addr = ptr.addr();
    let req_end = addr.checked_add(len)?;
    let table = lock_unpoisoned(&ALLOCATIONS);
    let (&base, &entry) = table.range(..=addr).next_back()?;
    let base_end = base.checked_add(entry.len)?;
    if addr < base || req_end > base_end {
        return None;
    }
    let offset = addr - base;
    // SAFETY: While holding `ALLOCATIONS`, `[base, base + entry.len)` is a live, zero-initialized,
    // `align = 1` allocation originally returned as `entry.ptr` by `alloc_zeroed` and cannot be
    // deallocated by `dealloc_raw`. We verified `base <= addr <= req_end <= base_end`, so deriving
    // the slice from `entry.ptr.add(offset)` preserves original provenance and stays in bounds.
    let bytes = unsafe { slice::from_raw_parts(entry.ptr.add(offset), len) };
    Some(bytes.to_vec())
}

/// Write `data` into a live tracked allocation starting at `ptr` (test helper).
#[cfg(test)]
pub(crate) fn write_test_bytes(ptr: *mut u8, data: &[u8]) -> bool {
    if ptr.is_null() || data.is_empty() {
        return false;
    }
    let addr = ptr.addr();
    let Some(req_end) = addr.checked_add(data.len()) else {
        return false;
    };
    let table = lock_unpoisoned(&ALLOCATIONS);
    let Some((&base, &entry)) = table.range(..=addr).next_back() else {
        return false;
    };
    let Some(base_end) = base.checked_add(entry.len) else {
        return false;
    };
    if addr < base || req_end > base_end {
        return false;
    }
    let offset = addr - base;
    // SAFETY: While holding `ALLOCATIONS`, `[addr, req_end)` lies wholly inside a live
    // `align = 1` allocation originally returned as `entry.ptr` by `alloc_zeroed`, distinct from
    // the caller's `data` slice; `entry.ptr.add(offset)` preserves original provenance.
    unsafe { ptr::copy_nonoverlapping(data.as_ptr(), entry.ptr.add(offset), data.len()) };
    true
}

/// Return the number of currently live tracked allocations (test helper).
#[cfg(test)]
pub(crate) fn live_allocation_count() -> usize {
    lock_unpoisoned(&ALLOCATIONS).len()
}

/// Allocate a buffer via [`alloc_raw`], copy `bytes` into it, and return the packed
/// `(ptr as u64) | ((len as u64) << 32)` descriptor (or `0` if empty/oversized/non-32-bit ptr).
#[cfg(target_arch = "wasm32")]
fn pack_bytes(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len == 0 || len > MAX_WASM_ALLOC {
        return 0;
    }
    let raw = alloc_raw(len);
    if raw.is_null() {
        return 0;
    }
    let Ok(ptr32) = u32::try_from(raw as usize) else {
        dealloc_raw(raw, len);
        return 0;
    };
    let Ok(len32) = u32::try_from(len) else {
        dealloc_raw(raw, len);
        return 0;
    };
    // SAFETY: `raw` is a fresh, non-null, `align = 1` allocation of exactly `len` bytes from
    // `alloc_raw`, non-overlapping with the borrowed `bytes` slice.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), raw, len) };
    u64::from(ptr32) | (u64::from(len32) << 32)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn init_workbench_slot(slot: &mut Option<Workbench>) -> u32 {
    let prev_policy = slot.as_ref().map(Workbench::policy);
    let mut wb = Workbench::new();
    if let Some(policy) = prev_policy {
        wb = wb.with_policy(policy);
    }
    *slot = Some(wb);
    1
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn init_workbench() -> u32 {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    init_workbench_slot(&mut slot)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn dispatch_utf8_bytes(bytes: &[u8]) -> String {
    dispatch_utf8_bytes_with_bin(bytes, None)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn dispatch_utf8_bytes_with_bin(bytes: &[u8], bin: Option<&[u8]>) -> String {
    let Ok(req_str) = core::str::from_utf8(bytes) else {
        return serialize_err_envelope("invalid UTF-8 in request payload");
    };
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.dispatch_json_with_bin(req_str, bin)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn load_binary_raw(bytes: &[u8]) -> String {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    match wb.load_binary_bytes(bytes, None) {
        Ok(data) => serialize_ok_envelope(&data),
        Err(err) => serialize_err_envelope(&err.to_string()),
    }
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn probe_binary_raw(bytes: &[u8]) -> String {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    match wb.probe_binary(bytes) {
        Ok(data) => serialize_ok_envelope(&data),
        Err(err) => serialize_err_envelope(&err.to_string()),
    }
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn load_isa_raw(bytes: &[u8]) -> String {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    match wb.load_isa_gisa(bytes) {
        Ok(data) => serialize_ok_envelope(&data),
        Err(err) => serialize_err_envelope(&err.to_string()),
    }
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_sync_in_raw(target_kind: u32, budget: u64) -> i32 {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state
        .sync_in(target_kind, budget, &mut wb.emu_state, &mut wb.sys_state)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_info_ptr_raw() -> u32 {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state.info_ptr_u32()
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_compile_raw(pc_lo: u32, pc_hi: u32, ctx_w0: u32) -> Option<Vec<u8>> {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state
        .compile(pc_lo, pc_hi, ctx_w0, &mut wb.emu_state, &mut wb.sys_state)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_mem_load_raw(ctx_base: u32, addr: i64, size: i32) -> i64 {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state
        .mem_load(ctx_base, addr, size, &mut wb.emu_state, &mut wb.sys_state)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_mem_store_raw(ctx_base: u32, addr: i64, val: i64, size: i32) -> i32 {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state.mem_store(
        ctx_base,
        addr,
        val,
        size,
        &mut wb.emu_state,
        &mut wb.sys_state,
    )
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_bailout_raw(ctx_base: u32, inst_pc: i64) -> i32 {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state.bailout(ctx_base, inst_pc)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_sync_out_raw() -> String {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state
        .sync_out_json(&mut wb.emu_state, &mut wb.sys_state)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn jit_reset_raw() {
    let mut slot = lock_unpoisoned(&WORKBENCH);
    let wb = slot.get_or_insert_with(Workbench::new);
    wb.jit_state.reset(&mut wb.emu_state, &mut wb.sys_state);
}

/// Run `f` inside `catch_unwind`, returning `default` if a panic attempts to cross the ABI.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn guard_abi<T, F: FnOnce() -> T>(default: T, f: F) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(_panic) => default,
    }
}

/// Allocate `len` bytes in Wasm linear memory (`align = 1`, capped at [`MAX_WASM_ALLOC`]).
///
/// Returns `0` (null) on zero length, cap violation, or allocation failure.
// SAFETY: Exported symbol name `gndli_alloc` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_alloc(len: usize) -> *mut u8 {
    guard_abi(ptr::null_mut(), || alloc_raw(len))
}

/// Free `len` bytes previously returned by [`gndli_alloc`].
///
/// Null, zero, oversized, unknown, mismatched, and duplicate frees are ignored safely.
// SAFETY: Exported symbol name `gndli_dealloc` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_dealloc(ptr: *mut u8, len: usize) {
    guard_abi((), || dealloc_raw(ptr, len));
}

/// Initialize or reset the global [`Workbench`] instance, preserving any active
/// [`gndli_core::AnalysisPolicy`] restrictions. Returns `1` on success, `0` on failure.
// SAFETY: Exported symbol name `gndli_web_init` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_init() -> u32 {
    guard_abi(0, init_workbench)
}

/// Dispatch a UTF-8 JSON RPC request at `(req_ptr, req_len)`.
///
/// Returns `(resp_ptr as u64) | ((resp_len as u64) << 32)` allocated via [`gndli_alloc`]
/// (caller must release it via [`gndli_dealloc`]), or `0` on invalid pointer/bounds/panic.
// SAFETY: Exported symbol name `gndli_web_dispatch` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_dispatch(req_ptr: *const u8, req_len: usize) -> u64 {
    guard_abi(0, || {
        let Some(bytes) = read_caller_bytes(req_ptr, req_len) else {
            return 0;
        };
        let resp = dispatch_utf8_bytes(&bytes);
        pack_bytes(resp.as_bytes())
    })
}

/// Dispatch a UTF-8 JSON RPC request at `(req_ptr, req_len)` accompanied by an optional raw binary
/// payload at `(bin_ptr, bin_len)` (`bin_len == 0` passes an empty slice without reading `bin_ptr`).
///
/// Returns packed JSON response `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0` on
/// invalid pointer/bounds/panic.
// SAFETY: Exported symbol name `gndli_web_call_bin` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_call_bin(
    req_ptr: *const u8,
    req_len: usize,
    bin_ptr: *const u8,
    bin_len: usize,
) -> u64 {
    guard_abi(0, || {
        let Some(req_bytes) = read_caller_bytes(req_ptr, req_len) else {
            return 0;
        };
        let bin_bytes = if bin_len == 0 {
            Vec::new()
        } else {
            let Some(b) = read_caller_bytes(bin_ptr, bin_len) else {
                return 0;
            };
            b
        };
        let resp = dispatch_utf8_bytes_with_bin(&req_bytes, Some(&bin_bytes));
        pack_bytes(resp.as_bytes())
    })
}

/// Load a raw binary (ELF/PE/Mach-O) directly from `(ptr, len)` without hex inflation.
///
/// Returns packed JSON response `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0`
/// on invalid pointer/bounds/panic.
// SAFETY: Exported symbol name `gndli_web_load_binary` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_load_binary(ptr: *const u8, len: usize) -> u64 {
    guard_abi(0, || {
        let Some(bytes) = read_caller_bytes(ptr, len) else {
            return 0;
        };
        let resp = load_binary_raw(&bytes);
        pack_bytes(resp.as_bytes())
    })
}

/// Probe a raw binary (ELF/PE/Mach-O/Wasm/Linux image/raw) without requiring a loaded ISA.
///
/// Returns packed JSON response `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0`
/// on invalid pointer/bounds/panic.
// SAFETY: Exported symbol name `gndli_web_probe_binary` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_probe_binary(ptr: *const u8, len: usize) -> u64 {
    guard_abi(0, || {
        let Some(bytes) = read_caller_bytes(ptr, len) else {
            return 0;
        };
        let resp = probe_binary_raw(&bytes);
        pack_bytes(resp.as_bytes())
    })
}

/// Load a precompiled `.gisa` ISA blob directly from `(ptr, len)` without hex inflation.
///
/// Enables `hot_isa` automatically for fast browser lifting and emulation. Returns packed JSON
/// response `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0` on invalid bounds/panic.
// SAFETY: Exported symbol name `gndli_web_load_isa` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_load_isa(ptr: *const u8, len: usize) -> u64 {
    guard_abi(0, || {
        let Some(bytes) = read_caller_bytes(ptr, len) else {
            return 0;
        };
        let resp = load_isa_raw(&bytes);
        pack_bytes(resp.as_bytes())
    })
}

/// Take the pending raw binary blob staged by the most recent RPC call (e.g. `sys_snapshot`).
///
/// Returns packed `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0` if none is staged.
// SAFETY: Exported symbol name `gndli_web_take_blob` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_take_blob() -> u64 {
    guard_abi(0, || {
        let blob = {
            let mut slot = lock_unpoisoned(&WORKBENCH);
            slot.as_mut().and_then(Workbench::take_pending_blob)
        };
        match blob {
            Some(bytes) => pack_bytes(&bytes),
            None => 0,
        }
    })
}

/// Return the latest full-system `VirtioGpu` or `SimpleFb` frame encoded as a raw `GDFB` packet
/// (`[b"GDFB", width_le: u32, height_le: u32, rgba8888...]`), or `0` when no frame is available.
///
/// Caller must release non-zero results via [`gndli_dealloc`].
// SAFETY: Exported symbol name `gndli_web_sys_frame` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_sys_frame() -> u64 {
    guard_abi(0, || {
        let frame = {
            let mut slot = lock_unpoisoned(&WORKBENCH);
            slot.as_mut().and_then(Workbench::take_sys_frame_gdfb)
        };
        match frame {
            Some(bytes) => pack_bytes(&bytes),
            None => 0,
        }
    })
}

/// Return the crate version UTF-8 string packed as `(ptr | (len << 32))`.
///
/// The caller should release the returned buffer with [`gndli_dealloc`].
// SAFETY: Exported symbol name `gndli_web_version` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_web_version() -> u64 {
    guard_abi(0, || pack_bytes(crate::crate_version().as_bytes()))
}

/// Synchronize guest CPU state into the stable linear-memory `WasmJitCtx` and descriptor before
/// executing compiled Wasm JIT blocks (`target_kind`: `0` = user-mode `emu`, `1` = `sys` chip 0).
///
/// Returns `0` when ready, `-1` if no target is active, `-2` if halted/waiting/unsupported endian,
/// or `-3` if TTD or shadow taint is active (caller should fall back to Tier-0).
// SAFETY: Exported symbol name `gndli_jit_sync_in` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_sync_in(target_kind: u32, budget: u64) -> i32 {
    guard_abi(SYNC_IN_NO_TARGET, || jit_sync_in_raw(target_kind, budget))
}

/// Return the linear-memory byte pointer to the 40-byte `repr(C)` `WasmJitInfo` descriptor
/// (`[ctx_ptr, regs_ptr, unique_ptr, tlb_ptr, regs_len, tlb_gen, pc_lo, pc_hi, ctx_w0, smc_epoch]`).
// SAFETY: Exported symbol name `gndli_jit_info_ptr` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_info_ptr() -> u32 {
    guard_abi(0, jit_info_ptr_raw)
}

/// Compile the guest block or superblock at `(pc_lo | (pc_hi << 32), ctx_w0)` to `.wasm` bytes.
///
/// Marks covered guest pages `IN_CODE_CACHE` for SMC tracking and returns packed
/// `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0` on bailout/unsupported/resize.
// SAFETY: Exported symbol name `gndli_jit_compile` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_compile(pc_lo: u32, pc_hi: u32, ctx_w0: u32) -> u64 {
    guard_abi(0, || match jit_compile_raw(pc_lo, pc_hi, ctx_w0) {
        Some(bytes) => pack_bytes(&bytes),
        None => 0,
    })
}

/// Slow-path `env.mem_load` helper bound into JIT-compiled `.wasm` modules.
// SAFETY: Exported symbol name `gndli_jit_mem_load` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_mem_load(ctx_base: u32, addr: i64, size: i32) -> i64 {
    guard_abi(0, || jit_mem_load_raw(ctx_base, addr, size))
}

/// Slow-path `env.mem_store` helper bound into JIT-compiled `.wasm` modules.
// SAFETY: Exported symbol name `gndli_jit_mem_store` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_mem_store(ctx_base: u32, addr: i64, val: i64, size: i32) -> i32 {
    guard_abi(gndli_jit::STORE_STATUS_ABORT as i32, || {
        jit_mem_store_raw(ctx_base, addr, val, size)
    })
}

/// Slow-path `env.bailout` helper bound into JIT-compiled `.wasm` modules.
// SAFETY: Exported symbol name `gndli_jit_bailout` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_bailout(ctx_base: u32, inst_pc: i64) -> i32 {
    guard_abi(gndli_jit::JitExitReason::Panic as i32, || {
        jit_bailout_raw(ctx_base, inst_pc)
    })
}

/// Commit updated guest registers, PC, icount, and decode context back to the active emulator,
/// stepping one Tier-0 instruction on bailout (or zero-progress budget exhaustion).
///
/// Returns packed JSON response `(ptr | (len << 32))` freeable via [`gndli_dealloc`], or `0`
/// on panic.
// SAFETY: Exported symbol name `gndli_jit_sync_out` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_sync_out() -> u64 {
    guard_abi(0, || {
        let resp = jit_sync_out_raw();
        pack_bytes(resp.as_bytes())
    })
}

/// Reset JIT bridge state, clearing `IN_CODE_CACHE` bits, flushing the TLB, and bumping
/// `smc_epoch` so the host JS Worker drops all compiled blocks.
// SAFETY: Exported symbol name `gndli_jit_reset` is unique within `gndli-web` and matches the Wasm ABI.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn gndli_jit_reset() {
    guard_abi((), jit_reset_raw);
}
