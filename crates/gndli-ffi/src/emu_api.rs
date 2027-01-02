// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exported C11 ABI entry points for standalone `Emulator` handles (`gndli_emu_*`).

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::ffi::{CString, c_char, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use gndli_agent::gndli_emu::EmuExit;
use gndli_agent::gndli_jit::check_no_rwx;
use gndli_agent::gndli_sleigh::CompiledIsa;

use crate::api::map_handle_error;
use crate::dto::{FfiEmuStepReport, encode_dto};
use crate::emu::{
    FfiEmulator, RawUserOpInvoker, UserOpHookResult, load_isa_cached, validate_mem_range,
};
pub use crate::emu_api_ext::{
    gndli_emu_begin_dirty_log, gndli_emu_bp_add, gndli_emu_bp_remove, gndli_emu_get_mem_taint,
    gndli_emu_get_reg_taint, gndli_emu_linux_stdio_json, gndli_emu_load_elf, gndli_emu_restore,
    gndli_emu_restore_dirty, gndli_emu_set_code_hook, gndli_emu_set_mem_hook,
    gndli_emu_set_safe_mode_json, gndli_emu_set_sanitizers_json, gndli_emu_set_syscall_hook,
    gndli_emu_set_taint_mode, gndli_emu_set_userop_hook, gndli_emu_snapshot,
    gndli_emu_snapshot_free, gndli_emu_stop_dirty_log, gndli_emu_taint_mem, gndli_emu_taint_reg,
};
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, read_bytes_arg, read_required_cstr,
    validate_cstr_utf8, validate_out_ptr, write_out_bytes, write_out_string, write_out_u64,
    write_out_usize,
};
use crate::ptr_guard::{GndliHandle, HandleKind, HandleTable, INVALID_HANDLE};

/// Code hook invoked before each guest instruction (return `0` to continue, non-zero to stop).
pub type GndliCodeCallback =
    unsafe extern "C" fn(addr: u64, size: u32, user_data: *mut c_void) -> i32;

/// Memory hook invoked after each guest read (`is_write == 0`) or write (`is_write == 1`).
pub type GndliMemCallback =
    unsafe extern "C" fn(addr: u64, size: u32, is_write: i32, user_data: *mut c_void) -> i32;

/// Syscall hook invoked on `SYSCALL`/`INT`/`SVC`/`ECALL`.
///
/// Return `0` (handled, advance PC), `1` (delegate to Linux-user env), `2` (exit with
/// `*out_exit_code`), or a negative value (stop with hook-abort).
pub type GndliSyscallCallback = unsafe extern "C" fn(
    addr: u64,
    kind: u32,
    vector: u64,
    out_exit_code: *mut i32,
    user_data: *mut c_void,
) -> i32;

/// `CALLOTHER` user-op hook invoked on SLEIGH user-ops.
///
/// Return `0` (handled, write `*out_val` if `out_size > 0`), `1` (delegate to default handler),
/// or any other non-zero value (abort with `HostTrap`).
pub type GndliUserOpCallback = unsafe extern "C" fn(
    addr: u64,
    name: *const c_char,
    args: *const u64,
    nargs: usize,
    out_size: u8,
    out_val: *mut u64,
    user_data: *mut c_void,
) -> i32;

use crate::emu_hooks::{
    HookKind, HookState, acquire_code, acquire_mem, acquire_syscall, detach_for_free,
    get_or_insert_state, hook_presence,
};
pub(crate) use crate::emu_hooks::{HookSlot, HookUpdate};

pub(crate) struct CUserOpInvoker {
    pub(crate) cb: GndliUserOpCallback,
    pub(crate) user_data: usize,
}

// SAFETY: `CUserOpInvoker` holds only a function pointer and opaque `user_data` integer;
// callers guarantee validity for the lifetime of the registration, and `FfiEmulator` is
// guarded by a `Mutex` so callbacks are only invoked synchronously on the calling thread.
unsafe impl Send for CUserOpInvoker {}
// SAFETY: Same invariant as `Send` above; no unsynchronized mutation occurs on `self`.
unsafe impl Sync for CUserOpInvoker {}

impl RawUserOpInvoker for CUserOpInvoker {
    fn invoke(&self, addr: u64, name: &str, args: &[u64], out_size: u8) -> UserOpHookResult {
        let sanitized = if name.as_bytes().contains(&0) {
            name.replace('\0', "?")
        } else {
            name.to_owned()
        };
        let c_name = CString::new(sanitized).unwrap_or_default();
        let mut out_val: u64 = 0;
        let args_ptr = if args.is_empty() {
            std::ptr::null()
        } else {
            args.as_ptr()
        };
        let ud = std::ptr::with_exposed_provenance_mut::<c_void>(self.user_data);
        // SAFETY: Caller registered a valid C callback and `user_data`; `c_name`, `args_ptr`,
        // and `out_val` remain valid for the duration of this synchronous call.
        let rc = unsafe {
            (self.cb)(
                addr,
                c_name.as_ptr(),
                args_ptr,
                args.len(),
                out_size,
                &raw mut out_val,
                ud,
            )
        };
        UserOpHookResult { rc, value: out_val }
    }
}

static EMU_TABLE: Mutex<HandleTable<Arc<Mutex<FfiEmulator>>>> =
    Mutex::new(HandleTable::new(HandleKind::Emulator));

thread_local! {
    static ACTIVE_HANDLES: RefCell<BTreeSet<u64>> = const { RefCell::new(BTreeSet::new()) };
}

/// RAII guard preventing same-thread re-entrant deadlock on a locked handle mutex.
pub(crate) struct ReentryGuard {
    handle: u64,
}

impl ReentryGuard {
    /// Acquire a re-entrancy lease for `handle`, failing if already held on this thread.
    pub(crate) fn enter(handle: u64, label: &str) -> Result<Self, FfiError> {
        let entered = ACTIVE_HANDLES.try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut set) => Ok(set.insert(handle)),
            Err(_b) => Err(()),
        });
        match entered {
            Ok(Ok(true)) => Ok(Self { handle }),
            Ok(Ok(false)) => Err(FfiError::runtime_error(format!(
                "re-entrant call on locked {label} handle inside callback"
            ))),
            Ok(Err(())) => Err(FfiError::runtime_error(format!(
                "thread-local state unavailable while locking {label} handle"
            ))),
            Err(_access) => Err(FfiError::runtime_error(format!(
                "thread-local state unavailable while locking {label} handle"
            ))),
        }
    }
}

impl Drop for ReentryGuard {
    fn drop(&mut self) {
        let res = ACTIVE_HANDLES.try_with(|cell| {
            if let Ok(mut set) = cell.try_borrow_mut() {
                let removed = set.remove(&self.handle);
                debug_assert!(removed);
            }
        });
        if let Err(_tls) = res {
            // Thread-local storage is tearing down.
        }
    }
}

fn lookup_emu(handle: GndliHandle) -> Result<Arc<Mutex<FfiEmulator>>, FfiError> {
    let table = EMU_TABLE
        .lock()
        .map_err(|_p| FfiError::panic_error("global emulator table lock poisoned"))?;
    table.get(handle).cloned().map_err(map_handle_error)
}

pub(crate) fn with_emu<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut FfiEmulator) -> Result<R, FfiError>,
{
    let _reentry = ReentryGuard::enter(handle, "emulator")?;
    let arc = lookup_emu(handle)?;
    let mut guard = arc
        .lock()
        .map_err(|_p| FfiError::panic_error("emulator mutex poisoned; free and recreate"))?;
    f(&mut guard)
}

struct PreparedHookUpdate {
    emu: Arc<Mutex<FfiEmulator>>,
    hooks: Arc<HookState>,
    kind: HookKind,
    prev_gen: Option<u64>,
}

/// Update an emulator hook slot while `handle` remains live in `EMU_TABLE`, drain any in-flight
/// invocation of the replaced callback on *other* threads (without deadlocking on same-thread
/// self-removal), and then synchronize the emulator's cached hook flag.
///
/// Lock ordering (strictly ascending): `EMU_TABLE` -> `EMU_HOOKS` -> `Mutex<FfiEmulator>` ->
/// `HookState.inner`. No mutex is held while waiting on the drain `Condvar`.
pub(crate) fn set_hook_if_live(handle: GndliHandle, update: HookUpdate) -> Result<(), FfiError> {
    let _reentry = ReentryGuard::enter(handle, "emulator")?;
    let prepared = {
        let table = EMU_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global emulator table lock poisoned"))?;
        let emu = table.get(handle).cloned().map_err(map_handle_error)?;
        let hooks = get_or_insert_state(handle)?;
        let rep = hooks.replace(update)?;
        PreparedHookUpdate {
            emu,
            hooks,
            kind: rep.kind,
            prev_gen: rep.prev_gen,
        }
    };
    if let Some(max_gen) = prepared.prev_gen {
        prepared
            .hooks
            .wait_slot_drain(prepared.kind, max_gen, std::thread::current().id());
    }
    let mut guard = prepared
        .emu
        .lock()
        .map_err(|_p| FfiError::panic_error("emulator mutex poisoned; free and recreate"))?;
    let installed = prepared.hooks.is_installed(prepared.kind);
    match prepared.kind {
        HookKind::Code => guard.set_code_hook_installed(installed),
        HookKind::Mem => guard.set_mem_hook_enabled(installed),
        HookKind::Syscall => guard.set_syscall_hook_enabled(installed),
    }
    Ok(())
}

fn insert_emu(emu: FfiEmulator, out_handle: *mut u64) -> Result<(), FfiError> {
    let arc = Arc::new(Mutex::new(emu));
    let handle = {
        let mut table = EMU_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global emulator table lock poisoned"))?;
        table.insert(arc).map_err(map_handle_error)?
    };
    // SAFETY: Caller already validated `out_handle` is non-null, aligned, writable, non-overlapping.
    unsafe { write_out_u64(out_handle, handle) };
    Ok(())
}

/// Write a `u128` into validated `out_lo` and optional `out_hi`.
///
/// # Safety
/// `out_lo` must be validated; if `out_hi` is non-null it must also be validated and disjoint.
pub(crate) unsafe fn write_out_u128_pair(out_lo: *mut u64, out_hi: *mut u64, val: u128) {
    let lo = val as u64;
    let hi = (val >> 64) as u64;
    // SAFETY: `out_lo` is validated, aligned, writable, and non-overlapping.
    unsafe { write_out_u64(out_lo, lo) };
    if !out_hi.is_null() {
        // SAFETY: `out_hi` is validated, aligned, writable, and non-overlapping.
        unsafe { write_out_u64(out_hi, hi) };
    }
}

/// Parse an FFI `0`/`1` boolean flag.
pub(crate) fn parse_bool_flag(val: i32, name: &str) -> Result<bool, FfiError> {
    match val {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(FfiError::invalid_arg(format!(
            "invalid `{name}` value {other} (expected 0 or 1)"
        ))),
    }
}

/// Return the number of currently live RWX virtual memory mappings in this process (`0` expected).
///
/// # Safety
/// `out_count` must be non-null, aligned, and valid for writes of `usize`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_check_no_rwx(out_count: *mut usize) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_count, "out_count")?;
        let count = check_no_rwx().len();
        // SAFETY: `out_count` is validated and writable.
        unsafe { write_out_usize(out_count, count) };
        Ok(())
    })
}

/// Create a standalone emulator from a SLEIGH processor directory and language ID (or alias).
///
/// # Safety
/// `sleigh_dir` and `lang_id` must be valid NUL-terminated UTF-8 strings; `cache_dir` and `cspec`
/// may be NULL; `out_handle` must be non-null, aligned, writable, and non-overlapping.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_new(
    sleigh_dir: *const c_char,
    cache_dir: *const c_char,
    lang_id: *const c_char,
    cspec: *const c_char,
    out_handle: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: Caller guarantees valid NUL-terminated C strings if non-null.
        let (sd, sd_a, sd_l) = unsafe { read_required_cstr(sleigh_dir, "sleigh_dir") }?;
        // SAFETY: Caller guarantees valid NUL-terminated C string if non-null.
        let (lg, lg_a, lg_l) = unsafe { read_required_cstr(lang_id, "lang_id") }?;
        // SAFETY: Caller guarantees valid NUL-terminated C string if non-null.
        let cd_raw = unsafe { borrow_opt_raw_cstr(cache_dir) };
        // SAFETY: Caller guarantees valid NUL-terminated C string if non-null.
        let cs_raw = unsafe { borrow_opt_raw_cstr(cspec) };
        ensure_no_overlap(
            out_addr,
            size_of::<u64>(),
            "out_handle",
            sd_a,
            sd_l,
            "sleigh_dir",
        )?;
        ensure_no_overlap(
            out_addr,
            size_of::<u64>(),
            "out_handle",
            lg_a,
            lg_l,
            "lang_id",
        )?;
        if let Some((_c, a, l)) = cd_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", a, l, "cache_dir")?;
        }
        if let Some((_c, a, l)) = cs_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", a, l, "cspec")?;
        }
        // SAFETY: `out_handle` is validated and non-overlapping with all inputs.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        let cd = match cd_raw {
            Some((c, _a, _l)) => Some(validate_cstr_utf8(c, "cache_dir")?),
            None => None,
        };
        let cs = match cs_raw {
            Some((c, _a, _l)) => Some(validate_cstr_utf8(c, "cspec")?),
            None => None,
        };
        let isa = load_isa_cached(sd, cd, lg, cs)?;
        insert_emu(FfiEmulator::new(isa), out_handle)
    })
}

/// Create a standalone emulator from a precompiled `.gisa` byte blob.
///
/// # Safety
/// `data` must point to `len` readable bytes; `out_handle` must be aligned, writable, non-overlapping.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_new_gisa(
    data: *const u8,
    len: usize,
    out_handle: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: Caller guarantees `data[..len]` is valid for reads when `len > 0`.
        let bytes = unsafe { read_bytes_arg(data, len, "data") }?;
        ensure_no_overlap(
            out_addr,
            size_of::<u64>(),
            "out_handle",
            data.addr(),
            len,
            "data",
        )?;
        // SAFETY: `out_handle` is validated and non-overlapping.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        let isa = CompiledIsa::from_bytes(bytes)
            .map_err(|err| FfiError::parse_error(format!("invalid .gisa archive: {err}")))?;
        insert_emu(FfiEmulator::new(Arc::new(isa)), out_handle)
    })
}

struct RemovedEmu {
    emu: Arc<Mutex<FfiEmulator>>,
    hooks: Option<Arc<HookState>>,
}

/// Destroy an emulator handle and invalidate it, draining any in-flight hook callbacks on other
/// threads before returning.
///
/// Rejects re-entrant calls made from inside this emulator's own active hook callback with
/// `GNDLI_ERR_RUNTIME_ERROR` without invalidating the handle or deadlocking.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_free(handle: u64) -> i32 {
    ffi_try(|| {
        let _reentry = ReentryGuard::enter(handle, "emulator")?;
        let me = std::thread::current().id();
        let removed = {
            let mut table = EMU_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("global emulator table lock poisoned"))?;
            let _live = table.get(handle).map_err(map_handle_error)?;
            let hooks_arc = detach_for_free(handle, me)?;
            let emu = table.remove(handle).map_err(map_handle_error)?;
            RemovedEmu {
                emu,
                hooks: hooks_arc,
            }
        };
        if let Some(hooks_arc) = removed.hooks {
            hooks_arc.wait_all_drain();
        }
        // Drain any synchronous `CALLOTHER` user-op callback executing under the emulator mutex.
        let drain_emu = match removed.emu.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        drop(drain_emu);
        drop(removed.emu);
        Ok(())
    })
}

/// Map guest RAM `[addr, addr + size)` with permission bits (`GNDLI_PERM_*`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_mem_map(handle: u64, addr: u64, size: u64, perms: u32) -> i32 {
    ffi_try(|| {
        validate_mem_range(addr, size)?;
        with_emu(handle, |e| e.mem_map(addr, size, perms))
    })
}

/// Unmap guest RAM `[addr, addr + size)`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_mem_unmap(handle: u64, addr: u64, size: u64) -> i32 {
    ffi_try(|| {
        validate_mem_range(addr, size)?;
        with_emu(handle, |e| e.mem_unmap(addr, size))
    })
}

/// Change permissions of mapped guest RAM `[addr, addr + size)`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_mem_protect(handle: u64, addr: u64, size: u64, perms: u32) -> i32 {
    ffi_try(|| {
        validate_mem_range(addr, size)?;
        with_emu(handle, |e| e.mem_protect(addr, size, perms))
    })
}

/// Read `len` bytes from guest memory at `addr` into `out_buf`.
///
/// # Safety
/// `out_buf` must be non-null and valid for writes of `len` bytes (`len <= MAX_FFI_BYTES`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_mem_read(
    handle: u64,
    addr: u64,
    out_buf: *mut u8,
    len: usize,
) -> i32 {
    ffi_try(|| {
        if len > crate::MAX_FFI_BYTES {
            return Err(FfiError::too_large(format!(
                "`len` {len} exceeds maximum {} bytes",
                crate::MAX_FFI_BYTES
            )));
        }
        if out_buf.is_null() {
            return Err(FfiError::null_pointer("out_buf"));
        }
        let data = with_emu(handle, |e| e.mem_read(addr, len))?;
        // SAFETY: `out_buf` is non-null, `len <= MAX_FFI_BYTES`, caller guarantees writable bytes.
        let wrote = unsafe { write_out_bytes(out_buf, len, &data, "out_buf") }?;
        debug_assert_eq!(wrote, len);
        Ok(())
    })
}

/// Write `len` bytes from `data` into guest memory at `addr`.
///
/// # Safety
/// `data` must be non-null and valid for reads of `len` bytes (`len <= MAX_FFI_BYTES`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_mem_write(
    handle: u64,
    addr: u64,
    data: *const u8,
    len: usize,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `data[..len]` is readable when `len > 0`.
        let slice = unsafe { read_bytes_arg(data, len, "data") }?;
        with_emu(handle, |e| e.mem_write(addr, slice))
    })
}

/// Read a named register into `*out_lo` (and optional `*out_hi` for 128-bit registers).
///
/// # Safety
/// `name` must be a valid NUL-terminated UTF-8 string; `out_lo` (and `out_hi` if non-null) must
/// be aligned, writable, disjoint from each other, and disjoint from `name`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_reg_read(
    handle: u64,
    name: *const c_char,
    out_lo: *mut u64,
    out_hi: *mut u64,
) -> i32 {
    ffi_try(|| {
        let lo_addr = validate_out_ptr(out_lo, "out_lo")?;
        // SAFETY: Caller guarantees `name` is a valid C string if non-null.
        let (reg_name, n_addr, n_len) = unsafe { read_required_cstr(name, "name") }?;
        ensure_no_overlap(lo_addr, size_of::<u64>(), "out_lo", n_addr, n_len, "name")?;
        if !out_hi.is_null() {
            let hi_addr = validate_out_ptr(out_hi, "out_hi")?;
            ensure_no_overlap(hi_addr, size_of::<u64>(), "out_hi", n_addr, n_len, "name")?;
            ensure_no_overlap(
                hi_addr,
                size_of::<u64>(),
                "out_hi",
                lo_addr,
                size_of::<u64>(),
                "out_lo",
            )?;
        }
        let val = with_emu(handle, |e| e.reg_read(reg_name))?;
        // SAFETY: `out_lo` and optional `out_hi` are validated and disjoint.
        unsafe { write_out_u128_pair(out_lo, out_hi, val) };
        Ok(())
    })
}

/// Write a named register from `(lo, hi)` (little-endian 128-bit).
///
/// # Safety
/// `name` must be a valid NUL-terminated UTF-8 string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_reg_write(
    handle: u64,
    name: *const c_char,
    lo: u64,
    hi: u64,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `name` is a valid C string if non-null.
        let (reg_name, _a, _l) = unsafe { read_required_cstr(name, "name") }?;
        let val = u128::from(lo) | (u128::from(hi) << 64);
        with_emu(handle, |e| e.reg_write(reg_name, val))
    })
}

/// Read the current guest program counter into `*out_pc`.
///
/// # Safety
/// `out_pc` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_get_pc(handle: u64, out_pc: *mut u64) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_pc, "out_pc")?;
        let pc = with_emu(handle, |e| Ok(e.get_pc()))?;
        // SAFETY: `out_pc` is validated and writable.
        unsafe { write_out_u64(out_pc, pc) };
        Ok(())
    })
}

/// Set the guest program counter.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_set_pc(handle: u64, pc: u64) -> i32 {
    ffi_try(|| {
        with_emu(handle, |e| {
            e.set_pc(pc);
            Ok(())
        })
    })
}

/// Read the retired instruction count into `*out_icount`.
///
/// # Safety
/// `out_icount` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_icount(handle: u64, out_icount: *mut u64) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_icount, "out_icount")?;
        let ic = with_emu(handle, |e| Ok(e.icount()))?;
        // SAFETY: `out_icount` is validated and writable.
        unsafe { write_out_u64(out_icount, ic) };
        Ok(())
    })
}

/// Write the 32-byte BLAKE3 emulator state digest into `out_digest32`.
///
/// # Safety
/// `out_digest32` must be non-null and valid for writes of 32 bytes.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_state_digest(handle: u64, out_digest32: *mut u8) -> i32 {
    ffi_try(|| {
        if out_digest32.is_null() {
            return Err(FfiError::null_pointer("out_digest32"));
        }
        let digest = with_emu(handle, |e| Ok(e.state_digest()))?;
        // SAFETY: Caller guarantees 32 writable bytes at `out_digest32`.
        let wrote = unsafe { write_out_bytes(out_digest32, 32, &digest, "out_digest32") }?;
        debug_assert_eq!(wrote, 32);
        Ok(())
    })
}

/// Toggle `gndli-jit` acceleration (`enable`: `0` or `1`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_set_jit(handle: u64, enable: i32) -> i32 {
    ffi_try(|| {
        let flag = parse_bool_flag(enable, "enable")?;
        with_emu(handle, |e| e.set_jit(flag))
    })
}

struct PcIcount {
    pc: u64,
    icount: u64,
}

struct PcLen {
    pc: u64,
    len: u32,
}

/// Shared execution loop driving `gndli_emu_step` and `gndli_emu_run` with unlocked hook dispatch.
fn execute_emu_loop(handle: u64, max_insns: u64) -> Result<String, FfiError> {
    let (eff_max, timeout_ms) = with_emu(handle, |e| {
        Ok((e.step_budget_for(max_insns), e.timeout_ms()))
    })?;
    let mut remaining = eff_max;
    let deadline =
        timeout_ms.map(|ms| std::time::Instant::now() + std::time::Duration::from_millis(ms));
    let mut total_retired = 0u64;
    let mut last_tier = "tier0";
    let mut hook_rc: Option<i32> = None;
    let mut exit_str = "step limit".to_owned();
    let mut exit_code: Option<i32> = None;

    if remaining == 0 {
        let state = with_emu(handle, |e| {
            Ok(PcIcount {
                pc: e.get_pc(),
                icount: e.icount(),
            })
        })?;
        return encode_dto(&FfiEmuStepReport {
            exit: "step limit".to_owned(),
            exit_code,
            hook_rc,
            pc: state.pc,
            icount: state.icount,
            retired: 0,
            tier: last_tier,
        });
    }

    let mut skip_code_hook_once = false;
    while remaining > 0 {
        if let (Some(dl), Some(ms)) = (deadline, timeout_ms)
            && std::time::Instant::now() >= dl
        {
            exit_str = format!("host trap: timeout exceeded ({ms} ms)");
            break;
        }
        let run_code_hook = !skip_code_hook_once;
        skip_code_hook_once = false;
        if run_code_hook && let Some(lease) = acquire_code(handle) {
            let cur = with_emu(handle, |e| {
                let pc = e.get_pc();
                let len = e.decode_insn_len(pc);
                Ok(PcLen { pc, len })
            })?;
            let ud = std::ptr::with_exposed_provenance_mut::<c_void>(lease.slot.user_data);
            // SAFETY: Caller guarantees callback and `user_data` remain valid while `lease` holds
            // an active in-flight reference; concurrent clear/free blocks until `lease` drops.
            let rc = unsafe { (lease.slot.cb)(cur.pc, cur.len, ud) };
            drop(lease);
            if rc != 0 {
                hook_rc = Some(rc);
                exit_str = "hook_stop".to_owned();
                break;
            }
        }

        let rem_ms = match (deadline, timeout_ms) {
            (Some(dl), Some(ms)) => {
                let now = std::time::Instant::now();
                if now >= dl {
                    exit_str = format!("host trap: timeout exceeded ({ms} ms)");
                    break;
                }
                let left = dl.saturating_duration_since(now).as_millis();
                Some(u64::try_from(left).unwrap_or(u64::MAX).max(1))
            }
            _ => None,
        };

        // Re-read hooks after the code callback so dynamic hook additions/removals take effect
        // immediately without invoking stale function pointers.
        let hooks_now = hook_presence(handle);
        let chunk_budget = if hooks_now.has_code || hooks_now.has_mem {
            1
        } else {
            remaining
        };
        let chunk = with_emu(handle, |e| e.run_chunk(chunk_budget, rem_ms))?;
        last_tier = chunk.tier;
        total_retired = total_retired.saturating_add(chunk.retired);
        let consumed = if chunk.deferred_syscall.is_some() {
            0
        } else {
            chunk.retired.max(1)
        };
        remaining = remaining.saturating_sub(consumed);

        let mut mem_stopped = false;
        for ev in chunk.mem_events {
            let Some(lease) = acquire_mem(handle) else {
                break;
            };
            let ud = std::ptr::with_exposed_provenance_mut::<c_void>(lease.slot.user_data);
            // SAFETY: Caller guarantees callback and `user_data` remain valid while `lease` holds
            // an active in-flight reference; concurrent clear/free blocks until `lease` drops.
            let rc = unsafe { (lease.slot.cb)(ev.addr, ev.size, i32::from(ev.is_write), ud) };
            drop(lease);
            if rc != 0 {
                hook_rc = Some(rc);
                exit_str = "hook_stop".to_owned();
                mem_stopped = true;
                break;
            }
        }
        if mem_stopped {
            break;
        }

        if let Some(sc) = chunk.deferred_syscall {
            let Some(lease) = acquire_syscall(handle) else {
                with_emu(handle, |e| {
                    e.set_syscall_bypass_once();
                    Ok(())
                })?;
                skip_code_hook_once = true;
                continue;
            };
            let mut out_code: i32 = 0;
            let ud = std::ptr::with_exposed_provenance_mut::<c_void>(lease.slot.user_data);
            // SAFETY: Caller guarantees callback and `user_data` remain valid while `lease` holds
            // an active in-flight reference; concurrent clear/free blocks until `lease` drops.
            let rc =
                unsafe { (lease.slot.cb)(sc.addr, sc.kind_code, sc.vector, &raw mut out_code, ud) };
            drop(lease);
            if rc == 0 {
                with_emu(handle, |e| {
                    e.complete_handled_syscall(sc.addr);
                    Ok(())
                })?;
                total_retired = total_retired.saturating_add(1);
                remaining = remaining.saturating_sub(1);
                continue;
            }
            if rc == 1 {
                with_emu(handle, |e| {
                    e.set_syscall_bypass_once();
                    Ok(())
                })?;
                skip_code_hook_once = true;
                continue;
            }
            if rc == 2 {
                with_emu(handle, |e| {
                    e.record_exit_code(out_code);
                    Ok(())
                })?;
                exit_code = Some(out_code);
                exit_str = format!("syscall exit ({out_code})");
                break;
            }
            hook_rc = Some(rc);
            exit_str = "hook_stop".to_owned();
            break;
        }

        match chunk.exit {
            EmuExit::StepLimit => {
                let keep_going =
                    with_emu(handle, |e| Ok(e.has_code_hook() || e.needs_single_step()))?;
                if !keep_going {
                    exit_str = "step limit".to_owned();
                    break;
                }
            }
            EmuExit::SyscallExit(code) => {
                exit_code = Some(code);
                exit_str = format!("syscall exit ({code})");
                break;
            }
            other => {
                exit_str = format!("{other}");
                break;
            }
        }
    }

    let state = with_emu(handle, |e| {
        Ok(PcIcount {
            pc: e.get_pc(),
            icount: e.icount(),
        })
    })?;
    encode_dto(&FfiEmuStepReport {
        exit: exit_str,
        exit_code,
        hook_rc,
        pc: state.pc,
        icount: state.icount,
        retired: total_retired,
        tier: last_tier,
    })
}

/// Execute a single guest instruction and write a JSON summary to `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_step(handle: u64, out_json: *mut *mut c_char) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = execute_emu_loop(handle, 1)?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Execute up to `max_insns` guest instructions and write a JSON summary to `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_run(
    handle: u64,
    max_insns: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = execute_emu_loop(handle, max_insns)?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Return cumulative JIT statistics as JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_jit_stats_json(handle: u64, out_json: *mut *mut c_char) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_emu(handle, |e| e.jit_stats_json())?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}
