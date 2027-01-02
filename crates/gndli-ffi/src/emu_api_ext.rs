// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended `gndli_emu_*` C11 ABI entry points: breakpoints, ISA-tagged snapshots, dirty-page
//! logging, callback hooks, sanitizers/taint, and Linux-user ELF loading.

use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use crate::api::map_handle_error;
use crate::emu::{RawUserOpInvoker, TaggedEmuSnapshot};
use crate::emu_api::{
    CUserOpInvoker, GndliCodeCallback, GndliMemCallback, GndliSyscallCallback, GndliUserOpCallback,
    HookSlot, HookUpdate, parse_bool_flag, set_hook_if_live, with_emu,
};
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, ranges_overlap, read_bytes_arg,
    read_required_cstr, validate_cstr_utf8, validate_out_ptr, write_out_string, write_out_u32,
    write_out_u64, write_out_usize,
};
use crate::ptr_guard::{HandleKind, HandleTable, INVALID_HANDLE};

static EMU_SNAP_TABLE: Mutex<HandleTable<Arc<TaggedEmuSnapshot>>> =
    Mutex::new(HandleTable::new(HandleKind::EmuSnapshot));

/// Add a guest execution breakpoint at `addr`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_bp_add(handle: u64, addr: u64) -> i32 {
    ffi_try(|| {
        with_emu(handle, |e| {
            e.bp_add(addr);
            Ok(())
        })
    })
}

/// Remove a guest execution breakpoint at `addr`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_bp_remove(handle: u64, addr: u64) -> i32 {
    ffi_try(|| {
        with_emu(handle, |e| {
            let _removed = e.bp_remove(addr);
            Ok(())
        })
    })
}

/// Capture an ISA-tagged CoW snapshot of `handle` and write its snapshot handle to `*out_snap`.
///
/// # Safety
/// `out_snap` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_snapshot(handle: u64, out_snap: *mut u64) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let snap = with_emu(handle, |e| Ok(Arc::new(e.snapshot())))?;
        let sh = {
            let mut tbl = EMU_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("emu snapshot table lock poisoned"))?;
            tbl.insert(snap).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Free an emulator snapshot handle.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_snapshot_free(snap: u64) -> i32 {
    ffi_try(|| {
        let removed = {
            let mut tbl = EMU_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("emu snapshot table lock poisoned"))?;
            tbl.remove(snap).map_err(map_handle_error)?
        };
        drop(removed);
        Ok(())
    })
}

/// Restore `handle` from emulator snapshot handle `snap` (rejects cross-ISA snapshots).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_restore(handle: u64, snap: u64) -> i32 {
    ffi_try(|| {
        let snap_arc = {
            let tbl = EMU_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("emu snapshot table lock poisoned"))?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        with_emu(handle, |e| e.restore(&snap_arc))
    })
}

/// Begin dirty-page logging (and capture the CPU/shadow-stack baseline) for fast restores.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_begin_dirty_log(handle: u64) -> i32 {
    ffi_try(|| {
        with_emu(handle, |e| {
            e.begin_dirty_log();
            Ok(())
        })
    })
}

/// Stop dirty-page logging without restoring.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_stop_dirty_log(handle: u64) -> i32 {
    ffi_try(|| {
        with_emu(handle, |e| {
            e.stop_dirty_log();
            Ok(())
        })
    })
}

/// Restore only pages dirtied since `gndli_emu_begin_dirty_log` (plus CPU/shadow-stack baseline).
///
/// # Safety
/// If `out_pages` is non-null, it must be aligned and writable for `usize`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_restore_dirty(
    handle: u64,
    keep_active: i32,
    out_pages: *mut usize,
) -> i32 {
    ffi_try(|| {
        let keep = parse_bool_flag(keep_active, "keep_active")?;
        if !out_pages.is_null() {
            let _addr = validate_out_ptr(out_pages, "out_pages")?;
        }
        let pages = with_emu(handle, |e| e.restore_dirty(keep))?;
        if !out_pages.is_null() {
            // SAFETY: `out_pages` is validated and writable.
            unsafe { write_out_usize(out_pages, pages) };
        }
        Ok(())
    })
}

/// Install or clear (`cb == NULL`) the per-instruction code hook on `handle`.
///
/// # Safety
/// When non-null, `cb` and `user_data` must remain valid until cleared or `handle` is freed.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_set_code_hook(
    handle: u64,
    cb: Option<GndliCodeCallback>,
    user_data: *mut c_void,
) -> i32 {
    ffi_try(|| {
        let slot = cb.map(|f| HookSlot {
            cb: f,
            user_data: user_data.expose_provenance(),
        });
        set_hook_if_live(handle, HookUpdate::Code(slot))
    })
}

/// Install or clear (`cb == NULL`) the per-memory-access hook on `handle`.
///
/// # Safety
/// When non-null, `cb` and `user_data` must remain valid until cleared or `handle` is freed.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_set_mem_hook(
    handle: u64,
    cb: Option<GndliMemCallback>,
    user_data: *mut c_void,
) -> i32 {
    ffi_try(|| {
        let slot = cb.map(|f| HookSlot {
            cb: f,
            user_data: user_data.expose_provenance(),
        });
        set_hook_if_live(handle, HookUpdate::Mem(slot))
    })
}

/// Install or clear (`cb == NULL`) the syscall hook on `handle`.
///
/// # Safety
/// When non-null, `cb` and `user_data` must remain valid until cleared or `handle` is freed.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_set_syscall_hook(
    handle: u64,
    cb: Option<GndliSyscallCallback>,
    user_data: *mut c_void,
) -> i32 {
    ffi_try(|| {
        let slot = cb.map(|f| HookSlot {
            cb: f,
            user_data: user_data.expose_provenance(),
        });
        set_hook_if_live(handle, HookUpdate::Syscall(slot))
    })
}

/// Install or clear (`cb == NULL`) the `CALLOTHER` user-op hook on `handle`.
///
/// # Safety
/// When non-null, `cb` and `user_data` must remain valid until cleared or `handle` is freed.
/// The callback must not call back into `handle` (re-entrant calls fail with `RuntimeError`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_set_userop_hook(
    handle: u64,
    cb: Option<GndliUserOpCallback>,
    user_data: *mut c_void,
) -> i32 {
    ffi_try(|| {
        let boxed: Option<Box<dyn RawUserOpInvoker>> = cb.map(|f| {
            Box::new(CUserOpInvoker {
                cb: f,
                user_data: user_data.expose_provenance(),
            }) as Box<dyn RawUserOpInvoker>
        });
        with_emu(handle, |e| e.set_userop_hook(boxed))
    })
}

/// Configure canonical Safe Mode, rootfs tarball, mock networking, resource limits, and Lua hooks.
///
/// # Safety
/// `opts_json` must be a valid NUL-terminated UTF-8 JSON object string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_set_safe_mode_json(
    handle: u64,
    opts_json: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `opts_json` is a valid C string if non-null.
        let (text, _a, _l) = unsafe { read_required_cstr(opts_json, "opts_json") }?;
        with_emu(handle, |e| e.set_safe_mode_json(text))
    })
}

/// Configure inline sanitizers (`msan_uninit`, `asan_heap`, `shadow_call_stack`, etc.) via JSON.
///
/// # Safety
/// `opts_json` must be a valid NUL-terminated UTF-8 JSON object string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_set_sanitizers_json(
    handle: u64,
    opts_json: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `opts_json` is a valid C string if non-null.
        let (text, _a, _l) = unsafe { read_required_cstr(opts_json, "opts_json") }?;
        with_emu(handle, |e| e.set_sanitizers_json(text))
    })
}

/// Set the shadow/taint propagation mode (`0=Off, 1=BitExact, 2=LabelU32, 3=ConcolicSymId`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_set_taint_mode(handle: u64, mode: u32) -> i32 {
    ffi_try(|| with_emu(handle, |e| e.set_taint_mode(mode)))
}

/// Apply taint `tag` to guest memory `[addr, addr + len)`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_emu_taint_mem(handle: u64, addr: u64, len: usize, tag: u32) -> i32 {
    ffi_try(|| {
        if len > crate::MAX_FFI_TAINT_BYTES || addr.checked_add(len as u64).is_none() {
            return Err(FfiError::too_large(format!(
                "`len` exceeds MAX_FFI_TAINT_BYTES ({}) or wraps",
                crate::MAX_FFI_TAINT_BYTES
            )));
        }
        with_emu(handle, |e| {
            e.taint_mem(addr, len, tag);
            Ok(())
        })
    })
}

/// Apply taint `tag` to named register `name`.
///
/// # Safety
/// `name` must be a valid NUL-terminated UTF-8 string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_taint_reg(handle: u64, name: *const c_char, tag: u32) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `name` is a valid C string if non-null.
        let (reg_name, _a, _l) = unsafe { read_required_cstr(name, "name") }?;
        with_emu(handle, |e| e.taint_reg(reg_name, tag))
    })
}

/// Read combined taint tag for guest memory `[addr, addr + len)` into `*out_tag`.
///
/// # Safety
/// `out_tag` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_get_mem_taint(
    handle: u64,
    addr: u64,
    len: usize,
    out_tag: *mut u32,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_tag, "out_tag")?;
        if len > crate::MAX_FFI_TAINT_BYTES || addr.checked_add(len as u64).is_none() {
            return Err(FfiError::too_large(format!(
                "`len` exceeds MAX_FFI_TAINT_BYTES ({}) or wraps",
                crate::MAX_FFI_TAINT_BYTES
            )));
        }
        let tag = with_emu(handle, |e| Ok(e.get_mem_taint(addr, len)))?;
        // SAFETY: `out_tag` is validated and writable.
        unsafe { write_out_u32(out_tag, tag) };
        Ok(())
    })
}

/// Read combined taint tag for named register `name` into `*out_tag`.
///
/// # Safety
/// `name` must be a valid C string; `out_tag` must be aligned, writable, and non-overlapping.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_get_reg_taint(
    handle: u64,
    name: *const c_char,
    out_tag: *mut u32,
) -> i32 {
    ffi_try(|| {
        let o_addr = validate_out_ptr(out_tag, "out_tag")?;
        // SAFETY: Caller guarantees `name` is a valid C string if non-null.
        let (reg_name, n_addr, n_len) = unsafe { read_required_cstr(name, "name") }?;
        ensure_no_overlap(o_addr, size_of::<u32>(), "out_tag", n_addr, n_len, "name")?;
        let tag = with_emu(handle, |e| e.get_reg_taint(reg_name))?;
        // SAFETY: `out_tag` is validated and non-overlapping.
        unsafe { write_out_u32(out_tag, tag) };
        Ok(())
    })
}

/// Load a static Linux ELF into `handle` and configure the Linux-user syscall environment.
///
/// # Safety
/// `data[..len]` must be readable; `opts_json` may be NULL; `out_json` must be aligned, writable,
/// and non-overlapping with `data` and `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_load_elf(
    handle: u64,
    data: *const u8,
    len: usize,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `opts_json` is a valid NUL-terminated C string if non-null.
        let raw_opts = unsafe { borrow_opt_raw_cstr(opts_json) };
        if let Some((_cs, a_addr, a_len)) = raw_opts {
            ensure_no_overlap(out_addr, out_size, "out_json", a_addr, a_len, "opts_json")?;
        }
        let data_overlaps = !data.is_null() && ranges_overlap(out_addr, out_size, data.addr(), len);
        // SAFETY: Caller guarantees `data[..len]` is readable when non-null and within cap.
        let bytes = match unsafe { read_bytes_arg(data, len, "data") } {
            Ok(b) => {
                if data_overlaps {
                    return Err(FfiError::invalid_arg(
                        "output pointer `out_json` overlaps input argument `data`",
                    ));
                }
                b
            }
            Err(err) => {
                if !data_overlaps {
                    // SAFETY: `out_json` is validated and does not overlap `data` or `opts_json`.
                    unsafe { clear_out_string(out_json) };
                }
                return Err(err);
            }
        };
        // SAFETY: `out_json` is validated and verified non-overlapping with `data` and `opts_json`.
        unsafe { clear_out_string(out_json) };
        let opts = match raw_opts {
            Some((cs, _addr, _len)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let text = with_emu(handle, |e| e.load_elf(bytes, opts))?;
        // SAFETY: `out_json` is validated and non-overlapping.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Return captured Linux-user `stdout`, `stderr`, and `exit_code` as JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_linux_stdio_json(
    handle: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_emu(handle, |e| e.linux_stdio_json())?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}
