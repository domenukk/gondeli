// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exported C11 ABI entry points for multi-machine `WorldRuntime` handles (`gndli_world_*`).

use std::ffi::c_char;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use crate::MAX_FFI_BYTES;
use crate::api::map_handle_error;
use crate::emu_api::ReentryGuard;
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, read_bytes_arg, read_required_cstr,
    validate_cstr_utf8, validate_out_ptr, write_out_bytes, write_out_string, write_out_u32,
    write_out_u64, write_out_usize,
};
use crate::ptr_guard::{GndliHandle, HandleKind, HandleTable, INVALID_HANDLE, KIND_SHIFT};
use crate::world::{
    FfiWorld, TaggedWorldChipSnapshot, TaggedWorldClusterSnapshot, TaggedWorldMachineSnapshot,
    TaggedWorldSnapshot,
};

static WORLD_TABLE: Mutex<HandleTable<Arc<Mutex<FfiWorld>>>> =
    Mutex::new(HandleTable::new(HandleKind::World));

static WORLD_SNAP_TABLE: Mutex<HandleTable<Arc<TaggedWorldSnapshot>>> =
    Mutex::new(HandleTable::new(HandleKind::WorldSnapshot));

static WORLD_MACHINE_SNAP_TABLE: Mutex<HandleTable<Arc<TaggedWorldMachineSnapshot>>> =
    Mutex::new(HandleTable::new(HandleKind::WorldMachineSnapshot));

static WORLD_CLUSTER_SNAP_TABLE: Mutex<HandleTable<Arc<TaggedWorldClusterSnapshot>>> =
    Mutex::new(HandleTable::new(HandleKind::WorldClusterSnapshot));

static WORLD_CHIP_SNAP_TABLE: Mutex<HandleTable<Arc<TaggedWorldChipSnapshot>>> =
    Mutex::new(HandleTable::new(HandleKind::WorldChipSnapshot));

fn with_world<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut FfiWorld) -> Result<R, FfiError>,
{
    let _reentry = ReentryGuard::enter(handle, "world")?;
    let arc = {
        let tbl = WORLD_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global world table lock poisoned"))?;
        tbl.get(handle).cloned().map_err(map_handle_error)?
    };
    let mut guard = arc
        .lock()
        .map_err(|_p| FfiError::panic_error("world mutex poisoned; free and recreate"))?;
    f(&mut guard)
}

fn insert_world(world: FfiWorld, out_handle: *mut u64) -> Result<(), FfiError> {
    let arc = Arc::new(Mutex::new(world));
    let handle = {
        let mut tbl = WORLD_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global world table lock poisoned"))?;
        tbl.insert(arc).map_err(map_handle_error)?
    };
    // SAFETY: Caller validated `out_handle` is aligned, writable, and non-overlapping.
    unsafe { write_out_u64(out_handle, handle) };
    Ok(())
}

/// Validate a two-call probe/copy output buffer pair `(out_buf, buf_cap)` against `out_len`.
///
/// Returns `Ok(true)` when the caller requested probe mode (`out_buf.is_null() && buf_cap == 0`),
/// or `Ok(false)` when `out_buf` is non-null, within `MAX_FFI_BYTES`, non-wrapping, and disjoint
/// from `out_len`.
pub(crate) fn validate_probe_out_buf(
    out_buf: *mut u8,
    buf_cap: usize,
    out_len_addr: usize,
) -> Result<bool, FfiError> {
    if buf_cap > MAX_FFI_BYTES || buf_cap > isize::MAX as usize {
        return Err(FfiError::too_large(format!(
            "output buffer `out_buf` capacity {buf_cap} exceeds maximum {MAX_FFI_BYTES} bytes"
        )));
    }
    if out_buf.is_null() {
        if buf_cap == 0 {
            return Ok(true);
        }
        return Err(FfiError::null_pointer("out_buf"));
    }
    let buf_addr = out_buf.addr();
    if buf_addr.checked_add(buf_cap).is_none() {
        return Err(FfiError::invalid_arg(
            "output buffer `out_buf` wraps address space",
        ));
    }
    ensure_no_overlap(
        buf_addr,
        buf_cap,
        "out_buf",
        out_len_addr,
        size_of::<usize>(),
        "out_len",
    )?;
    Ok(false)
}

/// Create a new empty `WorldRuntime` (`quantum_ps == 0` uses the default `10 us` quantum).
///
/// # Safety
/// `out_handle` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_new(quantum_ps: u64, out_handle: *mut u64) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: `out_handle` is validated and writable.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        insert_world(FfiWorld::new(quantum_ps), out_handle)
    })
}

/// Create a `WorldRuntime` from a JSON or TOML `WorldSpec` string.
///
/// `sleigh_dir` may be NULL for empty/boardless specs; attempting an ISA lookup without it returns
/// an error. `cache_dir` is optional (`NULL` disables the `.gndli-isa` disk cache).
///
/// # Safety
/// `spec_str` must be a valid UTF-8 C string; `sleigh_dir` and `cache_dir` may be NULL or valid
/// UTF-8 C strings; `out_handle` must be aligned, writable, and disjoint from all input strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_from_spec_json(
    spec_str: *const c_char,
    sleigh_dir: *const c_char,
    cache_dir: *const c_char,
    out_handle: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: Caller guarantees `spec_str` is a valid C string if non-null.
        let spec_raw = unsafe { borrow_opt_raw_cstr(spec_str) };
        // SAFETY: Caller guarantees `sleigh_dir` is a valid C string if non-null.
        let sd_raw = unsafe { borrow_opt_raw_cstr(sleigh_dir) };
        // SAFETY: Caller guarantees `cache_dir` is a valid C string if non-null.
        let cd_raw = unsafe { borrow_opt_raw_cstr(cache_dir) };
        if let Some((_cs, a, l)) = spec_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", a, l, "spec_str")?;
        }
        if let Some((_cs, a, l)) = sd_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", a, l, "sleigh_dir")?;
        }
        if let Some((_cs, a, l)) = cd_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", a, l, "cache_dir")?;
        }
        // SAFETY: `out_handle` is validated and verified non-overlapping with all inputs.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        let (spec_cs, _sa, _sl) = spec_raw.ok_or_else(|| FfiError::null_pointer("spec_str"))?;
        let spec = validate_cstr_utf8(spec_cs, "spec_str")?;
        let sd = match sd_raw {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "sleigh_dir")?),
            None => None,
        };
        let cd = match cd_raw {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "cache_dir")?),
            None => None,
        };
        let world = FfiWorld::from_spec_json(spec, sd, cd)?;
        insert_world(world, out_handle)
    })
}

/// Destroy a world handle and invalidate it, synchronously draining any in-flight operation
/// holding the world mutex on another thread before returning.
///
/// Rejects same-thread re-entrant calls with `GNDLI_ERR_RUNTIME_ERROR` without invalidating the
/// handle or deadlocking.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_free(handle: u64) -> i32 {
    ffi_try(|| {
        let _reentry = ReentryGuard::enter(handle, "world")?;
        let removed = {
            let mut tbl = WORLD_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("global world table lock poisoned"))?;
            tbl.remove(handle).map_err(map_handle_error)?
        };
        let drain_world = match removed.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        drop(drain_world);
        drop(removed);
        Ok(())
    })
}

/// Return the serialized `WorldStatus` JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_status_json(handle: u64, out_json: *mut *mut c_char) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_world(handle, |w| w.status_json())?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Start (un-stop) world execution.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_start(handle: u64) -> i32 {
    ffi_try(|| {
        with_world(handle, |w| {
            w.start();
            Ok(())
        })
    })
}

/// Stop world execution.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_stop(handle: u64) -> i32 {
    ffi_try(|| {
        with_world(handle, |w| {
            w.stop();
            Ok(())
        })
    })
}

/// Write `1` if the world is stopped or `0` if running into `*out_stopped`.
///
/// # Safety
/// `out_stopped` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_is_stopped(handle: u64, out_stopped: *mut i32) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_stopped, "out_stopped")?;
        // SAFETY: `out_stopped` is validated, aligned for `i32`/`u32`, and writable.
        unsafe { write_out_u32(out_stopped.cast::<u32>(), 0) };
        let stopped = with_world(handle, |w| Ok(w.is_stopped()))?;
        // SAFETY: `out_stopped` is validated, aligned for `i32`/`u32`, and writable.
        unsafe { write_out_u32(out_stopped.cast::<u32>(), u32::from(stopped)) };
        Ok(())
    })
}

/// Reset the entire world (clock, machines, user nodes, switches, IPC channels, and UART buffers).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_reset(handle: u64) -> i32 {
    ffi_try(|| with_world(handle, FfiWorld::reset))
}

/// Run the world for up to `max_quanta` quanta and return JSON summary in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_run_quanta(
    handle: u64,
    max_quanta: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_world(handle, |w| w.run_quanta(max_quanta))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Step backward by `count` quanta in `handle`'s deterministic TTD timeline and return JSON.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_reverse_quantum_json(
    handle: u64,
    count: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_world(handle, |w| w.reverse_quantum_json(count))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Step the entire world by `quanta` quanta (even when stopped, preserving the stopped state).
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_step_world(
    handle: u64,
    quanta: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_world(handle, |w| w.step_world(quanta))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Step a single named machine in isolation by `quanta` quanta and return JSON in `*out_json`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string; `out_json` must be aligned, writable, and disjoint
/// from `machine`. Free `*out_json` with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_step_machine(
    handle: u64,
    machine: *const c_char,
    quanta: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let m_raw = unsafe { borrow_opt_raw_cstr(machine) };
        if let Some((_cs, a, l)) = m_raw {
            ensure_no_overlap(
                out_addr,
                size_of::<*mut c_char>(),
                "out_json",
                a,
                l,
                "machine",
            )?;
        }
        // SAFETY: `out_json` is validated and non-overlapping.
        unsafe { clear_out_string(out_json) };
        let (m_cs, _a, _l) = m_raw.ok_or_else(|| FfiError::null_pointer("machine"))?;
        let m_name = validate_cstr_utf8(m_cs, "machine")?;
        let text = with_world(handle, |w| w.step_machine(m_name, quanta))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Step a single chip on `machine` in isolation by up to `insns` instructions and return JSON.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string; `out_json` must be aligned, writable, and disjoint
/// from `machine`. Free `*out_json` with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_step_chip(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
    insns: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let m_raw = unsafe { borrow_opt_raw_cstr(machine) };
        if let Some((_cs, a, l)) = m_raw {
            ensure_no_overlap(
                out_addr,
                size_of::<*mut c_char>(),
                "out_json",
                a,
                l,
                "machine",
            )?;
        }
        // SAFETY: `out_json` is validated and non-overlapping.
        unsafe { clear_out_string(out_json) };
        let (m_cs, _a, _l) = m_raw.ok_or_else(|| FfiError::null_pointer("machine"))?;
        let m_name = validate_cstr_utf8(m_cs, "machine")?;
        let text = with_world(handle, |w| w.step_chip(m_name, chip_id, insns))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Pause a named machine within the world.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_pause_machine(handle: u64, machine: *const c_char) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _a, _l) = unsafe { read_required_cstr(machine, "machine") }?;
        with_world(handle, |w| w.pause_machine(m_name))
    })
}

/// Resume a named machine within the world.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_resume_machine(handle: u64, machine: *const c_char) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _a, _l) = unsafe { read_required_cstr(machine, "machine") }?;
        with_world(handle, |w| w.resume_machine(m_name))
    })
}

/// Pause a named cluster on `machine`.
///
/// # Safety
/// `machine` and `cluster` must be valid UTF-8 C strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_pause_cluster(
    handle: u64,
    machine: *const c_char,
    cluster: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _ma, _ml) = unsafe { read_required_cstr(machine, "machine") }?;
        // SAFETY: Caller guarantees `cluster` is a valid C string if non-null.
        let (c_name, _ca, _cl) = unsafe { read_required_cstr(cluster, "cluster") }?;
        with_world(handle, |w| w.pause_cluster(m_name, c_name))
    })
}

/// Resume a named cluster on `machine`.
///
/// # Safety
/// `machine` and `cluster` must be valid UTF-8 C strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_resume_cluster(
    handle: u64,
    machine: *const c_char,
    cluster: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _ma, _ml) = unsafe { read_required_cstr(machine, "machine") }?;
        // SAFETY: Caller guarantees `cluster` is a valid C string if non-null.
        let (c_name, _ca, _cl) = unsafe { read_required_cstr(cluster, "cluster") }?;
        with_world(handle, |w| w.resume_cluster(m_name, c_name))
    })
}

/// Pause a single chip on `machine`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_pause_chip(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _a, _l) = unsafe { read_required_cstr(machine, "machine") }?;
        with_world(handle, |w| w.pause_chip(m_name, chip_id))
    })
}

/// Resume a single chip on `machine`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_resume_chip(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _a, _l) = unsafe { read_required_cstr(machine, "machine") }?;
        with_world(handle, |w| w.resume_chip(m_name, chip_id))
    })
}

/// Update the `NetLinkProfile` of `(switch_name, port)` from JSON.
///
/// # Safety
/// `switch_name` and `profile_json` must be valid UTF-8 C strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_set_link_profile_json(
    handle: u64,
    switch_name: *const c_char,
    port: u32,
    profile_json: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `switch_name` is a valid C string if non-null.
        let (sw, _sa, _sl) = unsafe { read_required_cstr(switch_name, "switch_name") }?;
        // SAFETY: Caller guarantees `profile_json` is a valid C string if non-null.
        let (prof, _pa, _pl) = unsafe { read_required_cstr(profile_json, "profile_json") }?;
        with_world(handle, |w| w.set_link_profile_json(sw, port, prof))
    })
}

/// Push `data[0..len]` into the UART RX queue of `(machine, chip_id)`.
///
/// If `out_written` is non-null, writes the number of accepted bytes to `*out_written`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string; `data` must be non-null and valid for reads of `len`
/// bytes; `out_written` may be NULL or aligned, writable, and disjoint from `machine` and `data`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_serial_write(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
    data: *const u8,
    len: usize,
    out_written: *mut usize,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, m_addr, m_len) = unsafe { read_required_cstr(machine, "machine") }?;
        // SAFETY: Caller guarantees `data[..len]` is readable when `len > 0`.
        let slice = unsafe { read_bytes_arg(data, len, "data") }?;
        if !out_written.is_null() {
            let ow_addr = validate_out_ptr(out_written, "out_written")?;
            ensure_no_overlap(
                ow_addr,
                size_of::<usize>(),
                "out_written",
                m_addr,
                m_len,
                "machine",
            )?;
            ensure_no_overlap(
                ow_addr,
                size_of::<usize>(),
                "out_written",
                data.addr(),
                len,
                "data",
            )?;
            // SAFETY: `out_written` is validated and non-overlapping.
            unsafe { write_out_usize(out_written, 0) };
        }
        let written = with_world(handle, |w| w.serial_write(m_name, chip_id, slice))?;
        if !out_written.is_null() {
            // SAFETY: `out_written` is validated and writable.
            unsafe { write_out_usize(out_written, written) };
        }
        Ok(())
    })
}

/// Probe or drain buffered UART TX bytes for `(machine, chip_id)` without losing unread bytes.
///
/// Pass `out_buf == NULL` and `buf_cap == 0` to probe the currently queued byte count into
/// `*out_len`. Otherwise pops up to `buf_cap` bytes into `out_buf` and writes the copied count to
/// `*out_len` (remaining bytes stay queued, capped at `4 MiB` per endpoint).
///
/// # Safety
/// `machine` must be a valid UTF-8 C string; `out_len` must be non-null, aligned, and writable;
/// if `out_buf` is non-null, it must be valid for writes of `buf_cap` bytes and disjoint from
/// `machine` and `out_len`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_serial_drain(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_try(|| {
        let len_addr = validate_out_ptr(out_len, "out_len")?;
        let is_probe = validate_probe_out_buf(out_buf, buf_cap, len_addr)?;
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let m_raw = unsafe { borrow_opt_raw_cstr(machine) };
        if let Some((_cs, m_addr, m_len)) = m_raw {
            ensure_no_overlap(
                len_addr,
                size_of::<usize>(),
                "out_len",
                m_addr,
                m_len,
                "machine",
            )?;
            if !is_probe {
                ensure_no_overlap(out_buf.addr(), buf_cap, "out_buf", m_addr, m_len, "machine")?;
            }
        }
        // SAFETY: `out_len` is validated and non-overlapping.
        unsafe { write_out_usize(out_len, 0) };
        let (m_cs, _a, _l) = m_raw.ok_or_else(|| FfiError::null_pointer("machine"))?;
        let m_name = validate_cstr_utf8(m_cs, "machine")?;
        if is_probe {
            let queued = with_world(handle, |w| w.serial_probe(m_name, chip_id))?;
            // SAFETY: `out_len` is validated and writable.
            unsafe { write_out_usize(out_len, queued) };
            return Ok(());
        }
        let chunk = with_world(handle, |w| w.serial_drain(m_name, chip_id, buf_cap))?;
        // SAFETY: `out_buf` is non-null, non-overlapping, and caller guarantees `buf_cap` bytes.
        let copied = unsafe { write_out_bytes(out_buf, buf_cap, &chunk, "out_buf") }?;
        // SAFETY: `out_len` is validated and writable.
        unsafe { write_out_usize(out_len, copied) };
        Ok(())
    })
}

/// Capture an atomic full-world snapshot and write its handle to `*out_snap`.
///
/// # Safety
/// `out_snap` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_snapshot(handle: u64, out_snap: *mut u64) -> i32 {
    ffi_try(|| {
        let _addr = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let snap = with_world(handle, FfiWorld::snapshot)?;
        let sh = {
            let mut tbl = WORLD_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world snapshot table lock poisoned"))?;
            tbl.insert(Arc::new(snap)).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Restore `handle` from full-world snapshot handle `snap`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_restore(handle: u64, snap: u64) -> i32 {
    ffi_try(|| {
        let snap_arc = {
            let tbl = WORLD_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world snapshot table lock poisoned"))?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        with_world(handle, |w| w.restore(&snap_arc))
    })
}

/// Free a full-world snapshot handle.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_snapshot_free(snap: u64) -> i32 {
    ffi_try(|| {
        let removed = {
            let mut tbl = WORLD_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world snapshot table lock poisoned"))?;
            tbl.remove(snap).map_err(map_handle_error)?
        };
        drop(removed);
        Ok(())
    })
}

/// Serialize full-world snapshot `snap` using the two-call buffer-probe pattern.
///
/// Always writes the required encoded byte length to `*out_len`. Pass `out_buf == NULL` and
/// `buf_cap == 0` to probe the length without copying. If `buf_cap < *out_len`, returns
/// `GNDLI_ERR_INVALID_ARG` while preserving `*out_len`.
///
/// # Safety
/// `out_len` must be non-null, aligned, and writable; if `out_buf` is non-null, it must be valid
/// for writes of `buf_cap` bytes and disjoint from `out_len`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_snapshot_to_bytes(
    snap: u64,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_try(|| {
        let len_addr = validate_out_ptr(out_len, "out_len")?;
        let is_probe = validate_probe_out_buf(out_buf, buf_cap, len_addr)?;
        // SAFETY: `out_len` is validated and non-overlapping.
        unsafe { write_out_usize(out_len, 0) };
        let snap_arc = {
            let tbl = WORLD_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world snapshot table lock poisoned"))?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        let bytes = snap_arc.to_bytes()?;
        if bytes.len() > MAX_FFI_BYTES {
            return Err(FfiError::too_large(format!(
                "serialized world snapshot size {} exceeds MAX_FFI_BYTES ({MAX_FFI_BYTES})",
                bytes.len()
            )));
        }
        // SAFETY: `out_len` is validated and writable.
        unsafe { write_out_usize(out_len, bytes.len()) };
        if is_probe {
            return Ok(());
        }
        if buf_cap < bytes.len() {
            return Err(FfiError::invalid_arg(format!(
                "output buffer capacity {buf_cap} is smaller than snapshot size {} bytes",
                bytes.len()
            )));
        }
        // SAFETY: `out_buf` is non-null, non-overlapping, and `buf_cap >= bytes.len()`.
        let wrote = unsafe { write_out_bytes(out_buf, buf_cap, &bytes, "out_buf") }?;
        debug_assert_eq!(wrote, bytes.len());
        Ok(())
    })
}

/// Deserialize a portable full-world snapshot from `data[0..len]` into `*out_snap`.
///
/// # Safety
/// `data` must be non-null and valid for reads of `len` bytes; `out_snap` must be aligned,
/// writable, and disjoint from `data`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_snapshot_from_bytes(
    data: *const u8,
    len: usize,
    out_snap: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: Caller guarantees `data[..len]` is readable when `len > 0`.
        let slice = unsafe { read_bytes_arg(data, len, "data") }?;
        ensure_no_overlap(
            out_addr,
            size_of::<u64>(),
            "out_snap",
            data.addr(),
            len,
            "data",
        )?;
        // SAFETY: `out_snap` is validated and non-overlapping.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let snap = TaggedWorldSnapshot::from_bytes(slice)?;
        let sh = {
            let mut tbl = WORLD_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world snapshot table lock poisoned"))?;
            tbl.insert(Arc::new(snap)).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Capture a snapshot of `machine` bound to `handle` and write its handle to `*out_snap`.
///
/// Release with `gndli_world_sub_snapshot_free`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string; `out_snap` must be aligned, writable, and disjoint
/// from `machine`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_snapshot_machine(
    handle: u64,
    machine: *const c_char,
    out_snap: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let m_raw = unsafe { borrow_opt_raw_cstr(machine) };
        if let Some((_cs, a, l)) = m_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_snap", a, l, "machine")?;
        }
        // SAFETY: `out_snap` is validated and non-overlapping.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let (m_cs, _a, _l) = m_raw.ok_or_else(|| FfiError::null_pointer("machine"))?;
        let m_name = validate_cstr_utf8(m_cs, "machine")?;
        let snap = with_world(handle, |w| w.snapshot_machine(m_name))?;
        let sh = {
            let mut tbl = WORLD_MACHINE_SNAP_TABLE.lock().map_err(|_p| {
                FfiError::panic_error("world machine snapshot table lock poisoned")
            })?;
            tbl.insert(Arc::new(snap)).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Restore `machine` in `handle` from a world machine sub-snapshot handle `snap`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_restore_machine(
    handle: u64,
    machine: *const c_char,
    snap: u64,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _a, _l) = unsafe { read_required_cstr(machine, "machine") }?;
        let snap_arc = {
            let tbl = WORLD_MACHINE_SNAP_TABLE.lock().map_err(|_p| {
                FfiError::panic_error("world machine snapshot table lock poisoned")
            })?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        with_world(handle, |w| w.restore_machine(m_name, &snap_arc))
    })
}

/// Capture a snapshot of `cluster` on `machine` bound to `handle` and write it to `*out_snap`.
///
/// Release with `gndli_world_sub_snapshot_free`.
///
/// # Safety
/// `machine` and `cluster` must be valid UTF-8 C strings; `out_snap` must be aligned, writable,
/// and disjoint from both strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_snapshot_cluster(
    handle: u64,
    machine: *const c_char,
    cluster: *const c_char,
    out_snap: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let m_raw = unsafe { borrow_opt_raw_cstr(machine) };
        // SAFETY: Caller guarantees `cluster` is a valid C string if non-null.
        let c_raw = unsafe { borrow_opt_raw_cstr(cluster) };
        if let Some((_cs, a, l)) = m_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_snap", a, l, "machine")?;
        }
        if let Some((_cs, a, l)) = c_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_snap", a, l, "cluster")?;
        }
        // SAFETY: `out_snap` is validated and non-overlapping.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let (m_cs, _ma, _ml) = m_raw.ok_or_else(|| FfiError::null_pointer("machine"))?;
        let (c_cs, _ca, _cl) = c_raw.ok_or_else(|| FfiError::null_pointer("cluster"))?;
        let m_name = validate_cstr_utf8(m_cs, "machine")?;
        let c_name = validate_cstr_utf8(c_cs, "cluster")?;
        let snap = with_world(handle, |w| w.snapshot_cluster(m_name, c_name))?;
        let sh = {
            let mut tbl = WORLD_CLUSTER_SNAP_TABLE.lock().map_err(|_p| {
                FfiError::panic_error("world cluster snapshot table lock poisoned")
            })?;
            tbl.insert(Arc::new(snap)).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Restore `cluster` on `machine` in `handle` from a world cluster sub-snapshot handle `snap`.
///
/// # Safety
/// `machine` and `cluster` must be valid UTF-8 C strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_restore_cluster(
    handle: u64,
    machine: *const c_char,
    cluster: *const c_char,
    snap: u64,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _ma, _ml) = unsafe { read_required_cstr(machine, "machine") }?;
        // SAFETY: Caller guarantees `cluster` is a valid C string if non-null.
        let (c_name, _ca, _cl) = unsafe { read_required_cstr(cluster, "cluster") }?;
        let snap_arc = {
            let tbl = WORLD_CLUSTER_SNAP_TABLE.lock().map_err(|_p| {
                FfiError::panic_error("world cluster snapshot table lock poisoned")
            })?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        with_world(handle, |w| w.restore_cluster(m_name, c_name, &snap_arc))
    })
}

/// Capture a snapshot of `chip_id` on `machine` bound to `handle` and write it to `*out_snap`.
///
/// Release with `gndli_world_sub_snapshot_free`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string; `out_snap` must be aligned, writable, and disjoint
/// from `machine`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_snapshot_chip(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
    out_snap: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let m_raw = unsafe { borrow_opt_raw_cstr(machine) };
        if let Some((_cs, a, l)) = m_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_snap", a, l, "machine")?;
        }
        // SAFETY: `out_snap` is validated and non-overlapping.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let (m_cs, _a, _l) = m_raw.ok_or_else(|| FfiError::null_pointer("machine"))?;
        let m_name = validate_cstr_utf8(m_cs, "machine")?;
        let snap = with_world(handle, |w| w.snapshot_chip(m_name, chip_id))?;
        let sh = {
            let mut tbl = WORLD_CHIP_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world chip snapshot table lock poisoned"))?;
            tbl.insert(Arc::new(snap)).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Restore `chip_id` on `machine` in `handle` from a world chip sub-snapshot handle `snap`.
///
/// # Safety
/// `machine` must be a valid UTF-8 C string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_world_restore_chip(
    handle: u64,
    machine: *const c_char,
    chip_id: u32,
    snap: u64,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `machine` is a valid C string if non-null.
        let (m_name, _a, _l) = unsafe { read_required_cstr(machine, "machine") }?;
        let snap_arc = {
            let tbl = WORLD_CHIP_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("world chip snapshot table lock poisoned"))?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        with_world(handle, |w| w.restore_chip(m_name, chip_id, &snap_arc))
    })
}

/// Free a world sub-snapshot handle (`WorldMachineSnapshot`, `WorldClusterSnapshot`, or
/// `WorldChipSnapshot`), dispatching on the handle's embedded kind tag.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_world_sub_snapshot_free(snap: u64) -> i32 {
    ffi_try(|| {
        if snap == INVALID_HANDLE {
            return Err(FfiError::invalid_handle("invalid handle (0)"));
        }
        let tag = ((snap >> KIND_SHIFT) & 0x0f) as u8;
        match HandleKind::from_bits(tag) {
            HandleKind::WorldMachineSnapshot => {
                let removed = {
                    let mut tbl = WORLD_MACHINE_SNAP_TABLE.lock().map_err(|_p| {
                        FfiError::panic_error("world machine snapshot table lock poisoned")
                    })?;
                    tbl.remove(snap).map_err(map_handle_error)?
                };
                drop(removed);
                Ok(())
            }
            HandleKind::WorldClusterSnapshot => {
                let removed = {
                    let mut tbl = WORLD_CLUSTER_SNAP_TABLE.lock().map_err(|_p| {
                        FfiError::panic_error("world cluster snapshot table lock poisoned")
                    })?;
                    tbl.remove(snap).map_err(map_handle_error)?
                };
                drop(removed);
                Ok(())
            }
            HandleKind::WorldChipSnapshot => {
                let removed = {
                    let mut tbl = WORLD_CHIP_SNAP_TABLE.lock().map_err(|_p| {
                        FfiError::panic_error("world chip snapshot table lock poisoned")
                    })?;
                    tbl.remove(snap).map_err(map_handle_error)?
                };
                drop(removed);
                Ok(())
            }
            _ => Err(FfiError::invalid_handle(format!(
                "handle tag {tag} is not a world sub-snapshot"
            ))),
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::error::GndliStatus;

    #[test]
    fn world_free_drains_inflight_mutex_and_rejects_reentry() {
        let mut handle = 0u64;
        // SAFETY: `handle` is aligned and writable.
        let rc = unsafe { gndli_world_new(1000, &mut handle) };
        assert_eq!(rc, GndliStatus::Ok.as_i32());

        // Same-thread re-entry must fail with RuntimeError without removing the handle.
        {
            let _guard = ReentryGuard::enter(handle, "world").expect("enter reentry");
            assert_eq!(gndli_world_free(handle), GndliStatus::RuntimeError.as_i32());
            assert_eq!(
                gndli_world_start(handle),
                GndliStatus::RuntimeError.as_i32()
            );
        }

        // Hold the underlying world mutex across threads and verify `gndli_world_free` removes the
        // handle immediately (new callers get InvalidHandle) yet blocks until the holder releases.
        let arc = {
            let tbl = WORLD_TABLE.lock().expect("table lock");
            tbl.get(handle).cloned().expect("world present")
        };
        let held_guard = arc.lock().expect("world lock");
        let free_entered = Arc::new(Barrier::new(2));
        let free_entered_c = Arc::clone(&free_entered);
        let free_done = Arc::new(AtomicBool::new(false));
        let free_done_c = Arc::clone(&free_done);
        let freer = std::thread::spawn(move || {
            let _w = free_entered_c.wait();
            let rc = gndli_world_free(handle);
            free_done_c.store(true, Ordering::Release);
            rc
        });
        let _w = free_entered.wait();

        // Poll from this thread (cannot use `gndli_world_start` since table lookup returns
        // InvalidHandle immediately once `freer` runs `tbl.remove`, and `ReentryGuard` is not held).
        let mut removed_seen = false;
        for _attempt in 0..200 {
            let present = WORLD_TABLE.lock().expect("table lock").get(handle).is_ok();
            if !present {
                removed_seen = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(removed_seen, "freer should remove handle under table lock");
        std::thread::sleep(Duration::from_millis(25));
        assert!(
            !free_done.load(Ordering::Acquire),
            "gndli_world_free must wait while mutex is held"
        );
        assert_eq!(
            gndli_world_start(handle),
            GndliStatus::InvalidHandle.as_i32()
        );

        drop(held_guard);
        assert_eq!(freer.join().expect("join freer"), GndliStatus::Ok.as_i32());
        assert_eq!(
            gndli_world_free(handle),
            GndliStatus::InvalidHandle.as_i32()
        );
    }

    #[test]
    fn world_free_recovers_poisoned_mutex() {
        let mut handle = 0u64;
        // SAFETY: `handle` is aligned and writable.
        let rc = unsafe { gndli_world_new(1000, &mut handle) };
        assert_eq!(rc, GndliStatus::Ok.as_i32());
        let arc = {
            let tbl = WORLD_TABLE.lock().expect("table lock");
            tbl.get(handle).cloned().expect("world present")
        };
        let poisoner = std::thread::spawn(move || {
            let _guard = arc.lock().expect("world lock");
            panic!("intentional poison test");
        });
        assert!(poisoner.join().is_err());

        // Normal calls report Panic, while `gndli_world_free` drains via `into_inner` and succeeds.
        assert_eq!(gndli_world_start(handle), GndliStatus::Panic.as_i32());
        assert_eq!(gndli_world_free(handle), GndliStatus::Ok.as_i32());
    }
}
