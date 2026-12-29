// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exported C11 ABI entry points for multi-chip `Machine` / `Chip` / TTD (`gndli_machine_*`).

use std::any::Any;
use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use gndli_agent::gndli_sleigh::ExecutionFidelity;
use gndli_agent::gndli_system::{BusError, BusTxn, Peripheral};

use crate::api::{map_handle_error, prepare_out_and_opt_cstr};
use crate::emu::validate_mem_range;
use crate::emu_api::{ReentryGuard, parse_bool_flag, write_out_u128_pair};
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, ranges_overlap, read_bytes_arg,
    read_required_cstr, validate_cstr_utf8, validate_out_ptr, write_out_bytes, write_out_string,
    write_out_u64,
};
use crate::ptr_guard::{GndliHandle, HandleKind, HandleTable, INVALID_HANDLE};
use crate::sys::{
    FfiMachine, TaggedMachineSnapshot, TaggedMachineTtd, ttd_info_json, ttd_record, ttd_seek,
};

/// Callback backing a custom MMIO peripheral mapped on a machine chip.
///
/// `is_write == 0` for reads (callback stores value into `*value`), `1` for writes (callback reads
/// `*value`). Return `0` on success, or non-zero to signal `BusError::DeviceFault`.
pub type GndliMmioCallback = unsafe extern "C" fn(
    offset: u64,
    size: u32,
    is_write: i32,
    value: *mut u64,
    user_data: *mut c_void,
) -> i32;

struct CmmioPeripheral {
    name: String,
    size: u64,
    cb: GndliMmioCallback,
    user_data: usize,
}

// SAFETY: `CmmioPeripheral` holds only a function pointer and opaque `user_data` integer;
// callers guarantee validity while the owning `Machine` is alive, and `Machine` operations
// are serialized behind its `Mutex`.
unsafe impl Send for CmmioPeripheral {}
// SAFETY: Same invariant as `Send` above.
unsafe impl Sync for CmmioPeripheral {}

impl Peripheral for CmmioPeripheral {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        if buf.is_empty() || buf.len() > 8 {
            return Err(BusError::InvalidSize {
                size: buf.len() as u64,
            });
        }
        let mut val: u64 = 0;
        let ud = std::ptr::with_exposed_provenance_mut::<c_void>(self.user_data);
        // SAFETY: Caller registered a valid callback and `user_data`; `val` lives for this call.
        let rc = unsafe { (self.cb)(offset, buf.len() as u32, 0, &raw mut val, ud) };
        if rc != 0 {
            return Err(BusError::DeviceFault {
                component: self.name.clone(),
                msg: format!("MMIO read callback returned {rc}"),
            });
        }
        let raw = val.to_le_bytes();
        buf.copy_from_slice(&raw[..buf.len()]);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        if data.is_empty() || data.len() > 8 {
            return Err(BusError::InvalidSize {
                size: data.len() as u64,
            });
        }
        let mut raw = [0u8; 8];
        raw[..data.len()].copy_from_slice(data);
        let mut val = u64::from_le_bytes(raw);
        let ud = std::ptr::with_exposed_provenance_mut::<c_void>(self.user_data);
        // SAFETY: Caller registered a valid callback and `user_data`; `val` lives for this call.
        let rc = unsafe { (self.cb)(offset, data.len() as u32, 1, &raw mut val, ud) };
        if rc != 0 {
            return Err(BusError::DeviceFault {
                component: self.name.clone(),
                msg: format!("MMIO write callback returned {rc}"),
            });
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(Vec::new())
    }

    fn restore(&mut self, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

static MACHINE_TABLE: Mutex<HandleTable<Arc<Mutex<FfiMachine>>>> =
    Mutex::new(HandleTable::new(HandleKind::Machine));

static MACHINE_SNAP_TABLE: Mutex<HandleTable<Arc<TaggedMachineSnapshot>>> =
    Mutex::new(HandleTable::new(HandleKind::MachineSnapshot));

static MACHINE_TTD_TABLE: Mutex<HandleTable<Arc<Mutex<TaggedMachineTtd>>>> =
    Mutex::new(HandleTable::new(HandleKind::MachineTtd));

fn with_machine<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut FfiMachine) -> Result<R, FfiError>,
{
    let _reentry = ReentryGuard::enter(handle, "machine")?;
    let arc = {
        let tbl = MACHINE_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global machine table lock poisoned"))?;
        tbl.get(handle).cloned().map_err(map_handle_error)?
    };
    let mut guard = arc
        .lock()
        .map_err(|_p| FfiError::panic_error("machine mutex poisoned; free and recreate"))?;
    f(&mut guard)
}

fn with_ttd<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut TaggedMachineTtd) -> Result<R, FfiError>,
{
    let _reentry = ReentryGuard::enter(handle, "machine_ttd")?;
    let arc = {
        let tbl = MACHINE_TTD_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global TTD table lock poisoned"))?;
        tbl.get(handle).cloned().map_err(map_handle_error)?
    };
    let mut guard = arc
        .lock()
        .map_err(|_p| FfiError::panic_error("TTD mutex poisoned; free and recreate"))?;
    f(&mut guard)
}

fn insert_machine(machine: FfiMachine, out_handle: *mut u64) -> Result<(), FfiError> {
    let arc = Arc::new(Mutex::new(machine));
    let handle = {
        let mut tbl = MACHINE_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global machine table lock poisoned"))?;
        tbl.insert(arc).map_err(map_handle_error)?
    };
    // SAFETY: Caller validated `out_handle` is aligned, writable, and non-overlapping.
    unsafe { write_out_u64(out_handle, handle) };
    Ok(())
}

/// Create a new empty `Machine` (`quantum_ps == 0` uses the default `10 us` quantum).
///
/// # Safety
/// `out_handle` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_new(quantum_ps: u64, out_handle: *mut u64) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: `out_handle` is validated and writable.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        insert_machine(FfiMachine::new(quantum_ps), out_handle)
    })
}

/// Create a `Machine` from a built-in reference board (`aarch64_virt`, `riscv64_virt`, `arm_virt`,
/// `cortex_m33_tz`, `x86_64_pc`, or `dual_chip_soc`).
///
/// # Safety
/// `board` and `sleigh_dir` must be valid UTF-8 C strings; `cache_dir` may be NULL; `out_handle`
/// must be aligned, writable, and non-overlapping.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_new_board(
    board: *const c_char,
    sleigh_dir: *const c_char,
    cache_dir: *const c_char,
    use_jit: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: Caller guarantees valid C strings if non-null.
        let (bd, b_a, b_l) = unsafe { read_required_cstr(board, "board") }?;
        // SAFETY: Caller guarantees valid C string if non-null.
        let (sd, s_a, s_l) = unsafe { read_required_cstr(sleigh_dir, "sleigh_dir") }?;
        // SAFETY: Caller guarantees valid C string if non-null.
        let cd_raw = unsafe { borrow_opt_raw_cstr(cache_dir) };
        ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", b_a, b_l, "board")?;
        ensure_no_overlap(
            out_addr,
            size_of::<u64>(),
            "out_handle",
            s_a,
            s_l,
            "sleigh_dir",
        )?;
        if let Some((_c, a, l)) = cd_raw {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_handle", a, l, "cache_dir")?;
        }
        // SAFETY: `out_handle` is validated and non-overlapping.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        let jit_flag = parse_bool_flag(use_jit, "use_jit")?;
        let cd = match cd_raw {
            Some((c, _a, _l)) => Some(validate_cstr_utf8(c, "cache_dir")?),
            None => None,
        };
        let machine = FfiMachine::new_board(bd, sd, cd, jit_flag)?;
        insert_machine(machine, out_handle)
    })
}

/// Destroy a machine handle and invalidate it, draining any in-flight synchronous MMIO callbacks
/// executing under the machine mutex on other threads before returning.
///
/// Rejects re-entrant calls made from inside this machine's own active MMIO callback with
/// `GNDLI_ERR_RUNTIME_ERROR` without invalidating the handle or deadlocking.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_free(handle: u64) -> i32 {
    ffi_try(|| {
        let _reentry = ReentryGuard::enter(handle, "machine")?;
        let removed = {
            let mut tbl = MACHINE_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("global machine table lock poisoned"))?;
            tbl.remove(handle).map_err(map_handle_error)?
        };
        // Drain any synchronous `CmmioPeripheral` callback executing under the machine mutex.
        let drain_machine = match removed.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        drop(drain_machine);
        drop(removed);
        Ok(())
    })
}

/// Add a chip to `handle`. Optional JSON `opts_json` supports `cache_dir`, `cspec`, `clock_hz`,
/// `use_jit`, `security`, and `irq_vector`.
///
/// # Safety
/// `name`, `sleigh_dir`, `lang_id` must be valid UTF-8 C strings; `opts_json` may be NULL.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_add_chip(
    handle: u64,
    chip_id: u32,
    name: *const c_char,
    sleigh_dir: *const c_char,
    lang_id: *const c_char,
    opts_json: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees valid C strings if non-null.
        let (nm, _a1, _l1) = unsafe { read_required_cstr(name, "name") }?;
        // SAFETY: Caller guarantees valid C string if non-null.
        let (sd, _a2, _l2) = unsafe { read_required_cstr(sleigh_dir, "sleigh_dir") }?;
        // SAFETY: Caller guarantees valid C string if non-null.
        let (lg, _a3, _l3) = unsafe { read_required_cstr(lang_id, "lang_id") }?;
        // SAFETY: Caller guarantees valid C string if non-null.
        let opts_raw = unsafe { borrow_opt_raw_cstr(opts_json) };
        let opts = match opts_raw {
            Some((c, _a, _l)) => Some(validate_cstr_utf8(c, "opts_json")?),
            None => None,
        };
        with_machine(handle, |m| m.add_chip(chip_id, nm, sd, lg, opts))
    })
}

/// Return registered chip IDs and optional board name as JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_ids_json(
    handle: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_machine(handle, |m| m.chip_ids_json())?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Map RAM `[base, base + size)` onto `chip_id` with `GNDLI_PERM_*` permissions.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_chip_map_ram(
    handle: u64,
    chip_id: u32,
    base: u64,
    size: u64,
    perms: u32,
) -> i32 {
    ffi_try(|| {
        validate_mem_range(base, size)?;
        with_machine(handle, |m| m.chip_map_ram(chip_id, base, size, perms))
    })
}

/// Read `len` bytes from `chip_id`'s RAM at `addr` into `out_buf`.
///
/// # Safety
/// `out_buf` must be non-null and valid for writes of `len` bytes.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_read_ram(
    handle: u64,
    chip_id: u32,
    addr: u64,
    out_buf: *mut u8,
    len: usize,
) -> i32 {
    ffi_try(|| {
        if len > crate::MAX_FFI_BYTES {
            return Err(FfiError::too_large("`len` exceeds MAX_FFI_BYTES"));
        }
        if out_buf.is_null() {
            return Err(FfiError::null_pointer("out_buf"));
        }
        let data = with_machine(handle, |m| m.chip_read_ram(chip_id, addr, len))?;
        // SAFETY: `out_buf` is non-null and caller guarantees `len` writable bytes.
        let wrote = unsafe { write_out_bytes(out_buf, len, &data, "out_buf") }?;
        debug_assert_eq!(wrote, len);
        Ok(())
    })
}

/// Write `len` bytes from `data` into `chip_id`'s RAM at `addr`.
///
/// # Safety
/// `data` must be non-null and valid for reads of `len` bytes.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_write_ram(
    handle: u64,
    chip_id: u32,
    addr: u64,
    data: *const u8,
    len: usize,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `data[..len]` is readable when `len > 0`.
        let slice = unsafe { read_bytes_arg(data, len, "data") }?;
        with_machine(handle, |m| m.chip_write_ram(chip_id, addr, slice))
    })
}

/// Read a named register on `chip_id` into `*out_lo` (and optional `*out_hi`).
///
/// # Safety
/// `name` must be a valid C string; `out_lo` (and `out_hi` if non-null) must be aligned,
/// writable, and mutually disjoint from each other and `name`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_reg_read(
    handle: u64,
    chip_id: u32,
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
        let val = with_machine(handle, |m| m.chip_reg_read(chip_id, reg_name))?;
        // SAFETY: `out_lo` and optional `out_hi` are validated and disjoint.
        unsafe { write_out_u128_pair(out_lo, out_hi, val) };
        Ok(())
    })
}

/// Write a named register on `chip_id` from `(lo, hi)`.
///
/// # Safety
/// `name` must be a valid NUL-terminated UTF-8 string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_reg_write(
    handle: u64,
    chip_id: u32,
    name: *const c_char,
    lo: u64,
    hi: u64,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `name` is a valid C string if non-null.
        let (reg_name, _a, _l) = unsafe { read_required_cstr(name, "name") }?;
        let val = u128::from(lo) | (u128::from(hi) << 64);
        with_machine(handle, |m| m.chip_reg_write(chip_id, reg_name, val))
    })
}

/// Read `chip_id`'s current program counter into `*out_pc`.
///
/// # Safety
/// `out_pc` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_get_pc(
    handle: u64,
    chip_id: u32,
    out_pc: *mut u64,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_pc, "out_pc")?;
        let pc = with_machine(handle, |m| m.chip_get_pc(chip_id))?;
        // SAFETY: `out_pc` is validated and writable.
        unsafe { write_out_u64(out_pc, pc) };
        Ok(())
    })
}

/// Set `chip_id`'s program counter.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_chip_set_pc(handle: u64, chip_id: u32, pc: u64) -> i32 {
    ffi_try(|| with_machine(handle, |m| m.chip_set_pc(chip_id, pc)))
}

/// Toggle JIT execution on `chip_id` (`0` or `1`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_chip_set_jit(handle: u64, chip_id: u32, enable: i32) -> i32 {
    ffi_try(|| {
        let flag = parse_bool_flag(enable, "enable")?;
        with_machine(handle, |m| m.chip_set_jit(chip_id, flag))
    })
}

/// Set or clear the halted flag on `chip_id` (`0` or `1`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_chip_set_halted(handle: u64, chip_id: u32, halted: i32) -> i32 {
    ffi_try(|| {
        let flag = parse_bool_flag(halted, "halted")?;
        with_machine(handle, |m| m.chip_set_halted(chip_id, flag))
    })
}

/// Raise IRQ `irq` on `chip_id`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_chip_raise_irq(handle: u64, chip_id: u32, irq: u32) -> i32 {
    ffi_try(|| with_machine(handle, |m| m.chip_raise_irq(chip_id, irq)))
}

/// Attach a custom callback-backed MMIO peripheral at `[base, base + size)` on `chip_id`.
///
/// # Safety
/// `name` must be a valid C string; `cb` must be non-null and `cb`/`user_data` must remain valid
/// for the lifetime of `handle`. Re-entrant calls back into `handle` fail with `RuntimeError`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_add_mmio(
    handle: u64,
    chip_id: u32,
    base: u64,
    size: u64,
    name: *const c_char,
    cb: Option<GndliMmioCallback>,
    user_data: *mut c_void,
) -> i32 {
    ffi_try(|| {
        if size == 0 {
            return Err(FfiError::invalid_arg("MMIO `size` must be > 0"));
        }
        // SAFETY: Caller guarantees `name` is a valid C string if non-null.
        let (dev_name, _a, _l) = unsafe { read_required_cstr(name, "name") }?;
        let callback = cb.ok_or_else(|| FfiError::null_pointer("cb"))?;
        let dev = Box::new(CmmioPeripheral {
            name: dev_name.to_owned(),
            size,
            cb: callback,
            user_data: user_data.expose_provenance(),
        });
        with_machine(handle, |m| m.chip_map_peripheral(chip_id, base, dev))
    })
}

/// Reset a single chip (`chip_id`) while leaving peer chips and the global clock intact.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_chip_reset(handle: u64, chip_id: u32) -> i32 {
    ffi_try(|| with_machine(handle, |m| m.chip_reset(chip_id)))
}

/// Reset a single chip (`chip_id`) with optional JSON `CoreResetOptions` (`entry_pc`,
/// `clear_registers`, `reset_peripherals`, `flush_jit`, `reset_security`, `reset_priv_level`,
/// `init_regs`). Passing `NULL` or an empty string applies the default reset options.
///
/// # Safety
/// If `opts_json` is non-null, it must point to a valid NUL-terminated UTF-8 string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_reset_ex(
    handle: u64,
    chip_id: u32,
    opts_json: *const c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `opts_json` is a valid C string when non-null.
        let opts_raw = unsafe { borrow_opt_raw_cstr(opts_json) };
        let opts = match opts_raw {
            Some((c, _a, _l)) => Some(validate_cstr_utf8(c, "opts_json")?),
            None => None,
        };
        with_machine(handle, |m| m.chip_reset_with_options(chip_id, opts))
    })
}

/// Return introspection metadata for `chip_id` as JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_info_json(
    handle: u64,
    chip_id: u32,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_machine(handle, |m| m.chip_info_json(chip_id))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Step a single chip by up to `insns` instructions and write JSON summary to `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_step(
    handle: u64,
    chip_id: u32,
    insns: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_machine(handle, |m| m.chip_step(chip_id, insns))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Run all chips in deterministic round-robin order for up to `max_quanta` quanta.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_run_quanta(
    handle: u64,
    max_quanta: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_machine(handle, |m| m.run_quanta(max_quanta))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Reset the entire machine (clock, all chips, peripherals, and poison latch).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_reset(handle: u64) -> i32 {
    ffi_try(|| with_machine(handle, FfiMachine::reset))
}

/// Write the 32-byte canonical BLAKE3 digest of the full machine state into `out_digest32`.
///
/// # Safety
/// `out_digest32` must be non-null and valid for writes of 32 bytes.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_state_digest(handle: u64, out_digest32: *mut u8) -> i32 {
    ffi_try(|| {
        if out_digest32.is_null() {
            return Err(FfiError::null_pointer("out_digest32"));
        }
        let digest = with_machine(handle, |m| Ok(m.state_digest()))?;
        // SAFETY: Caller guarantees 32 writable bytes at `out_digest32`.
        let wrote = unsafe { write_out_bytes(out_digest32, 32, &digest, "out_digest32") }?;
        debug_assert_eq!(wrote, 32);
        Ok(())
    })
}

/// Capture a CoW snapshot of `handle` and write its snapshot handle to `*out_snap`.
///
/// # Safety
/// `out_snap` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_snapshot(handle: u64, out_snap: *mut u64) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_snap, "out_snap")?;
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, INVALID_HANDLE) };
        let snap = with_machine(handle, FfiMachine::snapshot)?;
        let sh = {
            let mut tbl = MACHINE_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("machine snapshot table lock poisoned"))?;
            tbl.insert(Arc::new(snap)).map_err(map_handle_error)?
        };
        // SAFETY: `out_snap` is validated and writable.
        unsafe { write_out_u64(out_snap, sh) };
        Ok(())
    })
}

/// Free a machine snapshot handle.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_snapshot_free(snap: u64) -> i32 {
    ffi_try(|| {
        let removed = {
            let mut tbl = MACHINE_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("machine snapshot table lock poisoned"))?;
            tbl.remove(snap).map_err(map_handle_error)?
        };
        drop(removed);
        Ok(())
    })
}

/// Restore `handle` from machine snapshot handle `snap`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_restore(handle: u64, snap: u64) -> i32 {
    ffi_try(|| {
        let snap_arc = {
            let tbl = MACHINE_SNAP_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("machine snapshot table lock poisoned"))?;
            tbl.get(snap).cloned().map_err(map_handle_error)?
        };
        with_machine(handle, |m| m.restore(&snap_arc))
    })
}

/// Start a deterministic multi-chip TTD session anchored at `handle`'s current state.
///
/// # Safety
/// `out_ttd` must be non-null, aligned, and writable.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_ttd_start(
    handle: u64,
    checkpoint_interval: u64,
    out_ttd: *mut u64,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_ttd, "out_ttd")?;
        // SAFETY: `out_ttd` is validated and writable.
        unsafe { write_out_u64(out_ttd, INVALID_HANDLE) };
        let sess = with_machine(handle, |m| m.start_ttd(checkpoint_interval))?;
        let th = {
            let mut tbl = MACHINE_TTD_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("machine TTD table lock poisoned"))?;
            tbl.insert(Arc::new(Mutex::new(sess)))
                .map_err(map_handle_error)?
        };
        // SAFETY: `out_ttd` is validated and writable.
        unsafe { write_out_u64(out_ttd, th) };
        Ok(())
    })
}

/// Free a machine TTD session handle.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_machine_ttd_free(ttd: u64) -> i32 {
    ffi_try(|| {
        let _reentry = ReentryGuard::enter(ttd, "machine_ttd")?;
        let removed = {
            let mut tbl = MACHINE_TTD_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("machine TTD table lock poisoned"))?;
            tbl.remove(ttd).map_err(map_handle_error)?
        };
        drop(removed);
        Ok(())
    })
}

/// Record up to `max_quanta` quanta on `ttd` against `machine` and return JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_ttd_record(
    ttd: u64,
    machine: u64,
    max_quanta: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: `out_json` is validated and cleared; `opts_json` is NULL.
        let _none = unsafe { prepare_out_and_opt_cstr(out_json, std::ptr::null(), "opts") }?;
        let text = with_ttd(ttd, |t| {
            with_machine(machine, |m| ttd_record(t, m, max_quanta))
        })?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Seek `ttd` and `machine` to `target_ps` picoseconds and return JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_ttd_seek(
    ttd: u64,
    machine: u64,
    target_ps: u64,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_ttd(ttd, |t| {
            with_machine(machine, |m| ttd_seek(t, m, target_ps))
        })?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Return cursor and checkpoint metadata for `ttd` as JSON in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and writable; free with `gndli_string_free`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_ttd_info_json(ttd: u64, out_json: *mut *mut c_char) -> i32 {
    ffi_try(|| {
        let _a = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let text = with_ttd(ttd, |t| ttd_info_json(t))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Load a Linux kernel image (plus optional initrd and JSON options `arch`, `cmdline`,
/// `ram_base`, `ram_size`, `boot_el2`, `num_cpus`) onto chip 0 of `handle`.
///
/// # Safety
/// - `image` must be non-null and valid for reads of `image_len` bytes (`<= MAX_FFI_BYTES`).
/// - `initrd` may be NULL when `initrd_len == 0`; otherwise must point to `initrd_len` readable bytes.
/// - `opts_json` may be NULL or point to a valid NUL-terminated UTF-8 JSON object string.
/// - `out_json` must be non-null, aligned, writable, and disjoint from all input buffers.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_boot_linux(
    handle: u64,
    image: *const u8,
    image_len: usize,
    initrd: *const u8,
    initrd_len: usize,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `opts_json` is a valid NUL-terminated string if non-null.
        let raw_opts = unsafe { borrow_opt_raw_cstr(opts_json) };
        if let Some((_cs, a, l)) = raw_opts {
            ensure_no_overlap(out_addr, out_size, "out_json", a, l, "opts_json")?;
        }
        let img_overlaps =
            !image.is_null() && ranges_overlap(out_addr, out_size, image.addr(), image_len);
        let initrd_overlaps =
            !initrd.is_null() && ranges_overlap(out_addr, out_size, initrd.addr(), initrd_len);
        // SAFETY: Caller guarantees `image[..image_len]` is readable when non-null.
        let img_bytes = match unsafe { read_bytes_arg(image, image_len, "image") } {
            Ok(b) => {
                if img_overlaps {
                    return Err(FfiError::invalid_arg(
                        "output pointer `out_json` overlaps input argument `image`",
                    ));
                }
                b
            }
            Err(err) => {
                if !img_overlaps && !initrd_overlaps {
                    // SAFETY: `out_json` is validated and disjoint from inputs.
                    unsafe { clear_out_string(out_json) };
                }
                return Err(err);
            }
        };
        let initrd_bytes = if initrd.is_null() && initrd_len == 0 {
            None
        } else {
            // SAFETY: Caller guarantees `initrd[..initrd_len]` is readable when non-null.
            match unsafe { read_bytes_arg(initrd, initrd_len, "initrd") } {
                Ok(b) => {
                    if initrd_overlaps {
                        return Err(FfiError::invalid_arg(
                            "output pointer `out_json` overlaps input argument `initrd`",
                        ));
                    }
                    if b.is_empty() { None } else { Some(b) }
                }
                Err(err) => {
                    if !initrd_overlaps {
                        // SAFETY: `out_json` is validated and disjoint from inputs.
                        unsafe { clear_out_string(out_json) };
                    }
                    return Err(err);
                }
            }
        };
        // SAFETY: `out_json` is validated and verified non-overlapping with all inputs.
        unsafe { clear_out_string(out_json) };
        let opts = match raw_opts {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let text = with_machine(handle, |m| m.boot_linux(img_bytes, initrd_bytes, opts))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Return structured `CoreIntrospection` JSON for `chip_id`, sampling optional `opts_json`
/// (`{"regs": ["x0", "sp"]}`).
///
/// # Safety
/// - `opts_json` may be NULL or point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and disjoint from `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_introspect_json(
    handle: u64,
    chip_id: u32,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `opts_json` preconditions.
        let opts = unsafe { prepare_out_and_opt_cstr(out_json, opts_json, "opts_json") }?;
        let text = with_machine(handle, |m| m.chip_introspect_json(chip_id, opts))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}

/// Run a conservative `kmemleak` pointer scan on `chip_id` and return `KmemleakReport` JSON.
///
/// # Safety
/// - `opts_json` may be NULL or point to a valid NUL-terminated UTF-8 JSON object string.
/// - `out_json` must be non-null, aligned, writable, and disjoint from `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_machine_chip_scan_kmemleak_json(
    handle: u64,
    chip_id: u32,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `opts_json` preconditions.
        let opts = unsafe { prepare_out_and_opt_cstr(out_json, opts_json, "opts_json") }?;
        let text = with_machine(handle, |m| m.chip_scan_kmemleak_json(chip_id, opts))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &text) }
    })
}
