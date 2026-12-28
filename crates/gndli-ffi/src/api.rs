//! Exported C11 ABI entry points (`#[unsafe(no_mangle)] extern "C"`).
//!
//! Every exported function wraps its body in `catch_unwind` (never unwinding
//! across `extern "C"`), validates all raw pointer arguments (null, alignment,
//! size limit, address-space wrap, overlap with input buffers, UTF-8), and
//! references sessions exclusively through opaque generational [`GndliHandle`]s.

use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use crate::ABI_VERSION;
use crate::error::{
    FfiError, GndliStatus, clear_last_error, ffi_try, last_error_ptr, set_last_error,
};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, free_tracked_string, ranges_overlap,
    read_bytes_arg, read_required_cstr, validate_cstr_utf8, validate_out_ptr, write_out_bytes,
    write_out_string, write_out_u64, write_out_usize,
};
use crate::ptr_guard::{GndliHandle, HandleError, HandleKind, HandleTable, INVALID_HANDLE};
use crate::sandbox::{
    SANDBOX_SECURE_U32, global_sandbox_mode, parse_sandbox_mode, sandbox_mode_to_u32,
    set_global_sandbox_mode,
};
use crate::session::{FfiSession, assemble_bytes, diff_sessions_json, migrate_sessions_json};
use crate::world_api::validate_probe_out_buf;

/// Static NUL-terminated crate version bytes returned by [`gndli_version`].
const VERSION_NUL: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");

/// Global table of live analysis sessions behind opaque generational handles.
///
/// Lock ordering (strictly ascending, never inverted):
/// 1. `SESSION_TABLE` (held only for O(1) insert/lookup/remove)
/// 2. Individual `Mutex<FfiSession>` (cloned out via `Arc` before locking)
/// 3. `STRING_REGISTRY` (in `marshal.rs`, held only for `BTreeSet` insert/remove)
static SESSION_TABLE: Mutex<HandleTable<Arc<Mutex<FfiSession>>>> =
    Mutex::new(HandleTable::new(HandleKind::Session));

/// Convert a [`HandleError`] into the corresponding [`FfiError`].
pub(crate) fn map_handle_error(err: HandleError) -> FfiError {
    match err {
        HandleError::TableFull => FfiError::runtime_error(err.to_string()),
        HandleError::InvalidHandle
        | HandleError::WrongKind { .. }
        | HandleError::InvalidGeneration
        | HandleError::OutOfRange
        | HandleError::StaleHandle
        | HandleError::Retired => FfiError::invalid_handle(err.to_string()),
    }
}

/// Clone the `Arc<Mutex<FfiSession>>` for `handle`, dropping the table lock immediately.
fn lookup_session(handle: GndliHandle) -> Result<Arc<Mutex<FfiSession>>, FfiError> {
    let table = match SESSION_TABLE.lock() {
        Ok(guard) => guard,
        Err(_poisoned) => {
            return Err(FfiError::panic_error(
                "global session table lock poisoned by an earlier panic",
            ));
        }
    };
    table.get(handle).cloned().map_err(map_handle_error)
}

/// Lock the session addressed by `handle`, synchronize with the global sandbox latch, and
/// execute `f` with exclusive access.
pub(crate) fn with_session<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut FfiSession) -> Result<R, FfiError>,
{
    let arc = lookup_session(handle)?;
    let mut guard = match arc.lock() {
        Ok(g) => g,
        Err(_poisoned) => {
            return Err(FfiError::panic_error(
                "session mutex poisoned by an earlier panic; free and recreate the session",
            ));
        }
    };
    guard.sync_global_sandbox()?;
    f(&mut guard)
}

/// Return the number of currently live sessions (for diagnostics and tests).
pub fn live_session_count() -> usize {
    match SESSION_TABLE.lock() {
        Ok(guard) => guard.len(),
        Err(poisoned) => poisoned.into_inner().len(),
    }
}

/// Validate `out_json`, ensure it does not overlap a required C string input,
/// clear `*out_json = NULL`, and return the validated UTF-8 `&str`.
///
/// # Safety
/// - `out_json` must be writable when non-null and aligned.
/// - `arg` must be a valid immutable NUL-terminated C string when non-null.
unsafe fn prepare_out_and_req_cstr<'a>(
    out_json: *mut *mut c_char,
    arg: *const c_char,
    arg_name: &str,
) -> Result<&'a str, FfiError> {
    let out_addr = validate_out_ptr(out_json, "out_json")?;
    // SAFETY: Caller guarantees `arg` is a valid NUL-terminated C string if non-null.
    let raw = unsafe { borrow_opt_raw_cstr(arg) };
    if let Some((_cs, a_addr, a_len)) = raw {
        ensure_no_overlap(
            out_addr,
            size_of::<*mut c_char>(),
            "out_json",
            a_addr,
            a_len,
            arg_name,
        )?;
    }
    // SAFETY: `out_json` is validated and verified non-overlapping with `arg`.
    unsafe { clear_out_string(out_json) };
    let (cstr, _addr, _len) = raw.ok_or_else(|| FfiError::null_pointer(arg_name))?;
    validate_cstr_utf8(cstr, arg_name)
}

/// Return the compiled `gndli-ffi` ABI version (`1`).
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_abi_version() -> u32 {
    catch_unwind(AssertUnwindSafe(|| ABI_VERSION)).unwrap_or_default()
}

/// Return a pointer to a static NUL-terminated UTF-8 library version string.
///
/// The returned pointer is valid for the lifetime of the process and must not
/// be passed to [`gndli_string_free`].
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_version() -> *const c_char {
    match catch_unwind(AssertUnwindSafe(|| {
        match CStr::from_bytes_with_nul(VERSION_NUL.as_bytes()) {
            Ok(cs) => cs.as_ptr(),
            Err(_err) => c"0.0.0".as_ptr(),
        }
    })) {
        Ok(ptr) => ptr,
        Err(_payload) => c"0.0.0".as_ptr(),
    }
}

/// Return the calling thread's last NUL-terminated UTF-8 error message (`""` if none).
///
/// The returned pointer remains valid until the next FFI call that modifies or
/// clears the error state on the same thread, or until the thread exits.
/// Do not pass the returned pointer to [`gndli_string_free`].
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_last_error() -> *const c_char {
    match catch_unwind(AssertUnwindSafe(last_error_ptr)) {
        Ok(ptr) => ptr,
        Err(_payload) => c"".as_ptr(),
    }
}

/// Free a heap-allocated NUL-terminated string previously returned by `gndli-ffi`.
///
/// Passing `NULL` is a silent no-op. Double-freeing a pointer or passing an
/// untracked/foreign pointer is a safe no-op that records a diagnostic in
/// [`gndli_last_error`].
///
/// # Safety
/// The pointer is checked against an internal address registry before freeing,
/// so null, already-freed, and foreign pointers are never dereferenced or freed.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_string_free(s: *mut c_char) {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        free_tracked_string(s);
    }));
    if let Err(_payload) = outcome {
        set_last_error("internal panic caught in gndli_string_free");
    }
}

/// Create a new isolated analysis session and store its handle in `*out_handle`.
///
/// # Safety
/// `out_handle` must be non-null, properly aligned for `u64`, and valid for
/// writes of `size_of::<u64>()` bytes.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_session_new(out_handle: *mut u64) -> i32 {
    ffi_try(|| {
        let _out_addr = validate_out_ptr(out_handle, "out_handle")?;
        // SAFETY: `out_handle` passed validation and caller guarantees it is writable.
        unsafe {
            write_out_u64(out_handle, INVALID_HANDLE);
        }
        let session = Arc::new(Mutex::new(FfiSession::new()));
        let handle = {
            let mut table = match SESSION_TABLE.lock() {
                Ok(guard) => guard,
                Err(_poisoned) => {
                    return Err(FfiError::panic_error(
                        "global session table lock poisoned by an earlier panic",
                    ));
                }
            };
            table.insert(session).map_err(map_handle_error)?
        };
        // SAFETY: `out_handle` passed validation and caller guarantees it is writable.
        unsafe {
            write_out_u64(out_handle, handle);
        }
        Ok(())
    })
}

/// Destroy the session addressed by `handle` and invalidate the handle.
///
/// Returns `GNDLI_ERR_INVALID_HANDLE` (`-2`) on `0`, double-free, stale,
/// retired, out-of-range, or wrong-kind handles.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_session_free(handle: u64) -> i32 {
    ffi_try(|| {
        let removed = {
            let mut table = match SESSION_TABLE.lock() {
                Ok(guard) => guard,
                Err(_poisoned) => {
                    return Err(FfiError::panic_error(
                        "global session table lock poisoned by an earlier panic",
                    ));
                }
            };
            table.remove(handle).map_err(map_handle_error)?
        };
        // Drop the `Arc` after releasing `SESSION_TABLE` so teardown never blocks other calls.
        drop(removed);
        Ok(())
    })
}

/// Configure the SLEIGH processor specification directory for `handle`.
///
/// # Safety
/// `dir` must be a non-null pointer to a valid, immutable, NUL-terminated UTF-8 string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_session_set_sleigh_dir(handle: u64, dir: *const c_char) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `dir` is a valid NUL-terminated string if non-null.
        let (dir_str, _addr, _len) = unsafe { read_required_cstr(dir, "dir") }?;
        with_session(handle, |sess| sess.set_sleigh_dir(dir_str))
    })
}

/// Configure the compiled `.gisa` ISA cache directory for `handle`.
///
/// # Safety
/// `dir` must be a non-null pointer to a valid, immutable, NUL-terminated UTF-8 string.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_session_set_cache_dir(handle: u64, dir: *const c_char) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `dir` is a valid NUL-terminated string if non-null.
        let (dir_str, _addr, _len) = unsafe { read_required_cstr(dir, "dir") }?;
        with_session(handle, |sess| sess.set_cache_dir(dir_str))
    })
}

/// Load binary bytes into `handle` and return a JSON load report in `*out_json`.
///
/// # Safety
/// - If `len > 0`, `data` must point to `len` readable, immutable bytes.
/// - If `opts_json` is non-null, it must point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `data` or `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_load_bytes(
    handle: u64,
    data: *const u8,
    len: usize,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `opts_json` is a valid NUL-terminated string if non-null.
        let raw_opts = unsafe { borrow_opt_raw_cstr(opts_json) };
        if let Some((_cs, opts_addr, opts_len)) = raw_opts {
            ensure_no_overlap(
                out_addr,
                out_size,
                "out_json",
                opts_addr,
                opts_len,
                "opts_json",
            )?;
        }
        // Check `data` overlap against `out_json` before clearing `*out_json`.
        // Note: if `len > MAX_FFI_BYTES` we still report `TooLarge` from `read_bytes_arg`
        // and only clear `*out_json` when the range does not overlap.
        let data_overlaps = !data.is_null() && ranges_overlap(out_addr, out_size, data.addr(), len);
        // SAFETY: Caller guarantees `data` is readable for `len` bytes if non-null and within cap.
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
        let opts_str = match raw_opts {
            Some((cs, _addr, _len)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let json = with_session(handle, |sess| sess.load_bytes(bytes, opts_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Load a precompiled `.gisa` ISA archive into `handle`.
///
/// # Safety
/// If `len > 0`, `data` must point to `len` readable, immutable bytes.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_load_isa_gisa(handle: u64, data: *const u8, len: usize) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller guarantees `data` is readable for `len` bytes if non-null and `len > 0`.
        let bytes = unsafe { read_bytes_arg(data, len, "data") }?;
        with_session(handle, |sess| sess.load_isa_gisa(bytes))
    })
}

/// Return JSON project metadata for `handle` in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and valid for writes of `*mut c_char`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_project_info_json(handle: u64, out_json: *mut *mut c_char) -> i32 {
    ffi_try(|| {
        let _out_addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let json = with_session(handle, FfiSession::project_info_json)?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Return a paginated JSON list of functions for `handle` in `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and valid for writes of `*mut c_char`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_list_functions_json(
    handle: u64,
    offset: usize,
    limit: usize,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let _out_addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let json = with_session(handle, |sess| sess.list_functions_json(offset, limit))?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Disassemble up to `count` instructions at `target` (name or address) and write JSON to `*out_json`.
///
/// # Safety
/// - `target` must be a non-null pointer to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `target`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_disasm_json(
    handle: u64,
    target: *const c_char,
    count: usize,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `target` preconditions.
        let target_str = unsafe { prepare_out_and_req_cstr(out_json, target, "target") }?;
        let json = with_session(handle, |sess| sess.disasm_json(target_str, count))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Assemble one or more `;`- or newline-separated instructions for `arch` at virtual address
/// `addr` into `out_buf`, always writing the required encoded byte length to `*out_len`.
///
/// Pass `out_buf == NULL` and `buf_cap == 0` to probe the required length without copying. If
/// `out_buf` is non-null and `buf_cap < *out_len`, returns `GNDLI_ERR_INVALID_ARG` while
/// preserving `*out_len`.
///
/// # Safety
/// - `arch` and `insn` must be non-null pointers to valid NUL-terminated UTF-8 strings.
/// - `out_len` must be non-null, aligned, writable, and disjoint from `arch`, `insn`, and
///   `out_buf`.
/// - When `out_buf` is non-null, it must be valid for writes of `buf_cap` bytes and disjoint from
///   `arch`, `insn`, and `out_len`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_assemble(
    arch: *const c_char,
    addr: u64,
    insn: *const c_char,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_try(|| {
        let len_addr = validate_out_ptr(out_len, "out_len")?;
        let is_probe = validate_probe_out_buf(out_buf, buf_cap, len_addr)?;
        // SAFETY: Caller guarantees `arch` is a valid NUL-terminated string when non-null.
        let raw_arch = unsafe { borrow_opt_raw_cstr(arch) };
        // SAFETY: Caller guarantees `insn` is a valid NUL-terminated string when non-null.
        let raw_insn = unsafe { borrow_opt_raw_cstr(insn) };
        let len_size = size_of::<usize>();
        if let Some((_cs, a_addr, a_len)) = raw_arch {
            ensure_no_overlap(len_addr, len_size, "out_len", a_addr, a_len, "arch")?;
            if !is_probe {
                ensure_no_overlap(out_buf.addr(), buf_cap, "out_buf", a_addr, a_len, "arch")?;
            }
        }
        if let Some((_cs, i_addr, i_len)) = raw_insn {
            ensure_no_overlap(len_addr, len_size, "out_len", i_addr, i_len, "insn")?;
            if !is_probe {
                ensure_no_overlap(out_buf.addr(), buf_cap, "out_buf", i_addr, i_len, "insn")?;
            }
        }
        // SAFETY: `out_len` is validated and disjoint from `arch`, `insn`, and `out_buf`.
        unsafe { write_out_usize(out_len, 0) };
        let (arch_cs, _a_addr, _a_len) = raw_arch.ok_or_else(|| FfiError::null_pointer("arch"))?;
        let (insn_cs, _i_addr, _i_len) = raw_insn.ok_or_else(|| FfiError::null_pointer("insn"))?;
        let arch_str = validate_cstr_utf8(arch_cs, "arch")?;
        let insn_str = validate_cstr_utf8(insn_cs, "insn")?;
        let bytes = assemble_bytes(arch_str, addr, insn_str)?;
        if bytes.len() > crate::MAX_FFI_BYTES {
            return Err(FfiError::too_large(format!(
                "assembled output size {} exceeds MAX_FFI_BYTES ({})",
                bytes.len(),
                crate::MAX_FFI_BYTES
            )));
        }
        // SAFETY: `out_len` is validated and writable.
        unsafe { write_out_usize(out_len, bytes.len()) };
        if is_probe {
            return Ok(());
        }
        if buf_cap < bytes.len() {
            return Err(FfiError::invalid_arg(format!(
                "output buffer capacity {buf_cap} is smaller than assembled size {} bytes",
                bytes.len()
            )));
        }
        // SAFETY: `out_buf` is non-null, disjoint from inputs and `out_len`, and `buf_cap >= bytes.len()`.
        let wrote = unsafe { write_out_bytes(out_buf, buf_cap, &bytes, "out_buf") }?;
        debug_assert_eq!(wrote, bytes.len());
        Ok(())
    })
}

/// Decompile `target` (name or address) into `format` (`"c"` or `"rs"`; `NULL` defaults to `"c"`).
///
/// # Safety
/// - `target` must be a non-null pointer to a valid NUL-terminated UTF-8 string.
/// - If `format` is non-null, it must point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `target` or `format`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_decompile_json(
    handle: u64,
    target: *const c_char,
    format: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `target` and `format` are valid NUL-terminated strings if non-null.
        let raw_target = unsafe { borrow_opt_raw_cstr(target) };
        // SAFETY: Same precondition for `format`.
        let raw_format = unsafe { borrow_opt_raw_cstr(format) };
        if let Some((_cs, t_addr, t_len)) = raw_target {
            ensure_no_overlap(out_addr, out_size, "out_json", t_addr, t_len, "target")?;
        }
        if let Some((_cs, f_addr, f_len)) = raw_format {
            ensure_no_overlap(out_addr, out_size, "out_json", f_addr, f_len, "format")?;
        }
        // SAFETY: `out_json` is validated and non-overlapping with `target` and `format`.
        unsafe { clear_out_string(out_json) };
        let (target_cs, _t_addr, _t_len) =
            raw_target.ok_or_else(|| FfiError::null_pointer("target"))?;
        let target_str = validate_cstr_utf8(target_cs, "target")?;
        let fmt_str = match raw_format {
            Some((cs, _f_addr, _f_len)) => validate_cstr_utf8(cs, "format")?,
            None => "c",
        };
        let json = with_session(handle, |sess| sess.decompile_json(target_str, fmt_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Run the built-in CWE scan pack on `handle` and write JSON findings to `*out_json`.
///
/// # Safety
/// `out_json` must be non-null, aligned, and valid for writes of `*mut c_char`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_cwe_scan_json(handle: u64, out_json: *mut *mut c_char) -> i32 {
    ffi_try(|| {
        let _out_addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { clear_out_string(out_json) };
        let json = with_session(handle, FfiSession::cwe_scan_json)?;
        // SAFETY: `out_json` is validated and writable.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Execute a GNDQL query string on `handle` and write JSON results to `*out_json`.
///
/// # Safety
/// - `query` must be a non-null pointer to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `query`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_run_gndql_json(
    handle: u64,
    query: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `query` preconditions.
        let query_str = unsafe { prepare_out_and_req_cstr(out_json, query, "query") }?;
        let json = with_session(handle, |sess| sess.run_gndql_json(query_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Transactionally set a symbol named `name` at `addr`, writing the new revision to `*out_rev`.
///
/// # Safety
/// - `name` must be a non-null pointer to a valid NUL-terminated UTF-8 string.
/// - `out_rev` must be non-null, aligned, writable, and must not overlap `name`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_set_symbol(
    handle: u64,
    addr: u64,
    name: *const c_char,
    out_rev: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_rev, "out_rev")?;
        // SAFETY: Caller guarantees `name` is a valid NUL-terminated string if non-null.
        let raw_name = unsafe { borrow_opt_raw_cstr(name) };
        if let Some((_cs, n_addr, n_len)) = raw_name {
            ensure_no_overlap(out_addr, size_of::<u64>(), "out_rev", n_addr, n_len, "name")?;
        }
        // SAFETY: `out_rev` is validated and non-overlapping with `name`.
        unsafe { write_out_u64(out_rev, 0) };
        let (name_cs, _n_addr, _n_len) = raw_name.ok_or_else(|| FfiError::null_pointer("name"))?;
        let name_str = validate_cstr_utf8(name_cs, "name")?;
        let rev = with_session(handle, |sess| sess.set_symbol(addr, name_str))?;
        // SAFETY: `out_rev` is validated, writable, and non-overlapping.
        unsafe { write_out_u64(out_rev, rev) };
        Ok(())
    })
}

/// Run bounded emulation on `handle` and write JSON results to `*out_json`.
///
/// # Safety
/// - If `opts_json` is non-null, it must point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_emu_run_json(
    handle: u64,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        // SAFETY: Caller guarantees `opts_json` is a valid NUL-terminated string if non-null.
        let raw_opts = unsafe { borrow_opt_raw_cstr(opts_json) };
        if let Some((_cs, o_addr, o_len)) = raw_opts {
            ensure_no_overlap(
                out_addr,
                size_of::<*mut c_char>(),
                "out_json",
                o_addr,
                o_len,
                "opts_json",
            )?;
        }
        // SAFETY: `out_json` is validated and non-overlapping with `opts_json`.
        unsafe { clear_out_string(out_json) };
        let opts_str = match raw_opts {
            Some((cs, _addr, _len)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let json = with_session(handle, |sess| sess.emu_run_json(opts_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Callback invoked by [`gndli_for_each_function`] for each function in deterministic order.
///
/// Returning `0` continues iteration; returning any non-zero `i32` halts iteration immediately
/// and propagates that exact status code back to the caller of [`gndli_for_each_function`].
pub type GndliFuncCallback = unsafe extern "C" fn(
    func_id: u64,
    entry: u64,
    size: u64,
    name: *const c_char,
    user_data: *mut c_void,
) -> i32;

/// Validate `out_json`, ensure it does not overlap an optional C string input, clear
/// `*out_json = NULL`, and return the validated optional UTF-8 `&str`.
///
/// # Safety
/// - `out_json` must be writable when non-null and aligned.
/// - `arg` must be a valid immutable NUL-terminated C string when non-null.
pub(crate) unsafe fn prepare_out_and_opt_cstr<'a>(
    out_json: *mut *mut c_char,
    arg: *const c_char,
    arg_name: &str,
) -> Result<Option<&'a str>, FfiError> {
    let out_addr = validate_out_ptr(out_json, "out_json")?;
    // SAFETY: Caller guarantees `arg` is a valid NUL-terminated C string if non-null.
    let raw = unsafe { borrow_opt_raw_cstr(arg) };
    if let Some((_cs, a_addr, a_len)) = raw {
        ensure_no_overlap(
            out_addr,
            size_of::<*mut c_char>(),
            "out_json",
            a_addr,
            a_len,
            arg_name,
        )?;
    }
    // SAFETY: `out_json` is validated and verified non-overlapping with `arg`.
    unsafe { clear_out_string(out_json) };
    match raw {
        Some((cs, _addr, _len)) => validate_cstr_utf8(cs, arg_name).map(Some),
        None => Ok(None),
    }
}

/// Monotonically enable (`forbid == 1`) or assert (`forbid == 0`) the `--no-decompile` policy on
/// `handle` (both direct FFI calls and its shared MCP server).
///
/// Rejects values other than `0` or `1`, and rejects downgrading `1 -> 0` with
/// `GNDLI_ERR_INVALID_ARG`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_session_set_no_decompile(handle: u64, forbid: i32) -> i32 {
    ffi_try(|| {
        let flag = match forbid {
            0 => false,
            1 => true,
            other => {
                return Err(FfiError::invalid_arg(format!(
                    "invalid `forbid` value {other} (expected 0 or 1)"
                )));
            }
        };
        with_session(handle, |sess| sess.set_no_decompile(flag))
    })
}

/// Monotonically set the process-wide global sandbox mode latch across all `gndli-ffi` handles
/// (`0` = `GNDLI_SANDBOX_STANDARD`, `1` = `GNDLI_SANDBOX_SECURE`).
///
/// Rejects values other than `0` or `1`, and rejects downgrading `1 -> 0` with
/// `GNDLI_ERR_INVALID_ARG`. Once latched to `Secure`, JIT activation on standalone emulator,
/// machine, and world handles is denied with `GNDLI_ERR_POLICY_DENIED`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_set_global_sandbox_mode(mode: u32) -> i32 {
    ffi_try(|| {
        let parsed = parse_sandbox_mode(mode)?;
        set_global_sandbox_mode(parsed)
    })
}

/// Return the current process-wide global sandbox mode (`GNDLI_SANDBOX_STANDARD` = `0`,
/// `GNDLI_SANDBOX_SECURE` = `1`). Fails closed to `GNDLI_SANDBOX_SECURE` on internal panic.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_get_global_sandbox_mode() -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        sandbox_mode_to_u32(global_sandbox_mode())
    }))
    .unwrap_or(SANDBOX_SECURE_U32)
}

/// Monotonically set the execution sandbox mode on `handle` (both direct FFI calls and its
/// shared MCP server): `0` = `GNDLI_SANDBOX_STANDARD`, `1` = `GNDLI_SANDBOX_SECURE`.
///
/// Rejects values other than `0` or `1`, and rejects downgrading `1 -> 0` with
/// `GNDLI_ERR_INVALID_ARG`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_session_set_sandbox_mode(handle: u64, mode: u32) -> i32 {
    ffi_try(|| {
        let parsed = parse_sandbox_mode(mode)?;
        with_session(handle, |sess| sess.set_sandbox_mode(parsed))
    })
}

/// Format `target` (function name or address) as `"raw"`, `"opt"`, or `"pcode"` (`NULL` defaults
/// to `"opt"`) and write JSON to `*out_json`. Allowed under `--no-decompile`.
///
/// # Safety
/// - `target` must be a non-null pointer to a valid NUL-terminated UTF-8 string.
/// - If `mode` is non-null, it must point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `target` or `mode`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_format_ir_json(
    handle: u64,
    target: *const c_char,
    mode: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `target` is a valid NUL-terminated string if non-null.
        let raw_target = unsafe { borrow_opt_raw_cstr(target) };
        // SAFETY: Caller guarantees `mode` is a valid NUL-terminated string if non-null.
        let raw_mode = unsafe { borrow_opt_raw_cstr(mode) };
        if let Some((_cs, t_addr, t_len)) = raw_target {
            ensure_no_overlap(out_addr, out_size, "out_json", t_addr, t_len, "target")?;
        }
        if let Some((_cs, m_addr, m_len)) = raw_mode {
            ensure_no_overlap(out_addr, out_size, "out_json", m_addr, m_len, "mode")?;
        }
        // SAFETY: `out_json` is validated and non-overlapping with `target` and `mode`.
        unsafe { clear_out_string(out_json) };
        let (target_cs, _t_addr, _t_len) =
            raw_target.ok_or_else(|| FfiError::null_pointer("target"))?;
        let target_str = validate_cstr_utf8(target_cs, "target")?;
        let mode_str = match raw_mode {
            Some((cs, _m_addr, _m_len)) => validate_cstr_utf8(cs, "mode")?,
            None => "opt",
        };
        let json = with_session(handle, |sess| sess.format_ir_json(target_str, mode_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Diff two loaded sessions (`handle_a` vs `handle_b`) using the `BSim` cascade (default) or
/// `"fast"` mode (via optional `opts_json`), writing JSON to `*out_json`.
///
/// # Safety
/// - If `opts_json` is non-null, it must point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_diff_bsim_json(
    handle_a: u64,
    handle_b: u64,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `opts_json` preconditions.
        let opts_str = unsafe { prepare_out_and_opt_cstr(out_json, opts_json, "opts_json") }?;
        let sess_a = with_session(handle_a, |s| Ok(s.shared_session()))?;
        let sess_b = if handle_a == handle_b {
            Arc::clone(&sess_a)
        } else {
            with_session(handle_b, |s| Ok(s.shared_session()))?
        };
        let json = diff_sessions_json(sess_a, sess_b, opts_str)?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Plan or atomically apply `v1 -> v2` knowledge migration from `old_handle` into `new_handle`,
/// writing JSON (containing `plan` and optional `applied`) to `*out_json`.
///
/// Rejects `old_handle == new_handle` with `GNDLI_ERR_INVALID_ARG`.
///
/// # Safety
/// - If `opts_json` is non-null, it must point to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_apply_migration_json(
    old_handle: u64,
    new_handle: u64,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `opts_json` preconditions.
        let opts_str = unsafe { prepare_out_and_opt_cstr(out_json, opts_json, "opts_json") }?;
        if old_handle == new_handle && old_handle != INVALID_HANDLE {
            return Err(FfiError::invalid_arg(
                "`old_handle` and `new_handle` must refer to distinct sessions",
            ));
        }
        let old_sess = with_session(old_handle, |s| Ok(s.shared_session()))?;
        let new_sess = with_session(new_handle, |s| Ok(s.shared_session()))?;
        let json = migrate_sessions_json(old_sess, new_sess, opts_str)?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Invoke `cb` for every function in `handle` in deterministic `(entry, id)` order.
///
/// Functions are snapshotted before releasing the session lock so `cb` may safely call read-only
/// `gndli_*` APIs on `handle` without deadlocking. Returning `0` continues iteration; any
/// non-zero `i32` stops iteration immediately and is returned verbatim.
///
/// # Safety
/// - `cb` must be a valid C function pointer following the [`GndliFuncCallback`] signature when
///   `Some` (passing `NULL` cleanly returns `GNDLI_ERR_NULL_POINTER`).
/// - If `out_visited` is non-null, it must be aligned and valid for writes of `usize`.
/// - `name` passed to `cb` is valid only for the duration of that callback invocation.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_for_each_function(
    handle: u64,
    cb: Option<GndliFuncCallback>,
    user_data: *mut c_void,
    out_visited: *mut usize,
) -> i32 {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if !out_visited.is_null() {
            if let Err(err) = validate_out_ptr(out_visited, "out_visited") {
                set_last_error(&err.message);
                return err.status.as_i32();
            }
            // SAFETY: `out_visited` passed validation and caller guarantees it is writable.
            unsafe { write_out_usize(out_visited, 0) };
        }
        let Some(callback) = cb else {
            let err = FfiError::null_pointer("cb");
            set_last_error(&err.message);
            return err.status.as_i32();
        };
        let funcs = match with_session(handle, |sess| sess.snapshot_functions()) {
            Ok(list) => list,
            Err(err) => {
                set_last_error(&err.message);
                return err.status.as_i32();
            }
        };
        let mut visited = 0usize;
        for func in funcs {
            let sanitized = if func.name.as_bytes().contains(&0) {
                func.name.replace('\0', "?")
            } else {
                func.name
            };
            let c_name = CString::new(sanitized).unwrap_or_default();
            // SAFETY: Caller guarantees `callback` is valid for these arguments and does not
            // retain `c_name.as_ptr()` past the call.
            let rc =
                unsafe { callback(func.id, func.entry, func.size, c_name.as_ptr(), user_data) };
            visited += 1;
            if rc != 0 {
                if !out_visited.is_null() {
                    // SAFETY: `out_visited` passed validation above.
                    unsafe { write_out_usize(out_visited, visited) };
                }
                return rc;
            }
        }
        if !out_visited.is_null() {
            // SAFETY: `out_visited` passed validation above.
            unsafe { write_out_usize(out_visited, visited) };
        }
        GndliStatus::Ok.as_i32()
    }));
    match outcome {
        Ok(rc) => rc,
        Err(_payload) => {
            set_last_error("internal panic caught in gndli_for_each_function");
            GndliStatus::Panic.as_i32()
        }
    }
}

/// Dispatch a single JSON-RPC 2.0 MCP v2 request on `handle` and write the JSON
/// response to `*out_json` (or `""` if the request is a notification).
///
/// # Safety
/// - `req_json` must be a non-null pointer to a valid NUL-terminated UTF-8 string.
/// - `out_json` must be non-null, aligned, writable, and must not overlap `req_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_mcp_dispatch_json(
    handle: u64,
    req_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        // SAFETY: Caller satisfies `out_json` and `req_json` preconditions.
        let req_str = unsafe { prepare_out_and_req_cstr(out_json, req_json, "req_json") }?;
        let json = with_session(handle, |sess| sess.mcp_dispatch_json(req_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}
