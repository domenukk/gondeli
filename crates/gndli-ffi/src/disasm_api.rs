// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exported C11 ABI entry points for standalone Capstone-style `Disassembler` handles
//! (`gndli_disasm_*`).

use std::ffi::c_char;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use gndli_agent::gndli_sleigh::{
    DisasmMode, DisasmOptions, DisasmSyntax, Disassembler, SleighError,
};

use crate::api::map_handle_error;
use crate::dto::{FfiDisasmBytesResponse, FfiDisasmOptions, encode_dto, parse_opt_dto};
use crate::emu_support::{load_sdk_isa_cached, parse_disasm_mode};
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, ranges_overlap, read_bytes_arg,
    validate_cstr_utf8, validate_out_ptr, write_out_string, write_out_u64,
};
use crate::ptr_guard::{GndliHandle, HandleKind, HandleTable, INVALID_HANDLE};

static DISASM_TABLE: Mutex<HandleTable<Arc<Mutex<Disassembler>>>> =
    Mutex::new(HandleTable::new(HandleKind::Disassembler));

fn with_disasm<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut Disassembler) -> Result<R, FfiError>,
{
    let arc = {
        let tbl = DISASM_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global disassembler table lock poisoned"))?;
        tbl.get(handle).cloned().map_err(map_handle_error)?
    };
    let mut guard = arc
        .lock()
        .map_err(|_p| FfiError::panic_error("disassembler mutex poisoned; free and recreate"))?;
    f(&mut guard)
}

fn insert_disasm(disasm: Disassembler, out_handle: *mut u64) -> Result<(), FfiError> {
    let arc = Arc::new(Mutex::new(disasm));
    let handle = {
        let mut tbl = DISASM_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global disassembler table lock poisoned"))?;
        tbl.insert(arc).map_err(map_handle_error)?
    };
    // SAFETY: Caller validated `out_handle` is aligned, writable, and non-overlapping.
    unsafe { write_out_u64(out_handle, handle) };
    Ok(())
}

fn map_sleigh_mode_error(err: SleighError) -> FfiError {
    match err {
        SleighError::InvalidContextField { .. } => FfiError::invalid_arg(err.to_string()),
        other => FfiError::runtime_error(other.to_string()),
    }
}

fn map_sleigh_disasm_error(err: SleighError) -> FfiError {
    match err {
        SleighError::InvalidContextField { .. } => FfiError::invalid_arg(err.to_string()),
        SleighError::NoMatch { .. } | SleighError::IncompleteDelaySlot { .. } => {
            FfiError::parse_error(err.to_string())
        }
        other => FfiError::runtime_error(other.to_string()),
    }
}

fn parse_syntax(raw: Option<&str>) -> Result<DisasmSyntax, FfiError> {
    let Some(text) = raw else {
        return Ok(DisasmSyntax::Sleigh);
    };
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "sleigh" => Ok(DisasmSyntax::Sleigh),
        "intel" => Ok(DisasmSyntax::Intel),
        "att" | "at&t" => Ok(DisasmSyntax::Att),
        other => Err(FfiError::invalid_arg(format!(
            "unsupported syntax `{other}` (expected sleigh, intel, or att)"
        ))),
    }
}

/// Create a standalone Capstone-style disassembler from a SLEIGH processor directory and
/// language ID (or short alias such as `"x86_64"`, `"aarch64"`, `"thumb"`, `"mips32"`).
///
/// # Safety
/// - `sleigh_dir` and `arch_or_lang` must be valid NUL-terminated UTF-8 strings.
/// - `cache_dir` may be NULL or a valid NUL-terminated UTF-8 string.
/// - `out_handle` must be non-null, aligned, writable, and disjoint from all input strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_disasm_new(
    sleigh_dir: *const c_char,
    cache_dir: *const c_char,
    arch_or_lang: *const c_char,
    mode: u32,
    out_handle: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_handle, "out_handle")?;
        let out_size = size_of::<u64>();
        // SAFETY: Caller guarantees valid NUL-terminated C strings if non-null.
        let sd_raw = unsafe { borrow_opt_raw_cstr(sleigh_dir) };
        // SAFETY: Caller guarantees valid NUL-terminated C string if non-null.
        let cd_raw = unsafe { borrow_opt_raw_cstr(cache_dir) };
        // SAFETY: Caller guarantees valid NUL-terminated C string if non-null.
        let arch_raw = unsafe { borrow_opt_raw_cstr(arch_or_lang) };
        if let Some((_cs, a, l)) = sd_raw {
            ensure_no_overlap(out_addr, out_size, "out_handle", a, l, "sleigh_dir")?;
        }
        if let Some((_cs, a, l)) = cd_raw {
            ensure_no_overlap(out_addr, out_size, "out_handle", a, l, "cache_dir")?;
        }
        if let Some((_cs, a, l)) = arch_raw {
            ensure_no_overlap(out_addr, out_size, "out_handle", a, l, "arch_or_lang")?;
        }
        // SAFETY: `out_handle` is validated and disjoint from all inputs.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        let (sd_cs, _sa, _sl) = sd_raw.ok_or_else(|| FfiError::null_pointer("sleigh_dir"))?;
        let (arch_cs, _aa, _al) = arch_raw.ok_or_else(|| FfiError::null_pointer("arch_or_lang"))?;
        let sd = validate_cstr_utf8(sd_cs, "sleigh_dir")?;
        let arch = validate_cstr_utf8(arch_cs, "arch_or_lang")?;
        let cd = match cd_raw {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "cache_dir")?),
            None => None,
        };
        let explicit_mode = parse_disasm_mode(mode)?;
        let cached = load_sdk_isa_cached(sd, cd, arch)?;
        let mut dis = Disassembler::new(cached.isa);
        let init_mode = if !explicit_mode.is_empty() {
            explicit_mode
        } else {
            cached.initial_mode
        };
        if !init_mode.is_empty() {
            dis.set_mode(init_mode).map_err(map_sleigh_mode_error)?;
        }
        insert_disasm(dis, out_handle)
    })
}

/// Create a standalone disassembler directly from a precompiled `.gisa` byte archive.
///
/// # Safety
/// - `data` must be non-null and valid for reads of `len` bytes (`<= MAX_FFI_BYTES`).
/// - `out_handle` must be non-null, aligned, writable, and disjoint from `data`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_disasm_new_gisa(
    data: *const u8,
    len: usize,
    mode: u32,
    out_handle: *mut u64,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_handle, "out_handle")?;
        let out_size = size_of::<u64>();
        let overlaps = !data.is_null() && ranges_overlap(out_addr, out_size, data.addr(), len);
        // SAFETY: Caller guarantees `data[..len]` is readable when non-null and within cap.
        let bytes = match unsafe { read_bytes_arg(data, len, "data") } {
            Ok(b) => {
                if overlaps {
                    return Err(FfiError::invalid_arg(
                        "output pointer `out_handle` overlaps input argument `data`",
                    ));
                }
                b
            }
            Err(err) => {
                if !overlaps {
                    // SAFETY: `out_handle` is validated and disjoint from `data`.
                    unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
                }
                return Err(err);
            }
        };
        // SAFETY: `out_handle` is validated and disjoint from `data`.
        unsafe { write_out_u64(out_handle, INVALID_HANDLE) };
        let parsed_mode = parse_disasm_mode(mode)?;
        let mut dis = Disassembler::from_gisa(bytes)
            .map_err(|err| FfiError::parse_error(format!("invalid .gisa archive: {err}")))?;
        if !parsed_mode.is_empty() {
            dis.set_mode(parsed_mode).map_err(map_sleigh_mode_error)?;
        }
        insert_disasm(dis, out_handle)
    })
}

/// Destroy a standalone disassembler handle and invalidate it.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_disasm_free(handle: u64) -> i32 {
    ffi_try(|| {
        let removed = {
            let mut tbl = DISASM_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("global disassembler table lock poisoned"))?;
            tbl.remove(handle).map_err(map_handle_error)?
        };
        drop(removed);
        Ok(())
    })
}

/// Update the active `GNDLI_DISASM_MODE_*` bitflags on a standalone disassembler handle.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_disasm_set_mode(handle: u64, mode: u32) -> i32 {
    ffi_try(|| {
        let parsed = parse_disasm_mode(mode)?;
        with_disasm(handle, |dis| {
            dis.set_mode(parsed).map_err(map_sleigh_mode_error)
        })
    })
}

/// Disassemble raw bytes `data[0..len]` starting at `addr` using optional JSON options
/// (`count`, `detail`, `include_pcode`, `syntax`, `skip_data`, `mode`, `lowercase`) and
/// write the serialized JSON instruction list to `*out_json`.
///
/// # Safety
/// - `data` must be non-null and valid for reads of `len` bytes (`<= MAX_FFI_BYTES`).
/// - `opts_json` may be NULL or a valid NUL-terminated UTF-8 JSON object string.
/// - `out_json` must be non-null, aligned, writable, and disjoint from `data` and `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_disasm_bytes_json(
    handle: u64,
    addr: u64,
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
        if let Some((_cs, a, l)) = raw_opts {
            ensure_no_overlap(out_addr, out_size, "out_json", a, l, "opts_json")?;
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
                    // SAFETY: `out_json` is validated and disjoint from `data` and `opts_json`.
                    unsafe { clear_out_string(out_json) };
                }
                return Err(err);
            }
        };
        // SAFETY: `out_json` is validated and disjoint from `data` and `opts_json`.
        unsafe { clear_out_string(out_json) };
        let opts_str = match raw_opts {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let parsed: FfiDisasmOptions = parse_opt_dto(opts_str, "opts_json")?;
        let syntax = parse_syntax(parsed.syntax.as_deref())?;
        let mode_override = match parsed.mode {
            Some(bits) => parse_disasm_mode(bits)?,
            None => DisasmMode::DEFAULT,
        };
        let dis_opts = DisasmOptions {
            count: parsed.count,
            detail: parsed.detail.unwrap_or(false),
            include_pcode: parsed.include_pcode.unwrap_or(false),
            syntax,
            skip_data: parsed.skip_data.unwrap_or(false),
            mode: mode_override,
            lowercase: parsed.lowercase.unwrap_or(false),
        };
        let insns = with_disasm(handle, |dis| {
            dis.disasm_bytes(addr, bytes, &dis_opts)
                .map_err(map_sleigh_disasm_error)
        })?;
        let text = encode_dto(&FfiDisasmBytesResponse {
            count: insns.len(),
            instructions: insns,
        })?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &text) }
    })
}
