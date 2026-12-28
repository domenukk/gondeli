// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exported C11 ABI entry points for masked-byte / nibble-wildcard binary pattern scanning
//! (`gndli_pattern_scan_*`).

use std::ffi::c_char;
use std::mem::size_of;

use gndli_agent::format_hex_addr;
use gndli_core::BytePattern;

use crate::api::with_session;
use crate::dto::{FfiBytePatternMatchItem, FfiPatternScanBytesResponse, encode_dto};
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, clear_out_string, ensure_no_overlap, ranges_overlap, read_bytes_arg,
    validate_cstr_utf8, validate_out_ptr, write_out_string,
};
use crate::session::{map_pattern_error, parse_scan_options};

/// Scan all eligible segments loaded in session `handle` for IDA/YARA-style masked-byte
/// `pattern` (e.g. `"48 89 ?? 4? c3"`) with optional JSON `opts_json`
/// (`executable_only`, `max_matches`, `align`) and write JSON results to `*out_json`.
///
/// # Safety
/// - `pattern` must be a non-null NUL-terminated UTF-8 string.
/// - `opts_json` may be NULL or a valid NUL-terminated UTF-8 JSON object string.
/// - `out_json` must be non-null, aligned, writable, and disjoint from `pattern` and `opts_json`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_pattern_scan_json(
    handle: u64,
    pattern: *const c_char,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `pattern` is a valid NUL-terminated C string if non-null.
        let pat_raw = unsafe { borrow_opt_raw_cstr(pattern) };
        // SAFETY: Caller guarantees `opts_json` is a valid NUL-terminated C string if non-null.
        let opts_raw = unsafe { borrow_opt_raw_cstr(opts_json) };
        if let Some((_cs, a, l)) = pat_raw {
            ensure_no_overlap(out_addr, out_size, "out_json", a, l, "pattern")?;
        }
        if let Some((_cs, a, l)) = opts_raw {
            ensure_no_overlap(out_addr, out_size, "out_json", a, l, "opts_json")?;
        }
        // SAFETY: `out_json` is validated and disjoint from `pattern` and `opts_json`.
        unsafe { clear_out_string(out_json) };
        let (pat_cs, _pa, _pl) = pat_raw.ok_or_else(|| FfiError::null_pointer("pattern"))?;
        let pat_str = validate_cstr_utf8(pat_cs, "pattern")?;
        let opts_str = match opts_raw {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let json = with_session(handle, |sess| sess.pattern_scan_json(pat_str, opts_str))?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &json) }
    })
}

/// Scan raw bytes `data[0..len]` (interpreted at virtual `base_addr`) for IDA/YARA-style
/// masked-byte `pattern` without requiring a loaded session, writing JSON matches to `*out_json`.
///
/// # Safety
/// - `data` must be non-null and valid for reads of `len` bytes (`<= MAX_FFI_BYTES`).
/// - `pattern` must be a non-null NUL-terminated UTF-8 string.
/// - `opts_json` may be NULL or a valid NUL-terminated UTF-8 JSON object string.
/// - `out_json` must be non-null, aligned, writable, and disjoint from all input arguments.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_pattern_scan_bytes_json(
    data: *const u8,
    len: usize,
    base_addr: u64,
    pattern: *const c_char,
    opts_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    ffi_try(|| {
        let out_addr = validate_out_ptr(out_json, "out_json")?;
        let out_size = size_of::<*mut c_char>();
        // SAFETY: Caller guarantees `pattern` is a valid NUL-terminated C string if non-null.
        let pat_raw = unsafe { borrow_opt_raw_cstr(pattern) };
        // SAFETY: Caller guarantees `opts_json` is a valid NUL-terminated C string if non-null.
        let opts_raw = unsafe { borrow_opt_raw_cstr(opts_json) };
        if let Some((_cs, a, l)) = pat_raw {
            ensure_no_overlap(out_addr, out_size, "out_json", a, l, "pattern")?;
        }
        if let Some((_cs, a, l)) = opts_raw {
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
                    // SAFETY: `out_json` is validated and disjoint from all inputs.
                    unsafe { clear_out_string(out_json) };
                }
                return Err(err);
            }
        };
        // SAFETY: `out_json` is validated and disjoint from all inputs.
        unsafe { clear_out_string(out_json) };
        let (pat_cs, _pa, _pl) = pat_raw.ok_or_else(|| FfiError::null_pointer("pattern"))?;
        let pat_str = validate_cstr_utf8(pat_cs, "pattern")?;
        let opts_str = match opts_raw {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "opts_json")?),
            None => None,
        };
        let compiled = BytePattern::parse(pat_str).map_err(map_pattern_error)?;
        let scan_opts = parse_scan_options(opts_str)?;
        let offsets = compiled.find_all_with_options(bytes, base_addr, scan_opts);
        let matches: Vec<FfiBytePatternMatchItem> = offsets
            .into_iter()
            .map(|offset| {
                let addr_u64 = base_addr.wrapping_add(offset as u64);
                FfiBytePatternMatchItem {
                    offset,
                    addr: format_hex_addr(addr_u64),
                    addr_u64,
                    len: compiled.len(),
                }
            })
            .collect();
        let text = encode_dto(&FfiPatternScanBytesResponse {
            count: matches.len(),
            pattern_len: compiled.len(),
            matches,
        })?;
        // SAFETY: `out_json` is validated, writable, and non-overlapping.
        unsafe { write_out_string(out_json, &text) }
    })
}
