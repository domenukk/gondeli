// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exported C11 ABI entry points for standalone Keystone-style two-tier `Assembler` handles
//! (`gndli_asm_*`).

use std::ffi::c_char;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use gndli_agent::gndli_sleigh::{Assembler, CompiledIsa, DisasmMode, SleighError};
use gndli_core::ArchId;

use crate::MAX_FFI_BYTES;
use crate::api::map_handle_error;
use crate::emu_support::{load_sdk_isa_cached, parse_disasm_mode};
use crate::error::{FfiError, ffi_try};
use crate::marshal::{
    borrow_opt_raw_cstr, ensure_no_overlap, ranges_overlap, read_bytes_arg, validate_cstr_utf8,
    validate_out_ptr, write_out_bytes, write_out_u64, write_out_usize,
};
use crate::ptr_guard::{GndliHandle, HandleKind, HandleTable, INVALID_HANDLE};
use crate::world_api::validate_probe_out_buf;

static ASM_TABLE: Mutex<HandleTable<Arc<Mutex<Assembler>>>> =
    Mutex::new(HandleTable::new(HandleKind::Assembler));

fn with_asm<R, F>(handle: GndliHandle, f: F) -> Result<R, FfiError>
where
    F: FnOnce(&mut Assembler) -> Result<R, FfiError>,
{
    let arc = {
        let tbl = ASM_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global assembler table lock poisoned"))?;
        tbl.get(handle).cloned().map_err(map_handle_error)?
    };
    let mut guard = arc
        .lock()
        .map_err(|_p| FfiError::panic_error("assembler mutex poisoned; free and recreate"))?;
    f(&mut guard)
}

fn insert_asm(asm: Assembler, out_handle: *mut u64) -> Result<(), FfiError> {
    let arc = Arc::new(Mutex::new(asm));
    let handle = {
        let mut tbl = ASM_TABLE
            .lock()
            .map_err(|_p| FfiError::panic_error("global assembler table lock poisoned"))?;
        tbl.insert(arc).map_err(map_handle_error)?
    };
    // SAFETY: Caller validated `out_handle` is aligned, writable, and non-overlapping.
    unsafe { write_out_u64(out_handle, handle) };
    Ok(())
}

fn validate_mode_conflicts(mode: DisasmMode) -> Result<(), FfiError> {
    if mode.contains(DisasmMode::LITTLE_ENDIAN | DisasmMode::BIG_ENDIAN) {
        return Err(FfiError::invalid_arg(
            "cannot combine LITTLE_ENDIAN and BIG_ENDIAN in mode",
        ));
    }
    if mode.contains(DisasmMode::ARM | DisasmMode::THUMB) {
        return Err(FfiError::invalid_arg(
            "cannot combine ARM and THUMB in mode",
        ));
    }
    let width_bits = mode & (DisasmMode::MODE16 | DisasmMode::MODE32 | DisasmMode::MODE64);
    if width_bits.bits().count_ones() > 1 {
        return Err(FfiError::invalid_arg(
            "cannot combine multiple of MODE16, MODE32, and MODE64 in mode",
        ));
    }
    Ok(())
}

fn parse_tier1_arch(raw: &str) -> Result<ArchId, FfiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "x86" | "i386" | "i686" | "ia32" => Ok(ArchId::X86),
        "x86_64" | "x64" | "amd64" | "x86-64" => Ok(ArchId::X86_64),
        "aarch64" | "arm64" => Ok(ArchId::Aarch64),
        "arm" | "arm32" | "armv7" | "armv8" => Ok(ArchId::Arm),
        "thumb" | "thumb2" => Ok(ArchId::Thumb),
        "riscv32" | "rv32" | "rv32gc" => Ok(ArchId::Riscv32),
        "riscv64" | "rv64" | "rv64gc" => Ok(ArchId::Riscv64),
        other => Err(FfiError::invalid_arg(format!(
            "unsupported Tier-1 arch `{other}`; pass `sleigh_dir` or `.gisa` for SLEIGH-backed assembly"
        ))),
    }
}

fn map_sleigh_asm_mode_err(err: SleighError) -> FfiError {
    match err {
        SleighError::InvalidContextField { .. } | SleighError::UnsupportedSpec(_) => {
            FfiError::invalid_arg(err.to_string())
        }
        other => FfiError::runtime_error(other.to_string()),
    }
}

/// Create a standalone two-tier assembler handle.
///
/// When `sleigh_dir` is non-NULL and non-empty, loads the SLEIGH ISA for `arch_or_lang`
/// (enabling Tier-1 fast encoders + Tier-2 inverse SLEIGH assembly across all 137+ ISAs with
/// round-trip verification). When `sleigh_dir` is NULL or empty, constructs a zero-`.sla`
/// Tier-1 assembler for `x86`, `x86_64`, `aarch64`, `arm`, `thumb`, `riscv32`, or `riscv64`.
///
/// # Safety
/// - `arch_or_lang` must be a valid NUL-terminated UTF-8 string.
/// - `sleigh_dir` and `cache_dir` may be NULL or valid NUL-terminated UTF-8 strings.
/// - `out_handle` must be non-null, aligned, writable, and disjoint from all input strings.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_asm_new(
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
        let (arch_cs, _aa, _al) = arch_raw.ok_or_else(|| FfiError::null_pointer("arch_or_lang"))?;
        let arch = validate_cstr_utf8(arch_cs, "arch_or_lang")?;
        let sd = match sd_raw {
            Some((cs, _a, _l)) => {
                let s = validate_cstr_utf8(cs, "sleigh_dir")?;
                if s.trim().is_empty() { None } else { Some(s) }
            }
            None => None,
        };
        let cd = match cd_raw {
            Some((cs, _a, _l)) => Some(validate_cstr_utf8(cs, "cache_dir")?),
            None => None,
        };
        let explicit_mode = parse_disasm_mode(mode)?;
        validate_mode_conflicts(explicit_mode)?;

        let asm = if let Some(sleigh_path) = sd {
            let cached = load_sdk_isa_cached(sleigh_path, cd, arch)?;
            let mut a = Assembler::with_isa(cached.isa).map_err(map_sleigh_asm_mode_err)?;
            let init_mode = if !explicit_mode.is_empty() {
                explicit_mode
            } else {
                cached.initial_mode
            };
            if !init_mode.is_empty() {
                a.set_mode(init_mode).map_err(map_sleigh_asm_mode_err)?;
            }
            a
        } else {
            let t1_arch = parse_tier1_arch(arch)?;
            let mut a = Assembler::new(t1_arch);
            if !explicit_mode.is_empty() {
                if explicit_mode.contains(DisasmMode::BIG_ENDIAN) {
                    return Err(FfiError::invalid_arg(
                        "big-endian assembly requires `sleigh_dir` or `.gisa`",
                    ));
                }
                a.set_mode(explicit_mode).map_err(map_sleigh_asm_mode_err)?;
            }
            a
        };
        let _active_mode = asm.mode();
        insert_asm(asm, out_handle)
    })
}

/// Create a standalone ISA-backed assembler directly from a precompiled `.gisa` byte archive.
///
/// # Safety
/// - `data` must be non-null and valid for reads of `len` bytes (`<= MAX_FFI_BYTES`).
/// - `out_handle` must be non-null, aligned, writable, and disjoint from `data`.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_asm_new_gisa(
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
        validate_mode_conflicts(parsed_mode)?;
        let isa = CompiledIsa::from_bytes(bytes)
            .map_err(|err| FfiError::parse_error(format!("invalid .gisa archive: {err}")))?;
        let mut asm = Assembler::with_isa(Arc::new(isa)).map_err(map_sleigh_asm_mode_err)?;
        if !parsed_mode.is_empty() {
            asm.set_mode(parsed_mode).map_err(map_sleigh_asm_mode_err)?;
        }
        insert_asm(asm, out_handle)
    })
}

/// Destroy a standalone assembler handle and invalidate it.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub extern "C" fn gndli_asm_free(handle: u64) -> i32 {
    ffi_try(|| {
        let removed = {
            let mut tbl = ASM_TABLE
                .lock()
                .map_err(|_p| FfiError::panic_error("global assembler table lock poisoned"))?;
            tbl.remove(handle).map_err(map_handle_error)?
        };
        drop(removed);
        Ok(())
    })
}

/// Assemble multi-statement source `asm_str` at `addr` using the two-call probe/copy pattern.
///
/// Pass `out_buf == NULL && buf_cap == 0` to probe the required byte length into `*out_len`
/// (and optional `*out_stmt_count`) without copying. If `buf_cap < *out_len`, returns
/// `GNDLI_ERR_INVALID_ARG` while preserving `*out_len` and `*out_stmt_count`.
///
/// # Safety
/// - `asm_str` must be a valid NUL-terminated UTF-8 string.
/// - `out_len` must be non-null, aligned, writable, and disjoint from all other buffers.
/// - `out_stmt_count` may be NULL; if non-null, must be aligned, writable, and disjoint.
/// - When `out_buf` is non-null, it must be valid for writes of `buf_cap` bytes and disjoint.
// SAFETY: Exported symbol name is unique to the `gndli_` C ABI namespace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gndli_asm_assemble(
    handle: u64,
    addr: u64,
    asm_str: *const c_char,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
    out_stmt_count: *mut usize,
) -> i32 {
    ffi_try(|| {
        let len_addr = validate_out_ptr(out_len, "out_len")?;
        let len_size = size_of::<usize>();
        let is_probe = validate_probe_out_buf(out_buf, buf_cap, len_addr)?;
        let count_addr = if !out_stmt_count.is_null() {
            let ca = validate_out_ptr(out_stmt_count, "out_stmt_count")?;
            ensure_no_overlap(
                ca,
                len_size,
                "out_stmt_count",
                len_addr,
                len_size,
                "out_len",
            )?;
            if !is_probe {
                ensure_no_overlap(
                    ca,
                    len_size,
                    "out_stmt_count",
                    out_buf.addr(),
                    buf_cap,
                    "out_buf",
                )?;
            }
            Some(ca)
        } else {
            None
        };
        // SAFETY: Caller guarantees `asm_str` is a valid NUL-terminated C string when non-null.
        let raw_asm = unsafe { borrow_opt_raw_cstr(asm_str) };
        if let Some((_cs, a_addr, a_len)) = raw_asm {
            ensure_no_overlap(len_addr, len_size, "out_len", a_addr, a_len, "asm_str")?;
            if let Some(ca) = count_addr {
                ensure_no_overlap(ca, len_size, "out_stmt_count", a_addr, a_len, "asm_str")?;
            }
            if !is_probe {
                ensure_no_overlap(out_buf.addr(), buf_cap, "out_buf", a_addr, a_len, "asm_str")?;
            }
        }
        // SAFETY: `out_len` is validated and disjoint from all other buffers.
        unsafe { write_out_usize(out_len, 0) };
        if !out_stmt_count.is_null() {
            // SAFETY: `out_stmt_count` is validated and disjoint from all other buffers.
            unsafe { write_out_usize(out_stmt_count, 0) };
        }
        let (asm_cs, _a, _l) = raw_asm.ok_or_else(|| FfiError::null_pointer("asm_str"))?;
        let src = validate_cstr_utf8(asm_cs, "asm_str")?;
        let code = with_asm(handle, |a| {
            a.assemble(addr, src)
                .map_err(|err| FfiError::parse_error(err.to_string()))
        })?;
        if code.bytes.len() > MAX_FFI_BYTES {
            return Err(FfiError::too_large(format!(
                "assembled output size {} exceeds MAX_FFI_BYTES ({MAX_FFI_BYTES})",
                code.bytes.len()
            )));
        }
        // SAFETY: `out_len` is validated and writable.
        unsafe { write_out_usize(out_len, code.bytes.len()) };
        if !out_stmt_count.is_null() {
            // SAFETY: `out_stmt_count` is validated and writable.
            unsafe { write_out_usize(out_stmt_count, code.statement_count) };
        }
        if is_probe {
            return Ok(());
        }
        if buf_cap < code.bytes.len() {
            return Err(FfiError::invalid_arg(format!(
                "output buffer capacity {buf_cap} is smaller than assembled size {} bytes",
                code.bytes.len()
            )));
        }
        // SAFETY: `out_buf` is non-null, disjoint, and `buf_cap >= code.bytes.len()`.
        let wrote = unsafe { write_out_bytes(out_buf, buf_cap, &code.bytes, "out_buf") }?;
        debug_assert_eq!(wrote, code.bytes.len());
        Ok(())
    })
}
