//! Safe marshaling, pointer validation, and tracked C-string ownership helpers.

use std::ffi::{CStr, CString, c_char};
use std::sync::Mutex;

use crate::MAX_FFI_BYTES;
use crate::error::{FfiError, set_last_error};
use crate::ptr_guard::StringRegistry;

/// Global registry of live heap-allocated C strings returned by `gndli-ffi`.
static STRING_REGISTRY: Mutex<StringRegistry> = Mutex::new(StringRegistry::new());

/// Lock the global string registry, recovering safely if a prior panic poisoned it.
fn lock_string_registry() -> std::sync::MutexGuard<'static, StringRegistry> {
    match STRING_REGISTRY.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Return `true` if half-open byte intervals `[a_start, a_start + a_len)` and
/// `[b_start, b_start + b_len)` overlap. Empty intervals never overlap.
#[inline]
pub(crate) const fn ranges_overlap(
    a_start: usize,
    a_len: usize,
    b_start: usize,
    b_len: usize,
) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Validate a non-null, properly aligned, non-wrapping output pointer of type `T`.
///
/// Does not dereference `out`; callers must also verify non-overlap against any
/// input buffers before writing through the pointer.
pub(crate) fn validate_out_ptr<T>(out: *mut T, arg_name: &str) -> Result<usize, FfiError> {
    if out.is_null() {
        return Err(FfiError::null_pointer(arg_name));
    }
    if !out.is_aligned() {
        return Err(FfiError::invalid_arg(format!(
            "output pointer `{arg_name}` is not aligned to {} bytes",
            std::mem::align_of::<T>()
        )));
    }
    let addr = out.addr();
    let size = std::mem::size_of::<T>();
    if addr.checked_add(size).is_none() {
        return Err(FfiError::invalid_arg(format!(
            "output pointer `{arg_name}` wraps address space"
        )));
    }
    Ok(addr)
}

/// Verify that an output range `[out_addr, out_addr + out_len)` does not overlap
/// an input byte range `[in_addr, in_addr + in_len)`.
pub(crate) fn ensure_no_overlap(
    out_addr: usize,
    out_len: usize,
    out_name: &str,
    in_addr: usize,
    in_len: usize,
    in_name: &str,
) -> Result<(), FfiError> {
    if ranges_overlap(out_addr, out_len, in_addr, in_len) {
        return Err(FfiError::invalid_arg(format!(
            "output pointer `{out_name}` overlaps input argument `{in_name}`"
        )));
    }
    Ok(())
}

/// Validate and borrow a C byte buffer `(data, len)` as a Rust slice.
///
/// Rejects `len > MAX_FFI_BYTES`, `len > isize::MAX`, null `data`, and
/// address-space wraparound. When `len == 0` and `data` is non-null, returns
/// `&[]` without dereferencing `data`.
///
/// # Safety
/// If `len > 0`, `data` must be valid for reads of `len` contiguous bytes for
/// the lifetime `'a`, and those bytes must not be mutated during `'a`.
pub(crate) unsafe fn read_bytes_arg<'a>(
    data: *const u8,
    len: usize,
    arg_name: &str,
) -> Result<&'a [u8], FfiError> {
    if len > MAX_FFI_BYTES || len > isize::MAX as usize {
        return Err(FfiError::too_large(format!(
            "argument `{arg_name}` length {len} exceeds maximum {MAX_FFI_BYTES} bytes"
        )));
    }
    if data.is_null() {
        return Err(FfiError::null_pointer(arg_name));
    }
    if len == 0 {
        return Ok(&[]);
    }
    if data.addr().checked_add(len).is_none() {
        return Err(FfiError::too_large(format!(
            "argument `{arg_name}` range wraps address space"
        )));
    }
    // SAFETY: Caller guarantees `data` is valid for reads of `len` immutable bytes
    // for `'a`; we checked `data` is non-null, `len <= isize::MAX`, and `data + len`
    // does not wrap.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

/// Validate a non-null C string pointer's raw NUL-terminated span without checking UTF-8 yet.
///
/// # Safety
/// `ptr` must be non-null and point to a valid, immutable, NUL-terminated C string
/// readable for the lifetime `'a` within a single allocation not exceeding `isize::MAX`.
pub(crate) unsafe fn borrow_raw_cstr<'a>(ptr: *const c_char) -> (&'a CStr, usize, usize) {
    // SAFETY: Caller guarantees `ptr` is a valid non-null NUL-terminated C string for `'a`.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    (cstr, ptr.addr(), cstr.to_bytes_with_nul().len())
}

/// Validate byte length and UTF-8 encoding of a previously borrowed [`CStr`].
pub(crate) fn validate_cstr_utf8<'a>(cstr: &'a CStr, arg_name: &str) -> Result<&'a str, FfiError> {
    let bytes = cstr.to_bytes();
    if bytes.len() > MAX_FFI_BYTES {
        return Err(FfiError::too_large(format!(
            "string argument `{arg_name}` length {} exceeds maximum {MAX_FFI_BYTES} bytes",
            bytes.len()
        )));
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(err) => Err(FfiError::invalid_utf8(arg_name, &err.to_string())),
    }
}

/// Validate and borrow a required NUL-terminated UTF-8 C string, returning both
/// the `&str` and its raw byte span including the trailing NUL terminator.
///
/// # Safety
/// If non-null, `ptr` must point to a valid, immutable, NUL-terminated C string
/// readable for the lifetime `'a` within a single allocation not exceeding `isize::MAX`.
pub(crate) unsafe fn read_required_cstr<'a>(
    ptr: *const c_char,
    arg_name: &str,
) -> Result<(&'a str, usize, usize), FfiError> {
    if ptr.is_null() {
        return Err(FfiError::null_pointer(arg_name));
    }
    // SAFETY: `ptr` is non-null and satisfies caller's C string precondition.
    let (cstr, addr, span) = unsafe { borrow_raw_cstr(ptr) };
    let text = validate_cstr_utf8(cstr, arg_name)?;
    Ok((text, addr, span))
}

/// Borrow an optional C string's raw NUL-terminated span (`NULL` -> `None`).
///
/// # Safety
/// If non-null, `ptr` must satisfy [`borrow_raw_cstr`].
pub(crate) unsafe fn borrow_opt_raw_cstr<'a>(
    ptr: *const c_char,
) -> Option<(&'a CStr, usize, usize)> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is non-null and satisfies caller's C string precondition.
    Some(unsafe { borrow_raw_cstr(ptr) })
}

/// Allocate a NUL-terminated heap C string and register its address in `STRING_REGISTRY`.
pub(crate) fn alloc_c_string(text: &str) -> Result<*mut c_char, FfiError> {
    let cstr = match CString::new(text) {
        Ok(cs) => cs,
        Err(err) => {
            return Err(FfiError::runtime_error(format!(
                "output string contains interior NUL byte at offset {}",
                err.nul_position()
            )));
        }
    };
    let ptr = cstr.into_raw();
    let addr = ptr.addr();
    let inserted = {
        let mut reg = lock_string_registry();
        reg.register(addr)
    };
    if !inserted {
        // SAFETY: `ptr` was just produced by `CString::into_raw` and failed to
        // register, so this call owns it uniquely and must reclaim it immediately.
        let reclaimed = unsafe { CString::from_raw(ptr) };
        drop(reclaimed);
        return Err(FfiError::runtime_error(
            "failed to register allocated output string",
        ));
    }
    Ok(ptr)
}

/// Safely free a string allocated by [`alloc_c_string`].
///
/// Passing null is a silent no-op. Double-freeing or passing any untracked or
/// foreign pointer is a safe no-op that records a diagnostic via `set_last_error`.
pub(crate) fn free_tracked_string(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    let addr = s.addr();
    let owned = {
        let mut reg = lock_string_registry();
        reg.unregister(addr)
    };
    if owned {
        // SAFETY: `addr` was registered exclusively from `CString::into_raw` in
        // `alloc_c_string` and atomically removed above prior to reclamation, so
        // `s` carries valid provenance, is uniquely owned, and cannot be freed twice.
        let reclaimed = unsafe { CString::from_raw(s) };
        drop(reclaimed);
    } else {
        set_last_error("gndli_string_free called with unknown, already-freed, or foreign pointer");
    }
}

/// Copy `src` into a caller-supplied output byte buffer `(out, cap)` using checked bounds,
/// overflow, and non-overlap validation followed by [`std::ptr::copy_nonoverlapping`].
///
/// # Safety
/// If `cap > 0`, `out` must be valid for writes of `cap` contiguous bytes.
pub(crate) unsafe fn write_out_bytes(
    out: *mut u8,
    cap: usize,
    src: &[u8],
    arg_name: &str,
) -> Result<usize, FfiError> {
    if cap > MAX_FFI_BYTES || cap > isize::MAX as usize {
        return Err(FfiError::too_large(format!(
            "output buffer `{arg_name}` capacity {cap} exceeds maximum {MAX_FFI_BYTES} bytes"
        )));
    }
    if out.is_null() {
        return Err(FfiError::null_pointer(arg_name));
    }
    let out_addr = out.addr();
    if out_addr.checked_add(cap).is_none() {
        return Err(FfiError::invalid_arg(format!(
            "output buffer `{arg_name}` wraps address space"
        )));
    }
    if src.len() > cap {
        return Err(FfiError::too_large(format!(
            "output buffer `{arg_name}` capacity {cap} is smaller than required {} bytes",
            src.len()
        )));
    }
    ensure_no_overlap(
        out_addr,
        cap,
        arg_name,
        src.as_ptr().addr(),
        src.len(),
        "src",
    )?;
    if !src.is_empty() {
        // SAFETY: `out` is non-null, non-wrapping, does not overlap `src`, and caller guarantees
        // `cap >= src.len()` writable contiguous bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), out, src.len());
        }
    }
    Ok(src.len())
}

/// Write a newly allocated tracked C string to a pre-validated output slot.
///
/// # Safety
/// `out_json` must have been validated with [`validate_out_ptr`], must be valid
/// for writes of `*mut c_char`, and must not alias any live reference.
pub(crate) unsafe fn write_out_string(
    out_json: *mut *mut c_char,
    text: &str,
) -> Result<(), FfiError> {
    let ptr = alloc_c_string(text)?;
    // SAFETY: Caller guarantees `out_json` is non-null, aligned, writable, and non-aliasing;
    // `copy_nonoverlapping` preserves strict pointer provenance of `ptr`.
    unsafe {
        std::ptr::copy_nonoverlapping(&raw const ptr, out_json, 1);
    }
    Ok(())
}

/// Initialize a pre-validated `out_json` slot to `NULL` so callers see a clean
/// sentinel even if a subsequent step returns an error.
///
/// # Safety
/// `out_json` must have been validated with [`validate_out_ptr`], must be valid
/// for writes of `*mut c_char`, and must not overlap any input buffer.
pub(crate) unsafe fn clear_out_string(out_json: *mut *mut c_char) {
    let null: *mut c_char = std::ptr::null_mut();
    // SAFETY: Caller guarantees `out_json` is non-null, aligned, writable, and non-aliasing.
    unsafe {
        std::ptr::copy_nonoverlapping(&raw const null, out_json, 1);
    }
}

/// Write a `u64` value to a pre-validated output slot via [`write_out_bytes`].
///
/// # Safety
/// `out_val` must have been validated with [`validate_out_ptr`], must be valid
/// for writes of `u64`, and must not alias any live reference.
pub(crate) unsafe fn write_out_u64(out_val: *mut u64, value: u64) {
    let bytes = value.to_ne_bytes();
    // SAFETY: Caller guarantees `out_val` is non-null, aligned, writable for `size_of::<u64>()`,
    // and non-aliasing with the stack-local `bytes` array.
    let wrote = unsafe { write_out_bytes(out_val.cast::<u8>(), bytes.len(), &bytes, "out_u64") };
    debug_assert_eq!(wrote, Ok(bytes.len()));
}

/// Write a `u32` value to a pre-validated output slot via [`write_out_bytes`].
///
/// # Safety
/// `out_val` must have been validated with [`validate_out_ptr`], must be valid
/// for writes of `u32`, and must not alias any live reference.
pub(crate) unsafe fn write_out_u32(out_val: *mut u32, value: u32) {
    let bytes = value.to_ne_bytes();
    // SAFETY: Caller guarantees `out_val` is non-null, aligned, writable for `size_of::<u32>()`,
    // and non-aliasing with the stack-local `bytes` array.
    let wrote = unsafe { write_out_bytes(out_val.cast::<u8>(), bytes.len(), &bytes, "out_u32") };
    debug_assert_eq!(wrote, Ok(bytes.len()));
}

/// Write a `usize` value to a pre-validated output slot via [`write_out_bytes`].
///
/// # Safety
/// `out_val` must have been validated with [`validate_out_ptr`], must be valid
/// for writes of `usize`, and must not alias any live reference.
pub(crate) unsafe fn write_out_usize(out_val: *mut usize, value: usize) {
    let bytes = value.to_ne_bytes();
    // SAFETY: Caller guarantees `out_val` is non-null, aligned, writable for `size_of::<usize>()`,
    // and non-aliasing with the stack-local `bytes` array.
    let wrote = unsafe { write_out_bytes(out_val.cast::<u8>(), bytes.len(), &bytes, "out_usize") };
    debug_assert_eq!(wrote, Ok(bytes.len()));
}

/// Return the number of currently tracked live FFI strings (used for diagnostics/tests).
pub fn tracked_string_count() -> usize {
    lock_string_registry().len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{GndliStatus, clear_last_error, last_error_ptr};

    #[test]
    fn overlap_detection_edges() {
        assert!(!ranges_overlap(0x100, 0, 0x100, 8));
        assert!(!ranges_overlap(0x100, 8, 0x108, 8));
        assert!(!ranges_overlap(0x108, 8, 0x100, 8));
        assert!(ranges_overlap(0x100, 8, 0x107, 1));
        assert!(ranges_overlap(0x100, 8, 0x100, 8));
        assert!(ranges_overlap(0x104, 2, 0x100, 8));
    }

    #[test]
    fn validate_out_ptr_rejects_null_and_misaligned() {
        let null_ptr: *mut u64 = std::ptr::null_mut();
        assert_eq!(
            validate_out_ptr(null_ptr, "out").expect_err("null").status,
            GndliStatus::NullPointer
        );
        let unaligned: *mut u64 = std::ptr::without_provenance_mut(3);
        assert_eq!(
            validate_out_ptr(unaligned, "out")
                .expect_err("unaligned")
                .status,
            GndliStatus::InvalidArg
        );
    }

    #[test]
    fn read_bytes_and_cstr_validation() {
        let byte = 0x41u8;
        // SAFETY: `byte` is valid and `len` exceeds `MAX_FFI_BYTES` so it is not read.
        let err_max = unsafe { read_bytes_arg(&byte, usize::MAX, "data") }.expect_err("too large");
        assert_eq!(err_max.status, GndliStatus::TooLarge);

        // SAFETY: `len` exceeds `MAX_FFI_BYTES` so it is rejected before dereference.
        let err_300 =
            unsafe { read_bytes_arg(&byte, 300 * 1024 * 1024, "data") }.expect_err("300 MiB");
        assert_eq!(err_300.status, GndliStatus::TooLarge);

        // SAFETY: null pointer rejected before dereference.
        let err_null = unsafe { read_bytes_arg(std::ptr::null(), 0, "data") }.expect_err("null");
        assert_eq!(err_null.status, GndliStatus::NullPointer);

        // SAFETY: non-null with len=0 returns empty slice without reading.
        let empty = unsafe { read_bytes_arg(&byte, 0, "data") }.expect("empty ok");
        assert!(empty.is_empty());

        let bad_utf8: [u8; 2] = [0xff, 0x00];
        // SAFETY: NUL-terminated 2-byte array.
        let err_utf8 = unsafe { read_required_cstr(bad_utf8.as_ptr().cast::<c_char>(), "s") }
            .expect_err("bad utf8");
        assert_eq!(err_utf8.status, GndliStatus::InvalidUtf8);
    }

    #[test]
    fn tracked_string_double_free_and_forged_pointer_safe() {
        clear_last_error();
        let p = alloc_c_string("hello").expect("alloc");
        assert!(!p.is_null());
        assert!(alloc_c_string("a\0b").is_err());

        free_tracked_string(std::ptr::null_mut());
        free_tracked_string(p);
        // Double-free must be a harmless no-op recording an error.
        free_tracked_string(p);
        // SAFETY: `last_error_ptr` returns a valid NUL-terminated string in TLS.
        let msg = unsafe { CStr::from_ptr(last_error_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(msg.contains("unknown") || msg.contains("already-freed"));

        clear_last_error();
        let mut stack_byte: c_char = 0;
        free_tracked_string(&mut stack_byte);
        // SAFETY: `last_error_ptr` returns a valid NUL-terminated string in TLS.
        let msg2 = unsafe { CStr::from_ptr(last_error_ptr()) }
            .to_str()
            .expect("utf8");
        assert!(!msg2.is_empty());

        let forged: *mut c_char = std::ptr::without_provenance_mut(0xdead_beef);
        free_tracked_string(forged);
    }

    #[test]
    fn write_out_bytes_checks_bounds_null_and_overlap() {
        let mut buf = [0u8; 8];
        // SAFETY: `buf` is valid for 8 writable bytes and disjoint from `b"hello"`.
        let n = unsafe { write_out_bytes(buf.as_mut_ptr(), 8, b"hello", "buf") }.expect("ok");
        assert_eq!(n, 5);
        assert_eq!(&buf[..5], b"hello");

        // SAFETY: Rejected before dereference because `src.len() > cap`.
        let small = unsafe { write_out_bytes(buf.as_mut_ptr(), 2, b"hello", "buf") }
            .expect_err("too small");
        assert_eq!(small.status, GndliStatus::TooLarge);

        // SAFETY: Rejected before dereference because `out` is null.
        let null =
            unsafe { write_out_bytes(std::ptr::null_mut(), 4, b"a", "buf") }.expect_err("null");
        assert_eq!(null.status, GndliStatus::NullPointer);

        // SAFETY: Rejected before dereference because `cap > MAX_FFI_BYTES`.
        let huge =
            unsafe { write_out_bytes(buf.as_mut_ptr(), usize::MAX, b"", "buf") }.expect_err("huge");
        assert_eq!(huge.status, GndliStatus::TooLarge);

        // Self-overlap rejected before dereference.
        let src_ptr = buf.as_ptr();
        // SAFETY: `src` is a valid slice over `buf`; overlap is checked before copying.
        let src = unsafe { std::slice::from_raw_parts(src_ptr.add(2), 4) };
        // SAFETY: Rejected due to overlap with `src`.
        let ov = unsafe { write_out_bytes(buf.as_mut_ptr(), 4, src, "buf") }.expect_err("overlap");
        assert_eq!(ov.status, GndliStatus::InvalidArg);
    }
}
