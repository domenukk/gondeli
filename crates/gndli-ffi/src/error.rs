//! Status codes, thread-local error storage, and panic-catching FFI helpers.

#![cfg_attr(not(test), forbid(unsafe_code))]

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Maximum byte length stored in the thread-local last-error buffer.
const MAX_ERROR_BYTES: usize = 16 * 1024;

/// C ABI status codes returned by `gndli-ffi` functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum GndliStatus {
    /// Operation completed successfully.
    Ok = 0,
    /// An argument value was invalid or violated preconditions (e.g., overlap or bad option).
    InvalidArg = -1,
    /// A session handle was `0`, stale, retired, out of range, or had the wrong kind tag.
    InvalidHandle = -2,
    /// A required pointer argument was null.
    NullPointer = -3,
    /// A C string argument was not valid UTF-8.
    InvalidUtf8 = -4,
    /// A buffer or string exceeded the maximum allowed FFI transfer size.
    TooLarge = -5,
    /// A requested entity (function, symbol, file, or ISA) was not found.
    NotFound = -6,
    /// Input JSON, query, binary, or ISA bytes failed to parse.
    ParseError = -7,
    /// A runtime analysis, emulation, or I/O operation failed.
    RuntimeError = -8,
    /// The operation was rejected by the active [`gndli_core::AnalysisPolicy`] (e.g., `--no-decompile`).
    PolicyDenied = -9,
    /// An internal Rust panic was caught at the FFI boundary or a session mutex was poisoned.
    Panic = -99,
}

impl GndliStatus {
    /// Return the underlying C `int32_t` representation.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Structured error converted into a [`GndliStatus`] and stored in thread-local `LAST_ERROR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfiError {
    /// Numeric status code returned to the C caller.
    pub status: GndliStatus,
    /// Human-readable diagnostic message (sanitized of NUL bytes before exposure to C).
    pub message: String,
}

impl FfiError {
    /// Create a new FFI error with the given status code and diagnostic message.
    pub fn new(status: GndliStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    /// Construct an [`GndliStatus::InvalidArg`] error.
    pub fn invalid_arg(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::InvalidArg, message)
    }

    /// Construct an [`GndliStatus::InvalidHandle`] error.
    pub fn invalid_handle(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::InvalidHandle, message)
    }

    /// Construct a [`GndliStatus::NullPointer`] error.
    pub fn null_pointer(arg_name: &str) -> Self {
        Self::new(
            GndliStatus::NullPointer,
            format!("required pointer argument `{arg_name}` is null"),
        )
    }

    /// Construct an [`GndliStatus::InvalidUtf8`] error.
    pub fn invalid_utf8(arg_name: &str, detail: &str) -> Self {
        Self::new(
            GndliStatus::InvalidUtf8,
            format!("argument `{arg_name}` is not valid UTF-8: {detail}"),
        )
    }

    /// Construct a [`GndliStatus::TooLarge`] error.
    pub fn too_large(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::TooLarge, message)
    }

    /// Construct a [`GndliStatus::NotFound`] error.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::NotFound, message)
    }

    /// Construct a [`GndliStatus::ParseError`] error.
    pub fn parse_error(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::ParseError, message)
    }

    /// Construct a [`GndliStatus::RuntimeError`] error.
    pub fn runtime_error(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::RuntimeError, message)
    }

    /// Construct a [`GndliStatus::PolicyDenied`] error.
    pub fn policy_denied(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::PolicyDenied, message)
    }

    /// Construct a [`GndliStatus::Panic`] error.
    pub fn panic_error(message: impl Into<String>) -> Self {
        Self::new(GndliStatus::Panic, message)
    }
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} ({}): {}",
            self.status,
            self.status.as_i32(),
            self.message
        )
    }
}

impl std::error::Error for FfiError {}

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

/// Sanitize `msg` into a bounded `CString` (replacing interior NUL bytes with `?`).
fn sanitize_error_cstring(msg: &str) -> CString {
    let bytes = msg.as_bytes();
    let truncated = if bytes.len() > MAX_ERROR_BYTES {
        let mut end = MAX_ERROR_BYTES;
        while end > 0 && !msg.is_char_boundary(end) {
            end -= 1;
        }
        &bytes[..end]
    } else {
        bytes
    };

    if truncated.contains(&0) {
        let cleaned: Vec<u8> = truncated
            .iter()
            .map(|&b| if b == 0 { b'?' } else { b })
            .collect();
        CString::new(cleaned).unwrap_or_default()
    } else {
        CString::new(truncated).unwrap_or_default()
    }
}

/// Record `msg` as the calling thread's last FFI error.
///
/// Silently skips writing if thread-local storage is already being torn down or
/// is currently borrowed, ensuring this helper never unwinds.
pub fn set_last_error(msg: &str) {
    let cstr = sanitize_error_cstring(msg);
    let access = LAST_ERROR.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = Some(cstr);
        }
    });
    if let Err(_access_err) = access {
        // Thread-local storage is unavailable during thread exit.
    }
}

/// Clear the calling thread's last FFI error so [`last_error_ptr`] returns `""`.
pub fn clear_last_error() {
    let access = LAST_ERROR.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = None;
        }
    });
    if let Err(_access_err) = access {
        // Thread-local storage is unavailable during thread exit.
    }
}

/// Return a pointer to the calling thread's NUL-terminated last error string (`""` if none).
///
/// The returned pointer remains valid until the next FFI call that updates or
/// clears the error on the same thread, or until the thread exits.
pub fn last_error_ptr() -> *const c_char {
    let access = LAST_ERROR.try_with(|cell| match cell.try_borrow() {
        Ok(slot) => match slot.as_ref() {
            Some(cs) => cs.as_ptr(),
            None => c"".as_ptr(),
        },
        Err(_borrow_err) => c"".as_ptr(),
    });
    match access {
        Ok(ptr) => ptr,
        Err(_access_err) => c"".as_ptr(),
    }
}

/// Format a caught panic payload without risking allocation failure on unknown types.
fn format_panic_payload(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic across FFI boundary: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic across FFI boundary: {s}")
    } else {
        "internal panic across FFI boundary (non-string payload)".to_owned()
    }
}

/// Execute an FFI operation inside `catch_unwind`, clearing `LAST_ERROR` on entry
/// and translating errors or panics into [`GndliStatus`] codes.
pub fn ffi_try<F>(f: F) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    }));
    match outcome {
        Ok(Ok(())) => GndliStatus::Ok.as_i32(),
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.status.as_i32()
        }
        Err(payload) => {
            let msg = format_panic_payload(payload.as_ref());
            set_last_error(&msg);
            GndliStatus::Panic.as_i32()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    fn read_last_error() -> String {
        let ptr = last_error_ptr();
        assert!(!ptr.is_null());
        // SAFETY: `last_error_ptr` always returns a valid NUL-terminated string
        // stored in this thread's TLS (or a static empty literal) and no mutating
        // FFI call runs while `cstr` is alive.
        let cstr = unsafe { CStr::from_ptr(ptr) };
        cstr.to_str()
            .expect("last error should be valid UTF-8")
            .to_owned()
    }

    #[test]
    fn status_codes_match_abi() {
        assert_eq!(GndliStatus::Ok.as_i32(), 0);
        assert_eq!(GndliStatus::InvalidArg.as_i32(), -1);
        assert_eq!(GndliStatus::InvalidHandle.as_i32(), -2);
        assert_eq!(GndliStatus::NullPointer.as_i32(), -3);
        assert_eq!(GndliStatus::InvalidUtf8.as_i32(), -4);
        assert_eq!(GndliStatus::TooLarge.as_i32(), -5);
        assert_eq!(GndliStatus::NotFound.as_i32(), -6);
        assert_eq!(GndliStatus::ParseError.as_i32(), -7);
        assert_eq!(GndliStatus::RuntimeError.as_i32(), -8);
        assert_eq!(GndliStatus::PolicyDenied.as_i32(), -9);
        assert_eq!(GndliStatus::Panic.as_i32(), -99);
    }

    #[test]
    fn set_clear_and_sanitize_last_error() {
        clear_last_error();
        assert_eq!(read_last_error(), "");

        set_last_error("bad\0input");
        assert_eq!(read_last_error(), "bad?input");

        let huge = "a".repeat(MAX_ERROR_BYTES + 256);
        set_last_error(&huge);
        assert_eq!(read_last_error().len(), MAX_ERROR_BYTES);

        clear_last_error();
        assert_eq!(read_last_error(), "");
    }

    #[test]
    fn ffi_try_handles_ok_err_and_panic() {
        let rc_err = ffi_try(|| Err(FfiError::not_found("missing fn")));
        assert_eq!(rc_err, GndliStatus::NotFound.as_i32());
        assert_eq!(read_last_error(), "missing fn");

        let rc_ok = ffi_try(|| Ok(()));
        assert_eq!(rc_ok, GndliStatus::Ok.as_i32());
        assert_eq!(read_last_error(), "");

        let rc_panic = ffi_try(|| -> Result<(), FfiError> {
            panic!("boom");
        });
        assert_eq!(rc_panic, GndliStatus::Panic.as_i32());
        assert!(read_last_error().contains("boom"));
    }
}
