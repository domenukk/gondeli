// SPDX-License-Identifier: MIT OR Apache-2.0
//! Process-wide monotonic sandbox latch (`Standard -> Secure`) for `gndli-ffi`.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU32, Ordering};

use gndli_agent::SandboxMode;

use crate::error::FfiError;

/// Raw numeric code for [`SandboxMode::Standard`] (`GNDLI_SANDBOX_STANDARD`).
pub(crate) const SANDBOX_STANDARD_U32: u32 = 0;

/// Raw numeric code for [`SandboxMode::Secure`] (`GNDLI_SANDBOX_SECURE`).
pub(crate) const SANDBOX_SECURE_U32: u32 = 1;

/// Process-wide monotonic sandbox mode latch (`0 = Standard`, `1 = Secure`).
static GLOBAL_SANDBOX_MODE: AtomicU32 = AtomicU32::new(SANDBOX_STANDARD_U32);

/// Parse a raw C ABI `uint32_t` sandbox mode (`0` or `1`), failing closed on unknown values.
pub(crate) fn parse_sandbox_mode(mode: u32) -> Result<SandboxMode, FfiError> {
    match mode {
        SANDBOX_STANDARD_U32 => Ok(SandboxMode::Standard),
        SANDBOX_SECURE_U32 => Ok(SandboxMode::Secure),
        other => Err(FfiError::invalid_arg(format!(
            "invalid sandbox `mode` value {other} (expected 0 or 1)"
        ))),
    }
}

/// Encode a [`SandboxMode`] into its stable C ABI `uint32_t` value.
#[inline]
pub(crate) const fn sandbox_mode_to_u32(mode: SandboxMode) -> u32 {
    match mode {
        SandboxMode::Standard => SANDBOX_STANDARD_U32,
        SandboxMode::Secure => SANDBOX_SECURE_U32,
    }
}

/// Read the current process-wide [`SandboxMode`] latch (fail-closed on any unexpected value).
#[inline]
pub(crate) fn global_sandbox_mode() -> SandboxMode {
    if GLOBAL_SANDBOX_MODE.load(Ordering::Acquire) == SANDBOX_STANDARD_U32 {
        SandboxMode::Standard
    } else {
        SandboxMode::Secure
    }
}

/// Monotonically update the process-wide [`SandboxMode`] latch (`Standard -> Secure`).
///
/// Rejects downgrades (`Secure -> Standard`) with [`crate::GndliStatus::InvalidArg`].
pub(crate) fn set_global_sandbox_mode(mode: SandboxMode) -> Result<(), FfiError> {
    let target = sandbox_mode_to_u32(mode);
    loop {
        let current = GLOBAL_SANDBOX_MODE.load(Ordering::Acquire);
        if current == target {
            return Ok(());
        }
        if current != SANDBOX_STANDARD_U32 && target == SANDBOX_STANDARD_U32 {
            return Err(FfiError::invalid_arg(
                "cannot downgrade global sandbox mode from Secure to Standard",
            ));
        }
        if GLOBAL_SANDBOX_MODE
            .compare_exchange(current, target, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Ok(());
        }
    }
}

/// Compute the strictest [`SandboxMode`] between a handle's mode and the global latch.
#[inline]
pub(crate) fn effective_sandbox_mode(handle_mode: SandboxMode) -> SandboxMode {
    if handle_mode.is_secure() || global_sandbox_mode().is_secure() {
        SandboxMode::Secure
    } else {
        SandboxMode::Standard
    }
}

/// Reject JIT activation with [`crate::GndliStatus::PolicyDenied`] when the effective
/// sandbox mode is [`SandboxMode::Secure`].
pub(crate) fn check_jit_allowed(handle_mode: SandboxMode) -> Result<(), FfiError> {
    if effective_sandbox_mode(handle_mode).is_secure() {
        return Err(FfiError::policy_denied(
            "JIT execution is forbidden in Secure sandbox mode",
        ));
    }
    Ok(())
}
