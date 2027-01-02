// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resource limits, wall-clock deadline enforcement, and environment scrubbing for
//! [`crate::linux_user::LinuxUserEnv`].
//!
//! Strictly `#![forbid(unsafe_code)]` and `wasm32`-clean: on native targets `timeout_ms` enforces
//! a real monotonic wall-clock deadline ([`std::time::Instant`]); on `wasm32-unknown-unknown`
//! `timeout_ms` falls back deterministically to a step budget (`timeout_ms * WASM_STEPS_PER_MS`).

#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::EmuExit;
use crate::interp::Emulator;
use crate::symbiosis::TraceCollector;

/// Default non-secure `CowVfs` byte cap (`256 MiB`).
pub const DEFAULT_MAX_VFS_BYTES: usize = 256 * 1024 * 1024;
/// Default non-secure open file-descriptor cap.
pub const DEFAULT_MAX_FDS: usize = 1_024;
/// Default non-secure cooperative process cap.
pub const DEFAULT_MAX_PROCS: usize = 64;
/// Default non-secure captured output cap (`64 MiB`).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024 * 1024;

/// Default `--secure` instruction step cap (`50_000_000`).
pub const SECURE_DEFAULT_MAX_STEPS: u64 = 50_000_000;
/// Default `--secure` wall-clock timeout (`30_000 ms` = 30 s).
pub const SECURE_DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Default `--secure` guest RAM cap (`256 MiB`).
pub const SECURE_DEFAULT_MAX_RAM_BYTES: u64 = 256 * 1024 * 1024;
/// Default `--secure` `CowVfs` byte cap (`64 MiB`).
pub const SECURE_DEFAULT_MAX_VFS_BYTES: usize = 64 * 1024 * 1024;
/// Default `--secure` open file-descriptor cap.
pub const SECURE_DEFAULT_MAX_FDS: usize = 128;
/// Default `--secure` cooperative process cap.
pub const SECURE_DEFAULT_MAX_PROCS: usize = 16;
/// Default `--secure` captured stdout+stderr cap (`16 MiB`).
pub const SECURE_DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Deterministic step budget per millisecond used as the `wasm32` fallback for `timeout_ms`.
pub const WASM_STEPS_PER_MS: u64 = 10_000;
/// Instruction slice executed per deadline check in [`run_emulator_with_limits`].
const LIMIT_CHECK_SLICE_INSNS: u64 = 16_384;
/// Safe minimal PATH injected when `scrub_env` is enabled and caller provides no `PATH=`.
const SCRUBBED_DEFAULT_PATH: &str =
    "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
/// Safe minimal HOME injected when `scrub_env` is enabled and caller provides no `HOME=`.
const SCRUBBED_DEFAULT_HOME: &str = "HOME=/root";
/// Safe minimal TERM injected when `scrub_env` is enabled and caller provides no `TERM=`.
const SCRUBBED_DEFAULT_TERM: &str = "TERM=xterm-256color";
/// Safe minimal LANG injected when `scrub_env` is enabled and caller provides no `LANG=`.
const SCRUBBED_DEFAULT_LANG: &str = "LANG=C.UTF-8";

/// Hard resource and determinism limits enforced by [`crate::linux_user::LinuxUserEnv`] and
/// [`run_emulator_with_limits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UntrustedLimits {
    /// Maximum guest instructions before stopping with [`EmuExit::StepLimit`].
    pub max_steps: Option<u64>,
    /// Wall-clock deadline in milliseconds (deterministic step-budget fallback on `wasm32`).
    pub timeout_ms: Option<u64>,
    /// Maximum mapped guest RAM bytes across `brk`, `mmap`, and ELF loading.
    pub max_ram_bytes: Option<u64>,
    /// Maximum total bytes stored inside the in-memory `CowVfs` overlay and `memfd` buffers.
    pub max_vfs_bytes: usize,
    /// Maximum simultaneously open guest file descriptors (including stdin/stdout/stderr).
    pub max_fds: usize,
    /// Maximum cooperative guest processes (including the initial root process).
    pub max_procs: usize,
    /// Maximum combined captured/streamed bytes written to `stdout` and `stderr`.
    pub max_output_bytes: usize,
    /// Force deterministic virtual clocks, PRNG, inodes, and directory ordering.
    pub deterministic: bool,
    /// Scrub host environment variables so only explicitly supplied entries reach the guest.
    pub scrub_env: bool,
}

impl Default for UntrustedLimits {
    fn default() -> Self {
        Self {
            max_steps: None,
            timeout_ms: None,
            max_ram_bytes: None,
            max_vfs_bytes: DEFAULT_MAX_VFS_BYTES,
            max_fds: DEFAULT_MAX_FDS,
            max_procs: DEFAULT_MAX_PROCS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            deterministic: true,
            scrub_env: false,
        }
    }
}

impl UntrustedLimits {
    /// Conservative fail-closed defaults suitable for `--secure` / `--secure-os` untrusted runs.
    #[must_use]
    pub const fn secure_default() -> Self {
        Self {
            max_steps: Some(SECURE_DEFAULT_MAX_STEPS),
            timeout_ms: Some(SECURE_DEFAULT_TIMEOUT_MS),
            max_ram_bytes: Some(SECURE_DEFAULT_MAX_RAM_BYTES),
            max_vfs_bytes: SECURE_DEFAULT_MAX_VFS_BYTES,
            max_fds: SECURE_DEFAULT_MAX_FDS,
            max_procs: SECURE_DEFAULT_MAX_PROCS,
            max_output_bytes: SECURE_DEFAULT_MAX_OUTPUT_BYTES,
            deterministic: true,
            scrub_env: true,
        }
    }

    /// Deterministic step budget equivalent of `timeout_ms` (used on `wasm32` targets).
    #[must_use]
    pub const fn wasm_step_budget(&self) -> Option<u64> {
        match self.timeout_ms {
            Some(ms) => Some(ms.saturating_mul(WASM_STEPS_PER_MS)),
            None => None,
        }
    }

    /// Effective instruction cap combining `max_steps` with the `wasm32` timeout fallback.
    #[must_use]
    pub const fn effective_step_budget(&self) -> Option<u64> {
        #[cfg(target_arch = "wasm32")]
        {
            match (self.max_steps, self.wasm_step_budget()) {
                (Some(a), Some(b)) => Some(if a < b { a } else { b }),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.max_steps
        }
    }

    /// Build the guest `envp` vector from caller-provided `explicit` entries (`KEY=VAL`).
    ///
    /// When `scrub_env` is `true`, no host environment variables are ever inherited; only
    /// validated `explicit` entries plus safe minimal `PATH`/`HOME`/`TERM`/`LANG` defaults
    /// (for keys not supplied in `explicit`) are returned. When `scrub_env` is `false`, the
    /// explicit entries are returned as provided.
    #[must_use]
    pub fn build_guest_env(&self, explicit: &[String]) -> Vec<String> {
        let mut out: Vec<String> = explicit
            .iter()
            .filter(|entry| entry.contains('=') && !entry.starts_with('=') && !entry.contains('\0'))
            .cloned()
            .collect();
        if !self.scrub_env {
            return out;
        }
        let has_key =
            |items: &[String], prefix: &str| items.iter().any(|entry| entry.starts_with(prefix));
        for (prefix, default_entry) in [
            ("PATH=", SCRUBBED_DEFAULT_PATH),
            ("HOME=", SCRUBBED_DEFAULT_HOME),
            ("TERM=", SCRUBBED_DEFAULT_TERM),
            ("LANG=", SCRUBBED_DEFAULT_LANG),
        ] {
            if !has_key(&out, prefix) {
                out.push(default_entry.to_string());
            }
        }
        out
    }
}

/// Internal runtime clock/budget tracker owned by [`crate::linux_user::LinuxUserEnv`].
#[derive(Clone, Debug, Default)]
pub(crate) struct DeadlineTracker {
    #[cfg(not(target_arch = "wasm32"))]
    started_at: Option<Instant>,
    start_icount: Option<u64>,
}

impl DeadlineTracker {
    /// Arm the deadline clock starting now.
    pub fn arm(&mut self, current_icount: u64) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.started_at = Some(Instant::now());
        }
        self.start_icount = Some(current_icount);
    }

    /// Reset the deadline tracker (for example after updating limits before a run).
    pub fn reset(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.started_at = None;
        }
        self.start_icount = None;
    }

    /// Check `max_steps` and `timeout_ms` against the current instruction counter.
    pub fn check(&mut self, limits: &UntrustedLimits, current_icount: u64) -> Result<(), EmuExit> {
        let base_icount = *self.start_icount.get_or_insert(current_icount);
        let elapsed_steps = current_icount.saturating_sub(base_icount);
        if let Some(max_steps) = limits.max_steps
            && elapsed_steps >= max_steps
        {
            return Err(EmuExit::StepLimit);
        }
        if let Some(timeout_ms) = limits.timeout_ms {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let started = *self.started_at.get_or_insert_with(Instant::now);
                if started.elapsed() >= Duration::from_millis(timeout_ms) {
                    return Err(EmuExit::HostTrap(format!(
                        "timeout exceeded ({timeout_ms} ms)"
                    )));
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                let budget = timeout_ms.saturating_mul(WASM_STEPS_PER_MS);
                if elapsed_steps >= budget {
                    return Err(EmuExit::HostTrap(format!(
                        "timeout exceeded ({timeout_ms} ms wasm step budget)"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Run `emu` enforcing `limits.max_steps` and `limits.timeout_ms` in bounded instruction slices,
/// catching both syscall-heavy workloads and tight zero-syscall infinite loops.
///
/// On native targets, wall-clock expiration returns `EmuExit::HostTrap("timeout exceeded (...)")`.
/// On `wasm32`, `timeout_ms` falls back to the deterministic step budget
/// (`timeout_ms * WASM_STEPS_PER_MS`).
pub fn run_emulator_with_limits(
    emu: &mut Emulator,
    limits: &UntrustedLimits,
    mut trace: Option<&mut TraceCollector>,
) -> EmuExit {
    let start_icount = emu.icount();
    #[cfg(not(target_arch = "wasm32"))]
    let deadline = limits
        .timeout_ms
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    let step_cap = limits.effective_step_budget();
    let mut ran: u64 = 0;

    loop {
        if let Some(cap) = step_cap
            && ran >= cap
        {
            return EmuExit::StepLimit;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(dl), Some(ms)) = (deadline, limits.timeout_ms)
            && Instant::now() >= dl
        {
            return EmuExit::HostTrap(format!("timeout exceeded ({ms} ms)"));
        }
        #[cfg(target_arch = "wasm32")]
        if let (Some(ms), Some(wasm_cap)) = (limits.timeout_ms, limits.wasm_step_budget())
            && emu.icount().saturating_sub(start_icount) >= wasm_cap
        {
            return EmuExit::HostTrap(format!("timeout exceeded ({ms} ms wasm step budget)"));
        }

        let remaining = step_cap.map_or(LIMIT_CHECK_SLICE_INSNS, |cap| {
            cap.saturating_sub(ran).min(LIMIT_CHECK_SLICE_INSNS)
        });
        if remaining == 0 {
            return EmuExit::StepLimit;
        }
        let before = emu.icount();
        let exit = match trace.as_deref_mut() {
            Some(collector) => emu.run_with_trace(remaining, collector),
            None => emu.run(remaining),
        };
        let delta = emu.icount().saturating_sub(before).max(1);
        ran = ran.saturating_add(delta);

        match exit {
            EmuExit::StepLimit => {
                if let Some(cap) = step_cap
                    && (ran >= cap || emu.icount().saturating_sub(start_icount) >= cap)
                {
                    return EmuExit::StepLimit;
                }
            }
            other => return other,
        }
    }
}
