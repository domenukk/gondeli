// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe-mode enforcement, RAM sizing, host-device gating, and bounded/TTD execution for `sys_boot`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use gndli_core::{ArchId, Endianness};
use gndli_sleigh::Decoder;
use gndli_system::{
    ChipId, DEFAULT_RAM_SIZE, Machine, MachineTtdSession, RunReport, SysExit, VirtioMmio,
    VirtioNet, aarch64_virt_el2_with_ram, aarch64_virt_map, aarch64_virt_with_ram, arm_virt_map,
    arm_virt_with_ram, cortex_m33_map, cortex_m33_tz, dual_chip_soc_with_ram, riscv64_virt_map,
    riscv64_virt_with_ram, x86_64_pc_map, x86_64_pc_with_ram,
};

use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::sandbox::SandboxMode;
use crate::session::{SessionInner, load_isa_into_cache};
use crate::session_emu::SysBootRequest;
use crate::session_sys::board_virtio_slots;

/// Default maximum guest RAM (MiB) enforced in `--secure` full-system mode (`256 MiB`).
pub const DEFAULT_SECURE_SYS_MAX_RAM_MB: u64 = 256;

/// Hard maximum guest RAM (MiB) accepted by `sys_boot` (`4096 MiB`).
pub const MAX_SYS_RAM_MB: u64 = 4_096;

/// Default wall-clock execution timeout (ms) applied in `--secure` full-system mode (`30s`).
pub const DEFAULT_SECURE_SYS_TIMEOUT_MS: u64 = 30_000;

/// Default total instruction step budget applied in `--secure` full-system mode (`50_000_000`).
pub const DEFAULT_SECURE_SYS_MAX_STEPS: u64 = 50_000_000;

/// Hard total instruction step ceiling enforced in `--secure` full-system mode (`500_000_000`).
const HARD_SECURE_SYS_MAX_STEPS: u64 = 500_000_000;

/// Hard wall-clock timeout ceiling (ms) enforced in `--secure` full-system mode (`300s`).
const HARD_SECURE_SYS_TIMEOUT_MS: u64 = 300_000;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const VIRTIO_9P_SLOT_OFFSET: u64 = 0x1000;
const VIRTIO_NET_SLOT_OFFSET: u64 = 0x2000;
const DEFAULT_SLIRP_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];

/// Enforce all fail-closed `--secure` invariants on a [`SysBootRequest`].
pub(crate) fn check_sys_request_sandbox(
    req: &SysBootRequest,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    if req.use_jit {
        sandbox.check_jit()?;
    }
    if !req.plugins.is_empty() {
        sandbox.check_dynamic_plugins()?;
    }
    if sandbox.is_secure() {
        if req.tap.is_some() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}host TAP interface (--tap) is forbidden in --secure mode"
            )));
        }
        if req.slirp {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}host SLIRP network egress (--slirp) is forbidden in --secure mode"
            )));
        }
        if req.share_9p.is_some() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}host 9p directory share (--share-9p) is forbidden in --secure mode"
            )));
        }
        if let Some(steps) = req.max_steps
            && steps > HARD_SECURE_SYS_MAX_STEPS
        {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}max_steps {steps} exceeds --secure ceiling of {HARD_SECURE_SYS_MAX_STEPS}"
            )));
        }
        if let Some(ms) = req.timeout_ms
            && ms > HARD_SECURE_SYS_TIMEOUT_MS
        {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}timeout_ms {ms} exceeds --secure ceiling of {HARD_SECURE_SYS_TIMEOUT_MS} ms"
            )));
        }
    }
    Ok(())
}

/// Resolve and validate guest RAM size in bytes for `req` under `sandbox`.
pub(crate) fn resolve_sys_ram_bytes(
    req: &SysBootRequest,
    sandbox: SandboxMode,
) -> Result<u64, AgentError> {
    let Some(mb) = req.max_ram_mb else {
        return Ok(DEFAULT_RAM_SIZE);
    };
    if mb == 0 || mb > MAX_SYS_RAM_MB {
        return Err(AgentError::InvalidArgument(format!(
            "max_ram_mb {mb} out of range 1..={MAX_SYS_RAM_MB}"
        )));
    }
    if sandbox.is_secure() && mb > DEFAULT_SECURE_SYS_MAX_RAM_MB {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}max_ram_mb {mb} exceeds --secure ceiling of {DEFAULT_SECURE_SYS_MAX_RAM_MB} MiB"
        )));
    }
    Ok(mb.saturating_mul(BYTES_PER_MIB))
}

/// Build a full-system board preset with explicit RAM size `ram_bytes` and optional JIT.
pub(crate) fn build_board_machine_with_ram(
    inner: &mut SessionInner,
    board: &str,
    use_jit: bool,
    ram_bytes: u64,
) -> Result<(Machine, u64, bool), AgentError> {
    let (mut machine, default_load, is_dual) = match board {
        "aarch64_virt" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
            (
                aarch64_virt_with_ram(dec, ram_bytes)?,
                aarch64_virt_map::RAM_BASE,
                false,
            )
        }
        "aarch64_virt_el2" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
            (
                aarch64_virt_el2_with_ram(dec, ram_bytes)?,
                aarch64_virt_map::RAM_BASE,
                false,
            )
        }
        "arm_virt" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Arm, Endianness::Little)?;
            (
                arm_virt_with_ram(dec, ram_bytes)?,
                arm_virt_map::RAM_BASE,
                false,
            )
        }
        "riscv64_virt" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Riscv64, Endianness::Little)?;
            (
                riscv64_virt_with_ram(dec, ram_bytes)?,
                riscv64_virt_map::RAM_BASE,
                false,
            )
        }
        "cortex_m33_tz" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Thumb, Endianness::Little)?;
            (cortex_m33_tz(dec)?, cortex_m33_map::FLASH_BASE, false)
        }
        "dual_chip_soc" => {
            let ap_dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
            let cp_dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Riscv64, Endianness::Little)?;
            (
                dual_chip_soc_with_ram(ap_dec, cp_dec, ram_bytes)?,
                aarch64_virt_map::RAM_BASE,
                true,
            )
        }
        "x86_64_pc" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::X86_64, Endianness::Little)?;
            (
                x86_64_pc_with_ram(dec, ram_bytes)?,
                x86_64_pc_map::RAM_BASE,
                false,
            )
        }
        other => return Err(AgentError::UnsupportedBoard(other.to_string())),
    };
    if use_jit {
        for cid in machine.chip_ids() {
            if let Some(chip) = machine.chip_mut(cid) {
                chip.set_use_jit(true)?;
            }
        }
    }
    Ok((machine, default_load, is_dual))
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_share_9p_spec(raw: &str) -> Result<(&str, bool), AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidArgument(
            "--share-9p requires a non-empty directory path (DIR[:ro|:rw])".to_string(),
        ));
    }
    if let Some(dir) = trimmed.strip_suffix(":rw") {
        if dir.is_empty() {
            return Err(AgentError::InvalidArgument(
                "--share-9p path before `:rw` must not be empty".to_string(),
            ));
        }
        return Ok((dir, true));
    }
    if let Some(dir) = trimmed.strip_suffix(":ro") {
        if dir.is_empty() {
            return Err(AgentError::InvalidArgument(
                "--share-9p path before `:ro` must not be empty".to_string(),
            ));
        }
        return Ok((dir, false));
    }
    Ok((trimmed, false))
}

/// Validate and attach optional host-backed full-system devices (`--tap`, `--slirp`, `--share-9p`).
///
/// Strictly fails closed under [`SandboxMode::Secure`].
pub(crate) fn attach_sys_host_devices(
    machine: &mut Machine,
    req: &SysBootRequest,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    check_sys_request_sandbox(req, sandbox)?;
    if let Some(ref tap) = req.tap {
        let trimmed = tap.trim();
        if trimmed.is_empty() {
            return Err(AgentError::InvalidArgument(
                "--tap requires a non-empty interface name".to_string(),
            ));
        }
        return Err(AgentError::Unsupported(format!(
            "host TAP interface `{trimmed}` requires a pre-opened privileged TAP device descriptor"
        )));
    }
    let slots = board_virtio_slots(&req.board);
    if let Some(ref spec) = req.share_9p {
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = spec;
            return Err(AgentError::Unsupported(
                "host 9p share (--share-9p) is unsupported on wasm32".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (dir, writable) = parse_share_9p_spec(spec)?;
            let path = std::path::Path::new(dir);
            SandboxMode::Secure.check_regular_dir(path)?;
            let dev =
                gndli_system::Virtio9p::host_dir("host9p", path, !writable).map_err(|err| {
                    AgentError::InvalidArgument(format!("--share-9p `{dir}` failed: {err}"))
                })?;
            let mmio = VirtioMmio::new("virtio-9p", None, Box::new(dev));
            let base = slots.ptr_base.saturating_add(VIRTIO_9P_SLOT_OFFSET);
            let chip0 = machine.chip_mut(ChipId(0)).ok_or_else(|| {
                AgentError::InvalidArgument(format!("board `{}` missing ChipId(0)", req.board))
            })?;
            chip0.map_peripheral(base, Box::new(mmio))?;
        }
    }
    if req.slirp {
        let net = VirtioNet::new(DEFAULT_SLIRP_MAC);
        let mmio = VirtioMmio::new("virtio-net", None, Box::new(net));
        let base = slots.ptr_base.saturating_add(VIRTIO_NET_SLOT_OFFSET);
        let chip0 = machine.chip_mut(ChipId(0)).ok_or_else(|| {
            AgentError::InvalidArgument(format!("board `{}` missing ChipId(0)", req.board))
        })?;
        chip0.map_peripheral(base, Box::new(mmio))?;
    }
    Ok(())
}

/// Outcome returned by [`run_machine_bounded`].
pub(crate) struct BoundedRunOutcome {
    /// Aggregated machine execution report.
    pub(crate) report: RunReport,
    /// Optional exit label override when a step or wall-clock bound terminated execution early.
    pub(crate) exit_override: Option<String>,
    /// Number of TTD checkpoints recorded when `record_ttd` was enabled.
    pub(crate) ttd_checkpoints: Option<usize>,
}

/// Execute `machine` up to `quanta` scheduling quanta while enforcing optional `max_steps`
/// (total instructions across all chips), `timeout_ms` (wall-clock deadline on native targets),
/// and optional deterministic [`MachineTtdSession`] recording (`record_ttd`).
pub(crate) fn run_machine_bounded(
    machine: &mut Machine,
    quanta: u64,
    max_steps: Option<u64>,
    timeout_ms: Option<u64>,
    record_ttd: bool,
) -> Result<BoundedRunOutcome, AgentError> {
    if max_steps == Some(0) {
        return Err(AgentError::InvalidArgument(
            "max_steps must be >= 1".to_string(),
        ));
    }
    if timeout_ms == Some(0) {
        return Err(AgentError::InvalidArgument(
            "timeout_ms must be >= 1".to_string(),
        ));
    }
    if !record_ttd && max_steps.is_none() && timeout_ms.is_none() {
        let report = machine.run_quanta(quanta)?;
        return Ok(BoundedRunOutcome {
            report,
            exit_override: None,
            ttd_checkpoints: None,
        });
    }

    let mut ttd = if record_ttd {
        Some(MachineTtdSession::new(machine, 1)?)
    } else {
        None
    };

    #[cfg(not(target_arch = "wasm32"))]
    let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));

    let mut executed = 0u64;
    let mut total_insns = 0u64;
    let mut chip_insns: BTreeMap<ChipId, u64> = BTreeMap::new();
    let mut exit_override: Option<String> = None;
    let mut last_report: Option<RunReport> = None;

    while executed < quanta {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            exit_override = Some(format!("Timeout({}ms)", timeout_ms.unwrap_or(0)));
            break;
        }
        let step = if let Some(ref mut session) = ttd {
            session.record_quanta(machine, 1)?
        } else {
            machine.run_quanta(1)?
        };
        executed = executed.saturating_add(step.quanta_executed.max(1));
        for (&cid, &n) in &step.chip_insns {
            *chip_insns.entry(cid).or_insert(0) += n;
            total_insns = total_insns.saturating_add(n);
        }
        let done = !matches!(step.exit, SysExit::QuantumLimit);
        last_report = Some(step);
        if done {
            break;
        }
        if let Some(limit) = max_steps
            && total_insns >= limit
        {
            exit_override = Some(format!("StepLimit({limit})"));
            break;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            exit_override = Some(format!("Timeout({}ms)", timeout_ms.unwrap_or(0)));
            break;
        }
    }

    let mut report = match last_report {
        Some(mut r) => {
            r.quanta_executed = executed;
            r.chip_insns = chip_insns;
            r
        }
        None => machine.run_quanta(0)?,
    };
    if exit_override.is_none()
        && let Some(limit) = max_steps
        && total_insns >= limit
    {
        exit_override = Some(format!("StepLimit({limit})"));
    }
    report.quanta_executed = executed;
    let ttd_checkpoints = ttd.as_ref().map(MachineTtdSession::checkpoint_count);
    Ok(BoundedRunOutcome {
        report,
        exit_override,
        ttd_checkpoints,
    })
}
