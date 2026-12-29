// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hardware fault-tolerance and timing/speculation verification wiring backed strictly by `gndli-system` deterministic engines
//! (`RowhammerModel`, `WeakMemEngine`, `CtVerify`, `SnapshotGlitchSweep`, `DmaToctouDetector`,
//! `StaleIotlbProbe`, `SpeculationSim`, and `RevizorMrt`).

#![forbid(unsafe_code)]

mod dto;
mod probes;

use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId};
use gndli_emu::{EmuExit, Emulator, LinuxUserEnv};
use gndli_sleigh::CompiledIsa;
use gndli_system::{
    ChipId, CtTrace, CtVerify, GlitchKind, Machine, RevizorMrt, SnapshotGlitchSweep,
};

pub(crate) use dto::AttackReportDto;
use dto::EmuGlitchHitDto;
pub(crate) use probes::EmuAttackProbe;

use crate::error::AgentError;
use probes::CtTraceInjector;

/// Canonical DRAM row shift (`8 KiB` row = `1 << 13` bytes) for `RowhammerModel` activation counting.
pub(super) const DRAM_ROW_SHIFT: u32 = 13;

/// Default double-sided Rowhammer disturbance threshold (bounded for tractable emulation probes).
pub(super) const DEFAULT_ROWHAMMER_THRESHOLD: u64 = 16;

/// Default speculative execution window depth (in abstract trace ops) for `SpeculationSim`.
pub(super) const DEFAULT_SPEC_WINDOW: usize = 32;

/// Maximum trace operations captured per run for `ct`, `speculation`, and `revizor`.
pub(super) const MAX_ATTACK_TRACE_OPS: usize = 65_536;

/// Maximum sequential instruction steps swept by `--attack glitch`.
const DEFAULT_GLITCH_STEPS: u64 = 16;

/// Maximum tail instructions executed after each injected glitch fault.
const DEFAULT_GLITCH_TAIL_INSNS: u64 = 64;

/// Maximum formatted Rowhammer flip or hit records returned in `AttackReportDto`.
pub(super) const MAX_REPORTED_FLIPS: usize = 64;

/// Supported hardware fault-tolerance and timing/speculation modes backed by execution engines in `emu_run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmuAttackMode {
    Rowhammer,
    WeakMem,
    Glitch,
    ConstantTime,
    DmaToctou,
    StaleIotlb,
    Speculation,
    Revizor,
}

impl EmuAttackMode {
    /// Parse an optional `--attack` / MCP `emu.attack` selector for `emu_run`.
    pub(crate) fn parse_optional(
        raw: Option<&str>,
        has_taint_regs: bool,
    ) -> Result<Option<Self>, AgentError> {
        let Some(text) = raw else {
            return Ok(None);
        };
        let norm = text.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "" | "none" => Ok(None),
            "rowhammer" => Ok(Some(Self::Rowhammer)),
            "weakmem" => Ok(Some(Self::WeakMem)),
            "glitch" => Ok(Some(Self::Glitch)),
            "dma-toctou" => Ok(Some(Self::DmaToctou)),
            "stale-iotlb" => Ok(Some(Self::StaleIotlb)),
            "speculation" | "spectre" => Ok(Some(Self::Speculation)),
            "ct" => {
                if !has_taint_regs {
                    return Err(AgentError::InvalidArgument(
                        "--attack `ct` requires at least one `taint_regs` secret register so a second run can toggle bit 0 and compare traces with CtVerify".to_string(),
                    ));
                }
                Ok(Some(Self::ConstantTime))
            }
            "revizor" => {
                if !has_taint_regs {
                    return Err(AgentError::InvalidArgument(
                        "--attack `revizor` requires at least one `taint_regs` secret register so contract-vs-hardware traces can be compared with RevizorMrt".to_string(),
                    ));
                }
                Ok(Some(Self::Revizor))
            }
            "overflow" | "uaf" => Err(AgentError::InvalidArgument(format!(
                "--attack `{norm}` is not a separate attack engine in `emu` (use `--sanitize asan --alloc-mode redzone` for heap corruption detection)"
            ))),
            other => Err(AgentError::InvalidArgument(format!(
                "--attack `{other}` is not supported by `emu` (supported: none, rowhammer, weakmem, glitch, ct, dma_toctou, stale_iotlb, speculation, revizor)"
            ))),
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Rowhammer => "rowhammer",
            Self::WeakMem => "weakmem",
            Self::Glitch => "glitch",
            Self::ConstantTime => "ct",
            Self::DmaToctou => "dma_toctou",
            Self::StaleIotlb => "stale_iotlb",
            Self::Speculation => "speculation",
            Self::Revizor => "revizor",
        }
    }
}

/// Supported hardware fault-tolerance and timing/speculation modes backed by execution engines in `sys_boot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SysAttackMode {
    Glitch,
    Rowhammer,
    WeakMem,
    DmaToctou,
    StaleIotlb,
    Speculation,
    Revizor,
}

impl SysAttackMode {
    /// Parse an optional `--attack` selector for `sys_boot`.
    pub(crate) fn parse_optional(raw: Option<&str>) -> Result<Option<Self>, AgentError> {
        let Some(text) = raw else {
            return Ok(None);
        };
        let norm = text.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "" | "none" => Ok(None),
            "glitch" => Ok(Some(Self::Glitch)),
            "rowhammer" => Ok(Some(Self::Rowhammer)),
            "weakmem" => Ok(Some(Self::WeakMem)),
            "dma-toctou" => Ok(Some(Self::DmaToctou)),
            "stale-iotlb" => Ok(Some(Self::StaleIotlb)),
            "speculation" | "spectre" => Ok(Some(Self::Speculation)),
            "revizor" => Ok(Some(Self::Revizor)),
            other => Err(AgentError::InvalidArgument(format!(
                "--attack `{other}` is not executed by `sys` (supported: none, glitch, rowhammer, weakmem, dma_toctou, stale_iotlb, speculation, revizor)"
            ))),
        }
    }
}

struct EmuReplayGuard<'a> {
    emu: &'a mut Emulator,
    post_baseline: gndli_emu::EmuSnapshot,
    saved_ring: Option<Arc<gndli_emu::ViolationRing>>,
    linux_env: Option<Arc<Mutex<LinuxUserEnv>>>,
    post_baseline_linux: Option<LinuxUserEnv>,
}

impl<'a> EmuReplayGuard<'a> {
    fn enter(emu: &'a mut Emulator, linux_env: Option<&Arc<Mutex<LinuxUserEnv>>>) -> Self {
        emu.set_code_injector(None);
        let saved_ring = emu.extras().and_then(|e| e.violation_ring.clone());
        if saved_ring.is_some() {
            emu.extras_mut().violation_ring = None;
        }
        let post_baseline = emu.snapshot();
        let post_baseline_linux = linux_env.and_then(|arc| match arc.lock() {
            Ok(env) => Some(env.clone()),
            Err(_p) => None,
        });
        Self {
            emu,
            post_baseline,
            saved_ring,
            linux_env: linux_env.map(Arc::clone),
            post_baseline_linux,
        }
    }

    fn reset_linux_env(&self, pre_linux: Option<&LinuxUserEnv>) {
        if let (Some(arc), Some(snap)) = (&self.linux_env, pre_linux)
            && let Ok(mut guard) = arc.lock()
        {
            *guard = snap.clone();
        }
    }
}

impl Drop for EmuReplayGuard<'_> {
    fn drop(&mut self) {
        self.emu.set_code_injector(None);
        self.emu.restore(&self.post_baseline);
        if let Some(ring) = self.saved_ring.take() {
            self.emu.extras_mut().violation_ring = Some(ring);
        }
        if let (Some(arc), Some(saved)) = (&self.linux_env, self.post_baseline_linux.take())
            && let Ok(mut guard) = arc.lock()
        {
            *guard = saved;
        }
    }
}

/// Run a second execution from `pre_snap` with bit 0 of `secret_reg` flipped and compare via [`CtVerify`].
pub(crate) fn run_ct_comparison(
    emu: &mut Emulator,
    linux_env: Option<&Arc<Mutex<LinuxUserEnv>>>,
    pre_snap: &gndli_emu::EmuSnapshot,
    pre_linux: Option<&LinuxUserEnv>,
    secret_reg: &str,
    max_insns: u64,
    baseline: &CtTrace,
) -> Result<AttackReportDto, AgentError> {
    let alt_trace = Arc::new(Mutex::new(CtTrace::default()));
    {
        let guard = EmuReplayGuard::enter(emu, linux_env);
        guard.reset_linux_env(pre_linux);
        guard.emu.restore(pre_snap);
        let orig = guard.emu.get_reg(secret_reg)?;
        guard.emu.set_reg(secret_reg, orig ^ 1)?;
        guard
            .emu
            .set_code_injector(Some(Box::new(CtTraceInjector(Arc::clone(&alt_trace)))));
        let _exit = guard.emu.run(max_insns);
    }

    let alt = match alt_trace.lock() {
        Ok(g) => g.clone(),
        Err(_p) => {
            return Err(AgentError::InvalidArgument(
                "constant-time trace lock poisoned".to_string(),
            ));
        }
    };
    let leak = CtVerify::verify(baseline, &alt);
    Ok(AttackReportDto::ConstantTime {
        secret_reg: secret_reg.to_string(),
        verified_constant_time: leak.is_none(),
        baseline_pcs: baseline.pcs.len(),
        baseline_mem_addrs: baseline.mem_addrs.len(),
        alt_pcs: alt.pcs.len(),
        alt_mem_addrs: alt.mem_addrs.len(),
        leak,
    })
}

fn emu_contract_hash(emu: &Emulator, exit_str: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let _a = h.update(b"gndli::revizor::emu::v1\0");
    let _b = h.update(&emu.pc().offset.to_le_bytes());
    let _c = h.update(exit_str.as_bytes());
    *h.finalize().as_bytes()
}

struct ReplayEnv<'a> {
    linux_env: Option<&'a Arc<Mutex<LinuxUserEnv>>>,
    pre_snap: &'a gndli_emu::EmuSnapshot,
    pre_linux: Option<&'a LinuxUserEnv>,
    max_insns: u64,
}

/// Run a Revizor relational contract-vs-hardware check comparing baseline vs perturbed secret.
fn run_emu_revizor(
    emu: &mut Emulator,
    replay: &ReplayEnv<'_>,
    secret_reg: &str,
    baseline: &CtTrace,
    baseline_contract: [u8; 32],
) -> Result<AttackReportDto, AgentError> {
    let alt_trace = Arc::new(Mutex::new(CtTrace::default()));
    let alt_contract;
    {
        let guard = EmuReplayGuard::enter(emu, replay.linux_env);
        guard.reset_linux_env(replay.pre_linux);
        guard.emu.restore(replay.pre_snap);
        let orig = guard.emu.get_reg(secret_reg)?;
        guard.emu.set_reg(secret_reg, orig ^ 1)?;
        guard
            .emu
            .set_code_injector(Some(Box::new(CtTraceInjector(Arc::clone(&alt_trace)))));
        let alt_exit = guard.emu.run(replay.max_insns);
        alt_contract = emu_contract_hash(guard.emu, &alt_exit.to_string());
    }
    let alt = match alt_trace.lock() {
        Ok(g) => g.clone(),
        Err(_p) => {
            return Err(AgentError::InvalidArgument(
                "revizor trace lock poisoned".to_string(),
            ));
        }
    };
    let contracts = [baseline_contract, alt_contract];
    let hw_traces = [baseline.clone(), alt];
    let violation = RevizorMrt::check(&contracts, &hw_traces);
    Ok(AttackReportDto::Revizor {
        secret_reg: Some(secret_reg.to_string()),
        inputs_checked: 2,
        contract_matched: baseline_contract == alt_contract,
        verified: violation.is_none(),
        violation,
    })
}

fn decode_insn_len(emu: &Emulator, isa: &CompiledIsa, pc: Address) -> u64 {
    let mut buf = [0u8; 16];
    let mut avail = 0usize;
    while avail < buf.len() {
        let mut b = [0u8; 1];
        if emu
            .mmu()
            .read_bytes_ro(
                Address::new(pc.space, pc.offset.wrapping_add(avail as u64)),
                &mut b,
            )
            .is_err()
        {
            break;
        }
        buf[avail] = b[0];
        avail += 1;
    }
    if avail > 0
        && let Ok(dec) = isa.decode(pc, &buf[..avail], emu.context())
        && dec.len > 0
    {
        return u64::from(dec.len);
    }
    match isa.info().arch {
        ArchId::Aarch64 | ArchId::Arm | ArchId::Riscv64 | ArchId::Riscv32 => 4,
        ArchId::Thumb => 2,
        _ => 1,
    }
}

#[derive(Clone, PartialEq, Eq)]
struct EmuStepOutcome {
    pc: u64,
    exit: String,
}

fn record_emu_baseline_horizon(
    emu: &mut Emulator,
    pre_snap: &gndli_emu::EmuSnapshot,
    horizon: usize,
) -> Vec<EmuStepOutcome> {
    emu.restore(pre_snap);
    let mut out = Vec::with_capacity(horizon + 1);
    out.push(EmuStepOutcome {
        pc: emu.pc().offset,
        exit: EmuExit::StepLimit.to_string(),
    });
    let mut stopped: Option<EmuStepOutcome> = None;
    for _ in 0..horizon {
        if let Some(ref terminal) = stopped {
            out.push(terminal.clone());
            continue;
        }
        let ex = emu.run(1);
        let outcome = EmuStepOutcome {
            pc: emu.pc().offset,
            exit: ex.to_string(),
        };
        if !matches!(ex, EmuExit::StepLimit) {
            stopped = Some(outcome.clone());
        }
        out.push(outcome);
    }
    out
}

/// Snapshot-backed deterministic instruction-skip glitch sweep on `emu` from `pre_snap`.
pub(crate) fn run_emu_glitch_sweep(
    emu: &mut Emulator,
    linux_env: Option<&Arc<Mutex<LinuxUserEnv>>>,
    isa: &CompiledIsa,
    pre_snap: &gndli_emu::EmuSnapshot,
    pre_linux: Option<&LinuxUserEnv>,
    max_insns: u64,
) -> AttackReportDto {
    let steps = max_insns.min(DEFAULT_GLITCH_STEPS);
    let tail = max_insns.clamp(1, DEFAULT_GLITCH_TAIL_INSNS);
    let horizon = usize::try_from(steps.saturating_add(1).saturating_add(tail)).unwrap_or(0);
    let mut hits = Vec::new();
    let mut swept = 0u64;
    {
        let guard = EmuReplayGuard::enter(emu, linux_env);
        guard.reset_linux_env(pre_linux);
        let baseline = record_emu_baseline_horizon(guard.emu, pre_snap, horizon);
        for step in 0..steps {
            guard.reset_linux_env(pre_linux);
            guard.emu.restore(pre_snap);
            if step > 0 {
                let pre_exit = guard.emu.run(step);
                if !matches!(pre_exit, EmuExit::StepLimit) {
                    break;
                }
            }
            let pc = guard.emu.pc();
            let insn_len = decode_insn_len(guard.emu, isa, pc);
            guard
                .emu
                .set_pc(Address::new(pc.space, pc.offset.wrapping_add(insn_len)));
            let post_exit = guard.emu.run(tail).to_string();
            let post_pc = guard.emu.pc().offset;
            swept = swept.saturating_add(1);
            let idx = usize::try_from(step.saturating_add(1).saturating_add(tail))
                .unwrap_or(horizon)
                .min(horizon);
            let expected = &baseline[idx];
            if post_pc != expected.pc || post_exit != expected.exit {
                hits.push(EmuGlitchHitDto {
                    step_offset: step,
                    pc: format!("{:#x}", pc.offset),
                    insn_len,
                    post_pc: format!("{:#x}", post_pc),
                    post_exit,
                    baseline_pc: format!("{:#x}", expected.pc),
                    baseline_exit: expected.exit.clone(),
                });
            }
        }
    }
    AttackReportDto::EmuGlitch {
        steps_swept: swept,
        tail_insns: tail,
        hit_count: hits.len(),
        hits,
    }
}

/// Execute the post-run hardware fault-tolerance and timing/speculation phase for `emu_run`.
pub(crate) fn finish_emu_attack(
    inner: &mut crate::session::SessionInner,
    prepared: &crate::session_emu::PreparedEmuRun,
    req: &crate::session_emu::EmuRunRequest,
    baseline_exit: &str,
) -> Result<Option<AttackReportDto>, AgentError> {
    let Some(mode) = prepared.attack_mode else {
        return Ok(None);
    };
    let saved_strace_len = match inner.strace_log.lock() {
        Ok(g) => Some(g.len()),
        Err(_p) => None,
    };
    let linux_env = inner.linux_env.clone();
    let report = (|| -> Result<AttackReportDto, AgentError> {
        match mode {
            EmuAttackMode::Rowhammer
            | EmuAttackMode::WeakMem
            | EmuAttackMode::DmaToctou
            | EmuAttackMode::StaleIotlb
            | EmuAttackMode::Speculation => Ok(prepared
                .attack_probe
                .as_ref()
                .map(EmuAttackProbe::finish_single_run)
                .unwrap_or_else(|| AttackReportDto::Error {
                    attack: mode.as_str().to_string(),
                    error: "missing attack probe".to_string(),
                })),
            EmuAttackMode::ConstantTime => {
                let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
                let pre = prepared.attack_pre_snap.as_ref().ok_or_else(|| {
                    AgentError::InvalidArgument("missing pre-run snapshot for ct".to_string())
                })?;
                let trace = prepared
                    .attack_probe
                    .as_ref()
                    .and_then(EmuAttackProbe::take_ct_trace)
                    .unwrap_or_default();
                let secret_reg = req.taint_regs.first().map(String::as_str).ok_or_else(|| {
                    AgentError::InvalidArgument("missing taint_regs for ct".to_string())
                })?;
                run_ct_comparison(
                    emu,
                    linux_env.as_ref(),
                    pre,
                    prepared.attack_pre_linux_env.as_ref(),
                    secret_reg,
                    prepared.max_insns,
                    &trace,
                )
            }
            EmuAttackMode::Revizor => {
                let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
                let pre = prepared.attack_pre_snap.as_ref().ok_or_else(|| {
                    AgentError::InvalidArgument("missing pre-run snapshot for revizor".to_string())
                })?;
                let trace = prepared
                    .attack_probe
                    .as_ref()
                    .and_then(EmuAttackProbe::take_ct_trace)
                    .unwrap_or_default();
                let secret_reg = req.taint_regs.first().map(String::as_str).ok_or_else(|| {
                    AgentError::InvalidArgument("missing taint_regs for revizor".to_string())
                })?;
                let baseline_contract = emu_contract_hash(emu, baseline_exit);
                let replay = ReplayEnv {
                    linux_env: linux_env.as_ref(),
                    pre_snap: pre,
                    pre_linux: prepared.attack_pre_linux_env.as_ref(),
                    max_insns: prepared.max_insns,
                };
                run_emu_revizor(emu, &replay, secret_reg, &trace, baseline_contract)
            }
            EmuAttackMode::Glitch => {
                let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
                let pre = prepared.attack_pre_snap.as_ref().ok_or_else(|| {
                    AgentError::InvalidArgument("missing pre-run snapshot for glitch".to_string())
                })?;
                Ok(run_emu_glitch_sweep(
                    emu,
                    linux_env.as_ref(),
                    &prepared.isa,
                    pre,
                    prepared.attack_pre_linux_env.as_ref(),
                    prepared.max_insns,
                ))
            }
        }
    })();
    if let Some(len) = saved_strace_len
        && let Ok(mut g) = inner.strace_log.lock()
    {
        g.truncate(len);
    }
    Ok(Some(report?))
}

/// Attach a hardware fault/timing [`gndli_emu::CodeInjector`] probe onto `ChipId(0)` (and peer DMA writer probes
/// on secondary chips when applicable) prior to `machine.run_quanta`.
pub(crate) fn install_sys_attack_probe(
    attack_mode: Option<SysAttackMode>,
    machine: &mut Machine,
) -> Option<EmuAttackProbe> {
    let mode = attack_mode?;
    let probe = EmuAttackProbe::for_sys_mode(mode)?;
    if let Some(chip0) = machine.chip_mut(ChipId(0)) {
        chip0.set_code_injector(Some(probe.to_injector()));
    }
    let chip_ids: Vec<ChipId> = machine.chip_ids();
    for cid in chip_ids {
        if cid != ChipId(0)
            && let Some(peer_inj) = probe.to_peer_dma_injector()
            && let Some(peer) = machine.chip_mut(cid)
        {
            peer.set_code_injector(Some(peer_inj));
        }
    }
    Some(probe)
}

#[derive(Clone, PartialEq, Eq)]
struct SysStepOutcome {
    pc: u64,
    uart: String,
}

fn record_sys_baseline_horizon(
    machine: &mut Machine,
    board: &str,
    pre_snap: &gndli_system::MachineSnapshot,
    horizon: usize,
) -> Result<Vec<SysStepOutcome>, AgentError> {
    machine.restore(pre_snap)?;
    let mut out = Vec::with_capacity(horizon + 1);
    let init_pc = machine.chip(ChipId(0)).map_or(0, |c| c.emu().pc().offset);
    let (init_uart, _cp) = crate::session_sys::collect_board_uart(machine, board);
    out.push(SysStepOutcome {
        pc: init_pc,
        uart: init_uart,
    });
    for _ in 0..horizon {
        let _ex = machine.step_chip(ChipId(0), 1)?;
        let pc = machine.chip(ChipId(0)).map_or(0, |c| c.emu().pc().offset);
        let (uart, _cp) = crate::session_sys::collect_board_uart(machine, board);
        out.push(SysStepOutcome { pc, uart });
    }
    machine.restore(pre_snap)?;
    Ok(out)
}

fn sys_contract_hash(machine: &Machine, board: &str) -> [u8; 32] {
    let pc = machine.chip(ChipId(0)).map_or(0, |c| c.emu().pc().offset);
    let (uart, _cp) = crate::session_sys::collect_board_uart(machine, board);
    let mut h = blake3::Hasher::new();
    let _a = h.update(b"gndli::revizor::sys::v1\0");
    let _b = h.update(&pc.to_le_bytes());
    let _c = h.update(uart.as_bytes());
    *h.finalize().as_bytes()
}

fn primary_secret_reg_for_board(board: &str) -> &'static str {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc" => "x0",
        "arm_virt" | "cortex_m33_tz" => "r0",
        "riscv64_virt" => "a0",
        "x86_64_pc" => "RAX",
        _ => "x0",
    }
}

/// Complete the hardware fault-tolerance and timing/speculation phase for `sys_boot` (detaching any `ChipId(0)` probe cleanly).
pub(crate) fn run_sys_attack_if_enabled(
    attack_mode: Option<SysAttackMode>,
    probe: Option<&EmuAttackProbe>,
    pre_snap: Option<&gndli_system::MachineSnapshot>,
    machine: &mut Machine,
    board: &str,
    quanta: u64,
) -> Result<Option<AttackReportDto>, AgentError> {
    let chip_ids: Vec<ChipId> = machine.chip_ids();
    for cid in chip_ids {
        if let Some(chip) = machine.chip_mut(cid) {
            chip.set_code_injector(None);
        }
    }
    let Some(mode) = attack_mode else {
        return Ok(None);
    };
    match mode {
        SysAttackMode::Rowhammer
        | SysAttackMode::WeakMem
        | SysAttackMode::DmaToctou
        | SysAttackMode::StaleIotlb
        | SysAttackMode::Speculation => Ok(probe.map(EmuAttackProbe::finish_single_run)),
        SysAttackMode::Glitch => {
            let Some(snap) = pre_snap else {
                return Ok(None);
            };
            let post_snap = machine.snapshot()?;
            let rep = run_sys_glitch_sweep(machine, board, snap, quanta);
            machine.restore(&post_snap)?;
            Ok(Some(rep?))
        }
        SysAttackMode::Revizor => {
            let Some(snap) = pre_snap else {
                return Ok(None);
            };
            let post_snap = machine.snapshot()?;
            let baseline_contract = sys_contract_hash(machine, board);
            let baseline_trace = probe
                .and_then(EmuAttackProbe::take_ct_trace)
                .unwrap_or_default();
            let reg_name = primary_secret_reg_for_board(board);
            let alt_trace = Arc::new(Mutex::new(CtTrace::default()));
            machine.restore(snap)?;
            if let Some(chip0) = machine.chip_mut(ChipId(0)) {
                if let Ok(orig) = chip0.emu().get_reg(reg_name) {
                    let _set = chip0.emu_mut().set_reg(reg_name, orig ^ 1);
                }
                chip0.set_code_injector(Some(Box::new(CtTraceInjector(Arc::clone(&alt_trace)))));
            }
            let _alt_rep = machine.run_quanta(quanta)?;
            let alt_contract = sys_contract_hash(machine, board);
            if let Some(chip0) = machine.chip_mut(ChipId(0)) {
                chip0.set_code_injector(None);
            }
            machine.restore(&post_snap)?;
            let alt = match alt_trace.lock() {
                Ok(g) => g.clone(),
                Err(_p) => CtTrace::default(),
            };
            let contracts = [baseline_contract, alt_contract];
            let hw_traces = [baseline_trace, alt];
            let violation = RevizorMrt::check(&contracts, &hw_traces);
            Ok(Some(AttackReportDto::Revizor {
                secret_reg: Some(reg_name.to_string()),
                inputs_checked: 2,
                contract_matched: baseline_contract == alt_contract,
                verified: violation.is_none(),
                violation,
            }))
        }
    }
}

fn run_sys_glitch_sweep(
    machine: &mut Machine,
    board: &str,
    pre_snap: &gndli_system::MachineSnapshot,
    quanta: u64,
) -> Result<AttackReportDto, AgentError> {
    let faults: Vec<GlitchKind> = match board {
        "x86_64_pc" => vec![
            GlitchKind::InstructionSkip { insn_len: 1 },
            GlitchKind::InstructionSkip { insn_len: 2 },
        ],
        "cortex_m33_tz" => vec![GlitchKind::InstructionSkip { insn_len: 2 }],
        _ => vec![GlitchKind::InstructionSkip { insn_len: 4 }],
    };
    let steps = quanta.min(DEFAULT_GLITCH_STEPS);
    let tail = DEFAULT_GLITCH_TAIL_INSNS;
    let horizon = usize::try_from(steps.saturating_add(1).saturating_add(tail)).unwrap_or(0);
    let baseline = record_sys_baseline_horizon(machine, board, pre_snap, horizon)?;
    let faults_len = faults.len().max(1);
    let mut trial_idx = 0usize;
    let hits = SnapshotGlitchSweep::run(machine, ChipId(0), steps, tail, &faults, |m| {
        let step = trial_idx / faults_len;
        trial_idx = trial_idx.saturating_add(1);
        let idx = step
            .saturating_add(1)
            .saturating_add(usize::try_from(tail).unwrap_or(0))
            .min(horizon);
        let expected = &baseline[idx];
        let pc = m.chip(ChipId(0)).map_or(0, |c| c.emu().pc().offset);
        let (uart, _cp) = crate::session_sys::collect_board_uart(m, board);
        pc != expected.pc || uart != expected.uart
    })?;
    Ok(AttackReportDto::SysGlitch {
        steps_swept: steps,
        tail_insns: tail,
        hit_count: hits.len(),
        hits,
    })
}
