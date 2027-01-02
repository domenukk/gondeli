//! Live Tier-0 `gndli-emu` + time-travel debugging (TTD) RPC handlers for [`crate::Workbench`].
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic (`BTreeMap` only), and zero external
//! WebAssembly imports on `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId, Perms};
use gndli_emu::{
    CpuState, DEFAULT_STACK_TOP, EmuExit, Emulator, EmulatorConfig, FidelityTracker, LinuxUserEnv,
    NondetSource, PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu, SyscallHandler, SyscallKind, TtdCursor,
    TtdSession,
};
use gndli_sleigh::{CompiledIsa, IsaInfo};

use crate::engine::{MAX_INPUT_BYTES, Workbench};
use crate::error::WebError;
use crate::format::{decode_hex, format_hex_u64};
use crate::rpc_types::{
    AddrInput, EmuRunParams, EmuStepParams, EmuSummaryResponse, FidelityHitDto, FidelitySummaryDto,
    TtdSeekParams, opt_addr_u64,
};

/// Default Linux user-mode scratch stack mapped for browser emulation (`2 MiB`).
pub(crate) const WEB_EMU_STACK_SIZE: u64 = 2 * 1024 * 1024;

/// Maximum instruction budget per single `emu_run` call in the browser (`100_000_000`).
pub(crate) const MAX_WEB_EMU_INSNS: u64 = 100_000_000;

/// Maximum instruction count per single `emu_step` call (`10_000`).
const MAX_WEB_STEP_INSNS: u64 = 10_000;

/// Default instruction budget when `max_insns` is omitted from `emu_run`.
const DEFAULT_WEB_EMU_INSNS: u64 = 1_000;

/// Default base load address for raw hex snippets in `emu_run`.
const DEFAULT_RAW_EMU_BASE: u64 = 0x1000;

/// Default stack pointer alignment headroom below `DEFAULT_STACK_TOP`.
const STACK_TOP_ALIGNMENT_GAP: u64 = 16;

/// Default checkpoint interval for TTD recording sessions.
const DEFAULT_TTD_CHECKPOINT_INTERVAL: u64 = 256;

/// Fallback count of ISA registers inspected when `canonical_regs` returns empty.
const FALLBACK_REG_PREVIEW_COUNT: usize = 16;

/// Shared `SyscallHandler` wrapping `Arc<Mutex<LinuxUserEnv>>` for `stdout`/`stderr` capture.
struct SharedLinuxEnv(Arc<Mutex<LinuxUserEnv>>);

impl SyscallHandler for SharedLinuxEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        let mut env = self
            .0
            .lock()
            .map_err(|err| EmuExit::HostTrap(format!("linux env lock poisoned: {err}")))?;
        env.handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

/// Mutable emulator + TTD session state owned by [`Workbench`].
#[derive(Default)]
pub(crate) struct WebEmuState {
    pub(crate) emu: Option<Emulator>,
    pub(crate) linux_env: Option<Arc<Mutex<LinuxUserEnv>>>,
    pub(crate) ttd: Option<TtdSession>,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) last_exit: Option<String>,
}

impl fmt::Debug for WebEmuState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebEmuState")
            .field("emu_active", &self.emu.is_some())
            .field("ttd_active", &self.ttd.is_some())
            .field("stdout_len", &self.stdout.len())
            .field("stderr_len", &self.stderr.len())
            .field("exit_code", &self.exit_code)
            .field("last_exit", &self.last_exit)
            .finish()
    }
}

impl WebEmuState {
    pub(crate) fn clear(&mut self) {
        self.emu = None;
        self.linux_env = None;
        self.ttd = None;
        self.stdout.clear();
        self.stderr.clear();
        self.exit_code = None;
        self.last_exit = None;
    }

    pub(crate) fn sync_linux_streams(&mut self) {
        if let Some(ref shared) = self.linux_env
            && let Ok(env) = shared.lock()
        {
            self.stdout = env.stdout().to_vec();
            self.stderr = env.stderr().to_vec();
            self.exit_code = env.exit_code();
        }
    }
}

impl Workbench {
    pub(crate) fn op_emu_run(
        &mut self,
        params: &EmuRunParams,
    ) -> Result<EmuSummaryResponse, WebError> {
        let isa = self.require_isa()?;
        let space = isa.info().default_space;
        let raw_bytes = match params
            .hex
            .as_deref()
            .or(params.bytes_hex.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(h) => Some(decode_hex(h, MAX_INPUT_BYTES)?),
            None => None,
        };
        let base = opt_addr_u64(params.base.as_ref(), "base")?;
        let entry = opt_addr_u64(params.entry.as_ref(), "entry")?;
        let regs = parse_regs_map(params.regs.as_ref())?;
        let record_ttd = params.record_ttd.unwrap_or(false);
        let reset = params.reset.unwrap_or(false);
        let linux_user = params.linux_user.unwrap_or(raw_bytes.is_none());
        let stdin = match params.stdin_hex.as_deref() {
            Some(h) if !h.trim().is_empty() => decode_hex(h, MAX_INPUT_BYTES)?,
            _ => Vec::new(),
        };
        let requested_insns = params.max_insns.unwrap_or(DEFAULT_WEB_EMU_INSNS);
        let fresh = reset || raw_bytes.is_some() || self.emu_state.emu.is_none();

        if fresh {
            self.jit_state.invalidate_on_reset();
            let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
            emu.set_config(EmulatorConfig {
                mark_executed_code: true,
                ..*emu.config()
            });
            self.emu_state.clear();
            let linux_env = populate_web_emu(
                self.db.as_ref(),
                self.load_report(),
                &mut emu,
                &isa,
                WebEmuInit {
                    raw_bytes: raw_bytes.as_deref(),
                    base,
                    entry,
                    linux_user,
                    stdin,
                },
            )?;
            self.emu_state.linux_env = linux_env;
            self.emu_state.emu = Some(emu);
        } else if let Some(ep) = entry
            && let Some(ref mut emu) = self.emu_state.emu
        {
            emu.set_pc(Address::new(space, ep));
        }

        let emu = self.emu_state.emu.as_mut().ok_or(WebError::NoEmulator)?;
        for (name, &val) in &regs {
            emu.set_reg(name, val)?;
        }
        if let Some(ref bps) = params.breakpoints {
            let parsed = parse_breakpoints(bps, space)?;
            let existing: Vec<Address> = emu.breakpoints().iter().copied().collect();
            for old in existing {
                emu.remove_breakpoint(old);
            }
            for bp in parsed {
                emu.add_breakpoint(bp);
            }
        }

        if record_ttd && self.emu_state.ttd.is_none() {
            let snap = emu.snapshot();
            self.emu_state.ttd = Some(TtdSession::new(snap, DEFAULT_TTD_CHECKPOINT_INTERVAL));
        }

        let exit_str = if requested_insns == 0 && reset {
            "reset".to_string()
        } else {
            let budget = requested_insns.clamp(1, MAX_WEB_EMU_INSNS);
            let exit = if let Some(ref mut ttd) = self.emu_state.ttd {
                ttd.record_run(emu, budget)
            } else {
                emu.run(budget)
            };
            exit.to_string()
        };
        self.emu_state.last_exit = Some(exit_str.clone());
        self.emu_state.sync_linux_streams();
        if let Some(ref mut emu) = self.emu_state.emu
            && !emu.drain_smc_events().is_empty()
        {
            self.jit_state.bump_smc_epoch();
        }
        build_emu_summary(&self.emu_state, &isa, &exit_str)
    }

    pub(crate) fn op_emu_step(
        &mut self,
        params: &EmuStepParams,
    ) -> Result<EmuSummaryResponse, WebError> {
        let isa = self.require_isa()?;
        let count = params.count.unwrap_or(1).clamp(1, MAX_WEB_STEP_INSNS);
        if self.emu_state.emu.is_none() {
            let init = EmuRunParams {
                reset: Some(true),
                max_insns: Some(0),
                record_ttd: Some(params.record_ttd.unwrap_or(true)),
                ..EmuRunParams::default()
            };
            let _res = self.op_emu_run(&init)?;
        }
        let emu = self.emu_state.emu.as_mut().ok_or(WebError::NoEmulator)?;
        let exit = if let Some(ref mut ttd) = self.emu_state.ttd {
            ttd.record_run(emu, count)
        } else {
            emu.run(count)
        };
        let exit_str = exit.to_string();
        self.emu_state.last_exit = Some(exit_str.clone());
        self.emu_state.sync_linux_streams();
        if let Some(ref mut emu) = self.emu_state.emu
            && !emu.drain_smc_events().is_empty()
        {
            self.jit_state.bump_smc_epoch();
        }
        build_emu_summary(&self.emu_state, &isa, &exit_str)
    }

    pub(crate) fn op_emu_regs(&self) -> Result<EmuSummaryResponse, WebError> {
        let isa = self.require_isa()?;
        let exit_str = self
            .emu_state
            .last_exit
            .as_deref()
            .unwrap_or("ready")
            .to_string();
        build_emu_summary(&self.emu_state, &isa, &exit_str)
    }

    pub(crate) fn op_ttd_seek(
        &mut self,
        params: &TtdSeekParams,
    ) -> Result<EmuSummaryResponse, WebError> {
        self.jit_state.invalidate_on_reset();
        let isa = self.require_isa()?;
        let action = params.action.as_deref().unwrap_or("seek");
        let space = isa.info().default_space;
        let emu = self.emu_state.emu.as_mut().ok_or(WebError::NoEmulator)?;
        let ttd = self.emu_state.ttd.as_mut().ok_or(WebError::NoTtdSession)?;
        let exit_str = match action {
            "seek" => {
                let target = params.icount.ok_or_else(|| {
                    WebError::invalid_param("icount", "expected unsigned integer")
                })?;
                ttd.seek(emu, TtdCursor::at_icount(target))?.to_string()
            }
            "reverse_step" | "bs" => {
                let count = params.count.unwrap_or(1).clamp(1, MAX_WEB_STEP_INSNS);
                ttd.reverse_step(emu, count)?.to_string()
            }
            "reverse_continue" | "bc" => {
                let bp_set = match params.breakpoints.as_ref() {
                    Some(list) => parse_breakpoints(list, space)?,
                    None => emu.breakpoints().clone(),
                };
                if bp_set.is_empty() {
                    let min = ttd.min_cursor();
                    let _seek = ttd.seek(emu, min)?;
                    "reverse_start".to_string()
                } else {
                    match ttd.reverse_continue(emu, &bp_set)? {
                        Some(_cursor) => "reverse_breakpoint".to_string(),
                        None => {
                            let min = ttd.min_cursor();
                            let _seek = ttd.seek(emu, min)?;
                            "reverse_start".to_string()
                        }
                    }
                }
            }
            other => {
                return Err(WebError::invalid_param(
                    "action",
                    format!(
                        "expected `seek`, `reverse_step` (`bs`), or `reverse_continue` (`bc`), got `{other}`"
                    ),
                ));
            }
        };
        self.emu_state.last_exit = Some(exit_str.clone());
        self.emu_state.sync_linux_streams();
        if let Some(ref mut emu) = self.emu_state.emu
            && !emu.drain_smc_events().is_empty()
        {
            self.jit_state.bump_smc_epoch();
        }
        build_emu_summary(&self.emu_state, &isa, &exit_str)
    }
}

struct WebEmuInit<'a> {
    raw_bytes: Option<&'a [u8]>,
    base: Option<u64>,
    entry: Option<u64>,
    linux_user: bool,
    stdin: Vec<u8>,
}

fn populate_web_emu(
    db: Option<&gndli_core::ProgramDb>,
    report: Option<&gndli_loader::LoadReport>,
    emu: &mut Emulator,
    isa: &CompiledIsa,
    init: WebEmuInit<'_>,
) -> Result<Option<Arc<Mutex<LinuxUserEnv>>>, WebError> {
    let WebEmuInit {
        raw_bytes,
        base,
        entry,
        linux_user,
        stdin,
    } = init;
    let space = isa.info().default_space;
    if let Some(code) = raw_bytes {
        let load_base = base.unwrap_or(DEFAULT_RAW_EMU_BASE);
        let page_base = load_base & !PAGE_MASK;
        let end = load_base
            .saturating_add(code.len() as u64)
            .max(load_base.saturating_add(1));
        let page_len = end
            .saturating_sub(page_base)
            .div_ceil(PAGE_SIZE as u64)
            .saturating_mul(PAGE_SIZE as u64);
        emu.mmu_mut()
            .map_range(
                Address::new(space, page_base),
                page_len,
                PagePerm::RWX | PagePerm::INIT,
            )
            .map_err(|f| WebError::Emu(gndli_emu::EmuError::Memory(f)))?;
        emu.mmu_mut()
            .write_bytes_raw(Address::new(space, load_base), code, true)
            .map_err(|f| WebError::Emu(gndli_emu::EmuError::Memory(f)))?;
        let stack_base = DEFAULT_STACK_TOP.saturating_sub(WEB_EMU_STACK_SIZE);
        if stack_base >= page_base.saturating_add(page_len) {
            let _mapped = emu.mmu_mut().map_range(
                Address::new(space, stack_base),
                WEB_EMU_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            );
        }
        emu.set_pc(Address::new(space, entry.unwrap_or(load_base)));
    } else {
        let view = db.ok_or(WebError::NoBinaryLoaded)?.view();
        for seg in view.segments() {
            let p_start = seg.range.start & !PAGE_MASK;
            let p_end = seg
                .range
                .end
                .div_ceil(PAGE_SIZE as u64)
                .saturating_mul(PAGE_SIZE as u64);
            let p_len = p_end.saturating_sub(p_start).max(PAGE_SIZE as u64);
            emu.mmu_mut()
                .map_range(
                    Address::new(seg.range.space, p_start),
                    p_len,
                    perms_to_page_perm(seg.perms) | PagePerm::INIT,
                )
                .map_err(|f| WebError::Emu(gndli_emu::EmuError::Memory(f)))?;
            if !seg.bytes.is_empty() {
                emu.mmu_mut()
                    .write_bytes_raw(
                        Address::new(seg.range.space, seg.range.start),
                        &seg.bytes,
                        true,
                    )
                    .map_err(|f| WebError::Emu(gndli_emu::EmuError::Memory(f)))?;
            }
        }
        let stack_base = DEFAULT_STACK_TOP.saturating_sub(WEB_EMU_STACK_SIZE);
        emu.mmu_mut()
            .map_range(
                Address::new(space, stack_base),
                WEB_EMU_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| WebError::Emu(gndli_emu::EmuError::Memory(f)))?;
        if let Some(sp_name) = emu.isa_info().stack_pointer.clone() {
            let _set = emu.set_reg(
                &sp_name,
                u128::from(DEFAULT_STACK_TOP - STACK_TOP_ALIGNMENT_GAP),
            );
        }
        let ep = entry
            .or_else(|| report.and_then(|r| r.entry_points.first().map(|a| a.offset)))
            .or_else(|| view.functions().next().map(|f| f.entry.offset))
            .unwrap_or(0);
        emu.set_pc(Address::new(space, ep));
    }

    if linux_user {
        let mut env = LinuxUserEnv::new();
        if !stdin.is_empty() {
            env.set_stdin(stdin);
        }
        let shared = Arc::new(Mutex::new(env));
        emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv(Arc::clone(&shared)))));
        Ok(Some(shared))
    } else {
        Ok(None)
    }
}

struct TtdBounds {
    min_icount: u64,
    max_icount: u64,
    active: bool,
}

fn build_emu_summary(
    state: &WebEmuState,
    isa: &CompiledIsa,
    exit: &str,
) -> Result<EmuSummaryResponse, WebError> {
    let emu = state.emu.as_ref().ok_or(WebError::NoEmulator)?;
    let mut regs = BTreeMap::new();
    for name in canonical_regs(isa.info().arch) {
        if let Ok(v) = emu.get_reg(name) {
            let _prev = regs.insert((*name).to_string(), format!("0x{v:x}"));
        }
    }
    if regs.is_empty() {
        for rdef in isa
            .registers()
            .all()
            .iter()
            .take(FALLBACK_REG_PREVIEW_COUNT)
        {
            if let Ok(v) = emu.get_reg(&rdef.name) {
                let _prev = regs.insert(rdef.name.clone(), format!("0x{v:x}"));
            }
        }
    }
    let ttd = match &state.ttd {
        Some(t) => TtdBounds {
            min_icount: t.min_cursor().icount,
            max_icount: t.max_cursor().icount,
            active: true,
        },
        None => TtdBounds {
            min_icount: 0,
            max_icount: emu.icount(),
            active: false,
        },
    };
    Ok(EmuSummaryResponse {
        exit: exit.to_string(),
        pc: format_hex_u64(emu.pc().offset),
        pc_offset: emu.pc().offset,
        icount: emu.icount(),
        min_icount: ttd.min_icount,
        max_icount: ttd.max_icount,
        ttd_active: ttd.active,
        regs,
        stdout: String::from_utf8_lossy(&state.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&state.stderr).into_owned(),
        exit_code: state.exit_code,
        fidelity: build_fidelity_summary(emu.fidelity()),
    })
}

fn build_fidelity_summary(tracker: &FidelityTracker) -> FidelitySummaryDto {
    let hits: Vec<FidelityHitDto> = tracker
        .counts()
        .iter()
        .map(|((comp, fid), &count)| FidelityHitDto {
            component: comp.clone(),
            fidelity: fid.to_string(),
            count,
        })
        .collect();
    FidelitySummaryDto {
        hits,
        total_hits: tracker.counts().values().copied().sum::<u64>(),
    }
}

fn parse_regs_map(
    regs: Option<&BTreeMap<String, AddrInput>>,
) -> Result<BTreeMap<String, u128>, WebError> {
    let mut out = BTreeMap::new();
    let Some(map) = regs else {
        return Ok(out);
    };
    for (k, v) in map {
        let parsed = v.into_u64("regs")?;
        let _prev = out.insert(k.clone(), u128::from(parsed));
    }
    Ok(out)
}

fn parse_breakpoints(
    bps: &[AddrInput],
    space: gndli_core::AddressSpaceId,
) -> Result<BTreeSet<Address>, WebError> {
    let mut out = BTreeSet::new();
    for raw in bps {
        if let AddrInput::Str(s) = raw
            && s.trim().is_empty()
        {
            continue;
        }
        let addr = raw.into_qualified(space, "breakpoints")?;
        let _inserted = out.insert(addr);
    }
    Ok(out)
}

fn perms_to_page_perm(p: Perms) -> PagePerm {
    let mut out = PagePerm::MAP;
    if p.contains(Perms::READ) {
        out |= PagePerm::READ;
    }
    if p.contains(Perms::WRITE) {
        out |= PagePerm::WRITE;
    }
    if p.contains(Perms::EXECUTE) {
        out |= PagePerm::EXEC;
    }
    out
}

pub(crate) fn canonical_regs(arch: ArchId) -> &'static [&'static str] {
    match arch {
        ArchId::X86_64 => &[
            "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP", "R8", "R9", "RIP",
        ],
        ArchId::X86 => &[
            "EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP", "EIP",
        ],
        ArchId::Aarch64 => &["x0", "x1", "x2", "x3", "x4", "x29", "x30", "sp", "pc"],
        ArchId::Arm | ArchId::Thumb => &["r0", "r1", "r2", "r3", "sp", "lr", "pc"],
        ArchId::Riscv64 | ArchId::Riscv32 => {
            &["ra", "sp", "a0", "a1", "a2", "a3", "t0", "t1", "pc"]
        }
        _ => &[],
    }
}
