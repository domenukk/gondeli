//! Dynamic verification rungs `F3` (differential function execution) and `F4` (TTD replay
//! parity) wired onto [`crate::ProjectSession::verify_rungs_with`], plus the optional external
//! `qemu-user` oracle for recompilation verification (denied under `--secure`).

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::sync::Arc;

use gndli_core::{Address, ArchId, Endianness, Function};
use gndli_emu::{EmuExit, EmuSnapshot, Emulator, EmulatorConfig};
use gndli_query::{
    DiffInput, DiffTrace, QueryError, Rung, RungOutcome, RungStatus, TtdParityRun, verify_f3,
    verify_f4, verify_f4_replay,
};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::session::SessionInner;
use crate::session_emu::{EmuRunRequest, populate_emu_from_request};

/// Default per-run instruction budget for `F3` / `F4` executions.
pub const DEFAULT_DYN_RUNG_MAX_INSNS: u64 = 100_000;
/// Hard upper bound accepted for [`DynRungOptions::max_insns`].
pub const MAX_DYN_RUNG_MAX_INSNS: u64 = 50_000_000;
/// Default TTD checkpoint interval (instructions) for `F4` replay.
pub const DEFAULT_F4_CHECKPOINT_INTERVAL: u64 = 1_000;
/// Hard upper bound on caller-supplied `F3` input vectors.
pub const MAX_F3_INPUTS: usize = 256;
/// Unmapped return-address sentinel planted as the caller frame for function-level runs.
const RETURN_SENTINEL: u64 = 0x0dea_d0f0;
/// Headroom kept below the emulator scratch-stack top for the synthetic caller frame.
const STACK_HEADROOM: u64 = 0x100;
/// Prefix of positional argument names in [`DiffInput::args`] (`arg0`, `arg1`, ...).
const POSITIONAL_ARG_PREFIX: &str = "arg";
/// Pointer width (bytes) of 32-bit targets.
const PTR_BYTES_32: usize = 4;
/// Pointer width (bytes) of 64-bit targets.
const PTR_BYTES_64: usize = 8;
/// Number of positional arguments in each built-in default `F3` vector.
const DEFAULT_F3_ARITY: usize = 4;
/// Deterministic default `F3` argument vectors used when the caller supplies none.
const DEFAULT_F3_VECTORS: [[u128; DEFAULT_F3_ARITY]; 4] = [
    [0, 0, 0, 0],
    [1, 2, 3, 4],
    [0xff, 0x7f, 0x80, 0x1],
    [0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 0x10],
];

/// Optional knobs for the dynamic `F3` / `F4` rungs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DynRungOptions {
    /// Differential `F3` input vectors (`argN` positional names or raw SLEIGH register names).
    /// Built-in deterministic vectors are used when empty.
    pub f3_inputs: Vec<DiffInput>,
    /// Per-run instruction budget (defaults to [`DEFAULT_DYN_RUNG_MAX_INSNS`]).
    pub max_insns: Option<u64>,
    /// TTD checkpoint interval for `F4` replay (defaults to [`DEFAULT_F4_CHECKPOINT_INTERVAL`]).
    pub f4_checkpoint_interval: Option<u64>,
    /// Pre-recorded TTD parity runs; when present `F4` compares them via `verify_f4` instead
    /// of performing a live deterministic replay.
    pub f4_parity: Option<F4ParityPair>,
}

/// Pair of captured [`TtdParityRun`]s compared by the `F4` rung.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct F4ParityPair {
    /// Original-binary TTD run.
    pub orig: TtdParityRun,
    /// Candidate TTD run.
    pub cand: TtdParityRun,
}

impl DynRungOptions {
    /// Validate caller-supplied bounds.
    pub fn validate(&self) -> Result<(), AgentError> {
        if self.f3_inputs.len() > MAX_F3_INPUTS {
            return Err(AgentError::InvalidArgument(format!(
                "too many F3 inputs ({} > {MAX_F3_INPUTS})",
                self.f3_inputs.len()
            )));
        }
        if let Some(n) = self.max_insns
            && (n == 0 || n > MAX_DYN_RUNG_MAX_INSNS)
        {
            return Err(AgentError::InvalidArgument(format!(
                "max_insns must be in 1..={MAX_DYN_RUNG_MAX_INSNS}"
            )));
        }
        if self.f4_checkpoint_interval == Some(0) {
            return Err(AgentError::InvalidArgument(
                "f4_checkpoint_interval must be >= 1".to_string(),
            ));
        }
        Ok(())
    }

    fn budget(&self) -> u64 {
        self.max_insns.unwrap_or(DEFAULT_DYN_RUNG_MAX_INSNS)
    }
}

/// How the synthetic caller frame transfers control back on return.
#[derive(Clone, Copy, Debug)]
enum LinkKind {
    /// Return address pushed on the stack (`x86`, `x86_64`).
    StackPush,
    /// Return address held in a link register.
    Register(&'static str),
}

/// Minimal integer calling-convention description for function-level differential runs.
#[derive(Clone, Copy, Debug)]
struct CallAbi {
    args: &'static [&'static str],
    ret: &'static str,
    sp: &'static str,
    link: LinkKind,
    ptr_bytes: usize,
    /// Extra register that must hold the callee entry (MIPS PIC `t9`).
    entry_reg: Option<&'static str>,
}

const fn call_abi(arch: ArchId) -> Option<CallAbi> {
    let abi = match arch {
        ArchId::X86_64 => CallAbi {
            args: &["RDI", "RSI", "RDX", "RCX", "R8", "R9"],
            ret: "RAX",
            sp: "RSP",
            link: LinkKind::StackPush,
            ptr_bytes: PTR_BYTES_64,
            entry_reg: None,
        },
        ArchId::X86 => CallAbi {
            args: &[],
            ret: "EAX",
            sp: "ESP",
            link: LinkKind::StackPush,
            ptr_bytes: PTR_BYTES_32,
            entry_reg: None,
        },
        ArchId::Aarch64 => CallAbi {
            args: &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"],
            ret: "x0",
            sp: "sp",
            link: LinkKind::Register("x30"),
            ptr_bytes: PTR_BYTES_64,
            entry_reg: None,
        },
        ArchId::Arm | ArchId::Thumb => CallAbi {
            args: &["r0", "r1", "r2", "r3"],
            ret: "r0",
            sp: "sp",
            link: LinkKind::Register("lr"),
            ptr_bytes: PTR_BYTES_32,
            entry_reg: None,
        },
        ArchId::Riscv64 | ArchId::Riscv32 => CallAbi {
            args: &["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"],
            ret: "a0",
            sp: "sp",
            link: LinkKind::Register("ra"),
            ptr_bytes: if matches!(arch, ArchId::Riscv64) {
                PTR_BYTES_64
            } else {
                PTR_BYTES_32
            },
            entry_reg: None,
        },
        ArchId::Mips32 | ArchId::Mips64 => CallAbi {
            args: &["a0", "a1", "a2", "a3"],
            ret: "v0",
            sp: "sp",
            link: LinkKind::Register("ra"),
            ptr_bytes: if matches!(arch, ArchId::Mips64) {
                PTR_BYTES_64
            } else {
                PTR_BYTES_32
            },
            entry_reg: Some("t9"),
        },
        ArchId::Custom(_) => return None,
    };
    Some(abi)
}

const fn ptr_mask(ptr_bytes: usize) -> u128 {
    if ptr_bytes >= PTR_BYTES_64 {
        u64::MAX as u128
    } else {
        u32::MAX as u128
    }
}

/// Isolated emulator plus its pristine post-population snapshot.
struct DynHarness {
    emu: Emulator,
    initial: EmuSnapshot,
    abi: CallAbi,
    space: gndli_core::AddressSpaceId,
    endian: Endianness,
}

impl DynHarness {
    fn spawn(inner: &mut SessionInner) -> Result<Self, AgentError> {
        let view = inner.view()?;
        let arch = view.arch();
        let abi = call_abi(arch).ok_or_else(|| {
            AgentError::Unsupported(format!("no F3/F4 call ABI for architecture {arch:?}"))
        })?;
        let isa = inner.ensure_isa()?;
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        emu.set_config(EmulatorConfig {
            mark_executed_code: false,
            ..*emu.config()
        });
        let req = EmuRunRequest {
            reset: true,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        };
        let _env = populate_emu_from_request(inner, &mut emu, &isa, &req)?;
        let initial = emu.snapshot();
        Ok(Self {
            emu,
            initial,
            abi,
            space: isa.info().default_space,
            endian: view.endian(),
        })
    }

    fn reg_err(name: &str, err: impl core::fmt::Display) -> QueryError {
        QueryError::VerifyError(format!("register `{name}`: {err}"))
    }

    /// Restore the pristine state and build a synthetic call frame for `entry` with `input`.
    fn prepare_call(&mut self, entry: Address, input: &DiffInput) -> Result<(), QueryError> {
        if !input.stdin.is_empty() {
            return Err(QueryError::VerifyError(
                "function-level F3 runs do not model stdin".to_string(),
            ));
        }
        self.emu.restore(&self.initial);
        let abi = self.abi;
        let ptr = abi.ptr_bytes as u64;
        let mut stack_args: Vec<u128> = Vec::new();
        for (name, &val) in &input.args {
            let positional = match name.strip_prefix(POSITIONAL_ARG_PREFIX) {
                Some(digits)
                    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) =>
                {
                    Some(digits.parse::<usize>().map_err(|e| {
                        QueryError::VerifyError(format!("argument index `{name}`: {e}"))
                    })?)
                }
                _ => None,
            };
            match positional {
                Some(idx) => match abi.args.get(idx) {
                    Some(reg) => self
                        .emu
                        .set_reg(reg, val)
                        .map_err(|e| Self::reg_err(reg, e))?,
                    None if matches!(abi.link, LinkKind::StackPush) => {
                        let slot = idx - abi.args.len();
                        if stack_args.len() <= slot {
                            stack_args.resize(slot + 1, 0);
                        }
                        stack_args[slot] = val;
                    }
                    None => {
                        return Err(QueryError::VerifyError(format!(
                            "positional `{name}` exceeds the {} register arguments",
                            abi.args.len()
                        )));
                    }
                },
                None => self
                    .emu
                    .set_reg(name, val)
                    .map_err(|e| Self::reg_err(name, e))?,
            }
        }
        let top = gndli_emu::DEFAULT_STACK_TOP.saturating_sub(STACK_HEADROOM);
        let frame_slots = stack_args.len() as u64 + 1;
        let sp = top.saturating_sub(frame_slots.saturating_mul(ptr)) & !(ptr - 1);
        match abi.link {
            LinkKind::StackPush => {
                let mmu = self.emu.mmu_mut();
                mmu.write_int(
                    Address::new(self.space, sp),
                    u128::from(RETURN_SENTINEL),
                    abi.ptr_bytes,
                    self.endian,
                )
                .map_err(|e| QueryError::VerifyError(format!("push return address: {e:?}")))?;
                for (i, &val) in stack_args.iter().enumerate() {
                    let addr = sp.saturating_add((i as u64 + 1).saturating_mul(ptr));
                    mmu.write_int(
                        Address::new(self.space, addr),
                        val,
                        abi.ptr_bytes,
                        self.endian,
                    )
                    .map_err(|e| QueryError::VerifyError(format!("push argument: {e:?}")))?;
                }
            }
            LinkKind::Register(lr) => self
                .emu
                .set_reg(lr, u128::from(RETURN_SENTINEL))
                .map_err(|e| Self::reg_err(lr, e))?,
        }
        self.emu
            .set_reg(abi.sp, u128::from(sp))
            .map_err(|e| Self::reg_err(abi.sp, e))?;
        if let Some(reg) = abi.entry_reg {
            self.emu
                .set_reg(reg, u128::from(entry.offset))
                .map_err(|e| Self::reg_err(reg, e))?;
        }
        self.emu.set_pc(entry);
        Ok(())
    }

    /// Execute `entry` with `input` and capture its return-value trace.
    fn run_call(
        &mut self,
        entry: Address,
        input: &DiffInput,
        max_insns: u64,
    ) -> Result<DiffTrace, QueryError> {
        self.prepare_call(entry, input)?;
        let sentinel = Address::new(self.space, RETURN_SENTINEL);
        self.emu.add_breakpoint(sentinel);
        let exit = self.emu.run(max_insns);
        let _removed = self.emu.remove_breakpoint(sentinel);
        match exit {
            EmuExit::Breakpoint(addr) if addr.offset == RETURN_SENTINEL => {
                let raw = self
                    .emu
                    .get_reg(self.abi.ret)
                    .map_err(|e| Self::reg_err(self.abi.ret, e))?;
                Ok(DiffTrace {
                    ret: Some(raw & ptr_mask(self.abi.ptr_bytes)),
                    ..DiffTrace::default()
                })
            }
            EmuExit::StepLimit => Err(QueryError::VerifyError(format!(
                "instruction budget of {max_insns} exhausted before return"
            ))),
            other => Err(QueryError::VerifyError(format!(
                "abnormal exit before return: {other:?}"
            ))),
        }
    }
}

fn inconclusive(rung: Rung, reason: impl Into<String>) -> RungOutcome {
    RungOutcome {
        rung,
        status: RungStatus::Inconclusive {
            reason: reason.into(),
        },
        score_bps: None,
    }
}

fn default_f3_inputs() -> Vec<DiffInput> {
    DEFAULT_F3_VECTORS
        .iter()
        .map(|vector| DiffInput {
            args: vector
                .iter()
                .enumerate()
                .map(|(i, &v)| (format!("{POSITIONAL_ARG_PREFIX}{i}"), v))
                .collect(),
            stdin: Vec::new(),
        })
        .collect()
}

/// `F3`: differential execution of `orig` vs `cand` over caller or default input vectors.
pub(crate) fn run_f3(
    inner: &mut SessionInner,
    orig: &Function,
    cand: &Function,
    opts: &DynRungOptions,
) -> RungOutcome {
    let harness = match DynHarness::spawn(inner) {
        Ok(h) => RefCell::new(h),
        Err(err) => return inconclusive(Rung::F3, format!("F3 harness unavailable: {err}")),
    };
    let inputs = if opts.f3_inputs.is_empty() {
        default_f3_inputs()
    } else {
        opts.f3_inputs.clone()
    };
    let (orig_entry, cand_entry) = (orig.entry, cand.entry);
    let run_orig =
        |input: &DiffInput, budget: u64| harness.borrow_mut().run_call(orig_entry, input, budget);
    let run_cand =
        |input: &DiffInput, budget: u64| harness.borrow_mut().run_call(cand_entry, input, budget);
    verify_f3(run_orig, run_cand, &inputs, opts.budget())
}

/// `F4`: compare pre-recorded TTD parity runs, or perform a live deterministic TTD replay of
/// `func` (or the program entry when `func` is `None`).
pub(crate) fn run_f4(
    inner: &mut SessionInner,
    func: Option<&Function>,
    opts: &DynRungOptions,
) -> RungOutcome {
    if let Some(pair) = &opts.f4_parity {
        return verify_f4(&pair.orig, &pair.cand);
    }
    let mut harness = match DynHarness::spawn(inner) {
        Ok(h) => h,
        Err(err) => return inconclusive(Rung::F4, format!("F4 harness unavailable: {err}")),
    };
    if let Some(f) = func
        && let Err(err) = harness.prepare_call(f.entry, &DiffInput::default())
    {
        return inconclusive(Rung::F4, format!("F4 call frame setup failed: {err}"));
    }
    let initial = harness.emu.snapshot();
    let interval = opts
        .f4_checkpoint_interval
        .unwrap_or(DEFAULT_F4_CHECKPOINT_INTERVAL);
    match verify_f4_replay(&mut harness.emu, &initial, opts.budget(), interval) {
        Ok((outcome, _digest, _log)) => outcome,
        Err(err) => inconclusive(Rung::F4, format!("F4 replay failed: {err}")),
    }
}

/// Live external `qemu-user` oracle request for recompilation verification.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecompOracleRequest {
    /// Caller-trusted reference binary executed under the oracle.
    pub binary: std::path::PathBuf,
    /// Optional caller-trusted `qemu-<arch>` user-mode emulator path.
    pub qemu: Option<std::path::PathBuf>,
    /// Live cases executed against both the oracle and the compiled candidate.
    pub cases: Vec<gndli_query::QemuOracleCase>,
    /// Optional per-case timeout in milliseconds.
    pub timeout_ms: Option<u64>,
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::session::ProjectSession {
    /// Recompilation verification (`L0`/`L1`/`L2`) with a live external `qemu-user` oracle.
    ///
    /// Strictly denied under `--secure` (host subprocess execution) and under
    /// `DecompilePolicy::Forbidden`.
    pub fn verify_recomp_with_oracle_dto(
        &self,
        profile: gndli_query::BuildProfile,
        unverified_source: bool,
        oracle_req: &RecompOracleRequest,
    ) -> Result<gndli_query::VerifyRecompReport, AgentError> {
        use gndli_query::{QemuCliOracle, VerifyRecompConfig, VerifyRecompEngine};
        let (sandbox, policy, revision, big_endian) = {
            let inner = self.lock()?;
            let view = inner.view()?;
            (
                inner.sandbox_mode,
                inner.analysis_policy,
                view.revision(),
                view.endian() == Endianness::Big,
            )
        };
        if sandbox.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{}external qemu-user oracle verification is forbidden in --secure mode",
                crate::error::SANDBOX_VIOLATION_PREFIX
            )));
        }
        policy.check_decompile("verify_recomp_oracle")?;
        if oracle_req.cases.is_empty() {
            return Err(AgentError::InvalidArgument(
                "qemu oracle verification requires at least one case".to_string(),
            ));
        }
        let source = match profile {
            gndli_query::BuildProfile::Rust2024 => self.export_rs(None, None)?.source,
            gndli_query::BuildProfile::Faithful | gndli_query::BuildProfile::StrictIsoC11 => {
                self.export_c(None)?.source
            }
        };
        let cfg = VerifyRecompConfig {
            profile,
            secure: false,
            policy: policy.decompile,
            big_endian,
            unverified_source,
            ..VerifyRecompConfig::default()
        };
        let timeout = oracle_req.timeout_ms.unwrap_or(cfg.timeout_ms);
        let oracle = QemuCliOracle::new(
            oracle_req.binary.clone(),
            oracle_req.qemu.clone(),
            None,
            false,
            timeout,
        );
        let engine = VerifyRecompEngine::new(cfg);
        let inputs = gndli_query::VerifyRecompInputs {
            revision,
            oracle: Some(&oracle),
            oracle_cases: &oracle_req.cases,
            ..gndli_query::VerifyRecompInputs::default()
        };
        Ok(engine.verify_source(&source, &inputs)?)
    }
}
