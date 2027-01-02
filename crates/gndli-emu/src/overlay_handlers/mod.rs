//! `CALLOTHER` user-op dispatch, honest fidelity tracking, syscall hook, TTD nondet source,
//! and architectural ISA execution overlays (`avx512`, `sve`, `mte2`).

pub mod avx512;
mod avx512_0f;
mod avx512_ext;
pub mod mte2;
pub mod sve;
mod sve_fp_mem;
mod sve_int;

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, ArchId, Varnode};
use gndli_sleigh::{ExecutionFidelity, IsaInfo, UserOpId};
use serde::{Deserialize, Serialize};

use crate::error::EmuExit;
use crate::mem::SoftMmu;
use crate::state::CpuState;
use crate::value::Value;

/// Deterministic hit counter keyed by `(component_or_userop, ExecutionFidelity)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidelityTracker {
    counts: BTreeMap<(String, ExecutionFidelity), u64>,
}

impl FidelityTracker {
    /// Create an empty fidelity tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one invocation of `name` at `fidelity`.
    pub fn record(&mut self, name: &str, fidelity: ExecutionFidelity) {
        let key = (name.to_string(), fidelity);
        *self.counts.entry(key).or_insert(0) += 1;
    }

    /// Borrow the deterministic counts map.
    #[must_use]
    pub const fn counts(&self) -> &BTreeMap<(String, ExecutionFidelity), u64> {
        &self.counts
    }

    /// Return the total number of recorded events.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts.values().copied().sum()
    }

    /// Return the lowest (least faithful) [`ExecutionFidelity`] observed so far.
    #[must_use]
    pub fn worst_fidelity(&self) -> Option<ExecutionFidelity> {
        self.counts.keys().map(|(_, f)| *f).max()
    }

    /// Clear all recorded counts.
    pub fn clear(&mut self) {
        self.counts.clear();
    }
}

/// Source of potentially non-deterministic inputs used for deterministic record/replay (TTD).
pub trait NondetSource: Send + Sync {
    /// Return a timestamp counter value (`RDTSC` / `RDTSCP`) at `icount`.
    fn next_rdtsc(&mut self, icount: u64) -> Result<u64, String>;

    /// Fill `buf` with deterministic or recorded entropy (`getrandom`, `RDRAND`, `RDSEED`).
    fn next_random(&mut self, icount: u64, buf: &mut [u8]) -> Result<(), String>;

    /// Supply or record an external MMIO read of `buf.len()` bytes at `(space, addr)`.
    fn next_mmio_read(
        &mut self,
        icount: u64,
        space: AddressSpaceId,
        addr: u64,
        buf: &mut [u8],
    ) -> Result<(), String>;
}

/// Kind of software-trap / supervisor-call instruction invoking [`SyscallHandler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyscallKind {
    /// x86-64 `SYSCALL` / x86 `SYSENTER`.
    Syscall,
    /// x86 `INT n` / software interrupt with vector `vector`.
    Swi(u64),
    /// AArch64 `SVC #imm`.
    Svc(u64),
    /// ARM `SWI` / `SVC #imm`.
    ArmSwi(u64),
    /// RISC-V `ECALL`.
    Ecall,
}

/// Pluggable user-mode syscall / supervisor-call handler.
pub trait SyscallHandler: Send + Sync {
    /// Handle one guest syscall at `addr`.
    ///
    /// Return `Ok(Some(code))` to terminate execution with [`EmuExit::SyscallExit`],
    /// `Ok(None)` to resume execution at the next instruction, or `Err(exit)` to trap.
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit>;
}

/// Outcome returned by a [`UserOpHandler`] invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UserOpOutcome {
    /// Continue P-Code execution, optionally writing `value` to `PcodeInst::output`.
    Continue(Option<Value>),
    /// Flush instruction/decode caches (e.g. `ISB`, `FENCE.I`, `IC_IALLU`) and continue.
    FlushIcache,
    /// Update ARM/Thumb decoder ISA mode (`true` = Thumb `TMode=1`, `false` = ARM `TMode=0`).
    SetIsaMode(bool),
    /// Transfer control flow to `target` after completing the op.
    BranchTo(Address),
    /// Stop execution with `exit` (for `Halted`, `Breakpoint`, `SyscallExit`, etc.).
    Exit(EmuExit),
}

/// Mutable execution context passed into [`UserOpHandler::handle`].
pub struct UserOpContext<'a> {
    /// Emulated vCPU state.
    pub cpu: &'a mut CpuState,
    /// Guest SoftMMU.
    pub mmu: &'a mut SoftMmu,
    /// Static ISA metadata.
    pub isa: &'a IsaInfo,
    /// Address of the guest instruction executing the `CALLOTHER`.
    pub addr: Address,
    /// Fall-through address of the guest instruction.
    pub next_addr: Address,
    /// Optional attached syscall handler.
    pub syscalls: Option<&'a mut (dyn SyscallHandler + 'static)>,
    /// Optional non-determinism recorder/replayer.
    pub nondet: Option<&'a mut (dyn NondetSource + 'static)>,
    /// Honest fidelity tracker.
    pub fidelity: &'a mut FidelityTracker,
    /// Raw input varnodes for the userop arguments (excluding `inputs[0]` userop ID).
    pub arg_varnodes: &'a [Varnode],
}

/// Handler invoked whenever [`crate::Emulator`] executes a [`gndli_sleigh::PcodeOp::CallOther`].
pub trait UserOpHandler: Send + Sync {
    /// Execute userop `name` (`user_op`) with evaluated argument values (excluding `inputs[0]`,
    /// which is the constant userop ID).
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit>;
}

/// Default [`UserOpHandler`] covering foundational cross-ISA userops with
/// explicit [`ExecutionFidelity`] tags. Unrecognized ops fail closed with [`EmuExit::UnmodeledOp`].
#[derive(Clone, Debug, Default)]
pub struct DefaultUserOpHandler;

impl UserOpHandler for DefaultUserOpHandler {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let out_len = out_size.unwrap_or(8);
        match name {
            // Architectural ISA overlays (AVX-512 EVEX + opmasks, AArch64 SVE/SVE2/SME, MTE2).
            "x86_avx512_exec" => avx512::handle_avx512(user_op, args, ctx),
            "aarch64_sve_exec" => sve::handle_sve(user_op, args, ctx),
            "aarch64_mte2_exec" => mte2::handle_mte2(user_op, args, ctx),

            // Single-vCPU atomic lock brackets & data memory barriers (no-op on single core).
            "LOCK"
            | "UNLOCK"
            | "DataMemoryBarrier"
            | "DataSynchronizationBarrier"
            | "LOAcquire"
            | "LORelease"
            | "SpeculationBarrier"
            | "ErrorSynchronizationBarrier"
            | "ProfilingSynchronizationBarrier"
            | "TraceSynchronizationBarrier"
            | "ConsumptionOfSpeculativeDataBarrier"
            | "PhysicalSpeculativeStoreBypassBarrier"
            | "SpeculativeStoreBypassBarrier"
            | "ClearBranchHistory"
            | "fence"
            | "mfence"
            | "lfence"
            | "sfence"
            | "clflush"
            | "clflushopt"
            | "clwb"
            | "pause"
            | "SendEvent"
            | "SendEventLocally"
            | "Hint_Prefetch"
            | "PrefetchMemory"
            | "HintPreloadData"
            | "HintPreloadDataForWrite"
            | "HintPreloadInstruction"
            | "HintYield"
            | "HintDebug"
            | "Yield"
            | "SystemHintOp_BTI"
            | "SystemHintOp_CSDB"
            | "SystemHintOp_DGH"
            | "SystemHintOp_ESB"
            | "SystemHintOp_NOP"
            | "SystemHintOp_PSB"
            | "SystemHintOp_SB"
            | "SystemHintOp_SEVL"
            | "SystemHintOp_SEV"
            | "SystemHintOp_TSB"
            | "SystemHintOp_YIELD"
            | "prefetchnta"
            | "prefetcht0"
            | "prefetcht1"
            | "prefetcht2"
            | "prefetchw" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                Ok(UserOpOutcome::Continue(None))
            }

            // Instruction-stream synchronization barriers & I-cache invalidation.
            "InstructionSynchronizationBarrier"
            | "fence.i"
            | "fence_i"
            | "IC_IALLU"
            | "IC_IALLUIS"
            | "IC_IVAU" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                Ok(UserOpOutcome::FlushIcache)
            }

            // AArch64 DC ZVA (zero 64-byte cache line aligned block).
            "DC_ZVA" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let raw_addr = args.first().map_or(0, Value::as_u64);
                let line_addr = raw_addr & !63;
                let zeros = [0u8; 64];
                ctx.mmu
                    .write_bytes(Address::new(ctx.isa.default_space, line_addr), &zeros)
                    .map_err(|f| f.into_emu_exit())?;
                Ok(UserOpOutcome::Continue(None))
            }

            // ARM/Thumb ISA mode switch (`setISAMode(TB)`).
            "setISAMode" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let thumb = args.first().is_some_and(|v| !v.is_zero());
                Ok(UserOpOutcome::SetIsaMode(thumb))
            }

            // Exclusive monitor userops (ARM + AArch64).
            "ExclusiveAccess" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let addr = args.first().map_or(0, Value::as_u64);
                ctx.cpu.exclusive.reserve(ctx.isa.default_space, addr, 8);
                Ok(UserOpOutcome::Continue(None))
            }
            "hasExclusiveAccess" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let addr = args.first().map_or(0, Value::as_u64);
                let ok = ctx
                    .cpu
                    .exclusive
                    .check_and_clear(ctx.isa.default_space, addr);
                Ok(UserOpOutcome::Continue(Some(Value::from_bool(ok, out_len))))
            }
            "ExclusiveMonitorPass" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let addr = args.first().map_or(0, Value::as_u64);
                let ok = ctx
                    .cpu
                    .exclusive
                    .check_and_arm_pass(ctx.isa.default_space, addr);
                Ok(UserOpOutcome::Continue(Some(Value::from_bool(ok, out_len))))
            }
            "ExclusiveMonitorsStatus" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                // AArch64 STXR status: 0 = store succeeded, 1 = failed.
                let ok = ctx.cpu.exclusive.take_pending_pass();
                Ok(UserOpOutcome::Continue(Some(Value::from_bool(
                    !ok, out_len,
                ))))
            }
            "ClearExclusiveLocal" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                ctx.cpu.exclusive.clear();
                Ok(UserOpOutcome::Continue(None))
            }

            // Supervisor calls / syscalls.
            "syscall" | "sysenter" => dispatch_syscall(user_op, name, SyscallKind::Syscall, ctx),
            "swi" => {
                let vec = args.first().map_or(0, Value::as_u64);
                if vec == 3 {
                    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                    return Ok(UserOpOutcome::Exit(EmuExit::Breakpoint(ctx.addr)));
                }
                dispatch_syscall(user_op, name, SyscallKind::Swi(vec), ctx)
            }
            "CallSupervisor" => {
                let imm = args.first().map_or(0, Value::as_u64);
                dispatch_syscall(user_op, name, SyscallKind::Svc(imm), ctx)
            }
            "software_interrupt" => {
                let imm = args.first().map_or(0, Value::as_u64);
                dispatch_syscall(user_op, name, SyscallKind::ArmSwi(imm), ctx)
            }
            "ecall" => dispatch_syscall(user_op, name, SyscallKind::Ecall, ctx),

            // Breakpoints & traps.
            "ebreak" | "bkpt" | "brk" | "int3" | "swibreak" | "debugtrap" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                Ok(UserOpOutcome::Exit(EmuExit::Breakpoint(ctx.addr)))
            }
            "software_hlt" | "hlt" | "halt" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                ctx.cpu.halted = true;
                Ok(UserOpOutcome::Exit(EmuExit::Halted))
            }
            "ud2" | "trap" | "unimp" | "InvalidInstructionException" | "illegalinstruction" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                Ok(UserOpOutcome::Exit(EmuExit::HostTrap(format!(
                    "trap userop `{name}` at {}",
                    ctx.addr
                ))))
            }

            // Deterministic timestamp counter.
            "rdtsc" | "rdtscp" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let tsc = match ctx.nondet.as_deref_mut() {
                    Some(src) => src.next_rdtsc(ctx.cpu.icount).map_err(EmuExit::HostTrap)?,
                    None => ctx.cpu.icount,
                };
                Ok(UserOpOutcome::Continue(Some(Value::from_u64(tsc, out_len))))
            }

            // Deterministic hardware RNG (RDRAND / RDSEED) if emitted.
            "rdrand" | "rdseed" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let mut buf = [0u8; 8];
                let n = usize::from(out_len).min(8);
                match ctx.nondet.as_deref_mut() {
                    Some(src) => src
                        .next_random(ctx.cpu.icount, &mut buf[..n])
                        .map_err(EmuExit::HostTrap)?,
                    None => {
                        let mixed = splitmix64(ctx.cpu.icount.wrapping_add(0x9e37_79b9_7f4a_7c15));
                        buf = mixed.to_le_bytes();
                    }
                }
                let val = Value::from_u64(u64::from_le_bytes(buf), out_len);
                Ok(UserOpOutcome::Continue(Some(val)))
            }
            "rdrandIsValid" | "rdseedIsValid" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                Ok(UserOpOutcome::Continue(Some(Value::from_bool(
                    true, out_len,
                ))))
            }

            // x86 CPUID (all 17 SLEIGH leaf ops; packed as EAX, EBX, EDX, ECX per ia.sinc:3225).
            "cpuid"
            | "cpuid_basic_info"
            | "cpuid_Version_info"
            | "cpuid_cache_tlb_info"
            | "cpuid_serial_info"
            | "cpuid_Deterministic_Cache_Parameters_info"
            | "cpuid_MONITOR_MWAIT_Features_info"
            | "cpuid_Thermal_Power_Management_info"
            | "cpuid_Extended_Feature_Enumeration_info"
            | "cpuid_Direct_Cache_Access_info"
            | "cpuid_Architectural_Performance_Monitoring_info"
            | "cpuid_Extended_Topology_info"
            | "cpuid_Processor_Extended_States_info"
            | "cpuid_Quality_of_Service_info"
            | "cpuid_brand_part1_info"
            | "cpuid_brand_part2_info"
            | "cpuid_brand_part3_info" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let leaf = args
                    .first()
                    .map(|v| v.as_u64() as u32)
                    .unwrap_or_else(|| read_reg_u32_or_zero(ctx.cpu, ctx.isa, "EAX"));
                let subleaf = read_reg_u32_or_zero(ctx.cpu, ctx.isa, "ECX");
                let avx512_opt_in = avx512::cpuid_avx512_enabled(ctx.cpu);
                if (out_len == 4 || out_len == 8) && !ctx.mmu.paging_enabled() {
                    // Ghidra 12.2 `ia.sinc` assigns `tmpptr = cpuid_*(EAX)` and loads 4 dwords
                    // `[EAX, EBX, EDX, ECX]` from `*tmpptr`. Probe downward for an unmapped page
                    // (or one already carrying our sentinel marker) so guest pages are never hit.
                    const MAGIC: &[u8; 16] = b"GNDLI_CPUID_SCR\0";
                    let packed = eval_cpuid(leaf, subleaf, 16, avx512_opt_in);
                    let base = if out_len == 8 {
                        0x0000_7fff_fffe_0000u64
                    } else {
                        0xffff_d000u64
                    };
                    let sp = ctx.isa.default_space;
                    let mut chosen: Option<(u64, bool)> = None;
                    for step in 0..16u64 {
                        let cand = base.wrapping_sub(step * 0x1000);
                        match ctx.mmu.page_data_slice(sp, cand >> 12) {
                            None => {
                                chosen = Some((cand, true));
                                break;
                            }
                            Some(data) if &data[0xFF0..0x1000] == MAGIC => {
                                chosen = Some((cand, false));
                                break;
                            }
                            Some(_) => {}
                        }
                    }
                    let Some((scratch, needs_map)) = chosen else {
                        return Err(EmuExit::HostTrap(
                            "CPUID scratch page window exhausted".to_string(),
                        ));
                    };
                    let page_addr = Address::new(sp, scratch);
                    if needs_map {
                        ctx.mmu
                            .map_range(
                                page_addr,
                                0x1000,
                                crate::mem::PagePerm::MAP
                                    | crate::mem::PagePerm::READ
                                    | crate::mem::PagePerm::INIT,
                            )
                            .map_err(|f| f.into_emu_exit())?;
                        ctx.mmu
                            .write_bytes_raw(Address::new(sp, scratch + 0xFF0), MAGIC, true)
                            .map_err(|f| f.into_emu_exit())?;
                    }
                    ctx.mmu
                        .write_bytes_raw(page_addr, packed.as_le_bytes(), true)
                        .map_err(|f| f.into_emu_exit())?;
                    Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                        scratch, out_len,
                    ))))
                } else {
                    let packed = eval_cpuid(leaf, subleaf, out_len, avx512_opt_in);
                    Ok(UserOpOutcome::Continue(Some(packed)))
                }
            }

            // x87 floating-point CALLOTHER ops (`FSCALE`, `FSIN`, `FCOS`).
            "fscale" => {
                let st0 = args.first().copied().unwrap_or(Value::zero(out_len));
                let st1 = args.get(1).copied().unwrap_or(Value::zero(out_len));
                let res = crate::float_ops::eval_fscale(&st0, &st1, out_len, &mut ctx.cpu.fp)
                    .map_err(|e| EmuExit::HostTrap(format!("{}: {e}", ctx.addr)))?;
                ctx.fidelity.record(name, res.fidelity);
                Ok(UserOpOutcome::Continue(Some(res.value)))
            }
            "fsin" | "fcos" => {
                let x = args.first().copied().unwrap_or(Value::zero(out_len));
                let (res, out_of_range) = if name == "fcos" {
                    crate::float_ops::eval_fcos(&x, out_len, &mut ctx.cpu.fp)
                } else {
                    crate::float_ops::eval_fsin(&x, out_len, &mut ctx.cpu.fp)
                }
                .map_err(|e| EmuExit::HostTrap(format!("{}: {e}", ctx.addr)))?;
                if ctx.isa.registers.by_name("FPUStatusWord").is_some()
                    && let Ok(sw) = ctx.cpu.get_reg(ctx.isa, "FPUStatusWord")
                {
                    let c2_bit = 1u128 << 10;
                    let next_sw = if out_of_range {
                        sw | c2_bit
                    } else {
                        sw & !c2_bit
                    };
                    let _updated = ctx.cpu.set_reg(ctx.isa, "FPUStatusWord", next_sw);
                }
                if ctx.isa.registers.by_name("C2").is_some() {
                    let _updated = ctx.cpu.set_reg(ctx.isa, "C2", u128::from(out_of_range));
                }
                ctx.fidelity.record(name, res.fidelity);
                Ok(UserOpOutcome::Continue(Some(res.value)))
            }

            // Bit manipulation userops.
            "CountLeadingZeros" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let src = args.first().copied().unwrap_or(Value::zero(out_len));
                Ok(UserOpOutcome::Continue(Some(src.lzcount(out_len))))
            }
            "CountLeadingSignBits" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let src = args.first().copied().unwrap_or(Value::zero(out_len));
                let target = if src.sign_bit() { src.bitnot() } else { src };
                let clz = target.lzcount(out_len).as_u64().saturating_sub(1);
                Ok(UserOpOutcome::Continue(Some(Value::from_u64(clz, out_len))))
            }
            "BitCount" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let src = args.first().copied().unwrap_or(Value::zero(out_len));
                Ok(UserOpOutcome::Continue(Some(src.popcount(out_len))))
            }
            "BitReverse" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let src = args.first().copied().unwrap_or(Value::zero(out_len));
                let mut rev = Value::zero(out_len);
                let bits = src.bits();
                for i in 0..bits {
                    if src.bit(i) {
                        rev.set_bit(bits - 1 - i, true);
                    }
                }
                Ok(UserOpOutcome::Continue(Some(rev)))
            }

            // x86 segment(seg_selector, offset) -> base + offset.
            "segment" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let base = args.first().map_or(0, |v| {
                    let sel = v.as_u64();
                    lookup_x86_seg_base(ctx.cpu, ctx.isa, sel)
                });
                let off = args.get(1).map_or(0, Value::as_u64);
                Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                    base.wrapping_add(off),
                    out_len,
                ))))
            }

            "pacm" | "PACM" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                Ok(UserOpOutcome::Continue(None))
            }

            // x86 / x86-64 FXSAVE / FXRSTOR (512-byte legacy/64-bit x87 + SSE state area).
            "_fxsave" | "_fxsave64" | "fxsave" | "fxsave64" => eval_fxsave(name, args, ctx),
            "_fxrstor" | "_fxrstor64" | "fxrstor" | "fxrstor64" => eval_fxrstor(name, args, ctx),

            _ => {
                let a0 = args.first().map_or(0, Value::as_u64);
                let a1 = args.get(1).map_or(0, Value::as_u64);
                if let Some(res) = crate::pac::try_eval_pac_userop(name, a0, a1, &ctx.cpu.pac) {
                    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                    return Ok(UserOpOutcome::Continue(
                        out_size.map(|sz| Value::from_u64(res, sz)),
                    ));
                }
                if let Some(outcome) =
                    crate::overlay_simd::try_handle_arch_userop(name, args, out_len, ctx)?
                {
                    return Ok(outcome);
                }
                ctx.fidelity.record(name, ExecutionFidelity::Unmodeled);
                Err(EmuExit::UnmodeledOp {
                    user_op,
                    name: name.to_string(),
                    addr: ctx.addr,
                })
            }
        }
    }
}

fn dispatch_syscall(
    user_op: UserOpId,
    name: &str,
    kind: SyscallKind,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let Some(handler) = ctx.syscalls.as_deref_mut() else {
        ctx.fidelity.record(name, ExecutionFidelity::Unmodeled);
        return Err(EmuExit::UnmodeledOp {
            user_op,
            name: name.to_string(),
            addr: ctx.addr,
        });
    };
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    let nondet = ctx.nondet.as_mut().map(|n| *n as &mut dyn NondetSource);
    let prev_pc = ctx.cpu.pc;
    match handler.handle_syscall(ctx.cpu, ctx.mmu, ctx.isa, ctx.addr, kind, nondet)? {
        Some(code) => Ok(UserOpOutcome::Exit(EmuExit::SyscallExit(code))),
        None if ctx.cpu.pc != prev_pc => Ok(UserOpOutcome::BranchTo(ctx.cpu.pc)),
        None => Ok(UserOpOutcome::Continue(None)),
    }
}

fn read_reg_u32_or_zero(cpu: &CpuState, isa: &IsaInfo, name: &str) -> u32 {
    match cpu.get_reg(isa, name) {
        Ok(v) => v as u32,
        Err(_missing) => 0,
    }
}

fn lookup_x86_seg_base(cpu: &CpuState, isa: &IsaInfo, sel: u64) -> u64 {
    if sel == 0 {
        return 0;
    }
    let fs = u64::from(read_reg_u32_or_zero(cpu, isa, "FS"));
    let gs = u64::from(read_reg_u32_or_zero(cpu, isa, "GS"));
    if sel == fs && fs != 0 {
        return cpu.seg_bases.fs_base;
    }
    if sel == gs && gs != 0 {
        return cpu.seg_bases.gs_base;
    }
    let cs = u64::from(read_reg_u32_or_zero(cpu, isa, "CS"));
    let ss = u64::from(read_reg_u32_or_zero(cpu, isa, "SS"));
    let ds = u64::from(read_reg_u32_or_zero(cpu, isa, "DS"));
    let es = u64::from(read_reg_u32_or_zero(cpu, isa, "ES"));
    if sel == cs {
        cpu.seg_bases.cs_base
    } else if sel == ss {
        cpu.seg_bases.ss_base
    } else if sel == ds {
        cpu.seg_bases.ds_base
    } else if sel == es {
        cpu.seg_bases.es_base
    } else {
        0
    }
}

/// Deterministic x86-64-v3 CPUID values packed into `[EAX, EBX, EDX, ECX]`.
///
/// AVX-512 CPUID feature bits stay OFF by default (keeping glibc IFUNCs on x86-64-v3);
/// callers may explicitly opt in via [`avx512::set_cpuid_avx512_enabled`].
fn eval_cpuid(leaf: u32, subleaf: u32, out_len: u8, avx512_opt_in: bool) -> Value {
    // x86-64-v3 leaf 1 ECX: SSE3, SSSE3, FMA, CX16, SSE4.1, SSE4.2, MOVBE, POPCNT,
    // XSAVE, OSXSAVE, AVX, F16C.
    const LEAF1_ECX_V3: u32 = (1 << 0)
        | (1 << 9)
        | (1 << 12)
        | (1 << 13)
        | (1 << 19)
        | (1 << 20)
        | (1 << 22)
        | (1 << 23)
        | (1 << 26)
        | (1 << 27)
        | (1 << 28)
        | (1 << 29);
    // Baseline leaf 1 EDX: FPU, TSC, CX8, CMOV, MMX, FXSR, SSE, SSE2.
    const LEAF1_EDX_BASE: u32 =
        (1 << 0) | (1 << 4) | (1 << 8) | (1 << 15) | (1 << 23) | (1 << 24) | (1 << 25) | (1 << 26);
    // Extended leaf 7/0 EBX: BMI1, AVX2, BMI2 (AVX-512 bits OFF by default).
    const LEAF7_EBX_V3: u32 = (1 << 3) | (1 << 5) | (1 << 8);
    // Opt-in AVX-512F (16), AVX-512DQ (17), AVX-512CD (28), AVX-512BW (30), AVX-512VL (31).
    const LEAF7_EBX_AVX512: u32 = (1 << 16) | (1 << 17) | (1 << 28) | (1 << 30) | (1 << 31);
    // Opt-in AVX-512_VPOPCNTDQ (14) in leaf 7/0 ECX.
    const LEAF7_ECX_AVX512: u32 = 1 << 14;
    // Extended leaf 0x8000_0001 ECX: LAHF_LM, ABM/LZCNT.
    const EXT1_ECX_V3: u32 = (1 << 0) | (1 << 5);
    let (eax, ebx, ecx, edx): (u32, u32, u32, u32) = match (leaf, subleaf) {
        // Max basic leaf = 7, vendor = "AuthenticAMD" (known vendor so glibc 2.39+ reads leaf 1/7
        // feature flags during `init_cpu_features`; keeping max_leaf < 0x0d keeps lazy PLT
        // resolution on `_dl_runtime_resolve_fxsave`).
        (0, _) => (
            7,
            u32::from_le_bytes(*b"Auth"),
            u32::from_le_bytes(*b"cAMD"),
            u32::from_le_bytes(*b"enti"),
        ),
        // Family 6, model 15; x86-64-v3 feature set matching `overlay_avx` and `XCR0 = 0x7`.
        (1, _) => (0x0000_06f0, 0x0001_0800, LEAF1_ECX_V3, LEAF1_EDX_BASE),
        // Extended feature flags leaf 7 subleaf 0: BMI1, AVX2, BMI2 (+ optional AVX-512).
        (7, 0) => (
            0,
            if avx512_opt_in {
                LEAF7_EBX_V3 | LEAF7_EBX_AVX512
            } else {
                LEAF7_EBX_V3
            },
            if avx512_opt_in { LEAF7_ECX_AVX512 } else { 0 },
            0,
        ),
        // Max extended leaf = 0x8000_0004.
        (0x8000_0000, _) => (0x8000_0004, 0, 0, 0),
        // Extended feature info: LAHF_LM, LZCNT, SYSCALL (11), NX (20), LM (29).
        (0x8000_0001, _) => (0, 0, EXT1_ECX_V3, (1 << 11) | (1 << 20) | (1 << 29)),
        (0x8000_0002, _) => pack_brand(*b"Gondeli Tier-0  "),
        (0x8000_0003, _) => pack_brand(*b"x86-64-v3 CPU   "),
        (0x8000_0004, _) => pack_brand(*b"v0.1\0\0\0\0\0\0\0\0\0\0\0\0"),
        _ => (0, 0, 0, 0),
    };
    let mut raw = [0u8; 16];
    // Per x86 `ia.sinc:3225`: tmpA=0 (EAX), tmpB=4 (EBX), tmpD=8 (EDX), tmpC=12 (ECX).
    raw[0..4].copy_from_slice(&eax.to_le_bytes());
    raw[4..8].copy_from_slice(&ebx.to_le_bytes());
    raw[8..12].copy_from_slice(&edx.to_le_bytes());
    raw[12..16].copy_from_slice(&ecx.to_le_bytes());
    let mut out = Value::zero(out_len);
    let n = usize::from(out_len).min(16);
    out.as_le_bytes_mut()[..n].copy_from_slice(&raw[..n]);
    out
}

fn pack_brand(bytes: [u8; 16]) -> (u32, u32, u32, u32) {
    (
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    )
}

/// Architectural size of the x86/x86-64 `FXSAVE`/`FXRSTOR` state buffer in bytes.
pub(crate) const FXSAVE_AREA_BYTES: usize = 512;
const FXSAVE_FCW_OFF: usize = 0;
const FXSAVE_FSW_OFF: usize = 2;
const FXSAVE_MXCSR_OFF: usize = 24;
const FXSAVE_MXCSR_MASK_OFF: usize = 28;
const FXSAVE_XMM_OFF: usize = 160;
const FXSAVE_XMM_BYTES: usize = 16;
const FXSAVE_XMM_COUNT_64: usize = 16;
const FXSAVE_XMM_COUNT_32: usize = 8;
const FXSAVE_DEFAULT_FCW: u16 = 0x037f;
const FXSAVE_DEFAULT_MXCSR: u32 = 0x1f80;
const FXSAVE_DEFAULT_MXCSR_MASK: u32 = 0x0000_ffbf;
const U16_BYTES: usize = 2;
const U32_BYTES: usize = 4;
const FXSAVE_XMM_NAMES: [&str; FXSAVE_XMM_COUNT_64] = [
    "XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5", "XMM6", "XMM7", "XMM8", "XMM9", "XMM10",
    "XMM11", "XMM12", "XMM13", "XMM14", "XMM15",
];

fn fxsave_xmm_count(arch: ArchId) -> usize {
    if arch == ArchId::X86_64 {
        FXSAVE_XMM_COUNT_64
    } else {
        FXSAVE_XMM_COUNT_32
    }
}

pub(crate) fn eval_fxsave(
    name: &str,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let Some(arg0) = args.first() else {
        return Err(EmuExit::HostTrap(format!(
            "{name} at {} missing destination pointer argument",
            ctx.addr
        )));
    };
    let addr = arg0.as_u64();
    let mut area = [0u8; FXSAVE_AREA_BYTES];
    let fcw_raw = read_reg_u32_or_zero(ctx.cpu, ctx.isa, "FPUControlWord") as u16;
    let fcw = if fcw_raw == 0 {
        FXSAVE_DEFAULT_FCW
    } else {
        fcw_raw
    };
    let fsw = read_reg_u32_or_zero(ctx.cpu, ctx.isa, "FPUStatusWord") as u16;
    let mxcsr_raw = read_reg_u32_or_zero(ctx.cpu, ctx.isa, "MXCSR");
    let mxcsr = if mxcsr_raw == 0 {
        FXSAVE_DEFAULT_MXCSR
    } else {
        mxcsr_raw
    };
    area[FXSAVE_FCW_OFF..FXSAVE_FCW_OFF + U16_BYTES].copy_from_slice(&fcw.to_le_bytes());
    area[FXSAVE_FSW_OFF..FXSAVE_FSW_OFF + U16_BYTES].copy_from_slice(&fsw.to_le_bytes());
    area[FXSAVE_MXCSR_OFF..FXSAVE_MXCSR_OFF + U32_BYTES].copy_from_slice(&mxcsr.to_le_bytes());
    area[FXSAVE_MXCSR_MASK_OFF..FXSAVE_MXCSR_MASK_OFF + U32_BYTES]
        .copy_from_slice(&FXSAVE_DEFAULT_MXCSR_MASK.to_le_bytes());
    let count = fxsave_xmm_count(ctx.isa.arch);
    for (idx, reg_name) in FXSAVE_XMM_NAMES.iter().enumerate().take(count) {
        if let Some(vn) = ctx.isa.registers.varnode_by_name(reg_name)
            && let Ok(val) = ctx.cpu.read_varnode(vn)
        {
            let bytes = val.as_le_bytes();
            let copy_len = bytes.len().min(FXSAVE_XMM_BYTES);
            let off = FXSAVE_XMM_OFF + idx * FXSAVE_XMM_BYTES;
            area[off..off + copy_len].copy_from_slice(&bytes[..copy_len]);
        }
    }
    ctx.mmu
        .write_bytes(Address::new(ctx.isa.default_space, addr), &area)
        .map_err(|f| f.into_emu_exit())?;
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    Ok(UserOpOutcome::Continue(None))
}

pub(crate) fn eval_fxrstor(
    name: &str,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let Some(arg0) = args.first() else {
        return Err(EmuExit::HostTrap(format!(
            "{name} at {} missing source pointer argument",
            ctx.addr
        )));
    };
    let addr = arg0.as_u64();
    let mut area = [0u8; FXSAVE_AREA_BYTES];
    ctx.mmu
        .read_bytes(Address::new(ctx.isa.default_space, addr), &mut area)
        .map_err(|f| f.into_emu_exit())?;
    let fcw = u16::from_le_bytes([area[FXSAVE_FCW_OFF], area[FXSAVE_FCW_OFF + 1]]);
    let fsw = u16::from_le_bytes([area[FXSAVE_FSW_OFF], area[FXSAVE_FSW_OFF + 1]]);
    let mxcsr = u32::from_le_bytes([
        area[FXSAVE_MXCSR_OFF],
        area[FXSAVE_MXCSR_OFF + 1],
        area[FXSAVE_MXCSR_OFF + 2],
        area[FXSAVE_MXCSR_OFF + 3],
    ]);
    if ctx.isa.registers.by_name("FPUControlWord").is_some() {
        let _updated = ctx.cpu.set_reg(ctx.isa, "FPUControlWord", u128::from(fcw));
    }
    if ctx.isa.registers.by_name("FPUStatusWord").is_some() {
        let _updated = ctx.cpu.set_reg(ctx.isa, "FPUStatusWord", u128::from(fsw));
    }
    if ctx.isa.registers.by_name("MXCSR").is_some() {
        let _updated = ctx.cpu.set_reg(ctx.isa, "MXCSR", u128::from(mxcsr));
    }
    crate::overlay_avx::sync_mxcsr_to_fp(mxcsr, ctx.cpu);
    let count = fxsave_xmm_count(ctx.isa.arch);
    for (idx, reg_name) in FXSAVE_XMM_NAMES.iter().enumerate().take(count) {
        if let Some(vn) = ctx.isa.registers.varnode_by_name(reg_name) {
            let width = (vn.size as usize).min(FXSAVE_XMM_BYTES) as u8;
            if width > 0 {
                let mut val = Value::zero(width);
                let off = FXSAVE_XMM_OFF + idx * FXSAVE_XMM_BYTES;
                val.as_le_bytes_mut()
                    .copy_from_slice(&area[off..off + usize::from(width)]);
                let _updated = ctx.cpu.write_varnode(vn, &val);
            }
        }
    }
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    Ok(UserOpOutcome::Continue(None))
}

pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
