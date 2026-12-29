//! Privileged `CALLOTHER` interception and watchpoint-backed MMIO dispatch for [`Chip`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AlignedVpn, ArchId, MmuMode};
use gndli_emu::{
    DefaultUserOpHandler, EmuExit, PagePerm, UserOpContext, UserOpHandler, UserOpOutcome, Value,
};
use gndli_sleigh::{ExecutionFidelity, UserOpId};

use crate::a64_sys_dec::{
    A64_DAIF_WR_USEROP_NAME, A64_FP_CHECK_USEROP_NAME, A64_FP_CTL_WR_USEROP_NAME, A64SysHookAction,
    try_handle_a64_sys_hook,
};
use crate::chip::Chip;
pub(crate) use crate::chip_mmio::{MmioBridgeInjector, MmioCaptureState, MmioDispatchMode};
use crate::chip_traps_a64::CachedRegSlot;
use crate::error::{SysError, SysExit};
use crate::mmu::{NoIdau, SmcOutcome};
use crate::periph::pc_legacy::IoPortRouter;
use crate::priv_guard::{PrivGuard, PrivOpKind, PrivViolation, mmu_mode_for};
use crate::sys_userops_arm::{ArmSysOpAction, ArmSysOpEnv, try_handle_arm_sysop};
use crate::trust::InitiatorId;

pub(crate) const SYSOP_TRAP_SENTINEL: &str = "__gndli_sys_op__";

#[derive(Clone, Debug)]
pub(crate) enum PendingSysOp {
    Smc {
        imm: u16,
        next_addr: u64,
    },
    Hvc {
        imm: u16,
        next_addr: u64,
    },
    Eret,
    Mret {
        next_addr: u64,
    },
    Sret {
        next_addr: u64,
    },
    RiscvEcallU,
    RiscvEbreak,
    X86Syscall {
        next_addr: u64,
    },
    X86Sysret,
    X86Swapgs {
        next_addr: u64,
    },
    X86Swi {
        vector: u8,
        next_addr: u64,
    },
    X86Ud,
    X86CliIret {
        next_addr: u64,
    },
    A64Svc {
        imm: u16,
        next_addr: u64,
    },
    A64Brk {
        imm: u16,
    },
    A64Und {
        pc: u64,
    },
    ArmPsci {
        next_addr: u64,
    },
    ArmSvc {
        next_addr: u64,
    },
    ArmSetMode {
        mode: u64,
        next_addr: u64,
    },
    ArmSysInsn {
        kind: u64,
        word: u32,
        is_thumb: bool,
        next_addr: u64,
    },
    Wfi {
        next_addr: u64,
    },
    Sg {
        addr: u64,
        next_addr: u64,
    },
    Rsm,
    FlushTlb {
        vpn: Option<AlignedVpn>,
        next_addr: u64,
    },
    SyncPaging {
        next_addr: u64,
    },
    CheckIrq {
        next_addr: u64,
    },
    A64FpCtlWr {
        next_addr: u64,
    },
    A64FpCheck,
    PrivViolation {
        addr: u64,
        violation: PrivViolation,
    },
}

pub(crate) struct SysUserOpHandler {
    pub(crate) default: DefaultUserOpHandler,
    pub(crate) pending: Arc<Mutex<Option<PendingSysOp>>>,
    pub(crate) has_el3: bool,
    pub(crate) has_sau: bool,
    pub(crate) has_smm: bool,
    pub(crate) priv_level: Arc<AtomicU8>,
    pub(crate) priv_flags: Arc<AtomicU8>,
    pub(crate) io_ports: Option<Arc<Mutex<IoPortRouter>>>,
    pub(crate) auto_sync_paging: bool,
    pub(crate) extra_sysregs: Arc<Mutex<BTreeMap<u32, u64>>>,
    pub(crate) irq_unmask_trap: Arc<AtomicBool>,
    pub(crate) a64_fp_ctl_dirty: Arc<AtomicBool>,
    pub(crate) a64_sync_dirty: Arc<AtomicBool>,
    pub(crate) has_a64_sync_hook: bool,
    pub(crate) a64_fp_trap_mask: Arc<AtomicU8>,
    pub(crate) daif_slot: CachedRegSlot,
    pub(crate) cortex_m_rt: Option<Arc<crate::periph::cortex_m::CortexMRuntime>>,
}

pub(crate) struct SharedSysUserOp {
    pub(crate) inner: Arc<Mutex<SysUserOpHandler>>,
}

impl UserOpHandler for SharedSysUserOp {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| EmuExit::HostTrap("sys userop mutex poisoned".to_string()))?;
        guard.handle(user_op, name, args, out_size, ctx)
    }
}

/// Guarded `UserOpHandler` wrapper installed by [`Chip::install_user_op_overlay`].
///
/// Enforces [`PrivGuard::check_userop`] before invoking the custom overlay, keeps internal
/// synthetic `__gndli_*` ops on `SysUserOpHandler`, and routes CPL3/PL0/U-mode privileged ops
/// directly to `SysUserOpHandler` even when `PrivGuard` is disabled so architectural trap
/// guards remain intact.
pub(crate) struct ChipUserOpOverlay {
    pub(crate) priv_level: Arc<AtomicU8>,
    pub(crate) priv_flags: Arc<AtomicU8>,
    pub(crate) pending: Arc<Mutex<Option<PendingSysOp>>>,
    pub(crate) sys: Arc<Mutex<SysUserOpHandler>>,
    pub(crate) overlay: Box<dyn UserOpHandler>,
}

fn is_sys_reserved_for_priv(arch: ArchId, priv_lvl: u8, name: &str) -> bool {
    if PrivGuard::new().check_userop(arch, priv_lvl, name).is_err() {
        return true;
    }
    if priv_lvl == 0 {
        match arch {
            ArchId::X86 | ArchId::X86_64 => return name.eq_ignore_ascii_case("swi"),
            ArchId::Arm | ArchId::Thumb => {
                return name.starts_with("coproc_") || name.starts_with("coprocessor_");
            }
            _ => {}
        }
    }
    false
}

impl UserOpHandler for ChipUserOpOverlay {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let priv_lvl = self.priv_level.load(Ordering::Relaxed);
        let guard = PrivGuard::from_flags(self.priv_flags.load(Ordering::Relaxed));
        if let Err(violation) = guard.check_userop(ctx.isa.arch, priv_lvl, name) {
            let mut slot = self
                .pending
                .lock()
                .map_err(|_| EmuExit::HostTrap("sysop mutex poisoned".to_string()))?;
            *slot = Some(PendingSysOp::PrivViolation {
                addr: ctx.addr.offset,
                violation,
            });
            return Ok(UserOpOutcome::Exit(EmuExit::HostTrap(
                SYSOP_TRAP_SENTINEL.to_string(),
            )));
        }
        if name.starts_with("__gndli_") || is_sys_reserved_for_priv(ctx.isa.arch, priv_lvl, name) {
            let mut sys = self
                .sys
                .lock()
                .map_err(|_| EmuExit::HostTrap("sys userop mutex poisoned".to_string()))?;
            return sys.handle(user_op, name, args, out_size, ctx);
        }
        self.overlay.handle(user_op, name, args, out_size, ctx)
    }
}

impl SysUserOpHandler {
    pub(crate) fn emit_sysop(&self, op: PendingSysOp) -> Result<UserOpOutcome, EmuExit> {
        let mut slot = self
            .pending
            .lock()
            .map_err(|_| EmuExit::HostTrap("sysop mutex poisoned".to_string()))?;
        *slot = Some(op);
        Ok(UserOpOutcome::Exit(EmuExit::HostTrap(
            SYSOP_TRAP_SENTINEL.to_string(),
        )))
    }
}

impl UserOpHandler for SysUserOpHandler {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let guard = PrivGuard::from_flags(self.priv_flags.load(Ordering::Relaxed));
        let priv_lvl = self.priv_level.load(Ordering::Relaxed);
        if let Err(violation) = guard.check_userop(ctx.isa.arch, priv_lvl, name) {
            return self.emit_sysop(PendingSysOp::PrivViolation {
                addr: ctx.addr.offset,
                violation,
            });
        }
        if let Some(action) = try_handle_a64_sys_hook(
            name,
            priv_lvl,
            self.auto_sync_paging,
            self.has_a64_sync_hook,
            &self.a64_sync_dirty,
            ctx,
        ) {
            return match action {
                A64SysHookAction::Continue => Ok(UserOpOutcome::Continue(None)),
                A64SysHookAction::Und => self.emit_sysop(PendingSysOp::A64Und {
                    pc: ctx.addr.offset,
                }),
                A64SysHookAction::SyncPaging => self.emit_sysop(PendingSysOp::SyncPaging {
                    next_addr: ctx.next_addr.offset,
                }),
            };
        }
        if let Some(out) = crate::periph::cortex_m::sysops::dispatch_cortex_m_sysop(
            self, priv_lvl, name, args, out_size, ctx,
        )? {
            return Ok(out);
        }
        match name {
            n if n == A64_DAIF_WR_USEROP_NAME => {
                if self.irq_unmask_trap.load(Ordering::Acquire) && self.daif_slot.size > 0 {
                    let mut buf = [0u8; 8];
                    let sz = usize::from(self.daif_slot.size).min(8);
                    ctx.cpu.reg_file.read_raw(
                        ctx.isa.register_space,
                        self.daif_slot.offset,
                        &mut buf[..sz],
                    );
                    if (u64::from_le_bytes(buf) & 0x80) == 0 {
                        return self.emit_sysop(PendingSysOp::CheckIrq {
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                }
                Ok(UserOpOutcome::Continue(None))
            }
            n if n == A64_FP_CHECK_USEROP_NAME => {
                if self.auto_sync_paging
                    && (self.a64_fp_trap_mask.load(Ordering::Acquire) & (1u8 << (priv_lvl & 3)))
                        != 0
                {
                    self.emit_sysop(PendingSysOp::A64FpCheck)
                } else {
                    Ok(UserOpOutcome::Continue(None))
                }
            }
            n if n == A64_FP_CTL_WR_USEROP_NAME => {
                self.a64_fp_ctl_dirty.store(true, Ordering::Release);
                self.a64_sync_dirty.store(true, Ordering::Release);
                if self.auto_sync_paging {
                    self.emit_sysop(PendingSysOp::A64FpCtlWr {
                        next_addr: ctx.next_addr.offset,
                    })
                } else {
                    Ok(UserOpOutcome::Continue(None))
                }
            }
            "CallSecureMonitor" if self.has_el3 => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let imm = args.first().map_or(0, |v| v.as_u64() as u16);
                self.emit_sysop(PendingSysOp::Smc {
                    imm,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "CallHyperVisor" if self.has_el3 => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let imm = args.first().map_or(0, |v| v.as_u64() as u16);
                self.emit_sysop(PendingSysOp::Hvc {
                    imm,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "ExceptionReturn" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::Eret)
            }
            "mret" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::Mret {
                    next_addr: ctx.next_addr.offset,
                })
            }
            "sret" | "uret" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::Sret {
                    next_addr: ctx.next_addr.offset,
                })
            }
            "syscall" | "SYSCALL"
                if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::X86_64 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::X86Syscall {
                    next_addr: ctx.next_addr.offset,
                })
            }
            "sysret" | "SYSRET"
                if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::X86_64 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::X86Sysret)
            }
            "swapgs" | "SWAPGS"
                if (self.auto_sync_paging || priv_lvl == 0)
                    && ctx.isa.arch == gndli_core::ArchId::X86_64 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::X86Swapgs {
                    next_addr: ctx.next_addr.offset,
                })
            }
            "serialize" | "serializing_instruction"
                if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::X86_64 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                if crate::sys_userops::x86_has_nearby_iretq(ctx) {
                    self.emit_sysop(PendingSysOp::X86CliIret {
                        next_addr: ctx.next_addr.offset,
                    })
                } else {
                    Ok(UserOpOutcome::Continue(None))
                }
            }
            "swi" if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::X86_64 => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let vector = args.first().map_or(3, |v| v.as_u64() as u8);
                self.emit_sysop(PendingSysOp::X86Swi {
                    vector,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "invalidInstructionException"
                if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::X86_64 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::X86Ud)
            }
            "ecall"
                if self.auto_sync_paging
                    && ctx.isa.arch == gndli_core::ArchId::Riscv64
                    && priv_lvl == 0 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::RiscvEcallU)
            }
            "ebreak" if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::Riscv64 => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::RiscvEbreak)
            }
            "CallSupervisor"
                if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::Aarch64 =>
            {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                let imm = args.first().map_or(0, |v| v.as_u64() as u16);
                self.emit_sysop(PendingSysOp::A64Svc {
                    imm,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "SoftwareBreakpoint" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                if self.auto_sync_paging && ctx.isa.arch == gndli_core::ArchId::Aarch64 {
                    let imm = args.first().map_or(0, |v| v.as_u64() as u16);
                    self.emit_sysop(PendingSysOp::A64Brk { imm })
                } else {
                    Ok(UserOpOutcome::Exit(EmuExit::Breakpoint(ctx.addr)))
                }
            }
            "HaltBreakPoint" => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                ctx.cpu.halted = true;
                Ok(UserOpOutcome::Exit(EmuExit::Halted))
            }
            "WaitForInterrupt" | "WaitForEvent" | "wfi" | "coproc_moveto_Wait_for_interrupt" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                self.emit_sysop(PendingSysOp::Wfi {
                    next_addr: ctx.next_addr.offset,
                })
            }
            "SG" if self.has_sau => {
                ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                self.emit_sysop(PendingSysOp::Sg {
                    addr: ctx.addr.offset,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "smm_restore_state" if self.has_smm => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                self.emit_sysop(PendingSysOp::Rsm)
            }
            "invlpg" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let vpn = args.first().map(|v| AlignedVpn::from_va(v.as_u64()));
                self.emit_sysop(PendingSysOp::FlushTlb {
                    vpn,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "sfence.vma" | "sfence_vma" | "sfence.vm" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                let vpn = args
                    .first()
                    .map(Value::as_u64)
                    .filter(|&va| va != 0)
                    .map(AlignedVpn::from_va);
                self.emit_sysop(PendingSysOp::FlushTlb {
                    vpn,
                    next_addr: ctx.next_addr.offset,
                })
            }
            "invpcid" => {
                ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                self.emit_sysop(PendingSysOp::FlushTlb {
                    vpn: None,
                    next_addr: ctx.next_addr.offset,
                })
            }
            n if n.starts_with("TLBI_")
                || n.starts_with("coproc_moveto_Invalidate_unified_TLB") =>
            {
                ctx.fidelity.record(n, ExecutionFidelity::Behavioral);
                let is_single_va = matches!(
                    n,
                    "TLBI_VAE1"
                        | "TLBI_VAE1IS"
                        | "TLBI_VAAE1"
                        | "TLBI_VAAE1IS"
                        | "TLBI_VALE1"
                        | "TLBI_VALE1IS"
                        | "TLBI_VAALE1"
                        | "TLBI_VAALE1IS"
                        | "TLBI_VAE2"
                        | "TLBI_VAE2IS"
                        | "TLBI_VALE2"
                        | "TLBI_VALE2IS"
                );
                let vpn = if is_single_va {
                    args.first().map(|v| {
                        // ARMv8 TLBI by VA passes VA[55:12] in bits [43:0] (ASID in [63:48]).
                        let va = (((v.as_u64() << 20) as i64) >> 8) as u64;
                        AlignedVpn::from_va(va)
                    })
                } else {
                    None
                };
                self.emit_sysop(PendingSysOp::FlushTlb {
                    vpn,
                    next_addr: ctx.next_addr.offset,
                })
            }
            _ => {
                if let Some(ref io_ports) = self.io_ports
                    && let Some(outcome) = crate::sys_userops::try_handle_x86_sysop(
                        name, args, out_size, ctx, io_ports,
                    )?
                {
                    return Ok(outcome);
                }
                match try_handle_arm_sysop(
                    name,
                    args,
                    out_size,
                    ArmSysOpEnv {
                        priv_level: priv_lvl,
                        auto_sync_paging: self.auto_sync_paging,
                        irq_unmask_trap: &self.irq_unmask_trap,
                    },
                    ctx,
                    &self.extra_sysregs,
                )? {
                    ArmSysOpAction::Outcome(outcome) => return Ok(outcome),
                    ArmSysOpAction::CheckIrq => {
                        return self.emit_sysop(PendingSysOp::CheckIrq {
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::FlushTlb { va } => {
                        return self.emit_sysop(PendingSysOp::FlushTlb {
                            vpn: va.map(AlignedVpn::from_va),
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::SyncPaging => {
                        return self.emit_sysop(PendingSysOp::SyncPaging {
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::Hvc | ArmSysOpAction::Smc if self.auto_sync_paging => {
                        return self.emit_sysop(PendingSysOp::ArmPsci {
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::Svc if self.auto_sync_paging => {
                        return self.emit_sysop(PendingSysOp::ArmSvc {
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::SetMode { mode } => {
                        return self.emit_sysop(PendingSysOp::ArmSetMode {
                            mode,
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::SysInsn {
                        kind,
                        word,
                        is_thumb,
                    } => {
                        return self.emit_sysop(PendingSysOp::ArmSysInsn {
                            kind,
                            word,
                            is_thumb,
                            next_addr: ctx.next_addr.offset,
                        });
                    }
                    ArmSysOpAction::PrivDenied(reason) => {
                        return self.emit_sysop(PendingSysOp::PrivViolation {
                            addr: ctx.addr.offset,
                            violation: PrivViolation {
                                arch: ctx.isa.arch,
                                priv_level: priv_lvl,
                                required_priv: 1,
                                op: name.to_string(),
                                kind: PrivOpKind::PrivilegedInstruction,
                                reason,
                            },
                        });
                    }
                    ArmSysOpAction::Unhandled
                    | ArmSysOpAction::Hvc
                    | ArmSysOpAction::Smc
                    | ArmSysOpAction::Svc => {}
                }
                if matches!(
                    name,
                    "UnkSytemRegWrite" | "UnkSystemRegWrite" | "SystemRegisterWrite"
                ) {
                    self.a64_sync_dirty.store(true, Ordering::Release);
                }
                if let Some(outcome) = crate::sys_userops::try_handle_common_sysop(
                    name,
                    args,
                    out_size,
                    ctx,
                    &self.extra_sysregs,
                )? {
                    return Ok(outcome);
                }
                self.default.handle(user_op, name, args, out_size, ctx)
            }
        }
    }
}

impl Chip {
    pub(crate) fn take_pending_sysop(&mut self) -> Option<PendingSysOp> {
        match self.sysop_pending.lock() {
            Ok(mut guard) => guard.take(),
            Err(_poisoned) => None,
        }
    }

    pub(crate) fn apply_sysop(&mut self, op: PendingSysOp) -> Option<SysExit> {
        let space = self.default_space();
        match op {
            PendingSysOp::Smc { imm, next_addr } => {
                self.sync_a64_vbars_from_guest();
                if self.el3.as_ref().is_some_and(|e| e.vbar_el3 == 0)
                    && let Some(psci_res) = self.try_handle_psci(next_addr)
                {
                    return psci_res;
                }
                let el3 = self.el3.as_mut()?;
                match el3.smc(imm, next_addr) {
                    Ok(SmcOutcome::Branch(target)) => {
                        self.security = el3.security;
                        self.emu.set_pc(Address::new(space, target));
                        self.sync_aarch64_currentel();
                        self.sync_mmu_mode();
                        None
                    }
                    Ok(SmcOutcome::TrappedInTargetEl { el, security }) => {
                        self.security = security;
                        self.emu.set_pc(Address::new(space, next_addr));
                        self.sync_aarch64_currentel();
                        self.sync_mmu_mode();
                        if self.trap_on_unhandled_smc {
                            Some(SysExit::HostTrap {
                                chip: Some(self.id),
                                reason: format!("SMC #{imm:#x} entered {el:?} ({security})"),
                            })
                        } else {
                            None
                        }
                    }
                    Err(fault) => Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: next_addr,
                        initiator: InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: fault.detail,
                    }),
                }
            }
            PendingSysOp::Hvc { imm, next_addr } => {
                self.sync_a64_vbars_from_guest();
                if self.el3.as_ref().is_some_and(|e| e.vbar_el2 == 0)
                    && let Some(psci_res) = self.try_handle_psci(next_addr)
                {
                    return psci_res;
                }
                let from_el = self.el3.as_ref().map(|e| e.current_el);
                let el3 = self.el3.as_mut()?;
                match el3.hvc(imm, next_addr) {
                    Ok(SmcOutcome::Branch(target)) => {
                        self.emu.set_pc(Address::new(space, target));
                        if let Some(fel) = from_el {
                            self.mirror_a64_hvc_entry(fel);
                        }
                        self.sync_aarch64_currentel();
                        self.sync_mmu_mode();
                        let _changed = self.sync_guest_paging_regs();
                        None
                    }
                    Ok(SmcOutcome::TrappedInTargetEl { el, security }) => {
                        self.emu.set_pc(Address::new(space, next_addr));
                        self.sync_aarch64_currentel();
                        self.sync_mmu_mode();
                        if self.trap_on_unhandled_smc {
                            Some(SysExit::HostTrap {
                                chip: Some(self.id),
                                reason: format!("HVC #{imm:#x} entered {el:?} ({security})"),
                            })
                        } else {
                            None
                        }
                    }
                    Err(fault) => Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: next_addr,
                        initiator: InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: fault.detail,
                    }),
                }
            }
            PendingSysOp::Eret => {
                if self.priv_level() == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ERET denied at EL0/U-mode".to_string(),
                    });
                }
                if self.in_irq
                    && let Some(ret_pc) = self.irq_return_stack.pop()
                {
                    self.in_irq = false;
                    self.emu.set_pc(Address::new(space, ret_pc));
                    return None;
                }
                self.sync_aarch64_eret_regs();
                let from_el = self.el3.as_ref().map(|e| e.current_el);
                if let Some(el3) = self.el3.as_mut() {
                    match el3.eret() {
                        Ok(frame) => {
                            self.security = frame.security;
                            self.emu.set_pc(Address::new(space, frame.pc));
                            if let Some(fel) = from_el {
                                self.finish_a64_eret(fel, frame);
                            } else {
                                self.sync_aarch64_currentel();
                                self.sync_mmu_mode();
                            }
                            None
                        }
                        Err(fault) => Some(SysExit::TrustViolation {
                            chip: self.id,
                            addr: self.emu.pc().offset,
                            initiator: InitiatorId::Cpu(self.id),
                            security: self.security,
                            reason: fault.detail,
                        }),
                    }
                } else {
                    Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: "ERET with no EL3 state".to_string(),
                    })
                }
            }
            PendingSysOp::Mret { next_addr } => {
                if self.in_irq
                    && let Some(ret_pc) = self.irq_return_stack.pop()
                {
                    self.in_irq = false;
                    self.emu.set_pc(Address::new(space, ret_pc));
                } else {
                    if self.priv_level_override == Some(3) {
                        self.priv_level_override = Some(1);
                    }
                    self.emu.set_pc(Address::new(space, next_addr));
                    self.sync_mmu_mode();
                }
                None
            }
            PendingSysOp::Sret { next_addr } => {
                if self.priv_level() == 0 {
                    if self.auto_sync_paging
                        && self.emu.isa_info().arch == ArchId::Riscv64
                        && self.deliver_riscv_trap_code(2, 0)
                    {
                        return None;
                    }
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "RISC-V sret/uret denied in U-mode".to_string(),
                    });
                }
                if self.in_irq
                    && let Some(ret_pc) = self.irq_return_stack.pop()
                {
                    self.in_irq = false;
                    self.emu.set_pc(Address::new(space, ret_pc));
                } else if self.try_riscv_sret() {
                    return None;
                } else {
                    if matches!(self.priv_level_override, Some(1 | 2)) {
                        self.priv_level_override = Some(0);
                    }
                    self.emu.set_pc(Address::new(space, next_addr));
                    self.sync_mmu_mode();
                }
                None
            }
            PendingSysOp::X86Syscall { next_addr } => {
                self.handle_x86_syscall(next_addr);
                None
            }
            PendingSysOp::X86Sysret => self.handle_x86_sysret(),
            PendingSysOp::X86Swapgs { next_addr } => self.handle_x86_swapgs(next_addr),
            PendingSysOp::X86Swi { vector, next_addr } => self.handle_x86_swi(vector, next_addr),
            PendingSysOp::X86Ud => self.handle_x86_ud(),
            PendingSysOp::X86CliIret { next_addr } => {
                self.register_x86_iret_near(next_addr, 48);
                self.emu.set_pc(Address::new(space, next_addr));
                None
            }
            PendingSysOp::RiscvEcallU => {
                let _ok = self.deliver_riscv_trap_code(8, 0);
                None
            }
            PendingSysOp::RiscvEbreak => {
                let pc = self.emu.pc().offset;
                if self.deliver_riscv_trap_code(3, pc) {
                    None
                } else {
                    Some(SysExit::Breakpoint {
                        chip: self.id,
                        addr: Address::new(space, pc),
                    })
                }
            }
            PendingSysOp::A64Svc { imm, next_addr } => {
                if self.try_deliver_a64_sync(0x15, u32::from(imm), next_addr, None) {
                    None
                } else {
                    Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("unhandled AArch64 SVC #{imm:#x}"),
                    })
                }
            }
            PendingSysOp::A64Und { pc } => {
                if self.try_deliver_a64_sync(0x00, 0, pc, None) {
                    None
                } else {
                    Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("unhandled AArch64 undefined instruction at {pc:#x}"),
                    })
                }
            }
            PendingSysOp::A64Brk { imm } => {
                let pc = self.emu.pc().offset;
                if self.try_deliver_a64_sync(0x3c, u32::from(imm), pc, None) {
                    None
                } else {
                    Some(SysExit::Breakpoint {
                        chip: self.id,
                        addr: Address::new(space, pc),
                    })
                }
            }
            PendingSysOp::ArmPsci { next_addr } => self.handle_arm_psci(next_addr),
            PendingSysOp::ArmSvc { next_addr } => {
                if self.try_deliver_arm_svc(next_addr) {
                    None
                } else {
                    Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: "unhandled ARM SVC".to_string(),
                    })
                }
            }
            PendingSysOp::ArmSetMode { mode, next_addr } => {
                self.handle_arm_set_mode(mode, next_addr);
                None
            }
            PendingSysOp::ArmSysInsn {
                kind,
                word,
                is_thumb,
                next_addr,
            } => {
                let stop = self.handle_arm_sys_insn(kind, word, is_thumb, next_addr);
                if stop.is_none() {
                    self.try_deliver_arm_irq();
                }
                stop
            }
            PendingSysOp::Wfi { next_addr } => {
                self.emu.set_pc(Address::new(space, next_addr));
                self.waiting_for_irq = true;
                Some(SysExit::QuantumLimit)
            }
            PendingSysOp::CheckIrq { next_addr } => {
                self.emu.set_pc(Address::new(space, next_addr));
                self.irq_unmask_trap.store(false, Ordering::Release);
                self.try_deliver_a64_irq();
                self.try_deliver_arm_irq();
                None
            }
            PendingSysOp::A64FpCtlWr { next_addr } => {
                self.emu.set_pc(Address::new(space, next_addr));
                self.refresh_a64_fp_trap_flag();
                None
            }
            PendingSysOp::A64FpCheck => {
                if self.try_trap_a64_fp_before_step() {
                    return None;
                }
                self.emu.cpu_mut().icount = self.emu.icount().saturating_sub(1);
                let saved = self.a64_fp_trap_mask.swap(0, Ordering::AcqRel);
                let step = self.step_insn_bypassing_bp(None);
                self.a64_fp_trap_mask.store(saved, Ordering::Release);
                match step {
                    EmuExit::StepLimit => None,
                    EmuExit::Halted => {
                        self.halted = true;
                        Some(SysExit::Halted)
                    }
                    EmuExit::Breakpoint(addr) => Some(SysExit::Breakpoint {
                        chip: self.id,
                        addr,
                    }),
                    EmuExit::MemFault { addr, kind } => Some(SysExit::BusFault {
                        chip: self.id,
                        addr: addr.offset,
                        reason: format!("memory fault ({kind})"),
                    }),
                    other => Some(SysExit::EmuExit {
                        chip: self.id,
                        exit: other,
                    }),
                }
            }
            PendingSysOp::Sg { addr, next_addr } => {
                let sau = self.sau.as_ref()?;
                match sau.check_sg(addr as u32, self.security, &NoIdau) {
                    Ok(next_sec) => {
                        self.security = next_sec;
                        self.emu.set_pc(Address::new(space, next_addr));
                        None
                    }
                    Err(fault) => Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr,
                        initiator: InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: fault.detail,
                    }),
                }
            }
            PendingSysOp::Rsm => {
                let smm = self.smm.as_mut()?;
                match smm.rsm() {
                    Ok(saved) => {
                        for (reg_name, val) in saved.regs {
                            let _restored = self.emu.set_reg(&reg_name, val);
                        }
                        self.security = saved.prev_security;
                        self.emu.set_pc(Address::new(space, saved.pc));
                        None
                    }
                    Err(fault) => Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: fault.detail,
                    }),
                }
            }
            PendingSysOp::FlushTlb { vpn, next_addr } => {
                let _changed = self.sync_guest_paging_regs();
                if let Some(aligned) = vpn {
                    if let Err(err) = self.flush_tlb_vpn(aligned) {
                        return Some(SysExit::HostTrap {
                            chip: Some(self.id),
                            reason: format!("JIT range invalidate failed: {err}"),
                        });
                    }
                } else if let Err(err) = self.flush_all_tlbs() {
                    return Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("TLB flush failed: {err}"),
                    });
                }
                self.emu.set_pc(Address::new(space, next_addr));
                None
            }
            PendingSysOp::SyncPaging { next_addr } => {
                let _changed = self.sync_guest_paging_regs();
                self.emu.set_pc(Address::new(space, next_addr));
                if self.auto_sync_paging && self.emu.isa_info().arch == gndli_core::ArchId::Aarch64
                {
                    let ticks = self
                        .emu
                        .icount()
                        .max(self.read_reg_u64_opt("cntvct_el0"))
                        .max(self.read_reg_u64_opt("cntpct_el0"));
                    self.tick_a64_timer_and_gic(ticks);
                }
                None
            }
            PendingSysOp::PrivViolation { addr, violation } => Some(SysExit::TrustViolation {
                chip: self.id,
                addr,
                initiator: InitiatorId::Cpu(self.id),
                security: self.security,
                reason: violation.reason,
            }),
        }
    }

    /// Return the active [`MmuMode`] (`0..16`) for this chip's `(priv_level, security)`.
    #[must_use]
    pub fn mmu_mode(&self) -> MmuMode {
        mmu_mode_for(self.priv_level(), self.security)
    }

    /// Synchronize the cached privilege atomic, live translator context, and `SoftMmu` [`MmuMode`]
    /// without flushing unrelated modes' TLB entries.
    pub fn sync_mmu_mode(&mut self) {
        let priv_lvl = self.priv_level();
        self.priv_level_atomic.store(priv_lvl, Ordering::Relaxed);
        let mode = mmu_mode_for(priv_lvl, self.security);
        self.emu.set_mmu_mode(mode);
        if let Some(ref tr) = self.translator {
            tr.set_exec_ctx(priv_lvl, self.security);
        }
    }

    pub(crate) fn sync_aarch64_currentel_pub(&mut self) {
        self.sync_aarch64_currentel();
    }

    fn sync_aarch64_currentel(&mut self) {
        let Some(el) = self
            .el3
            .as_ref()
            .map(|e| u128::from(e.current_el.as_u8()) << 2)
        else {
            return;
        };
        if self.emu.isa_info().registers.by_name("currentel").is_some() {
            let _res = self.emu.set_reg("currentel", el);
        }
    }

    /// Borrow the attached [`PrivGuard`].
    #[must_use]
    pub const fn priv_guard(&self) -> PrivGuard {
        self.priv_guard
    }

    /// Replace the attached [`PrivGuard`] configuration.
    pub fn set_priv_guard(&mut self, guard: PrivGuard) {
        self.priv_guard = guard;
        self.priv_flags_atomic
            .store(guard.to_flags(), Ordering::Relaxed);
    }

    pub(crate) fn needs_insn_priv_check(&self) -> bool {
        if !self.priv_guard.enabled {
            return false;
        }
        let lvl = self.priv_level();
        // Cortex-M33 has only two privilege levels (0 = unprivileged Thread, 1 = privileged
        // Thread/Handler) with no EL2/EL3; `enable_cortex_m` sets `priv_level_override = Some(1)`,
        // so without this check privileged code would single-step every instruction and bypass
        // both `emu.run()` and `jit.run()`.
        if self.cortex_m_rt.is_some() && !self.priv_guard.strict_all_levels && lvl >= 1 {
            return false;
        }
        lvl == 0
            || (self.priv_guard.strict_all_levels && lvl < 3)
            || ((self.el3.is_some() || self.priv_level_override.is_some()) && lvl < 3)
    }

    pub(crate) fn check_priv_before_step(&mut self) -> Option<SysExit> {
        let pc = self.emu.pc();
        let ctx = self.emu.context();
        let decoded = match self.emu.decode_at(pc, ctx) {
            Ok(d) => d,
            Err(_exit) => return None,
        };
        match self
            .priv_guard
            .check_decoded(self.emu.isa_info(), self.priv_level(), &decoded)
        {
            Ok(()) => None,
            Err(v) => Some(SysExit::TrustViolation {
                chip: self.id,
                addr: pc.offset,
                initiator: InitiatorId::Cpu(self.id),
                security: self.security,
                reason: v.reason,
            }),
        }
    }

    /// Invalidate cached TLB entries covering the 4 KiB-aligned page `vpn` across all modes
    /// (including all sibling sub-pages if an evicted entry was a hugepage or larger granule).
    pub fn invalidate_vpn(&mut self, vpn: AlignedVpn) {
        let _span = self.invalidate_vpn_span(vpn);
    }

    /// Invalidate cached `SoftMmu` TLB entries covering `vpn` inside `mode` (and in the
    /// architectural translator, flushing all sibling sub-pages on a superpage eviction).
    pub fn invalidate_vpn_in_mode(&mut self, mode: MmuMode, vpn: AlignedVpn) {
        self.invalidate_vpn_in_mode_span(mode, vpn);
    }

    /// Return `true` if the chip has no pending unconsumed sysop or active MMIO capture.
    #[must_use]
    pub fn is_quiesced(&self) -> bool {
        let no_pending = match self.sysop_pending.lock() {
            Ok(g) => g.is_none(),
            Err(_poisoned) => false,
        };
        no_pending && !self.mmio_capture.capturing.load(Ordering::Acquire)
    }

    /// Borrow mapped guest RAM windows `(base, size, perms)`.
    #[must_use]
    pub fn ram_ranges(&self) -> &[(u64, u64, PagePerm)] {
        &self.ram_ranges
    }

    /// Return `true` if `[base, base + size)` overlaps any registered RAM window or mapped
    /// peripheral on this chip.
    #[must_use]
    pub fn has_prph_sram_overlap(&self) -> bool {
        self.ram_ranges
            .iter()
            .any(|&(base, size, _)| self.bus.overlaps_any(base, size))
    }

    /// Return the optional `base_domain` guard assigned to this chip.
    #[must_use]
    pub const fn base_domain(&self) -> Option<crate::trust::SecurityState> {
        self.base_domain
    }

    /// Assign an explicit `base_domain` guard checked when adding this chip to a [`crate::Machine`].
    pub fn set_base_domain(&mut self, domain: Option<crate::trust::SecurityState>) {
        self.base_domain = domain;
    }

    /// Reset this chip's peripherals, IRQ/halt flags, TLBs, and JIT code cache.
    pub fn reset(&mut self) -> Result<(), SysError> {
        self.bus.reset_all()?;
        if let Ok(mut pending) = self.sysop_pending.lock() {
            *pending = None;
        }
        self.mmio_capture.capturing.store(false, Ordering::Release);
        self.in_irq = false;
        self.waiting_for_irq = false;
        self.halted = false;
        self.emu.cpu_mut().halted = false;
        self.pending_irqs.clear();
        self.last_delivered_irq = None;
        self.irq_count = 0;
        self.irq_return_stack.clear();
        self.cycles = 0;
        self.ignore_watch_once = false;
        self.mmio_telemetry.clear();
        self.clear_x86_iret_breakpoints();
        if let Some(ref r) = self.io_ports
            && let Ok(mut g) = r.lock()
        {
            g.reset();
        }
        if let Ok(mut g) = self.extra_sysregs.lock() {
            g.clear();
        }
        self.riscv_timer_cmp.store(u64::MAX, Ordering::Relaxed);
        self.x86_iret_watches.clear();
        self.fast_snap_active_epoch = 0;
        self.irq_unmask_trap.store(false, Ordering::Release);
        self.a64_fp_ctl_dirty.store(false, Ordering::Release);
        self.a64_fp_trap_mask.store(0, Ordering::Release);
        self.a64_fp_trap_active = false;
        if let Some(ref mut ext) = self.guarded_ext {
            ext.reset();
        }
        let _guarded_wps = self.sync_guarded_ext_watchpoints()?;
        self.flush_all_tlbs()?;
        self.flush_jit_full()?;
        self.cortex_m_on_reset();
        self.sync_mmu_mode();
        Ok(())
    }
}
