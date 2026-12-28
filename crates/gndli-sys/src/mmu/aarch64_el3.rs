//! Clean-room AArch64 EL3 / `SMC` / `HVC` / `ERET` world-gate and privilege checker.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use bitflags::bitflags;
use serde::{Deserialize, Serialize};

use crate::mmu::{TranslationFault, TranslationFaultKind};
use crate::trust::SecurityState;

/// AArch64 architectural exception level.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ExceptionLevel {
    /// Unprivileged user mode.
    El0 = 0,
    /// OS kernel mode.
    #[default]
    El1 = 1,
    /// Hypervisor mode.
    El2 = 2,
    /// Secure monitor / Root firmware mode.
    El3 = 3,
}

impl ExceptionLevel {
    /// Return numeric exception level `0..=3`.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode `SPSR.M[3:2]` (AArch64 exception level).
    #[must_use]
    pub const fn from_spsr(spsr: u64) -> Self {
        match (spsr >> 2) & 0b11 {
            0 => Self::El0,
            1 => Self::El1,
            2 => Self::El2,
            _ => Self::El3,
        }
    }
}

bitflags! {
    /// `SCR_EL3` Secure Configuration Register bits.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct ScrEl3: u64 {
        /// Non-Secure bit (EL0..EL2 operate in Non-Secure or Realm state).
        const NS = 1 << 0;
        /// Take physical IRQ exceptions to EL3.
        const IRQ = 1 << 1;
        /// Take physical FIQ exceptions to EL3.
        const FIQ = 1 << 2;
        /// Take External Aborts / SError to EL3.
        const EA = 1 << 3;
        /// Disable `SMC` instructions at EL1 and above.
        const SMD = 1 << 7;
        /// Enable `HVC` instructions at EL1 and above.
        const HCE = 1 << 8;
        /// Secure Instruction Fetch (forbid Secure fetch from Non-Secure memory).
        const SIF = 1 << 9;
        /// Lower exception level execution state (`1` = AArch64).
        const RW = 1 << 10;
        /// ARMv9 RME Non-Secure extension bit (`NSE=1, NS=1 -> Realm`).
        const NSE = 1 << 62;
    }
}

/// Saved execution context captured on `SMC` / `HVC` / exception entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExceptionFrame {
    /// Interrupted exception level.
    pub el: ExceptionLevel,
    /// Interrupted security state.
    pub security: SecurityState,
    /// Return address (`ELR_ELx`).
    pub pc: u64,
    /// Saved program status register (`SPSR_ELx`).
    pub spsr: u64,
}

/// Result of executing `SMC` or `HVC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmcOutcome {
    /// Vector table base `VBAR_ELx` was non-zero; branch to the given handler address.
    Branch(u64),
    /// `VBAR_ELx` was `0`; processor is now positioned in the target EL with no vector mapped.
    TrappedInTargetEl {
        /// Exception level entered.
        el: ExceptionLevel,
        /// Active security state in the target EL.
        security: SecurityState,
    },
}

/// Synchronous exception vector offset from `VBAR_ELx` for lower EL using AArch64.
pub const VBAR_LOWER_A64_SYNC_OFFSET: u64 = 0x400;

/// Synchronous exception vector offset from `VBAR_ELx` for current EL with `SP_ELx`.
pub const VBAR_CURR_SPX_SYNC_OFFSET: u64 = 0x200;

/// AArch64 EL3 / Secure Monitor / World-Gate state machine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aarch64El3 {
    /// Current exception level.
    pub current_el: ExceptionLevel,
    /// Current security state.
    pub security: SecurityState,
    /// `SCR_EL3` configuration register.
    pub scr_el3: ScrEl3,
    /// `VBAR_EL1` vector base.
    pub vbar_el1: u64,
    /// `VBAR_EL2` vector base.
    pub vbar_el2: u64,
    /// `VBAR_EL3` vector base.
    pub vbar_el3: u64,
    /// `ELR_EL1` exception link register.
    pub elr_el1: u64,
    /// `ELR_EL2` exception link register.
    pub elr_el2: u64,
    /// `ELR_EL3` exception link register.
    pub elr_el3: u64,
    /// `SPSR_EL1` saved status register.
    pub spsr_el1: u64,
    /// `SPSR_EL2` saved status register.
    pub spsr_el2: u64,
    /// `SPSR_EL3` saved status register.
    pub spsr_el3: u64,
    /// `ESR_EL2` syndrome register.
    pub esr_el2: u64,
    /// `ESR_EL3` syndrome register.
    pub esr_el3: u64,
    /// Saved frames keyed by target exception level.
    saved_frames: BTreeMap<u8, ExceptionFrame>,
    /// Total accepted `SMC` calls.
    pub smc_count: u64,
    /// Total accepted `HVC` calls.
    pub hvc_count: u64,
}

impl Default for Aarch64El3 {
    fn default() -> Self {
        Self::new(ExceptionLevel::El1, SecurityState::NonSecure)
    }
}

impl Aarch64El3 {
    /// Construct a new AArch64 exception/world-gate starting at `(el, security)`.
    #[must_use]
    pub fn new(el: ExceptionLevel, security: SecurityState) -> Self {
        let mut scr = ScrEl3::RW | ScrEl3::HCE;
        match security {
            SecurityState::NonSecure => scr |= ScrEl3::NS,
            SecurityState::Realm => scr |= ScrEl3::NS | ScrEl3::NSE,
            SecurityState::Secure | SecurityState::Root | SecurityState::TrustDomain(_) => {}
        }
        Self {
            current_el: el,
            security,
            scr_el3: scr,
            vbar_el1: 0,
            vbar_el2: 0,
            vbar_el3: 0,
            elr_el1: 0,
            elr_el2: 0,
            elr_el3: 0,
            spsr_el1: 0,
            spsr_el2: 0,
            spsr_el3: 0,
            esr_el2: 0,
            esr_el3: 0,
            saved_frames: BTreeMap::new(),
            smc_count: 0,
            hvc_count: 0,
        }
    }

    /// Derive the target security state for an `ERET` out of EL3 using `SCR_EL3.{NSE, NS}`.
    #[must_use]
    pub const fn lower_security_from_scr(&self) -> SecurityState {
        let ns = self.scr_el3.contains(ScrEl3::NS);
        let nse = self.scr_el3.contains(ScrEl3::NSE);
        match (nse, ns) {
            (false, true) => SecurityState::NonSecure,
            (false, false) => SecurityState::Secure,
            (true, true) => SecurityState::Realm,
            (true, false) => SecurityState::NonSecure, // Reserved (NSE=1, NS=0) fails closed.
        }
    }

    /// Execute `SMC #imm`, trapping into `EL3` (`SecurityState::Root`).
    pub fn smc(&mut self, imm: u16, return_pc: u64) -> Result<SmcOutcome, TranslationFault> {
        if self.current_el == ExceptionLevel::El0 {
            return Err(TranslationFault::s1(
                return_pc,
                TranslationFaultKind::PermissionDenied,
                0,
                "SMC is UNDEFINED at EL0",
            ));
        }
        if self.scr_el3.contains(ScrEl3::SMD) && self.current_el != ExceptionLevel::El3 {
            return Err(TranslationFault::s1(
                return_pc,
                TranslationFaultKind::PermissionDenied,
                0,
                "SMC disabled by SCR_EL3.SMD=1",
            ));
        }
        let spsr = u64::from(self.current_el.as_u8()) << 2;
        let frame = ExceptionFrame {
            el: self.current_el,
            security: self.security,
            pc: return_pc,
            spsr,
        };
        let _prev = self.saved_frames.insert(ExceptionLevel::El3.as_u8(), frame);
        let offset = if self.current_el == ExceptionLevel::El3 {
            VBAR_CURR_SPX_SYNC_OFFSET
        } else {
            VBAR_LOWER_A64_SYNC_OFFSET
        };
        self.elr_el3 = return_pc;
        self.spsr_el3 = spsr;
        self.esr_el3 = (0x17u64 << 26) | (1 << 25) | u64::from(imm);
        self.current_el = ExceptionLevel::El3;
        self.security = SecurityState::Root;
        self.smc_count = self.smc_count.saturating_add(1);
        if self.vbar_el3 != 0 {
            Ok(SmcOutcome::Branch(self.vbar_el3.wrapping_add(offset)))
        } else {
            Ok(SmcOutcome::TrappedInTargetEl {
                el: ExceptionLevel::El3,
                security: SecurityState::Root,
            })
        }
    }

    /// Execute `HVC #imm`, trapping into `EL2`.
    pub fn hvc(&mut self, imm: u16, return_pc: u64) -> Result<SmcOutcome, TranslationFault> {
        if self.current_el == ExceptionLevel::El0 || self.current_el == ExceptionLevel::El3 {
            return Err(TranslationFault::s1(
                return_pc,
                TranslationFaultKind::PermissionDenied,
                0,
                format!("HVC is UNDEFINED at {:?}", self.current_el),
            ));
        }
        if !self.scr_el3.contains(ScrEl3::HCE) {
            return Err(TranslationFault::s1(
                return_pc,
                TranslationFaultKind::PermissionDenied,
                0,
                "HVC disabled by SCR_EL3.HCE=0",
            ));
        }
        let spsr = u64::from(self.current_el.as_u8()) << 2;
        let frame = ExceptionFrame {
            el: self.current_el,
            security: self.security,
            pc: return_pc,
            spsr,
        };
        let _prev = self.saved_frames.insert(ExceptionLevel::El2.as_u8(), frame);
        let offset = if self.current_el == ExceptionLevel::El2 {
            VBAR_CURR_SPX_SYNC_OFFSET
        } else {
            VBAR_LOWER_A64_SYNC_OFFSET
        };
        self.elr_el2 = return_pc;
        self.spsr_el2 = spsr;
        self.esr_el2 = (0x16u64 << 26) | (1 << 25) | u64::from(imm);
        self.current_el = ExceptionLevel::El2;
        self.hvc_count = self.hvc_count.saturating_add(1);
        if self.vbar_el2 != 0 {
            Ok(SmcOutcome::Branch(self.vbar_el2.wrapping_add(offset)))
        } else {
            Ok(SmcOutcome::TrappedInTargetEl {
                el: ExceptionLevel::El2,
                security: self.security,
            })
        }
    }

    /// Execute `ERET`, returning to the saved exception level and security state.
    ///
    /// Rejects `ERET` from `EL0` and rejects illegal returns targeting a higher exception level.
    pub fn eret(&mut self) -> Result<ExceptionFrame, TranslationFault> {
        if self.current_el == ExceptionLevel::El0 {
            return Err(TranslationFault::s1(
                0,
                TranslationFaultKind::PermissionDenied,
                0,
                "ERET is UNDEFINED at EL0",
            ));
        }
        let from_el = self.current_el;
        let (target_el, target_pc, spsr) = match from_el {
            ExceptionLevel::El3 => (
                ExceptionLevel::from_spsr(self.spsr_el3),
                self.elr_el3,
                self.spsr_el3,
            ),
            ExceptionLevel::El2 => (
                ExceptionLevel::from_spsr(self.spsr_el2),
                self.elr_el2,
                self.spsr_el2,
            ),
            ExceptionLevel::El1 => (
                ExceptionLevel::from_spsr(self.spsr_el1),
                self.elr_el1,
                self.spsr_el1,
            ),
            ExceptionLevel::El0 => {
                return Err(TranslationFault::s1(
                    0,
                    TranslationFaultKind::PermissionDenied,
                    0,
                    "ERET from EL0",
                ));
            }
        };
        if target_el > from_el {
            return Err(TranslationFault::s1(
                target_pc,
                TranslationFaultKind::SecurityViolation,
                0,
                format!("illegal ERET from {from_el:?} to higher {target_el:?}"),
            ));
        }
        let _popped = self.saved_frames.remove(&from_el.as_u8());
        let next_security = if from_el == ExceptionLevel::El3 && target_el != ExceptionLevel::El3 {
            self.lower_security_from_scr()
        } else {
            self.security
        };
        self.current_el = target_el;
        self.security = next_security;
        Ok(ExceptionFrame {
            el: target_el,
            security: next_security,
            pc: target_pc,
            spsr,
        })
    }

    /// Check whether the current `(EL, security)` may access a system register.
    pub fn check_sysreg_access(
        &self,
        min_el: ExceptionLevel,
        required_security: Option<SecurityState>,
        reg_name: &str,
    ) -> Result<(), TranslationFault> {
        if self.current_el < min_el {
            return Err(TranslationFault::s1(
                0,
                TranslationFaultKind::PermissionDenied,
                0,
                format!(
                    "access to sysreg `{reg_name}` requires {min_el:?}, current is {:?}",
                    self.current_el
                ),
            ));
        }
        if let Some(req_sec) = required_security
            && !security_dominates(self.security, req_sec)
        {
            return Err(TranslationFault::s1(
                0,
                TranslationFaultKind::SecurityViolation,
                0,
                format!(
                    "access to sysreg `{reg_name}` requires {req_sec}, current is {}",
                    self.security
                ),
            ));
        }
        Ok(())
    }

    /// Check whether the current security state may access an MMIO/memory region owned by `owner`.
    pub fn check_mmio_access(
        &self,
        owner: SecurityState,
        addr: u64,
    ) -> Result<(), TranslationFault> {
        if security_dominates(self.security, owner) {
            Ok(())
        } else {
            Err(TranslationFault::s1(
                addr,
                TranslationFaultKind::SecurityViolation,
                0,
                format!(
                    "{:?} ({}) cannot access {owner} address {addr:#x}",
                    self.current_el, self.security
                ),
            ))
        }
    }

    /// Serialize EL3 state.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    /// Restore EL3 state.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        *self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn security_dominates(caller: SecurityState, target: SecurityState) -> bool {
    match (caller, target) {
        (SecurityState::Root, _) => true,
        (a, b) if a == b => true,
        (SecurityState::Secure, SecurityState::NonSecure) => true,
        (SecurityState::Realm, SecurityState::NonSecure) => true,
        _ => false,
    }
}
