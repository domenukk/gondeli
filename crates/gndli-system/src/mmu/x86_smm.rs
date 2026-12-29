//! Clean-room `x86_64` System Management Mode (SMM) and SMRAM (`SMRAMC` / `TSEG`) isolation.
//!
//! Enforces sticky `SMRAMC.D_LCK`: once `D_LCK = 1`, `D_OPEN` is forced to `0` and both
//! `SMRAMC` and `TSEG` remain locked until [`X86Smm::reset`]. Non-SMM CPU accesses and
//! **all** DMA accesses to closed/locked SMRAM (`0xA0000..=0xBFFFF` and `TSEG`) are rejected.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::mmu::{TranslationFault, TranslationFaultKind};
use crate::trust::{AccessKind, SecurityState};

/// Default `SMBASE` after platform reset (`0x0003_0000`).
pub const DEFAULT_SMBASE: u32 = 0x0003_0000;
/// SMI handler entry offset relative to `SMBASE` (`SMBASE + 0x8000`).
pub const SMM_ENTRY_OFFSET: u64 = 0x8000;
/// Compatible SMRAM base address (`0xA0000`).
pub const COMPAT_SMRAM_BASE: u64 = 0x000A_0000;
/// Compatible SMRAM length (`128 KiB`, covering `0xA0000..=0xBFFFF`).
pub const COMPAT_SMRAM_SIZE: u64 = 0x0002_0000;

/// `SMRAMC.G_SMRAME` (bit 3): global SMRAM enable.
pub const SMRAMC_G_SMRAME: u8 = 1 << 3;
/// `SMRAMC.D_LCK` (bit 4): sticky SMRAM lock until reset (forces `D_OPEN = 0`).
pub const SMRAMC_D_LCK: u8 = 1 << 4;
/// `SMRAMC.D_CLS` (bit 5): SMRAM closed to non-SMM data accesses.
pub const SMRAMC_D_CLS: u8 = 1 << 5;
/// `SMRAMC.D_OPEN` (bit 6): SMRAM open to non-SMM CPU accesses when unlocked and not closed.
pub const SMRAMC_D_OPEN: u8 = 1 << 6;

/// Architectural context captured on [`X86Smm::enter_smm`] and restored on [`X86Smm::rsm`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmmSaveState {
    /// Interrupted guest `RIP`.
    pub pc: u64,
    /// Saved named registers (full 64-bit/128-bit values, avoiding SLEIGH's 4-byte `rsm` bug).
    pub regs: BTreeMap<String, u128>,
    /// Security state active before entering SMM (e.g. [`SecurityState::NonSecure`]).
    pub prev_security: SecurityState,
    /// `SMBASE` at entry time.
    pub smbase: u32,
}

/// `x86_64` SMM / SMRAM controller and state-save tracker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X86Smm {
    smbase: u32,
    tseg_base: u64,
    tseg_size: u64,
    smramc: u8,
    in_smm: bool,
    saved_state: Option<SmmSaveState>,
}

impl Default for X86Smm {
    fn default() -> Self {
        Self::new(0x0010_0000, 0x0010_0000)
    }
}

impl X86Smm {
    /// Create a new SMM controller with the given `TSEG` base and size (`SMRAMC` unlocked,
    /// `G_SMRAME` disabled).
    #[must_use]
    pub const fn new(tseg_base: u64, tseg_size: u64) -> Self {
        Self {
            smbase: DEFAULT_SMBASE,
            tseg_base,
            tseg_size,
            smramc: 0,
            in_smm: false,
            saved_state: None,
        }
    }

    /// Return the current `SMBASE`.
    #[must_use]
    pub const fn smbase(&self) -> u32 {
        self.smbase
    }

    /// Relocate `SMBASE` (only permitted while executing inside SMM or before locking).
    pub fn set_smbase(&mut self, new_smbase: u32) -> Result<(), TranslationFault> {
        if !self.in_smm && self.is_locked() {
            return Err(TranslationFault::s1(
                u64::from(new_smbase),
                TranslationFaultKind::SecurityViolation,
                0,
                "cannot modify SMBASE outside SMM while D_LCK=1",
            ));
        }
        self.smbase = new_smbase & !0x7fff;
        Ok(())
    }

    /// Return the configured `TSEG` base and size `(base, size)`.
    #[must_use]
    pub const fn tseg(&self) -> (u64, u64) {
        (self.tseg_base, self.tseg_size)
    }

    /// Update `TSEG` base and size. Ignored once `D_LCK=1`.
    pub fn set_tseg(&mut self, base: u64, size: u64) -> bool {
        if self.is_locked() {
            return false;
        }
        self.tseg_base = base;
        self.tseg_size = size;
        true
    }

    /// Return the raw `SMRAMC` register value.
    #[must_use]
    pub const fn smramc(&self) -> u8 {
        self.smramc
    }

    /// Return `true` if `SMRAMC.D_LCK` is latched.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        (self.smramc & SMRAMC_D_LCK) != 0
    }

    /// Return `true` if the CPU is currently executing inside SMM.
    #[must_use]
    pub const fn in_smm(&self) -> bool {
        self.in_smm
    }

    /// Write `SMRAMC`.
    ///
    /// Once `D_LCK` is set, `D_OPEN` is cleared to `0` and all subsequent writes to
    /// `SMRAMC` are ignored until [`Self::reset`].
    pub fn write_smramc(&mut self, val: u8) -> bool {
        if self.is_locked() {
            return false;
        }
        let mut next = val;
        if (next & SMRAMC_D_LCK) != 0 {
            next &= !SMRAMC_D_OPEN;
            next |= SMRAMC_D_LCK;
        }
        self.smramc = next;
        true
    }

    /// Reset SMM state (clears `D_LCK`, exits SMM, clears saved state, restores `DEFAULT_SMBASE`).
    pub fn reset(&mut self) {
        self.smbase = DEFAULT_SMBASE;
        self.smramc = 0;
        self.in_smm = false;
        self.saved_state = None;
    }

    /// Return `true` if `[addr, addr + size)` overlaps active compatible SMRAM or `TSEG`.
    #[must_use]
    pub fn is_smram_range(&self, addr: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(size) else {
            return true;
        };
        if (self.smramc & SMRAMC_G_SMRAME) != 0
            && addr < COMPAT_SMRAM_BASE + COMPAT_SMRAM_SIZE
            && COMPAT_SMRAM_BASE < end
        {
            return true;
        }
        if self.tseg_size > 0
            && let Some(tseg_end) = self.tseg_base.checked_add(self.tseg_size)
            && addr < tseg_end
            && self.tseg_base < end
        {
            return true;
        }
        false
    }

    /// Check whether an access of `kind` to `[addr, addr + size)` is allowed.
    ///
    /// DMA is **always** blocked from SMRAM. Non-SMM CPU accesses are blocked whenever
    /// `D_LCK=1`, `D_CLS=1`, or `D_OPEN=0`.
    pub fn check_access(
        &self,
        addr: u64,
        size: u64,
        kind: AccessKind,
    ) -> Result<(), TranslationFault> {
        if !self.is_smram_range(addr, size) {
            return Ok(());
        }
        if kind.is_dma() {
            return Err(TranslationFault::s1(
                addr,
                TranslationFaultKind::SecurityViolation,
                0,
                format!("DMA {:?} to SMRAM at {addr:#x} blocked", kind),
            ));
        }
        if self.in_smm {
            return Ok(());
        }
        let open = (self.smramc & SMRAMC_D_OPEN) != 0;
        let closed = (self.smramc & SMRAMC_D_CLS) != 0;
        if self.is_locked() || closed || !open {
            return Err(TranslationFault::s1(
                addr,
                TranslationFaultKind::SecurityViolation,
                0,
                format!(
                    "non-SMM {:?} to SMRAM at {addr:#x} blocked (SMRAMC={:#04x})",
                    kind, self.smramc
                ),
            ));
        }
        Ok(())
    }

    /// Enter SMM in response to an SMI, saving architectural state and returning the entry PC
    /// (`SMBASE + 0x8000`).
    pub fn enter_smm(
        &mut self,
        pc: u64,
        regs: BTreeMap<String, u128>,
        prev_security: SecurityState,
    ) -> Result<u64, TranslationFault> {
        if self.in_smm {
            return Err(TranslationFault::s1(
                pc,
                TranslationFaultKind::SecurityViolation,
                0,
                "nested SMI entry rejected while already in SMM",
            ));
        }
        self.saved_state = Some(SmmSaveState {
            pc,
            regs,
            prev_security,
            smbase: self.smbase,
        });
        self.in_smm = true;
        Ok(u64::from(self.smbase) + SMM_ENTRY_OFFSET)
    }

    /// Execute `RSM`, exiting SMM and returning the saved architectural context.
    ///
    /// Fails if executed outside SMM (`#UD`).
    pub fn rsm(&mut self) -> Result<SmmSaveState, TranslationFault> {
        if !self.in_smm {
            return Err(TranslationFault::s1(
                0,
                TranslationFaultKind::PermissionDenied,
                0,
                "RSM executed outside SMM (#UD)",
            ));
        }
        self.in_smm = false;
        self.saved_state.take().ok_or_else(|| {
            TranslationFault::s1(
                0,
                TranslationFaultKind::SecurityViolation,
                0,
                "missing SMM save-state record",
            )
        })
    }

    /// Serialize SMM state.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    /// Restore SMM state.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        *self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        Ok(())
    }
}
