//! Generic clean-room AArch64 guarded execution-level extension.
//!
//! Models banked guarded privilege state (`GL0`..`GL2`), a sticky configuration lock, a 16-entry
//! 4-bit permission-remap table, locked read-only physical memory ranges, and an EL0 system
//! register allowlist gated by a monotonically narrowing 64-bit capability umask.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

const MAX_RO_RANGES: usize = 4096;
const MAX_SYSREG_ALLOWLIST: usize = 4096;

const DEFAULT_ENTER_OPCODE: u32 = crate::chip_traps_a64::A64_INSN_GENTER;
const DEFAULT_EXIT_OPCODE: u32 = crate::chip_traps_a64::A64_INSN_GEXIT;

const fn default_enter_opcode() -> u32 {
    DEFAULT_ENTER_OPCODE
}

const fn default_exit_opcode() -> u32 {
    DEFAULT_EXIT_OPCODE
}

const fn default_opcode_mask() -> u32 {
    u32::MAX
}

/// Active guarded execution level.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum GuardedLevel {
    /// Standard unguarded execution.
    #[default]
    None = 0,
    /// Unprivileged guarded level (`GL0`).
    Gl0 = 1,
    /// Supervisor guarded level (`GL1`).
    Gl1 = 2,
    /// Hypervisor guarded level (`GL2`).
    Gl2 = 3,
}

/// Physical address range protected against writes by [`Aarch64GuardedExt`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct RoPhysRange {
    /// Inclusive physical start address.
    pub start: u64,
    /// Length in bytes (must not overflow `start + size`).
    pub size: u64,
    /// When `true`, this range cannot be removed until a full reset.
    pub locked: bool,
}

/// Decoded permission tuple from the 16 × 4-bit permission-remap table.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GuardedPerm {
    /// Read permission.
    pub read: bool,
    /// Write permission.
    pub write: bool,
    /// Execute permission.
    pub exec: bool,
}

/// Saved return frame yielded by [`Aarch64GuardedExt::exit_guarded`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GuardedReturnFrame {
    /// Saved return program counter (`ELR`).
    pub pc: u64,
    /// Saved processor state register (`SPSR`).
    pub spsr: u64,
    /// Guarded level that was exited.
    pub previous_level: GuardedLevel,
}

/// Generic AArch64 guarded-level extension state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aarch64GuardedExt {
    enabled: bool,
    level: GuardedLevel,
    locked: bool,
    /// Banked stack pointer for `GL0`.
    pub sp_gl0: u64,
    /// Banked stack pointer for `GL1`.
    pub sp_gl1: u64,
    /// Banked stack pointer for `GL2`.
    pub sp_gl2: u64,
    elr_gl0: u64,
    spsr_gl0: u64,
    /// Banked exception link register for `GL1`.
    pub elr_gl1: u64,
    /// Banked saved program status register for `GL1`.
    pub spsr_gl1: u64,
    /// Banked vector base address register for `GL1`.
    pub vbar_gl1: u64,
    /// Banked exception link register for `GL2`.
    pub elr_gl2: u64,
    /// Banked saved program status register for `GL2`.
    pub spsr_gl2: u64,
    /// Banked vector base address register for `GL2`.
    pub vbar_gl2: u64,
    /// Banked thread pointer / ID register for `GL1`.
    pub tpidr_gl1: u64,
    /// Banked thread pointer / ID register for `GL2`.
    pub tpidr_gl2: u64,
    perm_remap_el1: u64,
    ro_ranges: Vec<RoPhysRange>,
    el0_sysreg_allowlist: BTreeSet<u32>,
    sysreg_umask: u64,
    #[serde(default = "default_enter_opcode")]
    enter_opcode: u32,
    #[serde(default = "default_opcode_mask")]
    enter_mask: u32,
    #[serde(default = "default_exit_opcode")]
    exit_opcode: u32,
    #[serde(default = "default_opcode_mask")]
    exit_mask: u32,
    #[serde(default)]
    trap_enter_to_host: bool,
    #[serde(default)]
    saved_caller_sp: u64,
}

impl Default for Aarch64GuardedExt {
    fn default() -> Self {
        Self::new()
    }
}

impl Aarch64GuardedExt {
    /// Create a reset, disabled, unlocked guarded-level extension with full initial umask.
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: false,
            level: GuardedLevel::None,
            locked: false,
            sp_gl0: 0,
            sp_gl1: 0,
            sp_gl2: 0,
            elr_gl0: 0,
            spsr_gl0: 0,
            elr_gl1: 0,
            spsr_gl1: 0,
            vbar_gl1: 0,
            elr_gl2: 0,
            spsr_gl2: 0,
            vbar_gl2: 0,
            tpidr_gl1: 0,
            tpidr_gl2: 0,
            perm_remap_el1: 0,
            ro_ranges: Vec::new(),
            el0_sysreg_allowlist: BTreeSet::new(),
            sysreg_umask: u64::MAX,
            enter_opcode: DEFAULT_ENTER_OPCODE,
            enter_mask: u32::MAX,
            exit_opcode: DEFAULT_EXIT_OPCODE,
            exit_mask: u32::MAX,
            trap_enter_to_host: false,
            saved_caller_sp: 0,
        }
    }

    /// Configure the `(opcode, mask)` pair recognized for guarded-mode entry and exit instructions.
    pub fn set_opcodes(
        &mut self,
        enter_opcode: u32,
        enter_mask: u32,
        exit_opcode: u32,
        exit_mask: u32,
    ) {
        self.enter_opcode = enter_opcode & enter_mask;
        self.enter_mask = enter_mask;
        self.exit_opcode = exit_opcode & exit_mask;
        self.exit_mask = exit_mask;
    }

    /// Return `true` if `word` matches the configured guarded-mode entry instruction.
    #[must_use]
    pub const fn matches_enter_insn(&self, word: u32) -> bool {
        (word & self.enter_mask) == self.enter_opcode
    }

    /// Return `true` if `word` matches the configured guarded-mode exit instruction.
    #[must_use]
    pub const fn matches_exit_insn(&self, word: u32) -> bool {
        (word & self.exit_mask) == self.exit_opcode
    }

    /// Configure whether guarded-mode entry traps to the host as `SysExit::HostTrap`
    /// (for accelerated monitor dispatch) instead of branching to `vbar_gl2`/`vbar_gl1`.
    pub fn set_trap_enter_to_host(&mut self, trap: bool) {
        self.trap_enter_to_host = trap;
    }

    /// Return `true` when guarded-mode entry traps to the host.
    #[must_use]
    pub const fn trap_enter_to_host(&self) -> bool {
        self.trap_enter_to_host
    }

    /// Save the unguarded caller stack pointer before swapping to `sp_gl1`/`sp_gl2`.
    pub fn set_saved_caller_sp(&mut self, sp: u64) {
        self.saved_caller_sp = sp;
    }

    /// Return the saved unguarded caller stack pointer.
    #[must_use]
    pub const fn saved_caller_sp(&self) -> u64 {
        self.saved_caller_sp
    }

    /// Return `true` if the guarded extension is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enable or disable the guarded extension.
    ///
    /// Disabling is rejected once [`Self::lock`] has been set.
    pub fn set_enabled(&mut self, enabled: bool) -> Result<(), String> {
        if self.locked && !enabled && self.enabled {
            return Err("cannot disable guarded extension while locked".to_string());
        }
        if !enabled && self.level != GuardedLevel::None {
            return Err(
                "cannot disable guarded extension while inside a guarded level".to_string(),
            );
        }
        self.enabled = enabled;
        Ok(())
    }

    /// Return the currently active [`GuardedLevel`].
    #[must_use]
    pub const fn level(&self) -> GuardedLevel {
        self.level
    }

    /// Set the sticky configuration lock and lock all existing read-only physical ranges.
    pub fn lock(&mut self) {
        self.locked = true;
        self.lock_ro_ranges();
    }

    /// Return `true` if the sticky configuration lock is set.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.locked
    }

    /// Return the raw 64-bit `perm_remap_el1` register (`16` × `4`-bit entries).
    #[must_use]
    pub const fn perm_remap(&self) -> u64 {
        self.perm_remap_el1
    }

    /// Update the `16` × `4`-bit permission-remap table (rejected when locked).
    pub fn set_perm_remap(&mut self, val: u64) -> Result<(), String> {
        if self.locked {
            return Err("cannot modify permission-remap table while locked".to_string());
        }
        self.perm_remap_el1 = val;
        Ok(())
    }

    /// Decode entry `index` (`0..=15`) of `perm_remap_el1` (`bit 0 = R`, `bit 1 = W`,
    /// `bit 2 = X`, `bit 3 = guarded-only`).
    #[must_use]
    pub const fn decode_perm(&self, index: u8, in_guarded: bool) -> GuardedPerm {
        let nibble = ((self.perm_remap_el1 >> (((index & 0x0f) as u32) * 4)) & 0x0f) as u8;
        let guarded_only = (nibble & (1 << 3)) != 0;
        if guarded_only && !in_guarded {
            return GuardedPerm {
                read: false,
                write: false,
                exec: false,
            };
        }
        GuardedPerm {
            read: (nibble & (1 << 0)) != 0,
            write: (nibble & (1 << 1)) != 0,
            exec: (nibble & (1 << 2)) != 0,
        }
    }

    /// Register a read-only physical memory range, rejecting zero length, overflow, or capacity exhaustion.
    pub fn add_ro_range(&mut self, start: u64, size: u64, locked: bool) -> Result<(), String> {
        if size == 0 {
            return Err("read-only physical range size must be non-zero".to_string());
        }
        if start.checked_add(size).is_none() {
            return Err(format!(
                "read-only physical range overflow at {start:#x}+{size:#x}"
            ));
        }
        if self.ro_ranges.len() >= MAX_RO_RANGES {
            return Err("read-only physical range table is full".to_string());
        }
        self.ro_ranges.push(RoPhysRange {
            start,
            size,
            locked: locked || self.locked,
        });
        Ok(())
    }

    /// Borrow all registered read-only physical ranges.
    #[must_use]
    pub fn ro_ranges(&self) -> &[RoPhysRange] {
        &self.ro_ranges
    }

    /// Lock every currently registered read-only physical range.
    pub fn lock_ro_ranges(&mut self) {
        for range in &mut self.ro_ranges {
            range.locked = true;
        }
    }

    /// Verify that a physical write to `[addr, addr + size)` does not overflow or overlap any
    /// registered read-only physical range.
    pub fn check_phys_write(&self, addr: u64, size: u64) -> Result<(), String> {
        if size == 0 {
            return Ok(());
        }
        let end = addr
            .checked_add(size)
            .ok_or_else(|| format!("physical write range overflow at {addr:#x}+{size:#x}"))?;
        for range in &self.ro_ranges {
            if let Some(range_end) = range.start.checked_add(range.size)
                && addr < range_end
                && range.start < end
            {
                return Err(format!(
                    "write to {addr:#x}+{size:#x} overlaps read-only range {:#x}+{:#x}",
                    range.start, range.size
                ));
            }
        }
        Ok(())
    }

    /// Return the current 64-bit anti-escalation system-register capability umask.
    #[must_use]
    pub const fn sysreg_umask(&self) -> u64 {
        self.sysreg_umask
    }

    /// Update the 64-bit system-register capability umask, returning the resulting mask.
    ///
    /// When locked or executing below `GL1`, the mask can only narrow (`new_mask & self.sysreg_umask`).
    pub fn set_umask(&mut self, new_mask: u64) -> u64 {
        let must_narrow = self.locked || self.level < GuardedLevel::Gl1;
        if must_narrow {
            self.sysreg_umask &= new_mask;
        } else {
            self.sysreg_umask = new_mask;
        }
        self.sysreg_umask
    }

    /// Allow EL0 access to system register `encoding` when capability bit `cap_bit` (`0..64`)
    /// is set in `sysreg_umask`.
    ///
    /// Rejected when locked, when `cap_bit >= 64`, or when `cap_bit` is masked off.
    pub fn allow_el0_sysreg(&mut self, encoding: u32, cap_bit: u8) -> Result<(), String> {
        if self.locked {
            return Err("cannot widen EL0 sysreg allowlist while locked".to_string());
        }
        if cap_bit >= 64 {
            return Err(format!("invalid sysreg capability bit {cap_bit}"));
        }
        if (self.sysreg_umask & (1u64 << cap_bit)) == 0 {
            return Err(format!(
                "sysreg capability bit {cap_bit} is cleared by umask"
            ));
        }
        if self.el0_sysreg_allowlist.len() >= MAX_SYSREG_ALLOWLIST
            && !self.el0_sysreg_allowlist.contains(&encoding)
        {
            return Err("EL0 sysreg allowlist is full".to_string());
        }
        let _inserted = self.el0_sysreg_allowlist.insert(encoding);
        Ok(())
    }

    /// Check whether EL0 may access system register `encoding` under capability bit `cap_bit`.
    pub fn check_el0_sysreg(&self, encoding: u32, cap_bit: u8) -> Result<(), String> {
        if cap_bit >= 64 {
            return Err(format!("invalid sysreg capability bit {cap_bit}"));
        }
        if (self.sysreg_umask & (1u64 << cap_bit)) == 0 {
            return Err(format!(
                "EL0 sysreg {encoding:#x} denied: capability bit {cap_bit} masked off"
            ));
        }
        if !self.el0_sysreg_allowlist.contains(&encoding) {
            return Err(format!("EL0 sysreg {encoding:#x} denied: not in allowlist"));
        }
        Ok(())
    }

    /// Enter a strictly higher guarded level, saving `(return_pc, return_spsr)` into that level's
    /// banked link/status registers.
    pub fn enter_guarded(
        &mut self,
        target: GuardedLevel,
        return_pc: u64,
        return_spsr: u64,
    ) -> Result<(), String> {
        if !self.enabled {
            return Err("cannot enter guarded level while extension is disabled".to_string());
        }
        if target <= self.level {
            return Err(format!(
                "cannot enter {:?} from {:?}: target must be strictly higher",
                target, self.level
            ));
        }
        match target {
            GuardedLevel::None => {
                return Err("cannot enter GuardedLevel::None".to_string());
            }
            GuardedLevel::Gl0 => {
                self.elr_gl0 = return_pc;
                self.spsr_gl0 = return_spsr;
            }
            GuardedLevel::Gl1 => {
                self.elr_gl1 = return_pc;
                self.spsr_gl1 = return_spsr;
            }
            GuardedLevel::Gl2 => {
                self.elr_gl2 = return_pc;
                self.spsr_gl2 = return_spsr;
            }
        }
        self.level = target;
        Ok(())
    }

    /// Exit to a strictly lower guarded level, returning the exited level's saved return frame.
    pub fn exit_guarded(&mut self, target: GuardedLevel) -> Result<GuardedReturnFrame, String> {
        if target >= self.level {
            return Err(format!(
                "cannot exit to {:?} from {:?}: target must be strictly lower",
                target, self.level
            ));
        }
        let previous_level = self.level;
        let (pc, spsr) = match previous_level {
            GuardedLevel::None => (0, 0),
            GuardedLevel::Gl0 => (self.elr_gl0, self.spsr_gl0),
            GuardedLevel::Gl1 => (self.elr_gl1, self.spsr_gl1),
            GuardedLevel::Gl2 => (self.elr_gl2, self.spsr_gl2),
        };
        self.level = target;
        Ok(GuardedReturnFrame {
            pc,
            spsr,
            previous_level,
        })
    }

    /// Return the active [`GuardedLevel`], or [`GuardedLevel::None`] when disabled.
    #[must_use]
    pub const fn active_guarded_level(&self) -> GuardedLevel {
        if self.enabled {
            self.level
        } else {
            GuardedLevel::None
        }
    }

    /// Return the architectural privilege level `base_el` without aliasing guarded levels onto
    /// higher exception levels (so `EL0 + GL1` never collides with `EL2`, and `EL1 + GL1` never
    /// collides with `EL3`).
    ///
    /// Callers that need to distinguish guarded execution modes should inspect
    /// [`Self::active_guarded_level`] (propagated separately on [`crate::BusTxn::guarded_level`]).
    #[must_use]
    pub const fn effective_priv_level(&self, base_el: u8) -> u8 {
        base_el
    }

    /// Return the deterministic 16-bit security-domain tag for the active guarded level.
    #[must_use]
    pub const fn security_domain_tag(&self) -> u16 {
        if !self.enabled { 0 } else { self.level as u16 }
    }

    /// Perform a cold reset of all guarded-extension registers, locks, ranges, and allowlists.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Serialize complete extension state deterministically.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    /// Restore extension state from bytes produced by [`Self::snapshot`], rejecting trailing bytes.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in Aarch64GuardedExt snapshot".to_string());
        }
        if decoded.ro_ranges.len() > MAX_RO_RANGES
            || decoded.el0_sysreg_allowlist.len() > MAX_SYSREG_ALLOWLIST
        {
            return Err("Aarch64GuardedExt snapshot exceeds table limits".to_string());
        }
        for range in &decoded.ro_ranges {
            if range.size == 0 || range.start.checked_add(range.size).is_none() {
                return Err(format!(
                    "invalid read-only range {:#x}+{:#x} in Aarch64GuardedExt snapshot",
                    range.start, range.size
                ));
            }
        }
        *self = decoded;
        Ok(())
    }
}
