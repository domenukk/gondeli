//! AArch64 EL1/EL2 synchronous exception, `SVC`, `BRK`, `HVC`/`SMC` vector sync, and `ERET`
//! register/stack-banking helpers for full-system Linux boot (`auto_sync_paging == true`).

#![forbid(unsafe_code)]

use std::sync::atomic::Ordering;

use gndli_core::{Address, ArchId};
use gndli_emu::{MemFaultKind, VaAccess, autia, autib};
use gndli_sleigh::IsaInfo;

use crate::a64_abort_iss::{
    EC_DABT_CURR, EC_DABT_LOWER, EC_IABT_CURR, EC_IABT_LOWER, ESR_FSC_PERMISSION_L3,
    ESR_FSC_SYNC_EXT_ABORT, ESR_FSC_TRANSLATION_L3, ESR_ISS_S1PTW, ESR_ISS_WNR, HCR_EL2_TGE,
    KEY_HPFAR_EL2, a64_fsc_allows_isv, decode_a64_dabt_isv, encode_hpfar_el2,
};
use crate::a64_sys_dec::is_a64_fp_or_simd_word;
use crate::chip::Chip;
use crate::mmu::{ChipTranslator, ExceptionFrame, ExceptionLevel, GuardedLevel};

/// Unallocated AArch64 opcode encoding for guarded-mode entry (`genter`).
pub const A64_INSN_GENTER: u32 = 0x0020_1fe0;
/// Unallocated AArch64 opcode encoding for guarded-mode exit (`gexit`).
pub const A64_INSN_GEXIT: u32 = 0x0020_1fe1;

/// Pointer-authentication variant for AArch64 `ERET` / `ERETAA` / `ERETAB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum A64EretAuth {
    None,
    KeyA,
    KeyB,
}

impl A64EretAuth {
    #[must_use]
    pub(crate) const fn from_arg(raw: u64) -> Self {
        match raw {
            1 => Self::KeyA,
            2 => Self::KeyB,
            _ => Self::None,
        }
    }
}

const A64_XREGS: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];
const SCTLR_ENIA_BIT: u64 = 1 << 31;
const SCTLR_ENIB_BIT: u64 = 1 << 30;

#[derive(Clone, Copy, Debug)]
struct A64UnprivLdSt {
    bytes: usize,
    is_store: bool,
    sign_ext: bool,
    sign_ext_to_32: bool,
    rn: u8,
    rt: u8,
    imm9: i64,
}

const fn decode_a64_unpriv_ldst(word: u32) -> Option<A64UnprivLdSt> {
    if (word & 0x3b20_0c00) != 0x3800_0800 {
        return None;
    }
    let size = ((word >> 30) & 3) as u8;
    let opc = ((word >> 22) & 3) as u8;
    let (is_store, sign_ext, sign_ext_to_32) = match (size, opc) {
        (_, 0) => (true, false, false),
        (_, 1) => (false, false, false),
        (0..=2, 2) => (false, true, false),
        (0 | 1, 3) => (false, true, true),
        _ => return None,
    };
    let raw9 = ((word >> 12) & 0x1ff) as i32;
    let imm9 = ((raw9 << 23) >> 23) as i64;
    Some(A64UnprivLdSt {
        bytes: 1usize << size,
        is_store,
        sign_ext,
        sign_ext_to_32,
        rn: ((word >> 5) & 0x1f) as u8,
        rt: (word & 0x1f) as u8,
        imm9,
    })
}

/// Outcome of checking an AArch64 unallocated opcode against [`crate::Aarch64GuardedExt`].
pub(crate) enum GuardedInsnOutcome {
    /// Not a guarded-mode instruction (or disallowed at current EL); continue normal sync dispatch.
    NotHandled,
    /// Handled in-guest (`GL1`/`GL2` entry or exit completed).
    Handled,
    /// Configured to trap guarded-mode entry to the host monitor.
    HostTrap(crate::error::SysExit),
}

struct GuardedEntryTarget {
    level: GuardedLevel,
    entry_pc: u64,
    banked_sp: u64,
}

/// Cached `(offset, size)` for a single frequently polled architectural register.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CachedRegSlot {
    pub(crate) offset: u64,
    pub(crate) size: u8,
}

/// Pre-resolved register offsets avoiding string-keyed lookups in IRQ/trap polling paths.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CachedIrqRegs {
    pub(crate) daif: CachedRegSlot,
    pub(crate) vbar_el1: CachedRegSlot,
    pub(crate) vbar_el2: CachedRegSlot,
    pub(crate) spsel: CachedRegSlot,
    pub(crate) cpsr: CachedRegSlot,
    pub(crate) cpacr_el1: CachedRegSlot,
    pub(crate) cptr_el2: CachedRegSlot,
    pub(crate) hcr_el2: CachedRegSlot,
}

impl CachedIrqRegs {
    pub(crate) fn from_isa(isa: &IsaInfo) -> Self {
        let slot = |name: &str| {
            isa.registers
                .by_name(name)
                .map_or(CachedRegSlot::default(), |r| CachedRegSlot {
                    offset: r.offset,
                    size: r.size.min(8) as u8,
                })
        };
        Self {
            daif: slot("daif"),
            vbar_el1: slot("vbar_el1"),
            vbar_el2: slot("vbar_el2"),
            spsel: slot("spsel"),
            cpsr: slot("cpsr"),
            cpacr_el1: slot("cpacr_el1"),
            cptr_el2: slot("cptr_el2"),
            hcr_el2: slot("hcr_el2"),
        }
    }
}

/// Internal `extra_sysregs` key backing `SP_EL1` when the guest runs at `EL0t`.
const KEY_SP_EL1: u32 = 0xffff_a641;
const SPSR_PAN_SHIFT: u32 = 22;
/// Internal `extra_sysregs` key backing `SP_EL2` when the guest runs below `EL2`.
const KEY_SP_EL2: u32 = 0xffff_a642;
impl Chip {
    pub(super) fn set_a64_reg_opt(&mut self, name: &str, val: u64) {
        if self.emu.isa_info().registers.by_name(name).is_some() {
            let _w = self.emu.set_reg(name, u128::from(val));
        }
    }

    pub(super) fn save_extra_sysreg(&mut self, key: u32, val: u64) {
        if let Ok(mut g) = self.extra_sysregs.lock() {
            let _prev = g.insert(key, val);
        }
    }

    pub(super) fn load_extra_sysreg(&self, key: u32) -> Option<u64> {
        match self.extra_sysregs.lock() {
            Ok(g) => g.get(&key).copied(),
            Err(_p) => None,
        }
    }

    pub(super) fn pack_a64_spsr(&self, from_el: ExceptionLevel) -> u64 {
        let spsel = if from_el == ExceptionLevel::El0 {
            0
        } else {
            self.read_reg_u64_opt("spsel") & 1
        };
        let daif = self.read_reg_u64_opt("daif") & 0x3c0;
        let ng = self.read_reg_u64_opt("NG") & 1;
        let zr = self.read_reg_u64_opt("ZR") & 1;
        let cy = self.read_reg_u64_opt("CY") & 1;
        let ov = self.read_reg_u64_opt("OV") & 1;
        let pan = self.read_reg_u64_opt("pan") & 1;
        (u64::from(from_el.as_u8()) << 2)
            | spsel
            | daif
            | (pan << SPSR_PAN_SHIFT)
            | (ng << 31)
            | (zr << 30)
            | (cy << 29)
            | (ov << 28)
    }

    fn unpack_a64_pstate(&mut self, spsr: u64) {
        self.set_a64_reg_opt("spsel", spsr & 1);
        self.set_a64_reg_opt("daif", spsr & 0x3c0);
        self.set_a64_reg_opt("pan", (spsr >> SPSR_PAN_SHIFT) & 1);
        self.set_a64_reg_opt("NG", (spsr >> 31) & 1);
        self.set_a64_reg_opt("ZR", (spsr >> 30) & 1);
        self.set_a64_reg_opt("CY", (spsr >> 29) & 1);
        self.set_a64_reg_opt("OV", (spsr >> 28) & 1);
    }

    const fn sp_bank(el: ExceptionLevel, spsel: u64) -> u8 {
        match (el, spsel & 1) {
            (ExceptionLevel::El0, _) | (_, 0) => 0,
            (ExceptionLevel::El1, _) => 1,
            (ExceptionLevel::El2, _) => 2,
            (ExceptionLevel::El3, _) => 3,
        }
    }

    fn save_a64_banked_sp(&mut self, bank: u8, val: u64) {
        match bank {
            0 => self.set_a64_reg_opt("sp_el0", val),
            1 => {
                if self.emu.isa_info().registers.by_name("sp_el1").is_some() {
                    let _w = self.emu.set_reg("sp_el1", u128::from(val));
                } else {
                    self.save_extra_sysreg(KEY_SP_EL1, val);
                }
            }
            2 => {
                if self.emu.isa_info().registers.by_name("sp_el2").is_some() {
                    let _w = self.emu.set_reg("sp_el2", u128::from(val));
                } else {
                    self.save_extra_sysreg(KEY_SP_EL2, val);
                }
            }
            _ => {}
        }
    }

    fn load_a64_banked_sp(&self, bank: u8) -> Option<u64> {
        match bank {
            0 => Some(self.read_reg_u64_opt("sp_el0")),
            1 => {
                if self.emu.isa_info().registers.by_name("sp_el1").is_some() {
                    Some(self.read_reg_u64_opt("sp_el1"))
                } else {
                    self.load_extra_sysreg(KEY_SP_EL1)
                }
            }
            2 => {
                if self.emu.isa_info().registers.by_name("sp_el2").is_some() {
                    Some(self.read_reg_u64_opt("sp_el2"))
                } else {
                    self.load_extra_sysreg(KEY_SP_EL2)
                }
            }
            _ => None,
        }
    }

    pub(super) fn swap_a64_sp_on_el_change(
        &mut self,
        from: ExceptionLevel,
        to: ExceptionLevel,
        to_spsel: u64,
    ) {
        let from_spsel = self.read_reg_u64_opt("spsel") & 1;
        let from_bank = Self::sp_bank(from, from_spsel);
        let to_bank = Self::sp_bank(to, to_spsel & 1);
        if from_bank == to_bank {
            return;
        }
        let cur_sp = self.read_reg_u64_opt("sp");
        self.save_a64_banked_sp(from_bank, cur_sp);
        if let Some(next_sp) = self.load_a64_banked_sp(to_bank)
            && next_sp != 0
        {
            self.set_a64_reg_opt("sp", next_sp);
        }
    }

    /// Pull guest `vbar_el2` / `vbar_el3` into `self.el3` when `auto_sync_paging` is active so
    /// EL2/EL3 hypervisor stubs (e.g. KVM `__kvm_hyp_init`) run when installed.
    pub(crate) fn sync_a64_vbars_from_guest(&mut self) {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Aarch64 {
            return;
        }
        let v1 = self.read_reg_u64_opt("vbar_el1");
        let v2 = self.read_reg_u64_opt("vbar_el2");
        let v3 = self.read_reg_u64_opt("vbar_el3");
        if let Some(el3) = self.el3.as_mut() {
            if v1 != 0 {
                el3.vbar_el1 = v1;
            }
            if v2 != 0 {
                el3.vbar_el2 = v2;
            }
            if v3 != 0 {
                el3.vbar_el3 = v3;
            }
        }
    }

    /// Mirror `elr_el2`/`spsr_el2`/`esr_el2` from `self.el3` into `CpuState` after `HVC` branches
    /// to an EL2 vector, and swap `sp` into `SP_EL2`.
    pub(crate) fn mirror_a64_hvc_entry(&mut self, from_el: ExceptionLevel) {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Aarch64 {
            return;
        }
        let spsr = self.pack_a64_spsr(from_el);
        let Some((elr, esr)) = self.el3.as_mut().map(|e| {
            e.spsr_el2 = spsr;
            (e.elr_el2, e.esr_el2)
        }) else {
            return;
        };
        self.set_a64_reg_opt("elr_el2", elr);
        self.set_a64_reg_opt("spsr_el2", spsr);
        self.set_a64_reg_opt("esr_el2", esr);
        self.swap_a64_sp_on_el_change(from_el, ExceptionLevel::El2, 1);
        self.set_a64_reg_opt("spsel", 1);
        self.set_a64_reg_opt("daif", 0x3c0);
    }

    fn write_a64_hpfar_el2(&mut self, val: u64) {
        if self.emu.isa_info().registers.by_name("hpfar_el2").is_some() {
            let _w = self.emu.set_reg("hpfar_el2", u128::from(val));
        } else {
            self.save_extra_sysreg(KEY_HPFAR_EL2, val);
        }
    }

    /// Deliver a synchronous exception to AArch64 `EL1` (or `EL2` when taken from `EL2`, or from
    /// `EL0` with `HCR_EL2.TGE == 1`) via `VBAR_ELx` when `auto_sync_paging` is enabled and
    /// `VBAR_ELx != 0`.
    ///
    /// For `EC == 0x00` (unallocated/unknown instruction), intercepts [`A64_INSN_GENTER`] and
    /// [`A64_INSN_GEXIT`] when an enabled [`crate::Aarch64GuardedExt`] is attached (rejecting
    /// `EL0` and invalid transitions so they fall through to `UND` / `DecodeError`).
    pub(crate) fn try_deliver_a64_sync(
        &mut self,
        ec: u8,
        iss: u32,
        elr: u64,
        far: Option<u64>,
    ) -> bool {
        if self.emu.isa_info().arch != ArchId::Aarch64 {
            return false;
        }
        if ec == 0x00
            && matches!(
                self.try_handle_a64_guarded_insn(elr),
                GuardedInsnOutcome::Handled
            )
        {
            return true;
        }
        if !self.auto_sync_paging {
            return false;
        }
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        let hcr_tge = (self.read_cached_reg(self.irq_regs.hcr_el2) & HCR_EL2_TGE) != 0;
        let target_el = match from_el {
            ExceptionLevel::El0 if hcr_tge => ExceptionLevel::El2,
            ExceptionLevel::El0 | ExceptionLevel::El1 => ExceptionLevel::El1,
            ExceptionLevel::El2 => ExceptionLevel::El2,
            ExceptionLevel::El3 => return false,
        };
        self.try_deliver_a64_sync_to(from_el, target_el, ec, iss, elr, far)
    }

    pub(crate) fn try_handle_a64_decode_error(&mut self, pc: u64) -> GuardedInsnOutcome {
        match self.try_handle_a64_guarded_insn(pc) {
            GuardedInsnOutcome::NotHandled => {
                if self.try_deliver_a64_sync(0x00, 0, pc, None) {
                    GuardedInsnOutcome::Handled
                } else {
                    GuardedInsnOutcome::NotHandled
                }
            }
            other => other,
        }
    }

    fn try_handle_a64_guarded_insn(&mut self, pc: u64) -> GuardedInsnOutcome {
        let Some(ext) = self.guarded_ext.as_ref() else {
            return GuardedInsnOutcome::NotHandled;
        };
        if !ext.is_enabled() {
            return GuardedInsnOutcome::NotHandled;
        }
        let priv_lvl = self.priv_level();
        if priv_lvl == 0 {
            return GuardedInsnOutcome::NotHandled;
        }
        let space = self.default_space();
        let mut raw = [0u8; 4];
        if self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, pc), &mut raw)
            .is_err()
        {
            return GuardedInsnOutcome::NotHandled;
        }
        let word = u32::from_le_bytes(raw);
        let (is_enter, is_exit, trap_host) = match self.guarded_ext.as_ref() {
            Some(ext) => (
                ext.matches_enter_insn(word),
                ext.matches_exit_insn(word),
                ext.trap_enter_to_host(),
            ),
            None => return GuardedInsnOutcome::NotHandled,
        };
        if is_enter {
            if trap_host {
                return GuardedInsnOutcome::HostTrap(crate::error::SysExit::HostTrap {
                    chip: Some(self.id),
                    reason: "a64_genter".to_string(),
                });
            }
            let from_el = match priv_lvl {
                1 => ExceptionLevel::El1,
                2 => ExceptionLevel::El2,
                _ => ExceptionLevel::El3,
            };
            let spsr = self.pack_a64_spsr(from_el);
            let caller_sp = self.read_reg_u64_opt("sp");
            let return_pc = pc.wrapping_add(4);
            let Some(ext) = self.guarded_ext.as_mut() else {
                return GuardedInsnOutcome::NotHandled;
            };
            let entry = if from_el == ExceptionLevel::El2 || ext.vbar_gl2 != 0 {
                GuardedEntryTarget {
                    level: GuardedLevel::Gl2,
                    entry_pc: ext.vbar_gl2,
                    banked_sp: ext.sp_gl2,
                }
            } else {
                GuardedEntryTarget {
                    level: GuardedLevel::Gl1,
                    entry_pc: ext.vbar_gl1,
                    banked_sp: ext.sp_gl1,
                }
            };
            if entry.entry_pc == 0 || ext.enter_guarded(entry.level, return_pc, spsr).is_err() {
                return GuardedInsnOutcome::NotHandled;
            }
            ext.set_saved_caller_sp(caller_sp);
            if entry.banked_sp != 0 {
                self.set_a64_reg_opt("sp", entry.banked_sp);
            }
            self.emu.set_pc(Address::new(space, entry.entry_pc));
            return GuardedInsnOutcome::Handled;
        }
        if is_exit {
            let Some(ext) = self.guarded_ext.as_mut() else {
                return GuardedInsnOutcome::NotHandled;
            };
            let Ok(frame) = ext.exit_guarded(GuardedLevel::None) else {
                return GuardedInsnOutcome::NotHandled;
            };
            let saved_sp = ext.saved_caller_sp();
            let had_banked_sp = match frame.previous_level {
                GuardedLevel::Gl2 => ext.sp_gl2 != 0,
                GuardedLevel::Gl1 => ext.sp_gl1 != 0,
                GuardedLevel::Gl0 => ext.sp_gl0 != 0,
                GuardedLevel::None => false,
            };
            self.unpack_a64_pstate(frame.spsr);
            if had_banked_sp {
                self.set_a64_reg_opt("sp", saved_sp);
            }
            self.emu.set_pc(Address::new(space, frame.pc));
            return GuardedInsnOutcome::Handled;
        }
        GuardedInsnOutcome::NotHandled
    }

    pub(crate) fn try_deliver_a64_sync_to(
        &mut self,
        from_el: ExceptionLevel,
        target_el: ExceptionLevel,
        ec: u8,
        iss: u32,
        elr: u64,
        far: Option<u64>,
    ) -> bool {
        let is_el2 = target_el == ExceptionLevel::El2;
        if is_el2 && self.el3.is_none() {
            return false;
        }
        let vbar = if is_el2 {
            self.read_cached_reg(self.irq_regs.vbar_el2)
        } else {
            self.read_cached_reg(self.irq_regs.vbar_el1)
        };
        if vbar == 0 {
            return false;
        }
        let spsel = self.read_cached_reg(self.irq_regs.spsel) & 1;
        let vec_off = if from_el.as_u8() < target_el.as_u8() {
            0x400u64
        } else if spsel == 1 {
            0x200u64
        } else {
            0x000u64
        };
        let target = vbar.wrapping_add(vec_off);
        if target == elr {
            return false;
        }
        let spsr = self.pack_a64_spsr(from_el);
        let esr = (u64::from(ec) << 26) | (1u64 << 25) | u64::from(iss & 0x01ff_ffff);
        self.swap_a64_sp_on_el_change(from_el, target_el, 1);
        if is_el2 {
            self.set_a64_reg_opt("elr_el2", elr);
            self.set_a64_reg_opt("spsr_el2", spsr);
            self.set_a64_reg_opt("esr_el2", esr);
            if let Some(f) = far {
                self.set_a64_reg_opt("far_el2", f);
            }
            if let Some(el3) = self.el3.as_mut() {
                el3.current_el = ExceptionLevel::El2;
                el3.elr_el2 = elr;
                el3.spsr_el2 = spsr;
                el3.esr_el2 = esr;
            }
            self.set_a64_reg_opt("currentel", 0x8);
        } else {
            self.set_a64_reg_opt("elr_el1", elr);
            self.set_a64_reg_opt("spsr_el1", spsr);
            self.set_a64_reg_opt("esr_el1", esr);
            if let Some(f) = far {
                self.set_a64_reg_opt("far_el1", f);
            }
            if let Some(el3) = self.el3.as_mut() {
                el3.current_el = ExceptionLevel::El1;
                el3.elr_el1 = elr;
                el3.spsr_el1 = spsr;
            }
            self.set_a64_reg_opt("currentel", 0x4);
        }
        self.set_a64_reg_opt("spsel", 1);
        self.set_a64_reg_opt("daif", 0x3c0);
        if !is_el2 && (self.read_reg_u64_opt("sctlr_el1") & (1 << 23)) == 0 {
            self.set_a64_reg_opt("pan", 1);
        }
        self.priv_level_override = None;
        self.sync_mmu_mode();
        if is_el2 && from_el != ExceptionLevel::El2 {
            let _changed = self.sync_guest_paging_regs();
        }
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, target));
        true
    }

    /// Recompute whether `CPACR_EL1.FPEN` or `CPTR_EL2.TFP` currently restricts FP/SIMD access.
    pub(crate) fn refresh_a64_fp_trap_flag(&mut self) {
        let cpacr = self.read_cached_reg(self.irq_regs.cpacr_el1);
        let cptr = self.read_cached_reg(self.irq_regs.cptr_el2);
        let hcr = self.read_cached_reg(self.irq_regs.hcr_el2);
        let fpen = (cpacr >> 20) & 3;
        let e2h = (hcr & (1 << 34)) != 0;
        let mut mask = 0u8;
        if matches!(fpen, 0 | 2) {
            mask |= (1 << 0) | (1 << 1);
        } else if fpen == 1 {
            mask |= 1 << 0;
        }
        let cptr_traps = if e2h {
            let cf = (cptr >> 20) & 3;
            if matches!(cf, 0 | 2) {
                mask |= (1 << 0) | (1 << 1) | (1 << 2);
            } else if cf == 1 {
                mask |= 1 << 0;
            }
            cf != 3
        } else {
            let tfp = (cptr & (1 << 10)) != 0;
            if tfp {
                mask |= (1 << 0) | (1 << 1) | (1 << 2);
            }
            tfp
        };
        let active = fpen != 3 || cptr_traps;
        self.a64_fp_trap_active = active;
        self.a64_fp_trap_mask.store(mask, Ordering::Release);
        self.a64_fp_ctl_dirty.store(false, Ordering::Release);
        if self.auto_sync_paging {
            self.sync_a64_hcr_priv_guard();
        }
        self.sync_a64_fp_jit_intercept();
    }

    /// Return `Some(target_el)` if the current EL is trapped on FP/SIMD by `CPACR_EL1`/`CPTR_EL2`.
    pub(crate) fn a64_fp_trap_target_el(&self) -> Option<ExceptionLevel> {
        if !self.a64_fp_trap_active || !self.auto_sync_paging {
            return None;
        }
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1) {
            let fpen = (self.read_cached_reg(self.irq_regs.cpacr_el1) >> 20) & 3;
            let trapped_el1 =
                matches!(fpen, 0 | 2) || (fpen == 1 && from_el == ExceptionLevel::El0);
            if trapped_el1 && self.read_cached_reg(self.irq_regs.vbar_el1) != 0 {
                return Some(ExceptionLevel::El1);
            }
        }
        if matches!(
            from_el,
            ExceptionLevel::El0 | ExceptionLevel::El1 | ExceptionLevel::El2
        ) {
            let cptr = self.read_cached_reg(self.irq_regs.cptr_el2);
            let e2h = (self.read_cached_reg(self.irq_regs.hcr_el2) & (1 << 34)) != 0;
            let trapped_el2 = if e2h {
                let fpen = (cptr >> 20) & 3;
                matches!(fpen, 0 | 2) || (fpen == 1 && from_el == ExceptionLevel::El0)
            } else {
                (cptr & (1 << 10)) != 0
            };
            if trapped_el2 && self.read_cached_reg(self.irq_regs.vbar_el2) != 0 {
                return Some(ExceptionLevel::El2);
            }
        }
        None
    }

    /// If the next A64 instruction is FP/SIMD and trapped by `CPACR_EL1`/`CPTR_EL2`, deliver
    /// `EC = 0x07` (`ISS = 0x01e0_0000`) and return `true`.
    pub(crate) fn try_trap_a64_fp_before_step(&mut self) -> bool {
        let Some(target_el) = self.a64_fp_trap_target_el() else {
            return false;
        };
        let pc = self.emu.pc();
        let mut raw = [0u8; 4];
        let Ok(n) = self.emu.mmu_mut().fetch_bytes_mut(pc, &mut raw, true) else {
            return false;
        };
        if n < 4 {
            return false;
        }
        let word = u32::from_le_bytes(raw);
        if !is_a64_fp_or_simd_word(word) {
            return false;
        }
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        self.try_deliver_a64_sync_to(from_el, target_el, 0x07, 0x01e0_0000, pc.offset, None)
    }

    /// Deliver an AArch64 Data or Instruction Abort to `EL1` or `EL2` when `auto_sync_paging` is
    /// active. Stage-2 faults from `EL0`/`EL1` (and `EL0` aborts when `HCR_EL2.TGE == 1`) route to
    /// `EL2`, populating `HPFAR_EL2`, `ESR_EL2.S1PTW`, and `ESR_EL2.ISV` for Stage-2 faults.
    pub(crate) fn try_deliver_a64_abort(
        &mut self,
        fault_addr: Address,
        kind: MemFaultKind,
    ) -> bool {
        if !self.auto_sync_paging
            || self.emu.isa_info().arch != ArchId::Aarch64
            || fault_addr.space != self.default_space()
        {
            return false;
        }
        // Consume the recorded VMSA fault BEFORE inspecting or fetching `pc`, because an
        // instruction fetch through `Aarch64VaTranslator` clears/overwrites the stored record.
        let recorded = match self.translator {
            Some(ChipTranslator::Aarch64(ref tr)) => tr.ctx.take_last_a64_fault(),
            _ => None,
        };
        let pc = self.emu.pc().offset;
        let space = self.default_space();
        let (is_exec, raw_is_write) = match recorded.and_then(|r| r.access) {
            Some(VaAccess::Exec) => (true, false),
            Some(VaAccess::Write) => (false, true),
            Some(VaAccess::Read) => (false, false),
            None => {
                let mem_op = self.inspect_faulting_mem_insn(
                    Address::new(space, pc),
                    space,
                    fault_addr.offset,
                );
                let exec = matches!(kind, MemFaultKind::NoExec)
                    || (!matches!(kind, MemFaultKind::NoRead | MemFaultKind::NoWrite)
                        && mem_op.is_none());
                let wr = !exec
                    && (matches!(kind, MemFaultKind::NoWrite) || mem_op.is_some_and(|(w, _, _)| w));
                (exec, wr)
            }
        };
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        let is_stage2 = recorded.is_some_and(|r| r.stage2)
            && matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1);
        let hcr_tge = (self.read_cached_reg(self.irq_regs.hcr_el2) & HCR_EL2_TGE) != 0;
        let target_el = match from_el {
            ExceptionLevel::El0 if is_stage2 || hcr_tge => ExceptionLevel::El2,
            ExceptionLevel::El1 if is_stage2 => ExceptionLevel::El2,
            ExceptionLevel::El0 | ExceptionLevel::El1 => ExceptionLevel::El1,
            ExceptionLevel::El2 => ExceptionLevel::El2,
            ExceptionLevel::El3 => return false,
        };
        let from_lower = from_el.as_u8() < target_el.as_u8();
        let ec = match (from_lower, is_exec) {
            (true, true) => EC_IABT_LOWER,
            (false, true) => EC_IABT_CURR,
            (true, false) => EC_DABT_LOWER,
            (false, false) => EC_DABT_CURR,
        };
        let fsc = recorded.map(|r| u32::from(r.fsc)).unwrap_or(
            if matches!(kind, MemFaultKind::Unmapped) {
                let paging_on = self
                    .translator
                    .as_ref()
                    .is_some_and(ChipTranslator::is_enabled);
                if is_exec && paging_on {
                    // Translation succeeded without recording a VMSA fault; an unmapped physical
                    // target on instruction fetch reports Synchronous External Abort (FSC = 0x10).
                    ESR_FSC_SYNC_EXT_ABORT
                } else {
                    ESR_FSC_TRANSLATION_L3
                }
            } else {
                ESR_FSC_PERMISSION_L3
            },
        );
        let s1ptw = is_stage2 && recorded.is_some_and(|r| r.s1ptw);
        // Stage-1 descriptor reads never perform hardware AF/DBM writes here, so WnR = 0 on S1PTW.
        let is_write = !is_exec && !s1ptw && raw_is_write;
        let mut iss = fsc;
        if is_write {
            iss |= ESR_ISS_WNR;
        }
        if s1ptw {
            iss |= ESR_ISS_S1PTW;
        } else if is_stage2 && !is_exec && a64_fsc_allows_isv(fsc) && (pc & 3) == 0 {
            let mut raw = [0u8; 4];
            if let Ok(n) =
                self.emu
                    .mmu_mut()
                    .fetch_bytes_mut(Address::new(space, pc), &mut raw, true)
                && n == 4
                && let Some(syn) = decode_a64_dabt_isv(u32::from_le_bytes(raw))
                && syn.is_write == is_write
            {
                iss |= syn.to_iss_bits();
            }
        }
        if let Some(ChipTranslator::Aarch64(ref tr)) = self.translator {
            tr.ctx.clear_last_a64_fault();
        }
        let delivered =
            self.try_deliver_a64_sync_to(from_el, target_el, ec, iss, pc, Some(fault_addr.offset));
        if delivered
            && is_stage2
            && let Some(fipa) = recorded.and_then(|r| r.fipa)
        {
            self.write_a64_hpfar_el2(encode_hpfar_el2(fipa));
        }
        delivered
    }

    /// Authenticate `ELR_ELx` against the current EL's `SP_ELx` for `ERETAA` / `ERETAB` when
    /// `SCTLR_ELx.{EnIA, EnIB}` is enabled (ARMv8.3-A `FEAT_PAuth`).
    pub(crate) fn authenticate_a64_eret_elr(&mut self, auth: A64EretAuth) {
        if auth == A64EretAuth::None || self.emu.isa_info().arch != ArchId::Aarch64 {
            return;
        }
        let cur_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        let (elr_name, sctlr_name, bank) = match cur_el {
            ExceptionLevel::El1 => ("elr_el1", "sctlr_el1", 1u8),
            ExceptionLevel::El2 => ("elr_el2", "sctlr_el2", 2u8),
            ExceptionLevel::El3 => ("elr_el3", "sctlr_el3", 3u8),
            ExceptionLevel::El0 => return,
        };
        let sctlr = self.read_reg_u64_opt(sctlr_name);
        let enabled = match auth {
            A64EretAuth::KeyA => (sctlr & SCTLR_ENIA_BIT) != 0,
            A64EretAuth::KeyB => (sctlr & SCTLR_ENIB_BIT) != 0,
            A64EretAuth::None => false,
        };
        if !enabled {
            return;
        }
        let elr = self.read_reg_u64_opt(elr_name);
        let spsel = self.read_reg_u64_opt("spsel") & 1;
        let modifier = if spsel == 1 {
            self.read_reg_u64_opt("sp")
        } else {
            self.load_a64_banked_sp(bank)
                .unwrap_or_else(|| self.read_reg_u64_opt("sp"))
        };
        let pac = self.emu.cpu().pac;
        let authed = match auth {
            A64EretAuth::KeyA => autia(elr, modifier, &pac),
            A64EretAuth::KeyB => autib(elr, modifier, &pac),
            A64EretAuth::None => elr,
        };
        self.set_a64_reg_opt(elr_name, authed);
    }

    /// Execute an AArch64 EL1 unprivileged `LDTR*`/`STTR*` instruction under `PSTATE.PAN == 1`
    /// (`PSTATE.UAO == 0`) using EL0 translation permissions (ARMv8.1-A D8.4.4).
    ///
    /// Returns `true` when the instruction completed cleanly; returns `false` (preserving the
    /// genuine EL0 or PAN fault record) for all other instructions or EL0 permission failures.
    pub(crate) fn try_exec_a64_unpriv_ldst_under_pan(&mut self, kind: MemFaultKind) -> bool {
        if !self.auto_sync_paging
            || self.emu.isa_info().arch != ArchId::Aarch64
            || !matches!(
                kind,
                MemFaultKind::PermissionDenied | MemFaultKind::NoRead | MemFaultKind::NoWrite
            )
        {
            return false;
        }
        let cur_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if cur_el != ExceptionLevel::El1
            || (self.read_reg_u64_opt("pan") & 1) == 0
            || (self.read_reg_u64_opt("uao") & 1) != 0
        {
            return false;
        }
        let saved_fault = match self.translator {
            Some(ChipTranslator::Aarch64(ref tr)) => tr.ctx.peek_last_a64_fault(),
            _ => None,
        };
        let pc = self.emu.pc();
        let space = self.default_space();
        let mut raw_insn = [0u8; 4];
        let fetched = self.emu.mmu_mut().fetch_bytes_mut(pc, &mut raw_insn, true);
        let op = match fetched {
            Ok(4) => decode_a64_unpriv_ldst(u32::from_le_bytes(raw_insn)),
            _ => None,
        };
        let Some(op) = op else {
            if let (Some(ChipTranslator::Aarch64(tr)), Some(f)) = (&self.translator, saved_fault) {
                tr.ctx.set_last_a64_fault(f);
            }
            return false;
        };
        let base = if op.rn == 31 {
            self.read_reg_u64_opt("sp")
        } else {
            self.read_reg_u64_opt(A64_XREGS[usize::from(op.rn)])
        };
        let va = base.wrapping_add(op.imm9 as u64);
        let mut data = [0u8; 8];
        if op.is_store && op.rt < 31 {
            data = self
                .read_reg_u64_opt(A64_XREGS[usize::from(op.rt)])
                .to_le_bytes();
        }
        let prev_override = self.priv_level_override;
        self.priv_level_override = Some(0);
        self.sync_mmu_mode();
        let io_res = if op.is_store {
            self.emu
                .mmu_mut()
                .write_bytes(Address::new(space, va), &data[..op.bytes])
        } else {
            self.emu
                .mmu_mut()
                .read_bytes(Address::new(space, va), &mut data[..op.bytes])
        };
        self.priv_level_override = prev_override;
        self.sync_mmu_mode();
        if io_res.is_err() {
            return false;
        }
        if !op.is_store && op.rt < 31 {
            let mut val = u64::from_le_bytes(data);
            if op.sign_ext {
                let shift = 64 - (op.bytes * 8);
                let signed = ((val << shift) as i64) >> shift;
                val = if op.sign_ext_to_32 {
                    u64::from(signed as u32)
                } else {
                    signed as u64
                };
            }
            self.set_a64_reg_opt(A64_XREGS[usize::from(op.rt)], val);
        }
        if let Some(ChipTranslator::Aarch64(ref tr)) = self.translator {
            tr.ctx.clear_last_a64_fault();
        }
        self.emu
            .set_pc(Address::new(space, pc.offset.wrapping_add(4)));
        self.emu.cpu_mut().icount = self.emu.icount().saturating_add(1);
        true
    }

    /// Finish an AArch64 `ERET` by restoring `PSTATE` (`NZCV`/`DAIF`/`SPSEL`) and swapping `SP`
    /// when crossing exception levels (e.g. `EL1h -> EL0t` into `/init` or `EL2h -> EL1h`).
    pub(crate) fn finish_a64_eret(&mut self, from_el: ExceptionLevel, frame: ExceptionFrame) {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Aarch64 {
            self.sync_aarch64_currentel_pub();
            self.sync_mmu_mode();
            return;
        }
        self.swap_a64_sp_on_el_change(from_el, frame.el, frame.spsr & 1);
        self.unpack_a64_pstate(frame.spsr);
        self.priv_level_override = None;
        self.sync_aarch64_currentel_pub();
        self.sync_mmu_mode();
        let _changed = self.sync_guest_paging_regs();
        self.try_deliver_a64_irq();
    }
}

mod irq;
pub use irq::A64GenericTimerPending;

#[cfg(test)]
mod tests;
