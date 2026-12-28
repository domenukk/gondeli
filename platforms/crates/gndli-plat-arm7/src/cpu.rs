// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room ARM7TDMI (ARMv4T) CPU core state, banking, ALU helpers, and stepping.

use gndli_plat_sdk::PlatformError;

use crate::arm;
use crate::bus::BusArm7;
use crate::thumb;

/// CPSR / SPSR flag bitmasks and processor operating mode encodings.
pub mod cpsr {
    /// Negative / less-than condition flag (bit 31).
    pub const N: u32 = 1 << 31;
    /// Zero condition flag (bit 30).
    pub const Z: u32 = 1 << 30;
    /// Carry / borrow / extend condition flag (bit 29).
    pub const C: u32 = 1 << 29;
    /// Signed overflow condition flag (bit 28).
    pub const V: u32 = 1 << 28;
    /// IRQ disable bit (bit 7).
    pub const I: u32 = 1 << 7;
    /// FIQ disable bit (bit 6).
    pub const F: u32 = 1 << 6;
    /// Thumb execution state bit (bit 5).
    pub const T: u32 = 1 << 5;
    /// Mask of the 4 condition flags (`N | Z | C | V`).
    pub const FLAG_MASK: u32 = N | Z | C | V;
    /// Mask of the 5-bit processor mode field (`bits[4:0]`).
    pub const MODE_MASK: u32 = 0x1F;
    /// Mask of all control bits (`I | F | T | MODE_MASK`).
    pub const CTRL_MASK: u32 = 0xFF;
    /// User mode (unprivileged).
    pub const MODE_USR: u32 = 0x10;
    /// Fast Interrupt Request mode.
    pub const MODE_FIQ: u32 = 0x11;
    /// Interrupt Request mode.
    pub const MODE_IRQ: u32 = 0x12;
    /// Supervisor mode (`SWI` / reset).
    pub const MODE_SVC: u32 = 0x13;
    /// Abort mode.
    pub const MODE_ABT: u32 = 0x17;
    /// Undefined instruction mode.
    pub const MODE_UND: u32 = 0x1B;
    /// System mode (privileged, shares `USR` register bank).
    pub const MODE_SYS: u32 = 0x1F;
}

/// Register bank indices for `SP` and `LR`.
pub(crate) const BANK_USR: usize = 0;
pub(crate) const BANK_FIQ: usize = 1;
pub(crate) const BANK_IRQ: usize = 2;
pub(crate) const BANK_SVC: usize = 3;
pub(crate) const BANK_ABT: usize = 4;
pub(crate) const BANK_UND: usize = 5;

/// Output of a barrel-shifter evaluation (value plus carry-out).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShiftResult {
    pub value: u32,
    pub carry: bool,
}

/// Output of an arithmetic addition/subtraction with carry and overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AluResult {
    pub value: u32,
    pub carry: bool,
    pub overflow: bool,
}

/// Options for block data transfer (`LDM`/`STM`, Thumb `PUSH`/`POP`/`LDMIA`/`STMIA`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LdmStmArgs {
    pub base_reg: usize,
    pub reg_list: u16,
    pub pre_index: bool,
    pub add_offset: bool,
    pub psr_or_user: bool,
    pub writeback: bool,
    pub is_load: bool,
    pub instr_pc: u32,
}

/// Clean-room ARM7TDMI (ARMv4T) processor core.
///
/// Between calls to [`Self::step`], `r[15]` always stores the architectural
/// address of the **next** instruction to execute (4-byte aligned in ARM state,
/// 2-byte aligned in Thumb state). During execution, reads of `R15` observe the
/// canonical ARM7TDMI pipeline offset (`instr_pc + 8` in ARM, `instr_pc + 4` in
/// Thumb) without double-counting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arm7 {
    /// Active general-purpose registers `R0..=R15` (`R13=SP`, `R14=LR`, `R15=PC`).
    pub r: [u32; 16],
    /// Current Program Status Register.
    pub cpsr: u32,
    r_usr_8_12: [u32; 5],
    r_fiq_8_12: [u32; 5],
    r_sp: [u32; 6],
    r_lr: [u32; 6],
    spsr: [u32; 5],
    /// Whether the CPU is currently halted waiting for an interrupt.
    pub halted: bool,
    /// Cumulative cycle counter incremented by [`Self::step`].
    pub cycles: u64,
}

impl Default for Arm7 {
    fn default() -> Self {
        Self::new()
    }
}

impl Arm7 {
    /// Serialized byte length produced by [`Self::encode_state`].
    pub const STATE_LEN: usize = 16 * 4 + 4 + 5 * 4 + 5 * 4 + 6 * 4 + 6 * 4 + 5 * 4 + 1 + 8;

    /// Creates a new ARM7TDMI core initialized in reset state.
    #[must_use]
    pub fn new() -> Self {
        let mut cpu = Self {
            r: [0; 16],
            cpsr: cpsr::MODE_SVC | cpsr::I | cpsr::F,
            r_usr_8_12: [0; 5],
            r_fiq_8_12: [0; 5],
            r_sp: [0; 6],
            r_lr: [0; 6],
            spsr: [0; 5],
            halted: false,
            cycles: 0,
        };
        cpu.reset();
        cpu
    }

    /// Resets the core to standard ARM7TDMI power-on state (`SVC`, `I=1, F=1, PC=0`).
    pub fn reset(&mut self) {
        self.r = [0; 16];
        self.r_usr_8_12 = [0; 5];
        self.r_fiq_8_12 = [0; 5];
        self.r_sp = [0; 6];
        self.r_lr = [0; 6];
        self.spsr = [0; 5];
        self.cpsr = cpsr::MODE_SVC | cpsr::I | cpsr::F;
        self.halted = false;
        self.cycles = 0;
    }

    /// Resets the core into post-BIOS GBA direct-boot state.
    pub fn reset_gba_direct_boot(&mut self) {
        self.reset();
        self.r_sp[BANK_USR] = 0x0300_7F00;
        self.r_sp[BANK_IRQ] = 0x0300_7FA0;
        self.r_sp[BANK_SVC] = 0x0300_7FE0;
        self.cpsr = cpsr::MODE_SYS;
        self.r[13] = 0x0300_7F00;
        self.r[15] = 0x0800_0000;
    }

    /// Returns the address of the next instruction to execute.
    #[must_use]
    pub const fn pc(&self) -> u32 {
        self.r[15]
    }

    /// Sets the next instruction address, aligning according to the current `T` bit.
    pub fn set_pc(&mut self, val: u32) {
        self.r[15] = if self.is_thumb() { val & !1 } else { val & !3 };
    }

    /// Returns `true` when executing in 16-bit Thumb state (`CPSR.T == 1`).
    #[must_use]
    pub const fn is_thumb(&self) -> bool {
        (self.cpsr & cpsr::T) != 0
    }

    /// Returns `true` when IRQs are masked (`CPSR.I == 1`).
    #[must_use]
    pub const fn irq_disabled(&self) -> bool {
        (self.cpsr & cpsr::I) != 0
    }

    /// Returns the current 5-bit operating mode field.
    #[must_use]
    pub const fn mode(&self) -> u32 {
        self.cpsr & cpsr::MODE_MASK
    }

    /// Returns the active value of general-purpose register `idx` (`0..=15`).
    #[must_use]
    pub const fn reg(&self, idx: usize) -> u32 {
        self.r[idx & 15]
    }

    /// Writes `val` to general-purpose register `idx` (`0..=15`), aligning `R15`.
    pub fn set_reg(&mut self, idx: usize, val: u32) {
        let reg = idx & 15;
        if reg == 15 {
            self.set_pc(val);
        } else {
            self.r[reg] = val;
        }
    }

    /// Reads the banked `SP` (`R13`) for `mode`.
    #[must_use]
    pub fn banked_sp(&self, mode: u32) -> u32 {
        let bank = mode_to_bank(mode);
        if bank == mode_to_bank(self.mode()) {
            self.r[13]
        } else {
            self.r_sp[bank]
        }
    }

    /// Sets the banked `SP` (`R13`) for `mode`.
    pub fn set_banked_sp(&mut self, mode: u32, val: u32) {
        let bank = mode_to_bank(mode);
        if bank == mode_to_bank(self.mode()) {
            self.r[13] = val;
        } else {
            self.r_sp[bank] = val;
        }
    }

    /// Reads the banked `LR` (`R14`) for `mode`.
    #[must_use]
    pub fn banked_lr(&self, mode: u32) -> u32 {
        let bank = mode_to_bank(mode);
        if bank == mode_to_bank(self.mode()) {
            self.r[14]
        } else {
            self.r_lr[bank]
        }
    }

    /// Sets the banked `LR` (`R14`) for `mode`.
    pub fn set_banked_lr(&mut self, mode: u32, val: u32) {
        let bank = mode_to_bank(mode);
        if bank == mode_to_bank(self.mode()) {
            self.r[14] = val;
        } else {
            self.r_lr[bank] = val;
        }
    }

    /// Reads the current mode's `SPSR` (returns `CPSR` in `USR`/`SYS` modes).
    #[must_use]
    pub fn spsr(&self) -> u32 {
        match mode_to_spsr_idx(self.mode()) {
            Some(idx) => self.spsr[idx],
            None => self.cpsr,
        }
    }

    /// Writes `val` to the current mode's `SPSR` (ignored in `USR`/`SYS` modes).
    pub fn set_spsr(&mut self, val: u32) {
        if let Some(idx) = mode_to_spsr_idx(self.mode()) {
            self.spsr[idx] = val & (cpsr::FLAG_MASK | cpsr::CTRL_MASK);
        }
    }

    /// Replaces `CPSR` with `val`, swapping banked registers when the mode changes.
    ///
    /// If the low 5 bits do not encode a defined ARMv4T mode, the mode field is kept.
    pub fn set_cpsr(&mut self, val: u32) {
        let masked = val & (cpsr::FLAG_MASK | cpsr::CTRL_MASK);
        let new_mode = masked & cpsr::MODE_MASK;
        if is_valid_mode(new_mode) {
            self.switch_mode(new_mode);
            self.cpsr = masked;
        } else {
            self.cpsr = (masked & !cpsr::MODE_MASK) | self.mode();
        }
    }

    /// Restores `CPSR` from the current mode's `SPSR` (used by `S`-bit exception returns).
    pub fn restore_cpsr_from_spsr(&mut self) {
        if let Some(idx) = mode_to_spsr_idx(self.mode()) {
            let saved = self.spsr[idx];
            self.set_cpsr(saved);
        }
    }

    /// Switches to `new_mode`, banking outgoing `R8..R14` and restoring incoming ones.
    pub fn switch_mode(&mut self, new_mode: u32) {
        let old_bank = mode_to_bank(self.mode());
        let new_bank = mode_to_bank(new_mode);
        if old_bank == new_bank {
            return;
        }
        self.r_sp[old_bank] = self.r[13];
        self.r_lr[old_bank] = self.r[14];
        if old_bank == BANK_FIQ {
            self.r_fiq_8_12.copy_from_slice(&self.r[8..13]);
            self.r[8..13].copy_from_slice(&self.r_usr_8_12);
        } else if new_bank == BANK_FIQ {
            self.r_usr_8_12.copy_from_slice(&self.r[8..13]);
            self.r[8..13].copy_from_slice(&self.r_fiq_8_12);
        }
        self.r[13] = self.r_sp[new_bank];
        self.r[14] = self.r_lr[new_bank];
    }

    /// Returns `true` if `cond` (`0..=15`) is satisfied by the current `CPSR` flags.
    #[must_use]
    pub const fn cond_passed(&self, cond: u32) -> bool {
        let n = (self.cpsr & cpsr::N) != 0;
        let z = (self.cpsr & cpsr::Z) != 0;
        let c = (self.cpsr & cpsr::C) != 0;
        let v = (self.cpsr & cpsr::V) != 0;
        match cond & 0xF {
            0x0 => z,
            0x1 => !z,
            0x2 => c,
            0x3 => !c,
            0x4 => n,
            0x5 => !n,
            0x6 => v,
            0x7 => !v,
            0x8 => c && !z,
            0x9 => !c || z,
            0xA => n == v,
            0xB => n != v,
            0xC => !z && (n == v),
            0xD => z || (n != v),
            0xE => true,
            _ => false,
        }
    }

    /// Triggers a hardware IRQ exception if `CPSR.I == 0`.
    ///
    /// Saves `CPSR` into `SPSR_irq`, switches to `IRQ` mode, sets
    /// `LR_irq = next_pc + 4` (matching ARM7TDMI for both ARM and Thumb so
    /// `SUBS pc, lr, #4` returns to `next_pc`), sets `I = 1` and `T = 0`, and
    /// jumps to `0x0000_0018`.
    pub fn trigger_irq(&mut self) -> bool {
        if self.irq_disabled() {
            return false;
        }
        let return_link = self.r[15].wrapping_add(4);
        self.enter_exception(cpsr::MODE_IRQ, return_link, 0x0000_0018);
        self.halted = false;
        true
    }

    /// Enters `SVC` mode for a software interrupt at `0x0000_0008`.
    pub fn enter_swi(&mut self, next_pc: u32) {
        self.enter_exception(cpsr::MODE_SVC, next_pc, 0x0000_0008);
    }

    /// Enters `UND` mode for an undefined instruction at `0x0000_0004`.
    pub(crate) fn enter_undef(&mut self, next_pc: u32) {
        self.enter_exception(cpsr::MODE_UND, next_pc, 0x0000_0004);
    }

    fn enter_exception(&mut self, mode: u32, link_addr: u32, vector: u32) {
        let old_cpsr = self.cpsr;
        self.switch_mode(mode);
        self.cpsr = (old_cpsr & !cpsr::MODE_MASK & !cpsr::T) | mode | cpsr::I;
        self.set_spsr(old_cpsr);
        self.r[14] = link_addr;
        self.r[15] = vector;
    }

    /// Executes a single ARM32 or Thumb16 instruction (or 1 idle cycle if halted).
    pub fn step(&mut self, bus: &mut impl BusArm7) -> u32 {
        if self.halted {
            self.cycles = self.cycles.wrapping_add(1);
            return 1;
        }
        let used = if self.is_thumb() {
            let instr_pc = self.r[15] & !1;
            let op = bus.read16(instr_pc);
            self.r[15] = instr_pc.wrapping_add(2);
            thumb::exec_thumb(self, bus, op, instr_pc)
        } else {
            let instr_pc = self.r[15] & !3;
            let op = bus.read32(instr_pc);
            self.r[15] = instr_pc.wrapping_add(4);
            let cond = op >> 28;
            if self.cond_passed(cond) {
                arm::exec_arm(self, bus, op, instr_pc)
            } else {
                1
            }
        };
        self.cycles = self.cycles.wrapping_add(u64::from(used));
        used
    }

    /// Serializes the complete CPU state into a fixed-size deterministic byte array.
    #[must_use]
    pub fn encode_state(&self) -> [u8; Self::STATE_LEN] {
        let mut out = [0u8; Self::STATE_LEN];
        let mut pos = 0usize;
        for &val in &self.r {
            put_u32(&mut out, &mut pos, val);
        }
        put_u32(&mut out, &mut pos, self.cpsr);
        for &val in &self.r_usr_8_12 {
            put_u32(&mut out, &mut pos, val);
        }
        for &val in &self.r_fiq_8_12 {
            put_u32(&mut out, &mut pos, val);
        }
        for &val in &self.r_sp {
            put_u32(&mut out, &mut pos, val);
        }
        for &val in &self.r_lr {
            put_u32(&mut out, &mut pos, val);
        }
        for &val in &self.spsr {
            put_u32(&mut out, &mut pos, val);
        }
        out[pos] = u8::from(self.halted);
        pos += 1;
        out[pos..pos + 8].copy_from_slice(&self.cycles.to_le_bytes());
        out
    }

    /// Restores CPU state from a slice previously produced by [`Self::encode_state`].
    pub fn decode_state(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        if data.len() != Self::STATE_LEN {
            return Err(PlatformError::InvalidSnapshot("invalid ARM7 state length"));
        }
        let mut pos = 0usize;
        let mut r = [0u32; 16];
        for slot in &mut r {
            *slot = get_u32(data, &mut pos);
        }
        let cpsr_val = get_u32(data, &mut pos);
        if !is_valid_mode(cpsr_val & cpsr::MODE_MASK) {
            return Err(PlatformError::InvalidSnapshot("invalid ARM7 CPSR mode"));
        }
        let mut r_usr_8_12 = [0u32; 5];
        for slot in &mut r_usr_8_12 {
            *slot = get_u32(data, &mut pos);
        }
        let mut r_fiq_8_12 = [0u32; 5];
        for slot in &mut r_fiq_8_12 {
            *slot = get_u32(data, &mut pos);
        }
        let mut r_sp = [0u32; 6];
        for slot in &mut r_sp {
            *slot = get_u32(data, &mut pos);
        }
        let mut r_lr = [0u32; 6];
        for slot in &mut r_lr {
            *slot = get_u32(data, &mut pos);
        }
        let mut spsr = [0u32; 5];
        for slot in &mut spsr {
            *slot = get_u32(data, &mut pos);
        }
        let halted = match data[pos] {
            0 => false,
            1 => true,
            _ => return Err(PlatformError::InvalidSnapshot("invalid ARM7 halted flag")),
        };
        pos += 1;
        let cycles = u64::from_le_bytes([
            data[pos],
            data[pos + 1],
            data[pos + 2],
            data[pos + 3],
            data[pos + 4],
            data[pos + 5],
            data[pos + 6],
            data[pos + 7],
        ]);
        self.r = r;
        self.cpsr = cpsr_val & (cpsr::FLAG_MASK | cpsr::CTRL_MASK);
        self.r_usr_8_12 = r_usr_8_12;
        self.r_fiq_8_12 = r_fiq_8_12;
        self.r_sp = r_sp;
        self.r_lr = r_lr;
        self.spsr = spsr;
        self.halted = halted;
        self.cycles = cycles;
        Ok(())
    }

    pub(crate) fn carry_flag(&self) -> bool {
        (self.cpsr & cpsr::C) != 0
    }

    pub(crate) fn set_nz(&mut self, value: u32) {
        self.cpsr &= !(cpsr::N | cpsr::Z);
        if (value & 0x8000_0000) != 0 {
            self.cpsr |= cpsr::N;
        }
        if value == 0 {
            self.cpsr |= cpsr::Z;
        }
    }

    pub(crate) fn set_nzc(&mut self, value: u32, carry: bool) {
        self.set_nz(value);
        if carry {
            self.cpsr |= cpsr::C;
        } else {
            self.cpsr &= !cpsr::C;
        }
    }

    pub(crate) fn set_nzcv(&mut self, res: AluResult) {
        self.set_nzc(res.value, res.carry);
        if res.overflow {
            self.cpsr |= cpsr::V;
        } else {
            self.cpsr &= !cpsr::V;
        }
    }

    pub(crate) fn read_arm_reg(&self, idx: usize, instr_pc: u32) -> u32 {
        if idx == 15 {
            instr_pc.wrapping_add(8)
        } else {
            self.r[idx]
        }
    }

    pub(crate) fn read_arm_reg_shift(&self, idx: usize, instr_pc: u32, reg_shift: bool) -> u32 {
        if idx == 15 {
            instr_pc.wrapping_add(if reg_shift { 12 } else { 8 })
        } else {
            self.r[idx]
        }
    }

    pub(crate) fn read_thumb_reg(&self, idx: usize, instr_pc: u32) -> u32 {
        if idx == 15 {
            instr_pc.wrapping_add(4)
        } else {
            self.r[idx]
        }
    }

    pub(crate) fn read_user_reg(&self, idx: usize, instr_pc: u32) -> u32 {
        if idx == 15 {
            return instr_pc.wrapping_add(12);
        }
        let bank = mode_to_bank(self.mode());
        if bank == BANK_USR {
            self.r[idx]
        } else if bank == BANK_FIQ && (8..=12).contains(&idx) {
            self.r_usr_8_12[idx - 8]
        } else if idx == 13 {
            self.r_sp[BANK_USR]
        } else if idx == 14 {
            self.r_lr[BANK_USR]
        } else {
            self.r[idx]
        }
    }

    pub(crate) fn write_user_reg(&mut self, idx: usize, val: u32) {
        if idx == 15 {
            self.set_pc(val);
            return;
        }
        let bank = mode_to_bank(self.mode());
        if bank == BANK_USR {
            self.r[idx] = val;
        } else if bank == BANK_FIQ && (8..=12).contains(&idx) {
            self.r_usr_8_12[idx - 8] = val;
        } else if idx == 13 {
            self.r_sp[BANK_USR] = val;
        } else if idx == 14 {
            self.r_lr[BANK_USR] = val;
        } else {
            self.r[idx] = val;
        }
    }

    pub(crate) fn branch_exchange(&mut self, target: u32) {
        if (target & 1) != 0 {
            self.cpsr |= cpsr::T;
            self.r[15] = target & !1;
        } else {
            self.cpsr &= !cpsr::T;
            self.r[15] = target & !3;
        }
    }

    pub(crate) fn ldr32(bus: &mut impl BusArm7, addr: u32) -> u32 {
        let word = bus.read32(addr & !3);
        let rot = (addr & 3) * 8;
        word.rotate_right(rot)
    }

    pub(crate) fn ldr16_unsigned(bus: &mut impl BusArm7, addr: u32) -> u32 {
        let half = u32::from(bus.read16(addr & !1));
        if (addr & 1) != 0 {
            half.rotate_right(8)
        } else {
            half
        }
    }

    pub(crate) fn ldr16_signed(bus: &mut impl BusArm7, addr: u32) -> u32 {
        if (addr & 1) != 0 {
            bus.read8(addr) as i8 as i32 as u32
        } else {
            bus.read16(addr) as i16 as i32 as u32
        }
    }

    pub(crate) fn exec_ldm_stm(&mut self, bus: &mut impl BusArm7, args: LdmStmArgs) -> u32 {
        let base = self.r[args.base_reg];
        if args.reg_list == 0 {
            let new_base = if args.add_offset {
                base.wrapping_add(0x40)
            } else {
                base.wrapping_sub(0x40)
            };
            let addr = if args.add_offset {
                if args.pre_index {
                    base.wrapping_add(4)
                } else {
                    base
                }
            } else if args.pre_index {
                new_base
            } else {
                new_base.wrapping_add(4)
            };
            if args.is_load {
                let loaded = bus.read32(addr & !3);
                self.set_pc(loaded);
            } else {
                let pc_val = args
                    .instr_pc
                    .wrapping_add(if self.is_thumb() { 6 } else { 12 });
                bus.write32(addr & !3, pc_val);
            }
            if args.writeback {
                self.r[args.base_reg] = new_base;
            }
            return 4;
        }

        let count = args.reg_list.count_ones();
        let bytes = count * 4;
        let new_base = if args.add_offset {
            base.wrapping_add(bytes)
        } else {
            base.wrapping_sub(bytes)
        };
        let mut addr = if args.add_offset {
            if args.pre_index {
                base.wrapping_add(4)
            } else {
                base
            }
        } else if args.pre_index {
            new_base
        } else {
            new_base.wrapping_add(4)
        };

        let includes_pc = (args.reg_list & (1 << 15)) != 0;
        let user_bank = args.psr_or_user && (!args.is_load || !includes_pc);
        let first_reg = args.reg_list.trailing_zeros() as usize;
        let mut loaded_pc = 0u32;

        if args.is_load {
            for reg in 0..16usize {
                if (args.reg_list & (1 << reg)) == 0 {
                    continue;
                }
                let val = bus.read32(addr & !3);
                addr = addr.wrapping_add(4);
                if reg == 15 {
                    loaded_pc = val;
                } else if user_bank {
                    self.write_user_reg(reg, val);
                } else {
                    self.r[reg] = val;
                }
            }
            let base_in_list = (args.reg_list & (1 << args.base_reg)) != 0;
            if args.writeback && !base_in_list {
                self.r[args.base_reg] = new_base;
            }
            if includes_pc {
                if args.psr_or_user {
                    self.restore_cpsr_from_spsr();
                }
                self.set_pc(loaded_pc);
            }
            count + if includes_pc { 4 } else { 2 }
        } else {
            for reg in 0..16usize {
                if (args.reg_list & (1 << reg)) == 0 {
                    continue;
                }
                let val = if reg == args.base_reg && args.writeback && reg != first_reg {
                    new_base
                } else if reg == 15 {
                    args.instr_pc
                        .wrapping_add(if self.is_thumb() { 6 } else { 12 })
                } else if user_bank {
                    self.read_user_reg(reg, args.instr_pc)
                } else {
                    self.r[reg]
                };
                bus.write32(addr & !3, val);
                addr = addr.wrapping_add(4);
            }
            if args.writeback {
                self.r[args.base_reg] = new_base;
            }
            count + 1
        }
    }
}

pub(crate) const fn is_valid_mode(mode: u32) -> bool {
    matches!(
        mode,
        cpsr::MODE_USR
            | cpsr::MODE_FIQ
            | cpsr::MODE_IRQ
            | cpsr::MODE_SVC
            | cpsr::MODE_ABT
            | cpsr::MODE_UND
            | cpsr::MODE_SYS
    )
}

pub(crate) const fn mode_to_bank(mode: u32) -> usize {
    match mode & cpsr::MODE_MASK {
        cpsr::MODE_FIQ => BANK_FIQ,
        cpsr::MODE_IRQ => BANK_IRQ,
        cpsr::MODE_SVC => BANK_SVC,
        cpsr::MODE_ABT => BANK_ABT,
        cpsr::MODE_UND => BANK_UND,
        _ => BANK_USR,
    }
}

const fn mode_to_spsr_idx(mode: u32) -> Option<usize> {
    match mode & cpsr::MODE_MASK {
        cpsr::MODE_FIQ => Some(0),
        cpsr::MODE_IRQ => Some(1),
        cpsr::MODE_SVC => Some(2),
        cpsr::MODE_ABT => Some(3),
        cpsr::MODE_UND => Some(4),
        _ => None,
    }
}

pub(crate) const fn shift_imm(val: u32, stype: u32, amount: u32, carry_in: bool) -> ShiftResult {
    match stype & 3 {
        0 => {
            if amount == 0 {
                ShiftResult {
                    value: val,
                    carry: carry_in,
                }
            } else {
                ShiftResult {
                    value: val << amount,
                    carry: ((val >> (32 - amount)) & 1) != 0,
                }
            }
        }
        1 => {
            if amount == 0 {
                ShiftResult {
                    value: 0,
                    carry: (val >> 31) != 0,
                }
            } else {
                ShiftResult {
                    value: val >> amount,
                    carry: ((val >> (amount - 1)) & 1) != 0,
                }
            }
        }
        2 => {
            if amount == 0 {
                let sign = (val >> 31) != 0;
                ShiftResult {
                    value: if sign { u32::MAX } else { 0 },
                    carry: sign,
                }
            } else {
                ShiftResult {
                    value: ((val as i32) >> amount) as u32,
                    carry: ((val >> (amount - 1)) & 1) != 0,
                }
            }
        }
        _ => {
            if amount == 0 {
                let c_out = (val & 1) != 0;
                ShiftResult {
                    value: ((carry_in as u32) << 31) | (val >> 1),
                    carry: c_out,
                }
            } else {
                let rotated = val.rotate_right(amount);
                ShiftResult {
                    value: rotated,
                    carry: (rotated >> 31) != 0,
                }
            }
        }
    }
}

pub(crate) const fn shift_reg(val: u32, stype: u32, amount: u32, carry_in: bool) -> ShiftResult {
    let amt = amount & 0xFF;
    if amt == 0 {
        return ShiftResult {
            value: val,
            carry: carry_in,
        };
    }
    match stype & 3 {
        0 => {
            if amt < 32 {
                ShiftResult {
                    value: val << amt,
                    carry: ((val >> (32 - amt)) & 1) != 0,
                }
            } else if amt == 32 {
                ShiftResult {
                    value: 0,
                    carry: (val & 1) != 0,
                }
            } else {
                ShiftResult {
                    value: 0,
                    carry: false,
                }
            }
        }
        1 => {
            if amt < 32 {
                ShiftResult {
                    value: val >> amt,
                    carry: ((val >> (amt - 1)) & 1) != 0,
                }
            } else if amt == 32 {
                ShiftResult {
                    value: 0,
                    carry: (val >> 31) != 0,
                }
            } else {
                ShiftResult {
                    value: 0,
                    carry: false,
                }
            }
        }
        2 => {
            if amt < 32 {
                ShiftResult {
                    value: ((val as i32) >> amt) as u32,
                    carry: ((val >> (amt - 1)) & 1) != 0,
                }
            } else {
                let sign = (val >> 31) != 0;
                ShiftResult {
                    value: if sign { u32::MAX } else { 0 },
                    carry: sign,
                }
            }
        }
        _ => {
            let m = amt & 31;
            if m == 0 {
                ShiftResult {
                    value: val,
                    carry: (val >> 31) != 0,
                }
            } else {
                let rotated = val.rotate_right(m);
                ShiftResult {
                    value: rotated,
                    carry: (rotated >> 31) != 0,
                }
            }
        }
    }
}

pub(crate) const fn adc_flags(a: u32, b: u32, carry_in: bool) -> AluResult {
    let sum = (a as u64) + (b as u64) + (carry_in as u64);
    let value = sum as u32;
    let carry = sum > 0xFFFF_FFFF;
    let overflow = ((!(a ^ b)) & (a ^ value) & 0x8000_0000) != 0;
    AluResult {
        value,
        carry,
        overflow,
    }
}

pub(crate) const fn add_flags(a: u32, b: u32) -> AluResult {
    adc_flags(a, b, false)
}

pub(crate) const fn sub_flags(a: u32, b: u32) -> AluResult {
    adc_flags(a, !b, true)
}

pub(crate) const fn sbc_flags(a: u32, b: u32, carry_in: bool) -> AluResult {
    adc_flags(a, !b, carry_in)
}

pub(crate) const fn mul_internal_cycles(rs: u32, signed: bool) -> u32 {
    if (rs & 0xFFFF_FF00) == 0 || (signed && (rs & 0xFFFF_FF00) == 0xFFFF_FF00) {
        1
    } else if (rs & 0xFFFF_0000) == 0 || (signed && (rs & 0xFFFF_0000) == 0xFFFF_0000) {
        2
    } else if (rs & 0xFF00_0000) == 0 || (signed && (rs & 0xFF00_0000) == 0xFF00_0000) {
        3
    } else {
        4
    }
}

fn put_u32(out: &mut [u8], pos: &mut usize, val: u32) {
    out[*pos..*pos + 4].copy_from_slice(&val.to_le_bytes());
    *pos += 4;
}

fn get_u32(data: &[u8], pos: &mut usize) -> u32 {
    let val = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    val
}
