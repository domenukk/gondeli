//! Stack-first byte-offset set avoiding `hashbrown` allocations during pre-JIT DSE.

use gndli_core::{FastSet, new_fast_set};

use crate::pcode_opt::{OptDest, OptOperand};

/// Covers `[0, 512)` (x86/ARM regs and packed `unique` scratch) plus one lazily-anchored
/// 256-byte window (e.g. RISC-V or AArch64 GPR bank) inline on the stack, spilling to a boxed
/// [`FastSet`] only for out-of-window offsets.
#[derive(Default)]
pub(crate) struct InlineByteSet {
    low: [u64; 8],
    has_low: bool,
    hi_base: u32,
    hi: [u64; 4],
    has_hi: bool,
    overflow: Option<Box<FastSet<u32>>>,
}

impl InlineByteSet {
    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.has_low {
            self.low = [0; 8];
            self.has_low = false;
        }
        if self.has_hi {
            self.hi = [0; 4];
            self.has_hi = false;
        }
        if let Some(ov) = &mut self.overflow {
            ov.clear();
        }
    }

    #[inline]
    pub(crate) fn reset_from(&mut self, base: &FastSet<u32>) {
        self.clear();
        if !base.is_empty() {
            for &b in base {
                self.insert(b);
            }
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, byte: u32) {
        if byte < 512 {
            self.low[(byte >> 6) as usize] |= 1u64 << (byte & 63);
            self.has_low = true;
            return;
        }
        if !self.has_hi {
            self.hi_base = byte & !63;
            self.has_hi = true;
        }
        if let Some(delta) = byte.checked_sub(self.hi_base)
            && delta < 256
        {
            self.hi[(delta >> 6) as usize] |= 1u64 << (delta & 63);
            return;
        }
        self.overflow
            .get_or_insert_with(|| Box::new(new_fast_set()))
            .insert(byte);
    }

    #[inline]
    pub(crate) fn remove(&mut self, byte: u32) {
        if byte < 512 {
            if self.has_low {
                self.low[(byte >> 6) as usize] &= !(1u64 << (byte & 63));
            }
            return;
        }
        if self.has_hi
            && let Some(delta) = byte.checked_sub(self.hi_base)
            && delta < 256
        {
            self.hi[(delta >> 6) as usize] &= !(1u64 << (delta & 63));
            return;
        }
        if let Some(ov) = &mut self.overflow {
            let _rem = ov.remove(&byte);
        }
    }

    #[inline]
    pub(crate) fn contains(&self, byte: u32) -> bool {
        if byte < 512 {
            return self.has_low && ((self.low[(byte >> 6) as usize] >> (byte & 63)) & 1) != 0;
        }
        if self.has_hi
            && let Some(delta) = byte.checked_sub(self.hi_base)
            && delta < 256
        {
            return ((self.hi[(delta >> 6) as usize] >> (delta & 63)) & 1) != 0;
        }
        self.overflow.as_ref().is_some_and(|ov| ov.contains(&byte))
    }
}

#[inline]
pub(crate) fn is_dest_dead_inline(
    dst: OptDest,
    dead_regs: &InlineByteSet,
    live_unique: &InlineByteSet,
) -> bool {
    match dst {
        OptDest::Reg { offset, size } => (0..u32::from(size)).all(|b| {
            offset
                .checked_add(b)
                .is_some_and(|byte| dead_regs.contains(byte))
        }),
        OptDest::Unique { offset, size } => (0..u32::from(size)).all(|b| {
            offset
                .checked_add(b)
                .is_some_and(|byte| !live_unique.contains(byte))
        }),
    }
}

#[inline]
pub(crate) fn mark_dest_killed_inline(
    dst: OptDest,
    dead_regs: &mut InlineByteSet,
    live_unique: &mut InlineByteSet,
) {
    match dst {
        OptDest::Reg { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    dead_regs.insert(byte);
                }
            }
        }
        OptDest::Unique { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    live_unique.remove(byte);
                }
            }
        }
    }
}

#[inline]
pub(crate) fn mark_operand_live_inline(
    op: OptOperand,
    dead_regs: &mut InlineByteSet,
    live_unique: &mut InlineByteSet,
) {
    match op {
        OptOperand::Reg { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    dead_regs.remove(byte);
                }
            }
        }
        OptOperand::Unique { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    live_unique.insert(byte);
                }
            }
        }
        OptOperand::Const { .. } => {}
    }
}
