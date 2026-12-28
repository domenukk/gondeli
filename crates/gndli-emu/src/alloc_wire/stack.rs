//! Guarded stack-frame redzones (`G29`) for [`super::AllocHookRouter`].
//!
//! Note: Gondeli has no compiler-inserted stack padding, so callers must place explicit
//! [`StackRedzoneTracker::push_frame`] / [`StackRedzoneTracker::pop_frame`] calls around frames
//! they want guarded. The config-level `AllocWireConfig::stack_redzone` knob is therefore
//! rejected (fail-closed) when non-zero instead of being silently ignored.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId};
use serde::{Deserialize, Serialize};

use crate::alloc_dropin::POISON_REDZONE;
use crate::error::{EmuExit, MemAccessFault, SanitizerKind};
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};

/// Guarded stack-frame redzone interval tracked by [`StackRedzoneTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StackFrameGuard {
    frame_base: u64,
    frame_size: u64,
    lead_start: u64,
    lead_end: u64,
    trail_start: u64,
    trail_end: u64,
}

/// Tracks leading and trailing `PagePerm::empty()` stack redzones around active guest frames.
///
/// Frames are only guarded when a caller explicitly invokes [`Self::push_frame`]; nothing in
/// the interpreter pushes frames automatically.
#[derive(Clone, Debug, Default)]
pub struct StackRedzoneTracker {
    space: AddressSpaceId,
    frames: Vec<StackFrameGuard>,
    redzones: BTreeMap<u64, u64>,
}

impl StackRedzoneTracker {
    /// Create a tracker scoped to `space`.
    #[must_use]
    pub const fn new(space: AddressSpaceId) -> Self {
        Self {
            space,
            frames: Vec::new(),
            redzones: BTreeMap::new(),
        }
    }

    /// Return the number of currently active guarded stack frames.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    /// Protect `pad` bytes immediately below `frame_base` and immediately above
    /// `frame_base + frame_size` with `PagePerm::empty()` and [`POISON_REDZONE`].
    pub fn push_frame(
        &mut self,
        mmu: &mut SoftMmu,
        frame_base: u64,
        frame_size: u64,
        pad: u64,
    ) -> Result<(), EmuExit> {
        if pad == 0 {
            return Ok(());
        }
        let pad = pad.min(PAGE_SIZE as u64);
        let lead_start = frame_base.saturating_sub(pad);
        let lead_end = frame_base;
        let trail_start = frame_base
            .checked_add(frame_size)
            .ok_or_else(|| EmuExit::HostTrap("stack redzone overflow".into()))?;
        let trail_end = trail_start
            .checked_add(pad)
            .ok_or_else(|| EmuExit::HostTrap("stack redzone overflow".into()))?;
        let poison = vec![POISON_REDZONE; pad.min(PAGE_SIZE as u64) as usize];
        for (s, e) in [(lead_start, lead_end), (trail_start, trail_end)] {
            let len = e.saturating_sub(s);
            if len == 0 {
                continue;
            }
            let addr = Address::new(self.space, s);
            mmu.write_bytes_raw(
                addr,
                &poison[..len.min(poison.len() as u64) as usize],
                false,
            )
            .map_err(MemAccessFault::into_emu_exit)?;
            mmu.protect_range(addr, len, PagePerm::empty())
                .map_err(MemAccessFault::into_emu_exit)?;
            self.redzones.insert(s, e);
        }
        self.frames.push(StackFrameGuard {
            frame_base,
            frame_size,
            lead_start,
            lead_end,
            trail_start,
            trail_end,
        });
        Ok(())
    }

    /// Pop the most recent guarded stack frame and restore `READ | WRITE` permissions on its redzones.
    pub fn pop_frame(&mut self, mmu: &mut SoftMmu) -> Result<bool, EmuExit> {
        let Some(g) = self.frames.pop() else {
            return Ok(false);
        };
        let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
        for (s, e) in [(g.lead_start, g.lead_end), (g.trail_start, g.trail_end)] {
            let len = e.saturating_sub(s);
            if len > 0 {
                let _rem = self.redzones.remove(&s);
                mmu.protect_range(Address::new(self.space, s), len, rw)
                    .map_err(MemAccessFault::into_emu_exit)?;
            }
        }
        Ok(true)
    }

    /// Classify a memory fault at `addr` if it falls inside an active stack redzone.
    #[must_use]
    pub fn classify_fault(&self, addr: Address) -> Option<(SanitizerKind, String)> {
        if addr.space != self.space {
            return None;
        }
        let off = addr.offset;
        if let Some((&s, &e)) = self.redzones.range(..=off).next_back()
            && off >= s
            && off < e
        {
            return Some((
                SanitizerKind::AsanOutOfBounds,
                format!("stack-buffer-overflow in redzone [{s:#x}, {e:#x}) at {off:#x}"),
            ));
        }
        None
    }

    /// Return the base and size of the top guarded frame, if any.
    #[must_use]
    pub fn top_frame(&self) -> Option<(u64, u64)> {
        self.frames.last().map(|g| (g.frame_base, g.frame_size))
    }
}
