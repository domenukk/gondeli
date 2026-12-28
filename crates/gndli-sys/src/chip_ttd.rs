//! Single-chip TTD replay bridge ([`ChipReplayBridge`]) supporting deterministic MMIO replay.
//!
//! Shares a single sequence cursor between [`gndli_emu::NondetSource`] (`RDTSC`/`Random`)
//! and [`Chip`]'s watchpoint-backed MMIO dispatcher so `MmioRead` events are replayed in
//! exact recorded order without reading or mutating live peripherals during `seek`/`bs`/`bc`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{
    EmuError, EmuExit, NondetEvent, NondetPayload, NondetSource, TtdCursor, TtdSession,
};

use crate::chip::Chip;
use crate::chip_ops::{MmioDispatchMode, SYSOP_TRAP_SENTINEL};
use crate::error::SysError;

/// Shared sequence cursor consumed by both [`SharedReplayNondet`] and MMIO watchpoint replay.
#[derive(Clone, Debug)]
pub(crate) struct MmioReplayCursor {
    events: Arc<Vec<NondetEvent>>,
    pos: Arc<Mutex<usize>>,
}

impl MmioReplayCursor {
    pub(crate) fn new(events: Arc<Vec<NondetEvent>>, start_pos: usize) -> Self {
        Self {
            events,
            pos: Arc::new(Mutex::new(start_pos)),
        }
    }

    fn next_event(&self) -> Result<NondetEvent, String> {
        let mut guard = self
            .pos
            .lock()
            .map_err(|_| "TTD replay cursor mutex poisoned".to_string())?;
        let ev = self
            .events
            .get(*guard)
            .cloned()
            .ok_or_else(|| format!("TTD replay exhausted event log at index {}", *guard))?;
        *guard += 1;
        Ok(ev)
    }

    pub(crate) fn next_mmio_read(
        &self,
        space: AddressSpaceId,
        addr: u64,
        buf: &mut [u8],
    ) -> Result<(), String> {
        match self.next_event()?.payload {
            NondetPayload::MmioRead {
                space: s,
                addr: a,
                data,
            } if s == space && a == addr && data.len() == buf.len() => {
                buf.copy_from_slice(&data);
                Ok(())
            }
            other => Err(format!(
                "TTD replay expected MmioRead({space}, {addr:#x}, {}), found {other:?}",
                buf.len()
            )),
        }
    }
}

struct SharedReplayNondet(MmioReplayCursor);

impl NondetSource for SharedReplayNondet {
    fn next_rdtsc(&mut self, _icount: u64) -> Result<u64, String> {
        match self.0.next_event()?.payload {
            NondetPayload::Rdtsc(v) => Ok(v),
            other => Err(format!("TTD replay expected Rdtsc, found {other:?}")),
        }
    }

    fn next_random(&mut self, _icount: u64, buf: &mut [u8]) -> Result<(), String> {
        match self.0.next_event()?.payload {
            NondetPayload::Random(data) if data.len() == buf.len() => {
                buf.copy_from_slice(&data);
                Ok(())
            }
            other => Err(format!(
                "TTD replay expected Random({}), found {other:?}",
                buf.len()
            )),
        }
    }

    fn next_mmio_read(
        &mut self,
        _icount: u64,
        space: AddressSpaceId,
        addr: u64,
        buf: &mut [u8],
    ) -> Result<(), String> {
        self.0.next_mmio_read(space, addr, buf)
    }
}

/// Replay bridge driving a [`Chip`] through a recorded [`TtdSession`] without mutating live
/// MMIO peripherals.
pub struct ChipReplayBridge;

impl ChipReplayBridge {
    /// Seek `chip` forward or backward to `target` using `ttd`, replaying recorded MMIO reads.
    pub fn seek(
        chip: &mut Chip,
        ttd: &mut TtdSession,
        target: TtdCursor,
    ) -> Result<EmuExit, SysError> {
        if target < ttd.min_cursor() || target > ttd.max_cursor() {
            return Err(SysError::Emu(EmuError::TtdCursorOutOfRange(format!(
                "{target:?} outside [{:?}, {:?}]",
                ttd.min_cursor(),
                ttd.max_cursor()
            ))));
        }
        let cp_idx = ttd.checkpoint_index_for(target);
        let Some((cp_cursor, ev_idx)) = ttd.restore_checkpoint_at(cp_idx, &mut chip.emu) else {
            return Err(SysError::Emu(EmuError::TtdReplayMismatch(
                "missing TTD checkpoint".to_string(),
            )));
        };
        chip.set_halted(chip.emu.cpu().halted);
        chip.waiting_for_irq = false;
        chip.flush_all_tlbs()?;
        chip.flush_jit_full()?;
        let delta = target.icount.saturating_sub(cp_cursor.icount);
        if delta == 0 {
            ttd.set_current_cursor(target);
            return Ok(EmuExit::StepLimit);
        }
        let cursor = MmioReplayCursor::new(ttd.events_arc(), ev_idx);
        let exit = Self::replay_steps(chip, delta, &cursor, None)?;
        if chip.emu.icount() != target.icount {
            return Err(SysError::Emu(EmuError::TtdReplayMismatch(format!(
                "stopped at icount {} before target {} ({exit})",
                chip.emu.icount(),
                target.icount
            ))));
        }
        ttd.set_current_cursor(target);
        Ok(exit)
    }

    /// Step `chip` backward by `count` instructions (clamped at `ttd.min_cursor()`).
    pub fn reverse_step(
        chip: &mut Chip,
        ttd: &mut TtdSession,
        count: u64,
    ) -> Result<EmuExit, SysError> {
        let cur = ttd.cursor();
        let new_icount = cur
            .icount
            .saturating_sub(count)
            .max(ttd.min_cursor().icount);
        let target = TtdCursor {
            quantum: cur.quantum,
            vcpu_id: cur.vcpu_id,
            icount: new_icount,
        };
        Self::seek(chip, ttd, target)
    }

    /// Continue `chip` backward until the most recent instruction whose PC is in `breakpoints`.
    pub fn reverse_continue(
        chip: &mut Chip,
        ttd: &mut TtdSession,
        breakpoints: &BTreeSet<Address>,
    ) -> Result<Option<TtdCursor>, SysError> {
        if ttd.cursor() <= ttd.min_cursor() || breakpoints.is_empty() {
            return Ok(None);
        }
        let upper = ttd.cursor();
        let events = ttd.events_arc();
        let mut idx = ttd.checkpoint_count();
        let mut interval_end = upper.icount;
        while idx > 0 {
            idx -= 1;
            let Some((cp_cursor, ev_idx)) = ttd.restore_checkpoint_at(idx, &mut chip.emu) else {
                continue;
            };
            if cp_cursor.icount >= interval_end {
                continue;
            }
            chip.set_halted(chip.emu.cpu().halted);
            chip.waiting_for_irq = false;
            chip.flush_all_tlbs()?;
            chip.flush_jit_full()?;
            let delta = interval_end.saturating_sub(cp_cursor.icount);
            let cursor = MmioReplayCursor::new(Arc::clone(&events), ev_idx);
            let mut last_hit: Option<u64> = None;
            let _exit =
                Self::replay_steps(chip, delta, &cursor, Some((breakpoints, &mut last_hit)))?;
            if let Some(hit_icount) = last_hit {
                let target = TtdCursor {
                    quantum: cp_cursor.quantum,
                    vcpu_id: cp_cursor.vcpu_id,
                    icount: hit_icount,
                };
                let _ex = Self::seek(chip, ttd, target)?;
                return Ok(Some(target));
            }
            interval_end = cp_cursor.icount;
        }
        let _ex = Self::seek(chip, ttd, ttd.min_cursor())?;
        Ok(None)
    }

    fn replay_steps(
        chip: &mut Chip,
        steps: u64,
        cursor: &MmioReplayCursor,
        mut bp_scan: Option<(&BTreeSet<Address>, &mut Option<u64>)>,
    ) -> Result<EmuExit, SysError> {
        let saved_bps = chip.emu.breakpoints().clone();
        for &bp in &saved_bps {
            let _rem = chip.emu.remove_breakpoint(bp);
        }
        let prev_nondet = chip
            .emu
            .swap_nondet_source(Some(Box::new(SharedReplayNondet(cursor.clone()))));
        let default_space = chip.default_space();
        let mut remaining = steps;
        let mut last_exit = EmuExit::StepLimit;

        while remaining > 0 {
            if let Some((bps, ref mut last_hit)) = bp_scan
                && bps.contains(&chip.emu.pc())
            {
                **last_hit = Some(chip.emu.icount());
            }
            let chunk = if bp_scan.is_some() { 1 } else { remaining };
            let before = chip.emu.icount();
            let exit = chip.emu.run(chunk);
            let used = chip.emu.icount().saturating_sub(before);
            remaining = remaining.saturating_sub(used);

            match exit {
                EmuExit::StepLimit => {
                    last_exit = EmuExit::StepLimit;
                }
                EmuExit::Watchpoint { addr, is_write }
                    if addr.space == default_space && chip.bus.contains_or_stub(addr.offset) =>
                {
                    let mmio_before = chip.emu.icount();
                    match chip.dispatch_mmio_instruction_with_mode(
                        addr.offset,
                        is_write,
                        MmioDispatchMode::Replay(cursor),
                    ) {
                        Ok(step_exit) => {
                            let mmio_used = chip.emu.icount().saturating_sub(mmio_before).max(1);
                            remaining = remaining.saturating_sub(mmio_used);
                            last_exit = step_exit;
                        }
                        Err(sys_exit) => {
                            last_exit = EmuExit::HostTrap(sys_exit.to_string());
                            break;
                        }
                    }
                }
                EmuExit::Watchpoint { addr, is_write }
                    if addr.space == default_space && chip.is_firewall_carveout(addr.offset) =>
                {
                    let fw_before = chip.emu.icount();
                    match chip.handle_firewall_carveout_watchpoint(addr.offset, is_write) {
                        Ok(step_exit) => {
                            let fw_used = chip.emu.icount().saturating_sub(fw_before).max(1);
                            remaining = remaining.saturating_sub(fw_used);
                            last_exit = step_exit;
                            if !matches!(last_exit, EmuExit::StepLimit) {
                                break;
                            }
                        }
                        Err(sys_exit) => {
                            last_exit = EmuExit::HostTrap(sys_exit.to_string());
                            break;
                        }
                    }
                }
                EmuExit::HostTrap(ref msg) if msg == SYSOP_TRAP_SENTINEL => {
                    if let Some(op) = chip.take_pending_sysop() {
                        let _stop = chip.apply_sysop(op);
                    }
                }
                other => {
                    last_exit = other;
                    break;
                }
            }
        }

        let _cur = chip.emu.swap_nondet_source(prev_nondet);
        for bp in saved_bps {
            chip.emu.add_breakpoint(bp);
        }
        Ok(last_exit)
    }
}
