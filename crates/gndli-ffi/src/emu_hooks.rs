// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe `#![forbid(unsafe_code)]` concurrent hook registry and drain synchronization for `gndli_emu_*`.
//!
//! Each emulator handle lazily acquires an `Arc<HookState>` storing its three unlocked C callback
//! slots (`code`, `mem`, `syscall`), a per-slot monotonic generation counter, and the currently
//! executing invocations tracked by [`ThreadId`].
//!
//! Replacing or clearing a hook waits on a [`Condvar`] until every in-flight invocation of the
//! previous generation on *other* threads finishes, while returning immediately when only the
//! calling thread is executing that hook (preventing self-deadlock on re-entrant removal).
//! Freeing an emulator rejects same-thread calls from inside an active hook callback and drains
//! all other threads' in-flight invocations before returning.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

use crate::emu_api::{GndliCodeCallback, GndliMemCallback, GndliSyscallCallback};
use crate::error::FfiError;
use crate::ptr_guard::GndliHandle;

/// Stored C callback pointer paired with caller-owned opaque `user_data` provenance integer.
#[derive(Clone, Copy)]
pub(crate) struct HookSlot<F: Copy> {
    pub(crate) cb: F,
    pub(crate) user_data: usize,
}

/// Identifies one of the three unlocked emulator hook slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HookKind {
    Code,
    Mem,
    Syscall,
}

/// Typed hook slot update passed to [`HookState`].
pub(crate) enum HookUpdate {
    Code(Option<HookSlot<GndliCodeCallback>>),
    Mem(Option<HookSlot<GndliMemCallback>>),
    Syscall(Option<HookSlot<GndliSyscallCallback>>),
}

/// Result of replacing a slot inside [`HookState`].
#[derive(Debug)]
pub(crate) struct SlotReplacement {
    pub(crate) kind: HookKind,
    pub(crate) prev_gen: Option<u64>,
}

/// Snapshot of whether code or memory hooks are currently installed (controls single-stepping).
#[derive(Clone, Copy, Default)]
pub(crate) struct HookPresence {
    pub(crate) has_code: bool,
    pub(crate) has_mem: bool,
}

#[derive(Clone, Copy)]
struct ActiveInvocation {
    thread: ThreadId,
    generation: u64,
}

struct AcquiredSlot<F: Copy> {
    slot: HookSlot<F>,
    generation: u64,
}

struct HookSlotState<F: Copy> {
    hook: Option<HookSlot<F>>,
    generation: u64,
    active: Vec<ActiveInvocation>,
}

impl<F: Copy> Default for HookSlotState<F> {
    fn default() -> Self {
        Self {
            hook: None,
            generation: 0,
            active: Vec::new(),
        }
    }
}

impl<F: Copy> HookSlotState<F> {
    fn acquire(&mut self, thread: ThreadId) -> Option<AcquiredSlot<F>> {
        let slot = self.hook?;
        let generation = self.generation;
        self.active.push(ActiveInvocation { thread, generation });
        Some(AcquiredSlot { slot, generation })
    }

    fn release(&mut self, thread: ThreadId, generation: u64) {
        if let Some(pos) = self
            .active
            .iter()
            .rposition(|inv| inv.thread == thread && inv.generation == generation)
        {
            let _removed = self.active.swap_remove(pos);
        }
    }

    fn replace(&mut self, next: Option<HookSlot<F>>) -> Result<Option<u64>, FfiError> {
        let prev_gen = self.generation;
        let next_gen = prev_gen
            .checked_add(1)
            .ok_or_else(|| FfiError::runtime_error("hook slot generation counter exhausted"))?;
        let had_prev = self.hook.is_some();
        self.hook = next;
        self.generation = next_gen;
        Ok(had_prev.then_some(prev_gen))
    }

    fn has_other_active_up_to(&self, me: ThreadId, max_gen: u64) -> bool {
        self.active
            .iter()
            .any(|inv| inv.thread != me && inv.generation <= max_gen)
    }

    fn has_thread(&self, thread: ThreadId) -> bool {
        self.active.iter().any(|inv| inv.thread == thread)
    }
}

#[derive(Default)]
struct HookStateInner {
    draining: bool,
    waiters: usize,
    code: HookSlotState<GndliCodeCallback>,
    mem: HookSlotState<GndliMemCallback>,
    syscall: HookSlotState<GndliSyscallCallback>,
}

impl HookStateInner {
    fn is_installed(&self, kind: HookKind) -> bool {
        match kind {
            HookKind::Code => self.code.hook.is_some(),
            HookKind::Mem => self.mem.hook.is_some(),
            HookKind::Syscall => self.syscall.hook.is_some(),
        }
    }

    fn has_other_active_up_to(&self, kind: HookKind, me: ThreadId, max_gen: u64) -> bool {
        match kind {
            HookKind::Code => self.code.has_other_active_up_to(me, max_gen),
            HookKind::Mem => self.mem.has_other_active_up_to(me, max_gen),
            HookKind::Syscall => self.syscall.has_other_active_up_to(me, max_gen),
        }
    }

    fn has_thread(&self, thread: ThreadId) -> bool {
        self.code.has_thread(thread)
            || self.mem.has_thread(thread)
            || self.syscall.has_thread(thread)
    }

    fn any_active(&self) -> bool {
        !self.code.active.is_empty()
            || !self.mem.active.is_empty()
            || !self.syscall.active.is_empty()
    }
}

/// Per-emulator synchronized hook state shared via `Arc` between `EMU_HOOKS` and active leases.
pub(crate) struct HookState {
    inner: Mutex<HookStateInner>,
    cvar: Condvar,
}

impl HookState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(HookStateInner::default()),
            cvar: Condvar::new(),
        }
    }

    pub(crate) fn replace(&self, update: HookUpdate) -> Result<SlotReplacement, FfiError> {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner.draining {
            return Err(FfiError::invalid_handle("emulator handle is being freed"));
        }
        match update {
            HookUpdate::Code(slot) => Ok(SlotReplacement {
                kind: HookKind::Code,
                prev_gen: inner.code.replace(slot)?,
            }),
            HookUpdate::Mem(slot) => Ok(SlotReplacement {
                kind: HookKind::Mem,
                prev_gen: inner.mem.replace(slot)?,
            }),
            HookUpdate::Syscall(slot) => Ok(SlotReplacement {
                kind: HookKind::Syscall,
                prev_gen: inner.syscall.replace(slot)?,
            }),
        }
    }

    pub(crate) fn is_installed(&self, kind: HookKind) -> bool {
        match self.inner.lock() {
            Ok(g) => g.is_installed(kind),
            Err(poisoned) => poisoned.into_inner().is_installed(kind),
        }
    }

    pub(crate) fn begin_drain_for_free(&self, caller: ThreadId) -> Result<(), FfiError> {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner.has_thread(caller) {
            return Err(FfiError::runtime_error(
                "cannot free emulator handle inside active hook callback",
            ));
        }
        inner.draining = true;
        inner.code.hook = None;
        inner.mem.hook = None;
        inner.syscall.hook = None;
        Ok(())
    }

    pub(crate) fn wait_slot_drain(&self, kind: HookKind, max_gen: u64, me: ThreadId) {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !inner.has_other_active_up_to(kind, me, max_gen) {
            return;
        }
        inner.waiters = inner.waiters.saturating_add(1);
        while inner.has_other_active_up_to(kind, me, max_gen) {
            inner = match self.cvar.wait(inner) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        inner.waiters = inner.waiters.saturating_sub(1);
    }

    pub(crate) fn wait_all_drain(&self) {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !inner.any_active() {
            return;
        }
        inner.waiters = inner.waiters.saturating_add(1);
        while inner.any_active() {
            inner = match self.cvar.wait(inner) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        inner.waiters = inner.waiters.saturating_sub(1);
    }
}

/// RAII lease keeping a hook invocation counted as in-flight while the callback runs.
pub(crate) struct HookLease<F: Copy> {
    state: Arc<HookState>,
    kind: HookKind,
    pub(crate) slot: HookSlot<F>,
    generation: u64,
    thread: ThreadId,
}

impl<F: Copy> Drop for HookLease<F> {
    fn drop(&mut self) {
        let mut inner = match self.state.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        match self.kind {
            HookKind::Code => inner.code.release(self.thread, self.generation),
            HookKind::Mem => inner.mem.release(self.thread, self.generation),
            HookKind::Syscall => inner.syscall.release(self.thread, self.generation),
        }
        if inner.waiters > 0 {
            self.state.cvar.notify_all();
        }
    }
}

static EMU_HOOKS: Mutex<BTreeMap<GndliHandle, Arc<HookState>>> = Mutex::new(BTreeMap::new());

/// Look up or insert `handle`'s [`HookState`] (caller must hold `EMU_TABLE`).
pub(crate) fn get_or_insert_state(handle: GndliHandle) -> Result<Arc<HookState>, FfiError> {
    let mut map = EMU_HOOKS
        .lock()
        .map_err(|_p| FfiError::panic_error("emu hooks map lock poisoned"))?;
    Ok(Arc::clone(
        map.entry(handle)
            .or_insert_with(|| Arc::new(HookState::new())),
    ))
}

/// Mark `handle` draining and detach its [`HookState`] (caller must hold `EMU_TABLE`).
pub(crate) fn detach_for_free(
    handle: GndliHandle,
    caller: ThreadId,
) -> Result<Option<Arc<HookState>>, FfiError> {
    let mut map = EMU_HOOKS
        .lock()
        .map_err(|_p| FfiError::panic_error("emu hooks map lock poisoned"))?;
    if let Some(state) = map.get(&handle) {
        state.begin_drain_for_free(caller)?;
        Ok(map.remove(&handle))
    } else {
        Ok(None)
    }
}

fn lookup_state(handle: GndliHandle) -> Option<Arc<HookState>> {
    match EMU_HOOKS.lock() {
        Ok(map) => map.get(&handle).cloned(),
        Err(poisoned) => poisoned.into_inner().get(&handle).cloned(),
    }
}

fn acquire_from_state<F: Copy>(
    state: Arc<HookState>,
    kind: HookKind,
    select: fn(&mut HookStateInner) -> &mut HookSlotState<F>,
) -> Option<HookLease<F>> {
    let thread = std::thread::current().id();
    let acquired = {
        let mut inner = match state.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner.draining {
            return None;
        }
        select(&mut inner).acquire(thread)?
    };
    Some(HookLease {
        state,
        kind,
        slot: acquired.slot,
        generation: acquired.generation,
        thread,
    })
}

pub(crate) fn acquire_code(handle: GndliHandle) -> Option<HookLease<GndliCodeCallback>> {
    acquire_from_state(lookup_state(handle)?, HookKind::Code, |i| &mut i.code)
}

pub(crate) fn acquire_mem(handle: GndliHandle) -> Option<HookLease<GndliMemCallback>> {
    acquire_from_state(lookup_state(handle)?, HookKind::Mem, |i| &mut i.mem)
}

pub(crate) fn acquire_syscall(handle: GndliHandle) -> Option<HookLease<GndliSyscallCallback>> {
    acquire_from_state(lookup_state(handle)?, HookKind::Syscall, |i| &mut i.syscall)
}

pub(crate) fn hook_presence(handle: GndliHandle) -> HookPresence {
    let Some(state) = lookup_state(handle) else {
        return HookPresence::default();
    };
    let inner = match state.inner.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if inner.draining {
        HookPresence::default()
    } else {
        HookPresence {
            has_code: inner.code.hook.is_some(),
            has_mem: inner.mem.hook.is_some(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};

    extern "C" fn noop_code(_addr: u64, _size: u32, _ud: *mut c_void) -> i32 {
        0
    }

    #[test]
    fn self_clear_does_not_deadlock_and_self_free_rejected() {
        let state = Arc::new(HookState::new());
        let rep1 = state
            .replace(HookUpdate::Code(Some(HookSlot {
                cb: noop_code,
                user_data: 0,
            })))
            .expect("install");
        assert!(rep1.prev_gen.is_none());

        let lease =
            acquire_from_state(Arc::clone(&state), HookKind::Code, |i| &mut i.code).expect("lease");
        let me = std::thread::current().id();
        // Same-thread free must fail while lease is active without marking draining.
        let free_err = state
            .begin_drain_for_free(me)
            .expect_err("reject self-free");
        assert_eq!(free_err.status, crate::GndliStatus::RuntimeError);
        assert!(state.is_installed(HookKind::Code));

        // Same-thread clear must return immediately without deadlocking on itself.
        let rep2 = state.replace(HookUpdate::Code(None)).expect("clear");
        let prev = rep2.prev_gen.expect("had prev");
        state.wait_slot_drain(HookKind::Code, prev, me);
        assert!(!state.is_installed(HookKind::Code));

        drop(lease);
        // Once lease drops, free succeeds immediately.
        state.begin_drain_for_free(me).expect("free after drop");
        state.wait_all_drain();
        assert!(
            state
                .replace(HookUpdate::Code(None))
                .expect_err("draining")
                .status
                == crate::GndliStatus::InvalidHandle
        );
    }

    #[test]
    fn other_thread_clear_and_free_block_until_lease_drops() {
        let state = Arc::new(HookState::new());
        let _ins = state
            .replace(HookUpdate::Code(Some(HookSlot {
                cb: noop_code,
                user_data: 0,
            })))
            .expect("install");
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(AtomicBool::new(false));
        let drained = Arc::new(AtomicBool::new(false));

        let s_cb = Arc::clone(&state);
        let b_cb = Arc::clone(&entered);
        let rel_cb = Arc::clone(&release);
        let dr_cb = Arc::clone(&drained);
        let cb_thread = std::thread::spawn(move || {
            let lease =
                acquire_from_state(s_cb, HookKind::Code, |i| &mut i.code).expect("cb lease");
            let _wr = b_cb.wait();
            while !rel_cb.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            // Clearer must still be blocked while lease is held.
            assert!(!dr_cb.load(Ordering::Acquire));
            drop(lease);
        });

        let _wr = entered.wait();
        let s_clr = Arc::clone(&state);
        let dr_clr = Arc::clone(&drained);
        let clr_thread = std::thread::spawn(move || {
            let rep = s_clr.replace(HookUpdate::Code(None)).expect("clear");
            s_clr.wait_slot_drain(
                HookKind::Code,
                rep.prev_gen.expect("prev"),
                std::thread::current().id(),
            );
            dr_clr.store(true, Ordering::Release);
        });

        // Give clearer thread a moment to enter `wait_slot_drain` and verify it stays blocked.
        while state.is_installed(HookKind::Code) {
            std::thread::yield_now();
        }
        assert!(!drained.load(Ordering::Acquire));
        release.store(true, Ordering::Release);
        cb_thread.join().expect("cb join");
        clr_thread.join().expect("clr join");
        assert!(drained.load(Ordering::Acquire));
    }
}
