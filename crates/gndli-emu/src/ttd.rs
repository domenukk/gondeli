//! Deterministic time-travel debugging (TTD): BLAKE3-checksummed event log, checkpoints,
//! forward/reverse seeking, `reverse_step`, `reverse_continue`, and `reverse_watchpoint`.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId};
use serde::{Deserialize, Serialize};

use crate::error::{EmuError, EmuExit};
use crate::interp::{EmuSnapshot, Emulator};
use crate::overlay_handlers::{NondetSource, splitmix64};

const TTD_MAGIC: &[u8; 8] = b"GNDLITTD";
const TTD_VERSION: u32 = 1;
const TTD_HEADER_LEN: usize = 8 + 4 + 8;
const TTD_TAG_LEN: usize = 32;

/// Default instruction interval between automatic CoW checkpoints.
pub const DEFAULT_CHECKPOINT_INTERVAL: u64 = 1_000_000;

/// Total-order logical execution coordinate for time-travel debugging.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct TtdCursor {
    /// Virtual-time scheduling quantum (`0` for single-vCPU runs).
    pub quantum: u64,
    /// Virtual CPU identifier (`0` for single-vCPU runs).
    pub vcpu_id: u16,
    /// Retired instruction count on this vCPU.
    pub icount: u64,
}

impl TtdCursor {
    /// Construct a cursor for single-vCPU execution at `icount`.
    #[must_use]
    pub const fn at_icount(icount: u64) -> Self {
        Self {
            quantum: 0,
            vcpu_id: 0,
            icount,
        }
    }
}

/// Payload of a single recorded non-deterministic event.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NondetPayload {
    /// External MMIO read response.
    MmioRead {
        /// Address space of the read.
        space: AddressSpaceId,
        /// Byte address of the read.
        addr: u64,
        /// Returned raw bytes.
        data: Vec<u8>,
    },
    /// Host syscall return value.
    SyscallResult {
        /// Architecture syscall number.
        num: u64,
        /// Returned register value.
        ret: u64,
    },
    /// Injected asynchronous interrupt.
    Irq {
        /// Interrupt vector or IRQ line.
        vector: u32,
    },
    /// Returned timestamp counter value (`RDTSC` / `RDTSCP`).
    Rdtsc(u64),
    /// Returned entropy bytes (`getrandom` / `RDRAND` / `RDSEED`).
    Random(Vec<u8>),
}

/// One timestamped, sequence-numbered non-deterministic event inside [`TtdLog`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NondetEvent {
    /// Execution coordinate when the event occurred.
    pub cursor: TtdCursor,
    /// Monotonic event sequence number within the log.
    pub seq: u64,
    /// Recorded payload.
    pub payload: NondetPayload,
}

/// Append-only, BLAKE3-checksummed log of non-deterministic execution inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtdLog {
    events: Vec<NondetEvent>,
}

impl TtdLog {
    /// Create an empty log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow all recorded events in sequence order.
    #[must_use]
    pub fn events(&self) -> &[NondetEvent] {
        &self.events
    }

    /// Return the number of recorded events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Return `true` if no events have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Append a new event at `cursor` with the next monotonic sequence number.
    pub fn push(&mut self, cursor: TtdCursor, payload: NondetPayload) -> u64 {
        let seq = self.events.len() as u64;
        self.events.push(NondetEvent {
            cursor,
            seq,
            payload,
        });
        seq
    }

    /// Encode the log into a framed, BLAKE3-authenticated byte buffer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, EmuError> {
        let payload =
            postcard::to_allocvec(&self.events).map_err(|err| EmuError::Codec(err.to_string()))?;
        let mut out = Vec::with_capacity(TTD_HEADER_LEN + payload.len() + TTD_TAG_LEN);
        out.extend_from_slice(TTD_MAGIC);
        out.extend_from_slice(&TTD_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        let digest = blake3::hash(&out);
        out.extend_from_slice(digest.as_bytes());
        Ok(out)
    }

    /// Decode and verify a framed, BLAKE3-authenticated log; rejects any tampered or
    /// truncated byte stream with [`EmuError::TtdCorrupt`].
    pub fn from_bytes(raw: &[u8]) -> Result<Self, EmuError> {
        if raw.len() < TTD_HEADER_LEN + TTD_TAG_LEN {
            return Err(EmuError::TtdCorrupt("TTD log truncated".to_string()));
        }
        if &raw[0..8] != TTD_MAGIC {
            return Err(EmuError::TtdCorrupt("invalid TTD log magic".to_string()));
        }
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != TTD_VERSION {
            return Err(EmuError::TtdCorrupt(format!(
                "unsupported TTD log version {version}"
            )));
        }
        let payload_len = u64::from_le_bytes([
            raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
        ]);
        let expected_len = TTD_HEADER_LEN
            .checked_add(
                usize::try_from(payload_len)
                    .map_err(|err| EmuError::TtdCorrupt(format!("length overflow: {err}")))?,
            )
            .and_then(|v| v.checked_add(TTD_TAG_LEN))
            .ok_or_else(|| EmuError::TtdCorrupt("TTD total length overflow".to_string()))?;
        if raw.len() != expected_len {
            return Err(EmuError::TtdCorrupt(format!(
                "TTD length mismatch: expected {expected_len}, got {}",
                raw.len()
            )));
        }
        let body = &raw[..raw.len() - TTD_TAG_LEN];
        let tag = &raw[raw.len() - TTD_TAG_LEN..];
        if blake3::hash(body).as_bytes() != tag {
            return Err(EmuError::TtdCorrupt(
                "TTD BLAKE3 integrity checksum mismatch".to_string(),
            ));
        }
        let (events, trailing): (Vec<NondetEvent>, &[u8]) =
            postcard::take_from_bytes(&body[TTD_HEADER_LEN..])
                .map_err(|err| EmuError::TtdCorrupt(format!("invalid event payload: {err}")))?;
        if !trailing.is_empty() {
            return Err(EmuError::TtdCorrupt(format!(
                "unexpected {} trailing byte(s) in TTD payload",
                trailing.len()
            )));
        }
        for (i, ev) in events.iter().enumerate() {
            if ev.seq != i as u64 {
                return Err(EmuError::TtdCorrupt(format!(
                    "non-monotonic event seq {} at index {i}",
                    ev.seq
                )));
            }
            if i > 0 && ev.cursor < events[i - 1].cursor {
                return Err(EmuError::TtdCorrupt(format!(
                    "event cursor moved backward at seq {}",
                    ev.seq
                )));
            }
        }
        Ok(Self { events })
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.events.truncate(len);
    }
}

#[derive(Clone, Debug)]
struct TtdCheckpoint {
    cursor: TtdCursor,
    event_index: usize,
    snapshot: EmuSnapshot,
}

struct RecorderState {
    quantum: u64,
    vcpu_id: u16,
    seed: u64,
    log: TtdLog,
    upstream: Option<Box<dyn NondetSource>>,
}

struct RecordingSource(Arc<Mutex<RecorderState>>);

impl NondetSource for RecordingSource {
    fn next_rdtsc(&mut self, icount: u64) -> Result<u64, String> {
        let mut st = self
            .0
            .lock()
            .map_err(|_| "TTD recorder mutex poisoned".to_string())?;
        let val = match st.upstream.as_deref_mut() {
            Some(up) => up.next_rdtsc(icount)?,
            None => icount,
        };
        let cursor = TtdCursor {
            quantum: st.quantum,
            vcpu_id: st.vcpu_id,
            icount,
        };
        st.log.push(cursor, NondetPayload::Rdtsc(val));
        Ok(val)
    }

    fn next_random(&mut self, icount: u64, buf: &mut [u8]) -> Result<(), String> {
        let mut st = self
            .0
            .lock()
            .map_err(|_| "TTD recorder mutex poisoned".to_string())?;
        match st.upstream.as_deref_mut() {
            Some(up) => up.next_random(icount, buf)?,
            None => {
                for chunk in buf.chunks_mut(8) {
                    st.seed = splitmix64(st.seed ^ icount);
                    let bytes = st.seed.to_le_bytes();
                    chunk.copy_from_slice(&bytes[..chunk.len()]);
                }
            }
        }
        let cursor = TtdCursor {
            quantum: st.quantum,
            vcpu_id: st.vcpu_id,
            icount,
        };
        st.log.push(cursor, NondetPayload::Random(buf.to_vec()));
        Ok(())
    }

    fn next_mmio_read(
        &mut self,
        icount: u64,
        space: AddressSpaceId,
        addr: u64,
        buf: &mut [u8],
    ) -> Result<(), String> {
        let mut st = self
            .0
            .lock()
            .map_err(|_| "TTD recorder mutex poisoned".to_string())?;
        match st.upstream.as_deref_mut() {
            Some(up) => up.next_mmio_read(icount, space, addr, buf)?,
            None => buf.fill(0),
        }
        let cursor = TtdCursor {
            quantum: st.quantum,
            vcpu_id: st.vcpu_id,
            icount,
        };
        st.log.push(
            cursor,
            NondetPayload::MmioRead {
                space,
                addr,
                data: buf.to_vec(),
            },
        );
        Ok(())
    }
}

struct ReplayingSource {
    events: Arc<Vec<NondetEvent>>,
    pos: Arc<AtomicUsize>,
}

impl ReplayingSource {
    fn next_event(&mut self, icount: u64) -> Result<&NondetEvent, String> {
        let mut idx = self.pos.load(Ordering::Relaxed);
        while let Some(ev) = self.events.get(idx) {
            if matches!(
                ev.payload,
                NondetPayload::SyscallResult { .. } | NondetPayload::Irq { .. }
            ) {
                idx += 1;
                continue;
            }
            if ev.cursor.icount != icount {
                return Err(format!(
                    "TTD replay desync at index {idx}: expected icount {}, found {}",
                    ev.cursor.icount, icount
                ));
            }
            self.pos.store(idx + 1, Ordering::Relaxed);
            return Ok(ev);
        }
        Err(format!("TTD replay exhausted event log at index {idx}"))
    }
}

impl NondetSource for ReplayingSource {
    fn next_rdtsc(&mut self, icount: u64) -> Result<u64, String> {
        match &self.next_event(icount)?.payload {
            NondetPayload::Rdtsc(v) => Ok(*v),
            other => Err(format!("TTD replay expected Rdtsc, found {other:?}")),
        }
    }

    fn next_random(&mut self, icount: u64, buf: &mut [u8]) -> Result<(), String> {
        match &self.next_event(icount)?.payload {
            NondetPayload::Random(data) if data.len() == buf.len() => {
                buf.copy_from_slice(data);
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
        icount: u64,
        space: AddressSpaceId,
        addr: u64,
        buf: &mut [u8],
    ) -> Result<(), String> {
        match &self.next_event(icount)?.payload {
            NondetPayload::MmioRead {
                space: s,
                addr: a,
                data,
            } if *s == space && *a == addr && data.len() == buf.len() => {
                buf.copy_from_slice(data);
                Ok(())
            }
            other => Err(format!(
                "TTD replay expected MmioRead({space}, {addr:#x}, {}), found {other:?}",
                buf.len()
            )),
        }
    }
}

/// Time-travel debugging recorder and checkpoint-assisted replayer.
pub struct TtdSession {
    checkpoint_interval: u64,
    checkpoints: Vec<TtdCheckpoint>,
    log: TtdLog,
    min_cursor: TtdCursor,
    max_cursor: TtdCursor,
    current_cursor: TtdCursor,
    seed: u64,
}

impl TtdSession {
    /// Start a new TTD session from `initial_snapshot` with periodic checkpoints every
    /// `checkpoint_interval` instructions (clamped to `>= 1`).
    #[must_use]
    pub fn new(initial_snapshot: EmuSnapshot, checkpoint_interval: u64) -> Self {
        let start = TtdCursor::at_icount(initial_snapshot.cpu.icount);
        let cp = TtdCheckpoint {
            cursor: start,
            event_index: 0,
            snapshot: initial_snapshot,
        };
        Self {
            checkpoint_interval: checkpoint_interval.max(1),
            checkpoints: vec![cp],
            log: TtdLog::new(),
            min_cursor: start,
            max_cursor: start,
            current_cursor: start,
            seed: 0x7474_645f_7365_6564,
        }
    }

    /// Override the fallback PRNG seed used during recording when no upstream source is attached.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed.max(1);
    }

    /// Borrow the recorded [`TtdLog`].
    #[must_use]
    pub const fn log(&self) -> &TtdLog {
        &self.log
    }

    /// Mutably borrow the recorded [`TtdLog`] (for external adapters such as MMIO replay).
    pub fn log_mut(&mut self) -> &mut TtdLog {
        &mut self.log
    }

    /// Return the configured automatic checkpoint interval in instructions.
    #[must_use]
    pub const fn checkpoint_interval(&self) -> u64 {
        self.checkpoint_interval
    }

    /// Append an external [`NondetPayload`] (such as `MmioRead`) at the current cursor.
    pub fn record_external_event(&mut self, payload: NondetPayload) -> u64 {
        self.log.push(self.current_cursor, payload)
    }

    /// Append an external [`NondetPayload`] at an explicit [`TtdCursor`].
    pub fn record_event_at(&mut self, cursor: TtdCursor, payload: NondetPayload) -> u64 {
        self.log.push(cursor, payload)
    }

    /// Advance `current_cursor`/`max_cursor` after an external single-step (e.g. MMIO bridge)
    /// and take a checkpoint if `checkpoint_interval` instructions have elapsed.
    pub fn sync_after_external_step(&mut self, emu: &mut Emulator) {
        let cur = TtdCursor {
            quantum: self.current_cursor.quantum,
            vcpu_id: self.current_cursor.vcpu_id,
            icount: emu.icount(),
        };
        self.current_cursor = cur;
        if cur > self.max_cursor {
            self.max_cursor = cur;
        }
        let should_cp = self
            .checkpoints
            .last()
            .is_none_or(|c| cur.icount >= c.cursor.icount + self.checkpoint_interval);
        if should_cp
            && cur
                > self
                    .checkpoints
                    .last()
                    .map_or(self.min_cursor, |c| c.cursor)
        {
            self.checkpoints.push(TtdCheckpoint {
                cursor: cur,
                event_index: self.log.len(),
                snapshot: emu.snapshot(),
            });
        }
    }

    /// Override `current_cursor` after an external replay seek (must lie within recorded range).
    pub fn set_current_cursor(&mut self, cursor: TtdCursor) {
        self.current_cursor = cursor;
    }

    /// Return an `Arc` clone of the recorded event list for coordinated replay bridges.
    #[must_use]
    pub fn events_arc(&self) -> Arc<Vec<NondetEvent>> {
        Arc::new(self.log.events().to_vec())
    }

    /// Return the index of the latest checkpoint at or before `target`.
    #[must_use]
    pub fn checkpoint_index_for(&self, target: TtdCursor) -> usize {
        self.checkpoints
            .partition_point(|c| c.cursor <= target)
            .saturating_sub(1)
    }

    /// Restore checkpoint `idx` onto `emu`, returning `(cursor, event_index)` if valid.
    pub fn restore_checkpoint_at(
        &self,
        idx: usize,
        emu: &mut Emulator,
    ) -> Option<(TtdCursor, usize)> {
        let cp = self.checkpoints.get(idx)?;
        emu.restore(&cp.snapshot);
        Some((cp.cursor, cp.event_index))
    }

    /// Return the current execution cursor.
    #[must_use]
    pub const fn cursor(&self) -> TtdCursor {
        self.current_cursor
    }

    /// Return the earliest recorded cursor.
    #[must_use]
    pub const fn min_cursor(&self) -> TtdCursor {
        self.min_cursor
    }

    /// Return the latest recorded cursor.
    #[must_use]
    pub const fn max_cursor(&self) -> TtdCursor {
        self.max_cursor
    }

    /// Return the number of stored CoW checkpoints.
    #[must_use]
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Record up to `max_insns` instructions on `emu`, periodically storing CoW checkpoints
    /// and capturing all [`NondetEvent`]s.
    ///
    /// If the session was previously rewound via [`Self::seek`] (`current_cursor < max_cursor`),
    /// discards any future checkpoints and events beyond `current_cursor` before recording so
    /// the timeline stays strictly monotonic.
    pub fn record_run(&mut self, emu: &mut Emulator, max_insns: u64) -> EmuExit {
        if self.current_cursor < self.max_cursor {
            let cut = self.current_cursor;
            self.checkpoints.retain(|c| c.cursor <= cut);
            let keep_events = self.log.events().partition_point(|e| e.cursor < cut);
            self.log.truncate(keep_events);
            self.max_cursor = cut;
            if self.checkpoints.last().is_none_or(|c| c.cursor != cut) {
                self.checkpoints.push(TtdCheckpoint {
                    cursor: cut,
                    event_index: self.log.len(),
                    snapshot: emu.snapshot(),
                });
            }
        }
        let upstream = emu.swap_nondet_source(None);
        let state = Arc::new(Mutex::new(RecorderState {
            quantum: self.current_cursor.quantum,
            vcpu_id: self.current_cursor.vcpu_id,
            seed: self.seed,
            log: std::mem::take(&mut self.log),
            upstream,
        }));
        emu.swap_nondet_source(Some(Box::new(RecordingSource(Arc::clone(&state)))));

        let mut remaining = max_insns;
        let mut final_exit = EmuExit::StepLimit;
        while remaining > 0 {
            let chunk = remaining.min(self.checkpoint_interval);
            let before = emu.icount();
            let exit = emu.run(chunk);
            let advanced = emu.icount().saturating_sub(before);
            remaining = remaining.saturating_sub(advanced);
            let cur = TtdCursor {
                quantum: self.current_cursor.quantum,
                vcpu_id: self.current_cursor.vcpu_id,
                icount: emu.icount(),
            };
            self.current_cursor = cur;
            if cur > self.max_cursor {
                self.max_cursor = cur;
            }
            let ev_idx = state.lock().map_or(0, |s| s.log.len());
            let should_cp = self.checkpoints.last().is_none_or(|c| {
                cur.icount >= c.cursor.icount.saturating_add(self.checkpoint_interval)
            });
            if should_cp
                && cur
                    > self
                        .checkpoints
                        .last()
                        .map_or(self.min_cursor, |c| c.cursor)
            {
                self.checkpoints.push(TtdCheckpoint {
                    cursor: cur,
                    event_index: ev_idx,
                    snapshot: emu.snapshot(),
                });
            }
            if !matches!(exit, EmuExit::StepLimit) || advanced == 0 {
                final_exit = exit;
                break;
            }
        }

        let _rec = emu.swap_nondet_source(None);
        if let Ok(mut guard) = state.lock() {
            self.log = std::mem::take(&mut guard.log);
            self.seed = guard.seed;
            emu.swap_nondet_source(guard.upstream.take());
        }
        final_exit
    }

    /// Add an explicit checkpoint bookmark at the current emulator position.
    pub fn bookmark(&mut self, emu: &mut Emulator) {
        let cur = TtdCursor {
            quantum: self.current_cursor.quantum,
            vcpu_id: self.current_cursor.vcpu_id,
            icount: emu.icount(),
        };
        let ev_idx = self.log.events().partition_point(|e| e.cursor < cur);
        let pos = self.checkpoints.partition_point(|c| c.cursor < cur);
        if self.checkpoints.get(pos).is_some_and(|c| c.cursor == cur) {
            return;
        }
        self.checkpoints.insert(
            pos,
            TtdCheckpoint {
                cursor: cur,
                event_index: ev_idx,
                snapshot: emu.snapshot(),
            },
        );
    }

    /// Seek `emu` forward or backward to the exact recorded state at `target`.
    pub fn seek(&mut self, emu: &mut Emulator, target: TtdCursor) -> Result<EmuExit, EmuError> {
        if target < self.min_cursor || target > self.max_cursor {
            return Err(EmuError::TtdCursorOutOfRange(format!(
                "{target:?} outside [{:?}, {:?}]",
                self.min_cursor, self.max_cursor
            )));
        }
        let cp_idx = self
            .checkpoints
            .partition_point(|c| c.cursor <= target)
            .saturating_sub(1);
        let cp = &self.checkpoints[cp_idx];
        emu.restore(&cp.snapshot);
        let delta = target.icount.saturating_sub(cp.cursor.icount);
        if delta == 0 {
            self.current_cursor = target;
            return Ok(EmuExit::StepLimit);
        }
        let events = Arc::new(self.log.events().to_vec());
        let replayer = ReplayingSource {
            events,
            pos: Arc::new(AtomicUsize::new(cp.event_index)),
        };
        let prev = emu.swap_nondet_source(Some(Box::new(replayer)));
        let saved_bps = emu.breakpoints().clone();
        for &bp in &saved_bps {
            emu.remove_breakpoint(bp);
        }
        let exit = emu.run(delta);
        for bp in saved_bps {
            emu.add_breakpoint(bp);
        }
        emu.swap_nondet_source(prev);
        if emu.icount() != target.icount {
            return Err(EmuError::TtdReplayMismatch(format!(
                "stopped at icount {} before target {} ({exit})",
                emu.icount(),
                target.icount
            )));
        }
        self.current_cursor = target;
        Ok(exit)
    }

    /// Step backward by `count` instructions (clamped at [`Self::min_cursor`]).
    pub fn reverse_step(&mut self, emu: &mut Emulator, count: u64) -> Result<EmuExit, EmuError> {
        let new_icount = self
            .current_cursor
            .icount
            .saturating_sub(count)
            .max(self.min_cursor.icount);
        let target = TtdCursor {
            quantum: self.current_cursor.quantum,
            vcpu_id: self.current_cursor.vcpu_id,
            icount: new_icount,
        };
        self.seek(emu, target)
    }

    /// Continue backward from the current cursor until the most recent instruction before
    /// `current_cursor` whose PC is in `breakpoints`.
    ///
    /// Returns `Ok(Some(cursor))` and positions `emu` at that instruction, or `Ok(None)` if
    /// no breakpoint was executed earlier.
    pub fn reverse_continue(
        &mut self,
        emu: &mut Emulator,
        breakpoints: &BTreeSet<Address>,
    ) -> Result<Option<TtdCursor>, EmuError> {
        if self.current_cursor <= self.min_cursor || breakpoints.is_empty() {
            return Ok(None);
        }
        let upper = self.current_cursor;
        let events = Arc::new(self.log.events().to_vec());
        // Walk checkpoint intervals backward so we only scan the last matching interval.
        let mut idx = self.checkpoints.partition_point(|c| c.cursor < upper);
        let mut interval_end = upper.icount;
        while idx > 0 {
            idx -= 1;
            let cp = &self.checkpoints[idx];
            if cp.cursor.icount >= interval_end {
                continue;
            }
            let last_hit = self.scan_interval_breakpoints(
                emu,
                cp,
                interval_end,
                Arc::clone(&events),
                breakpoints,
            )?;
            if let Some(hit) = last_hit {
                self.seek(emu, hit)?;
                return Ok(Some(hit));
            }
            interval_end = cp.cursor.icount;
        }
        self.seek(emu, self.min_cursor)?;
        Ok(None)
    }

    /// Continue backward from the current cursor until the most recent instruction that
    /// triggered a read or write watchpoint on `[addr, addr + size)`.
    pub fn reverse_watchpoint(
        &mut self,
        emu: &mut Emulator,
        addr: Address,
        size: u64,
        is_write: bool,
    ) -> Result<Option<TtdCursor>, EmuError> {
        if self.current_cursor <= self.min_cursor || size == 0 {
            return Ok(None);
        }
        let upper = self.current_cursor;
        let events = Arc::new(self.log.events().to_vec());
        let mut idx = self.checkpoints.partition_point(|c| c.cursor < upper);
        let mut interval_end = upper.icount;
        while idx > 0 {
            idx -= 1;
            let cp = &self.checkpoints[idx];
            if cp.cursor.icount >= interval_end {
                continue;
            }
            let last_hit = self.scan_interval_watchpoint(
                emu,
                cp,
                interval_end,
                Arc::clone(&events),
                addr,
                size,
                is_write,
            )?;
            if let Some(hit) = last_hit {
                self.seek(emu, hit)?;
                return Ok(Some(hit));
            }
            interval_end = cp.cursor.icount;
        }
        self.seek(emu, self.min_cursor)?;
        Ok(None)
    }

    fn scan_interval_breakpoints(
        &self,
        emu: &mut Emulator,
        cp: &TtdCheckpoint,
        end_icount: u64,
        events: Arc<Vec<NondetEvent>>,
        breakpoints: &BTreeSet<Address>,
    ) -> Result<Option<TtdCursor>, EmuError> {
        emu.restore(&cp.snapshot);
        let saved_bps = emu.breakpoints().clone();
        for &bp in &saved_bps {
            emu.remove_breakpoint(bp);
        }
        let prev = emu.swap_nondet_source(Some(Box::new(ReplayingSource {
            events,
            pos: Arc::new(AtomicUsize::new(cp.event_index)),
        })));
        let mut last_hit = None;
        while emu.icount() < end_icount {
            if breakpoints.contains(&emu.pc()) {
                last_hit = Some(TtdCursor {
                    quantum: cp.cursor.quantum,
                    vcpu_id: cp.cursor.vcpu_id,
                    icount: emu.icount(),
                });
            }
            let before = emu.icount();
            let exit = emu.step_insn();
            if emu.icount() == before && !matches!(exit, EmuExit::StepLimit) {
                break;
            }
        }
        emu.swap_nondet_source(prev);
        for bp in saved_bps {
            emu.add_breakpoint(bp);
        }
        Ok(last_hit)
    }

    // HYGIENE: internal checkpoint-interval scan helper avoids allocating a query struct
    #[expect(clippy::too_many_arguments)]
    fn scan_interval_watchpoint(
        &self,
        emu: &mut Emulator,
        cp: &TtdCheckpoint,
        end_icount: u64,
        events: Arc<Vec<NondetEvent>>,
        addr: Address,
        size: u64,
        is_write: bool,
    ) -> Result<Option<TtdCursor>, EmuError> {
        emu.restore(&cp.snapshot);
        let saved_bps = emu.breakpoints().clone();
        for &bp in &saved_bps {
            emu.remove_breakpoint(bp);
        }
        let replay_pos = Arc::new(AtomicUsize::new(cp.event_index));
        let prev = emu.swap_nondet_source(Some(Box::new(ReplayingSource {
            events,
            pos: Arc::clone(&replay_pos),
        })));
        let mut last_hit = None;
        while emu.icount() < end_icount {
            let cur_icount = emu.icount();
            let saved_pos = replay_pos.load(Ordering::Relaxed);
            let _set = emu
                .mmu_mut()
                .set_watchpoint(addr, size, !is_write, is_write, true);
            let exit = emu.step_insn();
            match exit {
                EmuExit::Watchpoint {
                    addr: hit_addr,
                    is_write: hit_w,
                    ..
                } if hit_w == is_write
                    && hit_addr.space == addr.space
                    && hit_addr.offset >= addr.offset
                    && hit_addr.offset < addr.offset.saturating_add(size) =>
                {
                    last_hit = Some(TtdCursor {
                        quantum: cp.cursor.quantum,
                        vcpu_id: cp.cursor.vcpu_id,
                        icount: cur_icount,
                    });
                    // Roll back the replay event cursor because the watched instruction rolled back.
                    replay_pos.store(saved_pos, Ordering::Relaxed);
                    let _clr = emu
                        .mmu_mut()
                        .set_watchpoint(addr, size, !is_write, is_write, false);
                    let before = emu.icount();
                    let _step_exit = emu.step_insn();
                    if emu.icount() == before {
                        break;
                    }
                }
                _ => {
                    if emu.icount() == cur_icount {
                        replay_pos.store(saved_pos, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
        let _clr = emu
            .mmu_mut()
            .set_watchpoint(addr, size, !is_write, is_write, false);
        emu.swap_nondet_source(prev);
        for bp in saved_bps {
            emu.add_breakpoint(bp);
        }
        Ok(last_hit)
    }
}
