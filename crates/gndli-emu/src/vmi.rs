//! Combined `ASan + Taint` atomic shadow plane, bounded lock-free violation ring, and
//! deterministic VMI pub/sub event bus (`G23`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `Send + Sync`, and `wasm32-unknown-unknown`-compatible.
//!
//! - [`AsanAndTaint`]: packs 1 ASan poison bit (`0x80`, [`ASAN_POISON_BIT`]) and a 7-bit taint
//!   tag (`0x7F`, [`TAINT_TAG_MASK`]) per guest byte into lazily allocated `PAGE_SIZE` `AtomicU8`
//!   pages. Every taint update uses a `compare_exchange_weak` CAS loop that preserves bit `0x80`,
//!   and every poison update preserves bits `0..7`.
//! - [`ViolationRing`]: bounded, zero-`Mutex`, zero-`unsafe` sequence-stamped MPMC ring buffer
//!   (Vyukov protocol). Full-ring pushes drop the newest record and increment `dropped()`.
//! - [`VmiBus`]: deterministic topic-filtered pub/sub hub emitting [`VmiEvent::GuestSyscall`],
//!   memory faults, breakpoints, sanitizer violations, and exit events in ascending subscriber ID
//!   order.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use gndli_core::{Address, FastMap, new_fast_map};
use serde::{Deserialize, Serialize};

use crate::error::SanitizerKind;
use crate::mem::{PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};

/// High bit reserved for ASan redzone/freed-byte poison inside [`AsanAndTaint`] cells.
pub const ASAN_POISON_BIT: u8 = 0x80;

/// Low 7 bits holding the inline taint tag mask inside [`AsanAndTaint`] cells.
pub const TAINT_TAG_MASK: u8 = 0x7F;

/// Default capacity (number of slots) for [`ViolationRing`].
pub const DEFAULT_VIOLATION_RING_CAPACITY: usize = 1_024;

/// Maximum permitted capacity for [`ViolationRing`] (power of two).
pub const MAX_VIOLATION_RING_CAPACITY: usize = 65_536;

/// Number of independent `RwLock` stripes partitioning [`AsanAndTaint`] page directories.
const ASAN_TAINT_STRIPES: usize = 64;

/// Bitmask for indexing into the 64-way [`AsanAndTaint`] stripe array.
const ASAN_TAINT_STRIPE_MASK: usize = ASAN_TAINT_STRIPES - 1;

type AsanTaintStripeMap = FastMap<u64, Arc<[AtomicU8; PAGE_SIZE]>>;
type AsanTaintStripeTable = Box<[RwLock<AsanTaintStripeMap>; ASAN_TAINT_STRIPES]>;

#[inline]
const fn asan_taint_stripe_idx(pfn: u64) -> usize {
    ((pfn ^ (pfn >> 6)) as usize) & ASAN_TAINT_STRIPE_MASK
}

fn new_stripe_table() -> AsanTaintStripeTable {
    Box::new(core::array::from_fn(|_| RwLock::new(new_fast_map())))
}

/// Combined `ASan + Taint` sparse atomic byte plane (`bit 7 = poison`, `bits 0..7 = taint`).
///
/// Backed by a lazily allocated 64-way striped page directory for low multi-vCPU contention.
#[derive(Debug, Default)]
pub struct AsanAndTaint {
    stripes: OnceLock<AsanTaintStripeTable>,
    allocated_pages: AtomicU64,
}

impl AsanAndTaint {
    /// Create an empty plane performing zero heap allocations until the first write.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stripes: OnceLock::new(),
            allocated_pages: AtomicU64::new(0),
        }
    }

    /// Return the number of materialized 4 KiB shadow pages.
    #[must_use]
    pub fn allocated_pages(&self) -> u64 {
        self.allocated_pages.load(Ordering::Relaxed)
    }

    /// Drop all allocated pages and reset `allocated_pages` to zero.
    pub fn clear(&mut self) {
        self.stripes = OnceLock::new();
        self.allocated_pages.store(0, Ordering::Relaxed);
    }

    /// Load the raw combined byte (`bit 7 = poison`, `bits 0..7 = taint`) for `addr`.
    #[inline]
    #[must_use]
    pub fn load_raw(&self, addr: u64) -> u8 {
        let Some(page) = self.get_page(addr >> PAGE_SHIFT) else {
            return 0;
        };
        page[(addr & PAGE_MASK) as usize].load(Ordering::Acquire)
    }

    /// Return `true` if `addr` is ASan-poisoned (`bit 7 == 1`).
    #[inline]
    #[must_use]
    pub fn is_poisoned(&self, addr: u64) -> bool {
        (self.load_raw(addr) & ASAN_POISON_BIT) != 0
    }

    /// Return the 7-bit taint tag at `addr` (`0..=0x7F`).
    #[inline]
    #[must_use]
    pub fn load_taint(&self, addr: u64) -> u8 {
        self.load_raw(addr) & TAINT_TAG_MASK
    }

    /// Check `[addr, addr + len)` for ASan poison and accumulate the union of 7-bit taint tags.
    ///
    /// Returns `(first_poisoned_addr, taint_union)`.
    #[must_use]
    pub fn check_range(&self, addr: u64, len: usize) -> (Option<u64>, u8) {
        let mut poisoned = None;
        let mut taint = 0u8;
        for i in 0..len {
            let Some(cur) = addr.checked_add(i as u64) else {
                break;
            };
            let raw = self.load_raw(cur);
            if poisoned.is_none() && (raw & ASAN_POISON_BIT) != 0 {
                poisoned = Some(cur);
            }
            taint |= raw & TAINT_TAG_MASK;
        }
        (poisoned, taint)
    }

    /// Replace the 7-bit taint tag at `addr` via atomic CAS while strictly preserving `0x80`.
    ///
    /// Returns the previous raw byte.
    #[inline]
    pub fn set_taint_preserving_asan(&self, addr: u64, tag: u8) -> u8 {
        let masked = tag & TAINT_TAG_MASK;
        if masked == 0 && self.get_page(addr >> PAGE_SHIFT).is_none() {
            return 0;
        }
        let page = self.get_or_create_page(addr >> PAGE_SHIFT);
        cas_update(&page[(addr & PAGE_MASK) as usize], |cur| {
            (cur & ASAN_POISON_BIT) | masked
        })
    }

    /// Bitwise-OR `tag & 0x7F` into the taint bits at `addr` via atomic CAS, preserving `0x80`.
    ///
    /// Returns the previous raw byte.
    #[inline]
    pub fn or_taint_preserving_asan(&self, addr: u64, tag: u8) -> u8 {
        let masked = tag & TAINT_TAG_MASK;
        if masked == 0 {
            return self.load_raw(addr);
        }
        let page = self.get_or_create_page(addr >> PAGE_SHIFT);
        cas_update(&page[(addr & PAGE_MASK) as usize], |cur| {
            (cur & ASAN_POISON_BIT) | ((cur & TAINT_TAG_MASK) | masked)
        })
    }

    /// Clear all 7 taint bits at `addr` via atomic CAS, strictly preserving `0x80`.
    #[inline]
    pub fn clear_taint_preserving_asan(&self, addr: u64) -> u8 {
        self.set_taint_preserving_asan(addr, 0)
    }

    /// Set or clear `ASAN_POISON_BIT` (`0x80`) at `addr` via atomic CAS, preserving bits `0..7`.
    ///
    /// Returns the previous raw byte.
    #[inline]
    pub fn set_asan_poison_preserving_taint(&self, addr: u64, poisoned: bool) -> u8 {
        if !poisoned && self.get_page(addr >> PAGE_SHIFT).is_none() {
            return 0;
        }
        let page = self.get_or_create_page(addr >> PAGE_SHIFT);
        cas_update(&page[(addr & PAGE_MASK) as usize], |cur| {
            if poisoned {
                cur | ASAN_POISON_BIT
            } else {
                cur & TAINT_TAG_MASK
            }
        })
    }

    /// Apply [`Self::set_asan_poison_preserving_taint`] across `[addr, addr + len)`.
    pub fn set_poison_range(&self, addr: u64, len: usize, poisoned: bool) {
        for i in 0..len {
            let Some(cur) = addr.checked_add(i as u64) else {
                break;
            };
            let _prev = self.set_asan_poison_preserving_taint(cur, poisoned);
        }
    }

    /// Apply [`Self::set_taint_preserving_asan`] across `[addr, addr + len)`.
    pub fn set_taint_range(&self, addr: u64, len: usize, tag: u8) {
        for i in 0..len {
            let Some(cur) = addr.checked_add(i as u64) else {
                break;
            };
            let _prev = self.set_taint_preserving_asan(cur, tag);
        }
    }

    fn get_page(&self, pfn: u64) -> Option<Arc<[AtomicU8; PAGE_SIZE]>> {
        let stripes = self.stripes.get()?;
        let guard = read_lock(&stripes[asan_taint_stripe_idx(pfn)]);
        guard.get(&pfn).map(Arc::clone)
    }

    /// Capture a sparse snapshot of all non-zero combined `ASan + Taint` 4 KiB pages.
    #[must_use]
    pub fn snapshot(&self) -> std::collections::BTreeMap<u64, Vec<u8>> {
        let mut out = std::collections::BTreeMap::new();
        if let Some(stripes) = self.stripes.get() {
            for lock in stripes.iter() {
                let guard = read_lock(lock);
                for (&pfn, page) in guard.iter() {
                    let mut bytes = vec![0u8; PAGE_SIZE];
                    let mut any = false;
                    for (dst, src) in bytes.iter_mut().zip(page.iter()) {
                        let v = src.load(Ordering::Acquire);
                        *dst = v;
                        any |= v != 0;
                    }
                    if any {
                        let _prev = out.insert(pfn, bytes);
                    }
                }
            }
        }
        out
    }

    /// Restore combined `ASan + Taint` contents from a snapshot captured by [`Self::snapshot`].
    pub fn restore_from(&self, snap: &std::collections::BTreeMap<u64, Vec<u8>>) {
        let stripes = self.stripes.get_or_init(new_stripe_table);
        for lock in stripes.iter() {
            write_lock(lock).clear();
        }
        let mut count = 0u64;
        for (&pfn, bytes) in snap {
            if bytes.len() != PAGE_SIZE {
                continue;
            }
            let vec: Vec<AtomicU8> = bytes.iter().map(|&b| AtomicU8::new(b)).collect();
            let boxed: Box<[AtomicU8; PAGE_SIZE]> = vec
                .into_boxed_slice()
                .try_into()
                .expect("length equals PAGE_SIZE");
            let mut guard = write_lock(&stripes[asan_taint_stripe_idx(pfn)]);
            let _prev = guard.insert(pfn, Arc::from(boxed));
            count += 1;
        }
        self.allocated_pages.store(count, Ordering::Release);
    }

    fn get_or_create_page(&self, pfn: u64) -> Arc<[AtomicU8; PAGE_SIZE]> {
        let stripes = self.stripes.get_or_init(new_stripe_table);
        let lock = &stripes[asan_taint_stripe_idx(pfn)];
        {
            let guard = read_lock(lock);
            if let Some(existing) = guard.get(&pfn) {
                return Arc::clone(existing);
            }
        }
        let mut guard = write_lock(lock);
        Arc::clone(guard.entry(pfn).or_insert_with(|| {
            self.allocated_pages.fetch_add(1, Ordering::Relaxed);
            let vec: Vec<AtomicU8> = (0..PAGE_SIZE).map(|_| AtomicU8::new(0)).collect();
            let boxed: Box<[AtomicU8; PAGE_SIZE]> = vec
                .into_boxed_slice()
                .try_into()
                .expect("length equals PAGE_SIZE");
            Arc::from(boxed)
        }))
    }
}

#[inline]
fn cas_update(cell: &AtomicU8, f: impl Fn(u8) -> u8) -> u8 {
    let mut cur = cell.load(Ordering::Acquire);
    loop {
        let next = f(cur);
        if next == cur {
            return cur;
        }
        match cell.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(prev) => return prev,
            Err(actual) => cur = actual,
        }
    }
}

fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match lock.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match lock.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Compact discriminant stored inside each [`ViolationRecord`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum ViolationCode {
    /// Unspecified or unknown violation.
    #[default]
    Unknown = 0,
    /// ASan heap/stack out-of-bounds access.
    AsanOutOfBounds = 1,
    /// ASan use-after-free access.
    AsanUseAfterFree = 2,
    /// ASan double-free.
    AsanDoubleFree = 3,
    /// ASan invalid-free.
    AsanInvalidFree = 4,
    /// MSan uninitialized read.
    MsanUninit = 5,
    /// Taint reached a registered sink.
    TaintSink = 6,
    /// TSan 4-byte data race.
    DataRace = 7,
    /// UBSan arithmetic/null/alignment violation.
    UndefinedBehavior = 8,
    /// LSan leaked allocation.
    MemoryLeak = 9,
    /// C++ exception handling budget exceeded.
    CxxEhBudget = 10,
    /// Shadow call stack or MTE tag violation.
    ControlOrTag = 11,
}

impl ViolationCode {
    /// Convert a [`SanitizerKind`] into its compact [`ViolationCode`].
    #[must_use]
    pub const fn from_sanitizer(kind: SanitizerKind) -> Self {
        match kind {
            SanitizerKind::MsanUninit => Self::MsanUninit,
            SanitizerKind::AsanOutOfBounds => Self::AsanOutOfBounds,
            SanitizerKind::AsanUseAfterFree => Self::AsanUseAfterFree,
            SanitizerKind::AsanDoubleFree => Self::AsanDoubleFree,
            SanitizerKind::AsanInvalidFree => Self::AsanInvalidFree,
            SanitizerKind::ShadowStackMismatch
            | SanitizerKind::ShadowStackUnderflow
            | SanitizerKind::ShadowStackOverflow
            | SanitizerKind::TagMismatch => Self::ControlOrTag,
        }
    }

    /// Decode a raw discriminant byte.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::AsanOutOfBounds,
            2 => Self::AsanUseAfterFree,
            3 => Self::AsanDoubleFree,
            4 => Self::AsanInvalidFree,
            5 => Self::MsanUninit,
            6 => Self::TaintSink,
            7 => Self::DataRace,
            8 => Self::UndefinedBehavior,
            9 => Self::MemoryLeak,
            10 => Self::CxxEhBudget,
            11 => Self::ControlOrTag,
            _ => Self::Unknown,
        }
    }
}

/// Fixed-size violation event stored inside [`ViolationRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViolationRecord {
    /// Violation classification.
    pub code: ViolationCode,
    /// Guest thread ID (or `0` when single-threaded).
    pub tid: u32,
    /// Guest instruction address where the violation occurred.
    pub pc: u64,
    /// Faulting or offending guest memory/target address.
    pub addr: u64,
    /// Auxiliary subclass/size/errno code.
    pub aux: u32,
    /// Low 7-bit taint tag (or `0`).
    pub taint_tag: u8,
}

#[derive(Debug)]
struct ViolationSlot {
    seq: AtomicU64,
    code: AtomicU8,
    taint_tag: AtomicU8,
    tid: AtomicU32,
    aux: AtomicU32,
    pc: AtomicU64,
    addr: AtomicU64,
}

impl ViolationSlot {
    fn new(index: u64) -> Self {
        Self {
            seq: AtomicU64::new(index),
            code: AtomicU8::new(0),
            taint_tag: AtomicU8::new(0),
            tid: AtomicU32::new(0),
            aux: AtomicU32::new(0),
            pc: AtomicU64::new(0),
            addr: AtomicU64::new(0),
        }
    }
}

/// Bounded lock-free MPMC violation ring buffer (`#![forbid(unsafe_code)]`, drop-newest on full).
#[derive(Debug)]
pub struct ViolationRing {
    slots: Box<[ViolationSlot]>,
    mask: u64,
    enqueue: AtomicU64,
    dequeue: AtomicU64,
    dropped: AtomicU64,
}

impl Default for ViolationRing {
    fn default() -> Self {
        Self::new(DEFAULT_VIOLATION_RING_CAPACITY)
    }
}

impl ViolationRing {
    /// Create a bounded ring buffer with capacity rounded up to a power of two in
    /// `2..=MAX_VIOLATION_RING_CAPACITY`.
    #[must_use]
    pub fn new(requested_capacity: usize) -> Self {
        let cap = requested_capacity
            .clamp(2, MAX_VIOLATION_RING_CAPACITY)
            .next_power_of_two()
            .min(MAX_VIOLATION_RING_CAPACITY);
        let slots: Vec<ViolationSlot> = (0..cap).map(|i| ViolationSlot::new(i as u64)).collect();
        Self {
            slots: slots.into_boxed_slice(),
            mask: (cap as u64) - 1,
            enqueue: AtomicU64::new(0),
            dequeue: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Return the fixed slot capacity of this ring.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Return the cumulative number of records dropped because the ring was full.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Return the approximate number of unread entries currently queued.
    #[must_use]
    pub fn len_approx(&self) -> usize {
        let enq = self.enqueue.load(Ordering::Acquire);
        let deq = self.dequeue.load(Ordering::Acquire);
        enq.saturating_sub(deq).min(self.slots.len() as u64) as usize
    }

    /// Attempt to push `rec` without blocking; returns `false` and increments `dropped()` if full.
    pub fn try_push(&self, rec: ViolationRecord) -> bool {
        let mut pos = self.enqueue.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[(pos & self.mask) as usize];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos) as i64;
            if diff == 0 {
                match self.enqueue.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        slot.code.store(rec.code as u8, Ordering::Relaxed);
                        slot.taint_tag.store(rec.taint_tag, Ordering::Relaxed);
                        slot.tid.store(rec.tid, Ordering::Relaxed);
                        slot.aux.store(rec.aux, Ordering::Relaxed);
                        slot.pc.store(rec.pc, Ordering::Relaxed);
                        slot.addr.store(rec.addr, Ordering::Relaxed);
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return true;
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                return false;
            } else {
                pos = self.enqueue.load(Ordering::Relaxed);
            }
        }
    }

    /// Attempt to pop the oldest queued record without blocking.
    pub fn try_pop(&self) -> Option<ViolationRecord> {
        let mut pos = self.dequeue.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[(pos & self.mask) as usize];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos.wrapping_add(1)) as i64;
            if diff == 0 {
                match self.dequeue.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let rec = ViolationRecord {
                            code: ViolationCode::from_u8(slot.code.load(Ordering::Relaxed)),
                            taint_tag: slot.taint_tag.load(Ordering::Relaxed),
                            tid: slot.tid.load(Ordering::Relaxed),
                            aux: slot.aux.load(Ordering::Relaxed),
                            pc: slot.pc.load(Ordering::Relaxed),
                            addr: slot.addr.load(Ordering::Relaxed),
                        };
                        slot.seq
                            .store(pos.wrapping_add(self.mask + 1), Ordering::Release);
                        return Some(rec);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.dequeue.load(Ordering::Relaxed);
            }
        }
    }

    /// Drain up to `max_items` queued records in FIFO order.
    pub fn drain_up_to(&self, max_items: usize) -> Vec<ViolationRecord> {
        let mut out = Vec::with_capacity(max_items.min(self.slots.len()));
        for _ in 0..max_items {
            let Some(rec) = self.try_pop() else {
                break;
            };
            out.push(rec);
        }
        out
    }
}

/// Topic filter used when subscribing to [`VmiBus`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VmiTopic {
    /// Guest user-mode or supervisor syscall entry/exit.
    GuestSyscall,
    /// Guest memory access fault or watchpoint.
    MemoryFault,
    /// Guest breakpoint hit.
    Breakpoint,
    /// Sanitizer violation recorded.
    Violation,
    /// Guest process exit.
    ProcessExit,
}

/// Payload for [`VmiEvent::GuestSyscall`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VmiGuestSyscall {
    /// Guest process ID.
    pub pid: u32,
    /// Guest thread ID.
    pub tid: u32,
    /// Guest instruction address executing the syscall.
    pub pc: u64,
    /// Raw architecture-specific syscall number.
    pub num: u64,
    /// Up to six raw syscall arguments.
    pub args: [u64; 6],
    /// Return value (`None` on pre-syscall notification, `Some(ret)` on completion).
    pub ret: Option<i64>,
}

/// Event delivered across [`VmiBus`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VmiEvent {
    /// Guest syscall notification.
    GuestSyscall(VmiGuestSyscall),
    /// Guest memory fault at `addr`.
    MemoryFault {
        /// Faulting address.
        addr: Address,
        /// Human-readable fault kind.
        kind: String,
    },
    /// Guest breakpoint hit at `addr`.
    Breakpoint(Address),
    /// Sanitizer violation record.
    Violation(ViolationRecord),
    /// Guest process exit with status code.
    ProcessExit {
        /// Exiting process ID.
        pid: u32,
        /// Exit code.
        code: i32,
    },
}

impl VmiEvent {
    /// Return the [`VmiTopic`] classifying this event.
    #[must_use]
    pub const fn topic(&self) -> VmiTopic {
        match self {
            Self::GuestSyscall(_) => VmiTopic::GuestSyscall,
            Self::MemoryFault { .. } => VmiTopic::MemoryFault,
            Self::Breakpoint(_) => VmiTopic::Breakpoint,
            Self::Violation(_) => VmiTopic::Violation,
            Self::ProcessExit { .. } => VmiTopic::ProcessExit,
        }
    }
}

/// Opaque subscriber handle returned by [`VmiBus::subscribe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VmiSubscriberId(pub u64);

/// Callback invoked synchronously for matching [`VmiEvent`] publications.
pub type VmiCallback = Arc<dyn Fn(&VmiEvent) + Send + Sync>;

struct SubscriberEntry {
    topics: BTreeSet<VmiTopic>,
    callback: VmiCallback,
}

/// Deterministic, thread-safe pub/sub event bus for guest VMI introspection.
#[derive(Clone, Default)]
pub struct VmiBus {
    inner: Arc<RwLock<VmiBusInner>>,
    next_id: Arc<AtomicU64>,
}

#[derive(Default)]
struct VmiBusInner {
    subscribers: BTreeMap<VmiSubscriberId, SubscriberEntry>,
}

impl fmt::Debug for VmiBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VmiBus")
            .field("subscriber_count", &self.subscriber_count())
            .finish()
    }
}

impl VmiBus {
    /// Create an empty [`VmiBus`] with zero subscribers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the number of currently registered subscribers.
    #[must_use]
    pub fn subscriber_count(&self) -> usize {
        read_lock(&self.inner).subscribers.len()
    }

    /// Subscribe `callback` to the given `topics` (empty `topics` subscribes to all topics).
    pub fn subscribe<I>(&self, topics: I, callback: VmiCallback) -> VmiSubscriberId
    where
        I: IntoIterator<Item = VmiTopic>,
    {
        let id = VmiSubscriberId(self.next_id.fetch_add(1, Ordering::Relaxed) + 1);
        let entry = SubscriberEntry {
            topics: topics.into_iter().collect(),
            callback,
        };
        let _prev = write_lock(&self.inner).subscribers.insert(id, entry);
        id
    }

    /// Remove the subscriber identified by `id`, returning `true` if it was present.
    pub fn unsubscribe(&self, id: VmiSubscriberId) -> bool {
        write_lock(&self.inner).subscribers.remove(&id).is_some()
    }

    /// Publish `event` to all matching subscribers in deterministic ascending [`VmiSubscriberId`]
    /// order. Locks are released before invoking callbacks so subscribers may subscribe/unsubscribe
    /// without deadlocking.
    pub fn publish(&self, event: &VmiEvent) {
        let topic = event.topic();
        let targets: Vec<VmiCallback> = {
            let guard = read_lock(&self.inner);
            if guard.subscribers.is_empty() {
                return;
            }
            guard
                .subscribers
                .values()
                .filter(|e| e.topics.is_empty() || e.topics.contains(&topic))
                .map(|e| Arc::clone(&e.callback))
                .collect()
        };
        for cb in targets {
            cb(event);
        }
    }
}

impl crate::linux_user::LinuxUserEnv {
    /// Return the configured runtime guest page size (advertised via `AT_PAGESZ`).
    #[must_use]
    pub const fn page_size(&self) -> u64 {
        self.page_size
    }

    /// Configure runtime guest page size (power of two in `4096..=65536`).
    pub fn set_page_size(&mut self, page_size: u64) -> Result<(), String> {
        if !page_size.is_power_of_two()
            || !(crate::alloc_wire::MIN_RUNTIME_PAGE_SIZE
                ..=crate::alloc_wire::MAX_RUNTIME_PAGE_SIZE)
                .contains(&page_size)
        {
            return Err(format!("invalid page_size {page_size}"));
        }
        self.page_size = page_size;
        Ok(())
    }

    /// Return whether `AT_SECURE` mode is enabled (blocks `AllocPolicy::Preload`).
    #[must_use]
    pub const fn is_secure(&self) -> bool {
        self.secure
    }

    /// Enable or disable `AT_SECURE` mode.
    pub fn set_secure(&mut self, secure: bool) {
        self.secure = secure;
    }

    /// Attach or detach a [`VmiBus`] receiving [`VmiGuestSyscall`] events.
    pub fn set_vmi_bus(&mut self, bus: Option<VmiBus>) {
        self.vmi = bus;
    }
}
