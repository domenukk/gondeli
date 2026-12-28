//! SMP synchronization primitives: [`DomainSlotTable`], [`AtomicExclusiveMonitor`], and
//! [`MttcgCoordinator`].

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{AlignedVpn, MmuMode};
use serde::{Deserialize, Serialize};

use crate::error::SysError;

/// Default number of resident guest slots in [`DomainSlotTable`].
pub const DEFAULT_DOMAIN_SLOTS: usize = 8;

/// Default number of lock-free reservation stripes in [`AtomicExclusiveMonitor`].
pub const DEFAULT_MONITOR_STRIPES: usize = 256;

/// Default reservation granule size in bytes (64-byte cache line).
pub const EXCLUSIVE_GRANULE_BYTES: u64 = 64;

const NO_OWNER: u16 = u16::MAX;
const GEN_MASK: u64 = (1u64 << 48) - 1;

/// Key identifying a resident guest/hypervisor translation context inside [`DomainSlotTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DomainSlotKey {
    /// Virtual Machine ID (`VMID`, `0` for host/non-virtualized).
    pub vmid: u16,
    /// Address Space ID (`ASID` / `PCID`).
    pub asid: u16,
    /// Active [`MmuMode`] (`0..16`).
    pub mode: MmuMode,
    /// Translation table root register value (`TTBR`/`VTTBR`/`CR3`/`satp`).
    pub ttbr_or_root: u64,
}

/// Residency entry occupying one slot in [`DomainSlotTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainSlotEntry {
    /// Zero-based slot index.
    pub slot: usize,
    /// Resident domain key.
    pub key: DomainSlotKey,
    /// Monotonic LRU sequence number of the most recent switch into this slot.
    pub last_used_seq: u64,
}

/// Outcome of [`DomainSlotTable::switch_to`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainSwitchOutcome {
    /// Domain was already resident in `slot` (zero TLB/slot flush required).
    Hit {
        /// Resident slot index.
        slot: usize,
    },
    /// Domain was installed into `slot`, optionally evicting the LRU prior entry.
    Installed {
        /// Newly assigned slot index.
        slot: usize,
        /// Evicted domain key when all slots were occupied.
        evicted: Option<DomainSlotKey>,
    },
}

/// Fixed-slot `EL2 <-> EL1` / `VMID` residency cache for zero-flush context switching.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainSlotTable {
    slots: Vec<Option<DomainSlotEntry>>,
    active_slot: Option<usize>,
    access_seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for DomainSlotTable {
    fn default() -> Self {
        Self::new(DEFAULT_DOMAIN_SLOTS)
    }
}

impl DomainSlotTable {
    /// Construct a [`DomainSlotTable`] with `capacity` fixed slots (clamped to `>= 1`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: vec![None; cap],
            active_slot: None,
            access_seq: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Switch the active domain to `key`, reusing an existing resident slot with zero flush
    /// when present or evicting the deterministic least-recently-used slot on a miss.
    pub fn switch_to(&mut self, key: DomainSlotKey) -> DomainSwitchOutcome {
        self.access_seq = self.access_seq.saturating_add(1);
        let seq = self.access_seq;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = slot
                && entry.key == key
            {
                entry.last_used_seq = seq;
                self.active_slot = Some(idx);
                self.hits = self.hits.saturating_add(1);
                return DomainSwitchOutcome::Hit { slot: idx };
            }
        }
        self.misses = self.misses.saturating_add(1);
        if let Some(empty_idx) = self.slots.iter().position(Option::is_none) {
            self.slots[empty_idx] = Some(DomainSlotEntry {
                slot: empty_idx,
                key,
                last_used_seq: seq,
            });
            self.active_slot = Some(empty_idx);
            return DomainSwitchOutcome::Installed {
                slot: empty_idx,
                evicted: None,
            };
        }
        let mut victim_idx = 0usize;
        let mut oldest_seq = u64::MAX;
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot
                && entry.last_used_seq < oldest_seq
            {
                oldest_seq = entry.last_used_seq;
                victim_idx = idx;
            }
        }
        let evicted = self.slots[victim_idx].map(|e| e.key);
        self.slots[victim_idx] = Some(DomainSlotEntry {
            slot: victim_idx,
            key,
            last_used_seq: seq,
        });
        self.active_slot = Some(victim_idx);
        self.evictions = self.evictions.saturating_add(1);
        DomainSwitchOutcome::Installed {
            slot: victim_idx,
            evicted,
        }
    }

    /// Evict every resident slot whose `vmid` matches, returning the count removed.
    pub fn invalidate_vmid(&mut self, vmid: u16) -> usize {
        self.invalidate_where(|k| k.vmid == vmid)
    }

    /// Evict every resident slot whose `mode` matches, returning the count removed.
    pub fn invalidate_mode(&mut self, mode: MmuMode) -> usize {
        self.invalidate_where(|k| k.mode == mode)
    }

    /// Evict every resident slot and clear the active slot.
    pub fn flush_all(&mut self) {
        self.slots.fill(None);
        self.active_slot = None;
    }

    fn invalidate_where(&mut self, pred: impl Fn(&DomainSlotKey) -> bool) -> usize {
        let mut removed = 0usize;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = slot
                && pred(&entry.key)
            {
                *slot = None;
                removed += 1;
                if self.active_slot == Some(idx) {
                    self.active_slot = None;
                }
            }
        }
        removed
    }

    /// Return the currently active slot index, if any.
    #[must_use]
    pub const fn active_slot(&self) -> Option<usize> {
        self.active_slot
    }

    /// Borrow the currently active entry, if any.
    #[must_use]
    pub fn active_entry(&self) -> Option<&DomainSlotEntry> {
        let idx = self.active_slot?;
        self.slots.get(idx)?.as_ref()
    }

    /// Return total fixed slot capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Return the number of currently occupied slots.
    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Return total zero-flush cache hits.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Return total cache misses (installs).
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Return total LRU evictions.
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }
}

/// Token returned by [`AtomicExclusiveMonitor::reserve`] identifying an LL/SC reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExclusiveToken {
    /// Reserving vCPU identifier (`0..u16::MAX`).
    pub vcpu: u16,
    /// Granule-aligned physical address (`addr & !(granule - 1)`).
    pub granule: u64,
    /// Requested access width in bytes (`1`, `2`, `4`, or `8`).
    pub width: u8,
    /// Monotonic 48-bit generation observed when the reservation was acquired.
    pub generation: u64,
}

#[derive(Debug)]
struct ExclusiveStripe {
    /// Packed `(generation_48 << 16) | owner_u16` (`NO_OWNER = 0xffff`).
    owner_gen: AtomicU64,
    /// Granule-aligned address last installed into this stripe.
    tag: AtomicU64,
}

impl ExclusiveStripe {
    fn new() -> Self {
        Self {
            owner_gen: AtomicU64::new(u64::from(NO_OWNER)),
            tag: AtomicU64::new(0),
        }
    }
}

/// Lock-free, `#![forbid(unsafe_code)]` global exclusive monitor (`LDXR`/`STXR`, `LR`/`SC`)
/// using striped `AtomicU64` generation counters plus 1/2/4/8-byte host-atomic subword CAS.
#[derive(Debug)]
pub struct AtomicExclusiveMonitor {
    stripes: Box<[ExclusiveStripe]>,
    granule: u64,
}

impl Default for AtomicExclusiveMonitor {
    fn default() -> Self {
        Self::new(DEFAULT_MONITOR_STRIPES, EXCLUSIVE_GRANULE_BYTES)
    }
}

impl AtomicExclusiveMonitor {
    /// Construct an [`AtomicExclusiveMonitor`] with `num_stripes` (rounded up to a power of two)
    /// and `granule` bytes (rounded up to a power of two).
    #[must_use]
    pub fn new(num_stripes: usize, granule: u64) -> Self {
        let count = num_stripes.max(1).next_power_of_two();
        let gran = granule.max(8).next_power_of_two();
        let stripes: Vec<ExclusiveStripe> = (0..count).map(|_| ExclusiveStripe::new()).collect();
        Self {
            stripes: stripes.into_boxed_slice(),
            granule: gran,
        }
    }

    /// Return the reservation granule size in bytes.
    #[must_use]
    pub const fn granule(&self) -> u64 {
        self.granule
    }

    /// Return the number of lock-free reservation stripes.
    #[must_use]
    pub fn stripe_count(&self) -> usize {
        self.stripes.len()
    }

    fn stripe_for(&self, addr: u64) -> (&ExclusiveStripe, u64) {
        let granule = addr & !(self.granule - 1);
        let shift = self.granule.trailing_zeros();
        let mixed = (granule >> shift).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx = ((mixed ^ (mixed >> 32)) as usize) & (self.stripes.len() - 1);
        (&self.stripes[idx], granule)
    }

    /// Acquire an exclusive reservation for `(vcpu, addr, width)` (`width` in `{1, 2, 4, 8}`).
    ///
    /// Invalidates any prior reservation on the same stripe by monotonically advancing the
    /// 48-bit generation counter (preventing ABA races).
    pub fn reserve(&self, vcpu: u16, addr: u64, width: u8) -> Result<ExclusiveToken, SysError> {
        validate_cas_width(width)?;
        if vcpu == NO_OWNER {
            return Err(SysError::InvalidConfig(
                "vCPU id 0xffff is reserved as sentinel".to_string(),
            ));
        }
        let (stripe, granule) = self.stripe_for(addr);
        loop {
            let cur = stripe.owner_gen.load(Ordering::Acquire);
            let next_gen = ((cur >> 16).wrapping_add(1)) & GEN_MASK;
            let next = (next_gen << 16) | u64::from(vcpu);
            stripe.tag.store(granule, Ordering::Relaxed);
            if stripe
                .owner_gen
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(ExclusiveToken {
                    vcpu,
                    granule,
                    width,
                    generation: next_gen,
                });
            }
        }
    }

    /// Attempt to consume `token` atomically, returning `true` iff no conflicting reservation
    /// or invalidation occurred since [`Self::reserve`].
    pub fn store_exclusive(&self, token: ExclusiveToken) -> Result<bool, SysError> {
        validate_cas_width(token.width)?;
        let (stripe, granule) = self.stripe_for(token.granule);
        if granule != token.granule {
            return Ok(false);
        }
        let expected = ((token.generation & GEN_MASK) << 16) | u64::from(token.vcpu);
        if stripe.tag.load(Ordering::Acquire) != granule {
            return Ok(false);
        }
        let next_gen = ((token.generation).wrapping_add(1)) & GEN_MASK;
        let cleared = (next_gen << 16) | u64::from(NO_OWNER);
        let ok = stripe
            .owner_gen
            .compare_exchange(expected, cleared, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if !ok {
            return Ok(false);
        }
        // Re-check tag after CAS: under a concurrent cross-address stripe collision we fail
        // conservatively (spurious LL/SC failure) rather than risk a false success.
        Ok(stripe.tag.load(Ordering::Acquire) == granule)
    }

    /// Perform a reservation-checked 1/2/4/8-byte host-atomic CAS on `slot` at `byte_offset`.
    ///
    /// Returns `(true, old_value)` iff `token` was still valid AND the subword equaled `expected`.
    pub fn store_exclusive_cas(
        &self,
        token: ExclusiveToken,
        slot: &AtomicU64,
        byte_offset: usize,
        expected: u64,
        desired: u64,
    ) -> Result<(bool, u64), SysError> {
        validate_subword(byte_offset, token.width)?;
        if !self.store_exclusive(token)? {
            let cur = extract_subword(slot.load(Ordering::Acquire), byte_offset, token.width);
            return Ok((false, cur));
        }
        Self::cas_subword(slot, byte_offset, token.width, expected, desired)
    }

    /// Perform a lock-free 1/2/4/8-byte host-atomic compare-and-swap on an `AtomicU64` word.
    ///
    /// Returns `(true, old_value)` when `old_value == expected` and `desired` was stored, or
    /// `(false, observed)` otherwise.
    pub fn cas_subword(
        slot: &AtomicU64,
        byte_offset: usize,
        width: u8,
        expected: u64,
        desired: u64,
    ) -> Result<(bool, u64), SysError> {
        validate_subword(byte_offset, width)?;
        let shift = (byte_offset as u32) * 8;
        let mask = width_mask(width);
        let exp_masked = expected & mask;
        let des_masked = desired & mask;
        let word_mask = mask << shift;
        loop {
            let cur = slot.load(Ordering::Acquire);
            let old_sub = (cur >> shift) & mask;
            if old_sub != exp_masked {
                return Ok((false, old_sub));
            }
            let next = (cur & !word_mask) | (des_masked << shift);
            if slot
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((true, old_sub));
            }
        }
    }

    /// Invalidate any active reservation covering `addr` (invoked on plain stores).
    pub fn invalidate_addr(&self, addr: u64) {
        let (stripe, _granule) = self.stripe_for(addr);
        loop {
            let cur = stripe.owner_gen.load(Ordering::Acquire);
            let owner = (cur & 0xffff) as u16;
            if owner == NO_OWNER {
                return;
            }
            let next_gen = ((cur >> 16).wrapping_add(1)) & GEN_MASK;
            let cleared = (next_gen << 16) | u64::from(NO_OWNER);
            if stripe
                .owner_gen
                .compare_exchange_weak(cur, cleared, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
        }
    }

    /// Clear all reservations across every stripe (preserving monotonic generation counters).
    pub fn clear_all(&self) {
        for stripe in &self.stripes {
            loop {
                let cur = stripe.owner_gen.load(Ordering::Acquire);
                let next_gen = ((cur >> 16).wrapping_add(1)) & GEN_MASK;
                let cleared = (next_gen << 16) | u64::from(NO_OWNER);
                if stripe
                    .owner_gen
                    .compare_exchange_weak(cur, cleared, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            }
        }
    }
}

fn validate_cas_width(width: u8) -> Result<(), SysError> {
    if matches!(width, 1 | 2 | 4 | 8) {
        Ok(())
    } else {
        Err(SysError::InvalidConfig(format!(
            "exclusive CAS width must be 1, 2, 4, or 8 bytes, got {width}"
        )))
    }
}

fn validate_subword(byte_offset: usize, width: u8) -> Result<(), SysError> {
    validate_cas_width(width)?;
    if byte_offset.saturating_add(usize::from(width)) <= 8 {
        Ok(())
    } else {
        Err(SysError::InvalidConfig(format!(
            "subword access offset {byte_offset} + width {width} exceeds 8 bytes"
        )))
    }
}

const fn width_mask(width: u8) -> u64 {
    match width {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

const fn extract_subword(word: u64, byte_offset: usize, width: u8) -> u64 {
    (word >> ((byte_offset as u32) * 8)) & width_mask(width)
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct CoordinatorState {
    sync_core_registered: BTreeSet<u32>,
    online_vcpus: BTreeSet<u32>,
    last_shootdown: Option<(AlignedVpn, Option<MmuMode>)>,
}

/// Multi-threaded / multi-vCPU synchronization coordinator (`P1-2` / `G18`).
///
/// Tracks `sync_core` pre-registration (required before bringing any secondary vCPU online via
/// `PSCI_CPU_ON`, `SBI_HSM_HART_START`, or LAPIC `SIPI`), TLB shootdown epochs, and the shared
/// lock-free [`AtomicExclusiveMonitor`].
#[derive(Debug)]
pub struct MttcgCoordinator {
    state: Mutex<CoordinatorState>,
    shootdown_epoch: AtomicU64,
    monitor: AtomicExclusiveMonitor,
}

impl Default for MttcgCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl MttcgCoordinator {
    /// Construct a fresh coordinator with default exclusive monitor dimensions.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(CoordinatorState::default()),
            shootdown_epoch: AtomicU64::new(0),
            monitor: AtomicExclusiveMonitor::default(),
        }
    }

    /// Pre-register `vcpu_id` for `SYNC_CORE` cross-modifying-code/TLB barriers before startup.
    pub fn preregister_sync_core(&self, vcpu_id: u32) -> Result<(), SysError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| SysError::InvalidConfig("MttcgCoordinator mutex poisoned".to_string()))?;
        let _ins = guard.sync_core_registered.insert(vcpu_id);
        Ok(())
    }

    /// Return `true` if `vcpu_id` has been pre-registered via [`Self::preregister_sync_core`].
    #[must_use]
    pub fn is_sync_core_registered(&self, vcpu_id: u32) -> bool {
        match self.state.lock() {
            Ok(g) => g.sync_core_registered.contains(&vcpu_id),
            Err(_poisoned) => false,
        }
    }

    /// Mark `vcpu_id` online, failing closed unless [`Self::preregister_sync_core`] was called.
    pub fn mark_online(&self, vcpu_id: u32) -> Result<(), SysError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| SysError::InvalidConfig("MttcgCoordinator mutex poisoned".to_string()))?;
        if !guard.sync_core_registered.contains(&vcpu_id) {
            return Err(SysError::InvalidConfig(format!(
                "vCPU {vcpu_id} cannot go online before preregister_sync_core"
            )));
        }
        let _ins = guard.online_vcpus.insert(vcpu_id);
        Ok(())
    }

    /// Mark `vcpu_id` offline.
    pub fn mark_offline(&self, vcpu_id: u32) {
        if let Ok(mut g) = self.state.lock() {
            let _rem = g.online_vcpus.remove(&vcpu_id);
        }
    }

    /// Return `true` if `vcpu_id` is currently online.
    #[must_use]
    pub fn is_online(&self, vcpu_id: u32) -> bool {
        match self.state.lock() {
            Ok(g) => g.online_vcpus.contains(&vcpu_id),
            Err(_poisoned) => false,
        }
    }

    /// Return the count of currently online vCPUs.
    #[must_use]
    pub fn online_count(&self) -> usize {
        match self.state.lock() {
            Ok(g) => g.online_vcpus.len(),
            Err(_poisoned) => 0,
        }
    }

    /// Record a broadcast TLB shootdown for `vpn` (optionally scoped to `mode`) and return the
    /// incremented monotonic shootdown epoch.
    pub fn record_shootdown(&self, vpn: AlignedVpn, mode: Option<MmuMode>) -> u64 {
        if let Ok(mut g) = self.state.lock() {
            g.last_shootdown = Some((vpn, mode));
        }
        self.shootdown_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Return the current monotonic TLB shootdown epoch.
    #[must_use]
    pub fn shootdown_epoch(&self) -> u64 {
        self.shootdown_epoch.load(Ordering::Acquire)
    }

    /// Borrow the shared lock-free [`AtomicExclusiveMonitor`].
    #[must_use]
    pub const fn monitor(&self) -> &AtomicExclusiveMonitor {
        &self.monitor
    }

    /// Serialize coordinator membership and shootdown epoch.
    pub fn snapshot(&self) -> Result<Vec<u8>, SysError> {
        let state = self
            .state
            .lock()
            .map_err(|_| SysError::Snapshot("MttcgCoordinator mutex poisoned".to_string()))?
            .clone();
        let epoch = self.shootdown_epoch();
        postcard::to_allocvec(&(state, epoch)).map_err(|e| SysError::Snapshot(e.to_string()))
    }

    /// Restore coordinator membership and shootdown epoch.
    pub fn restore(&self, data: &[u8]) -> Result<(), SysError> {
        let ((state, epoch), trailing): ((CoordinatorState, u64), &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| SysError::Snapshot(e.to_string()))?;
        if !trailing.is_empty() {
            return Err(SysError::Snapshot(
                "trailing bytes in MttcgCoordinator snapshot".to_string(),
            ));
        }
        if let Some((vpn, mode)) = state.last_shootdown {
            if !vpn.is_aligned() {
                return Err(SysError::Snapshot(format!(
                    "unaligned shootdown VPN {:#x} in MttcgCoordinator snapshot",
                    vpn.as_va()
                )));
            }
            if let Some(m) = mode
                && !m.is_valid()
            {
                return Err(SysError::Snapshot(format!(
                    "invalid shootdown MmuMode {} in MttcgCoordinator snapshot",
                    m.raw()
                )));
            }
        }
        let mut guard = self
            .state
            .lock()
            .map_err(|_| SysError::Snapshot("MttcgCoordinator mutex poisoned".to_string()))?;
        *guard = state;
        self.shootdown_epoch.store(epoch, Ordering::Release);
        self.monitor.clear_all();
        Ok(())
    }
}
