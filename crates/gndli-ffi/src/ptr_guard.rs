//! ABA-immune generational opaque handle table and heap-string pointer registry.
//!
//! This module contains zero `unsafe` code. Handles are encoded as `u64` values:
//! - Bits `0..32`: slot index (`u32`)
//! - Bits `32..60`: generation (`1..=MAX_GEN`, 28 bits; `0` is never valid)
//! - Bits `60..64`: [`HandleKind`] tag (4 bits; `0` is invalid)
//!
//! Freed slots are recycled in strict FIFO order via `VecDeque<u32>` with an
//! incremented generation. When a slot reaches [`MAX_GEN`] and is removed, it is
//! permanently retired instead of wrapping, eliminating ABA reuse, use-after-free,
//! double-free, and cross-kind handle confusion.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::fmt;

/// Opaque 64-bit generational handle passed across the C ABI.
pub type GndliHandle = u64;

/// Sentinel invalid handle value (`0`).
pub const INVALID_HANDLE: GndliHandle = 0;

/// Bit shift of the 28-bit generation field inside [`GndliHandle`].
pub const GEN_SHIFT: u32 = 32;

/// Bit shift of the 4-bit [`HandleKind`] tag inside [`GndliHandle`].
pub const KIND_SHIFT: u32 = 60;

/// Maximum valid generation (`2^28 - 1`). Once removed at this generation, a slot retires forever.
pub const MAX_GEN: u32 = (1 << 28) - 1;

/// Bit mask for the 32-bit slot index field.
const INDEX_MASK: u64 = 0xffff_ffff;

/// Bit mask for the 28-bit generation field (unshifted).
const GEN_MASK: u64 = MAX_GEN as u64;

/// Four-bit discriminant embedded in bits `60..64` of a [`GndliHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum HandleKind {
    /// Unassigned or invalid handle kind (`0`).
    Invalid = 0,
    /// Analysis session handle (`1`).
    Session = 1,
    /// Standalone emulator handle (`2`).
    Emulator = 2,
    /// Emulator snapshot handle (`3`).
    EmuSnapshot = 3,
    /// Multi-chip full-system machine handle (`4`).
    Machine = 4,
    /// Full-system machine snapshot handle (`5`).
    MachineSnapshot = 5,
    /// Multi-chip time-travel debugging session handle (`6`).
    MachineTtd = 6,
    /// Multi-machine deterministic world handle (`7`).
    World = 7,
    /// Full-world snapshot handle (`8`).
    WorldSnapshot = 8,
    /// Per-machine snapshot captured from a world (`9`).
    WorldMachineSnapshot = 9,
    /// Per-chip snapshot captured from a world (`10`).
    WorldChipSnapshot = 10,
    /// Per-cluster snapshot captured from a world (`11`).
    WorldClusterSnapshot = 11,
    /// Standalone Capstone-style disassembler handle (`12`).
    Disassembler = 12,
    /// Standalone Keystone-style two-tier assembler handle (`13`).
    Assembler = 13,
}

impl HandleKind {
    /// Decode a 4-bit tag into a [`HandleKind`], returning [`HandleKind::Invalid`] if unknown.
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits {
            1 => Self::Session,
            2 => Self::Emulator,
            3 => Self::EmuSnapshot,
            4 => Self::Machine,
            5 => Self::MachineSnapshot,
            6 => Self::MachineTtd,
            7 => Self::World,
            8 => Self::WorldSnapshot,
            9 => Self::WorldMachineSnapshot,
            10 => Self::WorldChipSnapshot,
            11 => Self::WorldClusterSnapshot,
            12 => Self::Disassembler,
            13 => Self::Assembler,
            _ => Self::Invalid,
        }
    }

    /// Return the 4-bit numeric tag.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Errors returned when validating, inserting, or removing handles from [`HandleTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandleError {
    /// The handle was `0` (`INVALID_HANDLE`) or the table was configured with `HandleKind::Invalid`.
    InvalidHandle,
    /// The handle's 4-bit kind tag did not match the expected [`HandleKind`].
    WrongKind {
        /// Kind expected by the table.
        expected: HandleKind,
        /// Raw 4-bit tag decoded from the supplied handle.
        actual_tag: u8,
    },
    /// The handle's generation field was `0`, which is never issued.
    InvalidGeneration,
    /// The handle's slot index exceeded the table's allocated slot range.
    OutOfRange,
    /// The slot is currently vacant or its generation has advanced (stale/double-free/ABA).
    StaleHandle,
    /// The slot reached [`MAX_GEN`] and was permanently retired.
    Retired,
    /// The table has reached its maximum addressable slot count (`u32::MAX`).
    TableFull,
}

impl fmt::Display for HandleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => write!(f, "invalid handle (0)"),
            Self::WrongKind {
                expected,
                actual_tag,
            } => write!(
                f,
                "wrong handle kind: expected {:?} ({}), got tag {actual_tag}",
                expected,
                expected.as_u8()
            ),
            Self::InvalidGeneration => write!(f, "invalid handle generation (0)"),
            Self::OutOfRange => write!(f, "handle index out of range"),
            Self::StaleHandle => write!(f, "stale or already-freed handle"),
            Self::Retired => write!(f, "handle slot has been permanently retired"),
            Self::TableFull => write!(f, "handle table capacity exhausted"),
        }
    }
}

impl std::error::Error for HandleError {}

/// Unpacked components of a validated [`GndliHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedHandle {
    /// 32-bit slot index.
    pub index: u32,
    /// 28-bit generation (`1..=MAX_GEN`).
    pub generation: u32,
    /// 4-bit kind tag.
    pub kind: HandleKind,
}

/// Pack `(index, generation, kind)` into a [`GndliHandle`].
#[inline]
pub fn pack_handle(index: u32, generation: u32, kind: HandleKind) -> GndliHandle {
    debug_assert!((1..=MAX_GEN).contains(&generation));
    debug_assert!(kind != HandleKind::Invalid);
    u64::from(index)
        | ((u64::from(generation) & GEN_MASK) << GEN_SHIFT)
        | (u64::from(kind.as_u8()) << KIND_SHIFT)
}

/// Decode `handle` and verify its non-zero sentinel, kind tag, and non-zero generation.
pub fn decode_handle(
    handle: GndliHandle,
    expected_kind: HandleKind,
) -> Result<DecodedHandle, HandleError> {
    if handle == INVALID_HANDLE || expected_kind == HandleKind::Invalid {
        return Err(HandleError::InvalidHandle);
    }
    let tag = ((handle >> KIND_SHIFT) & 0x0f) as u8;
    if tag != expected_kind.as_u8() {
        return Err(HandleError::WrongKind {
            expected: expected_kind,
            actual_tag: tag,
        });
    }
    let generation = ((handle >> GEN_SHIFT) & GEN_MASK) as u32;
    if generation == 0 || generation > MAX_GEN {
        return Err(HandleError::InvalidGeneration);
    }
    let index = (handle & INDEX_MASK) as u32;
    Ok(DecodedHandle {
        index,
        generation,
        kind: expected_kind,
    })
}

enum SlotState<T> {
    Occupied(T),
    Vacant,
    Retired,
}

struct Slot<T> {
    generation: u32,
    state: SlotState<T>,
}

/// ABA-immune generational slab storing values behind opaque [`GndliHandle`]s.
pub struct HandleTable<T> {
    kind: HandleKind,
    slots: Vec<Slot<T>>,
    free_list: VecDeque<u32>,
    live_count: usize,
    retired_count: usize,
}

impl<T> HandleTable<T> {
    /// Create a new empty handle table issuing handles tagged with `kind`.
    pub const fn new(kind: HandleKind) -> Self {
        Self {
            kind,
            slots: Vec::new(),
            free_list: VecDeque::new(),
            live_count: 0,
            retired_count: 0,
        }
    }

    /// Return the [`HandleKind`] tag assigned to handles issued by this table.
    #[inline]
    pub const fn kind(&self) -> HandleKind {
        self.kind
    }

    /// Return the number of currently occupied (live) handles.
    #[inline]
    pub const fn len(&self) -> usize {
        self.live_count
    }

    /// Return `true` if there are no currently occupied handles.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Return the number of slots permanently retired after reaching [`MAX_GEN`].
    #[inline]
    pub const fn retired_count(&self) -> usize {
        self.retired_count
    }

    /// Insert `value` and return its newly minted [`GndliHandle`].
    ///
    /// Reuses the oldest vacant slot (FIFO) when available; otherwise appends a
    /// new slot at generation `1`.
    pub fn insert(&mut self, value: T) -> Result<GndliHandle, HandleError> {
        if self.kind == HandleKind::Invalid {
            return Err(HandleError::InvalidHandle);
        }
        while let Some(idx) = self.free_list.pop_front() {
            let slot = match self.slots.get_mut(idx as usize) {
                Some(s) => s,
                None => continue,
            };
            if matches!(slot.state, SlotState::Vacant)
                && slot.generation >= 1
                && slot.generation <= MAX_GEN
            {
                slot.state = SlotState::Occupied(value);
                self.live_count += 1;
                return Ok(pack_handle(idx, slot.generation, self.kind));
            }
        }
        if self.slots.len() >= u32::MAX as usize {
            return Err(HandleError::TableFull);
        }
        let idx = match u32::try_from(self.slots.len()) {
            Ok(i) => i,
            Err(_overflow) => return Err(HandleError::TableFull),
        };
        self.slots.push(Slot {
            generation: 1,
            state: SlotState::Occupied(value),
        });
        self.live_count += 1;
        Ok(pack_handle(idx, 1, self.kind))
    }

    /// Return a shared reference to the value addressed by `handle`.
    pub fn get(&self, handle: GndliHandle) -> Result<&T, HandleError> {
        let decoded = decode_handle(handle, self.kind)?;
        let slot = self
            .slots
            .get(decoded.index as usize)
            .ok_or(HandleError::OutOfRange)?;
        match &slot.state {
            SlotState::Retired => Err(HandleError::Retired),
            SlotState::Vacant => Err(HandleError::StaleHandle),
            SlotState::Occupied(val) => {
                if slot.generation == decoded.generation {
                    Ok(val)
                } else {
                    Err(HandleError::StaleHandle)
                }
            }
        }
    }

    /// Return a mutable reference to the value addressed by `handle`.
    pub fn get_mut(&mut self, handle: GndliHandle) -> Result<&mut T, HandleError> {
        let decoded = decode_handle(handle, self.kind)?;
        let slot = self
            .slots
            .get_mut(decoded.index as usize)
            .ok_or(HandleError::OutOfRange)?;
        match &mut slot.state {
            SlotState::Retired => Err(HandleError::Retired),
            SlotState::Vacant => Err(HandleError::StaleHandle),
            SlotState::Occupied(val) => {
                if slot.generation == decoded.generation {
                    Ok(val)
                } else {
                    Err(HandleError::StaleHandle)
                }
            }
        }
    }

    /// Remove and return the value addressed by `handle`.
    ///
    /// If the slot's generation is below [`MAX_GEN`], its generation increments
    /// by `1` and its index is pushed to the back of the FIFO free list. If it
    /// is at [`MAX_GEN`], the slot is permanently retired.
    pub fn remove(&mut self, handle: GndliHandle) -> Result<T, HandleError> {
        let decoded = decode_handle(handle, self.kind)?;
        let slot = self
            .slots
            .get_mut(decoded.index as usize)
            .ok_or(HandleError::OutOfRange)?;
        match &slot.state {
            SlotState::Retired => return Err(HandleError::Retired),
            SlotState::Vacant => return Err(HandleError::StaleHandle),
            SlotState::Occupied(_val) => {
                if slot.generation != decoded.generation {
                    return Err(HandleError::StaleHandle);
                }
            }
        }
        let next_state = if slot.generation >= MAX_GEN {
            SlotState::Retired
        } else {
            SlotState::Vacant
        };
        let prev = std::mem::replace(&mut slot.state, next_state);
        self.live_count -= 1;
        if slot.generation >= MAX_GEN {
            self.retired_count += 1;
        } else {
            slot.generation += 1;
            self.free_list.push_back(decoded.index);
        }
        match prev {
            SlotState::Occupied(val) => Ok(val),
            SlotState::Vacant | SlotState::Retired => Err(HandleError::StaleHandle),
        }
    }

    #[cfg(test)]
    fn force_generation_for_test(&mut self, handle: GndliHandle, new_gen: u32) -> GndliHandle {
        let decoded = decode_handle(handle, self.kind).expect("valid handle for test");
        assert!((1..=MAX_GEN).contains(&new_gen));
        let slot = &mut self.slots[decoded.index as usize];
        slot.generation = new_gen;
        pack_handle(decoded.index, new_gen, self.kind)
    }
}

/// Registry of live heap-allocated C string addresses for double-free- and
/// foreign-pointer-safe `gndli_string_free`.
#[derive(Debug, Default)]
pub struct StringRegistry {
    live: BTreeSet<usize>,
}

impl StringRegistry {
    /// Create an empty string address registry.
    pub const fn new() -> Self {
        Self {
            live: BTreeSet::new(),
        }
    }

    /// Record a freshly allocated non-zero string address.
    ///
    /// Returns `false` if `addr` is `0` or was already registered.
    pub fn register(&mut self, addr: usize) -> bool {
        if addr == 0 {
            return false;
        }
        self.live.insert(addr)
    }

    /// Remove and validate `addr`.
    ///
    /// Returns `true` strictly if `addr` was currently registered, so callers
    /// must only reclaim the underlying allocation when this returns `true`.
    pub fn unregister(&mut self, addr: usize) -> bool {
        if addr == 0 {
            return false;
        }
        self.live.remove(&addr)
    }

    /// Return `true` if `addr` is currently tracked as live.
    pub fn contains(&self, addr: usize) -> bool {
        addr != 0 && self.live.contains(&addr)
    }

    /// Return the number of currently tracked live string allocations.
    pub fn len(&self) -> usize {
        self.live.len()
    }

    /// Return `true` if no string allocations are currently tracked.
    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_get_mut_remove_roundtrip() {
        let mut tbl: HandleTable<u32> = HandleTable::new(HandleKind::Session);
        assert!(tbl.is_empty());
        assert_eq!(tbl.len(), 0);
        assert_eq!(tbl.retired_count(), 0);

        let h1 = tbl.insert(10).expect("insert h1");
        let h2 = tbl.insert(20).expect("insert h2");
        assert_ne!(h1, INVALID_HANDLE);
        assert_ne!(h1, h2);
        assert_eq!(tbl.len(), 2);
        assert_eq!(*tbl.get(h1).expect("get h1"), 10);
        assert_eq!(*tbl.get(h2).expect("get h2"), 20);

        *tbl.get_mut(h1).expect("get_mut h1") = 15;
        assert_eq!(*tbl.get(h1).expect("get h1 updated"), 15);

        assert_eq!(tbl.remove(h1).expect("remove h1"), 15);
        assert_eq!(tbl.len(), 1);
        assert_eq!(tbl.get(h1), Err(HandleError::StaleHandle));
        assert_eq!(tbl.remove(h1), Err(HandleError::StaleHandle));

        assert_eq!(tbl.remove(h2).expect("remove h2"), 20);
        assert!(tbl.is_empty());
    }

    #[test]
    fn aba_generation_bump_and_stale_rejected() {
        let mut tbl: HandleTable<&str> = HandleTable::new(HandleKind::Session);
        let h_a = tbl.insert("alpha").expect("insert alpha");
        let d_a = decode_handle(h_a, HandleKind::Session).expect("decode a");
        assert_eq!(d_a.index, 0);
        assert_eq!(d_a.generation, 1);

        assert_eq!(tbl.remove(h_a).expect("remove alpha"), "alpha");
        // Guessing the next generation while vacant must still fail.
        let speculative = pack_handle(0, 2, HandleKind::Session);
        assert_eq!(tbl.get(speculative), Err(HandleError::StaleHandle));

        let h_b = tbl.insert("beta").expect("insert beta");
        let d_b = decode_handle(h_b, HandleKind::Session).expect("decode b");
        assert_eq!(d_b.index, 0);
        assert_eq!(d_b.generation, 2);
        assert_ne!(h_a, h_b);

        assert_eq!(tbl.get(h_a), Err(HandleError::StaleHandle));
        assert_eq!(tbl.get_mut(h_a), Err(HandleError::StaleHandle));
        assert_eq!(tbl.remove(h_a), Err(HandleError::StaleHandle));
        assert_eq!(*tbl.get(h_b).expect("get beta"), "beta");
    }

    #[test]
    fn fifo_slot_recycling_order() {
        let mut tbl: HandleTable<usize> = HandleTable::new(HandleKind::Session);
        let h0 = tbl.insert(0).expect("insert 0");
        let h1 = tbl.insert(1).expect("insert 1");
        let h2 = tbl.insert(2).expect("insert 2");

        assert_eq!(tbl.remove(h1).expect("rm 1"), 1);
        assert_eq!(tbl.remove(h0).expect("rm 0"), 0);
        assert_eq!(tbl.remove(h2).expect("rm 2"), 2);

        let r0 = tbl.insert(10).expect("reinsert 0");
        let r1 = tbl.insert(11).expect("reinsert 1");
        let r2 = tbl.insert(12).expect("reinsert 2");
        assert_eq!(decode_handle(r0, HandleKind::Session).expect("d").index, 1);
        assert_eq!(decode_handle(r1, HandleKind::Session).expect("d").index, 0);
        assert_eq!(decode_handle(r2, HandleKind::Session).expect("d").index, 2);
    }

    #[test]
    fn rejects_zero_max_wrong_kind_zero_gen_and_oob() {
        let mut tbl: HandleTable<u8> = HandleTable::new(HandleKind::Session);
        assert_eq!(tbl.get(INVALID_HANDLE), Err(HandleError::InvalidHandle));
        assert_eq!(tbl.remove(INVALID_HANDLE), Err(HandleError::InvalidHandle));

        assert_eq!(
            tbl.get(u64::MAX),
            Err(HandleError::WrongKind {
                expected: HandleKind::Session,
                actual_tag: 0x0f,
            })
        );

        let wrong_tag = (1u64 << GEN_SHIFT) | (2u64 << KIND_SHIFT);
        assert_eq!(
            tbl.get(wrong_tag),
            Err(HandleError::WrongKind {
                expected: HandleKind::Session,
                actual_tag: 2,
            })
        );

        let zero_tag = 1u64 << GEN_SHIFT;
        assert_eq!(
            tbl.get(zero_tag),
            Err(HandleError::WrongKind {
                expected: HandleKind::Session,
                actual_tag: 0,
            })
        );

        let zero_gen = u64::from(HandleKind::Session.as_u8()) << KIND_SHIFT;
        assert_eq!(tbl.get(zero_gen), Err(HandleError::InvalidGeneration));

        let oob = pack_handle(42, 1, HandleKind::Session);
        assert_eq!(tbl.get(oob), Err(HandleError::OutOfRange));
        assert_eq!(tbl.remove(oob), Err(HandleError::OutOfRange));

        let mut invalid_tbl: HandleTable<u8> = HandleTable::new(HandleKind::Invalid);
        assert_eq!(invalid_tbl.insert(1), Err(HandleError::InvalidHandle));
        assert_eq!(HandleKind::from_bits(0), HandleKind::Invalid);
        assert_eq!(HandleKind::from_bits(1), HandleKind::Session);
        assert_eq!(HandleKind::from_bits(7), HandleKind::World);
        assert_eq!(HandleKind::from_bits(8), HandleKind::WorldSnapshot);
        assert_eq!(HandleKind::from_bits(9), HandleKind::WorldMachineSnapshot);
        assert_eq!(HandleKind::from_bits(10), HandleKind::WorldChipSnapshot);
        assert_eq!(HandleKind::from_bits(11), HandleKind::WorldClusterSnapshot);
        assert_eq!(HandleKind::from_bits(12), HandleKind::Disassembler);
        assert_eq!(HandleKind::from_bits(13), HandleKind::Assembler);
        assert_eq!(HandleKind::from_bits(14), HandleKind::Invalid);
    }

    #[test]
    fn max_gen_permanent_retirement_no_wrap() {
        let mut tbl: HandleTable<&str> = HandleTable::new(HandleKind::Session);
        let h = tbl.insert("first").expect("insert");
        let h_penultimate = tbl.force_generation_for_test(h, MAX_GEN - 1);
        assert_eq!(
            tbl.remove(h_penultimate).expect("remove MAX_GEN-1"),
            "first"
        );
        assert_eq!(tbl.retired_count(), 0);

        let h_last = tbl.insert("last").expect("reinsert at MAX_GEN");
        let d_last = decode_handle(h_last, HandleKind::Session).expect("decode last");
        assert_eq!(d_last.index, 0);
        assert_eq!(d_last.generation, MAX_GEN);

        assert_eq!(tbl.remove(h_last).expect("remove MAX_GEN"), "last");
        assert_eq!(tbl.retired_count(), 1);
        assert_eq!(tbl.len(), 0);
        assert_eq!(tbl.get(h_last), Err(HandleError::Retired));
        assert_eq!(tbl.get(h), Err(HandleError::Retired));
        assert_eq!(tbl.remove(h_last), Err(HandleError::Retired));
        let wrapped = pack_handle(0, 1, HandleKind::Session);
        assert_eq!(tbl.get(wrapped), Err(HandleError::Retired));

        let h_fresh = tbl.insert("fresh").expect("insert fresh slot");
        let d_fresh = decode_handle(h_fresh, HandleKind::Session).expect("decode fresh");
        assert_eq!(d_fresh.index, 1);
        assert_eq!(d_fresh.generation, 1);
        assert_eq!(tbl.retired_count(), 1);
    }

    #[test]
    fn string_registry_rejects_zero_double_and_foreign() {
        let mut reg = StringRegistry::new();
        assert!(reg.is_empty());
        assert!(!reg.register(0));
        assert!(!reg.unregister(0));
        assert!(!reg.unregister(0x1000));

        assert!(reg.register(0x1000));
        assert!(!reg.register(0x1000));
        assert!(reg.contains(0x1000));
        assert_eq!(reg.len(), 1);

        assert!(reg.unregister(0x1000));
        assert!(!reg.unregister(0x1000));
        assert!(!reg.contains(0x1000));
        assert!(reg.is_empty());
    }
}
