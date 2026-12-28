//! Transactional single-source-of-truth [`ProgramDb`] and immutable [`ProgramView`].

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::entities::{
    Annotation, CallFixupRef, ContextPaint, Function, IndirectEdge, Relocation, Symbol,
};
use crate::error::ProgramError;
use crate::id::{
    Address, AddressSpaceId, ArchId, Endianness, FuncId, RevisionId, SpaceInfo, SymbolId, TypeId,
};
use crate::memory::{MemoryImage, Perms, Segment};
pub use crate::snapshot::ProgramSnapshot;
pub use crate::tx::ProgramTx;
use crate::types::{TypeDef, TypeStore};
use crate::wal::WalSink;

#[derive(Clone, Debug)]
enum IdBucket<T: Copy + Ord> {
    One(T),
    Many(Vec<T>),
}

impl<T: Copy + Ord> IdBucket<T> {
    fn insert(&mut self, id: T) {
        match self {
            Self::One(existing) => {
                if *existing == id {
                    return;
                }
                let (lo, hi) = if *existing < id {
                    (*existing, id)
                } else {
                    (id, *existing)
                };
                *self = Self::Many(vec![lo, hi]);
            }
            Self::Many(ids) => {
                if let Err(pos) = ids.binary_search(&id) {
                    ids.insert(pos, id);
                }
            }
        }
    }

    fn remove(&mut self, id: T) -> bool {
        match self {
            Self::One(existing) => *existing == id,
            Self::Many(ids) => {
                if let Ok(pos) = ids.binary_search(&id) {
                    ids.remove(pos);
                }
                match ids.as_slice() {
                    [] => true,
                    [only] => {
                        *self = Self::One(*only);
                        false
                    }
                    _ => false,
                }
            }
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::One(id) => core::slice::from_ref(id),
            Self::Many(ids) => ids.as_slice(),
        }
    }

    fn first(&self) -> T {
        match self {
            Self::One(id) => *id,
            Self::Many(ids) => ids[0],
        }
    }
}

fn bucket_insert<K: Ord, T: Copy + Ord>(map: &mut BTreeMap<K, IdBucket<T>>, key: K, id: T) {
    match map.get_mut(&key) {
        Some(bucket) => bucket.insert(id),
        None => {
            let _prev = map.insert(key, IdBucket::One(id));
        }
    }
}

fn bucket_remove<K, Q, T>(map: &mut BTreeMap<K, IdBucket<T>>, key: &Q, id: T)
where
    K: core::borrow::Borrow<Q> + Ord,
    Q: Ord + ?Sized,
    T: Copy + Ord,
{
    let empty = map.get_mut(key).is_some_and(|bucket| bucket.remove(id));
    if empty {
        let _removed = map.remove(key);
    }
}

/// Deterministic `O(log N)` secondary indices for [`ProgramView`] symbol and function lookups.
///
/// Kept outside [`ProgramSnapshot`] so canonical `postcard` serialization and BLAKE3 digests
/// remain byte-identical, and shared via `Arc` across snapshots when symbols/functions are
/// untouched.
#[derive(Clone, Debug, Default)]
pub(crate) struct EntityIndices {
    symbols_by_addr: BTreeMap<Address, IdBucket<SymbolId>>,
    symbols_by_name: BTreeMap<String, IdBucket<SymbolId>>,
    functions_by_entry: BTreeMap<Address, IdBucket<FuncId>>,
    functions_by_name: BTreeMap<String, IdBucket<FuncId>>,
}

#[derive(Clone, Debug)]
pub(crate) enum IndexDelta {
    PutSymbol {
        id: SymbolId,
        old_addr: Option<Address>,
        old_name: Option<String>,
        new_addr: Address,
        new_name: String,
    },
    RemoveSymbol {
        id: SymbolId,
        old_addr: Address,
        old_name: String,
    },
    PutFunction {
        id: FuncId,
        old_entry: Option<Address>,
        old_name: Option<String>,
        new_entry: Address,
        new_name: String,
    },
    RemoveFunction {
        id: FuncId,
        old_entry: Address,
        old_name: String,
    },
}

impl EntityIndices {
    pub(crate) fn from_snapshot(snapshot: &ProgramSnapshot) -> Self {
        let mut idx = Self::default();
        for (&id, sym) in &snapshot.symbols {
            bucket_insert(&mut idx.symbols_by_addr, sym.addr, id);
            bucket_insert(&mut idx.symbols_by_name, sym.name.clone(), id);
        }
        for (&id, func) in &snapshot.functions {
            bucket_insert(&mut idx.functions_by_entry, func.entry, id);
            bucket_insert(&mut idx.functions_by_name, func.name.clone(), id);
        }
        idx
    }

    pub(crate) fn apply_delta(&mut self, delta: IndexDelta) {
        match delta {
            IndexDelta::PutSymbol {
                id,
                old_addr,
                old_name,
                new_addr,
                new_name,
            } => {
                if let Some(addr) = old_addr
                    && addr != new_addr
                {
                    bucket_remove(&mut self.symbols_by_addr, &addr, id);
                    bucket_insert(&mut self.symbols_by_addr, new_addr, id);
                } else if old_addr.is_none() {
                    bucket_insert(&mut self.symbols_by_addr, new_addr, id);
                }
                match old_name {
                    Some(ref name) if name == &new_name => {}
                    Some(ref name) => {
                        bucket_remove(&mut self.symbols_by_name, name.as_str(), id);
                        bucket_insert(&mut self.symbols_by_name, new_name, id);
                    }
                    None => bucket_insert(&mut self.symbols_by_name, new_name, id),
                }
            }
            IndexDelta::RemoveSymbol {
                id,
                old_addr,
                old_name,
            } => {
                bucket_remove(&mut self.symbols_by_addr, &old_addr, id);
                bucket_remove(&mut self.symbols_by_name, old_name.as_str(), id);
            }
            IndexDelta::PutFunction {
                id,
                old_entry,
                old_name,
                new_entry,
                new_name,
            } => {
                if let Some(entry) = old_entry
                    && entry != new_entry
                {
                    bucket_remove(&mut self.functions_by_entry, &entry, id);
                    bucket_insert(&mut self.functions_by_entry, new_entry, id);
                } else if old_entry.is_none() {
                    bucket_insert(&mut self.functions_by_entry, new_entry, id);
                }
                match old_name {
                    Some(ref name) if name == &new_name => {}
                    Some(ref name) => {
                        bucket_remove(&mut self.functions_by_name, name.as_str(), id);
                        bucket_insert(&mut self.functions_by_name, new_name, id);
                    }
                    None => bucket_insert(&mut self.functions_by_name, new_name, id),
                }
            }
            IndexDelta::RemoveFunction {
                id,
                old_entry,
                old_name,
            } => {
                bucket_remove(&mut self.functions_by_entry, &old_entry, id);
                bucket_remove(&mut self.functions_by_name, old_name.as_str(), id);
            }
        }
    }
}

/// Transactional single-source-of-truth database for all persistent program facts.
pub struct ProgramDb {
    pub(crate) head: Arc<ProgramSnapshot>,
    pub(crate) indices: Arc<EntityIndices>,
    pub(crate) revision: RevisionId,
    pub(crate) wal: Option<Box<dyn WalSink>>,
}

impl core::fmt::Debug for ProgramDb {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ProgramDb")
            .field("revision", &self.revision)
            .field("arch", &self.head.arch)
            .field("endian", &self.head.endian)
            .field("has_wal", &self.wal.is_some())
            .finish()
    }
}

impl ProgramDb {
    /// Create a new in-memory [`ProgramDb`] pre-populated with
    /// [`crate::DEFAULT_RAM_SPACE`] (`"ram"`).
    #[must_use]
    pub fn new(arch: ArchId, endian: Endianness) -> Self {
        let snapshot = ProgramSnapshot::with_default_ram(arch, endian);
        Self::from_initial_snapshot(snapshot)
    }

    /// Create a new in-memory [`ProgramDb`] with no pre-registered address spaces.
    #[must_use]
    pub fn new_empty(arch: ArchId, endian: Endianness) -> Self {
        let snapshot = ProgramSnapshot::empty(arch, endian);
        Self::from_initial_snapshot(snapshot)
    }

    fn from_initial_snapshot(snapshot: ProgramSnapshot) -> Self {
        let digest = snapshot
            .compute_digest()
            .expect("infallible initial ProgramSnapshot BLAKE3 digest");
        let indices = EntityIndices::from_snapshot(&snapshot);
        Self {
            head: Arc::new(snapshot),
            indices: Arc::new(indices),
            revision: RevisionId { seq: 0, digest },
            wal: None,
        }
    }

    /// Open a [`ProgramDb`] backed by `wal`, starting from a default
    /// [`crate::DEFAULT_RAM_SPACE`] snapshot and replaying any existing WAL records
    /// with strict sequence, parent-digest, integrity, and post-digest verification.
    pub fn with_wal(
        arch: ArchId,
        endian: Endianness,
        wal: impl WalSink + 'static,
    ) -> Result<Self, ProgramError> {
        let snapshot = ProgramSnapshot::with_default_ram(arch, endian);
        Self::open_with_snapshot_and_wal(snapshot, Box::new(wal))
    }

    /// Open a [`ProgramDb`] backed by `wal`, starting from an empty address-space map
    /// and replaying any existing WAL records with full digest verification.
    pub fn with_wal_empty(
        arch: ArchId,
        endian: Endianness,
        wal: impl WalSink + 'static,
    ) -> Result<Self, ProgramError> {
        let snapshot = ProgramSnapshot::empty(arch, endian);
        Self::open_with_snapshot_and_wal(snapshot, Box::new(wal))
    }

    fn open_with_snapshot_and_wal(
        mut snapshot: ProgramSnapshot,
        wal: Box<dyn WalSink>,
    ) -> Result<Self, ProgramError> {
        let mut current_seq = 0u64;
        let mut current_digest = snapshot.compute_digest()?;
        let records = wal.replay()?;
        for record in records {
            let expected_seq = current_seq
                .checked_add(1)
                .ok_or(ProgramError::SequenceOverflow)?;
            if record.seq != expected_seq {
                return Err(ProgramError::WalSequenceMismatch {
                    expected: expected_seq,
                    actual: record.seq,
                });
            }
            if record.parent_digest != current_digest {
                return Err(ProgramError::WalParentDigestMismatch {
                    seq: record.seq,
                    expected: current_digest,
                    actual: record.parent_digest,
                });
            }
            for op in &record.ops {
                snapshot.apply_op(op)?;
            }
            snapshot.validate_integrity()?;
            let recomputed = snapshot.compute_digest()?;
            if recomputed != record.new_digest {
                return Err(ProgramError::WalDigestMismatch {
                    seq: record.seq,
                    expected: recomputed,
                    actual: record.new_digest,
                });
            }
            current_seq = record.seq;
            current_digest = recomputed;
        }
        let indices = EntityIndices::from_snapshot(&snapshot);
        Ok(Self {
            head: Arc::new(snapshot),
            indices: Arc::new(indices),
            revision: RevisionId {
                seq: current_seq,
                digest: current_digest,
            },
            wal: Some(wal),
        })
    }

    /// Return a cheap, immutable `Arc`-backed [`ProgramView`] pinned to the current revision.
    #[must_use]
    pub fn view(&self) -> ProgramView {
        ProgramView {
            snapshot: Arc::clone(&self.head),
            indices: Arc::clone(&self.indices),
            revision: self.revision,
        }
    }

    /// Return the current committed [`RevisionId`].
    #[must_use]
    pub const fn revision(&self) -> RevisionId {
        self.revision
    }

    /// Return the current architecture identifier.
    #[must_use]
    pub fn arch(&self) -> ArchId {
        self.head.arch
    }

    /// Return the current default endianness.
    #[must_use]
    pub fn endian(&self) -> Endianness {
        self.head.endian
    }

    /// Return the registered address spaces map.
    #[must_use]
    pub fn spaces(&self) -> &BTreeMap<AddressSpaceId, SpaceInfo> {
        &self.head.spaces
    }

    /// Return the default address space (first space with `is_default == true`), if any.
    #[must_use]
    pub fn default_space(&self) -> Option<&SpaceInfo> {
        self.head.spaces.values().find(|s| s.is_default)
    }

    /// Begin a new copy-on-write [`ProgramTx`] transaction.
    ///
    /// Dropping the returned transaction without calling [`ProgramTx::commit`]
    /// automatically rolls back all staged mutations.
    pub fn begin(&mut self) -> ProgramTx<'_> {
        ProgramTx::new(self)
    }

    /// Borrow the attached WAL sink, if any.
    #[must_use]
    pub fn wal(&self) -> Option<&dyn WalSink> {
        self.wal.as_deref()
    }

    /// Mutably borrow the attached WAL sink, if any.
    pub fn wal_mut(&mut self) -> Option<&mut dyn WalSink> {
        match self.wal.as_mut() {
            Some(wal) => Some(wal.as_mut()),
            None => None,
        }
    }

    /// Consume the database and return its attached WAL sink, if any.
    #[must_use]
    pub fn into_wal(self) -> Option<Box<dyn WalSink>> {
        self.wal
    }
}

/// Cheap, immutable snapshot reader pinned to a single [`RevisionId`].
#[derive(Clone, Debug)]
pub struct ProgramView {
    snapshot: Arc<ProgramSnapshot>,
    indices: Arc<EntityIndices>,
    revision: RevisionId,
}

impl ProgramView {
    /// Return the [`RevisionId`] pinned by this view.
    #[must_use]
    pub const fn revision(&self) -> RevisionId {
        self.revision
    }

    /// Return the target architecture identifier.
    #[must_use]
    pub fn arch(&self) -> ArchId {
        self.snapshot.arch
    }

    /// Return the default endianness.
    #[must_use]
    pub fn endian(&self) -> Endianness {
        self.snapshot.endian
    }

    /// Borrow the underlying immutable [`ProgramSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> &ProgramSnapshot {
        &self.snapshot
    }

    /// Return all registered address spaces.
    #[must_use]
    pub fn spaces(&self) -> &BTreeMap<AddressSpaceId, SpaceInfo> {
        &self.snapshot.spaces
    }

    /// Look up an address space by ID.
    #[must_use]
    pub fn space(&self, id: AddressSpaceId) -> Option<&SpaceInfo> {
        self.snapshot.spaces.get(&id)
    }

    /// Look up an address space by unique name.
    #[must_use]
    pub fn space_by_name(&self, name: &str) -> Option<&SpaceInfo> {
        self.snapshot.spaces.values().find(|s| s.name == name)
    }

    /// Return the default address space, if any.
    #[must_use]
    pub fn default_space(&self) -> Option<&SpaceInfo> {
        self.snapshot.spaces.values().find(|s| s.is_default)
    }

    /// Borrow the segmented [`MemoryImage`].
    #[must_use]
    pub fn memory(&self) -> &MemoryImage {
        &self.snapshot.memory
    }

    /// Read exactly `len` bytes starting at `addr`.
    pub fn read_bytes(&self, addr: Address, len: usize) -> Result<Vec<u8>, ProgramError> {
        self.snapshot.memory.read_bytes(addr, len)
    }

    /// Read a `u8` at `addr`.
    pub fn read_u8(&self, addr: Address) -> Result<u8, ProgramError> {
        self.snapshot.memory.read_u8(addr)
    }

    /// Read a `u16` at `addr` using the space's endianness (or program default).
    pub fn read_u16(&self, addr: Address) -> Result<u16, ProgramError> {
        self.snapshot
            .memory
            .read_u16(addr, self.snapshot.space_endian(addr.space))
    }

    /// Read a `u32` at `addr` using the space's endianness (or program default).
    pub fn read_u32(&self, addr: Address) -> Result<u32, ProgramError> {
        self.snapshot
            .memory
            .read_u32(addr, self.snapshot.space_endian(addr.space))
    }

    /// Read a `u64` at `addr` using the space's endianness (or program default).
    pub fn read_u64(&self, addr: Address) -> Result<u64, ProgramError> {
        self.snapshot
            .memory
            .read_u64(addr, self.snapshot.space_endian(addr.space))
    }

    /// Return the segment containing `addr`, if mapped.
    #[must_use]
    pub fn segment_at(&self, addr: Address) -> Option<&Segment> {
        self.snapshot.memory.segment_at(addr)
    }

    /// Iterate over all segments in deterministic `(space, start)` order.
    pub fn segments(&self) -> impl Iterator<Item = &Segment> {
        self.snapshot.memory.segments()
    }

    /// Return the permissions at `addr`, if mapped.
    #[must_use]
    pub fn permissions_at(&self, addr: Address) -> Option<Perms> {
        self.snapshot.memory.permissions_at(addr)
    }

    /// Borrow the [`TypeStore`].
    #[must_use]
    pub fn types(&self) -> &TypeStore {
        &self.snapshot.types
    }

    /// Look up a type definition by [`TypeId`].
    #[must_use]
    pub fn get_type(&self, id: TypeId) -> Option<&TypeDef> {
        self.snapshot.types.get(id)
    }

    /// Look up a symbol by [`SymbolId`].
    #[must_use]
    pub fn symbol(&self, id: SymbolId) -> Option<&Symbol> {
        self.snapshot.symbols.get(&id)
    }

    /// Iterate over all symbols in ascending [`SymbolId`] order.
    pub fn symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.snapshot.symbols.values()
    }

    /// Return all symbols located exactly at `addr` in ascending [`SymbolId`] order.
    #[must_use]
    pub fn symbols_at(&self, addr: Address) -> Vec<&Symbol> {
        let Some(bucket) = self.indices.symbols_by_addr.get(&addr) else {
            return Vec::new();
        };
        bucket
            .as_slice()
            .iter()
            .filter_map(|id| self.snapshot.symbols.get(id))
            .collect()
    }

    /// Return all symbols whose name equals `name` in ascending [`SymbolId`] order.
    #[must_use]
    pub fn symbols_by_name(&self, name: &str) -> Vec<&Symbol> {
        let Some(bucket) = self.indices.symbols_by_name.get(name) else {
            return Vec::new();
        };
        bucket
            .as_slice()
            .iter()
            .filter_map(|id| self.snapshot.symbols.get(id))
            .collect()
    }

    /// Look up a function by [`FuncId`].
    #[must_use]
    pub fn function(&self, id: FuncId) -> Option<&Function> {
        self.snapshot.functions.get(&id)
    }

    /// Return the first function (smallest [`FuncId`]) whose entry equals `entry`.
    #[must_use]
    pub fn function_at(&self, entry: Address) -> Option<&Function> {
        let id = self.indices.functions_by_entry.get(&entry)?.first();
        self.snapshot.functions.get(&id)
    }

    /// Return the first function (smallest [`FuncId`]) whose name equals `name`.
    #[must_use]
    pub fn function_by_name(&self, name: &str) -> Option<&Function> {
        let id = self.indices.functions_by_name.get(name)?.first();
        self.snapshot.functions.get(&id)
    }

    /// Iterate over all functions in ascending [`FuncId`] order.
    pub fn functions(&self) -> impl Iterator<Item = &Function> {
        self.snapshot.functions.values()
    }

    /// Look up an annotation by `(addr, key)`.
    #[must_use]
    pub fn annotation(&self, addr: Address, key: &str) -> Option<&Annotation> {
        if self.snapshot.annotations.is_empty() {
            return None;
        }
        self.snapshot.annotations.get(&(addr, key.to_string()))
    }

    /// Iterate over all annotations in deterministic `(addr, key)` order.
    pub fn annotations(&self) -> impl Iterator<Item = &Annotation> {
        self.snapshot.annotations.values()
    }

    /// Return all annotations attached to `addr` in ascending key order.
    #[must_use]
    pub fn annotations_at(&self, addr: Address) -> Vec<&Annotation> {
        self.snapshot
            .annotations
            .range((addr, String::new())..)
            .take_while(|((a, _), _)| *a == addr)
            .map(|(_, ann)| ann)
            .collect()
    }

    /// Look up a relocation by `(addr, kind)`.
    #[must_use]
    pub fn relocation(&self, addr: Address, kind: &str) -> Option<&Relocation> {
        if self.snapshot.relocations.is_empty() {
            return None;
        }
        self.snapshot.relocations.get(&(addr, kind.to_string()))
    }

    /// Iterate over all relocations in deterministic `(addr, kind)` order.
    pub fn relocations(&self) -> impl Iterator<Item = &Relocation> {
        self.snapshot.relocations.values()
    }

    /// Iterate over all decoder context paints in `(space, start, end)` order.
    pub fn context_paints(&self) -> impl Iterator<Item = &ContextPaint> {
        self.snapshot.context_paints.values()
    }

    /// Return all decoder context paints covering `addr`, ordered from broadest to
    /// narrowest (`start` ascending, `end` descending) so later paints override earlier ones.
    #[must_use]
    pub fn context_paints_at(&self, addr: Address) -> Vec<&ContextPaint> {
        let mut hits: Vec<&ContextPaint> = self
            .snapshot
            .context_paints
            .range((addr.space, 0, 0)..=(addr.space, addr.offset, u64::MAX))
            .filter(|(_, paint)| paint.range.contains(addr))
            .map(|(_, paint)| paint)
            .collect();
        hits.sort_by(|a, b| {
            a.range
                .start
                .cmp(&b.range.start)
                .then_with(|| b.range.end.cmp(&a.range.end))
        });
        hits
    }

    /// Iterate over all resolved indirect edges in `(from, to)` order.
    pub fn indirect_edges(&self) -> impl Iterator<Item = &IndirectEdge> {
        self.snapshot.indirect_edges.values()
    }

    /// Return all resolved indirect edges originating at `from` in ascending target order.
    #[must_use]
    pub fn indirect_edges_from(&self, from: Address) -> Vec<&IndirectEdge> {
        self.snapshot
            .indirect_edges
            .range((from, Address::new(AddressSpaceId(0), 0))..)
            .take_while(|((src, _), _)| *src == from)
            .map(|(_, edge)| edge)
            .collect()
    }

    /// Look up a call-fixup reference by target address.
    #[must_use]
    pub fn call_fixup(&self, target: Address) -> Option<&CallFixupRef> {
        self.snapshot.call_fixups.get(&target)
    }

    /// Iterate over all call-fixup references in ascending target address order.
    pub fn call_fixups(&self) -> impl Iterator<Item = &CallFixupRef> {
        self.snapshot.call_fixups.values()
    }
}
