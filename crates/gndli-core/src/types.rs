//! Content-indexed type store supporting cycle-safe self-referential aggregates.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize, Serializer};

use crate::error::ProgramError;
use crate::fast_map::{FastHasher, FastMap, new_fast_map, new_fast_map_with_capacity};
use crate::id::TypeId;

/// Maximum supported integer width in bits.
pub const MAX_INT_BITS: u32 = 65_536;

/// Maximum supported floating-point width in bits.
pub const MAX_FLOAT_BITS: u32 = 256;

/// Maximum supported enum backing width in bits (matches `i128` discriminants).
pub const MAX_ENUM_BITS: u32 = 128;

/// Maximum supported pointer size in bytes (512 bits, covering capability/fat pointers).
pub const MAX_POINTER_BYTES: u32 = 64;

/// Maximum natural alignment capped by [`TypeStore::align_of`].
const MAX_NATURAL_ALIGN: u32 = 16;

/// A single member field of a [`TypeDef::Struct`] or [`TypeDef::Union`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FieldDef {
    /// Field name (empty string for anonymous fields).
    pub name: String,
    /// Byte offset of the field from the start of the enclosing aggregate.
    pub offset: u64,
    /// Type identifier of the field.
    pub ty: TypeId,
}

/// A single formal parameter of a [`TypeDef::FuncProto`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ParamDef {
    /// Optional parameter name.
    pub name: Option<String>,
    /// Type identifier of the parameter.
    pub ty: TypeId,
}

/// Canonical type definition stored inside [`TypeStore`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TypeDef {
    /// The incomplete `void` type.
    Void,
    /// Boolean type (1 byte).
    Bool,
    /// Signed or unsigned integer of width `bits` (`1..=65_536`).
    Int {
        /// Bit width.
        bits: u32,
        /// `true` for two's-complement signed, `false` for unsigned.
        signed: bool,
    },
    /// Floating-point scalar of width `bits` (positive multiple of 8, `<= 256`).
    Float {
        /// Bit width.
        bits: u32,
    },
    /// Pointer referencing another type via [`TypeId`] indirection.
    Pointer {
        /// Pointee type identifier (may refer to an `Opaque` or enclosing `Struct`).
        pointee: TypeId,
        /// Pointer storage size in bytes (`> 0`).
        size: u32,
    },
    /// Fixed-length array of `len` elements of type `elem`.
    Array {
        /// Element type identifier.
        elem: TypeId,
        /// Element count.
        len: u64,
    },
    /// Composite record with explicit field offsets, total byte size, and alignment.
    Struct {
        /// Struct tag name (empty string for anonymous structs).
        name: String,
        /// Member fields in declaration order.
        fields: Vec<FieldDef>,
        /// Total byte size including trailing padding.
        size: u64,
        /// Required alignment in bytes (power of two, `>= 1`).
        align: u32,
        /// Whether the struct is packed (no implicit alignment padding).
        is_packed: bool,
    },
    /// Overlapping union with explicit size and alignment.
    Union {
        /// Union tag name (empty string for anonymous unions).
        name: String,
        /// Member fields (typically at offset `0`).
        fields: Vec<FieldDef>,
        /// Total byte size.
        size: u64,
        /// Required alignment in bytes (power of two, `>= 1`).
        align: u32,
    },
    /// Enumeration backed by an integer of width `repr_bits` (`1..=128`).
    Enum {
        /// Enum tag name (empty string for anonymous enums).
        name: String,
        /// Backing integer bit width.
        repr_bits: u32,
        /// Whether the backing integer is signed.
        signed: bool,
        /// Ordered `(enumerator_name, discriminant_value)` pairs.
        variants: Vec<(String, i128)>,
    },
    /// Function prototype signature.
    FuncProto {
        /// Return type identifier.
        ret: TypeId,
        /// Fixed formal parameters.
        params: Vec<ParamDef>,
        /// Whether the function accepts trailing variadic arguments.
        variadic: bool,
        /// Optional calling convention name (e.g., `"__stdcall"`, `"cdecl"`, `"SysV"`).
        calling_conv: Option<String>,
    },
    /// Named alias referring to another type.
    Typedef {
        /// Alias name.
        name: String,
        /// Target type identifier.
        target: TypeId,
    },
    /// Incomplete forward declaration (e.g., before [`TypeStore::define_struct`]).
    Opaque {
        /// Forward-declared tag name.
        name: String,
    },
}

#[derive(Deserialize)]
struct RawTypeStore {
    next_id: u64,
    entries: BTreeMap<TypeId, TypeDef>,
}

#[derive(Serialize)]
struct RawTypeStoreRef<'a> {
    next_id: u64,
    entries: &'a BTreeMap<TypeId, TypeDef>,
}

const EMPTY_ENTRIES: &BTreeMap<TypeId, TypeDef> = &BTreeMap::new();

#[inline]
fn hash_type_def(def: &TypeDef) -> u64 {
    let mut hasher = FastHasher::default();
    def.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Debug)]
enum TypeIndexBucket {
    One(TypeId),
    Many(Vec<TypeId>),
}

impl TypeIndexBucket {
    fn insert(&mut self, id: TypeId) {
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

    fn remove(&mut self, id: TypeId) -> bool {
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

    fn as_slice(&self) -> &[TypeId] {
        match self {
            Self::One(id) => core::slice::from_ref(id),
            Self::Many(ids) => ids.as_slice(),
        }
    }
}

#[derive(Clone, Debug)]
struct TypeStoreInner {
    next_id: u64,
    entries: BTreeMap<TypeId, TypeDef>,
    index: FastMap<u64, TypeIndexBucket>,
}

impl TypeStoreInner {
    fn new() -> Self {
        Self {
            next_id: 1,
            entries: BTreeMap::new(),
            index: new_fast_map(),
        }
    }

    fn lookup(&self, def: &TypeDef) -> Option<TypeId> {
        if matches!(def, TypeDef::Opaque { .. }) {
            return None;
        }
        let bucket = self.index.get(&hash_type_def(def))?;
        bucket
            .as_slice()
            .iter()
            .find(|&&id| self.entries.get(&id) == Some(def))
            .copied()
    }

    fn insert_index(&mut self, def: &TypeDef, id: TypeId) {
        if matches!(def, TypeDef::Opaque { .. }) {
            return;
        }
        let hash = hash_type_def(def);
        match self.index.get_mut(&hash) {
            Some(bucket) => bucket.insert(id),
            None => {
                let _prev = self.index.insert(hash, TypeIndexBucket::One(id));
            }
        }
    }

    fn remove_index(&mut self, def: &TypeDef, id: TypeId) {
        if matches!(def, TypeDef::Opaque { .. }) {
            return;
        }
        let hash = hash_type_def(def);
        let empty = self
            .index
            .get_mut(&hash)
            .is_some_and(|bucket| bucket.remove(id));
        if empty {
            let _removed = self.index.remove(&hash);
        }
    }

    fn rebuild_index(&mut self) {
        self.index.clear();
        self.index.reserve(self.entries.len());
        for (&id, def) in &self.entries {
            if !matches!(def, TypeDef::Opaque { .. }) {
                let hash = hash_type_def(def);
                match self.index.get_mut(&hash) {
                    Some(bucket) => bucket.insert(id),
                    None => {
                        let _prev = self.index.insert(hash, TypeIndexBucket::One(id));
                    }
                }
            }
        }
        self.next_id = self.next_id.max(1);
    }

    fn alloc_id(&mut self) -> TypeId {
        let start = self.next_id.max(1);
        let mut candidate = start;
        while self.entries.contains_key(&TypeId(candidate)) {
            candidate = crate::id::next_nonzero_u64(candidate);
            assert_ne!(candidate, start, "type ID space exhausted");
        }
        self.next_id = crate::id::next_nonzero_u64(candidate);
        TypeId(candidate)
    }
}

/// Deterministic, copy-on-write, content-indexed interner of [`TypeDef`]s keyed by [`TypeId`].
///
/// Structural (non-`Opaque`) types inserted via [`Self::intern`] are deduplicated.
/// [`TypeDef::Opaque`] entries act as distinct nominal forward-declaration slots
/// so self-referential aggregates can be declared with [`Self::declare_struct`]
/// (or [`Self::declare_union`]), referenced through [`TypeDef::Pointer`], and then
/// finalized in place with [`Self::define_struct`] without altering their [`TypeId`].
///
/// [`Self::fork`] (and [`Clone`]) share the underlying arena in `O(1)` via [`Arc`]; mutating
/// methods validate invariants and check deduplication hits before triggering `Arc::make_mut`,
/// so read-only drafts, no-op interning, and failed mutations never deep-clone the store.
#[derive(Clone, Debug, Deserialize)]
#[serde(from = "RawTypeStore")]
pub struct TypeStore {
    inner: Option<Arc<TypeStoreInner>>,
}

impl Default for TypeStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for TypeStore {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (None, None) => true,
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => true,
            _ => {
                self.next_id_raw() == other.next_id_raw()
                    && self.entries().len() == other.entries().len()
                    && self.entries() == other.entries()
            }
        }
    }
}

impl Eq for TypeStore {}

impl Serialize for TypeStore {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let raw = RawTypeStoreRef {
            next_id: self.next_id_raw(),
            entries: self.entries(),
        };
        raw.serialize(serializer)
    }
}

impl From<RawTypeStore> for TypeStore {
    fn from(raw: RawTypeStore) -> Self {
        let next_id = raw.next_id.max(1);
        if raw.entries.is_empty() && next_id == 1 {
            return Self::new();
        }
        let mut inner = TypeStoreInner {
            next_id,
            index: new_fast_map_with_capacity(raw.entries.len()),
            entries: raw.entries,
        };
        inner.rebuild_index();
        Self {
            inner: Some(Arc::new(inner)),
        }
    }
}

impl TypeStore {
    /// Create an empty [`TypeStore`] without heap allocation. Allocated IDs begin at `TypeId(1)`.
    #[must_use]
    pub const fn new() -> Self {
        Self { inner: None }
    }

    /// Create an infallible, `O(1)` copy-on-write fork sharing this store's underlying storage
    /// until either handle is mutated.
    #[inline]
    #[must_use]
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Return `true` when `self` and `other` currently share the exact same backing arena
    /// (or both are unallocated empty stores).
    #[inline]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[inline]
    fn next_id_raw(&self) -> u64 {
        self.inner.as_deref().map_or(1, |i| i.next_id)
    }

    #[inline]
    fn entries(&self) -> &BTreeMap<TypeId, TypeDef> {
        self.inner.as_deref().map_or(EMPTY_ENTRIES, |i| &i.entries)
    }

    fn inner_mut(&mut self) -> &mut TypeStoreInner {
        let arc = self
            .inner
            .get_or_insert_with(|| Arc::new(TypeStoreInner::new()));
        Arc::make_mut(arc)
    }

    /// Return the deterministic list of [`TypeId`]s directly referenced by `def`.
    #[must_use]
    pub fn referenced_ids(def: &TypeDef) -> Vec<TypeId> {
        let mut out = Vec::new();
        match def {
            TypeDef::Void
            | TypeDef::Bool
            | TypeDef::Int { .. }
            | TypeDef::Float { .. }
            | TypeDef::Enum { .. }
            | TypeDef::Opaque { .. } => {}
            TypeDef::Pointer { pointee, .. } => out.push(*pointee),
            TypeDef::Array { elem, .. } => out.push(*elem),
            TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. } => {
                for field in fields {
                    out.push(field.ty);
                }
            }
            TypeDef::FuncProto { ret, params, .. } => {
                out.push(*ret);
                for param in params {
                    out.push(param.ty);
                }
            }
            TypeDef::Typedef { target, .. } => out.push(*target),
        }
        out
    }

    /// Return direct by-value dependencies (edges that cannot form a finite-size cycle).
    fn value_dep_ids(def: &TypeDef) -> Vec<TypeId> {
        let mut out = Vec::new();
        match def {
            TypeDef::Void
            | TypeDef::Bool
            | TypeDef::Int { .. }
            | TypeDef::Float { .. }
            | TypeDef::Pointer { .. }
            | TypeDef::Enum { .. }
            | TypeDef::FuncProto { .. }
            | TypeDef::Opaque { .. } => {}
            TypeDef::Array { elem, .. } => out.push(*elem),
            TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. } => {
                for field in fields {
                    out.push(field.ty);
                }
            }
            TypeDef::Typedef { target, .. } => out.push(*target),
        }
        out
    }

    fn validate_def_shape(def: &TypeDef) -> Result<(), ProgramError> {
        match def {
            TypeDef::Int { bits, .. } if *bits == 0 || *bits > MAX_INT_BITS => {
                Err(ProgramError::InvalidType {
                    reason: format!("integer bits {bits} out of range 1..={MAX_INT_BITS}"),
                })
            }
            TypeDef::Float { bits }
                if *bits == 0 || *bits > MAX_FLOAT_BITS || !bits.is_multiple_of(8) =>
            {
                Err(ProgramError::InvalidType {
                    reason: format!(
                        "float bits {bits} must be a non-zero multiple of 8 up to {MAX_FLOAT_BITS}"
                    ),
                })
            }
            TypeDef::Pointer { size, .. } if *size == 0 || *size > MAX_POINTER_BYTES => {
                Err(ProgramError::InvalidType {
                    reason: format!("pointer size {size} out of range 1..={MAX_POINTER_BYTES}"),
                })
            }
            TypeDef::Struct { align, .. } | TypeDef::Union { align, .. }
                if *align == 0 || !align.is_power_of_two() =>
            {
                Err(ProgramError::InvalidType {
                    reason: format!("aggregate align {align} must be a non-zero power of two"),
                })
            }
            TypeDef::Enum { repr_bits, .. } if *repr_bits == 0 || *repr_bits > MAX_ENUM_BITS => {
                Err(ProgramError::InvalidType {
                    reason: format!("enum repr_bits {repr_bits} out of range 1..={MAX_ENUM_BITS}"),
                })
            }
            _ => Ok(()),
        }
    }

    fn check_refs_exist(&self, referrer: &str, def: &TypeDef) -> Result<(), ProgramError> {
        let entries = self.entries();
        for dep in Self::referenced_ids(def) {
            if !entries.contains_key(&dep) {
                return Err(ProgramError::DanglingReference {
                    referrer: referrer.to_string(),
                    target: dep.to_string(),
                });
            }
        }
        Ok(())
    }

    /// Check whether `start` reaches `target` strictly through by-value dependencies.
    fn reaches_by_value(&self, target: TypeId, start: TypeId) -> bool {
        let entries = self.entries();
        let mut stack = vec![start];
        let mut visited = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if cur == target {
                return true;
            }
            if !visited.insert(cur) {
                continue;
            }
            if let Some(def) = entries.get(&cur) {
                for next in Self::value_dep_ids(def) {
                    stack.push(next);
                }
            }
        }
        false
    }

    /// Intern `def`, returning its existing [`TypeId`] if an identical non-`Opaque`
    /// definition is already present, or allocating a new [`TypeId`].
    pub fn intern(&mut self, def: TypeDef) -> Result<TypeId, ProgramError> {
        let (id, _is_new) = self.intern_with_status(def)?;
        Ok(id)
    }

    /// Intern `def`, returning `(id, is_new)` where `is_new` is `true` iff a fresh entry
    /// was inserted into the store.
    pub fn intern_with_status(&mut self, def: TypeDef) -> Result<(TypeId, bool), ProgramError> {
        Self::validate_def_shape(&def)?;
        self.check_refs_exist("new type", &def)?;
        if let Some(existing) = self.inner.as_deref().and_then(|i| i.lookup(&def)) {
            return Ok((existing, false));
        }
        let inner = self.inner_mut();
        let id = inner.alloc_id();
        inner.insert_index(&def, id);
        let _prev = inner.entries.insert(id, def);
        Ok((id, true))
    }

    /// Allocate a fresh [`TypeDef::Opaque`] forward declaration for a struct.
    pub fn declare_struct(&mut self, name: impl Into<String>) -> TypeId {
        let inner = self.inner_mut();
        let id = inner.alloc_id();
        let _prev = inner
            .entries
            .insert(id, TypeDef::Opaque { name: name.into() });
        id
    }

    /// Allocate a fresh [`TypeDef::Opaque`] forward declaration for a union.
    pub fn declare_union(&mut self, name: impl Into<String>) -> TypeId {
        self.declare_struct(name)
    }

    /// Finalize a previously forward-declared [`TypeDef::Opaque`] slot into a [`TypeDef::Struct`].
    ///
    /// Self-reference through [`TypeDef::Pointer`] is allowed; direct by-value cycles
    /// (e.g., `struct A { struct A x; }`) are rejected with [`ProgramError::TypeCycle`].
    pub fn define_struct(
        &mut self,
        id: TypeId,
        fields: Vec<FieldDef>,
        size: u64,
        align: u32,
        is_packed: bool,
    ) -> Result<TypeDef, ProgramError> {
        let name = match self.entries().get(&id) {
            Some(TypeDef::Opaque { name }) => name.clone(),
            Some(_) => {
                return Err(ProgramError::InvalidStructDefinition {
                    id,
                    reason: "type slot is not an opaque forward declaration".to_string(),
                });
            }
            None => {
                return Err(ProgramError::NotFound {
                    kind: "type",
                    id: id.to_string(),
                });
            }
        };
        let def = TypeDef::Struct {
            name,
            fields,
            size,
            align,
            is_packed,
        };
        self.finalize_aggregate(id, def)
    }

    /// Finalize a previously forward-declared [`TypeDef::Opaque`] slot into a [`TypeDef::Union`].
    pub fn define_union(
        &mut self,
        id: TypeId,
        fields: Vec<FieldDef>,
        size: u64,
        align: u32,
    ) -> Result<TypeDef, ProgramError> {
        let name = match self.entries().get(&id) {
            Some(TypeDef::Opaque { name }) => name.clone(),
            Some(_) => {
                return Err(ProgramError::InvalidStructDefinition {
                    id,
                    reason: "type slot is not an opaque forward declaration".to_string(),
                });
            }
            None => {
                return Err(ProgramError::NotFound {
                    kind: "type",
                    id: id.to_string(),
                });
            }
        };
        let def = TypeDef::Union {
            name,
            fields,
            size,
            align,
        };
        self.finalize_aggregate(id, def)
    }

    fn finalize_aggregate(&mut self, id: TypeId, def: TypeDef) -> Result<TypeDef, ProgramError> {
        Self::validate_def_shape(&def)?;
        self.check_refs_exist(&id.to_string(), &def)?;
        for dep in Self::value_dep_ids(&def) {
            if self.reaches_by_value(id, dep) {
                return Err(ProgramError::TypeCycle {
                    id,
                    detail: format!("direct by-value cycle through {dep}"),
                });
            }
        }
        let inner = self.inner_mut();
        inner.insert_index(&def, id);
        let _prev = inner.entries.insert(id, def.clone());
        Ok(def)
    }

    /// Insert or finalize a type at an explicit [`TypeId`] (used during WAL replay).
    ///
    /// Replacing an existing entry is only permitted when the existing entry is
    /// [`TypeDef::Opaque`] or identical to `def`.
    pub fn put_with_id(&mut self, id: TypeId, def: TypeDef) -> Result<(), ProgramError> {
        Self::validate_def_shape(&def)?;
        self.check_refs_exist(&id.to_string(), &def)?;
        match self.entries().get(&id) {
            None => {}
            Some(existing) if existing == &def => return Ok(()),
            Some(TypeDef::Opaque { .. }) => {
                for dep in Self::value_dep_ids(&def) {
                    if self.reaches_by_value(id, dep) {
                        return Err(ProgramError::TypeCycle {
                            id,
                            detail: format!("direct by-value cycle through {dep}"),
                        });
                    }
                }
            }
            Some(_) => {
                return Err(ProgramError::InvalidStructDefinition {
                    id,
                    reason: "cannot overwrite already-defined non-opaque type".to_string(),
                });
            }
        }
        let inner = self.inner_mut();
        inner.insert_index(&def, id);
        let _prev = inner.entries.insert(id, def);
        if id.0 >= inner.next_id {
            inner.next_id = crate::id::next_nonzero_u64(id.0);
        }
        Ok(())
    }

    /// Remove `id` if it exists and is not referenced by any other type in this store.
    pub fn remove(&mut self, id: TypeId) -> Result<TypeDef, ProgramError> {
        let entries = self.entries();
        if !entries.contains_key(&id) {
            return Err(ProgramError::NotFound {
                kind: "type",
                id: id.to_string(),
            });
        }
        for (&other_id, other_def) in entries {
            if other_id != id && Self::referenced_ids(other_def).contains(&id) {
                return Err(ProgramError::InUse {
                    target: id.to_string(),
                    referrer: other_id.to_string(),
                });
            }
        }
        let inner = self.inner_mut();
        let Some(removed) = inner.entries.remove(&id) else {
            return Err(ProgramError::NotFound {
                kind: "type",
                id: id.to_string(),
            });
        };
        inner.remove_index(&removed, id);
        Ok(removed)
    }

    /// Atomically remove a set of types (such as a self-referential struct and its
    /// pointer type), verifying that no type *outside* `ids` references any type inside `ids`.
    pub fn remove_group(&mut self, ids: &[TypeId]) -> Result<(), ProgramError> {
        if ids.is_empty() {
            return Ok(());
        }
        let group: BTreeSet<TypeId> = ids.iter().copied().collect();
        let entries = self.entries();
        for &id in &group {
            if !entries.contains_key(&id) {
                return Err(ProgramError::NotFound {
                    kind: "type",
                    id: id.to_string(),
                });
            }
        }
        for (&other_id, other_def) in entries {
            if group.contains(&other_id) {
                continue;
            }
            for dep in Self::referenced_ids(other_def) {
                if group.contains(&dep) {
                    return Err(ProgramError::InUse {
                        target: dep.to_string(),
                        referrer: other_id.to_string(),
                    });
                }
            }
        }
        let inner = self.inner_mut();
        for &id in &group {
            if let Some(removed) = inner.entries.remove(&id) {
                inner.remove_index(&removed, id);
            }
        }
        Ok(())
    }

    /// Look up a type definition by [`TypeId`].
    #[must_use]
    pub fn get(&self, id: TypeId) -> Option<&TypeDef> {
        self.entries().get(&id)
    }

    /// Return `true` if `id` exists in this store.
    #[must_use]
    pub fn contains(&self, id: TypeId) -> bool {
        self.entries().contains_key(&id)
    }

    /// Return the number of stored types.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries().len()
    }

    /// Return `true` when the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries().is_empty()
    }

    /// Iterate over all `(TypeId, &TypeDef)` entries in ascending [`TypeId`] order.
    pub fn iter(&self) -> impl Iterator<Item = (TypeId, &TypeDef)> {
        self.entries().iter().map(|(&id, def)| (id, def))
    }

    /// Follow [`TypeDef::Typedef`] links until a non-typedef [`TypeId`] is reached.
    ///
    /// Fails with [`ProgramError::TypeCycle`] if a typedef cycle is encountered or
    /// [`ProgramError::NotFound`] if any referenced type is missing.
    pub fn resolve_typedefs(&self, mut id: TypeId) -> Result<TypeId, ProgramError> {
        let mut visited = BTreeSet::new();
        loop {
            if !visited.insert(id) {
                return Err(ProgramError::TypeCycle {
                    id,
                    detail: "typedef cycle".to_string(),
                });
            }
            match self.entries().get(&id) {
                Some(TypeDef::Typedef { target, .. }) => id = *target,
                Some(_) => return Ok(id),
                None => {
                    return Err(ProgramError::NotFound {
                        kind: "type",
                        id: id.to_string(),
                    });
                }
            }
        }
    }

    /// Compute the byte size of `id`, returning `Ok(None)` for incomplete types
    /// (`Void`, `Opaque`, `FuncProto`, or arrays of incomplete types).
    pub fn size_of(&self, mut id: TypeId) -> Result<Option<u64>, ProgramError> {
        let mut visiting = BTreeSet::new();
        let mut array_lens = Vec::new();
        let base_size = loop {
            if !visiting.insert(id) {
                return Err(ProgramError::TypeCycle {
                    id,
                    detail: "cycle encountered while computing size_of".to_string(),
                });
            }
            match self.entries().get(&id) {
                None => {
                    return Err(ProgramError::NotFound {
                        kind: "type",
                        id: id.to_string(),
                    });
                }
                Some(TypeDef::Void | TypeDef::Opaque { .. } | TypeDef::FuncProto { .. }) => {
                    break None;
                }
                Some(TypeDef::Bool) => break Some(1),
                Some(
                    TypeDef::Int { bits, .. }
                    | TypeDef::Float { bits }
                    | TypeDef::Enum {
                        repr_bits: bits, ..
                    },
                ) => break Some(u64::from(*bits).div_ceil(8)),
                Some(TypeDef::Pointer { size, .. }) => break Some(u64::from(*size)),
                Some(TypeDef::Struct { size, .. } | TypeDef::Union { size, .. }) => {
                    break Some(*size);
                }
                Some(TypeDef::Array { elem, len }) => {
                    array_lens.push(*len);
                    id = *elem;
                }
                Some(TypeDef::Typedef { target, .. }) => {
                    id = *target;
                }
            }
        };
        let Some(mut total) = base_size else {
            return Ok(None);
        };
        for len in array_lens.into_iter().rev() {
            total = total
                .checked_mul(len)
                .ok_or_else(|| ProgramError::InvalidType {
                    reason: format!("array size overflow: {total} * {len}"),
                })?;
        }
        Ok(Some(total))
    }

    /// Compute the alignment in bytes of `id`, returning `Ok(None)` for incomplete types.
    pub fn align_of(&self, mut id: TypeId) -> Result<Option<u32>, ProgramError> {
        let mut visiting = BTreeSet::new();
        loop {
            if !visiting.insert(id) {
                return Err(ProgramError::TypeCycle {
                    id,
                    detail: "cycle encountered while computing align_of".to_string(),
                });
            }
            match self.entries().get(&id) {
                None => {
                    return Err(ProgramError::NotFound {
                        kind: "type",
                        id: id.to_string(),
                    });
                }
                Some(TypeDef::Void | TypeDef::Opaque { .. } | TypeDef::FuncProto { .. }) => {
                    return Ok(None);
                }
                Some(TypeDef::Bool) => return Ok(Some(1)),
                Some(
                    TypeDef::Int { bits, .. }
                    | TypeDef::Float { bits }
                    | TypeDef::Enum {
                        repr_bits: bits, ..
                    },
                ) => {
                    let bytes = bits.div_ceil(8).clamp(1, MAX_NATURAL_ALIGN);
                    return Ok(Some(bytes.next_power_of_two()));
                }
                Some(TypeDef::Pointer { size, .. }) => {
                    return Ok(Some(
                        (*size).clamp(1, MAX_NATURAL_ALIGN).next_power_of_two(),
                    ));
                }
                Some(TypeDef::Struct { align, .. } | TypeDef::Union { align, .. }) => {
                    return Ok(Some(*align));
                }
                Some(TypeDef::Array { elem, .. }) => id = *elem,
                Some(TypeDef::Typedef { target, .. }) => id = *target,
            }
        }
    }

    /// Compute C-style struct field offsets, padded total size, and alignment from
    /// an ordered list of `(field_name, field_type)` pairs.
    pub fn compute_struct_layout(
        &self,
        field_specs: &[(String, TypeId)],
        is_packed: bool,
    ) -> Result<(Vec<FieldDef>, u64, u32), ProgramError> {
        let mut fields = Vec::with_capacity(field_specs.len());
        let mut offset = 0u64;
        let mut max_align = 1u32;
        for (name, ty) in field_specs {
            let field_size = self
                .size_of(*ty)?
                .ok_or(ProgramError::IncompleteType(*ty))?;
            let raw_align = self
                .align_of(*ty)?
                .ok_or(ProgramError::IncompleteType(*ty))?;
            let field_align = if is_packed { 1 } else { raw_align.max(1) };
            offset = align_up(offset, u64::from(field_align))?;
            fields.push(FieldDef {
                name: name.clone(),
                offset,
                ty: *ty,
            });
            offset = offset
                .checked_add(field_size)
                .ok_or_else(|| ProgramError::InvalidType {
                    reason: format!("struct size overflow adding field `{name}`"),
                })?;
            max_align = max_align.max(field_align);
        }
        let total_size = if is_packed {
            offset
        } else {
            align_up(offset, u64::from(max_align))?
        };
        Ok((fields, total_size, max_align))
    }

    /// Validate every entry's shape, target references, and absence of by-value cycles.
    pub fn validate_all(&self) -> Result<(), ProgramError> {
        let entries = self.entries();
        for (&id, def) in entries {
            Self::validate_def_shape(def)?;
            self.check_refs_exist(&id.to_string(), def)?;
        }
        let mut state: BTreeMap<TypeId, u8> = BTreeMap::new(); // 1=visiting, 2=done
        for &id in entries.keys() {
            if state.get(&id).copied().unwrap_or(0) == 0 {
                self.dfs_value_cycle(id, &mut state)?;
            }
        }
        Ok(())
    }

    fn dfs_value_cycle(
        &self,
        root: TypeId,
        state: &mut BTreeMap<TypeId, u8>,
    ) -> Result<(), ProgramError> {
        let entries = self.entries();
        let mut stack: Vec<(TypeId, alloc::vec::IntoIter<TypeId>)> = Vec::new();
        let _prev = state.insert(root, 1);
        let root_deps = entries
            .get(&root)
            .map(Self::value_dep_ids)
            .unwrap_or_default()
            .into_iter();
        stack.push((root, root_deps));
        while let Some((node, deps)) = stack.last_mut() {
            let cur_node = *node;
            if let Some(dep) = deps.next() {
                match state.get(&dep).copied().unwrap_or(0) {
                    1 => {
                        return Err(ProgramError::TypeCycle {
                            id: cur_node,
                            detail: format!("direct by-value cycle reaching {dep}"),
                        });
                    }
                    0 => {
                        let _prev = state.insert(dep, 1);
                        let child_deps = entries
                            .get(&dep)
                            .map(Self::value_dep_ids)
                            .unwrap_or_default()
                            .into_iter();
                        stack.push((dep, child_deps));
                    }
                    _ => {}
                }
            } else {
                state.insert(cur_node, 2);
                let _done = stack.pop();
            }
        }
        Ok(())
    }
}

fn align_up(value: u64, align: u64) -> Result<u64, ProgramError> {
    let mask = align.saturating_sub(1);
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| ProgramError::InvalidType {
            reason: format!("alignment overflow aligning {value} to {align}"),
        })
}

#[cfg(test)]
mod cow_tests {
    use super::*;

    #[test]
    fn type_store_fork_is_cow_and_wire_compatible() {
        const EMPTY: TypeStore = TypeStore::new();
        assert!(EMPTY.is_empty());
        assert!(EMPTY.ptr_eq(&TypeStore::new()));

        let mut base = TypeStore::new();
        let u32_id = base
            .intern(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let mut fork = base.fork();
        assert!(base.ptr_eq(&fork));
        assert_eq!(base, fork);

        // Deduplicated intern hit and failed mutations must NOT clone the arena.
        assert_eq!(
            fork.intern_with_status(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("dup"),
            (u32_id, false)
        );
        assert!(
            fork.put_with_id(
                u32_id,
                TypeDef::Int {
                    bits: 32,
                    signed: false,
                }
            )
            .is_ok()
        );
        assert!(
            fork.intern(TypeDef::Int {
                bits: 0,
                signed: false
            })
            .is_err()
        );
        assert!(fork.remove(TypeId(999)).is_err());
        assert!(fork.remove_group(&[]).is_ok());
        assert!(base.ptr_eq(&fork));

        // Real mutation triggers CoW split without altering `base`.
        let u64_id = fork
            .intern(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .expect("u64");
        assert!(!base.ptr_eq(&fork));
        assert_ne!(base, fork);
        assert_eq!(base.len(), 1);
        assert_eq!(fork.len(), 2);
        assert!(base.get(u64_id).is_none());

        // Wire roundtrip matches identically across postcard.
        let bytes = postcard::to_allocvec(&fork).expect("enc");
        let decoded: TypeStore = postcard::from_bytes(&bytes).expect("dec");
        assert_eq!(decoded, fork);
        assert!(!decoded.ptr_eq(&fork));

        let empty_bytes = postcard::to_allocvec(&EMPTY).expect("enc empty");
        let empty_dec: TypeStore = postcard::from_bytes(&empty_bytes).expect("dec empty");
        assert_eq!(empty_dec, EMPTY);
        assert!(empty_dec.ptr_eq(&EMPTY));
    }
}
