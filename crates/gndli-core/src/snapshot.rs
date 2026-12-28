//! Immutable [`ProgramSnapshot`] state, digest hashing, integrity checks, and WAL op replay.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};

use serde::{Deserialize, Serialize};

use crate::entities::{
    Annotation, CallFixupRef, ContextPaint, Function, IndirectEdge, Relocation, Symbol,
};
use crate::error::ProgramError;
use crate::id::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, DEFAULT_RAM_SPACE, Endianness, FuncId,
    SpaceInfo, SymbolId, TypeId,
};
use crate::memory::MemoryImage;
use crate::types::TypeStore;
use crate::wal::WalOp;

/// Domain separator prefixed to every canonical [`ProgramSnapshot`] BLAKE3 digest.
const SNAPSHOT_DIGEST_DOMAIN: &[u8] = b"gndli-core::ProgramSnapshot::v1\0";

struct Blake3Flavor<'a>(&'a mut blake3::Hasher);

impl postcard::ser_flavors::Flavor for Blake3Flavor<'_> {
    type Output = ();

    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        self.0.update(&[data]);
        Ok(())
    }

    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        self.0.update(data);
        Ok(())
    }

    fn finalize(self) -> postcard::Result<Self::Output> {
        Ok(())
    }
}

mod seq_maps {
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::vec::Vec;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::entities::{Annotation, CallFixupRef, ContextPaint, IndirectEdge, Relocation};
    use crate::id::{Address, AddressSpaceId};

    fn serialize_values<K, V: Serialize, S: Serializer>(
        map: &BTreeMap<K, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(map.values())
    }

    pub mod annotations {
        use super::*;

        pub fn serialize<S: Serializer>(
            map: &BTreeMap<(Address, String), Annotation>,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            serialize_values(map, s)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<BTreeMap<(Address, String), Annotation>, D::Error> {
            let items = Vec::<Annotation>::deserialize(d)?;
            Ok(items
                .into_iter()
                .map(|a| ((a.addr, a.key.clone()), a))
                .collect())
        }
    }

    pub mod relocations {
        use super::*;

        pub fn serialize<S: Serializer>(
            map: &BTreeMap<(Address, String), Relocation>,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            serialize_values(map, s)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<BTreeMap<(Address, String), Relocation>, D::Error> {
            let items = Vec::<Relocation>::deserialize(d)?;
            Ok(items
                .into_iter()
                .map(|r| ((r.addr, r.kind.clone()), r))
                .collect())
        }
    }

    pub mod context_paints {
        use super::*;

        type PaintMap = BTreeMap<(AddressSpaceId, u64, u64), ContextPaint>;

        pub fn serialize<S: Serializer>(map: &PaintMap, s: S) -> Result<S::Ok, S::Error> {
            serialize_values(map, s)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<PaintMap, D::Error> {
            let items = Vec::<ContextPaint>::deserialize(d)?;
            Ok(items
                .into_iter()
                .map(|p| ((p.range.space, p.range.start, p.range.end), p))
                .collect())
        }
    }

    pub mod indirect_edges {
        use super::*;

        pub fn serialize<S: Serializer>(
            map: &BTreeMap<(Address, Address), IndirectEdge>,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            serialize_values(map, s)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<BTreeMap<(Address, Address), IndirectEdge>, D::Error> {
            let items = Vec::<IndirectEdge>::deserialize(d)?;
            Ok(items.into_iter().map(|e| ((e.from, e.to), e)).collect())
        }
    }

    pub mod call_fixups {
        use super::*;

        pub fn serialize<S: Serializer>(
            map: &BTreeMap<Address, CallFixupRef>,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            serialize_values(map, s)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<BTreeMap<Address, CallFixupRef>, D::Error> {
            let items = Vec::<CallFixupRef>::deserialize(d)?;
            Ok(items.into_iter().map(|f| (f.target, f)).collect())
        }
    }
}

/// Complete immutable program state at a single [`crate::RevisionId`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramSnapshot {
    /// Target architecture identifier.
    pub arch: ArchId,
    /// Default program endianness.
    pub endian: Endianness,
    /// Registered address spaces indexed by [`AddressSpaceId`].
    pub spaces: BTreeMap<AddressSpaceId, SpaceInfo>,
    /// Segmented memory image across all address spaces.
    pub memory: MemoryImage,
    /// Content-indexed type store.
    pub types: TypeStore,
    /// Symbols indexed by [`SymbolId`].
    pub symbols: BTreeMap<SymbolId, Symbol>,
    /// Functions indexed by [`FuncId`].
    pub functions: BTreeMap<FuncId, Function>,
    /// Annotations indexed by `(address, key)`.
    #[serde(with = "seq_maps::annotations")]
    pub annotations: BTreeMap<(Address, String), Annotation>,
    /// Relocations indexed by `(address, kind)`.
    #[serde(with = "seq_maps::relocations")]
    pub relocations: BTreeMap<(Address, String), Relocation>,
    /// Decoder context overrides indexed by `(space, start, end)`.
    #[serde(with = "seq_maps::context_paints")]
    pub context_paints: BTreeMap<(AddressSpaceId, u64, u64), ContextPaint>,
    /// Resolved indirect control-flow edges indexed by `(from, to)`.
    #[serde(with = "seq_maps::indirect_edges")]
    pub indirect_edges: BTreeMap<(Address, Address), IndirectEdge>,
    /// Named call-fixup references indexed by target address.
    #[serde(with = "seq_maps::call_fixups")]
    pub call_fixups: BTreeMap<Address, CallFixupRef>,
    pub(crate) next_symbol_id: u64,
    pub(crate) next_func_id: u64,
}

impl ProgramSnapshot {
    pub(crate) fn empty(arch: ArchId, endian: Endianness) -> Self {
        Self {
            arch,
            endian,
            spaces: BTreeMap::new(),
            memory: MemoryImage::new(),
            types: TypeStore::new(),
            symbols: BTreeMap::new(),
            functions: BTreeMap::new(),
            annotations: BTreeMap::new(),
            relocations: BTreeMap::new(),
            context_paints: BTreeMap::new(),
            indirect_edges: BTreeMap::new(),
            call_fixups: BTreeMap::new(),
            next_symbol_id: 1,
            next_func_id: 1,
        }
    }

    pub(crate) fn with_default_ram(arch: ArchId, endian: Endianness) -> Self {
        let mut snap = Self::empty(arch, endian);
        let addr_bytes = arch.default_pointer_bytes().unwrap_or(8);
        let ram = SpaceInfo {
            id: DEFAULT_RAM_SPACE,
            name: "ram".to_string(),
            kind: AddressSpaceKind::Ram,
            addr_bytes,
            wordsize: 1,
            big_endian: endian == Endianness::Big,
            is_default: true,
        };
        snap.spaces.insert(DEFAULT_RAM_SPACE, ram);
        snap
    }

    pub(crate) fn placeholder() -> Self {
        Self::empty(ArchId::Custom(0), Endianness::Little)
    }

    /// Compute the deterministic 256-bit BLAKE3 digest of this canonical snapshot.
    ///
    /// Streams `postcard`-encoded bytes directly into BLAKE3 with zero intermediate
    /// buffer allocation.
    pub fn compute_digest(&self) -> Result<[u8; 32], ProgramError> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(SNAPSHOT_DIGEST_DOMAIN);
        postcard::serialize_with_flavor(self, Blake3Flavor(&mut hasher))
            .map_err(|err| ProgramError::WalCodec(err.to_string()))?;
        Ok(*hasher.finalize().as_bytes())
    }

    pub(crate) fn space_endian(&self, space: AddressSpaceId) -> Endianness {
        self.spaces
            .get(&space)
            .map_or(self.endian, SpaceInfo::endianness)
    }

    fn require_space(&self, referrer: &str, space: AddressSpaceId) -> Result<(), ProgramError> {
        if self.spaces.contains_key(&space) {
            Ok(())
        } else {
            Err(ProgramError::DanglingReference {
                referrer: referrer.to_string(),
                target: space.to_string(),
            })
        }
    }

    fn require_type(&self, referrer: &str, ty: TypeId) -> Result<(), ProgramError> {
        if self.types.contains(ty) {
            Ok(())
        } else {
            Err(ProgramError::DanglingReference {
                referrer: referrer.to_string(),
                target: ty.to_string(),
            })
        }
    }

    fn require_symbol(&self, referrer: &str, sym: SymbolId) -> Result<(), ProgramError> {
        if self.symbols.contains_key(&sym) {
            Ok(())
        } else {
            Err(ProgramError::DanglingReference {
                referrer: referrer.to_string(),
                target: sym.to_string(),
            })
        }
    }

    pub(crate) fn ensure_space_unused(&self, id: AddressSpaceId) -> Result<(), ProgramError> {
        if let Some(seg) = self.memory.segments_in_space(id).next() {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: format!("segment `{}`", seg.name),
            });
        }
        if let Some((&sym_id, _)) = self.symbols.iter().find(|(_, s)| s.addr.space == id) {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: sym_id.to_string(),
            });
        }
        if let Some((&func_id, _)) = self.functions.iter().find(|(_, f)| f.entry.space == id) {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: func_id.to_string(),
            });
        }
        if let Some(((addr, key), _)) = self.annotations.iter().find(|((a, _), _)| a.space == id) {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: format!("annotation {addr}:{key}"),
            });
        }
        if let Some(((addr, kind), _)) = self.relocations.iter().find(|((a, _), r)| {
            a.space == id || r.target_addr.is_some_and(|target| target.space == id)
        }) {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: format!("relocation {addr}:{kind}"),
            });
        }
        if let Some((_, paint)) = self.context_paints.iter().find(|((s, _, _), _)| *s == id) {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: format!("context_paint {}", paint.range),
            });
        }
        if let Some((_, edge)) = self
            .indirect_edges
            .iter()
            .find(|(_, e)| e.from.space == id || e.to.space == id)
        {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: format!("indirect_edge {} -> {}", edge.from, edge.to),
            });
        }
        if let Some((_, fixup)) = self.call_fixups.iter().find(|(a, _)| a.space == id) {
            return Err(ProgramError::InUse {
                target: id.to_string(),
                referrer: format!("call_fixup {} ({})", fixup.target, fixup.fixup_name),
            });
        }
        Ok(())
    }

    pub(crate) fn ensure_types_unreferenced_by_entities(
        &self,
        removed: &BTreeSet<TypeId>,
    ) -> Result<(), ProgramError> {
        for (&sym_id, sym) in &self.symbols {
            if let Some(ty) = sym.ty
                && removed.contains(&ty)
            {
                return Err(ProgramError::InUse {
                    target: ty.to_string(),
                    referrer: sym_id.to_string(),
                });
            }
        }
        for (&func_id, func) in &self.functions {
            if let Some(sig) = func.signature
                && removed.contains(&sig)
            {
                return Err(ProgramError::InUse {
                    target: sig.to_string(),
                    referrer: func_id.to_string(),
                });
            }
        }
        Ok(())
    }

    /// Verify all structural, key-alignment, and cross-entity referential integrity invariants.
    pub fn validate_integrity(&self) -> Result<(), ProgramError> {
        let mut seen_names = BTreeSet::new();
        for (&id, info) in &self.spaces {
            info.validate()?;
            if info.id != id {
                return Err(ProgramError::DanglingReference {
                    referrer: format!("space entry {id}"),
                    target: info.id.to_string(),
                });
            }
            if !seen_names.insert(info.name.as_str()) {
                return Err(ProgramError::DuplicateSpaceName(info.name.clone()));
            }
        }
        self.memory.validate()?;
        for seg in self.memory.segments() {
            self.require_space(&format!("segment `{}`", seg.name), seg.range.space)?;
        }
        self.types.validate_all()?;
        for (&id, sym) in &self.symbols {
            if sym.id != id {
                return Err(ProgramError::DanglingReference {
                    referrer: format!("symbol map key {id}"),
                    target: sym.id.to_string(),
                });
            }
            sym.provenance.confidence.validate()?;
            self.require_space(&id.to_string(), sym.addr.space)?;
            if let Some(ty) = sym.ty {
                self.require_type(&id.to_string(), ty)?;
            }
        }
        for (&id, func) in &self.functions {
            if func.id != id {
                return Err(ProgramError::DanglingReference {
                    referrer: format!("function map key {id}"),
                    target: func.id.to_string(),
                });
            }
            func.provenance.confidence.validate()?;
            self.require_space(&id.to_string(), func.entry.space)?;
            if let Some(sig) = func.signature {
                self.require_type(&id.to_string(), sig)?;
            }
        }
        for ((addr, key), ann) in &self.annotations {
            if ann.addr != *addr || ann.key != *key {
                return Err(ProgramError::DanglingReference {
                    referrer: format!("annotation map key {addr}:{key}"),
                    target: format!("{}:{}", ann.addr, ann.key),
                });
            }
            ann.provenance.confidence.validate()?;
            self.require_space(&format!("annotation {addr}:{key}"), ann.addr.space)?;
        }
        for ((addr, kind), reloc) in &self.relocations {
            let label = format!("relocation {addr}:{kind}");
            if reloc.addr != *addr || reloc.kind != *kind {
                return Err(ProgramError::DanglingReference {
                    referrer: label,
                    target: format!("{}:{}", reloc.addr, reloc.kind),
                });
            }
            reloc.provenance.confidence.validate()?;
            self.require_space(&label, reloc.addr.space)?;
            if let Some(sym_id) = reloc.target_symbol {
                self.require_symbol(&label, sym_id)?;
            }
            if let Some(target_addr) = reloc.target_addr {
                self.require_space(&label, target_addr.space)?;
            }
        }
        for (&(space, start, end), paint) in &self.context_paints {
            paint.range.validate()?;
            if (paint.range.space, paint.range.start, paint.range.end) != (space, start, end) {
                return Err(ProgramError::DanglingReference {
                    referrer: format!("context_paint map key {space}:[{start:#x}, {end:#x})"),
                    target: paint.range.to_string(),
                });
            }
            paint.provenance.confidence.validate()?;
            self.require_space(&format!("context_paint {}", paint.range), paint.range.space)?;
        }
        for (&(from, to), edge) in &self.indirect_edges {
            let label = format!("indirect_edge {from} -> {to}");
            if (edge.from, edge.to) != (from, to) {
                return Err(ProgramError::DanglingReference {
                    referrer: label,
                    target: format!("{} -> {}", edge.from, edge.to),
                });
            }
            edge.provenance.confidence.validate()?;
            self.require_space(&label, edge.from.space)?;
            self.require_space(&label, edge.to.space)?;
        }
        for (&target, fixup) in &self.call_fixups {
            let label = format!("call_fixup {target} ({})", fixup.fixup_name);
            if fixup.target != target {
                return Err(ProgramError::DanglingReference {
                    referrer: label,
                    target: fixup.target.to_string(),
                });
            }
            fixup.provenance.confidence.validate()?;
            self.require_space(&label, fixup.target.space)?;
        }
        Ok(())
    }

    pub(crate) fn apply_op(&mut self, op: &WalOp) -> Result<(), ProgramError> {
        match op {
            WalOp::SetArch(arch) => self.arch = *arch,
            WalOp::SetEndian(endian) => self.endian = *endian,
            WalOp::AddSpace(info) => {
                info.validate()?;
                if self.spaces.contains_key(&info.id) {
                    return Err(ProgramError::DuplicateSpace(info.id));
                }
                if self.spaces.values().any(|s| s.name == info.name) {
                    return Err(ProgramError::DuplicateSpaceName(info.name.clone()));
                }
                self.spaces.insert(info.id, info.clone());
            }
            WalOp::RemoveSpace(id) => {
                if !self.spaces.contains_key(id) {
                    return Err(ProgramError::UnknownSpace(*id));
                }
                self.ensure_space_unused(*id)?;
                self.spaces.remove(id);
            }
            WalOp::AddSegment(seg) => {
                self.require_space(&format!("segment `{}`", seg.name), seg.range.space)?;
                self.memory.add_segment(seg.clone())?;
            }
            WalOp::RemoveSegment(start) => {
                if self.memory.remove_segment(*start).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "segment",
                        id: start.to_string(),
                    });
                }
            }
            WalOp::PatchBytes { addr, data } => {
                self.memory.patch_bytes(*addr, data)?;
            }
            WalOp::PutType { id, def } => {
                self.types.put_with_id(*id, def.clone())?;
            }
            WalOp::RemoveType(id) => {
                let mut set = BTreeSet::new();
                set.insert(*id);
                self.ensure_types_unreferenced_by_entities(&set)?;
                let _removed = self.types.remove(*id)?;
            }
            WalOp::RemoveTypes(ids) => {
                let set: BTreeSet<TypeId> = ids.iter().copied().collect();
                self.ensure_types_unreferenced_by_entities(&set)?;
                self.types.remove_group(ids)?;
            }
            WalOp::PutSymbol(sym) => {
                sym.provenance.confidence.validate()?;
                self.require_space(&sym.id.to_string(), sym.addr.space)?;
                if let Some(ty) = sym.ty {
                    self.require_type(&sym.id.to_string(), ty)?;
                }
                if sym.id.0 >= self.next_symbol_id {
                    self.next_symbol_id = crate::id::next_nonzero_u64(sym.id.0);
                }
                self.symbols.insert(sym.id, sym.clone());
            }
            WalOp::RemoveSymbol(id) => {
                if let Some(((addr, kind), _)) = self
                    .relocations
                    .iter()
                    .find(|(_, r)| r.target_symbol == Some(*id))
                {
                    return Err(ProgramError::InUse {
                        target: id.to_string(),
                        referrer: format!("relocation {addr}:{kind}"),
                    });
                }
                if self.symbols.remove(id).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "symbol",
                        id: id.to_string(),
                    });
                }
            }
            WalOp::PutFunction(func) => {
                func.provenance.confidence.validate()?;
                self.require_space(&func.id.to_string(), func.entry.space)?;
                if let Some(sig) = func.signature {
                    self.require_type(&func.id.to_string(), sig)?;
                }
                if func.id.0 >= self.next_func_id {
                    self.next_func_id = crate::id::next_nonzero_u64(func.id.0);
                }
                self.functions.insert(func.id, func.clone());
            }
            WalOp::RemoveFunction(id) => {
                if self.functions.remove(id).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "function",
                        id: id.to_string(),
                    });
                }
            }
            WalOp::PutAnnotation(ann) => {
                ann.provenance.confidence.validate()?;
                self.require_space(
                    &format!("annotation {}:{}", ann.addr, ann.key),
                    ann.addr.space,
                )?;
                self.annotations
                    .insert((ann.addr, ann.key.clone()), ann.clone());
            }
            WalOp::RemoveAnnotation { addr, key } => {
                if self.annotations.remove(&(*addr, key.clone())).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "annotation",
                        id: format!("{addr}:{key}"),
                    });
                }
            }
            WalOp::PutRelocation(reloc) => {
                let label = format!("relocation {}:{}", reloc.addr, reloc.kind);
                reloc.provenance.confidence.validate()?;
                self.require_space(&label, reloc.addr.space)?;
                if let Some(sym_id) = reloc.target_symbol {
                    self.require_symbol(&label, sym_id)?;
                }
                if let Some(target_addr) = reloc.target_addr {
                    self.require_space(&label, target_addr.space)?;
                }
                self.relocations
                    .insert((reloc.addr, reloc.kind.clone()), reloc.clone());
            }
            WalOp::RemoveRelocation { addr, kind } => {
                if self.relocations.remove(&(*addr, kind.clone())).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "relocation",
                        id: format!("{addr}:{kind}"),
                    });
                }
            }
            WalOp::PutContextPaint(paint) => {
                paint.range.validate()?;
                paint.provenance.confidence.validate()?;
                self.require_space(&format!("context_paint {}", paint.range), paint.range.space)?;
                self.context_paints.insert(
                    (paint.range.space, paint.range.start, paint.range.end),
                    paint.clone(),
                );
            }
            WalOp::RemoveContextPaint(range) => {
                if self
                    .context_paints
                    .remove(&(range.space, range.start, range.end))
                    .is_none()
                {
                    return Err(ProgramError::NotFound {
                        kind: "context_paint",
                        id: range.to_string(),
                    });
                }
            }
            WalOp::PutIndirectEdge(edge) => {
                let label = format!("indirect_edge {} -> {}", edge.from, edge.to);
                edge.provenance.confidence.validate()?;
                self.require_space(&label, edge.from.space)?;
                self.require_space(&label, edge.to.space)?;
                self.indirect_edges
                    .insert((edge.from, edge.to), edge.clone());
            }
            WalOp::RemoveIndirectEdge { from, to } => {
                if self.indirect_edges.remove(&(*from, *to)).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "indirect_edge",
                        id: format!("{from} -> {to}"),
                    });
                }
            }
            WalOp::PutCallFixup(fixup) => {
                let label = format!("call_fixup {} ({})", fixup.target, fixup.fixup_name);
                fixup.provenance.confidence.validate()?;
                self.require_space(&label, fixup.target.space)?;
                self.call_fixups.insert(fixup.target, fixup.clone());
            }
            WalOp::RemoveCallFixup(target) => {
                if self.call_fixups.remove(target).is_none() {
                    return Err(ProgramError::NotFound {
                        kind: "call_fixup",
                        id: target.to_string(),
                    });
                }
            }
        }
        Ok(())
    }
}
