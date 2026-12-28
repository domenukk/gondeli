//! Copy-on-write mutation transaction [`ProgramTx`] with auto-rollback on `Drop`.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::db::{IndexDelta, ProgramDb};
use crate::entities::{
    Annotation, CallFixupRef, ContextPaint, Function, IndirectEdge, Relocation, Symbol, SymbolKind,
};
use crate::error::ProgramError;
use crate::id::{
    AddrRange, Address, AddressSpaceId, ArchId, Endianness, FuncId, Provenance, RevisionId,
    SpaceInfo, SymbolId, TypeId,
};
use crate::memory::Segment;
use crate::snapshot::ProgramSnapshot;
use crate::types::{FieldDef, TypeDef};
use crate::wal::{WalOp, WalRecord};

/// Copy-on-write mutation transaction against a [`ProgramDb`].
///
/// Dropping a `ProgramTx` without calling [`Self::commit`] discards all staged edits.
pub struct ProgramTx<'a> {
    db: &'a mut ProgramDb,
    working: ProgramSnapshot,
    pending_symbol_id: u64,
    pending_func_id: u64,
    ops: Vec<WalOp>,
    index_deltas: Vec<IndexDelta>,
    committed: bool,
}

impl Drop for ProgramTx<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.ops.clear();
        }
    }
}

impl<'a> ProgramTx<'a> {
    pub(crate) fn new(db: &'a mut ProgramDb) -> Self {
        let working = (*db.head).clone();
        let pending_symbol_id = working.next_symbol_id;
        let pending_func_id = working.next_func_id;
        Self {
            db,
            working,
            pending_symbol_id,
            pending_func_id,
            ops: Vec::new(),
            index_deltas: Vec::new(),
            committed: false,
        }
    }

    /// Return the revision on which this transaction is based.
    #[must_use]
    pub const fn base_revision(&self) -> RevisionId {
        self.db.revision
    }

    /// Inspect the uncommitted working snapshot (read-your-own-writes).
    #[must_use]
    pub const fn snapshot(&self) -> &ProgramSnapshot {
        &self.working
    }

    fn apply_and_record(&mut self, op: WalOp) -> Result<(), ProgramError> {
        let delta = match &op {
            WalOp::PutSymbol(sym) => {
                let prev = self.working.symbols.get(&sym.id);
                Some(IndexDelta::PutSymbol {
                    id: sym.id,
                    old_addr: prev.map(|s| s.addr),
                    old_name: prev.map(|s| s.name.clone()),
                    new_addr: sym.addr,
                    new_name: sym.name.clone(),
                })
            }
            WalOp::RemoveSymbol(id) => {
                self.working
                    .symbols
                    .get(id)
                    .map(|prev| IndexDelta::RemoveSymbol {
                        id: *id,
                        old_addr: prev.addr,
                        old_name: prev.name.clone(),
                    })
            }
            WalOp::PutFunction(func) => {
                let prev = self.working.functions.get(&func.id);
                Some(IndexDelta::PutFunction {
                    id: func.id,
                    old_entry: prev.map(|f| f.entry),
                    old_name: prev.map(|f| f.name.clone()),
                    new_entry: func.entry,
                    new_name: func.name.clone(),
                })
            }
            WalOp::RemoveFunction(id) => {
                self.working
                    .functions
                    .get(id)
                    .map(|prev| IndexDelta::RemoveFunction {
                        id: *id,
                        old_entry: prev.entry,
                        old_name: prev.name.clone(),
                    })
            }
            _ => None,
        };
        self.working.apply_op(&op)?;
        if let Some(d) = delta {
            self.index_deltas.push(d);
        }
        self.ops.push(op);
        Ok(())
    }

    /// Allocate the next unused [`SymbolId`] within this transaction.
    ///
    /// Calling this method without subsequently calling [`Self::put_symbol`] does not
    /// mutate the committed snapshot or affect the WAL revision digest.
    pub fn alloc_symbol_id(&mut self) -> SymbolId {
        let start = self.pending_symbol_id.max(1);
        let mut candidate = start;
        while self.working.symbols.contains_key(&SymbolId(candidate)) {
            candidate = crate::id::next_nonzero_u64(candidate);
            assert_ne!(candidate, start, "symbol ID space exhausted");
        }
        self.pending_symbol_id = crate::id::next_nonzero_u64(candidate);
        SymbolId(candidate)
    }

    /// Allocate the next unused [`FuncId`] within this transaction.
    ///
    /// Calling this method without subsequently calling [`Self::put_function`] does not
    /// mutate the committed snapshot or affect the WAL revision digest.
    pub fn alloc_func_id(&mut self) -> FuncId {
        let start = self.pending_func_id.max(1);
        let mut candidate = start;
        while self.working.functions.contains_key(&FuncId(candidate)) {
            candidate = crate::id::next_nonzero_u64(candidate);
            assert_ne!(candidate, start, "function ID space exhausted");
        }
        self.pending_func_id = crate::id::next_nonzero_u64(candidate);
        FuncId(candidate)
    }

    /// Set the program architecture identifier.
    pub fn set_arch(&mut self, arch: ArchId) {
        self.working.arch = arch;
        self.ops.push(WalOp::SetArch(arch));
    }

    /// Set the program default endianness.
    pub fn set_endian(&mut self, endian: Endianness) {
        self.working.endian = endian;
        self.ops.push(WalOp::SetEndian(endian));
    }

    /// Register a new address space.
    pub fn add_space(&mut self, info: SpaceInfo) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::AddSpace(info))
    }

    /// Remove an address space that is no longer referenced by any entity or segment.
    pub fn remove_space(&mut self, id: AddressSpaceId) -> Result<SpaceInfo, ProgramError> {
        let Some(existing) = self.working.spaces.get(&id).cloned() else {
            return Err(ProgramError::UnknownSpace(id));
        };
        self.working.ensure_space_unused(id)?;
        self.working.spaces.remove(&id);
        self.ops.push(WalOp::RemoveSpace(id));
        Ok(existing)
    }

    /// Insert a validated, non-overlapping memory segment.
    pub fn add_segment(&mut self, seg: Segment) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::AddSegment(seg))
    }

    /// Remove and return the segment starting at `start`.
    pub fn remove_segment(&mut self, start: Address) -> Result<Segment, ProgramError> {
        let Some(seg) = self.working.memory.remove_segment(start) else {
            return Err(ProgramError::NotFound {
                kind: "segment",
                id: start.to_string(),
            });
        };
        self.ops.push(WalOp::RemoveSegment(start));
        Ok(seg)
    }

    /// Write `data` starting at `addr` (alias for [`Self::patch_bytes`]).
    pub fn write_bytes(&mut self, addr: Address, data: &[u8]) -> Result<(), ProgramError> {
        self.patch_bytes(addr, data)
    }

    /// Atomically patch `data` starting at `addr` across contiguous mapped segments.
    pub fn patch_bytes(&mut self, addr: Address, data: &[u8]) -> Result<(), ProgramError> {
        if data.is_empty() {
            return Ok(());
        }
        self.working.memory.patch_bytes(addr, data)?;
        self.ops.push(WalOp::PatchBytes {
            addr,
            data: data.to_vec(),
        });
        Ok(())
    }

    /// Intern `def` into the type store (deduplicating identical non-`Opaque` types).
    pub fn intern_type(&mut self, def: TypeDef) -> Result<TypeId, ProgramError> {
        let (id, is_new) = self.working.types.intern_with_status(def.clone())?;
        if is_new {
            self.ops.push(WalOp::PutType { id, def });
        }
        Ok(id)
    }

    /// Insert or finalize `def` at an explicit non-zero [`TypeId`] (preserving persisted IDs).
    pub fn put_type_with_id(&mut self, id: TypeId, def: TypeDef) -> Result<(), ProgramError> {
        if id.0 == 0 {
            return Err(ProgramError::InvalidStructDefinition {
                id,
                reason: String::from("TypeId(0) is reserved"),
            });
        }
        self.working.types.put_with_id(id, def.clone())?;
        self.ops.push(WalOp::PutType { id, def });
        Ok(())
    }

    /// Allocate a fresh [`TypeDef::Opaque`] forward declaration for a struct.
    pub fn declare_struct(&mut self, name: impl Into<String>) -> TypeId {
        let name = name.into();
        let id = self.working.types.declare_struct(name.clone());
        self.ops.push(WalOp::PutType {
            id,
            def: TypeDef::Opaque { name },
        });
        id
    }

    /// Allocate a fresh [`TypeDef::Opaque`] forward declaration for a union.
    pub fn declare_union(&mut self, name: impl Into<String>) -> TypeId {
        self.declare_struct(name)
    }

    /// Finalize a forward-declared struct slot into a concrete [`TypeDef::Struct`].
    pub fn define_struct(
        &mut self,
        id: TypeId,
        fields: Vec<FieldDef>,
        size: u64,
        align: u32,
        is_packed: bool,
    ) -> Result<(), ProgramError> {
        let def = self
            .working
            .types
            .define_struct(id, fields, size, align, is_packed)?;
        self.ops.push(WalOp::PutType { id, def });
        Ok(())
    }

    /// Finalize a forward-declared union slot into a concrete [`TypeDef::Union`].
    pub fn define_union(
        &mut self,
        id: TypeId,
        fields: Vec<FieldDef>,
        size: u64,
        align: u32,
    ) -> Result<(), ProgramError> {
        let def = self.working.types.define_union(id, fields, size, align)?;
        self.ops.push(WalOp::PutType { id, def });
        Ok(())
    }

    /// Remove a type if no other type, symbol, or function references it.
    pub fn remove_type(&mut self, id: TypeId) -> Result<TypeDef, ProgramError> {
        let mut set = BTreeSet::new();
        set.insert(id);
        self.working.ensure_types_unreferenced_by_entities(&set)?;
        let removed = self.working.types.remove(id)?;
        self.ops.push(WalOp::RemoveType(id));
        Ok(removed)
    }

    /// Atomically remove a group of mutually referencing types if nothing outside `ids`
    /// (other types, symbols, or functions) references any member of `ids`.
    pub fn remove_type_group(&mut self, ids: &[TypeId]) -> Result<(), ProgramError> {
        if ids.is_empty() {
            return Ok(());
        }
        let set: BTreeSet<TypeId> = ids.iter().copied().collect();
        self.working.ensure_types_unreferenced_by_entities(&set)?;
        self.working.types.remove_group(ids)?;
        self.ops.push(WalOp::RemoveTypes(set.into_iter().collect()));
        Ok(())
    }

    /// Allocate a fresh [`SymbolId`] and insert a new symbol.
    pub fn add_symbol(
        &mut self,
        name: impl Into<String>,
        addr: Address,
        size: u64,
        kind: SymbolKind,
        ty: Option<TypeId>,
        provenance: Provenance,
    ) -> Result<SymbolId, ProgramError> {
        let saved_pending = self.pending_symbol_id;
        let id = self.alloc_symbol_id();
        let sym = Symbol {
            id,
            name: name.into(),
            addr,
            size,
            kind,
            ty,
            provenance,
        };
        if let Err(err) = self.put_symbol(sym) {
            self.pending_symbol_id = saved_pending;
            return Err(err);
        }
        Ok(id)
    }

    /// Insert or replace a symbol with an explicit [`SymbolId`].
    pub fn put_symbol(&mut self, sym: Symbol) -> Result<(), ProgramError> {
        let raw_id = sym.id.0;
        self.apply_and_record(WalOp::PutSymbol(sym))?;
        if raw_id >= self.pending_symbol_id {
            self.pending_symbol_id = crate::id::next_nonzero_u64(raw_id);
        }
        Ok(())
    }

    /// Remove and return a symbol if no relocation references it.
    pub fn remove_symbol(&mut self, id: SymbolId) -> Result<Symbol, ProgramError> {
        let Some(existing) = self.working.symbols.get(&id).cloned() else {
            return Err(ProgramError::NotFound {
                kind: "symbol",
                id: id.to_string(),
            });
        };
        self.apply_and_record(WalOp::RemoveSymbol(id))?;
        Ok(existing)
    }

    /// Allocate a fresh [`FuncId`] and insert a new function.
    pub fn add_function(
        &mut self,
        entry: Address,
        name: impl Into<String>,
        size: Option<u64>,
        signature: Option<TypeId>,
        provenance: Provenance,
    ) -> Result<FuncId, ProgramError> {
        let saved_pending = self.pending_func_id;
        let id = self.alloc_func_id();
        let func = Function::new(id, entry, name, provenance)
            .with_size(size)
            .with_signature(signature);
        if let Err(err) = self.put_function(func) {
            self.pending_func_id = saved_pending;
            return Err(err);
        }
        Ok(id)
    }

    /// Insert or replace a function with an explicit [`FuncId`].
    pub fn put_function(&mut self, func: Function) -> Result<(), ProgramError> {
        let raw_id = func.id.0;
        self.apply_and_record(WalOp::PutFunction(func))?;
        if raw_id >= self.pending_func_id {
            self.pending_func_id = crate::id::next_nonzero_u64(raw_id);
        }
        Ok(())
    }

    /// Remove and return a function by [`FuncId`].
    pub fn remove_function(&mut self, id: FuncId) -> Result<Function, ProgramError> {
        let Some(existing) = self.working.functions.get(&id).cloned() else {
            return Err(ProgramError::NotFound {
                kind: "function",
                id: id.to_string(),
            });
        };
        self.apply_and_record(WalOp::RemoveFunction(id))?;
        Ok(existing)
    }

    /// Insert or replace an annotation at `(ann.addr, ann.key)`.
    pub fn put_annotation(&mut self, ann: Annotation) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::PutAnnotation(ann))
    }

    /// Remove and return an annotation by `(addr, key)`.
    pub fn remove_annotation(
        &mut self,
        addr: Address,
        key: &str,
    ) -> Result<Annotation, ProgramError> {
        let Some(existing) = self
            .working
            .annotations
            .get(&(addr, key.to_string()))
            .cloned()
        else {
            return Err(ProgramError::NotFound {
                kind: "annotation",
                id: format!("{addr}:{key}"),
            });
        };
        self.apply_and_record(WalOp::RemoveAnnotation {
            addr,
            key: key.to_string(),
        })?;
        Ok(existing)
    }

    /// Insert or replace a relocation at `(reloc.addr, reloc.kind)`.
    pub fn put_relocation(&mut self, reloc: Relocation) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::PutRelocation(reloc))
    }

    /// Remove and return a relocation by `(addr, kind)`.
    pub fn remove_relocation(
        &mut self,
        addr: Address,
        kind: &str,
    ) -> Result<Relocation, ProgramError> {
        let Some(existing) = self
            .working
            .relocations
            .get(&(addr, kind.to_string()))
            .cloned()
        else {
            return Err(ProgramError::NotFound {
                kind: "relocation",
                id: format!("{addr}:{kind}"),
            });
        };
        self.apply_and_record(WalOp::RemoveRelocation {
            addr,
            kind: kind.to_string(),
        })?;
        Ok(existing)
    }

    /// Insert or replace a decoder context paint.
    pub fn put_context_paint(&mut self, paint: ContextPaint) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::PutContextPaint(paint))
    }

    /// Remove and return a decoder context paint by exact range.
    pub fn remove_context_paint(&mut self, range: AddrRange) -> Result<ContextPaint, ProgramError> {
        let Some(existing) = self
            .working
            .context_paints
            .get(&(range.space, range.start, range.end))
            .cloned()
        else {
            return Err(ProgramError::NotFound {
                kind: "context_paint",
                id: range.to_string(),
            });
        };
        self.apply_and_record(WalOp::RemoveContextPaint(range))?;
        Ok(existing)
    }

    /// Insert or replace a resolved indirect control-flow edge.
    pub fn put_indirect_edge(&mut self, edge: IndirectEdge) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::PutIndirectEdge(edge))
    }

    /// Remove and return a resolved indirect control-flow edge.
    pub fn remove_indirect_edge(
        &mut self,
        from: Address,
        to: Address,
    ) -> Result<IndirectEdge, ProgramError> {
        let Some(existing) = self.working.indirect_edges.get(&(from, to)).cloned() else {
            return Err(ProgramError::NotFound {
                kind: "indirect_edge",
                id: format!("{from} -> {to}"),
            });
        };
        self.apply_and_record(WalOp::RemoveIndirectEdge { from, to })?;
        Ok(existing)
    }

    /// Insert or replace a call-fixup reference at `fixup.target`.
    pub fn put_call_fixup(&mut self, fixup: CallFixupRef) -> Result<(), ProgramError> {
        self.apply_and_record(WalOp::PutCallFixup(fixup))
    }

    /// Remove and return a call-fixup reference by target address.
    pub fn remove_call_fixup(&mut self, target: Address) -> Result<CallFixupRef, ProgramError> {
        let Some(existing) = self.working.call_fixups.get(&target).cloned() else {
            return Err(ProgramError::NotFound {
                kind: "call_fixup",
                id: target.to_string(),
            });
        };
        self.apply_and_record(WalOp::RemoveCallFixup(target))?;
        Ok(existing)
    }

    /// Explicitly abort this transaction, discarding all staged mutations.
    pub fn rollback(self) {
        drop(self);
    }

    /// Validate integrity, append a checksummed WAL record (if a WAL is attached), and
    /// atomically advance [`ProgramDb`] to the new [`RevisionId`].
    ///
    /// If no operations were recorded, returns the unchanged current [`RevisionId`] without
    /// appending an empty WAL record. If WAL append fails, the database head stays unchanged.
    pub fn commit(mut self) -> Result<RevisionId, ProgramError> {
        if self.ops.is_empty() {
            self.committed = true;
            return Ok(self.db.revision);
        }
        self.working.validate_integrity()?;
        let new_digest = self.working.compute_digest()?;
        let next_seq = self
            .db
            .revision
            .seq
            .checked_add(1)
            .ok_or(ProgramError::SequenceOverflow)?;
        if let Some(wal) = self.db.wal.as_mut() {
            let record = WalRecord {
                seq: next_seq,
                parent_digest: self.db.revision.digest,
                new_digest,
                ops: core::mem::take(&mut self.ops),
            };
            wal.append(&record)?;
        }
        let working = core::mem::replace(&mut self.working, ProgramSnapshot::placeholder());
        self.db.head = Arc::new(working);
        if !self.index_deltas.is_empty() {
            let indices = Arc::make_mut(&mut self.db.indices);
            for delta in self.index_deltas.drain(..) {
                indices.apply_delta(delta);
            }
        }
        self.db.revision = RevisionId {
            seq: next_seq,
            digest: new_digest,
        };
        self.committed = true;
        Ok(self.db.revision)
    }
}
