// SPDX-License-Identifier: MIT OR Apache-2.0
//! Export and backward-compatible import of custom address `spaces`, `relocations`,
//! `context_paints`, and `call_fixups` shards for [`crate::vcs::layout`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, CallFixupRef, ContextPaint, Endianness, ProgramDb,
    ProgramTx, ProgramView, Relocation, SpaceInfo, SymbolId,
};

use crate::error::AgentError;
use crate::vcs::layout::{
    ShardBuckets, collect_shard_kind, fmt_addr_key, insert_bucket, parse_u64_hex,
};
use crate::vcs::layout_schema::{
    ShardCallFixup, ShardContextPaint, ShardProvenance, ShardRelocation, ShardSpace, ShardTree,
};
use crate::vcs::vcs_err;

/// Mapping recorded during symbol import so relocations stay bound to the right [`SymbolId`]
/// even when concurrent users introduced colliding numeric symbol IDs.
#[derive(Default)]
pub(crate) struct SymbolImportMap {
    pub(crate) key_to_id: BTreeMap<String, SymbolId>,
    pub(crate) id_remap: BTreeMap<u64, SymbolId>,
}

/// Append optional `spaces` (only when different from the default RAM-only layout), `relocations`,
/// `context_paints`, and `call_fixups` records into `buckets`.
pub(crate) fn export_extra_shards(
    view: &ProgramView,
    buckets: &mut ShardBuckets,
    sym_key_by_id: &BTreeMap<SymbolId, String>,
    timestamp_ms: u64,
) -> Result<(), AgentError> {
    let default_db = ProgramDb::new(view.arch(), view.endian());
    let default_view = default_db.view();
    if view.spaces() != default_view.spaces() {
        for sp in view.spaces().values() {
            let key = format!("s{}", sp.id.0);
            let rec = ShardSpace {
                id: sp.id.0,
                name: sp.name.clone(),
                kind: sp.kind,
                addr_bytes: sp.addr_bytes,
                wordsize: sp.wordsize,
                big_endian: sp.big_endian,
                is_default: sp.is_default,
            };
            insert_bucket(buckets, "spaces", key, &rec)?;
        }
    }

    for reloc in view.relocations() {
        let key = format!("{}|{}", fmt_addr_key(reloc.addr), reloc.kind);
        let rec = ShardRelocation {
            space: reloc.addr.space.0,
            addr: format!("{:#x}", reloc.addr.offset),
            size: reloc.size,
            kind: reloc.kind.clone(),
            target_symbol_id: reloc.target_symbol.map(|s| s.0),
            target_symbol_key: reloc
                .target_symbol
                .and_then(|s| sym_key_by_id.get(&s).cloned()),
            target_space: reloc.target_addr.map(|a| a.space.0),
            target_addr: reloc.target_addr.map(|a| format!("{:#x}", a.offset)),
            addend: reloc.addend,
            provenance: ShardProvenance::from_core(&reloc.provenance, timestamp_ms),
        };
        insert_bucket(buckets, "relocations", key, &rec)?;
    }

    for paint in view.context_paints() {
        let key = format!(
            "s{}:{:016x}-{:016x}",
            paint.range.space.0, paint.range.start, paint.range.end
        );
        let rec = ShardContextPaint {
            space: paint.range.space.0,
            start: format!("{:#x}", paint.range.start),
            end: format!("{:#x}", paint.range.end),
            mask: paint.mask,
            value: paint.value,
            provenance: ShardProvenance::from_core(&paint.provenance, timestamp_ms),
        };
        insert_bucket(buckets, "context_paints", key, &rec)?;
    }

    for fixup in view.call_fixups() {
        let key = fmt_addr_key(fixup.target);
        let rec = ShardCallFixup {
            space: fixup.target.space.0,
            target: format!("{:#x}", fixup.target.offset),
            fixup_name: fixup.fixup_name.clone(),
            provenance: ShardProvenance::from_core(&fixup.provenance, timestamp_ms),
        };
        insert_bucket(buckets, "call_fixups", key, &rec)?;
    }

    Ok(())
}

/// Construct a [`ProgramDb`] initialized with the persisted `spaces` shards when present, or the
/// standard default RAM space when absent (preserving compatibility with older repositories).
pub(crate) fn open_db_with_spaces(
    tree: &ShardTree,
    prefix: &str,
    arch: ArchId,
    endian: Endianness,
) -> Result<ProgramDb, AgentError> {
    let raw_spaces = collect_shard_kind(tree, prefix, "spaces")?;
    if raw_spaces.is_empty() {
        return Ok(ProgramDb::new(arch, endian));
    }
    let mut decoded: Vec<SpaceInfo> = Vec::with_capacity(raw_spaces.len());
    for (k, v) in raw_spaces {
        let rec: ShardSpace = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode space `{k}`: {err}")))?;
        let info = SpaceInfo::new(
            AddressSpaceId(rec.id),
            rec.name,
            rec.kind,
            rec.addr_bytes,
            rec.wordsize,
            rec.big_endian,
            rec.is_default,
        )?;
        decoded.push(info);
    }
    decoded.sort_by_key(|s| s.id);
    let mut db = ProgramDb::new_empty(arch, endian);
    let mut tx = db.begin();
    for info in decoded {
        tx.add_space(info)?;
    }
    let _rev = tx.commit()?;
    Ok(db)
}

/// Import optional `relocations`, `context_paints`, and `call_fixups` shards into `tx`.
///
/// Must be called after `symbols` have been inserted so `Relocation::target_symbol` references
/// resolve cleanly. Missing shard directories are treated as empty for backward compatibility.
pub(crate) fn import_extra_shards(
    tree: &ShardTree,
    prefix: &str,
    sym_map: &SymbolImportMap,
    tx: &mut ProgramTx<'_>,
) -> Result<(), AgentError> {
    for (k, v) in collect_shard_kind(tree, prefix, "relocations")? {
        let rec: ShardRelocation = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode relocation `{k}`: {err}")))?;
        let addr = Address::new(AddressSpaceId(rec.space), parse_u64_hex(&rec.addr)?);
        let target_symbol = if let Some(ref skey) = rec.target_symbol_key {
            Some(*sym_map.key_to_id.get(skey).ok_or_else(|| {
                vcs_err(format!(
                    "dangling target symbol key `{skey}` on relocation `{k}`"
                ))
            })?)
        } else {
            rec.target_symbol_id
                .map(|raw| sym_map.id_remap.get(&raw).copied().unwrap_or(SymbolId(raw)))
        };
        let target_addr = match (rec.target_space, rec.target_addr.as_deref()) {
            (Some(sp), Some(off)) => Some(Address::new(AddressSpaceId(sp), parse_u64_hex(off)?)),
            (None, None) => None,
            _ => {
                return Err(vcs_err(format!(
                    "relocation `{k}` has partial target_addr metadata"
                )));
            }
        };
        tx.put_relocation(Relocation {
            addr,
            size: rec.size,
            kind: rec.kind,
            target_symbol,
            target_addr,
            addend: rec.addend,
            provenance: rec.provenance.to_core()?,
        })?;
    }

    for (k, v) in collect_shard_kind(tree, prefix, "context_paints")? {
        let rec: ShardContextPaint = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode context_paint `{k}`: {err}")))?;
        let range = AddrRange::new(
            AddressSpaceId(rec.space),
            parse_u64_hex(&rec.start)?,
            parse_u64_hex(&rec.end)?,
        )?;
        tx.put_context_paint(ContextPaint {
            range,
            mask: rec.mask,
            value: rec.value,
            provenance: rec.provenance.to_core()?,
        })?;
    }

    for (k, v) in collect_shard_kind(tree, prefix, "call_fixups")? {
        let rec: ShardCallFixup = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode call_fixup `{k}`: {err}")))?;
        let target = Address::new(AddressSpaceId(rec.space), parse_u64_hex(&rec.target)?);
        tx.put_call_fixup(CallFixupRef {
            target,
            fixup_name: rec.fixup_name,
            provenance: rec.provenance.to_core()?,
        })?;
    }

    Ok(())
}
