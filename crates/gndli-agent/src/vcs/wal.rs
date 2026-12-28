//! Durable WAL checkpointing and crash recovery helpers enforcing `WAL -> TOML -> jj` ordering.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use gndli_core::{
    FieldDef, FileWal, ParamDef, ProgramDb, ProgramSnapshot, TargetId, TypeDef, TypeId, WalOp,
    WalRecord, WalSink,
};

use crate::error::AgentError;
use crate::vcs::layout::{
    TargetManifest, export_program_to_dir, import_dir_to_program, repair_type_uids_on_disk,
};
use crate::vcs::repo_types::{WalStateFile, WalTargetCursor};
use crate::vcs::type_uid::{kahn_topo_order, non_agg_type_deps};
use crate::vcs::{
    MAX_BLOB_BYTES, MAX_SHARD_BYTES, atomic_write_file, hex32, now_unix_ms, read_file_bounded,
    vcs_err,
};

pub(crate) fn wal_path(root: &Path, target_id: &TargetId) -> PathBuf {
    root.join(".gndli/wal")
        .join(format!("{}.wal", target_id.as_str()))
}

pub(crate) fn pending_snap_path(root: &Path, target_stem: &str) -> PathBuf {
    root.join(".gndli/wal")
        .join(format!("{target_stem}.pending.snap"))
}

pub(crate) fn remove_pending_snap(root: &Path, target_stem: &str) -> Result<(), AgentError> {
    let p = pending_snap_path(root, target_stem);
    match fs::remove_file(&p) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(AgentError::Io(err)),
    }
}

fn wal_state_path(root: &Path) -> PathBuf {
    root.join(".gndli/wal_state.toml")
}

pub(crate) fn load_wal_state(root: &Path) -> Result<WalStateFile, AgentError> {
    let p = wal_state_path(root);
    if !p.is_file() {
        return Ok(WalStateFile::default());
    }
    let bytes = read_file_bounded(&p, MAX_SHARD_BYTES)?;
    let text = core::str::from_utf8(&bytes)
        .map_err(|err| vcs_err(format!("wal_state.toml UTF-8: {err}")))?;
    toml::from_str(text).map_err(|err| vcs_err(format!("wal_state.toml parse: {err}")))
}

pub(crate) fn save_wal_state(root: &Path, st: &WalStateFile) -> Result<(), AgentError> {
    let text = toml::to_string_pretty(st)
        .map_err(|err| vcs_err(format!("serialize wal_state.toml: {err}")))?;
    atomic_write_file(&wal_state_path(root), text.as_bytes())
}

/// Write Step 1 of `WAL -> TOML -> jj`: atomically write `<target>.pending.snap` and append a
/// BLAKE3-authenticated [`FileWal`] record whose `new_digest` matches the snapshot digest.
pub(crate) fn append_wal_checkpoint(
    root: &Path,
    target_id: &TargetId,
    snapshot: &ProgramSnapshot,
) -> Result<u64, AgentError> {
    let wal_dir = root.join(".gndli/wal");
    let _resolved = crate::sandbox::ensure_dir_no_symlink(&wal_dir, "vcs wal")?;
    let wp = wal_path(root, target_id);
    let snap_path = pending_snap_path(root, target_id.as_str());
    let snap_bytes = postcard::to_allocvec(snapshot)
        .map_err(|err| vcs_err(format!("encode pending WAL snapshot: {err}")))?;
    if (snap_bytes.len() as u64) > MAX_BLOB_BYTES {
        return Err(vcs_err(format!(
            "pending WAL snapshot for `{}` ({} B) exceeds MAX_BLOB_BYTES ({MAX_BLOB_BYTES})",
            target_id.as_str(),
            snap_bytes.len()
        )));
    }
    atomic_write_file(&snap_path, &snap_bytes)?;

    let mut wal = FileWal::open(&wp)?;
    let prefix = wal.replay_prefix()?;
    if prefix.truncated_tail {
        wal.truncate_to(prefix.valid_bytes as u64)?;
    }
    let existing = prefix.records;
    let (last_seq, parent_digest) = match existing.last() {
        Some(r) => (r.seq, r.new_digest),
        None => (
            0u64,
            ProgramDb::new(snapshot.arch, snapshot.endian)
                .view()
                .snapshot()
                .compute_digest()?,
        ),
    };
    let next_seq = last_seq.saturating_add(1);
    let rec = WalRecord {
        seq: next_seq,
        parent_digest,
        new_digest: snapshot.compute_digest()?,
        ops: vec![
            WalOp::SetArch(snapshot.arch),
            WalOp::SetEndian(snapshot.endian),
        ],
    };
    wal.append(&rec)?;
    Ok(next_seq)
}

pub(crate) struct StagedWalRecovery {
    pub(crate) recovered: Vec<String>,
    pub(crate) truncated_wal_targets: Vec<String>,
    pub(crate) duplicate_type_ids_repaired: usize,
    pub(crate) wal_state: WalStateFile,
}

/// Scan `.gndli/wal/*.wal` for checkpoints ahead of `wal_state.toml`, safely trimming any
/// truncated trailing frame, re-exporting verified pending snapshots into TOML shards, and
/// cleaning orphaned `.pending.snap` files left behind after an already-committed or aborted step.
pub(crate) fn stage_wal_recovery(root: &Path) -> Result<StagedWalRecovery, AgentError> {
    let wal_dir = root.join(".gndli/wal");
    let mut wst = load_wal_state(root)?;
    if !wal_dir.is_dir() {
        return Ok(StagedWalRecovery {
            recovered: Vec::new(),
            truncated_wal_targets: Vec::new(),
            duplicate_type_ids_repaired: 0,
            wal_state: wst,
        });
    }
    let mut recovered = Vec::new();
    let mut truncated_wal_targets = Vec::new();
    let mut duplicate_type_ids_repaired = 0usize;
    let mut entries: Vec<_> = fs::read_dir(&wal_dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    let ts_ms = now_unix_ms();

    for entry in entries {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("wal") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let tid = match TargetId::new(stem) {
            Ok(id) => id,
            Err(_err) => continue,
        };
        let mut wal = FileWal::open(&p)?;
        let prefix = wal.replay_prefix()?;
        if prefix.truncated_tail {
            wal.truncate_to(prefix.valid_bytes as u64)?;
            truncated_wal_targets.push(stem.to_owned());
        }
        let Some(last_rec) = prefix.records.last() else {
            remove_pending_snap(root, stem)?;
            continue;
        };
        let cursor_seq = wst.targets.get(stem).map_or(0, |c| c.last_wal_seq);
        if last_rec.seq <= cursor_seq {
            // Clean up any orphan `.pending.snap` from an interrupted append or post-commit crash.
            remove_pending_snap(root, stem)?;
            continue;
        }
        let snap_path = pending_snap_path(root, stem);
        if !snap_path.is_file() {
            // If a crash occurred strictly after TOML export / `pending.snap` cleanup and before
            // `wal_state.toml` was updated, verify that the on-disk manifest matches `last_rec`
            // and the target loads cleanly before advancing the cursor.
            if manifest_matches_digest(root, stem, &last_rec.new_digest)? {
                duplicate_type_ids_repaired += repair_type_uids_on_disk(root, &tid)?;
                let (db, _man) = import_dir_to_program(root, &tid)?;
                let _prev = wst.targets.insert(
                    stem.to_owned(),
                    WalTargetCursor {
                        arch: Some(db.arch()),
                        endian: Some(db.endian()),
                        last_wal_seq: last_rec.seq,
                        last_jj_commit: String::new(),
                    },
                );
                recovered.push(stem.to_owned());
                continue;
            }
            return Err(vcs_err(format!(
                "WAL seq {} for `{stem}` is ahead of committed seq {cursor_seq}, but `{}` is missing",
                last_rec.seq,
                snap_path.display()
            )));
        }
        let snap_bytes = read_file_bounded(&snap_path, MAX_BLOB_BYTES)?;
        let snap: ProgramSnapshot = postcard::from_bytes(&snap_bytes)
            .map_err(|err| vcs_err(format!("decode pending snapshot for `{stem}`: {err}")))?;
        if snap.compute_digest()? != last_rec.new_digest {
            return Err(vcs_err(format!(
                "WAL recovery digest mismatch for target `{stem}`"
            )));
        }
        duplicate_type_ids_repaired += repair_type_uids_on_disk(root, &tid)?;
        let db = rebuild_db_from_snapshot(&snap)?;
        let _man = export_program_to_dir(root, &tid, &db.view(), None, ts_ms)?;
        let _prev = wst.targets.insert(
            stem.to_owned(),
            WalTargetCursor {
                arch: Some(snap.arch),
                endian: Some(snap.endian),
                last_wal_seq: last_rec.seq,
                last_jj_commit: String::new(),
            },
        );
        recovered.push(stem.to_owned());
    }

    Ok(StagedWalRecovery {
        recovered,
        truncated_wal_targets,
        duplicate_type_ids_repaired,
        wal_state: wst,
    })
}

fn manifest_matches_digest(
    root: &Path,
    stem: &str,
    expected_digest: &[u8; 32],
) -> Result<bool, AgentError> {
    let man_path = root.join("targets").join(stem).join("manifest.toml");
    if !man_path.is_file() {
        return Ok(false);
    }
    let bytes = read_file_bounded(&man_path, MAX_SHARD_BYTES)?;
    let Ok(text) = core::str::from_utf8(&bytes) else {
        return Ok(false);
    };
    let Ok(man) = toml::from_str::<TargetManifest>(text) else {
        return Ok(false);
    };
    Ok(man.revision_digest == hex32(expected_digest))
}

fn rebuild_db_from_snapshot(snap: &ProgramSnapshot) -> Result<ProgramDb, AgentError> {
    let mut db = ProgramDb::new_empty(snap.arch, snap.endian);
    let mut tx = db.begin();
    for sp in snap.spaces.values() {
        tx.add_space(sp.clone())?;
    }
    for seg in snap.memory.segments() {
        tx.add_segment(seg.clone())?;
    }
    let mut remap: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    for (id, def) in snap.types.iter() {
        match def {
            TypeDef::Struct { name, .. }
            | TypeDef::Opaque { name }
            | TypeDef::Union { name, .. } => {
                tx.put_type_with_id(id, TypeDef::Opaque { name: name.clone() })?;
                let _p = remap.insert(id, id);
            }
            _ => {}
        }
    }
    let pending: Vec<TypeId> = snap
        .types
        .iter()
        .filter_map(|(id, _)| (!remap.contains_key(&id)).then_some(id))
        .collect();
    let order = kahn_topo_order(
        &pending,
        |&id| snap.types.get(id).map_or_else(Vec::new, non_agg_type_deps),
        |id| remap.contains_key(id),
    );
    for id in order.ordered {
        if let Some(def) = snap.types.get(id)
            && let Some(mapped) = remap_non_agg(def, &remap)
        {
            tx.put_type_with_id(id, mapped)?;
            let _p = remap.insert(id, id);
        }
    }
    if !order.residual.is_empty() || remap.len() != snap.types.len() {
        return Err(vcs_err(format!(
            "unresolvable non-aggregate type cycle during WAL recovery ({}/{}; first residual: {:?})",
            remap.len(),
            snap.types.len(),
            order.residual.first()
        )));
    }
    for (id, def) in snap.types.iter() {
        let Some(&slot) = remap.get(&id) else {
            continue;
        };
        match def {
            TypeDef::Struct {
                fields,
                size,
                align,
                is_packed,
                ..
            } => {
                let mut nf = Vec::with_capacity(fields.len());
                for f in fields {
                    let &ty = remap.get(&f.ty).ok_or_else(|| {
                        vcs_err(format!(
                            "missing remapped field TypeId {:?} during WAL recovery",
                            f.ty
                        ))
                    })?;
                    nf.push(FieldDef {
                        name: f.name.clone(),
                        offset: f.offset,
                        ty,
                    });
                }
                tx.define_struct(slot, nf, *size, *align, *is_packed)?;
            }
            TypeDef::Union {
                fields,
                size,
                align,
                ..
            } => {
                let mut nf = Vec::with_capacity(fields.len());
                for f in fields {
                    let &ty = remap.get(&f.ty).ok_or_else(|| {
                        vcs_err(format!(
                            "missing remapped union field TypeId {:?} during WAL recovery",
                            f.ty
                        ))
                    })?;
                    nf.push(FieldDef {
                        name: f.name.clone(),
                        offset: f.offset,
                        ty,
                    });
                }
                tx.define_union(slot, nf, *size, *align)?;
            }
            _ => {}
        }
    }
    for f in snap.functions.values() {
        let mut fc = f.clone();
        fc.signature = match fc.signature {
            Some(s) => Some(*remap.get(&s).ok_or_else(|| {
                vcs_err(format!(
                    "missing remapped function signature TypeId {s:?} during WAL recovery"
                ))
            })?),
            None => None,
        };
        tx.put_function(fc)?;
    }
    for s in snap.symbols.values() {
        let mut sc = s.clone();
        sc.ty = match sc.ty {
            Some(t) => Some(*remap.get(&t).ok_or_else(|| {
                vcs_err(format!(
                    "missing remapped symbol TypeId {t:?} during WAL recovery"
                ))
            })?),
            None => None,
        };
        tx.put_symbol(sc)?;
    }
    for a in snap.annotations.values() {
        tx.put_annotation(a.clone())?;
    }
    for r in snap.relocations.values() {
        tx.put_relocation(r.clone())?;
    }
    for cp in snap.context_paints.values() {
        tx.put_context_paint(cp.clone())?;
    }
    for e in snap.indirect_edges.values() {
        tx.put_indirect_edge(e.clone())?;
    }
    for cf in snap.call_fixups.values() {
        tx.put_call_fixup(cf.clone())?;
    }
    let _rev = tx.commit()?;
    Ok(db)
}

fn remap_non_agg(def: &TypeDef, remap: &BTreeMap<TypeId, TypeId>) -> Option<TypeDef> {
    match def {
        TypeDef::Void
        | TypeDef::Bool
        | TypeDef::Int { .. }
        | TypeDef::Float { .. }
        | TypeDef::Enum { .. } => Some(def.clone()),
        TypeDef::Pointer { pointee, size } => remap.get(pointee).map(|&p| TypeDef::Pointer {
            pointee: p,
            size: *size,
        }),
        TypeDef::Array { elem, len } => remap
            .get(elem)
            .map(|&e| TypeDef::Array { elem: e, len: *len }),
        TypeDef::Typedef { name, target } => remap.get(target).map(|&t| TypeDef::Typedef {
            name: name.clone(),
            target: t,
        }),
        TypeDef::FuncProto {
            ret,
            params,
            variadic,
            calling_conv,
        } => {
            let r = *remap.get(ret)?;
            let mut np = Vec::with_capacity(params.len());
            for p in params {
                np.push(ParamDef {
                    name: p.name.clone(),
                    ty: *remap.get(&p.ty)?,
                });
            }
            Some(TypeDef::FuncProto {
                ret: r,
                params: np,
                variadic: *variadic,
                calling_conv: calling_conv.clone(),
            })
        }
        TypeDef::Struct { .. } | TypeDef::Union { .. } | TypeDef::Opaque { .. } => None,
    }
}
