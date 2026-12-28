//! Packed-shard persistent lift cache (`GLSH` v1) avoiding 1-file-per-block syscall storms.
//!
//! Entries are partitioned deterministically across `N` (default [`DEFAULT_SHARD_COUNT`] = 64)
//! binary shard files (`shard_0000.glsh` .. `shard_{N-1:04}.glsh`) using a fixed-seed
//! `splitmix64` hash of `(addr.space, addr.offset) mod N`.
//!
//! Shard framing (`GLSH` v1):
//! - `[0..4]`: [`PACKED_SHARD_MAGIC`] (`b"GLSH"`)
//! - `[4..6]`: [`PACKED_SHARD_VERSION`] (`u16`, little-endian)
//! - `[6..10]`: `shard_id` (`u32`, little-endian)
//! - `[10..14]`: `shard_count` (`u32`, little-endian)
//! - `[14..18]`: payload byte length (`u32`, little-endian)
//! - `[18..18 + payload_len]`: canonical `postcard`-encoded shard payload (sorted deterministically)
//! - `[18 + payload_len..50 + payload_len]`: 32-byte BLAKE3 footer over `header || payload`
//!
//! Writes do **not** call `sync_all()` per entry: inserts stay in per-shard memory and
//! [`PackedShardCache::save`] atomically rewrites only dirty shards via sibling temp files +
//! `rename`.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Mutex, MutexGuard};

use gndli_core::Address;
#[cfg(not(target_arch = "wasm32"))]
use gndli_core::{AddrRange, FastMap, new_fast_map};
#[cfg(not(target_arch = "wasm32"))]
use gndli_sleigh::{CompiledIsa, ContextState};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use crate::cache::LiftCache;
use crate::error::LiftError;
use crate::model::LiftedInst;
#[cfg(not(target_arch = "wasm32"))]
use crate::model::{BasicBlock, LiftStats};

/// 4-byte magic prefix identifying a packed lift-cache shard file.
pub const PACKED_SHARD_MAGIC: [u8; 4] = *b"GLSH";

/// Current packed-shard binary format version.
pub const PACKED_SHARD_VERSION: u16 = 1;

/// Default number of shard files in a [`PackedShardCache`] directory.
pub const DEFAULT_SHARD_COUNT: usize = 64;

/// Maximum permitted shard count per cache directory.
pub const MAX_SHARD_COUNT: usize = 4_096;

/// Fixed shard frame header length in bytes (`magic + version + shard_id + shard_count + len`).
pub const PACKED_SHARD_HEADER_LEN: usize = 18;

/// Trailing BLAKE3 footer length in bytes.
pub const PACKED_SHARD_TAG_LEN: usize = 32;

/// Maximum permitted serialized payload length for a single shard (64 MiB).
pub const MAX_PACKED_SHARD_BYTES: u32 = 64 * 1024 * 1024;

/// Maximum permitted encoded shard frame length in bytes (`header + payload + footer`).
#[cfg(not(target_arch = "wasm32"))]
const MAX_PACKED_SHARD_FRAME_LEN: u64 = (PACKED_SHARD_HEADER_LEN as u64)
    + (MAX_PACKED_SHARD_BYTES as u64)
    + (PACKED_SHARD_TAG_LEN as u64);

#[cfg(not(target_arch = "wasm32"))]
static SHARD_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// BLAKE3 domain separator for semantic storage digests (never equal to a raw `spec_digest`).
const SEMANTIC_STORAGE_DOMAIN: &[u8] = b"gndli-packed-shard-semantic-v1\0";

/// Derive the storage digest under which a semantically-bound ISA's lifts are persisted.
///
/// Commits to the display-independent constructor `semantic_digest`
/// ([`CompiledIsa::spec_semantic_digest`]) plus `meta_bytes`: the canonical `postcard` encodings
/// of the ISA's static metadata (endianness, spaces, registers, context fields, default context),
/// system overlay, and `exec_only` flag, so two ISAs only share cached lifts when every
/// decode/P-Code input except display print pieces matches.
#[must_use]
pub fn semantic_storage_digest(semantic_digest: &[u8; 32], meta_bytes: &[&[u8]]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(SEMANTIC_STORAGE_DOMAIN);
    h.update(semantic_digest);
    for part in meta_bytes {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    *h.finalize().as_bytes()
}

/// Compute the deterministic shard index in `0..shard_count` for `addr` (zero OS RNG).
#[must_use]
pub fn shard_index_for_addr(addr: Address, shard_count: usize) -> usize {
    let n = (shard_count.max(1)) as u64;
    let mixed_in = addr
        .offset
        .wrapping_add(u64::from(addr.space.0).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut z = mixed_in.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z % n) as usize
}

/// Persisted basic-block record stored inside a packed shard alongside individual instructions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedShardBlock {
    /// 256-bit `spec_digest` of the ISA that lifted `block`.
    pub spec_digest: [u8; 32],
    /// Lifted basic block (every instruction inside is verified via `bytes_len`/`bytes_hash`).
    pub block: crate::model::BasicBlock,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ShardPayload {
    entries: Vec<LiftedInst>,
    blocks: Vec<CachedShardBlock>,
}

/// Encode one shard's entries and optional blocks into a canonical, BLAKE3-authenticated `GLSH` frame.
pub fn encode_packed_shard(
    shard_id: u32,
    shard_count: u32,
    entries: &[LiftedInst],
    blocks: &[CachedShardBlock],
) -> Result<Vec<u8>, LiftError> {
    let mut sorted_entries = entries.to_vec();
    sorted_entries.sort_by_key(|inst| (inst.key.spec_digest, inst.key.addr, inst.key.context));
    let mut sorted_blocks = blocks.to_vec();
    sorted_blocks.sort_by_key(|cb| {
        let first = cb
            .block
            .insts
            .first()
            .map_or((cb.block.range.start_addr(), Default::default()), |i| {
                (i.key.addr, i.key.context)
            });
        (cb.spec_digest, first.0, first.1)
    });
    let payload = postcard::to_allocvec(&ShardPayload {
        entries: sorted_entries,
        blocks: sorted_blocks,
    })
    .map_err(|err| LiftError::Serialize(err.to_string()))?;
    let payload_len = u32::try_from(payload.len()).map_err(|_err| {
        LiftError::Serialize("packed shard payload exceeds u32::MAX bytes".to_string())
    })?;
    if payload_len > MAX_PACKED_SHARD_BYTES {
        return Err(LiftError::Serialize(format!(
            "packed shard payload {payload_len} exceeds limit {MAX_PACKED_SHARD_BYTES}"
        )));
    }
    let mut out =
        Vec::with_capacity(PACKED_SHARD_HEADER_LEN + payload.len() + PACKED_SHARD_TAG_LEN);
    out.extend_from_slice(&PACKED_SHARD_MAGIC);
    out.extend_from_slice(&PACKED_SHARD_VERSION.to_le_bytes());
    out.extend_from_slice(&shard_id.to_le_bytes());
    out.extend_from_slice(&shard_count.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&payload);
    let tag = blake3::hash(&out);
    out.extend_from_slice(tag.as_bytes());
    Ok(out)
}

/// Decode and strictly verify a `GLSH` v1 shard blob, checking magic, version, shard header,
/// exact frame length, BLAKE3 footer, trailing payload bytes, and record consistency.
pub fn decode_packed_shard(
    expected_shard_id: u32,
    expected_shard_count: u32,
    bytes: &[u8],
) -> Result<(Vec<LiftedInst>, Vec<CachedShardBlock>), LiftError> {
    let min_len = PACKED_SHARD_HEADER_LEN + PACKED_SHARD_TAG_LEN;
    if bytes.len() < min_len {
        return Err(LiftError::CorruptCache(format!(
            "packed shard truncated: {} byte(s) < minimum {min_len}",
            bytes.len()
        )));
    }
    if bytes[..4] != PACKED_SHARD_MAGIC {
        return Err(LiftError::CorruptCache(
            "invalid GLSH magic header".to_string(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != PACKED_SHARD_VERSION {
        return Err(LiftError::CorruptCache(format!(
            "unsupported GLSH version {version} (expected {PACKED_SHARD_VERSION})"
        )));
    }
    let shard_id = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]);
    let shard_count = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
    let payload_len_u32 = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if shard_id != expected_shard_id || shard_count != expected_shard_count {
        return Err(LiftError::CorruptCache(format!(
            "GLSH shard header mismatch: got {shard_id}/{shard_count}, expected {expected_shard_id}/{expected_shard_count}"
        )));
    }
    if payload_len_u32 > MAX_PACKED_SHARD_BYTES {
        return Err(LiftError::CorruptCache(format!(
            "GLSH payload length {payload_len_u32} exceeds limit {MAX_PACKED_SHARD_BYTES}"
        )));
    }
    let payload_end = PACKED_SHARD_HEADER_LEN
        .checked_add(payload_len_u32 as usize)
        .ok_or_else(|| LiftError::CorruptCache("GLSH payload length overflow".to_string()))?;
    let expected_total = payload_end
        .checked_add(PACKED_SHARD_TAG_LEN)
        .ok_or_else(|| LiftError::CorruptCache("GLSH frame length overflow".to_string()))?;
    if bytes.len() != expected_total {
        return Err(LiftError::CorruptCache(format!(
            "GLSH frame length mismatch: got {} byte(s), header declares {expected_total}",
            bytes.len()
        )));
    }
    let expected_tag = blake3::hash(&bytes[..payload_end]);
    let mut stored = [0u8; PACKED_SHARD_TAG_LEN];
    stored.copy_from_slice(&bytes[payload_end..]);
    if expected_tag != blake3::Hash::from_bytes(stored) {
        return Err(LiftError::CorruptCache(
            "GLSH BLAKE3 footer mismatch".to_string(),
        ));
    }
    let (payload, remainder): (ShardPayload, &[u8]) =
        postcard::take_from_bytes(&bytes[PACKED_SHARD_HEADER_LEN..payload_end]).map_err(|err| {
            LiftError::CorruptCache(format!("GLSH postcard decode failed: {err}"))
        })?;
    if !remainder.is_empty() {
        return Err(LiftError::CorruptCache(format!(
            "{} unexpected trailing byte(s) inside GLSH payload",
            remainder.len()
        )));
    }
    for (idx, inst) in payload.entries.iter().enumerate() {
        validate_lifted_inst(inst, expected_shard_id, expected_shard_count, idx)?;
    }
    for (idx, cb) in payload.blocks.iter().enumerate() {
        let Some(first) = cb.block.insts.first() else {
            return Err(LiftError::CorruptCache(format!(
                "GLSH cached block at index {idx} is empty"
            )));
        };
        let actual_shard =
            shard_index_for_addr(first.key.addr, expected_shard_count as usize) as u32;
        if actual_shard != expected_shard_id {
            return Err(LiftError::CorruptCache(format!(
                "GLSH cached block at index {idx} belongs to shard {actual_shard}, not {expected_shard_id}"
            )));
        }
        for (iidx, inst) in cb.block.insts.iter().enumerate() {
            let expected_span = inst.decoded.len.checked_add(inst.decoded.delay_slot_bytes);
            if inst.decoded.len == 0
                || expected_span != Some(inst.key.bytes_len)
                || inst.decoded.addr != inst.key.addr
                || inst.key.spec_digest != cb.spec_digest
            {
                return Err(LiftError::CorruptCache(format!(
                    "GLSH inconsistent block instruction ({idx}, {iidx})"
                )));
            }
        }
    }
    Ok((payload.entries, payload.blocks))
}

fn validate_lifted_inst(
    inst: &LiftedInst,
    expected_shard_id: u32,
    expected_shard_count: u32,
    idx: usize,
) -> Result<(), LiftError> {
    let expected_span = inst.decoded.len.checked_add(inst.decoded.delay_slot_bytes);
    if inst.decoded.len == 0
        || expected_span != Some(inst.key.bytes_len)
        || inst.decoded.addr != inst.key.addr
    {
        return Err(LiftError::CorruptCache(format!(
            "GLSH inconsistent instruction at index {idx}"
        )));
    }
    let actual_shard = shard_index_for_addr(inst.key.addr, expected_shard_count as usize) as u32;
    if actual_shard != expected_shard_id {
        return Err(LiftError::CorruptCache(format!(
            "GLSH instruction at index {idx} belongs to shard {actual_shard}, not {expected_shard_id}"
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
type LookupKey = ([u8; 32], Address, ContextState);

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct ShardState {
    entries: FastMap<LookupKey, LiftedInst>,
    blocks: FastMap<LookupKey, (u64, BasicBlock)>,
    dirty: bool,
    version: u64,
    on_disk: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for ShardState {
    fn default() -> Self {
        Self {
            entries: new_fast_map(),
            blocks: new_fast_map(),
            dirty: false,
            version: 0,
            on_disk: false,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ShardState {
    fn mark_dirty(&mut self) {
        self.dirty = true;
        self.version = self.version.wrapping_add(1);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn lock_shard(m: &Mutex<ShardState>) -> MutexGuard<'_, ShardState> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Host directory-backed lift cache storing instructions and optional basic blocks across `N`
/// deterministic `GLSH` binary shard files (default `64`), with live-memory SMC verification
/// and zero per-entry `sync_all()` calls.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct PackedShardCache {
    dir: PathBuf,
    shard_count: usize,
    shards: Vec<Mutex<ShardState>>,
    hits: AtomicU64,
    misses: AtomicU64,
    decoded_insns: AtomicU64,
    pcode_ops: AtomicU64,
    block_puts: AtomicU64,
    /// Caller `spec_digest` -> storage digest remap installed by [`Self::bind_isa`].
    semantic_keys: Mutex<BTreeMap<[u8; 32], [u8; 32]>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PackedShardCache {
    /// Open or initialize a [`PackedShardCache`] in `dir` with `shard_count` shards (`1..=4096`).
    ///
    /// Existing `shard_XXXX.glsh` files are read and strictly verified against their BLAKE3
    /// footers; any corruption, truncation, or shard-count mismatch returns
    /// [`LiftError::CorruptCache`]. Missing directories are created lazily on [`Self::save`].
    pub fn open(dir: impl AsRef<Path>, shard_count: usize) -> Result<Self, LiftError> {
        if shard_count == 0 || shard_count > MAX_SHARD_COUNT {
            return Err(LiftError::CorruptCache(format!(
                "invalid shard count {shard_count} (expected 1..={MAX_SHARD_COUNT})"
            )));
        }
        let dir = dir.as_ref().to_path_buf();
        reject_extra_shard_files(&dir, shard_count)?;
        let mut shards = Vec::with_capacity(shard_count);
        for id in 0..shard_count {
            let mut slot = ShardState::default();
            let path = shard_file_path(&dir, id);
            if let Some(bytes) = read_shard_bounded(&path)? {
                let (entries, blocks) = decode_packed_shard(id as u32, shard_count as u32, &bytes)?;
                for inst in entries {
                    let key = (inst.key.spec_digest, inst.key.addr, inst.key.context);
                    let _prev = slot.entries.insert(key, inst);
                }
                for cb in blocks {
                    if let Some(first) = cb.block.insts.first() {
                        let key = (cb.spec_digest, first.key.addr, first.key.context);
                        let _prev = slot.blocks.insert(key, (slot.version, cb.block));
                    }
                }
                slot.on_disk = true;
            }
            shards.push(Mutex::new(slot));
        }
        Ok(Self {
            dir,
            shard_count,
            shards,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            decoded_insns: AtomicU64::new(0),
            pcode_ops: AtomicU64::new(0),
            block_puts: AtomicU64::new(0),
            semantic_keys: Mutex::new(BTreeMap::new()),
        })
    }

    /// Open or initialize a [`PackedShardCache`] with [`DEFAULT_SHARD_COUNT`] (`64`) shards.
    pub fn open_default(dir: impl AsRef<Path>) -> Result<Self, LiftError> {
        Self::open(dir, DEFAULT_SHARD_COUNT)
    }

    /// Return the backing directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Return the configured shard count `N`.
    #[must_use]
    pub const fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// Return the on-disk path for shard `shard_id`.
    #[must_use]
    pub fn shard_path(&self, shard_id: usize) -> PathBuf {
        shard_file_path(&self.dir, shard_id)
    }

    /// Return total cached instruction entries across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|m| lock_shard(m).entries.len())
            .sum()
    }

    /// Return `true` when zero instruction entries and zero blocks are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|m| {
            let s = lock_shard(m);
            s.entries.is_empty() && s.blocks.is_empty()
        })
    }

    /// Return the number of shards currently containing uncommitted modifications.
    #[must_use]
    pub fn dirty_shard_count(&self) -> usize {
        self.shards.iter().filter(|m| lock_shard(m).dirty).count()
    }

    /// Key lifts of `isa` on its display-independent semantic digest instead of its raw
    /// `spec_digest`, so display-only `.slaspec` edits (print pieces, whitespace) keep hitting
    /// previously persisted lifts while any matching/operand/P-Code change invalidates them.
    ///
    /// Returns the storage digest, or `None` (legacy exact `spec_digest` keying is kept) when
    /// the ISA exposes no per-constructor semantic hashes or its metadata cannot be encoded.
    ///
    /// Reused entries carry the cached P-Code **and** the mnemonic/operand text of the spec that
    /// first lifted them; callers that render disassembly text should only bind display-free
    /// (`exec_only`) ISAs.
    pub fn bind_isa(&self, isa: &CompiledIsa) -> Option<[u8; 32]> {
        let hashes = isa.ctor_semantic_hashes();
        if hashes.is_empty() {
            return None;
        }
        let info_bytes = match postcard::to_allocvec(isa.info()) {
            Ok(b) => b,
            Err(_err) => return None,
        };
        let overlay_bytes = match postcard::to_allocvec(isa.overlay()) {
            Ok(b) => b,
            Err(_err) => return None,
        };
        let exec_only = [u8::from(isa.is_exec_only())];
        let semantic = gndli_sleigh::combine_ctor_semantic_hashes(&hashes);
        let storage =
            semantic_storage_digest(&semantic, &[&info_bytes, &overlay_bytes, &exec_only]);
        self.bind_storage_digest(isa.spec_digest(), storage);
        Some(storage)
    }

    /// Store and look up lifts requested under `spec_digest` using `storage_digest` instead
    /// (see [`Self::bind_isa`] and [`semantic_storage_digest`]).
    pub fn bind_storage_digest(&self, spec_digest: [u8; 32], storage_digest: [u8; 32]) {
        let mut map = match self.semantic_keys.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let _prev = map.insert(spec_digest, storage_digest);
    }

    /// Resolve the storage digest for a caller `spec_digest` (identity when unbound).
    fn storage_digest(&self, spec_digest: [u8; 32]) -> [u8; 32] {
        let map = match self.semantic_keys.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.get(&spec_digest).copied().unwrap_or(spec_digest)
    }

    /// Insert or replace a lifted [`BasicBlock`] for `spec_digest` (no disk I/O until [`Self::save`]).
    ///
    /// Inconsistent blocks (empty, zero-length instruction, span mismatch, address mismatch, or
    /// instruction `spec_digest != spec_digest`) are ignored so [`Self::save`] never persists
    /// records that [`Self::open`] would reject.
    pub fn put_block(&self, spec_digest: [u8; 32], mut block: BasicBlock) {
        let Some(first) = block.insts.first() else {
            return;
        };
        let first_addr = first.key.addr;
        let first_ctx = first.key.context;
        let valid = block.insts.iter().all(|inst| {
            let expected_span = inst.decoded.len.checked_add(inst.decoded.delay_slot_bytes);
            inst.decoded.len > 0
                && expected_span == Some(inst.key.bytes_len)
                && inst.decoded.addr == inst.key.addr
                && inst.key.spec_digest == spec_digest
        });
        if !valid {
            return;
        }
        let storage = self.storage_digest(spec_digest);
        for inst in &mut block.insts {
            inst.key.spec_digest = storage;
        }
        let key = (storage, first_addr, first_ctx);
        let idx = shard_index_for_addr(first_addr, self.shard_count);
        let mut slot = lock_shard(&self.shards[idx]);
        slot.mark_dirty();
        let entry_ver = slot.version;
        let _prev = slot.blocks.insert(key, (entry_ver, block));
        self.block_puts.fetch_add(1, Ordering::Relaxed);
    }

    /// Look up a cached [`BasicBlock`], verifying every instruction's raw bytes against live memory.
    pub fn get_block_verified(
        &self,
        spec_digest: [u8; 32],
        entry: Address,
        ctx: ContextState,
        mem_peek: &mut dyn FnMut(Address, usize) -> Option<Vec<u8>>,
    ) -> Option<BasicBlock> {
        let key = (self.storage_digest(spec_digest), entry, ctx);
        let idx = shard_index_for_addr(entry, self.shard_count);
        let (snap_ver, checks): (u64, Vec<(Address, u8, [u8; 32])>) = {
            let slot = lock_shard(&self.shards[idx]);
            let (ver, block) = slot.blocks.get(&key)?;
            let checks = block
                .insts
                .iter()
                .map(|i| (i.key.addr, i.key.bytes_len, i.key.bytes_hash))
                .collect();
            (*ver, checks)
        };
        let verified = checks.iter().all(|&(addr, len, hash)| {
            let n = usize::from(len);
            match mem_peek(addr, n) {
                Some(bytes) if bytes.len() >= n => *blake3::hash(&bytes[..n]).as_bytes() == hash,
                _ => false,
            }
        });
        let mut slot = lock_shard(&self.shards[idx]);
        let same_entry = slot.blocks.get(&key).is_some_and(|(ver, block)| {
            *ver == snap_ver
                && block.insts.len() == checks.len()
                && block.insts.iter().zip(&checks).all(|(i, &(a, l, h))| {
                    i.key.addr == a && i.key.bytes_len == l && i.key.bytes_hash == h
                })
        });
        if same_entry {
            if verified {
                return slot.blocks.get(&key).map(|(_, b)| {
                    let mut out = b.clone();
                    for inst in &mut out.insts {
                        inst.key.spec_digest = spec_digest;
                    }
                    out
                });
            }
            let _evicted = slot.blocks.remove(&key);
            slot.mark_dirty();
        }
        None
    }

    /// Persist all dirty shards atomically via sibling temp files and `rename` (no per-entry `sync_all`).
    ///
    /// Empty shards that previously existed on disk are removed cleanly. Returns the number of
    /// shard files written or removed.
    pub fn save(&self) -> Result<usize, LiftError> {
        let mut created_dir = false;
        let mut touched = 0usize;
        for (id, mutex) in self.shards.iter().enumerate() {
            let (snap_version, snapshot) = {
                let slot = lock_shard(mutex);
                if !slot.dirty {
                    continue;
                }
                let ver = slot.version;
                let data = if slot.entries.is_empty() && slot.blocks.is_empty() {
                    None
                } else {
                    let entries: Vec<LiftedInst> = slot.entries.values().cloned().collect();
                    let blocks: Vec<CachedShardBlock> = slot
                        .blocks
                        .iter()
                        .map(|(k, (_, b))| CachedShardBlock {
                            spec_digest: k.0,
                            block: b.clone(),
                        })
                        .collect();
                    Some((entries, blocks))
                };
                (ver, data)
            };
            let path = shard_file_path(&self.dir, id);
            match snapshot {
                Some((entries, blocks)) => {
                    if !created_dir {
                        fs::create_dir_all(&self.dir)?;
                        created_dir = true;
                    }
                    let encoded =
                        encode_packed_shard(id as u32, self.shard_count as u32, &entries, &blocks)?;
                    write_atomic_no_sync(&path, &encoded)?;
                    let mut slot = lock_shard(mutex);
                    if slot.version == snap_version {
                        slot.dirty = false;
                    }
                    slot.on_disk = true;
                    touched += 1;
                }
                None => {
                    match fs::remove_file(&path) {
                        Ok(()) => {
                            touched += 1;
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                        Err(err) => return Err(LiftError::Io(err)),
                    }
                    let mut slot = lock_shard(mutex);
                    if slot.version == snap_version {
                        slot.dirty = false;
                    }
                    slot.on_disk = false;
                }
            }
        }
        Ok(touched)
    }

    /// Alias for [`Self::save`].
    pub fn flush(&self) -> Result<usize, LiftError> {
        self.save()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_shard_bounded(path: &Path) -> Result<Option<Vec<u8>>, LiftError> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(LiftError::Io(err)),
    };
    let file_len = file.metadata()?.len();
    if file_len > MAX_PACKED_SHARD_FRAME_LEN {
        return Err(LiftError::CorruptCache(format!(
            "packed shard file size {file_len} exceeds limit {MAX_PACKED_SHARD_FRAME_LEN}"
        )));
    }
    let mut buf = Vec::with_capacity((file_len as usize).min(1024 * 1024));
    file.take(MAX_PACKED_SHARD_FRAME_LEN + 1)
        .read_to_end(&mut buf)?;
    if (buf.len() as u64) > MAX_PACKED_SHARD_FRAME_LEN {
        return Err(LiftError::CorruptCache(format!(
            "packed shard stream exceeds limit {MAX_PACKED_SHARD_FRAME_LEN}"
        )));
    }
    Ok(Some(buf))
}

#[cfg(not(target_arch = "wasm32"))]
fn reject_extra_shard_files(dir: &Path, shard_count: usize) -> Result<(), LiftError> {
    let entries = match fs::read_dir(dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(LiftError::Io(err)),
    };
    for entry_res in entries {
        let entry = entry_res?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(stem) = name_str
            .strip_prefix("shard_")
            .and_then(|s| s.strip_suffix(".glsh"))
            && !stem.is_empty()
            && stem.bytes().all(|b| b.is_ascii_digit())
        {
            let out_of_range = match stem.parse::<usize>() {
                Ok(id) => id >= shard_count,
                Err(_overflow) => true,
            };
            if out_of_range {
                return Err(LiftError::CorruptCache(format!(
                    "unexpected shard file `{name_str}` outside configured shard_count {shard_count}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn shard_file_path(dir: &Path, shard_id: usize) -> PathBuf {
    dir.join(format!("shard_{shard_id:04}.glsh"))
}

#[cfg(not(target_arch = "wasm32"))]
fn write_atomic_no_sync(path: &Path, bytes: &[u8]) -> Result<(), LiftError> {
    let seq = SHARD_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("shard.glsh");
    let tmp = match path.parent() {
        Some(parent) => parent.join(format!(".{name}.tmp.{pid}.{seq}")),
        None => PathBuf::from(format!(".{name}.tmp.{pid}.{seq}")),
    };
    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(bytes)?;
        file.flush()?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _cleanup = fs::remove_file(&tmp);
        return Err(LiftError::Io(err));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
impl LiftCache for PackedShardCache {
    fn get_verified(
        &self,
        spec_digest: [u8; 32],
        addr: Address,
        ctx: ContextState,
        mem_peek: &mut dyn FnMut(Address, usize) -> Option<Vec<u8>>,
    ) -> Option<LiftedInst> {
        let key = (self.storage_digest(spec_digest), addr, ctx);
        let idx = shard_index_for_addr(addr, self.shard_count);
        let candidate = {
            let slot = lock_shard(&self.shards[idx]);
            match slot.entries.get(&key) {
                Some(inst) => (inst.key.bytes_len, inst.key.bytes_hash),
                None => {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            }
        };
        let n = usize::from(candidate.0);
        let verified = match mem_peek(addr, n) {
            Some(bytes) if bytes.len() >= n => *blake3::hash(&bytes[..n]).as_bytes() == candidate.1,
            _ => false,
        };
        let mut slot = lock_shard(&self.shards[idx]);
        if verified
            && let Some(inst) = slot.entries.get(&key)
            && inst.key.bytes_len == candidate.0
            && inst.key.bytes_hash == candidate.1
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            let mut out = inst.clone();
            out.key.spec_digest = spec_digest;
            return Some(out);
        }
        if !verified
            && slot
                .entries
                .get(&key)
                .is_some_and(|i| i.key.bytes_len == candidate.0 && i.key.bytes_hash == candidate.1)
        {
            let _evicted = slot.entries.remove(&key);
            slot.mark_dirty();
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn put(&self, mut inst: LiftedInst) {
        self.decoded_insns.fetch_add(1, Ordering::Relaxed);
        self.pcode_ops
            .fetch_add(inst.decoded.ops.len() as u64, Ordering::Relaxed);
        let expected_span = inst.decoded.len.checked_add(inst.decoded.delay_slot_bytes);
        if inst.decoded.len == 0
            || expected_span != Some(inst.key.bytes_len)
            || inst.decoded.addr != inst.key.addr
        {
            return;
        }
        inst.key.spec_digest = self.storage_digest(inst.key.spec_digest);
        let key = (inst.key.spec_digest, inst.key.addr, inst.key.context);
        let idx = shard_index_for_addr(inst.key.addr, self.shard_count);
        let mut slot = lock_shard(&self.shards[idx]);
        let _prev = slot.entries.insert(key, inst);
        slot.mark_dirty();
    }

    fn invalidate_range(&self, range: AddrRange) {
        if range.start >= range.end {
            return;
        }
        for mutex in &self.shards {
            let mut slot = lock_shard(mutex);
            if slot.entries.is_empty() && slot.blocks.is_empty() {
                continue;
            }
            let before_e = slot.entries.len();
            slot.entries.retain(|_, inst| {
                if inst.key.addr.space != range.space {
                    return true;
                }
                let start = inst.key.addr.offset;
                let end = start.saturating_add(u64::from(inst.key.bytes_len));
                !(start < range.end && end > range.start)
            });
            let before_b = slot.blocks.len();
            slot.blocks
                .retain(|_, (_, block)| !block.range.overlaps(range));
            if slot.entries.len() != before_e || slot.blocks.len() != before_b {
                slot.mark_dirty();
            }
        }
    }

    fn invalidate_all(&self) {
        for mutex in &self.shards {
            let mut slot = lock_shard(mutex);
            let had_data = !slot.entries.is_empty() || !slot.blocks.is_empty() || slot.on_disk;
            slot.entries.clear();
            slot.blocks.clear();
            if had_data {
                slot.mark_dirty();
            }
        }
    }

    fn stats(&self) -> LiftStats {
        LiftStats {
            cache_hits: self.hits.load(Ordering::Relaxed),
            cache_misses: self.misses.load(Ordering::Relaxed),
            decoded_insns: self.decoded_insns.load(Ordering::Relaxed),
            pcode_ops: self.pcode_ops.load(Ordering::Relaxed),
            blocks: self.block_puts.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod semantic_cache_tests {
    //! A4.1: `PackedShardCache::bind_isa` keys persisted lifts on the display-independent
    //! `CtorSemanticHash` digest, so display-only `.slaspec` edits keep cached lifts while semantic
    //! edits (and unbound callers) never observe them.

    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::semantic_storage_digest;
    use crate::{BasicBlock, LiftCache, LiftedInst, PackedShardCache};
    use gndli_core::{AddrRange, Address, BlockId, DEFAULT_RAM_SPACE};
    use gndli_sleigh::{CompileConfig, CompiledIsa, ContextState, DecodedInst};

    static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    const INST_ADDR: u64 = 0x1000;
    const BLOCK_ADDR: u64 = 0x2000;
    const NOP: [u8; 1] = [0x00];
    const INC: [u8; 1] = [0x01];

    const PREAMBLE: &str = "\
    define endian=little;
    define alignment=1;
    define space ram type=ram_space size=4 default;
    define space register type=register_space size=4;
    define register offset=0 size=4 [ pc r0 r1 ];
    define token op(8) opc=(0,7);
    ";
    const BASE_CTORS: &str = "\
    :nop is opc=0x00 { }
    :inc is opc=0x01 { r0 = r0 + 1; }
    ";
    const DISPLAY_CTORS: &str = "\
    :NOP_ALIAS is opc=0x00 { }
    :INC_R0    is opc=0x01 { r0 = r0 + 1; }
    ";
    const SEMANTIC_CTORS: &str = "\
    :nop is opc=0x00 { }
    :inc is opc=0x01 { r0 = r0 + 2; }
    ";

    fn temp_dir(tag: &str) -> PathBuf {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "gndli_w14_low_semcache_{tag}_{}_{n}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("clear stale temp dir");
        }
        dir
    }

    fn isa(ctors: &str, exec_only: bool) -> CompiledIsa {
        let src = format!("{PREAMBLE}{ctors}");
        let cfg = CompileConfig::default().with_exec_only(exec_only);
        CompiledIsa::from_slaspec_str("w14low.slaspec", &src, cfg).expect("compile slaspec")
    }

    fn inst(spec: [u8; 32], offset: u64, raw: &[u8]) -> LiftedInst {
        let decoded = DecodedInst {
            addr: Address::new(DEFAULT_RAM_SPACE, offset),
            len: u8::try_from(raw.len()).expect("len"),
            mnemonic: "inc".to_string(),
            operands_text: String::new(),
            ops: Vec::new(),
            delay_slot_bytes: 0,
            next_context: ContextState::ZERO,
            context_commits: Vec::new(),
        };
        LiftedInst::from_decoded(spec, ContextState::ZERO, raw, decoded).expect("from_decoded")
    }

    fn block(spec: [u8; 32]) -> BasicBlock {
        BasicBlock {
            id: BlockId(1),
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, BLOCK_ADDR, 1).expect("range"),
            insts: vec![inst(spec, BLOCK_ADDR, &NOP)],
            edges: Vec::new(),
        }
    }

    fn peek(addr: Address, len: usize) -> Option<Vec<u8>> {
        match addr.offset {
            INST_ADDR => Some(INC[..len.min(INC.len())].to_vec()),
            BLOCK_ADDR => Some(NOP[..len.min(NOP.len())].to_vec()),
            _ => None,
        }
    }

    fn lookup(cache: &PackedShardCache, spec: [u8; 32]) -> Option<LiftedInst> {
        let addr = Address::new(DEFAULT_RAM_SPACE, INST_ADDR);
        cache.get_verified(spec, addr, ContextState::ZERO, &mut peek)
    }

    fn lookup_block(cache: &PackedShardCache, spec: [u8; 32]) -> Option<BasicBlock> {
        let addr = Address::new(DEFAULT_RAM_SPACE, BLOCK_ADDR);
        cache.get_block_verified(spec, addr, ContextState::ZERO, &mut peek)
    }

    #[test]
    fn display_only_slaspec_edit_keeps_semantically_keyed_lifts() {
        let base = isa(BASE_CTORS, true);
        let display = isa(DISPLAY_CTORS, true);
        let semantic = isa(SEMANTIC_CTORS, true);
        assert_ne!(base.spec_digest(), display.spec_digest());
        assert_eq!(base.spec_semantic_digest(), display.spec_semantic_digest());

        let dir = temp_dir("display");
        let writer = PackedShardCache::open_default(&dir).expect("open");
        let storage = writer.bind_isa(&base).expect("bind base");
        assert_ne!(storage, base.spec_digest());
        writer.put(inst(base.spec_digest(), INST_ADDR, &INC));
        writer.put_block(base.spec_digest(), block(base.spec_digest()));
        assert!(writer.save().expect("save") > 0);
        drop(writer);

        // Display-only edit: same storage digest, persisted lift hits and is re-keyed to the caller.
        let reader = PackedShardCache::open_default(&dir).expect("reopen");
        assert_eq!(reader.bind_isa(&display), Some(storage));
        let hit = lookup(&reader, display.spec_digest()).expect("display-only edit must hit");
        assert_eq!(hit.key.spec_digest, display.spec_digest());
        let blk = lookup_block(&reader, display.spec_digest()).expect("block hit");
        assert!(
            blk.insts
                .iter()
                .all(|i| i.key.spec_digest == display.spec_digest())
        );

        // Semantic edit: different storage digest, so no stale P-Code is ever returned.
        let sem_cache = PackedShardCache::open_default(&dir).expect("reopen sem");
        let sem_storage = sem_cache.bind_isa(&semantic).expect("bind semantic");
        assert_ne!(sem_storage, storage);
        assert!(lookup(&sem_cache, semantic.spec_digest()).is_none());
        assert!(lookup_block(&sem_cache, semantic.spec_digest()).is_none());

        // Unbound (legacy exact `spec_digest`) callers never alias semantically keyed entries.
        let legacy = PackedShardCache::open_default(&dir).expect("reopen legacy");
        assert!(lookup(&legacy, base.spec_digest()).is_none());
        assert!(lookup(&legacy, display.spec_digest()).is_none());

        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn semantic_storage_digest_commits_to_metadata_and_exec_only() {
        let full = isa(BASE_CTORS, false);
        let exec = isa(BASE_CTORS, true);
        let dir = temp_dir("meta");
        let cache = PackedShardCache::open_default(&dir).expect("open");
        let full_storage = cache.bind_isa(&full).expect("bind full");
        let exec_storage = cache.bind_isa(&exec).expect("bind exec");
        assert_ne!(
            full_storage, exec_storage,
            "exec_only must be part of the storage digest"
        );
        let sem = full.spec_semantic_digest();
        assert_ne!(
            semantic_storage_digest(&sem, &[b"a"]),
            semantic_storage_digest(&sem, &[b"b"])
        );
        assert_ne!(
            semantic_storage_digest(&sem, &[b"ab"]),
            semantic_storage_digest(&sem, &[b"a", b"b"]),
            "length-prefixed parts must not collide on concatenation"
        );

        // Explicit binding round-trips through put/get with caller-visible spec digests intact.
        let spec = [0x5au8; 32];
        cache.bind_storage_digest(spec, full_storage);
        cache.put(inst(spec, INST_ADDR, &INC));
        let hit = lookup(&cache, spec).expect("bound hit");
        assert_eq!(hit.key.spec_digest, spec);
        assert!(lookup(&cache, full.spec_digest()).is_some());
        assert!(!dir.exists(), "no save was requested");
    }
}
