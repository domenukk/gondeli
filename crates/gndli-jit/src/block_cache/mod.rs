// SPDX-License-Identifier: MIT OR Apache-2.0
//! Persistent, content-addressed on-disk cache of normalized [`OptBlock`] IR keyed by
//! `BLAKE3(isa_spec_hash || entry_pc || ctx || arch_flags || guest_code_bytes)`.
//!
//! On native targets, entries are partitioned across 32 deterministic content-addressed shard
//! files (`blk_<spec16>_<shard:02x>.gblk`) serialized with strongly typed `serde` + `postcard`
//! payloads (zero `serde_json::Value`), written atomically via `O_EXCL` (`create_new(true)`)
//! temporary files + `fs::rename`, bounded by configurable entry and byte caps, and validated
//! strictly on load with `tracing::warn!` recovery on corrupt, truncated, or version-mismatched
//! files. On `wasm32`, this module compiles to a zero-overhead no-op stub with identical API.

#![forbid(unsafe_code)]

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use gndli_core::{ArchId, Endianness};
#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
use gndli_sleigh::ContextState;
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use gndli_sleigh::IsaInfo;

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::pcode_opt::LowerPolicy;
#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
use crate::pcode_opt::OptBlock;

/// Configuration bounding [`PersistentBlockCache`] capacity in memory and on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentBlockCacheConfig {
    /// Maximum number of cached [`OptBlock`] entries retained across all shards.
    pub max_entries: usize,
    /// Maximum total approximate serialized bytes retained across all shards.
    pub max_bytes: usize,
}

impl Default for PersistentBlockCacheConfig {
    fn default() -> Self {
        Self {
            max_entries: 65_536,
            max_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Runtime counters reported by [`PersistentBlockCache::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCacheStats {
    /// Warm cache hits where guest code bytes matched the full BLAKE3 content digest.
    pub hits: u64,
    /// Cache misses (absent entry, code-byte mismatch / SMC, or disabled cache).
    pub misses: u64,
    /// Entries inserted or refreshed in memory.
    pub inserts: u64,
    /// Entries evicted to enforce `max_entries` or `max_bytes`.
    pub evictions: u64,
    /// Corrupt, truncated, symlinked, or version-mismatched shard files recovered gracefully.
    pub corrupt_recoveries: u64,
    /// Shard files loaded from disk.
    pub shards_loaded: u64,
    /// Shard files atomically flushed to disk.
    pub shards_flushed: u64,
    /// Approximate serialized bytes retained in memory across loaded shards.
    pub approx_bytes: usize,
    /// Total entries retained in memory across loaded shards.
    pub entries_in_memory: usize,
}

/// Logical key identifying a cached block location before guest code-byte content verification.
#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlockLookupKey {
    /// BLAKE3 digest of the compiled SLEIGH ISA specification (`Emulator::spec_digest`).
    pub(crate) spec_digest: [u8; 32],
    /// Guest entry PC of the basic block.
    pub(crate) entry_pc: u64,
    /// Entry SLEIGH decoder context state.
    pub(crate) entry_ctx: ContextState,
    /// Packed ISA + lowering policy flags produced by [`encode_arch_flags`].
    pub(crate) arch_flags: u64,
}

/// Maximum guest code byte span eligible for persistent caching (`64 KiB`).
#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
pub(crate) const MAX_CACHED_BLOCK_BYTES: usize = 64 * 1024;

/// Stable discriminant encoding for [`ArchId`] independent of enum layout.
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
const fn arch_discriminant(arch: ArchId) -> u8 {
    match arch {
        ArchId::X86_64 => 1,
        ArchId::X86 => 2,
        ArchId::Aarch64 => 3,
        ArchId::Arm => 4,
        ArchId::Thumb => 5,
        ArchId::Riscv64 => 6,
        ArchId::Riscv32 => 7,
        ArchId::Mips32 => 8,
        ArchId::Mips64 => 9,
        ArchId::Custom(id) => (id as u8).wrapping_add(16),
    }
}

/// Encodes ISA geometry, `max_block_insns`, and every [`LowerPolicy`] boolean into a canonical
/// 64-bit bitfield folded into the block cache key.
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[must_use]
pub(crate) const fn encode_arch_flags(
    isa: &IsaInfo,
    max_block_insns: usize,
    policy: LowerPolicy,
) -> u64 {
    let arch = arch_discriminant(isa.arch) as u64;
    let endian = match isa.endian {
        Endianness::Little => 0u64,
        Endianness::Big => 1u64,
    };
    let space = isa.default_space.0 as u64;
    let max_i = if max_block_insns > u16::MAX as usize {
        u16::MAX as u64
    } else {
        max_block_insns as u64
    };
    let mut flags = arch | (endian << 8) | (space << 10) | (max_i << 26);
    if policy.inline_safe_callothers {
        flags |= 1u64 << 42;
    }
    if policy.single_vcpu {
        flags |= 1u64 << 43;
    }
    if policy.allow_wide_store {
        flags |= 1u64 << 44;
    }
    if policy.allow_tier2_ext {
        flags |= 1u64 << 45;
    }
    if policy.allow_float {
        flags |= 1u64 << 46;
    }
    if policy.allow_fp_ext {
        flags |= 1u64 << 47;
    }
    if policy.allow_fma {
        flags |= 1u64 << 48;
    }
    if policy.strict_fp {
        flags |= 1u64 << 49;
    }
    if policy.allow_callother_inline {
        flags |= 1u64 << 50;
    }
    if policy.allow_csr_inline {
        flags |= 1u64 << 51;
    }
    if policy.allow_rvv_inline {
        flags |= 1u64 << 52;
    }
    if policy.allow_avx_gather {
        flags |= 1u64 << 53;
    }
    if policy.elide_a64_fp_check {
        flags |= 1u64 << 54;
    }
    if policy.allow_fast_sysregs {
        flags |= 1u64 << 55;
    }
    flags
}

#[cfg(not(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
)))]
mod stub;

#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
mod imp {
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use gndli_core::{FastMap, new_fast_map};
    use gndli_sleigh::ContextState;
    use serde::{Deserialize, Serialize};

    use super::*;
    use crate::block_cache_validate::{validate_block_header, validate_inst_ops};
    use crate::error::JitError;
    use crate::pcode_opt::{OptInst, OptInstKind, OptOp, UndoSlot};

    const MAGIC: [u8; 8] = *b"GNDLIBLK";
    const FORMAT_VERSION: u32 = 2;
    const HEADER_LEN: usize = 8 + 4 + 32 + 32 + 4;
    pub(super) const NUM_SHARDS: usize = 32;
    const MAX_SHARD_FILE_BYTES: usize = 16 * 1024 * 1024;
    const MAX_CACHED_STATE_BYTES: usize = 1024 * 1024;
    const LOC_DOMAIN: &[u8] = b"gndli-optblock-loc-v1\0";
    const CONTENT_DOMAIN: &[u8] = b"gndli-optblock-v1\0";

    pub(super) static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Debug, Serialize, Deserialize)]
    enum CachedOptInstKind {
        Ops {
            ops: Vec<OptOp>,
            undo_slots: Vec<UndoSlot>,
            has_store: bool,
            may_fault: bool,
        },
        Bailout,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct CachedOptInst {
        pc: u64,
        fallthrough_pc: u64,
        insn_index: u16,
        next_ctx_w0: u32,
        kind: CachedOptInstKind,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct CachedOptBlock {
        entry_pc: u64,
        fallthrough_pc: u64,
        entry_ctx: ContextState,
        fallthrough_ctx_w0: u32,
        byte_len: u64,
        min_regs_bytes: u32,
        min_unique_bytes: u32,
        addr_mask: u64,
        raw_op_count: u32,
        opt_op_count: u32,
        insts: Vec<CachedOptInst>,
        direct_targets: Vec<u64>,
        has_compilable_prefix: bool,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct ShardEntryWire {
        loc_key: [u8; 16],
        content_hash: [u8; 32],
        code_len: u32,
        block: CachedOptBlock,
    }

    #[derive(Debug, Serialize, Deserialize)]
    struct ShardPayload {
        entries: Vec<ShardEntryWire>,
    }

    struct MemEntry {
        content_hash: [u8; 32],
        code_len: u32,
        block: CachedOptBlock,
        approx_bytes: usize,
        access_seq: u64,
    }

    struct LoadedShard {
        entries: FastMap<[u8; 16], MemEntry>,
        dirty: bool,
    }

    impl LoadedShard {
        fn new() -> Self {
            Self {
                entries: new_fast_map(),
                dirty: false,
            }
        }
    }

    /// Bounded, content-addressed persistent disk cache for normalized [`OptBlock`] IR.
    pub struct PersistentBlockCache {
        enabled: bool,
        dir: Option<PathBuf>,
        config: PersistentBlockCacheConfig,
        stats: BlockCacheStats,
        shards: FastMap<([u8; 32], u8), LoadedShard>,
        access_clock: u64,
        code_buf: Vec<u8>,
    }

    impl core::fmt::Debug for PersistentBlockCache {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("PersistentBlockCache")
                .field("dir", &self.dir)
                .field("config", &self.config)
                .field("stats", &self.stats)
                .finish()
        }
    }

    impl Default for PersistentBlockCache {
        fn default() -> Self {
            Self::disabled()
        }
    }

    impl Drop for PersistentBlockCache {
        fn drop(&mut self) {
            if self.dir.is_some()
                && let Err(err) = self.flush()
            {
                tracing::warn!(error = %err, "failed to flush persistent JIT block cache on drop");
            }
        }
    }

    impl PersistentBlockCache {
        /// Creates a disabled (in-memory no-op) persistent block cache.
        #[must_use]
        pub fn disabled() -> Self {
            Self {
                enabled: false,
                dir: None,
                config: PersistentBlockCacheConfig::default(),
                stats: BlockCacheStats::default(),
                shards: new_fast_map(),
                access_clock: 0,
                code_buf: Vec::new(),
            }
        }

        /// Creates an in-memory-only bounded block IR cache (no disk persistence; flush is a no-op).
        #[must_use]
        pub fn in_memory(config: PersistentBlockCacheConfig) -> Self {
            Self {
                enabled: true,
                dir: None,
                config: PersistentBlockCacheConfig {
                    max_entries: config.max_entries.max(1),
                    max_bytes: config.max_bytes.max(4096),
                },
                stats: BlockCacheStats::default(),
                shards: new_fast_map(),
                access_clock: 0,
                code_buf: Vec::new(),
            }
        }

        /// Opens or creates a persistent block cache backed by `dir` with `config`.
        ///
        /// Rejects symlinked cache directories.
        ///
        /// # Errors
        /// Returns [`JitError::Config`] if `dir` is a symlink or cannot be created/verified.
        pub fn open(dir: &Path, config: PersistentBlockCacheConfig) -> Result<Self, JitError> {
            if let Ok(meta) = fs::symlink_metadata(dir) {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(JitError::Config(format!(
                        "block cache path `{}` must be a regular directory (not a symlink or file)",
                        dir.display()
                    )));
                }
            } else {
                fs::create_dir_all(dir).map_err(|err| {
                    JitError::Config(format!(
                        "create block cache directory `{}`: {err}",
                        dir.display()
                    ))
                })?;
            }
            let norm_cfg = PersistentBlockCacheConfig {
                max_entries: config.max_entries.max(1),
                max_bytes: config.max_bytes.max(4096),
            };
            Ok(Self {
                enabled: true,
                dir: Some(dir.to_path_buf()),
                config: norm_cfg,
                stats: BlockCacheStats::default(),
                shards: new_fast_map(),
                access_clock: 0,
                code_buf: Vec::with_capacity(256),
            })
        }

        /// Returns `true` when persistent disk caching is enabled.
        #[inline]
        #[must_use]
        pub const fn is_enabled(&self) -> bool {
            self.enabled
        }

        /// Returns current cache hit/miss/eviction/recovery statistics.
        #[inline]
        #[must_use]
        pub const fn stats(&self) -> BlockCacheStats {
            self.stats
        }

        /// Looks up a cached [`OptBlock`] for `key`, invoking `fetch_code` to read the exact
        /// guest code bytes and verifying the full 256-bit BLAKE3 content digest.
        #[cfg(any(
            test,
            all(
                feature = "cit-runtime",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )
        ))]
        pub(crate) fn lookup_with_fetcher(
            &mut self,
            key: &BlockLookupKey,
            fetch_code: impl FnOnce(&mut [u8]) -> bool,
        ) -> Option<OptBlock> {
            if !self.enabled {
                return None;
            }
            let loc_key = compute_loc_key(key);
            let shard_idx = loc_key[0] & ((NUM_SHARDS as u8) - 1);
            let shard_id = (key.spec_digest, shard_idx);
            self.ensure_shard_loaded(shard_id);

            let (code_len, expected_hash) = {
                let shard = self.shards.get(&shard_id)?;
                let Some(entry) = shard.entries.get(&loc_key) else {
                    self.stats.misses = self.stats.misses.saturating_add(1);
                    return None;
                };
                (entry.code_len as usize, entry.content_hash)
            };

            if code_len == 0 || code_len > MAX_CACHED_BLOCK_BYTES {
                self.stats.misses = self.stats.misses.saturating_add(1);
                return None;
            }
            self.code_buf.resize(code_len, 0);
            if !fetch_code(&mut self.code_buf[..code_len]) {
                self.stats.misses = self.stats.misses.saturating_add(1);
                return None;
            }
            let actual_hash = compute_content_hash(key, &self.code_buf[..code_len]);
            if actual_hash != expected_hash {
                self.stats.misses = self.stats.misses.saturating_add(1);
                return None;
            }

            self.access_clock = self.access_clock.saturating_add(1);
            let seq = self.access_clock;
            let shard = self.shards.get_mut(&shard_id)?;
            let entry = shard.entries.get_mut(&loc_key)?;
            entry.access_seq = seq;
            let opt = entry.block.to_opt_block();
            if opt.entry_pc != key.entry_pc || opt.entry_ctx != key.entry_ctx {
                self.stats.misses = self.stats.misses.saturating_add(1);
                return None;
            }
            self.stats.hits = self.stats.hits.saturating_add(1);
            Some(opt)
        }

        /// Inserts or updates a validated [`OptBlock`] together with its exact guest `code_bytes`.
        #[cfg(any(
            test,
            all(
                feature = "cit-runtime",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )
        ))]
        pub(crate) fn insert(&mut self, key: &BlockLookupKey, code_bytes: &[u8], opt: &OptBlock) {
            if !self.enabled
                || code_bytes.is_empty()
                || code_bytes.len() > MAX_CACHED_BLOCK_BYTES
                || opt.byte_len != code_bytes.len() as u64
                || opt.insts.is_empty()
                || opt.min_regs_bytes > MAX_CACHED_STATE_BYTES
                || opt.min_unique_bytes > MAX_CACHED_STATE_BYTES
            {
                return;
            }
            let Some(cached) = CachedOptBlock::from_opt_block(opt) else {
                return;
            };
            if !validate_cached_block(&cached, code_bytes.len() as u32) {
                return;
            }
            let loc_key = compute_loc_key(key);
            let content_hash = compute_content_hash(key, code_bytes);
            let shard_idx = loc_key[0] & ((NUM_SHARDS as u8) - 1);
            let shard_id = (key.spec_digest, shard_idx);
            self.ensure_shard_loaded(shard_id);

            let approx_bytes = estimate_entry_bytes(&cached);
            if approx_bytes > self.config.max_bytes {
                return;
            }
            self.access_clock = self.access_clock.saturating_add(1);
            let seq = self.access_clock;

            if let Some(shard) = self.shards.get_mut(&shard_id) {
                if let Some(old) = shard.entries.insert(
                    loc_key,
                    MemEntry {
                        content_hash,
                        code_len: code_bytes.len() as u32,
                        block: cached,
                        approx_bytes,
                        access_seq: seq,
                    },
                ) {
                    self.stats.approx_bytes =
                        self.stats.approx_bytes.saturating_sub(old.approx_bytes);
                } else {
                    self.stats.entries_in_memory = self.stats.entries_in_memory.saturating_add(1);
                }
                self.stats.approx_bytes = self.stats.approx_bytes.saturating_add(approx_bytes);
                shard.dirty = true;
                self.stats.inserts = self.stats.inserts.saturating_add(1);
            }
            self.enforce_bounds();
        }

        /// Atomically flushes all dirty shards to disk using `O_EXCL` temp-file rename writes,
        /// returning the number of shard files written.
        ///
        /// # Errors
        /// Returns [`JitError::Config`] if a shard write or atomic rename fails.
        pub fn flush(&mut self) -> Result<usize, JitError> {
            let Some(dir) = self.dir.clone() else {
                return Ok(0);
            };
            let dirty_ids: Vec<([u8; 32], u8)> = self
                .shards
                .iter()
                .filter_map(|(&id, sh)| sh.dirty.then_some(id))
                .collect();
            if dirty_ids.is_empty() {
                return Ok(0);
            }
            let mut written = 0usize;
            for shard_id in dirty_ids {
                let bytes = {
                    let Some(shard) = self.shards.get(&shard_id) else {
                        continue;
                    };
                    encode_shard_file(shard_id.0, shard)?
                };
                let target = shard_path(&dir, shard_id.0, shard_id.1);
                atomic_write_shard(&dir, &target, shard_id.0, shard_id.1, &bytes)?;
                if let Some(shard) = self.shards.get_mut(&shard_id) {
                    shard.dirty = false;
                }
                self.stats.shards_flushed = self.stats.shards_flushed.saturating_add(1);
                written += 1;
            }
            Ok(written)
        }

        fn ensure_shard_loaded(&mut self, shard_id: ([u8; 32], u8)) {
            if self.shards.contains_key(&shard_id) {
                return;
            }
            let Some(ref dir) = self.dir else {
                if self.enabled {
                    let _prev = self.shards.insert(shard_id, LoadedShard::new());
                }
                return;
            };
            let path = shard_path(dir, shard_id.0, shard_id.1);
            let mut loaded = LoadedShard::new();
            match fs::symlink_metadata(&path) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_file() {
                        tracing::warn!(
                            path = %path.display(),
                            "ignoring non-regular or symlinked JIT block cache shard"
                        );
                        self.stats.corrupt_recoveries =
                            self.stats.corrupt_recoveries.saturating_add(1);
                    } else if meta.len() as usize > MAX_SHARD_FILE_BYTES {
                        tracing::warn!(
                            path = %path.display(),
                            len = meta.len(),
                            "ignoring oversized JIT block cache shard"
                        );
                        self.stats.corrupt_recoveries =
                            self.stats.corrupt_recoveries.saturating_add(1);
                    } else {
                        match read_shard_bounded(&path) {
                            Ok(raw) => match decode_and_validate_shard(&raw, shard_id.0) {
                                Ok(entries) => {
                                    self.stats.shards_loaded =
                                        self.stats.shards_loaded.saturating_add(1);
                                    for wire in entries {
                                        let approx_bytes = estimate_entry_bytes(&wire.block);
                                        self.access_clock = self.access_clock.saturating_add(1);
                                        if loaded
                                            .entries
                                            .insert(
                                                wire.loc_key,
                                                MemEntry {
                                                    content_hash: wire.content_hash,
                                                    code_len: wire.code_len,
                                                    block: wire.block,
                                                    approx_bytes,
                                                    access_seq: self.access_clock,
                                                },
                                            )
                                            .is_none()
                                        {
                                            self.stats.entries_in_memory =
                                                self.stats.entries_in_memory.saturating_add(1);
                                            self.stats.approx_bytes = self
                                                .stats
                                                .approx_bytes
                                                .saturating_add(approx_bytes);
                                        }
                                    }
                                }
                                Err(reason) => {
                                    tracing::warn!(
                                        path = %path.display(),
                                        reason = %reason,
                                        "corrupt or mismatched JIT block cache shard; recovering by re-lifting"
                                    );
                                    self.stats.corrupt_recoveries =
                                        self.stats.corrupt_recoveries.saturating_add(1);
                                }
                            },
                            Err(err) => {
                                tracing::warn!(
                                    path = %path.display(),
                                    error = %err,
                                    "failed to read JIT block cache shard; recovering by re-lifting"
                                );
                                self.stats.corrupt_recoveries =
                                    self.stats.corrupt_recoveries.saturating_add(1);
                            }
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    // Cold shard not yet present on disk.
                }
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "failed to stat JIT block cache shard; recovering by re-lifting"
                    );
                    self.stats.corrupt_recoveries = self.stats.corrupt_recoveries.saturating_add(1);
                }
            }
            self.shards.insert(shard_id, loaded);
            self.enforce_bounds();
        }

        fn enforce_bounds(&mut self) {
            if self.stats.entries_in_memory <= self.config.max_entries
                && self.stats.approx_bytes <= self.config.max_bytes
            {
                return;
            }
            struct EvictCandidate {
                seq: u64,
                shard_id: ([u8; 32], u8),
                loc_key: [u8; 16],
                bytes: usize,
            }
            let mut order: Vec<EvictCandidate> = Vec::with_capacity(self.stats.entries_in_memory);
            for (&shard_id, shard) in &self.shards {
                for (&loc_key, entry) in &shard.entries {
                    order.push(EvictCandidate {
                        seq: entry.access_seq,
                        shard_id,
                        loc_key,
                        bytes: entry.approx_bytes,
                    });
                }
            }
            order.sort_unstable_by_key(|c| c.seq);
            for cand in order {
                if self.stats.entries_in_memory <= self.config.max_entries
                    && self.stats.approx_bytes <= self.config.max_bytes
                {
                    break;
                }
                if let Some(shard) = self.shards.get_mut(&cand.shard_id)
                    && shard.entries.remove(&cand.loc_key).is_some()
                {
                    shard.dirty = true;
                    self.stats.entries_in_memory = self.stats.entries_in_memory.saturating_sub(1);
                    self.stats.approx_bytes = self.stats.approx_bytes.saturating_sub(cand.bytes);
                    self.stats.evictions = self.stats.evictions.saturating_add(1);
                }
            }
        }
    }

    impl CachedOptBlock {
        fn from_opt_block(opt: &OptBlock) -> Option<Self> {
            let Ok(min_regs_bytes) = u32::try_from(opt.min_regs_bytes) else {
                return None;
            };
            let Ok(min_unique_bytes) = u32::try_from(opt.min_unique_bytes) else {
                return None;
            };
            let Ok(raw_op_count) = u32::try_from(opt.raw_op_count) else {
                return None;
            };
            let Ok(opt_op_count) = u32::try_from(opt.opt_op_count) else {
                return None;
            };
            let insts = opt
                .insts
                .iter()
                .map(|i| CachedOptInst {
                    pc: i.pc,
                    fallthrough_pc: i.fallthrough_pc,
                    insn_index: i.insn_index,
                    next_ctx_w0: i.next_ctx_w0,
                    kind: match &i.kind {
                        OptInstKind::Ops {
                            ops,
                            undo_slots,
                            has_store,
                            may_fault,
                        } => CachedOptInstKind::Ops {
                            ops: ops.clone(),
                            undo_slots: undo_slots.clone(),
                            has_store: *has_store,
                            may_fault: *may_fault,
                        },
                        OptInstKind::Bailout { .. } => CachedOptInstKind::Bailout,
                    },
                })
                .collect();
            Some(Self {
                entry_pc: opt.entry_pc,
                fallthrough_pc: opt.fallthrough_pc,
                entry_ctx: opt.entry_ctx,
                fallthrough_ctx_w0: opt.fallthrough_ctx_w0,
                byte_len: opt.byte_len,
                min_regs_bytes,
                min_unique_bytes,
                addr_mask: opt.addr_mask,
                raw_op_count,
                opt_op_count,
                insts,
                direct_targets: opt.direct_targets.clone(),
                has_compilable_prefix: opt.has_compilable_prefix,
            })
        }

        fn to_opt_block(&self) -> OptBlock {
            let insts = self
                .insts
                .iter()
                .map(|i| OptInst {
                    pc: i.pc,
                    fallthrough_pc: i.fallthrough_pc,
                    insn_index: i.insn_index,
                    next_ctx_w0: i.next_ctx_w0,
                    kind: match &i.kind {
                        CachedOptInstKind::Ops {
                            ops,
                            undo_slots,
                            has_store,
                            may_fault,
                        } => OptInstKind::Ops {
                            ops: ops.clone(),
                            undo_slots: undo_slots.clone(),
                            has_store: *has_store,
                            may_fault: *may_fault,
                        },
                        CachedOptInstKind::Bailout => OptInstKind::Bailout {
                            reason: "cached bailout",
                        },
                    },
                })
                .collect();
            OptBlock {
                entry_pc: self.entry_pc,
                fallthrough_pc: self.fallthrough_pc,
                entry_ctx: self.entry_ctx,
                fallthrough_ctx_w0: self.fallthrough_ctx_w0,
                byte_len: self.byte_len,
                min_regs_bytes: self.min_regs_bytes as usize,
                min_unique_bytes: self.min_unique_bytes as usize,
                addr_mask: self.addr_mask,
                raw_op_count: self.raw_op_count as usize,
                opt_op_count: self.opt_op_count as usize,
                insts,
                direct_targets: self.direct_targets.clone(),
                has_compilable_prefix: self.has_compilable_prefix,
            }
        }
    }

    pub(super) fn compute_loc_key(key: &BlockLookupKey) -> [u8; 16] {
        let mut h = blake3::Hasher::new();
        h.update(LOC_DOMAIN);
        h.update(&key.spec_digest);
        h.update(&key.entry_pc.to_le_bytes());
        h.update(&key.entry_ctx.to_bytes());
        h.update(&key.arch_flags.to_le_bytes());
        let out = h.finalize();
        let mut prefix = [0u8; 16];
        prefix.copy_from_slice(&out.as_bytes()[..16]);
        prefix
    }

    fn compute_content_hash(key: &BlockLookupKey, code_bytes: &[u8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(CONTENT_DOMAIN);
        h.update(&key.spec_digest);
        h.update(&key.entry_pc.to_le_bytes());
        h.update(&key.entry_ctx.to_bytes());
        h.update(&key.arch_flags.to_le_bytes());
        h.update(&(code_bytes.len() as u32).to_le_bytes());
        h.update(code_bytes);
        *h.finalize().as_bytes()
    }

    fn spec_hex16(spec_digest: [u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(16);
        for &b in &spec_digest[..8] {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    pub(super) fn shard_path(dir: &Path, spec_digest: [u8; 32], shard_idx: u8) -> PathBuf {
        let hex = spec_hex16(spec_digest);
        dir.join(format!("blk_{hex}_{shard_idx:02x}.gblk"))
    }

    fn estimate_entry_bytes(block: &CachedOptBlock) -> usize {
        let op_bytes: usize = block
            .insts
            .iter()
            .map(|i| match &i.kind {
                CachedOptInstKind::Ops {
                    ops, undo_slots, ..
                } => 24 + ops.len() * 24 + undo_slots.len() * 6,
                CachedOptInstKind::Bailout => 24,
            })
            .sum();
        96 + op_bytes + block.direct_targets.len() * 8
    }

    fn validate_cached_block(block: &CachedOptBlock, code_len: u32) -> bool {
        let min_regs = block.min_regs_bytes as usize;
        let min_uniq = block.min_unique_bytes as usize;
        if !validate_block_header(
            code_len,
            block.byte_len,
            block.insts.len(),
            min_regs,
            min_uniq,
            block.addr_mask,
        ) || block.insts[0].pc != block.entry_pc
        {
            return false;
        }
        let expected_prefix = !matches!(block.insts[0].kind, CachedOptInstKind::Bailout);
        if block.has_compilable_prefix != expected_prefix {
            return false;
        }
        for (idx, inst) in block.insts.iter().enumerate() {
            if usize::from(inst.insn_index) != idx || inst.fallthrough_pc < inst.pc {
                return false;
            }
            if let CachedOptInstKind::Ops {
                ops, undo_slots, ..
            } = &inst.kind
                && !validate_inst_ops(ops, undo_slots, min_regs, min_uniq)
            {
                return false;
            }
        }
        true
    }

    fn encode_shard_file(spec_digest: [u8; 32], shard: &LoadedShard) -> Result<Vec<u8>, JitError> {
        let mut entries: Vec<ShardEntryWire> = shard
            .entries
            .iter()
            .map(|(&loc_key, e)| ShardEntryWire {
                loc_key,
                content_hash: e.content_hash,
                code_len: e.code_len,
                block: e.block.clone(),
            })
            .collect();
        entries.sort_unstable_by_key(|e| e.loc_key);
        let payload = postcard::to_allocvec(&ShardPayload { entries })
            .map_err(|err| JitError::Config(format!("serialize block cache shard: {err}")))?;
        if HEADER_LEN + payload.len() > MAX_SHARD_FILE_BYTES {
            return Err(JitError::Config(format!(
                "serialized block cache shard exceeds {} bytes",
                MAX_SHARD_FILE_BYTES
            )));
        }
        let payload_hash = blake3::hash(&payload);
        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&spec_digest);
        out.extend_from_slice(payload_hash.as_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    fn decode_and_validate_shard(
        raw: &[u8],
        expected_spec: [u8; 32],
    ) -> Result<Vec<ShardEntryWire>, String> {
        if raw.len() < HEADER_LEN {
            return Err(format!("truncated header ({} < {HEADER_LEN})", raw.len()));
        }
        if raw[0..8] != MAGIC {
            return Err("bad shard magic".to_string());
        }
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != FORMAT_VERSION {
            return Err(format!(
                "version mismatch (file={version}, expected={FORMAT_VERSION})"
            ));
        }
        let mut file_spec = [0u8; 32];
        file_spec.copy_from_slice(&raw[12..44]);
        if file_spec != expected_spec {
            return Err("ISA spec_digest mismatch".to_string());
        }
        let mut expected_hash = [0u8; 32];
        expected_hash.copy_from_slice(&raw[44..76]);
        let payload_len = u32::from_le_bytes([raw[76], raw[77], raw[78], raw[79]]) as usize;
        if raw.len() != HEADER_LEN + payload_len {
            return Err(format!(
                "payload length mismatch (actual={}, header={payload_len})",
                raw.len().saturating_sub(HEADER_LEN)
            ));
        }
        let payload = &raw[HEADER_LEN..];
        let actual_hash = blake3::hash(payload);
        if actual_hash.as_bytes() != &expected_hash {
            return Err("payload BLAKE3 checksum mismatch".to_string());
        }
        let decoded: ShardPayload = postcard::from_bytes(payload)
            .map_err(|err| format!("postcard decode failed: {err}"))?;
        for entry in &decoded.entries {
            if !validate_cached_block(&entry.block, entry.code_len) {
                return Err("cached OptBlock failed invariant validation".to_string());
            }
        }
        Ok(decoded.entries)
    }

    fn read_shard_bounded(path: &Path) -> Result<Vec<u8>, String> {
        let file = File::open(path).map_err(|err| format!("open failed: {err}"))?;
        let meta = file
            .metadata()
            .map_err(|err| format!("fstat failed: {err}"))?;
        if !meta.is_file() {
            return Err("opened shard is not a regular file".to_string());
        }
        if meta.len() > MAX_SHARD_FILE_BYTES as u64 {
            return Err(format!(
                "shard size {} exceeds limit ({MAX_SHARD_FILE_BYTES} bytes)",
                meta.len()
            ));
        }
        let cap = usize::try_from(meta.len())
            .unwrap_or(MAX_SHARD_FILE_BYTES)
            .min(MAX_SHARD_FILE_BYTES);
        let mut raw = Vec::with_capacity(cap);
        let limit = (MAX_SHARD_FILE_BYTES as u64).saturating_add(1);
        file.take(limit)
            .read_to_end(&mut raw)
            .map_err(|err| format!("read failed: {err}"))?;
        if raw.len() > MAX_SHARD_FILE_BYTES {
            return Err(format!(
                "shard exceeded bounded read limit ({MAX_SHARD_FILE_BYTES} bytes)"
            ));
        }
        Ok(raw)
    }

    fn atomic_write_shard(
        dir: &Path,
        target: &Path,
        spec_digest: [u8; 32],
        shard_idx: u8,
        bytes: &[u8],
    ) -> Result<(), JitError> {
        let dir_meta = fs::symlink_metadata(dir).map_err(|err| {
            JitError::Config(format!(
                "inspect block cache dir `{}`: {err}",
                dir.display()
            ))
        })?;
        if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
            return Err(JitError::Config(format!(
                "refusing to write into non-directory or symlinked cache dir `{}`",
                dir.display()
            )));
        }
        if let Ok(meta) = fs::symlink_metadata(target)
            && (meta.file_type().is_symlink() || !meta.is_file())
        {
            return Err(JitError::Config(format!(
                "refusing to overwrite non-regular or symlinked cache file `{}`",
                target.display()
            )));
        }
        let hex = spec_hex16(spec_digest);
        let pid = std::process::id();
        let mut tmp_path = None;
        let mut file = None;
        for _ in 0..16 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = dir.join(format!(".tmp_{hex}_{shard_idx:02x}_{pid}_{seq}.gblk"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => {
                    tmp_path = Some(candidate);
                    file = Some(f);
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(JitError::Config(format!(
                        "create temp shard `{}`: {err}",
                        candidate.display()
                    )));
                }
            }
        }
        let (Some(tmp), Some(mut f)) = (tmp_path, file) else {
            return Err(JitError::Config(
                "unable to allocate unique O_EXCL temp file for block cache shard".to_string(),
            ));
        };
        if let Err(err) = f.write_all(bytes).and_then(|()| f.flush()) {
            if let Err(rm_err) = fs::remove_file(&tmp) {
                tracing::warn!(path = %tmp.display(), error = %rm_err, "failed to remove temp shard");
            }
            return Err(JitError::Config(format!(
                "write temp shard `{}`: {err}",
                tmp.display()
            )));
        }
        drop(f);
        if let Err(err) = fs::rename(&tmp, target) {
            if let Err(rm_err) = fs::remove_file(&tmp) {
                tracing::warn!(path = %tmp.display(), error = %rm_err, "failed to remove temp shard");
            }
            return Err(JitError::Config(format!(
                "atomic rename `{}` -> `{}`: {err}",
                tmp.display(),
                target.display()
            )));
        }
        Ok(())
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
pub use imp::PersistentBlockCache;
#[cfg(not(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
)))]
pub use stub::PersistentBlockCache;

/// Thread-safe handle allowing multiple homogeneous SMP [`crate::JitEngine`] instances to share a
/// single [`PersistentBlockCache`] of normalized [`crate::OptBlock`] IR.
pub type SharedBlockCache = std::sync::Arc<std::sync::Mutex<PersistentBlockCache>>;

#[cfg(all(test, not(target_family = "wasm")))]
mod tests;
