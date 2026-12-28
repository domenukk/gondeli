// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded gzip/ETag asset cache and `/isa/` + `/kernels/` catalogs for [`crate::web_srv`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File, Metadata};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::{Compression, GzBuilder};
use gndli_agent::SandboxMode;
use gndli_agent::gndli_sleigh::{CompiledIsa, LanguageDef, LanguageRegistry, RegistryLoadOptions};
use gndli_core::{ArchId, Endianness};
use serde::Serialize;

use crate::error::CliError;
use crate::fs_safe::{
    create_dir_private, ensure_dir_no_symlink, open_regular_nofollow, reject_symlink_if_exists,
    write_file_atomic_no_symlink,
};

/// Maximum total compressed bytes retained in the in-memory HTTP gzip cache (`128 MiB`).
pub(crate) const MAX_GZIP_CACHE_BYTES: usize = 128 * 1024 * 1024;
/// Maximum uncompressed single-file size eligible for in-memory gzip caching (`64 MiB`).
pub(crate) const MAX_GZIP_ENTRY_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum total cache keys (including metadata-only ETag entries for large/incompressible files).
const MAX_CACHE_ENTRIES: usize = 1_024;
/// Maximum `.gisa` file size parsed when indexing a prebuilt `--isa-dir` (`128 MiB`).
const MAX_ISA_FILE_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum accepted single-component filename length for `/isa/` and `/kernels/`.
const MAX_SAFE_FILENAME_LEN: usize = 200;
const HASH_BUF_LEN: usize = 64 * 1024;

static ISA_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Cache key combining canonical path, modification timestamp, and byte length.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct AssetCacheKey {
    path: PathBuf,
    mtime_secs: u64,
    mtime_nanos: u32,
    len: u64,
}

impl AssetCacheKey {
    pub(crate) fn from_metadata(path: &Path, meta: &Metadata) -> Self {
        let (mtime_secs, mtime_nanos) = match meta.modified() {
            Ok(ts) => match ts.duration_since(UNIX_EPOCH) {
                Ok(dur) => (dur.as_secs(), dur.subsec_nanos()),
                Err(_before_epoch) => (0, 0),
            },
            Err(_unsupported) => (0, 0),
        };
        Self {
            path: path.to_path_buf(),
            mtime_secs,
            mtime_nanos,
            len: meta.len(),
        }
    }
}

/// Cached gzip-compressed asset payload with its matching strong BLAKE3 `ETag`.
pub(crate) struct GzipAsset {
    pub(crate) etag: String,
    pub(crate) bytes: Arc<[u8]>,
}

struct CachedAsset {
    etag_raw: String,
    etag_gzip: Option<String>,
    gzip_bytes: Option<Arc<[u8]>>,
    last_used: u64,
}

struct AssetCacheInner {
    entries: BTreeMap<AssetCacheKey, CachedAsset>,
    total_gzip_bytes: usize,
    tick: u64,
}

/// Thread-safe bounded `BTreeMap` caching BLAKE3 ETags and deterministic gzip bytes.
pub(crate) struct AssetCache {
    inner: Mutex<AssetCacheInner>,
}

impl Default for AssetCache {
    fn default() -> Self {
        Self {
            inner: Mutex::new(AssetCacheInner {
                entries: BTreeMap::new(),
                total_gzip_bytes: 0,
                tick: 0,
            }),
        }
    }
}

impl AssetCache {
    pub(crate) fn get_or_build_gzip(
        &self,
        key: &AssetCacheKey,
        file: &mut File,
    ) -> io::Result<Option<GzipAsset>> {
        self.get_or_build_gzip_with_limit(key, file, MAX_GZIP_ENTRY_BYTES)
    }

    fn get_or_build_gzip_with_limit(
        &self,
        key: &AssetCacheKey,
        file: &mut File,
        max_bytes: u64,
    ) -> io::Result<Option<GzipAsset>> {
        if let Ok(mut guard) = self.inner.lock() {
            guard.tick = guard.tick.wrapping_add(1);
            let now = guard.tick;
            if let Some(entry) = guard.entries.get_mut(key) {
                entry.last_used = now;
                if let (Some(etag), Some(bytes)) = (&entry.etag_gzip, &entry.gzip_bytes) {
                    return Ok(Some(GzipAsset {
                        etag: etag.clone(),
                        bytes: Arc::clone(bytes),
                    }));
                }
            }
        }

        let mut raw = Vec::new();
        let cap = max_bytes.saturating_add(1);
        let _read = Read::by_ref(file).take(cap).read_to_end(&mut raw)?;
        if raw.len() as u64 > max_bytes {
            let _pos = file.seek(SeekFrom::Start(0))?;
            return Ok(None);
        }
        let raw_hex = blake3::hash(&raw).to_hex();
        let etag_raw = format!("\"{raw_hex}\"");
        let etag_gzip = format!("\"{raw_hex}-gzip\"");
        let compressed = gzip_compress_deterministic(&raw)?;
        let arc: Arc<[u8]> = Arc::from(compressed);

        if let Ok(mut guard) = self.inner.lock() {
            guard.tick = guard.tick.wrapping_add(1);
            let now = guard.tick;
            let cache_gzip = arc.len() <= MAX_GZIP_CACHE_BYTES;
            if cache_gzip {
                guard.evict_for(arc.len(), true);
                if let Some(prev) = guard.entries.remove(key)
                    && let Some(prev_gz) = prev.gzip_bytes
                {
                    guard.total_gzip_bytes = guard.total_gzip_bytes.saturating_sub(prev_gz.len());
                }
                guard.total_gzip_bytes = guard.total_gzip_bytes.saturating_add(arc.len());
                let _prev = guard.entries.insert(
                    key.clone(),
                    CachedAsset {
                        etag_raw,
                        etag_gzip: Some(etag_gzip.clone()),
                        gzip_bytes: Some(Arc::clone(&arc)),
                        last_used: now,
                    },
                );
            }
        }

        Ok(Some(GzipAsset {
            etag: etag_gzip,
            bytes: arc,
        }))
    }

    pub(crate) fn get_or_hash_raw(
        &self,
        key: &AssetCacheKey,
        file: &mut File,
    ) -> io::Result<String> {
        if let Ok(mut guard) = self.inner.lock() {
            guard.tick = guard.tick.wrapping_add(1);
            let now = guard.tick;
            if let Some(entry) = guard.entries.get_mut(key) {
                entry.last_used = now;
                return Ok(entry.etag_raw.clone());
            }
        }

        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; HASH_BUF_LEN];
        loop {
            match file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let _h = hasher.update(&buf[..n]);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        let _pos = file.seek(SeekFrom::Start(0))?;
        let etag_raw = format!("\"{}\"", hasher.finalize().to_hex());

        if let Ok(mut guard) = self.inner.lock() {
            guard.tick = guard.tick.wrapping_add(1);
            let now = guard.tick;
            if !guard.entries.contains_key(key) {
                guard.evict_for(0, false);
                let _prev = guard.entries.insert(
                    key.clone(),
                    CachedAsset {
                        etag_raw: etag_raw.clone(),
                        etag_gzip: None,
                        gzip_bytes: None,
                        last_used: now,
                    },
                );
            }
        }

        Ok(etag_raw)
    }
}

impl AssetCacheInner {
    fn evict_for(&mut self, incoming_gzip: usize, need_gzip_space: bool) {
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_CACHE_ENTRIES
                || self.total_gzip_bytes.saturating_add(incoming_gzip) > MAX_GZIP_CACHE_BYTES)
        {
            let over_bytes = need_gzip_space
                && self.total_gzip_bytes.saturating_add(incoming_gzip) > MAX_GZIP_CACHE_BYTES;
            let victim = self
                .entries
                .iter()
                .filter(|(_, val)| !over_bytes || val.gzip_bytes.is_some())
                .min_by_key(|(_, val)| val.last_used)
                .map(|(k, _)| k.clone());
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key)
                && let Some(gz) = removed.gzip_bytes
            {
                self.total_gzip_bytes = self.total_gzip_bytes.saturating_sub(gz.len());
            }
        }
    }
}

/// Compress `raw` bytes deterministically with gzip (`mtime = 0`, fast level).
pub(crate) fn gzip_compress_deterministic(raw: &[u8]) -> io::Result<Vec<u8>> {
    let mut enc = GzBuilder::new()
        .mtime(0)
        .write(Vec::with_capacity(raw.len() / 2), Compression::fast());
    enc.write_all(raw)?;
    enc.finish()
}

/// Return `true` when `path` carries a compressible static asset extension.
pub(crate) fn is_compressible_path(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    matches!(
        ext.as_deref(),
        Some("wasm" | "js" | "mjs" | "css" | "html" | "htm" | "gisa" | "json" | "svg" | "txt")
    )
}

/// Return `true` when an `Accept-Encoding` header explicitly allows `gzip` (with `q > 0`).
pub(crate) fn accepts_gzip(header: Option<&str>) -> bool {
    let Some(raw) = header else {
        return false;
    };
    for part in raw.split(',') {
        let mut pieces = part.split(';');
        let coding = pieces.next().map_or("", str::trim);
        if !coding.eq_ignore_ascii_case("gzip") && !coding.eq_ignore_ascii_case("x-gzip") {
            continue;
        }
        let mut q: f32 = 1.0;
        for param in pieces {
            if let Some((k, v)) = param.split_once('=')
                && k.trim().eq_ignore_ascii_case("q")
            {
                q = v.trim().parse::<f32>().unwrap_or(0.0);
            }
        }
        return q > 0.0;
    }
    false
}

/// Return `true` when an `If-None-Match` header matches `etag` (RFC 9110 §13.1.2 weak match).
pub(crate) fn if_none_match_matches(header: Option<&str>, etag: &str) -> bool {
    let Some(raw) = header else {
        return false;
    };
    let trimmed = raw.trim();
    if trimmed == "*" {
        return true;
    }
    let target = strip_weak_prefix(etag.trim());
    for candidate in trimmed.split(',') {
        if strip_weak_prefix(candidate.trim()) == target {
            return true;
        }
    }
    false
}

fn strip_weak_prefix(tag: &str) -> &str {
    tag.strip_prefix("W/")
        .or_else(|| tag.strip_prefix("w/"))
        .unwrap_or(tag)
}

/// Strictly validate a single-component filename (no `..`, `/`, `\`, NUL, or leading `.`).
pub(crate) fn is_safe_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SAFE_FILENAME_LEN
        && !name.starts_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn sanitize_isa_stem(lang_id: &str) -> String {
    let mut out = String::with_capacity(lang_id.len());
    for ch in lang_id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().all(|c| c == '_') {
        "unknown".to_string()
    } else {
        out
    }
}

fn endian_label(endian: Endianness) -> &'static str {
    match endian {
        Endianness::Little => "le",
        Endianness::Big => "be",
    }
}

fn arch_label(arch: ArchId, fallback_proc: &str) -> String {
    match arch {
        ArchId::X86_64 => "x86_64".to_string(),
        ArchId::X86 => "x86".to_string(),
        ArchId::Aarch64 => "aarch64".to_string(),
        ArchId::Arm => "arm".to_string(),
        ArchId::Thumb => "thumb".to_string(),
        ArchId::Riscv64 => "riscv64".to_string(),
        ArchId::Riscv32 => "riscv32".to_string(),
        ArchId::Mips64 => "mips64".to_string(),
        ArchId::Mips32 => "mips32".to_string(),
        ArchId::Custom(_) => fallback_proc.to_ascii_lowercase(),
    }
}

fn arch_label_from_def(def: &LanguageDef) -> String {
    let arch = gndli_agent::gndli_sleigh::infer_arch_id(def);
    arch_label(arch, &def.processor)
}

#[derive(Clone, Serialize)]
struct IsaIndexEntry {
    language_id: String,
    filename: String,
    arch: String,
    bits: u32,
    endian: &'static str,
    size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    etag: Option<String>,
}

#[derive(Clone)]
struct PrebuiltIsaMeta {
    language_id: String,
    arch: String,
    bits: u32,
    endian: &'static str,
    size_bytes: u64,
    etag: String,
}

#[derive(Default)]
struct IsaCatalogState {
    meta_cache: BTreeMap<AssetCacheKey, PrebuiltIsaMeta>,
    exported_etags: BTreeMap<String, String>,
}

impl IsaCatalogState {
    fn insert_meta(&mut self, key: AssetCacheKey, meta: PrebuiltIsaMeta) {
        if !self.meta_cache.contains_key(&key) {
            while self.meta_cache.len() >= MAX_CACHE_ENTRIES {
                if self.meta_cache.pop_first().is_none() {
                    break;
                }
            }
        }
        let _prev = self.meta_cache.insert(key, meta);
    }
}

/// Read-only `.gisa` catalog with optional lazy `.gisa` v2 export from a Ghidra `Processors` dir.
pub(crate) struct IsaCatalog {
    canon_dir: PathBuf,
    cache_dir: Option<PathBuf>,
    temp_cache_dir: Option<PathBuf>,
    registry: Option<LanguageRegistry>,
    state: Mutex<IsaCatalogState>,
    export_lock: Mutex<()>,
}

impl Drop for IsaCatalog {
    fn drop(&mut self) {
        if let Some(ref tmp) = self.temp_cache_dir {
            let _rm = fs::remove_dir_all(tmp);
        }
    }
}

impl IsaCatalog {
    pub(crate) fn open(
        isa_dir: &Path,
        isa_cache_dir: Option<&Path>,
        sandbox: SandboxMode,
    ) -> Result<Self, CliError> {
        if sandbox.is_secure() {
            reject_symlink_if_exists(isa_dir)?;
        }
        let canon_dir = fs::canonicalize(isa_dir).map_err(|err| {
            CliError::runtime(format!(
                "failed to resolve --isa-dir `{}`: {err}",
                isa_dir.display()
            ))
        })?;
        if !canon_dir.is_dir() {
            return Err(CliError::runtime(format!(
                "--isa-dir `{}` is not a directory",
                canon_dir.display()
            )));
        }

        let mut reg = LanguageRegistry::new();
        let registry = match reg.scan_processors_dir(&canon_dir) {
            Ok(n) if n > 0 => Some(reg),
            Ok(_) => None,
            Err(err) => {
                tracing::warn!(
                    "gndli web: failed to scan SLEIGH processors in `{}`: {err}",
                    canon_dir.display()
                );
                None
            }
        };

        let (cache_dir, temp_cache_dir) = if let Some(explicit) = isa_cache_dir {
            reject_symlink_if_exists(explicit)?;
            if explicit.exists() {
                let canon_cache = fs::canonicalize(explicit).map_err(|err| {
                    CliError::runtime(format!(
                        "failed to resolve --isa-cache-dir `{}`: {err}",
                        explicit.display()
                    ))
                })?;
                if !canon_cache.is_dir() {
                    return Err(CliError::runtime(format!(
                        "--isa-cache-dir `{}` is not a directory",
                        canon_cache.display()
                    )));
                }
                (Some(canon_cache), None)
            } else if sandbox.is_secure() {
                return Err(CliError::runtime(
                    "sandbox violation: cannot create --isa-cache-dir in --secure mode",
                ));
            } else {
                ensure_dir_no_symlink(explicit)?;
                let canon_cache = fs::canonicalize(explicit)?;
                (Some(canon_cache), None)
            }
        } else if registry.is_some() && !sandbox.is_secure() {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let seq = ISA_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp = std::env::temp_dir().join(format!(
                ".gndli-web-isa-{}-{seq}-{nanos}",
                std::process::id()
            ));
            create_dir_private(&tmp)?;
            (Some(tmp.clone()), Some(tmp))
        } else {
            (None, None)
        };

        Ok(Self {
            canon_dir,
            cache_dir,
            temp_cache_dir,
            registry,
            state: Mutex::new(IsaCatalogState::default()),
            export_lock: Mutex::new(()),
        })
    }

    pub(crate) fn index_json(&self) -> Result<Vec<u8>, CliError> {
        let mut by_filename: BTreeMap<String, IsaIndexEntry> = BTreeMap::new();

        if let Ok(read_dir) = fs::read_dir(&self.canon_dir) {
            let mut files: Vec<PathBuf> = Vec::new();
            for entry_res in read_dir {
                let Ok(entry) = entry_res else {
                    continue;
                };
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                if ft.is_file() {
                    files.push(entry.path());
                }
            }
            files.sort();
            for path in files {
                let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !fname.ends_with(".gisa") || !is_safe_filename(fname) {
                    continue;
                }
                if let Some(meta) = self.inspect_prebuilt_gisa(&path) {
                    let _prev = by_filename.insert(
                        fname.to_string(),
                        IsaIndexEntry {
                            language_id: meta.language_id,
                            filename: fname.to_string(),
                            arch: meta.arch,
                            bits: meta.bits,
                            endian: meta.endian,
                            size_bytes: meta.size_bytes,
                            etag: Some(meta.etag),
                        },
                    );
                }
            }
        }

        if let Some(ref reg) = self.registry {
            for def in reg.list() {
                let filename = format!("{}.gisa", sanitize_isa_stem(&def.id));
                if by_filename.contains_key(&filename) || !is_safe_filename(&filename) {
                    continue;
                }
                let mut size_bytes = 0u64;
                let mut etag = None;
                if let Some(ref cdir) = self.cache_dir {
                    let cpath = cdir.join(&filename);
                    if let Ok(lmeta) = fs::symlink_metadata(&cpath)
                        && !lmeta.file_type().is_symlink()
                        && lmeta.is_file()
                    {
                        size_bytes = lmeta.len();
                        if let Ok(guard) = self.state.lock() {
                            etag = guard.exported_etags.get(&filename).cloned();
                        }
                    }
                }
                let _prev = by_filename.insert(
                    filename.clone(),
                    IsaIndexEntry {
                        language_id: def.id.clone(),
                        filename,
                        arch: arch_label_from_def(def),
                        bits: def.size,
                        endian: endian_label(def.endian),
                        size_bytes,
                        etag,
                    },
                );
            }
        }

        let mut list: Vec<IsaIndexEntry> = by_filename.into_values().collect();
        list.sort_by(|a, b| {
            a.language_id
                .cmp(&b.language_id)
                .then_with(|| a.filename.cmp(&b.filename))
        });
        serde_json::to_vec(&list)
            .map_err(|err| CliError::runtime(format!("failed to serialize /isa/index.json: {err}")))
    }

    fn inspect_prebuilt_gisa(&self, path: &Path) -> Option<PrebuiltIsaMeta> {
        let Ok(mut file) = open_regular_nofollow(path) else {
            return None;
        };
        let Ok(meta) = file.metadata() else {
            return None;
        };
        if !meta.is_file() || meta.len() > MAX_ISA_FILE_BYTES {
            return None;
        }
        let key = AssetCacheKey::from_metadata(path, &meta);
        if let Ok(guard) = self.state.lock()
            && let Some(cached) = guard.meta_cache.get(&key)
        {
            return Some(cached.clone());
        }
        let mut bytes = Vec::new();
        let cap = MAX_ISA_FILE_BYTES.saturating_add(1);
        if let Err(err) = Read::by_ref(&mut file).take(cap).read_to_end(&mut bytes) {
            tracing::warn!(
                "gndli web: failed to read .gisa `{}`: {err}",
                path.display()
            );
            return None;
        }
        if bytes.len() as u64 > MAX_ISA_FILE_BYTES {
            tracing::warn!(
                "gndli web: ignoring .gisa `{}` exceeding {MAX_ISA_FILE_BYTES} bytes",
                path.display()
            );
            return None;
        }
        let isa = match CompiledIsa::from_bytes(&bytes) {
            Ok(isa) => isa,
            Err(err) => {
                tracing::warn!(
                    "gndli web: ignoring invalid .gisa `{}`: {err}",
                    path.display()
                );
                return None;
            }
        };
        let info = isa.info();
        let proc_hint = info.language_id.split(':').next().unwrap_or("custom");
        let parsed = PrebuiltIsaMeta {
            language_id: info.language_id.clone(),
            arch: arch_label(info.arch, proc_hint),
            bits: info.addr_bits,
            endian: endian_label(info.endian),
            size_bytes: meta.len(),
            etag: format!("\"{}\"", blake3::hash(&bytes).to_hex()),
        };
        if let Ok(mut guard) = self.state.lock() {
            guard.insert_meta(key, parsed.clone());
        }
        Some(parsed)
    }

    pub(crate) fn resolve_file(
        &self,
        filename: &str,
        sandbox: SandboxMode,
    ) -> Result<PathBuf, u16> {
        if !is_safe_filename(filename) {
            return Err(403);
        }
        if !filename.ends_with(".gisa") {
            return Err(404);
        }

        let direct = self.canon_dir.join(filename);
        match fs::symlink_metadata(&direct) {
            Ok(m) if m.file_type().is_symlink() => return Err(403),
            Ok(m) if m.is_file() => return Ok(direct),
            Ok(_) => return Err(404),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(_other) => return Err(403),
        }

        if let Some(ref cdir) = self.cache_dir {
            let cached = cdir.join(filename);
            match fs::symlink_metadata(&cached) {
                Ok(m) if m.file_type().is_symlink() => return Err(403),
                Ok(m) if m.is_file() => return Ok(cached),
                Ok(_) => return Err(404),
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(_other) => return Err(403),
            }
        }

        let Some(ref reg) = self.registry else {
            return Err(404);
        };
        let Some(def) = reg
            .list()
            .find(|d| format!("{}.gisa", sanitize_isa_stem(&d.id)) == filename)
        else {
            return Err(404);
        };
        if sandbox.is_secure() {
            return Err(403);
        }
        let Some(ref cdir) = self.cache_dir else {
            return Err(500);
        };

        let Ok(_export_guard) = self.export_lock.lock() else {
            return Err(500);
        };
        let target = cdir.join(filename);
        match fs::symlink_metadata(&target) {
            Ok(m) if m.file_type().is_symlink() => return Err(403),
            Ok(m) if m.is_file() => return Ok(target),
            Ok(_) => return Err(404),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(_other) => return Err(403),
        }

        let compiler_id = def
            .compilers
            .iter()
            .find(|c| c.id == "gcc")
            .or_else(|| def.compilers.iter().find(|c| c.id == "default"))
            .map(|c| c.id.as_str());
        let isa = match reg.load_language_with_options(
            &def.id,
            compiler_id,
            RegistryLoadOptions::with_hot_isa(),
        ) {
            Ok(isa) => isa,
            Err(err) => {
                tracing::warn!(
                    "gndli web: lazy .gisa export failed for `{}`: {err}",
                    def.id
                );
                return Err(500);
            }
        };
        let encoded = match isa.to_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!("gndli web: .gisa encode failed for `{}`: {err}", def.id);
                return Err(500);
            }
        };
        let etag = format!("\"{}\"", blake3::hash(&encoded).to_hex());
        if let Err(err) = write_file_atomic_no_symlink(&target, &encoded) {
            tracing::warn!(
                "gndli web: failed to cache exported .gisa `{}`: {err}",
                target.display()
            );
            return Err(500);
        }
        if let Ok(mut guard) = self.state.lock() {
            let _prev = guard.exported_etags.insert(filename.to_string(), etag);
        }
        Ok(target)
    }
}

#[derive(Serialize)]
struct KernelIndexEntry {
    filename: String,
    size_bytes: u64,
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    arch: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    board: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    is_raw_bin: Option<bool>,
}

/// Strictly single-directory, non-recursive, symlink-checked catalog for `--kernels-dir`.
pub(crate) struct KernelCatalog {
    canon_dir: PathBuf,
}

impl KernelCatalog {
    pub(crate) fn open(dir: &Path, sandbox: SandboxMode) -> Result<Self, CliError> {
        if sandbox.is_secure() {
            return Err(CliError::runtime(
                "sandbox violation: --kernels-dir is forbidden in --secure mode",
            ));
        }
        reject_symlink_if_exists(dir)?;
        let canon_dir = fs::canonicalize(dir).map_err(|err| {
            CliError::runtime(format!(
                "failed to resolve --kernels-dir `{}`: {err}",
                dir.display()
            ))
        })?;
        if !canon_dir.is_dir() {
            return Err(CliError::runtime(format!(
                "--kernels-dir `{}` is not a directory",
                canon_dir.display()
            )));
        }
        Ok(Self { canon_dir })
    }

    pub(crate) fn index_json(&self) -> Result<Vec<u8>, CliError> {
        let mut list: Vec<KernelIndexEntry> = Vec::new();
        let read_dir = fs::read_dir(&self.canon_dir).map_err(|err| {
            CliError::runtime(format!(
                "failed to read --kernels-dir `{}`: {err}",
                self.canon_dir.display()
            ))
        })?;
        for entry_res in read_dir {
            let Ok(entry) = entry_res else {
                continue;
            };
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let path = entry.path();
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if fname == "index.json" || !is_safe_filename(fname) {
                continue;
            }
            let Ok(lmeta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if lmeta.file_type().is_symlink() || !lmeta.is_file() {
                continue;
            }
            list.push(classify_kernel_entry(fname, lmeta.len()));
        }
        list.sort_by(|a, b| a.filename.cmp(&b.filename));
        serde_json::to_vec(&list).map_err(|err| {
            CliError::runtime(format!("failed to serialize /kernels/index.json: {err}"))
        })
    }

    pub(crate) fn resolve_file(&self, filename: &str) -> Result<PathBuf, u16> {
        if !is_safe_filename(filename) || filename == "index.json" {
            return Err(403);
        }
        let cand = self.canon_dir.join(filename);
        match fs::symlink_metadata(&cand) {
            Ok(m) if m.file_type().is_symlink() => Err(403),
            Ok(m) if !m.is_file() => Err(404),
            Ok(_) => match fs::canonicalize(&cand) {
                Ok(canon) if canon.parent() == Some(self.canon_dir.as_path()) => Ok(cand),
                Ok(_) => Err(403),
                Err(_err) => Err(404),
            },
            Err(err) if err.kind() == io::ErrorKind::NotFound => Err(404),
            Err(_other) => Err(403),
        }
    }
}

fn classify_kernel_entry(filename: &str, size_bytes: u64) -> KernelIndexEntry {
    let lower = filename.to_ascii_lowercase();
    let kind = if lower.ends_with(".dtb") {
        "dtb"
    } else if lower.contains("initramfs")
        || lower.contains("initrd")
        || lower.ends_with(".cpio")
        || lower.ends_with(".cpio.gz")
    {
        "initrd"
    } else if lower.starts_with("image")
        || lower.starts_with("vmlinux")
        || lower.starts_with("vmlinuz")
        || lower.starts_with("bzimage")
        || lower.starts_with("zimage")
    {
        "kernel"
    } else {
        "raw"
    };
    let mut arch = None;
    let mut board = None;
    if lower.contains("aarch64") || lower.contains("arm64") {
        arch = Some("aarch64");
        board = Some("aarch64_virt");
    } else if lower.contains("riscv64") || lower.contains("rv64") {
        arch = Some("riscv64");
        board = Some("riscv64_virt");
    } else if lower.contains("x86_64") || lower.contains("amd64") {
        arch = Some("x86_64");
        board = Some("x86_64_pc");
    } else if lower.contains("cortex") || lower.contains("m33") {
        arch = Some("thumb");
        board = Some("cortex_m33_tz");
    } else if lower.contains("arm") {
        arch = Some("arm");
        board = Some("arm_virt");
    }
    let is_raw_bin = if kind == "raw" && lower.ends_with(".bin") {
        Some(true)
    } else {
        None
    };
    KernelIndexEntry {
        filename: filename.to_string(),
        size_bytes,
        kind,
        arch,
        board,
        is_raw_bin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TmpAsset {
        dir: PathBuf,
        path: PathBuf,
    }

    fn make_tmp_file(label: &str, data: &[u8]) -> TmpAsset {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gndli_web_assets_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("item.js");
        fs::write(&path, data).unwrap();
        TmpAsset { dir, path }
    }

    #[test]
    fn gzip_builder_returns_none_and_rewinds_when_file_exceeds_limit() {
        let payload = vec![b'A'; 128];
        let tmp = make_tmp_file("grow", &payload);
        let dir = tmp.dir;
        let path = tmp.path;
        let cache = AssetCache::default();
        let mut file = File::open(&path).unwrap();
        let meta = file.metadata().unwrap();
        // Simulate a key captured before concurrent growth past the limit.
        let stale_key = AssetCacheKey {
            path: path.clone(),
            mtime_secs: AssetCacheKey::from_metadata(&path, &meta).mtime_secs,
            mtime_nanos: 0,
            len: 32,
        };
        let skipped = cache
            .get_or_build_gzip_with_limit(&stale_key, &mut file, 64)
            .unwrap();
        assert!(skipped.is_none());
        assert_eq!(file.stream_position().unwrap(), 0);

        let cached = cache
            .get_or_build_gzip_with_limit(&stale_key, &mut file, 256)
            .unwrap();
        assert!(cached.is_some());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn isa_meta_cache_caps_at_max_entries_evicting_first() {
        let mut state = IsaCatalogState::default();
        for i in 0..(MAX_CACHE_ENTRIES + 5) {
            let key = AssetCacheKey {
                path: PathBuf::from(format!("/isa/k{i:05}.gisa")),
                mtime_secs: i as u64,
                mtime_nanos: 0,
                len: 16,
            };
            let meta = PrebuiltIsaMeta {
                language_id: format!("TEST:LE:32:default:{i}"),
                arch: "test".to_string(),
                bits: 32,
                endian: "le",
                size_bytes: 16,
                etag: format!("\"{i}\""),
            };
            state.insert_meta(key, meta);
        }
        assert_eq!(state.meta_cache.len(), MAX_CACHE_ENTRIES);
        let first_key = state.meta_cache.first_key_value().unwrap().0;
        assert_eq!(first_key.path, PathBuf::from("/isa/k00005.gisa"));
    }
}
