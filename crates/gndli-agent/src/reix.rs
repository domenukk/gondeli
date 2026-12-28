//! `GNDX0004` direct-to-disk streaming semantic index (with legacy 64-byte `REIX0003` read support).
//!
//! Format layout (little-endian):
//! - Fixed 64-byte header:
//!   - `0..8`:   magic `b"GNDX0004"` (legacy 64-byte Gondeli files used `b"REIX0003"`)
//!   - `8..12`:  version `u32` (`4` for `GNDX0004`; `3` for legacy 64-byte `REIX0003`)
//!   - `12..16`: flags `u32` (`bit 0` = `REIX_FLAG_NO_DECOMPILE`)
//!   - `16..24`: `func_count: u64`
//!   - `24..32`: `sym_count: u64`
//!   - `32..40`: `xref_count: u64`
//!   - `40..48`: `dir_offset: u64`
//!   - `48..56`: `sym_offset: u64`
//!   - `56..64`: `xref_offset: u64`
//! - Streamed function records (`u32 len` + `postcard`-encoded [`ReixFuncRecord`]), where
//!   `decompiled_c_zlib` is RFC 1950 DEFLATE-compressed UTF-8 and strictly empty when
//!   `DecompilePolicy::Forbidden` (`no_decompile == true`).
//! - Sorted fixed-width 36-byte function directory entries `(entry: u64, func_id: u64,
//!   file_off: u64, rec_len: u32, name_hash: u64)` ordered by `(entry, func_id)` for `O(log N)`
//!   binary-search lookup without loading function bodies into RAM.
//! - Sorted symbol table (`u64 byte_len` + `postcard` `Vec<ReixSymbol>`).
//! - Sorted data-xref table (`u64 byte_len` + `postcard` `Vec<ReixXref>`).
//! - Trailing 32-byte BLAKE3 integrity digest covering bytes `[0..file_len - 32)`.

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
use std::fs::{File, OpenOptions};
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{BufWriter, ErrorKind, Seek, SeekFrom, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use flate2::Compression;
use flate2::read::ZlibDecoder;
#[cfg(not(target_arch = "wasm32"))]
use flate2::write::ZlibEncoder;
#[cfg(not(target_arch = "wasm32"))]
use gndli_core::{AnalysisPolicy, DecompilePolicy};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;

/// Canonical 8-byte magic header written for `GNDX0004` streaming index files.
pub const REIX_MAGIC: &[u8; 8] = b"GNDX0004";

/// Legacy 8-byte magic header accepted for read-only backward compatibility with Gondeli v3
/// 64-byte index files.
pub const REIX_LEGACY_MAGIC: &[u8; 8] = b"REIX0003";

/// Current `GNDX` binary format version.
pub const REIX_VERSION: u32 = 4;

/// Legacy 64-byte Gondeli `REIX0003` format version.
pub const REIX_LEGACY_VERSION: u32 = 3;

const FOREIGN_REIX_ERROR: &str =
    "foreign REIX0003 semantic index format; expected Gondeli GNDX0004";

/// Fixed header length in bytes.
pub const REIX_HEADER_LEN: usize = 64;

/// Fixed size of one directory slot in bytes (`entry + func_id + file_off + rec_len + name_hash`).
pub const REIX_DIR_ENTRY_LEN: usize = 36;

/// Header flag indicating `decompiled_c` was omitted due to `--no-decompile`.
pub const REIX_FLAG_NO_DECOMPILE: u32 = 1 << 0;

/// Maximum uncompressed bytes allowed for a single `decompiled_c` function body (`16 MiB`).
pub const MAX_REIX_CODE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum serialized byte length of a single `ReixFuncRecord` (`32 MiB`).
pub const MAX_REIX_RECORD_BYTES: usize = 32 * 1024 * 1024;

/// Maximum size of a single symbol or xref table (`256 MiB`).
pub const MAX_REIX_TABLE_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum number of functions indexed in one file (`4_000_000`).
pub const MAX_REIX_FUNCS: u64 = 4_000_000;

fn rerr(msg: impl std::fmt::Display) -> AgentError {
    AgentError::InvalidArgument(format!("reix: {msg}"))
}

/// Deterministic FNV-1a 64-bit hash over UTF-8 symbol/function names for fast name filtering.
#[must_use]
pub fn fnv1a_name_hash(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Stack-local variable metadata stored inside a [`ReixFuncRecord`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ReixLocal {
    /// Variable name.
    pub name: String,
    /// Signed offset relative to the canonical stack/frame pointer.
    pub stack_offset: i64,
    /// Size in bytes (`0` if unknown).
    pub size: u32,
    /// Brief type label (e.g., `"u32"`, `"struct Hdr *"`).
    pub type_label: String,
}

/// Input function metadata passed to [`ReixWriter::write_function`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReixFuncInput {
    /// Target binary identifier (e.g., `"default"` or `"ap-bl31"`).
    pub target_id: String,
    /// Numeric function identifier (`FuncId.0`).
    pub func_id: u64,
    /// Entry address offset.
    pub entry: u64,
    /// Byte size (`0` if unknown).
    pub size: u64,
    /// Function name.
    pub name: String,
    /// Recovered stack locals.
    pub stack_locals: Vec<ReixLocal>,
    /// Optional relative path to paired source file (absolute/`..` rejected).
    pub source_c_path: Option<String>,
    /// Stripped/canonical outgoing callee names or hex addresses.
    pub callees: Vec<String>,
    /// Optional decompiled C text (DEFLATE-compressed unless `--no-decompile` is active).
    pub decompiled_c: Option<String>,
}

/// On-disk record serialized per function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReixFuncRecord {
    /// Target binary identifier.
    pub target_id: String,
    /// Numeric function identifier (`FuncId.0`).
    pub func_id: u64,
    /// Entry address offset.
    pub entry: u64,
    /// Byte size (`0` if unknown).
    pub size: u64,
    /// Function name.
    pub name: String,
    /// Recovered stack locals.
    pub stack_locals: Vec<ReixLocal>,
    /// Optional relative source file path.
    pub source_c_path: Option<String>,
    /// Outgoing callee identifiers.
    pub callees: Vec<String>,
    /// RFC 1950 zlib-compressed `decompiled_c` (empty if absent or omitted via `--no-decompile`).
    pub decompiled_c_zlib: Vec<u8>,
}

impl ReixFuncRecord {
    /// Inflate [`Self::decompiled_c_zlib`] with strict [`MAX_REIX_CODE_BYTES`] bomb protection.
    pub fn decompress_c(&self) -> Result<Option<String>, AgentError> {
        if self.decompiled_c_zlib.is_empty() {
            return Ok(None);
        }
        let decoder = ZlibDecoder::new(self.decompiled_c_zlib.as_slice());
        let mut limited = decoder.take((MAX_REIX_CODE_BYTES as u64) + 1);
        let mut out = Vec::new();
        let _n = limited
            .read_to_end(&mut out)
            .map_err(|err| rerr(format!("zlib inflate failed: {err}")))?;
        if out.len() > MAX_REIX_CODE_BYTES {
            return Err(rerr("decompiled_c exceeds MAX_REIX_CODE_BYTES"));
        }
        let text = String::from_utf8(out)
            .map_err(|err| rerr(format!("decompiled_c is not valid UTF-8: {err}")))?;
        Ok(Some(text))
    }
}

/// Indexed symbol stored in the `GNDX0004` symbol table.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IndexedSymbol {
    /// Target binary identifier.
    pub target_id: String,
    /// Symbol address offset.
    pub addr: u64,
    /// Size in bytes.
    pub size: u64,
    /// Symbol name.
    pub name: String,
    /// Semantic kind label (`"function"`, `"data"`, `"import"`, etc.).
    pub kind: String,
}

/// Data or code cross-reference stored in the `GNDX0004` xref table.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ReixXref {
    /// Target binary identifier.
    pub target_id: String,
    /// Source site address offset.
    pub from: u64,
    /// Destination address offset.
    pub to: u64,
    /// Reference kind (e.g., `"read"`, `"write"`, `"call"`, `"data"`).
    pub kind: String,
}

/// Parsed 64-byte `GNDX0004` (or legacy `REIX0003`) file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReixHeader {
    /// Format version (`4` for `GNDX0004`, `3` for legacy 64-byte `REIX0003`).
    pub version: u32,
    /// Bitflags (`REIX_FLAG_NO_DECOMPILE`).
    pub flags: u32,
    /// Total indexed functions.
    pub func_count: u64,
    /// Total indexed symbols.
    pub sym_count: u64,
    /// Total indexed cross-references.
    pub xref_count: u64,
    /// Byte offset of the sorted function directory.
    pub dir_offset: u64,
    /// Byte offset of the symbol table.
    pub sym_offset: u64,
    /// Byte offset of the xref table.
    pub xref_offset: u64,
}

impl ReixHeader {
    /// Return `true` when this index was built under `--no-decompile` (no `decompiled_c` stored).
    #[must_use]
    pub const fn is_no_decompile(self) -> bool {
        (self.flags & REIX_FLAG_NO_DECOMPILE) != 0
    }

    /// Return `true` when this header uses the legacy 64-byte Gondeli `REIX0003` format.
    #[must_use]
    pub const fn is_legacy(self) -> bool {
        self.version == REIX_LEGACY_VERSION
    }

    /// Encode this header to its canonical 64-byte little-endian representation.
    #[must_use]
    pub fn to_bytes(self) -> [u8; REIX_HEADER_LEN] {
        let mut buf = [0u8; REIX_HEADER_LEN];
        let magic = if self.version == REIX_LEGACY_VERSION {
            REIX_LEGACY_MAGIC
        } else {
            REIX_MAGIC
        };
        buf[0..8].copy_from_slice(magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.func_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.sym_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.xref_count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.dir_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.sym_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.xref_offset.to_le_bytes());
        buf
    }

    /// Decode and validate a 64-byte `GNDX0004` (or legacy Gondeli 64-byte `REIX0003`) header.
    ///
    /// External 160-byte `REIX0003` semantic index headers that do not match Gondeli's exact
    /// 64-byte header layout are rejected with a clear foreign-format error.
    pub fn from_bytes(buf: &[u8; REIX_HEADER_LEN], file_len: u64) -> Result<Self, AgentError> {
        let is_legacy = &buf[0..8] == REIX_LEGACY_MAGIC;
        if !is_legacy && &buf[0..8] != REIX_MAGIC {
            return Err(rerr("invalid GNDX0004 magic header"));
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let expected_version = if is_legacy {
            REIX_LEGACY_VERSION
        } else {
            REIX_VERSION
        };
        if version != expected_version {
            return if is_legacy {
                Err(rerr(FOREIGN_REIX_ERROR))
            } else {
                Err(rerr(format!(
                    "unsupported GNDX version {version} (expected {expected_version})"
                )))
            };
        }
        let flags = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if (flags & !REIX_FLAG_NO_DECOMPILE) != 0 {
            return if is_legacy {
                Err(rerr(FOREIGN_REIX_ERROR))
            } else {
                Err(rerr(format!("unsupported GNDX header flags {flags:#x}")))
            };
        }
        let rd64 = |o: usize| {
            u64::from_le_bytes([
                buf[o],
                buf[o + 1],
                buf[o + 2],
                buf[o + 3],
                buf[o + 4],
                buf[o + 5],
                buf[o + 6],
                buf[o + 7],
            ])
        };
        let func_count = rd64(16);
        let sym_count = rd64(24);
        let xref_count = rd64(32);
        let dir_offset = rd64(40);
        let sym_offset = rd64(48);
        let xref_offset = rd64(56);
        if func_count > MAX_REIX_FUNCS {
            return if is_legacy {
                Err(rerr(FOREIGN_REIX_ERROR))
            } else {
                Err(rerr(format!(
                    "func_count {func_count} exceeds {MAX_REIX_FUNCS}"
                )))
            };
        }
        let layout_err = |msg: &str| {
            if is_legacy {
                rerr(FOREIGN_REIX_ERROR)
            } else {
                rerr(msg)
            }
        };
        let min_footer_off = file_len
            .checked_sub(32)
            .ok_or_else(|| layout_err("GNDX file truncated before 32-byte BLAKE3 footer"))?;
        let dir_bytes = func_count
            .checked_mul(REIX_DIR_ENTRY_LEN as u64)
            .ok_or_else(|| layout_err("GNDX directory size overflow"))?;
        let dir_ok = if is_legacy && func_count == 0 {
            dir_offset == REIX_HEADER_LEN as u64
        } else if is_legacy {
            dir_offset >= (REIX_HEADER_LEN as u64) + 4
        } else {
            dir_offset >= REIX_HEADER_LEN as u64
        };
        let tables_ok = if is_legacy {
            sym_offset.checked_add(8).is_some_and(|e| e <= xref_offset)
                && xref_offset
                    .checked_add(8)
                    .is_some_and(|e| e <= min_footer_off)
        } else {
            sym_offset <= xref_offset && xref_offset <= min_footer_off
        };
        if !dir_ok || dir_offset.checked_add(dir_bytes) != Some(sym_offset) || !tables_ok {
            return Err(layout_err(
                "GNDX section offsets are inconsistent or out of bounds",
            ));
        }
        Ok(Self {
            version,
            flags,
            func_count,
            sym_count,
            xref_count,
            dir_offset,
            sym_offset,
            xref_offset,
        })
    }
}

/// Summary returned by [`ReixWriter::finish`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReixWriteReport {
    /// Final file length in bytes.
    pub file_len: u64,
    /// Functions streamed.
    pub func_count: u64,
    /// Symbols written.
    pub sym_count: u64,
    /// Cross-references written.
    pub xref_count: u64,
    /// Whether `decompiled_c` was omitted due to `--no-decompile`.
    pub no_decompile: bool,
    /// 32-byte BLAKE3 integrity digest written as the footer.
    pub blake3: [u8; 32],
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
struct DirEntry {
    entry: u64,
    func_id: u64,
    file_off: u64,
    rec_len: u32,
    name_hash: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl DirEntry {
    fn encode(self) -> [u8; REIX_DIR_ENTRY_LEN] {
        let mut b = [0u8; REIX_DIR_ENTRY_LEN];
        b[0..8].copy_from_slice(&self.entry.to_le_bytes());
        b[8..16].copy_from_slice(&self.func_id.to_le_bytes());
        b[16..24].copy_from_slice(&self.file_off.to_le_bytes());
        b[24..28].copy_from_slice(&self.rec_len.to_le_bytes());
        b[28..36].copy_from_slice(&self.name_hash.to_le_bytes());
        b
    }

    fn decode(b: &[u8; REIX_DIR_ENTRY_LEN]) -> Self {
        let r64 = |o: usize| {
            u64::from_le_bytes([
                b[o],
                b[o + 1],
                b[o + 2],
                b[o + 3],
                b[o + 4],
                b[o + 5],
                b[o + 6],
                b[o + 7],
            ])
        };
        let r32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        Self {
            entry: r64(0),
            func_id: r64(8),
            file_off: r64(16),
            rec_len: r32(24),
            name_hash: r64(28),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_rel_source_path(path: &str) -> Result<(), AgentError> {
    if path.is_empty()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.contains('\0')
        || path
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == "..")
    {
        return Err(rerr(format!(
            "source_c_path `{path}` must be a clean relative path"
        )));
    }
    Ok(())
}

/// Direct-to-disk streaming writer for `GNDX0004` semantic index files.
///
/// Only retains a compact 36-byte directory slot per function in RAM while streaming compressed
/// function records directly through a `BufWriter<File>`, enabling indexing of huge binaries
/// under strict RSS ceilings.
#[cfg(not(target_arch = "wasm32"))]
pub struct ReixWriter {
    dest_path: PathBuf,
    tmp_path: Option<PathBuf>,
    writer: BufWriter<File>,
    cursor: u64,
    no_decompile: bool,
    dir: Vec<DirEntry>,
    symbols: Vec<IndexedSymbol>,
    xrefs: Vec<ReixXref>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ReixWriter {
    fn drop(&mut self) {
        if let Some(p) = self.tmp_path.take() {
            let _rm = std::fs::remove_file(p);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ReixWriter {
    /// Create a new streaming `GNDX0004` writer targeting `path` (written atomically via a
    /// `create_new` sibling temp file and renamed only in [`Self::finish`]).
    pub fn create(path: impl AsRef<Path>, policy: AnalysisPolicy) -> Result<Self, AgentError> {
        let dest_path = path.as_ref().to_path_buf();
        let _validated = crate::sandbox::validate_no_symlink_path(&dest_path, false).map_err(
            |err| match err {
                crate::sandbox::NoSymlinkPathError::Symlink(p) => rerr(format!(
                    "refusing to write through symlink `{}`",
                    p.display()
                )),
                crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => rerr(format!(
                    "refusing `..` after missing component in `{}`",
                    p.display()
                )),
                crate::sandbox::NoSymlinkPathError::NotADirectory(p) => rerr(format!(
                    "non-directory ancestor `{}` in `{}`",
                    p.display(),
                    dest_path.display()
                )),
                crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
            },
        )?;
        match std::fs::symlink_metadata(&dest_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(rerr(format!(
                    "refusing to overwrite symlink `{}`",
                    dest_path.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(AgentError::Io(err)),
        }
        let parent = match dest_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let resolved_parent = crate::sandbox::ensure_dir_no_symlink(parent, "reix index")?;
        let stem = dest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("reix");
        let pid = std::process::id();
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut opened = None;
        for attempt in 0..4_096u32 {
            let s = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cand = resolved_parent.join(format!(".{stem}.reix-tmp-{pid}-{s}-{attempt}"));
            let mut oo = OpenOptions::new();
            oo.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                oo.mode(0o600);
            }
            match oo.open(&cand) {
                Ok(f) => {
                    opened = Some((f, cand));
                    break;
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(AgentError::Io(err)),
            }
        }
        let (file, tmp_path) = opened.ok_or_else(|| rerr("exhausted temp file names"))?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        writer.write_all(&[0u8; REIX_HEADER_LEN])?;
        Ok(Self {
            dest_path,
            tmp_path: Some(tmp_path),
            writer,
            cursor: REIX_HEADER_LEN as u64,
            no_decompile: policy.decompile == DecompilePolicy::Forbidden,
            dir: Vec::new(),
            symbols: Vec::new(),
            xrefs: Vec::new(),
        })
    }

    /// Stream a single function record directly to disk.
    ///
    /// When the writer's [`AnalysisPolicy`] forbids decompilation, `input.decompiled_c` is
    /// silently omitted (stored as an empty byte vector) and `REIX_FLAG_NO_DECOMPILE` is set.
    pub fn write_function(&mut self, input: ReixFuncInput) -> Result<(), AgentError> {
        if (self.dir.len() as u64) >= MAX_REIX_FUNCS {
            return Err(rerr("REIX function count exceeds limit"));
        }
        if let Some(ref src) = input.source_c_path {
            validate_rel_source_path(src)?;
        }
        let decompiled_c_zlib = if self.no_decompile {
            Vec::new()
        } else if let Some(ref code) = input.decompiled_c
            && !code.is_empty()
        {
            if code.len() > MAX_REIX_CODE_BYTES {
                return Err(rerr("decompiled_c exceeds MAX_REIX_CODE_BYTES"));
            }
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(code.as_bytes())?;
            enc.finish()?
        } else {
            Vec::new()
        };
        let name_hash = fnv1a_name_hash(&input.name);
        let rec = ReixFuncRecord {
            target_id: input.target_id,
            func_id: input.func_id,
            entry: input.entry,
            size: input.size,
            name: input.name,
            stack_locals: input.stack_locals,
            source_c_path: input.source_c_path,
            callees: input.callees,
            decompiled_c_zlib,
        };
        let encoded = postcard::to_allocvec(&rec)
            .map_err(|err| rerr(format!("encode function record: {err}")))?;
        if encoded.len() > MAX_REIX_RECORD_BYTES {
            return Err(rerr(
                "encoded function record exceeds MAX_REIX_RECORD_BYTES",
            ));
        }
        let rec_len = u32::try_from(encoded.len())
            .map_err(|_err| rerr("encoded function record exceeds u32"))?;
        let file_off = self.cursor;
        self.writer.write_all(&rec_len.to_le_bytes())?;
        self.writer.write_all(&encoded)?;
        self.cursor = self
            .cursor
            .checked_add(4 + encoded.len() as u64)
            .ok_or_else(|| rerr("REIX file offset overflow"))?;
        self.dir.push(DirEntry {
            entry: rec.entry,
            func_id: rec.func_id,
            file_off,
            rec_len,
            name_hash,
        });
        Ok(())
    }

    /// Queue an [`IndexedSymbol`] to be sorted and emitted in [`Self::finish`].
    pub fn push_symbol(&mut self, sym: IndexedSymbol) {
        self.symbols.push(sym);
    }

    /// Queue a [`ReixXref`] to be sorted and emitted in [`Self::finish`].
    pub fn push_xref(&mut self, xref: ReixXref) {
        self.xrefs.push(xref);
    }

    /// Sort directory/tables, write header + BLAKE3 footer, `sync_data()`, and atomically rename.
    pub fn finish(mut self) -> Result<ReixWriteReport, AgentError> {
        self.dir.sort_by_key(|d| (d.entry, d.func_id, d.file_off));
        let dir_offset = self.cursor;
        for d in &self.dir {
            self.writer.write_all(&d.encode())?;
            self.cursor += REIX_DIR_ENTRY_LEN as u64;
        }

        self.symbols
            .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.addr.cmp(&b.addr)));
        let sym_offset = self.cursor;
        let sym_bytes = postcard::to_allocvec(&self.symbols)
            .map_err(|err| rerr(format!("encode symbols: {err}")))?;
        if (sym_bytes.len() as u64) > MAX_REIX_TABLE_BYTES {
            return Err(rerr("symbol table exceeds MAX_REIX_TABLE_BYTES"));
        }
        self.writer
            .write_all(&(sym_bytes.len() as u64).to_le_bytes())?;
        self.writer.write_all(&sym_bytes)?;
        self.cursor += 8 + sym_bytes.len() as u64;

        self.xrefs.sort();
        let xref_offset = self.cursor;
        let xref_bytes = postcard::to_allocvec(&self.xrefs)
            .map_err(|err| rerr(format!("encode xrefs: {err}")))?;
        if (xref_bytes.len() as u64) > MAX_REIX_TABLE_BYTES {
            return Err(rerr("xref table exceeds MAX_REIX_TABLE_BYTES"));
        }
        self.writer
            .write_all(&(xref_bytes.len() as u64).to_le_bytes())?;
        self.writer.write_all(&xref_bytes)?;
        self.cursor += 8 + xref_bytes.len() as u64;

        let flags = if self.no_decompile {
            REIX_FLAG_NO_DECOMPILE
        } else {
            0
        };
        let header = ReixHeader {
            version: REIX_VERSION,
            flags,
            func_count: self.dir.len() as u64,
            sym_count: self.symbols.len() as u64,
            xref_count: self.xrefs.len() as u64,
            dir_offset,
            sym_offset,
            xref_offset,
        };
        self.writer.flush()?;
        let file = self.writer.get_mut();
        let _p = file.seek(SeekFrom::Start(0))?;
        file.write_all(&header.to_bytes())?;
        let _p = file.seek(SeekFrom::Start(0))?;

        let mut hasher = blake3::Hasher::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let _h = hasher.update(&buf[..n]);
        }
        let digest: [u8; 32] = *hasher.finalize().as_bytes();
        file.write_all(&digest)?;
        file.sync_data()?;
        let file_len = self.cursor + 32;

        let Some(tmp_path) = self.tmp_path.take() else {
            return Err(rerr("missing temporary path on finish"));
        };
        if let Err(err) = std::fs::rename(&tmp_path, &self.dest_path) {
            let _rm = std::fs::remove_file(&tmp_path);
            return Err(AgentError::Io(err));
        }
        if let Some(parent) = self
            .dest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            && let Ok(df) = File::open(parent)
            && let Err(err) = df.sync_all()
            && !matches!(err.kind(), ErrorKind::InvalidInput | ErrorKind::Unsupported)
        {
            return Err(AgentError::Io(err));
        }
        Ok(ReixWriteReport {
            file_len,
            func_count: header.func_count,
            sym_count: header.sym_count,
            xref_count: header.xref_count,
            no_decompile: self.no_decompile,
            blake3: digest,
        })
    }
}

/// Low-memory random-access reader for `GNDX0004` (and legacy 64-byte `REIX0003`) index files.
#[cfg(not(target_arch = "wasm32"))]
pub struct ReixReader {
    file: File,
    file_len: u64,
    header: ReixHeader,
    dir: Vec<DirEntry>,
    footer: [u8; 32],
}

#[cfg(not(target_arch = "wasm32"))]
impl ReixReader {
    /// Open `path`, validate its header and section bounds, and load the compact sorted directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AgentError> {
        let p = path.as_ref();
        let lmeta = std::fs::symlink_metadata(p)?;
        if lmeta.file_type().is_symlink() || !lmeta.is_file() {
            return Err(rerr(format!(
                "`{}` must be a regular non-symlink file",
                p.display()
            )));
        }
        let mut file = File::open(p)?;
        let file_len = file.metadata()?.len();
        if file_len < (REIX_HEADER_LEN as u64) + 32 {
            return Err(rerr("REIX file truncated before header/footer"));
        }
        let mut hdr_buf = [0u8; REIX_HEADER_LEN];
        file.read_exact(&mut hdr_buf)?;
        let header = ReixHeader::from_bytes(&hdr_buf, file_len)?;
        if header.is_legacy() {
            let mut len_buf = [0u8; 8];
            let _ps = file.seek(SeekFrom::Start(header.sym_offset))?;
            file.read_exact(&mut len_buf)?;
            let sym_len = u64::from_le_bytes(len_buf);
            if header
                .sym_offset
                .checked_add(8)
                .and_then(|o| o.checked_add(sym_len))
                != Some(header.xref_offset)
            {
                return Err(rerr(FOREIGN_REIX_ERROR));
            }
            let _px = file.seek(SeekFrom::Start(header.xref_offset))?;
            file.read_exact(&mut len_buf)?;
            let xref_len = u64::from_le_bytes(len_buf);
            if header
                .xref_offset
                .checked_add(8)
                .and_then(|o| o.checked_add(xref_len))
                != Some(file_len - 32)
            {
                return Err(rerr(FOREIGN_REIX_ERROR));
            }
        }

        let _p = file.seek(SeekFrom::Start(header.dir_offset))?;
        let count = usize::try_from(header.func_count)
            .map_err(|_err| rerr("REIX func_count exceeds usize"))?;
        let dir_bytes_len = count
            .checked_mul(REIX_DIR_ENTRY_LEN)
            .ok_or_else(|| rerr("REIX directory size overflow"))?;
        let mut raw_dir = vec![0u8; dir_bytes_len];
        file.read_exact(&mut raw_dir)?;
        let mut dir: Vec<DirEntry> = Vec::with_capacity(count);
        for chunk in raw_dir.as_chunks::<REIX_DIR_ENTRY_LEN>().0 {
            let entry = DirEntry::decode(chunk);
            if let Some(prev) = dir.last()
                && (entry.entry, entry.func_id) < (prev.entry, prev.func_id)
            {
                return Err(rerr("REIX directory is not sorted by (entry, func_id)"));
            }
            dir.push(entry);
        }

        let _p = file.seek(SeekFrom::Start(file_len - 32))?;
        let mut footer = [0u8; 32];
        file.read_exact(&mut footer)?;
        Ok(Self {
            file,
            file_len,
            header,
            dir,
            footer,
        })
    }

    /// Return the validated [`ReixHeader`].
    #[must_use]
    pub const fn header(&self) -> ReixHeader {
        self.header
    }

    /// Return the recorded 32-byte BLAKE3 integrity digest footer.
    #[must_use]
    pub const fn blake3(&self) -> [u8; 32] {
        self.footer
    }

    /// Stream-verify the entire file's BLAKE3 footer in `O(1)` RAM.
    pub fn verify(&mut self) -> Result<(), AgentError> {
        let _p = self.file.seek(SeekFrom::Start(0))?;
        let mut remaining = self.file_len - 32;
        let mut hasher = blake3::Hasher::new();
        let mut buf = vec![0u8; 64 * 1024];
        while remaining > 0 {
            let take = remaining.min(buf.len() as u64) as usize;
            self.file.read_exact(&mut buf[..take])?;
            let _h = hasher.update(&buf[..take]);
            remaining -= take as u64;
        }
        let actual: [u8; 32] = *hasher.finalize().as_bytes();
        if actual != self.footer {
            return Err(rerr("GNDX0004/REIX0003 BLAKE3 integrity footer mismatch"));
        }
        Ok(())
    }

    fn read_record_at(&mut self, slot: DirEntry) -> Result<ReixFuncRecord, AgentError> {
        let len = slot.rec_len as usize;
        if len > MAX_REIX_RECORD_BYTES {
            return Err(rerr("REIX record exceeds MAX_REIX_RECORD_BYTES"));
        }
        if slot.file_off < REIX_HEADER_LEN as u64 {
            return Err(rerr("REIX record offset overlaps file header"));
        }
        let end = slot
            .file_off
            .checked_add(4 + len as u64)
            .filter(|&e| e <= self.header.dir_offset)
            .ok_or_else(|| rerr("REIX record offset out of bounds"))?;
        let _checked = end;
        let _p = self.file.seek(SeekFrom::Start(slot.file_off))?;
        let mut len_buf = [0u8; 4];
        self.file.read_exact(&mut len_buf)?;
        let stored_len = u32::from_le_bytes(len_buf);
        if stored_len != slot.rec_len {
            return Err(rerr("REIX record length prefix mismatch"));
        }
        let mut payload = vec![0u8; len];
        self.file.read_exact(&mut payload)?;
        postcard::from_bytes(&payload).map_err(|err| rerr(format!("decode function record: {err}")))
    }

    /// Look up all function records with exact entry address `entry` in `O(log N)`.
    pub fn query_code_by_addr(&mut self, entry: u64) -> Result<Vec<ReixFuncRecord>, AgentError> {
        let idx = self.dir.partition_point(|d| d.entry < entry);
        let mut slots = Vec::new();
        for d in &self.dir[idx..] {
            if d.entry != entry {
                break;
            }
            slots.push(*d);
        }
        let mut out = Vec::with_capacity(slots.len());
        for s in slots {
            out.push(self.read_record_at(s)?);
        }
        Ok(out)
    }

    /// Look up all function records with exact entry address `entry` in `O(log N)`, enforcing
    /// `policy` by stripping `decompiled_c_zlib` whenever decompilation is forbidden.
    pub fn query_code_by_addr_with_policy(
        &mut self,
        entry: u64,
        policy: AnalysisPolicy,
    ) -> Result<Vec<ReixFuncRecord>, AgentError> {
        let mut recs = self.query_code_by_addr(entry)?;
        if !policy.allow_decompile() {
            for rec in &mut recs {
                rec.decompiled_c_zlib.clear();
            }
        }
        Ok(recs)
    }

    /// Look up all function records whose exact name equals `name` using the directory name hash.
    pub fn query_code_by_name(&mut self, name: &str) -> Result<Vec<ReixFuncRecord>, AgentError> {
        let target_hash = fnv1a_name_hash(name);
        let slots: Vec<DirEntry> = self
            .dir
            .iter()
            .copied()
            .filter(|d| d.name_hash == target_hash)
            .collect();
        let mut out = Vec::new();
        for s in slots {
            let rec = self.read_record_at(s)?;
            if rec.name == name {
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Look up all function records whose exact name equals `name`, enforcing `policy` by
    /// stripping `decompiled_c_zlib` whenever decompilation is forbidden.
    pub fn query_code_by_name_with_policy(
        &mut self,
        name: &str,
        policy: AnalysisPolicy,
    ) -> Result<Vec<ReixFuncRecord>, AgentError> {
        let mut recs = self.query_code_by_name(name)?;
        if !policy.allow_decompile() {
            for rec in &mut recs {
                rec.decompiled_c_zlib.clear();
            }
        }
        Ok(recs)
    }

    fn read_postcard_table<T: serde::de::DeserializeOwned>(
        &mut self,
        offset: u64,
        end_limit: u64,
        label: &str,
    ) -> Result<T, AgentError> {
        if offset.checked_add(8).is_none_or(|e| e > end_limit) {
            return Err(rerr(format!("REIX {label} table header out of bounds")));
        }
        let _p = self.file.seek(SeekFrom::Start(offset))?;
        let mut len_buf = [0u8; 8];
        self.file.read_exact(&mut len_buf)?;
        let len = u64::from_le_bytes(len_buf);
        if len > MAX_REIX_TABLE_BYTES
            || offset
                .checked_add(8)
                .and_then(|o| o.checked_add(len))
                .is_none_or(|e| e > end_limit)
        {
            return Err(rerr(format!("REIX {label} table length out of bounds")));
        }
        let len_u = usize::try_from(len).map_err(|_err| rerr("table size exceeds usize"))?;
        let mut raw = vec![0u8; len_u];
        self.file.read_exact(&mut raw)?;
        postcard::from_bytes(&raw).map_err(|err| rerr(format!("decode {label} table: {err}")))
    }

    /// Query symbols whose name starts with `prefix` (empty returns up to `limit` symbols).
    pub fn query_symbols(
        &mut self,
        prefix: &str,
        limit: usize,
    ) -> Result<Vec<IndexedSymbol>, AgentError> {
        let all: Vec<IndexedSymbol> =
            self.read_postcard_table(self.header.sym_offset, self.header.xref_offset, "symbol")?;
        let start = all.partition_point(|s| s.name.as_str() < prefix);
        let cap = limit.min(100_000);
        let mut out = Vec::new();
        for sym in all.into_iter().skip(start) {
            if !prefix.is_empty() && !sym.name.starts_with(prefix) {
                break;
            }
            out.push(sym);
            if out.len() >= cap {
                break;
            }
        }
        Ok(out)
    }

    /// Query cross-references targeting `to_addr`.
    pub fn query_xrefs_to(&mut self, to_addr: u64) -> Result<Vec<ReixXref>, AgentError> {
        let footer_off = self.file_len - 32;
        let all: Vec<ReixXref> =
            self.read_postcard_table(self.header.xref_offset, footer_off, "xref")?;
        Ok(all.into_iter().filter(|x| x.to == to_addr).collect())
    }

    /// Query cross-references originating at `from_addr`.
    pub fn query_xrefs_from(&mut self, from_addr: u64) -> Result<Vec<ReixXref>, AgentError> {
        let footer_off = self.file_len - 32;
        let all: Vec<ReixXref> =
            self.read_postcard_table(self.header.xref_offset, footer_off, "xref")?;
        Ok(all.into_iter().filter(|x| x.from == from_addr).collect())
    }
}
