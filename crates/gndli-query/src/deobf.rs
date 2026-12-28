//! 7-stage deobfuscation helpers: API hash resolution, AST structuring score, and contiguous
//! stub block clustering.
//!
//! All hash algorithms operate on the exact UTF-8 API name byte slice (without a trailing NUL
//! terminator) and are 100% pure Rust, deterministic, and `wasm32-unknown-unknown`-clean.

use std::sync::OnceLock;

use gndli_core::{AddrRange, Address, AddressSpaceId, FastMap, new_fast_map};
use gndli_ir::{ExprId, MidFunc, PureExpr, Terminator};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;

pub use crate::deobf_dyn::{
    BranchIndSlice, EhFrameFde, InitArrayConfig, InitArrayEntryOutcome, InitArrayRunResult,
    MAX_EH_FRAME_FDES, MAX_PROBE_REGS, MAX_PROBE_SUBSET_SIZE, RegSubsetHit, RegSubsetProbeConfig,
    RegSubsetProbeReport, WxOepCandidate, WxOepConfig, WxOepReason, cluster_eh_frame_fdes,
    detect_wx_oep, parse_eh_frame_fdes, parse_init_array_pointers, probe_reg_subsets,
    run_init_array_overlay, slice_all_branchind, slice_backward_branchind,
};

/// Supported 32-bit API-name hash algorithms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ApiHashAlgo {
    /// Rotate-right-13 additive hash (`h = h.rotate_right(13).wrapping_add(b)`, seed `0`).
    Ror13,
    /// Daniel J. Bernstein DJB2 hash (`h = h.wrapping_mul(33).wrapping_add(b)`, seed `5381`).
    Djb2,
    /// 32-bit FNV-1a hash (offset basis `0x811c_9dc5`, prime `0x0100_0193`).
    Fnv1a32,
    /// 32-bit MurmurHash3 (`MurmurHash3_x86_32`, seed `0`).
    Murmur3_32,
}

impl ApiHashAlgo {
    /// All supported algorithms in canonical deterministic order.
    pub const ALL: [Self; 4] = [Self::Ror13, Self::Djb2, Self::Fnv1a32, Self::Murmur3_32];
}

pub use crate::deobf_table::COMMON_API_NAMES;

/// Compute the 32-bit `MurmurHash3_x86_32` digest of `bytes` with an explicit `seed`.
#[must_use]
pub const fn murmur3_32_with_seed(bytes: &[u8], seed: u32) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let len = bytes.len();
    let mut h = seed;
    let mut i = 0usize;
    while i + 4 <= len {
        let k = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
        i += 4;
    }
    let rem = len - i;
    let mut tail = 0u32;
    if rem == 3 {
        tail ^= (bytes[i + 2] as u32) << 16;
    }
    if rem >= 2 {
        tail ^= (bytes[i + 1] as u32) << 8;
    }
    if rem >= 1 {
        tail ^= bytes[i] as u32;
        tail = tail.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= tail;
    }
    h ^= len as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// String encoding applied before hashing an API or module name.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ApiHashEncoding {
    /// Raw UTF-8 bytes without a trailing NUL terminator (default).
    #[default]
    Utf8,
    /// Little-endian UTF-16 code units (commonly used for Windows module names).
    Utf16Le,
}

/// Optional configuration for [`hash_api_name_with`], [`resolve_api_hash_with`], and
/// [`scan_func_api_hashes_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApiHashConfig<'a> {
    /// Optional custom candidate API/module names checked alongside [`COMMON_API_NAMES`].
    pub wordlist: Option<&'a [&'a str]>,
    /// Whether to search the built-in [`COMMON_API_NAMES`] table (default `true`).
    pub include_builtin: bool,
    /// Optional custom initial seed overriding the algorithm's default seed.
    pub seed: Option<u32>,
    /// String encoding applied prior to hashing (default [`ApiHashEncoding::Utf8`]).
    pub encoding: ApiHashEncoding,
    /// Uppercase ASCII letters before encoding (e.g. Windows module-name hashing).
    pub uppercase: bool,
    /// Append a trailing NUL terminator (`0x00` for UTF-8, `0x0000` for UTF-16LE).
    pub include_nul: bool,
}

impl Default for ApiHashConfig<'_> {
    fn default() -> Self {
        Self {
            wordlist: None,
            include_builtin: true,
            seed: None,
            encoding: ApiHashEncoding::Utf8,
            uppercase: false,
            include_nul: false,
        }
    }
}

impl ApiHashConfig<'_> {
    const fn uses_default_hash_format(&self) -> bool {
        self.seed.is_none()
            && matches!(self.encoding, ApiHashEncoding::Utf8)
            && !self.uppercase
            && !self.include_nul
    }
}

const ROR13_SHIFT: u32 = 13;
const DJB2_DEFAULT_SEED: u32 = 5_381;
const DJB2_MULT: u32 = 33;
const FNV1A32_DEFAULT_SEED: u32 = 0x811c_9dc5;
const FNV1A32_PRIME: u32 = 0x0100_0193;

/// Hash raw `bytes` using `algo` with an optional custom initial `seed`.
#[must_use]
pub const fn hash_api_bytes_with_seed(algo: ApiHashAlgo, bytes: &[u8], seed: Option<u32>) -> u32 {
    match algo {
        ApiHashAlgo::Ror13 => {
            let mut h = match seed {
                Some(s) => s,
                None => 0,
            };
            let mut i = 0usize;
            while i < bytes.len() {
                h = h.rotate_right(ROR13_SHIFT).wrapping_add(bytes[i] as u32);
                i += 1;
            }
            h
        }
        ApiHashAlgo::Djb2 => {
            let mut h = match seed {
                Some(s) => s,
                None => DJB2_DEFAULT_SEED,
            };
            let mut i = 0usize;
            while i < bytes.len() {
                h = h.wrapping_mul(DJB2_MULT).wrapping_add(bytes[i] as u32);
                i += 1;
            }
            h
        }
        ApiHashAlgo::Fnv1a32 => {
            let mut h = match seed {
                Some(s) => s,
                None => FNV1A32_DEFAULT_SEED,
            };
            let mut i = 0usize;
            while i < bytes.len() {
                h ^= bytes[i] as u32;
                h = h.wrapping_mul(FNV1A32_PRIME);
                i += 1;
            }
            h
        }
        ApiHashAlgo::Murmur3_32 => {
            let s = match seed {
                Some(v) => v,
                None => 0,
            };
            murmur3_32_with_seed(bytes, s)
        }
    }
}

/// Hash raw `bytes` using `algo` (no trailing NUL terminator is appended).
#[must_use]
pub const fn hash_api_bytes(algo: ApiHashAlgo, bytes: &[u8]) -> u32 {
    hash_api_bytes_with_seed(algo, bytes, None)
}

/// Hash an API name string using `algo`.
#[must_use]
pub const fn hash_api_name(algo: ApiHashAlgo, name: &str) -> u32 {
    hash_api_bytes(algo, name.as_bytes())
}

/// Hash an API or module name string using `algo` and `config` (custom seed, encoding, case, NUL).
#[must_use]
pub fn hash_api_name_with(algo: ApiHashAlgo, name: &str, config: &ApiHashConfig<'_>) -> u32 {
    if matches!(config.encoding, ApiHashEncoding::Utf8) && !config.uppercase && !config.include_nul
    {
        return hash_api_bytes_with_seed(algo, name.as_bytes(), config.seed);
    }
    let mut buf: Vec<u8> = Vec::with_capacity(name.len().saturating_mul(2).saturating_add(2));
    encode_api_name(name, config, &mut buf);
    hash_api_bytes_with_seed(algo, &buf, config.seed)
}

fn encode_api_name(name: &str, config: &ApiHashConfig<'_>, out: &mut Vec<u8>) {
    out.clear();
    match config.encoding {
        ApiHashEncoding::Utf8 => {
            if config.uppercase {
                out.extend(name.bytes().map(|b| b.to_ascii_uppercase()));
            } else {
                out.extend_from_slice(name.as_bytes());
            }
            if config.include_nul {
                out.push(0);
            }
        }
        ApiHashEncoding::Utf16Le => {
            for ch in name.chars() {
                let mapped = if config.uppercase {
                    ch.to_ascii_uppercase()
                } else {
                    ch
                };
                let mut units = [0u16; 2];
                for unit in mapped.encode_utf16(&mut units) {
                    out.extend_from_slice(&unit.to_le_bytes());
                }
            }
            if config.include_nul {
                out.extend_from_slice(&[0, 0]);
            }
        }
    }
}

fn build_table(algo: ApiHashAlgo) -> FastMap<u32, Vec<&'static str>> {
    let mut map: FastMap<u32, Vec<&'static str>> = new_fast_map();
    for &name in COMMON_API_NAMES {
        let bucket = map.entry(hash_api_name(algo, name)).or_default();
        if !bucket.contains(&name) {
            bucket.push(name);
        }
    }
    for bucket in map.values_mut() {
        bucket.sort_unstable();
    }
    map
}

fn build_custom_table(algo: ApiHashAlgo, config: &ApiHashConfig<'_>) -> FastMap<u32, Vec<String>> {
    let mut map: FastMap<u32, Vec<String>> = new_fast_map();
    let mut scratch: Vec<u8> = Vec::new();
    let mut insert_name = |name: &str| {
        let digest = if matches!(config.encoding, ApiHashEncoding::Utf8)
            && !config.uppercase
            && !config.include_nul
        {
            hash_api_bytes_with_seed(algo, name.as_bytes(), config.seed)
        } else {
            encode_api_name(name, config, &mut scratch);
            hash_api_bytes_with_seed(algo, &scratch, config.seed)
        };
        let bucket = map.entry(digest).or_default();
        if !bucket.iter().any(|existing| existing == name) {
            bucket.push(name.to_string());
        }
    };
    if config.include_builtin {
        for &name in COMMON_API_NAMES {
            insert_name(name);
        }
    }
    if let Some(words) = config.wordlist {
        for &name in words {
            insert_name(name);
        }
    }
    for bucket in map.values_mut() {
        bucket.sort_unstable();
    }
    map
}

fn hash_tables() -> &'static [FastMap<u32, Vec<&'static str>>; 4] {
    static TABLES: OnceLock<[FastMap<u32, Vec<&'static str>>; 4]> = OnceLock::new();
    TABLES.get_or_init(|| ApiHashAlgo::ALL.map(build_table))
}

/// Resolve a 32-bit API `hash` under `algo` against [`COMMON_API_NAMES`].
///
/// Returns a sorted list of matching API names (empty when no entry matches).
#[must_use]
pub fn resolve_api_hash(algo: ApiHashAlgo, hash: u32) -> Vec<&'static str> {
    hash_tables()[algo as usize]
        .get(&hash)
        .cloned()
        .unwrap_or_default()
}

/// Resolve a 32-bit API `hash` under `algo` using `config` (optional custom wordlist, seed,
/// UTF-16LE encoding, ASCII uppercasing, and trailing NUL).
#[must_use]
pub fn resolve_api_hash_with(
    algo: ApiHashAlgo,
    hash: u32,
    config: &ApiHashConfig<'_>,
) -> Vec<String> {
    let mut matches: Vec<String> = Vec::new();
    if config.uses_default_hash_format() {
        if config.include_builtin {
            matches.extend(resolve_api_hash(algo, hash).into_iter().map(str::to_string));
        }
        if let Some(words) = config.wordlist {
            for &name in words {
                if hash_api_name(algo, name) == hash {
                    matches.push(name.to_string());
                }
            }
        }
    } else {
        let mut scratch: Vec<u8> = Vec::new();
        let mut check_name = |name: &str| {
            encode_api_name(name, config, &mut scratch);
            if hash_api_bytes_with_seed(algo, &scratch, config.seed) == hash {
                matches.push(name.to_string());
            }
        };
        if config.include_builtin {
            for &name in COMMON_API_NAMES {
                check_name(name);
            }
        }
        if let Some(words) = config.wordlist {
            for &name in words {
                check_name(name);
            }
        }
    }
    matches.sort_unstable();
    matches.dedup();
    matches
}

/// Candidate API-hash constant discovered inside a [`MidFunc`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ApiHashHit {
    /// Expression containing the matching constant.
    pub expr: ExprId,
    /// Matched 32-bit hash constant.
    pub hash: u32,
    /// Hash algorithm under which the constant matched.
    pub algo: ApiHashAlgo,
    /// Sorted candidate API names from [`COMMON_API_NAMES`].
    pub candidates: Vec<String>,
    /// Earliest guest address referencing `expr`, if linked to a block effect or terminator.
    pub site: Option<Address>,
}

/// Scan every 32-bit (or zero/sign-extended 64-bit) constant inside `mid` against all four
/// [`ApiHashAlgo`] lookup tables, returning deterministically ordered [`ApiHashHit`]s.
#[must_use]
pub fn scan_func_api_hashes(mid: &MidFunc) -> Vec<ApiHashHit> {
    scan_func_api_hashes_with(mid, &ApiHashConfig::default())
}

/// Variant of [`scan_func_api_hashes`] accepting an explicit [`ApiHashConfig`].
#[must_use]
pub fn scan_func_api_hashes_with(mid: &MidFunc, config: &ApiHashConfig<'_>) -> Vec<ApiHashHit> {
    let mut expr_sites: FastMap<ExprId, Address> = new_fast_map();
    for block in mid.blocks.values() {
        let bb_start = block.origin_range.start_addr();
        for &eid in &block.effects {
            let site = mid
                .origin_addrs
                .get(eid.index())
                .copied()
                .flatten()
                .unwrap_or(bb_start);
            if let Some(eff) = mid.effects.get(eid.index()) {
                eff.for_each_expr(|root| record_expr_site(mid, root, site, &mut expr_sites));
            }
        }
        block
            .term
            .for_each_expr(|root| record_expr_site(mid, root, bb_start, &mut expr_sites));
    }

    let custom_tables: Option<[FastMap<u32, Vec<String>>; 4]> =
        if config.uses_default_hash_format() && config.include_builtin && config.wordlist.is_none()
        {
            None
        } else {
            Some(ApiHashAlgo::ALL.map(|algo| build_custom_table(algo, config)))
        };

    let mut hits = Vec::new();
    for (idx, expr) in mid.exprs.iter().enumerate() {
        let PureExpr::Const { bits, value } = expr else {
            continue;
        };
        let Some(candidate) = extract_u32_hash(*bits, *value) else {
            continue;
        };
        if candidate == 0 || candidate == u32::MAX {
            continue;
        }
        let eid = ExprId(idx as u32);
        let site = expr_sites.get(&eid).copied();
        for algo in ApiHashAlgo::ALL {
            let candidates: Vec<String> = match &custom_tables {
                None => resolve_api_hash(algo, candidate)
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                Some(tables) => tables[algo as usize]
                    .get(&candidate)
                    .cloned()
                    .unwrap_or_default(),
            };
            if !candidates.is_empty() {
                hits.push(ApiHashHit {
                    expr: eid,
                    hash: candidate,
                    algo,
                    candidates,
                    site,
                });
            }
        }
    }

    hits.sort_by(|a, b| {
        a.site
            .cmp(&b.site)
            .then_with(|| a.expr.cmp(&b.expr))
            .then_with(|| a.algo.cmp(&b.algo))
            .then_with(|| a.hash.cmp(&b.hash))
    });
    hits
}

const fn extract_u32_hash(bits: u16, value: u128) -> Option<u32> {
    let fits = bits == 32
        || (bits >= 32 && value <= u32::MAX as u128)
        || (bits == 64 && (value >> 32) == u32::MAX as u128);
    if fits { Some(value as u32) } else { None }
}

fn record_expr_site(
    mid: &MidFunc,
    root: ExprId,
    site: Address,
    sites: &mut FastMap<ExprId, Address>,
) {
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        let update = sites.get(&id).is_none_or(|&prev| site < prev);
        if !update {
            continue;
        }
        let _prev = sites.insert(id, site);
        if let Some(expr) = mid.exprs.get(id.index()) {
            expr.for_each_child(|c| stack.push(c));
        }
    }
}

/// Compute the normalized AST structuring quality score:
/// `(loops + switches + ifs) as f64 / (1 + gotos + unresolved_indirect) as f64`.
#[must_use]
pub fn structuring_score(
    loops: usize,
    switches: usize,
    ifs: usize,
    gotos: usize,
    unresolved_indirect: usize,
) -> f64 {
    let num = (loops as u128) + (switches as u128) + (ifs as u128);
    let den = 1u128 + (gotos as u128) + (unresolved_indirect as u128);
    num as f64 / den as f64
}

/// Candidate non-returning or indirect-tail-jumping basic block fed to [`cluster_contiguous_stubs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StubBlock {
    /// Guest address range of the block.
    pub range: AddrRange,
    /// `true` when the block terminates in a trap or non-returning exit.
    pub is_non_returning: bool,
    /// `true` when the block terminates in an unresolved indirect tail branch.
    pub is_indirect_tail: bool,
}

/// Contiguous cluster of stub blocks forming a candidate super-CFG / obfuscated function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperCfgCluster {
    /// Deterministic sequential cluster identifier (`0, 1, ...`).
    pub id: u32,
    /// Enclosing half-open range covering all cluster members.
    pub range: AddrRange,
    /// Sorted member block ranges.
    pub members: Vec<AddrRange>,
    /// Number of stub blocks in this cluster.
    pub stub_count: usize,
    /// Sum of individual member block lengths (saturating).
    pub total_bytes: u64,
}

/// Extract candidate [`StubBlock`] descriptors (`Indirect` / `Trap`) from a [`MidFunc`].
#[must_use]
pub fn stub_blocks_from_mid(mid: &MidFunc) -> Vec<StubBlock> {
    let mut out = Vec::new();
    for block in mid.blocks.values() {
        let (is_non_returning, is_indirect_tail) = match block.term {
            Terminator::Trap(_) => (true, false),
            Terminator::Indirect(_) => (false, true),
            _ => continue,
        };
        out.push(StubBlock {
            range: block.origin_range,
            is_non_returning,
            is_indirect_tail,
        });
    }
    out
}

/// Group non-returning or indirect-tail-jumping [`StubBlock`]s inside contiguous executable
/// ranges (separated by at most `max_gap_bytes`) into candidate [`SuperCfgCluster`]s containing
/// at least `min_cluster_size.max(1)` blocks.
#[must_use]
pub fn cluster_contiguous_stubs(
    blocks: &[StubBlock],
    max_gap_bytes: u64,
    min_cluster_size: usize,
) -> Vec<SuperCfgCluster> {
    let min_size = min_cluster_size.max(1);
    let mut filtered: Vec<AddrRange> = blocks
        .iter()
        .filter(|b| (b.is_non_returning || b.is_indirect_tail) && b.range.start <= b.range.end)
        .map(|b| b.range)
        .collect();
    filtered.sort_by(|a, b| {
        a.space
            .cmp(&b.space)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut clusters = Vec::new();
    let mut cur: Vec<AddrRange> = Vec::new();
    let (mut cur_start, mut cur_end, mut cur_bytes) = (0u64, 0u64, 0u64);
    for range in filtered {
        let len = range.end.saturating_sub(range.start);
        let extends = cur.last().is_some_and(|p| {
            p.space == range.space && range.start <= cur_end.saturating_add(max_gap_bytes)
        });
        if extends {
            cur_end = cur_end.max(range.end);
            cur_bytes = cur_bytes.saturating_add(len);
        } else {
            flush_cluster(
                &mut clusters,
                &mut cur,
                min_size,
                cur_start,
                cur_end,
                cur_bytes,
            );
            (cur_start, cur_end, cur_bytes) = (range.start, range.end, len);
        }
        cur.push(range);
    }
    flush_cluster(
        &mut clusters,
        &mut cur,
        min_size,
        cur_start,
        cur_end,
        cur_bytes,
    );
    clusters
}

fn flush_cluster(
    clusters: &mut Vec<SuperCfgCluster>,
    members: &mut Vec<AddrRange>,
    min_size: usize,
    start: u64,
    end: u64,
    total_bytes: u64,
) {
    if members.len() >= min_size
        && let Some(first) = members.first()
    {
        clusters.push(SuperCfgCluster {
            id: clusters.len() as u32,
            range: AddrRange {
                space: first.space,
                start,
                end,
            },
            stub_count: members.len(),
            members: std::mem::take(members),
            total_bytes,
        });
    } else {
        members.clear();
    }
}

/// Convenience helper extracting stub blocks from `mid` and clustering them.
#[must_use]
pub fn cluster_mid_stubs(
    mid: &MidFunc,
    max_gap_bytes: u64,
    min_cluster_size: usize,
) -> Vec<SuperCfgCluster> {
    cluster_contiguous_stubs(&stub_blocks_from_mid(mid), max_gap_bytes, min_cluster_size)
}

/// Extracted section metadata and borrowed bytes from a raw ELF image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfSectionSlice<'a> {
    /// Section virtual address (`sh_addr`).
    pub vaddr: u64,
    /// Borrowed section file bytes.
    pub bytes: &'a [u8],
}

/// Extracted `.init_array` and `.eh_frame` sections from a raw ELF32/ELF64 slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElfDeobfSections<'a> {
    /// Pointer width in bytes (`4` for ELF32, `8` for ELF64).
    pub ptr_bytes: u8,
    /// `true` when the ELF specifies big-endian (`ELFDATA2MSB`).
    pub big_endian: bool,
    /// `.init_array` section, when present and backed by file bytes.
    pub init_array: Option<ElfSectionSlice<'a>>,
    /// `.eh_frame` section, when present and backed by file bytes.
    pub eh_frame: Option<ElfSectionSlice<'a>>,
}

const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const ELF_EI_CLASS: usize = 4;
const ELF_EI_DATA: usize = 5;
const ELF_CLASS_32: u8 = 1;
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LE: u8 = 1;
const ELF_DATA_BE: u8 = 2;
const ELF32_EHDR_SIZE: usize = 52;
const ELF64_EHDR_SIZE: usize = 64;
const ELF32_SHDR_SIZE: usize = 40;
const ELF64_SHDR_SIZE: usize = 64;
const ELF32_E_SHOFF: usize = 32;
const ELF32_E_SHENTSIZE: usize = 46;
const ELF32_E_SHNUM: usize = 48;
const ELF32_E_SHSTRNDX: usize = 50;
const ELF64_E_SHOFF: usize = 40;
const ELF64_E_SHENTSIZE: usize = 58;
const ELF64_E_SHNUM: usize = 60;
const ELF64_E_SHSTRNDX: usize = 62;
const ELF_SH_TYPE_OFF: usize = 4;
const ELF32_SH_ADDR_OFF: usize = 12;
const ELF32_SH_OFFSET_OFF: usize = 16;
const ELF32_SH_SIZE_OFF: usize = 20;
const ELF64_SH_ADDR_OFF: usize = 16;
const ELF64_SH_OFFSET_OFF: usize = 24;
const ELF64_SH_SIZE_OFF: usize = 32;
const SHT_NOBITS: u32 = 8;
const MAX_ELF_SECTIONS: usize = 65_536;
const PTR_BYTES_32: u8 = 4;
const PTR_BYTES_64: u8 = 8;

struct ElfShdrTableMeta {
    shoff: usize,
    shentsize: usize,
    shnum: usize,
    shstrndx: usize,
    min_shdr: usize,
}

struct RawElfShdr {
    name_off: u32,
    sh_type: u32,
    vaddr: u64,
    offset: u64,
    size: u64,
}

/// Parse a raw ELF32/ELF64 image slice and extract `.init_array` and `.eh_frame` section bytes
/// directly from the section header table (independent of `PT_LOAD` segment names).
pub fn extract_elf_deobf_sections(image: &[u8]) -> Result<ElfDeobfSections<'_>, QueryError> {
    if image.len() < ELF32_EHDR_SIZE || image[..ELF_MAGIC.len()] != ELF_MAGIC {
        return Err(QueryError::CodecError("not a valid ELF image".to_string()));
    }
    let is_64 = match image[ELF_EI_CLASS] {
        ELF_CLASS_32 => false,
        ELF_CLASS_64 => true,
        other => {
            return Err(QueryError::CodecError(format!(
                "unsupported ELF class {other}"
            )));
        }
    };
    let big_endian = match image[ELF_EI_DATA] {
        ELF_DATA_LE => false,
        ELF_DATA_BE => true,
        other => {
            return Err(QueryError::CodecError(format!(
                "unsupported ELF endianness {other}"
            )));
        }
    };
    let ptr_bytes = if is_64 { PTR_BYTES_64 } else { PTR_BYTES_32 };
    let meta = if is_64 {
        if image.len() < ELF64_EHDR_SIZE {
            return Err(QueryError::CodecError("truncated ELF64 header".to_string()));
        }
        let shoff = usize::try_from(read_u64_end(image, ELF64_E_SHOFF, big_endian))
            .map_err(|_err| QueryError::CodecError("ELF64 shoff overflow".to_string()))?;
        ElfShdrTableMeta {
            shoff,
            shentsize: usize::from(read_u16_end(image, ELF64_E_SHENTSIZE, big_endian)),
            shnum: usize::from(read_u16_end(image, ELF64_E_SHNUM, big_endian)),
            shstrndx: usize::from(read_u16_end(image, ELF64_E_SHSTRNDX, big_endian)),
            min_shdr: ELF64_SHDR_SIZE,
        }
    } else {
        let shoff = usize::try_from(read_u32_end(image, ELF32_E_SHOFF, big_endian))
            .map_err(|_err| QueryError::CodecError("ELF32 shoff overflow".to_string()))?;
        ElfShdrTableMeta {
            shoff,
            shentsize: usize::from(read_u16_end(image, ELF32_E_SHENTSIZE, big_endian)),
            shnum: usize::from(read_u16_end(image, ELF32_E_SHNUM, big_endian)),
            shstrndx: usize::from(read_u16_end(image, ELF32_E_SHSTRNDX, big_endian)),
            min_shdr: ELF32_SHDR_SIZE,
        }
    };
    let mut out = ElfDeobfSections {
        ptr_bytes,
        big_endian,
        init_array: None,
        eh_frame: None,
    };
    if meta.shoff == 0 || meta.shnum == 0 || meta.shstrndx == 0 {
        return Ok(out);
    }
    if meta.shentsize < meta.min_shdr
        || meta.shnum > MAX_ELF_SECTIONS
        || meta.shstrndx >= meta.shnum
    {
        return Err(QueryError::CodecError(
            "invalid ELF section header table metadata".to_string(),
        ));
    }
    let _table_end = meta
        .shnum
        .checked_mul(meta.shentsize)
        .and_then(|n| meta.shoff.checked_add(n))
        .filter(|&e| e <= image.len())
        .ok_or_else(|| QueryError::CodecError("truncated ELF section header table".to_string()))?;
    let read_shdr = |idx: usize| -> RawElfShdr {
        let base = meta.shoff + idx * meta.shentsize;
        let name_off = read_u32_end(image, base, big_endian);
        let sh_type = read_u32_end(image, base + ELF_SH_TYPE_OFF, big_endian);
        let (vaddr, offset, size) = if is_64 {
            (
                read_u64_end(image, base + ELF64_SH_ADDR_OFF, big_endian),
                read_u64_end(image, base + ELF64_SH_OFFSET_OFF, big_endian),
                read_u64_end(image, base + ELF64_SH_SIZE_OFF, big_endian),
            )
        } else {
            (
                u64::from(read_u32_end(image, base + ELF32_SH_ADDR_OFF, big_endian)),
                u64::from(read_u32_end(image, base + ELF32_SH_OFFSET_OFF, big_endian)),
                u64::from(read_u32_end(image, base + ELF32_SH_SIZE_OFF, big_endian)),
            )
        };
        RawElfShdr {
            name_off,
            sh_type,
            vaddr,
            offset,
            size,
        }
    };
    let slice_shdr = |sec: &RawElfShdr| -> Result<&[u8], QueryError> {
        if sec.sh_type == SHT_NOBITS {
            return Ok(&[]);
        }
        let start = usize::try_from(sec.offset)
            .map_err(|_err| QueryError::CodecError("ELF section offset overflow".to_string()))?;
        let len = usize::try_from(sec.size)
            .map_err(|_err| QueryError::CodecError("ELF section size overflow".to_string()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| QueryError::CodecError("ELF section end overflow".to_string()))?;
        image
            .get(start..end)
            .ok_or_else(|| QueryError::CodecError("truncated ELF section bytes".to_string()))
    };
    let shstrtab = slice_shdr(&read_shdr(meta.shstrndx))?;
    for idx in 0..meta.shnum {
        let sec = read_shdr(idx);
        if sec.sh_type == SHT_NOBITS || (sec.name_off as usize) >= shstrtab.len() {
            continue;
        }
        let tail = &shstrtab[sec.name_off as usize..];
        let name = tail
            .iter()
            .position(|&b| b == 0)
            .map_or(tail, |nul| &tail[..nul]);
        if name == b".init_array" && out.init_array.is_none() {
            out.init_array = Some(ElfSectionSlice {
                vaddr: sec.vaddr,
                bytes: slice_shdr(&sec)?,
            });
        } else if name == b".eh_frame" && out.eh_frame.is_none() {
            out.eh_frame = Some(ElfSectionSlice {
                vaddr: sec.vaddr,
                bytes: slice_shdr(&sec)?,
            });
        }
    }
    Ok(out)
}

/// Parse non-sentinel constructor pointers from a raw `.init_array` byte slice (skipping `0` and
/// `u32::MAX`/`u64::MAX` sentinels per the ELF ABI).
#[must_use]
pub fn parse_init_array_slice(
    data: &[u8],
    space: AddressSpaceId,
    ptr_bytes: u8,
    big_endian: bool,
    max_entries: usize,
) -> Vec<Address> {
    let step = usize::from(ptr_bytes);
    if step != usize::from(PTR_BYTES_32) && step != usize::from(PTR_BYTES_64) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for chunk in data.chunks_exact(step) {
        if out.len() >= max_entries {
            break;
        }
        if let Some(raw) = decode_init_array_ptr(chunk, big_endian) {
            out.push(Address::new(space, raw));
        }
    }
    out
}

pub(crate) fn decode_init_array_ptr(slice: &[u8], big_endian: bool) -> Option<u64> {
    if slice.len() == usize::from(PTR_BYTES_32) {
        let v = read_u32_end(slice, 0, big_endian);
        (v != 0 && v != u32::MAX).then_some(u64::from(v))
    } else if slice.len() == usize::from(PTR_BYTES_64) {
        let v = read_u64_end(slice, 0, big_endian);
        (v != 0 && v != u64::MAX).then_some(v)
    } else {
        None
    }
}

fn read_u16_end(data: &[u8], off: usize, big_endian: bool) -> u16 {
    let a = [data[off], data[off + 1]];
    if big_endian {
        u16::from_be_bytes(a)
    } else {
        u16::from_le_bytes(a)
    }
}

pub(crate) fn read_u32_end(data: &[u8], off: usize, big_endian: bool) -> u32 {
    let a = [data[off], data[off + 1], data[off + 2], data[off + 3]];
    if big_endian {
        u32::from_be_bytes(a)
    } else {
        u32::from_le_bytes(a)
    }
}

pub(crate) fn read_u64_end(data: &[u8], off: usize, big_endian: bool) -> u64 {
    let a = [
        data[off],
        data[off + 1],
        data[off + 2],
        data[off + 3],
        data[off + 4],
        data[off + 5],
        data[off + 6],
        data[off + 7],
    ];
    if big_endian {
        u64::from_be_bytes(a)
    } else {
        u64::from_le_bytes(a)
    }
}
