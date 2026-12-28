//! Clean-room Tier-1 heap allocator symbol scanner and `--alloc-fn` override table.
//!
//! Identifies standard C/C++, alternate (`jemalloc`, `mimalloc`, `scudo`, `tcmalloc`, `musl`,
//! `glibc`), and kernel allocator entry points from symbol names, with deterministic
//! user-supplied `--alloc-fn` overrides taking precedence.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, FastSet, new_fast_set};
use serde::{Deserialize, Serialize};

/// Recognised allocator implementation family.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AllocFamily {
    /// GNU libc (`ptmalloc2`).
    Glibc,
    /// musl libc (`mallocng` / legacy `oldmalloc`).
    Musl,
    /// `jemalloc` (including Rust prefixed `_rjem_` / `je_`).
    Jemalloc,
    /// `mimalloc` (`mi_*`).
    Mimalloc,
    /// Scudo hardened allocator (`scudo_*` / `__scudo_*`).
    Scudo,
    /// TCMalloc (`tc_*` / `TCMallocInternal*`).
    Tcmalloc,
    /// Custom, kernel, or user-overridden allocator.
    #[default]
    Custom,
}

impl AllocFamily {
    /// Parse a case-insensitive family identifier (used by `--alloc-fn`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "glibc" | "ptmalloc" | "libc" => Some(Self::Glibc),
            "musl" | "mallocng" => Some(Self::Musl),
            "jemalloc" | "je" => Some(Self::Jemalloc),
            "mimalloc" | "mi" => Some(Self::Mimalloc),
            "scudo" => Some(Self::Scudo),
            "tcmalloc" | "tc" => Some(Self::Tcmalloc),
            "custom" | "kernel" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Semantic allocator primitive kind.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AllocKind {
    /// `malloc(size)`.
    Malloc,
    /// `calloc(nmemb, size)`.
    Calloc,
    /// `realloc(ptr, size)`.
    Realloc,
    /// `reallocarray(ptr, nmemb, size)` / `mi_reallocn` (overflow-checked 3-arg realloc).
    ReallocArray,
    /// Single-argument zero-initialized allocation (`mi_zalloc`, `kzalloc`, `vzalloc`, `__malloc0`).
    Zalloc,
    /// Single-argument page-aligned allocation (`valloc`).
    Valloc,
    /// Single-argument page-aligned, page-size-rounded allocation (`pvalloc`).
    Pvalloc,
    /// `free(ptr)`.
    Free,
    /// C++ `operator new` / `operator new[]`.
    New,
    /// C++ `operator delete` / `operator delete[]`.
    Delete,
    /// `posix_memalign(memptr, alignment, size)`.
    PosixMemalign,
    /// `aligned_alloc(alignment, size)` / `memalign`.
    AlignedAlloc,
    /// Kernel `kmalloc` / `kzalloc` / `kcalloc`.
    Kmalloc,
    /// Kernel `kfree` / `kvfree` / `vfree`.
    Kfree,
    /// Kernel `vmalloc` / `vzalloc` / `kvmalloc`.
    Vmalloc,
    /// User-defined or auxiliary allocator entrypoint.
    #[default]
    Custom,
}

impl AllocKind {
    /// Parse a case-insensitive allocator kind (used by `--alloc-fn`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "malloc" => Some(Self::Malloc),
            "calloc" => Some(Self::Calloc),
            "realloc" => Some(Self::Realloc),
            "reallocarray" | "realloc-array" => Some(Self::ReallocArray),
            "zalloc" | "kzalloc" | "vzalloc" => Some(Self::Zalloc),
            "valloc" => Some(Self::Valloc),
            "pvalloc" => Some(Self::Pvalloc),
            "free" => Some(Self::Free),
            "new" => Some(Self::New),
            "delete" => Some(Self::Delete),
            "posix_memalign" | "posix-memalign" => Some(Self::PosixMemalign),
            "aligned_alloc" | "aligned-alloc" | "memalign" => Some(Self::AlignedAlloc),
            "kmalloc" => Some(Self::Kmalloc),
            "kfree" => Some(Self::Kfree),
            "vmalloc" => Some(Self::Vmalloc),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Target selector for a single `--alloc-fn` override rule.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AllocOverrideTarget {
    /// Match by exact (normalized) symbol name.
    Symbol(String),
    /// Match (or synthesize) by virtual byte offset in the default address space.
    Addr(u64),
}

/// User-supplied allocator override entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AllocOverride {
    /// Symbol name or address targeted by the override.
    pub target: AllocOverrideTarget,
    /// Overridden semantic allocator kind.
    pub kind: AllocKind,
    /// Overridden allocator family.
    pub family: AllocFamily,
}

/// Deterministic `--alloc-fn` override table.
///
/// Supports CLI specifications of the form:
/// - `symbol=kind` (e.g. `my_alloc=malloc`)
/// - `symbol=kind:family` (e.g. `arena_free=free:custom`)
/// - `0x401200=kind` or `0x401200=kind:family`
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocOverrideTable {
    by_symbol: BTreeMap<String, (AllocFamily, AllocKind)>,
    by_addr: BTreeMap<u64, (AllocFamily, AllocKind)>,
}

impl AllocOverrideTable {
    /// Create an empty override table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the total number of registered symbol and address overrides.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_symbol.len() + self.by_addr.len()
    }

    /// Return `true` when no overrides are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_symbol.is_empty() && self.by_addr.is_empty()
    }

    /// Insert a symbol-name override (normalized via [`normalize_symbol_name`]).
    pub fn insert_symbol(&mut self, name: &str, family: AllocFamily, kind: AllocKind) {
        let norm = normalize_symbol_name(name).to_string();
        let _prev = self.by_symbol.insert(norm, (family, kind));
    }

    /// Insert an address override (for stripped binaries).
    pub fn insert_addr(&mut self, addr: u64, family: AllocFamily, kind: AllocKind) {
        let _prev = self.by_addr.insert(addr, (family, kind));
    }

    /// Insert an [`AllocOverride`] rule.
    pub fn insert(&mut self, entry: AllocOverride) {
        match entry.target {
            AllocOverrideTarget::Symbol(sym) => self.insert_symbol(&sym, entry.family, entry.kind),
            AllocOverrideTarget::Addr(addr) => self.insert_addr(addr, entry.family, entry.kind),
        }
    }

    /// Parse and insert one `--alloc-fn` specification string (`<target>=<kind>[:<family>]`).
    pub fn parse_and_insert(&mut self, spec: &str) -> Result<AllocOverride, String> {
        let entry = parse_alloc_fn_spec(spec)?;
        self.insert(entry.clone());
        Ok(entry)
    }

    /// Look up an override matching `addr` first, then normalized `name`.
    #[must_use]
    pub fn resolve(&self, name: &str, addr: u64) -> Option<(AllocFamily, AllocKind)> {
        if let Some(&hit) = self.by_addr.get(&addr) {
            return Some(hit);
        }
        let norm = normalize_symbol_name(name);
        self.by_symbol.get(norm).copied()
    }

    /// Iterate all address overrides in ascending address order.
    pub fn addr_overrides(&self) -> impl Iterator<Item = (u64, AllocFamily, AllocKind)> + '_ {
        self.by_addr.iter().map(|(&a, &(f, k))| (a, f, k))
    }

    /// Iterate all symbol overrides in lexicographical order.
    pub fn symbol_overrides(&self) -> impl Iterator<Item = (&str, AllocFamily, AllocKind)> + '_ {
        self.by_symbol.iter().map(|(s, &(f, k))| (s.as_str(), f, k))
    }
}

/// One detected allocator function returned by [`AllocScanner`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DetectedAlloc {
    /// Entry address of the allocator function.
    pub addr: Address,
    /// Original symbol name (or `override_<hex>` for address-only overrides).
    pub name: String,
    /// Detected or overridden allocator family.
    pub family: AllocFamily,
    /// Detected or overridden allocator kind.
    pub kind: AllocKind,
    /// `true` when supplied via [`AllocOverrideTable`], `false` when matched automatically.
    pub is_override: bool,
}

/// Tier-1 symbol scanner backed by an optional [`AllocOverrideTable`].
#[derive(Clone, Debug, Default)]
pub struct AllocScanner {
    overrides: AllocOverrideTable,
}

impl AllocScanner {
    /// Create a scanner with no overrides.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a scanner with the given `--alloc-fn` override table.
    #[must_use]
    pub const fn with_overrides(overrides: AllocOverrideTable) -> Self {
        Self { overrides }
    }

    /// Borrow the underlying override table.
    #[must_use]
    pub const fn overrides(&self) -> &AllocOverrideTable {
        &self.overrides
    }

    /// Mutably borrow the underlying override table.
    pub fn overrides_mut(&mut self) -> &mut AllocOverrideTable {
        &mut self.overrides
    }

    /// Scan `(name, addr)` symbols, returning deduplicated deterministic [`DetectedAlloc`] entries
    /// sorted by `(addr, name)`. Address-only overrides in `default_space` are emitted even when
    /// no matching symbol exists (e.g. stripped binaries).
    #[must_use]
    pub fn scan<'a, I>(&self, default_space: AddressSpaceId, symbols: I) -> Vec<DetectedAlloc>
    where
        I: IntoIterator<Item = (&'a str, Address)>,
    {
        let collected: Vec<(&'a str, Address)> = symbols.into_iter().collect();
        let has_musl = collected
            .iter()
            .any(|(name, _)| is_musl_marker(normalize_symbol_name(name)));

        let mut seen_addrs: FastSet<(AddressSpaceId, u64)> = new_fast_set();
        let mut out: Vec<DetectedAlloc> = Vec::new();

        for (name, addr) in collected {
            if let Some((family, kind)) = self.overrides.resolve(name, addr.offset) {
                seen_addrs.insert((addr.space, addr.offset));
                out.push(DetectedAlloc {
                    addr,
                    name: name.to_string(),
                    family,
                    kind,
                    is_override: true,
                });
                continue;
            }
            if let Some((mut family, kind)) = classify_symbol(name) {
                if has_musl && family == AllocFamily::Glibc {
                    family = AllocFamily::Musl;
                }
                seen_addrs.insert((addr.space, addr.offset));
                out.push(DetectedAlloc {
                    addr,
                    name: name.to_string(),
                    family,
                    kind,
                    is_override: false,
                });
            }
        }

        for (off, family, kind) in self.overrides.addr_overrides() {
            if !seen_addrs.contains(&(default_space, off)) {
                out.push(DetectedAlloc {
                    addr: Address::new(default_space, off),
                    name: format!("override_{off:#x}"),
                    family,
                    kind,
                    is_override: true,
                });
            }
        }

        out.sort();
        out.dedup();
        out
    }
}

/// Strip ELF symbol versions (`@GLIBC_...`, `@@GLIBC_...`), `.plt` suffixes, and leading
/// whitespace from `name`.
#[must_use]
pub fn normalize_symbol_name(name: &str) -> &str {
    let s = name.trim();
    let s = match s.find('@') {
        Some(idx) => &s[..idx],
        None => s,
    };
    let s = s.strip_suffix(".plt").unwrap_or(s);
    // Strip a single leading Mach-O/COFF underscore only when not a double-underscore C/C++ symbol.
    if s.starts_with('_')
        && !s.starts_with("__")
        && !s.starts_with("_Z")
        && !s.starts_with("_rjem_")
    {
        &s[1..]
    } else {
        s
    }
}

/// Parse one `--alloc-fn` specification string (`<symbol|0xaddr>=<kind>[:<family>]`).
pub fn parse_alloc_fn_spec(spec: &str) -> Result<AllocOverride, String> {
    let (lhs, rhs) = spec.split_once('=').ok_or_else(|| {
        format!("invalid --alloc-fn `{spec}`: expected <target>=<kind>[:<family>]")
    })?;
    let lhs = lhs.trim();
    if lhs.is_empty() {
        return Err(format!("invalid --alloc-fn `{spec}`: empty target"));
    }
    let (kind_str, fam_str) = match rhs.split_once(':') {
        Some((k, f)) => (k, Some(f)),
        None => (rhs, None),
    };
    let kind = AllocKind::parse(kind_str)
        .ok_or_else(|| format!("invalid --alloc-fn `{spec}`: unknown kind `{kind_str}`"))?;
    let family = match fam_str {
        Some(f) => AllocFamily::parse(f)
            .ok_or_else(|| format!("invalid --alloc-fn `{spec}`: unknown family `{f}`"))?,
        None => AllocFamily::Custom,
    };
    let target = if let Some(hex) = lhs.strip_prefix("0x").or_else(|| lhs.strip_prefix("0X")) {
        let addr = u64::from_str_radix(hex, 16)
            .map_err(|e| format!("invalid --alloc-fn address `{lhs}`: {e}"))?;
        AllocOverrideTarget::Addr(addr)
    } else {
        AllocOverrideTarget::Symbol(normalize_symbol_name(lhs).to_string())
    };
    Ok(AllocOverride {
        target,
        kind,
        family,
    })
}

/// Classify a single Tier-1 symbol name into `(AllocFamily, AllocKind)`.
#[must_use]
pub fn classify_symbol(raw_name: &str) -> Option<(AllocFamily, AllocKind)> {
    let s = normalize_symbol_name(raw_name);
    if let Some(rest) = s
        .strip_prefix("_rjem_je_")
        .or_else(|| s.strip_prefix("_rjem_"))
        .or_else(|| s.strip_prefix("je_"))
    {
        return match rest {
            "malloc" | "mallocx" => Some((AllocFamily::Jemalloc, AllocKind::Malloc)),
            "calloc" => Some((AllocFamily::Jemalloc, AllocKind::Calloc)),
            "realloc" | "rallocx" => Some((AllocFamily::Jemalloc, AllocKind::Realloc)),
            "free" | "dallocx" | "sdallocx" => Some((AllocFamily::Jemalloc, AllocKind::Free)),
            "posix_memalign" => Some((AllocFamily::Jemalloc, AllocKind::PosixMemalign)),
            "aligned_alloc" | "memalign" => Some((AllocFamily::Jemalloc, AllocKind::AlignedAlloc)),
            _ => None,
        };
    }
    if let Some(rest) = s.strip_prefix("mi_") {
        return match rest {
            "malloc" | "malloc_small" | "mallocx" => {
                Some((AllocFamily::Mimalloc, AllocKind::Malloc))
            }
            "zalloc" => Some((AllocFamily::Mimalloc, AllocKind::Zalloc)),
            "calloc" | "mallocn" => Some((AllocFamily::Mimalloc, AllocKind::Calloc)),
            "realloc" => Some((AllocFamily::Mimalloc, AllocKind::Realloc)),
            "reallocn" => Some((AllocFamily::Mimalloc, AllocKind::ReallocArray)),
            "free" | "free_size" | "free_aligned" => Some((AllocFamily::Mimalloc, AllocKind::Free)),
            "posix_memalign" => Some((AllocFamily::Mimalloc, AllocKind::PosixMemalign)),
            "aligned_alloc" | "malloc_aligned" => {
                Some((AllocFamily::Mimalloc, AllocKind::AlignedAlloc))
            }
            "new" | "new_nothrow" | "new_n" | "new_aligned" => {
                Some((AllocFamily::Mimalloc, AllocKind::New))
            }
            "delete" => Some((AllocFamily::Mimalloc, AllocKind::Delete)),
            _ => None,
        };
    }
    if let Some(rest) = s
        .strip_prefix("scudo_")
        .or_else(|| s.strip_prefix("__scudo_"))
    {
        return match rest {
            "malloc" => Some((AllocFamily::Scudo, AllocKind::Malloc)),
            "calloc" => Some((AllocFamily::Scudo, AllocKind::Calloc)),
            "realloc" => Some((AllocFamily::Scudo, AllocKind::Realloc)),
            "free" => Some((AllocFamily::Scudo, AllocKind::Free)),
            "delete" | "delete_sized" => Some((AllocFamily::Scudo, AllocKind::Delete)),
            "posix_memalign" => Some((AllocFamily::Scudo, AllocKind::PosixMemalign)),
            "aligned_alloc" | "memalign" => Some((AllocFamily::Scudo, AllocKind::AlignedAlloc)),
            "new" => Some((AllocFamily::Scudo, AllocKind::New)),
            _ => None,
        };
    }
    if let Some(rest) = s
        .strip_prefix("tc_")
        .or_else(|| s.strip_prefix("TCMallocInternal"))
    {
        return match rest {
            "malloc" | "Malloc" => Some((AllocFamily::Tcmalloc, AllocKind::Malloc)),
            "calloc" | "Calloc" => Some((AllocFamily::Tcmalloc, AllocKind::Calloc)),
            "realloc" | "Realloc" => Some((AllocFamily::Tcmalloc, AllocKind::Realloc)),
            "free" | "Free" | "FreeSized" | "cfree" => {
                Some((AllocFamily::Tcmalloc, AllocKind::Free))
            }
            "posix_memalign" | "PosixMemalign" => {
                Some((AllocFamily::Tcmalloc, AllocKind::PosixMemalign))
            }
            "aligned_alloc" | "memalign" | "AlignedAlloc" | "Memalign" => {
                Some((AllocFamily::Tcmalloc, AllocKind::AlignedAlloc))
            }
            "new" | "newarray" | "new_nothrow" | "New" | "NewArray" => {
                Some((AllocFamily::Tcmalloc, AllocKind::New))
            }
            "delete" | "deletearray" | "delete_sized" | "Delete" | "DeleteArray"
            | "DeleteSized" => Some((AllocFamily::Tcmalloc, AllocKind::Delete)),
            _ => None,
        };
    }
    // Itanium C++ ABI operator new / delete.
    if s.starts_with("_Znwm")
        || s.starts_with("_Znwj")
        || s.starts_with("_Znam")
        || s.starts_with("_Znaj")
    {
        return Some((AllocFamily::Glibc, AllocKind::New));
    }
    if s.starts_with("_ZdlPv") || s.starts_with("_ZdaPv") {
        return Some((AllocFamily::Glibc, AllocKind::Delete));
    }
    // musl-specific internal entrypoints.
    match s {
        "__libc_malloc_impl" => return Some((AllocFamily::Musl, AllocKind::Malloc)),
        "__malloc0" => return Some((AllocFamily::Musl, AllocKind::Zalloc)),
        "__libc_calloc" => return Some((AllocFamily::Glibc, AllocKind::Calloc)),
        "__libc_malloc" | "__glibc_malloc" => return Some((AllocFamily::Glibc, AllocKind::Malloc)),
        "__libc_realloc" => return Some((AllocFamily::Glibc, AllocKind::Realloc)),
        "__libc_free" => return Some((AllocFamily::Glibc, AllocKind::Free)),
        "__libc_memalign" => return Some((AllocFamily::Glibc, AllocKind::AlignedAlloc)),
        _ => {}
    }
    // Standard C library symbols (upgraded to `Musl` by `AllocScanner` when musl markers appear).
    match s {
        "malloc" => Some((AllocFamily::Glibc, AllocKind::Malloc)),
        "calloc" => Some((AllocFamily::Glibc, AllocKind::Calloc)),
        "realloc" => Some((AllocFamily::Glibc, AllocKind::Realloc)),
        "reallocarray" => Some((AllocFamily::Glibc, AllocKind::ReallocArray)),
        "free" | "cfree" => Some((AllocFamily::Glibc, AllocKind::Free)),
        "posix_memalign" => Some((AllocFamily::Glibc, AllocKind::PosixMemalign)),
        "aligned_alloc" | "memalign" => Some((AllocFamily::Glibc, AllocKind::AlignedAlloc)),
        "valloc" => Some((AllocFamily::Glibc, AllocKind::Valloc)),
        "pvalloc" => Some((AllocFamily::Glibc, AllocKind::Pvalloc)),
        // Linux kernel allocators.
        "kmalloc"
        | "__kmalloc"
        | "__kmalloc_node"
        | "__kmalloc_noprof"
        | "__kmalloc_node_noprof"
        | "devm_kmalloc" => Some((AllocFamily::Custom, AllocKind::Kmalloc)),
        "kzalloc" | "vzalloc" => Some((AllocFamily::Custom, AllocKind::Zalloc)),
        "kcalloc" => Some((AllocFamily::Custom, AllocKind::Calloc)),
        "krealloc" => Some((AllocFamily::Custom, AllocKind::Realloc)),
        "kfree" | "kvfree" | "kzfree" | "kfree_sensitive" | "devm_kfree" | "vfree" => {
            Some((AllocFamily::Custom, AllocKind::Kfree))
        }
        "vmalloc" | "kvmalloc" | "kvmalloc_node" | "__vmalloc" | "__vmalloc_node_range" => {
            Some((AllocFamily::Custom, AllocKind::Vmalloc))
        }
        _ => None,
    }
}

fn is_musl_marker(norm: &str) -> bool {
    matches!(
        norm,
        "__libc_malloc_impl"
            | "__malloc0"
            | "__malloc_donate"
            | "__malloc_context"
            | "__malloc_alloc_meta"
            | "__dls2"
            | "__dls3"
    )
}
