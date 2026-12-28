// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe `#![forbid(unsafe_code)]` ISA cache and permission/mode helpers for `gndli-ffi`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::{Arc, Mutex};

use gndli_agent::gndli_emu::PagePerm;
use gndli_agent::gndli_sleigh::{CompiledIsa, DisasmMode};
#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::gndli_sleigh::{Disassembler, LanguageRegistry, SleighError};
#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::session::{bundled_has_language, bundled_resolve_language_id, load_bundled_isa};
#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::{AgentError, SandboxMode};

use crate::error::FfiError;
#[cfg(not(target_arch = "wasm32"))]
use crate::sandbox::global_sandbox_mode;

/// Permission bit: guest reads permitted.
const PERM_R: u32 = 1 << 0;
/// Permission bit: guest writes permitted.
const PERM_W: u32 = 1 << 1;
/// Permission bit: guest instruction fetches permitted.
const PERM_X: u32 = 1 << 2;
/// Permission bit: leave newly mapped pages uninitialized (for MSan checks).
const PERM_UNINIT: u32 = 1 << 3;
/// Mask of all recognized permission bits.
const PERM_ALL: u32 = PERM_R | PERM_W | PERM_X | PERM_UNINIT;

/// Log2 of the `SoftMmu` 4 KiB page size.
const FFI_PAGE_SHIFT: u32 = 12;

/// Valid bitmask for C ABI `GNDLI_DISASM_MODE_*` flags (`bits 0..=6`).
pub(crate) const VALID_DISASM_MODE_MASK: u32 = DisasmMode::ARM.bits()
    | DisasmMode::THUMB.bits()
    | DisasmMode::MODE16.bits()
    | DisasmMode::MODE32.bits()
    | DisasmMode::MODE64.bits()
    | DisasmMode::LITTLE_ENDIAN.bits()
    | DisasmMode::BIG_ENDIAN.bits();

/// Validate and decode a raw C ABI `uint32_t` mode bitmask into [`DisasmMode`].
pub(crate) fn parse_disasm_mode(bits: u32) -> Result<DisasmMode, FfiError> {
    if (bits & !VALID_DISASM_MODE_MASK) != 0 {
        return Err(FfiError::invalid_arg(format!(
            "invalid disasm/asm mode bitmask {bits:#x} (valid mask {VALID_DISASM_MODE_MASK:#x})"
        )));
    }
    Ok(DisasmMode::from_bits_truncate(bits))
}

/// Validate a guest memory range `[addr, addr + size)` against zero size, the per-call
/// [`crate::MAX_FFI_MEM_MAP_BYTES`] cap, and 64-bit address-space overflow.
pub(crate) fn validate_mem_range(addr: u64, size: u64) -> Result<(), FfiError> {
    if size == 0 {
        return Err(FfiError::invalid_arg("`size` must be > 0"));
    }
    if size > crate::MAX_FFI_MEM_MAP_BYTES {
        return Err(FfiError::invalid_arg(format!(
            "`size` {size} exceeds maximum {} bytes",
            crate::MAX_FFI_MEM_MAP_BYTES
        )));
    }
    if addr.checked_add(size).is_none() {
        return Err(FfiError::invalid_arg(format!(
            "memory range [{addr:#x}, {addr:#x} + {size:#x}) overflows 64-bit address space"
        )));
    }
    Ok(())
}

/// Ensure adding the 4 KiB pages covering a validated `[addr, addr + size)` range does not
/// exceed [`crate::MAX_FFI_TOTAL_MAPPED_PAGES`].
pub(crate) fn check_total_mapped_pages(
    current_pages: usize,
    addr: u64,
    size: u64,
) -> Result<(), FfiError> {
    if size == 0 {
        return Ok(());
    }
    let last = addr.checked_add(size - 1).ok_or_else(|| {
        FfiError::invalid_arg(format!(
            "memory range [{addr:#x}, {addr:#x} + {size:#x}) overflows 64-bit address space"
        ))
    })?;
    let first_pfn = addr >> FFI_PAGE_SHIFT;
    let last_pfn = last >> FFI_PAGE_SHIFT;
    let span = last_pfn.saturating_sub(first_pfn).saturating_add(1);
    let requested = usize::try_from(span).unwrap_or(usize::MAX);
    if current_pages.saturating_add(requested) > crate::MAX_FFI_TOTAL_MAPPED_PAGES {
        return Err(FfiError::invalid_arg(format!(
            "mapping {requested} pages exceeds total mapped page cap {} (currently {current_pages})",
            crate::MAX_FFI_TOTAL_MAPPED_PAGES
        )));
    }
    Ok(())
}

/// Cache key for process-wide shared `Arc<CompiledIsa>` instances.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct IsaCacheKey {
    sleigh_dir: String,
    cache_dir: Option<String>,
    lang_id: String,
    cspec: Option<String>,
}

static ISA_CACHE: Mutex<BTreeMap<IsaCacheKey, Arc<CompiledIsa>>> = Mutex::new(BTreeMap::new());

/// Cache key for standalone disassembler/assembler ISA lookups supporting full alias resolution.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SdkIsaCacheKey {
    sleigh_dir: String,
    cache_dir: Option<String>,
    arch_or_lang: String,
}

/// Cached SDK ISA paired with any alias-implied initial [`DisasmMode`] (e.g. `thumb`).
#[derive(Clone, Debug)]
pub(crate) struct CachedSdkIsa {
    pub(crate) isa: Arc<CompiledIsa>,
    pub(crate) initial_mode: DisasmMode,
}

#[cfg(not(target_arch = "wasm32"))]
static SDK_ISA_CACHE: Mutex<BTreeMap<SdkIsaCacheKey, CachedSdkIsa>> = Mutex::new(BTreeMap::new());

/// Resolved Ghidra language ID and optional compiler-spec ID.
#[derive(Clone, Debug)]
struct ResolvedLang {
    lang_id: String,
    cspec: Option<String>,
}

/// Normalize a short architecture alias or full Ghidra language ID.
fn resolve_lang_alias(raw: &str, explicit_cspec: Option<&str>) -> ResolvedLang {
    let trimmed = raw.trim();
    let (lang, def_cspec) = match trimmed.to_ascii_lowercase().as_str() {
        "x86_64" | "x64" | "amd64" => ("x86:LE:64:default", Some("gcc")),
        "x86" | "i386" | "i686" => ("x86:LE:32:default", Some("gcc")),
        "aarch64" | "arm64" => ("AARCH64:LE:64:v8A", Some("default")),
        "arm" | "armv7" | "arm32" => ("ARM:LE:32:v7", Some("default")),
        "armv8" => ("ARM:LE:32:v8", Some("default")),
        "thumb" | "cortex-m" => ("ARM:LE:32:Cortex", Some("default")),
        "riscv64" | "rv64" => ("RISCV:LE:64:default", Some("gcc")),
        "riscv32" | "rv32" => ("RISCV:LE:32:default", Some("gcc")),
        _ => (trimmed, None),
    };
    let cspec = match explicit_cspec {
        Some(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        _ => def_cspec.map(str::to_owned),
    };
    ResolvedLang {
        lang_id: lang.to_owned(),
        cspec,
    }
}

/// Validate `sleigh_dir` against symlinks when the global sandbox latch is `Secure`.
#[cfg(not(target_arch = "wasm32"))]
fn check_sleigh_dir_sandbox(sleigh_dir: &str) -> Result<bool, FfiError> {
    let secure = global_sandbox_mode().is_secure();
    if secure {
        SandboxMode::Secure
            .check_regular_dir(Path::new(sleigh_dir))
            .map_err(|err| match err {
                AgentError::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::NotFound => {
                    FfiError::not_found(err.to_string())
                }
                AgentError::Io(_) => FfiError::runtime_error(err.to_string()),
                _ => FfiError::policy_denied(err.to_string()),
            })?;
    }
    Ok(secure)
}

/// Map a short Tier-1 SDK alias to its bundled language ID and implied initial [`DisasmMode`]
/// (mirroring `Disassembler::from_sleigh_dir`), falling back to full IDs / processor names.
#[cfg(not(target_arch = "wasm32"))]
fn resolve_bundled_sdk_alias(arch_or_lang: &str) -> Option<(&'static str, DisasmMode)> {
    let (lang, mode) = match arch_or_lang.trim().to_ascii_lowercase().as_str() {
        "x86_64" | "x64" | "amd64" | "x86-64" => ("x86:LE:64:default", DisasmMode::DEFAULT),
        "x86" | "i386" | "i686" | "ia32" => ("x86:LE:32:default", DisasmMode::DEFAULT),
        "aarch64" | "arm64" => ("AARCH64:LE:64:v8A", DisasmMode::DEFAULT),
        "arm" | "arm32" | "armv7" | "armv8" => ("ARM:LE:32:v8", DisasmMode::ARM),
        "thumb" | "thumb2" => ("ARM:LE:32:v8", DisasmMode::THUMB),
        "riscv64" | "rv64" | "rv64gc" => ("RISCV:LE:64:default", DisasmMode::DEFAULT),
        "riscv32" | "rv32" | "rv32gc" => ("RISCV:LE:32:default", DisasmMode::DEFAULT),
        "mips" | "mips32" | "mipsbe" => ("MIPS:BE:32:default", DisasmMode::DEFAULT),
        "mipsel" | "mips32le" => ("MIPS:LE:32:default", DisasmMode::DEFAULT),
        "mips64" | "mips64be" => ("MIPS:BE:64:default", DisasmMode::DEFAULT),
        "mips64el" | "mips64le" => ("MIPS:LE:64:default", DisasmMode::DEFAULT),
        _ => {
            return bundled_resolve_language_id(arch_or_lang).map(|id| (id, DisasmMode::DEFAULT));
        }
    };
    bundled_has_language(lang).then_some((lang, mode))
}

/// Load `(lang_id, cspec)` from the compiled-in Tier-1 `gndli-specs` bundle (zero host I/O,
/// permitted under `GNDLI_SANDBOX_SECURE`) when the caller passes an empty `sleigh_dir`.
#[cfg(not(target_arch = "wasm32"))]
fn load_bundled_isa_for_ffi(
    lang_id: &str,
    cspec: Option<&str>,
) -> Result<Arc<CompiledIsa>, FfiError> {
    let resolved = resolve_lang_alias(lang_id, cspec);
    let lang = bundled_resolve_language_id(&resolved.lang_id).ok_or_else(|| {
        FfiError::not_found(format!(
            "load ISA `{}`: not a bundled Tier-1 SLEIGH language; pass `sleigh_dir`",
            resolved.lang_id
        ))
    })?;
    load_bundled_isa(lang, resolved.cspec.as_deref())
        .map_err(|err| FfiError::not_found(format!("load ISA `{lang}`: {err}")))
}

/// Load a [`CompiledIsa`] from `sleigh_dir` (and optional `cache_dir`), caching in-process.
/// An empty `sleigh_dir` selects the compiled-in Tier-1 `gndli-specs` bundle instead.
///
/// Under `GNDLI_SANDBOX_SECURE`, validates `sleigh_dir` against symlinks and never creates or
/// writes `.gisa` cache files in `cache_dir`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_isa_cached(
    sleigh_dir: &str,
    cache_dir: Option<&str>,
    lang_id: &str,
    cspec: Option<&str>,
) -> Result<Arc<CompiledIsa>, FfiError> {
    let sd = sleigh_dir.trim();
    if lang_id.trim().is_empty() {
        return Err(FfiError::invalid_arg("`lang_id` must not be empty"));
    }
    if sd.is_empty() {
        return load_bundled_isa_for_ffi(lang_id, cspec);
    }
    let secure = check_sleigh_dir_sandbox(sd)?;
    let resolved = resolve_lang_alias(lang_id, cspec);
    let norm_cache = if secure {
        None
    } else {
        cache_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let key = IsaCacheKey {
        sleigh_dir: sd.to_owned(),
        cache_dir: norm_cache.clone(),
        lang_id: resolved.lang_id.clone(),
        cspec: resolved.cspec.clone(),
    };
    {
        let guard = ISA_CACHE
            .lock()
            .map_err(|_p| FfiError::panic_error("ISA cache mutex poisoned"))?;
        if let Some(hit) = guard.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }
    let loaded = match norm_cache.as_deref() {
        Some(cd) => LanguageRegistry::load_or_refresh_cached(
            Path::new(&key.sleigh_dir),
            Path::new(cd),
            &key.lang_id,
            key.cspec.as_deref(),
        ),
        None => {
            let mut reg = LanguageRegistry::new();
            let count = reg
                .scan_processors_dir(Path::new(&key.sleigh_dir))
                .map_err(|err| FfiError::runtime_error(format!("scan sleigh_dir: {err}")))?;
            if count == 0 {
                return Err(FfiError::not_found(format!(
                    "no SLEIGH languages found under `{}`",
                    key.sleigh_dir
                )));
            }
            reg.load_language(&key.lang_id, key.cspec.as_deref())
        }
    }
    .map_err(|err| FfiError::not_found(format!("load ISA `{}`: {err}", key.lang_id)))?;
    let arc = Arc::new(loaded);
    let mut guard = ISA_CACHE
        .lock()
        .map_err(|_p| FfiError::panic_error("ISA cache mutex poisoned"))?;
    let prev = guard.insert(key, Arc::clone(&arc));
    drop(prev);
    Ok(arc)
}

/// Stub ISA loader on `wasm32` targets (filesystem loading is unavailable).
#[cfg(target_arch = "wasm32")]
pub(crate) fn load_isa_cached(
    _sleigh_dir: &str,
    _cache_dir: Option<&str>,
    _lang_id: &str,
    _cspec: Option<&str>,
) -> Result<Arc<CompiledIsa>, FfiError> {
    Err(FfiError::runtime_error(
        "filesystem SLEIGH loading is unavailable on wasm32; use gndli_emu_new_gisa",
    ))
}

/// Load a [`CachedSdkIsa`] for standalone `Disassembler` / `Assembler` handles via
/// [`Disassembler::from_sleigh_dir`], caching in-process across calls. An empty `sleigh_dir`
/// selects the compiled-in Tier-1 `gndli-specs` bundle instead.
///
/// Under `GNDLI_SANDBOX_SECURE`, validates `sleigh_dir` against symlinks and never creates or
/// writes `.gisa` cache files in `cache_dir`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_sdk_isa_cached(
    sleigh_dir: &str,
    cache_dir: Option<&str>,
    arch_or_lang: &str,
) -> Result<CachedSdkIsa, FfiError> {
    let sd = sleigh_dir.trim();
    let arch = arch_or_lang.trim();
    if arch.is_empty() {
        return Err(FfiError::invalid_arg("`arch_or_lang` must not be empty"));
    }
    if sd.is_empty() {
        let (lang, mode) = resolve_bundled_sdk_alias(arch).ok_or_else(|| {
            FfiError::not_found(format!(
                "load ISA `{arch}`: not a bundled Tier-1 SLEIGH language; pass `sleigh_dir`"
            ))
        })?;
        let isa = load_bundled_isa(lang, None)
            .map_err(|err| FfiError::not_found(format!("load ISA `{lang}`: {err}")))?;
        let mut dis = Disassembler::new(isa);
        if !mode.is_empty() {
            dis.set_mode(mode)
                .map_err(|err| FfiError::invalid_arg(format!("load ISA `{arch}`: {err}")))?;
        }
        return Ok(CachedSdkIsa {
            isa: Arc::clone(dis.isa()),
            initial_mode: dis.mode(),
        });
    }
    let secure = check_sleigh_dir_sandbox(sd)?;
    let norm_cache = if secure {
        None
    } else {
        cache_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let key = SdkIsaCacheKey {
        sleigh_dir: sd.to_owned(),
        cache_dir: norm_cache.clone(),
        arch_or_lang: arch.to_owned(),
    };
    {
        let guard = SDK_ISA_CACHE
            .lock()
            .map_err(|_p| FfiError::panic_error("SDK ISA cache mutex poisoned"))?;
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }
    let cache_path = norm_cache.as_deref().map(Path::new);
    let dis =
        Disassembler::from_sleigh_dir(arch, Path::new(sd), cache_path).map_err(
            |err| match err {
                SleighError::UnknownLanguage(_) => {
                    FfiError::not_found(format!("load ISA `{arch}`: {err}"))
                }
                SleighError::InvalidContextField { .. } => {
                    FfiError::invalid_arg(format!("load ISA `{arch}`: {err}"))
                }
                other => FfiError::runtime_error(format!("load ISA `{arch}`: {other}")),
            },
        )?;
    let entry = CachedSdkIsa {
        isa: Arc::clone(dis.isa()),
        initial_mode: dis.mode(),
    };
    let mut guard = SDK_ISA_CACHE
        .lock()
        .map_err(|_p| FfiError::panic_error("SDK ISA cache mutex poisoned"))?;
    let prev = guard.insert(key, entry.clone());
    drop(prev);
    Ok(entry)
}

/// Stub SDK ISA loader on `wasm32` targets.
#[cfg(target_arch = "wasm32")]
pub(crate) fn load_sdk_isa_cached(
    _sleigh_dir: &str,
    _cache_dir: Option<&str>,
    _arch_or_lang: &str,
) -> Result<CachedSdkIsa, FfiError> {
    Err(FfiError::runtime_error(
        "filesystem SLEIGH loading is unavailable on wasm32; use *_new_gisa",
    ))
}

/// Convert C ABI permission bits into [`PagePerm`].
pub(crate) fn decode_page_perms(perms: u32) -> Result<PagePerm, FfiError> {
    if (perms & !PERM_ALL) != 0 {
        return Err(FfiError::invalid_arg(format!(
            "invalid memory permission mask {perms:#x}"
        )));
    }
    let mut out = PagePerm::MAP;
    if (perms & PERM_R) != 0 {
        out |= PagePerm::READ;
    }
    if (perms & PERM_W) != 0 {
        out |= PagePerm::WRITE;
    }
    if (perms & PERM_X) != 0 {
        out |= PagePerm::EXEC;
    }
    if (perms & PERM_UNINIT) == 0 {
        out |= PagePerm::INIT;
    }
    Ok(out)
}
