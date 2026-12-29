//! Bounded, symlink-safe file reading, XDG spec discovery, on-demand ISA cache loading, and the
//! zero-I/O bundled Tier-1 SLEIGH spec fallback (feature `bundled-specs`).
//!
//! ISA source precedence: explicit `sleigh_dir`, then `GONDELI_SLEIGH_DIR` /
//! `GONDELI_GHIDRA_SLA_DIR`, then (outside `--secure`) an existing match in
//! `$XDG_DATA_HOME/gndli/specs`, then the compiled-in `gndli-specs` Tier-1 bundle decoded
//! straight from read-only memory (allowed even under `--secure`, since it touches no host
//! filesystem state), and finally (outside `--secure`, when no explicit `sleigh_dir` / env var
//! is set and `GONDELI_OFFLINE` / `GONDELI_NO_AUTO_FETCH` are unset) a BLAKE3-verified on-demand
//! download of the matching Ghidra `12.2` processor family into `$XDG_DATA_HOME/gndli/specs`.

#[cfg(feature = "bundled-specs")]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-specs")]
use std::sync::{Mutex, OnceLock};

use gndli_core::{ArchId, Endianness};
use gndli_sleigh::CompiledIsa;
#[cfg(any(feature = "bundled-specs", not(target_arch = "wasm32")))]
use gndli_sleigh::LanguageRegistry;
#[cfg(feature = "bundled-specs")]
use gndli_sleigh::RegistryLoadOptions;

use crate::error::AgentError;
use crate::sandbox::SandboxMode;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::SLEIGH_COMPILE_LOCK;
use crate::session::{MAX_LOAD_BYTES, SessionInner};

/// Initial `Vec` preallocation cap when reading regular files (`1 MiB`).
const FILE_READ_INIT_CAP: usize = 1024 * 1024;

/// Read a regular file (rejecting devices, FIFOs, sockets, and directories) up to `max_bytes`,
/// additionally enforcing [`SandboxMode::Secure`] symlink-ancestor validation, Unix `O_NOFOLLOW`,
/// and `fstat` (`dev`/`ino`, `is_file`) checks.
pub(crate) fn read_regular_file_bounded_checked(
    path: &Path,
    max_bytes: usize,
    sandbox: SandboxMode,
) -> Result<Vec<u8>, AgentError> {
    sandbox.check_regular_input(path)?;
    let (open_path, lmeta) = if sandbox.is_secure() {
        let validated = crate::sandbox::validate_no_symlink_path(path, false).map_err(|err| {
            match err {
                crate::sandbox::NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(
                    format!(
                        "{}symlink input `{}` is forbidden in --secure mode",
                        crate::error::SANDBOX_VIOLATION_PREFIX,
                        p.display()
                    ),
                ),
                crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => {
                    AgentError::InvalidArgument(format!(
                        "{}`..` after missing component in input `{}` is forbidden in --secure mode",
                        crate::error::SANDBOX_VIOLATION_PREFIX,
                        p.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::NotADirectory(p) => {
                    AgentError::InvalidArgument(format!(
                        "{}non-directory ancestor `{}` in input `{}` is forbidden in --secure mode",
                        crate::error::SANDBOX_VIOLATION_PREFIX,
                        p.display(),
                        path.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
            }
        })?;
        let lm = fs::symlink_metadata(&validated.existing)?;
        (validated.existing, lm)
    } else {
        let lm = fs::metadata(path)?;
        (path.to_path_buf(), lm)
    };
    if !lmeta.is_file() {
        return Err(AgentError::InvalidArgument(format!(
            "`{}` is not a regular file",
            path.display()
        )));
    }
    if lmeta.len() > max_bytes as u64 {
        return Err(AgentError::InvalidArgument(format!(
            "file `{}` exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    let file = {
        let mut oo = fs::OpenOptions::new();
        let _r = oo.read(true);
        #[cfg(unix)]
        if sandbox.is_secure() {
            use std::os::unix::fs::OpenOptionsExt as _;
            let _f = oo.custom_flags(crate::sandbox::o_nofollow_flag());
        }
        oo.open(&open_path)?
    };
    let fmeta = file.metadata()?;
    if !fmeta.is_file() {
        return Err(AgentError::InvalidArgument(format!(
            "`{}` is not a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if sandbox.is_secure() && (lmeta.dev() != fmeta.dev() || lmeta.ino() != fmeta.ino()) {
            return Err(AgentError::InvalidArgument(format!(
                "{}input `{}` changed while opening (possible symlink swap)",
                crate::error::SANDBOX_VIOLATION_PREFIX,
                path.display()
            )));
        }
    }
    if fmeta.len() > max_bytes as u64 {
        return Err(AgentError::InvalidArgument(format!(
            "file `{}` exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    let init_cap = usize::try_from(fmeta.len())
        .unwrap_or(FILE_READ_INIT_CAP)
        .min(FILE_READ_INIT_CAP);
    let mut buf = Vec::with_capacity(init_cap);
    let limit = (max_bytes as u64).saturating_add(1);
    let _read = file.take(limit).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(AgentError::InvalidArgument(format!(
            "file `{}` exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(buf)
}

/// Return the canonical user-local XDG SLEIGH specification directory (`$XDG_DATA_HOME/gndli/specs`
/// when `XDG_DATA_HOME` is an absolute path, otherwise `$HOME/.local/share/gndli/specs`).
///
/// Does not check whether the directory exists on disk; returns `None` on `wasm32` or when neither
/// environment variable yields an absolute path.
#[must_use]
pub fn default_xdg_specs_dir() -> Option<PathBuf> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            let base = PathBuf::from(xdg);
            if base.is_absolute() {
                return Some(base.join("gndli").join("specs"));
            }
        }
        let home = env::var_os("HOME").filter(|v| !v.is_empty())?;
        let base = PathBuf::from(home);
        base.is_absolute().then(|| {
            base.join(".local")
                .join("share")
                .join("gndli")
                .join("specs")
        })
    }
}

/// Return [`default_xdg_specs_dir`] only when it (and its parent `gndli` directory) already
/// exist as real, non-symlink directories.
#[must_use]
pub fn discover_xdg_specs_dir() -> Option<PathBuf> {
    let dir = default_xdg_specs_dir()?;
    let parent = dir.parent()?;
    let Ok(pmeta) = fs::symlink_metadata(parent) else {
        return None;
    };
    if pmeta.file_type().is_symlink() || !pmeta.is_dir() {
        return None;
    }
    let Ok(meta) = fs::symlink_metadata(&dir) else {
        return None;
    };
    (!meta.file_type().is_symlink() && meta.is_dir()).then_some(dir)
}

/// Lazily registered in-memory catalog of the compiled-in Tier-1 specs.
#[cfg(feature = "bundled-specs")]
static BUNDLED_REGISTRY: OnceLock<Result<LanguageRegistry, String>> = OnceLock::new();

/// Process-wide cache of decoded bundled ISAs keyed by `"<language_id>::<compiler_id>"`.
#[cfg(feature = "bundled-specs")]
static BUNDLED_ISA_CACHE: Mutex<BTreeMap<String, Arc<CompiledIsa>>> = Mutex::new(BTreeMap::new());

#[cfg(feature = "bundled-specs")]
fn bundled_registry() -> Result<&'static LanguageRegistry, AgentError> {
    BUNDLED_REGISTRY
        .get_or_init(|| {
            LanguageRegistry::from_in_memory_files(
                gndli_specs::SPEC_FILES
                    .iter()
                    .map(|file| (file.rel_path, file.bytes)),
            )
            .map_err(|err| err.to_string())
        })
        .as_ref()
        .map_err(|msg| {
            AgentError::NoIsaLoaded(format!("bundled SLEIGH specs failed to register: {msg}"))
        })
}

/// Return `true` when this build embeds the `gndli-specs` Tier-1 SLEIGH bundle.
#[must_use]
pub const fn bundled_specs_enabled() -> bool {
    cfg!(feature = "bundled-specs")
}

/// Return the sorted Ghidra language IDs served by the compiled-in Tier-1 bundle (empty when
/// the `bundled-specs` feature is disabled).
#[must_use]
pub fn bundled_language_ids() -> &'static [&'static str] {
    #[cfg(feature = "bundled-specs")]
    {
        gndli_specs::tier1_language_ids()
    }
    #[cfg(not(feature = "bundled-specs"))]
    {
        &[]
    }
}

/// Return `true` when `lang_id` can be loaded from the compiled-in Tier-1 bundle.
#[must_use]
pub fn bundled_has_language(lang_id: &str) -> bool {
    bundled_language_ids()
        .binary_search_by(|probe| (*probe).cmp(lang_id))
        .is_ok()
}

/// Resolve `name` to a bundled Tier-1 language ID by exact ID, then case-insensitive ID, then
/// case-insensitive processor name (non-deprecated entries only).
#[must_use]
pub fn bundled_resolve_language_id(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    let ids = bundled_language_ids();
    if let Some(exact) = ids.iter().copied().find(|id| *id == trimmed) {
        return Some(exact);
    }
    if let Some(ci) = ids
        .iter()
        .copied()
        .find(|id| id.eq_ignore_ascii_case(trimmed))
    {
        return Some(ci);
    }
    #[cfg(feature = "bundled-specs")]
    if let Ok(reg) = bundled_registry() {
        return reg
            .list()
            .find(|def| !def.deprecated && def.processor.eq_ignore_ascii_case(trimmed))
            .and_then(|def| ids.iter().copied().find(|id| *id == def.id));
    }
    None
}

/// Decode `(lang_id, compiler_id)` from the compiled-in Tier-1 bundle with zero filesystem I/O
/// (retrying with the language's default compiler when `compiler_id` is unavailable), sharing
/// decoded ISAs process-wide. Returns [`AgentError::NoIsaLoaded`] for non-bundled languages or
/// when the `bundled-specs` feature is disabled.
pub fn load_bundled_isa(
    lang_id: &str,
    compiler_id: Option<&str>,
) -> Result<Arc<CompiledIsa>, AgentError> {
    #[cfg(feature = "bundled-specs")]
    {
        let key = format!("{lang_id}::{}", compiler_id.unwrap_or("default"));
        let mut cache = BUNDLED_ISA_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = cache.get(&key) {
            return Ok(Arc::clone(hit));
        }
        let reg = bundled_registry()?;
        if reg.get(lang_id).is_none() {
            return Err(AgentError::NoIsaLoaded(format!(
                "`{lang_id}` is not a bundled Tier-1 SLEIGH language"
            )));
        }
        let opts = RegistryLoadOptions::default();
        let isa = match reg.load_in_memory_language(lang_id, compiler_id, opts) {
            Ok(isa) => isa,
            Err(_cc_err) if compiler_id.is_some() => {
                reg.load_in_memory_language(lang_id, None, opts)?
            }
            Err(err) => return Err(AgentError::Sleigh(err)),
        }
        .with_hot_isa(true);
        let arc = Arc::new(isa);
        let _prev = cache.insert(key, Arc::clone(&arc));
        Ok(arc)
    }
    #[cfg(not(feature = "bundled-specs"))]
    {
        let _unused = compiler_id;
        Err(AgentError::NoIsaLoaded(format!(
            "`{lang_id}` requires SLEIGH specs: this build omits the `bundled-specs` feature"
        )))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn try_load_language_from_dir(
    dir: &Path,
    lang_id: &str,
    default_cc: Option<&str>,
    write_target: Option<&Path>,
) -> Result<Option<CompiledIsa>, AgentError> {
    let _guard = SLEIGH_COMPILE_LOCK
        .lock()
        .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
    let mut reg = LanguageRegistry::new();
    let _count = reg.scan_processors_dir(dir)?;
    if reg.get(lang_id).is_none() {
        return Ok(None);
    }
    let isa = match reg.load_language(lang_id, default_cc) {
        Ok(isa) => isa,
        Err(_first) => reg.load_language(lang_id, None)?,
    }
    .with_hot_isa(true);
    if let Some(target) = write_target {
        let encoded = isa.to_bytes()?;
        crate::session_gate::write_gisa_atomic_no_symlink(target, &encoded)?;
    }
    Ok(Some(isa))
}

#[cfg(not(target_arch = "wasm32"))]
fn try_load_language_ci_or_cached(
    dir: &Path,
    lang_id: &str,
    cache_dir: Option<&Path>,
) -> Result<Option<CompiledIsa>, AgentError> {
    let _guard = SLEIGH_COMPILE_LOCK
        .lock()
        .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
    let mut reg = LanguageRegistry::new();
    let _count = reg.scan_processors_dir(dir)?;
    let matched_id = if reg.get(lang_id).is_some() {
        lang_id.to_string()
    } else if let Some(def) = reg
        .list()
        .find(|def| !def.deprecated && def.id.eq_ignore_ascii_case(lang_id))
    {
        def.id.clone()
    } else {
        return Ok(None);
    };
    let isa = match cache_dir {
        Some(cdir) => LanguageRegistry::load_or_refresh_cached(dir, cdir, &matched_id, None)?,
        None => reg.load_language(&matched_id, None)?,
    }
    .with_hot_isa(true);
    Ok(Some(isa))
}

/// Load `lang_id` without an explicit `sleigh_dir` override, matching
/// [`crate::ProjectSession`]'s default 3-step precedence:
/// 1. Outside `--secure`, soft lookup in `$XDG_DATA_HOME/gndli/specs` (falling through when
///    `lang_id` is absent while surfacing scan/parse/compile errors on matching specs).
/// 2. Compiled-in Tier-1 bundle lookup via [`bundled_resolve_language_id`] and
///    [`load_bundled_isa`].
/// 3. Outside `--secure`, on-demand BLAKE3-verified auto-fetch into `$XDG_DATA_HOME/gndli/specs`
///    and load from the resulting directory.
///
/// When `cache_dir` is supplied outside `--secure`, matching languages compiled from disk use
/// [`LanguageRegistry::load_or_refresh_cached`] under the global SLEIGH compile lock.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_language_from_default_sources(
    lang_id: &str,
    cache_dir: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<Arc<CompiledIsa>, AgentError> {
    let trimmed = lang_id.trim();
    let writable_cache = if sandbox.is_secure() { None } else { cache_dir };
    if !sandbox.is_secure()
        && let Some(xdg_dir) = discover_xdg_specs_dir()
        && let Some(compiled) = try_load_language_ci_or_cached(&xdg_dir, trimmed, writable_cache)?
    {
        return Ok(Arc::new(compiled));
    }
    if let Some(bundled) = bundled_resolve_language_id(trimmed) {
        return load_bundled_isa(bundled, None);
    }
    match resolve_or_autofetch_xdg_specs_for_lang(trimmed, sandbox) {
        Ok(Some(xdg_dir)) => {
            if let Some(compiled) =
                try_load_language_ci_or_cached(&xdg_dir, trimmed, writable_cache)?
            {
                return Ok(Arc::new(compiled));
            }
            Err(AgentError::Sleigh(
                gndli_sleigh::SleighError::UnknownLanguage(trimmed.to_string()),
            ))
        }
        Ok(None) => Err(missing_unbundled_isa_error(trimmed, sandbox, None)),
        Err(detail) => Err(missing_unbundled_isa_error(trimmed, sandbox, Some(&detail))),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_language_required_from_dir(
    dir: &Path,
    lang_id: &str,
    default_cc: Option<&str>,
    write_target: Option<&Path>,
) -> Result<CompiledIsa, AgentError> {
    match try_load_language_from_dir(dir, lang_id, default_cc, write_target)? {
        Some(isa) => Ok(isa),
        None => Err(AgentError::Sleigh(
            gndli_sleigh::SleighError::UnknownLanguage(lang_id.to_string()),
        )),
    }
}

/// Check an existing XDG specs directory for `lang_id` and, if absent and permitted by `sandbox`
/// and environment policy (`GONDELI_OFFLINE` / `GONDELI_NO_AUTO_FETCH`), download and verify the
/// matching Ghidra `12.2` processor family into the default XDG specs directory.
///
/// Returns `Ok(Some(xdg_dir))` when `lang_id` is available in `xdg_dir`, `Ok(None)` when
/// auto-fetching is disallowed or the language is not in the remote catalog, and `Err(msg)` if a
/// permitted download or verification failed.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_or_autofetch_xdg_specs_for_lang(
    lang_id: &str,
    sandbox: SandboxMode,
) -> Result<Option<PathBuf>, String> {
    if sandbox.is_secure() {
        return Ok(None);
    }
    if let Some(xdg_dir) = discover_xdg_specs_dir() {
        let mut reg = LanguageRegistry::new();
        if reg.scan_processors_dir(&xdg_dir).is_ok() && reg.get(lang_id).is_some() {
            return Ok(Some(xdg_dir));
        }
    }
    if gndli_sleigh::is_spec_auto_fetch_disabled() {
        return Ok(None);
    }
    let Some(family) = gndli_sleigh::resolve_family_for_lang_or_arch(lang_id) else {
        return Ok(None);
    };
    let Some(dest_dir) = default_xdg_specs_dir() else {
        return Ok(None);
    };
    let opts = gndli_sleigh::RemoteFetchOptions {
        base_url: None,
        sandbox_secure: sandbox.is_secure(),
        is_auto_fetch: true,
        offline: false,
    };
    match gndli_sleigh::fetch_remote_family_with_options(lang_id, &dest_dir, &opts) {
        Ok(_report) => Ok(Some(dest_dir)),
        Err(err) => Err(format!("auto-fetch of `{}` failed: {err}", family.family)),
    }
}

/// Build an explanatory [`AgentError::NoIsaLoaded`] when `lang_id` could not be resolved.
pub(crate) fn missing_unbundled_isa_error(
    lang_id: &str,
    sandbox: SandboxMode,
    detail: Option<&str>,
) -> AgentError {
    if let Some(msg) = detail {
        return AgentError::NoIsaLoaded(format!(
            "cannot resolve `{lang_id}` ({msg}); set `sleigh_dir`, `GONDELI_SLEIGH_DIR`, or supply a cached `.gisa`"
        ));
    }
    if sandbox.is_secure() {
        return AgentError::NoIsaLoaded(format!(
            "cannot resolve `{lang_id}`: automatic spec download is disabled in --secure mode; set `sleigh_dir`, `GONDELI_SLEIGH_DIR`, or supply a cached `.gisa`"
        ));
    }
    if gndli_sleigh::is_spec_auto_fetch_disabled() {
        return AgentError::NoIsaLoaded(format!(
            "cannot resolve `{lang_id}`: automatic spec download is disabled (GONDELI_OFFLINE / GONDELI_NO_AUTO_FETCH); set `sleigh_dir`, `GONDELI_SLEIGH_DIR`, or supply a cached `.gisa`"
        ));
    }
    AgentError::NoIsaLoaded(format!(
        "cannot resolve `{lang_id}`: set `sleigh_dir`, `GONDELI_SLEIGH_DIR`, or supply a cached `.gisa`"
    ))
}
/// Load a [`CompiledIsa`] for `(arch, endian)` from in-memory cache, `.gisa` cache directory,
/// explicit `sleigh_dir` / `$GONDELI_SLEIGH_DIR`, existing `$XDG_DATA_HOME/gndli/specs`, the
/// compiled-in Tier-1 bundle, or (when permitted) an on-demand BLAKE3-verified remote fetch.
pub(crate) fn load_isa_into_cache(
    inner: &mut SessionInner,
    arch: ArchId,
    endian: Endianness,
) -> Result<Arc<CompiledIsa>, AgentError> {
    load_isa_into_cache_opts(inner, arch, endian, true)
}

/// Variant of [`load_isa_into_cache`] that suppresses on-disk `.gisa` writes when
/// `allow_cache_write` is `false` (used by read-only MCP `patch.asm` and CLI `--dry-run`).
pub(crate) fn load_isa_into_cache_opts(
    inner: &mut SessionInner,
    arch: ArchId,
    endian: Endianness,
    allow_cache_write: bool,
) -> Result<Arc<CompiledIsa>, AgentError> {
    let format = inner
        .load_report
        .as_ref()
        .map_or(gndli_loader::BinaryFormat::Unknown, |r| r.format);
    let sel = crate::session_types::resolve_language_selection(
        format,
        arch,
        endian,
        inner.resolved_sleigh_dir().as_deref(),
    )?;
    let lang_id = sel.language_id;
    let default_cc = sel.compiler_id;
    let cache_key = format!("{lang_id}::{}", default_cc.as_deref().unwrap_or("default"));
    if let Some(cached) = inner.isa_cache.get(&cache_key) {
        return Ok(Arc::clone(cached));
    }
    if default_cc.is_some()
        && let Some(cached) = inner.isa_cache.get(&format!("{lang_id}::default"))
    {
        return Ok(Arc::clone(cached));
    }

    let safe_lang = crate::session_gate::sanitize_cache_component(&lang_id);
    let cc_tag =
        crate::session_gate::sanitize_cache_component(default_cc.as_deref().unwrap_or("none"));
    let short_arch = match arch {
        ArchId::X86_64 => "x86_64",
        ArchId::X86 => "x86",
        ArchId::Aarch64 => "aarch64",
        ArchId::Arm | ArchId::Thumb => "arm",
        ArchId::Riscv64 => "riscv64",
        ArchId::Riscv32 => "riscv32",
        ArchId::Mips32 => "mips32",
        ArchId::Mips64 => "mips64",
        ArchId::Custom(_) => "custom",
    };

    let sandbox = inner.sandbox_mode;
    let can_write_cache = allow_cache_write && !sandbox.is_secure();
    let mut write_target: Option<PathBuf> = None;
    if let Some(ref cache_dir) = inner.cache_dir {
        let clean_cache: PathBuf = cache_dir.components().collect();
        if sandbox.is_secure()
            && let Ok(lmeta) = fs::symlink_metadata(&clean_cache)
            && lmeta.file_type().is_symlink()
        {
            return Err(AgentError::InvalidArgument(format!(
                "sandbox violation: symlink cache path `{}` is forbidden in --secure mode",
                cache_dir.display()
            )));
        }
        let is_explicit_gisa_file = cache_dir.is_file()
            || (!cache_dir.is_dir()
                && cache_dir
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gisa")));
        if is_explicit_gisa_file {
            if cache_dir.is_file() {
                let bytes = read_regular_file_bounded_checked(cache_dir, MAX_LOAD_BYTES, sandbox)?;
                match CompiledIsa::from_bytes(&bytes) {
                    Ok(raw_isa) => {
                        let isa = raw_isa.with_hot_isa(true);
                        if isa.info().arch == arch
                            || (matches!(arch, ArchId::Thumb | ArchId::Arm)
                                && matches!(isa.info().arch, ArchId::Thumb | ArchId::Arm))
                        {
                            let arc = Arc::new(isa);
                            let _prev = inner.isa_cache.insert(cache_key, Arc::clone(&arc));
                            return Ok(arc);
                        }
                    }
                    Err(err) if sandbox.is_secure() || inner.resolved_sleigh_dir().is_none() => {
                        return Err(AgentError::Sleigh(err));
                    }
                    Err(_stale) => {
                        if can_write_cache {
                            write_target = Some(cache_dir.clone());
                        }
                    }
                }
            } else if can_write_cache {
                write_target = Some(cache_dir.clone());
            }
        } else {
            let candidates = [
                cache_dir.join(format!("{safe_lang}__{cc_tag}.gisa")),
                cache_dir.join(format!("{safe_lang}.gisa")),
                cache_dir.join(format!("{short_arch}.gisa")),
            ];
            for cand in &candidates {
                if cand.is_file() {
                    let bytes = read_regular_file_bounded_checked(cand, MAX_LOAD_BYTES, sandbox)?;
                    match CompiledIsa::from_bytes(&bytes) {
                        Ok(raw_isa) => {
                            let arc = Arc::new(raw_isa.with_hot_isa(true));
                            let _prev = inner.isa_cache.insert(cache_key, Arc::clone(&arc));
                            return Ok(arc);
                        }
                        Err(err)
                            if sandbox.is_secure() || inner.resolved_sleigh_dir().is_none() =>
                        {
                            return Err(AgentError::Sleigh(err));
                        }
                        Err(_stale) => {}
                    }
                }
            }
            if can_write_cache {
                write_target = Some(candidates[0].clone());
            }
        }
    }

    if let Some(sleigh_dir) = inner.explicit_sleigh_dir() {
        if sandbox.is_secure() && fs::symlink_metadata(&sleigh_dir).is_ok() {
            sandbox.check_regular_dir(&sleigh_dir)?;
        }
        if !sleigh_dir.is_dir() {
            return Err(AgentError::NoIsaLoaded(format!(
                "SLEIGH directory does not exist: {}",
                sleigh_dir.display()
            )));
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = (&sleigh_dir, default_cc, write_target, &lang_id);
            return Err(AgentError::Unsupported(
                "on-demand SLEIGH directory scanning is unsupported on wasm32; pass a precompiled .gisa"
                    .to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let compiled = load_language_required_from_dir(
                &sleigh_dir,
                &lang_id,
                default_cc.as_deref(),
                write_target.as_deref(),
            )?;
            let arc = Arc::new(compiled);
            let _prev = inner.isa_cache.insert(cache_key, Arc::clone(&arc));
            return Ok(arc);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if !sandbox.is_secure()
        && let Some(xdg_dir) = discover_xdg_specs_dir()
        && let Some(compiled) = try_load_language_from_dir(
            &xdg_dir,
            &lang_id,
            default_cc.as_deref(),
            write_target.as_deref(),
        )?
    {
        let arc = Arc::new(compiled);
        let _prev = inner.isa_cache.insert(cache_key, Arc::clone(&arc));
        return Ok(arc);
    }

    if bundled_has_language(&lang_id) {
        let arc = load_bundled_isa(&lang_id, default_cc.as_deref())?;
        let _prev = inner.isa_cache.insert(cache_key, Arc::clone(&arc));
        return Ok(arc);
    }

    #[cfg(not(target_arch = "wasm32"))]
    if allow_cache_write {
        match resolve_or_autofetch_xdg_specs_for_lang(&lang_id, sandbox) {
            Ok(Some(xdg_dir)) => {
                let compiled = load_language_required_from_dir(
                    &xdg_dir,
                    &lang_id,
                    default_cc.as_deref(),
                    write_target.as_deref(),
                )?;
                let arc = Arc::new(compiled);
                let _prev = inner.isa_cache.insert(cache_key, Arc::clone(&arc));
                return Ok(arc);
            }
            Ok(None) => {}
            Err(detail) => {
                return Err(missing_unbundled_isa_error(
                    &lang_id,
                    sandbox,
                    Some(&detail),
                ));
            }
        }
    }

    Err(missing_unbundled_isa_error(&lang_id, sandbox, None))
}
