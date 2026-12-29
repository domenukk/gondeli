//! World ISA resolution cache, `WorldSpec` loading (with `--secure` JIT rejection),
//! chip selector resolution, VirtIO-GPU framebuffer readers, and symlink-safe atomic snapshot IO.

#[cfg(not(target_arch = "wasm32"))]
use std::env;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{ArchId, Endianness};
#[cfg(not(target_arch = "wasm32"))]
use gndli_sleigh::LanguageRegistry;
use gndli_sleigh::{CompiledIsa, Decoder};
use gndli_system::{ChipId, Machine, SysError, WorldRuntime, WorldSpec};

use super::MAX_WORLD_SPEC_BYTES;
use crate::codec::infer_language_id;
use crate::error::AgentError;
use crate::sandbox::SandboxMode;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::{MAX_LOAD_BYTES, SLEIGH_COMPILE_LOCK, read_regular_file_bounded_checked};
use crate::session_emu::{GpuFrame, read_chip_virtio_gpu, read_machine_virtio_gpu};

/// Reusable ISA resolver cache shared across `WorldRuntime::from_spec` calls.
#[derive(Default)]
pub struct WorldIsaCache {
    sleigh_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    pub(super) sandbox: SandboxMode,
    loaded: gndli_core::FastMap<String, Arc<CompiledIsa>>,
}

impl WorldIsaCache {
    /// Create a new cache backed by optional SLEIGH/ISA and `.gisa` cache directories.
    #[must_use]
    pub fn new(sleigh_dir: Option<PathBuf>, cache_dir: Option<PathBuf>) -> Self {
        Self::with_sandbox(sleigh_dir, cache_dir, SandboxMode::Standard)
    }

    /// Create a new cache with an explicit [`SandboxMode`].
    #[must_use]
    pub fn with_sandbox(
        sleigh_dir: Option<PathBuf>,
        cache_dir: Option<PathBuf>,
        sandbox: SandboxMode,
    ) -> Self {
        Self {
            sleigh_dir,
            cache_dir,
            sandbox,
            loaded: gndli_core::new_fast_map(),
        }
    }

    /// Pre-seed an already-compiled ISA into this cache (also usable on `wasm32`).
    pub fn insert_isa(&mut self, key: impl Into<String>, isa: Arc<CompiledIsa>) {
        let lid = isa.info().language_id.clone();
        let _p1 = self.loaded.insert(key.into(), Arc::clone(&isa));
        let _p2 = self.loaded.insert(lid, isa);
    }

    /// Resolve a SLEIGH language ID or short architecture alias (e.g. `"aarch64"`, `"riscv64"`,
    /// `"arm"`, `"thumb"`, `"x86_64"`) into a [`Decoder`].
    pub fn resolve(&mut self, query: &str) -> Result<Arc<dyn Decoder>, AgentError> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Err(AgentError::InvalidArgument(
                "world ISA identifier must not be empty".to_string(),
            ));
        }
        if let Some(hit) = self.loaded.get(trimmed) {
            let cloned: Arc<CompiledIsa> = Arc::clone(hit);
            return Ok(cloned);
        }
        let target_lang = normalize_isa_query(trimmed);
        if let Some(hit) = self.loaded.get(&target_lang) {
            let cloned: Arc<CompiledIsa> = Arc::clone(hit);
            let _p = self.loaded.insert(trimmed.to_string(), Arc::clone(&cloned));
            return Ok(cloned);
        }
        let isa = load_world_isa_by_id(
            &target_lang,
            self.sleigh_dir.as_deref(),
            self.cache_dir.as_deref(),
            self.sandbox,
        )?;
        let _p1 = self.loaded.insert(trimmed.to_string(), Arc::clone(&isa));
        let _p2 = self.loaded.insert(target_lang, Arc::clone(&isa));
        Ok(isa)
    }
}

fn normalize_isa_query(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains(':') {
        return trimmed.to_string();
    }
    let arch = match trimmed.to_ascii_lowercase().as_str() {
        "aarch64" | "arm64" => Some(ArchId::Aarch64),
        "arm" | "armv7" | "arm32" => Some(ArchId::Arm),
        "thumb" | "cortex_m33" | "cortex-m33" | "cortex_m" => Some(ArchId::Thumb),
        "riscv64" | "rv64" | "rv64gc" => Some(ArchId::Riscv64),
        "riscv32" | "rv32" | "rv32gc" => Some(ArchId::Riscv32),
        "x86_64" | "x86-64" | "amd64" | "x64" => Some(ArchId::X86_64),
        "x86" | "i386" | "i686" => Some(ArchId::X86),
        "mips64" | "mips64el" => Some(ArchId::Mips64),
        "mips32" | "mips" | "mipsel" => Some(ArchId::Mips32),
        _ => None,
    };
    if let Some(a) = arch
        && let Ok((lang_id, _cc)) = infer_language_id(a, Endianness::Little)
    {
        return lang_id;
    }
    trimmed.to_string()
}

#[cfg(target_arch = "wasm32")]
fn load_world_isa_by_id(
    lang_id: &str,
    _sleigh_dir: Option<&Path>,
    _cache_dir: Option<&Path>,
    _sandbox: SandboxMode,
) -> Result<Arc<CompiledIsa>, AgentError> {
    Err(AgentError::Unsupported(format!(
        "cannot resolve world ISA `{lang_id}` on wasm32 without a preloaded .gisa"
    )))
}

#[cfg(not(target_arch = "wasm32"))]
fn load_world_isa_by_id(
    lang_id: &str,
    sleigh_dir: Option<&Path>,
    cache_dir: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<Arc<CompiledIsa>, AgentError> {
    let safe = crate::session_gate::sanitize_cache_component(lang_id);
    for dir in [cache_dir, sleigh_dir].into_iter().flatten() {
        let candidates = [
            dir.join(format!("{safe}.gisa")),
            dir.join(format!("{safe}__default.gisa")),
            dir.join(format!("{safe}__gcc.gisa")),
            dir.join(format!("{safe}__none.gisa")),
        ];
        for cand in &candidates {
            let exists_or_link = if sandbox.is_secure() {
                fs::symlink_metadata(cand).is_ok()
            } else {
                cand.is_file()
            };
            if exists_or_link {
                let bytes = read_regular_file_bounded_checked(cand, MAX_LOAD_BYTES, sandbox)?;
                if let Ok(raw) = CompiledIsa::from_bytes(&bytes) {
                    return Ok(Arc::new(raw.with_hot_isa(true)));
                }
            }
        }
    }

    let explicit_dir = sleigh_dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| {
            env::var_os("GONDELI_SLEIGH_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            env::var_os("GONDELI_GHIDRA_SLA_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
    let write_target = cache_dir
        .filter(|_| !sandbox.is_secure())
        .map(|cdir| cdir.join(format!("{safe}.gisa")))
        .filter(|target| !target.exists());

    if let Some(resolved_dir) = explicit_dir {
        if sandbox.is_secure() && fs::symlink_metadata(&resolved_dir).is_ok() {
            sandbox.check_regular_dir(&resolved_dir)?;
        }
        if !resolved_dir.is_dir() {
            return Err(AgentError::NoIsaLoaded(format!(
                "ISA/SLEIGH directory does not exist: {}",
                resolved_dir.display()
            )));
        }
        let compiled = {
            let _guard = SLEIGH_COMPILE_LOCK
                .lock()
                .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
            let mut reg = LanguageRegistry::new();
            let _count = reg.scan_processors_dir(&resolved_dir)?;
            let isa = reg
                .load_language(lang_id, None)
                .map_err(AgentError::Sleigh)?
                .with_hot_isa(true);
            if let Some(ref target) = write_target
                && let Ok(encoded) = isa.to_bytes()
            {
                let _saved = crate::session_gate::write_gisa_atomic_no_symlink(target, &encoded);
            }
            isa
        };
        return Ok(Arc::new(compiled));
    }

    if !sandbox.is_secure()
        && let Some(xdg_dir) = crate::session::discover_xdg_specs_dir()
        && let Some(compiled) =
            crate::session::try_load_language_from_dir(&xdg_dir, lang_id, None, None)?
    {
        if let Some(ref target) = write_target
            && let Ok(encoded) = compiled.to_bytes()
        {
            let _saved = crate::session_gate::write_gisa_atomic_no_symlink(target, &encoded);
        }
        return Ok(Arc::new(compiled));
    }

    if crate::session::bundled_has_language(lang_id) {
        return crate::session::load_bundled_isa(lang_id, None);
    }

    match crate::session::resolve_or_autofetch_xdg_specs_for_lang(lang_id, sandbox) {
        Ok(Some(xdg_dir)) => {
            if let Some(compiled) =
                crate::session::try_load_language_from_dir(&xdg_dir, lang_id, None, None)?
            {
                if let Some(ref target) = write_target
                    && let Ok(encoded) = compiled.to_bytes()
                {
                    let _saved =
                        crate::session_gate::write_gisa_atomic_no_symlink(target, &encoded);
                }
                return Ok(Arc::new(compiled));
            }
            Err(AgentError::Sleigh(
                gndli_sleigh::SleighError::UnknownLanguage(lang_id.to_string()),
            ))
        }
        Ok(None) => {
            let reason = if sandbox.is_secure() {
                "automatic spec download is disabled in --secure mode; "
            } else if gndli_sleigh::is_spec_auto_fetch_disabled() {
                "automatic spec download is disabled (GONDELI_OFFLINE / GONDELI_NO_AUTO_FETCH); "
            } else {
                ""
            };
            Err(AgentError::NoIsaLoaded(format!(
                "cannot resolve world ISA `{lang_id}`: {reason}pass --isa-dir / sleigh_dir or set GONDELI_GHIDRA_SLA_DIR"
            )))
        }
        Err(detail) => Err(AgentError::NoIsaLoaded(format!(
            "cannot resolve world ISA `{lang_id}` ({detail}): pass --isa-dir / sleigh_dir or set GONDELI_GHIDRA_SLA_DIR"
        ))),
    }
}

pub(super) fn check_world_spec_sandbox(
    spec: &WorldSpec,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    if sandbox.is_secure()
        && spec
            .machines
            .iter()
            .any(|m| m.chips.iter().any(|c| c.use_jit))
    {
        sandbox.check_jit()?;
    }
    Ok(())
}

/// Parse a declarative JSON or TOML `WorldSpec` and construct a [`WorldRuntime`] using `cache`.
pub fn load_world_from_spec_with_cache(
    spec_text: &str,
    cache: &mut WorldIsaCache,
) -> Result<WorldRuntime, AgentError> {
    if spec_text.len() > MAX_WORLD_SPEC_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "world spec exceeds maximum size of {MAX_WORLD_SPEC_BYTES} bytes"
        )));
    }
    let spec = WorldSpec::from_str_auto(spec_text)?;
    check_world_spec_sandbox(&spec, cache.sandbox)?;
    let world = WorldRuntime::from_spec(&spec, |query| {
        cache
            .resolve(query)
            .map_err(|err| SysError::InvalidConfig(err.to_string()))
    })?;
    Ok(world)
}

/// Parse a declarative JSON or TOML `WorldSpec` and construct a [`WorldRuntime`] from optional
/// SLEIGH/ISA and `.gisa` cache directories.
pub fn load_world_from_spec_str(
    spec_text: &str,
    sleigh_dir: Option<&Path>,
    cache_dir: Option<&Path>,
) -> Result<WorldRuntime, AgentError> {
    let mut cache = WorldIsaCache::new(
        sleigh_dir.map(Path::to_path_buf),
        cache_dir.map(Path::to_path_buf),
    );
    load_world_from_spec_with_cache(spec_text, &mut cache)
}

/// Resolve a chip selector (`"0"`, `"ap0"`, etc.) against `machine`.
pub fn resolve_chip_id(machine: &Machine, raw: &str) -> Result<ChipId, AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidArgument(
            "chip identifier must not be empty".to_string(),
        ));
    }
    if let Ok(num) = trimmed.parse::<u16>() {
        let cid = ChipId(num);
        if machine.chip(cid).is_some() {
            return Ok(cid);
        }
        return Err(AgentError::NotFound {
            kind: "chip",
            id: trimmed.to_string(),
        });
    }
    for cid in machine.chip_ids() {
        if let Some(chip) = machine.chip(cid)
            && chip.name() == trimmed
        {
            return Ok(cid);
        }
    }
    Err(AgentError::NotFound {
        kind: "chip",
        id: trimmed.to_string(),
    })
}

/// Read the latest `VirtioGpu` RGBA framebuffer from `machine` (`ChipId(0)`) inside `world`, if any.
pub fn read_world_frame(
    world: &WorldRuntime,
    machine: &str,
) -> Result<Option<GpuFrame>, AgentError> {
    let m = world.machine(machine).ok_or_else(|| AgentError::NotFound {
        kind: "machine",
        id: machine.to_string(),
    })?;
    Ok(read_machine_virtio_gpu(m))
}

/// Read the latest `VirtioGpu` RGBA framebuffer from `(machine, chip)` inside `world`, if any.
pub fn read_world_chip_frame(
    world: &WorldRuntime,
    machine: &str,
    chip: ChipId,
) -> Result<Option<GpuFrame>, AgentError> {
    let m = world.machine(machine).ok_or_else(|| AgentError::NotFound {
        kind: "machine",
        id: machine.to_string(),
    })?;
    if m.chip(chip).is_none() {
        return Err(AgentError::NotFound {
            kind: "chip",
            id: chip.0.to_string(),
        });
    }
    Ok(read_chip_virtio_gpu(m, chip))
}

/// Atomically write binary snapshot bytes to `target`, checking [`SandboxMode`] and refusing
/// symlinks on `target` or any ancestor directory.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_world_file_atomic(
    target: &Path,
    data: &[u8],
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    sandbox.check_host_write("world.snapshot")?;
    let clean_target: PathBuf = target.components().collect();
    if let Ok(meta) = fs::symlink_metadata(&clean_target)
        && meta.file_type().is_symlink()
    {
        return Err(AgentError::InvalidArgument(format!(
            "refusing to write symlink snapshot path `{}`",
            target.display()
        )));
    }
    let _validated_target =
        crate::sandbox::validate_no_symlink_path(target, false).map_err(|err| match err {
            crate::sandbox::NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(format!(
                "refusing to write snapshot through symlink `{}`",
                p.display()
            )),
            crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => {
                AgentError::InvalidArgument(format!(
                    "refusing `..` after missing component in snapshot path `{}`",
                    p.display()
                ))
            }
            crate::sandbox::NoSymlinkPathError::NotADirectory(p) => {
                AgentError::InvalidArgument(format!(
                    "refusing to write snapshot through non-directory `{}`",
                    p.display()
                ))
            }
            crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
        })?;
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let resolved_parent = crate::sandbox::ensure_dir_no_symlink(parent, "world snapshot")?;
    let file_name = target.file_name().ok_or_else(|| {
        AgentError::InvalidArgument(format!(
            "snapshot path `{}` has no file name",
            target.display()
        ))
    })?;
    let resolved_target = resolved_parent.join(file_name);
    let stem = file_name.to_str().unwrap_or("world-snap");
    let pid = std::process::id();
    static SEQ: AtomicU64 = AtomicU64::new(0);
    for attempt in 0..4_096u32 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = resolved_parent.join(format!(".{stem}.tmp-{pid}-{seq}-{attempt}"));
        let mut oo = OpenOptions::new();
        oo.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            oo.mode(0o600);
        }
        match oo.open(&tmp) {
            Ok(mut file) => {
                let write_res = file.write_all(data).and_then(|()| file.sync_data());
                drop(file);
                if let Err(err) = write_res {
                    let _rm = fs::remove_file(&tmp);
                    return Err(AgentError::Io(err));
                }
                if let Ok(meta) = fs::symlink_metadata(&resolved_target)
                    && meta.file_type().is_symlink()
                {
                    let _rm = fs::remove_file(&tmp);
                    return Err(AgentError::InvalidArgument(format!(
                        "refusing to write symlink snapshot path `{}`",
                        target.display()
                    )));
                }
                if let Err(err) = fs::rename(&tmp, &resolved_target) {
                    let _rm = fs::remove_file(&tmp);
                    return Err(AgentError::Io(err));
                }
                if let Ok(dir_file) = File::open(&resolved_parent) {
                    let _sync = dir_file.sync_all();
                }
                return Ok(());
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(AgentError::Io(err)),
        }
    }
    Err(AgentError::InvalidArgument(
        "exhausted temporary filenames while writing world snapshot".to_string(),
    ))
}
