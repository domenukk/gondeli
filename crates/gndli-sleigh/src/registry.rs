//! Deterministic `.ldefs` language registry, host-side specification loader, and zero-I/O
//! in-memory loader for compiled-in (bundled) specification files.

use std::collections::BTreeMap;
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Component, Path, PathBuf};

use gndli_core::ArchId;

use crate::error::SleighError;
use crate::isa::{CompileConfig, CompiledIsa};
use crate::meta_xml::{parse_cspec, parse_ldefs, parse_pspec};
use crate::model::{CompilerRef, CompilerSpec, LanguageDef, ProcessorSpec};
use crate::overlay::SystemOverlaySpec;

/// Infers a coarse [`ArchId`] from a Ghidra [`LanguageDef`].
pub fn infer_arch_id(def: &LanguageDef) -> ArchId {
    let proc = def.processor.to_ascii_lowercase();
    match (proc.as_str(), def.size) {
        ("x86", 64) => ArchId::X86_64,
        ("x86", 32) => ArchId::X86,
        ("aarch64", _) => ArchId::Aarch64,
        ("arm", _) => ArchId::Arm,
        ("riscv", 64) => ArchId::Riscv64,
        ("riscv", 32) => ArchId::Riscv32,
        ("mips", 64) => ArchId::Mips64,
        ("mips", 32) => ArchId::Mips32,
        _ => {
            let hash = blake3::hash(def.id.as_bytes());
            let b = hash.as_bytes();
            ArchId::Custom(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
    }
}

/// Decode-mode options for loading a language via [`LanguageRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistryLoadOptions {
    /// Prefer a sibling precompiled `.sla` v4 file over `.slaspec` compilation.
    pub prefer_sla: bool,
    /// Skip constructing and storing display print pieces (P-Code only).
    pub exec_only: bool,
    /// Enable the verified `hot_isa` fast pre-decoder when supported for the ISA.
    pub enable_hot_isa: bool,
}

impl Default for RegistryLoadOptions {
    fn default() -> Self {
        Self {
            prefer_sla: true,
            exec_only: false,
            enable_hot_isa: false,
        }
    }
}

impl RegistryLoadOptions {
    /// Options for fast execution/lifting (`.sla` preferred, `exec_only`, `hot_isa` enabled).
    #[must_use]
    pub const fn fast_exec() -> Self {
        Self {
            prefer_sla: true,
            exec_only: true,
            enable_hot_isa: true,
        }
    }

    /// Options keeping full disassembly while enabling the verified `hot_isa` pre-decoder.
    #[must_use]
    pub const fn with_hot_isa() -> Self {
        Self {
            prefer_sla: true,
            exec_only: false,
            enable_hot_isa: true,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn sanitize_cache_component(label: &str, value: &str) -> Result<String, SleighError> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || value.contains("..")
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
    {
        return Err(SleighError::Cache(format!(
            "unsafe {label} `{value}` rejected for cache path"
        )));
    }
    Ok(value.replace(':', "_"))
}

#[cfg(not(target_arch = "wasm32"))]
fn join_safe_rel_path(base_dir: &Path, rel: &str, label: &str) -> Result<PathBuf, SleighError> {
    if rel.is_empty()
        || rel == "."
        || rel == ".."
        || rel.contains("..")
        || rel.contains('/')
        || rel.contains('\\')
        || rel.contains('\0')
    {
        return Err(SleighError::MissingSource(format!(
            "unsafe {label} path `{rel}` rejected in .ldefs"
        )));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(SleighError::MissingSource(format!(
            "absolute {label} path `{rel}` rejected in .ldefs"
        )));
    }
    let mut comps = rel_path.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(base_dir.join(rel_path)),
        _ => Err(SleighError::MissingSource(format!(
            "non-normal {label} path `{rel}` rejected in .ldefs"
        ))),
    }
}

/// Validates a forward-slash relative path naming a compiled-in specification file.
fn validate_in_memory_rel_path(rel: &str) -> Result<(), SleighError> {
    let unsafe_path = rel.is_empty()
        || rel.starts_with('/')
        || rel.contains('\\')
        || rel.contains('\0')
        || rel
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..");
    if unsafe_path {
        return Err(SleighError::MissingSource(format!(
            "unsafe in-memory specification path `{rel}` rejected"
        )));
    }
    Ok(())
}

/// Validates a single-component `.ldefs` file reference (`slafile`, `processorspec`, `spec`).
fn validate_ldefs_file_ref(rel: &str, label: &str) -> Result<(), SleighError> {
    if rel.is_empty()
        || rel == "."
        || rel.contains("..")
        || rel.contains('/')
        || rel.contains('\\')
        || rel.contains('\0')
    {
        return Err(SleighError::MissingSource(format!(
            "unsafe {label} path `{rel}` rejected in .ldefs"
        )));
    }
    Ok(())
}

/// Read-only compiled-in specification files keyed by forward-slash relative path.
#[derive(Clone, Default)]
struct InMemoryFiles(BTreeMap<&'static str, &'static [u8]>);

impl fmt::Debug for InMemoryFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryFiles")
            .field("files", &self.0.len())
            .finish()
    }
}

#[derive(Clone, Debug)]
struct RegisteredLanguage {
    def: LanguageDef,
    #[cfg(not(target_arch = "wasm32"))]
    base_dir: Option<PathBuf>,
    /// Directory prefix (inside [`LanguageRegistry::mem_files`]) of the in-memory `.ldefs` file.
    mem_dir: Option<&'static str>,
}

/// Deterministic catalog of `.ldefs` language definitions with an optional host spec loader
/// and an optional zero-I/O in-memory spec loader.
#[derive(Clone, Debug, Default)]
pub struct LanguageRegistry {
    entries: BTreeMap<String, RegisteredLanguage>,
    mem_files: InMemoryFiles,
}

/// Selects the `.cspec` compiler reference for `compiler_id` (or the first declared compiler).
fn select_compiler<'d>(
    def: &'d LanguageDef,
    compiler_id: Option<&str>,
) -> Result<Option<&'d CompilerRef>, SleighError> {
    match compiler_id {
        Some(cid) => def
            .compilers
            .iter()
            .find(|c| c.id == cid)
            .map(Some)
            .ok_or_else(|| SleighError::UnknownCompiler {
                language: def.id.clone(),
                compiler: cid.to_string(),
            }),
        None => Ok(def.compilers.first()),
    }
}

/// Builds the [`CompileConfig`] shared by the on-disk and in-memory language loaders.
fn language_compile_config(
    def: &LanguageDef,
    processor_spec: ProcessorSpec,
    compiler_spec: Option<CompilerSpec>,
    options: RegistryLoadOptions,
) -> CompileConfig {
    let arch = infer_arch_id(def);
    CompileConfig {
        language_id: def.id.clone(),
        arch: Some(arch),
        defines: BTreeMap::new(),
        processor_spec: Some(processor_spec),
        compiler_spec,
        overlay: Some(SystemOverlaySpec::default_overlay_for(arch)),
        endian_override: Some(def.endian),
        prefer_sla: options.prefer_sla,
        exec_only: options.exec_only,
        enable_hot_isa: options.enable_hot_isa,
    }
}

impl LanguageRegistry {
    /// Creates an empty language registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers all `<language>` entries from a `.ldefs` XML string.
    ///
    /// Returns the number of language definitions inserted.
    pub fn register_ldefs_xml(&mut self, xml: &str) -> Result<usize, SleighError> {
        let defs = parse_ldefs(xml)?;
        let count = defs.len();
        for def in defs {
            self.entries.insert(
                def.id.clone(),
                RegisteredLanguage {
                    def,
                    #[cfg(not(target_arch = "wasm32"))]
                    base_dir: None,
                    mem_dir: None,
                },
            );
        }
        Ok(count)
    }

    /// Registers all `<language>` entries from a `.ldefs` file on disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_ldefs_file(&mut self, path: &Path) -> Result<usize, SleighError> {
        let xml = fs::read_to_string(path)?;
        let defs = parse_ldefs(&xml)?;
        let base_dir = path.parent().map(Path::to_path_buf);
        let count = defs.len();
        for def in defs {
            self.entries.insert(
                def.id.clone(),
                RegisteredLanguage {
                    def,
                    base_dir: base_dir.clone(),
                    mem_dir: None,
                },
            );
        }
        Ok(count)
    }

    /// Scans a Ghidra `Processors/` directory (`<root>/<Proc>/data/languages/*.ldefs`)
    /// in deterministic lexicographical order.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn scan_processors_dir(&mut self, root: &Path) -> Result<usize, SleighError> {
        let mut proc_dirs = Vec::new();
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                proc_dirs.push(entry.path());
            }
        }
        proc_dirs.sort();

        let mut total = 0usize;
        for proc_dir in proc_dirs {
            let lang_dir = proc_dir.join("data").join("languages");
            if !lang_dir.is_dir() {
                continue;
            }
            let mut ldefs_files = Vec::new();
            for entry in fs::read_dir(&lang_dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("ldefs") {
                    ldefs_files.push(path);
                }
            }
            ldefs_files.sort();
            for ldefs in ldefs_files {
                total += self.register_ldefs_file(&ldefs)?;
            }
        }
        Ok(total)
    }

    /// Builds a registry from compiled-in, read-only specification files given as
    /// `(forward-slash relative path, bytes)` pairs laid out like Ghidra's `Processors/` tree
    /// (for example, `("x86/data/languages/x86.ldefs", ...)`).
    ///
    /// Performs zero filesystem I/O, so it works under read-only sandboxes and on `wasm32`.
    pub fn from_in_memory_files<I>(files: I) -> Result<Self, SleighError>
    where
        I: IntoIterator<Item = (&'static str, &'static [u8])>,
    {
        let mut reg = Self::new();
        let _count = reg.register_in_memory_files(files)?;
        Ok(reg)
    }

    /// Adds compiled-in specification files and registers every `<language>` from the `.ldefs`
    /// files among them (in lexicographical path order), returning the number registered.
    pub fn register_in_memory_files<I>(&mut self, files: I) -> Result<usize, SleighError>
    where
        I: IntoIterator<Item = (&'static str, &'static [u8])>,
    {
        let mut ldefs: Vec<(&'static str, &'static [u8])> = Vec::new();
        for (rel, bytes) in files {
            validate_in_memory_rel_path(rel)?;
            if rel.ends_with(".ldefs") {
                ldefs.push((rel, bytes));
            }
            let _prev = self.mem_files.0.insert(rel, bytes);
        }
        ldefs.sort_unstable_by_key(|(rel, _bytes)| *rel);
        let mut total = 0usize;
        for (rel, bytes) in ldefs {
            let xml = std::str::from_utf8(bytes).map_err(|err| {
                SleighError::MissingSource(format!("in-memory `{rel}` is not UTF-8: {err}"))
            })?;
            let dir = rel.rsplit_once('/').map_or("", |(prefix, _name)| prefix);
            let defs = parse_ldefs(xml)?;
            total += defs.len();
            for def in defs {
                let _prev = self.entries.insert(
                    def.id.clone(),
                    RegisteredLanguage {
                        def,
                        #[cfg(not(target_arch = "wasm32"))]
                        base_dir: None,
                        mem_dir: Some(dir),
                    },
                );
            }
        }
        Ok(total)
    }

    /// Returns `true` when `id` is registered from in-memory files that include its `.sla`.
    #[must_use]
    pub fn has_in_memory_sla(&self, id: &str) -> bool {
        self.entries.get(id).is_some_and(|reg| {
            reg.mem_dir.is_some_and(|dir| {
                self.in_memory_file(dir, &reg.def.sla_file, "slafile")
                    .is_ok()
            })
        })
    }

    fn in_memory_file(
        &self,
        dir: &str,
        rel: &str,
        label: &str,
    ) -> Result<&'static [u8], SleighError> {
        validate_ldefs_file_ref(rel, label)?;
        let key = if dir.is_empty() {
            rel.to_string()
        } else {
            format!("{dir}/{rel}")
        };
        self.mem_files.0.get(key.as_str()).copied().ok_or_else(|| {
            SleighError::MissingSource(format!("in-memory {label} `{key}` not found"))
        })
    }

    fn in_memory_text(
        &self,
        dir: &str,
        rel: &str,
        label: &str,
    ) -> Result<&'static str, SleighError> {
        let bytes = self.in_memory_file(dir, rel, label)?;
        std::str::from_utf8(bytes).map_err(|err| {
            SleighError::MissingSource(format!("in-memory {label} `{rel}` is not UTF-8: {err}"))
        })
    }

    /// Loads language `id` (with its `.pspec`, optional `.cspec` selected by `compiler_id` or the
    /// first declared compiler, and default [`SystemOverlaySpec`]) entirely from in-memory
    /// files registered via [`Self::register_in_memory_files`], decoding the precompiled `.sla`
    /// v4 bytes directly with zero filesystem I/O (`options.prefer_sla` is implied).
    pub fn load_in_memory_language(
        &self,
        id: &str,
        compiler_id: Option<&str>,
        options: RegistryLoadOptions,
    ) -> Result<CompiledIsa, SleighError> {
        let reg = self
            .entries
            .get(id)
            .ok_or_else(|| SleighError::UnknownLanguage(id.to_string()))?;
        let dir = reg.mem_dir.ok_or_else(|| {
            SleighError::MissingSource(format!(
                "language `{id}` was not registered from in-memory specification files"
            ))
        })?;
        let sla = self.in_memory_file(dir, &reg.def.sla_file, "slafile")?;
        let pspec_xml = self.in_memory_text(dir, &reg.def.processor_spec, "processorspec")?;
        let processor_spec = parse_pspec(pspec_xml)?;
        let compiler_spec = match select_compiler(&reg.def, compiler_id)? {
            Some(cref) => Some(parse_cspec(self.in_memory_text(dir, &cref.spec, "cspec")?)?),
            None => None,
        };
        let config = language_compile_config(
            &reg.def,
            processor_spec,
            compiler_spec,
            RegistryLoadOptions {
                prefer_sla: true,
                ..options
            },
        );
        let isa = CompiledIsa::from_sla_bytes(sla, config)?;
        // `.gisa` compiler-ID provenance is only recorded on host targets (cache writer).
        #[cfg(not(target_arch = "wasm32"))]
        let isa = isa.with_compiler_id(compiler_id);
        Ok(isa)
    }

    /// Returns the number of registered languages.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a language definition by exact Ghidra language ID.
    pub fn get(&self, id: &str) -> Option<&LanguageDef> {
        self.entries.get(id).map(|e| &e.def)
    }

    /// Iterates over all registered language definitions sorted by ID.
    pub fn list(&self) -> impl Iterator<Item = &LanguageDef> {
        self.entries.values().map(|e| &e.def)
    }

    /// Returns `true` when `id` is registered with a base directory containing its `.sla` file.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn has_sla_file(&self, id: &str) -> bool {
        let Some(reg) = self.entries.get(id) else {
            return false;
        };
        let Some(dir) = reg.base_dir.as_ref() else {
            return false;
        };
        match join_safe_rel_path(dir, &reg.def.sla_file, "slafile") {
            Ok(path) => path.is_file(),
            Err(_err) => false,
        }
    }

    /// Loads `(id, compiler_id)` from `cache_dir`, refreshing stale non-`.sla` v4 caches whenever
    /// a sibling `.sla` file exists under `sleigh_dir`. Writes cache files atomically via a
    /// sibling temporary file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_or_refresh_cached(
        sleigh_dir: &Path,
        cache_dir: &Path,
        id: &str,
        compiler_id: Option<&str>,
    ) -> Result<CompiledIsa, SleighError> {
        Self::load_or_refresh_cached_with_options(
            sleigh_dir,
            cache_dir,
            id,
            compiler_id,
            RegistryLoadOptions::default(),
        )
    }

    /// Loads `(id, compiler_id)` from `cache_dir` using explicit [`RegistryLoadOptions`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_or_refresh_cached_with_options(
        sleigh_dir: &Path,
        cache_dir: &Path,
        id: &str,
        compiler_id: Option<&str>,
        options: RegistryLoadOptions,
    ) -> Result<CompiledIsa, SleighError> {
        let cc_tag = compiler_id.unwrap_or("default");
        let safe_id = sanitize_cache_component("language id", id)?;
        let safe_cc = sanitize_cache_component("compiler id", cc_tag)?;
        let mode_sfx = if options.exec_only { "__exec" } else { "" };
        let cache_file = cache_dir.join(format!("{safe_id}__{safe_cc}{mode_sfx}.gndli-isa"));
        Self::load_or_refresh_cached_at_with_options(
            sleigh_dir,
            &cache_file,
            id,
            compiler_id,
            options,
        )
    }

    /// Loads `(id, compiler_id)` from an explicit `cache_file` path, refreshing stale non-`.sla`
    /// v4 caches whenever a sibling `.sla` file exists under `sleigh_dir`. Writes atomically via
    /// a sibling temporary file in `cache_file`'s parent directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_or_refresh_cached_at(
        sleigh_dir: &Path,
        cache_file: &Path,
        id: &str,
        compiler_id: Option<&str>,
    ) -> Result<CompiledIsa, SleighError> {
        Self::load_or_refresh_cached_at_with_options(
            sleigh_dir,
            cache_file,
            id,
            compiler_id,
            RegistryLoadOptions::default(),
        )
    }

    /// Loads `(id, compiler_id)` from an explicit `cache_file` path using [`RegistryLoadOptions`],
    /// rejecting/rebuilding blobs whose cached `language_id`, `compiler_id`, or `exec_only` mode
    /// does not match (or legacy `flags == 0` blobs lacking a recorded `compiler_id`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_or_refresh_cached_at_with_options(
        sleigh_dir: &Path,
        cache_file: &Path,
        id: &str,
        compiler_id: Option<&str>,
        options: RegistryLoadOptions,
    ) -> Result<CompiledIsa, SleighError> {
        let mut reg = Self::new();
        let mut scanned = false;
        match fs::read(cache_file) {
            Ok(bytes) => match CompiledIsa::from_bytes(&bytes) {
                Ok(isa)
                    if isa.info().language_id == id
                        && isa.is_exec_only() == options.exec_only
                        && isa.matches_cached_compiler_id(compiler_id)
                        && isa.backend_tag() == crate::sla_v4::SLA_V4_BACKEND_TAG =>
                {
                    if !crate::cache::is_current_cache_version(&bytes) {
                        try_upgrade_cache_atomic(cache_file, &isa)?;
                    }
                    return Ok(isa.with_hot_isa(options.enable_hot_isa));
                }
                Ok(isa)
                    if isa.info().language_id == id
                        && isa.is_exec_only() == options.exec_only
                        && isa.matches_cached_compiler_id(compiler_id) =>
                {
                    if !options.prefer_sla {
                        if !crate::cache::is_current_cache_version(&bytes) {
                            try_upgrade_cache_atomic(cache_file, &isa)?;
                        }
                        return Ok(isa.with_hot_isa(options.enable_hot_isa));
                    }
                    let _count = reg.scan_processors_dir(sleigh_dir)?;
                    scanned = true;
                    if !reg.has_sla_file(id) {
                        if !crate::cache::is_current_cache_version(&bytes) {
                            try_upgrade_cache_atomic(cache_file, &isa)?;
                        }
                        return Ok(isa.with_hot_isa(options.enable_hot_isa));
                    }
                }
                Ok(_mismatched) => {
                    // Cached language_id, compiler_id, or exec_only differs: fall through and rebuild.
                }
                Err(_decode_err) => {
                    // Corrupt or incompatible cache blob: fall through and rebuild from disk.
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(SleighError::Io(err)),
        }
        if !scanned {
            let _count = reg.scan_processors_dir(sleigh_dir)?;
        }
        let isa = reg.load_language_with_options(id, compiler_id, options)?;
        let blob = isa.to_bytes()?;
        write_cache_atomic(cache_file, &blob)?;
        Ok(isa)
    }

    /// Loads the registered language `id` along with its `.pspec`, optional `.cspec`
    /// (selected by `compiler_id`, or the first declared compiler when `None`), and default
    /// [`SystemOverlaySpec`]. Prefers a sibling precompiled `.sla` v4 file when present and
    /// falls back to compiling `.slaspec` otherwise.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_language(
        &self,
        id: &str,
        compiler_id: Option<&str>,
    ) -> Result<CompiledIsa, SleighError> {
        self.load_language_with_options(id, compiler_id, RegistryLoadOptions::default())
    }

    /// Loads the registered language `id`, controlling whether a sibling `.sla` v4 file is
    /// preferred over `.slaspec` compilation via `prefer_sla`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_language_with_config(
        &self,
        id: &str,
        compiler_id: Option<&str>,
        prefer_sla: bool,
    ) -> Result<CompiledIsa, SleighError> {
        self.load_language_with_options(
            id,
            compiler_id,
            RegistryLoadOptions {
                prefer_sla,
                ..RegistryLoadOptions::default()
            },
        )
    }

    /// Loads the registered language `id` using explicit [`RegistryLoadOptions`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_language_with_options(
        &self,
        id: &str,
        compiler_id: Option<&str>,
        options: RegistryLoadOptions,
    ) -> Result<CompiledIsa, SleighError> {
        let reg = self
            .entries
            .get(id)
            .ok_or_else(|| SleighError::UnknownLanguage(id.to_string()))?;
        if reg.base_dir.is_none() && reg.mem_dir.is_some() {
            return self.load_in_memory_language(id, compiler_id, options);
        }
        let base_dir = reg.base_dir.as_ref().ok_or_else(|| {
            SleighError::MissingSource(format!(
                "language `{id}` was registered from XML without a base directory"
            ))
        })?;

        let sla_path = join_safe_rel_path(base_dir, &reg.def.sla_file, "slafile")?;
        let slaspec_rel = reg.def.slaspec_file();
        let slaspec_path = join_safe_rel_path(base_dir, &slaspec_rel, "slaspec")?;
        let pspec_path = join_safe_rel_path(base_dir, &reg.def.processor_spec, "processorspec")?;
        let pspec_xml = fs::read_to_string(&pspec_path)?;
        let processor_spec = parse_pspec(&pspec_xml)?;

        let compiler_spec = match select_compiler(&reg.def, compiler_id)? {
            Some(cref) => {
                let cspec_path = join_safe_rel_path(base_dir, &cref.spec, "cspec")?;
                let cspec_xml = fs::read_to_string(cspec_path)?;
                Some(parse_cspec(&cspec_xml)?)
            }
            None => None,
        };

        let config = language_compile_config(&reg.def, processor_spec, compiler_spec, options);
        if config.prefer_sla && sla_path.is_file() {
            match CompiledIsa::from_sla_path(&sla_path, config.clone()) {
                Ok(isa) => return Ok(isa.with_compiler_id(compiler_id)),
                Err(err) if !slaspec_path.is_file() => return Err(err),
                Err(_sla_err) => {}
            }
        }
        CompiledIsa::from_slaspec_path(&slaspec_path, config)
            .map(|isa| isa.with_compiler_id(compiler_id))
    }
}

/// Upgrades an already-validated legacy `.gisa` v2 cache file to the current format
/// in place, leaving symlinked cache paths and read-only/full filesystems undisturbed
/// instead of failing a warm hit.
#[cfg(not(target_arch = "wasm32"))]
fn try_upgrade_cache_atomic(cache_file: &Path, isa: &CompiledIsa) -> Result<(), SleighError> {
    if fs::symlink_metadata(cache_file).is_ok_and(|m| m.file_type().is_symlink()) {
        return Ok(());
    }
    let blob = isa.to_bytes()?;
    match write_cache_atomic(cache_file, &blob) {
        Ok(()) => Ok(()),
        Err(SleighError::Io(err))
            if matches!(
                err.kind(),
                std::io::ErrorKind::PermissionDenied
                    | std::io::ErrorKind::ReadOnlyFilesystem
                    | std::io::ErrorKind::StorageFull
            ) =>
        {
            Ok(())
        }
        Err(err) => Err(err),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_cache_atomic(cache_file: &Path, blob: &[u8]) -> Result<(), SleighError> {
    use std::io::Write;
    const MAX_TMP_ATTEMPTS: u32 = 16;
    let parent = cache_file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    static NEXT_TMP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let stem = cache_file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("isa_cache");
    let mut created = None;
    for _ in 0..MAX_TMP_ATTEMPTS {
        let seq = NEXT_TMP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cand = parent.join(format!(".{stem}.{}.{seq}.tmp", std::process::id()));
        // `create_new(true)` passes `O_CREAT | O_EXCL` so pre-existing symlinks are never followed.
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(file) => {
                created = Some((cand, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(SleighError::Io(err)),
        }
    }
    let Some((tmp_file, mut file)) = created else {
        return Err(SleighError::Cache(
            "failed to allocate unique temporary cache file".to_string(),
        ));
    };
    if let Err(err) = file.write_all(blob).and_then(|()| file.sync_data()) {
        drop(file);
        let _cleanup = fs::remove_file(&tmp_file);
        return Err(SleighError::Io(err));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp_file, cache_file) {
        let _cleanup = fs::remove_file(&tmp_file);
        return Err(SleighError::Io(err));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEM_LDEFS: &str = r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="default" version="1.0"
            slafile="tiny.sla" processorspec="tiny.pspec" id="tiny:LE:32:default">
    <description>Tiny</description>
    <compiler name="default" spec="tiny.cspec" id="default"/>
  </language>
</language_definitions>"#;
    const MEM_PSPEC: &str = r#"<processor_spec><programcounter register="pc"/></processor_spec>"#;

    #[test]
    fn in_memory_registry_validates_paths_and_reports_missing_files() {
        assert!(LanguageRegistry::from_in_memory_files([("../escape.ldefs", &b""[..])]).is_err());
        assert!(LanguageRegistry::from_in_memory_files([("/abs/x.ldefs", &b""[..])]).is_err());
        assert!(LanguageRegistry::from_in_memory_files([("a//b.ldefs", &b""[..])]).is_err());

        let reg = LanguageRegistry::from_in_memory_files([
            ("tiny/data/languages/tiny.ldefs", MEM_LDEFS.as_bytes()),
            ("tiny/data/languages/tiny.pspec", MEM_PSPEC.as_bytes()),
        ])
        .expect("register in-memory ldefs");
        assert_eq!(reg.len(), 1);
        assert!(!reg.has_in_memory_sla("tiny:LE:32:default"));
        assert!(format!("{reg:?}").contains("files: 2"));
        let opts = RegistryLoadOptions::default();
        assert!(matches!(
            reg.load_in_memory_language("tiny:LE:32:default", None, opts),
            Err(SleighError::MissingSource(msg)) if msg.contains("tiny/data/languages/tiny.sla")
        ));
        assert!(matches!(
            reg.load_in_memory_language("nope:LE:32:default", None, opts),
            Err(SleighError::UnknownLanguage(_))
        ));
        assert!(matches!(
            reg.load_in_memory_language("tiny:LE:32:default", Some("msvc"), opts),
            Err(SleighError::MissingSource(_) | SleighError::UnknownCompiler { .. })
        ));

        let with_sla = LanguageRegistry::from_in_memory_files([
            ("tiny/data/languages/tiny.ldefs", MEM_LDEFS.as_bytes()),
            ("tiny/data/languages/tiny.pspec", MEM_PSPEC.as_bytes()),
            ("tiny/data/languages/tiny.cspec", &b"<compiler_spec/>"[..]),
            ("tiny/data/languages/tiny.sla", &b"sla\x03not_v4"[..]),
        ])
        .expect("register with sla");
        assert!(with_sla.has_in_memory_sla("tiny:LE:32:default"));
        #[cfg(not(target_arch = "wasm32"))]
        assert!(with_sla.load_language("tiny:LE:32:default", None).is_err());
        assert!(
            with_sla
                .load_in_memory_language("tiny:LE:32:default", None, opts)
                .is_err()
        );
    }

    #[test]
    fn corrupt_sibling_sla_falls_back_to_slaspec_when_present() {
        let dir = std::env::temp_dir().join(format!(
            "gndli_sleigh_reg_fallback_{}_{}",
            std::process::id(),
            0x71a3u32
        ));
        let _rm = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(
            dir.join("tiny.ldefs"),
            r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="default" version="1.0"
            slafile="tiny.sla" processorspec="tiny.pspec" id="tiny:LE:32:default">
    <description>Tiny</description>
  </language>
</language_definitions>"#,
        )
        .expect("write ldefs");
        fs::write(
            dir.join("tiny.pspec"),
            r#"<processor_spec><programcounter register="pc"/></processor_spec>"#,
        )
        .expect("write pspec");
        let slaspec_path = dir.join("tiny.slaspec");
        fs::write(
            &slaspec_path,
            "define endian=little;\ndefine alignment=1;\ndefine space ram type=ram_space size=4 default;\ndefine space register type=register_space size=4;\ndefine register offset=0 size=4 [ pc r0 ];\ndefine token op(8) opc=(0,7);\n:nop is opc=0x00 { }\n",
        )
        .expect("write slaspec");
        // Write an invalid v3-header `.sla` sibling; prefer_sla=true must fall back to `.slaspec`.
        fs::write(dir.join("tiny.sla"), b"sla\x03not_v4").expect("write bad sla");

        let mut reg = LanguageRegistry::new();
        assert_eq!(
            reg.register_ldefs_file(&dir.join("tiny.ldefs"))
                .expect("register"),
            1
        );
        let isa = reg
            .load_language("tiny:LE:32:default", None)
            .expect("fallback to slaspec");
        assert_eq!(isa.info().language_id, "tiny:LE:32:default");
        assert!(reg.has_sla_file("tiny:LE:32:default"));
        assert_ne!(isa.backend_tag(), crate::sla_v4::SLA_V4_BACKEND_TAG);

        // Without `.slaspec`, loading must return the `.sla` parse error.
        fs::remove_file(&slaspec_path).expect("remove slaspec");
        assert!(reg.load_language("tiny:LE:32:default", None).is_err());

        let _cleanup = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_or_refresh_cached_roundtrips_and_rebuilds_corrupt_blob() {
        let root = std::env::temp_dir().join(format!(
            "gndli_sleigh_reg_cache_{}_{}",
            std::process::id(),
            0x91c5u32
        ));
        let _rm = fs::remove_dir_all(&root);
        let lang_dir = root
            .join("procs")
            .join("tiny")
            .join("data")
            .join("languages");
        let cache_dir = root.join("cache");
        fs::create_dir_all(&lang_dir).expect("mkdir lang");
        fs::write(
            lang_dir.join("tiny.ldefs"),
            r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="default" version="1.0"
            slafile="tiny.sla" processorspec="tiny.pspec" id="tiny:LE:32:default">
    <description>Tiny</description>
  </language>
</language_definitions>"#,
        )
        .expect("write ldefs");
        fs::write(
            lang_dir.join("tiny.pspec"),
            r#"<processor_spec><programcounter register="pc"/></processor_spec>"#,
        )
        .expect("write pspec");
        fs::write(
            lang_dir.join("tiny.slaspec"),
            "define endian=little;\ndefine alignment=1;\ndefine space ram type=ram_space size=4 default;\ndefine space register type=register_space size=4;\ndefine register offset=0 size=4 [ pc r0 ];\ndefine token op(8) opc=(0,7);\n:nop is opc=0x00 { }\n",
        )
        .expect("write slaspec");

        let procs = root.join("procs");
        let first = LanguageRegistry::load_or_refresh_cached(
            &procs,
            &cache_dir,
            "tiny:LE:32:default",
            None,
        )
        .expect("cold load");
        let cached_path = cache_dir.join("tiny_LE_32_default__default.gndli-isa");
        assert!(cached_path.is_file());

        // Warm hit without sibling `.sla` preserves the cached ISA without recompiling.
        let second = LanguageRegistry::load_or_refresh_cached(
            &procs,
            &cache_dir,
            "tiny:LE:32:default",
            None,
        )
        .expect("warm load");
        assert_eq!(first.spec_digest(), second.spec_digest());
        assert_eq!(first.backend_tag(), second.backend_tag());

        // Corrupt cache blob is rebuilt cleanly.
        fs::write(&cached_path, b"corrupt").expect("corrupt cache");
        let rebuilt = LanguageRegistry::load_or_refresh_cached(
            &procs,
            &cache_dir,
            "tiny:LE:32:default",
            None,
        )
        .expect("rebuild");
        assert_eq!(first.spec_digest(), rebuilt.spec_digest());

        let _cleanup = fs::remove_dir_all(&root);
    }
}
