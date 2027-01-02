// SPDX-License-Identifier: MIT OR Apache-2.0
//! User-mode ELF/PE/Mach-O loading, canonical Safe Mode enforcement, in-memory CoW VFS rootfs,
//! mock networking, bounded resource limits, and sandboxed Lua guest hooks for [`FfiEmulator`].

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
#[cfg(feature = "lua")]
use std::time::{Duration, Instant};

use gndli_agent::gndli_emu::{
    CowVfs, DEFAULT_STACK_TOP, DarwinExecRequest, DarwinUserEnv, ElfAuxvInfo, ElfExecRequest,
    EmuExit, HostFsMode, HostFsPolicy, LinuxNetMode, LinuxUserConfig, LinuxUserEnv, PagePerm,
    SharedSyscallHook, UntrustedLimits, Win32ExecRequest, Win32UserEnv, is_macho_image,
    is_pe_image, load_rootfs_tar, load_rootfs_tar_path,
};
use gndli_agent::gndli_lift::{
    apply_context_paints, normalize_arm_interwork, tmode_mask_and_value,
};
use gndli_agent::gndli_loader::{LoadOptions, load_bytes};
#[cfg(feature = "lua")]
use gndli_agent::lua_bridge::{
    DEFAULT_SECURE_LUA_FUEL, HookRunOutcome, LoadedLuaScript, LuaCodeInjector, LuaEngine,
    LuaHookRegistry, LuaIoMode, MAX_SECURE_LUA_FUEL,
};
use gndli_agent::{SandboxMode, decode_hex, encode_hex};
use gndli_core::{Address, ArchId, Perms};

use crate::dto::{
    FfiLinuxStdioReport, FfiLoadElfOptions, FfiLoadElfReport, FfiSafeModeOptions, encode_dto,
    parse_opt_dto, parse_req_dto,
};
use crate::emu::{FfiEmulator, FfiMemCapture, FfiUserEnv};
use crate::error::FfiError;

/// Default user-mode Linux stack size (`2 MiB`).
const DEFAULT_LINUX_STACK_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum Linux stack size accepted via `opts_json` (`64 MiB`).
const MAX_LINUX_STACK_BYTES: u64 = 64 * 1024 * 1024;

/// Hard guest RAM ceiling in MiB permitted under FFI `safe_mode = true` (`512 MiB`).
const HARD_SAFE_RAM_MB: u64 = 512;

/// Hard in-memory CoW VFS ceiling in MiB permitted under FFI `safe_mode = true` (`256 MiB`).
const HARD_SAFE_VFS_MB: u64 = 256;

/// Hard instruction step ceiling permitted under FFI `safe_mode = true` (`500_000_000`).
const HARD_SAFE_STEPS: u64 = 500_000_000;

/// Hard wall-clock timeout ceiling in ms permitted under FFI `safe_mode = true` (`300s`).
const HARD_SAFE_TIMEOUT_MS: u64 = 300_000;

/// Hard open FD ceiling permitted under FFI `safe_mode = true` (`512`).
const HARD_SAFE_FDS: usize = 512;

/// Hard process/thread ceiling permitted under FFI `safe_mode = true` (`64`).
const HARD_SAFE_PROCS: usize = 64;

/// Hard captured output byte ceiling permitted under FFI `safe_mode = true` (`64 MiB`).
const HARD_SAFE_OUTPUT_BYTES: usize = 64 * 1024 * 1024;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const MAX_FFI_SYSCALL_TRACE: usize = 4_096;

#[cfg(feature = "lua")]
const LUA_HOOK_SLICE_INSNS: u64 = 16_384;

/// Persistent safe-mode and untrusted execution configuration owned by [`FfiEmulator`].
pub(crate) struct FfiSafeModeState {
    pub(crate) safe_mode: bool,
    pub(crate) rootfs_path: Option<PathBuf>,
    pub(crate) rootfs_tar: Option<Vec<u8>>,
    pub(crate) net_mode: LinuxNetMode,
    pub(crate) host_fs: bool,
    pub(crate) sysroot: Option<PathBuf>,
    pub(crate) limits: UntrustedLimits,
    pub(crate) lua_script: Option<String>,
    pub(crate) lua_fuel: Option<u64>,
    pub(crate) lua_memfs: bool,
    #[cfg(feature = "lua")]
    pub(crate) lua_engine: Option<Arc<LuaEngine>>,
    #[cfg(feature = "lua")]
    pub(crate) lua_hook_registry: Option<LuaHookRegistry>,
    #[cfg(feature = "lua")]
    pub(crate) lua_syscall_hook: Option<SharedSyscallHook>,
}

impl FfiSafeModeState {
    pub(crate) fn for_sandbox(sandbox: SandboxMode) -> Self {
        let safe = sandbox.is_secure();
        Self {
            safe_mode: safe,
            rootfs_path: None,
            rootfs_tar: None,
            net_mode: LinuxNetMode::Disabled,
            host_fs: false,
            sysroot: None,
            limits: if safe {
                UntrustedLimits::secure_default()
            } else {
                UntrustedLimits::default()
            },
            lua_script: None,
            lua_fuel: None,
            lua_memfs: false,
            #[cfg(feature = "lua")]
            lua_engine: None,
            #[cfg(feature = "lua")]
            lua_hook_registry: None,
            #[cfg(feature = "lua")]
            lua_syscall_hook: None,
        }
    }

    pub(crate) fn drain_lua_output(&self) -> Result<Option<String>, FfiError> {
        #[cfg(feature = "lua")]
        {
            let Some(eng) = self.lua_engine.as_ref() else {
                return Ok(None);
            };
            let text = eng
                .take_output()
                .map_err(|err| FfiError::runtime_error(format!("Lua output drain: {err}")))?;
            Ok(Some(text))
        }
        #[cfg(not(feature = "lua"))]
        {
            Ok(None)
        }
    }
}

struct UserLoadOpts {
    argv: Vec<String>,
    envp: Vec<String>,
    stdin: Vec<u8>,
}

fn arches_compatible(elf_arch: ArchId, emu_arch: ArchId) -> bool {
    elf_arch == emu_arch
        || matches!(
            (elf_arch, emu_arch),
            (ArchId::Arm, ArchId::Thumb) | (ArchId::Thumb, ArchId::Arm)
        )
}

fn has_pt_interp(data: &[u8]) -> bool {
    const PT_INTERP: u32 = 3;
    if data.len() < 64 || &data[0..4] != b"\x7fELF" {
        return false;
    }
    let is_64 = data[4] == 2;
    let is_le = data[5] == 1;
    let read_u16 = |off: usize| -> Option<u16> {
        let slice = data.get(off..off + 2)?;
        let b: [u8; 2] = match slice.try_into() {
            Ok(arr) => arr,
            Err(_len) => return None,
        };
        Some(if is_le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let slice = data.get(off..off + 4)?;
        let b: [u8; 4] = match slice.try_into() {
            Ok(arr) => arr,
            Err(_len) => return None,
        };
        Some(if is_le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let read_u64 = |off: usize| -> Option<u64> {
        let slice = data.get(off..off + 8)?;
        let b: [u8; 8] = match slice.try_into() {
            Ok(arr) => arr,
            Err(_len) => return None,
        };
        Some(if is_le {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        })
    };
    let (phoff, phentsize, phnum) = if is_64 {
        let Some(po) = read_u64(32) else {
            return false;
        };
        let Some(pe) = read_u16(54) else {
            return false;
        };
        let Some(pn) = read_u16(56) else {
            return false;
        };
        (po as usize, usize::from(pe), usize::from(pn))
    } else {
        let Some(po) = read_u32(28) else {
            return false;
        };
        let Some(pe) = read_u16(42) else {
            return false;
        };
        let Some(pn) = read_u16(44) else {
            return false;
        };
        (po as usize, usize::from(pe), usize::from(pn))
    };
    if phentsize < 4 || phnum > 256 {
        return false;
    }
    for i in 0..phnum {
        let Some(off) = phoff.checked_add(i.saturating_mul(phentsize)) else {
            return false;
        };
        if read_u32(off) == Some(PT_INTERP) {
            return true;
        }
    }
    false
}

#[cfg(feature = "lua")]
fn load_ffi_lua_script(
    source: &str,
    fuel: Option<u64>,
    memfs: bool,
    sandbox: SandboxMode,
) -> Result<LoadedLuaScript, FfiError> {
    let eff_fuel = match fuel {
        Some(0) => return Err(FfiError::invalid_arg("lua_fuel must be > 0")),
        Some(f) if sandbox.is_secure() => f.min(MAX_SECURE_LUA_FUEL),
        Some(f) => f,
        None => DEFAULT_SECURE_LUA_FUEL,
    };
    let io_mode = if memfs {
        LuaIoMode::Memory
    } else {
        LuaIoMode::Sandboxed
    };
    LoadedLuaScript::from_source_with_io(
        Some("<ffi-lua>".to_string()),
        source.to_string(),
        eff_fuel,
        io_mode,
        sandbox,
        false,
    )
    .map_err(|err| FfiError::invalid_arg(format!("lua_script rejected: {err}")))
}

impl FfiEmulator {
    /// Configure canonical safe-mode, rootfs, networking, resource limits, and Lua hooks.
    pub(crate) fn set_safe_mode_json(&mut self, opts_json: &str) -> Result<(), FfiError> {
        let opts: FfiSafeModeOptions = parse_req_dto(opts_json, "opts_json")?;
        self.apply_safe_mode_options(&opts)
    }

    /// Validate and merge safe-mode options monotonically into `self.safe_cfg`.
    pub(crate) fn apply_safe_mode_options(
        &mut self,
        opts: &FfiSafeModeOptions,
    ) -> Result<(), FfiError> {
        if let Some(req_safe) = opts.safe_mode {
            if self.safe_cfg.safe_mode && !req_safe {
                return Err(FfiError::invalid_arg(
                    "sandbox violation: cannot downgrade safe_mode from true to false",
                ));
            }
            if req_safe && !self.safe_cfg.safe_mode {
                self.safe_cfg.safe_mode = true;
                self.sandbox = SandboxMode::Secure;
                let defaults = UntrustedLimits::secure_default();
                self.safe_cfg.limits.max_steps =
                    self.safe_cfg.limits.max_steps.or(defaults.max_steps);
                self.safe_cfg.limits.timeout_ms =
                    self.safe_cfg.limits.timeout_ms.or(defaults.timeout_ms);
                self.safe_cfg.limits.max_ram_bytes = self
                    .safe_cfg
                    .limits
                    .max_ram_bytes
                    .or(defaults.max_ram_bytes);
                self.safe_cfg.limits.max_vfs_bytes = self
                    .safe_cfg
                    .limits
                    .max_vfs_bytes
                    .min(defaults.max_vfs_bytes);
                self.safe_cfg.limits.max_fds = self.safe_cfg.limits.max_fds.min(defaults.max_fds);
                self.safe_cfg.limits.max_procs =
                    self.safe_cfg.limits.max_procs.min(defaults.max_procs);
                self.safe_cfg.limits.max_output_bytes = self
                    .safe_cfg
                    .limits
                    .max_output_bytes
                    .min(defaults.max_output_bytes);
                self.safe_cfg.limits.deterministic = true;
                self.safe_cfg.limits.scrub_env = true;
            }
        }
        if self.safe_cfg.safe_mode && self.use_jit {
            return Err(FfiError::invalid_arg(
                "sandbox violation: JIT execution is forbidden in safe_mode",
            ));
        }

        if let Some(ref net_raw) = opts.net_mode {
            let parsed = LinuxNetMode::parse(net_raw).map_err(|err| {
                FfiError::invalid_arg(format!(
                    "invalid net_mode `{net_raw}` ({err}; expected none, mock, or host)"
                ))
            })?;
            if self.safe_cfg.safe_mode && !parsed.is_safe_mode_allowed() {
                return Err(FfiError::invalid_arg(
                    "sandbox violation: host networking (net_mode=\"host\") is forbidden in safe_mode; use \"none\" or \"mock\"",
                ));
            }
            self.safe_cfg.net_mode = parsed;
        } else if self.safe_cfg.safe_mode && !self.safe_cfg.net_mode.is_safe_mode_allowed() {
            return Err(FfiError::invalid_arg(
                "sandbox violation: host networking is forbidden in safe_mode",
            ));
        }

        if let Some(hfs) = opts.host_fs {
            if hfs && self.safe_cfg.safe_mode {
                return Err(FfiError::invalid_arg(
                    "sandbox violation: host_fs is forbidden in safe_mode",
                ));
            }
            self.safe_cfg.host_fs = hfs;
        }
        if let Some(ref sr) = opts.sysroot {
            if self.safe_cfg.safe_mode {
                return Err(FfiError::invalid_arg(
                    "sandbox violation: sysroot host filesystem access is forbidden in safe_mode; use rootfs tarball",
                ));
            }
            if sr.trim().is_empty() {
                return Err(FfiError::invalid_arg("sysroot must not be empty"));
            }
            self.safe_cfg.sysroot = Some(PathBuf::from(sr));
        }
        if self.safe_cfg.safe_mode && (self.safe_cfg.host_fs || self.safe_cfg.sysroot.is_some()) {
            return Err(FfiError::invalid_arg(
                "sandbox violation: host filesystem access is forbidden in safe_mode",
            ));
        }

        if opts.rootfs.is_some() && opts.rootfs_tar_hex.is_some() {
            return Err(FfiError::invalid_arg(
                "specify at most one of `rootfs` or `rootfs_tar_hex`",
            ));
        }
        if let Some(ref rp) = opts.rootfs {
            if rp.trim().is_empty() {
                return Err(FfiError::invalid_arg("rootfs path must not be empty"));
            }
            let p = PathBuf::from(rp);
            self.sandbox
                .check_regular_input(&p)
                .map_err(|err| FfiError::invalid_arg(format!("rootfs `{rp}`: {err}")))?;
            self.safe_cfg.rootfs_path = Some(p);
            self.safe_cfg.rootfs_tar = None;
        }
        if let Some(ref hex) = opts.rootfs_tar_hex {
            let bytes = decode_hex(hex)
                .map_err(|err| FfiError::parse_error(format!("invalid rootfs_tar_hex: {err}")))?;
            self.safe_cfg.rootfs_tar = Some(bytes);
            self.safe_cfg.rootfs_path = None;
        }

        if let Some(steps) = opts.max_steps {
            if steps == 0 {
                return Err(FfiError::invalid_arg("max_steps must be > 0"));
            }
            if self.safe_cfg.safe_mode && steps > HARD_SAFE_STEPS {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: max_steps {steps} exceeds safe_mode ceiling of {HARD_SAFE_STEPS}"
                )));
            }
            self.safe_cfg.limits.max_steps = Some(steps);
        }
        if let Some(ms) = opts.timeout_ms {
            if ms == 0 {
                return Err(FfiError::invalid_arg("timeout_ms must be > 0"));
            }
            if self.safe_cfg.safe_mode && ms > HARD_SAFE_TIMEOUT_MS {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: timeout_ms {ms} exceeds safe_mode ceiling of {HARD_SAFE_TIMEOUT_MS} ms"
                )));
            }
            self.safe_cfg.limits.timeout_ms = Some(ms);
        }
        if let Some(ram_mb) = opts.max_ram_mb {
            if ram_mb == 0 {
                return Err(FfiError::invalid_arg("max_ram_mb must be > 0"));
            }
            if self.safe_cfg.safe_mode && ram_mb > HARD_SAFE_RAM_MB {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: max_ram_mb {ram_mb} exceeds safe_mode ceiling of {HARD_SAFE_RAM_MB} MiB"
                )));
            }
            let cap_bytes = ram_mb.saturating_mul(BYTES_PER_MIB);
            let mapped_bytes = (self.emu.mmu().mapped_page_count() as u64).saturating_mul(4096);
            if self.user_env.is_some() && mapped_bytes > cap_bytes {
                return Err(FfiError::invalid_arg(format!(
                    "max_ram_mb ({ram_mb} MiB = {cap_bytes} bytes) is smaller than already-mapped guest memory ({mapped_bytes} bytes)"
                )));
            }
            self.safe_cfg.limits.max_ram_bytes = Some(cap_bytes);
        }
        if let Some(vfs_mb) = opts.max_vfs_mb {
            if vfs_mb == 0 {
                return Err(FfiError::invalid_arg("max_vfs_mb must be > 0"));
            }
            if self.safe_cfg.safe_mode && vfs_mb > HARD_SAFE_VFS_MB {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: max_vfs_mb {vfs_mb} exceeds safe_mode ceiling of {HARD_SAFE_VFS_MB} MiB"
                )));
            }
            self.safe_cfg.limits.max_vfs_bytes =
                usize::try_from(vfs_mb.saturating_mul(BYTES_PER_MIB))
                    .map_err(|_ov| FfiError::invalid_arg("max_vfs_mb exceeds usize"))?;
        }
        if let Some(fds) = opts.max_fds {
            if fds == 0 {
                return Err(FfiError::invalid_arg("max_fds must be > 0"));
            }
            if self.safe_cfg.safe_mode && fds > HARD_SAFE_FDS {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: max_fds {fds} exceeds safe_mode ceiling of {HARD_SAFE_FDS}"
                )));
            }
            self.safe_cfg.limits.max_fds = fds;
        }
        if let Some(procs) = opts.max_procs {
            if procs == 0 {
                return Err(FfiError::invalid_arg("max_procs must be > 0"));
            }
            if self.safe_cfg.safe_mode && procs > HARD_SAFE_PROCS {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: max_procs {procs} exceeds safe_mode ceiling of {HARD_SAFE_PROCS}"
                )));
            }
            self.safe_cfg.limits.max_procs = procs;
        }
        if let Some(out_bytes) = opts.max_output_bytes {
            if out_bytes == 0 {
                return Err(FfiError::invalid_arg("max_output_bytes must be > 0"));
            }
            if self.safe_cfg.safe_mode && out_bytes > HARD_SAFE_OUTPUT_BYTES {
                return Err(FfiError::invalid_arg(format!(
                    "sandbox violation: max_output_bytes {out_bytes} exceeds safe_mode ceiling of {HARD_SAFE_OUTPUT_BYTES}"
                )));
            }
            self.safe_cfg.limits.max_output_bytes = out_bytes;
        }
        if let Some(det) = opts.deterministic {
            self.safe_cfg.limits.deterministic = if self.safe_cfg.safe_mode { true } else { det };
        }
        if let Some(clear) = opts.clear_env {
            self.safe_cfg.limits.scrub_env = if self.safe_cfg.safe_mode { true } else { clear };
        }
        if let Some(fuel) = opts.lua_fuel {
            if fuel == 0 {
                return Err(FfiError::invalid_arg("lua_fuel must be > 0"));
            }
            self.safe_cfg.lua_fuel = Some(fuel);
        }
        if let Some(memfs) = opts.lua_memfs {
            self.safe_cfg.lua_memfs = memfs;
        }
        if let Some(ref src) = opts.lua_script {
            #[cfg(feature = "lua")]
            {
                let loaded = load_ffi_lua_script(
                    src,
                    self.safe_cfg.lua_fuel,
                    self.safe_cfg.lua_memfs,
                    self.sandbox,
                )?;
                let hook = self.install_loaded_lua(loaded)?;
                self.safe_cfg.lua_syscall_hook = hook;
            }
            #[cfg(not(feature = "lua"))]
            {
                let _unused = src;
                return Err(FfiError::invalid_arg(
                    "lua_script requires building `gndli-ffi` with `--features lua`",
                ));
            }
            self.safe_cfg.lua_script = Some(src.clone());
        }
        if let Some(FfiUserEnv::Linux(ref env_arc)) = self.user_env {
            let mut linux = env_arc
                .lock()
                .map_err(|_p| FfiError::panic_error("linux env lock poisoned"))?;
            linux.set_limits(self.safe_cfg.limits);
            linux
                .set_net_mode(self.safe_cfg.net_mode)
                .map_err(|err| FfiError::invalid_arg(format!("net_mode: {err}")))?;
            #[cfg(feature = "lua")]
            if opts.lua_script.is_some() {
                linux.set_syscall_hook(self.safe_cfg.lua_syscall_hook.clone());
            }
            if opts.timeout_ms.is_some() {
                linux.start_deadline();
            }
        }
        Ok(())
    }

    #[cfg(feature = "lua")]
    fn install_loaded_lua(
        &mut self,
        loaded: LoadedLuaScript,
    ) -> Result<Option<SharedSyscallHook>, FfiError> {
        let engine = Arc::clone(loaded.engine());
        let bridge = loaded
            .build_guest_hook_bridge()
            .map_err(|err| FfiError::runtime_error(format!("Lua guest bridge: {err}")))?;
        let syscall_hook = bridge
            .has_syscall_or_net_hooks()
            .then(|| bridge.into_shared_hook());
        let registry = loaded
            .build_hook_registry()
            .map_err(|err| FfiError::runtime_error(format!("Lua hook registry: {err}")))?;
        let lua_ci: Option<LuaCodeInjector> = loaded
            .build_code_injector()
            .map_err(|err| FfiError::runtime_error(format!("Lua code injector: {err}")))?
            .map(|ci| ci.with_trap_on_error(true));
        if let Some(userop) = loaded
            .build_userop_handler()
            .map_err(|err| FfiError::runtime_error(format!("Lua userop handler: {err}")))?
        {
            self.emu.set_user_op_handler(Box::new(userop));
        }
        self.emu.set_code_injector(Some(Box::new(FfiMemCapture {
            enabled: Arc::clone(&self.mem_hook_enabled),
            events: Arc::clone(&self.mem_events),
            lua: lua_ci,
        })));
        self.safe_cfg.lua_engine = Some(engine);
        self.safe_cfg.lua_hook_registry = registry;
        Ok(syscall_hook)
    }

    #[cfg(feature = "lua")]
    pub(crate) fn run_lua_hooks_chunk(
        &mut self,
        budget: u64,
        remaining_timeout_ms: Option<u64>,
    ) -> Result<Option<EmuExit>, FfiError> {
        let Some(mut registry) = self.safe_cfg.lua_hook_registry.take() else {
            return Ok(None);
        };
        let limits = self.safe_cfg.limits;
        let step_cap = match limits.effective_step_budget() {
            Some(cap) => cap.min(budget),
            None => budget,
        };
        let eff_timeout_ms = remaining_timeout_ms.or(limits.timeout_ms);
        let report_timeout_ms = limits.timeout_ms.or(remaining_timeout_ms).unwrap_or(0);
        let deadline = eff_timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
        let mut ran = 0u64;
        let outcome = loop {
            if ran >= step_cap {
                break Ok(EmuExit::StepLimit);
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                break Ok(EmuExit::HostTrap(format!(
                    "timeout exceeded ({report_timeout_ms} ms)"
                )));
            }
            let slice = step_cap.saturating_sub(ran).min(LUA_HOOK_SLICE_INSNS);
            let before = self.emu.icount();
            match registry.run(&mut self.emu, slice) {
                Ok(HookRunOutcome::Completed(EmuExit::StepLimit)) => {
                    let delta = self.emu.icount().saturating_sub(before).max(1);
                    ran = ran.saturating_add(delta);
                }
                Ok(HookRunOutcome::Completed(ex)) => break Ok(ex),
                Ok(HookRunOutcome::StoppedByHook { .. }) => break Ok(EmuExit::Halted),
                Err(err) => break Err(FfiError::runtime_error(format!("Lua hook error: {err}"))),
            }
        };
        self.safe_cfg.lua_hook_registry = Some(registry);
        outcome.map(Some)
    }

    fn load_configured_rootfs(&self) -> Result<Option<(CowVfs, Option<String>)>, FfiError> {
        let cap = self.safe_cfg.limits.max_vfs_bytes;
        if let Some(ref bytes) = self.safe_cfg.rootfs_tar {
            let (vfs, report) = load_rootfs_tar(bytes, cap)
                .map_err(|err| FfiError::invalid_arg(format!("rootfs tar rejected: {err}")))?;
            return Ok(Some((vfs, report.oci_workdir)));
        }
        if let Some(ref path) = self.safe_cfg.rootfs_path {
            self.sandbox.check_regular_input(path).map_err(|err| {
                FfiError::invalid_arg(format!("rootfs `{}`: {err}", path.display()))
            })?;
            let (vfs, report) = load_rootfs_tar_path(path, cap).map_err(|err| {
                FfiError::invalid_arg(format!("rootfs `{}` rejected: {err}", path.display()))
            })?;
            return Ok(Some((vfs, report.oci_workdir)));
        }
        Ok(None)
    }

    fn build_linux_config(&self) -> LinuxUserConfig {
        let host_fs = if let Some(ref sr) = self.safe_cfg.sysroot {
            HostFsMode::SysrootReadOnly(sr.clone())
        } else {
            HostFsMode::HermeticOnly
        };
        let policy = if self.safe_cfg.safe_mode || self.sandbox.is_secure() {
            HostFsPolicy::DeniedBySandbox
        } else {
            HostFsPolicy::Permitted
        };
        LinuxUserConfig {
            host_fs,
            allow_host_fs: self.safe_cfg.host_fs,
            policy,
        }
    }

    /// Auto-detect ELF, PE32/PE32+, or Mach-O 64-bit executables and configure the matching
    /// user-mode ABI environment (`LinuxUserEnv`, `Win32UserEnv`, or `DarwinUserEnv`).
    pub(crate) fn load_executable(
        &mut self,
        data: &[u8],
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        if is_pe_image(data) {
            self.load_pe(data, opts_json)
        } else if is_macho_image(data) {
            self.load_macho(data, opts_json)
        } else {
            self.load_elf_only(data, opts_json)
        }
    }

    fn parse_user_load_opts(
        &mut self,
        opts_json: Option<&str>,
        default_argv0: &str,
    ) -> Result<UserLoadOpts, FfiError> {
        let parsed: FfiLoadElfOptions = parse_opt_dto(opts_json, "opts_json")?;
        self.apply_safe_mode_options(&parsed.safe_mode_options())?;
        let argv = match parsed.argv {
            Some(list) if !list.is_empty() => list,
            _ => vec![default_argv0.to_owned()],
        };
        let envp = self
            .safe_cfg
            .limits
            .build_guest_env(&parsed.envp.unwrap_or_default());
        let stdin = match parsed.stdin_hex {
            Some(hex) => decode_hex(&hex)
                .map_err(|err| FfiError::parse_error(format!("invalid stdin_hex: {err}")))?,
            None => Vec::new(),
        };
        Ok(UserLoadOpts { argv, envp, stdin })
    }

    /// Load a PE32+ / PE32 Windows executable into the emulator and configure [`Win32UserEnv`].
    pub(crate) fn load_pe(
        &mut self,
        data: &[u8],
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let opts = self.parse_user_load_opts(opts_json, "guest.exe")?;
        let cfg = self.build_linux_config();
        let mut win = Win32UserEnv::with_config(&cfg)
            .map_err(|err| FfiError::invalid_arg(format!("win32 config: {err}")))?;
        if !opts.stdin.is_empty() {
            win.set_stdin(opts.stdin);
        }
        let argv_refs: Vec<&str> = opts.argv.iter().map(String::as_str).collect();
        let envp_refs: Vec<&str> = opts.envp.iter().map(String::as_str).collect();
        let info = self.emu.isa_info().clone();
        let mut cpu = self.emu.cpu().clone();
        let rep = win
            .load_pe_executable(
                &mut cpu,
                self.emu.mmu_mut(),
                &info,
                &Win32ExecRequest {
                    image: data,
                    argv: &argv_refs,
                    envp: &envp_refs,
                    base_override: None,
                },
            )
            .map_err(|err| FfiError::parse_error(format!("load PE: {err}")))?;
        let entry_pc = cpu.pc;
        *self.emu.cpu_mut() = cpu;
        self.emu.set_pc(entry_pc);
        self.attach_user_env(FfiUserEnv::Win32(Arc::new(Mutex::new(win))))?;
        encode_dto(&FfiLoadElfReport {
            arch: format!("{}", info.arch),
            base: rep.image_base,
            entry: rep.entry_point,
            stack_top: rep.initial_sp,
            stack_size: DEFAULT_LINUX_STACK_BYTES,
        })
    }

    /// Load a Mach-O 64-bit (`arm64` / `x86_64`) executable and configure [`DarwinUserEnv`].
    pub(crate) fn load_macho(
        &mut self,
        data: &[u8],
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let opts = self.parse_user_load_opts(opts_json, "guest")?;
        let cfg = self.build_linux_config();
        let mut darwin = DarwinUserEnv::with_config(&cfg)
            .map_err(|err| FfiError::invalid_arg(format!("darwin config: {err}")))?;
        if !opts.stdin.is_empty() {
            darwin.set_stdin(opts.stdin);
        }
        let argv_refs: Vec<&str> = opts.argv.iter().map(String::as_str).collect();
        let envp_refs: Vec<&str> = opts.envp.iter().map(String::as_str).collect();
        let info = self.emu.isa_info().clone();
        let mut cpu = self.emu.cpu().clone();
        let rep = darwin
            .load_macho_executable(
                &mut cpu,
                self.emu.mmu_mut(),
                &info,
                &DarwinExecRequest {
                    image: data,
                    argv: &argv_refs,
                    envp: &envp_refs,
                },
            )
            .map_err(|err| FfiError::parse_error(format!("load Mach-O: {err}")))?;
        let entry_pc = cpu.pc;
        *self.emu.cpu_mut() = cpu;
        self.emu.set_pc(entry_pc);
        self.attach_user_env(FfiUserEnv::Darwin(Arc::new(Mutex::new(darwin))))?;
        encode_dto(&FfiLoadElfReport {
            arch: format!("{}", info.arch),
            base: rep.text_base,
            entry: rep.entry_point,
            stack_top: rep.initial_sp,
            stack_size: DEFAULT_LINUX_STACK_BYTES,
        })
    }

    /// Load a user-mode executable (auto-dispatching ELF, PE, and Mach-O) via the existing
    /// `gndli_emu_load_elf` C11 ABI entry point.
    pub(crate) fn load_elf(
        &mut self,
        data: &[u8],
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        self.load_executable(data, opts_json)
    }

    /// Load a static or dynamic Linux ELF into the emulator and configure [`LinuxUserEnv`].
    fn load_elf_only(&mut self, data: &[u8], opts_json: Option<&str>) -> Result<String, FfiError> {
        let parsed: FfiLoadElfOptions = parse_opt_dto(opts_json, "opts_json")?;
        self.apply_safe_mode_options(&parsed.safe_mode_options())?;
        let argv = match parsed.argv {
            Some(list) if !list.is_empty() => list,
            _ => vec!["guest".to_owned()],
        };
        let envp = self
            .safe_cfg
            .limits
            .build_guest_env(&parsed.envp.unwrap_or_default());
        let stdin_bytes = match parsed.stdin_hex {
            Some(hex) => decode_hex(&hex)
                .map_err(|err| FfiError::parse_error(format!("invalid stdin_hex: {err}")))?,
            None => Vec::new(),
        };
        let stack_size = match parsed.stack_size {
            Some(sz) => {
                if sz == 0 || sz > MAX_LINUX_STACK_BYTES {
                    return Err(FfiError::invalid_arg(format!(
                        "stack_size must be in 1..={MAX_LINUX_STACK_BYTES}"
                    )));
                }
                sz
            }
            None => DEFAULT_LINUX_STACK_BYTES,
        };

        let rootfs_mount = self.load_configured_rootfs()?;
        let owned_image: Option<Vec<u8>> = if data.is_empty() {
            if let Some((ref vfs, _)) = rootfs_mount {
                vfs.read_file(&argv[0])
            } else {
                None
            }
        } else {
            None
        };
        let elf_bytes: &[u8] = owned_image.as_deref().unwrap_or(data);

        #[cfg(feature = "lua")]
        let lua_syscall_hook: Option<SharedSyscallHook> =
            if let Some(ref existing) = self.safe_cfg.lua_syscall_hook {
                Some(Arc::clone(existing))
            } else if self.safe_cfg.lua_engine.is_none()
                && let Some(ref src) = self.safe_cfg.lua_script.clone()
            {
                let loaded = load_ffi_lua_script(
                    src,
                    self.safe_cfg.lua_fuel,
                    self.safe_cfg.lua_memfs,
                    self.sandbox,
                )?;
                let hook = self.install_loaded_lua(loaded)?;
                self.safe_cfg.lua_syscall_hook = hook.clone();
                hook
            } else {
                None
            };
        #[cfg(not(feature = "lua"))]
        let lua_syscall_hook: Option<SharedSyscallHook> = None;

        let cfg = self.build_linux_config();
        let mut linux = LinuxUserEnv::with_config(&cfg)
            .map_err(|err| FfiError::invalid_arg(format!("linux config: {err}")))?;
        linux.set_limits(self.safe_cfg.limits);
        linux
            .set_net_mode(self.safe_cfg.net_mode)
            .map_err(|err| FfiError::invalid_arg(format!("net_mode: {err}")))?;
        if let Some((vfs, workdir)) = rootfs_mount {
            linux.mount_cow_vfs(vfs);
            if let Some(ref wd) = workdir {
                linux.set_cwd(wd);
            }
        }
        linux.set_syscall_trace_limit(MAX_FFI_SYSCALL_TRACE);
        if let Some(hook) = lua_syscall_hook {
            linux.set_syscall_hook(Some(hook));
        }
        if !stdin_bytes.is_empty() {
            linux.set_stdin(stdin_bytes);
        }

        let argv_refs: Vec<&str> = argv.iter().map(String::as_str).collect();
        let envp_refs: Vec<&str> = envp.iter().map(String::as_str).collect();

        if has_pt_interp(elf_bytes) || elf_bytes.starts_with(b"#!") {
            let info = self.emu.isa_info().clone();
            let mut cpu = self.emu.cpu().clone();
            let rep = linux
                .load_elf_executable(
                    &mut cpu,
                    self.emu.mmu_mut(),
                    &info,
                    &ElfExecRequest {
                        image: elf_bytes,
                        argv: &argv_refs,
                        envp: &envp_refs,
                    },
                )
                .map_err(|err| FfiError::parse_error(format!("load dynamic ELF: {err}")))?;
            let entry_pc = cpu.pc;
            *self.emu.cpu_mut() = cpu;
            self.emu.set_pc(entry_pc);
            linux.start_deadline();
            self.attach_user_env(FfiUserEnv::Linux(Arc::new(Mutex::new(linux))))?;
            return encode_dto(&FfiLoadElfReport {
                arch: format!("{}", info.arch),
                base: rep.load_bias,
                entry: rep.main_entry,
                stack_top: DEFAULT_STACK_TOP,
                stack_size,
            });
        }

        let aux = ElfAuxvInfo::parse(elf_bytes);
        let mut opts = LoadOptions::new()
            .with_load_dwarf(false)
            .with_load_dwarf_lines(false);
        if let Some(info) = aux
            && info.is_pie
            && info.min_load_vaddr == 0
        {
            opts = opts.with_base_addr(0x0040_0000);
        }
        let (db, rep) = load_bytes(elf_bytes, &opts)
            .map_err(|err| FfiError::parse_error(format!("load ELF: {err}")))?;
        let emu_arch = self.emu.isa_info().arch;
        if !arches_compatible(rep.arch, emu_arch) {
            return Err(FfiError::invalid_arg(format!(
                "ELF arch `{}` does not match emulator ISA arch `{emu_arch}`",
                rep.arch
            )));
        }
        let view = db.view();
        self.emu
            .mmu_mut()
            .load_from_program_view(&view)
            .map_err(|err| FfiError::runtime_error(format!("map ELF: {err}")))?;
        let sp = self.default_space();
        let is_32 = self.emu.isa_info().addr_bits <= 32;
        let stack_top = if is_32 {
            0xbf80_0000u64
        } else {
            DEFAULT_STACK_TOP
        };
        let stack_base = stack_top.saturating_sub(stack_size);
        self.emu
            .mmu_mut()
            .map_range(
                Address::new(sp, stack_base),
                stack_size,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|err| FfiError::runtime_error(format!("map stack: {err}")))?;
        if let Some(max_ram) = self.safe_cfg.limits.max_ram_bytes {
            let mapped = (self.emu.mmu().mapped_page_count() as u64).saturating_mul(4096);
            if mapped > max_ram {
                return Err(FfiError::too_large(format!(
                    "mapped guest RAM ({mapped} bytes) exceeds max_ram_bytes ({max_ram})"
                )));
            }
        }
        let mut max_end = if is_32 {
            0x0100_0000u64
        } else {
            0x1000_0000u64
        };
        for seg in view.segments() {
            if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end {
                max_end = seg.range.end;
            }
        }
        linux.set_brk_base(max_end.saturating_add(0x10000));
        let extra = aux
            .map(|i| i.to_auxv_pairs(rep.base_addr.wrapping_sub(i.min_load_vaddr)))
            .unwrap_or_default();
        let info = self.emu.isa_info().clone();
        let mut cpu = self.emu.cpu().clone();
        linux
            .setup_initial_stack(
                &mut cpu,
                self.emu.mmu_mut(),
                &info,
                stack_top.saturating_sub(0x1000),
                &argv_refs,
                &envp_refs,
                &extra,
            )
            .map_err(|err| FfiError::runtime_error(format!("setup stack: {err}")))?;
        *self.emu.cpu_mut() = cpu;
        let entry = rep.entry_points.first().map_or(rep.base_addr, |a| a.offset);
        let (norm, bctx, _) = normalize_arm_interwork(
            self.emu.isa_info(),
            Address::new(sp, entry),
            self.emu.context(),
        );
        let (mut ectx, _, _) = apply_context_paints(&view, norm, bctx);
        if matches!(rep.arch, ArchId::Thumb)
            || (matches!(rep.arch, ArchId::Arm) && (entry & 1) != 0)
        {
            let (mask, val) = tmode_mask_and_value(self.emu.isa_info(), true);
            ectx = ectx.apply_commit(mask, val);
        }
        self.emu.set_context(ectx);
        self.emu.set_pc(norm);
        linux.start_deadline();
        self.attach_user_env(FfiUserEnv::Linux(Arc::new(Mutex::new(linux))))?;
        encode_dto(&FfiLoadElfReport {
            arch: format!("{}", rep.arch),
            base: rep.base_addr,
            entry: norm.offset,
            stack_top,
            stack_size,
        })
    }

    pub(crate) fn linux_stdio_json(&self) -> Result<String, FfiError> {
        let lua_output = self.safe_cfg.drain_lua_output()?;
        let Some(ref env) = self.user_env else {
            return encode_dto(&FfiLinuxStdioReport {
                stdout_hex: String::new(),
                stderr_hex: String::new(),
                stdout: String::new(),
                stderr: String::new(),
                exit_code: self.last_exit_code,
                lua_output,
                mock_net_events: Vec::new(),
                syscalls: Vec::new(),
            });
        };
        let captured = env.stdio_and_traces()?;
        encode_dto(&FfiLinuxStdioReport {
            stdout_hex: encode_hex(&captured.stdout),
            stderr_hex: encode_hex(&captured.stderr),
            stdout: String::from_utf8_lossy(&captured.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&captured.stderr).into_owned(),
            exit_code: self.last_exit_code,
            lua_output,
            mock_net_events: captured.mock_net_events,
            syscalls: captured.syscalls,
        })
    }
}
