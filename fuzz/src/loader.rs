// SPDX-License-Identifier: MIT OR Apache-2.0
//! ISA compilation, target loading (with live [`LinuxUserEnv`] syscall handling), and
//! ablation report loading for `gndli-fuzz`.

#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, Perms};
use gndli_emu::{
    CpuState, DEFAULT_STACK_TOP, EmuExit, Emulator, LinuxUserEnv, NondetSource, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind,
};
use gndli_fuzz::config::{
    check_dir_no_symlink, check_no_symlink_existing_prefix, read_regular_file_bounded,
};
use gndli_fuzz::{AblationSeries, FuzzError, FuzzReport, IterationReset};
use gndli_loader::{LoadOptions, load_bytes};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};

use crate::cli::{CliArgs, decode_hex};

const MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ISA_CACHE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ABLATION_BYTES: u64 = 64 * 1024 * 1024;

struct SharedLinuxState {
    env: Mutex<LinuxUserEnv>,
    dirty: AtomicBool,
}

struct SharedLinuxEnv(Arc<SharedLinuxState>);

/// Resettable handle for the [`LinuxUserEnv`] attached to `gndli-fuzz --binary` targets.
///
/// Tracks whether any guest syscall ran since the last capture/restore so iterations without
/// syscalls avoid locking the mutex or cloning `LinuxUserEnv`. When a syscall did run,
/// [`Self::restore_baseline`] replaces the state with a fresh clone of the captured baseline so
/// mutated `brk`/`mmap`/`rng_state`/emulated fds/process state are reverted and oversized
/// `stdout`/`stderr`/pipe capacities are released back to the allocator.
pub(crate) struct LinuxEnvHandle {
    shared: Arc<SharedLinuxState>,
    baseline: LinuxUserEnv,
}

impl IterationReset for LinuxEnvHandle {
    fn capture_baseline(&mut self) -> Result<(), FuzzError> {
        let guard = self
            .shared
            .env
            .lock()
            .map_err(|_| FuzzError::Snapshot("LinuxUserEnv mutex poisoned".to_string()))?;
        self.baseline = guard.clone();
        self.shared.dirty.store(false, Ordering::Release);
        Ok(())
    }

    fn restore_baseline(&mut self) -> Result<(), FuzzError> {
        if !self.shared.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut guard = self
            .shared
            .env
            .lock()
            .map_err(|_| FuzzError::Snapshot("LinuxUserEnv mutex poisoned".to_string()))?;
        *guard = self.baseline.clone();
        self.shared.dirty.store(false, Ordering::Release);
        Ok(())
    }
}

#[cfg(test)]
impl LinuxEnvHandle {
    pub(crate) fn snapshot_current(&self) -> LinuxUserEnv {
        self.shared.env.lock().expect("lock LinuxUserEnv").clone()
    }
}

impl SyscallHandler for SharedLinuxEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        self.0.dirty.store(true, Ordering::Release);
        let mut guard = self
            .0
            .env
            .lock()
            .map_err(|_| EmuExit::HostTrap("LinuxUserEnv mutex poisoned".to_string()))?;
        guard.handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

/// Load a compiled ISA from `--isa-cache` or compile it from `--processors-dir` / env.
///
/// Under `--secure`, refuses symlinked cache files or processor directories and skips
/// writing new host cache files.
pub(crate) fn load_isa(args: &CliArgs) -> Result<Arc<CompiledIsa>, FuzzError> {
    if let Some(ref cache) = args.isa_cache {
        if args.cfg.secure {
            match fs::symlink_metadata(cache) {
                Ok(_) => {
                    let raw = read_regular_file_bounded(cache, MAX_ISA_CACHE_BYTES, "ISA cache")?;
                    return Ok(Arc::new(CompiledIsa::from_bytes(&raw)?));
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    check_no_symlink_existing_prefix(cache, "ISA cache")?;
                }
                Err(err) => return Err(FuzzError::Io(err)),
            }
        } else if cache.is_file() {
            return Ok(Arc::new(CompiledIsa::from_bytes(&fs::read(cache)?)?));
        }
    }
    let dir = args.processors_dir.as_ref().ok_or_else(|| {
        FuzzError::Config(
            "set --processors-dir, $GONDELI_SLEIGH_DIR, or $GONDELI_GHIDRA_SLA_DIR (fail-closed)"
                .to_string(),
        )
    })?;
    if args.cfg.secure {
        check_dir_no_symlink(dir, "processors-dir")?;
    }
    let lang = args.lang.as_deref().unwrap_or("x86:LE:64:default");
    let mut reg = LanguageRegistry::new();
    let _ = reg.scan_processors_dir(dir)?; // HYGIENE: discovered language count unused
    let compiled = reg.load_language(lang, args.cspec.as_deref())?;
    if !args.cfg.secure
        && let Some(ref cache) = args.isa_cache
    {
        if let Some(parent) = cache.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(cache, compiled.to_bytes()?)?;
    }
    Ok(Arc::new(compiled))
}

/// Load `--binary` or `--raw-hex` into `emu`.
///
/// For `--binary`, sets up the initial Linux user-mode stack, installs a [`LinuxUserEnv`]
/// syscall handler on `emu`, and returns a resettable [`LinuxEnvHandle`] so `gndli-fuzz` can
/// capture its post-warmup baseline and restore it between fuzzing iterations.
pub(crate) fn load_target_into_emulator(
    emu: &mut Emulator,
    args: &CliArgs,
) -> Result<Option<LinuxEnvHandle>, FuzzError> {
    let space = emu.isa_info().default_space;
    let addr_bits = emu.isa_info().addr_bits;

    if let Some(ref bin_path) = args.binary {
        let bytes = if args.cfg.secure {
            read_regular_file_bounded(bin_path, MAX_BINARY_BYTES, "binary")?
        } else {
            fs::read(bin_path)?
        };
        let (db, report) = load_bytes(
            &bytes,
            &LoadOptions::new()
                .with_load_dwarf(false)
                .with_load_dwarf_lines(false),
        )?;
        let view = db.view();
        emu.mmu_mut()
            .load_from_program_view(&view)
            .map_err(|f| FuzzError::Config(format!("map binary: {f}")))?;
        let stack_top = if addr_bits <= 32 {
            0xbf80_0000
        } else {
            DEFAULT_STACK_TOP
        };
        let stack_size = 2 * 1024 * 1024;
        emu.mmu_mut()
            .map_range(
                Address::new(space, stack_top - stack_size),
                stack_size,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| FuzzError::Config(format!("map stack: {f}")))?;
        let mut max_end = if addr_bits <= 32 {
            0x0100_0000
        } else {
            0x1000_0000
        };
        for seg in view.segments() {
            if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end {
                max_end = seg.range.end;
            }
        }
        let mut linux = LinuxUserEnv::new();
        linux.set_brk_base(max_end + 0x10000);
        let info = emu.isa_info().clone();
        let mut cpu = emu.cpu().clone();
        linux
            .setup_initial_stack(
                &mut cpu,
                emu.mmu_mut(),
                &info,
                stack_top - 0x1000,
                &["target"],
                &[],
                &[],
            )
            .map_err(|f| FuzzError::Config(format!("setup stack: {f}")))?;
        *emu.cpu_mut() = cpu;
        let entry = report
            .entry_points
            .first()
            .map_or(report.base_addr, |a| a.offset);
        emu.set_pc(Address::new(space, entry));
        let baseline = linux.clone();
        let shared = Arc::new(SharedLinuxState {
            env: Mutex::new(linux),
            dirty: AtomicBool::new(false),
        });
        emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv(Arc::clone(&shared)))));
        Ok(Some(LinuxEnvHandle { shared, baseline }))
    } else if let Some(ref hex) = args.raw_hex {
        let code = decode_hex(hex)?;
        let map_len = (code.len() as u64).max(4096).next_multiple_of(4096);
        emu.mmu_mut()
            .map_range(
                Address::new(space, args.raw_base),
                map_len,
                PagePerm::RWX | PagePerm::INIT,
            )
            .map_err(|f| FuzzError::Config(format!("map raw code: {f}")))?;
        emu.mmu_mut()
            .write_bytes(Address::new(space, args.raw_base), &code)
            .map_err(|f| FuzzError::Config(format!("write raw code: {f}")))?;
        emu.set_pc(Address::new(space, args.raw_base));
        Ok(None)
    } else {
        Err(FuzzError::Config(
            "specify --binary <elf> or --raw-hex <hex>".to_string(),
        ))
    }
}

/// Load a JSON file containing either an [`AblationSeries`] or a bare `Vec<FuzzReport>`.
pub(crate) fn load_ablation_series(
    path: &Path,
    fallback: &str,
    secure: bool,
) -> Result<AblationSeries, FuzzError> {
    let raw = if secure {
        let bytes = read_regular_file_bounded(path, MAX_ABLATION_BYTES, "ablation report")?;
        String::from_utf8(bytes).map_err(|err| {
            FuzzError::Config(format!(
                "ablation report `{}` is not valid UTF-8: {err}",
                path.display()
            ))
        })?
    } else {
        fs::read_to_string(path)?
    };
    if let Ok(series) = serde_json::from_str::<AblationSeries>(&raw) {
        return Ok(series);
    }
    let reports: Vec<FuzzReport> = serde_json::from_str(&raw).map_err(|e| {
        FuzzError::Config(format!(
            "parse `{}` as AblationSeries or Vec<FuzzReport>: {e}",
            path.display()
        ))
    })?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string();
    Ok(AblationSeries { name, reports })
}
