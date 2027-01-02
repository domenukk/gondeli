// SPDX-License-Identifier: MIT OR Apache-2.0
//! `kernel32.dll` / `kernelbase.dll` Win32 API implementations for [`Win32UserEnv`].
//!
//! File operations (`CreateFileA`/`W`, `ReadFile`, `WriteFile`, `GetFileSizeEx`,
//! `SetFilePointerEx`) enforce strict [`crate::HostFsPolicy`] confinement via virtual guest
//! files and optional `ConfinedRoot`.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::HostNodeKind;
use crate::mem::{PagePerm, SoftMmu};
use crate::state::CpuState;
#[cfg(not(target_arch = "wasm32"))]
use crate::win32_user::ERROR_ALREADY_EXISTS;
use crate::win32_user::{
    ApiOutcome, ERROR_ACCESS_DENIED, ERROR_FILE_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE,
    ERROR_INVALID_NAME, ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_PROC_NOT_FOUND, ERROR_SUCCESS, ERROR_WRITE_PROTECT, MAX_GUEST_FILE_BYTES, MAX_IO_CHUNK,
    MAX_TLS_SLOTS, WIN32_STDERR_HANDLE, WIN32_STDIN_HANDLE, WIN32_STDOUT_HANDLE, Win32File,
    Win32Heap, Win32UserEnv, normalize_win32_guest_path, read_guest_cstr, read_guest_utf16,
    read_win_arg,
};

const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
const STD_ERROR_HANDLE: u32 = (-12i32) as u32;

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_READ_DATA: u32 = 0x0001;
const FILE_WRITE_DATA: u32 = 0x0002;
const FILE_APPEND_DATA: u32 = 0x0004;

const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
#[cfg(not(target_arch = "wasm32"))]
const OPEN_EXISTING: u32 = 3;
#[cfg(not(target_arch = "wasm32"))]
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;

const FILE_BEGIN: u32 = 0;
const FILE_CURRENT: u32 = 1;
const FILE_END: u32 = 2;

const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
const TLS_OUT_OF_INDEXES: u64 = 0xffff_ffff;
/// Deterministic FILETIME base: 2026-01-01T00:00:00Z in 100ns intervals since 1601-01-01.
const FILETIME_EPOCH_2026: u64 = 134_116_992_000_000_000;
/// Deterministic QPC frequency: 10 MHz.
const QPC_FREQUENCY: u64 = 10_000_000;

/// Dispatch a `kernel32.dll` / `kernelbase.dll` API call.
pub(crate) fn dispatch_kernel32(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    name: &str,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    match name {
        "GetStdHandle" => {
            let n = read_win_arg(cpu, mmu, isa, 0)? as u32;
            let h = match n {
                STD_INPUT_HANDLE => WIN32_STDIN_HANDLE,
                STD_OUTPUT_HANDLE => WIN32_STDOUT_HANDLE,
                STD_ERROR_HANDLE => WIN32_STDERR_HANDLE,
                _ => {
                    env.set_last_error(mmu, space, ERROR_INVALID_HANDLE);
                    env.invalid_handle_value()
                }
            };
            Ok(ApiOutcome::Return(h))
        }
        "WriteFile" => handle_write_file(env, cpu, mmu, isa),
        "WriteConsoleA" => handle_write_console(env, cpu, mmu, isa, false),
        "WriteConsoleW" => handle_write_console(env, cpu, mmu, isa, true),
        "ReadFile" => handle_read_file(env, cpu, mmu, isa),
        "CreateFileA" => handle_create_file(env, cpu, mmu, isa, false),
        "CreateFileW" => handle_create_file(env, cpu, mmu, isa, true),
        "CloseHandle" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let ok = close_handle_inner(env, h);
            if !ok {
                env.set_last_error(mmu, space, ERROR_INVALID_HANDLE);
            }
            Ok(ApiOutcome::Return(u64::from(ok)))
        }
        "GetFileSizeEx" => handle_get_file_size_ex(env, cpu, mmu, isa),
        "SetFilePointerEx" => handle_set_file_pointer_ex(env, cpu, mmu, isa),
        "GetCommandLineA" => Ok(ApiOutcome::Return(env.cmdline_ansi_addr)),
        "GetCommandLineW" => Ok(ApiOutcome::Return(env.cmdline_wide_addr)),
        "GetEnvironmentStringsW" => Ok(ApiOutcome::Return(env.env_wide_addr)),
        "FreeEnvironmentStringsW" => Ok(ApiOutcome::Return(1)),
        "GetEnvironmentStringsA" => Ok(ApiOutcome::Return(env.env_ansi_addr)),
        "FreeEnvironmentStringsA" => Ok(ApiOutcome::Return(1)),
        "GetProcessHeap" => Ok(ApiOutcome::Return(env.default_heap_handle)),
        "HeapCreate" => handle_heap_create(env, mmu, space),
        "HeapAlloc" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let flags = read_win_arg(cpu, mmu, isa, 1)? as u32;
            let bytes = read_win_arg(cpu, mmu, isa, 2)?;
            let zero = (flags & HEAP_ZERO_MEMORY) != 0;
            match env.heap_alloc_inner(mmu, space, h, bytes, zero) {
                Some(ptr) => Ok(ApiOutcome::Return(ptr)),
                None => {
                    env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
                    Ok(ApiOutcome::Return(0))
                }
            }
        }
        "HeapReAlloc" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let flags = read_win_arg(cpu, mmu, isa, 1)? as u32;
            let mem = read_win_arg(cpu, mmu, isa, 2)?;
            let bytes = read_win_arg(cpu, mmu, isa, 3)?;
            let zero = (flags & HEAP_ZERO_MEMORY) != 0;
            match env.heap_realloc_inner(mmu, space, h, mem, bytes, zero) {
                Some(ptr) => Ok(ApiOutcome::Return(ptr)),
                None => {
                    env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
                    Ok(ApiOutcome::Return(0))
                }
            }
        }
        "HeapFree" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let _flags = read_win_arg(cpu, mmu, isa, 1)?;
            let mem = read_win_arg(cpu, mmu, isa, 2)?;
            let ok = env.heap_free_inner(h, mem);
            if !ok {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
            }
            Ok(ApiOutcome::Return(u64::from(ok)))
        }
        "HeapDestroy" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let ok = h != env.default_heap_handle && env.heaps.remove(&h).is_some();
            if !ok {
                env.set_last_error(mmu, space, ERROR_INVALID_HANDLE);
            }
            Ok(ApiOutcome::Return(u64::from(ok)))
        }
        "VirtualAlloc" => {
            let addr = read_win_arg(cpu, mmu, isa, 0)?;
            let size = read_win_arg(cpu, mmu, isa, 1)?;
            let _alloc_type = read_win_arg(cpu, mmu, isa, 2)?;
            let protect = read_win_arg(cpu, mmu, isa, 3)? as u32;
            match env.virtual_alloc_inner(mmu, space, addr, size, protect) {
                Some((base, _len)) => Ok(ApiOutcome::Return(base)),
                None => {
                    env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
                    Ok(ApiOutcome::Return(0))
                }
            }
        }
        "VirtualFree" => {
            let addr = read_win_arg(cpu, mmu, isa, 0)?;
            let size = read_win_arg(cpu, mmu, isa, 1)?;
            let _free_type = read_win_arg(cpu, mmu, isa, 2)?;
            let ok = env.virtual_free_inner(mmu, space, addr, size);
            if !ok {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
            }
            Ok(ApiOutcome::Return(u64::from(ok)))
        }
        "VirtualProtect" => {
            let addr = read_win_arg(cpu, mmu, isa, 0)?;
            let size = read_win_arg(cpu, mmu, isa, 1)?;
            let new_prot = read_win_arg(cpu, mmu, isa, 2)? as u32;
            let old_ptr = read_win_arg(cpu, mmu, isa, 3)?;
            if old_ptr == 0 {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                return Ok(ApiOutcome::Return(0));
            }
            match env.virtual_protect_inner(mmu, space, addr, size, new_prot) {
                Some(old) => {
                    if mmu
                        .write_int(
                            Address::new(space, old_ptr),
                            u128::from(old),
                            4,
                            Endianness::Little,
                        )
                        .is_err()
                    {
                        env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                        return Ok(ApiOutcome::Return(0));
                    }
                    Ok(ApiOutcome::Return(1))
                }
                None => {
                    env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                    Ok(ApiOutcome::Return(0))
                }
            }
        }
        "GetModuleHandleA" => handle_get_module_handle(env, cpu, mmu, isa, false),
        "GetModuleHandleW" => handle_get_module_handle(env, cpu, mmu, isa, true),
        "GetProcAddress" => handle_get_proc_address(env, cpu, mmu, isa),
        "GetCurrentProcessId" => Ok(ApiOutcome::Return(u64::from(env.pid))),
        "GetCurrentThreadId" => Ok(ApiOutcome::Return(u64::from(env.tid))),
        "GetCurrentProcess" => Ok(ApiOutcome::Return(env.invalid_handle_value())),
        "GetSystemTimeAsFileTime" => {
            let ptr = read_win_arg(cpu, mmu, isa, 0)?;
            if ptr != 0 {
                let ft = FILETIME_EPOCH_2026.wrapping_add(cpu.icount.wrapping_mul(10));
                let _ok = mmu.write_int(
                    Address::new(space, ptr),
                    u128::from(ft),
                    8,
                    Endianness::Little,
                );
            }
            Ok(ApiOutcome::Return(0))
        }
        "QueryPerformanceCounter" => {
            let ptr = read_win_arg(cpu, mmu, isa, 0)?;
            if ptr == 0 {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                return Ok(ApiOutcome::Return(0));
            }
            let counter = cpu.icount.saturating_add(1);
            let ok = mmu
                .write_int(
                    Address::new(space, ptr),
                    u128::from(counter),
                    8,
                    Endianness::Little,
                )
                .is_ok();
            Ok(ApiOutcome::Return(u64::from(ok)))
        }
        "QueryPerformanceFrequency" => {
            let ptr = read_win_arg(cpu, mmu, isa, 0)?;
            if ptr == 0 {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                return Ok(ApiOutcome::Return(0));
            }
            let ok = mmu
                .write_int(
                    Address::new(space, ptr),
                    u128::from(QPC_FREQUENCY),
                    8,
                    Endianness::Little,
                )
                .is_ok();
            Ok(ApiOutcome::Return(u64::from(ok)))
        }
        "GetLastError" => Ok(ApiOutcome::Return(u64::from(env.last_error))),
        "SetLastError" => {
            let err = read_win_arg(cpu, mmu, isa, 0)? as u32;
            env.set_last_error(mmu, space, err);
            Ok(ApiOutcome::Return(0))
        }
        "ExitProcess" => {
            let code = read_win_arg(cpu, mmu, isa, 0)? as i32;
            Ok(ApiOutcome::Exit(code))
        }
        "TerminateProcess" => {
            let _proc_handle = read_win_arg(cpu, mmu, isa, 0)?;
            let code = read_win_arg(cpu, mmu, isa, 1)? as i32;
            Ok(ApiOutcome::Exit(code))
        }
        "IsDebuggerPresent" => Ok(ApiOutcome::Return(0)),
        "TlsAlloc" => {
            for (idx, used) in env.tls_allocated.iter_mut().enumerate() {
                if !*used {
                    *used = true;
                    env.tls_values[idx] = 0;
                    sync_teb_tls(env, mmu, space, idx, 0);
                    return Ok(ApiOutcome::Return(idx as u64));
                }
            }
            env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
            Ok(ApiOutcome::Return(TLS_OUT_OF_INDEXES))
        }
        "TlsGetValue" => {
            let idx = read_win_arg(cpu, mmu, isa, 0)? as usize;
            if idx < MAX_TLS_SLOTS && env.tls_allocated[idx] {
                env.set_last_error(mmu, space, ERROR_SUCCESS);
                Ok(ApiOutcome::Return(env.tls_values[idx]))
            } else {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                Ok(ApiOutcome::Return(0))
            }
        }
        "TlsSetValue" => {
            let idx = read_win_arg(cpu, mmu, isa, 0)? as usize;
            let val = read_win_arg(cpu, mmu, isa, 1)?;
            if idx < MAX_TLS_SLOTS && env.tls_allocated[idx] {
                env.tls_values[idx] = val;
                sync_teb_tls(env, mmu, space, idx, val);
                Ok(ApiOutcome::Return(1))
            } else {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                Ok(ApiOutcome::Return(0))
            }
        }
        "TlsFree" => {
            let idx = read_win_arg(cpu, mmu, isa, 0)? as usize;
            if idx < MAX_TLS_SLOTS && env.tls_allocated[idx] {
                env.tls_allocated[idx] = false;
                env.tls_values[idx] = 0;
                sync_teb_tls(env, mmu, space, idx, 0);
                Ok(ApiOutcome::Return(1))
            } else {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                Ok(ApiOutcome::Return(0))
            }
        }
        other => Err(EmuExit::HostTrap(format!(
            "unimplemented kernel32 API `{other}`"
        ))),
    }
}

fn sync_teb_tls(
    env: &Win32UserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    idx: usize,
    val: u64,
) {
    if env.teb_addr == 0 {
        return;
    }
    let (base_off, slot_sz) = if env.is_64 {
        (0x1480u64, 8usize)
    } else {
        (0x0e10u64, 4usize)
    };
    let addr = env.teb_addr + base_off + (idx as u64) * (slot_sz as u64);
    let _ok = mmu.write_int(
        Address::new(space, addr),
        u128::from(val),
        slot_sz,
        Endianness::Little,
    );
}

pub(crate) fn close_handle_inner(env: &mut Win32UserEnv, h: u64) -> bool {
    if matches!(
        h,
        WIN32_STDIN_HANDLE | WIN32_STDOUT_HANDLE | WIN32_STDERR_HANDLE
    ) {
        return true;
    }
    env.files.remove(&h).is_some()
}

pub(crate) fn write_handle_bytes(
    env: &mut Win32UserEnv,
    handle: u64,
    data: &[u8],
) -> Result<usize, u32> {
    if handle == WIN32_STDOUT_HANDLE {
        env.write_stdout(data);
        return Ok(data.len());
    }
    if handle == WIN32_STDERR_HANDLE {
        env.write_stderr(data);
        return Ok(data.len());
    }
    let Some(file) = env.files.get_mut(&handle) else {
        return Err(ERROR_INVALID_HANDLE);
    };
    if !file.writable {
        return Err(ERROR_ACCESS_DENIED);
    }
    if file.pos.saturating_add(data.len() as u64) > MAX_GUEST_FILE_BYTES {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    let Ok(start) = usize::try_from(file.pos) else {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let (Some(root), Some(host_path)) = (env.host_root.as_ref(), file.host_path.as_ref())
        && root.write_at(host_path, file.pos, data).is_err()
    {
        return Err(ERROR_ACCESS_DENIED);
    }
    let buf = Arc::make_mut(&mut file.data);
    let end = start.saturating_add(data.len());
    if buf.len() < end {
        buf.resize(end, 0);
    }
    buf[start..end].copy_from_slice(data);
    file.pos = end as u64;
    Ok(data.len())
}

pub(crate) fn read_handle_bytes(
    env: &mut Win32UserEnv,
    handle: u64,
    max_len: usize,
) -> Result<Vec<u8>, u32> {
    if handle == WIN32_STDIN_HANDLE {
        return Ok(env.read_stdin(max_len));
    }
    let Some(file) = env.files.get_mut(&handle) else {
        return Err(ERROR_INVALID_HANDLE);
    };
    if !file.readable {
        return Err(ERROR_ACCESS_DENIED);
    }
    let start = usize::try_from(file.pos).unwrap_or(usize::MAX);
    if start >= file.data.len() {
        return Ok(Vec::new());
    }
    let end = start.saturating_add(max_len).min(file.data.len());
    let chunk = file.data[start..end].to_vec();
    file.pos = end as u64;
    Ok(chunk)
}

fn handle_write_file(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_win_arg(cpu, mmu, isa, 0)?;
    let buf_addr = read_win_arg(cpu, mmu, isa, 1)?;
    let to_write = (read_win_arg(cpu, mmu, isa, 2)? as u32 as usize).min(MAX_IO_CHUNK);
    let written_ptr = read_win_arg(cpu, mmu, isa, 3)?;
    let mut data = vec![0u8; to_write];
    if to_write > 0
        && mmu
            .read_bytes(Address::new(space, buf_addr), &mut data)
            .is_err()
    {
        env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
        return Ok(ApiOutcome::Return(0));
    }
    match write_handle_bytes(env, handle, &data) {
        Ok(n) => {
            if written_ptr != 0 {
                let _ok = mmu.write_int(
                    Address::new(space, written_ptr),
                    u128::from(n as u32),
                    4,
                    Endianness::Little,
                );
            }
            Ok(ApiOutcome::Return(1))
        }
        Err(err) => {
            env.set_last_error(mmu, space, err);
            Ok(ApiOutcome::Return(0))
        }
    }
}

fn handle_write_console(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    wide: bool,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_win_arg(cpu, mmu, isa, 0)?;
    let buf_addr = read_win_arg(cpu, mmu, isa, 1)?;
    let count = (read_win_arg(cpu, mmu, isa, 2)? as u32 as usize).min(MAX_IO_CHUNK / 2);
    let written_ptr = read_win_arg(cpu, mmu, isa, 3)?;
    let text_bytes = if wide {
        let mut raw = vec![0u8; count * 2];
        if !raw.is_empty()
            && mmu
                .read_bytes(Address::new(space, buf_addr), &mut raw)
                .is_err()
        {
            env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
            return Ok(ApiOutcome::Return(0));
        }
        let units: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        String::from_utf16_lossy(&units).into_bytes()
    } else {
        let mut raw = vec![0u8; count];
        if !raw.is_empty()
            && mmu
                .read_bytes(Address::new(space, buf_addr), &mut raw)
                .is_err()
        {
            env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
            return Ok(ApiOutcome::Return(0));
        }
        raw
    };
    match write_handle_bytes(env, handle, &text_bytes) {
        Ok(_) => {
            if written_ptr != 0 {
                let _ok = mmu.write_int(
                    Address::new(space, written_ptr),
                    u128::from(count as u32),
                    4,
                    Endianness::Little,
                );
            }
            Ok(ApiOutcome::Return(1))
        }
        Err(err) => {
            env.set_last_error(mmu, space, err);
            Ok(ApiOutcome::Return(0))
        }
    }
}

fn handle_read_file(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_win_arg(cpu, mmu, isa, 0)?;
    let buf_addr = read_win_arg(cpu, mmu, isa, 1)?;
    let to_read = (read_win_arg(cpu, mmu, isa, 2)? as u32 as usize).min(MAX_IO_CHUNK);
    let read_ptr = read_win_arg(cpu, mmu, isa, 3)?;
    match read_handle_bytes(env, handle, to_read) {
        Ok(chunk) => {
            if !chunk.is_empty()
                && mmu
                    .write_bytes(Address::new(space, buf_addr), &chunk)
                    .is_err()
            {
                env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
                return Ok(ApiOutcome::Return(0));
            }
            if read_ptr != 0 {
                let _ok = mmu.write_int(
                    Address::new(space, read_ptr),
                    u128::from(chunk.len() as u32),
                    4,
                    Endianness::Little,
                );
            }
            Ok(ApiOutcome::Return(1))
        }
        Err(err) => {
            env.set_last_error(mmu, space, err);
            Ok(ApiOutcome::Return(0))
        }
    }
}

fn handle_create_file(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    wide: bool,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let name_ptr = read_win_arg(cpu, mmu, isa, 0)?;
    let access = read_win_arg(cpu, mmu, isa, 1)? as u32;
    let _share = read_win_arg(cpu, mmu, isa, 2)?;
    let _sec = read_win_arg(cpu, mmu, isa, 3)?;
    let disp = read_win_arg(cpu, mmu, isa, 4)? as u32;
    let raw_name = if wide {
        read_guest_utf16(mmu, space, name_ptr, 2048)
    } else {
        read_guest_cstr(mmu, space, name_ptr, 4096)
    };
    let Some(raw_name) = raw_name else {
        env.set_last_error(mmu, space, ERROR_INVALID_NAME);
        return Ok(ApiOutcome::Return(env.invalid_handle_value()));
    };
    let norm = match normalize_win32_guest_path(&raw_name) {
        Ok(p) => p,
        Err(err) => {
            env.set_last_error(mmu, space, err);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
    };
    let want_read = (access & (GENERIC_READ | FILE_READ_DATA)) != 0 || access == 0;
    let want_write = (access & (GENERIC_WRITE | FILE_WRITE_DATA | FILE_APPEND_DATA)) != 0;

    // 1. Check virtual guest files first (exact or ASCII-case-insensitive match).
    let virt_hit = env.virtual_files.get(&norm).cloned().or_else(|| {
        env.virtual_files
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&norm))
            .map(|(_, v)| Arc::clone(v))
    });
    if let Some(data) = virt_hit {
        if want_write || matches!(disp, CREATE_ALWAYS | TRUNCATE_EXISTING) {
            env.set_last_error(mmu, space, ERROR_WRITE_PROTECT);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
        if disp == CREATE_NEW {
            env.set_last_error(mmu, space, ERROR_FILE_EXISTS);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
        let h = alloc_file_handle(
            env,
            Win32File {
                data,
                pos: 0,
                readable: want_read,
                writable: false,
                #[cfg(not(target_arch = "wasm32"))]
                host_path: None,
            },
        );
        return Ok(ApiOutcome::Return(h));
    }

    // 2. Check confined host sysroot (only if explicitly permitted by HostFsPolicy).
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(root) = env.host_root.clone() {
        let req = ConfinedOpenReq {
            norm: &norm,
            want_read,
            want_write,
            disp,
        };
        return open_confined_win32_file(env, mmu, space, &root, &req);
    }

    env.set_last_error(mmu, space, ERROR_FILE_NOT_FOUND);
    Ok(ApiOutcome::Return(env.invalid_handle_value()))
}

#[cfg(not(target_arch = "wasm32"))]
struct ConfinedOpenReq<'a> {
    norm: &'a str,
    want_read: bool,
    want_write: bool,
    disp: u32,
}

#[cfg(not(target_arch = "wasm32"))]
fn open_confined_win32_file(
    env: &mut Win32UserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    root: &crate::linux_user_hostfs::ConfinedRoot,
    req: &ConfinedOpenReq<'_>,
) -> Result<ApiOutcome, EmuExit> {
    let ConfinedOpenReq {
        norm,
        want_read,
        want_write,
        disp,
    } = *req;
    let node = match root.resolve(norm, true) {
        Ok(n) => n,
        Err(errno) => {
            let err = if errno == -13 {
                ERROR_ACCESS_DENIED
            } else {
                ERROR_FILE_NOT_FOUND
            };
            env.set_last_error(mmu, space, err);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
    };
    let exists = node.kind.is_some();
    if node.kind == Some(HostNodeKind::Dir) {
        env.set_last_error(mmu, space, ERROR_ACCESS_DENIED);
        return Ok(ApiOutcome::Return(env.invalid_handle_value()));
    }
    let (create, exclusive, truncate) = match disp {
        CREATE_NEW => (true, true, true),
        CREATE_ALWAYS => (true, false, true),
        OPEN_EXISTING => (false, false, false),
        OPEN_ALWAYS => (true, false, false),
        TRUNCATE_EXISTING => (false, false, true),
        _ => {
            env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
    };
    if !exists && !create {
        env.set_last_error(mmu, space, ERROR_FILE_NOT_FOUND);
        return Ok(ApiOutcome::Return(env.invalid_handle_value()));
    }
    if exists && exclusive {
        env.set_last_error(mmu, space, ERROR_FILE_EXISTS);
        return Ok(ApiOutcome::Return(env.invalid_handle_value()));
    }
    if want_write || create && !exists || truncate {
        if !root.writable() {
            env.set_last_error(mmu, space, ERROR_WRITE_PROTECT);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
        if let Err(errno) = root.prepare_write(&node, create, exclusive, truncate) {
            let err = if errno == -17 {
                ERROR_FILE_EXISTS
            } else if errno == -30 {
                ERROR_WRITE_PROTECT
            } else {
                ERROR_ACCESS_DENIED
            };
            env.set_last_error(mmu, space, err);
            return Ok(ApiOutcome::Return(env.invalid_handle_value()));
        }
    }
    let bytes = if truncate || !exists {
        Vec::new()
    } else {
        match root.read_file(&node) {
            Ok(b) => b,
            Err(_errno) => {
                env.set_last_error(mmu, space, ERROR_ACCESS_DENIED);
                return Ok(ApiOutcome::Return(env.invalid_handle_value()));
            }
        }
    };
    if exists && matches!(disp, CREATE_ALWAYS | OPEN_ALWAYS) {
        env.set_last_error(mmu, space, ERROR_ALREADY_EXISTS);
    } else {
        env.set_last_error(mmu, space, ERROR_SUCCESS);
    }
    let h = alloc_file_handle(
        env,
        Win32File {
            data: Arc::new(bytes),
            pos: 0,
            readable: want_read,
            writable: want_write,
            host_path: want_write.then_some(node.host_path),
        },
    );
    Ok(ApiOutcome::Return(h))
}

fn alloc_file_handle(env: &mut Win32UserEnv, file: Win32File) -> u64 {
    let h = env.next_file_handle;
    env.next_file_handle = env.next_file_handle.saturating_add(4);
    let _prev = env.files.insert(h, file);
    h
}

fn handle_get_file_size_ex(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_win_arg(cpu, mmu, isa, 0)?;
    let out_ptr = read_win_arg(cpu, mmu, isa, 1)?;
    let Some(file) = env.files.get(&handle) else {
        env.set_last_error(mmu, space, ERROR_INVALID_HANDLE);
        return Ok(ApiOutcome::Return(0));
    };
    if out_ptr == 0
        || mmu
            .write_int(
                Address::new(space, out_ptr),
                u128::from(file.data.len() as u64),
                8,
                Endianness::Little,
            )
            .is_err()
    {
        env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
        return Ok(ApiOutcome::Return(0));
    }
    Ok(ApiOutcome::Return(1))
}

fn handle_set_file_pointer_ex(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_win_arg(cpu, mmu, isa, 0)?;
    let (dist, new_ptr, method) = if env.is_64 {
        (
            read_win_arg(cpu, mmu, isa, 1)? as i64,
            read_win_arg(cpu, mmu, isa, 2)?,
            read_win_arg(cpu, mmu, isa, 3)? as u32,
        )
    } else {
        // On 32-bit x86, LARGE_INTEGER is passed as two 32-bit stack slots (lo, hi).
        let lo = read_win_arg(cpu, mmu, isa, 1)? & 0xffff_ffff;
        let hi = read_win_arg(cpu, mmu, isa, 2)? & 0xffff_ffff;
        let dist = ((hi << 32) | lo) as i64;
        (
            dist,
            read_win_arg(cpu, mmu, isa, 3)?,
            read_win_arg(cpu, mmu, isa, 4)? as u32,
        )
    };
    let Some(file) = env.files.get_mut(&handle) else {
        env.set_last_error(mmu, space, ERROR_INVALID_HANDLE);
        return Ok(ApiOutcome::Return(0));
    };
    let base: i64 = match method {
        FILE_BEGIN => 0,
        FILE_CURRENT => file.pos as i64,
        FILE_END => file.data.len() as i64,
        _ => {
            env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
            return Ok(ApiOutcome::Return(0));
        }
    };
    let Some(next) = base.checked_add(dist).filter(|&p| p >= 0) else {
        env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
        return Ok(ApiOutcome::Return(0));
    };
    file.pos = next as u64;
    if new_ptr != 0
        && mmu
            .write_int(
                Address::new(space, new_ptr),
                u128::from(file.pos),
                8,
                Endianness::Little,
            )
            .is_err()
    {
        env.set_last_error(mmu, space, ERROR_INVALID_PARAMETER);
        return Ok(ApiOutcome::Return(0));
    }
    Ok(ApiOutcome::Return(1))
}

fn handle_heap_create(
    env: &mut Win32UserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
) -> Result<ApiOutcome, EmuExit> {
    let base = env.next_heap_handle;
    let limit = if env.is_64 {
        0x0000_7FFF_0000_0000u64
    } else {
        0x7000_0000u64
    };
    let Some(end) = base.checked_add(0x1_0000) else {
        env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
        return Ok(ApiOutcome::Return(0));
    };
    if end > limit || mmu.has_any_mapped_in_range(space, base, end) {
        env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
        return Ok(ApiOutcome::Return(0));
    }
    env.next_heap_handle = base.saturating_add(0x0100_0000);
    if mmu
        .map_range(
            Address::new(space, base),
            0x1_0000,
            PagePerm::RW | PagePerm::INIT,
        )
        .is_err()
    {
        env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
        return Ok(ApiOutcome::Return(0));
    }
    let _prev = env.heaps.insert(
        base,
        Win32Heap {
            cursor: base + 0x100,
            mapped_end: base + 0x1_0000,
            blocks: BTreeMap::new(),
        },
    );
    Ok(ApiOutcome::Return(base))
}

fn handle_get_module_handle(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    wide: bool,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let ptr = read_win_arg(cpu, mmu, isa, 0)?;
    if ptr == 0 {
        return Ok(ApiOutcome::Return(env.image_base));
    }
    let name = if wide {
        read_guest_utf16(mmu, space, ptr, 512)
    } else {
        read_guest_cstr(mmu, space, ptr, 512)
    };
    let Some(name) = name else {
        env.set_last_error(mmu, space, ERROR_MOD_NOT_FOUND);
        return Ok(ApiOutcome::Return(0));
    };
    let fam = crate::win32_user::normalize_dll_family(&name);
    let h = match fam.as_str() {
        "kernel32" => env.kernel32_base(),
        "ntdll" => env.ntdll_base(),
        "crt" => env.crt_base(),
        _ => {
            env.set_last_error(mmu, space, ERROR_MOD_NOT_FOUND);
            0
        }
    };
    Ok(ApiOutcome::Return(h))
}

fn handle_get_proc_address(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let module = read_win_arg(cpu, mmu, isa, 0)?;
    let proc_ptr = read_win_arg(cpu, mmu, isa, 1)?;
    let dll = if module == env.kernel32_base() {
        "kernel32"
    } else if module == env.ntdll_base() {
        "ntdll"
    } else if module == env.crt_base() {
        "crt"
    } else {
        env.set_last_error(mmu, space, ERROR_MOD_NOT_FOUND);
        return Ok(ApiOutcome::Return(0));
    };
    if proc_ptr < 0x1_0000 {
        env.set_last_error(mmu, space, ERROR_PROC_NOT_FOUND);
        return Ok(ApiOutcome::Return(0));
    }
    let Some(fn_name) = read_guest_cstr(mmu, space, proc_ptr, 256) else {
        env.set_last_error(mmu, space, ERROR_PROC_NOT_FOUND);
        return Ok(ApiOutcome::Return(0));
    };
    if !is_known_export(dll, &fn_name) {
        env.set_last_error(mmu, space, ERROR_PROC_NOT_FOUND);
        return Ok(ApiOutcome::Return(0));
    }
    match env.alloc_api_stub(mmu, space, dll, &fn_name) {
        Ok(stub) => Ok(ApiOutcome::Return(stub)),
        Err(_fault) => {
            env.set_last_error(mmu, space, ERROR_NOT_ENOUGH_MEMORY);
            Ok(ApiOutcome::Return(0))
        }
    }
}

fn is_known_export(dll: &str, name: &str) -> bool {
    match dll {
        "kernel32" => matches!(
            name,
            "GetStdHandle"
                | "WriteFile"
                | "WriteConsoleA"
                | "WriteConsoleW"
                | "ReadFile"
                | "CreateFileA"
                | "CreateFileW"
                | "CloseHandle"
                | "GetFileSizeEx"
                | "SetFilePointerEx"
                | "GetCommandLineA"
                | "GetCommandLineW"
                | "GetEnvironmentStringsA"
                | "GetEnvironmentStringsW"
                | "FreeEnvironmentStringsA"
                | "FreeEnvironmentStringsW"
                | "GetProcessHeap"
                | "HeapCreate"
                | "HeapAlloc"
                | "HeapReAlloc"
                | "HeapFree"
                | "HeapDestroy"
                | "VirtualAlloc"
                | "VirtualFree"
                | "VirtualProtect"
                | "GetModuleHandleA"
                | "GetModuleHandleW"
                | "GetProcAddress"
                | "GetCurrentProcessId"
                | "GetCurrentThreadId"
                | "GetCurrentProcess"
                | "GetSystemTimeAsFileTime"
                | "QueryPerformanceCounter"
                | "QueryPerformanceFrequency"
                | "GetLastError"
                | "SetLastError"
                | "ExitProcess"
                | "TerminateProcess"
                | "IsDebuggerPresent"
                | "TlsAlloc"
                | "TlsGetValue"
                | "TlsSetValue"
                | "TlsFree"
        ),
        "ntdll" => matches!(
            name,
            "NtAllocateVirtualMemory"
                | "ZwAllocateVirtualMemory"
                | "NtFreeVirtualMemory"
                | "ZwFreeVirtualMemory"
                | "NtProtectVirtualMemory"
                | "ZwProtectVirtualMemory"
                | "NtWriteFile"
                | "ZwWriteFile"
                | "NtReadFile"
                | "ZwReadFile"
                | "NtClose"
                | "ZwClose"
                | "NtTerminateProcess"
                | "ZwTerminateProcess"
                | "RtlAllocateHeap"
                | "RtlFreeHeap"
                | "RtlReAllocateHeap"
                | "RtlExitUserProcess"
        ),
        "crt" => matches!(
            name,
            "puts"
                | "putchar"
                | "printf"
                | "malloc"
                | "calloc"
                | "realloc"
                | "free"
                | "strlen"
                | "memcpy"
                | "memset"
                | "exit"
                | "_exit"
                | "__acrt_iob_func"
        ),
        _ => false,
    }
}
