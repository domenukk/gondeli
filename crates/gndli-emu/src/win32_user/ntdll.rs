// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ntdll.dll` exports and direct NT `syscall` / `int 0x2e` dispatcher for [`Win32UserEnv`].

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::mem::SoftMmu;
use crate::state::CpuState;
use crate::win32_user::kernel32::{close_handle_inner, read_handle_bytes, write_handle_bytes};
use crate::win32_user::{
    ApiOutcome, MAX_IO_CHUNK, Win32UserEnv, read_nt_syscall_arg, read_win_arg,
};

/// `STATUS_SUCCESS`.
pub const STATUS_SUCCESS: u64 = 0x0000_0000;
/// `STATUS_INVALID_HANDLE`.
pub const STATUS_INVALID_HANDLE: u64 = 0xc000_0008;
/// `STATUS_INVALID_PARAMETER`.
pub const STATUS_INVALID_PARAMETER: u64 = 0xc000_000d;
/// `STATUS_NO_MEMORY`.
pub const STATUS_NO_MEMORY: u64 = 0xc000_0017;
/// `STATUS_ACCESS_DENIED`.
pub const STATUS_ACCESS_DENIED: u64 = 0xc000_0022;
/// `STATUS_NOT_IMPLEMENTED`.
pub const STATUS_NOT_IMPLEMENTED: u64 = 0xc000_0002;

/// Canonical Windows 10/11 x64 SSN for `NtReadFile`.
pub const SSN_NT_READ_FILE: u32 = 0x0006;
/// Canonical Windows 10/11 x64 SSN for `NtWriteFile`.
pub const SSN_NT_WRITE_FILE: u32 = 0x0008;
/// Canonical Windows 10/11 x64 SSN for `NtClose`.
pub const SSN_NT_CLOSE: u32 = 0x000f;
/// Canonical Windows 10/11 x64 SSN for `NtAllocateVirtualMemory`.
pub const SSN_NT_ALLOCATE_VIRTUAL_MEMORY: u32 = 0x0018;
/// Canonical Windows 10/11 x64 SSN for `NtFreeVirtualMemory`.
pub const SSN_NT_FREE_VIRTUAL_MEMORY: u32 = 0x001e;
/// Canonical Windows 10/11 x64 SSN for `NtTerminateProcess`.
pub const SSN_NT_TERMINATE_PROCESS: u32 = 0x002c;
/// Canonical Windows 10/11 x64 SSN for `NtProtectVirtualMemory`.
pub const SSN_NT_PROTECT_VIRTUAL_MEMORY: u32 = 0x0050;

const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;

#[derive(Clone, Copy)]
enum ArgSource {
    Call,
    Syscall,
}

fn read_arg(
    src: ArgSource,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    idx: usize,
) -> Result<u64, EmuExit> {
    match src {
        ArgSource::Call => read_win_arg(cpu, mmu, isa, idx),
        ArgSource::Syscall => read_nt_syscall_arg(cpu, mmu, isa, idx),
    }
}

/// Dispatch an imported `ntdll.dll` export call.
pub(crate) fn dispatch_ntdll_export(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    name: &str,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    match name {
        "NtAllocateVirtualMemory" | "ZwAllocateVirtualMemory" => {
            nt_allocate_virtual_memory(env, cpu, mmu, isa, ArgSource::Call)
        }
        "NtFreeVirtualMemory" | "ZwFreeVirtualMemory" => {
            nt_free_virtual_memory(env, cpu, mmu, isa, ArgSource::Call)
        }
        "NtProtectVirtualMemory" | "ZwProtectVirtualMemory" => {
            nt_protect_virtual_memory(env, cpu, mmu, isa, ArgSource::Call)
        }
        "NtWriteFile" | "ZwWriteFile" => nt_write_file(env, cpu, mmu, isa, ArgSource::Call),
        "NtReadFile" | "ZwReadFile" => nt_read_file(env, cpu, mmu, isa, ArgSource::Call),
        "NtClose" | "ZwClose" => nt_close(env, cpu, mmu, isa, ArgSource::Call),
        "NtTerminateProcess" | "ZwTerminateProcess" => {
            nt_terminate_process(cpu, mmu, isa, ArgSource::Call)
        }
        "RtlAllocateHeap" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let flags = read_win_arg(cpu, mmu, isa, 1)? as u32;
            let size = read_win_arg(cpu, mmu, isa, 2)?;
            let ptr = env
                .heap_alloc_inner(mmu, space, h, size, (flags & HEAP_ZERO_MEMORY) != 0)
                .unwrap_or(0);
            Ok(ApiOutcome::Return(ptr))
        }
        "RtlFreeHeap" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let _flags = read_win_arg(cpu, mmu, isa, 1)?;
            let ptr = read_win_arg(cpu, mmu, isa, 2)?;
            Ok(ApiOutcome::Return(u64::from(env.heap_free_inner(h, ptr))))
        }
        "RtlReAllocateHeap" => {
            let h = read_win_arg(cpu, mmu, isa, 0)?;
            let flags = read_win_arg(cpu, mmu, isa, 1)? as u32;
            let old = read_win_arg(cpu, mmu, isa, 2)?;
            let size = read_win_arg(cpu, mmu, isa, 3)?;
            let ptr = env
                .heap_realloc_inner(mmu, space, h, old, size, (flags & HEAP_ZERO_MEMORY) != 0)
                .unwrap_or(0);
            Ok(ApiOutcome::Return(ptr))
        }
        "RtlExitUserProcess" => {
            let code = read_win_arg(cpu, mmu, isa, 0)? as i32;
            Ok(ApiOutcome::Exit(code))
        }
        other => Err(EmuExit::HostTrap(format!(
            "unimplemented ntdll API `{other}`"
        ))),
    }
}

/// Dispatch a direct NT `syscall` / `int 0x2e` system service number.
pub(crate) fn dispatch_nt_syscall(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    ssn: u32,
) -> Result<ApiOutcome, EmuExit> {
    match ssn {
        SSN_NT_READ_FILE => nt_read_file(env, cpu, mmu, isa, ArgSource::Syscall),
        SSN_NT_WRITE_FILE => nt_write_file(env, cpu, mmu, isa, ArgSource::Syscall),
        SSN_NT_CLOSE => nt_close(env, cpu, mmu, isa, ArgSource::Syscall),
        SSN_NT_ALLOCATE_VIRTUAL_MEMORY => {
            nt_allocate_virtual_memory(env, cpu, mmu, isa, ArgSource::Syscall)
        }
        SSN_NT_FREE_VIRTUAL_MEMORY => {
            nt_free_virtual_memory(env, cpu, mmu, isa, ArgSource::Syscall)
        }
        SSN_NT_TERMINATE_PROCESS => nt_terminate_process(cpu, mmu, isa, ArgSource::Syscall),
        SSN_NT_PROTECT_VIRTUAL_MEMORY => {
            nt_protect_virtual_memory(env, cpu, mmu, isa, ArgSource::Syscall)
        }
        _ => Ok(ApiOutcome::Return(STATUS_NOT_IMPLEMENTED)),
    }
}

fn ptr_width(env: &Win32UserEnv) -> usize {
    if env.is_64 { 8 } else { 4 }
}

fn write_io_status_block(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    is_64: bool,
    iosb_ptr: u64,
    status: u64,
    info: u64,
) {
    if iosb_ptr == 0 {
        return;
    }
    let w = if is_64 { 8usize } else { 4usize };
    let _ok1 = mmu.write_int(
        Address::new(space, iosb_ptr),
        u128::from(status),
        w,
        Endianness::Little,
    );
    let _ok2 = mmu.write_int(
        Address::new(space, iosb_ptr + w as u64),
        u128::from(info),
        w,
        Endianness::Little,
    );
}

fn nt_allocate_virtual_memory(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let w = ptr_width(env);
    let _proc = read_arg(src, cpu, mmu, isa, 0)?;
    let base_ptr = read_arg(src, cpu, mmu, isa, 1)?;
    let _zero_bits = read_arg(src, cpu, mmu, isa, 2)?;
    let size_ptr = read_arg(src, cpu, mmu, isa, 3)?;
    let _alloc_type = read_arg(src, cpu, mmu, isa, 4)?;
    let protect = read_arg(src, cpu, mmu, isa, 5)? as u32;
    if base_ptr == 0 || size_ptr == 0 {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    }
    let Ok(hint) = mmu
        .read_int(Address::new(space, base_ptr), w, Endianness::Little)
        .map(|v| v as u64)
    else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    let Ok(req_size) = mmu
        .read_int(Address::new(space, size_ptr), w, Endianness::Little)
        .map(|v| v as u64)
    else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    let Some((base, len)) = env.virtual_alloc_inner(mmu, space, hint, req_size, protect) else {
        return Ok(ApiOutcome::Return(STATUS_NO_MEMORY));
    };
    if mmu
        .write_int(
            Address::new(space, base_ptr),
            u128::from(base),
            w,
            Endianness::Little,
        )
        .is_err()
        || mmu
            .write_int(
                Address::new(space, size_ptr),
                u128::from(len),
                w,
                Endianness::Little,
            )
            .is_err()
    {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    }
    Ok(ApiOutcome::Return(STATUS_SUCCESS))
}

fn nt_free_virtual_memory(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let w = ptr_width(env);
    let _proc = read_arg(src, cpu, mmu, isa, 0)?;
    let base_ptr = read_arg(src, cpu, mmu, isa, 1)?;
    let size_ptr = read_arg(src, cpu, mmu, isa, 2)?;
    let _free_type = read_arg(src, cpu, mmu, isa, 3)?;
    if base_ptr == 0 || size_ptr == 0 {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    }
    let Ok(base) = mmu
        .read_int(Address::new(space, base_ptr), w, Endianness::Little)
        .map(|v| v as u64)
    else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    let Ok(size) = mmu
        .read_int(Address::new(space, size_ptr), w, Endianness::Little)
        .map(|v| v as u64)
    else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    if env.virtual_free_inner(mmu, space, base, size) {
        Ok(ApiOutcome::Return(STATUS_SUCCESS))
    } else {
        Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER))
    }
}

fn nt_protect_virtual_memory(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let w = ptr_width(env);
    let _proc = read_arg(src, cpu, mmu, isa, 0)?;
    let base_ptr = read_arg(src, cpu, mmu, isa, 1)?;
    let size_ptr = read_arg(src, cpu, mmu, isa, 2)?;
    let new_prot = read_arg(src, cpu, mmu, isa, 3)? as u32;
    let old_ptr = read_arg(src, cpu, mmu, isa, 4)?;
    if base_ptr == 0 || size_ptr == 0 || old_ptr == 0 {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    }
    let Ok(base) = mmu
        .read_int(Address::new(space, base_ptr), w, Endianness::Little)
        .map(|v| v as u64)
    else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    let Ok(size) = mmu
        .read_int(Address::new(space, size_ptr), w, Endianness::Little)
        .map(|v| v as u64)
    else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    let Some(old) = env.virtual_protect_inner(mmu, space, base, size, new_prot) else {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    };
    if mmu
        .write_int(
            Address::new(space, old_ptr),
            u128::from(old),
            4,
            Endianness::Little,
        )
        .is_err()
    {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    }
    Ok(ApiOutcome::Return(STATUS_SUCCESS))
}

fn nt_write_file(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_arg(src, cpu, mmu, isa, 0)?;
    let iosb = read_arg(src, cpu, mmu, isa, 4)?;
    let buf_addr = read_arg(src, cpu, mmu, isa, 5)?;
    let len = (read_arg(src, cpu, mmu, isa, 6)? as u32 as usize).min(MAX_IO_CHUNK);
    let mut data = vec![0u8; len];
    if len > 0
        && mmu
            .read_bytes(Address::new(space, buf_addr), &mut data)
            .is_err()
    {
        return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
    }
    match write_handle_bytes(env, handle, &data) {
        Ok(n) => {
            write_io_status_block(mmu, space, env.is_64, iosb, STATUS_SUCCESS, n as u64);
            Ok(ApiOutcome::Return(STATUS_SUCCESS))
        }
        Err(_win_err) => Ok(ApiOutcome::Return(STATUS_INVALID_HANDLE)),
    }
}

fn nt_read_file(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let handle = read_arg(src, cpu, mmu, isa, 0)?;
    let iosb = read_arg(src, cpu, mmu, isa, 4)?;
    let buf_addr = read_arg(src, cpu, mmu, isa, 5)?;
    let len = (read_arg(src, cpu, mmu, isa, 6)? as u32 as usize).min(MAX_IO_CHUNK);
    match read_handle_bytes(env, handle, len) {
        Ok(chunk) => {
            if !chunk.is_empty()
                && mmu
                    .write_bytes(Address::new(space, buf_addr), &chunk)
                    .is_err()
            {
                return Ok(ApiOutcome::Return(STATUS_INVALID_PARAMETER));
            }
            write_io_status_block(
                mmu,
                space,
                env.is_64,
                iosb,
                STATUS_SUCCESS,
                chunk.len() as u64,
            );
            Ok(ApiOutcome::Return(STATUS_SUCCESS))
        }
        Err(err) => {
            let st = if err == crate::win32_user::ERROR_ACCESS_DENIED {
                STATUS_ACCESS_DENIED
            } else {
                STATUS_INVALID_HANDLE
            };
            Ok(ApiOutcome::Return(st))
        }
    }
}

fn nt_close(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let handle = read_arg(src, cpu, mmu, isa, 0)?;
    if close_handle_inner(env, handle) {
        Ok(ApiOutcome::Return(STATUS_SUCCESS))
    } else {
        Ok(ApiOutcome::Return(STATUS_INVALID_HANDLE))
    }
}

fn nt_terminate_process(
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    src: ArgSource,
) -> Result<ApiOutcome, EmuExit> {
    let _proc = read_arg(src, cpu, mmu, isa, 0)?;
    let status = read_arg(src, cpu, mmu, isa, 1)? as i32;
    Ok(ApiOutcome::Exit(status))
}
