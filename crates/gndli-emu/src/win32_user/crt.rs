// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ucrtbase.dll` / `msvcrt.dll` C runtime shims for [`Win32UserEnv`].

use std::fmt::Write as _;

use gndli_core::Address;
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::mem::SoftMmu;
use crate::state::CpuState;
use crate::win32_user::{ApiOutcome, Win32UserEnv, read_guest_cstr, read_win_arg};

/// Hard output cap for a single `printf` formatting call (64 KiB).
const MAX_PRINTF_OUTPUT: usize = 64 * 1024;
/// Hard byte cap for `strlen`/`memcpy`/`memset` in CRT shims (16 MiB).
const MAX_CRT_MEM_OP: usize = 16 * 1024 * 1024;

/// Dispatch a `ucrtbase.dll` / `msvcrt.dll` API call.
pub(crate) fn dispatch_crt(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    name: &str,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    match name {
        "puts" => {
            let ptr = read_win_arg(cpu, mmu, isa, 0)?;
            let Some(mut text) = read_guest_cstr(mmu, space, ptr, MAX_PRINTF_OUTPUT) else {
                return Ok(ApiOutcome::Return((-1i32) as u32 as u64));
            };
            text.push('\n');
            env.write_stdout(text.as_bytes());
            Ok(ApiOutcome::Return(text.len() as u64))
        }
        "putchar" => {
            let ch = (read_win_arg(cpu, mmu, isa, 0)? & 0xff) as u8;
            env.write_stdout(&[ch]);
            Ok(ApiOutcome::Return(u64::from(ch)))
        }
        "printf" => handle_printf(env, cpu, mmu, isa),
        "malloc" => {
            let size = read_win_arg(cpu, mmu, isa, 0)?;
            let heap = env.default_heap_handle;
            let ptr = env
                .heap_alloc_inner(mmu, space, heap, size, false)
                .unwrap_or(0);
            Ok(ApiOutcome::Return(ptr))
        }
        "calloc" => {
            let nmemb = read_win_arg(cpu, mmu, isa, 0)?;
            let size = read_win_arg(cpu, mmu, isa, 1)?;
            let heap = env.default_heap_handle;
            let ptr = nmemb
                .checked_mul(size)
                .and_then(|total| env.heap_alloc_inner(mmu, space, heap, total, true))
                .unwrap_or(0);
            Ok(ApiOutcome::Return(ptr))
        }
        "realloc" => {
            let old = read_win_arg(cpu, mmu, isa, 0)?;
            let size = read_win_arg(cpu, mmu, isa, 1)?;
            let heap = env.default_heap_handle;
            let ptr = env
                .heap_realloc_inner(mmu, space, heap, old, size, false)
                .unwrap_or(0);
            Ok(ApiOutcome::Return(ptr))
        }
        "free" => {
            let ptr = read_win_arg(cpu, mmu, isa, 0)?;
            let heap = env.default_heap_handle;
            let _freed = env.heap_free_inner(heap, ptr);
            Ok(ApiOutcome::Return(0))
        }
        "strlen" => {
            let ptr = read_win_arg(cpu, mmu, isa, 0)?;
            if ptr == 0 {
                return Ok(ApiOutcome::Return(0));
            }
            let mut len = 0usize;
            while len < MAX_CRT_MEM_OP {
                let mut b = [0u8; 1];
                let Some(at) = ptr.checked_add(len as u64) else {
                    break;
                };
                if mmu.read_bytes(Address::new(space, at), &mut b).is_err() || b[0] == 0 {
                    break;
                }
                len += 1;
            }
            Ok(ApiOutcome::Return(len as u64))
        }
        "memcpy" => {
            let dst = read_win_arg(cpu, mmu, isa, 0)?;
            let src = read_win_arg(cpu, mmu, isa, 1)?;
            let len = (read_win_arg(cpu, mmu, isa, 2)? as usize).min(MAX_CRT_MEM_OP);
            if len > 0 {
                let mut buf = vec![0u8; len];
                mmu.read_bytes(Address::new(space, src), &mut buf)
                    .map_err(|f| f.into_emu_exit())?;
                mmu.write_bytes(Address::new(space, dst), &buf)
                    .map_err(|f| f.into_emu_exit())?;
            }
            Ok(ApiOutcome::Return(dst))
        }
        "memset" => {
            let dst = read_win_arg(cpu, mmu, isa, 0)?;
            let val = (read_win_arg(cpu, mmu, isa, 1)? & 0xff) as u8;
            let len = (read_win_arg(cpu, mmu, isa, 2)? as usize).min(MAX_CRT_MEM_OP);
            if len > 0 {
                let buf = vec![val; len];
                mmu.write_bytes(Address::new(space, dst), &buf)
                    .map_err(|f| f.into_emu_exit())?;
            }
            Ok(ApiOutcome::Return(dst))
        }
        "exit" | "_exit" => {
            let code = read_win_arg(cpu, mmu, isa, 0)? as i32;
            Ok(ApiOutcome::Exit(code))
        }
        "__acrt_iob_func" => {
            let idx = read_win_arg(cpu, mmu, isa, 0)?;
            let ptr = if idx < 3 && env.iob_table_addr != 0 {
                env.iob_table_addr + idx * 64
            } else {
                0
            };
            Ok(ApiOutcome::Return(ptr))
        }
        other => Err(EmuExit::HostTrap(format!(
            "unimplemented CRT API `{other}`"
        ))),
    }
}

fn handle_printf(
    env: &mut Win32UserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<ApiOutcome, EmuExit> {
    let space = isa.default_space;
    let fmt_ptr = read_win_arg(cpu, mmu, isa, 0)?;
    let Some(fmt) = read_guest_cstr(mmu, space, fmt_ptr, 4096) else {
        return Ok(ApiOutcome::Return((-1i32) as u32 as u64));
    };
    let mut out = String::new();
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut arg_idx = 1usize;
    while i < bytes.len() && out.len() < MAX_PRINTF_OUTPUT {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        // Parse optional flags, width, precision, and length modifiers safely.
        let mut zero_pad = false;
        let mut left_align = false;
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            if bytes[i] == b'0' {
                zero_pad = true;
            } else if bytes[i] == b'-' {
                left_align = true;
            }
            i += 1;
        }
        let mut width: usize = 0;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            width = width
                .saturating_mul(10)
                .saturating_add(usize::from(bytes[i] - b'0'));
            i += 1;
        }
        width = width.min(256);
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let mut is_64_int = false;
        if i + 2 < bytes.len() && &bytes[i..i + 3] == b"I64" {
            is_64_int = true;
            i += 3;
        } else {
            let mut l_count = 0usize;
            while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z' | b'j' | b't') {
                match bytes[i] {
                    b'l' => {
                        l_count += 1;
                        if l_count >= 2 {
                            is_64_int = true;
                        }
                    }
                    b'j' => is_64_int = true,
                    b'z' | b't' if env.is_64 => is_64_int = true,
                    _ => {}
                }
                i += 1;
            }
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        let val = if !env.is_64 && is_64_int && matches!(spec, b'd' | b'i' | b'u' | b'x' | b'X') {
            let lo = read_win_arg(cpu, mmu, isa, arg_idx).unwrap_or(0) & 0xffff_ffff;
            let hi = read_win_arg(cpu, mmu, isa, arg_idx + 1).unwrap_or(0) & 0xffff_ffff;
            arg_idx += 2;
            (hi << 32) | lo
        } else {
            let v = read_win_arg(cpu, mmu, isa, arg_idx).unwrap_or(0);
            arg_idx += 1;
            v
        };
        let mut piece = String::new();
        match spec {
            b'd' | b'i' => {
                if is_64_int {
                    let _w = write!(piece, "{}", val as i64);
                } else {
                    let _w = write!(piece, "{}", val as u32 as i32);
                }
            }
            b'u' => {
                if is_64_int {
                    let _w = write!(piece, "{val}");
                } else {
                    let _w = write!(piece, "{}", val as u32);
                }
            }
            b'x' => {
                if is_64_int {
                    let _w = write!(piece, "{val:x}");
                } else {
                    let _w = write!(piece, "{:x}", val as u32);
                }
            }
            b'X' => {
                if is_64_int {
                    let _w = write!(piece, "{val:X}");
                } else {
                    let _w = write!(piece, "{:X}", val as u32);
                }
            }
            b'p' => {
                let _w = write!(piece, "0x{val:x}");
            }
            b'c' => {
                piece.push((val & 0xff) as u8 as char);
            }
            b's' => {
                let s =
                    read_guest_cstr(mmu, space, val, 4096).unwrap_or_else(|| "(null)".to_string());
                piece.push_str(&s);
            }
            other => {
                piece.push('%');
                piece.push(other as char);
            }
        }
        let pad_len = width.saturating_sub(piece.len());
        let pad_ch = if zero_pad && !left_align { '0' } else { ' ' };
        if !left_align {
            for _ in 0..pad_len {
                if out.len() >= MAX_PRINTF_OUTPUT {
                    break;
                }
                out.push(pad_ch);
            }
        }
        let rem = MAX_PRINTF_OUTPUT.saturating_sub(out.len());
        let mut take = piece.len().min(rem);
        while take > 0 && !piece.is_char_boundary(take) {
            take -= 1;
        }
        out.push_str(&piece[..take]);
        if left_align {
            for _ in 0..pad_len {
                if out.len() >= MAX_PRINTF_OUTPUT {
                    break;
                }
                out.push(' ');
            }
        }
    }
    env.write_stdout(out.as_bytes());
    Ok(ApiOutcome::Return(out.len() as u64))
}
