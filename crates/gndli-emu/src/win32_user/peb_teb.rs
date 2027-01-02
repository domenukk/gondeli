// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synthetic Windows `TEB`, `PEB`, `RTL_USER_PROCESS_PARAMETERS`, `PEB_LDR_DATA`,
//! command-line strings, UTF-16LE environment block, and CRT `__acrt_iob_func` table.

use gndli_core::{Address, AddressSpaceId, Endianness};

use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::win32_user::{
    WIN32_STDERR_HANDLE, WIN32_STDIN_HANDLE, WIN32_STDOUT_HANDLE, Win32UserEnv,
};

/// 64-bit synthetic metadata layout base (TEB/PEB/ProcessParameters/Ldr/Strings/IOB).
pub(crate) const WIN64_META_BASE: u64 = 0x0000_7FFF_F100_0000;
/// 32-bit synthetic metadata layout base.
pub(crate) const WIN32_META_BASE: u64 = 0x7EFD_0000;

/// Total size of the metadata block mapped for TEB, PEB, LDR, ProcessParameters, and strings.
pub(crate) const META_REGION_BYTES: u64 = 0x1_0000; // 64 KiB (16 pages)

const OFF_TEB: u64 = 0x0000;
const OFF_PEB: u64 = 0x2000;
const OFF_PROC_PARAMS: u64 = 0x3000;
const OFF_LDR: u64 = 0x4000;
const OFF_IOB: u64 = 0x5000;
const OFF_STRINGS: u64 = 0x6000;

/// Parameters for populating the synthetic TEB/PEB metadata region.
pub(crate) struct PebTebSpec<'a> {
    pub is_64: bool,
    pub image_base: u64,
    pub image_size: u32,
    pub entry_point: u64,
    pub stack_base: u64,
    pub stack_top: u64,
    pub default_heap: u64,
    pub argv: &'a [&'a str],
    pub envp: &'a [&'a str],
}

struct MetaLayout {
    teb: u64,
    peb: u64,
    params: u64,
    ldr: u64,
    k32_base: u64,
    ntdll_base: u64,
    pid: u32,
    tid: u32,
}

struct ProcParamStrings {
    img_addr: u64,
    img_bytes: u16,
    cmd_addr: u64,
    cmd_bytes: u16,
    env_addr: u64,
}

struct StringArena<'a> {
    mmu: &'a mut SoftMmu,
    space: AddressSpaceId,
    cursor: u64,
    limit: u64,
}

impl StringArena<'_> {
    fn write_ansi(&mut self, text: &str) -> Result<u64, String> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        let addr = self.cursor;
        let next = addr
            .checked_add(bytes.len() as u64)
            .filter(|&e| e <= self.limit)
            .ok_or_else(|| "PEB string arena overflow".to_string())?;
        self.mmu
            .write_bytes(Address::new(self.space, addr), &bytes)
            .map_err(|e| format!("write ANSI string failed: {e}"))?;
        self.cursor = (next + 7) & !7;
        Ok(addr)
    }

    fn write_utf16(&mut self, text: &str) -> Result<(u64, u16), String> {
        let mut bytes = Vec::with_capacity((text.len() + 1) * 2);
        for u in text.encode_utf16() {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        let byte_len = u16::try_from(bytes.len()).unwrap_or(u16::MAX - 2);
        bytes.extend_from_slice(&0u16.to_le_bytes());
        let addr = (self.cursor + 1) & !1;
        let next = addr
            .checked_add(bytes.len() as u64)
            .filter(|&e| e <= self.limit)
            .ok_or_else(|| "PEB UTF-16 string arena overflow".to_string())?;
        self.mmu
            .write_bytes(Address::new(self.space, addr), &bytes)
            .map_err(|e| format!("write UTF-16 string failed: {e}"))?;
        self.cursor = (next + 7) & !7;
        Ok((addr, byte_len))
    }

    fn write_env_utf16(&mut self, envp: &[&str]) -> Result<u64, String> {
        let mut bytes = Vec::new();
        for entry in envp {
            for u in entry.encode_utf16() {
                bytes.extend_from_slice(&u.to_le_bytes());
            }
            bytes.extend_from_slice(&0u16.to_le_bytes());
        }
        if bytes.is_empty() {
            bytes.extend_from_slice(&0u16.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        let addr = (self.cursor + 1) & !1;
        let next = addr
            .checked_add(bytes.len() as u64)
            .filter(|&e| e <= self.limit)
            .ok_or_else(|| "PEB UTF-16 env arena overflow".to_string())?;
        self.mmu
            .write_bytes(Address::new(self.space, addr), &bytes)
            .map_err(|e| format!("write UTF-16 env failed: {e}"))?;
        self.cursor = (next + 7) & !7;
        Ok(addr)
    }

    fn write_env_ansi(&mut self, envp: &[&str]) -> Result<u64, String> {
        let mut bytes = Vec::new();
        for entry in envp {
            bytes.extend_from_slice(entry.as_bytes());
            bytes.push(0);
        }
        if bytes.is_empty() {
            bytes.push(0);
        }
        bytes.push(0);
        let addr = self.cursor;
        let next = addr
            .checked_add(bytes.len() as u64)
            .filter(|&e| e <= self.limit)
            .ok_or_else(|| "PEB ANSI env arena overflow".to_string())?;
        self.mmu
            .write_bytes(Address::new(self.space, addr), &bytes)
            .map_err(|e| format!("write ANSI env failed: {e}"))?;
        self.cursor = (next + 7) & !7;
        Ok(addr)
    }
}

/// Populate the synthetic TEB, PEB, ProcessParameters, Ldr, command lines, environment block,
/// and CRT `__acrt_iob_func` table in `mmu`, updating `env` pointers.
pub(crate) fn init_peb_teb(
    env: &mut Win32UserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    spec: &PebTebSpec<'_>,
) -> Result<(), String> {
    let meta_base = if spec.is_64 {
        WIN64_META_BASE
    } else {
        WIN32_META_BASE
    };
    if !mmu.has_any_mapped_in_range(space, meta_base, meta_base + META_REGION_BYTES) {
        mmu.map_range(
            Address::new(space, meta_base),
            META_REGION_BYTES,
            PagePerm::RW | PagePerm::INIT,
        )
        .map_err(|e| format!("map PEB/TEB region failed: {e}"))?;
    }

    let layout = MetaLayout {
        teb: meta_base + OFF_TEB,
        peb: meta_base + OFF_PEB,
        params: meta_base + OFF_PROC_PARAMS,
        ldr: meta_base + OFF_LDR,
        k32_base: env.kernel32_base(),
        ntdll_base: env.ntdll_base(),
        pid: env.pid,
        tid: env.tid,
    };
    let iob_addr = meta_base + OFF_IOB;
    for idx in 0u64..3 {
        write_u32(mmu, space, iob_addr + idx * 64 + 24, idx as u32)?;
    }

    let cmdline = format_win32_cmdline(spec.argv);
    let image_path = spec.argv.first().copied().unwrap_or("guest.exe");
    let mut arena = StringArena {
        mmu,
        space,
        cursor: meta_base + OFF_STRINGS,
        limit: meta_base + META_REGION_BYTES,
    };
    let cmdline_ansi_addr = arena.write_ansi(&cmdline)?;
    let (cmdline_wide_addr, cmdline_wide_bytes) = arena.write_utf16(&cmdline)?;
    let (img_wide_addr, img_wide_bytes) = arena.write_utf16(image_path)?;
    let env_wide_addr = arena.write_env_utf16(spec.envp)?;
    let env_ansi_addr = arena.write_env_ansi(spec.envp)?;

    let pstr = ProcParamStrings {
        img_addr: img_wide_addr,
        img_bytes: img_wide_bytes,
        cmd_addr: cmdline_wide_addr,
        cmd_bytes: cmdline_wide_bytes,
        env_addr: env_wide_addr,
    };

    if spec.is_64 {
        populate_teb64(arena.mmu, space, &layout, spec)?;
        populate_peb64(&mut arena, &layout, spec)?;
        populate_proc_params64(arena.mmu, space, layout.params, &pstr)?;
    } else {
        populate_teb32(arena.mmu, space, &layout, spec)?;
        populate_peb32(&mut arena, &layout, spec)?;
        populate_proc_params32(arena.mmu, space, layout.params, &pstr)?;
    }

    env.teb_addr = layout.teb;
    env.peb_addr = layout.peb;
    env.cmdline_ansi_addr = cmdline_ansi_addr;
    env.cmdline_wide_addr = cmdline_wide_addr;
    env.env_wide_addr = env_wide_addr;
    env.env_ansi_addr = env_ansi_addr;
    env.iob_table_addr = iob_addr;
    Ok(())
}

fn format_win32_cmdline(argv: &[&str]) -> String {
    if argv.is_empty() {
        return "guest.exe".to_string();
    }
    let mut out = String::new();
    for (i, arg) in argv.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let needs_quote = arg.is_empty() || arg.contains([' ', '\t', '"']);
        if needs_quote {
            out.push('"');
            for ch in arg.chars() {
                if ch == '"' {
                    out.push('\\');
                }
                out.push(ch);
            }
            out.push('"');
        } else {
            out.push_str(arg);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct LdrModuleSpec<'a> {
    base: u64,
    entry: u64,
    size: u32,
    name: &'a str,
}

fn build_ldr_modules<'a>(layout: &MetaLayout, spec: &'a PebTebSpec<'a>) -> [LdrModuleSpec<'a>; 3] {
    let main_name = spec.argv.first().copied().unwrap_or("guest.exe");
    [
        LdrModuleSpec {
            base: spec.image_base,
            entry: spec.entry_point,
            size: spec.image_size,
            name: main_name,
        },
        LdrModuleSpec {
            base: layout.ntdll_base,
            entry: layout.ntdll_base,
            size: PAGE_SIZE as u32,
            name: "ntdll.dll",
        },
        LdrModuleSpec {
            base: layout.k32_base,
            entry: layout.k32_base,
            size: PAGE_SIZE as u32,
            name: "kernel32.dll",
        },
    ]
}

fn populate_teb64(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    layout: &MetaLayout,
    spec: &PebTebSpec<'_>,
) -> Result<(), String> {
    let teb = layout.teb;
    write_u64(mmu, space, teb, u64::MAX)?;
    write_u64(mmu, space, teb + 0x08, spec.stack_top)?;
    write_u64(mmu, space, teb + 0x10, spec.stack_base)?;
    write_u64(mmu, space, teb + 0x30, teb)?;
    write_u64(mmu, space, teb + 0x40, u64::from(layout.pid))?;
    write_u64(mmu, space, teb + 0x48, u64::from(layout.tid))?;
    write_u64(mmu, space, teb + 0x60, layout.peb)?;
    write_u32(mmu, space, teb + 0x68, 0)
}

fn populate_teb32(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    layout: &MetaLayout,
    spec: &PebTebSpec<'_>,
) -> Result<(), String> {
    let teb = layout.teb;
    write_u32(mmu, space, teb, u32::MAX)?;
    write_u32(mmu, space, teb + 0x04, spec.stack_top as u32)?;
    write_u32(mmu, space, teb + 0x08, spec.stack_base as u32)?;
    write_u32(mmu, space, teb + 0x18, teb as u32)?;
    write_u32(mmu, space, teb + 0x20, layout.pid)?;
    write_u32(mmu, space, teb + 0x24, layout.tid)?;
    write_u32(mmu, space, teb + 0x30, layout.peb as u32)?;
    write_u32(mmu, space, teb + 0x34, 0)
}

fn populate_peb64(
    arena: &mut StringArena<'_>,
    layout: &MetaLayout,
    spec: &PebTebSpec<'_>,
) -> Result<(), String> {
    let space = arena.space;
    let peb = layout.peb;
    arena
        .mmu
        .write_bytes(Address::new(space, peb + 0x02), &[0u8])
        .map_err(|e| format!("write BeingDebugged failed: {e}"))?;
    write_u64(arena.mmu, space, peb + 0x10, spec.image_base)?;
    write_u64(arena.mmu, space, peb + 0x18, layout.ldr)?;
    write_u64(arena.mmu, space, peb + 0x20, layout.params)?;
    write_u64(arena.mmu, space, peb + 0x30, spec.default_heap)?;
    write_u32(arena.mmu, space, peb + 0x68, 0)?;
    write_u32(arena.mmu, space, peb + 0xb8, 1)?;
    write_u32(arena.mmu, space, peb + 0x118, 10)?;
    write_u32(arena.mmu, space, peb + 0x11c, 0)?;
    write_u16(arena.mmu, space, peb + 0x120, 19045)?;
    let modules = build_ldr_modules(layout, spec);
    populate_ldr64(arena, layout.ldr, &modules)
}

fn populate_ldr64(
    arena: &mut StringArena<'_>,
    ldr: u64,
    modules: &[LdrModuleSpec<'_>],
) -> Result<(), String> {
    let space = arena.space;
    write_u32(arena.mmu, space, ldr, 0x58)?;
    write_u32(arena.mmu, space, ldr + 0x04, 1)?;
    let nodes: Vec<u64> = (0..modules.len())
        .map(|i| ldr + 0x80 + (i as u64) * 0x100)
        .collect();
    for (list_head_off, node_link_off) in [(0x10u64, 0x00u64), (0x20, 0x10), (0x30, 0x20)] {
        let head = ldr + list_head_off;
        write_u64(arena.mmu, space, head, nodes[0] + node_link_off)?;
        write_u64(
            arena.mmu,
            space,
            head + 8,
            nodes[nodes.len() - 1] + node_link_off,
        )?;
        for (idx, &node) in nodes.iter().enumerate() {
            let cur = node + node_link_off;
            let flink = if idx + 1 < nodes.len() {
                nodes[idx + 1] + node_link_off
            } else {
                head
            };
            let blink = if idx > 0 {
                nodes[idx - 1] + node_link_off
            } else {
                head
            };
            write_u64(arena.mmu, space, cur, flink)?;
            write_u64(arena.mmu, space, cur + 8, blink)?;
        }
    }
    for (&node, m) in nodes.iter().zip(modules.iter()) {
        let (name_addr, name_bytes) = arena.write_utf16(m.name)?;
        write_u64(arena.mmu, space, node + 0x30, m.base)?;
        write_u64(arena.mmu, space, node + 0x38, m.entry)?;
        write_u32(arena.mmu, space, node + 0x40, m.size)?;
        write_unicode_string64(arena.mmu, space, node + 0x48, name_addr, name_bytes)?;
        write_unicode_string64(arena.mmu, space, node + 0x58, name_addr, name_bytes)?;
    }
    Ok(())
}

fn populate_peb32(
    arena: &mut StringArena<'_>,
    layout: &MetaLayout,
    spec: &PebTebSpec<'_>,
) -> Result<(), String> {
    let space = arena.space;
    let peb = layout.peb;
    arena
        .mmu
        .write_bytes(Address::new(space, peb + 0x02), &[0u8])
        .map_err(|e| format!("write BeingDebugged failed: {e}"))?;
    write_u32(arena.mmu, space, peb + 0x08, spec.image_base as u32)?;
    write_u32(arena.mmu, space, peb + 0x0c, layout.ldr as u32)?;
    write_u32(arena.mmu, space, peb + 0x10, layout.params as u32)?;
    write_u32(arena.mmu, space, peb + 0x18, spec.default_heap as u32)?;
    write_u32(arena.mmu, space, peb + 0x64, 1)?;
    let modules = build_ldr_modules(layout, spec);
    populate_ldr32(arena, layout.ldr, &modules)
}

fn populate_ldr32(
    arena: &mut StringArena<'_>,
    ldr: u64,
    modules: &[LdrModuleSpec<'_>],
) -> Result<(), String> {
    let space = arena.space;
    write_u32(arena.mmu, space, ldr, 0x30)?;
    write_u32(arena.mmu, space, ldr + 0x04, 1)?;
    let nodes: Vec<u64> = (0..modules.len())
        .map(|i| ldr + 0x80 + (i as u64) * 0x80)
        .collect();
    for (list_head_off, node_link_off) in [(0x0cu64, 0x00u64), (0x14, 0x08), (0x1c, 0x10)] {
        let head = ldr + list_head_off;
        write_u32(arena.mmu, space, head, (nodes[0] + node_link_off) as u32)?;
        write_u32(
            arena.mmu,
            space,
            head + 4,
            (nodes[nodes.len() - 1] + node_link_off) as u32,
        )?;
        for (idx, &node) in nodes.iter().enumerate() {
            let cur = node + node_link_off;
            let flink = if idx + 1 < nodes.len() {
                nodes[idx + 1] + node_link_off
            } else {
                head
            };
            let blink = if idx > 0 {
                nodes[idx - 1] + node_link_off
            } else {
                head
            };
            write_u32(arena.mmu, space, cur, flink as u32)?;
            write_u32(arena.mmu, space, cur + 4, blink as u32)?;
        }
    }
    for (&node, m) in nodes.iter().zip(modules.iter()) {
        let (name_addr, name_bytes) = arena.write_utf16(m.name)?;
        write_u32(arena.mmu, space, node + 0x18, m.base as u32)?;
        write_u32(arena.mmu, space, node + 0x1c, m.entry as u32)?;
        write_u32(arena.mmu, space, node + 0x20, m.size)?;
        write_unicode_string32(arena.mmu, space, node + 0x24, name_addr, name_bytes)?;
        write_unicode_string32(arena.mmu, space, node + 0x2c, name_addr, name_bytes)?;
    }
    Ok(())
}

fn populate_proc_params64(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    params: u64,
    s: &ProcParamStrings,
) -> Result<(), String> {
    write_u32(mmu, space, params, 0x100)?;
    write_u32(mmu, space, params + 0x04, 0x100)?;
    write_u64(mmu, space, params + 0x20, WIN32_STDIN_HANDLE)?;
    write_u64(mmu, space, params + 0x28, WIN32_STDOUT_HANDLE)?;
    write_u64(mmu, space, params + 0x30, WIN32_STDERR_HANDLE)?;
    write_unicode_string64(mmu, space, params + 0x60, s.img_addr, s.img_bytes)?;
    write_unicode_string64(mmu, space, params + 0x70, s.cmd_addr, s.cmd_bytes)?;
    write_u64(mmu, space, params + 0x80, s.env_addr)
}

fn populate_proc_params32(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    params: u64,
    s: &ProcParamStrings,
) -> Result<(), String> {
    write_u32(mmu, space, params, 0x80)?;
    write_u32(mmu, space, params + 0x04, 0x80)?;
    write_u32(mmu, space, params + 0x18, WIN32_STDIN_HANDLE as u32)?;
    write_u32(mmu, space, params + 0x1c, WIN32_STDOUT_HANDLE as u32)?;
    write_u32(mmu, space, params + 0x20, WIN32_STDERR_HANDLE as u32)?;
    write_unicode_string32(mmu, space, params + 0x38, s.img_addr, s.img_bytes)?;
    write_unicode_string32(mmu, space, params + 0x40, s.cmd_addr, s.cmd_bytes)?;
    write_u32(mmu, space, params + 0x48, s.env_addr as u32)
}

fn write_unicode_string64(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    buf_addr: u64,
    byte_len: u16,
) -> Result<(), String> {
    write_u16(mmu, space, dst, byte_len)?;
    write_u16(mmu, space, dst + 2, byte_len.saturating_add(2))?;
    write_u64(mmu, space, dst + 8, buf_addr)
}

fn write_unicode_string32(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    buf_addr: u64,
    byte_len: u16,
) -> Result<(), String> {
    write_u16(mmu, space, dst, byte_len)?;
    write_u16(mmu, space, dst + 2, byte_len.saturating_add(2))?;
    write_u32(mmu, space, dst + 4, buf_addr as u32)
}

fn write_u16(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64, val: u16) -> Result<(), String> {
    mmu.write_int(
        Address::new(space, addr),
        u128::from(val),
        2,
        Endianness::Little,
    )
    .map_err(|e| format!("write u16 @ {addr:#x}: {e}"))
}

fn write_u32(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64, val: u32) -> Result<(), String> {
    mmu.write_int(
        Address::new(space, addr),
        u128::from(val),
        4,
        Endianness::Little,
    )
    .map_err(|e| format!("write u32 @ {addr:#x}: {e}"))
}

fn write_u64(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64, val: u64) -> Result<(), String> {
    mmu.write_int(
        Address::new(space, addr),
        u128::from(val),
        8,
        Endianness::Little,
    )
    .map_err(|e| format!("write u64 @ {addr:#x}: {e}"))
}
