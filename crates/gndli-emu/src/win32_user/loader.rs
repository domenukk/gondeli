// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust PE32+ (`x86_64`) and PE32 (`x86`) executable loader: header/section mapping,
//! base relocations, IAT thunk patching, stack + default heap setup, and TEB/PEB initialization.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::linux_user_stack::{align_up, set_opt_reg};
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;
use crate::win32_user::peb_teb::{PebTebSpec, WIN32_META_BASE, WIN64_META_BASE, init_peb_teb};
use crate::win32_user::{
    STUB_REGION_BASE_32, STUB_REGION_BASE_64, ThunkTarget, Win32Heap, Win32UserEnv,
};

const DOS_MAGIC: [u8; 2] = *b"MZ";
const PE_SIGNATURE: [u8; 4] = *b"PE\0\0";
const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const PE32_OPT_MAGIC: u16 = 0x010b;
const PE32PLUS_OPT_MAGIC: u16 = 0x020b;

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
const IMAGE_DIRECTORY_ENTRY_BASERELOC: usize = 5;

const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
const IMAGE_REL_BASED_HIGH: u16 = 1;
const IMAGE_REL_BASED_LOW: u16 = 2;
const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
const IMAGE_REL_BASED_DIR64: u16 = 10;

/// Maximum virtual span accepted for a single PE image (256 MiB).
const MAX_PE_IMAGE_BYTES: u64 = 256 * 1024 * 1024;
/// Default user stack size mapped for PE guests (2 MiB).
const WIN_STACK_SIZE: u64 = 2 * 1024 * 1024;
/// Preferred 64-bit guest stack top.
const WIN64_STACK_TOP: u64 = 0x0000_7FFF_E800_0000;
/// Preferred 32-bit guest stack top.
const WIN32_STACK_TOP: u64 = 0x7EF0_0000;
/// Default 64-bit process heap base.
const WIN64_DEFAULT_HEAP: u64 = 0x0000_0000_2000_0000;
/// Default 32-bit process heap base.
const WIN32_DEFAULT_HEAP: u64 = 0x1000_0000;
/// Fallback 64-bit image base when preferred base is 0 or collides with reserved regions.
const WIN64_FALLBACK_BASE: u64 = 0x0000_0001_4000_0000;
/// Fallback 32-bit image base when preferred base is 0 or collides with reserved regions.
const WIN32_FALLBACK_BASE: u64 = 0x0040_0000;

/// Typed error returned by [`Win32UserEnv::load_pe_executable`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Win32LoadError {
    /// Input bytes are not a valid PE32/PE32+ image.
    #[error("invalid PE image: {0}")]
    InvalidPe(String),
    /// PE machine architecture does not match the emulator ISA.
    #[error("PE architecture mismatch: {0}")]
    ArchMismatch(String),
    /// Mapping sections, relocations, IAT stubs, or PEB/TEB failed.
    #[error("PE load failed: {0}")]
    Map(String),
}

/// Request parameters for [`Win32UserEnv::load_pe_executable`].
#[derive(Clone, Copy, Debug)]
pub struct Win32ExecRequest<'a> {
    /// Raw PE32 or PE32+ executable bytes.
    pub image: &'a [u8],
    /// Guest `argv` strings (`argv[0]` is the executable path/name).
    pub argv: &'a [&'a str],
    /// Guest `KEY=VAL` environment strings.
    pub envp: &'a [&'a str],
    /// Optional forced load base (exercises base relocations when different from `ImageBase`).
    pub base_override: Option<u64>,
}

/// Summary of a loaded PE executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Win32LoadReport {
    /// `true` for PE32+ (`x86_64`), `false` for PE32 (`x86`).
    pub is_64: bool,
    /// Effective mapped image base address.
    pub image_base: u64,
    /// Relocated entry-point virtual address (`RIP`/`EIP`).
    pub entry_point: u64,
    /// Initial guest stack pointer (`RSP`/`ESP`).
    pub initial_sp: u64,
    /// Synthetic `TEB` guest virtual address (`GS_OFFSET` / `FS_OFFSET`).
    pub teb_addr: u64,
    /// Synthetic `PEB` guest virtual address.
    pub peb_addr: u64,
    /// Number of base relocation entries applied.
    pub relocations_applied: usize,
    /// Number of IAT entries patched with synthetic thunk stubs.
    pub imports_patched: usize,
    /// Virtual span of the mapped image.
    pub size_of_image: u32,
}

#[derive(Clone, Copy, Debug)]
struct DataDir {
    rva: u32,
    size: u32,
}

#[derive(Clone, Debug)]
struct PeSection {
    virtual_size: u32,
    virtual_addr: u32,
    raw_size: u32,
    raw_ptr: u32,
    characteristics: u32,
}

struct ParsedPe {
    is_64: bool,
    machine: u16,
    preferred_base: u64,
    entry_rva: u32,
    size_of_image: u32,
    size_of_headers: u32,
    data_dirs: Vec<DataDir>,
    sections: Vec<PeSection>,
}

fn rd_u16(b: &[u8], off: usize) -> Result<u16, Win32LoadError> {
    let s = b
        .get(off..off + 2)
        .ok_or_else(|| Win32LoadError::InvalidPe(format!("truncated u16 at {off:#x}")))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], off: usize) -> Result<u32, Win32LoadError> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| Win32LoadError::InvalidPe(format!("truncated u32 at {off:#x}")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Result<u64, Win32LoadError> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| Win32LoadError::InvalidPe(format!("truncated u64 at {off:#x}")))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Return `true` when `bytes` begins with a plausible DOS `MZ` + `PE\0\0` header.
#[must_use]
pub fn is_pe_image(bytes: &[u8]) -> bool {
    if bytes.len() < 0x40 || bytes[0..2] != DOS_MAGIC {
        return false;
    }
    let lfanew = u32::from_le_bytes([bytes[0x3c], bytes[0x3d], bytes[0x3e], bytes[0x3f]]) as usize;
    bytes.get(lfanew..lfanew + 4) == Some(&PE_SIGNATURE)
}

fn parse_pe(image: &[u8]) -> Result<ParsedPe, Win32LoadError> {
    if image.len() < 0x40 || image[0..2] != DOS_MAGIC {
        return Err(Win32LoadError::InvalidPe("missing MZ DOS header".into()));
    }
    let lfanew = rd_u32(image, 0x3c)? as usize;
    if image.get(lfanew..lfanew + 4) != Some(&PE_SIGNATURE) {
        return Err(Win32LoadError::InvalidPe(
            "missing PE\\0\\0 signature".into(),
        ));
    }
    let coff = lfanew + 4;
    let machine = rd_u16(image, coff)?;
    let num_sections = usize::from(rd_u16(image, coff + 2)?);
    let opt_size = usize::from(rd_u16(image, coff + 16)?);
    let opt_off = coff + 20;
    if opt_size < 96 || opt_off + opt_size > image.len() {
        return Err(Win32LoadError::InvalidPe(
            "invalid optional header size".into(),
        ));
    }
    let magic = rd_u16(image, opt_off)?;
    let is_64 = match magic {
        PE32PLUS_OPT_MAGIC => true,
        PE32_OPT_MAGIC => false,
        other => {
            return Err(Win32LoadError::InvalidPe(format!(
                "unsupported PE optional header magic {other:#x}"
            )));
        }
    };
    let entry_rva = rd_u32(image, opt_off + 16)?;
    let preferred_base = if is_64 {
        rd_u64(image, opt_off + 24)?
    } else {
        u64::from(rd_u32(image, opt_off + 28)?)
    };
    let size_of_image = rd_u32(image, opt_off + 56)?;
    let size_of_headers = rd_u32(image, opt_off + 60)?;
    if size_of_image == 0 || u64::from(size_of_image) > MAX_PE_IMAGE_BYTES {
        return Err(Win32LoadError::InvalidPe(format!(
            "invalid SizeOfImage {size_of_image:#x}"
        )));
    }
    let num_rva_off = if is_64 { opt_off + 108 } else { opt_off + 92 };
    let num_dirs = (rd_u32(image, num_rva_off)? as usize).min(16);
    let dirs_off = num_rva_off + 4;
    let mut data_dirs = Vec::with_capacity(num_dirs);
    for i in 0..num_dirs {
        let pos = dirs_off + i * 8;
        if pos + 8 > opt_off + opt_size {
            break;
        }
        data_dirs.push(DataDir {
            rva: rd_u32(image, pos)?,
            size: rd_u32(image, pos + 4)?,
        });
    }
    let sec_off = opt_off + opt_size;
    if num_sections > 256 || sec_off + num_sections * 40 > image.len() {
        return Err(Win32LoadError::InvalidPe(
            "section table out of bounds".into(),
        ));
    }
    let mut sections = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let p = sec_off + i * 40;
        sections.push(PeSection {
            virtual_size: rd_u32(image, p + 8)?,
            virtual_addr: rd_u32(image, p + 12)?,
            raw_size: rd_u32(image, p + 16)?,
            raw_ptr: rd_u32(image, p + 20)?,
            characteristics: rd_u32(image, p + 36)?,
        });
    }
    Ok(ParsedPe {
        is_64,
        machine,
        preferred_base,
        entry_rva,
        size_of_image,
        size_of_headers,
        data_dirs,
        sections,
    })
}

fn section_perm(chars: u32) -> PagePerm {
    let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
    if chars & IMAGE_SCN_MEM_READ != 0 {
        bits |= PagePerm::READ.bits();
    }
    if chars & IMAGE_SCN_MEM_WRITE != 0 {
        bits |= PagePerm::WRITE.bits();
    }
    if chars & IMAGE_SCN_MEM_EXECUTE != 0 {
        bits |= PagePerm::EXEC.bits();
    }
    if bits == (PagePerm::MAP.bits() | PagePerm::INIT.bits()) {
        bits |= PagePerm::READ.bits();
    }
    PagePerm::from_bits_retain(bits)
}

fn choose_load_base(pe: &ParsedPe, override_base: Option<u64>) -> Result<u64, Win32LoadError> {
    let candidate = override_base.unwrap_or(pe.preferred_base);
    let aligned = if candidate == 0 {
        if pe.is_64 {
            WIN64_FALLBACK_BASE
        } else {
            WIN32_FALLBACK_BASE
        }
    } else {
        candidate & !PAGE_MASK
    };
    let end = aligned
        .checked_add(align_up(u64::from(pe.size_of_image), PAGE_SIZE as u64))
        .ok_or_else(|| Win32LoadError::Map("image virtual span overflow".into()))?;
    let reserved_lo = if pe.is_64 {
        (WIN64_STACK_TOP - WIN_STACK_SIZE).min(STUB_REGION_BASE_64)
    } else {
        0x7000_0000u64
    };
    if !pe.is_64 && end > u64::from(u32::MAX) {
        return Err(Win32LoadError::Map(
            "PE32 image exceeds 32-bit space".into(),
        ));
    }
    if end > reserved_lo {
        return Err(Win32LoadError::Map(
            "PE image overlaps reserved stack/stub/PEB region".into(),
        ));
    }
    Ok(aligned)
}

fn map_pe_sections(
    pe: &ParsedPe,
    image: &[u8],
    load_base: u64,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
) -> Result<(), Win32LoadError> {
    let page = PAGE_SIZE as u64;
    let mut page_perms: BTreeMap<u64, PagePerm> = BTreeMap::new();
    let hdr_bytes = (pe.size_of_headers as usize).min(image.len());
    let hdr_span = align_up(u64::from(pe.size_of_headers.max(PAGE_SIZE as u32)), page);
    for p in 0..(hdr_span / page) {
        let _prev = page_perms.insert(load_base + p * page, PagePerm::R | PagePerm::INIT);
    }
    for sec in &pe.sections {
        let span = u64::from(sec.virtual_size.max(sec.raw_size));
        if span == 0 {
            continue;
        }
        let vaddr = load_base
            .checked_add(u64::from(sec.virtual_addr))
            .ok_or_else(|| Win32LoadError::Map("section VA overflow".into()))?;
        let end = vaddr
            .checked_add(span)
            .ok_or_else(|| Win32LoadError::Map("section end overflow".into()))?;
        let p_start = vaddr & !PAGE_MASK;
        let p_end = align_up(end, page);
        let perm = section_perm(sec.characteristics);
        let mut cur = p_start;
        while cur < p_end {
            *page_perms.entry(cur).or_insert(PagePerm::empty()) |= perm;
            cur += page;
        }
    }
    for (&paddr, &perm) in &page_perms {
        mmu.map_range(Address::new(space, paddr), page, perm)
            .map_err(|e| Win32LoadError::Map(format!("map page @ {paddr:#x}: {e}")))?;
    }
    if hdr_bytes > 0 {
        mmu.write_bytes_raw(Address::new(space, load_base), &image[..hdr_bytes], true)
            .map_err(|e| Win32LoadError::Map(format!("write PE headers: {e}")))?;
    }
    for sec in &pe.sections {
        let raw_size = sec.raw_size as usize;
        if raw_size == 0 {
            continue;
        }
        let raw_ptr = sec.raw_ptr as usize;
        let copy_end = raw_ptr
            .checked_add(raw_size)
            .ok_or_else(|| Win32LoadError::InvalidPe("section raw range overflow".into()))?;
        let slice = image
            .get(raw_ptr..copy_end.min(image.len()))
            .ok_or_else(|| Win32LoadError::InvalidPe("section raw offset out of bounds".into()))?;
        if !slice.is_empty() {
            let dst = load_base + u64::from(sec.virtual_addr);
            mmu.write_bytes_raw(Address::new(space, dst), slice, true)
                .map_err(|e| Win32LoadError::Map(format!("write section @ {dst:#x}: {e}")))?;
        }
    }
    Ok(())
}

fn apply_base_relocations(
    pe: &ParsedPe,
    load_base: u64,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
) -> Result<usize, Win32LoadError> {
    let delta = load_base.wrapping_sub(pe.preferred_base);
    if delta == 0 {
        return Ok(0);
    }
    let Some(dir) = pe.data_dirs.get(IMAGE_DIRECTORY_ENTRY_BASERELOC) else {
        return Ok(0);
    };
    if dir.rva == 0 || dir.size < 8 {
        return Ok(0);
    }
    let mut off = 0u32;
    let mut applied = 0usize;
    while off + 8 <= dir.size {
        let block_va = load_base + u64::from(dir.rva) + u64::from(off);
        let page_rva = read_mmu_u32(mmu, space, block_va)?;
        let block_size = read_mmu_u32(mmu, space, block_va + 4)?;
        if block_size < 8 || off.saturating_add(block_size) > dir.size {
            break;
        }
        let entries = (block_size - 8) / 2;
        for i in 0..entries {
            let entry = read_mmu_u16(mmu, space, block_va + 8 + u64::from(i) * 2)?;
            let kind = entry >> 12;
            let rel_off = u64::from(entry & 0x0fff);
            let target_va = load_base + u64::from(page_rva) + rel_off;
            match kind {
                IMAGE_REL_BASED_ABSOLUTE => {}
                IMAGE_REL_BASED_HIGH => {
                    let cur = read_mmu_u16(mmu, space, target_va)?;
                    let next = cur.wrapping_add(((delta >> 16) & 0xffff) as u16);
                    write_mmu_raw_int(mmu, space, target_va, u128::from(next), 2)?;
                    applied += 1;
                }
                IMAGE_REL_BASED_LOW => {
                    let cur = read_mmu_u16(mmu, space, target_va)?;
                    let next = cur.wrapping_add((delta & 0xffff) as u16);
                    write_mmu_raw_int(mmu, space, target_va, u128::from(next), 2)?;
                    applied += 1;
                }
                IMAGE_REL_BASED_HIGHLOW => {
                    let cur = read_mmu_u32(mmu, space, target_va)?;
                    let next = cur.wrapping_add(delta as u32);
                    write_mmu_raw_int(mmu, space, target_va, u128::from(next), 4)?;
                    applied += 1;
                }
                IMAGE_REL_BASED_DIR64 => {
                    let cur = read_mmu_u64(mmu, space, target_va)?;
                    let next = cur.wrapping_add(delta);
                    write_mmu_raw_int(mmu, space, target_va, u128::from(next), 8)?;
                    applied += 1;
                }
                _ => {}
            }
        }
        off += block_size;
    }
    Ok(applied)
}

fn patch_imports(
    env: &mut Win32UserEnv,
    pe: &ParsedPe,
    load_base: u64,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
) -> Result<usize, Win32LoadError> {
    let Some(dir) = pe.data_dirs.get(IMAGE_DIRECTORY_ENTRY_IMPORT) else {
        return Ok(0);
    };
    if dir.rva == 0 || dir.size < 20 {
        return Ok(0);
    }
    let ptr_size: u64 = if pe.is_64 { 8 } else { 4 };
    let ord_flag: u64 = if pe.is_64 { 1u64 << 63 } else { 1u64 << 31 };
    let mut patched = 0usize;
    let mut desc_idx = 0u64;
    loop {
        if desc_idx * 20 + 20 > u64::from(dir.size) {
            break;
        }
        let desc_va = load_base + u64::from(dir.rva) + desc_idx * 20;
        let orig_first_thunk = read_mmu_u32(mmu, space, desc_va)?;
        let name_rva = read_mmu_u32(mmu, space, desc_va + 12)?;
        let first_thunk = read_mmu_u32(mmu, space, desc_va + 16)?;
        if orig_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
            break;
        }
        let dll_name =
            crate::win32_user::read_guest_cstr(mmu, space, load_base + u64::from(name_rva), 256)
                .ok_or_else(|| Win32LoadError::InvalidPe("unreadable import DLL name".into()))?;
        let lookup_rva = if orig_first_thunk != 0 {
            orig_first_thunk
        } else {
            first_thunk
        };
        let mut slot_idx = 0u64;
        loop {
            let lookup_va = load_base + u64::from(lookup_rva) + slot_idx * ptr_size;
            let entry = if pe.is_64 {
                read_mmu_u64(mmu, space, lookup_va)?
            } else {
                u64::from(read_mmu_u32(mmu, space, lookup_va)?)
            };
            if entry == 0 {
                break;
            }
            let fn_name = if entry & ord_flag != 0 {
                format!("#{}", entry & 0xffff)
            } else {
                let hint_name_va = load_base + (entry & 0x7fff_ffff);
                crate::win32_user::read_guest_cstr(mmu, space, hint_name_va + 2, 256)
                    .ok_or_else(|| Win32LoadError::InvalidPe("unreadable import name".into()))?
            };
            let stub_addr = env
                .alloc_api_stub(mmu, space, &dll_name, &fn_name)
                .map_err(Win32LoadError::Map)?;
            let iat_va = load_base + u64::from(first_thunk) + slot_idx * ptr_size;
            write_mmu_raw_int(mmu, space, iat_va, u128::from(stub_addr), ptr_size as usize)?;
            patched += 1;
            slot_idx += 1;
            if slot_idx > 4_096 {
                return Err(Win32LoadError::InvalidPe(
                    "import thunk list too long".into(),
                ));
            }
        }
        desc_idx += 1;
        if desc_idx > 512 {
            break;
        }
    }
    Ok(patched)
}

fn read_mmu_u16(mmu: &mut SoftMmu, space: AddressSpaceId, va: u64) -> Result<u16, Win32LoadError> {
    mmu.read_int(Address::new(space, va), 2, Endianness::Little)
        .map(|v| v as u16)
        .map_err(|e| Win32LoadError::Map(format!("read u16 @ {va:#x}: {e}")))
}

fn read_mmu_u32(mmu: &mut SoftMmu, space: AddressSpaceId, va: u64) -> Result<u32, Win32LoadError> {
    mmu.read_int(Address::new(space, va), 4, Endianness::Little)
        .map(|v| v as u32)
        .map_err(|e| Win32LoadError::Map(format!("read u32 @ {va:#x}: {e}")))
}

fn read_mmu_u64(mmu: &mut SoftMmu, space: AddressSpaceId, va: u64) -> Result<u64, Win32LoadError> {
    mmu.read_int(Address::new(space, va), 8, Endianness::Little)
        .map(|v| v as u64)
        .map_err(|e| Win32LoadError::Map(format!("read u64 @ {va:#x}: {e}")))
}

fn write_mmu_raw_int(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    va: u64,
    val: u128,
    size: usize,
) -> Result<(), Win32LoadError> {
    let le = val.to_le_bytes();
    mmu.write_bytes_raw(Address::new(space, va), &le[..size], true)
        .map_err(|e| Win32LoadError::Map(format!("write {size}B @ {va:#x}: {e}")))
}

impl Win32UserEnv {
    /// Load a PE32+ (`x86_64`) or PE32 (`x86`) executable into `mmu` and configure `cpu` for execution.
    ///
    /// # Errors
    ///
    /// Returns [`Win32LoadError`] on malformed PE headers, ISA mismatch, or memory mapping errors.
    pub fn load_pe_executable(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        req: &Win32ExecRequest<'_>,
    ) -> Result<Win32LoadReport, Win32LoadError> {
        let pe = parse_pe(req.image)?;
        match (pe.is_64, pe.machine, isa.arch) {
            (true, IMAGE_FILE_MACHINE_AMD64, ArchId::X86_64)
            | (false, IMAGE_FILE_MACHINE_I386, ArchId::X86) => {}
            _ => {
                return Err(Win32LoadError::ArchMismatch(format!(
                    "PE machine {:#x} (64bit={}) incompatible with ISA {:?}",
                    pe.machine, pe.is_64, isa.arch
                )));
            }
        }

        let space = isa.default_space;
        let load_base = choose_load_base(&pe, req.base_override)?;
        self.is_64 = pe.is_64;
        self.image_base = load_base;
        self.stub_base = if pe.is_64 {
            STUB_REGION_BASE_64
        } else {
            STUB_REGION_BASE_32
        };
        self.stubs_mapped_end = self.stub_base;
        self.next_stub_index = 0;
        self.thunks.clear();
        self.api_to_stub.clear();
        self.vm_cursor = if pe.is_64 { 0x4000_0000 } else { 0x2000_0000 };
        self.vm_regions.clear();
        self.heaps.clear();
        self.exit_code = None;
        self.last_error = 0;

        // 1. Map PE headers and sections with section permissions.
        map_pe_sections(&pe, req.image, load_base, mmu, space)?;

        // 2. Apply base relocations if loaded at a non-preferred base.
        let relocations_applied = apply_base_relocations(&pe, load_base, mmu, space)?;

        // 3. Emit entry-return exit trampoline as stub #0, then patch IAT entries.
        let return_trampoline = self
            .emit_stub_slot(mmu, space, 0, ThunkTarget::EntryReturnExit)
            .map_err(Win32LoadError::Map)?;
        let imports_patched = patch_imports(self, &pe, load_base, mmu, space)?;

        // 4. Map user stack and initialize default process heap.
        let stack_top = if pe.is_64 {
            WIN64_STACK_TOP
        } else {
            WIN32_STACK_TOP
        };
        let stack_base = stack_top - WIN_STACK_SIZE;
        if !mmu.has_any_mapped_in_range(space, stack_base, stack_top) {
            mmu.map_range(
                Address::new(space, stack_base),
                WIN_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|e| Win32LoadError::Map(format!("map Win32 stack: {e}")))?;
        }
        let default_heap_base = if pe.is_64 {
            WIN64_DEFAULT_HEAP
        } else {
            WIN32_DEFAULT_HEAP
        };
        let heap_base =
            if mmu.has_any_mapped_in_range(space, default_heap_base, default_heap_base + 0x10_0000)
            {
                align_up(
                    load_base + u64::from(pe.size_of_image) + 0x10_0000,
                    0x10_0000,
                )
            } else {
                default_heap_base
            };
        mmu.map_range(
            Address::new(space, heap_base),
            0x1_0000,
            PagePerm::RW | PagePerm::INIT,
        )
        .map_err(|e| Win32LoadError::Map(format!("map default heap: {e}")))?;
        self.default_heap_handle = heap_base;
        self.next_heap_handle = heap_base + 0x0100_0000;
        let _prev = self.heaps.insert(
            heap_base,
            Win32Heap {
                cursor: heap_base + 0x100,
                mapped_end: heap_base + 0x1_0000,
                blocks: BTreeMap::new(),
            },
        );
        let img_end = align_up(load_base + u64::from(pe.size_of_image), 0x10_0000);
        if img_end > self.vm_cursor
            && img_end
                < (if pe.is_64 {
                    WIN64_META_BASE
                } else {
                    WIN32_META_BASE
                })
        {
            self.vm_cursor = img_end + 0x10_0000;
        }

        // 5. Populate synthetic TEB, PEB, ProcessParameters, Ldr, and strings.
        let entry_point = load_base.wrapping_add(u64::from(pe.entry_rva));
        init_peb_teb(
            self,
            mmu,
            space,
            &PebTebSpec {
                is_64: pe.is_64,
                image_base: load_base,
                image_size: pe.size_of_image,
                entry_point,
                stack_base,
                stack_top,
                default_heap: self.default_heap_handle,
                argv: req.argv,
                envp: req.envp,
            },
        )
        .map_err(Win32LoadError::Map)?;

        // 6. Reset CPU state, push entry return trampoline, set GS/FS TEB base and PC.
        let icount = cpu.icount;
        *cpu = CpuState::new(isa);
        cpu.icount = icount;
        cpu.pc = Address::new(space, entry_point);
        cpu.sync_pc_to_reg();

        let initial_sp = if pe.is_64 {
            // Win64 ABI: at function entry, RSP % 16 == 8 and [RSP] is the return address.
            let sp = (stack_top - 0x1000) & !15;
            let sp = sp - 0x28;
            mmu.write_int(
                Address::new(space, sp),
                u128::from(return_trampoline),
                8,
                Endianness::Little,
            )
            .map_err(|e| Win32LoadError::Map(format!("push entry return addr: {e}")))?;
            set_opt_reg(cpu, isa, "RSP", sp);
            set_opt_reg(cpu, isa, "RCX", self.peb_addr);
            cpu.seg_bases.gs_base = self.teb_addr;
            set_opt_reg(cpu, isa, "GS_OFFSET", self.teb_addr);
            sp
        } else {
            let sp = ((stack_top - 0x1000) & !15) - 4;
            mmu.write_int(
                Address::new(space, sp),
                u128::from(return_trampoline as u32),
                4,
                Endianness::Little,
            )
            .map_err(|e| Win32LoadError::Map(format!("push entry return addr: {e}")))?;
            set_opt_reg(cpu, isa, "ESP", sp);
            cpu.seg_bases.fs_base = self.teb_addr;
            set_opt_reg(cpu, isa, "FS_OFFSET", self.teb_addr);
            sp
        };

        mmu.record_code_space_invalidation(space);
        Ok(Win32LoadReport {
            is_64: pe.is_64,
            image_base: load_base,
            entry_point,
            initial_sp,
            teb_addr: self.teb_addr,
            peb_addr: self.peb_addr,
            relocations_applied,
            imports_patched,
            size_of_image: pe.size_of_image,
        })
    }
}
