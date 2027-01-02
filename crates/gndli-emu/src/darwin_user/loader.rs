// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust Mach-O 64-bit (`arm64` & `x86_64`) and Universal/Fat binary loader.
//!
//! Maps `LC_SEGMENT_64` (`__TEXT`, `__DATA`, `__DATA_CONST`, etc.), resolves `LC_MAIN` /
//! `LC_UNIXTHREAD` / `LC_LOAD_DYLINKER` (with a minimal `dyld` exit trampoline), constructs
//! the macOS stack frame (`argc`, `argv[]`, `envp[]`, `apple[]`), and initializes the
//! read-only `commpage` and TLS (`TPIDRRO_EL0` / `GS`).

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::darwin_user::DarwinUserEnv;
use crate::linux_user_stack::{align_up, set_opt_reg};
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;

const MH_MAGIC_64: u32 = 0xfeed_facf;
const FAT_MAGIC: u32 = 0xcafe_babe;
const FAT_CIGAM: u32 = 0xbeba_feca;
const FAT_MAGIC_64: u32 = 0xcafe_babf;
const FAT_CIGAM_64: u32 = 0xbfba_feca;

const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;

const LC_SEGMENT_64: u32 = 0x19;
const LC_UNIXTHREAD: u32 = 0x05;
const LC_LOAD_DYLINKER: u32 = 0x0e;
const LC_MAIN: u32 = 0x8000_0028;

const VM_PROT_READ: u32 = 1;
const VM_PROT_WRITE: u32 = 2;
const VM_PROT_EXECUTE: u32 = 4;

const X86_THREAD_STATE64_FLAVOR: u32 = 4;
const ARM_THREAD_STATE64_FLAVOR: u32 = 6;

const MAX_MACHO_IMAGE_BYTES: u64 = 256 * 1024 * 1024;
const DARWIN_STACK_TOP: u64 = 0x0000_0001_6fdf_c000;
const DARWIN_STACK_SIZE: u64 = 2 * 1024 * 1024;
const DARWIN_COMMPAGE_X64: u64 = 0x0000_7fff_ffe0_0000;
const DARWIN_COMMPAGE_ARM64: u64 = 0x0000_000f_ffff_c000;
const DARWIN_TLS_ADDR: u64 = 0x0000_0001_6fe0_0000;
const DARWIN_DYLD_TRAMP_ADDR: u64 = 0x0000_0001_6fe1_0000;

/// Typed failure returned by [`DarwinUserEnv::load_macho_executable`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DarwinLoadError {
    /// Input bytes are not a valid 64-bit Mach-O or Fat/Universal Mach-O image.
    #[error("invalid Mach-O image: {0}")]
    InvalidMachO(String),
    /// Mach-O `cputype` does not match the target emulator ISA.
    #[error("Mach-O architecture mismatch: {0}")]
    ArchMismatch(String),
    /// Segment mapping, commpage, TLS, or stack setup failed.
    #[error("Mach-O load failed: {0}")]
    Map(String),
}

/// Request parameters for [`DarwinUserEnv::load_macho_executable`].
#[derive(Clone, Copy, Debug)]
pub struct DarwinExecRequest<'a> {
    /// Raw Mach-O 64-bit (or Fat/Universal Mach-O) image bytes.
    pub image: &'a [u8],
    /// Guest `argv` strings (`argv[0]` also seeds `apple[0] = executable_path=...`).
    pub argv: &'a [&'a str],
    /// Guest `KEY=VAL` environment strings.
    pub envp: &'a [&'a str],
}

/// Summary of a loaded Mach-O 64-bit executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DarwinLoadReport {
    /// Mapped `__TEXT` segment base address.
    pub text_base: u64,
    /// Initial entry point (`LC_MAIN` or `LC_UNIXTHREAD`).
    pub entry_point: u64,
    /// Initial guest stack pointer (`RSP`/`SP`).
    pub initial_sp: u64,
    /// Address of the `argc`/`argv`/`envp`/`apple` stack frame.
    pub stack_frame_addr: u64,
    /// Mapped read-only `commpage` base address.
    pub commpage_addr: u64,
    /// Mapped TLS/TSD page base address (`TPIDRRO_EL0` / `GS`).
    pub tls_addr: u64,
    /// Dylinker path declared by `LC_LOAD_DYLINKER`, if any.
    pub dylinker_path: Option<String>,
    /// Synthetic `dyld` exit trampoline address (set for `LC_MAIN`).
    pub dyld_trampoline: Option<u64>,
    /// Number of mapped segments.
    pub segments_mapped: usize,
}

#[derive(Clone, Debug)]
struct MachSegment {
    name: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
}

struct ParsedMachO {
    cputype: u32,
    segments: Vec<MachSegment>,
    main_entryoff: Option<u64>,
    unixthread_pc: Option<u64>,
    dylinker: Option<String>,
}

/// Return `true` when `bytes` begins with a 64-bit Mach-O or Fat/Universal Mach-O magic.
#[must_use]
pub fn is_macho_image(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    let le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    matches!(
        le,
        MH_MAGIC_64 | FAT_MAGIC | FAT_CIGAM | FAT_MAGIC_64 | FAT_CIGAM_64
    )
}

fn rd_u32_le(b: &[u8], off: usize) -> Result<u32, DarwinLoadError> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| DarwinLoadError::InvalidMachO(format!("truncated u32 at {off:#x}")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u32_be(b: &[u8], off: usize) -> Result<u32, DarwinLoadError> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| DarwinLoadError::InvalidMachO(format!("truncated be u32 at {off:#x}")))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64_le(b: &[u8], off: usize) -> Result<u64, DarwinLoadError> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| DarwinLoadError::InvalidMachO(format!("truncated u64 at {off:#x}")))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn rd_u64_be(b: &[u8], off: usize) -> Result<u64, DarwinLoadError> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| DarwinLoadError::InvalidMachO(format!("truncated be u64 at {off:#x}")))?;
    Ok(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn expected_cputype(arch: ArchId) -> Result<u32, DarwinLoadError> {
    match arch {
        ArchId::X86_64 => Ok(CPU_TYPE_X86_64),
        ArchId::Aarch64 => Ok(CPU_TYPE_ARM64),
        other => Err(DarwinLoadError::ArchMismatch(format!(
            "DarwinUserEnv supports arm64 and x86_64, got {other:?}"
        ))),
    }
}

fn extract_fat_slice(image: &[u8], want_cpu: u32) -> Result<&[u8], DarwinLoadError> {
    if image.len() < 8 {
        return Err(DarwinLoadError::InvalidMachO(
            "image shorter than 8 bytes".into(),
        ));
    }
    let magic_be = rd_u32_be(image, 0)?;
    if magic_be == FAT_MAGIC {
        let nfat = rd_u32_be(image, 4)? as usize;
        if nfat > 32 || 8 + nfat * 20 > image.len() {
            return Err(DarwinLoadError::InvalidMachO(
                "fat header out of bounds".into(),
            ));
        }
        for i in 0..nfat {
            let off = 8 + i * 20;
            let cpu = rd_u32_be(image, off)?;
            let slice_off = usize::try_from(rd_u32_be(image, off + 8)?)
                .map_err(|_ov| DarwinLoadError::InvalidMachO("fat slice offset overflow".into()))?;
            let slice_len = usize::try_from(rd_u32_be(image, off + 12)?)
                .map_err(|_ov| DarwinLoadError::InvalidMachO("fat slice length overflow".into()))?;
            if cpu == want_cpu {
                let slice_end = slice_off.checked_add(slice_len).ok_or_else(|| {
                    DarwinLoadError::InvalidMachO("fat slice range overflow".into())
                })?;
                return image.get(slice_off..slice_end).ok_or_else(|| {
                    DarwinLoadError::InvalidMachO("fat slice out of bounds".into())
                });
            }
        }
        return Err(DarwinLoadError::ArchMismatch(format!(
            "no fat Mach-O slice matching cputype {want_cpu:#x}"
        )));
    }
    if magic_be == FAT_MAGIC_64 {
        let nfat = rd_u32_be(image, 4)? as usize;
        if nfat > 32 || 8 + nfat * 32 > image.len() {
            return Err(DarwinLoadError::InvalidMachO(
                "fat64 header out of bounds".into(),
            ));
        }
        for i in 0..nfat {
            let off = 8 + i * 32;
            let cpu = rd_u32_be(image, off)?;
            let slice_off = usize::try_from(rd_u64_be(image, off + 8)?).map_err(|_ov| {
                DarwinLoadError::InvalidMachO("fat64 slice offset overflow".into())
            })?;
            let slice_len = usize::try_from(rd_u64_be(image, off + 16)?).map_err(|_ov| {
                DarwinLoadError::InvalidMachO("fat64 slice length overflow".into())
            })?;
            if cpu == want_cpu {
                let slice_end = slice_off.checked_add(slice_len).ok_or_else(|| {
                    DarwinLoadError::InvalidMachO("fat64 slice range overflow".into())
                })?;
                return image.get(slice_off..slice_end).ok_or_else(|| {
                    DarwinLoadError::InvalidMachO("fat64 slice out of bounds".into())
                });
            }
        }
        return Err(DarwinLoadError::ArchMismatch(format!(
            "no fat64 Mach-O slice matching cputype {want_cpu:#x}"
        )));
    }
    Ok(image)
}

fn parse_macho64(slice: &[u8]) -> Result<ParsedMachO, DarwinLoadError> {
    if slice.len() < 32 {
        return Err(DarwinLoadError::InvalidMachO(
            "truncated mach_header_64".into(),
        ));
    }
    let magic = rd_u32_le(slice, 0)?;
    if magic != MH_MAGIC_64 {
        return Err(DarwinLoadError::InvalidMachO(format!(
            "expected MH_MAGIC_64 (0xfeedfacf), got {magic:#x}"
        )));
    }
    let cputype = rd_u32_le(slice, 4)?;
    let ncmds = rd_u32_le(slice, 16)? as usize;
    let sizeofcmds = rd_u32_le(slice, 20)? as usize;
    let cmds_end = 32usize
        .checked_add(sizeofcmds)
        .filter(|&e| e <= slice.len())
        .ok_or_else(|| DarwinLoadError::InvalidMachO("load commands exceed file size".into()))?;
    if ncmds > 4_096 {
        return Err(DarwinLoadError::InvalidMachO(
            "too many load commands".into(),
        ));
    }

    let mut segments = Vec::new();
    let mut main_entryoff = None;
    let mut unixthread_pc = None;
    let mut dylinker = None;
    let mut cursor = 32usize;
    for _ in 0..ncmds {
        if cursor + 8 > cmds_end {
            return Err(DarwinLoadError::InvalidMachO(
                "truncated load command".into(),
            ));
        }
        let cmd = rd_u32_le(slice, cursor)?;
        let cmdsize = rd_u32_le(slice, cursor + 4)? as usize;
        if cmdsize < 8 || cursor + cmdsize > cmds_end {
            return Err(DarwinLoadError::InvalidMachO(
                "invalid load command size".into(),
            ));
        }
        match cmd {
            LC_SEGMENT_64 => {
                if cmdsize < 72 {
                    return Err(DarwinLoadError::InvalidMachO(
                        "truncated LC_SEGMENT_64".into(),
                    ));
                }
                let raw_name = &slice[cursor + 8..cursor + 24];
                let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(16);
                let name = String::from_utf8_lossy(&raw_name[..name_end]).into_owned();
                let vmaddr = rd_u64_le(slice, cursor + 24)?;
                let vmsize = rd_u64_le(slice, cursor + 32)?;
                let fileoff = rd_u64_le(slice, cursor + 40)?;
                let filesize = rd_u64_le(slice, cursor + 48)?;
                let initprot = rd_u32_le(slice, cursor + 60)?;
                segments.push(MachSegment {
                    name,
                    vmaddr,
                    vmsize,
                    fileoff,
                    filesize,
                    initprot,
                });
            }
            LC_MAIN => {
                if cmdsize < 24 {
                    return Err(DarwinLoadError::InvalidMachO("truncated LC_MAIN".into()));
                }
                main_entryoff = Some(rd_u64_le(slice, cursor + 8)?);
            }
            LC_UNIXTHREAD => {
                if cmdsize >= 16 {
                    let flavor = rd_u32_le(slice, cursor + 8)?;
                    let state_off = cursor + 16;
                    if flavor == X86_THREAD_STATE64_FLAVOR && state_off + 136 <= cursor + cmdsize {
                        // x86_thread_state64_t: rip is field #16 (offset 128).
                        unixthread_pc = Some(rd_u64_le(slice, state_off + 128)?);
                    } else if flavor == ARM_THREAD_STATE64_FLAVOR
                        && state_off + 264 <= cursor + cmdsize
                    {
                        // arm_thread_state64_t: x[0..29], fp(29), lr(30), sp(31), pc(32) -> offset 256.
                        unixthread_pc = Some(rd_u64_le(slice, state_off + 256)?);
                    }
                }
            }
            LC_LOAD_DYLINKER if cmdsize >= 12 => {
                let str_off = rd_u32_le(slice, cursor + 8)? as usize;
                if str_off < cmdsize {
                    let raw = &slice[cursor + str_off..cursor + cmdsize];
                    let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                    dylinker = Some(String::from_utf8_lossy(&raw[..nul]).into_owned());
                }
            }
            _ => {}
        }
        cursor += cmdsize;
    }

    Ok(ParsedMachO {
        cputype,
        segments,
        main_entryoff,
        unixthread_pc,
        dylinker,
    })
}

fn vm_prot_to_perm(prot: u32) -> PagePerm {
    let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
    if prot & VM_PROT_READ != 0 {
        bits |= PagePerm::READ.bits();
    }
    if prot & VM_PROT_WRITE != 0 {
        bits |= PagePerm::WRITE.bits();
    }
    if prot & VM_PROT_EXECUTE != 0 {
        bits |= PagePerm::EXEC.bits();
    }
    PagePerm::from_bits_retain(bits)
}

fn map_segments(
    macho: &ParsedMachO,
    slice: &[u8],
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
) -> Result<(u64, u64, usize), DarwinLoadError> {
    let page = PAGE_SIZE as u64;
    let mut page_perms: BTreeMap<u64, PagePerm> = BTreeMap::new();
    let mut text_base: Option<u64> = None;
    let mut max_end = 0u64;
    let mut mapped_count = 0usize;
    let max_pages = MAX_MACHO_IMAGE_BYTES / page;

    for seg in &macho.segments {
        if seg.name == "__PAGEZERO" || (seg.initprot == 0 && seg.filesize == 0) {
            continue;
        }
        if seg.vmsize == 0 {
            continue;
        }
        if seg.filesize > seg.vmsize {
            return Err(DarwinLoadError::InvalidMachO(format!(
                "segment `{}` filesize exceeds vmsize",
                seg.name
            )));
        }
        let file_end = seg
            .fileoff
            .checked_add(seg.filesize)
            .ok_or_else(|| DarwinLoadError::InvalidMachO("segment file range overflow".into()))?;
        if file_end > slice.len() as u64 {
            return Err(DarwinLoadError::InvalidMachO(format!(
                "segment `{}` file range exceeds image length",
                seg.name
            )));
        }
        let end = seg
            .vmaddr
            .checked_add(seg.vmsize)
            .ok_or_else(|| DarwinLoadError::Map("segment VA overflow".into()))?;
        let p_start = seg.vmaddr & !PAGE_MASK;
        let p_end = align_up(end, page);
        let perm = vm_prot_to_perm(seg.initprot);
        let mut cur = p_start;
        while cur < p_end {
            *page_perms.entry(cur).or_insert(PagePerm::empty()) |= perm;
            if page_perms.len() as u64 > max_pages {
                return Err(DarwinLoadError::Map(
                    "Mach-O image exceeds 256 MiB cap".into(),
                ));
            }
            cur += page;
        }
        if seg.name == "__TEXT" || text_base.is_none() {
            text_base = Some(seg.vmaddr);
        }
        max_end = max_end.max(p_end);
        mapped_count += 1;
    }

    if mapped_count == 0 {
        return Err(DarwinLoadError::InvalidMachO(
            "Mach-O contains no mappable LC_SEGMENT_64 segments".into(),
        ));
    }

    for (&paddr, &perm) in &page_perms {
        mmu.map_range(Address::new(space, paddr), page, perm)
            .map_err(|e| DarwinLoadError::Map(format!("map page @ {paddr:#x}: {e}")))?;
    }
    for seg in &macho.segments {
        if seg.name == "__PAGEZERO" || seg.filesize == 0 {
            continue;
        }
        let off = seg.fileoff as usize;
        let len = seg.filesize as usize;
        mmu.write_bytes_raw(
            Address::new(space, seg.vmaddr),
            &slice[off..off + len],
            true,
        )
        .map_err(|e| DarwinLoadError::Map(format!("populate segment `{}`: {e}", seg.name)))?;
    }

    Ok((text_base.unwrap_or(0), max_end, mapped_count))
}

fn map_commpage(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arch: ArchId,
) -> Result<u64, DarwinLoadError> {
    let addr = match arch {
        ArchId::X86_64 => DARWIN_COMMPAGE_X64,
        ArchId::Aarch64 => DARWIN_COMMPAGE_ARM64,
        _ => DARWIN_COMMPAGE_X64,
    };
    if !mmu.has_any_mapped_in_range(space, addr, addr + PAGE_SIZE as u64) {
        mmu.map_range(
            Address::new(space, addr),
            PAGE_SIZE as u64,
            PagePerm::R | PagePerm::INIT,
        )
        .map_err(|e| DarwinLoadError::Map(format!("map commpage @ {addr:#x}: {e}")))?;
    }
    let mut page = [0u8; 0x80];
    // _COMM_PAGE_VERSION (+0x1e) = 13, _COMM_PAGE_NCPUS (+0x22) = 1, _COMM_PAGE_ACTIVE_CPUS (+0x34) = 1.
    page[0x1e..0x20].copy_from_slice(&13u16.to_le_bytes());
    page[0x22] = 1;
    page[0x34] = 1;
    page[0x35] = 1;
    page[0x40..0x44].copy_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
    // Timebase numer/denom = 1/1.
    page[0x50..0x54].copy_from_slice(&1u32.to_le_bytes());
    page[0x54..0x58].copy_from_slice(&1u32.to_le_bytes());
    mmu.write_bytes_raw(Address::new(space, addr), &page, true)
        .map_err(|e| DarwinLoadError::Map(format!("populate commpage: {e}")))?;
    Ok(addr)
}

fn map_dyld_exit_trampoline(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arch: ArchId,
) -> Result<u64, DarwinLoadError> {
    let addr = DARWIN_DYLD_TRAMP_ADDR;
    if !mmu.has_any_mapped_in_range(space, addr, addr + PAGE_SIZE as u64) {
        mmu.map_range(
            Address::new(space, addr),
            PAGE_SIZE as u64,
            PagePerm::RX | PagePerm::INIT,
        )
        .map_err(|e| DarwinLoadError::Map(format!("map dyld trampoline: {e}")))?;
    }
    let stub: &[u8] = match arch {
        // mov edi, eax; mov eax, 0x2000001 (BSD exit); syscall
        ArchId::X86_64 => &[0x89, 0xc7, 0xb8, 0x01, 0x00, 0x00, 0x02, 0x0f, 0x05],
        // mov x16, #1 (BSD exit); svc #0x80
        ArchId::Aarch64 => &[0x30, 0x00, 0x80, 0xd2, 0x01, 0x10, 0x00, 0xd4],
        _ => &[],
    };
    mmu.write_bytes_raw(Address::new(space, addr), stub, true)
        .map_err(|e| DarwinLoadError::Map(format!("write dyld trampoline: {e}")))?;
    Ok(addr)
}

struct DarwinStackFrame {
    frame_sp: u64,
    argc: u64,
    argv_ptr: u64,
    envp_ptr: u64,
    apple_ptr: u64,
}

fn write_darwin_stack(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    stack_top: u64,
    argv: &[&str],
    envp: &[&str],
) -> Result<DarwinStackFrame, DarwinLoadError> {
    let mut sp = (stack_top - 0x1000) & !15;
    let exec_path = argv.first().copied().unwrap_or("/guest");
    let apple_entry = format!("executable_path={exec_path}");
    let apple = [apple_entry.as_str()];

    let mut write_strs = |items: &[&str]| -> Result<Vec<u64>, DarwinLoadError> {
        let mut ptrs = Vec::with_capacity(items.len());
        for s in items.iter().rev() {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            sp = sp
                .checked_sub(bytes.len() as u64)
                .ok_or_else(|| DarwinLoadError::Map("Darwin stack underflow".into()))?;
            mmu.write_bytes(Address::new(space, sp), &bytes)
                .map_err(|e| DarwinLoadError::Map(format!("write stack string: {e}")))?;
            ptrs.push(sp);
        }
        ptrs.reverse();
        Ok(ptrs)
    };

    let apple_ptrs = write_strs(&apple)?;
    let env_ptrs = write_strs(envp)?;
    let arg_ptrs = write_strs(argv)?;

    let words = 1 + arg_ptrs.len() + 1 + env_ptrs.len() + 1 + apple_ptrs.len() + 1;
    let frame_bytes = (words * 8) as u64;
    sp &= !7;
    sp = sp
        .checked_sub(frame_bytes)
        .ok_or_else(|| DarwinLoadError::Map("Darwin stack frame underflow".into()))?
        & !15;
    let frame_sp = sp;

    let argv_ptr = frame_sp + 8;
    let envp_ptr = argv_ptr + (arg_ptrs.len() as u64 + 1) * 8;
    let apple_ptr = envp_ptr + (env_ptrs.len() as u64 + 1) * 8;

    let mut cur = frame_sp;
    let mut push = |val: u64| -> Result<(), DarwinLoadError> {
        mmu.write_int(
            Address::new(space, cur),
            u128::from(val),
            8,
            Endianness::Little,
        )
        .map_err(|e| DarwinLoadError::Map(format!("write stack word: {e}")))?;
        cur += 8;
        Ok(())
    };
    push(arg_ptrs.len() as u64)?;
    for p in &arg_ptrs {
        push(*p)?;
    }
    push(0)?;
    for p in &env_ptrs {
        push(*p)?;
    }
    push(0)?;
    for p in &apple_ptrs {
        push(*p)?;
    }
    push(0)?;

    Ok(DarwinStackFrame {
        frame_sp,
        argc: arg_ptrs.len() as u64,
        argv_ptr,
        envp_ptr,
        apple_ptr,
    })
}

impl DarwinUserEnv {
    /// Load a Mach-O 64-bit (`arm64` or `x86_64`) executable into `mmu` and configure `cpu`.
    ///
    /// # Errors
    ///
    /// Returns [`DarwinLoadError`] on invalid Mach-O structure, architecture mismatch, or mapping error.
    pub fn load_macho_executable(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        req: &DarwinExecRequest<'_>,
    ) -> Result<DarwinLoadReport, DarwinLoadError> {
        let want_cpu = expected_cputype(isa.arch)?;
        let slice = extract_fat_slice(req.image, want_cpu)?;
        let macho = parse_macho64(slice)?;
        if macho.cputype != want_cpu {
            return Err(DarwinLoadError::ArchMismatch(format!(
                "Mach-O cputype {:#x} does not match ISA {:?}",
                macho.cputype, isa.arch
            )));
        }

        let space = isa.default_space;
        let (text_base, max_end, segments_mapped) = map_segments(&macho, slice, mmu, space)?;
        let (entry_point, is_lc_main) = if let Some(off) = macho.main_entryoff {
            (text_base.wrapping_add(off), true)
        } else if let Some(pc) = macho.unixthread_pc {
            (pc, false)
        } else {
            return Err(DarwinLoadError::InvalidMachO(
                "Mach-O has neither LC_MAIN nor LC_UNIXTHREAD".into(),
            ));
        };

        let stack_base = DARWIN_STACK_TOP - DARWIN_STACK_SIZE;
        if !mmu.has_any_mapped_in_range(space, stack_base, DARWIN_STACK_TOP) {
            mmu.map_range(
                Address::new(space, stack_base),
                DARWIN_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|e| DarwinLoadError::Map(format!("map Darwin stack: {e}")))?;
        }
        let commpage_addr = map_commpage(mmu, space, isa.arch)?;
        let tls_addr = DARWIN_TLS_ADDR;
        if !mmu.has_any_mapped_in_range(space, tls_addr, tls_addr + PAGE_SIZE as u64) {
            mmu.map_range(
                Address::new(space, tls_addr),
                PAGE_SIZE as u64,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|e| DarwinLoadError::Map(format!("map Darwin TLS: {e}")))?;
        }
        // Self-pointer at TLS[0] for pthread_self / TSD compatibility.
        mmu.write_int(
            Address::new(space, tls_addr),
            u128::from(tls_addr),
            8,
            Endianness::Little,
        )
        .map_err(|e| DarwinLoadError::Map(format!("init Darwin TLS: {e}")))?;

        let dyld_trampoline = if is_lc_main {
            Some(map_dyld_exit_trampoline(mmu, space, isa.arch)?)
        } else {
            None
        };

        let frame = write_darwin_stack(mmu, space, DARWIN_STACK_TOP, req.argv, req.envp)?;
        self.commpage_addr = commpage_addr;
        self.tls_addr = tls_addr;
        self.exit_code = None;
        if max_end >= self.mmap_next {
            self.mmap_next = align_up(max_end + 0x10_0000, 0x10_0000);
        }

        let icount = cpu.icount;
        *cpu = CpuState::new(isa);
        cpu.icount = icount;
        cpu.pc = Address::new(space, entry_point);
        cpu.sync_pc_to_reg();

        let initial_sp = match isa.arch {
            ArchId::X86_64 => {
                cpu.seg_bases.gs_base = tls_addr;
                set_opt_reg(cpu, isa, "GS_OFFSET", tls_addr);
                let sp = if let Some(tramp) = dyld_trampoline {
                    let ret_sp = frame.frame_sp - 8;
                    mmu.write_int(
                        Address::new(space, ret_sp),
                        u128::from(tramp),
                        8,
                        Endianness::Little,
                    )
                    .map_err(|e| DarwinLoadError::Map(format!("push dyld ret addr: {e}")))?;
                    set_opt_reg(cpu, isa, "RDI", frame.argc);
                    set_opt_reg(cpu, isa, "RSI", frame.argv_ptr);
                    set_opt_reg(cpu, isa, "RDX", frame.envp_ptr);
                    set_opt_reg(cpu, isa, "RCX", frame.apple_ptr);
                    ret_sp
                } else {
                    frame.frame_sp
                };
                set_opt_reg(cpu, isa, "RSP", sp);
                sp
            }
            ArchId::Aarch64 => {
                cpu.seg_bases.tpidr_el0 = tls_addr;
                set_opt_reg(cpu, isa, "tpidrro_el0", tls_addr);
                set_opt_reg(cpu, isa, "TPIDRRO_EL0", tls_addr);
                set_opt_reg(cpu, isa, "tpidr_el0", tls_addr);
                set_opt_reg(cpu, isa, "TPIDR_EL0", tls_addr);
                set_opt_reg(cpu, isa, "sp", frame.frame_sp);
                if let Some(tramp) = dyld_trampoline {
                    set_opt_reg(cpu, isa, "x30", tramp);
                    set_opt_reg(cpu, isa, "x0", frame.argc);
                    set_opt_reg(cpu, isa, "x1", frame.argv_ptr);
                    set_opt_reg(cpu, isa, "x2", frame.envp_ptr);
                    set_opt_reg(cpu, isa, "x3", frame.apple_ptr);
                }
                frame.frame_sp
            }
            _ => frame.frame_sp,
        };

        mmu.record_code_space_invalidation(space);
        Ok(DarwinLoadReport {
            text_base,
            entry_point,
            initial_sp,
            stack_frame_addr: frame.frame_sp,
            commpage_addr,
            tls_addr,
            dylinker_path: macho.dylinker,
            dyld_trampoline,
            segments_mapped,
        })
    }
}
