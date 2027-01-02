// SPDX-License-Identifier: MIT OR Apache-2.0
//! `qemu-user`-style ELF executable loader with `PT_INTERP` (`ld.so`) support.
//!
//! [`LinuxUserEnv::load_elf_executable`] maps a static or dynamically linked ELF32/ELF64 main
//! image, and — when the image carries a `PT_INTERP` segment — resolves the interpreter from
//! (in order) the in-memory `execve` image registry, the in-memory guest files, or the confined
//! host sysroot, maps it at a non-overlapping `interp_base`, builds the full Linux initial stack
//! and `auxv` (`AT_PHDR`, `AT_PHENT`, `AT_PHNUM`, `AT_PAGESZ`, `AT_BASE`, `AT_FLAGS`,
//! `AT_ENTRY`, `AT_UID`, `AT_EUID`, `AT_GID`, `AT_EGID`, `AT_SECURE`, `AT_RANDOM`,
//! `AT_EXECFN`, `AT_NULL`), and points the PC at the interpreter entry.
//!
//! Interpreter resolution fails closed: with no configured source the load returns
//! [`ElfLoadError::InterpreterUnavailable`] instead of silently running the main entry.

use std::collections::BTreeMap;

use gndli_core::elf_auxv::{AuxvPair, ElfAuxvInfo, PF_R, PF_W, PF_X, PT_LOAD};
use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::{DEFAULT_STACK_TOP, LinuxUserEnv};
use crate::linux_user_stack::align_up;
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;

const ENOENT: i64 = -2;
const ENOEXEC: i64 = -8;
const ENOMEM: i64 = -12;
const ELFCLASS64: u8 = 2;
const ELFDATA2MSB: u8 = 2;
const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const EM_ARM: u16 = 40;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const EM_RISCV: u16 = 243;
/// Load bias applied to zero-based `ET_DYN` main images (keeps `NULL` dereferences faulting).
pub(crate) const PIE_LOAD_BIAS: u64 = 0x0040_0000;
/// Minimum `brk` floor for exec images (matches the historical static loader).
pub(crate) const MIN_BRK_FLOOR: u64 = 0x1000_0000;
/// Gap left between the main image end and the initial `brk`.
pub(crate) const BRK_GAP: u64 = 0x1_0000;
/// Alignment of the interpreter base address.
const INTERP_ALIGN: u64 = 0x10_0000;
/// Initial guest stack size mapped below [`DEFAULT_STACK_TOP`].
pub(crate) const EXEC_STACK_SIZE: u64 = 2 * 1024 * 1024;
/// Bytes reserved above the initial stack frame.
pub(crate) const EXEC_STACK_HEADROOM: u64 = 0x1000;
/// Maximum mapped virtual bytes per ELF image.
const MAX_IMAGE_MEM_BYTES: u64 = 256 * 1024 * 1024;
/// Address-space limit (exclusive) for 32-bit guests.
const ADDR_LIMIT_32: u64 = 1 << 32;
/// Headroom reserved for `brk` growth between the main image and the interpreter.
pub(crate) const INTERP_BRK_HEADROOM: u64 = 0x100_0000;
/// PPC64 `e_flags` mask selecting the ELF ABI version (`1` = ELFv1, `2` = ELFv2).
const EF_PPC64_ABI_MASK: u32 = 3;
/// PPC64 `e_flags` ABI value for ELFv2.
const EF_PPC64_ABI_V2: u32 = 2;
/// PPC64 `e_flags` ABI value meaning "unspecified" (ELFv1 on BE, ELFv2 on LE).
const EF_PPC64_ABI_UNSPECIFIED: u32 = 0;
/// Bytes per PPC64 function-descriptor word (`entry`, `toc`).
const PPC64_DESC_WORD: usize = 8;

/// Typed failure from [`LinuxUserEnv::load_elf_executable`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ElfLoadError {
    /// The main image is malformed or targets another architecture / class / byte order.
    #[error("main ELF image rejected (errno {errno})")]
    BadMainImage {
        /// Negated Linux errno (`ENOEXEC`, `ENOMEM`, ...).
        errno: i64,
    },
    /// `PT_INTERP` names an interpreter that no configured source provides.
    #[error("PT_INTERP interpreter `{path}` unavailable (errno {errno})")]
    InterpreterUnavailable {
        /// Interpreter path from `PT_INTERP`.
        path: String,
        /// Negated Linux errno from the failed lookup.
        errno: i64,
    },
    /// The interpreter image is malformed or targets another architecture.
    #[error("PT_INTERP interpreter `{path}` rejected (errno {errno})")]
    BadInterpreter {
        /// Interpreter path from `PT_INTERP`.
        path: String,
        /// Negated Linux errno (`ENOEXEC`, `ENOMEM`, ...).
        errno: i64,
    },
    /// Mapping segments, the stack, or the initial stack frame failed.
    #[error("ELF mapping failed: {0}")]
    Map(String),
}

/// Inputs for [`LinuxUserEnv::load_elf_executable`].
#[derive(Clone, Copy, Debug)]
pub struct ElfExecRequest<'a> {
    /// Raw main ELF image bytes.
    pub image: &'a [u8],
    /// Guest `argv` (`argv[0]` also populates `AT_EXECFN`).
    pub argv: &'a [&'a str],
    /// Guest `envp`.
    pub envp: &'a [&'a str],
}

/// Result of a successful [`LinuxUserEnv::load_elf_executable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfLoadReport {
    /// Relocated main-image entry point (`AT_ENTRY`).
    pub main_entry: u64,
    /// Load bias applied to the main image.
    pub load_bias: u64,
    /// Interpreter path from `PT_INTERP`, if any.
    pub interp_path: Option<String>,
    /// Interpreter base address (`AT_BASE`), if an interpreter was mapped.
    pub interp_base: Option<u64>,
    /// Relocated interpreter entry point, if an interpreter was mapped.
    pub interp_entry: Option<u64>,
    /// Initial guest PC (`interp_entry` for dynamic images, otherwise `main_entry`).
    pub initial_pc: u64,
    /// Initial guest stack pointer.
    pub initial_sp: u64,
    /// Initial program break.
    pub brk_base: u64,
    /// Explicit `auxv` entries supplied to the stack builder (defaults are appended).
    pub auxv: Vec<AuxvPair>,
}

/// One `PT_LOAD` file-to-memory copy.
#[derive(Clone, Copy, Debug)]
struct SegmentCopy {
    file_off: usize,
    vaddr: u64,
    filesz: usize,
}

/// Validated, not-yet-applied mapping plan for one ELF image.
#[derive(Clone, Debug)]
pub(crate) struct ElfLoadPlan {
    pub entry: u64,
    /// Raw `e_flags` of the image (selects the PPC64 entry ABI).
    pub flags: u32,
    pub end: u64,
    pub thumb: bool,
    page_perms: BTreeMap<u64, PagePerm>,
    copies: Vec<SegmentCopy>,
}

const fn expected_machine(isa: &IsaInfo) -> Option<u16> {
    match isa.arch {
        ArchId::X86_64 => Some(EM_X86_64),
        ArchId::X86 => Some(ExtLinuxAbi::I386.elf_machine()),
        ArchId::Aarch64 => Some(EM_AARCH64),
        ArchId::Arm | ArchId::Thumb => Some(EM_ARM),
        ArchId::Riscv64 | ArchId::Riscv32 => Some(EM_RISCV),
        ArchId::Mips32 | ArchId::Mips64 => Some(ExtLinuxAbi::MipsO32.elf_machine()),
        ArchId::Custom(_) => None,
    }
}

/// Validate `image` against `isa` (class, byte order, machine) and return its metadata.
pub(crate) fn validate_elf_for_isa(image: &[u8], isa: &IsaInfo) -> Result<ElfAuxvInfo, i64> {
    let info = ElfAuxvInfo::parse(image).ok_or(ENOEXEC)?;
    let is_64 = image.get(EI_CLASS) == Some(&ELFCLASS64);
    let be = image.get(EI_DATA) == Some(&ELFDATA2MSB);
    if is_64 != (isa.addr_bits >= 64) || be != (isa.endian == Endianness::Big) {
        return Err(ENOEXEC);
    }
    // Custom ISAs without a Linux ABI table have no defined `e_machine`: fail closed.
    let want = expected_machine(isa)
        .or_else(|| ExtLinuxAbi::detect(isa).map(ExtLinuxAbi::elf_machine))
        .ok_or(ENOEXEC)?;
    if info.machine != want {
        return Err(ENOEXEC);
    }
    Ok(info)
}

fn perm_of(p_flags: u32) -> PagePerm {
    let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
    if (p_flags & PF_R) != 0 {
        bits |= PagePerm::READ.bits();
    }
    if (p_flags & PF_W) != 0 {
        bits |= PagePerm::WRITE.bits();
    }
    if (p_flags & PF_X) != 0 {
        bits |= PagePerm::EXEC.bits();
    }
    PagePerm::from_bits_retain(bits)
}

/// Build a bounds-checked mapping plan for `image` relocated by `bias`.
///
/// Pages shared by several `PT_LOAD` segments receive the union of their permissions (the
/// historical `execve` loader semantics, kept so tightly packed images stay executable).
/// Segments must fit the guest address width and may not overlap the initial stack window.
pub(crate) fn plan_elf_image(image: &[u8], isa: &IsaInfo, bias: u64) -> Result<ElfLoadPlan, i64> {
    let info = validate_elf_for_isa(image, isa)?;
    let phdrs = ElfAuxvInfo::program_headers(image).ok_or(ENOEXEC)?;
    let max_pages = MAX_IMAGE_MEM_BYTES / PAGE_SIZE as u64;
    let mut page_perms: BTreeMap<u64, PagePerm> = BTreeMap::new();
    let mut copies = Vec::new();
    let mut end = 0u64;
    for ph in phdrs
        .iter()
        .filter(|p| p.p_type == PT_LOAD && p.p_memsz != 0)
    {
        if ph.p_filesz > ph.p_memsz {
            return Err(ENOEXEC);
        }
        let file_end = ph.p_offset.checked_add(ph.p_filesz).ok_or(ENOEXEC)?;
        if file_end > image.len() as u64 {
            return Err(ENOEXEC);
        }
        let vaddr = ph.p_vaddr.checked_add(bias).ok_or(ENOEXEC)?;
        let span_end = vaddr.checked_add(ph.p_memsz).ok_or(ENOMEM)?;
        if isa.addr_bits <= 32 && span_end > ADDR_LIMIT_32 {
            return Err(ENOEXEC);
        }
        let stack_lo = DEFAULT_STACK_TOP - EXEC_STACK_SIZE;
        if vaddr < DEFAULT_STACK_TOP && span_end > stack_lo {
            return Err(ENOMEM);
        }
        let page_base = vaddr & !PAGE_MASK;
        let map_len = (span_end - page_base)
            .checked_add(PAGE_MASK)
            .ok_or(ENOMEM)?
            & !PAGE_MASK;
        let npages = map_len.max(PAGE_SIZE as u64) / PAGE_SIZE as u64;
        if npages > max_pages {
            return Err(ENOMEM);
        }
        let perm = perm_of(ph.p_flags);
        for p in 0..npages {
            let paddr = page_base.checked_add(p * PAGE_SIZE as u64).ok_or(ENOMEM)?;
            *page_perms.entry(paddr).or_insert(PagePerm::empty()) |= perm;
            if page_perms.len() as u64 > max_pages {
                return Err(ENOMEM);
            }
        }
        copies.push(SegmentCopy {
            file_off: usize::try_from(ph.p_offset).map_err(|_| ENOEXEC)?,
            vaddr,
            filesz: usize::try_from(ph.p_filesz).map_err(|_| ENOEXEC)?,
        });
        end = end.max(span_end);
    }
    if copies.is_empty() {
        return Err(ENOEXEC);
    }
    let raw_entry = info.entry.wrapping_add(bias);
    let is_arm = matches!(isa.arch, ArchId::Arm | ArchId::Thumb);
    Ok(ElfLoadPlan {
        entry: if is_arm { raw_entry & !1 } else { raw_entry },
        flags: info.flags,
        end,
        thumb: matches!(isa.arch, ArchId::Thumb) || (is_arm && (raw_entry & 1) != 0),
        page_perms,
        copies,
    })
}

impl ElfLoadPlan {
    /// Return `true` when any page of this plan lies in `[lo, hi)`.
    pub(crate) fn overlaps(&self, lo: u64, hi: u64) -> bool {
        lo < hi && self.page_perms.range(lo & !PAGE_MASK..hi).next().is_some()
    }
}

/// Virtual span (page aligned) occupied by `info`'s `PT_LOAD` segments.
pub(crate) fn image_span(info: &ElfAuxvInfo) -> u64 {
    let lo = info.min_load_vaddr & !PAGE_MASK;
    align_up(info.max_load_end.saturating_sub(lo), PAGE_SIZE as u64)
}

/// Default load bias for a main image (`PIE_LOAD_BIAS` for zero-based `ET_DYN`).
pub(crate) const fn main_load_bias(info: &ElfAuxvInfo) -> u64 {
    if info.is_pie && info.min_load_vaddr == 0 {
        PIE_LOAD_BIAS
    } else {
        0
    }
}

/// Contiguous run of pages sharing one permission set.
#[derive(Clone, Copy, Debug)]
struct MapRun {
    start: u64,
    len: u64,
    perm: PagePerm,
}

impl MapRun {
    fn map(self, mmu: &mut SoftMmu, space: AddressSpaceId) -> Result<(), i64> {
        mmu.map_range(Address::new(space, self.start), self.len, self.perm)
            .map_err(|_fault| ENOMEM)
    }
}

/// Map and populate every page of `plan` into `space` (no clearing, no rollback).
pub(crate) fn apply_elf_plan(
    plan: &ElfLoadPlan,
    image: &[u8],
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
) -> Result<(), i64> {
    let page = PAGE_SIZE as u64;
    let mut run: Option<MapRun> = None;
    for (&paddr, &perm) in &plan.page_perms {
        let fresh = MapRun {
            start: paddr,
            len: page,
            perm,
        };
        run = match run {
            Some(cur) if cur.start.checked_add(cur.len) == Some(paddr) && cur.perm == perm => {
                Some(MapRun {
                    len: cur.len + page,
                    ..cur
                })
            }
            Some(cur) => {
                cur.map(mmu, space)?;
                Some(fresh)
            }
            None => Some(fresh),
        };
    }
    if let Some(cur) = run {
        cur.map(mmu, space)?;
    }
    for copy in &plan.copies {
        if copy.filesz == 0 {
            continue;
        }
        let bytes = image
            .get(copy.file_off..copy.file_off + copy.filesz)
            .ok_or(ENOEXEC)?;
        mmu.write_bytes_raw(Address::new(space, copy.vaddr), bytes, true)
            .map_err(|_fault| ENOMEM)?;
    }
    Ok(())
}

/// Pick a page-aligned, unmapped interpreter base at or above `floor`.
pub(crate) fn choose_interp_base(
    mmu: &SoftMmu,
    space: AddressSpaceId,
    floor: u64,
    span: u64,
    addr_bits: u32,
) -> Result<u64, i64> {
    let limit = if addr_bits <= 32 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    };
    let mut base = align_up(floor, INTERP_ALIGN);
    for _ in 0..INTERP_PROBE_LIMIT {
        let end = base.checked_add(span).ok_or(ENOMEM)?;
        if end > limit {
            return Err(ENOMEM);
        }
        let collides_stack =
            base < DEFAULT_STACK_TOP && end > DEFAULT_STACK_TOP.saturating_sub(EXEC_STACK_SIZE);
        if !collides_stack && !mmu.has_any_mapped_in_range(space, base, end) {
            return Ok(base);
        }
        base = align_up(end, INTERP_ALIGN);
        if collides_stack {
            base = align_up(DEFAULT_STACK_TOP, INTERP_ALIGN);
        }
    }
    Err(ENOMEM)
}

/// Interpreter image validated and placed at `base`, ready to be mapped.
struct PlacedInterp {
    base: u64,
    plan: ElfLoadPlan,
    bytes: Vec<u8>,
}

/// Interpreter load address and the bias applied to its `PT_LOAD` virtual addresses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InterpSlot {
    pub base: u64,
    pub bias: u64,
}

/// Place an interpreter: `ET_DYN` images go to the first free aligned slot at or above
/// `floor`; `ET_EXEC` images are mapped at their link address (like the kernel) and fail with
/// `ENOMEM` if that range collides with the main image or an existing mapping.
pub(crate) fn interp_slot(
    mmu: &SoftMmu,
    isa: &IsaInfo,
    info: &ElfAuxvInfo,
    floor: u64,
    main: &ElfLoadPlan,
) -> Result<InterpSlot, i64> {
    let span = image_span(info);
    let link_base = info.min_load_vaddr & !PAGE_MASK;
    if !info.is_pie {
        let end = link_base.checked_add(span).ok_or(ENOMEM)?;
        if main.overlaps(link_base, end)
            || mmu.has_any_mapped_in_range(isa.default_space, link_base, end)
        {
            return Err(ENOMEM);
        }
        return Ok(InterpSlot {
            base: link_base,
            bias: 0,
        });
    }
    let base = choose_interp_base(mmu, isa.default_space, floor, span, isa.addr_bits)?;
    Ok(InterpSlot {
        base,
        bias: base.wrapping_sub(link_base),
    })
}

/// Maximum candidate bases probed by [`choose_interp_base`].
const INTERP_PROBE_LIMIT: usize = 4096;

/// Initial PC plus the PPC64 ABI registers the kernel sets at an ELF entry point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EntryRegs {
    /// Initial program counter.
    pub pc: u64,
    /// PPC64 ELFv1 TOC pointer loaded into `r2` from the entry function descriptor.
    pub toc: Option<u64>,
    /// PPC64 ELFv2 global entry address placed in `r12`.
    pub r12: Option<u64>,
}

/// Resolve the initial PC for an image entry point (after the image is mapped).
///
/// PPC64 ELFv2 (and unspecified-ABI little-endian) images start at `entry` with `r12 = entry`;
/// PPC64 ELFv1 images point `e_entry` at a function descriptor whose first two words hold the
/// real entry PC and the TOC (`r2`). Every other ABI starts at `entry` unchanged.
pub(crate) fn resolve_entry(
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    flags: u32,
    entry: u64,
) -> Result<EntryRegs, i64> {
    let plain = EntryRegs {
        pc: entry,
        ..EntryRegs::default()
    };
    if ExtLinuxAbi::detect(isa) != Some(ExtLinuxAbi::Ppc64) {
        return Ok(plain);
    }
    let abi = flags & EF_PPC64_ABI_MASK;
    let elf_v2 = abi == EF_PPC64_ABI_V2
        || (abi == EF_PPC64_ABI_UNSPECIFIED && isa.endian == Endianness::Little);
    if elf_v2 {
        return Ok(EntryRegs {
            r12: Some(entry),
            ..plain
        });
    }
    let space = isa.default_space;
    let mut word = |at: u64| -> Result<u64, i64> {
        mmu.read_int(Address::new(space, at), PPC64_DESC_WORD, isa.endian)
            .map(|v| v as u64)
            .map_err(|_fault| ENOEXEC)
    };
    let pc = word(entry)?;
    let toc = word(entry.wrapping_add(PPC64_DESC_WORD as u64))?;
    Ok(EntryRegs {
        pc,
        toc: Some(toc),
        r12: None,
    })
}

/// Reset `cpu` to a fresh architectural state (preserving `icount`) starting at `entry`.
///
/// Selects the ARM Thumb decoder mode when `thumb` is set and installs the PPC64 `r2`/`r12`
/// entry registers. Fails with `ENOEXEC` if a required context field or register is missing.
pub(crate) fn reset_cpu_for_entry(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    entry: EntryRegs,
    thumb: bool,
) -> Result<(), i64> {
    let icount = cpu.icount;
    *cpu = CpuState::new(isa);
    cpu.icount = icount;
    let mut ctx = isa.default_context;
    if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) {
        isa.set_context_field(&mut ctx, "TMode", u64::from(thumb))
            .map_err(|_missing| ENOEXEC)?;
    }
    cpu.context = ctx;
    cpu.pc = Address::new(isa.default_space, entry.pc);
    cpu.sync_pc_to_reg();
    if let Some(toc) = entry.toc {
        cpu.set_reg(isa, PPC64_TOC_REG, u128::from(toc))
            .map_err(|_missing| ENOEXEC)?;
    }
    if let Some(global_entry) = entry.r12 {
        cpu.set_reg(isa, PPC64_ENTRY_REG, u128::from(global_entry))
            .map_err(|_missing| ENOEXEC)?;
    }
    Ok(())
}

/// PPC64 TOC pointer register.
const PPC64_TOC_REG: &str = "r2";
/// PPC64 ELFv2 global-entry register.
const PPC64_ENTRY_REG: &str = "r12";

/// Maximum nested `#!` shebang script interpreter hops (`ELOOP` beyond this).
const MAX_SHEBANG_DEPTH: usize = 4;
const ELOOP: i64 = -40;

impl LinuxUserEnv {
    /// Resolve an `execve` target (including recursive `#!` shebang scripts) returning
    /// `(elf_bytes, rewritten_argv)`.
    pub(crate) fn resolve_exec_target(
        &self,
        initial_path: &str,
        initial_argv: Vec<String>,
    ) -> Result<(Vec<u8>, Vec<String>), i64> {
        let mut cur_path = initial_path.to_string();
        let mut cur_argv = if initial_argv.is_empty() {
            vec![cur_path.clone()]
        } else {
            initial_argv
        };
        for _ in 0..=MAX_SHEBANG_DEPTH {
            let bytes = self.resolve_exec_image(&cur_path)?;
            if !crate::linux_user_proc::is_shebang_script(&bytes) {
                return Ok((bytes, cur_argv));
            }
            let Some((interp, opt_arg)) = crate::linux_user_proc::parse_shebang(&bytes) else {
                return Err(ENOEXEC);
            };
            let mut next_argv = Vec::with_capacity(cur_argv.len() + 2);
            next_argv.push(interp.clone());
            if let Some(arg) = opt_arg {
                next_argv.push(arg);
            }
            next_argv.push(cur_path);
            if cur_argv.len() > 1 {
                next_argv.extend(cur_argv.into_iter().skip(1));
            }
            cur_path = interp;
            cur_argv = next_argv;
        }
        Err(ELOOP)
    }

    /// Resolve an `execve` target: registered in-memory images first, then guest files /
    /// `CowVfs` / the confined sysroot (when configured). Errors are negated errnos.
    pub(crate) fn resolve_exec_image(&self, path: &str) -> Result<Vec<u8>, i64> {
        if let Some(image) = self.procs.exec_images.get(path) {
            return Ok(image.clone());
        }
        if !self.fs.has_sources() {
            return Err(ENOENT);
        }
        self.fs
            .read_whole_file(&format!("/{}", path.trim_start_matches('/')))
    }

    /// Resolve the `PT_INTERP` interpreter of an `execve` target (`Ok(None)` for static images).
    pub(crate) fn resolve_exec_interp(&self, image: &[u8]) -> Result<Option<Vec<u8>>, i64> {
        let Some(info) = ElfAuxvInfo::parse(image) else {
            return Err(ENOEXEC);
        };
        match info.interp_path(image) {
            None => Ok(None),
            Some(raw) => self
                .resolve_interpreter(&String::from_utf8_lossy(raw))
                .map(Some),
        }
    }

    /// Resolve, validate, and place (but do not yet map) the `PT_INTERP` interpreter above
    /// both the main image end and the anonymous `mmap` cursor.
    fn place_interpreter(
        &self,
        mmu: &SoftMmu,
        isa: &IsaInfo,
        path: &str,
        main: &ElfLoadPlan,
    ) -> Result<PlacedInterp, ElfLoadError> {
        let bytes = self.resolve_interpreter(path).map_err(|errno| {
            ElfLoadError::InterpreterUnavailable {
                path: path.to_string(),
                errno,
            }
        })?;
        let bad = |errno| ElfLoadError::BadInterpreter {
            path: path.to_string(),
            errno,
        };
        let info = validate_elf_for_isa(&bytes, isa).map_err(bad)?;
        // Leave `brk` headroom above the main image so heap growth never meets `ld.so`.
        let brk_floor = main.end.max(MIN_BRK_FLOOR).saturating_add(BRK_GAP);
        let floor = self
            .mmap_next
            .max(brk_floor.saturating_add(INTERP_BRK_HEADROOM));
        let slot = interp_slot(mmu, isa, &info, floor, main).map_err(bad)?;
        let plan = plan_elf_image(&bytes, isa, slot.bias).map_err(bad)?;
        Ok(PlacedInterp {
            base: slot.base,
            plan,
            bytes,
        })
    }

    /// Resolve the `PT_INTERP` interpreter bytes: registered `execve` images first, then
    /// in-memory guest files, then the confined host sysroot.
    pub(crate) fn resolve_interpreter(&self, path: &str) -> Result<Vec<u8>, i64> {
        if let Some(image) = self.procs.exec_images.get(path) {
            return Ok(image.clone());
        }
        if !self.fs.has_sources() {
            return Err(ENOENT);
        }
        self.fs.read_whole_file(path)
    }

    /// Load a static or dynamically linked ELF executable into `mmu` and prepare `cpu` to run.
    ///
    /// Maps the main image (zero-based `ET_DYN` images are biased by `0x40_0000`), the
    /// `PT_INTERP` interpreter (if present) at a non-overlapping base, a 2 MiB stack below
    /// [`DEFAULT_STACK_TOP`], writes the SysV initial stack with a complete `auxv`, sets the
    /// stack pointer and the initial PC (interpreter entry for dynamic images), and moves the
    /// `brk` / `mmap` cursors past every mapped image. Existing mappings in `mmu` are kept.
    ///
    /// # Errors
    ///
    /// Returns [`ElfLoadError`] when an image is malformed or mismatched, when the
    /// interpreter cannot be resolved from any configured source (fail closed), or when
    /// mapping fails.
    pub fn load_elf_executable(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        req: &ElfExecRequest<'_>,
    ) -> Result<ElfLoadReport, ElfLoadError> {
        if crate::linux_user_proc::is_shebang_script(req.image) {
            let Some((interp_path, opt_arg)) = crate::linux_user_proc::parse_shebang(req.image)
            else {
                return Err(ElfLoadError::BadMainImage { errno: ENOEXEC });
            };
            let script_path = req.argv.first().copied().unwrap_or("/script");
            let mut argv_owned: Vec<String> = Vec::with_capacity(req.argv.len() + 2);
            argv_owned.push(interp_path.clone());
            if let Some(arg) = opt_arg {
                argv_owned.push(arg);
            }
            argv_owned.push(script_path.to_string());
            for a in req.argv.iter().skip(1) {
                argv_owned.push((*a).to_string());
            }
            let (resolved_bytes, final_argv) =
                self.resolve_exec_target(&interp_path, argv_owned)
                    .map_err(|errno| ElfLoadError::InterpreterUnavailable {
                        path: interp_path,
                        errno,
                    })?;
            let argv_refs: Vec<&str> = final_argv.iter().map(String::as_str).collect();
            let sub_req = ElfExecRequest {
                image: &resolved_bytes,
                argv: &argv_refs,
                envp: req.envp,
            };
            return self.load_elf_executable(cpu, mmu, isa, &sub_req);
        }
        let space = isa.default_space;
        let main_info = validate_elf_for_isa(req.image, isa)
            .map_err(|errno| ElfLoadError::BadMainImage { errno })?;
        let bias = main_load_bias(&main_info);
        let main_plan = plan_elf_image(req.image, isa, bias)
            .map_err(|errno| ElfLoadError::BadMainImage { errno })?;
        let interp_path = main_info
            .interp_path(req.image)
            .map(|p| String::from_utf8_lossy(p).into_owned());
        let interp = match &interp_path {
            None => None,
            Some(path) => Some(self.place_interpreter(mmu, isa, path, &main_plan)?),
        };
        let total_new_pages = main_plan.page_perms.len()
            + interp.as_ref().map_or(0, |p| p.plan.page_perms.len())
            + (EXEC_STACK_SIZE as usize / PAGE_SIZE);
        let needed_bytes = (total_new_pages as u64).saturating_mul(PAGE_SIZE as u64);
        if self.check_ram_budget(mmu, needed_bytes).is_err() {
            return Err(ElfLoadError::BadMainImage { errno: ENOMEM });
        }
        let map_err =
            |errno: i64| ElfLoadError::Map(format!("segment mapping failed (errno {errno})"));
        apply_elf_plan(&main_plan, req.image, mmu, space).map_err(map_err)?;
        if let Some(placed) = &interp {
            apply_elf_plan(&placed.plan, &placed.bytes, mmu, space).map_err(map_err)?;
        }
        let stack_base = DEFAULT_STACK_TOP - EXEC_STACK_SIZE;
        if !mmu.has_any_mapped_in_range(space, stack_base, DEFAULT_STACK_TOP) {
            mmu.map_range(
                Address::new(space, stack_base),
                EXEC_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|e| ElfLoadError::Map(format!("stack mapping failed: {e}")))?;
        }
        mmu.record_code_space_invalidation(space);

        let auxv: Vec<AuxvPair> = match &interp {
            Some(placed) => main_info.to_dynamic_auxv_pairs(bias, placed.base),
            None => main_info
                .to_auxv_pairs(bias)
                .into_iter()
                .map(|(key, value)| AuxvPair::new(key, value))
                .collect(),
        };
        let brk_base = main_plan.end.max(MIN_BRK_FLOOR).saturating_add(BRK_GAP);
        self.set_brk_base(brk_base);
        let mapped_end = interp
            .as_ref()
            .map_or(main_plan.end, |placed| placed.plan.end);
        if mapped_end > self.mmap_next {
            self.mmap_next = align_up(mapped_end, PAGE_SIZE as u64);
        }
        let start_plan = interp.as_ref().map_or(&main_plan, |placed| &placed.plan);
        let entry =
            resolve_entry(mmu, isa, start_plan.flags, start_plan.entry).map_err(|errno| {
                ElfLoadError::Map(format!("entry descriptor unreadable (errno {errno})"))
            })?;
        reset_cpu_for_entry(cpu, isa, entry, start_plan.thumb).map_err(|errno| {
            ElfLoadError::Map(format!("entry register setup failed (errno {errno})"))
        })?;
        let raw_auxv: Vec<(u64, u64)> = auxv.iter().map(|p| (p.key, p.value)).collect();
        let sp = self
            .setup_initial_stack(
                cpu,
                mmu,
                isa,
                DEFAULT_STACK_TOP - EXEC_STACK_HEADROOM,
                req.argv,
                req.envp,
                &raw_auxv,
            )
            .map_err(|e| ElfLoadError::Map(format!("initial stack setup failed: {e}")))?;
        Ok(ElfLoadReport {
            main_entry: main_plan.entry,
            load_bias: bias,
            interp_path,
            interp_base: interp.as_ref().map(|placed| placed.base),
            interp_entry: interp.as_ref().map(|placed| placed.plan.entry),
            initial_pc: entry.pc,
            initial_sp: sp,
            brk_base: self.brk_base,
            auxv,
        })
    }
}
