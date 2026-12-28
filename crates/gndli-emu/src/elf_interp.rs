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

use gndli_core::elf_auxv::{ElfAuxvInfo, PF_R, PF_W, PF_X, PT_LOAD};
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
const EM_386: u16 = 3;
const EM_MIPS: u16 = 8;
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

/// One `auxv` entry placed on the initial stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxvEntry {
    /// `AT_*` key.
    pub key: u64,
    /// Value.
    pub value: u64,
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
    pub auxv: Vec<AuxvEntry>,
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
    pub end: u64,
    pub thumb: bool,
    page_perms: BTreeMap<u64, PagePerm>,
    copies: Vec<SegmentCopy>,
}

const fn expected_machine(isa: &IsaInfo) -> Option<u16> {
    match isa.arch {
        ArchId::X86_64 => Some(EM_X86_64),
        ArchId::X86 => Some(EM_386),
        ArchId::Aarch64 => Some(EM_AARCH64),
        ArchId::Arm | ArchId::Thumb => Some(EM_ARM),
        ArchId::Riscv64 | ArchId::Riscv32 => Some(EM_RISCV),
        ArchId::Mips32 | ArchId::Mips64 => Some(EM_MIPS),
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
    let want =
        expected_machine(isa).or_else(|| ExtLinuxAbi::detect(isa).map(ExtLinuxAbi::elf_machine));
    if let Some(want) = want
        && info.machine != want
    {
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
        end,
        thumb: matches!(isa.arch, ArchId::Thumb) || (is_arm && (raw_entry & 1) != 0),
        page_perms,
        copies,
    })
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

/// Maximum candidate bases probed by [`choose_interp_base`].
const INTERP_PROBE_LIMIT: usize = 4096;

impl LinuxUserEnv {
    /// Resolve an `execve` target: registered in-memory images first, then guest files /
    /// the confined sysroot (when configured). `None` means `ENOENT`.
    pub(crate) fn resolve_exec_image(&self, path: &str) -> Option<Vec<u8>> {
        if let Some(image) = self.procs.exec_images.get(path) {
            return Some(image.clone());
        }
        if !self.fs.has_sources() {
            return None;
        }
        match self
            .fs
            .read_whole_file(&format!("/{}", path.trim_start_matches('/')))
        {
            Ok(bytes) => Some(bytes),
            Err(errno) => {
                debug_assert!(errno < 0);
                None
            }
        }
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
        main_end: u64,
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
        let floor = self.mmap_next.max(main_end);
        let base = choose_interp_base(
            mmu,
            isa.default_space,
            floor,
            image_span(&info),
            isa.addr_bits,
        )
        .map_err(bad)?;
        let ibias = base.wrapping_sub(info.min_load_vaddr & !PAGE_MASK);
        let plan = plan_elf_image(&bytes, isa, ibias).map_err(bad)?;
        Ok(PlacedInterp { base, plan, bytes })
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
            Some(path) => Some(self.place_interpreter(mmu, isa, path, main_plan.end)?),
        };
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

        let auxv = match &interp {
            Some(placed) => main_info.to_dynamic_auxv_pairs(bias, placed.base),
            None => main_info.to_auxv_pairs(bias),
        };
        let brk_base = main_plan.end.max(MIN_BRK_FLOOR).saturating_add(BRK_GAP);
        self.set_brk_base(brk_base);
        if let Some(placed) = &interp {
            self.mmap_next = self
                .mmap_next
                .max(align_up(placed.plan.end, PAGE_SIZE as u64));
        }
        let start_plan = interp.as_ref().map_or(&main_plan, |placed| &placed.plan);
        let (pc, thumb) = (start_plan.entry, start_plan.thumb);
        let icount = cpu.icount;
        *cpu = CpuState::new(isa);
        cpu.icount = icount;
        let mut ctx = isa.default_context;
        if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) {
            let _tmode = isa.set_context_field(&mut ctx, "TMode", u64::from(thumb));
        }
        cpu.context = ctx;
        cpu.pc = Address::new(space, pc);
        cpu.sync_pc_to_reg();
        let sp = self
            .setup_initial_stack(
                cpu,
                mmu,
                isa,
                DEFAULT_STACK_TOP - EXEC_STACK_HEADROOM,
                req.argv,
                req.envp,
                &auxv,
            )
            .map_err(|e| ElfLoadError::Map(format!("initial stack setup failed: {e}")))?;
        Ok(ElfLoadReport {
            main_entry: main_plan.entry,
            load_bias: bias,
            interp_path,
            interp_base: interp.as_ref().map(|placed| placed.base),
            interp_entry: interp.as_ref().map(|placed| placed.plan.entry),
            initial_pc: pc,
            initial_sp: sp,
            brk_base: self.brk_base,
            auxv: auxv
                .into_iter()
                .map(|(key, value)| AuxvEntry { key, value })
                .collect(),
        })
    }
}
