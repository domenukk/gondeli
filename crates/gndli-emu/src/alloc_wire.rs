//! Wiring for drop-in heap allocation (`alloc_dropin`), Tier-1/Tier-2 allocator detection
//! (`alloc_detect`), 7-ISA ABI `return_from_hook`, 13 fast `mem*`/`str*` helpers, confined
//! `Preload` `ET_DYN` validation, runtime `page_size()`, and stack redzones (`G29`).
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic at output boundaries, and
//! `wasm32-unknown-unknown`-compatible.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, ArchId, FastMap, new_fast_map};
use gndli_sleigh::IsaInfo;
use serde::{Deserialize, Serialize};

use crate::alloc_detect::{
    AllocFamily, AllocKind, AllocOverrideTable, AllocScanner, DetectedAlloc, normalize_symbol_name,
};
use crate::alloc_dropin::{
    DropInAllocator, DropInAllocatorConfig, DropInAllocatorMode, POISON_REDZONE, guest_memcmp,
    guest_memcpy, guest_memmove, guest_memset, guest_strcmp, guest_strcpy, guest_strlen,
};
pub use crate::alloc_mem::{
    guest_bzero, guest_memchr, guest_strchr, guest_strncmp, guest_strncpy, guest_strnlen,
};
use crate::error::{EmuExit, MemAccessFault, MemFaultKind, SanitizerKind};
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;
use crate::value::Value;
use crate::vmi::{AsanAndTaint, ViolationRing, VmiBus};

/// Minimum allowed runtime guest page size (`4 KiB`).
pub const MIN_RUNTIME_PAGE_SIZE: u64 = 4_096;

/// Maximum allowed runtime guest page size (`64 KiB`, e.g. AArch64 64K kernels).
pub const MAX_RUNTIME_PAGE_SIZE: u64 = 65_536;

/// Default stack redzone padding in bytes on each side of a guarded frame.
pub const DEFAULT_STACK_REDZONE: u64 = 16;

/// High-level allocator interposition policy (`G29`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AllocPolicy {
    /// Tight coalescing drop-in allocator with no redzones or guard pages.
    Native,
    /// Byte-granular leading/trailing redzones, poison fill, and FIFO quarantine.
    #[default]
    Redzone,
    /// Right-aligned allocation backed by a trailing `PagePerm::empty()` guard page.
    GuardPage,
    /// Left-aligned allocation preceded by a leading `PagePerm::empty()` guard page.
    GuardPageUnderflow,
    /// Guest-loaded confined `ET_DYN` shared-object interposer (denied when `secure == true`).
    Preload {
        /// Virtual/confined path inside the pre-registered guest image table.
        path: String,
    },
}

impl AllocPolicy {
    /// Convert this policy into the corresponding [`DropInAllocatorMode`], returning `None` for
    /// [`Self::Preload`] (which delegates to the guest `ET_DYN` library instead of host hooks).
    #[must_use]
    pub const fn dropin_mode(&self) -> Option<DropInAllocatorMode> {
        match self {
            Self::Native => Some(DropInAllocatorMode::Native),
            Self::Redzone => Some(DropInAllocatorMode::Redzone),
            Self::GuardPage => Some(DropInAllocatorMode::GuardPage),
            Self::GuardPageUnderflow => Some(DropInAllocatorMode::GuardPageUnderflow),
            Self::Preload { .. } => None,
        }
    }
}

/// Configuration for [`AllocHookRouter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocWireConfig {
    /// Active interposition policy.
    pub policy: AllocPolicy,
    /// Managed guest address space (default: `AddressSpaceId(0)`).
    pub space: AddressSpaceId,
    /// Base virtual address for the drop-in heap.
    pub heap_base: u64,
    /// Total virtual size of the drop-in heap in bytes.
    pub heap_size: u64,
    /// Runtime guest page size (`4096..=65536`, power of two).
    pub page_size: u64,
    /// Stack redzone padding in bytes on each side of a guarded stack frame.
    pub stack_redzone: u64,
    /// Whether execution runs in secure mode (`AT_SECURE` — denies [`AllocPolicy::Preload`]).
    pub secure: bool,
    /// Enable Tier-2 stripped-binary `--deep-alloc-detect` structural heuristics.
    pub deep_alloc_detect: bool,
    /// Hook the 13 fast `mem*`/`str*` libc primitives in addition to allocator entrypoints.
    pub hook_fast_mem_ops: bool,
    /// Explicit `--alloc-fn` overrides taking precedence over symbol and deep detection.
    pub overrides: AllocOverrideTable,
    /// Optional fine-grained override for [`DropInAllocatorConfig`].
    pub dropin: Option<DropInAllocatorConfig>,
}

impl Default for AllocWireConfig {
    fn default() -> Self {
        Self {
            policy: AllocPolicy::Redzone,
            space: AddressSpaceId(0),
            heap_base: 0x5000_0000,
            heap_size: 16 * 1024 * 1024,
            page_size: PAGE_SIZE as u64,
            stack_redzone: DEFAULT_STACK_REDZONE,
            secure: false,
            deep_alloc_detect: false,
            hook_fast_mem_ops: true,
            overrides: AllocOverrideTable::new(),
            dropin: None,
        }
    }
}

impl AllocWireConfig {
    /// Validate configuration invariants (power-of-two `page_size`, `Preload` denied when secure).
    pub fn validate(&self) -> Result<(), String> {
        if !self.page_size.is_power_of_two()
            || !(MIN_RUNTIME_PAGE_SIZE..=MAX_RUNTIME_PAGE_SIZE).contains(&self.page_size)
        {
            return Err(format!(
                "invalid runtime page_size {} (expected power of two in {}..={})",
                self.page_size, MIN_RUNTIME_PAGE_SIZE, MAX_RUNTIME_PAGE_SIZE
            ));
        }
        if let AllocPolicy::Preload { path } = &self.policy {
            if self.secure {
                return Err(
                    "AllocPolicy::Preload is denied when secure (AT_SECURE) is true".into(),
                );
            }
            validate_confined_preload_path(path)?;
        }
        Ok(())
    }
}

/// Validate that a `Preload` image path is non-empty, NUL-free, and confined (no `..` segments).
pub fn validate_confined_preload_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.contains('\0') {
        return Err("preload path must be non-empty and contain no NUL bytes".into());
    }
    if path.contains('\\') {
        return Err("preload path must not contain backslashes".into());
    }
    for seg in path.split('/') {
        if seg == ".." || seg == "." {
            return Err(format!(
                "preload path `{path}` escapes confinement via `{seg}`"
            ));
        }
    }
    if path.contains("//") {
        return Err(format!("preload path `{path}` contains empty segment"));
    }
    Ok(())
}

/// Validate that `bytes` is a well-formed ELF shared object (`ET_DYN`, `e_type == 3`).
pub fn validate_preload_et_dyn(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 52 || !bytes.starts_with(b"\x7fELF") {
        return Err("preload image is not a valid ELF file".into());
    }
    let class = bytes[4];
    let data = bytes[5];
    if class != 1 && class != 2 {
        return Err(format!("unsupported ELF class {class} in preload image"));
    }
    if class == 2 && bytes.len() < 64 {
        return Err("truncated ELF64 header in preload image".into());
    }
    let e_type = match data {
        1 => u16::from_le_bytes([bytes[16], bytes[17]]),
        2 => u16::from_be_bytes([bytes[16], bytes[17]]),
        _ => {
            return Err(format!(
                "unsupported ELF endianness {data} in preload image"
            ));
        }
    };
    if e_type != 3 {
        return Err(format!(
            "preload image must be ET_DYN (3), got e_type={e_type}"
        ));
    }
    Ok(())
}

/// The 13 `O(1)` / page-chunked libc `mem*`/`str*` helpers wired by [`AllocHookRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FastMemOp {
    /// `memcpy(dst, src, n)`.
    Memcpy,
    /// `memmove(dst, src, n)`.
    Memmove,
    /// `memset(dst, c, n)`.
    Memset,
    /// `memcmp(a, b, n)`.
    Memcmp,
    /// `memchr(s, c, n)`.
    Memchr,
    /// `bzero(dst, n)`.
    Bzero,
    /// `strlen(s)`.
    Strlen,
    /// `strnlen(s, maxlen)`.
    Strnlen,
    /// `strcmp(a, b)`.
    Strcmp,
    /// `strncmp(a, b, n)`.
    Strncmp,
    /// `strcpy(dst, src)`.
    Strcpy,
    /// `strncpy(dst, src, n)`.
    Strncpy,
    /// `strchr(s, c)`.
    Strchr,
}

impl FastMemOp {
    /// Classify a normalized symbol name into one of the 13 fast `mem*`/`str*` helpers.
    ///
    /// Note: fortified `*_chk` aliases (`__memcpy_chk`/`__memmove_chk`/`__memset_chk`) are
    /// intentionally excluded so guest-side `dstlen` FORTIFY bounds checks are preserved.
    #[must_use]
    pub fn classify(raw_name: &str) -> Option<Self> {
        match normalize_symbol_name(raw_name) {
            "memcpy" => Some(Self::Memcpy),
            "memmove" => Some(Self::Memmove),
            "memset" => Some(Self::Memset),
            "memcmp" | "bcmp" => Some(Self::Memcmp),
            "memchr" => Some(Self::Memchr),
            "bzero" | "explicit_bzero" => Some(Self::Bzero),
            "strlen" => Some(Self::Strlen),
            "strnlen" => Some(Self::Strnlen),
            "strcmp" => Some(Self::Strcmp),
            "strncmp" => Some(Self::Strncmp),
            "strcpy" => Some(Self::Strcpy),
            "strncpy" => Some(Self::Strncpy),
            "strchr" | "index" => Some(Self::Strchr),
            _ => None,
        }
    }
}

/// Target dispatched when a registered breakpoint hits in [`AllocHookRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HookTarget {
    /// Heap allocator primitive (`malloc`/`calloc`/`realloc`/`free`/etc.).
    Alloc(AllocKind),
    /// Fast `mem*`/`str*` memory helper.
    FastMem(FastMemOp),
}

/// Guarded stack-frame redzone interval tracked by [`StackRedzoneTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StackFrameGuard {
    frame_base: u64,
    frame_size: u64,
    lead_start: u64,
    lead_end: u64,
    trail_start: u64,
    trail_end: u64,
}

/// Tracks leading and trailing `PagePerm::empty()` stack redzones around active guest frames.
#[derive(Clone, Debug, Default)]
pub struct StackRedzoneTracker {
    space: AddressSpaceId,
    frames: Vec<StackFrameGuard>,
    redzones: BTreeMap<u64, u64>,
}

impl StackRedzoneTracker {
    /// Create a tracker scoped to `space`.
    #[must_use]
    pub const fn new(space: AddressSpaceId) -> Self {
        Self {
            space,
            frames: Vec::new(),
            redzones: BTreeMap::new(),
        }
    }

    /// Return the number of currently active guarded stack frames.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    /// Protect `pad` bytes immediately below `frame_base` and immediately above
    /// `frame_base + frame_size` with `PagePerm::empty()` and [`POISON_REDZONE`].
    pub fn push_frame(
        &mut self,
        mmu: &mut SoftMmu,
        frame_base: u64,
        frame_size: u64,
        pad: u64,
    ) -> Result<(), EmuExit> {
        if pad == 0 {
            return Ok(());
        }
        let pad = pad.min(PAGE_SIZE as u64);
        let lead_start = frame_base.saturating_sub(pad);
        let lead_end = frame_base;
        let trail_start = frame_base
            .checked_add(frame_size)
            .ok_or_else(|| EmuExit::HostTrap("stack redzone overflow".into()))?;
        let trail_end = trail_start
            .checked_add(pad)
            .ok_or_else(|| EmuExit::HostTrap("stack redzone overflow".into()))?;
        let poison = vec![POISON_REDZONE; pad.min(PAGE_SIZE as u64) as usize];
        for (s, e) in [(lead_start, lead_end), (trail_start, trail_end)] {
            let len = e.saturating_sub(s);
            if len == 0 {
                continue;
            }
            let addr = Address::new(self.space, s);
            mmu.write_bytes_raw(
                addr,
                &poison[..len.min(poison.len() as u64) as usize],
                false,
            )
            .map_err(MemAccessFault::into_emu_exit)?;
            mmu.protect_range(addr, len, PagePerm::empty())
                .map_err(MemAccessFault::into_emu_exit)?;
            self.redzones.insert(s, e);
        }
        self.frames.push(StackFrameGuard {
            frame_base,
            frame_size,
            lead_start,
            lead_end,
            trail_start,
            trail_end,
        });
        Ok(())
    }

    /// Pop the most recent guarded stack frame and restore `READ | WRITE` permissions on its redzones.
    pub fn pop_frame(&mut self, mmu: &mut SoftMmu) -> Result<bool, EmuExit> {
        let Some(g) = self.frames.pop() else {
            return Ok(false);
        };
        let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
        for (s, e) in [(g.lead_start, g.lead_end), (g.trail_start, g.trail_end)] {
            let len = e.saturating_sub(s);
            if len > 0 {
                let _rem = self.redzones.remove(&s);
                mmu.protect_range(Address::new(self.space, s), len, rw)
                    .map_err(MemAccessFault::into_emu_exit)?;
            }
        }
        Ok(true)
    }

    /// Classify a memory fault at `addr` if it falls inside an active stack redzone.
    #[must_use]
    pub fn classify_fault(&self, addr: Address) -> Option<(SanitizerKind, String)> {
        if addr.space != self.space {
            return None;
        }
        let off = addr.offset;
        if let Some((&s, &e)) = self.redzones.range(..=off).next_back()
            && off >= s
            && off < e
        {
            return Some((
                SanitizerKind::AsanOutOfBounds,
                format!("stack-buffer-overflow in redzone [{s:#x}, {e:#x}) at {off:#x}"),
            ));
        }
        None
    }

    /// Return the base and size of the top guarded frame, if any.
    #[must_use]
    pub fn top_frame(&self) -> Option<(u64, u64)> {
        self.frames.last().map(|g| (g.frame_base, g.frame_size))
    }
}

/// Summary descriptor for one stripped-binary function inspected by `--deep-alloc-detect`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrippedFnHint {
    /// Function entry address.
    pub addr: u64,
    /// Estimated function byte length.
    pub byte_len: u32,
    /// Number of integer arguments observed before first write.
    pub arg_count: u8,
    /// `true` if function directly or transitively calls `brk` or `mmap`.
    pub calls_brk_or_mmap: bool,
    /// `true` if function directly or transitively calls `munmap`.
    pub calls_munmap: bool,
    /// `true` if function contains an integer multiply feeding an allocation/size call.
    pub multiplies_first_two_args: bool,
    /// `true` if function zero-fills the returned buffer (or calls `memset(p, 0, n)`).
    pub zeroes_result: bool,
    /// `true` if function masks/aligns size up to a 16-byte boundary (`+ 15 & !15`).
    pub aligns_size_16: bool,
    /// `true` if function checks its first argument against `NULL` (`0`) and returns early.
    pub null_guard_arg0: bool,
    /// `true` if function reads a negative-offset chunk header (`[arg0 - 8]` or `[arg0 - 16]`).
    pub reads_negative_header: bool,
    /// `true` if function returns a non-void pointer register.
    pub returns_value: bool,
}

/// Tier-2 stripped-binary `--deep-alloc-detect` deterministic structural heuristic scanner.
///
/// Emits `DetectedAlloc` candidates (`AllocFamily::Custom`, `is_override: false`) sorted by
/// `(addr, name)`. Any existing symbol or `--alloc-fn` override at the same address wins when
/// installed via [`AllocHookRouter`].
#[must_use]
pub fn deep_detect_allocators(
    space: AddressSpaceId,
    hints: &[StrippedFnHint],
) -> Vec<DetectedAlloc> {
    let mut out = Vec::new();
    for h in hints {
        let kind = if h.returns_value
            && h.multiplies_first_two_args
            && h.zeroes_result
            && h.arg_count >= 2
        {
            Some((AllocKind::Calloc, "deep_calloc"))
        } else if h.returns_value && h.calls_brk_or_mmap && h.aligns_size_16 && h.arg_count >= 1 {
            Some((AllocKind::Malloc, "deep_malloc"))
        } else if !h.returns_value
            && h.null_guard_arg0
            && (h.reads_negative_header || h.calls_munmap)
        {
            Some((AllocKind::Free, "deep_free"))
        } else {
            None
        };
        if let Some((k, prefix)) = kind {
            out.push(DetectedAlloc {
                addr: Address::new(space, h.addr),
                name: format!("{prefix}_{:#x}", h.addr),
                family: AllocFamily::Custom,
                kind: k,
                is_override: false,
            });
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Read integer call argument `index` across 7+ supported ISAs (`X86_64`, `X86`, `Aarch64`,
/// `Arm`/`Thumb`, `Riscv64`/`Riscv32`, `Mips32`, and `Mips64` N64 `a0..a7` with `t0..t3` alias
/// fallback for O32-named 64-bit SLEIGH specs).
pub fn read_call_arg(
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    index: usize,
) -> Result<u64, EmuExit> {
    let names: &[&str] = match isa.arch {
        ArchId::X86_64 => &["RDI", "RSI", "RDX", "RCX", "R8", "R9"],
        ArchId::Aarch64 => &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"],
        ArchId::Arm | ArchId::Thumb => &["r0", "r1", "r2", "r3"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"],
        ArchId::Mips32 => &["a0", "a1", "a2", "a3"],
        ArchId::Mips64 => &["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"],
        ArchId::X86 => &[],
        ArchId::Custom(_) => &[],
    };
    if let Some(&reg_name) = names.get(index)
        && let Some(val) = read_reg_u64(cpu, isa, reg_name)
    {
        return Ok(val);
    }
    // MIPS64 N64 maps `$8..$11` (`a4..a7`), which O32-named SLEIGH specs expose as `t0..t3`.
    if isa.arch == ArchId::Mips64
        && let Some(o32_alias) = ["t0", "t1", "t2", "t3"].get(index.wrapping_sub(4))
        && let Some(val) = read_reg_u64(cpu, isa, o32_alias)
    {
        return Ok(val);
    }
    // cdecl / stack-spill fallback (x86 32-bit, or ARM/MIPS/RISC-V/AArch64/x86_64 overflow args).
    let (sp_name, slot_bytes, skip_slots) = match isa.arch {
        ArchId::X86 => ("ESP", 4usize, 1 + index),
        ArchId::X86_64 => ("RSP", 8usize, 1 + index.saturating_sub(6)),
        ArchId::Aarch64 => ("sp", 8usize, index.saturating_sub(8)),
        ArchId::Arm | ArchId::Thumb => ("sp", 4usize, index.saturating_sub(4)),
        ArchId::Mips32 => ("sp", 4usize, index),
        ArchId::Mips64 => ("sp", 8usize, index.saturating_sub(8)),
        ArchId::Riscv32 => ("sp", 4usize, index.saturating_sub(8)),
        ArchId::Riscv64 => ("sp", 8usize, index.saturating_sub(8)),
        ArchId::Custom(_) => {
            return Err(EmuExit::HostTrap(format!(
                "unsupported call argument index {index} for {:?}",
                isa.arch
            )));
        }
    };
    let sp = read_reg_u64(cpu, isa, sp_name)
        .ok_or_else(|| EmuExit::HostTrap(format!("missing stack pointer `{sp_name}`")))?;
    let addr = sp
        .checked_add((skip_slots as u64).saturating_mul(slot_bytes as u64))
        .ok_or_else(|| EmuExit::HostTrap("call argument stack address overflow".into()))?;
    mmu.read_int(
        Address::new(isa.default_space, addr),
        slot_bytes,
        isa.endian,
    )
    .map(|v| v as u64)
    .map_err(MemAccessFault::into_emu_exit)
}

/// Write return value `val` to the ABI return register and transfer control back to the caller
/// across 7+ ISAs (`X86_64`, `X86`, `Aarch64`, `Arm`/`Thumb`, `Riscv64`, `Riscv32`,
/// `Mips32`/`Mips64`).
pub fn return_from_hook(
    cpu: &mut CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    ret_val: Option<u64>,
) -> Result<Address, EmuExit> {
    if let Some(val) = ret_val {
        let ret_reg = match isa.arch {
            ArchId::X86_64 => "RAX",
            ArchId::X86 => "EAX",
            ArchId::Aarch64 => "x0",
            ArchId::Arm | ArchId::Thumb => "r0",
            ArchId::Riscv64 | ArchId::Riscv32 => "a0",
            ArchId::Mips32 | ArchId::Mips64 => "v0",
            ArchId::Custom(_) => {
                return Err(EmuExit::HostTrap(format!(
                    "unsupported return_from_hook arch {:?}",
                    isa.arch
                )));
            }
        };
        write_reg_u64(cpu, isa, ret_reg, val)?;
    }
    let next_pc = match isa.arch {
        ArchId::X86_64 => pop_stack_ptr(cpu, mmu, isa, "RSP", 8)?,
        ArchId::X86 => pop_stack_ptr(cpu, mmu, isa, "ESP", 4)?,
        ArchId::Aarch64 => {
            let lr = read_reg_u64(cpu, isa, "x30")
                .ok_or_else(|| EmuExit::HostTrap("missing AArch64 x30 link register".into()))?;
            crate::pac::xpaci(lr, &cpu.pac)
        }
        ArchId::Arm | ArchId::Thumb => {
            let lr = read_reg_u64(cpu, isa, "lr")
                .or_else(|| read_reg_u64(cpu, isa, "r14"))
                .ok_or_else(|| EmuExit::HostTrap("missing ARM lr link register".into()))?;
            let thumb = (lr & 1) != 0;
            let _set = isa.set_context_field(&mut cpu.context, "TMode", u64::from(thumb));
            lr & !1
        }
        ArchId::Riscv64 | ArchId::Riscv32 => {
            read_reg_u64(cpu, isa, "ra")
                .ok_or_else(|| EmuExit::HostTrap("missing RISC-V ra link register".into()))?
                & !1
        }
        ArchId::Mips32 | ArchId::Mips64 => read_reg_u64(cpu, isa, "ra")
            .ok_or_else(|| EmuExit::HostTrap("missing MIPS ra link register".into()))?,
        ArchId::Custom(_) => {
            return Err(EmuExit::HostTrap(format!(
                "unsupported return_from_hook arch {:?}",
                isa.arch
            )));
        }
    };
    let target = Address::new(isa.default_space, next_pc);
    cpu.pc = target;
    Ok(target)
}

fn pop_stack_ptr(
    cpu: &mut CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    sp_name: &str,
    width: usize,
) -> Result<u64, EmuExit> {
    let sp = read_reg_u64(cpu, isa, sp_name)
        .ok_or_else(|| EmuExit::HostTrap(format!("missing stack pointer `{sp_name}`")))?;
    let ret = mmu
        .read_int(Address::new(isa.default_space, sp), width, isa.endian)
        .map_err(MemAccessFault::into_emu_exit)?;
    write_reg_u64(cpu, isa, sp_name, sp.wrapping_add(width as u64))?;
    Ok(ret as u64)
}

fn read_reg_u64(cpu: &CpuState, isa: &IsaInfo, name: &str) -> Option<u64> {
    let vn = isa.registers.varnode_by_name(name)?;
    Some(cpu.read_varnode(vn).ok()?.as_u64()) // HYGIENE: missing/wide register returns None
}

fn write_reg_u64(cpu: &mut CpuState, isa: &IsaInfo, name: &str, val: u64) -> Result<(), EmuExit> {
    let vn = isa
        .registers
        .varnode_by_name(name)
        .ok_or_else(|| EmuExit::HostTrap(format!("missing register `{name}`")))?;
    let v = Value::from_u64(val, vn.size as u8);
    cpu.write_varnode(vn, &v)
        .map_err(|e| EmuExit::HostTrap(format!("write_reg_u64 `{name}`: {e}")))
}

/// Breakpoint-driven dispatcher wiring [`DropInAllocator`], [`AllocScanner`], the 13 fast
/// `mem*`/`str*` helpers, and [`StackRedzoneTracker`] into [`crate::Emulator`].
#[derive(Clone, Debug)]
pub struct AllocHookRouter {
    config: AllocWireConfig,
    allocator: DropInAllocator,
    scanner: AllocScanner,
    hooks: FastMap<u64, HookTarget>,
    stack: StackRedzoneTracker,
    preload_image: Option<Vec<u8>>,
    dispatch_count: u64,
    next_mte_tag: u8,
}

impl AllocHookRouter {
    /// Construct and validate a new [`AllocHookRouter`].
    pub fn new(config: AllocWireConfig) -> Result<Self, String> {
        config.validate()?;
        let space = config.space;
        let mode = config
            .policy
            .dropin_mode()
            .unwrap_or(DropInAllocatorMode::Native);
        let allocator = match config.dropin {
            Some(mut cfg) => {
                cfg.mode = mode;
                DropInAllocator::with_config(space, config.heap_base, config.heap_size, cfg)
            }
            None => DropInAllocator::new(space, config.heap_base, config.heap_size, mode),
        };
        let scanner = AllocScanner::with_overrides(config.overrides.clone());
        Ok(Self {
            config,
            allocator,
            scanner,
            hooks: new_fast_map(),
            stack: StackRedzoneTracker::new(space),
            preload_image: None,
            dispatch_count: 0,
            next_mte_tag: 1,
        })
    }

    /// Return the configured runtime guest page size (`4096..=65536`).
    #[must_use]
    pub const fn page_size(&self) -> u64 {
        self.config.page_size
    }

    /// Borrow the active configuration.
    #[must_use]
    pub const fn config(&self) -> &AllocWireConfig {
        &self.config
    }

    /// Borrow the underlying [`DropInAllocator`].
    #[must_use]
    pub const fn allocator(&self) -> &DropInAllocator {
        &self.allocator
    }

    /// Mutably borrow the underlying [`DropInAllocator`].
    pub fn allocator_mut(&mut self) -> &mut DropInAllocator {
        &mut self.allocator
    }

    /// Borrow the [`StackRedzoneTracker`].
    #[must_use]
    pub const fn stack_redzones(&self) -> &StackRedzoneTracker {
        &self.stack
    }

    /// Mutably borrow the [`StackRedzoneTracker`].
    pub fn stack_redzones_mut(&mut self) -> &mut StackRedzoneTracker {
        &mut self.stack
    }

    /// Return cumulative count of guest hook calls dispatched.
    #[must_use]
    pub const fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    /// Validate and register a confined `ET_DYN` preload library image (denied when `secure`).
    pub fn attach_preload_image(&mut self, path: &str, bytes: Vec<u8>) -> Result<(), String> {
        if self.config.secure {
            return Err("preload image rejected in secure mode (AT_SECURE)".into());
        }
        validate_confined_preload_path(path)?;
        validate_preload_et_dyn(&bytes)?;
        self.preload_image = Some(bytes);
        Ok(())
    }

    /// Return the attached preload image byte slice, if any.
    #[must_use]
    pub fn preload_image(&self) -> Option<&[u8]> {
        self.preload_image.as_deref()
    }

    /// Register an explicit hook target at guest address `addr`.
    pub fn register_hook(&mut self, addr: u64, target: HookTarget) {
        let _prev = self.hooks.insert(addr, target);
    }

    /// Scan `symbols` via [`AllocScanner`] (plus optional fast `mem*`/`str*` hooks) and install
    /// all discovered hooks, returning the sorted list of installed hook addresses.
    pub fn install_from_symbols<'a, I>(&mut self, symbols: I) -> Vec<u64>
    where
        I: IntoIterator<Item = (&'a str, Address)>,
    {
        if self.config.policy.dropin_mode().is_none() {
            return Vec::new();
        }
        let collected: Vec<(&'a str, Address)> = symbols.into_iter().collect();
        let detected = self
            .scanner
            .scan(self.config.space, collected.iter().copied());
        for d in detected {
            if d.addr.space == self.config.space {
                self.hooks.insert(d.addr.offset, HookTarget::Alloc(d.kind));
            }
        }
        if self.config.hook_fast_mem_ops {
            for (name, addr) in collected {
                if addr.space == self.config.space
                    && !self.hooks.contains_key(&addr.offset)
                    && let Some(op) = FastMemOp::classify(name)
                {
                    self.hooks.insert(addr.offset, HookTarget::FastMem(op));
                }
            }
        }
        self.hook_addresses()
    }

    /// Run Tier-2 stripped `--deep-alloc-detect` heuristics when enabled, installing any newly
    /// discovered hooks that do not collide with existing symbol/override hooks.
    pub fn install_deep_hints(&mut self, hints: &[StrippedFnHint]) -> Vec<DetectedAlloc> {
        if !self.config.deep_alloc_detect || self.config.policy.dropin_mode().is_none() {
            return Vec::new();
        }
        let detected = deep_detect_allocators(self.config.space, hints);
        for d in &detected {
            self.hooks
                .entry(d.addr.offset)
                .or_insert(HookTarget::Alloc(d.kind));
        }
        detected
    }

    /// Return all installed hook addresses in ascending deterministic order.
    #[must_use]
    pub fn hook_addresses(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self.hooks.keys().copied().collect();
        out.sort_unstable();
        out
    }

    /// Classify a memory fault at `addr` against the drop-in heap and stack redzones.
    #[must_use]
    pub fn classify_fault(&self, addr: Address) -> Option<(SanitizerKind, String)> {
        self.allocator
            .classify_fault(addr)
            .or_else(|| self.stack.classify_fault(addr))
    }

    /// Dispatch a hook if `pc` matches a registered allocator or fast `mem*`/`str*` entrypoint.
    ///
    /// Returns `Ok(true)` if the call was handled and returned to the caller via
    /// [`return_from_hook`], `Ok(false)` if `pc` is not hooked.
    pub fn try_dispatch(
        &mut self,
        pc: Address,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Result<bool, EmuExit> {
        if pc.space != self.config.space {
            return Ok(false);
        }
        let Some(&target) = self.hooks.get(&pc.offset) else {
            return Ok(false);
        };
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        let ret = match target {
            HookTarget::Alloc(kind) => self.dispatch_alloc(kind, pc, cpu, mmu, isa)?,
            HookTarget::FastMem(op) => self.dispatch_fast_mem(op, cpu, mmu, isa)?,
        };
        let _next = return_from_hook(cpu, mmu, isa, ret)?;
        cpu.icount = cpu.icount.saturating_add(1);
        cpu.sync_pc_to_reg();
        Ok(true)
    }

    fn alloc_mte_tag(&mut self, mmu: &mut SoftMmu, ptr: u64, size: u64) -> u64 {
        if !mmu.mte_enabled() || ptr == 0 || size == 0 {
            return ptr;
        }
        let tag = self.next_mte_tag;
        self.next_mte_tag = if tag >= 15 { 1 } else { tag + 1 };
        let addr = Address::new(self.config.space, ptr);
        crate::sanitizer::MteLite::set_granule_tag(mmu, addr, size, tag);
        crate::sanitizer::MteLite::tag_pointer(ptr, tag)
    }

    fn free_mte_tag(&self, mmu: &mut SoftMmu, raw_ptr: u64) -> u64 {
        if !mmu.mte_enabled() || raw_ptr == 0 {
            return raw_ptr;
        }
        let untagged = crate::sanitizer::MteLite::strip_tag(raw_ptr);
        if let Some(sz) = self.allocator.allocation_size(untagged) {
            crate::sanitizer::MteLite::set_granule_tag(
                mmu,
                Address::new(self.config.space, untagged),
                sz,
                0,
            );
        }
        untagged
    }

    fn dispatch_realloc(
        &mut self,
        mmu: &mut SoftMmu,
        raw_ptr: u64,
        new_size: u64,
        pc: Address,
    ) -> Result<u64, EmuExit> {
        let mte = mmu.mte_enabled();
        let untagged = if mte && raw_ptr != 0 {
            crate::sanitizer::MteLite::strip_tag(raw_ptr)
        } else {
            raw_ptr
        };
        let old_size = if mte && untagged != 0 {
            self.allocator.allocation_size(untagged)
        } else {
            None
        };
        let new_ptr = self.allocator.realloc(mmu, untagged, new_size, pc)?;
        // Untag the previous granule range only once `realloc` succeeded (either moved/resized to
        // a non-null block or freed `untagged` via `new_size == 0`). When `new_ptr == 0` with
        // `new_size > 0`, the original block remains live and keeps its MTE tag.
        if mte
            && (new_ptr != 0 || new_size == 0)
            && let Some(sz) = old_size
        {
            crate::sanitizer::MteLite::set_granule_tag(
                mmu,
                Address::new(self.config.space, untagged),
                sz,
                0,
            );
        }
        Ok(self.alloc_mte_tag(mmu, new_ptr, new_size))
    }

    fn dispatch_alloc(
        &mut self,
        kind: AllocKind,
        pc: Address,
        cpu: &CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Result<Option<u64>, EmuExit> {
        match kind {
            AllocKind::Malloc | AllocKind::New | AllocKind::Kmalloc | AllocKind::Vmalloc => {
                let sz = read_call_arg(cpu, mmu, isa, 0)?;
                let p = self.allocator.malloc(mmu, sz)?;
                Ok(Some(self.alloc_mte_tag(mmu, p, sz)))
            }
            AllocKind::Zalloc => {
                let sz = read_call_arg(cpu, mmu, isa, 0)?;
                let p = self.allocator.calloc(mmu, 1, sz)?;
                Ok(Some(self.alloc_mte_tag(mmu, p, sz)))
            }
            AllocKind::Calloc => {
                let n = read_call_arg(cpu, mmu, isa, 0)?;
                let sz = read_call_arg(cpu, mmu, isa, 1)?;
                let p = self.allocator.calloc(mmu, n, sz)?;
                Ok(Some(self.alloc_mte_tag(mmu, p, n.saturating_mul(sz))))
            }
            AllocKind::Realloc => {
                let raw_ptr = read_call_arg(cpu, mmu, isa, 0)?;
                let sz = read_call_arg(cpu, mmu, isa, 1)?;
                let p = self.dispatch_realloc(mmu, raw_ptr, sz, pc)?;
                Ok(Some(p))
            }
            AllocKind::ReallocArray => {
                let raw_ptr = read_call_arg(cpu, mmu, isa, 0)?;
                let n = read_call_arg(cpu, mmu, isa, 1)?;
                let sz = read_call_arg(cpu, mmu, isa, 2)?;
                let Some(total) = n.checked_mul(sz) else {
                    return Ok(Some(0));
                };
                let p = self.dispatch_realloc(mmu, raw_ptr, total, pc)?;
                Ok(Some(p))
            }
            AllocKind::Free | AllocKind::Delete | AllocKind::Kfree => {
                let raw_ptr = read_call_arg(cpu, mmu, isa, 0)?;
                let ptr = self.free_mte_tag(mmu, raw_ptr);
                self.allocator.free(mmu, ptr, pc)?;
                Ok(None)
            }
            AllocKind::AlignedAlloc => {
                let align = read_call_arg(cpu, mmu, isa, 0)?;
                let sz = read_call_arg(cpu, mmu, isa, 1)?;
                let p = self.allocator.aligned_alloc(mmu, align, sz)?;
                Ok(Some(self.alloc_mte_tag(mmu, p, sz)))
            }
            AllocKind::Valloc => {
                let sz = read_call_arg(cpu, mmu, isa, 0)?;
                let p = self
                    .allocator
                    .aligned_alloc(mmu, self.config.page_size, sz)?;
                Ok(Some(self.alloc_mte_tag(mmu, p, sz)))
            }
            AllocKind::Pvalloc => {
                let sz = read_call_arg(cpu, mmu, isa, 0)?;
                let page = self.config.page_size;
                let rounded = sz.checked_add(page - 1).map(|v| v & !(page - 1));
                let Some(total) = rounded else {
                    return Ok(Some(0));
                };
                let p = self.allocator.aligned_alloc(mmu, page, total)?;
                Ok(Some(self.alloc_mte_tag(mmu, p, total)))
            }
            AllocKind::PosixMemalign => {
                let memptr = read_call_arg(cpu, mmu, isa, 0)?;
                let align = read_call_arg(cpu, mmu, isa, 1)?;
                let sz = read_call_arg(cpu, mmu, isa, 2)?;
                let ptr_bytes = if isa.addr_bits <= 32 { 4 } else { 8 };
                if !align.is_power_of_two() || align < ptr_bytes as u64 {
                    return Ok(Some(22)); // EINVAL
                }
                let raw_p = self.allocator.aligned_alloc(mmu, align, sz)?;
                let tagged = self.alloc_mte_tag(mmu, raw_p, sz);
                if let Err(fault) = mmu.write_int(
                    Address::new(self.config.space, memptr),
                    u128::from(tagged),
                    ptr_bytes,
                    isa.endian,
                ) {
                    let untagged = self.free_mte_tag(mmu, tagged);
                    let _reclaimed = self.allocator.free(mmu, untagged, pc);
                    return Err(fault.into_emu_exit());
                }
                Ok(Some(0))
            }
            AllocKind::Custom => Ok(Some(0)),
        }
    }

    fn dispatch_fast_mem(
        &self,
        op: FastMemOp,
        cpu: &CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Result<Option<u64>, EmuExit> {
        let sp = self.config.space;
        let map_err = MemAccessFault::into_emu_exit;
        let ret = match op {
            FastMemOp::Memcpy => {
                let (d, s, n) = read_args3(cpu, mmu, isa)?;
                Some(guest_memcpy(mmu, sp, d, s, n).map_err(map_err)?)
            }
            FastMemOp::Memmove => {
                let (d, s, n) = read_args3(cpu, mmu, isa)?;
                Some(guest_memmove(mmu, sp, d, s, n).map_err(map_err)?)
            }
            FastMemOp::Memset => {
                let (d, c, n) = read_args3(cpu, mmu, isa)?;
                Some(guest_memset(mmu, sp, d, c as u8, n).map_err(map_err)?)
            }
            FastMemOp::Memcmp => {
                let (a, b, n) = read_args3(cpu, mmu, isa)?;
                Some(i64::from(guest_memcmp(mmu, sp, a, b, n).map_err(map_err)?) as u64)
            }
            FastMemOp::Memchr => {
                let (s, c, n) = read_args3(cpu, mmu, isa)?;
                Some(guest_memchr(mmu, sp, s, c as u8, n).map_err(map_err)?)
            }
            FastMemOp::Bzero => {
                let d = read_call_arg(cpu, mmu, isa, 0)?;
                let n = read_call_arg(cpu, mmu, isa, 1)?;
                guest_bzero(mmu, sp, d, n).map_err(map_err)?;
                None
            }
            FastMemOp::Strlen => {
                let s = read_call_arg(cpu, mmu, isa, 0)?;
                Some(guest_strlen(mmu, sp, s).map_err(map_err)?)
            }
            FastMemOp::Strnlen => {
                let s = read_call_arg(cpu, mmu, isa, 0)?;
                let n = read_call_arg(cpu, mmu, isa, 1)?;
                Some(guest_strnlen(mmu, sp, s, n).map_err(map_err)?)
            }
            FastMemOp::Strcmp => {
                let a = read_call_arg(cpu, mmu, isa, 0)?;
                let b = read_call_arg(cpu, mmu, isa, 1)?;
                Some(i64::from(guest_strcmp(mmu, sp, a, b).map_err(map_err)?) as u64)
            }
            FastMemOp::Strncmp => {
                let (a, b, n) = read_args3(cpu, mmu, isa)?;
                Some(i64::from(guest_strncmp(mmu, sp, a, b, n).map_err(map_err)?) as u64)
            }
            FastMemOp::Strcpy => {
                let d = read_call_arg(cpu, mmu, isa, 0)?;
                let s = read_call_arg(cpu, mmu, isa, 1)?;
                Some(guest_strcpy(mmu, sp, d, s).map_err(map_err)?)
            }
            FastMemOp::Strncpy => {
                let (d, s, n) = read_args3(cpu, mmu, isa)?;
                Some(guest_strncpy(mmu, sp, d, s, n).map_err(map_err)?)
            }
            FastMemOp::Strchr => {
                let s = read_call_arg(cpu, mmu, isa, 0)?;
                let c = read_call_arg(cpu, mmu, isa, 1)?;
                Some(guest_strchr(mmu, sp, s, c as u8).map_err(map_err)?)
            }
        };
        Ok(ret)
    }
}

fn read_args3(
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
) -> Result<(u64, u64, u64), EmuExit> {
    let a = read_call_arg(cpu, mmu, isa, 0)?;
    let b = read_call_arg(cpu, mmu, isa, 1)?;
    let c = read_call_arg(cpu, mmu, isa, 2)?;
    Ok((a, b, c))
}

/// Snapshot of mutable sanitizer/allocator state stored inside [`EmuExtras`].
#[derive(Clone, Debug)]
pub(crate) struct EmuExtrasSnapshot {
    alloc_router: Option<AllocHookRouter>,
    asan_and_taint: Option<std::collections::BTreeMap<u64, Vec<u8>>>,
    user_sanitizers: Option<crate::user_sanitizers::UserSanitizerSuite>,
}

/// Optional lazily boxed runtime extensions attached to [`crate::Emulator`].
#[derive(Debug, Default)]
pub struct EmuExtras {
    /// Drop-in allocator and fast `mem*`/`str*` hook router (`G29`).
    pub alloc_router: Option<AllocHookRouter>,
    /// Combined `ASan + Taint` atomic shadow plane (`G23`).
    pub asan_and_taint: Option<std::sync::Arc<AsanAndTaint>>,
    /// Bounded lock-free violation ring (`G23`).
    pub violation_ring: Option<std::sync::Arc<ViolationRing>>,
    /// VMI pub/sub event bus (`G23`).
    pub vmi: Option<VmiBus>,
    /// User-mode sanitizer suite (`TSan4B`, `UBSan`, `CxxEhBudget`).
    pub user_sanitizers: Option<crate::user_sanitizers::UserSanitizerSuite>,
}

impl EmuExtras {
    pub(crate) fn snapshot(&self) -> EmuExtrasSnapshot {
        EmuExtrasSnapshot {
            alloc_router: self.alloc_router.clone(),
            asan_and_taint: self.asan_and_taint.as_deref().map(AsanAndTaint::snapshot),
            user_sanitizers: self.user_sanitizers.clone(),
        }
    }

    pub(crate) fn restore_from(&mut self, snap: &EmuExtrasSnapshot) {
        self.alloc_router.clone_from(&snap.alloc_router);
        self.user_sanitizers.clone_from(&snap.user_sanitizers);
        match &snap.asan_and_taint {
            Some(pages) => {
                if let Some(plane) = self.asan_and_taint.as_ref() {
                    plane.restore_from(pages);
                } else {
                    let plane = AsanAndTaint::new();
                    plane.restore_from(pages);
                    self.asan_and_taint = Some(std::sync::Arc::new(plane));
                }
            }
            None => self.asan_and_taint = None,
        }
    }
    pub(crate) fn try_dispatch_alloc(
        &mut self,
        pc: Address,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Option<Result<(), EmuExit>> {
        let router = self.alloc_router.as_mut()?;
        match router.try_dispatch(pc, cpu, mmu, isa) {
            Ok(true) => Some(Ok(())),
            Ok(false) => None,
            Err(exit) => Some(Err(exit)),
        }
    }

    pub(crate) fn classify_and_record_fault(
        &self,
        pc: Address,
        addr: Address,
        kind: MemFaultKind,
    ) -> Option<EmuExit> {
        if let Some(router) = self.alloc_router.as_ref()
            && let Some((san_kind, detail)) = router.classify_fault(addr)
        {
            if let Some(ring) = self.violation_ring.as_ref() {
                let _ok = ring.try_push(crate::vmi::ViolationRecord {
                    code: crate::vmi::ViolationCode::from_sanitizer(san_kind),
                    pc: pc.offset,
                    addr: addr.offset,
                    ..crate::vmi::ViolationRecord::default()
                });
            }
            return Some(EmuExit::SanitizerTrap {
                kind: san_kind,
                addr,
                detail,
            });
        }
        if let Some(bus) = self.vmi.as_ref() {
            bus.publish(&crate::vmi::VmiEvent::MemoryFault {
                addr,
                kind: kind.to_string(),
            });
        }
        None
    }
}

impl crate::interp::Emulator {
    /// Attach `router` and register emulator breakpoints on every installed hook address so
    /// both Tier-0 and attached JIT engines intercept hooked allocator / `mem*` / `str*` calls.
    pub fn install_alloc_router(&mut self, router: AllocHookRouter) {
        let space = router.config().space;
        for off in router.hook_addresses() {
            self.add_breakpoint(Address::new(space, off));
        }
        self.extras_mut().alloc_router = Some(router);
    }
}
