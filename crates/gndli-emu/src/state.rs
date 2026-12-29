//! Architectural CPU state, flat register file, FP configuration, exclusive monitor, and undo log.

use std::collections::BTreeMap;

use bitflags::bitflags;
use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, Endianness, Varnode};
use gndli_sleigh::{ContextState, IsaInfo};
use serde::{Deserialize, Serialize};

use crate::error::EmuError;
use crate::mem::{MemUndoChunk, SoftMmu};
use crate::pac::PacState;
use crate::unique_scratch::UniqueScratch;
use crate::value::{MAX_VALUE_BYTES, Value, validate_width};

/// Default flat register-file backing size in bytes (`16 KiB` covers x86-64 AVX-512 `ZMM0..31`).
pub const DEFAULT_REG_FILE_BYTES: usize = 16 * 1024;

/// Default per-instruction `unique` scratch arena size in bytes (`4 KiB`).
pub const DEFAULT_UNIQUE_FILE_BYTES: usize = 4 * 1024;

/// Minimum flat-buffer alignment granularity in bytes (`64`-byte cache line).
const FLAT_BUF_ALIGN_BYTES: usize = 64;

#[inline(always)]
fn copy_small(dst: &mut [u8], src: &[u8]) {
    match dst.len() {
        1 => dst[0] = src[0],
        2 => {
            dst[0] = src[0];
            dst[1] = src[1];
        }
        4 => dst[..4].copy_from_slice(&src[..4]),
        8 => dst[..8].copy_from_slice(&src[..8]),
        _ => dst.copy_from_slice(src),
    }
}

/// Default exclusive-monitor reservation granule in bytes (64-byte cache line).
pub const DEFAULT_EXCLUSIVE_GRANULE: u64 = 64;

/// IEEE-754 rounding direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoundingMode {
    /// Round to nearest, ties to even (IEEE-754 default).
    #[default]
    NearestTiesToEven,
    /// Round toward `+infinity` (ceiling).
    TowardPositive,
    /// Round toward `-infinity` (floor).
    TowardNegative,
    /// Round toward zero (truncate).
    TowardZero,
    /// Round to nearest, ties away from zero.
    NearestTiesToAway,
}

bitflags! {
    /// Sticky IEEE-754 floating-point exception status flags.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct FpFlags: u8 {
        /// Invalid operation (e.g. `0/0`, `sqrt(-1)`, sNaN).
        const INVALID_OP = 1 << 0;
        /// Division by zero.
        const DIV_BY_ZERO = 1 << 1;
        /// Result overflowed finite range.
        const OVERFLOW = 1 << 2;
        /// Result underflowed normal range.
        const UNDERFLOW = 1 << 3;
        /// Result was rounded / inexact.
        const INEXACT = 1 << 4;
        /// Denormal/subnormal input encountered.
        const DENORMAL = 1 << 5;
    }
}

/// Per-vCPU floating-point execution configuration and sticky exception flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FpConfig {
    /// Active rounding mode for arithmetic and conversions.
    pub rounding_mode: RoundingMode,
    /// Flush subnormal outputs to signed zero (`FTZ`).
    pub ftz: bool,
    /// Treat subnormal inputs as signed zero (`DAZ`).
    pub daz: bool,
    /// Canonicalize NaN outputs to the quiet default NaN (`DN`).
    pub default_nan: bool,
    /// When `true`, execute via `rustc_apfloat` (`Architectural`); when `false`, allow
    /// fast native `f32`/`f64` host operations (`Behavioral`).
    pub strict_softfloat: bool,
    /// Sticky exception flags accumulated across floating-point operations.
    pub flags: FpFlags,
}

impl Default for FpConfig {
    fn default() -> Self {
        Self {
            rounding_mode: RoundingMode::NearestTiesToEven,
            ftz: false,
            daz: false,
            default_nan: false,
            strict_softfloat: true,
            flags: FpFlags::empty(),
        }
    }
}

/// Real per-vCPU exclusive load/store monitor for `LDXR`/`STXR`, `LDREX`/`STREX`, and `LR`/`SC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExclusiveMonitor {
    /// Address space of the active reservation.
    pub space: AddressSpaceId,
    /// Base byte address of the active reservation.
    pub addr: u64,
    /// Requested reservation width in bytes.
    pub size: u64,
    /// Reservation granule in bytes (power of two, typically `64`).
    pub granule: u64,
    /// Whether a reservation is currently held.
    pub valid: bool,
    /// Set by `ExclusiveMonitorPass` (AArch64 `STXR`) before the subsequent store executes,
    /// then consumed by `ExclusiveMonitorsStatus` so the store itself does not report failure.
    pub pending_pass: bool,
}

impl Default for ExclusiveMonitor {
    fn default() -> Self {
        Self {
            space: AddressSpaceId(0),
            addr: 0,
            size: 0,
            granule: DEFAULT_EXCLUSIVE_GRANULE,
            valid: false,
            pending_pass: false,
        }
    }
}

impl ExclusiveMonitor {
    /// Establish a new reservation for `(space, addr, size)`.
    pub fn reserve(&mut self, space: AddressSpaceId, addr: u64, size: u64) {
        self.space = space;
        self.addr = addr;
        self.size = size.max(1);
        self.valid = true;
        self.pending_pass = false;
    }

    /// Clear any active reservation and pending pass state.
    pub fn clear(&mut self) {
        self.valid = false;
        self.pending_pass = false;
    }

    /// Return `true` if the active reservation covers the same granule as `(space, addr)`.
    #[must_use]
    pub const fn matches(&self, space: AddressSpaceId, addr: u64) -> bool {
        if !self.valid || self.space.0 != space.0 {
            return false;
        }
        let g = if self.granule.is_power_of_two() && self.granule > 0 {
            self.granule
        } else {
            1
        };
        let mask = !(g - 1);
        (self.addr & mask) == (addr & mask)
    }

    /// Check and atomically consume the reservation (ARM `hasExclusiveAccess` / RV `SC`).
    pub fn check_and_clear(&mut self, space: AddressSpaceId, addr: u64) -> bool {
        let ok = self.matches(space, addr);
        self.valid = false;
        self.pending_pass = false;
        ok
    }

    /// AArch64 `ExclusiveMonitorPass`: check and clear the reservation, saving `pending_pass`
    /// for the paired `ExclusiveMonitorsStatus` userop emitted after the conditional store.
    pub fn check_and_arm_pass(&mut self, space: AddressSpaceId, addr: u64) -> bool {
        let ok = self.matches(space, addr);
        self.valid = false;
        self.pending_pass = ok;
        ok
    }

    /// AArch64 `ExclusiveMonitorsStatus`: consume and return `pending_pass` (`true` = store succeeded).
    pub fn take_pending_pass(&mut self) -> bool {
        let ok = self.pending_pass;
        self.pending_pass = false;
        ok
    }

    /// Invalidate the active reservation if a store to `[addr, addr + len)` in `space`
    /// overlaps the reserved granule.
    pub fn invalidate_if_overlaps(&mut self, space: AddressSpaceId, addr: u64, len: u64) {
        if !self.valid || len == 0 || self.space.0 != space.0 {
            return;
        }
        let g = if self.granule.is_power_of_two() && self.granule > 0 {
            self.granule
        } else {
            1
        };
        let mask = !(g - 1);
        let r_start = self.addr & mask;
        let r_end = self
            .addr
            .saturating_add(self.size.saturating_sub(1))
            .saturating_add(g)
            & mask;
        let w_end = addr.saturating_add(len);
        if addr < r_end && r_start < w_end {
            self.valid = false;
        }
    }
}

/// Segment base and thread-pointer shadow state (x86 `FS`/`GS`, AArch64/ARM `TPIDR*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SegBases {
    /// x86-64 `FS` segment base (Linux TLS).
    pub fs_base: u64,
    /// x86-64 `GS` segment base.
    pub gs_base: u64,
    /// x86-64 `IA32_KERNEL_GS_BASE` (for `SWAPGS`).
    pub kernel_gs_base: u64,
    /// x86 `CS` segment base.
    pub cs_base: u64,
    /// x86 `DS` segment base.
    pub ds_base: u64,
    /// x86 `ES` segment base.
    pub es_base: u64,
    /// x86 `SS` segment base.
    pub ss_base: u64,
    /// AArch64 EL0 read/write thread ID register (`TPIDR_EL0`).
    pub tpidr_el0: u64,
    /// ARM user read-only thread ID register (`TPIDRURO`).
    pub tpidruro: u64,
    /// ARM user read/write thread ID register (`TPIDRURW`).
    pub tpidrurw: u64,
}

/// Flat byte-addressed register file paired with per-instruction `unique` scratch storage.
///
/// Architectural registers (`regs`), the contiguous packed JIT scratch slice (`unique`), and the
/// sparse Tier-0 `unique` scratch store all hold raw bytes in **guest endianness**.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegFile {
    regs: Vec<u8>,
    unique: Vec<u8>,
    #[serde(skip)]
    unique_scratch: UniqueScratch,
    extra: BTreeMap<AddressSpaceId, Vec<u8>>,
    register_space: AddressSpaceId,
    unique_space: AddressSpaceId,
    unique_base: u64,
    unique_high_water: usize,
}

impl Clone for RegFile {
    fn clone(&self) -> Self {
        Self {
            regs: self.regs.clone(),
            unique: self.unique.clone(),
            unique_scratch: self.unique_scratch.clone(),
            extra: self.extra.clone(),
            register_space: self.register_space,
            unique_space: self.unique_space,
            unique_base: self.unique_base,
            unique_high_water: self.unique_high_water,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.regs.clone_from(&source.regs);
        self.unique.clone_from(&source.unique);
        self.unique_scratch.clone_from(&source.unique_scratch);
        self.extra.clone_from(&source.extra);
        self.register_space = source.register_space;
        self.unique_space = source.unique_space;
        self.unique_base = source.unique_base;
        self.unique_high_water = source.unique_high_water;
    }
}

impl RegFile {
    /// Allocate a register file sized for `isa`.
    #[must_use]
    pub fn for_isa(isa: &IsaInfo) -> Self {
        let max_reg_end = isa
            .registers
            .all()
            .iter()
            .map(gndli_sleigh::RegisterDef::end_offset)
            .max()
            .unwrap_or(0) as usize;
        let reg_len = max_reg_end.max(DEFAULT_REG_FILE_BYTES).next_multiple_of(64);
        Self {
            regs: vec![0u8; reg_len],
            unique: vec![0u8; DEFAULT_UNIQUE_FILE_BYTES],
            unique_scratch: UniqueScratch::default(),
            extra: BTreeMap::new(),
            register_space: isa.register_space,
            unique_space: isa.unique_space,
            unique_base: isa.unique_base,
            unique_high_water: 0,
        }
    }

    /// Borrow the raw architectural register byte slice.
    #[must_use]
    pub fn regs_slice(&self) -> &[u8] {
        &self.regs
    }

    /// Borrow the raw architectural register byte slice mutably.
    pub fn regs_slice_mut(&mut self) -> &mut [u8] {
        &mut self.regs
    }

    /// Borrow the contiguous packed `unique` scratch arena slice reserved for JIT execution.
    #[must_use]
    pub fn unique_slice(&self) -> &[u8] {
        &self.unique
    }

    /// Ensure `regs` has at least `min_regs` bytes and the packed JIT `unique` buffer has at least
    /// `min_unique` bytes, returning disjoint mutable slices (for safe JIT borrowing with zero
    /// aliasing UB).
    ///
    /// This slice is isolated from Tier-0 `read_raw`/`write_raw` `unique` storage and is cleared
    /// up to `min_unique` on [`Self::clear_unique`].
    pub fn split_mut(&mut self, min_regs: usize, min_unique: usize) -> (&mut [u8], &mut [u8]) {
        if self.regs.len() < min_regs {
            self.regs
                .resize(min_regs.next_multiple_of(FLAT_BUF_ALIGN_BYTES), 0);
        }
        if self.unique.len() < min_unique {
            self.unique
                .resize(min_unique.next_multiple_of(FLAT_BUF_ALIGN_BYTES), 0);
        }
        if min_unique > self.unique_high_water {
            self.unique_high_water = min_unique;
        }
        (&mut self.regs[..], &mut self.unique[..])
    }

    /// Clear all bytes written to Tier-0 and JIT `unique` scratch storage since the previous reset.
    pub fn clear_unique(&mut self) {
        self.unique_scratch.clear();
        let hi = self.unique_high_water.min(self.unique.len());
        if hi > 0 {
            self.unique[..hi].fill(0);
            self.unique_high_water = 0;
        }
    }

    /// Return the ISA's `unique` base offset above statically allocated SLEIGH temporaries.
    #[must_use]
    pub const fn unique_base(&self) -> u64 {
        self.unique_base
    }

    /// Read a `1..=8`-byte little-endian scalar directly from `(space, offset)` without
    /// constructing a 65-byte [`Value`].
    #[inline]
    pub(crate) fn read_u64_le(&self, space: AddressSpaceId, offset: u64, size: usize) -> u64 {
        if space == self.register_space
            && let Ok(start) = usize::try_from(offset)
            && let Some(slice) = self.regs.get(start..start.saturating_add(size))
        {
            match size {
                1 => return u64::from(slice[0]),
                2 => return u64::from(u16::from_le_bytes([slice[0], slice[1]])),
                4 => {
                    return u64::from(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]));
                }
                8 => {
                    return u64::from_le_bytes([
                        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6],
                        slice[7],
                    ]);
                }
                _ => {}
            }
        }
        let mut buf = [0u8; 8];
        let n = size.min(8);
        self.read_raw(space, offset, &mut buf[..n]);
        u64::from_le_bytes(buf)
    }

    /// Write a `1..=8`-byte little-endian scalar directly into `(space, offset)` without
    /// constructing a 65-byte [`Value`].
    #[inline]
    pub(crate) fn write_u64_le(
        &mut self,
        space: AddressSpaceId,
        offset: u64,
        size: usize,
        val: u64,
    ) {
        let le = val.to_le_bytes();
        let n = size.min(8);
        if space == self.register_space
            && let Ok(start) = usize::try_from(offset)
            && let Some(slice) = self.regs.get_mut(start..start.saturating_add(n))
        {
            copy_small(slice, &le[..n]);
            return;
        }
        self.write_raw(space, offset, &le[..n]);
    }

    /// Read raw guest-endian bytes from `(space, offset)` (returns zeros for unwritten bytes).
    #[inline]
    pub fn read_raw(&self, space: AddressSpaceId, offset: u64, dst: &mut [u8]) {
        let buf = if space == self.register_space {
            self.regs.as_slice()
        } else if space == self.unique_space {
            self.unique_scratch.read_bytes(offset, dst);
            return;
        } else if let Some(v) = self.extra.get(&space) {
            v.as_slice()
        } else {
            dst.fill(0);
            return;
        };
        let Ok(start) = usize::try_from(offset) else {
            dst.fill(0);
            return;
        };
        if start >= buf.len() {
            dst.fill(0);
            return;
        }
        let avail = buf.len() - start;
        let copy_n = avail.min(dst.len());
        copy_small(&mut dst[..copy_n], &buf[start..start + copy_n]);
        if copy_n < dst.len() {
            dst[copy_n..].fill(0);
        }
    }

    /// Write raw guest-endian bytes into `(space, offset)`, growing backing storage if needed.
    #[inline]
    pub fn write_raw(&mut self, space: AddressSpaceId, offset: u64, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        if space == self.register_space {
            let start = offset as usize;
            let end = start.saturating_add(src.len());
            if end > self.regs.len() {
                self.regs
                    .resize(end.next_multiple_of(FLAT_BUF_ALIGN_BYTES), 0);
            }
            copy_small(&mut self.regs[start..end], src);
        } else if space == self.unique_space {
            self.unique_scratch.write_bytes(offset, src);
        } else {
            let vec = self.extra.entry(space).or_default();
            let start = offset as usize;
            let end = start.saturating_add(src.len());
            if end > vec.len() {
                vec.resize(end.next_multiple_of(FLAT_BUF_ALIGN_BYTES), 0);
            }
            copy_small(&mut vec[start..end], src);
        }
    }

    /// Compute a canonical BLAKE3 digest of all architectural register bytes (excluding `unique`).
    #[must_use]
    pub fn arch_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-regfile-v1\0");
        let trimmed = self.regs.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        hasher.update(&(trimmed as u64).to_le_bytes());
        hasher.update(&self.regs[..trimmed]);
        for (&space, buf) in &self.extra {
            let t = buf.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            if t > 0 {
                hasher.update(&space.0.to_le_bytes());
                hasher.update(&(t as u64).to_le_bytes());
                hasher.update(&buf[..t]);
            }
        }
        *hasher.finalize().as_bytes()
    }
}

/// One prior register slice recorded inside [`UndoLog`].
#[derive(Clone, Copy, Debug)]
struct RegUndoEntry {
    space: AddressSpaceId,
    offset: u64,
    len: u8,
    prev: [u8; MAX_VALUE_BYTES],
}

/// Instruction-atomic rollback log capturing architectural mutations within one instruction
/// (or one `REP` string-op iteration).
#[derive(Clone, Debug, Default)]
pub struct UndoLog {
    regs: Vec<RegUndoEntry>,
    mem: Vec<MemUndoChunk>,
    prev_pc: Address,
    prev_context: ContextState,
    prev_fp: FpConfig,
    prev_exclusive: ExclusiveMonitor,
    prev_seg_bases: SegBases,
    prev_smc_len: usize,
    prev_shadow_depth: usize,
}

impl UndoLog {
    /// Reset and begin tracking a new atomic instruction or iteration.
    pub fn begin(&mut self, cpu: &CpuState, mmu: &SoftMmu, shadow_depth: usize) {
        self.regs.clear();
        self.mem.clear();
        self.prev_pc = cpu.pc;
        self.prev_context = cpu.context;
        self.prev_fp = cpu.fp;
        self.prev_exclusive = cpu.exclusive;
        self.prev_seg_bases = cpu.seg_bases;
        self.prev_smc_len = mmu.smc_event_count();
        self.prev_shadow_depth = shadow_depth;
    }

    /// Record prior register bytes before overwriting `(space, offset, len)`.
    pub fn record_reg(
        &mut self,
        reg_file: &RegFile,
        space: AddressSpaceId,
        offset: u64,
        len: usize,
    ) {
        if len == 0 || len > MAX_VALUE_BYTES {
            return;
        }
        let mut prev = [0u8; MAX_VALUE_BYTES];
        reg_file.read_raw(space, offset, &mut prev[..len]);
        self.regs.push(RegUndoEntry {
            space,
            offset,
            len: len as u8,
            prev,
        });
    }

    /// Append captured prior memory chunks before a `Store`.
    pub fn record_mem(&mut self, chunks: Vec<MemUndoChunk>) {
        self.mem.extend(chunks);
    }

    /// Roll back all recorded register, memory, FP, exclusive monitor, segment, and PC changes.
    pub fn rollback(&mut self, cpu: &mut CpuState, mmu: &mut SoftMmu) -> usize {
        for entry in self.regs.iter().rev() {
            let n = usize::from(entry.len);
            cpu.reg_file
                .write_raw(entry.space, entry.offset, &entry.prev[..n]);
        }
        mmu.restore_undo(&self.mem);
        mmu.truncate_smc_events(self.prev_smc_len);
        cpu.pc = self.prev_pc;
        cpu.context = self.prev_context;
        cpu.fp = self.prev_fp;
        cpu.exclusive = self.prev_exclusive;
        cpu.seg_bases = self.prev_seg_bases;
        cpu.reg_file.clear_unique();
        self.regs.clear();
        self.mem.clear();
        self.prev_shadow_depth
    }

    /// Discard recorded entries after an instruction or iteration succeeds.
    pub fn commit(&mut self) {
        self.regs.clear();
        self.mem.clear();
    }
}

/// Number of RISC-V vector registers (`v0..v31`).
pub const RVV_NUM_REGS: usize = 32;

/// Architectural RISC-V vector register width in bytes (`VLEN = 128`, `VLENB = 16`).
pub const RVV_VLENB: usize = 16;

/// Compact, snapshot- and TTD-serializable RISC-V Vector (`RVV 1.0`, `VLEN = 128`) state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RvvState {
    /// Vector register file (`v0..v31`, 16 bytes each, little-endian).
    pub v: [[u8; RVV_VLENB]; RVV_NUM_REGS],
    /// Active vector length CSR (`vl`, `0xc20`).
    pub vl: u64,
    /// Vector type CSR (`vtype`, `0xc21`; `vill` in bit 63).
    pub vtype: u64,
    /// Vector start element index CSR (`vstart`, `0x008`).
    pub vstart: u64,
    /// Vector fixed-point saturation flag (`vxsat`, `0x009`).
    pub vxsat: u8,
    /// Vector fixed-point rounding mode (`vxrm`, `0x00a`).
    pub vxrm: u8,
}

/// Complete architectural state of a single emulated guest vCPU.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuState {
    /// Current guest program counter.
    pub pc: Address,
    /// Current SLEIGH decode context state (e.g. `longMode`, `TMode`, `ItCond`).
    pub context: ContextState,
    /// Total retired guest instructions (and `REP` iterations).
    pub icount: u64,
    /// Flat register and `unique` scratch storage.
    pub reg_file: RegFile,
    /// Floating-point rounding mode, FTZ/DAZ/DN, strict mode, and sticky flags.
    pub fp: FpConfig,
    /// Local exclusive load/store reservation monitor.
    pub exclusive: ExclusiveMonitor,
    /// Segment base registers and TLS thread pointers.
    pub seg_bases: SegBases,
    /// AArch64 `FEAT_PAC` pointer-authentication keys and geometry configuration.
    #[serde(default)]
    pub pac: PacState,
    /// RISC-V Vector (`RVV 1.0`, `VLEN = 128`) register file and vector CSRs.
    #[serde(default)]
    pub rvv: RvvState,
    /// Whether this vCPU is currently halted.
    pub halted: bool,
    /// Default guest byte order.
    pub endian: Endianness,
    /// Cached architectural space IDs for fast varnode dispatch.
    const_space: AddressSpaceId,
    register_space: AddressSpaceId,
    unique_space: AddressSpaceId,
    pc_varnode: Option<Varnode>,
}

impl Clone for CpuState {
    fn clone(&self) -> Self {
        Self {
            pc: self.pc,
            context: self.context,
            icount: self.icount,
            reg_file: self.reg_file.clone(),
            fp: self.fp,
            exclusive: self.exclusive,
            seg_bases: self.seg_bases,
            pac: self.pac,
            rvv: self.rvv,
            halted: self.halted,
            endian: self.endian,
            const_space: self.const_space,
            register_space: self.register_space,
            unique_space: self.unique_space,
            pc_varnode: self.pc_varnode,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.pc = source.pc;
        self.context = source.context;
        self.icount = source.icount;
        self.reg_file.clone_from(&source.reg_file);
        self.fp = source.fp;
        self.exclusive = source.exclusive;
        self.seg_bases = source.seg_bases;
        self.pac = source.pac;
        self.rvv = source.rvv;
        self.halted = source.halted;
        self.endian = source.endian;
        self.const_space = source.const_space;
        self.register_space = source.register_space;
        self.unique_space = source.unique_space;
        self.pc_varnode = source.pc_varnode;
    }
}

impl CpuState {
    /// Initialize a zeroed [`CpuState`] for `isa`.
    #[must_use]
    pub fn new(isa: &IsaInfo) -> Self {
        Self {
            pc: Address::new(isa.default_space, 0),
            context: isa.default_context,
            icount: 0,
            reg_file: RegFile::for_isa(isa),
            fp: FpConfig::default(),
            exclusive: ExclusiveMonitor::default(),
            seg_bases: SegBases::default(),
            pac: PacState::default(),
            rvv: RvvState::default(),
            halted: false,
            endian: isa.endian,
            const_space: isa.const_space,
            register_space: isa.register_space,
            unique_space: isa.unique_space,
            pc_varnode: isa.pc_varnode(),
        }
    }

    /// Return the cached architectural PC register varnode (if declared by the ISA).
    #[inline]
    #[must_use]
    pub(crate) const fn pc_varnode(&self) -> Option<Varnode> {
        self.pc_varnode
    }

    /// Fast little-endian `1..=8`-byte scalar varnode read (returns `None` on big-endian or wide).
    #[inline]
    pub(crate) fn read_varnode_u64_le(&self, vn: Varnode) -> Option<u64> {
        if self.endian != Endianness::Little || vn.size == 0 || vn.size > 8 {
            return None;
        }
        if vn.space == self.const_space {
            let mask = if vn.size == 8 {
                u64::MAX
            } else {
                (1u64 << (vn.size * 8)) - 1
            };
            return Some(vn.offset & mask);
        }
        Some(
            self.reg_file
                .read_u64_le(vn.space, vn.offset, vn.size as usize),
        )
    }

    /// Fast little-endian `1..=8`-byte scalar varnode write (returns `false` on big-endian/wide).
    #[inline]
    pub(crate) fn write_varnode_u64_le(&mut self, vn: Varnode, val: u64) -> bool {
        if self.endian != Endianness::Little || vn.size == 0 || vn.size > 8 {
            return false;
        }
        if vn.space != self.const_space {
            self.reg_file
                .write_u64_le(vn.space, vn.offset, vn.size as usize, val);
        }
        true
    }

    /// Synchronize `self.pc.offset` into the ISA's architectural PC register (if declared).
    #[inline]
    pub fn sync_pc_to_reg(&mut self) {
        let Some(vn) = self.pc_varnode else {
            return;
        };
        if self.endian == Endianness::Little && vn.size >= 1 && vn.size <= 8 {
            let le = self.pc.offset.to_le_bytes();
            self.reg_file
                .write_raw(vn.space, vn.offset, &le[..vn.size as usize]);
            return;
        }
        if let Ok(len) = validate_width(vn.size as usize) {
            let val = Value::from_u64(self.pc.offset, len);
            let mut raw = [0u8; MAX_VALUE_BYTES];
            let n = usize::from(len);
            val.write_guest_bytes(&mut raw[..n], self.endian);
            self.reg_file.write_raw(vn.space, vn.offset, &raw[..n]);
        }
    }

    /// Read a named register as an unsigned `u128` (zero-extended if narrower than 16 bytes).
    pub fn get_reg(&self, isa: &IsaInfo, name: &str) -> Result<u128, EmuError> {
        let val = self.get_reg_value(isa, name)?;
        Ok(val.as_u128())
    }

    /// Write a named register from an unsigned `u128` (truncating to register width).
    pub fn set_reg(&mut self, isa: &IsaInfo, name: &str, val: u128) -> Result<(), EmuError> {
        let vn = isa
            .registers
            .varnode_by_name(name)
            .ok_or_else(|| EmuError::UnknownRegister(name.to_string()))?;
        let len = validate_width(vn.size as usize)?;
        self.write_varnode(vn, &Value::from_u128(val, len))
    }

    /// Read a named register as a full-width [`Value`].
    pub fn get_reg_value(&self, isa: &IsaInfo, name: &str) -> Result<Value, EmuError> {
        let vn = isa
            .registers
            .varnode_by_name(name)
            .ok_or_else(|| EmuError::UnknownRegister(name.to_string()))?;
        self.read_varnode(vn)
    }

    /// Write a named register from a [`Value`].
    pub fn set_reg_value(
        &mut self,
        isa: &IsaInfo,
        name: &str,
        val: &Value,
    ) -> Result<(), EmuError> {
        let vn = isa
            .registers
            .varnode_by_name(name)
            .ok_or_else(|| EmuError::UnknownRegister(name.to_string()))?;
        self.write_varnode(vn, val)
    }

    /// Read a register, `unique`, or `Constant` varnode into a [`Value`].
    #[inline]
    pub fn read_varnode(&self, vn: Varnode) -> Result<Value, EmuError> {
        let len = validate_width(vn.size as usize)?;
        if vn.space == self.const_space {
            return Ok(Value::from_u64(vn.offset, len));
        }
        let mut out = Value::zero(len);
        self.reg_file
            .read_raw(vn.space, vn.offset, out.as_le_bytes_mut());
        if self.endian == Endianness::Big {
            out.as_le_bytes_mut().reverse();
        }
        Ok(out)
    }

    /// Write a [`Value`] into a register or `unique` varnode (ignoring `Constant` writes).
    #[inline]
    pub fn write_varnode(&mut self, vn: Varnode, val: &Value) -> Result<(), EmuError> {
        let len = validate_width(vn.size as usize)?;
        if vn.space == self.const_space {
            return Ok(());
        }
        let n = usize::from(len);
        if self.endian == Endianness::Little && val.len() == n {
            self.reg_file
                .write_raw(vn.space, vn.offset, val.as_le_bytes());
            return Ok(());
        }
        let adjusted = if val.len() == n { *val } else { val.zext(len) };
        let mut raw = [0u8; MAX_VALUE_BYTES];
        adjusted.write_guest_bytes(&mut raw[..n], self.endian);
        self.reg_file.write_raw(vn.space, vn.offset, &raw[..n]);
        Ok(())
    }

    /// Write a register or `unique` varnode, logging prior bytes to `undo` for non-`unique`
    /// architectural spaces.
    #[inline]
    pub fn write_varnode_logged(
        &mut self,
        vn: Varnode,
        val: &Value,
        undo: &mut UndoLog,
    ) -> Result<(), EmuError> {
        let len = validate_width(vn.size as usize)?;
        if vn.space == self.const_space {
            return Ok(());
        }
        let n = usize::from(len);
        if vn.space != self.unique_space {
            undo.record_reg(&self.reg_file, vn.space, vn.offset, n);
        }
        if self.endian == Endianness::Little && val.len() == n {
            self.reg_file
                .write_raw(vn.space, vn.offset, val.as_le_bytes());
            return Ok(());
        }
        let adjusted = if val.len() == n { *val } else { val.zext(len) };
        let mut raw = [0u8; MAX_VALUE_BYTES];
        adjusted.write_guest_bytes(&mut raw[..n], self.endian);
        self.reg_file.write_raw(vn.space, vn.offset, &raw[..n]);
        Ok(())
    }

    /// Classify whether `space` is `Constant`, `Register`, `Unique`, or memory/other.
    #[must_use]
    pub fn space_kind(&self, isa: &IsaInfo, space: AddressSpaceId) -> AddressSpaceKind {
        if space == self.const_space {
            AddressSpaceKind::Constant
        } else if space == self.register_space {
            AddressSpaceKind::Register
        } else if space == self.unique_space {
            AddressSpaceKind::Unique
        } else {
            isa.space(space).map_or(AddressSpaceKind::Other, |s| s.kind)
        }
    }

    /// Snapshot the compact `#[repr(C)]` ABI state header for JIT/FFI inspection.
    #[must_use]
    pub fn abi_state(&self) -> VcpuAbiState {
        VcpuAbiState {
            pc: self.pc.offset,
            space_id: u32::from(self.pc.space.0),
            halted: u32::from(self.halted),
            icount: self.icount,
            context_words: self.context.words,
            fs_base: self.seg_bases.fs_base,
            gs_base: self.seg_bases.gs_base,
            regs_len: self.reg_file.regs_slice().len() as u64,
            unique_len: self.reg_file.unique_slice().len() as u64,
        }
    }

    /// Compute a canonical 256-bit BLAKE3 digest of architectural CPU state (excluding `unique`).
    #[must_use]
    pub fn arch_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-cpu-v1\0");
        hasher.update(&self.pc.space.0.to_le_bytes());
        hasher.update(&self.pc.offset.to_le_bytes());
        hasher.update(&self.context.to_bytes());
        hasher.update(&self.icount.to_le_bytes());
        hasher.update(&self.reg_file.arch_digest());
        hasher.update(&[
            self.fp.rounding_mode as u8,
            u8::from(self.fp.ftz),
            u8::from(self.fp.daz),
            u8::from(self.fp.default_nan),
            u8::from(self.fp.strict_softfloat),
            self.fp.flags.bits(),
            u8::from(self.halted),
        ]);
        hasher.update(&self.seg_bases.fs_base.to_le_bytes());
        hasher.update(&self.seg_bases.gs_base.to_le_bytes());
        hasher.update(&self.seg_bases.tpidr_el0.to_le_bytes());
        hasher.update(&self.seg_bases.tpidruro.to_le_bytes());
        hasher.update(&self.seg_bases.tpidrurw.to_le_bytes());
        if self.rvv != RvvState::default() {
            hasher.update(b"rvv1\0");
            for reg in &self.rvv.v {
                hasher.update(reg);
            }
            hasher.update(&self.rvv.vl.to_le_bytes());
            hasher.update(&self.rvv.vtype.to_le_bytes());
            hasher.update(&self.rvv.vstart.to_le_bytes());
            hasher.update(&[self.rvv.vxsat, self.rvv.vxrm]);
        }
        *hasher.finalize().as_bytes()
    }
}

/// Compact `#[repr(C)]` vCPU state summary suitable for `gndli-jit` and FFI inspection.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcpuAbiState {
    /// Current guest program counter offset.
    pub pc: u64,
    /// Current guest program counter address-space ID.
    pub space_id: u32,
    /// Non-zero when the vCPU is halted.
    pub halted: u32,
    /// Total retired guest instructions.
    pub icount: u64,
    /// Active SLEIGH decoder context words.
    pub context_words: [u32; 4],
    /// x86-64 `FS` segment base.
    pub fs_base: u64,
    /// x86-64 `GS` segment base.
    pub gs_base: u64,
    /// Backing register-file byte length.
    pub regs_len: u64,
    /// Backing `unique` scratch-arena byte length.
    pub unique_len: u64,
}
