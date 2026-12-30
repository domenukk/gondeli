// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reusable Tier-1 compilation scratch pools and lightweight intra-block `x86_64` register/unique
//! value cache (kept in its own module so `tier1_x86.rs` and `engine.rs` stay `< 1,200` LOC).

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use std::sync::Arc;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use cit::{PatchableHookSite, TrapSiteRecord};
use gndli_core::{Address, AddressSpaceId, FastMap};
use gndli_emu::Emulator;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use gndli_sleigh::DecodedInst;
use gndli_sleigh::{ContextState, IsaInfo};

use crate::direct_ram::A64ExclEarlyExit;

/// Metadata produced by compiling directly into [`Tier1Scratch`] (zero `Vec<u8>` code copy).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) struct Tier1CompiledMeta {
    pub(crate) insn_count: u16,
    pub(crate) opt_op_count: usize,
    pub(crate) min_regs_bytes: usize,
    pub(crate) min_unique_bytes: usize,
    pub(crate) hook_site: PatchableHookSite,
}

#[cfg(target_arch = "aarch64")]
use crate::a64_asm::{A64Asm, Label as A64Label};
#[cfg(target_arch = "x86_64")]
use crate::pcode_opt::{OptDest, OptOperand, width_mask};
#[cfg(target_arch = "aarch64")]
use crate::tier1_a64::{ChainExitPatch, ColdBailoutExit, ColdDirectExit};
#[cfg(target_arch = "x86_64")]
use crate::tier1_x86::PendingChainExit;
#[cfg(target_arch = "x86_64")]
use crate::x86_asm::{Label as X64Label, Reg, X64Asm};

/// Reusable scratch buffers owned by [`crate::JitEngine`] to eliminate per-block heap
/// allocations across cold Tier-1 compilations.
#[derive(Default)]
pub(crate) struct Tier1Scratch {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) insts: Vec<Arc<DecodedInst>>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) resolved_pages: Vec<(u64, u64)>,
    pub(crate) a64_excl_exits: FastMap<(u8, u64), A64ExclEarlyExit>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) a64_excl_tmp: Vec<A64ExclEarlyExit>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) asm: X64Asm,
    #[cfg(target_arch = "x86_64")]
    pub(crate) op_labels: Vec<X64Label>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) op_is_target: Vec<bool>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) cold_direct: Vec<(X64Label, u64, u32, u32)>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) cold_bailouts: Vec<(X64Label, u64, u32, u32)>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) pending_exits: Vec<PendingChainExit>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) asm: A64Asm,
    #[cfg(target_arch = "aarch64")]
    pub(crate) op_labels: Vec<A64Label>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) cold_direct: Vec<ColdDirectExit>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) cold_bailouts: Vec<ColdBailoutExit>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) pending_exits: Vec<ChainExitPatch>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) trap_sites: Vec<TrapSiteRecord>,
}

impl Tier1Scratch {
    /// Records every early-exit `CBranch` inside paired AArch64 exclusive sequences in
    /// `self.insts[..limit]` so `try_arm_a64_excl_early_exit` can restore the architectural
    /// `ExclusiveMonitor` reservation when a taken early exit bails out to Tier-0.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn record_a64_excl_exits(&mut self, mmu_mode: u8, limit: usize, isa: &IsaInfo) {
        if isa.arch != gndli_core::ArchId::Aarch64 {
            return;
        }
        let end = limit.min(self.insts.len());
        crate::direct_ram::collect_paired_a64_early_exits_decoded(
            &self.insts[..end],
            isa,
            &mut self.a64_excl_tmp,
        );
        for &site in &self.a64_excl_tmp {
            self.a64_excl_exits
                .insert((mmu_mode, site.cbranch_pc), site);
        }
    }

    /// Arms `emu.cpu_mut().exclusive` bit-exact with Tier-0 when a `JitExitReason::BailoutToInterp`
    /// fired on a taken early-exit `CBranch` inside a paired AArch64 LL/SC block.
    pub(crate) fn try_arm_a64_excl_early_exit(
        &self,
        emu: &mut Emulator,
        isa: &IsaInfo,
        mmu_mode: u8,
        default_space: AddressSpaceId,
        next_pc: u64,
        ctx: ContextState,
    ) -> bool {
        if isa.arch != gndli_core::ArchId::Aarch64 {
            return false;
        }
        let Some(&site) = self.a64_excl_exits.get(&(mmu_mode, next_pc)) else {
            return false;
        };
        let Ok(br_dec) = emu.decode_at_shared(Address::new(default_space, next_pc), ctx) else {
            return false;
        };
        if !crate::direct_ram::is_pure_a64_early_exit_cbranch(&br_dec, isa) {
            return false;
        }
        let Ok(ld_dec) = emu.decode_at_shared(Address::new(default_space, site.ld_pc), ctx) else {
            return false;
        };
        let Some((rn_off, addr_delta, excl_size)) =
            crate::direct_ram::a64_excl_load_info(&ld_dec, isa)
        else {
            return false;
        };
        if rn_off != site.rn_offset || addr_delta != site.addr_delta || excl_size != site.excl_size
        {
            return false;
        }
        let mut raw = [0u8; 8];
        emu.cpu()
            .reg_file
            .read_raw(isa.register_space, site.rn_offset, &mut raw);
        let addr = u64::from_le_bytes(raw).wrapping_add(site.addr_delta);
        emu.cpu_mut()
            .exclusive
            .reserve(default_space, addr, site.excl_size);
        true
    }
}

/// 4-slot intra-block `x86_64` value cache holding hot guest `Reg` (write-through) and `Unique`
/// (write-back within straight-line non-span instructions) slots in host registers
/// `Rbx`, `R15` (callee-saved across helper calls) and `R10`, `R11` (caller-saved).
#[cfg(target_arch = "x86_64")]
pub(crate) struct RegValCache {
    slots: [CacheSlot; 4],
    clock: u32,
}

#[cfg(target_arch = "x86_64")]
const CACHE_REGS: [Reg; 4] = [Reg::Rbx, Reg::R15, Reg::R10, Reg::R11];

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum CacheSpace {
    Reg,
    Unique,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct CacheSlot {
    valid: bool,
    space: CacheSpace,
    offset: u32,
    size: u8,
    dirty: bool,
    stamp: u32,
}

#[cfg(target_arch = "x86_64")]
impl CacheSlot {
    const EMPTY: Self = Self {
        valid: false,
        space: CacheSpace::Reg,
        offset: 0,
        size: 0,
        dirty: false,
        stamp: 0,
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
const fn ranges_overlap(o1: u32, s1: u8, o2: u32, s2: u8) -> bool {
    let e1 = o1.saturating_add(s1 as u32);
    let e2 = o2.saturating_add(s2 as u32);
    o1 < e2 && o2 < e1
}

#[cfg(target_arch = "x86_64")]
impl RegValCache {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            slots: [CacheSlot::EMPTY; 4],
            clock: 0,
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// Returns the host register holding an exact `(space, offset, size)` hit without emitting
    /// any instructions.
    #[inline]
    pub(crate) fn lookup_exact_reg(&mut self, op: OptOperand) -> Option<Reg> {
        let (space, offset, size) = match op {
            OptOperand::Const { .. } => return None,
            OptOperand::Reg { offset, size } => (CacheSpace::Reg, offset, size),
            OptOperand::Unique { offset, size } => (CacheSpace::Unique, offset, size),
        };
        for i in 0..4 {
            let s = self.slots[i];
            if s.valid && s.space == space && s.offset == offset && s.size == size {
                let st = self.next_stamp();
                self.slots[i].stamp = st;
                return Some(CACHE_REGS[i]);
            }
        }
        None
    }

    /// Loads `op` into `dst` without modifying cache membership (safe inside fast/slow diamonds
    /// whose paths merge afterwards). Requires any dirty overlapping `Unique` to have been
    /// flushed beforehand when loading a partial sub-slice.
    pub(crate) fn load_no_insert(&self, asm: &mut X64Asm, dst: Reg, op: OptOperand) {
        let (space, base, offset, size) = match op {
            OptOperand::Const { value, size } => {
                asm.mov_ri64(dst, value & width_mask(size));
                return;
            }
            OptOperand::Reg { offset, size } => (CacheSpace::Reg, Reg::R13, offset, size),
            OptOperand::Unique { offset, size } => (CacheSpace::Unique, Reg::R14, offset, size),
        };
        for (i, s) in self.slots.iter().enumerate() {
            if s.valid && s.space == space && s.offset == offset && s.size >= size {
                asm.mov_rr(dst, CACHE_REGS[i]);
                if s.size > size {
                    asm.zext_in_place(dst, size);
                }
                return;
            }
        }
        asm.load_u(dst, base, offset as i32, size);
    }

    /// Loads `op` into `dst`, serving from cache on hit or populating a cache slot on miss.
    pub(crate) fn load(&mut self, asm: &mut X64Asm, dst: Reg, op: OptOperand) {
        let (space, base, offset, size) = match op {
            OptOperand::Const { value, size } => {
                asm.mov_ri64(dst, value & width_mask(size));
                return;
            }
            OptOperand::Reg { offset, size } => (CacheSpace::Reg, Reg::R13, offset, size),
            OptOperand::Unique { offset, size } => (CacheSpace::Unique, Reg::R14, offset, size),
        };
        for i in 0..4 {
            let s = self.slots[i];
            if s.valid && s.space == space && s.offset == offset && s.size >= size {
                let st = self.next_stamp();
                self.slots[i].stamp = st;
                asm.mov_rr(dst, CACHE_REGS[i]);
                if s.size > size {
                    asm.zext_in_place(dst, size);
                }
                return;
            }
        }
        // Flush and evict any overlapping entries in `space` to preserve disjointness and memory
        // coherence for partial sub-slice loads.
        for i in 0..4 {
            let s = self.slots[i];
            if s.valid && s.space == space && ranges_overlap(s.offset, s.size, offset, size) {
                if s.dirty {
                    asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[i], s.size);
                }
                self.slots[i].valid = false;
                self.slots[i].dirty = false;
            }
        }
        asm.load_u(dst, base, offset as i32, size);
        let idx = self.alloc_slot(asm, space);
        asm.mov_rr(CACHE_REGS[idx], dst);
        let st = self.next_stamp();
        self.slots[idx] = CacheSlot {
            valid: true,
            space,
            offset,
            size,
            dirty: false,
            stamp: st,
        };
    }

    /// Stores `src` to `dst`: always writes through for `Reg`, and optionally defers `[R14]`
    /// write-back for straight-line `Unique` temporaries (discarded cleanly at instruction end).
    pub(crate) fn store(
        &mut self,
        asm: &mut X64Asm,
        dst: OptDest,
        src: Reg,
        allow_writeback_unique: bool,
    ) {
        let (space, offset, size) = match dst {
            OptDest::Reg { offset, size } => (CacheSpace::Reg, offset, size),
            OptDest::Unique { offset, size } => (CacheSpace::Unique, offset, size),
        };
        let write_mem = space == CacheSpace::Reg || !allow_writeback_unique;
        let mut exact_slot: Option<usize> = None;
        for i in 0..4 {
            let s = self.slots[i];
            if !s.valid || s.space != space {
                continue;
            }
            if s.offset == offset && s.size == size {
                exact_slot = Some(i);
            } else if ranges_overlap(s.offset, s.size, offset, size) {
                let fully_covered = offset <= s.offset
                    && offset.saturating_add(u32::from(size))
                        >= s.offset.saturating_add(u32::from(s.size));
                if s.dirty && !fully_covered {
                    asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[i], s.size);
                }
                self.slots[i].valid = false;
                self.slots[i].dirty = false;
            }
        }
        if write_mem {
            let base = if space == CacheSpace::Reg {
                Reg::R13
            } else {
                Reg::R14
            };
            asm.store_u(base, offset as i32, src, size);
        }
        let idx = match exact_slot {
            Some(i) => i,
            None => self.alloc_slot(asm, space),
        };
        if CACHE_REGS[idx] != src {
            asm.mov_rr(CACHE_REGS[idx], src);
        }
        let st = self.next_stamp();
        self.slots[idx] = CacheSlot {
            valid: true,
            space,
            offset,
            size,
            dirty: !write_mem,
            stamp: st,
        };
    }

    /// Flushes all dirty `Unique` entries to `[R14]` while keeping them cached as clean.
    pub(crate) fn flush_dirty_uniques(&mut self, asm: &mut X64Asm) {
        for i in 0..4 {
            let s = self.slots[i];
            if s.valid && s.dirty {
                asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[i], s.size);
                self.slots[i].dirty = false;
            }
        }
    }

    /// Flushes dirty `Unique` values held in caller-saved registers (`R10`/`R11`) and invalidates
    /// those two slots before an operation that may invoke a C helper; callee-saved `Rbx`/`R15`
    /// stay live across the call.
    pub(crate) fn before_possible_call(&mut self, asm: &mut X64Asm) {
        for i in 2..4 {
            let s = self.slots[i];
            if s.valid {
                if s.dirty {
                    asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[i], s.size);
                }
                self.slots[i].valid = false;
                self.slots[i].dirty = false;
            }
        }
    }

    /// Discards all `Unique` slots without writing them to memory (sound at instruction boundaries
    /// because SLEIGH `unique` temporaries never live across guest instructions).
    #[inline]
    pub(crate) fn clear_uniques(&mut self) {
        for s in &mut self.slots {
            if s.valid && s.space == CacheSpace::Unique {
                s.valid = false;
                s.dirty = false;
            }
        }
    }

    /// Drops every cached entry without emitting stores (call after flushing dirty uniques on all
    /// incoming paths at an intra-op merge label).
    #[inline]
    pub(crate) fn invalidate_all(&mut self) {
        self.slots = [CacheSlot::EMPTY; 4];
    }

    fn alloc_slot(&mut self, asm: &mut X64Asm, space: CacheSpace) -> usize {
        let pref = if space == CacheSpace::Reg { 0..2 } else { 2..4 };
        let alt = if space == CacheSpace::Reg { 2..4 } else { 0..2 };
        for i in pref.clone() {
            if !self.slots[i].valid {
                return i;
            }
        }
        for i in alt.clone() {
            if !self.slots[i].valid {
                return i;
            }
        }
        // Prefer evicting a clean slot in the preferred bank, then any clean slot, then oldest.
        let mut best: Option<usize> = None;
        for range in [pref, alt] {
            for i in range {
                if !self.slots[i].dirty
                    && best.is_none_or(|b| self.slots[i].stamp < self.slots[b].stamp)
                {
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                return i;
            }
        }
        let mut victim = 0usize;
        for i in 1..4 {
            if self.slots[i].stamp < self.slots[victim].stamp {
                victim = i;
            }
        }
        let s = self.slots[victim];
        if s.valid && s.dirty {
            asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[victim], s.size);
        }
        self.slots[victim] = CacheSlot::EMPTY;
        victim
    }
}
