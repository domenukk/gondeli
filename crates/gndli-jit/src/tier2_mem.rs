//! Tier-2 inline TLB fast path (`J3` + superblock-wide 1-entry MRU cache + `tlb_rw` reuse).
//!
//! Improvements over direct per-access SoftTLB probing:
//! 1. Keeps a single superblock-wide 1-entry MRU `(tag, addend)` pair in Cranelift SSA `Variable`s
//!    across loop back-edges and base-register increments (initialized to `TLB_INVALID_TAG`,
//!    cleared strictly inside cold `helper_mem_store` / `StoreSpace` slow paths).
//!    - Superblocks with both loads and stores hold `MruTlb::Rw`, backed by `ctx.tlb_rw` (pages
//!      verified simultaneously readable and writable with CoW already broken, no watchpoints, and
//!      no `IN_CODE_CACHE`), so load-then-store swaps share one probe and fast-path stores never
//!      invalidate cached reads.
//!    - Read-only / write-only superblocks hold `MruTlb::Read` / `MruTlb::Write`.
//!    - Memory-free superblocks allocate zero MRU variables.
//! 2. Caches recent `(is_write, base_reg_off, prev_disp, prev_size, tag_var, addend_var)` probes
//!    within a straight-line region (and single-predecessor superblock edges) so adjacent accesses
//!    such as `[rax]` and `[rax+4]` share one lookup, and identical-range `StoreRam` after
//!    `tlb_rw`-verified `LoadRam` checks only `tag_var != TLB_INVALID_TAG`.
//! 3. Moves `tlb_base` loading, shift-and-mask `(addr >> 8) & 0x3ff0`, and `helper_table`
//!    dispatch strictly into cold blocks on MRU miss.
//! 4. Jumps directly to a cold `smc_exit_blk` on trailing stores (zero `smc_var` on the hot path).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use gndli_core::FastMap;

use crate::abi::{
    DEFAULT_TLB_ENTRIES, GUEST_PAGE_OFFSET_MASK, GUEST_PAGE_SIZE, GUEST_PAGE_TAG_MASK,
    STORE_STATUS_SMC, TLB_INVALID_TAG, ctx_off, helper_off, tlb_off,
};
use crate::tier2_alu::mask_val;
use crate::tier2_emit::{LowerEnv, cast_u64_to_ptr, emit_mem_load_u, emit_mem_store};

const _: () = {
    assert!(DEFAULT_TLB_ENTRIES.is_power_of_two());
    assert!(DEFAULT_TLB_ENTRIES <= (i32::MAX as usize) / 16);
};

/// Pre-shifted inline TLB byte-offset mask: `((addr >> 12) & (N - 1)) << 4 == (addr >> 8) & MASK`.
const TLB_BYTE_OFFSET_MASK: i64 = ((DEFAULT_TLB_ENTRIES - 1) << 4) as i64;

/// Maximum cached `(is_write, base_reg_off)` TLB probe entries retained within a straight-line region.
const MAX_CACHED_TLB: usize = 4;

/// Superblock-wide 1-entry MRU `(tag, addend)` register cache surviving loop back-edges.
#[derive(Clone, Copy)]
pub(crate) enum MruTlb {
    /// Superblock executes neither `LoadRam` nor `StoreRam`.
    None,
    /// Superblock only reads (`tlb_read`-backed).
    Read { tag: Variable, addend: Variable },
    /// Superblock only writes (`tlb_write`-backed).
    Write { tag: Variable, addend: Variable },
    /// Superblock both reads and writes: primary `tlb_rw`-backed MRU plus secondary read-only
    /// MRU (holds `.rodata` / CoW `tlb_read` hits and evicted RW pages so 2-page loops and
    /// `.rodata` table lookups avoid the 3-probe penalty).
    Rw {
        tag: Variable,
        addend: Variable,
        ro_mru: Option<(Variable, Variable)>,
    },
    /// Direct inline TLB probe without per-function MRU SSA variables (for acyclic superblocks).
    Direct,
}

/// Resolved MRU and primary/fallback inline TLB table offsets for one access direction.
pub(crate) struct TlbSlotPlan {
    pub(crate) mru: Option<(Variable, Variable)>,
    pub(crate) ro_mru: Option<(Variable, Variable)>,
    pub(crate) primary_off: i32,
    pub(crate) fallback_off: Option<i32>,
}

impl MruTlb {
    /// Declares and initializes the superblock's MRU variables (or direct-probe mode when
    /// `use_mru` is `false`). When `use_ro_mru` is `true` and both loads and stores are present,
    /// allocates a second read-only MRU pair for `.rodata`/2-page loops; otherwise keeps a single
    /// RW pair to avoid register-pressure spills in tight 1-page loops on `x86_64`.
    pub(crate) fn new_with_mode(
        b: &mut FunctionBuilder<'_>,
        ptr_ty: types::Type,
        has_load_ram: bool,
        has_store_ram: bool,
        use_mru: bool,
        use_ro_mru: bool,
    ) -> Self {
        if !has_load_ram && !has_store_ram {
            return Self::None;
        }
        if !use_mru {
            return Self::Direct;
        }
        let tag = b.declare_var(types::I64);
        let addend = b.declare_var(ptr_ty);
        let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
        let zero = b.ins().iconst(ptr_ty, 0);
        b.def_var(tag, inv);
        b.def_var(addend, zero);
        match (has_load_ram, has_store_ram) {
            (true, true) => {
                let ro_mru = if use_ro_mru {
                    let ro_tag = b.declare_var(types::I64);
                    let ro_addend = b.declare_var(ptr_ty);
                    b.def_var(ro_tag, inv);
                    b.def_var(ro_addend, zero);
                    Some((ro_tag, ro_addend))
                } else {
                    None
                };
                Self::Rw {
                    tag,
                    addend,
                    ro_mru,
                }
            }
            (true, false) => Self::Read { tag, addend },
            (false, true) => Self::Write { tag, addend },
            (false, false) => Self::None,
        }
    }

    /// Resets the MRU tag(s) to `TLB_INVALID_TAG` (must run after any slow-path store that may
    /// break CoW or invalidate cached host pointers).
    #[inline]
    pub(crate) fn invalidate(&self, b: &mut FunctionBuilder<'_>, ptr_ty: types::Type) {
        let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
        let zero = b.ins().iconst(ptr_ty, 0);
        match *self {
            Self::None | Self::Direct => {}
            Self::Read { tag, addend } | Self::Write { tag, addend } => {
                b.def_var(tag, inv);
                b.def_var(addend, zero);
            }
            Self::Rw {
                tag,
                addend,
                ro_mru,
            } => {
                b.def_var(tag, inv);
                b.def_var(addend, zero);
                if let Some((ro_tag, ro_addend)) = ro_mru {
                    b.def_var(ro_tag, inv);
                    b.def_var(ro_addend, zero);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn vars_for(self, is_write: bool) -> Option<TlbSlotPlan> {
        match (self, is_write) {
            (
                Self::Rw {
                    tag,
                    addend,
                    ro_mru,
                },
                false,
            ) => Some(TlbSlotPlan {
                mru: Some((tag, addend)),
                ro_mru,
                primary_off: ctx_off::TLB_RW as i32,
                fallback_off: Some(ctx_off::TLB_READ as i32),
            }),
            (
                Self::Rw {
                    tag,
                    addend,
                    ro_mru,
                },
                true,
            ) => Some(TlbSlotPlan {
                mru: Some((tag, addend)),
                ro_mru,
                primary_off: ctx_off::TLB_RW as i32,
                fallback_off: None,
            }),
            (Self::Read { tag, addend }, false) => Some(TlbSlotPlan {
                mru: Some((tag, addend)),
                ro_mru: None,
                primary_off: ctx_off::TLB_READ as i32,
                fallback_off: None,
            }),
            (Self::Write { tag, addend }, true) => Some(TlbSlotPlan {
                mru: Some((tag, addend)),
                ro_mru: None,
                primary_off: ctx_off::TLB_WRITE as i32,
                fallback_off: None,
            }),
            // Cold prologue/epilogue accesses (e.g. ARM `push`/`pop` outside a loop) when the
            // hot loop itself only reads, only writes, or is memory-free: probe directly without
            // reserving MRU registers across the loop body.
            (Self::Read { .. } | Self::None, true) => Some(TlbSlotPlan {
                mru: None,
                ro_mru: None,
                primary_off: ctx_off::TLB_WRITE as i32,
                fallback_off: None,
            }),
            (Self::Write { .. } | Self::None, false) => Some(TlbSlotPlan {
                mru: None,
                ro_mru: None,
                primary_off: ctx_off::TLB_READ as i32,
                fallback_off: None,
            }),
            (Self::Direct, false) => Some(TlbSlotPlan {
                mru: None,
                ro_mru: None,
                primary_off: ctx_off::TLB_READ as i32,
                fallback_off: None,
            }),
            (Self::Direct, true) => Some(TlbSlotPlan {
                mru: None,
                ro_mru: None,
                primary_off: ctx_off::TLB_WRITE as i32,
                fallback_off: None,
            }),
        }
    }

    #[inline]
    const fn is_rw(self) -> bool {
        matches!(self, Self::Rw { .. })
    }
}

/// Cached inline TLB probe result anchored to a guest 8-byte register offset (invalidated by
/// `LowerEnv::write_reg_raw` whenever any overlapping byte is written). Keying on the guest
/// register offset instead of a Cranelift `Value` stays valid across unsealed `done_blk`s.
#[derive(Clone, Copy)]
pub(crate) struct CachedTlbEntry {
    pub(crate) is_write: bool,
    pub(crate) base_reg_off: u32,
    pub(crate) prev_disp: i64,
    pub(crate) prev_size: u8,
    pub(crate) tag_var: Variable,
    pub(crate) addend_var: Variable,
}

/// Per-instruction `(base_reg_off, disp)` tracker for 64-bit `reg +/- const` `Unique` addresses.
#[derive(Default)]
pub(crate) struct AddrBases {
    map: FastMap<(u32, u8), (u32, i64)>,
}

impl AddrBases {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.map.clear();
    }

    #[inline]
    pub(crate) fn insert(&mut self, offset: u32, size: u8, base_reg_off: u32, disp: i64) {
        self.map.insert((offset, size), (base_reg_off, disp));
    }

    #[inline]
    pub(crate) fn remove(&mut self, offset: u32, size: u8) {
        self.map.remove(&(offset, size));
    }

    #[inline]
    pub(crate) fn get(&self, offset: u32, size: u8) -> Option<(u32, i64)> {
        self.map.get(&(offset, size)).copied()
    }

    #[inline]
    pub(crate) fn invalidate_reg(&mut self, offset: u32, size: u8, reg_width: u32) {
        let end = offset.saturating_add(u32::from(size));
        self.map
            .retain(|_, &mut (reg, _)| reg >= end || reg.saturating_add(reg_width) <= offset);
    }
}

/// Drops any cached TLB probe anchored to a guest register overlapping `[offset, offset + size)`.
#[inline]
pub(crate) fn invalidate_cached_reg(
    cache: &mut Vec<CachedTlbEntry>,
    offset: u32,
    size: u8,
    reg_width: u32,
) {
    if cache.is_empty() {
        return;
    }
    let end = offset.saturating_add(u32::from(size));
    cache.retain(|e| e.base_reg_off >= end || e.base_reg_off.saturating_add(reg_width) <= offset);
}

/// Marks all cached read-side (and any RW-aliased) entries invalid at runtime inside a cold
/// slow-path store block (leaving them intact when the store hits the fast path).
#[inline]
pub(crate) fn invalidate_cached_reads_in_block(
    b: &mut FunctionBuilder<'_>,
    cache: &[CachedTlbEntry],
) {
    if cache.iter().all(|e| e.is_write) {
        return;
    }
    let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
    for e in cache {
        if !e.is_write {
            b.def_var(e.tag_var, inv);
        }
    }
}

/// Marks every cached TLB entry (both read and write) invalid at runtime in SSA (used on
/// `StoreSpace` so a predicated-body restore cannot resurrect stale `CachedTlbEntry`s).
#[inline]
pub(crate) fn invalidate_cached_all_in_block(
    b: &mut FunctionBuilder<'_>,
    cache: &[CachedTlbEntry],
) {
    if cache.is_empty() {
        return;
    }
    let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
    for e in cache {
        b.def_var(e.tag_var, inv);
    }
}

/// Updates the primary RW MRU with `(new_tag, new_add)`, demoting a previously valid RW entry
/// into `ro_mru` (sound because RW implies readable) so 2-page loops keep both pages resident.
#[inline]
pub(crate) fn update_rw_mru(
    b: &mut FunctionBuilder<'_>,
    mru: (Variable, Variable),
    ro_mru: Option<(Variable, Variable)>,
    new_tag: Value,
    new_add: Value,
) {
    let (mru_tag, mru_add) = mru;
    if let Some((ro_tag, ro_add)) = ro_mru {
        let old_tag = b.use_var(mru_tag);
        let old_add = b.use_var(mru_add);
        let cur_ro_tag = b.use_var(ro_tag);
        let cur_ro_add = b.use_var(ro_add);
        let valid = b
            .ins()
            .icmp_imm_s(IntCC::NotEqual, old_tag, TLB_INVALID_TAG as i64);
        let next_ro_tag = b.ins().select(valid, old_tag, cur_ro_tag);
        let next_ro_add = b.ins().select(valid, old_add, cur_ro_add);
        b.def_var(ro_tag, next_ro_tag);
        b.def_var(ro_add, next_ro_add);
    }
    b.def_var(mru_tag, new_tag);
    b.def_var(mru_add, new_add);
}

struct SlowTail {
    slow_blk: ClifBlock,
    done_blk: ClifBlock,
    fault_blk: ClifBlock,
    guest_addr: Value,
    size: u8,
    cache_vars: Option<(Variable, Variable)>,
    clear_addend: bool,
    extra_inv_tag: Option<Variable>,
}

fn find_cached(
    cache: &[CachedTlbEntry],
    is_write: bool,
    base_hint: Option<(u32, i64)>,
) -> Option<(CachedTlbEntry, i64)> {
    let (base_reg_off, disp) = base_hint?;
    cache
        .iter()
        .copied()
        .find(|e| e.is_write == is_write && e.base_reg_off == base_reg_off)
        .map(|e| (e, disp))
}

fn record_cached(
    cache: &mut Vec<CachedTlbEntry>,
    is_write: bool,
    base_hint: Option<(u32, i64)>,
    prev_size: u8,
    tag_var: Variable,
    addend_var: Variable,
) {
    let Some((base_reg_off, prev_disp)) = base_hint else {
        return;
    };
    if let Some(slot) = cache
        .iter_mut()
        .find(|e| e.is_write == is_write && e.base_reg_off == base_reg_off)
    {
        slot.prev_disp = prev_disp;
        slot.prev_size = prev_size;
        slot.tag_var = tag_var;
        slot.addend_var = addend_var;
        return;
    }
    if cache.len() >= MAX_CACHED_TLB {
        cache.remove(0);
    }
    cache.push(CachedTlbEntry {
        is_write,
        base_reg_off,
        prev_disp,
        prev_size,
        tag_var,
        addend_var,
    });
}

#[inline]
fn extend_cached_span(
    cache: &mut [CachedTlbEntry],
    base_hint: Option<(u32, i64)>,
    disp: i64,
    size: u8,
    tag_var: Variable,
) {
    let Some((base_reg_off, _)) = base_hint else {
        return;
    };
    for slot in cache.iter_mut() {
        if slot.base_reg_off != base_reg_off || slot.tag_var != tag_var {
            continue;
        }
        if let Some(delta) = disp.checked_sub(slot.prev_disp)
            && delta >= 0
            && let Some(new_sz) = delta.checked_add(i64::from(size))
            && new_sz > i64::from(slot.prev_size)
            && let Ok(sz_u8) = u8::try_from(new_sz)
        {
            slot.prev_size = sz_u8;
        }
    }
}

fn set_cache_invalid(
    b: &mut FunctionBuilder<'_>,
    ptr_ty: types::Type,
    cache_vars: Option<(Variable, Variable)>,
    clear_addend: bool,
) {
    if let Some((tv, av)) = cache_vars {
        let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
        b.def_var(tv, inv);
        if clear_addend {
            let zero = b.ins().iconst(ptr_ty, 0);
            b.def_var(av, zero);
        }
    }
}

/// Single-mask aligned page-hit predicate: `(guest_addr & !(0xFFF ^ (size - 1))) == entry_tag`.
///
/// For any power-of-two `size` in `1..=8`, verifies both exact `4 KiB` page match and natural
/// `size`-byte alignment (guaranteeing `[guest_addr, guest_addr + size)` cannot cross a page
/// boundary or wrap `u64`), while keeping bits `3..12` cleared so `TLB_INVALID_TAG` (`u64::MAX`)
/// can never match. Unaligned in-page accesses fall through to the cold exact probe.
#[inline]
fn emit_aligned_page_hit(
    b: &mut FunctionBuilder<'_>,
    guest_addr: Value,
    size: u8,
    entry_tag: Value,
) -> Value {
    debug_assert!(size.is_power_of_two() && size <= 8);
    let mask = !(GUEST_PAGE_OFFSET_MASK ^ u64::from(size - 1));
    let masked = b.ins().band_imm_s(guest_addr, mask as i64);
    b.ins().icmp(IntCC::Equal, masked, entry_tag)
}

/// Emits the fast MRU page-hit branch: on a hit, execution falls into a fresh block (switched to
/// on return); on a miss or page-crossing access, jumps to `miss_blk`.
///
/// For `size == 1`, a single `addr & !0xFFF == entry_tag` check suffices. For `size == 8` (e.g.
/// coalesced 4-byte-aligned AArch64 `ldp`/`stp`), uses the single-branch [`emit_tag_range_hit`]
/// check so unaligned in-page 8-byte accesses hit without falling into the cold TLB probe; for
/// `size <= 4`, uses the single-mask aligned predicate.
fn emit_mru_hit_branch(
    b: &mut FunctionBuilder<'_>,
    guest_addr: Value,
    size: u8,
    cur_tag: Value,
    miss_blk: ClifBlock,
    cold: bool,
) {
    debug_assert!(size.is_power_of_two() && size <= 8);
    let mru_hit = if size == 8 {
        emit_tag_range_hit(b, guest_addr, 8, cur_tag).1
    } else {
        emit_aligned_page_hit(b, guest_addr, size, cur_tag)
    };
    let hit_blk = b.create_block();
    if cold {
        b.set_cold_block(hit_blk);
    }
    b.ins().brif(mru_hit, hit_blk, &[], miss_blk, &[]);
    b.switch_to_block(hit_blk);
}

/// Checks whether `[guest_addr, guest_addr + size)` stays entirely inside the `4 KiB` page named
/// by `entry_tag` (handling unaligned accesses and the top page `0xFFFF_FFFF_FFFF_F000`).
///
/// The first returned value equals `guest_addr & GUEST_PAGE_TAG_MASK` whenever `hit` is true.
pub(crate) fn emit_tag_range_hit(
    b: &mut FunctionBuilder<'_>,
    guest_addr: Value,
    size: u8,
    entry_tag: Value,
) -> (Value, Value) {
    if size <= 1 {
        let want_tag = b.ins().band_imm_s(guest_addr, GUEST_PAGE_TAG_MASK as i64);
        let hit = b.ins().icmp(IntCC::Equal, entry_tag, want_tag);
        return (want_tag, hit);
    }
    // Valid tags have low 12 bits clear (`entry_tag << 63 == 0`), whereas `TLB_INVALID_TAG`
    // (`u64::MAX`) sets bit 0 (`entry_tag << 63 == 1 << 63`), forcing the unsigned comparison
    // below to reject every `guest_addr` (including page 0 and `u64::MAX`).
    const {
        assert!((TLB_INVALID_TAG & 1) == 1);
        assert!((GUEST_PAGE_TAG_MASK & 1) == 0);
    }
    let diff = b.ins().isub(guest_addr, entry_tag);
    let inv = b.ins().ishl_imm_s(entry_tag, 63);
    let guarded = b.ins().bor(diff, inv);
    let max_off = (GUEST_PAGE_SIZE - u64::from(size)) as i64;
    let hit = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, guarded, max_off);
    (entry_tag, hit)
}

fn emit_cached_hit_check(
    b: &mut FunctionBuilder<'_>,
    guest_addr: Value,
    size: u8,
    cached: CachedTlbEntry,
    disp: i64,
) -> Value {
    let tag_val = b.use_var(cached.tag_var);
    if let Some(delta) = disp.checked_sub(cached.prev_disp)
        && delta >= 0
        && delta.saturating_add(i64::from(size)) <= i64::from(cached.prev_size)
    {
        return b
            .ins()
            .icmp_imm_s(IntCC::NotEqual, tag_val, TLB_INVALID_TAG as i64);
    }
    if size == 1 {
        let lo_tag = b.ins().band_imm_s(guest_addr, GUEST_PAGE_TAG_MASK as i64);
        return b.ins().icmp(IntCC::Equal, lo_tag, tag_val);
    }
    let end_addr = b.ins().iadd_imm_s(guest_addr, i64::from(size - 1));
    let hi_tag = b.ins().band_imm_s(end_addr, GUEST_PAGE_TAG_MASK as i64);
    if let Some(delta) = disp.checked_sub(cached.prev_disp)
        && delta >= 0
        && delta.saturating_add(i64::from(size)) <= GUEST_PAGE_SIZE as i64
    {
        return b.ins().icmp(IntCC::Equal, hi_tag, tag_val);
    }
    let lo_tag = b.ins().band_imm_s(guest_addr, GUEST_PAGE_TAG_MASK as i64);
    let d1 = b.ins().bxor(lo_tag, tag_val);
    let d2 = b.ins().bxor(hi_tag, tag_val);
    let both = b.ins().bor(d1, d2);
    b.ins().icmp_imm_s(IntCC::Equal, both, 0)
}

/// Emits a `LoadRam` via same-base cache or superblock-wide MRU TLB with cold table/helper fallback.
pub(crate) fn emit_load_ram(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    guest_addr: Value,
    base_hint: Option<(u32, i64)>,
    size: u8,
    fault_blk: ClifBlock,
) -> Value {
    let done_blk = b.create_block();
    if env.cold_mode {
        b.set_cold_block(done_blk);
    }
    let res_var = b.declare_var(types::I64);
    let guest_ptr = cast_u64_to_ptr(b, guest_addr, env.ptr_ty);

    if let Some((cached, disp)) = find_cached(&env.tlb_cache, false, base_hint) {
        let is_subrange = disp.checked_sub(cached.prev_disp).is_some_and(|d| {
            d >= 0 && d.saturating_add(i64::from(size)) <= i64::from(cached.prev_size)
        });
        let slow_blk = b.create_block();
        b.set_cold_block(slow_blk);
        let hit_blk = b.create_block();
        if env.cold_mode {
            b.set_cold_block(hit_blk);
        }
        let hit = emit_cached_hit_check(b, guest_addr, size, cached, disp);
        b.ins().brif(hit, hit_blk, &[], slow_blk, &[]);
        b.switch_to_block(hit_blk);
        let addend = b.use_var(cached.addend_var);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        let fast_val = emit_mem_load_u(b, env.flags.mem, host_ptr, 0, size);
        b.def_var(res_var, fast_val);
        b.ins().jump(done_blk, &[]);
        let should_extend = env.mru_tlb.is_rw() && !is_subrange;
        emit_load_slow_tail(
            b,
            env,
            SlowTail {
                slow_blk,
                done_blk,
                fault_blk,
                guest_addr,
                size,
                cache_vars: should_extend.then_some((cached.tag_var, cached.addend_var)),
                clear_addend: false,
                extra_inv_tag: None,
            },
            res_var,
        );
        b.switch_to_block(done_blk);
        if should_extend {
            extend_cached_span(&mut env.tlb_cache, base_hint, disp, size, cached.tag_var);
        }
        return b.use_var(res_var);
    }

    let plan = env
        .mru_tlb
        .vars_for(false)
        .expect("has_load_ram initializes MruTlb");
    let (primary_off, fallback_off) = (plan.primary_off, plan.fallback_off);
    let cache_vars = base_hint.map(|_| (b.declare_var(types::I64), b.declare_var(env.ptr_ty)));
    // Split a separate write-only `tag` (`INVALID` on `ro_mru`/`tlb_read`) when `ro_mru` is active
    // or in acyclic (`mru == None`) blocks so `.rodata` loads populate the read cache. High-pressure
    // RW loops (`mru.is_some() && ro_mru.is_none()`) keep a single shared `(tv, av)` (invalidated
    // on `tlb_read` fallback) to avoid spilling a GPR or splitting `extend_cached_span`.
    let write_cache_tag = if env.mru_tlb.is_rw() && (plan.ro_mru.is_some() || plan.mru.is_none()) {
        cache_vars.map(|_| b.declare_var(types::I64))
    } else {
        None
    };
    // When `plan.mru` is the sole valid cache source (no `ro_mru`, no split `write_cache_tag`),
    // `av` equals `mru_add` on every path where `tv != TLB_INVALID_TAG`; bind `av` once in
    // `done_blk` instead of creating a duplicate `addend` phi across the fast/slow join.
    let share_mru_add = plan.mru.is_some() && plan.ro_mru.is_none() && write_cache_tag.is_none();

    if let Some((mru_tag, mru_add)) = plan.mru {
        let cur_tag = b.use_var(mru_tag);
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        emit_mru_hit_branch(b, guest_addr, size, cur_tag, miss_blk, env.cold_mode);
        let addend = b.use_var(mru_add);
        if let Some((tv, av)) = cache_vars {
            b.def_var(tv, cur_tag);
            if !share_mru_add {
                b.def_var(av, addend);
            }
        }
        if let Some(wtv) = write_cache_tag {
            b.def_var(wtv, cur_tag);
        }
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        let fast_val = emit_mem_load_u(b, env.flags.mem, host_ptr, 0, size);
        b.def_var(res_var, fast_val);
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(miss_blk);
    }

    if let Some((ro_tag, ro_add)) = plan.ro_mru {
        let cur_ro_tag = b.use_var(ro_tag);
        let ro_miss_blk = b.create_block();
        b.set_cold_block(ro_miss_blk);
        emit_mru_hit_branch(b, guest_addr, size, cur_ro_tag, ro_miss_blk, env.cold_mode);
        let addend = b.use_var(ro_add);
        if let Some((tv, av)) = cache_vars {
            b.def_var(tv, cur_ro_tag);
            b.def_var(av, addend);
        }
        if let Some(wtv) = write_cache_tag {
            let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
            b.def_var(wtv, inv);
        }
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        let ro_val = emit_mem_load_u(b, env.flags.mem, host_ptr, 0, size);
        b.def_var(res_var, ro_val);
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(ro_miss_blk);
    }

    let use_ro_tlb = plan.mru.is_none();
    let (entry_ptr, p_tag, p_hit) =
        emit_tlb_probe_with_ro(b, env, primary_off, guest_addr, size, use_ro_tlb);
    let p_hit_blk = b.create_block();
    if plan.mru.is_some() || env.cold_mode {
        b.set_cold_block(p_hit_blk);
    }
    let p_miss_blk = b.create_block();
    b.set_cold_block(p_miss_blk);
    b.ins().brif(p_hit, p_hit_blk, &[], p_miss_blk, &[]);

    b.switch_to_block(p_hit_blk);
    let p_add = b
        .ins()
        .load(env.ptr_ty, env.flags.tlb, entry_ptr, tlb_off::ADDEND as i32);
    if let Some(mru) = plan.mru {
        update_rw_mru(b, mru, plan.ro_mru, p_tag, p_add);
    }
    if let Some((tv, av)) = cache_vars {
        b.def_var(tv, p_tag);
        if !share_mru_add {
            b.def_var(av, p_add);
        }
    }
    if let Some(wtv) = write_cache_tag {
        b.def_var(wtv, p_tag);
    }
    let p_host = b.ins().iadd(guest_ptr, p_add);
    let p_val = emit_mem_load_u(b, env.flags.mem, p_host, 0, size);
    b.def_var(res_var, p_val);
    b.ins().jump(done_blk, &[]);

    let after_primary = emit_huge_tlb_fallback(
        b,
        env,
        p_miss_blk,
        huge_off_for_tlb(primary_off),
        guest_addr,
        size,
        |b, h_tag, h_add| {
            if let Some(mru) = plan.mru {
                update_rw_mru(b, mru, plan.ro_mru, h_tag, h_add);
            }
            if let Some((tv, av)) = cache_vars {
                b.def_var(tv, h_tag);
                if !share_mru_add {
                    b.def_var(av, h_add);
                }
            }
            if let Some(wtv) = write_cache_tag {
                b.def_var(wtv, h_tag);
            }
            let h_host = b.ins().iadd(guest_ptr, h_add);
            let h_val = emit_mem_load_u(b, env.flags.mem, h_host, 0, size);
            b.def_var(res_var, h_val);
            b.ins().jump(done_blk, &[]);
        },
    );

    let helper_blk = if let Some(fb_off) = fallback_off {
        b.switch_to_block(after_primary);
        let (fb_ptr, fb_tag, fb_hit) =
            emit_tlb_probe_with_ro(b, env, fb_off, guest_addr, size, use_ro_tlb);
        let fb_hit_blk = b.create_block();
        b.set_cold_block(fb_hit_blk);
        let fb_miss_blk = b.create_block();
        b.set_cold_block(fb_miss_blk);
        b.ins().brif(fb_hit, fb_hit_blk, &[], fb_miss_blk, &[]);
        b.switch_to_block(fb_hit_blk);
        let fb_add = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, fb_ptr, tlb_off::ADDEND as i32);
        // Populate the read-only MRU and read-side `cache_vars`, keeping `mru_rw` and write-side
        // `write_cache_tag` strictly RW-sound (invalid for read-only / `.rodata` / CoW pages).
        if let Some((ro_tag, ro_add)) = plan.ro_mru {
            b.def_var(ro_tag, fb_tag);
            b.def_var(ro_add, fb_add);
        }
        if let Some(wtv) = write_cache_tag {
            if let Some((tv, av)) = cache_vars {
                b.def_var(tv, fb_tag);
                b.def_var(av, fb_add);
            }
            let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
            b.def_var(wtv, inv);
        } else {
            set_cache_invalid(b, env.ptr_ty, cache_vars, !share_mru_add);
        }
        let fb_host = b.ins().iadd(guest_ptr, fb_add);
        let fb_val = emit_mem_load_u(b, env.flags.mem, fb_host, 0, size);
        b.def_var(res_var, fb_val);
        b.ins().jump(done_blk, &[]);
        emit_huge_tlb_fallback(
            b,
            env,
            fb_miss_blk,
            huge_off_for_tlb(fb_off),
            guest_addr,
            size,
            |b, h_tag, h_add| {
                if let Some((ro_tag, ro_add)) = plan.ro_mru {
                    b.def_var(ro_tag, h_tag);
                    b.def_var(ro_add, h_add);
                }
                if let Some(wtv) = write_cache_tag {
                    if let Some((tv, av)) = cache_vars {
                        b.def_var(tv, h_tag);
                        b.def_var(av, h_add);
                    }
                    let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
                    b.def_var(wtv, inv);
                } else {
                    set_cache_invalid(b, env.ptr_ty, cache_vars, !share_mru_add);
                }
                let h_host = b.ins().iadd(guest_ptr, h_add);
                let h_val = emit_mem_load_u(b, env.flags.mem, h_host, 0, size);
                b.def_var(res_var, h_val);
                b.ins().jump(done_blk, &[]);
            },
        )
    } else {
        after_primary
    };

    emit_load_slow_tail(
        b,
        env,
        SlowTail {
            slow_blk: helper_blk,
            done_blk,
            fault_blk,
            guest_addr,
            size,
            cache_vars,
            clear_addend: !share_mru_add,
            extra_inv_tag: write_cache_tag,
        },
        res_var,
    );

    b.switch_to_block(done_blk);
    if let Some((tv, av)) = cache_vars {
        if share_mru_add && let Some((_, mru_add)) = plan.mru {
            let cur_add = b.use_var(mru_add);
            b.def_var(av, cur_add);
        }
        record_cached(&mut env.tlb_cache, false, base_hint, size, tv, av);
        if let Some(wtv) = write_cache_tag {
            record_cached(&mut env.tlb_cache, true, base_hint, size, wtv, av);
        } else if env.mru_tlb.is_rw() {
            record_cached(&mut env.tlb_cache, true, base_hint, size, tv, av);
        }
    }
    b.use_var(res_var)
}

fn emit_load_slow_tail(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    tail: SlowTail,
    res_var: Variable,
) {
    b.switch_to_block(tail.slow_blk);
    let sz = b.ins().iconst(types::I32, i64::from(tail.size));
    let raw = env.call_helper::<{ helper_off::MEM_LOAD }>(
        b,
        env.sigs.mem_load,
        &[env.ctx_ptr, tail.guest_addr, sz],
        types::I64,
    );
    let reason = b.ins().load(
        types::I32,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::EXIT_REASON as i32,
    );
    let ok_blk = b.create_block();
    b.set_cold_block(ok_blk);
    let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, reason, 0);
    b.ins().brif(is_err, tail.fault_blk, &[], ok_blk, &[]);
    b.switch_to_block(ok_blk);
    set_cache_invalid(b, env.ptr_ty, tail.cache_vars, tail.clear_addend);
    if let Some(wtv) = tail.extra_inv_tag {
        let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
        b.def_var(wtv, inv);
    }
    let masked = mask_val(b, raw, tail.size);
    b.def_var(res_var, masked);
    b.ins().jump(tail.done_blk, &[]);
}

/// Parameters describing one `StoreRam` emission site.
pub(crate) struct StoreRamArgs {
    pub(crate) guest_addr: Value,
    pub(crate) base_hint: Option<(u32, i64)>,
    pub(crate) val: Value,
    pub(crate) size: u8,
    pub(crate) fault_blk: ClifBlock,
    /// When `Some(blk)`, `STORE_STATUS_SMC` jumps straight to `blk` instead of setting `smc_var`
    /// (used for trailing stores with no subsequent ops inside the guest instruction).
    pub(crate) direct_smc_blk: Option<ClifBlock>,
}

/// Emits a `StoreRam` via same-base cache or superblock-wide MRU TLB with cold table/helper fallback.
pub(crate) fn emit_store_ram(b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, args: StoreRamArgs) {
    let done_blk = b.create_block();
    if env.cold_mode {
        b.set_cold_block(done_blk);
    }
    let guest_ptr = cast_u64_to_ptr(b, args.guest_addr, env.ptr_ty);

    if let Some((cached, disp)) = find_cached(&env.tlb_cache, true, args.base_hint) {
        let is_subrange = disp.checked_sub(cached.prev_disp).is_some_and(|d| {
            d >= 0 && d.saturating_add(i64::from(args.size)) <= i64::from(cached.prev_size)
        });
        let slow_blk = b.create_block();
        b.set_cold_block(slow_blk);
        let hit_blk = b.create_block();
        if env.cold_mode {
            b.set_cold_block(hit_blk);
        }
        let hit = emit_cached_hit_check(b, args.guest_addr, args.size, cached, disp);
        b.ins().brif(hit, hit_blk, &[], slow_blk, &[]);
        b.switch_to_block(hit_blk);
        let addend = b.use_var(cached.addend_var);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        emit_mem_store(b, env.flags.mem, host_ptr, 0, args.val, args.size);
        b.ins().jump(done_blk, &[]);
        let should_extend = env.mru_tlb.is_rw() && !is_subrange;
        emit_store_slow_tail(
            b,
            env,
            SlowTail {
                slow_blk,
                done_blk,
                fault_blk: args.fault_blk,
                guest_addr: args.guest_addr,
                size: args.size,
                cache_vars: should_extend.then_some((cached.tag_var, cached.addend_var)),
                clear_addend: false,
                extra_inv_tag: None,
            },
            args.val,
            args.direct_smc_blk,
        );
        b.switch_to_block(done_blk);
        if should_extend {
            extend_cached_span(
                &mut env.tlb_cache,
                args.base_hint,
                disp,
                args.size,
                cached.tag_var,
            );
        }
        return;
    }

    let cache_vars = args
        .base_hint
        .map(|_| (b.declare_var(types::I64), b.declare_var(env.ptr_ty)));
    let plan = env
        .mru_tlb
        .vars_for(true)
        .expect("has_store_ram initializes MruTlb");
    let (primary_off, fallback_off) = (plan.primary_off, plan.fallback_off);
    // When `plan.mru` is active, `mru_tag`/`mru_add` match `(tv, av)` on `mru_hit`, `p_hit`, and
    // `slow` (which calls `mru_tlb.invalidate`); invalidating `mru_tag` on the rare write-only
    // `fb_hit` lets us snapshot `(tv, av)` once in `done_blk` with zero duplicate join phis.
    let share_mru = plan.mru.is_some();

    if let Some((mru_tag, mru_add)) = plan.mru {
        let cur_tag = b.use_var(mru_tag);
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        emit_mru_hit_branch(
            b,
            args.guest_addr,
            args.size,
            cur_tag,
            miss_blk,
            env.cold_mode,
        );
        let addend = b.use_var(mru_add);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        emit_mem_store(b, env.flags.mem, host_ptr, 0, args.val, args.size);
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(miss_blk);
    }
    let use_ro_tlb = plan.mru.is_none();
    let (entry_ptr, p_tag, p_hit) =
        emit_tlb_probe_with_ro(b, env, primary_off, args.guest_addr, args.size, use_ro_tlb);
    let p_hit_blk = b.create_block();
    if plan.mru.is_some() || env.cold_mode {
        b.set_cold_block(p_hit_blk);
    }
    let p_miss_blk = b.create_block();
    b.set_cold_block(p_miss_blk);
    b.ins().brif(p_hit, p_hit_blk, &[], p_miss_blk, &[]);

    b.switch_to_block(p_hit_blk);
    let p_add = b
        .ins()
        .load(env.ptr_ty, env.flags.tlb, entry_ptr, tlb_off::ADDEND as i32);
    if let Some(mru) = plan.mru {
        update_rw_mru(b, mru, plan.ro_mru, p_tag, p_add);
    }
    if !share_mru && let Some((tv, av)) = cache_vars {
        b.def_var(tv, p_tag);
        b.def_var(av, p_add);
    }
    let p_host = b.ins().iadd(guest_ptr, p_add);
    emit_mem_store(b, env.flags.mem, p_host, 0, args.val, args.size);
    b.ins().jump(done_blk, &[]);

    let after_primary = emit_huge_tlb_fallback(
        b,
        env,
        p_miss_blk,
        huge_off_for_tlb(primary_off),
        args.guest_addr,
        args.size,
        |b, h_tag, h_add| {
            if let Some(mru) = plan.mru {
                update_rw_mru(b, mru, plan.ro_mru, h_tag, h_add);
            }
            if !share_mru && let Some((tv, av)) = cache_vars {
                b.def_var(tv, h_tag);
                b.def_var(av, h_add);
            }
            let h_host = b.ins().iadd(guest_ptr, h_add);
            emit_mem_store(b, env.flags.mem, h_host, 0, args.val, args.size);
            b.ins().jump(done_blk, &[]);
        },
    );

    let helper_blk = if let Some(fb_off) = fallback_off {
        b.switch_to_block(after_primary);
        let (fb_ptr, _fb_tag, fb_hit) = emit_tlb_probe(b, env, fb_off, args.guest_addr, args.size);
        let fb_hit_blk = b.create_block();
        b.set_cold_block(fb_hit_blk);
        let slow_blk = b.create_block();
        b.set_cold_block(slow_blk);
        b.ins().brif(fb_hit, fb_hit_blk, &[], slow_blk, &[]);
        b.switch_to_block(fb_hit_blk);
        let fb_add = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, fb_ptr, tlb_off::ADDEND as i32);
        // Write-only fallback: do not promote into `mru_rw` or RW `cache_vars`.
        if let Some((mru_tag, _)) = plan.mru {
            if cache_vars.is_some() {
                let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
                b.def_var(mru_tag, inv);
            }
        } else {
            set_cache_invalid(b, env.ptr_ty, cache_vars, true);
        }
        let fb_host = b.ins().iadd(guest_ptr, fb_add);
        emit_mem_store(b, env.flags.mem, fb_host, 0, args.val, args.size);
        b.ins().jump(done_blk, &[]);
        slow_blk
    } else {
        after_primary
    };

    emit_store_slow_tail(
        b,
        env,
        SlowTail {
            slow_blk: helper_blk,
            done_blk,
            fault_blk: args.fault_blk,
            guest_addr: args.guest_addr,
            size: args.size,
            cache_vars: if share_mru { None } else { cache_vars },
            clear_addend: true,
            extra_inv_tag: None,
        },
        args.val,
        args.direct_smc_blk,
    );

    b.switch_to_block(done_blk);
    if let Some((tv, av)) = cache_vars {
        if let Some((mru_tag, mru_add)) = plan.mru {
            let cur_tag = b.use_var(mru_tag);
            let cur_add = b.use_var(mru_add);
            b.def_var(tv, cur_tag);
            b.def_var(av, cur_add);
        }
        record_cached(&mut env.tlb_cache, true, args.base_hint, args.size, tv, av);
        if env.mru_tlb.is_rw() {
            record_cached(&mut env.tlb_cache, false, args.base_hint, args.size, tv, av);
        }
    }
}

fn emit_store_slow_tail(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    tail: SlowTail,
    val: Value,
    direct_smc_blk: Option<ClifBlock>,
) {
    b.switch_to_block(tail.slow_blk);
    let sz = b.ins().iconst(types::I32, i64::from(tail.size));
    let status = env.call_helper::<{ helper_off::MEM_STORE }>(
        b,
        env.sigs.mem_store,
        &[env.ctx_ptr, tail.guest_addr, val, sz],
        types::I32,
    );
    emit_check_store_status(b, env, status, tail.fault_blk, direct_smc_blk);
    // Slow-path store may have broken CoW on a page; invalidate cached read/MRU state.
    env.mru_tlb.invalidate(b, env.ptr_ty);
    invalidate_cached_reads_in_block(b, &env.tlb_cache);
    set_cache_invalid(b, env.ptr_ty, tail.cache_vars, tail.clear_addend);
    if let Some(wtv) = tail.extra_inv_tag {
        let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
        b.def_var(wtv, inv);
    }
    b.ins().jump(tail.done_blk, &[]);
}

pub(crate) fn emit_tlb_probe(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    tlb_ctx_off: i32,
    guest_addr: Value,
    size: u8,
) -> (Value, Value, Value) {
    emit_tlb_probe_with_ro(b, env, tlb_ctx_off, guest_addr, size, false)
}

fn emit_tlb_probe_with_ro(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    tlb_ctx_off: i32,
    guest_addr: Value,
    size: u8,
    use_ro: bool,
) -> (Value, Value, Value) {
    let flags = if use_ro {
        env.flags.vm_ro
    } else {
        env.flags.vm
    };
    let tlb_base = b.ins().load(env.ptr_ty, flags, env.ctx_ptr, tlb_ctx_off);
    let shifted = b.ins().ushr_imm_s(guest_addr, 8);
    let stride_off = b.ins().band_imm_s(shifted, TLB_BYTE_OFFSET_MASK);
    let stride_ptr = cast_u64_to_ptr(b, stride_off, env.ptr_ty);
    let entry_ptr = b.ins().iadd(tlb_base, stride_ptr);
    let entry_tag = b
        .ins()
        .load(types::I64, env.flags.tlb, entry_ptr, tlb_off::TAG as i32);
    let (want_tag, hit) = emit_tag_range_hit(b, guest_addr, size, entry_tag);
    (entry_ptr, want_tag, hit)
}

pub(crate) use crate::tier2_mem_ext::{emit_div128, emit_store_ram_span};
pub(crate) use crate::tier2_mem_wide::{
    WideStoreTarget, emit_huge_tlb_fallback, emit_load_ram_pair, emit_store_ram_pair,
    emit_store_ram_quad, emit_wide_write_tlb_dispatch, huge_off_for_tlb,
};

pub(crate) use crate::tier2_mem_ext::emit_zero_cache_line;

/// Checks `STORE_STATUS_*` returned by `helper_mem_store` / `helper_space_store`.
pub(crate) fn emit_check_store_status(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    status: Value,
    fault_blk: ClifBlock,
    direct_smc_blk: Option<ClifBlock>,
) {
    let ok_blk = b.create_block();
    b.set_cold_block(ok_blk);
    let nz_blk = b.create_block();
    b.set_cold_block(nz_blk);
    let is_ok = b.ins().icmp_imm_s(IntCC::Equal, status, 0);
    b.ins().brif(is_ok, ok_blk, &[], nz_blk, &[]);
    b.switch_to_block(nz_blk);
    let is_smc = b
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(STORE_STATUS_SMC));
    if let Some(smc_exit) = direct_smc_blk {
        b.ins().brif(is_smc, smc_exit, &[], fault_blk, &[]);
    } else {
        let smc_blk = b.create_block();
        b.set_cold_block(smc_blk);
        b.ins().brif(is_smc, smc_blk, &[], fault_blk, &[]);
        b.switch_to_block(smc_blk);
        let smc_var = env.smc_var.expect("smc_var allocated for non-tail store");
        let one = b.ins().iconst(types::I32, 1);
        b.def_var(smc_var, one);
        b.ins().jump(ok_blk, &[]);
    }
    b.switch_to_block(ok_blk);
}
