// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inline 2-way set-associative indirect-branch target cache (`IBTC`) for Tier-2 `CallConv::Tail`
//! dispatch (`ret`, `br`, `blr`, `jmp *reg`, `call *reg`).
//!
//! Entries are keyed by full 64-bit guest PC and strictly scoped to a single [`IbtcDomain`]
//! (cache invalidation epoch, full decoder [`ContextState`], `MmuMode`, `intercept_mask`,
//! `callother_epoch`, and ISA `spec_digest`). Any domain change, cache invalidation/eviction/flush,
//! active breakpoint, or non-`Off` shadow mode clears or disables the table before entering JIT
//! code. Only Tier-2 (`CallConv::Tail`) entries are ever inserted; each target's own prologue
//! checks `icount_budget >= entry_budget` and returns `BudgetExhausted` with `ctx.next_pc` intact
//! when the slice runs short.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

#[cfg(any(feature = "cranelift", target_arch = "x86_64"))]
use core::mem::offset_of;
use core::mem::size_of;

use gndli_sleigh::ContextState;

/// Number of 2-way sets per `MmuMode` bank (`1024 * 2 * 16 B = 32 KiB` on 64-bit hosts).
pub(crate) const IBTC_SETS: usize = 1024;
/// Associativity per IBTC set (eliminates 2-target ping-pong collisions such as `qsort`
/// comparator vs `memcpy` PLT while keeping both ways inside one 32-byte half-cache-line).
pub(crate) const IBTC_WAYS: usize = 2;
/// Total slots per `MmuMode` bank (`IBTC_SETS * IBTC_WAYS`).
pub(crate) const IBTC_ENTRIES: usize = IBTC_SETS * IBTC_WAYS;
/// Bitmask `IBTC_SETS - 1`.
pub(crate) const IBTC_MASK: u64 = (IBTC_SETS as u64) - 1;
/// Number of 64-bit occupancy words tracking populated sets for `O(live)` bank resets.
const IBTC_OCC_WORDS: usize = IBTC_SETS / 64;
/// Right-shift used to mix higher guest PC bits into the low index bits (odd shift `11` fills the
/// low 2 bits for 4-byte-aligned ARM/AArch64/RISC-V code within a single instruction page).
pub(crate) const IBTC_HASH_SHIFT: u8 = 11;
/// Maximum number of resident per-`MmuMode` IBTC banks (`4 * 32 KiB = 128 KiB` max per cache).
const MAX_IBTC_BANKS: usize = 4;

/// One `guest_pc -> Tier-2 entry pointer` way slot read inline by JIT code.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct IbtcEntry {
    /// Guest virtual PC (or `u64::MAX` when empty; `u64::MAX` is never inserted).
    pub(crate) pc: u64,
    /// Raw executable entry address of a live Tier-2 `CallConv::Tail` block, or `0` when empty.
    pub(crate) entry: usize,
}

impl IbtcEntry {
    /// Empty sentinel slot that can never match a valid inserted guest PC.
    pub(crate) const EMPTY: Self = Self {
        pc: u64::MAX,
        entry: 0,
    };
}

#[cfg(any(feature = "cranelift", target_arch = "x86_64"))]
pub(crate) const IBTC_SET_SHIFT: u8 = (size_of::<IbtcEntry>() * IBTC_WAYS).trailing_zeros() as u8;
#[cfg(any(feature = "cranelift", target_arch = "x86_64"))]
pub(crate) const IBTC_ENTRY_PTR_OFF: i32 = offset_of!(IbtcEntry, entry) as i32;
#[cfg(any(feature = "cranelift", target_arch = "x86_64"))]
pub(crate) const IBTC_WAY1_PC_OFF: i32 = size_of::<IbtcEntry>() as i32;
#[cfg(any(feature = "cranelift", target_arch = "x86_64"))]
pub(crate) const IBTC_WAY1_PTR_OFF: i32 =
    (size_of::<IbtcEntry>() + offset_of!(IbtcEntry, entry)) as i32;

const _ASSERT_IBTC_LAYOUT: () = {
    assert!(IBTC_SETS.is_power_of_two());
    assert!(IBTC_SETS.is_multiple_of(64));
    assert!(IBTC_WAYS == 2);
    assert!(size_of::<IbtcEntry>().is_power_of_two());
};

/// Execution domain under which cached [`IbtcEntry`] pointers remain valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IbtcDomain {
    pub(crate) cache_epoch: u64,
    pub(crate) ctx: ContextState,
    pub(crate) mmu_mode: u8,
    pub(crate) intercept_mask: u16,
    pub(crate) callother_epoch: u32,
    pub(crate) spec_digest: [u8; 32],
}

#[inline]
const fn ibtc_index(pc: u64) -> usize {
    ((pc ^ (pc >> IBTC_HASH_SHIFT)) & IBTC_MASK) as usize
}

/// Preserved `ctx.words[0]` and backing table pointer returned when staying warm across transient
/// ARM/Thumb `IT` states.
pub(crate) struct PreservedIbtc {
    pub(crate) ctx_w0: u32,
    pub(crate) ptr: *const IbtcEntry,
}

struct IbtcBank {
    entries: Box<[IbtcEntry]>,
    occ: [u64; IBTC_OCC_WORDS],
    domain: Option<IbtcDomain>,
    last_used: u64,
}

impl IbtcBank {
    fn new(domain: IbtcDomain, last_used: u64) -> Self {
        Self {
            entries: vec![IbtcEntry::EMPTY; IBTC_ENTRIES].into_boxed_slice(),
            occ: [0; IBTC_OCC_WORDS],
            domain: Some(domain),
            last_used,
        }
    }

    fn clear_entries(&mut self) {
        for (w, word) in self.occ.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let base = ((w << 6) | bit) * IBTC_WAYS;
                self.entries[base] = IbtcEntry::EMPTY;
                self.entries[base + 1] = IbtcEntry::EMPTY;
            }
            *word = 0;
        }
    }
}

/// Lazily allocated 2-way set-associative indirect-branch target cache partitioned across up to
/// [`MAX_IBTC_BANKS`] active `MmuMode`s, owned by [`crate::JitEngine`].
#[derive(Default)]
pub(crate) struct IndirectBranchCache {
    banks: Vec<IbtcBank>,
    active: Option<usize>,
    tick: u64,
}

impl IndirectBranchCache {
    /// Creates an empty cache without allocating backing storage until the first insert.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            banks: Vec::new(),
            active: None,
            tick: 0,
        }
    }

    /// Selects the bank for `domain.mmu_mode`, clearing it only when its [`IbtcDomain`] changed
    /// (including any invalidation/flush epoch bump) or when reusing an LRU bank.
    #[inline]
    pub(crate) fn sync_domain(&mut self, domain: IbtcDomain) {
        if let Some(idx) = self.active
            && self.banks[idx].domain.as_ref() == Some(&domain)
        {
            return;
        }
        self.sync_domain_slow(domain);
    }

    #[cold]
    #[inline(never)]
    fn sync_domain_slow(&mut self, domain: IbtcDomain) {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(idx) = self.banks.iter().position(|b| {
            b.domain
                .as_ref()
                .is_some_and(|d| d.mmu_mode == domain.mmu_mode)
        }) {
            let bank = &mut self.banks[idx];
            if bank.domain.as_ref() != Some(&domain) {
                bank.clear_entries();
                bank.domain = Some(domain);
            }
            bank.last_used = now;
            self.active = Some(idx);
            return;
        }
        if let Some(idx) = self.banks.iter().position(|b| b.domain.is_none()) {
            let bank = &mut self.banks[idx];
            bank.clear_entries();
            bank.domain = Some(domain);
            bank.last_used = now;
            self.active = Some(idx);
            return;
        }
        if self.banks.len() < MAX_IBTC_BANKS {
            let idx = self.banks.len();
            self.banks.push(IbtcBank::new(domain, now));
            self.active = Some(idx);
            return;
        }
        let mut victim = 0usize;
        let mut oldest = now.wrapping_sub(self.banks[0].last_used);
        for (i, b) in self.banks.iter().enumerate().skip(1) {
            let age = now.wrapping_sub(b.last_used);
            if age > oldest {
                oldest = age;
                victim = i;
            }
        }
        let bank = &mut self.banks[victim];
        bank.clear_entries();
        bank.domain = Some(domain);
        bank.last_used = now;
        self.active = Some(victim);
    }

    /// Returns the raw table pointer for the bank currently synchronized to `domain`, or null.
    #[inline]
    pub(crate) fn ptr_for_domain(&self, domain: &IbtcDomain) -> *const IbtcEntry {
        for bank in &self.banks {
            if bank.domain.as_ref() == Some(domain) {
                return bank.entries.as_ptr();
            }
        }
        core::ptr::null()
    }

    /// Returns the cached domain's `ctx.words[0]` and table pointer for `domain.mmu_mode` when
    /// every non-`words[0]` field matches `domain`, allowing callers to keep the table warm across
    /// transient ARM/Thumb `IT` states.
    #[inline]
    pub(crate) fn preserved_ctx0_if_compatible(
        &self,
        domain: &IbtcDomain,
    ) -> Option<PreservedIbtc> {
        for bank in &self.banks {
            let Some(cur) = bank.domain.as_ref() else {
                continue;
            };
            if cur.cache_epoch == domain.cache_epoch
                && cur.mmu_mode == domain.mmu_mode
                && cur.intercept_mask == domain.intercept_mask
                && cur.callother_epoch == domain.callother_epoch
                && cur.spec_digest == domain.spec_digest
                && cur.ctx.words[1..] == domain.ctx.words[1..]
            {
                return Some(PreservedIbtc {
                    ctx_w0: cur.ctx.words[0],
                    ptr: bank.entries.as_ptr(),
                });
            }
        }
        None
    }

    /// Lazily clears all resident banks (entries are zeroed on their next `sync_domain`).
    #[inline]
    pub(crate) fn clear(&mut self) {
        for bank in &mut self.banks {
            bank.domain = None;
        }
        self.active = None;
    }

    /// Evicts any slot targeting `old_rx` at `pc` across all resident banks (used on `T1 -> T2`
    /// promotion/replacement so retired slot addresses can never be reached without wiping the
    /// remaining entries).
    #[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
    #[inline]
    pub(crate) fn evict_rx(&mut self, pc: u64, old_rx: usize) {
        if self.banks.is_empty() || pc == u64::MAX || old_rx == 0 {
            return;
        }
        let base = ibtc_index(pc) * IBTC_WAYS;
        for bank in &mut self.banks {
            if bank.entries[base + 1].entry == old_rx {
                bank.entries[base + 1] = IbtcEntry::EMPTY;
            }
            if bank.entries[base].entry == old_rx {
                bank.entries[base] = bank.entries[base + 1];
                bank.entries[base + 1] = IbtcEntry::EMPTY;
            }
        }
    }

    /// Records a live entry pointer for `pc` in the active bank (must follow `sync_domain`),
    /// promoting hits/insertions to way 0 (MRU) and retaining the previous way 0 in way 1.
    #[inline]
    pub(crate) fn insert(&mut self, pc: u64, entry: usize) {
        if pc == u64::MAX || entry == 0 {
            return;
        }
        let Some(idx) = self.active else {
            return;
        };
        let set = ibtc_index(pc);
        let base = set * IBTC_WAYS;
        let bank = &mut self.banks[idx];
        if bank.entries[base].pc == pc {
            bank.entries[base].entry = entry;
        } else {
            bank.entries[base + 1] = bank.entries[base];
            bank.entries[base] = IbtcEntry { pc, entry };
        }
        bank.occ[set >> 6] |= 1u64 << (set & 63);
    }

    /// Returns the raw table pointer for the active bank, or null when no bank is active.
    #[inline]
    pub(crate) fn as_ptr(&self) -> *const IbtcEntry {
        match self.active {
            Some(idx) => self.banks[idx].entries.as_ptr(),
            None => core::ptr::null(),
        }
    }
}

/// `icount_budget` back to `JitContext` once on external exit (`J4` single-counter scheme).
#[cfg(feature = "cranelift")]
pub(crate) fn emit_commit_counts(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    retired_in_node: u64,
) -> cranelift_codegen::ir::Value {
    use cranelift_codegen::ir::{InstBuilder, types};

    use crate::abi::ctx_off;

    let cur_budget = b.use_var(env.budget_var);
    let new_budget = if retired_in_node == 0 {
        cur_budget
    } else {
        b.ins().iadd_imm_s(cur_budget, -(retired_in_node as i64))
    };
    let orig_budget = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::ICOUNT_BUDGET as i32,
    );
    let old_exec = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::INSNS_EXECUTED as i32,
    );
    let delta = b.ins().isub(orig_budget, new_budget);
    let new_exec = b.ins().iadd(old_exec, delta);
    b.ins().store(
        env.flags.vm,
        new_exec,
        env.ctx_ptr,
        ctx_off::INSNS_EXECUTED as i32,
    );
    b.ins().store(
        env.flags.vm,
        new_budget,
        env.ctx_ptr,
        ctx_off::ICOUNT_BUDGET as i32,
    );
    new_budget
}

/// Emits the shared cold exit tail `(pc: I64, ctx_w0: I32, reason: I32, new_budget: I64)` that
/// commits `icount_budget`/`insns_executed`, writes exit metadata, and returns `reason`.
#[cfg(feature = "cranelift")]
pub(crate) fn finalize_shared_tail_block(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
) {
    use cranelift_codegen::ir::{InstBuilder, types};

    use crate::abi::ctx_off;

    let Some(tail_blk) = env.shared_tail_blk else {
        return;
    };
    b.switch_to_block(tail_blk);
    let params = b.block_params(tail_blk);
    let (pc_val, ctx_w0, code, new_budget) = (params[0], params[1], params[2], params[3]);
    let orig_budget = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::ICOUNT_BUDGET as i32,
    );
    let old_exec = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::INSNS_EXECUTED as i32,
    );
    let delta = b.ins().isub(orig_budget, new_budget);
    let new_exec = b.ins().iadd(old_exec, delta);
    b.ins().store(
        env.flags.vm,
        new_exec,
        env.ctx_ptr,
        ctx_off::INSNS_EXECUTED as i32,
    );
    b.ins().store(
        env.flags.vm,
        new_budget,
        env.ctx_ptr,
        ctx_off::ICOUNT_BUDGET as i32,
    );
    b.ins()
        .store(env.flags.vm, pc_val, env.ctx_ptr, ctx_off::NEXT_PC as i32);
    b.ins().store(
        env.flags.vm,
        ctx_w0,
        env.ctx_ptr,
        ctx_off::NEXT_CTX_W0 as i32,
    );
    b.ins()
        .store(env.flags.vm, code, env.ctx_ptr, ctx_off::EXIT_REASON as i32);
    b.ins().return_(&[code]);
}

/// Emits a terminating exit with constant `next_pc` and `reason`, flushing pinned buckets and
/// lazy-deferred flags (via `lazy_snap`, typically `&env.lazy`).
#[cfg(feature = "cranelift")]
pub(crate) fn emit_const_exit(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    lazy_snap: &crate::tier2_lazy::LazyFlags,
    next_pc: u64,
    next_ctx_w0: u32,
    reason: crate::abi::JitExitReason,
    retired_in_node: u64,
) {
    use cranelift_codegen::ir::{BlockArg, InstBuilder, types};

    use crate::abi::ctx_off;

    env.flush_pinned(b);
    env.flush_shadow(b);
    if let Some(tail_blk) = env.shared_tail_blk {
        if !lazy_snap.is_empty() {
            let rp = env.load_regs_ptr(b);
            lazy_snap.flush_to_mem(b, rp, env.flags.regs);
        }
        let pc_val = b.ins().iconst(types::I64, next_pc as i64);
        let ctx_w0 = b.ins().iconst(types::I32, i64::from(next_ctx_w0));
        let code = b.ins().iconst(types::I32, reason as i64);
        let cur_budget = b.use_var(env.budget_var);
        let new_budget = if retired_in_node == 0 {
            cur_budget
        } else {
            b.ins().iadd_imm_s(cur_budget, -(retired_in_node as i64))
        };
        b.ins().jump(
            tail_blk,
            &[
                BlockArg::Value(pc_val),
                BlockArg::Value(ctx_w0),
                BlockArg::Value(code),
                BlockArg::Value(new_budget),
            ],
        );
        return;
    }
    if !lazy_snap.is_empty() {
        let rp = env.load_regs_ptr(b);
        lazy_snap.flush_to_mem(b, rp, env.flags.regs);
    }
    let _rem = emit_commit_counts(b, env, retired_in_node);
    let pc_val = b.ins().iconst(types::I64, next_pc as i64);
    let ctx_w0 = b.ins().iconst(types::I32, i64::from(next_ctx_w0));
    let code = b.ins().iconst(types::I32, reason as i64);
    b.ins()
        .store(env.flags.vm, pc_val, env.ctx_ptr, ctx_off::NEXT_PC as i32);
    b.ins().store(
        env.flags.vm,
        ctx_w0,
        env.ctx_ptr,
        ctx_off::NEXT_CTX_W0 as i32,
    );
    b.ins()
        .store(env.flags.vm, code, env.ctx_ptr, ctx_off::EXIT_REASON as i32);
    b.ins().return_(&[code]);
}

/// Emits a guard exiting with `JitExitReason::Smc` when `env.smc_var` is non-zero.
#[cfg(feature = "cranelift")]
pub(crate) fn emit_smc_guard(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    next_pc: u64,
    next_ctx_w0: u32,
    retired_in_node: u64,
) {
    use cranelift_codegen::ir::InstBuilder;
    use cranelift_codegen::ir::condcodes::IntCC;

    use crate::abi::JitExitReason;

    let Some(smc_var) = env.smc_var else {
        return;
    };
    let smc = b.use_var(smc_var);
    let is_smc = b.ins().icmp_imm_s(IntCC::NotEqual, smc, 0);
    let smc_blk = b.create_block();
    b.set_cold_block(smc_blk);
    let cont_blk = b.create_block();
    b.ins().brif(is_smc, smc_blk, &[], cont_blk, &[]);
    b.switch_to_block(smc_blk);
    emit_const_exit(
        b,
        env,
        &env.lazy,
        next_pc,
        next_ctx_w0,
        JitExitReason::Smc,
        retired_in_node,
    );
    b.switch_to_block(cont_blk);
}

/// Emits a dynamic/indirect exit (`BranchInd` / `CallInd` / `Return`), respecting `smc_var` when
/// `check_smc` is `true` and tail-calling through the inline IBTC when eligible.
#[cfg(feature = "cranelift")]
pub(crate) fn emit_dyn_exit_respecting_smc(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    pc_val: cranelift_codegen::ir::Value,
    next_ctx_w0: u32,
    retired_in_node: u64,
    check_smc: bool,
) {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::{InstBuilder, types};

    use crate::abi::{JitExitReason, ctx_off, shadow_frame_off};

    env.flush_pinned(b);
    env.flush_shadow(b);
    if !env.lazy.is_empty() {
        let rp = env.load_regs_ptr(b);
        env.lazy.flush_to_mem(b, rp, env.flags.regs);
    }
    let new_budget = emit_commit_counts(b, env, retired_in_node);
    b.ins()
        .store(env.flags.vm, pc_val, env.ctx_ptr, ctx_off::NEXT_PC as i32);
    let ctx_w0 = b.ins().iconst(types::I32, i64::from(next_ctx_w0));
    b.ins().store(
        env.flags.vm,
        ctx_w0,
        env.ctx_ptr,
        ctx_off::NEXT_CTX_W0 as i32,
    );

    if env.shadow.is_none()
        && let Some(stubs) = &env.chain_stubs
    {
        if check_smc && let Some(smc_var) = env.smc_var {
            let smc = b.use_var(smc_var);
            let is_smc = b.ins().icmp_imm_s(IntCC::NotEqual, smc, 0);
            let smc_blk = b.create_block();
            b.set_cold_block(smc_blk);
            let clean_blk = b.create_block();
            b.ins().brif(is_smc, smc_blk, &[], clean_blk, &[]);
            b.switch_to_block(smc_blk);
            let smc_code = b.ins().iconst(types::I32, JitExitReason::Smc as i64);
            b.ins().store(
                env.flags.vm,
                smc_code,
                env.ctx_ptr,
                ctx_off::EXIT_REASON as i32,
            );
            b.ins().return_(&[smc_code]);
            b.switch_to_block(clean_blk);
        }

        let zero_b = b.ins().icmp_imm_s(IntCC::Equal, new_budget, 0);
        let bud_blk = b.create_block();
        b.set_cold_block(bud_blk);
        let probe_blk = b.create_block();
        b.ins().brif(zero_b, bud_blk, &[], probe_blk, &[]);

        b.switch_to_block(bud_blk);
        let bud_code = b
            .ins()
            .iconst(types::I32, JitExitReason::BudgetExhausted as i64);
        b.ins().store(
            env.flags.vm,
            bud_code,
            env.ctx_ptr,
            ctx_off::EXIT_REASON as i32,
        );
        b.ins().return_(&[bud_code]);

        b.switch_to_block(probe_blk);
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        let cur_ibtc_ctx = b.ins().load(
            types::I32,
            env.flags.vm_ro,
            env.ctx_ptr,
            shadow_frame_off::IBTC_CTX_W0 as i32,
        );
        let ctx_ok = b
            .ins()
            .icmp_imm_s(IntCC::Equal, cur_ibtc_ctx, i64::from(next_ctx_w0));
        let ptr_blk = b.create_block();
        b.ins().brif(ctx_ok, ptr_blk, &[], miss_blk, &[]);
        b.switch_to_block(ptr_blk);
        let ibtc_ptr = b.ins().load(
            env.ptr_ty,
            env.flags.vm_ro,
            env.ctx_ptr,
            shadow_frame_off::IBTC_PTR as i32,
        );
        let is_null = b.ins().icmp_imm_s(IntCC::Equal, ibtc_ptr, 0);
        let lookup_blk = b.create_block();
        b.ins().brif(is_null, miss_blk, &[], lookup_blk, &[]);

        b.switch_to_block(lookup_blk);
        let shifted = b.ins().ushr_imm_s(pc_val, i64::from(IBTC_HASH_SHIFT));
        let mixed = b.ins().bxor(pc_val, shifted);
        let idx = b.ins().band_imm_s(mixed, IBTC_MASK as i64);
        let off64 = b.ins().ishl_imm_s(idx, i64::from(IBTC_SET_SHIFT));
        let off = if env.ptr_ty == types::I64 {
            off64
        } else {
            b.ins().ireduce(env.ptr_ty, off64)
        };
        let slot_ptr = b.ins().iadd(ibtc_ptr, off);
        let slot_pc = b.ins().load(types::I64, env.flags.tlb, slot_ptr, 0);
        let hit0 = b.ins().icmp(IntCC::Equal, slot_pc, pc_val);
        let hit0_blk = b.create_block();
        let way1_blk = b.create_block();
        b.set_cold_block(way1_blk);
        let check_blk = b.create_block();
        b.append_block_param(check_blk, env.ptr_ty);
        b.ins().brif(hit0, hit0_blk, &[], way1_blk, &[]);

        b.switch_to_block(hit0_blk);
        let entry0 = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, slot_ptr, IBTC_ENTRY_PTR_OFF);
        b.ins()
            .jump(check_blk, &[cranelift_codegen::ir::BlockArg::Value(entry0)]);

        b.switch_to_block(way1_blk);
        let pc1 = b
            .ins()
            .load(types::I64, env.flags.tlb, slot_ptr, IBTC_WAY1_PC_OFF);
        let hit1 = b.ins().icmp(IntCC::Equal, pc1, pc_val);
        let hit1_blk = b.create_block();
        b.set_cold_block(hit1_blk);
        b.ins().brif(hit1, hit1_blk, &[], miss_blk, &[]);
        b.switch_to_block(hit1_blk);
        let entry1 = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, slot_ptr, IBTC_WAY1_PTR_OFF);
        b.ins()
            .jump(check_blk, &[cranelift_codegen::ir::BlockArg::Value(entry1)]);

        b.switch_to_block(check_blk);
        let slot_entry = b.block_params(check_blk)[0];
        // Reject empty sentinel (`entry == 0`, e.g. indirect branch targeting `u64::MAX` while a
        // slot is still `IbtcEntry::EMPTY`) so JIT code never tail-calls address `0`.
        let entry_zero = b.ins().icmp_imm_s(IntCC::Equal, slot_entry, 0);
        let call_blk = b.create_block();
        b.ins().brif(entry_zero, miss_blk, &[], call_blk, &[]);
        b.switch_to_block(call_blk);
        b.ins()
            .return_call_indirect(stubs.tail_sig, slot_entry, &[env.ctx_ptr]);

        b.switch_to_block(miss_blk);
        let ok_code = b.ins().iconst(types::I32, JitExitReason::NextBlock as i64);
        b.ins().store(
            env.flags.vm,
            ok_code,
            env.ctx_ptr,
            ctx_off::EXIT_REASON as i32,
        );
        b.ins().return_(&[ok_code]);
        return;
    }

    let code = if check_smc && let Some(smc_var) = env.smc_var {
        let smc = b.use_var(smc_var);
        let is_smc = b.ins().icmp_imm_s(IntCC::NotEqual, smc, 0);
        let smc_code = b.ins().iconst(types::I32, JitExitReason::Smc as i64);
        let ok_code = b.ins().iconst(types::I32, JitExitReason::NextBlock as i64);
        b.ins().select(is_smc, smc_code, ok_code)
    } else {
        b.ins().iconst(types::I32, JitExitReason::NextBlock as i64)
    };
    b.ins()
        .store(env.flags.vm, code, env.ctx_ptr, ctx_off::EXIT_REASON as i32);
    b.ins().return_(&[code]);
}

/// Emits an ARM/Thumb interworking indirect exit updating `TMode` from `tmode_val != 0`, clearing
/// bit 0 of `pc_val` and any transient IT state (via `base_ctx_w0`), and tail-calling through the
/// inline IBTC when the target context matches `IBTC_CTX_W0`.
#[cfg(feature = "cranelift")]
// HYGIENE: internal Cranelift lowering helper takes direct SSA values and bit masks without boxing
#[expect(clippy::too_many_arguments)]
pub(crate) fn emit_arm_dyn_exit_respecting_smc(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    pc_val: cranelift_codegen::ir::Value,
    tmode_val: cranelift_codegen::ir::Value,
    tmode_bit: u32,
    base_ctx_w0: u32,
    retired_in_node: u64,
    check_smc: bool,
) {
    use cranelift_codegen::ir::InstBuilder;
    use cranelift_codegen::ir::condcodes::IntCC;

    let clean_pc = b.ins().band_imm_s(pc_val, (env.addr_mask & !1u64) as i64);
    let is_thumb = b.ins().icmp_imm_s(IntCC::NotEqual, tmode_val, 0);
    let base_thumb = (base_ctx_w0 & tmode_bit) != 0;
    let same_mode = if base_thumb {
        is_thumb
    } else {
        b.ins().icmp_imm_s(IntCC::Equal, tmode_val, 0)
    };
    let same_blk = b.create_block();
    let flip_blk = b.create_block();
    b.set_cold_block(flip_blk);
    b.ins().brif(same_mode, same_blk, &[], flip_blk, &[]);
    b.switch_to_block(same_blk);
    emit_dyn_exit_respecting_smc(b, env, clean_pc, base_ctx_w0, retired_in_node, check_smc);
    b.switch_to_block(flip_blk);
    let flipped = base_ctx_w0 ^ tmode_bit;
    emit_dyn_exit_respecting_smc(b, env, clean_pc, flipped, retired_in_node, check_smc);
}
