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
use crate::l1::{arm_excl_load_info, is_arm_excl_store_mnem};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::l1::{arm_excl_store_match, is_callother_named, reg_overlaps_u32};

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

/// Cold direct-chainable exit entry queued during Tier-1 `x86_64` compilation.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct ColdDirectX64 {
    pub(crate) label: X64Label,
    pub(crate) target_pc: u64,
    pub(crate) ctx_w0: u32,
    pub(crate) retired: u32,
    pub(crate) check_smc: bool,
    pub(crate) ras_call: Option<(u64, u32)>,
}

/// Metadata for an ARM/Thumb-2 IT-predicated `strex.<cc>` bailout/fault recovery site inside a
/// single-vCPU paired `ldrex*` .. `it <cc>; strex.<cc>` Tier-1 block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ArmExclExit {
    pub(crate) ld_pc: u64,
    pub(crate) rn_offset: u64,
    pub(crate) addr_delta: u32,
    pub(crate) it_ctx_w0: u32,
}

/// Reusable scratch buffers owned by [`crate::JitEngine`] to eliminate per-block heap
/// allocations across cold Tier-1 compilations.
#[derive(Default)]
pub(crate) struct Tier1Scratch {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) insts: Vec<Arc<DecodedInst>>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) resolved_pages: Vec<crate::code_paging::ResolvedCodePage>,
    pub(crate) a64_excl_exits: FastMap<(u8, u64), A64ExclEarlyExit>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) a64_excl_tmp: Vec<A64ExclEarlyExit>,
    pub(crate) arm_excl_exits: FastMap<(u8, u64), ArmExclExit>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) arm_it_strex_tmp: Vec<(usize, ArmExclExit)>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) asm: X64Asm,
    #[cfg(target_arch = "x86_64")]
    pub(crate) op_labels: Vec<X64Label>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) op_is_target: Vec<bool>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) cold_direct: Vec<ColdDirectX64>,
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
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) prelink_rx: Vec<Option<usize>>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) prelink_targets: Vec<Option<(crate::abi::BlockKey, crate::runtime::ChainKey)>>,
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

    /// Arms `emu.cpu_mut().exclusive` and restores the Thumb-2 `IT` context bits when a
    /// `JitExitReason::BailoutToInterp` fired on a skipped `it <cc>; strex.<cc>` inside a paired
    /// single-vCPU ARM exclusive block.
    pub(crate) fn try_arm_arm_excl_exit(
        &self,
        emu: &mut Emulator,
        isa: &IsaInfo,
        mmu_mode: u8,
        default_space: AddressSpaceId,
        next_pc: u64,
        base_ctx: ContextState,
    ) -> bool {
        if !matches!(
            isa.arch,
            gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
        ) {
            return false;
        }
        let Some(&site) = self.arm_excl_exits.get(&(mmu_mode, next_pc)) else {
            return false;
        };
        let mut it_ctx = base_ctx;
        it_ctx.words[0] = site.it_ctx_w0;
        let Ok(st_dec) = emu.decode_at_shared(Address::new(default_space, next_pc), it_ctx) else {
            return false;
        };
        if !is_arm_excl_store_mnem(&st_dec.mnemonic, true) {
            return false;
        }
        let Ok(ld_dec) = emu.decode_at_shared(Address::new(default_space, site.ld_pc), base_ctx)
        else {
            return false;
        };
        let Some((rn_off, imm, _load_bytes)) = arm_excl_load_info(&ld_dec, isa) else {
            return false;
        };
        if rn_off != site.rn_offset || imm != site.addr_delta {
            return false;
        }
        let mut raw = [0u8; 4];
        emu.cpu()
            .reg_file
            .read_raw(isa.register_space, site.rn_offset, &mut raw);
        let addr = u64::from(u32::from_le_bytes(raw).wrapping_add(site.addr_delta));
        emu.cpu_mut().exclusive.reserve(default_space, addr, 8);
        emu.set_context(it_ctx);
        true
    }

    /// Restores Thumb-2 `IT` context bits on `JitExitReason::Fault` inside a paired `strex.<cc>`
    /// (without re-arming `exclusive`, since `hasExclusiveAccess` already cleared it before the
    /// faulting store in Tier-0).
    pub(crate) fn try_restore_arm_excl_fault_ctx(
        &self,
        emu: &mut Emulator,
        isa: &IsaInfo,
        mmu_mode: u8,
        default_space: AddressSpaceId,
        next_pc: u64,
        base_ctx: ContextState,
    ) {
        if !matches!(
            isa.arch,
            gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
        ) {
            return;
        }
        let Some(&site) = self.arm_excl_exits.get(&(mmu_mode, next_pc)) else {
            return;
        };
        let mut it_ctx = base_ctx;
        it_ctx.words[0] = site.it_ctx_w0;
        if let Ok(st_dec) = emu.decode_at_shared(Address::new(default_space, next_pc), it_ctx)
            && is_arm_excl_store_mnem(&st_dec.mnemonic, true)
        {
            emu.set_context(it_ctx);
        }
    }

    /// Scans `self.insts` for single-vCPU ARM/Thumb-2 paired `ldrex*` .. `[it <cc>;] strex*`
    /// sequences, cloning and rewriting only paired instructions in `self.insts` (never mutating
    /// `Emulator`'s shared decode cache). Returns `true` if any sequence was rewritten.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn rewrite_paired_arm_excl(
        &mut self,
        entry_ctx: ContextState,
        isa: &IsaInfo,
    ) -> bool {
        self.arm_it_strex_tmp.clear();
        if !matches!(
            isa.arch,
            gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
        ) {
            return false;
        }
        let n = self.insts.len();
        let mut rewritten = false;
        let mut i = 0usize;
        while i + 1 < n {
            let Some((rn_off, imm, load_bytes)) = arm_excl_load_info(&self.insts[i], isa) else {
                i += 1;
                continue;
            };
            if self.insts[i].next_context != entry_ctx {
                i += 1;
                continue;
            }
            let max_j = (i + 12).min(n - 1);
            let mut found: Option<(usize, bool, Option<usize>, usize, usize)> = None;
            let mut j = i + 1;
            while j <= max_j {
                let d = &self.insts[j];
                if d.mnemonic.eq_ignore_ascii_case("it") && j < max_j {
                    let st = &self.insts[j + 1];
                    if is_pure_arm_it(d, isa, entry_ctx)
                        && st.next_context == entry_ctx
                        && let Some((it_cb, has_ex, fail_cb)) =
                            arm_excl_store_match(st, isa, rn_off, imm, load_bytes, true)
                    {
                        found = Some((j + 1, true, it_cb, has_ex, fail_cb));
                    }
                    break;
                }
                if d.next_context == entry_ctx
                    && let Some((it_cb, has_ex, fail_cb)) =
                        arm_excl_store_match(d, isa, rn_off, imm, load_bytes, false)
                {
                    found = Some((j, false, it_cb, has_ex, fail_cb));
                    break;
                }
                if !is_pure_arm_excl_intervening(d, isa, entry_ctx, rn_off) {
                    break;
                }
                j += 1;
            }
            let Some((st_idx, is_it_pred, _it_cb, has_ex_idx, fail_cb_idx)) = found else {
                i += 1;
                continue;
            };
            // Clone & rewrite `ldrex*`: drop `ExclusiveAccess`, rename mnemonic so `pcode_opt`
            // lowers the scalar `Load`.
            let mut ld_clone = (*self.insts[i]).clone();
            ld_clone
                .ops
                .retain(|op| !is_callother_named(op, isa, "ExclusiveAccess"));
            ld_clone.mnemonic = "_jit_arm_ldrex".to_string();
            let ld_pc = ld_clone.addr.offset;
            self.insts[i] = Arc::new(ld_clone);

            if is_it_pred {
                let it_idx = st_idx - 1;
                let it_ctx_w0 = self.insts[it_idx].next_context.words[0];
                let mut it_clone = (*self.insts[it_idx]).clone();
                it_clone.ops.clear();
                it_clone.next_context = entry_ctx;
                self.insts[it_idx] = Arc::new(it_clone);
                self.arm_it_strex_tmp.push((
                    st_idx,
                    ArmExclExit {
                        ld_pc,
                        rn_offset: rn_off,
                        addr_delta: imm,
                        it_ctx_w0,
                    },
                ));
            }

            // Clone & rewrite `strex*`: replace `hasExclusiveAccess` with `Copy(_, 1)` and drop
            // the dead exclusive-failure `CBranch`.
            let mut st_clone = (*self.insts[st_idx]).clone();
            if let Some(out_vn) = st_clone.ops[has_ex_idx].output {
                st_clone.ops[has_ex_idx] = gndli_sleigh::PcodeInst {
                    op: gndli_sleigh::PcodeOp::Copy,
                    output: Some(out_vn),
                    inputs: vec![gndli_core::Varnode {
                        space: isa.const_space,
                        offset: 1,
                        size: out_vn.size,
                    }],
                    target_space: None,
                    user_op: None,
                };
            }
            let _removed = st_clone.ops.remove(fail_cb_idx);
            self.insts[st_idx] = Arc::new(st_clone);

            rewritten = true;
            i = st_idx + 1;
        }
        rewritten
    }

    /// Converts the leading IT-skip `CBranch` of each paired `it <cc>; strex.<cc>` in `opt` into
    /// `OptOp::BailIfNonZero`, returning `false` (fail closed) if the lowered structure did not
    /// preserve the expected single intra-op skip branch.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn patch_arm_it_strex_opt(
        &mut self,
        mmu_mode: u8,
        opt: &mut crate::pcode_opt::OptBlock,
    ) -> bool {
        if self.arm_it_strex_tmp.is_empty() {
            return true;
        }
        for &(st_idx, site) in &self.arm_it_strex_tmp {
            let Some(inst) = opt.insts.get_mut(st_idx) else {
                return false;
            };
            let crate::pcode_opt::OptInstKind::Ops { ops, .. } = &mut inst.kind else {
                return false;
            };
            let mut cb_pos: Option<usize> = None;
            let mut cb_cond: Option<crate::pcode_opt::OptOperand> = None;
            for (idx, op) in ops.iter().enumerate() {
                if let crate::pcode_opt::OptOp::CBranch {
                    cond,
                    target: crate::pcode_opt::BranchTarget::IntraOp(_),
                } = *op
                {
                    if cb_pos.is_some() {
                        return false;
                    }
                    cb_pos = Some(idx);
                    cb_cond = Some(cond);
                }
            }
            let (Some(pos), Some(cond)) = (cb_pos, cb_cond) else {
                return false;
            };
            ops[pos] = crate::pcode_opt::OptOp::BailIfNonZero { cond };
            self.arm_excl_exits.insert((mmu_mode, inst.pc), site);
        }
        true
    }
}

/// 4-slot intra-block `x86_64` value cache holding hot guest `Reg` (write-through) and `Unique`
/// (write-back within straight-line non-span instructions) slots in host registers
/// `Rbx`, `R15` (callee-saved across helper calls) and `R10`, `R11` (caller-saved).
///
/// When `pinned_abi.is_active()`, `Rbx` and `R15` permanently hold `g0` and `g1` across chained
/// `CallConv::Tail` edges (zero memory ops), `[rsp + PIN_STACK_OFFS[0..3]]` back `g2..g4`, and
/// `R10`/`R11` serve as the dynamic 2-slot cache for `g2..g4`, non-ABI registers, and `Unique`s.
#[cfg(target_arch = "x86_64")]
pub(crate) struct RegValCache {
    slots: [CacheSlot; 4],
    clock: u32,
    pinned_abi: crate::pinned_abi::PinnedGprAbi,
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
    pub(crate) const fn with_pinned_abi(pinned_abi: crate::pinned_abi::PinnedGprAbi) -> Self {
        Self {
            slots: [CacheSlot::EMPTY; 4],
            clock: 0,
            pinned_abi,
        }
    }

    #[inline]
    pub(crate) const fn pinned_abi(&self) -> crate::pinned_abi::PinnedGprAbi {
        self.pinned_abi
    }

    #[inline]
    const fn dyn_start(&self) -> usize {
        if self.pinned_abi.is_active() { 2 } else { 0 }
    }

    #[inline]
    fn backing_mem(&self, space: CacheSpace, offset: u32, size: u8) -> (Reg, i32) {
        if space == CacheSpace::Unique {
            return (Reg::R14, offset as i32);
        }
        if let Some((slot_idx, lane_off)) = self.pinned_abi.find_containing_slot(offset, size)
            && slot_idx >= 2
        {
            return (
                Reg::Rsp,
                crate::tier1_x86::PIN_STACK_OFFS[slot_idx - 2] + i32::from(lane_off),
            );
        }
        (Reg::R13, offset as i32)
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
        if space == CacheSpace::Reg
            && let Some((slot_idx, 0)) = self.pinned_abi.find_containing_slot(offset, size)
            && slot_idx < 2
            && size == self.pinned_abi.reg_width
        {
            return Some(if slot_idx == 0 { Reg::Rbx } else { Reg::R15 });
        }
        for i in self.dyn_start()..4 {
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
        let (space, offset, size) = match op {
            OptOperand::Const { value, size } => {
                asm.mov_ri64(dst, value & width_mask(size));
                return;
            }
            OptOperand::Reg { offset, size } => (CacheSpace::Reg, offset, size),
            OptOperand::Unique { offset, size } => (CacheSpace::Unique, offset, size),
        };
        if space == CacheSpace::Reg && self.pinned_abi.is_active() {
            if let Some((slot_idx, lane_off)) = self.pinned_abi.find_containing_slot(offset, size)
                && slot_idx < 2
            {
                let preg = if slot_idx == 0 { Reg::Rbx } else { Reg::R15 };
                if dst != preg {
                    asm.mov_rr(dst, preg);
                }
                if lane_off > 0 {
                    asm.shr_imm(dst, lane_off * 8);
                }
                if size < self.pinned_abi.reg_width {
                    asm.zext_in_place(dst, size);
                }
                return;
            }
            if self.pinned_abi.straddles_any_slot(offset, size) {
                crate::pinned_abi::emit_x86_pinned_flush_all(
                    asm,
                    self.pinned_abi,
                    crate::tier1_x86::PIN_STACK_OFFS,
                );
                asm.load_u(dst, Reg::R13, offset as i32, size);
                return;
            }
        }
        for i in self.dyn_start()..4 {
            let s = self.slots[i];
            if s.valid && s.space == space && s.offset == offset && s.size >= size {
                asm.mov_rr(dst, CACHE_REGS[i]);
                if s.size > size {
                    asm.zext_in_place(dst, size);
                }
                return;
            }
        }
        let (base, mem_off) = self.backing_mem(space, offset, size);
        asm.load_u(dst, base, mem_off, size);
    }

    /// Loads `op` into `dst`, serving from cache on hit or populating a cache slot on miss.
    pub(crate) fn load(&mut self, asm: &mut X64Asm, dst: Reg, op: OptOperand) {
        let (space, offset, size) = match op {
            OptOperand::Const { value, size } => {
                asm.mov_ri64(dst, value & width_mask(size));
                return;
            }
            OptOperand::Reg { offset, size } => (CacheSpace::Reg, offset, size),
            OptOperand::Unique { offset, size } => (CacheSpace::Unique, offset, size),
        };
        if space == CacheSpace::Reg && self.pinned_abi.is_active() {
            if let Some((slot_idx, lane_off)) = self.pinned_abi.find_containing_slot(offset, size)
                && slot_idx < 2
            {
                let preg = if slot_idx == 0 { Reg::Rbx } else { Reg::R15 };
                if dst != preg {
                    asm.mov_rr(dst, preg);
                }
                if lane_off > 0 {
                    asm.shr_imm(dst, lane_off * 8);
                }
                if size < self.pinned_abi.reg_width {
                    asm.zext_in_place(dst, size);
                }
                return;
            }
            if self.pinned_abi.straddles_any_slot(offset, size) {
                for i in self.dyn_start()..4 {
                    if self.slots[i].valid
                        && self.slots[i].space == CacheSpace::Reg
                        && ranges_overlap(self.slots[i].offset, self.slots[i].size, offset, size)
                    {
                        self.slots[i].valid = false;
                    }
                }
                crate::pinned_abi::emit_x86_pinned_flush_all(
                    asm,
                    self.pinned_abi,
                    crate::tier1_x86::PIN_STACK_OFFS,
                );
                asm.load_u(dst, Reg::R13, offset as i32, size);
                return;
            }
        }
        let start = self.dyn_start();
        for i in start..4 {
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
        for i in start..4 {
            let s = self.slots[i];
            if s.valid && s.space == space && ranges_overlap(s.offset, s.size, offset, size) {
                if s.dirty {
                    asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[i], s.size);
                }
                self.slots[i].valid = false;
                self.slots[i].dirty = false;
            }
        }
        let (base, mem_off) = self.backing_mem(space, offset, size);
        asm.load_u(dst, base, mem_off, size);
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

    fn emit_store_pinned_reg(
        &self,
        asm: &mut X64Asm,
        slot_idx: usize,
        lane_off: u8,
        size: u8,
        src: Reg,
    ) {
        let preg = if slot_idx == 0 { Reg::Rbx } else { Reg::R15 };
        if lane_off == 0 && size == self.pinned_abi.reg_width {
            if preg != src {
                asm.mov_rr(preg, src);
            }
            if self.pinned_abi.reg_width == 4 {
                asm.zext_in_place(preg, 4);
            }
            return;
        }
        let bit_shift = lane_off * 8;
        let mask = width_mask(size) << bit_shift;
        asm.mov_rr(Reg::Rcx, src);
        asm.zext_in_place(Reg::Rcx, size);
        if bit_shift > 0 {
            asm.shl_imm(Reg::Rcx, bit_shift);
        }
        asm.mov_ri64(Reg::R8, !mask);
        asm.and_rr(preg, Reg::R8);
        asm.or_rr(preg, Reg::Rcx);
        if self.pinned_abi.reg_width == 4 {
            asm.zext_in_place(preg, 4);
        }
    }

    /// Restores one saved pre-instruction `UndoSlot` value from `src` (`Rax`) on a cold rollback
    /// path without mutating compile-time cache tracking (`epilogue_lbl` then flushes all pinned
    /// GPRs to `[R13]`).
    pub(crate) fn store_undo_reg(&self, asm: &mut X64Asm, offset: u32, size: u8, src: Reg) {
        if self.pinned_abi.is_active() {
            if let Some((slot_idx, lane_off)) = self.pinned_abi.find_containing_slot(offset, size) {
                if slot_idx < 2 {
                    self.emit_store_pinned_reg(asm, slot_idx, lane_off, size, src);
                } else {
                    let stk_off =
                        crate::tier1_x86::PIN_STACK_OFFS[slot_idx - 2] + i32::from(lane_off);
                    asm.store_u(Reg::Rsp, stk_off, src, size);
                }
                return;
            }
            if self.pinned_abi.straddles_any_slot(offset, size) {
                crate::pinned_abi::emit_x86_pinned_flush_all(
                    asm,
                    self.pinned_abi,
                    crate::tier1_x86::PIN_STACK_OFFS,
                );
                asm.store_u(Reg::R13, offset as i32, src, size);
                crate::pinned_abi::emit_x86_pinned_reload_all(
                    asm,
                    self.pinned_abi,
                    crate::tier1_x86::PIN_STACK_OFFS,
                );
                return;
            }
        }
        asm.store_u(Reg::R13, offset as i32, src, size);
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
        if space == CacheSpace::Reg && self.pinned_abi.is_active() {
            if let Some((slot_idx, lane_off)) = self.pinned_abi.find_containing_slot(offset, size)
                && slot_idx < 2
            {
                self.emit_store_pinned_reg(asm, slot_idx, lane_off, size, src);
                return;
            }
            if self.pinned_abi.straddles_any_slot(offset, size) {
                for i in self.dyn_start()..4 {
                    if self.slots[i].valid && self.slots[i].space == CacheSpace::Reg {
                        self.slots[i].valid = false;
                    }
                }
                crate::pinned_abi::emit_x86_pinned_flush_all(
                    asm,
                    self.pinned_abi,
                    crate::tier1_x86::PIN_STACK_OFFS,
                );
                asm.store_u(Reg::R13, offset as i32, src, size);
                crate::pinned_abi::emit_x86_pinned_reload_all(
                    asm,
                    self.pinned_abi,
                    crate::tier1_x86::PIN_STACK_OFFS,
                );
                return;
            }
        }
        let start = self.dyn_start();
        let write_mem = space == CacheSpace::Reg || !allow_writeback_unique;
        let mut exact_slot: Option<usize> = None;
        for i in start..4 {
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
            let (base, mem_off) = self.backing_mem(space, offset, size);
            asm.store_u(base, mem_off, src, size);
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
        for i in self.dyn_start()..4 {
            let s = self.slots[i];
            if s.valid && s.dirty {
                asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[i], s.size);
                self.slots[i].dirty = false;
            }
        }
    }

    /// Saves currently live caller-saved cache registers (`R10`/`R11`) to `[rsp + r10_off]` /
    /// `[rsp + r11_off]` inside a cold slow-path helper call so the TLB-hit fast path never
    /// flushes or evicts them.
    #[inline]
    pub(crate) fn save_caller_regs_cold(&self, asm: &mut X64Asm, r10_off: i32, r11_off: i32) {
        if self.slots[2].valid {
            asm.store_u(Reg::Rsp, r10_off, Reg::R10, 8);
        }
        if self.slots[3].valid {
            asm.store_u(Reg::Rsp, r11_off, Reg::R11, 8);
        }
    }

    /// Restores currently live caller-saved cache registers (`R10`/`R11`) saved by
    /// [`Self::save_caller_regs_cold`] before rejoining the fast path.
    #[inline]
    pub(crate) fn restore_caller_regs_cold(&self, asm: &mut X64Asm, r10_off: i32, r11_off: i32) {
        if self.slots[2].valid {
            asm.load_u(Reg::R10, Reg::Rsp, r10_off, 8);
        }
        if self.slots[3].valid {
            asm.load_u(Reg::R11, Reg::Rsp, r11_off, 8);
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
        if self.pinned_abi.is_active() {
            if let Some(i) = (2..4).find(|&i| !self.slots[i].valid) {
                return i;
            }
            let mut best: Option<usize> = None;
            for i in 2..4 {
                if !self.slots[i].dirty
                    && best.is_none_or(|b| self.slots[i].stamp < self.slots[b].stamp)
                {
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                return i;
            }
            let victim = if self.slots[2].stamp <= self.slots[3].stamp {
                2
            } else {
                3
            };
            let s = self.slots[victim];
            if s.valid && s.dirty {
                asm.store_u(Reg::R14, s.offset as i32, CACHE_REGS[victim], s.size);
            }
            self.slots[victim] = CacheSlot::EMPTY;
            return victim;
        }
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

#[cfg(target_arch = "x86_64")]
pub(crate) use crate::tier1_x86_cold::{sign_extend_u64, try_emit_fused_cmp_cc, unique_dead_after};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn is_arm_excl_disallowed_op(op: gndli_sleigh::PcodeOp) -> bool {
    use gndli_sleigh::PcodeOp;
    matches!(
        op,
        PcodeOp::Load
            | PcodeOp::Store
            | PcodeOp::CallOther
            | PcodeOp::Branch
            | PcodeOp::CBranch
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return
    )
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn is_pure_arm_it(dec: &DecodedInst, isa: &IsaInfo, entry_ctx: ContextState) -> bool {
    dec.mnemonic.eq_ignore_ascii_case("it")
        && dec.delay_slot_bytes == 0
        && dec.context_commits.is_empty()
        && dec.next_context != entry_ctx
        && dec.next_context.words[1..] == entry_ctx.words[1..]
        && dec.ops.iter().all(|op| {
            !is_arm_excl_disallowed_op(op.op)
                && op.output.is_none_or(|o| o.space == isa.unique_space)
        })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn is_pure_arm_excl_intervening(
    dec: &DecodedInst,
    isa: &IsaInfo,
    entry_ctx: ContextState,
    rn_off: u64,
) -> bool {
    dec.delay_slot_bytes == 0
        && dec.context_commits.is_empty()
        && dec.next_context == entry_ctx
        && dec.ops.iter().all(|op| {
            !is_arm_excl_disallowed_op(op.op)
                && !op
                    .output
                    .is_some_and(|o| reg_overlaps_u32(o, isa.register_space, rn_off))
        })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
pub(crate) use crate::direct_ram::swar_coalesce::{
    op_touches_dest, opt_dest_overlaps, opt_op_overlaps_dest, update_expr4,
};
