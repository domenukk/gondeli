// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wide inline-TLB memory emitters (`LoadRamPair`, `StoreRamPair`, `StoreRamQuad`, and shared
//! wide-write TLB dispatch) split from `tier2_mem.rs` to keep every module `< 1,200` LOC.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, Value, types};
use cranelift_frontend::FunctionBuilder;

use crate::abi::{GUEST_PAGE_TAG_MASK, TLB_INVALID_TAG, ctx_off, shadow_frame_off, tlb_off};
use crate::tier2_emit::{LowerEnv, cast_u64_to_ptr, emit_mem_load_u, emit_mem_store};
use crate::tier2_mem::{
    emit_check_store_status, emit_tag_range_hit, emit_tlb_probe, invalidate_cached_reads_in_block,
    update_rw_mru,
};

/// Cold inline `2 MiB` / `1 MiB` hugepage TLB fallback probe emitted after a `4 KiB` TLB miss.
///
/// Guards against a null table pointer (standalone `ShadowJitFrame::new` tests), checks that
/// `[guest_addr, guest_addr + span_bytes)` lies entirely within the matched hugepage without
/// wrapping, and on hit invokes `on_hit(b, page_tag, huge_addend)` where
/// `page_tag = guest_addr & GUEST_PAGE_TAG_MASK` (mathematically sharing the exact same
/// `huge_addend` as the containing hugepage so MRU / same-base caches stay `4 KiB`-sound!).
/// Returns the fallthrough miss block (switched to by caller if needed).
pub(crate) fn emit_huge_tlb_fallback<F>(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    miss_blk: ClifBlock,
    huge_tlb_off: i32,
    guest_addr: Value,
    span_bytes: u8,
    on_hit: F,
) -> ClifBlock
where
    F: FnOnce(&mut FunctionBuilder<'_>, Value, Value),
{
    if !env.enable_huge_tlb {
        return miss_blk;
    }
    b.switch_to_block(miss_blk);
    let huge_base = b
        .ins()
        .load(env.ptr_ty, env.flags.vm, env.ctx_ptr, huge_tlb_off);
    let probe_blk = b.create_block();
    b.set_cold_block(probe_blk);
    let next_miss_blk = b.create_block();
    b.set_cold_block(next_miss_blk);
    let has_table = b.ins().icmp_imm_s(IntCC::NotEqual, huge_base, 0);
    b.ins().brif(has_table, probe_blk, &[], next_miss_blk, &[]);

    b.switch_to_block(probe_blk);
    let shift_u8 = b.ins().load(
        types::I8,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::HUGE_TLB_SHIFT as i32,
    );
    let shift = b.ins().uextend(types::I64, shift_u8);
    let mask = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::HUGE_TLB_MASK as i32,
    );
    let hfn = b.ins().ushr(guest_addr, shift);
    let hidx = b.ins().band(hfn, mask);
    let byte_off = b.ins().ishl_imm_s(hidx, 4);
    let stride_ptr = cast_u64_to_ptr(b, byte_off, env.ptr_ty);
    let entry_ptr = b.ins().iadd(huge_base, stride_ptr);
    let entry_tag = b
        .ins()
        .load(types::I64, env.flags.tlb, entry_ptr, tlb_off::TAG as i32);

    const {
        assert!((TLB_INVALID_TAG & 1) == 1);
    }
    let diff = b.ins().isub(guest_addr, entry_tag);
    let inv = b.ins().ishl_imm_s(entry_tag, 63);
    let guarded = b.ins().bor(diff, inv);
    let one = b.ins().iconst(types::I64, 1);
    let huge_size = b.ins().ishl(one, shift);
    let max_off = b.ins().iadd_imm_s(huge_size, -i64::from(span_bytes));
    let hit = b
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, guarded, max_off);

    let hit_blk = b.create_block();
    b.set_cold_block(hit_blk);
    b.ins().brif(hit, hit_blk, &[], next_miss_blk, &[]);

    b.switch_to_block(hit_blk);
    let huge_add = b
        .ins()
        .load(env.ptr_ty, env.flags.tlb, entry_ptr, tlb_off::ADDEND as i32);
    let page_tag = b.ins().band_imm_s(guest_addr, GUEST_PAGE_TAG_MASK as i64);
    on_hit(b, page_tag, huge_add);
    next_miss_blk
}

/// Maps a `4 KiB` inline TLB `ctx_off` (`TLB_READ`, `TLB_WRITE`, `TLB_RW`) to the matching
/// `ShadowJitFrame` hugepage TLB offset.
#[inline]
pub(crate) const fn huge_off_for_tlb(tlb_ctx_off: i32) -> i32 {
    if tlb_ctx_off == ctx_off::TLB_RW as i32 {
        shadow_frame_off::HUGE_TLB_RW as i32
    } else if tlb_ctx_off == ctx_off::TLB_WRITE as i32 {
        shadow_frame_off::HUGE_TLB_WRITE as i32
    } else {
        shadow_frame_off::HUGE_TLB_READ as i32
    }
}

pub(crate) struct WideStoreTarget {
    pub(crate) guest_addr: Value,
    pub(crate) span_bytes: u8,
    pub(crate) fault_blk: ClifBlock,
    pub(crate) direct_smc_blk: Option<ClifBlock>,
}

pub(crate) fn emit_wide_write_tlb_dispatch<F, S>(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    target: WideStoreTarget,
    emit_fast: F,
    emit_slow: S,
) where
    F: Fn(&mut FunctionBuilder<'_>, Value),
    S: Fn(&mut FunctionBuilder<'_>, Value) -> Value,
{
    let WideStoreTarget {
        guest_addr,
        span_bytes,
        fault_blk,
        direct_smc_blk,
    } = target;
    let done_blk = b.create_block();
    let guest_ptr = cast_u64_to_ptr(b, guest_addr, env.ptr_ty);
    let plan = env
        .mru_tlb
        .vars_for(true)
        .expect("wide store initializes MruTlb");
    let (primary_off, fallback_off) = (plan.primary_off, plan.fallback_off);

    if let Some((mru_tag, mru_add)) = plan.mru {
        let cur_tag = b.use_var(mru_tag);
        let (_want, mru_hit) = emit_tag_range_hit(b, guest_addr, span_bytes, cur_tag);
        let mru_hit_blk = b.create_block();
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        b.ins().brif(mru_hit, mru_hit_blk, &[], miss_blk, &[]);

        b.switch_to_block(mru_hit_blk);
        let addend = b.use_var(mru_add);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        emit_fast(b, host_ptr);
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(miss_blk);
    }
    let (entry_ptr, p_tag, p_hit) = emit_tlb_probe(b, env, primary_off, guest_addr, span_bytes);
    let p_hit_blk = b.create_block();
    if plan.mru.is_some() {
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
    let p_host = b.ins().iadd(guest_ptr, p_add);
    emit_fast(b, p_host);
    b.ins().jump(done_blk, &[]);

    let after_primary = emit_huge_tlb_fallback(
        b,
        env,
        p_miss_blk,
        huge_off_for_tlb(primary_off),
        guest_addr,
        span_bytes,
        |b, h_tag, h_add| {
            if let Some(mru) = plan.mru {
                update_rw_mru(b, mru, plan.ro_mru, h_tag, h_add);
            }
            let h_host = b.ins().iadd(guest_ptr, h_add);
            emit_fast(b, h_host);
            b.ins().jump(done_blk, &[]);
        },
    );

    let slow_blk = if let Some(fb_off) = fallback_off {
        b.switch_to_block(after_primary);
        let (fb_ptr, _fb_tag, fb_hit) = emit_tlb_probe(b, env, fb_off, guest_addr, span_bytes);
        let fb_hit_blk = b.create_block();
        b.set_cold_block(fb_hit_blk);
        let fb_miss_blk = b.create_block();
        b.set_cold_block(fb_miss_blk);
        b.ins().brif(fb_hit, fb_hit_blk, &[], fb_miss_blk, &[]);
        b.switch_to_block(fb_hit_blk);
        let fb_add = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, fb_ptr, tlb_off::ADDEND as i32);
        let fb_host = b.ins().iadd(guest_ptr, fb_add);
        emit_fast(b, fb_host);
        b.ins().jump(done_blk, &[]);
        emit_huge_tlb_fallback(
            b,
            env,
            fb_miss_blk,
            huge_off_for_tlb(fb_off),
            guest_addr,
            span_bytes,
            |b, _h_tag, h_add| {
                let h_host = b.ins().iadd(guest_ptr, h_add);
                emit_fast(b, h_host);
                b.ins().jump(done_blk, &[]);
            },
        )
    } else {
        after_primary
    };

    b.switch_to_block(slow_blk);
    let status = emit_slow(b, guest_addr);
    emit_check_store_status(b, env, status, fault_blk, direct_smc_blk);
    env.mru_tlb.invalidate(b, env.ptr_ty);
    invalidate_cached_reads_in_block(b, &env.tlb_cache);
    b.ins().jump(done_blk, &[]);
    b.switch_to_block(done_blk);
}

/// Two 64-bit little-endian halves loaded by [`emit_load_ram_pair`].
pub(crate) struct LoadedPair {
    pub(crate) lo: Value,
    pub(crate) hi: Value,
}

/// Emits an atomic 16-byte ascending RAM load (`lo = [addr]`, `hi = [addr + 8]`).
pub(crate) fn emit_load_ram_pair(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    guest_addr: Value,
    fault_blk: ClifBlock,
) -> LoadedPair {
    let done_blk = b.create_block();
    let guest_ptr = cast_u64_to_ptr(b, guest_addr, env.ptr_ty);
    let lo_var = b.declare_var(types::I64);
    let hi_var = b.declare_var(types::I64);
    let plan = env
        .mru_tlb
        .vars_for(false)
        .expect("wide load initializes MruTlb");
    let (primary_off, fallback_off) = (plan.primary_off, plan.fallback_off);

    if let Some((mru_tag, mru_add)) = plan.mru {
        let cur_tag = b.use_var(mru_tag);
        let (_want, mru_hit) = emit_tag_range_hit(b, guest_addr, 16, cur_tag);
        let mru_hit_blk = b.create_block();
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        b.ins().brif(mru_hit, mru_hit_blk, &[], miss_blk, &[]);

        b.switch_to_block(mru_hit_blk);
        let addend = b.use_var(mru_add);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        let lv = emit_mem_load_u(b, env.flags.mem, host_ptr, 0, 8);
        let hv = emit_mem_load_u(b, env.flags.mem, host_ptr, 8, 8);
        b.def_var(lo_var, lv);
        b.def_var(hi_var, hv);
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(miss_blk);
    }
    if let Some((ro_tag, ro_add)) = plan.ro_mru {
        let cur_ro = b.use_var(ro_tag);
        let (_want, ro_hit) = emit_tag_range_hit(b, guest_addr, 16, cur_ro);
        let ro_hit_blk = b.create_block();
        let ro_miss_blk = b.create_block();
        b.set_cold_block(ro_miss_blk);
        b.ins().brif(ro_hit, ro_hit_blk, &[], ro_miss_blk, &[]);

        b.switch_to_block(ro_hit_blk);
        let addend = b.use_var(ro_add);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        let lv = emit_mem_load_u(b, env.flags.mem, host_ptr, 0, 8);
        let hv = emit_mem_load_u(b, env.flags.mem, host_ptr, 8, 8);
        b.def_var(lo_var, lv);
        b.def_var(hi_var, hv);
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(ro_miss_blk);
    }
    let (entry_ptr, p_tag, p_hit) = emit_tlb_probe(b, env, primary_off, guest_addr, 16);
    let p_hit_blk = b.create_block();
    if plan.mru.is_some() {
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
    let p_host = b.ins().iadd(guest_ptr, p_add);
    let plv = emit_mem_load_u(b, env.flags.mem, p_host, 0, 8);
    let phv = emit_mem_load_u(b, env.flags.mem, p_host, 8, 8);
    b.def_var(lo_var, plv);
    b.def_var(hi_var, phv);
    b.ins().jump(done_blk, &[]);

    let after_primary = emit_huge_tlb_fallback(
        b,
        env,
        p_miss_blk,
        huge_off_for_tlb(primary_off),
        guest_addr,
        16,
        |b, h_tag, h_add| {
            if let Some(mru) = plan.mru {
                update_rw_mru(b, mru, plan.ro_mru, h_tag, h_add);
            }
            let h_host = b.ins().iadd(guest_ptr, h_add);
            let hlv = emit_mem_load_u(b, env.flags.mem, h_host, 0, 8);
            let hhv = emit_mem_load_u(b, env.flags.mem, h_host, 8, 8);
            b.def_var(lo_var, hlv);
            b.def_var(hi_var, hhv);
            b.ins().jump(done_blk, &[]);
        },
    );

    let slow_blk = if let Some(fb_off) = fallback_off {
        b.switch_to_block(after_primary);
        let (fb_ptr, fb_tag, fb_hit) = emit_tlb_probe(b, env, fb_off, guest_addr, 16);
        let fb_hit_blk = b.create_block();
        b.set_cold_block(fb_hit_blk);
        let fb_miss_blk = b.create_block();
        b.set_cold_block(fb_miss_blk);
        b.ins().brif(fb_hit, fb_hit_blk, &[], fb_miss_blk, &[]);
        b.switch_to_block(fb_hit_blk);
        let fb_add = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, fb_ptr, tlb_off::ADDEND as i32);
        if let Some((ro_tag, ro_add)) = plan.ro_mru {
            b.def_var(ro_tag, fb_tag);
            b.def_var(ro_add, fb_add);
        }
        let fb_host = b.ins().iadd(guest_ptr, fb_add);
        let flv = emit_mem_load_u(b, env.flags.mem, fb_host, 0, 8);
        let fhv = emit_mem_load_u(b, env.flags.mem, fb_host, 8, 8);
        b.def_var(lo_var, flv);
        b.def_var(hi_var, fhv);
        b.ins().jump(done_blk, &[]);
        emit_huge_tlb_fallback(
            b,
            env,
            fb_miss_blk,
            huge_off_for_tlb(fb_off),
            guest_addr,
            16,
            |b, h_tag, h_add| {
                if let Some((ro_tag, ro_add)) = plan.ro_mru {
                    b.def_var(ro_tag, h_tag);
                    b.def_var(ro_add, h_add);
                }
                let h_host = b.ins().iadd(guest_ptr, h_add);
                let hlv = emit_mem_load_u(b, env.flags.mem, h_host, 0, 8);
                let hhv = emit_mem_load_u(b, env.flags.mem, h_host, 8, 8);
                b.def_var(lo_var, hlv);
                b.def_var(hi_var, hhv);
                b.ins().jump(done_blk, &[]);
            },
        )
    } else {
        after_primary
    };

    b.switch_to_block(slow_blk);
    let slv = env.call_frame_helper_i64::<{ shadow_frame_off::LOAD_PAIR }>(
        b,
        env.sigs.load_pair,
        &[env.ctx_ptr, guest_addr],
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
    b.ins().brif(is_err, fault_blk, &[], ok_blk, &[]);
    b.switch_to_block(ok_blk);
    let shv = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::PAIR_HI as i32,
    );
    b.def_var(lo_var, slv);
    b.def_var(hi_var, shv);
    b.ins().jump(done_blk, &[]);

    b.switch_to_block(done_blk);
    LoadedPair {
        lo: b.use_var(lo_var),
        hi: b.use_var(hi_var),
    }
}

/// Emits an atomic 16-byte ascending RAM store (`[addr] = lo`, `[addr + 8] = hi`).
pub(crate) fn emit_store_ram_pair(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    guest_addr: Value,
    lo: Value,
    hi: Value,
    fault_blk: ClifBlock,
    direct_smc_blk: Option<ClifBlock>,
) {
    emit_wide_write_tlb_dispatch(
        b,
        env,
        WideStoreTarget {
            guest_addr,
            span_bytes: 16,
            fault_blk,
            direct_smc_blk,
        },
        |b, host_ptr| {
            emit_mem_store(b, env.flags.mem, host_ptr, 0, lo, 8);
            emit_mem_store(b, env.flags.mem, host_ptr, 8, hi, 8);
        },
        |b, addr| {
            env.call_frame_helper::<{ shadow_frame_off::STORE_PAIR }>(
                b,
                env.sigs.store_pair,
                &[env.ctx_ptr, addr, lo, hi],
            )
        },
    );
}

/// Emits an atomic 32-byte ascending RAM store (`[addr + 8*i] = words[i]`, `stp qN, qM`).
pub(crate) fn emit_store_ram_quad(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    guest_addr: Value,
    words: [Value; 4],
    fault_blk: ClifBlock,
    direct_smc_blk: Option<ClifBlock>,
) {
    emit_wide_write_tlb_dispatch(
        b,
        env,
        WideStoreTarget {
            guest_addr,
            span_bytes: 32,
            fault_blk,
            direct_smc_blk,
        },
        |b, host_ptr| {
            for (i, w) in words.into_iter().enumerate() {
                emit_mem_store(b, env.flags.mem, host_ptr, (i * 8) as i32, w, 8);
            }
        },
        |b, addr| {
            env.call_frame_helper::<{ shadow_frame_off::STORE_QUAD }>(
                b,
                env.sigs.store_quad,
                &[env.ctx_ptr, addr, words[0], words[1], words[2], words[3]],
            )
        },
    );
}
