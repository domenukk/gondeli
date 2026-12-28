// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inline `BitExact` memory-shadow TLB/MRU load and store emitters split from `tier2_shadow.rs`
//! to keep every source module strictly under `1,200` LOC.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};

use crate::abi::{GUEST_PAGE_TAG_MASK, TLB_INVALID_TAG, ctx_off, shadow_frame_off, tlb_off};
use crate::tier2_emit::cast_u64_to_ptr;
use crate::tier2_shadow::{SHADOW_TLB_BYTE_OFFSET_MASK, ShadowEnv, bit_mask};

impl ShadowEnv {
    /// Loads the `size`-bit `BitExact` shadow mask for `guest_addr` via the 1-entry MRU + TLB.
    ///
    /// Branches to `fault_blk` if the slow-path helper sets a non-zero `ctx.exit_reason` (e.g.
    /// caught panic), never silently substituting a clean `0` taint mask.
    pub(crate) fn emit_load_ram(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        guest_addr: Value,
        size: u8,
        fault_blk: ClifBlock,
    ) -> Value {
        let Some((mru_tag, mru_ptr)) = self.mru else {
            return b.ins().iconst(types::I64, 0);
        };
        let done_blk = b.create_block();
        let res_var = b.declare_var(types::I64);
        let page_base = b.ins().band_imm_s(guest_addr, GUEST_PAGE_TAG_MASK as i64);
        let cur_tag = b.use_var(mru_tag);
        let tag_ok = b.ins().icmp(IntCC::Equal, page_base, cur_tag);
        let fast_ok = if size > 1 {
            let bit_off = b.ins().band_imm_s(guest_addr, 7);
            let in_byte =
                b.ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, bit_off, 8 - i64::from(size));
            b.ins().band(tag_ok, in_byte)
        } else {
            tag_ok
        };
        let hit_blk = b.create_block();
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        b.ins().brif(fast_ok, hit_blk, &[], miss_blk, &[]);

        b.switch_to_block(hit_blk);
        let ptr = b.use_var(mru_ptr);
        self.emit_load_from_ptr(b, ptr, guest_addr, size, res_var, done_blk);

        b.switch_to_block(miss_blk);
        let (tlb_hit, tlb_ptr) = self.probe_tlb(b, ctx_ptr, guest_addr, page_base, size);
        let thit_blk = b.create_block();
        b.set_cold_block(thit_blk);
        let slow_blk = b.create_block();
        b.set_cold_block(slow_blk);
        b.ins().brif(tlb_hit, thit_blk, &[], slow_blk, &[]);

        b.switch_to_block(thit_blk);
        b.def_var(mru_tag, page_base);
        b.def_var(mru_ptr, tlb_ptr);
        self.emit_load_from_ptr(b, tlb_ptr, guest_addr, size, res_var, done_blk);

        b.switch_to_block(slow_blk);
        let sz = b.ins().iconst(types::I32, i64::from(size));
        let slow_val = self.call_shadow_helper::<{ shadow_frame_off::SHADOW_LOAD }>(
            b,
            ctx_ptr,
            self.load_sig,
            &[ctx_ptr, guest_addr, sz],
            types::I64,
        );
        self.emit_check_exit_reason(b, ctx_ptr, fault_blk);
        b.def_var(res_var, slow_val);
        b.ins().jump(done_blk, &[]);

        b.switch_to_block(done_blk);
        b.use_var(res_var)
    }

    fn emit_load_from_ptr(
        &self,
        b: &mut FunctionBuilder<'_>,
        ptr: Value,
        guest_addr: Value,
        size: u8,
        res_var: Variable,
        done_blk: ClifBlock,
    ) {
        let is_clean = b.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
        let clean_blk = b.create_block();
        let data_blk = b.create_block();
        b.ins().brif(is_clean, clean_blk, &[], data_blk, &[]);

        b.switch_to_block(clean_blk);
        let zero = b.ins().iconst(types::I64, 0);
        b.def_var(res_var, zero);
        b.ins().jump(done_blk, &[]);

        b.switch_to_block(data_blk);
        let page_off = b.ins().band_imm_s(guest_addr, 0xFFF);
        let byte_idx = b.ins().ushr_imm_s(page_off, 3);
        let byte_off = cast_u64_to_ptr(b, byte_idx, self.ptr_ty);
        let addr = b.ins().iadd(ptr, byte_off);
        let raw = b.ins().uload8(types::I64, self.shadow_mem, addr, 0);
        let bit_off = b.ins().band_imm_s(guest_addr, 7);
        let shifted = b.ins().ushr(raw, bit_off);
        let masked = b.ins().band_imm_s(shifted, bit_mask(size));
        b.def_var(res_var, masked);
        b.ins().jump(done_blk, &[]);
    }

    /// Stores the `size`-bit `BitExact` shadow mask for `guest_addr` via the 1-entry MRU + TLB.
    ///
    /// Branches to `fault_blk` if the slow-path helper sets a non-zero `ctx.exit_reason`.
    pub(crate) fn emit_store_ram(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        guest_addr: Value,
        size: u8,
        val_mask: Value,
        fault_blk: ClifBlock,
    ) {
        let Some((mru_tag, mru_ptr)) = self.mru else {
            return;
        };
        let done_blk = b.create_block();
        let slow_blk = b.create_block();
        b.set_cold_block(slow_blk);
        let page_base = b.ins().band_imm_s(guest_addr, GUEST_PAGE_TAG_MASK as i64);
        let cur_tag = b.use_var(mru_tag);
        let tag_ok = b.ins().icmp(IntCC::Equal, page_base, cur_tag);
        let fast_ok = if size > 1 {
            let bit_off = b.ins().band_imm_s(guest_addr, 7);
            let in_byte =
                b.ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, bit_off, 8 - i64::from(size));
            b.ins().band(tag_ok, in_byte)
        } else {
            tag_ok
        };
        let hit_blk = b.create_block();
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        b.ins().brif(fast_ok, hit_blk, &[], miss_blk, &[]);

        b.switch_to_block(hit_blk);
        let ptr = b.use_var(mru_ptr);
        self.emit_store_to_ptr(
            b,
            StoreShadowArgs {
                ptr,
                guest_addr,
                size,
                val_mask,
                done_blk,
                slow_blk,
            },
        );

        b.switch_to_block(miss_blk);
        let (tlb_hit, tlb_ptr) = self.probe_tlb(b, ctx_ptr, guest_addr, page_base, size);
        let thit_blk = b.create_block();
        b.set_cold_block(thit_blk);
        b.ins().brif(tlb_hit, thit_blk, &[], slow_blk, &[]);

        b.switch_to_block(thit_blk);
        b.def_var(mru_tag, page_base);
        b.def_var(mru_ptr, tlb_ptr);
        self.emit_store_to_ptr(
            b,
            StoreShadowArgs {
                ptr: tlb_ptr,
                guest_addr,
                size,
                val_mask,
                done_blk,
                slow_blk,
            },
        );

        b.switch_to_block(slow_blk);
        let sz = b.ins().iconst(types::I32, i64::from(size));
        let _status = self.call_shadow_helper::<{ shadow_frame_off::SHADOW_STORE }>(
            b,
            ctx_ptr,
            self.store_sig,
            &[ctx_ptr, guest_addr, val_mask, sz],
            types::I32,
        );
        self.emit_check_exit_reason(b, ctx_ptr, fault_blk);
        // A clean page may have just materialized a 512-byte bitmap; reload MRU on next access.
        let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
        b.def_var(mru_tag, inv);
        b.ins().jump(done_blk, &[]);

        b.switch_to_block(done_blk);
    }

    fn emit_store_to_ptr(&self, b: &mut FunctionBuilder<'_>, args: StoreShadowArgs) {
        let is_clean = b.ins().icmp_imm_s(IntCC::Equal, args.ptr, 0);
        let clean_blk = b.create_block();
        let data_blk = b.create_block();
        b.ins().brif(is_clean, clean_blk, &[], data_blk, &[]);

        b.switch_to_block(clean_blk);
        let is_zero = b.ins().icmp_imm_s(IntCC::Equal, args.val_mask, 0);
        b.ins()
            .brif(is_zero, args.done_blk, &[], args.slow_blk, &[]);

        b.switch_to_block(data_blk);
        let page_off = b.ins().band_imm_s(args.guest_addr, 0xFFF);
        let byte_idx = b.ins().ushr_imm_s(page_off, 3);
        let byte_off = cast_u64_to_ptr(b, byte_idx, self.ptr_ty);
        let addr = b.ins().iadd(args.ptr, byte_off);
        let bit_off = b.ins().band_imm_s(args.guest_addr, 7);
        let cur = b.ins().uload8(types::I64, self.shadow_mem, addr, 0);
        let mask_c = b.ins().iconst(types::I64, bit_mask(args.size));
        let shifted_mask = b.ins().ishl(mask_c, bit_off);
        let keep = b.ins().bnot(shifted_mask);
        let cleared = b.ins().band(cur, keep);
        let masked_v = b.ins().band_imm_s(args.val_mask, bit_mask(args.size));
        let placed = b.ins().ishl(masked_v, bit_off);
        let merged = b.ins().bor(cleared, placed);
        let _st = b.ins().istore8(self.shadow_mem, merged, addr, 0);
        b.ins().jump(args.done_blk, &[]);
    }

    fn call_shadow_helper<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        sig: cranelift_codegen::ir::SigRef,
        args: &[Value],
        ret_ty: types::Type,
    ) -> Value {
        #[cfg(all(target_arch = "x86_64", unix))]
        if self.use_preserve_all {
            return crate::helpers_pa::emit_pa_call::<OFF>(
                b,
                crate::helpers_pa::PaCallCtx {
                    ptr_ty: self.ptr_ty,
                    vm: self.vm,
                    vm_ro: self.vm_ro,
                    ctx_ptr,
                },
                sig,
                args,
                ret_ty,
            );
        }
        let _ignored = ret_ty;
        let fn_ptr = b.ins().load(self.ptr_ty, self.vm_ro, ctx_ptr, OFF as i32);
        let call = b.ins().call_indirect(sig, fn_ptr, args);
        b.inst_results(call)[0]
    }

    fn emit_check_exit_reason(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        fault_blk: ClifBlock,
    ) {
        let reason = b
            .ins()
            .load(types::I32, self.vm, ctx_ptr, ctx_off::EXIT_REASON as i32);
        let ok_blk = b.create_block();
        b.set_cold_block(ok_blk);
        let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, reason, 0);
        b.ins().brif(is_err, fault_blk, &[], ok_blk, &[]);
        b.switch_to_block(ok_blk);
    }

    fn probe_tlb(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        guest_addr: Value,
        page_base: Value,
        size: u8,
    ) -> (Value, Value) {
        let base = b.ins().load(
            self.ptr_ty,
            self.vm_ro,
            ctx_ptr,
            shadow_frame_off::SHADOW_TLB as i32,
        );
        let shifted = b.ins().ushr_imm_s(guest_addr, 8);
        let stride_off = b.ins().band_imm_s(shifted, SHADOW_TLB_BYTE_OFFSET_MASK);
        let stride_ptr = cast_u64_to_ptr(b, stride_off, self.ptr_ty);
        let entry_ptr = b.ins().iadd(base, stride_ptr);
        let entry_tag = b
            .ins()
            .load(types::I64, self.tlb, entry_ptr, tlb_off::TAG as i32);
        let entry_ptr_val = b
            .ins()
            .load(self.ptr_ty, self.tlb, entry_ptr, tlb_off::ADDEND as i32);
        let tag_ok = b.ins().icmp(IntCC::Equal, entry_tag, page_base);
        let hit = if size > 1 {
            let bit_off = b.ins().band_imm_s(guest_addr, 7);
            let in_byte =
                b.ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, bit_off, 8 - i64::from(size));
            b.ins().band(tag_ok, in_byte)
        } else {
            tag_ok
        };
        (hit, entry_ptr_val)
    }
}

struct StoreShadowArgs {
    ptr: Value,
    guest_addr: Value,
    size: u8,
    val_mask: Value,
    done_blk: ClifBlock,
    slow_blk: ClifBlock,
}
