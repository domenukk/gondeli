// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inline `BitExact` memory-shadow TLB/MRU load and store emitters split from `tier2_shadow.rs`
//! to keep every source module strictly under `1,200` LOC.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AtomicRmwOp, Block as ClifBlock, InstBuilder, Value, types};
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
        let raw8 = b.ins().atomic_load(types::I8, self.shadow_mem, addr);
        let raw = b.ins().uextend(types::I64, raw8);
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
        if args.size == 0 {
            b.ins().jump(args.done_blk, &[]);
            return;
        }
        debug_assert!(args.size <= 8);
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
        if args.size == 8 {
            // `emit_store_ram` and `probe_tlb` guard `bit_off <= 8 - size`, so `size == 8`
            // writes one full aligned shadow byte without reading adjacent bits.
            let byte_val = b.ins().ireduce(types::I8, args.val_mask);
            let _st = b.ins().atomic_store(self.shadow_mem, byte_val, addr);
            b.ins().jump(args.done_blk, &[]);
            return;
        }
        let bit_off = b.ins().band_imm_s(args.guest_addr, 7);
        let mask_imm = bit_mask(args.size);
        let mask_c = b.ins().iconst(types::I64, mask_imm);
        let shifted_mask = b.ins().ishl(mask_c, bit_off);
        let keep = b.ins().bnot(shifted_mask);
        let masked_v = b.ins().band_imm_s(args.val_mask, mask_imm);
        let placed = b.ins().ishl(masked_v, bit_off);
        if args.size == 1 {
            let is_clear = b.ins().icmp_imm_s(IntCC::Equal, masked_v, 0);
            let clr_blk = b.create_block();
            let set_blk = b.create_block();
            b.ins().brif(is_clear, clr_blk, &[], set_blk, &[]);

            b.switch_to_block(clr_blk);
            let keep8 = b.ins().ireduce(types::I8, keep);
            let _old =
                b.ins()
                    .atomic_rmw(types::I8, self.shadow_mem, AtomicRmwOp::And, addr, keep8);
            b.ins().jump(args.done_blk, &[]);

            b.switch_to_block(set_blk);
            let placed8 = b.ins().ireduce(types::I8, placed);
            let _old =
                b.ins()
                    .atomic_rmw(types::I8, self.shadow_mem, AtomicRmwOp::Or, addr, placed8);
            b.ins().jump(args.done_blk, &[]);
            return;
        }
        // Sub-byte multi-bit update (`size` in `2..=7`): atomic CAS loop so concurrent threads
        // touching disjoint bits in the same `AtomicShadowPlane` byte never drop updates or
        // expose transient clear-then-set intermediate states.
        let keep8 = b.ins().ireduce(types::I8, keep);
        let placed8 = b.ins().ireduce(types::I8, placed);
        let init = b.ins().atomic_load(types::I8, self.shadow_mem, addr);
        let exp_var = b.declare_var(types::I8);
        b.def_var(exp_var, init);
        let cas_blk = b.create_block();
        b.ins().jump(cas_blk, &[]);

        b.switch_to_block(cas_blk);
        let expected = b.use_var(exp_var);
        let cleared = b.ins().band(expected, keep8);
        let desired = b.ins().bor(cleared, placed8);
        let actual = b.ins().atomic_cas(self.shadow_mem, addr, expected, desired);
        b.def_var(exp_var, actual);
        let ok = b.ins().icmp(IntCC::Equal, actual, expected);
        b.ins().brif(ok, args.done_blk, &[], cas_blk, &[]);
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Barrier};

    use gndli_core::{
        Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, ShadowTagMode, Varnode,
    };
    use gndli_emu::{AtomicShadowPlane, EmuExit, Emulator, EmulatorConfig, PagePerm};
    use gndli_sleigh::{
        ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
        SleighError, SpaceDef,
    };

    use crate::abi::{
        CompactBlockKey, DEFAULT_TLB_ENTRIES, JitContext, JitEntryFn, JitExitReason,
        NativeTlbEntry, SHADOW_MODE_BITEXACT_INLINE, SHADOW_MODE_BITEXACT_UNIFORM4,
        SHADOW_MODE_BITEXACT_UNIFORM8, SHADOW_TLB_ENTRIES, ShadowJitFrame,
    };
    use crate::engine::JitEngine;
    use crate::helpers::JIT_HELPERS;
    use crate::l1::invoke_jit_entry;
    use crate::tiering::{ExecTier, JitConfig, TierPolicy};

    const RAM: AddressSpaceId = AddressSpaceId(0);
    const REG: AddressSpaceId = AddressSpaceId(1);
    const CONST: AddressSpaceId = AddressSpaceId(2);
    const UNIQ: AddressSpaceId = AddressSpaceId(3);
    const R_RAX: u64 = 0;
    const R_RBX: u64 = 8;
    const R_RIP: u64 = 64;
    const CODE_BASE: u64 = 0x1000;
    const DATA_PAGE: u64 = 0x2000;
    const DATA_PFN: usize = 2;
    const SPEC_DIGEST: [u8; 32] = [0x6c; 32];

    struct StoreWidthIsa(IsaInfo);

    impl StoreWidthIsa {
        fn new() -> Arc<Self> {
            let regs = RegisterMap::new(
                REG,
                vec![
                    RegisterDef {
                        name: "RAX".into(),
                        offset: R_RAX,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RBX".into(),
                        offset: R_RBX,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RIP".into(),
                        offset: R_RIP,
                        size: 8,
                    },
                ],
            );
            Arc::new(Self(IsaInfo {
                language_id: "tiny-shadow-atomic:LE:64:default".into(),
                arch: ArchId::X86_64,
                endian: Endianness::Little,
                addr_bits: 64,
                max_inst_len: 1,
                default_space: RAM,
                register_space: REG,
                const_space: CONST,
                unique_space: UNIQ,
                unique_base: 0x100,
                unique_mask: 0xFFFF_FFFF,
                spaces: vec![
                    SpaceDef {
                        id: RAM,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: true,
                    },
                    SpaceDef {
                        id: REG,
                        name: "register".into(),
                        kind: AddressSpaceKind::Register,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: CONST,
                        name: "const".into(),
                        kind: AddressSpaceKind::Constant,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: UNIQ,
                        name: "unique".into(),
                        kind: AddressSpaceKind::Unique,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                ],
                registers: regs,
                program_counter: Some("RIP".into()),
                stack_pointer: None,
                context_fields: Vec::new(),
                default_context: ContextState::ZERO,
                noflow_mask: ContextState::ZERO,
                user_ops: Vec::new(),
            }))
        }
    }

    impl Decoder for StoreWidthIsa {
        fn isa_info(&self) -> &IsaInfo {
            &self.0
        }

        fn spec_digest(&self) -> [u8; 32] {
            SPEC_DIGEST
        }

        fn decode(
            &self,
            addr: Address,
            bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let sz = u32::from(
                *bytes
                    .first()
                    .ok_or(SleighError::NoMatch { addr, available: 0 })?,
            );
            let ops = if matches!(sz, 1 | 2 | 4 | 8) {
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![
                        Varnode {
                            space: CONST,
                            offset: u64::from(RAM.0),
                            size: 8,
                        },
                        Varnode {
                            space: REG,
                            offset: R_RBX,
                            size: 8,
                        },
                        Varnode {
                            space: REG,
                            offset: R_RAX,
                            size: sz,
                        },
                    ],
                    target_space: Some(RAM),
                    user_op: None,
                }]
            } else {
                vec![PcodeInst {
                    op: PcodeOp::Branch,
                    output: None,
                    inputs: vec![Varnode {
                        space: RAM,
                        offset: addr.offset,
                        size: 8,
                    }],
                    target_space: None,
                    user_op: None,
                }]
            };
            Ok(DecodedInst {
                addr,
                len: 1,
                delay_slot_bytes: 0,
                mnemonic: format!("st{sz}"),
                operands_text: String::new(),
                ops,
                next_context: ctx,
                context_commits: Vec::new(),
            })
        }
    }

    struct CompiledStoreEntry {
        _jit: JitEngine,
        entry: JitEntryFn,
    }

    fn compile_store_entry(width: u8) -> CompiledStoreEntry {
        let dec: Arc<dyn Decoder> = StoreWidthIsa::new();
        let mut emu = Emulator::new(dec, EmulatorConfig::default());
        emu.mmu_mut()
            .map_range(
                Address::new(RAM, CODE_BASE),
                0x2000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(RAM, CODE_BASE), &[width, 0x09], true)
            .expect("write code");
        emu.set_pc(Address::new(RAM, CODE_BASE));
        emu.set_reg("RBX", u128::from(DATA_PAGE)).expect("rbx");
        emu.set_shadow_mode(ShadowTagMode::BitExact);
        // Set non-uniform byte taint so Tier-2 compiles general `SHADOW_MODE_BITEXACT_INLINE`.
        emu.shadow_mut().set_reg_byte(R_RAX as usize, 1);
        let mut jit = JitEngine::new(JitConfig {
            enable_t1: false,
            enable_t2: true,
            enable_chaining: false,
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: 0,
            },
            ..JitConfig::default()
        })
        .expect("jit");
        assert_eq!(jit.run(&mut emu, 2).expect("compile"), EmuExit::StepLimit);
        assert_eq!(jit.stats().tier2_insns, 2);
        let cache = jit.code_cache().expect("cache");
        let entry = [
            SHADOW_MODE_BITEXACT_INLINE,
            SHADOW_MODE_BITEXACT_UNIFORM4,
            SHADOW_MODE_BITEXACT_UNIFORM8,
        ]
        .into_iter()
        .find_map(|mode| {
            let key = CompactBlockKey::with_mode(
                CODE_BASE,
                ContextState::ZERO,
                &SPEC_DIGEST,
                0,
                0,
                0,
                mode,
            );
            cache.get(&key).and_then(|blk| cache.resolve_entry(blk))
        })
        .expect("compiled inline shadow entry");
        CompiledStoreEntry { _jit: jit, entry }
    }

    #[derive(Clone, Copy)]
    struct LaneSpec {
        width: u8,
        guest_addr: u64,
        byte_idx: usize,
        shift: u32,
        lane_mask: u8,
        patterns: [u8; 4],
    }

    fn run_inline_shadow_lanes(width: u8, lanes: &[LaneSpec], iters: usize) {
        let compiled = compile_store_entry(width);
        let entry_fn = compiled.entry;
        let plane = AtomicShadowPlane::new(ShadowTagMode::BitExact);
        // Materialize the 512-byte bitmap for `DATA_PAGE` (`pfn = 2`) then clear it to zero.
        plane.store(DATA_PAGE + 0x0FF8, 1);
        plane.store(DATA_PAGE + 0x0FF8, 0);
        let page_arc = plane.bitexact_page_arc(DATA_PFN as u64).expect("page arc");
        let bitmap_addr = page_arc.as_ptr().addr();
        let entry_addr = entry_fn as usize;
        let barrier = Barrier::new(lanes.len());

        std::thread::scope(|scope| {
            for &lane in lanes {
                let b = &barrier;
                let page = Arc::clone(&page_arc);
                scope.spawn(move || {
                    let mut regs = [0u8; 256];
                    let mut unique = [0u8; 256];
                    let mut reg_shadow = [0u8; 64];
                    let mut data_page = [0u8; 4_096];
                    let mut tlb_r = [NativeTlbEntry::INVALID; DEFAULT_TLB_ENTRIES];
                    let mut tlb_w = [NativeTlbEntry::INVALID; DEFAULT_TLB_ENTRIES];
                    let mut tlb_rw = [NativeTlbEntry::INVALID; DEFAULT_TLB_ENTRIES];
                    let ram_entry = NativeTlbEntry {
                        tag: DATA_PAGE,
                        addend: data_page
                            .as_mut_ptr()
                            .addr()
                            .wrapping_sub(DATA_PAGE as usize),
                    };
                    tlb_r[DATA_PFN] = ram_entry;
                    tlb_w[DATA_PFN] = ram_entry;
                    tlb_rw[DATA_PFN] = ram_entry;
                    let mut stlb = [NativeTlbEntry::INVALID; SHADOW_TLB_ENTRIES];
                    stlb[DATA_PFN] = NativeTlbEntry {
                        tag: DATA_PAGE,
                        addend: bitmap_addr,
                    };
                    regs[R_RBX as usize..R_RBX as usize + 8]
                        .copy_from_slice(&lane.guest_addr.to_le_bytes());
                    let mut frame = ShadowJitFrame::new(JitContext {
                        regs_ptr: regs.as_mut_ptr(),
                        regs_len: regs.len(),
                        unique_ptr: unique.as_mut_ptr(),
                        unique_len: unique.len(),
                        emu_ptr: core::ptr::null_mut(),
                        next_pc: CODE_BASE,
                        next_ctx_w0: 0,
                        exit_reason: 0,
                        insns_executed: 0,
                        icount_budget: 1,
                        helper_table: &raw const JIT_HELPERS,
                        tlb_read: tlb_r.as_ptr(),
                        tlb_write: tlb_w.as_ptr(),
                        tlb_mask: (DEFAULT_TLB_ENTRIES - 1) as u64,
                        shadow_nonzero_mask: 0,
                        tlb_rw: tlb_rw.as_ptr(),
                    });
                    frame.reg_shadow_bits = reg_shadow.as_mut_ptr();
                    frame.shadow_tlb = stlb.as_ptr();
                    // SAFETY: `entry_addr` came from `JitCodeCache::resolve_entry` on `_jit`, which
                    // stays live and unmutated for the entire `thread::scope`.
                    let func: JitEntryFn = unsafe { core::mem::transmute(entry_addr) };
                    let _leader = b.wait();
                    for iter in 0..iters {
                        let pat = lane.patterns[iter % lane.patterns.len()];
                        reg_shadow[0] = pat;
                        frame.ctx.next_pc = CODE_BASE;
                        frame.ctx.exit_reason = 0;
                        frame.ctx.insns_executed = 0;
                        frame.ctx.icount_budget = 2;
                        // SAFETY: `frame` is exclusively owned by this thread; `regs`, `unique`,
                        // `data_page`, and TLBs are thread-local; `page_arc` holds `[AtomicU8; 512]`
                        // accessed solely via Cranelift atomic instructions in `emit_store_to_ptr`.
                        let raw =
                            unsafe { invoke_jit_entry(func, ExecTier::Tier2, frame.as_ctx_ptr()) };
                        let reason = JitExitReason::from_u32(raw);
                        assert!(
                            matches!(
                                reason,
                                JitExitReason::NextBlock | JitExitReason::BudgetExhausted
                            ),
                            "width={} expected inline fast path, got {reason:?}",
                            lane.width
                        );
                        assert_eq!(frame.ctx.insns_executed, 2);
                        let observed = (page[lane.byte_idx].load(Ordering::SeqCst) >> lane.shift)
                            & lane.lane_mask;
                        assert_eq!(
                            observed,
                            pat & lane.lane_mask,
                            "width={} lane bit {} lost update at iter {iter}",
                            lane.width,
                            lane.shift
                        );
                    }
                });
            }
        });

        for &lane in lanes {
            let expected = lane.patterns[(iters - 1) % lane.patterns.len()] & lane.lane_mask;
            let got =
                (page_arc[lane.byte_idx].load(Ordering::SeqCst) >> lane.shift) & lane.lane_mask;
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn inline_atomic_shadow_stores_preserve_adjacent_bits_under_contention() {
        const ITERS: usize = 8_000;
        // 8 threads hammering the 8 distinct bits of shadow byte 0 (`size = 1`, `atomic_rmw`).
        let lanes1: Vec<LaneSpec> = (0..8u32)
            .map(|bit| LaneSpec {
                width: 1,
                guest_addr: DATA_PAGE + u64::from(bit),
                byte_idx: 0,
                shift: bit,
                lane_mask: 0x01,
                patterns: if (bit & 1) == 0 {
                    [1, 0, 1, 1]
                } else {
                    [0, 1, 0, 0]
                },
            })
            .collect();
        run_inline_shadow_lanes(1, &lanes1, ITERS);

        // 4 threads hammering disjoint 2-bit lanes of shadow byte 0 (`size = 2`, `atomic_cas`).
        let lanes2: Vec<LaneSpec> = (0..4u32)
            .map(|i| LaneSpec {
                width: 2,
                guest_addr: DATA_PAGE + u64::from(i * 2),
                byte_idx: 0,
                shift: i * 2,
                lane_mask: 0x03,
                patterns: [0b01, 0b10, 0b11, (i as u8) ^ 0b01],
            })
            .collect();
        run_inline_shadow_lanes(2, &lanes2, ITERS);

        // 2 threads hammering disjoint nibbles of shadow byte 0 (`size = 4`, `atomic_cas`).
        let lanes4 = [
            LaneSpec {
                width: 4,
                guest_addr: DATA_PAGE,
                byte_idx: 0,
                shift: 0,
                lane_mask: 0x0F,
                patterns: [0x5, 0xA, 0xF, 0x5],
            },
            LaneSpec {
                width: 4,
                guest_addr: DATA_PAGE + 4,
                byte_idx: 0,
                shift: 4,
                lane_mask: 0x0F,
                patterns: [0xA, 0x5, 0x0, 0xA],
            },
        ];
        run_inline_shadow_lanes(4, &lanes4, ITERS);

        // 4 threads hammering adjacent full shadow bytes (`size = 8`, `atomic_store`).
        let lanes8: Vec<LaneSpec> = (0..4usize)
            .map(|i| LaneSpec {
                width: 8,
                guest_addr: DATA_PAGE + (i as u64) * 8,
                byte_idx: i,
                shift: 0,
                lane_mask: 0xFF,
                patterns: [0x00, 0x55, 0xAA, 0xC0 | (i as u8)],
            })
            .collect();
        run_inline_shadow_lanes(8, &lanes8, ITERS);
    }

    #[test]
    fn jit_shared_atomic_shadow_plane_multi_thread_end_to_end() {
        let shared_plane = Arc::new(AtomicShadowPlane::new(ShadowTagMode::BitExact));
        shared_plane.store(DATA_PAGE + 0x0FF8, 1);
        shared_plane.store(DATA_PAGE + 0x0FF8, 0);
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            for lane in 0..4u64 {
                let plane = Arc::clone(&shared_plane);
                let b = &barrier;
                scope.spawn(move || {
                    let dec: Arc<dyn Decoder> = StoreWidthIsa::new();
                    let mut emu = Emulator::new(dec, EmulatorConfig::default());
                    emu.mmu_mut()
                        .map_range(
                            Address::new(RAM, CODE_BASE),
                            0x2000,
                            PagePerm::RWX | PagePerm::INIT,
                        )
                        .expect("map");
                    emu.mmu_mut()
                        .write_bytes_raw(Address::new(RAM, CODE_BASE), &[1, 0x09], true)
                        .expect("code");
                    emu.set_shadow_mode(ShadowTagMode::BitExact);
                    emu.shadow_mut().plane = plane;
                    emu.set_reg("RBX", u128::from(DATA_PAGE + lane))
                        .expect("rbx");
                    let mut jit = JitEngine::new(JitConfig {
                        enable_t1: false,
                        enable_t2: true,
                        policy: TierPolicy::Deterministic {
                            t1_threshold: u64::MAX,
                            t2_threshold: 0,
                        },
                        ..JitConfig::default()
                    })
                    .expect("jit");
                    let _leader = b.wait();
                    for iter in 0..500u32 {
                        let tag = u32::from(iter == 499 || (iter & 1) == 0);
                        emu.shadow_mut().set_reg_byte(R_RAX as usize, tag);
                        emu.set_pc(Address::new(RAM, CODE_BASE));
                        assert_eq!(jit.run(&mut emu, 2).expect("run"), EmuExit::StepLimit);
                    }
                    assert!(jit.stats().tier2_insns > 0);
                });
            }
        });
        assert_eq!(shared_plane.bitexact_load_mask(DATA_PAGE, 4), 0x0F);
    }
}
