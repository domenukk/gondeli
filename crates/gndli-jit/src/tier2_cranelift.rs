//! Tier-2 optimizing JIT backend powered by Cranelift `0.138` (`cranelift-codegen`,
//! `cranelift-frontend`, `cranelift-native`) — **never** `cranelift-jit`.
//!
//! Emits raw `MachBufferFinalized` machine-code bytes directly into `cit::JitPageArena`
//! (`SlabPoolClass::Hot`), compiles bounded multi-block [`SuperBlock`]s into a single Cranelift
//! function with internal CFG blocks, cross-block lazy flags (`J2`), single-branch inline TLB with
//! same-base probe coalescing (`J3` Stage A), single-counter `icount_budget` tracking (`J4`), and
//! direct patchable `CallConv::Tail` chaining exit stubs on `x86_64` and `aarch64` Unix (`J5`).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::sync::{Arc, OnceLock};

use cit::{TrapSiteRecord, with_compile_stack};
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block as ClifBlock, ExternalName, InstBuilder, Signature, SourceLoc,
    UserExternalName, UserFuncName, types,
};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, RelocTarget};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use gndli_core::{new_fast_map, new_fast_set};

use crate::abi::{
    JitExitReason, SHADOW_MODE_BITEXACT_INLINE, SHADOW_MODE_BITEXACT_SPECIALIZED, ctx_off,
};
use crate::error::JitError;
use crate::superblock::SuperBlock;
use crate::tier2_emit::{
    CHAIN_STUB_NS, ChainStubs, HelperSigs, InternalNodeTarget, LowerEnv, PinPlan, PinnedBucket,
    RegCache, RegionFlags, compute_pin_plan_superblock_ext, emit_const_exit, emit_direct_transfer,
    emit_mem_load_u, register_region,
};
use crate::tier2_fp_ext::HostFpCaps;
use crate::tier2_lazy::LazyFlags;
use crate::tier2_lower::lower_inst;
use crate::tier2_mem::{AddrBases, MruTlb};
use crate::tier2_pred::try_lower_pred_run;
use crate::tier2_shadow::{ShadowEnv, ShadowInit};
use crate::tier2_simd_fp::{VecPinPlan, compute_vec_pin_plan};
pub(crate) use crate::tier2_stubs::finalize_tier2_relocs;
use crate::tier2_stubs::{EXIT_STUB_BYTES, HAS_TAIL_CHAIN, InternalReloc};

/// Compiled Tier-2 machine-code artifact ready to publish into `cit::JitPageArena`.
#[derive(Debug)]
pub(crate) struct Tier2Artifact {
    pub(crate) code: Vec<u8>,
    pub(crate) stubs_base: usize,
    pub(crate) stub_targets: Vec<crate::tier2_stubs::Tier2StubTarget>,
    pub(crate) relocs: Vec<InternalReloc>,
    pub(crate) insn_count: u16,
    pub(crate) opt_op_count: usize,
    pub(crate) min_regs_bytes: usize,
    pub(crate) min_unique_bytes: usize,
    pub(crate) primary_byte_len: u64,
    pub(crate) covered_ranges: Vec<(u64, u64)>,
    pub(crate) trap_sites: Vec<TrapSiteRecord>,
}

impl Tier2Artifact {
    /// Total executable slot length in bytes (Cranelift body + padded exit stubs).
    #[must_use]
    pub(crate) fn total_len(&self) -> usize {
        if HAS_TAIL_CHAIN {
            self.stubs_base + self.stub_targets.len() * EXIT_STUB_BYTES
        } else {
            self.code.len()
        }
    }
}

struct CachedHostIsas {
    isa: Arc<dyn TargetIsa>,
    isa_no_licm: Arc<dyn TargetIsa>,
    isa_acyclic: Arc<dyn TargetIsa>,
    isa_acyc_none: Arc<dyn TargetIsa>,
    isa_huge: Arc<dyn TargetIsa>,
}

static HOST_ISAS: OnceLock<CachedHostIsas> = OnceLock::new();

/// Reusable Cranelift `0.138` compiler instance (holds shared `TargetIsa` handles, `Context`, and
/// `FunctionBuilderContext` to avoid re-allocating scratch tables per block).
pub(crate) struct CraneliftCompiler {
    isa: Arc<dyn TargetIsa>,
    /// Secondary ISA with `enable_licm=false` for high-register-pressure RW superblocks
    /// (`>= 6` pinned guest buckets on `x86_64`), where LICM hoisting cold TLB-miss expressions
    /// out of `miss_blk` causes inner-loop spills (including 64-bit guest ISAs capped at
    /// `MAX_PINNED_QWORDS = 8`).
    isa_no_licm: Arc<dyn TargetIsa>,
    /// Fast-compile ISA (`opt_level=speed`, `enable_licm=false`, `enable_alias_analysis=false`)
    /// for acyclic superblocks and large looping superblocks (`>= 140` ops) so code keeps
    /// e-graph cleanup and Ion regalloc without LICM/alias-analysis compile latency.
    isa_acyclic: Arc<dyn TargetIsa>,
    /// No-egraph Ion ISA (`opt_level=none`, `regalloc_algorithm=backtracking`) for acyclic
    /// superblocks (`< 256` `OptOp`s): skips mid-end e-graph saturation while retaining Ion
    /// register allocation and compact, fast code (since `tier2_alu` emits immediate CLIF).
    isa_acyc_none: Arc<dyn TargetIsa>,
    /// Single-pass ISA (`opt_level=none`, `regalloc_algorithm=single_pass`) reserved for huge
    /// unrolled acyclic SIMD blocks (`>= 256` `OptOp`s) that would otherwise spend >10 ms in Ion.
    isa_huge: Arc<dyn TargetIsa>,
    clif_ctx: Context,
    fb_ctx: FunctionBuilderContext,
    next_func_id: u32,
}

impl core::fmt::Debug for CraneliftCompiler {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CraneliftCompiler")
            .field("triple", &self.isa.triple())
            .field("compiled_funcs", &self.next_func_id)
            .finish_non_exhaustive()
    }
}

impl CraneliftCompiler {
    /// Builds a native host [`CraneliftCompiler`] configured for fast, reloc-minimal W^X codegen.
    pub(crate) fn new() -> Result<Self, JitError> {
        let cached = if let Some(c) = HOST_ISAS.get() {
            c
        } else {
            let built = CachedHostIsas {
                isa: Self::build_isa("speed", true, true, false)?,
                isa_no_licm: Self::build_isa("speed", false, true, false)?,
                isa_acyclic: Self::build_isa("speed", false, false, false)?,
                isa_acyc_none: Self::build_isa("none", false, false, false)?,
                isa_huge: Self::build_isa("none", false, false, true)?,
            };
            HOST_ISAS.get_or_init(|| built)
        };
        Ok(Self {
            isa: Arc::clone(&cached.isa),
            isa_no_licm: Arc::clone(&cached.isa_no_licm),
            isa_acyclic: Arc::clone(&cached.isa_acyclic),
            isa_acyc_none: Arc::clone(&cached.isa_acyc_none),
            isa_huge: Arc::clone(&cached.isa_huge),
            clif_ctx: Context::new(),
            fb_ctx: FunctionBuilderContext::new(),
            next_func_id: 0,
        })
    }

    fn build_isa(
        opt_level: &str,
        enable_licm: bool,
        enable_alias: bool,
        fast_regalloc: bool,
    ) -> Result<Arc<dyn TargetIsa>, JitError> {
        let mut fb = settings::builder();
        let verifier = if cfg!(debug_assertions) {
            "true"
        } else {
            "false"
        };
        // Cranelift 0.138 `x64::inst::emit_return_call_common_sequence` explicitly asserts
        // `flags.preserve_frame_pointers()` when emitting `return_call`, so keep frame pointers
        // enabled whenever `CallConv::Tail` chaining is active.
        let preserve_fp = if HAS_TAIL_CHAIN { "true" } else { "false" };
        let licm_val = if enable_licm { "true" } else { "false" };
        let ra_val = if fast_regalloc {
            "single_pass"
        } else {
            "backtracking"
        };
        let alias_val = if enable_alias { "true" } else { "false" };
        let flags = [
            ("opt_level", opt_level),
            ("enable_licm", licm_val),
            ("enable_alias_analysis", alias_val),
            ("regalloc_algorithm", ra_val),
            ("is_pic", "true"),
            ("use_colocated_libcalls", "false"),
            ("enable_probestack", "true"),
            ("probestack_strategy", "inline"),
            ("preserve_frame_pointers", preserve_fp),
            ("unwind_info", "false"),
            ("enable_verifier", verifier),
        ];
        for (k, v) in flags {
            fb.set(k, v).map_err(|err| JitError::CompileFailed {
                tier: "tier2",
                pc: 0,
                detail: format!("cranelift flag `{k}` rejected: {err}"),
            })?;
        }
        let isa_builder = cranelift_native::builder().map_err(|msg| JitError::CompileFailed {
            tier: "tier2",
            pc: 0,
            detail: format!("cranelift native ISA unavailable: {msg}"),
        })?;
        #[cfg(target_arch = "x86_64")]
        let isa_builder = {
            let mut b = isa_builder;
            if std::is_x86_feature_detected!("popcnt") {
                let _ok = b.set("has_popcnt", "true");
            }
            if std::is_x86_feature_detected!("lzcnt") {
                let _ok = b.set("has_lzcnt", "true");
            }
            if std::is_x86_feature_detected!("sse4.1") {
                let _ok = b.set("has_sse41", "true");
            }
            if std::is_x86_feature_detected!("sse4.2") {
                let _ok = b.set("has_sse42", "true");
            }
            if std::is_x86_feature_detected!("bmi1") {
                let _ok = b.set("has_bmi1", "true");
            }
            if std::is_x86_feature_detected!("bmi2") {
                let _ok = b.set("has_bmi2", "true");
            }
            b
        };
        isa_builder
            .finish(settings::Flags::new(fb))
            .map_err(|err| JitError::CompileFailed {
                tier: "tier2",
                pc: 0,
                detail: format!("cranelift ISA finish failed: {err}"),
            })
    }

    /// Queries native host FP/SIMD instruction capabilities for the active Cranelift ISA.
    #[inline]
    #[must_use]
    pub(crate) fn host_fp_caps(&self) -> HostFpCaps {
        HostFpCaps::from_isa(&*self.isa)
    }

    /// Compiles a traced multi-block [`SuperBlock`] under `cit::with_compile_stack`.
    ///
    /// - `shadow_mode == 0` (`Off`): emits zero extra instructions.
    /// - `shadow_mode == SHADOW_MODE_BITEXACT_INLINE`: emits inline `BitExact` propagation.
    /// - Any other non-zero `shadow_mode`: emits a single entry guard on
    ///   `JitContext::shadow_nonzero_mask != 0` that bails out cleanly to Tier-0.
    pub(crate) fn compile_superblock(
        &mut self,
        sb: &SuperBlock,
        shadow_mode: u8,
        entry_reg_shadow: Option<&[u8]>,
        build_pc_map: bool,
    ) -> Result<Tier2Artifact, JitError> {
        let entry_pc = sb.entry_pc;
        let func_id = self.next_func_id;
        self.next_func_id = self.next_func_id.wrapping_add(1);
        let has_loop = sb.nodes.iter().any(|n| n.loop_weight > 1);
        let shadow_inline =
            (SHADOW_MODE_BITEXACT_INLINE..=SHADOW_MODE_BITEXACT_SPECIALIZED).contains(&shadow_mode);
        let pin_plan = compute_pin_plan_superblock_ext(sb, !shadow_inline);
        let pin_plan_hint = has_loop
            && sb.has_load_ram
            && sb.has_store_ram
            && cfg!(not(target_arch = "aarch64"))
            && pin_plan.buckets.len() >= 6;
        let isa = if !has_loop && !shadow_inline {
            if sb.total_opt_ops >= 256 {
                Arc::clone(&self.isa_huge)
            } else if sb.has_float && sb.total_opt_ops < 192 {
                Arc::clone(&self.isa_acyclic)
            } else {
                Arc::clone(&self.isa_acyc_none)
            }
        } else if !shadow_inline && sb.total_opt_ops >= 140 {
            Arc::clone(&self.isa_acyclic)
        } else if pin_plan_hint {
            Arc::clone(&self.isa_no_licm)
        } else {
            Arc::clone(&self.isa)
        };
        let clif_ctx = &mut self.clif_ctx;
        let fb_ctx = &mut self.fb_ctx;

        with_compile_stack(move || {
            clif_ctx.clear();
            let ptr_ty = isa.pointer_type();
            let helper_cc = isa.default_call_conv();
            // On x86_64 Unix, `CallConv::Tail` for `fn(*mut JitContext) -> u32` matches SystemV
            // (`rdi` arg, `rax` ret). On aarch64 Unix, Cranelift 0.138 `CallConv::Tail` passes
            // arg 0 and returns result 0 in `x2` (bridged by `engine::invoke_jit_entry` and
            // `tier2_stubs::encode_aarch64_exit_fallback`).
            let entry_cc = if HAS_TAIL_CHAIN {
                CallConv::Tail
            } else {
                helper_cc
            };
            let mut sig = Signature::new(entry_cc);
            sig.params.push(AbiParam::new(ptr_ty));
            sig.returns.push(AbiParam::new(types::I32));
            clif_ctx.func.name = UserFuncName::user(0, func_id);
            clif_ctx.func.signature = sig;
            let base_loc = SourceLoc::new(0);
            let _base = clif_ctx.func.params.ensure_base_srcloc(base_loc);

            let fp_caps = HostFpCaps::from_isa(&*isa);
            let (min_regs_bytes, stub_targets, inst_meta) = {
                let mut builder = FunctionBuilder::new(&mut clif_ctx.func, fb_ctx);
                let out = build_superblock_function(
                    &mut builder,
                    sb,
                    pin_plan,
                    BuildSbAbi {
                        ptr_ty,
                        entry_cc,
                        helper_cc,
                        build_pc_map,
                        fp_caps,
                    },
                    shadow_mode,
                    entry_reg_shadow,
                );
                builder.seal_all_blocks();
                builder.finalize(isa.frontend_config());
                out
            };

            let mut ctrl = ControlPlane::default();
            clif_ctx
                .compile(&*isa, &mut ctrl)
                .map_err(|err| JitError::CompileFailed {
                    tier: "tier2",
                    pc: entry_pc,
                    detail: format!("{err:?}"),
                })?;

            let compiled = clif_ctx
                .compiled_code()
                .ok_or_else(|| JitError::CompileFailed {
                    tier: "tier2",
                    pc: entry_pc,
                    detail: "cranelift produced no compiled code".to_string(),
                })?;

            let code = compiled.buffer.data().to_vec();
            if code.is_empty() {
                return Err(JitError::CompileFailed {
                    tier: "tier2",
                    pc: entry_pc,
                    detail: "cranelift produced empty machine-code buffer".to_string(),
                });
            }
            let stubs_base = (code.len() + 7) & !7;
            let user_funcs = clif_ctx.func.params.user_named_funcs();

            let mut relocs = Vec::with_capacity(compiled.buffer.relocs().len());
            for r in compiled.buffer.relocs() {
                match &r.target {
                    RelocTarget::Label(lo) if lo.is_offset() => {
                        relocs.push(InternalReloc {
                            offset: r.offset as usize,
                            kind: r.kind,
                            target_offset: lo.as_offset() as usize,
                            addend: r.addend,
                        });
                    }
                    RelocTarget::ExternalName(ExternalName::User(uref)) => {
                        if HAS_TAIL_CHAIN
                            && let Some(&UserExternalName {
                                namespace: CHAIN_STUB_NS,
                                index,
                            }) = user_funcs.get(*uref)
                            && (index as usize) < stub_targets.len()
                        {
                            relocs.push(InternalReloc {
                                offset: r.offset as usize,
                                kind: r.kind,
                                target_offset: stubs_base + (index as usize) * EXIT_STUB_BYTES,
                                addend: r.addend,
                            });
                            continue;
                        }
                        return Err(JitError::Reloc(format!(
                            "unexpected external user Tier-2 relocation at +{}",
                            r.offset
                        )));
                    }
                    other => {
                        return Err(JitError::Reloc(format!(
                            "unexpected external Tier-2 relocation at +{}: {:?}",
                            r.offset, other
                        )));
                    }
                }
            }

            let code_len = u32::try_from(code.len()).map_err(|_err| JitError::CompileFailed {
                tier: "tier2",
                pc: entry_pc,
                detail: "compiled Tier-2 slot exceeds u32 length".to_string(),
            })?;
            let trap_sites = if build_pc_map {
                build_trap_sites(
                    compiled.buffer.get_srclocs_sorted(),
                    base_loc,
                    &inst_meta,
                    entry_pc,
                    code_len,
                )
            } else {
                Vec::new()
            };

            Ok(Tier2Artifact {
                code,
                stubs_base,
                stub_targets,
                relocs,
                insn_count: sb.nodes[0].opt.insts.len() as u16,
                opt_op_count: sb.total_opt_ops,
                min_regs_bytes,
                min_unique_bytes: sb.min_unique_bytes,
                primary_byte_len: sb.primary_byte_len,
                covered_ranges: sb.covered_ranges.clone(),
                trap_sites,
            })
        })
    }
}

fn build_trap_sites(
    srclocs: &[cranelift_codegen::MachSrcLoc],
    base_loc: SourceLoc,
    inst_meta: &[(u64, u16)],
    entry_pc: u64,
    code_len: u32,
) -> Vec<TrapSiteRecord> {
    let mut sites: Vec<TrapSiteRecord> = Vec::with_capacity(srclocs.len().min(inst_meta.len()) + 1);
    let mut last_end = 0u32;
    for sl in srclocs {
        if sl.end <= sl.start || sl.end > code_len {
            continue;
        }
        let expanded = if sl.loc.is_rel() {
            sl.loc.relocate(base_loc)
        } else {
            sl.loc.as_abs()
        };
        let bits = expanded.bits();
        let Some(meta_idx) = bits.checked_sub(1) else {
            continue;
        };
        let Some(&(guest_pc, insn_idx)) = inst_meta.get(meta_idx as usize) else {
            continue;
        };
        if sl.end <= last_end {
            continue;
        }
        if sl.start > last_end && sites.is_empty() {
            sites.push(TrapSiteRecord {
                native_end_off: sl.start,
                guest_pc: entry_pc,
                pcode_sub_idx: 0,
                insns_retired_in_passage: 0,
                live_reg_flush_id: 0,
            });
        }
        if let Some(prev) = sites.last_mut()
            && prev.guest_pc == guest_pc
            && prev.insns_retired_in_passage == insn_idx
        {
            prev.native_end_off = sl.end;
        } else {
            sites.push(TrapSiteRecord {
                native_end_off: sl.end,
                guest_pc,
                pcode_sub_idx: 0,
                insns_retired_in_passage: insn_idx,
                live_reg_flush_id: 0,
            });
        }
        last_end = sl.end;
    }
    if last_end < code_len {
        let (tail_pc, tail_idx) = sites
            .last()
            .map_or((entry_pc, 0), |s| (s.guest_pc, s.insns_retired_in_passage));
        sites.push(TrapSiteRecord {
            native_end_off: code_len,
            guest_pc: tail_pc,
            pcode_sub_idx: 0,
            insns_retired_in_passage: tail_idx,
            live_reg_flush_id: 0,
        });
    }
    sites
}

struct BuildSbAbi {
    ptr_ty: types::Type,
    entry_cc: CallConv,
    helper_cc: CallConv,
    build_pc_map: bool,
    fp_caps: HostFpCaps,
}

fn build_superblock_function(
    b: &mut FunctionBuilder<'_>,
    sb: &SuperBlock,
    pin_plan: PinPlan,
    abi: BuildSbAbi,
    shadow_mode: u8,
    entry_reg_shadow: Option<&[u8]>,
) -> (
    usize,
    Vec<crate::tier2_stubs::Tier2StubTarget>,
    Vec<(u64, u16)>,
) {
    let BuildSbAbi {
        ptr_ty,
        entry_cc,
        helper_cc,
        build_pc_map,
        fp_caps,
    } = abi;
    let shadow_inline =
        (SHADOW_MODE_BITEXACT_INLINE..=SHADOW_MODE_BITEXACT_SPECIALIZED).contains(&shadow_mode);
    let shadow_guard = shadow_mode != 0 && !shadow_inline;
    let vec_pin_plan = if shadow_inline {
        VecPinPlan::default()
    } else {
        compute_vec_pin_plan(sb, &pin_plan)
    };
    let mut min_regs_bytes = pin_plan.min_regs_bytes.max(vec_pin_plan.min_regs_bytes);

    let vm = register_region(b, 1, "vm_state").with_aligned(true);
    let flags = RegionFlags {
        vm,
        vm_ro: vm.with_readonly(true),
        regs: register_region(b, 2, "guest_regs"),
        unique: register_region(b, 3, "unique"),
        tlb: register_region(b, 4, "tlb").with_aligned(true),
        mem: register_region(b, 5, "guest_mem"),
    };

    let use_preserve_all = cfg!(all(target_arch = "x86_64", unix));
    let mem_helper_cc = if use_preserve_all {
        CallConv::PreserveAll
    } else {
        helper_cc
    };
    let sigs = import_helper_sigs(b, ptr_ty, mem_helper_cc);
    // Uniform inline-shadow variants (`0x82`/`0x83`) exit to `JitEngine` on block leave so entry
    // uniformity is re-verified; `0x84` emits its own prologue guard so tail-chaining is sound.
    let allow_tail_chain = entry_cc == CallConv::Tail
        && (shadow_mode <= SHADOW_MODE_BITEXACT_INLINE
            || shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED);
    let chain_stubs = if allow_tail_chain {
        let mut tail_sig = Signature::new(CallConv::Tail);
        tail_sig.params.push(AbiParam::new(ptr_ty));
        tail_sig.returns.push(AbiParam::new(types::I32));
        Some(ChainStubs {
            tail_sig: b.import_signature(tail_sig),
            by_target: new_fast_map(),
            ordered_targets: Vec::new(),
        })
    } else {
        None
    };

    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.set_srcloc(SourceLoc::new(0));

    let ctx_ptr = b.block_params(entry)[0];
    if shadow_guard {
        let shadow_mask = b.ins().load(
            types::I64,
            flags.vm,
            ctx_ptr,
            ctx_off::SHADOW_NONZERO_MASK as i32,
        );
        let is_tainted = b.ins().icmp_imm_s(IntCC::NotEqual, shadow_mask, 0);
        let taint_blk = b.create_block();
        b.set_cold_block(taint_blk);
        let clean_blk = b.create_block();
        b.ins().brif(is_tainted, taint_blk, &[], clean_blk, &[]);
        b.switch_to_block(taint_blk);
        let pc_val = b.ins().iconst(types::I64, sb.entry_pc as i64);
        b.ins()
            .store(flags.vm, pc_val, ctx_ptr, ctx_off::NEXT_PC as i32);
        let ctx_w0 = b.ins().iconst(types::I32, i64::from(sb.entry_ctx.words[0]));
        b.ins()
            .store(flags.vm, ctx_w0, ctx_ptr, ctx_off::NEXT_CTX_W0 as i32);
        let code = b
            .ins()
            .iconst(types::I32, JitExitReason::BailoutToInterp as i64);
        b.ins()
            .store(flags.vm, code, ctx_ptr, ctx_off::EXIT_REASON as i32);
        b.ins().return_(&[code]);
        b.switch_to_block(clean_blk);
    }
    let regs_ptr = b
        .ins()
        .load(ptr_ty, flags.vm_ro, ctx_ptr, ctx_off::REGS_PTR as i32);
    let has_loop = sb.nodes.iter().any(|n| n.loop_weight > 1);
    let unique_ptr = ((sb.needs_unique_ptr
        && (!has_loop || shadow_inline || superblock_loop_needs_unique(sb)))
        || (shadow_inline && sb.needs_unique_ptr_for_shadow))
        .then(|| {
            b.ins()
                .load(ptr_ty, flags.vm_ro, ctx_ptr, ctx_off::UNIQUE_PTR as i32)
        });
    let init_budget = b
        .ins()
        .load(types::I64, flags.vm, ctx_ptr, ctx_off::ICOUNT_BUDGET as i32);

    // Under inline shadow, check the entry group budget before loading pinned/shadow state so
    // an early `BudgetExhausted` exit needs zero shadow flushes and avoids extending initial
    // flag-shadow live ranges. Non-shadow loops keep the check immediately before `body_blocks[0]`
    // so Cranelift's block layout and register allocation stay optimal on tight RW loops.
    if shadow_inline {
        let entry_needed = sb.nodes[0].entry_budget as i64;
        let oob_entry = b.create_block();
        b.set_cold_block(oob_entry);
        let post_budget_entry = b.create_block();
        let low_entry = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, init_budget, entry_needed);
        b.ins()
            .brif(low_entry, oob_entry, &[], post_budget_entry, &[]);
        b.switch_to_block(oob_entry);
        let oob_pc = b.ins().iconst(types::I64, sb.entry_pc as i64);
        b.ins()
            .store(flags.vm, oob_pc, ctx_ptr, ctx_off::NEXT_PC as i32);
        let oob_ctx = b.ins().iconst(types::I32, i64::from(sb.entry_ctx.words[0]));
        b.ins()
            .store(flags.vm, oob_ctx, ctx_ptr, ctx_off::NEXT_CTX_W0 as i32);
        let oob_code = b
            .ins()
            .iconst(types::I32, JitExitReason::BudgetExhausted as i64);
        b.ins()
            .store(flags.vm, oob_code, ctx_ptr, ctx_off::EXIT_REASON as i32);
        b.ins().return_(&[oob_code]);
        b.switch_to_block(post_budget_entry);
    }

    let budget_var = b.declare_var(types::I64);
    b.def_var(budget_var, init_budget);
    let use_ro_mru =
        !shadow_inline && (cfg!(target_arch = "aarch64") || pin_plan.buckets.len() <= 4);
    let mru_tlb = MruTlb::new_with_mode(
        b,
        ptr_ty,
        sb.has_load_ram,
        sb.has_store_ram,
        has_loop || shadow_inline,
        use_ro_mru,
    );
    let smc_var = if sb.needs_smc_var || (shadow_inline && sb.has_store_ram) {
        let v = b.declare_var(types::I32);
        let zero_i32 = b.ins().iconst(types::I32, 0);
        b.def_var(v, zero_i32);
        Some(v)
    } else {
        None
    };

    // Note: `regs_len`/`unique_len` runtime checks are omitted (`J4`) because `engine.rs` sizes
    // both buffers to `cache.max_*_bytes()` before every native entry (covering all chained
    // targets). `tlb_read`/`tlb_write` are likewise guaranteed non-null by `NativeTlb`.
    let shadow = if shadow_inline {
        let shadow_reg = register_region(b, 6, "shadow_regs");
        let shadow_mem = register_region(b, 7, "shadow_mem");
        Some(ShadowEnv::new(
            b,
            ShadowInit {
                sb,
                pin_plan: &pin_plan,
                ctx_ptr,
                ptr_ty,
                helper_cc: mem_helper_cc,
                shadow_mode,
                entry_reg_shadow,
                vm: flags.vm,
                vm_ro: flags.vm_ro,
                tlb: flags.tlb,
                shadow_reg,
                shadow_mem,
            },
        ))
    } else {
        None
    };
    if let Some(sh) = &shadow {
        min_regs_bytes = min_regs_bytes.max(sh.min_regs_bytes());
        if shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED && sh.has_entry_guard() {
            let bail_blk = b.create_block();
            b.set_cold_block(bail_blk);
            sh.emit_const_guard(b, ctx_ptr, bail_blk);
            let cur_blk = b.current_block().expect("active block after guard");
            b.switch_to_block(bail_blk);
            let pc_val = b.ins().iconst(types::I64, sb.entry_pc as i64);
            b.ins()
                .store(flags.vm, pc_val, ctx_ptr, ctx_off::NEXT_PC as i32);
            let ctx_w0 = b.ins().iconst(types::I32, i64::from(sb.entry_ctx.words[0]));
            b.ins()
                .store(flags.vm, ctx_w0, ctx_ptr, ctx_off::NEXT_CTX_W0 as i32);
            let code = b
                .ins()
                .iconst(types::I32, JitExitReason::BailoutToInterp as i64);
            b.ins()
                .store(flags.vm, code, ctx_ptr, ctx_off::EXIT_REASON as i32);
            b.ins().return_(&[code]);
            b.switch_to_block(cur_blk);
        }
    }

    let pin_shift = pin_plan.pin_shift;
    let pin_bytes = 1u8 << pin_shift;
    let pin_stride = u32::from(pin_bytes);
    let mut pinned = new_fast_map();
    let mut pinned_written = Vec::new();
    for (q, written) in pin_plan.buckets {
        let val = emit_mem_load_u(b, flags.regs, regs_ptr, (q * pin_stride) as i32, pin_bytes);
        let var = b.declare_var(types::I64);
        b.def_var(var, val);
        let write_through = !shadow_inline && pin_plan.write_through.contains(&q);
        if written && !write_through {
            pinned_written.push((q, var));
        }
        pinned.insert(q, PinnedBucket { var, write_through });
    }
    let mut vec_pinned = new_fast_map();
    let mut vec_pinned_written = Vec::new();
    for (off, written) in vec_pin_plan.slots {
        let val = b.ins().load(types::I64X2, flags.regs, regs_ptr, off as i32);
        let var = b.declare_var(types::I64X2);
        b.def_var(var, val);
        if written {
            vec_pinned_written.push((off, var));
        }
        vec_pinned.insert(off, var);
    }

    // Create one post-budget body block per superblock node (plus optional post-load-prefix block
    // for multi-predecessor nodes whose leading loads precede a flag-killing instruction).
    let body_blocks: Vec<ClifBlock> = (0..sb.nodes.len()).map(|_| b.create_block()).collect();
    let post_load_blocks: Vec<Option<ClifBlock>> = sb
        .nodes
        .iter()
        .enumerate()
        .map(|(idx, node)| {
            let is_multi = idx == 0 || !node.is_single_pred();
            (is_multi && node.load_prefix_len > 0 && node.in_edge_count <= 4)
                .then(|| b.create_block())
        })
        .collect();
    let mut internal_nodes = new_fast_map();
    for &idx in &sb.rpo {
        let node = &sb.nodes[idx];
        let post_load_blk = post_load_blocks[idx];
        let load_prefix_insts = if post_load_blk.is_some() {
            node.opt.insts[..node.load_prefix_len].to_vec()
        } else {
            Vec::new()
        };
        internal_nodes.insert(
            node.opt.entry_pc,
            InternalNodeTarget {
                node_idx: idx,
                body_blk: body_blocks[idx],
                entry_budget: node.entry_budget,
                loop_weight: node.loop_weight,
                rpo_pos: node.rpo_pos,
                single_pred: idx != 0 && node.is_single_pred(),
                dead_in_local: node.dead_in_local.clone(),
                post_load_blk,
                load_prefix_insts,
                dead_after_load_prefix: node.dead_after_load_prefix.clone(),
            },
        );
    }
    let mut incoming_state = Vec::with_capacity(sb.nodes.len());
    incoming_state.resize_with(sb.nodes.len(), || None);

    let shared_tail_blk = if shadow.is_none() && (!has_loop || sb.total_opt_ops >= 140) {
        let tb = b.create_block();
        b.set_cold_block(tb);
        b.append_block_param(tb, types::I64);
        b.append_block_param(tb, types::I32);
        b.append_block_param(tb, types::I32);
        b.append_block_param(tb, types::I64);
        Some(tb)
    } else {
        None
    };

    let mut env = LowerEnv {
        ctx_ptr,
        cached_regs_ptr: (!has_loop).then_some(regs_ptr),
        unique_ptr,
        ptr_ty,
        flags,
        sigs,
        smc_var,
        budget_var,
        pinned,
        pin_shift,
        pinned_written,
        vec_pinned,
        vec_pinned_written,
        vec_uniques: new_fast_map(),
        fp_caps,
        reg_cache: RegCache::default(),
        ssa_uniques: new_fast_set(),
        unique_vars: new_fast_map(),
        lazy: LazyFlags::default(),
        flag_bytes: sb.flag_bytes.clone(),
        mru_tlb,
        tlb_cache: Vec::new(),
        addr_bases: AddrBases::default(),
        reg_versions: new_fast_map(),
        chain_stubs,
        internal_nodes,
        incoming_state,
        peeled_edges: 0,
        cur_loop_weight: 1,
        cur_hoist_budget: false,
        cur_rpo_pos: 0,
        cur_inst_pc: 0,
        #[cfg(all(target_arch = "x86_64", unix))]
        use_preserve_all,
        addr_mask: sb.addr_mask,
        entry_ctx_w0: sb.entry_ctx.words[0],
        strict_fp: sb.strict_fp,
        shared_tail_blk,
        shadow,
    };

    if shadow_inline {
        b.ins().jump(body_blocks[0], &[]);
    } else {
        let entry_needed = sb.nodes[0].entry_budget as i64;
        let oob_entry = b.create_block();
        b.set_cold_block(oob_entry);
        let low_entry = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, init_budget, entry_needed);
        b.ins().brif(low_entry, oob_entry, &[], body_blocks[0], &[]);
        b.switch_to_block(oob_entry);
        let empty_lazy = LazyFlags::default();
        emit_const_exit(
            b,
            &env,
            &empty_lazy,
            sb.entry_pc,
            sb.entry_ctx.words[0],
            JitExitReason::BudgetExhausted,
            0,
        );
    }

    let mut inst_meta: Vec<(u64, u16)> = Vec::new();
    for &node_idx in &sb.rpo {
        let node = &sb.nodes[node_idx];
        env.cur_loop_weight = node.loop_weight;
        env.cur_hoist_budget = node.hoist_forward_budget;
        env.cur_rpo_pos = node.rpo_pos;
        let is_single = node_idx != 0 && node.is_single_pred();
        b.switch_to_block(body_blocks[node_idx]);
        env.reg_cache.entries.clear();
        env.addr_bases.clear();
        if let Some(sh) = &mut env.shadow {
            sh.cur_node_idx = node_idx;
            sh.clear_deferred_flags();
        }
        if is_single {
            if let Some(state) = env.incoming_state[node_idx].take() {
                env.lazy = state.lazy;
                env.tlb_cache = state.tlb_cache;
            } else {
                // Single-pred node whose sole predecessor edge was unreachable after a bailout.
                env.lazy.clear();
                env.tlb_cache.clear();
            }
        } else {
            env.lazy.clear();
            env.tlb_cache.clear();
        }

        let mut terminated = false;
        let split_at = post_load_blocks[node_idx].map_or(usize::MAX, |_| node.load_prefix_len);
        let mut ii = 0usize;
        while ii < node.opt.insts.len() {
            if ii == split_at
                && let Some(plb) = post_load_blocks[node_idx]
            {
                env.lazy.drop_dead_bytes(&node.dead_after_load_prefix);
                env.flush_lazy_regs_only(b);
                env.flush_reg_cache(b);
                b.ins().jump(plb, &[]);
                b.switch_to_block(plb);
                env.lazy.clear();
                env.tlb_cache.clear();
            }
            let stop = if ii < split_at {
                split_at.min(node.opt.insts.len())
            } else {
                node.opt.insts.len()
            };
            let consumed = try_lower_pred_run(
                b,
                &mut env,
                &node.opt.insts,
                ii,
                stop,
                build_pc_map.then_some(&mut inst_meta),
            );
            if consumed >= 2 {
                ii += consumed;
                continue;
            }
            let inst = &node.opt.insts[ii];
            if build_pc_map {
                inst_meta.push((inst.pc, inst.insn_index));
                b.set_srcloc(SourceLoc::new(inst_meta.len() as u32));
            }
            if lower_inst(b, &mut env, inst) {
                terminated = true;
                break;
            }
            ii += 1;
        }
        if !terminated {
            let retired = node.opt.insts.len() as u64;
            emit_direct_transfer(
                b,
                &mut env,
                node.opt.fallthrough_pc,
                node.opt.fallthrough_ctx_w0,
                retired,
                false,
            );
        }
    }

    crate::tier2_ibtc::finalize_shared_tail_block(b, &env);
    let ordered = env.chain_stubs.map_or_else(Vec::new, |s| s.ordered_targets);
    (min_regs_bytes, ordered, inst_meta)
}

fn superblock_loop_needs_unique(sb: &SuperBlock) -> bool {
    let max_weight = sb.nodes.iter().map(|n| n.loop_weight).max().unwrap_or(1);
    if max_weight <= 1 {
        return false;
    }
    sb.nodes
        .iter()
        .filter(|n| n.loop_weight == max_weight)
        .any(|n| {
            n.opt.insts.iter().any(|inst| {
                let crate::pcode_opt::OptInstKind::Ops { ops, .. } = &inst.kind else {
                    return false;
                };
                crate::tier2_emit::has_overlapping_uniques(ops)
                    || (crate::pcode_passes::is_inst_intra_branch(ops)
                        && crate::pcode_passes::single_guard_skip_idx(ops).is_none())
            })
        })
}

fn import_helper_sigs(
    b: &mut FunctionBuilder<'_>,
    ptr_ty: types::Type,
    helper_cc: CallConv,
) -> HelperSigs {
    let void_ret = helper_cc == CallConv::PreserveAll;
    let mut s_ml = Signature::new(helper_cc);
    s_ml.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_ml.returns.push(AbiParam::new(types::I64));
    }

    let mut s_ms = Signature::new(helper_cc);
    s_ms.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_ms.returns.push(AbiParam::new(types::I32));
    }

    let mut s_sl = Signature::new(helper_cc);
    s_sl.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I32),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_sl.returns.push(AbiParam::new(types::I64));
    }

    let mut s_ss = Signature::new(helper_cc);
    s_ss.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I32),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_ss.returns.push(AbiParam::new(types::I32));
    }

    let mut s_sp = Signature::new(helper_cc);
    s_sp.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    if !void_ret {
        s_sp.returns.push(AbiParam::new(types::I32));
    }

    let mut s_zc = Signature::new(helper_cc);
    s_zc.params
        .extend([AbiParam::new(ptr_ty), AbiParam::new(types::I64)]);
    if !void_ret {
        s_zc.returns.push(AbiParam::new(types::I32));
    }

    let mut s_lp = Signature::new(helper_cc);
    s_lp.params
        .extend([AbiParam::new(ptr_ty), AbiParam::new(types::I64)]);
    if !void_ret {
        s_lp.returns.push(AbiParam::new(types::I64));
    }

    let mut s_sq = Signature::new(helper_cc);
    s_sq.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    if !void_ret {
        s_sq.returns.push(AbiParam::new(types::I32));
    }

    let mut s_sspan = Signature::new(helper_cc);
    s_sspan.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_sspan.returns.push(AbiParam::new(types::I32));
    }

    let mut s_ud128 = Signature::new(helper_cc);
    s_ud128.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    if !void_ret {
        s_ud128.returns.push(AbiParam::new(types::I64));
    }

    HelperSigs {
        mem_load: b.import_signature(s_ml),
        mem_store: b.import_signature(s_ms),
        space_load: b.import_signature(s_sl),
        space_store: b.import_signature(s_ss),
        store_pair: b.import_signature(s_sp),
        zero_cache_line: b.import_signature(s_zc),
        load_pair: b.import_signature(s_lp),
        store_quad: b.import_signature(s_sq),
        store_span: b.import_signature(s_sspan),
        udiv128: b.import_signature(s_ud128),
    }
}
