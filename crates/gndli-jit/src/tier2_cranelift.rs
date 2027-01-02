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
    CHAIN_STUB_NS, ChainStubs, InternalNodeTarget, LowerEnv, PinPlan, PinnedBucket, RegCache,
    RegionFlags, compute_pin_plan_superblock_ext, emit_const_exit, emit_direct_transfer,
    emit_mem_load_u, register_region,
};
use crate::tier2_fp_ext::HostFpCaps;
use crate::tier2_lazy::LazyFlags;
use crate::tier2_lower::lower_inst;
use crate::tier2_mem::{AddrBases, MruTlb};
use crate::tier2_pred::{try_lower_adj_mem_pair, try_lower_pred_run};
use crate::tier2_shadow::{ShadowEnv, ShadowInit};
use crate::tier2_simd_fp::{VecPinPlan, compute_vec_pin_plan};
pub(crate) use crate::tier2_stubs::finalize_tier2_relocs;
use crate::tier2_stubs::{EXIT_STUB_BYTES, HAS_TAIL_CHAIN, InternalReloc, import_helper_sigs};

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
    pub(crate) uses_pinned_abi: bool,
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
    /// Emit cold inline hugepage TLB fallback probes (only under guest paging).
    enable_huge_tlb: bool,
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
            enable_huge_tlb: false,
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
            if std::is_x86_feature_detected!("ssse3") {
                let _ok = b.set("has_ssse3", "true");
            }
            if std::is_x86_feature_detected!("sse4.1") {
                let _ok = b.set("has_sse41", "true");
            }
            if std::is_x86_feature_detected!("sse4.2") {
                let _ok = b.set("has_sse42", "true");
            }
            if std::is_x86_feature_detected!("avx") {
                let _ok = b.set("has_avx", "true");
            }
            if std::is_x86_feature_detected!("avx2") {
                let _ok = b.set("has_avx2", "true");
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

    /// Enables or disables cold inline hugepage TLB fallback probes for subsequent compiles
    /// (`true` only under guest paging, where `2 MiB` / `1 MiB` mappings can exist).
    #[inline]
    pub(crate) fn set_enable_huge_tlb(&mut self, enable: bool) {
        self.enable_huge_tlb = enable;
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
        pinned_abi: crate::pinned_abi::PinnedGprAbi,
        ras_hints: gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    ) -> Result<Tier2Artifact, JitError> {
        let entry_pc = sb.entry_pc;
        let enable_huge_tlb = self.enable_huge_tlb;
        let func_id = self.next_func_id;
        self.next_func_id = self.next_func_id.wrapping_add(1);
        let has_loop = sb.nodes.iter().any(|n| n.loop_weight > 1);
        let shadow_inline =
            (SHADOW_MODE_BITEXACT_INLINE..=SHADOW_MODE_BITEXACT_SPECIALIZED).contains(&shadow_mode);
        let expected_pin_shift: u8 = if sb.addr_mask <= 0xFFFF_FFFF { 2 } else { 3 };
        let effective_abi = if HAS_TAIL_CHAIN
            && shadow_mode == 0
            && pinned_abi.is_active()
            && pinned_abi.pin_shift == expected_pin_shift
        {
            pinned_abi
        } else {
            crate::pinned_abi::PinnedGprAbi::NONE
        };
        let pin_plan = compute_pin_plan_superblock_ext(sb, !shadow_inline, effective_abi);
        let total_pinned = pin_plan.buckets.len() + pin_plan.abi_hot_count;
        let pin_plan_hint = has_loop
            && sb.has_load_ram
            && sb.has_store_ram
            && cfg!(not(target_arch = "aarch64"))
            && total_pinned >= 5;
        let isa = if !has_loop && !shadow_inline {
            if sb.total_opt_ops >= 256 || (sb.addr_mask <= 0xFFFF_FFFF && !sb.has_float) {
                Arc::clone(&self.isa_huge)
            } else if sb.has_float && sb.total_opt_ops < 192 {
                Arc::clone(&self.isa_acyclic)
            } else {
                Arc::clone(&self.isa_acyc_none)
            }
        } else if !shadow_inline && sb.total_opt_ops >= 120 {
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
            if effective_abi.is_active() {
                for _ in 0..crate::pinned_abi::PINNED_GPR_COUNT {
                    sig.params.push(AbiParam::new(types::I64));
                }
            }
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
                        pinned_abi: effective_abi,
                        enable_huge_tlb,
                    },
                    shadow_mode,
                    entry_reg_shadow,
                    ras_hints,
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
                uses_pinned_abi: effective_abi.is_active(),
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

pub(crate) struct BuildSbAbi {
    pub(crate) ptr_ty: types::Type,
    pub(crate) entry_cc: CallConv,
    pub(crate) helper_cc: CallConv,
    pub(crate) build_pc_map: bool,
    pub(crate) fp_caps: HostFpCaps,
    pub(crate) pinned_abi: crate::pinned_abi::PinnedGprAbi,
    pub(crate) enable_huge_tlb: bool,
}

pub(crate) fn build_superblock_function(
    b: &mut FunctionBuilder<'_>,
    sb: &SuperBlock,
    pin_plan: PinPlan,
    abi: BuildSbAbi,
    shadow_mode: u8,
    entry_reg_shadow: Option<&[u8]>,
    ras_hints: gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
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
        pinned_abi,
        enable_huge_tlb,
    } = abi;
    let shadow_inline =
        (SHADOW_MODE_BITEXACT_INLINE..=SHADOW_MODE_BITEXACT_SPECIALIZED).contains(&shadow_mode);
    let shadow_guard = shadow_mode != 0 && !shadow_inline;
    let vec_pin_plan = if shadow_inline || !fp_caps.has_simd128 {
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
        rvv: register_region(b, 8, "rvv_bank"),
    };

    let use_preserve_all = cfg!(all(target_arch = "x86_64", unix));
    let mem_helper_cc = if use_preserve_all {
        CallConv::PreserveAll
    } else {
        helper_cc
    };
    let sigs = import_helper_sigs(b, ptr_ty, mem_helper_cc, helper_cc);
    // Uniform inline-shadow variants (`0x82`/`0x83`) exit to `JitEngine` on block leave so entry
    // uniformity is re-verified; `0x84` emits its own prologue guard so tail-chaining is sound.
    let allow_tail_chain = entry_cc == CallConv::Tail
        && (shadow_mode <= SHADOW_MODE_BITEXACT_INLINE
            || shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED);
    let chain_stubs = if allow_tail_chain {
        let mut tail_sig = Signature::new(CallConv::Tail);
        tail_sig.params.push(AbiParam::new(ptr_ty));
        if pinned_abi.is_active() {
            for _ in 0..crate::pinned_abi::PINNED_GPR_COUNT {
                tail_sig.params.push(AbiParam::new(types::I64));
            }
        }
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
    let ptr_load_flags = if sb.has_callother_inline {
        flags.vm
    } else {
        flags.vm_ro
    };
    let regs_ptr = b
        .ins()
        .load(ptr_ty, ptr_load_flags, ctx_ptr, ctx_off::REGS_PTR as i32);
    let has_loop = sb.nodes.iter().any(|n| n.loop_weight > 1);
    let unique_ptr = (!sb.has_callother_inline
        && ((sb.needs_unique_ptr
            && (!has_loop || shadow_inline || superblock_loop_needs_unique(sb)))
            || (shadow_inline && sb.needs_unique_ptr_for_shadow)))
        .then(|| {
            b.ins()
                .load(ptr_ty, ptr_load_flags, ctx_ptr, ctx_off::UNIQUE_PTR as i32)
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
    // Upper bound on pinned guest GPRs on non-AArch64 hosts that still keeps a secondary
    // read-only MRU TLB pair (`<= 8` spills on `x86_64` while `<= 6` cuts 2-stream warm time).
    const MAX_HOST_PINNED_FOR_RO_MRU: usize = 6;
    let total_pinned = pin_plan.buckets.len() + pin_plan.abi_hot_count;
    let use_ro_mru = !shadow_inline
        && (cfg!(target_arch = "aarch64") || total_pinned <= MAX_HOST_PINNED_FOR_RO_MRU);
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
    let mut abi_vars = [None; crate::pinned_abi::PINNED_GPR_COUNT];
    if pinned_abi.is_active() {
        min_regs_bytes = min_regs_bytes.max(pinned_abi.min_regs_bytes);
        for (idx, slot) in abi_vars.iter_mut().enumerate() {
            let arg_val = b.block_params(entry)[1 + idx];
            if (pin_plan.straddling_abi_mask & (1u8 << idx)) != 0 {
                crate::tier2_emit::emit_mem_store(
                    b,
                    flags.regs,
                    regs_ptr,
                    pinned_abi.offsets[idx] as i32,
                    arg_val,
                    pinned_abi.reg_width,
                );
            } else {
                let var = b.declare_var(types::I64);
                b.def_var(var, arg_val);
                *slot = Some(var);
                pinned.insert(
                    pinned_abi.bucket(idx),
                    PinnedBucket {
                        var,
                        write_through: false,
                    },
                );
            }
        }
    }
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
    let abi_tail_blk = if pinned_abi.is_active() && shadow.is_none() && chain_stubs.is_some() {
        let tb = b.create_block();
        b.set_cold_block(tb);
        b.append_block_param(tb, types::I64);
        b.append_block_param(tb, types::I32);
        b.append_block_param(tb, types::I32);
        Some(tb)
    } else {
        None
    };

    let mut env = LowerEnv {
        ctx_ptr,
        cached_regs_ptr: (!has_loop && !sb.has_callother_inline).then_some(regs_ptr),
        unique_ptr,
        ptr_ty,
        flags,
        sigs,
        smc_var,
        budget_var,
        pinned,
        pin_shift,
        pinned_written,
        pinned_abi,
        abi_vars,
        ras_hints,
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
        enable_huge_tlb,
        cold_mode: false,
        shared_tail_blk,
        abi_tail_blk,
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
            let dead_after = if ii < split_at && post_load_blocks[node_idx].is_some() {
                Some(&node.dead_after_load_prefix)
            } else {
                None
            };
            let fused_mem = try_lower_adj_mem_pair(
                b,
                &mut env,
                &node.opt.insts,
                ii,
                stop,
                dead_after,
                build_pc_map.then_some(&mut inst_meta),
            );
            if fused_mem >= 2 {
                ii += fused_mem;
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
