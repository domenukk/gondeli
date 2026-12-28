//! End-to-end decompilation pipeline orchestrator (`Decompiler`), Band-B feedback budget,
//! call-graph SCC wavefront execution, and semantic-collapse diagnostics.

use std::collections::BTreeMap;

use gndli_core::{Address, ProgramView};
use gndli_ir::{MidFunc, OptConfig, build_mid_func, build_mid_func_with_switches, run_pipeline};
use gndli_lift::LiftedFunction;
use gndli_sleigh::CompiledIsa;
use serde::{Deserialize, Serialize};

use crate::ast::{
    AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    DecompMetrics, PolishConfig, compute_metrics, polish_ast, sanitize_c_ident,
};
use crate::calls::{
    AbiInfo, RecoveredProto, TrivialKind, classify_trivial_lifted, infer_proto_from_mid,
    resolve_known_proto,
};
use crate::error::DecompError;
use crate::lower_ast::{LowerInput, lower_to_ast_with_index};
use crate::mirror_ir::mirror_mid_func;
use crate::print_c::{PrintCConfig, SourceMap, emit_c_func};
use crate::print_rs::emit_rs_func;
use crate::structure::{StructuringConfig, StructuringStats, structure_cfg};

/// Hard ceiling on outer Band-B feedback iterations per function (per audit §7.2).
pub const MAX_BAND_B_ITERS: usize = 4;

/// Threshold ratio above which `in_`/`unaff_`/`extraout_` temporaries trigger a diagnostic.
const SPURIOUS_ABI_WARN_RATIO: f64 = 0.20;

/// Non-fatal diagnostic emitted by [`Decompiler`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecompDiagnostic {
    /// Short machine-readable diagnostic code.
    pub code: String,
    /// Originating function or instruction address.
    pub addr: Address,
    /// Human-readable message.
    pub message: String,
}

/// Configuration for [`Decompiler`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecompileConfig {
    /// `gndli-ir` optimization pipeline configuration.
    pub ir_opt: OptConfig,
    /// Hybrid CFG structurer & SAILR deoptimization configuration.
    pub structuring: StructuringConfig,
    /// AST polish pass configuration.
    pub polish: PolishConfig,
    /// ISO C11 printer configuration.
    pub print_c: PrintCConfig,
    /// Whether to also emit Rust pseudocode (`rs_code`) alongside ISO C11.
    pub emit_rust: bool,
    /// Enable the trivial fast path (PLT stubs, jump thunks, nops, getters/setters).
    pub enable_trivial_fast_path: bool,
    /// Maximum outer Band-B feedback iterations (clamped to `1..=MAX_BAND_B_ITERS`).
    pub max_band_b_iters: usize,
    /// Optional calling convention override name.
    pub calling_conv: Option<String>,
    /// Policy controlling how statically linked CRT/libc bodies are handled (default `Keep`).
    #[serde(default)]
    pub static_stdlib_mode: crate::export::StaticStdlibMode,
}

impl Default for DecompileConfig {
    fn default() -> Self {
        Self {
            ir_opt: OptConfig::default(),
            structuring: StructuringConfig::default(),
            polish: PolishConfig::default(),
            print_c: PrintCConfig::default(),
            emit_rust: true,
            enable_trivial_fast_path: true,
            max_band_b_iters: MAX_BAND_B_ITERS,
            calling_conv: None,
            static_stdlib_mode: crate::export::StaticStdlibMode::Keep,
        }
    }
}

/// Complete deterministic output of decompiling one function.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecompileOutput {
    /// Emitted ISO C11 function text.
    pub c_code: String,
    /// Emitted Rust pseudocode text (empty if `DecompileConfig::emit_rust == false`).
    pub rs_code: String,
    /// Typed pre-emission AST (after polish passes).
    pub ast: AstFunc,
    /// Bidirectional `SourceMap` mapping `c_code` byte ranges / lines back to guest addresses.
    pub source_map: SourceMap,
    /// Objective quality metrics and semantic-collapse flags.
    pub metrics: DecompMetrics,
    /// Non-fatal diagnostics (including forwarded `gndli-ir` diagnostics and anomaly alerts).
    pub diagnostics: Vec<DecompDiagnostic>,
    /// Exact CFG structuring statistics.
    pub struct_stats: StructuringStats,
    /// Recovered function prototype (for propagation into callers).
    pub proto: RecoveredProto,
    /// Fast-path trivial classification.
    pub trivial_kind: TrivialKind,
}

/// Stateless, deterministic decompiler driver (holds only [`DecompileConfig`]).
#[derive(Clone, Debug, Default)]
pub struct Decompiler {
    config: DecompileConfig,
}

impl Decompiler {
    /// Create a new [`Decompiler`] with `config`.
    #[must_use]
    pub const fn new(config: DecompileConfig) -> Self {
        Self { config }
    }

    /// Borrow the active [`DecompileConfig`].
    #[must_use]
    pub const fn config(&self) -> &DecompileConfig {
        &self.config
    }

    /// Decompile a single [`LiftedFunction`] into ISO C11, optional Rust pseudocode, AST,
    /// `SourceMap`, and quality metrics.
    pub fn decompile_function(
        &self,
        lifted: &LiftedFunction,
        isa: &CompiledIsa,
        view: &ProgramView,
    ) -> Result<DecompileOutput, DecompError> {
        let empty = BTreeMap::new();
        self.decompile_function_with_protos(lifted, isa, view, &empty)
    }

    /// Decompile an already-built [`MidFunc`] (useful for unit tests and pre-optimized IR).
    pub fn decompile_mid_func(
        &self,
        mid: &MidFunc,
        isa: &CompiledIsa,
        view: &ProgramView,
        known_protos: &BTreeMap<Address, RecoveredProto>,
        lifted_op_count: usize,
    ) -> Result<DecompileOutput, DecompError> {
        let abi = self.resolve_abi(isa, view, mid.entry_addr);
        let proto = infer_proto_from_mid(mid, view, isa, &abi);
        self.finish_from_mid(FinishInput {
            mid,
            isa,
            view,
            abi: &abi,
            proto,
            known_protos,
            lifted_op_count,
            trivial_kind: TrivialKind::Normal,
            diagnostics: Vec::new(),
            prog_index: None,
        })
    }

    /// Decompile a single [`LiftedFunction`] using previously recovered callee prototypes.
    pub fn decompile_function_with_protos(
        &self,
        lifted: &LiftedFunction,
        isa: &CompiledIsa,
        view: &ProgramView,
        known_protos: &BTreeMap<Address, RecoveredProto>,
    ) -> Result<DecompileOutput, DecompError> {
        self.decompile_function_indexed(lifted, isa, view, known_protos, None)
    }

    fn decompile_function_indexed(
        &self,
        lifted: &LiftedFunction,
        isa: &CompiledIsa,
        view: &ProgramView,
        known_protos: &BTreeMap<Address, RecoveredProto>,
        prog_index: Option<&crate::display_ro::ProgramDecompIndex>,
    ) -> Result<DecompileOutput, DecompError> {
        match self.prepare_function(lifted, isa, view, prog_index)? {
            PreparedFunc::Trivial(out) => Ok(*out),
            PreparedFunc::Mid(prep) => self.finish_from_mid(FinishInput {
                mid: &prep.mid,
                isa,
                view,
                abi: &prep.abi,
                proto: prep.proto,
                known_protos,
                lifted_op_count: prep.lifted_op_count,
                trivial_kind: prep.trivial_kind,
                diagnostics: prep.diagnostics,
                prog_index,
            }),
        }
    }

    fn prepare_function(
        &self,
        lifted: &LiftedFunction,
        isa: &CompiledIsa,
        view: &ProgramView,
        prog_index: Option<&crate::display_ro::ProgramDecompIndex>,
    ) -> Result<PreparedFunc, DecompError> {
        if lifted.blocks.is_empty() {
            return Err(DecompError::InvalidCfg {
                entry: lifted.entry,
                detail: "lifted function contains zero basic blocks".to_string(),
            });
        }

        let abi = self.resolve_abi(isa, view, lifted.entry);
        let raw_name = view
            .function_at(lifted.entry)
            .filter(|f| !crate::export_rodata::is_mapping_symbol_name(&f.name))
            .map(|f| f.name.clone())
            .or_else(|| {
                view.symbols_at(lifted.entry)
                    .into_iter()
                    .find(|s| !s.name.is_empty() && !crate::export_rodata::is_mapping_symbol(s))
                    .map(|s| s.name.clone())
            })
            .unwrap_or_else(|| format!("sub_{:x}", lifted.entry.offset));

        if self.config.static_stdlib_mode != crate::export::StaticStdlibMode::Keep
            && crate::export::is_known_static_stdlib_name(&raw_name)
        {
            let kind = TrivialKind::PltStub {
                target: Some(lifted.entry),
            };
            if let Some(fast) = self.emit_trivial(lifted, &raw_name, &kind, view, &abi) {
                return Ok(PreparedFunc::Trivial(Box::new(fast)));
            }
        }

        // 1. Trivial fast path (PLT stubs, single-jump thunks, nops, trivial getters/setters).
        let trivial_kind = if self.config.enable_trivial_fast_path {
            classify_trivial_lifted(lifted, view, isa, &abi)
        } else {
            TrivialKind::Normal
        };
        if trivial_kind != TrivialKind::Normal
            && let Some(fast) = self.emit_trivial(lifted, &raw_name, &trivial_kind, view, &abi)
        {
            return Ok(PreparedFunc::Trivial(Box::new(fast)));
        }

        let lifted_op_count: usize = lifted
            .blocks
            .values()
            .flat_map(|b| b.insts.iter())
            .map(|i| i.decoded.ops.len())
            .sum();

        // 2. Build Mid-IR with bounded Band-B feedback loop (max 4 outer iterations).
        let mut diagnostics = Vec::new();
        let mut ir_cfg = self.config.ir_opt.clone();
        // Keep verification enabled by default; on malformed lifted blocks retry without
        // fatal verify so a single IR corner case does not abort whole-binary output.
        let mut mid = match build_mid_func(lifted, isa, view, &ir_cfg) {
            Ok(m) => m,
            Err(first_err) if ir_cfg.verify_after_build => {
                diagnostics.push(DecompDiagnostic {
                    code: "ir_verify_fallback".to_string(),
                    addr: lifted.entry,
                    message: format!("IR verification failed ({first_err}); retrying unverified"),
                });
                ir_cfg.verify_after_build = false;
                build_mid_func(lifted, isa, view, &ir_cfg)?
            }
            Err(err) => return Err(DecompError::Ir(err)),
        };

        // 2b. General RO jump-table recovery: if `mid` has unresolved `Terminator::Indirect`
        //     blocks backed by range-guarded read-only jump tables, lift the newly discovered
        //     case target blocks and rebuild `mid` with explicit `Terminator::Switch` edges
        //     prior to SSA construction.
        let all_entries = prog_index.map(|p| &p.all_fn_entries);
        let lift_cache = prog_index.map(|p| &p.lift_cache);
        let discovered =
            crate::jump_table::discover_jump_tables(&mid, lifted, view, isa, all_entries);
        if !discovered.is_empty() {
            let augmented = crate::jump_table::augment_lifted_with_tables(
                lifted,
                &discovered,
                view,
                isa,
                lift_cache,
            );
            let sw_descs: Vec<_> = discovered.into_iter().map(|d| d.switch).collect();
            let mut sw_cfg = self.config.ir_opt.clone();
            match build_mid_func_with_switches(&augmented, isa, view, &sw_descs, &sw_cfg) {
                Ok(m) => {
                    mid = m;
                }
                Err(_verify_err) => {
                    sw_cfg.verify_after_build = false;
                    match build_mid_func_with_switches(&augmented, isa, view, &sw_descs, &sw_cfg) {
                        Ok(m) => {
                            mid = m;
                        }
                        Err(sw_err) => {
                            diagnostics.push(DecompDiagnostic {
                                code: "jump_table_rebuild_failed".to_string(),
                                addr: lifted.entry,
                                message: format!(
                                    "jump-table IR rebuild failed ({sw_err}); keeping original CFG"
                                ),
                            });
                        }
                    }
                }
            }
        }

        let mut proto = infer_proto_from_mid(&mid, view, isa, &abi);
        let max_iters = self.config.max_band_b_iters.clamp(1, MAX_BAND_B_ITERS);
        for _iter in 1..max_iters {
            let prev_slots = mid.slots.len();
            let prev_params = proto.params.len();
            let prev_ret = proto.ret_ty.clone();
            let prev_effects = mid.active_effect_count();

            // Propagate recovered parameter/return hints into `mid` and re-run pipeline if
            // something meaningful shifted.
            let changed_hints = apply_proto_hints(&mut mid, &proto);
            if !changed_hints {
                break;
            }
            let rerun_cfg = OptConfig {
                enable_cff: false,
                verify_after_build: false,
                ..ir_cfg.clone()
            };
            if let Err(err) = run_pipeline(&mut mid, view, &rerun_cfg) {
                diagnostics.push(DecompDiagnostic {
                    code: "band_b_stop".to_string(),
                    addr: lifted.entry,
                    message: format!("Band-B feedback iteration stopped: {err}"),
                });
                break;
            }
            proto = infer_proto_from_mid(&mid, view, isa, &abi);
            if mid.slots.len() == prev_slots
                && proto.params.len() == prev_params
                && proto.ret_ty == prev_ret
                && mid.active_effect_count() == prev_effects
            {
                break;
            }
        }

        // Preserve original function symbol name.
        if !raw_name.is_empty() && mid.name.starts_with("sub_") && !raw_name.starts_with("sub_") {
            mid.name = raw_name;
        }

        Ok(PreparedFunc::Mid(Box::new(PreparedMid {
            mid,
            abi,
            proto,
            lifted_op_count,
            trivial_kind,
            diagnostics,
        })))
    }

    /// Decompile a collection of lifted functions in a deterministic two-phase wavefront so every
    /// recovered callee prototype (including mutually recursive SCCs) propagates into callers:
    /// 1. Build `MidFunc`, run jump-table recovery, and infer each function's prototype (each
    ///    depends only on its own IR and `ProgramView`).
    /// 2. Structure, lower, polish, and emit C11/Rust using the complete `known_protos` map.
    ///
    /// Both phases run concurrently with LPT scheduling on non-`wasm32` hosts for multi-function
    /// binaries while inserting outputs into a `BTreeMap` in strict `Address` order.
    pub fn decompile_program_wavefront(
        &self,
        lifted_funcs: &BTreeMap<Address, LiftedFunction>,
        isa: &CompiledIsa,
        view: &ProgramView,
    ) -> Result<BTreeMap<Address, DecompileOutput>, DecompError> {
        if lifted_funcs.is_empty() {
            return Ok(BTreeMap::new());
        }
        let fallback_space = lifted_funcs
            .keys()
            .next()
            .map_or(gndli_core::DEFAULT_RAM_SPACE, |a| a.space);
        let prog_index = crate::display_ro::ProgramDecompIndex::build(
            view,
            fallback_space,
            self.config.emit_rust,
        );
        let total_blocks: usize = lifted_funcs.values().map(|lf| lf.blocks.len()).sum();
        let allow_par = lifted_funcs.len() >= 2 && total_blocks >= 32;

        // Phase 1: build `MidFunc` and infer prototypes (LPT order by descending block count).
        let mut phase1_keys: Vec<(Address, &LiftedFunction)> =
            lifted_funcs.iter().map(|(&a, lf)| (a, lf)).collect();
        phase1_keys.sort_by(|a, b| {
            b.1.blocks
                .len()
                .cmp(&a.1.blocks.len())
                .then_with(|| a.0.cmp(&b.0))
        });
        let prepared = run_maybe_parallel(phase1_keys.len(), allow_par, |i| {
            let (addr, lf) = phase1_keys[i];
            self.prepare_function(lf, isa, view, Some(&prog_index))
                .map(|p| (addr, p))
        })?;

        let mut known_protos: BTreeMap<Address, RecoveredProto> = BTreeMap::new();
        let mut outputs: BTreeMap<Address, DecompileOutput> = BTreeMap::new();
        let mut pending: Vec<(Address, Box<PreparedMid>)> = Vec::new();
        for (addr, item) in prepared {
            match item {
                PreparedFunc::Trivial(out) => {
                    known_protos.insert(addr, out.proto.clone());
                    outputs.insert(addr, *out);
                }
                PreparedFunc::Mid(prep) => {
                    known_protos.insert(addr, prep.proto.clone());
                    pending.push((addr, prep));
                }
            }
        }

        // Phase 2: structure, lower, polish, and emit using the complete prototype map (LPT order
        // by descending effect count so giant functions start immediately).
        pending.sort_by(|a, b| {
            b.1.mid
                .effects
                .len()
                .cmp(&a.1.mid.effects.len())
                .then_with(|| a.0.cmp(&b.0))
        });
        let phase2_par = allow_par && pending.len() >= 2;
        let finished = run_maybe_parallel(pending.len(), phase2_par, |i| {
            let (addr, ref prep) = pending[i];
            let out = self.finish_from_mid(FinishInput {
                mid: &prep.mid,
                isa,
                view,
                abi: &prep.abi,
                proto: prep.proto.clone(),
                known_protos: &known_protos,
                lifted_op_count: prep.lifted_op_count,
                trivial_kind: prep.trivial_kind.clone(),
                diagnostics: prep.diagnostics.clone(),
                prog_index: Some(&prog_index),
            })?;
            Ok((addr, out))
        })?;
        for (addr, out) in finished {
            outputs.insert(addr, out);
        }
        Ok(outputs)
    }

    fn resolve_abi(&self, isa: &CompiledIsa, view: &ProgramView, entry: Address) -> AbiInfo {
        let conv = self.config.calling_conv.as_deref().or_else(|| {
            view.function_at(entry)
                .and_then(|f| f.calling_conv.as_deref())
        });
        AbiInfo::from_isa(isa, conv)
    }

    fn emit_trivial(
        &self,
        lifted: &LiftedFunction,
        raw_name: &str,
        kind: &TrivialKind,
        view: &ProgramView,
        abi: &AbiInfo,
    ) -> Option<DecompileOutput> {
        let clean = sanitize_c_ident(raw_name, &format!("sub_{:x}", lifted.entry.offset));
        let known = resolve_known_proto(view, Some(lifted.entry), raw_name, abi);
        let entry = lifted.entry;

        let (proto, body) = match kind {
            TrivialKind::Normal => return None,
            TrivialKind::Nop => {
                let proto = known.unwrap_or_else(|| RecoveredProto {
                    name: clean,
                    ret_ty: AstType::Void,
                    ret_type_id: None,
                    params: Vec::new(),
                    variadic: false,
                    calling_conv: abi.name.clone(),
                    is_authoritative: false,
                });
                (proto, Vec::new())
            }
            TrivialKind::PltStub { target } | TrivialKind::JumpThunk { target } => {
                let proto = known.unwrap_or_else(|| RecoveredProto {
                    name: clean.clone(),
                    ret_ty: AstType::Void,
                    ret_type_id: None,
                    params: Vec::new(),
                    variadic: false,
                    calling_conv: abi.name.clone(),
                    is_authoritative: false,
                });
                let tgt_name = target
                    .and_then(|a| {
                        view.function_at(a)
                            .filter(|f| !crate::export_rodata::is_mapping_symbol_name(&f.name))
                            .map(|f| f.name.clone())
                            .or_else(|| {
                                view.symbols_at(a)
                                    .into_iter()
                                    .find(|s| {
                                        !s.name.is_empty()
                                            && !crate::export_rodata::is_mapping_symbol(s)
                                    })
                                    .map(|s| s.name.clone())
                            })
                    })
                    .unwrap_or_else(|| {
                        target.map_or_else(
                            || raw_name.split('@').next().unwrap_or(&clean).to_string(),
                            |a| format!("sub_{:x}", a.offset),
                        )
                    });
                let msg = format!("thunk -> {tgt_name}");
                (
                    proto,
                    vec![AstStmt::new(AstStmtKind::Comment(msg), Some(entry))],
                )
            }
            TrivialKind::Getter { offset, size } => {
                let bits = ((*size).clamp(1, 16) * 8) as u16;
                let val_ty = AstType::uint(bits);
                let ptr_ty = AstType::ptr(AstType::uint(8));
                let proto = known.unwrap_or_else(|| RecoveredProto {
                    name: clean,
                    ret_ty: val_ty.clone(),
                    ret_type_id: None,
                    params: vec![AstVar {
                        name: "obj".to_string(),
                        ty: ptr_ty.clone(),
                        type_id: None,
                        stack_offset: None,
                    }],
                    variadic: false,
                    calling_conv: abi.name.clone(),
                    is_authoritative: false,
                });
                let p0 = proto
                    .params
                    .first()
                    .map_or_else(|| "obj".to_string(), |p| p.name.clone());
                let base = if *offset == 0 {
                    AstExpr::var(p0, ptr_ty, Some(entry))
                } else {
                    AstExpr::new(
                        AstExprKind::Binary {
                            op: crate::ast::AstBinaryOp::Add,
                            lhs: Box::new(AstExpr::var(p0, ptr_ty, Some(entry))),
                            rhs: Box::new(AstExpr::int_lit(
                                u128::from(*offset),
                                64,
                                false,
                                Some(entry),
                            )),
                        },
                        AstType::ptr(AstType::uint(8)),
                        Some(entry),
                    )
                };
                let deref = AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: AstType::ptr(val_ty.clone()),
                                expr: Box::new(base),
                            },
                            AstType::ptr(val_ty.clone()),
                            Some(entry),
                        )),
                    },
                    val_ty,
                    Some(entry),
                );
                (
                    proto,
                    vec![AstStmt::new(AstStmtKind::Return(Some(deref)), Some(entry))],
                )
            }
            TrivialKind::Setter { offset, size } => {
                let bits = ((*size).clamp(1, 16) * 8) as u16;
                let val_ty = AstType::uint(bits);
                let ptr_ty = AstType::ptr(AstType::uint(8));
                let proto = known.unwrap_or_else(|| RecoveredProto {
                    name: clean,
                    ret_ty: AstType::Void,
                    ret_type_id: None,
                    params: vec![
                        AstVar {
                            name: "obj".to_string(),
                            ty: ptr_ty.clone(),
                            type_id: None,
                            stack_offset: None,
                        },
                        AstVar {
                            name: "val".to_string(),
                            ty: val_ty.clone(),
                            type_id: None,
                            stack_offset: None,
                        },
                    ],
                    variadic: false,
                    calling_conv: abi.name.clone(),
                    is_authoritative: false,
                });
                let p0 = proto
                    .params
                    .first()
                    .map_or_else(|| "obj".to_string(), |p| p.name.clone());
                let p1 = proto
                    .params
                    .get(1)
                    .map_or_else(|| "val".to_string(), |p| p.name.clone());
                let base = if *offset == 0 {
                    AstExpr::var(p0, ptr_ty, Some(entry))
                } else {
                    AstExpr::new(
                        AstExprKind::Binary {
                            op: crate::ast::AstBinaryOp::Add,
                            lhs: Box::new(AstExpr::var(p0, ptr_ty, Some(entry))),
                            rhs: Box::new(AstExpr::int_lit(
                                u128::from(*offset),
                                64,
                                false,
                                Some(entry),
                            )),
                        },
                        AstType::ptr(AstType::uint(8)),
                        Some(entry),
                    )
                };
                let lhs = AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: AstType::ptr(val_ty.clone()),
                                expr: Box::new(base),
                            },
                            AstType::ptr(val_ty.clone()),
                            Some(entry),
                        )),
                    },
                    val_ty.clone(),
                    Some(entry),
                );
                let stmt = AstStmt::new(
                    AstStmtKind::Assign {
                        lhs,
                        rhs: AstExpr::var(p1, val_ty, Some(entry)),
                    },
                    Some(entry),
                );
                (proto, vec![stmt])
            }
        };

        let mut ast = AstFunc {
            name: proto.name.clone(),
            original_name: raw_name.to_string(),
            entry,
            ret_ty: proto.ret_ty.clone(),
            ret_type_id: proto.ret_type_id,
            params: proto.params.clone(),
            variadic: proto.variadic,
            locals: Vec::new(),
            body,
            lifted_op_count: 1,
            calling_conv: Some(proto.calling_conv.clone()),
            arity_mismatch_count: 0,
        };
        crate::export_stack_args::fill_variadic_stack_args(
            &mut ast,
            u64::from((abi.ptr_bits / 8).max(4)),
        );
        let mut polish_cfg = self.config.polish;
        polish_cfg.ram_space = view.default_space().map_or(entry.space, |s| s.id);
        polish_ast(&mut ast, Some(view), &polish_cfg);
        let (c_code, source_map) = emit_c_func(&ast, &self.config.print_c);
        let rs_code = if self.config.emit_rust {
            emit_rs_func(&ast).0
        } else {
            String::new()
        };
        let metrics = compute_metrics(&ast, &c_code, 1);
        Some(DecompileOutput {
            c_code,
            rs_code,
            ast,
            source_map,
            metrics,
            diagnostics: Vec::new(),
            struct_stats: StructuringStats {
                cyclomatic_complexity: 1,
                ..StructuringStats::default()
            },
            proto,
            trivial_kind: kind.clone(),
        })
    }

    fn finish_from_mid(&self, input: FinishInput<'_>) -> Result<DecompileOutput, DecompError> {
        let FinishInput {
            mid,
            isa,
            view,
            abi,
            proto,
            known_protos,
            lifted_op_count,
            trivial_kind,
            mut diagnostics,
            prog_index,
        } = input;
        for d in &mid.diagnostics {
            diagnostics.push(DecompDiagnostic {
                code: format!("ir_{:?}", d.kind),
                addr: d.addr.unwrap_or(mid.entry_addr),
                message: d.message.clone(),
            });
        }

        let mirrored = mirror_mid_func(mid)?;
        let structured = structure_cfg(&mirrored.mirror, Some(view), &self.config.structuring)?;

        let mut ast = lower_to_ast_with_index(
            LowerInput {
                func: mid,
                mirrored: &mirrored,
                region: &structured.region,
                proto: &proto,
                known_protos,
                view,
                isa,
                abi,
                lifted_op_count,
            },
            prog_index.map(|p| &p.struct_fields),
        );
        let varg_ptr_bytes = u64::from((abi.ptr_bits / 8).max(4));
        crate::export_stack_args::fill_variadic_stack_args_opt(&mut ast, varg_ptr_bytes, false);
        let mut polish_cfg = self.config.polish;
        polish_cfg.ram_space = view.default_space().map_or(mid.entry_addr.space, |s| s.id);
        polish_ast(&mut ast, Some(view), &polish_cfg);
        crate::export_stack_args::fill_variadic_stack_args_opt(&mut ast, varg_ptr_bytes, true);

        // Resolve named `READ && !WRITE` data symbols only on a display clone so standalone
        // `--format c` / `--format rs` show readable names (e.g. `stream`) while `out.ast` keeps
        // raw addresses intact for `export_tu` / `export_rs_tu` inline `.rodata` materialization.
        let mut display_ast = ast.clone();
        crate::display_syms::promote_display_dwarf_locals(&mut display_ast, view);
        if let Some(idx) = prog_index {
            crate::display_ro::substitute_display_ro_symbols_with_index(
                &mut display_ast,
                view,
                &idx.ro_index,
            );
        } else {
            crate::display_syms::substitute_display_ro_symbols(&mut display_ast, view);
        }
        crate::display_refine::refine_display_pre_struct(&mut display_ast, view);
        let _vt_stats = crate::vtable_promote::promote_vtable_calls(&mut display_ast, view);
        crate::struct_promote::promote_display_struct_accesses(&mut display_ast, view);
        crate::display_refine::refine_display_post_struct(&mut display_ast, view);
        // Both `print_c` (`_Alignas(16)`) and readable `print_rs` (`#[repr(align(16))]`) emit a
        // 16-byte-aligned `stack_frame`, so aligned pointer-mask folding is sound for both.
        crate::display_align_opt::fold_aligned_ptr_masks(
            &mut display_ast,
            u64::from(abi.ptr_bits / 8),
            view.arch(),
        );
        let mut c_display_ast = display_ast.clone();
        crate::display_c_types::apply_c_only_display_types(&mut c_display_ast, view, abi.ptr_bits);
        let (c_code, mut source_map) = crate::print_c::emit_c_func_with_ptr_bits(
            &c_display_ast,
            &self.config.print_c,
            abi.ptr_bits,
        );
        // Drop source-map spans inherited from out-of-range tail-called PLT/sibling stubs so
        // every span stays strictly inside the owning function's `[entry, entry + size]`.
        if let Some(frec) = view.function_at(mid.entry_addr)
            && let Some(sz) = frec.size
            && sz > 0
        {
            let lo = mid.entry_addr.offset;
            let hi = lo.saturating_add(sz);
            source_map
                .spans
                .retain(|sp| sp.addr.offset >= lo && sp.addr.offset <= hi);
        }
        let rs_code = if self.config.emit_rust {
            let fn_sigs = crate::display_syms::collect_display_rs_fn_sigs(
                &display_ast,
                view,
                abi,
                known_protos,
            );
            let fn_syms = match prog_index {
                Some(idx) => idx.fn_syms.clone(),
                None => crate::vtable_promote::collect_display_rs_fn_syms(view),
            };
            let mut rs_display_ast = display_ast.clone();
            crate::display_rs_types::apply_rs_only_display_types(
                &mut rs_display_ast,
                view,
                abi.ptr_bits,
                &fn_sigs,
            );
            crate::print_rs::emit_rs_func_with_opts(
                &rs_display_ast,
                &crate::print_rs::PrintRsOptions {
                    wrap_unsafe: true,
                    exact_wrapping: false,
                    ptr_bits: abi.ptr_bits,
                    fn_sigs,
                    fn_syms,
                    ..crate::print_rs::PrintRsOptions::default()
                },
            )
            .0
        } else {
            String::new()
        };
        let metrics = compute_metrics(
            &display_ast,
            &c_code,
            structured.stats.cyclomatic_complexity,
        );

        if metrics.collapsed_empty {
            diagnostics.push(DecompDiagnostic {
                code: "semantic_collapse".to_string(),
                addr: mid.entry_addr,
                message: format!(
                    "function `{}` collapsed to empty body despite {lifted_op_count} lifted ops",
                    ast.name
                ),
            });
        }
        if metrics.spurious_abi_temp_ratio > SPURIOUS_ABI_WARN_RATIO {
            diagnostics.push(DecompDiagnostic {
                code: "high_spurious_abi_ratio".to_string(),
                addr: mid.entry_addr,
                message: format!(
                    "spurious ABI temp ratio {:.1}% exceeds {:.0}%",
                    metrics.spurious_abi_temp_ratio * 100.0,
                    SPURIOUS_ABI_WARN_RATIO * 100.0
                ),
            });
        }

        Ok(DecompileOutput {
            c_code,
            rs_code,
            ast,
            source_map,
            metrics,
            diagnostics,
            struct_stats: structured.stats,
            proto,
            trivial_kind,
        })
    }
}

struct PreparedMid {
    mid: MidFunc,
    abi: AbiInfo,
    proto: RecoveredProto,
    lifted_op_count: usize,
    trivial_kind: TrivialKind,
    diagnostics: Vec<DecompDiagnostic>,
}

enum PreparedFunc {
    Trivial(Box<DecompileOutput>),
    Mid(Box<PreparedMid>),
}

fn run_maybe_parallel<T, F>(count: usize, allow_par: bool, f: F) -> Result<Vec<T>, DecompError>
where
    T: Send,
    F: Fn(usize) -> Result<T, DecompError> + Sync,
{
    #[cfg(target_arch = "wasm32")]
    let use_par = {
        let _unused = allow_par;
        false
    };
    #[cfg(not(target_arch = "wasm32"))]
    let use_par = allow_par && count >= 2;
    if !use_par {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(f(i)?);
        }
        return Ok(out);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        type ParSlot<U> = Mutex<Option<Result<U, DecompError>>>;
        let threads = std::thread::available_parallelism()
            .map_or(1, core::num::NonZeroUsize::get)
            .min(16)
            .min(count);
        let slots: Vec<ParSlot<T>> = (0..count).map(|_| Mutex::new(None)).collect();
        let next_idx = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let f_ref = &f;

        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        let res = f_ref(i);
                        if res.is_err() {
                            failed.store(true, Ordering::Relaxed);
                        }
                        if let Ok(mut guard) = slots[i].lock() {
                            *guard = Some(res);
                        }
                    }
                });
            }
        });

        let mut out = Vec::with_capacity(count);
        for slot in slots {
            if let Ok(Some(res)) = slot.into_inner() {
                out.push(res?);
            }
        }
        Ok(out)
    }
    #[cfg(target_arch = "wasm32")]
    {
        unreachable!()
    }
}

struct FinishInput<'a> {
    mid: &'a MidFunc,
    isa: &'a CompiledIsa,
    view: &'a ProgramView,
    abi: &'a AbiInfo,
    proto: RecoveredProto,
    known_protos: &'a BTreeMap<Address, RecoveredProto>,
    lifted_op_count: usize,
    trivial_kind: TrivialKind,
    diagnostics: Vec<DecompDiagnostic>,
    prog_index: Option<&'a crate::display_ro::ProgramDecompIndex>,
}

fn apply_proto_hints(mid: &mut MidFunc, proto: &RecoveredProto) -> bool {
    let mut changed = false;
    for (idx, param) in proto.params.iter().enumerate() {
        if let Some(tid) = param.type_id
            && let Some(&vid) = mid.params.get(idx)
            && let Some(info) = mid.values.get_mut(vid.index())
            && info.ty != gndli_ir::InferredType::Concrete(tid)
        {
            info.ty = gndli_ir::InferredType::Concrete(tid);
            if proto.is_authoritative {
                info.type_lock = gndli_ir::TypeLock::Hard;
            }
            changed = true;
        }
    }
    changed
}
