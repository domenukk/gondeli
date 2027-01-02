// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed per-tool composite dispatchers for MCP v2.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

use gndli_core::{
    DEFAULT_RAM_SPACE, DecodeProblemReport, FixupId, LoaderFixupRequest, SpecFixupRequest,
};

use super::{enc, parse_args};
use crate::codec::{decode_hex, parse_qualified_address};
use crate::error::AgentError;
use crate::mcp_patch::{PatchAction, PatchToolArgs, handle_patch_asm};
use crate::mcp_tools::{
    resolve_smt_backend, tool_cwe_scan, tool_disasm, tool_list_functions, tool_list_segments,
    tool_list_strings, tool_list_symbols, tool_read_bytes, tool_run_gndql, tool_symbex_reach,
    tool_verify_rungs,
};
use crate::mcp_tools_args::{
    CweScanArgs, DeobfProbeArgs, EmuRunArgs, EmuSnapshotArgs, ExportCArgs, ExportRsArgs,
    ListFunctionsArgs, ListSegmentsArgs, ListStringsArgs, ListSymbolsArgs, LoaderAgentAnalyzeArgs,
    ReadBytesArgs, RunGndqlArgs, SpecSynthValidateArgs, SymbexReachArgs, SymbiosisCommitArgs,
    SysBootArgs, TtdSeekArgs, VerifyRungsArgs, WavefrontCompleteArgs, WavefrontNextArgs,
};
use crate::mcp_tools_dto::{DrcovBlockEntry, EmuDrcovResponse};
use crate::mcp_tools_exec::{
    tool_deobf_probe, tool_emu_run, tool_emu_snapshot, tool_export_c, tool_export_rs,
    tool_loader_agent, tool_spec_synth, tool_symbiosis_commit, tool_sys_boot, tool_ttd_seek,
    tool_wavefront_complete, tool_wavefront_next,
};
use crate::mcp_v2::{ToolDispatchCtx, handle_agents_loader_plan_typed, handle_disasm_ir};
use crate::mcp_v2_args::{
    AgentsAction, AgentsArgs, AgentsFixupRequestArg, DisasmAction, DisasmArgs, EmuAction, EmuArgs,
    ExportAction, ExportArgs, InspectAction, InspectArgs, QueryAction, QueryArgs, SysAction,
    SysArgs, VerifyAction, VerifyArgs,
};
use crate::mcp_v2_ext::{
    handle_query_crypto_scan, handle_query_extra, handle_query_rop, handle_query_symbex_snapshot,
    handle_sarif_export,
};
use crate::rehost::{RehostBoardRequest, RehostConfig};
use crate::session::AgentWorkspace;
use crate::session_ir::IrOutputMode;
use crate::session_sys::WorldNodeRequest;

const DEFAULT_WORLD_RUN_QUANTA: u64 = 20;
const DEFAULT_EH_FRAME_MAX_STUB: u64 = 64;

pub(super) fn dispatch_inspect_v2(
    ws: &AgentWorkspace,
    args: InspectArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        InspectAction::Functions => enc(
            tool_list_functions(
                &sess,
                &ListFunctionsArgs {
                    addr: args.addr,
                    filter: args.filter,
                    min_size: args.min_size,
                    cursor: args.cursor,
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        InspectAction::Symbols => enc(
            tool_list_symbols(
                &sess,
                &ListSymbolsArgs {
                    addr: args.addr,
                    kind: args.kind,
                    filter: args.filter,
                    cursor: args.cursor,
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        InspectAction::Strings => enc(
            tool_list_strings(
                &sess,
                &ListStringsArgs {
                    min_len: args.min_len,
                    filter: args.filter,
                    cursor: args.cursor,
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        InspectAction::Segments => enc(
            tool_list_segments(
                &sess,
                &ListSegmentsArgs {
                    cursor: args.cursor,
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        InspectAction::ReadBytes => {
            let addr = args.addr.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `addr`".to_string())
            })?;
            let len = args
                .len
                .ok_or_else(|| AgentError::InvalidArgument("missing required `len`".to_string()))?;
            enc(
                tool_read_bytes(
                    &sess,
                    &ReadBytesArgs {
                        addr,
                        len,
                        budget: args.budget,
                    },
                ),
                ctx,
            )
        }
    }
}

pub(super) fn dispatch_disasm_v2(
    ws: &AgentWorkspace,
    args: DisasmArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let action = match args.action.0 {
        Some(a) => a,
        None if args.insn.is_some() => DisasmAction::Asm,
        None => DisasmAction::Disasm,
    };
    match action {
        DisasmAction::Asm => {
            let patch_args = PatchToolArgs {
                action: PatchAction::Asm,
                arch: args.arch,
                addr: args.addr,
                insn: args.insn,
                verify: args.verify,
                budget: args.budget,
                ..PatchToolArgs::default()
            };
            enc(handle_patch_asm(ws, &patch_args, ctx.sandbox), ctx)
        }
        DisasmAction::Ir => enc(handle_disasm_ir(ws, &args, IrOutputMode::Opt), ctx),
        DisasmAction::Pcode => enc(handle_disasm_ir(ws, &args, IrOutputMode::Pcode), ctx),
        DisasmAction::Disasm => {
            let sess = ws.active_session();
            enc(tool_disasm(&sess, &args), ctx)
        }
    }
}

pub(super) fn dispatch_query_v2(
    ws: &AgentWorkspace,
    args: QueryArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        QueryAction::Gndql => {
            let query = args.query.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `query`".to_string())
            })?;
            enc(
                tool_run_gndql(
                    &sess,
                    &RunGndqlArgs {
                        query,
                        limit: args.limit,
                        max_iterations: args.max_iterations,
                        max_facts: args.max_facts,
                        budget: args.budget,
                    },
                ),
                ctx,
            )
        }
        QueryAction::CweScan => enc(
            tool_cwe_scan(
                &sess,
                &CweScanArgs {
                    promote_f3: args.promote_f3,
                    use_z3: args.use_z3,
                    z3: args.z3,
                    use_bitwuzla: args.use_bitwuzla,
                    bitwuzla: args.bitwuzla,
                    dedup: args.dedup,
                    dedup_threshold: args.dedup_threshold,
                    ground_identifiers: args.ground_identifiers,
                    cursor: args.cursor,
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        QueryAction::Symbex => {
            let func = args.func.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `func`".to_string())
            })?;
            enc(
                tool_symbex_reach(
                    &sess,
                    &SymbexReachArgs {
                        func,
                        target_block: args.target_block,
                        addr: args.addr,
                        use_z3: args.use_z3,
                        z3: args.z3,
                        use_bitwuzla: args.use_bitwuzla,
                        bitwuzla: args.bitwuzla,
                        max_paths: args.max_paths,
                        max_depth: args.max_depth,
                        timeout_ms: args.timeout_ms,
                        budget: args.budget,
                    },
                ),
                ctx,
            )
        }
        QueryAction::SymbexSnapshot => enc(handle_query_symbex_snapshot(&sess, &args), ctx),
        QueryAction::TaintConcolic => {
            let backend =
                resolve_smt_backend(args.use_z3, args.z3, args.use_bitwuzla, args.bitwuzla)?;
            enc(
                sess.taint_concolic_dto(
                    args.addr.as_ref().map(|a| a.as_str()),
                    args.target_block,
                    backend,
                    &gndli_query::TaintConcolicConfig::default(),
                ),
                ctx,
            )
        }
        QueryAction::Fleet => {
            let dir = args
                .index_dir
                .as_deref()
                .or(args.dir.as_deref())
                .ok_or_else(|| {
                    AgentError::InvalidArgument("query.fleet requires `index_dir`".to_string())
                })?;
            let expr = args.query.as_deref();
            let cwe_scan = args.cwe_scan.unwrap_or(expr.is_none());
            enc(
                sess.fleet_query_dir_dto(std::path::Path::new(dir), expr, cwe_scan),
                ctx,
            )
        }
        QueryAction::Sarif => enc(
            handle_sarif_export(
                &sess,
                args.binary_uri.as_deref(),
                args.promote_f3,
                args.use_z3,
                args.z3,
                args.use_bitwuzla,
                args.bitwuzla,
            ),
            ctx,
        ),
        QueryAction::ApiHash => enc(handle_query_extra(&args), ctx),
        QueryAction::CpgSlice => {
            let addr = args.addr.as_ref().ok_or_else(|| {
                AgentError::InvalidArgument("query.cpg_slice requires `addr`".to_string())
            })?;
            let req = crate::session_cpg::CpgSliceRequest {
                addr: addr.as_str().to_string(),
                func: args.func.as_ref().map(|f| f.as_str().to_string()),
                direction: args.direction.unwrap_or_default(),
                max_hops: args.max_hops,
                max_nodes: args.max_nodes,
                max_edges: args.max_edges,
            };
            enc(sess.extract_cpg_slice(&req), ctx)
        }
        QueryAction::Rop => enc(handle_query_rop(&sess, &args), ctx),
        QueryAction::CryptoScan => enc(handle_query_crypto_scan(&sess, &args), ctx),
    }
}

pub(super) fn dispatch_verify_v2(
    ws: &AgentWorkspace,
    args: VerifyArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        VerifyAction::Rungs => enc(
            tool_verify_rungs(
                &sess,
                &VerifyRungsArgs {
                    rungs: args.rungs,
                    func: args.func,
                    cand_func: args.cand_func,
                    cand_spans: args.cand_spans,
                    use_z3: args.use_z3,
                    z3: args.z3,
                    f3_inputs: args.f3_inputs,
                    max_insns: args.max_insns,
                    f4_checkpoint_interval: args.f4_checkpoint_interval,
                    f4_parity: args.f4_parity,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        VerifyAction::Recomp => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let profile = match args.profile.as_deref() {
                    Some(p) => crate::session_gate::parse_build_profile(p)?,
                    None => gndli_query::BuildProfile::Faithful,
                };
                let unverified = args.unverified_source.unwrap_or(false);
                let cc = args.cc_path.map(PathBuf::from);
                let sysroot = args.rustc_sysroot.map(PathBuf::from);
                enc(
                    sess.verify_recomp_dto(profile, unverified, cc, sysroot),
                    ctx,
                )
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (sess, args, ctx);
                Err(AgentError::Unsupported(
                    "verify.recomp requires native subprocess execution (unsupported on wasm32)"
                        .to_string(),
                ))
            }
        }
    }
}

pub(super) fn dispatch_emu_v2(
    ws: &AgentWorkspace,
    args: EmuArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        EmuAction::Run => enc(
            tool_emu_run(
                &sess,
                &EmuRunArgs {
                    hex: args.hex,
                    base: args.base,
                    arch: args.arch,
                    entry: args.entry,
                    regs: args.regs,
                    max_insns: args.max_insns,
                    record_ttd: args.record_ttd,
                    use_jit: args.use_jit,
                    jit: args.jit,
                    trace_enabled: args.trace_enabled,
                    reset: args.reset,
                    linux_user: args.linux_user,
                    stdin_hex: args.stdin_hex,
                    argv: args.argv,
                    envp: args.envp,
                    sanitize: args.sanitize,
                    alloc_mode: args.alloc_mode,
                    deep_alloc_detect: args.deep_alloc_detect,
                    alloc_fns: args.alloc_fns,
                    ubsan_align: args.ubsan_align,
                    ubsan_trap: args.ubsan_trap,
                    taint: args.taint,
                    taint_regs: args.taint_regs,
                    taint_mem: args.taint_mem,
                    taint_sink_regs: args.taint_sink_regs,
                    taint_sink_mem: args.taint_sink_mem,
                    strace: args.strace,
                    attack: args.attack,
                    jit_stats: args.jit_stats,
                    lua_script: args.lua_script,
                    lua_path: args.lua_path,
                    lua_fuel: args.lua_fuel,
                    lua_memfs: args.lua_memfs,
                    budget: args.budget,
                },
                ctx.sandbox,
            ),
            ctx,
        ),
        EmuAction::Snapshot => enc(
            tool_emu_snapshot(
                &sess,
                &EmuSnapshotArgs {
                    action: args.sub_action.unwrap_or_else(|| "list".to_string()),
                    name: args.name,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        EmuAction::Ttd => enc(
            tool_ttd_seek(
                &sess,
                &TtdSeekArgs {
                    action: args.sub_action.unwrap_or_else(|| "seek".to_string()),
                    icount: args.icount,
                    count: args.count,
                    addr: args.addr,
                    size: args.size,
                    is_write: args.is_write,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        EmuAction::Symbiosis => enc(
            tool_symbiosis_commit(
                &sess,
                &SymbiosisCommitArgs {
                    clear_trace: args.clear_trace,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        EmuAction::Drcov => {
            let ranges = sess.executed_block_ranges()?;
            let blocks: Vec<DrcovBlockEntry> = ranges
                .iter()
                .map(|&(s, e)| DrcovBlockEntry(format!("0x{s:x}"), e.saturating_sub(s)))
                .collect();
            enc(
                Ok(EmuDrcovResponse {
                    format: "drcov_v2",
                    block_count: blocks.len(),
                    blocks,
                }),
                ctx,
            )
        }
    }
}

pub(super) fn dispatch_sys_v2(
    ws: &AgentWorkspace,
    args: SysArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        SysAction::Boot => {
            let board = args.board.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `board`".to_string())
            })?;
            enc(
                tool_sys_boot(
                    &sess,
                    &SysBootArgs {
                        board,
                        hex: args.hex,
                        coproc_hex: args.coproc_hex,
                        entry: args.entry,
                        load_addr: args.load_addr,
                        quanta: args.quanta,
                        use_jit: args.use_jit,
                        jit: args.jit,
                        plugin: args.plugin,
                        plugins: args.plugins,
                        attack: args.attack,
                        lua_script: args.lua_script,
                        lua_path: args.lua_path,
                        lua_fuel: args.lua_fuel,
                        lua_memfs: args.lua_memfs,
                        sleigh_dir: args.sleigh_dir,
                        cache_dir: args.cache_dir,
                        kernel_hex: args.kernel_hex,
                        initrd_hex: args.initrd_hex,
                        cmdline: args.cmdline,
                        dtb_hex: args.dtb_hex,
                        num_cpus: args.num_cpus,
                        exec_mode: args.exec_mode,
                        chip_id: args.chip_id,
                        kasan: args.kasan,
                        kmsan: args.kmsan,
                        ktsan: args.ktsan,
                        kmemleak: args.kmemleak,
                        max_steps: args.max_steps,
                        timeout_ms: args.timeout_ms,
                        max_ram_mb: args.max_ram_mb,
                        record_ttd: args.record_ttd,
                        tap: args.tap,
                        slirp: args.slirp,
                        share_9p: args.share_9p,
                        budget: args.budget,
                    },
                    ctx.sandbox,
                ),
                ctx,
            )
        }
        SysAction::WorldRun => {
            let raw_nodes = args.nodes.ok_or_else(|| {
                AgentError::InvalidArgument("sys.world_run requires `nodes` array".to_string())
            })?;
            let mut nodes = Vec::with_capacity(raw_nodes.len());
            for item in raw_nodes {
                let image = match item.hex.as_deref() {
                    Some(h) if !h.is_empty() => decode_hex(h)?,
                    _ => Vec::new(),
                };
                let coproc_image = match item.coproc_hex.as_deref() {
                    Some(h) if !h.is_empty() => Some(decode_hex(h)?),
                    _ => None,
                };
                nodes.push(WorldNodeRequest {
                    name: item.name,
                    board: item.board,
                    image,
                    coproc_image,
                    load_addr: match item.load_addr.as_ref() {
                        Some(a) => Some(a.parse_u64()?),
                        None => None,
                    },
                    entry: match item.entry.as_ref() {
                        Some(a) => Some(a.parse_u64()?),
                        None => None,
                    },
                    use_jit: item.use_jit,
                });
            }
            let quanta = args.quanta.unwrap_or(DEFAULT_WORLD_RUN_QUANTA);
            enc(sess.world_run_dto(&nodes, quanta), ctx)
        }
    }
}

pub(super) fn dispatch_agents_v2(
    ws: &AgentWorkspace,
    args: AgentsArgs,
    raw_json: &str,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        AgentsAction::WavefrontNext => enc(
            tool_wavefront_next(
                &sess,
                &WavefrontNextArgs {
                    max_batch_bytes: args.max_batch_bytes,
                    max_batch_funcs: args.max_batch_funcs,
                    reset: args.reset,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        AgentsAction::WavefrontComplete => {
            let token = args.token.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `token`".to_string())
            })?;
            enc(
                tool_wavefront_complete(
                    &sess,
                    &WavefrontCompleteArgs {
                        token,
                        release: args.release,
                        budget: args.budget,
                    },
                ),
                ctx,
            )
        }
        AgentsAction::LoaderAnalyze => enc(
            tool_loader_agent(
                &LoaderAgentAnalyzeArgs {
                    input: args.input,
                    arch: args.arch,
                    endian: args.endian,
                    budget: args.budget,
                },
                ctx.sandbox,
            ),
            ctx,
        ),
        AgentsAction::LoaderPlan => {
            enc(handle_agents_loader_plan_typed(ws, &args, ctx.sandbox), ctx)
        }
        AgentsAction::SpecSynth => {
            let model = args.model.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `model`".to_string())
            })?;
            let report = tool_spec_synth(&SpecSynthValidateArgs {
                model: model.clone(),
                probe: args.probe,
                budget: args.budget,
            })?;
            if args.apply.unwrap_or(false) && report.passed {
                let _isa = sess.install_validated_spec_model(model)?;
            }
            enc(Ok(report), ctx)
        }
        AgentsAction::DeobfProbe => {
            let func = args.func.ok_or_else(|| {
                AgentError::InvalidArgument("missing required `func`".to_string())
            })?;
            enc(
                tool_deobf_probe(
                    &sess,
                    &DeobfProbeArgs {
                        func,
                        budget: args.budget,
                    },
                ),
                ctx,
            )
        }
        AgentsAction::DeobfDyn => {
            let run_init = args.run_init_array.unwrap_or(false);
            let max_stub = args.eh_frame_max_stub.unwrap_or(DEFAULT_EH_FRAME_MAX_STUB);
            let commit_overlay = args.commit_overlay.unwrap_or(false);
            enc(
                sess.deobf_dyn_probe_dto(
                    args.func.as_ref().map(|f| f.as_str()),
                    run_init,
                    max_stub,
                    commit_overlay,
                ),
                ctx,
            )
        }
        AgentsAction::ReportDecodeProblem => {
            let report: DecodeProblemReport = match args.report {
                Some(r) => r,
                None => parse_args(raw_json)?,
            };
            enc(sess.report_decode_problem(report), ctx)
        }
        AgentsAction::SubmitLoaderFixup => {
            let req: LoaderFixupRequest = match args.request {
                Some(AgentsFixupRequestArg::Loader(r)) => r,
                Some(AgentsFixupRequestArg::Spec(_)) => {
                    return Err(AgentError::InvalidArgument(
                        "submit_loader_fixup received a spec fixup request".to_string(),
                    ));
                }
                None => parse_args(raw_json)?,
            };
            enc(sess.submit_loader_fixup(req), ctx)
        }
        AgentsAction::SubmitSpecFixup => {
            let req: SpecFixupRequest = match args.request {
                Some(AgentsFixupRequestArg::Spec(r)) => r,
                Some(AgentsFixupRequestArg::Loader(_)) => {
                    return Err(AgentError::InvalidArgument(
                        "submit_spec_fixup received a loader fixup request".to_string(),
                    ));
                }
                None => parse_args(raw_json)?,
            };
            enc(sess.submit_spec_fixup(req), ctx)
        }
        AgentsAction::ListFixups => enc(sess.list_fixups_dto(args.status), ctx),
        AgentsAction::ApplyFixupAndReload => {
            let id_u64 = args.id.ok_or_else(|| {
                AgentError::InvalidArgument(
                    "apply_fixup_and_reload requires integer `id`".to_string(),
                )
            })?;
            enc(
                sess.apply_fixup_and_reload(
                    FixupId(id_u64),
                    args.model.as_ref(),
                    args.probe.as_ref(),
                ),
                ctx,
            )
        }
        AgentsAction::CompileRepair => {
            let stderr = args.stderr.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("agents.compile_repair requires `stderr`".to_string())
            })?;
            let reopen = args.reopen_wavefront.unwrap_or(true);
            let mut line_map = BTreeMap::new();
            if let Some(ref map) = args.line_map {
                for (k, addr_s) in map {
                    if let Some((file, ln_s)) = k.rsplit_once(':')
                        && let Ok(ln) = ln_s.parse::<u32>()
                    {
                        let addr = parse_qualified_address(addr_s, DEFAULT_RAM_SPACE)?;
                        let _p = line_map.insert((file.to_string(), ln), addr);
                    }
                }
            }
            enc(
                sess.plan_and_apply_compile_repair(stderr, &line_map, reopen),
                ctx,
            )
        }
        AgentsAction::Rehost => {
            let board = args.board.ok_or_else(|| {
                AgentError::InvalidArgument("agents.rehost requires `board`".to_string())
            })?;
            let image = if args.input.has_any() {
                args.input.read_bytes_checked(ctx.sandbox)?
            } else {
                Vec::new()
            };
            let mut config: RehostConfig = args.config.unwrap_or_default();
            if let Some(mr) = args.max_rounds {
                config.max_rounds = mr;
            }
            if let Some(spr) = args.steps_per_round {
                config.steps_per_round = spr;
            }
            if let Some(to) = args.target_output {
                config.target_output = Some(to);
            }
            if let Some(ub) = args.uart_base {
                config.uart_base = Some(ub.parse_u64()?);
            }
            if let Some(es) = args.export_skeleton {
                config.export_skeleton = es;
            }
            let req = RehostBoardRequest {
                board,
                image,
                load_addr: match args.load_addr.as_ref() {
                    Some(a) => Some(a.parse_u64()?),
                    None => None,
                },
                entry: match args.entry.as_ref() {
                    Some(a) => Some(a.parse_u64()?),
                    None => None,
                },
                config,
            };
            enc(sess.rehost_board(&req), ctx)
        }
    }
}

pub(super) fn dispatch_export_v2(
    ws: &AgentWorkspace,
    args: ExportArgs,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let sess = ws.active_session();
    match args.action {
        ExportAction::C => enc(
            tool_export_c(
                &sess,
                &ExportCArgs {
                    fn_prefix: args.fn_prefix,
                    include_header: args.include_header,
                    include_source: args.include_source,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        ExportAction::Rs => enc(
            tool_export_rs(
                &sess,
                &ExportRsArgs {
                    fn_prefix: args.fn_prefix,
                    emit_main_wrapper: args.emit_main_wrapper,
                    include_source: args.include_source,
                    budget: args.budget,
                },
            ),
            ctx,
        ),
        ExportAction::Sarif => enc(
            handle_sarif_export(
                &sess,
                args.binary_uri.as_deref(),
                args.promote_f3,
                args.use_z3,
                args.z3,
                args.use_bitwuzla,
                args.bitwuzla,
            ),
            ctx,
        ),
    }
}
