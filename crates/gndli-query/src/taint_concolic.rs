//! `G23` `Taint -> Concolic` bridge with crypto/LUT auto-concretization.
//!
//! Inspects tainted registers and sparse memory pages from [`gndli_emu::ShadowState`], seeds a
//! bounded [`LiveSeedState`] symbolizing only tainted bytes/registers, detects high-fanout
//! constant-table `Load` operations (e.g. AES S-boxes, CRC32 tables, Base64 LUTs) indexed by
//! tainted values, auto-concretizes those lookups using live concrete bytes/values (optionally
//! pinning the index expression so solver witnesses match replay), records every
//! [`ConcretizedSite`] honestly, and replays every witness against a fresh cloned [`Emulator`].

use core::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, BlockId, Endianness, FastMap, FastSet, ProgramView, ShadowTagMode,
    Varnode, new_fast_map, new_fast_set,
};
use gndli_emu::{
    Emulator, PAGE_SHIFT, PAGE_SIZE, PagePerm, ShadowPageSnapshot, ShadowState, SoftMmu,
};
use gndli_ir::{
    BinaryOp, CastKind, EffectId, EffectOp, ExprId, MidBlock, MidFunc, PureExpr, Terminator,
    UnaryOp, ValueId, ValueOrigin, mask_u128, sext_u128,
};
use gndli_sleigh::{CompiledIsa, IsaInfo, RegisterDef};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::smt::{SymArena, SymExprId, SymSolver};
use crate::symbex::{ConcolicEngine, SeededExploreCtx, SymTarget};
use crate::symbex_live::{
    LiveConcolicReport, LiveMemSlice, LiveSeedState, LiveSymbexConfig, LiveWitness,
    MAX_SYMBOLIC_MEM_BYTES, SymbolicMemRange,
};
use crate::symbex_live_io::{
    EmuMemFallback, build_program_db, gather_emu_code_slices, lift_and_lower, read_reg_bytes,
    replay_on_emulator, resolve_target_addrs,
};
use crate::symbex_mem::{MemFallback, SymMem};

/// Default minimum distinct byte values in a 256-byte probe window to classify a constant-base
/// indexed `Load` as a crypto/LUT table.
pub const DEFAULT_LUT_MIN_DISTINCT_BYTES: usize = 16;

/// Default cap on the number of LUT loads auto-concretized in a single function.
pub const DEFAULT_MAX_CONCRETIZED_SITES: usize = 64;

/// Configuration governing [`extract_taint_seed`] and [`taint_concolic_from_emu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintConcolicConfig {
    /// Underlying live concolic & replay verification settings.
    pub live: LiveSymbexConfig,
    /// Maximum total tainted memory bytes materialized as symbolic (`<= MAX_SYMBOLIC_MEM_BYTES`).
    pub max_symbolic_bytes: usize,
    /// Maximum tainted registers promoted to symbolic inputs.
    pub max_symbolic_regs: usize,
    /// Optional tag bitmask used in `LabelU32` / `ConcolicSymId` modes (`None` accepts any `!= 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag_mask: Option<u32>,
    /// Skip architectural stack pointer and program counter even if tainted (default `true`).
    pub skip_sp_and_pc: bool,
    /// Automatically concretize high-fanout constant-table `Load`s indexed by tainted values.
    pub auto_concretize_luts: bool,
    /// Emit an explicit `index == concrete_index` guard at each concretized LUT site (default `true`).
    pub pin_concretized_indices: bool,
    /// Minimum distinct bytes in a 256-byte probe window to trigger LUT detection.
    pub lut_min_distinct_bytes: usize,
    /// Maximum LUT loads auto-concretized per run.
    pub max_concretized_sites: usize,
    /// Classify any constant-base tainted-index readable `Load` as a LUT regardless of diversity.
    pub concretize_all_symbolic_table_loads: bool,
}

impl Default for TaintConcolicConfig {
    fn default() -> Self {
        Self {
            live: LiveSymbexConfig::default(),
            max_symbolic_bytes: MAX_SYMBOLIC_MEM_BYTES,
            max_symbolic_regs: 16,
            tag_mask: None,
            skip_sp_and_pc: true,
            auto_concretize_luts: true,
            pin_concretized_indices: true,
            lut_min_distinct_bytes: DEFAULT_LUT_MIN_DISTINCT_BYTES,
            max_concretized_sites: DEFAULT_MAX_CONCRETIZED_SITES,
            concretize_all_symbolic_table_loads: false,
        }
    }
}

/// Extracted taint-to-symbolic seed summary produced by [`extract_taint_seed`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintSeedSummary {
    /// Non-overlapping register names selected to be symbolic (sorted deterministically).
    pub symbolic_regs: Vec<String>,
    /// Contiguous tainted guest memory ranges selected to be symbolic.
    pub symbolic_mem_ranges: Vec<SymbolicMemRange>,
    /// Total tainted memory bytes discovered before applying `max_symbolic_bytes`.
    pub total_tainted_mem_bytes: usize,
    /// Tainted memory bytes dropped because `max_symbolic_bytes` was reached.
    pub truncated_mem_bytes: usize,
    /// Tainted candidate registers dropped because `max_symbolic_regs` was reached.
    pub truncated_regs: usize,
}

/// Candidate constant-table `Load` indexed by a tainted value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LutLoadCandidate {
    /// Owning basic block.
    pub block: BlockId,
    /// `EffectOp::Load` arena identifier.
    pub effect: EffectId,
    /// Destination SSA value defined by the load.
    pub dst: ValueId,
    /// Originating guest address, if recorded.
    pub site: Option<Address>,
    /// Resolved constant table base address.
    pub table_base: Address,
    /// Index expression feeding the table lookup.
    pub index_expr: ExprId,
    /// Full address expression of the `Load`.
    pub addr_expr: ExprId,
    /// Load width in bytes.
    pub size: u32,
    /// Distinct byte values observed in the up-to-256-byte table probe window.
    pub distinct_table_bytes: usize,
}

/// Honest record of one `EffectOp::Load` auto-concretized during [`taint_concolic_from_emu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConcretizedSite {
    /// Original `EffectId` in the lifted `MidFunc`.
    pub effect: EffectId,
    /// Originating guest instruction address, if recorded.
    pub site: Option<Address>,
    /// Base address of the detected lookup table.
    pub table_base: Address,
    /// Concrete effective address evaluated from the live seed state.
    pub concrete_addr: Address,
    /// Concrete index value evaluated from the live seed state.
    pub concrete_index: u128,
    /// Concrete loaded value substituted into `dst`.
    pub concrete_value: u128,
    /// Load width in bytes.
    pub width_bytes: u32,
    /// Distinct byte values observed in the table probe window.
    pub distinct_table_bytes: usize,
    /// `true` when an explicit `index == concrete_index` guard was emitted in the IR.
    pub index_pinned: bool,
    /// Human-readable reason explaining why this site was concretized.
    pub reason: String,
}

/// Result returned by [`taint_concolic_from_emu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintConcolicReport {
    /// Extracted taint-derived symbolic inputs.
    pub seed: TaintSeedSummary,
    /// Underlying live concolic report with replay verification verdicts.
    pub live: LiveConcolicReport,
    /// Every lookup-table `Load` auto-concretized prior to exploration.
    pub concretized_sites: Vec<ConcretizedSite>,
    /// Number of candidate LUT loads detected before applying `max_concretized_sites`.
    pub lut_candidates_detected: usize,
}

fn tag_matches(tag: u32, mask: Option<u32>) -> bool {
    mask.map_or(tag != 0, |m| (tag & m) != 0)
}

/// Inspect `shadow` and deterministically extract non-overlapping tainted registers and
/// contiguous tainted memory ranges bounded by `config`.
#[must_use]
pub fn extract_taint_seed(
    shadow: &ShadowState,
    info: &IsaInfo,
    default_space: AddressSpaceId,
    config: &TaintConcolicConfig,
) -> TaintSeedSummary {
    let mut summary = TaintSeedSummary::default();
    if !shadow.mode().is_enabled() {
        return summary;
    }
    let effective_mask = if shadow.mode() == ShadowTagMode::BitExact {
        None
    } else {
        config.tag_mask
    };
    let byte_tainted = |off: usize| tag_matches(shadow.get_reg_byte(off), effective_mask);
    let sp_vn = config.skip_sp_and_pc.then(|| info.sp_varnode()).flatten();
    let pc_vn = config.skip_sp_and_pc.then(|| info.pc_varnode()).flatten();
    if shadow.reg_shadow_nonzero_mask() != 0 {
        let mut selected: FastSet<u64> = new_fast_set();
        let eligible: Vec<&RegisterDef> = info
            .registers
            .all()
            .iter()
            .filter(|d| {
                d.size > 0
                    && d.size <= 16
                    && !sp_vn.is_some_and(|sp| sp.overlaps(d.varnode(info.register_space)))
                    && !pc_vn.is_some_and(|pc| pc.overlaps(d.varnode(info.register_space)))
            })
            .collect();
        let mut full: Vec<&RegisterDef> = eligible
            .iter()
            .copied()
            .filter(|d| (0..d.size as usize).all(|i| byte_tainted((d.offset as usize) + i)))
            .collect();
        full.sort_by_key(|d| (Reverse(d.size), d.offset, d.name.as_str()));
        let mut partial: Vec<&RegisterDef> = eligible
            .into_iter()
            .filter(|d| (0..d.size as usize).any(|i| byte_tainted((d.offset as usize) + i)))
            .collect();
        partial.sort_by_key(|d| (d.size, d.offset, d.name.as_str()));
        let mut chosen = Vec::new();
        for def in full.into_iter().chain(partial) {
            if (0..u64::from(def.size)).any(|i| selected.contains(&def.offset.saturating_add(i))) {
                continue;
            }
            for i in 0..u64::from(def.size) {
                let _ins = selected.insert(def.offset.saturating_add(i));
            }
            if chosen.len() >= config.max_symbolic_regs {
                summary.truncated_regs += 1;
                continue;
            }
            chosen.push(def.name.clone());
        }
        chosen.sort();
        summary.symbolic_regs = chosen;
    }

    let plane_snap = shadow.plane.snapshot();
    let max_bytes = config.max_symbolic_bytes.min(MAX_SYMBOLIC_MEM_BYTES);
    let mut kept = 0usize;
    let mut cur: Option<(u64, u64)> = None;
    let push_span = |s: u64, e: u64, out: &mut Vec<SymbolicMemRange>| {
        if let Ok(len) = u32::try_from(e.saturating_sub(s))
            && len > 0
        {
            out.push(SymbolicMemRange::new(Address::new(default_space, s), len));
        }
    };
    for (&pfn, page) in &plane_snap.pages {
        let Some(base) = pfn.checked_mul(PAGE_SIZE as u64) else {
            continue;
        };
        for off in 0..PAGE_SIZE {
            let tainted = match page {
                ShadowPageSnapshot::BitExact(bits) => bits
                    .get(off >> 3)
                    .is_some_and(|&b| (b & (1u8 << (off & 7))) != 0),
                ShadowPageSnapshot::Label(words) => words
                    .get(off)
                    .is_some_and(|&t| tag_matches(t, config.tag_mask)),
            };
            if !tainted {
                continue;
            }
            summary.total_tainted_mem_bytes += 1;
            if kept >= max_bytes {
                summary.truncated_mem_bytes += 1;
                continue;
            }
            let Some(addr) = base.checked_add(off as u64) else {
                continue;
            };
            let Some(next) = addr.checked_add(1) else {
                continue;
            };
            match cur {
                Some((s, e)) if addr == e && (e - s) < u64::from(u32::MAX) => cur = Some((s, next)),
                Some((s, e)) => {
                    push_span(s, e, &mut summary.symbolic_mem_ranges);
                    cur = Some((addr, next));
                }
                None => cur = Some((addr, next)),
            }
            kept += 1;
        }
    }
    if let Some((s, e)) = cur {
        push_span(s, e, &mut summary.symbolic_mem_ranges);
    }
    summary
}

/// Detect candidate constant-table `Load` operations in `mid` indexed by tainted values.
#[must_use]
pub fn detect_lut_loads(
    mid: &MidFunc,
    info: &IsaInfo,
    mmu: &SoftMmu,
    view: Option<&ProgramView>,
    tainted_regs: &BTreeSet<String>,
    tainted_ranges: &[SymbolicMemRange],
    config: &TaintConcolicConfig,
) -> Vec<LutLoadCandidate> {
    let empty: FastMap<ValueId, u128> = new_fast_map();
    detect_lut_inner(&LutCtx {
        mid,
        info,
        mmu,
        view,
        tainted_regs,
        tainted_ranges,
        conc_vals: &empty,
        config,
    })
}

struct LutCtx<'a> {
    mid: &'a MidFunc,
    info: &'a IsaInfo,
    mmu: &'a SoftMmu,
    view: Option<&'a ProgramView>,
    tainted_regs: &'a BTreeSet<String>,
    tainted_ranges: &'a [SymbolicMemRange],
    conc_vals: &'a FastMap<ValueId, u128>,
    config: &'a TaintConcolicConfig,
}

fn detect_lut_inner(ctx: &LutCtx<'_>) -> Vec<LutLoadCandidate> {
    let (mid, info) = (ctx.mid, ctx.info);
    let mut reg_vns: Vec<Varnode> = ctx
        .tainted_regs
        .iter()
        .filter_map(|n| info.registers.varnode_by_name(n))
        .collect();
    reg_vns.sort();
    let mut tainted: FastSet<ValueId> = new_fast_set();
    for (idx, vi) in mid.values.iter().enumerate() {
        let src = match (vi.origin, vi.source) {
            (ValueOrigin::Param(_), Some(vn)) | (ValueOrigin::LiveIn(vn), _) => vn,
            _ => continue,
        };
        if reg_vns.iter().any(|tv| tv.overlaps(src)) {
            let _ins = tainted.insert(ValueId(idx as u32));
        }
    }
    let mut defs: FastMap<ValueId, ExprId> = new_fast_map();
    for blk in mid.blocks.values() {
        for &eid in &blk.effects {
            if let Some(&EffectOp::Assign { dst, expr }) = mid.effects.get(eid.index()) {
                let _p = defs.insert(dst, expr);
            }
        }
    }
    for _ in 0..32 {
        let mut changed = false;
        for blk in mid.blocks.values() {
            for phi in &blk.phis {
                if !tainted.contains(&phi.dst)
                    && phi.incoming.iter().any(|&(_, v)| tainted.contains(&v))
                {
                    changed |= tainted.insert(phi.dst);
                }
            }
            for &eid in &blk.effects {
                match mid.effects.get(eid.index()) {
                    Some(EffectOp::Assign { dst, expr }) if !tainted.contains(dst) => {
                        if expr_is_tainted(mid, *expr, &tainted, 0) {
                            changed |= tainted.insert(*dst);
                        }
                    }
                    Some(EffectOp::Load {
                        dst,
                        space,
                        addr,
                        size,
                        ..
                    }) if !tainted.contains(dst) => {
                        let in_range =
                            eval_clean_addr(mid, *addr, &defs, ctx.conc_vals, &tainted, 0)
                                .is_some_and(|o| {
                                    range_overlaps_any(
                                        *space,
                                        o,
                                        u64::from(*size),
                                        ctx.tainted_ranges,
                                    )
                                });
                        if in_range || expr_is_tainted(mid, *addr, &tainted, 0) {
                            changed |= tainted.insert(*dst);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = Vec::new();
    for (&bb, blk) in &mid.blocks {
        for &eid in &blk.effects {
            let Some(EffectOp::Load {
                dst,
                space,
                addr,
                size,
                ..
            }) = mid.effects.get(eid.index())
            else {
                continue;
            };
            let Some((base_off, index_expr)) =
                split_base_index(mid, *addr, &defs, ctx.conc_vals, &tainted, 0)
            else {
                continue;
            };
            let table_base = Address::new(*space, base_off);
            if !is_const_untainted(ctx.mmu, table_base, 256, ctx.tainted_ranges) {
                continue;
            }
            let distinct = probe_table_distinct(ctx.mmu, ctx.view, table_base);
            let is_lut = if ctx.config.concretize_all_symbolic_table_loads {
                distinct > 0
            } else {
                distinct >= ctx.config.lut_min_distinct_bytes
            };
            if is_lut {
                out.push(LutLoadCandidate {
                    block: bb,
                    effect: eid,
                    dst: *dst,
                    site: mid.origin_addrs.get(eid.index()).copied().flatten(),
                    table_base,
                    index_expr,
                    addr_expr: *addr,
                    size: *size,
                    distinct_table_bytes: distinct,
                });
            }
        }
    }
    out
}

/// Run `Taint -> Concolic` exploration directly from a live [`Emulator`] (without mutating it),
/// symbolizing only tainted registers/memory from `shadow`, auto-concretizing crypto/LUT indexed
/// loads when enabled, and replay-verifying every witness against a fresh cloned [`Emulator`].
pub fn taint_concolic_from_emu(
    emu: &Emulator,
    shadow: &ShadowState,
    isa: &Arc<CompiledIsa>,
    target: SymTarget,
    solver: &dyn SymSolver,
    config: &TaintConcolicConfig,
) -> Result<TaintConcolicReport, QueryError> {
    if emu.isa_info().arch != isa.info().arch {
        return Err(QueryError::SolverError(format!(
            "architecture mismatch: emulator is {}, isa is {}",
            emu.isa_info().arch,
            isa.info().arch
        )));
    }
    let info = isa.info();
    let big_endian = info.endian == Endianness::Big;
    let seed_summary = extract_taint_seed(shadow, info, info.default_space, config);
    let sym_reg_set: BTreeSet<String> = seed_summary.symbolic_regs.iter().cloned().collect();
    let merged_code =
        gather_emu_code_slices(emu, target, config.live.max_code_window.max(PAGE_SIZE))?;
    let mut seed = LiveSeedState::from_emu(
        emu,
        &[],
        seed_summary.symbolic_regs.clone(),
        seed_summary.symbolic_mem_ranges.clone(),
    )?;
    seed.mem_slices = merged_code;

    let db = build_program_db(info, &seed.mem_slices)?;
    let view = db.view();
    let ctx = seed.context.unwrap_or_else(|| isa.default_context());
    let (lifted, mut mid) = lift_and_lower(isa, &view, seed.pc, ctx)?;

    let reg_bytes = collect_seed_reg_bytes(&seed, info, big_endian);
    let conc_vals =
        compute_concrete_vals(&mid, info, emu.mmu(), Some(&view), &reg_bytes, big_endian);
    let lut_cands = detect_lut_inner(&LutCtx {
        mid: &mid,
        info,
        mmu: emu.mmu(),
        view: Some(&view),
        tainted_regs: &sym_reg_set,
        tainted_ranges: &seed_summary.symbolic_mem_ranges,
        conc_vals: &conc_vals,
        config,
    });
    let lut_candidates_detected = lut_cands.len();
    let concretized_sites = if config.auto_concretize_luts && !lut_cands.is_empty() {
        apply_lut_concretization(
            &mut mid,
            emu,
            Some(&view),
            &conc_vals,
            &lut_cands,
            &seed_summary.symbolic_mem_ranges,
            config,
        )
    } else {
        Vec::new()
    };

    let target_addrs = resolve_target_addrs(&mid, Some(&lifted), target);
    let fallback = EmuMemFallback { mmu: emu.mmu() };
    let mut arena = SymArena::new(config.live.concolic.max_expr_nodes);
    let (init_env, init_mem, sym_regs) =
        build_taint_env(&seed, &mid, info, &reg_bytes, big_endian, &mut arena)?;
    let callees = BTreeMap::new();
    let sctx = SeededExploreCtx {
        view: Some(&view),
        mem_fallback: Some(&fallback),
        callees: &callees,
        init_env: Some(init_env),
        init_mem: Some(init_mem),
    };
    let report = ConcolicEngine::new(config.live.concolic.clone())
        .explore_seeded(&mid, sctx, &mut arena, target, solver)?;

    let mut witnesses = Vec::with_capacity(report.witnesses.len());
    for w in &report.witnesses {
        let mut reg_assignments = BTreeMap::new();
        for (rname, vname, off, sz) in &sym_regs {
            let val = w
                .model
                .get(vname)
                .copied()
                .unwrap_or_else(|| read_reg_bytes(&reg_bytes, *off, *sz, big_endian));
            let _p = reg_assignments.insert(rname.clone(), val);
        }
        let mut mem_writes = Vec::with_capacity(seed_summary.symbolic_mem_ranges.len());
        for range in &seed_summary.symbolic_mem_ranges {
            if range.len == 0 {
                continue;
            }
            let bytes: Vec<u8> = (0..range.len)
                .map(|i| {
                    w.model
                        .get(&range.var_name(i))
                        .map(|&v| (v & 0xff) as u8)
                        .or_else(|| {
                            fallback.read_u8(Address::new(
                                range.addr.space,
                                range.addr.offset + u64::from(i),
                            ))
                        })
                        .unwrap_or(0)
                })
                .collect();
            mem_writes.push(LiveMemSlice::new(range.addr, bytes));
        }
        let mut lw = LiveWitness {
            witness: w.clone(),
            reg_assignments,
            mem_writes,
            replay: None,
        };
        if config.live.verify_replay {
            let mut fresh = Emulator::from_compiled_isa(Arc::clone(isa));
            fresh.set_config(*emu.config());
            *fresh.cpu_mut() = emu.cpu().clone();
            *fresh.mmu_mut() = emu.mmu().clone();
            lw.replay = Some(replay_on_emulator(
                &mut fresh,
                &lw,
                &target_addrs,
                config.live.max_replay_insns,
            )?);
        }
        witnesses.push(lw);
    }

    Ok(TaintConcolicReport {
        seed: seed_summary,
        live: LiveConcolicReport {
            report,
            witnesses,
            entry_pc: seed.pc,
            lifted_blocks: mid.blocks.len(),
        },
        concretized_sites,
        lut_candidates_detected,
    })
}

fn collect_seed_reg_bytes(
    seed: &LiveSeedState,
    info: &IsaInfo,
    big_endian: bool,
) -> FastMap<u64, u8> {
    let mut entries: Vec<(&RegisterDef, &str, u128)> = seed
        .regs
        .iter()
        .filter_map(|(n, &v)| {
            let d = info.registers.by_name(n)?;
            (d.size > 0 && d.size <= 16).then_some((d, n.as_str(), v))
        })
        .collect();
    entries.sort_by_key(|&(d, n, _)| (Reverse(d.size), d.offset, n));
    let mut map: FastMap<u64, u8> = new_fast_map();
    for (def, _, val) in entries {
        let sz = def.size as usize;
        for i in 0..sz {
            let sb = if big_endian { sz - 1 - i } else { i };
            let _p = map.insert(
                def.offset.wrapping_add(i as u64),
                ((val >> (sb * 8)) & 0xff) as u8,
            );
        }
    }
    map
}

fn compute_concrete_vals(
    mid: &MidFunc,
    info: &IsaInfo,
    mmu: &SoftMmu,
    view: Option<&ProgramView>,
    reg_bytes: &FastMap<u64, u8>,
    big_endian: bool,
) -> FastMap<ValueId, u128> {
    let mut vals: FastMap<ValueId, u128> = new_fast_map();
    for (idx, vi) in mid.values.iter().enumerate() {
        let vn = match (vi.origin, vi.source) {
            (ValueOrigin::Param(_), Some(s)) | (ValueOrigin::LiveIn(s), _)
                if s.space == info.register_space && s.size > 0 && s.size <= 16 =>
            {
                s
            }
            _ => continue,
        };
        let _p = vals.insert(
            ValueId(idx as u32),
            read_reg_bytes(reg_bytes, vn.offset, vn.size, big_endian),
        );
    }
    for _ in 0..16 {
        let mut changed = false;
        for blk in mid.blocks.values() {
            for &eid in &blk.effects {
                let (dst, expr, load) = match mid.effects.get(eid.index()) {
                    Some(EffectOp::Assign { dst, expr }) => (*dst, *expr, None),
                    Some(EffectOp::Load {
                        dst,
                        space,
                        addr,
                        size,
                        ..
                    }) => (*dst, *addr, Some((*space, *size))),
                    _ => continue,
                };
                if vals.contains_key(&dst) {
                    continue;
                }
                if let Some(v) = eval_expr_concrete(mid, expr, &vals, 0) {
                    let resolved = match load {
                        Some((sp, sz)) => {
                            read_guest_int(mmu, view, Address::new(sp, v as u64), sz, big_endian)
                        }
                        None => Some(v),
                    };
                    if let Some(rv) = resolved {
                        let bits = mid.values.get(dst.index()).map_or(64, |vi| vi.bits);
                        changed |= vals.insert(dst, mask_u128(rv, bits)).is_none();
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    vals
}

fn apply_lut_concretization(
    mid: &mut MidFunc,
    emu: &Emulator,
    view: Option<&ProgramView>,
    conc_vals: &FastMap<ValueId, u128>,
    candidates: &[LutLoadCandidate],
    tainted_ranges: &[SymbolicMemRange],
    config: &TaintConcolicConfig,
) -> Vec<ConcretizedSite> {
    let mmu = emu.mmu();
    let big_endian = emu.isa_info().endian == Endianness::Big;
    let mut applied = Vec::new();
    let mut next_bb = mid.blocks.keys().next_back().map_or(0, |b| b.0) + 1;
    for cand in candidates.iter().take(config.max_concretized_sites) {
        let (Some(c_addr_raw), Some(c_idx)) = (
            eval_expr_concrete(mid, cand.addr_expr, conc_vals, 0),
            eval_expr_concrete(mid, cand.index_expr, conc_vals, 0),
        ) else {
            continue;
        };
        let c_addr = Address::new(cand.table_base.space, c_addr_raw as u64);
        if !is_const_untainted(mmu, c_addr, u64::from(cand.size), tainted_ranges) {
            continue;
        }
        let Some(c_val) = read_guest_int(mmu, view, c_addr, cand.size, big_endian) else {
            continue;
        };
        let dst_bits = mid
            .values
            .get(cand.dst.index())
            .map_or((cand.size * 8) as u16, |v| v.bits);
        let c_expr = mid.const_expr(dst_bits, c_val);
        if let Some(slot) = mid.effects.get_mut(cand.effect.index()) {
            *slot = EffectOp::Assign {
                dst: cand.dst,
                expr: c_expr,
            };
        }
        let mut pinned = false;
        if config.pin_concretized_indices
            && let Some(ib) = mid.expr_bits(cand.index_expr)
            && (1..=128).contains(&ib)
            && let Some((owner_bb, eff_pos)) = mid.blocks.iter().find_map(|(&b, blk)| {
                blk.effects
                    .iter()
                    .position(|&e| e == cand.effect)
                    .map(|p| (b, p))
            })
        {
            let ic = mid.const_expr(ib, c_idx);
            let cond = mid.alloc_expr(PureExpr::Binary {
                op: BinaryOp::Eq,
                bits: 1,
                lhs: cand.index_expr,
                rhs: ic,
            });
            let (rest_bb, trap_bb) = (BlockId(next_bb), BlockId(next_bb + 1));
            next_bb += 2;
            let Some((orig_range, tail, orig_term)) = mid.blocks.get_mut(&owner_bb).map(|blk| {
                let t = blk.effects.split_off(eff_pos + 1);
                let term = core::mem::replace(
                    &mut blk.term,
                    Terminator::Branch {
                        cond,
                        then_bb: rest_bb,
                        else_bb: trap_bb,
                    },
                );
                (blk.origin_range, t, term)
            }) else {
                continue;
            };
            for succ in orig_term.successors() {
                if let Some(sb) = mid.blocks.get_mut(&succ) {
                    for phi in &mut sb.phis {
                        for (p, _) in &mut phi.incoming {
                            if *p == owner_bb {
                                *p = rest_bb;
                            }
                        }
                        phi.incoming.sort_by_key(|&(p, _)| p);
                    }
                    if let Some((_, ref mut inc)) = sb.mem_phi {
                        for (p, _) in inc.iter_mut() {
                            if *p == owner_bb {
                                *p = rest_bb;
                            }
                        }
                        inc.sort_by_key(|&(p, _)| p);
                    }
                }
            }
            let mk_blk = |id, effects, term| MidBlock {
                id,
                phis: Vec::new(),
                mem_phi: None,
                effects,
                term,
                origin_range: orig_range,
                is_internal: true,
            };
            mid.blocks.insert(rest_bb, mk_blk(rest_bb, tail, orig_term));
            mid.blocks.insert(
                trap_bb,
                mk_blk(
                    trap_bb,
                    Vec::new(),
                    Terminator::Trap("concretized LUT index guard".into()),
                ),
            );
            pinned = true;
        }
        applied.push(ConcretizedSite {
            effect: cand.effect,
            site: cand.site,
            table_base: cand.table_base,
            concrete_addr: c_addr,
            concrete_index: c_idx,
            concrete_value: c_val,
            width_bytes: cand.size,
            distinct_table_bytes: cand.distinct_table_bytes,
            index_pinned: pinned,
            reason: format!(
                "constant-table Load at {} ({} distinct bytes in 256B probe) indexed by tainted value",
                cand.table_base, cand.distinct_table_bytes
            ),
        });
    }
    applied
}

type BuiltTaintEnv = (
    BTreeMap<ValueId, SymExprId>,
    SymMem,
    Vec<(String, String, u64, u32)>,
);

fn build_taint_env(
    seed: &LiveSeedState,
    mid: &MidFunc,
    info: &IsaInfo,
    reg_bytes: &FastMap<u64, u8>,
    big_endian: bool,
    arena: &mut SymArena,
) -> Result<BuiltTaintEnv, QueryError> {
    let mut exact_sym: FastMap<(u64, u32), SymExprId> = new_fast_map();
    let mut sym_bytes: FastMap<u64, SymExprId> = new_fast_map();
    let mut sym_regs = Vec::with_capacity(seed.symbolic_regs.len());
    for name in &seed.symbolic_regs {
        let Some(def) = info.registers.by_name(name) else {
            continue;
        };
        let vname = format!("reg_{name}");
        let var = arena.var(vname.clone(), (def.size * 8) as u16)?;
        let _p = exact_sym.insert((def.offset, def.size), var);
        for i in 0..def.size {
            let lo = if big_endian {
                (def.size - 1 - i) * 8
            } else {
                i * 8
            };
            let _p = sym_bytes.insert(
                def.offset.wrapping_add(u64::from(i)),
                arena.extract(lo as u16, 8, var)?,
            );
        }
        sym_regs.push((name.clone(), vname, def.offset, def.size));
    }
    let mut env = BTreeMap::new();
    for (idx, vi) in mid.values.iter().enumerate() {
        let vn = match (vi.origin, vi.source) {
            (ValueOrigin::Param(_), Some(s)) | (ValueOrigin::LiveIn(s), _)
                if s.space == info.register_space && s.size > 0 && s.size <= 16 =>
            {
                s
            }
            _ => continue,
        };
        let vid = ValueId(idx as u32);
        if let Some(&ex) = exact_sym.get(&(vn.offset, vn.size)) {
            let _p = env.insert(vid, arena.zext(vi.bits, ex)?);
        } else if (0..vn.size).any(|i| sym_bytes.contains_key(&(vn.offset + u64::from(i)))) {
            let mut acc = None;
            for i in 0..vn.size {
                let off =
                    vn.offset
                        .wrapping_add(u64::from(if big_endian { i } else { vn.size - 1 - i }));
                let be = match sym_bytes.get(&off) {
                    Some(&sb) => sb,
                    None => arena.bv_const(8, u128::from(*reg_bytes.get(&off).unwrap_or(&0)))?,
                };
                acc = Some(if let Some(hi) = acc {
                    arena.concat(hi, be)?
                } else {
                    be
                });
            }
            if let Some(e) = acc {
                let _p = env.insert(vid, arena.zext(vi.bits, e)?);
            }
        } else if (0..vn.size).all(|i| reg_bytes.contains_key(&(vn.offset + u64::from(i)))) {
            let val = read_reg_bytes(reg_bytes, vn.offset, vn.size, big_endian);
            let _p = env.insert(vid, arena.bv_const(vi.bits, val)?);
        }
    }
    let mut mem = SymMem::new(big_endian);
    for range in &seed.symbolic_mem_ranges {
        for i in 0..range.len {
            let var = arena.var(range.var_name(i), 8)?;
            mem.store(
                arena,
                range.addr.space,
                range.addr.offset + u64::from(i),
                1,
                var,
            )?;
        }
    }
    Ok((env, mem, sym_regs))
}

fn read_guest_int(
    mmu: &SoftMmu,
    view: Option<&ProgramView>,
    addr: Address,
    size: u32,
    big_endian: bool,
) -> Option<u128> {
    if size == 0 || size > 16 {
        return None;
    }
    let mut buf = [0u8; 16];
    let slice = &mut buf[..size as usize];
    if mmu.read_bytes_ro(addr, slice).is_err() {
        let v = view?;
        for (i, slot) in slice.iter_mut().enumerate() {
            // HYGIENE: unmapped guest byte reports None to skip concretization
            *slot = v.read_u8(addr.checked_add(i as u64)?).ok()?;
        }
    }
    let mut val = 0u128;
    for (i, &b) in slice.iter().enumerate() {
        let sb = if big_endian { slice.len() - 1 - i } else { i };
        val |= u128::from(b) << (sb * 8);
    }
    Some(val)
}

fn is_const_untainted(
    mmu: &SoftMmu,
    addr: Address,
    len: u64,
    tainted_ranges: &[SymbolicMemRange],
) -> bool {
    if len == 0 || range_overlaps_any(addr.space, addr.offset, len, tainted_ranges) {
        return false;
    }
    let Some(end) = addr.offset.checked_add(len) else {
        return false;
    };
    let wbit = PagePerm::WRITE.bits();
    let mut cur = addr.offset;
    while cur < end {
        let pfn = cur >> PAGE_SHIFT;
        let off = (cur as usize) & (PAGE_SIZE - 1);
        let step = ((PAGE_SIZE - off) as u64).min(end - cur) as usize;
        if let Some(perms) = mmu.page_perm_slice(addr.space, pfn)
            && perms[off..off + step].iter().any(|&p| (p & wbit) != 0)
        {
            return false;
        }
        cur += step as u64;
    }
    true
}

fn probe_table_distinct(mmu: &SoftMmu, view: Option<&ProgramView>, base: Address) -> usize {
    let (mut seen, mut count) = ([false; 256], 0usize);
    for i in 0..256u64 {
        let Some(b) = base
            .checked_add(i)
            .and_then(|a| read_guest_int(mmu, view, a, 1, false))
        else {
            break;
        };
        count += usize::from(!core::mem::replace(&mut seen[b as usize], true));
    }
    count
}

fn range_overlaps_any(
    space: AddressSpaceId,
    off: u64,
    len: u64,
    ranges: &[SymbolicMemRange],
) -> bool {
    let Some(end) = off.checked_add(len) else {
        return false;
    };
    ranges.iter().any(|r| {
        r.addr.space == space
            && r.len > 0
            && r.addr.offset < end
            && off < r.addr.offset.saturating_add(u64::from(r.len))
    })
}

fn expr_is_tainted(mid: &MidFunc, id: ExprId, tainted: &FastSet<ValueId>, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    match mid.exprs.get(id.index()) {
        Some(PureExpr::Value(v)) => tainted.contains(v),
        Some(expr) => {
            let mut hit = false;
            expr.for_each_child(|c| {
                if !hit && expr_is_tainted(mid, c, tainted, depth + 1) {
                    hit = true;
                }
            });
            hit
        }
        None => false,
    }
}

fn eval_clean_addr(
    mid: &MidFunc,
    id: ExprId,
    defs: &FastMap<ValueId, ExprId>,
    conc: &FastMap<ValueId, u128>,
    tainted: &FastSet<ValueId>,
    depth: usize,
) -> Option<u64> {
    if depth > 16 {
        return None;
    }
    match mid.exprs.get(id.index())? {
        // HYGIENE: >64-bit const cannot be a guest address
        PureExpr::Const { value, .. } => u64::try_from(*value).ok(),
        PureExpr::GlobalAddr { addr, .. } => Some(addr.offset),
        PureExpr::Value(v) => {
            if let Some(&e) = defs.get(v) {
                eval_clean_addr(mid, e, defs, conc, tainted, depth + 1)
            } else if !tainted.contains(v) {
                // HYGIENE: >64-bit reg cannot be a guest address
                conc.get(v).and_then(|&c| u64::try_from(c).ok())
            } else {
                None
            }
        }
        PureExpr::Cast {
            kind: CastKind::ZExt | CastKind::Bitcast | CastKind::IntToPtr | CastKind::PtrToInt,
            src,
            ..
        } => eval_clean_addr(mid, *src, defs, conc, tainted, depth + 1),
        _ => None,
    }
}

fn split_base_index(
    mid: &MidFunc,
    id: ExprId,
    defs: &FastMap<ValueId, ExprId>,
    conc: &FastMap<ValueId, u128>,
    tainted: &FastSet<ValueId>,
    depth: usize,
) -> Option<(u64, ExprId)> {
    if depth > 16 {
        return None;
    }
    match mid.exprs.get(id.index())? {
        PureExpr::Value(v) => split_base_index(mid, *defs.get(v)?, defs, conc, tainted, depth + 1),
        PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } => [(*lhs, *rhs), (*rhs, *lhs)].into_iter().find_map(|(a, b)| {
            let base = eval_clean_addr(mid, a, defs, conc, tainted, depth + 1)?;
            (base >= 0x1000 && expr_is_tainted(mid, b, tainted, 0)).then_some((base, b))
        }),
        PureExpr::PtrAdd { base, index, .. } => {
            let b = eval_clean_addr(mid, *base, defs, conc, tainted, depth + 1)?;
            (b >= 0x1000 && expr_is_tainted(mid, *index, tainted, 0)).then_some((b, *index))
        }
        PureExpr::PtrSub { base, offset, .. } => {
            let (b, idx) = split_base_index(mid, *base, defs, conc, tainted, depth + 1)?;
            Some((b.wrapping_add(*offset as u64), idx))
        }
        PureExpr::Cast { src, .. } => split_base_index(mid, *src, defs, conc, tainted, depth + 1),
        _ => None,
    }
}

fn eval_expr_concrete(
    mid: &MidFunc,
    id: ExprId,
    vals: &FastMap<ValueId, u128>,
    depth: usize,
) -> Option<u128> {
    if depth > 32 {
        return None;
    }
    match mid.exprs.get(id.index())? {
        PureExpr::Const { bits, value } => Some(mask_u128(*value, *bits)),
        PureExpr::GlobalAddr { bits, addr } => Some(mask_u128(u128::from(addr.offset), *bits)),
        PureExpr::Value(v) => vals.get(v).copied(),
        PureExpr::Unary { op, bits, arg } => {
            let a = eval_expr_concrete(mid, *arg, vals, depth + 1)?;
            let r = match op {
                UnaryOp::Neg => a.wrapping_neg(),
                UnaryOp::BitNot => !a,
                UnaryOp::BoolNot => u128::from(a == 0),
                _ => return None,
            };
            Some(mask_u128(r, *bits))
        }
        PureExpr::Binary { op, bits, lhs, rhs } => {
            let l = eval_expr_concrete(mid, *lhs, vals, depth + 1)?;
            let r = eval_expr_concrete(mid, *rhs, vals, depth + 1)?;
            let res = match op {
                BinaryOp::Add => l.wrapping_add(r),
                BinaryOp::Sub => l.wrapping_sub(r),
                BinaryOp::Mul => l.wrapping_mul(r),
                BinaryOp::BitAnd => l & r,
                BinaryOp::BitOr => l | r,
                BinaryOp::BitXor => l ^ r,
                BinaryOp::Shl => {
                    if r >= u128::from(*bits) {
                        0
                    } else {
                        l.wrapping_shl(r as u32)
                    }
                }
                BinaryOp::LShr => {
                    let lw = mid.expr_bits(*lhs)?;
                    if r >= u128::from(lw) {
                        0
                    } else {
                        mask_u128(l, lw).wrapping_shr(r as u32)
                    }
                }
                _ => return None,
            };
            Some(mask_u128(res, *bits))
        }
        PureExpr::Extract { low_bit, bits, src } => {
            let s = eval_expr_concrete(mid, *src, vals, depth + 1)?;
            Some(if *low_bit >= 128 {
                0
            } else {
                mask_u128(s >> *low_bit, *bits)
            })
        }
        PureExpr::Concat { hi, lo, bits } => {
            let hv = eval_expr_concrete(mid, *hi, vals, depth + 1)?;
            let lv = eval_expr_concrete(mid, *lo, vals, depth + 1)?;
            let lb = mid.expr_bits(*lo)?;
            let hi_part = if lb >= 128 {
                0
            } else {
                hv.wrapping_shl(u32::from(lb))
            };
            Some(mask_u128(hi_part | mask_u128(lv, lb), *bits))
        }
        PureExpr::Cast { bits, kind, src } => {
            let s = eval_expr_concrete(mid, *src, vals, depth + 1)?;
            let sb = mid.expr_bits(*src)?;
            let r = match kind {
                CastKind::ZExt
                | CastKind::Bitcast
                | CastKind::IntToPtr
                | CastKind::PtrToInt
                | CastKind::Trunc => mask_u128(s, sb),
                CastKind::SExt => sext_u128(s, sb) as u128,
                _ => return None,
            };
            Some(mask_u128(r, *bits))
        }
        PureExpr::PtrAdd {
            bits,
            base,
            index,
            stride,
        } => {
            let b = eval_expr_concrete(mid, *base, vals, depth + 1)?;
            let idx = eval_expr_concrete(mid, *index, vals, depth + 1)?;
            Some(mask_u128(
                b.wrapping_add(idx.wrapping_mul(i128::from(*stride) as u128)),
                *bits,
            ))
        }
        PureExpr::PtrSub { bits, base, offset } => {
            let b = eval_expr_concrete(mid, *base, vals, depth + 1)?;
            Some(mask_u128(
                b.wrapping_add(i128::from(*offset) as u128),
                *bits,
            ))
        }
        _ => None,
    }
}
