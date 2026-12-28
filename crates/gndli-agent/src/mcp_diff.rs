// SPDX-License-Identifier: MIT OR Apache-2.0
//! MCP v2 `diff` composite tool handler (`diff`, `migrate`, `diff_blocks`) with optional
//! `fid_db` library demarcation, FID-aware `BSim` dispatch, lifted basic-block enrichment, and
//! interior-annotation-preserving migration.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use gndli_core::{Perms, ProgramDb, ProgramView};
use gndli_lift::{CfgEdgeKind, LiftedFunction, Lifter, lift_function};
use gndli_loader::{
    BinaryDiff, BsimDiffReport, DiffMode, DiffOutcome, FidIndex, LiftedFunctionFeatures,
    LoadOptions, diff_basic_blocks, diff_programs_bsim, diff_programs_bsim_with_features,
    load_bytes,
};
use serde::Serialize;

use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_tools_dto::{
    DiffBlocksResponse, DiffBsimMatchDto, DiffBsimResponse, DiffFastMatchDto, DiffFastResponse,
    DiffMigrateResponse,
};
use crate::mcp_v2_args::{DiffAction, DiffArgs};
use crate::sandbox::SandboxMode;
use crate::session::{AgentWorkspace, ProjectSession};
use crate::session_diff_fid::{
    DEFAULT_FID_MIN_CONFIDENCE_BPS, FidDemarcationDto, FidDiffSummaryDto, bsim_options_with_fid,
    diff_views_with_fid, fid_demarcate_view, fid_seed_db, lifted_to_bb_features,
    load_fid_index_checked,
};

/// Domain-separation prefix hashed before lifted CFG edge offsets.
const CFG_EDGE_HASH_DOMAIN: &[u8] = b"gndli::cfg_edges::v1\0";
/// FNV-1a 64-bit offset basis seeding the lifted MD-index accumulator.
const MD_INDEX_FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime used by the lifted MD-index accumulator.
const MD_INDEX_FNV_PRIME: u64 = 0x0100_0000_01b3;
/// Bit shift mixing block ordinal into the MD-index accumulator.
const MD_INDEX_ORDINAL_SHIFT: u32 = 16;
/// Constants at or below this value are treated as noise (offsets, small immediates).
const MIN_INTERESTING_CONSTANT: u64 = 0xff;
/// Maximum distinct constants collected per lifted function.
const MAX_LIFTED_CONSTANTS: usize = 1_024;
/// Label reported for an inline (non-session) `B` input.
const INLINE_TARGET_LABEL: &str = "inline";

/// Polymorphic strongly-typed response for `diff` actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum DiffToolResponse {
    Migrate(Box<DiffMigrateResponse>),
    Blocks(Box<DiffBlocksResponse>),
    Bsim(DiffBsimResponse),
    Fast(DiffFastResponse),
}

/// Program `B` of a diff: either a named workspace session or an inline loaded database.
enum DiffSideB {
    Session(Arc<ProjectSession>),
    Inline(Box<ProgramDb>),
}

/// Labels and optional FID summary shared by every diff response.
struct DiffLabels {
    target_a: String,
    target_b: String,
    fid: Option<FidDiffSummaryDto>,
}

/// Diff two workspace targets or the active target against another binary input.
pub(crate) fn handle_diff_tool(
    workspace: &AgentWorkspace,
    args: &DiffArgs,
    sandbox: SandboxMode,
) -> Result<DiffToolResponse, AgentError> {
    let sess_a = match args.target_a.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(tid) => workspace
            .get_session(tid)
            .ok_or_else(|| AgentError::NotFound {
                kind: "target",
                id: tid.to_string(),
            })?,
        None => workspace.active_session(),
    };
    let view_a = sess_a.view()?;
    let fid: Option<FidIndex> = match args.fid_db.as_deref().map(str::trim) {
        Some(p) if !p.is_empty() => Some(load_fid_index_checked(Path::new(p), sandbox)?),
        _ => None,
    };
    let target_b_id = args.target_b.as_deref().filter(|s| !s.trim().is_empty());
    let mut seeded_b: Option<FidDemarcationDto> = None;
    let side_b =
        match target_b_id {
            Some(tid) => DiffSideB::Session(workspace.get_session(tid).ok_or_else(|| {
                AgentError::NotFound {
                    kind: "target",
                    id: tid.to_string(),
                }
            })?),
            None => {
                let bytes = args.input.read_bytes_checked(sandbox)?;
                let (mut db, _rep) = load_bytes(&bytes, &LoadOptions::default())?;
                if let Some(index) = fid.as_ref() {
                    seeded_b = Some(fid_seed_db(&mut db, index)?);
                }
                DiffSideB::Inline(Box::new(db))
            }
        };
    let view_b = match &side_b {
        DiffSideB::Inline(db) => db.view(),
        DiffSideB::Session(sb) => sb.view()?,
    };
    let mode_raw = args.mode.as_deref().unwrap_or("fast");
    let mode = DiffMode::parse(mode_raw).ok_or_else(|| {
        AgentError::InvalidArgument(format!(
            "invalid diff mode `{mode_raw}` (expected fast|bsim)"
        ))
    })?;
    let labels = DiffLabels {
        target_a: args
            .target_a
            .as_deref()
            .unwrap_or_else(|| workspace.active_id())
            .to_string(),
        target_b: target_b_id.unwrap_or(INLINE_TARGET_LABEL).to_string(),
        fid: fid.as_ref().map(|index| FidDiffSummaryDto {
            index_entries: index.len(),
            min_confidence_bps: DEFAULT_FID_MIN_CONFIDENCE_BPS,
            side_a: fid_demarcate_view(&view_a, index),
            side_b: seeded_b
                .clone()
                .unwrap_or_else(|| fid_demarcate_view(&view_b, index)),
        }),
    };
    let lift_sess_b: &ProjectSession = match &side_b {
        DiffSideB::Session(sb) => sb,
        DiffSideB::Inline(_) => &sess_a,
    };

    match args.action {
        DiffAction::Migrate => {
            let DiffSideB::Session(target_sess) = &side_b else {
                return Err(AgentError::InvalidArgument(
                    "diff.migrate requires `target_b` referencing a named workspace session"
                        .to_string(),
                ));
            };
            let report = diff_programs_bsim(&view_a, &view_b, &bsim_options_with_fid(fid.as_ref()));
            let opts = args.options.clone().unwrap_or_default();
            let dry_run = args.dry_run.unwrap_or(false);
            let outcome =
                target_sess.migrate_from_lifted(&sess_a, &view_a, &report, &opts, dry_run)?;
            Ok(DiffToolResponse::Migrate(Box::new(DiffMigrateResponse {
                action: "migrate",
                mode: "bsim",
                target_a: labels.target_a,
                target_b: labels.target_b,
                dry_run,
                similarity_bps: report.cascade.similarity_bps,
                struct_drifts: report.struct_drifts,
                invariant_struct_count: report.invariant_struct_count,
                plan: outcome.plan,
                applied: outcome.applied,
                block_mapping: outcome.block_mapping,
                fid: labels.fid,
            })))
        }
        DiffAction::DiffBlocks => {
            let fa_sel = args
                .func_a
                .as_ref()
                .or(args.func.as_ref())
                .map(|s| s.as_str())
                .ok_or_else(|| {
                    AgentError::InvalidArgument("diff.diff_blocks requires `func_a`".to_string())
                })?;
            let fb_sel = args
                .func_b
                .as_ref()
                .or(args.cand_func.as_ref())
                .map(|s| s.as_str())
                .unwrap_or(fa_sel);
            let lifted_a = lift_func_for_diff(&sess_a, &view_a, fa_sel)?;
            let lifted_b = lift_func_for_diff(lift_sess_b, &view_b, fb_sel)?;
            let bbs_a = lifted_to_bb_features(&lifted_a, &view_a);
            let bbs_b = lifted_to_bb_features(&lifted_b, &view_b);
            let report = diff_basic_blocks(&bbs_a, &bbs_b);
            Ok(DiffToolResponse::Blocks(Box::new(DiffBlocksResponse {
                action: "diff_blocks",
                target_a: labels.target_a,
                target_b: labels.target_b,
                func_a: fa_sel.to_string(),
                func_b: fb_sel.to_string(),
                blocks_a: bbs_a.len(),
                blocks_b: bbs_b.len(),
                report,
            })))
        }
        DiffAction::Diff => {
            if mode == DiffMode::Bsim && args.use_lifted.unwrap_or(false) {
                let lifted_a = extract_lifted_bsim_features(&sess_a, &view_a)?;
                let lifted_b = extract_lifted_bsim_features(lift_sess_b, &view_b)?;
                let report = diff_programs_bsim_with_features(
                    &view_a,
                    &view_b,
                    &lifted_a,
                    &lifted_b,
                    &bsim_options_with_fid(fid.as_ref()),
                );
                return Ok(DiffToolResponse::Bsim(bsim_response(labels, report)));
            }
            Ok(
                match diff_views_with_fid(&view_a, &view_b, mode, fid.as_ref()) {
                    DiffOutcome::Bsim(report) => {
                        DiffToolResponse::Bsim(bsim_response(labels, report))
                    }
                    DiffOutcome::Fast(diff) => DiffToolResponse::Fast(fast_response(labels, &diff)),
                },
            )
        }
    }
}

fn bsim_response(labels: DiffLabels, report: BsimDiffReport) -> DiffBsimResponse {
    let matched: Vec<DiffBsimMatchDto> = report
        .cascade
        .matched
        .iter()
        .map(|m| DiffBsimMatchDto {
            addr_a: format_hex_addr(m.addr_a.offset),
            name_a: m.name_a.clone(),
            addr_b: format_hex_addr(m.addr_b.offset),
            name_b: m.name_b.clone(),
            stage: format!("{:?}", m.stage),
            confidence_bps: m.confidence.bps(),
        })
        .collect();
    DiffBsimResponse {
        mode: "bsim",
        target_a: labels.target_a,
        target_b: labels.target_b,
        similarity_bps: report.cascade.similarity_bps,
        matched_count: report.cascade.matched.len(),
        unmatched_a_count: report.cascade.unmatched_a.len(),
        unmatched_b_count: report.cascade.unmatched_b.len(),
        invariant_struct_count: report.invariant_struct_count,
        struct_drifts: report.struct_drifts,
        matched,
        fid: labels.fid,
    }
}

fn fast_response(labels: DiffLabels, diff: &BinaryDiff) -> DiffFastResponse {
    let matched: Vec<DiffFastMatchDto> = diff
        .matched
        .iter()
        .map(|m| DiffFastMatchDto {
            addr_a: format_hex_addr(m.addr_a.offset),
            name_a: m.name_a.clone(),
            addr_b: format_hex_addr(m.addr_b.offset),
            name_b: m.name_b.clone(),
            kind: format!("{:?}", m.kind),
            confidence_bps: m.confidence.bps(),
        })
        .collect();
    DiffFastResponse {
        mode: "fast",
        target_a: labels.target_a,
        target_b: labels.target_b,
        similarity_bps: diff.similarity_bps,
        matched_count: diff.matched.len(),
        unmatched_a_count: diff.unmatched_a.len(),
        unmatched_b_count: diff.unmatched_b.len(),
        matched,
        fid: labels.fid,
    }
}

fn lift_func_for_diff(
    sess: &ProjectSession,
    view: &ProgramView,
    selector: &str,
) -> Result<LiftedFunction, AgentError> {
    let default_space = view
        .default_space()
        .map_or(gndli_core::DEFAULT_RAM_SPACE, |s| s.id);
    let frec = crate::session_mut::resolve_func_in_view(view, selector, default_space)?;
    let mut inner = sess.lock()?;
    let isa = inner.ensure_isa()?;
    let lifter = Lifter::from_compiled_isa_arc(isa, Arc::clone(&inner.lift_cache));
    Ok(lift_function(&lifter, view, frec.entry, None)?)
}

fn extract_lifted_bsim_features(
    sess: &ProjectSession,
    view: &ProgramView,
) -> Result<BTreeMap<u64, LiftedFunctionFeatures>, AgentError> {
    let mut out = BTreeMap::new();
    let mut inner = sess.lock()?;
    let isa = inner.ensure_isa()?;
    let const_space = isa.info().const_space;
    let lifter = Lifter::from_compiled_isa_arc(isa, Arc::clone(&inner.lift_cache));
    for f in view.functions() {
        if !view
            .segment_at(f.entry)
            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
        {
            continue;
        }
        let Ok(lf) = lift_function(&lifter, view, f.entry, None) else {
            continue;
        };
        let block_count = u32::try_from(lf.blocks.len()).unwrap_or(u32::MAX);
        let mut edge_count = 0u32;
        let mut edge_hasher = blake3::Hasher::new();
        let _d = edge_hasher.update(CFG_EDGE_HASH_DOMAIN);
        let mut md_acc: u64 = MD_INDEX_FNV_OFFSET;
        let mut call_sequence = Vec::new();
        let mut mnemonics = Vec::new();
        let mut constants = BTreeSet::new();
        for (idx, bb) in lf.blocks.values().enumerate() {
            let deg = bb.edges.len() as u64;
            md_acc ^= ((idx as u64) << MD_INDEX_ORDINAL_SHIFT) ^ deg;
            md_acc = md_acc.wrapping_mul(MD_INDEX_FNV_PRIME);
            for inst in &bb.insts {
                mnemonics.push(inst.decoded.mnemonic.to_ascii_lowercase());
                for op in &inst.decoded.ops {
                    for inp in &op.inputs {
                        if inp.space == const_space
                            && inp.offset > MIN_INTERESTING_CONSTANT
                            && inp.offset != u64::MAX
                            && inp.offset != u64::from(u32::MAX)
                            && constants.len() < MAX_LIFTED_CONSTANTS
                        {
                            let _ins = constants.insert(inp.offset);
                        }
                    }
                }
            }
            for e in &bb.edges {
                if e.kind == CfgEdgeKind::Call {
                    if let Some(t) = e.target
                        && let Some(label) = view
                            .function_at(t)
                            .map(|tf| tf.name.clone())
                            .or_else(|| view.symbols_at(t).first().map(|s| s.name.clone()))
                    {
                        call_sequence.push(label);
                    }
                } else {
                    edge_count = edge_count.saturating_add(1);
                    let src_rel = bb.range.start.wrapping_sub(f.entry.offset);
                    let dst_rel = e
                        .target
                        .map_or(u64::MAX, |t| t.offset.wrapping_sub(f.entry.offset));
                    let _u1 = edge_hasher.update(&src_rel.to_le_bytes());
                    let _u2 = edge_hasher.update(&dst_rel.to_le_bytes());
                }
            }
        }
        let cfg_edge_hash = (edge_count > 0).then(|| *edge_hasher.finalize().as_bytes());
        let md_index = (block_count > 0).then_some(md_acc.max(1));
        let _prev = out.insert(
            f.entry.offset,
            LiftedFunctionFeatures {
                md_index,
                cfg_edge_hash,
                block_count,
                edge_count,
                loop_count: 0,
                call_sequence,
                call_seq_hash: None,
                constants,
                string_refs: BTreeSet::new(),
                mnemonics,
                bsim: None,
                spp: None,
                sig: None,
            },
        );
    }
    Ok(out)
}
