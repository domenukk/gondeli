// SPDX-License-Identifier: MIT OR Apache-2.0
//! `gndli diff` (FID-aware fast/`BSim` dispatch via `diff_programs_with_mode_and_options`),
//! `gndli unpack` (UPX or multi-stage `--transform` chains), and `gndli load --fid-db` helpers.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::Path;

use gndli_agent::{
    DEFAULT_FID_MIN_CONFIDENCE_BPS, FidDemarcationDto, FidDiffSummaryDto, FidLoadSummaryDto,
    MAX_LOAD_BYTES, ProjectSession, diff_views_with_fid, fid_index_from_bytes, fid_seed_db,
    parse_transform_chain,
};
use gndli_core::ProgramDb;
use gndli_loader::{
    BinaryDiff, BsimDiffReport, DiffOutcome, FidIndex, LoadOptions, load_bytes, unpack_upx,
};
use serde::Serialize;

use crate::args::{DiffArgs, UnpackArgs};
use crate::commands::read_regular_file_bounded_checked;
use crate::dto::{BsimDiffMatchDto, BsimDiffOutput};
use crate::error::CliError;
use crate::fs_safe::write_file_atomic_no_symlink;

/// Basis points per whole percent when rendering similarity.
const BPS_PER_PERCENT: u16 = 100;

#[derive(Serialize)]
struct DiffMatchSummary {
    addr_a: String,
    name_a: String,
    addr_b: String,
    name_b: String,
    kind: String,
    confidence_bps: u16,
}

#[derive(Serialize)]
struct DiffOutput {
    mode: String,
    bin_a: String,
    bin_b: String,
    similarity_bps: u16,
    matched_count: usize,
    unmatched_a_count: usize,
    unmatched_b_count: usize,
    matched: Vec<DiffMatchSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fid: Option<FidDiffSummaryDto>,
}

#[derive(Serialize)]
struct UnpackOutput {
    input: String,
    output: String,
    input_bytes: usize,
    output_bytes: usize,
    version: u8,
    format: u8,
    method: u8,
    block_count: usize,
    checksum_verified: bool,
    blake3: String,
}

/// JSON output for `gndli unpack --transform ...`.
#[derive(Serialize)]
struct UnpackChainOutput {
    input: String,
    output: String,
    input_bytes: usize,
    output_bytes: usize,
    transforms: Vec<String>,
    stages_applied: usize,
    emulate_steps: u64,
    blake3: String,
}

/// Read and parse a FID database (JSON `FidIndex` or reference binary) under `sandbox`.
pub(crate) fn read_fid_index(
    path: &Path,
    sandbox: gndli_agent::SandboxMode,
) -> Result<FidIndex, CliError> {
    let bytes = read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, sandbox)?;
    let label = path.file_stem().and_then(|s| s.to_str());
    Ok(fid_index_from_bytes(&bytes, label)?)
}

/// Seed `LIB:*` demarcations from the FID database at `path` into `db` (`gndli load --fid-db`).
pub(crate) fn seed_load_fid(
    db: &mut ProgramDb,
    path: &Path,
    sandbox: gndli_agent::SandboxMode,
) -> Result<FidLoadSummaryDto, CliError> {
    let fid = read_fid_index(path, sandbox)?;
    let demarcation = fid_seed_db(db, &fid)?;
    Ok(FidLoadSummaryDto {
        index_entries: fid.len(),
        min_confidence_bps: DEFAULT_FID_MIN_CONFIDENCE_BPS,
        demarcation,
    })
}

/// Render a FID demarcation summary line for text output.
pub(crate) fn write_fid_line<W: Write>(
    out: &mut W,
    label: &str,
    dem: &FidDemarcationDto,
) -> Result<(), CliError> {
    writeln!(
        out,
        "{label} lib_matches={} lib_regions={} seeded={} libraries=[{}]",
        dem.library_matches,
        dem.library_regions,
        dem.seeded,
        dem.libraries.join(",")
    )?;
    Ok(())
}

fn write_similarity<W: Write>(out: &mut W, sim: u16) -> Result<(), CliError> {
    writeln!(
        out,
        "similarity: {}.{:02}% ({sim} bps)",
        sim / BPS_PER_PERCENT,
        sim % BPS_PER_PERCENT
    )?;
    Ok(())
}

pub(crate) fn cmd_diff<W: Write>(args: &DiffArgs, out: &mut W) -> Result<(), CliError> {
    let opts = LoadOptions::default();
    let bytes_a = read_regular_file_bounded_checked(&args.bin_a, MAX_LOAD_BYTES, args.sandbox)?;
    let bytes_b = read_regular_file_bounded_checked(&args.bin_b, MAX_LOAD_BYTES, args.sandbox)?;
    let (mut db_a, _rep_a) = load_bytes(&bytes_a, &opts)?;
    let (mut db_b, _rep_b) = load_bytes(&bytes_b, &opts)?;
    let fid = match &args.fid_db {
        Some(path) => Some(read_fid_index(path, args.sandbox)?),
        None => None,
    };
    let fid_summary = match fid.as_ref() {
        Some(index) => Some(FidDiffSummaryDto {
            index_entries: index.len(),
            min_confidence_bps: DEFAULT_FID_MIN_CONFIDENCE_BPS,
            side_a: fid_seed_db(&mut db_a, index)?,
            side_b: fid_seed_db(&mut db_b, index)?,
        }),
        None => None,
    };
    let view_a = db_a.view();
    let view_b = db_b.view();
    match diff_views_with_fid(&view_a, &view_b, args.mode, fid.as_ref()) {
        DiffOutcome::Bsim(report) => write_bsim_diff(args, &report, fid_summary, out),
        DiffOutcome::Fast(diff) => write_fast_diff(args, &diff, fid_summary, out),
    }
}

fn write_fid_summary<W: Write>(
    out: &mut W,
    fid: Option<&FidDiffSummaryDto>,
) -> Result<(), CliError> {
    if let Some(summary) = fid {
        writeln!(out, "fid_db:     {} entries", summary.index_entries)?;
        write_fid_line(out, "  a:", &summary.side_a)?;
        write_fid_line(out, "  b:", &summary.side_b)?;
    }
    Ok(())
}

fn write_bsim_diff<W: Write>(
    args: &DiffArgs,
    report: &BsimDiffReport,
    fid: Option<FidDiffSummaryDto>,
    out: &mut W,
) -> Result<(), CliError> {
    if args.json {
        let matched: Vec<BsimDiffMatchDto> = report
            .cascade
            .matched
            .iter()
            .map(|m| BsimDiffMatchDto {
                addr_a: format!("{:#x}", m.addr_a.offset),
                name_a: m.name_a.clone(),
                addr_b: format!("{:#x}", m.addr_b.offset),
                name_b: m.name_b.clone(),
                stage: format!("{:?}", m.stage),
                confidence_bps: m.confidence.bps(),
            })
            .collect();
        let payload = BsimDiffOutput {
            mode: "bsim",
            bin_a: args.bin_a.display().to_string(),
            bin_b: args.bin_b.display().to_string(),
            similarity_bps: report.cascade.similarity_bps,
            matched_count: report.cascade.matched.len(),
            unmatched_a_count: report.cascade.unmatched_a.len(),
            unmatched_b_count: report.cascade.unmatched_b.len(),
            invariant_struct_count: report.invariant_struct_count,
            struct_drifts: &report.struct_drifts,
            matched,
            fid,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(out, "mode:       bsim")?;
        write_similarity(out, report.cascade.similarity_bps)?;
        writeln!(
            out,
            "matched: {}  unmatched_a: {}  unmatched_b: {}  struct_drifts: {} (invariant: {})",
            report.cascade.matched.len(),
            report.cascade.unmatched_a.len(),
            report.cascade.unmatched_b.len(),
            report.struct_drifts.len(),
            report.invariant_struct_count
        )?;
        write_fid_summary(out, fid.as_ref())?;
        for m in &report.cascade.matched {
            writeln!(
                out,
                "  {} ({:#x}) <-> {} ({:#x}) [{:?}, {} bps]",
                m.name_a,
                m.addr_a.offset,
                m.name_b,
                m.addr_b.offset,
                m.stage,
                m.confidence.bps()
            )?;
        }
        for d in &report.struct_drifts {
            writeln!(out, "  struct_drift: {} -> {:?}", d.name, d.drift)?;
        }
    }
    out.flush()?;
    Ok(())
}

fn write_fast_diff<W: Write>(
    args: &DiffArgs,
    diff: &BinaryDiff,
    fid: Option<FidDiffSummaryDto>,
    out: &mut W,
) -> Result<(), CliError> {
    let output = DiffOutput {
        mode: "fast".to_string(),
        bin_a: args.bin_a.display().to_string(),
        bin_b: args.bin_b.display().to_string(),
        similarity_bps: diff.similarity_bps,
        matched_count: diff.matched.len(),
        unmatched_a_count: diff.unmatched_a.len(),
        unmatched_b_count: diff.unmatched_b.len(),
        matched: diff
            .matched
            .iter()
            .map(|m| DiffMatchSummary {
                addr_a: format!("{:#x}", m.addr_a.offset),
                name_a: m.name_a.clone(),
                addr_b: format!("{:#x}", m.addr_b.offset),
                name_b: m.name_b.clone(),
                kind: format!("{:?}", m.kind),
                confidence_bps: m.confidence.bps(),
            })
            .collect(),
        fid,
    };
    if args.json {
        serde_json::to_writer_pretty(&mut *out, &output)?;
        writeln!(out)?;
    } else {
        write_similarity(out, output.similarity_bps)?;
        writeln!(
            out,
            "matched: {}  unmatched_a: {}  unmatched_b: {}",
            output.matched_count, output.unmatched_a_count, output.unmatched_b_count
        )?;
        write_fid_summary(out, output.fid.as_ref())?;
        for m in &output.matched {
            writeln!(
                out,
                "  {} ({}) <-> {} ({}) [{}, {} bps]",
                m.name_a, m.addr_a, m.name_b, m.addr_b, m.kind, m.confidence_bps
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

pub(crate) fn cmd_unpack<W: Write>(args: &UnpackArgs, out: &mut W) -> Result<(), CliError> {
    let bytes = read_regular_file_bounded_checked(&args.input, MAX_LOAD_BYTES, args.sandbox)?;
    if !args.transforms.is_empty() {
        return cmd_unpack_chain(args, &bytes, out);
    }
    let unpacked = unpack_upx(&bytes)?;
    write_file_atomic_no_symlink(&args.out, &unpacked.bytes)?;
    let digest = blake3::hash(&unpacked.bytes).to_hex().to_string();
    let payload = UnpackOutput {
        input: args.input.display().to_string(),
        output: args.out.display().to_string(),
        input_bytes: bytes.len(),
        output_bytes: unpacked.bytes.len(),
        version: unpacked.version,
        format: unpacked.format,
        method: unpacked.method,
        block_count: unpacked.block_count,
        checksum_verified: unpacked.checksum_verified,
        blake3: digest,
    };
    if args.json {
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(
            out,
            "unpacked {} -> {} ({} -> {} bytes, method={}, blocks={}, checksum_ok={})",
            payload.input,
            payload.output,
            payload.input_bytes,
            payload.output_bytes,
            payload.method,
            payload.block_count,
            payload.checksum_verified
        )?;
    }
    out.flush()?;
    Ok(())
}

fn cmd_unpack_chain<W: Write>(
    args: &UnpackArgs,
    bytes: &[u8],
    out: &mut W,
) -> Result<(), CliError> {
    let stages = parse_transform_chain(&args.transforms)?;
    let sess = ProjectSession::new();
    sess.set_sandbox_mode(args.sandbox)?;
    let report = sess.run_payload_transform_chain(bytes, &stages)?;
    write_file_atomic_no_symlink(&args.out, &report.bytes)?;
    let payload = UnpackChainOutput {
        input: args.input.display().to_string(),
        output: args.out.display().to_string(),
        input_bytes: bytes.len(),
        output_bytes: report.bytes.len(),
        transforms: args.transforms.clone(),
        stages_applied: report.stages_applied,
        emulate_steps: report.emulate_steps,
        blake3: blake3::hash(&report.bytes).to_hex().to_string(),
    };
    if args.json {
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(
            out,
            "unpacked {} -> {} ({} -> {} bytes, stages={} [{}])",
            payload.input,
            payload.output,
            payload.input_bytes,
            payload.output_bytes,
            payload.stages_applied,
            payload.transforms.join(" -> ")
        )?;
    }
    out.flush()?;
    Ok(())
}
