//! `gndli query --cpg-slice` and `gndli verify` (F0..F5 rungs, recompilation, and the
//! external `qemu-user` oracle) command handlers.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::Path;

use gndli_agent::{
    CpgSliceDto, CpgSliceRequest, DiffInput, DynRungOptions, F4ParityPair, ProjectSession,
    QemuOracleCase, RecompOracleRequest, TtdParityRun, encode_hex,
};

use crate::args::{QueryArgs, VerifyArgs};
use crate::args_query_ext::VerifyExtArgs;
use crate::commands::read_regular_file_bounded_checked;
use crate::commands_agent::load_into_session;
use crate::error::CliError;

/// Maximum accepted size of a serialized `TtdParityRun` JSON file.
const MAX_TTD_PARITY_JSON_BYTES: usize = 64 * 1024 * 1024;

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

/// Execute `gndli query <binary> --cpg-slice <addr> [--dir backward|forward|both] ...`.
pub(crate) fn cmd_query_cpg_slice<W: Write>(
    session: &ProjectSession,
    args: &QueryArgs,
    req: &CpgSliceRequest,
    out: &mut W,
) -> Result<(), CliError> {
    let slice: CpgSliceDto = session.extract_cpg_slice(req)?;
    if args.json {
        return write_json(out, &slice);
    }
    writeln!(
        out,
        "cpg_slice func={} ({}) seed={} dir={} nodes={} edges={} truncated={}",
        slice.func_name,
        slice.func_addr,
        slice.seed_addr,
        slice.direction,
        slice.nodes.len(),
        slice.edges.len(),
        slice.truncated
    )?;
    writeln!(out, "seeds: {}", slice.seeds.join(" "))?;
    for node in &slice.nodes {
        let block = node
            .block
            .map_or_else(|| "-".to_string(), |b| b.to_string());
        writeln!(
            out,
            "  node {:<12} addr={} block={block} hop={}",
            node.id, node.addr, node.hop
        )?;
    }
    for edge in &slice.edges {
        writeln!(out, "  edge {} -> {} [{}]", edge.src, edge.dst, edge.kind)?;
    }
    out.flush()?;
    Ok(())
}

fn read_parity_run(path: &Path, args: &VerifyArgs) -> Result<TtdParityRun, CliError> {
    let raw = read_regular_file_bounded_checked(path, MAX_TTD_PARITY_JSON_BYTES, args.sandbox)?;
    Ok(serde_json::from_slice(&raw)?)
}

fn dyn_options(args: &VerifyArgs) -> Result<DynRungOptions, CliError> {
    let ext: &VerifyExtArgs = &args.ext;
    let f4_parity = match (&ext.f4_orig, &ext.f4_cand) {
        (Some(o), Some(c)) => Some(F4ParityPair {
            orig: read_parity_run(o, args)?,
            cand: read_parity_run(c, args)?,
        }),
        _ => None,
    };
    Ok(DynRungOptions {
        f3_inputs: ext
            .f3_inputs
            .iter()
            .map(|a| DiffInput {
                args: a.clone(),
                stdin: Vec::new(),
            })
            .collect(),
        max_insns: ext.max_insns,
        f4_checkpoint_interval: ext.f4_checkpoint,
        f4_parity,
    })
}

fn oracle_request(ext: &VerifyExtArgs) -> Option<RecompOracleRequest> {
    let binary = ext.oracle_bin.clone()?;
    Some(RecompOracleRequest {
        binary,
        qemu: ext.qemu.clone(),
        cases: ext
            .oracle_cases
            .iter()
            .enumerate()
            .map(|(i, argv)| QemuOracleCase {
                name: format!("case{i}"),
                args: argv.clone(),
                stdin: Vec::new(),
            })
            .collect(),
        timeout_ms: ext.oracle_timeout_ms,
    })
}

/// Execute `gndli verify`.
pub(crate) fn cmd_verify<W: Write>(args: &VerifyArgs, out: &mut W) -> Result<(), CliError> {
    if args.ext.wants_oracle() && args.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: external qemu-user oracle (--oracle-bin) is forbidden in --secure mode",
        ));
    }
    if args.recomp {
        args.decompile_policy.check("verify_recomp")?;
        if args.sandbox.is_secure() {
            return Err(CliError::runtime(
                "sandbox violation: recompilation verification (--recomp) is forbidden in --secure mode",
            ));
        }
        let profile = gndli_agent::parse_build_profile(&args.profile)?;
        let (session, _report) = load_into_session(
            &args.binary,
            args.sleigh_dir.as_deref(),
            args.cache.as_deref(),
            args.sandbox,
        )?;
        session.set_decompile_policy(args.decompile_policy)?;
        let report = match oracle_request(&args.ext) {
            Some(req) => {
                session.verify_recomp_with_oracle_dto(profile, args.unverified_source, &req)?
            }
            None => session.verify_recomp_dto(profile, args.unverified_source, None, None)?,
        };
        if args.json {
            return write_json(out, &report);
        }
        writeln!(
            out,
            "recomp profile={} binary={}",
            args.profile,
            args.binary.display()
        )?;
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        out.flush()?;
        return Ok(());
    }
    if args.use_z3 {
        args.sandbox.check_z3()?;
    }
    let opts = dyn_options(args)?;
    let (session, _report) = load_into_session(
        &args.binary,
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let report = session.verify_rungs_with(
        &args.rungs,
        args.func.as_deref(),
        args.candidate.as_deref(),
        None,
        args.use_z3,
        &opts,
    )?;
    if args.json {
        write_json(out, &report)
    } else {
        writeln!(out, "subject:  {}", report.subject)?;
        writeln!(out, "revision: {}", report.revision.seq)?;
        writeln!(out, "digest:   {}", encode_hex(&report.digest))?;
        for outcome in &report.outcomes {
            writeln!(out, "  {}: {:?}", outcome.rung, outcome.status)?;
        }
        out.flush()?;
        Ok(())
    }
}
