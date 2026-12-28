// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument parsers for `gndli diff` (`--mode`, `--fid-db`) and `gndli unpack`
//! (`--out`, repeatable `--transform NAME[:ARG]`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::{MAX_TRANSFORM_CHAIN_STAGES, parse_transform_spec};
use gndli_loader::DiffMode;

use crate::args::{
    CliCommand, DiffArgs, UnpackArgs, reject_extra, split_flag, take_positional, take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;

pub(crate) fn parse_diff(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut mode = DiffMode::Fast;
    let mut fid_db = None;
    let mut pos = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--mode" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    mode = DiffMode::parse(&raw).ok_or_else(|| {
                        CliError::usage(format!(
                            "invalid diff --mode `{raw}` (expected fast or bsim)"
                        ))
                    })?;
                }
                "--fid-db" => fid_db = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" if inline.is_none() => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{arg}` for diff"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let bin_a = PathBuf::from(take_positional(&mut it, "bin_a")?);
    let bin_b = PathBuf::from(take_positional(&mut it, "bin_b")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::Diff(DiffArgs {
        bin_a,
        bin_b,
        mode,
        fid_db,
        json,
        sandbox: policy.sandbox,
    }))
}

/// Validate one `--transform` spec eagerly so malformed chains fail as usage errors.
fn take_transform_spec(raw: String, transforms: &[String]) -> Result<String, CliError> {
    if transforms.len() >= MAX_TRANSFORM_CHAIN_STAGES {
        return Err(CliError::usage(format!(
            "unpack accepts at most {MAX_TRANSFORM_CHAIN_STAGES} --transform stages"
        )));
    }
    parse_transform_spec(&raw)
        .map_err(|err| CliError::usage(format!("invalid --transform `{raw}`: {err}")))?;
    Ok(raw)
}

pub(crate) fn parse_unpack(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut out = None;
    let mut transforms: Vec<String> = Vec::new();
    let mut pos = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--out" | "-o" => out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--transform" | "-t" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let spec = take_transform_spec(raw, &transforms)?;
                    transforms.push(spec);
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for unpack"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let input = PathBuf::from(take_positional(&mut it, "input")?);
    reject_extra(&mut it)?;
    let out = out.ok_or_else(|| CliError::usage("unpack requires --out <output>"))?;
    Ok(CliCommand::Unpack(UnpackArgs {
        input,
        out,
        transforms,
        json,
        sandbox: policy.sandbox,
    }))
}
