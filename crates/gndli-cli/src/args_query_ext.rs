//! Extension flag parsers for `gndli query --cpg-slice` and `gndli verify` dynamic rungs
//! (`F3`/`F4`) plus the external `qemu-user` recompilation oracle.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use gndli_agent::{CpgSliceDir, CpgSliceRequest};

use crate::args::{QueryMode, parse_u64, parse_usize, take_val};
use crate::error::CliError;

/// Raw `--cpg-slice` related flags collected while parsing `gndli query`.
#[derive(Clone, Debug, Default)]
pub(crate) struct QueryExtFlags {
    dir: Option<CpgSliceDir>,
    func: Option<String>,
    max_hops: Option<usize>,
    max_nodes: Option<usize>,
    max_edges: Option<usize>,
}

impl QueryExtFlags {
    /// Consume one `--cpg-slice` modifier flag; returns `false` when `flag` is not ours.
    pub(crate) fn try_parse(
        &mut self,
        flag: &str,
        inline: Option<&str>,
        iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<bool, CliError> {
        match flag {
            "--dir" | "--direction" => {
                let raw = take_val(flag, inline, iter)?;
                self.dir =
                    Some(CpgSliceDir::parse(&raw).map_err(|e| CliError::usage(e.to_string()))?);
            }
            "--func" => self.func = Some(take_val(flag, inline, iter)?),
            "--max-hops" => {
                self.max_hops = Some(parse_usize(&take_val(flag, inline, iter)?, flag)?)
            }
            "--max-nodes" => {
                self.max_nodes = Some(parse_usize(&take_val(flag, inline, iter)?, flag)?);
            }
            "--max-edges" => {
                self.max_edges = Some(parse_usize(&take_val(flag, inline, iter)?, flag)?);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Fold collected modifiers into a [`QueryMode::CpgSlice`] (rejecting them for other modes).
    pub(crate) fn apply(self, mode: &mut QueryMode) -> Result<(), CliError> {
        if let QueryMode::CpgSlice(req) = mode {
            if let Some(d) = self.dir {
                req.direction = d;
            }
            req.func = self.func;
            req.max_hops = self.max_hops;
            req.max_nodes = self.max_nodes;
            req.max_edges = self.max_edges;
            return Ok(());
        }
        let any = self.dir.is_some()
            || self.func.is_some()
            || self.max_hops.is_some()
            || self.max_nodes.is_some()
            || self.max_edges.is_some();
        if any {
            return Err(CliError::usage(
                "--dir/--func/--max-hops/--max-nodes/--max-edges require --cpg-slice",
            ));
        }
        Ok(())
    }
}

/// Build the initial [`QueryMode::CpgSlice`] for `--cpg-slice <addr>`.
pub(crate) fn cpg_slice_mode(addr: String) -> Result<QueryMode, CliError> {
    if addr.trim().is_empty() {
        return Err(CliError::usage("--cpg-slice requires a seed address"));
    }
    Ok(QueryMode::CpgSlice(CpgSliceRequest {
        addr,
        ..CpgSliceRequest::default()
    }))
}

/// Dynamic-rung and oracle options for `gndli verify`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyExtArgs {
    /// `F3` input vectors (`argN=V` / `REG=V` comma lists).
    pub f3_inputs: Vec<BTreeMap<String, u128>>,
    /// Per-run instruction budget for `F3`/`F4`.
    pub max_insns: Option<u64>,
    /// `F4` TTD checkpoint interval.
    pub f4_checkpoint: Option<u64>,
    /// Pre-recorded original `TtdParityRun` JSON for `F4`.
    pub f4_orig: Option<PathBuf>,
    /// Pre-recorded candidate `TtdParityRun` JSON for `F4`.
    pub f4_cand: Option<PathBuf>,
    /// Reference binary for the external `qemu-user` oracle (`--recomp` only).
    pub oracle_bin: Option<PathBuf>,
    /// Optional `qemu-<arch>` user-mode emulator path.
    pub qemu: Option<PathBuf>,
    /// Oracle cases (whitespace-separated argv per case).
    pub oracle_cases: Vec<Vec<String>>,
    /// Optional per-case oracle timeout.
    pub oracle_timeout_ms: Option<u64>,
}

impl VerifyExtArgs {
    /// Whether any external oracle option was supplied.
    #[must_use]
    pub fn wants_oracle(&self) -> bool {
        self.oracle_bin.is_some()
            || self.qemu.is_some()
            || !self.oracle_cases.is_empty()
            || self.oracle_timeout_ms.is_some()
    }

    /// Consume one dynamic-rung / oracle flag; returns `false` when `flag` is not ours.
    pub(crate) fn try_parse(
        &mut self,
        flag: &str,
        inline: Option<&str>,
        iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<bool, CliError> {
        match flag {
            "--f3-input" => {
                let raw = take_val(flag, inline, iter)?;
                self.f3_inputs.push(parse_f3_input(&raw)?);
            }
            "--max-insns" => {
                self.max_insns = Some(parse_u64(&take_val(flag, inline, iter)?, flag)?)
            }
            "--f4-checkpoint" => {
                self.f4_checkpoint = Some(parse_u64(&take_val(flag, inline, iter)?, flag)?);
            }
            "--f4-orig" => self.f4_orig = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--f4-cand" => self.f4_cand = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--oracle-bin" => self.oracle_bin = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--qemu" => self.qemu = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--oracle-case" => {
                let raw = take_val(flag, inline, iter)?;
                self.oracle_cases
                    .push(raw.split_whitespace().map(str::to_string).collect());
            }
            "--oracle-timeout-ms" => {
                self.oracle_timeout_ms = Some(parse_u64(&take_val(flag, inline, iter)?, flag)?);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Cross-flag validation after all flags are parsed.
    pub(crate) fn validate(&self, recomp: bool, secure: bool) -> Result<(), CliError> {
        if self.f4_orig.is_some() != self.f4_cand.is_some() {
            return Err(CliError::usage(
                "--f4-orig and --f4-cand must be given together",
            ));
        }
        if self.wants_oracle() {
            if secure {
                return Err(CliError::usage(
                    "sandbox violation: external qemu-user oracle (--oracle-bin) is forbidden in --secure mode",
                ));
            }
            if !recomp {
                return Err(CliError::usage(
                    "--oracle-bin/--qemu/--oracle-case require --recomp",
                ));
            }
            if self.oracle_bin.is_none() || self.oracle_cases.is_empty() {
                return Err(CliError::usage(
                    "external oracle requires --oracle-bin and at least one --oracle-case",
                ));
            }
        }
        Ok(())
    }
}

fn parse_u128_value(raw: &str) -> Result<u128, CliError> {
    let t = raw.trim();
    let parsed = match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(hex) => u128::from_str_radix(hex, 16),
        None => t.parse::<u128>(),
    };
    parsed.map_err(|_err| CliError::usage(format!("invalid integer `{raw}` in --f3-input")))
}

/// Parse `arg0=1,arg1=0x10,RDI=5` into a named argument map.
pub(crate) fn parse_f3_input(raw: &str) -> Result<BTreeMap<String, u128>, CliError> {
    let mut args = BTreeMap::new();
    for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, value) = part.split_once('=').ok_or_else(|| {
            CliError::usage(format!(
                "invalid --f3-input entry `{part}` (expected NAME=VALUE)"
            ))
        })?;
        let name = name.trim();
        if name.is_empty() {
            return Err(CliError::usage("empty argument name in --f3-input"));
        }
        let _prev = args.insert(name.to_string(), parse_u128_value(value)?);
    }
    if args.is_empty() {
        return Err(CliError::usage(
            "--f3-input must list at least one NAME=VALUE",
        ));
    }
    Ok(args)
}
