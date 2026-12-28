// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument types and parser for `gndli project workspace init|add-target|resolve` (`A4.6`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::{SandboxMode, parse_soc_target_role};
use gndli_core::SocTargetRole;

use crate::args::{CliCommand, parse_hex_u64, reject_extra, split_flag, take_val};
use crate::args_sub::GlobalPolicy;
use crate::args_v2::ProjectAction;
use crate::error::CliError;

/// Default project directory when `--project` / `-C` is omitted.
const DEFAULT_WORKSPACE_DIR: &str = ".";

/// Sub-action for `gndli project workspace`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceSubcmd {
    /// Initialize a new `jj-lib`-backed multi-binary SoC workspace (rejected under `--secure`).
    Init {
        /// SoC topology name (defaults to the project directory name).
        name: Option<String>,
    },
    /// Load a binary and register it as a new SoC target (rejected under `--secure`).
    AddTarget {
        /// New target identifier.
        id: String,
        /// Target binary image.
        binary: PathBuf,
        /// Optional display label.
        label: Option<String>,
        /// Architectural role.
        role: SocTargetRole,
        /// Optional base load address override.
        base: Option<u64>,
        /// Optional entry point override.
        entry: Option<u64>,
    },
    /// Resolve a `TARGET:ADDR` global address against the persisted topology (read-only).
    Resolve {
        /// Global `TARGET:ADDR` address.
        addr: String,
    },
}

/// Parsed `gndli project workspace` invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectWorkspaceArgs {
    /// Project directory holding the `jj-lib` repository.
    pub project: PathBuf,
    /// Requested sub-action.
    pub cmd: WorkspaceSubcmd,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Raw flag values collected before sub-action validation.
#[derive(Default)]
struct WorkspaceFlags {
    project: Option<PathBuf>,
    name: Option<String>,
    id: Option<String>,
    binary: Option<PathBuf>,
    label: Option<String>,
    role: Option<SocTargetRole>,
    base: Option<u64>,
    entry: Option<u64>,
    addr: Option<String>,
}

fn reject_flag(sub: &str, is_set: bool, flag: &str) -> Result<(), CliError> {
    if is_set {
        return Err(CliError::usage(format!(
            "`{flag}` is not valid for `project workspace {sub}`"
        )));
    }
    Ok(())
}

/// Reject `add-target`-only metadata flags on `init` / `resolve`.
fn reject_target_meta(sub: &str, f: &WorkspaceFlags) -> Result<(), CliError> {
    reject_flag(sub, f.label.is_some(), "--label")?;
    reject_flag(sub, f.role.is_some(), "--role")?;
    reject_flag(sub, f.base.is_some(), "--base")?;
    reject_flag(sub, f.entry.is_some(), "--entry")
}

fn build_subcmd(sub: &str, f: WorkspaceFlags) -> Result<WorkspaceSubcmd, CliError> {
    match sub {
        "init" => {
            reject_flag(sub, f.id.is_some(), "--id")?;
            reject_flag(sub, f.binary.is_some(), "--binary")?;
            reject_flag(sub, f.addr.is_some(), "--addr")?;
            reject_target_meta(sub, &f)?;
            Ok(WorkspaceSubcmd::Init { name: f.name })
        }
        "add-target" => {
            reject_flag(sub, f.name.is_some(), "--name")?;
            reject_flag(sub, f.addr.is_some(), "--addr")?;
            let id = f
                .id
                .ok_or_else(|| CliError::usage("project workspace add-target requires --id ID"))?;
            let binary = f.binary.ok_or_else(|| {
                CliError::usage("project workspace add-target requires --binary PATH")
            })?;
            Ok(WorkspaceSubcmd::AddTarget {
                id,
                binary,
                label: f.label,
                role: f.role.unwrap_or_default(),
                base: f.base,
                entry: f.entry,
            })
        }
        "resolve" => {
            reject_flag(sub, f.name.is_some(), "--name")?;
            reject_flag(sub, f.id.is_some(), "--id")?;
            reject_flag(sub, f.binary.is_some(), "--binary")?;
            reject_target_meta(sub, &f)?;
            let addr = f.addr.ok_or_else(|| {
                CliError::usage("project workspace resolve requires --addr TARGET:ADDR")
            })?;
            Ok(WorkspaceSubcmd::Resolve { addr })
        }
        other => Err(CliError::usage(format!(
            "unknown project workspace subcommand `{other}` (expected init, add-target, or resolve)"
        ))),
    }
}

/// Parse `gndli project workspace <init|add-target|resolve> [FLAGS...]`.
pub(crate) fn parse_project_workspace(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((sub, tail)) = rest.split_first() else {
        return Err(CliError::usage(
            "project workspace requires a subcommand: `init`, `add-target`, or `resolve`",
        ));
    };
    let mut f = WorkspaceFlags::default();
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--project" | "-C" => {
                    f.project = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--name" => f.name = Some(take_val(flag, inline, &mut iter)?),
                "--id" => f.id = Some(take_val(flag, inline, &mut iter)?),
                "--binary" => f.binary = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--label" => f.label = Some(take_val(flag, inline, &mut iter)?),
                "--role" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    f.role = Some(
                        parse_soc_target_role(&raw)
                            .map_err(|err| CliError::usage(err.to_string()))?,
                    );
                }
                "--base" => {
                    f.base = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?)
                }
                "--entry" => {
                    f.entry = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--addr" => f.addr = Some(take_val(flag, inline, &mut iter)?),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project workspace {sub}"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    reject_extra(&mut it)?;
    let project = f
        .project
        .take()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_WORKSPACE_DIR));
    let cmd = build_subcmd(sub, f)?;
    Ok(CliCommand::Project(ProjectAction::Workspace(
        ProjectWorkspaceArgs {
            project,
            cmd,
            json,
            sandbox: policy.sandbox,
        },
    )))
}
