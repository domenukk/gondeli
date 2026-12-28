// SPDX-License-Identifier: MIT OR Apache-2.0
//! Handlers for `gndli project workspace init|add-target|resolve` (`A4.6`) over
//! `SocWorkspace` (`init_jj`, `register_target`, `resolve_global`, `save_topology`).

#![forbid(unsafe_code)]

use std::io::Write;

use gndli_agent::{
    SocAddTargetRequest, SocTargetSummaryDto, soc_workspace_add_target, soc_workspace_init,
    soc_workspace_resolve,
};

use crate::args_ws::{ProjectWorkspaceArgs, WorkspaceSubcmd};
use crate::error::CliError;
use crate::fs_safe::{reject_symlink_ancestors, strip_trailing_seps};

/// Fallback SoC topology name when the project directory has no usable file name.
const DEFAULT_TOPOLOGY_NAME: &str = "gondeli";

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn describe_target(t: &SocTargetSummaryDto) -> String {
    format!(
        "{} ({:?}, {:?}/{:?}, base={})",
        t.id, t.role, t.arch, t.endian, t.base_addr
    )
}

/// Execute `gndli project workspace ...`.
pub(crate) fn cmd_project_workspace<W: Write>(
    args: &ProjectWorkspaceArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let project = strip_trailing_seps(&args.project);
    match &args.cmd {
        WorkspaceSubcmd::Init { name } => {
            args.sandbox.check_host_write("project workspace init")?;
            reject_symlink_ancestors(&project)?;
            let topo_name = name.clone().unwrap_or_else(|| {
                project
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(DEFAULT_TOPOLOGY_NAME)
                    .to_string()
            });
            let dto = soc_workspace_init(&project, &topo_name, args.sandbox)?;
            if args.json {
                return write_json(out, &dto);
            }
            writeln!(
                out,
                "initialized SoC workspace `{}` at {} ({} target(s))",
                dto.name, dto.project, dto.targets
            )?;
        }
        WorkspaceSubcmd::AddTarget {
            id,
            binary,
            label,
            role,
            base,
            entry,
        } => {
            args.sandbox
                .check_host_write("project workspace add-target")?;
            args.sandbox.check_regular_dir(&project)?;
            args.sandbox.check_regular_input(binary)?;
            let req = SocAddTargetRequest {
                project: &project,
                id,
                binary,
                label: label.as_deref(),
                role: *role,
                base_addr: *base,
                entry_point: *entry,
            };
            let dto = soc_workspace_add_target(&req, args.sandbox)?;
            if args.json {
                return write_json(out, &dto);
            }
            writeln!(
                out,
                "registered target {} [{} function(s)] -> {} target(s) in {}",
                describe_target(&dto.target),
                dto.functions,
                dto.targets,
                dto.project
            )?;
        }
        WorkspaceSubcmd::Resolve { addr } => {
            args.sandbox.check_regular_dir(&project)?;
            let dto = soc_workspace_resolve(&project, addr, args.sandbox)?;
            if args.json {
                return write_json(out, &dto);
            }
            writeln!(
                out,
                "{} -> {} offset={} from_base={}",
                dto.global_addr,
                describe_target(&dto.target),
                dto.offset,
                dto.offset_from_base.as_deref().unwrap_or("-")
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
