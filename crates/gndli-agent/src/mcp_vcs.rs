// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended strongly-typed MCP `project.vcs_*` handlers exposing `jj-lib` VCS operations
//! (including `vcs_undo`) cleanly over MCP without expanding the 16-tool `v2` catalog count.

#![forbid(unsafe_code)]

use serde::Serialize;

use crate::error::AgentError;
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
use crate::mcp_v2_args::ProjectAction;
use crate::mcp_v2_args::ProjectArgs;
use crate::sandbox::SandboxMode;
use crate::session::AgentWorkspace;

/// Default commit count returned by `project.vcs_log`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
const DEFAULT_VCS_LOG_LIMIT: usize = 20;

/// Maximum commit count returned by `project.vcs_log`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
const MAX_VCS_LOG_LIMIT: usize = 500;

/// Typed response for `project.vcs_log`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, Serialize)]
pub(crate) struct VcsLogResponse {
    pub count: usize,
    pub commits: Vec<crate::vcs::VcsCommitInfo>,
}

/// Typed response for `project.vcs_bookmarks`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, Serialize)]
pub(crate) struct VcsBookmarksResponse {
    pub count: usize,
    pub bookmarks: Vec<crate::vcs::BookmarkInfo>,
}

/// Typed response for `project.vcs_undo`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, Serialize)]
pub(crate) struct VcsUndoResponse {
    pub undone: bool,
    pub op_id: String,
}

/// Polymorphic strongly-typed response for `project.vcs_*` extra actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum VcsExtraResponse {
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Log(VcsLogResponse),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Bookmarks(VcsBookmarksResponse),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Commit(crate::vcs::VcsCommitInfo),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Recovery(crate::vcs::RecoveryReport),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Merge(crate::vcs::MergeResult),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Diff(Box<crate::vcs::RevisionDiff>),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Undo(VcsUndoResponse),
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
fn parse_identity(args: &ProjectArgs) -> crate::vcs::VcsIdentity {
    let mut identity = crate::vcs::VcsIdentity::default();
    if let Some(author) = args.author.as_deref().filter(|s| !s.trim().is_empty()) {
        identity.name = author.to_string();
    }
    if let Some(email) = args.email.as_deref().filter(|s| !s.trim().is_empty()) {
        identity.email = email.to_string();
    }
    identity
}

#[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
fn vcs_unsupported() -> AgentError {
    AgentError::Unsupported(
        "VCS actions require building `gndli-agent` with `--features vcs-jj` (non-wasm32)"
            .to_string(),
    )
}

/// Dispatch `vcs_log`, `vcs_commit`, `vcs_diff`, `vcs_recover`, `vcs_merge`, `vcs_rebase`,
/// `vcs_bookmarks`, and `vcs_undo` under the MCP v2 `project` tool.
pub(crate) fn handle_project_vcs_extra(
    workspace: &AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<VcsExtraResponse, AgentError> {
    #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
    {
        let _unused = (workspace, args, sandbox);
        Err(vcs_unsupported())
    }
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    {
        let dir = crate::mcp_dossier::resolve_project_dir(
            workspace,
            args.project_dir.as_deref(),
            sandbox,
        )?;
        match args.action {
            ProjectAction::VcsLog => {
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_VCS_LOG_LIMIT)
                    .clamp(1, MAX_VCS_LOG_LIMIT);
                let repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let commits = repo.log(limit)?;
                Ok(VcsExtraResponse::Log(VcsLogResponse {
                    count: commits.len(),
                    commits,
                }))
            }
            ProjectAction::VcsBookmarks => {
                let repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let bookmarks = repo.list_bookmarks();
                Ok(VcsExtraResponse::Bookmarks(VcsBookmarksResponse {
                    count: bookmarks.len(),
                    bookmarks,
                }))
            }
            ProjectAction::VcsCommit => {
                sandbox.check_host_write("vcs.commit")?;
                let message = args
                    .message
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("agent checkpoint");
                let mut repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let sess = workspace.active_session();
                let info = if let Ok(view) = sess.view() {
                    let tid_raw = args
                        .target_id
                        .as_deref()
                        .or(args.target.as_deref())
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| workspace.active_id());
                    let tid = gndli_core::TargetId::new(tid_raw)?;
                    repo.commit_view(&tid, &view, None, message)?
                } else {
                    repo.snapshot_commit(message)?
                };
                Ok(VcsExtraResponse::Commit(info))
            }
            ProjectAction::VcsRecover => {
                sandbox.check_host_write("vcs.recover")?;
                let mut repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let rep = repo.recover_from_wal()?;
                Ok(VcsExtraResponse::Recovery(rep))
            }
            ProjectAction::VcsMerge => {
                sandbox.check_host_write("vcs.merge")?;
                let rev_a = args
                    .rev_a
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("@");
                let rev_b = args
                    .rev_b
                    .as_deref()
                    .or(args.rev.as_deref())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        AgentError::InvalidArgument(
                            "project.vcs_merge requires `rev_b` (or `rev`)".to_string(),
                        )
                    })?;
                let message = args
                    .message
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("merge {rev_a} + {rev_b}"));
                let mut repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let res = repo.merge_revs(rev_a, rev_b, &message)?;
                Ok(VcsExtraResponse::Merge(res))
            }
            ProjectAction::VcsRebase => {
                sandbox.check_host_write("vcs.rebase")?;
                let source = args
                    .source
                    .as_deref()
                    .or(args.rev.as_deref())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("@");
                let dest = args
                    .dest
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        AgentError::InvalidArgument(
                            "project.vcs_rebase requires `dest`".to_string(),
                        )
                    })?;
                let mut repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let info = repo.rebase(source, dest)?;
                Ok(VcsExtraResponse::Commit(info))
            }
            ProjectAction::VcsDiff => {
                let rev_a = args
                    .rev_a
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        AgentError::InvalidArgument("project.vcs_diff requires `rev_a`".to_string())
                    })?;
                let rev_b = args
                    .rev_b
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("@");
                let include_ir = args.include_ir.unwrap_or(false);
                let include_decomp = args.include_decomp.unwrap_or(false);
                let include_rs = args.include_rs.unwrap_or(false);
                let opts = crate::vcs::RevisionDiffOptions {
                    include_ir,
                    include_c: include_decomp,
                    include_rs,
                };
                let policy = crate::sandbox::strict_meet_policy(
                    workspace.analysis_policy(),
                    workspace.active_session().analysis_policy()?,
                );
                let sleigh_dir = args
                    .sleigh_dir
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(std::path::Path::new);
                if sandbox.is_secure()
                    && (include_ir || include_decomp || include_rs)
                    && let Some(ref sd) = crate::vcs::diff::resolve_sleigh_dir(sleigh_dir)
                    && std::fs::symlink_metadata(sd).is_ok()
                {
                    sandbox.check_regular_dir(sd)?;
                }
                let repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let diff =
                    repo.diff_revs_with_sandbox(rev_a, rev_b, policy, opts, sleigh_dir, sandbox)?;
                Ok(VcsExtraResponse::Diff(Box::new(diff)))
            }
            ProjectAction::VcsUndo => {
                sandbox.check_host_write("vcs.undo")?;
                let mut repo = crate::vcs::JjProjectRepo::open(dir, parse_identity(args))?;
                let op_id = repo.undo()?;
                Ok(VcsExtraResponse::Undo(VcsUndoResponse {
                    undone: true,
                    op_id,
                }))
            }
            other => Err(AgentError::InvalidArgument(format!(
                "unknown project VCS action `{other:?}`"
            ))),
        }
    }
}
