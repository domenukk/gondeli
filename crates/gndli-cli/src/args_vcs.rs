//! Argument types and parsers for `gndli project vcs`, `gndli project index`, and
//! `gndli project check`.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{AnalysisPolicy, DecompilePolicy, SandboxMode};

use crate::args::{
    CliCommand, ProjectAction, parse_hex_u64, parse_usize, reject_extra, resolve_sleigh_dir_for,
    split_flag, take_positional, take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;

/// Shared identity & policy envelope for `gndli project vcs` subcommands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectVcsArgs {
    /// Project root directory (defaults to `.`).
    pub project: PathBuf,
    /// Optional author/committer display name.
    pub name: Option<String>,
    /// Optional author/committer email.
    pub email: Option<String>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`).
    pub decompile: DecompilePolicy,
    /// Selected VCS subcommand.
    pub cmd: VcsSubcmd,
}

impl ProjectVcsArgs {
    /// Build an [`AnalysisPolicy`] matching `self.decompile`.
    #[must_use]
    pub const fn analysis_policy(&self) -> AnalysisPolicy {
        match self.decompile {
            DecompilePolicy::Allowed => AnalysisPolicy::new(),
            DecompilePolicy::Forbidden => AnalysisPolicy::no_decompile(),
        }
    }
}

/// Action selector for `gndli project vcs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VcsSubcmd {
    /// Initialize a new non-colocated `.gndli/jj/` project.
    Init {
        /// Human-readable SoC project name.
        project_name: String,
    },
    /// Show current repository status, dirty shard count, and unresolved conflicts.
    Status,
    /// Commit tracked shards (or import `--binary` under `--target` via `WAL -> TOML -> jj`).
    Commit {
        /// Commit message.
        message: String,
        /// Optional binary image to import before committing.
        binary: Option<PathBuf>,
        /// Target identifier when importing `--binary` (defaults to `"main"`).
        target: Option<String>,
    },
    /// Show recent commit history.
    Log {
        /// Maximum commits to display.
        limit: usize,
    },
    /// Create and check out a new speculative child change based on `base`.
    New {
        /// Base revision (defaults to `@`).
        base: Option<String>,
        /// Change description.
        message: String,
    },
    /// Check out an existing revision.
    Checkout {
        /// Target revision specifier.
        rev: String,
    },
    /// List, create/move, or delete bookmarks.
    Branch(BranchSubcmd),
    /// Rebase `rev` onto `onto`.
    Rebase {
        /// Revision to move.
        rev: String,
        /// Destination parent revision.
        onto: String,
    },
    /// Squash `from` into `into`.
    Squash {
        /// Source revision to squash.
        from: String,
        /// Destination revision.
        into: String,
        /// Optional replacement commit description.
        message: Option<String>,
    },
    /// Abandon `rev`.
    Abandon {
        /// Revision to abandon.
        rev: String,
    },
    /// Semantic 3-way merge of `rev_a` and `rev_b`.
    Merge {
        /// Left/ours revision.
        rev_a: String,
        /// Right/theirs revision.
        rev_b: String,
        /// Optional merge commit description.
        message: Option<String>,
    },
    /// Resolve a recorded semantic conflict by ID.
    Resolve {
        /// Conflict identifier from `.gndli/conflicts.toml`.
        conflict_id: String,
        /// Resolution choice (`ours`, `theirs`, `base`, or `custom`).
        choose: String,
        /// Explicit custom TOML value snippet when resolving with `--custom`.
        custom: Option<String>,
    },
    /// List unresolved semantic conflicts recorded in `.gndli/conflicts.toml`.
    Conflicts,
    /// Replay unapplied target WAL entries into the project repository (`recover_from_wal`).
    Recover,
    /// Standalone 3-way semantic TOML shard merge driver (`base ours theirs [--out PATH]`).
    MergeDriver {
        /// Common ancestor TOML file.
        base: PathBuf,
        /// Ours (left) TOML file (also default output when `--out` is omitted).
        ours: PathBuf,
        /// Theirs (right) TOML file.
        theirs: PathBuf,
        /// Optional explicit output file path.
        out: Option<PathBuf>,
    },
    /// 4-layer revision diff (`--ir` allowed under `--no-decompile`; `--c`/`--rs` blocked).
    DiffRev {
        /// Source revision.
        rev_a: String,
        /// Destination revision.
        rev_b: String,
        /// Include Layer 3 Mid-IR diff.
        include_ir: bool,
        /// Include Layer 4 C11 diff.
        include_c: bool,
        /// Include Layer 4 Rust diff.
        include_rs: bool,
        /// Optional SLEIGH processor directory.
        sleigh_dir: Option<PathBuf>,
    },
    /// Undo the most recent `jj` operation via the op-log.
    Undo,
    /// Register a Git remote.
    RemoteAdd {
        /// Remote name (e.g., `origin`).
        name: String,
        /// Remote URL or local bare repository path.
        url: String,
    },
    /// Push a local bookmark to a Git remote (forbidden under `--secure`).
    Push {
        /// Remote name (defaults to `origin`).
        remote: String,
        /// Bookmark name (defaults to `main`).
        bookmark: String,
    },
    /// Fetch all bookmarks from a Git remote (forbidden under `--secure`).
    Fetch {
        /// Remote name (defaults to `origin`).
        remote: String,
    },
}

/// Bookmark sub-action for `gndli project vcs branch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BranchSubcmd {
    /// List local and remote-tracking bookmarks.
    List,
    /// Create or move bookmark `name` to `rev` (default `@`).
    Set {
        /// Bookmark name.
        name: String,
        /// Optional target revision.
        rev: Option<String>,
    },
    /// Delete local bookmark `name`.
    Delete {
        /// Bookmark name.
        name: String,
    },
}

/// Options for `gndli project index`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectIndexArgs {
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`).
    pub decompile: DecompilePolicy,
    /// Build or query sub-action.
    pub cmd: IndexSubcmd,
}

/// Action selector for `gndli project index`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexSubcmd {
    /// Stream a `GNDX0004` semantic index from a project directory (with legacy `REIX0003` read support).
    Build {
        /// Project root directory.
        project: PathBuf,
        /// Output `.reix` file path.
        out: PathBuf,
    },
    /// Query a `.reix` file after verifying its BLAKE3 footer.
    Query {
        /// Path to the `.reix` file.
        index: PathBuf,
        /// Query selector.
        query: IndexQueryKind,
        /// Maximum symbol rows returned.
        limit: usize,
    },
}

/// Query selector for `gndli project index query`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexQueryKind {
    /// Look up function(s) by entry virtual address.
    CodeAddr(u64),
    /// Look up function(s) by exact name.
    CodeName(String),
    /// Look up symbols by name prefix.
    Symbols(String),
    /// Look up cross-references targeting `addr`.
    XrefsTo(u64),
    /// Look up cross-references originating at `addr`.
    XrefsFrom(u64),
}

/// Options for `gndli project check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectCheckArgs {
    /// Project root directory (defaults to `.`).
    pub project: PathBuf,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

struct VcsCommon {
    project: Option<PathBuf>,
    name: Option<String>,
    email: Option<String>,
    json: bool,
    policy: GlobalPolicy,
}

impl VcsCommon {
    fn try_parse(
        &mut self,
        flag: &str,
        inline: Option<&str>,
        iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<bool, CliError> {
        match flag {
            "--project" | "-C" => {
                self.project = Some(PathBuf::from(take_val(flag, inline, iter)?));
                Ok(true)
            }
            "--name" => {
                self.name = Some(take_val(flag, inline, iter)?);
                Ok(true)
            }
            "--email" => {
                self.email = Some(take_val(flag, inline, iter)?);
                Ok(true)
            }
            "--json" => {
                self.json = true;
                Ok(true)
            }
            _ => self.policy.try_parse_flag(flag, inline),
        }
    }

    fn finish(self, default_dir: Option<PathBuf>, cmd: VcsSubcmd) -> CliCommand {
        CliCommand::Project(ProjectAction::Vcs(ProjectVcsArgs {
            project: self
                .project
                .or(default_dir)
                .unwrap_or_else(|| PathBuf::from(".")),
            name: self.name,
            email: self.email,
            json: self.json,
            sandbox: self.policy.sandbox,
            decompile: self.policy.decompile,
            cmd,
        }))
    }
}

pub(crate) fn parse_project_vcs(
    rest: &[String],
    json: bool,
    policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((sub, tail)) = rest.split_first() else {
        return Err(CliError::usage(
            "project vcs requires a subcommand: init, status, commit, log, new, checkout, branch, rebase, squash, abandon, merge, conflicts, resolve, recover, merge-driver, diff-rev, undo, remote-add, push, fetch",
        ));
    };
    let mut c = VcsCommon {
        project: None,
        name: None,
        email: None,
        json,
        policy,
    };
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    match sub.as_str() {
        "init" => {
            let mut project_name = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if f == "--project-name" {
                        project_name = Some(take_val(f, inl, &mut iter)?);
                    } else if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs init"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let dir = pos.first().map(PathBuf::from);
            if pos.len() > 1 {
                return Err(CliError::usage(
                    "unexpected extra argument for project vcs init",
                ));
            }
            let pname = project_name.unwrap_or_else(|| {
                dir.as_deref()
                    .or(c.project.as_deref())
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("gondeli")
                    .to_owned()
            });
            Ok(c.finish(
                dir,
                VcsSubcmd::Init {
                    project_name: pname,
                },
            ))
        }
        "status" | "undo" | "conflicts" | "recover" => {
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs {sub}"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            if pos.len() > 1 {
                return Err(CliError::usage(format!(
                    "unexpected extra argument for project vcs {sub}"
                )));
            }
            let cmd = match sub.as_str() {
                "status" => VcsSubcmd::Status,
                "conflicts" => VcsSubcmd::Conflicts,
                "recover" => VcsSubcmd::Recover,
                _ => VcsSubcmd::Undo,
            };
            Ok(c.finish(pos.first().map(PathBuf::from), cmd))
        }
        "commit" => {
            let mut message = None;
            let mut binary = None;
            let mut target = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "-m" | "--message" => message = Some(take_val(f, inl, &mut iter)?),
                        "--binary" => binary = Some(PathBuf::from(take_val(f, inl, &mut iter)?)),
                        "--target" => target = Some(take_val(f, inl, &mut iter)?),
                        _ if c.try_parse(f, inl, &mut iter)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project vcs commit"
                            )));
                        }
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            if pos.len() > 1 {
                return Err(CliError::usage(
                    "unexpected extra argument for project vcs commit",
                ));
            }
            let msg = message
                .ok_or_else(|| CliError::usage("project vcs commit requires -m/--message"))?;
            Ok(c.finish(
                pos.first().map(PathBuf::from),
                VcsSubcmd::Commit {
                    message: msg,
                    binary,
                    target,
                },
            ))
        }
        "log" => {
            let mut limit = 20usize;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if f == "--limit" || f == "-n" {
                        limit = parse_usize(&take_val(f, inl, &mut iter)?, f)?.max(1);
                    } else if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs log"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            if pos.len() > 1 {
                return Err(CliError::usage(
                    "unexpected extra argument for project vcs log",
                ));
            }
            Ok(c.finish(pos.first().map(PathBuf::from), VcsSubcmd::Log { limit }))
        }
        "new" => {
            let mut base = None;
            let mut message = String::new();
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "--base" => base = Some(take_val(f, inl, &mut iter)?),
                        "-m" | "--message" => message = take_val(f, inl, &mut iter)?,
                        _ if c.try_parse(f, inl, &mut iter)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project vcs new"
                            )));
                        }
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            if pos.len() > 1 {
                return Err(CliError::usage(
                    "unexpected extra argument for project vcs new",
                ));
            }
            Ok(c.finish(
                pos.first().map(PathBuf::from),
                VcsSubcmd::New { base, message },
            ))
        }
        "checkout" | "abandon" => {
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs {sub}"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let (dir, rev) = match pos.as_slice() {
                [r] => (None, r.clone()),
                [d, r] => (Some(PathBuf::from(d)), r.clone()),
                _ => {
                    return Err(CliError::usage(format!(
                        "project vcs {sub} expects [DIR] <rev>"
                    )));
                }
            };
            let cmd = if sub == "checkout" {
                VcsSubcmd::Checkout { rev }
            } else {
                VcsSubcmd::Abandon { rev }
            };
            Ok(c.finish(dir, cmd))
        }
        "branch" => parse_vcs_branch(tail, c),
        "rebase" => {
            let mut rev = None;
            let mut onto = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "--rev" => rev = Some(take_val(f, inl, &mut iter)?),
                        "--onto" => onto = Some(take_val(f, inl, &mut iter)?),
                        _ if c.try_parse(f, inl, &mut iter)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project vcs rebase"
                            )));
                        }
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let rev = rev.ok_or_else(|| CliError::usage("project vcs rebase requires --rev"))?;
            let onto = onto.ok_or_else(|| CliError::usage("project vcs rebase requires --onto"))?;
            Ok(c.finish(
                pos.first().map(PathBuf::from),
                VcsSubcmd::Rebase { rev, onto },
            ))
        }
        "squash" => {
            let mut from = None;
            let mut into = None;
            let mut message = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "--from" => from = Some(take_val(f, inl, &mut iter)?),
                        "--into" => into = Some(take_val(f, inl, &mut iter)?),
                        "-m" | "--message" => message = Some(take_val(f, inl, &mut iter)?),
                        _ if c.try_parse(f, inl, &mut iter)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project vcs squash"
                            )));
                        }
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let from = from.ok_or_else(|| CliError::usage("project vcs squash requires --from"))?;
            let into = into.ok_or_else(|| CliError::usage("project vcs squash requires --into"))?;
            Ok(c.finish(
                pos.first().map(PathBuf::from),
                VcsSubcmd::Squash {
                    from,
                    into,
                    message,
                },
            ))
        }
        "merge" => {
            let mut message = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if f == "-m" || f == "--message" {
                        message = Some(take_val(f, inl, &mut iter)?);
                    } else if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs merge"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let (dir, rev_a, rev_b) = match pos.as_slice() {
                [a, b] => (None, a.clone(), b.clone()),
                [d, a, b] => (Some(PathBuf::from(d)), a.clone(), b.clone()),
                _ => {
                    return Err(CliError::usage(
                        "project vcs merge expects [DIR] <rev_a> <rev_b>",
                    ));
                }
            };
            Ok(c.finish(
                dir,
                VcsSubcmd::Merge {
                    rev_a,
                    rev_b,
                    message,
                },
            ))
        }
        "resolve" => {
            let mut conflict_id = None;
            let mut choose = None;
            let mut custom = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "--conflict" => conflict_id = Some(take_val(f, inl, &mut iter)?),
                        "--choose" => choose = Some(take_val(f, inl, &mut iter)?),
                        "--custom" => custom = Some(take_val(f, inl, &mut iter)?),
                        _ if c.try_parse(f, inl, &mut iter)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project vcs resolve"
                            )));
                        }
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let conflict_id = conflict_id
                .ok_or_else(|| CliError::usage("project vcs resolve requires --conflict ID"))?;
            let choose = match (choose, custom.as_ref()) {
                (Some(ch), Some(_)) if !ch.trim().eq_ignore_ascii_case("custom") => {
                    return Err(CliError::usage(
                        "--custom cannot be combined with a non-custom --choose value",
                    ));
                }
                (Some(ch), _) => ch,
                (None, Some(_)) => "custom".to_string(),
                (None, None) => {
                    return Err(CliError::usage(
                        "project vcs resolve requires --choose ours|theirs|base or --custom TOML",
                    ));
                }
            };
            if choose.trim().eq_ignore_ascii_case("custom") && custom.is_none() {
                return Err(CliError::usage("--choose custom requires --custom TOML"));
            }
            Ok(c.finish(
                pos.first().map(PathBuf::from),
                VcsSubcmd::Resolve {
                    conflict_id,
                    choose,
                    custom,
                },
            ))
        }
        "merge-driver" => {
            let mut out = None;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if f == "-o" || f == "--out" {
                        out = Some(PathBuf::from(take_val(f, inl, &mut iter)?));
                    } else if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs merge-driver"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let mut it = pos.into_iter();
            let base = PathBuf::from(take_positional(&mut it, "base")?);
            let ours = PathBuf::from(take_positional(&mut it, "ours")?);
            let theirs = PathBuf::from(take_positional(&mut it, "theirs")?);
            reject_extra(&mut it)?;
            Ok(c.finish(
                None,
                VcsSubcmd::MergeDriver {
                    base,
                    ours,
                    theirs,
                    out,
                },
            ))
        }
        "diff-rev" => parse_vcs_diff_rev(tail, c),
        "remote-add" => {
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    if !c.try_parse(f, inl, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{f}` for project vcs remote-add"
                        )));
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            let (dir, name, url) = match pos.as_slice() {
                [n, u] => (None, n.clone(), u.clone()),
                [d, n, u] => (Some(PathBuf::from(d)), n.clone(), u.clone()),
                _ => {
                    return Err(CliError::usage(
                        "project vcs remote-add expects [DIR] <name> <url>",
                    ));
                }
            };
            Ok(c.finish(dir, VcsSubcmd::RemoteAdd { name, url }))
        }
        "push" | "fetch" => parse_vcs_sync(sub, tail, c),
        other => Err(CliError::usage(format!(
            "unknown project vcs subcommand `{other}`"
        ))),
    }
}

fn parse_vcs_branch(tail: &[String], mut c: VcsCommon) -> Result<CliCommand, CliError> {
    let mut rev = None;
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (f, inl) = split_flag(arg);
            if f == "--rev" {
                rev = Some(take_val(f, inl, &mut iter)?);
            } else if !c.try_parse(f, inl, &mut iter)? {
                return Err(CliError::usage(format!(
                    "unknown option `{f}` for project vcs branch"
                )));
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    let (dir, sub) = match refs.as_slice() {
        [] | ["list"] => (None, BranchSubcmd::List),
        [d, "list"] => (Some(PathBuf::from(*d)), BranchSubcmd::List),
        ["set", name] => (
            None,
            BranchSubcmd::Set {
                name: (*name).to_owned(),
                rev,
            },
        ),
        [d, "set", name] => (
            Some(PathBuf::from(*d)),
            BranchSubcmd::Set {
                name: (*name).to_owned(),
                rev,
            },
        ),
        ["delete", name] => (
            None,
            BranchSubcmd::Delete {
                name: (*name).to_owned(),
            },
        ),
        [d, "delete", name] => (
            Some(PathBuf::from(*d)),
            BranchSubcmd::Delete {
                name: (*name).to_owned(),
            },
        ),
        _ => {
            return Err(CliError::usage(
                "project vcs branch expects [DIR] [list | set <name> [--rev REV] | delete <name>]",
            ));
        }
    };
    Ok(c.finish(dir, VcsSubcmd::Branch(sub)))
}

fn parse_vcs_diff_rev(tail: &[String], mut c: VcsCommon) -> Result<CliCommand, CliError> {
    let mut include_ir = false;
    let mut include_c = false;
    let mut include_rs = false;
    let mut sleigh_dir = None;
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (f, inl) = split_flag(arg);
            match f {
                "--ir" => include_ir = parse_strict_bool(f, inl).map_err(CliError::usage)?,
                "--c" => include_c = parse_strict_bool(f, inl).map_err(CliError::usage)?,
                "--rs" => include_rs = parse_strict_bool(f, inl).map_err(CliError::usage)?,
                "--sleigh-dir" => sleigh_dir = Some(PathBuf::from(take_val(f, inl, &mut iter)?)),
                _ if c.try_parse(f, inl, &mut iter)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{f}` for project vcs diff-rev"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let (dir, rev_a, rev_b) = match pos.as_slice() {
        [a, b] => (None, a.clone(), b.clone()),
        [d, a, b] => (Some(PathBuf::from(d)), a.clone(), b.clone()),
        _ => {
            return Err(CliError::usage(
                "project vcs diff-rev expects [DIR] <rev_a> <rev_b>",
            ));
        }
    };
    let sandbox = c.policy.sandbox;
    Ok(c.finish(
        dir,
        VcsSubcmd::DiffRev {
            rev_a,
            rev_b,
            include_ir,
            include_c,
            include_rs,
            sleigh_dir: resolve_sleigh_dir_for(sleigh_dir.as_deref(), sandbox),
        },
    ))
}

fn parse_vcs_sync(sub: &str, tail: &[String], mut c: VcsCommon) -> Result<CliCommand, CliError> {
    let mut remote = "origin".to_owned();
    let mut bookmark = "main".to_owned();
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (f, inl) = split_flag(arg);
            match f {
                "--remote" => remote = take_val(f, inl, &mut iter)?,
                "--bookmark" if sub == "push" => bookmark = take_val(f, inl, &mut iter)?,
                _ if c.try_parse(f, inl, &mut iter)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{f}` for project vcs {sub}"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    if pos.len() > 1 {
        return Err(CliError::usage(format!(
            "unexpected extra argument for project vcs {sub}"
        )));
    }
    let cmd = if sub == "push" {
        VcsSubcmd::Push { remote, bookmark }
    } else {
        VcsSubcmd::Fetch { remote }
    };
    Ok(c.finish(pos.first().map(PathBuf::from), cmd))
}

pub(crate) fn parse_project_index(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((sub, tail)) = rest.split_first() else {
        return Err(CliError::usage("project index requires `build` or `query`"));
    };
    let mut iter = tail.iter();
    match sub.as_str() {
        "build" => {
            let mut project = None;
            let mut out = None;
            let mut pos = Vec::new();
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "--project" | "-C" => {
                            project = Some(PathBuf::from(take_val(f, inl, &mut iter)?))
                        }
                        "-o" | "--out" => out = Some(PathBuf::from(take_val(f, inl, &mut iter)?)),
                        "--json" => json = true,
                        _ if policy.try_parse_flag(f, inl)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project index build"
                            )));
                        }
                    }
                } else {
                    pos.push(arg.clone());
                }
            }
            if pos.len() > 1 {
                return Err(CliError::usage(
                    "unexpected extra argument for project index build",
                ));
            }
            let out =
                out.ok_or_else(|| CliError::usage("project index build requires -o/--out FILE"))?;
            let project = project
                .or_else(|| pos.first().map(PathBuf::from))
                .unwrap_or_else(|| PathBuf::from("."));
            Ok(CliCommand::Project(ProjectAction::Index(
                ProjectIndexArgs {
                    json,
                    sandbox: policy.sandbox,
                    decompile: policy.decompile,
                    cmd: IndexSubcmd::Build { project, out },
                },
            )))
        }
        "query" => {
            let mut index = None;
            let mut query = None;
            let mut limit = 100usize;
            while let Some(arg) = iter.next() {
                if arg.starts_with('-') {
                    let (f, inl) = split_flag(arg);
                    match f {
                        "--index" => index = Some(PathBuf::from(take_val(f, inl, &mut iter)?)),
                        "--code-addr" => {
                            let a = parse_hex_u64(&take_val(f, inl, &mut iter)?, f)?;
                            query = Some(IndexQueryKind::CodeAddr(a));
                        }
                        "--code-name" => {
                            query = Some(IndexQueryKind::CodeName(take_val(f, inl, &mut iter)?))
                        }
                        "--symbols" => {
                            query = Some(IndexQueryKind::Symbols(take_val(f, inl, &mut iter)?))
                        }
                        "--xrefs-to" => {
                            let a = parse_hex_u64(&take_val(f, inl, &mut iter)?, f)?;
                            query = Some(IndexQueryKind::XrefsTo(a));
                        }
                        "--xrefs-from" => {
                            let a = parse_hex_u64(&take_val(f, inl, &mut iter)?, f)?;
                            query = Some(IndexQueryKind::XrefsFrom(a));
                        }
                        "--limit" => limit = parse_usize(&take_val(f, inl, &mut iter)?, f)?.max(1),
                        "--json" => json = true,
                        _ if policy.try_parse_flag(f, inl)? => {}
                        _ => {
                            return Err(CliError::usage(format!(
                                "unknown option `{f}` for project index query"
                            )));
                        }
                    }
                } else if index.is_none() {
                    index = Some(PathBuf::from(arg));
                } else {
                    return Err(CliError::usage(format!(
                        "unexpected argument `{arg}` for project index query"
                    )));
                }
            }
            let index = index
                .ok_or_else(|| CliError::usage("project index query requires --index FILE"))?;
            let query = query.ok_or_else(|| {
                CliError::usage(
                    "project index query requires one of --code-addr, --code-name, --symbols, --xrefs-to, --xrefs-from",
                )
            })?;
            Ok(CliCommand::Project(ProjectAction::Index(
                ProjectIndexArgs {
                    json,
                    sandbox: policy.sandbox,
                    decompile: policy.decompile,
                    cmd: IndexSubcmd::Query {
                        index,
                        query,
                        limit,
                    },
                },
            )))
        }
        other => Err(CliError::usage(format!(
            "unknown project index subcommand `{other}` (expected build or query)"
        ))),
    }
}

pub(crate) fn parse_project_check(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut project = None;
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (f, inl) = split_flag(arg);
            match f {
                "--project" | "-C" => project = Some(PathBuf::from(take_val(f, inl, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(f, inl)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{f}` for project check"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    if pos.len() > 1 {
        return Err(CliError::usage(
            "unexpected extra argument for project check",
        ));
    }
    let project = project
        .or_else(|| pos.first().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    Ok(CliCommand::Project(ProjectAction::Check(
        ProjectCheckArgs {
            project,
            json,
            sandbox: policy.sandbox,
        },
    )))
}
