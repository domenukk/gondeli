//! Execution handlers for `gndli project vcs`, `gndli project index`, and `gndli project check`.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::Path;

use gndli_agent::{AnalysisPolicy, DecompilePolicy, SandboxMode};
#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::{IndexedSymbol, ReixFuncInput, ReixReader, ReixWriter, ReixXref};
use gndli_core::TargetId;
use gndli_loader::LoadOptions;
use serde::Serialize;

use crate::args_vcs::{
    BranchSubcmd, IndexQueryKind, IndexSubcmd, ProjectCheckArgs, ProjectIndexArgs, ProjectVcsArgs,
    VcsSubcmd,
};
use crate::dto::{
    VcsAbandonOutput, VcsBookmarkDeleteOutput, VcsBookmarkSetOutput, VcsFetchOutput,
    VcsMergeDriverOutput, VcsPushOutput, VcsRemoteAddOutput, VcsResolveOutput, VcsUndoOutput,
};
use crate::error::CliError;
#[cfg(not(target_arch = "wasm32"))]
use crate::fs_safe::open_regular_nofollow;
pub(crate) use crate::fs_safe::reject_symlink_if_exists;

#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::vcs::{
    ConflictChoice, JjProjectRepo, RevisionDiffOptions, VcsIdentity, merge_driver_files,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::{ProjectSession, SocWorkspace};

fn write_json<W: Write, T: Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn check_project_dir_readable(sandbox: SandboxMode, dir: &Path) -> Result<(), CliError> {
    reject_symlink_if_exists(dir)?;
    if dir.exists() {
        sandbox.check_regular_dir(dir)?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn make_identity(args: &ProjectVcsArgs) -> VcsIdentity {
    let def = VcsIdentity::default();
    VcsIdentity {
        name: args.name.clone().unwrap_or(def.name),
        email: args.email.clone().unwrap_or(def.email),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn open_repo(args: &ProjectVcsArgs) -> Result<JjProjectRepo, CliError> {
    check_project_dir_readable(args.sandbox, &args.project)?;
    Ok(JjProjectRepo::open(&args.project, make_identity(args))?)
}

/// Execute `gndli project vcs ...`.
pub(crate) fn cmd_project_vcs<W: Write>(
    args: &ProjectVcsArgs,
    out: &mut W,
) -> Result<(), CliError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (args, out);
        return Err(CliError::runtime(
            "project vcs requires a non-wasm32 host target",
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    match &args.cmd {
        VcsSubcmd::Init { project_name } => {
            args.sandbox.check_host_write("project vcs init")?;
            reject_symlink_if_exists(&args.project)?;
            let repo = JjProjectRepo::init(&args.project, project_name, make_identity(args))?;
            let st = repo.status()?;
            if args.json {
                write_json(out, &st)
            } else {
                writeln!(
                    out,
                    "initialized gondeli project `{project_name}` at {} (head {})",
                    st.root, st.head_commit
                )?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Status => {
            let repo = open_repo(args)?;
            let st = repo.status()?;
            if args.json {
                write_json(out, &st)
            } else {
                writeln!(
                    out,
                    "head={} change={} dirty={} conflicts={} targets={}",
                    st.head_commit,
                    st.head_change,
                    st.dirty_files,
                    st.unresolved_conflicts,
                    st.targets.join(",")
                )?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Commit {
            message,
            binary,
            target,
        } => {
            args.sandbox.check_host_write("project vcs commit")?;
            let mut repo = open_repo(args)?;
            let info = if let Some(bin_path) = binary {
                args.sandbox.check_regular_input(bin_path)?;
                let tid_str = target.as_deref().unwrap_or("main");
                let tid = TargetId::new(tid_str)?;
                let session = ProjectSession::new();
                session.set_sandbox_mode(args.sandbox)?;
                session.set_analysis_policy(args.analysis_policy())?;
                reject_symlink_if_exists(bin_path)?;
                let file = open_regular_nofollow(bin_path)?;
                if !file.metadata()?.is_file() {
                    return Err(CliError::runtime("binary path must be a regular file"));
                }
                let mut raw = Vec::new();
                let cap = gndli_agent::MAX_LOAD_BYTES as u64;
                std::io::Read::read_to_end(
                    &mut std::io::Read::take(file, cap.saturating_add(1)),
                    &mut raw,
                )?;
                if (raw.len() as u64) > cap {
                    return Err(CliError::runtime("binary exceeded MAX_LOAD_BYTES"));
                }
                let _loaded = session.load_binary_bytes(&raw, &LoadOptions::default(), true)?;
                let view = session.view()?;
                repo.commit_view(&tid, &view, Some(&raw), message)?
            } else {
                repo.snapshot_commit(message)?
            };
            if args.json {
                write_json(out, &info)
            } else {
                writeln!(
                    out,
                    "committed {} ({}) {}",
                    info.commit_id, info.change_id, info.description
                )?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Log { limit } => {
            let repo = open_repo(args)?;
            let entries = repo.log(*limit)?;
            if args.json {
                write_json(out, &entries)
            } else {
                for e in &entries {
                    let mark = if e.is_working_copy { "@" } else { "o" };
                    let bms = if e.bookmarks.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", e.bookmarks.join(", "))
                    };
                    let short: String = e.commit_id.chars().take(12).collect();
                    writeln!(out, "{mark} {short} {}{bms} {}", e.author, e.description)?;
                }
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::New { base, message } => {
            args.sandbox.check_host_write("project vcs new")?;
            let mut repo = open_repo(args)?;
            let info = repo.new_change(base.as_deref(), message)?;
            if args.json {
                write_json(out, &info)
            } else {
                writeln!(
                    out,
                    "created change {} ({})",
                    info.commit_id, info.change_id
                )?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Checkout { rev } => {
            args.sandbox.check_host_write("project vcs checkout")?;
            let mut repo = open_repo(args)?;
            let info = repo.checkout(rev)?;
            if args.json {
                write_json(out, &info)
            } else {
                writeln!(out, "checked out {} ({})", info.commit_id, info.change_id)?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Branch(sub) => match sub {
            BranchSubcmd::List => {
                let repo = open_repo(args)?;
                let bms = repo.list_bookmarks();
                if args.json {
                    write_json(out, &bms)
                } else {
                    for b in &bms {
                        let full = match &b.remote {
                            Some(r) => format!("{}@{r}", b.name),
                            None => b.name.clone(),
                        };
                        writeln!(out, "{full} -> {}", b.commit_id)?;
                    }
                    out.flush()?;
                    Ok(())
                }
            }
            BranchSubcmd::Set { name, rev } => {
                args.sandbox.check_host_write("project vcs branch set")?;
                let mut repo = open_repo(args)?;
                repo.set_bookmark(name, rev.as_deref())?;
                if args.json {
                    write_json(
                        out,
                        &VcsBookmarkSetOutput {
                            ok: true,
                            bookmark: name,
                            rev: rev.as_deref().unwrap_or("@"),
                        },
                    )
                } else {
                    writeln!(out, "set bookmark `{name}`")?;
                    out.flush()?;
                    Ok(())
                }
            }
            BranchSubcmd::Delete { name } => {
                args.sandbox.check_host_write("project vcs branch delete")?;
                let mut repo = open_repo(args)?;
                repo.delete_bookmark(name)?;
                if args.json {
                    write_json(
                        out,
                        &VcsBookmarkDeleteOutput {
                            ok: true,
                            deleted: name,
                        },
                    )
                } else {
                    writeln!(out, "deleted bookmark `{name}`")?;
                    out.flush()?;
                    Ok(())
                }
            }
        },
        VcsSubcmd::Rebase { rev, onto } => {
            args.sandbox.check_host_write("project vcs rebase")?;
            let mut repo = open_repo(args)?;
            let info = repo.rebase(rev, onto)?;
            if args.json {
                write_json(out, &info)
            } else {
                writeln!(out, "rebased -> {}", info.commit_id)?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Squash {
            from,
            into,
            message,
        } => {
            args.sandbox.check_host_write("project vcs squash")?;
            let mut repo = open_repo(args)?;
            let info = repo.squash(from, into, message.as_deref())?;
            if args.json {
                write_json(out, &info)
            } else {
                writeln!(out, "squashed -> {}", info.commit_id)?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Abandon { rev } => {
            args.sandbox.check_host_write("project vcs abandon")?;
            let mut repo = open_repo(args)?;
            repo.abandon(rev)?;
            if args.json {
                write_json(
                    out,
                    &VcsAbandonOutput {
                        ok: true,
                        abandoned: rev,
                    },
                )
            } else {
                writeln!(out, "abandoned `{rev}`")?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Merge {
            rev_a,
            rev_b,
            message,
        } => {
            args.sandbox.check_host_write("project vcs merge")?;
            let mut repo = open_repo(args)?;
            let msg = message
                .clone()
                .unwrap_or_else(|| format!("merge {rev_a} + {rev_b}"));
            let res = repo.merge_revs(rev_a, rev_b, &msg)?;
            if args.json {
                write_json(out, &res)
            } else {
                writeln!(
                    out,
                    "merged -> {} (disjoint={} auto_resolved={} conflicts={})",
                    res.merge_commit.commit_id,
                    res.disjoint_merged,
                    res.auto_resolved.len(),
                    res.conflicts.len()
                )?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Conflicts => {
            let repo = open_repo(args)?;
            let conflicts = repo.list_conflicts()?;
            if args.json {
                write_json(out, &conflicts)
            } else if conflicts.is_empty() {
                writeln!(out, "no unresolved conflicts")?;
                out.flush()?;
                Ok(())
            } else {
                for c in &conflicts {
                    writeln!(out, "{}  {:?}  {}  [{}]", c.id, c.kind, c.path, c.key)?;
                }
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Recover => {
            args.sandbox.check_host_write("project vcs recover")?;
            let mut repo = open_repo(args)?;
            let rep = repo.recover_from_wal()?;
            if args.json {
                write_json(out, &rep)
            } else {
                writeln!(
                    out,
                    "recovered targets={} truncated={} repaired_type_ids={} commit={}",
                    rep.recovered_targets.len(),
                    rep.truncated_wal_targets.len(),
                    rep.duplicate_type_ids_repaired,
                    rep.commit_id.as_deref().unwrap_or("none")
                )?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Resolve {
            conflict_id,
            choose,
            custom,
        } => {
            args.sandbox.check_host_write("project vcs resolve")?;
            let choice = if let Some(raw_toml) = custom {
                ConflictChoice::Custom(raw_toml.clone())
            } else {
                match choose.trim().to_ascii_lowercase().as_str() {
                    "ours" => ConflictChoice::Ours,
                    "theirs" => ConflictChoice::Theirs,
                    "base" => ConflictChoice::Base,
                    other => {
                        return Err(CliError::usage(format!(
                            "invalid --choose `{other}` (expected ours, theirs, base, or --custom TOML)"
                        )));
                    }
                }
            };
            let mut repo = open_repo(args)?;
            let remaining = repo.resolve_conflict(conflict_id, &choice)?;
            if args.json {
                write_json(
                    out,
                    &VcsResolveOutput {
                        ok: true,
                        remaining_conflicts: remaining,
                    },
                )
            } else {
                writeln!(out, "resolved `{conflict_id}` ({remaining} remaining)")?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::MergeDriver {
            base,
            ours,
            theirs,
            out: out_path,
        } => {
            args.sandbox.check_host_write("project vcs merge-driver")?;
            args.sandbox.check_regular_input(base)?;
            args.sandbox.check_regular_input(ours)?;
            args.sandbox.check_regular_input(theirs)?;
            let dest = out_path.as_deref().unwrap_or(ours.as_path());
            reject_symlink_if_exists(dest)?;
            let conflicts = merge_driver_files(base, ours, theirs, dest)?;
            if args.json {
                write_json(
                    out,
                    &VcsMergeDriverOutput {
                        ok: conflicts.is_empty(),
                        conflicts: &conflicts,
                    },
                )?;
            } else {
                writeln!(
                    out,
                    "merged into {} ({} conflict(s))",
                    dest.display(),
                    conflicts.len()
                )?;
                out.flush()?;
            }
            if conflicts.is_empty() {
                Ok(())
            } else {
                Err(CliError::runtime(format!(
                    "merge-driver left {} unresolved conflict(s)",
                    conflicts.len()
                )))
            }
        }
        VcsSubcmd::DiffRev {
            rev_a,
            rev_b,
            include_ir,
            include_c,
            include_rs,
            sleigh_dir,
        } => {
            let repo = open_repo(args)?;
            let diff = repo.diff_revs_with_sandbox(
                rev_a,
                rev_b,
                args.analysis_policy(),
                RevisionDiffOptions {
                    include_ir: *include_ir,
                    include_c: *include_c,
                    include_rs: *include_rs,
                },
                sleigh_dir.as_deref(),
                args.sandbox,
            )?;
            if args.json {
                write_json(out, &diff)
            } else {
                writeln!(
                    out,
                    "diff {}..{}: +{} -{} ~{} file(s), {} target(s)",
                    diff.rev_a,
                    diff.rev_b,
                    diff.layer1.added_files.len(),
                    diff.layer1.removed_files.len(),
                    diff.layer1.modified_files.len(),
                    diff.layer2.len()
                )?;
                for l2 in &diff.layer2 {
                    writeln!(
                        out,
                        "  target {}: +{} -{} ~{} fn(s), {} struct drift(s)",
                        l2.target_id,
                        l2.added_functions.len(),
                        l2.removed_functions.len(),
                        l2.renamed_functions.len(),
                        l2.struct_drifts.len()
                    )?;
                }
                for l3 in &diff.layer3_ir {
                    writeln!(out, "--- IR {} {} ({}) ---", l3.target_id, l3.name, l3.addr)?;
                    writeln!(out, "{}", l3.unified_diff)?;
                }
                if args.decompile == DecompilePolicy::Allowed {
                    for l4 in &diff.layer4_decomp {
                        writeln!(
                            out,
                            "--- {} {} {} ({}) ---",
                            l4.lang, l4.target_id, l4.name, l4.addr
                        )?;
                        writeln!(out, "{}", l4.unified_diff)?;
                    }
                }
                for note in &diff.notes {
                    writeln!(out, "  note: {note}")?;
                }
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Undo => {
            args.sandbox.check_host_write("project vcs undo")?;
            let mut repo = open_repo(args)?;
            let head = repo.undo()?;
            if args.json {
                write_json(
                    out,
                    &VcsUndoOutput {
                        ok: true,
                        head_commit: head,
                    },
                )
            } else {
                writeln!(out, "undid last operation; head={head}")?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::RemoteAdd { name, url } => {
            args.sandbox.check_host_write("project vcs remote-add")?;
            let mut repo = open_repo(args)?;
            repo.add_remote(name, url)?;
            if args.json {
                write_json(
                    out,
                    &VcsRemoteAddOutput {
                        ok: true,
                        remote: name,
                        url,
                    },
                )
            } else {
                writeln!(out, "added remote `{name}` -> `{url}`")?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Push { remote, bookmark } => {
            args.sandbox.check_host_write("project vcs push")?;
            args.sandbox.check_subprocess("git push")?;
            let mut repo = open_repo(args)?;
            repo.push(remote, bookmark)?;
            if args.json {
                write_json(
                    out,
                    &VcsPushOutput {
                        ok: true,
                        remote,
                        bookmark,
                    },
                )
            } else {
                writeln!(out, "pushed `{bookmark}` to `{remote}`")?;
                out.flush()?;
                Ok(())
            }
        }
        VcsSubcmd::Fetch { remote } => {
            args.sandbox.check_host_write("project vcs fetch")?;
            args.sandbox.check_subprocess("git fetch")?;
            let mut repo = open_repo(args)?;
            let updated = repo.fetch(remote)?;
            if args.json {
                write_json(
                    out,
                    &VcsFetchOutput {
                        ok: true,
                        remote,
                        updated_bookmarks: updated,
                    },
                )
            } else {
                writeln!(out, "fetched `{remote}` ({updated} bookmark update(s))")?;
                out.flush()?;
                Ok(())
            }
        }
    }
}

/// Execute `gndli project index build|query`.
pub(crate) fn cmd_project_index<W: Write>(
    args: &ProjectIndexArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let policy = match args.decompile {
        DecompilePolicy::Allowed => AnalysisPolicy::new(),
        DecompilePolicy::Forbidden => AnalysisPolicy::no_decompile(),
    };
    match &args.cmd {
        IndexSubcmd::Build { project, out: dest } => {
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (project, dest, policy, out);
                return Err(CliError::runtime(
                    "project index build requires a non-wasm32 host target",
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                args.sandbox.check_host_write("project index build")?;
                check_project_dir_readable(args.sandbox, project)?;
                reject_symlink_if_exists(dest)?;
                let mut ws = SocWorkspace::open_jj(project, VcsIdentity::default())?;
                ws.set_sandbox_mode(args.sandbox)?;
                ws.set_analysis_policy(policy)?;
                let repo = ws
                    .repo()
                    .ok_or_else(|| CliError::runtime("workspace has no jj repository"))?;
                let mut writer = ReixWriter::create(dest, policy)?;
                let targets = repo.status()?.targets;
                for tid_str in targets {
                    let tid = TargetId::new(&tid_str)?;
                    let (db, _man) = repo.load_target_db(&tid)?;
                    let view = db.view();
                    for f in view.functions() {
                        writer.write_function(ReixFuncInput {
                            target_id: tid_str.clone(),
                            func_id: f.id.0,
                            entry: f.entry.offset,
                            size: f.size.unwrap_or(0),
                            name: f.name.clone(),
                            stack_locals: Vec::new(),
                            source_c_path: None,
                            callees: Vec::new(),
                            decompiled_c: None,
                        })?;
                    }
                    for s in view.symbols() {
                        writer.push_symbol(IndexedSymbol {
                            target_id: tid_str.clone(),
                            addr: s.addr.offset,
                            size: s.size,
                            name: s.name.clone(),
                            kind: format!("{:?}", s.kind),
                        });
                    }
                    for e in view.indirect_edges() {
                        writer.push_xref(ReixXref {
                            target_id: tid_str.clone(),
                            from: e.from.offset,
                            to: e.to.offset,
                            kind: "indirect".to_owned(),
                        });
                    }
                }
                let rep = writer.finish()?;
                if args.json {
                    write_json(out, &rep)
                } else {
                    writeln!(
                        out,
                        "wrote {} ({} fn(s), {} sym(s), {} xref(s), no_decompile={})",
                        dest.display(),
                        rep.func_count,
                        rep.sym_count,
                        rep.xref_count,
                        rep.no_decompile
                    )?;
                    out.flush()?;
                    Ok(())
                }
            }
        }
        IndexSubcmd::Query {
            index,
            query,
            limit,
        } => {
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (index, query, limit, out);
                return Err(CliError::runtime(
                    "project index query requires a non-wasm32 host target",
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                args.sandbox.check_regular_input(index)?;
                let mut reader = ReixReader::open(index)?;
                reader.verify()?;
                let no_decompile = args.decompile == DecompilePolicy::Forbidden;
                match query {
                    IndexQueryKind::CodeAddr(addr) => {
                        let mut recs = reader.query_code_by_addr(*addr)?;
                        if no_decompile {
                            for rec in &mut recs {
                                rec.decompiled_c_zlib.clear();
                            }
                        }
                        write_json(out, &recs)
                    }
                    IndexQueryKind::CodeName(name) => {
                        let mut recs = reader.query_code_by_name(name)?;
                        if no_decompile {
                            for rec in &mut recs {
                                rec.decompiled_c_zlib.clear();
                            }
                        }
                        write_json(out, &recs)
                    }
                    IndexQueryKind::Symbols(prefix) => {
                        let syms = reader.query_symbols(prefix, *limit)?;
                        write_json(out, &syms)
                    }
                    IndexQueryKind::XrefsTo(addr) => {
                        let xrefs = reader.query_xrefs_to(*addr)?;
                        write_json(out, &xrefs)
                    }
                    IndexQueryKind::XrefsFrom(addr) => {
                        let xrefs = reader.query_xrefs_from(*addr)?;
                        write_json(out, &xrefs)
                    }
                }
            }
        }
    }
}

/// Execute `gndli project check [DIR]`.
pub(crate) fn cmd_project_check<W: Write>(
    args: &ProjectCheckArgs,
    out: &mut W,
) -> Result<(), CliError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (args, out);
        return Err(CliError::runtime(
            "project check requires a non-wasm32 host target",
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        check_project_dir_readable(args.sandbox, &args.project)?;
        let repo = JjProjectRepo::open(&args.project, VcsIdentity::default())?;
        let rep = repo.check_project()?;
        if args.json {
            write_json(out, &rep)?;
        } else {
            writeln!(
                out,
                "check ok={} blobs={} targets={} shards={} issues={}",
                rep.ok,
                rep.blobs_verified,
                rep.targets_checked,
                rep.shards_checked,
                rep.issues.len()
            )?;
            for issue in &rep.issues {
                writeln!(
                    out,
                    "  [{:?}] {}: {}",
                    issue.severity, issue.subject, issue.message
                )?;
            }
            out.flush()?;
        }
        if rep.ok {
            Ok(())
        } else {
            Err(CliError::runtime("project check reported integrity errors"))
        }
    }
}
