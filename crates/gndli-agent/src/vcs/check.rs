//! Full project integrity checker (`project check`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use gndli_core::{FileWal, TargetId};

use crate::error::AgentError;
use crate::vcs::JjProjectRepo;
use crate::vcs::layout::{
    blob_cas_path, deserialize_tree_to_program, parse_shard_toml, read_tracked_tree,
    verify_blob_cas,
};
use crate::vcs::repo_types::{CheckIssue, CheckSeverity, ProjectCheckReport};
use crate::vcs::wal::load_wal_state;

pub(crate) fn run_check_project(repo: &JjProjectRepo) -> Result<ProjectCheckReport, AgentError> {
    let root = repo.root();
    let mut report = ProjectCheckReport::default();
    if let Err(err) = repo.load_topology() {
        report.issues.push(CheckIssue {
            severity: CheckSeverity::Error,
            subject: "soc_topology.toml".to_owned(),
            message: err.to_string(),
        });
    }

    let present_blobs = verify_all_blobs(root, &mut report)?;
    let referenced_blobs = verify_all_targets(root, &mut report)?;
    verify_wal_cursors(root, &mut report)?;

    for blob in &present_blobs {
        if !referenced_blobs.contains(blob) {
            report.issues.push(CheckIssue {
                severity: CheckSeverity::Warning,
                subject: format!("blobs/{blob}"),
                message: "unreferenced CAS blob at current HEAD".to_owned(),
            });
        }
    }
    let conflicts = repo.list_conflicts()?;
    if !conflicts.is_empty() {
        report.issues.push(CheckIssue {
            severity: CheckSeverity::Warning,
            subject: ".gndli/conflicts.toml".to_owned(),
            message: format!("{} unresolved semantic conflict(s)", conflicts.len()),
        });
    }

    report.ok = !report
        .issues
        .iter()
        .any(|i| i.severity == CheckSeverity::Error);
    Ok(report)
}

fn verify_all_blobs(
    root: &Path,
    report: &mut ProjectCheckReport,
) -> Result<BTreeSet<String>, AgentError> {
    let blobs_dir = root.join("blobs");
    let mut present = BTreeSet::new();
    if !blobs_dir.is_dir() {
        return Ok(present);
    }
    for sub in fs::read_dir(&blobs_dir)? {
        let sub = sub?;
        if !sub.file_type()?.is_dir() {
            continue;
        }
        for item in fs::read_dir(sub.path())? {
            let item = item?;
            let Some(name) = item.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            match verify_blob_cas(root, &name) {
                Ok(_len) => {
                    report.blobs_verified += 1;
                    let _ins = present.insert(name);
                }
                Err(err) => {
                    report.issues.push(CheckIssue {
                        severity: CheckSeverity::Error,
                        subject: format!("blobs/{name}"),
                        message: err.to_string(),
                    });
                }
            }
        }
    }
    Ok(present)
}

fn verify_all_targets(
    root: &Path,
    report: &mut ProjectCheckReport,
) -> Result<BTreeSet<String>, AgentError> {
    let tree = read_tracked_tree(root)?;
    let mut referenced = BTreeSet::new();
    for (rel, bytes) in &tree {
        if rel.contains("/shards/") {
            report.shards_checked += 1;
            if rel.contains("/shards/segments/")
                && rel.ends_with(".toml")
                && let Ok(tbl) = parse_shard_toml(bytes, rel)
            {
                for v in tbl.values() {
                    if let Some(d) = v.get("bytes_digest").and_then(toml::Value::as_str) {
                        let _ins = referenced.insert(d.to_owned());
                    }
                }
            }
        }
    }
    let targets_dir = root.join("targets");
    if !targets_dir.is_dir() {
        return Ok(referenced);
    }
    for entry in fs::read_dir(&targets_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let Some(tid_str) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        report.targets_checked += 1;
        if let Err(err) = TargetId::new(&tid_str) {
            report.issues.push(CheckIssue {
                severity: CheckSeverity::Error,
                subject: format!("targets/{tid_str}"),
                message: format!("invalid target id: {err}"),
            });
            continue;
        }
        match deserialize_tree_to_program(&tree, &tid_str, Some(root)) {
            Ok((_db, man)) => {
                if let Some(ref bd) = man.blob_digest {
                    let _ins = referenced.insert(bd.clone());
                    if let Ok(bp) = blob_cas_path(root, bd)
                        && !bp.is_file()
                    {
                        report.issues.push(CheckIssue {
                            severity: CheckSeverity::Error,
                            subject: format!("targets/{tid_str}/manifest.toml"),
                            message: format!("missing referenced CAS blob {bd}"),
                        });
                    }
                }
            }
            Err(err) => {
                report.issues.push(CheckIssue {
                    severity: CheckSeverity::Error,
                    subject: format!("targets/{tid_str}"),
                    message: err.to_string(),
                });
            }
        }
    }
    Ok(referenced)
}

fn verify_wal_cursors(root: &Path, report: &mut ProjectCheckReport) -> Result<(), AgentError> {
    let wst = match load_wal_state(root) {
        Ok(st) => st,
        Err(err) => {
            report.issues.push(CheckIssue {
                severity: CheckSeverity::Error,
                subject: ".gndli/wal_state.toml".to_owned(),
                message: format!("corrupt or unreadable wal_state.toml: {err}"),
            });
            return Ok(());
        }
    };
    let wal_dir = root.join(".gndli/wal");
    if !wal_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(&wal_dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("wal") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        match FileWal::open(&p).and_then(|w| w.replay_prefix()) {
            Ok(prefix) => {
                if prefix.truncated_tail {
                    report.issues.push(CheckIssue {
                        severity: CheckSeverity::Warning,
                        subject: format!(".gndli/wal/{stem}.wal"),
                        message: format!(
                            "truncated trailing WAL frame after {} valid bytes; run recover_from_wal",
                            prefix.valid_bytes
                        ),
                    });
                }
                let last = prefix.records.last().map_or(0, |r| r.seq);
                let committed = wst.targets.get(stem).map_or(0, |c| c.last_wal_seq);
                if last > committed {
                    report.issues.push(CheckIssue {
                        severity: CheckSeverity::Warning,
                        subject: format!(".gndli/wal/{stem}.wal"),
                        message: format!(
                            "WAL seq {last} is ahead of last committed jj seq {committed}; run recover_from_wal"
                        ),
                    });
                }
            }
            Err(err) => {
                report.issues.push(CheckIssue {
                    severity: CheckSeverity::Error,
                    subject: format!(".gndli/wal/{stem}.wal"),
                    message: format!("corrupt WAL: {err}"),
                });
            }
        }
    }
    Ok(())
}
