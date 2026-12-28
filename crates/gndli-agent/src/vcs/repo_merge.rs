//! Merge, conflict resolution, direct shard-tree commit, and 4-layer diff methods on
//! [`JjProjectRepo`].

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use gndli_core::{AnalysisPolicy, TargetId};
use jj_lib::backend::CommitId;
use jj_lib::commit::Commit;
use jj_lib::object_id::ObjectId;
use jj_lib::op_store::RefTarget;
use jj_lib::ref_name::RefName;
use jj_lib::repo::Repo;

use crate::error::AgentError;
use crate::sandbox::SandboxMode;
use crate::vcs::diff::{
    RevisionDiff, RevisionDiffOptions, RevisionSide, diff_revisions_with_sandbox,
};
use crate::vcs::layout::{ShardTree, read_tracked_tree, repair_type_uids_on_disk};
use crate::vcs::merge::{ConflictChoice, merge_shard_trees, resolve_conflict_in_tree};
use crate::vcs::repo::{DEFAULT_BOOKMARK, JjProjectRepo};
use crate::vcs::repo_types::{MergeResult, VcsCommitInfo};
use crate::vcs::{
    atomic_write_file_no_dir_sync, block_on, is_safe_rel_path, reject_symlink,
    sync_dir_best_effort, vcs_err,
};

impl JjProjectRepo {
    fn find_common_ancestor(&self, a: &Commit, b: &Commit) -> Result<Option<Commit>, AgentError> {
        let store = self.repo.store();
        let root_id = store.root_commit_id();
        let mut anc_a: BTreeSet<CommitId> = BTreeSet::new();
        let mut q = VecDeque::new();
        q.push_back(a.id().clone());
        while let Some(id) = q.pop_front() {
            if !anc_a.insert(id.clone()) || &id == root_id {
                continue;
            }
            let c = store
                .get_commit(&id)
                .map_err(|err| vcs_err(format!("get_commit: {err}")))?;
            for p in c.parent_ids() {
                q.push_back(p.clone());
            }
        }
        let mut seen_b: BTreeSet<CommitId> = BTreeSet::new();
        let mut qb = VecDeque::new();
        qb.push_back(b.id().clone());
        while let Some(id) = qb.pop_front() {
            if !seen_b.insert(id.clone()) {
                continue;
            }
            if anc_a.contains(&id) && &id != root_id {
                let c = store
                    .get_commit(&id)
                    .map_err(|err| vcs_err(format!("get_commit: {err}")))?;
                return Ok(Some(c));
            }
            if &id == root_id {
                continue;
            }
            let c = store
                .get_commit(&id)
                .map_err(|err| vcs_err(format!("get_commit: {err}")))?;
            for p in c.parent_ids() {
                qb.push_back(p.clone());
            }
        }
        Ok(None)
    }

    /// Atomically commit `tree` on top of `parent_revs` (defaulting to `["@"]`), check it out as
    /// `@`, advance `main` when `main` pointed at the first parent, and refresh `.gndli/index.redb`.
    pub fn commit_shard_tree(
        &mut self,
        parent_revs: &[&str],
        tree: &ShardTree,
        message: &str,
    ) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        let parents: Vec<Commit> = if parent_revs.is_empty() {
            vec![self.resolve_rev("@")?]
        } else {
            let mut out = Vec::with_capacity(parent_revs.len());
            for rev in parent_revs {
                out.push(self.resolve_rev(rev)?);
            }
            out
        };
        let parent_ids: Vec<CommitId> = parents.iter().map(|c| c.id().clone()).collect();
        let main_ref = RefName::new(DEFAULT_BOOKMARK);
        let main_was_first = parent_ids.first().is_some_and(|pid| {
            self.repo.view().get_local_bookmark(main_ref).as_normal() == Some(pid)
        });
        let jj_tree = self.snapshot_shard_tree(tree)?;
        let mut tx = self.repo.start_transaction();
        let commit = block_on(
            tx.repo_mut()
                .new_commit(parent_ids, jj_tree)
                .set_description(message)
                .write(),
        )
        .map_err(|err| vcs_err(format!("commit_shard_tree write: {err}")))?;
        if main_was_first {
            tx.repo_mut()
                .set_local_bookmark_target(main_ref, RefTarget::normal(commit.id().clone()));
        }
        self.checkout_commit_in_tx(tx, commit, &format!("commit: {message}"), &lock)
    }

    /// Perform a semantic 3-way merge of `rev_a` (left/ours) and `rev_b` (right/theirs), write the
    /// merged TOML tree, merge any newly produced [`crate::vcs::SemanticConflict`]s into existing
    /// `.gndli/conflicts.toml` (preserving unresolved prior conflicts and deduplicating identical
    /// `id` or `(path, key)` entries), create a 2-parent `jj` merge commit, and check it out.
    pub fn merge_revs(
        &mut self,
        rev_a: &str,
        rev_b: &str,
        message: &str,
    ) -> Result<MergeResult, AgentError> {
        let lock = self.lock_and_reload()?;
        let ca = self.resolve_rev(rev_a)?;
        let cb = self.resolve_rev(rev_b)?;
        let base_c = self.find_common_ancestor(&ca, &cb)?;
        let base_tree = match &base_c {
            Some(c) => self.read_commit_files(c)?,
            None => ShardTree::new(),
        };
        let left_tree = self.read_commit_files(&ca)?;
        let right_tree = self.read_commit_files(&cb)?;
        let outcome = merge_shard_trees(&base_tree, &left_tree, &right_tree)?;

        let merged_jj_tree = self.snapshot_shard_tree(&outcome.merged)?;
        let main_ref = RefName::new(DEFAULT_BOOKMARK);
        let main_target = self.repo.view().get_local_bookmark(main_ref);
        let main_was_a = main_target.as_normal() == Some(ca.id())
            || (!main_target.is_resolved()
                && main_target.present_adds().any(|id| id == ca.id())
                && main_target.present_adds().any(|id| id == cb.id()));
        let mut tx = self.repo.start_transaction();
        let merge_c = block_on(
            tx.repo_mut()
                .new_commit(vec![ca.id().clone(), cb.id().clone()], merged_jj_tree)
                .set_description(message)
                .write(),
        )
        .map_err(|err| vcs_err(format!("write merge commit: {err}")))?;
        if main_was_a {
            tx.repo_mut()
                .set_local_bookmark_target(main_ref, RefTarget::normal(merge_c.id().clone()));
        }
        let info =
            self.checkout_commit_in_tx(tx, merge_c, &format!("merge {rev_a} + {rev_b}"), &lock)?;
        if !outcome.conflicts.is_empty() {
            let _saved = self.merge_and_save_conflicts(&outcome.conflicts, &lock)?;
        }

        Ok(MergeResult {
            base_commit: base_c.map(|c| c.id().hex()),
            merge_commit: info,
            disjoint_merged: outcome.disjoint_merged,
            auto_resolved: outcome.auto_resolved,
            conflicts: outcome.conflicts,
        })
    }

    /// Resolve a recorded [`crate::vcs::SemanticConflict`] by `conflict_id`, update disk, and
    /// remove it from `.gndli/conflicts.toml`.
    pub fn resolve_conflict(
        &mut self,
        conflict_id: &str,
        choice: &ConflictChoice,
    ) -> Result<usize, AgentError> {
        let lock = self.lock_and_reload()?;
        let mut conflicts = self.list_conflicts()?;
        let Some(pos) = conflicts.iter().position(|c| c.id == conflict_id) else {
            return Err(vcs_err(format!("conflict `{conflict_id}` not found")));
        };
        let conflict = conflicts.remove(pos);
        let mut tree = read_tracked_tree(&self.root)?;
        resolve_conflict_in_tree(&mut tree, &conflict, choice)?;
        self.write_tracked_tree(&tree)?;
        self.save_conflicts(&conflicts, &lock)?;
        Ok(conflicts.len())
    }

    /// Resolve a recorded [`crate::vcs::SemanticConflict`] by `conflict_id` using an explicit
    /// custom TOML snippet (or raw file body for whole-file conflicts), update disk, and remove
    /// it from `.gndli/conflicts.toml`.
    pub fn resolve_conflict_custom(
        &mut self,
        conflict_id: &str,
        custom_toml: impl Into<String>,
    ) -> Result<usize, AgentError> {
        self.resolve_conflict(conflict_id, &ConflictChoice::Custom(custom_toml.into()))
    }

    /// Deterministically repair duplicate or non-canonical entries in
    /// `targets/<target_id>/type_uids.toml` on disk. Returns the number of repaired entries.
    pub fn repair_duplicate_type_ids(&mut self, target_id: &TargetId) -> Result<usize, AgentError> {
        let _lock = self.lock_and_reload()?;
        repair_type_uids_on_disk(&self.root, target_id)
    }

    pub(crate) fn write_tracked_tree(&self, tree: &ShardTree) -> Result<(), AgentError> {
        let existing = read_tracked_tree(&self.root)?;
        let mut dirs_to_sync: BTreeSet<PathBuf> = BTreeSet::new();
        for rel in existing.keys() {
            if !tree.contains_key(rel) && is_safe_rel_path(rel) {
                let p = self.root.join(rel);
                reject_symlink(&p, "remove")?;
                if p.is_file() {
                    fs::remove_file(&p)?;
                    if let Some(parent) = p.parent() {
                        let _ins = dirs_to_sync.insert(parent.to_path_buf());
                    }
                }
            }
        }
        for (rel, bytes) in tree {
            if !is_safe_rel_path(rel) {
                return Err(vcs_err(format!("unsafe tracked path `{rel}`")));
            }
            if existing.get(rel) != Some(bytes) {
                let _ins = dirs_to_sync
                    .insert(atomic_write_file_no_dir_sync(&self.root.join(rel), bytes)?);
            }
        }
        for dir in dirs_to_sync {
            sync_dir_best_effort(&dir)?;
        }
        Ok(())
    }

    /// Compute the 4-layer revision diff between `rev_a` and `rev_b`.
    pub fn diff_revs(
        &self,
        rev_a: &str,
        rev_b: &str,
        policy: AnalysisPolicy,
        opts: RevisionDiffOptions,
        sleigh_dir: Option<&Path>,
    ) -> Result<RevisionDiff, AgentError> {
        self.diff_revs_with_sandbox(
            rev_a,
            rev_b,
            policy,
            opts,
            sleigh_dir,
            SandboxMode::Standard,
        )
    }

    /// Compute the 4-layer revision diff between `rev_a` and `rev_b` under an explicit
    /// [`SandboxMode`] (enforcing `--secure` directory checks on SLEIGH paths).
    pub fn diff_revs_with_sandbox(
        &self,
        rev_a: &str,
        rev_b: &str,
        policy: AnalysisPolicy,
        opts: RevisionDiffOptions,
        sleigh_dir: Option<&Path>,
        sandbox: SandboxMode,
    ) -> Result<RevisionDiff, AgentError> {
        let ca = self.resolve_rev(rev_a)?;
        let cb = self.resolve_rev(rev_b)?;
        let ta = self.read_commit_files(&ca)?;
        let tb = self.read_commit_files(&cb)?;
        let id_a = ca.id().hex();
        let id_b = cb.id().hex();
        diff_revisions_with_sandbox(
            RevisionSide {
                rev: &id_a,
                tree: &ta,
            },
            RevisionSide {
                rev: &id_b,
                tree: &tb,
            },
            Some(&self.root),
            policy,
            opts,
            sleigh_dir,
            sandbox,
        )
    }
}
