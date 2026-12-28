// SPDX-License-Identifier: MIT OR Apache-2.0
//! History-rewriting operations (`rebase`, `squash`, `abandon`, `undo`) and conflicted
//! `jj-lib` [`MergedTree`] semantic resolution helpers for [`JjProjectRepo`].

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;

use jj_lib::backend::{CommitId, TreeId, TreeValue};
use jj_lib::commit::Commit;
use jj_lib::conflict_labels::ConflictLabels;
use jj_lib::conflicts::{MaterializedTreeValue, materialize_tree_value};
use jj_lib::merge::Merge;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId;
use jj_lib::repo::Repo;
use jj_lib::repo_path::RepoPathBuf;
use jj_lib::revset::RevsetExpression;
use jj_lib::rewrite::{CommitRewriter, RebaseOptions, RebasedCommit};
use jj_lib::store::Store;
use jj_lib::transaction::Transaction;

use crate::error::AgentError;
use crate::vcs::layout::ShardTree;
use crate::vcs::merge::{SemanticConflict, merge_shard_trees};
use crate::vcs::repo::{JjProjectRepo, ws_name_ref};
use crate::vcs::repo_types::VcsCommitInfo;
use crate::vcs::{MAX_SHARD_BYTES, block_on, is_safe_rel_path, vcs_err};

const MAX_REBASE_RESOLVE_PASSES: usize = 64;
const MAX_REPORTED_CONFLICT_PATHS: usize = 8;

struct TreeWalkFrame {
    dir: RepoPathBuf,
    tree_id: TreeId,
}

/// Output of semantically resolving a conflicted `jj-lib` [`MergedTree`].
pub(crate) struct ResolvedTree {
    pub(crate) tree: ShardTree,
    pub(crate) conflicts: Vec<SemanticConflict>,
}

/// Read all tracked Gondeli files (`soc_topology.toml` and `targets/**/*.toml`) from a single
/// resolved `jj-lib` [`TreeId`] directly from `store`.
pub(crate) fn read_single_tree_files(
    store: &Arc<Store>,
    root_tree_id: &TreeId,
) -> Result<ShardTree, AgentError> {
    let labels = ConflictLabels::unlabeled();
    let mut out = ShardTree::new();
    let mut stack = vec![TreeWalkFrame {
        dir: RepoPathBuf::root(),
        tree_id: root_tree_id.clone(),
    }];
    while let Some(frame) = stack.pop() {
        let tree = block_on(store.get_tree(frame.dir.clone(), &frame.tree_id)).map_err(|err| {
            vcs_err(format!(
                "read jj tree `{}`: {err}",
                frame.dir.as_internal_file_string()
            ))
        })?;
        for entry in tree.entries_non_recursive() {
            let child = frame.dir.join(entry.name());
            let rel = child.as_internal_file_string();
            match entry.value() {
                TreeValue::Tree(sub_id) => {
                    if rel == "targets" || rel.starts_with("targets/") {
                        stack.push(TreeWalkFrame {
                            dir: child,
                            tree_id: sub_id.clone(),
                        });
                    }
                }
                TreeValue::File {
                    id,
                    executable,
                    copy_id,
                } => {
                    let wanted = rel == "soc_topology.toml"
                        || (rel.starts_with("targets/") && rel.ends_with(".toml"));
                    if !wanted {
                        continue;
                    }
                    if !is_safe_rel_path(rel) {
                        return Err(vcs_err(format!("unsafe tracked path in commit: `{rel}`")));
                    }
                    let mtv = block_on(materialize_tree_value(
                        store,
                        &child,
                        Merge::resolved(Some(TreeValue::File {
                            id: id.clone(),
                            executable: *executable,
                            copy_id: copy_id.clone(),
                        })),
                        &labels,
                    ))
                    .map_err(|err| vcs_err(format!("materialize `{rel}`: {err}")))?;
                    let MaterializedTreeValue::File(mut fv) = mtv else {
                        continue;
                    };
                    let bytes = block_on(fv.read_all(&child))
                        .map_err(|err| vcs_err(format!("read jj file `{rel}`: {err}")))?;
                    if (bytes.len() as u64) > MAX_SHARD_BYTES {
                        return Err(vcs_err(format!(
                            "tracked file `{rel}` ({} B) exceeds MAX_SHARD_BYTES ({MAX_SHARD_BYTES})",
                            bytes.len()
                        )));
                    }
                    let _prev = out.insert(rel.to_owned(), bytes);
                }
                _ => {}
            }
        }
    }
    Ok(out)
}

/// Format an actionable error message when an externally created commit carries an unresolved
/// `jj` tree conflict.
pub(crate) fn describe_tree_conflict(
    store: &Arc<Store>,
    commit: &Commit,
    tree_ids: &Merge<TreeId>,
) -> AgentError {
    let short_id: String = commit.id().hex().chars().take(12).collect();
    let sides = tree_ids.num_sides();
    let mut differing = BTreeSet::new();
    let mut loaded_sides = Vec::new();
    for tid in tree_ids.adds() {
        match read_single_tree_files(store, tid) {
            Ok(map) => loaded_sides.push(map),
            Err(err) => {
                tracing::warn!("unable to inspect conflicted side of commit {short_id}: {err}");
            }
        }
    }
    if let Some((first, rest)) = loaded_sides.split_first() {
        for other in rest {
            for k in first.keys().chain(other.keys()) {
                if first.get(k) != other.get(k) {
                    let _ins = differing.insert(k.clone());
                }
            }
        }
    }
    let paths_note = if differing.is_empty() {
        String::new()
    } else {
        let sample: Vec<&str> = differing
            .iter()
            .take(MAX_REPORTED_CONFLICT_PATHS)
            .map(String::as_str)
            .collect();
        let extra = differing.len().saturating_sub(sample.len());
        if extra > 0 {
            format!("; paths: {}, +{extra} more", sample.join(", "))
        } else {
            format!("; paths: {}", sample.join(", "))
        }
    };
    vcs_err(format!(
        "commit {short_id} has an unresolved jj tree conflict ({sides} sides{paths_note}); \
         re-run `rebase` or `merge` via Gondeli VCS, or resolve the conflict externally before reading"
    ))
}

impl JjProjectRepo {
    /// Fold a conflicted `jj-lib` [`MergedTree`] (`[add_0, rem_0, add_1, rem_1, ...]`) through
    /// semantic 3-way shard merging so every resulting commit stores a single resolved tree while
    /// retaining any unresolved ties as [`SemanticConflict`]s.
    fn resolve_merged_tree_semantically(
        &self,
        merged: &MergedTree,
    ) -> Result<ResolvedTree, AgentError> {
        let store = self.repo.store();
        let tree_ids = merged.tree_ids();
        if let Some(single) = tree_ids.as_resolved() {
            return Ok(ResolvedTree {
                tree: read_single_tree_files(store, single)?,
                conflicts: Vec::new(),
            });
        }
        let mut adds = tree_ids.adds();
        let first_id = adds
            .next()
            .ok_or_else(|| vcs_err("empty MergedTree during conflict resolution"))?;
        let mut acc = read_single_tree_files(store, first_id)?;
        let mut conflicts = Vec::new();
        for (rem_id, add_id) in tree_ids.removes().zip(adds) {
            let base = read_single_tree_files(store, rem_id)?;
            let right = read_single_tree_files(store, add_id)?;
            let outcome = merge_shard_trees(&base, &acc, &right)?;
            acc = outcome.merged;
            conflicts.extend(outcome.conflicts);
        }
        Ok(ResolvedTree {
            tree: acc,
            conflicts,
        })
    }

    /// Rebase all queued descendants inside `tx`, semantically resolving any `jj` tree conflicts
    /// so no descendant commit is left with a conflicted root tree.
    fn rebase_descendants_resolving(
        &self,
        tx: &mut Transaction,
        all_conflicts: &mut Vec<SemanticConflict>,
    ) -> Result<(), AgentError> {
        for _pass in 0..MAX_REBASE_RESOLVE_PASSES {
            let mut conflicted: Vec<Commit> = Vec::new();
            block_on(tx.repo_mut().rebase_descendants_with_options(
                &RevsetExpression::none(),
                &RebaseOptions::default(),
                |_old_c, rebased_c| {
                    if let RebasedCommit::Rewritten(c) = rebased_c
                        && c.has_conflict()
                    {
                        conflicted.push(c);
                    }
                },
            ))
            .map_err(|err| vcs_err(format!("rebase_descendants: {err}")))?;
            if conflicted.is_empty() {
                return Ok(());
            }
            let conflicted_ids: BTreeSet<CommitId> =
                conflicted.iter().map(|c| c.id().clone()).collect();
            let mut resolved_any = false;
            for c in &conflicted {
                if c.parent_ids().iter().any(|p| conflicted_ids.contains(p)) {
                    continue;
                }
                let resolved = self.resolve_merged_tree_semantically(&c.tree())?;
                all_conflicts.extend(resolved.conflicts);
                let jj_tree = self.snapshot_shard_tree(&resolved.tree)?;
                let _rewritten =
                    block_on(tx.repo_mut().rewrite_commit(c).set_tree(jj_tree).write())
                        .map_err(|err| vcs_err(format!("resolve rebased descendant: {err}")))?;
                resolved_any = true;
            }
            if !resolved_any {
                return Err(vcs_err(
                    "unable to select root conflicted descendant during rebase resolution",
                ));
            }
        }
        Err(vcs_err(format!(
            "rebase descendant conflict resolution exceeded {MAX_REBASE_RESOLVE_PASSES} passes"
        )))
    }

    /// Rebase `rev` onto `new_parent` and rebase descendants.
    ///
    /// When `jj-lib` produces a tree conflict, conflicted shards are resolved through semantic
    /// 3-way merging (`new_parent` as left/ours, `rev` as right/theirs, `rev`'s original parent as
    /// base), any unresolved ties are merged into `.gndli/conflicts.toml`, and a resolved
    /// single-tree commit is written so `@` remains readable.
    pub fn rebase(&mut self, rev: &str, new_parent: &str) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        let old = self.resolve_rev(rev)?;
        let dst = self.resolve_rev(new_parent)?;
        let mut tx = self.repo.start_transaction();
        let mut builder =
            block_on(CommitRewriter::new(tx.repo_mut(), old, vec![dst.id().clone()]).rebase())
                .map_err(|err| vcs_err(format!("rebase_commit: {err}")))?;
        let mut all_conflicts = Vec::new();
        let candidate_tree = builder.tree();
        if candidate_tree.has_conflict() {
            let resolved = self.resolve_merged_tree_semantically(&candidate_tree)?;
            all_conflicts.extend(resolved.conflicts);
            let jj_tree = self.snapshot_shard_tree(&resolved.tree)?;
            builder = builder.set_tree(jj_tree);
        }
        let rebased = block_on(builder.write())
            .map_err(|err| vcs_err(format!("write rebased commit: {err}")))?;
        self.rebase_descendants_resolving(&mut tx, &mut all_conflicts)?;
        let info = self.checkout_commit_in_tx(
            tx,
            rebased,
            &format!("rebase {rev} onto {new_parent}"),
            &lock,
        )?;
        if !all_conflicts.is_empty() {
            let _saved = self.merge_and_save_conflicts(&all_conflicts, &lock)?;
        }
        Ok(info)
    }

    /// Squash `from_rev` into `into_rev` (combining `from_rev`'s delta into `into_rev` and
    /// abandoning `from_rev`). When `from_rev` is not a direct single-parent child of `into_rev`,
    /// performs a semantic 3-way merge using `from_rev`'s first parent as base and fails without
    /// modifying the repository if semantic tie conflicts remain.
    pub fn squash(
        &mut self,
        from_rev: &str,
        into_rev: &str,
        message: Option<&str>,
    ) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        let from_c = self.resolve_rev(from_rev)?;
        let into_c = self.resolve_rev(into_rev)?;
        if from_c.id() == into_c.id() {
            return Err(vcs_err("cannot squash a commit into itself"));
        }
        let combined_tree = if from_c.parent_ids() == [into_c.id().clone()] {
            let tree = from_c.tree();
            if tree.has_conflict() {
                return Err(describe_tree_conflict(
                    self.repo.store(),
                    &from_c,
                    tree.tree_ids(),
                ));
            }
            tree
        } else {
            let base_tree = match from_c.parent_ids().first() {
                Some(pid) if pid != self.repo.store().root_commit_id() => {
                    let pc = self
                        .repo
                        .store()
                        .get_commit(pid)
                        .map_err(|err| vcs_err(format!("load squash base: {err}")))?;
                    self.read_commit_files(&pc)?
                }
                _ => ShardTree::new(),
            };
            let left_tree = self.read_commit_files(&into_c)?;
            let right_tree = self.read_commit_files(&from_c)?;
            let outcome = merge_shard_trees(&base_tree, &left_tree, &right_tree)?;
            if !outcome.conflicts.is_empty() {
                return Err(vcs_err(format!(
                    "squash produced {} unresolved semantic conflict(s); use merge_revs instead",
                    outcome.conflicts.len()
                )));
            }
            self.snapshot_shard_tree(&outcome.merged)?
        };
        let desc = message.unwrap_or(into_c.description()).to_owned();
        let mut tx = self.repo.start_transaction();
        let updated = block_on(
            tx.repo_mut()
                .rewrite_commit(&into_c)
                .set_tree(combined_tree)
                .set_description(desc)
                .write(),
        )
        .map_err(|err| vcs_err(format!("squash rewrite: {err}")))?;
        tx.repo_mut().record_abandoned_commit(&from_c);
        let mut all_conflicts = Vec::new();
        self.rebase_descendants_resolving(&mut tx, &mut all_conflicts)?;
        let info = self.checkout_commit_in_tx(
            tx,
            updated,
            &format!("squash {from_rev} into {into_rev}"),
            &lock,
        )?;
        if !all_conflicts.is_empty() {
            let _saved = self.merge_and_save_conflicts(&all_conflicts, &lock)?;
        }
        Ok(info)
    }

    /// Abandon `rev` and check out its first parent if `rev` was `@`.
    pub fn abandon(&mut self, rev: &str) -> Result<(), AgentError> {
        let lock = self.lock_and_reload()?;
        let target = self.resolve_rev(rev)?;
        let was_wc = target.id() == &self.head_commit_id();
        let parent_id = target
            .parent_ids()
            .first()
            .cloned()
            .unwrap_or_else(|| self.repo.store().root_commit_id().clone());
        let mut tx = self.repo.start_transaction();
        tx.repo_mut().record_abandoned_commit(&target);
        let mut all_conflicts = Vec::new();
        self.rebase_descendants_resolving(&mut tx, &mut all_conflicts)?;
        if was_wc {
            let parent = self
                .repo
                .store()
                .get_commit(&parent_id)
                .map_err(|err| vcs_err(format!("load parent: {err}")))?;
            let _c = self.checkout_commit_in_tx(tx, parent, &format!("abandon {rev}"), &lock)?;
        } else {
            self.repo = block_on(tx.commit(format!("abandon {rev}")))
                .map_err(|err| vcs_err(format!("abandon commit: {err}")))?;
        }
        if !all_conflicts.is_empty() {
            let _saved = self.merge_and_save_conflicts(&all_conflicts, &lock)?;
        }
        Ok(())
    }

    /// Undo the most recent `jj` operation by restoring the parent operation's view in a new
    /// op-log transaction (non-destructive, matching `jj undo`).
    pub fn undo(&mut self) -> Result<String, AgentError> {
        let lock = self.lock_and_reload()?;
        let cur_op = self.repo.operation().clone();
        let parents =
            block_on(cur_op.parents()).map_err(|err| vcs_err(format!("load parent op: {err}")))?;
        let Some(prev_op) = parents.into_iter().next() else {
            return Err(vcs_err("nothing to undo (at root operation)"));
        };
        let prev_view = block_on(prev_op.view())
            .map_err(|err| vcs_err(format!("load parent op view: {err}")))?;
        let mut tx = self.repo.start_transaction();
        tx.repo_mut().set_view(prev_view.store_view().clone());
        let next_wc_id = tx
            .repo_mut()
            .view()
            .get_wc_commit_id(ws_name_ref())
            .cloned()
            .unwrap_or_else(|| self.repo.store().root_commit_id().clone());
        let next_wc = self
            .repo
            .store()
            .get_commit(&next_wc_id)
            .map_err(|err| vcs_err(format!("load restored wc commit: {err}")))?;
        let mut locked = block_on(self.ensure_wc_ref()?.start_mutation())
            .map_err(|err| vcs_err(format!("lock wc: {err}")))?;
        let _st = block_on(locked.check_out(&next_wc))
            .map_err(|err| vcs_err(format!("checkout restored wc: {err}")))?;
        self.repo = block_on(tx.commit(format!("undo {}", cur_op.id().hex())))
            .map_err(|err| vcs_err(format!("commit undo: {err}")))?;
        self.set_wc(
            block_on(locked.finish(self.repo.op_id().clone()))
                .map_err(|err| vcs_err(format!("finish wc: {err}")))?,
        );
        let _stats = self.rebuild_index_locked(&lock)?;
        Ok(self.head_commit_id().hex())
    }
}
