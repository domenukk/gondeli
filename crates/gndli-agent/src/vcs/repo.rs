//! Embedded non-colocated `jj-lib 0.47.1` project repository enforcing `WAL -> TOML -> jj`
//! atomic commit ordering, WAL crash recovery, branching, semantic 3-way merge, op-log undo,
//! Git remote push/fetch, and integrity verification.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_core::{ProgramDb, ProgramView, SocTopology, TargetId};
use jj_lib::backend::{BackendInitError, CommitId};
use jj_lib::commit::Commit;
use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
use jj_lib::default_backend_factories::{
    default_backend_factories, default_index_store_initializer, default_op_heads_store_initializer,
    default_op_store_initializer, default_submodule_store_initializer,
    default_workspace_store_initializer,
};
use jj_lib::git_backend::GitBackend;
use jj_lib::gitignore::GitIgnoreFile;
use jj_lib::local_working_copy::LocalWorkingCopy;
use jj_lib::matchers::{EverythingMatcher, NothingMatcher};
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId;
use jj_lib::op_store::RefTarget;
use jj_lib::ref_name::{RefName, RemoteName, RemoteRefSymbol, WorkspaceName, WorkspaceNameBuf};
use jj_lib::repo::{BackendInitializer, ReadonlyRepo, Repo, RepoLoader};
use jj_lib::repo_path::RepoPath;
use jj_lib::settings::UserSettings;
use jj_lib::signing::Signer;
use jj_lib::transaction::Transaction;
use jj_lib::working_copy::{SnapshotOptions, WorkingCopy};

use crate::error::AgentError;
use crate::vcs::check::run_check_project;
use crate::vcs::diff::diff_shard_trees;
use crate::vcs::index::{IndexStats, ProjectIndexCache};
use crate::vcs::layout::{
    ShardTree, TargetManifest, export_program_to_dir, import_dir_to_program, read_tracked_tree,
};
use crate::vcs::merge::{ConflictStore, SemanticConflict, merge_conflicts};
use crate::vcs::remote;
use crate::vcs::repo_rewrite::{describe_tree_conflict, read_single_tree_files};
use crate::vcs::repo_types::{
    BookmarkInfo, ProjectCheckReport, RecoveryReport, VcsCommitInfo, VcsIdentity, VcsStatus,
    WalTargetCursor,
};
use crate::vcs::wal::{
    append_wal_checkpoint, load_wal_state, remove_pending_snap, save_wal_state, stage_wal_recovery,
    wal_path,
};
use crate::vcs::{
    MAX_SHARD_BYTES, RepoLockGuard, TempPathGuard, atomic_write_file, block_on,
    create_dir_exclusive, is_safe_rel_path, now_unix_ms, read_file_bounded, reject_symlink,
    vcs_err,
};

const DEFAULT_WORKSPACE: &str = "default";
pub(crate) const DEFAULT_BOOKMARK: &str = "main";
const MAX_TRACKED_FILE_BYTES: u64 = MAX_SHARD_BYTES;

const BASE_IGNORE_RULES: &[u8] = b"/.gndli/\n/blobs/\n/.jj/\n/.git/\n";

/// Non-colocated embedded `jj-lib` project repository rooted at `<root>`.
pub struct JjProjectRepo {
    pub(crate) root: PathBuf,
    settings: UserSettings,
    pub(crate) repo: Arc<ReadonlyRepo>,
    wc: Option<Box<dyn WorkingCopy>>,
}

fn build_user_settings(id: &VcsIdentity) -> Result<UserSettings, AgentError> {
    let mut cfg = StackedConfig::with_defaults();
    let escaped_name = toml::Value::String(id.name.clone()).to_string();
    let escaped_email = toml::Value::String(id.email.clone()).to_string();
    let toml_text = format!(
        "[user]\nname = {escaped_name}\nemail = {escaped_email}\n\
         [operation]\nhostname = \"gondeli\"\nusername = \"gondeli\"\n"
    );
    let layer = ConfigLayer::parse(ConfigSource::User, &toml_text)
        .map_err(|err| vcs_err(format!("parse jj user config: {err}")))?;
    cfg.add_layer(layer);
    UserSettings::from_config_and_home_dir(cfg, None)
        .map_err(|err| vcs_err(format!("build jj UserSettings: {err}")))
}

fn init_bare_git_dir(git_dir: &Path) -> Result<(), AgentError> {
    fs::create_dir_all(git_dir.join("objects/info"))?;
    fs::create_dir_all(git_dir.join("objects/pack"))?;
    fs::create_dir_all(git_dir.join("refs/heads"))?;
    fs::create_dir_all(git_dir.join("refs/tags"))?;
    atomic_write_file(&git_dir.join("HEAD"), b"ref: refs/heads/main\n")?;
    atomic_write_file(
        &git_dir.join("config"),
        b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = true\n",
    )?;
    Ok(())
}

fn base_ignores(root: &Path) -> Result<Arc<GitIgnoreFile>, AgentError> {
    let empty = GitIgnoreFile::empty();
    empty
        .chain(
            RepoPath::root(),
            &root.join(".gndli/ignore"),
            BASE_IGNORE_RULES,
        )
        .map_err(|err| vcs_err(format!("build gitignore: {err}")))
}

fn ws_name() -> WorkspaceNameBuf {
    WorkspaceNameBuf::from(DEFAULT_WORKSPACE)
}

pub(crate) fn ws_name_ref() -> &'static WorkspaceName {
    WorkspaceName::new(DEFAULT_WORKSPACE)
}

fn snapshot_opts<'a>(ignores: Arc<GitIgnoreFile>) -> SnapshotOptions<'a> {
    SnapshotOptions {
        base_ignores: ignores,
        progress: None,
        start_tracking_matcher: &EverythingMatcher,
        force_tracking_matcher: &NothingMatcher,
        max_new_file_size: MAX_TRACKED_FILE_BYTES,
    }
}

fn is_valid_bookmark_name(name: &str) -> bool {
    !name.is_empty()
        && name == name.trim()
        && !name.contains("..")
        && !name.starts_with('/')
        && !name.ends_with('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && !name.contains('@')
}

impl JjProjectRepo {
    /// Initialize a brand-new non-colocated Gondeli `jj-lib` project at `root`.
    pub fn init(
        root: &Path,
        project_name: impl Into<String>,
        identity: VcsIdentity,
    ) -> Result<Self, AgentError> {
        fs::create_dir_all(root)?;
        let canon_root = fs::canonicalize(root)?;
        let lock = RepoLockGuard::acquire(&canon_root)?;
        let jj_dir = canon_root.join(".gndli/jj");
        let wc_dir = canon_root.join(".gndli/wc");
        if jj_dir.exists() {
            return Err(vcs_err(format!(
                "project already initialized at `{}`",
                canon_root.display()
            )));
        }
        fs::create_dir_all(&jj_dir)?;
        fs::create_dir_all(&wc_dir)?;
        fs::create_dir_all(canon_root.join(".gndli/wal"))?;
        fs::create_dir_all(canon_root.join("blobs"))?;
        fs::create_dir_all(canon_root.join("targets"))?;

        let settings = build_user_settings(&identity)?;
        let signer = Signer::new(None, Vec::new());
        let backend_init: &BackendInitializer<'_> = &|st, store_path| {
            let git_dir = store_path.join("git");
            init_bare_git_dir(&git_dir)
                .map_err(|err| BackendInitError::new(io::Error::other(err.to_string())))?;
            let gs = st.git_backend_settings().map_err(BackendInitError::new)?;
            Ok(Box::new(GitBackend::init_external(
                &gs,
                store_path,
                Path::new("git"),
            )?))
        };

        let mut repo = block_on(ReadonlyRepo::init(
            &settings,
            &jj_dir,
            backend_init,
            signer,
            default_workspace_store_initializer(),
            default_op_store_initializer(),
            default_op_heads_store_initializer(),
            default_index_store_initializer(),
            default_submodule_store_initializer(),
        ))
        .map_err(|err| vcs_err(format!("ReadonlyRepo::init failed: {err}")))?;

        let wc_init = LocalWorkingCopy::init(
            repo.store().clone(),
            canon_root.clone(),
            wc_dir,
            repo.op_id().clone(),
            ws_name(),
            &settings,
        )
        .map_err(|err| vcs_err(format!("LocalWorkingCopy::init failed: {err}")))?;
        let mut wc: Box<dyn WorkingCopy> = Box::new(wc_init);

        let topo = SocTopology::new(project_name.into());
        let topo_toml = toml::to_string_pretty(&topo)
            .map_err(|err| vcs_err(format!("serialize soc_topology.toml: {err}")))?;
        atomic_write_file(&canon_root.join("soc_topology.toml"), topo_toml.as_bytes())?;

        let ignores = base_ignores(&canon_root)?;
        let mut locked =
            block_on(wc.start_mutation()).map_err(|err| vcs_err(format!("lock wc: {err}")))?;
        let (tree, _stats) = block_on(locked.snapshot(&snapshot_opts(ignores)))
            .map_err(|err| vcs_err(format!("initial snapshot: {err}")))?;
        let mut tx = repo.start_transaction();
        let root_id = repo.store().root_commit_id().clone();
        let initial = block_on(
            tx.repo_mut()
                .new_commit(vec![root_id], tree)
                .set_description("init: gondeli project")
                .write(),
        )
        .map_err(|err| vcs_err(format!("write initial commit: {err}")))?;
        tx.repo_mut()
            .set_wc_commit(ws_name(), initial.id().clone())
            .map_err(|err| vcs_err(format!("set_wc_commit: {err}")))?;
        tx.repo_mut().set_local_bookmark_target(
            RefName::new(DEFAULT_BOOKMARK),
            RefTarget::normal(initial.id().clone()),
        );
        repo = block_on(tx.commit("init gondeli project"))
            .map_err(|err| vcs_err(format!("commit initial tx: {err}")))?;
        wc = block_on(locked.finish(repo.op_id().clone()))
            .map_err(|err| vcs_err(format!("finish wc: {err}")))?;

        let this = Self {
            root: canon_root,
            settings,
            repo,
            wc: Some(wc),
        };
        let _stats = this.rebuild_index_locked(&lock)?;
        Ok(this)
    }

    /// Open an existing Gondeli `jj-lib` project rooted at `root`.
    pub fn open(root: &Path, identity: VcsIdentity) -> Result<Self, AgentError> {
        let canon_root = fs::canonicalize(root)?;
        let jj_dir = canon_root.join(".gndli/jj");
        let wc_dir = canon_root.join(".gndli/wc");
        if !jj_dir.is_dir() {
            return Err(vcs_err(format!(
                "no Gondeli jj project found at `{}`",
                canon_root.display()
            )));
        }
        let settings = build_user_settings(&identity)?;
        let factories = default_backend_factories();
        let loader = RepoLoader::init_from_file_system(&settings, &jj_dir, &factories)
            .map_err(|err| vcs_err(format!("RepoLoader::init_from_file_system: {err}")))?;
        let repo = block_on(loader.load_at_head(Some(ws_name_ref())))
            .map_err(|err| vcs_err(format!("load_at_head: {err}")))?;
        let wc = if wc_dir.join("checkout").is_file() {
            Some(Box::new(
                LocalWorkingCopy::load(repo.store().clone(), canon_root.clone(), wc_dir, &settings)
                    .map_err(|err| vcs_err(format!("LocalWorkingCopy::load: {err}")))?,
            ) as Box<dyn WorkingCopy>)
        } else {
            None
        };
        Ok(Self {
            root: canon_root,
            settings,
            repo,
            wc,
        })
    }

    pub(crate) fn lock_repo(&self) -> Result<RepoLockGuard, AgentError> {
        RepoLockGuard::acquire(&self.root)
    }

    pub(crate) fn lock_and_reload(&mut self) -> Result<RepoLockGuard, AgentError> {
        let lock = RepoLockGuard::acquire(&self.root)?;
        self.reload_backend()?;
        Ok(lock)
    }

    pub(crate) fn ensure_wc_ref(&mut self) -> Result<&dyn WorkingCopy, AgentError> {
        if self.wc.is_none() {
            let wc_dir = self.root.join(".gndli/wc");
            fs::create_dir_all(&wc_dir)?;
            let local_wc = LocalWorkingCopy::init(
                self.repo.store().clone(),
                self.root.clone(),
                wc_dir,
                self.repo.op_id().clone(),
                ws_name(),
                &self.settings,
            )
            .map_err(|err| vcs_err(format!("LocalWorkingCopy::init: {err}")))?;
            self.wc = Some(Box::new(local_wc));
        }
        self.wc
            .as_deref()
            .ok_or_else(|| vcs_err("working copy failed to initialize"))
    }

    pub(crate) fn set_wc(&mut self, wc: Box<dyn WorkingCopy>) {
        self.wc = Some(wc);
    }

    /// Return the canonical project root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the disposable `redb` cache handle.
    #[must_use]
    pub fn index_cache(&self) -> ProjectIndexCache {
        ProjectIndexCache::new(self.root.join(".gndli/index.redb"))
    }

    /// Rebuild `.gndli/index.redb` deterministically from the current tracked TOML shards.
    pub fn rebuild_index(&self) -> Result<IndexStats, AgentError> {
        let lock = self.lock_repo()?;
        self.rebuild_index_locked(&lock)
    }

    pub(crate) fn rebuild_index_locked(
        &self,
        _lock: &RepoLockGuard,
    ) -> Result<IndexStats, AgentError> {
        let head = self.head_commit_id().hex();
        self.index_cache().rebuild_from_root(&self.root, &head)
    }

    /// Load and validate `soc_topology.toml`.
    pub fn load_topology(&self) -> Result<SocTopology, AgentError> {
        let p = self.root.join("soc_topology.toml");
        if !p.is_file() {
            return Ok(SocTopology::new("gondeli"));
        }
        let bytes = read_file_bounded(&p, MAX_SHARD_BYTES)?;
        let text = core::str::from_utf8(&bytes)
            .map_err(|err| vcs_err(format!("non-UTF-8 soc_topology.toml: {err}")))?;
        let topo: SocTopology = toml::from_str(text)
            .map_err(|err| vcs_err(format!("invalid soc_topology.toml: {err}")))?;
        topo.validate()?;
        Ok(topo)
    }

    /// Validate and atomically save `soc_topology.toml`.
    pub fn save_topology(&self, topo: &SocTopology) -> Result<(), AgentError> {
        let _lock = self.lock_repo()?;
        topo.validate()?;
        let text = toml::to_string_pretty(topo)
            .map_err(|err| vcs_err(format!("serialize soc_topology.toml: {err}")))?;
        atomic_write_file(&self.root.join("soc_topology.toml"), text.as_bytes())
    }

    /// Path to `target_id`'s durable `FileWal` (`.gndli/wal/<target_id>.wal`).
    #[must_use]
    pub fn wal_path(&self, target_id: &TargetId) -> PathBuf {
        wal_path(&self.root, target_id)
    }

    fn conflicts_path(&self) -> PathBuf {
        self.root.join(".gndli/conflicts.toml")
    }

    /// Load unresolved [`SemanticConflict`] entries from `.gndli/conflicts.toml`.
    pub fn list_conflicts(&self) -> Result<Vec<SemanticConflict>, AgentError> {
        let p = self.conflicts_path();
        if !p.is_file() {
            return Ok(Vec::new());
        }
        let bytes = read_file_bounded(&p, MAX_SHARD_BYTES)?;
        let text = core::str::from_utf8(&bytes)
            .map_err(|err| vcs_err(format!("conflicts.toml UTF-8: {err}")))?;
        let store: ConflictStore =
            toml::from_str(text).map_err(|err| vcs_err(format!("conflicts.toml parse: {err}")))?;
        Ok(store.conflicts)
    }

    pub(crate) fn save_conflicts(
        &self,
        conflicts: &[SemanticConflict],
        _lock: &RepoLockGuard,
    ) -> Result<(), AgentError> {
        let p = self.conflicts_path();
        if conflicts.is_empty() {
            reject_symlink(&p, "remove")?;
            if p.is_file() {
                fs::remove_file(&p)?;
            }
            return Ok(());
        }
        let store = ConflictStore {
            conflicts: conflicts.to_vec(),
        };
        let text = toml::to_string_pretty(&store)
            .map_err(|err| vcs_err(format!("serialize conflicts.toml: {err}")))?;
        atomic_write_file(&p, text.as_bytes())
    }

    pub(crate) fn merge_and_save_conflicts(
        &self,
        incoming: &[SemanticConflict],
        lock: &RepoLockGuard,
    ) -> Result<Vec<SemanticConflict>, AgentError> {
        let existing = self.list_conflicts()?;
        if incoming.is_empty() {
            return Ok(existing);
        }
        let merged = merge_conflicts(existing, incoming);
        self.save_conflicts(&merged, lock)?;
        Ok(merged)
    }

    /// Current working-copy commit ID (`@`) encoded as lowercase hex.
    #[must_use]
    pub fn head_commit_hex(&self) -> String {
        self.head_commit_id().hex()
    }

    /// Resolve a revision string and return its [`VcsCommitInfo`].
    pub fn resolve_rev_info(&self, rev: &str) -> Result<VcsCommitInfo, AgentError> {
        let c = self.resolve_rev(rev)?;
        Ok(self.format_commit(&c))
    }
    /// Current working-copy commit ID (`@`), falling back to the root commit if unset.
    #[must_use]
    pub fn head_commit_id(&self) -> CommitId {
        self.repo
            .view()
            .get_wc_commit_id(ws_name_ref())
            .cloned()
            .unwrap_or_else(|| self.repo.store().root_commit_id().clone())
    }

    fn format_commit(&self, commit: &Commit) -> VcsCommitInfo {
        let cid = commit.id();
        let wc_id = self.head_commit_id();
        let mut bookmarks = Vec::new();
        for (name, target) in self.repo.view().local_bookmarks() {
            if target.as_normal() == Some(cid) {
                bookmarks.push(name.as_str().to_owned());
            }
        }
        bookmarks.sort();
        VcsCommitInfo {
            commit_id: cid.hex(),
            change_id: commit.change_id().reverse_hex(),
            parents: commit.parent_ids().iter().map(ObjectId::hex).collect(),
            description: commit.description().to_owned(),
            author: commit.author().name.clone(),
            bookmarks,
            is_working_copy: cid == &wc_id,
        }
    }

    /// Strictly enforce **`WAL -> TOML -> jj`** commit ordering for `target_id`.
    ///
    /// 1. Writes a durable, `sync_data()`'d checkpoint snapshot + `FileWal` frame in `.gndli/wal/`.
    /// 2. Atomically exports TOML shards + `manifest.toml` + `type_uids.toml` (and optional CAS blob).
    /// 3. Snapshots the tracked TOML files into a new `jj-lib` commit, advances `main` when
    ///    `main` pointed at `@`, updates `.gndli/wal_state.toml`, clears the pending snapshot,
    ///    and refreshes `.gndli/index.redb`.
    pub fn commit_target(
        &mut self,
        target_id: &TargetId,
        db: &ProgramDb,
        raw_blob: Option<&[u8]>,
        message: &str,
    ) -> Result<VcsCommitInfo, AgentError> {
        let view = db.view();
        self.commit_view(target_id, &view, raw_blob, message)
    }

    /// Strictly enforce **`WAL -> TOML -> jj`** commit ordering for a [`ProgramView`] (preserving
    /// all spaces, segments, types, functions, symbols, annotations, relocations, and edges).
    pub fn commit_view(
        &mut self,
        target_id: &TargetId,
        view: &ProgramView,
        raw_blob: Option<&[u8]>,
        message: &str,
    ) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        let ts_ms = now_unix_ms();
        let wal_seq = append_wal_checkpoint(&self.root, target_id, view.snapshot())?;
        let _manifest = export_program_to_dir(&self.root, target_id, view, raw_blob, ts_ms)?;
        let info = self.snapshot_commit_locked(message, &lock)?;

        let mut wst = load_wal_state(&self.root)?;
        let _prev = wst.targets.insert(
            target_id.as_str().to_owned(),
            WalTargetCursor {
                arch: Some(view.arch()),
                endian: Some(view.endian()),
                last_wal_seq: wal_seq,
                last_jj_commit: info.commit_id.clone(),
            },
        );
        save_wal_state(&self.root, &wst)?;
        remove_pending_snap(&self.root, target_id.as_str())?;
        Ok(info)
    }

    /// Write ONLY Step 1 (WAL) to `.gndli/wal/<target_id>.wal` — useful for durable buffering and
    /// crash-recovery tests simulating a crash between WAL and TOML.
    pub fn write_wal_only(&self, target_id: &TargetId, db: &ProgramDb) -> Result<u64, AgentError> {
        let _lock = self.lock_repo()?;
        append_wal_checkpoint(&self.root, target_id, db.view().snapshot())
    }

    /// Replay any committed WAL checkpoints whose `seq` exceeds `.gndli/wal_state.toml` (recovering
    /// from a crash between `WAL` and `TOML`, between `TOML` and `jj`, or trimming an interrupted
    /// trailing WAL frame).
    pub fn recover_from_wal(&mut self) -> Result<RecoveryReport, AgentError> {
        let lock = self.lock_and_reload()?;
        let mut staged = stage_wal_recovery(&self.root)?;
        if staged.recovered.is_empty() {
            return Ok(RecoveryReport {
                recovered_targets: Vec::new(),
                truncated_wal_targets: staged.truncated_wal_targets,
                duplicate_type_ids_repaired: staged.duplicate_type_ids_repaired,
                commit_id: None,
            });
        }
        let head = self.resolve_rev("@")?;
        let head_files = self.read_commit_files(&head)?;
        let disk_files = read_tracked_tree(&self.root)?;
        let commit_id = if head_files == disk_files {
            head.id().hex()
        } else {
            let msg = format!("recover(wal): replayed {}", staged.recovered.join(", "));
            self.snapshot_commit_locked(&msg, &lock)?.commit_id
        };
        for stem in &staged.recovered {
            if let Some(c) = staged.wal_state.targets.get_mut(stem) {
                c.last_jj_commit = commit_id.clone();
            }
        }
        save_wal_state(&self.root, &staged.wal_state)?;
        for stem in &staged.recovered {
            remove_pending_snap(&self.root, stem)?;
        }
        Ok(RecoveryReport {
            recovered_targets: staged.recovered,
            truncated_wal_targets: staged.truncated_wal_targets,
            duplicate_type_ids_repaired: staged.duplicate_type_ids_repaired,
            commit_id: Some(commit_id),
        })
    }

    /// Snapshot the current on-disk tracked TOML files into a new child commit of `@`.
    pub fn snapshot_commit(&mut self, message: &str) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        self.snapshot_commit_locked(message, &lock)
    }

    fn snapshot_commit_locked(
        &mut self,
        message: &str,
        lock: &RepoLockGuard,
    ) -> Result<VcsCommitInfo, AgentError> {
        let ignores = base_ignores(&self.root)?;
        let mut locked = block_on(self.ensure_wc_ref()?.start_mutation())
            .map_err(|err| vcs_err(format!("lock wc: {err}")))?;
        let (tree, _stats) = block_on(locked.snapshot(&snapshot_opts(ignores)))
            .map_err(|err| vcs_err(format!("snapshot wc: {err}")))?;
        let parent_id = self.head_commit_id();
        let main_ref = RefName::new(DEFAULT_BOOKMARK);
        let main_was_head =
            self.repo.view().get_local_bookmark(main_ref).as_normal() == Some(&parent_id);

        let mut tx = self.repo.start_transaction();
        let commit = block_on(
            tx.repo_mut()
                .new_commit(vec![parent_id], tree)
                .set_description(message)
                .write(),
        )
        .map_err(|err| vcs_err(format!("write commit: {err}")))?;
        tx.repo_mut()
            .set_wc_commit(ws_name(), commit.id().clone())
            .map_err(|err| vcs_err(format!("set_wc_commit: {err}")))?;
        if main_was_head {
            tx.repo_mut()
                .set_local_bookmark_target(main_ref, RefTarget::normal(commit.id().clone()));
        }
        self.repo = block_on(tx.commit(format!("commit: {message}")))
            .map_err(|err| vcs_err(format!("commit tx: {err}")))?;
        self.wc = Some(
            block_on(locked.finish(self.repo.op_id().clone()))
                .map_err(|err| vcs_err(format!("finish wc: {err}")))?,
        );
        let _stats = self.rebuild_index_locked(lock)?;
        Ok(self.format_commit(&commit))
    }

    /// Resolve a revision string (`"@"`, `"@-"`, bookmark name, `bookmark@remote`, commit ID
    /// hex prefix, or change ID reverse-hex prefix) to a [`Commit`].
    pub fn resolve_rev(&self, rev: &str) -> Result<Commit, AgentError> {
        let trimmed = rev.trim();
        let store = self.repo.store();
        if trimmed == "@" {
            return store
                .get_commit(&self.head_commit_id())
                .map_err(|err| vcs_err(format!("load @: {err}")));
        }
        if trimmed == "@-" {
            let head = store
                .get_commit(&self.head_commit_id())
                .map_err(|err| vcs_err(format!("load @: {err}")))?;
            let pid = head
                .parent_ids()
                .first()
                .ok_or_else(|| vcs_err("@ has no parent commit"))?;
            return store
                .get_commit(pid)
                .map_err(|err| vcs_err(format!("load @-: {err}")));
        }
        if let Some((bname, rname)) = trimmed.split_once('@')
            && !bname.is_empty()
            && !rname.is_empty()
        {
            let sym = RemoteRefSymbol {
                name: RefName::new(bname),
                remote: RemoteName::new(rname),
            };
            let target = &self.repo.view().get_remote_bookmark(sym).target;
            if let Some(id) = target.as_normal() {
                return store
                    .get_commit(id)
                    .map_err(|err| vcs_err(format!("load remote bookmark `{trimmed}`: {err}")));
            }
            if !target.is_resolved() {
                let sides = collect_conflict_sides(target);
                return Err(vcs_err(format!(
                    "remote bookmark `{trimmed}` is conflicted (sides: {}); specify a commit ID or resolve the conflict",
                    sides.join(", ")
                )));
            }
        }
        let local_target = self.repo.view().get_local_bookmark(RefName::new(trimmed));
        if let Some(id) = local_target.as_normal() {
            return store
                .get_commit(id)
                .map_err(|err| vcs_err(format!("load bookmark `{trimmed}`: {err}")));
        }
        if !local_target.is_resolved() {
            let sides = collect_conflict_sides(local_target);
            return Err(vcs_err(format!(
                "bookmark `{trimmed}` is conflicted (sides: {}); merge the sides or run `branch set {trimmed} <commit>`",
                sides.join(", ")
            )));
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.len() >= 4 {
            let mut hits = Vec::new();
            for c in self.all_reachable_commits(4_096)? {
                if c.id().hex().starts_with(&lower)
                    || c.change_id().reverse_hex().starts_with(&lower)
                {
                    hits.push(c);
                }
            }
            if hits.len() == 1 {
                return Ok(hits.remove(0));
            }
            if hits.len() > 1 {
                return Err(vcs_err(format!("ambiguous revision prefix `{trimmed}`")));
            }
        }
        Err(vcs_err(format!("revision `{trimmed}` not found")))
    }

    fn all_reachable_commits(&self, limit: usize) -> Result<Vec<Commit>, AgentError> {
        let store = self.repo.store();
        let root_id = store.root_commit_id();
        let mut queue: VecDeque<CommitId> = VecDeque::new();
        let mut seen: BTreeSet<CommitId> = BTreeSet::new();
        let mut seeds: Vec<CommitId> = self.repo.view().heads().iter().cloned().collect();
        seeds.push(self.head_commit_id());
        seeds.sort();
        for id in seeds {
            if seen.insert(id.clone()) {
                queue.push_back(id);
            }
        }
        let mut out = Vec::new();
        while let Some(id) = queue.pop_front() {
            if &id == root_id || out.len() >= limit {
                continue;
            }
            let c = store
                .get_commit(&id)
                .map_err(|err| vcs_err(format!("get_commit: {err}")))?;
            for pid in c.parent_ids() {
                if seen.insert(pid.clone()) {
                    queue.push_back(pid.clone());
                }
            }
            out.push(c);
        }
        Ok(out)
    }

    /// Return commit log up to `limit` entries starting from all visible heads (newest first).
    pub fn log(&self, limit: usize) -> Result<Vec<VcsCommitInfo>, AgentError> {
        let mut commits = self.all_reachable_commits(limit.clamp(1, 4_096))?;
        commits.sort_by(|a, b| {
            b.committer()
                .timestamp
                .timestamp
                .cmp(&a.committer().timestamp.timestamp)
                .then_with(|| b.id().cmp(a.id()))
        });
        commits.truncate(limit);
        Ok(commits.iter().map(|c| self.format_commit(c)).collect())
    }

    /// Read the tracked files (`soc_topology.toml` and `targets/**/*.toml`) of `rev` directly
    /// from the `jj-lib` object store in memory (zero filesystem writes; safe on read-only
    /// mounts and under `--secure`).
    pub fn read_tree_files(&self, rev: &str) -> Result<ShardTree, AgentError> {
        let commit = self.resolve_rev(rev)?;
        self.read_commit_files(&commit)
    }

    pub(crate) fn read_commit_files(&self, commit: &Commit) -> Result<ShardTree, AgentError> {
        let store = self.repo.store();
        let merged_tree = commit.tree();
        if let Some(root_tree_id) = merged_tree.tree_ids().as_resolved() {
            read_single_tree_files(store, root_tree_id)
        } else {
            Err(describe_tree_conflict(
                store,
                commit,
                merged_tree.tree_ids(),
            ))
        }
    }

    /// Materialize an arbitrary [`ShardTree`] into an exclusively created private ephemeral
    /// working copy and snapshot it into a `jj-lib` [`MergedTree`] without mutating `self.root`
    /// or `self.wc`.
    pub fn snapshot_shard_tree(&self, tree: &ShardTree) -> Result<MergedTree, AgentError> {
        let base_tmp = create_dir_exclusive(&self.root.join(".gndli"), "tmp-snap")?;
        let _guard = TempPathGuard::dir(base_tmp.clone());
        let wc_root = create_dir_exclusive(&base_tmp, "root")?;
        let wc_state = create_dir_exclusive(&base_tmp, "state")?;
        let mut created_dirs: BTreeSet<PathBuf> = BTreeSet::new();
        for (rel, bytes) in tree {
            if !is_safe_rel_path(rel) {
                return Err(vcs_err(format!("unsafe tracked path `{rel}`")));
            }
            let dest = wc_root.join(rel);
            if let Some(parent) = dest.parent()
                && created_dirs.insert(parent.to_path_buf())
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&dest, bytes)?;
        }
        let tmp_wc = LocalWorkingCopy::init(
            self.repo.store().clone(),
            wc_root.clone(),
            wc_state,
            self.repo.op_id().clone(),
            WorkspaceNameBuf::from("tmp-snap"),
            &self.settings,
        )
        .map_err(|err| vcs_err(format!("init temp snap wc: {err}")))?;
        let ignores = base_ignores(&wc_root)?;
        let mut locked = block_on(tmp_wc.start_mutation())
            .map_err(|err| vcs_err(format!("lock temp snap wc: {err}")))?;
        let (merged, _stats) = block_on(locked.snapshot(&snapshot_opts(ignores)))
            .map_err(|err| vcs_err(format!("snapshot temp wc: {err}")))?;
        let _done = block_on(locked.finish(self.repo.op_id().clone()))
            .map_err(|err| vcs_err(format!("finish temp snap wc: {err}")))?;
        Ok(merged)
    }

    /// Return current repository status.
    pub fn status(&self) -> Result<VcsStatus, AgentError> {
        let head = self.resolve_rev("@")?;
        let head_files = self.read_commit_files(&head)?;
        let disk_files = read_tracked_tree(&self.root)?;
        let d = diff_shard_trees(&head_files, &disk_files)?;
        let dirty = d.added_files.len() + d.removed_files.len() + d.modified_files.len();
        let conflicts = self.list_conflicts()?;
        let mut targets = Vec::new();
        let tdir = self.root.join("targets");
        if tdir.is_dir() {
            for e in fs::read_dir(&tdir)? {
                let e = e?;
                if e.file_type()?.is_dir()
                    && let Some(name) = e.file_name().to_str()
                {
                    targets.push(name.to_owned());
                }
            }
            targets.sort();
        }
        Ok(VcsStatus {
            root: self.root.display().to_string(),
            head_commit: head.id().hex(),
            head_change: head.change_id().reverse_hex(),
            op_id: self.repo.op_id().hex(),
            dirty_files: dirty,
            unresolved_conflicts: conflicts.len(),
            targets,
        })
    }

    /// Create a new anonymous child commit based on `base_rev` (default `"@"`) and check it out.
    pub fn new_change(
        &mut self,
        base_rev: Option<&str>,
        message: &str,
    ) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        let parent = self.resolve_rev(base_rev.unwrap_or("@"))?;
        let mut tx = self.repo.start_transaction();
        let child = block_on(
            tx.repo_mut()
                .new_commit(vec![parent.id().clone()], parent.tree())
                .set_description(message)
                .write(),
        )
        .map_err(|err| vcs_err(format!("new_change write: {err}")))?;
        self.checkout_commit_in_tx(tx, child, &format!("new change: {message}"), &lock)
    }

    /// Create a detached sibling commit directly from `tree` with parent `parent_rev` and attach
    /// `bookmark` without disturbing the current working copy `@` (used by `ws_relay` to park
    /// conflicting live analyst edits cleanly instead of discarding them).
    pub fn create_commit_from_tree(
        &mut self,
        parent_rev: &str,
        tree: &ShardTree,
        message: &str,
        bookmark: Option<&str>,
    ) -> Result<VcsCommitInfo, AgentError> {
        let _lock = self.lock_and_reload()?;
        if let Some(bm) = bookmark
            && !is_valid_bookmark_name(bm)
        {
            return Err(vcs_err(format!("invalid bookmark name `{bm}`")));
        }
        let parent = self.resolve_rev(parent_rev)?;
        let jj_tree = self.snapshot_shard_tree(tree)?;
        let mut tx = self.repo.start_transaction();
        let commit = block_on(
            tx.repo_mut()
                .new_commit(vec![parent.id().clone()], jj_tree)
                .set_description(message)
                .write(),
        )
        .map_err(|err| vcs_err(format!("create_commit_from_tree write: {err}")))?;
        if let Some(bm) = bookmark {
            tx.repo_mut().set_local_bookmark_target(
                RefName::new(bm),
                RefTarget::normal(commit.id().clone()),
            );
        }
        self.repo = block_on(tx.commit(format!("park commit: {message}")))
            .map_err(|err| vcs_err(format!("create_commit_from_tree commit: {err}")))?;
        Ok(self.format_commit(&commit))
    }

    /// Check out `rev` into the working copy and update `@` (and `.gndli/index.redb`).
    pub fn checkout(&mut self, rev: &str) -> Result<VcsCommitInfo, AgentError> {
        let lock = self.lock_and_reload()?;
        let commit = self.resolve_rev(rev)?;
        let tx = self.repo.start_transaction();
        self.checkout_commit_in_tx(tx, commit, &format!("checkout {rev}"), &lock)
    }

    pub(crate) fn checkout_commit_in_tx(
        &mut self,
        mut tx: Transaction,
        commit: Commit,
        op_desc: &str,
        lock: &RepoLockGuard,
    ) -> Result<VcsCommitInfo, AgentError> {
        tx.repo_mut()
            .set_wc_commit(ws_name(), commit.id().clone())
            .map_err(|err| vcs_err(format!("set_wc_commit: {err}")))?;
        let mut locked = block_on(self.ensure_wc_ref()?.start_mutation())
            .map_err(|err| vcs_err(format!("lock wc: {err}")))?;
        let _st = block_on(locked.check_out(&commit))
            .map_err(|err| vcs_err(format!("check_out: {err}")))?;
        self.repo =
            block_on(tx.commit(op_desc)).map_err(|err| vcs_err(format!("commit tx: {err}")))?;
        self.wc = Some(
            block_on(locked.finish(self.repo.op_id().clone()))
                .map_err(|err| vcs_err(format!("finish wc: {err}")))?,
        );
        let _stats = self.rebuild_index_locked(lock)?;
        Ok(self.format_commit(&commit))
    }

    /// Create or move a local bookmark `name` to `rev` (default `"@"`).
    pub fn set_bookmark(&mut self, name: &str, rev: Option<&str>) -> Result<(), AgentError> {
        let _lock = self.lock_and_reload()?;
        if !is_valid_bookmark_name(name) {
            return Err(vcs_err(format!("invalid bookmark name `{name}`")));
        }
        let target = self.resolve_rev(rev.unwrap_or("@"))?;
        let mut tx = self.repo.start_transaction();
        tx.repo_mut()
            .set_local_bookmark_target(RefName::new(name), RefTarget::normal(target.id().clone()));
        self.repo = block_on(tx.commit(format!("bookmark set {name}")))
            .map_err(|err| vcs_err(format!("set_bookmark commit: {err}")))?;
        Ok(())
    }

    /// Delete a local bookmark `name`.
    pub fn delete_bookmark(&mut self, name: &str) -> Result<(), AgentError> {
        let _lock = self.lock_and_reload()?;
        let mut tx = self.repo.start_transaction();
        tx.repo_mut()
            .set_local_bookmark_target(RefName::new(name), RefTarget::absent());
        self.repo = block_on(tx.commit(format!("bookmark delete {name}")))
            .map_err(|err| vcs_err(format!("delete_bookmark commit: {err}")))?;
        Ok(())
    }

    /// List all local and remote-tracking bookmarks.
    #[must_use]
    pub fn list_bookmarks(&self) -> Vec<BookmarkInfo> {
        let mut out = Vec::new();
        for (name, target) in self.repo.view().local_bookmarks() {
            let conflicted = !target.is_resolved();
            out.push(BookmarkInfo {
                name: name.as_str().to_owned(),
                remote: None,
                commit_id: target.as_normal().map_or_else(String::new, ObjectId::hex),
                conflicted,
                conflict_sides: if conflicted {
                    collect_conflict_sides(target)
                } else {
                    Vec::new()
                },
            });
        }
        for (sym, rref) in self.repo.view().all_remote_bookmarks() {
            if sym.remote == RemoteName::new("git") {
                continue;
            }
            let conflicted = !rref.target.is_resolved();
            out.push(BookmarkInfo {
                name: sym.name.as_str().to_owned(),
                remote: Some(sym.remote.as_str().to_owned()),
                commit_id: rref
                    .target
                    .as_normal()
                    .map_or_else(String::new, ObjectId::hex),
                conflicted,
                conflict_sides: if conflicted {
                    collect_conflict_sides(&rref.target)
                } else {
                    Vec::new()
                },
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.remote.cmp(&b.remote)));
        out
    }

    fn reload_backend(&mut self) -> Result<(), AgentError> {
        let jj_dir = self.root.join(".gndli/jj");
        let wc_dir = self.root.join(".gndli/wc");
        let factories = default_backend_factories();
        let loader = RepoLoader::init_from_file_system(&self.settings, &jj_dir, &factories)
            .map_err(|err| vcs_err(format!("reload RepoLoader: {err}")))?;
        self.repo = block_on(loader.load_at_head(Some(ws_name_ref())))
            .map_err(|err| vcs_err(format!("reload load_at_head: {err}")))?;
        self.wc = if wc_dir.join("checkout").is_file() {
            Some(Box::new(
                LocalWorkingCopy::load(
                    self.repo.store().clone(),
                    self.root.clone(),
                    wc_dir,
                    &self.settings,
                )
                .map_err(|err| vcs_err(format!("reload LocalWorkingCopy: {err}")))?,
            ) as Box<dyn WorkingCopy>)
        } else {
            None
        };
        Ok(())
    }

    /// Register a Git remote (e.g., `"origin"`, `"/path/to/remote.git"`) and reload the Git
    /// backend so `push`/`fetch` observe the newly written remote config immediately.
    pub fn add_remote(&mut self, name: &str, url: &str) -> Result<(), AgentError> {
        let _lock = self.lock_and_reload()?;
        self.repo = remote::add_remote(&self.repo, name, url)?;
        self.reload_backend()
    }

    /// Push local bookmark `bookmark` to Git `remote` via `jj_lib::git::push_refs`.
    pub fn push(&mut self, remote_name: &str, bookmark: &str) -> Result<(), AgentError> {
        let _lock = self.lock_and_reload()?;
        self.repo = remote::push(&self.repo, &self.settings, remote_name, bookmark)?;
        Ok(())
    }

    /// Fetch all bookmarks from Git `remote` via `jj_lib::git::GitFetch` and import refs.
    /// Returns the number of remote-tracking bookmark updates imported.
    pub fn fetch(&mut self, remote_name: &str) -> Result<usize, AgentError> {
        let _lock = self.lock_and_reload()?;
        let (next, updated) = remote::fetch(&self.repo, &self.settings, remote_name)?;
        self.repo = next;
        Ok(updated)
    }

    /// Run full integrity verification over `soc_topology.toml`, CAS blobs, target manifests,
    /// shards (including dangling type/signature UIDs), WAL state, and unresolved conflicts.
    pub fn check_project(&self) -> Result<ProjectCheckReport, AgentError> {
        run_check_project(self)
    }

    /// Convenience helper importing `target_id` from the active on-disk shards.
    pub fn load_target_db(
        &self,
        target_id: &TargetId,
    ) -> Result<(ProgramDb, TargetManifest), AgentError> {
        import_dir_to_program(&self.root, target_id)
    }
}

fn collect_conflict_sides(target: &RefTarget) -> Vec<String> {
    let mut sides: Vec<String> = target.present_adds().map(ObjectId::hex).collect();
    sides.sort();
    sides.dedup();
    sides
}
