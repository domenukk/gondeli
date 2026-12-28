// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-session [`AgentWorkspace`] manager (re-exported from [`crate::session`] and [`crate`]).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::AnalysisPolicy;

use crate::error::AgentError;
use crate::sandbox::SandboxMode;
use crate::session::{DEFAULT_SESSION_ID, ProjectSession};

/// Manages multiple named [`ProjectSession`]s with a designated active session.
#[derive(Debug)]
pub struct AgentWorkspace {
    sessions: BTreeMap<String, Arc<ProjectSession>>,
    active: String,
    default_sleigh_dir: Option<PathBuf>,
    default_cache_dir: Option<PathBuf>,
    project_dir: Option<PathBuf>,
    sandbox_mode: SandboxMode,
    analysis_policy: AnalysisPolicy,
}

/// Multi-binary workspace facade alias over [`AgentWorkspace`].
pub type WorkspaceSession = AgentWorkspace;

impl Default for AgentWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentWorkspace {
    /// Create a workspace pre-populated with a single `"default"` session.
    #[must_use]
    pub fn new() -> Self {
        Self::with_paths(None, None)
    }

    /// Create a workspace whose sessions inherit optional `sleigh_dir` and `cache_dir` paths.
    #[must_use]
    pub fn with_paths(sleigh_dir: Option<PathBuf>, cache_dir: Option<PathBuf>) -> Self {
        let mut sessions = BTreeMap::new();
        let default_sess = Arc::new(ProjectSession::with_paths(
            sleigh_dir.clone(),
            cache_dir.clone(),
        ));
        let _prev = sessions.insert(DEFAULT_SESSION_ID.to_string(), default_sess);
        Self {
            sessions,
            active: DEFAULT_SESSION_ID.to_string(),
            default_sleigh_dir: sleigh_dir,
            default_cache_dir: cache_dir,
            project_dir: None,
            sandbox_mode: SandboxMode::Standard,
            analysis_policy: AnalysisPolicy::default(),
        }
    }

    /// Wrap an existing [`ProjectSession`] as the `"default"` session of a new workspace.
    ///
    /// Inherits the session's [`SandboxMode`] (failing closed to [`SandboxMode::Secure`] if
    /// the session lock is poisoned) so newly created sibling sessions cannot silently downgrade.
    #[must_use]
    pub fn from_session(session: Arc<ProjectSession>) -> Self {
        let sandbox_mode = session.sandbox_mode().unwrap_or(SandboxMode::Secure);
        let analysis_policy = session
            .analysis_policy()
            .unwrap_or_else(|_| AnalysisPolicy::no_decompile());
        let mut sessions = BTreeMap::new();
        let _prev = sessions.insert(DEFAULT_SESSION_ID.to_string(), session);
        Self {
            sessions,
            active: DEFAULT_SESSION_ID.to_string(),
            default_sleigh_dir: None,
            default_cache_dir: None,
            project_dir: None,
            sandbox_mode,
            analysis_policy,
        }
    }

    /// Associate an optional `jj-lib` Gondeli project root directory with this workspace.
    #[must_use]
    pub fn with_project_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.project_dir = dir;
        self
    }

    /// Set or clear the associated `jj-lib` Gondeli project root directory.
    pub fn set_project_dir(&mut self, dir: Option<PathBuf>) {
        self.project_dir = dir;
    }

    /// Return the associated `jj-lib` Gondeli project root directory, if configured.
    #[must_use]
    pub fn project_dir(&self) -> Option<&std::path::Path> {
        self.project_dir.as_deref()
    }

    /// Return the currently active session ID.
    #[must_use]
    pub fn active_id(&self) -> &str {
        &self.active
    }

    /// Return the active [`ProjectSession`].
    #[must_use]
    pub fn active_session(&self) -> Arc<ProjectSession> {
        Arc::clone(
            self.sessions
                .get(&self.active)
                .expect("workspace always contains its active session"),
        )
    }

    /// Look up a session by ID.
    #[must_use]
    pub fn get_session(&self, id: &str) -> Option<Arc<ProjectSession>> {
        self.sessions.get(id).cloned()
    }

    /// Create a new named session (or error if `id` is empty or already exists).
    pub fn create_session(
        &mut self,
        id: impl Into<String>,
    ) -> Result<Arc<ProjectSession>, AgentError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "session id must not be empty".to_string(),
            ));
        }
        if self.sessions.contains_key(&id) {
            return Err(AgentError::InvalidArgument(format!(
                "session `{id}` already exists"
            )));
        }
        let sess = Arc::new(ProjectSession::with_paths(
            self.default_sleigh_dir.clone(),
            self.default_cache_dir.clone(),
        ));
        sess.set_sandbox_mode(self.sandbox_mode)?;
        sess.set_analysis_policy(self.analysis_policy)?;
        let _prev = self.sessions.insert(id, Arc::clone(&sess));
        Ok(sess)
    }

    /// Switch the active session to `id`.
    pub fn set_active(&mut self, id: &str) -> Result<(), AgentError> {
        if !self.sessions.contains_key(id) {
            return Err(AgentError::NotFound {
                kind: "session",
                id: id.to_string(),
            });
        }
        if id != self.active {
            let active_sess = self.active_session();
            let _guard = active_sess.lock()?;
            active_sess.in_flight.ensure_idle("switch active program")?;
        }
        self.active = id.to_string();
        Ok(())
    }

    /// Remove a named session (refusing to remove the currently active session).
    pub fn remove_session(&mut self, id: &str) -> Result<(), AgentError> {
        if id == self.active {
            return Err(AgentError::InvalidArgument(
                "cannot remove the active session".to_string(),
            ));
        }
        if let Some(sess) = self.sessions.get(id).cloned() {
            let _guard = sess.lock()?;
            sess.in_flight.ensure_idle("remove session")?;
            let _removed = self.sessions.remove(id);
            return Ok(());
        }
        Err(AgentError::NotFound {
            kind: "session",
            id: id.to_string(),
        })
    }

    /// Return sorted session IDs.
    #[must_use]
    pub fn list_sessions(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }

    /// Borrow the underlying deterministic session map.
    #[must_use]
    pub const fn sessions(&self) -> &BTreeMap<String, Arc<ProjectSession>> {
        &self.sessions
    }

    /// Return the number of registered sessions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    /// Return `true` when the workspace contains no sessions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// Insert an existing [`ProjectSession`] under `id`.
    pub fn insert_session(
        &mut self,
        id: impl Into<String>,
        session: Arc<ProjectSession>,
    ) -> Result<(), AgentError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "session id must not be empty".to_string(),
            ));
        }
        if self.sessions.contains_key(&id) {
            return Err(AgentError::InvalidArgument(format!(
                "session `{id}` already exists"
            )));
        }
        if self.sandbox_mode.is_secure() {
            session.set_sandbox_mode(SandboxMode::Secure)?;
        }
        let combined =
            crate::sandbox::strict_meet_policy(self.analysis_policy, session.analysis_policy()?);
        session.set_analysis_policy(combined)?;
        let _prev = self.sessions.insert(id, session);
        Ok(())
    }

    /// Monotonically apply `mode` to all existing and future sessions in this workspace
    /// (never downgrades [`SandboxMode::Secure`] back to [`SandboxMode::Standard`]).
    pub fn set_sandbox_mode(&mut self, mode: SandboxMode) {
        self.sandbox_mode = crate::sandbox::strict_meet_sandbox(self.sandbox_mode, mode);
        if self.sandbox_mode.is_secure() {
            for sess in self.sessions.values() {
                if let Err(err) = sess.set_sandbox_mode(SandboxMode::Secure) {
                    debug_assert!(false, "failed to propagate sandbox mode: {err}");
                }
            }
        }
    }

    /// Return the workspace's configured [`SandboxMode`].
    #[must_use]
    pub const fn sandbox_mode(&self) -> SandboxMode {
        self.sandbox_mode
    }

    pub(crate) fn set_analysis_policy_inner(&mut self, policy: AnalysisPolicy) {
        self.analysis_policy = crate::sandbox::strict_meet_policy(self.analysis_policy, policy);
        for sess in self.sessions.values() {
            let cur = sess
                .analysis_policy()
                .unwrap_or_else(|_| AnalysisPolicy::no_decompile());
            let meet = crate::sandbox::strict_meet_policy(cur, self.analysis_policy);
            if let Err(err) = sess.set_analysis_policy(meet) {
                debug_assert!(false, "failed to propagate analysis policy: {err}");
            }
        }
    }

    /// Return the workspace's configured [`AnalysisPolicy`].
    #[must_use]
    pub const fn analysis_policy(&self) -> AnalysisPolicy {
        self.analysis_policy
    }
}
