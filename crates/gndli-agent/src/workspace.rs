//! Multi-target SoC workspace facade wrapping [`SocTopology`], [`TargetId`]-keyed
//! [`ProjectSession`]s, [`AgentWorkspace`] interop, and optional embedded `jj-lib` VCS storage.
//!
//! Keeps the legacy `pub type WorkspaceSession = AgentWorkspace` alias in `session.rs`
//! completely untouched for backwards compatibility.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
use std::path::Path;
use std::sync::Arc;

use gndli_core::{AnalysisPolicy, GlobalTargetAddr, SocTargetNode, SocTopology, TargetId};

use crate::error::AgentError;
use crate::sandbox::SandboxMode;
use crate::session::{AgentWorkspace, ProjectSession};
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
use crate::vcs::{JjProjectRepo, VcsIdentity};

/// Multi-binary SoC workspace managing [`TargetId`]-keyed [`ProjectSession`]s alongside a
/// validated [`SocTopology`] and an optional non-colocated [`JjProjectRepo`] (with `vcs-jj`).
pub struct SocWorkspace {
    topology: SocTopology,
    sessions: BTreeMap<TargetId, Arc<ProjectSession>>,
    active: Option<TargetId>,
    policy: AnalysisPolicy,
    sandbox: SandboxMode,
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    repo: Option<JjProjectRepo>,
}

impl SocWorkspace {
    /// Create a fresh in-memory [`SocWorkspace`] for `topology` (validating it immediately).
    pub fn new(topology: SocTopology) -> Result<Self, AgentError> {
        topology.validate()?;
        Ok(Self {
            topology,
            sessions: BTreeMap::new(),
            active: None,
            policy: AnalysisPolicy::new(),
            sandbox: SandboxMode::Standard,
            #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
            repo: None,
        })
    }

    /// Initialize a new `jj-lib`-backed [`SocWorkspace`] at `root`.
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    pub fn init_jj(
        root: impl AsRef<Path>,
        name: impl Into<String>,
        identity: VcsIdentity,
    ) -> Result<Self, AgentError> {
        let repo = JjProjectRepo::init(root.as_ref(), name.into(), identity)?;
        let topology = repo.load_topology()?;
        Ok(Self {
            topology,
            sessions: BTreeMap::new(),
            active: None,
            policy: AnalysisPolicy::new(),
            sandbox: SandboxMode::Standard,
            repo: Some(repo),
        })
    }

    /// Open an existing `jj-lib`-backed [`SocWorkspace`] at `root` and run WAL crash recovery.
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    pub fn open_jj(root: impl AsRef<Path>, identity: VcsIdentity) -> Result<Self, AgentError> {
        let mut repo = JjProjectRepo::open(root.as_ref(), identity)?;
        let _rec = repo.recover_from_wal()?;
        let topology = repo.load_topology()?;
        Ok(Self {
            topology,
            sessions: BTreeMap::new(),
            active: None,
            policy: AnalysisPolicy::new(),
            sandbox: SandboxMode::Standard,
            repo: Some(repo),
        })
    }

    /// Borrow the validated [`SocTopology`].
    #[must_use]
    pub const fn topology(&self) -> &SocTopology {
        &self.topology
    }

    /// Monotonically tighten the active [`AnalysisPolicy`] across all attached sessions.
    pub fn set_analysis_policy(&mut self, next: AnalysisPolicy) -> Result<(), AgentError> {
        self.policy = self.policy.merge(next)?;
        for sess in self.sessions.values() {
            sess.set_analysis_policy(self.policy)?;
        }
        Ok(())
    }

    /// Return the active [`AnalysisPolicy`].
    #[must_use]
    pub const fn analysis_policy(&self) -> AnalysisPolicy {
        self.policy
    }

    /// Monotonically tighten the active [`SandboxMode`] across all attached sessions.
    pub fn set_sandbox_mode(&mut self, next: SandboxMode) -> Result<(), AgentError> {
        self.sandbox = self.sandbox.merge(next).map_err(|msg| {
            AgentError::InvalidArgument(format!("{}{msg}", crate::error::SANDBOX_VIOLATION_PREFIX))
        })?;
        if self.sandbox.is_secure() {
            for sess in self.sessions.values() {
                sess.set_sandbox_mode(SandboxMode::Secure)?;
            }
        }
        Ok(())
    }

    /// Register a [`SocTargetNode`] and attach its [`ProjectSession`], propagating active policy
    /// and sandbox restrictions without downgrading an already-secure session.
    pub fn register_target(
        &mut self,
        node: SocTargetNode,
        session: Arc<ProjectSession>,
    ) -> Result<(), AgentError> {
        let id = node.id.clone();
        if self.sandbox.is_secure() {
            session.set_sandbox_mode(SandboxMode::Secure)?;
        }
        let combined = crate::sandbox::strict_meet_policy(self.policy, session.analysis_policy()?);
        session.set_analysis_policy(combined)?;
        self.topology.add_target(node)?;
        let _prev = self.sessions.insert(id.clone(), session);
        if self.active.is_none() {
            self.active = Some(id);
        }
        Ok(())
    }

    /// Look up the [`ProjectSession`] for `target`.
    #[must_use]
    pub fn session(&self, target: &TargetId) -> Option<&Arc<ProjectSession>> {
        self.sessions.get(target)
    }

    /// Resolve a [`GlobalTargetAddr`] to its owning [`SocTargetNode`] and optional session.
    #[must_use]
    pub fn resolve_global(
        &self,
        addr: &GlobalTargetAddr,
    ) -> Option<(&SocTargetNode, Option<&Arc<ProjectSession>>)> {
        let node = self.topology.resolve_global(addr)?;
        Some((node, self.sessions.get(&addr.target)))
    }

    /// Return all registered target identifiers in deterministic sorted order.
    #[must_use]
    pub fn target_ids(&self) -> Vec<&TargetId> {
        self.topology.targets.keys().collect()
    }

    /// Borrow the active [`JjProjectRepo`], if opened with `vcs-jj`.
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    #[must_use]
    pub const fn repo(&self) -> Option<&JjProjectRepo> {
        self.repo.as_ref()
    }

    /// Mutably borrow the active [`JjProjectRepo`], if opened with `vcs-jj`.
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    #[must_use]
    pub const fn repo_mut(&mut self) -> Option<&mut JjProjectRepo> {
        self.repo.as_mut()
    }

    /// Persist `topology` to `soc_topology.toml` (when backed by a [`JjProjectRepo`]).
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    pub fn save_topology(&mut self) -> Result<(), AgentError> {
        let Some(ref mut repo) = self.repo else {
            return Err(AgentError::InvalidArgument(
                "SocWorkspace has no attached jj-lib repository".to_owned(),
            ));
        };
        repo.save_topology(&self.topology)
    }

    /// Build a backwards-compatible [`AgentWorkspace`] sharing all attached [`ProjectSession`]s.
    pub fn to_agent_workspace(&self) -> Result<AgentWorkspace, AgentError> {
        let mut ws = if let Some((_, sess)) = self
            .sessions
            .iter()
            .find(|(id, _)| id.as_str() == crate::session::DEFAULT_SESSION_ID)
        {
            AgentWorkspace::from_session(Arc::clone(sess))
        } else {
            AgentWorkspace::new()
        };
        ws.set_sandbox_mode(self.sandbox);
        ws.set_analysis_policy(self.policy);
        #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
        if let Some(ref repo) = self.repo {
            ws.set_project_dir(Some(repo.root().to_path_buf()));
        }
        for (id, sess) in &self.sessions {
            if id.as_str() == crate::session::DEFAULT_SESSION_ID {
                continue;
            }
            ws.insert_session(id.as_str(), Arc::clone(sess))?;
        }
        Ok(ws)
    }
}
