//! Git remote management (`add_remote`, `push`, `fetch`) via `jj-lib::git`.

#![forbid(unsafe_code)]

use std::io;
use std::sync::Arc;

use jj_lib::git::{
    GitFetch, GitFetchRefExpression, GitImportOptions, GitProgress, GitPushOptions,
    GitPushRefTargets, GitSidebandLineTerminator, GitSubprocessCallback, GitSubprocessOptions,
    add_remote as jj_add_remote, push_refs as jj_push_refs,
};
use jj_lib::merge::Diff;
use jj_lib::ref_name::{RefName, RefNameBuf, RemoteName, RemoteNameBuf, RemoteRefSymbol};
use jj_lib::repo::ReadonlyRepo;
use jj_lib::settings::UserSettings;
use jj_lib::str_util::{StringExpression, StringMatcher};

use crate::error::AgentError;
use crate::vcs::{block_on, vcs_err};

struct NoopGitCallback;

impl GitSubprocessCallback for NoopGitCallback {
    fn needs_progress(&self) -> bool {
        false
    }

    fn progress(&mut self, _progress: &GitProgress) -> io::Result<()> {
        Ok(())
    }

    fn local_sideband(
        &mut self,
        _message: &[u8],
        _term: Option<GitSidebandLineTerminator>,
    ) -> io::Result<()> {
        Ok(())
    }

    fn remote_sideband(
        &mut self,
        _message: &[u8],
        _term: Option<GitSidebandLineTerminator>,
    ) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn add_remote(
    repo: &Arc<ReadonlyRepo>,
    name: &str,
    url: &str,
) -> Result<Arc<ReadonlyRepo>, AgentError> {
    let mut tx = repo.start_transaction();
    jj_add_remote(tx.repo_mut(), RemoteName::new(name), url, None)
        .map_err(|err| vcs_err(format!("add_remote `{name}`: {err}")))?;
    block_on(tx.commit(format!("add remote {name}")))
        .map_err(|err| vcs_err(format!("commit add_remote: {err}")))
}

pub(crate) fn push(
    repo: &Arc<ReadonlyRepo>,
    settings: &UserSettings,
    remote: &str,
    bookmark: &str,
) -> Result<Arc<ReadonlyRepo>, AgentError> {
    let rname = RemoteName::new(remote);
    let bname = RefName::new(bookmark);
    let local_ref = repo.view().get_local_bookmark(bname);
    let local_target = if let Some(id) = local_ref.as_normal() {
        id.clone()
    } else if !local_ref.is_resolved() {
        let mut sides: Vec<String> = local_ref
            .present_adds()
            .map(jj_lib::object_id::ObjectId::hex)
            .collect();
        sides.sort();
        sides.dedup();
        return Err(vcs_err(format!(
            "local bookmark `{bookmark}` is conflicted (sides: {}); merge or reset before pushing",
            sides.join(", ")
        )));
    } else {
        return Err(vcs_err(format!("local bookmark `{bookmark}` not found")));
    };
    let expected_remote = repo
        .view()
        .get_remote_bookmark(RemoteRefSymbol {
            name: bname,
            remote: rname,
        })
        .target
        .as_normal()
        .cloned();
    let mut targets = GitPushRefTargets::default();
    targets.bookmarks.push((
        RefNameBuf::from(bookmark),
        Diff {
            before: expected_remote,
            after: Some(local_target),
        },
    ));
    let sub_opts = GitSubprocessOptions::from_settings(settings)
        .map_err(|err| vcs_err(format!("git subprocess opts: {err}")))?;
    let push_opts = GitPushOptions::default();
    let mut cb = NoopGitCallback;
    let mut tx = repo.start_transaction();
    let stats = jj_push_refs(
        tx.repo_mut(),
        sub_opts,
        rname,
        &targets,
        &mut cb,
        &push_opts,
    )
    .map_err(|err| vcs_err(format!("git push `{remote}` `{bookmark}`: {err}")))?;
    if !stats.all_ok() {
        return Err(vcs_err(format!(
            "git push rejected: local={} remote={}",
            stats.rejected.len(),
            stats.remote_rejected.len()
        )));
    }
    block_on(tx.commit(format!("push {bookmark} to {remote}")))
        .map_err(|err| vcs_err(format!("commit push: {err}")))
}

pub(crate) fn fetch(
    repo: &Arc<ReadonlyRepo>,
    settings: &UserSettings,
    remote: &str,
) -> Result<(Arc<ReadonlyRepo>, usize), AgentError> {
    let rname = RemoteName::new(remote);
    let sub_opts = GitSubprocessOptions::from_settings(settings)
        .map_err(|err| vcs_err(format!("git subprocess opts: {err}")))?;
    let import_opts = GitImportOptions {
        abandon_unreachable_commits: false,
        record_synthetic_predecessors: true,
        remote_auto_track_bookmarks: core::iter::once((
            RemoteNameBuf::from(remote),
            StringMatcher::all(),
        ))
        .collect(),
    };
    let mut tx = repo.start_transaction();
    let stats = {
        let mut fetcher = GitFetch::new(tx.repo_mut(), sub_opts, &import_opts)
            .map_err(|err| vcs_err(format!("GitFetch::new: {err}")))?;
        let expr = GitFetchRefExpression {
            bookmark: StringExpression::all(),
            tag: StringExpression::none(),
        };
        let mut cb = NoopGitCallback;
        fetcher
            .fetch(rname, &expr, &mut cb, None)
            .map_err(|err| vcs_err(format!("git fetch `{remote}`: {err}")))?;
        block_on(fetcher.import_refs()).map_err(|err| vcs_err(format!("import_refs: {err}")))?
    };
    let updated = stats.changed_remote_bookmarks.len();
    let next = block_on(tx.commit(format!("fetch {remote}")))
        .map_err(|err| vcs_err(format!("commit fetch: {err}")))?;
    Ok((next, updated))
}
