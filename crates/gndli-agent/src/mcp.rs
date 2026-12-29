//! Compact MCP v2 JSON-RPC 2.0 server (`McpServer`) powered by async `llm-tool-mcp 0.10.8`.
//!
//! Wraps [`llm_tool_mcp::McpServer`] + [`llm_tool_mcp::McpServerBuilder`] with:
//! - [`BoundedLineReader`] capping NDJSON wire lines at [`MAX_LINE_BYTES`] (`8 MiB`)
//! - Live `SandboxMode` and `AnalysisPolicy` meets against the active [`crate::ProjectSession`] on every call
//! - Registered `#[llm_resource]` providers (`gondeli://project/{info,revision,f0}`)
//! - Registered `#[llm_prompt]` workflows (`binary_triage`, `vuln_audit`, `firmware_bringup`, `dynamic_bug_hunt` via `md_tmpl::include_template!`)
//! - Synchronous bridge (`handle_request_str`, `serve_stdio`) backed by a reusable single-threaded
//!   Tokio runtime AND native async transports (`serve_stdio_async`, `listen_tcp`, `listen_unix`).

/// Maximum incoming NDJSON request line length (`8 MiB`).
pub const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::BTreeSet;
    use std::fmt;
    use std::io::{self, BufRead, Write};
    use std::sync::{Arc, Mutex, PoisonError};

    use gndli_core::{AnalysisPolicy, DecompilePolicy};
    use llm_tool::{ToolContext, ToolRegistry};
    use llm_tool_mcp::{Connection, McpServer as LlmMcpServer, McpServerBuilder};
    use serde::{Deserialize, Serialize};
    use tokio::io::{AsyncBufRead, AsyncWrite};
    use tokio::runtime::{Builder as RtBuilder, Runtime};

    use super::MAX_LINE_BYTES;
    use crate::budget::ResponseBudget;
    use crate::error::AgentError;
    use crate::mcp_dispatch::{
        McpRuntimeState, ResourceBudgetOverride, build_tool_registry, dispatch_tool_call_inner,
    };
    use crate::mcp_prompts::{
        BinaryTriage, DynamicBugHunt, FirmwareBringup, ProjectF0Resource, ProjectInfoResource,
        ProjectRevisionResource, VulnAudit,
    };
    use crate::mcp_v2::{McpProfile, ToolGroup, tool_group_for_name};
    use crate::sandbox::{SandboxMode, strict_meet_policy, strict_meet_sandbox};
    use crate::sanitize::{OutputSanitization, sanitize_str};
    use crate::session::{AgentWorkspace, ProjectSession};

    const ERR_PARSE: i64 = -32_700;
    const ERR_INVALID_REQUEST: i64 = -32_600;
    const ERR_METHOD_NOT_FOUND: i64 = -32_601;
    const ERR_INVALID_PARAMS: i64 = -32_602;
    const ERR_REQUEST_CANCELLED: i64 = -32_800;
    const UNKNOWN_TOOL_HINT: &str = "call `tools/list` for the tools callable under the active \
                                     profile, tool groups, and analysis policy";
    const MAX_CANCELLED_IDS: usize = 4_096;
    const MIN_SENTINEL_INNER_BYTES: usize = 18;
    const RESOURCE_ENVELOPE_RESERVE: usize = 128;

    /// Outcome of reading a single bounded NDJSON line from [`BoundedLineReader`].
    #[derive(Debug, PartialEq, Eq)]
    pub enum BoundedLine {
        /// Underlying reader reached EOF.
        Eof,
        /// A complete UTF-8 line `<= max_bytes` (with trailing `\r\n`/`\n` stripped).
        Line(String),
        /// A line exceeded `max_bytes` (excess bytes were drained through the next `\n`).
        Oversized,
        /// Line contained invalid UTF-8 bytes.
        InvalidUtf8,
    }

    /// Bounded NDJSON line reader enforcing a strict per-line byte ceiling (`MAX_LINE_BYTES`)
    /// so untrusted peers cannot trigger unbounded memory growth on missing newlines.
    pub struct BoundedLineReader<R> {
        inner: R,
        max_bytes: usize,
        buf: Vec<u8>,
    }

    impl<R> BoundedLineReader<R> {
        /// Wrap `inner` with an explicit maximum line length in bytes.
        #[must_use]
        pub fn new(inner: R, max_bytes: usize) -> Self {
            Self {
                inner,
                max_bytes: max_bytes.max(1),
                buf: Vec::with_capacity(4_096),
            }
        }
    }

    impl<R: BufRead> BoundedLineReader<R> {
        /// Read the next bounded line from `self.inner`.
        pub fn next_line(&mut self) -> io::Result<BoundedLine> {
            self.buf.clear();
            let mut oversized = false;
            let mut eof = false;
            loop {
                let avail = self.inner.fill_buf()?;
                if avail.is_empty() {
                    eof = true;
                    break;
                }
                if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
                    if !oversized {
                        if self.buf.len().saturating_add(nl_pos) > self.max_bytes {
                            oversized = true;
                            self.buf.clear();
                        } else {
                            self.buf.extend_from_slice(&avail[..nl_pos]);
                        }
                    }
                    self.inner.consume(nl_pos + 1);
                    break;
                }
                let avail_len = avail.len();
                if !oversized {
                    if self.buf.len().saturating_add(avail_len) > self.max_bytes {
                        oversized = true;
                        self.buf.clear();
                    } else {
                        self.buf.extend_from_slice(avail);
                    }
                }
                self.inner.consume(avail_len);
            }
            if oversized {
                return Ok(BoundedLine::Oversized);
            }
            if self.buf.is_empty() {
                return Ok(if eof {
                    BoundedLine::Eof
                } else {
                    BoundedLine::Line(String::new())
                });
            }
            if self.buf.last() == Some(&b'\r') {
                let _cr = self.buf.pop();
            }
            match std::str::from_utf8(&self.buf) {
                Ok(s) => Ok(BoundedLine::Line(s.to_string())),
                Err(_err) => Ok(BoundedLine::InvalidUtf8),
            }
        }
    }

    /// Strongly-typed JSON-RPC request ID supporting string, integer, or null.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(untagged)]
    enum RpcId {
        Null,
        Int(i64),
        Uint(u64),
        Str(String),
    }

    impl RpcId {
        fn to_cancel_key(&self) -> Option<String> {
            match self {
                Self::Int(n) => Some(n.to_string()),
                Self::Uint(n) => Some(n.to_string()),
                Self::Str(s) => Some(s.clone()),
                Self::Null => None,
            }
        }
    }

    #[derive(Deserialize)]
    struct CancelParamsPeek {
        #[serde(rename = "requestId")]
        request_id: Option<RpcId>,
    }

    #[derive(Deserialize)]
    struct ResourceParamsPeek {
        uri: Option<String>,
        max_bytes: Option<u64>,
        compact: Option<bool>,
    }

    #[derive(Deserialize)]
    struct ToolCallParamsPeek<'a> {
        #[serde(default)]
        name: Option<String>,
        #[serde(default, borrow)]
        arguments: Option<&'a serde_json::value::RawValue>,
    }

    #[derive(Deserialize)]
    struct RpcPrePeek<'a> {
        #[serde(default)]
        id: Option<RpcId>,
        #[serde(default)]
        method: Option<String>,
        #[serde(default, borrow)]
        params: Option<&'a serde_json::value::RawValue>,
    }

    #[derive(Serialize)]
    struct RpcErrorObj {
        code: i64,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<RpcErrorHint>,
    }

    #[derive(Serialize)]
    struct RpcErrorHint {
        hint: &'static str,
    }

    /// Borrowed view of a JSON-RPC error response emitted by `llm-tool-mcp`.
    #[derive(Deserialize, Serialize)]
    struct WireErrorEnvelope<'a> {
        jsonrpc: String,
        id: RpcId,
        #[serde(borrow)]
        error: WireErrorObj<'a>,
    }

    #[derive(Deserialize, Serialize)]
    struct WireErrorObj<'a> {
        code: i64,
        message: String,
        #[serde(default, borrow, skip_serializing_if = "Option::is_none")]
        data: Option<&'a serde_json::value::RawValue>,
    }

    /// Neutralize model control tokens reflected into `error.message` (e.g. echoed unknown
    /// method names or resource URIs) of a JSON-RPC error line produced by `llm-tool-mcp`.
    fn sanitize_wire_error(wire: String) -> String {
        let Ok(mut env) = serde_json::from_str::<WireErrorEnvelope<'_>>(&wire) else {
            return wire;
        };
        let clean = sanitize_str(&env.error.message);
        if clean == env.error.message {
            return wire;
        }
        env.error.message = clean;
        match serde_json::to_string(&env) {
            Ok(out) => out,
            Err(_err) => encode_rpc_error(env.id, env.error.code, &env.error.message),
        }
    }

    #[derive(Serialize)]
    struct RpcErrorEnvelope {
        jsonrpc: &'static str,
        id: RpcId,
        error: RpcErrorObj,
    }

    #[derive(Serialize)]
    struct McpTextContent {
        #[serde(rename = "type")]
        content_type: &'static str,
        text: String,
    }

    #[derive(Serialize)]
    struct McpToolResultBody {
        content: Vec<McpTextContent>,
        #[serde(rename = "isError", skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
    }

    #[derive(Serialize)]
    struct RpcToolResultEnvelope {
        jsonrpc: &'static str,
        id: RpcId,
        result: McpToolResultBody,
    }

    fn encode_rpc_error(id: RpcId, code: i64, message: &str) -> String {
        let env = RpcErrorEnvelope {
            jsonrpc: "2.0",
            id,
            error: RpcErrorObj {
                code,
                message: sanitize_str(message),
                data: None,
            },
        };
        serde_json::to_string(&env).unwrap_or_else(|_| {
            "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization failed\"}}"
                .to_string()
        })
    }

    /// Encode a `-32601` JSON-RPC error for a tool that is not callable on this server.
    fn encode_unknown_tool_error(id: RpcId, tool_name: &str) -> String {
        let env = RpcErrorEnvelope {
            jsonrpc: "2.0",
            id,
            error: RpcErrorObj {
                code: ERR_METHOD_NOT_FOUND,
                message: sanitize_str(&format!("unknown or disabled tool `{tool_name}`")),
                data: Some(RpcErrorHint {
                    hint: UNKNOWN_TOOL_HINT,
                }),
            },
        };
        serde_json::to_string(&env).unwrap_or_else(|_| {
            "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization failed\"}}"
                .to_string()
        })
    }

    /// RAII guard swapping `McpServer.workspace` into `state.workspace` for the duration of an
    /// invocation so `McpServer::workspace(&self)` / `workspace_mut(&mut self)` stay zero-cost
    /// and always reflect every workspace mutation made by MCP tools.
    struct WorkspaceSwapGuard<'a> {
        owner: &'a mut AgentWorkspace,
        shared: Arc<Mutex<AgentWorkspace>>,
    }

    impl<'a> WorkspaceSwapGuard<'a> {
        fn enter(owner: &'a mut AgentWorkspace, shared: Arc<Mutex<AgentWorkspace>>) -> Self {
            let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::swap(owner, &mut *guard);
            drop(guard);
            Self { owner, shared }
        }
    }

    impl Drop for WorkspaceSwapGuard<'_> {
        fn drop(&mut self) {
            let mut guard = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::swap(self.owner, &mut *guard);
        }
    }

    /// RAII guard clearing per-request `resources/read` budget override on drop.
    struct ResourceOverrideGuard {
        state: Arc<McpRuntimeState>,
    }

    impl ResourceOverrideGuard {
        fn set(state: Arc<McpRuntimeState>, ov: ResourceBudgetOverride) -> Self {
            *state
                .resource_override
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(ov);
            Self { state }
        }
    }

    impl Drop for ResourceOverrideGuard {
        fn drop(&mut self) {
            *self
                .state
                .resource_override
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = None;
        }
    }

    /// Snapshot of built `llm_tool_mcp::McpServer` alongside the policy tuple it was compiled for.
    struct BuiltInner {
        mcp: LlmMcpServer,
        state: Arc<McpRuntimeState>,
        built_sandbox: SandboxMode,
        built_policy: AnalysisPolicy,
    }

    /// Private single-threaded Tokio runtime driving the synchronous `handle_request_str` path.
    ///
    /// Shuts down in the background on drop so an [`McpServer`] can be dropped from inside an
    /// async context (e.g. after `serve_stdio_async` in a spawned task) without panicking.
    struct SyncRuntime(Option<Runtime>);

    impl SyncRuntime {
        fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
            self.0
                .as_ref()
                .expect("McpServer runtime is only taken on drop")
                .block_on(fut)
        }
    }

    impl Drop for SyncRuntime {
        fn drop(&mut self) {
            if let Some(rt) = self.0.take() {
                rt.shutdown_background();
            }
        }
    }

    /// Compact, deterministic MCP v2 JSON-RPC 2.0 server backed by async `llm-tool-mcp 0.10.8`.
    pub struct McpServer {
        workspace: AgentWorkspace,
        budget: ResponseBudget,
        profile: McpProfile,
        tool_groups: Option<BTreeSet<ToolGroup>>,
        sandbox: SandboxMode,
        analysis_policy: AnalysisPolicy,
        sanitization: OutputSanitization,
        compact: bool,
        cancelled_ids: BTreeSet<String>,
        rt: SyncRuntime,
        conn: Connection,
        inner: Option<BuiltInner>,
    }

    impl fmt::Debug for McpServer {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("McpServer")
                .field("workspace", &self.workspace)
                .field("budget", &self.budget)
                .field("profile", &self.profile)
                .field("tool_groups", &self.tool_groups)
                .field("sandbox", &self.sandbox)
                .field("analysis_policy", &self.analysis_policy)
                .field("sanitization", &self.sanitization)
                .field("compact", &self.compact)
                .field("cancelled_ids", &self.cancelled_ids)
                .finish_non_exhaustive()
        }
    }

    impl Default for McpServer {
        fn default() -> Self {
            Self::new()
        }
    }

    impl McpServer {
        /// Create a new [`McpServer`] with a fresh workspace and default [`ResponseBudget`].
        ///
        /// Defaults to [`McpProfile::Full`] (31 flat tools) for backwards compatibility; call
        /// [`Self::with_profile`] with [`McpProfile::V2Compact`] for the 16-tool composite surface.
        #[must_use]
        pub fn new() -> Self {
            Self::with_workspace(AgentWorkspace::new())
        }

        /// Create a server backed by an existing [`AgentWorkspace`], inheriting its [`SandboxMode`]
        /// and [`AnalysisPolicy`].
        #[must_use]
        pub fn with_workspace(workspace: AgentWorkspace) -> Self {
            let sandbox = workspace.sandbox_mode();
            let analysis_policy = workspace.analysis_policy();
            let rt = RtBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("failed to initialize single-threaded Tokio runtime for McpServer");
            Self {
                workspace,
                budget: ResponseBudget::default(),
                profile: McpProfile::Full,
                tool_groups: None,
                sandbox,
                analysis_policy,
                sanitization: OutputSanitization::SanitizeTokens,
                compact: true,
                cancelled_ids: BTreeSet::new(),
                rt: SyncRuntime(Some(rt)),
                conn: Connection::new(),
                inner: None,
            }
        }

        /// Create a server wrapping a single shared [`ProjectSession`].
        #[must_use]
        pub fn with_session(session: Arc<ProjectSession>) -> Self {
            Self::with_workspace(AgentWorkspace::from_session(session))
        }

        /// Override the server's [`ResponseBudget`].
        #[must_use]
        pub fn with_budget(mut self, budget: ResponseBudget) -> Self {
            self.budget = budget;
            self.inner = None;
            self
        }

        /// Select the advertised `tools/list` [`McpProfile`] (`V2Compact`, `Full`, or `GhidraCompat`).
        #[must_use]
        pub fn with_profile(mut self, profile: McpProfile) -> Self {
            self.profile = profile;
            self.inner = None;
            self
        }

        /// Return the active [`McpProfile`].
        #[must_use]
        pub const fn profile(&self) -> McpProfile {
            self.profile
        }

        /// Restrict advertised and callable tools to `groups` (`None` enables all groups).
        #[must_use]
        pub fn with_tool_groups(mut self, groups: Option<BTreeSet<ToolGroup>>) -> Self {
            self.tool_groups = groups;
            self.inner = None;
            self
        }

        /// Monotonically enforce [`SandboxMode`] on this server (never downgrades `Secure`)
        /// and propagate it to every workspace session.
        #[must_use]
        pub fn with_sandbox(mut self, sandbox: SandboxMode) -> Self {
            self.sandbox = strict_meet_sandbox(self.sandbox, sandbox);
            self.workspace.set_sandbox_mode(self.sandbox);
            self.inner = None;
            self
        }

        /// Return the active [`SandboxMode`].
        #[must_use]
        pub const fn sandbox(&self) -> SandboxMode {
            self.sandbox
        }

        /// Monotonically enforce [`AnalysisPolicy`] on this server (taking the stricter meet with
        /// any existing policy so restrictions can never be downgraded) and propagate to every session.
        #[must_use]
        pub fn with_analysis_policy(mut self, policy: AnalysisPolicy) -> Self {
            self.analysis_policy = strict_meet_policy(self.analysis_policy, policy);
            self.workspace.set_analysis_policy(self.analysis_policy);
            self.inner = None;
            self
        }

        /// Monotonically enforce [`DecompilePolicy`] on this server (never downgrades `Forbidden`).
        #[must_use]
        pub fn with_decompile_policy(self, policy: DecompilePolicy) -> Self {
            let next = self.analysis_policy.with_decompile(policy);
            self.with_analysis_policy(next)
        }

        /// Return the active [`AnalysisPolicy`].
        #[must_use]
        pub const fn analysis_policy(&self) -> AnalysisPolicy {
            self.analysis_policy
        }

        /// Override boundary [`OutputSanitization`] (defaults to [`OutputSanitization::SanitizeTokens`]).
        #[must_use]
        pub fn with_sanitization(mut self, sanitization: OutputSanitization) -> Self {
            self.sanitization = sanitization;
            self.inner = None;
            self
        }

        /// Toggle default `Deflate-D` lossless JSON compaction (`true` by default).
        #[must_use]
        pub fn with_compact(mut self, compact: bool) -> Self {
            self.compact = compact;
            self.inner = None;
            self
        }

        /// Return `true` if `request_id` was recorded via `notifications/cancelled`.
        #[must_use]
        pub fn is_cancelled(&self, request_id: &str) -> bool {
            self.cancelled_ids.contains(request_id)
        }

        /// Borrow all currently recorded cancellation request IDs.
        #[must_use]
        pub const fn cancelled_ids(&self) -> &BTreeSet<String> {
            &self.cancelled_ids
        }

        /// Borrow the server's [`ResponseBudget`].
        #[must_use]
        pub const fn budget(&self) -> ResponseBudget {
            self.budget
        }

        /// Return the currently active [`ProjectSession`].
        #[must_use]
        pub fn session(&self) -> Arc<ProjectSession> {
            self.workspace.active_session()
        }

        /// Borrow the underlying [`AgentWorkspace`].
        #[must_use]
        pub const fn workspace(&self) -> &AgentWorkspace {
            &self.workspace
        }

        /// Mutably borrow the underlying [`AgentWorkspace`].
        pub fn workspace_mut(&mut self) -> &mut AgentWorkspace {
            &mut self.workspace
        }

        fn current_live_policy(&self) -> (SandboxMode, AnalysisPolicy) {
            let active = self.workspace.active_session();
            let sess_sb = active.sandbox_mode().unwrap_or(SandboxMode::Secure);
            let sess_pol = active
                .analysis_policy()
                .unwrap_or_else(|_| AnalysisPolicy::no_decompile());
            let sb = strict_meet_sandbox(
                strict_meet_sandbox(self.sandbox, self.workspace.sandbox_mode()),
                sess_sb,
            );
            let pol = strict_meet_policy(
                strict_meet_policy(self.analysis_policy, self.workspace.analysis_policy()),
                sess_pol,
            );
            (sb, pol)
        }

        fn ensure_inner(&mut self) -> (LlmMcpServer, Arc<McpRuntimeState>) {
            let (live_sb, live_pol) = self.current_live_policy();
            let needs_rebuild = match &self.inner {
                Some(b) => b.built_sandbox != live_sb || b.built_policy != live_pol,
                None => true,
            };
            if needs_rebuild {
                let state = Arc::new(McpRuntimeState {
                    workspace: Arc::new(Mutex::new(AgentWorkspace::new())),
                    budget: self.budget,
                    profile: self.profile,
                    tool_groups: self.tool_groups.clone(),
                    sandbox: live_sb,
                    analysis_policy: live_pol,
                    sanitization: self.sanitization,
                    compact: self.compact,
                    resource_override: Mutex::new(None),
                });
                let registry: ToolRegistry = build_tool_registry(
                    self.profile,
                    self.tool_groups.as_ref(),
                    live_pol,
                    self.sanitization,
                    self.budget,
                );
                let ctx = ToolContext::new().with_conversation_id(crate::CRATE_NAME);
                if let Err(err) = ctx.set_ext(Arc::clone(&state)) {
                    tracing::warn!("failed to attach McpRuntimeState extension: {err}");
                }
                let mcp =
                    McpServerBuilder::new(crate::CRATE_NAME, crate::crate_version(), registry)
                        .with_context(ctx)
                        .with_max_line_bytes(MAX_LINE_BYTES)
                        .with_resource(ProjectInfoResource)
                        .with_resource(ProjectRevisionResource)
                        .with_resource(ProjectF0Resource)
                        .with_prompt(BinaryTriage)
                        .with_prompt(VulnAudit)
                        .with_prompt(FirmwareBringup)
                        .with_prompt(DynamicBugHunt)
                        .build();
                debug_assert_eq!(
                    crate::mcp_prompts::build_prompt_registry(self.sanitization).len(),
                    4
                );
                debug_assert_eq!(
                    crate::mcp_prompts::build_resource_registry(self.sanitization).len(),
                    3
                );
                self.inner = Some(BuiltInner {
                    mcp,
                    state,
                    built_sandbox: live_sb,
                    built_policy: live_pol,
                });
            }
            let built = self.inner.as_ref().expect("inner initialized above");
            (built.mcp.clone(), Arc::clone(&built.state))
        }

        /// Consume this wrapper and return a ready-to-serve async [`llm_tool_mcp::McpServer`]
        /// owning the workspace inside its shared [`ToolContext`] extension.
        #[must_use]
        pub fn into_llm_mcp_server(mut self) -> LlmMcpServer {
            let (mcp, state) = self.ensure_inner();
            let mut guard = state
                .workspace
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            std::mem::swap(&mut self.workspace, &mut *guard);
            drop(guard);
            mcp
        }

        /// Serve bounded NDJSON JSON-RPC 2.0 requests synchronously from `reader` to `writer`,
        /// enforcing [`MAX_LINE_BYTES`] via [`BoundedLineReader`] and flushing every response.
        pub fn serve_stdio<R: BufRead, W: Write>(
            &mut self,
            reader: R,
            mut writer: W,
        ) -> Result<(), AgentError> {
            let mut bounded = BoundedLineReader::new(reader, MAX_LINE_BYTES);
            loop {
                match bounded.next_line()? {
                    BoundedLine::Eof => break,
                    BoundedLine::Oversized => {
                        let err_resp = encode_rpc_error(
                            RpcId::Null,
                            ERR_INVALID_REQUEST,
                            &format!("request line exceeds maximum size of {MAX_LINE_BYTES} bytes"),
                        );
                        writeln!(writer, "{err_resp}")?;
                        writer.flush()?;
                    }
                    BoundedLine::InvalidUtf8 => {
                        let err_resp = encode_rpc_error(
                            RpcId::Null,
                            ERR_PARSE,
                            "invalid UTF-8 in JSON-RPC request",
                        );
                        writeln!(writer, "{err_resp}")?;
                        writer.flush()?;
                    }
                    BoundedLine::Line(line) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        if let Some(resp) = self.handle_request_str(&line) {
                            writeln!(writer, "{resp}")?;
                            writer.flush()?;
                        }
                    }
                }
            }
            Ok(())
        }

        /// Serve MCP natively asynchronously on Tokio streams via [`llm_tool_mcp::McpServer::run_async`],
        /// enforcing [`MAX_LINE_BYTES`] per JSON-RPC line.
        pub async fn serve_stdio_async<R, W>(
            &mut self,
            reader: R,
            writer: W,
        ) -> Result<(), AgentError>
        where
            R: AsyncBufRead + Unpin,
            W: AsyncWrite + Unpin,
        {
            let (mcp, state) = self.ensure_inner();
            let _guard =
                WorkspaceSwapGuard::enter(&mut self.workspace, Arc::clone(&state.workspace));
            mcp.run_async(reader, writer).await?;
            Ok(())
        }

        /// Listen on a loopback TCP address and serve MCP connections asynchronously via
        /// [`llm_tool_mcp::McpServer::listen_tcp`].
        ///
        /// The transport is unauthenticated, so every resolved address must be loopback
        /// (`127.0.0.0/8` or `::1`). Rejected entirely under [`SandboxMode::Secure`].
        pub async fn listen_tcp(
            &mut self,
            addr: impl tokio::net::ToSocketAddrs,
        ) -> Result<(), AgentError> {
            let (live_sb, _) = self.current_live_policy();
            if live_sb.is_secure() {
                return Err(AgentError::InvalidArgument(format!(
                    "{}TCP MCP listener is forbidden in --secure mode",
                    crate::error::SANDBOX_VIOLATION_PREFIX
                )));
            }
            let resolved: Vec<std::net::SocketAddr> =
                tokio::net::lookup_host(addr).await?.collect();
            if resolved.is_empty() || resolved.iter().any(|a| !a.ip().is_loopback()) {
                return Err(AgentError::InvalidArgument(
                    "unauthenticated TCP MCP listener may only bind loopback addresses".to_string(),
                ));
            }
            let (mcp, state) = self.ensure_inner();
            let _guard =
                WorkspaceSwapGuard::enter(&mut self.workspace, Arc::clone(&state.workspace));
            mcp.listen_tcp(resolved.as_slice()).await?;
            Ok(())
        }

        /// Listen on a Unix domain socket path and serve MCP connections asynchronously via
        /// [`llm_tool_mcp::McpServer::listen_unix`]. Rejected under [`SandboxMode::Secure`].
        #[cfg(unix)]
        pub async fn listen_unix(
            &mut self,
            path: impl AsRef<std::path::Path>,
        ) -> Result<(), AgentError> {
            let (live_sb, _) = self.current_live_policy();
            if live_sb.is_secure() {
                return Err(AgentError::InvalidArgument(format!(
                    "{}Unix socket MCP listener is forbidden in --secure mode",
                    crate::error::SANDBOX_VIOLATION_PREFIX
                )));
            }
            let (mcp, state) = self.ensure_inner();
            let _guard =
                WorkspaceSwapGuard::enter(&mut self.workspace, Arc::clone(&state.workspace));
            mcp.listen_unix(path).await?;
            Ok(())
        }

        /// Parse and dispatch one JSON-RPC 2.0 request line through [`llm_tool_mcp::McpServer`].
        ///
        /// Returns `None` for valid JSON-RPC notifications (requests omitting `"id"`, including
        /// `notifications/initialized` and `notifications/cancelled`).
        pub fn handle_request_str(&mut self, line: &str) -> Option<String> {
            if line.len() > MAX_LINE_BYTES {
                return Some(encode_rpc_error(
                    RpcId::Null,
                    ERR_INVALID_REQUEST,
                    &format!("request exceeds maximum size of {MAX_LINE_BYTES} bytes"),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            // Reject batch arrays cleanly (Gondeli enforces single-object JSON-RPC lines).
            if trimmed.starts_with('[') {
                return Some(encode_rpc_error(
                    RpcId::Null,
                    ERR_INVALID_REQUEST,
                    "JSON-RPC request must be an object",
                ));
            }

            let peek = serde_json::from_str::<RpcPrePeek<'_>>(trimmed);
            if let Ok(ref p) = peek {
                if p.id.is_none() && p.method.as_deref() == Some("notifications/cancelled") {
                    if let Some(raw_params) = p.params
                        && let Ok(cp) = serde_json::from_str::<CancelParamsPeek>(raw_params.get())
                        && let Some(req_id) = cp.request_id
                        && let Some(key) = req_id.to_cancel_key()
                    {
                        self.record_cancellation_key(key);
                    }
                    let (mcp, state) = self.ensure_inner();
                    let _ws_guard = WorkspaceSwapGuard::enter(
                        &mut self.workspace,
                        Arc::clone(&state.workspace),
                    );
                    let _outcome = self
                        .rt
                        .block_on(mcp.handle_message_conn(trimmed, &mut self.conn));
                    return None;
                }
                if let Some(ref req_id) = p.id
                    && let Some(key) = req_id.to_cancel_key()
                    && self.cancelled_ids.remove(&key)
                {
                    return Some(encode_rpc_error(
                        req_id.clone(),
                        ERR_REQUEST_CANCELLED,
                        "request cancelled",
                    ));
                }
            }

            let (mcp, state) = self.ensure_inner();

            // Reject malformed `tools/call` params (missing/duplicate `name`, non-object params)
            // up front so llm-tool-mcp never reflects an unvalidated tool name into a `result`.
            if let Ok(ref p) = peek
                && let Some(ref req_id) = p.id
                && p.method.as_deref() == Some("tools/call")
                && !p.params.is_some_and(|raw| {
                    serde_json::from_str::<ToolCallParamsPeek<'_>>(raw.get())
                        .is_ok_and(|tc| tc.name.is_some())
                })
            {
                return Some(encode_rpc_error(
                    req_id.clone(),
                    ERR_INVALID_PARAMS,
                    "tools/call requires an object `params` with exactly one string `name`",
                ));
            }

            // Intercept `tools/call` when cross-profile aliases or strict JSON-RPC outer line
            // `max_bytes` fitting applies, while routing all advertised tools through `llm-tool-mcp`.
            if let Ok(ref p) = peek
                && let Some(ref req_id) = p.id
                && p.method.as_deref() == Some("tools/call")
                && let Some(raw_params) = p.params
                && let Ok(tc) = serde_json::from_str::<ToolCallParamsPeek<'_>>(raw_params.get())
                && let Some(ref tool_name) = tc.name
            {
                let args_str = tc.arguments.map_or("{}", |r| r.get());
                let is_advertised = mcp.registry().contains(tool_name);
                let group = tool_group_for_name(tool_name);
                let group_enabled = self
                    .tool_groups
                    .as_ref()
                    .is_none_or(|allowed| group.is_some_and(|g| allowed.contains(&g)));
                let is_cross_profile_alias = !is_advertised
                    && group.is_some()
                    && group_enabled
                    && (self.profile == McpProfile::GhidraCompat
                        || crate::ghidra_compat::ghidra_compat_group(tool_name).is_none());
                if !is_advertised && !is_cross_profile_alias {
                    return Some(encode_unknown_tool_error(req_id.clone(), tool_name));
                }
                if is_cross_profile_alias {
                    let (resp_text, is_error) = match dispatch_tool_call_inner(
                        &state,
                        &mut self.workspace,
                        tool_name,
                        args_str,
                        None,
                    ) {
                        Ok(ok_txt) => (ok_txt, false),
                        Err(err_txt) => (err_txt, true),
                    };
                    let requested =
                        match serde_json::from_str::<crate::mcp_v2::CallSecurityProbe>(args_str) {
                            Ok(pr) => pr
                                .max_bytes
                                .map(|v| usize::try_from(v).unwrap_or(usize::MAX)),
                            Err(_err) => None,
                        };
                    let max_bytes = state.budget.resolve(requested);
                    return Some(Self::fit_tool_envelope(
                        req_id, resp_text, is_error, max_bytes,
                    ));
                }
                if is_advertised {
                    let requested =
                        match serde_json::from_str::<crate::mcp_v2::CallSecurityProbe>(args_str) {
                            Ok(pr) => pr
                                .max_bytes
                                .map(|v| usize::try_from(v).unwrap_or(usize::MAX)),
                            Err(_err) => None,
                        };
                    let max_bytes = state.budget.resolve(requested);
                    let wire = {
                        let _ws_guard = WorkspaceSwapGuard::enter(
                            &mut self.workspace,
                            Arc::clone(&state.workspace),
                        );
                        self.rt
                            .block_on(mcp.handle_message_conn(trimmed, &mut self.conn))
                            .map(|o| o.to_wire())
                    }?;
                    if wire.len() <= max_bytes {
                        return Some(wire);
                    }
                    // Refit inner payload so the ENTIRE JSON-RPC response line fits `<= max_bytes`.
                    return Some(Self::refit_wire_tool_response(req_id, wire, max_bytes));
                }
            }

            // Forward per-request `max_bytes` / `compact` override for `resources/read`.
            let _res_guard = if let Ok(ref p) = peek
                && p.method.as_deref() == Some("resources/read")
                && let Some(raw_params) = p.params
                && let Ok(rp) = serde_json::from_str::<ResourceParamsPeek>(raw_params.get())
            {
                let requested = rp
                    .max_bytes
                    .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
                let outer_cap = state.budget.resolve(requested);
                let inner_cap = if outer_cap > RESOURCE_ENVELOPE_RESERVE {
                    outer_cap
                        .saturating_sub(RESOURCE_ENVELOPE_RESERVE)
                        .max(MIN_SENTINEL_INNER_BYTES)
                } else {
                    outer_cap
                };
                let compact = rp.compact.unwrap_or(state.compact);
                let _uri = rp.uri;
                Some(ResourceOverrideGuard::set(
                    Arc::clone(&state),
                    ResourceBudgetOverride {
                        max_bytes: inner_cap,
                        compact,
                    },
                ))
            } else {
                None
            };

            let _ws_guard =
                WorkspaceSwapGuard::enter(&mut self.workspace, Arc::clone(&state.workspace));
            self.rt
                .block_on(mcp.handle_message_conn(trimmed, &mut self.conn))
                .map(|outcome| sanitize_wire_error(outcome.to_wire()))
        }

        fn record_cancellation_key(&mut self, key: String) {
            if self.cancelled_ids.len() >= MAX_CANCELLED_IDS && !self.cancelled_ids.contains(&key) {
                let _oldest = self.cancelled_ids.pop_first();
            }
            let _ins = self.cancelled_ids.insert(key);
        }

        fn build_tool_wire(id: &RpcId, text: String, is_error: bool) -> String {
            let env = RpcToolResultEnvelope {
                jsonrpc: "2.0",
                id: id.clone(),
                result: McpToolResultBody {
                    content: vec![McpTextContent {
                        content_type: "text",
                        text,
                    }],
                    is_error,
                },
            };
            serde_json::to_string(&env).unwrap_or_else(|_| {
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization failed\"}}"
                    .to_string()
            })
        }

        fn fit_tool_envelope(id: &RpcId, text: String, is_error: bool, max_bytes: usize) -> String {
            let full = Self::build_tool_wire(id, text.clone(), is_error);
            if full.len() <= max_bytes {
                return full;
            }
            Self::refit_wire_tool_response(id, full, max_bytes)
        }

        fn refit_wire_tool_response(id: &RpcId, wire: String, max_bytes: usize) -> String {
            #[derive(Deserialize)]
            struct ParsedToolWire {
                result: Option<ParsedToolResult>,
            }
            #[derive(Deserialize)]
            struct ParsedToolResult {
                content: Vec<ParsedContent>,
                #[serde(rename = "isError", default)]
                is_error: bool,
            }
            #[derive(Deserialize)]
            struct ParsedContent {
                text: String,
            }

            let Ok(parsed) = serde_json::from_str::<ParsedToolWire>(&wire) else {
                return wire;
            };
            let Some(res) = parsed.result else {
                return wire;
            };
            let Some(first) = res.content.into_iter().next() else {
                return wire;
            };
            let is_error = res.is_error;
            let sentinel_env =
                Self::build_tool_wire(id, "{\"truncated\":true}".to_string(), is_error);
            if sentinel_env.len() > max_bytes {
                return wire;
            }
            let empty_len = Self::build_tool_wire(id, String::new(), is_error).len();
            let mut lo = MIN_SENTINEL_INNER_BYTES;
            let mut hi = max_bytes.saturating_sub(empty_len).max(lo);
            let mut best = sentinel_env;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let inner_candidate = match shrink_serialized_json_str(&first.text, mid) {
                    Ok(s) => s,
                    Err(_err) => crate::budget::truncate_text_middle_out(&first.text, mid),
                };
                let cand = Self::build_tool_wire(id, inner_candidate, is_error);
                if cand.len() <= max_bytes {
                    best = cand;
                    if mid == hi {
                        break;
                    }
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            best
        }
    }

    fn shrink_serialized_json_str(raw_json: &str, max_bytes: usize) -> Result<String, AgentError> {
        // HYGIENE: refit already-serialized MCP tool text under tight outer JSON-RPC `max_bytes`.
        let val: serde_json::Value = serde_json::from_str(raw_json)?;
        let shrunk = crate::budget::truncate_json_value(val, max_bytes);
        Ok(serde_json::to_string(&shrunk)?)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{BoundedLine, BoundedLineReader, McpServer};
