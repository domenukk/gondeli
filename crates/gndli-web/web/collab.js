// SPDX-License-Identifier: MIT OR Apache-2.0
// Optional WebSocket collaboration client (wss:// or loopback ws:// only).
// Queues remote commits received before a binary is loaded and replays them once loaded.
import { clearNode, el } from "./dom.js";
import { isLoopbackWsUrl } from "./player.js";
import { errorMessage, fromHexBytes, toHexBytes } from "./wasm.js";
const HEARTBEAT_MS = 15_000;
const MAX_CONFLICTS = 50;
const MAX_DEFERRED_COMMITS = 1000;
const COLLAB_SUBPROTOCOL = "gndli-collab-v1";
// RFC 6455 §4.1 / RFC 2616 token characters (excludes whitespace, ',', separators, non-ASCII).
const WS_TOKEN_RE = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
const collabQueues = new WeakMap();
function enqueueCollab(state, fn) {
    const prev = collabQueues.get(state) ?? Promise.resolve();
    const next = prev.then(fn);
    collabQueues.set(state, next.then(() => undefined, () => undefined));
    return next;
}
export function pushCollabCommit(state, baseRev, opPayload, digest) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN)
        return;
    state.ws.send(JSON.stringify({
        type: "push",
        base_rev: baseRev,
        ops_hex: toHexBytes(JSON.stringify(opPayload)),
        digest,
    }));
}
export function publishCollabCursor(state) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN)
        return;
    const payload = { type: "cursor" };
    if (state.currentTarget?.addr)
        payload["func_addr"] = state.currentTarget.addr;
    if (state.activeAddr)
        payload["addr"] = state.activeAddr;
    if (state.activeLine !== null)
        payload["line"] = state.activeLine;
    state.ws.send(JSON.stringify(payload));
}
function setWsDot(dom, kind, title) {
    dom.wsDot.className = `status-dot ${kind}`;
    dom.wsDot.title = title;
    dom.wsDot.setAttribute("aria-label", title);
}
function stopHeartbeat(state) {
    if (state.wsHeartbeatId !== null) {
        window.clearInterval(state.wsHeartbeatId);
        state.wsHeartbeatId = null;
    }
}
function renderCollabIndicators(state, dom) {
    const connected = state.ws !== null && state.ws.readyState === WebSocket.OPEN;
    if (dom.wsPeers) {
        if (!connected) {
            dom.wsPeers.textContent = "offline";
            dom.wsPeers.className = "collab-pill muted mono";
            dom.wsPeers.title = "Collaboration disconnected";
        }
        else {
            const count = Math.max(1, state.wsPeers.length);
            const label = count === 1 ? "1 online" : `${count} online`;
            dom.wsPeers.textContent = `${label} · r${state.wsRev}`;
            dom.wsPeers.className = "collab-pill collab-pill-on mono";
            const names = state.wsPeers
                .map((p) => (p.cursor?.addr ? `${p.client} @ ${p.cursor.addr}` : p.client))
                .join(", ");
            dom.wsPeers.title = names
                ? `Peers (seq ${state.wsSeq}): ${names}`
                : `Connected at rev ${state.wsRev}, seq ${state.wsSeq}`;
        }
    }
    const n = state.wsConflicts.length;
    if (dom.wsConflictsBtn) {
        dom.wsConflictsBtn.classList.toggle("hidden", n === 0);
        dom.wsConflictsBtn.textContent = n === 1 ? "1 conflict" : `${n} conflicts`;
        dom.wsConflictsBtn.setAttribute("aria-expanded", String(state.wsConflictsOpen && n > 0));
    }
    if (dom.wsConflictsPanel) {
        dom.wsConflictsPanel.classList.toggle("hidden", !state.wsConflictsOpen || n === 0);
    }
    if (dom.wsConflictsList) {
        clearNode(dom.wsConflictsList);
        for (const item of state.wsConflicts) {
            const row = el("li", "collab-conflict-row");
            const meta = el("div", "collab-conflict-meta");
            meta.appendChild(el("strong", undefined, item.client));
            meta.appendChild(el("span", "mono muted", `base r${item.got_base} vs r${item.expected_rev}`));
            if (item.parked_branch) {
                meta.appendChild(el("span", "mono collab-conflict-branch", item.parked_branch));
            }
            meta.appendChild(el("span", undefined, item.message));
            const dismiss = el("button", "collab-link", "Dismiss");
            dismiss.type = "button";
            dismiss.addEventListener("click", () => {
                state.wsConflicts = state.wsConflicts.filter((c) => c.id !== item.id);
                if (state.wsConflicts.length === 0)
                    state.wsConflictsOpen = false;
                renderCollabIndicators(state, dom);
            });
            row.appendChild(meta);
            row.appendChild(dismiss);
            dom.wsConflictsList.appendChild(row);
        }
    }
}
export function wireCollabUi(state, dom) {
    dom.wsConflictsBtn?.addEventListener("click", () => {
        state.wsConflictsOpen = !state.wsConflictsOpen;
        renderCollabIndicators(state, dom);
    });
    dom.wsConflictsClear?.addEventListener("click", () => {
        state.wsConflicts = [];
        state.wsConflictsOpen = false;
        renderCollabIndicators(state, dom);
    });
    renderCollabIndicators(state, dom);
}
function recordConflict(state, dom, entry) {
    if (state.wsConflicts.some((c) => c.id === entry.id))
        return;
    state.wsConflicts.unshift(entry);
    if (state.wsConflicts.length > MAX_CONFLICTS) {
        state.wsConflicts.length = MAX_CONFLICTS;
    }
    state.wsConflictsOpen = true;
    renderCollabIndicators(state, dom);
}
function queueDeferredCommit(state, entry) {
    const rev = typeof entry.rev === "number" && Number.isFinite(entry.rev) ? entry.rev : null;
    if (rev !== null && state.wsDeferredCommits.some((c) => c.rev === rev)) {
        return;
    }
    if (state.wsDeferredCommits.length >= MAX_DEFERRED_COMMITS) {
        state.wsDeferredCommits.shift();
    }
    const copy = {};
    if (entry.rev !== undefined)
        copy.rev = entry.rev;
    if (entry.seq !== undefined)
        copy.seq = entry.seq;
    if (entry.client !== undefined)
        copy.client = entry.client;
    if (entry.ops_hex !== undefined)
        copy.ops_hex = entry.ops_hex;
    if (entry.digest !== undefined)
        copy.digest = entry.digest;
    if (entry.shard_path !== undefined)
        copy.shard_path = entry.shard_path;
    if (entry.shard_toml !== undefined)
        copy.shard_toml = entry.shard_toml;
    state.wsDeferredCommits.push(copy);
}
function advanceAppliedRev(state, rev) {
    if (rev !== null && rev > state.wsAppliedRev) {
        state.wsAppliedRev = rev;
    }
}
async function applyRemoteCommit(state, entry, setStatus, isReplay) {
    const rev = typeof entry.rev === "number" && Number.isFinite(entry.rev) ? entry.rev : null;
    if (rev !== null && rev <= state.wsAppliedRev) {
        return { applied: false, noted: false, deferred: false, error: false };
    }
    const revLabel = rev !== null ? `r${rev}` : "r?";
    const opsHex = typeof entry.ops_hex === "string" ? entry.ops_hex.trim() : "";
    const shardPath = typeof entry.shard_path === "string" ? entry.shard_path.trim() : "";
    const hasShard = shardPath.length > 0
        || (typeof entry.shard_toml === "string" && entry.shard_toml.trim().length > 0);
    if (!opsHex) {
        advanceAppliedRev(state, rev);
        if (hasShard) {
            const target = shardPath ? ` (${shardPath})` : "";
            if (!isReplay)
                setStatus(`Collab ${revLabel}: shard update${target} requires CLI/VCS sync`);
            return { applied: false, noted: true, deferred: false, error: false };
        }
        return { applied: false, noted: false, deferred: false, error: false };
    }
    if (!state.wasm || !state.info?.loaded) {
        queueDeferredCommit(state, entry);
        if (!isReplay)
            setStatus(`Collab ${revLabel}: queued until a binary is loaded`);
        return { applied: false, noted: !isReplay, deferred: true, error: false };
    }
    const decoded = fromHexBytes(opsHex);
    if (decoded === null) {
        setStatus(`Collab ${revLabel}: invalid ops_hex payload`, true);
        return { applied: false, noted: true, deferred: false, error: true };
    }
    let parsed;
    try {
        parsed = JSON.parse(decoded);
    }
    catch (err) {
        setStatus(`Collab ${revLabel}: invalid op JSON (${errorMessage(err)})`, true);
        return { applied: false, noted: true, deferred: false, error: true };
    }
    if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
        const rec = parsed;
        const op = rec["op"];
        if (op === "set_symbol" && typeof rec["addr"] === "string" && typeof rec["name"] === "string") {
            try {
                await state.wasm.dispatch("set_symbol", { addr: rec["addr"], name: rec["name"] });
                advanceAppliedRev(state, rev);
                return { applied: true, noted: false, deferred: false, error: false };
            }
            catch (err) {
                setStatus(`Collab ${revLabel} set_symbol failed: ${errorMessage(err)}`, true);
                return { applied: false, noted: true, deferred: false, error: true };
            }
        }
        if (op === "set_comment" && typeof rec["addr"] === "string" && typeof rec["text"] === "string") {
            try {
                await state.wasm.dispatch("set_comment", { addr: rec["addr"], text: rec["text"] });
                advanceAppliedRev(state, rev);
                return { applied: true, noted: false, deferred: false, error: false };
            }
            catch (err) {
                setStatus(`Collab ${revLabel} set_comment failed: ${errorMessage(err)}`, true);
                return { applied: false, noted: true, deferred: false, error: true };
            }
        }
    }
    advanceAppliedRev(state, rev);
    if (hasShard) {
        const target = shardPath ? ` (${shardPath})` : "";
        if (!isReplay)
            setStatus(`Collab ${revLabel}: shard update${target} requires CLI/VCS sync`);
        return { applied: false, noted: true, deferred: false, error: false };
    }
    return { applied: false, noted: false, deferred: false, error: false };
}
export function replayDeferredCollabCommits(state, dom, setStatus) {
    return enqueueCollab(state, async () => {
        if (!state.wasm || !state.info?.loaded || state.wsDeferredCommits.length === 0) {
            return 0;
        }
        const queued = state.wsDeferredCommits.splice(0, state.wsDeferredCommits.length);
        queued.sort((a, b) => (a.rev ?? 0) - (b.rev ?? 0));
        let appliedCount = 0;
        for (const commit of queued) {
            const outcome = await applyRemoteCommit(state, commit, setStatus, true);
            if (outcome.applied)
                appliedCount += 1;
        }
        renderCollabIndicators(state, dom);
        if (appliedCount > 0) {
            setStatus(`Replayed ${appliedCount} deferred collaboration edit(s).`);
        }
        return appliedCount;
    });
}
function validateCollabUrl(url) {
    if (!url.startsWith("ws://") && !url.startsWith("wss://")) {
        return "WebSocket URL must start with ws:// or wss://";
    }
    if (url.startsWith("ws://") && !isLoopbackWsUrl(url)) {
        return "Plaintext ws:// is only allowed for loopback hosts; use wss:// for remote servers";
    }
    try {
        const parsed = new URL(url);
        if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
            return "WebSocket URL must start with ws:// or wss://";
        }
        return null;
    }
    catch (err) {
        console.warn("validateCollabUrl failed", err);
        return "Invalid WebSocket URL";
    }
}
async function applyCollabEvent(state, dom, msg, setStatus, isReplay, seenRevs) {
    let didApply = false;
    if (typeof msg.seq === "number" && msg.type !== "welcome" && msg.seq > state.wsSeq) {
        state.wsSeq = msg.seq;
    }
    if (msg.type === "heartbeat_ack") {
        if (typeof msg.rev === "number" && msg.rev > state.wsRev)
            state.wsRev = msg.rev;
        return false;
    }
    if (msg.type === "welcome") {
        state.wsRev = Number(msg.rev ?? 0);
        state.wsSeq = Number(msg.seq ?? 0);
        if (Array.isArray(msg.peers))
            state.wsPeers = msg.peers;
        setStatus(`Collab synced at rev ${state.wsRev}`);
    }
    else if (msg.type === "ack") {
        const rev = Number(msg.rev ?? 0);
        state.wsRev = rev;
        advanceAppliedRev(state, Number.isFinite(rev) ? rev : null);
        setStatus(`Collab synced at rev ${state.wsRev}`);
    }
    else if (msg.type === "commit") {
        const rev = typeof msg.rev === "number" && Number.isFinite(msg.rev) ? msg.rev : null;
        if (rev !== null)
            state.wsRev = Math.max(state.wsRev, rev);
        if (rev !== null && seenRevs?.has(rev)) {
            return false;
        }
        if (rev !== null)
            seenRevs?.add(rev);
        const outcome = await applyRemoteCommit(state, msg, setStatus, isReplay);
        didApply = outcome.applied;
        if (!isReplay && !outcome.noted) {
            setStatus(`Collab commit r${state.wsRev} from ${msg.client ?? "peer"}`);
        }
    }
    else if (msg.type === "presence") {
        if (!isReplay && Array.isArray(msg.peers))
            state.wsPeers = msg.peers;
        if (!isReplay && msg.peer) {
            setStatus(`Collab: ${msg.peer.client} ${msg.action === "leave" ? "left" : "joined"}`);
        }
    }
    else if (msg.type === "cursor") {
        if (!isReplay && typeof msg.client_id === "number" && msg.cursor) {
            const target = state.wsPeers.find((p) => p.client_id === msg.client_id);
            if (target)
                target.cursor = msg.cursor;
        }
    }
    else if (msg.type === "conflict") {
        const exp = Number(msg.expected_rev ?? 0);
        const got = Number(msg.got_base ?? 0);
        recordConflict(state, dom, {
            id: `local-${state.wsSeq}-${exp}-${got}`,
            seq: state.wsSeq,
            client: "you",
            expected_rev: exp,
            got_base: got,
            conflict_count: 1,
            message: `stale push (expected rev ${exp}, got ${got})`,
        });
        setStatus(`Collab conflict: expected rev ${exp}, got ${got}`, true);
    }
    else if (msg.type === "merge_required" || msg.type === "conflict_notice") {
        const exp = Number(msg.expected_rev ?? 0);
        const got = Number(msg.got_base ?? 0);
        const entry = {
            id: `${msg.type}-${msg.seq ?? 0}-${msg.parked_branch ?? ""}-${exp}-${got}`,
            seq: Number(msg.seq ?? state.wsSeq),
            client: msg.client ?? "you",
            expected_rev: exp,
            got_base: got,
            conflict_count: Number(msg.conflict_count ?? 1),
            message: msg.message ?? "semantic conflict detected",
        };
        if (msg.parked_branch)
            entry.parked_branch = msg.parked_branch;
        recordConflict(state, dom, entry);
        if (!isReplay) {
            const branch = msg.parked_branch ? ` (${msg.parked_branch})` : "";
            setStatus(`Collab conflict from ${entry.client}${branch}`, true);
        }
    }
    else if (msg.type === "snapshot") {
        if (typeof msg.head_seq === "number" && msg.head_seq > state.wsSeq) {
            state.wsSeq = msg.head_seq;
        }
        const batchSeen = seenRevs ?? new Set();
        const commits = Array.isArray(msg.commits) ? msg.commits : [];
        let appliedCount = 0;
        let shardNotes = 0;
        let deferredCount = 0;
        let errorCount = 0;
        for (const commit of commits) {
            const rev = typeof commit.rev === "number" && Number.isFinite(commit.rev) ? commit.rev : null;
            if (rev !== null)
                state.wsRev = Math.max(state.wsRev, rev);
            if (rev !== null && batchSeen.has(rev))
                continue;
            if (rev !== null)
                batchSeen.add(rev);
            const outcome = await applyRemoteCommit(state, commit, setStatus, true);
            if (outcome.applied)
                appliedCount += 1;
            else if (outcome.error)
                errorCount += 1;
            else if (outcome.noted)
                shardNotes += 1;
            if (outcome.deferred)
                deferredCount += 1;
        }
        if (Array.isArray(msg.events)) {
            for (const ev of msg.events) {
                if (await applyCollabEvent(state, dom, ev, setStatus, true, batchSeen)) {
                    appliedCount += 1;
                }
            }
        }
        didApply = appliedCount > 0;
        if (commits.length > 0 || (msg.events?.length ?? 0) > 0) {
            const parts = [`Collab caught up: ${commits.length} commit(s)`];
            if (appliedCount > 0)
                parts.push(`${appliedCount} applied`);
            if (shardNotes > 0)
                parts.push(`${shardNotes} shard update(s) require CLI/VCS sync`);
            if (deferredCount > 0)
                parts.push(`${deferredCount} queued for binary`);
            if (errorCount > 0)
                parts.push(`${errorCount} failed`);
            setStatus(parts.join(", "), errorCount > 0);
        }
    }
    else if (msg.type === "error" && msg.message) {
        setStatus(`Collab error: ${msg.message}`, true);
    }
    renderCollabIndicators(state, dom);
    return didApply;
}
export function toggleWebSocket(state, dom, setStatus, remoteApplied) {
    if (state.ws
        && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
        stopHeartbeat(state);
        state.ws.close(1000, "user disconnect");
        state.ws = null;
        state.wsPeers = [];
        dom.wsToggle.textContent = "Connect";
        setWsDot(dom, "dot-off", "Collaboration disconnected");
        renderCollabIndicators(state, dom);
        setStatus("Collaboration disconnected.");
        return;
    }
    const url = dom.wsUrl.value.trim();
    const urlErr = validateCollabUrl(url);
    if (urlErr) {
        setStatus(urlErr, true);
        return;
    }
    const token = dom.wsToken?.value.trim() ?? "";
    if (token.length > 0 && !WS_TOKEN_RE.test(token)) {
        setStatus("Collab bearer token contains invalid characters (no whitespace, commas, separators, or non-ASCII)", true);
        return;
    }
    const protocols = token.length > 0 ? [COLLAB_SUBPROTOCOL, `bearer.${token}`] : [COLLAB_SUBPROTOCOL];
    try {
        if (state.wsLastUrl !== url) {
            state.wsLastUrl = url;
            state.wsRev = 0;
            state.wsSeq = 0;
            state.wsAppliedRev = 0;
            state.wsConflicts = [];
            state.wsConflictsOpen = false;
            state.wsDeferredCommits = [];
            renderCollabIndicators(state, dom);
        }
        const resumeRev = state.wsRev;
        const resumeSeq = state.wsSeq;
        let syncedAfterWelcome = false;
        const ws = new WebSocket(url, protocols);
        state.ws = ws;
        dom.wsToggle.textContent = "Disconnect";
        setStatus(`Connecting to ${url}...`);
        ws.addEventListener("open", () => {
            if (state.ws !== ws)
                return;
            setWsDot(dom, "dot-on", `Connected to ${url}`);
            ws.send(JSON.stringify({ type: "hello", client: "gndli-web", subscribe_events: true }));
            stopHeartbeat(state);
            state.wsHeartbeatId = window.setInterval(() => {
                if (state.ws !== ws)
                    return;
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "heartbeat" }));
                }
            }, HEARTBEAT_MS);
            renderCollabIndicators(state, dom);
            setStatus(`Collab connected (${url})`);
        });
        ws.addEventListener("message", (ev) => {
            if (state.ws !== ws || typeof ev.data !== "string")
                return;
            const raw = ev.data;
            void enqueueCollab(state, async () => {
                if (state.ws !== ws)
                    return;
                try {
                    const msg = JSON.parse(raw);
                    const applied = await applyCollabEvent(state, dom, msg, setStatus, false);
                    if (applied && remoteApplied) {
                        await remoteApplied();
                    }
                    if (msg.type === "welcome" && !syncedAfterWelcome && ws.readyState === WebSocket.OPEN) {
                        syncedAfterWelcome = true;
                        const serverRev = Number(msg.rev ?? 0);
                        const serverSeq = Number(msg.seq ?? 0);
                        const restarted = serverRev < resumeRev || serverSeq < resumeSeq;
                        if (restarted) {
                            state.wsConflicts = [];
                            state.wsConflictsOpen = false;
                            state.wsAppliedRev = 0;
                            state.wsDeferredCommits = [];
                            renderCollabIndicators(state, dom);
                        }
                        const sinceRev = restarted ? 0 : resumeRev;
                        const sinceSeq = restarted ? 0 : resumeSeq;
                        if (restarted || serverRev > sinceRev || serverSeq > sinceSeq) {
                            const syncMsg = { type: "sync", since_rev: sinceRev };
                            if (sinceSeq > 0)
                                syncMsg["since_seq"] = sinceSeq;
                            ws.send(JSON.stringify(syncMsg));
                        }
                    }
                }
                catch (err) {
                    console.warn("Malformed collab message", err);
                    setStatus("Received malformed collab message", true);
                }
            });
        });
        ws.addEventListener("error", () => {
            if (state.ws !== ws)
                return;
            setWsDot(dom, "dot-err", "Collaboration error");
            setStatus("Collab WebSocket error", true);
        });
        ws.addEventListener("close", () => {
            if (state.ws !== ws)
                return;
            stopHeartbeat(state);
            state.ws = null;
            state.wsPeers = [];
            dom.wsToggle.textContent = "Connect";
            setWsDot(dom, "dot-off", "Collaboration disconnected");
            renderCollabIndicators(state, dom);
        });
    }
    catch (err) {
        stopHeartbeat(state);
        setWsDot(dom, "dot-err", "Connection failed");
        renderCollabIndicators(state, dom);
        setStatus(`Collab connect failed: ${errorMessage(err)}`, true);
    }
}
