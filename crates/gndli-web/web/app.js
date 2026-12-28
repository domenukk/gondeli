// SPDX-License-Identifier: MIT OR Apache-2.0
// Gondeli self-contained WebAssembly workbench frontend (strict TypeScript ES module).
// All untrusted program text is rendered strictly via textContent and DOM builders.
import { publishCollabCursor, pushCollabCommit, replayDeferredCollabCommits, toggleWebSocket, wireCollabUi, } from "./collab.js";
import { clearNode, downloadBlob, el, normAddr, queryDom } from "./dom.js";
import { IsaBlobCache, fetchIsaIndex, fetchIsaWithCache, fetchKernelIndex, matchIsaForBoard, matchIsaForProbe, } from "./idb_cache.js";
import { applyHighlights, rebuildSourceMap, renderDisasm, renderEmuState, renderQueryResults, renderSidebar, renderSource, } from "./render.js";
import { DisplayPanel } from "./vm_panel.js";
import { errorMessage } from "./wasm.js";
import { GondeliWorkerClient, probeBinaryRoundTrip } from "./worker_client.js";
import { WorldPanel } from "./world_panel.js";
const state = {
    wasm: null,
    info: null,
    policy: { decompile: "allowed", allow_ir_output: true, allow_disasm: true },
    isaIndex: [],
    kernelIndex: [],
    sideTab: "functions",
    viewTab: "disasm",
    split: false,
    filter: "",
    isaAddrBits: null,
    functions: [],
    symbols: [],
    segments: [],
    findings: [],
    currentTarget: null,
    activeAddr: null,
    activeLine: null,
    disasmData: null,
    sourceFormat: "c",
    sourceData: null,
    irData: null,
    lineToAddrs: new Map(),
    addrToLines: new Map(),
    jitEnabled: true,
    ws: null,
    wsLastUrl: null,
    wsRev: 0,
    wsSeq: 0,
    wsAppliedRev: 0,
    wsPeers: [],
    wsConflicts: [],
    wsConflictsOpen: false,
    wsDeferredCommits: [],
    wsHeartbeatId: null,
    dialogMode: null,
};
const dom = queryDom();
const isaCache = new IsaBlobCache();
let displayPanel = null;
let worldPanel = null;
let btnDecompileBatch = null;
let batchExporting = false;
let viewLoadSeq = 0;
let jitLocked = false;
function isDecompileAllowed() {
    return state.policy.decompile === "allowed";
}
function isDecompileForbidden() {
    return !isDecompileAllowed();
}
function setStatus(msg, isError = false) {
    dom.statusMsg.textContent = msg;
    dom.statusBar.classList.toggle("is-error", Boolean(isError));
}
function updateCounts() {
    const f = state.info ? state.info.function_count : 0;
    const s = state.info ? state.info.symbol_count : 0;
    const g = state.info ? state.info.segment_count : 0;
    const c = state.findings.length;
    dom.statusCounts.textContent = `${f} funcs · ${s} syms · ${g} segs · ${c} findings`;
}
function syncPolicyUi() {
    const forbidden = isDecompileForbidden();
    if (dom.btnNoDecompile) {
        dom.btnNoDecompile.textContent = forbidden ? "No-Decomp" : "Decomp";
        dom.btnNoDecompile.setAttribute("aria-pressed", String(forbidden));
        dom.btnNoDecompile.disabled = forbidden;
    }
    for (const tab of document.querySelectorAll("[data-view-tab]")) {
        const kind = tab.dataset.viewTab;
        if (kind === "c" || kind === "rs") {
            tab.disabled = forbidden;
            tab.classList.toggle("is-disabled", forbidden);
        }
    }
    if (btnDecompileBatch) {
        const allowed = isDecompileAllowed();
        const ready = allowed && !batchExporting && Boolean(state.info?.loaded && state.info?.isa_loaded);
        btnDecompileBatch.disabled = !ready;
        btnDecompileBatch.classList.toggle("is-disabled", !allowed);
        btnDecompileBatch.title = allowed
            ? "Batch-decompile functions and download source"
            : "Decompilation disabled for this session";
    }
    if (forbidden) {
        state.split = false;
        state.sourceData = null;
        rebuildSourceMap(state, []);
        clearNode(dom.sourceBody);
        clearNode(dom.metricsBar);
        dom.sourceBody.appendChild(el("div", "empty-state", "Decompilation disabled for this session. Use Disasm or Mid-IR."));
        dom.btnSplit.disabled = true;
        dom.btnSplit.setAttribute("aria-pressed", "false");
        if (state.viewTab === "c" || state.viewTab === "rs") {
            activateViewTab("mid_ir");
        }
    }
    else {
        dom.btnSplit.disabled = false;
    }
}
async function lockNoDecompile() {
    if (!state.wasm || isDecompileForbidden())
        return;
    try {
        const wasSource = state.viewTab === "c" || state.viewTab === "rs";
        state.policy = await state.wasm.dispatch("set_policy", { no_decompile: true });
        if (state.info) {
            state.info.policy = state.policy;
        }
        syncPolicyUi();
        updatePaneLayout();
        if (wasSource && state.currentTarget) {
            await loadCurrentViews(state.activeAddr);
        }
        setStatus("No-decompile enabled for this session.");
    }
    catch (err) {
        setStatus(`Policy update failed: ${errorMessage(err)}`, true);
    }
}
function updateHeaderMeta() {
    const info = state.info;
    if (info?.policy) {
        state.policy = info.policy;
    }
    if (!info || !info.loaded) {
        dom.metaFormat.textContent = "no binary";
        dom.metaRev.textContent = "r—";
    }
    else {
        dom.metaFormat.textContent = `${info.format ?? "bin"} · ${info.arch ?? "?"}`;
        const shortDig = info.digest ? info.digest.slice(0, 8) : "";
        dom.metaRev.textContent = `r${info.revision ?? 0}:${shortDig}`;
    }
    dom.metaIsa.textContent =
        info && info.isa_loaded ? (info.isa_language_id ?? info.isa_arch ?? "isa") : "no isa";
    syncPolicyUi();
    updateCounts();
}
const renderCb = {
    selectTarget: (name, addr, focusAddr = null) => {
        void selectTarget(name, addr, focusAddr);
    },
    selectAddress: (addr, scrollSource = true) => selectAddress(addr, scrollSource),
    selectSourceLine: (line) => selectSourceLine(line),
};
async function refreshInfoAndLists() {
    if (!state.wasm)
        return;
    state.info = await state.wasm.dispatch("info");
    updateHeaderMeta();
    if (!state.info.loaded) {
        state.functions = [];
        state.symbols = [];
        state.segments = [];
        state.findings = [];
        renderSidebar(state, dom, renderCb);
        return;
    }
    const [fns, syms, segs] = await Promise.all([
        state.wasm.dispatch("list_functions", { limit: 2000 }),
        state.wasm.dispatch("list_symbols", { limit: 2000 }),
        state.wasm.dispatch("list_segments"),
    ]);
    state.functions = fns.items;
    state.symbols = syms.items;
    state.segments = segs.items;
    renderSidebar(state, dom, renderCb);
}
function activateViewTab(next) {
    if (state.viewTab === "player" && next !== "player") {
        displayPanel?.releaseInputs();
    }
    state.viewTab = next;
    worldPanel?.setVisible(next === "world");
    for (const other of document.querySelectorAll("[data-view-tab]")) {
        const active = other.dataset.viewTab === next;
        other.classList.toggle("active", active);
        other.setAttribute("aria-selected", String(active));
    }
}
function updatePaneLayout() {
    const isSource = state.viewTab === "c" || state.viewTab === "rs";
    const isEmu = state.viewTab === "emu";
    const isPlayer = state.viewTab === "player";
    const isWorld = state.viewTab === "world";
    if (state.split
        && !isDecompileForbidden()
        && state.viewTab !== "mid_ir"
        && !isEmu
        && !isPlayer
        && !isWorld) {
        dom.codePanes.classList.remove("single");
        dom.codePanes.classList.add("split");
        dom.paneDisasm.classList.remove("hidden");
        dom.paneSource.classList.remove("hidden");
        dom.paneIr.classList.add("hidden");
        dom.paneEmu.classList.add("hidden");
        if (dom.panePlayer)
            dom.panePlayer.classList.add("hidden");
        if (dom.paneWorld)
            dom.paneWorld.classList.add("hidden");
    }
    else {
        dom.codePanes.classList.remove("split");
        dom.codePanes.classList.add("single");
        dom.paneDisasm.classList.toggle("hidden", state.viewTab !== "disasm");
        dom.paneSource.classList.toggle("hidden", !isSource);
        dom.paneIr.classList.toggle("hidden", state.viewTab !== "mid_ir");
        dom.paneEmu.classList.toggle("hidden", !isEmu);
        if (dom.panePlayer)
            dom.panePlayer.classList.toggle("hidden", !isPlayer);
        if (dom.paneWorld)
            dom.paneWorld.classList.toggle("hidden", !isWorld);
    }
    dom.metricsBar.classList.toggle("hidden", isEmu || isPlayer || isWorld || isDecompileForbidden() || !(isSource || state.split) || !state.sourceData);
}
function selectAddress(addr, scrollSource = true) {
    state.activeAddr = normAddr(addr);
    state.activeLine = null;
    applyHighlights(state, dom, scrollSource && state.split ? "source" : null);
    publishCollabCursor(state);
    const lines = state.addrToLines.get(state.activeAddr);
    if (lines && lines.size > 0) {
        const sorted = Array.from(lines).sort((a, b) => a - b);
        setStatus(`${state.activeAddr} → line ${sorted.join(", ")}`);
    }
    else {
        setStatus(state.activeAddr);
    }
}
function selectSourceLine(line) {
    state.activeLine = line;
    const addrs = state.lineToAddrs.get(line);
    if (addrs && addrs.size > 0) {
        const sorted = Array.from(addrs).sort();
        state.activeAddr = sorted[0] ?? null;
        setStatus(`Line ${line} → ${sorted.join(", ")}`);
    }
    else {
        state.activeAddr = state.currentTarget ? normAddr(state.currentTarget.addr) : null;
        setStatus(`Line ${line}`);
    }
    applyHighlights(state, dom, state.split ? "disasm" : null);
    publishCollabCursor(state);
}
async function loadCurrentViews(focusAddr = null) {
    if (!state.wasm || !state.currentTarget)
        return;
    if (!state.info || !state.info.isa_loaded) {
        setStatus("Load a .gisa ISA to disassemble.", true);
        return;
    }
    const seq = (viewLoadSeq += 1);
    const target = state.currentTarget;
    const params = { addr: target.addr };
    try {
        const disasm = await state.wasm.dispatch("disasm", params);
        if (seq !== viewLoadSeq)
            return;
        state.disasmData = disasm;
        state.activeAddr = normAddr(focusAddr ?? target.addr);
        state.activeLine = null;
        renderDisasm(state, dom, renderCb);
    }
    catch (err) {
        if (seq !== viewLoadSeq)
            return;
        state.disasmData = null;
        state.activeAddr = null;
        state.activeLine = null;
        dom.btnRename.disabled = true;
        dom.btnComment.disabled = true;
        clearNode(dom.disasmBody);
        dom.disasmBody.appendChild(el("div", "empty-state", `Disasm error: ${errorMessage(err)}`));
        setStatus(`Disasm failed: ${errorMessage(err)}`, true);
    }
    const fmt = state.viewTab === "rs" ? "rs" : state.viewTab === "c" ? "c" : state.sourceFormat;
    state.sourceFormat = fmt;
    if (!isDecompileForbidden() && (state.viewTab === "c" || state.viewTab === "rs" || state.split)) {
        try {
            const src = await state.wasm.dispatch("decompile", {
                addr: target.addr,
                format: fmt,
            });
            if (seq !== viewLoadSeq)
                return;
            state.sourceData = src;
            renderSource(state, dom, renderCb);
        }
        catch (err) {
            if (seq !== viewLoadSeq)
                return;
            state.sourceData = null;
            rebuildSourceMap(state, []);
            clearNode(dom.sourceBody);
            dom.sourceBody.appendChild(el("div", "empty-state", `Decompile error: ${errorMessage(err)}`));
            setStatus(`Decompile failed: ${errorMessage(err)}`, true);
        }
    }
    if (state.viewTab === "mid_ir") {
        try {
            const ir = await state.wasm.dispatch("mid_ir", params);
            if (seq !== viewLoadSeq)
                return;
            state.irData = ir;
            dom.irBody.textContent = ir.text ?? "(empty)";
        }
        catch (err) {
            if (seq !== viewLoadSeq)
                return;
            state.irData = null;
            dom.irBody.textContent = `Mid-IR error: ${errorMessage(err)}`;
            setStatus(`Mid-IR failed: ${errorMessage(err)}`, true);
        }
    }
    updatePaneLayout();
}
async function selectTarget(name, addr, focusAddr = null) {
    state.currentTarget = { name, addr: normAddr(addr) };
    state.sourceData = null;
    state.irData = null;
    state.activeLine = null;
    state.lineToAddrs.clear();
    state.addrToLines.clear();
    clearNode(dom.sourceBody);
    clearNode(dom.irBody);
    clearNode(dom.metricsBar);
    dom.sourceBody.appendChild(el("div", "empty-state", "Select C11, Rust, or Split to decompile."));
    dom.irBody.textContent = "Select Mid-IR to inspect.";
    dom.curFunc.textContent = name || addr;
    dom.curAddr.textContent = normAddr(addr);
    renderSidebar(state, dom, renderCb);
    await loadCurrentViews(focusAddr);
}
async function runGndql() {
    if (!state.wasm)
        return;
    const query = dom.gndqlInput.value;
    try {
        const data = await state.wasm.dispatch("run_gndql", { query, limit: 1000 });
        renderQueryResults(state, dom, data, renderCb);
        setStatus(`${data.row_count} row(s) (${data.functions_analyzed} functions)`);
    }
    catch (err) {
        clearNode(dom.queryResults);
        dom.queryResults.appendChild(el("div", "empty-state", `Error: ${errorMessage(err)}`));
        setStatus(`GNDQL error: ${errorMessage(err)}`, true);
    }
}
async function runCweScan() {
    if (!state.wasm)
        return;
    try {
        setStatus("Scanning…");
        const data = await state.wasm.dispatch("cwe_scan");
        state.findings = data.findings ?? [];
        state.sideTab = "findings";
        for (const tab of document.querySelectorAll("[data-side-tab]")) {
            const active = tab.dataset.sideTab === "findings";
            tab.classList.toggle("active", active);
            tab.setAttribute("aria-selected", String(active));
        }
        renderSidebar(state, dom, renderCb);
        updateCounts();
        setStatus(`${data.total} finding(s) across ${data.functions_analyzed} function(s)`);
    }
    catch (err) {
        setStatus(`CWE scan error: ${errorMessage(err)}`, true);
    }
}
async function exportDecompileBatch() {
    if (!state.wasm || batchExporting)
        return;
    if (!isDecompileAllowed()) {
        setStatus("Decompilation disabled for this session.", true);
        return;
    }
    if (!state.info?.loaded || !state.info?.isa_loaded) {
        setStatus("Load a binary and ISA to batch-decompile.", true);
        return;
    }
    const fmt = state.viewTab === "rs" ? "rs" : state.viewTab === "c" ? "c" : state.sourceFormat;
    const startRev = state.info.revision;
    const startDigest = state.info.digest;
    const pageLimit = 32;
    const maxPages = 64;
    batchExporting = true;
    syncPolicyUi();
    try {
        setStatus(`Batch-decompiling (${fmt.toUpperCase()})…`);
        const chunks = [];
        let offset = 0;
        let total = 0;
        let succeeded = 0;
        let failed = 0;
        let truncated = false;
        for (let page = 0; page < maxPages; page += 1) {
            if (!isDecompileAllowed()) {
                setStatus("Decompilation disabled for this session.", true);
                return;
            }
            if (state.info?.revision !== startRev || state.info?.digest !== startDigest) {
                setStatus("Batch decompile cancelled (binary changed).");
                return;
            }
            const batch = await state.wasm.dispatch("decompile_batch", {
                offset,
                limit: pageLimit,
                format: fmt,
            });
            total = batch.total;
            succeeded += batch.succeeded;
            failed += batch.failed;
            for (const item of batch.items) {
                if (item.ok && item.data?.code) {
                    chunks.push(`// ${item.func} @ ${item.addr}\n${item.data.code.trimEnd()}\n`);
                }
                else {
                    chunks.push(`// ${item.func} @ ${item.addr}: ${item.error ?? "decompile failed"}\n`);
                }
            }
            if (batch.next_offset === null || batch.items.length === 0) {
                truncated = false;
                break;
            }
            truncated = true;
            offset = batch.next_offset;
        }
        if (!isDecompileAllowed()) {
            setStatus("Decompilation disabled for this session.", true);
            return;
        }
        if (chunks.length === 0) {
            setStatus("No functions to decompile.");
            return;
        }
        const blob = new Blob([chunks.join("\n")], { type: "text/plain;charset=utf-8" });
        downloadBlob(blob, fmt === "rs" ? "gondeli-decompiled.rs" : "gondeli-decompiled.c");
        const failNote = failed > 0 ? `, ${failed} failed` : "";
        const truncNote = truncated ? " (truncated)" : "";
        setStatus(`Exported ${succeeded}/${total} ${fmt.toUpperCase()} function(s)${failNote}${truncNote}`);
    }
    catch (err) {
        setStatus(`Batch decompile failed: ${errorMessage(err)}`, true);
    }
    finally {
        batchExporting = false;
        syncPolicyUi();
    }
}
async function exportSarif() {
    if (!state.wasm)
        return;
    try {
        const sarif = await state.wasm.dispatch("cwe_sarif");
        downloadBlob(new Blob([JSON.stringify(sarif, null, 2)], { type: "application/sarif+json" }), "gondeli-findings.sarif.json");
        const firstRun = sarif.runs?.[0];
        const count = firstRun && Array.isArray(firstRun.results) ? firstRun.results.length : 0;
        setStatus(`Exported SARIF (${count} result(s))`);
    }
    catch (err) {
        setStatus(`SARIF export error: ${errorMessage(err)}`, true);
    }
}
function openEditDialog(mode) {
    if (!state.activeAddr)
        return;
    state.dialogMode = mode;
    dom.dialogAddr.textContent = state.activeAddr;
    if (mode === "rename") {
        dom.dialogTitle.textContent = "Rename Symbol";
        const fn = state.functions.find((f) => normAddr(f.addr) === state.activeAddr);
        const sym = fn ? undefined : state.symbols.find((s) => normAddr(s.addr) === state.activeAddr);
        dom.dialogInput.value = fn ? fn.name : (sym ? sym.name : "");
        dom.dialogInput.placeholder = "symbol_name";
    }
    else {
        dom.dialogTitle.textContent = "Set Comment";
        const ins = state.disasmData?.instructions?.find((i) => normAddr(i.addr) === state.activeAddr);
        dom.dialogInput.value = ins?.comment ?? "";
        dom.dialogInput.placeholder = "Comment (empty clears)";
    }
    dom.editDialog.returnValue = "";
    dom.editDialog.showModal();
    dom.dialogInput.focus();
    dom.dialogInput.select();
}
function resetEmuDisplay() {
    dom.emuScrub.min = "0";
    dom.emuScrub.max = "0";
    dom.emuScrub.value = "0";
    dom.emuScrub.disabled = true;
    dom.emuRev.disabled = true;
    dom.emuStatus.textContent = "idle · pc — · 0/0";
    if (dom.emuJitStats) {
        dom.emuJitStats.textContent = "0.00 MIPS · 0 blocks · 0 insns · idle";
    }
    clearNode(dom.emuRegs);
    dom.emuRegs.appendChild(el("div", "empty-state", "Load an ISA and binary (or raw hex), then run."));
    dom.emuStdout.textContent = "";
}
async function handleRemoteCollabApplied() {
    await refreshInfoAndLists();
    if (state.currentTarget) {
        const targetAddr = normAddr(state.currentTarget.addr);
        const updated = state.functions.find((f) => normAddr(f.addr) === targetAddr)
            ?? state.symbols.find((s) => normAddr(s.addr) === targetAddr);
        if (updated) {
            state.currentTarget.name = updated.name;
            dom.curFunc.textContent = updated.name;
        }
        await loadCurrentViews(state.activeAddr);
    }
}
async function loadIsaEntry(entry) {
    if (!state.wasm)
        return false;
    try {
        setStatus(`Loading ${entry.language_id}…`);
        const fetched = await fetchIsaWithCache(isaCache, entry);
        const data = await state.wasm.loadIsa(fetched.bytes);
        state.isaAddrBits = data.addr_bits || null;
        await refreshInfoAndLists();
        const src = fetched.fromCache ? "cached" : "fetched";
        setStatus(`ISA ${data.language_id ?? entry.language_id} (${src})`);
        return true;
    }
    catch (err) {
        console.warn("Auto ISA fetch failed", err);
        setStatus(`ISA load failed (${entry.language_id}): ${errorMessage(err)}`, true);
        return false;
    }
}
async function ensureIsaForBoard(board) {
    const entry = matchIsaForBoard(state.isaIndex, board);
    if (!entry)
        return false;
    if (state.info?.isa_loaded && state.info.isa_language_id === entry.language_id) {
        return true;
    }
    return loadIsaEntry(entry);
}
async function handleBinaryFile(file) {
    if (!state.wasm || !file)
        return;
    try {
        const rawBuf = await file.arrayBuffer();
        // Probe headers zero-copy and auto-fetch matching .gisa when available.
        let bufToLoad = rawBuf;
        if (state.isaIndex.length > 0) {
            const probed = await probeBinaryRoundTrip(state.wasm, rawBuf);
            bufToLoad = probed.buf;
            if (probed.probe) {
                const match = matchIsaForProbe(state.isaIndex, probed.probe);
                if (match && state.info?.isa_language_id !== match.language_id) {
                    await loadIsaEntry(match);
                }
            }
        }
        const data = await state.wasm.loadBinary(bufToLoad);
        state.currentTarget = null;
        state.activeAddr = null;
        state.activeLine = null;
        state.disasmData = null;
        state.sourceData = null;
        state.irData = null;
        state.findings = [];
        state.lineToAddrs.clear();
        state.addrToLines.clear();
        dom.btnRename.disabled = true;
        dom.btnComment.disabled = true;
        clearNode(dom.disasmBody);
        clearNode(dom.sourceBody);
        clearNode(dom.irBody);
        clearNode(dom.queryResults);
        clearNode(dom.metricsBar);
        dom.metricsBar.classList.add("hidden");
        dom.disasmBody.appendChild(el("div", "empty-state", "Select a function to inspect disassembly."));
        dom.sourceBody.appendChild(el("div", "empty-state", "Select a function to decompile."));
        dom.irBody.textContent = "Select a function to inspect Mid-IR.";
        dom.queryResults.appendChild(el("div", "empty-state", "Press Ctrl+Enter to execute."));
        dom.curFunc.textContent = "—";
        dom.curAddr.textContent = "";
        resetEmuDisplay();
        await refreshInfoAndLists();
        // Replay collaboration commits queued while no binary was loaded.
        const replayed = await replayDeferredCollabCommits(state, dom, setStatus);
        if (replayed > 0) {
            await refreshInfoAndLists();
        }
        else {
            setStatus(`Loaded ${file.name} (${data.format}, ${data.arch}, ${data.function_count} funcs)`);
        }
        // Fallback ISA auto-match using loadBinary's reported arch when probe_binary is unavailable.
        if (!state.info?.isa_loaded && state.isaIndex.length > 0 && data.arch) {
            const match = matchIsaForProbe(state.isaIndex, { arch: data.arch });
            if (match) {
                await loadIsaEntry(match);
            }
        }
        if (state.functions.length > 0 && state.info?.isa_loaded) {
            const mainFn = state.functions.find((f) => f.name === "main") ?? state.functions[0];
            if (mainFn)
                await selectTarget(mainFn.name, mainFn.addr);
        }
    }
    catch (err) {
        setStatus(`Failed to load ${file.name}: ${errorMessage(err)}`, true);
    }
}
async function handleIsaFile(file) {
    if (!state.wasm || !file)
        return;
    try {
        let data;
        if (file.name.endsWith(".slaspec")) {
            const text = await file.text();
            data = await state.wasm.dispatch("load_isa_slaspec", { name: file.name, slaspec: text });
        }
        else {
            const buf = await file.arrayBuffer();
            data = await state.wasm.loadIsa(buf);
        }
        state.isaAddrBits = data.addr_bits || null;
        resetEmuDisplay();
        await refreshInfoAndLists();
        const hot = data.hot_isa ? " · hot-isa" : "";
        setStatus(`ISA ${data.language_id ?? file.name} (${data.arch}, ${data.addr_bits}-bit${hot})`);
        if (state.currentTarget) {
            await loadCurrentViews();
        }
        else if (state.functions.length > 0) {
            const mainFn = state.functions.find((f) => f.name === "main") ?? state.functions[0];
            if (mainFn)
                await selectTarget(mainFn.name, mainFn.addr);
        }
    }
    catch (err) {
        setStatus(`Failed to load ISA ${file.name}: ${errorMessage(err)}`, true);
    }
}
async function refreshEmuRegs() {
    if (!state.wasm || !state.info?.emu_active)
        return;
    try {
        renderEmuState(dom, await state.wasm.dispatch("emu_regs", {}));
    }
    catch (err) {
        setStatus(`emu_regs: ${errorMessage(err)}`, true);
    }
}
async function invokeEmu(op, params, allowJit = false) {
    if (!state.wasm)
        return;
    try {
        const useJit = allowJit && !jitLocked && state.jitEnabled && !dom.emuTtd.checked && state.wasm.capabilities.hasJit;
        const data = op === "emu_run"
            ? await state.wasm.emuRunJit(params, useJit)
            : await state.wasm.dispatch(op, params);
        renderEmuState(dom, data);
        setStatus(`${op}: ${data.exit ?? "ok"} @ ${data.pc ?? "—"} (${data.icount ?? 0})`);
    }
    catch (err) {
        setStatus(`${op} failed: ${errorMessage(err)}`, true);
    }
}
function wireEmuEvents() {
    if (dom.emuJit) {
        dom.emuJit.checked = !jitLocked && state.jitEnabled;
        dom.emuJit.disabled = jitLocked;
        dom.emuJit.addEventListener("change", () => {
            if (jitLocked) {
                if (dom.emuJit) {
                    dom.emuJit.checked = false;
                    dom.emuJit.disabled = true;
                }
                state.jitEnabled = false;
                updateRuntimeBadge();
                return;
            }
            state.jitEnabled = Boolean(dom.emuJit?.checked);
            updateRuntimeBadge();
        });
    }
    const buildBaseParams = (reset) => {
        const hex = dom.emuHex.value.trim();
        const maxInsns = Math.max(1, Math.min(100_000_000, Math.trunc(Number.parseInt(dom.emuMax.value, 10) || 1000)));
        const params = {
            record_ttd: dom.emuTtd.checked,
            max_insns: maxInsns,
            reset,
        };
        if (hex)
            params["hex"] = hex;
        return params;
    };
    dom.emuRun.addEventListener("click", () => {
        void invokeEmu("emu_run", buildBaseParams(false), true);
    });
    dom.emuStep.addEventListener("click", () => {
        const hex = dom.emuHex.value.trim();
        if (hex && dom.emuScrub.max === "0") {
            void invokeEmu("emu_run", { hex, record_ttd: dom.emuTtd.checked, max_insns: 1, reset: true });
        }
        else {
            void invokeEmu("emu_step", { count: 1, record_ttd: dom.emuTtd.checked });
        }
    });
    dom.emuRev.addEventListener("click", () => {
        void invokeEmu("ttd_seek", { action: "reverse_step", count: 1 });
    });
    dom.emuReset.addEventListener("click", () => {
        const params = buildBaseParams(true);
        params["max_insns"] = 0;
        void state.wasm?.jitReset().then(() => invokeEmu("emu_run", params));
    });
    dom.emuScrub.addEventListener("change", () => {
        const target = Number.parseInt(dom.emuScrub.value, 10) || 0;
        void invokeEmu("ttd_seek", { action: "seek", icount: target });
    });
}
function isSideTab(val) {
    return val === "functions" || val === "symbols" || val === "segments" || val === "findings";
}
function isViewTab(val) {
    return (val === "disasm"
        || val === "c"
        || val === "rs"
        || val === "mid_ir"
        || val === "emu"
        || val === "player"
        || val === "world");
}
function wireEvents() {
    dom.binFile.addEventListener("change", () => {
        const file = dom.binFile.files?.[0];
        dom.binFile.value = "";
        void handleBinaryFile(file);
    });
    dom.isaFile.addEventListener("change", () => {
        const file = dom.isaFile.files?.[0];
        dom.isaFile.value = "";
        void handleIsaFile(file);
    });
    let dragDepth = 0;
    window.addEventListener("dragenter", (ev) => {
        ev.preventDefault();
        dragDepth += 1;
        dom.dropOverlay.classList.remove("hidden");
    });
    window.addEventListener("dragover", (ev) => ev.preventDefault());
    window.addEventListener("dragleave", () => {
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0)
            dom.dropOverlay.classList.add("hidden");
    });
    window.addEventListener("drop", (ev) => {
        ev.preventDefault();
        dragDepth = 0;
        dom.dropOverlay.classList.add("hidden");
        const files = ev.dataTransfer?.files ? Array.from(ev.dataTransfer.files) : [];
        void (async () => {
            for (const file of files) {
                if (file.name.endsWith(".gisa") || file.name.endsWith(".slaspec")) {
                    await handleIsaFile(file);
                }
                else if (state.viewTab === "player" && file.name.endsWith(".dtb")) {
                    await displayPanel?.uploadDtbFile(file);
                }
                else if (state.viewTab === "player" && file.name.endsWith(".gsnap")) {
                    await displayPanel?.restoreVmSnapshot(file);
                }
                else if (state.viewTab === "player"
                    && (file.name.endsWith(".cpio") || file.name.endsWith(".cpio.gz") || file.name.endsWith(".img"))) {
                    await displayPanel?.uploadInitrdFile(file);
                }
                else if (state.viewTab === "player" && (file.name.endsWith(".bin") || file.name === "Image" || file.name === "bzImage")) {
                    await displayPanel?.uploadKernelFile(file);
                }
                else if (state.viewTab === "world" && (file.name.endsWith(".json") || file.name.endsWith(".toml"))) {
                    await worldPanel?.uploadSpecFile(file);
                }
                else {
                    await handleBinaryFile(file);
                }
            }
        })();
    });
    for (const tab of document.querySelectorAll("[data-side-tab]")) {
        tab.addEventListener("click", () => {
            const next = tab.dataset.sideTab;
            if (!isSideTab(next))
                return;
            state.sideTab = next;
            for (const other of document.querySelectorAll("[data-side-tab]")) {
                const active = other === tab;
                other.classList.toggle("active", active);
                other.setAttribute("aria-selected", String(active));
            }
            renderSidebar(state, dom, renderCb);
        });
    }
    dom.sideFilter.addEventListener("input", () => {
        state.filter = dom.sideFilter.value;
        renderSidebar(state, dom, renderCb);
    });
    for (const tab of document.querySelectorAll("[data-view-tab]")) {
        tab.addEventListener("click", () => {
            const next = tab.dataset.viewTab;
            if (!isViewTab(next))
                return;
            if (isDecompileForbidden() && (next === "c" || next === "rs")) {
                setStatus("Decompilation disabled for this session.", true);
                return;
            }
            activateViewTab(next);
            updatePaneLayout();
            if (state.viewTab === "emu") {
                void refreshEmuRegs();
            }
            else if (state.viewTab !== "player" && state.viewTab !== "world" && state.currentTarget) {
                void loadCurrentViews(state.activeAddr);
            }
        });
    }
    dom.btnSplit.addEventListener("click", () => {
        if (isDecompileForbidden())
            return;
        state.split = !state.split;
        dom.btnSplit.setAttribute("aria-pressed", String(state.split));
        if (state.split
            && (state.viewTab === "mid_ir" || state.viewTab === "emu" || state.viewTab === "player" || state.viewTab === "world")) {
            activateViewTab(state.sourceFormat);
        }
        updatePaneLayout();
        if (state.currentTarget && state.split && !state.sourceData) {
            void loadCurrentViews(state.activeAddr);
        }
    });
    dom.btnNoDecompile?.addEventListener("click", () => {
        void lockNoDecompile();
    });
    dom.btnRename.addEventListener("click", () => openEditDialog("rename"));
    dom.btnComment.addEventListener("click", () => openEditDialog("comment"));
    if (dom.btnSplit.parentElement) {
        const batchBtn = el("button", "btn btn-sm", "Export Src");
        batchBtn.id = "btn-decompile-batch";
        batchBtn.type = "button";
        batchBtn.disabled = true;
        batchBtn.title = "Batch-decompile functions and download source";
        batchBtn.addEventListener("click", () => void exportDecompileBatch());
        dom.btnSplit.parentElement.appendChild(batchBtn);
        btnDecompileBatch = batchBtn;
    }
    dom.editDialog.addEventListener("close", () => {
        const result = dom.editDialog.returnValue;
        dom.editDialog.returnValue = "";
        if (result !== "ok" || !state.wasm || !state.activeAddr)
            return;
        const val = dom.dialogInput.value;
        const addr = state.activeAddr;
        const mode = state.dialogMode;
        void (async () => {
            if (!state.wasm)
                return;
            try {
                if (mode === "rename") {
                    const res = await state.wasm.dispatch("set_symbol", { addr, name: val });
                    pushCollabCommit(state, state.wsRev, { op: "set_symbol", key: `sym:${addr}`, addr, name: val }, res.digest);
                    const newName = res.name ?? val;
                    if (state.currentTarget && normAddr(state.currentTarget.addr) === addr) {
                        state.currentTarget.name = newName;
                        dom.curFunc.textContent = newName;
                    }
                    setStatus(`Renamed ${addr} → ${newName} (r${res.revision})`);
                }
                else {
                    const res = await state.wasm.dispatch("set_comment", { addr, text: val });
                    pushCollabCommit(state, state.wsRev, { op: "set_comment", key: `cmt:${addr}`, addr, text: val }, res.digest);
                    setStatus(`Comment saved at ${addr} (r${res.revision})`);
                }
                await refreshInfoAndLists();
                await loadCurrentViews(addr);
            }
            catch (err) {
                setStatus(`Edit failed: ${errorMessage(err)}`, true);
            }
        })();
    });
    for (const chip of document.querySelectorAll(".chip[data-preset]")) {
        chip.addEventListener("click", () => {
            dom.gndqlInput.value = chip.dataset.preset ?? "";
            void runGndql();
        });
    }
    dom.btnRunQuery.addEventListener("click", () => void runGndql());
    dom.btnCweScan.addEventListener("click", () => void runCweScan());
    dom.btnExportSarif?.addEventListener("click", () => void exportSarif());
    dom.gndqlInput.addEventListener("keydown", (ev) => {
        if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
            ev.preventDefault();
            void runGndql();
        }
    });
    dom.wsToggle.addEventListener("click", () => toggleWebSocket(state, dom, setStatus, handleRemoteCollabApplied));
    wireCollabUi(state, dom);
    wireEmuEvents();
    displayPanel = new DisplayPanel(state, dom, {
        setStatus,
        ensureIsaForEntry: ensureIsaForBoard,
    });
    if (dom.paneWorld) {
        worldPanel = new WorldPanel(state, dom.paneWorld, {
            setStatus,
            ensureIsaForBoard,
        });
    }
    dom.themeToggle.addEventListener("click", () => {
        const root = document.documentElement;
        const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        dom.themeToggle.textContent = next === "dark" ? "Light" : "Dark";
    });
}
function lockJitDisabled(reason) {
    jitLocked = true;
    state.jitEnabled = false;
    if (dom.emuJit) {
        dom.emuJit.checked = false;
        dom.emuJit.disabled = true;
        dom.emuJit.title = reason;
    }
    updateRuntimeBadge();
}
function updateRuntimeBadge() {
    if (!dom.jitBadge)
        return;
    const caps = state.wasm?.capabilities;
    const workerTag = state.wasm?.isWorker ? "worker" : "main";
    if (jitLocked) {
        dom.jitBadge.textContent = `tier-0 · ${workerTag}`;
        dom.jitBadge.title = "Wasm-in-Wasm JIT locked off (secure mode)";
    }
    else if (caps?.hasJit) {
        dom.jitBadge.textContent = state.jitEnabled ? `wasm-jit · ${workerTag}` : `tier-0 · ${workerTag}`;
        dom.jitBadge.title = state.jitEnabled
            ? "Wasm-in-Wasm JIT enabled inside worker"
            : "Wasm-in-Wasm JIT available (currently Tier-0)";
    }
    else {
        dom.jitBadge.textContent = `tier-0 · ${workerTag}`;
        dom.jitBadge.title = "Tier-0 interpreter";
    }
}
function isHttpOrigin() {
    const proto = window.location?.protocol;
    return proto === "http:" || proto === "https:";
}
function failClosedConfig() {
    return {
        decompile: "forbidden",
        secure: true,
        isa_enabled: false,
        kernels_enabled: false,
        world_api: false,
    };
}
async function fetchRuntimeConfig() {
    const httpOrigin = isHttpOrigin();
    try {
        const cfgResp = await fetch("./gndli-config.json", { cache: "no-store" });
        if (!cfgResp.ok) {
            if (httpOrigin) {
                console.warn(`gndli-config.json returned HTTP ${cfgResp.status}; failing closed`);
                return failClosedConfig();
            }
            return null;
        }
        const parsed = await cfgResp.json();
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            return parsed;
        }
        if (httpOrigin) {
            console.warn("Invalid gndli-config.json payload; failing closed");
            return failClosedConfig();
        }
        return null;
    }
    catch (cfgErr) {
        if (httpOrigin) {
            console.warn("gndli-config.json unavailable over HTTP(S); failing closed", cfgErr);
            return failClosedConfig();
        }
        console.warn("Optional gndli-config.json unavailable", cfgErr);
        return null;
    }
}
async function boot() {
    wireEvents();
    // Fetch runtime config concurrently so `world_api: true` auto-connect begins immediately
    // without stalling behind Wasm worker compilation on loaded hosts.
    const cfgPromise = fetchRuntimeConfig();
    // Settle wasmPromise eagerly so a rejection before cfgPromise resolves cannot emit unhandledrejection.
    const wasmPromise = GondeliWorkerClient.create("./gndli_web.wasm", {
        onSysFrame: (push) => displayPanel?.handleSysFrame(push),
        onSysSerial: (bytes) => displayPanel?.handleSysSerial(bytes),
        onSysTick: (tick) => displayPanel?.handleSysTick(tick),
        onSysError: (msg) => displayPanel?.handleSysError(msg),
        onWorldTick: (tick) => worldPanel?.handleWorldTick(tick),
        onWorldSerial: (push) => worldPanel?.handleWorldSerial(push),
        onWorldError: (msg) => worldPanel?.handleWorldError(msg),
    }).then((client) => ({ ok: true, client }), (err) => ({ ok: false, err }));
    const cfg = await cfgPromise;
    const secureConfig = cfg !== null && (cfg.secure === true || (cfg.secure !== undefined && cfg.secure !== false));
    if (secureConfig) {
        lockJitDisabled("Wasm-in-Wasm JIT disabled in secure mode");
    }
    const autoRemote = cfg !== null && cfg.world_api === true;
    if (autoRemote) {
        activateViewTab("world");
        updatePaneLayout();
        void worldPanel?.connectRemote();
    }
    const wasmResult = await wasmPromise;
    let wasmErr = null;
    if (wasmResult.ok) {
        state.wasm = wasmResult.client;
    }
    else {
        wasmErr = wasmResult.err;
    }
    if (state.wasm) {
        dom.versionBadge.textContent = `v${state.wasm.version}`;
        if (secureConfig) {
            lockJitDisabled("Wasm-in-Wasm JIT disabled in secure mode");
        }
        else if (dom.emuJit && !state.wasm.capabilities.hasJit) {
            state.jitEnabled = false;
            dom.emuJit.checked = false;
            dom.emuJit.disabled = true;
        }
        updateRuntimeBadge();
        if (cfg !== null && (cfg.decompile === "forbidden" || (isHttpOrigin() && cfg.decompile !== "allowed"))) {
            await lockNoDecompile();
        }
    }
    else {
        setStatus(autoRemote
            ? `Wasm unavailable (${errorMessage(wasmErr)}); using remote world server.`
            : `Wasm load failed: ${errorMessage(wasmErr)}. Serve gndli_web.wasm alongside index.html.`, !autoRemote);
        return;
    }
    try {
        const wantIsa = cfg === null || cfg.isa_enabled === true;
        const wantKernels = cfg === null || cfg.kernels_enabled === true;
        const [isaIndex, kernelIndex] = await Promise.all([
            wantIsa ? fetchIsaIndex() : Promise.resolve([]),
            wantKernels ? fetchKernelIndex() : Promise.resolve([]),
        ]);
        state.isaIndex = isaIndex;
        state.kernelIndex = kernelIndex;
        displayPanel?.populateKernelIndex(kernelIndex);
        await refreshInfoAndLists();
        const parts = [`v${state.wasm.version}`];
        if (state.wasm.isWorker)
            parts.push("worker");
        if (state.wasm.capabilities.hasJit && !jitLocked)
            parts.push("wasm-jit");
        if (jitLocked)
            parts.push("secure");
        if (isaIndex.length > 0)
            parts.push(`${isaIndex.length} ISA(s)`);
        if (isDecompileForbidden())
            parts.push("no-decompile");
        setStatus(`Ready · ${parts.join(" · ")}`);
    }
    catch (err) {
        setStatus(`Initialization failed: ${errorMessage(err)}`, true);
    }
}
void boot();
