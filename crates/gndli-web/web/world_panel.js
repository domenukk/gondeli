// SPDX-License-Identifier: MIT OR Apache-2.0
// Interactive World tab controller: dual-mode Local Wasm / Remote `gndli world serve`,
// toolbar controls, interactive SVG topology canvas, inspector drawer, and snapshots shelf.
import { WORLD_PRESET_SEEDS } from "./demos.js";
import { clearNode, downloadBlob, el } from "./dom.js";
import { decodeGdfb } from "./player.js";
import { decoder, errorMessage, hexToBytes } from "./wasm.js";
import { LocalWorldTransport, RemoteWorldTransport, WORLD_PRESETS, defaultRemoteAddress, normalizeWorldStatus, resolveRemoteBaseUrl, } from "./world_adapter.js";
import { renderWorldInspector } from "./world_inspector.js";
import { renderWorldSvg, syncWorldSvgMetrics, worldCanvasSignature } from "./world_svg.js";
import { coreStateLabel, emptyWorldStatus, formatSimTimePs, } from "./world_types.js";
const MAX_SERIAL_CHARS = 32_768;
const REMOTE_POLL_MS = 250;
function serialKey(machine, chip) {
    return `${machine}:${chip}`;
}
function clampPositiveInt(raw, fallback, max) {
    const parsed = Number.parseInt(raw, 10);
    if (!Number.isFinite(parsed) || parsed < 1)
        return fallback;
    return Math.min(max, Math.trunc(parsed));
}
export class WorldPanel {
    state;
    root;
    hooks;
    localTransport;
    remoteTransport;
    mode = "local";
    remoteConnected = false;
    remoteConnecting = false;
    remotePollTimer = null;
    remoteEpoch = 0;
    remotePollGen = 0;
    remoteBusyEpoch = -1;
    visible = false;
    status = emptyWorldStatus();
    snapshots = [];
    selection = null;
    serialLogs = new Map();
    chipFrames = new Map();
    chipFrameLive = new Set();
    worldFrameGen = 0;
    snapCounter = 1;
    btnModeLocal;
    btnModeRemote;
    remoteGroup;
    remoteUrlInput;
    remoteTokenInput;
    btnRemoteConnect;
    presetSelect;
    btnPresetLoad;
    specFileInput;
    importSnapInput;
    timeReadout;
    stateBadge;
    btnStart;
    btnStop;
    btnStep;
    stepQuantaInput;
    snapNameInput;
    btnSnapshot;
    btnRestore;
    btnExport;
    btnReset;
    canvasStage;
    snapCountEl;
    snapListEl;
    inspectorEl;
    liveRefs = {
        serialLog: null,
        frameCanvas: null,
        frameMeta: null,
        chipState: null,
        chipDot: null,
        chipPc: null,
        chipIcount: null,
        btnPause: null,
        setPaused: null,
    };
    lastTickRenderMs = 0;
    lastCanvasSig = null;
    lastSnapshotsSig = null;
    constructor(state, root, hooks) {
        this.state = state;
        this.root = root;
        this.hooks = hooks;
        this.localTransport = new LocalWorldTransport(() => {
            if (!this.state.wasm)
                throw new Error("Wasm runtime is not initialized");
            return this.state.wasm;
        });
        this.remoteTransport = new RemoteWorldTransport(resolveRemoteBaseUrl(defaultRemoteAddress()));
        this.buildDom();
        this.wireEvents();
        this.syncModeUi();
        this.renderAll();
    }
    transport() {
        return this.mode === "remote" ? this.remoteTransport : this.localTransport;
    }
    buildDom() {
        clearNode(this.root);
        const bar = el("div", "world-bar");
        const row1 = el("div", "world-bar-row");
        const modeSeg = el("div", "seg-group");
        modeSeg.setAttribute("role", "group");
        modeSeg.setAttribute("aria-label", "World execution mode");
        this.btnModeLocal = el("button", "seg-btn active", "Local Wasm");
        this.btnModeLocal.id = "world-mode-local";
        this.btnModeLocal.type = "button";
        this.btnModeRemote = el("button", "seg-btn", "Remote Server");
        this.btnModeRemote.id = "world-mode-remote";
        this.btnModeRemote.type = "button";
        modeSeg.append(this.btnModeLocal, this.btnModeRemote);
        this.remoteGroup = el("div", "world-remote-group hidden");
        this.remoteUrlInput = el("input", "input input-sm world-url-input");
        this.remoteUrlInput.id = "world-remote-url";
        this.remoteUrlInput.type = "text";
        this.remoteUrlInput.value = defaultRemoteAddress();
        this.remoteUrlInput.placeholder = "127.0.0.1:8080";
        this.remoteUrlInput.setAttribute("aria-label", "Remote world server address");
        this.remoteTokenInput = el("input", "input input-sm world-token-input");
        this.remoteTokenInput.id = "world-remote-token";
        this.remoteTokenInput.type = "password";
        this.remoteTokenInput.placeholder = "token";
        this.remoteTokenInput.autocomplete = "off";
        this.remoteTokenInput.setAttribute("aria-label", "Remote world bearer token");
        this.btnRemoteConnect = el("button", "btn btn-sm btn-primary", "Connect");
        this.btnRemoteConnect.id = "world-remote-connect";
        this.btnRemoteConnect.type = "button";
        this.remoteGroup.append(this.remoteUrlInput, this.remoteTokenInput, this.btnRemoteConnect);
        this.presetSelect = el("select", "select world-preset-select");
        this.presetSelect.id = "world-preset-select";
        this.presetSelect.setAttribute("aria-label", "World topology preset");
        for (const preset of WORLD_PRESETS) {
            const opt = el("option", undefined, preset.label);
            opt.value = preset.id;
            this.presetSelect.appendChild(opt);
        }
        this.btnPresetLoad = el("button", "btn btn-sm btn-primary", "Load Preset");
        this.btnPresetLoad.id = "world-preset-load";
        this.btnPresetLoad.type = "button";
        const specLabel = el("label", "btn btn-sm", "Upload Spec");
        specLabel.htmlFor = "world-spec-file";
        this.specFileInput = el("input", "sr-only");
        this.specFileInput.id = "world-spec-file";
        this.specFileInput.type = "file";
        this.specFileInput.accept = ".json,.toml";
        const importLabel = el("label", "btn btn-sm", "Import Snap");
        importLabel.htmlFor = "world-snap-import";
        this.importSnapInput = el("input", "sr-only");
        this.importSnapInput.id = "world-snap-import";
        this.importSnapInput.type = "file";
        const spacer = el("div", "world-spacer");
        this.timeReadout = el("span", "mono muted tabular world-time-readout", "0 ps");
        this.timeReadout.id = "world-sim-time";
        this.stateBadge = el("span", "world-state-badge is-idle", "Idle");
        this.stateBadge.id = "world-state-badge";
        row1.append(modeSeg, this.remoteGroup, this.presetSelect, this.btnPresetLoad, specLabel, this.specFileInput, importLabel, this.importSnapInput, spacer, this.timeReadout, this.stateBadge);
        const row2 = el("div", "world-bar-row");
        this.btnStart = el("button", "btn btn-sm btn-primary", "Start World");
        this.btnStart.id = "world-start";
        this.btnStart.type = "button";
        this.btnStop = el("button", "btn btn-sm", "Stop World");
        this.btnStop.id = "world-stop";
        this.btnStop.type = "button";
        this.btnStep = el("button", "btn btn-sm", "Step World");
        this.btnStep.id = "world-step";
        this.btnStep.type = "button";
        this.stepQuantaInput = el("input", "input input-sm world-num-sm tabular");
        this.stepQuantaInput.id = "world-step-quanta";
        this.stepQuantaInput.type = "number";
        this.stepQuantaInput.min = "1";
        this.stepQuantaInput.max = "10000";
        this.stepQuantaInput.value = "1";
        this.stepQuantaInput.setAttribute("aria-label", "Quanta per step");
        this.snapNameInput = el("input", "input input-sm world-snap-input");
        this.snapNameInput.id = "world-snap-name";
        this.snapNameInput.type = "text";
        this.snapNameInput.placeholder = "snapshot name";
        this.snapNameInput.setAttribute("aria-label", "Snapshot bookmark name");
        this.btnSnapshot = el("button", "btn btn-sm", "Snapshot World");
        this.btnSnapshot.id = "world-snapshot";
        this.btnSnapshot.type = "button";
        this.btnRestore = el("button", "btn btn-sm", "Restore World");
        this.btnRestore.id = "world-restore";
        this.btnRestore.type = "button";
        this.btnExport = el("button", "btn btn-sm", "Export Snap");
        this.btnExport.id = "world-export";
        this.btnExport.type = "button";
        this.btnReset = el("button", "btn btn-sm", "Reset");
        this.btnReset.id = "world-reset";
        this.btnReset.type = "button";
        row2.append(this.btnStart, this.btnStop, this.btnStep, this.stepQuantaInput, this.snapNameInput, this.btnSnapshot, this.btnRestore, this.btnExport, this.btnReset);
        bar.append(row1, row2);
        const body = el("div", "world-body");
        const canvasCol = el("div", "world-canvas-col");
        this.canvasStage = el("div", "world-canvas-stage");
        this.canvasStage.id = "world-canvas-stage";
        const shelf = el("div", "world-snap-shelf");
        const shelfHead = el("div", "world-snap-head");
        shelfHead.appendChild(el("span", "panel-label", "Snapshots"));
        this.snapCountEl = el("span", "mono muted tabular", "0 saved");
        shelfHead.appendChild(this.snapCountEl);
        this.snapListEl = el("div", "world-snap-list");
        this.snapListEl.id = "world-snap-list";
        shelf.append(shelfHead, this.snapListEl);
        canvasCol.append(this.canvasStage, shelf);
        this.inspectorEl = el("aside", "world-inspector");
        this.inspectorEl.id = "world-inspector";
        this.inspectorEl.setAttribute("aria-label", "World inspector");
        body.append(canvasCol, this.inspectorEl);
        this.root.append(bar, body);
    }
    wireEvents() {
        this.btnModeLocal.addEventListener("click", () => void this.setMode("local"));
        this.btnModeRemote.addEventListener("click", () => void this.setMode("remote"));
        this.btnRemoteConnect.addEventListener("click", () => void this.toggleRemoteConnection());
        this.btnPresetLoad.addEventListener("click", () => void this.loadSelectedPreset());
        this.specFileInput.addEventListener("change", () => {
            const file = this.specFileInput.files?.[0];
            this.specFileInput.value = "";
            if (file)
                void this.uploadSpecFile(file);
        });
        this.importSnapInput.addEventListener("change", () => {
            const file = this.importSnapInput.files?.[0];
            this.importSnapInput.value = "";
            if (file)
                void this.importSnapshotFile(file);
        });
        this.btnStart.addEventListener("click", () => void this.startWorld());
        this.btnStop.addEventListener("click", () => void this.stopWorld());
        this.btnStep.addEventListener("click", () => void this.stepWorld());
        this.btnSnapshot.addEventListener("click", () => void this.snapshotWorld());
        this.btnRestore.addEventListener("click", () => void this.restoreWorld());
        this.btnExport.addEventListener("click", () => void this.exportWorldSnapshot());
        this.btnReset.addEventListener("click", () => void this.resetWorld());
    }
    setVisible(next) {
        this.visible = next;
        if (next && this.mode === "remote" && this.remoteConnected) {
            this.scheduleRemotePoll(0);
        }
        else if (!next) {
            this.clearRemotePoll();
        }
    }
    async connectRemote(address, token) {
        const explicitTarget = (address !== undefined && address !== this.remoteUrlInput.value)
            || (token !== undefined && token !== this.remoteTokenInput.value);
        if (address !== undefined)
            this.remoteUrlInput.value = address;
        if (token !== undefined)
            this.remoteTokenInput.value = token;
        await this.setMode("remote");
        if (this.mode === "remote" && !this.remoteConnected && (!this.remoteConnecting || explicitTarget)) {
            await this.toggleRemoteConnection();
        }
    }
    async setMode(next) {
        if (this.mode === next)
            return;
        const epoch = ++this.remoteEpoch;
        this.remotePollGen += 1;
        this.clearRemotePoll();
        this.remoteConnected = false;
        this.remoteConnecting = false;
        this.mode = next;
        if (this.state.wasm) {
            await this.state.wasm.worldStopLoop();
            if (epoch !== this.remoteEpoch || this.mode !== next)
                return;
        }
        this.status = emptyWorldStatus();
        this.snapshots = [];
        this.selection = null;
        this.worldFrameGen += 1;
        this.chipFrames.clear();
        this.chipFrameLive.clear();
        this.syncModeUi();
        this.renderAll();
        if (next === "local" && this.state.wasm) {
            await this.refreshSafe();
        }
    }
    syncModeUi() {
        const isRemote = this.mode === "remote";
        this.btnModeLocal.classList.toggle("active", !isRemote);
        this.btnModeLocal.setAttribute("aria-pressed", String(!isRemote));
        this.btnModeRemote.classList.toggle("active", isRemote);
        this.btnModeRemote.setAttribute("aria-pressed", String(isRemote));
        this.remoteGroup.classList.toggle("hidden", !isRemote);
        this.btnRemoteConnect.textContent = this.remoteConnected ? "Disconnect" : "Connect";
    }
    clearRemotePoll() {
        if (this.remotePollTimer !== null) {
            clearTimeout(this.remotePollTimer);
            this.remotePollTimer = null;
        }
    }
    scheduleRemotePoll(delayMs) {
        this.clearRemotePoll();
        if (this.mode !== "remote" || !this.remoteConnected || !this.visible)
            return;
        this.remotePollTimer = setTimeout(() => {
            this.remotePollTimer = null;
            void this.pollRemote();
        }, delayMs);
    }
    async pollRemote() {
        if (this.mode !== "remote" || !this.remoteConnected || this.remoteBusyEpoch === this.remoteEpoch)
            return;
        const epoch = this.remoteEpoch;
        const pollGen = this.remotePollGen;
        this.remoteBusyEpoch = epoch;
        try {
            const nextStatus = await this.remoteTransport.status();
            if (this.mode !== "remote" || !this.remoteConnected || epoch !== this.remoteEpoch || pollGen !== this.remotePollGen)
                return;
            this.status = nextStatus;
            const target = this.activeSerialTarget();
            if (target) {
                const delta = await this.remoteTransport.serialDrain(target.machine, target.chip);
                if (this.mode !== "remote" || !this.remoteConnected || epoch !== this.remoteEpoch || pollGen !== this.remotePollGen)
                    return;
                if (delta.length > 0)
                    this.appendSerial(target.machine, target.chip, delta);
                if (this.chipFrameLive.has(serialKey(target.machine, target.chip))) {
                    await this.fetchChipFrame(target.machine, target.chip, false);
                    if (this.mode !== "remote" || !this.remoteConnected || epoch !== this.remoteEpoch || pollGen !== this.remotePollGen)
                        return;
                }
            }
            this.renderLiveUpdate(true);
        }
        catch (err) {
            if (this.mode === "remote" && this.remoteConnected && epoch === this.remoteEpoch) {
                this.hooks.setStatus(`Remote world poll failed: ${errorMessage(err)}`, true);
            }
        }
        finally {
            if (this.remoteBusyEpoch === epoch) {
                this.remoteBusyEpoch = -1;
            }
            if (this.mode === "remote" && this.remoteConnected && epoch === this.remoteEpoch && this.remotePollTimer === null) {
                this.scheduleRemotePoll(REMOTE_POLL_MS);
            }
        }
    }
    async toggleRemoteConnection() {
        if (this.remoteConnected) {
            this.remoteEpoch += 1;
            this.remotePollGen += 1;
            this.remoteConnected = false;
            this.remoteConnecting = false;
            this.clearRemotePoll();
            this.status = emptyWorldStatus();
            this.snapshots = [];
            this.selection = null;
            this.worldFrameGen += 1;
            this.chipFrames.clear();
            this.chipFrameLive.clear();
            this.syncModeUi();
            this.renderAll();
            this.hooks.setStatus("Disconnected from remote world server.");
            return;
        }
        const epoch = ++this.remoteEpoch;
        this.remotePollGen += 1;
        this.remoteConnecting = true;
        const base = resolveRemoteBaseUrl(this.remoteUrlInput.value);
        this.remoteTransport.configure(base, this.remoteTokenInput.value);
        try {
            const nextStatus = await this.remoteTransport.status();
            if (this.mode !== "remote" || this.remoteConnected || epoch !== this.remoteEpoch)
                return;
            const nextSnapshots = await this.remoteTransport.listSnapshots();
            if (this.mode !== "remote" || this.remoteConnected || epoch !== this.remoteEpoch)
                return;
            this.status = nextStatus;
            this.snapshots = nextSnapshots;
            this.remoteConnected = true;
            this.syncModeUi();
            this.renderAll();
            this.scheduleRemotePoll(REMOTE_POLL_MS);
            this.hooks.setStatus("Connected to remote world server.");
        }
        catch (err) {
            if (this.mode === "remote" && !this.remoteConnected && epoch === this.remoteEpoch) {
                this.hooks.setStatus(`Remote connect failed: ${errorMessage(err)}`, true);
            }
        }
        finally {
            if (epoch === this.remoteEpoch) {
                this.remoteConnecting = false;
            }
        }
    }
    async loadSelectedPreset() {
        const id = this.presetSelect.value;
        const preset = WORLD_PRESETS.find((p) => p.id === id) ?? WORLD_PRESETS[0];
        if (!preset)
            return;
        try {
            if (this.mode === "local" && this.state.isaIndex.length > 0) {
                for (const board of preset.requiredBoards) {
                    await this.hooks.ensureIsaForBoard(board);
                }
            }
            await this.loadSpecText(JSON.stringify(preset.spec), "json", preset.label, WORLD_PRESET_SEEDS[preset.id]);
        }
        catch (err) {
            this.hooks.setStatus(`Preset load failed: ${errorMessage(err)}`, true);
        }
    }
    async uploadSpecFile(file) {
        const format = file.name.toLowerCase().endsWith(".toml") ? "toml" : "json";
        try {
            const text = await file.text();
            await this.loadSpecText(text, format, file.name);
        }
        catch (err) {
            this.hooks.setStatus(`Spec upload failed: ${errorMessage(err)}`, true);
        }
    }
    async loadSpecText(text, format, label, seeds) {
        const startMode = this.mode;
        const epoch = startMode === "remote" ? ++this.remoteEpoch : this.remoteEpoch;
        const isStale = () => this.mode !== startMode || epoch !== this.remoteEpoch;
        if (startMode === "remote") {
            this.remoteConnecting = false;
            this.remotePollGen += 1;
            this.clearRemotePoll();
            const base = resolveRemoteBaseUrl(this.remoteUrlInput.value);
            this.remoteTransport.configure(base, this.remoteTokenInput.value);
        }
        try {
            await this.state.wasm?.worldStopLoop();
            if (isStale())
                return;
            this.serialLogs.clear();
            this.worldFrameGen += 1;
            this.chipFrames.clear();
            this.chipFrameLive.clear();
            this.selection = null;
            const transport = startMode === "remote" ? this.remoteTransport : this.localTransport;
            let nextStatus = await transport.loadSpec(text, format);
            if (isStale())
                return;
            if (startMode === "local" && seeds && seeds.length > 0) {
                for (const seed of seeds) {
                    const raw = hexToBytes(seed.hex);
                    if (!raw || raw.byteLength === 0)
                        continue;
                    const copy = new Uint8Array(new ArrayBuffer(raw.byteLength));
                    copy.set(raw);
                    await this.localTransport.loadChipImage(seed.machine, seed.chip, seed.loadAddr, copy.buffer);
                    if (isStale())
                        return;
                }
                nextStatus = await transport.status();
                if (isStale())
                    return;
            }
            else if (!nextStatus.active) {
                nextStatus = await transport.status();
                if (isStale())
                    return;
            }
            const nextSnapshots = await transport.listSnapshots();
            if (isStale())
                return;
            this.status = nextStatus;
            this.snapshots = nextSnapshots;
            if (startMode === "remote") {
                this.remoteConnected = true;
                this.syncModeUi();
                this.scheduleRemotePoll(REMOTE_POLL_MS);
            }
            this.renderAll();
            this.hooks.setStatus(`Loaded world: ${label}`);
        }
        catch (err) {
            if (startMode === "remote" && !isStale()) {
                this.resumeRemotePollIfIdle();
            }
            throw err;
        }
    }
    nextSnapName(prefix) {
        const typed = this.snapNameInput.value.trim();
        if (typed.length > 0 && prefix === "world")
            return typed;
        const name = `${prefix}-${this.snapCounter}`;
        this.snapCounter += 1;
        return name;
    }
    invalidateRemotePoll() {
        if (this.mode === "remote") {
            this.remotePollGen += 1;
            this.clearRemotePoll();
        }
    }
    resumeRemotePollIfIdle() {
        if (this.mode === "remote"
            && this.remoteConnected
            && this.remotePollTimer === null
            && this.remoteBusyEpoch !== this.remoteEpoch) {
            this.scheduleRemotePoll(REMOTE_POLL_MS);
        }
    }
    async startWorld() {
        this.invalidateRemotePoll();
        try {
            await this.transport().start();
            if (this.mode === "local" && this.state.wasm) {
                const quanta = clampPositiveInt(this.stepQuantaInput.value, 4, 256);
                await this.state.wasm.worldStartLoop(quanta, 16, this.activeSerialTarget());
            }
            await this.refresh();
            this.hooks.setStatus("World started.");
        }
        catch (err) {
            this.hooks.setStatus(`Start failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
    async stopWorld() {
        this.invalidateRemotePoll();
        try {
            await this.state.wasm?.worldStopLoop();
            await this.transport().stop();
            await this.refresh();
            this.hooks.setStatus("World stopped.");
        }
        catch (err) {
            this.hooks.setStatus(`Stop failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
    async stepWorld() {
        const quanta = clampPositiveInt(this.stepQuantaInput.value, 1, 10_000);
        this.invalidateRemotePoll();
        try {
            await this.transport().stepWorld(quanta);
            await this.refresh();
            this.hooks.setStatus(`Stepped world ${quanta} quantum/quanta.`);
        }
        catch (err) {
            this.hooks.setStatus(`Step failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
    async resetWorld() {
        this.invalidateRemotePoll();
        try {
            await this.state.wasm?.worldStopLoop();
            await this.transport().reset();
            this.serialLogs.clear();
            this.worldFrameGen += 1;
            this.chipFrames.clear();
            this.chipFrameLive.clear();
            await this.refresh();
            this.hooks.setStatus("World reset.");
        }
        catch (err) {
            this.hooks.setStatus(`Reset failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
    async snapshotWorld() {
        const name = this.nextSnapName("world");
        try {
            await this.transport().snapshot(name);
            this.snapNameInput.value = name;
            this.snapshots = await this.transport().listSnapshots();
            this.renderSnapshots();
            this.hooks.setStatus(`Saved world snapshot "${name}".`);
        }
        catch (err) {
            this.hooks.setStatus(`Snapshot failed: ${errorMessage(err)}`, true);
        }
    }
    async restoreWorld(explicitName) {
        const name = (explicitName ?? this.snapNameInput.value).trim();
        if (!name) {
            this.hooks.setStatus("Enter a snapshot name to restore.", true);
            return;
        }
        this.invalidateRemotePoll();
        try {
            await this.state.wasm?.worldStopLoop();
            await this.transport().restore(name);
            await this.refresh();
            this.hooks.setStatus(`Restored world snapshot "${name}".`);
        }
        catch (err) {
            this.hooks.setStatus(`Restore failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
    async exportWorldSnapshot(explicitName) {
        const name = (explicitName ?? this.snapNameInput.value).trim();
        if (!name) {
            this.hooks.setStatus("Enter a world snapshot name to export.", true);
            return;
        }
        try {
            const bytes = await this.transport().exportSnapshot(name);
            const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength));
            copy.set(bytes);
            downloadBlob(new Blob([copy], { type: "application/octet-stream" }), `${name}.gwsnap`);
            this.hooks.setStatus(`Exported snapshot "${name}" (${bytes.byteLength} B).`);
        }
        catch (err) {
            this.hooks.setStatus(`Export failed: ${errorMessage(err)}`, true);
        }
    }
    async importSnapshotFile(file) {
        const name = this.snapNameInput.value.trim() || file.name.replace(/\.gwsnap$/i, "") || "imported";
        try {
            const buf = await file.arrayBuffer();
            await this.transport().importSnapshot(name, buf);
            this.snapshots = await this.transport().listSnapshots();
            this.renderSnapshots();
            this.hooks.setStatus(`Imported snapshot "${name}".`);
        }
        catch (err) {
            this.hooks.setStatus(`Import failed: ${errorMessage(err)}`, true);
        }
    }
    async refresh() {
        const startMode = this.mode;
        const epoch = this.remoteEpoch;
        const gen = ++this.remotePollGen;
        if (startMode === "remote") {
            this.clearRemotePoll();
        }
        const transport = startMode === "remote" ? this.remoteTransport : this.localTransport;
        const nextStatus = await transport.status();
        if (this.mode !== startMode || epoch !== this.remoteEpoch || gen !== this.remotePollGen)
            return;
        this.status = nextStatus;
        const target = this.activeSerialTarget();
        if (target && this.status.active) {
            try {
                const delta = await transport.serialDrain(target.machine, target.chip);
                if (this.mode !== startMode || epoch !== this.remoteEpoch || gen !== this.remotePollGen)
                    return;
                if (delta.length > 0)
                    this.appendSerial(target.machine, target.chip, delta);
            }
            catch (err) {
                console.warn("serialDrain skipped", err);
            }
            if (this.chipFrameLive.has(serialKey(target.machine, target.chip))) {
                await this.fetchChipFrame(target.machine, target.chip, false);
            }
        }
        const nextSnapshots = this.status.active ? await transport.listSnapshots() : [];
        if (this.mode !== startMode || epoch !== this.remoteEpoch || gen !== this.remotePollGen)
            return;
        this.snapshots = nextSnapshots;
        this.renderAll();
        if (startMode === "remote" && this.remoteConnected) {
            this.scheduleRemotePoll(REMOTE_POLL_MS);
        }
    }
    async refreshSafe() {
        try {
            await this.refresh();
        }
        catch (err) {
            console.warn("world refresh skipped", err);
        }
    }
    handleWorldTick(tick) {
        if (this.mode !== "local")
            return;
        if (tick.status !== null && tick.status !== undefined) {
            this.status = normalizeWorldStatus(tick.status);
        }
        else if (!tick.running) {
            this.status = { ...this.status, stopped: true };
        }
        this.renderLiveUpdate(!tick.running);
    }
    handleWorldSerial(push) {
        const text = decoder.decode(new Uint8Array(push.data));
        if (text.length > 0) {
            this.appendSerial(push.machine, push.chip, text);
            if (this.liveRefs.serialLog) {
                const active = this.activeSerialTarget();
                if (active && active.machine === push.machine && active.chip === push.chip) {
                    this.liveRefs.serialLog.textContent = this.serialLogs.get(serialKey(push.machine, push.chip)) ?? "";
                    this.liveRefs.serialLog.scrollTop = this.liveRefs.serialLog.scrollHeight;
                }
            }
        }
    }
    handleWorldError(message) {
        this.hooks.setStatus(`World error: ${message}`, true);
        if (this.status.active) {
            this.status = { ...this.status, stopped: true };
            this.renderAll();
        }
    }
    appendSerial(machine, chip, text) {
        const key = serialKey(machine, chip);
        const combined = (this.serialLogs.get(key) ?? "") + text;
        this.serialLogs.set(key, combined.length > MAX_SERIAL_CHARS ? combined.slice(combined.length - MAX_SERIAL_CHARS) : combined);
    }
    activeSerialTarget() {
        if (this.selection && this.selection.kind === "chip") {
            return { machine: this.selection.machine, chip: this.selection.chipId };
        }
        return null;
    }
    setSelection(next) {
        this.selection = next;
        if (this.mode === "local" && this.state.wasm) {
            void this.state.wasm.worldSetSerialTarget(this.activeSerialTarget()).catch((err) => {
                console.warn("worldSetSerialTarget failed", err);
            });
        }
        this.renderCanvas();
        this.renderInspector();
    }
    renderHeaderStatus() {
        const active = this.status.active;
        const running = active && !this.status.stopped;
        const nextTime = active ? formatSimTimePs(this.status.nowPs) : "0 ps";
        if (this.timeReadout.textContent !== nextTime)
            this.timeReadout.textContent = nextTime;
        const nextPs = active ? this.status.nowPs.toString() : "0";
        if (this.timeReadout.dataset["simTimePs"] !== nextPs)
            this.timeReadout.dataset["simTimePs"] = nextPs;
        const nextCls = `world-state-badge ${active ? (running ? "is-running" : "is-stopped") : "is-idle"}`;
        if (this.stateBadge.className !== nextCls)
            this.stateBadge.className = nextCls;
        const nextLabel = active ? (running ? "Running" : "Stopped") : "Idle";
        if (this.stateBadge.textContent !== nextLabel)
            this.stateBadge.textContent = nextLabel;
        this.btnStart.disabled = !active || running;
        this.btnStop.disabled = !active || !running;
        this.btnStep.disabled = !active;
        this.btnSnapshot.disabled = !active;
        this.btnRestore.disabled = !active;
        this.btnExport.disabled = !active;
        this.btnReset.disabled = !active;
    }
    renderLiveUpdate(force) {
        const now = typeof performance !== "undefined" ? performance.now() : Date.now();
        if (!force && now - this.lastTickRenderMs < 15)
            return;
        this.lastTickRenderMs = now;
        this.renderHeaderStatus();
        this.renderCanvas(false);
        const sel = this.selection;
        if (sel && sel.kind === "chip") {
            const chip = this.status.machines
                .find((m) => m.name === sel.machine)
                ?.chips.find((c) => c.id === sel.chipId);
            if (chip) {
                if (this.liveRefs.chipState)
                    this.liveRefs.chipState.textContent = coreStateLabel(chip.state);
                if (this.liveRefs.chipDot)
                    this.liveRefs.chipDot.className = `status-dot dot-${chip.state}`;
                if (this.liveRefs.chipPc)
                    this.liveRefs.chipPc.textContent = chip.pc;
                if (this.liveRefs.chipIcount)
                    this.liveRefs.chipIcount.textContent = String(chip.icount);
                this.liveRefs.setPaused?.(chip.state === "paused");
                return;
            }
        }
        const activeEl = typeof document !== "undefined" ? document.activeElement : null;
        if (!activeEl || !this.inspectorEl.contains(activeEl)) {
            this.renderInspector();
            return;
        }
        if (sel && sel.kind === "machine") {
            const machine = this.status.machines.find((m) => m.name === sel.machine);
            if (machine)
                this.liveRefs.setPaused?.(machine.paused);
        }
        else if (sel && sel.kind === "cluster") {
            const cluster = this.status.machines
                .find((m) => m.name === sel.machine)
                ?.clusters.find((c) => c.name === sel.cluster);
            if (cluster)
                this.liveRefs.setPaused?.(cluster.paused);
        }
    }
    renderAll() {
        this.renderHeaderStatus();
        this.renderCanvas(true);
        this.renderSnapshots();
        this.renderInspector();
    }
    renderCanvas(force = false) {
        const sig = worldCanvasSignature(this.status, this.selection);
        if (!force && sig === this.lastCanvasSig) {
            syncWorldSvgMetrics(this.canvasStage, this.status);
            return;
        }
        this.lastCanvasSig = sig;
        renderWorldSvg(this.canvasStage, this.status, this.selection, (sel) => this.setSelection(sel));
    }
    renderSnapshots() {
        const sig = this.snapshots.map((s) => `${s.scope}\0${s.name}\0${s.machine ?? ""}\0${s.target ?? ""}`).join("\n");
        if (sig === this.lastSnapshotsSig)
            return;
        this.lastSnapshotsSig = sig;
        clearNode(this.snapListEl);
        this.snapCountEl.textContent = `${this.snapshots.length} saved`;
        if (this.snapshots.length === 0) {
            this.snapListEl.appendChild(el("span", "muted", "No bookmarks yet."));
            return;
        }
        for (const snap of this.snapshots) {
            const chip = el("div", "world-snap-item");
            chip.appendChild(el("span", "world-snap-scope", snap.scope === "chip" ? "core" : snap.scope));
            const nm = el("span", "world-snap-name mono", snap.name);
            nm.title = snap.machine ? `${snap.name} (${snap.machine})` : snap.name;
            chip.appendChild(nm);
            const restoreBtn = el("button", "collab-link", "Restore");
            restoreBtn.type = "button";
            restoreBtn.addEventListener("click", () => void this.restoreBookmark(snap));
            chip.appendChild(restoreBtn);
            if (snap.scope === "world") {
                const expBtn = el("button", "collab-link", "Export");
                expBtn.type = "button";
                expBtn.addEventListener("click", () => void this.exportWorldSnapshot(snap.name));
                chip.appendChild(expBtn);
            }
            this.snapListEl.appendChild(chip);
        }
    }
    async restoreBookmark(snap) {
        try {
            if (snap.scope === "world") {
                await this.restoreWorld(snap.name);
                return;
            }
            const hasTarget = (snap.scope === "machine" && Boolean(snap.machine))
                || (snap.scope === "cluster" && Boolean(snap.machine && snap.target))
                || (snap.scope === "chip" && Boolean(snap.machine) && snap.target !== null);
            if (!hasTarget) {
                this.hooks.setStatus(`Select target to restore ${snap.scope} snapshot "${snap.name}".`, true);
                return;
            }
            this.invalidateRemotePoll();
            if (snap.scope === "machine" && snap.machine) {
                await this.transport().restoreMachine(snap.name, snap.machine);
            }
            else if (snap.scope === "cluster" && snap.machine && snap.target) {
                await this.transport().restoreCluster(snap.name, snap.machine, snap.target);
            }
            else if (snap.scope === "chip" && snap.machine && snap.target !== null) {
                await this.transport().restoreChip(snap.name, snap.machine, Number.parseInt(snap.target, 10) || 0);
            }
            await this.refresh();
            this.hooks.setStatus(`Restored ${snap.scope} snapshot "${snap.name}".`);
        }
        catch (err) {
            this.hooks.setStatus(`Restore failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
    drawChipFrame(machine, chip, buf) {
        const frame = decodeGdfb(buf);
        if (!frame)
            return false;
        const active = this.activeSerialTarget();
        if (!active || active.machine !== machine || active.chip !== chip)
            return true;
        const canvas = this.liveRefs.frameCanvas;
        if (!canvas)
            return true;
        const ctx2d = canvas.getContext("2d", { alpha: false });
        if (!ctx2d)
            return false;
        if (canvas.width !== frame.width || canvas.height !== frame.height) {
            canvas.width = frame.width;
            canvas.height = frame.height;
            ctx2d.imageSmoothingEnabled = false;
        }
        const img = ctx2d.createImageData(frame.width, frame.height);
        img.data.set(frame.rgba);
        ctx2d.putImageData(img, 0, 0);
        canvas.classList.remove("hidden");
        if (this.liveRefs.frameMeta) {
            this.liveRefs.frameMeta.textContent = `${frame.width}×${frame.height}`;
        }
        return true;
    }
    async fetchChipFrame(machine, chip, manual) {
        const key = serialKey(machine, chip);
        const frameGen = this.worldFrameGen;
        const startMode = this.mode;
        try {
            const buf = await this.transport().fetchFrame(machine, chip);
            if (this.worldFrameGen !== frameGen || this.mode !== startMode)
                return;
            if (buf && this.drawChipFrame(machine, chip, buf)) {
                this.chipFrames.set(key, buf);
                this.chipFrameLive.add(key);
                if (manual) {
                    this.hooks.setStatus(`Fetched framebuffer from ${machine} core ${chip}.`);
                }
                return;
            }
            if (manual) {
                if (this.liveRefs.frameMeta && !this.chipFrames.has(key)) {
                    this.liveRefs.frameMeta.textContent = "no frame";
                }
                this.hooks.setStatus(`No framebuffer output on ${machine} core ${chip}.`);
            }
        }
        catch (err) {
            if (this.worldFrameGen !== frameGen || this.mode !== startMode)
                return;
            if (manual) {
                this.hooks.setStatus(`Frame fetch failed: ${errorMessage(err)}`, true);
            }
        }
    }
    renderInspector() {
        this.liveRefs = renderWorldInspector(this.inspectorEl, this.status, this.selection, {
            transport: () => this.transport(),
            runAction: (fn, okMsg) => this.runAction(fn, okMsg),
            reportError: (msg) => this.hooks.setStatus(msg, true),
            select: (next) => this.setSelection(next),
            nextSnapName: (prefix) => this.nextSnapName(prefix),
            readSerial: (machine, chip) => this.serialLogs.get(serialKey(machine, chip)) ?? "",
            clearSerial: (machine, chip) => {
                this.serialLogs.delete(serialKey(machine, chip));
            },
            fetchFrame: (machine, chip, manual) => this.fetchChipFrame(machine, chip, manual),
        });
        const active = this.activeSerialTarget();
        if (active) {
            const cached = this.chipFrames.get(serialKey(active.machine, active.chip));
            if (cached) {
                this.drawChipFrame(active.machine, active.chip, cached);
            }
        }
    }
    async runAction(fn, okMsg) {
        this.invalidateRemotePoll();
        try {
            await fn();
            await this.refresh();
            this.hooks.setStatus(okMsg);
        }
        catch (err) {
            this.hooks.setStatus(`Action failed: ${errorMessage(err)}`, true);
            this.resumeRemotePollIfIdle();
        }
    }
}
