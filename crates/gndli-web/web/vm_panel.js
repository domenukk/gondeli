// SPDX-License-Identifier: MIT OR Apache-2.0
// Controller for the Display tab: Browser VM (local Wasm), Live Server (/workbench/ws),
// serial console, layout toggles (Display / Split / Console), and kernel catalog.
import { BUILTIN_VM_DEMOS, findBuiltinVmDemo, matchInitrdForKernel, } from "./demos.js";
import { clearNode, downloadBlob, el } from "./dom.js";
import { fetchKernelBlob, matchIsaForBoard } from "./idb_cache.js";
import { WorkbenchPlayer, defaultWorkbenchWsUrl } from "./player.js";
import { SerialTerminal } from "./terminal.js";
import { bytesToHex, errorMessage, hexToBytes } from "./wasm.js";
const VALID_BOARDS = [
    "aarch64_virt",
    "riscv64_virt",
    "arm_virt",
    "x86_64_pc",
    "cortex_m33_tz",
];
function isBoardId(val) {
    return VALID_BOARDS.includes(val);
}
function parseRes(raw) {
    const parts = raw.split("x");
    const w = Number.parseInt(parts[0] ?? "640", 10) || 640;
    const h = Number.parseInt(parts[1] ?? "480", 10) || 480;
    return { width: Math.max(64, Math.min(1920, w)), height: Math.max(64, Math.min(1080, h)) };
}
function formatInsns(n) {
    if (n >= 1_000_000_000)
        return `${(n / 1_000_000_000).toFixed(2)}B`;
    if (n >= 1_000_000)
        return `${(n / 1_000_000).toFixed(2)}M`;
    if (n >= 1_000)
        return `${(n / 1_000).toFixed(1)}K`;
    return String(n);
}
export class DisplayPanel {
    state;
    dom;
    hooks;
    player = null;
    terminal = null;
    mode = "local";
    vmBooted = false;
    vmRunning = false;
    kernelStaged = false;
    activeBuiltinDemo = null;
    lastBootParams = null;
    lastWsTelemetry = null;
    lastSysTick = null;
    localFrames = 0;
    vmDtbFile = null;
    vmRegsBtn = null;
    vmSnapBtn = null;
    vmRestoreBtn = null;
    vmRestoreFile = null;
    vmRegsPanel = null;
    vmRegsMeta = null;
    vmRegsList = null;
    vmRegsOpen = false;
    vmSnapBusy = false;
    constructor(state, dom, hooks) {
        this.state = state;
        this.dom = dom;
        this.hooks = hooks;
        if (dom.playerTerminal) {
            this.terminal = new SerialTerminal(dom.playerTerminal, (bytes) => this.handleSerialInput(bytes));
        }
        if (dom.playerCanvas) {
            this.player = new WorkbenchPlayer(dom.playerCanvas, {
                notify: (t) => {
                    this.lastWsTelemetry = t;
                    this.renderStatus();
                },
                notifyError: (msg) => this.hooks.setStatus(msg, true),
                onSerialRx: (bytes) => this.terminal?.writeBytes(bytes),
                onLocalKey: (code, value) => this.sendLocalKey(code, value),
                onLocalPointer: (ev) => this.sendLocalPointer(ev),
            });
        }
        this.wireControls();
        this.setMode("local");
        this.setLayout("split");
    }
    wireControls() {
        const { dom } = this;
        if (dom.playerUrl) {
            dom.playerUrl.value = defaultWorkbenchWsUrl();
        }
        dom.playerModeLocal?.addEventListener("click", () => this.setMode("local"));
        dom.playerModeWs?.addEventListener("click", () => this.setMode("ws"));
        for (const btn of document.querySelectorAll("[data-display-layout]")) {
            btn.addEventListener("click", () => {
                const next = btn.dataset.displayLayout;
                if (next === "display" || next === "split" || next === "console") {
                    this.setLayout(next);
                }
            });
        }
        dom.playerToggle?.addEventListener("click", () => {
            if (!this.player || !dom.playerUrl)
                return;
            if (this.player.isConnected()) {
                this.player.disconnect();
            }
            else {
                this.player.connect(dom.playerUrl.value);
            }
        });
        dom.playerMute?.addEventListener("click", () => {
            this.player?.toggleMute();
        });
        dom.playerInputMode?.addEventListener("click", () => {
            if (!this.player)
                return;
            this.player.toggleInputMode();
            this.syncInputModeButton();
        });
        dom.playerFullscreen?.addEventListener("click", () => {
            const target = dom.playerBody ?? dom.playerStage;
            if (!target)
                return;
            if (document.fullscreenElement) {
                void document.exitFullscreen().catch((err) => {
                    console.warn("exitFullscreen failed", err);
                });
            }
            else {
                void target.requestFullscreen().catch((err) => {
                    console.warn("requestFullscreen failed", err);
                });
            }
        });
        dom.playerTermClear?.addEventListener("click", () => this.terminal?.clear());
        dom.vmKernelSelect?.addEventListener("change", () => {
            const filename = dom.vmKernelSelect?.value ?? "";
            if (!filename)
                return;
            const builtin = findBuiltinVmDemo(filename);
            if (builtin) {
                void this.selectBuiltinDemo(builtin);
                return;
            }
            const entry = this.state.kernelIndex.find((k) => k.filename === filename);
            if (entry)
                void this.selectCatalogKernel(entry);
        });
        dom.vmKernelFile?.addEventListener("change", () => {
            const file = dom.vmKernelFile?.files?.[0];
            if (dom.vmKernelFile)
                dom.vmKernelFile.value = "";
            if (file)
                void this.uploadKernelFile(file);
        });
        dom.vmInitrdFile?.addEventListener("change", () => {
            const file = dom.vmInitrdFile?.files?.[0];
            if (dom.vmInitrdFile)
                dom.vmInitrdFile.value = "";
            if (file)
                void this.uploadInitrdFile(file);
        });
        this.mountExtraVmControls();
        dom.vmBoot?.addEventListener("click", () => void this.bootVm());
        dom.vmPause?.addEventListener("click", () => void this.togglePauseVm());
        dom.vmReset?.addEventListener("click", () => void this.resetVm());
    }
    mountExtraVmControls() {
        const { dom } = this;
        if (dom.vmInitrdFile?.parentElement) {
            const dtbLabel = el("label", "btn btn-sm", "DTB");
            dtbLabel.htmlFor = "vm-dtb-file";
            dtbLabel.title = "Upload optional device tree blob (.dtb)";
            const dtbInput = el("input", "sr-only");
            dtbInput.id = "vm-dtb-file";
            dtbInput.type = "file";
            dtbInput.accept = ".dtb,.bin";
            dtbInput.addEventListener("change", () => {
                const file = dtbInput.files?.[0];
                dtbInput.value = "";
                if (file)
                    void this.uploadDtbFile(file);
            });
            dom.vmInitrdFile.insertAdjacentElement("afterend", dtbLabel);
            dtbLabel.insertAdjacentElement("afterend", dtbInput);
            this.vmDtbFile = dtbInput;
        }
        const actionGroup = dom.vmReset?.parentElement;
        if (actionGroup) {
            const btnRegs = el("button", "btn btn-sm", "Regs");
            btnRegs.id = "vm-regs-toggle";
            btnRegs.type = "button";
            btnRegs.disabled = true;
            btnRegs.setAttribute("aria-pressed", "false");
            btnRegs.title = "Inspect full-system CPU registers";
            btnRegs.addEventListener("click", () => void this.toggleSysRegs());
            this.vmRegsBtn = btnRegs;
            const btnSnap = el("button", "btn btn-sm", "Snap");
            btnSnap.id = "vm-snapshot";
            btnSnap.type = "button";
            btnSnap.disabled = true;
            btnSnap.title = "Save full-system VM snapshot (.gsnap)";
            btnSnap.addEventListener("click", () => void this.saveVmSnapshot());
            this.vmSnapBtn = btnSnap;
            const restoreBtn = el("button", "btn btn-sm", "Load");
            restoreBtn.id = "vm-restore";
            restoreBtn.type = "button";
            restoreBtn.disabled = true;
            restoreBtn.title = "Restore full-system VM snapshot (.gsnap)";
            const restoreInput = el("input", "sr-only");
            restoreInput.id = "vm-restore-file";
            restoreInput.type = "file";
            restoreInput.accept = ".gsnap,.bin";
            restoreInput.disabled = true;
            restoreBtn.addEventListener("click", () => {
                if (!restoreBtn.disabled)
                    restoreInput.click();
            });
            restoreInput.addEventListener("change", () => {
                const file = restoreInput.files?.[0];
                restoreInput.value = "";
                if (file)
                    void this.restoreVmSnapshot(file);
            });
            this.vmRestoreBtn = restoreBtn;
            this.vmRestoreFile = restoreInput;
            actionGroup.append(btnRegs, btnSnap, restoreBtn, restoreInput);
        }
        if (dom.panePlayer && dom.playerBody) {
            const panel = el("section", "world-snap-shelf hidden");
            panel.id = "vm-regs-panel";
            panel.setAttribute("aria-label", "Full-system CPU registers");
            const head = el("div", "world-snap-head");
            const title = el("span", "panel-label", "VM Registers");
            const meta = el("span", "mono muted tabular", "idle");
            const refreshBtn = el("button", "collab-link", "Refresh");
            refreshBtn.id = "vm-regs-refresh";
            refreshBtn.type = "button";
            refreshBtn.addEventListener("click", () => void this.refreshSysRegs());
            head.append(title, meta, refreshBtn);
            const list = el("div", "world-snap-list mono tabular");
            list.id = "vm-regs-list";
            panel.append(head, list);
            dom.panePlayer.insertBefore(panel, dom.playerBody);
            this.vmRegsPanel = panel;
            this.vmRegsMeta = meta;
            this.vmRegsList = list;
        }
    }
    setMode(next) {
        this.mode = next;
        const isLocal = next === "local";
        this.dom.playerModeLocal?.classList.toggle("active", isLocal);
        this.dom.playerModeLocal?.setAttribute("aria-pressed", String(isLocal));
        this.dom.playerModeWs?.classList.toggle("active", !isLocal);
        this.dom.playerModeWs?.setAttribute("aria-pressed", String(!isLocal));
        this.dom.playerLocalControls?.classList.toggle("hidden", !isLocal);
        this.dom.playerWsControls?.classList.toggle("hidden", isLocal);
        this.vmRegsPanel?.classList.toggle("hidden", !isLocal || !this.vmRegsOpen);
        if (isLocal) {
            this.player?.setInputMode("kbd");
        }
        this.syncInputModeButton();
        this.renderStatus();
    }
    setLayout(next) {
        if (this.dom.playerBody) {
            this.dom.playerBody.classList.remove("layout-display", "layout-split", "layout-console");
            this.dom.playerBody.classList.add(`layout-${next}`);
        }
        for (const btn of document.querySelectorAll("[data-display-layout]")) {
            const active = btn.dataset.displayLayout === next;
            btn.classList.toggle("active", active);
            btn.setAttribute("aria-pressed", String(active));
        }
    }
    populateKernelIndex(entries) {
        const sel = this.dom.vmKernelSelect;
        if (!sel)
            return;
        clearNode(sel);
        const kernels = entries.filter((e) => e.kind !== "initrd" && e.kind !== "dtb");
        const placeholder = el("option", undefined, "Select image…");
        placeholder.value = "";
        sel.appendChild(placeholder);
        for (const entry of kernels) {
            const label = entry.name ?? entry.filename;
            const opt = el("option", undefined, entry.board ? `${label} (${entry.board})` : label);
            opt.value = entry.filename;
            sel.appendChild(opt);
        }
        for (const demo of BUILTIN_VM_DEMOS) {
            const opt = el("option", undefined, demo.label);
            opt.value = demo.id;
            sel.appendChild(opt);
        }
        sel.classList.remove("hidden");
    }
    async selectBuiltinDemo(demo) {
        if (!this.state.wasm)
            return;
        const raw = hexToBytes(demo.hex);
        if (!raw || raw.byteLength === 0)
            return;
        try {
            if (this.dom.vmBoard)
                this.dom.vmBoard.value = demo.board;
            if (this.dom.vmRam)
                this.dom.vmRam.value = String(demo.ramMb);
            if (this.dom.vmRes)
                this.dom.vmRes.value = `${demo.width}x${demo.height}`;
            if (this.dom.vmRaw)
                this.dom.vmRaw.checked = true;
            await this.state.wasm.callBin("sys_upload_kernel", { name: demo.id }, raw);
            await this.state.wasm.dispatch("sys_upload_initrd", { bytes_hex: "" });
            this.activeBuiltinDemo = demo;
            this.kernelStaged = true;
            if (this.dom.vmKernelLabel)
                this.dom.vmKernelLabel.textContent = demo.label;
            this.hooks.setStatus(`Staged ${demo.label}`);
            this.syncVmButtons();
        }
        catch (err) {
            this.hooks.setStatus(`Demo stage failed: ${errorMessage(err)}`, true);
        }
    }
    async selectCatalogKernel(entry) {
        if (!this.state.wasm)
            return;
        try {
            this.hooks.setStatus(`Fetching ${entry.filename}…`);
            this.activeBuiltinDemo = null;
            if (entry.board && isBoardId(entry.board) && this.dom.vmBoard) {
                this.dom.vmBoard.value = entry.board;
            }
            if (typeof entry.is_raw_bin === "boolean" && this.dom.vmRaw) {
                this.dom.vmRaw.checked = entry.is_raw_bin;
            }
            else if (this.dom.vmRaw) {
                this.dom.vmRaw.checked = entry.kind === "raw" || entry.filename.endsWith(".bin");
            }
            if (entry.kind === "kernel" && this.dom.vmRam) {
                const curRam = Number.parseInt(this.dom.vmRam.value, 10) || 32;
                if (curRam < 64)
                    this.dom.vmRam.value = "64";
            }
            const buf = await fetchKernelBlob(entry.filename);
            await this.state.wasm.callBin("sys_upload_kernel", { name: entry.filename }, buf);
            let labelText = entry.filename;
            const initrd = matchInitrdForKernel(this.state.kernelIndex, entry);
            if (initrd) {
                const rdBuf = await fetchKernelBlob(initrd.filename);
                await this.state.wasm.callBin("sys_upload_initrd", { name: initrd.filename }, rdBuf);
                labelText = `${entry.filename} + ${initrd.filename}`;
            }
            else {
                await this.state.wasm.dispatch("sys_upload_initrd", { bytes_hex: "" });
            }
            this.kernelStaged = true;
            if (this.dom.vmKernelLabel)
                this.dom.vmKernelLabel.textContent = labelText;
            this.hooks.setStatus(`Staged kernel ${labelText}`);
            this.syncVmButtons();
        }
        catch (err) {
            this.hooks.setStatus(`Kernel load failed: ${errorMessage(err)}`, true);
        }
    }
    async uploadKernelFile(file) {
        if (!this.state.wasm)
            return;
        try {
            this.activeBuiltinDemo = null;
            const buf = await file.arrayBuffer();
            await this.state.wasm.callBin("sys_upload_kernel", { name: file.name }, buf);
            this.kernelStaged = true;
            if (this.dom.vmRaw && file.name.endsWith(".bin")) {
                this.dom.vmRaw.checked = true;
            }
            if (this.dom.vmKernelLabel)
                this.dom.vmKernelLabel.textContent = file.name;
            this.hooks.setStatus(`Staged kernel ${file.name}`);
            this.syncVmButtons();
        }
        catch (err) {
            this.hooks.setStatus(`Kernel upload failed: ${errorMessage(err)}`, true);
        }
    }
    async uploadInitrdFile(file) {
        if (!this.state.wasm)
            return;
        try {
            const buf = await file.arrayBuffer();
            const res = await this.state.wasm.callBin("sys_upload_initrd", { name: file.name }, buf);
            this.hooks.setStatus(`Staged initrd ${file.name} (${res.bytes} B)`);
        }
        catch (err) {
            this.hooks.setStatus(`Initrd upload failed: ${errorMessage(err)}`, true);
        }
    }
    async uploadDtbFile(file) {
        if (!this.state.wasm)
            return;
        try {
            const buf = await file.arrayBuffer();
            const res = await this.state.wasm.callBin("sys_upload_dtb", { name: file.name }, buf);
            if (this.vmDtbFile)
                this.vmDtbFile.dataset["staged"] = file.name;
            this.hooks.setStatus(`Staged DTB ${file.name} (${res.bytes} B)`);
        }
        catch (err) {
            this.hooks.setStatus(`DTB upload failed: ${errorMessage(err)}`, true);
        }
    }
    async toggleSysRegs() {
        if (!this.vmBooted)
            return;
        this.vmRegsOpen = !this.vmRegsOpen;
        this.vmRegsBtn?.setAttribute("aria-pressed", String(this.vmRegsOpen));
        this.vmRegsPanel?.classList.toggle("hidden", this.mode !== "local" || !this.vmRegsOpen);
        if (this.vmRegsOpen) {
            await this.refreshSysRegs();
        }
    }
    async refreshSysRegs() {
        const wasm = this.state.wasm;
        if (!wasm || !this.vmBooted)
            return null;
        try {
            const data = await wasm.dispatch("sys_regs", {});
            if (this.vmRegsMeta) {
                const board = data.board ?? "vm";
                const stateTag = data.halted ? "halted" : (data.waiting_for_irq ? "wfi" : data.exit);
                this.vmRegsMeta.textContent =
                    `${board} · pc ${data.pc} · priv ${data.priv_level} · ${formatInsns(data.total_insns)} · ${stateTag}`;
            }
            if (this.vmRegsList) {
                clearNode(this.vmRegsList);
                const entries = Object.entries(data.regs ?? {});
                if (entries.length === 0) {
                    this.vmRegsList.appendChild(el("span", "muted", "No registers reported."));
                }
                else {
                    for (const [name, val] of entries) {
                        const chip = el("div", "world-snap-item");
                        chip.append(el("span", "world-snap-scope", name), el("span", "world-snap-name mono", val));
                        this.vmRegsList.appendChild(chip);
                    }
                }
            }
            return data;
        }
        catch (err) {
            this.hooks.setStatus(`VM registers failed: ${errorMessage(err)}`, true);
            return null;
        }
    }
    async saveVmSnapshot() {
        const wasm = this.state.wasm;
        if (!wasm || !this.vmBooted || this.vmSnapBusy)
            return null;
        this.vmSnapBusy = true;
        this.syncVmButtons();
        const wasRunning = this.vmRunning;
        try {
            if (wasRunning) {
                await wasm.sysStopLoop();
                this.vmRunning = false;
            }
            const needHex = !wasm.capabilities.hasTakeBlob;
            const meta = await wasm.dispatch("sys_snapshot", needHex ? { hex: true } : {});
            let bytes = null;
            if (meta.blob_ready && wasm.capabilities.hasTakeBlob) {
                const blob = await wasm.takeBlob();
                if (blob && blob.byteLength > 0)
                    bytes = new Uint8Array(blob);
            }
            if (!bytes && typeof meta.bytes_hex === "string" && meta.bytes_hex.length > 0) {
                bytes = hexToBytes(meta.bytes_hex);
            }
            if (!bytes || bytes.byteLength === 0) {
                throw new Error("No VM snapshot bytes returned");
            }
            const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength));
            copy.set(bytes);
            const board = this.lastBootParams?.board ?? "vm";
            downloadBlob(new Blob([copy], { type: "application/octet-stream" }), `${board}-snapshot.gsnap`);
            this.hooks.setStatus(`Saved VM snapshot (${bytes.byteLength} B)`);
            return bytes;
        }
        catch (err) {
            this.hooks.setStatus(`VM snapshot failed: ${errorMessage(err)}`, true);
            return null;
        }
        finally {
            this.vmSnapBusy = false;
            if (wasRunning && this.vmBooted) {
                this.vmRunning = true;
                this.player?.setLocalActive(true);
                await wasm.sysStartLoop(64, 250_000);
            }
            this.syncVmButtons();
            this.renderStatus();
        }
    }
    async restoreVmSnapshot(file) {
        const wasm = this.state.wasm;
        if (!wasm || !this.vmBooted) {
            this.hooks.setStatus("Boot a VM before restoring a snapshot.", true);
            return;
        }
        if (this.vmSnapBusy)
            return;
        this.vmSnapBusy = true;
        this.syncVmButtons();
        const wasRunning = this.vmRunning;
        try {
            const buf = await file.arrayBuffer();
            await wasm.sysStopLoop();
            this.vmRunning = false;
            const res = await wasm.callBin("sys_restore", {}, buf);
            const frame = await wasm.sysFrame();
            if (frame && frame.byteLength > 0 && this.player?.presentRawGdfb(frame)) {
                this.localFrames += 1;
            }
            if (this.vmRegsOpen) {
                await this.refreshSysRegs();
            }
            if (wasRunning) {
                this.vmRunning = true;
                this.player?.setLocalActive(true);
                await wasm.sysStartLoop(64, 250_000);
            }
            this.hooks.setStatus(`Restored VM snapshot ${file.name} (${res.bytes} B)`);
        }
        catch (err) {
            this.hooks.setStatus(`VM restore failed: ${errorMessage(err)}`, true);
        }
        finally {
            this.vmSnapBusy = false;
            this.syncVmButtons();
            this.renderStatus();
        }
    }
    async bootVm() {
        const wasm = this.state.wasm;
        if (!wasm)
            return;
        const rawBoard = this.dom.vmBoard?.value ?? "aarch64_virt";
        const board = isBoardId(rawBoard) ? rawBoard : "aarch64_virt";
        const ramMb = Number.parseInt(this.dom.vmRam?.value ?? "32", 10) || 32;
        const { width, height } = parseRes(this.dom.vmRes?.value ?? "640x480");
        const isRaw = Boolean(this.dom.vmRaw?.checked);
        if (!this.kernelStaged) {
            this.hooks.setStatus("Pick or select a kernel image first.", true);
            return;
        }
        try {
            if (this.vmRunning) {
                await wasm.sysStopLoop();
                this.vmRunning = false;
                this.player?.setLocalActive(false);
            }
            if (!this.state.info?.isa_loaded || !this.isaMatchesBoard(board)) {
                const entry = matchIsaForBoard(this.state.isaIndex, board);
                if (entry) {
                    this.hooks.setStatus(`Loading ISA ${entry.language_id}…`);
                    await this.hooks.ensureIsaForEntry(board);
                }
            }
            const demo = this.activeBuiltinDemo;
            const useBuiltinFb = demo !== null && demo.board === board && isRaw;
            const params = {
                board,
                ram_mb: ramMb,
                width: useBuiltinFb ? demo.width : width,
                height: useBuiltinFb ? demo.height : height,
                enable_gpu: !useBuiltinFb,
                enable_input: !useBuiltinFb,
                enable_simplefb: useBuiltinFb || board !== "cortex_m33_tz",
                is_raw_bin: isRaw,
            };
            if (useBuiltinFb) {
                params.simplefb_base = demo.simplefbBase;
                params.simplefb_format = demo.simplefbFormat;
            }
            this.terminal?.clear();
            this.player?.clearScreen();
            this.localFrames = 0;
            this.lastBootParams = params;
            await wasm.dispatch("sys_boot", params);
            this.vmBooted = true;
            this.vmRunning = true;
            this.player?.setLocalActive(true);
            await wasm.sysStartLoop(64, 250_000);
            this.hooks.setStatus(`Booted ${board} (${ramMb} MiB, ${width}×${height})`);
            this.syncVmButtons();
            this.renderStatus();
            if (this.vmRegsOpen)
                void this.refreshSysRegs();
        }
        catch (err) {
            this.vmRunning = false;
            this.player?.setLocalActive(false);
            this.hooks.setStatus(`VM boot failed: ${errorMessage(err)}`, true);
            this.syncVmButtons();
        }
    }
    isaMatchesBoard(board) {
        const arch = (this.state.info?.isa_arch ?? "").toLowerCase();
        const langId = this.state.info?.isa_language_id ?? "";
        if (!arch && !langId)
            return false;
        let bits = this.state.isaAddrBits ?? this.state.info?.isa_addr_bits ?? 0;
        if (bits === 0) {
            if (langId.includes(":64:"))
                bits = 64;
            else if (langId.includes(":32:"))
                bits = 32;
        }
        if (board === "aarch64_virt") {
            return (arch.includes("aarch64") || arch.includes("arm64")) && bits !== 32;
        }
        if (board === "riscv64_virt") {
            return arch.includes("riscv") && (bits === 64 || arch.includes("64") || langId.includes(":64:"));
        }
        if (board === "x86_64_pc") {
            return arch.includes("x86") && (bits === 64 || arch.includes("64") || langId.includes(":64:"));
        }
        return arch.includes("arm") && !arch.includes("64") && bits !== 64;
    }
    async togglePauseVm() {
        const wasm = this.state.wasm;
        if (!wasm || !this.vmBooted)
            return;
        if (this.vmRunning) {
            await wasm.sysStopLoop();
            this.vmRunning = false;
            this.player?.setLocalActive(false);
            if (this.vmRegsOpen)
                void this.refreshSysRegs();
        }
        else {
            this.vmRunning = true;
            this.player?.setLocalActive(true);
            await wasm.sysStartLoop(64, 250_000);
        }
        this.syncVmButtons();
        this.renderStatus();
    }
    async resetVm() {
        const wasm = this.state.wasm;
        if (!wasm || !this.vmBooted)
            return;
        try {
            await wasm.sysStopLoop();
            this.terminal?.clear();
            this.player?.clearScreen();
            this.localFrames = 0;
            if (this.lastBootParams) {
                await wasm.dispatch("sys_boot", this.lastBootParams);
            }
            else {
                await wasm.dispatch("sys_reset", {});
            }
            this.vmRunning = true;
            this.player?.setLocalActive(true);
            await wasm.sysStartLoop(64, 250_000);
            this.hooks.setStatus("VM reset.");
            this.syncVmButtons();
            if (this.vmRegsOpen)
                void this.refreshSysRegs();
        }
        catch (err) {
            this.hooks.setStatus(`VM reset failed: ${errorMessage(err)}`, true);
        }
    }
    handleSysFrame(push) {
        if (this.player?.presentRawGdfb(push.frame)) {
            this.localFrames += 1;
            if (this.localFrames === 1)
                this.renderStatus();
        }
    }
    handleSysSerial(bytes) {
        this.terminal?.writeBytes(bytes);
    }
    handleSysTick(tick) {
        this.lastSysTick = tick;
        this.vmRunning = tick.running;
        if (tick.halted) {
            this.player?.setLocalActive(false);
            if (this.vmRegsOpen)
                void this.refreshSysRegs();
        }
        this.syncVmButtons();
        this.renderStatus();
    }
    handleSysError(message) {
        this.vmRunning = false;
        this.player?.setLocalActive(false);
        this.hooks.setStatus(`VM error: ${message}`, true);
        this.syncVmButtons();
        this.renderStatus();
    }
    handleSerialInput(bytes) {
        if (bytes.byteLength === 0)
            return;
        if (this.mode === "ws" && this.player?.isConnected()) {
            this.player.sendSerialWs(bytes);
        }
        else if (this.vmBooted && this.state.wasm) {
            void this.state.wasm
                .dispatch("sys_serial_write", { hex: bytesToHex(bytes) })
                .catch((err) => {
                console.warn("sys_serial_write failed", err);
            });
        }
    }
    sendLocalKey(code, value) {
        if (!this.vmBooted || !this.state.wasm)
            return;
        void this.state.wasm
            .dispatch("sys_input_key", { code, value, pressed: value !== 0 })
            .catch((err) => {
            console.warn("sys_input_key failed", err);
        });
    }
    sendLocalPointer(ev) {
        if (!this.vmBooted || !this.state.wasm)
            return;
        const kindNames = ["rel", "abs", "button", "wheel"];
        const kindName = kindNames[ev.kind] ?? "abs";
        void this.state.wasm
            .dispatch("sys_input_pointer", {
            kind: kindName,
            button: ev.button,
            pressed: ev.pressed,
            x: ev.x,
            y: ev.y,
            dx: ev.dx ?? 0,
            dy: ev.dy ?? 0,
            wheel: ev.wheel ?? 0,
        })
            .catch((err) => {
            console.warn("sys_input_pointer failed", err);
        });
    }
    releaseInputs() {
        this.player?.releaseInputs();
    }
    syncInputModeButton() {
        if (!this.dom.playerInputMode || !this.player)
            return;
        const isKbd = this.player.getInputMode() === "kbd";
        this.dom.playerInputMode.textContent = isKbd ? "Kbd" : "Pad";
        this.dom.playerInputMode.setAttribute("aria-pressed", String(!isKbd));
    }
    syncVmButtons() {
        if (this.dom.vmPause) {
            this.dom.vmPause.disabled = !this.vmBooted;
            this.dom.vmPause.textContent = this.vmRunning ? "Pause" : "Resume";
        }
        if (this.dom.vmReset) {
            this.dom.vmReset.disabled = !this.vmBooted;
        }
        if (this.vmRegsBtn) {
            this.vmRegsBtn.disabled = !this.vmBooted;
            this.vmRegsBtn.setAttribute("aria-pressed", String(this.vmBooted && this.vmRegsOpen));
        }
        if (this.vmSnapBtn) {
            this.vmSnapBtn.disabled = !this.vmBooted || this.vmSnapBusy;
        }
        if (this.vmRestoreBtn) {
            this.vmRestoreBtn.disabled = !this.vmBooted || this.vmSnapBusy;
        }
        if (this.vmRestoreFile) {
            this.vmRestoreFile.disabled = !this.vmBooted || this.vmSnapBusy;
        }
    }
    renderStatus() {
        const t = this.lastWsTelemetry;
        this.syncInputModeButton();
        if (this.dom.playerToggle && this.player) {
            this.dom.playerToggle.textContent = this.player.isConnected() ? "Disconnect" : "Connect";
        }
        if (this.dom.playerMute && t) {
            this.dom.playerMute.textContent = t.muted ? "Muted" : "Audio";
            this.dom.playerMute.setAttribute("aria-pressed", String(t.muted));
        }
        if (this.dom.playerStatus) {
            if (this.mode === "local") {
                const tick = this.lastSysTick;
                const label = this.vmRunning
                    ? (tick?.waitingForIrq ? "wfi" : "running")
                    : (tick?.halted ? "halted" : (this.vmBooted ? "paused" : "idle"));
                const w = t?.width || tick?.width || 0;
                const h = t?.height || tick?.height || 0;
                const fps = t ? t.fps.toFixed(1) : "0.0";
                const mips = tick ? tick.mips.toFixed(2) : "0.00";
                const insns = formatInsns(tick?.totalInsns ?? 0);
                this.dom.playerStatus.textContent = `${label} · ${w}×${h} · ${fps} fps · ${mips} MIPS · ${insns}`;
            }
            else if (t) {
                const khz = (t.sampleRate / 1000).toFixed(t.sampleRate % 1000 === 0 ? 0 : 1);
                const tail = t.inputMode === "pad" ? ` · in 0x${t.buttons.toString(16).padStart(4, "0")}` : "";
                this.dom.playerStatus.textContent = `${t.message} · ${t.width}×${t.height} · ${t.fps.toFixed(1)} fps · ${khz} kHz${tail}`;
            }
        }
        if (this.dom.playerHint) {
            const hasFrame = this.mode === "local" ? this.localFrames > 0 : Boolean(t && t.connected && t.frames > 0);
            this.dom.playerHint.classList.toggle("hidden", hasFrame);
            if (!hasFrame) {
                this.dom.playerHint.textContent =
                    this.mode === "local"
                        ? "Select or drop a kernel image, then click Boot."
                        : "Connect to /workbench/ws. Click canvas to focus input.";
            }
        }
    }
}
