// SPDX-License-Identifier: MIT OR Apache-2.0
// Safe DOM element builders and lookup helpers (strictly `textContent`, zero HTML injection).
export const HEX_ADDR_RE = /^0x[0-9a-fA-F]+$/;
export function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className)
        node.className = className;
    if (text !== undefined && text !== null)
        node.textContent = String(text);
    return node;
}
export function clearNode(node) {
    while (node.firstChild) {
        node.removeChild(node.firstChild);
    }
}
export function normAddr(addr) {
    return String(addr ?? "").trim().toLowerCase();
}
export function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}
function req(id) {
    const found = document.getElementById(id);
    if (!found) {
        throw new Error(`Missing required DOM element #${id}`);
    }
    return found;
}
function opt(id) {
    return document.getElementById(id);
}
export function queryDom() {
    const statusBar = document.querySelector(".statusbar");
    if (!statusBar) {
        throw new Error("Missing required DOM element .statusbar");
    }
    return {
        dropOverlay: req("drop-overlay"),
        versionBadge: req("version-badge"),
        binFile: req("bin-file"),
        isaFile: req("isa-file"),
        metaFormat: req("meta-format"),
        metaIsa: req("meta-isa"),
        metaRev: req("meta-rev"),
        jitBadge: opt("jit-badge"),
        wsUrl: req("ws-url"),
        wsToken: opt("ws-token"),
        wsToggle: req("ws-toggle"),
        wsDot: req("ws-dot"),
        wsPeers: opt("ws-peers"),
        wsConflictsBtn: opt("ws-conflicts-btn"),
        wsConflictsPanel: opt("collab-conflicts"),
        wsConflictsList: opt("collab-conflicts-list"),
        wsConflictsClear: opt("ws-conflicts-clear"),
        btnNoDecompile: opt("btn-no-decompile"),
        themeToggle: req("theme-toggle"),
        sideFilter: req("side-filter"),
        sideList: req("side-list"),
        curFunc: req("cur-func"),
        curAddr: req("cur-addr"),
        btnSplit: req("btn-split"),
        btnRename: req("btn-rename"),
        btnComment: req("btn-comment"),
        metricsBar: req("metrics-bar"),
        codePanes: req("code-panes"),
        paneDisasm: req("pane-disasm"),
        paneSource: req("pane-source"),
        paneIr: req("pane-ir"),
        paneEmu: req("pane-emu"),
        panePlayer: opt("pane-player"),
        paneWorld: opt("pane-world"),
        playerModeLocal: opt("player-mode-local"),
        playerModeWs: opt("player-mode-ws"),
        playerLocalControls: opt("player-local-controls"),
        playerWsControls: opt("player-ws-controls"),
        playerUrl: opt("player-url"),
        playerToggle: opt("player-toggle"),
        playerMute: opt("player-mute"),
        playerFullscreen: opt("player-fullscreen"),
        playerInputMode: opt("player-input-mode"),
        playerStatus: opt("player-status"),
        playerBody: opt("player-body"),
        playerStage: opt("player-stage"),
        playerCanvas: opt("player-canvas"),
        playerHint: opt("player-hint"),
        playerTerminalWrap: opt("player-terminal-wrap"),
        playerTerminal: opt("player-terminal"),
        playerTermClear: opt("player-term-clear"),
        vmBoard: opt("vm-board"),
        vmKernelSelect: opt("vm-kernel-select"),
        vmKernelFile: opt("vm-kernel-file"),
        vmInitrdFile: opt("vm-initrd-file"),
        vmKernelLabel: opt("vm-kernel-label"),
        vmRam: opt("vm-ram"),
        vmRes: opt("vm-res"),
        vmRaw: opt("vm-raw"),
        vmBoot: opt("vm-boot"),
        vmPause: opt("vm-pause"),
        vmReset: opt("vm-reset"),
        disasmBody: req("disasm-body"),
        sourceBody: req("source-body"),
        irBody: req("ir-body"),
        emuRun: req("emu-run"),
        emuStep: req("emu-step"),
        emuRev: req("emu-rev"),
        emuRevCont: opt("emu-rev-cont"),
        emuReset: req("emu-reset"),
        emuTtd: req("emu-ttd"),
        emuJit: opt("emu-jit"),
        emuJitStats: opt("emu-jit-stats"),
        emuMax: req("emu-max"),
        emuBp: opt("emu-bp"),
        emuDemoSelect: opt("emu-demo-select"),
        emuHex: req("emu-hex"),
        emuScrub: req("emu-scrub"),
        emuStatus: req("emu-status"),
        emuRegs: req("emu-regs"),
        emuStdout: req("emu-stdout"),
        gndqlInput: req("gndql-input"),
        btnRunQuery: req("btn-run-query"),
        btnCweScan: req("btn-cwe-scan"),
        btnExportSarif: opt("btn-export-sarif"),
        queryResults: req("query-results"),
        statusBar,
        statusMsg: req("status-msg"),
        statusCounts: req("status-counts"),
        editDialog: req("edit-dialog"),
        dialogTitle: req("dialog-title"),
        dialogAddr: req("dialog-addr"),
        dialogInput: req("dialog-input"),
    };
}
