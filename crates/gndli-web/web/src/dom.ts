// SPDX-License-Identifier: MIT OR Apache-2.0
// Safe DOM element builders and lookup helpers (strictly `textContent`, zero HTML injection).

import type { DomRefs } from "./types.js";

export const HEX_ADDR_RE = /^0x[0-9a-fA-F]+$/;

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string | number | null,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

export function clearNode(node: Node): void {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function normAddr(addr: string | null | undefined): string {
  return String(addr ?? "").trim().toLowerCase();
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function req<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) {
    throw new Error(`Missing required DOM element #${id}`);
  }
  return found as T;
}

function opt<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

export function queryDom(): DomRefs {
  const statusBar = document.querySelector<HTMLElement>(".statusbar");
  if (!statusBar) {
    throw new Error("Missing required DOM element .statusbar");
  }
  return {
    dropOverlay: req<HTMLElement>("drop-overlay"),
    versionBadge: req<HTMLElement>("version-badge"),
    binFile: req<HTMLInputElement>("bin-file"),
    isaFile: req<HTMLInputElement>("isa-file"),
    metaFormat: req<HTMLElement>("meta-format"),
    metaIsa: req<HTMLElement>("meta-isa"),
    metaRev: req<HTMLElement>("meta-rev"),
    jitBadge: opt<HTMLElement>("jit-badge"),
    wsUrl: req<HTMLInputElement>("ws-url"),
    wsToken: opt<HTMLInputElement>("ws-token"),
    wsToggle: req<HTMLButtonElement>("ws-toggle"),
    wsDot: req<HTMLElement>("ws-dot"),
    wsPeers: opt<HTMLElement>("ws-peers"),
    wsConflictsBtn: opt<HTMLButtonElement>("ws-conflicts-btn"),
    wsConflictsPanel: opt<HTMLElement>("collab-conflicts"),
    wsConflictsList: opt<HTMLElement>("collab-conflicts-list"),
    wsConflictsClear: opt<HTMLButtonElement>("ws-conflicts-clear"),
    btnNoDecompile: opt<HTMLButtonElement>("btn-no-decompile"),
    themeToggle: req<HTMLButtonElement>("theme-toggle"),
    sideFilter: req<HTMLInputElement>("side-filter"),
    sideList: req<HTMLElement>("side-list"),
    curFunc: req<HTMLElement>("cur-func"),
    curAddr: req<HTMLElement>("cur-addr"),
    btnSplit: req<HTMLButtonElement>("btn-split"),
    btnRename: req<HTMLButtonElement>("btn-rename"),
    btnComment: req<HTMLButtonElement>("btn-comment"),
    metricsBar: req<HTMLElement>("metrics-bar"),
    codePanes: req<HTMLElement>("code-panes"),
    paneDisasm: req<HTMLElement>("pane-disasm"),
    paneSource: req<HTMLElement>("pane-source"),
    paneIr: req<HTMLElement>("pane-ir"),
    paneEmu: req<HTMLElement>("pane-emu"),
    panePlayer: opt<HTMLElement>("pane-player"),
    paneWorld: opt<HTMLElement>("pane-world"),
    playerModeLocal: opt<HTMLButtonElement>("player-mode-local"),
    playerModeWs: opt<HTMLButtonElement>("player-mode-ws"),
    playerLocalControls: opt<HTMLElement>("player-local-controls"),
    playerWsControls: opt<HTMLElement>("player-ws-controls"),
    playerUrl: opt<HTMLInputElement>("player-url"),
    playerToggle: opt<HTMLButtonElement>("player-toggle"),
    playerMute: opt<HTMLButtonElement>("player-mute"),
    playerFullscreen: opt<HTMLButtonElement>("player-fullscreen"),
    playerInputMode: opt<HTMLButtonElement>("player-input-mode"),
    playerStatus: opt<HTMLElement>("player-status"),
    playerBody: opt<HTMLElement>("player-body"),
    playerStage: opt<HTMLElement>("player-stage"),
    playerCanvas: opt<HTMLCanvasElement>("player-canvas"),
    playerHint: opt<HTMLElement>("player-hint"),
    playerTerminalWrap: opt<HTMLElement>("player-terminal-wrap"),
    playerTerminal: opt<HTMLElement>("player-terminal"),
    playerTermClear: opt<HTMLButtonElement>("player-term-clear"),
    vmBoard: opt<HTMLSelectElement>("vm-board"),
    vmKernelSelect: opt<HTMLSelectElement>("vm-kernel-select"),
    vmKernelFile: opt<HTMLInputElement>("vm-kernel-file"),
    vmInitrdFile: opt<HTMLInputElement>("vm-initrd-file"),
    vmKernelLabel: opt<HTMLElement>("vm-kernel-label"),
    vmRam: opt<HTMLSelectElement>("vm-ram"),
    vmRes: opt<HTMLSelectElement>("vm-res"),
    vmRaw: opt<HTMLInputElement>("vm-raw"),
    vmBoot: opt<HTMLButtonElement>("vm-boot"),
    vmPause: opt<HTMLButtonElement>("vm-pause"),
    vmReset: opt<HTMLButtonElement>("vm-reset"),
    disasmBody: req<HTMLElement>("disasm-body"),
    sourceBody: req<HTMLElement>("source-body"),
    irBody: req<HTMLElement>("ir-body"),
    emuRun: req<HTMLButtonElement>("emu-run"),
    emuStep: req<HTMLButtonElement>("emu-step"),
    emuRev: req<HTMLButtonElement>("emu-rev"),
    emuRevCont: opt<HTMLButtonElement>("emu-rev-cont"),
    emuReset: req<HTMLButtonElement>("emu-reset"),
    emuTtd: req<HTMLInputElement>("emu-ttd"),
    emuJit: opt<HTMLInputElement>("emu-jit"),
    emuJitStats: opt<HTMLElement>("emu-jit-stats"),
    emuMax: req<HTMLInputElement>("emu-max"),
    emuBp: opt<HTMLInputElement>("emu-bp"),
    emuDemoSelect: opt<HTMLSelectElement>("emu-demo-select"),
    emuHex: req<HTMLInputElement>("emu-hex"),
    emuScrub: req<HTMLInputElement>("emu-scrub"),
    emuStatus: req<HTMLElement>("emu-status"),
    emuRegs: req<HTMLElement>("emu-regs"),
    emuStdout: req<HTMLElement>("emu-stdout"),
    gndqlInput: req<HTMLTextAreaElement>("gndql-input"),
    btnRunQuery: req<HTMLButtonElement>("btn-run-query"),
    btnCweScan: req<HTMLButtonElement>("btn-cwe-scan"),
    btnExportSarif: opt<HTMLButtonElement>("btn-export-sarif"),
    queryResults: req<HTMLElement>("query-results"),
    statusBar,
    statusMsg: req<HTMLElement>("status-msg"),
    statusCounts: req<HTMLElement>("status-counts"),
    editDialog: req<HTMLDialogElement>("edit-dialog"),
    dialogTitle: req<HTMLElement>("dialog-title"),
    dialogAddr: req<HTMLElement>("dialog-addr"),
    dialogInput: req<HTMLInputElement>("dialog-input"),
  };
}
