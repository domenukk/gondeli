// SPDX-License-Identifier: MIT OR Apache-2.0
// Inspector side-drawer DOM builder for the World tab (Core, Machine, Cluster, Link, Switch, UserNode).

import { clearNode, el } from "./dom.js";
import { errorMessage } from "./wasm.js";
import type { WorldTransport } from "./world_adapter.js";
import {
  coreStateLabel,
  type WorldChipView,
  type WorldClusterView,
  type WorldLinkView,
  type WorldMachineView,
  type WorldSelection,
  type WorldStatusView,
} from "./world_types.js";

export interface InspectorLiveRefs {
  serialLog: HTMLElement | null;
  frameCanvas: HTMLCanvasElement | null;
  frameMeta: HTMLElement | null;
  chipState: HTMLElement | null;
  chipDot: HTMLElement | null;
  chipPc: HTMLElement | null;
  chipIcount: HTMLElement | null;
  btnPause: HTMLButtonElement | null;
  setPaused: ((paused: boolean) => void) | null;
}

export interface InspectorContext {
  transport: () => WorldTransport;
  runAction: (fn: () => Promise<void>, okMsg: string) => Promise<void>;
  reportError: (msg: string) => void;
  select: (next: WorldSelection) => void;
  nextSnapName: (prefix: string) => string;
  readSerial: (machine: string, chip: number) => string;
  clearSerial: (machine: string, chip: number) => void;
  fetchFrame: (machine: string, chip: number, manual: boolean) => Promise<void>;
}

function emptyRefs(): InspectorLiveRefs {
  return {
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
}

function wirePauseButton(
  btn: HTMLButtonElement,
  initialPaused: boolean,
  refs: InspectorLiveRefs,
  onToggle: (currentlyPaused: boolean) => void,
): void {
  let isPaused = initialPaused;
  const applyPaused = (nextPaused: boolean): void => {
    isPaused = nextPaused;
    btn.textContent = nextPaused ? "Resume" : "Pause";
    btn.setAttribute("aria-pressed", String(nextPaused));
  };
  applyPaused(initialPaused);
  refs.btnPause = btn;
  refs.setPaused = applyPaused;
  btn.addEventListener("click", () => onToggle(isPaused));
}

function clampPositiveInt(raw: string, fallback: number, max: number): number {
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed) || parsed < 1) return fallback;
  return Math.min(max, Math.trunc(parsed));
}

function clampNonNegInt(raw: string, fallback: number, max: number): number {
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed) || parsed < 0) return fallback;
  return Math.min(max, Math.trunc(parsed));
}

export function renderWorldInspector(
  container: HTMLElement,
  status: WorldStatusView,
  selection: WorldSelection,
  ctx: InspectorContext,
): InspectorLiveRefs {
  clearNode(container);
  const refs = emptyRefs();
  if (!status.active || !selection) {
    container.appendChild(
      el("div", "empty-state", "Select a core, machine, cluster, or link to inspect."),
    );
    return refs;
  }

  if (selection.kind === "chip") {
    const machine = status.machines.find((m) => m.name === selection.machine);
    const chip = machine?.chips.find((c) => c.id === selection.chipId);
    if (machine && chip) {
      renderChipInspector(container, machine, chip, ctx, refs);
      return refs;
    }
  } else if (selection.kind === "cluster") {
    const machine = status.machines.find((m) => m.name === selection.machine);
    const cluster = machine?.clusters.find((c) => c.name === selection.cluster);
    if (machine && cluster) {
      renderClusterInspector(container, machine, cluster, ctx, refs);
      return refs;
    }
  } else if (selection.kind === "machine") {
    const machine = status.machines.find((m) => m.name === selection.machine);
    if (machine) {
      renderMachineInspector(container, machine, ctx, refs);
      return refs;
    }
  } else if (selection.kind === "link") {
    const link = status.links.find((l) => l.id === selection.id);
    if (link) {
      renderLinkInspector(container, link, ctx);
      return refs;
    }
  } else if (selection.kind === "switch") {
    const sw = status.switches.find((s) => s.name === selection.name);
    if (sw) {
      const head = el("div", "world-insp-head");
      head.append(el("h3", "world-insp-title", sw.name), el("span", "world-insp-sub", "Virtual L2 switch"));
      const kv = el("dl", "world-kv-list");
      kv.append(
        el("dt", undefined, "Ports"), el("dd", "mono tabular", sw.ports),
        el("dt", undefined, "Forwarded"), el("dd", "mono tabular", sw.forwarded),
      );
      container.append(head, kv);
      return refs;
    }
  } else if (selection.kind === "user_node") {
    const node = status.userNodes.find((u) => u.name === selection.node);
    if (node) {
      const head = el("div", "world-insp-head");
      head.append(el("h3", "world-insp-title", node.name), el("span", "world-insp-sub", "User-mode process node"));
      const kv = el("dl", "world-kv-list");
      kv.append(
        el("dt", undefined, "State"), el("dd", undefined, coreStateLabel(node.state)),
        el("dt", undefined, "Arch"), el("dd", "mono", node.arch),
        el("dt", undefined, "PC"), el("dd", "mono tabular", node.pc),
        el("dt", undefined, "Instructions"), el("dd", "mono tabular", node.icount),
      );
      container.append(head, kv);
      return refs;
    }
  }

  container.appendChild(el("div", "empty-state", "Selected item is no longer present."));
  return refs;
}

function buildCoreListSection(
  machineName: string,
  chips: readonly WorldChipView[],
  ctx: InspectorContext,
): HTMLElement {
  const sec = el("div", "world-insp-section");
  sec.appendChild(el("span", "panel-label", `Cores (${chips.length})`));
  const list = el("div", "world-core-list");
  for (const chip of chips) {
    const row = el("button", "world-core-row");
    row.type = "button";
    const left = el("span", "world-core-row-left");
    left.append(el("span", `status-dot dot-${chip.state}`), el("span", "mono", chip.name));
    row.append(left, el("span", "mono muted tabular", chip.pc));
    row.addEventListener("click", () => ctx.select({ kind: "chip", machine: machineName, chipId: chip.id }));
    list.appendChild(row);
  }
  sec.appendChild(list);
  return sec;
}

function buildSnapRow(
  defaultName: string,
  ariaLabel: string,
  saveLabel: string,
  restoreLabel: string,
  ctx: InspectorContext,
  saveFn: (name: string) => Promise<void>,
  restoreFn: (name: string) => Promise<void>,
  kindLabel: string,
): HTMLElement {
  const row = el("div", "world-btn-row");
  const input = el("input", "input input-sm world-snap-input");
  input.type = "text";
  input.value = `${defaultName}-snap`;
  input.setAttribute("aria-label", ariaLabel);
  const btnSave = el("button", "btn btn-sm", saveLabel);
  btnSave.type = "button";
  btnSave.addEventListener("click", () => {
    const name = input.value.trim() || ctx.nextSnapName(defaultName);
    void ctx.runAction(() => saveFn(name), `Saved ${kindLabel} snapshot "${name}"`);
  });
  const btnRest = el("button", "btn btn-sm", restoreLabel);
  btnRest.type = "button";
  btnRest.addEventListener("click", () => {
    const name = input.value.trim();
    if (name) void ctx.runAction(() => restoreFn(name), `Restored ${kindLabel} snapshot "${name}"`);
  });
  row.append(input, btnSave, btnRest);
  return row;
}

function renderChipInspector(
  container: HTMLElement,
  machine: WorldMachineView,
  chip: WorldChipView,
  ctx: InspectorContext,
  refs: InspectorLiveRefs,
): void {
  const head = el("div", "world-insp-head");
  const titleRow = el("div", "world-insp-title-row");
  const dot = el("span", `status-dot dot-${chip.state}`);
  refs.chipDot = dot;
  titleRow.append(dot, el("h3", "world-insp-title mono", chip.name));
  head.append(titleRow, el("span", "world-insp-sub", `${machine.name} · core ${chip.id}`));

  const kv = el("dl", "world-kv-list");
  const stateVal = el("dd", undefined, coreStateLabel(chip.state));
  const pcVal = el("dd", "mono tabular", chip.pc);
  const icountVal = el("dd", "mono tabular", chip.icount);
  refs.chipState = stateVal;
  refs.chipPc = pcVal;
  refs.chipIcount = icountVal;
  kv.append(
    el("dt", undefined, "State"), stateVal,
    el("dt", undefined, "Arch"), el("dd", "mono", chip.arch),
    el("dt", undefined, "PC"), pcVal,
    el("dt", undefined, "Instructions"), icountVal,
  );
  if (chip.cluster) {
    kv.append(el("dt", undefined, "Cluster"), el("dd", "mono", chip.cluster));
  }

  const ctrlSec = el("div", "world-insp-section");
  ctrlSec.appendChild(el("span", "panel-label", "Execution"));
  const ctrlRow = el("div", "world-btn-row");
  const btnPause = el("button", "btn btn-sm");
  btnPause.id = "world-chip-pause";
  btnPause.type = "button";
  wirePauseButton(btnPause, chip.state === "paused", refs, (currentlyPaused) => void ctx.runAction(
    () => (currentlyPaused ? ctx.transport().resumeChip(machine.name, chip.id) : ctx.transport().pauseChip(machine.name, chip.id)),
    currentlyPaused ? `Resumed ${chip.name}` : `Paused ${chip.name}`,
  ));
  const btnStep1 = el("button", "btn btn-sm btn-primary", "Step 1");
  btnStep1.id = "world-chip-step-1";
  btnStep1.type = "button";
  btnStep1.addEventListener("click", () => void ctx.runAction(
    () => ctx.transport().stepChip(machine.name, chip.id, 1),
    `Stepped ${chip.name} by 1`,
  ));
  const btnStep16 = el("button", "btn btn-sm", "Step 16");
  btnStep16.type = "button";
  btnStep16.addEventListener("click", () => void ctx.runAction(
    () => ctx.transport().stepChip(machine.name, chip.id, 16),
    `Stepped ${chip.name} by 16`,
  ));
  const stepNInput = el("input", "input input-sm world-num-sm tabular");
  stepNInput.type = "number";
  stepNInput.min = "1";
  stepNInput.max = "1000000";
  stepNInput.value = "64";
  stepNInput.setAttribute("aria-label", "Instructions to step");
  const btnStepN = el("button", "btn btn-sm", "Step N");
  btnStepN.type = "button";
  btnStepN.addEventListener("click", () => {
    const n = clampPositiveInt(stepNInput.value, 64, 1_000_000);
    void ctx.runAction(() => ctx.transport().stepChip(machine.name, chip.id, n), `Stepped ${chip.name} by ${n}`);
  });
  const stepNGroup = el("div", "world-step-group");
  stepNGroup.append(stepNInput, btnStepN);
  ctrlRow.append(btnPause, btnStep1, btnStep16, stepNGroup);
  ctrlSec.appendChild(ctrlRow);

  const snapSec = el("div", "world-insp-section");
  snapSec.appendChild(el("span", "panel-label", "Core Snapshot"));
  snapSec.appendChild(
    buildSnapRow(
      chip.name,
      "Core snapshot name",
      "Snapshot Core",
      "Restore Core",
      ctx,
      (name) => ctx.transport().snapshotChip(name, machine.name, chip.id),
      (name) => ctx.transport().restoreChip(name, machine.name, chip.id),
      "core",
    ),
  );

  const imgSec = el("div", "world-insp-section");
  imgSec.appendChild(el("span", "panel-label", "Raw Image"));
  const imgRow = el("div", "world-btn-row");
  const addrIn = el("input", "input input-sm world-addr-input mono");
  addrIn.type = "text";
  const archLow = chip.arch.toLowerCase();
  addrIn.value = archLow.includes("aarch64") || archLow.includes("arm")
    ? "0x40000000"
    : (archLow.includes("x86") ? "0x100000" : "0x80000000");
  addrIn.setAttribute("aria-label", "Load address");
  const fileId = `world-chip-bin-${machine.name}-${chip.id}`;
  const imgLbl = el("label", "btn btn-sm", "Upload raw bin");
  imgLbl.htmlFor = fileId;
  const imgIn = el("input", "sr-only");
  imgIn.id = fileId;
  imgIn.type = "file";
  imgIn.addEventListener("change", () => {
    const file = imgIn.files?.[0];
    imgIn.value = "";
    if (!file) return;
    const loadAddr = addrIn.value.trim() || "0x0";
    void file
      .arrayBuffer()
      .then((buf) => ctx.runAction(
        () => ctx.transport().loadChipImage(machine.name, chip.id, loadAddr, buf),
        `Loaded ${file.name} into ${chip.name} @ ${loadAddr}`,
      ))
      .catch((err: unknown) => {
        ctx.reportError(`Image upload failed: ${errorMessage(err)}`);
      });
  });
  imgRow.append(addrIn, imgLbl, imgIn);
  imgSec.appendChild(imgRow);

  const frameSec = el("div", "world-insp-section");
  const frameHead = el("div", "world-snap-head");
  frameHead.appendChild(el("span", "panel-label", "Display"));
  const frameMeta = el("span", "mono muted tabular", "no frame");
  frameMeta.id = "world-chip-frame-meta";
  const btnFrame = el("button", "collab-link", "Fetch Frame");
  btnFrame.id = "world-chip-frame-btn";
  btnFrame.type = "button";
  btnFrame.addEventListener("click", () => {
    void ctx.fetchFrame(machine.name, chip.id, true);
  });
  frameHead.append(frameMeta, btnFrame);
  const frameCanvas = el("canvas", "player-canvas hidden");
  frameCanvas.id = "world-chip-frame";
  frameCanvas.width = 320;
  frameCanvas.height = 240;
  frameCanvas.setAttribute("aria-label", "Core framebuffer preview");
  refs.frameCanvas = frameCanvas;
  refs.frameMeta = frameMeta;
  frameSec.append(frameHead, frameCanvas);

  const serSec = el("div", "world-insp-section");
  const serHead = el("div", "world-snap-head");
  serHead.appendChild(el("span", "panel-label", "Serial"));
  const btnClear = el("button", "collab-link", "Clear");
  btnClear.type = "button";
  serHead.appendChild(btnClear);
  const serLog = el("pre", "world-serial-log mono", ctx.readSerial(machine.name, chip.id));
  refs.serialLog = serLog;
  btnClear.addEventListener("click", () => {
    ctx.clearSerial(machine.name, chip.id);
    serLog.textContent = "";
  });
  const serForm = el("form", "world-serial-form");
  const serIn = el("input", "input input-sm mono");
  serIn.type = "text";
  serIn.placeholder = "send serial…";
  serIn.setAttribute("aria-label", "Serial input");
  const serSend = el("button", "btn btn-sm", "Send");
  serSend.type = "submit";
  serForm.append(serIn, serSend);
  serForm.addEventListener("submit", (ev: SubmitEvent) => {
    ev.preventDefault();
    const text = serIn.value;
    if (!text) return;
    serIn.value = "";
    void ctx.runAction(() => ctx.transport().serialWrite(machine.name, chip.id, `${text}\n`), `Sent serial to ${chip.name}`);
  });
  serSec.append(serHead, serLog, serForm);

  container.append(head, kv, ctrlSec, snapSec, imgSec, frameSec, serSec);
}

function renderMachineInspector(
  container: HTMLElement,
  machine: WorldMachineView,
  ctx: InspectorContext,
  refs: InspectorLiveRefs,
): void {
  const head = el("div", "world-insp-head");
  head.append(
    el("h3", "world-insp-title", machine.name),
    el("span", "world-insp-sub", machine.board ? `Machine · ${machine.board}` : "Machine"),
  );
  const ctrlRow = el("div", "world-btn-row");
  const btnPause = el("button", "btn btn-sm");
  btnPause.type = "button";
  wirePauseButton(btnPause, machine.paused, refs, (currentlyPaused) => void ctx.runAction(
    () => (currentlyPaused ? ctx.transport().resumeMachine(machine.name) : ctx.transport().pauseMachine(machine.name)),
    currentlyPaused ? `Resumed ${machine.name}` : `Paused ${machine.name}`,
  ));
  const btnStep = el("button", "btn btn-sm btn-primary", "Step Machine");
  btnStep.type = "button";
  btnStep.addEventListener("click", () => void ctx.runAction(
    () => ctx.transport().stepMachine(machine.name, 1),
    `Stepped machine ${machine.name}`,
  ));
  ctrlRow.append(btnPause, btnStep);
  const snapRow = buildSnapRow(
    machine.name,
    "Machine snapshot name",
    "Snapshot",
    "Restore",
    ctx,
    (name) => ctx.transport().snapshotMachine(name, machine.name),
    (name) => ctx.transport().restoreMachine(name, machine.name),
    "machine",
  );
  container.append(head, ctrlRow, snapRow, buildCoreListSection(machine.name, machine.chips, ctx));
}

function renderClusterInspector(
  container: HTMLElement,
  machine: WorldMachineView,
  cluster: WorldClusterView,
  ctx: InspectorContext,
  refs: InspectorLiveRefs,
): void {
  const head = el("div", "world-insp-head");
  head.append(
    el("h3", "world-insp-title", cluster.name),
    el("span", "world-insp-sub", `Cluster in ${machine.name}`),
  );
  const ctrlRow = el("div", "world-btn-row");
  const btnPause = el("button", "btn btn-sm");
  btnPause.type = "button";
  wirePauseButton(btnPause, cluster.paused, refs, (currentlyPaused) => void ctx.runAction(
    () => (currentlyPaused ? ctx.transport().resumeCluster(machine.name, cluster.name) : ctx.transport().pauseCluster(machine.name, cluster.name)),
    currentlyPaused ? `Resumed ${cluster.name}` : `Paused ${cluster.name}`,
  ));
  ctrlRow.append(btnPause);
  const snapRow = buildSnapRow(
    cluster.name,
    "Cluster snapshot name",
    "Snapshot",
    "Restore",
    ctx,
    (name) => ctx.transport().snapshotCluster(name, machine.name, cluster.name),
    (name) => ctx.transport().restoreCluster(name, machine.name, cluster.name),
    "cluster",
  );
  const members = machine.chips.filter((c) => cluster.chips.includes(c.id) || c.cluster === cluster.name);
  container.append(head, ctrlRow, snapRow, buildCoreListSection(machine.name, members, ctx));
}

function renderLinkInspector(
  container: HTMLElement,
  link: WorldLinkView,
  ctx: InspectorContext,
): void {
  const head = el("div", "world-insp-head");
  const cleanSrc = link.src.replace(/^(?:switch|machine|user|chip):/, "");
  const cleanDst = link.dst.replace(/^(?:switch|machine|user|chip):/, "");
  head.append(
    el("h3", "world-insp-title", link.label),
    el("span", "world-insp-sub", `${link.kind.toUpperCase()} · ${cleanSrc} ↔ ${cleanDst}`),
  );
  container.appendChild(head);

  if (link.kind !== "ethernet" || link.switchName === null || link.port === null) {
    const kv = el("dl", "world-kv-list");
    kv.append(el("dt", undefined, "Kind"), el("dd", "mono", link.kind));
    if (link.depth !== null) kv.append(el("dt", undefined, "Queued"), el("dd", "mono tabular", link.depth));
    container.appendChild(kv);
    return;
  }

  const profile = link.profile ?? { latencyPs: 0, dropBps: 0, corruptBps: 0, partitioned: false };
  const swName = link.switchName;
  const port = link.port;

  const btnPart = el(
    "button",
    `btn btn-sm${profile.partitioned ? "" : " btn-danger"}`,
    profile.partitioned ? "Heal Wire" : "Partition (Cut Wire)",
  );
  btnPart.id = "world-link-partition";
  btnPart.type = "button";
  btnPart.addEventListener("click", () => void ctx.runAction(
    () => ctx.transport().setLinkProfile(swName, port, { ...profile, partitioned: !profile.partitioned }),
    profile.partitioned ? `Healed link ${link.label}` : `Partitioned link ${link.label}`,
  ));

  const grid = el("div", "world-field-grid");
  const latIn = el("input", "input input-sm world-field-input tabular");
  latIn.type = "number";
  latIn.min = "0";
  latIn.value = String(profile.latencyPs);
  latIn.id = "world-link-latency";
  const dropIn = el("input", "input input-sm world-field-input tabular");
  dropIn.type = "number";
  dropIn.min = "0";
  dropIn.max = "10000";
  dropIn.value = String(profile.dropBps);
  dropIn.id = "world-link-drop";
  const corrIn = el("input", "input input-sm world-field-input tabular");
  corrIn.type = "number";
  corrIn.min = "0";
  corrIn.max = "10000";
  corrIn.value = String(profile.corruptBps);
  corrIn.id = "world-link-corrupt";

  const latLbl = el("label", undefined, "Latency (ps)");
  latLbl.htmlFor = latIn.id;
  const dropLbl = el("label", undefined, "Drop (bps)");
  dropLbl.htmlFor = dropIn.id;
  const corrLbl = el("label", undefined, "Corrupt (bps)");
  corrLbl.htmlFor = corrIn.id;
  grid.append(latLbl, latIn, dropLbl, dropIn, corrLbl, corrIn);

  const btnApply = el("button", "btn btn-sm btn-primary", "Apply");
  btnApply.id = "world-link-apply";
  btnApply.type = "button";
  btnApply.addEventListener("click", () => {
    const next = {
      latencyPs: clampNonNegInt(latIn.value, 0, Number.MAX_SAFE_INTEGER),
      dropBps: clampNonNegInt(dropIn.value, 0, 10_000),
      corruptBps: clampNonNegInt(corrIn.value, 0, 10_000),
      partitioned: profile.partitioned,
    };
    void ctx.runAction(() => ctx.transport().setLinkProfile(swName, port, next), `Updated link ${link.label}`);
  });

  const row = el("div", "world-btn-row");
  row.append(btnPart, btnApply);
  container.append(grid, row);
}
