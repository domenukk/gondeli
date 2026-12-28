// SPDX-License-Identifier: MIT OR Apache-2.0
// Normalized strict TypeScript contracts for the World topology view and worker pushes.

export type WorldMode = "local" | "remote";
export type CoreRunState = "running" | "paused" | "halted" | "waiting" | "off";
export type WorldLinkKind =
  | "ethernet"
  | "serial"
  | "dma"
  | "irq"
  | "gpio"
  | "ipc"
  | "shared_ram";
export type WorldSnapshotScope = "world" | "machine" | "cluster" | "chip";

export interface WorldChipView {
  id: number;
  name: string;
  arch: string;
  pc: string;
  icount: number;
  state: CoreRunState;
  cluster: string | null;
}

export interface WorldClusterView {
  name: string;
  chips: number[];
  paused: boolean;
  arch: string | null;
}

export interface WorldSharedRamView {
  name: string;
  base: string;
  sizeBytes: number;
  members: string[];
}

export interface WorldMachineView {
  name: string;
  board: string | null;
  paused: boolean;
  halted: boolean;
  chips: WorldChipView[];
  clusters: WorldClusterView[];
  sharedRam: WorldSharedRamView[];
}

export interface WorldUserNodeView {
  name: string;
  arch: string;
  pc: string;
  icount: number;
  state: CoreRunState;
}

export interface WorldSwitchView {
  name: string;
  ports: number;
  forwarded: number;
}

export interface WorldLinkProfile {
  latencyPs: number;
  dropBps: number;
  corruptBps: number;
  partitioned: boolean;
}

export interface WorldLinkView {
  id: string;
  kind: WorldLinkKind;
  label: string;
  src: string;
  dst: string;
  switchName: string | null;
  port: number | null;
  profile: WorldLinkProfile | null;
  depth: number | null;
}

export interface WorldStatusView {
  active: boolean;
  stopped: boolean;
  nowPs: bigint;
  digestHex: string;
  machines: WorldMachineView[];
  userNodes: WorldUserNodeView[];
  switches: WorldSwitchView[];
  worldSharedRam: WorldSharedRamView[];
  links: WorldLinkView[];
}

export interface WorldSnapshotItem {
  name: string;
  scope: WorldSnapshotScope;
  machine: string | null;
  target: string | null;
  bytes: number | null;
}

export type WorldSelection =
  | { kind: "machine"; machine: string }
  | { kind: "cluster"; machine: string; cluster: string }
  | { kind: "chip"; machine: string; chipId: number }
  | { kind: "user_node"; node: string }
  | { kind: "switch"; name: string }
  | { kind: "link"; id: string }
  | null;

export interface WorldSerialTarget {
  machine: string;
  chip: number;
}

export interface WorldTickPush {
  running: boolean;
  status: unknown;
  exit: string;
}

export interface WorldSerialPush {
  machine: string;
  chip: number;
  data: ArrayBuffer;
}

export interface WorldFrameData {
  frame_ready: boolean;
  blob_ready: boolean;
  width?: number;
  height?: number;
  bytes: number;
}

export function emptyWorldStatus(): WorldStatusView {
  return {
    active: false,
    stopped: true,
    nowPs: 0n,
    digestHex: "",
    machines: [],
    userNodes: [],
    switches: [],
    worldSharedRam: [],
    links: [],
  };
}

export function parseBigIntPs(value: unknown): bigint {
  if (typeof value === "bigint") return value >= 0n ? value : 0n;
  if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
    return BigInt(Math.trunc(value));
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (/^\d+$/.test(trimmed)) return BigInt(trimmed);
    if (/^0x[0-9a-fA-F]+$/.test(trimmed)) return BigInt(trimmed);
  }
  return 0n;
}

export function formatSimTimePs(ps: bigint): string {
  if (ps < 1_000n) return `${ps.toString()} ps`;
  if (ps < 1_000_000n) return `${(Number(ps) / 1_000).toFixed(2)} ns`;
  if (ps < 1_000_000_000n) return `${(Number(ps) / 1_000_000).toFixed(2)} µs`;
  if (ps < 1_000_000_000_000n) return `${(Number(ps) / 1_000_000_000).toFixed(2)} ms`;
  const wholeS = ps / 1_000_000_000_000n;
  const fracMs = Number((ps % 1_000_000_000_000n) / 1_000_000_000n);
  return `${wholeS.toString()}.${String(fracMs).padStart(3, "0")} s`;
}

export function formatBytesCompact(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GiB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(bytes % (1024 * 1024) === 0 ? 0 : 1)} MiB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KiB`;
  return `${bytes} B`;
}

export function normalizeCoreState(raw: unknown): CoreRunState {
  if (typeof raw !== "string") return "off";
  const lower = raw.trim().toLowerCase();
  if (lower.includes("run")) return "running";
  if (lower.includes("pause")) return "paused";
  if (lower.includes("halt")) return "halted";
  if (lower.includes("wait") || lower.includes("wfi")) return "waiting";
  return "off";
}

export function coreStateLabel(state: CoreRunState): string {
  switch (state) {
    case "running":
      return "Running";
    case "paused":
      return "Paused";
    case "halted":
      return "Halted";
    case "waiting":
      return "Waiting";
    case "off":
      return "Off";
  }
}

export function formatBpsPercent(bps: number): string {
  if (!Number.isFinite(bps) || bps <= 0) return "0%";
  const pct = bps / 100;
  return `${pct % 1 === 0 ? pct.toFixed(0) : pct.toFixed(2)}%`;
}
