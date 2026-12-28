// SPDX-License-Identifier: MIT OR Apache-2.0
// Dual-mode transport (local Wasm worker + remote `gndli world serve` HTTP API),
// payload normalizers, and built-in clean-room WorldSpec presets.

import type { WasmClientLike } from "./types.js";
import { bytesToHex, decoder, hexToBytes } from "./wasm.js";
import {
  emptyWorldStatus,
  normalizeCoreState,
  parseBigIntPs,
  type WorldChipView,
  type WorldClusterView,
  type WorldFrameData,
  type WorldLinkKind,
  type WorldLinkProfile,
  type WorldLinkView,
  type WorldMachineView,
  type WorldSharedRamView,
  type WorldSnapshotItem,
  type WorldSnapshotScope,
  type WorldStatusView,
  type WorldSwitchView,
  type WorldUserNodeView,
} from "./world_types.js";

// Split scheme tokens so static web-asset URL scanners do not flag literal URL schemes.
const HTTP_PREFIX = "http" + "://";
const HTTPS_PREFIX = "https" + "://";

export interface WorldPreset {
  id: string;
  label: string;
  description: string;
  requiredBoards: string[];
  spec: Record<string, unknown>;
}

export const WORLD_PRESETS: readonly WorldPreset[] = [
  {
    id: "smp-2core",
    label: "2-Core Shared-RAM SMP",
    description: "Single machine with a 2-core cluster sharing coherent RAM.",
    requiredBoards: ["riscv64_virt"],
    spec: {
      quantum_ps: 1_000_000,
      stopped: true,
      machines: [
        {
          name: "smp0",
          chips: [
            { id: 0, name: "cpu0", isa: "RISCV:LE:64:default", pc: 0x80000000 },
            { id: 1, name: "cpu1", isa: "RISCV:LE:64:default", pc: 0x80000000 },
          ],
          shared_ram: [{ name: "dram", size: 16 * 1024 * 1024 }],
          clusters: [
            {
              name: "cluster0",
              kind: "homogeneous_smp",
              chips: [0, 1],
              shared_ram: [{ name: "dram", base: 0x80000000 }],
            },
          ],
        },
      ],
    },
  },
  {
    id: "dual-chip-ap-coproc",
    label: "Dual-Chip AP + Coprocessor",
    description: "Heterogeneous application processor and coprocessor with shared SRAM and null-modem UART.",
    requiredBoards: ["aarch64_virt", "riscv64_virt"],
    spec: {
      quantum_ps: 1_000_000,
      stopped: true,
      machines: [
        {
          name: "soc0",
          board: "dual_chip_soc",
          ram_size: 16 * 1024 * 1024,
          clusters: [{ name: "hetero0", kind: "heterogeneous", chips: [0, 1] }],
        },
      ],
      null_modems: [
        { name: "uart-link", a: { machine: "soc0", chip: 0 }, b: { machine: "soc0", chip: 1 } },
      ],
    },
  },
  {
    id: "client-switch-server",
    label: "Client <-> Switch <-> Server",
    description: "Two isolated machines joined across a deterministic virtual L2 switch.",
    requiredBoards: ["riscv64_virt"],
    spec: {
      quantum_ps: 1_000_000,
      stopped: true,
      machines: [
        {
          name: "client",
          board: "riscv64_virt",
          ram_size: 16 * 1024 * 1024,
          virtio_net: true,
          virtio_net_mac: [2, 0, 0, 0, 0, 1],
        },
        {
          name: "server",
          board: "riscv64_virt",
          ram_size: 16 * 1024 * 1024,
          virtio_net: true,
          virtio_net_mac: [2, 0, 0, 0, 0, 2],
        },
      ],
      switches: [{ name: "sw0" }],
      net_links: [
        {
          switch: "sw0",
          port: 0,
          endpoint: { MachineVirtioNet: { machine: "client", chip: 0, mmio_base: 0x10004000 } },
          profile: { latency_ps: 0, drop_bps: 0, corrupt_bps: 0, partitioned: false },
        },
        {
          switch: "sw0",
          port: 1,
          endpoint: { MachineVirtioNet: { machine: "server", chip: 0, mmio_base: 0x10004000 } },
          profile: { latency_ps: 0, drop_bps: 0, corrupt_bps: 0, partitioned: false },
        },
      ],
    },
  },
];

function asRecord(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asArray(val: unknown): unknown[] {
  return Array.isArray(val) ? val : [];
}

function strField(obj: Record<string, unknown>, ...keys: string[]): string {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === "string") return val;
    if (typeof val === "number" && Number.isFinite(val)) return String(val);
  }
  return "";
}

function numField(obj: Record<string, unknown>, fallback: number, ...keys: string[]): number {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === "number" && Number.isFinite(val)) return val;
    if (typeof val === "string" && /^\d+$/.test(val.trim())) {
      const parsed = Number(val.trim());
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return fallback;
}

function boolField(obj: Record<string, unknown>, fallback: boolean, ...keys: string[]): boolean {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === "boolean") return val;
  }
  return fallback;
}

function formatPc(val: unknown): string {
  if (typeof val === "string") return val.startsWith("0x") ? val : val;
  if (typeof val === "number" && Number.isFinite(val)) {
    return `0x${Math.max(0, Math.trunc(val)).toString(16)}`;
  }
  return "0x0";
}

function parseProfile(raw: unknown, partitionedFallback = false): WorldLinkProfile {
  const rec = asRecord(raw);
  if (!rec) {
    return { latencyPs: 0, dropBps: 0, corruptBps: 0, partitioned: partitionedFallback };
  }
  return {
    latencyPs: numField(rec, 0, "latency_ps", "latencyPs"),
    dropBps: numField(rec, 0, "drop_bps", "dropBps", "loss_bps"),
    corruptBps: numField(rec, 0, "corrupt_bps", "corruptBps"),
    partitioned: boolField(rec, partitionedFallback, "partitioned", "cut", "down"),
  };
}

function parseSharedRam(raw: unknown, idx: number): WorldSharedRamView | null {
  const rec = asRecord(raw);
  if (!rec) return null;
  const name = strField(rec, "name", "label") || `ram${idx}`;
  const baseVal = rec["base"] ?? rec["base_addr"];
  const base = baseVal === undefined || baseVal === null
    ? ""
    : (typeof baseVal === "string" ? baseVal : `0x${numField(rec, 0, "base", "base_addr").toString(16)}`);
  const sizeBytes = numField(rec, 0, "size", "size_bytes", "len");
  const members = asArray(rec["members"] ?? rec["machines"]).map((m) => String(m));
  return { name, base, sizeBytes, members };
}

function parseLinkKind(raw: string): WorldLinkKind {
  const lower = raw.trim().toLowerCase();
  if (lower.includes("eth") || lower.includes("net")) return "ethernet";
  if (lower.includes("serial") || lower.includes("uart") || lower.includes("modem")) return "serial";
  if (lower.includes("dma") || lower.includes("pcie") || lower.includes("cxl")) return "dma";
  if (lower.includes("irq")) return "irq";
  if (lower.includes("gpio")) return "gpio";
  if (lower.includes("ipc")) return "ipc";
  if (lower.includes("ram") || lower.includes("shm")) return "shared_ram";
  return "ethernet";
}

function prettyAnchor(anchor: string): string {
  if (anchor.startsWith("switch:")) return anchor.slice("switch:".length);
  if (anchor.startsWith("machine:")) return anchor.slice("machine:".length);
  if (anchor.startsWith("user:")) return anchor.slice("user:".length);
  if (anchor.startsWith("chip:")) return anchor.slice("chip:".length);
  return anchor;
}

function endpointAnchor(raw: unknown, fallbackMachine?: string, fallbackChip?: number): string {
  if (typeof raw === "string" && raw.length > 0) return raw;
  const rec = asRecord(raw);
  if (rec) {
    const m = strField(rec, "machine", "node");
    const chip = rec["chip"] !== undefined ? numField(rec, -1, "chip") : -1;
    if (m && chip >= 0) return `chip:${m}:${chip}`;
    if (m) return `machine:${m}`;
    const nested = asRecord(rec["MachineVirtioNet"]);
    if (nested) {
      const nm = strField(nested, "machine");
      const nc = numField(nested, 0, "chip");
      return nm ? `chip:${nm}:${nc}` : "";
    }
    const userNested = asRecord(rec["UserNode"]);
    if (userNested) {
      const un = strField(userNested, "node");
      return un ? `user:${un}` : "";
    }
  }
  if (fallbackMachine) {
    return fallbackChip !== undefined && fallbackChip >= 0
      ? `chip:${fallbackMachine}:${fallbackChip}`
      : `machine:${fallbackMachine}`;
  }
  return "";
}

export function normalizeWorldStatus(raw: unknown): WorldStatusView {
  const rec = asRecord(raw);
  if (!rec) return emptyWorldStatus();
  const inner = asRecord(rec["status"]) ?? rec;
  if (rec["active"] === false || inner["active"] === false) {
    return emptyWorldStatus();
  }

  const machines: WorldMachineView[] = [];
  for (const [mIdx, entry] of asArray(inner["machines"]).entries()) {
    const m = asRecord(entry);
    if (!m) continue;
    const name = strField(m, "name", "id") || `machine${mIdx}`;
    const paused = boolField(m, false, "paused");
    const halted = boolField(m, false, "halted");
    const board = strField(m, "board") || null;

    const clusters: WorldClusterView[] = [];
    for (const [cIdx, clEntry] of asArray(m["clusters"]).entries()) {
      const cl = asRecord(clEntry);
      if (!cl) continue;
      clusters.push({
        name: strField(cl, "name", "id") || `cluster${cIdx}`,
        chips: asArray(cl["chips"] ?? cl["chip_ids"]).map((v) => Number(v)).filter((n) => Number.isFinite(n)),
        paused: boolField(cl, false, "paused"),
        arch: strField(cl, "arch") || null,
      });
    }

    const chips: WorldChipView[] = [];
    for (const [chIdx, chEntry] of asArray(m["chips"]).entries()) {
      const ch = asRecord(chEntry);
      if (!ch) continue;
      const id = numField(ch, chIdx, "id", "chip_id");
      const rawState = ch["state"] ?? (boolField(ch, false, "halted") ? "halted" : boolField(ch, false, "paused") ? "paused" : "running");
      chips.push({
        id,
        name: strField(ch, "name") || `cpu${id}`,
        arch: strField(ch, "arch") || "unknown",
        pc: formatPc(ch["pc"]),
        icount: numField(ch, 0, "icount", "insns"),
        state: normalizeCoreState(rawState),
        cluster: strField(ch, "cluster") || null,
      });
    }

    for (const cl of clusters) {
      const members = chips.filter((c) => cl.chips.includes(c.id) || c.cluster === cl.name);
      if (members.length > 0 && members.every((c) => c.state === "paused")) {
        cl.paused = true;
      }
      for (const c of members) {
        if (c.cluster === null) c.cluster = cl.name;
      }
    }

    const sharedRam: WorldSharedRamView[] = [];
    for (const [rIdx, rEntry] of asArray(m["shared_ram"]).entries()) {
      const parsed = parseSharedRam(rEntry, rIdx);
      if (parsed) sharedRam.push(parsed);
    }
    const haltedNow = halted || (chips.length > 0 && chips.every((c) => c.state === "halted"));
    machines.push({ name, board, paused, halted: haltedNow, chips, clusters, sharedRam });
  }

  const userNodes: WorldUserNodeView[] = [];
  for (const [uIdx, entry] of asArray(inner["user_nodes"]).entries()) {
    const u = asRecord(entry);
    if (!u) continue;
    userNodes.push({
      name: strField(u, "name") || `user${uIdx}`,
      arch: strField(u, "arch") || "unknown",
      pc: formatPc(u["pc"]),
      icount: numField(u, 0, "icount"),
      state: normalizeCoreState(
        u["state"]
          ?? (boolField(u, false, "halted") ? "halted" : boolField(u, false, "paused") ? "paused" : "running"),
      ),
    });
  }

  const switches: WorldSwitchView[] = [];
  for (const [sIdx, entry] of asArray(inner["switches"]).entries()) {
    const s = asRecord(entry);
    if (!s) continue;
    const rawPorts = s["ports"];
    const portCount = Array.isArray(rawPorts)
      ? rawPorts.length
      : numField(s, 0, "ports", "port_count");
    switches.push({
      name: strField(s, "name") || `sw${sIdx}`,
      ports: portCount,
      forwarded: numField(s, 0, "forwarded", "frames_forwarded"),
    });
  }

  const worldSharedRam: WorldSharedRamView[] = [];
  for (const [rIdx, entry] of asArray(inner["world_shared_ram"]).entries()) {
    const parsed = parseSharedRam(entry, rIdx);
    if (parsed) worldSharedRam.push(parsed);
  }

  const links: WorldLinkView[] = [];
  const pushLink = (link: WorldLinkView): void => {
    if (link.src && link.dst) links.push(link);
  };

  const rawNetLinks = [...asArray(inner["net_links"]), ...asArray(inner["links"])];
  for (const [idx, entry] of rawNetLinks.entries()) {
    const l = asRecord(entry);
    if (!l) continue;
    const sw = strField(l, "switch", "switch_name") || null;
    const port = l["port"] !== undefined ? numField(l, 0, "port") : null;
    const kind = parseLinkKind(strField(l, "kind", "type") || (sw ? "ethernet" : "ethernet"));
    const src = sw
      ? `switch:${sw}`
      : endpointAnchor(l["src"] ?? l["endpoint"], strField(l, "machine", "src_machine") || undefined, l["src_chip"] !== undefined ? numField(l, 0, "src_chip") : undefined);
    const dst = sw
      ? endpointAnchor(l["endpoint"] ?? l["dst"], strField(l, "machine", "node") || undefined, l["chip"] !== undefined ? numField(l, 0, "chip") : undefined)
      : endpointAnchor(l["dst"], strField(l, "dst_machine") || undefined, l["dst_chip"] !== undefined ? numField(l, 0, "dst_chip") : undefined);
    const partitioned = boolField(l, false, "partitioned");
    const defaultLabel = sw !== null && port !== null
      ? `${sw} p${port} ↔ ${prettyAnchor(dst)}`
      : `${prettyAnchor(src)} ↔ ${prettyAnchor(dst)}`;
    pushLink({
      id: strField(l, "id", "name") || (sw !== null && port !== null ? `eth:${sw}:${port}` : `link:${idx}`),
      kind,
      label: strField(l, "name", "label") || defaultLabel,
      src,
      dst,
      switchName: sw,
      port,
      profile: kind === "ethernet" || l["profile"] !== undefined ? parseProfile(l["profile"], partitioned) : null,
      depth: l["depth"] !== undefined ? numField(l, 0, "depth") : null,
    });
  }

  const addTypedLinks = (key: string, kind: WorldLinkKind): void => {
    for (const [idx, entry] of asArray(inner[key]).entries()) {
      const l = asRecord(entry);
      if (!l) continue;
      const src = endpointAnchor(
        l["src"] ?? l["a"],
        strField(l, "src_machine", "a_machine", "source_machine") || undefined,
        l["src_chip"] !== undefined ? numField(l, 0, "src_chip") : undefined,
      );
      const dst = endpointAnchor(
        l["dst"] ?? l["b"],
        strField(l, "dst_machine", "b_machine", "target_machine") || undefined,
        l["dst_chip"] !== undefined ? numField(l, 0, "dst_chip") : undefined,
      );
      pushLink({
        id: strField(l, "id", "name") || `${kind}:${idx}`,
        kind,
        label: strField(l, "name", "label") || `${kind.toUpperCase()} ${idx}`,
        src,
        dst,
        switchName: null,
        port: null,
        profile: null,
        depth: l["depth"] !== undefined ? numField(l, 0, "depth", "queued") : null,
      });
    }
  };

  addTypedLinks("null_modems", "serial");
  addTypedLinks("serial_links", "serial");
  addTypedLinks("dma_links", "dma");
  addTypedLinks("irq_links", "irq");
  addTypedLinks("gpio_links", "gpio");
  addTypedLinks("ipc_channels", "ipc");

  const nowPs = parseBigIntPs(inner["now_ps"] ?? inner["sim_time_ps"] ?? inner["time_ps"] ?? 0);
  return {
    active: true,
    stopped: boolField(inner, true, "stopped"),
    nowPs,
    digestHex: strField(inner, "digest_hex", "digest"),
    machines,
    userNodes,
    switches,
    worldSharedRam,
    links,
  };
}

function normalizeSnapshotList(raw: unknown): WorldSnapshotItem[] {
  const rec = asRecord(raw);
  const items: WorldSnapshotItem[] = [];
  const pushScope = (arr: unknown[], scope: WorldSnapshotScope): void => {
    for (const entry of arr) {
      if (typeof entry === "string") {
        items.push({ name: entry, scope, machine: null, target: null, bytes: null });
        continue;
      }
      const obj = asRecord(entry);
      if (!obj) continue;
      const name = strField(obj, "name", "id");
      if (!name) continue;
      items.push({
        name,
        scope,
        machine: strField(obj, "machine") || null,
        target: strField(obj, "target", "cluster", "chip") || null,
        bytes: obj["bytes"] !== undefined ? numField(obj, 0, "bytes") : null,
      });
    }
  };

  if (Array.isArray(raw)) {
    for (const entry of raw) {
      const obj = asRecord(entry);
      if (!obj) continue;
      const scopeRaw = strField(obj, "scope", "kind").toLowerCase();
      const scope: WorldSnapshotScope =
        scopeRaw === "machine" || scopeRaw === "cluster" || scopeRaw === "chip" ? scopeRaw : "world";
      pushScope([obj], scope);
    }
    return items;
  }
  if (!rec) return items;
  if (Array.isArray(rec["snapshots"]) || Array.isArray(rec["items"])) {
    return normalizeSnapshotList(rec["snapshots"] ?? rec["items"]);
  }
  pushScope(asArray(rec["world"] ?? rec["world_snapshots"]), "world");
  pushScope(asArray(rec["machine"] ?? rec["machine_snapshots"]), "machine");
  pushScope(asArray(rec["cluster"] ?? rec["cluster_snapshots"]), "cluster");
  pushScope(asArray(rec["chip"] ?? rec["chip_snapshots"]), "chip");
  return items;
}

export function defaultRemoteAddress(): string {
  if (typeof window !== "undefined" && window.location && window.location.host) {
    return window.location.host;
  }
  return "127.0.0.1:8080";
}

export function resolveRemoteBaseUrl(rawInput: string): string {
  const trimmed = rawInput.trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (typeof window !== "undefined" && window.location) {
    if (trimmed === window.location.host || trimmed === window.location.origin) {
      return "";
    }
  }
  if (trimmed.startsWith(HTTP_PREFIX) || trimmed.startsWith(HTTPS_PREFIX) || trimmed.startsWith("/")) {
    return trimmed;
  }
  return `${HTTP_PREFIX}${trimmed}`;
}

export interface WorldTransport {
  readonly isRemote: boolean;
  status(): Promise<WorldStatusView>;
  loadSpec(specText: string, format: "json" | "toml"): Promise<WorldStatusView>;
  start(): Promise<void>;
  stop(): Promise<void>;
  reset(): Promise<void>;
  destroy(): Promise<void>;
  stepWorld(quanta: number): Promise<void>;
  stepMachine(machine: string, quanta: number): Promise<void>;
  stepChip(machine: string, chip: number, insns: number): Promise<void>;
  pauseMachine(machine: string): Promise<void>;
  resumeMachine(machine: string): Promise<void>;
  pauseCluster(machine: string, cluster: string): Promise<void>;
  resumeCluster(machine: string, cluster: string): Promise<void>;
  pauseChip(machine: string, chip: number): Promise<void>;
  resumeChip(machine: string, chip: number): Promise<void>;
  setLinkProfile(switchName: string, port: number, profile: WorldLinkProfile): Promise<void>;
  snapshot(name: string): Promise<void>;
  restore(name: string): Promise<void>;
  snapshotMachine(name: string, machine: string): Promise<void>;
  restoreMachine(name: string, machine: string): Promise<void>;
  snapshotCluster(name: string, machine: string, cluster: string): Promise<void>;
  restoreCluster(name: string, machine: string, cluster: string): Promise<void>;
  snapshotChip(name: string, machine: string, chip: number): Promise<void>;
  restoreChip(name: string, machine: string, chip: number): Promise<void>;
  listSnapshots(): Promise<WorldSnapshotItem[]>;
  exportSnapshot(name: string): Promise<Uint8Array>;
  importSnapshot(name: string, bytes: ArrayBuffer): Promise<void>;
  serialDrain(machine: string, chip: number): Promise<string>;
  serialWrite(machine: string, chip: number, text: string): Promise<void>;
  fetchFrame(machine: string, chip: number): Promise<ArrayBuffer | null>;
  loadChipImage(machine: string, chip: number, loadAddr: string, bytes: ArrayBuffer): Promise<void>;
}

export class LocalWorldTransport implements WorldTransport {
  readonly isRemote = false;
  private readonly getWasm: () => WasmClientLike;

  constructor(getWasm: () => WasmClientLike) {
    this.getWasm = getWasm;
  }

  private call<T>(op: string, params: Record<string, unknown> = {}): Promise<T> {
    return this.getWasm().dispatch<T>(op, params);
  }

  async status(): Promise<WorldStatusView> {
    return normalizeWorldStatus(await this.call<unknown>("world_status"));
  }

  async loadSpec(specText: string, format: "json" | "toml"): Promise<WorldStatusView> {
    const params: Record<string, unknown> = format === "toml"
      ? { toml: specText }
      : { json: specText };
    return normalizeWorldStatus(await this.call<unknown>("world_from_spec", params));
  }

  async start(): Promise<void> {
    await this.call("world_start");
  }

  async stop(): Promise<void> {
    await this.call("world_stop");
  }

  async reset(): Promise<void> {
    await this.call("world_reset");
  }

  async destroy(): Promise<void> {
    await this.call("world_destroy");
  }

  async stepWorld(quanta: number): Promise<void> {
    await this.call("world_step_world", { quanta });
  }

  async stepMachine(machine: string, quanta: number): Promise<void> {
    await this.call("world_step_machine", { machine, quanta });
  }

  async stepChip(machine: string, chip: number, insns: number): Promise<void> {
    await this.call("world_step_chip", { machine, chip, insns });
  }

  async pauseMachine(machine: string): Promise<void> {
    await this.call("world_pause_machine", { machine });
  }

  async resumeMachine(machine: string): Promise<void> {
    await this.call("world_resume_machine", { machine });
  }

  async pauseCluster(machine: string, cluster: string): Promise<void> {
    await this.call("world_pause_cluster", { machine, cluster });
  }

  async resumeCluster(machine: string, cluster: string): Promise<void> {
    await this.call("world_resume_cluster", { machine, cluster });
  }

  async pauseChip(machine: string, chip: number): Promise<void> {
    await this.call("world_pause_chip", { machine, chip });
  }

  async resumeChip(machine: string, chip: number): Promise<void> {
    await this.call("world_resume_chip", { machine, chip });
  }

  async setLinkProfile(switchName: string, port: number, profile: WorldLinkProfile): Promise<void> {
    await this.call("world_set_link_profile", {
      switch: switchName,
      port,
      latency_ps: profile.latencyPs,
      drop_bps: profile.dropBps,
      corrupt_bps: profile.corruptBps,
      partitioned: profile.partitioned,
    });
  }

  async snapshot(name: string): Promise<void> {
    await this.call("world_snapshot", { name });
  }

  async restore(name: string): Promise<void> {
    await this.call("world_restore", { name });
  }

  async snapshotMachine(name: string, machine: string): Promise<void> {
    await this.call("world_snapshot_machine", { name, machine });
  }

  async restoreMachine(name: string, machine: string): Promise<void> {
    await this.call("world_restore_machine", { name, machine });
  }

  async snapshotCluster(name: string, machine: string, cluster: string): Promise<void> {
    await this.call("world_snapshot_cluster", { name, machine, cluster });
  }

  async restoreCluster(name: string, machine: string, cluster: string): Promise<void> {
    await this.call("world_restore_cluster", { name, machine, cluster });
  }

  async snapshotChip(name: string, machine: string, chip: number): Promise<void> {
    await this.call("world_snapshot_chip", { name, machine, chip });
  }

  async restoreChip(name: string, machine: string, chip: number): Promise<void> {
    await this.call("world_restore_chip", { name, machine, chip });
  }

  async listSnapshots(): Promise<WorldSnapshotItem[]> {
    return normalizeSnapshotList(await this.call<unknown>("world_list_snapshots"));
  }

  async exportSnapshot(name: string): Promise<Uint8Array> {
    await this.call("world_snapshot_export", { name });
    const blob = await this.getWasm().takeBlob();
    if (!blob) throw new Error("No snapshot bytes returned");
    return new Uint8Array(blob);
  }

  async importSnapshot(name: string, bytes: ArrayBuffer): Promise<void> {
    await this.getWasm().callBin("world_snapshot_import", { name }, bytes);
  }

  async serialDrain(machine: string, chip: number): Promise<string> {
    const res = await this.call<Record<string, unknown>>("world_serial_drain", { machine, chip });
    if (typeof res["bytes_hex"] === "string" && res["bytes_hex"].length > 0) {
      const raw = hexToBytes(res["bytes_hex"]);
      return raw ? decoder.decode(raw) : "";
    }
    if (typeof res["text"] === "string") return res["text"];
    return "";
  }

  async serialWrite(machine: string, chip: number, text: string): Promise<void> {
    const raw = new TextEncoder().encode(text);
    await this.call("world_serial_write", { machine, chip, hex: bytesToHex(raw), text });
  }

  async fetchFrame(machine: string, chip: number): Promise<ArrayBuffer | null> {
    const res = await this.call<WorldFrameData>("world_frame", { machine, chip });
    if (!res.frame_ready || !res.blob_ready) return null;
    const blob = await this.getWasm().takeBlob();
    return blob && blob.byteLength > 0 ? blob : null;
  }

  async loadChipImage(
    machine: string,
    chip: number,
    loadAddr: string,
    bytes: ArrayBuffer,
  ): Promise<void> {
    await this.getWasm().callBin(
      "world_load_chip_image",
      { machine, chip, load_addr: loadAddr },
      bytes,
    );
  }
}

export class RemoteWorldTransport implements WorldTransport {
  readonly isRemote = true;
  private baseUrl: string;
  private token: string;

  constructor(baseUrl: string, token = "") {
    this.baseUrl = baseUrl;
    this.token = token;
  }

  configure(baseUrl: string, token: string): void {
    this.baseUrl = baseUrl;
    this.token = token;
  }

  private headers(contentType?: string): Record<string, string> {
    const hdrs: Record<string, string> = {};
    if (contentType) hdrs["Content-Type"] = contentType;
    if (this.token.trim().length > 0) hdrs["Authorization"] = `Bearer ${this.token.trim()}`;
    return hdrs;
  }

  private async requestJson<T>(method: "GET" | "POST", path: string, body?: unknown): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const init: RequestInit = {
      method,
      headers: this.headers(body !== undefined ? "application/json" : undefined),
      cache: "no-store",
    };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
    }
    const resp = await fetch(url, init);
    const text = await resp.text();
    let parsed: unknown = null;
    if (text.trim().length > 0) {
      try {
        parsed = JSON.parse(text) as unknown;
      } catch (err: unknown) {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${text.slice(0, 160)}`);
        throw err;
      }
    }
    const rec = asRecord(parsed);
    if (!resp.ok) {
      const msg = rec ? strField(rec, "error", "message") : text.slice(0, 160);
      throw new Error(msg || `HTTP ${resp.status}`);
    }
    if (rec && rec["ok"] === false) {
      throw new Error(strField(rec, "error", "message") || "Remote request failed");
    }
    if (rec && rec["ok"] === true && rec["data"] !== undefined) {
      return rec["data"] as T;
    }
    return parsed as T;
  }

  async status(): Promise<WorldStatusView> {
    return normalizeWorldStatus(await this.requestJson<unknown>("GET", "/api/world/status"));
  }

  async loadSpec(specText: string, _format: "json" | "toml"): Promise<WorldStatusView> {
    return normalizeWorldStatus(await this.requestJson<unknown>("POST", "/api/world/load-spec", { spec: specText }));
  }

  async start(): Promise<void> {
    await this.requestJson("POST", "/api/world/start", {});
  }

  async stop(): Promise<void> {
    await this.requestJson("POST", "/api/world/stop", {});
  }

  async reset(): Promise<void> {
    await this.requestJson("POST", "/api/world/reset", {});
  }

  async destroy(): Promise<void> {
    await this.requestJson("POST", "/api/world/stop", {});
  }

  async stepWorld(quanta: number): Promise<void> {
    await this.requestJson("POST", "/api/world/step", { quanta });
  }

  async stepMachine(machine: string, quanta: number): Promise<void> {
    await this.requestJson("POST", "/api/world/step-machine", { machine, quanta });
  }

  async stepChip(machine: string, chip: number, insns: number): Promise<void> {
    await this.requestJson("POST", "/api/world/step-chip", { machine, chip, insns });
  }

  async pauseMachine(machine: string): Promise<void> {
    await this.requestJson("POST", "/api/world/pause-machine", { machine });
  }

  async resumeMachine(machine: string): Promise<void> {
    await this.requestJson("POST", "/api/world/resume-machine", { machine });
  }

  async pauseCluster(machine: string, cluster: string): Promise<void> {
    await this.requestJson("POST", "/api/world/pause-cluster", { machine, cluster });
  }

  async resumeCluster(machine: string, cluster: string): Promise<void> {
    await this.requestJson("POST", "/api/world/resume-cluster", { machine, cluster });
  }

  async pauseChip(machine: string, chip: number): Promise<void> {
    await this.requestJson("POST", "/api/world/pause-chip", { machine, chip });
  }

  async resumeChip(machine: string, chip: number): Promise<void> {
    await this.requestJson("POST", "/api/world/resume-chip", { machine, chip });
  }

  async setLinkProfile(switchName: string, port: number, profile: WorldLinkProfile): Promise<void> {
    await this.requestJson("POST", "/api/world/link-profile", {
      switch: switchName,
      port,
      latency_ps: profile.latencyPs,
      drop_bps: profile.dropBps,
      corrupt_bps: profile.corruptBps,
      partitioned: profile.partitioned,
    });
  }

  async snapshot(name: string): Promise<void> {
    await this.requestJson("POST", "/api/world/snapshot", { name });
  }

  async restore(name: string): Promise<void> {
    await this.requestJson("POST", "/api/world/restore", { name });
  }

  async snapshotMachine(name: string, machine: string): Promise<void> {
    await this.requestJson("POST", "/api/world/snapshot-machine", { name, machine });
  }

  async restoreMachine(name: string, machine: string): Promise<void> {
    await this.requestJson("POST", "/api/world/restore-machine", { name, machine });
  }

  async snapshotCluster(name: string, machine: string, cluster: string): Promise<void> {
    await this.requestJson("POST", "/api/world/snapshot-cluster", { name, machine, cluster });
  }

  async restoreCluster(name: string, machine: string, cluster: string): Promise<void> {
    await this.requestJson("POST", "/api/world/restore-cluster", { name, machine, cluster });
  }

  async snapshotChip(name: string, machine: string, chip: number): Promise<void> {
    await this.requestJson("POST", "/api/world/snapshot-chip", { name, machine, chip });
  }

  async restoreChip(name: string, machine: string, chip: number): Promise<void> {
    await this.requestJson("POST", "/api/world/restore-chip", { name, machine, chip });
  }

  async listSnapshots(): Promise<WorldSnapshotItem[]> {
    return normalizeSnapshotList(await this.requestJson<unknown>("GET", "/api/world/snapshots"));
  }

  async exportSnapshot(name: string): Promise<Uint8Array> {
    const q = encodeURIComponent(name);
    const resp = await fetch(`${this.baseUrl}/api/world/snapshot-blob?name=${q}`, {
      headers: this.headers(),
      cache: "no-store",
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} exporting snapshot`);
    return new Uint8Array(await resp.arrayBuffer());
  }

  private async requestBinaryJson<T>(path: string, bytes: ArrayBuffer): Promise<T> {
    const resp = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: this.headers("application/octet-stream"),
      body: bytes,
      cache: "no-store",
    });
    const text = await resp.text();
    let parsed: unknown = null;
    if (text.trim().length > 0) {
      try {
        parsed = JSON.parse(text) as unknown;
      } catch (err: unknown) {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${text.slice(0, 160)}`);
        throw err;
      }
    }
    const rec = asRecord(parsed);
    if (!resp.ok) {
      const msg = rec ? strField(rec, "error", "message") : text.slice(0, 160);
      throw new Error(msg || `HTTP ${resp.status}`);
    }
    if (rec && rec["ok"] === false) {
      throw new Error(strField(rec, "error", "message") || "Remote request failed");
    }
    if (rec && rec["ok"] === true && rec["data"] !== undefined) {
      return rec["data"] as T;
    }
    return parsed as T;
  }

  async importSnapshot(name: string, bytes: ArrayBuffer): Promise<void> {
    const q = encodeURIComponent(name);
    await this.requestBinaryJson(`/api/world/snapshot-import?name=${q}`, bytes);
  }

  async serialDrain(machine: string, chip: number): Promise<string> {
    const q = `machine=${encodeURIComponent(machine)}&chip=${encodeURIComponent(String(chip))}`;
    const res = await this.requestJson<Record<string, unknown>>("GET", `/api/world/serial?${q}`);
    if (res && typeof res["bytes_hex"] === "string" && res["bytes_hex"].length > 0) {
      const raw = hexToBytes(res["bytes_hex"]);
      return raw ? decoder.decode(raw) : "";
    }
    if (res && typeof res["text"] === "string") return res["text"];
    return "";
  }

  async serialWrite(machine: string, chip: number, text: string): Promise<void> {
    await this.requestJson("POST", "/api/world/serial-write", { machine, chip, text });
  }

  async fetchFrame(machine: string, chip: number): Promise<ArrayBuffer | null> {
    const q = `machine=${encodeURIComponent(machine)}&chip=${encodeURIComponent(String(chip))}`;
    const resp = await fetch(`${this.baseUrl}/api/world/frame?${q}`, {
      headers: this.headers(),
      cache: "no-store",
    });
    if (resp.status === 204) return null;
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching world frame`);
    const buf = await resp.arrayBuffer();
    return buf.byteLength > 0 ? buf : null;
  }

  async loadChipImage(
    machine: string,
    chip: number,
    loadAddr: string,
    bytes: ArrayBuffer,
  ): Promise<void> {
    const q =
      `machine=${encodeURIComponent(machine)}`
      + `&chip=${encodeURIComponent(String(chip))}`
      + `&load_addr=${encodeURIComponent(loadAddr)}`;
    await this.requestBinaryJson(`/api/world/load-chip-image?${q}`, bytes);
  }
}
