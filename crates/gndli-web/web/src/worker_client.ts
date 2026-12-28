// SPDX-License-Identifier: MIT OR Apache-2.0
// Main-thread async RPC client for `./worker.js` with zero-copy ArrayBuffer transfer.
// Falls back transparently to direct in-process `GondeliWasm` when `Worker` is unavailable.

import type {
  EmuData,
  LoadBinaryData,
  LoadIsaData,
  ProbeBinaryData,
  SysFramePush,
  SysRunData,
  SysTickPush,
  WasmCapabilities,
  WasmClientLike,
} from "./types.js";
import { GondeliWasm, errorMessage, hexToBytes } from "./wasm.js";
import { WasmJitRunner, runTier0WithDelta, shouldInvalidateJitForEmuParams } from "./wasm_jit.js";
import type { WorldSerialPush, WorldSerialTarget, WorldTickPush } from "./world_types.js";

export interface WorkerClientEvents {
  onSysFrame?: (push: SysFramePush) => void;
  onSysSerial?: (bytes: Uint8Array) => void;
  onSysTick?: (tick: SysTickPush) => void;
  onSysError?: (message: string) => void;
  onWorldTick?: (tick: WorldTickPush) => void;
  onWorldSerial?: (push: WorldSerialPush) => void;
  onWorldError?: (message: string) => void;
}

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
}

function toOwnedBuffer(bytes: Uint8Array | ArrayBuffer): ArrayBuffer {
  if (bytes instanceof ArrayBuffer) return bytes;
  const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength));
  copy.set(bytes);
  return copy.buffer;
}

export class GondeliWorkerClient implements WasmClientLike {
  readonly version: string;
  readonly capabilities: WasmCapabilities;
  readonly isWorker = true;
  private readonly worker: Worker;
  private readonly events: WorkerClientEvents;
  private readonly pending = new Map<number, PendingCall>();
  private nextId = 1;

  private constructor(
    worker: Worker,
    version: string,
    capabilities: WasmCapabilities,
    events: WorkerClientEvents,
  ) {
    this.worker = worker;
    this.version = version;
    this.capabilities = capabilities;
    this.events = events;
    this.worker.addEventListener("message", (ev: MessageEvent) => this.handleMessage(ev.data));
    this.worker.addEventListener("error", (ev: ErrorEvent) => {
      const msg = ev.message || "Web Worker runtime error";
      this.events.onSysError?.(msg);
      this.rejectAll(new Error(msg));
    });
  }

  static async create(
    wasmUrl = "./gndli_web.wasm",
    events: WorkerClientEvents = {},
  ): Promise<WasmClientLike> {
    if (typeof Worker !== "function") {
      return DirectWasmClient.create(wasmUrl, events);
    }
    const resolvedWasmUrl =
      typeof window !== "undefined" && window.location
        ? new URL(wasmUrl, window.location.href).href
        : wasmUrl;
    let worker: Worker;
    try {
      worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    } catch (err: unknown) {
      console.warn("ES-module Web Worker unavailable; falling back to main-thread Wasm", err);
      return DirectWasmClient.create(wasmUrl, events);
    }

    const initInfo = await new Promise<{ version: string; capabilities: WasmCapabilities }>(
      (resolve, reject) => {
        const handleInitMsg = (ev: MessageEvent): void => {
          const msg = ev.data as { kind?: string; id?: number; ok?: boolean; result?: unknown; error?: string };
          if (msg?.kind !== "resp" || msg.id !== 0) return;
          cleanup();
          if (msg.ok) {
            resolve(msg.result as { version: string; capabilities: WasmCapabilities });
          } else {
            reject(new Error(msg.error || "Worker init failed"));
          }
        };
        const handleInitErr = (ev: ErrorEvent): void => {
          cleanup();
          reject(new Error(ev.message || "Worker failed to load"));
        };
        const cleanup = (): void => {
          worker.removeEventListener("message", handleInitMsg);
          worker.removeEventListener("error", handleInitErr);
        };
        worker.addEventListener("message", handleInitMsg);
        worker.addEventListener("error", handleInitErr);
        worker.postMessage({ id: 0, cmd: "init", url: resolvedWasmUrl });
      },
    ).catch((err: unknown) => {
      worker.terminate();
      throw err;
    });

    return new GondeliWorkerClient(worker, initInfo.version, initInfo.capabilities, events);
  }

  private rejectAll(err: Error): void {
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
  }

  private handleMessage(raw: unknown): void {
    if (!raw || typeof raw !== "object") return;
    const msg = raw as Record<string, unknown>;
    const kind = msg["kind"];
    if (kind === "resp") {
      const id = Number(msg["id"]);
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (msg["ok"] === true) {
        entry.resolve(msg["result"]);
      } else {
        entry.reject(new Error(String(msg["error"] ?? "Worker request failed")));
      }
    } else if (kind === "sys_frame") {
      const frame = msg["frame"];
      if (frame instanceof ArrayBuffer) {
        this.events.onSysFrame?.({ frame, frameSeq: Number(msg["frameSeq"] ?? 0) });
      }
    } else if (kind === "sys_serial") {
      const data = msg["data"];
      if (data instanceof ArrayBuffer) {
        this.events.onSysSerial?.(new Uint8Array(data));
      }
    } else if (kind === "sys_tick") {
      this.events.onSysTick?.({
        running: Boolean(msg["running"]),
        halted: Boolean(msg["halted"]),
        waitingForIrq: Boolean(msg["waitingForIrq"]),
        totalInsns: Number(msg["totalInsns"] ?? 0),
        mips: Number(msg["mips"] ?? 0),
        width: Number(msg["width"] ?? 0),
        height: Number(msg["height"] ?? 0),
        frameSeq: Number(msg["frameSeq"] ?? 0),
        exit: String(msg["exit"] ?? ""),
      });
    } else if (kind === "sys_error") {
      this.events.onSysError?.(String(msg["error"] ?? "VM execution error"));
    } else if (kind === "world_tick") {
      this.events.onWorldTick?.({
        running: Boolean(msg["running"]),
        status: msg["status"] ?? null,
        exit: String(msg["exit"] ?? ""),
      });
    } else if (kind === "world_serial") {
      const data = msg["data"];
      if (data instanceof ArrayBuffer) {
        this.events.onWorldSerial?.({
          machine: String(msg["machine"] ?? ""),
          chip: Number(msg["chip"] ?? 0),
          data,
        });
      }
    } else if (kind === "world_error") {
      this.events.onWorldError?.(String(msg["error"] ?? "World execution error"));
    }
  }

  private send<T>(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const id = this.nextId;
    this.nextId += 1;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
  }

  dispatch<T>(op: string, params: Record<string, unknown> = {}): Promise<T> {
    return this.send<T>({ cmd: "dispatch", op, params });
  }

  callBin<T>(
    op: string,
    params: Record<string, unknown>,
    bytes: Uint8Array | ArrayBuffer,
  ): Promise<T> {
    const buf = toOwnedBuffer(bytes);
    return this.send<T>({ cmd: "callBin", op, params, buf }, [buf]);
  }

  loadBinary(bytes: Uint8Array | ArrayBuffer): Promise<LoadBinaryData> {
    const buf = toOwnedBuffer(bytes);
    return this.send<LoadBinaryData>({ cmd: "loadBinary", buf }, [buf]);
  }

  loadIsa(bytes: Uint8Array | ArrayBuffer): Promise<LoadIsaData> {
    const buf = toOwnedBuffer(bytes);
    return this.send<LoadIsaData>({ cmd: "loadIsa", buf }, [buf]);
  }

  probeBinary(bytes: Uint8Array | ArrayBuffer): Promise<ProbeBinaryData | null> {
    const buf = toOwnedBuffer(bytes);
    return this.send<ProbeBinaryData | null>({ cmd: "probeBinary", buf }, [buf]);
  }

  probeBinaryZeroCopy(buf: ArrayBuffer): Promise<{ probe: ProbeBinaryData | null; buf: ArrayBuffer }> {
    return this.send<{ probe: ProbeBinaryData | null; buf: ArrayBuffer }>(
      { cmd: "probeBinary", buf, returnBuf: true },
      [buf],
    );
  }

  emuRunJit(
    params: Record<string, unknown>,
    useJit: boolean,
    hotThreshold = 4,
  ): Promise<EmuData> {
    return this.send<EmuData>({ cmd: "emuRunJit", params, useJit, hotThreshold });
  }

  jitReset(): Promise<void> {
    return this.send<void>({ cmd: "jitReset" });
  }

  sysStartLoop(quanta: number, maxInsns: number): Promise<void> {
    return this.send<void>({ cmd: "sysStartLoop", quanta, maxInsns });
  }

  sysStopLoop(): Promise<void> {
    return this.send<void>({ cmd: "sysStopLoop" });
  }

  sysFrame(): Promise<ArrayBuffer | null> {
    return this.send<ArrayBuffer | null>({ cmd: "sysFrame" });
  }

  takeBlob(): Promise<ArrayBuffer | null> {
    return this.send<ArrayBuffer | null>({ cmd: "takeBlob" });
  }

  worldStartLoop(
    quanta: number,
    intervalMs = 16,
    serialTarget?: WorldSerialTarget | null,
  ): Promise<void> {
    return this.send<void>({ cmd: "worldStartLoop", quanta, intervalMs, serialTarget });
  }

  worldStopLoop(): Promise<void> {
    return this.send<void>({ cmd: "worldStopLoop" });
  }

  worldSetSerialTarget(target: WorldSerialTarget | null): Promise<void> {
    return this.send<void>({ cmd: "worldSetSerialTarget", serialTarget: target });
  }

  terminate(): void {
    this.worker.terminate();
    this.rejectAll(new Error("Worker terminated"));
  }
}

export class DirectWasmClient implements WasmClientLike {
  readonly version: string;
  readonly capabilities: WasmCapabilities;
  readonly isWorker = false;
  private readonly wasm: GondeliWasm;
  private readonly jit: WasmJitRunner;
  private readonly events: WorkerClientEvents;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private opQueue: Promise<void> = Promise.resolve();
  private busy = false;
  private running = false;
  private lastFrameSeq = -1;
  private totalInsns = 0;
  private worldTimer: ReturnType<typeof setTimeout> | null = null;
  private worldRunning = false;
  private worldLoopEpoch = 0;
  private worldSerialTarget: WorldSerialTarget | null = null;

  constructor(wasm: GondeliWasm, events: WorkerClientEvents = {}) {
    this.wasm = wasm;
    this.jit = new WasmJitRunner(wasm);
    this.events = events;
    this.version = wasm.version;
    this.capabilities = wasm.capabilities;
  }

  static async create(
    wasmUrl = "./gndli_web.wasm",
    events: WorkerClientEvents = {},
  ): Promise<DirectWasmClient> {
    const wasm = await GondeliWasm.load(wasmUrl);
    return new DirectWasmClient(wasm, events);
  }

  private enqueue<T>(fn: () => Promise<T> | T): Promise<T> {
    const run = this.opQueue.then(async () => {
      this.busy = true;
      try {
        return await fn();
      } finally {
        this.busy = false;
      }
    });
    this.opQueue = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  private async beforeOp(op: string, params: Record<string, unknown>): Promise<void> {
    if (
      op === "load_binary"
      || op === "load_isa"
      || op === "load_isa_slaspec"
      || op === "ttd_seek"
      || op === "sys_reset"
      || op === "sys_restore"
      || op === "sys_boot"
      || (op === "emu_run" && shouldInvalidateJitForEmuParams(params))
    ) {
      this.jit.invalidate(false);
    }
    if (op === "sys_boot" || op === "sys_reset" || op === "sys_restore" || op === "sys_stop") {
      this.stopLoopSync();
      this.lastFrameSeq = -1;
      this.totalInsns = 0;
    }
    if (
      op === "world_stop"
      || op === "world_destroy"
      || op === "world_from_spec"
      || op === "world_reset"
      || op === "world_restore"
      || op === "reset"
    ) {
      this.stopWorldLoopSync();
    }
  }

  private stopLoopSync(): void {
    this.running = false;
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  private stopWorldLoopSync(): void {
    this.worldRunning = false;
    this.worldLoopEpoch += 1;
    if (this.worldTimer !== null) {
      clearTimeout(this.worldTimer);
      this.worldTimer = null;
    }
  }

  dispatch<T>(op: string, params: Record<string, unknown> = {}): Promise<T> {
    return this.enqueue(async () => {
      await this.beforeOp(op, params);
      return this.wasm.dispatch<T>(op, params);
    });
  }

  callBin<T>(
    op: string,
    params: Record<string, unknown>,
    bytes: Uint8Array | ArrayBuffer,
  ): Promise<T> {
    return this.enqueue(async () => {
      await this.beforeOp(op, params);
      return this.wasm.callBin<T>(op, params, bytes);
    });
  }

  loadBinary(bytes: Uint8Array | ArrayBuffer): Promise<LoadBinaryData> {
    return this.enqueue(() => {
      this.jit.invalidate(false);
      return this.wasm.loadBinary(bytes);
    });
  }

  loadIsa(bytes: Uint8Array | ArrayBuffer): Promise<LoadIsaData> {
    return this.enqueue(() => {
      this.jit.invalidate(false);
      return this.wasm.loadIsa(bytes);
    });
  }

  probeBinary(bytes: Uint8Array | ArrayBuffer): Promise<ProbeBinaryData | null> {
    return this.enqueue(() => this.wasm.probeBinary(bytes));
  }

  emuRunJit(
    params: Record<string, unknown>,
    useJit: boolean,
    hotThreshold = 4,
  ): Promise<EmuData> {
    return this.enqueue(async () => {
      if (shouldInvalidateJitForEmuParams(params)) {
        this.jit.invalidate(false);
      }
      if (useJit) {
        return this.jit.runUser(params, hotThreshold);
      }
      return runTier0WithDelta(this.wasm, params, this.jit.compiledCount());
    });
  }

  jitReset(): Promise<void> {
    return this.enqueue(() => {
      this.jit.reset();
    });
  }

  async sysStartLoop(quanta: number, maxInsns: number): Promise<void> {
    this.stopLoopSync();
    this.running = true;
    const step = (): void => {
      this.timer = null;
      if (!this.running) return;
      if (this.busy) {
        this.timer = setTimeout(step, 4);
        return;
      }
      try {
        const res = this.wasm.dispatch<SysRunData>("sys_run", { quanta, max_insns: maxInsns });
        this.totalInsns = typeof res.total_insns === "number"
          ? res.total_insns
          : this.totalInsns + Number(res.insns ?? 0);
        if (res.serial_tx_hex) {
          const raw = hexToBytes(res.serial_tx_hex);
          if (raw && raw.byteLength > 0) this.events.onSysSerial?.(raw);
        }
        const seq = typeof res.frame_seq === "number" ? res.frame_seq : -1;
        const shouldFetch =
          res.frame_ready === true
          || (res.frame_ready !== false && seq >= 0 && seq !== this.lastFrameSeq);
        if (shouldFetch) {
          const frame = this.wasm.takeSysFrame();
          if (frame && frame.byteLength > 0) {
            this.lastFrameSeq = seq >= 0 ? seq : this.lastFrameSeq + 1;
            this.events.onSysFrame?.({ frame: frame.buffer, frameSeq: this.lastFrameSeq });
          }
        }
        const halted = Boolean(res.halted);
        this.events.onSysTick?.({
          running: !halted,
          halted,
          waitingForIrq: Boolean(res.waiting_for_irq),
          totalInsns: this.totalInsns,
          mips: 0,
          width: Number(res.width ?? 0),
          height: Number(res.height ?? 0),
          frameSeq: Math.max(0, this.lastFrameSeq),
          exit: res.exit ?? "running",
        });
        if (halted) {
          this.running = false;
          return;
        }
        this.timer = setTimeout(step, 16);
      } catch (err: unknown) {
        this.running = false;
        this.events.onSysError?.(errorMessage(err));
      }
    };
    this.timer = setTimeout(step, 0);
  }

  async sysStopLoop(): Promise<void> {
    this.stopLoopSync();
  }

  sysFrame(): Promise<ArrayBuffer | null> {
    return this.enqueue(() => {
      const frame = this.wasm.takeSysFrame();
      return frame ? frame.buffer : null;
    });
  }

  takeBlob(): Promise<ArrayBuffer | null> {
    return this.enqueue(() => {
      const blob = this.wasm.takeBlob();
      return blob ? blob.buffer : null;
    });
  }

  async worldStartLoop(
    quanta: number,
    intervalMs = 16,
    serialTarget?: WorldSerialTarget | null,
  ): Promise<void> {
    this.stopWorldLoopSync();
    if (serialTarget !== undefined) {
      this.worldSerialTarget = serialTarget;
    }
    const q = Math.max(1, Math.min(1024, Math.trunc(Number(quanta) || 8)));
    const delay = Math.max(4, Math.min(1000, Math.trunc(Number(intervalMs) || 16)));
    this.worldRunning = true;
    const epoch = this.worldLoopEpoch;
    const step = (): void => {
      this.worldTimer = null;
      if (!this.worldRunning || epoch !== this.worldLoopEpoch) return;
      void this.enqueue(() => {
        if (!this.worldRunning || epoch !== this.worldLoopEpoch) return;
        const res = this.wasm.dispatch<Record<string, unknown>>("world_run_quanta", { quanta: q });
        const exitStr = typeof res["exit"] === "string"
          ? res["exit"]
          : (res["stopped"] === true ? "stopped" : "quantum_limit");
        const status = res["status"] !== undefined ? res["status"] : this.wasm.dispatch<unknown>("world_status", {});
        if (this.worldSerialTarget) {
          const target = this.worldSerialTarget;
          try {
            const drained = this.wasm.dispatch<Record<string, unknown>>("world_serial_drain", {
              machine: target.machine,
              chip: target.chip,
            });
            const hex = typeof drained["bytes_hex"] === "string"
              ? drained["bytes_hex"]
              : (typeof drained["hex"] === "string" ? drained["hex"] : "");
            if (hex.length > 0) {
              const raw = hexToBytes(hex);
              if (raw && raw.byteLength > 0) {
                const copy = new Uint8Array(new ArrayBuffer(raw.byteLength));
                copy.set(raw);
                this.events.onWorldSerial?.({ machine: target.machine, chip: target.chip, data: copy.buffer });
              }
            }
          } catch (serErr: unknown) {
            console.warn("world_serial_drain skipped", serErr);
          }
        }
        const stoppedNow =
          res["stopped"] === true
          || exitStr.toLowerCase() === "stopped"
          || exitStr.toLowerCase() === "halted";
        this.events.onWorldTick?.({ running: !stoppedNow, status, exit: exitStr });
        if (stoppedNow) {
          if (epoch === this.worldLoopEpoch) {
            this.worldRunning = false;
          }
          return;
        }
        if (this.worldRunning && epoch === this.worldLoopEpoch) {
          this.worldTimer = setTimeout(step, delay);
        }
      }).catch((err: unknown) => {
        if (epoch === this.worldLoopEpoch) {
          this.worldRunning = false;
          this.events.onWorldError?.(errorMessage(err));
        }
      });
    };
    this.worldTimer = setTimeout(step, 0);
  }

  async worldStopLoop(): Promise<void> {
    this.stopWorldLoopSync();
  }

  async worldSetSerialTarget(target: WorldSerialTarget | null): Promise<void> {
    this.worldSerialTarget = target;
  }

  terminate(): void {
    void this.sysStopLoop();
    void this.worldStopLoop();
  }
}

export async function probeBinaryRoundTrip(
  client: WasmClientLike,
  buf: ArrayBuffer,
): Promise<{ probe: ProbeBinaryData | null; buf: ArrayBuffer }> {
  if (client instanceof GondeliWorkerClient) {
    return client.probeBinaryZeroCopy(buf);
  }
  const probe = await client.probeBinary(buf);
  return { probe, buf };
}
