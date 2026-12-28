// SPDX-License-Identifier: MIT OR Apache-2.0
// Main-thread async RPC client for `./worker.js` with zero-copy ArrayBuffer transfer.
// Falls back transparently to direct in-process `GondeliWasm` when `Worker` is unavailable.
import { GondeliWasm, errorMessage, hexToBytes } from "./wasm.js";
import { WasmJitRunner, runTier0WithDelta, shouldInvalidateJitForEmuParams } from "./wasm_jit.js";
function toOwnedBuffer(bytes) {
    if (bytes instanceof ArrayBuffer)
        return bytes;
    const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength));
    copy.set(bytes);
    return copy.buffer;
}
export class GondeliWorkerClient {
    version;
    capabilities;
    isWorker = true;
    worker;
    events;
    pending = new Map();
    nextId = 1;
    constructor(worker, version, capabilities, events) {
        this.worker = worker;
        this.version = version;
        this.capabilities = capabilities;
        this.events = events;
        this.worker.addEventListener("message", (ev) => this.handleMessage(ev.data));
        this.worker.addEventListener("error", (ev) => {
            const msg = ev.message || "Web Worker runtime error";
            this.events.onSysError?.(msg);
            this.rejectAll(new Error(msg));
        });
    }
    static async create(wasmUrl = "./gndli_web.wasm", events = {}) {
        if (typeof Worker !== "function") {
            return DirectWasmClient.create(wasmUrl, events);
        }
        const resolvedWasmUrl = typeof window !== "undefined" && window.location
            ? new URL(wasmUrl, window.location.href).href
            : wasmUrl;
        let worker;
        try {
            worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
        }
        catch (err) {
            console.warn("ES-module Web Worker unavailable; falling back to main-thread Wasm", err);
            return DirectWasmClient.create(wasmUrl, events);
        }
        const initInfo = await new Promise((resolve, reject) => {
            const handleInitMsg = (ev) => {
                const msg = ev.data;
                if (msg?.kind !== "resp" || msg.id !== 0)
                    return;
                cleanup();
                if (msg.ok) {
                    resolve(msg.result);
                }
                else {
                    reject(new Error(msg.error || "Worker init failed"));
                }
            };
            const handleInitErr = (ev) => {
                cleanup();
                reject(new Error(ev.message || "Worker failed to load"));
            };
            const cleanup = () => {
                worker.removeEventListener("message", handleInitMsg);
                worker.removeEventListener("error", handleInitErr);
            };
            worker.addEventListener("message", handleInitMsg);
            worker.addEventListener("error", handleInitErr);
            worker.postMessage({ id: 0, cmd: "init", url: resolvedWasmUrl });
        }).catch((err) => {
            worker.terminate();
            throw err;
        });
        return new GondeliWorkerClient(worker, initInfo.version, initInfo.capabilities, events);
    }
    rejectAll(err) {
        for (const entry of this.pending.values()) {
            entry.reject(err);
        }
        this.pending.clear();
    }
    handleMessage(raw) {
        if (!raw || typeof raw !== "object")
            return;
        const msg = raw;
        const kind = msg["kind"];
        if (kind === "resp") {
            const id = Number(msg["id"]);
            const entry = this.pending.get(id);
            if (!entry)
                return;
            this.pending.delete(id);
            if (msg["ok"] === true) {
                entry.resolve(msg["result"]);
            }
            else {
                entry.reject(new Error(String(msg["error"] ?? "Worker request failed")));
            }
        }
        else if (kind === "sys_frame") {
            const frame = msg["frame"];
            if (frame instanceof ArrayBuffer) {
                this.events.onSysFrame?.({ frame, frameSeq: Number(msg["frameSeq"] ?? 0) });
            }
        }
        else if (kind === "sys_serial") {
            const data = msg["data"];
            if (data instanceof ArrayBuffer) {
                this.events.onSysSerial?.(new Uint8Array(data));
            }
        }
        else if (kind === "sys_tick") {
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
        }
        else if (kind === "sys_error") {
            this.events.onSysError?.(String(msg["error"] ?? "VM execution error"));
        }
        else if (kind === "world_tick") {
            this.events.onWorldTick?.({
                running: Boolean(msg["running"]),
                status: msg["status"] ?? null,
                exit: String(msg["exit"] ?? ""),
            });
        }
        else if (kind === "world_serial") {
            const data = msg["data"];
            if (data instanceof ArrayBuffer) {
                this.events.onWorldSerial?.({
                    machine: String(msg["machine"] ?? ""),
                    chip: Number(msg["chip"] ?? 0),
                    data,
                });
            }
        }
        else if (kind === "world_error") {
            this.events.onWorldError?.(String(msg["error"] ?? "World execution error"));
        }
    }
    send(payload, transfer = []) {
        const id = this.nextId;
        this.nextId += 1;
        return new Promise((resolve, reject) => {
            this.pending.set(id, { resolve: resolve, reject });
            this.worker.postMessage({ ...payload, id }, transfer);
        });
    }
    dispatch(op, params = {}) {
        return this.send({ cmd: "dispatch", op, params });
    }
    callBin(op, params, bytes) {
        const buf = toOwnedBuffer(bytes);
        return this.send({ cmd: "callBin", op, params, buf }, [buf]);
    }
    loadBinary(bytes) {
        const buf = toOwnedBuffer(bytes);
        return this.send({ cmd: "loadBinary", buf }, [buf]);
    }
    loadIsa(bytes) {
        const buf = toOwnedBuffer(bytes);
        return this.send({ cmd: "loadIsa", buf }, [buf]);
    }
    probeBinary(bytes) {
        const buf = toOwnedBuffer(bytes);
        return this.send({ cmd: "probeBinary", buf }, [buf]);
    }
    probeBinaryZeroCopy(buf) {
        return this.send({ cmd: "probeBinary", buf, returnBuf: true }, [buf]);
    }
    emuRunJit(params, useJit, hotThreshold = 4) {
        return this.send({ cmd: "emuRunJit", params, useJit, hotThreshold });
    }
    jitReset() {
        return this.send({ cmd: "jitReset" });
    }
    sysStartLoop(quanta, maxInsns) {
        return this.send({ cmd: "sysStartLoop", quanta, maxInsns });
    }
    sysStopLoop() {
        return this.send({ cmd: "sysStopLoop" });
    }
    sysFrame() {
        return this.send({ cmd: "sysFrame" });
    }
    takeBlob() {
        return this.send({ cmd: "takeBlob" });
    }
    worldStartLoop(quanta, intervalMs = 16, serialTarget) {
        return this.send({ cmd: "worldStartLoop", quanta, intervalMs, serialTarget });
    }
    worldStopLoop() {
        return this.send({ cmd: "worldStopLoop" });
    }
    worldSetSerialTarget(target) {
        return this.send({ cmd: "worldSetSerialTarget", serialTarget: target });
    }
    terminate() {
        this.worker.terminate();
        this.rejectAll(new Error("Worker terminated"));
    }
}
export class DirectWasmClient {
    version;
    capabilities;
    isWorker = false;
    wasm;
    jit;
    events;
    timer = null;
    opQueue = Promise.resolve();
    busy = false;
    running = false;
    lastFrameSeq = -1;
    totalInsns = 0;
    worldTimer = null;
    worldRunning = false;
    worldLoopEpoch = 0;
    worldSerialTarget = null;
    constructor(wasm, events = {}) {
        this.wasm = wasm;
        this.jit = new WasmJitRunner(wasm);
        this.events = events;
        this.version = wasm.version;
        this.capabilities = wasm.capabilities;
    }
    static async create(wasmUrl = "./gndli_web.wasm", events = {}) {
        const wasm = await GondeliWasm.load(wasmUrl);
        return new DirectWasmClient(wasm, events);
    }
    enqueue(fn) {
        const run = this.opQueue.then(async () => {
            this.busy = true;
            try {
                return await fn();
            }
            finally {
                this.busy = false;
            }
        });
        this.opQueue = run.then(() => undefined, () => undefined);
        return run;
    }
    async beforeOp(op, params) {
        if (op === "load_binary"
            || op === "load_isa"
            || op === "load_isa_slaspec"
            || op === "ttd_seek"
            || op === "sys_reset"
            || op === "sys_restore"
            || op === "sys_boot"
            || (op === "emu_run" && shouldInvalidateJitForEmuParams(params))) {
            this.jit.invalidate(false);
        }
        if (op === "sys_boot" || op === "sys_reset" || op === "sys_restore" || op === "sys_stop") {
            this.stopLoopSync();
            this.lastFrameSeq = -1;
            this.totalInsns = 0;
        }
        if (op === "world_stop"
            || op === "world_destroy"
            || op === "world_from_spec"
            || op === "world_reset"
            || op === "world_restore"
            || op === "reset") {
            this.stopWorldLoopSync();
        }
    }
    stopLoopSync() {
        this.running = false;
        if (this.timer !== null) {
            clearTimeout(this.timer);
            this.timer = null;
        }
    }
    stopWorldLoopSync() {
        this.worldRunning = false;
        this.worldLoopEpoch += 1;
        if (this.worldTimer !== null) {
            clearTimeout(this.worldTimer);
            this.worldTimer = null;
        }
    }
    dispatch(op, params = {}) {
        return this.enqueue(async () => {
            await this.beforeOp(op, params);
            return this.wasm.dispatch(op, params);
        });
    }
    callBin(op, params, bytes) {
        return this.enqueue(async () => {
            await this.beforeOp(op, params);
            return this.wasm.callBin(op, params, bytes);
        });
    }
    loadBinary(bytes) {
        return this.enqueue(() => {
            this.jit.invalidate(false);
            return this.wasm.loadBinary(bytes);
        });
    }
    loadIsa(bytes) {
        return this.enqueue(() => {
            this.jit.invalidate(false);
            return this.wasm.loadIsa(bytes);
        });
    }
    probeBinary(bytes) {
        return this.enqueue(() => this.wasm.probeBinary(bytes));
    }
    emuRunJit(params, useJit, hotThreshold = 4) {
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
    jitReset() {
        return this.enqueue(() => {
            this.jit.reset();
        });
    }
    async sysStartLoop(quanta, maxInsns) {
        this.stopLoopSync();
        this.running = true;
        const step = () => {
            this.timer = null;
            if (!this.running)
                return;
            if (this.busy) {
                this.timer = setTimeout(step, 4);
                return;
            }
            try {
                const res = this.wasm.dispatch("sys_run", { quanta, max_insns: maxInsns });
                this.totalInsns = typeof res.total_insns === "number"
                    ? res.total_insns
                    : this.totalInsns + Number(res.insns ?? 0);
                if (res.serial_tx_hex) {
                    const raw = hexToBytes(res.serial_tx_hex);
                    if (raw && raw.byteLength > 0)
                        this.events.onSysSerial?.(raw);
                }
                const seq = typeof res.frame_seq === "number" ? res.frame_seq : -1;
                const shouldFetch = res.frame_ready === true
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
            }
            catch (err) {
                this.running = false;
                this.events.onSysError?.(errorMessage(err));
            }
        };
        this.timer = setTimeout(step, 0);
    }
    async sysStopLoop() {
        this.stopLoopSync();
    }
    sysFrame() {
        return this.enqueue(() => {
            const frame = this.wasm.takeSysFrame();
            return frame ? frame.buffer : null;
        });
    }
    takeBlob() {
        return this.enqueue(() => {
            const blob = this.wasm.takeBlob();
            return blob ? blob.buffer : null;
        });
    }
    async worldStartLoop(quanta, intervalMs = 16, serialTarget) {
        this.stopWorldLoopSync();
        if (serialTarget !== undefined) {
            this.worldSerialTarget = serialTarget;
        }
        const q = Math.max(1, Math.min(1024, Math.trunc(Number(quanta) || 8)));
        const delay = Math.max(4, Math.min(1000, Math.trunc(Number(intervalMs) || 16)));
        this.worldRunning = true;
        const epoch = this.worldLoopEpoch;
        const step = () => {
            this.worldTimer = null;
            if (!this.worldRunning || epoch !== this.worldLoopEpoch)
                return;
            void this.enqueue(() => {
                if (!this.worldRunning || epoch !== this.worldLoopEpoch)
                    return;
                const res = this.wasm.dispatch("world_run_quanta", { quanta: q });
                const exitStr = typeof res["exit"] === "string"
                    ? res["exit"]
                    : (res["stopped"] === true ? "stopped" : "quantum_limit");
                const status = res["status"] !== undefined ? res["status"] : this.wasm.dispatch("world_status", {});
                if (this.worldSerialTarget) {
                    const target = this.worldSerialTarget;
                    try {
                        const drained = this.wasm.dispatch("world_serial_drain", {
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
                    }
                    catch (serErr) {
                        console.warn("world_serial_drain skipped", serErr);
                    }
                }
                const stoppedNow = res["stopped"] === true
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
            }).catch((err) => {
                if (epoch === this.worldLoopEpoch) {
                    this.worldRunning = false;
                    this.events.onWorldError?.(errorMessage(err));
                }
            });
        };
        this.worldTimer = setTimeout(step, 0);
    }
    async worldStopLoop() {
        this.stopWorldLoopSync();
    }
    async worldSetSerialTarget(target) {
        this.worldSerialTarget = target;
    }
    terminate() {
        void this.sysStopLoop();
        void this.worldStopLoop();
    }
}
export async function probeBinaryRoundTrip(client, buf) {
    if (client instanceof GondeliWorkerClient) {
        return client.probeBinaryZeroCopy(buf);
    }
    const probe = await client.probeBinary(buf);
    return { probe, buf };
}
