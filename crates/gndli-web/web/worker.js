// SPDX-License-Identifier: MIT OR Apache-2.0
// ES-module Web Worker hosting `GondeliWasm`, `WasmJitRunner`, and the full-system run loop.
// Transfers large ArrayBuffers (binaries, .gisa, kernels, initrds, GDFB frames) zero-copy.
import { GondeliWasm, errorMessage, hexToBytes } from "./wasm.js";
import { WasmJitRunner, clampMaxInsns, runTier0WithDelta, shouldInvalidateJitForEmuParams, } from "./wasm_jit.js";
const scope = globalThis;
let wasm = null;
let jit = null;
let requestQueue = Promise.resolve();
let requestBusy = false;
// Full-system VM loop state.
let sysRunning = false;
let sysWaitingForIrq = false;
let sysQuanta = 64;
let sysMaxInsns = 250_000;
let sysTimer = null;
let sysLastFrameSeq = -1;
let sysWindowStart = 0;
let sysWindowInsns = 0;
let sysLastTickAt = 0;
let sysMips = 0;
let sysTotalInsns = 0;
// World runtime background ticker state (60 FPS default).
let worldRunning = false;
let worldQuanta = 8;
let worldIntervalMs = 16;
let worldTimer = null;
let worldSerialTarget = null;
function requireWasm() {
    if (!wasm) {
        throw new Error("Wasm module is not initialized");
    }
    return wasm;
}
function clearSysTimer() {
    if (sysTimer !== null) {
        clearTimeout(sysTimer);
        sysTimer = null;
    }
}
function scheduleSysTick(delayMs) {
    clearSysTimer();
    if (!sysRunning)
        return;
    sysTimer = setTimeout(() => {
        sysTimer = null;
        runSysSlice();
    }, delayMs);
}
function wakeSysLoop() {
    if (sysRunning && sysWaitingForIrq) {
        sysWaitingForIrq = false;
        scheduleSysTick(0);
    }
}
function stopSysLoop(exitLabel = "paused") {
    const wasRunning = sysRunning;
    sysRunning = false;
    sysWaitingForIrq = false;
    clearSysTimer();
    if (wasRunning) {
        scope.postMessage({
            kind: "sys_tick",
            running: false,
            halted: exitLabel === "halted",
            waitingForIrq: false,
            totalInsns: sysTotalInsns,
            mips: 0,
            width: 0,
            height: 0,
            frameSeq: Math.max(0, sysLastFrameSeq),
            exit: exitLabel,
        });
    }
}
function clearWorldTimer() {
    if (worldTimer !== null) {
        clearTimeout(worldTimer);
        worldTimer = null;
    }
}
function scheduleWorldTick(delayMs) {
    clearWorldTimer();
    if (!worldRunning)
        return;
    worldTimer = setTimeout(() => {
        worldTimer = null;
        runWorldSlice();
    }, delayMs);
}
function stopWorldLoop(exitLabel = "stopped", status = null) {
    const wasRunning = worldRunning;
    worldRunning = false;
    clearWorldTimer();
    if (wasRunning) {
        scope.postMessage({
            kind: "world_tick",
            running: false,
            status,
            exit: exitLabel,
        });
    }
}
function emitWorldSerialDelta(client, target) {
    try {
        const drained = client.dispatch("world_serial_drain", {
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
                scope.postMessage({ kind: "world_serial", machine: target.machine, chip: target.chip, data: copy.buffer }, [copy.buffer]);
            }
            return;
        }
        const text = typeof drained["text"] === "string" ? drained["text"] : "";
        if (text.length > 0) {
            const encoded = new TextEncoder().encode(text);
            const copy = new Uint8Array(new ArrayBuffer(encoded.byteLength));
            copy.set(encoded);
            scope.postMessage({ kind: "world_serial", machine: target.machine, chip: target.chip, data: copy.buffer }, [copy.buffer]);
        }
    }
    catch (err) {
        console.warn("world_serial_drain skipped", err);
    }
}
function runWorldSlice() {
    if (!worldRunning || !wasm)
        return;
    if (requestBusy) {
        scheduleWorldTick(4);
        return;
    }
    try {
        const started = performance.now();
        const res = wasm.dispatch("world_run_quanta", {
            quanta: worldQuanta,
        });
        const exitStr = typeof res["exit"] === "string"
            ? res["exit"]
            : (res["stopped"] === true ? "stopped" : "quantum_limit");
        const status = res["status"] !== undefined ? res["status"] : wasm.dispatch("world_status", {});
        if (worldSerialTarget) {
            emitWorldSerialDelta(wasm, worldSerialTarget);
        }
        const stoppedNow = res["stopped"] === true
            || exitStr.toLowerCase() === "stopped"
            || exitStr.toLowerCase() === "halted";
        if (stoppedNow) {
            stopWorldLoop(exitStr, status);
            return;
        }
        scope.postMessage({
            kind: "world_tick",
            running: true,
            status,
            exit: exitStr,
        });
        const elapsed = performance.now() - started;
        scheduleWorldTick(Math.max(1, Math.round(worldIntervalMs - elapsed)));
    }
    catch (err) {
        worldRunning = false;
        clearWorldTimer();
        scope.postMessage({ kind: "world_error", error: errorMessage(err) });
    }
}
function runSysSlice() {
    if (!sysRunning || !wasm)
        return;
    if (requestBusy) {
        scheduleSysTick(1);
        return;
    }
    try {
        const res = wasm.dispatch("sys_run", {
            quanta: sysQuanta,
            max_insns: sysMaxInsns,
        });
        const sliceInsns = Math.max(0, Number(res.insns ?? 0));
        sysWindowInsns += sliceInsns;
        sysTotalInsns = typeof res.total_insns === "number" ? res.total_insns : sysTotalInsns + sliceInsns;
        if (typeof res.serial_tx_hex === "string" && res.serial_tx_hex.length > 0) {
            const raw = hexToBytes(res.serial_tx_hex);
            if (raw && raw.byteLength > 0) {
                const copy = new Uint8Array(new ArrayBuffer(raw.byteLength));
                copy.set(raw);
                scope.postMessage({ kind: "sys_serial", data: copy.buffer }, [copy.buffer]);
            }
        }
        else if (typeof res.serial_tx === "string" && res.serial_tx.length > 0) {
            const encoded = new TextEncoder().encode(res.serial_tx);
            const copy = new Uint8Array(new ArrayBuffer(encoded.byteLength));
            copy.set(encoded);
            scope.postMessage({ kind: "sys_serial", data: copy.buffer }, [copy.buffer]);
        }
        const frameSeq = typeof res.frame_seq === "number" ? res.frame_seq : -1;
        const shouldFetchFrame = res.frame_ready === true
            || (res.frame_ready !== false && frameSeq >= 0 && frameSeq !== sysLastFrameSeq);
        if (shouldFetchFrame) {
            const frame = wasm.takeSysFrame();
            if (frame && frame.byteLength > 0) {
                sysLastFrameSeq = frameSeq >= 0 ? frameSeq : sysLastFrameSeq + 1;
                scope.postMessage({ kind: "sys_frame", frame: frame.buffer, frameSeq: sysLastFrameSeq }, [frame.buffer]);
            }
        }
        const now = performance.now();
        const winMs = now - sysWindowStart;
        if (winMs >= 400) {
            sysMips = sysWindowInsns / (winMs * 1000);
            sysWindowInsns = 0;
            sysWindowStart = now;
        }
        const halted = Boolean(res.halted);
        const waiting = Boolean(res.waiting_for_irq);
        sysWaitingForIrq = waiting && !halted;
        if (halted) {
            sysRunning = false;
            clearSysTimer();
            scope.postMessage({
                kind: "sys_tick",
                running: false,
                halted: true,
                waitingForIrq: false,
                totalInsns: sysTotalInsns,
                mips: sysMips,
                width: Number(res.width ?? 0),
                height: Number(res.height ?? 0),
                frameSeq: Math.max(0, sysLastFrameSeq),
                exit: res.exit ?? "halted",
            });
            return;
        }
        if (now - sysLastTickAt >= 120) {
            sysLastTickAt = now;
            scope.postMessage({
                kind: "sys_tick",
                running: true,
                halted: false,
                waitingForIrq: waiting,
                totalInsns: sysTotalInsns,
                mips: sysMips,
                width: Number(res.width ?? 0),
                height: Number(res.height ?? 0),
                frameSeq: Math.max(0, sysLastFrameSeq),
                exit: res.exit ?? "running",
            });
        }
        // Sleep briefly on WFI/idle so we do not burn 100% CPU; wake immediately on input/serial.
        scheduleSysTick(waiting ? 4 : 0);
    }
    catch (err) {
        sysRunning = false;
        clearSysTimer();
        scope.postMessage({ kind: "sys_error", error: errorMessage(err) });
    }
}
function beforeOpEffects(op, params) {
    if (op === "load_binary"
        || op === "load_isa"
        || op === "load_isa_slaspec"
        || op === "ttd_seek"
        || op === "sys_reset"
        || op === "sys_restore"
        || op === "sys_boot"
        || (op === "emu_run" && shouldInvalidateJitForEmuParams(params))) {
        jit?.invalidate(false);
    }
    if (op === "sys_boot" || op === "sys_reset" || op === "sys_restore") {
        stopSysLoop("reset");
        sysLastFrameSeq = -1;
        sysTotalInsns = 0;
        sysWindowInsns = 0;
        sysMips = 0;
    }
    else if (op === "sys_stop") {
        stopSysLoop("stopped");
    }
    if (op === "world_stop"
        || op === "world_destroy"
        || op === "world_from_spec"
        || op === "world_reset"
        || op === "world_restore"
        || op === "reset") {
        stopWorldLoop(op === "world_destroy" ? "destroyed" : "stopped");
    }
}
function afterOpEffects(op) {
    if (op === "sys_serial_write" || op === "sys_input_key" || op === "sys_input_pointer") {
        wakeSysLoop();
    }
}
async function handleRequest(req) {
    const transfer = [];
    try {
        let result;
        switch (req.cmd) {
            case "init": {
                const loaded = await GondeliWasm.load(req.url ?? "./gndli_web.wasm");
                wasm = loaded;
                jit = new WasmJitRunner(loaded);
                result = { version: loaded.version, capabilities: loaded.capabilities };
                break;
            }
            case "dispatch": {
                const client = requireWasm();
                const op = req.op ?? "";
                const params = req.params ?? {};
                beforeOpEffects(op, params);
                result = client.dispatch(op, params);
                afterOpEffects(op);
                break;
            }
            case "callBin": {
                const client = requireWasm();
                const op = req.op ?? "";
                const params = req.params ?? {};
                const buf = req.buf ?? new ArrayBuffer(0);
                beforeOpEffects(op, params);
                result = client.callBin(op, params, buf);
                afterOpEffects(op);
                break;
            }
            case "loadBinary": {
                const client = requireWasm();
                const buf = req.buf ?? new ArrayBuffer(0);
                jit?.invalidate(false);
                result = client.loadBinary(buf);
                break;
            }
            case "loadIsa": {
                const client = requireWasm();
                const buf = req.buf ?? new ArrayBuffer(0);
                jit?.invalidate(false);
                result = client.loadIsa(buf);
                break;
            }
            case "probeBinary": {
                const client = requireWasm();
                const buf = req.buf ?? new ArrayBuffer(0);
                const probe = client.probeBinary(buf);
                if (req.returnBuf) {
                    transfer.push(buf);
                    result = { probe, buf };
                }
                else {
                    result = probe;
                }
                break;
            }
            case "emuRunJit": {
                const client = requireWasm();
                const params = req.params ?? {};
                if (shouldInvalidateJitForEmuParams(params)) {
                    jit?.invalidate(false);
                }
                if (req.useJit && jit) {
                    result = await jit.runUser(params, req.hotThreshold);
                }
                else {
                    result = runTier0WithDelta(client, params, jit ? jit.compiledCount() : 0);
                }
                break;
            }
            case "jitReset": {
                jit?.reset();
                result = null;
                break;
            }
            case "sysStartLoop": {
                requireWasm();
                sysQuanta = Math.max(1, Math.min(1024, Math.trunc(Number(req.quanta ?? 64) || 64)));
                sysMaxInsns = Math.max(1000, clampMaxInsns(req.maxInsns, 250_000));
                sysWindowStart = performance.now();
                sysWindowInsns = 0;
                sysLastTickAt = 0;
                sysRunning = true;
                sysWaitingForIrq = false;
                scheduleSysTick(0);
                result = null;
                break;
            }
            case "sysStopLoop": {
                stopSysLoop("paused");
                result = null;
                break;
            }
            case "sysFrame": {
                const client = requireWasm();
                const frame = client.takeSysFrame();
                if (frame && frame.byteLength > 0) {
                    transfer.push(frame.buffer);
                    result = frame.buffer;
                }
                else {
                    result = null;
                }
                break;
            }
            case "takeBlob": {
                const client = requireWasm();
                const blob = client.takeBlob();
                if (blob && blob.byteLength > 0) {
                    transfer.push(blob.buffer);
                    result = blob.buffer;
                }
                else {
                    result = null;
                }
                break;
            }
            case "worldStartLoop": {
                requireWasm();
                worldQuanta = Math.max(1, Math.min(1024, Math.trunc(Number(req.quanta ?? 8) || 8)));
                worldIntervalMs = Math.max(4, Math.min(1000, Math.trunc(Number(req.intervalMs ?? 16) || 16)));
                if (req.serialTarget !== undefined) {
                    worldSerialTarget = req.serialTarget;
                }
                worldRunning = true;
                scheduleWorldTick(0);
                result = null;
                break;
            }
            case "worldStopLoop": {
                stopWorldLoop("stopped");
                result = null;
                break;
            }
            case "worldSetSerialTarget": {
                worldSerialTarget = req.serialTarget ?? null;
                result = null;
                break;
            }
            default:
                throw new Error(`Unknown worker command: ${req.cmd}`);
        }
        scope.postMessage({ kind: "resp", id: req.id, ok: true, result }, transfer);
    }
    catch (err) {
        scope.postMessage({ kind: "resp", id: req.id, ok: false, error: errorMessage(err) });
    }
}
scope.addEventListener("message", (ev) => {
    const req = ev.data;
    if (!req || typeof req.id !== "number")
        return;
    requestQueue = requestQueue.then(async () => {
        requestBusy = true;
        try {
            await handleRequest(req);
        }
        finally {
            requestBusy = false;
        }
    });
});
