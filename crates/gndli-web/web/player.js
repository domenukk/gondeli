// SPDX-License-Identifier: MIT OR Apache-2.0
// Strict TypeScript 60 FPS `GDFB` / `GDAU` / `GDIN` / `GDKB` / `GDPT` / `GDTX` display player.
// Supports both live `/workbench/ws` streaming and local Browser VM frame presentation.
import { GDKB_MAGIC, GDPT_MAGIC, GDTX_MAGIC, KEY_VAL_PRESS, KEY_VAL_RELEASE, KEY_VAL_REPEAT, POINTER_KIND_ABS, POINTER_KIND_BTN, POINTER_KIND_WHEEL, TABLET_ABS_MAX, decodeGdkb, decodeGdpt, decodeGdtx, encodeGdkb, encodeGdpt, encodeGdtx, evdevCodeForKey, } from "./keymap.js";
import { errorMessage } from "./wasm.js";
export { GDKB_MAGIC, GDPT_MAGIC, GDTX_MAGIC, KEY_VAL_PRESS, KEY_VAL_RELEASE, KEY_VAL_REPEAT, POINTER_KIND_ABS, POINTER_KIND_BTN, POINTER_KIND_WHEEL, TABLET_ABS_MAX, decodeGdkb, decodeGdpt, decodeGdtx, encodeGdkb, encodeGdpt, encodeGdtx, evdevCodeForKey, };
export const GDFB_MAGIC = 0x42464447; // "GDFB" little-endian
export const GDAU_MAGIC = 0x55414447; // "GDAU" little-endian
export const GDIN_MAGIC = 0x4e494447; // "GDIN" little-endian
export const HEADER_BYTES = 12;
export const MAX_GDFB_DIM = 4096;
export const MAX_GDFB_RGBA_BYTES = 16 * 1024 * 1024;
export const MAX_GDAU_CHANNELS = 8;
export const MAX_GDAU_SAMPLE_RATE = 192_000;
export const MAX_GDAU_SAMPLES = 262_144;
export const DEFAULT_AUDIO_RATE = 48_000;
export const BUTTON_UP = 1 << 0;
export const BUTTON_DOWN = 1 << 1;
export const BUTTON_LEFT = 1 << 2;
export const BUTTON_RIGHT = 1 << 3;
export const BUTTON_A = 1 << 4;
export const BUTTON_B = 1 << 5;
export const BUTTON_SELECT = 1 << 6;
export const BUTTON_START = 1 << 7;
export const BUTTON_X = 1 << 8;
export const BUTTON_Y = 1 << 9;
export const BUTTON_L = 1 << 10;
export const BUTTON_R = 1 << 11;
function toBytes(input) {
    if (input instanceof Uint8Array)
        return input;
    if (ArrayBuffer.isView(input)) {
        return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    }
    return new Uint8Array(input);
}
export function decodeGdfb(input) {
    const bytes = toBytes(input);
    if (bytes.byteLength < HEADER_BYTES)
        return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint32(0, true) !== GDFB_MAGIC)
        return null;
    const width = view.getUint32(4, true);
    const height = view.getUint32(8, true);
    if (width === 0 || height === 0 || width > MAX_GDFB_DIM || height > MAX_GDFB_DIM) {
        return null;
    }
    const rgbaLen = width * height * 4;
    if (rgbaLen > MAX_GDFB_RGBA_BYTES)
        return null;
    if (bytes.byteLength - HEADER_BYTES !== rgbaLen)
        return null;
    const rgba = bytes.subarray(HEADER_BYTES, HEADER_BYTES + rgbaLen);
    return { kind: "gdfb", width, height, rgba };
}
export function decodeGdau(input) {
    const bytes = toBytes(input);
    if (bytes.byteLength < HEADER_BYTES)
        return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint32(0, true) !== GDAU_MAGIC)
        return null;
    const sampleRate = view.getUint32(4, true);
    const channels = view.getUint16(8, true);
    const reserved = view.getUint16(10, true);
    if (reserved !== 0)
        return null;
    if (channels === 0 || channels > MAX_GDAU_CHANNELS)
        return null;
    if (sampleRate === 0 || sampleRate > MAX_GDAU_SAMPLE_RATE)
        return null;
    const payloadBytes = bytes.byteLength - HEADER_BYTES;
    if ((payloadBytes & 1) !== 0)
        return null;
    const samples = payloadBytes >>> 1;
    if (samples > MAX_GDAU_SAMPLES || samples % channels !== 0)
        return null;
    const pcm = new Int16Array(samples);
    for (let i = 0; i < samples; i += 1) {
        pcm[i] = view.getInt16(HEADER_BYTES + i * 2, true);
    }
    return { kind: "gdau", sampleRate, channels, pcm };
}
export function decodeWorkbenchFrame(input) {
    const bytes = toBytes(input);
    if (bytes.byteLength < HEADER_BYTES)
        return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = view.getUint32(0, true);
    if (magic === GDFB_MAGIC)
        return decodeGdfb(bytes);
    if (magic === GDAU_MAGIC)
        return decodeGdau(bytes);
    if (magic === GDTX_MAGIC)
        return decodeGdtx(bytes);
    return null;
}
export function encodeGdin(buttons) {
    const out = new Uint8Array(new ArrayBuffer(HEADER_BYTES));
    const view = new DataView(out.buffer);
    view.setUint32(0, GDIN_MAGIC, true);
    view.setUint32(4, buttons >>> 0, true);
    view.setUint32(8, 0, true);
    return out;
}
export function isLoopbackWsUrl(raw) {
    const trimmed = raw.trim();
    if (!trimmed.startsWith("ws://") && !trimmed.startsWith("wss://"))
        return false;
    try {
        const parsed = new URL(trimmed);
        const host = parsed.hostname.toLowerCase();
        return host === "127.0.0.1" || host === "localhost" || host === "[::1]" || host === "::1";
    }
    catch (err) {
        console.warn("Invalid WebSocket URL", err);
        return false;
    }
}
export function defaultWorkbenchWsUrl() {
    if (typeof window === "undefined" || !window.location) {
        return "ws://127.0.0.1:8080/workbench/ws";
    }
    const host = window.location.host;
    const hostname = window.location.hostname.toLowerCase();
    const isLoopback = hostname === "127.0.0.1" || hostname === "localhost" || hostname === "[::1]" || hostname === "::1";
    if (!host || !isLoopback) {
        return "ws://127.0.0.1:8080/workbench/ws";
    }
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${scheme}//${host}/workbench/ws`;
}
// Bounded stereo Float32 ring buffer with overrun drop-oldest and underrun silence.
export class AudioRingBuffer {
    capacity;
    left;
    right;
    readIdx = 0;
    writeIdx = 0;
    count = 0;
    dropped = 0;
    underruns = 0;
    constructor(capacityFrames = DEFAULT_AUDIO_RATE / 2) {
        const cap = Math.max(256, Math.floor(capacityFrames));
        this.capacity = cap;
        this.left = new Float32Array(cap);
        this.right = new Float32Array(cap);
    }
    available() {
        return this.count;
    }
    stats() {
        return { available: this.count, dropped: this.dropped, underruns: this.underruns };
    }
    clear() {
        this.readIdx = 0;
        this.writeIdx = 0;
        this.count = 0;
    }
    pushInterleavedI16(pcm, channels) {
        if (channels <= 0 || pcm.length === 0)
            return;
        const frames = Math.floor(pcm.length / channels);
        const scale = 1 / 32768;
        for (let f = 0; f < frames; f += 1) {
            const base = f * channels;
            const s0 = (pcm[base] ?? 0) * scale;
            let l = s0;
            let r = s0;
            if (channels === 2) {
                r = (pcm[base + 1] ?? 0) * scale;
            }
            else if (channels > 2) {
                let sumL = 0;
                let sumR = 0;
                let cntL = 0;
                let cntR = 0;
                for (let c = 0; c < channels; c += 1) {
                    const val = (pcm[base + c] ?? 0) * scale;
                    if ((c & 1) === 0) {
                        sumL += val;
                        cntL += 1;
                    }
                    else {
                        sumR += val;
                        cntR += 1;
                    }
                }
                l = cntL > 0 ? sumL / cntL : s0;
                r = cntR > 0 ? sumR / cntR : s0;
            }
            if (this.count >= this.capacity) {
                this.readIdx = (this.readIdx + 1) % this.capacity;
                this.count -= 1;
                this.dropped += 1;
            }
            this.left[this.writeIdx] = l;
            this.right[this.writeIdx] = r;
            this.writeIdx = (this.writeIdx + 1) % this.capacity;
            this.count += 1;
        }
    }
    popStereo(outLeft, outRight) {
        const want = Math.min(outLeft.length, outRight.length);
        const take = Math.min(want, this.count);
        for (let i = 0; i < take; i += 1) {
            outLeft[i] = this.left[this.readIdx] ?? 0;
            outRight[i] = this.right[this.readIdx] ?? 0;
            this.readIdx = (this.readIdx + 1) % this.capacity;
        }
        this.count -= take;
        if (take < want) {
            outLeft.fill(0, take, want);
            outRight.fill(0, take, want);
            this.underruns += want - take;
        }
        return take;
    }
}
const KEY_BUTTON_MAP = new Map([
    ["ArrowUp", BUTTON_UP],
    ["KeyW", BUTTON_UP],
    ["ArrowDown", BUTTON_DOWN],
    ["KeyS", BUTTON_DOWN],
    ["ArrowLeft", BUTTON_LEFT],
    ["KeyA", BUTTON_LEFT],
    ["ArrowRight", BUTTON_RIGHT],
    ["KeyD", BUTTON_RIGHT],
    ["KeyZ", BUTTON_A],
    ["KeyJ", BUTTON_A],
    ["KeyX", BUTTON_B],
    ["KeyK", BUTTON_B],
    ["ShiftRight", BUTTON_SELECT],
    ["Backspace", BUTTON_SELECT],
    ["Enter", BUTTON_START],
    ["Space", BUTTON_START],
    ["KeyC", BUTTON_X],
    ["KeyU", BUTTON_X],
    ["KeyV", BUTTON_Y],
    ["KeyI", BUTTON_Y],
    ["KeyQ", BUTTON_L],
    ["KeyE", BUTTON_R],
]);
export function buttonBitForKeyCode(code) {
    return KEY_BUTTON_MAP.get(code) ?? 0;
}
export function pollGamepadMask() {
    if (typeof navigator === "undefined" || typeof navigator.getGamepads !== "function") {
        return 0;
    }
    let mask = 0;
    const pads = navigator.getGamepads();
    for (const pad of pads) {
        if (!pad || !pad.connected)
            continue;
        const pressed = (idx) => Boolean(pad.buttons[idx]?.pressed);
        if (pressed(12))
            mask |= BUTTON_UP;
        if (pressed(13))
            mask |= BUTTON_DOWN;
        if (pressed(14))
            mask |= BUTTON_LEFT;
        if (pressed(15))
            mask |= BUTTON_RIGHT;
        if (pressed(0))
            mask |= BUTTON_A;
        if (pressed(1))
            mask |= BUTTON_B;
        if (pressed(2))
            mask |= BUTTON_X;
        if (pressed(3))
            mask |= BUTTON_Y;
        if (pressed(4))
            mask |= BUTTON_L;
        if (pressed(5))
            mask |= BUTTON_R;
        if (pressed(8))
            mask |= BUTTON_SELECT;
        if (pressed(9))
            mask |= BUTTON_START;
        const axX = pad.axes[0] ?? 0;
        const axY = pad.axes[1] ?? 0;
        if (axX < -0.35)
            mask |= BUTTON_LEFT;
        if (axX > 0.35)
            mask |= BUTTON_RIGHT;
        if (axY < -0.35)
            mask |= BUTTON_UP;
        if (axY > 0.35)
            mask |= BUTTON_DOWN;
    }
    return mask >>> 0;
}
const AUDIO_CHUNK_FRAMES = 800; // ~16.6 ms at 48 kHz
const MAX_LOOKAHEAD_SEC = 0.08;
class WebAudioScheduler {
    ring = new AudioRingBuffer(DEFAULT_AUDIO_RATE / 2);
    ctx = null;
    gain = null;
    nextTime = 0;
    sampleRate = DEFAULT_AUDIO_RATE;
    muted = false;
    rate() {
        return this.sampleRate;
    }
    queued() {
        return this.ring.available();
    }
    isMuted() {
        return this.muted;
    }
    setMuted(muted) {
        this.muted = muted;
        if (this.gain && this.ctx) {
            this.gain.gain.setValueAtTime(muted ? 0 : 1, this.ctx.currentTime);
        }
    }
    unlock() {
        if (typeof window === "undefined")
            return;
        if (!this.ctx && typeof window.AudioContext === "function") {
            try {
                this.ctx = new window.AudioContext({ sampleRate: DEFAULT_AUDIO_RATE });
                this.gain = this.ctx.createGain();
                this.gain.gain.setValueAtTime(this.muted ? 0 : 1, this.ctx.currentTime);
                this.gain.connect(this.ctx.destination);
                this.nextTime = this.ctx.currentTime + 0.02;
            }
            catch (err) {
                console.warn("WebAudio unavailable", err);
                this.ctx = null;
            }
        }
        if (this.ctx && this.ctx.state === "suspended") {
            void this.ctx.resume().catch((err) => {
                console.warn("AudioContext resume deferred", err);
            });
        }
    }
    push(frame) {
        if (frame.sampleRate !== this.sampleRate) {
            this.sampleRate = frame.sampleRate;
            this.ring.clear();
        }
        this.ring.pushInterleavedI16(frame.pcm, frame.channels);
        this.pump();
    }
    pump() {
        if (!this.ctx || !this.gain || this.ctx.state !== "running")
            return;
        const clampedRate = Math.max(3000, Math.min(MAX_GDAU_SAMPLE_RATE, this.sampleRate));
        const now = this.ctx.currentTime;
        if (this.nextTime < now) {
            this.nextTime = now + 0.01;
        }
        while (this.ring.available() >= AUDIO_CHUNK_FRAMES
            && this.nextTime - now < MAX_LOOKAHEAD_SEC) {
            const buf = this.ctx.createBuffer(2, AUDIO_CHUNK_FRAMES, clampedRate);
            this.ring.popStereo(buf.getChannelData(0), buf.getChannelData(1));
            const src = this.ctx.createBufferSource();
            src.buffer = buf;
            src.connect(this.gain);
            src.start(this.nextTime);
            this.nextTime += AUDIO_CHUNK_FRAMES / clampedRate;
        }
    }
    clear() {
        this.ring.clear();
        if (this.ctx) {
            this.nextTime = this.ctx.currentTime + 0.01;
        }
    }
}
function isEditableTarget(target) {
    if (!(target instanceof HTMLElement))
        return false;
    const tag = target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable) {
        return true;
    }
    return target.closest(".terminal-view") !== null;
}
export class WorkbenchPlayer {
    canvas;
    ctx2d;
    audio = new WebAudioScheduler();
    cb;
    ws = null;
    localActive = false;
    inputMode = "kbd";
    serverSupportsGdkb = true;
    imageData = null;
    pendingFrame = null;
    rafId = null;
    width = 0;
    height = 0;
    totalFrames = 0;
    fpsFrames = 0;
    fpsWindowStart = 0;
    fps = 0;
    lastTelemetryAt = 0;
    keyMask = 0;
    lastSentMask = 0;
    heldEvdev = new Set();
    statusText = "idle";
    boundKeyDown;
    boundKeyUp;
    boundBlur;
    boundGamepadChange;
    constructor(canvas, cb) {
        this.canvas = canvas;
        this.canvas.tabIndex = 0;
        this.ctx2d = canvas.getContext("2d", { alpha: false });
        if (this.ctx2d) {
            this.ctx2d.imageSmoothingEnabled = false;
        }
        this.cb = cb;
        this.boundKeyDown = (ev) => this.handleKey(ev, true);
        this.boundKeyUp = (ev) => this.handleKey(ev, false);
        this.boundBlur = () => this.releaseInputs();
        this.boundGamepadChange = () => {
            if (this.isWsOpen() && this.inputMode === "pad") {
                this.syncGamepadInput();
            }
            this.emitTelemetry(true);
        };
        window.addEventListener("keydown", this.boundKeyDown);
        window.addEventListener("keyup", this.boundKeyUp);
        window.addEventListener("blur", this.boundBlur);
        window.addEventListener("gamepadconnected", this.boundGamepadChange);
        window.addEventListener("gamepaddisconnected", this.boundGamepadChange);
        this.canvas.addEventListener("pointerdown", (ev) => this.handlePointer(ev, "down"));
        this.canvas.addEventListener("pointerup", (ev) => this.handlePointer(ev, "up"));
        this.canvas.addEventListener("pointermove", (ev) => this.handlePointer(ev, "move"));
        this.canvas.addEventListener("wheel", (ev) => this.handleWheel(ev), { passive: false });
        this.canvas.addEventListener("contextmenu", (ev) => {
            if (this.isPointerRoutingActive())
                ev.preventDefault();
        });
    }
    isConnected() {
        return (this.ws !== null
            && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING));
    }
    setLocalActive(active) {
        this.localActive = active;
        if (active) {
            this.fpsFrames = 0;
            this.fpsWindowStart = performance.now();
            this.totalFrames = 0;
            this.statusText = "local";
            this.startLoop();
        }
        else if (!this.isConnected()) {
            this.releaseInputs();
            this.stopLoop();
            this.fps = 0;
            this.statusText = "idle";
        }
        this.emitTelemetry(true);
    }
    getInputMode() {
        return this.inputMode;
    }
    setInputMode(mode) {
        if (this.inputMode === mode)
            return;
        this.releaseInputs();
        this.inputMode = mode;
        this.emitTelemetry(true);
    }
    toggleInputMode() {
        this.setInputMode(this.inputMode === "kbd" ? "pad" : "kbd");
        return this.inputMode;
    }
    presentRawGdfb(buf) {
        const frame = decodeGdfb(buf);
        if (!frame)
            return false;
        this.pendingFrame = frame;
        if (this.rafId === null) {
            this.present(frame);
            this.pendingFrame = null;
            this.totalFrames += 1;
            this.fpsFrames += 1;
        }
        return true;
    }
    presentRawGdau(buf) {
        const frame = decodeGdau(buf);
        if (!frame)
            return false;
        this.audio.unlock();
        this.audio.push(frame);
        return true;
    }
    clearScreen() {
        this.pendingFrame = null;
        this.imageData = null;
        this.totalFrames = 0;
        this.fps = 0;
        this.width = 0;
        this.height = 0;
        if (this.ctx2d) {
            this.ctx2d.fillStyle = "#0e0c0a";
            this.ctx2d.fillRect(0, 0, this.canvas.width, this.canvas.height);
        }
    }
    sendSerialWs(bytes) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN)
            return false;
        const pkt = encodeGdtx(bytes);
        if (!pkt)
            return false;
        this.ws.send(pkt);
        return true;
    }
    isMuted() {
        return this.audio.isMuted();
    }
    toggleMute() {
        this.audio.unlock();
        const next = !this.audio.isMuted();
        this.audio.setMuted(next);
        this.emitTelemetry(true);
        return next;
    }
    connect(rawUrl) {
        const url = rawUrl.trim();
        if (!isLoopbackWsUrl(url)) {
            this.cb.notifyError("Display URL must use loopback ws:// or wss://");
            return;
        }
        this.disconnect();
        this.audio.unlock();
        try {
            const ws = new WebSocket(url);
            ws.binaryType = "arraybuffer";
            this.ws = ws;
            this.statusText = "connecting";
            this.emitTelemetry(true);
            ws.addEventListener("open", () => {
                if (this.ws !== ws)
                    return;
                this.serverSupportsGdkb = true;
                this.statusText = "live";
                this.fpsFrames = 0;
                this.totalFrames = 0;
                this.fpsWindowStart = performance.now();
                this.startLoop();
                this.emitTelemetry(true);
            });
            ws.addEventListener("message", (ev) => {
                if (this.ws !== ws)
                    return;
                if (typeof ev.data === "string") {
                    this.handleWelcomeText(ev.data);
                    return;
                }
                if (ev.data instanceof ArrayBuffer) {
                    const frame = decodeWorkbenchFrame(ev.data);
                    if (!frame)
                        return;
                    if (frame.kind === "gdfb") {
                        this.pendingFrame = frame;
                    }
                    else if (frame.kind === "gdau") {
                        this.audio.push(frame);
                    }
                    else if (frame.kind === "gdtx") {
                        this.cb.onSerialRx?.(frame.data);
                    }
                }
            });
            ws.addEventListener("error", () => {
                if (this.ws !== ws)
                    return;
                this.statusText = "error";
                this.cb.notifyError(`Display stream error (${url})`);
                this.emitTelemetry(true);
            });
            ws.addEventListener("close", () => {
                if (this.ws !== ws)
                    return;
                this.ws = null;
                this.releaseInputs();
                if (!this.localActive)
                    this.stopLoop();
                this.audio.clear();
                this.fps = 0;
                this.statusText = "disconnected";
                this.emitTelemetry(true);
            });
        }
        catch (err) {
            this.cb.notifyError(`Display connect failed: ${errorMessage(err)}`);
        }
    }
    disconnect() {
        if (this.ws) {
            if (this.ws.readyState === WebSocket.OPEN
                || this.ws.readyState === WebSocket.CONNECTING) {
                this.ws.close(1000, "player disconnect");
            }
            this.ws = null;
        }
        this.releaseInputs();
        if (!this.localActive)
            this.stopLoop();
        this.audio.clear();
        this.fps = 0;
        this.statusText = "disconnected";
        this.emitTelemetry(true);
    }
    handleWelcomeText(raw) {
        try {
            const parsed = JSON.parse(raw);
            if (parsed?.type === "welcome" && Array.isArray(parsed.formats)) {
                const hasGdkb = parsed.formats.includes("GDKB");
                this.serverSupportsGdkb = hasGdkb;
                if (!hasGdkb && this.inputMode === "kbd") {
                    this.inputMode = "pad";
                    this.emitTelemetry(true);
                }
            }
        }
        catch (err) {
            console.warn("Ignoring malformed workbench WS text frame", err);
        }
    }
    startLoop() {
        if (this.rafId !== null)
            return;
        const tick = (now) => {
            this.rafId = window.requestAnimationFrame(tick);
            if (this.pendingFrame) {
                const frame = this.pendingFrame;
                this.pendingFrame = null;
                this.present(frame);
                this.totalFrames += 1;
                this.fpsFrames += 1;
            }
            this.audio.pump();
            if (this.ws && this.ws.readyState === WebSocket.OPEN && this.inputMode === "pad") {
                this.syncGamepadInput();
            }
            const elapsed = now - this.fpsWindowStart;
            if (elapsed >= 500) {
                this.fps = (this.fpsFrames * 1000) / elapsed;
                this.fpsFrames = 0;
                this.fpsWindowStart = now;
            }
            if (now - this.lastTelemetryAt >= 200) {
                this.lastTelemetryAt = now;
                this.emitTelemetry(false);
            }
        };
        this.rafId = window.requestAnimationFrame(tick);
    }
    stopLoop() {
        if (this.rafId !== null) {
            window.cancelAnimationFrame(this.rafId);
            this.rafId = null;
        }
    }
    present(frame) {
        if (!this.ctx2d)
            return;
        if (!this.imageData
            || this.imageData.width !== frame.width
            || this.imageData.height !== frame.height) {
            this.canvas.width = frame.width;
            this.canvas.height = frame.height;
            this.width = frame.width;
            this.height = frame.height;
            this.imageData = this.ctx2d.createImageData(frame.width, frame.height);
            this.ctx2d.imageSmoothingEnabled = false;
        }
        this.imageData.data.set(frame.rgba);
        this.ctx2d.putImageData(this.imageData, 0, 0);
    }
    isVisible() {
        return this.canvas.closest(".hidden") === null || document.fullscreenElement !== null;
    }
    isCanvasFocused() {
        return document.activeElement === this.canvas;
    }
    isWsOpen() {
        return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
    }
    isPointerRoutingActive() {
        return this.isVisible() && (this.localActive || this.isWsOpen());
    }
    handleKey(ev, down) {
        const wsOpen = this.isWsOpen();
        if (!wsOpen && !this.localActive)
            return;
        if (this.inputMode === "kbd" && (this.localActive || this.serverSupportsGdkb)) {
            const code = evdevCodeForKey(ev.code);
            if (code === 0)
                return;
            if (down) {
                if (!this.isVisible() || !this.isCanvasFocused() || isEditableTarget(ev.target))
                    return;
                ev.preventDefault();
                this.audio.unlock();
                const val = ev.repeat ? KEY_VAL_REPEAT : KEY_VAL_PRESS;
                this.heldEvdev.add(code);
                this.dispatchEvdevKey(code, val);
            }
            else if (this.heldEvdev.has(code)) {
                if (this.isCanvasFocused())
                    ev.preventDefault();
                this.heldEvdev.delete(code);
                this.dispatchEvdevKey(code, KEY_VAL_RELEASE);
            }
            return;
        }
        if (!wsOpen)
            return;
        const bit = buttonBitForKeyCode(ev.code);
        if (bit === 0)
            return;
        if (ev.ctrlKey || ev.metaKey || ev.altKey) {
            if (!down && (this.keyMask & bit) !== 0) {
                this.keyMask = (this.keyMask & ~bit) >>> 0;
                this.syncGamepadInput();
            }
            return;
        }
        const editable = isEditableTarget(ev.target);
        const visible = this.isVisible();
        if (down) {
            if (editable || !visible)
                return;
            ev.preventDefault();
            this.audio.unlock();
            this.keyMask = (this.keyMask | bit) >>> 0;
            this.syncGamepadInput();
            return;
        }
        if (visible && !editable) {
            ev.preventDefault();
        }
        if ((this.keyMask & bit) !== 0) {
            this.keyMask = (this.keyMask & ~bit) >>> 0;
            this.syncGamepadInput();
        }
    }
    dispatchEvdevKey(code, value) {
        if (this.localActive) {
            this.cb.onLocalKey?.(code, value);
        }
        else if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(encodeGdkb(code, value));
        }
    }
    mapCanvasAbs(ev) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0)
            return { x: 0, y: 0 };
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        let drawW = rect.width;
        let drawH = rect.height;
        let offX = 0;
        let offY = 0;
        if (cw > 0 && ch > 0) {
            const scale = Math.min(rect.width / cw, rect.height / ch);
            drawW = cw * scale;
            drawH = ch * scale;
            offX = (rect.width - drawW) / 2;
            offY = (rect.height - drawH) / 2;
        }
        const nx = drawW > 0 ? Math.max(0, Math.min(1, (ev.clientX - rect.left - offX) / drawW)) : 0;
        const ny = drawH > 0 ? Math.max(0, Math.min(1, (ev.clientY - rect.top - offY) / drawH)) : 0;
        return {
            x: Math.round(nx * TABLET_ABS_MAX),
            y: Math.round(ny * TABLET_ABS_MAX),
        };
    }
    handlePointer(ev, kind) {
        if (!this.isPointerRoutingActive())
            return;
        if (kind === "down") {
            this.canvas.focus({ preventScroll: true });
            this.audio.unlock();
        }
        else if (kind === "move" && !this.isCanvasFocused()) {
            return;
        }
        const { x, y } = this.mapCanvasAbs(ev);
        if (kind === "move") {
            this.dispatchPointer({ kind: POINTER_KIND_ABS, button: 0, pressed: false, x, y });
        }
        else {
            const pressed = kind === "down";
            this.dispatchPointer({ kind: POINTER_KIND_ABS, button: 0, pressed: false, x, y });
            this.dispatchPointer({ kind: POINTER_KIND_BTN, button: ev.button & 0xff, pressed, x, y });
        }
    }
    handleWheel(ev) {
        if (!this.isPointerRoutingActive() || !this.isCanvasFocused())
            return;
        ev.preventDefault();
        const dy = ev.deltaY === 0 ? 0 : ev.deltaY < 0 ? 1 : -1;
        const dx = ev.deltaX === 0 ? 0 : ev.deltaX > 0 ? 1 : -1;
        this.dispatchPointer({ kind: POINTER_KIND_WHEEL, button: 0, pressed: false, x: dx, y: dy, wheel: dy });
    }
    dispatchPointer(ev) {
        if (this.localActive) {
            this.cb.onLocalPointer?.(ev);
        }
        else if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(encodeGdpt(ev.kind, ev.button, ev.pressed, ev.x, ev.y));
        }
    }
    releaseInputs() {
        for (const code of this.heldEvdev) {
            this.dispatchEvdevKey(code, KEY_VAL_RELEASE);
        }
        this.heldEvdev.clear();
        this.keyMask = 0;
        if (this.ws && this.ws.readyState === WebSocket.OPEN && this.lastSentMask !== 0) {
            this.lastSentMask = 0;
            this.ws.send(encodeGdin(0));
        }
    }
    syncGamepadInput() {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN)
            return;
        const active = this.isVisible() && !isEditableTarget(document.activeElement);
        const combined = active ? ((this.keyMask | pollGamepadMask()) >>> 0) : 0;
        if (!active) {
            this.keyMask = 0;
        }
        if (combined !== this.lastSentMask) {
            this.lastSentMask = combined;
            this.ws.send(encodeGdin(combined));
        }
    }
    emitTelemetry(force) {
        if (force) {
            this.lastTelemetryAt = performance.now();
        }
        this.cb.notify({
            connected: this.isWsOpen(),
            fps: this.fps,
            width: this.width,
            height: this.height,
            frames: this.totalFrames,
            sampleRate: this.audio.rate(),
            audioQueued: this.audio.queued(),
            buttons: this.lastSentMask,
            muted: this.audio.isMuted(),
            inputMode: this.inputMode,
            message: this.statusText,
        });
    }
}
