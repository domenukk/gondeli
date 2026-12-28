// SPDX-License-Identifier: MIT OR Apache-2.0
// Zero-glue WebAssembly linear-memory client for `gndli_web.wasm`.
// Usable directly in ES-module Web Workers and in Node.js tests without DOM globals.

import type {
  LoadBinaryData,
  LoadIsaData,
  ProbeBinaryData,
  RpcEnvelope,
  WasmCapabilities,
  WasmExports,
} from "./types.js";

export const encoder = new TextEncoder();
export const decoder = new TextDecoder("utf-8", { fatal: false });
const strictDecoder = new TextDecoder("utf-8", { fatal: true });
const ASCII_HEX_RE = /^[0-9a-fA-F]*$/;

export function errorMessage(err: unknown): string {
  if (err instanceof Error) {
    return err.message;
  }
  return String(err);
}

export function toHexBytes(str: string): string {
  return bytesToHex(encoder.encode(str));
}

export function bytesToHex(raw: Uint8Array): string {
  let out = "";
  for (let i = 0; i < raw.length; i += 1) {
    const byte = raw[i] ?? 0;
    out += byte.toString(16).padStart(2, "0");
  }
  return out;
}

export function hexToBytes(hex: string): Uint8Array | null {
  if (hex.length % 2 !== 0 || !ASCII_HEX_RE.test(hex)) {
    return null;
  }
  if (hex.length === 0) {
    return new Uint8Array(0);
  }
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i += 1) {
    bytes[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

export function fromHexBytes(hex: string): string | null {
  const bytes = hexToBytes(hex);
  if (bytes === null) return null;
  if (bytes.length === 0) return "";
  try {
    return strictDecoder.decode(bytes);
  } catch (err: unknown) {
    console.warn("fromHexBytes: invalid UTF-8 payload", err);
    return null;
  }
}

function toUint8Array(bytes: Uint8Array | ArrayBuffer): Uint8Array {
  return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
}

export class GondeliWasm {
  readonly instance: WebAssembly.Instance;
  readonly exports: WasmExports;
  readonly memory: WebAssembly.Memory;
  readonly capabilities: WasmCapabilities;
  version: string;

  constructor(instance: WebAssembly.Instance) {
    this.instance = instance;
    const ex = instance.exports as unknown as WasmExports;
    this.exports = ex;
    this.memory = ex.memory;
    this.version = "0.0.0";
    this.capabilities = {
      hasProbeBinary: typeof ex.gndli_web_probe_binary === "function",
      hasCallBin: typeof ex.gndli_web_call_bin === "function",
      hasTakeBlob: typeof ex.gndli_web_take_blob === "function",
      hasSysFrame: typeof ex.gndli_web_sys_frame === "function",
      hasJit:
        typeof ex.gndli_jit_sync_in === "function"
        && typeof ex.gndli_jit_info_ptr === "function"
        && typeof ex.gndli_jit_compile === "function"
        && typeof ex.gndli_jit_mem_load === "function"
        && typeof ex.gndli_jit_mem_store === "function"
        && typeof ex.gndli_jit_bailout === "function"
        && typeof ex.gndli_jit_sync_out === "function",
    };
  }

  static fromInstance(instance: WebAssembly.Instance): GondeliWasm {
    const client = new GondeliWasm(instance);
    if (client.exports.gndli_web_init() !== 1) {
      throw new Error("gndli_web_init failed");
    }
    const verPacked = client.exports.gndli_web_version();
    client.version = client.readPackedString(verPacked) || "unknown";
    return client;
  }

  static async load(url = "./gndli_web.wasm"): Promise<GondeliWasm> {
    const imports: WebAssembly.Imports = {};
    let result: WebAssembly.WebAssemblyInstantiatedSource;
    try {
      const response = fetch(url);
      if (typeof WebAssembly.instantiateStreaming === "function") {
        result = await WebAssembly.instantiateStreaming(response, imports);
      } else {
        const res = await response;
        if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
        result = await WebAssembly.instantiate(await res.arrayBuffer(), imports);
      }
    } catch (streamErr: unknown) {
      console.warn("instantiateStreaming unavailable or failed; falling back to ArrayBuffer", streamErr);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
      const buf = await res.arrayBuffer();
      result = await WebAssembly.instantiate(buf, imports);
    }
    return GondeliWasm.fromInstance(result.instance);
  }

  alloc(len: number): number {
    const ptr = this.exports.gndli_alloc(len) >>> 0;
    if (ptr === 0) {
      throw new Error(`Wasm allocation failed for ${len} bytes`);
    }
    return ptr;
  }

  dealloc(ptr: number, len: number): void {
    if (ptr !== 0 && len > 0) {
      this.exports.gndli_dealloc(ptr >>> 0, len >>> 0);
    }
  }

  writeBytes(bytes: Uint8Array): number {
    if (bytes.byteLength === 0) return 0;
    const ptr = this.alloc(bytes.byteLength);
    new Uint8Array(this.memory.buffer, ptr, bytes.byteLength).set(bytes);
    return ptr;
  }

  readPackedBytes(packed: bigint | number): Uint8Array<ArrayBuffer> | null {
    const val = typeof packed === "bigint" ? packed : BigInt(packed);
    if (val === 0n) return null;
    const ptr = Number(val & 0xffffffffn) >>> 0;
    const len = Number((val >> 32n) & 0xffffffffn) >>> 0;
    try {
      if (len === 0) return new Uint8Array(new ArrayBuffer(0));
      const copy = new Uint8Array(new ArrayBuffer(len));
      copy.set(new Uint8Array(this.memory.buffer, ptr, len));
      return copy;
    } finally {
      this.dealloc(ptr, len);
    }
  }

  readPackedString(packed: bigint | number): string {
    const val = typeof packed === "bigint" ? packed : BigInt(packed);
    if (val === 0n) return "";
    const ptr = Number(val & 0xffffffffn) >>> 0;
    const len = Number((val >> 32n) & 0xffffffffn) >>> 0;
    try {
      const slice = new Uint8Array(this.memory.buffer, ptr, len);
      return decoder.decode(slice);
    } finally {
      this.dealloc(ptr, len);
    }
  }

  parseEnvelope<T>(packed: bigint | number, label: string): T {
    const raw = this.readPackedString(packed);
    if (!raw) {
      throw new Error(`${label} returned empty response (0)`);
    }
    const parsed = JSON.parse(raw) as RpcEnvelope<T>;
    if (!parsed.ok) {
      throw new Error(parsed.error || `${label} failed`);
    }
    return parsed.data as T;
  }

  dispatch<T>(op: string, params: Record<string, unknown> = {}): T {
    const payload = encoder.encode(JSON.stringify({ op, params }));
    const ptr = this.writeBytes(payload);
    try {
      const packed = this.exports.gndli_web_dispatch(ptr, payload.byteLength);
      return this.parseEnvelope<T>(packed, op);
    } finally {
      this.dealloc(ptr, payload.byteLength);
    }
  }

  callBin<T>(op: string, params: Record<string, unknown>, bytes: Uint8Array | ArrayBuffer): T {
    const fn = this.exports.gndli_web_call_bin;
    const u8 = toUint8Array(bytes);
    if (typeof fn !== "function") {
      throw new Error(`${op} requires gndli_web_call_bin (rebuild gndli_web.wasm)`);
    }
    const req = encoder.encode(JSON.stringify({ op, params }));
    const reqPtr = this.writeBytes(req);
    let binPtr = 0;
    try {
      binPtr = u8.byteLength > 0 ? this.writeBytes(u8) : 0;
      const packed = fn(reqPtr, req.byteLength, binPtr, u8.byteLength);
      return this.parseEnvelope<T>(packed, op);
    } finally {
      this.dealloc(binPtr, u8.byteLength);
      this.dealloc(reqPtr, req.byteLength);
    }
  }

  loadBinary(bytes: Uint8Array | ArrayBuffer): LoadBinaryData {
    const u8 = toUint8Array(bytes);
    const ptr = this.writeBytes(u8);
    try {
      const packed = this.exports.gndli_web_load_binary(ptr, u8.byteLength);
      return this.parseEnvelope<LoadBinaryData>(packed, "load_binary");
    } finally {
      this.dealloc(ptr, u8.byteLength);
    }
  }

  loadIsa(bytes: Uint8Array | ArrayBuffer): LoadIsaData {
    const u8 = toUint8Array(bytes);
    const ptr = this.writeBytes(u8);
    try {
      const packed = this.exports.gndli_web_load_isa(ptr, u8.byteLength);
      return this.parseEnvelope<LoadIsaData>(packed, "load_isa");
    } finally {
      this.dealloc(ptr, u8.byteLength);
    }
  }

  probeBinary(bytes: Uint8Array | ArrayBuffer): ProbeBinaryData | null {
    const u8 = toUint8Array(bytes);
    const probeFn = this.exports.gndli_web_probe_binary;
    if (typeof probeFn === "function") {
      const ptr = this.writeBytes(u8);
      try {
        return this.parseEnvelope<ProbeBinaryData>(probeFn(ptr, u8.byteLength), "probe_binary");
      } catch (err: unknown) {
        console.warn("gndli_web_probe_binary failed; falling back to manual ISA selection", err);
        return null;
      } finally {
        this.dealloc(ptr, u8.byteLength);
      }
    }
    if (this.capabilities.hasCallBin) {
      try {
        return this.callBin<ProbeBinaryData>("probe_binary", {}, u8);
      } catch (err: unknown) {
        console.warn("probe_binary failed; falling back to manual ISA selection", err);
        return null;
      }
    }
    return null;
  }

  takeBlob(): Uint8Array<ArrayBuffer> | null {
    const fn = this.exports.gndli_web_take_blob;
    if (typeof fn !== "function") return null;
    return this.readPackedBytes(fn());
  }

  takeSysFrame(): Uint8Array<ArrayBuffer> | null {
    const fn = this.exports.gndli_web_sys_frame;
    if (typeof fn !== "function") return null;
    return this.readPackedBytes(fn());
  }
}
