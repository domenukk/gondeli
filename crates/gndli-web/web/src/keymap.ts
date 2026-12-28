// SPDX-License-Identifier: MIT OR Apache-2.0
// Pure Linux evdev KEY_* table (`KeyboardEvent.code` -> evdev keycode) and
// strictly bounded LE binary codecs for `GDKB`, `GDPT`, and `GDTX` frames.

export const GDKB_MAGIC = 0x424b4447; // "GDKB" little-endian
export const GDPT_MAGIC = 0x54504447; // "GDPT" little-endian
export const GDTX_MAGIC = 0x58544447; // "GDTX" little-endian

export const GDKB_BYTES = 12;
export const GDPT_BYTES = 16;
export const GDTX_HEADER_BYTES = 12;
export const MAX_GDTX_BYTES = 64 * 1024;

export const POINTER_KIND_REL = 0;
export const POINTER_KIND_ABS = 1;
export const POINTER_KIND_BTN = 2;
export const POINTER_KIND_WHEEL = 3;

export const KEY_VAL_RELEASE = 0;
export const KEY_VAL_PRESS = 1;
export const KEY_VAL_REPEAT = 2;

export const TABLET_ABS_MAX = 32767;

export interface GdkbFrame {
  readonly kind: "gdkb";
  readonly code: number;
  readonly value: number;
}

export interface GdptFrame {
  readonly kind: "gdpt";
  readonly pointerKind: 0 | 1 | 2 | 3;
  readonly button: number;
  readonly pressed: boolean;
  readonly x: number;
  readonly y: number;
}

export interface GdtxFrame {
  readonly kind: "gdtx";
  readonly flags: number;
  readonly data: Uint8Array;
}

function asBytes(input: ArrayBufferView | ArrayBuffer): Uint8Array {
  if (input instanceof Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  return new Uint8Array(input);
}

export function encodeGdkb(code: number, value: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(new ArrayBuffer(GDKB_BYTES));
  const view = new DataView(out.buffer);
  view.setUint32(0, GDKB_MAGIC, true);
  view.setUint16(4, code & 0xffff, true);
  view.setUint8(6, value & 0xff);
  view.setUint8(7, 0);
  view.setUint32(8, 0, true);
  return out;
}

export function decodeGdkb(input: ArrayBufferView | ArrayBuffer): GdkbFrame | null {
  const bytes = asBytes(input);
  if (bytes.byteLength !== GDKB_BYTES) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== GDKB_MAGIC) return null;
  const code = view.getUint16(4, true);
  const value = view.getUint8(6);
  const pad = view.getUint8(7);
  const reserved = view.getUint32(8, true);
  if (pad !== 0 || reserved !== 0 || value > KEY_VAL_REPEAT) return null;
  return { kind: "gdkb", code, value };
}

export function encodeGdpt(
  pointerKind: 0 | 1 | 2 | 3,
  button: number,
  pressed: boolean,
  x: number,
  y: number,
): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(new ArrayBuffer(GDPT_BYTES));
  const view = new DataView(out.buffer);
  view.setUint32(0, GDPT_MAGIC, true);
  view.setUint8(4, pointerKind & 0xff);
  view.setUint8(5, button & 0xff);
  view.setUint8(6, pressed ? 1 : 0);
  view.setUint8(7, 0);
  view.setInt32(8, x | 0, true);
  view.setInt32(12, y | 0, true);
  return out;
}

export function decodeGdpt(input: ArrayBufferView | ArrayBuffer): GdptFrame | null {
  const bytes = asBytes(input);
  if (bytes.byteLength !== GDPT_BYTES) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== GDPT_MAGIC) return null;
  const pointerKind = view.getUint8(4);
  const button = view.getUint8(5);
  const pressedRaw = view.getUint8(6);
  const pad = view.getUint8(7);
  if (pointerKind > POINTER_KIND_WHEEL || pressedRaw > 1 || pad !== 0) return null;
  const x = view.getInt32(8, true);
  const y = view.getInt32(12, true);
  return {
    kind: "gdpt",
    pointerKind: pointerKind as 0 | 1 | 2 | 3,
    button,
    pressed: pressedRaw === 1,
    x,
    y,
  };
}

export function encodeGdtx(payload: Uint8Array, flags = 0): Uint8Array<ArrayBuffer> | null {
  if (payload.byteLength > MAX_GDTX_BYTES) return null;
  const out = new Uint8Array(new ArrayBuffer(GDTX_HEADER_BYTES + payload.byteLength));
  const view = new DataView(out.buffer);
  view.setUint32(0, GDTX_MAGIC, true);
  view.setUint32(4, payload.byteLength >>> 0, true);
  view.setUint32(8, flags >>> 0, true);
  out.set(payload, GDTX_HEADER_BYTES);
  return out;
}

export function decodeGdtx(input: ArrayBufferView | ArrayBuffer): GdtxFrame | null {
  const bytes = asBytes(input);
  if (bytes.byteLength < GDTX_HEADER_BYTES) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== GDTX_MAGIC) return null;
  const len = view.getUint32(4, true);
  const flags = view.getUint32(8, true);
  if (flags !== 0 || len > MAX_GDTX_BYTES) return null;
  if (bytes.byteLength - GDTX_HEADER_BYTES !== len) return null;
  return { kind: "gdtx", flags, data: bytes.subarray(GDTX_HEADER_BYTES, GDTX_HEADER_BYTES + len) };
}

// Standard Linux input-event-codes.h `KEY_*` table (matches USB HID / virtio-input).
const EVDEV_KEY_MAP: ReadonlyMap<string, number> = new Map<string, number>([
  ["Escape", 1],
  ["Digit1", 2],
  ["Digit2", 3],
  ["Digit3", 4],
  ["Digit4", 5],
  ["Digit5", 6],
  ["Digit6", 7],
  ["Digit7", 8],
  ["Digit8", 9],
  ["Digit9", 10],
  ["Digit0", 11],
  ["Minus", 12],
  ["Equal", 13],
  ["Backspace", 14],
  ["Tab", 15],
  ["KeyQ", 16],
  ["KeyW", 17],
  ["KeyE", 18],
  ["KeyR", 19],
  ["KeyT", 20],
  ["KeyY", 21],
  ["KeyU", 22],
  ["KeyI", 23],
  ["KeyO", 24],
  ["KeyP", 25],
  ["BracketLeft", 26],
  ["BracketRight", 27],
  ["Enter", 28],
  ["ControlLeft", 29],
  ["KeyA", 30],
  ["KeyS", 31],
  ["KeyD", 32],
  ["KeyF", 33],
  ["KeyG", 34],
  ["KeyH", 35],
  ["KeyJ", 36],
  ["KeyK", 37],
  ["KeyL", 38],
  ["Semicolon", 39],
  ["Quote", 40],
  ["Backquote", 41],
  ["ShiftLeft", 42],
  ["Backslash", 43],
  ["KeyZ", 44],
  ["KeyX", 45],
  ["KeyC", 46],
  ["KeyV", 47],
  ["KeyB", 48],
  ["KeyN", 49],
  ["KeyM", 50],
  ["Comma", 51],
  ["Period", 52],
  ["Slash", 53],
  ["ShiftRight", 54],
  ["NumpadMultiply", 55],
  ["AltLeft", 56],
  ["Space", 57],
  ["CapsLock", 58],
  ["F1", 59],
  ["F2", 60],
  ["F3", 61],
  ["F4", 62],
  ["F5", 63],
  ["F6", 64],
  ["F7", 65],
  ["F8", 66],
  ["F9", 67],
  ["F10", 68],
  ["NumLock", 69],
  ["ScrollLock", 70],
  ["Numpad7", 71],
  ["Numpad8", 72],
  ["Numpad9", 73],
  ["NumpadSubtract", 74],
  ["Numpad4", 75],
  ["Numpad5", 76],
  ["Numpad6", 77],
  ["NumpadAdd", 78],
  ["Numpad1", 79],
  ["Numpad2", 80],
  ["Numpad3", 81],
  ["Numpad0", 82],
  ["NumpadDecimal", 83],
  ["IntlBackslash", 86],
  ["F11", 87],
  ["F12", 88],
  ["NumpadEnter", 96],
  ["ControlRight", 97],
  ["NumpadDivide", 98],
  ["PrintScreen", 99],
  ["AltRight", 100],
  ["Home", 102],
  ["ArrowUp", 103],
  ["PageUp", 104],
  ["ArrowLeft", 105],
  ["ArrowRight", 106],
  ["End", 107],
  ["ArrowDown", 108],
  ["PageDown", 109],
  ["Insert", 110],
  ["Delete", 111],
  ["Pause", 119],
  ["MetaLeft", 125],
  ["MetaRight", 126],
  ["ContextMenu", 127],
]);

export function evdevCodeForKey(code: string): number {
  return EVDEV_KEY_MAP.get(code) ?? 0;
}
