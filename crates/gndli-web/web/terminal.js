// SPDX-License-Identifier: MIT OR Apache-2.0
// VT100/ANSI-lite serial console rendered strictly via textContent and CSS classes.
// Zero raw HTML injection, zero inline styles, bounded scrollback ring buffer (2,000 lines).
import { encoder } from "./wasm.js";
const DEFAULT_MAX_SCROLLBACK = 2000;
const MAX_LINE_COLS = 4096;
const TAB_WIDTH = 8;
function cloneStyle(s) {
    return { fg: s.fg, bg: s.bg, bold: s.bold, dim: s.dim, underline: s.underline };
}
function defaultStyle() {
    return { fg: null, bg: null, bold: false, dim: false, underline: false };
}
function styleToClass(s) {
    const parts = [];
    if (s.bold)
        parts.push("ansi-bold");
    if (s.dim)
        parts.push("ansi-dim");
    if (s.underline)
        parts.push("ansi-underline");
    if (s.fg !== null) {
        parts.push(s.fg >= 8 ? `ansi-fg-b${s.fg - 8}` : `ansi-fg-${s.fg}`);
    }
    if (s.bg !== null) {
        parts.push(`ansi-bg-${s.bg}`);
    }
    return parts.join(" ");
}
function applySgr(style, params) {
    const tokens = params.length === 0 ? ["0"] : params.split(";");
    for (let i = 0; i < tokens.length; i += 1) {
        const code = Number.parseInt(tokens[i] ?? "0", 10);
        if (!Number.isFinite(code) || code === 0) {
            style.fg = null;
            style.bg = null;
            style.bold = false;
            style.dim = false;
            style.underline = false;
        }
        else if (code === 1) {
            style.bold = true;
        }
        else if (code === 2) {
            style.dim = true;
        }
        else if (code === 4) {
            style.underline = true;
        }
        else if (code === 22) {
            style.bold = false;
            style.dim = false;
        }
        else if (code === 24) {
            style.underline = false;
        }
        else if (code >= 30 && code <= 37) {
            style.fg = code - 30;
        }
        else if (code === 39) {
            style.fg = null;
        }
        else if (code >= 40 && code <= 47) {
            style.bg = code - 40;
        }
        else if (code === 49) {
            style.bg = null;
        }
        else if (code >= 90 && code <= 97) {
            style.fg = code - 90 + 8;
        }
        else if (code === 38 || code === 48) {
            // Skip extended 256/truecolor CSI parameters cleanly without injecting styles.
            const mode = Number.parseInt(tokens[i + 1] ?? "", 10);
            if (mode === 5)
                i += 2;
            else if (mode === 2)
                i += 4;
        }
    }
}
function keyEventToSerialBytes(ev) {
    if (ev.metaKey)
        return null;
    if (ev.ctrlKey && !ev.altKey) {
        if (ev.key.length === 1) {
            const code = ev.key.toUpperCase().charCodeAt(0);
            if (code >= 0x41 && code <= 0x5a) {
                return new Uint8Array([code - 0x40]);
            }
            if (ev.key === "[")
                return new Uint8Array([0x1b]);
            if (ev.key === "\\")
                return new Uint8Array([0x1c]);
            if (ev.key === "]")
                return new Uint8Array([0x1d]);
        }
        return null;
    }
    switch (ev.key) {
        case "Enter":
            return new Uint8Array([0x0d]);
        case "Backspace":
            return new Uint8Array([0x7f]);
        case "Tab":
            return new Uint8Array([0x09]);
        case "Escape":
            return new Uint8Array([0x1b]);
        case "ArrowUp":
            return encoder.encode("\x1b[A");
        case "ArrowDown":
            return encoder.encode("\x1b[B");
        case "ArrowRight":
            return encoder.encode("\x1b[C");
        case "ArrowLeft":
            return encoder.encode("\x1b[D");
        case "Home":
            return encoder.encode("\x1b[H");
        case "End":
            return encoder.encode("\x1b[F");
        case "Delete":
            return encoder.encode("\x1b[3~");
        case "PageUp":
            return encoder.encode("\x1b[5~");
        case "PageDown":
            return encoder.encode("\x1b[6~");
        default:
            break;
    }
    if (ev.key.length === 1 && !ev.altKey) {
        return encoder.encode(ev.key);
    }
    return null;
}
// Pure scrollback buffer (DOM-independent for Node.js unit checks).
class TerminalBuffer {
    maxLines;
    lines = [{ spans: [], plain: "" }];
    curCol = 0;
    style = defaultStyle();
    mode = "normal";
    csiBuf = "";
    dirty = false;
    constructor(maxLines = DEFAULT_MAX_SCROLLBACK) {
        this.maxLines = Math.max(16, maxLines);
    }
    clear() {
        this.lines = [{ spans: [], plain: "" }];
        this.curCol = 0;
        this.dirty = true;
    }
    getLines() {
        return this.lines;
    }
    plainText() {
        return this.lines.map((l) => l.plain).join("\n");
    }
    consumeDirty() {
        const was = this.dirty;
        this.dirty = false;
        return was;
    }
    write(chunk) {
        if (!chunk)
            return;
        for (let i = 0; i < chunk.length; i += 1) {
            const ch = chunk[i] ?? "";
            const code = ch.charCodeAt(0);
            if (this.mode === "osc_esc") {
                if (ch === "\\" || code === 0x07) {
                    this.mode = "normal";
                }
                else if (code !== 0x1b) {
                    this.mode = "osc";
                }
                continue;
            }
            if (this.mode === "osc") {
                if (code === 0x07) {
                    this.mode = "normal";
                }
                else if (code === 0x1b) {
                    this.mode = "osc_esc";
                }
                continue;
            }
            if (this.mode === "esc") {
                if (ch === "[") {
                    this.mode = "csi";
                    this.csiBuf = "";
                }
                else if (ch === "]") {
                    this.mode = "osc";
                }
                else {
                    this.mode = "normal";
                }
                continue;
            }
            if (this.mode === "csi") {
                if ((code >= 0x30 && code <= 0x3f) || (code >= 0x20 && code <= 0x2f)) {
                    if (this.csiBuf.length < 64)
                        this.csiBuf += ch;
                    continue;
                }
                this.handleCsi(ch, this.csiBuf);
                this.mode = "normal";
                continue;
            }
            if (code === 0x1b) {
                this.mode = "esc";
            }
            else if (code === 0x0a) {
                this.newline();
            }
            else if (code === 0x0d) {
                this.curCol = 0;
            }
            else if (code === 0x08) {
                if (this.curCol > 0)
                    this.curCol -= 1;
            }
            else if (code === 0x09) {
                const nextStop = Math.floor(this.curCol / TAB_WIDTH + 1) * TAB_WIDTH;
                const spaces = nextStop - this.curCol;
                for (let s = 0; s < spaces; s += 1)
                    this.putChar(" ");
            }
            else if (code >= 0x20 || code === 0x00) {
                if (code !== 0x00)
                    this.putChar(ch);
            }
        }
        this.dirty = true;
    }
    currentLine() {
        let line = this.lines[this.lines.length - 1];
        if (!line) {
            line = { spans: [], plain: "" };
            this.lines.push(line);
        }
        return line;
    }
    newline() {
        this.lines.push({ spans: [], plain: "" });
        this.curCol = 0;
        if (this.lines.length > this.maxLines) {
            this.lines.splice(0, this.lines.length - this.maxLines);
        }
    }
    putChar(ch) {
        const col = Math.min(this.curCol, MAX_LINE_COLS);
        if (col >= MAX_LINE_COLS)
            return;
        const line = this.currentLine();
        const cls = styleToClass(cloneStyle(this.style));
        if (col >= line.plain.length) {
            if (col > line.plain.length) {
                const pad = " ".repeat(col - line.plain.length);
                this.appendSpan(line, pad, "");
                line.plain += pad;
            }
            this.appendSpan(line, ch, cls);
            line.plain += ch;
            this.curCol = Math.min(MAX_LINE_COLS, line.plain.length);
            return;
        }
        // Overwrite character at col (handles `\r` progress lines & `\x08 \x08`).
        line.plain = line.plain.slice(0, col) + ch + line.plain.slice(col + 1);
        line.spans = [{ text: line.plain, cls }];
        this.curCol = Math.min(MAX_LINE_COLS, col + 1);
    }
    appendSpan(line, text, cls) {
        const last = line.spans[line.spans.length - 1];
        if (last && last.cls === cls) {
            last.text += text;
        }
        else {
            line.spans.push({ text, cls });
        }
    }
    handleCsi(finalCh, params) {
        if (finalCh === "m") {
            applySgr(this.style, params);
        }
        else if (finalCh === "J") {
            const mode = Number.parseInt(params || "0", 10);
            if (mode === 2 || mode === 3) {
                this.clear();
            }
        }
        else if (finalCh === "K") {
            const mode = Number.parseInt(params || "0", 10);
            const line = this.currentLine();
            if (mode === 2) {
                line.plain = "";
                line.spans = [];
            }
            else if (mode === 1) {
                const col = Math.min(this.curCol, line.plain.length, MAX_LINE_COLS);
                line.plain = " ".repeat(col) + line.plain.slice(col);
                line.spans = [{ text: line.plain, cls: "" }];
            }
            else {
                const col = Math.min(this.curCol, line.plain.length, MAX_LINE_COLS);
                line.plain = line.plain.slice(0, col);
                line.spans = [{ text: line.plain, cls: "" }];
            }
        }
        else if (finalCh === "H" || finalCh === "f") {
            this.curCol = 0;
        }
        else if (finalCh === "D") {
            const n = Math.max(1, Math.min(MAX_LINE_COLS, Number.parseInt(params || "1", 10) || 1));
            this.curCol = Math.max(0, this.curCol - n);
        }
        else if (finalCh === "C") {
            const n = Math.max(1, Math.min(MAX_LINE_COLS, Number.parseInt(params || "1", 10) || 1));
            this.curCol = Math.min(MAX_LINE_COLS, this.curCol + n);
        }
        else if (finalCh === "G") {
            const col = Math.max(1, Math.min(MAX_LINE_COLS + 1, Number.parseInt(params || "1", 10) || 1));
            this.curCol = Math.min(MAX_LINE_COLS, col - 1);
        }
    }
}
export class SerialTerminal {
    host;
    buf;
    sendInput;
    utf8 = new TextDecoder("utf-8", { fatal: false });
    flushScheduled = false;
    constructor(host, sendInput, maxLines = DEFAULT_MAX_SCROLLBACK) {
        this.host = host;
        this.buf = new TerminalBuffer(maxLines);
        this.sendInput = sendInput;
        this.host.tabIndex = 0;
        this.host.addEventListener("keydown", (ev) => this.handleKeyDown(ev));
        this.host.addEventListener("paste", (ev) => this.handlePaste(ev));
    }
    writeBytes(bytes) {
        if (bytes.byteLength === 0)
            return;
        const text = this.utf8.decode(bytes, { stream: true });
        this.writeText(text);
    }
    writeText(text) {
        if (!text)
            return;
        this.buf.write(text);
        this.scheduleFlush();
    }
    clear() {
        this.buf.clear();
        this.flush();
    }
    handleKeyDown(ev) {
        const bytes = keyEventToSerialBytes(ev);
        if (!bytes)
            return;
        ev.preventDefault();
        ev.stopPropagation();
        this.sendInput(bytes);
    }
    handlePaste(ev) {
        const text = ev.clipboardData?.getData("text/plain");
        if (!text)
            return;
        ev.preventDefault();
        ev.stopPropagation();
        this.sendInput(encoder.encode(text));
    }
    scheduleFlush() {
        if (this.flushScheduled)
            return;
        this.flushScheduled = true;
        const raf = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (fn) => setTimeout(fn, 16);
        raf(() => {
            this.flushScheduled = false;
            this.flush();
        });
    }
    flush() {
        if (!this.buf.consumeDirty())
            return;
        const nearBottom = this.host.scrollHeight - this.host.scrollTop - this.host.clientHeight < 28;
        const frag = document.createDocumentFragment();
        const lines = this.buf.getLines();
        for (let i = 0; i < lines.length; i += 1) {
            const line = lines[i];
            if (!line)
                continue;
            const div = document.createElement("div");
            div.className = "term-line";
            if (line.spans.length === 0) {
                div.textContent = "\u00a0";
            }
            else {
                for (const sp of line.spans) {
                    if (!sp.cls) {
                        div.appendChild(document.createTextNode(sp.text));
                    }
                    else {
                        const span = document.createElement("span");
                        span.className = sp.cls;
                        span.textContent = sp.text;
                        div.appendChild(span);
                    }
                }
            }
            frag.appendChild(div);
        }
        while (this.host.firstChild) {
            this.host.removeChild(this.host.firstChild);
        }
        this.host.appendChild(frag);
        if (nearBottom) {
            this.host.scrollTop = this.host.scrollHeight;
        }
    }
}
