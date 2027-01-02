#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Minimal zero-dependency Chrome DevTools Protocol (CDP) WebSocket client.

Launches headless Chrome (`--headless=new --no-sandbox --remote-debugging-port=0`)
with an isolated temporary user-data directory, connects over loopback RFC 6455
WebSocket, supports `call(method, params)`, event collection (`console`, `exception`),
and clean teardown.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
DEVTOOLS_RE = re.compile(
    r"DevTools listening on (ws://(?:\[::1\]|127\.0\.0\.1|localhost):\d+/\S+)"
)
_LOOPBACK_WS_RE = re.compile(r"\Aws://(?:\[([^\[\]]+)\]|([^/:\[\]]+)):(\d+)(/[^\r\n]*)\Z")


def parse_loopback_ws_url(ws_url: str) -> tuple[str, str, int, str]:
    """Parse a loopback `ws://` URL into `(connect_host, host_header, port, path)`."""
    m = _LOOPBACK_WS_RE.match(ws_url)
    if not m:
        raise ValueError(f"unsupported ws URL: {ws_url}")
    bracketed, bare, port_s, path = m.group(1), m.group(2), m.group(3), m.group(4)
    port = int(port_s)
    if port < 1 or port > 65535:
        raise ValueError(f"invalid CDP port in ws URL: {ws_url}")
    if bracketed is not None:
        if bracketed != "::1":
            raise ValueError(f"refusing non-loopback CDP host: [{bracketed}]")
        return "::1", "[::1]", port, path
    if bare not in ("127.0.0.1", "localhost"):
        raise ValueError(f"refusing non-loopback CDP host: {bare}")
    return bare, bare, port, path


def find_chrome(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).is_file() else None
    for cand in ("google-chrome", "chromium", "chromium-browser", "/usr/bin/google-chrome"):
        found = shutil.which(cand)
        if found:
            return found
        if cand.startswith("/") and Path(cand).is_file():
            return cand
    return None


class LoopbackWs:
    """Minimal RFC 6455 client for loopback CDP endpoints."""

    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        host, host_hdr, port, path = parse_loopback_ws_url(ws_url)
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = bytearray()
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_hdr}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self.sock.sendall(req)
        while b"\r\n\r\n" not in self._buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during CDP WebSocket handshake")
            self._buf.extend(chunk)
        sep = self._buf.index(b"\r\n\r\n")
        head = bytes(self._buf[:sep]).decode("latin1")
        del self._buf[: sep + 4]
        expected = base64.b64encode(hashlib.sha1(key.encode("ascii") + WS_GUID).digest()).decode(
            "ascii"
        )
        if "101 " not in head.splitlines()[0] or expected not in head:
            raise RuntimeError(f"CDP handshake rejected: {head[:200]}")

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("CDP WebSocket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def _send_frame(self, opcode: int, data: bytes) -> None:
        n = len(data)
        b0 = 0x80 | (opcode & 0x0F)
        if n < 126:
            hdr = struct.pack("!BB", b0, 0x80 | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", b0, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", b0, 0x80 | 127, n)
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(hdr + mask + masked)

    def recv_text(self, timeout: float | None = None) -> str:
        old = self.sock.gettimeout()
        if timeout is not None:
            self.sock.settimeout(timeout)
        try:
            chunks: list[bytes] = []
            while True:
                b0, b1 = self._read_exact(2)
                fin = (b0 & 0x80) != 0
                op = b0 & 0x0F
                masked = (b1 & 0x80) != 0
                ln = b1 & 0x7F
                if ln == 126:
                    (ln,) = struct.unpack("!H", self._read_exact(2))
                elif ln == 127:
                    (ln,) = struct.unpack("!Q", self._read_exact(8))
                mask = self._read_exact(4) if masked else b""
                payload = self._read_exact(ln) if ln else b""
                if masked:
                    payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
                if op == 0x9:  # ping
                    self._send_frame(0xA, payload)
                    continue
                if op == 0xA:  # pong
                    continue
                if op == 0x8:  # close
                    raise EOFError("CDP server sent close frame")
                chunks.append(payload)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")
        finally:
            self.sock.settimeout(old)

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"\x03\xe8")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class ChromeSession:
    """Context-managed headless Chrome instance attached to its first page target."""

    def __init__(self, chrome_bin: str, *, initial_url: str = "about:blank", timeout: float = 45.0) -> None:
        self.chrome_bin = chrome_bin
        self.initial_url = initial_url
        self.timeout = timeout
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.ws: LoopbackWs | None = None
        self._next_id = 0
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.version: str = ""

    def __enter__(self) -> ChromeSession:
        self._tmp = tempfile.TemporaryDirectory(prefix="gndli-chrome-")
        cmd = [
            self.chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--metrics-recording-only",
            "--no-first-run",
            "--mute-audio",
            "--remote-debugging-port=0",
            "--remote-debugging-address=127.0.0.1",
            "--window-size=1280,800",
            f"--user-data-dir={self._tmp.name}",
            self.initial_url,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert self.proc.stderr is not None
        browser_ws_box: list[str] = []

        def drain_stderr() -> None:
            assert self.proc is not None and self.proc.stderr is not None
            for raw in self.proc.stderr:
                ln = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                self._stderr_lines.append(ln)
                if len(self._stderr_lines) > 200:
                    del self._stderr_lines[:100]
                if not browser_ws_box:
                    m = DEVTOOLS_RE.search(ln)
                    if m:
                        browser_ws_box.append(m.group(1))

        self._stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
        self._stderr_thread.start()

        deadline = time.monotonic() + min(self.timeout, 20.0)
        while not browser_ws_box and time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Chrome exited early ({self.proc.returncode}): "
                    + " | ".join(self._stderr_lines[-8:])
                )
            time.sleep(0.05)
        if not browser_ws_box:
            self.close()
            raise RuntimeError("timed out waiting for Chrome DevTools endpoint")

        _connect_host, host_hdr, port, _ws_path = parse_loopback_ws_url(browser_ws_box[0])
        with urllib.request.urlopen(f"http://{host_hdr}:{port}/json/version", timeout=5.0) as resp:
            vinfo = json.loads(resp.read().decode("utf-8"))
            self.version = str(vinfo.get("Browser", ""))

        page_ws: str | None = None
        while page_ws is None and time.monotonic() < deadline:
            with urllib.request.urlopen(f"http://{host_hdr}:{port}/json/list", timeout=5.0) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            for tgt in targets:
                if tgt.get("type") == "page" and tgt.get("webSocketDebuggerUrl"):
                    page_ws = str(tgt["webSocketDebuggerUrl"])
                    break
            if page_ws is None:
                time.sleep(0.05)
        if page_ws is None:
            self.close()
            raise RuntimeError("no Chrome page target found")

        self.ws = LoopbackWs(page_ws, timeout=self.timeout)
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call("Log.enable")
        return self

    def _record_event(self, msg: dict[str, Any]) -> None:
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}
        if method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            parts = [str(a.get("value", a.get("description", ""))) for a in params.get("args", [])]
            self.console_errors.append(" ".join(parts).strip())
        elif method == "Log.entryAdded":
            entry = params.get("entry") or {}
            if entry.get("level") == "error":
                url = entry.get("url") or ""
                suffix = f" ({url})" if url else ""
                self.console_errors.append(f"[{entry.get('source', 'log')}] {entry.get('text', '')}{suffix}")
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails") or {}
            exc = details.get("exception") or {}
            self.page_errors.append(str(exc.get("description") or details.get("text") or "exception"))
        if len(self.events) < 2000:
            self.events.append(msg)

    def call(self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        assert self.ws is not None
        self._next_id += 1
        cid = self._next_id
        payload: dict[str, Any] = {"id": cid, "method": method}
        if params is not None:
            payload["params"] = params
        self.ws.send_text(json.dumps(payload))
        deadline = time.monotonic() + (timeout if timeout is not None else self.timeout)
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"CDP call {method} timed out")
            msg = json.loads(self.ws.recv_text(timeout=rem))
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return dict(msg.get("result") or {})
            self._record_event(msg)

    def navigate(self, url: str, *, wait_load: bool = True, timeout: float = 20.0) -> None:
        self.call("Page.navigate", {"url": url})
        if wait_load:
            self.wait_event("Page.loadEventFired", timeout=timeout)

    def wait_event(self, method: str, *, timeout: float = 20.0) -> dict[str, Any]:
        assert self.ws is not None
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"timed out waiting for CDP event {method}")
            msg = json.loads(self.ws.recv_text(timeout=rem))
            self._record_event(msg)
            if msg.get("method") == method:
                return dict(msg.get("params") or {})

    def drain_events(self, duration: float = 0.2) -> None:
        assert self.ws is not None
        deadline = time.monotonic() + duration
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return
            try:
                msg = json.loads(self.ws.recv_text(timeout=rem))
            except (TimeoutError, socket.timeout):
                return
            self._record_event(msg)

    def evaluate(self, expression: str, *, await_promise: bool = True, timeout: float | None = None) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": await_promise,
                "returnByValue": True,
                "userGesture": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            details = res["exceptionDetails"]
            exc = details.get("exception") or {}
            raise RuntimeError(f"JS exception: {exc.get('description') or details.get('text')}")
        return (res.get("result") or {}).get("value")

    def screenshot_png(self) -> bytes:
        res = self.call("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(str(res["data"]))

    def _terminate_proc_tree(self, proc: subprocess.Popen[bytes]) -> None:
        pgid: int | None = None
        if hasattr(os, "getpgid") and hasattr(os, "killpg"):
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = None
        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            if pgid is not None and pgid == proc.pid:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                if pgid is not None and pgid == proc.pid:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                else:
                    proc.kill()
                proc.wait(timeout=5.0)
        if pgid is not None and pgid == proc.pid:
            # Reap any lingering helper children (GPU/crashpad/network) still holding user-data-dir.
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    def _cleanup_tmp(self, tmp: tempfile.TemporaryDirectory[str]) -> None:
        path = Path(tmp.name)
        retry_errnos = {errno.ENOTEMPTY, errno.EBUSY, errno.EEXIST, errno.EACCES}
        for attempt in range(25):
            if not path.exists():
                break
            try:
                shutil.rmtree(path)
                break
            except FileNotFoundError:
                break
            except OSError as exc:
                if exc.errno not in retry_errnos or attempt == 24:
                    shutil.rmtree(path, ignore_errors=True)
                    break
                time.sleep(0.05 + min(0.05, attempt * 0.005))
        try:
            tmp.cleanup()
        except FileNotFoundError:
            pass
        except OSError:
            shutil.rmtree(path, ignore_errors=True)

    def close(self) -> None:
        if self.ws is not None:
            try:
                self.call("Browser.close", timeout=1.0)
            except (OSError, EOFError, TimeoutError, RuntimeError):
                pass
            self.ws.close()
            self.ws = None
        if self.proc is not None:
            self._terminate_proc_tree(self.proc)
            self.proc = None
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
            self._stderr_thread = None
        if self._tmp is not None:
            tmp = self._tmp
            self._tmp = None
            self._cleanup_tmp(tmp)

    def __exit__(self, *_exc: object) -> None:
        self.close()
