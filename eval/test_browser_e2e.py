#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""End-to-end browser verification for Gondeli v2 (HTTP + Node V8 + Headless Chrome).

Launches `gndli web --isa-dir ... --kernels-dir ...` on `127.0.0.1:0` and verifies:
  1. HTTP security headers (strict CSP with `worker-src 'self'` and
     `'wasm-unsafe-eval'`, no `'unsafe-eval'`, COOP/COEP/CORP/nosniff/XFO),
     gzip round-trip + `Vary: Accept-Encoding` + `ETag` `304`, `/isa/index.json`
     + traversal rejection, `/kernels/index.json`, and `--secure` rejection.
  2. Node.js V8 direct `gndli_web.wasm` checks: zero external imports, additive
     exports (`>= 8`), `probe_binary`, `load_isa` (`hot_isa`), ELF disasm +
     C11/Rust decompile, Tier-0 vs Wasm-in-Wasm JIT parity on `fib`, and
     in-browser full-system `demo-gui-{aarch64,riscv64}.bin` boot verifying
     `GONDELI_GUI_DEMO_OK`, non-black `GDFB` framebuffer, serial TX/RX echo,
     and `VirtioInput` key/pointer frame update.
  3. Real headless Chrome E2E (via `eval/cdp_client.py`): zero console errors,
     zero uncaught page exceptions, Worker loads `gndli_web.wasm` under live
     strict CSP, `/isa/index.json` auto-loads `.gisa` on ELF upload, Disasm /
     C11 / Rust decompile render, `Emu / TTD` Tier-0 vs Wasm JIT parity, and
     `Display` tab boots `demo-gui` to a non-black `<canvas>` + serial echo
     (plus optional `--screenshot` PNG outside the repo).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from cdp_client import ChromeSession, find_chrome

FIB_C = r"""/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include <stdint.h>
void _entry(void) __attribute__((noreturn, used));
static inline void sys_write1(const char *p, uint64_t n) {
    register uint64_t rax __asm__("rax") = 1, rdi __asm__("rdi") = 1, rdx __asm__("rdx") = n;
    register const char *rsi __asm__("rsi") = p;
    __asm__ volatile("syscall" : "+r"(rax) : "r"(rdi), "r"(rsi), "r"(rdx) : "rcx", "r11", "memory");
}
static inline void __attribute__((noreturn)) sys_exit0(void) {
    register uint64_t rax __asm__("rax") = 60, rdi __asm__("rdi") = 0;
    __asm__ volatile("syscall" : "+r"(rax) : "r"(rdi) : "rcx", "r11", "memory");
    for (;;) {}
}
void _entry(void) {
    uint64_t a = 0, b = 1;
    for (uint32_t i = 0; i < 30; i++) { uint64_t c = a + b; a = b; b = c; }
    static const char H[] = "0123456789abcdef";
    char buf[17];
    for (int i = 0; i < 16; i++) buf[15 - i] = H[(a >> (i * 4)) & 0xf];
    buf[16] = '\n';
    sys_write1(buf, 17);
    sys_exit0();
}
__asm__(".text\n.globl _start\n_start:\n xor %rbp, %rbp\n and $-16, %rsp\n call _entry\n");
"""


@dataclass
class CheckResult:
    suite: str
    name: str
    ok: bool
    detail: str = ""


class Suite:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []

    def chk(self, suite: str, name: str, ok: bool, detail: str = "") -> None:
        self.results.append(CheckResult(suite, name, bool(ok), str(detail)[:260]))

    def summary(self) -> dict[str, Any]:
        failed = [asdict(r) for r in self.results if not r.ok]
        return {"total": len(self.results), "pass": len(self.results) - len(failed), "fail": len(failed), "failures": failed}


def stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def start_web(cmd: list[str]) -> tuple[subprocess.Popen[bytes], str, int]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    ln = proc.stdout.readline().decode("utf-8", errors="replace").strip()
    if not ln:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        stop_proc(proc)
        raise RuntimeError(f"gndli web failed to start: {err[:300]}")
    host, ps = json.loads(ln)["bind"].rsplit(":", 1)
    return proc, host, int(ps)


def http_raw(host: str, port: int, req: bytes) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection((host, port), timeout=5.0) as sk:
        sk.settimeout(5.0)
        sk.sendall(req)
        buf = bytearray()
        while len(buf) < 64 * 1024 * 1024:
            try:
                chunk = sk.recv(32768)
            except (socket.timeout, ConnectionResetError, BrokenPipeError):
                break
            if not chunk:
                break
            buf.extend(chunk)
    sep = buf.find(b"\r\n\r\n")
    if sep < 0:
        return 0, {}, bytes(buf)
    lines = bytes(buf[:sep]).decode("latin1").split("\r\n")
    parts = lines[0].split(" ", 2)
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    hdrs = {k.strip().lower(): v.strip() for ln in lines[1:] if ":" in ln for k, v in [ln.split(":", 1)]}
    return code, hdrs, bytes(buf[sep + 4 :])


def compile_fib(work: Path) -> tuple[Path, str]:
    cc = shutil.which("x86_64-linux-musl-gcc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("missing x86_64-linux-musl-gcc / gcc")
    src, elf = work / "fib_e2e.c", work / "fib_e2e.elf"
    src.write_text(FIB_C, encoding="utf-8")
    res = subprocess.run(
        [cc, "-O2", "-static", "-nostdlib", "-ffreestanding", "-fno-stack-protector",
         "-fno-pie", "-no-pie", "-Wl,--build-id=none", "-Wall", "-Wextra", "-Werror",
         str(src), "-o", str(elf)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"compile fib_e2e failed:\n{res.stderr}")
    golden = subprocess.check_output([str(elf)], text=True, timeout=5.0).strip()
    return elf, golden


def stage_isa_dir(src_dir: Path, dst_dir: Path) -> dict[str, Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    for arch, stem in (
        ("x86_64", "x86_LE_64_default"),
        ("aarch64", "AARCH64_LE_64_v8A"),
        ("arm", "ARM_LE_32_v8"),
        ("riscv64", "RISCV_LE_64_default"),
    ):
        for pat in (f"{stem}.gisa", f"{stem}__*.gisa", f"{stem}*.gisa"):
            matches = sorted(src_dir.glob(pat))
            if matches:
                out = dst_dir / f"{stem}.gisa"
                shutil.copy2(matches[0], out)
                staged[arch] = out
                break
    return staged


def test_http(
    s: Suite, host: str, port: int, wasm: Path, staged_isa: dict[str, Path], gndli: Path, web_dir: Path, kernels_dir: Path
) -> None:
    c, h, body = http_raw(host, port, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    s.chk("http", "root_200", c == 200 and b"Gondeli" in body, f"code={c}")
    csp = h.get("content-security-policy", "")
    s.chk(
        "http",
        "strict_csp",
        "worker-src 'self'" in csp and "'wasm-unsafe-eval'" in csp and "'unsafe-eval'" not in csp,
        csp[:200],
    )
    s.chk(
        "http",
        "security_headers",
        h.get("cross-origin-opener-policy") == "same-origin"
        and h.get("cross-origin-embedder-policy") == "require-corp"
        and h.get("cross-origin-resource-policy") == "same-origin"
        and h.get("x-content-type-options") == "nosniff"
        and h.get("x-frame-options") == "DENY",
        str({k: h.get(k) for k in ("cross-origin-opener-policy", "cross-origin-embedder-policy", "x-frame-options")}),
    )
    cw, hw, bw = http_raw(host, port, b"GET /gndli_web.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\nConnection: close\r\n\r\n")
    raw_wasm = wasm.read_bytes()
    gz_ok = cw == 200 and hw.get("content-encoding") == "gzip" and "accept-encoding" in hw.get("vary", "").lower()
    if gz_ok:
        try:
            gz_ok = gzip.decompress(bw) == raw_wasm
        except OSError:
            gz_ok = False
    s.chk("http", "wasm_gzip_roundtrip", gz_ok, f"code={cw} gz={len(bw)} raw={len(raw_wasm)}")
    etag = hw.get("etag", "")
    s.chk("http", "wasm_etag", bool(etag), etag)
    if etag:
        c3, _, b3 = http_raw(
            host, port,
            f"GET /gndli_web.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\nIf-None-Match: {etag}\r\nConnection: close\r\n\r\n".encode("latin1"),
        )
        s.chk("http", "wasm_304", c3 == 304 and b3 == b"", f"code={c3} len={len(b3)}")

    ci, _, bi = http_raw(host, port, b"GET /isa/index.json HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    isa_idx = json.loads(bi.decode("utf-8")) if ci == 200 and bi else []
    s.chk("http", "isa_index_json", ci == 200 and len(isa_idx) >= len(staged_isa) and len(isa_idx) > 0, f"code={ci} n={len(isa_idx)}")
    if "x86_64" in staged_isa:
        cf, _, bf = http_raw(host, port, b"GET /isa/x86_LE_64_default.gisa HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        s.chk("http", "isa_fetch_x86", cf == 200 and bf == staged_isa["x86_64"].read_bytes(), f"code={cf}")
    ct, _, _ = http_raw(host, port, b"GET /isa/%2e%2e/index.html HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    s.chk("http", "isa_traversal_blocked", ct in {400, 403, 404}, f"code={ct}")

    ck, _, bk = http_raw(host, port, b"GET /kernels/index.json HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    k_idx = json.loads(bk.decode("utf-8")) if ck == 200 and bk else []
    s.chk("http", "kernels_index_json", ck == 200 and any("demo-gui" in str(it.get("filename", "")) for it in k_idx), f"code={ck} n={len(k_idx)}")

    sec_res = subprocess.run(
        [str(gndli), "web", "--bind", "127.0.0.1:0", "--static-dir", str(web_dir), "--kernels-dir", str(kernels_dir), "--secure", "--json"],
        capture_output=True, text=True, timeout=10.0, check=False,
    )
    s.chk("http", "secure_rejects_kernels_dir", sec_res.returncode != 0, f"rc={sec_res.returncode}")


def test_node(
    s: Suite, node_bin: str, web_dir: Path, wasm: Path, staged_isa: dict[str, Path],
    corpus_elf: Path, fib_elf: Path, golden: str, demos_dir: Path, work: Path
) -> None:
    cfg = {
        "wasm_js": (web_dir / "wasm.js").as_uri(),
        "wasm_jit_js": (web_dir / "wasm_jit.js").as_uri(),
        "wasm_path": str(wasm),
        "isa": {k: str(v) for k, v in staged_isa.items()},
        "corpus_elf": str(corpus_elf),
        "fib_elf": str(fib_elf),
        "golden": golden,
        "demos_dir": str(demos_dir),
    }
    cp = work / "node_e2e_cfg.json"
    cp.write_text(json.dumps(cfg), encoding="utf-8")
    script = work / "node_e2e.mjs"
    script.write_text(
        r"""import fs from 'node:fs';
import path from 'node:path';

const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const { GondeliWasm, fromHexBytes } = await import(cfg.wasm_js);
const { WasmJitRunner, runTier0WithDelta } = await import(cfg.wasm_jit_js);
const out = [];
const chk = (name, ok, detail = '') => out.push({ name, ok: Boolean(ok), detail: String(detail).slice(0, 220) });

const wb = new Uint8Array(fs.readFileSync(cfg.wasm_path));
const mod = new WebAssembly.Module(wb);
const imps = WebAssembly.Module.imports(mod);
const exps = WebAssembly.Module.exports(mod).map((e) => e.name);
chk('zero_imports', imps.length === 0, JSON.stringify(imps));
chk('exports_ge_8', exps.length >= 8 && exps.includes('gndli_jit_sync_in') && exps.includes('gndli_web_sys_frame'), `n=${exps.length}`);

const wasm = GondeliWasm.fromInstance(new WebAssembly.Instance(mod, {}));
const corpus = new Uint8Array(fs.readFileSync(cfg.corpus_elf));
const probe = wasm.probeBinary(corpus);
chk('probe_binary_pre_isa', Boolean(probe && String(probe.language_id || '').includes('x86')), JSON.stringify(probe));

const isaRes = wasm.loadIsa(new Uint8Array(fs.readFileSync(cfg.isa.x86_64)));
chk('load_isa_x86_hot', Boolean(isaRes && isaRes.hot_isa === true), JSON.stringify(isaRes));
wasm.loadBinary(corpus);
const fns = wasm.dispatch('list_functions', { limit: 200 }).items || [];
const mf = fns.find((f) => f.name === 'main') || fns[0];
chk('disasm_main', (wasm.dispatch('disasm', { func: mf.name, count: 16 }).count || 0) > 0);
chk('decompile_c', wasm.dispatch('decompile', { func: mf.name, format: 'c' }).code.length > 0);
chk('decompile_rs', wasm.dispatch('decompile', { func: mf.name, format: 'rs' }).code.length > 0);

const fib = new Uint8Array(fs.readFileSync(cfg.fib_elf));
wasm.loadBinary(fib);
const r0 = runTier0WithDelta(wasm, { reset: true, max_insns: 1_000_000 }, 0);
const runner = new WasmJitRunner(wasm);
runner.reset();
const rj = await runner.runUser({ reset: true, max_insns: 1_000_000 }, 1);
chk('fib_tier0_golden', String(r0.stdout || '').trim() === cfg.golden, `got=${JSON.stringify(r0.stdout)} want=${cfg.golden}`);
chk('fib_jit_parity', String(rj.stdout || '').trim() === cfg.golden && rj.jit.compiledBlocks >= 1, `out=${JSON.stringify(rj.stdout)} blk=${rj.jit.compiledBlocks}`);

for (const [arch, board, demoName] of [
  ['aarch64', 'aarch64_virt', 'demo-gui-aarch64.bin'],
  ['riscv64', 'riscv64_virt', 'demo-gui-riscv64.bin'],
]) {
  const demoPath = path.join(cfg.demos_dir, demoName);
  if (!cfg.isa[arch] || !fs.existsSync(demoPath)) {
    chk(`sys_${arch}_present`, false, `missing isa or ${demoName}`);
    continue;
  }
  wasm.loadIsa(new Uint8Array(fs.readFileSync(cfg.isa[arch])));
  const bin = new Uint8Array(fs.readFileSync(demoPath));
  wasm.callBin('sys_upload_kernel', { name: demoName }, bin);
  wasm.dispatch('sys_boot', {
    board, ram_mb: 16, width: 320, height: 240,
    enable_gpu: true, enable_input: true, is_raw_bin: true,
  });
  let serial = '';
  let frame = null;
  for (let i = 0; i < 40; i++) {
    const tick = wasm.dispatch('sys_run', { quanta: 256, max_insns: 100_000 });
    if (tick.serial_tx_hex) serial += fromHexBytes(tick.serial_tx_hex) || '';
    const f = wasm.takeSysFrame();
    if (f && f.byteLength >= 12) frame = f;
    if (serial.includes('GONDELI_GUI_FRAME_READY') && frame) break;
  }
  chk(`sys_${arch}_banner`, serial.includes('GONDELI_GUI_DEMO_OK'), serial.slice(0, 120));
  let frameOk = false;
  let nonZero = 0;
  let frame1Hash = 0;
  if (frame && frame.byteLength >= 12) {
    const dv = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
    const magic = String.fromCharCode(frame[0], frame[1], frame[2], frame[3]);
    const w = dv.getUint32(4, true), h = dv.getUint32(8, true);
    if (magic === 'GDFB' && w === 320 && h === 240 && frame.byteLength === 12 + w * h * 4) {
      for (let i = 12; i < frame.byteLength; i += 4) {
        if (frame[i] || frame[i + 1] || frame[i + 2]) nonZero++;
        frame1Hash = (frame1Hash * 31 + frame[i]) >>> 0;
      }
      frameOk = nonZero > 1000;
    }
  }
  chk(`sys_${arch}_gdfb_nonblack`, frameOk, `nonZero=${nonZero}`);

  wasm.dispatch('sys_serial_write', { text: 'HI' });
  wasm.dispatch('sys_input_key', { code: 106, pressed: true });
  wasm.dispatch('sys_input_pointer', { kind: 'abs', x: 16384, y: 16384 });
  let echoed = '';
  let frame2Hash = frame1Hash;
  for (let i = 0; i < 30; i++) {
    const tick = wasm.dispatch('sys_run', { quanta: 128, max_insns: 50_000 });
    if (tick.serial_tx_hex) echoed += fromHexBytes(tick.serial_tx_hex) || '';
    const f = wasm.takeSysFrame();
    if (f && f.byteLength >= 12) {
      let h = 0;
      for (let j = 12; j < f.byteLength; j += 4) h = (h * 31 + f[j]) >>> 0;
      frame2Hash = h;
    }
    if (echoed.includes('HI') && frame2Hash !== frame1Hash) break;
  }
  chk(`sys_${arch}_serial_echo`, echoed.includes('HI'), `echoed=${JSON.stringify(echoed)}`);
  chk(`sys_${arch}_frame_updates`, frame2Hash !== frame1Hash, `${frame1Hash}->${frame2Hash}`);
  wasm.dispatch('sys_stop', { clear_staged: true });
}
console.log(JSON.stringify(out));
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node_bin, str(script), str(cp)], capture_output=True, text=True, timeout=180.0, check=False)
    if proc.returncode != 0:
        s.chk("node", "runner_exit_0", False, proc.stderr[-260:])
        return
    for item in json.loads(proc.stdout):
        s.chk("node", item["name"], item["ok"], item.get("detail", ""))


def test_chrome(
    s: Suite, chrome_bin: str, host: str, port: int, corpus_elf: Path, fib_elf: Path,
    golden: str, screenshot: Path | None
) -> None:
    url = f"http://{host}:{port}/"
    with ChromeSession(chrome_bin, initial_url="about:blank", timeout=60.0) as ch:
        ch.navigate(url, wait_load=True, timeout=30.0)

        def wait_js(expr: str, timeout: float = 30.0) -> Any:
            end = time.monotonic() + timeout
            last = None
            while time.monotonic() < end:
                last = ch.evaluate(f"Boolean({expr})", await_promise=False)
                if last:
                    return True
                ch.drain_events(0.1)
            return False

        ready = wait_js(
            "document.querySelector('#status-msg')?.textContent && "
            "!document.querySelector('#status-msg').textContent.includes('Initializing') && "
            "document.querySelector('#version-badge')?.textContent !== 'wasm'",
            timeout=30.0,
        )
        ver_txt = ch.evaluate("document.querySelector('#version-badge')?.textContent || ''")
        s.chk("chrome", "worker_wasm_ready", ready, f"ver={ver_txt}")

        k_ready = wait_js("document.querySelectorAll('#vm-kernel-select option').length >= 2", timeout=15.0)
        s.chk("chrome", "catalog_kernels_loaded", k_ready)

        def upload_file(selector: str, path: Path) -> None:
            doc = ch.call("DOM.getDocument", {"depth": -1})
            node = ch.call("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": selector})
            ch.call("DOM.setFileInputFiles", {"nodeId": node["nodeId"], "files": [str(path)]})

        ch.call("DOM.enable")
        upload_file("#bin-file", corpus_elf)
        isa_ok = wait_js("document.querySelector('#meta-isa')?.textContent.toLowerCase().includes('x86')", timeout=30.0)
        dis_ok = wait_js("(document.querySelector('#disasm-body')?.textContent || '').includes('0x')", timeout=30.0)
        s.chk("chrome", "elf_autoload_isa_and_disasm", isa_ok and dis_ok, str(ch.evaluate("document.querySelector('#meta-isa')?.textContent")))

        ch.evaluate("document.querySelector('[data-view-tab=\"c\"]')?.click()")
        c_ok = wait_js("(document.querySelector('#source-body')?.textContent || '').includes('{')", timeout=30.0)
        s.chk("chrome", "decompile_c_renders", c_ok)

        ch.evaluate("document.querySelector('[data-view-tab=\"rs\"]')?.click()")
        rs_ok = wait_js("(document.querySelector('#source-body')?.textContent || '').includes('fn ')", timeout=30.0)
        s.chk("chrome", "decompile_rs_renders", rs_ok)

        prev_rev = str(ch.evaluate("document.querySelector('#meta-rev')?.textContent || ''"))
        upload_file("#bin-file", fib_elf)
        wait_js(f"document.querySelector('#meta-rev')?.textContent !== {prev_rev!r}", timeout=15.0)
        ch.evaluate("document.querySelector('[data-view-tab=\"emu\"]')?.click()")
        ch.evaluate("document.querySelector('#emu-max').value = '1000000'")
        ch.evaluate(
            "(() => { const cb = document.querySelector('#emu-jit'); cb.checked = false; cb.dispatchEvent(new Event('change')); })()"
        )
        ch.evaluate("document.querySelector('#emu-reset')?.click()")
        time.sleep(0.25)
        ch.evaluate("document.querySelector('#emu-run')?.click()")
        t0_ok = wait_js(f"(document.querySelector('#emu-stdout')?.textContent || '').includes({golden!r})", timeout=30.0)
        s.chk("chrome", "emu_tier0_fib", t0_ok)

        ch.evaluate(
            "(() => { const cb = document.querySelector('#emu-jit'); cb.checked = true; cb.dispatchEvent(new Event('change')); })()"
        )
        ch.evaluate("document.querySelector('#emu-reset')?.click()")
        time.sleep(0.25)
        ch.evaluate("document.querySelector('#emu-run')?.click()")
        jit_ok = wait_js(f"(document.querySelector('#emu-stdout')?.textContent || '').includes({golden!r})", timeout=30.0)
        jit_stats = str(ch.evaluate("document.querySelector('#emu-jit-stats')?.textContent || ''"))
        s.chk("chrome", "emu_jit_fib_parity", jit_ok and "blocks" in jit_stats, jit_stats)

        # Built-in Emu demo + TTD reverse step (`bs`) + reverse continue (`bc`) check.
        ch.evaluate(
            "(() => { const t = document.querySelector('#emu-ttd'); t.checked = true; "
            "const s = document.querySelector('#emu-demo-select'); s.value = 'x86-fib'; "
            "s.dispatchEvent(new Event('change')); })()"
        )
        demo_ttd_ok = wait_js(
            "(document.querySelector('#emu-regs')?.textContent || '').includes('0xcb228') && "
            "!document.querySelector('#emu-rev')?.disabled",
            timeout=20.0,
        )
        bs_ok = False
        bc_ok = False
        bc_clear_ok = False
        if demo_ttd_ok:
            ch.evaluate("document.querySelector('#emu-rev')?.click()")
            bs_ok = wait_js(
                "(document.querySelector('#emu-status')?.textContent || '').includes('153/154')",
                timeout=10.0,
            )
            ch.evaluate("document.querySelector('#emu-bp').value = '0x100c'")
            ch.evaluate("document.querySelector('#emu-rev-cont')?.click()")
            bc_ok = wait_js(
                "(document.querySelector('#emu-status')?.textContent || '').includes('reverse_breakpoint') && "
                "(document.querySelector('#emu-status')?.textContent || '').includes('0x100c')",
                timeout=10.0,
            )
            ch.evaluate("document.querySelector('#emu-bp').value = ''")
            ch.evaluate("document.querySelector('#emu-rev-cont')?.click()")
            bc_clear_ok = wait_js(
                "(document.querySelector('#emu-status')?.textContent || '').includes('reverse_start') && "
                "(document.querySelector('#emu-status')?.textContent || '').includes('0/154')",
                timeout=10.0,
            )
        ch.evaluate(
            "(() => { const t = document.querySelector('#emu-ttd'); t.checked = false; "
            "document.querySelector('#emu-bp').value = ''; })()"
        )
        s.chk("chrome", "emu_ttd_reverse_step_and_continue", demo_ttd_ok and bs_ok and bc_ok and bc_clear_ok, f"demo={demo_ttd_ok} bs={bs_ok} bc={bc_ok} clear={bc_clear_ok}")

        ch.evaluate("document.querySelector('[data-view-tab=\"player\"]')?.click()")
        ch.evaluate(
            "(() => { const s = document.querySelector('#vm-kernel-select'); "
            "const opt = [...s.options].find(o => o.value.includes('demo-gui-aarch64')); "
            "if (opt) { s.value = opt.value; s.dispatchEvent(new Event('change')); } })()"
        )
        wait_js("(document.querySelector('#vm-kernel-label')?.textContent || '').includes('demo-gui-aarch64')", timeout=15.0)
        ch.evaluate("document.querySelector('#vm-res').value = '320x240'")
        ch.evaluate("document.querySelector('#vm-raw').checked = true")
        ch.evaluate("document.querySelector('#vm-boot')?.click()")
        banner_ok = wait_js("(document.querySelector('#player-terminal')?.textContent || '').includes('GONDELI_GUI_DEMO_OK')", timeout=30.0)
        s.chk("chrome", "display_demo_gui_banner", banner_ok)
        canvas_ok = wait_js(
            "(() => { const c = document.querySelector('#player-canvas'); "
            "if (!c || c.width < 64) return false; "
            "const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; "
            "let nz = 0; for (let i = 0; i < d.length; i += 64) { if (d[i] || d[i+1] || d[i+2]) nz++; } "
            "return nz > 20; })()",
            timeout=60.0,
        )
        pstatus = str(ch.evaluate("document.querySelector('#player-status')?.textContent || ''"))
        s.chk("chrome", "display_canvas_nonblack", canvas_ok, pstatus)

        ch.evaluate(
            "(() => { const t = document.querySelector('#player-terminal'); "
            "t.focus(); t.dispatchEvent(new KeyboardEvent('keydown', { key: 'Z', bubbles: true })); })()"
        )
        echo_ok = wait_js("(document.querySelector('#player-terminal')?.textContent || '').includes('Z')", timeout=15.0)
        s.chk("chrome", "display_serial_echo", echo_ok)

        if screenshot is not None:
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            screenshot.write_bytes(ch.screenshot_png())

        # Built-in zero-dependency Browser VM demo (RISC-V64 Console + Color Bars).
        ch.evaluate(
            "(() => { const s = document.querySelector('#vm-kernel-select'); "
            "s.value = 'builtin:riscv64-demo'; s.dispatchEvent(new Event('change')); })()"
        )
        wait_js("(document.querySelector('#vm-kernel-label')?.textContent || '').includes('RISC-V64')", timeout=15.0)
        ch.evaluate("document.querySelector('#vm-boot')?.click()")
        bi_banner = wait_js("(document.querySelector('#player-terminal')?.textContent || '').includes('GONDELI_BUILTIN_RISCV64_OK')", timeout=20.0)
        bi_canvas = wait_js(
            "(() => { const c = document.querySelector('#player-canvas'); "
            "if (!c || c.width < 64) return false; "
            "const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; "
            "let nz = 0; for (let i = 0; i < d.length; i += 64) { if (d[i] || d[i+1] || d[i+2]) nz++; } "
            "return nz > 200; })()",
            timeout=20.0,
        )
        ch.evaluate(
            "(() => { const t = document.querySelector('#player-terminal'); "
            "t.focus(); t.dispatchEvent(new KeyboardEvent('keydown', { key: 'Q', bubbles: true })); })()"
        )
        bi_echo = wait_js("(document.querySelector('#player-terminal')?.textContent || '').includes('echo> Q')", timeout=15.0)
        s.chk("chrome", "display_builtin_riscv64_demo", bi_banner and bi_canvas and bi_echo, f"b={bi_banner} c={bi_canvas} e={bi_echo}")

        ch.drain_events(0.2)
        s.chk("chrome", "zero_console_errors", len(ch.console_errors) == 0, "; ".join(ch.console_errors[:4]))
        s.chk("chrome", "zero_page_errors", len(ch.page_errors) == 0, "; ".join(ch.page_errors[:4]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gondeli v2 browser E2E suite (HTTP + Node V8 + Chrome).")
    ap.add_argument("--gndli-bin", type=Path, required=True, help="Path to compiled gndli binary.")
    ap.add_argument("--wasm", type=Path, required=True, help="Path to gndli_web.wasm.")
    ap.add_argument("--isa-dir", type=Path, required=True, help="Directory containing .gisa v3 files (v2 read-only compat).")
    ap.add_argument("--kernels-dir", type=Path, required=True, help="Directory containing demo-gui-*.bin.")
    ap.add_argument("--skip-chrome", action="store_true", help="Skip headless Chrome phase.")
    ap.add_argument("--require-chrome", action="store_true", help="Fail if google-chrome is absent.")
    ap.add_argument("--chrome-bin", type=str, default=None, help="Override Chrome binary path.")
    ap.add_argument("--screenshot", type=Path, default=None, help="Optional PNG screenshot output (outside repo).")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
    args = ap.parse_args(argv)

    gndli = args.gndli_bin.expanduser().resolve()
    wasm = args.wasm.expanduser().resolve()
    isa_src = args.isa_dir.expanduser().resolve()
    kernels_src = args.kernels_dir.expanduser().resolve()
    web_dir = REPO_ROOT / "crates" / "gndli-web" / "web"
    corpus_elf = REPO_ROOT / "eval" / "corpus_out" / "gcc" / "O2" / "01_control_flow.elf"
    for label, p in (("gndli", gndli), ("wasm", wasm), ("isa-dir", isa_src), ("kernels-dir", kernels_src)):
        if not p.exists():
            raise SystemExit(f"[test_browser_e2e] missing {label}: {p}")

    screenshot = args.screenshot.expanduser().resolve() if args.screenshot else None
    if screenshot is not None and (screenshot == REPO_ROOT or REPO_ROOT in screenshot.parents):
        raise SystemExit(f"[test_browser_e2e] refusing to write screenshot inside repo: {screenshot}")

    node_bin = shutil.which("node")
    if not node_bin:
        raise SystemExit("[test_browser_e2e] node not found in PATH")

    suite = Suite()
    with tempfile.TemporaryDirectory(prefix="gndli-browser-e2e-") as td:
        work = Path(td)
        staged_isa_dir = work / "isa"
        staged_isa = stage_isa_dir(isa_src, staged_isa_dir)
        fib_elf, golden = compile_fib(work)

        proc, host, port = start_web([
            str(gndli), "web", "--bind", "127.0.0.1:0",
            "--static-dir", str(web_dir), "--wasm", str(wasm),
            "--isa-dir", str(staged_isa_dir), "--kernels-dir", str(kernels_src),
            "--json",
        ])
        try:
            test_http(suite, host, port, wasm, staged_isa, gndli, web_dir, kernels_src)
            test_node(suite, node_bin, web_dir, wasm, staged_isa, corpus_elf, fib_elf, golden, kernels_src, work)
            if not args.skip_chrome:
                chrome_bin = find_chrome(args.chrome_bin)
                if not chrome_bin:
                    suite.chk("chrome", "chrome_available", not args.require_chrome, "google-chrome not found")
                else:
                    test_chrome(suite, chrome_bin, host, port, corpus_elf, fib_elf, golden, screenshot)
        finally:
            stop_proc(proc)

    rep = suite.summary()
    print(json.dumps(rep, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0 if rep["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
