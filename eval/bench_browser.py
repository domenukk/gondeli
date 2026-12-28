#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Browser WebAssembly benchmark for Gondeli v2 (`gndli_web.wasm`).

Measures in Node.js (V8) and optionally real headless Chrome (`--chrome`, via
the zero-dependency CDP WebSocket client in `eval/cdp_client.py`):
  - `gndli_web.wasm` raw & gzipped (level 6 / 9) byte size
  - external import count (strictly asserted `== 0`) and export count
  - cold `WebAssembly.Module` + `WebAssembly.Instance` + `gndli_web_init` latency
  - `.gisa` v3 (with v2 read-only compat) load latency for `x86:LE:64:default`, `AARCH64:LE:64:v8A`,
    `ARM:LE:32:v8`, and `RISCV:LE:64:default` (raw/gzipped size + `hot_isa`)
  - lift / disasm / decompile (C11 + Rust) latency on `01_control_flow.elf`
  - Tier-0 vs Wasm-in-Wasm JIT MIPS on `fib`, `crc32`, and `tea` with bit-exact
    stdout parity (higher MIPS and higher `jit_over_tier0` speedup are better;
    lower latency ms and smaller byte sizes are better).
"""

from __future__ import annotations

import argparse
import functools
import gzip
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from cdp_client import ChromeSession, find_chrome

ISA_TARGETS: tuple[tuple[str, str], ...] = (
    ("x86_64", "x86_LE_64_default"),
    ("aarch64", "AARCH64_LE_64_v8A"),
    ("arm", "ARM_LE_32_v8"),
    ("riscv64", "RISCV_LE_64_default"),
)

BENCH_C_COMMON = r"""/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include <stdint.h>
void bench_main(void) __attribute__((noreturn, used));
static inline void sys_write1(const char *p, uint64_t n) {
    register uint64_t rax __asm__("rax") = 1;
    register uint64_t rdi __asm__("rdi") = 1;
    register const char *rsi __asm__("rsi") = p;
    register uint64_t rdx __asm__("rdx") = n;
    __asm__ volatile("syscall" : "+r"(rax) : "r"(rdi), "r"(rsi), "r"(rdx) : "rcx", "r11", "memory");
}
static inline void __attribute__((noreturn)) sys_exit0(void) {
    register uint64_t rax __asm__("rax") = 60;
    register uint64_t rdi __asm__("rdi") = 0;
    __asm__ volatile("syscall" : "+r"(rax) : "r"(rdi) : "rcx", "r11", "memory");
    for (;;) {}
}
static void emit_hex(uint64_t v) {
    static const char H[] = "0123456789abcdef";
    char buf[17];
    for (int i = 0; i < 16; i++) buf[15 - i] = H[(v >> (i * 4)) & 0xf];
    buf[16] = '\n';
    sys_write1(buf, 17);
}
__asm__(".text\n.globl _start\n_start:\n xor %rbp, %rbp\n and $-16, %rsp\n call bench_main\n");
"""

WORKLOAD_BODIES: dict[str, str] = {
    "fib": r"""
static uint64_t run_workload(uint64_t iters) {
    uint64_t acc = 0;
    for (uint64_t r = 0; r < iters; r++) {
        uint64_t a = 0, b = 1;
        for (uint32_t i = 0; i < 40; i++) {
            uint64_t c = a + b;
            a = b;
            b = c;
        }
        acc ^= a + r;
    }
    return acc;
}
void bench_main(void) { emit_hex(run_workload(ITERS)); sys_exit0(); }
""",
    "crc32": r"""
static uint64_t run_workload(uint64_t iters) {
    uint32_t crc = 0xffffffffu;
    uint32_t state = 0x12345678u;
    for (uint64_t i = 0; i < iters; i++) {
        state = state * 1664525u + 1013904223u;
        crc ^= (state >> 24);
        for (uint32_t b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return (uint64_t)(~crc);
}
void bench_main(void) { emit_hex(run_workload(ITERS)); sys_exit0(); }
""",
    "tea": r"""
static uint64_t run_workload(uint64_t iters) {
    uint32_t v0 = 0x01234567u, v1 = 0x89abcdefu;
    const uint32_t k0 = 0xa56babcdU, k1 = 0x00000000U, k2 = 0xffffffffU, k3 = 0xabcdef01U;
    uint64_t acc = 0;
    for (uint64_t b = 0; b < iters; b++) {
        uint32_t sum = 0;
        for (uint32_t r = 0; r < 32; r++) {
            sum += 0x9e3779b9u;
            v0 += ((v1 << 4) + k0) ^ (v1 + sum) ^ ((v1 >> 5) + k1);
            v1 += ((v0 << 4) + k2) ^ (v0 + sum) ^ ((v0 >> 5) + k3);
        }
        acc ^= ((uint64_t)v0 << 32) | v1;
    }
    return acc;
}
void bench_main(void) { emit_hex(run_workload(ITERS)); sys_exit0(); }
""",
}

DEFAULT_ITERS: dict[str, int] = {"fib": 4000, "crc32": 6000, "tea": 1200}

SHARED_RUNNER_JS = r"""
function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] ?? 0;
}

export async function runBrowserBench({
  GondeliWasm,
  WasmJitRunner,
  runTier0WithDelta,
  wasmBytes,
  isaBlobs,
  corpusElf,
  workloads,
  runs,
  maxInsns,
}) {
  const coldCompileSamples = [];
  const coldInstSamples = [];
  let mod = null;
  let wasm = null;
  for (let i = 0; i < runs; i++) {
    const tc0 = performance.now();
    const m = await WebAssembly.compile(wasmBytes);
    const tc1 = performance.now();
    const inst = await WebAssembly.instantiate(m, {});
    const client = GondeliWasm.fromInstance(inst);
    const ti1 = performance.now();
    coldCompileSamples.push(tc1 - tc0);
    coldInstSamples.push(ti1 - tc1);
    mod = m;
    wasm = client;
  }
  const coldCompileMs = median(coldCompileSamples);
  const imports = WebAssembly.Module.imports(mod).map((i) => `${i.module}.${i.name}`);
  const exportsList = WebAssembly.Module.exports(mod).map((e) => `${e.name}:${e.kind}`);

  const isaRows = [];
  for (const [arch, filename, bytes] of isaBlobs) {
    const samples = [];
    let hotIsa = null;
    let langId = '';
    for (let i = 0; i < runs; i++) {
      const t0 = performance.now();
      const res = wasm.loadIsa(bytes);
      samples.push(performance.now() - t0);
      hotIsa = Boolean(res.hot_isa);
      langId = String(res.language_id || arch);
    }
    isaRows.push({
      arch,
      filename,
      language_id: langId,
      raw_bytes: bytes.byteLength,
      load_ms: median(samples),
      hot_isa: hotIsa,
    });
  }

  let analysis = null;
  const x86Entry = isaBlobs.find(([arch]) => arch === 'x86_64');
  if (x86Entry) {
    wasm.loadIsa(x86Entry[2]);
    if (corpusElf) {
      const loadS = [], disS = [], decCS = [], decRS = [];
      let mainName = 'main';
      for (let i = 0; i < runs; i++) {
        const tl = performance.now();
        wasm.loadBinary(corpusElf);
        loadS.push(performance.now() - tl);
        if (i === 0) {
          const fns = wasm.dispatch('list_functions', { limit: 200 }).items || [];
          const mf = fns.find((f) => f.name === 'main') || fns[0];
          if (mf) mainName = mf.name;
        }
        const td = performance.now();
        wasm.dispatch('disasm', { func: mainName, count: 64 });
        disS.push(performance.now() - td);
        const tc = performance.now();
        wasm.dispatch('decompile', { func: mainName, format: 'c' });
        decCS.push(performance.now() - tc);
        const tr = performance.now();
        wasm.dispatch('decompile', { func: mainName, format: 'rs' });
        decRS.push(performance.now() - tr);
      }
      analysis = {
        func: mainName,
        load_binary_ms: median(loadS),
        disasm_ms: median(disS),
        decompile_c_ms: median(decCS),
        decompile_rs_ms: median(decRS),
      };
    }
  }

  const emuRows = [];
  if (x86Entry && workloads.length > 0) {
    wasm.loadIsa(x86Entry[2]);
    for (const [name, elfBytes, golden] of workloads) {
      wasm.loadBinary(elfBytes);
      const t0Ms = [], t0Mips = [], jitMs = [], jitMips = [];
      let t0Insns = 0, jitInsns = 0, jitBlocks = 0;
      let t0Out = '', jitOut = '', t0Exit = '', jitExit = '';
      for (let i = 0; i < runs; i++) {
        const r0 = runTier0WithDelta(wasm, { reset: true, max_insns: maxInsns }, 0);
        t0Ms.push(r0.jit.elapsedMs);
        t0Mips.push(r0.jit.mips);
        t0Insns = r0.jit.insns;
        t0Out = String(r0.stdout || '');
        t0Exit = String(r0.exit || '');

        const runner = new WasmJitRunner(wasm);
        runner.reset();
        const rj = await runner.runUser({ reset: true, max_insns: maxInsns }, 2);
        jitMs.push(rj.jit.elapsedMs);
        jitMips.push(rj.jit.mips);
        jitInsns = rj.jit.insns;
        jitBlocks = rj.jit.compiledBlocks;
        jitOut = String(rj.stdout || '');
        jitExit = String(rj.exit || '');
      }
      const mT0 = median(t0Mips);
      const mJit = median(jitMips);
      const parityOk = t0Out.trim() === golden && jitOut.trim() === golden;
      emuRows.push({
        workload: name,
        golden,
        tier0_stdout: t0Out.trim(),
        jit_stdout: jitOut.trim(),
        parity_ok: parityOk,
        tier0_exit: t0Exit,
        jit_exit: jitExit,
        tier0_insns: t0Insns,
        jit_insns: jitInsns,
        tier0_ms: median(t0Ms),
        jit_ms: median(jitMs),
        tier0_mips: mT0,
        jit_mips: mJit,
        jit_blocks: jitBlocks,
        jit_over_tier0_speedup: mT0 > 0 ? mJit / mT0 : 0,
      });
    }
  }

  return {
    imports,
    imports_count: imports.length,
    exports_count: exportsList.length,
    version: wasm ? wasm.version : '',
    cold_compile_ms: coldCompileMs,
    cold_init_ms: median(coldInstSamples),
    isa: isaRows,
    analysis,
    emu: emuRows,
  };
}
"""


def compile_workloads(work: Path, scale: float) -> list[tuple[str, Path, str]]:
    cc = shutil.which("x86_64-linux-musl-gcc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("missing x86_64-linux-musl-gcc / gcc for benchmark workloads")
    built: list[tuple[str, Path, str]] = []
    for name, body in WORKLOAD_BODIES.items():
        iters = max(1, int(round(DEFAULT_ITERS[name] * scale)))
        src = work / f"{name}.c"
        elf = work / f"{name}.elf"
        src.write_text(BENCH_C_COMMON + body, encoding="utf-8")
        res = subprocess.run(
            [
                cc, "-O2", "-static", "-nostdlib", "-ffreestanding",
                "-fno-stack-protector", "-fno-pie", "-no-pie",
                "-Wl,--build-id=none", "-Wall", "-Wextra", "-Werror",
                f"-DITERS={iters}ULL", str(src), "-o", str(elf),
            ],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"compile {name} failed:\n{res.stderr}")
        run_nat = subprocess.run([str(elf)], capture_output=True, text=True, timeout=10.0, check=True)
        built.append((name, elf, run_nat.stdout.strip()))
    return built


def find_isa_files(isa_dir: Path | None) -> list[tuple[str, Path]]:
    if isa_dir is None or not isa_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for arch, stem in ISA_TARGETS:
        for pat in (f"{stem}.gisa", f"{stem}__*.gisa", f"{stem}*.gisa"):
            matches = sorted(isa_dir.glob(pat))
            if matches:
                found.append((arch, matches[0]))
                break
    return found


def gzip_size(data: bytes, level: int) -> int:
    return len(gzip.compress(data, compresslevel=level, mtime=0))


def run_node_bench(
    node_bin: str,
    web_dir: Path,
    wasm_path: Path,
    isa_files: list[tuple[str, Path]],
    corpus_elf: Path | None,
    workloads: list[tuple[str, Path, str]],
    runs: int,
    max_insns: int,
    work: Path,
) -> dict[str, Any]:
    (work / "shared.mjs").write_text(SHARED_RUNNER_JS, encoding="utf-8")
    cfg = {
        "wasm_js": (web_dir / "wasm.js").as_uri(),
        "wasm_jit_js": (web_dir / "wasm_jit.js").as_uri(),
        "wasm_path": str(wasm_path),
        "isa_files": [[a, str(p)] for a, p in isa_files],
        "corpus_elf": str(corpus_elf) if corpus_elf and corpus_elf.is_file() else None,
        "workloads": [[n, str(p), g] for n, p, g in workloads],
        "runs": runs,
        "max_insns": max_insns,
    }
    cfg_path = work / "node_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    driver = work / "node_bench.mjs"
    driver.write_text(
        r"""import fs from 'node:fs';
import path from 'node:path';
import { runBrowserBench } from './shared.mjs';

const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const { GondeliWasm } = await import(cfg.wasm_js);
const { WasmJitRunner, runTier0WithDelta } = await import(cfg.wasm_jit_js);
const wasmBytes = new Uint8Array(fs.readFileSync(cfg.wasm_path));
const isaBlobs = cfg.isa_files.map(([a, p]) => [a, path.basename(p), new Uint8Array(fs.readFileSync(p))]);
const corpusElf = cfg.corpus_elf ? new Uint8Array(fs.readFileSync(cfg.corpus_elf)) : null;
const workloads = cfg.workloads.map(([n, p, g]) => [n, new Uint8Array(fs.readFileSync(p)), g]);
const res = await runBrowserBench({
  GondeliWasm, WasmJitRunner, runTier0WithDelta,
  wasmBytes, isaBlobs, corpusElf, workloads,
  runs: cfg.runs, maxInsns: cfg.max_insns,
});
console.log(JSON.stringify({ runtime: 'node-v8', ...res, version: process.version }));
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node_bin, str(driver), str(cfg_path)], capture_output=True, text=True, timeout=300.0, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"node bench failed:\n{proc.stderr[-1500:]}")
    return dict(json.loads(proc.stdout))


class _StrictHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".gisa": "application/octet-stream",
    }

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; img-src 'self' data:",
        )
        super().end_headers()

    def log_message(self, _fmt: str, *_args: object) -> None:
        return


def run_chrome_bench(
    chrome_bin: str,
    web_dir: Path,
    wasm_path: Path,
    isa_files: list[tuple[str, Path]],
    corpus_elf: Path | None,
    workloads: list[tuple[str, Path, str]],
    runs: int,
    max_insns: int,
    work: Path,
) -> dict[str, Any]:
    srv_dir = work / "chrome_root"
    shutil.copytree(web_dir, srv_dir)
    shutil.copy2(wasm_path, srv_dir / "gndli_web.wasm")
    (srv_dir / "shared.mjs").write_text(SHARED_RUNNER_JS, encoding="utf-8")
    isa_meta = []
    for arch, p in isa_files:
        dst = srv_dir / f"isa_{arch}.gisa"
        shutil.copy2(p, dst)
        isa_meta.append([arch, p.name, dst.name])
    corpus_name = None
    if corpus_elf and corpus_elf.is_file():
        shutil.copy2(corpus_elf, srv_dir / "corpus.elf")
        corpus_name = "corpus.elf"
    wl_meta = []
    for name, p, golden in workloads:
        dst = srv_dir / f"wl_{name}.elf"
        shutil.copy2(p, dst)
        wl_meta.append([name, dst.name, golden])
    (srv_dir / "bench_cfg.json").write_text(
        json.dumps({"isa": isa_meta, "corpus": corpus_name, "workloads": wl_meta, "runs": runs, "maxInsns": max_insns}),
        encoding="utf-8",
    )
    (srv_dir / "bench.js").write_text(
        r"""import { GondeliWasm } from './wasm.js';
import { WasmJitRunner, runTier0WithDelta } from './wasm_jit.js';
import { runBrowserBench } from './shared.mjs';

async function fetchU8(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
  return new Uint8Array(await r.arrayBuffer());
}

window.__benchPromise = (async () => {
  const cfg = await (await fetch('./bench_cfg.json')).json();
  const wasmBytes = await fetchU8('./gndli_web.wasm');
  const isaBlobs = [];
  for (const [arch, origName, url] of cfg.isa) {
    isaBlobs.push([arch, origName, await fetchU8('./' + url)]);
  }
  const corpusElf = cfg.corpus ? await fetchU8('./' + cfg.corpus) : null;
  const workloads = [];
  for (const [name, url, golden] of cfg.workloads) {
    workloads.push([name, await fetchU8('./' + url), golden]);
  }
  return await runBrowserBench({
    GondeliWasm, WasmJitRunner, runTier0WithDelta,
    wasmBytes, isaBlobs, corpusElf, workloads,
    runs: cfg.runs, maxInsns: cfg.maxInsns,
  });
})();
""",
        encoding="utf-8",
    )
    (srv_dir / "bench.html").write_text(
        '<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,"><title>Bench</title><script type="module" src="./bench.js"></script>\n',
        encoding="utf-8",
    )
    handler = functools.partial(_StrictHandler, directory=str(srv_dir))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        with ChromeSession(chrome_bin, initial_url="about:blank", timeout=180.0) as ch:
            ch.navigate(f"http://127.0.0.1:{port}/bench.html", wait_load=True, timeout=30.0)
            res = ch.evaluate("window.__benchPromise", await_promise=True, timeout=180.0)
            ch.drain_events(0.1)
            return {
                "runtime": "chrome-headless",
                "chrome_version": ch.version,
                "console_errors": ch.console_errors,
                "page_errors": ch.page_errors,
                **dict(res),
            }
    finally:
        httpd.shutdown()
        httpd.server_close()


def print_report(label: str, rep: dict[str, Any]) -> None:
    ver = rep.get("chrome_version") or rep.get("version") or ""
    print(f"\n=== {label} ({ver}) ===")
    print(
        f"  imports={rep['imports_count']} exports={rep['exports_count']} "
        f"cold_compile={rep['cold_compile_ms']:.1f} ms cold_init={rep['cold_init_ms']:.1f} ms (lower is better)"
    )
    for row in rep.get("isa", []):
        print(
            f"  isa {row['arch']:<8} {row['filename']:<28} raw={row['raw_bytes']/1024:7.1f} KiB "
            f"load={row['load_ms']:6.1f} ms hot_isa={row['hot_isa']}"
        )
    an = rep.get("analysis")
    if an:
        print(
            f"  analysis ({an['func']}): load={an['load_binary_ms']:.1f} ms "
            f"disasm={an['disasm_ms']:.1f} ms dec_c={an['decompile_c_ms']:.1f} ms "
            f"dec_rs={an['decompile_rs_ms']:.1f} ms (lower is better)"
        )
    if rep.get("emu"):
        print("  emu (higher MIPS & speedup are better):")
        for r in rep["emu"]:
            print(
                f"    {r['workload']:<8} insns={r['tier0_insns']:>9d} "
                f"t0={r['tier0_mips']:6.2f} MIPS ({r['tier0_ms']:6.1f} ms)  "
                f"jit={r['jit_mips']:6.2f} MIPS ({r['jit_ms']:6.1f} ms, {r['jit_blocks']} blk)  "
                f"speedup={r['jit_over_tier0_speedup']:5.2f}x  parity={'OK' if r['parity_ok'] else 'FAIL'}"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark gndli_web.wasm in Node.js V8 and headless Chrome.")
    ap.add_argument("--wasm", type=Path, required=True, help="Path to gndli_web.wasm.")
    ap.add_argument("--isa-cache-dir", type=Path, default=None, help="Directory holding pre-built .gisa v3 files (v2 read-only compat).")
    ap.add_argument("--runs", type=int, default=3, help="Timed runs per measurement (default: 3).")
    ap.add_argument("--scale", type=float, default=1.0, help="Workload iteration scale factor.")
    ap.add_argument("--max-insns", type=int, default=50_000_000, help="Per-workload max instruction budget.")
    ap.add_argument("--chrome", action="store_true", help="Also run in headless Chrome via CDP.")
    ap.add_argument("--chrome-bin", type=str, default=None, help="Override Chrome binary path.")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
    args = ap.parse_args(argv)

    wasm_path = args.wasm.expanduser().resolve()
    if not wasm_path.is_file():
        raise SystemExit(f"[bench_browser] missing wasm: {wasm_path}")
    node_bin = shutil.which("node")
    if not node_bin:
        raise SystemExit("[bench_browser] node not found in PATH")

    wasm_bytes = wasm_path.read_bytes()
    sizes = {
        "raw_bytes": len(wasm_bytes),
        "raw_mib": round(len(wasm_bytes) / (1024 * 1024), 3),
        "gzip6_bytes": gzip_size(wasm_bytes, 6),
        "gzip6_mib": round(gzip_size(wasm_bytes, 6) / (1024 * 1024), 3),
        "gzip9_bytes": gzip_size(wasm_bytes, 9),
        "gzip9_mib": round(gzip_size(wasm_bytes, 9) / (1024 * 1024), 3),
    }
    print(
        f"[bench_browser] {wasm_path.name}: raw={sizes['raw_mib']:.3f} MiB ({sizes['raw_bytes']} B), "
        f"gzip6={sizes['gzip6_mib']:.3f} MiB, gzip9={sizes['gzip9_mib']:.3f} MiB"
    )

    isa_files = find_isa_files(args.isa_cache_dir)
    corpus_elf = REPO_ROOT / "eval" / "corpus_out" / "gcc" / "O2" / "01_control_flow.elf"
    web_dir = REPO_ROOT / "crates" / "gndli-web" / "web"

    with tempfile.TemporaryDirectory(prefix="gndli-bench-browser-") as td:
        work = Path(td)
        workloads = compile_workloads(work, args.scale)
        node_rep = run_node_bench(
            node_bin, web_dir, wasm_path, isa_files, corpus_elf, workloads, args.runs, args.max_insns, work
        )
        print_report("Node.js V8", node_rep)

        ok = node_rep["imports_count"] == 0 and all(r["parity_ok"] for r in node_rep["emu"])
        chrome_rep = None
        if args.chrome:
            chrome_bin = find_chrome(args.chrome_bin)
            if not chrome_bin:
                raise SystemExit("[bench_browser] --chrome requested but google-chrome not found")
            chrome_rep = run_chrome_bench(
                chrome_bin, web_dir, wasm_path, isa_files, corpus_elf, workloads, args.runs, args.max_insns, work
            )
            print_report("Headless Chrome", chrome_rep)
            ok = ok and chrome_rep["imports_count"] == 0
            ok = ok and all(r["parity_ok"] for r in chrome_rep["emu"])
            ok = ok and not chrome_rep["console_errors"] and not chrome_rep["page_errors"]

    out = {
        "ratio_conventions": {
            "latency_ms": "lower is better",
            "mips": "higher is better",
            "jit_over_tier0_speedup": "jit_mips / tier0_mips (higher is better; > 1.0x faster than Tier-0)",
        },
        "wasm": sizes,
        "node": node_rep,
        "chrome": chrome_rep,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
