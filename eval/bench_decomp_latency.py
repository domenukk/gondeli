#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed decompiler latency benchmark (cold vs cached/warm) vs v1 baseline.

Measures per-binary decompilation wall-clock latency (`--func all --format json`)
across selected corpus ELFs:
  - Cold: no `.gisa` cache (loads `.sla` v4 / `.slaspec` from `--processors-dir`).
  - Cached: pre-populated per-ISA `.gisa` cache inside a fresh temporary directory,
    averaged/medianed over `--runs` invocations (discarding nothing, reporting median).

Compares against immutable v1 anchors (cold `56.14 ms`, cached `23.01 ms`; note lower
latency is better). The default track is explicitly labeled `fresh-subprocess CLI
(--func all)`. Pass `--mcp` (or `--gndli-bin <path/to/gndli>`) to additionally run a
persistent in-process MCP stdio track measuring per-function `warm_first_ms` and
`cached_ms` against v1's in-process MCP anchors (`23.01 ms` warm-first / `0.23 ms`
cached). Fails closed when required inputs are absent.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

V1_COLD_MS = 56.14
V1_CACHED_MS = 23.01
V1_MCP_WARM_FIRST_MS = 23.01
V1_MCP_CACHED_MS = 0.23
CLI_TRACK_LABEL = "fresh-subprocess CLI (--func all)"
MCP_TRACK_LABEL = "persistent in-process MCP stdio (per-function)"
MCP_MAX_BYTES = 1_048_576

CRT_SKIP_NAMES = frozenset(
    {
        "_start",
        "_init",
        "_fini",
        "deregister_tm_clones",
        "register_tm_clones",
        "__do_global_dtors_aux",
        "frame_dummy",
        "__libc_csu_init",
        "__libc_csu_fini",
        "_dl_relocate_static_pie",
        "call_weak_fn",
        "load_gp",
    }
)

ARCH_SPECS: dict[str, tuple[str, str, str | None]] = {
    "x86_64": ("gcc", "x86:LE:64:default", "gcc"),
    "aarch64": ("aarch64-linux-gnu-gcc", "AARCH64:LE:64:v8A", None),
    "arm": ("arm-linux-gnueabihf-gcc", "ARM:LE:32:v8", None),
    "riscv64": ("riscv64-linux-gnu-gcc", "RISCV:LE:64:default", None),
}

CORE10 = {
    "01_control_flow",
    "02_loops",
    "03_switches",
    "04_nested_structs",
    "05_linked_list",
    "09_variadics",
    "10_recursion",
    "12_state_machine",
    "13_cff_obfuscated",
    "14_crypto_crc_tea",
}


@dataclass
class BenchRow:
    key: str
    arch: str
    opt: str
    program: str
    cold_ms: float | None
    cached_runs_ms: list[float]
    cached_median_ms: float | None
    ok: bool
    detail: str = ""


@dataclass
class McpFuncRow:
    key: str
    arch: str
    opt: str
    program: str
    function: str
    warm_first_ms: float | None
    cached_runs_ms: list[float]
    cached_ms: float | None
    ok: bool
    detail: str = ""


def resolve_processors_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[bench_decomp_latency] error: --processors-dir not found: {explicit}")
    env_val = (
        os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
        or os.environ.get("GONDELI_GHIDRA_SLA_DIR", "").strip()
    )
    if not env_val:
        raise SystemExit(
            "[bench_decomp_latency] error: set --processors-dir or $GONDELI_SLEIGH_DIR (fail-closed)"
        )
    cand = Path(env_val)
    if not cand.is_dir():
        raise SystemExit(f"[bench_decomp_latency] error: $GONDELI_SLEIGH_DIR not found: {cand}")
    return cand.resolve()


def discover_binaries(
    corpus_dir: Path, arches: list[str], opts: list[str], selection: str
) -> list[tuple[str, str, str, str, Path]]:
    want = None
    if selection == "core10":
        want = CORE10
    elif selection != "all":
        want = {s.strip() for s in selection.split(",") if s.strip()}
    items: list[tuple[str, str, str, str, Path]] = []
    for arch in arches:
        comp_dir = ARCH_SPECS[arch][0]
        for opt in opts:
            opt_clean = opt.lstrip("-")
            opt_dir = corpus_dir / comp_dir / opt_clean
            if not opt_dir.is_dir():
                continue
            for elf in sorted(opt_dir.glob("*.elf")):
                if elf.name.endswith(".stripped.elf"):
                    continue
                if want is not None and elf.stem not in want:
                    continue
                items.append((f"{arch}__{opt_clean}__{elf.stem}", arch, opt_clean, elf.stem, elf))
    return items


def build_cmd(
    gondeli_bin: Path, elf: Path, arch: str, processors_dir: Path, cache_dir: Path | None
) -> list[str]:
    _, lang, compiler = ARCH_SPECS[arch]
    if gondeli_bin.name == "gndli":
        cmd = [
            str(gondeli_bin),
            "decompile",
            str(elf),
            "--func",
            "all",
            "--format",
            "json",
            "--sleigh-dir",
            str(processors_dir),
        ]
    else:
        cmd = [
            str(gondeli_bin),
            "--binary",
            str(elf),
            "--func",
            "all",
            "--format",
            "json",
            "--processors-dir",
            str(processors_dir),
            "--lang",
            lang,
        ]
        if compiler:
            cmd.extend(["--compiler", compiler])
    if cache_dir is not None:
        cmd.extend(["--cache", str(cache_dir)])
    return cmd


def time_cmd_with_stdout(cmd: list[str], timeout: int) -> tuple[bool, float, str, bytes]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return False, (time.perf_counter() - t0) * 1000.0, f"timeout (>{timeout}s)", b""
    ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()[:2]
        return False, ms, f"rc={proc.returncode}: {' | '.join(err)[:160]}", b""
    return True, ms, "", proc.stdout


def time_cmd(cmd: list[str], timeout: int) -> tuple[bool, float, str]:
    ok, ms, err, _ = time_cmd_with_stdout(cmd, timeout)
    return ok, ms, err


def extract_cli_func_names(raw_stdout: bytes) -> list[str] | None:
    """Extract non-CRT function names from `--func all --format json` output (outside timer)."""
    if not raw_stdout:
        return None
    try:
        payload = json.loads(raw_stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    entries = payload.get("functions") if isinstance(payload.get("functions"), list) else payload.get("items")
    if not isinstance(entries, list):
        return None
    names = [str(e.get("name") or e.get("func")) for e in entries if isinstance(e, dict) and (e.get("name") or e.get("func"))]
    return names or None


def is_crt_or_mapping(name: str) -> bool:
    base = name.split("@", 1)[0]
    if base in CRT_SKIP_NAMES or base.startswith("__gnu_thumb1_case_"):
        return True
    return len(base) >= 2 and base[0] == "$" and base[1] in {"a", "t", "d", "x"} and (len(base) == 2 or base[2] == ".")


class McpStdioClient:
    """Minimal newline-delimited JSON-RPC client for a persistent `gndli mcp` subprocess."""

    def __init__(self, gndli_bin: Path, processors_dir: Path, cache_dir: Path, timeout: int) -> None:
        self.timeout = timeout
        self._id = 0
        self._rx_buf = bytearray()
        self._stderr_file = tempfile.TemporaryFile(prefix="gndli-mcp-err-", dir="/tmp")
        try:
            self.proc = subprocess.Popen(
                [
                    str(gndli_bin),
                    "mcp",
                    "--profile",
                    "full",
                    "--sleigh-dir",
                    str(processors_dir),
                    "--cache",
                    str(cache_dir),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
            )
        except BaseException:
            self._stderr_file.close()
            raise

    def _send(self, payload: dict[str, Any]) -> None:
        if self.proc.stdin is None:
            raise RuntimeError("mcp stdin closed")
        self.proc.stdin.write(json.dumps(payload).encode("utf-8") + b"\n")
        self.proc.stdin.flush()

    def _recv_line(self) -> bytes:
        if self.proc.stdout is None:
            raise RuntimeError("mcp stdout closed")
        # Read strictly via raw `os.read` on the fd so `select.select` never misses buffered bytes.
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + self.timeout
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._rx_buf[: nl + 1])
                del self._rx_buf[: nl + 1]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(f"mcp response timeout (>{self.timeout}s)")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError(f"mcp response timeout (>{self.timeout}s)")
            chunk = os.read(fd, 65536)
            if not chunk:
                self._stderr_file.seek(0)
                err = self._stderr_file.read(2048).decode("utf-8", errors="replace")[:200]
                raise RuntimeError(f"mcp EOF: {err}")
            self._rx_buf.extend(chunk)

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        self._id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        t0 = time.perf_counter()
        self._send(req)
        raw = self._recv_line()
        ms = (time.perf_counter() - t0) * 1000.0
        resp = json.loads(raw.decode("utf-8"))
        if not isinstance(resp, dict) or resp.get("id") != self._id:
            got = resp.get("id") if isinstance(resp, dict) else type(resp).__name__
            raise RuntimeError(f"mcp response id mismatch: expected {self._id}, got {got!r}")
        return resp, ms

    def notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool, float, str]:
        resp, ms = self.rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return {}, True, ms, str(resp["error"])[:160]
        res = resp.get("result", {})
        is_err = bool(res.get("isError", False))
        content = res.get("content") or []
        text = content[0].get("text", "") if content and isinstance(content[0], dict) else ""
        try:
            body = json.loads(text) if text else {}
        except json.JSONDecodeError:
            body = {"raw": text}
        if not isinstance(body, dict):
            body = {"value": body}
        return body, is_err, ms, (text[:160] if is_err else "")

    def close(self) -> None:
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        if self.proc.stdout and not self.proc.stdout.closed:
            self.proc.stdout.close()
        if not self._stderr_file.closed:
            self._stderr_file.close()


def run_mcp_track(
    gndli_bin: Path,
    items: list[tuple[str, str, str, str, Path]],
    arches: list[str],
    processors_dir: Path,
    cache_dir: Path,
    runs: int,
    timeout: int,
    mcp_func: str,
    mcp_format: str,
    cli_funcs_by_key: dict[str, list[str]],
) -> dict[str, Any]:
    """Measure persistent in-process MCP per-function `warm_first_ms` and `cached_ms`."""
    client = McpStdioClient(gndli_bin, processors_dir, cache_dir, timeout)
    fn_rows: list[McpFuncRow] = []
    load_ms_vals: list[float] = []
    bin_ok = 0
    try:
        init_resp, _ = client.rpc(
            "initialize",
            {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "bench_decomp_latency", "version": "1"}},
        )
        if "protocolVersion" not in init_resp.get("result", {}):
            raise RuntimeError(f"mcp initialize failed: {str(init_resp)[:160]}")
        client.notify("notifications/initialized")

        for key, arch, opt, prog, elf in items:
            ld, ld_err, ld_ms, ld_msg = client.tool(
                "load_binary",
                {"path": str(elf), "sleigh_dir": str(processors_dir), "cache_dir": str(cache_dir)},
            )
            if ld_err or ld.get("isa_loaded") is not True:
                fn_rows.append(McpFuncRow(key, arch, opt, prog, "<load_binary>", None, [], None, False, ld_msg or "isa_loaded != true"))
                continue
            load_ms_vals.append(round(ld_ms, 3))

            if mcp_func in {"user", "all"}:
                lf, lf_err, _, lf_msg = client.tool("list_functions", {"limit": 500})
                if lf_err:
                    fn_rows.append(McpFuncRow(key, arch, opt, prog, "<list_functions>", None, [], None, False, lf_msg))
                    continue
                listed = [f for f in lf.get("items", []) if isinstance(f, dict) and f.get("name")]
                listed_names = {str(f["name"]) for f in listed}
                if mcp_func == "all":
                    selectors = [str(f["name"]) for f in listed]
                elif key in cli_funcs_by_key:
                    selectors = [nm for nm in cli_funcs_by_key[key] if nm in listed_names]
                else:
                    selectors = [
                        str(f["name"])
                        for f in listed
                        if not f.get("is_thunk") and not is_crt_or_mapping(str(f["name"]))
                    ]
                if not selectors:
                    selectors = [
                        str(f["name"])
                        for f in listed
                        if not f.get("is_thunk") and not is_crt_or_mapping(str(f["name"]))
                    ]
            else:
                selectors = [mcp_func]

            if not selectors:
                fn_rows.append(McpFuncRow(key, arch, opt, prog, "<none>", None, [], None, False, "no matching functions"))
                continue

            this_bin_ok = True
            for sel in selectors:
                call_args = {
                    "func": sel,
                    "format": mcp_format,
                    "include_source_map": False,
                    "max_bytes": MCP_MAX_BYTES,
                }
                body, is_err, wf_ms, err_msg = client.tool("decompile", call_args)
                if is_err or not body.get("code"):
                    this_bin_ok = False
                    fn_rows.append(McpFuncRow(key, arch, opt, prog, sel, None, [], None, False, f"warm_first: {err_msg or 'empty code'}"))
                    continue
                c_runs: list[float] = []
                row_ok = True
                detail = ""
                for _ in range(runs):
                    cb, c_err, c_ms, c_msg = client.tool("decompile", call_args)
                    if c_err or not cb.get("code"):
                        row_ok = False
                        this_bin_ok = False
                        detail = f"cached: {c_msg or 'empty code'}"
                        break
                    c_runs.append(round(c_ms, 3))
                c_med = round(statistics.median(c_runs), 3) if c_runs else None
                fn_rows.append(McpFuncRow(key, arch, opt, prog, sel, round(wf_ms, 3), c_runs, c_med, row_ok, detail))
            if this_bin_ok:
                bin_ok += 1
    finally:
        client.close()

    ok_fn = [r for r in fn_rows if r.ok]
    wf_vals = [r.warm_first_ms for r in ok_fn if r.warm_first_ms is not None]
    ca_vals = [r.cached_ms for r in ok_fn if r.cached_ms is not None]
    per_arch: dict[str, dict[str, float | int | None]] = {}
    for arch in arches:
        sub = [r for r in ok_fn if r.arch == arch]
        awf = [r.warm_first_ms for r in sub if r.warm_first_ms is not None]
        aca = [r.cached_ms for r in sub if r.cached_ms is not None]
        per_arch[arch] = {
            "n_funcs": len(sub),
            "warm_first_median_ms": round(statistics.median(awf), 3) if awf else None,
            "cached_median_ms": round(statistics.median(aca), 3) if aca else None,
        }
    return {
        "track": MCP_TRACK_LABEL,
        "func_selection": mcp_func,
        "format": mcp_format,
        "ok": len(ok_fn),
        "total": len(fn_rows),
        "binaries_ok": bin_ok,
        "binaries_total": len(items),
        "v1_anchors_ms": {"warm_first": V1_MCP_WARM_FIRST_MS, "cached": V1_MCP_CACHED_MS},
        "load_median_ms": round(statistics.median(load_ms_vals), 3) if load_ms_vals else None,
        "warm_first_median_ms": round(statistics.median(wf_vals), 3) if wf_vals else None,
        "cached_median_ms": round(statistics.median(ca_vals), 3) if ca_vals else None,
        "per_arch": per_arch,
        "rows": [asdict(r) for r in fn_rows],
    }


def main(argv: list[str] | None = None) -> int:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Benchmark Gondeli cold vs cached decompilation latency.")
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--arches", default="x86_64,aarch64,arm,riscv64")
    p.add_argument("--programs", default="core10", help="core10, all, or comma list")
    p.add_argument("--opts", default="-O2")
    p.add_argument("--runs", type=int, default=3, help="Cached trials per binary (default 3)")
    p.add_argument("--skip-cold", action="store_true", help="Skip cold (uncached) measurements")
    p.add_argument("--gondeli-bin", type=Path, required=True)
    p.add_argument("--mcp", action="store_true", help="Also run the persistent in-process MCP stdio per-function track.")
    p.add_argument("--gndli-bin", type=Path, default=None, help="Path to `gndli` CLI binary for the persistent MCP track (implies --mcp).")
    p.add_argument("--mcp-func", default="user", help="MCP function selection: `user` (non-CRT, default), `all`, or a single function name (e.g. `main`).")
    p.add_argument("--mcp-format", choices=("c", "rs"), default="c", help="MCP `decompile` output format (default `c`).")
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=None, help="Directory for `.gisa` ISA cache.")
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)

    processors_dir = resolve_processors_dir(args.processors_dir)
    if not args.gondeli_bin.is_file():
        raise SystemExit(f"[bench_decomp_latency] error: --gondeli-bin not found: {args.gondeli_bin}")
    want_mcp = bool(args.mcp or args.gndli_bin is not None)
    mcp_bin: Path | None = None
    if want_mcp:
        mcp_bin = args.gndli_bin if args.gndli_bin is not None else (args.gondeli_bin if args.gondeli_bin.name == "gndli" else None)
        if mcp_bin is None or not mcp_bin.is_file():
            raise SystemExit(
                "[bench_decomp_latency] error: --mcp requires --gndli-bin <path/to/gndli> "
                "(or --gondeli-bin pointing to `gndli`)"
            )
    if args.runs < 1:
        raise SystemExit("[bench_decomp_latency] error: --runs must be >= 1")
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    for arch in arches:
        if arch not in ARCH_SPECS:
            raise SystemExit(f"[bench_decomp_latency] error: unsupported arch `{arch}`")
    opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    items = discover_binaries(args.corpus_dir, arches, opts, args.programs)
    if not items:
        raise SystemExit("[bench_decomp_latency] error: no matching corpus binaries found")

    rows: list[BenchRow] = []
    cli_funcs_by_key: dict[str, list[str]] = {}
    mcp_report: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="gndli-lat-", dir="/tmp") as td:
        cache_dir = args.cache_dir.expanduser().resolve() if args.cache_dir is not None else Path(td)
        if cache_dir.exists() and not cache_dir.is_dir():
            raise SystemExit(f"[bench_decomp_latency] error: --cache-dir must be a directory: {cache_dir}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Warm per-ISA `.gisa` cache directory once per arch before timing cached trials.
        warmed: set[str] = set()
        for key, arch, opt, prog, elf in items:
            cold_ms: float | None = None
            detail = ""
            ok = True
            if not args.skip_cold:
                ok, ms, err = time_cmd(build_cmd(args.gondeli_bin, elf, arch, processors_dir, None), args.timeout)
                if ok:
                    cold_ms = round(ms, 3)
                else:
                    detail = f"cold: {err}"
            if ok and arch not in warmed:
                wok, _, werr = time_cmd(
                    build_cmd(args.gondeli_bin, elf, arch, processors_dir, cache_dir), args.timeout
                )
                if not wok:
                    ok = False
                    detail = f"cache-warm: {werr}"
                else:
                    warmed.add(arch)
            cached_runs: list[float] = []
            last_stdout = b""
            if ok:
                for _ in range(args.runs):
                    rok, rms, rerr, rout = time_cmd_with_stdout(
                        build_cmd(args.gondeli_bin, elf, arch, processors_dir, cache_dir),
                        args.timeout,
                    )
                    if not rok:
                        ok = False
                        detail = f"cached: {rerr}"
                        break
                    cached_runs.append(round(rms, 3))
                    last_stdout = rout
            if want_mcp and last_stdout:
                parsed_fns = extract_cli_func_names(last_stdout)
                if parsed_fns:
                    cli_funcs_by_key[key] = parsed_fns
            cmed = round(statistics.median(cached_runs), 3) if cached_runs else None
            rows.append(BenchRow(key, arch, opt, prog, cold_ms, cached_runs, cmed, ok, detail))

        if want_mcp and mcp_bin is not None:
            mcp_report = run_mcp_track(
                mcp_bin, items, arches, processors_dir, cache_dir,
                args.runs, args.timeout, args.mcp_func, args.mcp_format, cli_funcs_by_key,
            )

    ok_rows = [r for r in rows if r.ok]
    cold_vals = [r.cold_ms for r in ok_rows if r.cold_ms is not None]
    cached_vals = [r.cached_median_ms for r in ok_rows if r.cached_median_ms is not None]
    cold_med = round(statistics.median(cold_vals), 3) if cold_vals else None
    cached_med = round(statistics.median(cached_vals), 3) if cached_vals else None

    print(
        f"[bench_decomp_latency] track={CLI_TRACK_LABEL} "
        f"ok={len(ok_rows)}/{len(rows)} programs={args.programs} opts={args.opts} runs={args.runs}"
    )
    if cold_med is not None:
        print(f"  cold   median={cold_med:.2f} ms (v1={V1_COLD_MS:.2f} ms, ratio={cold_med / V1_COLD_MS:.3f}x, lower is better)")
    if cached_med is not None:
        print(f"  cached median={cached_med:.2f} ms (v1={V1_CACHED_MS:.2f} ms, ratio={cached_med / V1_CACHED_MS:.3f}x, lower is better)")
    per_arch: dict[str, dict[str, float | int | None]] = {}
    for arch in arches:
        sub = [r for r in ok_rows if r.arch == arch]
        ac = [r.cold_ms for r in sub if r.cold_ms is not None]
        aw = [r.cached_median_ms for r in sub if r.cached_median_ms is not None]
        ac_m = round(statistics.median(ac), 2) if ac else None
        aw_m = round(statistics.median(aw), 2) if aw else None
        per_arch[arch] = {"n": len(sub), "cold_median_ms": ac_m, "cached_median_ms": aw_m}
        print(f"  {arch:8} (n={len(sub):2}): cold={ac_m} ms | cached={aw_m} ms")
    for r in rows:
        if not r.ok:
            print(f"  FAIL {r.key}: {r.detail}")

    mcp_ok = True
    if mcp_report is not None:
        mcp_ok = mcp_report["ok"] == mcp_report["total"] and mcp_report["binaries_ok"] == mcp_report["binaries_total"]
        wf_m = mcp_report["warm_first_median_ms"]
        ca_m = mcp_report["cached_median_ms"]
        ld_m = mcp_report["load_median_ms"]
        print(
            f"[bench_decomp_latency] track={MCP_TRACK_LABEL} "
            f"funcs_ok={mcp_report['ok']}/{mcp_report['total']} "
            f"bins_ok={mcp_report['binaries_ok']}/{mcp_report['binaries_total']} "
            f"func={args.mcp_func} format={args.mcp_format} runs={args.runs}"
        )
        if ld_m is not None:
            print(f"  load_binary median={ld_m:.3f} ms (excluded from per-function timings)")
        if wf_m is not None:
            print(
                f"  warm_first  median={wf_m:.3f} ms "
                f"(v1={V1_MCP_WARM_FIRST_MS:.2f} ms, ratio={wf_m / V1_MCP_WARM_FIRST_MS:.3f}x, lower is better)"
            )
        if ca_m is not None:
            print(
                f"  cached      median={ca_m:.3f} ms "
                f"(v1={V1_MCP_CACHED_MS:.2f} ms, ratio={ca_m / V1_MCP_CACHED_MS:.3f}x, lower is better)"
            )
        for arch in arches:
            pa = mcp_report["per_arch"][arch]
            print(
                f"  {arch:8} (n_funcs={pa['n_funcs']:2}): "
                f"warm_first={pa['warm_first_median_ms']} ms | cached={pa['cached_median_ms']} ms"
            )
        for mr in mcp_report["rows"]:
            if not mr["ok"]:
                print(f"  FAIL mcp {mr['key']}::{mr['function']}: {mr['detail']}")

    if args.json_out:
        payload: dict[str, Any] = {
            "track": CLI_TRACK_LABEL,
            "methodology_note": (
                "Top-level cold/cached metrics measure fresh-subprocess CLI (--func all) wall-clock latency. "
                "v1's 23.01 ms warm-first / 0.23 ms cached MCP anchors are persistent in-process per-function "
                "timings; see `in_process_mcp` (enabled via --mcp / --gndli-bin) for the apples-to-apples track."
            ),
            "ok": len(ok_rows),
            "total": len(rows),
            "v1_anchors_ms": {"cold": V1_COLD_MS, "cached": V1_CACHED_MS},
            "cold_median_ms": cold_med,
            "cached_median_ms": cached_med,
            "per_arch": per_arch,
            "rows": [asdict(r) for r in rows],
        }
        if mcp_report is not None:
            payload["in_process_mcp"] = mcp_report
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if (len(ok_rows) == len(rows) and mcp_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
