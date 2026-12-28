#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Full-world, cluster, multi-server, CLI/Python/MCP, and headless Chrome E2E suite.

Suites (select via `--only rust,cli,python,mcp,chrome`):
  - `rust`: compiles and runs the embedded offline Rust harness in `eval/world_e2e_rust.py`
    (2/4-core shared-RAM SMP + heterogeneous cluster, cross-core SMC invalidation,
    pause-1-core / `stop_world` / `step_chip_isolated` / `step_world`, per-core & per-cluster
    snapshots, `client <-> sw_a <-> router <-> sw_b <-> server` L3 routing, `NetLinkProfile`
    latency/drop/partition toggle, `NullModemLink` UART cross-connect, `WorldDmaLink` through
    `SharedIommu` + `SharedFabricFirewall` + auto-wired taint, `WorldSnapshot` wire round-trip
    + tamper + `WorldTtdSession` reverse-seek, and multi-process `WorldPeerBridge` loopback).
  - `cli`: `gndli world status`, `run` (`--quanta`, `--save-snapshot`, `--load-snapshot`),
    `inspect-snapshot`, `--secure` rejection on `serve`, and live `gndli world serve` REST
    API (status, start/stop/step/step-chip/pause/resume/link-profile, snapshot/restore/blob/
    import, bearer auth, `Host`/`Origin`/CORS/`OPTIONS 204`, `/gndli-config.json`).
  - `python`: live `gndli.World` ctypes bindings (`from_spec` JSON+TOML, lifecycle, pause/
    resume, step, link profile, full/machine/cluster/chip snapshots, wire round-trip).
  - `mcp`: live MCP v2 `world` composite tool via `gndli serve mcp` (`tools/list`, `load_spec`,
    `status`, `stop`, `start`, `step_world`, `step_chip`, `pause_chip`, `resume_chip`,
    `set_link_profile`, `snapshot`, `restore`, `list_snapshots`, `destroy`).
  - `chrome`: headless Chrome E2E of the WebUI `World` tab against BOTH `gndli web` (Local
    Wasm mode) AND `gndli world serve` (Remote Server mode): preset load, SVG topology check,
    Start/Stop/Step single core, Pause/Resume core, Snapshot/Restore World, link Partition
    toggle, zero console/page errors, zero horizontal scrollbar on `.topbar` at 1280px, and
    optional screenshots (strictly outside the git repo).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from cdp_client import ChromeSession, find_chrome
from world_e2e_rust import run_rust_world_e2e

# Clean-room RV64 counter loop: addi a0,a0,1; sd a0,0(a1); j -8 (with a1 = 0x8001_0000).
# For Chrome/CLI/Python/MCP specs, `addi a0, a0, 1; j -4` runs safely without storing to x0.
RV64_SAFE_LOOP_HEX = "130515006ff0dfff"

CLIENT_SWITCH_SERVER_SPEC: dict[str, Any] = {
    "quantum_ps": 1_000_000,
    "stopped": True,
    "machines": [
        {
            "name": "client",
            "board": "riscv64_virt",
            "ram_size": 16 * 1024 * 1024,
            "virtio_net": True,
            "virtio_net_mac": [2, 0, 0, 0, 0, 1],
        },
        {
            "name": "server",
            "board": "riscv64_virt",
            "ram_size": 16 * 1024 * 1024,
            "virtio_net": True,
            "virtio_net_mac": [2, 0, 0, 0, 0, 2],
        },
    ],
    "switches": [{"name": "sw0"}],
    "net_links": [
        {
            "switch": "sw0",
            "port": 0,
            "endpoint": {"MachineVirtioNet": {"machine": "client", "chip": 0, "mmio_base": 0x10004000}},
            "profile": {"latency_ps": 0, "drop_bps": 0, "corrupt_bps": 0, "partitioned": False},
        },
        {
            "switch": "sw0",
            "port": 1,
            "endpoint": {"MachineVirtioNet": {"machine": "server", "chip": 0, "mmio_base": 0x10004000}},
            "profile": {"latency_ps": 0, "drop_bps": 0, "corrupt_bps": 0, "partitioned": False},
        },
    ],
}

SMP_2CORE_SPEC: dict[str, Any] = {
    "quantum_ps": 1_000_000,
    "stopped": True,
    "machines": [
        {
            "name": "smp0",
            "chips": [
                {"id": 0, "name": "cpu0", "isa": "RISCV:LE:64:default", "pc": 0x80000000},
                {"id": 1, "name": "cpu1", "isa": "RISCV:LE:64:default", "pc": 0x80000000},
            ],
            "shared_ram": [{"name": "dram", "size": 16 * 1024 * 1024}],
            "clusters": [
                {
                    "name": "cluster0",
                    "kind": "homogeneous_smp",
                    "chips": [0, 1],
                    "shared_ram": [{"name": "dram", "base": 0x80000000}],
                }
            ],
        }
    ],
}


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
        self.results.append(CheckResult(suite, name, bool(ok), str(detail)[:280]))

    def summary(self) -> dict[str, Any]:
        failed = [asdict(r) for r in self.results if not r.ok]
        return {
            "total": len(self.results),
            "pass": len(self.results) - len(failed),
            "fail": len(failed),
            "failures": failed,
        }


def stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def start_json_server(cmd: list[str], *, label: str) -> tuple[subprocess.Popen[bytes], dict[str, Any]]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    ln = proc.stdout.readline().decode("utf-8", errors="replace").strip()
    if not ln:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        stop_proc(proc)
        raise RuntimeError(f"{label} failed to start: {err[:400]}")
    return proc, dict(json.loads(ln))


def http_req(
    method: str,
    url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, resp.read()
    except urllib.error.HTTPError as err:
        hdrs = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        return int(err.code), hdrs, err.read()


def http_raw(host: str, port: int, req: bytes) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection((host, port), timeout=5.0) as sk:
        sk.settimeout(5.0)
        sk.sendall(req)
        buf = bytearray()
        while len(buf) < 4 * 1024 * 1024:
            try:
                chunk = sk.recv(16384)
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


def test_cli(
    s: Suite,
    gndli: Path,
    sleigh_dir: Path,
    cache_dir: Path,
    work: Path,
) -> None:
    spec_path = work / "net_world.json"
    spec_path.write_text(json.dumps(CLIENT_SWITCH_SERVER_SPEC, indent=2), encoding="utf-8")
    snap_path = work / "world.snap"
    sc = ["--sleigh-dir", str(sleigh_dir), "--cache", str(cache_dir)]

    st = subprocess.run(
        [str(gndli), "world", "status", str(spec_path), *sc, "--json"],
        capture_output=True, text=True, timeout=60.0, check=False,
    )
    st_ok = st.returncode == 0
    if st_ok:
        js = json.loads(st.stdout)
        status_obj = js.get("status", js)
        st_ok = len(status_obj.get("machines", [])) == 2 and len(status_obj.get("switches", [])) == 1
    s.chk("cli", "world_status", st_ok, f"rc={st.returncode} {st.stderr[:160]}")

    rn = subprocess.run(
        [str(gndli), "world", "run", str(spec_path), "--quanta", "0", "--save-snapshot", str(snap_path), *sc, "--json"],
        capture_output=True, text=True, timeout=60.0, check=False,
    )
    s.chk(
        "cli",
        "world_run_save_snapshot",
        rn.returncode == 0 and snap_path.is_file() and snap_path.stat().st_size > 32,
        f"rc={rn.returncode} size={snap_path.stat().st_size if snap_path.is_file() else 0} {rn.stderr[:160]}",
    )

    insp = subprocess.run(
        [str(gndli), "world", "inspect-snapshot", str(snap_path), "--json"],
        capture_output=True, text=True, timeout=30.0, check=False,
    )
    insp_ok = insp.returncode == 0
    if insp_ok:
        ij = json.loads(insp.stdout)
        insp_ok = "bytes" in ij or "machines" in ij or "blake3" in ij
    s.chk("cli", "world_inspect_snapshot", insp_ok, f"rc={insp.returncode} {insp.stderr[:160]}")

    rn2 = subprocess.run(
        [str(gndli), "world", "run", str(spec_path), "--quanta", "0", "--load-snapshot", str(snap_path), *sc, "--json"],
        capture_output=True, text=True, timeout=60.0, check=False,
    )
    s.chk("cli", "world_run_load_snapshot", rn2.returncode == 0, f"rc={rn2.returncode} {rn2.stderr[:160]}")

    sec = subprocess.run(
        [str(gndli), "world", "serve", str(spec_path), "--bind", "127.0.0.1:0", "--secure", "--json"],
        capture_output=True, text=True, timeout=15.0, check=False,
    )
    s.chk("cli", "world_serve_secure_rejected", sec.returncode != 0, f"rc={sec.returncode}")

    token = "w8-test-token-42"
    proc, info = start_json_server(
        [
            str(gndli), "world", "serve", str(spec_path),
            "--bind", "127.0.0.1:0", "--token", token,
            *sc, "--json",
        ],
        label="gndli world serve",
    )
    try:
        host, ps = str(info["bind"]).rsplit(":", 1)
        port = int(ps)
        base = f"http://{host}:{port}"
        auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        s.chk("cli", "world_serve_startup_json", "world_api" in info and host == "127.0.0.1", str(info)[:180])

        c_unauth, _, _ = http_req("GET", f"{base}/api/world/status")
        s.chk("cli", "world_serve_auth_401", c_unauth == 401, f"code={c_unauth}")

        c_badhost, _, _ = http_raw(host, port, b"GET /api/world/status HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")
        s.chk("cli", "world_serve_host_403", c_badhost in {400, 403}, f"code={c_badhost}")

        c_opt, h_opt, _ = http_req("OPTIONS", f"{base}/api/world/status", headers={"Origin": "http://127.0.0.1:9999"})
        s.chk(
            "cli",
            "world_serve_cors_options",
            c_opt == 204 and h_opt.get("access-control-allow-origin") == "http://127.0.0.1:9999",
            f"code={c_opt} acao={h_opt.get('access-control-allow-origin')}",
        )

        c_badorig, _, _ = http_req("GET", f"{base}/api/world/status", headers={"Origin": "http://evil.example", **auth})
        s.chk("cli", "world_serve_origin_403", c_badorig == 403, f"code={c_badorig}")

        c_st, _, b_st = http_req("GET", f"{base}/api/world/status", headers=auth)
        st_data = json.loads(b_st) if c_st == 200 else {}
        s.chk("cli", "world_serve_get_status", c_st == 200 and st_data.get("ok") is True and st_data.get("status", {}).get("stopped") is True, f"code={c_st}")

        loop_bin = bytes.fromhex(RV64_SAFE_LOOP_HEX)
        c_ld, _, _ = http_req(
            "POST",
            f"{base}/api/world/load-chip-image?machine=client&chip=0&load_addr=0x80000000",
            body=loop_bin,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
        )
        s.chk("cli", "world_serve_load_chip_image", c_ld == 200, f"code={c_ld}")

        c_sp, _, b_sp = http_req(
            "POST", f"{base}/api/world/snapshot", body=b'{"name":"s1"}', headers=auth
        )
        c_blob, _, blob = http_req("GET", f"{base}/api/world/snapshot-blob?name=s1", headers={"Authorization": f"Bearer {token}"})
        s.chk("cli", "world_serve_snapshot_blob", c_sp == 200 and c_blob == 200 and len(blob) > 32, f"sp={c_sp} blob={c_blob} len={len(blob)}")

        c_step, _, b_step = http_req(
            "POST", f"{base}/api/world/step-chip", body=b'{"machine":"client","chip":0,"insns":4}', headers=auth
        )
        ic_after = 0
        if c_step == 200:
            for m in json.loads(b_step).get("status", {}).get("machines", []):
                if m.get("name") == "client":
                    ic_after = m["chips"][0]["icount"]
        s.chk("cli", "world_serve_step_chip", c_step == 200 and ic_after == 4, f"code={c_step} ic={ic_after}")

        c_p, _, b_p = http_req("POST", f"{base}/api/world/pause-chip", body=b'{"machine":"client","chip":0}', headers=auth)
        c_r, _, _ = http_req("POST", f"{base}/api/world/resume-chip", body=b'{"machine":"client","chip":0}', headers=auth)
        c_lp, _, _ = http_req("POST", f"{base}/api/world/link-profile", body=b'{"switch":"sw0","port":0,"partitioned":true}', headers=auth)
        c_imp, _, _ = http_req(
            "POST",
            f"{base}/api/world/snapshot-import?name=s2&restore=true",
            body=blob,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
        )
        c_st2, _, b_st2 = http_req("GET", f"{base}/api/world/status", headers=auth)
        ic_restored = -1
        if c_st2 == 200:
            for m in json.loads(b_st2).get("status", {}).get("machines", []):
                if m.get("name") == "client":
                    ic_restored = m["chips"][0]["icount"]
        s.chk(
            "cli",
            "world_serve_ctrl_and_import_restore",
            c_p == 200 and c_r == 200 and c_lp == 200 and c_imp == 200 and ic_restored == 0,
            f"p={c_p} r={c_r} lp={c_lp} imp={c_imp} ic={ic_restored}",
        )
    finally:
        stop_proc(proc)


def test_python(s: Suite, ffi_lib: Path, sleigh_dir: Path, cache_dir: Path) -> None:
    script = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import gndli
spec = json.loads(sys.argv[2])
sleigh_dir, cache_dir = sys.argv[3], sys.argv[4]
checks = []
def chk(n, ok, d=""): checks.append({"name": n, "ok": bool(ok), "detail": str(d)[:240]})
with gndli.World.from_spec(spec, sleigh_dir=sleigh_dir, cache_dir=cache_dir) as w:
    st0 = w.status()
    chk("from_spec_status", st0["stopped"] is True and len(st0["machines"]) == 1 and len(st0["machines"][0]["chips"]) == 2, f"stopped={st0['stopped']}")
    chk("is_stopped_true", w.is_stopped() is True)
    w.start()
    chk("start_clears_stopped", w.is_stopped() is False)
    w.stop()
    w.pause_chip("smp0", 1)
    st1 = w.status()
    states = {c["id"]: c["state"] for c in st1["machines"][0]["chips"]}
    chk("pause_chip_state", states.get(1) == "paused", str(states))
    w.resume_chip("smp0", 1)
    w.pause_cluster("smp0", "cluster0")
    w.resume_cluster("smp0", "cluster0")
    with w.snapshot() as snap, w.snapshot_machine("smp0") as ms, w.snapshot_cluster("smp0", "cluster0") as cs, w.snapshot_chip("smp0", 0) as ks:
        raw = snap.to_bytes()
        chk("snapshot_to_bytes", len(raw) > 32, f"len={len(raw)}")
        w.pause_chip("smp0", 0)
        with gndli.WorldSnapshot.from_bytes(raw) as snap2:
            w.restore(snap2)
        st2 = w.status()
        states2 = {c["id"]: c["state"] for c in st2["machines"][0]["chips"]}
        chk("snapshot_wire_restore", states2.get(0) != "paused", str(states2))
        w.restore_chip("smp0", 0, ks)
        w.restore_cluster("smp0", "cluster0", cs)
        w.restore_machine("smp0", ms)
        chk("sub_snapshots_restore", True)
with gndli.World.from_spec("quantum_ps = 500000\\nstopped = true\\n") as wt:
    chk("from_spec_toml", wt.status()["quantum_ps"] == 500000 and wt.is_stopped())
print(json.dumps(checks))
"""
    env = {**os.environ, "GNDLI_FFI_LIB": str(ffi_lib)}
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(REPO_ROOT / "python"), json.dumps(SMP_2CORE_SPEC), str(sleigh_dir), str(cache_dir)],
        env=env, capture_output=True, text=True, timeout=60.0, check=False,
    )
    if proc.returncode != 0:
        s.chk("python", "runner_exit_0", False, (proc.stderr or proc.stdout)[-280:])
        return
    for item in json.loads(proc.stdout):
        s.chk("python", item["name"], item["ok"], item.get("detail", ""))


def test_mcp(s: Suite, gndli: Path, sleigh_dir: Path, cache_dir: Path) -> None:
    proc = subprocess.Popen(
        [str(gndli), "serve", "mcp", "--sleigh-dir", str(sleigh_dir), "--cache", str(cache_dir)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdin and proc.stdout
    req_id = 0

    def rpc(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal req_id
        req_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(msg).encode("utf-8") + b"\n")
        proc.stdin.flush()
        ln = proc.stdout.readline()
        if not ln:
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            raise RuntimeError(f"mcp EOF: {err[:240]}")
        return dict(json.loads(ln))

    def call_world(args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        resp = rpc("tools/call", {"name": "world", "arguments": args})
        if "error" in resp:
            return dict(resp["error"]), True
        res = resp["result"]
        return dict(json.loads(res["content"][0]["text"])), bool(res.get("isError", False))

    try:
        init = rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "w8-e2e", "version": "1"}})
        s.chk("mcp", "initialize", "protocolVersion" in init.get("result", {}))
        tools = [t["name"] for t in rpc("tools/list").get("result", {}).get("tools", [])]
        s.chk("mcp", "v2_has_world_tool", "world" in tools, f"n={len(tools)}")

        ld, err = call_world({
            "action": "load_spec",
            "spec": json.dumps(CLIENT_SWITCH_SERVER_SPEC),
            "sleigh_dir": str(sleigh_dir),
            "cache_dir": str(cache_dir),
        })
        s.chk("mcp", "world_load_spec", not err, str(ld)[:180])
        st, err = call_world({"action": "status"})
        st_obj = st.get("status", st)
        s.chk("mcp", "world_status", not err and len(st_obj.get("machines", [])) == 2, str(st)[:180])
        _, err_p = call_world({"action": "pause_chip", "machine": "client", "chip": 0})
        _, err_r = call_world({"action": "resume_chip", "machine": "client", "chip": 0})
        _, err_lp = call_world({"action": "set_link_profile", "switch": "sw0", "port": 0, "partitioned": True})
        _, err_sn = call_world({"action": "snapshot", "name": "m1"})
        ls, err_ls = call_world({"action": "list_snapshots"})
        _, err_rs = call_world({"action": "restore", "name": "m1"})
        _, err_ds = call_world({"action": "destroy"})
        s.chk(
            "mcp",
            "world_actions_roundtrip",
            not any((err_p, err_r, err_lp, err_sn, err_ls, err_rs, err_ds)) and "m1" in ls.get("world", []),
            f"errs={(err_p, err_r, err_lp, err_sn, err_ls, err_rs, err_ds)}",
        )
    finally:
        if proc.stdin:
            proc.stdin.close()
        stop_proc(proc)


def _run_chrome_world_flow(
    s: Suite,
    prefix: str,
    chrome_bin: str,
    url: str,
    *,
    is_remote: bool,
    screenshot: Path | None,
) -> None:
    with ChromeSession(chrome_bin, initial_url="about:blank", timeout=60.0) as ch:
        ch.navigate(url, wait_load=True, timeout=30.0)

        def wait_js(expr: str, timeout: float = 30.0) -> bool:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if ch.evaluate(f"Boolean({expr})", await_promise=False):
                    return True
                ch.drain_events(0.1)
            return False

        ready = wait_js(
            "document.querySelector('#version-badge')?.textContent !== 'wasm' && "
            "!(document.querySelector('#status-msg')?.textContent || '').includes('Initializing')",
            timeout=30.0,
        )
        s.chk("chrome", f"{prefix}_wasm_ready", ready)

        # Verify no horizontal scrollbar on .topbar at 1280px.
        topbar = ch.evaluate(
            "(() => { const el = document.querySelector('.topbar'); "
            "return el ? { sw: el.scrollWidth, cw: el.clientWidth, ww: window.innerWidth } : null; })()"
        )
        s.chk(
            "chrome",
            f"{prefix}_topbar_no_hscroll_1280",
            isinstance(topbar, dict) and topbar["sw"] <= topbar["cw"],
            str(topbar),
        )

        ch.evaluate("document.querySelector('[data-view-tab=\"world\"]')?.click()")
        wait_js("Boolean(document.querySelector('#world-canvas-stage'))", timeout=10.0)

        if not is_remote:
            ch.evaluate(
                "(() => { const sel = document.querySelector('#world-preset-select'); "
                "sel.value = 'client-switch-server'; sel.dispatchEvent(new Event('change')); "
                "document.querySelector('#world-preset-load')?.click(); })()"
            )
            loaded = wait_js(
                "document.querySelectorAll('#world-canvas-stage svg [data-world-node^=\"chip:\"]').length >= 2",
                timeout=30.0,
            )
            s.chk("chrome", f"{prefix}_preset_svg_loaded", loaded)
        else:
            # Remote server must auto-detect via /gndli-config.json (world_api: true) with no manual fallback.
            loaded = wait_js(
                "document.querySelectorAll('#world-canvas-stage svg [data-world-node^=\"chip:\"]').length >= 2 && "
                "(document.querySelector('#world-mode-remote')?.getAttribute('aria-pressed') === 'true') && "
                "(document.querySelector('#world-remote-connect')?.textContent?.trim() === 'Disconnect')",
                timeout=20.0,
            )
            detail = ""
            if not loaded:
                diag = ch.evaluate(
                    "(() => ({ "
                    "chips: document.querySelectorAll('#world-canvas-stage svg [data-world-node^=\"chip:\"]').length, "
                    "remotePressed: document.querySelector('#world-mode-remote')?.getAttribute('aria-pressed'), "
                    "btn: document.querySelector('#world-remote-connect')?.textContent?.trim(), "
                    "status: document.querySelector('#status-msg')?.textContent?.trim() "
                    "}))()"
                )
                detail = str(diag)
            s.chk("chrome", f"{prefix}_remote_svg_loaded", loaded, detail)

        svg_counts = ch.evaluate(
            "(() => ({ "
            "chips: document.querySelectorAll('#world-canvas-stage svg [data-world-node^=\"chip:\"]').length, "
            "switches: document.querySelectorAll('#world-canvas-stage svg [data-world-node^=\"switch:\"]').length, "
            "links: document.querySelectorAll('#world-canvas-stage svg [data-world-link]').length "
            "}))()"
        )
        s.chk(
            "chrome",
            f"{prefix}_svg_topology_counts",
            isinstance(svg_counts, dict) and svg_counts["chips"] >= 2 and svg_counts["switches"] >= 1 and svg_counts["links"] >= 2,
            str(svg_counts),
        )

        # Snapshot & Restore World (run before Start/Stop so chips start cleanly stopped and unhalted).
        pre_time = str(ch.evaluate("document.querySelector('#world-sim-time')?.textContent?.trim() || ''"))
        pre_state = str(ch.evaluate("document.querySelector('#world-state-badge')?.textContent?.trim() || ''"))
        ch.evaluate(
            "(() => { const i = document.querySelector('#world-snap-name'); "
            "i.value = 'e2e-snap'; i.dispatchEvent(new Event('input')); "
            "document.querySelector('#world-snapshot')?.click(); })()"
        )
        snap_ok = wait_js("(document.querySelector('#world-snap-list')?.textContent || '').includes('e2e-snap')", timeout=10.0)
        ch.evaluate(
            "(() => { const q = document.querySelector('#world-step-quanta'); "
            "if (q) { q.value = '1'; q.dispatchEvent(new Event('input')); } "
            "document.querySelector('#world-step')?.click(); })()"
        )
        stepped_diff = wait_js(
            f"(document.querySelector('#world-sim-time')?.textContent?.trim() || '') !== {json.dumps(pre_time)}",
            timeout=10.0,
        )
        post_step_time = str(ch.evaluate("document.querySelector('#world-sim-time')?.textContent?.trim() || ''"))
        ch.evaluate("document.querySelector('#world-restore')?.click()")
        restored_ok = wait_js(
            f"(document.querySelector('#status-msg')?.textContent || '').includes('Restored world snapshot \"e2e-snap\"') && "
            f"(document.querySelector('#world-sim-time')?.textContent?.trim() || '') === {json.dumps(pre_time)} && "
            f"(document.querySelector('#world-state-badge')?.textContent?.trim() || '') === {json.dumps(pre_state)}",
            timeout=10.0,
        )
        restored_time = str(ch.evaluate("document.querySelector('#world-sim-time')?.textContent?.trim() || ''"))
        restored_state = str(ch.evaluate("document.querySelector('#world-state-badge')?.textContent?.trim() || ''"))
        s.chk(
            "chrome",
            f"{prefix}_snapshot_restore",
            snap_ok and stepped_diff and restored_ok and post_step_time != pre_time,
            f"snap={snap_ok} pre={pre_time}/{pre_state} post={post_step_time} restored={restored_time}/{restored_state}",
        )

        # Start / Stop world.
        ch.evaluate("document.querySelector('#world-start')?.click()")
        started = wait_js("(document.querySelector('#world-state-badge')?.textContent || '').toLowerCase().includes('run')", timeout=10.0)
        ch.evaluate("document.querySelector('#world-stop')?.click()")
        stopped = wait_js("(document.querySelector('#world-state-badge')?.textContent || '').toLowerCase().includes('stop')", timeout=10.0)
        s.chk("chrome", f"{prefix}_start_stop", started and stopped, f"started={started} stopped={stopped}")

        # Select a core, Pause/Resume, and Step 1.
        ch.evaluate(
            "document.querySelector('#world-canvas-stage svg [data-world-node^=\"chip:\"]')"
            "?.dispatchEvent(new MouseEvent('click', { bubbles: true }))"
        )
        insp_chip = wait_js("Boolean(document.querySelector('#world-chip-pause'))", timeout=10.0)
        paused_ok = False
        resumed_ok = False
        stepped_ok = False
        if insp_chip:
            ch.evaluate("document.querySelector('#world-chip-pause')?.click()")
            paused_ok = wait_js("(document.querySelector('#world-chip-pause')?.textContent || '').includes('Resume')", timeout=10.0)
            ch.evaluate("document.querySelector('#world-chip-pause')?.click()")
            resumed_ok = wait_js("(document.querySelector('#world-chip-pause')?.textContent || '').includes('Pause')", timeout=10.0)
            ch.evaluate("document.querySelector('#world-chip-step-1')?.click()")
            stepped_ok = wait_js(
                "(document.querySelector('#status-msg')?.textContent || '').includes('Stepped') || "
                "(document.querySelector('#world-inspector')?.textContent || '').includes('0x80000004')",
                timeout=10.0,
            )
        s.chk("chrome", f"{prefix}_core_pause_resume_step", insp_chip and paused_ok and resumed_ok and stepped_ok, f"insp={insp_chip} p={paused_ok} r={resumed_ok}")

        # Select a link and toggle Partition (Cut Wire -> Heal Wire).
        ch.evaluate(
            "document.querySelector('#world-canvas-stage svg [data-world-link]')"
            "?.dispatchEvent(new MouseEvent('click', { bubbles: true }))"
        )
        insp_link = wait_js("Boolean(document.querySelector('#world-link-partition'))", timeout=10.0)
        cut_ok = False
        heal_ok = False
        if insp_link:
            ch.evaluate("document.querySelector('#world-link-partition')?.click()")
            cut_ok = wait_js("(document.querySelector('#world-link-partition')?.textContent || '').includes('Heal')", timeout=10.0)
            if screenshot is not None:
                screenshot.parent.mkdir(parents=True, exist_ok=True)
                screenshot.write_bytes(ch.screenshot_png())
            ch.evaluate("document.querySelector('#world-link-partition')?.click()")
            heal_ok = wait_js("(document.querySelector('#world-link-partition')?.textContent || '').includes('Partition')", timeout=10.0)
        s.chk("chrome", f"{prefix}_link_partition_toggle", insp_link and cut_ok and heal_ok, f"insp={insp_link} cut={cut_ok} heal={heal_ok}")

        ch.drain_events(0.25)
        s.chk("chrome", f"{prefix}_zero_console_errors", len(ch.console_errors) == 0, "; ".join(ch.console_errors[:4]))
        s.chk("chrome", f"{prefix}_zero_page_errors", len(ch.page_errors) == 0, "; ".join(ch.page_errors[:4]))


def stage_isa_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for stem in ("x86_LE_64_default", "AARCH64_LE_64_v8A", "ARM_LE_32_v8", "RISCV_LE_64_default"):
        for pat in (f"{stem}.gisa", f"{stem}__*.gisa", f"{stem}*.gisa"):
            matches = sorted(src_dir.glob(pat))
            if matches:
                shutil.copy2(matches[0], dst_dir / f"{stem}.gisa")
                break


def ensure_outside_repo(path: Path | None, label: str) -> Path | None:
    if path is None:
        return None
    res = path.expanduser().resolve()
    if res == REPO_ROOT or REPO_ROOT in res.parents:
        raise SystemExit(f"[test_world_e2e] refusing to write {label} inside repo: {res}")
    return res


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if p.is_dir():
            return p
        raise SystemExit(f"[test_world_e2e] sleigh dir missing: {p}")
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key, "").strip()
        if raw and Path(raw).expanduser().is_dir():
            return Path(raw).expanduser().resolve()
    raise SystemExit("[test_world_e2e] set --sleigh-dir or GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gondeli v2 full-world E2E suite.")
    ap.add_argument("--gndli-bin", type=Path, required=True)
    ap.add_argument("--wasm", type=Path, required=True)
    ap.add_argument("--ffi-lib", type=Path, required=True)
    ap.add_argument("--isa-dir", type=Path, required=True)
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--only", type=str, default="rust,cli,python,mcp,chrome")
    ap.add_argument("--skip-chrome", action="store_true")
    ap.add_argument("--require-chrome", action="store_true")
    ap.add_argument("--chrome-bin", type=str, default=None)
    ap.add_argument("--screenshot", type=Path, default=None, help="PNG for gndli web World tab (outside repo).")
    ap.add_argument("--screenshot-serve", type=Path, default=None, help="PNG for gndli world serve World tab (outside repo).")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    gndli = args.gndli_bin.expanduser().resolve()
    wasm = args.wasm.expanduser().resolve()
    ffi_lib = args.ffi_lib.expanduser().resolve()
    isa_src = args.isa_dir.expanduser().resolve()
    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
    selected = {x.strip() for x in args.only.split(",") if x.strip()}
    web_dir = REPO_ROOT / "crates" / "gndli-web" / "web"

    screenshot = ensure_outside_repo(args.screenshot, "screenshot")
    screenshot_serve = ensure_outside_repo(args.screenshot_serve, "screenshot-serve")
    for label, p in (("gndli", gndli), ("wasm", wasm), ("ffi-lib", ffi_lib), ("isa-dir", isa_src)):
        if not p.exists():
            raise SystemExit(f"[test_world_e2e] missing {label}: {p}")

    suite = Suite()
    with tempfile.TemporaryDirectory(prefix="gndli-world-e2e-", dir="/tmp") as td:
        work = Path(td)
        target_dir = args.target_dir.expanduser().resolve() if args.target_dir else work / "target"
        staged_isa = work / "isa"
        stage_isa_dir(isa_src, staged_isa)

        if "rust" in selected:
            for item in run_rust_world_e2e(REPO_ROOT, work, sleigh_dir, isa_src, target_dir):
                suite.chk("rust", item["name"], item["ok"], item.get("detail", ""))
        if "cli" in selected:
            test_cli(suite, gndli, sleigh_dir, isa_src, work)
        if "python" in selected:
            test_python(suite, ffi_lib, sleigh_dir, isa_src)
        if "mcp" in selected:
            test_mcp(suite, gndli, sleigh_dir, isa_src)
        if "chrome" in selected and not args.skip_chrome:
            chrome_bin = find_chrome(args.chrome_bin)
            if not chrome_bin:
                suite.chk("chrome", "chrome_available", not args.require_chrome, "google-chrome not found")
            else:
                web_proc, web_info = start_json_server(
                    [
                        str(gndli), "web", "--bind", "127.0.0.1:0",
                        "--static-dir", str(web_dir), "--wasm", str(wasm),
                        "--isa-dir", str(staged_isa), "--json",
                    ],
                    label="gndli web",
                )
                try:
                    _run_chrome_world_flow(
                        suite, "web", chrome_bin, f"http://{web_info['bind']}/",
                        is_remote=False, screenshot=screenshot,
                    )
                finally:
                    stop_proc(web_proc)

                spec_path = work / "serve_world.json"
                spec_path.write_text(json.dumps(CLIENT_SWITCH_SERVER_SPEC), encoding="utf-8")
                srv_proc, srv_info = start_json_server(
                    [
                        str(gndli), "world", "serve", str(spec_path),
                        "--bind", "127.0.0.1:0",
                        "--static-dir", str(web_dir), "--wasm", str(wasm),
                        "--sleigh-dir", str(sleigh_dir), "--cache", str(isa_src),
                        "--json",
                    ],
                    label="gndli world serve (ui)",
                )
                try:
                    # Load safe RV64 loop into both machines so stepping & Start/Stop advance cleanly.
                    loop_bin = bytes.fromhex(RV64_SAFE_LOOP_HEX)
                    for mname in ("client", "server"):
                        http_req(
                            "POST",
                            f"http://{srv_info['bind']}/api/world/load-chip-image?machine={mname}&chip=0&load_addr=0x80000000",
                            body=loop_bin,
                            headers={"Content-Type": "application/octet-stream"},
                        )
                    c_cfg, _, b_cfg = http_req("GET", f"http://{srv_info['bind']}/gndli-config.json")
                    suite.chk(
                        "chrome",
                        "serve_config_world_api_true",
                        c_cfg == 200 and json.loads(b_cfg).get("world_api") is True,
                        f"code={c_cfg}",
                    )
                    _run_chrome_world_flow(
                        suite, "serve", chrome_bin, f"http://{srv_info['bind']}/",
                        is_remote=True, screenshot=screenshot_serve,
                    )
                finally:
                    stop_proc(srv_proc)

    rep = suite.summary()
    print(json.dumps(rep, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0 if rep["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
