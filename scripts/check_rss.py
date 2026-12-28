#!/usr/bin/env python3
"""Run a command and fail if peak RSS exceeds a limit or stray children remain."""

from __future__ import annotations

import argparse
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True


def read_proc_info(pid: int) -> tuple[int, int, int, int, int, str] | None:
    """Return (ppid, pgid, vm_rss_kib, vm_hwm_kib, sid, name) for a Linux PID."""
    status_path = Path(f"/proc/{pid}/status")
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        status = status_path.read_text(encoding="utf-8")
        stat = stat_path.read_text(encoding="utf-8")
    except OSError:
        return None

    # Parse (comm) safely from /proc/<pid>/stat.
    rparen = stat.rfind(")")
    lparen = stat.find("(")
    if lparen == -1 or rparen == -1:
        return None
    name = stat[lparen + 1 : rparen]
    fields = stat[rparen + 2 :].split()
    if len(fields) < 4:
        return None
    try:
        ppid = int(fields[1])
        pgid = int(fields[2])
        sid = int(fields[3])
    except ValueError:
        return None

    vm_rss = 0
    vm_hwm = 0
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_rss = int(parts[1])
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_hwm = int(parts[1])
    return ppid, pgid, vm_rss, vm_hwm, sid, name


def sample_process_group(leader_pid: int) -> tuple[int, int, list[tuple[int, str]]]:
    """Return (sum_rss_kib, max_hwm_kib, live_members) for leader's process group/tree."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0, 0, []

    entries: dict[int, tuple[int, int, int, int, int, str]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return 0, 0, []

    for entry in names:
        if not entry.isdigit():
            continue
        pid = int(entry)
        info = read_proc_info(pid)
        if info is not None:
            entries[pid] = info

    members: set[int] = set()
    for pid, (ppid, pgid, _rss, _hwm, sid, _name) in entries.items():
        if pid == leader_pid or pgid == leader_pid or sid == leader_pid or ppid == leader_pid:
            members.add(pid)

    changed = True
    while changed:
        changed = False
        for pid, (ppid, _pgid, _rss, _hwm, _sid, _name) in entries.items():
            if ppid in members and pid not in members:
                members.add(pid)
                changed = True

    sum_rss = 0
    max_hwm = 0
    live: list[tuple[int, str]] = []
    for pid in sorted(members):
        _ppid, _pgid, rss, hwm, _sid, name = entries[pid]
        sum_rss += rss
        if hwm > max_hwm:
            max_hwm = hwm
        live.append((pid, name))
    return sum_rss, max_hwm, live


def cleanup_strays(leader_pid: int, strays: list[tuple[int, str]]) -> None:
    try:
        os.killpg(leader_pid, signal.SIGTERM)
    except OSError:
        pass
    for pid, _name in strays:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(0.05)
    try:
        os.killpg(leader_pid, signal.SIGKILL)
    except OSError:
        pass
    for pid, _name in strays:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a command and enforce a peak RSS budget (MiB) plus zero stray children."
    )
    parser.add_argument("--max-mb", type=float, default=1024.0, help="Maximum allowed peak RSS in MiB.")
    parser.add_argument("--poll-ms", type=float, default=15.0, help="Polling interval in milliseconds.")
    parser.add_argument(
        "--mode",
        choices=("process", "tree"),
        default="process",
        help=(
            "RSS accounting mode: 'process' (default, matches getrusage/RUSAGE_CHILDREN and "
            "'time -v' — max peak RSS of any single process including all its threads) or "
            "'tree' (also enforces simultaneous sum of VmRSS across the entire process tree)."
        ),
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with `--`).")
    args = parser.parse_args(argv)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[check_rss] error: no command specified", file=sys.stderr)
        return 2

    limit_kib = args.max_mb * 1024.0
    poll_s = max(0.002, args.poll_ms / 1000.0)
    start = time.monotonic()

    try:
        proc = subprocess.Popen(cmd, start_new_session=True)
    except OSError as exc:
        print(f"[check_rss] failed to launch {cmd[0]!r}: {exc}", file=sys.stderr)
        return 127

    max_tree_rss = 0
    max_single_hwm = 0
    try:
        while proc.poll() is None:
            tree_rss, single_hwm, _live = sample_process_group(proc.pid)
            if tree_rss > max_tree_rss:
                max_tree_rss = tree_rss
            if single_hwm > max_single_hwm:
                max_single_hwm = single_hwm
            time.sleep(poll_s)
    finally:
        exit_code = proc.wait()

    # RUSAGE_CHILDREN catches short-lived spikes that finish between polls (KiB on Linux).
    ru_maxrss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":
        ru_maxrss_kib = ru_maxrss / 1024.0
    else:
        ru_maxrss_kib = float(ru_maxrss)

    if args.mode == "tree":
        peak_kib = max(float(max_tree_rss), float(max_single_hwm), ru_maxrss_kib)
    else:
        peak_kib = max(float(max_single_hwm), ru_maxrss_kib)
    elapsed = time.monotonic() - start

    # Brief grace window to let exiting worker processes finish reaping, then verify zero strays.
    time.sleep(0.05)
    _rss, _hwm, strays = sample_process_group(proc.pid)
    strays = [(pid, name) for pid, name in strays if pid != proc.pid]

    print(
        f"[check_rss] mode={args.mode} exit={exit_code} peak_rss={peak_kib / 1024.0:.1f} MiB "
        f"(tree_rss={max_tree_rss / 1024.0:.1f} MiB, single_hwm={max_single_hwm / 1024.0:.1f} MiB, "
        f"rusage={ru_maxrss_kib / 1024.0:.1f} MiB, limit={args.max_mb:.1f} MiB) "
        f"elapsed={elapsed:.2f}s",
        file=sys.stderr,
    )

    if strays:
        desc = ", ".join(f"{pid}({name})" for pid, name in strays)
        print(f"[check_rss] FAILED: stray child processes remained: {desc}", file=sys.stderr)
        cleanup_strays(proc.pid, strays)
        return 1

    if exit_code != 0:
        return exit_code

    if peak_kib > limit_kib:
        print(
            f"[check_rss] FAILED: peak RSS {peak_kib / 1024.0:.1f} MiB exceeded limit {args.max_mb:.1f} MiB",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
