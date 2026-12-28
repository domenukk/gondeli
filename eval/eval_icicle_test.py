#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Clean-room adapter for external `icicle-test` ISA conformance vectors.

Fail-closed when `--icicle-dir` / `$ICICLE_TEST_DIR` or `--processors-dir` /
`$GONDELI_SLEIGH_DIR` is unset. Scans `icicle-test` `.ins` and `.toml` vector
files under the supplied directory, runs `gndli-sleigh` `disasm` decode checks
and (optionally) `gndli-emu` `emu_run` semantic checks, and prints pass rates.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ARCH_CONFIG: dict[str, tuple[str, str, bool]] = {
    "x64": ("x86_64", "x86:LE:64:default", False),
    "x86_64": ("x86_64", "x86:LE:64:default", False),
    "x86": ("x86", "x86:LE:32:default", False),
    "aarch64": ("aarch64", "AARCH64:LE:64:v8A", False),
    "arm64": ("aarch64", "AARCH64:LE:64:v8A", False),
    "arm": ("arm", "ARM:LE:32:v8", False),
    "thumb": ("arm", "ARM:LE:32:v8", True),
    "riscv64": ("riscv64", "RISCV:LE:64:default", False),
    "riscv64gc": ("riscv64", "RISCV:LE:64:default", False),
    "riscv32": ("riscv32", "RISCV:LE:32:default", False),
    "riscv32gc": ("riscv32", "RISCV:LE:32:default", False),
    "mips": ("mips", "MIPS:BE:32:default", False),
    "mipsel": ("mipsel", "MIPS:LE:32:default", False),
    "powerpc": ("powerpc", "PowerPC:BE:32:default", False),
    "m68k": ("m68k", "68000:BE:32:default", False),
    "msp430x": ("msp430x", "TI_MSP430X:LE:32:default", False),
}

HEADER_RE = re.compile(
    r"(?:(@skip)\s+)?"
    r"(0x[0-9a-fA-F_]+|\d+)(\|1)?\s*"
    r"\[\s*([0-9a-fA-F\s_]+)\s*\]\s*"
    r"\"((?:[^\"\\]|\\.)*)\""
)
ASSIGN_MEM_RE = re.compile(
    r"^mem\[\s*(0x[0-9a-fA-F_]+|\d+)\s*\](?::[A-Z_]+)?\s*=\s*\[\s*([0-9a-fA-F\s_]*)\s*\]$"
)
ASSIGN_REG_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*(-?0x[0-9a-fA-F_]+|-?\d+)$")


@dataclass
class SemanticVector:
    in_regs: dict[str, str] = field(default_factory=dict)
    in_mem: list[tuple[int, str]] = field(default_factory=list)
    out_regs: dict[str, str] = field(default_factory=dict)
    out_mem: list[tuple[int, str]] = field(default_factory=list)
    neg_out_regs: set[str] = field(default_factory=set)


@dataclass
class TestCase:
    case_id: str
    arch_key: str
    addr: int
    hex_bytes: str
    expected_disasm: str
    skipped: bool = False
    thumb_mode: bool = False
    vectors: list[SemanticVector] = field(default_factory=list)


def resolve_required_dir(explicit: Path | None, env_name: str, flag_name: str) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[eval_icicle_test] error: {flag_name} does not exist: {explicit}")
    val = os.environ.get(env_name, "").strip()
    if not val and env_name == "GONDELI_SLEIGH_DIR":
        val = os.environ.get("GONDELI_GHIDRA_SLA_DIR", "").strip()
    if not val:
        raise SystemExit(f"[eval_icicle_test] error: set {flag_name} or ${env_name} (fail-closed)")
    cand = Path(val)
    if not cand.is_dir():
        raise SystemExit(f"[eval_icicle_test] error: ${env_name} does not exist: {cand}")
    return cand.resolve()


def strip_line_comments(text: str) -> str:
    out: list[str] = []
    for line in text.splitlines():
        in_str = False
        buf: list[str] = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and in_str and i + 1 < len(line):
                buf.append(line[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_str = not in_str
            elif ch == "/" and not in_str and i + 1 < len(line) and line[i + 1] == "/":
                break
            buf.append(ch)
            i += 1
        out.append("".join(buf))
    return "\n".join(out)


def parse_assignments(
    side: str,
    regs: dict[str, str],
    mems: list[tuple[int, str]],
    neg_regs: set[str] | None = None,
) -> bool:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in side:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    for item in parts:
        if not item:
            continue
        mm = ASSIGN_MEM_RE.match(item)
        if mm:
            addr = int(mm.group(1).replace("_", ""), 0)
            hx = re.sub(r"[\s_]+", "", mm.group(2)).lower()
            mems.append((addr, hx))
            continue
        rm = ASSIGN_REG_RE.match(item)
        if rm:
            val = int(rm.group(2).replace("_", ""), 0)
            if val < 0 and neg_regs is not None:
                neg_regs.add(rm.group(1))
            regs[rm.group(1)] = hex(val & ((1 << 128) - 1)) if val < 0 else hex(val)
            continue
        return False
    return True


def parse_vector_stmt(stmt: str) -> SemanticVector | None:
    if "=>" not in stmt:
        return None
    lhs, rhs = stmt.split("=>", 1)
    vec = SemanticVector()
    if not parse_assignments(lhs.strip(), vec.in_regs, vec.in_mem):
        return None
    if not parse_assignments(rhs.strip(), vec.out_regs, vec.out_mem, vec.neg_out_regs):
        return None
    if not vec.out_regs and not vec.out_mem:
        return None
    return vec


def parse_ins_file(path: Path, arch_key: str) -> list[TestCase]:
    text = strip_line_comments(path.read_text(encoding="utf-8", errors="replace"))
    cases: list[TestCase] = []
    pos = 0
    idx = 0
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if text[pos] == "@" and not text.startswith("@skip", pos):
            nl = text.find("\n", pos)
            pos = n if nl < 0 else nl + 1
            continue
        m = HEADER_RE.match(text, pos)
        if not m:
            nl = text.find("\n", pos)
            pos = n if nl < 0 else nl + 1
            continue
        skipped = bool(m.group(1))
        addr = int(m.group(2).replace("_", ""), 0)
        thumb_mode = bool(m.group(3)) or (arch_key == "arm" and (addr & 1) != 0)
        raw_hex = m.group(4).replace("_", "").strip()
        hex_bytes = "".join(tok.zfill(2) if len(tok) == 1 else tok for tok in raw_hex.split()).lower()
        disasm = m.group(5).strip()
        pos = m.end()
        while pos < n and text[pos].isspace():
            pos += 1
        vectors: list[SemanticVector] = []
        if pos < n and text[pos] == "{":
            end = text.find("}", pos + 1)
            if end < 0:
                break
            body = text[pos + 1 : end]
            pos = end + 1
            for stmt in body.split(";"):
                v = parse_vector_stmt(stmt.strip())
                if v is not None:
                    vectors.append(v)
        else:
            semi = text.find(";", pos)
            if semi < 0:
                break
            body = text[pos:semi].strip()
            pos = semi + 1
            if body:
                v = parse_vector_stmt(body)
                if v is not None:
                    vectors.append(v)
        idx += 1
        if len(hex_bytes) >= 2 and len(hex_bytes) % 2 == 0:
            cases.append(TestCase(f"{path.stem}:{idx}", arch_key, addr, hex_bytes, disasm, skipped, thumb_mode, vectors))
    return cases


def parse_toml_file(path: Path) -> list[TestCase]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    cases: list[TestCase] = []
    default_arch = str(raw.get("arch", path.stem)).lower()
    entries = raw.get("test", raw.get("cases", []))
    if not isinstance(entries, list):
        return cases
    for idx, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            continue
        ak = str(entry.get("arch", default_arch)).lower()
        if ak not in ARCH_CONFIG:
            continue
        hx = re.sub(r"[\s_]+", "", str(entry.get("bytes", ""))).lower()
        if not hx or len(hx) % 2 != 0:
            continue
        addr = int(entry.get("addr", 0))
        disasm = str(entry.get("disasm", "")).strip()
        vec = SemanticVector()
        for k, v in dict(entry.get("inputs", {})).items():
            vec.in_regs[str(k)] = hex(int(v, 0) if isinstance(v, str) else int(v))
        for k, v in dict(entry.get("outputs", {})).items():
            iv = int(v, 0) if isinstance(v, str) else int(v)
            if iv < 0:
                vec.neg_out_regs.add(str(k))
            vec.out_regs[str(k)] = hex(iv & ((1 << 128) - 1)) if iv < 0 else hex(iv)
        vecs = [vec] if (vec.out_regs or vec.out_mem) else []
        cases.append(TestCase(f"{path.stem}:{idx}", ak, addr, hx, disasm, bool(entry.get("skip", False)), ak == "thumb", vecs))
    return cases


def discover_cases(icicle_dir: Path) -> dict[str, list[TestCase]]:
    by_arch: dict[str, list[TestCase]] = {}
    search_roots = [icicle_dir / "icicle-test", icicle_dir]
    root = next((r for r in search_roots if r.is_dir()), icicle_dir)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in {"target", ".git"} for part in path.parts):
            continue
        if path.suffix == ".ins":
            ak = path.stem.lower()
            if ak in ARCH_CONFIG:
                by_arch.setdefault(ak, []).extend(parse_ins_file(path, ak))
        elif path.suffix == ".toml" and path.name != "Cargo.toml":
            try:
                parsed = parse_toml_file(path)
            except (OSError, tomllib.TOMLDecodeError):
                continue
            for tc in parsed:
                by_arch.setdefault(tc.arch_key, []).append(tc)
    return by_arch


def norm_mnem(disasm: str) -> str:
    return disasm.strip().split(None, 1)[0].lower() if disasm.strip() else ""


def _run_disasm_group(
    disasm_bin: Path,
    processors_dir: Path,
    cache_file: Path,
    lang: str,
    thumb: bool,
    cases: list[TestCase],
) -> list[dict[str, Any]]:
    if not cases:
        return []
    cmd = [
        str(disasm_bin),
        "--processors-dir",
        str(processors_dir),
        "--lang",
        lang,
        "--cache",
        str(cache_file),
        "--batch-stdin",
    ]
    if thumb:
        cmd.extend(["--ctx", "TMode=1"])
    stdin_lines = [f"0x{(tc.addr & ~1) if thumb else tc.addr:x} {tc.hex_bytes}" for tc in cases]
    proc = subprocess.run(cmd, input="\n".join(stdin_lines) + "\n", capture_output=True, text=True, check=False, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"disasm failed for {lang}: {(proc.stderr or proc.stdout).strip()[:300]}")
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


def run_decode_batch(
    disasm_bin: Path,
    processors_dir: Path,
    cache_dir: Path,
    lang: str,
    thumb: bool,
    cases: list[TestCase],
) -> tuple[int, int, int, int, int, list[str]]:
    cache_file = cache_dir / f"{lang.replace(':', '_')}.gisa"
    normal = [(i, tc) for i, tc in enumerate(cases) if not (thumb or tc.thumb_mode)]
    thumb_cs = [(i, tc) for i, tc in enumerate(cases) if (thumb or tc.thumb_mode)]
    records: list[dict[str, Any]] = [{} for _ in cases]
    norm_recs = _run_disasm_group(
        disasm_bin, processors_dir, cache_file, lang, False, [c for _, c in normal]
    )
    if len(norm_recs) != len(normal):
        raise RuntimeError(
            f"disasm output count mismatch for {lang} (normal): expected {len(normal)}, got {len(norm_recs)}"
        )
    for tc_rec, (i, _) in zip(norm_recs, normal, strict=True):
        records[i] = tc_rec
    thumb_recs = _run_disasm_group(
        disasm_bin, processors_dir, cache_file, lang, True, [c for _, c in thumb_cs]
    )
    if len(thumb_recs) != len(thumb_cs):
        raise RuntimeError(
            f"disasm output count mismatch for {lang} (thumb): expected {len(thumb_cs)}, got {len(thumb_recs)}"
        )
    for tc_rec, (i, _) in zip(thumb_recs, thumb_cs, strict=True):
        records[i] = tc_rec
    ok_decode = 0
    ok_mnem = 0
    inv_total = 0
    inv_rejected = 0
    failures: list[str] = []
    for tc, rec in zip(cases, records):
        want_len = len(tc.hex_bytes) // 2
        want_m = norm_mnem(tc.expected_disasm)
        if want_m == "invalid_instruction":
            inv_total += 1
            if not rec.get("ok"):
                inv_rejected += 1
                ok_decode += 1
                ok_mnem += 1
            elif len(failures) < 15:
                failures.append(f"{tc.case_id} (expected invalid): decoded as {rec.get('mnemonic')} {rec.get('operands')}")
            continue
        got_len = int(rec.get("len") or 0)
        got_delay = int(rec.get("delay_slot") or 0)
        if rec.get("ok") and (got_len == want_len or got_len + got_delay == want_len):
            ok_decode += 1
            got_m = str(rec.get("mnemonic", "")).strip().lower()
            if not want_m or got_m == want_m:
                ok_mnem += 1
        elif len(failures) < 15:
            got_len = rec.get("len")
            err_msg = rec.get("error") or f"len={got_len}!={want_len}"
            failures.append(f"{tc.case_id} ({tc.expected_disasm}): {err_msg}")
    return len(cases), ok_decode, ok_mnem, inv_total, inv_rejected, failures


def _safe_mem_addr(addr: int, nbytes: int, is_32: bool) -> bool:
    limit = 0xFFFF_E000 if is_32 else 0xFFFF_FFFF_FFFF_E000
    return 0 <= addr < limit and addr + max(1, nbytes) <= limit


def _matches_signed_narrow(want_u128: int, got_v: int, is_32: bool) -> bool:
    """Match a 128-bit two's-complement negative literal against a narrower register width."""
    widths = (8, 16, 32) if is_32 else (8, 16, 32, 64)
    for bits in widths:
        mask = (1 << bits) - 1
        sign_ext = (1 << (128 - bits)) - 1
        if (want_u128 >> bits) == sign_ext and got_v == (want_u128 & mask):
            return True
    return False


def run_emu_batch(
    emu_bin: Path,
    processors_dir: Path,
    cache_dir: Path,
    emu_arch: str,
    thumb: bool,
    cases: list[TestCase],
    tmp_dir: Path,
) -> tuple[int, int, list[str]]:
    if emu_arch not in {"x86_64", "aarch64", "arm", "riscv64"}:
        return 0, 0, []
    batch_path = tmp_dir / f"emu_{emu_arch}_{int(thumb)}.jsonl"
    is_32 = emu_arch in {"arm", "x86", "riscv32"}
    jobs: list[tuple[TestCase, SemanticVector]] = []
    lines: list[str] = []
    for tc in cases:
        if norm_mnem(tc.expected_disasm) == "invalid_instruction":
            continue
        for vi, vec in enumerate(tc.vectors):
            base = tc.addr
            if not all(_safe_mem_addr(a, len(h) // 2, is_32) for a, h in vec.in_mem + vec.out_mem):
                continue
            entry = {
                "id": f"{tc.case_id}#{vi}",
                "hex": tc.hex_bytes,
                "base": base,
                "max_insns": 1,
                "regs": vec.in_regs,
                "dump_regs": sorted(vec.out_regs),
                "mem": [{"addr": a, "hex": h} for a, h in vec.in_mem],
                "dump_mem": [{"addr": a, "len": len(h) // 2} for a, h in vec.out_mem],
                "thumb": thumb or tc.thumb_mode,
            }
            jobs.append((tc, vec))
            lines.append(json.dumps(entry))
    if not lines:
        return 0, 0, []
    batch_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        str(emu_bin),
        "--arch",
        emu_arch,
        "--sleigh-dir",
        str(processors_dir),
        "--isa-cache-dir",
        str(cache_dir),
        "--batch",
        str(batch_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"emu_run failed for {emu_arch}: {(proc.stderr or proc.stdout).strip()[:300]}")
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(out_lines) != len(jobs):
        raise RuntimeError(
            f"emu_run output count mismatch for {emu_arch}: expected {len(jobs)}, got {len(out_lines)}"
        )
    passed = 0
    failures: list[str] = []
    for (tc, vec), raw in zip(jobs, out_lines, strict=True):
        rec = json.loads(raw)
        exit_str = str(rec.get("exit", "")).strip()
        exit_ok = exit_str in {"step_limit", "halted"} or exit_str.startswith("breakpoint")
        if not exit_ok:
            if len(failures) < 15:
                failures.append(f"{tc.case_id} ({tc.expected_disasm}): exit={exit_str or 'missing'}")
            continue
        got_regs = {k: int(str(v), 16) for k, v in rec.get("regs", {}).items()}
        raw_mem = rec.get("mem_dumps", rec.get("mem", []))
        got_mem = {int(str(m["addr"]), 16): str(m["hex"]).lower() for m in raw_mem}
        ok = True
        for rk, want_hex in vec.out_regs.items():
            if rk not in got_regs:
                ok = False
                break
            got_v = got_regs[rk]
            want_v = int(want_hex, 16)
            if got_v == want_v:
                continue
            if rk in vec.neg_out_regs and _matches_signed_narrow(want_v, got_v, is_32):
                continue
            ok = False
            break
        if ok:
            for addr, want_hx in vec.out_mem:
                if got_mem.get(addr) != want_hx:
                    ok = False
                    break
        if ok:
            passed += 1
        elif len(failures) < 15:
            failures.append(f"{tc.case_id} ({tc.expected_disasm})")
    return len(jobs), passed, failures


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clean-room adapter for external `icicle-test` ISA vectors.")
    p.add_argument("--icicle-dir", type=Path, default=None, help="Path to `icicle-emu` or `icicle-test` directory.")
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--disasm-bin", type=Path, default=None, help="Path to `gndli-sleigh` `disasm` binary.")
    p.add_argument("--emu-bin", type=Path, default=None, help="Path to `gndli-emu` `emu_run` binary.")
    p.add_argument("--isa-cache-dir", type=Path, default=None)
    p.add_argument("--arches", default="x64,aarch64,arm,riscv64gc", help="Comma-separated arch keys to run.")
    p.add_argument("--limit", type=int, default=0, help="Optional max cases per arch (0 = all).")
    p.add_argument("--decode-only", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any decode or semantic test fails.")
    args = p.parse_args(argv)

    icicle_dir = resolve_required_dir(args.icicle_dir, "ICICLE_TEST_DIR", "--icicle-dir")
    processors_dir = resolve_required_dir(args.processors_dir, "GONDELI_SLEIGH_DIR", "--processors-dir")

    by_arch = discover_cases(icicle_dir)
    if not by_arch:
        raise SystemExit(f"[eval_icicle_test] error: no supported test vectors found under {icicle_dir}")

    want_arches = [a.strip().lower() for a in args.arches.split(",") if a.strip()]
    if not args.disasm_bin or not args.disasm_bin.is_file():
        raise SystemExit("[eval_icicle_test] error: --disasm-bin <path> is required and must exist")
    if not args.decode_only and (not args.emu_bin or not args.emu_bin.is_file()):
        raise SystemExit("[eval_icicle_test] error: --emu-bin <path> is required unless --decode-only is set")

    with tempfile.TemporaryDirectory(prefix="gndli-icicle-", dir="/tmp") as td:
        tmp = Path(td)
        cache_dir = args.isa_cache_dir or (tmp / "isa_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        summary: dict[str, Any] = {"arches": {}, "decode_total": 0, "decode_ok": 0, "sem_total": 0, "sem_ok": 0}
        for ak in want_arches:
            if ak not in ARCH_CONFIG:
                raise SystemExit(f"[eval_icicle_test] error: unsupported arch key `{ak}`")
            raw_cases = [c for c in by_arch.get(ak, []) if not c.skipped]
            if not raw_cases:
                continue
            cases = raw_cases[: args.limit] if args.limit > 0 else raw_cases
            emu_arch, lang, thumb = ARCH_CONFIG[ak]
            dt, do, dm, itot, irej, df = run_decode_batch(args.disasm_bin, processors_dir, cache_dir, lang, thumb, cases)
            st, so, sf = (0, 0, [])
            if not args.decode_only and args.emu_bin:
                st, so, sf = run_emu_batch(args.emu_bin, processors_dir, cache_dir, emu_arch, thumb, cases, tmp)
            summary["decode_total"] += dt
            summary["decode_ok"] += do
            summary["sem_total"] += st
            summary["sem_ok"] += so
            summary["arches"][ak] = {
                "lang": lang,
                "decode_ok": do,
                "decode_mnem_ok": dm,
                "decode_total": dt,
                "invalid_rejected": irej,
                "invalid_total": itot,
                "decode_failures_sample": df,
                "sem_ok": so,
                "sem_total": st,
                "sem_failures_sample": sf,
            }
            inv_note = f" inv_rej={irej}/{itot}" if itot else ""
            print(
                f"[eval_icicle_test] {ak:<10} decode={do}/{dt} (mnem={dm}/{dt}{inv_note}) "
                f"sem={so}/{st}"
            )

        print(
            f"[eval_icicle_test] TOTAL decode={summary['decode_ok']}/{summary['decode_total']} "
            f"sem={summary['sem_ok']}/{summary['sem_total']}"
        )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.strict and (
            summary["decode_ok"] != summary["decode_total"] or summary["sem_ok"] != summary["sem_total"]
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
