#!/usr/bin/env python3
"""0-agent decompiler evaluation, L0/L1/L2 recompilation, and blind 3-way harness.

Compares Gondeli (`gndli-decomp`) against Ghidra headless and Kuna across
`eval/corpus_out/`, computes objective structural metrics, verifies determinism and
`SourceMap` validity, runs L0/L1/L2 recompilation gates on exported C11 TUs, and
emits Dogbolt-style blind 3-way bundles with a deterministic rubric scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

CORE9_PROGRAMS = [
    "01_control_flow", "02_loops", "03_switches", "04_nested_structs",
    "05_linked_list", "10_recursion", "12_state_machine",
    "13_cff_obfuscated", "14_crypto_crc_tea",
]
CORE10_PROGRAMS = CORE9_PROGRAMS[:5] + ["09_variadics"] + CORE9_PROGRAMS[5:]

ARCH_LANG_MAP = {
    "x86_64": "x86:LE:64:default",
    "aarch64": "AARCH64:LE:64:v8A",
    "arm": "ARM:LE:32:v8",
    "riscv64": "RISCV:LE:64:default",
}

CRT_FUNCTIONS = {
    "_init", "_fini", "_start", "_start_c", "__libc_start_main", "__libc_csu_init",
    "__libc_csu_fini", "__cxa_finalize", "__gmon_start__", "__stack_chk_fail",
    "__do_global_dtors_aux", "__do_global_ctors_aux", "deregister_tm_clones",
    "register_tm_clones", "frame_dummy", "call_weak_fn", "abort", "exit",
}

BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT_RE = re.compile(r"//[^\n]*")
STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')
CHAR_LIT_RE = re.compile(r"'(?:\\.|[^'\\])*'")
GOTO_RE = re.compile(r"\bgoto\b")
BRANCH_KW_RE = re.compile(r"\b(?:if|for|while|case)\b")
BOOL_OP_RE = re.compile(r"&&|\|\||\?")
FOR_RE = re.compile(r"\bfor\s*\(")
WHILE_RE = re.compile(r"\bwhile\s*\(")
SWITCH_RE = re.compile(r"\bswitch\s*\(")
CASE_RE = re.compile(r"\bcase\b")
FIELD_ACCESS_RE = re.compile(r"->|(?<![0-9])[A-Za-z_]\w*\.[A-Za-z_]\w*")
PRINTF_RE = re.compile(r"\b(?:printf|fprintf|sprintf|snprintf|puts)\s*\(")
CAST_RE = re.compile(
    r"\(\s*(?:(?:const|volatile|struct|union|enum|unsigned|signed|long|short)\s+)*"
    r"(?:void|char|short|int|long|float|double|bool|_Bool|size_t|ssize_t|ptrdiff_t|"
    r"uintptr_t|intptr_t|u?int(?:8|16|32|64)_t|u(?:char|short|int|long|longlong)|"
    r"longlong|byte|word|dword|qword|undefined\d*|code|[A-Z][A-Za-z0-9_]*)\s*"
    r"(?:\*\s*(?:const\s*)?)*\)\s*(?=[A-Za-z0-9_(*&~!+-])"
)
ABI_ARTIFACT_RE = re.compile(r"\b(?:in|unaff|extraout)_[A-Za-z0-9_]+\b")
PCODE_OP_RE = re.compile(
    r"\b(?:CONCAT\d+|SUB\d+|ZEXT\d+|SEXT\d+|CARRY\d+|SCARRY\d+|SBORROW\d+|POPCOUNT|"
    r"LZCOUNT|INT_[A-Z]+|PIECE|SUBPIECE)\b"
)
VOID_PTR_DEREF_RE = re.compile(
    r"\*\s*\(\s*(?:const\s+)?void\s*\*|\(\s*(?:const\s+)?void\s*\*\s*\)\s*[^;)\n]*->"
)
UNDEF_TYPE_RE = re.compile(r"\bundefined\d*\b")
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
GHIDRA_WARNING_RE = re.compile(r"/\*\s*WARNING:.*?\*/\s*", re.DOTALL)
GHIDRA_UNRES_RE = re.compile(r"\s*/\*\s*Unresolved local var:.*?\*/\s*", re.DOTALL)
BANNER_COMMENT_RE = re.compile(r"^\s*//.*(?:gondeli|ghidra|kuna|generated|decompiled).*$", re.I)

GHIDRA_EXPORT_JAVA = r"""import ghidra.app.decompiler.*;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public class ExportDecompJson extends GhidraScript {
    private static String esc(String s) {
        if (s == null) return "null";
        StringBuilder sb = new StringBuilder(s.length() + 16).append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"') sb.append("\\\"");
            else if (c == '\\') sb.append("\\\\");
            else if (c == '\b') sb.append("\\b");
            else if (c == '\f') sb.append("\\f");
            else if (c == '\n') sb.append("\\n");
            else if (c == '\r') sb.append("\\r");
            else if (c == '\t') sb.append("\\t");
            else if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
            else sb.append(c);
        }
        return sb.append('"').toString();
    }
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        int timeout = args.length >= 2 ? Integer.parseInt(args[1]) : 30;
        Program prog = currentProgram;
        File out = args[0].endsWith(".json") ? new File(args[0]) : new File(args[0], prog.getName() + ".json");
        if (out.getParentFile() != null) out.getParentFile().mkdirs();
        DecompInterface ifc = new DecompInterface();
        ifc.toggleCCode(true);
        ifc.toggleSyntaxTree(false);
        ifc.setSimplificationStyle("decompile");
        if (!ifc.openProgram(prog)) throw new RuntimeException("openProgram failed");
        List<Function> funcs = new ArrayList<>();
        for (Function f : prog.getFunctionManager().getFunctions(true)) {
            if (!f.isExternal() && !f.isThunk()) funcs.add(f);
        }
        funcs.sort(Comparator.comparing(f -> f.getEntryPoint().getOffset()));
        long t0 = System.nanoTime(), base = prog.getImageBase().getOffset();
        StringBuilder j = new StringBuilder();
        j.append("{\"binary\":").append(esc(prog.getName()))
         .append(",\"language\":").append(esc(prog.getLanguageID().getIdAsString()))
         .append(",\"image_base\":").append(Long.toUnsignedString(base))
         .append(",\"functions\":[");
        for (int i = 0; i < funcs.size(); i++) {
            Function f = funcs.get(i);
            long ft = System.nanoTime();
            DecompileResults r = ifc.decompileFunction(f, timeout, monitor);
            double ms = (System.nanoTime() - ft) / 1_000_000.0;
            String code = (r != null && r.decompileCompleted() && r.getDecompiledFunction() != null)
                ? r.getDecompiledFunction().getC() : null;
            String err = (r == null) ? "null result" : (r.decompileCompleted() ? null : r.getErrorMessage());
            long addr = f.getEntryPoint().getOffset();
            if (i > 0) j.append(',');
            j.append("{\"name\":").append(esc(f.getName()))
             .append(",\"address\":").append(Long.toUnsignedString(addr))
             .append(",\"rva\":").append(Long.toUnsignedString(addr - base))
             .append(",\"size\":").append(f.getBody().getNumAddresses())
             .append(",\"elapsed_ms\":").append(String.format("%.3f", ms))
             .append(",\"code\":").append(esc(code))
             .append(",\"error\":").append(esc(err)).append('}');
        }
        j.append("],\"decompile_total_ms\":").append(String.format("%.3f", (System.nanoTime() - t0) / 1_000_000.0)).append("}\n");
        ifc.dispose();
        try (Writer w = new OutputStreamWriter(new FileOutputStream(out), StandardCharsets.UTF_8)) { w.write(j.toString()); }
    }
}
"""


@dataclass
class FuncMetrics:
    name: str
    address: int
    size: int
    ok: bool
    sloc: int = 0
    raw_lines: int = 0
    goto_count: int = 0
    goto_per_100_loc: float = 0.0
    cyclomatic: int = 0
    cast_count: int = 0
    abi_artifacts: int = 0
    pcode_artifacts: int = 0
    artifact_count: int = 0
    abi_artifact_ratio: float = 0.0
    void_ptr_derefs: int = 0
    undef_types: int = 0
    loop_count: int = 0
    for_count: int = 0
    switch_count: int = 0
    case_count: int = 0
    field_accesses: int = 0
    printf_calls: int = 0
    string_literals: int = 0
    semantic_collapse: bool = False
    elapsed_ms: float | None = None
    rubric_score: float = 0.0
    source_map_valid: bool | None = None
    source_map_spans: int | None = None
    error: str | None = None


@dataclass
class RecompResult:
    binary_key: str
    arch: str
    exported: bool
    l0_syntax: bool
    l0_compile: bool
    l0_f0_accounted: bool
    l1_werror: bool
    l1_link: bool
    l1_link_run: bool
    l2_equiv: bool
    exit_code: int | None = None
    stdout_match: bool | None = None
    detail: str = ""


def strip_c_comments(code: str) -> str:
    return LINE_COMMENT_RE.sub("", BLOCK_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), code))


def strip_c_comments_and_strings(code: str) -> str:
    return CHAR_LIT_RE.sub("''", STRING_LIT_RE.sub('""', strip_c_comments(code)))


def is_user_function(name: str, is_stripped: bool) -> bool:
    if not name or name in CRT_FUNCTIONS:
        return False
    if name.startswith(("_", "__", "deregister_tm", "register_tm", "frame_dummy")):
        return False
    if not is_stripped and (name.startswith("sub_") or name.startswith("FUN_")):
        return False
    return not (name.endswith("@plt") or ".plt" in name)


def compute_rubric_score(m: FuncMetrics) -> float:
    """Deterministic 0-100 readability/cleanliness score (higher is better)."""
    if not m.ok or m.sloc == 0:
        return 0.0
    score = 100.0 - (55.0 if m.semantic_collapse else 0.0)
    score -= min(35.0, m.goto_per_100_loc * 1.4)
    score -= min(25.0, m.abi_artifacts * 4.0)
    score -= min(20.0, m.pcode_artifacts * 3.0)
    score -= min(20.0, m.void_ptr_derefs * 5.0)
    score -= min(12.0, ((m.cast_count * 100.0) / max(1, m.sloc)) * 0.25)
    score -= min(10.0, m.undef_types * 1.0)
    bonus = min(4.0, m.for_count) + min(3.0, m.switch_count * 1.5)
    bonus += (0.5 if m.loop_count > 0 else 0.0) + min(3.0, m.field_accesses * 0.25)
    return round(max(0.0, min(100.0, score + bonus * 0.25)), 2)


def validate_source_map(
    source_map: list[dict[str, Any]], code: str, raw_lines: int, address: int, addr_range: tuple[int, int] | None
) -> bool:
    code_bytes = len(code.encode("utf-8"))
    prev_start = 0
    for sp in source_map:
        bs, be, line = sp.get("byte_start", 0), sp.get("byte_end", 0), sp.get("line", 1)
        sp_addr = parse_addr(sp.get("addr", address))
        if not (0 <= bs <= be <= code_bytes and bs >= prev_start and 1 <= line <= raw_lines + 1):
            return False
        prev_start = bs
        if addr_range and addr_range[1] > addr_range[0] and not (addr_range[0] <= sp_addr <= addr_range[1]):
            return False
    return True


def measure_function(
    name: str,
    address: int,
    size: int,
    code: str | None,
    error: str | None = None,
    elapsed_ms: float | None = None,
    source_map: list[dict[str, Any]] | None = None,
    addr_range: tuple[int, int] | None = None,
) -> FuncMetrics:
    if not code or not code.strip():
        return FuncMetrics(
            name=name, address=address, size=size, ok=False,
            semantic_collapse=size >= 16, elapsed_ms=elapsed_ms, error=error or "empty output",
        )
    raw_lines = len(code.splitlines())
    no_comments = strip_c_comments(code)
    scrubbed = CHAR_LIT_RE.sub("''", STRING_LIT_RE.sub('""', no_comments))
    sloc = sum(1 for ln in scrubbed.splitlines() if ln.strip())
    lo_b, hi_b = scrubbed.find("{"), scrubbed.rfind("}")
    body = scrubbed[lo_b + 1 : hi_b] if 0 <= lo_b < hi_b else ""

    gotos = len(GOTO_RE.findall(body))
    abi = len(ABI_ARTIFACT_RE.findall(body))
    pcode = len(PCODE_OP_RE.findall(body))
    for_c, while_c = len(FOR_RE.findall(body)), len(WHILE_RE.findall(body))
    stmts = [s.strip() for s in body.split(";") if s.strip() not in {"", "{", "}"}]
    trivial = not stmts or (len(stmts) == 1 and re.fullmatch(r"return(?:\s+0+[uUlL]*)?", stmts[0]) is not None)
    sm_valid = validate_source_map(source_map, code, raw_lines, address, addr_range) if source_map is not None else None
    m = FuncMetrics(
        name=name, address=address, size=size, ok=True, sloc=sloc, raw_lines=raw_lines,
        goto_count=gotos, goto_per_100_loc=round((gotos * 100.0) / max(1, sloc), 2),
        cyclomatic=1 + len(BRANCH_KW_RE.findall(body)) + len(BOOL_OP_RE.findall(body)),
        cast_count=len(CAST_RE.findall(body)), abi_artifacts=abi, pcode_artifacts=pcode,
        artifact_count=abi + pcode, abi_artifact_ratio=round(abi / max(1, len(IDENT_RE.findall(body))), 4),
        void_ptr_derefs=len(VOID_PTR_DEREF_RE.findall(body)), undef_types=len(UNDEF_TYPE_RE.findall(scrubbed)),
        loop_count=for_c + while_c, for_count=for_c, switch_count=len(SWITCH_RE.findall(body)),
        case_count=len(CASE_RE.findall(body)), field_accesses=len(FIELD_ACCESS_RE.findall(body)),
        printf_calls=len(PRINTF_RE.findall(body)), string_literals=len(STRING_LIT_RE.findall(no_comments)),
        semantic_collapse=size >= 24 and trivial, elapsed_ms=elapsed_ms,
        source_map_valid=sm_valid, source_map_spans=len(source_map) if source_map is not None else None,
        error=error,
    )
    m.rubric_score = compute_rubric_score(m)
    return m


def parse_addr(val: Any) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return int(val, 16) if val.startswith(("0x", "0X")) else int(val)
    if isinstance(val, dict):
        return int(val.get("offset", 0))
    return 0


def discover_nm_functions(bin_path: Path) -> list[tuple[str, int, int]]:
    """Return sorted (name, addr, size) for defined ELF FUNC symbols."""
    readelf = shutil.which("readelf")
    if readelf:
        proc = subprocess.run([readelf, "-sW", str(bin_path)], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            seen: dict[str, tuple[int, int]] = {}
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) < 8 or not parts[0].endswith(":"):
                    continue
                if parts[3] != "FUNC" or parts[6] in {"UND", "ABS", "COM"}:
                    continue
                name = parts[7].split("@", 1)[0]
                addr = int(parts[1], 16)
                sz = int(parts[2], 16) if parts[2].startswith("0x") else int(parts[2])
                if name and addr != 0 and name not in seen:
                    seen[name] = (addr, sz)
            if seen:
                return sorted((n, a, s) for n, (a, s) in seen.items())
    nm_bin = shutil.which("nm")
    if not nm_bin:
        return []
    proc = subprocess.run([nm_bin, "-n", "--defined-only", "-S", str(bin_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    out: list[tuple[str, int, int]] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[2] in {"T", "t"}:
            out.append((parts[3], int(parts[0], 16), int(parts[1], 16)))
        elif len(parts) == 3 and parts[1] in {"T", "t"}:
            out.append((parts[2], int(parts[0], 16), 0))
    return out


def detect_kuna_specs(explicit: Path | None) -> Path | None:
    if explicit and explicit.is_dir():
        return explicit
    env_val = os.environ.get("KUNA_SPECS")
    if env_val and Path(env_val).is_dir():
        return Path(env_val)
    headless = shutil.which("analyzeHeadless")
    if headless:
        cand = Path(headless).resolve().parent.parent
        if (cand / "Ghidra" / "Processors").is_dir():
            return cand
    return None


def write_cache(cache_dir: Path | None, engine: str, key: str, payload: dict[str, Any]) -> None:
    if cache_dir:
        cf = cache_dir / engine / f"{key}.json"
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_kuna(
    items: list[dict[str, Any]], kuna_specs: Path | None, cache_dir: Path | None, timeout: int
) -> dict[str, dict[str, Any]]:
    kuna_bin = shutil.which("kuna")
    if not kuna_bin or not kuna_specs:
        return {}
    env = {**os.environ, "KUNA_SPECS": str(kuna_specs)}
    results: dict[str, dict[str, Any]] = {}
    for item in items:
        key = item["key"]
        cf = (cache_dir / "kuna" / f"{key}.json") if cache_dir else None
        if cf and cf.is_file():
            results[key] = json.loads(cf.read_text(encoding="utf-8"))
            continue
        cmd = [
            kuna_bin, "decompile-all", str(item["bin_path"]), "--json",
            "--omit", "aliases,line_mappings,variables,types", "--max-fn-seconds", str(timeout),
        ]
        user_names = [nm for nm, _, _ in item["nm_funcs"] if is_user_function(nm, item["stripped"])]
        if user_names:
            cmd.extend(["--functions", ",".join(user_names)])
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=max(30, timeout * 8), check=False)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        payload: dict[str, Any] = {
            "engine": "kuna", "wall_ms": round(wall_ms, 3),
            "returncode": proc.returncode, "functions": [], "error": None,
        }
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                raw = json.loads(proc.stdout)
                payload["functions"] = [
                    {
                        "name": fn.get("name", ""), "address": int(fn.get("address", 0)),
                        "rva": int(fn.get("address", 0)), "size": int(fn.get("size") or 0),
                        "code": fn.get("code"), "error": fn.get("error"), "elapsed_ms": None,
                    }
                    for fn in raw.get("functions", [])
                ]
            except json.JSONDecodeError as exc:
                payload["error"] = f"json decode error: {exc}"
        else:
            payload["error"] = (proc.stderr or proc.stdout).strip()[:400]
        results[key] = payload
        write_cache(cache_dir, "kuna", key, payload)
    return results


def run_ghidra(items: list[dict[str, Any]], cache_dir: Path | None, timeout: int) -> dict[str, dict[str, Any]]:
    headless = shutil.which("analyzeHeadless")
    if not headless:
        return {}
    results: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for item in items:
        cf = (cache_dir / "ghidra" / f"{item['key']}.json") if cache_dir else None
        if cf and cf.is_file():
            results[item["key"]] = json.loads(cf.read_text(encoding="utf-8"))
        else:
            pending.append(item)
    if not pending:
        return results

    # Keep Ghidra project path under /tmp to avoid leading-dot path rejections.
    with tempfile.TemporaryDirectory(prefix="gndli-ghidra-", dir="/tmp") as td:
        tmp = Path(td)
        in_dir, out_dir, proj_dir, script_dir = tmp / "in", tmp / "out", tmp / "proj", tmp / "scripts"
        for d in (in_dir, out_dir, proj_dir, script_dir):
            d.mkdir(parents=True, exist_ok=True)
        (script_dir / "ExportDecompJson.java").write_text(GHIDRA_EXPORT_JAVA, encoding="utf-8")

        cmd = [headless, str(proj_dir), "evalproj"]
        staged_names: dict[str, str] = {}
        for item in pending:
            safe = item["key"].replace("/", "_") + ".elf"
            shutil.copy2(item["bin_path"].resolve(), in_dir / safe)
            staged_names[item["key"]] = safe
            cmd.extend(["-import", str(in_dir / safe)])
        cmd.extend([
            "-scriptPath", str(script_dir),
            "-postScript", "ExportDecompJson.java", str(out_dir), str(timeout),
            "-deleteProject",
        ])
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(120, timeout * len(pending) * 3), check=False)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        for item in pending:
            key = item["key"]
            of = out_dir / f"{staged_names[key]}.json"
            payload: dict[str, Any] = {
                "engine": "ghidra", "wall_ms": round(batch_ms / max(1, len(pending)), 3),
                "batch_wall_ms": round(batch_ms, 3), "batch_size": len(pending),
                "returncode": proc.returncode, "functions": [], "error": None,
            }
            if of.is_file():
                raw = json.loads(of.read_text(encoding="utf-8"))
                payload["decompile_total_ms"] = raw.get("decompile_total_ms")
                payload["image_base"] = raw.get("image_base", 0)
                payload["functions"] = raw.get("functions", [])
                write_cache(cache_dir, "ghidra", key, payload)
            else:
                payload["error"] = (proc.stdout + "\n" + proc.stderr).strip()[-600:]
            results[key] = payload
    return results


def build_gondeli_cmd(
    gondeli_bin: Path, bin_path: Path, arch: str, fmt: str,
    processors_dir: Path | None, cache_sleigh: Path | None, out_dir: Path | None = None,
) -> list[str]:
    cmd = [str(gondeli_bin), "--binary", str(bin_path), "--func", "all", "--format", fmt]
    if processors_dir:
        cmd.extend(["--processors-dir", str(processors_dir)])
    if cache_sleigh:
        cmd.extend(["--cache", str(cache_sleigh)])
    if arch in ARCH_LANG_MAP:
        cmd.extend(["--lang", ARCH_LANG_MAP[arch]])
    if arch == "x86_64":
        cmd.extend(["--compiler", "gcc"])
    if out_dir:
        cmd.extend(["--out", str(out_dir)])
    return cmd


def run_gondeli(
    items: list[dict[str, Any]], gondeli_bin: Path | None, processors_dir: Path | None,
    cache_sleigh: Path | None, cache_dir: Path | None, check_det: bool, timeout: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, bool]]:
    if not gondeli_bin or not gondeli_bin.is_file():
        return {}, {}
    results: dict[str, dict[str, Any]] = {}
    det_map: dict[str, bool] = {}
    for item in items:
        key = item["key"]
        cf = (cache_dir / "gondeli" / f"{key}.json") if cache_dir else None
        if cf and cf.is_file() and not check_det:
            results[key] = json.loads(cf.read_text(encoding="utf-8"))
            continue
        cmd = build_gondeli_cmd(gondeli_bin, item["bin_path"], item["arch"], "json", processors_dir, cache_sleigh)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if check_det and proc.returncode == 0:
            proc2 = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
            det_map[key] = proc2.returncode == 0 and proc.stdout == proc2.stdout
        payload: dict[str, Any] = {
            "engine": "gondeli", "wall_ms": round(wall_ms, 3),
            "returncode": proc.returncode, "functions": [], "error": None,
        }
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                raw = json.loads(proc.stdout.decode("utf-8"))
                fn_list = raw.get("functions", raw if isinstance(raw, list) else [])
                for fn in fn_list:
                    addr = parse_addr(fn.get("address", fn.get("entry", 0)))
                    sm_raw = fn.get("source_map")
                    sm_list = sm_raw.get("spans") if isinstance(sm_raw, dict) else sm_raw
                    payload["functions"].append({
                        "name": fn.get("name", f"sub_{addr:x}"), "address": addr, "rva": addr,
                        "size": int(fn.get("size") or fn.get("byte_len") or 0),
                        "code": fn["c_code"] if "c_code" in fn else fn.get("code"),
                        "rs_code": fn.get("rs_code"), "error": fn.get("error"),
                        "elapsed_ms": fn.get("elapsed_ms"), "source_map": sm_list,
                        "metrics": fn.get("metrics"), "struct_stats": fn.get("struct_stats"),
                    })
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                payload["error"] = f"decode error: {exc}"
        else:
            payload["error"] = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()[-400:]
        results[key] = payload
        write_cache(cache_dir, "gondeli", key, payload)
    return results, det_map


def check_f0_accounting(tu_dir: Path, obj_files: list[Path], nm_bin: str | None) -> tuple[bool, set[str], str]:
    defined: set[str] = set()
    if nm_bin:
        for obj in obj_files:
            p = subprocess.run([nm_bin, "--defined-only", "-g", str(obj)], capture_output=True, text=True, check=False)
            for ln in p.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 3 and parts[1] in {"T", "W"}:
                    defined.add(parts[2])
    f0_file = next(iter(sorted(tu_dir.glob("*accounting*.json"))), None)
    if not f0_file or not f0_file.is_file() or not nm_bin:
        return True, defined, ""
    acct = json.loads(f0_file.read_text(encoding="utf-8"))
    entries = acct.get("entries", acct if isinstance(acct, list) else [])
    missing = [
        ent.get("symbol") or ent.get("exported_name") or ent.get("name")
        for ent in entries
        if str(ent.get("status", "")).lower() == "exported"
        and (ent.get("symbol") or ent.get("exported_name") or ent.get("name")) not in defined
    ]
    missing = [m for m in missing if m]
    return (not missing), defined, (f"F0 missing: {missing[:5]}" if missing else "")


def verify_recompilation(
    items: list[dict[str, Any]], gondeli_bin: Path, processors_dir: Path | None,
    cache_sleigh: Path | None, out_dir: Path, timeout: int,
) -> list[RecompResult]:
    gcc, nm_bin = shutil.which("gcc"), shutil.which("nm")
    if not gcc:
        return []
    results: list[RecompResult] = []
    for item in items:
        key = item["key"]
        tu_dir = out_dir / "recomp" / key
        if tu_dir.exists():
            shutil.rmtree(tu_dir)
        tu_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_gondeli_cmd(gondeli_bin, item["bin_path"], item["arch"], "export-c", processors_dir, cache_sleigh, tu_dir)
        exp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        c_files = sorted(tu_dir.glob("*.c"))
        if exp.returncode != 0 or not c_files:
            results.append(RecompResult(
                key, item["arch"], False, False, False, False, False, False, False, False,
                detail=f"export failed rc={exp.returncode}: {(exp.stderr or exp.stdout).strip()[:200]}",
            ))
            continue

        obj_files: list[Path] = []
        l0_syn = l0_cmp = True
        details: list[str] = []
        for cf in c_files:
            syn = subprocess.run([gcc, "-std=c11", f"-I{tu_dir}", "-fsyntax-only", str(cf)], capture_output=True, text=True, check=False)
            if syn.returncode != 0:
                l0_syn = False
                details.append(f"L0-syn({cf.name}): {syn.stderr.strip().splitlines()[:2]}")
            obj = tu_dir / f"{cf.stem}.o"
            cp = subprocess.run([gcc, "-std=c11", f"-I{tu_dir}", "-c", str(cf), "-o", str(obj)], capture_output=True, text=True, check=False)
            if cp.returncode != 0:
                l0_cmp = False
                details.append(f"L0-c({cf.name}): {cp.stderr.strip().splitlines()[:2]}")
            else:
                obj_files.append(obj)

        l0_f0, defined, f0_msg = check_f0_accounting(tu_dir, obj_files, nm_bin) if l0_cmp else (False, set(), "")
        if f0_msg:
            details.append(f0_msg)

        l1_werror = l1_link = l1_ok = l2_ok = False
        exit_code: int | None = None
        stdout_match: bool | None = None
        if l0_cmp and item["arch"] == "x86_64":
            strict_objs: list[Path] = []
            strict_ok = True
            for cf in c_files:
                so = tu_dir / f"{cf.stem}.strict.o"
                sp = subprocess.run([gcc, "-std=c11", "-Werror", f"-I{tu_dir}", "-c", str(cf), "-o", str(so)], capture_output=True, text=True, check=False)
                if sp.returncode != 0:
                    strict_ok = False
                    details.append(f"L1-Werror({cf.name}): {sp.stderr.strip().splitlines()[:2]}")
                else:
                    strict_objs.append(so)
            l1_werror = strict_ok
            if strict_ok and ("main" in defined or "gndli_main" in defined):
                links = [str(o) for o in strict_objs]
                if "main" not in defined and "gndli_main" in defined:
                    drv = tu_dir / "_gndli_driver.c"
                    drv.write_text("extern int gndli_main(int, char **);\nint main(int c, char **v){return gndli_main(c,v);}\n", encoding="utf-8")
                    links.append(str(drv))
                exe = tu_dir / "recomp_bin"
                lp = subprocess.run([gcc, "-std=c11", "-Werror", *links, "-lm", "-o", str(exe)], capture_output=True, text=True, check=False)
                if lp.returncode != 0:
                    details.append(f"L1-link: {lp.stderr.strip().splitlines()[:2]}")
                else:
                    l1_link = True
                    try:
                        rp = subprocess.run([str(exe)], capture_output=True, timeout=5, check=False)
                        exit_code = rp.returncode
                        l1_ok = rp.returncode >= 0
                        stdout_match = rp.stdout == item["expected_stdout"].encode("utf-8")
                        l2_ok = stdout_match and rp.returncode == item["expected_exit_code"]
                        if not l2_ok:
                            details.append(f"L2 mismatch rc={rp.returncode} got={rp.stdout[:80]!r}")
                    except subprocess.TimeoutExpired:
                        details.append("L1-run: timeout (>5s)")
            elif strict_ok:
                details.append("L1-link: no `main`/`gndli_main` symbol")

        results.append(RecompResult(key, item["arch"], True, l0_syn, l0_cmp, l0_f0, l1_werror, l1_link, l1_ok, l2_ok, exit_code, stdout_match, "; ".join(details)))
    return results


def scrub_for_blind(code: str) -> str:
    text = BLOCK_COMMENT_RE.sub("", GHIDRA_UNRES_RE.sub("\n", GHIDRA_WARNING_RE.sub("", code)))
    lines: list[str] = []
    for raw in text.splitlines():
        if BANNER_COMMENT_RE.match(raw):
            continue
        cleaned = LINE_COMMENT_RE.sub("", raw).rstrip()
        if cleaned or (lines and lines[-1]):
            lines.append(cleaned)
    return "\n".join(lines).strip()


def build_blind_bundle(
    bundle_dir: Path, seed: int,
    per_engine_code: dict[str, dict[tuple[str, str], tuple[str, FuncMetrics]]],
    engines: list[str],
) -> dict[str, Any]:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    all_keys = sorted({k for e in engines for k in per_engine_code.get(e, {})})
    labels = [chr(ord("A") + i) for i in range(len(engines))]
    entries, answers = [], []
    wins, ties = {e: 0 for e in engines}, {e: 0 for e in engines}
    scores: dict[str, list[float]] = {e: [] for e in engines}
    md = ["# Blind 0-Agent Decompiler Comparison Bundle", "", f"Engines: {len(engines)} (see `answer_key.json`).", ""]

    for bkey, fname in all_keys:
        present = [e for e in engines if (bkey, fname) in per_engine_code.get(e, {})]
        if len(present) < 2:
            continue
        shuffled = list(present)
        random.Random(f"{seed}:{bkey}:{fname}").shuffle(shuffled)
        cand_map, key_map, scored = {}, {}, []
        md.extend([f"## `{bkey}` :: `{fname}`", ""])
        for idx, eng in enumerate(shuffled):
            lbl = labels[idx]
            raw_code, met = per_engine_code[eng][(bkey, fname)]
            blind = scrub_for_blind(raw_code)
            key_map[lbl] = eng
            scores[eng].append(met.rubric_score)
            scored.append((eng, met.rubric_score))
            cand_map[lbl] = {
                "code": blind, "sloc": met.sloc, "goto_count": met.goto_count,
                "goto_per_100_loc": met.goto_per_100_loc, "cyclomatic": met.cyclomatic,
                "cast_count": met.cast_count, "artifact_count": met.artifact_count,
                "void_ptr_derefs": met.void_ptr_derefs, "rubric_score": met.rubric_score,
            }
            md.extend([
                f"### Candidate {lbl} (SLOC={met.sloc}, goto={met.goto_count}, cc={met.cyclomatic}, "
                f"casts={met.cast_count}, artifacts={met.artifact_count}, rubric={met.rubric_score})",
                "```c", blind, "```", "",
            ])
        top = max(s for _, s in scored)
        winners = [e for e, s in scored if s == top]
        if len(winners) == 1:
            wins[winners[0]] += 1
        else:
            for e in winners:
                ties[e] += 1
        entries.append({"binary": bkey, "function": fname, "candidates": cand_map})
        answers.append({"binary": bkey, "function": fname, "mapping": key_map, "top_score": top, "winners": winners})

    summary = {
        "seed": seed, "engines": engines, "compared_functions": len(entries),
        "wins": wins, "ties": ties,
        "mean_rubric": {e: round(statistics.mean(scores[e]), 2) if scores[e] else 0.0 for e in engines},
        "median_rubric": {e: round(statistics.median(scores[e]), 2) if scores[e] else 0.0 for e in engines},
    }
    (bundle_dir / "bundle.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (bundle_dir / "bundle.json").write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    (bundle_dir / "answer_key.json").write_text(json.dumps({"summary": summary, "entries": answers}, indent=2) + "\n", encoding="utf-8")
    return summary


def aggregate_engine(
    engine: str, bin_results: dict[str, dict[str, Any]], items: list[dict[str, Any]], include_crt: bool
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[tuple[str, str], tuple[str, FuncMetrics]]]:
    all_m: list[FuncMetrics] = []
    rows: list[dict[str, Any]] = []
    cidx: dict[tuple[str, str], tuple[str, FuncMetrics]] = {}
    walls: list[float] = []
    total_exp = total_ok = 0

    for item in items:
        key, res = item["key"], bin_results.get(item["key"])
        if res is None:
            continue
        walls.append(float(res.get("wall_ms", 0.0)))
        nm_sizes = {nm: sz for nm, _, sz in item["nm_funcs"]}
        by_name = {fn.get("name", ""): fn for fn in res.get("functions", [])}
        by_rva = {
            (int(fn["rva"]) & ~1): fn
            for fn in res.get("functions", [])
            if fn.get("rva") is not None
        }
        expected = [(n, a, s) for n, a, s in item["nm_funcs"] if include_crt or is_user_function(n, item["stripped"])]
        targets = expected if (expected and not item["stripped"]) else [
            (fn.get("name", ""), int(fn.get("address", 0)), int(fn.get("size") or 0))
            for fn in res.get("functions", []) if include_crt or is_user_function(fn.get("name", ""), item["stripped"])
        ]
        bm: list[FuncMetrics] = []
        for nm, addr, sz in targets:
            total_exp += 1
            fn = by_name.get(nm) or by_rva.get(addr & ~1)
            if fn is None:
                m = measure_function(nm, addr, sz, None, error="missing function")
            else:
                eff_sz = sz or int(fn.get("size") or 0) or nm_sizes.get(nm, 0)
                base_addr = addr & ~1 if item["arch"] == "arm" else addr
                rng = (base_addr, base_addr + eff_sz) if eff_sz > 0 else None
                m = measure_function(
                    nm, addr, eff_sz, fn.get("code"), error=fn.get("error"),
                    elapsed_ms=fn.get("elapsed_ms"), source_map=fn.get("source_map"), addr_range=rng,
                )
                if m.ok and fn.get("code"):
                    total_ok += 1
                    cidx[(key, nm)] = (fn["code"], m)
            bm.append(m)
            all_m.append(m)

        ok_m = [m for m in bm if m.ok]
        bsloc, bgoto = sum(m.sloc for m in ok_m), sum(m.goto_count for m in ok_m)
        rows.append({
            "key": key, "program": item["program"], "arch": item["arch"], "opt": item["opt"],
            "stripped": item["stripped"], "wall_ms": res.get("wall_ms"),
            "decompile_total_ms": res.get("decompile_total_ms"),
            "funcs_ok": len(ok_m), "funcs_total": len(bm), "sloc": bsloc, "gotos": bgoto,
            "goto_per_100": round((bgoto * 100.0) / max(1, bsloc), 2),
            "casts": sum(m.cast_count for m in ok_m), "abi_artifacts": sum(m.abi_artifacts for m in ok_m),
            "pcode_artifacts": sum(m.pcode_artifacts for m in ok_m),
            "void_ptr_derefs": sum(m.void_ptr_derefs for m in ok_m),
            "collapses": sum(1 for m in ok_m if m.semantic_collapse),
            "functions": [asdict(m) for m in bm],
        })

    ok_all = [m for m in all_m if m.ok]
    tsloc, tgoto = sum(m.sloc for m in ok_all), sum(m.goto_count for m in ok_all)
    sm_chk = [m for m in ok_all if m.source_map_valid is not None]
    agg = {
        "engine": engine, "binaries": len(rows), "funcs_ok": total_ok, "funcs_total": total_exp,
        "success_rate_pct": round((total_ok * 100.0) / max(1, total_exp), 2),
        "total_sloc": tsloc, "total_gotos": tgoto,
        "goto_per_100_loc": round((tgoto * 100.0) / max(1, tsloc), 2),
        "mean_cyclomatic": round(statistics.mean(m.cyclomatic for m in ok_all), 2) if ok_all else 0.0,
        "total_casts": sum(m.cast_count for m in ok_all),
        "abi_artifacts": sum(m.abi_artifacts for m in ok_all),
        "pcode_artifacts": sum(m.pcode_artifacts for m in ok_all),
        "artifact_count": sum(m.artifact_count for m in ok_all),
        "void_ptr_derefs": sum(m.void_ptr_derefs for m in ok_all),
        "undef_types": sum(m.undef_types for m in ok_all),
        "semantic_collapses": sum(1 for m in ok_all if m.semantic_collapse),
        "loops": sum(m.loop_count for m in ok_all), "for_loops": sum(m.for_count for m in ok_all),
        "switches": sum(m.switch_count for m in ok_all), "field_accesses": sum(m.field_accesses for m in ok_all),
        "printf_calls": sum(m.printf_calls for m in ok_all),
        "mean_rubric": round(statistics.mean(m.rubric_score for m in ok_all), 2) if ok_all else 0.0,
        "total_wall_ms": round(sum(walls), 1),
        "median_wall_ms": round(statistics.median(walls), 1) if walls else 0.0,
        "source_map_ok": sum(1 for m in sm_chk if m.source_map_valid), "source_map_checked": len(sm_chk),
    }
    return agg, rows, cidx


def format_markdown_table(
    summaries: list[dict[str, Any]], blind: dict[str, Any] | None,
    recomp: list[RecompResult] | None, det_map: dict[str, bool],
) -> str:
    lines = [
        "### 0-Agent Decompiler Comparison (Corpus User Functions)",
        "",
        "| Engine | OK / Total (%) | SLOC | Goto (/100) | Mean CC | Casts | ABI Art | PCode Art | `void*` | Collapse | Loops (for) | Switch | Fields | Rubric | Wall (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| **{s['engine']}** | {s['funcs_ok']}/{s['funcs_total']} ({s['success_rate_pct']}%) "
            f"| {s['total_sloc']} | {s['total_gotos']} ({s['goto_per_100_loc']}) "
            f"| {s['mean_cyclomatic']} | {s['total_casts']} | {s['abi_artifacts']} "
            f"| {s['pcode_artifacts']} | {s['void_ptr_derefs']} | {s['semantic_collapses']} "
            f"| {s['loops']} ({s['for_loops']}) | {s['switches']} | {s['field_accesses']} "
            f"| {s['mean_rubric']} | {s['total_wall_ms'] / 1000.0:.2f} |"
        )
    for s in summaries:
        if s.get("source_map_checked", 0) > 0:
            lines.extend(["", f"- **{s['engine']} `SourceMap` valid:** {s['source_map_ok']}/{s['source_map_checked']}"])
    if det_map:
        lines.append(f"- **Gondeli byte-identical determinism:** {sum(det_map.values())}/{len(det_map)}")
    if recomp:
        n = len(recomp)
        nat = [r for r in recomp if r.arch == "x86_64"]
        nn = len(nat)
        lines.append(
            f"- **Recompilation (Gondeli):** L0-syntax {sum(r.l0_syntax for r in recomp)}/{n}, "
            f"L0-compile {sum(r.l0_compile for r in recomp)}/{n}, L0-F0 {sum(r.l0_f0_accounted for r in recomp)}/{n}"
            + (
                f" | native `x86_64`: L1-Werror {sum(r.l1_werror for r in nat)}/{nn}, "
                f"L1-link {sum(r.l1_link for r in nat)}/{nn}, L1-run {sum(r.l1_link_run for r in nat)}/{nn}, "
                f"L2-equiv {sum(r.l2_equiv for r in nat)}/{nn}"
                if nn
                else ""
            )
        )
    if blind:
        lines.extend([
            "", f"### Blind Rubric Summary (seed={blind['seed']}, n={blind['compared_functions']} shared functions)", "",
            f"- Wins: {blind['wins']} | Ties: {blind['ties']}",
            f"- Mean rubric: {blind['mean_rubric']} | Median: {blind['median_rubric']}",
        ])
    return "\n".join(lines) + "\n"


def select_items(
    manifest: dict[str, Any], corpus_dir: Path, arches: set[str], opts: set[str],
    programs: set[str], stripped_mode: str,
) -> list[dict[str, Any]]:
    meta_map = {p["name"]: p for p in manifest["programs"]}
    selected, seen = [], set()
    for art in manifest["artifacts"]:
        prog, arch, opt, stripped = str(art["program"]), str(art["arch"]), str(art["opt"]), bool(art["stripped"])
        if arch not in arches or opt not in opts or prog not in programs:
            continue
        if (stripped_mode == "false" and stripped) or (stripped_mode == "true" and not stripped):
            continue
        key = f"{arch}__{opt.lstrip('-')}__{prog}__{'stripped' if stripped else 'unstripped'}"
        bin_path = corpus_dir / str(art["path"])
        if key in seen or not bin_path.is_file():
            continue
        seen.add(key)
        meta = meta_map.get(prog, {})
        selected.append({
            "key": key, "program": prog, "arch": arch, "opt": opt, "stripped": stripped,
            "compiler": art["compiler"], "bin_path": bin_path,
            "expected_stdout": str(meta.get("expected_stdout", "")),
            "expected_exit_code": int(meta.get("expected_exit_code", 0)),
            "nm_funcs": discover_nm_functions(bin_path) if not stripped else [],
        })
    selected.sort(key=lambda x: x["key"])
    return selected


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Evaluate Gondeli vs Ghidra and Kuna (0-agent).")
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--out-dir", type=Path, default=eval_dir / "baseline_out" / "decomp_eval")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--arches", default="x86_64", help="Comma-separated: x86_64,aarch64,arm,riscv64")
    p.add_argument("--opts", default="-O0,-O2", help="Comma-separated opt flags")
    p.add_argument("--programs", default="core10", help="core9, core10, all, or comma list")
    p.add_argument("--stripped", choices=("false", "true", "both"), default="false")
    p.add_argument("--engines", default="gondeli,ghidra,kuna")
    p.add_argument("--gondeli-bin", type=Path, default=None)
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--sleigh-cache", type=Path, default=None)
    p.add_argument("--kuna-specs", type=Path, default=None)
    p.add_argument("--timeout", type=int, default=30, help="Per-function timeout in seconds")
    p.add_argument("--include-crt", action="store_true")
    p.add_argument("--check-determinism", action="store_true")
    p.add_argument("--verify-recomp", action="store_true")
    p.add_argument("--blind-bundle", type=Path, default=None)
    p.add_argument("--blind-seed", type=int, default=2026)
    p.add_argument("--markdown-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.corpus_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"[eval_decompiler] missing {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.programs == "core9":
        progs = set(CORE9_PROGRAMS)
    elif args.programs == "core10":
        progs = set(CORE10_PROGRAMS)
    elif args.programs == "all":
        progs = {str(p["name"]) for p in manifest["programs"]}
    else:
        progs = {p.strip() for p in args.programs.split(",") if p.strip()}

    arches = {a.strip() for a in args.arches.split(",") if a.strip()}
    opts = {o.strip() for o in args.opts.split(",") if o.strip()}
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    items = select_items(manifest, args.corpus_dir, arches, opts, progs, args.stripped)
    if not items:
        print("[eval_decompiler] no matching corpus artifacts selected", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = args.processors_dir or (Path(os.environ["GONDELI_SLEIGH_DIR"]) if os.environ.get("GONDELI_SLEIGH_DIR") else None)
    kuna_specs = detect_kuna_specs(args.kuna_specs)
    raw: dict[str, dict[str, dict[str, Any]]] = {}
    det_map: dict[str, bool] = {}

    if "gondeli" in engines:
        g_res, det_map = run_gondeli(
            items, args.gondeli_bin, proc_dir, args.sleigh_cache,
            args.cache_dir, args.check_determinism, max(60, args.timeout * 4),
        )
        if g_res:
            raw["gondeli"] = g_res
        else:
            print("[eval_decompiler] skipping gondeli (no --gondeli-bin provided)", file=sys.stderr)
    if "ghidra" in engines:
        gh_res = run_ghidra(items, args.cache_dir, args.timeout)
        if gh_res:
            raw["ghidra"] = gh_res
        else:
            print("[eval_decompiler] skipping ghidra (analyzeHeadless not in PATH)", file=sys.stderr)
    if "kuna" in engines:
        ku_res = run_kuna(items, kuna_specs, args.cache_dir, args.timeout)
        if ku_res:
            raw["kuna"] = ku_res
        else:
            print("[eval_decompiler] skipping kuna (kuna or KUNA_SPECS missing)", file=sys.stderr)

    active = [e for e in engines if e in raw]
    summaries, per_bin, cidx_all = [], {}, {}
    for eng in active:
        agg, rows, cidx = aggregate_engine(eng, raw[eng], items, args.include_crt)
        summaries.append(agg)
        per_bin[eng] = rows
        cidx_all[eng] = cidx

    recomp = None
    if args.verify_recomp and args.gondeli_bin and args.gondeli_bin.is_file():
        recomp = verify_recompilation(items, args.gondeli_bin, proc_dir, args.sleigh_cache, args.out_dir, max(60, args.timeout * 4))
    blind = build_blind_bundle(args.blind_bundle, args.blind_seed, cidx_all, active) if (args.blind_bundle and len(active) >= 2) else None

    report = {
        "schema_version": 1,
        "selection": {"arches": sorted(arches), "opts": sorted(opts), "programs": sorted(progs), "stripped": args.stripped, "binary_count": len(items)},
        "engines": active, "summaries": summaries, "determinism": det_map,
        "recompilation": [asdict(r) for r in recomp] if recomp is not None else None,
        "blind_summary": blind, "per_binary": per_bin,
    }
    rbytes = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    (args.out_dir / "report.json").write_bytes(rbytes)
    md = format_markdown_table(summaries, blind, recomp, det_map)
    (args.out_dir / "report.md").write_text(md, encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md)
    print(f"[eval_decompiler] wrote {args.out_dir / 'report.json'} (sha256={hashlib.sha256(rbytes).hexdigest()[:12]}, binaries={len(items)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
