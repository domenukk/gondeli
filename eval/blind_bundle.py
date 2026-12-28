#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Blind LLM-judge bundle generator, sanitizer, unblinder, and comparator.

Generates strictly anonymized 3-way decompiler comparison bundles:
  - bundle_c.md  (C11 3-way: Gondeli C11 vs Ghidra vs Kuna)
  - bundle_rs.md (Rust vs C11: Gondeli --format rs vs Ghidra C11 vs Kuna C11)
with separate sealed JSON answer keys and optional ground-truth excerpts.

Also provides `--score-judgments` (strict validation, unblinding, per-axis
mean/median, W/L/T matrices, per-ISA breakdown) and `--compare` (multi-judge
agreement or Round-over-Round unblinded deltas).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

AXES = ("cf", "expr", "names", "faith", "overall")
ENGINE_LEAK_RE = re.compile(r"(?:gondeli|gndli|ghidra|kuna)", re.I)
LEAK_RE = re.compile(
    r"(?:gondeli|gndli|ghidra|kuna|generated\s+by\b"
    r"|/(?:usr/local|home|Users|root)/[A-Za-z0-9_./-]*"
    r"|/tmp/gndli-[A-Za-z0-9_./-]*)",
    re.I,
)
STRING_LIT_RE = re.compile(
    r'//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)|\'(?:\\[^\r\n]|[^\'\\\r\n])\'|"((?:\\[^\r\n]|[^"\\\r\n])*)"'
)
ABS_PATH_RE = re.compile(r"(?:/(?:usr|home|Users|tmp|var|opt|etc|root)/[A-Za-z0-9_./-]+)")
TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
INCLUDE_RE = re.compile(r"^\s*#\s*include\s+[<\"][^>\"]*(?:gndli|gondeli|ghidra|kuna)[^>\"]*[>\"]\s*$", re.I)

ARCH_COMPILER = {
    "x86_64": "gcc",
    "aarch64": "aarch64-linux-gnu-gcc",
    "arm": "arm-linux-gnueabihf-gcc",
    "riscv64": "riscv64-linux-gnu-gcc",
}
ARCH_LANG_MAP = {
    "x86_64": "x86:LE:64:default",
    "aarch64": "AARCH64:LE:64:v8A",
    "arm": "ARM:LE:32:v8",
    "riscv64": "RISCV:LE:64:default",
}

# 18 curated Round 0 functions: 10 core10 + 8 varied (v01..v10), -O2,
# balanced across x86_64 (5), aarch64 (5), arm (4), riscv64 (4).
DEFAULT_CASES: list[dict[str, str]] = [
    {"id": "case_01", "suite": "core", "program": "01_control_flow", "arch": "x86_64", "opt": "O2", "function": "main"},
    {"id": "case_02", "suite": "core", "program": "02_loops", "arch": "aarch64", "opt": "O2", "function": "matrix_checksum"},
    {"id": "case_03", "suite": "core", "program": "03_switches", "arch": "arm", "opt": "O2", "function": "main"},
    {"id": "case_04", "suite": "core", "program": "04_nested_structs", "arch": "riscv64", "opt": "O2", "function": "main"},
    {"id": "case_05", "suite": "core", "program": "05_linked_list", "arch": "x86_64", "opt": "O2", "function": "main"},
    {"id": "case_06", "suite": "core", "program": "09_variadics", "arch": "aarch64", "opt": "O2", "function": "tagged_fold.constprop.0"},
    {"id": "case_07", "suite": "core", "program": "10_recursion", "arch": "arm", "opt": "O2", "function": "fib_memo"},
    {"id": "case_08", "suite": "core", "program": "12_state_machine", "arch": "riscv64", "opt": "O2", "function": "main"},
    {"id": "case_09", "suite": "core", "program": "13_cff_obfuscated", "arch": "x86_64", "opt": "O2", "function": "main"},
    {"id": "case_10", "suite": "core", "program": "14_crypto_crc_tea", "arch": "aarch64", "opt": "O2", "function": "main"},
    {"id": "case_11", "suite": "varied", "program": "v01_json_lexer", "arch": "x86_64", "opt": "O2", "function": "json_extract_int"},
    {"id": "case_12", "suite": "varied", "program": "v02_lz77", "arch": "arm", "opt": "O2", "function": "lz77_compress"},
    {"id": "case_13", "suite": "varied", "program": "v03_sha256", "arch": "riscv64", "opt": "O2", "function": "hmac_sha256"},
    {"id": "case_14", "suite": "varied", "program": "v04_min_heap", "arch": "x86_64", "opt": "O2", "function": "heap_sift_down"},
    {"id": "case_15", "suite": "varied", "program": "v05_regex_lite", "arch": "aarch64", "opt": "O2", "function": "regex_match_here"},
    {"id": "case_16", "suite": "varied", "program": "v06_dijkstra", "arch": "arm", "opt": "O2", "function": "dijkstra_run"},
    {"id": "case_17", "suite": "varied", "program": "v07_bin_parser", "arch": "riscv64", "opt": "O2", "function": "parse_header"},
    {"id": "case_18", "suite": "varied", "program": "v09_stack_vm", "arch": "aarch64", "opt": "O2", "function": "vm_exec"},
]

# 27 single-language-per-candidate cases: core10 (10) + varied10 (10) + 7 extra all19
# across all 4 ISAs (x86_64=7, aarch64=7, arm=6, riscv64=7) including -O2 and -O3.
CASES_27: list[dict[str, str]] = [
    *DEFAULT_CASES,
    {"id": "case_19", "suite": "varied", "program": "v08_base64_url", "arch": "x86_64", "opt": "O2", "function": "base64_encode"},
    {"id": "case_20", "suite": "varied", "program": "v10_ringbuf_crc16", "arch": "riscv64", "opt": "O2", "function": "crc16_ccitt"},
    {"id": "case_21", "suite": "core", "program": "06_pointers", "arch": "arm", "opt": "O2", "function": "main"},
    {"id": "case_22", "suite": "core", "program": "07_bitfields", "arch": "aarch64", "opt": "O3", "function": "main"},
    {"id": "case_23", "suite": "core", "program": "08_func_ptrs", "arch": "x86_64", "opt": "O3", "function": "main"},
    {"id": "case_24", "suite": "core", "program": "11_math_int_float", "arch": "riscv64", "opt": "O3", "function": "main"},
    {"id": "case_25", "suite": "core", "program": "15_cwe121_stack_overflow", "arch": "arm", "opt": "O3", "function": "main"},
    {"id": "case_26", "suite": "core", "program": "16_cwe190_int_overflow", "arch": "aarch64", "opt": "O2", "function": "main"},
    {"id": "case_27", "suite": "core", "program": "18_cwe416_uaf_pattern", "arch": "riscv64", "opt": "O2", "function": "main"},
]

GHIDRA_EXPORT_JAVA = r"""import ghidra.app.decompiler.*;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public class ExportSelectedDecomp extends GhidraScript {
    private static String esc(String s) {
        if (s == null) return "null";
        StringBuilder sb = new StringBuilder(s.length() + 16).append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"') sb.append("\\\"");
            else if (c == '\\') sb.append("\\\\");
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
        int timeout = args.length >= 2 ? Integer.parseInt(args[1]) : 45;
        Set<String> wantNames = new HashSet<>();
        Set<Long> wantRvas = new HashSet<>();
        if (args.length >= 3 && new File(args[2]).isFile()) {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(args[2]), StandardCharsets.UTF_8))) {
                String ln;
                while ((ln = br.readLine()) != null) {
                    String s = ln.trim();
                    if (s.startsWith("rva:")) wantRvas.add(Long.parseUnsignedLong(s.substring(4), 16));
                    else if (!s.isEmpty()) wantNames.add(s);
                }
            }
        }
        Program prog = currentProgram;
        File out = new File(args[0], prog.getName() + ".json");
        if (out.getParentFile() != null) out.getParentFile().mkdirs();
        DecompInterface ifc = new DecompInterface();
        ifc.toggleCCode(true);
        ifc.toggleSyntaxTree(false);
        ifc.setSimplificationStyle("decompile");
        if (!ifc.openProgram(prog)) throw new RuntimeException("openProgram failed");
        long base = prog.getImageBase().getOffset();
        List<Function> funcs = new ArrayList<>();
        for (Function f : prog.getFunctionManager().getFunctions(true)) {
            if (f.isExternal() || f.isThunk()) continue;
            String nm = f.getName();
            String baseNm = nm.contains(".") ? nm.substring(0, nm.indexOf('.')) : nm;
            long rva = (f.getEntryPoint().getOffset() - base) & ~1L;
            if ((wantNames.isEmpty() && wantRvas.isEmpty()) || wantNames.contains(nm) || wantNames.contains(baseNm) || wantRvas.contains(rva)) {
                funcs.add(f);
            }
        }
        funcs.sort(Comparator.comparing(f -> f.getEntryPoint().getOffset()));
        StringBuilder j = new StringBuilder("{\"functions\":[");
        for (int i = 0; i < funcs.size(); i++) {
            Function f = funcs.get(i);
            DecompileResults r = ifc.decompileFunction(f, timeout, monitor);
            String code = (r != null && r.decompileCompleted() && r.getDecompiledFunction() != null) ? r.getDecompiledFunction().getC() : null;
            long rva = (f.getEntryPoint().getOffset() - base) & ~1L;
            if (i > 0) j.append(',');
            j.append("{\"name\":").append(esc(f.getName())).append(",\"rva\":").append(Long.toUnsignedString(rva))
             .append(",\"code\":").append(esc(code)).append('}');
        }
        j.append("]}\n");
        ifc.dispose();
        try (Writer w = new OutputStreamWriter(new FileOutputStream(out), StandardCharsets.UTF_8)) { w.write(j.toString()); }
    }
}
"""


def strip_comments_preserving_strings(code: str) -> str:
    """Remove // and /* */ comments while preserving C/Rust string literals and lifetimes."""
    out: list[str] = []
    i, n = 0, len(code)
    while i < n:
        ch, nxt = code[i], (code[i + 1] if i + 1 < n else "")
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                i += 1
            i += 2 if i + 1 < n else 0
            out.append(" ")
        elif ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(code[i])
                    i += 1
                elif c == '"':
                    break
        elif ch == "'" and i + 2 < n and code[i + 2] == "'":
            out.append(code[i : i + 3])
            i += 3
        elif ch == "'" and i + 3 < n and code[i + 1] == "\\" and code[i + 3] == "'":
            out.append(code[i : i + 4])
            i += 4
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def sanitize_code(code: str, target_fn: str) -> str:
    """Strictly de-identify decompiler output for blind comparison."""
    text = strip_comments_preserving_strings(code)
    lines = [ln.rstrip() for ln in text.splitlines() if not INCLUDE_RE.match(ln)]
    text = "\n".join(lines).strip()

    maps: dict[str, dict[str, str]] = {"rodata": {}, "stack": {}, "glob": {}, "rec": {}, "uni": {}}

    def alloc(bucket: str, prefix: str, tok: str, bare_first: bool = False) -> str:
        tbl = maps[bucket]
        if tok not in tbl:
            tbl[tok] = prefix if (bare_first and not tbl) else f"{prefix}_{len(tbl)}"
        return tbl[tok]

    base_fn = target_fn.split(".", 1)[0]
    fn_pat = rf"\bgndli_(?:{re.escape(target_fn.replace('.', '_'))}|{re.escape(base_fn)})\b"
    text = re.sub(fn_pat, "fn_target", text, flags=re.I)

    def repl_gndli(m: re.Match[str]) -> str:
        tok, rest = m.group(0), m.group(1)
        low = rest.lower()
        if low.startswith("struct"):
            return alloc("rec", "rec", tok)
        if low.startswith("union"):
            return alloc("uni", "uni", tok)
        if low.startswith(("rodata", "str", "cstr", "lit")):
            return alloc("rodata", "rodata", tok)
        if low.startswith(("stack", "stk", "frame")):
            return alloc("stack", "stack_buf", tok, bare_first=True)
        if low.startswith(("data", "bss", "glob", "global", "sym", "got")):
            return alloc("glob", "glob", tok)
        if low == "main":
            return "main"
        return f"fn_{rest}" if low.startswith(("sub", "fn")) else f"sym_{rest}"

    text = re.sub(r"\bgndli_([A-Za-z0-9_]+)\b", repl_gndli, text, flags=re.I)
    text = re.sub(r"\b(?:gondeli|ghidra|kuna)_([A-Za-z0-9_]+)\b", r"sym_\1", text, flags=re.I)
    # Anonymize auto-generated string symbol labels containing corpus fixture literals.
    text = re.sub(
        r"\bs_[^\s,;()\[\]{}]*(?:gondeli|gndli|ghidra|kuna)[^\s,;()\[\]{}]*",
        lambda m: alloc("rodata", "rodata", m.group(0)),
        text,
        flags=re.I,
    )
    # Neutralize corpus fixture string literal content identically across all engines.
    text = text.replace("gondeli-deterministic-corpus", "sample-deterministic-corpus")
    text = re.sub(r'"([^"]*)\bgondeli\b([^"]*)"', r'"\1sample\2"', text, flags=re.I)

    # Normalize synthetic engine function/label/data prefixes neutrally (including address-space-prefixed labels).
    text = re.sub(r"\b(?:FUN|sub)_(?:[A-Za-z]+_)?([0-9A-Fa-f]+)\b", lambda m: f"fn_{m.group(1).lower()}", text)
    text = re.sub(r"\b(?:LAB|label)_(?:[A-Za-z]+_)?([0-9A-Fa-f]+)\b", lambda m: f"lbl_{m.group(1).lower()}", text)
    text = re.sub(r"\b(?:DAT)_(?:[A-Za-z]+_)?([0-9A-Fa-f]+)\b", lambda m: f"glob_{m.group(1).lower()}", text)
    text = re.sub(r"\bjoined_r0x([0-9A-Fa-f]+)\b", lambda m: f"lbl_j{m.group(1).lower()}", text)
    text = re.sub(r"\bPTR_([A-Za-z0-9_]+)\b", r"ptr_\1", text)
    text = re.sub(r"\bWARNING:[^\n]*", "", text)
    text = ABS_PATH_RE.sub("<path>", text)
    text = TIMESTAMP_RE.sub("<timestamp>", text)

    cleaned: list[str] = []
    for ln in text.splitlines():
        s = ln.rstrip()
        if s or (cleaned and cleaned[-1]):
            cleaned.append(s)
    return "\n".join(cleaned).strip()


def resolve_processors_dir(explicit: Path | None) -> Path:
    """Strictly fail-closed lookup for --processors-dir / $GONDELI_SLEIGH_DIR."""
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[blind_bundle] error: --processors-dir does not exist: {explicit}")
    env_val = os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not env_val:
        raise SystemExit("[blind_bundle] error: --processors-dir or $GONDELI_SLEIGH_DIR is required (fail-closed)")
    cand = Path(env_val)
    if not cand.is_dir():
        raise SystemExit(f"[blind_bundle] error: $GONDELI_SLEIGH_DIR does not exist: {cand}")
    return cand.resolve()


def resolve_kuna_specs(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[blind_bundle] error: --kuna-specs does not exist: {explicit}")
    env_val = os.environ.get("KUNA_SPECS", "").strip()
    if env_val and Path(env_val).is_dir():
        return Path(env_val).resolve()
    headless = shutil.which("analyzeHeadless")
    if headless:
        cand = Path(headless).resolve().parent.parent
        if (cand / "Ghidra" / "Processors").is_dir():
            return cand
    raise SystemExit("[blind_bundle] error: Kuna specs not found (set --kuna-specs, $KUNA_SPECS, or analyzeHeadless in PATH)")


def discover_elf_symbols(bin_path: Path) -> dict[str, int]:
    readelf = shutil.which("readelf")
    if not readelf:
        return {}
    proc = subprocess.run([readelf, "-sW", str(bin_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {}
    syms: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":") and parts[3] == "FUNC" and parts[6] not in {"UND", "ABS", "COM"}:
            name, addr = parts[7].split("@", 1)[0], int(parts[1], 16)
            if name and addr and name not in syms:
                syms[name] = addr
    return syms


_FILE_SHA256_CACHE: dict[tuple[Path, int, int, int], str] = {}


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of `path`, cached in memory per (path, ino, mtime_ns, size)."""
    resolved = path.resolve()
    st = resolved.stat()
    memo_key = (resolved, st.st_ino, st.st_mtime_ns, st.st_size)
    cached = _FILE_SHA256_CACHE.get(memo_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _FILE_SHA256_CACHE[memo_key] = digest
    return digest


def cache_key(bin_path: Path, tag: str) -> str:
    return hashlib.sha256(f"{bin_path.resolve()}:{bin_path.stat().st_mtime_ns}:{tag}".encode()).hexdigest()[:20]


def gondeli_cache_key(
    gondeli_bin: Path,
    bin_path: Path,
    func_name: str,
    processors_dir: Path,
    *,
    stripped: bool = False,
) -> str:
    """Cache key for Gondeli outputs including binary SHA-256, resolved specs dir, and stripped namespace."""
    bin_sha = file_sha256(gondeli_bin)
    proc_res = processors_dir.resolve()
    ns = "stripped" if stripped else "unstripped"
    return cache_key(bin_path, f"gondeli:{ns}:{bin_sha}:{proc_res}:{func_name}")


def load_cache(cache_dir: Path | None, engine: str, key: str) -> dict[str, Any] | None:
    cf = (cache_dir / engine / f"{key}.json") if cache_dir else None
    return json.loads(cf.read_text(encoding="utf-8")) if (cf and cf.is_file()) else None


def save_cache(cache_dir: Path | None, engine: str, key: str, payload: dict[str, Any]) -> None:
    if cache_dir:
        cf = cache_dir / engine / f"{key}.json"
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_gondeli_case(
    gondeli_bin: Path, bin_path: Path, arch: str, func_name: str, func_addr: int | None,
    processors_dir: Path, sleigh_cache: Path | None, cache_dir: Path | None, timeout: int,
    *, stripped: bool = False,
) -> tuple[str, str]:
    engine_ns = "gondeli_stripped" if stripped else "gondeli"
    ck = gondeli_cache_key(gondeli_bin, bin_path, func_name, processors_dir, stripped=stripped)
    cached = load_cache(cache_dir, engine_ns, ck)
    if cached and cached.get("c_code") and cached.get("rs_code"):
        return str(cached["c_code"]), str(cached["rs_code"])

    if stripped:
        if func_addr is None:
            raise RuntimeError(f"missing target address for stripped {bin_path.name}:{func_name}")
        # Preserve bit 0 (e.g. ARM Thumb interwork indicator) from the sibling symbol table.
        func_sel = f"0x{func_addr:x}"
    else:
        func_sel = func_name

    if gondeli_bin.name == "gndli":
        base = [str(gondeli_bin), "decompile", str(bin_path), "--func", func_sel, "--sleigh-dir", str(processors_dir)]
        if sleigh_cache:
            base.extend(["--cache", str(sleigh_cache)])
        pc = subprocess.run([*base, "--format", "c"], capture_output=True, text=True, timeout=timeout, check=False)
        pr = subprocess.run([*base, "--format", "rs"], capture_output=True, text=True, timeout=timeout, check=False)
        if pc.returncode != 0 or pr.returncode != 0:
            raise RuntimeError(f"gndli failed on {bin_path.name}:{func_name} ({func_sel}): {pc.stderr or pr.stderr}")
        c_code, rs_code = pc.stdout, pr.stdout
    else:
        cmd = [str(gondeli_bin), "--binary", str(bin_path), "--func", func_sel, "--format", "json", "--processors-dir", str(processors_dir)]
        if sleigh_cache:
            cmd.extend(["--cache", str(sleigh_cache)])
        if arch in ARCH_LANG_MAP:
            cmd.extend(["--lang", ARCH_LANG_MAP[arch]])
        if arch == "x86_64":
            cmd.extend(["--compiler", "gcc"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"gondeli failed on {bin_path.name}:{func_name} ({func_sel}): {proc.stderr or proc.stdout}")
        fns = json.loads(proc.stdout).get("functions", [])
        match = next((f for f in fns if f.get("name") == func_name), None)
        if match is None and func_addr is not None:
            match = next((f for f in fns if (int(f.get("address", -1)) & ~1) == (func_addr & ~1)), None)
        if match is None and len(fns) == 1:
            match = fns[0]
        if not match or not match.get("c_code") or not match.get("rs_code"):
            raise RuntimeError(f"gondeli missing c/rs for {bin_path.name}:{func_name}")
        c_code, rs_code = str(match["c_code"]), str(match["rs_code"])

    save_cache(
        cache_dir,
        engine_ns,
        ck,
        {
            "c_code": c_code,
            "rs_code": rs_code,
            "gondeli_bin_sha256": file_sha256(gondeli_bin),
            "processors_dir": str(processors_dir.resolve()),
            "stripped": stripped,
        },
    )
    return c_code, rs_code


def run_kuna_batch(
    targets: dict[Path, set[str]], kuna_specs: Path, cache_dir: Path | None, timeout: int,
    *, stripped: bool = False,
) -> dict[tuple[Path, str], str]:
    kuna_bin = shutil.which("kuna")
    if not kuna_bin:
        raise SystemExit("[blind_bundle] error: `kuna` not found in PATH")
    engine_ns = "kuna_stripped" if stripped else "kuna"
    env = {**os.environ, "KUNA_SPECS": str(kuna_specs)}
    out: dict[tuple[Path, str], str] = {}
    for bp, fns in sorted(targets.items()):
        tag = f"stripped:{sorted(fns)}" if stripped else str(sorted(fns))
        ck = cache_key(bp, tag)
        cached = load_cache(cache_dir, engine_ns, ck)
        if cached and all(fn in cached.get("codes", {}) for fn in fns):
            out.update({(bp, fn): str(code) for fn, code in cached["codes"].items()})
            continue
        cmd = [
            kuna_bin, "decompile-all", str(bp), "--json",
            "--omit", "aliases,line_mappings,variables,types",
            "--max-fn-seconds", str(timeout), "--functions", ",".join(sorted(fns)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=max(45, timeout * 4), check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"kuna failed on {bp.name}: {proc.stderr or proc.stdout}")
        codes = {fn["name"]: str(fn["code"]) for fn in json.loads(proc.stdout).get("functions", []) if fn.get("name") in fns and fn.get("code")}
        out.update({(bp, fn): code for fn, code in codes.items()})
        if codes:
            save_cache(cache_dir, engine_ns, ck, {"codes": codes})
    return out


def run_ghidra_batch(
    targets: dict[Path, set[str]], sym_map: dict[Path, dict[str, int]], cache_dir: Path | None, timeout: int,
    *, stripped: bool = False,
) -> dict[tuple[Path, str], str]:
    headless = shutil.which("analyzeHeadless")
    if not headless:
        raise SystemExit("[blind_bundle] error: `analyzeHeadless` not found in PATH")
    # Keep the unstripped Ghidra namespace and cache_key identical so existing caches stay reusable.
    engine_ns = "ghidra_stripped" if stripped else "ghidra"
    out: dict[tuple[Path, str], str] = {}
    pending: dict[Path, set[str]] = {}
    for bp, fns in sorted(targets.items()):
        tag = f"stripped:{sorted(fns)}" if stripped else str(sorted(fns))
        cached = load_cache(cache_dir, engine_ns, cache_key(bp, tag))
        if cached and all(fn in cached.get("codes", {}) for fn in fns):
            out.update({(bp, fn): str(code) for fn, code in cached["codes"].items()})
        else:
            pending[bp] = fns
    if not pending:
        return out

    with tempfile.TemporaryDirectory(prefix="blind-gh-", dir="/tmp") as td:
        tmp = Path(td)
        in_dir, res_dir, proj_dir, script_dir = tmp / "in", tmp / "res", tmp / "proj", tmp / "scripts"
        for d in (in_dir, res_dir, proj_dir, script_dir):
            d.mkdir(parents=True, exist_ok=True)
        (script_dir / "ExportSelectedDecomp.java").write_text(GHIDRA_EXPORT_JAVA, encoding="utf-8")

        want_lines: set[str] = set()
        for bp, fns in pending.items():
            syms = sym_map.get(bp, {})
            for fn in fns:
                want_lines.add(fn)
                want_lines.add(fn.split(".", 1)[0])
                if fn in syms:
                    want_lines.add(f"rva:{(syms[fn] & ~1):x}")
        filter_file = tmp / "want.txt"
        filter_file.write_text("\n".join(sorted(want_lines)) + "\n", encoding="utf-8")

        staged: dict[Path, str] = {}
        cmd = [headless, str(proj_dir), "blindproj"]
        for idx, bp in enumerate(sorted(pending)):
            safe = f"b{idx:02d}_{bp.stem}.elf"
            shutil.copy2(bp.resolve(), in_dir / safe)
            staged[bp] = safe
            cmd.extend(["-import", str(in_dir / safe)])
        cmd.extend(["-scriptPath", str(script_dir), "-postScript", "ExportSelectedDecomp.java", str(res_dir), str(timeout), str(filter_file), "-deleteProject"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(180, timeout * len(pending) * 3), check=False)

        for bp, safe in staged.items():
            rf = res_dir / f"{safe}.json"
            if not rf.is_file():
                raise RuntimeError(f"ghidra export missing for {bp.name} (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
            entries = json.loads(rf.read_text(encoding="utf-8")).get("functions", [])
            by_name = {e["name"]: e["code"] for e in entries if e.get("code")}
            by_base = {e["name"].split(".", 1)[0]: e["code"] for e in entries if e.get("code")}
            by_rva = {int(e["rva"]) & ~1: e["code"] for e in entries if e.get("code") and e.get("rva") is not None}
            syms = sym_map.get(bp, {})
            codes: dict[str, str] = {}
            for fn in pending[bp]:
                code = by_name.get(fn) or by_base.get(fn.split(".", 1)[0])
                if not code and fn in syms:
                    code = by_rva.get(syms[fn] & ~1)
                if code:
                    codes[fn] = str(code)
                    out[(bp, fn)] = str(code)
            if codes:
                tag = f"stripped:{sorted(pending[bp])}" if stripped else str(sorted(pending[bp]))
                save_cache(cache_dir, engine_ns, cache_key(bp, tag), {"codes": codes})
    return out


def extract_c_excerpt(src_path: Path, suite: str, func_name: str) -> str:
    text = src_path.read_text(encoding="utf-8").strip()
    if suite == "core" or func_name == "main":
        return text
    base_fn = func_name.split(".", 1)[0]
    lines = text.splitlines()
    pat = re.compile(rf"^[A-Za-z_][\w\s\*]*\b{re.escape(base_fn)}\s*\(")
    fn_start = next((i for i, ln in enumerate(lines) if pat.match(ln) and not ln.strip().endswith(";")), -1)
    if fn_start < 0:
        return text
    hdr_end = next(
        (i for i in range(fn_start) if lines[i].startswith("NOINLINE ") or (lines[i].startswith("static ") and "(" in lines[i] and "{" in lines[i])),
        fn_start,
    )
    depth, seen, fn_end = 0, False, fn_start
    for i in range(fn_start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        seen = seen or ("{" in lines[i])
        fn_end = i
        if seen and depth == 0:
            break
    hdr = "\n".join(lines[:hdr_end]).strip()
    body = "\n".join(lines[fn_start : fn_end + 1]).rstrip()
    return f"{hdr}\n\n/* ... */\n\n{body}" if hdr else body


def redact_gt_excerpt(excerpt: str) -> str:
    excerpt = excerpt.replace("gondeli-deterministic-corpus", "sample-deterministic-corpus")
    return re.sub(r'"([^"]*)\bgondeli\b([^"]*)"', r'"\1sample\2"', excerpt, flags=re.I)


def extract_string_literals(text: str) -> set[str]:
    """Return raw contents of single-line double-quoted string literals (comments/chars skipped)."""
    clean = strip_comments_preserving_strings(text)
    return {m.group(1) for m in STRING_LIT_RE.finditer(clean) if m.group(1) is not None}


def find_leaks(text: str, *, allowed_literals: set[str] | None = None) -> list[str]:
    """Return de-identification leak matches, excluding non-engine hits verbatim in GT string literals."""
    lit_spans = [m.span(1) for m in STRING_LIT_RE.finditer(text) if m.group(1) is not None] if allowed_literals else []
    allowed_toks = {lm.group(0) for lit in allowed_literals for lm in LEAK_RE.finditer(lit)} if allowed_literals else set()
    hits: list[str] = []
    for m in LEAK_RE.finditer(text):
        tok = m.group(0)
        if allowed_literals and not ENGINE_LEAK_RE.search(tok):
            s, e = m.span()
            if any(
                ls <= s and e <= le and (tok in allowed_toks if tok.startswith("/") else text[ls:le] in allowed_literals)
                for ls, le in lit_spans
            ):
                continue
        hits.append(tok)
    return hits


def assert_no_leaks(label: str, text: str, *, allowed_literals: set[str] | None = None) -> None:
    hits = find_leaks(text, allowed_literals=allowed_literals)
    if hits:
        raise SystemExit(f"[blind_bundle] LEAK DETECTED in {label}: {len(hits)} hit(s): {sorted({h.lower() for h in hits})}")


def check_c_syntax(code: str, cc_bin: str, timeout: int) -> tuple[bool, str]:
    """Run `cc -std=c11 -fsyntax-only` on a single C snippet without injecting hidden shims."""
    if not code.strip():
        return False, "empty output"
    try:
        proc = subprocess.run(
            [cc_bin, "-std=c11", "-fsyntax-only", "-x", "c", "-"],
            input=code, capture_output=True, text=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout (>{timeout}s)"
    if proc.returncode == 0:
        return True, ""
    first = next((ln.strip() for ln in proc.stderr.splitlines() if ln.strip()), f"rc={proc.returncode}")
    return False, first[:200]


def check_rs_syntax(code: str, rustc_bin: str, timeout: int) -> tuple[bool, str]:
    """Run `rustc --edition 2024 --crate-type lib --emit=metadata` on a Rust snippet."""
    if not code.strip():
        return False, "empty output"
    with tempfile.TemporaryDirectory(prefix="blind-rschk-", dir="/tmp") as td:
        meta_out = Path(td) / "snippet.rmeta"
        try:
            proc = subprocess.run(
                [rustc_bin, "--edition", "2024", "--crate-type", "lib", "--emit=metadata", "-o", str(meta_out), "-"],
                input=code, capture_output=True, text=True, timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout (>{timeout}s)"
    if proc.returncode == 0:
        return True, ""
    first = next((ln.strip() for ln in proc.stderr.splitlines() if ln.strip()), f"rc={proc.returncode}")
    return False, first[:200]


def assert_no_nested_blind_review(path: Path) -> None:
    """Reject recursive `blind_review/blind_review` output directory nesting."""
    parts = [p for p in path.resolve().parts if p == "blind_review"]
    if len(parts) > 1:
        raise SystemExit(
            f"[blind_bundle] error: refusing recursive `blind_review/blind_review` nesting: {path}"
        )


def resolve_compile_status_path(out_dir: Path, key_dir: Path, explicit: Path | None) -> Path:
    """Return a path for `COMPILE_STATUS.json` strictly outside the judge-visible `out_dir`."""
    out_res = out_dir.resolve()
    if explicit is not None:
        cand = explicit.resolve()
    elif key_dir.resolve() != out_res and out_res not in key_dir.resolve().parents:
        cand = (key_dir / "COMPILE_STATUS.json").resolve()
    else:
        cand = (out_res.parent / f"{out_res.name}_sealed" / "COMPILE_STATUS.json").resolve()
    if cand == out_res or out_res in cand.parents:
        raise SystemExit(
            f"[blind_bundle] error: COMPILE_STATUS.json must live outside judge-visible --out-dir: {cand}"
        )
    return cand


def render_bundle(
    title: str, subtitle: str, cases: list[dict[str, Any]],
    systems: list[tuple[str, str]], seed: int, has_ground_truth: bool,
    lang_tags: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    labels = [chr(ord("A") + i) for i in range(len(systems))]
    gt_note = (
        "Reference source excerpts are in `ground_truth.md` keyed by case ID."
        if has_ground_truth
        else "Strictly blind-only bundle (no ground-truth source attached)."
    )
    md = [
        f"# {title}", "", subtitle, "",
        f"- Cases: {len(cases)} | Systems: {', '.join(f'System {l}' for l in labels)} (independently shuffled per case).",
        f"- {gt_note}",
        "- Rate each system 0–10 on: `cf` (control flow), `expr` (expressions), `names` (types/naming), `faith` (faithfulness), `overall`.",
        "- Emit JSON: `{\"cases\":[{\"id\":\"case_01\",\"scores\":{\"A\":{\"cf\":8,\"expr\":7,\"names\":8,\"faith\":9,\"overall\":8},\"B\":{...},\"C\":{...}},\"winner\":\"B\",\"notes\":\"...\"}]}`",
        "",
    ]
    key_cases: list[dict[str, Any]] = []
    for c in cases:
        order = list(systems)
        random.Random(f"{seed}:{c['id']}").shuffle(order)
        mapping: dict[str, str] = {}
        md.extend([f"## {c['id']} — `{c['program']}` :: `{c['function']}` (`{c['arch']}`, `-{c['opt']}`)", ""])
        for lbl, (sname, field) in zip(labels, order):
            mapping[lbl] = sname
            fence = lang_tags.get(sname, "") if lang_tags else ""
            if "+" in fence or "," in fence:
                raise SystemExit(f"[blind_bundle] error: candidate `{sname}` must be strictly single-language (got `{fence}`)")
            md.extend([f"### System {lbl}", f"```{fence}", c[field], "```", ""])
        key_cases.append({k: c[k] for k in ("id", "suite", "program", "arch", "opt", "function")} | {"mapping": mapping})
    key_obj: dict[str, Any] = {
        "schema_version": 1, "title": title, "seed": seed, "labels": labels,
        "systems": [s[0] for s in systems], "cases": key_cases,
    }
    if lang_tags:
        key_obj["candidate_languages"] = {s[0]: lang_tags[s[0]] for s in systems if s[0] in lang_tags}
    return "\n".join(md) + "\n", key_obj


def validate_judgments(judgments: Any, key: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(judgments, dict) or not isinstance(judgments.get("cases"), list):
        raise SystemExit("[blind_bundle] error: judgments JSON must be an object with a `cases` list")
    key_by_id = {c["id"]: c for c in key["cases"]}
    by_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for idx, entry in enumerate(judgments["cases"]):
        if not isinstance(entry, dict):
            errors.append(f"cases[{idx}]: not an object")
            continue
        cid = entry.get("id")
        if not isinstance(cid, str) or cid not in key_by_id:
            errors.append(f"cases[{idx}]: unknown id `{cid}`")
            continue
        if cid in by_id:
            errors.append(f"{cid}: duplicate case")
            continue
        labels = set(key_by_id[cid]["mapping"])
        scores = entry.get("scores")
        if not isinstance(scores, dict) or set(scores) != labels:
            errors.append(f"{cid}: `scores` keys must be {sorted(labels)}")
            continue
        for lbl in sorted(labels):
            sc = scores[lbl]
            if not isinstance(sc, dict) or set(sc) != set(AXES):
                errors.append(f"{cid}.{lbl}: axes must be {list(AXES)}")
                continue
            for ax in AXES:
                v = sc[ax]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or not (0.0 <= float(v) <= 10.0):
                    errors.append(f"{cid}.{lbl}.{ax}: invalid score `{v}` (expected 0..10)")
        winner = entry.get("winner")
        if not isinstance(winner, str) or (winner not in labels and winner.lower() != "tie"):
            errors.append(f"{cid}: invalid winner `{winner}`")
        if "notes" in entry and not isinstance(entry["notes"], str):
            errors.append(f"{cid}: `notes` must be a string")
        by_id[cid] = entry
    missing = sorted(set(key_by_id) - set(by_id))
    if missing:
        errors.append(f"missing {len(missing)} case(s): {missing}")
    if errors:
        raise SystemExit(f"[blind_bundle] validation FAILED ({len(errors)} error(s)):\n  - " + "\n  - ".join(errors[:25]))
    return by_id


def unblind_summary(judgments: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
    by_id = validate_judgments(judgments, key)
    systems = list(key["systems"])
    arches = sorted({c["arch"] for c in key["cases"]})
    axis_vals = {s: {ax: [] for ax in AXES} for s in systems}
    wlt = {s: [0, 0, 0] for s in systems}
    h2h = {s: {t: [0, 0, 0] for t in systems if t != s} for s in systems}
    isa_ov = {a: {s: [] for s in systems} for a in arches}
    isa_wlt = {a: {s: [0, 0, 0] for s in systems} for a in arches}
    per_case: list[dict[str, Any]] = []

    for kc in key["cases"]:
        cid, arch, mapping, je = kc["id"], kc["arch"], kc["mapping"], by_id[kc["id"]]
        s_scores = {sn: {ax: float(je["scores"][lbl][ax]) for ax in AXES} for lbl, sn in mapping.items()}
        for sn, sc in s_scores.items():
            for ax in AXES:
                axis_vals[sn][ax].append(sc[ax])
            isa_ov[arch][sn].append(sc["overall"])
        win = "tie" if je["winner"].lower() == "tie" else mapping[je["winner"]]
        for s in systems:
            slot = 2 if win == "tie" else (0 if s == win else 1)
            wlt[s][slot] += 1
            isa_wlt[arch][s][slot] += 1
        for i, sa in enumerate(systems):
            for sb in systems[i + 1 :]:
                oa, ob = s_scores[sa]["overall"], s_scores[sb]["overall"]
                if oa > ob:
                    h2h[sa][sb][0] += 1; h2h[sb][sa][1] += 1
                elif oa < ob:
                    h2h[sa][sb][1] += 1; h2h[sb][sa][0] += 1
                else:
                    h2h[sa][sb][2] += 1; h2h[sb][sa][2] += 1
        per_case.append({"id": cid, "arch": arch, "program": kc["program"], "function": kc["function"], "winner": win, "scores": s_scores})

    return {
        "title": key.get("title", "Blind Judgment"),
        "seed": key.get("seed"),
        "case_count": len(key["cases"]),
        "systems": systems,
        "axes": {s: {ax: {"mean": round(statistics.mean(axis_vals[s][ax]), 3), "median": round(statistics.median(axis_vals[s][ax]), 3)} for ax in AXES} for s in systems},
        "overall_wlt": wlt,
        "head_to_head": h2h,
        "per_isa": {a: {s: {"mean_overall": round(statistics.mean(isa_ov[a][s]), 3), "n": len(isa_ov[a][s]), "wlt": isa_wlt[a][s]} for s in systems} for a in arches},
        "per_case": per_case,
    }


def format_score_markdown(res: dict[str, Any]) -> str:
    sys_list = res["systems"]
    out = [
        f"## Unblinded Summary — {res['title']} (n={res['case_count']})", "",
        "| System | CF | Expr | Names | Faith | Overall | W-L-T (Picked) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in sys_list:
        ax, (w, l, t) = res["axes"][s], res["overall_wlt"][s]
        cells = " | ".join(f"{ax[k]['mean']:.2f} / {ax[k]['median']:.1f}" for k in AXES)
        out.append(f"| **{s}** | {cells} | {w}-{l}-{t} |")
    out.extend(["", "### Head-to-Head (`overall`, row W-L-T vs col)", "", "| System | " + " | ".join(sys_list) + " |", "| --- | " + " | ".join(["---:"] * len(sys_list)) + " |"])
    for sa in sys_list:
        row = ["—" if sa == sb else f"{res['head_to_head'][sa][sb][0]}-{res['head_to_head'][sa][sb][1]}-{res['head_to_head'][sa][sb][2]}" for sb in sys_list]
        out.append(f"| **{sa}** | " + " | ".join(row) + " |")
    out.extend(["", "### Per-ISA Breakdown (Mean Overall, W-L-T)", "", "| ISA | n | " + " | ".join(sys_list) + " |", "| --- | ---: | " + " | ".join(["---:"] * len(sys_list)) + " |"])
    for arch, data in sorted(res["per_isa"].items()):
        n = next(iter(data.values()))["n"] if data else 0
        row = [f"{data[s]['mean_overall']:.2f} ({'-'.join(map(str, data[s]['wlt']))})" for s in sys_list]
        out.append(f"| `{arch}` | {n} | " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (dx * dy)) if (dx and dy) else None


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in set(a) | set(b))
    return (1.0 if po == 1.0 else 0.0) if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def cmd_compare(args: argparse.Namespace) -> int:
    ja = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
    jb = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
    la, lb = args.label_a, args.label_b
    ka_p, kb_p = args.key_a or args.key, args.key_b or args.key
    lines = [f"## Comparison: {la} vs {lb}", ""]
    if ka_p and kb_p:
        ra = unblind_summary(ja, json.loads(Path(ka_p).read_text(encoding="utf-8")))
        rb = unblind_summary(jb, json.loads(Path(kb_p).read_text(encoding="utf-8")))
        shared_sys = [s for s in ra["systems"] if s in rb["systems"]]
        lines.extend([
            f"| System | Δ CF | Δ Expr | Δ Names | Δ Faith | Δ Overall | W-L-T ({la} -> {lb}) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for s in shared_sys:
            ds = " | ".join(f"{rb['axes'][s][ax]['mean'] - ra['axes'][s][ax]['mean']:+.2f}" for ax in AXES)
            wa, wb = "-".join(map(str, ra["overall_wlt"][s])), "-".join(map(str, rb["overall_wlt"][s]))
            lines.append(f"| **{s}** | {ds} | {wa} -> {wb} |")
        pca, pcb = {c["id"]: c for c in ra["per_case"]}, {c["id"]: c for c in rb["per_case"]}
        sids = sorted(set(pca) & set(pcb))
        if sids:
            wa_l, wb_l = [pca[i]["winner"] for i in sids], [pcb[i]["winner"] for i in sids]
            agree, kap = sum(x == y for x, y in zip(wa_l, wb_l)), cohen_kappa(wa_l, wb_l)
            xs = [pca[i]["scores"][s]["overall"] for i in sids for s in shared_sys]
            ys = [pcb[i]["scores"][s]["overall"] for i in sids for s in shared_sys]
            mad = ", ".join(f"`{ax}`={statistics.mean(abs(pca[i]['scores'][s][ax] - pcb[i]['scores'][s][ax]) for i in sids for s in shared_sys):.2f}" for ax in AXES)
            rv = pearson(xs, ys)
            lines.extend([
                "",
                f"- Shared cases: {len(sids)} | Winner agreement: {agree}/{len(sids)} ({100.0 * agree / len(sids):.1f}%)" + (f" | Cohen's κ: {kap:.3f}" if kap is not None else ""),
                f"- Overall Pearson r: {rv:.3f}" if rv is not None else "- Overall Pearson r: n/a",
                f"- Mean |Δ| by axis: {mad}",
            ])
    else:
        ca = {c["id"]: c for c in ja.get("cases", []) if isinstance(c, dict) and "id" in c}
        cb = {c["id"]: c for c in jb.get("cases", []) if isinstance(c, dict) and "id" in c}
        sids = sorted(set(ca) & set(cb))
        if not sids:
            raise SystemExit("[blind_bundle] error: no overlapping case IDs to compare")
        wa_l, wb_l = [str(ca[i].get("winner", "")).lower() for i in sids], [str(cb[i].get("winner", "")).lower() for i in sids]
        agree, kap = sum(x == y for x, y in zip(wa_l, wb_l)), cohen_kappa(wa_l, wb_l)
        xs = [float(ca[i]["scores"][l]["overall"]) for i in sids for l in sorted(set(ca[i].get("scores", {})) & set(cb[i].get("scores", {})))]
        ys = [float(cb[i]["scores"][l]["overall"]) for i in sids for l in sorted(set(ca[i].get("scores", {})) & set(cb[i].get("scores", {})))]
        rv = pearson(xs, ys)
        lines.extend([
            "- Mode: raw-label agreement (pass `--key` or `--key-a`/`--key-b` for unblinded deltas)",
            f"- Shared cases: {len(sids)} | Winner agreement: {agree}/{len(sids)} ({100.0 * agree / len(sids):.1f}%)" + (f" | Cohen's κ: {kap:.3f}" if kap is not None else ""),
            f"- Overall Pearson r: {rv:.3f}" if rv is not None else "- Overall Pearson r: n/a",
        ])
    md = "\n".join(lines) + "\n"
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    if not args.out_dir:
        raise SystemExit("[blind_bundle] error: --out-dir <dir> is required")
    assert_no_nested_blind_review(args.out_dir)
    if args.key_dir:
        assert_no_nested_blind_review(args.key_dir)
    key_dir = args.key_dir or args.out_dir
    status_path = resolve_compile_status_path(args.out_dir, key_dir, args.compile_status_out)
    processors_dir = resolve_processors_dir(args.processors_dir)
    if not args.gondeli_bin or not args.gondeli_bin.is_file():
        raise SystemExit("[blind_bundle] error: --gondeli-bin <path> is required and must exist")

    single_lang_3way = args.mode == "3way-single-lang"
    if args.stripped and not single_lang_3way:
        raise SystemExit("[blind_bundle] error: --stripped requires --mode 3way-single-lang (Kuna selects by symbol name)")
    kuna_specs = None if single_lang_3way else resolve_kuna_specs(args.kuna_specs)

    default_cases = CASES_27 if single_lang_3way else DEFAULT_CASES
    spec = json.loads(args.spec.read_text(encoding="utf-8")) if args.spec else default_cases
    if not isinstance(spec, list) or not spec:
        raise SystemExit("[blind_bundle] error: case spec must be a non-empty JSON list")

    cc_bin: str | None = None
    rustc_bin: str | None = None
    if args.check_compile:
        cc_bin = shutil.which("cc") or shutil.which("gcc")
        rustc_bin = shutil.which("rustc")
        if not cc_bin or not rustc_bin:
            raise SystemExit(
                f"[blind_bundle] error: --check-compile requires `cc`/`gcc` (got {cc_bin}) and `rustc` (got {rustc_bin})"
            )

    targets: dict[Path, set[str]] = {}
    sym_map: dict[Path, dict[str, int]] = {}
    resolved: list[dict[str, Any]] = []
    elf_suffix = ".stripped.elf" if args.stripped else ".elf"
    for raw in spec:
        suite, prog, arch, fn = raw["suite"], raw["program"], raw["arch"], raw["function"]
        opt = raw.get("opt", "O2").lstrip("-")
        comp = ARCH_COMPILER.get(arch)
        if not comp:
            raise SystemExit(f"[blind_bundle] error: unsupported arch `{arch}` in {raw['id']}")
        opt_dir = (args.corpus_dir if suite == "core" else args.varied_dir) / comp / opt
        bp = (opt_dir / f"{prog}{elf_suffix}").resolve()
        sp = ((args.corpus_src_dir if suite == "core" else args.varied_src_dir) / f"{prog}.c").resolve()
        if not bp.is_file():
            raise SystemExit(f"[blind_bundle] error: missing binary for {raw['id']}: {bp}")
        if not sp.is_file():
            raise SystemExit(f"[blind_bundle] error: missing source for {raw['id']}: {sp}")
        targets.setdefault(bp, set()).add(fn)
        if bp not in sym_map:
            if args.stripped:
                # Resolve target addresses solely from the sibling unstripped ELF; never pass it to engines.
                sym_src = (opt_dir / f"{prog}.elf").resolve()
                if not sym_src.is_file():
                    raise SystemExit(f"[blind_bundle] error: --stripped requires sibling {sym_src} for address lookup")
                sym_map[bp] = discover_elf_symbols(sym_src)
            else:
                sym_map[bp] = discover_elf_symbols(bp)
        if args.stripped and fn not in sym_map[bp]:
            raise SystemExit(f"[blind_bundle] error: symbol `{fn}` not found in sibling {prog}.elf for {raw['id']}")
        resolved.append({**raw, "opt": opt, "bin_path": bp, "src_path": sp})

    gondeli_sha = file_sha256(args.gondeli_bin)
    print(
        f"[blind_bundle] collecting {len(resolved)} case(s) across {len(targets)} unique binaries "
        f"(mode={args.mode}, stripped={args.stripped})..."
    )
    ghidra_out = run_ghidra_batch(targets, sym_map, args.cache_dir, args.timeout, stripped=args.stripped)
    kuna_out = (
        {}
        if single_lang_3way
        else run_kuna_batch(targets, kuna_specs, args.cache_dir, args.timeout, stripped=args.stripped)  # type: ignore[arg-type]
    )

    check_mode = "syntax_only" if args.check_compile else "non_empty_only"
    assembled: list[dict[str, Any]] = []
    compile_status_rows: list[dict[str, Any]] = []
    for c in resolved:
        bp, fn = c["bin_path"], c["function"]
        g_c, g_rs = run_gondeli_case(
            args.gondeli_bin, bp, c["arch"], fn, sym_map[bp].get(fn),
            processors_dir, args.sleigh_cache, args.cache_dir, max(60, args.timeout * 2),
            stripped=args.stripped,
        )
        gh_c = ghidra_out.get((bp, fn))
        if not gh_c:
            raise SystemExit(f"[blind_bundle] error: Ghidra missing code for {c['id']} ({bp.name}:{fn})")
        row: dict[str, Any] = {
            **c,
            "gondeli_c": sanitize_code(g_c, fn),
            "gondeli_rs": sanitize_code(g_rs, fn),
            "ghidra_c": sanitize_code(gh_c, fn),
        }
        raw_codes: dict[str, tuple[str, str]] = {
            "gondeli_c": ("c", g_c),
            "gondeli_rs": ("rs", g_rs),
            "ghidra_c": ("c", gh_c),
        }
        status_entry: dict[str, Any] = {
            "id": c["id"], "arch": c["arch"], "opt": c["opt"], "program": c["program"], "function": fn,
            "gondeli_c_ok": bool(g_c.strip()), "gondeli_rs_ok": bool(g_rs.strip()), "ghidra_c_ok": bool(gh_c.strip()),
        }
        if not single_lang_3way:
            ku_c = kuna_out.get((bp, fn))
            if not ku_c:
                raise SystemExit(f"[blind_bundle] error: Kuna missing code for {c['id']} ({bp.name}:{fn})")
            row["kuna_c"] = sanitize_code(ku_c, fn)
            raw_codes["kuna_c"] = ("c", ku_c)
            status_entry["kuna_c_ok"] = bool(ku_c.strip())
        status_entry["check_mode"] = check_mode
        status_entry["non_empty"] = {k: bool(src.strip()) for k, (_, src) in raw_codes.items()}
        if args.check_compile and cc_bin and rustc_bin:
            syn_ok: dict[str, bool | None] = {}
            syn_err: dict[str, str] = {}
            for k, (lang, src) in raw_codes.items():
                ok_flag, err_msg = (
                    check_rs_syntax(src, rustc_bin, args.timeout)
                    if lang == "rs"
                    else check_c_syntax(src, cc_bin, args.timeout)
                )
                syn_ok[k] = ok_flag
                if err_msg:
                    syn_err[k] = err_msg
            status_entry["syntax_ok"] = syn_ok
            status_entry["syntax_errors"] = syn_err
        else:
            status_entry["syntax_ok"] = {k: None for k in raw_codes}
        assembled.append(row)
        compile_status_rows.append(status_entry)

    want_gt = bool(args.include_ground_truth or single_lang_3way) and not bool(args.blind_only)
    gt_excerpts = {
        c["id"]: redact_gt_excerpt(extract_c_excerpt(c["src_path"], c["suite"], c["function"]))
        for c in assembled
    }
    gt_literals: set[str] = set()
    for ex in gt_excerpts.values():
        gt_literals.update(extract_string_literals(ex))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    if single_lang_3way:
        bundle_3way_md, key_3way = render_bundle(
            "Blind 3-Way Single-Language Decompiler Evaluation",
            "Three anonymized single-language candidates per function (one Rust `.rs`, two C11 `.c`). "
            "Each candidate contains strictly one language. Do not consult sealed answer keys.",
            assembled,
            [("gondeli_rs", "gondeli_rs"), ("gondeli_c", "gondeli_c"), ("ghidra_c", "ghidra_c")],
            args.seed,
            want_gt,
            lang_tags={"gondeli_rs": "rust", "gondeli_c": "c", "ghidra_c": "c"},
        )
        if args.stripped:
            key_3way["stripped"] = True
        assert_no_leaks("bundle_3way.md", bundle_3way_md, allowed_literals=gt_literals)
        (args.out_dir / "bundle_3way.md").write_text(bundle_3way_md, encoding="utf-8")
        (key_dir / "key_3way.json").write_text(json.dumps(key_3way, indent=2) + "\n", encoding="utf-8")
    else:
        bundle_c_md, key_c = render_bundle(
            "Blind 3-Way Decompiler Evaluation (C11)",
            "Three anonymized C11 decompilations per function. Do not consult sealed answer keys.",
            assembled, [("gondeli_c", "gondeli_c"), ("ghidra_c", "ghidra_c"), ("kuna_c", "kuna_c")],
            args.seed, want_gt,
        )
        bundle_rs_md, key_rs = render_bundle(
            "Blind 3-Way Decompiler Evaluation (Rust vs C11)",
            "Three anonymized decompilations per function (one Rust emitter, two C11 emitters). Do not consult sealed answer keys.",
            assembled, [("gondeli_rs", "gondeli_rs"), ("ghidra_c", "ghidra_c"), ("kuna_c", "kuna_c")],
            args.seed + 1, want_gt,
        )
        if args.stripped:
            key_c["stripped"] = True
            key_rs["stripped"] = True
        assert_no_leaks("bundle_c.md", bundle_c_md, allowed_literals=gt_literals)
        assert_no_leaks("bundle_rs.md", bundle_rs_md, allowed_literals=gt_literals)
        (args.out_dir / "bundle_c.md").write_text(bundle_c_md, encoding="utf-8")
        (args.out_dir / "bundle_rs.md").write_text(bundle_rs_md, encoding="utf-8")
        (key_dir / "key_c.json").write_text(json.dumps(key_c, indent=2) + "\n", encoding="utf-8")
        (key_dir / "key_rs.json").write_text(json.dumps(key_rs, indent=2) + "\n", encoding="utf-8")

    status_payload: dict[str, Any] = {
        "schema_version": 1,
        "mode": args.mode,
        "stripped": bool(args.stripped),
        "check_mode": check_mode,
        "compiler_checked": bool(args.check_compile),
        "ok_field_meaning": "non_empty_only (legacy compatibility; does not indicate compilation)",
        "syntax_tools": (
            {
                "c": f"{Path(cc_bin).name} -std=c11 -fsyntax-only",
                "rs": f"{Path(rustc_bin).name} --edition 2024 --crate-type lib --emit=metadata",
            }
            if (args.check_compile and cc_bin and rustc_bin)
            else None
        ),
        "gondeli_bin_sha256": gondeli_sha,
        "total": len(compile_status_rows),
        "cases": compile_status_rows,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status_payload, indent=2) + "\n", encoding="utf-8")

    if want_gt:
        gt = [
            "# Ground-Truth C11 Source Excerpts", "",
            "Keyed by case ID for faithfulness verification. Corpus fixture string literals are redacted to `sample` consistently across all anonymized systems and excerpts.", "",
        ]
        for c in assembled:
            gt.extend([
                f"## {c['id']} — `{c['program']}` :: `{c['function']}` (`{c['arch']}`, `-{c['opt']}`)", "",
                "```c", gt_excerpts[c["id"]], "```", "",
            ])
        (args.out_dir / "ground_truth.md").write_text("\n".join(gt) + "\n", encoding="utf-8")

    print(
        f"[blind_bundle] OK: mode={args.mode} cases={len(assembled)} seed={args.seed} "
        f"leaks=0 ground_truth={want_gt} out={args.out_dir} status={status_path}"
    )
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Generate, score, and compare blind decompiler judge bundles.")
    p.add_argument("--mode", default="dual", choices=("dual", "3way-single-lang"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--key-dir", type=Path, default=None)
    p.add_argument("--compile-status-out", type=Path, default=None)
    p.add_argument("--gondeli-bin", type=Path, default=None)
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--sleigh-cache", type=Path, default=None)
    p.add_argument("--kuna-specs", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--varied-dir", type=Path, default=eval_dir / "corpus_varied_out")
    p.add_argument("--corpus-src-dir", type=Path, default=eval_dir / "corpus_gen/src")
    p.add_argument("--varied-src-dir", type=Path, default=eval_dir / "corpus_varied/src")
    p.add_argument("--spec", type=Path, default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--timeout", type=int, default=45)
    p.add_argument(
        "--stripped",
        action="store_true",
        help="Opt-in: evaluate {program}.stripped.elf (addresses resolved from sibling {program}.elf) under an isolated cache namespace.",
    )
    p.add_argument(
        "--check-compile",
        action="store_true",
        help="Opt-in: run `cc -std=c11 -fsyntax-only` and `rustc --edition 2024 --crate-type lib --emit=metadata` to populate `syntax_ok` in COMPILE_STATUS.json.",
    )
    gt = p.add_mutually_exclusive_group()
    gt.add_argument("--include-ground-truth", action="store_true")
    gt.add_argument("--blind-only", action="store_true")
    p.add_argument("--score-judgments", type=Path, default=None)
    p.add_argument("--key", type=Path, default=None)
    p.add_argument("--compare", nargs=2, metavar=("JUDGMENTS_A", "JUDGMENTS_B"))
    p.add_argument("--key-a", type=Path, default=None)
    p.add_argument("--key-b", type=Path, default=None)
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--markdown-out", type=Path, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.score_judgments:
        if not args.key or not args.key.is_file():
            raise SystemExit("[blind_bundle] error: --score-judgments requires --key <answer_key.json>")
        res = unblind_summary(
            json.loads(args.score_judgments.read_text(encoding="utf-8")),
            json.loads(args.key.read_text(encoding="utf-8")),
        )
        md = format_score_markdown(res)
        if args.markdown_out:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(md, encoding="utf-8")
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(md)
        return 0
    if args.compare:
        return cmd_compare(args)
    return cmd_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
