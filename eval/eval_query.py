#!/usr/bin/env python3
"""Clean-room T5 GNDQL, CWE precision/recall, symbex, and F0-F5 benchmark harness.

Evaluates `gndli-query` via its `gndql` CLI across:
1. `eval/corpus_out/` binaries (CWE-121/190/134/416/078 precision/recall, F1-only
   fidelity enforcement, optional byte-identical determinism, optional F0 check).
2. Self-contained tricky safe-vs-vulnerable C11 fixtures (compiled on the fly when
   `gcc` is available), including `_FORTIFY_SOURCE=2` (`__printf_chk`) and tail calls.
3. Adversarial `GNDQL` CLI checks (malformed syntax, deep nesting, unstratified
   negation/aggregation cycles, unsafe variables, cyclic `+`/`*` transitive closure,
   and Cartesian blowup bounded by wall-clock & RSS).
4. Optional `cargo test -p gndli-query`, `wasm32-unknown-unknown` build check,
   permissive-license audit, and stray `z3` process check.

SLEIGH processor specs are resolved strictly from `--processors-dir`, `--sleigh-cache`,
or the `GONDELI_SLEIGH_DIR` environment variable (no implicit sibling-directory lookup).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SECURITY_CWES: tuple[str, ...] = (
    "CWE-121",
    "CWE-190",
    "CWE-134",
    "CWE-416",
    "CWE-078",
)

FORBIDDEN_LICENSES_RE = re.compile(
    "".join([r"\b(?:A?L?", "GPL|", "MPL|CDDL|EPL|EUPL|SSPL|CPOL|BUSL|CC-BY-SA)\b"]),
    re.I,
)
BANNED_CRATES = frozenset({"egglog", "im-rc", "sized-chunks", "bitmaps"})


@dataclass(frozen=True)
class CustomFixtureSpec:
    """Minimal self-contained C11 fixture probing a specific CWE precision/recall edge."""

    name: str
    expected_cwes: tuple[str, ...]
    cflags: tuple[str, ...]
    source: str
    kind: str  # "safe" or "vuln"


_SRC_CWE134_SAFE = (
    "#include <stdio.h>\n"
    "__attribute__((noinline)) void show(const char *s) {\n"
    '    char buf[64]; snprintf(buf, sizeof(buf), "%s", s); printf("%s\\n", buf);\n'
    "}\n"
    "int main(int argc, char **argv) { if (argc > 1) show(argv[1]); return 0; }\n"
)
_SRC_CWE134_SAFE_FMT = (
    "#include <stdio.h>\n"
    "__attribute__((noinline)) void show(const char *s, int n) {\n"
    '    char buf[64]; snprintf(buf, sizeof(buf), "k=%d v=%s", n, s); printf("out=%s\\n", buf);\n'
    "}\n"
    "int main(int argc, char **argv) { if (argc > 1) show(argv[1], argc); return 0; }\n"
)
_SRC_CWE134_VULN = (
    "#include <stdio.h>\n"
    "__attribute__((noinline)) void show(const char *s) { printf(s); }\n"
    "int main(int argc, char **argv) { if (argc > 1) show(argv[1]); return 0; }\n"
)
_SRC_CWE121_SAFE = (
    "#include <stdio.h>\n#include <string.h>\n"
    "__attribute__((noinline)) int copy_const(void) {\n"
    '    char buf[32]; strcpy(buf, "const"); memcpy(buf + 8, "short", 5);\n'
    "    buf[13] = '\\0'; return buf[0] + buf[8];\n"
    "}\n"
    'int main(void) { printf("%d\\n", copy_const()); return 0; }\n'
)
_SRC_CWE121_VULN = (
    "#include <stdio.h>\n#include <string.h>\n"
    "__attribute__((noinline)) int copy_user(const char *src) {\n"
    "    char buf[16]; strcpy(buf, src); return buf[0];\n"
    "}\n"
    'int main(int argc, char **argv) { if (argc > 1) printf("%d\\n", copy_user(argv[1])); return 0; }\n'
)
_SRC_CWE121_SPRINTF = (
    "#include <stdio.h>\n"
    '__attribute__((noinline)) int fmt(const char *s) { char buf[16]; return sprintf(buf, "hi %s", s); }\n'
    "int main(int argc, char **argv) { return argc > 1 ? fmt(argv[1]) : 0; }\n"
)
_SRC_CWE416_SAFE = (
    "#include <stdio.h>\n#include <stdlib.h>\n"
    "__attribute__((noinline)) int realloc_after_free(void) {\n"
    "    int *p = (int *)malloc(16); if (!p) return 0; *p = 7; free(p);\n"
    "    p = (int *)malloc(16); if (!p) return 0; *p = 1; int v = *p; free(p); return v;\n"
    "}\n"
    'int main(void) { printf("%d\\n", realloc_after_free()); return 0; }\n'
)
_SRC_CWE416_VULN = (
    "#include <stdio.h>\n#include <stdlib.h>\n"
    "__attribute__((noinline)) int uaf(int flag) {\n"
    "    int *p = (int *)malloc(16); if (!p) return 0; *p = 7; free(p);\n"
    "    if (flag) { *p = 1; return *p; } return 0;\n"
    "}\n"
    'int main(int argc, char **argv) { (void)argv; printf("%d\\n", uaf(argc > 99)); return 0; }\n'
)
_SRC_CWE416_DBL = (
    "#include <stdlib.h>\n"
    "__attribute__((noinline)) void dbl(int flag) {\n"
    "    int *p = (int *)malloc(16); if (!p) return; free(p); if (flag) free(p);\n"
    "}\n"
    "int main(int argc, char **argv) { (void)argv; dbl(argc > 99); return 0; }\n"
)
_SRC_CWE078_SAFE = (
    "#include <stdlib.h>\n"
    '__attribute__((noinline)) int run_safe(int f) { return f ? system("/bin/true") : 0; }\n'
    "int main(int argc, char **argv) { (void)argv; return run_safe(argc > 99); }\n"
)
_SRC_CWE078_VULN = (
    "#include <stdlib.h>\n"
    "__attribute__((noinline)) int run_v(const char *c, int f) { return f ? system(c) : 0; }\n"
    "int main(int argc, char **argv) { return argc > 1 ? run_v(argv[1], argc > 99) : 0; }\n"
)
_SRC_CWE190_SAFE = (
    "#include <stdio.h>\n#include <stdlib.h>\nvolatile char *g_sink;\n"
    "__attribute__((noinline)) int alloc_c(void) {\n"
    "    char *p = (char *)malloc(64); if (!p) return 0;\n"
    "    p[0] = 42; g_sink = p; int v = *g_sink; free(p); return v;\n"
    "}\n"
    'int main(void) { printf("%d\\n", alloc_c()); return 0; }\n'
)
_SRC_CWE190_VULN = (
    "#include <stdio.h>\n#include <stdlib.h>\nvolatile char *g_sink;\n"
    "__attribute__((noinline)) int alloc_nm(size_t n, size_t m) {\n"
    "    char *p = (char *)malloc(n * m); if (!p) return 0;\n"
    "    p[0] = 1; g_sink = p; int v = *g_sink; free(p); return v;\n"
    "}\n"
    "int main(int argc, char **argv) {\n"
    '    if (argc > 99) printf("%d\\n", alloc_nm(strtoul(argv[1], NULL, 10), strtoul(argv[2], NULL, 10)));\n'
    "    return 0;\n"
    "}\n"
)

CUSTOM_FIXTURES: tuple[CustomFixtureSpec, ...] = (
    CustomFixtureSpec("cwe134_safe_O0", (), ("-O0", "-fno-builtin", "-g"), _SRC_CWE134_SAFE, "safe"),
    CustomFixtureSpec("cwe134_safe_O2", (), ("-O2", "-fno-builtin", "-U_FORTIFY_SOURCE", "-g"), _SRC_CWE134_SAFE, "safe"),
    CustomFixtureSpec("cwe134_safe_fortify", (), ("-O2", "-D_FORTIFY_SOURCE=2", "-g"), _SRC_CWE134_SAFE_FMT, "safe"),
    CustomFixtureSpec("cwe134_vuln_O0", ("CWE-134",), ("-O0", "-fno-builtin", "-Wno-format-security", "-g"), _SRC_CWE134_VULN, "vuln"),
    CustomFixtureSpec("cwe134_vuln_O2_tail", ("CWE-134",), ("-O2", "-fno-builtin", "-U_FORTIFY_SOURCE", "-Wno-format-security", "-g"), _SRC_CWE134_VULN, "vuln"),
    CustomFixtureSpec("cwe134_vuln_fortify", ("CWE-134",), ("-O2", "-D_FORTIFY_SOURCE=2", "-Wno-format-security", "-g"), _SRC_CWE134_VULN, "vuln"),
    CustomFixtureSpec("cwe121_safe_O0", (), ("-O0", "-fno-builtin", "-g"), _SRC_CWE121_SAFE, "safe"),
    CustomFixtureSpec("cwe121_safe_O2", (), ("-O2", "-fno-builtin", "-U_FORTIFY_SOURCE", "-g"), _SRC_CWE121_SAFE, "safe"),
    CustomFixtureSpec("cwe121_vuln_O0", ("CWE-121",), ("-O0", "-fno-builtin", "-g"), _SRC_CWE121_VULN, "vuln"),
    CustomFixtureSpec("cwe121_vuln_O2", ("CWE-121",), ("-O2", "-fno-builtin", "-U_FORTIFY_SOURCE", "-g"), _SRC_CWE121_VULN, "vuln"),
    CustomFixtureSpec("cwe121_vuln_fortify", ("CWE-121",), ("-O2", "-D_FORTIFY_SOURCE=2", "-g"), _SRC_CWE121_VULN, "vuln"),
    CustomFixtureSpec("cwe121_sprintf_vuln_O0", ("CWE-121",), ("-O0", "-fno-builtin", "-g"), _SRC_CWE121_SPRINTF, "vuln"),
    CustomFixtureSpec("cwe416_safe_O0", (), ("-O0", "-fno-builtin", "-g"), _SRC_CWE416_SAFE, "safe"),
    CustomFixtureSpec("cwe416_safe_O2", (), ("-O2", "-fno-builtin", "-g"), _SRC_CWE416_SAFE, "safe"),
    CustomFixtureSpec("cwe416_vuln_O0", ("CWE-416",), ("-O0", "-fno-builtin", "-Wno-use-after-free", "-g"), _SRC_CWE416_VULN, "vuln"),
    CustomFixtureSpec("cwe416_vuln_O2", ("CWE-416",), ("-O2", "-fno-builtin", "-Wno-use-after-free", "-g"), _SRC_CWE416_VULN, "vuln"),
    CustomFixtureSpec("cwe416_double_free_O0", ("CWE-416",), ("-O0", "-fno-builtin", "-Wno-use-after-free", "-g"), _SRC_CWE416_DBL, "vuln"),
    CustomFixtureSpec("cwe416_double_free_O2_tail", ("CWE-416",), ("-O2", "-fno-builtin", "-Wno-use-after-free", "-g"), _SRC_CWE416_DBL, "vuln"),
    CustomFixtureSpec("cwe078_safe_O0", (), ("-O0", "-g"), _SRC_CWE078_SAFE, "safe"),
    CustomFixtureSpec("cwe078_safe_O2", (), ("-O2", "-fno-builtin", "-g"), _SRC_CWE078_SAFE, "safe"),
    CustomFixtureSpec("cwe078_vuln_O0", ("CWE-078",), ("-O0", "-g"), _SRC_CWE078_VULN, "vuln"),
    CustomFixtureSpec("cwe078_vuln_O2_tail", ("CWE-078",), ("-O2", "-g"), _SRC_CWE078_VULN, "vuln"),
    CustomFixtureSpec("cwe190_safe_O0", (), ("-O0", "-g"), _SRC_CWE190_SAFE, "safe"),
    CustomFixtureSpec("cwe190_vuln_mul_O0", ("CWE-190",), ("-O0", "-g"), _SRC_CWE190_VULN, "vuln"),
    CustomFixtureSpec("cwe190_vuln_mul_O2", ("CWE-190",), ("-O2", "-g"), _SRC_CWE190_VULN, "vuln"),
)


@dataclass
class ScanRecord:
    """Result of scanning a single ELF binary with `gndql --cwe-scan`."""

    key: str
    arch: str
    opt: str
    stripped: bool
    expected_cwes: list[str]
    found_cwes: list[str]
    structural_rules: list[str]
    total_findings: int
    bad_fidelity: int
    fact_count: int
    fact_digest: str
    wall_ms: float
    deterministic: bool | None = None
    f0_passed: bool | None = None
    error: str | None = None


@dataclass
class ConfusionSummary:
    """Precision/recall summary for a slice of scanned binaries."""

    label: str
    binaries: int = 0
    errors: int = 0
    bad_fidelity: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn_binaries: int = 0
    clean_binaries: int = 0
    det_checked: int = 0
    det_passed: int = 0
    f0_checked: int = 0
    f0_passed: int = 0
    wall_ms: float = 0.0
    per_cwe: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        prec = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0
        rec = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        d = asdict(self)
        d["precision"] = round(prec, 4)
        d["recall"] = round(rec, 4)
        d["f1"] = round(f1, 4)
        d["wall_ms"] = round(self.wall_ms, 2)
        return d


def select_corpus_items(
    manifest: dict[str, Any],
    corpus_dir: Path,
    arches: set[str],
    opts: set[str],
    programs: set[str] | None,
    stripped: str,
) -> list[dict[str, Any]]:
    """Select corpus artifacts matching CLI filters in deterministic order."""
    prog_cwe = {str(p["name"]): p.get("cwe") for p in manifest.get("programs", [])}
    items: list[dict[str, Any]] = []
    for art in manifest.get("artifacts", []):
        arch = str(art["arch"])
        opt = str(art["opt"])
        prog = str(art["program"])
        is_str = bool(art["stripped"])
        if arch not in arches or opt not in opts:
            continue
        if programs is not None and prog not in programs:
            continue
        if stripped == "false" and is_str:
            continue
        if stripped == "true" and not is_str:
            continue
        bin_path = corpus_dir / str(art["path"])
        if not bin_path.is_file():
            continue
        cwe = prog_cwe.get(prog)
        items.append(
            {
                "key": f"{arch}/{opt.lstrip('-')}/{prog}{'.stripped' if is_str else ''}",
                "arch": arch,
                "opt": opt,
                "program": prog,
                "stripped": is_str,
                "bin_path": bin_path,
                "expected_cwes": [str(cwe)] if cwe else [],
            }
        )
    items.sort(key=lambda x: x["key"])
    return items


def run_gndql_scan(
    gndql_bin: Path,
    bin_path: Path,
    processors_dir: Path | None,
    sleigh_cache: Path | None,
    check_det: bool,
    check_f0: bool,
    timeout: int,
    extra_meta: dict[str, Any],
) -> ScanRecord:
    """Invoke `gndql --cwe-scan --json` (never passing bare `--lang` without compiler)."""
    cmd = [str(gndql_bin), "--cwe-scan", "--binary", str(bin_path), "--json"]
    if check_f0:
        cmd.append("--verify-f0")
    if processors_dir is not None:
        cmd += ["--processors-dir", str(processors_dir)]
    if sleigh_cache is not None:
        cmd += ["--cache", str(sleigh_cache)]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return ScanRecord(
            key=extra_meta["key"],
            arch=extra_meta["arch"],
            opt=extra_meta["opt"],
            stripped=extra_meta["stripped"],
            expected_cwes=list(extra_meta["expected_cwes"]),
            found_cwes=[],
            structural_rules=[],
            total_findings=0,
            bad_fidelity=0,
            fact_count=0,
            fact_digest="",
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=f"timeout after {timeout}s",
        )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()[-300:]
        return ScanRecord(
            key=extra_meta["key"],
            arch=extra_meta["arch"],
            opt=extra_meta["opt"],
            stripped=extra_meta["stripped"],
            expected_cwes=list(extra_meta["expected_cwes"]),
            found_cwes=[],
            structural_rules=[],
            total_findings=0,
            bad_fidelity=0,
            fact_count=0,
            fact_digest="",
            wall_ms=round(wall_ms, 2),
            error=f"rc={proc.returncode}: {err}",
        )

    det_ok: bool | None = None
    if check_det:
        try:
            proc2 = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
            det_ok = proc2.returncode == 0 and proc2.stdout == proc.stdout
        except subprocess.TimeoutExpired:
            det_ok = False

    try:
        data = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ScanRecord(
            key=extra_meta["key"],
            arch=extra_meta["arch"],
            opt=extra_meta["opt"],
            stripped=extra_meta["stripped"],
            expected_cwes=list(extra_meta["expected_cwes"]),
            found_cwes=[],
            structural_rules=[],
            total_findings=0,
            bad_fidelity=0,
            fact_count=0,
            fact_digest="",
            wall_ms=round(wall_ms, 2),
            deterministic=det_ok,
            error=f"invalid json: {exc}",
        )

    findings = data.get("findings", [])
    bad_fid = sum(1 for f in findings if f.get("fidelity") != "F1")
    sec_set = sorted({str(f.get("rule_id")) for f in findings if f.get("rule_id") in SECURITY_CWES})
    struct_set = sorted(
        {str(f.get("rule_id")) for f in findings if f.get("rule_id") not in SECURITY_CWES}
    )

    f0_ok: bool | None = None
    if check_f0:
        f0 = data.get("f0")
        status = f0.get("status") if isinstance(f0, dict) else None
        f0_ok = isinstance(status, dict) and "Pass" in status

    return ScanRecord(
        key=extra_meta["key"],
        arch=extra_meta["arch"],
        opt=extra_meta["opt"],
        stripped=extra_meta["stripped"],
        expected_cwes=sorted(extra_meta["expected_cwes"]),
        found_cwes=sec_set,
        structural_rules=struct_set,
        total_findings=len(findings),
        bad_fidelity=bad_fid,
        fact_count=int(data.get("fact_count", 0)),
        fact_digest=str(data.get("fact_digest", "")),
        wall_ms=round(wall_ms, 2),
        deterministic=det_ok,
        f0_passed=f0_ok,
    )


def summarize_records(label: str, records: list[ScanRecord]) -> ConfusionSummary:
    """Aggregate binary scan records into precision/recall confusion metrics."""
    s = ConfusionSummary(
        label=label,
        per_cwe={c: {"tp": 0, "fp": 0, "fn": 0} for c in SECURITY_CWES},
    )
    for r in records:
        s.binaries += 1
        s.wall_ms += r.wall_ms
        if r.error:
            s.errors += 1
            continue
        s.bad_fidelity += r.bad_fidelity
        if r.deterministic is not None:
            s.det_checked += 1
            if r.deterministic:
                s.det_passed += 1
        if r.f0_passed is not None:
            s.f0_checked += 1
            if r.f0_passed:
                s.f0_passed += 1
        exp = set(r.expected_cwes)
        got = set(r.found_cwes)
        if not exp:
            s.clean_binaries += 1
            if not got:
                s.tn_binaries += 1
        for cwe in SECURITY_CWES:
            in_exp = cwe in exp
            in_got = cwe in got
            if in_exp and in_got:
                s.tp += 1
                s.per_cwe[cwe]["tp"] += 1
            elif not in_exp and in_got:
                s.fp += 1
                s.per_cwe[cwe]["fp"] += 1
            elif in_exp and not in_got:
                s.fn += 1
                s.per_cwe[cwe]["fn"] += 1
    return s


def run_custom_fixtures(
    gndql_bin: Path,
    processors_dir: Path | None,
    sleigh_cache: Path | None,
    check_det: bool,
    timeout: int,
) -> tuple[list[ScanRecord], list[str]]:
    """Compile and scan embedded safe-vs-vulnerable C11 fixtures in a temp directory."""
    gcc = shutil.which("gcc")
    if not gcc:
        return [], ["gcc not found in PATH; skipped custom fixtures"]
    records: list[ScanRecord] = []
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="gndli_eval_q_") as td:
        tmp = Path(td)
        for spec in CUSTOM_FIXTURES:
            src_path = tmp / f"{spec.name}.c"
            bin_path = tmp / f"{spec.name}.elf"
            src_path.write_text(spec.source, encoding="utf-8")
            cc = subprocess.run(
                [gcc, *spec.cflags, str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if cc.returncode != 0:
                notes.append(f"compile failed for {spec.name}: {cc.stderr.strip()[-160:]}")
                continue
            rec = run_gndql_scan(
                gndql_bin,
                bin_path,
                processors_dir,
                sleigh_cache,
                check_det,
                False,
                timeout,
                {
                    "key": f"custom/{spec.name}",
                    "arch": "x86_64",
                    "opt": next((f for f in spec.cflags if f.startswith("-O")), "-O0"),
                    "stripped": False,
                    "expected_cwes": list(spec.expected_cwes),
                },
            )
            records.append(rec)
    return records, notes


def run_cli_adversarial_queries(gndql_bin: Path, timeout: int) -> list[dict[str, Any]]:
    """Run adversarial GNDQL query tests against `gndql --query` (zero crashes, bounded DoS)."""
    cases: list[tuple[str, str, str]] = [
        ("parse_deep_nesting", "select X from " + "(" * 200 + "a(X)" + ")" * 200 + ".", "ParseError"),
        ("parse_unclosed_quote", 'fact a("unterminated).', "ParseError"),
        ("parse_unclosed_comment", "/* unterminated", "ParseError"),
        ("parse_huge_int", "fact a(" + "9" * 400 + ").", "ParseError"),
        ("parse_dup_dot", "fact a(1)..", "ParseError"),
        ("parse_non_ascii_ident", "fact caf\u00e9(1).", "ParseError"),
        ("unstrat_self_neg", "rule p(X) :- q(X), not p(X).", "UnstratifiableNegation"),
        (
            "unstrat_3cycle",
            "rule p(X) :- q(X). rule q(X) :- b(X), not r(X). rule r(X) :- p(X).",
            "UnstratifiableNegation",
        ),
        ("unstrat_agg_self", "rule p(X, count()) :- p(X, _).", "UnstratifiableNegation"),
        ("unsafe_head_var", "rule p(X) :- q(Y).", "UnsafeVariable"),
        ("unsafe_neg_only", "rule p(X) :- not q(X).", "UnsafeVariable"),
        ("unsafe_cmp_only", "rule p(X) :- X > 5.", "UnsafeVariable"),
    ]
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="gndli_eval_gndql_") as td:
        tmp = Path(td)
        for name, src, expected_err in cases:
            qf = tmp / f"{name}.gndql"
            qf.write_text(src, encoding="utf-8")
            t0 = time.perf_counter()
            p = subprocess.run(
                [str(gndql_bin), "--query", f"@{qf}"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = (p.stderr + "\n" + p.stdout).strip()
            ok = p.returncode > 0 and expected_err in out and "panicked" not in out.lower()
            results.append({"name": name, "passed": ok, "wall_ms": ms, "detail": out[:160]})

        # Cyclic transitive closure `+` vs `*`
        tc_src = (
            "fact e(0, 0). fact e(1, 2). fact e(2, 3). fact e(3, 1). fact e(4, 5).\n"
            "?- e+(X, Y).\n"
            "?- e*(X, Y).\n"
        )
        tcf = tmp / "tc.gndql"
        tcf.write_text(tc_src, encoding="utf-8")
        t0 = time.perf_counter()
        p = subprocess.run(
            [str(gndql_bin), "--query", f"@{tcf}", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tc_ok = False
        tc_detail = ""
        if p.returncode == 0:
            data = json.loads(p.stdout)
            qs = data.get("queries", [])
            if len(qs) == 2 and len(qs[0].get("rows", [])) == 11 and len(qs[1].get("rows", [])) == 13:
                tc_ok = True
                tc_detail = "e+=11, e*=13"
            else:
                tc_detail = f"unexpected counts: {[len(q.get('rows', [])) for q in qs]}"
        else:
            tc_detail = (p.stderr + p.stdout).strip()[:160]
        results.append({"name": "tc_plus_star_cyclic", "passed": tc_ok, "wall_ms": ms, "detail": tc_detail})

        # NUL byte inside string literal (written raw via @file)
        nf = tmp / "nul.gndql"
        nf.write_bytes(b'fact a("a\x00b").\n')
        t0 = time.perf_counter()
        p = subprocess.run([str(gndql_bin), "--query", f"@{nf}"], capture_output=True, text=True, timeout=timeout, check=False)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out = (p.stderr + "\n" + p.stdout).strip()
        results.append({"name": "parse_nul_byte", "passed": p.returncode > 0 and "ParseError" in out, "wall_ms": ms, "detail": out[:160]})

        # Addr vs Uint literal join consistency
        au_src = 'fact fn_at(@0x1000, "main").\n?- fn_at(0x1000, N).\n'
        auf = tmp / "au.gndql"
        auf.write_text(au_src, encoding="utf-8")
        t0 = time.perf_counter()
        p = subprocess.run(
            [str(gndql_bin), "--query", f"@{auf}", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        au_ok = p.returncode == 0 and len(json.loads(p.stdout)["queries"][0]["rows"]) == 1
        results.append(
            {
                "name": "addr_uint_literal_lookup",
                "passed": au_ok,
                "wall_ms": ms,
                "detail": "ok" if au_ok else (p.stdout or p.stderr).strip()[:160],
            }
        )

        # Cartesian blowup (|a| = 200 -> 8M tuples) -> BudgetExhausted in < 2s & < 512 MiB
        blow_lines = [f"fact a({i})." for i in range(200)]
        blow_lines.append("rule big(X, Y, Z) :- a(X), a(Y), a(Z).")
        bf = tmp / "blowup.gndql"
        bf.write_text("\n".join(blow_lines) + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        timed_out = False
        rss_mib = 0.0
        out = ""
        stdout_f = tmp / "blowup.out"
        stderr_f = tmp / "blowup.err"
        with stdout_f.open("wb") as so, stderr_f.open("wb") as se:
            proc = subprocess.Popen(
                [str(gndql_bin), "--query", f"@{bf}"],
                stdout=so,
                stderr=se,
            )
            deadline = t0 + 10.0
            try:
                while True:
                    wpid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                    if wpid == proc.pid:
                        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
                        rss_mib = rusage.ru_maxrss / div
                        proc.returncode = os.waitstatus_to_exitcode(status)
                        break
                    if time.perf_counter() >= deadline:
                        timed_out = True
                        proc.kill()
                        _, status, _ = os.wait4(proc.pid, 0)
                        proc.returncode = os.waitstatus_to_exitcode(status)
                        break
                    time.sleep(0.005)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        dt = time.perf_counter() - t0
        if timed_out:
            ok = False
            detail = f"timeout after {dt:.1f}s"
        else:
            out = (
                stderr_f.read_text(encoding="utf-8", errors="replace")
                + "\n"
                + stdout_f.read_text(encoding="utf-8", errors="replace")
            ).strip()
            ok = "BudgetExhausted" in out and dt < 2.0 and rss_mib < 512.0
            detail = f"{dt*1000:.0f}ms, child_rss={rss_mib:.1f}MiB, {out[:100]}"
        results.append({"name": "cartesian_blowup_8m", "passed": ok, "wall_ms": round(dt * 1000.0, 2), "detail": detail})

        # Projected Cartesian blowup (|a| = 400 -> 64M join steps, only 400 distinct X)
        pb_lines = [f"fact a({i})." for i in range(400)]
        pb_lines.append("select X from a(X), a(Y), a(Z) order by X asc.")
        pbf = tmp / "proj_blowup.gndql"
        pbf.write_text("\n".join(pb_lines) + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                [str(gndql_bin), "--query", f"@{pbf}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            dt = time.perf_counter() - t0
            out = (p.stderr + "\n" + p.stdout).strip()
            ok = "BudgetExhausted" in out and dt < 2.0
            detail = f"{dt*1000:.0f}ms, {out[:120]}"
        except subprocess.TimeoutExpired:
            dt = time.perf_counter() - t0
            ok = False
            detail = f"timeout after {dt:.1f}s (unbounded join steps)"
        results.append(
            {"name": "projected_cartesian_64m", "passed": ok, "wall_ms": round(dt * 1000.0, 2), "detail": detail}
        )
    return results


def run_symbex_cli_check(
    gndql_bin: Path,
    processors_dir: Path | None,
    sleigh_cache: Path | None,
    timeout: int,
) -> list[dict[str, Any]]:
    """Compile a small x86_64 branch fixture and solve its target block via `gndql --symbex-target`."""
    gcc = shutil.which("gcc")
    if not gcc:
        return []
    src = (
        "#include <stdint.h>\nvolatile int g;\n"
        "__attribute__((noinline)) int check(uint32_t x) {\n"
        "    if ((x ^ 0x55u) == 0xaau) { g = 1; return 42; }\n"
        "    return 0;\n"
        "}\n"
        "int main(int argc, char **argv) { (void)argv; return check((uint32_t)argc); }\n"
    )
    out_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="gndli_eval_sym_") as td:
        tmp = Path(td)
        cf, bf = tmp / "crack.c", tmp / "crack.elf"
        cf.write_text(src, encoding="utf-8")
        if subprocess.run([gcc, "-O2", "-g", str(cf), "-o", str(bf)], capture_output=True, check=False).returncode != 0:
            return []
        base_cmd = [str(gndql_bin), "--binary", str(bf), "--func", "check", "--json"]
        if processors_dir is not None:
            base_cmd += ["--processors-dir", str(processors_dir)]
        if sleigh_cache is not None:
            base_cmd += ["--cache", str(sleigh_cache)]
        # Locate the largest non-entry block (the `g = 1; return 42;` branch).
        bp = subprocess.run([*base_cmd, "--query", "?- block(F, B, S, E)."], capture_output=True, text=True, timeout=timeout, check=False)
        if bp.returncode != 0:
            return []
        rows = json.loads(bp.stdout).get("queries", [{}])[0].get("rows", [])
        target_off: int | None = None
        for row in rows:
            s_off = row[2].get("Addr", {}).get("offset") if isinstance(row[2], dict) else None
            e_off = row[3].get("Addr", {}).get("offset") if isinstance(row[3], dict) else None
            if isinstance(s_off, int) and isinstance(e_off, int) and (e_off - s_off) >= 12 and target_off is None:
                target_off = s_off
        if target_off is None:
            return []
        modes: list[tuple[str, list[str]]] = [("symbex_pure_x86_64", [])]
        if shutil.which("z3"):
            modes.append(("symbex_z3_x86_64", ["--z3"]))
        for label, extra in modes:
            t0 = time.perf_counter()
            p = subprocess.run([*base_cmd, "--symbex-target", hex(target_off), *extra], capture_output=True, text=True, timeout=timeout, check=False)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ok = False
            detail = ""
            if p.returncode == 0:
                sym = json.loads(p.stdout).get("symbex") or {}
                wits = sym.get("witnesses", [])
                ok = any((w.get("model", {}).get("param_0", -1) & 0xFFFFFFFF) == 0xFF for w in wits)
                detail = f"paths={sym.get('paths_explored')}, witnesses={len(wits)}, model={wits[0].get('model') if wits else None}"
            else:
                detail = (p.stderr + p.stdout).strip()[:120]
            out_rows.append({"name": label, "passed": ok, "wall_ms": ms, "detail": detail})
    return out_rows


def check_licenses(repo_root: Path) -> dict[str, Any]:
    """Verify every resolved package in `cargo metadata` carries a strictly permissive license."""
    proc = subprocess.run(
        ["cargo", "metadata", "--format-version", "1"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"passed": False, "error": proc.stderr.strip()[-200:]}
    meta = json.loads(proc.stdout)
    pkgs = meta.get("packages", [])
    bad: list[str] = []
    banned: list[str] = []
    for pkg in pkgs:
        name = str(pkg["name"])
        lic = str(pkg.get("license") or pkg.get("license_file") or "<NONE>")
        if name in BANNED_CRATES:
            banned.append(f"{name}@{pkg['version']} ({lic})")
        if FORBIDDEN_LICENSES_RE.search(lic):
            bad.append(f"{name}@{pkg['version']} ({lic})")
    return {
        "passed": not bad and not banned,
        "total_packages": len(pkgs),
        "forbidden": bad,
        "banned_crates": banned,
    }


def check_wasm32(repo_root: Path) -> dict[str, Any]:
    """Verify `gndli-query` compiles cleanly for `wasm32-unknown-unknown`."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo", "check", "-p", "gndli-query", "--target", "wasm32-unknown-unknown"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "passed": proc.returncode == 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "detail": "ok" if proc.returncode == 0 else proc.stderr.strip()[-300:],
    }


def count_child_z3_processes() -> int:
    """Count live or zombie `z3` processes whose parent PID is the current process."""
    my_pid = str(os.getpid())
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0
    count = 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip()
            if comm != "z3":
                continue
            status = (entry / "status").read_text(encoding="utf-8", errors="ignore")
            for line in status.splitlines():
                if line.startswith("PPid:") and line.split()[1] == my_pid:
                    count += 1
                    break
        except OSError:
            continue
    return count


def run_cargo_tests(repo_root: Path, processors_dir: Path | None) -> dict[str, Any]:
    """Run `cargo test -p gndli-query` (covering SMT, concolic, and F0-F5 verifier suites)."""
    env = dict(os.environ)
    if processors_dir is not None:
        env["GONDELI_SLEIGH_DIR"] = str(processors_dir)
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo", "test", "-p", "gndli-query"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    passed = 0
    failed = 0
    ignored = 0
    for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", proc.stdout):
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    zombies = count_child_z3_processes()
    return {
        "passed": proc.returncode == 0 and failed == 0 and zombies == 0,
        "tests_passed": passed,
        "tests_failed": failed,
        "tests_ignored": ignored,
        "stray_z3": zombies,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "detail": "" if proc.returncode == 0 else (proc.stderr + proc.stdout)[-400:],
    }


def format_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary table of all benchmark sections."""
    lines = ["# Gondeli T5 `gndli-query` Evaluation Report", ""]
    summaries = report.get("summaries", [])
    if summaries:
        lines.append("## CWE Precision & Recall (F1-only static `GNDQL`)")
        lines.append("")
        lines.append("| Slice | Bins | TP | FP | FN | Precision | Recall | F1 | Bad Fid | Det | F0 | Wall (ms) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in summaries:
            det = f"{s['det_passed']}/{s['det_checked']}" if s["det_checked"] else "-"
            f0 = f"{s['f0_passed']}/{s['f0_checked']}" if s["f0_checked"] else "-"
            lines.append(
                f"| {s['label']} | {s['binaries']} | {s['tp']} | {s['fp']} | {s['fn']} "
                f"| {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} "
                f"| {s['bad_fidelity']} | {det} | {f0} | {s['wall_ms']:.0f} |"
            )
        lines.append("")

    adv = report.get("cli_adversarial", [])
    if adv:
        ok_n = sum(1 for c in adv if c["passed"])
        lines.append(f"## Adversarial `GNDQL` CLI Suite ({ok_n}/{len(adv)} PASS)")
        lines.append("")
        lines.append("| Check | Result | Wall (ms) | Detail |")
        lines.append("| --- | --- | ---: | --- |")
        for c in adv:
            tag = "PASS" if c["passed"] else "FAIL"
            detail = str(c["detail"]).replace("|", "\\|").replace("\n", " ")[:90]
            lines.append(f"| `{c['name']}` | {tag} | {c['wall_ms']:.1f} | {detail} |")
        lines.append("")

    gates: list[str] = []
    if report.get("cargo_tests") is not None:
        ct = report["cargo_tests"]
        gates.append(
            f"- **`cargo test -p gndli-query`:** {'PASS' if ct['passed'] else 'FAIL'} "
            f"({ct['tests_passed']} passed, {ct['tests_failed']} failed, {ct['tests_ignored']} ignored, "
            f"stray_z3={ct['stray_z3']}, {ct['wall_ms']:.0f} ms)"
        )
    if report.get("wasm32") is not None:
        w = report["wasm32"]
        gates.append(f"- **`wasm32-unknown-unknown`:** {'PASS' if w['passed'] else 'FAIL'} ({w['wall_ms']:.0f} ms)")
    if report.get("licenses") is not None:
        lic = report["licenses"]
        gates.append(
            f"- **Licenses:** {'PASS' if lic['passed'] else 'FAIL'} "
            f"({lic.get('total_packages', 0)} packages, "
            f"{len(lic.get('forbidden', []))} forbidden, {len(lic.get('banned_crates', []))} banned)"
        )
    if gates:
        lines.append("## Build, Portability & License Gates")
        lines.append("")
        lines.extend(gates)
        lines.append("")

    return "\n".join(lines)


def ensure_gndql_binary(repo_root: Path, explicit: Path | None, release: bool) -> Path:
    """Return an existing `gndql` example binary or build it into the active Cargo target dir."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--gndql-bin does not exist: {explicit}")
        return explicit
    cmd = ["cargo", "build", "-p", "gndli-query", "--example", "gndql"]
    if release:
        cmd.append("--release")
    subprocess.run(cmd, cwd=repo_root, check=True)
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", repo_root / "target"))
    profile = "release" if release else "debug"
    cand = target_dir / profile / "examples" / "gndql"
    if not cand.is_file():
        raise FileNotFoundError(f"built gndql binary not found at {cand}")
    return cand


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Evaluate gndli-query CWE precision/recall, GNDQL robustness, and gates."
    )
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--out-dir", type=Path, default=eval_dir / "baseline_out" / "query_eval")
    p.add_argument("--arches", default="x86_64", help="Comma-separated: x86_64,aarch64,arm,riscv64")
    p.add_argument("--opts", default="-O0,-O2", help="Comma-separated optimization flags")
    p.add_argument("--programs", default="all", help="all, cwe, or comma-separated program names")
    p.add_argument("--stripped", choices=("false", "true", "both"), default="false")
    p.add_argument("--gndql-bin", type=Path, default=None, help="Prebuilt gndql example binary")
    p.add_argument("--debug", action="store_true", help="Build debug gndql when --gndql-bin omitted")
    p.add_argument("--processors-dir", type=Path, default=None, help="Ghidra Processors directory")
    p.add_argument("--sleigh-cache", type=Path, default=None, help="Directory for cached .gisa files")
    p.add_argument("--timeout", type=int, default=60, help="Per-invocation timeout in seconds")
    p.add_argument("--check-determinism", action="store_true", help="Run each scan twice & compare bytes")
    p.add_argument("--check-f0", action="store_true", help="Also run --verify-f0 on corpus binaries")
    p.add_argument("--skip-corpus", action="store_true", help="Skip eval/corpus_out/ scan")
    p.add_argument("--skip-custom", action="store_true", help="Skip embedded safe/vuln C11 fixtures")
    p.add_argument("--skip-adversarial", action="store_true", help="Skip CLI GNDQL adversarial checks")
    p.add_argument("--run-cargo-tests", action="store_true", help="Run cargo test -p gndli-query")
    p.add_argument("--check-wasm32", action="store_true", help="Check wasm32-unknown-unknown build")
    p.add_argument("--check-licenses", action="store_true", help="Audit cargo metadata licenses")
    p.add_argument("--markdown-out", type=Path, default=None)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on any bad fidelity, determinism failure, or failed adversarial/gate check",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    proc_env = os.environ.get("GONDELI_SLEIGH_DIR")
    processors_dir = args.processors_dir or (Path(proc_env) if proc_env else None)

    gndql_bin = ensure_gndql_binary(repo_root, args.gndql_bin, release=not args.debug)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sleigh_cache = args.sleigh_cache
    if sleigh_cache is None and processors_dir is not None:
        sleigh_cache = args.out_dir / "sleigh_cache"
        sleigh_cache.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    corpus_records: list[ScanRecord] = []
    custom_records: list[ScanRecord] = []
    notes: list[str] = []

    def has_cached_isa(cache_dir: Path | None) -> bool:
        return cache_dir is not None and (
            any(cache_dir.glob("*.gndli-isa")) or any(cache_dir.glob("*.gisa"))
        )

    if not args.skip_corpus:
        if processors_dir is None and not has_cached_isa(sleigh_cache):
            print(
                "[eval_query] set --processors-dir, --sleigh-cache, or GONDELI_SLEIGH_DIR (or pass --skip-corpus)",
                file=sys.stderr,
            )
            return 2
        manifest_path = args.corpus_dir / "manifest.json"
        if not manifest_path.is_file():
            print(f"[eval_query] missing {manifest_path}", file=sys.stderr)
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if args.programs == "all":
            progs = None
        elif args.programs == "cwe":
            progs = {str(p["name"]) for p in manifest["programs"] if p.get("cwe")}
        else:
            progs = {p.strip() for p in args.programs.split(",") if p.strip()}
        arches = {a.strip() for a in args.arches.split(",") if a.strip()}
        opts = {
            (o.strip() if o.strip().startswith("-") else f"-{o.strip()}")
            for o in args.opts.split(",")
            if o.strip()
        }
        items = select_corpus_items(manifest, args.corpus_dir, arches, opts, progs, args.stripped)
        if not items:
            print("[eval_query] no matching corpus artifacts selected", file=sys.stderr)
            return 1
        for item in items:
            corpus_records.append(
                run_gndql_scan(
                    gndql_bin,
                    item["bin_path"],
                    processors_dir,
                    sleigh_cache,
                    args.check_determinism,
                    args.check_f0,
                    args.timeout,
                    item,
                )
            )
        by_arch: dict[str, list[ScanRecord]] = {}
        for r in corpus_records:
            by_arch.setdefault(r.arch, []).append(r)
        for arch in sorted(by_arch):
            summaries.append(summarize_records(f"corpus:{arch}", by_arch[arch]).to_dict())
        if len(by_arch) > 1:
            summaries.append(summarize_records("corpus:all", corpus_records).to_dict())

    if not args.skip_custom:
        if processors_dir is not None or has_cached_isa(sleigh_cache):
            custom_records, c_notes = run_custom_fixtures(
                gndql_bin, processors_dir, sleigh_cache, args.check_determinism, args.timeout
            )
            notes.extend(c_notes)
            if custom_records:
                summaries.append(summarize_records("custom:x86_64", custom_records).to_dict())
        else:
            notes.append("skipped custom fixtures (no processors dir or cached .gisa)")

    adv = [] if args.skip_adversarial else run_cli_adversarial_queries(gndql_bin, args.timeout)
    if not args.skip_adversarial and (processors_dir is not None or has_cached_isa(sleigh_cache)):
        adv.extend(run_symbex_cli_check(gndql_bin, processors_dir, sleigh_cache, args.timeout))
    cargo_res = run_cargo_tests(repo_root, processors_dir) if args.run_cargo_tests else None
    wasm_res = check_wasm32(repo_root) if args.check_wasm32 else None
    lic_res = check_licenses(repo_root) if args.check_licenses else None

    report: dict[str, Any] = {
        "schema_version": 1,
        "gndql_bin": str(gndql_bin),
        "summaries": summaries,
        "cli_adversarial": adv,
        "cargo_tests": cargo_res,
        "wasm32": wasm_res,
        "licenses": lic_res,
        "notes": notes,
        "corpus": [asdict(r) for r in corpus_records],
        "custom": [asdict(r) for r in custom_records],
    }
    rbytes = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    (args.out_dir / "report.json").write_bytes(rbytes)
    md = format_markdown(report)
    (args.out_dir / "report.md").write_text(md, encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md)
    print(
        f"[eval_query] wrote {args.out_dir / 'report.json'} "
        f"(sha256={hashlib.sha256(rbytes).hexdigest()[:12]})"
    )

    if args.strict:
        failed = False
        for s in summaries:
            if s["errors"] > 0 or s["bad_fidelity"] > 0:
                failed = True
            if s["det_checked"] > 0 and s["det_passed"] != s["det_checked"]:
                failed = True
            if s["f0_checked"] > 0 and s["f0_passed"] != s["f0_checked"]:
                failed = True
        if any(not c["passed"] for c in adv):
            failed = True
        for gate in (cargo_res, wasm_res, lic_res):
            if gate is not None and not gate["passed"]:
                failed = True
        if failed:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
