#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed Lean 4 proof checker and axiom auditor for Gondeli.

Checks:
1. `lean` and `lake` executables are available on `PATH`.
2. Required project layout (`lean-toolchain`, `lakefile.toml`, `Gondeli.lean`, `README.md`).
3. Every `.lean` source file is strictly `< 1200` LOC and contains zero forbidden
   escape hatches (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`,
   `implemented_by`, `sorryAx`, `lcProof`, `extern`, `skipKernelTC`, or `private theorem`).
4. `lake build` succeeds with exit code `0`.
5. Every `theorem` across all `Gondeli` modules (and every `Gondeli.*` theorem in
   the compiled Lean environment) is audited via `#print axioms` and depends
   exclusively on standard Lean kernel axioms `{propext, Classical.choice, Quot.sound}`.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

MAX_LINES = 1200
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
REQUIRED_FILES = ("lean-toolchain", "lakefile.toml", "Gondeli.lean", "README.md")
FORBIDDEN_WORDS = (
    "sorry",
    "admit",
    "axiom",
    "native_decide",
    "bv_decide",
    "unsafe",
    "implemented_by",
    "implementedBy",
    "sorryAx",
    "lcProof",
    "extern",
    "debug.skipKernelTC",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
)
FORBIDDEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(w) for w in FORBIDDEN_WORDS) + r")(?![A-Za-z0-9_])"
)
PRIVATE_THM_RE = re.compile(r"(?<![A-Za-z0-9_])private\s+(?:theorem|lemma|instance)(?![A-Za-z0-9_])")
MACRO_ELAB_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:macro|macro_rules|elab|elab_rules|syntax)(?![A-Za-z0-9_])"
)
_MOD_PREFIX = r"(?:(?:protected|scoped|local|noncomputable|partial)\s+)*"
DECL_RE = re.compile(rf"^{_MOD_PREFIX}(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)")
INSTANCE_RE = re.compile(rf"^{_MOD_PREFIX}instance\b(.*)$")
NS_RE = re.compile(r"^namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)")
SEC_RE = re.compile(r"^section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b")
END_RE = re.compile(r"^end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b")
AXIOM_NONE_RE = re.compile(r"^'([^']+)' does not depend on any axioms$")
AXIOM_LIST_RE = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$")


def strip_attr_prefixes(line: str) -> str:
    """Strip zero or more leading Lean `@[...]` attribute blocks, handling nested brackets."""
    s = line
    n = len(s)
    pos = 0
    while pos + 1 < n and s[pos] == "@" and s[pos + 1] == "[":
        depth = 0
        i = pos + 1
        while i < n:
            ch = s[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            break
        while i < n and s[i].isspace():
            i += 1
        pos = i
    return s[pos:]


def strip_lean_comments_and_strings(text: str) -> str:
    """Replace Lean comments (`--` and nested `/- ... -/`) and strings with spaces,
    preserving newlines so line numbers stay exact."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if ch == "-" and nxt == "-":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    out.append(" ")
                    if i + 1 < n:
                        out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == '"':
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def discover_lean_files(project_dir: Path) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(project_dir, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in {".lake", "build"}:
                continue
            dp = cur / d
            if dp.is_symlink():
                errors.append(f"{dp.relative_to(project_dir)}: symlinked directory disallowed")
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fp = cur / fname
            if fp.is_symlink():
                errors.append(f"{fp.relative_to(project_dir)}: symlinked file disallowed")
                continue
            if fp.suffix == ".lean":
                files.append(fp)
    return sorted(files), errors


def scan_and_extract(project_dir: Path, lean_files: list[Path]) -> tuple[dict[str, list[str]], list[str]]:
    per_module: dict[str, list[str]] = {}
    errors: list[str] = []
    for path in lean_files:
        rel = path.relative_to(project_dir)
        mod_name = ".".join(rel.with_suffix("").parts)
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if len(lines) >= MAX_LINES:
            errors.append(f"{rel}: {len(lines)} lines (limit is strictly < {MAX_LINES})")
        if "import " not in text and mod_name == "Gondeli":
            errors.append(f"{rel}: root module imports no proof modules")

        stripped = strip_lean_comments_and_strings(text)
        stripped_lines = stripped.splitlines()
        if len(stripped_lines) < len(lines):
            stripped_lines.extend([""] * (len(lines) - len(stripped_lines)))

        scopes: list[tuple[str, str | None]] = []
        decls: list[str] = []
        for lineno, line in enumerate(stripped_lines, start=1):
            for match in FORBIDDEN_RE.finditer(line):
                errors.append(f"{rel}:{lineno}: forbidden construct `{match.group(0)}`")
            if PRIVATE_THM_RE.search(line):
                errors.append(
                    f"{rel}:{lineno}: `private theorem`/`lemma`/`instance` disallowed (must be publicly auditable)"
                )
            macro_m = MACRO_ELAB_RE.search(line)
            if macro_m:
                errors.append(
                    f"{rel}:{lineno}: metaprogramming construct `{macro_m.group(0)}` disallowed in audited proofs"
                )

            s = line.strip()
            if not s:
                continue
            ns_m = NS_RE.match(s)
            if ns_m:
                scopes.append(("ns", ns_m.group(1)))
                continue
            sec_m = SEC_RE.match(s)
            if sec_m:
                scopes.append(("sec", sec_m.group(1)))
                continue
            end_m = END_RE.match(s)
            if end_m:
                target = end_m.group(1)
                if not scopes:
                    errors.append(f"{rel}:{lineno}: unmatched `end`")
                else:
                    kind, name = scopes.pop()
                    if target is not None and name != target:
                        errors.append(
                            f"{rel}:{lineno}: `end {target}` does not match open `{kind} {name}`"
                        )
                continue
            decl_head = strip_attr_prefixes(s)
            decl_m = DECL_RE.match(decl_head)
            if decl_m:
                local_name = decl_m.group(2)
                ns_prefix = [name for kind, name in scopes if kind == "ns" and name]
                full_name = ".".join([*ns_prefix, local_name])
                decls.append(full_name)
                continue
            inst_m = INSTANCE_RE.match(decl_head)
            if inst_m:
                rest = inst_m.group(1).strip()
                name_m = re.match(r"([A-Za-z_][A-Za-z0-9_'.]*)\s*(?:[:({\[]|$)", rest)
                if not name_m:
                    errors.append(
                        f"{rel}:{lineno}: anonymous `instance` disallowed (give explicit name for axiom audit)"
                    )
                else:
                    ns_prefix = [name for kind, name in scopes if kind == "ns" and name]
                    decls.append(".".join([*ns_prefix, name_m.group(1)]))

        if scopes:
            errors.append(f"{rel}: unclosed namespace/section scopes: {scopes}")
        per_module[mod_name] = decls
    return per_module, errors


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], label: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(f"[verify_lean] {label} failed (exit {proc.returncode})\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout)
            if not proc.stdout.endswith("\n"):
                sys.stderr.write("\n")
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            if not proc.stderr.endswith("\n"):
                sys.stderr.write("\n")
    return proc


def audit_axioms(
    project_dir: Path,
    lake_bin: str,
    env: dict[str, str],
    theorems: list[str],
    modules: list[str],
) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    seen_axioms: set[str] = set()
    if not theorems:
        return seen_axioms, ["no theorems discovered to audit"]

    probe_lines = ["import Gondeli", ""]
    for mod in modules:
        if mod != "Gondeli":
            probe_lines.append(f"-- module: {mod}")
    for name in theorems:
        probe_lines.append(f"#print axioms {name}")
    probe_src = "\n".join(probe_lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="gondeli-lean-audit-") as tmpdir:
        probe_path = Path(tmpdir) / "AuditAxioms.lean"
        probe_path.write_text(probe_src, encoding="utf-8")
        proc = run_cmd([lake_bin, "env", "lean", str(probe_path)], project_dir, env, "#print axioms")
        if proc.returncode != 0:
            return seen_axioms, ["axiom audit probe failed to elaborate"]

    checked: set[str] = set()
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_none = AXIOM_NONE_RE.match(line)
        if m_none:
            checked.add(m_none.group(1))
            continue
        m_list = AXIOM_LIST_RE.match(line)
        if m_list:
            name = m_list.group(1)
            axioms = [a.strip() for a in m_list.group(2).split(",") if a.strip()]
            checked.add(name)
            for ax in axioms:
                seen_axioms.add(ax)
                if ax not in ALLOWED_AXIOMS:
                    errors.append(f"theorem `{name}` depends on disallowed axiom `{ax}`")
            continue
        errors.append(f"unexpected output from `#print axioms`: {line}")

    expected = set(theorems)
    missing = sorted(expected - checked)
    extra = sorted(checked - expected)
    for name in missing:
        errors.append(f"theorem `{name}` missing from `#print axioms` output")
    for name in extra:
        errors.append(f"unexpected theorem `{name}` in `#print axioms` output")

    return seen_axioms, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Gondeli Lean 4 proofs and axioms.")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path(__file__).resolve().parent / "lean4",
        help="Path to the Lake project directory (default: formal/lean4).",
    )
    parser.add_argument(
        "--min-theorems",
        type=int,
        default=80,
        help="Minimum required theorem count across proof modules (default: 80).",
    )
    args = parser.parse_args()

    if args.project.is_symlink():
        sys.stderr.write(f"[verify_lean] project path must not be a symlink: {args.project}\n")
        return 1
    project_dir = args.project.resolve()
    if not project_dir.is_dir():
        sys.stderr.write(f"[verify_lean] project directory not found: {project_dir}\n")
        return 2

    env = dict(os.environ)
    lean_bin = shutil.which("lean", path=env.get("PATH"))
    lake_bin = shutil.which("lake", path=env.get("PATH"))
    if not lean_bin or not lake_bin:
        sys.stderr.write(
            "[verify_lean] `lean` and `lake` must both be installed and on PATH "
            f"(lean={lean_bin}, lake={lake_bin})\n"
        )
        return 2

    for req in REQUIRED_FILES:
        req_path = project_dir / req
        if req_path.is_symlink():
            sys.stderr.write(f"[verify_lean] required file must not be a symlink: {req}\n")
            return 1
        if not req_path.is_file():
            sys.stderr.write(f"[verify_lean] missing required file: {req}\n")
            return 2

    ver_proc = run_cmd([lean_bin, "--version"], project_dir, env, "lean --version")
    if ver_proc.returncode != 0:
        return 2
    lean_version = ver_proc.stdout.strip().splitlines()[0]
    toolchain = (project_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    if not toolchain:
        sys.stderr.write("[verify_lean] lean-toolchain is empty\n")
        return 1
    expected_tag = toolchain.split(":", 1)[-1].lstrip("v")
    if not expected_tag:
        sys.stderr.write(f"[verify_lean] invalid lean-toolchain version: `{toolchain}`\n")
        return 1
    tag_re = re.compile(rf"(?<![A-Za-z0-9_.\-+]){re.escape(expected_tag)}(?![A-Za-z0-9_.\-+])")
    if not tag_re.search(lean_version):
        sys.stderr.write(
            f"[verify_lean] lean-toolchain mismatch: expected `{expected_tag}` ({toolchain}), "
            f"got `{lean_version}`\n"
        )
        return 1

    lean_files, symlink_errors = discover_lean_files(project_dir)
    if symlink_errors:
        for err in symlink_errors:
            sys.stderr.write(f"[verify_lean] SCAN ERROR: {err}\n")
        return 1
    if not lean_files:
        sys.stderr.write(f"[verify_lean] no `.lean` files found under {project_dir}\n")
        return 2

    per_module, scan_errors = scan_and_extract(project_dir, lean_files)
    proof_modules = {m: ds for m, ds in per_module.items() if m != "Gondeli"}
    all_theorems = [t for m in sorted(per_module) for t in per_module[m]]

    if len(proof_modules) < 5:
        scan_errors.append(f"expected at least 5 proof modules, found {len(proof_modules)}")
    if len(all_theorems) < args.min_theorems:
        scan_errors.append(
            f"expected at least {args.min_theorems} theorems, found {len(all_theorems)}"
        )
    if len(all_theorems) != len(set(all_theorems)):
        seen: set[str] = set()
        for t in all_theorems:
            if t in seen:
                scan_errors.append(f"duplicate theorem name `{t}`")
            seen.add(t)

    if scan_errors:
        for err in scan_errors:
            sys.stderr.write(f"[verify_lean] SCAN ERROR: {err}\n")
        return 1

    build_proc = run_cmd([lake_bin, "build"], project_dir, env, "lake build")
    if build_proc.returncode != 0:
        return 1

    used_axioms, axiom_errors = audit_axioms(
        project_dir, lake_bin, env, all_theorems, sorted(per_module)
    )
    if axiom_errors:
        for err in axiom_errors:
            sys.stderr.write(f"[verify_lean] AXIOM ERROR: {err}\n")
        return 1

    print(f"[verify_lean] OK ({lean_version})")
    print(f"[verify_lean] proof_modules={len(proof_modules)} total_theorems={len(all_theorems)}")
    for mod in sorted(proof_modules):
        print(f"  - {mod}: {len(proof_modules[mod])} theorems")
    axioms_str = ", ".join(sorted(used_axioms)) if used_axioms else "(none)"
    print(f"[verify_lean] axioms_used=[{axioms_str}] (0 disallowed, 0 sorry/admit/axiom)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
