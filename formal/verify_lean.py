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
6. Exactly the five proof modules in `REQUIRED_PROOF_MODULES` exist and together hold
   at least `--min-theorems` (default 205) theorems.
7. Rust drift closure: every `[[span]]` in `lean4/manifest.toml` locates exactly one
   Rust item (by its unique `anchor`) and its BLAKE3 hash matches the current source;
   every Rust file cited by a module row in `lean4/README.md` is pinned by at least one
   span of that module (and vice versa). `--update-manifest` re-pins after reviewing
   that the Lean model still matches the changed Rust.
8. `lake exe dump_vectors` output matches the committed `lean4/vectors/` byte-for-byte
   (`--bless-vectors` regenerates them); `crates/gndli-core/tests/lean_diff.rs` replays
   those vectors against Rust.
9. `leanchecker` (if installed, or mandatory with `--require-leanchecker`) re-checks
   every proof module's declarations in a fresh kernel environment.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

sys.dont_write_bytecode = True

MAX_LINES = 1200
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
REQUIRED_FILES = (
    "lean-toolchain",
    "lakefile.toml",
    "Gondeli.lean",
    "README.md",
    "DumpVectors.lean",
    "manifest.toml",
)
REQUIRED_PROOF_MODULES = (
    "Gondeli.BitVec",
    "Gondeli.Memory",
    "Gondeli.Policy",
    "Gondeli.Shadow",
    "Gondeli.TypeStore",
)
DEFAULT_MIN_THEOREMS = 205
MANIFEST_SCHEMA = 1
MANIFEST_KEYS = ("lean_module", "rust_file", "symbol", "anchor", "coverage", "blake3")
HARNESS_KEYS = ("rust_file", "symbol", "anchor", "blake3")
COVERAGE_KINDS = frozenset({"core", "reference", "pinned"})
VECTORS_DIR = "vectors"
DUMP_EXE = "dump_vectors"
BLAKE3_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
README_ROW_RE = re.compile(r"^\|\s*`(Gondeli\.[A-Za-z]+)`\s*\|([^|]*)\|")
README_PATH_RE = re.compile(r"`(crates/[^`]+\.rs)`")
BRACE_RE = re.compile(r"\{([^{}]*)\}")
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


# --------------------------------------------------------------------------------------
# BLAKE3 (pure Python, unkeyed 32-byte hash; cross-checked against the `blake3` crate)
# --------------------------------------------------------------------------------------

_B3_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1
_B3_CHUNK_END = 2
_B3_PARENT = 4
_B3_ROOT = 8
_B3_BLOCK_LEN = 64
_B3_CHUNK_LEN = 1024
_B3_ROUNDS = 7
_M32 = 0xFFFFFFFF
# (input, expected) pairs; inputs of length n use the official `i % 251` byte pattern.
_B3_SELF_TEST = (
    (b"", "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
    (b"abc", "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"),
    (bytes(i % 251 for i in range(1025)), "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
    (bytes(i % 251 for i in range(8193)), "bab6c09cb8ce8cf459261398d2e7aef35700bf488116ceb94a36d0f5f1b7bc3b"),
)


def _b3_rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & _M32


def _b3_g(s: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & _M32
    s[d] = _b3_rotr(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _M32
    s[b] = _b3_rotr(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & _M32
    s[d] = _b3_rotr(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _M32
    s[b] = _b3_rotr(s[b] ^ s[c], 7)


def _b3_compress(cv: list[int], block: bytes, counter: int, block_len: int, flags: int) -> list[int]:
    m = [int.from_bytes(block[4 * i : 4 * i + 4], "little") for i in range(16)]
    s = [*cv, *_B3_IV[:4], counter & _M32, (counter >> 32) & _M32, block_len, flags]
    for rnd in range(_B3_ROUNDS):
        _b3_g(s, 0, 4, 8, 12, m[0], m[1])
        _b3_g(s, 1, 5, 9, 13, m[2], m[3])
        _b3_g(s, 2, 6, 10, 14, m[4], m[5])
        _b3_g(s, 3, 7, 11, 15, m[6], m[7])
        _b3_g(s, 0, 5, 10, 15, m[8], m[9])
        _b3_g(s, 1, 6, 11, 12, m[10], m[11])
        _b3_g(s, 2, 7, 8, 13, m[12], m[13])
        _b3_g(s, 3, 4, 9, 14, m[14], m[15])
        if rnd + 1 < _B3_ROUNDS:
            m = [m[p] for p in _B3_PERM]
    return [s[i] ^ s[i + 8] for i in range(8)] + [s[i + 8] ^ cv[i] for i in range(8)]


def _b3_chunk_cv(chunk: bytes, counter: int, root: bool) -> list[int]:
    cv = list(_B3_IV)
    blocks = [chunk[i : i + _B3_BLOCK_LEN] for i in range(0, len(chunk), _B3_BLOCK_LEN)] or [b""]
    for idx, blk in enumerate(blocks):
        last = idx == len(blocks) - 1
        flags = (_B3_CHUNK_START if idx == 0 else 0) | (_B3_CHUNK_END if last else 0)
        if root and last:
            flags |= _B3_ROOT
        cv = _b3_compress(cv, blk.ljust(_B3_BLOCK_LEN, b"\0"), counter, len(blk), flags)[:8]
    return cv


def _b3_subtree(data: bytes, first: int, count: int, root: bool) -> list[int]:
    if count == 1:
        start = first * _B3_CHUNK_LEN
        return _b3_chunk_cv(data[start : start + _B3_CHUNK_LEN], first, root)
    left_n = 1 << ((count - 1).bit_length() - 1)
    left = _b3_subtree(data, first, left_n, False)
    right = _b3_subtree(data, first + left_n, count - left_n, False)
    block = b"".join(w.to_bytes(4, "little") for w in left + right)
    flags = _B3_PARENT | (_B3_ROOT if root else 0)
    return _b3_compress(list(_B3_IV), block, 0, _B3_BLOCK_LEN, flags)[:8]


def blake3_hex(data: bytes) -> str:
    chunks = max(1, -(-len(data) // _B3_CHUNK_LEN))
    out = _b3_subtree(data, 0, chunks, True)
    return b"".join(w.to_bytes(4, "little") for w in out).hex()


def blake3_self_test() -> list[str]:
    return [
        f"BLAKE3 self-test failed for {len(data)}-byte input"
        for data, want in _B3_SELF_TEST
        if blake3_hex(data) != want
    ]


# --------------------------------------------------------------------------------------
# Rust span extraction + manifest drift check
# --------------------------------------------------------------------------------------

_CHAR_LIT_RE = re.compile(r"'(?:\\u\{[0-9A-Fa-f]+\}|\\x[0-9A-Fa-f]{2}|\\.|[^\\'\n])'")
_RAW_STR_RE = re.compile(r'r(#*)"')


def rust_item_end(text: str, pos: int) -> int | None:
    """Return the end offset of the Rust item starting at `pos`: the matching `}` of its
    first top-level `{`, or its terminating `;`, skipping comments, strings, raw strings,
    and char literals. Returns `None` if unterminated."""
    n = len(text)
    i = pos
    braces = 0
    parens = 0
    while i < n:
        ch = text[i]
        two = text[i : i + 2]
        if two == "//":
            nl = text.find("\n", i)
            i = n if nl < 0 else nl
            continue
        if two == "/*":
            depth = 1
            i += 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth += 1
                    i += 2
                elif text.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        prev_ident = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
        raw = _RAW_STR_RE.match(text, i) if ch == "r" and not prev_ident else None
        if raw:
            close = '"' + raw.group(1)
            end = text.find(close, raw.end())
            if end < 0:
                return None
            i = end + len(close)
            continue
        if ch == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if ch == "'":
            lit = _CHAR_LIT_RE.match(text, i)
            i = lit.end() if lit else i + 1
            continue
        if ch in "([":
            parens += 1
        elif ch in ")]":
            parens -= 1
        elif ch == "{":
            braces += 1
        elif ch == "}":
            braces -= 1
            if braces == 0:
                return i + 1
        elif ch == ";" and braces == 0 and parens == 0:
            return i + 1
        i += 1
    return None


def _attr_balance(text: str) -> int:
    return text.count("[") - text.count("]")


def leading_attributes(text: str, start: int) -> str:
    """Return the outer `#[...]` attribute lines (single- or multi-line) directly above the
    line starting at `start`, skipping interleaved `//` comments (which are not hashed)."""
    lines = text[:start].split("\n")[:-1]
    attrs: list[str] = []
    i = len(lines) - 1
    while i >= 0:
        s = lines[i].strip()
        if s.startswith("//"):
            i -= 1
            continue
        if s.startswith("#[") and _attr_balance(s) == 0:
            attrs.append(lines[i])
            i -= 1
            continue
        if not s.endswith("]"):
            break
        j = i - 1
        while j >= 0:
            t = lines[j].strip()
            if t.startswith("#["):
                break
            if not t or t.startswith("//") or t.endswith((";", "{", "}")):
                j = -1
                break
            j -= 1
        if j < 0 or _attr_balance("\n".join(lines[j : i + 1])) != 0:
            break
        attrs.extend(reversed(lines[j : i + 1]))
        i = j - 1
    return "\n".join(reversed(attrs))


def extract_span(repo_root: Path, rust_file: str, anchor: str) -> tuple[str | None, str]:
    """Return `(span_text, error)` for the unique item introduced by `anchor`, prefixed by its
    outer attributes (`#[derive]`, `#[repr]`, `#[cfg]`, ...) so attribute drift is detected."""
    rel = Path(rust_file)
    if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".rs":
        return None, f"`{rust_file}`: must be a relative `.rs` path without `..`"
    path = repo_root / rel
    if path.is_symlink() or not path.is_file():
        return None, f"`{rust_file}`: missing, not a regular file, or a symlink"
    if repo_root not in path.resolve().parents:
        return None, f"`{rust_file}`: escapes the repository root"
    text = path.read_text(encoding="utf-8")
    hits = text.count(anchor)
    if hits != 1:
        return None, f"`{rust_file}`: anchor {anchor!r} matched {hits} times (need exactly 1)"
    pos = text.index(anchor)
    start = text.rfind("\n", 0, pos) + 1
    end = rust_item_end(text, pos)
    if end is None:
        return None, f"`{rust_file}`: item at anchor {anchor!r} is unterminated"
    attrs = leading_attributes(text, start)
    return (attrs + "\n" if attrs else "") + text[start:end], ""


def toml_str(value: str) -> str:
    out = ['"']
    for ch in value:
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def readme_module_files(readme: Path) -> dict[str, set[str]]:
    """Map each `Gondeli.*` README table row to its (brace-expanded) Rust source files."""
    result: dict[str, set[str]] = {}
    for line in readme.read_text(encoding="utf-8").splitlines():
        row = README_ROW_RE.match(line)
        if not row:
            continue
        files: set[str] = set()
        for raw in README_PATH_RE.findall(row.group(2)):
            brace = BRACE_RE.search(raw)
            if brace:
                for alt in brace.group(1).split(","):
                    files.add(raw[: brace.start()] + alt.strip() + raw[brace.end() :])
            else:
                files.add(raw)
        result[row.group(1)] = files
    return result


def check_manifest(project_dir: Path, repo_root: Path, update: bool) -> tuple[int, list[str]]:
    errors = blake3_self_test()
    if errors:
        return 0, errors
    manifest_path = project_dir / "manifest.toml"
    try:
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return 0, [f"manifest.toml: {exc}"]
    if data.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"manifest.toml: `schema` must be {MANIFEST_SCHEMA}")
    spans = data.get("span")
    if not isinstance(spans, list) or not spans:
        return 0, [*errors, "manifest.toml: no `[[span]]` entries"]

    pinned: dict[str, set[str]] = {m: set() for m in REQUIRED_PROOF_MODULES}
    seen: set[tuple[str, str]] = set()
    for idx, span in enumerate(spans, start=1):
        where = f"manifest.toml span #{idx}"
        if not isinstance(span, dict) or set(span) != set(MANIFEST_KEYS):
            errors.append(f"{where}: keys must be exactly {sorted(MANIFEST_KEYS)}")
            continue
        if not all(isinstance(span[k], str) and span[k] for k in MANIFEST_KEYS):
            errors.append(f"{where}: every field must be a non-empty string")
            continue
        mod, rust_file = span["lean_module"], span["rust_file"]
        if mod not in pinned:
            errors.append(f"{where}: unknown lean_module `{mod}`")
            continue
        if span["coverage"] not in COVERAGE_KINDS:
            errors.append(f"{where}: coverage must be one of {sorted(COVERAGE_KINDS)}")
        key = (rust_file, span["anchor"])
        if key in seen:
            errors.append(f"{where}: duplicate span `{rust_file}` / {span['anchor']!r}")
        seen.add(key)
        text, err = extract_span(repo_root, rust_file, span["anchor"])
        if text is None:
            errors.append(f"{where} ({mod} :: {span['symbol']}): {err}")
            continue
        pinned[mod].add(rust_file)
        digest = blake3_hex(text.encode("utf-8"))
        if update:
            span["blake3"] = digest
        elif not BLAKE3_HEX_RE.match(span["blake3"]):
            errors.append(f"{where}: blake3 must be 64 lowercase hex digits")
        elif digest != span["blake3"]:
            errors.append(
                f"RUST DRIFT: `{rust_file}` :: {span['symbol']} (modelled by {mod}) changed: "
                f"blake3 {digest} != pinned {span['blake3']}; re-check the Lean model, then "
                "re-pin with `--update-manifest`"
            )

    harness = data.get("harness")
    if not isinstance(harness, list) or not harness:
        errors.append("manifest.toml: no `[[harness]]` entries pinning lean_diff.rs reference copies")
        harness = []
    for idx, pin in enumerate(harness, start=1):
        where = f"manifest.toml harness #{idx}"
        if not isinstance(pin, dict) or set(pin) != set(HARNESS_KEYS):
            errors.append(f"{where}: keys must be exactly {sorted(HARNESS_KEYS)}")
            continue
        text, err = extract_span(repo_root, pin["rust_file"], pin["anchor"])
        if text is None:
            errors.append(f"{where} ({pin['symbol']}): {err}")
            continue
        digest = blake3_hex(text.encode("utf-8"))
        if update:
            pin["blake3"] = digest
        elif digest != pin["blake3"]:
            errors.append(
                f"HARNESS DRIFT: `{pin['rust_file']}` :: {pin['symbol']} changed: blake3 {digest} "
                f"!= pinned {pin['blake3']}; re-check the copies against the pinned Rust spans, "
                "then re-pin with `--update-manifest`"
            )

    cited = readme_module_files(project_dir / "README.md")
    for mod in REQUIRED_PROOF_MODULES:
        want = cited.get(mod)
        if not want:
            errors.append(f"README.md: no module table row citing Rust sources for `{mod}`")
            continue
        for missing in sorted(want - pinned[mod]):
            errors.append(f"manifest.toml: `{mod}` cites `{missing}` in README.md but pins no span")
        for extra in sorted(pinned[mod] - want):
            errors.append(f"README.md: `{mod}` row does not cite pinned file `{extra}`")

    if update and not errors:
        lines = [
            "# Lean 4 <-> Rust drift manifest: BLAKE3 of every Rust item modelled by a Gondeli",
            "# proof module. Regenerate hashes ONLY after re-checking the Lean model against the",
            "# changed Rust: `python3 formal/verify_lean.py --update-manifest`.",
            "# coverage: core = replayed against gndli-core by lean_diff.rs; reference = replayed",
            "# against a hand-maintained, semantically equivalent copy in lean_diff.rs (itself",
            "# pinned below as [[harness]]); pinned = proof-only (hash-pinned).",
            "# Each hash covers the item's outer attributes plus its brace-balanced body.",
            f"schema = {MANIFEST_SCHEMA}",
        ]
        for span in spans:
            lines.append("")
            lines.append("[[span]]")
            lines.extend(f"{k} = {toml_str(span[k])}" for k in MANIFEST_KEYS)
        for pin in harness:
            lines.append("")
            lines.append("[[harness]]")
            lines.extend(f"{k} = {toml_str(pin[k])}" for k in HARNESS_KEYS)
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(spans), errors


# --------------------------------------------------------------------------------------
# Differential vectors + leanchecker
# --------------------------------------------------------------------------------------


def regular_files(directory: Path) -> tuple[dict[str, bytes], list[str]]:
    files: dict[str, bytes] = {}
    errors: list[str] = []
    if not directory.is_dir() or directory.is_symlink():
        return files, [f"`{directory}` is not a regular directory"]
    for entry in sorted(directory.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            errors.append(f"`{entry.name}`: vectors must be regular files")
            continue
        files[entry.name] = entry.read_bytes()
    return files, errors


def check_vectors(project_dir: Path, lake_bin: str, env: dict[str, str], bless: bool) -> tuple[int, list[str]]:
    committed_dir = project_dir / VECTORS_DIR
    with tempfile.TemporaryDirectory(prefix="gondeli-lean-vectors-") as tmpdir:
        proc = run_cmd([lake_bin, "exe", DUMP_EXE, tmpdir], project_dir, env, "lake exe dump_vectors")
        if proc.returncode != 0:
            return 0, ["`lake exe dump_vectors` failed"]
        fresh, errors = regular_files(Path(tmpdir))
    if errors or not fresh:
        return 0, [*errors, "`lake exe dump_vectors` produced no vector files"]
    for name, body in fresh.items():
        line_count = body.count(b"\n")
        if line_count >= MAX_LINES:
            errors.append(f"vectors/{name}: {line_count} lines (limit is strictly < {MAX_LINES})")
    if bless:
        committed_dir.mkdir(exist_ok=True)
        for stale in committed_dir.iterdir():
            if stale.name not in fresh:
                stale.unlink()
        for name, body in fresh.items():
            (committed_dir / name).write_bytes(body)
    committed, read_errors = regular_files(committed_dir)
    errors.extend(read_errors)
    for name in sorted(set(fresh) - set(committed)):
        errors.append(f"vectors/{name}: emitted by dump_vectors but not committed")
    for name in sorted(set(committed) - set(fresh)):
        errors.append(f"vectors/{name}: committed but no longer emitted by dump_vectors")
    for name in sorted(set(fresh) & set(committed)):
        if fresh[name] != committed[name]:
            new_lines = fresh[name].decode("utf-8").splitlines()
            old_lines = committed[name].decode("utf-8").splitlines()
            line_no = next(
                (i for i, (a, b) in enumerate(zip(new_lines, old_lines), start=1) if a != b),
                min(len(new_lines), len(old_lines)) + 1,
            )
            errors.append(
                f"vectors/{name}: differs from `lake exe dump_vectors` output (first at line "
                f"{line_no}); rerun with `--bless-vectors` after reviewing the Lean change"
            )
    return sum(body.count(b"\n") for body in fresh.values()), errors


def run_leanchecker(project_dir: Path, lake_bin: str, env: dict[str, str], required: bool, fresh: bool) -> tuple[str, list[str]]:
    checker = shutil.which("leanchecker", path=env.get("PATH"))
    if not checker:
        if required:
            return "missing", ["`leanchecker` not found on PATH (required by --require-leanchecker)"]
        return "skipped (not installed)", []
    cmd = [lake_bin, "env", "leanchecker", *(["--fresh"] if fresh else []), *REQUIRED_PROOF_MODULES]
    proc = run_cmd(cmd, project_dir, env, "leanchecker")
    if proc.returncode != 0:
        return "failed", ["leanchecker rejected the compiled proof modules"]
    return f"ok ({len(REQUIRED_PROOF_MODULES)} modules{', fresh' if fresh else ''})", []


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
        default=DEFAULT_MIN_THEOREMS,
        help=f"Minimum required theorem count across proof modules (default: {DEFAULT_MIN_THEOREMS}).",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Re-pin manifest.toml BLAKE3 hashes to the current Rust sources (after review).",
    )
    parser.add_argument(
        "--bless-vectors",
        action="store_true",
        help="Overwrite lean4/vectors/ with fresh `lake exe dump_vectors` output (after review).",
    )
    parser.add_argument(
        "--require-leanchecker",
        action="store_true",
        help="Fail if `leanchecker` is not installed (default: skip with a note).",
    )
    parser.add_argument(
        "--leanchecker-fresh",
        action="store_true",
        help="Run leanchecker with `--fresh` (re-checks the whole import closure; slower).",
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
    proof_modules = {m: ds for m, ds in per_module.items() if m.startswith("Gondeli.")}
    all_theorems = [t for m in sorted(per_module) for t in per_module[m]]

    if sorted(proof_modules) != sorted(REQUIRED_PROOF_MODULES):
        scan_errors.append(
            f"expected exactly proof modules {list(REQUIRED_PROOF_MODULES)}, found {sorted(proof_modules)}"
        )
    for mod, decls in per_module.items():
        if mod not in proof_modules and decls:
            scan_errors.append(f"non-proof module `{mod}` must not declare theorems/instances")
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

    repo_root = project_dir.parent.parent
    span_count, manifest_errors = check_manifest(project_dir, repo_root, args.update_manifest)
    for err in manifest_errors:
        sys.stderr.write(f"[verify_lean] MANIFEST ERROR: {err}\n")
    vector_lines, vector_errors = check_vectors(project_dir, lake_bin, env, args.bless_vectors)
    for err in vector_errors:
        sys.stderr.write(f"[verify_lean] VECTOR ERROR: {err}\n")
    checker_status, checker_errors = run_leanchecker(
        project_dir, lake_bin, env, args.require_leanchecker, args.leanchecker_fresh
    )
    for err in checker_errors:
        sys.stderr.write(f"[verify_lean] LEANCHECKER ERROR: {err}\n")
    if manifest_errors or vector_errors or checker_errors:
        return 1

    print(f"[verify_lean] OK ({lean_version})")
    print(f"[verify_lean] proof_modules={len(proof_modules)} total_theorems={len(all_theorems)}")
    for mod in sorted(proof_modules):
        print(f"  - {mod}: {len(proof_modules[mod])} theorems")
    axioms_str = ", ".join(sorted(used_axioms)) if used_axioms else "(none)"
    print(f"[verify_lean] axioms_used=[{axioms_str}] (0 disallowed, 0 sorry/admit/axiom)")
    verb = "re-pinned" if args.update_manifest else "match"
    print(f"[verify_lean] manifest: {span_count} Rust spans, BLAKE3 {verb} current sources")
    verb = "blessed" if args.bless_vectors else "byte-identical to `lake exe dump_vectors`"
    print(f"[verify_lean] vectors: {vector_lines} lines {verb}")
    print(f"[verify_lean] leanchecker: {checker_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
