#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Rust code-stripping, print_stderr, Gate P+, and web-asset checks for `lint_hygiene.py`."""

from __future__ import annotations

import bisect
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

HYGIENE_RE = re.compile(r"//\s*HYGIENE:\s*\S")
HYGIENE_ANY_RE = re.compile(r"(?://|/\*|<!--)\s*HYGIENE:\s*\S")
WEB_ASSET_EXTS = {".ts", ".js", ".html", ".css"}
WEB_FORBIDDEN_RE = re.compile(
    r"https?://|innerHTML|outerHTML|insertAdjacentHTML|document\.write"
    r"|\beval\s*\(|new\s+Function|javascript:|\bon[a-z]+\s*=|\bsrcdoc\b|dangerouslySetInnerHTML",
    re.I,
)
PRINT_STDERR_RE = re.compile(r"\b(?:eprintln|eprint|dbg)!\s*[\(\[\{]")
STDERR_WRITE_FMT_RE = re.compile(
    r"\bwrite_fmt\s*\(\s*&\s*mut\s+(?:(?:::)?std\s*::\s*)?(?:io\s*::\s*)?stderr\s*\(\s*\)"
    r"|\b(?:(?:::)?std\s*::\s*)?(?:io\s*::\s*)?stderr\s*\(\s*\)"
    r"\s*(?:\.\s*lock\s*\(\s*\)\s*)?\.\s*write_fmt\s*\(",
    re.S,
)
MOD_DECL_RE = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;")
PATH_ATTR_RE = re.compile(r'#\[\s*path\s*=\s*"([^"]+)"\s*\]')
INCLUDE_RE = re.compile(r'\binclude!\s*\(\s*"([^"]+)"\s*\)')
CFG_ATTR_START_RE = re.compile(r"#\[\s*cfg\s*\(")
CFG_PRED_CALL_RE = re.compile(r"^(all|any|not)\s*\((.*)\)$", re.S)
NOT_TEST_PRED_RE = re.compile(r"^not\s*\(\s*test\s*\)$")
JSON_MACRO_RE = re.compile(r"\b(?:serde_json\s*::\s*)?json!\s*[\(\[\{]")
SERDE_JSON_VALUE_MAP_RE = re.compile(
    r"\bserde_json\s*::\s*(?:(?:value|map)\s*::\s*)?(?:Value|Map)\b"
)
SERDE_JSON_USE_GROUP_RE = re.compile(
    r"\buse\s+(?:::\s*)?serde_json\s*::\s*(?:(?:value|map)\s*::\s*)?\{[^;]*\b(?:Value|Map)\b[^;]*;",
    re.S,
)
VALUE_OR_MAP_IDENT_RE = re.compile(r"\b(?:Value|Map)\b")
PUB_USE_RE = re.compile(r"^\s*pub(?:\s*\([^)]*\))?\s+use\b")
IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
FFI_EXPORT_RE = re.compile(r"#\[\s*(?:unsafe\s*\(\s*)?(?:no_mangle|export_name)\b")
PUB_ITEM_RE = re.compile(
    r"^\s*(pub(?:\s*\([^)]*\))?)\s+"
    r"(?:(?:default|const|async|unsafe)\s+)*"
    r'(?:extern\s+""\s+)?'
    r"(fn|struct|enum|trait|type|const|static|union)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b"
)
LOCAL_TYPE_RE = re.compile(
    r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:struct|enum|trait|type|union)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b"
)
MACRO_RULES_RE = re.compile(r"^\s*macro_rules!\s+([a-zA-Z_][a-zA-Z0-9_]*)\b")
IMPL_START_RE = re.compile(r"^\s*(?:unsafe\s+)?impl(?:\b|<)")
GATE_SKIP_FILENAMES = {"lib.rs", "main.rs", "mod.rs", "tests.rs", "build.rs"}


def has_nearby_marker(lines: list[str], idx: int, pattern: re.Pattern[str], lookback: int) -> bool:
    """Return True if `pattern` matches `lines[max(0, idx - lookback) ..= idx]`."""
    start = max(0, idx - lookback)
    for j in range(start, idx + 1):
        if pattern.search(lines[j]):
            return True
    return False


def strip_rust_line_with_raw(
    line: str, block_depth: int, raw_hashes: int | None
) -> tuple[str, int, int | None]:
    """Strip Rust comments (including nested `/* /* */ */`), strings, and raw strings across lines."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if raw_hashes is not None:
            if line[i] == '"' and line[i + 1 : i + 1 + raw_hashes] == "#" * raw_hashes:
                i += 1 + raw_hashes
                raw_hashes = None
            else:
                i += 1
            continue
        if block_depth > 0:
            two = line[i : i + 2]
            if two == "/*":
                block_depth += 1
                i += 2
            elif two == "*/":
                block_depth -= 1
                i += 2
            else:
                i += 1
            continue
        ch = line[i]
        nxt = line[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            break
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if ch == "r" and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")):
            j = i + 1
            while j < n and line[j] == "#":
                j += 1
            if j < n and line[j] == '"':
                out.append('""')
                raw_hashes = j - (i + 1)
                i = j + 1
                continue
        if ch == '"':
            out.append('""')
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'" and i + 2 < n and (line[i + 2] == "'" or (line[i + 1] == "\\" and i + 3 < n)):
            i += 3
            while i < n and line[i - 1] != "'":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), block_depth, raw_hashes


def _split_cfg_args(expr: str) -> list[str]:
    """Split a `cfg(...)` predicate argument list on top-level commas."""
    args: list[str] = []
    depth = 0
    in_str = False
    start = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            part = expr[start:i].strip()
            if part:
                args.append(part)
            start = i + 1
        i += 1
    tail = expr[start:].strip()
    if tail:
        args.append(tail)
    return args


def _cfg_pred_is_test_only(pred: str) -> bool:
    """Return True iff `pred` requires `test` (top-level `test` or `all(..., test, ...)` without `not(test)`)."""
    s = pred.strip()
    if s == "test":
        return True
    match = CFG_PRED_CALL_RE.match(s)
    if not match:
        return False
    op, inner = match.group(1), match.group(2)
    if op != "all":
        return False
    args = _split_cfg_args(inner)
    if not args or any(NOT_TEST_PRED_RE.match(arg) for arg in args):
        return False
    return any(_cfg_pred_is_test_only(arg) for arg in args)


def _is_cfg_test_attr(text: str) -> bool:
    """Return True if `text` contains a test-only `#[cfg(...)]` attribute."""
    for match in CFG_ATTR_START_RE.finditer(text):
        i = match.end()
        depth = 1
        in_str = False
        while i < len(text) and depth > 0:
            ch = text[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        if depth == 0 and text[i:].lstrip().startswith("]"):
            if _cfg_pred_is_test_only(text[match.end() : i - 1]):
                return True
    return False


def _consume_outer_attrs(text: str, attr_depth: int) -> tuple[int, str, str]:
    """Consume leading outer `#[...]` attribute tokens (continuing if `attr_depth > 0`)."""
    n = len(text)
    i = 0
    while i < n:
        if attr_depth == 0:
            while i < n and text[i].isspace():
                i += 1
            if i + 1 < n and text[i] == "#" and text[i + 1] == "[":
                attr_depth = 1
                i += 2
            else:
                break
        else:
            ch = text[i]
            if ch == "[":
                attr_depth += 1
            elif ch == "]":
                attr_depth -= 1
            i += 1
    return attr_depth, text[:i], text[i:].strip()


def strip_rust_code_no_cfg_test(lines: list[str]) -> list[tuple[int, str]]:
    """Return `(lineno, code)` pairs outside `#[cfg(test)]` items/blocks."""
    result: list[tuple[int, str]] = []
    block_depth, raw_hashes = 0, None
    depth, skip_until_depth, pending = 0, None, False
    attr_depth = 0
    attr_buf: list[tuple[int, str]] = []
    attr_parts: list[str] = []
    for lineno, raw in enumerate(lines, start=1):
        code, block_depth, raw_hashes = strip_rust_line_with_raw(raw, block_depth, raw_hashes)
        opens, closes, stripped = code.count("{"), code.count("}"), code.strip()
        if skip_until_depth is not None:
            depth += opens - closes
            if depth <= skip_until_depth and closes > 0:
                skip_until_depth = None
            continue
        if not stripped:
            continue
        if attr_depth > 0 or stripped.startswith("#["):
            attr_depth, attr_part, rest = _consume_outer_attrs(stripped, attr_depth)
            attr_buf.append((lineno, code))
            attr_parts.append(attr_part)
            if attr_depth > 0:
                depth += opens - closes
                continue
            attr_blob = "\n".join(attr_parts)
            is_test = _is_cfg_test_attr(attr_blob)
            if is_test or pending:
                pending = True
                attr_buf = []
                attr_parts = []
                depth += attr_part.count("{") - attr_part.count("}")
                if not rest:
                    continue
                stripped = rest
                opens, closes = rest.count("{"), rest.count("}")
            else:
                result.extend(attr_buf)
                attr_buf = []
                attr_parts = []
                depth += opens - closes
                continue
        if pending:
            if opens > 0:
                target = depth
                depth += opens - closes
                if depth > target:
                    skip_until_depth = target
                pending = False
                continue
            if stripped.endswith(";"):
                pending = False
            depth += opens - closes
            continue
        result.append((lineno, code))
        depth += opens - closes
    if attr_buf and not pending:
        result.extend(attr_buf)
    return result


def collect_crate_modules(src_dir: Path) -> tuple[set[Path], set[Path]]:
    """Return `(declared_prod, declared_test)` resolved `.rs` paths under `src_dir`."""
    declared_prod: set[Path] = set()
    declared_test: set[Path] = set()
    for path in sorted(src_dir.rglob("*.rs")):
        if path.is_symlink():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        pending_code_attrs: list[str] = []
        pending_raw_attrs: list[str] = []
        attr_depth = 0
        block_depth = 0
        raw_hashes: int | None = None
        for raw in lines:
            for inc in INCLUDE_RE.finditer(raw):
                target = (path.parent / inc.group(1)).resolve()
                if target.is_file():
                    declared_prod.add(target)
            code, block_depth, raw_hashes = strip_rust_line_with_raw(raw, block_depth, raw_hashes)
            stripped = code.strip()
            if not stripped:
                continue
            if attr_depth > 0 or stripped.startswith("#["):
                attr_depth, attr_part, rest = _consume_outer_attrs(stripped, attr_depth)
                pending_code_attrs.append(attr_part)
                pending_raw_attrs.append(raw.strip())
                if attr_depth > 0 or not rest:
                    continue
                stripped = rest
            mod_match = MOD_DECL_RE.match(stripped)
            if mod_match:
                mod_name = mod_match.group(1)
                code_blob = "\n".join(pending_code_attrs)
                raw_blob = " ".join(pending_raw_attrs)
                is_test = _is_cfg_test_attr(code_blob)
                path_match = PATH_ATTR_RE.search(raw_blob)
                candidates: list[Path] = []
                if path_match:
                    candidates.append((path.parent / path_match.group(1)).resolve())
                    if path.name not in {"lib.rs", "main.rs", "mod.rs"}:
                        candidates.append((path.parent / path.stem / path_match.group(1)).resolve())
                else:
                    base = (
                        path.parent
                        if path.name in {"lib.rs", "main.rs", "mod.rs"}
                        else path.parent / path.stem
                    )
                    candidates.append((base / f"{mod_name}.rs").resolve())
                    candidates.append((base / mod_name / "mod.rs").resolve())
                for cand in candidates:
                    if cand.is_file():
                        (declared_test if is_test else declared_prod).add(cand)
                        break
            pending_code_attrs = []
            pending_raw_attrs = []
    return declared_prod, declared_test


def _is_gate_candidate(src_dir: Path, path: Path) -> bool:
    if path.is_symlink() or path.name in GATE_SKIP_FILENAMES:
        return False
    rel_parts = path.relative_to(src_dir).parts
    return "bin" not in rel_parts[:-1]


def _parse_impl_header(header: str) -> tuple[bool, str | None]:
    """Return `(is_trait_impl, target_type_ident)` from an `impl ... {` header."""
    body = re.sub(r"^\s*(?:unsafe\s+)?impl\b", "", header, count=1).strip()
    if body.startswith("<"):
        angle = 0
        for idx, ch in enumerate(body):
            angle += (ch == "<") - (ch == ">")
            if angle == 0:
                body = body[idx + 1 :].strip()
                break
    angle, for_pos, cut_pos = 0, None, len(body)
    for i, ch in enumerate(body):
        if ch in "<>":
            angle = max(0, angle + (1 if ch == "<" else -1))
        elif angle == 0:
            if ch == "{" or (
                (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_"))
                and re.match(r"where\b", body[i:])
            ):
                cut_pos = i
                break
            if (
                for_pos is None
                and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_"))
                and re.match(r"for\b", body[i:])
            ):
                for_pos = i
    head = body[:cut_pos].strip()
    target = re.sub(r"<.*>", "", head[for_pos + 3 :] if for_pos is not None else head)
    match = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)", target.split("::")[-1].strip())
    return for_pos is not None, (match.group(1) if match else None)


def _iter_prod_src_dirs(root: Path) -> list[Path]:
    dirs: list[Path] = []
    for base in (root / "crates", root / "platforms" / "crates"):
        if not base.is_dir():
            continue
        for crate_dir in sorted(base.iterdir(), key=lambda p: p.name):
            src_dir = crate_dir / "src"
            if src_dir.is_dir() and not src_dir.is_symlink():
                dirs.append(src_dir)
    fuzz_src = root / "fuzz" / "src"
    if fuzz_src.is_dir() and not fuzz_src.is_symlink():
        dirs.append(fuzz_src)
    return dirs


def check_print_stderr(root: Path, errors: list[str]) -> None:
    """Flag `eprintln!`/`eprint!`/`dbg!` and `write_fmt` to `stderr()` across `crates/`, `fuzz/`, `platforms/`."""
    for src_dir in _iter_prod_src_dirs(root):
        _, declared_test = collect_crate_modules(src_dir)
        for path in sorted(src_dir.rglob("*.rs")):
            if path.is_symlink() or path.name == "tests.rs" or path.resolve() in declared_test:
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            rel = path.relative_to(root)
            prod_lines = strip_rust_code_no_cfg_test(lines)
            code_chunks: list[str] = []
            line_starts: list[int] = []
            chunk_linenos: list[int] = []
            cursor = 0
            for lineno, code in prod_lines:
                line_starts.append(cursor)
                chunk_linenos.append(lineno)
                code_chunks.append(code)
                cursor += len(code) + 1
                if PRINT_STDERR_RE.search(code) and not has_nearby_marker(
                    lines, lineno - 1, HYGIENE_RE, lookback=1
                ):
                    errors.append(
                        f"{rel}:{lineno}: `eprintln!`/`eprint!`/`dbg!` disallowed in production "
                        "code (add `// HYGIENE: <reason>` if genuinely required)"
                    )
            if code_chunks:
                joined = "\n".join(code_chunks)
                for match in STDERR_WRITE_FMT_RE.finditer(joined):
                    start_pos = bisect.bisect_right(line_starts, match.start()) - 1
                    end_pos = bisect.bisect_right(line_starts, max(match.start(), match.end() - 1)) - 1
                    start_ln = chunk_linenos[start_pos]
                    end_ln = chunk_linenos[end_pos]
                    if has_nearby_marker(lines, start_ln - 1, HYGIENE_RE, lookback=1) or (
                        has_nearby_marker(lines, end_ln - 1, HYGIENE_RE, lookback=1)
                    ):
                        continue
                    errors.append(
                        f"{rel}:{start_ln}: `write_fmt` targeting `stderr()` disallowed in production "
                        "code (use structured logging or add `// HYGIENE: <reason>`)"
                    )


def _is_prod_typed_json_path(root: Path, src_dir: Path, path: Path, declared_test: set[Path]) -> bool:
    if path.is_symlink() or path.resolve() in declared_test:
        return False
    name = path.name
    if name == "tests.rs" or name.endswith("_tests.rs") or name.startswith("tests_"):
        return False
    if "third_party" in path.relative_to(root).parts:
        return False
    if "tests" in path.relative_to(src_dir).parts[:-1]:
        return False
    return True


def check_typed_json(root: Path, errors: list[str]) -> None:
    """Flag `json!`/`serde_json::json!` unconditionally and `serde_json::{Value,Map}` without `// HYGIENE:`."""
    for src_dir in _iter_prod_src_dirs(root):
        _, declared_test = collect_crate_modules(src_dir)
        for path in sorted(src_dir.rglob("*.rs")):
            if not _is_prod_typed_json_path(root, src_dir, path, declared_test):
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            rel = path.relative_to(root)
            prod_lines = strip_rust_code_no_cfg_test(lines)
            code_chunks: list[str] = []
            line_starts: list[int] = []
            chunk_linenos: list[int] = []
            cursor = 0
            for lineno, code in prod_lines:
                line_starts.append(cursor)
                chunk_linenos.append(lineno)
                code_chunks.append(code)
                cursor += len(code) + 1
                if JSON_MACRO_RE.search(code):
                    errors.append(
                        f"{rel}:{lineno}: `json!` / `serde_json::json!` macro disallowed in "
                        "production code (use typed `#[derive(Serialize)]` structs)"
                    )
            if not code_chunks:
                continue
            joined = "\n".join(code_chunks)
            for match in SERDE_JSON_VALUE_MAP_RE.finditer(joined):
                start_pos = bisect.bisect_right(line_starts, match.start()) - 1
                end_pos = bisect.bisect_right(line_starts, max(match.start(), match.end() - 1)) - 1
                start_ln = chunk_linenos[start_pos]
                end_ln = chunk_linenos[end_pos]
                if has_nearby_marker(lines, start_ln - 1, HYGIENE_RE, lookback=2) or (
                    has_nearby_marker(lines, end_ln - 1, HYGIENE_RE, lookback=2)
                ):
                    continue
                errors.append(
                    f"{rel}:{start_ln}: `{match.group(0).strip()}` disallowed in production code "
                    "(use typed serde structs or add `// HYGIENE: <reason>`)"
                )
            for match in SERDE_JSON_USE_GROUP_RE.finditer(joined):
                start_pos = bisect.bisect_right(line_starts, match.start()) - 1
                start_ln = chunk_linenos[start_pos]
                tok_match = VALUE_OR_MAP_IDENT_RE.search(match.group(0))
                tok_pos = (
                    bisect.bisect_right(line_starts, match.start() + tok_match.start()) - 1
                    if tok_match
                    else start_pos
                )
                tok_ln = chunk_linenos[tok_pos]
                if has_nearby_marker(lines, start_ln - 1, HYGIENE_RE, lookback=2) or (
                    has_nearby_marker(lines, tok_ln - 1, HYGIENE_RE, lookback=2)
                ):
                    continue
                errors.append(
                    f"{rel}:{start_ln}: `use serde_json::{{..., Value/Map, ...}}` disallowed in "
                    "production code (use typed serde structs or add `// HYGIENE: <reason>`)"
                )


def _scan_module_exports(
    prod_lines: list[tuple[int, str]],
) -> tuple[bool, set[str], list[tuple[str, str]], set[str], list[tuple[str, str, str]]]:
    """Return `(has_ffi, local_types, top_items, trait_targets, impl_methods)`."""
    depth, has_ffi, pending_macro = 0, False, False
    local_types: set[str] = set()
    top_items: list[tuple[str, str]] = []
    trait_targets: set[str] = set()
    impl_methods: list[tuple[str, str, str]] = []
    impl_buf: list[str] = []
    in_impl_depth: int | None = None
    cur_target: str | None = None
    for _, code in prod_lines:
        stripped = code.strip()
        if FFI_EXPORT_RE.search(stripped):
            has_ffi = True
        if depth == 0:
            if impl_buf or (IMPL_START_RE.match(stripped) and ("{" in stripped or ";" not in stripped)):
                impl_buf.append(stripped)
                if "{" in stripped:
                    is_trait, cur_target = _parse_impl_header(" ".join(impl_buf))
                    impl_buf = []
                    if is_trait and cur_target:
                        trait_targets.add(cur_target)
                    elif cur_target:
                        in_impl_depth = 1
                        inline_body = stripped.split("{", 1)[1].strip()
                        pm = PUB_ITEM_RE.match(inline_body)
                        if pm and pm.group(2) == "fn":
                            impl_methods.append((pm.group(1).replace(" ", ""), pm.group(3), cur_target))
                elif ";" in stripped:
                    impl_buf = []
            else:
                if "#[macro_export]" in stripped:
                    pending_macro = True
                if lt := LOCAL_TYPE_RE.match(stripped):
                    local_types.add(lt.group(1))
                if pm := PUB_ITEM_RE.match(stripped):
                    top_items.append((pm.group(1).replace(" ", ""), pm.group(3)))
                    pending_macro = False
                elif pending_macro and (mm := MACRO_RULES_RE.match(stripped)):
                    top_items.append(("pub", mm.group(1)))
                    pending_macro = False
        elif in_impl_depth is not None and depth == in_impl_depth and cur_target:
            pm = PUB_ITEM_RE.match(stripped)
            if pm and pm.group(2) == "fn":
                impl_methods.append((pm.group(1).replace(" ", ""), pm.group(3), cur_target))
        depth += code.count("{") - code.count("}")
        if in_impl_depth is not None and depth < in_impl_depth:
            in_impl_depth, cur_target = None, None
    return has_ffi, local_types, top_items, trait_targets, impl_methods


def check_gate_p_plus(root: Path, errors: list[str]) -> None:
    """Gate P+: detect phantom modules and zero-caller unwired islands under `crates/*/src/`."""
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return
    crate_mods: dict[str, tuple[set[Path], set[Path]]] = {}
    all_test_files: set[Path] = set()
    for crate_dir in sorted(crates_dir.iterdir(), key=lambda p: p.name):
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        prod_m, test_m = collect_crate_modules(src_dir)
        crate_mods[crate_dir.name] = (prod_m, test_m)
        all_test_files.update(test_m)
        for path in sorted(src_dir.rglob("*.rs")):
            if not _is_gate_candidate(src_dir, path):
                continue
            rp = path.resolve()
            if rp in test_m:
                continue
            if rp not in prod_m:
                rel = path.relative_to(root)
                errors.append(
                    f"{rel}: phantom module (not declared by any `mod` in {crate_dir.name}/src/)"
                )

    caller_paths = sorted(
        list(crates_dir.glob("*/src/**/*.rs"))
        + list(crates_dir.glob("*/examples/**/*.rs"))
        + list((root / "fuzz").glob("src/**/*.rs"))
    )
    global_refs: dict[str, set[Path]] = {}
    crate_refs: dict[tuple[str, str], set[Path]] = {}
    crate_reexports: dict[tuple[str, str], set[Path]] = {}
    prod_cache: dict[Path, list[tuple[int, str]]] = {}

    for path in caller_paths:
        if path.is_symlink() or path.name == "tests.rs" or path.resolve() in all_test_files:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        rel = path.relative_to(root)
        in_crate_src = len(rel.parts) >= 3 and rel.parts[0] == "crates" and rel.parts[2] == "src"
        cname = rel.parts[1] if rel.parts[0] == "crates" else "__fuzz__"
        prod_lines = strip_rust_code_no_cfg_test(lines)
        if in_crate_src:
            prod_cache[path] = prod_lines
        in_pub_use = False
        for _, code in prod_lines:
            stripped = code.strip()
            if in_pub_use or PUB_USE_RE.match(stripped):
                if in_crate_src:
                    for ident in IDENT_RE.findall(stripped):
                        crate_reexports.setdefault((cname, ident), set()).add(path)
                in_pub_use = ";" not in stripped
                continue
            if MOD_DECL_RE.match(stripped):
                continue
            for ident in IDENT_RE.findall(stripped):
                global_refs.setdefault(ident, set()).add(path)
                if in_crate_src:
                    crate_refs.setdefault((cname, ident), set()).add(path)

    for crate_dir in sorted(crates_dir.iterdir(), key=lambda p: p.name):
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        cname = crate_dir.name
        prod_m, test_m = crate_mods[cname]
        for path in sorted(src_dir.rglob("*.rs")):
            if not _is_gate_candidate(src_dir, path):
                continue
            rp = path.resolve()
            if rp in test_m or rp not in prod_m:
                continue
            prod_lines = prod_cache.get(path, [])
            has_ffi, local_types, top_items, trait_impl_targets, impl_methods = (
                _scan_module_exports(prod_lines)
            )
            if has_ffi:
                continue
            ext_trait_wired = any(
                t not in local_types and bool(global_refs.get(t, set()) - {path})
                for t in trait_impl_targets
            )
            if ext_trait_wired:
                continue
            ext_methods = [(v, n, t) for v, n, t in impl_methods if t not in local_types]
            if not top_items and not ext_methods:
                continue
            wired = False
            for vis, name in top_items:
                refs = (
                    global_refs.get(name, set()) if vis == "pub" else crate_refs.get((cname, name), set())
                )
                if refs - {path}:
                    wired = True
                    break
            if not wired:
                for vis, name, target in ext_methods:
                    refs = (
                        global_refs.get(name, set())
                        if vis == "pub"
                        else crate_refs.get((cname, name), set())
                    )
                    if (refs - {path}) and (global_refs.get(target, set()) - {path}):
                        wired = True
                        break
            if not wired:
                rel = path.relative_to(root)
                first_item = top_items[0][1] if top_items else ext_methods[0][1]
                reexp = sum(
                    1 for _, name in top_items if crate_reexports.get((cname, name), set()) - {path}
                )
                sample_names = [n for _, n in top_items[:4]] or [n for _, n, _ in ext_methods[:4]]
                total = len(top_items) + len(ext_methods)
                errors.append(
                    f"{rel}:{first_item}: unwired island (0 non-test callers; "
                    f"{total} pub item(s), {reexp} re-exported only; sample: {', '.join(sample_names)})"
                )


def check_web_assets(
    root: Path,
    errors: list[str],
    *,
    max_lines: int,
    line_count_exts: set[str],
    scan_text_exts: set[str],
    forbidden_patterns: list[tuple[str, re.Pattern[str]]],
    check_web_ts: bool = False,
) -> None:
    """Enforce LOC, corp-leak, zero-CDN/XSS, and JS-freshness checks on `crates/gndli-web/web/`."""
    web_dir = root / "crates" / "gndli-web" / "web"
    if not web_dir.is_dir():
        return
    for path in sorted(web_dir.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in WEB_ASSET_EXTS:
            continue
        rel = path.relative_to(root)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: unreadable web asset: {exc}")
            continue
        if suffix not in line_count_exts and len(lines) >= max_lines:
            errors.append(f"{rel}: {len(lines)} lines (limit is strictly < {max_lines})")
        for idx, line in enumerate(lines, start=1):
            if suffix not in scan_text_exts:
                for label, pattern in forbidden_patterns:
                    if pattern.search(line):
                        errors.append(f"{rel}:{idx}: forbidden {label}")
            match = WEB_FORBIDDEN_RE.search(line)
            if match and not has_nearby_marker(lines, idx - 1, HYGIENE_ANY_RE, lookback=1):
                errors.append(f"{rel}:{idx}: forbidden web CDN/XSS pattern `{match.group(0)}`")

    ts_src = web_dir / "src"
    if ts_src.is_dir():
        for ts_file in sorted(ts_src.rglob("*.ts")):
            if ts_file.is_symlink() or ts_file.name.endswith(".d.ts"):
                continue
            rel_js = ts_file.relative_to(ts_src).with_suffix(".js")
            expected_js = web_dir / rel_js
            if not expected_js.is_file():
                errors.append(
                    f"{ts_file.relative_to(root)}: missing compiled sibling `{expected_js.relative_to(root)}`"
                )

    tsconfig = web_dir / "tsconfig.json"
    if check_web_ts and tsconfig.is_file():
        tsc = shutil.which("tsc")
        if tsc is None:
            errors.append("crates/gndli-web/web: `tsc` not found in PATH for --check-web-ts")
            return
        with tempfile.TemporaryDirectory(prefix="gndli-tsc-") as tmp_str:
            tmp_dir = Path(tmp_str)
            emit = subprocess.run(
                [tsc, "-p", str(tsconfig), "--outDir", str(tmp_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if emit.returncode != 0:
                detail = (emit.stdout + emit.stderr).strip().splitlines()[:5]
                errors.append(f"crates/gndli-web/web: `tsc` check/emit failed: {' | '.join(detail)}")
                return
            for emitted in sorted(tmp_dir.rglob("*.js")):
                rel_out = emitted.relative_to(tmp_dir)
                committed = web_dir / rel_out
                if not committed.is_file():
                    errors.append(f"crates/gndli-web/web/{rel_out}: missing emitted JS file")
                elif emitted.read_bytes() != committed.read_bytes():
                    errors.append(
                        f"crates/gndli-web/web/{rel_out}: stale JS (differs from `tsc -p tsconfig.json`)"
                    )
