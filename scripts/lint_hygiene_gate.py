#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Gate P+ for `lint_hygiene.py`: phantom modules, unwired islands, and per-item unwired `pub` API.

Production callers are `crates/*/src/**/*.rs` outside `#[cfg(test)]` code and test modules;
`crates/*/examples/`, `crates/*/tests/`, `benches/`, and `fuzz/` never count as callers.

Every top-level plain-`pub` item of a production module (including `lib.rs` / `mod.rs`) must be
"wired": referenced by identifier from another production file, or reachable (by identifier,
transitively) from a wired item, a wired `impl`, an FFI/binding export, or a top-level macro
invocation in the same file. Intentional library API that is not yet consumed carries an explicit
`// PUBLIC-SDK: <reason>` comment directly above the item (or above / between its attributes).
Pre-existing unwired items are grandfathered in `lint_hygiene_gate_baseline.py`.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lint_hygiene_checks import (  # noqa: E402
    FFI_EXPORT_RE,
    GATE_SKIP_FILENAMES,
    IDENT_RE,
    IMPL_START_RE,
    LOCAL_TYPE_RE,
    MACRO_RULES_RE,
    MOD_DECL_RE,
    PUB_ITEM_RE,
    PUB_USE_RE,
    collect_crate_modules,
    strip_rust_code_no_cfg_test,
)
from lint_hygiene_gate_baseline import GATE_P_PLUS_BASELINE  # noqa: E402

PUBLIC_SDK_RE = re.compile(r"//\s*PUBLIC-SDK:\s*\S")
# Attributes that export an item to a runtime outside the Rust call graph (C ABI, wasm, Python).
ROOT_ATTR_RE = re.compile(
    r"\b(?:no_mangle|export_name|wasm_bindgen|pyfunction|pyclass|pymodule|pymethods"
    r"|proc_macro|proc_macro_derive|proc_macro_attribute)\b"
)
GATE_ITEM_RE = re.compile(
    r"^(pub(?:\s*\([^)]*\))?\s+)?"
    r"(?:(?:default|const|async|unsafe|safe)\s+)*"
    r'(?:extern\s+""\s+)?'
    r"(fn|struct|enum|trait|type|const|static|union)\s+(?:mut\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\b"
)
ITEM_START_RE = re.compile(
    r"^(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:default|const|async|unsafe|safe)\s+)*"
    r"(?:fn|struct|enum|trait|type|const|static|union|impl|mod|use|macro_rules!)(?:\b|<)"
)
# Serde/schemars attributes naming a Rust path inside a string literal (stripped from `code`).
ATTR_STR_REF_RE = re.compile(
    r'\b(?:with|default|serialize_with|deserialize_with|skip_serializing_if|try_from|from|into'
    r'|remote)\s*=\s*"([^"]+)"'
)
USE_OR_EXTERN_CRATE_RE = re.compile(r"^(?:pub(?:\s*\([^)]*\))?\s+)?(?:use|extern\s+crate)\b")
ISLAND_KEY = "<island>"
BASELINE_FILE = "scripts/lint_hygiene_gate_baseline.py"


def _line_idents(code: str, raw: str) -> list[str]:
    """Identifiers in stripped `code`, plus Rust paths named by serde/schemars attribute strings."""
    idents = IDENT_RE.findall(code)
    if '"' in raw:
        for match in ATTR_STR_REF_RE.finditer(raw):
            idents.extend(IDENT_RE.findall(match.group(1)))
    return idents


def _is_gate_candidate(src_dir: Path, path: Path) -> bool:
    if path.is_symlink() or path.name in GATE_SKIP_FILENAMES:
        return False
    rel_parts = path.relative_to(src_dir).parts
    return "bin" not in rel_parts[:-1]


def _is_item_candidate(src_dir: Path, path: Path) -> bool:
    """Per-item candidates additionally include `lib.rs` / `mod.rs` (never `main.rs` / `bin/`)."""
    if path.is_symlink() or path.name in {"main.rs", "tests.rs", "build.rs"}:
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


@dataclass
class _Node:
    """One top-level Rust item, `impl` block, or anonymous root (macro call, inline `mod`, `extern` block)."""

    kind: str  # "item" | "impl" | "anon" | "use"
    vis: str
    name: str
    start: int  # first line including outer attributes (1-based)
    lineno: int  # line of the item keyword (1-based)
    root: bool = False
    idents: set[str] = field(default_factory=set)
    header: list[str] = field(default_factory=list)
    target: str | None = None
    is_trait_impl: bool = False


def _consume_attrs(text: str, depth: int) -> tuple[int, str, str]:
    """Consume leading `#[...]` / `#![...]` attribute tokens (continuing if `depth > 0`)."""
    i, n = 0, len(text)
    while i < n:
        if depth == 0:
            while i < n and text[i].isspace():
                i += 1
            if text.startswith("#[", i):
                depth, i = 1, i + 2
            elif text.startswith("#![", i):
                depth, i = 1, i + 3
            else:
                break
        else:
            ch = text[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            i += 1
    return depth, text[:i], text[i:].strip()


def _start_node(stripped: str, lineno: int, start: int, attrs: str) -> _Node:
    root = bool(ROOT_ATTR_RE.search(attrs))
    if m := GATE_ITEM_RE.match(stripped):
        vis = (m.group(1) or "").replace(" ", "").strip()
        return _Node("item", vis, m.group(3), start, lineno, root)
    if mm := MACRO_RULES_RE.match(stripped):
        vis = "pub" if "macro_export" in attrs else ""
        return _Node("item", vis, mm.group(1), start, lineno, root)
    if IMPL_START_RE.match(stripped):
        return _Node("impl", "", "", start, lineno, root)
    if USE_OR_EXTERN_CRATE_RE.match(stripped) or MOD_DECL_RE.match(stripped):
        return _Node("use", "", "", start, lineno)
    return _Node("anon", "", "", start, lineno, True)


def _finish_node(node: _Node, nodes: list[_Node]) -> None:
    if node.kind == "impl":
        node.is_trait_impl, node.target = _parse_impl_header(" ".join(node.header))
    node.header = []
    nodes.append(node)


def scan_top_nodes(prod_lines: list[tuple[int, str]], lines: list[str]) -> list[_Node]:
    """Split production code into top-level nodes with their identifier sets."""
    nodes: list[_Node] = []
    depth, attr_depth = 0, 0
    cur: _Node | None = None
    cur_brace = False
    attr_start: int | None = None
    attr_text: list[str] = []
    for lineno, code in prod_lines:
        stripped = code.strip()
        if depth == 0 and cur is not None and not cur_brace and ITEM_START_RE.match(stripped):
            _finish_node(cur, nodes)
            cur = None
        if depth == 0 and cur is None:
            if attr_depth > 0 or stripped.startswith("#"):
                attr_depth, part, stripped = _consume_attrs(stripped, attr_depth)
                attr_start = lineno if attr_start is None else attr_start
                attr_text.append(part)
                if attr_depth > 0 or not stripped:
                    continue
            cur = _start_node(stripped, lineno, attr_start or lineno, " ".join(attr_text))
            attr_start, attr_text, cur_brace = None, [], False
        if cur is None:
            continue
        if cur.kind != "use":
            cur.idents.update(_line_idents(stripped, lines[lineno - 1]))
        if cur.kind == "impl" and not cur_brace:
            cur.header.append(stripped)
        opens, closes = stripped.count("{"), stripped.count("}")
        cur_brace = cur_brace or opens > 0
        depth = max(0, depth + opens - closes)
        if depth == 0 and (cur_brace or stripped.endswith(";")):
            _finish_node(cur, nodes)
            cur = None
    if cur is not None:
        _finish_node(cur, nodes)
    return nodes


def _has_public_sdk_marker(lines: list[str], node: _Node) -> bool:
    """`// PUBLIC-SDK: <reason>` directly above the item / its attributes, or between them."""
    for idx in range(node.start - 1, min(node.lineno - 1, len(lines))):
        if PUBLIC_SDK_RE.search(lines[idx]):
            return True
    idx = node.start - 2
    while idx >= 0 and lines[idx].strip().startswith("//"):
        if PUBLIC_SDK_RE.search(lines[idx]):
            return True
        idx -= 1
    return False


def unwired_pub_items(
    nodes: list[_Node],
    lines: list[str],
    path: Path,
    cname: str,
    global_refs: dict[str, set[Path]],
    crate_refs: dict[tuple[str, str], set[Path]],
) -> list[_Node]:
    """Return top-level plain-`pub` items not reachable from any wired root in this file."""
    by_name: dict[str, list[int]] = {}
    impls_by_target: dict[str, list[int]] = {}
    for i, node in enumerate(nodes):
        if node.kind == "item":
            by_name.setdefault(node.name, []).append(i)
    for i, node in enumerate(nodes):
        if node.kind == "impl" and node.target in by_name:
            impls_by_target.setdefault(node.target, []).append(i)
    live: set[int] = set()
    work: list[int] = []

    def mark(i: int) -> None:
        if i not in live:
            live.add(i)
            work.append(i)
            node = nodes[i]
            if node.kind == "item":
                for j in impls_by_target.get(node.name, ()):
                    mark(j)

    for i, node in enumerate(nodes):
        if node.kind == "anon" or node.root:
            mark(i)
        elif node.kind == "impl" and node.target not in by_name:
            mark(i)
        elif node.kind == "item":
            refs = (
                global_refs.get(node.name, set())
                if node.vis == "pub"
                else crate_refs.get((cname, node.name), set())
            )
            if refs - {path} or _has_public_sdk_marker(lines, node):
                mark(i)
    while work:
        node = nodes[work.pop()]
        for ident in node.idents:
            for j in by_name.get(ident, ()):
                mark(j)
    return [n for i, n in enumerate(nodes) if n.kind == "item" and n.vis == "pub" and i not in live]


def collect_gate_findings(root: Path, errors: list[str]) -> dict[tuple[str, str], str]:
    """Append phantom-module errors; return `{(path, item): message}` for every unwired finding."""
    found: dict[tuple[str, str], str] = {}
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return found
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

    # Only crate `src/` trees are production callers: examples/, tests/, benches/, fuzz/ never are.
    caller_paths = sorted(crates_dir.glob("*/src/**/*.rs"))
    global_refs: dict[str, set[Path]] = {}
    crate_refs: dict[tuple[str, str], set[Path]] = {}
    crate_reexports: dict[tuple[str, str], set[Path]] = {}
    prod_cache: dict[Path, list[tuple[int, str]]] = {}
    raw_cache: dict[Path, list[str]] = {}

    for path in caller_paths:
        if path.is_symlink() or path.name == "tests.rs" or path.resolve() in all_test_files:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        cname = path.relative_to(crates_dir).parts[0]
        prod_lines = strip_rust_code_no_cfg_test(lines)
        prod_cache[path] = prod_lines
        raw_cache[path] = lines
        in_pub_use = False
        for lineno, code in prod_lines:
            stripped = code.strip()
            if in_pub_use or PUB_USE_RE.match(stripped):
                for ident in IDENT_RE.findall(stripped):
                    crate_reexports.setdefault((cname, ident), set()).add(path)
                in_pub_use = ";" not in stripped
                continue
            if MOD_DECL_RE.match(stripped):
                continue
            for ident in _line_idents(stripped, lines[lineno - 1]):
                global_refs.setdefault(ident, set()).add(path)
                crate_refs.setdefault((cname, ident), set()).add(path)

    for crate_dir in sorted(crates_dir.iterdir(), key=lambda p: p.name):
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        cname = crate_dir.name
        prod_m, test_m = crate_mods[cname]
        for path in sorted(src_dir.rglob("*.rs")):
            rp = path.resolve()
            if rp in test_m or path not in prod_cache:
                continue
            is_root_file = path.parent == src_dir and path.name == "lib.rs"
            if rp not in prod_m and not is_root_file:
                continue
            rel = path.relative_to(root).as_posix()
            prod_lines = prod_cache[path]
            if _is_item_candidate(src_dir, path):
                nodes = scan_top_nodes(prod_lines, raw_cache[path])
                for node in unwired_pub_items(
                    nodes, raw_cache[path], path, cname, global_refs, crate_refs
                ):
                    found.setdefault(
                        (rel, node.name),
                        f"{rel}:{node.lineno}: unwired pub item `{node.name}` (0 production "
                        "callers outside this file and unreachable from its wired items; wire it, "
                        "narrow its visibility, or mark it `// PUBLIC-SDK: <reason>`)",
                    )
            if not _is_gate_candidate(src_dir, path):
                continue
            has_ffi, local_types, top_items, trait_impl_targets, impl_methods = (
                _scan_module_exports(prod_lines)
            )
            ext_methods = [(v, n, t) for v, n, t in impl_methods if t not in local_types]
            # Files with top-level items are covered per item above; keep the file-level island
            # check for files that only add `pub fn` methods to types defined elsewhere.
            if has_ffi or top_items or not ext_methods:
                continue
            if any(
                t not in local_types and bool(global_refs.get(t, set()) - {path})
                for t in trait_impl_targets
            ):
                continue
            wired = any(
                (
                    global_refs.get(name, set())
                    if vis == "pub"
                    else crate_refs.get((cname, name), set())
                )
                - {path}
                and global_refs.get(target, set()) - {path}
                for vis, name, target in ext_methods
            )
            if not wired:
                sample = ", ".join(n for _, n, _ in ext_methods[:4])
                found.setdefault(
                    (rel, ISLAND_KEY),
                    f"{rel}:{ext_methods[0][1]}: unwired island (0 non-test callers; "
                    f"{len(ext_methods)} pub method(s); sample: {sample})",
                )

    return found


def check_gate_p_plus(
    root: Path,
    errors: list[str],
    notes: list[str] | None = None,
    strict_baseline: bool = False,
) -> None:
    """Gate P+: phantom modules, zero-caller islands, and per-item unwired `pub` API under `crates/*/src/`.

    Findings listed in `GATE_P_PLUS_BASELINE` are grandfathered; baseline entries that no longer
    match a finding are reported to `notes` (or to `errors` when `strict_baseline`).
    """
    found = collect_gate_findings(root, errors)
    for key in sorted(found):
        if key not in GATE_P_PLUS_BASELINE:
            errors.append(found[key])
    stale = sorted(GATE_P_PLUS_BASELINE - found.keys())
    sink = errors if strict_baseline else notes
    if sink is not None:
        for path_str, name in stale:
            sink.append(
                f"{BASELINE_FILE}: stale Gate P+ baseline entry `{name}` in `{path_str}` "
                "(now wired, marked PUBLIC-SDK, or removed): delete it, or run "
                "`python3 scripts/lint_hygiene_gate.py --prune-baseline`"
            )


def format_baseline(keys: list[tuple[str, str]], width: int = 96) -> str:
    """Render `keys` as the body of `GATE_P_PLUS_BASELINE_BY_FILE` (one sorted entry per file)."""
    by_file: dict[str, set[str]] = {}
    for path_str, name in keys:
        by_file.setdefault(path_str, set()).add(name)
    out: list[str] = []
    for path_str in sorted(by_file):
        names = sorted(by_file[path_str])
        one_line = f'    ("{path_str}", "{" ".join(names)}"),'
        if len(one_line) <= width:
            out.append(one_line)
            continue
        out.append("    (")
        out.append(f'        "{path_str}",')
        chunk: list[str] = []
        for name in names:
            if chunk and len(" ".join([*chunk, name])) + 12 > width:
                out.append(f'        "{" ".join(chunk)} "')
                chunk = []
            chunk.append(name)
        out.append(f'        "{" ".join(chunk)}",')
        out.append("    ),")
    return "\n".join(out)


def prune_baseline_file(baseline_path: Path, found: dict[tuple[str, str], str]) -> int:
    """Rewrite `baseline_path` keeping only entries that still match a finding; return #removed."""
    text = baseline_path.read_text(encoding="utf-8")
    head_marker = "GATE_P_PLUS_BASELINE_BY_FILE: tuple[tuple[str, str], ...] = (\n"
    tail_marker = "\n)\n\nGATE_P_PLUS_BASELINE: "
    head_end = text.index(head_marker) + len(head_marker)
    tail_start = text.index(tail_marker, head_end)
    kept = sorted(GATE_P_PLUS_BASELINE & found.keys())
    body = format_baseline(kept)
    baseline_path.write_text(text[:head_end] + body + text[tail_start:], encoding="utf-8")
    return len(GATE_P_PLUS_BASELINE) - len(kept)


def main(argv: list[str] | None = None) -> int:
    """Maintainer entry point for the shrink-only baseline.

    `--prune-baseline` drops stale entries from `lint_hygiene_gate_baseline.py` (never adds any);
    `--dump-baseline` prints the current findings in baseline format for review. Never use either
    to grandfather new unwired items: wire them or mark them `// PUBLIC-SDK: <reason>` instead.
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--dump-baseline", action="store_true")
    parser.add_argument("--prune-baseline", action="store_true")
    args = parser.parse_args(argv)
    errors: list[str] = []
    found = collect_gate_findings(args.root.resolve(), errors)
    for err in errors:
        print(err, file=sys.stderr)
    if args.prune_baseline:
        removed = prune_baseline_file(Path(__file__).resolve().parent / Path(BASELINE_FILE).name, found)
        print(f"pruned {removed} stale entr{'y' if removed == 1 else 'ies'} from {BASELINE_FILE}")
    elif args.dump_baseline:
        print(format_baseline(sorted(found)))
    else:
        for key in sorted(found):
            print(found[key])
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
