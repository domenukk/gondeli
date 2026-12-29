#!/usr/bin/env python3
"""Static hygiene, licensing firewall, and crate-layer DAG checker for Gondeli."""

from __future__ import annotations

import argparse
import bisect
import re
import sys
import tomllib
from pathlib import Path

sys.dont_write_bytecode = True

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from lint_hygiene_checks import (
    HYGIENE_RE,
    check_print_stderr,
    check_typed_json,
    check_web_assets as _check_web_assets_impl,
    has_nearby_marker,
    strip_rust_code_no_cfg_test,
    strip_rust_line_with_raw,
)
from lint_hygiene_gate import check_gate_p_plus

MAX_LINES = 1200

LINE_COUNT_EXTS = {".rs", ".py", ".js", ".ts", ".md"}
SCAN_TEXT_EXTS = {
    ".rs",
    ".py",
    ".js",
    ".ts",
    ".toml",
    ".md",
    ".yml",
    ".yaml",
    ".c",
    ".h",
    ".json",
    ".sh",
    ".txt",
}
SKIP_DIRS = {
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    "corpus_out",
    "baseline_out",
    ".venv",
    "dist",
    "build",
}
SKIP_FILES = {"LICENSE-MIT", "LICENSE-APACHE", "Cargo.lock"}

# Member manifests that must stay `Apache-2.0`-only because they bundle Apache-2.0
# third-party data that cannot be relicensed under the workspace `MIT OR Apache-2.0`.
APACHE_ONLY_MANIFESTS: dict[str, str] = {
    # Bundled Ghidra 12.2 SLEIGH processor specs (see `crates/gndli-specs/NOTICE`).
    "crates/gndli-specs/Cargo.toml": "Apache-2.0",
}

# Construct restricted signatures dynamically so this file stays free of raw markers.
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "copyleft license text (full GPL header)",
        re.compile("".join(["gnu", r"\s+", "general", r"\s+", "public", r"\s+", "license"]), re.I),
    ),
    (
        "copyleft license text (lesser header)",
        re.compile("".join(["gnu", r"\s+", "lesser", r"\s+", "general", r"\s+", "public", r"\s+", "license"]), re.I),
    ),
    (
        "copyleft license text (affero header)",
        re.compile("".join(["gnu", r"\s+", "affero", r"\s+", "general", r"\s+", "public", r"\s+", "license"]), re.I),
    ),
    (
        "copyleft SPDX identifier",
        re.compile(
            "".join(["spdx-license-identifier", r"\s*:[^\n]*\b(?:a|l)?", "gpl", r"\b"]), re.I
        ),
    ),
    (
        "internal corp domain",
        re.compile("".join(["corp", r"\.", "google", r"\.", "com"]), re.I),
    ),
    (
        "internal host domain",
        re.compile("".join(["c", r"\.", "googlers", r"\.", "com"]), re.I),
    ),
    (
        "internal monorepo path",
        re.compile("".join(["google", "3", "/"]), re.I),
    ),
    (
        "internal source host",
        re.compile("".join(["google", "source", r"\.", "com"]), re.I),
    ),
    (
        "internal workstation home path",
        re.compile("".join(["/usr/", "local/", "google/"]), re.I),
    ),
    (
        "internal email domain",
        re.compile("".join(["@", "google", r"\.", "com"]), re.I),
    ),
    (
        "internal user identifier",
        re.compile("".join([r"\b", "dm", "nk", r"\b"]), re.I),
    ),
]

SAFETY_RE = re.compile(r"(//\s*SAFETY:\s*\S|///\s*#\s*Safety\b)")
DOT_OK_RE = re.compile(r"\.ok\(\s*\)")
ERR_WILDCARD_RE = re.compile(r"\bErr\(\s*(?:_|\.\.)\s*\)\s*=>")
LET_DISCARD_RE = re.compile(r"^\s*let\s+_\s*=")
UNSAFE_BLOCK_OR_FN_RE = re.compile(
    r"\bunsafe\s*(?:\{|(?:extern\s+(?:\"[^\"]+\"\s+)?)?fn\b|impl\b|trait\b)"
)
UNSAFE_ATTR_RE = re.compile(r"#\[\s*unsafe\s*\(")
ALLOW_ATTR_RE = re.compile(r"#\s*!?\s*\[\s*(?:allow|expect)\s*\(")
CFG_ATTR_ALLOW_RE = re.compile(r"\bcfg_attr\s*\([^\]]*\b(?:allow|expect)\s*\(")
TODO_MACRO_RE = re.compile(r"\b(?:todo|unimplemented)!\s*\(")
RUSTFMT_SKIP_STR = "#[" + "rustfmt::skip]"
NOLINT_STR = "NO" + "LINT"
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*([^)#\s\"']+)(?:#[^)]*)?\s*\)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
EVASION_FN_RE = re.compile(r"\bfn\s+(opt_ok|res_to_opt|into_opt)\b")
BLACK_BOX_RE = re.compile(r"\bblack_box\s*\(")
DROP_RESULT_RE = re.compile(
    r"\bdrop\s*\(\s*(?:res|result|[a-z0-9_]*_(?:res|result)|res_[a-z0-9_]+|result_[a-z0-9_]+)\s*\)"
)
IS_ERR_EMPTY_RE = re.compile(r"\.is_err\s*\(\s*\)\s*\{\s*\}")
RESULT_INTO_ITER_NEXT_RE = re.compile(
    r"(?:\bResult\s*::\s*into_iter\s*\([^)]*\)"
    r"|(?:\b(?:res|result|[a-z0-9_]*_(?:res|result)|res_[a-z0-9_]+|result_[a-z0-9_]+)"
    r"|\b(?:try|read|write|open|parse|decode|encode|send|recv|lock|map_err|and_then|flush"
    r"|sync_data|sync_all)[a-z0-9_]*\s*\([^;{}]*\))\s*\.\s*into_iter\s*\(\s*\))\s*\.\s*next\s*\(\s*\)"
)
CLAP_ALIAS_RE = re.compile(r"\b(?:visible_)?(?:short_)?alias\s*=")
RESULT_OK_UFCS_RE = re.compile(r"\bResult\s*(?:::\s*<[^;{}]*>\s*)?::\s*ok\s*\(")
IF_LET_ERR_EMPTY_RE = re.compile(r"\bif\s+let\s+Err\s*\(\s*(?:_|\.\.)\s*\)\s*=\s*[^;{]+\{\s*\}")
SERDE_ATTR_RE = re.compile(r"#\s*\[[^\]]*\bserde\s*\(")

# Strict 6-layer DAG specification for known workspace crates.
CRATE_LAYERS: dict[str, int] = {
    "gndli-core": 0,
    "gndli-loader": 0,
    "gndli-sleigh": 1,
    "gndli-lift": 1,
    "gndli-ir": 2,
    "gndli-decomp": 2,
    "gndli-emu": 3,
    "gndli-jit": 3,
    "gndli-system": 3,
    "gndli-query": 4,
    "gndli-lua": 4,
    "gndli-agent": 5,
    "gndli-cli": 5,
    "gndli-web": 5,
    "gndli-ffi": 5,
    "gndli-sandbox-launch": 5,
}

ALLOWED_INTERNAL_DEPS: dict[str, set[str]] = {
    "gndli-core": set(),
    "gndli-loader": {"gndli-core"},
    "gndli-sleigh": {"gndli-core"},
    "gndli-lift": {"gndli-core", "gndli-loader", "gndli-sleigh"},
    "gndli-ir": {"gndli-core", "gndli-sleigh", "gndli-lift"},
    "gndli-decomp": {"gndli-core", "gndli-sleigh", "gndli-lift", "gndli-ir"},
    "gndli-emu": {"gndli-core", "gndli-sleigh", "gndli-lift"},
    "gndli-jit": {"gndli-core", "gndli-sleigh", "gndli-lift", "gndli-emu"},
    "gndli-system": {"gndli-core", "gndli-sleigh", "gndli-emu", "gndli-jit"},
    "gndli-query": {
        "gndli-core",
        "gndli-sleigh",
        "gndli-lift",
        "gndli-ir",
        "gndli-decomp",
        "gndli-emu",
    },
    "gndli-lua": {
        "gndli-core",
        "gndli-sleigh",
        "gndli-emu",
        "gndli-jit",
        "gndli-system",
    },
    "gndli-agent": {
        "gndli-core",
        "gndli-loader",
        "gndli-sleigh",
        "gndli-lift",
        "gndli-ir",
        "gndli-decomp",
        "gndli-emu",
        "gndli-jit",
        "gndli-system",
        "gndli-query",
        "gndli-lua",
    },
    "gndli-cli": {"gndli-core", "gndli-loader", "gndli-agent", "gndli-sandbox-launch"},
    "gndli-web": {
        "gndli-core",
        "gndli-loader",
        "gndli-sleigh",
        "gndli-lift",
        "gndli-ir",
        "gndli-decomp",
        "gndli-emu",
        "gndli-jit",
        "gndli-system",
        "gndli-query",
    },
    "gndli-ffi": {"gndli-core", "gndli-agent"},
    "gndli-sandbox-launch": set(),
}


def strip_rust_comments_and_strings(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Return code-only portion of a Rust line and updated block-comment state."""
    code, depth, _ = strip_rust_line_with_raw(line, int(in_block_comment), None)
    return code, depth > 0


def iter_repo_files(root: Path) -> list[Path]:
    result: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name in SKIP_DIRS:
                    continue
                stack.append(entry)
            elif entry.is_file():
                if entry.name in SKIP_FILES or entry.name.upper().startswith("LICENSE"):
                    continue
                result.append(entry)
    return sorted(result)


def is_evasion_checked_rust(rel: Path) -> bool:
    """Return True for production Rust sources in `crates/*/src/`, `fuzz/**/src/`, or `platforms/crates/*/src/`."""
    parts = rel.parts
    if len(parts) >= 3 and parts[0] == "crates" and parts[2] == "src":
        return True
    if len(parts) >= 3 and parts[0] == "fuzz" and "src" in parts[1:-1]:
        return True
    if len(parts) >= 4 and parts[0] == "platforms" and parts[1] == "crates" and parts[3] == "src":
        return True
    return False


def has_serde_attr_context(code_chunks: list[str], idx: int, match_start: int) -> bool:
    """Return True if `code_chunks[idx][match_start:]` sits inside an open `#[serde(...)]`."""
    prefix = code_chunks[idx][:match_start]
    window = "\n".join([*code_chunks[max(0, idx - 16) : idx], prefix])
    opens = list(re.finditer(r"#\s*!?\s*\[", window))
    if not opens:
        return False
    tail = window[opens[-1].start() :]
    if "]" in tail:
        return False
    return bool(SERDE_ATTR_RE.match(tail))


def check_rust_file(rel: Path, lines: list[str], errors: list[str]) -> None:
    block_depth = 0
    raw_hashes: int | None = None
    in_doc_fence = False
    check_evasion = is_evasion_checked_rust(rel)
    code_chunks: list[str] = []
    line_starts: list[int] = []
    cursor = 0
    for idx, raw in enumerate(lines):
        lineno = idx + 1
        if NOLINT_STR in raw:
            errors.append(f"{rel}:{lineno}: inline lint-suppression marker disallowed")

        stripped = raw.strip()
        if stripped.startswith("///") and not stripped.startswith("////"):
            doc_body = stripped[3:].strip()
            if doc_body.startswith("```"):
                in_doc_fence = not in_doc_fence
            elif not in_doc_fence:
                if idx + 1 >= len(lines):
                    errors.append(f"{rel}:{lineno}: orphaned `///` doc comment at EOF")
                else:
                    nxt = lines[idx + 1].strip()
                    if nxt == "" or nxt.startswith("}"):
                        errors.append(f"{rel}:{lineno}: orphaned `///` doc comment before `{nxt}`")
        elif stripped.startswith("```"):
            in_doc_fence = not in_doc_fence

        code, block_depth, raw_hashes = strip_rust_line_with_raw(raw, block_depth, raw_hashes)
        if check_evasion:
            line_starts.append(cursor)
            code_chunks.append(code)
            cursor += len(code) + 1
        if not code.strip():
            continue

        if DOT_OK_RE.search(code) and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
            errors.append(
                f"{rel}:{lineno}: silent `.ok()` disallowed (handle error or add `// HYGIENE: <reason>`)"
            )

        if ERR_WILDCARD_RE.search(code) and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
            errors.append(
                f"{rel}:{lineno}: unlogged `Err(_) =>` disallowed (bind/log error or add `// HYGIENE: <reason>`)"
            )

        if LET_DISCARD_RE.search(code) and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
            errors.append(
                f"{rel}:{lineno}: `let _ =` discard disallowed (handle Result/value or add `// HYGIENE: <reason>`)"
            )

        if (UNSAFE_BLOCK_OR_FN_RE.search(code) or UNSAFE_ATTR_RE.search(code)) and not has_nearby_marker(
            lines, idx, SAFETY_RE, lookback=8
        ):
            errors.append(
                f"{rel}:{lineno}: `unsafe` construct missing nearby `// SAFETY:` or `/// # Safety` comment"
            )

        if TODO_MACRO_RE.search(code) and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
            errors.append(f"{rel}:{lineno}: `todo!()`/`unimplemented!()` disallowed without `// HYGIENE:`")

        if RUSTFMT_SKIP_STR in code and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
            errors.append(f"{rel}:{lineno}: rustfmt skip attribute disallowed without `// HYGIENE:`")

        if (ALLOW_ATTR_RE.search(code) or CFG_ATTR_ALLOW_RE.search(code)) and not has_nearby_marker(
            lines, idx, HYGIENE_RE, lookback=1
        ):
            errors.append(
                f"{rel}:{lineno}: `#[allow]`/`#[expect]` disallowed without `// HYGIENE: <reason>`"
            )

        if check_evasion:
            fn_match = EVASION_FN_RE.search(code)
            if fn_match and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
                errors.append(
                    f"{rel}:{lineno}: evasion helper `fn {fn_match.group(1)}` disallowed "
                    "(add `// HYGIENE: <reason>` if genuinely required)"
                )

            if BLACK_BOX_RE.search(code) and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
                errors.append(
                    f"{rel}:{lineno}: `black_box(` disallowed in production code "
                    "(add `// HYGIENE: <reason>` if genuinely required)"
                )

            if DROP_RESULT_RE.search(code) and not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
                errors.append(
                    f"{rel}:{lineno}: `drop(...)` on Result-like variable disallowed "
                    "(handle error or add `// HYGIENE: <reason>`)"
                )

            if RESULT_OK_UFCS_RE.search(code) and not has_nearby_marker(
                lines, idx, HYGIENE_RE, lookback=1
            ):
                errors.append(
                    f"{rel}:{lineno}: `Result::ok(...)` disallowed "
                    "(handle error or add `// HYGIENE: <reason>`)"
                )

            if not has_nearby_marker(lines, idx, HYGIENE_RE, lookback=1):
                for alias_match in CLAP_ALIAS_RE.finditer(code):
                    if not has_serde_attr_context(code_chunks, idx, alias_match.start()):
                        errors.append(
                            f"{rel}:{lineno}: `alias =` disallowed outside `#[serde(...)]` "
                            "(add `// HYGIENE: <reason>` if genuinely required)"
                        )
                        break

    if check_evasion and code_chunks:
        joined = "\n".join(code_chunks)
        for pattern, message in (
            (
                IS_ERR_EMPTY_RE,
                "empty `is_err() {}` branch disallowed (handle error or add `// HYGIENE: <reason>`)",
            ),
            (
                IF_LET_ERR_EMPTY_RE,
                "empty `if let Err(_) = ... {}` branch disallowed "
                "(handle error or add `// HYGIENE: <reason>`)",
            ),
            (
                RESULT_INTO_ITER_NEXT_RE,
                "`.into_iter().next()` on Result-like expression disallowed "
                "(handle error or add `// HYGIENE: <reason>`)",
            ),
        ):
            for match in pattern.finditer(joined):
                start_idx = bisect.bisect_right(line_starts, match.start()) - 1
                end_idx = bisect.bisect_right(line_starts, max(match.start(), match.end() - 1)) - 1
                if has_nearby_marker(lines, start_idx, HYGIENE_RE, lookback=1) or has_nearby_marker(
                    lines, end_idx, HYGIENE_RE, lookback=1
                ):
                    continue
                errors.append(f"{rel}:{start_idx + 1}: {message}")


def check_markdown_links(root: Path, path: Path, rel: Path, lines: list[str], errors: list[str]) -> None:
    in_fence = False
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        scrubbed = INLINE_CODE_RE.sub("", line)
        for match in MD_LINK_RE.finditer(scrubbed):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel}:{lineno}: broken relative markdown link `{target}`")
            elif root not in resolved.parents and resolved != root:
                errors.append(f"{rel}:{lineno}: relative markdown link escapes repo root `{target}`")


def check_workspace_layers(root: Path, errors: list[str]) -> None:
    root_toml = root / "Cargo.toml"
    if root_toml.is_file():
        try:
            data = tomllib.loads(root_toml.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"Cargo.toml: failed to parse TOML: {exc}")
            data = {}
        ws_lints = data.get("workspace", {}).get("lints", {})
        rust_lints = ws_lints.get("rust", {})
        clippy_lints = ws_lints.get("clippy", {})
        unsafe_op = rust_lints.get("unsafe_op_in_unsafe_fn")
        clippy_all = clippy_lints.get("all")
        clippy_all_level = clippy_all.get("level") if isinstance(clippy_all, dict) else clippy_all
        if unsafe_op != "deny":
            errors.append("Cargo.toml: [workspace.lints.rust] must set `unsafe_op_in_unsafe_fn = \"deny\"`")
        if clippy_all_level != "deny":
            errors.append("Cargo.toml: [workspace.lints.clippy] must set `all = \"deny\"`")

    # Only scan root workspace members under `crates/*/Cargo.toml`; excluded sub-workspaces
    # such as `fuzz/` are still checked above for FORBIDDEN_PATTERNS, LOC caps, `// SAFETY:`,
    # and evasion patterns, without treating their internal deps as root workspace members.
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return

    graph: dict[str, set[str]] = {}
    for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
        rel = manifest.relative_to(root)
        try:
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"{rel}: failed to parse TOML: {exc}")
            continue

        pkg = data.get("package", {})
        name = pkg.get("name", manifest.parent.name)
        lic = pkg.get("license")
        lic_ok = (
            (isinstance(lic, dict) and lic.get("workspace") is True)
            or lic == "MIT OR Apache-2.0"
            or APACHE_ONLY_MANIFESTS.get(rel.as_posix()) == lic
        )
        if not lic_ok:
            errors.append(f"{rel}: package must set `license.workspace = true` or `MIT OR Apache-2.0`")

        lints = data.get("lints")
        lints_ok = isinstance(lints, dict) and lints.get("workspace") is True
        if not lints_ok:
            errors.append(f"{rel}: member must set `[lints] workspace = true`")

        deps: set[str] = set()

        def collect_deps(sec: object) -> None:
            if not isinstance(sec, dict):
                return
            for dep_key, spec in sec.items():
                deps.add(dep_key)
                if isinstance(spec, dict) and isinstance(spec.get("package"), str):
                    deps.add(spec["package"])

        for section in ("dependencies", "build-dependencies"):
            collect_deps(data.get(section))
        target_sec = data.get("target", {})
        if isinstance(target_sec, dict):
            for tcfg in target_sec.values():
                if isinstance(tcfg, dict):
                    for section in ("dependencies", "build-dependencies"):
                        collect_deps(tcfg.get(section))

        graph[name] = deps

    local_crates = set(graph.keys()) | set(CRATE_LAYERS.keys())
    for crate, deps in sorted(graph.items()):
        for dep in sorted(deps):
            if dep == crate:
                errors.append(f"crates/{crate}/Cargo.toml: crate depends on itself")
            if crate in ALLOWED_INTERNAL_DEPS and dep in CRATE_LAYERS:
                if dep not in ALLOWED_INTERNAL_DEPS[crate]:
                    src_layer = CRATE_LAYERS[crate]
                    dst_layer = CRATE_LAYERS[dep]
                    errors.append(
                        f"crates/{crate}/Cargo.toml: forbidden dependency `{crate}` (L{src_layer}) -> `{dep}` (L{dst_layer})"
                    )
            elif crate in CRATE_LAYERS and dep in CRATE_LAYERS:
                if CRATE_LAYERS[dep] > CRATE_LAYERS[crate]:
                    errors.append(
                        f"crates/{crate}/Cargo.toml: upward layer dependency `{crate}` -> `{dep}`"
                    )

    # General DFS cycle detection covering arbitrary crate names too.
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    path: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        path.append(node)
        for dep in sorted(graph.get(node, set())):
            if dep not in local_crates or dep not in graph:
                continue
            st = state.get(dep, 0)
            if st == 1:
                cycle = " -> ".join(path[path.index(dep) :] + [dep])
                errors.append(f"workspace dependency cycle detected: {cycle}")
            elif st == 0:
                dfs(dep)
        path.pop()
        state[node] = 2

    for node in sorted(graph.keys()):
        if state.get(node, 0) == 0:
            dfs(node)


def check_third_party_licenses(root: Path, errors: list[str]) -> None:
    tp_dir = root / "third_party"
    if not tp_dir.is_dir():
        return
    for entry in sorted(tp_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_dir():
            continue
        has_license = any(
            child.is_file() and child.name.upper().startswith("LICENSE")
            for child in entry.iterdir()
        )
        if not has_license:
            errors.append(
                f"third_party/{entry.name}: vendored package must contain a verbatim LICENSE* file"
            )


def run_checks(
    root: Path,
    verbose: bool = False,
    gate_p_plus: bool = False,
    check_stderr: bool = False,
    check_web_ts: bool = False,
    typed_json: bool = False,
    strict_gate_baseline: bool = False,
) -> list[str]:
    errors: list[str] = []
    files = iter_repo_files(root)
    if verbose:
        print(f"[lint_hygiene] scanning {len(files)} files under {root}")

    for path in files:
        rel = path.relative_to(root)
        in_third_party = bool(rel.parts) and rel.parts[0] == "third_party"
        suffix = path.suffix.lower()
        if suffix not in LINE_COUNT_EXTS and suffix not in SCAN_TEXT_EXTS:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Ignore unexpected binary blobs in line scan; report if inside source/docs.
            if rel.parts and rel.parts[0] in {"crates", "docs", "scripts"}:
                errors.append(f"{rel}: non-UTF-8 file inside `{rel.parts[0]}/`")
            continue
        except OSError as exc:
            errors.append(f"{rel}: unreadable file: {exc}")
            continue

        lines = text.splitlines()
        for idx, line in enumerate(lines, start=1):
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line):
                    errors.append(f"{rel}:{idx}: forbidden {label}")

        # Keep copyleft/corp-leak scans active above, while skipping style/LOC/unsafe
        # rules for vendored third-party upstream crates.
        if in_third_party:
            continue

        if suffix in LINE_COUNT_EXTS and len(lines) >= MAX_LINES:
            errors.append(f"{rel}: {len(lines)} lines (limit is strictly < {MAX_LINES})")

        if suffix == ".rs":
            check_rust_file(rel, lines, errors)
        elif suffix == ".md":
            check_markdown_links(root, path, rel, lines, errors)

    check_web_assets(root, errors, check_web_ts=check_web_ts)
    if check_stderr:
        check_print_stderr(root, errors)
    if typed_json:
        check_typed_json(root, errors)
    if gate_p_plus:
        notes: list[str] = []
        check_gate_p_plus(root, errors, notes, strict_baseline=strict_gate_baseline)
        for note in notes:
            print(f"[lint_hygiene] note: {note}")
    check_third_party_licenses(root, errors)
    check_workspace_layers(root, errors)
    return errors


def check_web_assets(root: Path, errors: list[str], check_web_ts: bool = False) -> None:
    """Enforce LOC, corp-leak, zero-CDN/XSS, and JS-freshness checks on `crates/gndli-web/web/`."""
    _check_web_assets_impl(
        root,
        errors,
        max_lines=MAX_LINES,
        line_count_exts=LINE_COUNT_EXTS,
        scan_text_exts=SCAN_TEXT_EXTS,
        forbidden_patterns=FORBIDDEN_PATTERNS,
        check_web_ts=check_web_ts,
    )


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Gondeli static hygiene and DAG checks.")
    parser.add_argument("--root", type=Path, default=default_root, help="Repository root to scan.")
    parser.add_argument("--verbose", action="store_true", help="Print scan progress.")
    parser.add_argument(
        "--gate-p-plus",
        action="store_true",
        help=(
            "Check for phantom modules, zero-caller unwired islands, and unwired top-level `pub` "
            "items in crates/*/src/ (honors `// PUBLIC-SDK: <reason>` and the shrink-only "
            "baseline in scripts/lint_hygiene_gate_baseline.py)."
        ),
    )
    parser.add_argument(
        "--strict-gate-baseline",
        action="store_true",
        help="With --gate-p-plus, report stale Gate P+ baseline entries as violations, not notes.",
    )
    parser.add_argument(
        "--check-print-stderr",
        action="store_true",
        help="Fail on eprintln!/eprint!/dbg! and write_fmt to stderr() in crates/, fuzz/, platforms/ outside #[cfg(test)].",
    )
    parser.add_argument(
        "--check-web-ts",
        action="store_true",
        help="Run tsc --noEmit and verify crates/gndli-web/web/*.js match src/*.ts.",
    )
    parser.add_argument(
        "--check-typed-json",
        action="store_true",
        help="Fail on serde_json::json!, serde_json::Value, and serde_json::Map in production Rust code.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"[lint_hygiene] error: root does not exist: {root}", file=sys.stderr)
        return 2

    errors = run_checks(
        root,
        verbose=args.verbose,
        gate_p_plus=args.gate_p_plus,
        check_stderr=args.check_print_stderr,
        check_web_ts=args.check_web_ts,
        typed_json=args.check_typed_json,
        strict_gate_baseline=args.strict_gate_baseline,
    )
    if errors:
        print(f"[lint_hygiene] FAILED with {len(errors)} violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[lint_hygiene] OK ({root})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
