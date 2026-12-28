#!/usr/bin/env python3
"""4-ISA differential instruction-decode oracle comparing `gndli-sleigh` against `objdump`.

Reads raw instruction bytes directly from compiled ELF sections in `eval/corpus_out/`
(and any optional `--extra` ELF/object files), parses contiguous instruction runs from
`objdump` (respecting ARM `$a`/`$t`/`$d` mapping symbols and skipping literal pools and
explicitly unallocated padding such as RISC-V `0000` `c.unimp`), feeds each run
sequentially through `gndli-sleigh`'s `disasm` example (`--batch-stdin --follow-ctx`),
and reports instruction-length parity, decode errors, and unnormalized mnemonic deltas.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2,8}\s+)+)\t(.*)$")
SYM_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
SEC_RE = re.compile(r"^Disassembly of section ([^:]+):\s*$")

SKIP_MNEMS = {
    ".word",
    ".short",
    ".byte",
    ".2byte",
    ".4byte",
    ".8byte",
    ".insn",
    "(bad)",
    "<undefined>",
}

X86_PREFIXES = {
    "rep",
    "repe",
    "repz",
    "repne",
    "repnz",
    "lock",
    "bnd",
    "notrack",
    "data16",
    "addr32",
    "rex",
    "rex.w",
    "rex.b",
    "rex.r",
    "rex.x",
    "rex.rb",
    "rex.xb",
    "rex.rx",
    "rex.rxb",
    "rex.wr",
    "rex.wb",
    "rex.wx",
    "rex.wrb",
    "rex.wxb",
    "rex.wrx",
    "rex.wrxb",
    "cs",
    "ds",
    "es",
    "fs",
    "gs",
    "ss",
    "xacquire",
    "xrelease",
}

X86_ALIAS_PAIRS = {
    ("je", "jz"),
    ("jne", "jnz"),
    ("jb", "jc"),
    ("jae", "jnc"),
    ("cmove", "cmovz"),
    ("cmovne", "cmovnz"),
    ("cmovb", "cmovc"),
    ("cmovae", "cmovnc"),
    ("sete", "setz"),
    ("setne", "setnz"),
    ("setb", "setc"),
    ("setae", "setnc"),
    ("movabs", "mov"),
    ("shl", "sal"),
    ("retn", "ret"),
    ("xchg", "nop"),
    ("movs", "movsb"),
    ("movs", "movsw"),
    ("movs", "movsd"),
    ("movs", "movsq"),
    ("stos", "stosb"),
    ("stos", "stosw"),
    ("stos", "stosd"),
    ("stos", "stosq"),
    ("cmps", "cmpsb"),
    ("cmps", "cmpsw"),
    ("cmps", "cmpsd"),
    ("cmps", "cmpsq"),
    ("scas", "scasb"),
    ("scas", "scasw"),
    ("scas", "scasd"),
    ("scas", "scasq"),
    ("lods", "lodsb"),
    ("lods", "lodsw"),
    ("lods", "lodsd"),
    ("lods", "lodsq"),
}

ARM_CONDS = {
    "eq",
    "ne",
    "cs",
    "hs",
    "cc",
    "lo",
    "mi",
    "pl",
    "vs",
    "vc",
    "hi",
    "ls",
    "ge",
    "lt",
    "gt",
    "le",
}

ARM_ALIAS_PAIRS = {
    ("stmdb", "push"),
    ("ldmia", "pop"),
    ("ldmfd", "pop"),
    ("push", "str"),
    ("pop", "ldr"),
    ("ldmia", "ldm"),
    ("stmia", "stm"),
    ("add", "adr"),
    ("sub", "adr"),
    ("mov", "orr"),
    ("mov", "cpy"),
    ("mov", "ror"),
    ("mov", "lsl"),
    ("mov", "lsr"),
    ("mov", "asr"),
    ("negs", "rsbs"),
    ("vldr", "vldr.64"),
    ("vstr", "vstr.64"),
    ("vldr", "vldr.32"),
    ("vstr", "vstr.32"),
}

AARCH64_ALIAS_PAIRS = {
    ("lsl", "ubfm"),
    ("lsr", "ubfm"),
    ("asr", "sbfm"),
    ("bfi", "bfm"),
    ("mov", "orr"),
    ("mov", "add"),
    ("mov", "movz"),
    ("mov", "movn"),
}

RISCV_ALIAS_PAIRS = {
    ("jr", "ret"),
    ("jalr", "ret"),
    ("jalr", "jr"),
    ("addiw", "sext.w"),
    ("addi", "li"),
    ("addi", "nop"),
    ("addi", "mv"),
    ("subw", "negw"),
    ("sub", "neg"),
    ("xori", "not"),
    ("csrrs", "csrr"),
    ("csrrs", "frcsr"),
    ("csrrw", "fsflags"),
    ("csrrwi", "fsrmi"),
    ("csrrs", "frflags"),
    ("csrrs", "frrm"),
}


@dataclass(frozen=True)
class ArchConfig:
    """Toolchain and SLEIGH language descriptor for one target architecture."""

    name: str
    lang_id: str
    compiler_dir: str
    objdump_candidates: tuple[str, ...]
    objdump_flags: tuple[str, ...]
    sections: tuple[str, ...]


ARCH_CONFIGS: dict[str, ArchConfig] = {
    "x86_64": ArchConfig(
        name="x86_64",
        lang_id="x86:LE:64:default",
        compiler_dir="gcc",
        objdump_candidates=("x86_64-linux-gnu-objdump", "objdump"),
        objdump_flags=("-M", "intel"),
        sections=(".text", ".plt"),
    ),
    "aarch64": ArchConfig(
        name="aarch64",
        lang_id="AARCH64:LE:64:v8A",
        compiler_dir="aarch64-linux-gnu-gcc",
        objdump_candidates=("aarch64-linux-gnu-objdump",),
        objdump_flags=(),
        sections=(".text", ".plt"),
    ),
    "arm": ArchConfig(
        name="arm",
        lang_id="ARM:LE:32:v8",
        compiler_dir="arm-linux-gnueabihf-gcc",
        objdump_candidates=("arm-linux-gnueabihf-objdump", "arm-none-eabi-objdump"),
        objdump_flags=(),
        sections=(".text", ".init", ".fini", ".plt"),
    ),
    "riscv64": ArchConfig(
        name="riscv64",
        lang_id="RISCV:LE:64:default",
        compiler_dir="riscv64-linux-gnu-gcc",
        objdump_candidates=("riscv64-linux-gnu-objdump",),
        objdump_flags=("-M", "no-aliases"),
        sections=(".text", ".plt"),
    ),
}


@dataclass
class RefInsn:
    """Single reference instruction parsed from `objdump` and cross-checked with raw ELF bytes."""

    addr: int
    length: int
    raw_hex: str
    window_hex: str
    mnem: str
    operands: str


@dataclass
class RefRun:
    """Contiguous same-mode instruction sequence."""

    file_name: str
    symbol: str
    mode: str
    insns: list[RefInsn]


def find_tool(candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    return None


def read_elf_sections(path: Path) -> tuple[dict[str, tuple[int, int, int, int]], bytes]:
    """Return `({name: (shndx, sh_addr, sh_offset, sh_size)}, raw_bytes)` for an ELF file."""
    data = path.read_bytes()
    if len(data) < 52 or data[:4] != b"\x7fELF":
        raise ValueError(f"not an ELF file: {path}")
    ei_class = data[4]
    endian = "<" if data[5] == 1 else ">"
    by_name: dict[str, tuple[int, int, int, int]] = {}
    if ei_class == 2:
        e_shoff = struct.unpack_from(f"{endian}Q", data, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", data, 58)
        if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
            return by_name, data
        str_hdr = e_shoff + e_shstrndx * e_shentsize
        s_off, s_sz = struct.unpack_from(f"{endian}QQ", data, str_hdr + 24)
        shstr = data[s_off : s_off + s_sz]
        for idx in range(e_shnum):
            hdr = e_shoff + idx * e_shentsize
            sh_name, _ty, _fl, sh_addr, sh_offset, sh_size = struct.unpack_from(
                f"{endian}IIQQQQ", data, hdr
            )
            end = shstr.find(b"\x00", sh_name)
            if end == -1:
                end = len(shstr)
            name = shstr[sh_name:end].decode("ascii", errors="replace")
            by_name[name] = (idx, sh_addr, sh_offset, sh_size)
    else:
        e_shoff = struct.unpack_from(f"{endian}I", data, 32)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", data, 46)
        if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
            return by_name, data
        str_hdr = e_shoff + e_shstrndx * e_shentsize
        s_off, s_sz = struct.unpack_from(f"{endian}II", data, str_hdr + 16)
        shstr = data[s_off : s_off + s_sz]
        for idx in range(e_shnum):
            hdr = e_shoff + idx * e_shentsize
            sh_name, _ty, _fl, sh_addr, sh_offset, sh_size = struct.unpack_from(
                f"{endian}IIIIII", data, hdr
            )
            end = shstr.find(b"\x00", sh_name)
            if end == -1:
                end = len(shstr)
            name = shstr[sh_name:end].decode("ascii", errors="replace")
            by_name[name] = (idx, sh_addr, sh_offset, sh_size)
    return by_name, data


def read_arm_mapping_symbols(path: Path) -> dict[int, tuple[list[int], list[str]]]:
    """Return `{shndx: (sorted_addrs, kinds)}` for ARM ELF `$a`/`$t`/`$d` mapping symbols."""
    readelf = shutil.which("readelf") or shutil.which("arm-linux-gnueabihf-readelf")
    if not readelf:
        return {}
    proc = subprocess.run([readelf, "-sW", str(path)], capture_output=True, text=True, check=True)
    raw_map: dict[int, list[tuple[int, str]]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 8 or not parts[0].endswith(":") or not parts[0][:-1].isdigit():
            continue
        name = parts[7]
        if not (len(name) >= 2 and name[0] == "$" and name[1] in "atd" and (len(name) == 2 or name[2] == ".")):
            continue
        if not parts[6].isdigit():
            continue
        raw_map.setdefault(int(parts[6]), []).append((int(parts[1], 16), name[1]))
    out: dict[int, tuple[list[int], list[str]]] = {}
    for shndx, items in raw_map.items():
        items.sort(key=lambda pair: pair[0])
        out[shndx] = ([a for a, _ in items], [k for _, k in items])
    return out


def lookup_arm_mode(mapping: dict[int, tuple[list[int], list[str]]], shndx: int, addr: int) -> str | None:
    entry = mapping.get(shndx)
    if entry is None:
        return None
    addrs, kinds = entry
    pos = bisect.bisect_right(addrs, addr) - 1
    return kinds[pos] if pos >= 0 else None


def split_asm(asm: str, arch: str) -> tuple[str, str]:
    """Split `objdump` assembly text into `(mnemonic, operands)` without clipping ARM `#imm`."""
    text = asm.strip()
    markers = ("#", ";") if arch in ("x86_64", "riscv64") else ("//", "@", ";")
    for marker in markers:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx].rstrip()
    parts = text.split(None, 1)
    if not parts:
        return "", ""
    mnem = parts[0].lower()
    ops = parts[1].strip() if len(parts) > 1 else ""
    if arch == "x86_64":
        tokens = [mnem]
        while tokens[-1] in X86_PREFIXES and ops:
            sub = ops.split(None, 1)
            tokens.append(sub[0].lower())
            ops = sub[1].strip() if len(sub) > 1 else ""
        mnem = " ".join(tokens)
    return mnem, ops


def verify_printed_bytes(arch: str, tokens: list[str], insn_bytes: bytes) -> bool:
    if arch == "x86_64":
        return bytes.fromhex("".join(tokens)) == insn_bytes
    if arch == "aarch64":
        return len(tokens) == 1 and len(insn_bytes) == 4 and struct.pack("<I", int(tokens[0], 16)) == insn_bytes
    if arch == "arm":
        if len(tokens) == 1 and len(insn_bytes) == 4:
            return struct.pack("<I", int(tokens[0], 16)) == insn_bytes
        if len(tokens) == 1 and len(insn_bytes) == 2:
            return struct.pack("<H", int(tokens[0], 16)) == insn_bytes
        if len(tokens) == 2 and len(insn_bytes) == 4:
            return struct.pack("<HH", int(tokens[0], 16), int(tokens[1], 16)) == insn_bytes
        return False
    if arch == "riscv64":
        if len(tokens) == 1 and len(insn_bytes) == 2:
            return struct.pack("<H", int(tokens[0], 16)) == insn_bytes
        if len(tokens) == 1 and len(insn_bytes) == 4:
            return struct.pack("<I", int(tokens[0], 16)) == insn_bytes
        return False
    return False


def disassemble_elf(path: Path, cfg: ArchConfig, objdump: str, all_sections: bool = False) -> list[RefRun]:
    by_name, raw = read_elf_sections(path)
    arm_map = read_arm_mapping_symbols(path) if cfg.name == "arm" else {}

    cmd = [objdump, "-d", "-z", "--insn-width=16", *cfg.objdump_flags]
    if not all_sections:
        selected = [sec for sec in cfg.sections if sec in by_name]
        if not selected:
            return []
        for sec in selected:
            cmd.extend(["-j", sec])
    cmd.append(str(path))
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True)

    runs: list[RefRun] = []
    cur_sec_info: tuple[int, int, int, int] | None = None
    cur_sym = ""
    cur_run: RefRun | None = None

    def flush() -> None:
        nonlocal cur_run
        if cur_run is not None and cur_run.insns:
            runs.append(cur_run)
        cur_run = None

    for line in proc.stdout.splitlines():
        m_sec = SEC_RE.match(line)
        if m_sec:
            flush()
            cur_sec_info = by_name.get(m_sec.group(1))
            continue
        m_sym = SYM_RE.match(line)
        if m_sym:
            flush()
            cur_sym = m_sym.group(1)
            continue
        if cur_sec_info is None:
            continue
        m_ins = INSN_RE.match(line)
        if not m_ins:
            continue

        addr = int(m_ins.group(1), 16)
        tokens = m_ins.group(2).split()
        mnem, ops = split_asm(m_ins.group(3), cfg.name)
        if not mnem or mnem in SKIP_MNEMS or mnem.startswith(("udf", "unpredictable")) or "<" in mnem:
            flush()
            continue

        insn_len = sum(len(tok) // 2 for tok in tokens)
        if insn_len == 0 or insn_len > 15:
            flush()
            continue
        shndx, sh_addr, sh_offset, sh_size = cur_sec_info
        rel = addr - sh_addr
        if rel < 0 or rel + insn_len > sh_size:
            flush()
            continue
        insn_bytes = raw[sh_offset + rel : sh_offset + rel + insn_len]
        # Skip RISC-V explicitly illegal/padding `0000` (`c.unimp`) halfwords.
        if cfg.name == "riscv64" and insn_bytes == b"\x00\x00":
            flush()
            continue

        if cfg.name == "arm":
            mk = lookup_arm_mode(arm_map, shndx, addr)
            if mk == "d":
                flush()
                continue
            if mk == "t":
                mode = "thumb"
            elif mk == "a":
                mode = "arm"
            else:
                mode = "thumb" if (insn_len == 2 or len(tokens) == 2) else "arm"
        else:
            mode = cfg.name

        if not verify_printed_bytes(cfg.name, tokens, insn_bytes):
            flush()
            continue

        window = raw[sh_offset + rel : sh_offset + min(sh_size, rel + 16)]
        if cur_run is None or cur_run.mode != mode or cur_run.insns[-1].addr + cur_run.insns[-1].length != addr:
            flush()
            cur_run = RefRun(file_name=path.name, symbol=cur_sym, mode=mode, insns=[])
        cur_run.insns.append(
            RefInsn(
                addr=addr,
                length=insn_len,
                raw_hex=insn_bytes.hex(),
                window_hex=window.hex(),
                mnem=mnem,
                operands=ops,
            )
        )

    flush()
    return runs


def normalize_mnem_match(arch: str, obj_mnem: str, sleigh_mnem: str) -> bool:
    o = obj_mnem.lower()
    s = sleigh_mnem.lower()
    if o == s:
        return True
    if arch == "x86_64":
        o_last = o.split()[-1]
        s_base = s.split(".")[0]
        if o_last == s_base:
            return True
        if o.replace(" ", ".") == s or o.replace(" ", "") == s.replace(".", ""):
            return True
        return (o_last, s_base) in X86_ALIAS_PAIRS or (s_base, o_last) in X86_ALIAS_PAIRS
    if arch == "arm":
        ob = o.removesuffix(".w").removesuffix(".n")
        sb = s.removesuffix(".w").removesuffix(".n")
        if ob == sb or ob == sb.replace(".", ""):
            return True
        if (ob, sb) in ARM_ALIAS_PAIRS or (sb, ob) in ARM_ALIAS_PAIRS:
            return True
        # Strip trailing 2-letter ARM condition code (e.g., `movne` vs `cpyne` or `mov.ne`).
        if len(ob) > 2 and ob[-2:] in ARM_CONDS:
            o_root = ob[:-2]
            s_root = sb.split(".")[0]
            if len(s_root) > 2 and s_root[-2:] == ob[-2:]:
                s_root = s_root[:-2]
            if o_root == s_root or (o_root, s_root) in ARM_ALIAS_PAIRS or (s_root, o_root) in ARM_ALIAS_PAIRS:
                return True
        return False
    if arch == "aarch64":
        return (o, s) in AARCH64_ALIAS_PAIRS or (s, o) in AARCH64_ALIAS_PAIRS
    if arch == "riscv64":
        ob = o.removeprefix("c.")
        sb = s.removeprefix("c.")
        return ob == sb or (ob, sb) in RISCV_ALIAS_PAIRS or (sb, ob) in RISCV_ALIAS_PAIRS
    return False


def ensure_disasm_binary(repo_root: Path, disasm_bin: Path | None) -> Path:
    if disasm_bin is not None:
        if not disasm_bin.is_file():
            raise FileNotFoundError(f"disasm binary not found: {disasm_bin}")
        return disasm_bin
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", repo_root / "target"))
    candidate = target_dir / "release" / "examples" / "disasm"
    cmd = ["cargo", "build", "-p", "gndli-sleigh", "--example", "disasm", "--release"]
    subprocess.run(cmd, cwd=repo_root, check=True)
    if not candidate.is_file():
        raise FileNotFoundError(f"expected built disasm example at {candidate}")
    return candidate


def evaluate_arch(
    cfg: ArchConfig,
    elfs: list[tuple[Path, bool]],
    objdump: str,
    disasm_bin: Path,
    processors_dir: Path,
    cache_dir: Path,
    max_samples: int,
) -> dict[str, object]:
    runs: list[RefRun] = []
    for elf_path, all_secs in elfs:
        runs.extend(disassemble_elf(elf_path, cfg, objdump, all_sections=all_secs))

    # Deduplicate identical `(mode, bytes)` runs for fast repeated CI runs.
    seen: set[tuple[str, tuple[str, ...]]] = set()
    dedup: list[RefRun] = []
    for run in runs:
        sig = (run.mode, tuple(ins.raw_hex for ins in run.insns))
        if sig in seen:
            continue
        seen.add(sig)
        dedup.append(run)

    batch_lines: list[str] = []
    flat_meta: list[tuple[RefRun, RefInsn]] = []
    for run in dedup:
        for idx, ins in enumerate(run.insns):
            suffix = ""
            if cfg.name == "arm":
                tmode = 1 if run.mode == "thumb" else 0
                suffix = f" TMode={tmode} condit=0" if idx == 0 else f" TMode={tmode}"
            batch_lines.append(f"{ins.addr:#x} {ins.window_hex}{suffix}")
            flat_meta.append((run, ins))

    if not batch_lines:
        return {"arch": cfg.name, "skipped": True, "reason": "no instructions extracted"}

    cache_path = cache_dir / f"{cfg.name}.gisa"
    cmd = [
        str(disasm_bin),
        "--processors-dir",
        str(processors_dir),
        "--lang",
        cfg.lang_id,
        "--cache",
        str(cache_path),
        "--batch-stdin",
        "--follow-ctx",
    ]
    proc = subprocess.run(
        cmd,
        input="\n".join(batch_lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = proc.stdout.splitlines()
    if len(out_lines) != len(flat_meta):
        raise RuntimeError(
            f"[{cfg.name}] line count mismatch: sent {len(flat_meta)}, received {len(out_lines)}"
        )

    total = len(flat_meta)
    decoded = 0
    len_match = 0
    mnem_exact = 0
    mnem_norm = 0
    decode_errors: list[str] = []
    len_mismatches: list[str] = []
    err_buckets: Counter[str] = Counter()
    mnem_diffs: Counter[tuple[str, str]] = Counter()
    mnem_samples: dict[tuple[str, str], str] = {}

    for (run, ins), raw_line in zip(flat_meta, out_lines):
        rec = json.loads(raw_line)
        if not rec["ok"]:
            err = str(rec.get("error", "unknown error"))
            norm_err = re.sub(r"0x[0-9a-fA-F]+", "0xX", err)
            err_buckets[f"{run.mode}:{ins.mnem}: {norm_err}"] += 1
            if len(decode_errors) < max_samples:
                decode_errors.append(
                    f"{run.file_name}:{run.symbol} {ins.addr:#x} [{run.mode}] hex={ins.raw_hex} "
                    f"obj=`{ins.mnem} {ins.operands}` -> {err}"
                )
            continue
        decoded += 1
        got_len = int(rec["len"])
        got_mnem = str(rec["mnemonic"])
        got_ops = str(rec.get("operands", ""))
        if got_len == ins.length:
            len_match += 1
        elif len(len_mismatches) < max_samples:
            len_mismatches.append(
                f"{run.file_name}:{run.symbol} {ins.addr:#x} [{run.mode}] hex={ins.raw_hex} "
                f"obj=`{ins.mnem} {ins.operands}` (len={ins.length}) vs "
                f"sleigh=`{got_mnem} {got_ops}` (len={got_len})"
            )
        if ins.mnem.lower() == got_mnem.lower():
            mnem_exact += 1
            mnem_norm += 1
        elif normalize_mnem_match(cfg.name, ins.mnem, got_mnem):
            mnem_norm += 1
        else:
            pair = (ins.mnem, got_mnem.lower())
            mnem_diffs[pair] += 1
            mnem_samples.setdefault(
                pair,
                f"{ins.addr:#x} hex={ins.raw_hex} obj=`{ins.mnem} {ins.operands}` vs sleigh=`{got_mnem} {got_ops}`",
            )

    return {
        "arch": cfg.name,
        "lang_id": cfg.lang_id,
        "files": len(elfs),
        "runs": len(dedup),
        "total": total,
        "decoded": decoded,
        "decode_errors": total - decoded,
        "len_match": len_match,
        "len_mismatches": decoded - len_match,
        "len_parity_pct": round(100.0 * len_match / total, 4),
        "mnem_exact": mnem_exact,
        "mnem_norm": mnem_norm,
        "error_buckets": err_buckets.most_common(25),
        "sample_decode_errors": decode_errors,
        "sample_len_mismatches": len_mismatches,
        "unnormalized_mnem_diffs": [
            {"obj": pair[0], "sleigh": pair[1], "count": cnt, "sample": mnem_samples[pair]}
            for pair, cnt in mnem_diffs.most_common(25)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Differential 4-ISA decode check of gndli-sleigh against objdump."
    )
    parser.add_argument(
        "--processors-dir",
        type=Path,
        default=Path(os.environ["GONDELI_SLEIGH_DIR"]) if "GONDELI_SLEIGH_DIR" in os.environ else None,
        help="Path to Ghidra Processors/ directory (defaults to $GONDELI_SLEIGH_DIR).",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=repo_root / "eval" / "corpus_out",
        help="Compiled corpus directory (default: eval/corpus_out).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory to persist compiled .gisa caches across runs.",
    )
    parser.add_argument(
        "--disasm-bin",
        type=Path,
        default=None,
        help="Prebuilt gndli-sleigh `disasm` example binary (built automatically if omitted).",
    )
    parser.add_argument(
        "--arches",
        default="x86_64,aarch64,arm,riscv64",
        help="Comma-separated list of architectures to test.",
    )
    parser.add_argument(
        "--opts",
        default="O0,O3",
        help="Comma-separated list of corpus optimization directories (default: O0,O3).",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Additional `arch:path` ELF/object file to include (scans all executable sections).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=25,
        help="Maximum sample errors/mismatches printed per architecture.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON report.",
    )
    parser.add_argument(
        "--strict-mnem",
        action="store_true",
        help="Also exit non-zero on unnormalized mnemonic differences.",
    )
    args = parser.parse_args(argv)

    if args.processors_dir is None or not args.processors_dir.is_dir():
        print(
            "[sleigh_diff] error: set --processors-dir or GONDELI_SLEIGH_DIR to a valid Ghidra Processors/ dir",
            file=sys.stderr,
        )
        return 2
    if not args.corpus_dir.is_dir():
        print(
            f"[sleigh_diff] error: missing corpus dir {args.corpus_dir}; run `python3 eval/corpus_gen/build.py`",
            file=sys.stderr,
        )
        return 2

    extras_by_arch: dict[str, list[Path]] = {}
    for spec in args.extra:
        if ":" not in spec:
            print(f"[sleigh_diff] error: --extra expects `arch:path`, got `{spec}`", file=sys.stderr)
            return 2
        arch_key, raw_path = spec.split(":", 1)
        extras_by_arch.setdefault(arch_key.strip(), []).append(Path(raw_path.strip()))

    disasm_bin = ensure_disasm_binary(repo_root, args.disasm_bin)
    selected_arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    selected_opts = [o.strip() for o in args.opts.split(",") if o.strip()]

    tmp_ctx = None
    if args.cache_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gndli-sleigh-diff-")
        cache_dir = Path(tmp_ctx.name)
    else:
        cache_dir = args.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        results: list[dict[str, object]] = []
        any_fail = False
        for arch_name in selected_arches:
            cfg = ARCH_CONFIGS.get(arch_name)
            if cfg is None:
                print(f"[sleigh_diff] error: unknown arch `{arch_name}`", file=sys.stderr)
                return 2
            objdump = find_tool(cfg.objdump_candidates)
            if objdump is None:
                print(f"[sleigh_diff] SKIP {arch_name}: none of {cfg.objdump_candidates} found on PATH")
                results.append({"arch": arch_name, "skipped": True, "reason": "objdump missing"})
                continue

            elfs: list[tuple[Path, bool]] = []
            for opt in selected_opts:
                opt_dir = args.corpus_dir / cfg.compiler_dir / opt
                if not opt_dir.is_dir():
                    continue
                for elf in sorted(opt_dir.glob("*.elf")):
                    if not elf.name.endswith(".stripped.elf"):
                        elfs.append((elf, False))
            for extra in sorted(extras_by_arch.get(arch_name, [])):
                if extra.is_file():
                    elfs.append((extra, True))

            res = evaluate_arch(
                cfg, elfs, objdump, disasm_bin, args.processors_dir, cache_dir, args.max_samples
            )
            results.append(res)
            if res.get("skipped"):
                print(f"[sleigh_diff] SKIP {arch_name}: {res['reason']}")
                continue

            dec_err = int(res["decode_errors"])
            len_mis = int(res["len_mismatches"])
            mnem_diff_list = res["unnormalized_mnem_diffs"]
            mnem_diff_cnt = sum(int(item["count"]) for item in mnem_diff_list)  # type: ignore[union-attr]
            status = "PASS" if (dec_err == 0 and len_mis == 0 and (not args.strict_mnem or mnem_diff_cnt == 0)) else "FAIL"
            if status == "FAIL":
                any_fail = True
            print(
                f"[sleigh_diff] {status} {arch_name:<7} total={res['total']} decoded={res['decoded']} "
                f"len_match={res['len_match']}/{res['total']} ({res['len_parity_pct']:.3f}%) "
                f"dec_err={dec_err} len_mis={len_mis} mnem_norm={res['mnem_norm']}/{res['decoded']}"
            )
            for sample in res["sample_len_mismatches"]:  # type: ignore[union-attr]
                print(f"  LEN_MISMATCH: {sample}")
            for bucket, cnt in res["error_buckets"]:  # type: ignore[union-attr]
                print(f"  ERR_BUCKET ({cnt}x): {bucket}")
            for item in mnem_diff_list:  # type: ignore[union-attr]
                print(f"  MNEM_DIFF ({item['count']}x): obj={item['obj']} vs sleigh={item['sleigh']}  {item['sample']}")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        return 1 if any_fail else 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
