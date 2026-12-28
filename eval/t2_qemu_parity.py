#!/usr/bin/env python3
"""4-ISA (5-mode) differential parity oracle: Tier-0 == Tier-1 == Tier-2 == QEMU TCG.

Generates deterministic standalone zero-libc static ELFs for `x86_64`, `aarch64`, `arm32`,
`thumb2`, and `riscv64`, runs thousands of randomized + edge-case instruction vectors in a
single batched `qemu-*` invocation per ISA mode, and compares post-instruction GP registers,
architecturally defined condition flags, and scratch memory bit-for-bit across `gndli-emu`
(Tier-0), `gndli-jit` (Tier-1 baseline & Tier-2 Cranelift), and QEMU TCG.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

MEM_SIZE = 64
STACK_SIZE = 0x1000
EDGE64 = [
    0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF,
    0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x1_0000_0000, 0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFE, 0xDEAD_BEEF_CAFE_BABE,
    0x0123_4567_89AB_CDEF, 0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA, 0x00FF_00FF_00FF_00FF,
]
EDGE32 = [
    0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF,
    0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFE, 0xDEAD_BEEF, 0x0123_4567,
    0x5555_5555, 0xAAAA_AAAA,
]
SHIFTS = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 255]
SHIFTS_32 = [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 127, 255]

X86_SLEIGH = 0x8C5  # CF|PF|ZF|SF|OF
X86_FULL = 0x8D5    # + AF
X86_MUL = 0x801     # CF|OF
X86_BT = 0x041      # CF|ZF
NZCV_MASK = 0xF000_0000


@dataclass(frozen=True)
class Snippet:
    name: str
    asm: str
    fm: int
    sfm: int = 0
    kind: str = "alu"
    max_insns: int = 16


def run_cmd(cmd: list[str]) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr}")


def parse_syms_text(elf: Path, nm_bin: str, objcopy_bin: str) -> tuple[dict[str, int], int, bytes]:
    syms: dict[str, int] = {}
    for ln in subprocess.check_output([nm_bin, "-n", str(elf)], text=True).splitlines():
        parts = ln.split()
        if len(parts) >= 3:
            try:
                syms[parts[2]] = int(parts[0], 16)
            except ValueError:
                pass
    tb = elf.with_suffix(".text.bin")
    subprocess.check_call([objcopy_bin, "-O", "binary", "-j", ".text", str(elf), str(tb)])
    raw = tb.read_bytes()
    tb.unlink(missing_ok=True)
    return syms, syms["__text_start"], raw


X86_REGS = ["RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP", "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15"]


def x86_snippets() -> list[Snippet]:
    s: list[Snippet] = []
    def a(n: str, asm: str, fm: int = X86_SLEIGH, sfm: int | None = None, k: str = "alu", mi: int = 8) -> None:
        s.append(Snippet(n, asm, fm, fm if sfm is None else sfm, k, mi))
    for op in ("add", "sub", "adc", "sbb", "cmp"):
        for w, r1, r2 in (("64", "rax", "rbx"), ("32", "eax", "ebx"), ("16", "ax", "bx"), ("8", "al", "bl")):
            a(f"{op}_{w}", f"{op} {r1}, {r2}", X86_SLEIGH, X86_FULL)
    a("add_64_imm", "add rax, 0x1234567", X86_SLEIGH, X86_FULL)
    a("sub_64_imm8", "sub rax, -17", X86_SLEIGH, X86_FULL)
    a("adc_64_imm", "adc rcx, -1", X86_SLEIGH, X86_FULL)
    a("sbb_64_imm", "sbb rdx, 0", X86_SLEIGH, X86_FULL)
    a("sbb_self_64", "sbb rax, rax", X86_SLEIGH, X86_FULL)
    a("add_ah_bh", "add ah, bh", X86_SLEIGH, X86_FULL)
    for op in ("inc", "dec", "neg"):
        for w, r in (("64", "rax"), ("32", "eax"), ("16", "ax"), ("8", "al")):
            a(f"{op}_{w}", f"{op} {r}", X86_SLEIGH, X86_FULL)
    for op in ("and", "or", "xor", "test"):
        for w, r1, r2 in (("64", "rax", "rbx"), ("32", "eax", "ebx"), ("16", "ax", "bx"), ("8", "al", "bl")):
            a(f"{op}_{w}", f"{op} {r1}, {r2}")
    a("xor_self_32", "xor eax, eax")
    for w, r in (("64", "rax"), ("32", "eax"), ("16", "ax"), ("8", "al")):
        a(f"not_{w}", f"not {r}")
    for n, asm in [
        ("mov_32_zext", "mov eax, ebx"), ("mov_16_pres", "mov ax, bx"), ("mov_8_pres", "mov al, bl"),
        ("mov_ah_bl", "mov ah, bl"), ("mov_r8_r15", "mov r8, r15"), ("movabs_64", "movabs r9, 0xfedcba9876543210"),
        ("movzx_64_8", "movzx rax, bl"), ("movzx_64_16", "movzx rax, bx"), ("movzx_32_8", "movzx eax, bl"),
        ("movzx_32_16", "movzx eax, bx"), ("movzx_32_bh", "movzx eax, bh"), ("movsx_64_8", "movsx rax, bl"),
        ("movsx_64_16", "movsx rax, bx"), ("movsxd_64_32", "movsxd rax, ebx"), ("movsx_32_8", "movsx eax, bl"),
        ("movsx_32_16", "movsx eax, bx"), ("xchg_64", "xchg rax, rbx"), ("xchg_32", "xchg eax, ebx"),
        ("xchg_16", "xchg ax, bx"), ("xchg_8", "xchg al, bl"), ("bswap_64", "bswap rax"), ("bswap_32", "bswap eax"),
        ("lea_sib", "lea rax, [rbx + rcx*4 - 0x18]"), ("lea_sib_32", "lea eax, [rbx + rcx*8 + 0x1234]"),
        ("lea_rip", "lea rax, [rip + 0x40]"), ("cbw", "cbw"), ("cwde", "cwde"), ("cdqe", "cdqe"),
        ("cwd", "cwd"), ("cdq", "cdq"), ("cqo", "cqo"), ("clc", "clc"), ("stc", "stc"), ("cmc", "cmc"),
        ("call_pop", "call 1f; 1: pop rax"),
    ]:
        a(n, asm)
    for n, asm in [
        ("mul_64", "mul rbx"), ("mul_32", "mul ebx"), ("mul_16", "mul bx"), ("mul_8", "mul bl"),
        ("imul1_64", "imul rbx"), ("imul1_32", "imul ebx"), ("imul1_16", "imul bx"), ("imul1_8", "imul bl"),
        ("imul2_64", "imul rax, rbx"), ("imul2_32", "imul eax, ebx"), ("imul2_16", "imul ax, bx"),
        ("imul3_64", "imul rax, rbx, -37"), ("imul3_32", "imul eax, ebx, 0x12345"),
    ]:
        a(n, asm, X86_MUL)
    for n, asm, k in [("div_64", "div rbx", "div64"), ("div_32", "div ebx", "div32"),
                      ("idiv_64", "idiv rbx", "sdiv64"), ("idiv_32", "idiv ebx", "sdiv32")]:
        a(n, asm, 0, k=k)
    for op in ("shl", "shr", "sar"):
        for w, r, k in (("64", "rax", "shift"), ("32", "eax", "shift32"), ("16", "ax", "shift16"), ("8", "al", "shift8")):
            a(f"{op}_{w}_cl", f"{op} {r}, cl", 0, k=k)
        a(f"{op}_64_1", f"{op} rax, 1")
        a(f"{op}_32_1", f"{op} eax, 1")
        a(f"{op}_64_7", f"{op} rax, 7", 0x0C5)
        a(f"{op}_64_63", f"{op} rax, 63", 0x0C5)
        a(f"{op}_32_31", f"{op} eax, 31", 0x0C5)
    for op in ("rol", "ror"):
        a(f"{op}_64_cl", f"{op} rax, cl", 0, k="rot")
        a(f"{op}_32_cl", f"{op} eax, cl", 0, k="rot32")
        a(f"{op}_64_1", f"{op} rax, 1")
        a(f"{op}_32_1", f"{op} eax, 1")
        a(f"{op}_64_13", f"{op} rax, 13", 0x0C5)
    for op in ("shld", "shrd"):
        a(f"{op}_64_cl", f"{op} rax, rbx, cl", 0, k="shift")
        a(f"{op}_32_cl", f"{op} eax, ebx, cl", 0, k="shift32")
        a(f"{op}_64_1", f"{op} rax, rbx, 1")
    for op in ("bt", "bts", "btr", "btc"):
        a(f"{op}_64_r", f"{op} rax, rbx", X86_BT)
        a(f"{op}_32_r", f"{op} eax, ebx", X86_BT)
        a(f"{op}_64_i", f"{op} rax, 37", X86_BT)
    for n, asm, k in [("bsf_64", "bsf rax, rbx", "bs"), ("bsr_64", "bsr rax, rbx", "bs"),
                      ("bsf_32", "bsf eax, ebx", "bs32"), ("bsr_32", "bsr eax, ebx", "bs32")]:
        a(n, asm, 0x040, k=k)
    a("popcnt_64", "popcnt rax, rbx")
    a("popcnt_32", "popcnt eax, ebx")
    a("tzcnt_64", "tzcnt rax, rbx", X86_BT)
    a("lzcnt_64", "lzcnt rax, rbx", X86_BT)
    for cc in ("e", "ne", "l", "ge", "le", "g", "b", "ae", "be", "a", "s", "ns", "o", "no"):
        a(f"cmov{cc}_64", f"cmp rcx, rdx; cmov{cc} rax, rbx", X86_SLEIGH, X86_FULL)
        a(f"cmov{cc}_32", f"cmp rcx, rdx; cmov{cc} eax, ebx", X86_SLEIGH, X86_FULL)
    for cc in ("e", "ne", "l", "ge", "le", "g", "b", "a", "s", "o", "p"):
        a(f"set{cc}", f"cmp rcx, rdx; set{cc} al", X86_SLEIGH, X86_FULL)
    for cc in ("e", "ne", "l", "ge", "le", "g", "b", "ae", "be", "a", "o", "s"):
        a(f"j{cc}_skip", f"cmp rcx, rdx; j{cc} 1f; mov rax, rbx; 1: xor rax, 0x55")
    for n, asm, sfm, k, mi in [
        ("push_pop", "push rbx; add rbx, 1; pop rax", X86_FULL, "mem", 8),
        ("ld_st_64", "mov [r10 + 8], rax; mov rbx, [r10 + 8]", X86_SLEIGH, "mem", 8),
        ("ld_st_32", "mov [r10 + 4], eax; mov ebx, [r10 + 4]", X86_SLEIGH, "mem", 8),
        ("ld_st_16", "mov [r10 + 2], ax; movzx rbx, word ptr [r10 + 2]", X86_SLEIGH, "mem", 8),
        ("ld_st_8", "mov [r10 + 1], al; movsx rbx, byte ptr [r10 + 1]", X86_SLEIGH, "mem", 8),
        ("ld_unaligned", "mov rax, [r10 + 3]; mov [r10 + 19], rax", X86_SLEIGH, "mem", 8),
        ("add_mem_64", "add [r10 + 16], rax", X86_FULL, "mem", 8),
        ("xadd_mem_64", "xadd [r10 + 16], rax", X86_FULL, "mem", 8),
        ("lock_xadd_32", "lock xadd [r10 + 24], eax", X86_FULL, "mem", 8),
        ("cmpxchg_eq_64", "mov rax, [r10 + 16]; cmpxchg [r10 + 16], rbx", X86_FULL, "mem", 8),
        ("cmpxchg_ne_64", "mov rax, [r10 + 16]; xor rax, 1; cmpxchg [r10 + 16], rbx", X86_FULL, "mem", 8),
        ("cmpxchg_ne_32", "mov eax, [r10 + 16]; xor eax, 1; cmpxchg [r10 + 16], ebx", X86_FULL, "mem", 8),
        ("lock_cmpxchg_64", "mov rax, [r10 + 32]; lock cmpxchg [r10 + 32], rbx", X86_FULL, "mem", 8),
        ("rep_movsb_fwd", "rep movsb", X86_SLEIGH, "rep", 64),
        ("rep_stosb_fwd", "rep stosb", X86_SLEIGH, "rep", 64),
        ("rep_movsb_bwd", "std; rep movsb; cld", X86_SLEIGH, "rep_df", 64),
        ("sse_paddd", "movdqa xmm0, [r10]; paddd xmm0, [r10+16]; movdqa [r10+32], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_psubw", "movdqa xmm0, [r10]; psubw xmm0, [r10+16]; movdqa [r10+32], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_pxor_pand", "movdqa xmm0, [r10]; pxor xmm0, [r10+16]; pand xmm0, [r10+48]; movdqa [r10+32], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_pcmpeqb_msk", "movdqa xmm0, [r10]; pcmpeqb xmm0, [r10+16]; pmovmskb eax, xmm0", X86_SLEIGH, "mem", 16),
        ("ssse3_pshufb", "movdqa xmm0, [r10]; pshufb xmm0, [r10+16]; movdqa [r10+32], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_fp_addsd", "cvtsi2sd xmm0, eax; cvtsi2sd xmm1, ebx; addsd xmm0, xmm1; movq [r10], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_fp_mulsd", "cvtsi2sd xmm0, eax; cvtsi2sd xmm1, ebx; mulsd xmm0, xmm1; subsd xmm0, xmm1; movq [r10], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_fp_divsd", "or ebx, 1; cvtsi2sd xmm0, eax; cvtsi2sd xmm1, ebx; divsd xmm0, xmm1; movq [r10], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_fp_ucomisd", "cvtsi2sd xmm0, eax; cvtsi2sd xmm1, ebx; ucomisd xmm0, xmm1", 0x045, "alu", 16),
        ("sse_fp_addss", "cvtsi2ss xmm0, eax; cvtsi2ss xmm1, ebx; addss xmm0, xmm1; movd [r10], xmm0", X86_SLEIGH, "mem", 16),
        ("sse_fp_cvttsd2si", "cvtsi2sd xmm0, eax; addsd xmm0, xmm0; cvttsd2si rcx, xmm0", X86_SLEIGH, "alu", 16),
    ]:
        a(n, asm, X86_SLEIGH, sfm, k, mi)
    return s


def x86_mask(sn: Snippet, regs: list[int]) -> tuple[int, int]:
    if sn.kind in ("shift", "shift32", "shift16", "shift8"):
        cl = regs[2] & (0x3F if sn.kind == "shift" else 0x1F)
        w = {"shift": 64, "shift32": 32, "shift16": 16, "shift8": 8}[sn.kind]
        m = X86_SLEIGH if cl <= 1 else (0x0C5 if cl <= w else 0x0C4)
        return m, m
    if sn.kind in ("rot", "rot32"):
        cl = regs[2] & (0x3F if sn.kind == "rot" else 0x1F)
        m = X86_SLEIGH if cl <= 1 else 0x0C5
        return m, m
    return sn.fm, sn.sfm


def gen_x86(td: Path, nvec_base: int, seed: int) -> dict[str, object]:
    snips = x86_snippets()
    rng = random.Random(seed)
    ls = [
        ".intel_syntax noprefix", ".text", ".global __text_start", "__text_start:", ".global _start", "_start:",
        ".Lloop:", "  mov r12, 0",
        ".Lr:", "  mov rax, 0; mov rdi, 0; lea rsi, [rip+in_buf]; add rsi, r12; mov rdx, 208; sub rdx, r12; syscall",
        "  test rax, rax; jle .Ld; add r12, rax; cmp r12, 208; jb .Lr",
        "  lea rsi, [rip+in_mem]; lea rdi, [rip+scratch_mem]; mov rcx, 8; cld; rep movsq",
        "  lea rdi, [rip+guest_stack+0x700]; xor eax, eax; mov rcx, 64; rep stosq",
        "  mov eax, dword ptr [rip+in_id]; lea rbx, [rip+snip_table]; mov r11, [rbx+rax*8]; mov [rip+target_ptr], r11",
        "  lea rsp, [rip+tmp_stack_top]; mov rax, [rip+in_flags]; and rax, 0x8d5; or rax, 0x202; push rax; popfq",
    ]
    ls += [f"  mov {r.lower()}, [rip+in_regs+{i*8}]" for i, r in enumerate(X86_REGS)]
    ls += ["  jmp qword ptr [rip+target_ptr]", ".Lafter:", "  mov [rip+out_regs+56], rsp",
           "  lea rsp, [rip+tmp_stack_top]; pushfq; pop qword ptr [rip+out_flags]; cld"]
    ls += [f"  mov [rip+out_regs+{i*8}], {r.lower()}" for i, r in enumerate(X86_REGS) if i != 7]
    ls += [
        "  lea rsi, [rip+scratch_mem]; lea rdi, [rip+out_mem]; mov rcx, 8; rep movsq; mov r12, 0",
        ".Lw:", "  mov rax, 1; mov rdi, 1; lea rsi, [rip+out_buf]; add rsi, r12; mov rdx, 200; sub rdx, r12; syscall",
        "  test rax, rax; jle .Ld; add r12, rax; cmp r12, 200; jb .Lw; jmp .Lloop",
        ".Ld:", "  mov rax, 60; xor rdi, rdi; syscall", ".p2align 4",
    ]
    for i, sn in enumerate(snips):
        ls += [f".global snip_{i}_s", f"snip_{i}_s:", f"  {sn.asm}", f".global snip_{i}_e", f"snip_{i}_e:", "  jmp .Lafter", ".p2align 4"]
    ls += [".section .rodata", ".p2align 3", "snip_table:"] + [f"  .quad snip_{i}_s" for i in range(len(snips))]
    ls += [".section .bss", ".p2align 12", "in_buf:", "in_id: .space 4", ".space 4", "in_regs: .space 128",
           "in_flags: .space 8", "in_mem: .space 64", "out_buf:", "out_regs: .space 128", "out_flags: .space 8",
           "out_mem: .space 64", "target_ptr: .space 8", ".p2align 12", ".space 0x1000", "tmp_stack_top:",
           ".global scratch_mem", "scratch_mem: .space 0x1000", ".space 0x1000", ".global guest_stack", "guest_stack: .space 0x1000"]
    ap, ep = td / "x86.S", td / "x86.elf"
    ap.write_text("\n".join(ls) + "\n")
    run_cmd(["gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none", "-Wl,-Ttext=0x401000", "-Wl,-Tbss=0x410000", str(ap), "-o", str(ep)])
    syms, tb, raw = parse_syms_text(ep, "nm", "objcopy")
    mb, st = syms["scratch_mem"], syms["guest_stack"] + 0x800
    chunks, meta = [], []
    for i, sn in enumerate(snips):
        nv = nvec_base if sn.kind not in ("shift", "shift32", "shift16", "shift8", "rot", "rot32") else max(nvec_base, len(SHIFTS))
        for vi in range(nv):
            regs = [(EDGE64[(vi + r) % len(EDGE64)] if rng.random() < 0.7 else rng.getrandbits(64)) for r in range(16)]
            regs[7], regs[10] = st, mb
            if sn.kind in ("shift", "shift32", "shift16", "shift8", "rot", "rot32"):
                regs[2] = SHIFTS[vi % len(SHIFTS)]
            elif sn.kind == "div64":
                regs[1] = max(1, rng.choice([1, 2, 3, 7, 17, 0xFFFF, 0x7FFF_FFFF, 0xFFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF]) if vi < 10 else rng.getrandbits(64))
                regs[3] %= regs[1]
            elif sn.kind == "div32":
                d = max(1, rng.choice([1, 2, 3, 7, 17, 0xFFFF, 0x7FFF_FFFF, 0xFFFF_FFFF]) if vi < 8 else rng.getrandbits(32))
                regs[1], regs[3] = d, rng.getrandbits(32) % d
            elif sn.kind == "sdiv64":
                d = rng.choice([1, 2, 3, 7, -1, -2, -7, 0x7FFF_FFFF, -0x8000_0000, 0x7FFF_FFFF_FFFF_FFFF])
                a = rng.choice([0, 1, -1, 7, -7, 1234567, -1234567, 0x7FFF_FFFF, -0x8000_0000, 0x7FFF_FFFF_FFFF_FFFE])
                regs[1], regs[0], regs[3] = d & 0xFFFF_FFFF_FFFF_FFFF, a & 0xFFFF_FFFF_FFFF_FFFF, (0xFFFF_FFFF_FFFF_FFFF if a < 0 else 0)
            elif sn.kind == "sdiv32":
                d = rng.choice([1, 2, 3, 7, -1, -2, -7, 0x7FFF_FFFF, -0x7FFF_FFFF])
                a = rng.choice([0, 1, -1, 7, -7, 12345, -12345, 0x7FFF_FFFF, -0x7FFF_FFFF])
                regs[1], regs[0], regs[3] = d & 0xFFFF_FFFF, a & 0xFFFF_FFFF, (0xFFFF_FFFF if a < 0 else 0)
            elif sn.kind == "bs" and regs[1] == 0:
                regs[1] = 1 << (vi % 64)
            elif sn.kind == "bs32" and (regs[1] & 0xFFFF_FFFF) == 0:
                regs[1] = 1 << (vi % 32)
            elif sn.kind == "rep":
                regs[4], regs[5], regs[2] = mb, mb + 24, vi % 17
            elif sn.kind == "rep_df":
                regs[4], regs[5], regs[2] = mb + 15, mb + 40, vi % 16
            fl = rng.choice([0, 1, 0x40, 0x80, 0x800, 0x8C5, 0x8D5, rng.getrandbits(12) & 0x8D5])
            mem = bytes(rng.getrandbits(8) for _ in range(MEM_SIZE))
            fm, sfm = x86_mask(sn, regs)
            chunks.append(struct.pack("<II16QQ", i, 0, *regs, fl) + mem)
            meta.append((i, regs, fl, mem, fm, sfm))
    t0 = time.perf_counter()
    p = subprocess.run(["qemu-x86_64", "-cpu", "max", str(ep)], input=b"".join(chunks), capture_output=True, check=False)
    dt = (time.perf_counter() - t0) * 1000
    if p.returncode != 0 or len(p.stdout) != len(meta) * 200:
        raise RuntimeError(f"qemu-x86_64 rc={p.returncode} len={len(p.stdout)}/{len(meta)*200}")
    infos = [{"name": sn.name, "asm": sn.asm, "addr": syms[f"snip_{i}_s"], "end_addr": syms[f"snip_{i}_e"],
              "hex": raw[syms[f"snip_{i}_s"] - tb : syms[f"snip_{i}_e"] - tb].hex(),
              "max_insns": sn.max_insns, "check_mem": sn.kind in ("mem", "rep", "rep_df")} for i, sn in enumerate(snips)]
    vecs = []
    for vi, (i, ir, ifl, im, fm, sfm) in enumerate(meta):
        v = struct.unpack_from("<16QQ", p.stdout, vi * 200)
        rec: dict[str, object] = {"s": i, "ir": ir, "if": ifl, "or": list(v[:16]), "of": v[16] & 0xFFFF, "fm": fm, "sfm": sfm}
        if infos[i]["check_mem"]:
            rec["im"], rec["om"] = im.hex(), p.stdout[vi * 200 + 136 : vi * 200 + 200].hex()
        vecs.append(rec)
    return {"isa": "x86_64", "lang_id": "x86:LE:64:default", "ctx": {}, "regs": X86_REGS, "flag_reg": "rflags",
            "word_bits": 64, "mem_base": mb, "mem_size": MEM_SIZE, "stack_base": syms["guest_stack"],
            "stack_size": STACK_SIZE, "qemu_ms": round(dt, 2), "snippets": infos, "vectors": vecs}


A64_REGS = [f"x{i}" for i in range(28)] + ["x29", "x30", "sp"]


def a64_snippets() -> list[Snippet]:
    s: list[Snippet] = []
    def a(n: str, asm: str, k: str = "alu", mi: int = 8) -> None:
        s.append(Snippet(n, asm, NZCV_MASK, NZCV_MASK, k, mi))
    for op in ("add", "adds", "sub", "subs", "adc", "adcs", "sbc", "sbcs", "and", "ands", "orr", "orn", "eor", "eon", "bic", "bics"):
        a(f"{op}_64", f"{op} x0, x1, x2"); a(f"{op}_32", f"{op} w0, w1, w2")
    for op in ("cmp", "cmn", "tst"):
        a(f"{op}_64", f"{op} x1, x2"); a(f"{op}_32", f"{op} w1, w2")
    for op in ("neg", "negs", "ngc", "ngcs", "mvn", "rbit", "rev", "rev16", "clz", "cls"):
        a(f"{op}_64", f"{op} x0, x1"); a(f"{op}_32", f"{op} w0, w1")
    for op in ("lslv", "lsrv", "asrv", "rorv"):
        a(f"{op}_64", f"{op} x0, x1, x3", "shift"); a(f"{op}_32", f"{op} w0, w1, w3", "shift")
    for n, asm in [
        ("add_64_lsl", "add x0, x1, x2, lsl #3"), ("adds_64_lsr", "adds x0, x1, x2, lsr #5"),
        ("subs_64_asr", "subs x0, x1, x2, asr #7"), ("and_64_ror", "and x0, x1, x2, ror #11"),
        ("add_64_uxtb", "add x0, x1, w2, uxtb #2"), ("add_64_sxtw", "add x0, x1, w2, sxtw #1"),
        ("sub_64_sxth", "subs x0, x1, w2, sxth"), ("add_64_imm", "add x0, x1, #0x345, lsl #12"),
        ("subs_32_imm", "subs w0, w1, #0xfff"), ("movz_64", "movz x0, #0xabcd, lsl #16"),
        ("movn_64", "movn x0, #0x1234, lsl #32"), ("movk_64", "movk x0, #0x5678, lsl #48"),
        ("mov_32_zext", "mov w0, w1"), ("lsl_64_0", "lsl x0, x1, #0"), ("lsl_64_63", "lsl x0, x1, #63"),
        ("lsr_64_63", "lsr x0, x1, #63"), ("asr_64_63", "asr x0, x1, #63"), ("ror_64_17", "ror x0, x1, #17"),
        ("extr_64", "extr x0, x1, x2, #19"), ("extr_32", "extr w0, w1, w2, #13"),
        ("ubfx_64", "ubfx x0, x1, #7, #19"), ("sbfx_64", "sbfx x0, x1, #7, #19"),
        ("ubfx_64_0", "ubfx x0, x1, #0, #16"), ("sbfx_32", "sbfx w0, w1, #5, #11"),
        ("bfi_64", "bfi x0, x1, #12, #20"), ("bfxil_64", "bfxil x0, x1, #8, #12"),
        ("sxtb_64", "sxtb x0, w1"), ("sxth_64", "sxth x0, w1"), ("sxtw_64", "sxtw x0, w1"),
        ("uxtb_32", "uxtb w0, w1"), ("uxth_32", "uxth w0, w1"), ("rev32_64", "rev32 x0, x1"),
        ("mul_64", "mul x0, x1, x2"), ("mul_32", "mul w0, w1, w2"), ("madd_64", "madd x0, x1, x2, x3"),
        ("msub_64", "msub x0, x1, x2, x3"), ("mneg_32", "mneg w0, w1, w2"), ("smull", "smull x0, w1, w2"),
        ("umull", "umull x0, w1, w2"), ("smaddl", "smaddl x0, w1, w2, x3"), ("umaddl", "umaddl x0, w1, w2, x3"),
        ("smulh", "smulh x0, x1, x2"), ("umulh", "umulh x0, x1, x2"), ("adr_pc", "adr x0, .+0x20"),
        ("csinv_64", "cmp x4, x5; csinv x0, x1, x2, lt"), ("csneg_64", "cmp x4, x5; csneg x0, x1, x2, ge"),
        ("ccmp_64", "cmp x4, x5; ccmp x1, x2, #0x5, ne"), ("ccmn_64", "cmp x4, x5; ccmn x1, #7, #0xa, eq"),
        ("cbz_64", "cbz x1, 1f; mov x0, x2; 1: add x0, x0, #1"),
        ("cbnz_32", "cbnz w1, 1f; mov w0, w2; 1: add x0, x0, #1"),
        ("tbz_64", "tbz x1, #63, 1f; mov x0, x2; 1: add x0, x0, #3"),
        ("tbnz_32", "tbnz w1, #7, 1f; mov w0, w2; 1: add x0, x0, #5"),
    ]:
        a(n, asm)
    for n, asm in [("udiv_64", "udiv x0, x1, x2"), ("sdiv_64", "sdiv x0, x1, x2"),
                   ("udiv_32", "udiv w0, w1, w2"), ("sdiv_32", "sdiv w0, w1, w2")]:
        a(n, asm, "div")
    for cc in ("eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"):
        a(f"csel_{cc}_64", f"cmp x4, x5; csel x0, x1, x2, {cc}")
        a(f"csinc_{cc}_32", f"cmp x4, x5; csinc w0, w1, w2, {cc}")
    for cc in ("eq", "ne", "lt", "ge", "hi", "ls", "le", "gt"):
        a(f"b_{cc}", f"cmp x4, x5; b.{cc} 1f; mov x0, x1; 1: add x0, x0, #0x55")
    for n, asm in [
        ("ldr_str_64", "str x1, [x10, #8]; ldr x0, [x10, #8]"),
        ("ldr_str_32", "str w1, [x10, #4]; ldr w0, [x10, #4]"),
        ("ldr_str_b", "strb w1, [x10, #1]; ldrsb x0, [x10, #1]"),
        ("ldr_str_h", "strh w1, [x10, #2]; ldrsh x0, [x10, #2]"),
        ("ldr_sw", "str w1, [x10, #12]; ldrsw x0, [x10, #12]"),
        ("ldr_pre", "str x1, [x10, #16]!; ldr x0, [x10]"),
        ("ldr_post", "str x1, [x10], #8; ldr x0, [x10]"),
        ("ldp_stp", "stp x1, x2, [x10, #16]; ldp x3, x4, [x10, #16]"),
        ("ldp_stp_pre", "stp x1, x2, [x10, #16]!; ldp x3, x4, [x10], #16"),
        ("ldr_reg_idx", "mov x11, #3; ldr x0, [x10, x11, lsl #3]"),
        ("ldxr_stxr", "add x11, x10, #8; ldxr x0, [x11]; stxr w3, x1, [x11]; ldr x2, [x11]"),
        ("fp_fadd_d", "scvtf d0, w1; scvtf d1, w2; fadd d2, d0, d1; str d2, [x10]"),
        ("fp_fmul_d", "scvtf d0, w1; scvtf d1, w2; fmul d2, d0, d1; fsub d2, d2, d1; str d2, [x10]"),
        ("fp_fdiv_d", "orr w12, w2, #1; scvtf d0, w1; scvtf d1, w12; fdiv d2, d0, d1; str d2, [x10]"),
        ("fp_fcmp_d", "scvtf d0, w1; scvtf d1, w2; fcmp d0, d1"),
        ("fp_fadd_s", "scvtf s0, w1; scvtf s1, w2; fadd s2, s0, s1; str s2, [x10]"),
        ("neon_add_4s", "ldr q0, [x10]; ldr q1, [x10, #16]; add v2.4s, v0.4s, v1.4s; str q2, [x10, #32]"),
        ("neon_eor_16b", "ldr q0, [x10]; ldr q1, [x10, #16]; eor v2.16b, v0.16b, v1.16b; str q2, [x10, #32]"),
        ("neon_cmeq_16b", "ldr q0, [x10]; ldr q1, [x10, #16]; cmeq v2.16b, v0.16b, v1.16b; str q2, [x10, #32]"),
    ]:
        a(n, asm, "mem")
    return s


def gen_a64(td: Path, nvec_base: int, seed: int) -> dict[str, object]:
    snips = a64_snippets()
    rng = random.Random(seed)
    ls = [
        ".text", ".global __text_start", "__text_start:", ".global _start", "_start:", "  ldr x28, =state_base",
        ".Lloop:", "  mov x19, #0",
        ".Lr:", "  mov x8, #63; mov x0, #0; add x1, x28, x19; mov x2, #328; sub x2, x2, x19; svc #0",
        "  cmp x0, #0; b.le .Ld; add x19, x19, x0; cmp x19, #328; b.lo .Lr",
        "  add x1, x28, #264; add x2, x28, #0x1000; mov x3, #8",
        "1: ldr x0, [x1], #8; str x0, [x2], #8; subs x3, x3, #1; b.ne 1b",
        "  ldr w0, [x28, #0]; ldr x1, =snip_table; ldr x2, [x1, x0, lsl #3]; str x2, [x28, #0x300]",
        "  ldr x0, [x28, #256]; and x0, x0, #0xf0000000; msr nzcv, x0; ldr x0, [x28, #248]; mov sp, x0",
    ]
    ls += [f"  ldr x{i}, [x28, #{8+i*8}]" for i in range(28)] + ["  ldr x29, [x28, #232]", "  ldr x30, [x28, #240]", "  ldr x16, [x28, #0x300]", "  br x16", ".Lafter:"]
    ls += [f"  str x{i}, [x28, #{328+i*8}]" for i in range(28)] + ["  str x29, [x28, #552]", "  str x30, [x28, #560]", "  mov x0, sp; str x0, [x28, #568]", "  mrs x0, nzcv; str x0, [x28, #576]"]
    ls += [
        "  add x1, x28, #0x1000; add x2, x28, #584; mov x3, #8",
        "1: ldr x0, [x1], #8; str x0, [x2], #8; subs x3, x3, #1; b.ne 1b; mov x19, #0",
        ".Lw:", "  mov x8, #64; mov x0, #1; add x1, x28, #328; add x1, x1, x19; mov x2, #320; sub x2, x2, x19; svc #0",
        "  cmp x0, #0; b.le .Ld; add x19, x19, x0; cmp x19, #320; b.lo .Lw; b .Lloop",
        ".Ld:", "  mov x8, #93; mov x0, #0; svc #0", ".ltorg", ".p2align 4",
    ]
    for i, sn in enumerate(snips):
        ls += [f".global snip_{i}_s", f"snip_{i}_s:", f"  {sn.asm}", f".global snip_{i}_e", f"snip_{i}_e:", "  b .Lafter", ".p2align 4"]
    ls += [".section .rodata", ".p2align 3", "snip_table:"] + [f"  .quad snip_{i}_s" for i in range(len(snips))]
    ls += [".section .bss", ".p2align 12", ".global state_base", "state_base: .space 0x1000",
           ".global scratch_mem", "scratch_mem: .space 0x1000", ".global guest_stack", "guest_stack: .space 0x1000"]
    ap, ep = td / "a64.S", td / "a64.elf"
    ap.write_text("\n".join(ls) + "\n")
    run_cmd(["aarch64-linux-gnu-gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none", "-Wl,-Ttext=0x401000", "-Wl,-Tbss=0x410000", str(ap), "-o", str(ep)])
    syms, tb, raw = parse_syms_text(ep, "aarch64-linux-gnu-nm", "aarch64-linux-gnu-objcopy")
    mb, st = syms["scratch_mem"], syms["guest_stack"] + 0x800
    div_pairs = [(0, 0), (1, 0), (0xFFFF_FFFF_FFFF_FFFF, 0), (0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF),
                 (0x8000_0000, 0xFFFF_FFFF), (0x7FFF_FFFF_FFFF_FFFF, 1), (0xDEAD_BEEF_CAFE_BABE, 7)]
    chunks, meta = [], []
    for i, sn in enumerate(snips):
        a0 = syms[f"snip_{i}_s"]
        nv = nvec_base if sn.kind != "shift" else max(nvec_base, len(SHIFTS))
        for vi in range(nv):
            regs = [(EDGE64[(vi + r) % len(EDGE64)] if rng.random() < 0.7 else rng.getrandbits(64)) for r in range(31)]
            regs[10], regs[16], regs[30] = mb, a0, st
            if sn.kind == "shift":
                regs[3] = SHIFTS[vi % len(SHIFTS)]
            elif sn.kind == "div" and vi < len(div_pairs):
                regs[1], regs[2] = div_pairs[vi]
            fl = rng.choice([0, 1, 2, 4, 8, 15, rng.getrandbits(4)]) << 28
            mem = bytes(rng.getrandbits(8) for _ in range(MEM_SIZE))
            chunks.append(struct.pack("<II31QQ", i, 0, *regs, fl) + mem)
            meta.append((i, regs, fl, mem))
    t0 = time.perf_counter()
    p = subprocess.run(["qemu-aarch64", str(ep)], input=b"".join(chunks), capture_output=True, check=False)
    dt = (time.perf_counter() - t0) * 1000
    if p.returncode != 0 or len(p.stdout) != len(meta) * 320:
        raise RuntimeError(f"qemu-aarch64 rc={p.returncode}")
    infos = [{"name": sn.name, "asm": sn.asm, "addr": syms[f"snip_{i}_s"], "end_addr": syms[f"snip_{i}_e"],
              "hex": raw[syms[f"snip_{i}_s"] - tb : syms[f"snip_{i}_e"] - tb].hex(),
              "max_insns": sn.max_insns, "check_mem": sn.kind == "mem"} for i, sn in enumerate(snips)]
    vecs = []
    for vi, (i, ir, ifl, im) in enumerate(meta):
        v = struct.unpack_from("<31QQ", p.stdout, vi * 320)
        rec: dict[str, object] = {"s": i, "ir": ir, "if": ifl, "or": list(v[:31]), "of": v[31] & NZCV_MASK, "fm": NZCV_MASK, "sfm": NZCV_MASK}
        if infos[i]["check_mem"]:
            rec["im"], rec["om"] = im.hex(), p.stdout[vi * 320 + 256 : vi * 320 + 320].hex()
        vecs.append(rec)
    return {"isa": "aarch64", "lang_id": "AARCH64:LE:64:v8A", "ctx": {}, "regs": A64_REGS, "flag_reg": "nzcv",
            "word_bits": 64, "mem_base": mb, "mem_size": MEM_SIZE, "stack_base": syms["guest_stack"],
            "stack_size": STACK_SIZE, "qemu_ms": round(dt, 2), "snippets": infos, "vectors": vecs}


ARM_REGS = [f"r{i}" for i in range(11)] + ["r12", "sp", "lr"]


def arm_snippets(thumb: bool) -> list[Snippet]:
    s: list[Snippet] = []
    def a(n: str, asm: str, k: str = "alu", mi: int = 16) -> None:
        s.append(Snippet(n, asm, NZCV_MASK, NZCV_MASK, k, mi))
    if not thumb:
        for op in ("add", "adds", "sub", "subs", "rsb", "rsbs", "adc", "adcs", "sbc", "sbcs", "rsc", "rscs",
                   "and", "ands", "orr", "orrs", "eor", "eors", "bic", "bics", "mul", "muls"):
            a(op, f"{op} r0, r1, r2")
        for op in ("cmp", "cmn", "tst", "teq"):
            a(op, f"{op} r1, r2")
        for op in ("mov", "movs", "mvn", "mvns", "clz", "rbit", "rev", "rev16", "revsh", "uxtb", "uxth", "sxtb", "sxth"):
            a(op, f"{op} r0, r1")
        for sh in ("lsl", "lsr", "asr", "ror"):
            a(f"movs_{sh}_i", f"movs r0, r1, {sh} #5")
            a(f"movs_{sh}_r", f"movs r0, r1, {sh} r3", "shift")
            a(f"adds_{sh}_i", f"adds r0, r1, r2, {sh} #3")
            a(f"ands_{sh}_i", f"ands r0, r1, r2, {sh} #1")
        for n, asm in [
            ("movs_rrx", "movs r0, r1, rrx"), ("ands_rrx", "ands r0, r1, r2, rrx"), ("adds_imm", "adds r0, r1, #0xab0000"),
            ("movw", "movw r0, #0x5678"), ("movt", "movt r0, #0x1234"), ("mla", "mla r0, r1, r2, r3"),
            ("mls", "mls r0, r1, r2, r3"), ("umull", "umull r0, r4, r1, r2"), ("smull", "smull r0, r4, r1, r2"),
            ("umlal", "umlal r0, r4, r1, r2"), ("smlal", "smlal r0, r4, r1, r2"), ("ubfx", "ubfx r0, r1, #5, #11"),
            ("sbfx", "sbfx r0, r1, #5, #11"), ("bfi", "bfi r0, r1, #4, #12"), ("bfc", "bfc r0, #8, #10"),
            ("pc_read", "add r0, pc, #4"),
        ]:
            a(n, asm)
        a("sdiv", "sdiv r0, r1, r2", "div"); a("udiv", "udiv r0, r1, r2", "div")
        for cc in ("eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"):
            a(f"add{cc}", f"cmp r4, r5; add{cc} r0, r1, r2")
        for cc in ("eq", "ne", "lt", "ge", "hi", "ls"):
            a(f"b{cc}", f"cmp r4, r5; b{cc} 1f; mov r0, r1; 1: eor r0, r0, #0x55")
        for n, asm in [
            ("ldr_str_w", "str r1, [r10, #4]; ldr r0, [r10, #4]"),
            ("ldr_str_b", "strb r1, [r10, #1]; ldrsb r0, [r10, #1]"),
            ("ldr_str_h", "strh r1, [r10, #2]; ldrsh r0, [r10, #2]"),
            ("ldr_str_pre", "str r1, [r10, #8]!; ldr r0, [r10]"),
            ("ldr_str_post", "str r1, [r10], #4; ldr r0, [r10]"),
            ("stmia_ldmia", "stmia r10!, {r1, r2, r3}; sub r10, r10, #12; ldmia r10, {r4, r5, r6}"),
            ("push_pop", "push {r1, r2, r3}; pop {r4, r5, r6}"),
            ("ldrd_strd", "strd r2, r3, [r10, #8]; ldrd r4, r5, [r10, #8]"),
            ("ldrex_strex", "add r8, r10, #8; ldrex r0, [r8]; strex r3, r1, [r8]; ldr r2, [r8]"),
        ]:
            a(n, asm, "mem")
        a("arm_thumb_arm", "adr r6, 1f + 1; bx r6; .thumb; .p2align 1; 1: adds r0, r1, #3; movs r2, #7; adr r6, 2f; bx r6; .p2align 2; .arm; 2: add r0, r0, r2", "alu", 32)
    else:
        for op in ("adds", "subs", "adcs", "sbcs", "ands", "orrs", "eors", "bics", "mvns", "muls"):
            a(f"t_{op}", f"{op} r0, r1")
        for op in ("cmp", "cmn", "tst"):
            a(f"t_{op}", f"{op} r1, r2")
        for op in ("lsls", "lsrs", "asrs"):
            a(f"t_{op}_i", f"{op} r0, r1, #5"); a(f"t_{op}_r", f"{op} r0, r3", "shift")
        a("t_rors_r", "rors r0, r3", "shift"); a("t_rsbs_0", "rsbs r0, r1, #0")
        for op in ("add.w", "adds.w", "sub.w", "subs.w", "adc.w", "sbc.w", "rsb.w", "and.w", "orr.w", "orn.w", "eor.w", "bic.w", "mul"):
            a(f"t2_{op}", f"{op} r0, r1, r2")
        for op in ("clz", "rbit", "rev", "rev16", "revsh", "uxtb", "uxth", "sxtb", "sxth"):
            a(f"t2_{op}", f"{op} r0, r1")
        for n, asm in [
            ("t2_add_lsl", "add.w r0, r1, r2, lsl #3"), ("t2_sub_asr", "subs.w r0, r1, r2, asr #5"),
            ("t2_movs_rrx", "movs.w r0, r1, rrx"), ("t2_movw", "movw r0, #0x5678"), ("t2_movt", "movt r0, #0x1234"),
            ("t2_mla", "mla r0, r1, r2, r3"), ("t2_mls", "mls r0, r1, r2, r3"),
            ("t2_umull", "umull r0, r4, r1, r2"), ("t2_smull", "smull r0, r4, r1, r2"),
            ("t2_ubfx", "ubfx r0, r1, #5, #11"), ("t2_sbfx", "sbfx r0, r1, #5, #11"),
            ("t2_bfi", "bfi r0, r1, #4, #12"), ("t2_bfc", "bfc r0, #8, #10"),
            ("it_eq", "cmp r4, r5; it eq; addeq r0, r1"),
            ("ite_eq", "cmp r4, r5; ite eq; addeq r0, r1; subne r0, r2"),
            ("itt_lt", "cmp r4, r5; itt lt; movlt r0, r1; addlt r0, r2"),
            ("itet_hi", "cmp r4, r5; itet hi; addhi r0, r1; eorls r0, r2; subhi r3, r0"),
            ("ittee_ge", "cmp r4, r5; ittee ge; movge r0, r1; addge r0, #1; movlt r0, r2; sublt r0, #1"),
            ("ittt_ne", "cmp r4, r5; ittt ne; eorne r0, r1; andne r0, r2; orrne r0, r3"),
            ("it_branch", "cmp r4, r5; ite eq; moveq r0, r1; bne 1f; add r0, #7; 1: eor r0, r0, #0x33"),
            ("t_cbz", "cbz r1, 1f; mov r0, r2; 1: adds r0, #1"),
            ("t_cbnz", "cbnz r1, 1f; mov r0, r2; 1: adds r0, #1"),
            ("t_tbb", "and r1, r1, #3; tbb [pc, r1]; 0: .byte (1f-0b)/2,(2f-0b)/2,(3f-0b)/2,(4f-0b)/2; 1: movs r0, #11; b 5f; 2: movs r0, #22; b 5f; 3: movs r0, #33; b 5f; 4: movs r0, #44; 5: nop"),
            ("t_adr", "adr r0, 1f; 1: nop"),
        ]:
            a(n, asm)
        a("t2_sdiv", "sdiv r0, r1, r2", "div"); a("t2_udiv", "udiv r0, r1, r2", "div")
        for cc in ("eq", "ne", "lt", "ge", "hi", "ls"):
            a(f"t_b{cc}", f"cmp r4, r5; b{cc}.n 1f; mov r0, r1; 1: eor r0, r0, #0x55")
        for n, asm in [
            ("t_ldr_str_w", "str r1, [r10, #4]; ldr r0, [r10, #4]"),
            ("t_ldr_str_b", "strb r1, [r10, #1]; ldrsb r0, [r10, #1]"),
            ("t_ldr_str_h", "strh r1, [r10, #2]; ldrsh r0, [r10, #2]"),
            ("t_push_pop", "push {r1, r2, r3}; pop {r4, r5, r6}"),
            ("t_ldrd_strd", "strd r2, r3, [r10, #8]; ldrd r4, r5, [r10, #8]"),
            ("t_ldrex_strex", "add r8, r10, #8; ldrex r0, [r8]; strex r3, r1, [r8]; ldr r2, [r8]"),
        ]:
            a(n, asm, "mem")
        a("thumb_arm_thumb", "adr r6, 1f; bx r6; .p2align 2; .arm; 1: add r0, r1, #5; adr r6, 2f + 1; bx r6; .thumb; .p2align 1; 2: adds r0, r0, #9", "alu", 32)
    return s


def gen_arm(td: Path, thumb: bool, nvec_base: int, seed: int) -> dict[str, object]:
    snips = arm_snippets(thumb)
    tag = "thumb2" if thumb else "arm32"
    rng = random.Random(seed)
    ls = [
        ".syntax unified", ".arch armv8-a", ".text", ".arm", ".global __text_start", "__text_start:",
        ".global _start", "_start:", "  ldr r11, =state_base", ".Lloop:", "  mov r8, #0",
        ".Lr:", "  mov r7, #3; mov r0, #0; add r1, r11, r8; rsb r2, r8, #128; svc #0",
        "  cmp r0, #0; ble .Ld; add r8, r8, r0; cmp r8, #128; blo .Lr",
        "  add r1, r11, #64; add r2, r11, #0x1000; mov r3, #16",
        "1: ldr r0, [r1], #4; str r0, [r2], #4; subs r3, r3, #1; bne 1b",
        "  ldr r0, [r11, #0]; ldr r1, =snip_table; ldr r2, [r1, r0, lsl #2]; str r2, [r11, #0x200]",
        "  ldr r3, =__after; str r3, [r11, #0x204]",
        "  ldr r0, [r11, #60]; msr apsr_nzcvq, r0; ldr sp, [r11, #52]; ldr lr, [r11, #56]",
        "  ldmib r11, {r0-r10}; ldr r12, [r11, #0x200]; bx r12",
        ".arm", ".global __after", "__after:",
    ]
    ls += [f"  str r{i}, [r11, #{128+i*4}]" for i in range(11)]
    if not thumb:
        ls.append("  str r12, [r11, #172]")
    ls += [
        "  str sp, [r11, #176]; str lr, [r11, #180]; mrs r0, apsr; str r0, [r11, #184]",
        "  add r1, r11, #0x1000; add r2, r11, #188; mov r3, #16",
        "1: ldr r0, [r1], #4; str r0, [r2], #4; subs r3, r3, #1; bne 1b; mov r8, #0",
        ".Lw:", "  mov r7, #4; mov r0, #1; add r1, r11, #128; add r1, r1, r8; rsb r2, r8, #124; svc #0",
        "  cmp r0, #0; ble .Ld; add r8, r8, r0; cmp r8, #124; blo .Lw; b .Lloop",
        ".Ld:", "  mov r7, #1; mov r0, #0; svc #0", ".ltorg", ".p2align 4",
    ]
    if thumb:
        ls += [".thumb", ".p2align 2", "__after_thumb:", "  str.w r12, [r11, #172]; ldr.w r12, [r11, #0x204]; bx r12"]
        for i, sn in enumerate(snips):
            ls += [".p2align 2", f".global snip_{i}_s", f"snip_{i}_s:", f"  {sn.asm}", f".global snip_{i}_e", f"snip_{i}_e:", "  b.w __after_thumb"]
    else:
        for i, sn in enumerate(snips):
            ls += [".p2align 4", f".global snip_{i}_s", f"snip_{i}_s:", f"  {sn.asm}", f".global snip_{i}_e", f"snip_{i}_e:", "  b __after"]
    ls += [".section .rodata", ".p2align 2", "snip_table:"] + [f"  .word snip_{i}_s{' + 1' if thumb else ''}" for i in range(len(snips))]
    ls += [".section .bss", ".p2align 12", ".global state_base", "state_base: .space 0x1000",
           ".global scratch_mem", "scratch_mem: .space 0x1000", ".global guest_stack", "guest_stack: .space 0x1000"]
    ap, ep = td / f"{tag}.S", td / f"{tag}.elf"
    ap.write_text("\n".join(ls) + "\n")
    run_cmd(["arm-linux-gnueabihf-gcc", "-nostdlib", "-static", "-no-pie", "-marm", "-march=armv8-a+simd",
             "-Wl,--build-id=none", "-Wl,-Ttext=0x10100", "-Wl,-Tbss=0x20000", str(ap), "-o", str(ep)])
    syms, tb, raw = parse_syms_text(ep, "arm-linux-gnueabihf-nm", "arm-linux-gnueabihf-objcopy")
    mb, st = syms["scratch_mem"], syms["guest_stack"] + 0x800
    div_pairs = [(0, 0), (1, 0), (0xFFFF_FFFF, 0), (0x8000_0000, 0xFFFF_FFFF), (0x7FFF_FFFF, 1), (0xDEAD_BEEF, 7)]
    chunks, meta = [], []
    for i, sn in enumerate(snips):
        a0 = syms[f"snip_{i}_s"] & ~1
        nv = nvec_base if sn.kind != "shift" else max(nvec_base, len(SHIFTS_32))
        for vi in range(nv):
            regs = [(EDGE32[(vi + r) % len(EDGE32)] if rng.random() < 0.7 else rng.getrandbits(32)) for r in range(14)]
            regs[10], regs[11], regs[12] = mb, a0 | (1 if thumb else 0), st
            if sn.kind == "shift":
                regs[3] = SHIFTS_32[vi % len(SHIFTS_32)]
            elif sn.kind == "div" and vi < len(div_pairs):
                regs[1], regs[2] = div_pairs[vi]
            fl = rng.choice([0, 1, 2, 4, 8, 15, rng.getrandbits(4)]) << 28
            mem = bytes(rng.getrandbits(8) for _ in range(MEM_SIZE))
            chunks.append(struct.pack("<I14II", i, *regs, fl) + mem)
            meta.append((i, regs, fl, mem))
    t0 = time.perf_counter()
    p = subprocess.run(["qemu-arm", str(ep)], input=b"".join(chunks), capture_output=True, check=False)
    dt = (time.perf_counter() - t0) * 1000
    if p.returncode != 0 or len(p.stdout) != len(meta) * 124:
        raise RuntimeError(f"qemu-arm ({tag}) rc={p.returncode}")
    infos = [{"name": sn.name, "asm": sn.asm, "addr": syms[f"snip_{i}_s"] & ~1, "end_addr": syms[f"snip_{i}_e"] & ~1,
              "hex": raw[(syms[f"snip_{i}_s"] & ~1) - tb : (syms[f"snip_{i}_e"] & ~1) - tb].hex(),
              "max_insns": sn.max_insns, "check_mem": sn.kind == "mem"} for i, sn in enumerate(snips)]
    vecs = []
    for vi, (i, ir, ifl, im) in enumerate(meta):
        v = struct.unpack_from("<14II", p.stdout, vi * 124)
        rec: dict[str, object] = {"s": i, "ir": ir, "if": ifl, "or": list(v[:14]), "of": v[14] & NZCV_MASK, "fm": NZCV_MASK, "sfm": NZCV_MASK}
        if infos[i]["check_mem"]:
            rec["im"], rec["om"] = im.hex(), p.stdout[vi * 124 + 60 : vi * 124 + 124].hex()
        vecs.append(rec)
    return {"isa": tag, "lang_id": "ARM:LE:32:v8", "ctx": {"TMode": 1 if thumb else 0}, "regs": ARM_REGS,
            "flag_reg": "cpsr", "word_bits": 32, "mem_base": mb, "mem_size": MEM_SIZE,
            "stack_base": syms["guest_stack"], "stack_size": STACK_SIZE, "qemu_ms": round(dt, 2),
            "snippets": infos, "vectors": vecs}


RV64_REGS = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5",
]


def rv64_snippets() -> list[Snippet]:
    s: list[Snippet] = []
    def a(n: str, asm: str, k: str = "alu", mi: int = 8) -> None:
        s.append(Snippet(n, asm, 0, 0, k, mi))
    for op in ("add", "sub", "slt", "sltu", "xor", "or", "and", "addw", "subw", "mul", "mulh", "mulhsu", "mulhu", "mulw"):
        a(op, f"{op} a0, a1, a2")
    for op in ("sll", "srl", "sra", "sllw", "srlw", "sraw"):
        a(op, f"{op} a0, a1, a3", "shift")
    for op in ("div", "divu", "rem", "remu", "divw", "divuw", "remw", "remuw"):
        a(op, f"{op} a0, a1, a2", "div")
    for n, asm in [
        ("addi", "addi a0, a1, -123"), ("addiw", "addiw a0, a1, 0x7ff"), ("slti", "slti a0, a1, -5"),
        ("sltiu", "sltiu a0, a1, 5"), ("xori", "xori a0, a1, -1"), ("ori", "ori a0, a1, 0x5a5"),
        ("andi", "andi a0, a1, 0x333"), ("slli_0", "slli a0, a1, 0"), ("slli_63", "slli a0, a1, 63"),
        ("srli_63", "srli a0, a1, 63"), ("srai_63", "srai a0, a1, 63"), ("slliw_31", "slliw a0, a1, 31"),
        ("srliw_31", "srliw a0, a1, 31"), ("sraiw_31", "sraiw a0, a1, 31"), ("lui", "lui a0, 0x80001"),
        ("auipc", "auipc a0, 2"), ("zero_addi", "addi x0, a1, 42"), ("zero_add", "add x0, a1, a2"),
        ("zero_lui", "lui x0, 0x12345"), ("c_addi", "c.addi a0, -7"), ("c_addiw", "c.addiw a0, 15"),
        ("c_li", "c.li a0, -13"), ("c_lui", "c.lui a0, 17"), ("c_srli", "c.srli a0, 5"),
        ("c_srai", "c.srai a0, 5"), ("c_andi", "c.andi a0, -5"), ("c_sub", "c.sub a0, a1"),
        ("c_xor", "c.xor a0, a1"), ("c_or", "c.or a0, a1"), ("c_and", "c.and a0, a1"),
        ("c_subw", "c.subw a0, a1"), ("c_addw", "c.addw a0, a1"), ("c_mv", "c.mv a0, a1"),
        ("c_add", "c.add a0, a1"), ("c_slli", "c.slli a0, 9"),
        ("c_beqz", "c.beqz a1, 1f; c.mv a0, a2; 1: c.addi a0, 1"),
        ("c_bnez", "c.bnez a1, 1f; c.mv a0, a2; 1: c.addi a0, 1"),
    ]:
        a(n, asm)
    for op in ("beq", "bne", "blt", "bge", "bltu", "bgeu"):
        a(op, f"{op} a1, a2, 1f; addi a0, a3, 0; 1: xori a0, a0, 0x55")
    for n, asm in [
        ("zero_ld", "ld x0, 0(s2)"), ("c_sd_ld", "c.sd a1, 8(s0); c.ld a0, 8(s0)"),
        ("c_sw_lw", "c.sw a1, 4(s0); c.lw a0, 4(s0)"), ("c_sdsp_ldsp", "c.sdsp a1, 16(sp); c.ldsp a0, 16(sp)"),
        ("c_addi16sp", "c.addi16sp sp, -32; c.addi16sp sp, 32"), ("c_addi4spn", "c.addi4spn a0, sp, 16"),
        ("sb_lb", "sb a1, 1(s2); lb a0, 1(s2)"), ("sb_lbu", "sb a1, 1(s2); lbu a0, 1(s2)"),
        ("sh_lh", "sh a1, 2(s2); lh a0, 2(s2)"), ("sh_lhu", "sh a1, 2(s2); lhu a0, 2(s2)"),
        ("sw_lw", "sw a1, 4(s2); lw a0, 4(s2)"), ("sw_lwu", "sw a1, 4(s2); lwu a0, 4(s2)"),
        ("sd_ld", "sd a1, 8(s2); ld a0, 8(s2)"), ("ld_unaligned", "ld a0, 3(s2); sd a0, 19(s2)"),
        ("lr_sc_d", "addi t0, s2, 8; lr.d a0, (t0); sc.d a3, a1, (t0); ld a2, (t0)"),
        ("amoswap_d", "addi t0, s2, 16; amoswap.d a0, a1, (t0)"), ("amoadd_d", "addi t0, s2, 16; amoadd.d a0, a1, (t0)"),
        ("amoxor_d", "addi t0, s2, 16; amoxor.d a0, a1, (t0)"), ("amoand_d", "addi t0, s2, 16; amoand.d a0, a1, (t0)"),
        ("amoor_d", "addi t0, s2, 16; amoor.d a0, a1, (t0)"), ("amomin_d", "addi t0, s2, 16; amomin.d a0, a1, (t0)"),
        ("amomax_d", "addi t0, s2, 16; amomax.d a0, a1, (t0)"), ("amominu_d", "addi t0, s2, 16; amominu.d a0, a1, (t0)"),
        ("amomaxu_d", "addi t0, s2, 16; amomaxu.d a0, a1, (t0)"), ("amoadd_w", "addi t0, s2, 24; amoadd.w a0, a1, (t0)"),
    ]:
        a(n, asm, "mem")
    return s


def gen_rv64(td: Path, nvec_base: int, seed: int) -> dict[str, object]:
    snips = rv64_snippets()
    rng = random.Random(seed)
    ls = [
        ".option arch, rv64imac", ".text", ".global __text_start", "__text_start:", ".global _start", "_start:",
        "  la x31, state_base", ".Lloop:", "  li s1, 0",
        ".Lr:", "  li a7, 63; li a0, 0; add a1, x31, s1; li a2, 320; sub a2, a2, s1; ecall",
        "  blez a0, .Ld; add s1, s1, a0; li t0, 320; bltu s1, t0, .Lr",
        "  addi t1, x31, 256; li t2, 0x1000; add t2, x31, t2; li t3, 8",
        "1: ld t0, 0(t1); sd t0, 0(t2); addi t1, t1, 8; addi t2, t2, 8; addi t3, t3, -1; bnez t3, 1b",
        "  lwu t0, 0(x31); slli t0, t0, 3; la t1, snip_table; add t1, t1, t0; ld t0, 0(t1); sd t0, 768(x31)",
    ]
    ls += [f"  ld x{i}, {8+i*8}(x31)" for i in range(1, 30)] + ["  ld x30, 768(x31); jr x30", ".global __after", "__after:", "  sd x0, 320(x31)"]
    ls += [f"  sd x{i}, {320+i*8}(x31)" for i in range(1, 31)]
    ls += [
        "  li t1, 0x1000; add t1, x31, t1; addi t2, x31, 568; li t3, 8",
        "1: ld t0, 0(t1); sd t0, 0(t2); addi t1, t1, 8; addi t2, t2, 8; addi t3, t3, -1; bnez t3, 1b; li s1, 0",
        ".Lw:", "  li a7, 64; li a0, 1; addi a1, x31, 320; add a1, a1, s1; li a2, 312; sub a2, a2, s1; ecall",
        "  blez a0, .Ld; add s1, s1, a0; li t0, 312; bltu s1, t0, .Lw; j .Lloop",
        ".Ld:", "  li a7, 93; li a0, 0; ecall", ".p2align 4",
    ]
    for i, sn in enumerate(snips):
        ls += [f".global snip_{i}_s", f"snip_{i}_s:", f"  {sn.asm}", f".global snip_{i}_e", f"snip_{i}_e:", "  j __after", ".p2align 4"]
    ls += [".section .rodata", ".p2align 3", "snip_table:"] + [f"  .quad snip_{i}_s" for i in range(len(snips))]
    ls += [".section .bss", ".p2align 12", ".global state_base", "state_base: .space 0x1000",
           ".global scratch_mem", "scratch_mem: .space 0x1000", ".global guest_stack", "guest_stack: .space 0x1000"]
    ap, ep = td / "rv64.S", td / "rv64.elf"
    ap.write_text("\n".join(ls) + "\n")
    run_cmd(["riscv64-linux-gnu-gcc", "-nostdlib", "-static", "-no-pie", "-march=rv64imac", "-mabi=lp64",
             "-Wl,--build-id=none", "-Wl,-Ttext=0x10100", "-Wl,-Tbss=0x20000", str(ap), "-o", str(ep)])
    syms, tb, raw = parse_syms_text(ep, "riscv64-linux-gnu-nm", "riscv64-linux-gnu-objcopy")
    mb, st = syms["scratch_mem"], syms["guest_stack"] + 0x800
    div_pairs = [(0, 0), (1, 0), (0xFFFF_FFFF_FFFF_FFFF, 0), (0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF),
                 (0x8000_0000, 0xFFFF_FFFF), (0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_FFFF_FFFF), (0x7FFF_FFFF_FFFF_FFFF, 1)]
    chunks, meta = [], []
    for i, sn in enumerate(snips):
        a0 = syms[f"snip_{i}_s"]
        nv = nvec_base if sn.kind != "shift" else max(nvec_base, len(SHIFTS))
        for vi in range(nv):
            regs = [(EDGE64[(vi + r) % len(EDGE64)] if rng.random() < 0.7 else rng.getrandbits(64)) for r in range(31)]
            regs[0], regs[2], regs[8], regs[18], regs[30] = 0, st, mb, mb, a0
            if sn.kind == "shift":
                regs[13] = SHIFTS[vi % len(SHIFTS)]
            elif sn.kind == "div" and vi < len(div_pairs):
                regs[11], regs[12] = div_pairs[vi]
            mem = bytes(rng.getrandbits(8) for _ in range(MEM_SIZE))
            chunks.append(struct.pack("<II31Q", i, 0, *regs) + mem)
            meta.append((i, regs, mem))
    t0 = time.perf_counter()
    p = subprocess.run(["qemu-riscv64", str(ep)], input=b"".join(chunks), capture_output=True, check=False)
    dt = (time.perf_counter() - t0) * 1000
    if p.returncode != 0 or len(p.stdout) != len(meta) * 312:
        raise RuntimeError(f"qemu-riscv64 rc={p.returncode}")
    infos = [{"name": sn.name, "asm": sn.asm, "addr": syms[f"snip_{i}_s"], "end_addr": syms[f"snip_{i}_e"],
              "hex": raw[syms[f"snip_{i}_s"] - tb : syms[f"snip_{i}_e"] - tb].hex(),
              "max_insns": sn.max_insns, "check_mem": sn.kind == "mem"} for i, sn in enumerate(snips)]
    vecs = []
    for vi, (i, ir, im) in enumerate(meta):
        v = struct.unpack_from("<31Q", p.stdout, vi * 312)
        rec: dict[str, object] = {"s": i, "ir": ir, "if": 0, "or": list(v), "of": 0, "fm": 0, "sfm": 0}
        if infos[i]["check_mem"]:
            rec["im"], rec["om"] = im.hex(), p.stdout[vi * 312 + 248 : vi * 312 + 312].hex()
        vecs.append(rec)
    return {"isa": "riscv64", "lang_id": "RISCV:LE:64:default", "ctx": {}, "regs": RV64_REGS, "flag_reg": None,
            "word_bits": 64, "mem_base": mb, "mem_size": MEM_SIZE, "stack_base": syms["guest_stack"],
            "stack_size": STACK_SIZE, "qemu_ms": round(dt, 2), "snippets": infos, "vectors": vecs}


RUST_RUNNER = r"""
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct OracleFile {
    isa: String, lang_id: String, ctx: BTreeMap<String, u64>, regs: Vec<String>,
    flag_reg: Option<String>, word_bits: u32, mem_base: u64, mem_size: usize,
    stack_base: u64, stack_size: usize, snippets: Vec<Snip>, vectors: Vec<VecRec>,
}
#[derive(Deserialize)]
struct Snip { name: String, asm: String, addr: u64, end_addr: u64, hex: String, max_insns: u64, check_mem: bool }
#[derive(Deserialize)]
struct VecRec {
    s: usize, ir: Vec<u64>, #[serde(rename = "if")] ifl: u64, or: Vec<u64>, of: u64,
    fm: u64, sfm: u64, im: Option<String>, om: Option<String>,
}
#[derive(Serialize)]
struct Diff { snippet: String, hex: String, vec_idx: usize, lane: String, detail: String }
#[derive(Serialize)]
struct Summary {
    isa: String, snippets: usize, vectors: usize, qemu_fail: usize, af_only: usize,
    t1_fail: usize, t2_fail: usize, t1_comp: u64, t2_comp: u64, t1_insns: u64, t2_insns: u64,
    elapsed_ms: f64, samples: Vec<Diff>, rwx: Vec<String>,
}

fn dhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    (0..b.len()).step_by(2).map(|i| (((b[i] as char).to_digit(16).unwrap() << 4) | (b[i+1] as char).to_digit(16).unwrap()) as u8).collect()
}
fn ehex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

fn load_isa(sleigh: &Path, cache: &Path, lang: &str) -> Arc<CompiledIsa> {
    let comp = if lang.starts_with("x86:") || lang.starts_with("RISCV:") { Some("gcc") } else { Some("default") };
    Arc::new(LanguageRegistry::load_or_refresh_cached(sleigh, cache, lang, comp).expect("load isa"))
}

fn set_flags(emu: &mut Emulator, isa: &str, f: u64) {
    match isa {
        "x86_64" => {
            for (n, s) in [("CF",0),("PF",2),("AF",4),("ZF",6),("SF",7),("DF",10),("OF",11)] { let _ = emu.set_reg(n, u128::from((f>>s)&1)); }
            let _ = emu.set_reg("rflags", u128::from(f));
        }
        "aarch64" | "arm32" | "thumb2" => {
            for (n, s) in [("NG",31),("ZR",30),("CY",29),("OV",28)] { let _ = emu.set_reg(n, u128::from((f>>s)&1)); }
        }
        _ => {}
    }
}
fn get_flags(emu: &Emulator, isa: &str) -> u64 {
    let bit = |n: &str, s: u32| if emu.get_reg(n).unwrap_or(0) != 0 { 1u64 << s } else { 0 };
    match isa {
        "x86_64" => bit("CF",0)|bit("PF",2)|bit("AF",4)|bit("ZF",6)|bit("SF",7)|bit("DF",10)|bit("OF",11),
        "aarch64" | "arm32" | "thumb2" => bit("NG",31)|bit("ZR",30)|bit("CY",29)|bit("OV",28),
        _ => 0,
    }
}

fn jcfg(t1: bool, t2: bool) -> JitConfig {
    let mut c = JitConfig::default();
    c.enable_t1 = t1; c.enable_t2 = t2; c.enable_chaining = true;
    c.arena_bytes = 64 * 1024 * 1024; c.slab_bytes = 256 * 1024;
    c.policy = TierPolicy::Deterministic {
        t1_threshold: if t1 { 0 } else { u64::MAX },
        t2_threshold: if t2 { 0 } else { u64::MAX },
    };
    c
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let sleigh = PathBuf::from(&a[1]);
    let cache = PathBuf::from(&a[2]);
    let tier0_only = a[3] == "1";
    let strict_af = a[4] == "1";
    let out_json = PathBuf::from(&a[5]);
    let mut summaries = Vec::new();
    for p in &a[6..] {
        let data: OracleFile = serde_json::from_str(&fs::read_to_string(p).unwrap()).unwrap();
        let isa = load_isa(&sleigh, &cache, &data.lang_id);
        let mk = || {
            let mut e = Emulator::from_compiled_isa(Arc::clone(&isa));
            let sp = e.isa_info().default_space;
            let lo = data.snippets.iter().map(|s| s.addr).min().unwrap() & !0xfff;
            let hi = (data.snippets.iter().map(|s| s.end_addr).max().unwrap() + 0x1fff) & !0xfff;
            e.mmu_mut().map_range(Address::new(sp, lo), hi - lo, PagePerm::RWX | PagePerm::INIT).unwrap();
            for sn in &data.snippets { e.mmu_mut().write_bytes_raw(Address::new(sp, sn.addr), &dhex(&sn.hex), true).unwrap(); }
            e.mmu_mut().map_range(Address::new(sp, data.mem_base & !0xfff), 0x2000, PagePerm::RW | PagePerm::INIT).unwrap();
            e.mmu_mut().map_range(Address::new(sp, data.stack_base), data.stack_size as u64, PagePerm::RW | PagePerm::INIT).unwrap();
            e
        };
        let mut e0 = mk();
        let mut e1 = if !tier0_only { Some(mk()) } else { None };
        let mut e2 = if !tier0_only { Some(mk()) } else { None };
        let mut j1 = if !tier0_only { Some(JitEngine::new(jcfg(true, false)).unwrap()) } else { None };
        let mut j2 = if !tier0_only { Some(JitEngine::new(jcfg(false, true)).unwrap()) } else { None };
        let sp = e0.isa_info().default_space;
        let mut bctx = e0.isa_info().default_context;
        for (k, v) in &data.ctx { e0.isa_info().set_context_field(&mut bctx, k, *v).unwrap(); }
        let thumb = data.ctx.get("TMode").copied().unwrap_or(0) != 0;
        let wmask = if data.word_bits == 32 { 0xffff_ffffu64 } else { u64::MAX };
        let zstk = vec![0u8; 512];
        let (mut m0, mut m1, mut m2) = (vec![0u8; data.mem_size], vec![0u8; data.mem_size], vec![0u8; data.mem_size]);
        let mut cur_bp: Option<Address> = None;
        let (mut qf, mut af, mut t1f, mut t2f) = (0, 0, 0, 0);
        let mut samples = Vec::new();
        let t0 = Instant::now();
        for (vi, v) in data.vectors.iter().enumerate() {
            let sn = &data.snippets[v.s];
            let im = if sn.check_mem { v.im.as_deref().map(dhex) } else { None };
            let end = Address::new(sp, sn.end_addr);
            let setup = |e: &mut Emulator| {
                let _ = e.mmu_mut().write_bytes_raw(Address::new(sp, data.stack_base + 0x700), &zstk, true);
                if let Some(ref b) = im { let _ = e.mmu_mut().write_bytes_raw(Address::new(sp, data.mem_base), b, true); }
                e.cpu_mut().exclusive.clear(); e.cpu_mut().halted = false;
                e.set_context(bctx);
                for (ri, rn) in data.regs.iter().enumerate() { e.set_reg(rn, u128::from(v.ir[ri])).unwrap(); }
                if thumb { let _ = e.set_reg("TB", 1); } else if data.isa == "arm32" { let _ = e.set_reg("TB", 0); }
                set_flags(e, &data.isa, v.ifl);
                e.set_pc(Address::new(sp, sn.addr));
                if let Some(prev) = cur_bp { e.remove_breakpoint(prev); }
                e.add_breakpoint(end);
            };
            setup(&mut e0);
            if let Some(ref mut e) = e1 { setup(e); }
            if let Some(ref mut e) = e2 { setup(e); }
            cur_bp = Some(end);
            let bud = sn.max_insns.max(16);
            let ic0b = e0.icount(); let ex0 = e0.run(bud); let ic0 = e0.icount() - ic0b;
            if sn.check_mem { let _ = e0.mmu().read_bytes_ro(Address::new(sp, data.mem_base), &mut m0); }

            // Check T0 vs QEMU
            let mut qd = Vec::new();
            if !matches!(ex0, EmuExit::Breakpoint(x) if x == end) {
                qd.push(format!("exit={ex0}"));
            } else {
                for (ri, rn) in data.regs.iter().enumerate() {
                    let g = (e0.get_reg(rn).unwrap_or(0) as u64) & wmask;
                    let w = v.or[ri] & wmask;
                    if g != w { qd.push(format!("{rn}: want={w:#x} got={g:#x}")); }
                }
                if data.flag_reg.is_some() {
                    let gf = get_flags(&e0, &data.isa);
                    let mask = if strict_af { v.sfm } else { v.fm };
                    if (gf & mask) != (v.of & mask) { qd.push(format!("flags({mask:#x}): want={:#x} got={:#x}", v.of & mask, gf & mask)); }
                    else if (gf & v.sfm) != (v.of & v.sfm) { af += 1; }
                }
                if sn.check_mem {
                    if let Some(ref omh) = v.om {
                        if ehex(&m0) != *omh { qd.push("mem mismatch".into()); }
                    }
                }
            }
            if !qd.is_empty() {
                qf += 1;
                if samples.len() < 40 { samples.push(Diff { snippet: sn.name.clone(), hex: sn.hex.clone(), vec_idx: vi, lane: "T0vsQEMU".into(), detail: qd.join("; ") }); }
            }

            // Check T1 & T2 vs T0
            for (lane, emu_opt, eng_opt, mbuf, fc) in [
                ("T1vsT0", &mut e1, &mut j1, &mut m1, &mut t1f),
                ("T2vsT0", &mut e2, &mut j2, &mut m2, &mut t2f),
            ] {
                let (Some(e), Some(j)) = (emu_opt.as_mut(), eng_opt.as_mut()) else { continue };
                let icb = e.icount(); let ex = j.run(e, bud).unwrap(); let ic = e.icount() - icb;
                if sn.check_mem { let _ = e.mmu().read_bytes_ro(Address::new(sp, data.mem_base), mbuf); }
                let mut d = Vec::new();
                if format!("{ex}") != format!("{ex0}") { d.push(format!("exit T0={ex0} got={ex}")); }
                if ic != ic0 { d.push(format!("ic T0={ic0} got={ic}")); }
                if e.pc() != e0.pc() { d.push(format!("pc T0={:#x} got={:#x}", e0.pc().offset, e.pc().offset)); }
                if e.context() != e0.context() { d.push(format!("ctx T0={:?} got={:?}", e0.context(), e.context())); }
                for rn in &data.regs {
                    let g0 = (e0.get_reg(rn).unwrap_or(0) as u64) & wmask;
                    let gt = (e.get_reg(rn).unwrap_or(0) as u64) & wmask;
                    if g0 != gt { d.push(format!("{rn} T0={g0:#x} got={gt:#x}")); }
                }
                if data.flag_reg.is_some() && get_flags(e, &data.isa) != get_flags(&e0, &data.isa) {
                    d.push(format!("flags T0={:#x} got={:#x}", get_flags(&e0, &data.isa), get_flags(e, &data.isa)));
                }
                if sn.check_mem && *mbuf != m0 { d.push("mem mismatch".into()); }
                if !d.is_empty() {
                    *fc += 1;
                    if samples.len() < 40 { samples.push(Diff { snippet: sn.name.clone(), hex: sn.hex.clone(), vec_idx: vi, lane: lane.into(), detail: d.join("; ") }); }
                }
            }
        }
        let (t1c, t1i) = j1.as_ref().map_or((0, 0), |j| (j.stats().tier1_compiles, j.stats().tier1_insns));
        let (t2c, t2i) = j2.as_ref().map_or((0, 0), |j| (j.stats().tier2_compiles, j.stats().tier2_insns));
        summaries.push(Summary {
            isa: data.isa, snippets: data.snippets.len(), vectors: data.vectors.len(),
            qemu_fail: qf, af_only: af, t1_fail: t1f, t2_fail: t2f,
            t1_comp: t1c, t2_comp: t2c, t1_insns: t1i, t2_insns: t2i,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, samples, rwx: check_no_rwx(),
        });
        let _ = &data.snippets[0].asm;
    }
    fs::write(out_json, serde_json::to_string_pretty(&summaries).unwrap()).unwrap();
}
"""


def resolve_sleigh_dir(_repo: Path, explicit: Path | None) -> Path:
    if explicit:
        return explicit.resolve()
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        env_dir = os.environ.get(key)
        if env_dir:
            return Path(env_dir).resolve()
    raise SystemExit("[t2_qemu_parity] error: set --sleigh-dir or GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR")


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="4-ISA 4-way differential parity oracle (T0==T1==T2==QEMU).")
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--vectors", type=int, default=16, help="Vectors per instruction snippet.")
    ap.add_argument("--seed", type=int, default=0x2026_02B0)
    ap.add_argument("--isas", nargs="+", default=["x86_64", "aarch64", "arm32", "thumb2", "riscv64"])
    ap.add_argument("--tier0-only", action="store_true")
    ap.add_argument("--strict-af", action="store_true", help="Also require x86 AF parity (D-34).")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    sleigh_dir = resolve_sleigh_dir(repo, args.sleigh_dir)
    req_tools = {
        "x86_64": ("gcc", "qemu-x86_64"),
        "aarch64": ("aarch64-linux-gnu-gcc", "qemu-aarch64"),
        "arm32": ("arm-linux-gnueabihf-gcc", "qemu-arm"),
        "thumb2": ("arm-linux-gnueabihf-gcc", "qemu-arm"),
        "riscv64": ("riscv64-linux-gnu-gcc", "qemu-riscv64"),
    }
    for isa in args.isas:
        for t in req_tools[isa]:
            if not shutil.which(t):
                print(f"[t2_qemu_parity] error: missing required tool `{t}` for {isa}", file=sys.stderr)
                return 2

    with tempfile.TemporaryDirectory(prefix="gndli-t2-parity-") as td:
        tdp = Path(td)
        gens = {
            "x86_64": lambda: gen_x86(tdp, args.vectors, args.seed + 1),
            "aarch64": lambda: gen_a64(tdp, args.vectors, args.seed + 2),
            "arm32": lambda: gen_arm(tdp, False, args.vectors, args.seed + 3),
            "thumb2": lambda: gen_arm(tdp, True, args.vectors, args.seed + 4),
            "riscv64": lambda: gen_rv64(tdp, args.vectors, args.seed + 5),
        }
        oracle_paths: list[Path] = []
        for isa in args.isas:
            d = gens[isa]()
            op = tdp / f"oracle_{isa}.json"
            op.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
            oracle_paths.append(op)
            print(f"[oracle] {isa:<8}: {len(d['snippets']):>3} snippets, {len(d['vectors']):>4} vecs (qemu {d['qemu_ms']} ms)")  # type: ignore[arg-type]

        crate = tdp / "runner"
        (crate / "src").mkdir(parents=True)
        lock_src = repo / "Cargo.lock"
        if lock_src.is_file():
            shutil.copy2(lock_src, crate / "Cargo.lock")
        jit_dep = (
            f'gndli-jit = {{ path = "{(repo / "crates/gndli-jit").as_posix()}", default-features = false }}'
            if args.tier0_only
            else f'gndli-jit = {{ path = "{(repo / "crates/gndli-jit").as_posix()}" }}'
        )
        (crate / "Cargo.toml").write_text(f"""[package]
name = "gndli-t2-parity-runner"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
gndli-core = {{ path = "{(repo / 'crates/gndli-core').as_posix()}" }}
gndli-sleigh = {{ path = "{(repo / 'crates/gndli-sleigh').as_posix()}" }}
gndli-emu = {{ path = "{(repo / 'crates/gndli-emu').as_posix()}" }}
{jit_dep}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
[patch.crates-io]
wazabin-sleigh = {{ path = "{(repo / 'third_party/wazabin-sleigh').as_posix()}" }}
uluru = {{ path = "{(repo / 'third_party/uluru-mit').as_posix()}" }}
""", encoding="utf-8")
        (crate / "src" / "main.rs").write_text(RUST_RUNNER, encoding="utf-8")
        target_dir = args.target_dir or (
            Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else tdp / "target"
        )
        cache_dir = args.isa_cache_dir or (tdp / "isa_cache")
        out_json = tdp / "report.json"
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        run_args = ["cargo", "run", "--release", "--quiet", "--manifest-path", str(crate / "Cargo.toml"),
                    "--", str(sleigh_dir), str(cache_dir), "1" if args.tier0_only else "0",
                    "1" if args.strict_af else "0", str(out_json), *[str(p) for p in oracle_paths]]
        if lock_src.is_file():
            run_args.insert(3, "--offline")
        subprocess.run(run_args, env=env, check=True)
        summaries = json.loads(out_json.read_text(encoding="utf-8"))
        tot_v = tot_q = tot_1 = tot_2 = 0
        rwx_bad = False
        print("\n=== T2 4-Way Parity (Tier-0 == Tier-1 == Tier-2 == QEMU TCG) ===")
        for s in summaries:
            tot_v += s["vectors"]; tot_q += s["qemu_fail"]; tot_1 += s["t1_fail"]; tot_2 += s["t2_fail"]
            if s["rwx"]:
                rwx_bad = True
            print(
                f"  {s['isa']:<8}: {s['vectors']-s['qemu_fail']:>4}/{s['vectors']:>4} vs QEMU "
                f"(fail={s['qemu_fail']}, af_only={s['af_only']}) | "
                f"T1_diff={s['t1_fail']} (c={s['t1_comp']}, i={s['t1_insns']}) | "
                f"T2_diff={s['t2_fail']} (c={s['t2_comp']}, i={s['t2_insns']}) | {s['elapsed_ms']:.1f} ms"
            )
            for m in s["samples"][:10]:
                print(f"    [{m['lane']}] {m['snippet']} ({m['hex']}) #{m['vec_idx']}: {m['detail']}")
        print(f"TOTAL: {tot_v - tot_q}/{tot_v} vs QEMU | T1_diff={tot_1} | T2_diff={tot_2} | rwx_bad={rwx_bad}")
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        return 0 if (tot_q == 0 and tot_1 == 0 and tot_2 == 0 and not rwx_bad) else 1


if __name__ == "__main__":
    raise SystemExit(main())
