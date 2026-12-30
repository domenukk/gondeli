# SPDX-License-Identifier: MIT OR Apache-2.0
"""Cross-architecture and `-march=x86-64-v3` Linux-user regression tests (Tier-0 & JIT)."""

from __future__ import annotations

import json, math, os, re, shutil, struct, subprocess, sys, tempfile, unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import gndli  # noqa: E402
from gndli import Emulator, GndliError, check_no_rwx  # noqa: E402

EXPECTED_EXIT, ARG_TOKEN, ENV_TAG = 42, "gondeli-ci", "cross-v3"
MAX_INSNS_STATIC, MAX_INSNS_DYNAMIC = 50_000_000, 200_000_000
ELF_MAGIC, PT_LOAD, PT_INTERP, PIE_LOAD_BIAS = b"\x7fELF", 1, 3, 0x0040_0000
HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")

_WORKLOAD_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__)
#  if !defined(__AVX2__) || !defined(__BMI2__)
#    error "expected -march=x86-64-v3 (__AVX2__ and __BMI2__)"
#  endif
#  include <immintrin.h>
#endif
__attribute__((noinline))
static uint32_t vec_sum(const uint32_t *a, const uint32_t *b, uint32_t *out, size_t n) {
    uint32_t acc = 0;
#if defined(__AVX2__)
    __m256i vacc = _mm256_setzero_si256(), mask = _mm256_set1_epi32(0x5a5a3c3c), mul3 = _mm256_set1_epi32(3);
    for (size_t i = 0; i < n; i += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i m = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_add_epi32(va, vb), mask), mul3);
        _mm256_storeu_si256((__m256i *)(out + i), m);
        vacc = _mm256_add_epi32(vacc, m);
    }
    uint32_t lanes[8];
    _mm256_storeu_si256((__m256i *)lanes, vacc);
    for (size_t i = 0; i < 8; ++i) acc += lanes[i];
#else
    for (size_t i = 0; i < n; ++i) { out[i] = ((a[i] + b[i]) ^ 0x5a5a3c3cu) * 3u; acc += out[i]; }
#endif
    return acc;
}
__attribute__((noinline))
static uint32_t extra_mix(uint32_t seed, const uint32_t *out) {
#if defined(__AVX2__) && defined(__BMI2__)
    __m256i v0 = _mm256_loadu_si256((const __m256i *)out), v1 = _mm256_loadu_si256((const __m256i *)(out + 8));
    uint32_t msk = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_unpacklo_epi64(v0, v1), v0));
    unsigned long long hi = 0, lo = _mulx_u64((unsigned long long)seed, 0x9e3779b97f4a7c15ULL, &hi);
    return _bzhi_u32(seed, 20) ^ msk ^ (uint32_t)lo ^ (uint32_t)hi ^ (seed >> (out[1] & 7u)) ^ _rotr(seed, 5);
#else
    (void)out; return seed;
#endif
}
static uint64_t f64_bits(double v) { uint64_t u = 0; memcpy(&u, &v, 8); return u; }
__attribute__((noinline))
static uint64_t fp_libm_hash(double x, double y) {
    double (*volatile p_sq)(double) = sqrt;
    double (*volatile p_sn)(double) = sin;
    double (*volatile p_cs)(double) = cos;
    double r = p_sq(x), t = p_sn(x) + p_cs(x), fm = 0.0;
#if defined(__x86_64__)
    double (*volatile p_fl)(double) = floor;
    double (*volatile p_ce)(double) = ceil;
    double (*volatile p_tr)(double) = trunc;
    double (*volatile p_ri)(double) = rint;
    double (*volatile p_fm)(double, double, double) = fma;
    r += p_fl(y) + p_ce(y) + p_tr(y) + p_ri(y);
    volatile double ep = 1.0 + 0x1p-52, em = 1.0 - 0x1p-52;
    fm = p_fm(ep, em, -1.0);
#else
    (void)y;
#endif
    uint64_t h = f64_bits(r) ^ (f64_bits(t) * 0x9e3779b97f4a7c15ULL) ^ f64_bits(fm);
#if defined(__AVX2__) && defined(__FMA__)
    volatile double va[4] = {25.0, 16.0, 4.0, 9.0}, vb[4] = {5.0, 4.0, 2.0, 2.0};
    volatile double tbl[4] = {1.25, 2.5, 3.75, 5.0};
    volatile int32_t vidx[4] = {2, 1, 3, 0};
    __m256d a = _mm256_loadu_pd((const double *)va), b = _mm256_loadu_pd((const double *)vb);
    __m256d q = _mm256_sqrt_pd(a);
    __m256d d = _mm256_div_pd(_mm256_sub_pd(a, b), b);
    __m256d f = _mm256_fmadd_pd(q, b, d);
    __m128i idx = _mm_loadu_si128((const __m128i *)vidx);
    __m256d g = _mm256_i32gather_pd((const double *)tbl, idx, 8);
    __m256d m = _mm256_max_pd(f, g);
    __m256d c = _mm256_cmp_pd(q, b, _CMP_GT_OQ);
    __m256d rd = _mm256_round_pd(m, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 ps = _mm256_cvtpd_ps(_mm256_add_pd(rd, _mm256_and_pd(c, g)));
    float out_f[4];
    _mm_storeu_ps(out_f, ps);
    for (int i = 0; i < 4; ++i) { uint32_t u = 0; memcpy(&u, &out_f[i], 4); h = (h * 1315423911ULL) ^ u; }
#endif
    return h;
}
int main(int argc, char **argv, char **envp) {
    const size_t n = 64;
    uint32_t *a = malloc(n * 4), *b = malloc(n * 4), *c = calloc(n, 4);
    if (!a || !b || !c) return 99;
    volatile uint32_t base = 17u;
    volatile double fx = 1.25, fy = -2.75;
    for (size_t i = 0; i < n; ++i) { a[i] = (uint32_t)(i * 11u + base); b[i] = (uint32_t)(i * 23u + 5u); }
    uint32_t sum = vec_sum(a, b, c, n), chk = c[0] ^ c[n - 1], mix = extra_mix(sum, c);
    uint64_t fph = fp_libm_hash(fx, fy);
    free(a); free(b); free(c);
    const char *tag = getenv("GONDELI_CI_TAG");
    int env_n = 0; for (char **e = envp; e && *e; ++e) env_n++;
    char buf[192];
    int len = snprintf(buf, sizeof(buf), "argc=%d arg1=%s tag=%s env=%d sum=%08x chk=%08x mix=%08x fp=%016llx",
                       argc, argc > 1 ? argv[1] : "-", tag ? tag : "-", env_n, sum, chk, mix, (unsigned long long)fph);
    if (len <= 0 || (size_t)len >= sizeof(buf)) return 98;
    printf("%s\n", buf);
    return 42;
}
"""


@dataclass(frozen=True)
class ArchSpec:
    name: str
    emu_arch: str
    cc_names: tuple[str, ...]
    cflags: tuple[str, ...]
    e_machine: int
    regs: tuple[tuple[str, ...], ...]
    host_lib_dirs: tuple[str, ...]
    guest_libc_dirs: tuple[str, ...]
    use_v3_mix: bool = False


ARCH_SPECS: dict[str, ArchSpec] = {
    "x86_64_v3": ArchSpec(
        "x86_64_v3", "x86_64", ("gcc", "cc"), ("-O2", "-march=x86-64-v3"), 62,
        (("RAX",), ("RBX",), ("RCX",), ("RDX",), ("RSI",), ("RDI",), ("RSP",), ("RBP",), ("R8",), ("R9",), ("R10",), ("R11",)),
        ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64"),
        ("lib/x86_64-linux-gnu", "usr/lib/x86_64-linux-gnu", "lib64", "lib"), True,
    ),
    "aarch64": ArchSpec(
        "aarch64", "aarch64", ("aarch64-linux-gnu-gcc",), ("-O2",), 183,
        (("x0", "X0"), ("x1", "X1"), ("x2", "X2"), ("x3", "X3"), ("x4", "X4"), ("x5", "X5"), ("x8", "X8"), ("x29", "X29"), ("x30", "X30"), ("sp", "SP")),
        ("/usr/aarch64-linux-gnu/lib", "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu"),
        ("lib", "lib/aarch64-linux-gnu", "usr/lib/aarch64-linux-gnu", "usr/aarch64-linux-gnu/lib", "usr/lib"),
    ),
    "riscv64": ArchSpec(
        "riscv64", "riscv64", ("riscv64-linux-gnu-gcc",), ("-O2",), 243,
        (("a0", "x10"), ("a1", "x11"), ("a2", "x12"), ("a3", "x13"), ("a4", "x14"), ("a5", "x15"), ("a7", "x17"), ("ra", "x1"), ("sp", "x2"), ("tp", "x4")),
        ("/usr/riscv64-linux-gnu/lib", "/lib/riscv64-linux-gnu", "/usr/lib/riscv64-linux-gnu"),
        ("lib", "lib64", "lib64/lp64d", "lib/riscv64-linux-gnu", "usr/lib/riscv64-linux-gnu", "usr/riscv64-linux-gnu/lib", "usr/lib"),
    ),
}


def _require_cross_cc() -> bool:
    return os.environ.get("GONDELI_REQUIRE_CROSS_CC", "").strip().lower() in ("1", "true", "yes", "on")


def _sleigh_dir() -> Path | str:
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key, "").strip()
        if raw and Path(raw).is_dir():
            return Path(raw)
    return ""


def _f64_bits(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def _expected_stdout(use_v3_mix: bool) -> str:
    out = [(((i * 11 + 17) + (i * 23 + 5)) ^ 0x5A5A3C3C) * 3 & 0xFFFFFFFF for i in range(64)]
    total, chk = sum(out) & 0xFFFFFFFF, out[0] ^ out[-1]
    mix = total
    x, y = 1.25, -2.75
    r, t, fm = math.sqrt(x), math.sin(x) + math.cos(x), 0.0
    if use_v3_mix:
        r += math.floor(y) + math.ceil(y) + math.trunc(y) + round(y)
        fm = -(2.0**-104)  # exact fma(1 + 2^-52, 1 - 2^-52, -1) = -2^-104
    mask64 = 0xFFFFFFFFFFFFFFFF
    fph = (_f64_bits(r) ^ ((_f64_bits(t) * 0x9E3779B97F4A7C15) & mask64) ^ _f64_bits(fm)) & mask64
    if use_v3_mix:
        v0 = out[:8]
        up = [out[0], out[1], out[8], out[9], out[4], out[5], out[12], out[13]]
        msk = sum((0xF << (4 * i)) for i in range(8) if up[i] == v0[i])
        prod = total * 0x9E3779B97F4A7C15
        rotr5 = ((total >> 5) | (total << 27)) & 0xFFFFFFFF
        mix = ((total & 0xFFFFF) ^ msk ^ (prod & 0xFFFFFFFF) ^ ((prod >> 64) & 0xFFFFFFFF) ^ (total >> (out[1] & 7)) ^ rotr5) & 0xFFFFFFFF
        a_v, b_v, idx_v, tbl = [25.0, 16.0, 4.0, 9.0], [5.0, 4.0, 2.0, 2.0], [2, 1, 3, 0], [1.25, 2.5, 3.75, 5.0]
        for i in range(4):
            q = math.sqrt(a_v[i])
            f = q * b_v[i] + (a_v[i] - b_v[i]) / b_v[i]
            g = tbl[idx_v[i]]
            val = float(round(max(f, g))) + (g if q > b_v[i] else 0.0)
            u = struct.unpack("<I", struct.pack("<f", val))[0]
            fph = ((fph * 1315423911) ^ u) & mask64
    return f"argc=2 arg1={ARG_TOKEN} tag={ENV_TAG} env=1 sum={total:08x} chk={chk:08x} mix={mix:08x} fp={fph:016x}\n"


def _discover_cli() -> Path | None:
    if env_bin := os.environ.get("GNDLI_BIN", "").strip():
        p = Path(env_bin).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"GNDLI_BIN does not exist: {p}")
        return p
    cands: list[Path] = []
    if ffi := (os.environ.get("GNDLI_FFI_LIB", "").strip() or os.environ.get("GNDLI_LIB_PATH", "").strip()):
        cands.append(Path(ffi).expanduser().resolve().parent / "gndli")
    for base in filter(None, (os.environ.get("CARGO_TARGET_DIR", "").strip(), str(REPO_ROOT / "target"))):
        cands.extend([Path(base) / "debug" / "gndli", Path(base) / "release" / "gndli"])
    return next((c for c in cands if c.is_file() and os.access(c, os.X_OK)), (Path(w) if (w := shutil.which("gndli")) else None))


def _is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) == ELF_MAGIC
    except OSError:
        return False


def _parse_elf64_info(data: bytes) -> tuple[int, str | None, bool, list[tuple[int, int, int]]]:
    if len(data) < 64 or data[:4] != ELF_MAGIC or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64 image")
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    interp: str | None = None
    loads: list[tuple[int, int, int]] = []
    for i in range(e_phnum):
        p_type, _flags, p_off, p_vaddr, _paddr, p_filesz = struct.unpack_from("<IIQQQQ", data, e_phoff + i * e_phentsize)
        if p_type == PT_INTERP and interp is None:
            interp = data[p_off : p_off + p_filesz].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        elif p_type == PT_LOAD and p_filesz > 0:
            loads.append((p_vaddr, p_off, p_filesz))
    return e_machine, interp, e_type == 3, loads


def _find_runtime_file(cc: str, spec: ArchSpec, filename: str, extra: str | None = None) -> Path | None:
    probes = [Path(extra)] if extra else []
    for q in (filename, f"../lib/{filename}"):
        proc = subprocess.run([cc, f"-print-file-name={q}"], capture_output=True, text=True, check=False)
        out = proc.stdout.strip()
        if proc.returncode == 0 and out and out != q:
            probes.append(Path(out))
    probes.extend(Path(d) / filename for d in spec.host_lib_dirs)
    for p in probes:
        real = p.resolve() if p.exists() else None
        if real and real.is_file() and _is_elf(real):
            return real
    return None


def _stage_sysroot(sysroot: Path, cc: str, spec: ArchSpec, interp_guest: str) -> list[str]:
    interp_name = Path(interp_guest).name
    interp_host = _find_runtime_file(cc, spec, interp_name, interp_guest if spec.emu_arch == "x86_64" else None)
    libc_host = _find_runtime_file(cc, spec, "libc.so.6")
    if not interp_host or not libc_host:
        raise FileNotFoundError(f"missing runtime ELF for {spec.name}: interp={interp_host} libc={libc_host}")
    staged = [interp_guest]
    interp_dst = sysroot / interp_guest.lstrip("/")
    interp_dst.parent.mkdir(parents=True, exist_ok=True)
    if not interp_dst.exists():
        shutil.copyfile(interp_host, interp_dst)
    for lib_name in ("libc.so.6", "libm.so.6"):
        lib_host = libc_host if lib_name == "libc.so.6" else _find_runtime_file(cc, spec, lib_name)
        if not lib_host:
            raise FileNotFoundError(f"missing runtime ELF {lib_name} for {spec.name}")
        primary: Path | None = None
        for rel_dir in spec.guest_libc_dirs:
            dst = sysroot / rel_dir / lib_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                if primary is None:
                    shutil.copyfile(lib_host, dst)
                    primary = dst
                else:
                    os.link(primary, dst)
            staged.append(f"/{rel_dir}/{lib_name}")
    return staged


def _disasm_32(arch: str, raw: bytes, pc: int, sd: Path | str) -> str:
    try:
        insns = gndli.disasm_bytes(arch, raw, addr=pc, sleigh_dir=sd, count=4)
        return "; ".join(f"{ins.address:#x}: {ins.mnemonic} {ins.op_str}".strip() for ins in insns) or "<none>"
    except (GndliError, OSError, ValueError) as exc:
        return f"<disasm err: {exc}>"


def _read_regs(emu: Emulator, spec: ArchSpec) -> dict[str, str]:
    out: dict[str, str] = {}
    for aliases in spec.regs:
        for name in aliases:
            try:
                out[aliases[0]] = hex(emu.reg_read(name))
                break
            except (GndliError, ValueError):
                continue
        else:
            out[aliases[0]] = "<unavail>"
    return out


class TestCrossArchLinuxUser(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="gndli-cross-user-")
        cls._root = Path(cls._tmp.name)
        cls._cache = cls._root / "cache"
        cls._cache.mkdir()
        cls._src = cls._root / "workload.c"
        cls._src.write_text(_WORKLOAD_C, encoding="utf-8")
        cls._sd = _sleigh_dir()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _require_or_skip(self, reason: str) -> None:
        if _require_cross_cc():
            self.fail(f"{reason} (GONDELI_REQUIRE_CROSS_CC is set)")
        self.skipTest(reason)

    def _compile(self, spec: ArchSpec, static: bool) -> tuple[str, Path]:
        cc = next((shutil.which(n) for n in spec.cc_names if shutil.which(n)), None)
        if not cc:
            self._require_or_skip(f"compiler {spec.cc_names} not installed for {spec.name}")
        assert cc is not None
        out = self._root / f"workload_{spec.name}_{'static' if static else 'dyn'}.elf"
        if not out.is_file():
            cmd = [cc, *spec.cflags, *(["-static"] if static else []), str(self._src), "-lm", "-o", str(out)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                self._require_or_skip(f"{' '.join(cmd)} failed (rc={proc.returncode}): {proc.stderr.strip()}")
        try:
            mach, _interp, _pie, _loads = _parse_elf64_info(out.read_bytes())
        except ValueError as exc:
            self._require_or_skip(f"{out.name}: {exc}")
            raise
        if mach != spec.e_machine:
            self._require_or_skip(f"{out.name}: ELF e_machine={mach}, expected {spec.e_machine}")
        return cc, out

    def _run_static_once(self, spec: ArchSpec, elf_bytes: bytes, jit: bool) -> dict[str, Any]:
        with Emulator(spec.emu_arch, sleigh_dir=self._sd, cache_dir=self._cache) as emu:
            info = emu.load_elf(elf_bytes, argv=["workload", ARG_TOKEN], envp=[f"GONDELI_CI_TAG={ENV_TAG}"])
            emu.set_jit(jit)
            res, stdio, pc, raw = emu.run(MAX_INSNS_STATIC), emu.linux_stdio(), emu.pc, b""
            for n in (32, 16, 4):
                try:
                    raw = emu.mem_read(pc, n)
                    break
                except (GndliError, ValueError):
                    continue
            return {
                "jit": jit, "res": res, "stdio": stdio, "pc": pc, "bytes_hex": raw.hex(),
                "disasm": _disasm_32(spec.emu_arch, raw, pc, self._sd) if raw else "<unmapped>",
                "regs": _read_regs(emu, spec), "info": info, "jit_stats": emu.jit_stats() if jit else None,
            }

    def _check_static(self, key: str) -> None:
        spec = ARCH_SPECS[key]
        _cc, elf = self._compile(spec, static=True)
        elf_bytes, want_out = elf.read_bytes(), _expected_stdout(spec.use_v3_mix)
        t0 = self._run_static_once(spec, elf_bytes, jit=False)
        for run in (t0, self._run_static_once(spec, elf_bytes, jit=True)):
            ok = (run["res"].get("exit_code") == EXPECTED_EXIT and run["stdio"].get("exit_code") == EXPECTED_EXIT
                  and run["stdio"].get("stdout") == want_out and run["stdio"].get("stderr") == "")
            if not ok:
                t0_cmp = {"res": t0["res"], "pc": hex(t0["pc"]), "stdout": t0["stdio"].get("stdout"), "stderr": t0["stdio"].get("stderr")} if run["jit"] else "self"
                self.fail(
                    f"[{spec.name} static jit={run['jit']}] mismatch (want rc={EXPECTED_EXIT} stdout={want_out!r})\n"
                    f"  exit={run['res']!r} pc={run['pc']:#x} bytes32={run['bytes_hex']}\n"
                    f"  disasm={run['disasm']}\n  regs={run['regs']}\n  info={run['info']!r}\n"
                    f"  stdout={run['stdio'].get('stdout')!r} stderr={run['stdio'].get('stderr')!r}\n"
                    f"  jit_stats={run['jit_stats']!r}\n  tier0={t0_cmp!r}"
                )
        self.assertEqual(check_no_rwx(), 0)

    def _run_dynamic_once(self, cli: Path, elf: Path, sysroot: Path, jit: bool) -> tuple[list[str], int, dict[str, Any] | None, str, str]:
        cmd = [str(cli), "run", str(elf), "--sysroot", str(sysroot), "--host-fs", "--env", f"GONDELI_CI_TAG={ENV_TAG}",
               "--cache", str(self._cache), "--max-insns", str(MAX_INSNS_DYNAMIC), "--json"]
        if self._sd:
            cmd.extend(["--sleigh-dir", str(self._sd)])
        if jit:
            cmd.append("--jit")
        cmd.extend(["--", ARG_TOKEN])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        parsed = None
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = None
        return cmd, proc.returncode, parsed, proc.stdout, proc.stderr

    def _check_dynamic(self, key: str) -> None:
        spec, cli = ARCH_SPECS[key], _discover_cli()
        if not cli:
            self._require_or_skip(f"gndli CLI binary not found for dynamic {spec.name} (set GNDLI_BIN)")
        assert cli is not None
        cc, elf = self._compile(spec, static=False)
        data = elf.read_bytes()
        _mach, interp, is_pie, loads = _parse_elf64_info(data)
        self.assertIsNotNone(interp, f"{elf} missing PT_INTERP")
        assert interp is not None
        sysroot = self._root / f"sysroot_{spec.name}"
        try:
            staged = _stage_sysroot(sysroot, cc, spec, interp)
        except FileNotFoundError as exc:
            self._require_or_skip(str(exc))
            raise
        want_out = _expected_stdout(spec.use_v3_mix)
        t0 = self._run_dynamic_once(cli, elf, sysroot, jit=False)
        for cmd, rc, parsed, raw_out, raw_err in (t0, self._run_dynamic_once(cli, elf, sysroot, jit=True)):
            jit = "--jit" in cmd
            if (rc == EXPECTED_EXIT and parsed is not None and parsed.get("exit_code") == EXPECTED_EXIT
                    and parsed.get("interp") == interp and parsed.get("stdout") == want_out and parsed.get("stderr") == ""):
                continue
            exit_str = str(parsed.get("exit", "")) if parsed else raw_err
            pc_hint = self._dyn_pc_hint(spec, data, is_pie, loads, exit_str)
            body = f"json={parsed!r}" if parsed is not None else f"raw_stdout={raw_out!r}"
            t0_cmp = {"rc": t0[1], "json": t0[2], "stderr": t0[4].strip()} if jit else "self"
            self.fail(
                f"[{spec.name} dynamic jit={jit}] mismatch (want rc={EXPECTED_EXIT} interp={interp!r} stdout={want_out!r})\n"
                f"  cmd={' '.join(cmd)}\n  rc={rc} {body}\n  {pc_hint}\n"
                f"  staged={staged}\n  stderr={raw_err!r}\n  tier0={t0_cmp!r}"
            )

    def _dyn_pc_hint(self, spec: ArchSpec, data: bytes, is_pie: bool, loads: list[tuple[int, int, int]], text: str) -> str:
        bias = PIE_LOAD_BIAS if is_pie else 0
        for m in HEX_ADDR_RE.findall(text):
            addr = int(m, 16)
            for va, off, fsz in loads:
                if va + bias <= addr < va + bias + fsz:
                    chunk = data[off + (addr - va - bias) : off + (addr - va - bias) + 32]
                    return f"pc={addr:#x} bytes32={chunk.hex()} disasm={_disasm_32(spec.emu_arch, chunk, addr, self._sd)}"
        return "pc=<external/unavailable>"

    def test_x86_64_v3_static(self) -> None: self._check_static("x86_64_v3")
    def test_x86_64_v3_dynamic(self) -> None: self._check_dynamic("x86_64_v3")
    def test_aarch64_static(self) -> None: self._check_static("aarch64")
    def test_aarch64_dynamic(self) -> None: self._check_dynamic("aarch64")
    def test_riscv64_static(self) -> None: self._check_static("riscv64")
    def test_riscv64_dynamic(self) -> None: self._check_dynamic("riscv64")


if __name__ == "__main__":
    unittest.main()
