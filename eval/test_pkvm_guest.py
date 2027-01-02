#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Live end-to-end nested `/dev/kvm` guest VM & `kvm_nvhe` HVC fuzz test on real Linux `6.18.71`.

Boots the real staged AArch64 Linux kernel (`Image-aarch64`) at EL2 with
`kvm-arm.mode=protected` inside `gndli-system` (`examples/sys_boot`), executes a freshly
compiled static AArch64 `/init` inside the booted guest Linux host that:
  1. Verifies `Protected nVHE mode initialized successfully` in kernel boot logs.
  2. Opens `/dev/kvm`, verifies `KVM_GET_API_VERSION == 12`, and probes
     `KVM_CAP_ARM_PROTECTED_VM` (using `KVM_VM_TYPE_ARM_PROTECTED` when supported by the
     staged kernel, or type `0` on mainline Linux `6.18.71` where `Protected nVHE` host
     deprivileging is active without Android GKI's `KVM_CAP_ARM_PROTECTED_VM` ioctl).
  3. Launches a real nested guest vCPU via `KVM_CREATE_VM` + `KVM_SET_USER_MEMORY_REGION` +
     `KVM_CREATE_VCPU` + `KVM_ARM_VCPU_INIT` + `KVM_RUN`.
  4. Verifies guest Stage-2 MMIO trap (`KVM_EXIT_MMIO addr=0x10000000 data=0x4242`).
  5. Fuzzes 32 deterministic `HVC #0` hypercalls (SMCCC/PSCI/KVM vendor + mutated IDs/args)
     from inside the nested guest directly into real EL2 `kvm_nvhe`, verifying zero kernel
     panics, bit-exact determinism across runs, and zero RWX host mappings.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

PROTECTED_NVHE_MARKER = "Protected nVHE mode initialized successfully"
DONE_MARKER = "GONDELI_PKVM_GUEST_OK"
MMIO_OK_RE = re.compile(r"MMIO_OK addr=0x10000000 len=8 data=0x4242")
HVC_PROBE_RE = re.compile(
    r"HVC_VERIFIED smccc_ver=0x([0-9a-f]+) psci_ver=0x([0-9a-f]+) vendor_uid=0x([0-9a-f]+)"
)
FUZZ_OK_RE = re.compile(
    r"HVC_FUZZ_OK calls=(\d+) ok_exits=(\d+) non_echo=(\d+) not_supported=(\d+) digest=0x([0-9a-f]+)"
)
VM_MODE_RE = re.compile(r"VM_MODE=([a-z0-9_]+) cap_protected_vm=(\d+)")

INIT_C_SOURCE = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <unistd.h>

#define KVMIO 0xAE
#define KVM_GET_API_VERSION        _IO(KVMIO,   0x00)
#define KVM_CREATE_VM              _IO(KVMIO,   0x01)
#define KVM_CHECK_EXTENSION        _IO(KVMIO,   0x03)
#define KVM_GET_VCPU_MMAP_SIZE     _IO(KVMIO,   0x04)
#define KVM_CREATE_VCPU            _IO(KVMIO,   0x41)
#define KVM_SET_USER_MEMORY_REGION _IOW(KVMIO,  0x46, struct kvm_userspace_memory_region)
#define KVM_RUN                    _IO(KVMIO,   0x80)
#define KVM_SET_ONE_REG            _IOW(KVMIO,  0xac, struct kvm_one_reg)
#define KVM_ARM_VCPU_INIT          _IOW(KVMIO,  0xae, struct kvm_vcpu_init)
#define KVM_ARM_PREFERRED_TARGET   _IOR(KVMIO,  0xaf, struct kvm_vcpu_init)

#define KVM_CAP_ARM_VM_IPA_SIZE    165
#define KVM_CAP_ARM_PROTECTED_VM   241
#define KVM_VM_TYPE_ARM_PROTECTED  (1UL << 31)
#define KVM_EXIT_MMIO              6U
#define KVM_EXIT_HYPERCALL         19U
#define KVM_EXIT_SYSTEM_EVENT      24U

#define KVM_REG_ARM64_CORE_X0      0x6030000000100000ULL
#define KVM_REG_ARM64_CORE_PC      0x6030000000100040ULL
#define GUEST_CODE_IPA             0x40000000ULL
#define GUEST_MMIO_IPA             0x10000000ULL
#define GUEST_DONE_IPA             0x10000008ULL
#define FUZZ_ITERS                 32U

struct kvm_userspace_memory_region {
    uint32_t slot;
    uint32_t flags;
    uint64_t guest_phys_addr;
    uint64_t memory_size;
    uint64_t userspace_addr;
};

struct kvm_vcpu_init {
    uint32_t target;
    uint32_t features[7];
};

struct kvm_one_reg {
    uint64_t id;
    uint64_t addr;
};

struct kvm_run_view {
    uint8_t request_interrupt_window;
    uint8_t immediate_exit;
    uint8_t padding1[6];
    uint32_t exit_reason;
    uint8_t ready_for_interrupt_injection;
    uint8_t if_flag;
    uint16_t flags;
    uint64_t cr8;
    uint64_t apic_base;
    union {
        struct {
            uint64_t phys_addr;
            uint8_t data[8];
            uint32_t len;
            uint8_t is_write;
        } mmio;
        uint8_t raw[256];
    };
};

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int set_core_reg(int vcpu, uint32_t idx, uint64_t val) {
    struct kvm_one_reg reg = {
        .id = KVM_REG_ARM64_CORE_X0 + ((uint64_t)idx * 2ULL),
        .addr = (uint64_t)(uintptr_t)&val,
    };
    return ioctl(vcpu, KVM_SET_ONE_REG, &reg);
}

static int set_pc(int vcpu, uint64_t pc) {
    struct kvm_one_reg reg = {
        .id = KVM_REG_ARM64_CORE_PC,
        .addr = (uint64_t)(uintptr_t)&pc,
    };
    return ioctl(vcpu, KVM_SET_ONE_REG, &reg);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    (void)mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
    (void)mount("proc", "/proc", "proc", 0, NULL);

    int kvm = open("/dev/kvm", O_RDWR);
    if (kvm < 0) {
        printf("FAIL open(/dev/kvm) errno=%d\n", errno);
        return 1;
    }
    int api = ioctl(kvm, KVM_GET_API_VERSION, 0);
    int ipa = ioctl(kvm, KVM_CHECK_EXTENSION, KVM_CAP_ARM_VM_IPA_SIZE);
    int cap_pvm = ioctl(kvm, KVM_CHECK_EXTENSION, KVM_CAP_ARM_PROTECTED_VM);
    if (cap_pvm < 0) cap_pvm = 0;
    printf("KVM_INFO api=%d ipa_bits=%d cap_protected_vm=%d\n", api, ipa, cap_pvm);
    if (api != 12) {
        printf("FAIL unexpected KVM API version %d\n", api);
        return 1;
    }

    unsigned long vm_type = cap_pvm > 0 ? KVM_VM_TYPE_ARM_PROTECTED : 0UL;
    const char *vm_mode = cap_pvm > 0 ? "protected_vm" : "protected_nvhe_host";
    int vm = ioctl(kvm, KVM_CREATE_VM, vm_type);
    if (vm < 0) {
        printf("FAIL KVM_CREATE_VM(%lu) errno=%d\n", vm_type, errno);
        return 1;
    }
    printf("VM_MODE=%s cap_protected_vm=%d\n", vm_mode, cap_pvm);

    void *mem = mmap(NULL, 0x20000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        printf("FAIL mmap guest RAM errno=%d\n", errno);
        return 1;
    }

    /* Natural guest loop (avoids setting PC while vcpu->mmio_needed == 1, which causes
     * ARM64 KVM's kvm_handle_mmio_return() to advance PC by +4 and skip the target insn):
     *   +0x00: movz x0, #0x4242
     *   +0x04: movz x1, #0x1000, lsl #16
     *   +0x08: str  x0, [x1]           -> Phase 1 KVM_EXIT_MMIO (next KVM_RUN resumes at +0x0c)
     *   +0x0c: hvc  #0                 -> Phase 2 real EL2 kvm_nvhe hypercall
     *   +0x10: movz x9, #0x1000, lsl #16
     *   +0x14: str  x0, [x9, #8]       -> KVM_EXIT_MMIO returning x0 (next KVM_RUN resumes at +0x18)
     *   +0x18: b    -0xc               -> loops back to +0x0c (hvc #0)
     */
    uint32_t *code = (uint32_t *)mem;
    code[0] = 0xd2884840u; /* movz x0, #0x4242 */
    code[1] = 0xd2a20001u; /* movz x1, #0x1000, lsl #16 */
    code[2] = 0xf9000020u; /* str  x0, [x1] */
    code[3] = 0xd4000002u; /* hvc  #0 */
    code[4] = 0xd2a20009u; /* movz x9, #0x1000, lsl #16 */
    code[5] = 0xf9000520u; /* str  x0, [x9, #8] */
    code[6] = 0x17fffffdu; /* b    -0xc (-> +0x0c) */

    struct kvm_userspace_memory_region region = {
        .slot = 0,
        .flags = 0,
        .guest_phys_addr = GUEST_CODE_IPA,
        .memory_size = 0x20000ULL,
        .userspace_addr = (uint64_t)(uintptr_t)mem,
    };
    if (ioctl(vm, KVM_SET_USER_MEMORY_REGION, &region) < 0) {
        printf("FAIL KVM_SET_USER_MEMORY_REGION errno=%d\n", errno);
        return 1;
    }

    int vcpu = ioctl(vm, KVM_CREATE_VCPU, 0);
    if (vcpu < 0) {
        printf("FAIL KVM_CREATE_VCPU errno=%d\n", errno);
        return 1;
    }
    struct kvm_vcpu_init vinit;
    memset(&vinit, 0, sizeof(vinit));
    if (ioctl(vm, KVM_ARM_PREFERRED_TARGET, &vinit) < 0) {
        printf("FAIL PREFERRED_TARGET errno=%d\n", errno);
        return 1;
    }
    /* Enable KVM_ARM_VCPU_PSCI_0_2 (bit 2) so PSCI 1.x hypercalls are active in KVM. */
    vinit.features[0] |= (1U << 2);
    if (ioctl(vcpu, KVM_ARM_VCPU_INIT, &vinit) < 0) {
        printf("FAIL VCPU_INIT errno=%d\n", errno);
        return 1;
    }

    int mmap_sz = ioctl(kvm, KVM_GET_VCPU_MMAP_SIZE, 0);
    if (mmap_sz <= 0) {
        printf("FAIL KVM_GET_VCPU_MMAP_SIZE errno=%d\n", errno);
        return 1;
    }
    struct kvm_run_view *run = mmap(NULL, (size_t)mmap_sz, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu, 0);
    if (run == MAP_FAILED) {
        printf("FAIL mmap vcpu errno=%d\n", errno);
        return 1;
    }

    /* Phase 1: Guest Stage-2 MMIO trap test. */
    if (set_pc(vcpu, GUEST_CODE_IPA) < 0 || ioctl(vcpu, KVM_RUN, 0) < 0) {
        printf("FAIL phase1 KVM_RUN errno=%d\n", errno);
        return 1;
    }
    uint64_t mmio_val = 0;
    memcpy(&mmio_val, run->mmio.data, sizeof(mmio_val));
    if (run->exit_reason != KVM_EXIT_MMIO || run->mmio.phys_addr != GUEST_MMIO_IPA ||
        run->mmio.is_write != 1 || run->mmio.len != 8 || mmio_val != 0x4242ULL) {
        printf("FAIL phase1 exit=%u addr=0x%llx wr=%u len=%u val=0x%llx\n",
               run->exit_reason, (unsigned long long)run->mmio.phys_addr,
               run->mmio.is_write, run->mmio.len, (unsigned long long)mmio_val);
        return 1;
    }
    printf("MMIO_OK addr=0x%llx len=%u data=0x%llx\n",
           (unsigned long long)run->mmio.phys_addr, run->mmio.len, (unsigned long long)mmio_val);

    /* Phase 2: Deterministic HVC hypercall fuzzing straight into real EL2 kvm_nvhe. */
    static const uint64_t seed_ids[10] = {
        0x80000000ULL, /* SMCCC_VERSION */
        0x80000001ULL, /* SMCCC_ARCH_FEATURES */
        0x80000002ULL, /* SMCCC_ARCH_SOC_ID */
        0x80008000ULL, /* SMCCC_ARCH_WORKAROUND_1 */
        0x84000000ULL, /* PSCI_VERSION */
        0x8400000aULL, /* PSCI_FEATURES */
        0x8600ff01ULL, /* ARM_SMCCC_VENDOR_HYP_UID */
        0x86000000ULL, /* ARM_SMCCC_VENDOR_HYP_CALL_UID */
        0xc6000003ULL, /* ARM_SMCCC_VENDOR_HYP_KVM_MEM_SHARE_FUNC_ID */
        0xc6000004ULL, /* ARM_SMCCC_VENDOR_HYP_KVM_MEM_UNSHARE_FUNC_ID */
    };
    uint64_t rng = 0x504b564d215f7732ULL;
    uint64_t digest = 0xcbf29ce484222325ULL;
    uint32_t ok_exits = 0;
    uint32_t non_echo = 0;
    uint32_t not_supported = 0;
    uint64_t smccc_ver = 0;
    uint64_t psci_ver = 0;
    uint64_t vendor_uid = 0;

    for (uint32_t i = 0; i < FUZZ_ITERS; ++i) {
        uint64_t fid = (i < 10U) ? seed_ids[i] : (0x80000000ULL | (splitmix64(&rng) & 0x4700ffffULL));
        /* Avoid PSCI SYSTEM_OFF (0x84000008) / SYSTEM_RESET (0x84000009) during loop. */
        if (fid == 0x84000008ULL || fid == 0x84000009ULL) fid ^= 0x10ULL;
        uint64_t a1 = (i < 10U && fid == 0x80000001ULL) ? 0x80000000ULL : splitmix64(&rng);
        uint64_t a2 = splitmix64(&rng);
        uint64_t a3 = splitmix64(&rng);

        /* Do NOT overwrite PC here: kvm_handle_mmio_return() advances past the prior `str`
         * into `+0x0c` (`hvc #0`) on iter 0 and into `+0x18` (`b -0xc` -> `hvc #0`) on iter >= 1.
         */
        if (set_core_reg(vcpu, 0, fid) < 0 || set_core_reg(vcpu, 1, a1) < 0 ||
            set_core_reg(vcpu, 2, a2) < 0 || set_core_reg(vcpu, 3, a3) < 0) {
            printf("FAIL fuzz reg setup iter=%u errno=%d\n", i, errno);
            return 1;
        }
        int rc = ioctl(vcpu, KVM_RUN, 0);
        if (rc < 0) {
            printf("FAIL fuzz KVM_RUN iter=%u fid=0x%llx errno=%d\n",
                   i, (unsigned long long)fid, errno);
            return 1;
        }
        uint64_t ret_x0 = 0;
        if (run->exit_reason == KVM_EXIT_MMIO && run->mmio.phys_addr == GUEST_DONE_IPA) {
            memcpy(&ret_x0, run->mmio.data, sizeof(ret_x0));
            ok_exits++;
        } else if (run->exit_reason == KVM_EXIT_HYPERCALL || run->exit_reason == KVM_EXIT_SYSTEM_EVENT) {
            ret_x0 = run->exit_reason;
            ok_exits++;
        } else {
            printf("FAIL fuzz unexpected exit=%u iter=%u fid=0x%llx\n",
                   run->exit_reason, i, (unsigned long long)fid);
            return 1;
        }
        if (ret_x0 == fid) {
            printf("FAIL fuzz iter=%u fid=0x%llx echoed unchanged (hvc skipped?)\n",
                   i, (unsigned long long)fid);
            return 1;
        }
        non_echo++;
        if (ret_x0 == 0xffffffffffffffffULL || ret_x0 == 0xffffffffULL) {
            not_supported++;
        }
        if (i == 0U) smccc_ver = ret_x0;
        if (i == 4U) psci_ver = ret_x0;
        if (i == 6U) vendor_uid = ret_x0;
        digest = (digest ^ fid ^ ret_x0) * 0x100000001b3ULL;
    }

    printf("HVC_VERIFIED smccc_ver=0x%llx psci_ver=0x%llx vendor_uid=0x%llx\n",
           (unsigned long long)smccc_ver,
           (unsigned long long)psci_ver,
           (unsigned long long)vendor_uid);
    if (smccc_ver < 0x00010001ULL || smccc_ver > 0x0001ffffULL) {
        printf("FAIL unexpected SMCCC_VERSION=0x%llx\n", (unsigned long long)smccc_ver);
        return 1;
    }
    if (psci_ver < 0x00010000ULL || psci_ver > 0x0001ffffULL) {
        printf("FAIL unexpected PSCI_VERSION=0x%llx\n", (unsigned long long)psci_ver);
        return 1;
    }
    if (vendor_uid == 0ULL || vendor_uid == 0xffffffffffffffffULL || vendor_uid == 0xffffffffULL) {
        printf("FAIL unexpected ARM_SMCCC_VENDOR_HYP_UID=0x%llx\n", (unsigned long long)vendor_uid);
        return 1;
    }
    printf("HVC_FUZZ_OK calls=%u ok_exits=%u non_echo=%u not_supported=%u digest=0x%016llx\n",
           FUZZ_ITERS, ok_exits, non_echo, not_supported, (unsigned long long)digest);
    printf("GONDELI_PKVM_GUEST_OK\n");

    munmap(run, (size_t)mmap_sz);
    close(vcpu);
    close(vm);
    close(kvm);
    return 0;
}
"""


def default_tools_root(repo: Path) -> Path:
    return repo.parent / "gondeli-tools"


def resolve_bin(name: str, tools_bin: Path | None) -> str | None:
    if tools_bin is not None:
        cand = tools_bin / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which(name)


def build_initramfs(td: Path, gcc_bin: str, env: dict[str, str]) -> Path:
    src = td / "init.c"
    root = td / "root"
    for sub in ("dev", "proc", "sys"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    src.write_text(INIT_C_SOURCE, encoding="utf-8")
    init_bin = root / "init"
    res = subprocess.run(
        [gcc_bin, "-O2", "-static", str(src), "-o", str(init_bin)],
        env=env,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0 or not init_bin.is_file():
        raise RuntimeError(f"failed to compile AArch64 /dev/kvm init:\n{res.stderr.strip()}")
    init_bin.chmod(0o755)
    cpio_raw = subprocess.run(
        ["cpio", "-o", "-H", "newc"],
        cwd=root,
        input=".\ndev\nproc\nsys\ninit\n".encode("utf-8"),
        capture_output=True,
        check=True,
    ).stdout
    out_gz = td / "initramfs-pkvm-guest.cpio.gz"
    out_gz.write_bytes(gzip.compress(cpio_raw, compresslevel=6, mtime=0))
    return out_gz


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    tools = default_tools_root(repo)
    parser = argparse.ArgumentParser(description="Live nested /dev/kvm + kvm_nvhe HVC fuzz test.")
    parser.add_argument("--runs", type=int, default=2, help="Runs for determinism check (default: 2).")
    parser.add_argument("--max-steps", type=int, default=120_000_000)
    parser.add_argument("--ram-mib", type=int, default=256)
    parser.add_argument("--no-build", action="store_true", help="Reuse target/release/examples/sys_boot.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any check failure.")
    parser.add_argument(
        "--kernels-dir",
        type=Path,
        default=Path(os.environ.get("GONDELI_KERNELS_DIR", str(tools / "kernels"))),
    )
    parser.add_argument(
        "--sleigh-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "GONDELI_GHIDRA_SLA_DIR",
                os.environ.get(
                    "GONDELI_SLEIGH_DIR",
                    str(tools / "ghidra" / "ghidra_12.2_PUBLIC" / "Ghidra" / "Processors"),
                ),
            )
        ),
    )
    parser.add_argument(
        "--tools-bin",
        type=Path,
        default=Path(os.environ.get("GONDELI_TOOLS_BIN", str(tools / "bin"))),
    )
    args = parser.parse_args(argv)

    env = os.environ.copy()
    if args.tools_bin.is_dir():
        env["PATH"] = f"{args.tools_bin}:{env.get('PATH', '')}"

    kernel = args.kernels_dir / "Image-aarch64"
    gcc_bin = resolve_bin("aarch64-linux-gnu-gcc", args.tools_bin if args.tools_bin.is_dir() else None)
    if not kernel.is_file() or not args.sleigh_dir.is_dir() or gcc_bin is None:
        missing = [
            x
            for x, ok in (
                (str(kernel), kernel.is_file()),
                (str(args.sleigh_dir), args.sleigh_dir.is_dir()),
                ("aarch64-linux-gnu-gcc", gcc_bin is not None),
            )
            if not ok
        ]
        print(f"error: missing required real-kernel pKVM assets: {missing}", file=sys.stderr)
        return 2

    sys_boot = repo / "target" / "release" / "examples" / "sys_boot"
    if not args.no_build or not sys_boot.is_file():
        res = subprocess.run(
            ["cargo", "build", "-p", "gndli-system", "--example", "sys_boot", "--release"],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
        )
        if res.returncode != 0 or not sys_boot.is_file():
            print(f"error: build sys_boot failed:\n{res.stderr.strip()}", file=sys.stderr)
            return 2

    runs_out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="gndli_pkvm_guest_") as td_s:
        td = Path(td_s)
        initrd = build_initramfs(td, gcc_bin, env)
        for i in range(max(1, args.runs)):
            ser_path = td / f"serial_{i}.log"
            t0 = time.perf_counter()
            cmd = [
                str(sys_boot),
                "--arch",
                "aarch64-el2",
                "--kernel",
                str(kernel),
                "--initrd",
                str(initrd),
                "--cmdline",
                "console=ttyAMA0 earlycon=pl011,0x09000000 kvm-arm.mode=protected rdinit=/init panic=-1",
                "--sleigh-dir",
                str(args.sleigh_dir),
                "--ram-mib",
                str(args.ram_mib),
                "--max-steps",
                str(args.max_steps),
                "--stop-marker",
                DONE_MARKER,
                "--out-serial",
                str(ser_path),
                "--jit",
                "--fast-priv",
                "--json",
            ]
            res = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True, timeout=60.0)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if res.returncode != 0:
                print(f"error: sys_boot rc={res.returncode}: {res.stderr.strip()}", file=sys.stderr)
                return 1
            info = json.loads(res.stdout.strip().splitlines()[-1])
            serial = ser_path.read_text(encoding="utf-8", errors="replace") if ser_path.is_file() else ""
            vm_m = VM_MODE_RE.search(serial)
            probe_m = HVC_PROBE_RE.search(serial)
            fuzz_m = FUZZ_OK_RE.search(serial)
            runs_out.append(
                {
                    "run": i,
                    "wall_ms": wall_ms,
                    "exec_ms": info.get("exec_ms"),
                    "icount": info.get("icount"),
                    "mips": info.get("mips"),
                    "no_rwx": bool(info.get("no_rwx", False)),
                    "state_digest": str(info.get("state_digest", ""))[:16],
                    "protected_nvhe_ok": PROTECTED_NVHE_MARKER in serial,
                    "mmio_ok": MMIO_OK_RE.search(serial) is not None,
                    "smccc_ver": f"0x{probe_m.group(1)}" if probe_m else "",
                    "psci_ver": f"0x{probe_m.group(2)}" if probe_m else "",
                    "vendor_uid": f"0x{probe_m.group(3)}" if probe_m else "",
                    "hvc_fuzz_calls": int(fuzz_m.group(1)) if fuzz_m else 0,
                    "hvc_fuzz_exits": int(fuzz_m.group(2)) if fuzz_m else 0,
                    "hvc_non_echo": int(fuzz_m.group(3)) if fuzz_m else 0,
                    "hvc_not_supported": int(fuzz_m.group(4)) if fuzz_m else 0,
                    "hvc_fuzz_digest": fuzz_m.group(5) if fuzz_m else "",
                    "vm_mode": vm_m.group(1) if vm_m else "unknown",
                    "cap_protected_vm": int(vm_m.group(2)) if vm_m else -1,
                    "done": DONE_MARKER in serial,
                    "serial": serial,
                }
            )

    det_digest = len({r["state_digest"] for r in runs_out}) == 1
    det_fuzz = len({r["hvc_fuzz_digest"] for r in runs_out}) == 1
    ok = all(
        r["protected_nvhe_ok"]
        and r["mmio_ok"]
        and bool(r["smccc_ver"])
        and bool(r["psci_ver"])
        and bool(r["vendor_uid"])
        and r["done"]
        and r["no_rwx"]
        and r["hvc_fuzz_calls"] == 32
        and r["hvc_fuzz_exits"] == 32
        and r["hvc_non_echo"] == 32
        and r["hvc_not_supported"] > 0
        for r in runs_out
    ) and det_digest and det_fuzz

    summary = {
        "ok": ok,
        "runs": len(runs_out),
        "deterministic": det_digest and det_fuzz,
        "vm_mode": runs_out[0]["vm_mode"],
        "cap_protected_vm": runs_out[0]["cap_protected_vm"],
        "smccc_ver": runs_out[0]["smccc_ver"],
        "psci_ver": runs_out[0]["psci_ver"],
        "vendor_uid": runs_out[0]["vendor_uid"],
        "hvc_fuzz_calls": runs_out[0]["hvc_fuzz_calls"],
        "hvc_non_echo": runs_out[0]["hvc_non_echo"],
        "hvc_not_supported": runs_out[0]["hvc_not_supported"],
        "hvc_fuzz_digest": runs_out[0]["hvc_fuzz_digest"],
        "exec_ms": [r["exec_ms"] for r in runs_out],
        "icount": [r["icount"] for r in runs_out],
        "mips": [r["mips"] for r in runs_out],
        "state_digests": [r["state_digest"] for r in runs_out],
        "no_rwx": all(r["no_rwx"] for r in runs_out),
    }
    print(json.dumps(summary, indent=2))
    if not ok:
        print("--- SERIAL TAIL ---", file=sys.stderr)
        print("\n".join(runs_out[-1]["serial"].splitlines()[-35:]), file=sys.stderr)
        return 1 if args.strict else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
