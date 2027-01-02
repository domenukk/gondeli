// SPDX-License-Identifier: MIT OR Apache-2.0
// Clean-room built-in demos for Emu/Wasm-JIT, Browser VM (SimpleFb + UART), and World presets,
// plus catalog kernel-to-initrd auto-matching.

import type { BoardId, KernelIndexEntry } from "./types.js";

export interface EmuDemoPreset {
  readonly id: string;
  readonly label: string;
  readonly board: BoardId;
  readonly hex: string;
  readonly linuxUser: boolean;
  readonly maxInsns: number;
}

export interface BuiltinVmDemo {
  readonly id: string;
  readonly label: string;
  readonly board: BoardId;
  readonly ramMb: number;
  readonly width: number;
  readonly height: number;
  readonly simplefbBase: string;
  readonly simplefbFormat: "rgba8888" | "xrgb8888";
  readonly hex: string;
}

export interface WorldSeedImage {
  readonly machine: string;
  readonly chip: number;
  readonly loadAddr: string;
  readonly hex: string;
}

export const EMU_DEMOS: readonly EmuDemoPreset[] = [
  {
    id: "x86-fib",
    label: "x86-64 Fibonacci(30)",
    board: "x86_64_pc",
    hex: "31c0bb01000000b91e000000488d14184889d84889d348ffc975f1f4",
    linuxUser: false,
    maxInsns: 100000,
  },
  {
    id: "x86-crc",
    label: "x86-64 CRC32 (64 B)",
    board: "x86_64_pc",
    hex:
      "b8ffffffffba78563412b94000000069d20d66190081c25ff36e3c89d6c1ee18"
      + "31f0bf0800000089c683e601f7de81e62083b8edd1e831f0ffcf75ebffc975cff7d0f4",
    linuxUser: false,
    maxInsns: 100000,
  },
  {
    id: "a64-sum",
    label: "AArch64 Sum 1..40",
    board: "aarch64_virt",
    hex: "000080d2010580d20000018b210400f1c1ffff54a80b80d2010000d4",
    linuxUser: true,
    maxInsns: 100000,
  },
  {
    id: "rv64-sum",
    label: "RISC-V64 Sum 1..40",
    board: "riscv64_virt",
    hex: "0145930580022e95fd15f5fd0290",
    linuxUser: false,
    maxInsns: 100000,
  },
];

// Clean-room bare-metal UART + 320x240 RGBA8888 SimpleFb color-bar + echo images.
export const BUILTIN_VM_DEMOS: readonly BuiltinVmDemo[] = [
  {
    id: "builtin:aarch64-demo",
    label: "Built-in: AArch64 Console + Color Bars",
    board: "aarch64_virt",
    ramMb: 16,
    width: 320,
    height: 240,
    simplefbBase: "0x40200000",
    simplefbFormat: "rgba8888",
    hex:
      "1320a1d2740700108016403860000034600200b9fdffff171504a8d276050010"
      + "c52240b901c08352a54600b821040071c1ffff54011b805204008052c57a64b8"
      + "02058052a54600b842040071c1ffff54840400119f2000712bffff5421040071"
      + "c1feff541504a8d206008052601a40b9e0ff2737600240b9001c0012600200b9"
      + "c7100012c6040011e7701d53e740001108018052cc2640b9092880520a7d091b"
      + "4a01070bab0a0a8bcd0080526c4500b8ad050071c1ffff54080500111f410071"
      + "cbfeff54eaffff17d98e46ffe2b154ff6bc47cff8bb8d9ffe06c60ffc78b9cff"
      + "efe9e0ff2e2924ff1b1815fff0c654ff474f4e44454c495f4255494c54494e5f"
      + "414152434836345f4f4b0d0a476f6e64656c6920564d20284141726368363420"
      + "c2b720504c303131202b2053696d706c6546622033323078323430290d0a5479"
      + "706520696e2053657269616c20636f6e736f6c6520746f206563686f3e2000",
  },
  {
    id: "builtin:riscv64-demo",
    label: "Built-in: RISC-V64 Console + Color Bars",
    board: "riscv64_virt",
    ramMb: 16,
    width: 320,
    height: 240,
    simplefbBase: "0x80200000",
    simplefbFormat: "rgba8888",
    hex:
      "37040010970400009384440e83c2040063860200230054008504cdbf1b091040"
      + "5609970900009389e90903af090209631b0303e02320e90111097d13e31c03fe"
      + "1303800d214b814e139e2e004e9e032f0e00930380022320e9011109fd13e39c"
      + "03fe850ee3c26eff7d13e31e03fc1b0910405609930a0014014c8342540093f2"
      + "1200e38c02fe83420400230054001373fc01050c0e034103a14383af4902338e"
      + "53031a9e0a0e4a9e994e2320fe01110efd1ee39c0efe8503414fe3c2e3ff75bf"
      + "d98e46ffe2b154ff6bc47cff8bb8d9ffe06c60ffc78b9cffefe9e0ff2e2924ff"
      + "1b1815fff0c654ff474f4e44454c495f4255494c54494e5f524953435636345f"
      + "4f4b0d0a476f6e64656c6920564d2028524953432d56363420c2b72055415254"
      + "202b2053696d706c6546622033323078323430290d0a5479706520696e205365"
      + "7269616c20636f6e736f6c6520746f206563686f3e2000000100",
  },
];

// Clean-room counter loops (`addi a0, a0, 1; j -4` for RV64, `add x0, x0, #1; b -4` for AArch64)
// seeded into local Wasm World presets so Start / Step advance smoothly without faulting on zero RAM.
export const WORLD_PRESET_SEEDS: Readonly<Record<string, readonly WorldSeedImage[]>> = {
  "client-switch-server": [
    { machine: "client", chip: 0, loadAddr: "0x80000000", hex: "130515006ff0dfff" },
    { machine: "server", chip: 0, loadAddr: "0x80000000", hex: "130515006ff0dfff" },
  ],
  "smp-2core": [
    { machine: "smp0", chip: 0, loadAddr: "0x80000000", hex: "130515006ff0dfff" },
  ],
  "dual-chip-ap-coproc": [
    { machine: "soc0", chip: 0, loadAddr: "0x40000000", hex: "00040091ffffff17" },
    { machine: "soc0", chip: 1, loadAddr: "0x80000000", hex: "130515006ff0dfff" },
  ],
};

export function findBuiltinVmDemo(id: string): BuiltinVmDemo | undefined {
  return BUILTIN_VM_DEMOS.find((d) => d.id === id);
}

export function matchInitrdForKernel(
  entries: readonly KernelIndexEntry[],
  kernel: KernelIndexEntry,
): KernelIndexEntry | null {
  if (kernel.kind !== "kernel") return null;
  const wantArch = (kernel.arch ?? "").toLowerCase();
  const wantBoard = (kernel.board ?? "").toLowerCase();
  const initrds = entries.filter((e) => e.kind === "initrd");
  if (initrds.length === 0) return null;
  let best: KernelIndexEntry | null = null;
  let bestScore = -1;
  for (const cand of initrds) {
    const cArch = (cand.arch ?? "").toLowerCase();
    const cBoard = (cand.board ?? "").toLowerCase();
    const matchesArch = (wantArch && cArch === wantArch) || (wantBoard && cBoard === wantBoard);
    if (!matchesArch) continue;
    let score = 10;
    if (cand.filename.toLowerCase().includes("shell")) score += 5;
    if (score > bestScore) {
      bestScore = score;
      best = cand;
    }
  }
  return best;
}
