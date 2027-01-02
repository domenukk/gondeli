# Full-System Emulation, Firmware Rehosting & Hypervisors

Gondeli (`gndli-system`) boots unknown raw firmware, RTOS images, hypervisors, and full Linux kernels across single-core, SMP, and multi-chip topologies. Virtual time advances deterministically by default so multi-core runs, snapshots, and time-travel recordings reproduce bit-for-bit.

## Firmware Bring-Up Pipeline

Bringing up an unfamiliar binary image follows three composable stages—all fully supported under `--no-decompile`:

### 1. Loading Unknown Raw Firmware (`LoaderAgent`)

When an image lacks an ELF/PE/Mach-O header or wraps nested firmware stages, `gndli` unpacks standard framing formats (Intel HEX, S-Record, UF2, `uImage`, Android `boot.img`, Apple IM4P/FTAB, Qualcomm MBN, ESP-IDF, FIT) via `gndli unpack --transform` and invokes **`LoaderAgent`** to infer architecture, endianness, candidate base addresses, entry points, and vector tables:

- Via the MCP `agents` tool: call `agents(action="loader_analyze")` for raw-byte layout/ISA recovery or `agents(action="loader_plan")` for a full load plan (ISA plus recommended type archives), or inspect the `loader_plan` section returned by `project(action="dossier")`.
- Via Rust: use `gndli_agent::LoaderAgent` directly against raw firmware buffers.
- Via CLI raw-blob flags: pass `--arch` and `--base` to `gndli info` / `gndli load`, or `--load-addr` and `--entry` to `gndli rehost` / `gndli sys`.

### 2. Automated MMIO Discovery & Board Bring-Up (`gndli rehost` / `RehostAgent`)

Raw firmware typically stalls in polling loops waiting on unmodeled hardware status registers. `gndli rehost` drives `RehostAgent` iteratively on a board preset to detect MMIO reads/writes, synthesize deterministic peripheral stub responses, report an honest `RehostFidelityReport`, and export a replayable JSON or TOML `RehostProfile` (plus an optional fuzz seed config):

```bash
# Discover MMIO stubs until firmware emits a boot banner and save a reusable profile
gndli rehost ./fw.bin --board cortex_m33_tz \
  --load-addr 0x08000000 --entry 0x08000101 \
  --target-output "READY" --max-rounds 20 \
  --out ./board_profile.toml --profile-format toml \
  --fuzz-config-out ./fuzz_seed.json --json

# Replay an existing rehost profile deterministically
gndli rehost ./fw.bin --profile ./board_profile.toml --json
```

When a peripheral needs stateful behavior beyond generated stubs, pass `export_skeleton=true` via MCP `agents(action="rehost")` (producing a `BringupSkeletonDto` with starter `cit-lua` MMIO/userop handlers and `.slaspec` snippets), script it directly in Lua (`--lua-script`; see [Lua Scripting, Hooks & Custom Instructions](lua-scripting.md)), or attach a native shared-library plugin (`--plugin PATH[@HEX_ADDR]`, built with `--features dynamic-plugins`, forbidden under `--secure`).

### 3. Synthesizing & Extending SLEIGH Specs (`SpecSynthAgent`)

When firmware uses vendor-specific opcodes or coprocessor encodings missing from the standard catalog, you can either attach a quick Lua `CALLOTHER` handler (`gndli.on_userop`) or validate a declarative `SpecModel` JSON / `.slaspec` overlay with **`SpecSynthAgent`** (6-rung validation ladder with `frozen = true` base checks and `T2`–`T5` oracle tiers):

```bash
# Validate a SpecModel JSON against probe instruction vectors
gndli spec validate ./custom_ext.json --probe ./probes.json --json

# Verify forward-only compatibility against a frozen base model
gndli spec check-frozen ./custom_ext.json --base ./base_isa.json --json

# Render a .slaspec overlay from a validated SpecModel
gndli spec render ./custom_ext.json --out ./custom_ext.slaspec
```

Over MCP, agents can run `agents(action="spec_synth", apply=true)` to load a synthesized `SpecModel`, and close the feedback loop mid-run whenever emulation or analysis spots a decode gap or mis-modeled instruction (such as an `ADDI` mis-modeled as `SUBI`): emulator `DecodeError` / `UnmodeledOp` exits auto-record deduplicated `DecodeProblemReport` entries into the session barrier, and agents can patch a single constructor (`submit_spec_fixup` with `patch_constructor`) and reload atomically via `apply_fixup_and_reload` — validating all 6 rungs, rolling back on failure, resetting emulator/JIT state, and surgically invalidating only functions that matched the changed constructor via `CtorSemanticHash`.

## Built-In Board Presets (`gndli sys`)

| Board | Architecture | Included Peripherals |
| --- | --- | --- |
| `x86_64_pc` | x86-64 | LAPIC, IOAPIC, legacy PC I/O, COM1 (`16550` UART), x86 paging & SMM |
| `aarch64_virt` | AArch64 (EL1) | GICv3, PL011 UART, PL031 RTC, Generic Timer, SMMUv3, VirtIO-MMIO |
| `aarch64_virt_el2` | AArch64 (EL2) | `aarch64_virt` booted at EL2 with Stage-2 MMU & virtual GIC list registers |
| `arm_virt` | ARMv7 / AArch32 | ARMv7 VMSA/LPAE MMU, UART, timer, interrupt controller, VirtIO-MMIO |
| `riscv64_virt` | RISC-V 64 | Sv39/Sv48 MMU, CLINT, PLIC, SBI firmware boot, UART, VirtIO-MMIO |
| `cortex_m33_tz` | ARMv8-M (Thumb) | NVIC, SysTick/timers, ARMv8-M SAU & IDAU TrustZone partitioning |
| `dual_chip_soc` | Multi-chip | Application + coprocessor chips sharing 64 KiB SRAM and IPC mailboxes |

```bash
# Run bare-metal RISC-V firmware for 50 scheduling quanta
gndli sys riscv64_virt --image ./fw.bin --quanta 50

# Boot a 4-core AArch64 Linux kernel at EL2 with an interactive console
gndli sys aarch64_virt --el2 --smp 4 \
  --kernel ./Image --initrd ./initramfs.cpio.gz \
  --cmdline "console=ttyAMA0" --interactive
```

Pass `--workbench-ws 127.0.0.1:8081` (with optional `--display WxH` and `--simplefb`) to stream live `VirtioGpu` / framebuffer (`GDFB`) frames and UART TX/RX (`GDTX`) to the browser workbench (forbidden under `--secure`).

## Hypervisors, TrustZone & Two-Stage MMUs

Gondeli models nested/two-stage address translation and isolation domains across major architectures:

- **ARM & AArch64 (EL2 / RME):** EL1/EL2/EL3 exception levels, Stage-1 + Stage-2 VMSA translation (for KVM / pKVM hypervisors), virtual GICv3 list registers, `CNTVOFF_EL2` / hypervisor timers, PAN, ARMv9 RME Granule Protection Tables, and Cortex-M33 SAU/IDAU TrustZone `Secure` vs. `NonSecure` attribution.
- **RISC-V Hypervisor Extension (`H`):** two-stage translation combining VS-stage (`vsatp` Sv39/Sv48) with G-stage (`hgatp` Sv39x4/Sv48x4, 16 KiB root alignment), VMID-isolated TLBs, `hfence.gvma` / `hfence.vvma`, and `hstatus`.
- **x86-64 AMD SVM & SMM:** 4 KiB `VMCB` control/save areas, `VMRUN` / `#VMEXIT` instruction, I/O, and MSR intercept bitmaps, 4-level Nested Page Tables (`nCR3`), and System Management Mode (`SMRAM`).

## IOMMUs, Bus Firewalls & Kernel Sanitizers

DMA-capable devices (VirtIO block/network/GPU/input, PCI, I2C, SPI, SPMI, GPIO) route physical memory accesses through modeled IOMMUs (**ARM SMMUv3**, **RISC-V IOMMU**, **Apple DART**, **x86 VT-d**) and bus firewalls keyed by initiator ID and security state (`Secure` / `NonSecure` / `Realm`).

For kernel and bare-metal testing without recompiling the guest, `gndli sys` exposes four hardware-level memory checkers that stay **JIT-accelerated** (no Tier-0 downgrade; `exec_mode="mttcg"` with `num_cpus > 1` runs concurrent OS-thread multi-vCPU `KASAN`/`KMSAN`/`KTSAN` across shared RAM):

- **`--kasan`:** shadow-memory out-of-bounds and use-after-free checks on guest RAM accesses.
- **`--kmsan`:** uninitialized guest memory read detection.
- **`--ktsan`:** cross-core / cross-chip data-race detection across shared memory.
- **`--kmemleak`:** conservative pointer sweep at exit reporting unreachable kernel heap blocks.

```bash
gndli sys aarch64_virt --kernel ./Image --kasan --kmsan --ktsan --kmemleak --quanta 200 --json
```

> Note: `--kasan`/`--kmsan`/`--ktsan`/`--kmemleak` compose cleanly with `--lua`/`--lua-script`/`--lua-memfs`, `--record-ttd`, and Safe Mode (`--secure` / `--secure-os`), and cannot be combined with `--interactive`, `--display`, `--simplefb`, `--quanta 0`, `--workbench-ws`, or `--attack`.

## Safe Mode for Untrusted Firmware (`gndli sys --secure` / `--secure-os`)

To boot and instrument untrusted firmware or kernel images with zero host side-effects, pass **`--secure`** or **`--secure-os`** on `gndli sys`:

- **Strictly denied:** host TAP (`--tap`), host SLIRP egress (`--slirp`), host 9p shares (`--share-9p`), native plugins (`--plugin`), Tier-1/2 JIT (`--jit`), GDB listeners (`--gdb`), `/workbench/ws` (`--workbench-ws`), host-path outputs (`--gdb-source`, `--drcov`, `--lua-dir`).
- **Enforced resource ceilings:** `--max-steps` (default `50,000,000`), `--timeout-ms` (default `30,000 ms`), and `--max-ram-mb` (default/ceiling `256 MiB` under `--secure`).
- **Full instrumentation intact:** sandboxed `--lua FILE` / `--lua-script INLINE` / `--lua-memfs` (via `LuaSandbox::secure()`), kernel sanitizers (`--kasan`, `--kmsan`, `--ktsan`, `--kmemleak`), and deterministic multi-chip TTD (`--record-ttd`) all run safely together.

```bash
# Safely boot untrusted firmware with KASAN, TTD checkpoints, and sandboxed Lua MMIO hooks
gndli sys --secure-os riscv64_virt \
  --image ./untrusted_fw.bin \
  --max-steps 5000000 --timeout-ms 10000 --max-ram-mb 64 \
  --kasan --record-ttd \
  --lua-script ./mock_periph.lua --lua-memfs --json
```

## Multi-Machine Topologies (`WorldRuntime` / `gndli world`)

`WorldRuntime` connects multiple full-system `Machine` instances and coherent shared-RAM clusters over simulated switches with configurable latency, packet loss, and partitions, supporting BLAKE3-authenticated atomic snapshots at 5 granularities (`chip`, `cluster`, `machine`, `switch`, `world`):

```toml
quantum_ps = 1000000
stopped = false

[[machines]]
name = "gateway"

[[machines.chips]]
id = 0
name = "cpu0"
isa = "aarch64"

[[switches]]
name = "wan0"
```

```bash
gndli world run ./topology.toml --quanta 100 --save-snapshot ./world.snap
gndli world inspect-snapshot ./world.snap --json
gndli world serve ./topology.toml --bind 127.0.0.1:8090
```

## Hardware Fault & Timing Resilience Checks

Evaluate firmware resilience against physical fault injection and microarchitectural timing/speculation effects using `--attack` on `gndli sys` or `gndli emu`:

| Mode | What It Checks |
| --- | --- |
| `glitch` | Voltage/clock glitch instruction-skip sweeps across critical boot and integrity checks |
| `rowhammer` | Adjacent-row DRAM bit-flip sweeps against page tables or control flags |
| `weakmem` | Store-buffer reordering exploration under weak memory models |
| `spectre` | Speculative branch/bounds-check bypass leakage checks |
| `dma-toctou` | Double-fetch DMA race detection between peripheral DMA writes and CPU reads |
| `stale-iotlb` | Accesses permitted by uninvalidated IOMMU IOTLB mappings after unmap |
| `revizor` | Contract-based speculative leakage checks |
| `ct` | Constant-time verification (`gndli emu` with `--taint-reg` marking secret inputs) |

```bash
# Sweep a Cortex-M33 boot image for single-glitch branch resilience
gndli sys cortex_m33_tz --image ./secboot.bin --attack glitch --quanta 200 --json

# Check that a crypto routine runs in constant time with respect to key pointer RSI
gndli emu ./crypto.elf --taint-reg RSI --attack ct --json
```

## `#![no_std]` Retro Console & Handheld Sub-Workspace (`platforms/`)

An excluded [platforms/](https://github.com/domenukk/gondeli/blob/main/platforms/README.md) Cargo workspace implements 16 `#![no_std]` retro console and handheld emulators (CHIP-8, Atari 2600/5200/7800, ColecoVision, MSX1/2, SG-1000, Master System, Game Gear, NES, Famicom Disk System, Game Boy, Game Boy Color, and Game Boy Advance) without bloating default `gndli` builds.
