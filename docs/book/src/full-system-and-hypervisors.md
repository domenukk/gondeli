# Full-System Boards & Hypervisors

`gndli sys` boots bare-metal firmware, RTOS images, hypervisors, and full Linux kernels across single-core, SMP, and multi-chip boards. Virtual time advances deterministically by default so multi-core runs, snapshots, and time-travel recordings reproduce bit-for-bit.

## Built-In Board Presets

| Board | Architecture | Included Peripherals |
| --- | --- | --- |
| `x86_64_pc` | x86-64 | LAPIC, IOAPIC, legacy PC I/O, COM1 (`16550` UART), x86 paging & SMM |
| `aarch64_virt` | AArch64 (EL1) | GICv3, PL011 UART, PL031 RTC, Generic Timer, SMMUv3, VirtIO-MMIO |
| `aarch64_virt_el2` | AArch64 (EL2) | `aarch64_virt` booted at EL2 with Stage-2 MMU & virtual GIC list registers |
| `arm_virt` | ARMv7 / AArch32 | ARMv7 VMSA/LPAE MMU, UART, timer, interrupt controller, VirtIO-MMIO |
| `riscv64_virt` | RISC-V 64 | Sv39/Sv48 MMU, CLINT, PLIC, SBI firmware boot, UART, VirtIO-MMIO |
| `cortex_m33_tz` | ARMv8-M (Thumb) | NVIC, SysTick/timers, ARMv8-M SAU & IDAU TrustZone partitioning |
| `dual_chip_soc` | Multi-chip | Application + coprocessor chips sharing 64 KiB SRAM and IPC mailboxes |

Booting bare-metal firmware or a Linux kernel:

```bash
# Run bare-metal RISC-V firmware for 50 scheduling quanta
gndli sys riscv64_virt --image ./fw.bin --quanta 50

# Boot a 4-core AArch64 Linux kernel at EL2 with an interactive console
gndli sys aarch64_virt --el2 --smp 4 \
  --kernel ./Image --initrd ./initramfs.cpio.gz \
  --cmdline "console=ttyAMA0" --interactive
```

When bringing up unknown raw firmware whose peripheral map is incomplete, `gndli rehost` runs an automated stubbing pass to identify polling loops, synthesize MMIO stub responses, and export a reusable TOML/JSON board profile. Custom peripherals can also be scripted in Lua (`--lua-script`; see [Lua Scripting & Hooks](lua-scripting.md)) or loaded as native shared libraries (`--plugin`).

## Virtualization, TrustZone & Two-Stage MMUs

Gondeli models privilege isolation and nested/two-stage address translation across major architectures:

- **ARM & AArch64:** EL1/EL2/EL3 exception levels, Stage-1 + Stage-2 VMSA translation (for KVM / pKVM hypervisors), virtual GICv3 list registers, `CNTVOFF_EL2` / hypervisor timers, PAN, ARMv9 RME Granule Protection Tables, and Cortex-M33 SAU/IDAU TrustZone Secure vs. Non-Secure memory attribution.
- **RISC-V Hypervisor Extension (`H`):** two-stage translation combining VS-stage (`vsatp` Sv39/Sv48) with G-stage (`hgatp` Sv39x4/Sv48x4, 16 KiB root alignment, VMID-isolated TLBs, `hfence.gvma` / `hfence.vvma`, and `hstatus`).
- **x86-64 AMD SVM & SMM:** 4 KiB `VMCB` control/save areas, `VMRUN` / `#VMEXIT` instruction, I/O, and MSR intercept bitmaps, 4-level Nested Page Tables (`nCR3`), plus x86 System Management Mode (`SMRAM`).

## IOMMUs, Bus Firewalls & Kernel Sanitizers

DMA-capable devices (VirtIO block/network/GPU/input, PCI, I2C, SPI, SPMI, GPIO) route physical memory accesses through modeled IOMMUs (ARM SMMUv3, RISC-V IOMMU, Apple DART, x86 VT-d) and bus firewalls keyed by initiator ID and security state (`Secure` / `NonSecure` / `Realm`).

For kernel and bare-metal bug hunting, `gndli sys` provides four hardware-level memory checkers that operate without recompiling the guest kernel:

- **`--kasan`:** shadow-memory out-of-bounds and use-after-free checks on kernel heap regions.
- **`--kmsan`:** uninitialized kernel memory read detection.
- **`--ktsan`:** cross-core / cross-chip data-race detection across shared memory.
- **`--kmemleak`:** conservative pointer scan reporting unreachable kernel heap blocks.

```bash
gndli sys aarch64_virt --kernel ./Image --kasan --kmsan --ktsan --kmemleak --quanta 200 --json
```

## Multi-Machine Topologies (`gndli world`)

`gndli world` connects multiple full-system `Machine` instances and shared-RAM clusters over simulated network switches with configurable latency, packet loss, and link partitions, supporting atomic snapshots across an entire distributed topology:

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
```

## Fault Injection & Side-Channel Simulation

Test firmware resilience against physical fault injection and microarchitectural side channels using `--attack` on `gndli sys` or `gndli emu`:

| Mode | What It Simulates |
| --- | --- |
| `glitch` | Voltage/clock glitch instruction-skip sweeps across security checks (e.g., Secure Boot signature verification) |
| `rowhammer` | Adjacent-row DRAM bit-flip sweeps against page tables or privilege flags |
| `weakmem` | Store-buffer reordering exploration under weak memory models |
| `spectre` | Speculative branch/bounds-bypass leakage detection |
| `dma-toctou` | Double-fetch DMA race detection between peripheral DMA and CPU reads |
| `stale-iotlb` | Accesses permitted by uninvalidated IOMMU IOTLB mappings after unmap |
| `revizor` | Contract-based speculative leakage fuzzing |
| `ct` | Constant-time verification (`gndli emu` with `--taint-reg` marking secret inputs, flagging secret-dependent branches or memory addresses) |

```bash
# Sweep a Cortex-M33 Secure Boot image for single-glitch bypasses
gndli sys cortex_m33_tz --image ./secboot.bin --attack glitch --quanta 200 --json

# Check that a crypto routine runs in constant time with respect to key pointer RSI
gndli emu ./crypto.elf --taint-reg RSI --attack ct --json
```

## Retro Console & Handheld Sub-Workspace (`platforms/`)

A separate [platforms/](https://github.com/domenukk/gondeli/blob/main/platforms/README.md) Cargo workspace implements 16 `#![no_std]` retro console and handheld emulators (CHIP-8, Atari 2600/5200/7800, ColecoVision, MSX1/2, SG-1000, Master System, Game Gear, NES, Famicom Disk System, Game Boy, Game Boy Color, and Game Boy Advance) without bloating default `gndli` builds.
