# Full-System Boards and Hypervisors

`gndli-sys` emulates full-system boards, multi-chip SoCs, and multi-machine networks using the same SLEIGH P-Code and W^X JIT core as user-mode emulation. By default, execution advances in deterministic `StrictQuantum` virtual time ordered by `(SimTime, chip_id, device_id, seq)`.

## Board Presets

`gndli sys` ships 7 clean-room board presets (default RAM is 16 MiB unless configured otherwise):

| Board | Architecture | Key Peripherals |
| --- | --- | --- |
| `x86_64_pc` | x86-64 | LAPIC, IOAPIC, legacy PC I/O, COM1 (`Uart16550`), x86 paging/SMM |
| `aarch64_virt` | AArch64 (EL1) | GICv3, PL011 UART, PL031 RTC, ARM Generic Timer, SMMUv3, VirtIO-MMIO |
| `aarch64_virt_el2` | AArch64 (EL2) | Same base layout as `aarch64_virt` booted at EL2 for hypervisors/pKVM |
| `arm_virt` | ARMv7 / AArch32 | ARMv7 VMSA/LPAE, UART, timer, interrupt controller, VirtIO-MMIO |
| `riscv64_virt` | RISC-V 64 | Sv39/Sv48 MMU, CLINT, PLIC, SBI boot support, UART, VirtIO-MMIO |
| `cortex_m33_tz` | ARMv8-M (Thumb) | NVIC, Cortex-M timers, SAU/TrustZone security attribution |
| `dual_chip_soc` | Multi-chip | Two chips connected over 64 KiB shared SRAM and IPC mailboxes |

Boot a bare-metal firmware blob or a Linux kernel with initrd and DTB:

```bash
# Bare-metal firmware on riscv64_virt
gndli sys riscv64_virt --image ./fw.bin --quanta 50

# AArch64 EL2 kernel with SMP, initrd, and live browser workbench console
gndli sys aarch64_virt --el2 --smp 4 \
  --kernel ./Image --initrd ./initramfs.cpio.gz \
  --cmdline "console=ttyAMA0" --interactive --workbench-ws 127.0.0.1:8081
```

For autonomous firmware bring-up, `gndli rehost` runs `RehostAgent` against a board preset and exports a replayable TOML or JSON `RehostProfile` alongside a `RehostFidelityReport` and optional fuzz seed configuration.

## SoftMMU and Two-Stage Hypervisors

Every board runs over `gndli-emu`'s `SoftMmu` paired with architectural page-table walkers in `gndli_sys::mmu`:

- **ARM / AArch64:** ARMv7 VMSA and LPAE, ARMv8-M SAU (TrustZone), AArch64 VMSA Stage-1 and Stage-2 (EL1/EL2/pKVM), and EL3 system-control transitions (`Aarch64El3`, `ScrEl3`).
- **Generic `TwoStageTranslator<S1, S2>`:** Reusable guest-VA to GPA to HPA walker (`Stage2WalkMem`) where every Stage-1 descriptor read translates through Stage-2 with `AccessKind::Read` (and A/D updates with `AccessKind::Write`), intersecting permissions (`combine_two_stage_perms`), taking `page_size.min(...)`, and tagging `stage = 2` faults with the exact IPA.
- **RISC-V H-Extension (`RiscvHExtMmu`):** VS-stage (`vsatp`, Sv39/Sv48) composed with `RiscvGStage` (`hgatp`, Sv39x4/Sv48x4 with 16 KiB root alignment and 14-bit VMID-tagged TLB) and `hstatus` (`SPV`/`SPVP`), built on `TwoStageTranslator<RiscvSv, RiscvGStage>`.
- **x86-64 AMD SVM (`SvmNestedMmu`):** 4 KiB `Vmcb` control and state-save areas, `validate_for_vmrun` and `#VMEXIT` intercept checks (`CPUID`, `HLT`, `IOIO` via IOPM, `MSR` via MSRPM, nested page fault), and 4-level Nested Page Tables (`nCR3`) built on `TwoStageTranslator<X86Paging, X86Paging>`.

`DomainSlotTable` maps domain slots onto distinct `SoftMmu` `MmuMode` banks (`Chip::switch_domain_slot` / `Machine::switch_chip_domain`) so cached domain hits skip `flush_all_tlbs`, while misses and evictions flush fail-closed.

## IOMMUs and Bus Firewalls

DMA initiators and cross-bus transactions can be gated behind modeled IOMMUs and privilege-aware fabric firewalls:

- **IOMMUs:** ARM SMMUv3 (`StreamID -> STE -> CD -> Stage-1/2`, IOTLB, `CMDQ` shootdowns, `EventQueue`), RISC-V IOMMU, Apple DART, SART filter, UAT, S2MPU, and x86 VT-d (`SharedIommu` unified facade).
- **Firewalls and RME:** `SharedFabricFirewall` rules keyed by `InitiatorId`, `SecurityState`, `AccessKind`, and `AccessPerms`; `RegionFirewallPeriph` and `RegisterFirewallPeriph` MMIO controllers; and an ARMv9 RME Granule Protection Table model.
- **Buses:** PCI, I2C, SPI, SPMI, and GPIO controllers alongside VirtIO block, console, network, RNG, GPU (`GDFB`), and input (`GDKB`/`GDPT`) devices, plus optional `SimpleFb` (`--simplefb`).

## Kernel Sanitizers

`gndli-sys` implements deterministic, snapshot- and TTD-safe kernel memory checkers attachable to a `Machine` or `Chip` via `SysSanitizerSuite`:

- **`KASAN` (`KasanState`):** granule-mapped kernel shadow memory checks (granule mapping, injectivity, and tail checks are verified in `Gondeli.Memory` in Lean 4).
- **`KMSAN` (`KmsanState`):** uninitialized kernel memory read detection.
- **`KTSAN` (`KtsanState` / `CrossChipTsan`):** cross-chip / cross-core kernel data-race detection.
- **`kmemleak` (`KmemleakScanner`):** conservative pointer scanner for unreachable kernel heap allocations.

While any per-access hook (`kasan`, `kmsan`, or `ktsan`) is enabled, `Machine::enable_sanitizers` keeps attached chips on Tier-0 so the `CodeInjector` observes every access. Enable them directly from `gndli sys`:

```bash
gndli sys aarch64_virt --kernel ./Image --kasan --kmsan --ktsan --kmemleak --quanta 200
```

## Lua 5.4 Scripted MMIO Peripherals

When built with `--features lua` (portable interpreter) or `--features lua-jit` (`cit-lua` W^X JIT), `gndli-lua` runs sandboxed Lua 5.4 scripts for hooks, syscalls, `CALLOTHER` handlers, and custom MMIO peripherals. Host escape libraries (`os`, `io`, `package`, `require`, `debug`, `collectgarbage`, `loadfile`, `dofile`, `load`, `coroutine`, `string.dump`) are stripped, and every invocation is bounded by deterministic instruction fuel (`--lua-fuel`, default `1,000,000`) and memory caps.

A `LuaPeripheral` implements `on_read` and `on_write`, with optional `on_reset`, `on_snapshot`, and `on_restore` callbacks and `raise_irq` / `clear_irq` helpers:

```lua
local status = 0

function on_read(offset, size)
  if offset == 0x00 then
    return status
  end
  return 0
end

function on_write(offset, size, val)
  if offset == 0x04 then
    status = val
    periph.raise_irq(0)
  elseif offset == 0x08 then
    status = 0
    periph.clear_irq(0)
  end
end
```

Attach a script to `gndli sys` (or `gndli emu`):

```bash
gndli sys riscv64_virt --image ./fw.bin --lua-script ./my_periph.lua --lua-fuel 500000
```

Lua scripts and native `GndliPluginV1` plugins (`--plugin PATH[@HEX_ADDR]`) are strictly forbidden under `--secure`.

## `WorldRuntime` Multi-Chip and Multi-Machine Simulation

`WorldRuntime` (`gndli world`) links multiple `Machine` instances and coherent shared-RAM SMP/heterogeneous clusters across virtual switches with configurable latency, packet loss, and partition profiles. Snapshots are BLAKE3-authenticated across 5 granularities (`chip`, `cluster`, `machine`, `switch`, `world`).

```toml
quantum_ps = 1000000
stopped = true

[[machines]]
name = "node0"

[[machines.chips]]
id = 0
name = "cpu0"
isa = "aarch64"

[[switches]]
name = "lan0"
```

```bash
gndli world run ./topology.toml --quanta 100 --save-snapshot ./world.snap
gndli world inspect-snapshot ./world.snap --json
gndli world serve ./topology.toml --bind 127.0.0.1:8090
```

`world serve` binds to loopback by default, enforces `Host` and `Origin` checks, supports bearer authentication via `--token` or `GNDLI_WORLD_TOKEN`, and is forbidden under `--secure`.

## Fault Injection and Side-Channel Probes

Run deterministic hardware-attack engines with `--attack MODE` on `gndli sys` (and `gndli emu`):

| Mode | Scope | Purpose |
| --- | --- | --- |
| `glitch` | `emu`, `sys` | Voltage/clock glitch instruction-skip and fault sweeps |
| `rowhammer` | `emu`, `sys` | Bit-flip fault simulation across adjacent memory rows |
| `weakmem` | `emu`, `sys` | Weak memory-ordering exploration |
| `spectre` | `emu`, `sys` | Speculative execution leakage analysis (alias: `speculation`) |
| `dma-toctou` | `emu`, `sys` | DMA time-of-check to time-of-use probes |
| `stale-iotlb` | `emu`, `sys` | Stale IOTLB entry exploitation checks |
| `revizor` | `emu`, `sys` | Contract-based speculative leakage check (`--taint-reg` on `emu`) |
| `ct` | `emu` | Constant-time verification against secret `--taint-reg` inputs |

```bash
gndli sys cortex_m33_tz --image ./boot.bin --attack glitch --quanta 200 --json
```

`--attack` cannot be combined with `--gdb`, and unimplemented modes fail closed with exit code `2`.

## Retro `platforms/` Sub-Workspace

Retro console and handheld emulators live outside the root Cargo manifest in [platforms/](https://github.com/domenukk/gondeli/blob/main/platforms/README.md) so core analysis builds stay lean. Every library crate is `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`, deterministic, `wasm32`-clean, and contains no copyrighted ROMs or BIOS dumps.

- **16 full emulators:** CHIP-8, SUPER-CHIP, Atari 2600, Atari 5200, Atari 7800, ColecoVision, MSX1, MSX2, Sega SG-1000, Master System, Game Gear, NES, Famicom Disk System, Game Boy, Game Boy Color, and Game Boy Advance.
- **22 catalog-only entries:** ROM header metadata and maturity tags (returning `NotImplemented` when instantiated so stubbed entries are never mistaken for working emulators).

```bash
cd platforms
cargo run -p gndli-plat-cli -- --list
```
