<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Gondeli `platforms/` Sub-Workspace

Standalone pure-Rust retro console and handheld emulators (`MIT OR Apache-2.0`), kept in a separate Cargo workspace so core binary-analysis builds stay small and fast.

Every library crate in `platforms/` is `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`, deterministic (no OS RNG or wall-clock calls), portable to `wasm32-unknown-unknown`, and completely free of copyrighted ROMs, BIOS dumps, or proprietary boot-logo bitmaps. Each catalog entry carries an explicit `PlatformMaturity` tag so stubbed catalog definitions are never advertised as working emulators.

## Crates

| Crate | Purpose |
| --- | --- |
| `gndli-plat-sdk` | 38-platform catalog, `PlatformMachine` trait, cycle tables, input masks, and framebuffer/audio wire framing |
| `gndli-plat-loaders` | Bounds-checked ROM header detection and metadata parsers (NES/FDS, GB/GBC, GBA, NDS, SNES, N64, Genesis/32X, SMS/GG, Atari 5200/7800, Lynx, ColecoVision, MSX, CHIP-8) |
| `gndli-plat-chip8` | CHIP-8 and SUPER-CHIP 1.1 (64x32 / 128x64 display, timers, 48 kHz audio, keypad, snapshots) |
| `gndli-plat-mos6502` | Cycle-accurate MOS 6502 core backing **NES**, **Famicom Disk System**, **Atari 2600**, **Atari 5200**, and **Atari 7800** |
| `gndli-plat-sm83` | Sharp SM83 core backing **Game Boy** and **Game Boy Color** (PPU, 4-channel APU, DMA/HDMA, MBC0/1/3/5) |
| `gndli-plat-z80` | Zilog Z80A core + TMS9918A/SMS/V9938 VDPs + SN76489/AY-3-8910 audio backing **SG-1000**, **Master System**, **Game Gear**, **ColecoVision**, **MSX1**, and **MSX2** |
| `gndli-plat-arm7` | ARM7TDMI (ARM32 + Thumb) core backing **Game Boy Advance** (PPU Modes 0/3/4/5 + sprites, DMA, timers, FIFO audio, clean-room BIOS HLE) |
| `gndli-plat-registry` | Unified ROM auto-detection and machine factory (`16` full emulators; returns `NotImplemented` for the `22` catalog-only entries) |
| `gndli-plat-cli` | Standalone CLI runner (`--list`, headless `.ppm` frame dump, and loopback `/workbench/ws` streaming to the browser UI) |

## Supported Systems (`16` Full, `22` Catalog-Only)

- **Full emulators (16):** CHIP-8, SUPER-CHIP, Atari 2600, Atari 5200, Atari 7800, ColecoVision, MSX1, MSX2, Sega SG-1000, Sega Master System, Sega Game Gear, NES, Famicom Disk System, Game Boy, Game Boy Color, Game Boy Advance.
- **Catalog / ROM-metadata entries (22):** Atari Lynx, Intellivision, Vectrex, Odyssey 2, Genesis, Sega CD, Sega 32X, Saturn, Dreamcast, SNES, Nintendo 64, GameCube, Wii, Virtual Boy, Nintendo DS, PC Engine, PC Engine CD, Neo Geo, Neo Geo Pocket, WonderSwan, PlayStation, PlayStation Portable.

## Building & Testing

```bash
cd platforms
cargo test --workspace -- --test-threads=2
cargo clippy --workspace --all-targets -- -D warnings
cargo check --workspace --exclude gndli-plat-cli --target wasm32-unknown-unknown
```
