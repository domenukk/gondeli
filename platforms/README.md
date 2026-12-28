<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Gondeli `platforms/` Sub-Workspace

Standalone, clean-room (`MIT OR Apache-2.0`) retro console and handheld platform
sub-workspace (`G28`), decoupled from the main Gondeli workspace so core binary
analysis crates stay lean.

All library crates in this workspace enforce:

- `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc` (`gndli-plat-cli` is a `std` binary with zero external dependencies)
- `wasm32-unknown-unknown` portability
- Deterministic execution (no OS RNG, no wall-clock calls, no `HashMap`/`HashSet`)
- Zero copyrighted ROMs, BIOS dumps, or proprietary bitmap assets (Game Boy, GBA,
  and NDS header parsers verify structural presence and/or CRC-16 digests against
  the ROM's own header rather than embedding proprietary logo bitmaps)
- Honest `PlatformMaturity` tagging: no stub is advertised as a full emulator

## Crate Layout

| Crate | Purpose |
| --- | --- |
| `gndli-plat-sdk` | 38-entry `PlatformId` catalog, `PlatformMaturity`, `PlatformSpec`, `PlatformMachine` trait, `CycleTable`, `ButtonMask`, and bounded `GDFB`/`GDAU` wire framing |
| `gndli-plat-loaders` | Bounds-checked ROM header detection & metadata parsers (iNES/NES 2.0, FDS, GB/GBC, GBA, NDS, SNES LoROM/HiROM/ExHiROM, N64 z64/v64/n64 + swapper, Genesis/MD/32X, SMS/GG, Atari 5200 `.car`, Atari 7800, Lynx, ColecoVision, MSX, CHIP-8 fallback) |
| `gndli-plat-chip8` | `Full` deterministic CHIP-8 + SUPER-CHIP 1.1 emulator (35 base + 10 SCHIP opcodes, 64x32 / 128x64, `VF` collision, 60 Hz timers, 48 kHz square-wave beep, keypad, binary `snapshot`/`restore`) |
| `gndli-plat-mos6502` | `Full` MOS 6502 CPU core (all 151 documented opcodes, page-cross penalties, `JMP ($xxFF)` wrap quirk, binary + NMOS BCD `ADC`/`SBC`, `NMI`/`IRQ`/`RESET`) backing **NES** (2C02 PPU 256x240, 2A03 APU 48 kHz, mappers 0–4, OAM DMA, joypad), **Famicom Disk System** (2C02/2A03, 32 KiB PRG-RAM, 8 KiB CHR-RAM, `.fds` block loader, clean-room vector stub), **Atari 2600** (6507, TIA 160x192, RIOT, 31.4 kHz audio, 2K/4K/F8/F6), **Atari 5200** (6502C, ANTIC/GTIA 320x192, POKEY 48 kHz mono audio/timers/pots/LFSR, 16 KiB RAM, 4–32 KiB carts, clean-room vector stub), and **Atari 7800** (MARIA DLL/DL 320x240, TIA audio 48 kHz, RIOT, `.a78`) |
| `gndli-plat-sm83` | `Full` Sharp SM83 CPU core (all 245 documented base + 256 `0xCB` opcodes, `DAA`, `HALT`, `STOP`, `EI` delay, exact T-cycles) backing **Game Boy** (DMG) and **Game Boy Color** (CGB): PPU 160x144 (BG/Window/OBJ, CGB VRAM banking & BGR555 palettes), APU CH1–4 (48 kHz), timer, OAM DMA, GDMA/HDMA, `KEY1` double-speed, `SVBK`, and MBC0/1/3(RTC)/5 |
| `gndli-plat-z80` | `Full` Zilog Z80A CPU core (base/`CB`/`ED`/`DD`/`FD`/`DDCB`/`FDCB`, alt registers, `IM 0/1/2`, `NMI`/`IRQ`) + shared TMS9918A/SMS/GG VDP + V9938 VDP + SN76489/AY-3-8910 PSG (48 kHz) backing **SG-1000**, **Sega Master System**, **Sega Game Gear**, **ColecoVision**, **MSX1**, and **MSX2** (V9938 512x212, 128 KiB VRAM, RGB333 palette, 128 KiB RAM mapper, expanded slots, RP5C01 RTC, clean-room BIOS stubs, zero copyrighted bytes) |
| `gndli-plat-arm7` | `Full` ARM7TDMI (ARMv4T: ARM32 + Thumb16, banked registers, `SPSR`/`CPSR`, pipeline-accurate `R15`) backing **Game Boy Advance**: PPU 240x160 (Modes 0/3/4/5 + OBJ), DMA 0–3, Timers 0–3, PSG + FIFO A/B (32,768 Hz), `KEYINPUT`, and zero-BIOS clean-room HLE IRQ/SWI |
| `gndli-plat-registry` | `all_specs()`, `detect_rom()`, `create_machine()` (16 `Full` machines; returns `Err(PlatformError::NotImplemented(id))` for all 22 `CatalogOnly` platforms), and `create_and_load()` |
| `gndli-plat-cli` | Zero-external-dependency `std` CLI runner (`--list`, `--headless --frames N --out-ppm`, and loopback-only `/workbench/ws` server streaming `GDFB`/`GDAU` + `GDIN`) |

## Media Wire Format (`GDFB` / `GDAU`)

All multi-byte integers are little-endian:

- **`GDFB` (12-byte header):** `"GDFB"` (4B) | `width: u32` (4B) | `height: u32` (4B) | `rgba: u8[w * h * 4]` (`1 <= w, h <= 4096`, payload `<= 16 MiB`).
- **`GDAU` (12-byte header):** `"GDAU"` (4B) | `sample_rate: u32` (4B) | `channels: u16` (2B) | `reserved: u16 = 0` (2B) | `pcm: i16[]` (`1 <= rate <= 192_000`, `1 <= ch <= 8`, `pcm.len() <= 262_144`, `pcm.len() % ch == 0`).
- **`GDIN` (12 bytes fixed):** `"GDIN"` (4B) | `buttons: u32` (4B, `ButtonMask` bits: `UP..R` = `0..11`) | `reserved: u32 = 0` (4B).

## 38-Platform Catalog & Honest Maturity

Summary: **16 `Full`**, **0 `CoreOnly`**, **22 `CatalogOnly`** (38 total).

| # | `PlatformId` | Name | CPU | Clock (Hz) | Resolution | Audio (Hz) | Maturity |
| ---: | --- | --- | --- | ---: | --- | ---: | --- |
| 1 | `Chip8` | CHIP-8 | CHIP-8 VM | 600 | 64x32 | 48,000 | `Full` |
| 2 | `SuperChip` | SUPER-CHIP | SUPER-CHIP 1.1 VM | 1,200 | 128x64 | 48,000 | `Full` |
| 3 | `Atari2600` | Atari 2600 | MOS 6507 | 1,193,182 | 160x192 | 31,400 | `Full` |
| 4 | `Atari5200` | Atari 5200 | MOS 6502C | 1,789,773 | 320x192 | 48,000 | `Full` |
| 5 | `Atari7800` | Atari 7800 | MOS 6502C (SALLY) | 1,789,773 | 320x240 | 48,000 | `Full` |
| 6 | `AtariLynx` | Atari Lynx | WDC 65SC02 | 4,000,000 | 160x102 | 48,000 | `CatalogOnly` |
| 7 | `Intellivision` | Intellivision | GI CP1610 | 894,886 | 160x192 | 48,000 | `CatalogOnly` |
| 8 | `ColecoVision` | ColecoVision | Zilog Z80A | 3,579,545 | 256x192 | 48,000 | `Full` |
| 9 | `Vectrex` | Vectrex | Motorola 68A09 | 1,500,000 | 330x410 | 48,000 | `CatalogOnly` |
| 10 | `Odyssey2` | Odyssey 2 | Intel 8048 | 5,370,000 | 160x200 | 48,000 | `CatalogOnly` |
| 11 | `Msx1` | MSX1 | Zilog Z80A | 3,579,545 | 256x192 | 48,000 | `Full` |
| 12 | `Msx2` | MSX2 | Zilog Z80A | 3,579,545 | 512x212 | 48,000 | `Full` |
| 13 | `Sg1000` | Sega SG-1000 | Zilog Z80A | 3,579,545 | 256x192 | 48,000 | `Full` |
| 14 | `Sms` | Sega Master System | Zilog Z80A | 3,579,545 | 256x192 | 48,000 | `Full` |
| 15 | `GameGear` | Sega Game Gear | Zilog Z80A | 3,579,545 | 160x144 | 48,000 | `Full` |
| 16 | `Genesis` | Sega Genesis / Mega Drive | Motorola 68000 | 7,670,454 | 320x224 | 48,000 | `CatalogOnly` |
| 17 | `SegaCd` | Sega CD / Mega-CD | Motorola 68000 (dual) | 12,500,000 | 320x224 | 44,100 | `CatalogOnly` |
| 18 | `Sega32x` | Sega 32X | Dual Hitachi SH-2 + M68000 | 23,011,361 | 320x224 | 48,000 | `CatalogOnly` |
| 19 | `Saturn` | Sega Saturn | Dual Hitachi SH-2 | 28,636,360 | 320x224 | 44,100 | `CatalogOnly` |
| 20 | `Dreamcast` | Sega Dreamcast | Hitachi SH-4 | 200,000,000 | 640x480 | 44,100 | `CatalogOnly` |
| 21 | `Nes` | Nintendo Entertainment System | Ricoh 2A03 (MOS 6502) | 1,789,773 | 256x240 | 48,000 | `Full` |
| 22 | `Fds` | Famicom Disk System | Ricoh 2A03 (MOS 6502) | 1,789,773 | 256x240 | 48,000 | `Full` |
| 23 | `Snes` | Super Nintendo | Ricoh 5A22 (WDC 65816) | 3,579,545 | 256x224 | 32,000 | `CatalogOnly` |
| 24 | `N64` | Nintendo 64 | NEC VR4300 (MIPS III) | 93,750,000 | 320x240 | 48,000 | `CatalogOnly` |
| 25 | `GameCube` | Nintendo GameCube | IBM Gekko (PowerPC 750CXe) | 486,000,000 | 640x480 | 48,000 | `CatalogOnly` |
| 26 | `Wii` | Nintendo Wii | IBM Broadway (PowerPC) | 729,000,000 | 640x480 | 48,000 | `CatalogOnly` |
| 27 | `GameBoy` | Game Boy | Sharp SM83 | 4,194,304 | 160x144 | 48,000 | `Full` |
| 28 | `GameBoyColor` | Game Boy Color | Sharp SM83 (dual-speed) | 8,388,608 | 160x144 | 48,000 | `Full` |
| 29 | `VirtualBoy` | Virtual Boy | NEC V810 | 20,000,000 | 384x224 | 41,700 | `CatalogOnly` |
| 30 | `Gba` | Game Boy Advance | ARM7TDMI | 16,777,216 | 240x160 | 32,768 | `Full` |
| 31 | `Nds` | Nintendo DS | ARM946E-S + ARM7TDMI | 67,108,864 | 256x384 | 32,768 | `CatalogOnly` |
| 32 | `PcEngine` | PC Engine / TurboGrafx-16 | Hudson HuC6280 | 7,159,090 | 256x224 | 48,000 | `CatalogOnly` |
| 33 | `PcEngineCd` | PC Engine CD | Hudson HuC6280 | 7,159,090 | 256x224 | 44,100 | `CatalogOnly` |
| 34 | `NeoGeo` | Neo Geo AES / MVS | Motorola 68000 | 12,000,000 | 320x224 | 48,000 | `CatalogOnly` |
| 35 | `NeoGeoPocket` | Neo Geo Pocket | Toshiba TLCS-900H | 6,144,000 | 160x152 | 48,000 | `CatalogOnly` |
| 36 | `WonderSwan` | WonderSwan | NEC V30 MZ | 3,072,000 | 224x144 | 24,000 | `CatalogOnly` |
| 37 | `Ps1` | PlayStation | LSI R3000A (MIPS I) | 33,868,800 | 320x240 | 44,100 | `CatalogOnly` |
| 38 | `Psp` | PlayStation Portable | Allegrex (MIPS32 R2) | 333,000,000 | 480x272 | 44,100 | `CatalogOnly` |

## Verification

```bash
(cd platforms && \
  cargo fmt --all -- --check && \
  cargo clippy --workspace --all-targets --offline -- -D warnings && \
  cargo check --workspace --exclude gndli-plat-cli --target wasm32-unknown-unknown --offline && \
  cargo test --workspace --offline -- --test-threads=2 && \
  cargo-deny --config ../deny.toml --offline check licenses bans sources)
python3 scripts/lint_hygiene.py
```
