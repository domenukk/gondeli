# Gondeli Browser Workbench (`gndli-web`)

Static TypeScript frontend for `gndli-web` with zero external CDN assets, zero npm runtime dependencies, strict Content-Security-Policy compliance, and a zero-import `wasm32-unknown-unknown` engine (`gndli_web.wasm`).

## Overview

- **Off-thread Web Worker (`src/worker.ts`, `src/worker_client.ts`):** Runs binary loading, disassembly, C11/Rust decompilation, user-mode emulation, Wasm-in-Wasm JIT compilation, full-system VM boot, and multi-machine `WorldRuntime` execution off the UI thread.
- **IndexedDB spec cache (`src/idb_cache.ts`):** Caches compiled `.gisa` processor specs locally by language ID and `ETag`, auto-loading the matching architecture when you drop an ELF, PE, Mach-O, or firmware image into the page.
- **Browser Wasm-in-Wasm JIT (`src/wasm_jit.ts`):** Compiles hot guest blocks into standalone WebAssembly modules sharing linear memory and software TLB state with `gndli_web.wasm`, invalidating automatically on self-modifying code or snapshot restores.
- **VM console, display, and World view (`src/vm_panel.ts`, `src/player.ts`, `src/terminal.ts`, `src/world_panel.ts`):** Boots Linux/bare-metal boards locally in the browser or connects to `gndli sys --workbench-ws` / `gndli world serve` with an ANSI serial terminal, VirtIO framebuffer/audio/input forwarding, and interactive multi-machine topology inspection.

## Building & Running

Compile the WebAssembly module (and re-emit `.js` if you edit `src/*.ts`):

```bash
rustup target add wasm32-unknown-unknown
cargo build -p gndli-web --target wasm32-unknown-unknown --release
tsc -p crates/gndli-web/web/tsconfig.json
```

Serve locally on `127.0.0.1:8080` with `gndli web`:

```bash
cargo run --release -p gndli-cli -- web \
  --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm
```

Pass `--isa-dir /path/to/Ghidra/Processors` if you want on-demand `.gisa` serving for non-cached architectures.
