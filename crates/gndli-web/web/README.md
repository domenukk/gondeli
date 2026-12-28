# Gondeli WebAssembly Workbench

Self-contained static frontend for `gndli-web` with zero external CDN dependencies, zero npm runtime dependencies, strict CSP compliance (no inline styles or HTML injection sinks), and a zero-import `wasm32-unknown-unknown` module.

## Architecture

- **Web Worker (`src/worker.ts`, `src/worker_client.ts`):** Runs `GondeliWasm`, `.gisa` loading, disassembly/decompilation, emulation, Wasm-in-Wasm JIT, and full-system VM execution off the main thread with zero-copy `ArrayBuffer` transfers. Falls back directly to `GondeliWasm` when `Worker` is absent (such as Node.js tests).
- **ISA Caching (`src/idb_cache.ts`):** Caches `.gisa` blobs in IndexedDB keyed by `language_id` + `ETag` (with in-memory fallback when IndexedDB is unavailable). Fetches optional `/isa/index.json` and `/kernels/index.json` catalogs when served by `gndli web`, and auto-loads matching `.gisa` files after probing a dropped binary.
- **Wasm-in-Wasm JIT (`src/wasm_jit.ts`):** Tracks hot `(pc_lo, pc_hi, ctx_w0)` blocks, compiles them via `gndli_jit_compile`, instantiates against `gndli_web.wasm`'s exported `memory` and helper exports, refreshes `regs_ptr`/`tlb_ptr` on every `sync_in`, and invalidates cached blocks on `smc_epoch` changes or reset/restore.
- **Display & Serial Console (`src/player.ts`, `src/keymap.ts`, `src/terminal.ts`, `src/vm_panel.ts`):** Supports both local Browser VM booting (`aarch64_virt`, `riscv64_virt`, `arm_virt`, `x86_64_pc`, `cortex_m33_tz`) and live `/workbench/ws` streaming (`GDFB`, `GDAU`, `GDTX`, `GDIN`, `GDKB`, `GDPT`), with a bounded 2,000-line ANSI-lite serial console (`textContent` + CSS classes) and `Display` / `Split` / `Console` layout toggles.

## TypeScript Frontend

Frontend sources live in `src/*.ts` (strict TypeScript) and emit ES2022 modules directly into this directory (`app.js`, `collab.js`, `dom.js`, `idb_cache.js`, `keymap.js`, `player.js`, `render.js`, `terminal.js`, `types.js`, `vm_panel.js`, `wasm.js`, `wasm_jit.js`, `worker.js`, `worker_client.js`):

```bash
tsc -p crates/gndli-web/web/tsconfig.json
```

Styling is split into `style.css` and `display.css` (both strictly under 1,000 LOC) with warm borderless light and dark themes.

## Build the Wasm Module

```bash
rustup target add wasm32-unknown-unknown
cargo build -p gndli-web --target wasm32-unknown-unknown --release
```

This produces `target/wasm32-unknown-unknown/release/gndli_web.wasm`.

## Serve Locally

Using the unified Gondeli CLI (defaults to `127.0.0.1:8080`, mapping `/gndli_web.wasm`, gzip, `ETag`, and optional `--isa-dir` / `--kernels-dir`):

```bash
gndli web \
  --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm \
  --isa-dir path/to/gisa
```

Or copy `gndli_web.wasm` next to `index.html` and serve this directory with any static HTTP server that sets `Content-Type: application/wasm` for `.wasm` files:

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory crates/gndli-web/web
```

Then open `127.0.0.1:8080` in a browser and drop (or select) an ELF/PE/Mach-O binary (and a `.gisa` ISA blob if hosting statically without `--isa-dir`).
