# SDKs, Browser Workbench, and MCP

Beyond the `gndli` CLI, Gondeli exposes a zero-dependency Python SDK, a panic-safe C11 shared library, a zero-import WebAssembly workbench, a strongly-typed async MCP server, and a WebSocket collaboration relay.

## Python SDK (`python/gndli`)

The `gndli` package in [python/](https://github.com/domenukk/gondeli/blob/main/python/README.md) targets Python 3.10+ using `ctypes` with zero third-party runtime dependencies and full PEP 561 type annotations (`py.typed`).

Build the shared library and install the package in editable mode:

```bash
cargo build --release -p gndli-ffi
pip install -e python
```

The loader locates `libgndli_ffi` automatically from `GNDLI_FFI_LIB`, `$CARGO_TARGET_DIR/{release,debug}`, or `target/{release,debug}`. Bundled Tier-1 specs are included by default; set `GONDELI_SLEIGH_DIR` (or pass `sleigh_dir=`) for the remaining Ghidra architectures.

```python
from gndli import Assembler, Disassembler, Emulator, Perm, Session, World, check_no_rwx

# Assemble and disassemble with P-Code-derived details
with Assembler("x86_64") as ks, Disassembler("x86_64", detail=True) as cs:
    code, count = ks.asm("mov eax, 42; ret", addr=0x1000)
    insns = cs.disasm(code, addr=0x1000)
    assert count == 2 and insns[0].mnemonic.lower() == "mov"

# Static analysis session
with Session() as sess:
    sess.load_bytes(code, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
    sess.set_symbol(0x1000, "answer")
    hits = sess.pattern_scan("b8 2a ?? 00")
    info = sess.call_mcp("project", {"action": "info"})

# User-mode W^X JIT emulator with dirty-page restore
with Emulator("x86_64") as emu:
    emu.mem_map(0x10000, 0x4000, Perm.RWX)
    prog, _ = Assembler("x86_64").asm("mov eax, 42; hlt", addr=0x10000)
    emu.mem_write(0x10000, prog)
    emu.pc = 0x10000
    emu.begin_dirty_log()
    emu.set_jit(True)
    emu.run(100)
    assert emu.reg_read("RAX") == 42 and check_no_rwx() == 0
    emu.restore_dirty(keep_active=False)

# Multi-machine WorldRuntime
with World.from_spec({"quantum_ps": 1000, "stopped": False}) as world:
    world.run_quanta(2)
```

Primary classes: `Disassembler` / `Insn` / `disasm_bytes`, `Assembler` / `assemble`, `Session`, `Emulator` / `EmuSnapshot`, `Machine` / `Chip` / `MachineSnapshot` / `MachineTtd`, and `World` / `WorldSnapshot` / `WorldSubSnapshot`.

## C11 FFI (`gondeli.h`)

`gndli-ffi` builds as `cdylib` and `rlib` and publishes a strict C11 header at [crates/gndli-ffi/include/gondeli.h](https://github.com/domenukk/gondeli/blob/main/crates/gndli-ffi/include/gondeli.h) (`GNDLI_ABI_VERSION == 1`, verified in CI with `cc -std=c11 -Werror -pedantic -Wall -Wextra`).

Key safety contracts:

- All objects are referenced through opaque 64-bit ABA-immune generational handles (`gndli_handle_t`), never raw Rust pointers. Handle `0`, stale handles, double-frees, and wrong-kind handles return `GNDLI_ERR_INVALID_HANDLE`.
- Distinct handles are safe across threads; operations on the same handle are serialized internally.
- Panics are caught at the FFI boundary and mapped to `GNDLI_ERR_PANIC` (`-99`). Thread-local error strings are read via `gndli_last_error()`.
- Heap strings returned via `out_json` must be freed with `gndli_string_free()` (NULL-safe, double-free-safe, and ignores untracked pointers). Single transfers are capped at `GNDLI_MAX_FFI_BYTES` (256 MiB).

```c
#include <stdio.h>
#include "gondeli.h"

int main(void) {
    uint64_t dis = GNDLI_HANDLE_INVALID;
    /* Empty sleigh_dir uses the bundled Tier-1 gndli-specs archive. */
    if (gndli_disasm_new("", NULL, "x86_64", GNDLI_DISASM_MODE_DEFAULT, &dis) != GNDLI_OK) {
        fprintf(stderr, "init failed: %s\n", gndli_last_error());
        return 1;
    }

    const uint8_t code[] = { 0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3 };
    char *json = NULL;
    if (gndli_disasm_bytes_json(dis, 0x1000, code, sizeof(code), NULL, &json) == GNDLI_OK) {
        puts(json);
        gndli_string_free(json);
    }

    gndli_disasm_free(dis);
    return 0;
}
```

Compile and link against `target/release`:

```bash
cc -std=c11 -Icrates/gndli-ffi/include example.c -Ltarget/release -lgndli_ffi -Wl,-rpath,'$ORIGIN/target/release' -o example
```

## Rust Crate Embedding

Library crates can also be embedded directly from Rust. For example, assembling without external `.sla` files using `gndli-sleigh`:

```rust
use gndli_core::ArchId;
use gndli_sleigh::Assembler;

let asm = Assembler::new(ArchId::X86_64);
let out = asm.assemble(0x1000, "mov eax, 42; ret")?;
assert_eq!(out.statement_count, 2);
```

See the [Rust API Reference](https://domenukk.github.io/gondeli/api/gndli_core/index.html) for full module documentation across all 17 crates.

## Browser WebAssembly Workbench (`gndli-web`)

`gndli-web` compiles `L0` through `L4` (including `gndli-emu`, the `cit::wasm` JIT, `gndli-sys`, `WorldRuntime`, and `gndli-query`) into a zero-import `wasm32-unknown-unknown` binary with 20 linear-memory exports. CI asserts `imports == 0` and `exports == 20` on every build. All `unsafe` code is confined to `crates/gndli-web/src/abi.rs`.

The TypeScript frontend in `crates/gndli-web/web/` has zero CDN assets and zero npm runtime dependencies:

- Runs lifting, decompilation, emulation, Wasm-in-Wasm JIT, and full-system/world execution in an off-main-thread Web Worker.
- Caches compiled `.gisa` specs in IndexedDB keyed by language ID and BLAKE3 `ETag`.
- Renders ANSI serial consoles (`GDTX`), VirtIO/SimpleFb RGBA frames (`GDFB`), audio (`GDAU`), and keyboard/pointer/gamepad input (`GDKB`, `GDPT`, `GDIN`).

```bash
rustup target add wasm32-unknown-unknown
cargo build -p gndli-web --target wasm32-unknown-unknown --release
gndli web --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm
```

`gndli web` binds to `127.0.0.1:8080` by default and emits strict `CSP` (`default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'`), `COOP`/`COEP`/`CORP`, `X-Frame-Options: DENY`, `nosniff`, `Host` validation, gzip caching, and BLAKE3 `ETag` / `304` responses.

## Async MCP Server (`gndli serve mcp`)

`gndli-agent` provides an async stdio JSON-RPC 2.0 MCP server backed by `tokio`, `llm-tool`, `llm-tool-mcp`, and `schemars`.

```bash
# Compact v2 profile (16 orthogonal composite tools, default on serve mcp and gndli-mcp)
gndli serve mcp

# Restrict tool groups (e.g., omit decomp for clean-room static workflows)
gndli serve mcp --tools core,static,query --no-decompile --secure

# Switch to full (31 flat tools) or ghidra-compat profiles
gndli serve mcp --profile full
gndli serve mcp --profile ghidra-compat
```

The 16 `v2` composite tools are `project`, `inspect`, `disasm`, `decomp`, `mutate`, `query`, `verify`, `emu`, `sys`, `world`, `patch`, `diff`, `source`, `agents`, `export`, and `fuzz`.

Security and wire guarantees:

- **Boundary sanitization:** `OutputSanitization::SanitizeTokens` strips C0/C1 control characters (keeping `\n` and `\t`), Unicode bidi overrides/isolates, zero-width invisibles, and tag characters, and neutralizes prompt-injection delimiter tokens on `tools/call` and `resources/read` outputs without mutating `ProgramDb` or CLI output.
- **Compact JSON:** `Deflate-D` strips `null`, `[]`, and `{}` fields by default; pass `"compact": false` in tool arguments to opt out.
- **Cancellation:** `notifications/cancelled` records `params.requestId` without emitting a response.

## WebSocket Collaboration Relay

`gndli collab` (or `gndli serve collab`) runs an RFC 6455 loopback WebSocket relay (default `127.0.0.1:8765`) for shared `jj-lib` reverse-engineering sessions:

```bash
export GNDLI_COLLAB_TOKEN="replace-with-strong-random-token"
gndli collab --project ./proj --require-origin --allow-origin http://127.0.0.1:8080
```

When `--project` is provided, pushes persist through `WAL -> TOML -> jj` with a BLAKE3-authenticated `.gndli/relay/ws.wal`. Disjoint semantic edits auto-merge into a two-parent `jj` commit; true conflicts are parked on a sibling `conflict/<client>-r<base>-<seq>` bookmark and broadcast as `conflict_notice` so edits are never silently discarded. Subscribed peers also receive `presence`, `cursor`, and `heartbeat_ack` events. Under `--secure`, `--project` and `--allow-non-loopback` are rejected and every upgrade returns `403 Forbidden`.
