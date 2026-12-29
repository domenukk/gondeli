# Python, C11, Browser & MCP

All of Gondeli's static and dynamic engines can be driven programmatically from Python, C11, Rust, a browser WebAssembly UI, or an MCP-compatible AI coding/reversing agent.

## Python SDK (`python/gndli`)

The [python/](https://github.com/domenukk/gondeli/blob/main/python/README.md) package wraps `libgndli_ffi` via standard-library `ctypes` (Python 3.10+, zero third-party pip dependencies, full PEP 561 type hints):

```bash
cargo build --release -p gndli-ffi
pip install -e python
```

### Drop-In Assembly, Disassembly & Static Analysis

```python
from gndli import Assembler, Disassembler, Session

# Keystone / Capstone-style assembly and disassembly
with Assembler("x86_64") as asm, Disassembler("x86_64", detail=True) as dis:
    code, count = asm.asm("push rbp; mov rbp, rsp; mov eax, 42; pop rbp; ret", addr=0x401000)
    for insn in dis.disasm(code, addr=0x401000):
        print(f"{insn.address:#x}: {insn.mnemonic} {insn.op_str} (writes={insn.regs_write})")

# ProgramDb session: symbols, masked byte-pattern search, decompilation, and queries
with Session() as sess:
    sess.load_bytes(code, {"arch": "x86_64", "endian": "little", "base": 0x401000, "auto_isa": False})
    sess.set_symbol(0x401000, "compute_tag")
    hits = sess.pattern_scan("b8 2a ?? 00")
```

### Scripted Emulation, Hooks & Fast Snapshot Fuzzing

`Emulator` exposes Unicorn/Qiling-style hooks (`hook_code`, `hook_mem`, `hook_syscall`, `hook_userop`), binary-only sanitizers, taint tracking, and dirty-page snapshot resets (~1 µs restore):

```python
from gndli import Assembler, Emulator, Perm, TaintMode

with Emulator("x86_64") as emu:
    emu.mem_map(0x10000, 0x4000, Perm.RX)
    emu.mem_map(0x20000, 0x4000, Perm.RW)

    code, _ = Assembler("x86_64").asm(
        "movzx eax, byte ptr [rdi]; imul eax, eax, 7; hlt",
        addr=0x10000,
    )
    emu.mem_write(0x10000, code)
    emu.set_taint_mode(TaintMode.BITEXACT)
    emu.set_jit(True)

    # Record dirty pages once so each fuzz iteration restores only touched RAM
    emu.begin_dirty_log()
    for byte_val in range(256):
        emu.pc = 0x10000
        emu.reg_write("RDI", 0x20000)
        emu.mem_write(0x20000, bytes([byte_val]))
        emu.taint_mem(0x20000, 1, 0xFF)
        emu.run(100)
        assert emu.get_reg_taint("RAX") != 0
        emu.restore_dirty(keep_active=True)
```

Multi-chip boards and network worlds are available through `Machine`, `Chip`, `MachineTtd`, and `World`.

## C11 Shared & Static Library (`gondeli.h`)

C and C++ callers link against `libgndli_ffi` using [crates/gndli-ffi/include/gondeli.h](https://github.com/domenukk/gondeli/blob/main/crates/gndli-ffi/include/gondeli.h). Objects use opaque 64-bit generational handles (`gndli_handle_t`), errors are retrieved per-thread with `gndli_last_error()`, and returned JSON buffers are released with `gndli_string_free()`:

```c
#include <stdio.h>
#include "gondeli.h"

int main(void) {
    uint64_t dis = GNDLI_HANDLE_INVALID;
    /* Pass "" for sleigh_dir to use the built-in processor specs. */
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

```bash
cc -std=c11 -Icrates/gndli-ffi/include example.c \
  -Ltarget/release -lgndli_ffi -Wl,-rpath,'$ORIGIN/target/release' -o example
```

## Browser WebAssembly Workbench (`gndli-web`)

The entire analysis and emulation engine compiles to `wasm32-unknown-unknown` and runs locally inside a browser Web Worker (including disassembly, C11/Rust decompilation, `GNDQL` queries, Wasm-in-Wasm JIT execution, and full-system board serial/framebuffer consoles) with no server-side execution and no external CDN requests:

```bash
rustup target add wasm32-unknown-unknown
cargo build -p gndli-web --target wasm32-unknown-unknown --release
gndli web --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm
```

Open `http://127.0.0.1:8080` in any modern browser.

## MCP Server for Coding & Reversing Agents (`gndli serve mcp`)

`gndli serve mcp` (or the `gndli-mcp` symlink) exposes Gondeli over stdio JSON-RPC using the Model Context Protocol.

### Client Configuration Example

Add Gondeli to Claude Desktop, Gemini CLI, Cursor, or any MCP client config:

```json
{
  "mcpServers": {
    "gondeli": {
      "command": "/path/to/gndli",
      "args": ["serve", "mcp"]
    }
  }
}
```

### Tool Profiles & Policy Flags

- **Default compact profile (`--profile v2`):** exposes 16 grouped tools (`project`, `inspect`, `disasm`, `decomp`, `mutate`, `query`, `verify`, `emu`, `sys`, `world`, `patch`, `diff`, `source`, `agents`, `export`, `fuzz`) so agent context windows stay small.
- **Flat & Ghidra-compatible profiles:** pass `--profile full` for 31 individual tools, or `--profile ghidra-compat` for drop-in Ghidra MCP tool names (`decompile_function`, `rename_function`, `list_functions`, etc.).
- **Dynamic-only or locked-down agents:** combine `--tools core,static,query`, `--no-decompile`, or `--secure` to restrict what the agent can invoke:

```bash
gndli serve mcp --tools core,static,query --no-decompile --secure
```

Untrusted strings extracted from binaries (symbol names, strings, comments) are automatically scrubbed of terminal control sequences, Unicode bidi overrides, and prompt-delimiter tokens before returning over MCP.

## Real-Time Team Collaboration (`gndli collab`)

To share annotations live across multiple analysts or agents working on the same `.gndli` project, run the loopback WebSocket relay backed by automatic three-way `jj` merges:

```bash
export GNDLI_COLLAB_TOKEN="replace-with-random-secret"
gndli collab --project ./proj --require-origin --allow-origin http://127.0.0.1:8080
```
