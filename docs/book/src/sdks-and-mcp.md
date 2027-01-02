# Python, C11, Browser & MCP Agents

Gondeli's emulation, rehosting, instrumentation, and analysis engines can be driven from Python, C11, Rust, a standalone browser WebAssembly workbench, or an MCP-compatible AI agent.

## Python SDK (`python/gndli`)

The [python/](https://github.com/domenukk/gondeli/blob/main/python/README.md) package wraps `libgndli_ffi` via standard-library `ctypes` (Python 3.10+, zero third-party dependencies, full PEP 561 type hints):

```bash
cargo build --release -p gndli-ffi
pip install -e python
```

### Emulation, Sanitizers, Taint & Fast Snapshot Reset

`Emulator` exposes hooks (`hook_code`, `hook_mem`, `hook_syscall`, `hook_userop`), binary-only sanitizers (`set_sanitizers`), byte-exact taint tracking, ELF loading (`load_elf`), and dirty-page snapshot resets (~1 µs restore):

```python
from gndli import Assembler, Emulator, Perm, TaintMode

with Emulator("x86_64") as emu:
    emu.mem_map(0x10000, 0x4000, Perm.RWX)
    emu.mem_map(0x20000, 0x4000, Perm.RW)

    code, _ = Assembler("x86_64").asm(
        "movzx eax, byte ptr [rdi]; imul eax, eax, 7; hlt",
        addr=0x10000,
    )
    emu.mem_write(0x10000, code)
    emu.set_taint_mode(TaintMode.BITEXACT)
    emu.set_jit(True)

    # Record dirty pages once so each iteration restores only touched RAM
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

For full-system boards, custom Python MMIO peripherals (`add_mmio`), Linux boot (`boot_linux`), multi-chip time travel (`Machine.start_ttd()`), and multi-machine clusters (`World.reverse_quantum()`), see [python/README.md](https://github.com/domenukk/gondeli/blob/main/python/README.md) and [GDB & Time-Travel Reverse Debugging](debugging-and-ttd.md).

### Safe Mode for Untrusted Binaries & Lua Hooking (`Emulator`)

Pass `safe_mode=True` (enforcing the exact same fail-closed invariants as `gndli --secure`: pure Tier-0 interpreter only, zero host FS, zero host network, hard resource caps, and `LuaSandbox::secure()`) together with optional `rootfs`, `net_mode`, `max_steps`, `timeout_ms`, `max_ram_mb`, `max_vfs_mb`, and `lua_script`:

```python
from gndli import Emulator

with Emulator(
    "x86_64",
    safe_mode=True,
    rootfs="/path/to/alpine.tar.gz",
    net_mode="mock",
    max_steps=5_000_000,
    timeout_ms=5_000,
    max_ram_mb=64,
    max_vfs_mb=32,
    lua_script="""
function on_syscall(emu, ev)
  if ev.name == "getuid" then return { return_val = 0 } end
end
""",
) as emu:
    emu.load_elf(elf_bytes, argv=["/bin/sample"])
    res = emu.run()
    stdio = emu.linux_stdio()
```

Under `safe_mode=True`, calling `emu.set_jit(True)`, passing `net_mode="host"`, or enabling host filesystem access raises `GndliError` immediately (fail-closed).

### `Session`, Assembly & Disassembly

```python
from gndli import Assembler, Disassembler, Session

with Assembler("x86_64") as asm, Disassembler("x86_64", detail=True) as dis:
    code, count = asm.asm("push rbp; mov rbp, rsp; mov eax, 42; pop rbp; ret", addr=0x401000)
    for insn in dis.disasm(code, addr=0x401000):
        print(f"{insn.address:#x}: {insn.mnemonic} {insn.op_str} (writes={insn.regs_write})")

with Session() as sess:
    sess.load_bytes(code, {"arch": "x86_64", "endian": "little", "base": 0x401000, "auto_isa": False})
    sess.set_symbol(0x401000, "verify_frame_crc")
    hits = sess.pattern_scan("b8 2a ?? 00")
    info = sess.call_mcp("project", {"action": "info"})
```

## C11 Shared & Static Library (`gondeli.h`)

C and C++ callers link against `libgndli_ffi` via [crates/gndli-ffi/include/gondeli.h](https://github.com/domenukk/gondeli/blob/main/crates/gndli-ffi/include/gondeli.h). Objects use opaque 64-bit generational handles (`gndli_handle_t`), per-thread errors come from `gndli_last_error()`, and returned JSON buffers are released with `gndli_string_free()`:

```c
#include <inttypes.h>
#include <stdio.h>
#include "gondeli.h"

int main(void) {
    uint64_t emu = GNDLI_HANDLE_INVALID;
    /* Pass "" for sleigh_dir to use the bundled Tier-1 processor specs. */
    if (gndli_emu_new("", NULL, "x86_64", NULL, &emu) != GNDLI_OK) {
        fprintf(stderr, "init failed: %s\n", gndli_last_error());
        return 1;
    }

    const uint8_t code[] = { 0xb8, 0x2a, 0x00, 0x00, 0x00, 0xf4 }; /* mov eax, 42; hlt */
    char *report = NULL;
    uint64_t rax = 0;

    if (gndli_emu_mem_map(emu, 0x10000, 0x1000, GNDLI_PERM_RWX) == GNDLI_OK &&
        gndli_emu_mem_write(emu, 0x10000, code, sizeof(code)) == GNDLI_OK &&
        gndli_emu_set_pc(emu, 0x10000) == GNDLI_OK &&
        gndli_emu_run(emu, 100, &report) == GNDLI_OK &&
        gndli_emu_reg_read(emu, "RAX", &rax, NULL) == GNDLI_OK) {
        printf("RAX=%" PRIu64 " report=%s\n", rax, report);
        gndli_string_free(report);
    } else {
        fprintf(stderr, "run failed: %s\n", gndli_last_error());
    }

    gndli_emu_free(emu);
    return 0;
}
```

```bash
cc -std=c11 -Icrates/gndli-ffi/include example.c \
  -Ltarget/release -lgndli_ffi -Wl,-rpath,'$ORIGIN/target/release' -o example
```

## Browser WebAssembly Workbench (`gndli-web`)

The analysis and emulation engine compiles to `wasm32-unknown-unknown` and runs locally inside a browser Web Worker (Wasm-in-Wasm JIT execution, full-system board serial/framebuffer consoles, disassembly, `GNDQL` queries, and optional C11/Rust decompilation) with no server-side execution and no external CDN requests:

```bash
rustup target add wasm32-unknown-unknown
cargo build -p gndli-web --target wasm32-unknown-unknown --release
gndli web --no-decompile --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm
```

Open `http://127.0.0.1:8080` in any modern browser.

## MCP Server for Agents (`gndli serve mcp`)

`gndli serve mcp` (or the `gndli-mcp` symlink) exposes Gondeli over line-delimited stdio JSON-RPC 2.0 using the Model Context Protocol.

### Client Configuration (Non-Decompiling Default)

Add Gondeli to any MCP client config, passing `--no-decompile` whenever decompilation is not permitted (and `--secure` to enforce strict in-process lockdown):

```json
{
  "mcpServers": {
    "gondeli": {
      "command": "/path/to/gndli",
      "args": ["serve", "mcp", "--no-decompile"]
    }
  }
}
```

### Tool Profiles & Policy Flags

- **Default compact profile (`--profile v2`):** exposes 16 grouped tools (`project`, `inspect`, `disasm`, `decomp`, `mutate`, `query`, `verify`, `emu`, `sys`, `world`, `patch`, `diff`, `source`, `agents`, `export`, `fuzz`) to keep agent context windows small. Under `--no-decompile`, `decomp` and decompilation-only sub-actions are automatically omitted from `tools/list` and rejected on `tools/call`.
- **Flat & Ghidra-compatible profiles:** pass `--profile full` for 31 individual tools, or `--profile ghidra-compat` for Ghidra-style tool names.
- **Scoped tool groups:** pass `--tools core,dynamic,query,patch,agents` (or `static`, `decomp`) to expose only the groups needed:

```bash
gndli serve mcp --no-decompile --tools core,dynamic,query,patch,agents
```

### Recommended Agent Workflows

Two built-in MCP prompts work end-to-end under `--no-decompile`:

- **`firmware_bringup`:** guides an agent through loading unknown firmware with `agents(action="loader_analyze" | "loader_plan")`, inspecting decode gaps with `disasm(action="pcode" | "ir")`, extending or fixing individual instructions mid-run with `agents(action="spec_synth", apply=true)` / `submit_spec_fixup` (`patch_constructor`) + `apply_fixup_and_reload` (or Lua `gndli.on_userop`), synthesizing MMIO stubs and starter `cit-lua`/`.slaspec` skeletons with `agents(action="rehost", export_skeleton=true)`, and booting with `sys(action="boot", kasan=true)`.
- **`dynamic_bug_hunt`:** combines `emu(action="run", sanitize="asan,msan,tsan,ubsan,lsan", taint=true)` and `sys(action="boot", kasan=true, kmsan=true)`, in-memory ELF64 instrumentation via `patch(action="rewrite")` (`stack_canary`, `return_address_guard`, or `custom_machine_code`), `fuzz`, and `query(action="cwe_scan", promote_f3=true, ground_identifiers=true)`.

Key dynamic & non-decompiling tool actions:

| Tool | Actions / Parameters |
| --- | --- |
| `emu` | `run` (`sanitize`, `taint`, `lua_script`, `lua_memfs`), `snapshot`, `ttd`, `symbiosis`, `drcov` |
| `sys` | `boot` (`board` incl. `arm_virt`, `kasan`, `kmsan`, `ktsan`, `kmemleak`, `record_ttd`, `max_steps`, `timeout_ms`, `max_ram_mb`, `num_cpus`, `exec_mode` incl. `el2`/`pkvm`/`mttcg`, `attack`, `lua_script`, `lua_memfs`; `--tap`/`--slirp`/`--share-9p` rejected in `--secure`), `world_run` |
| `world` | `load_spec`, `run_quanta`, `step_*`, `pause_*`/`resume_*`, `set_link_profile`, `snapshot*`/`restore*`, `serial_read`/`serial_write` |
| `patch` | Strictly in-memory (read-only on host disk): `rewrite`, `asm`, `caves`, `preview`, `apply`, `inject`, `detour`, `nop` |
| `agents` | `loader_analyze`, `loader_plan`, `spec_synth`, `submit_loader_fixup`, `submit_spec_fixup`, `apply_fixup_and_reload`, `rehost`, `wavefront_*`, `deobf_probe`, `deobf_dyn`, `compile_repair` |
| `diff` | `diff` (`mode="fast" \| "bsim"`), `diff_blocks`, `migrate` |
| `query` | `gndql`, `cwe_scan` (`promote_f3`, `ground_identifiers`), `sarif`, `cpg_slice`, `rop`, `crypto_scan`, `symbex`, `taint_concolic`, `api_hash`, `fleet` |

Untrusted strings returned from binaries (symbol names, strings, comments) are scrubbed of control sequences, Unicode bidi overrides, zero-width invisibles, and prompt-delimiter tokens before crossing the MCP boundary.

## Real-Time Team Collaboration (`gndli collab`)

Share annotations live across analysts or agents working on the same `.gndli` project via the loopback WebSocket relay backed by automatic three-way `jj` merges:

```bash
export GNDLI_COLLAB_TOKEN="replace-with-random-secret"
gndli collab --project ./proj --require-origin --allow-origin http://127.0.0.1:8080
```
