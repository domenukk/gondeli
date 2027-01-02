# Lua Scripting, Hooks & Custom Instructions

When built with `--features lua` (pure-Rust `cit-lua` portable interpreter) or `--features lua-jit` (`cit-lua` with its W^X Cranelift JIT), Gondeli embeds a sandboxed Lua 5.4 runtime for scripting dynamic execution without recompiling Rust:

- **Execution hooks (`gndli.hook_addr`, `gndli.hook_range`, `gndli.hook_block`):** inspect or mutate registers and memory, redirect control flow with `emu.set_pc`, stub out firmware routines, or capture Copy-on-Write snapshots mid-run.
- **On-the-fly custom instructions (`gndli.on_userop`):** implement missing vendor instructions, coprocessor registers, or SLEIGH `CALLOTHER` ops directly in Lua.
- **Syscall and trace callbacks (`on_syscall`, `on_insn`, `on_edge`):** intercept system calls or log instruction and indirect-branch traces.
- **Scripted MMIO peripherals (`on_read` / `on_write`):** model board peripherals with IRQ assertion, reset, and snapshot/restore callbacks on `gndli sys`.
- **Custom firmware transforms (`transform`):** add custom decoding or framing stages to `gndli unpack --transform lua:./script.lua`.

```bash
# Build gndli with non-JIT cit-lua (also works under --secure)
cargo build --release -p gndli-cli --features lua

# Or build gndli with JIT-accelerated cit-lua
cargo build --release -p gndli-cli --features lua-jit

# Attach a Lua script to user-mode or full-system runs
./target/release/gndli emu ./target.elf --jit --lua-script ./hooks.lua
./target/release/gndli sys riscv64_virt --image ./fw.bin --lua-script ./periph.lua --lua-fuel 2000000
```

## Sandbox, `--secure`, and Fuel Model

By default, `cit-lua` scripts run deterministically in hermetic isolation via `LuaSandbox::secure()`: `os.execute`, `os.exit`, `os.getenv`, `os.setlocale`, `io`, `package`, `require`, `debug`, `collectgarbage`, `load`, `loadfile`, `dofile`, `coroutine`, `string.dump`, and internal namespaces (`boajit`, `luafl`, `cit`, `jit`, `ffi`) are stripped or blocked, and `print(...)` is captured into the run report. Every callback invocation is bounded by deterministic instruction fuel (`--lua-fuel`, default `1,000,000`, capped at `10,000,000` in `--secure`) and memory caps (`16 MiB` default, `64 MiB` max in `--secure`) so a runaway loop terminates cleanly. Script files loaded from disk must be regular, non-symlink UTF-8 files up to `1 MiB`.

Under **`--secure`** and **`--secure-os`**, `--lua FILE`, `--lua-script FILE|INLINE`, and `--lua-memfs` (plus Python `Emulator(..., safe_mode=True, lua_script=...)` and inline MCP `lua_script`) are **allowed** across `gndli run`, `gndli emu`, and `gndli sys`: `cit-lua` executes strictly in pure-Rust `Interpreter` mode with zero JIT code generation and zero host disk I/O (under `--secure-os`, `--lua <file>` is bind-mounted read-only and inline `--lua-script` never touches host disk). Builds with `--features lua-jit`, `--lua-dir` host disk access, and MCP host-file `lua_path` are rejected under `--secure`.

## Untrusted Guest Hooking (`gndli run --secure --lua`)

When testing untrusted Linux binaries under `gndli run --secure` / `--secure-os` (or Python `gndli.Emulator`), a sandboxed Lua script can define any combination of guest hook callbacks to inspect, log, or deterministically override guest behavior:

| Callback | Signature | Capabilities |
| --- | --- | --- |
| `on_syscall` | `function(emu, ev)` | Inspect `ev.num`, `ev.name`, `ev.args`, `ev.pc`, read/write guest regs & memory via `emu`, or return `{ return_val = ... }` / `{ override_args = {...} }` / `{ abort = "msg" }` to spoof or block syscalls. |
| `on_mock_net` | `function(ev)` | Intercept `--net mock` socket operations (`ev.op`, `ev.fd`, `ev.addr`, `ev.port`, `ev.payload`) and return `{ inject_recv = "..." }` / `{ errno = -13 }` / `{ abort = "msg" }` to feed deterministic C2 or server responses without touching host sockets. |
| `on_insn` | `function(pc, mnemonic)` | Observe every executed instruction; return `false` or `"stop"` to halt execution cleanly. |
| `on_block` | `function(emu, addr)` | Observe every basic block entry (or register via `gndli.hook_block`). |
| `on_mem_read` / `on_mem_write` | `function(addr, size)` | Observe guest memory reads/writes; return `false` or `"stop"` to trap immediately. |
| `on_fault` | `function(pc, addr, size, is_write)` | Observe invalid/unmapped memory faults. |

```lua
-- Intercept outbound mock connections and spoof a deterministic server reply
function on_mock_net(ev)
  print("mock_net " .. ev.op .. " fd=" .. tostring(ev.fd))
  if ev.op == "recv" then
    return { inject_recv = "HTTP/1.0 200 OK\r\n\r\nSAFE_MOCK_BODY" }
  end
end

-- Override getuid() to return 0 and block execve of unexpected paths
function on_syscall(emu, ev)
  if ev.name == "getuid" then
    return { return_val = 0 }
  end
end
```

## Virtual & Scoped Filesystem (`--lua-memfs` and `--lua-dir`)

When a script needs Lua file I/O, helper modules, or coroutines, pass one of two mutually exclusive opt-in flags on `gndli emu` or `gndli sys` (both keep `debug`, `string.dump`, `collectgarbage`, binary chunk loading via `load(..., "b")`, `os.execute`, `os.exit`, and `io.popen` disabled; stackful `coroutine.create` fiber execution additionally requires `--features lua-jit` on native targets):

- **`--lua-memfs`** *(also `lua_memfs: true` in MCP `emu` / `sys`)* — enables `cit-lua`'s pure in-memory virtual filesystem (`io.*`, `loadfile`, `dofile`, `os.remove`, `os.rename`, `os.tmpname`, plus `coroutine`) with **zero host disk access**. Allowed under `--secure` on non-JIT `--features lua` builds.
- **`--lua-dir <DIR>`** — confines `io.*`, `loadfile`, `dofile`, `os.remove`, `os.rename`, `os.tmpname`, `require(...)`, and `coroutine` strictly inside an existing non-symlink directory `<DIR>`. Path traversal (`..`), absolute escapes, and symlinks leaving `<DIR>` are rejected. Because it grants host disk access inside `<DIR>`, `--lua-dir` is **rejected under `--secure`**.

```bash
# Pure in-memory scratch filesystem (works under --secure with --features lua)
gndli emu --secure ./target.elf --lua-script ./trace.lua --lua-memfs

# Confined workspace directory for require("helpers") and trace artifacts
gndli emu ./target.elf --lua-script ./trace.lua --lua-dir ./work
```

## Registering Hooks (`gndli.*`)

Inside a `--lua-script` passed to `gndli emu` or `gndli sys` (or `lua_script` / `lua_path` in the MCP `emu` and `sys` tools), use the read-only `gndli` table to register hooks at load time:

| Function | When It Fires | Callback Signature |
| --- | --- | --- |
| `gndli.hook_addr(addr, fn)` | Before executing the instruction at `addr` (uses fast breakpoints, so non-hooked code still runs at full `--jit` speed) | `function(emu, addr)` |
| `gndli.hook_range(start_addr, end_addr, fn)` | Before any instruction in `[start_addr, end_addr)` | `function(emu, addr)` |
| `gndli.hook_block(fn)` (or global `on_block`) | At the entry of every basic block | `function(emu, addr)` |
| `gndli.on_userop(name, fn)` | When a SLEIGH `CALLOTHER` op named `name` executes | `function(emu)` |

### Frozen Return Enums (`gndli.Action`, `gndli.UserOp`, `gndli.Syscall`)

Gondeli exposes frozen, read-only enum tables on both `gndli` and `emu` (backed by tagged sentinel tables so they never collide with any 64-bit integer return value from `on_userop`):

| Callback | Return Value | Meaning |
| --- | --- | --- |
| Code / range / block hook | `gndli.Action.Continue` (or `nil`) | Execute the hooked instruction (or resume at the new address if `emu.set_pc` / `emu.return_from_hook` was called) |
| Code / range / block hook | `gndli.Action.Skip` | Skip the current instruction and advance `pc` to its fall-through address (preserving any target set by `emu.set_pc` or `emu.return_from_hook`) |
| Code / range / block hook | `gndli.Action.Stop` | Stop emulation cleanly before executing the instruction |
| `gndli.on_userop` | integer or boolean (or `nil`) | Write the returned value to the instruction's output varnode (all 64-bit integers are preserved verbatim) |
| `gndli.on_userop` | `gndli.UserOp.Unhandled` | Delegate to the fallback handler |
| `gndli.on_userop` | `gndli.UserOp.Halt` | Halt emulation cleanly |
| `gndli.on_userop` | `gndli.UserOp.FlushIcache` | Flush decoded and JIT instruction caches |
| `on_syscall` | `gndli.Syscall.Continue` (or `nil`) | Mark syscall handled and resume execution |
| `on_syscall` | `gndli.Syscall.Unhandled` | Delegate to the built-in OS syscall handler |
| `on_syscall` | `gndli.Syscall.Halt` | Halt emulation cleanly |
| `on_syscall` | `gndli.Syscall.exit(code)` | Terminate emulation cleanly with integer exit code `code` |

## Live Emulator API (`emu.*`)

Every hook, `on_userop`, and `on_syscall` callback receives `emu` (also bound as a global during the callback, including aliases `emu.Action`, `emu.UserOp`, and `emu.Syscall`):

| Method | Description |
| --- | --- |
| `emu.reg_read(name)` | Read an integer register (up to 64-bit) by SLEIGH name (`"RAX"`, `"X0"`, `"a0"`, `"sp"`) |
| `emu.reg_write(name, val)` | Write a 64-bit integer value to register `name` |
| `emu.reg_read_bytes(name)` | Read a full-width register as little-endian bytes (for 128-bit+ SIMD registers such as `"XMM0"`) |
| `emu.reg_write_bytes(name, bytes)` | Write exact-width little-endian bytes into register `name` |
| `emu.mem_read(addr, len)` | Read `len` bytes from guest memory as a Lua byte string |
| `emu.mem_write(addr, bytes)` | Write `bytes` to guest memory (automatically flushes decoded/JIT blocks on code writes) |
| `emu.pc()` / `emu.set_pc(addr)` | Read or redirect the program counter |
| `emu.icount()` | Total guest instructions executed so far |
| `emu.call_arg(idx)` | Read 0-based function call argument (`0`, `1`, ...) using the active architecture's calling convention |
| `emu.return_from_hook([val])` | Simulate an immediate function return to the caller, optionally setting the return register to `val` |
| `emu.snapshot()` | Capture an in-memory Copy-on-Write CPU + RAM snapshot and return its integer ID |
| `emu.restore(id)` | Rewind CPU and RAM to snapshot `id` |
| `emu.arg(i)` / `emu.arg_bytes(i)` | *(In `on_userop`)* Read 1-based SLEIGH `CALLOTHER` input operand (`emu.args` holds all integer args) |
| `emu.arg_varnode(i)` | *(In `on_userop`)* Inspect operand metadata table (`space`, `space_name`, `offset`, `size`, `reg_name`) |

### Redirecting Control Flow with `emu.set_pc(addr)`

Calling `emu.set_pc(new_addr)` inside `hook_addr`, `hook_range`, or `hook_block` redirects execution immediately to `new_addr` in both interpreter mode and `--jit`. It works whether you return `nil`, `gndli.Action.Continue`, or `gndli.Action.Skip`—returning `gndli.Action.Skip` after `emu.set_pc(new_addr)` or `emu.return_from_hook(...)` will **not** overwrite `new_addr` with the original instruction's fall-through address. If `new_addr` itself has a hook installed, that hook fires on entry.

```lua
-- Skip a hardware calibration delay loop at 0x401120 and resume directly at 0x401190
gndli.hook_addr(0x401120, function(emu, _addr)
  emu.set_pc(0x401190)
  return gndli.Action.Skip
end)
```

## Practical Recipes

### 1. Stubbing a Frame Checksum During Fuzzing & Bring-Up

Hook `verify_frame_crc` at `0x401280`, log the incoming frame header and byte length, and return `1` so fuzzing or bring-up reaches deeper command handlers in `handle_command_packet`:

```lua
gndli.hook_addr(0x401280, function(emu, addr)
  local frame_ptr = emu.call_arg(0)
  local frame_len = emu.call_arg(1)
  local hdr = emu.mem_read(frame_ptr, math.min(frame_len, 4))
  local magic = (#hdr == 4) and string.unpack("<I4", hdr) or 0
  print(string.format("[0x%x] verify_frame_crc(magic=0x%08x, len=%d) -> 1", addr, magic, frame_len))
  emu.return_from_hook(1)
  return gndli.Action.Skip
end)
```

### 2. In-Script Micro-Fuzzing with CoW Snapshots

Take a Copy-on-Write snapshot at the entry of `handle_command_packet` (`0x401500`) and evaluate multiple candidate inputs in a single run:

```lua
local snap = nil
local trial = 0

gndli.hook_addr(0x401500, function(emu, _addr)
  if snap == nil then
    snap = emu.snapshot()
  end
  local buf_ptr = emu.call_arg(0)
  emu.mem_write(buf_ptr, string.pack("<I4", trial * 0x1337))
  return gndli.Action.Continue
end)

gndli.hook_addr(0x401590, function(emu, _addr)
  print(string.format("trial %d -> RAX = 0x%x", trial, emu.reg_read("RAX")))
  trial = trial + 1
  if trial < 16 then
    emu.restore(snap)
    return gndli.Action.Continue
  end
  return gndli.Action.Stop
end)
```

### 3. Implementing Custom `CALLOTHER` Instructions (`gndli.on_userop`)

When firmware executes a vendor-specific coprocessor instruction or unmodeled SLEIGH `CALLOTHER`, implement its behavior on the fly. Because `gndli.UserOp.*` uses tagged sentinel tables, any 64-bit integer return value (including `0`, `1`, `2`, `3`, or `-1`) writes cleanly to the output register without ambiguity:

```lua
gndli.on_userop("vendor_crc32_byte", function(emu)
  local acc = emu.arg(1)
  local byte = emu.arg(2) & 0xff
  return ((acc ~ byte) * 0x01000193) & 0xffffffff
end)
```

### 4. Intercepting Syscalls and Tracing Indirect Branches

Define optional top-level `on_syscall`, `on_insn`, or `on_edge` functions:

```lua
-- kind is "syscall", "svc", "ecall", "swi", or "arm_swi".
function on_syscall(emu, kind, _imm)
  if kind == "syscall" and emu.reg_read("RAX") == 201 then -- sys_time
    emu.reg_write("RAX", 1700000000)
    return gndli.Syscall.Continue
  end
  return gndli.Syscall.Unhandled
end

function on_edge(from_addr, to_addr, is_indirect)
  if is_indirect then
    print(string.format("indirect branch: 0x%x -> 0x%x", from_addr, to_addr))
  end
end
```

### 5. Scripted MMIO Peripherals (`gndli sys`)

On `gndli sys`, a script defining top-level `on_read(offset, size)` and `on_write(offset, size, val)` is mounted automatically as a memory-mapped peripheral on the system bus. (Peripheral scripts execute in a dedicated isolated Lua VM, so keep MMIO peripheral scripts in a separate `.lua` file from CPU hook scripts.)

Configure the mapping with optional top-level globals:

- `periph_name` — label in bus/fidelity reports (defaults to the script filename).
- `periph_base` — physical base address (defaults to `0x6100_0000`, or `0x3100_0000` on `cortex_m33_tz`).
- `periph_size` — byte size from `1` up to `16 MiB` (defaults to `0x1000`).
- `periph_irq` — default interrupt line used when `raise_irq()` is called without an argument (defaults to `0`).

Inside callbacks, call `raise_irq([irq])` / `clear_irq([irq])` (also available on `periph.raise_irq` / `periph.clear_irq`, alongside `periph.name()`, `periph.base()`, and `periph.size()`). Implement optional `on_reset()`, `on_snapshot() -> string`, and `on_restore(bytes)` so peripheral state participates in full-system snapshots and TTD rewind:

```lua
periph_name = "telemetry_mbox"
periph_base = 0x61000000
periph_size = 0x1000
periph_irq  = 42

local status = 1 -- bit 0: ready
local data_out = 0

function on_read(offset, _size)
  if offset == 0x00 then return status end
  if offset == 0x08 then return data_out end
  return 0
end

function on_write(offset, _size, val)
  if offset == 0x04 then
    data_out = (val ~ 0x5a5a5a5a) & 0xffffffff
    status = 3 -- ready | done
    raise_irq()
  elseif offset == 0x0c then
    status = 1
    clear_irq()
  end
end

function on_snapshot()
  return string.pack("<I4I4", status, data_out)
end

function on_restore(blob)
  status, data_out = string.unpack("<I4I4", blob)
end
```

### 6. Custom Firmware Transforms (`gndli unpack`)

Define `function transform(bytes) -> bytes` to plug a custom framing or decoding stage into `gndli unpack --transform`:

```lua
-- decode_stage.lua
function transform(buf)
  local out = {}
  for i = 1, #buf do
    local b = string.byte(buf, i)
    out[i] = string.char(((b ~ ((i - 1) & 0xff)) - 7) & 0xff)
  end
  return table.concat(out)
end
```

```bash
gndli unpack ./framed_fw.bin -o ./fw.bin \
  --transform lua:./decode_stage.lua \
  --transform zlib
```
