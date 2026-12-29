# Lua Scripting & Hooks

When built with `--features lua` (portable interpreter) or `--features lua-jit` (W^X Cranelift JIT via `cit-lua`), Gondeli embeds a sandboxed Lua 5.4 runtime for scripting dynamic analysis without recompiling Rust:

- **Execution hooks (`gndli.hook_addr`, `gndli.hook_range`, `gndli.hook_block`):** inspect or mutate registers and memory, redirect control flow, stub out C functions, or take ~1 µs CoW snapshots mid-run.
- **On-the-fly custom instructions (`gndli.on_userop`):** implement missing vendor instructions, coprocessor registers, or SLEIGH `CALLOTHER` ops in a few lines of Lua.
- **Syscall and trace callbacks (`on_syscall`, `on_insn`, `on_edge`):** intercept system calls or log instruction and indirect-branch traces.
- **Custom MMIO peripherals (`on_read` / `on_write`):** model board peripherals with IRQ assertion on `gndli sys`.
- **Custom firmware unpackers (`transform`):** add custom decryption or deobfuscation stages to `gndli unpack --transform lua:./script.lua`.

```bash
# Build gndli with JIT-accelerated Lua 5.4
cargo build --release -p gndli-cli --features lua-jit

# Run a Lua hook script on user-mode or full-system targets
./target/release/gndli emu ./target.elf --jit --lua-script ./hooks.lua
./target/release/gndli sys riscv64_virt --image ./fw.bin --lua-script ./periph.lua --lua-fuel 2000000
```

## Sandbox & Fuel Model

Lua scripts run deterministically with no host escape globals (`os`, `io`, `package`, `require`, `debug`, `load`, `dofile`, and `coroutine` are removed; `print(...)` is captured into the run report). Every callback invocation is bounded by deterministic instruction fuel (`--lua-fuel`, default `1,000,000`) and memory caps so a runaway loop inside a hook fails cleanly instead of hanging. Lua scripting is disabled when `--secure` is passed.

## Registering Hooks (`gndli.*`)

Inside a `--lua-script` passed to `gndli emu` or `gndli sys` (or `lua_script` / `lua_path` in the MCP `emu` and `sys` tools), use the `gndli` table to register hooks at load time:

| Function | When It Fires | Callback Signature |
| --- | --- | --- |
| `gndli.hook_addr(addr, fn)` | Before executing the instruction at `addr` (uses fast breakpoints, so non-hooked code still runs at full `--jit` speed) | `function(emu, addr)` |
| `gndli.hook_range(start_addr, end_addr, fn)` | Before any instruction in `[start_addr, end_addr)` | `function(emu, addr)` |
| `gndli.hook_block(fn)` (or global `on_block`) | At the entry of every basic block | `function(emu, addr)` |
| `gndli.on_userop(name, fn)` | When a SLEIGH `CALLOTHER` op named `name` executes | `function(emu)` |

### Hook Return Values

Address, range, and block hooks control what happens next via their return value:

- `nil`, `true`, or `"continue"` — execute the instruction normally (or jump immediately if the callback called `emu.set_pc` or `emu.return_from_hook`).
- `"skip"` — skip the current instruction and advance `pc` to the fall-through address.
- `false` or `"stop"` — stop emulation cleanly before executing the instruction.

## Live Emulator API (`emu.*`)

Every hook, `on_userop`, and `on_syscall` callback receives `emu` (also available as a global during the callback):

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

## Practical Recipes

### 1. Stubbing Out a Function & Logging Arguments

Hook `check_license` at `0x401280`, log its C string argument from pointer `arg0`, and force it to return `1` without executing its body:

```lua
local function read_cstr(emu, ptr, max_len)
  local raw = emu.mem_read(ptr, max_len)
  local nul = string.find(raw, "\0", 1, true)
  return nul and string.sub(raw, 1, nul - 1) or raw
end

gndli.hook_addr(0x401280, function(emu, addr)
  local key_ptr = emu.call_arg(0)
  print(string.format("[0x%x] check_license(%q) -> forcing 1", addr, read_cstr(emu, key_ptr, 64)))
  emu.return_from_hook(1)
end)
```

### 2. In-Script Micro-Fuzzing with CoW Snapshots

Take a Copy-on-Write snapshot right at a parser entry point and test multiple candidate inputs in a single run:

```lua
local snap = nil
local trial = 0

gndli.hook_addr(0x401500, function(emu, _addr)
  if snap == nil then
    snap = emu.snapshot()
  end
  local buf_ptr = emu.call_arg(0)
  emu.mem_write(buf_ptr, string.pack("<I4", trial * 0x1337))
end)

gndli.hook_addr(0x401590, function(emu, _addr)
  print(string.format("trial %d -> RAX = 0x%x", trial, emu.reg_read("RAX")))
  trial = trial + 1
  if trial < 16 then
    emu.restore(snap)
  else
    return "stop"
  end
end)
```

### 3. Extending Missing Instructions (`gndli.on_userop`)

When firmware executes a vendor-specific coprocessor instruction or unmodeled SLEIGH `CALLOTHER`, implement its behavior on the fly:

```lua
-- Return values: integer/boolean (written to output varnode), nil, "flush_icache", "halt", or "unhandled"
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
-- Return nil/"continue" (handled), "unhandled" (delegate to OS shim), integer (exit code), or "halt".
function on_syscall(emu, kind, _imm)
  if kind == "syscall" and emu.reg_read("RAX") == 201 then -- sys_time
    emu.reg_write("RAX", 1700000000)
    return "continue"
  end
  return "unhandled"
end

function on_edge(from_addr, to_addr, is_indirect)
  if is_indirect then
    print(string.format("indirect branch: 0x%x -> 0x%x", from_addr, to_addr))
  end
end
```

### 5. Scripting a Custom SoC MMIO Peripheral (`gndli sys`)

On `gndli sys`, a script that defines `on_read(offset, size)` and `on_write(offset, size, val)` is mounted automatically as a memory-mapped peripheral on the system bus. (Peripheral scripts run in their own isolated Lua VM, so keep MMIO peripheral callbacks in a dedicated `.lua` file separate from `gndli.hook_*` CPU hooks.)

Configure the mapping with optional top-level globals:

- `periph_name` — label in bus/fidelity reports (defaults to the script filename).
- `periph_base` — physical base address (defaults to `0x6100_0000`, or `0x3100_0000` on `cortex_m33_tz`).
- `periph_size` — byte size from `1` up to `16 MiB` (defaults to `0x1000`).
- `periph_irq` — default interrupt line used when `raise_irq()` is called with no argument (defaults to `0`).

Inside callbacks, call `raise_irq([irq])` / `clear_irq([irq])` (also aliased on `periph.raise_irq` / `periph.clear_irq`), and optionally implement `on_reset()`, `on_snapshot() -> string`, and `on_restore(bytes)` so your peripheral state participates in full-system snapshots and TTD rewind:

```lua
periph_name = "crypto_mbox"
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

### 6. Custom Firmware Unpacking Transforms (`gndli unpack`)

Define `function transform(bytes) -> bytes` to plug a custom cipher or framing decoder into `gndli unpack --transform`:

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
gndli unpack ./encrypted_fw.bin -o ./fw.bin \
  --transform lua:./decode_stage.lua \
  --transform zlib
```
