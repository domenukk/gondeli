# Binary Instrumentation, Diffing & Static Analysis

Everything in this chapter up to the final section runs cleanly under **`--no-decompile`**, operating directly on containers, machine code, lifted P-Code, SSA Mid-IR, and call/control-flow graphs. C11 and Rust decompilation are presented at the end as an optional capability when policy allows.

## ELF64 Trampoline Binary Rewriting (`gndli rewrite`)

`gndli rewrite` instruments little-endian ELF64 (`x86_64` and `AArch64`) binaries without source code or recompilation by appending a new executable `PT_LOAD` trampoline segment, relocating the displaced prologue bytes (`>= 5` bytes on `x86_64`, `>= 16` bytes and 4-byte aligned on `AArch64`), and detouring each hooked function through an inline stub:

- **`canary=HEX`** — inject a stack-canary integrity check on function entry/return.
- **`ret-guard=LOW..HIGH`** — enforce a return-address range guard (`LOW <= ret < HIGH`).
- **`hex=BYTES`** — splice custom position-independent sanitizer, telemetry, or hook machine code.
- **`none`** — pass-through trampoline (displaced prologue plus jump back).

```bash
# Inject a stack canary check at 0x401100 (displacing a 5-byte x86-64 prologue)
gndli rewrite ./prog.elf --out ./guarded.elf \
  --hook 0x401100:5:canary=0xdeadbeefcafebabe

# Preview an AArch64 return-address range guard without writing to disk (works under --secure)
gndli rewrite ./a64.elf --dry-run \
  --hook 0x400800:16:ret-guard=0x400000..0x410000 --json

# Insert a custom position-independent machine-code stub
gndli rewrite ./prog.elf --out ./traced.elf \
  --hook 0x401200:5:hex=9090
```

## Binary & `jj` Revision Feature Diffing

### Function Matching & Library Identification (`gndli diff`)

Compare two builds of a binary or firmware image with `--mode fast` (4-pass structural matcher) or `--mode bsim` (multi-stage `BinDiff`/`BSim` feature cascade plus struct-offset drift detection). Pass `--fid-db` with a JSON `FidIndex` or reference binary to label statically linked library functions first:

```bash
gndli diff ./fw_v1.elf ./fw_v2.elf --mode bsim --fid-db ./libc_fid.json --json
```

### Versioned Annotations & Revision Diffs (`gndli project vcs`)

Projects store symbols, struct definitions, comments, bookmarks, and byte patches inside an embedded Jujutsu (`jj`) repository under `.gndli/`, enabling offline work, revision diffing, and three-way merges across teammates or parallel agents:

```bash
gndli project vcs init ./proj --project-name modem_fw
gndli project vcs commit ./proj -m "Label UART and DMA descriptors" --binary ./fw_v1.elf --target modem
gndli project vcs diff-rev ./proj @- @ --ir --no-decompile
gndli project vcs merge ./proj rev_a rev_b -m "Merge parallel analysis notes"
```

When partial C source trees are available, mount them read-only to check source-to-binary layout drift without copying files into `ProgramDb`:

```bash
gndli project source-mount ./prog.elf --root ./src --id upstream --path-remap /build/src=. --project ./proj
gndli project source-audit ./prog.elf --root ./src --scope both --json
```

## Binary Patching & Two-Tier Assembly (`gndli patch`, `gndli asm`)

`gndli patch` applies verified atomic edits (`StreamingCopyOnWrite` copy, PE checksum / Authenticode stripping, Mach-O ad-hoc re-signing, SUID/SGID/sticky stripping, and BLAKE3 readback), creates or applies `BPS1` and `IPS` deltas, emits detour trampolines or NOP sleds, appends new sections/segments, and scans for executable code caves:

```bash
# In-place assembly patch at a virtual address with decode-back verification
gndli patch ./prog.elf -o ./patched.elf --at 0x401140 --asm "xor eax, eax; ret" --verify

# Preview a patch and inspect the resulting BLAKE3 without writing to disk
gndli patch ./prog.elf --dry-run --at 0x401140 --nop-len 5 --json

# Scan executable segments for code caves
gndli patch ./prog.elf --caves --min-len 64 --json
```

`gndli asm` pairs direct native encoders for common architectures with a general SLEIGH inverse assembler across all 137+ processor specs:

```bash
gndli asm --arch x86_64 --addr 0x1000 "mov eax, 42; ret"
gndli asm --arch aarch64 --format c "mov w0, #7; ret"
```

## Structural Bug Discovery (`GNDQL`, CWE, CPG, ROP & Crypto)

`gndli query` runs stratified Datalog queries over recovered CFGs, call graphs, dominance/control-dependence relations (`postdom`, `controls`, `unguarded_by`), and SSA def-use chains.

### Built-In CWE Scan & Concrete Promotion

The built-in scan checks for stack/heap buffer overflows, integer overflows reaching allocation/copy sizes, format-string issues, command injection, use-after-free patterns, `RWX` segments, unsafe calls, and unmodeled indirect jumps:

```bash
# Emit OASIS SARIF 2.1.0 for code-scanning tools or IDE viewers
gndli query ./prog.elf --cwe-scan --format sarif > findings.sarif

# Promote static candidates to F3 witnesses via concrete emulation
gndli query ./prog.elf --cwe-scan --promote-f3
```

### Custom `GNDQL` Queries & Code Property Graph Slices

```bash
gndli query ./prog.elf --expr '
rule unbounded_copy(Func, CallSite, Callee) :-
    call_norm(Func, CallSite, Callee),
    Callee = "memcpy".
select Func, CallSite, Callee from unbounded_copy(Func, CallSite, Callee).
'

# Backward CPG slice (CFG + control dependence + SSA def-use) 4 hops from a sink
gndli query ./prog.elf --cpg-slice 0x401284 --dir backward --max-hops 4 --max-nodes 128 --json
```

### ROP/JOP Gadgets & Cryptographic Constants

Scan for ROP, JOP, and syscall tail sequences (`x86_64`, `AArch64`, `RISC-V` 32/64 including compressed RVC instructions) or standard cryptographic tables (AES S-boxes/Rcon, SHA-1/256/512/MD5 IVs, ChaCha20, Salsa20, CRC32, Curve25519):

```bash
gndli query ./prog.elf --rop --max-prefix 8 --max-gadgets 200 --json
gndli query ./prog.elf --crypto-scan --json
```

## Static Unpacking & Firmware Transform Chains (`gndli unpack`)

`gndli unpack` unpacks UPX-compressed ELF (x86/x64, ARM, AArch64), PE32/PE32+, and 64-bit Mach-O binaries (`NRV` and `LZMA`), and chains up to 16 composable `--transform` stages (`upx`, `xor`, `zlib`, `gzip`, `slice`, `ihex`, `srec`, `uf2`, `uimage`, `esp_idf`, `fit`, `emulate_unpack`, and [`lua`](./lua-scripting.md)):

```bash
gndli unpack ./packed.elf -o ./unpacked.elf
gndli unpack ./container.bin -o ./payload.bin --transform xor:5a --transform zlib --transform uimage
```

## Inspection, Disassembly & IR (`info`, `objdump`, `disasm`, `ir`)

Gondeli loads ELF (including `.o` and `.ko`), PE/COFF, Mach-O (thin, fat, and `MH_FILESET`), UPX, firmware images (Intel HEX, S-Record, UF2, Android `boot.img`, Apple IM4P/FTAB, Qualcomm MBN, raw blobs), and application containers (APK/DEX/AXML/ARSC, WebAssembly, Hermes, Dart AOT, Unity IL2CPP, Electron ASAR, Python `.pyc`).

```bash
# Container summary and masked byte-pattern search
gndli info ./prog.elf
gndli info ./prog.elf --scan-pattern "48 89 ?? b8 ?? ?? 00 00" --json

# Drop-in GNU objdump (note: -h prints section headers; use --help for usage)
gndli objdump -dC -M intel ./prog.elf
gndli objdump -D -b binary -m aarch64 --adjust-vma=0x400000 ./fw.bin

# Raw Capstone-style disassembly with P-Code or register/branch details
gndli disasm --arch x86_64 --hex "55 48 89 e5 b8 2a 00 00 00 5d c3" --addr 0x1000 --detail
gndli disasm --arch MIPS:BE:32:default --hex "2402002a 03e00008" --pcode

# Optimized SSA Mid-IR or flat P-Code (permitted under --no-decompile)
gndli ir ./prog.elf --func main --opt
```

## Optional: C11 & Rust Decompilation

> **Policy note:** Decompilation is strictly optional and completely disabled when `--no-decompile` is active (including `decompile`, `verify --recomp`, `objdump -S` decompiled fallback, `project vcs diff-rev --c/--rs`, and MCP `decomp`).

When policy permits, Gondeli lifts instructions into SSA Mid-IR, runs stack/register recovery, constraint-based type inference, algebraic and Mixed Boolean-Arithmetic (MBA) simplification, control-flow unflattening, and structured region recovery before emitting ISO C11 or Rust (Edition 2024):

```bash
# Decompile a single function by name or address
gndli decompile ./prog.elf --func main --format c
gndli decompile ./prog.elf --func 0x401120 --format rs

# Import C struct/prototype headers (.h) or a Ghidra type archive (.gdt)
gndli decompile ./prog.elf --func handle_command_packet --type-archive ./protocol.h --format c

# Export an entire binary as Rust, turning static libc helpers into extern stubs
gndli decompile ./prog.elf --func all --format export-rs --static-stdlib-mode extern --out ./out_rs
```

Pass `--lift-cache-dir ./cache` on large firmware images to reuse lifted passages across `disasm`, `ir`, `decompile`, and `mcp` runs.
