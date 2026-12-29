# Reverse Engineering & Decompilation

Gondeli loads ELF (including relocatable `.o` and `.ko` kernel modules), PE/COFF, Mach-O (thin, fat/universal, and `MH_FILESET` kernel caches), UPX-packed binaries, firmware images (Intel HEX, S-Record, UF2, Android `boot.img`, Apple IM4P/FTAB, Qualcomm MBN, and raw blobs), and application containers (Android APK/DEX/AXML/ARSC, WebAssembly, Hermes, Dart AOT, Unity IL2CPP, Electron ASAR, and Python `.pyc`).

## Disassembly, Assembly & Pattern Search

### Binary Summary and Masked Byte Patterns

Inspect sections, segments, imports/exports, and scan for byte signatures with `??` byte wildcards or `4?` nibble masks:

```bash
gndli info ./prog.elf
gndli info ./prog.elf --scan-pattern "48 89 ?? b8 ?? ?? 00 00" --json
```

### GNU `objdump` Drop-In

`gndli objdump` (or `gndli-objdump`) supports familiar `objdump` flags including clustered short options (`-dC`, `-dr`, `-fh`, `-xC`, `-j.text`, `-Mintel`), C++/Rust symbol demangling (`-C`), inline relocations (`-r`), DWARF source interleaving (`-S`), and raw firmware blobs (`-b binary -m <arch> --adjust-vma=<hex>`):

```bash
gndli objdump -dC -M intel ./prog.elf
gndli objdump -D -b binary -m aarch64 --adjust-vma=0x400000 ./fw.bin
```

### Raw Disassembly & Two-Tier Assembly

`gndli disasm` disassembles files or hex strings in Intel, AT&T, or SLEIGH syntax and can print lifted P-Code (`--pcode`) or Capstone-style instruction metadata (`--detail`: explicit/implicit registers read and written, instruction groups, and branch targets):

```bash
gndli disasm --arch x86_64 --hex "55 48 89 e5 b8 2a 00 00 00 5d c3" --addr 0x1000 --detail
gndli disasm --arch MIPS:BE:32:default --hex "2402002a 03e00008" --pcode
```

`gndli asm` pairs direct encoders for common architectures with a general SLEIGH assembler across all 137+ processor specs:

```bash
gndli asm --arch x86_64 --addr 0x1000 "mov eax, 42; ret"
gndli asm --arch aarch64 --format c "mov w0, #7; ret"
```

## C11 & Rust Decompilation (with Deobfuscation)

Instructions lift through SLEIGH into SSA Mid-IR, where Gondeli runs stack and register recovery, constraint-based type inference, algebraic and Mixed Boolean-Arithmetic (MBA) simplification, control-flow unflattening (for switch/dispatcher-flattened binaries), and structured region recovery before emitting ISO C11 or Rust (Edition 2024):

```bash
# Decompile a single function by name or address to C11 or Rust
gndli decompile ./prog.elf --func main --format c
gndli decompile ./prog.elf --func 0x401120 --format rs

# Supply C struct/prototype headers (.h) or a Ghidra type archive (.gdt)
gndli decompile ./prog.elf --func parse_packet --type-archive ./protocol.h --format c

# Export an entire binary as a Rust project, turning static libc helpers into extern stubs
gndli decompile ./prog.elf --func all --format export-rs --static-stdlib-mode extern --out ./out_rs

# Inspect the underlying optimized SSA Mid-IR directly
gndli ir ./prog.elf --func main --opt
```

Pass `--lift-cache-dir ./cache` on large firmware images to reuse lifted P-Code across runs.

## `GNDQL` Vulnerability Queries & Program Slicing

`gndli query` runs Datalog queries over recovered CFGs, call graphs, dominance/control-dependence relations (`postdom`, `controls`, `unguarded_by`), and SSA def-use chains.

### Built-In CWE Scan & SARIF Export

The built-in security pack checks for stack/heap buffer overflows, integer overflows reaching allocation/copy sizes, format-string bugs, command injection, use-after-free patterns, `RWX` segments, dangerous functions, and unmodeled indirect jumps:

```bash
# Emit SARIF 2.1.0 for GitHub Code Scanning or IDE viewers
gndli query ./prog.elf --cwe-scan --format sarif > findings.sarif

# Attempt to confirm static candidates dynamically with concrete execution witnesses
gndli query ./prog.elf --cwe-scan --promote-f3
```

### Custom `GNDQL` Queries & Code Property Graph Slices

Write custom Datalog queries inline (`--expr`) or in a file, or extract a backward/forward Code Property Graph (CFG + control-dependence + SSA dataflow) slice around a sensitive sink:

```bash
gndli query ./prog.elf --expr '
rule dangerous_copy(Func, CallSite, Callee) :-
    call_norm(Func, CallSite, Callee),
    Callee = "memcpy".
select Func, CallSite, Callee from dangerous_copy(Func, CallSite, Callee).
'

# Backward program slice 4 hops out from an address
gndli query ./prog.elf --cpg-slice 0x401284 --dir backward --max-hops 4 --max-nodes 128 --json
```

## Binary Diffing & Collaborative `jj` Projects

### Function Matching & Library Identification (`gndli diff`)

Compare two builds of a binary or firmware image with `--mode fast` (4-pass structural matcher) or `--mode bsim` (11-stage feature cascade with struct-offset drift detection). Pass `--fid-db` with a function-ID database or reference library to label statically linked library routines first:

```bash
gndli diff ./fw_v1.elf ./fw_v2.elf --mode bsim --fid-db ./libc_fid.json --json
```

### Versioned Annotations & Team Merge (`gndli project vcs`)

Reverse-engineering sessions store renamed functions, struct definitions, comments, bookmarks, and byte patches in an embedded Jujutsu (`jj`) repository under `.gndli/`, so teammates or parallel agents can work offline and three-way merge annotations without clobbering each other:

```bash
gndli project vcs init ./proj --project-name modem_fw
gndli project vcs commit ./proj -m "Label UART and DMA descriptors" --binary ./fw_v1.elf --target modem
gndli project vcs diff-rev ./proj @- @ --ir
gndli project vcs merge ./proj rev_alice rev_bob -m "Merge Alice and Bob reversing notes"
```

When a new firmware version drops, you can also mount partial C source trees to check source-to-binary struct layout drift:

```bash
gndli project source-mount ./prog.elf --root ./src --id upstream --path-remap /build/src=. --project ./proj
gndli project source-audit ./prog.elf --root ./src --scope both --json
```

## Unpacking, ROP/Crypto Discovery & Binary Rewriting

### Static UPX & Firmware Transform Chains

`gndli unpack` unpacks UPX-compressed ELF (x86/x64, ARM, AArch64), PE32/PE32+, and 64-bit Mach-O binaries (both `NRV` and `LZMA` compression), and chains up to 16 composable `--transform` stages (`upx`, `xor`, `zlib`, `gzip`, `slice`, `ihex`, `srec`, `uf2`, `uimage`, `esp_idf`, `fit`, `emulate_unpack`, and [`lua`](./lua-scripting.md)):

```bash
gndli unpack ./packed.elf -o ./unpacked.elf
gndli unpack ./container.bin -o ./payload.bin --transform xor:5a --transform zlib --transform uimage
```

### ROP/JOP Gadgets & Cryptographic Constants

Locate ROP, JOP, and syscall gadgets (`x86_64`, `AArch64`, `RISC-V` 32/64 including compressed RVC instructions) or known cryptographic tables (AES S-boxes/Rcon, SHA-1/256/512/MD5 IVs, ChaCha20, Salsa20, CRC32, Curve25519):

```bash
gndli query ./prog.elf --rop --max-prefix 8 --max-gadgets 200 --json
gndli query ./prog.elf --crypto-scan --json
```

### Binary Patching & Trampoline Instrumentation (`gndli patch`, `gndli rewrite`)

Apply atomic assembled patches (with automatic PE checksum fixups, Mach-O ad-hoc re-signing, or BPS/IPS patch export), or use `gndli rewrite` on little-endian ELF64 (`x86_64` and `AArch64`) binaries to append an executable trampoline segment and retrofit stack canaries, return-address range guards, or custom machine-code hooks onto existing functions:

```bash
# In-place assembly patch at a virtual address
gndli patch ./prog.elf -o ./patched.elf --at 0x401140 --asm "xor eax, eax; ret" --verify

# Retrofit a stack canary check onto function 0x401100 (displacing a 5-byte x86-64 prologue)
gndli rewrite ./prog.elf --out ./hardened.elf --hook 0x401100:5:canary=0xdeadbeefcafebabe

# Preview an AArch64 return-address range guard without writing to disk
gndli rewrite ./a64.elf --dry-run --hook 0x400800:16:ret-guard=0x400000..0x410000 --json
```
