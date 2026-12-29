# Reversing and Decompilation

Gondeli loads ELF (including relocatable `.o` and `.ko` objects), PE/COFF, Mach-O (thin, universal, and `MH_FILESET`), UPX-packed binaries, firmware formats (Intel HEX, S-Record, UF2, Android `boot.img`, Apple IM4P/FTAB, Qualcomm MBN, and raw blobs), and polyglot runtime containers (Android APK/DEX/AXML/ARSC, Wasm, Hermes, Dart AOT, IL2CPP, Electron ASAR, and Python `.pyc`).

## Inspecting, Disassembling, and Assembling

### Container Inspection and Pattern Scanning

```bash
gndli info ./prog.elf
gndli info ./prog.elf --scan-pattern "48 89 ?? b8" --json
```

Patterns support exact hex bytes, `??` or `**` wildcards, and masked nibbles such as `4?` through `gndli_core::BytePattern`.

### GNU `objdump` Drop-In

`gndli objdump` (or `gndli-objdump`) accepts clustered short flags (`-dC`, `-dr`, `-fh`, `-xC`, `-j.text`, `-Mintel`), demangling (`-C`), inline relocations (`-r`), DWARF source interleaving (`-S`), and raw binary input (`-b binary -m <arch> --adjust-vma=<hex>`). Remember that `-h` prints section headers; pass `--help` for usage.

```bash
gndli objdump -dC -M intel ./prog.elf
gndli objdump -x -j .text ./prog.elf
gndli objdump -D -b binary -m aarch64 --adjust-vma=0x400000 ./fw.bin
```

### Capstone-Style Disassembly

`gndli disasm` works on binaries or raw hex bytes with syntax selection (`sleigh`, `intel`, `att`), mode flags (`arm`, `thumb`, `16`, `32`, `64`, `le`, `be`), P-Code output (`--pcode`), and structured semantic details (`--detail`: instruction groups, explicit/implicit register read and write sets, and branch targets).

```bash
gndli disasm --arch x86_64 --hex "55 48 89 e5 b8 2a 00 00 00 5d c3" --addr 0x1000 --detail
gndli disasm --arch MIPS:BE:32:default --hex "2402002a 03e00008" --pcode --json
```

### Keystone-Style Two-Tier Assembly

`gndli asm` combines fast direct encoders (`MiniAssembler`) for major ISAs with a general SLEIGH inverse solver (`SleighAssembler`) across all supported architectures, verifying output with a decode round-trip when `--verify` or a spec directory is active.

```bash
gndli asm --arch x86_64 --addr 0x1000 "mov eax, 42; ret"
gndli asm --arch aarch64 --format c "mov w0, #7; ret"
```

## C11 and Rust 2024 Decompilation

Lifted instructions move through `gndli-ir` (pruned SSA Mid-IR, memory heritage, stack-slot promotion, constraint-based type inference, bounded `egg` e-graph algebraic and linear-MBA simplification, and control-flow-flattening unflattening) and `gndli-decomp` (SAILR-style optimization reversal, layered region structuring, call-graph ABI recovery, and deterministic printing).

```bash
# Inspect raw/optimized Mid-IR or flat P-Code (allowed under --no-decompile)
gndli ir ./prog.elf --func main --opt

# Decompile one function to ISO C11 or Rust Edition 2024
gndli decompile ./prog.elf --func main --format c
gndli decompile ./prog.elf --func 0x401120 --format rs

# Import C headers or Ghidra .gdt type archives before decompiling
gndli decompile ./prog.elf --func parse_pkt --type-archive ./proto.h --format c

# Export a full translation unit and control statically linked stdlib bodies
gndli decompile ./prog.elf --func all --format export-rs --static-stdlib-mode extern --out ./decompiled
```

`--static-stdlib-mode` accepts `keep`, `extern`, or `idiomatic`. Pass `--lift-cache-dir DIR` on `disasm`, `ir`, or `decompile` to reuse a persistent `PackedShardCache` (`GLSH` v1) across runs (opened read-only under `--secure`).

## `GNDQL` Queries, CWE Packs, and CPG Slicing

`GNDQL` is a clean-room stratified-Datalog engine in `gndli-query` (supporting `postdom`, `controls`, and `unguarded_by` relations evaluated lazily). The built-in security pack includes 9 rules (`CWE-121`, `CWE-190`, `CWE-134`, `CWE-416`, `CWE-078`, `CWE-693/RWX`, `CWE-676`, `UnresolvedIndirect`, and `UnmodeledUserOp`) and can emit OASIS SARIF 2.1.0.

```bash
# Run the built-in CWE scan and export SARIF
gndli query ./prog.elf --cwe-scan --format sarif > findings.sarif

# Attempt F1 -> F3 witness promotion with concrete replay
gndli query ./prog.elf --cwe-scan --promote-f3

# Run a custom GNDQL rule inline or from a file
gndli query ./prog.elf --expr '
rule hit(F, S, N) :- call_norm(F, S, N), N = "gets".
select F, S, N from hit(F, S, N).
'
```

### Bounded CPG Slicing

Extract a deterministic Code Property Graph slice combining CFG, control-dependence, and SSA def-use edges around any address:

```bash
gndli query ./prog.elf --cpg-slice 0x401284 --dir backward --max-hops 4 --max-nodes 128 --json
```

`--dir` accepts `backward` (default), `forward`, or `both`. Results set `truncated: true` when hitting `--max-hops` (default `3`, cap `64`), `--max-nodes` (default `256`), or `--max-edges` (default `1024`).

### Fleet Queries

Run an expression or CWE scan across a persisted read-only `FleetIndex` directory without naming a single binary:

```bash
gndli query --fleet ./fleet_idx --cwe-scan --json
```

## BinDiff, BSim, FID, and `jj-lib` Project VCS

Compare two binaries with the 4-pass `--mode fast` matcher or the 11-stage `--mode bsim` cascade (including `StructDriftAnalyzer`). Supply `--fid-db PATH` (a JSON `FidIndex` or a reference binary) to seed `LIB:*` library demarcations and enable the `FidMatch` stage:

```bash
gndli diff ./v1.elf ./v2.elf --mode bsim --fid-db ./libc_fid.json --json
```

Persistent reverse-engineering projects store symbols, types, comments, and patches inside an embedded non-colocated `jj-lib` repository under `.gndli/jj/` with lazy sharded TOML (`targets/<id>/shards/<kind>/<bucket_3hex>.toml`), BLAKE3 CAS blobs, a rebuildable `.gndli/index.redb`, and strict `WAL -> TOML -> jj` commit ordering:

```bash
gndli project vcs init ./proj --project-name firmware
gndli project vcs commit ./proj -m "Name UART init and register map" --binary ./v1.elf --target fw
gndli project vcs diff-rev ./proj @- @ --ir
gndli project vcs merge ./proj rev_a rev_b -m "Merge partner annotations"
```

Disjoint semantic edits auto-merge. Conflicts remain explicit and are resolved with `project vcs conflicts` and `project vcs resolve`.

## Source Overlays and Audit Tiers

Mount external source trees without copying files into `ProgramDb`, remap build paths with `--path-remap`, and audit source-to-binary alignment and layout drift:

```bash
gndli project source-mount ./prog.elf --root ./src --id upstream --path-remap /build/src=. --project ./proj
gndli project source-audit ./prog.elf --root ./src --scope both --json
```

`--scope` accepts `binary`, `source`, or `both`, running Tier-A ingestion (`--tier-a`), alignment (`--align FILE:LINE=FUNC`), layout drift (`--layouts`), and JNI linkage (`--jni`). Opt into sandboxed `compile_commands.json` parsing via `--allow-tier-b --compile-commands` (rejected under `--secure`).

## Unpacking, ROP/Crypto Scanning, and Binary Rewriting

### UPX Unpacking and Transform Chains

`gndli unpack` statically unpacks UPX-compressed binaries using pure-Rust `NRV2B`/`NRV2D`/`NRV2E` and `LZMA1` decompression across ELF (including AArch64 LE/BE and ARM32-BE), PE32/PE32+, and thin 64-bit Mach-O (`x86_64`/`arm64`) with strict `MAX_UNPACK_BYTES` caps. Pass repeatable `--transform` stages (up to 16) for custom firmware pipelines (`upx`, `xor`, `zlib`, `gzip`, `slice`, `ihex`, `srec`, `uf2`, `uimage`, `esp_idf`, `fit`, `emulate_unpack`, `lua`):

```bash
gndli unpack ./packed.elf -o ./unpacked.elf
gndli unpack ./blob.bin -o ./kernel.bin --transform xor:5a --transform zlib --transform uimage
```

### ROP/JOP Gadgets and Crypto Constants

Scan binaries for ROP/JOP/syscall tail gadgets (`x86_64`, `AArch64`, `RISC-V` 32/64 including RVC `c.ret`/`c.jr`/`c.jalr`) and known cryptographic constants (AES S-box/inverse S-box/Rcon, SHA-1/SHA-256/SHA-512/MD5 IVs, SHA-256 `K` round constants, ChaCha20 sigma, Salsa20 tau, CRC32 IEEE/Castagnoli, and Curve25519):

```bash
gndli query ./prog.elf --rop --max-prefix 8 --max-gadgets 200 --json
gndli query ./prog.elf --crypto-scan --json
```

### Atomic Patching and Trampoline Rewriting

`gndli patch` performs atomic copy-on-write edits with container fixups (PE checksum update and Authenticode stripping, Mach-O ad-hoc re-signing, SUID/SGID/sticky stripping) and post-write BLAKE3 verification:

```bash
gndli patch ./prog.elf -o ./patched.elf --at 0x401140 --asm "xor eax, eax; ret" --verify
gndli patch ./prog.elf --caves --min-len 64
gndli patch ./prog.elf -o ./patched.elf --apply ./fix.bps
```

For structured little-endian ELF64 (`x86_64` and `AArch64`) instrumentation, `gndli rewrite` allocates a new `PF_R | PF_X` `PT_LOAD` trampoline segment, emits architectural detour stubs (`jmp rel32` on `x86_64`, `ldr x16, #8; br x16; .quad target` on `AArch64`, rejecting PC-relative displaced instructions), and runs `patch_export_verified`. Pass one or more `--hook VA:LEN[:STUB]` specs where `STUB` is `none`, `canary=HEX`, `ret-guard=LOW..HIGH`, or `hex=BYTES` (use `--dry-run` to plan without writing, or `--out PATH` to emit the rewritten binary; writing is denied under `--secure`):

```bash
gndli rewrite ./prog.elf --out ./rewritten.elf --hook 0x401100:5:canary=0xdeadbeef
gndli rewrite ./prog.elf --dry-run --hook 0x401100:16:ret-guard=0x401000..0x402000 --json
```
