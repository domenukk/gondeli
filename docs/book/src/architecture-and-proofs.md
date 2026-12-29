# Architecture & Formal Proofs

This chapter summarizes how Gondeli's 17 workspace crates fit together, how dynamic execution stays strictly decoupled from optional decompilation, how W^X JIT safety is enforced, and what is mechanically proved in Lean 4.

## Crate Organization

The workspace is split into 17 crates so embedders can pull in only the layers they need (for example, `gndli-emu` + `gndli-jit` for user-mode emulation, `gndli-system` for full-system boards and hypervisors, or `gndli-sleigh` alone for disassembly/assembly):

```text
  Interfaces     gndli-cli   gndli-ffi   gndli-agent   gndli-web   gndli-sandbox-launch
                                         /         \
  Scripting &    gndli-lua (cit-lua 5.4)         gndli-query (GNDQL, CDCL SAT, CPG)
  Queries               |                       /              \
  Execution             v                      /   Optional     \
  Stack          gndli-system (boards, MMUs,  +    Static        gndli-decomp
                 hypervisors, IOMMUs, GDB,    |    Pipeline      gndli-ir
                 kernel sanitizers, worlds)   |                  /
                 gndli-jit (W^X cit/CLIF/Wasm)|                 /
                 gndli-emu (interp, SoftMMU,  |                /
                 sanitizers, TTD, Linux user) |               /
                        \                     |              /
                         v                    v             v
  Frontend              gndli-lift  (SLEIGH P-Code lifting)
                        gndli-sleigh   gndli-specs (13 built-in Ghidra 12.2 specs)
                        gndli-loader   (ELF/PE/Mach-O/firmware, patching, ELF64 rewrite)
                        gndli-core     (#![no_std] + alloc ProgramDb, types, policies)
```

The execution stack (`gndli-emu`, `gndli-jit`, `gndli-system`, `gndli-lua`) has **no** dependency on `gndli-ir` or `gndli-decomp`. Both pipelines read from the shared SLEIGH/P-Code frontend and exchange discovered facts (indirect call targets, stack heights, symbols, memory maps) through transactional `ProgramDb` snapshots in `gndli-core`.

Two excluded sub-workspaces keep specialized targets out of default builds: `fuzz/` (`LibAFL` 0.16 integration) and `platforms/` (16 `#![no_std]` retro console and handheld emulators).

## Memory Safety & W^X JIT Isolation

Twelve of the 17 workspace crates forbid `unsafe` Rust entirely (`#![forbid(unsafe_code)]`), including the binary/firmware loaders and ELF64 rewriter, SLEIGH compiler and decoder, P-Code lifter, Tier-0 emulator and `SoftMmu`, sanitizers, Lua bridge, Datalog/SAT engine, SSA optimizer, optional decompiler, and MCP/CLI layers.

The remaining 5 crates confine `unsafe` to narrow OS and FFI boundaries:

- **`gndli-jit`:** executable code emission through `cit` (x86-64 and AArch64 host Tier-1 baseline JITs, Cranelift Tier-2 with atomic inline `AtomicShadowPlane` shadow stores, and browser Wasm-in-Wasm JIT). Host pages are never mapped writable and executable (`RWX`) simultaneously, and indirect jumps use forward-edge control-flow integrity tables.
- **`gndli-ffi`:** the C11 `extern "C"` ABI boundary (`gondeli.h`), catching panics and exposing opaque generational handles rather than raw pointers.
- **`gndli-sandbox-launch`:** OS sandbox syscalls (Linux Landlock/`seccomp-BPF`, macOS Seatbelt, Windows AppContainer/Job Objects, FreeBSD Capsicum, OpenBSD `pledge`/`unveil`).
- **`gndli-web`:** the WebAssembly linear-memory ABI shim (`abi.rs` only).
- **`gndli-system`:** optional native `cdylib` peripheral loading (`plugin.rs` only, enabled only under `--features dynamic-plugins`).

## Equivalence Verification (`gndli verify`)

When patching, rewriting, or optionally decompiling a function, `gndli verify` checks candidate fidelity across progressive rungs:

1. **Symbol & structural parity (`f0`, `f1`):** confirms non-exempt functions are accounted for and compares normalized SSA Mid-IR structure.
2. **Bounded symbolic equivalence (`f2`):** uses the built-in CDCL bit-vector solver (or `z3`) to search for an input producing divergent register or memory effects.
3. **Differential execution & replay (`f3`, `f4`):** executes original and candidate functions on concrete vectors (shrinking counterexamples automatically) or compares deterministic TTD replay traces.
4. **Relink layout checks (`f5`):** validates pinned address ranges and overlap constraints for binary patching.

```bash
gndli verify ./prog.elf --rungs f0,f1,f2,f3 \
  --func parse_hdr --candidate parse_hdr_patched --f3-input arg0=64
```

(`f0`–`f5` are permitted under `--no-decompile`; `--recomp` recompilation parity is rejected under `--no-decompile` and `--secure`.)

## Lean 4 Formal Proofs

Critical low-level invariants are proved in [formal/lean4/](https://github.com/domenukk/gondeli/blob/main/formal/lean4/README.md) using the Lean 4 kernel (205 theorems across 5 modules, with zero `sorry` or custom axioms):

- **`Gondeli.BitVec`:** arbitrary-width bit-vector masking, sign extension, shifts, and unsigned division-by-multiplication identities used by `gndli-ir`.
- **`Gondeli.Policy`:** lattice monotonicity laws ensuring `--secure` and `--no-decompile` policies can never be weakened once enabled.
- **`Gondeli.Memory`:** power-of-two page alignment, virtual page number rounding, range containment, and `KASAN` shadow-granule bounds.
- **`Gondeli.Shadow`:** combined ASan + taint shadow-byte encoding invariants and Kleene logic propagation laws (`x ^ x = 0`, `x & 0 = 0` clearing taint cleanly).
- **`Gondeli.TypeStore`:** deterministic type-ID bijection and collision-free three-way type-table merging.

To keep the Rust code aligned with the Lean proofs, `formal/verify_lean.py` verifies BLAKE3 digests of the corresponding Rust functions and `cargo test -p gndli-core --test lean_diff` replays 3,495 Lean-generated test vectors directly against the Rust implementation:

```bash
python3 formal/verify_lean.py
cargo test -p gndli-core --test lean_diff
```
