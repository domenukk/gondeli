# `gndli-sleigh` & `gndli-lift` Architecture and Design

**Status:** Wave 0 Research Deliverable (Wave 1 Implementation Blueprint)  
**Scope:** Crucial backend decision for pure-Rust SLEIGH compilation/decoding across `x86_64`, `aarch64`, `arm`/`thumb`, and `riscv64`; Ghidra `.slaspec` / `.sla` v4 format pitfalls; `gndli-sleigh` and `gndli-lift` design aligned with [CONTRACT_W1.md](../CONTRACT_W1.md).  
**Target License:** `MIT OR Apache-2.0` (strictly clean-room pure Rust, `wasm32-unknown-unknown` compatible).

---

## 1. Executive Decision

**Hide the SLEIGH backend behind a private `SleighBackend` trait inside `gndli-sleigh`** so zero third-party types leak to `gndli-lift`, `gndli-ir`, or `gndli-emu`.

1. **Wave 1 Primary Backend (Option A1): `wazabin-sleigh = "0.1.15"` (`MIT`, crates.io)** paired with a thin (~200 LOC) clean-room XML reader (`roxmltree`, `MIT OR Apache-2.0`) for Ghidra `.ldefs`, `.pspec`, and `.cspec` metadata, plus **serialized precompiled spec caching** (`CompiledSpec` derives `serde::{Serialize, Deserialize}`) to avoid repeated parse latency and peak RSS at runtime/Wasm startup.
2. **Wave 1 Fallback / Differential Reference (Option A2): `icicle-emu` `sleigh-{parse,compile,runtime}` + `pcode`** (commit `ee87d6c`, `MIT OR Apache-2.0`, git-only), kept behind a feature-gated adapter path in case `wazabin-sleigh` hits a semantic bug in Wave 1 T2 differential testing (requires a 3-patch vendor: multi-`ram_space`/`rom_space` + `wordsize`, `MAX_REG_SIZE` 16 -> 64, and `serde` derives on `SleighData`).
3. **Wave 2+ Additive Loader (Option C): Clean-room pure-Rust `.sla` v4 reader** (~800–1,200 LOC using `flate2` + a clean-room `PackedDecode` decoder) to load stock Ghidra-compiled `.sla` files directly (enabling `Hexagon` / `crossbuild` and any exotic processor without C++ FFI).
4. **Explicitly Rejected:** Writing a `.slaspec` compiler from scratch in Wave 1 (Option B), `rbran/sleigh-rs` (unfinished parser-only), `Noelo-Lab/kuna`'s `kuna-sleigh`/`kuna-slacomp` (`Apache-2.0`-only, unpublished, 46.9k LOC), and `mnemonikr/libsla` (C++ FFI, breaks pure-Rust & `wasm32`, `Apache-2.0`-only).

> **Why not `icicle-emu` directly as primary?** Empirical testing against Ghidra HEAD (`c5dfd33`) showed `icicle-emu`'s `sleigh-compile 0.3.0` **fails** on `riscv.lp64d.slaspec` with `multiple ram spaces not supported` (`sleigh-compile/src/lib.rs:297`), rejects `rom_space` (`lib.rs:300`), caps registers at `MAX_REG_SIZE = 16` (rejecting AVX2/AVX-512 32/64-byte `YMM*`/`ZMM*` and AArch64 32-byte `TMPZ*`), lacks `serde` on `SleighData`, uses linear `SequentialMatcher` instead of a decision tree, is not published on crates.io, and omits `license` keys in its subcrate `Cargo.toml` files. `wazabin-sleigh 0.1.15` compiled **6/6** tested Ghidra HEAD specs (including `riscv.lp64d` and `mips32le`), compiles cleanly on `wasm32-unknown-unknown`, is `MIT`-licensed on crates.io, matches our `edition = 2024` (declares MSRV `1.85`; effective MSRV `1.88` via non-optional `wazabin-jstd 0.2.2` and `pest 2.9.7`, still `<= 1.95` workspace MSRV), builds real decision trees, supports arbitrary-width context buffers and multiple spaces, and serializes `CompiledSpec` with `serde`.

---

## 2. Candidate Comparison & Empirical Benchmarks

### 2.1 Option Matrix

| Option | Crate / Repo (Version / Commit) | License | Crates.io | LOC | `wasm32` check | Matcher | Context Width | Max Reg Size | `.sla` v4 / `.slaspec` | `serde` | Verdict |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| **A1** | `wazabin-sleigh` `0.1.15` (deps: `wazabin-pcode 0.1.4`, `wazabin-jstd 0.2.2`, `pest 2.9.7`, `serde`; effective MSRV `1.88`) | `MIT` (all transitive deps `MIT` or `MIT OR Apache-2.0`) | Yes | 25,188 | Pass (6.1 s) | Decision tree (`src/tree.rs`) | Arbitrary (`Vec<u8>`) | Unbounded (`usize`) | `.slaspec` only | Yes (`CompiledSpec`) | **Wave 1 Primary** |
| **A2** | `icicle-emu` `sleigh-{parse,compile,runtime}` (`0.3.0`/`0.3.0`/`0.1.0`), `pcode` (`0.2.0`), commit `ee87d6c` | `MIT OR Apache-2.0` (root `LICENCE-*`; subcrate `Cargo.toml` omits `license`) | No (git only) | 13,314 | Pass (6.5 s) | `SequentialMatcher` (linear scan) | 8 B (`u64`) | `16` B (`MAX_REG_SIZE`) | `.slaspec` (+ `.ldefs` opt) | No | **Wave 1 Fallback** |
| **A3** | `rbran/sleigh-rs` `0.1.5`, commit `fdb9631` (2024-12-29) | `MIT` | Yes | 17,561 | N/A | None | N/A | N/A | Partial `.slaspec` parse | No | **Reject** (README: "unfinished, not ready for use"; no decoder/lifter) |
| **A4** | `kuna-sleigh` + `kuna-slacomp` (`Noelo-Lab/kuna`, `da91e5e`) | `Apache-2.0` ONLY | No (`publish = false`) | 46,891 | Yes (upstream) | Decision tree | Arbitrary | Unbounded | Both `.slaspec` & `.sla` v4 | N/A | **Reject for vendoring** (drops `MIT`); ref & diff oracle only |
| **A5** | `libsla` `1.2.0` + `sleigh-compiler` `2.0.2` + `sleigh-config` `1.0.1` (`mnemonikr`) | `Apache-2.0` | Yes | C++ FFI | **No** (C++ `libsla.a`) | Ghidra C++ | Arbitrary | Unbounded | Both | N/A | **Reject** (violates pure-Rust & `wasm32`) |
| **B** | Custom `.slaspec` compiler + decoder from scratch | `MIT OR Apache-2.0` | Internal | ~10–15k | Yes | Decision tree | Arbitrary | Unbounded | `.slaspec` | Yes | **Reject for Wave 1** (high schedule/bug risk) |
| **C** | Clean-room `.sla` v4 reader + decoder (additive) | `MIT OR Apache-2.0` | Internal | ~1–2k | Yes (`flate2`) | Decision tree (from `.sla`) | Arbitrary | Unbounded | `.sla` v4 | N/A | **Wave 2+ Additive** |

*Note on `wazabin-sleigh` transitive dependencies:* `pest 2.9.7` depends on `pest_stack_guard 1.0.1` -> `psm 0.1.32` (`MIT OR Apache-2.0`). On `wasm32-unknown-unknown`, `pest_stack_guard::remaining_stack()` returns `None` without compiling or calling `stacker`/`psm`. On the 6 native targets supported by `stacker`, `psm` compiles a tiny stack-probe helper; in Wave 2+ if strict zero-asm builds are required, either disable stack probing or use the Wave 2+ `.sla` v4 loader for runtime decoding.

*Note on `icicle-emu` `wasm32` dependencies:* `sleigh-runtime` depends on `ahash 0.8`, which pulls `getrandom 0.4` + `wasm-bindgen` under default features on `wasm32`. If A2 is activated, enable `ahash`'s deterministic/no-rng features or replace internal maps with `BTreeMap`.

### 2.2 Empirical Compile Benchmarks on Ghidra HEAD (`c5dfd33`)

Measured on `x86_64` Linux (`rustc 1.100.1`, `--release`, separate subprocess per spec, `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` for peak RSS):

| Ghidra `.slaspec` (`.slaspec`/`.sinc` family LOC) | `icicle-emu` `sleigh-compile 0.3.0` | `wazabin-sleigh 0.1.15` |
| --- | --- | --- |
| `x86/data/languages/x86-64.slaspec` (39,260 LOC) | **OK** — `168.4 ms`, `25.7 MB` RSS (5,796 ctors, 268 regs, 1,711 userops) | **OK** — `472.2 ms`, `155.3 MB` RSS |
| `x86/data/languages/x86.slaspec` (39,260 LOC) | **OK** — `142.9 ms`, `24.1 MB` RSS (5,078 ctors, 248 regs, 1,617 userops) | **OK** — `396.3 ms`, `138.0 MB` RSS |
| `AARCH64/data/languages/AARCH64.slaspec` (62,458 LOC) | **OK** — `148.4 ms`, `27.2 MB` RSS (5,073 ctors, 461 regs, 624 userops) | **OK** — `506.3 ms`, `176.6 MB` RSS |
| `ARM/data/languages/ARM8_le.slaspec` (22,888 LOC) | **OK** — `69.5 ms`, `14.5 MB` RSS (3,494 ctors, 89 regs, 328 userops) | **OK** — `269.1 ms`, `78.9 MB` RSS |
| `RISCV/data/languages/riscv.lp64d.slaspec` (10,204 LOC) | **FAIL** — `10.2 ms`, `14.4 MB` RSS (`multiple ram spaces not supported`) | **OK** — `61.4 ms`, `28.7 MB` RSS |
| `MIPS/data/languages/mips32le.slaspec` | **OK** — `29.6 ms`, `14.2 MB` RSS (1,646 ctors, 432 regs, 155 userops) | **OK** — `121.9 ms`, `38.4 MB` RSS |
| `Hexagon/data/languages/hexagon.slaspec` (VLIW / `crossbuild`) | *(untested; uses `crossbuild` + 12 B `contextreg`)* | **FAIL** — `29.9 ms` (parse error at line 1031) |

*(Note: `wazabin-sleigh`'s own corpus example reports 142/149 specs compiled against its vendored corpus and explicitly states compatibility is "measured, not asserted", making Wave 1 T2 differential testing against native/QEMU essential.)*

### 2.3 License Firewall for Ghidra Processor Specs

Ghidra's `.slaspec`/`.sinc`/`.ldefs`/`.pspec`/`.cspec` files are **`Apache-2.0`**. Never copy them into `crates/gndli-sleigh` (which is `MIT OR Apache-2.0`). Instead:
- Load `.slaspec` files from an external path (e.g., `GONDELI_SLEIGH_DIR` / `GHIDRA_SRC`) or an optional dedicated data crate (e.g., `gndli-specs-ghidra`, `license = "Apache-2.0"`, carrying Ghidra's verbatim `LICENSE` and `NOTICE`), mirroring how `wazabin-sleigh-precompile` (`MIT AND Apache-2.0`) isolates its vendored `open_sleigh` specs.
- Keep `gndli-sleigh` unit tests (`cargo test`) able to run with tiny synthetic `MIT OR Apache-2.0` `.slaspec` fixtures when `GONDELI_SLEIGH_DIR` is absent, and run the full 4-ISA Ghidra suite whenever specs are present.

---

## 3. Target ISA Survey & Critical SLEIGH Pitfalls

### 3.1 Context Registers, `noflow`, and `globalset`

`define context` partitions a backing register into bitfields that condition constructor matching. Fields fall into **flowing** (propagated across fall-through/edges unless overridden) and **`noflow`** (cleared to default before decoding the next instruction — unless committed to a target address via `globalset(addr, field)`).

| ISA | Context Reg Size | Key Flowing Fields | Key `noflow` / Transient Fields | `.pspec` Defaults |
| --- | ---: | --- | --- | --- |
| **`x86_64`** (`ia.sinc:368,398`) | 8 B | `longMode` (0,0), `addrsize` (4,5), `bit64` (4,4), `opsize` (6,7), `segover` (8,10), `protectedMode` (11,11) | `mandover`/`prefix_{f2,f3,66}` (12,14), `rexWRXBprefix` (15,18), `rexprefix` (19,19), `vexMode` (20,21), `evexL` (22,23), `evexV5`/`vexVVVV` (24,28), `instrPhase` (30,30), `lockprefx` (31,31), `vexMMMMM` (32,36), `evexRp/B/Z/AAA` (37,42) | `x86-64.pspec`: `addrsize=2, opsize=1, rexprefix=0, longMode=1`; `tracked_set`: `DF=0` |
| **`ARM` / `Thumb`** (`ARM.sinc:87-125`) | 8 B | `TMode`/`T`/`LowBitCodeMode`/`ISA_MODE` (0,0), `TEEMode` (4,4) | `LRset` (1,1), `REToverride` (2,2), `CALLoverride` (3,3), `condit` (5,13 — IT block state, `itmode` bit 5), `counter`/`regNum`/`regInc`/`ARMcond`/`ARMcondCk` (14,35) | `ARMCortex.pspec`: `TMode=1, LRset=0`; `tracked_set`: `spsr=0` |
| **`AARCH64`** (`AARCH64instructions.sinc:415,1006`) | 4 B | *(all primary modes encoded in opcode)* | `ImmS_ImmR_*` (0,5), `ShowPAC` (21,21), `PAC_clobber` (22,22), `ShowBTI` (23,23), `ShowMemTag` (24,24) | `AARCH64.pspec` |
| **`RISCV`** (`riscv.reg.sinc:9,1141`) | `$(CONTEXTLEN)` | `MXL` (4,5: `1=32, 2=64, 3=128`) | `reserved` (0,3) | `RV64.pspec` |
| *Future: `PA-RISC`, `Hexagon`* | **12 B** | ISA/packet fields | — | Validates 16 B `ContextState` |

**Pitfalls:**
- **Prefix leakage on x86:** Failing to clear transient `noflow` / prefix bits (`rexprefix`, `mandover`, `vexMode`, `instrPhase`, `lockprefx`) after decoding one instruction corrupts the next instruction.
- **ARM IT blocks (`condit`):** A Thumb-2 `IT` instruction writes `condit` via `globalset(inst_next, ...)` for up to 4 subsequent instructions, shifting the mask each step; `gndli-lift` must propagate `next_context` (including `globalset` overrides) along sequential fall-through within a basic block and record target-address `globalset` commits in the worklist.
- **ARM/Thumb interworking:** `BX`/`BLX` and ELF mapping symbols (`$a`, `$t`, `$d`) determine `TMode` at branch targets and entry points; always mask bit 0 off the fetch address while setting `TMode = target & 1`.
- **`.pspec` `<tracked_set>` vs `<context_set>`:** `<context_set>` seeds `ContextState` for the *decoder*; `<tracked_set>` (e.g., `DF=0`, `spsr=0`) seeds initial *dataflow assumptions* for `gndli-ir` / `gndli-emu`, not decoder bits.
- **Bit ordering:** Never hardcode bit-reversed magic constants (as older snapshots of `icicle-emu` did for Ghidra 10.3 `LONG_MODE_CTX`); always resolve field positions dynamically from the compiled spec's `context_fields` table + `.pspec` `<context_set>`.

### 3.2 Address Spaces & `wordsize`

- **`riscv.reg.sinc:7`:** `define space csreg type=ram_space size=2 wordsize=$(XLEN);` — models the 4,096 CSRs as a secondary word-addressed `ram_space`. Any address passed to `Load`/`Store` in `csreg` is multiplied by `wordsize` (8 bytes on RV64) to obtain a byte offset!
- **Future Harvard / word-addressed ISAs:** `AVR8` (`code` `wordsize=2`, `mem` `wordsize=1`, `codebyte` `wordsize=1`), `PIC12/16/17/24` (`wordsize=2`, `HWSTACK`), `NDS32` (`csreg` `wordsize=4`), `CP1600`, `SuperH`, `Toy` Harvard. `SpaceDef` must store `kind`, `addr_bytes`, `wordsize`, and `is_default`.

### 3.3 Delay Slots & `crossbuild`

- **Delay slots (`delayslot(n)`):** Count is **0** across all four Wave 1 ISAs (`x86`, `AARCH64`, `ARM`, `RISCV`), and nonzero in `MIPS`, `Sparc`, `SuperH`, `SuperH4`, and `Toy`. When `delay_slot_bytes > 0`, the decoder splices the delay-slot instruction's P-Code *before* the branch takes effect, sets `DecodedInst::delay_slot_bytes`, and `gndli-lift` advances fall-through by `len + delay_slot_bytes`.
- **`crossbuild`:** Used exclusively by **`Hexagon`** in Ghidra HEAD (`c5dfd33`). Allows one instruction in a VLIW packet to emit P-Code from a sibling instruction and share temporaries across the packet.

### 3.4 Register Widths, Overlapping Aliases & `unique` Space Sizing

- **Wide SIMD registers:** `x86` `ia.sinc:329-348` defines `YMM0..YMM31` (`size=32`) and `ZMM0..ZMM31` (`size=64`); `AARCH64instructions.sinc:543` defines `TMPZ1..TMPZ6` (`size=32`). `Varnode::size: u32` supports all of them without truncation.
- **Overlapping registers:** `AL` (offset `0`, size `1`), `AH` (offset `1`, size `1` — nonzero offset!), `AX` (`0`, `2`), `EAX` (`0`, `4`), `RAX` (`0`, `8`) share `register` space offsets. `gndli-sleigh` exposes a canonical `RegisterMap` sorted by `(offset, Reverse(size))` so `gndli-ir` can normalize `AH` to `Extract { low_bit: 8, bits: 8, src: RAX }` and `gndli-emu` can map byte slices directly into its register file.
- **`unique` space layout:** Ghidra (`translate.hh:318-324`) partitions `unique` offsets starting from `unique_base`:
  - `RUNTIME_BOOLEAN_INVERT = 0x0`, `RUNTIME_RETURN_LOCATION = 0x80`, `RUNTIME_BITRANGE_EA = 0x100`, `INJECT = 0x200` (all added to `unique_base`), and `ANALYSIS = 0x1000_0000` (fixed high base for decompiler-synthesized temps).
  - When `crossbuild` is present (`slgh_compile.cc:3640-3665`), `unique_allocatemask = 0xff` reserves 8 low/shifted bits (`UNIQUE_CROSSBUILD_POSITION`) so concurrent packet instructions' temporaries do not collide.
  - **Rule for `gndli-sleigh`:** Always keep `unique` as a distinct `AddressSpaceKind::Unique` (never share offset ranges with `register`), normalize per-instruction temporaries cleanly, and tag the spec with `unique_base` and `unique_mask` (0 for Wave 1 ISAs).

### 3.5 `CALLOTHER` Userops & `.cspec` Injection

Ghidra HEAD active (uncommented) `define pcodeop` declaration counts (`2,808` total across the 4 processor directories):
- `x86`: **1,711** (plus 5 commented `#define pcodeop` lines; `1,711` reachable in `x86-64.slaspec`) — e.g., `syscall`, `sysenter`, `LOCK`/`UNLOCK`, `rdtscp`, `in`/`out`, `vmcall`, SIMD/AES/SHA intrinsics.
- `AARCH64`: **647** (`624` reachable in `AARCH64.slaspec`).
- `ARM`: **402** (`328` reachable in `ARM8_le.slaspec`).
- `RISCV`: **48** (all 48 distinct across `RISCV/data/languages/`: 15 `andestar_v5`, 24 dotted `custom0..3*`, 9 in `riscv.{priv,table}.sinc`).

Every `CallOther` carries a resolved `UserOpId` mapped to its string name in `CompiledIsa::user_ops`. Per [CONTRACT_W1.md](../CONTRACT_W1.md) §3.3, every userop used in emulation/lifting must have a `SystemOverlaySpec` entry with an explicit `ExecutionFidelity` (`Architectural`, `Behavioral`, `Stubbed`, `Unmodeled`). **Unregistered userops default to `Unmodeled`** (trapping in `gndli-emu`, preserved as opaque `EffectOp::CallOther` with memory barriers in `gndli-ir`). Named `.cspec` `<callfixup>` and `<callotherfixup>` snippets are compiled as small SLEIGH fragments (or declarative overlay P-Code) and applied during lift.

### 3.6 Ghidra `.sla` v4 Binary Format (Wave 2+ Option C Reference)

Introduced in Ghidra 11.1 (replacing v3 XML). Audited from `slaformat.cc` (258 LOC) and `marshal.hh:510-565`:
1. **Header:** 4 bytes `b"sla\x04"` (`FORMAT_VERSION = 4`).
2. **Compression:** Zlib-compressed stream (`FormatEncode`/`FormatDecode`, 4 KiB chunks) wrapping a `PackedEncode` payload (decodable in pure Rust via `flate2::read::ZlibDecoder`).
3. **Record framing (`PackedFormat`, all structural bytes nonzero):**
   - `0x40` (`01xiiiii`): element start; `0x80` (`10xiiiii`): element end; `0xc0` (`11xiiiii`): attribute.
   - `x` (`0x20`): if 1, a following byte `1iiiiiii` appends 7 ID bits.
   - Attributes are followed by `ttttllll` (4-bit typecode, 4-bit length code): `1` bool (`llll` = 0/1), `2` positive signed int, `3` negative signed int (negated), `4` unsigned int, `5` basic address space index, `6` special space (`0=stack, 1=join, 2=fspec, 3=iop`), `7` UTF-8 string (length encoded as integer, then raw bytes).
   - Non-zero integers encode `llll` follow-on bytes, 7 bits each with MSB marker `0x80` (`llll == 0` encodes `0`).
4. **Schema (`FORMAT_SCOPE = 1`):** `54` attribute IDs (`2..=55`, ID `1` reserved for `ATTRIB_CONTEXT`) and `88` element IDs (`1..=88`, covering spaces, symbols, patterns, pattern expressions, decision trees, constructors, `op_tpl`, `varnode_tpl`, `commit`).

Writing a clean-room v4 reader is straightforward (~800–1,200 LOC including decision-tree evaluation), making Option C ideal for Wave 2+ without delaying Wave 1.

### 3.7 Performance, Memory & Determinism

- `wazabin-sleigh` compiles `AARCH64` in `506 ms` / `176.6 MB` RSS and `x86-64` in `472 ms` / `155.3 MB` RSS (due to `pest` PEG parsing + decision-tree construction).
- **Mitigations to stay far below the `1,024 MiB` `cargo test` peak RSS cap:**
  1. **Precompiled binary cache:** Serialize `CompiledIsa` (`wazabin_sleigh::CompiledSpec` + parsed `.pspec`/`.cspec` + digest) using `postcard` (or `bincode` 2) + `flate2`/`zstd`, keyed by `BLAKE3(sorted .slaspec/.sinc + overlay bytes + format_version)`. Deserialization skips PEG parsing completely (dropping startup RSS from ~177 MB to a few MB and latency to single-digit ms).
  2. **Sequential spec compilation in tests:** Guard full-ISA compilation behind a shared `OnceLock` (or serialize compilation via a mutex) so `cargo test` never compiles 4 large specs concurrently.
  3. **`wasm32` delivery:** Ship precompiled spec blobs (fetched at runtime or embedded via an opt-in feature) instead of parsing 62k-LOC `.sinc` text in-browser; keep `SourceDb::add_file` available for in-memory custom/agent-synthesized specs.
  4. **Determinism:** Inside `gndli-sleigh`, store all symbol, register, space, context-field, and userop lookup tables in `BTreeMap` or sorted `Vec` (zero `HashMap`/`HashSet` iteration in public output or digest computation).

---

## 4. `gndli-sleigh` & `gndli-lift` Architecture (Wave 1)

### 4.1 `gndli-sleigh` Module Layout & Core Types

```text
crates/gndli-sleigh/src/
  lib.rs          // Public facade re-exports matching CONTRACT_W1.md
  model.rs        // PcodeOp, PcodeInst, UserOpId, ContextState, DecodedInst, SpaceDef, RegisterDef
  context.rs      // ContextFieldDef, ContextState named get/set, flow/noflow mask logic
  overlay.rs      // SystemOverlaySpec, ExecutionFidelity, CallFixup, CallOtherFixup
  meta_xml.rs     // Clean-room .ldefs / .pspec / .cspec XML parser (roxmltree)
  backend.rs      // Private SleighBackend trait (Send + Sync)
  wazabin.rs      // Option A1 adapter (wazabin-sleigh 0.1.15 -> gndli-sleigh types)
  icicle.rs       // Option A2 fallback stub (feature = "backend-icicle", Wave 1 contingency)
  cache.rs        // Precompiled spec serialization & BLAKE3 spec_digest
  spec_model.rs   // Versioned clean-room SpecModel -> .slaspec renderer (for custom/unknown ISAs)
  error.rs        // Typed SleighError (thiserror)
```

```rust
pub trait SleighBackend: Send + Sync {
    fn spaces(&self) -> &[SpaceDef];
    fn registers(&self) -> &[RegisterDef];
    fn context_fields(&self) -> &[ContextFieldDef];
    fn user_ops(&self) -> &[String];
    fn max_inst_len(&self) -> u8;
    fn unique_base(&self) -> u64;
    fn unique_mask(&self) -> u32;
    fn decode_raw(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<RawDecoded, SleighError>;
}
```

`CompiledIsa` owns `Arc<dyn SleighBackend>`, `SystemOverlaySpec`, `CallingConvSpec` map, `default_context: ContextState`, `noflow_mask: ContextState`, `tracked_regs: BTreeMap<Varnode, u64>`, and `spec_digest: [u8; 32]`. Its `decode` method is pure, `Send + Sync`, maps `RawDecoded` into `DecodedInst`, enforces every `CONTRACT_W1.md` invariant (explicit `target_space` on `Load`/`Store`, resolved relative `Constant`-space branch target index `op_idx + signed_offset` in `0..=ops.len()`, `len >= 1`, `Varnode::size > 0`), and clears `noflow_mask` (except pending `globalset` overrides) when computing `next_context`.

### 4.2 `CONTRACT_W1.md` Alignment Notes (Folded in `16e56e0`)

1. **`PcodeOp` bit-range opcodes:** The initial draft of `CONTRACT_W1.md` §3.1 omitted `Insert` (Ghidra ID 70), `ZPull` (ID 71, named `Extract` in Ghidra 11 / `wazabin-pcode 0.1.4`), and `SPull` (ID 74, added in Ghidra 12). All three were added to `PcodeOp` (mapping `wazabin-pcode::Opcode::Extract -> PcodeOp::ZPull`). Analysis-only Ghidra opcodes (`MultiEqual`, `Indirect`, `Cast`, `PtrAdd`, `PtrSub`, `CpoolRef`, `New`) stay out of `gndli-sleigh` and live in `gndli-ir`.
2. **Global `globalset` target commits:** `DecodedInst::next_context` covers `inst_next` (fall-through, e.g., ARM `IT` blocks). `DecodedInst::context_commits: Vec<(Address, ContextState, ContextState)>` (target, mask, value) was added so `globalset(target, field)` updates propagate cleanly to non-fall-through targets in `gndli-lift`.
3. **`unique` space invariant:** Single-`DecodedInst` scoping holds for all Wave 1 ISAs; `CONTRACT_W1.md` now notes the future packet-lifetime relaxation when `unique_mask != 0` (`Hexagon` `crossbuild`).
4. **Word-addressed spaces:** `CONTRACT_W1.md` now documents that `Load`/`Store` addresses in spaces with `wordsize > 1` (e.g., RISC-V `csreg`) are word-indexed; multiply by `wordsize` when translating to flat byte offsets.

### 4.3 `gndli-lift` Architecture & CFG Recovery

```text
crates/gndli-lift/src/
  lib.rs          // Public API: Lifter, LiftCache, BasicBlock, CfgEdge, CfgEdgeKind
  cache.rs        // LiftCache trait + deterministic in-memory LRU; host persistent store (cfg-gated)
  lifter.rs       // Single-instruction & cache-backed lift + callfixup/callotherfixup application
  cfg.rs          // Recursive-descent CFG recovery, context worklist, block splitting
  flow.rs         // P-Code terminal analysis -> CfgEdge classification (incl. Thumb LSB handling)
  error.rs        // Typed LiftError
```

- **Content-addressed `LiftCache`:** Keyed by `LiftKey { spec_digest, addr, context, bytes_len, bytes_hash }` (BLAKE3 over the decoded instruction bytes; note: during lookup, slice up to `min(remaining, isa.max_inst_len())` or key by two-level `(spec_digest, addr, context) -> (bytes_len, bytes_hash, DecodedInst)` so `bytes_len` is verified against live memory before accepting a hit — eliminating stale hits on self-modifying code and spec upgrades!).
- **Recursive-descent CFG worklist:** Seeded from function entry `(addr, initial_ctx)` (plus `.pspec` default context, ELF `$a`/`$t` mapping symbols, and `ProgramDb` context paints).
  - Decode sequentially, applying `next_context` at each step. Stop a trace at `Branch`, `CBranch`, `BranchInd`, `Call` (push `CallFallthrough` unless callee is marked `noreturn`), `CallInd`, `Return`, `Trap`, or an already-visited `(addr, ctx)`.
  - If a branch lands inside the middle of an already-decoded instruction sequence, split the existing `BasicBlock` at that address (unless mid-instruction; overlapping-instruction code is modeled as a distinct block keyed by `(addr, ctx)`).
  - Preserve unresolved `BranchInd`/`CallInd` as `CfgEdge { kind: Indirect, target: None, target_context: None }`. Jump-table recovery and dynamic trace edges attach resolved targets later with explicit `Provenance` in `ProgramDb`.
  - Keep `(addr, ctx)` in the visited set so the same bytes decoded under two contexts (e.g., ARM `TMode=0` vs `TMode=1`) never collide.
- **Versioned Spec Synthesis Lifecycle (Wave 5 / Unknown ISAs):** `SpecModel` models custom ISAs as data (never hardcoded Rust opcodes), renders `.slaspec`/`.pspec`/`.cspec`/`.ldefs`, validates through a 6-rung ladder (compile -> decode/overlap -> external disasm -> compiler test probe -> differential execution -> post-decompilation sanity), and applies fixes strictly as `spec_digest` version bumps so cached lifts invalidate automatically while preserving address-anchored `ProgramDb` annotations.

---

## 5. Wave 1 Verification Plan

| Check | Target | Pass Criterion |
| --- | --- | --- |
| **T1 Synthetic `.slaspec`** | All 4 Wave 1 spaces, `noflow`, `globalset`, `wordsize > 1`, `unique`, `CallOther` | 100% pass offline without external Ghidra specs; `LiftCache` SMC invalidation & mid-block split tests pass; byte-identical output across runs |
| **T1 Precompile Round-Trip** | `x86-64`, `AARCH64`, `ARM8_le`, `riscv.lp64d` | Serialize -> deserialize `CompiledIsa`; identical `spec_digest` and identical `DecodedInst` on reference vectors |
| **T1 `CONTRACT_W1` Invariants** | `DecodedInst` & `BasicBlock` | Fuzz invalid/truncated bytes (`0..=16` B); zero panics; every `Load`/`Store` has `target_space`; relative branches within `0..=ops.len()` |
| **T2 ISA Differential** | `x86_64` (REX/VEX/EVEX/`rep`/`CMOVcc`), `aarch64` (`CSEL`/`LDXR`/`MRS`/`STP`), `arm`/`thumb` (`BX`/`BLX` interworking, `IT` blocks, `PC+4`/`PC+8`), `riscv64` (`RV64GC` compressed `C.*`, `CSR*`) | Mnemonic/length parity vs `objdump` / Ghidra; semantic parity vs `gndli-emu` + native/`qemu-user` on `eval/corpus_gen/` |
| **T5 RSS & `wasm32`** | `cargo test -p gndli-sleigh -p gndli-lift` & `wasm32-unknown-unknown` | Peak RSS `< 1,024 MiB` (target `< 400 MiB`); `wasm32` builds cleanly and decodes a sample instruction inside `wasmtime` |
