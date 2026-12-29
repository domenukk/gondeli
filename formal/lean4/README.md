<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Gondeli Lean 4 Formal Verification Suite

Zero-dependency Lean 4 kernel proofs covering core invariants of Gondeli's
policy, IR arithmetic, inline shadow-memory, memory alignment, and type-store
subsystems.

## Modules

| Module | Rust Source | Verified Properties |
| --- | --- | --- |
| `Gondeli.BitVec` | `crates/gndli-ir/src/{ir_ops,opt_rules,opt_idioms}.rs` | `bit_mask` / `mask_u128` idempotence, monotonicity, upper bounds, and stability; `sext_u128` sign-bit preservation, truncation round-trip, and non-negative equivalence to zero-extension; shift bounds; arbitrary-width `BitVec` algebraic laws; exact soundness of `verify_unsigned_magic` and the classic Hacker's Delight unsigned magic-multiplier division precondition. |
| `Gondeli.Policy` | `crates/gndli-core/src/policy.rs` | `DecompilePolicy` and `AnalysisPolicy` bounded join-semilattice and absorption laws, strict monotonicity of fallible `merge` (downgrade rejection), and `check_decompile` / `check_ir_output` / `check_disasm` soundness over arbitrary merge chains. |
| `Gondeli.Shadow` | `crates/gndli-emu/src/{vmi,shadow}.rs`, `crates/gndli-core/src/modes.rs`, `crates/gndli-jit/src/{abi,tier2_shadow_plan}.rs` | `AsanAndTaint` packed-byte (`0x80` poison, `0x7F` taint) disjointness, CAS closure isolation, and commutativity across arbitrary traces; `ShadowTagMode` discriminant round-trip and disjointness from JIT inline modes; Kleene cancellation and non-interference soundness; `0x84` constant-bucket flat-lattice `smear_abs`, XOR-OR prologue guard, and fixed-point soundness. |
| `Gondeli.Memory` | `crates/gndli-core/src/{modes,id,types,bytes}.rs`, `crates/gndli-jit/src/abi.rs`, `crates/gndli-system/src/sys_sanitizers.rs` | Arbitrary `2^k` alignment and 4 KiB `AlignedVpn` / `TLB_INVALID_TAG` properties; `align_up` bounds, divisibility, idempotence, minimality, checked `u64` overflow detection, and saturating `u64` equivalence; `AddrRange` non-emptiness, containment preorder, disjointness symmetry, and intersection; `KasanShadowCheck` granule mapping, injectivity, tail checks, and span chunk bounds. |
| `Gondeli.TypeStore` | `crates/gndli-core/src/{id,types}.rs`, `crates/gndli-agent/src/vcs/merge.rs` | `next_nonzero_u64` non-zero wrap and bijection on `u64 \ {0}`; `TypeStore::put_with_id` monotonic `next_id`, idempotence, `Opaque` finalization, and immutability of already-defined entries across traces; two-pass `merge_type_uids` left-side preservation, non-colliding key preservation, base-deletion exclusion, fresh colliding-key allocation, and injectivity. |

## Verification

Run the fail-closed verifier (builds with `lake build`, forbids `sorry`,
`admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, and audits every
theorem with `#print axioms` against `{propext, Classical.choice, Quot.sound}`):

```sh
python3 formal/verify_lean.py
```

## Rust drift closure

- `manifest.toml` pins every modelled Rust item as `(lean_module, rust_file, symbol, anchor,
  coverage, blake3)`. The verifier locates each item by its unique `anchor`, extracts the
  brace-balanced item together with its outer `#[...]` attributes, and compares its BLAKE3 hash; any Rust edit without a matching
  manifest update fails loudly. Every Rust file cited in the table above must be pinned.
  After re-checking the Lean model against a Rust change, re-pin with
  `python3 formal/verify_lean.py --update-manifest`.
- `DumpVectors.lean` (`lake exe dump_vectors <dir>`) evaluates the verified definitions on
  exhaustive finite domains (`DecompilePolicy`/`AnalysisPolicy` merge/join/meet/order and
  all length `<= 2` merge chains, all 256 packed shadow cells, `ShadowTagMode` decoding, and
  the Kleene clean-operand absorption table) plus seeded/boundary inputs (`BitVec` masks and
  sign extension, `AlignedVpn`, checked/saturating `align_up`, `AddrRange`, KASAN granules,
  `next_nonzero_u64`, `put_with_id` traces). The committed `vectors/*.tsv` must match a fresh
  dump byte-for-byte (`--bless-vectors` regenerates them).
- `crates/gndli-core/tests/lean_diff.rs` replays every vector bit-for-bit: `coverage = "core"`
  rows against the real `gndli-core` API, `coverage = "reference"` rows against hand-maintained,
  semantically equivalent copies of the hash-pinned spans in other crates (the copies are pinned
  too, as `[[harness]]`); `coverage = "pinned"` items are proof-only.
- `leanchecker` (when installed; mandatory with `--require-leanchecker`) re-checks every proof
  module in a fresh kernel environment.
