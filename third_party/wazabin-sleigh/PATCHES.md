# Local Patches to `wazabin-sleigh` 0.1.15

- **Upstream crate:** `wazabin-sleigh` `0.1.15` (crates.io, repository `https://github.com/wazabin/sleigh`)
- **License:** `MIT` (verbatim upstream `LICENSE` preserved alongside this file)
- **Trimmed files:** Omitted upstream `benches/`, `examples/`, `tests/`, `Cargo.lock`, `.cargo-ok`, `.cargo_vcs_info.json`, and `Cargo.toml.orig`, and removed the corresponding `[[bin]]`/`[[example]]`/`[[bench]]`/`[[test]]`/`[dev-dependencies.*]` sections from `Cargo.toml`.

## Patch 1 — Disambiguate 1-arg literal-integer calls from `SubPieceMsb` (`src/resolve.rs`)

`wazabin-sleigh`'s PEG grammar parses `ident(int)` as `ExpressionTy::SubPieceMsb { src: Ident::Global(ident), count: int }`. In `resolve_pcode_expr`, if `ident` is a declared `define pcodeop`, `macro`, or builtin (and not shadowed by `action_locals` or `local_interner`), it was previously left as `SubPieceMsb` over an implicit undefined local temporary — silently dropping macro bodies such as ARM Thumb `SetThumbMode(1)` on `bl`/`blx`/`tbb` and failing flat P-Code lowering with `raw p-code lowering does not support a discarded value expression`.

Rewrite matching `SubPieceMsb` nodes into 1-argument `PcodeOp`, `MacroCall`, or `FunctionCall` expressions carrying `SizedInt { value: count as u64, size: None }`.

## Patch 2 — Never bind disassembly-action assignments to token fields (`src/resolve.rs`)

In `resolve_action` (`UnresolvedAction::Assign`), token fields (`FieldParent::Token(_)`) are read-only bit slices of the instruction stream and cannot be assigned. Previously, an action-local variable sharing a name with an unrelated token field — such as ARM Thumb-2 `thLsbImm`'s `[ lsb = (imm3_shft<<2) | imm2_shft; ]` colliding with `ARMinstructions.sinc`'s 32-bit token field `lsb=(7,11)` — bound to the token field and appended a 4-byte operand onto the 2-byte second halfword, causing Thumb-2 `ubfx`/`bfi`/`sbfx`/`bfc` to return `NoMatch`.

Evaluate the RHS before binding the LHS, and treat `FieldParent::Token(_)` hits as unassignable so `mint_action_target` creates a constructor-scoped global local in `action_locals`.

## Patch 3 — Saturate non-negative action shifts `>= 64` (`src/action.rs`)

Ghidra's `AARCH64instructions.sinc` (`DecodeWMask64`) evaluates `... << (64 - b_1621)`, which yields shift distance `64` whenever `immr == 0` (affecting AArch64 64-bit `and`/`tst`/`ubfx`). Upstream `Expr::eval_fallible` returned `None` (`DecodeError::InvalidAction`) for shift distance `>= 64`.

In Ghidra's C++ `slghpatexpress.cc`, `LeftShiftExpression` and `RightShiftExpression` operate on signed 64-bit `intb`. Saturate non-negative shift distances `>= 64` deterministically without UB or wrapping: `0` for `Shl`, and arithmetic sign-fill `l >> 63` for `Shr` (preserving `None` for negative shift distances). Updated the matching unit test in `src/action.rs`.

## Patch 4 — Evaluate `attach names` fields to raw integer values in P-Code (`src/runtime/pcode/collect.rs`)

In Ghidra SLEIGH (`NameSymbol`), `attach names [ field ] [ name0 name1 ... ]` overrides only the disassembly display string; referencing the field inside a P-Code semantic body yields its raw decoded bitfield integer (e.g., ARM Thumb-2 `ARMTHUMBinstructions.sinc` `mrc`/`mcr`/`cdp` using `thcpn`, `thCRn`, and `thCRm`, such as `mrc p15, 0, r5, c13, c0, 3` reading `TPIDRURO`). Upstream `resolve_field_value` returned `None` for `FieldValue::String(_)`, leaving `Ident::Field` unresolved and failing flat P-Code lowering with `unresolved field reached p-code lowering`.

Return `Some(Resolved::Int { value: raw_value, size })` for `FieldValue::String(_)` (preserving sign-extension already applied by `instance.field_value`).
