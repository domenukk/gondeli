# `uluru` (Clean-Room Replacement)

A clean-room, zero-dependency, `#![no_std]`, `#![forbid(unsafe_code)]` fixed-capacity
least-recently-used (LRU) cache implementing the public API surface of `uluru 3.1.0`.

## Provenance & Licensing

This crate is an original implementation written from scratch for Gondeli using only
the public API contract of `uluru 3.1.0` (`LRUCache`, `Iter`, and their public methods
and trait implementations). It contains no code, comments, or documentation from the
upstream `uluru` repository.

It is dual-licensed under **MIT OR Apache-2.0** (see [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE)) so transitive consumers of `uluru` (such as
`gix-pack`) remain under Gondeli's permissive license policy.

## Design Notes

- **Storage:** Fixed-size inline array of `Option<Node<T>>` slots indexed by `usize`
  and threaded as an intrusive index-based doubly-linked list (most-recently-used at
  the head, least-recently-used at the tail).
- **No `unsafe`, no dependencies:** `LRUCache::new` is `const fn` for all `T` (without
  `Copy` or `Default` bounds) via inline `const { None }` array initialization.
- **Zero capacity (`N == 0`):** `insert` immediately returns `Some(val)` without
  panicking; all lookup and iteration methods behave as an empty cache.
- **Large capacities:** Because links use `usize`, capacity is not capped at `65_534`
  (only constrained by available memory and target layout limits).

## Workspace Wiring

Override the crates.io package in the root `Cargo.toml`:

```toml
[patch.crates-io]
uluru = { path = "third_party/uluru-mit" }
```
