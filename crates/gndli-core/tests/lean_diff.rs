//! Lean 4 ↔ Rust Tier-1 differential test.
//!
//! Replays the vectors emitted by `lake exe dump_vectors` (`formal/lean4/vectors/*.tsv`, evaluated
//! by the kernel-checked `Gondeli.*` Lean definitions) against Rust and asserts bit-for-bit
//! equality. Rows modelling `gndli-core` call the real `gndli-core` public API. Rows modelling
//! spans in other crates (`gndli-ir` masks, `gndli-emu` packed shadow cells, `gndli-jit` `0x84`
//! smear lattice, `gndli-system` KASAN granules) cannot be called from here, so they are replayed
//! against hand-maintained, semantically equivalent copies of those spans in [`reference`].
//! `formal/lean4/manifest.toml` pins every original span by BLAKE3 (`[[span]]`) and the
//! [`reference`] module itself (`[[harness]]`), so `formal/verify_lean.py` fails if either the
//! Rust source or a copy changes without a reviewed re-pin.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AlignedVpn, AnalysisPolicy, DecompilePolicy, ProgramError,
    ShadowTagMode, TypeDef, TypeId, TypeStore, align_up_saturating,
};

/// JIT inline `BitExact` block-key discriminant (`gndli-jit` `abi.rs`).
const SHADOW_MODE_BITEXACT_INLINE: u8 = 0x81;
/// JIT `0x84` constant-bucket specialization discriminant (`gndli-jit` `abi.rs`).
const SHADOW_MODE_BITEXACT_SPECIALIZED: u8 = 0x84;
/// `DecompilePolicy` domain size.
const DECOMPILE_DOMAIN: usize = 2;
/// `AnalysisPolicy` domain size (`2 x 2 x 2`).
const ANALYSIS_DOMAIN: usize = 8;
/// Number of exhaustive `merge_chain` rows (`8 * (1 + 8 + 64)`).
const CHAIN_ROWS: usize =
    ANALYSIS_DOMAIN * (1 + ANALYSIS_DOMAIN + ANALYSIS_DOMAIN * ANALYSIS_DOMAIN);
/// Action label passed to policy checks.
const ACTION: &str = "lean-diff";
/// Marker for `none` in vector files.
const NONE: &str = "-";
/// `TypeDef::Float` width used to probe allocation (never used by traces).
const PROBE_FLOAT_BITS: u32 = 64;
/// JSON key of the serialized `TypeStore` id counter.
const NEXT_ID_KEY: &str = "\"next_id\":";

/// Semantically equivalent copies of hash-pinned spans outside `gndli-core` (see module docs).
mod reference {
    /// `gndli-emu/src/vmi.rs` `ASAN_POISON_BIT`.
    pub const ASAN_POISON_BIT: u8 = 0x80;
    /// `gndli-emu/src/vmi.rs` `TAINT_TAG_MASK`.
    pub const TAINT_TAG_MASK: u8 = 0x7F;
    /// Lower bound of `KasanShadowCheck::new` scale clamp.
    pub const KASAN_MIN_SCALE: u8 = 1;
    /// Upper bound of `KasanShadowCheck::new` scale clamp.
    pub const KASAN_MAX_SCALE: u8 = 6;
    /// Byte bit width used by `mask_u8`.
    const BYTE_BITS: u8 = 8;
    /// `u128` bit width used by the `ir_ops` helpers.
    const U128_BITS: u16 = 128;

    /// `gndli-ir/src/ir_ops.rs` `bit_mask`.
    pub const fn bit_mask(bits: u16) -> u128 {
        if bits == 0 {
            0
        } else if bits >= U128_BITS {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        }
    }

    /// `gndli-ir/src/ir_ops.rs` `mask_u128`.
    pub const fn mask_u128(value: u128, bits: u16) -> u128 {
        value & bit_mask(bits)
    }

    /// `gndli-ir/src/ir_ops.rs` `sext_u128`.
    pub const fn sext_u128(value: u128, bits: u16) -> i128 {
        if bits == 0 {
            0
        } else if bits >= U128_BITS {
            value.cast_signed()
        } else {
            let shift = U128_BITS - bits;
            (value << shift).cast_signed() >> shift
        }
    }

    /// `gndli-jit/src/tier2_shadow_plan.rs` `mask_u8`.
    pub const fn mask_u8(size: u8) -> u8 {
        if size >= BYTE_BITS {
            0xFF
        } else if size == 0 {
            0
        } else {
            (1u8 << size) - 1
        }
    }

    /// `gndli-jit/src/tier2_shadow_plan.rs` `smear_abs`.
    pub const fn smear_abs(a: Option<u8>, ob: Option<Option<u8>>, dst_size: u8) -> Option<u8> {
        let a_zero = matches!(a, Some(0));
        let b_zero = match ob {
            None => true,
            Some(Some(0)) => true,
            Some(_) => false,
        };
        if a_zero && b_zero {
            return Some(0);
        }
        let a_nz = matches!(a, Some(v) if v != 0);
        let b_nz = matches!(ob, Some(Some(v)) if v != 0);
        if a_nz || b_nz {
            return Some(mask_u8(dst_size));
        }
        None
    }

    /// Concrete smeared `BitExact` binary shadow output (`ShadowState` semantics).
    pub const fn smear_concrete(a: u8, b: u8, dst_size: u8) -> u8 {
        if a == 0 && b == 0 {
            0
        } else {
            mask_u8(dst_size)
        }
    }

    /// `gndli-system/src/sys_sanitizers.rs` `KasanShadowCheck::shadow_addr`.
    pub const fn kasan_shadow_addr(addr: u64, offset: u64, scale: u8) -> u64 {
        (addr >> scale).wrapping_add(offset)
    }

    /// Single-byte permission predicate of `check_kasan_span` (`chunk == 1`).
    pub const fn kasan_byte_allowed(off: u8, sval: u8) -> bool {
        sval == 0 || !(sval.cast_signed() < 0 || off >= sval)
    }

    /// `gndli-core/src/types.rs` private `align_up` (checked power-of-two rounding).
    pub const fn align_up_checked(value: u64, align: u64) -> Option<u64> {
        let mask = align.saturating_sub(1);
        match value.checked_add(mask) {
            Some(v) => Some(v & !mask),
            None => None,
        }
    }
}

/// One parsed vector row (`tag` + columns), tagged with its 1-based source line.
struct Row<'a> {
    line: usize,
    cols: Vec<&'a str>,
}

impl Row<'_> {
    fn tag(&self) -> &str {
        self.cols[0]
    }

    fn col(&self, idx: usize) -> &str {
        self.cols
            .get(idx)
            .copied()
            .unwrap_or_else(|| panic!("line {}: missing column {idx}", self.line))
    }

    fn h64(&self, idx: usize) -> u64 {
        u64::from_str_radix(self.col(idx), 16)
            .unwrap_or_else(|e| panic!("line {}: bad u64 hex: {e}", self.line))
    }

    fn h128(&self, idx: usize) -> u128 {
        u128::from_str_radix(self.col(idx), 16)
            .unwrap_or_else(|e| panic!("line {}: bad u128 hex: {e}", self.line))
    }

    fn h8(&self, idx: usize) -> u8 {
        u8::from_str_radix(self.col(idx), 16)
            .unwrap_or_else(|e| panic!("line {}: bad u8 hex: {e}", self.line))
    }

    fn h16(&self, idx: usize) -> u16 {
        u16::from_str_radix(self.col(idx), 16)
            .unwrap_or_else(|e| panic!("line {}: bad u16 hex: {e}", self.line))
    }

    fn bit(&self, idx: usize) -> bool {
        match self.col(idx) {
            "1" => true,
            "0" => false,
            other => panic!("line {}: bad bool `{other}`", self.line),
        }
    }

    fn opt64(&self, idx: usize) -> Option<u64> {
        if self.col(idx) == NONE {
            None
        } else {
            Some(self.h64(idx))
        }
    }
}

fn load(name: &str) -> String {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "formal",
        "lean4",
        "vectors",
        name,
    ]
    .iter()
    .collect();
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn rows(text: &str) -> Vec<Row<'_>> {
    let parsed: Vec<Row<'_>> = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
        .map(|(i, l)| Row {
            line: i + 1,
            cols: l.split('\t').collect(),
        })
        .collect();
    assert!(!parsed.is_empty(), "vector file has no rows");
    parsed
}

fn ok_value<T>(res: Result<T, ProgramError>) -> Option<T> {
    // HYGIENE: the Lean model encodes every rejected merge as `none`; the message is irrelevant.
    res.ok()
}

fn dp(s: &str) -> DecompilePolicy {
    match s {
        "A" => DecompilePolicy::Allowed,
        "F" => DecompilePolicy::Forbidden,
        other => panic!("bad DecompilePolicy `{other}`"),
    }
}

fn ap(s: &str) -> AnalysisPolicy {
    let b = s.as_bytes();
    assert_eq!(b.len(), 3, "bad AnalysisPolicy `{s}`");
    AnalysisPolicy::new()
        .with_decompile(dp(&s[..1]))
        .with_ir_output(b[1] == b'1')
        .with_disasm(b[2] == b'1')
}

fn opt_policy<T: Copy>(s: &str, parse: fn(&str) -> T) -> Option<T> {
    if s == NONE { None } else { Some(parse(s)) }
}

/// Assert `join` is the least upper bound and `meet` the greatest lower bound of `p`, `q`
/// with respect to the restriction order induced by Rust `merge` (`a <= b` iff `a.merge(b)` is
/// `Ok`), over the full finite domain.
fn check_lattice<T: Copy + PartialEq + core::fmt::Debug>(
    domain: &[T],
    merge: fn(T, T) -> Result<T, ProgramError>,
    row: &Row<'_>,
    parse: fn(&str) -> T,
) {
    let p = parse(row.col(1));
    let q = parse(row.col(2));
    let join = parse(row.col(4));
    let meet = parse(row.col(5));
    let le = |a: T, b: T| merge(a, b).is_ok();
    assert_eq!(le(p, q), row.bit(6), "line {}: le", row.line);
    assert_eq!(
        ok_value(merge(p, q)),
        opt_policy(row.col(3), parse),
        "line {}: merge",
        row.line
    );
    assert!(
        le(p, join) && le(q, join),
        "line {}: join is not an upper bound",
        row.line
    );
    assert!(
        le(meet, p) && le(meet, q),
        "line {}: meet is not a lower bound",
        row.line
    );
    for &r in domain {
        if le(p, r) && le(q, r) {
            assert!(le(join, r), "line {}: join not least vs {r:?}", row.line);
        }
        if le(r, p) && le(r, q) {
            assert!(le(r, meet), "line {}: meet not greatest vs {r:?}", row.line);
        }
    }
}

#[test]
fn policy_vectors_exhaustive() {
    let text = load("policy.tsv");
    let dps = [DecompilePolicy::Allowed, DecompilePolicy::Forbidden];
    let mut aps = Vec::with_capacity(ANALYSIS_DOMAIN);
    for d in dps {
        for ir in [true, false] {
            for dis in [true, false] {
                aps.push(
                    AnalysisPolicy::new()
                        .with_decompile(d)
                        .with_ir_output(ir)
                        .with_disasm(dis),
                );
            }
        }
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut counts = [0usize; 5];
    for row in rows(&text) {
        let fresh = seen.insert(row.cols.join("\t"));
        assert!(fresh, "line {}: duplicate row", row.line);
        match row.tag() {
            "dp" => {
                let p = dp(row.col(1));
                assert_eq!(p.check(ACTION).is_ok(), row.bit(2), "line {}", row.line);
                assert_eq!(p.is_allowed(), row.bit(3), "line {}", row.line);
                assert_eq!(p.is_forbidden(), !row.bit(3), "line {}", row.line);
                counts[0] += 1;
            }
            "dm" => {
                check_lattice(&dps, DecompilePolicy::merge, &row, dp);
                counts[1] += 1;
            }
            "ap" => {
                let p = ap(row.col(1));
                assert_eq!(
                    p.check_decompile(ACTION).is_ok(),
                    row.bit(2),
                    "line {}",
                    row.line
                );
                assert_eq!(p.allow_decompile(), row.bit(2), "line {}", row.line);
                assert_eq!(
                    p.check_ir_output(ACTION).is_ok(),
                    row.bit(3),
                    "line {}",
                    row.line
                );
                assert_eq!(
                    p.check_disasm(ACTION).is_ok(),
                    row.bit(4),
                    "line {}",
                    row.line
                );
                counts[2] += 1;
            }
            "am" => {
                check_lattice(&aps, AnalysisPolicy::merge, &row, ap);
                counts[3] += 1;
            }
            "ac" => {
                let init = ap(row.col(1));
                let updates: Vec<AnalysisPolicy> = row
                    .col(2)
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(ap)
                    .collect();
                let got = ok_value(updates.iter().try_fold(init, |acc, u| acc.merge(*u)));
                assert_eq!(
                    got,
                    opt_policy(row.col(3), ap),
                    "line {}: merge_chain",
                    row.line
                );
                counts[4] += 1;
            }
            other => panic!("line {}: unknown tag `{other}`", row.line),
        }
    }
    let expected = [
        DECOMPILE_DOMAIN,
        DECOMPILE_DOMAIN * DECOMPILE_DOMAIN,
        ANALYSIS_DOMAIN,
        ANALYSIS_DOMAIN * ANALYSIS_DOMAIN,
        CHAIN_ROWS,
    ];
    assert_eq!(
        counts, expected,
        "policy domain must be covered exhaustively"
    );
}

fn abs_mask(s: &str) -> Option<u8> {
    if s == "N" {
        None
    } else {
        Some(u8::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad AbsMask `{s}`: {e}")))
    }
}

/// Every 8-bit value, for exhaustive cell/byte checks.
fn byte_domain() -> core::ops::RangeInclusive<u8> {
    0..=u8::MAX
}

fn concretize(a: Option<u8>) -> Vec<u8> {
    a.map_or_else(|| byte_domain().collect(), |v| vec![v])
}

fn kleene_absorbed(c: u8, t: u8, op: fn(u8, u8) -> u8) -> bool {
    byte_domain().all(|x| op(c, x) == op(c, t))
}

#[test]
fn shadow_vectors_exhaustive() {
    use reference::{ASAN_POISON_BIT as P, TAINT_TAG_MASK as M};
    let text = load("shadow.tsv");
    let mut cells: BTreeSet<u8> = BTreeSet::new();
    for row in rows(&text) {
        match row.tag() {
            "cell" => {
                let c = row.h8(1);
                let t = row.h8(2);
                let n = row.line;
                assert!(cells.insert(c), "line {n}: duplicate cell");
                assert_eq!((c & P) != 0, row.bit(3), "line {n}: is_poisoned");
                assert_eq!(c & M, row.h8(4), "line {n}: load_taint");
                assert_eq!((c & P) | (t & M), row.h8(5), "line {n}: set_taint");
                assert_eq!(
                    (c & P) | ((c & M) | (t & M)),
                    row.h8(6),
                    "line {n}: or_taint"
                );
                assert_eq!(c & P, row.h8(7), "line {n}: clear_taint");
                assert_eq!(c | P, row.h8(8), "line {n}: poison");
                assert_eq!(c & M, row.h8(9), "line {n}: unpoison");
                let mode = ShadowTagMode::from_u8(c).map(ShadowTagMode::as_u8);
                let want = if row.col(10) == NONE {
                    None
                } else {
                    Some(row.h8(10))
                };
                assert_eq!(mode, want, "line {n}: ShadowTagMode::from_u8");
                if let Some(m) = mode {
                    assert_eq!(m, c, "line {n}: ShadowTagMode round-trip");
                }
                assert_eq!(c ^ t, row.h8(11), "line {n}: xor");
                assert_eq!(c.wrapping_sub(t), row.h8(12), "line {n}: sub");
                assert_eq!(c & t, row.h8(13), "line {n}: and");
                assert_eq!(c.wrapping_mul(t), row.h8(14), "line {n}: mul");
                assert_eq!(c | t, row.h8(15), "line {n}: or");
                let ops: [fn(u8, u8) -> u8; 3] = [|a, b| a & b, u8::wrapping_mul, |a, b| a | b];
                for (idx, op) in ops.into_iter().enumerate() {
                    let clean = row.h64(16 + idx) == 0;
                    assert_eq!(
                        clean,
                        kleene_absorbed(c, t, op),
                        "line {n}: kleene op {idx}"
                    );
                }
            }
            "mask" => {
                let s = row.h8(1);
                assert_eq!(
                    reference::mask_u8(s),
                    row.h8(2),
                    "line {}: mask_u8",
                    row.line
                );
            }
            "smear" => {
                let a = abs_mask(row.col(1));
                let b = abs_mask(row.col(2));
                let s = row.h8(3);
                let want = abs_mask(row.col(4));
                assert_eq!(
                    reference::smear_abs(a, Some(b), s),
                    want,
                    "line {}",
                    row.line
                );
                for ca in concretize(a) {
                    for cb in concretize(b) {
                        let out = reference::smear_concrete(ca, cb, s);
                        assert!(want.is_none_or(|m| m == out), "line {}: unsound", row.line);
                    }
                }
            }
            other => panic!("line {}: unknown tag `{other}`", row.line),
        }
    }
    assert_eq!(
        cells.len(),
        usize::from(u8::MAX) + 1,
        "all 256 cells covered"
    );
    for disc in [
        SHADOW_MODE_BITEXACT_INLINE,
        SHADOW_MODE_BITEXACT_SPECIALIZED,
    ] {
        assert_eq!(
            ShadowTagMode::from_u8(disc),
            None,
            "JIT discriminant {disc:#x} disjoint"
        );
    }
}

#[test]
fn bitvec_vectors() {
    let text = load("bitvec.tsv");
    for row in rows(&text) {
        match row.tag() {
            "mask" => {
                let bits = row.h16(1);
                assert_eq!(reference::bit_mask(bits), row.h128(2), "line {}", row.line);
            }
            "mu" => {
                let v = row.h128(1);
                let bits = row.h16(2);
                assert_eq!(
                    reference::mask_u128(v, bits),
                    row.h128(3),
                    "line {}",
                    row.line
                );
                let sext = reference::sext_u128(v, bits).cast_unsigned();
                assert_eq!(sext, row.h128(4), "line {}: sext", row.line);
            }
            other => panic!("line {}: unknown tag `{other}`", row.line),
        }
    }
}

#[test]
fn memory_vectors() {
    let text = load("memory.tsv");
    for row in rows(&text) {
        let n = row.line;
        match row.tag() {
            "adown" => {
                let va = row.h64(1);
                let k = row.h64(2);
                let want = row.h64(3);
                assert_eq!(va & !((1u64 << k) - 1), want, "line {n}: align_down");
                if k == u64::from(AlignedVpn::PAGE_SHIFT) {
                    assert_eq!(AlignedVpn::from_va(va).as_va(), want, "line {n}: from_va");
                }
            }
            "vpn" => {
                let va = row.h64(1);
                assert_eq!(
                    AlignedVpn::from_va(va).as_va(),
                    row.h64(2),
                    "line {n}: from_va"
                );
                assert_eq!(
                    AlignedVpn(va).is_aligned(),
                    row.bit(3),
                    "line {n}: is_aligned"
                );
                assert_eq!(AlignedVpn::new(va).is_ok(), row.bit(3), "line {n}: new");
                assert_eq!(AlignedVpn(va).pfn(), row.h64(4), "line {n}: pfn");
            }
            "pfn" => {
                let got = AlignedVpn::checked_from_pfn(row.h64(1)).map(AlignedVpn::as_va);
                assert_eq!(got, row.opt64(2), "line {n}: checked_from_pfn");
            }
            "aupc" => {
                let v = row.h64(1);
                let align = 1u64 << row.h64(2);
                let want = row.opt64(3);
                assert_eq!(
                    reference::align_up_checked(v, align),
                    want,
                    "line {n}: align_up"
                );
                if let Some(r) = want {
                    assert_eq!(
                        align_up_saturating(v, align),
                        r,
                        "line {n}: saturating agrees"
                    );
                }
            }
            "aups" => {
                let got = align_up_saturating(row.h64(1), row.h64(2));
                assert_eq!(got, row.h64(3), "line {n}: align_up_saturating");
            }
            "kaddr" => {
                let got = reference::kasan_shadow_addr(row.h64(1), row.h64(2), row.h8(3));
                assert_eq!(got, row.h64(4), "line {n}: kasan shadow_addr");
            }
            "kclamp" => {
                let got = row
                    .h8(1)
                    .clamp(reference::KASAN_MIN_SCALE, reference::KASAN_MAX_SCALE);
                assert_eq!(got, row.h8(2), "line {n}: kasan clamp");
            }
            "kallow" => {
                let sval = row.h8(1);
                let mask = (0..u8::BITS as u8).fold(0u8, |acc, off| {
                    acc | (u8::from(reference::kasan_byte_allowed(off, sval)) << off)
                });
                assert_eq!(mask, row.h8(2), "line {n}: kasan byte predicate");
            }
            other => panic!("line {n}: unknown tag `{other}`"),
        }
    }
}

fn range(s: &str) -> AddrRange {
    let parts: Vec<&str> = s.split(':').collect();
    assert_eq!(parts.len(), 3, "bad range `{s}`");
    let p = |i: usize| u64::from_str_radix(parts[i], 16).unwrap_or_else(|e| panic!("`{s}`: {e}"));
    let space = u16::try_from(p(0)).unwrap_or_else(|e| panic!("`{s}`: {e}"));
    AddrRange {
        space: AddressSpaceId(space),
        start: p(1),
        end: p(2),
    }
}

fn range_str(r: AddrRange) -> String {
    format!("{:x}:{:x}:{:x}", r.space.0, r.start, r.end)
}

#[test]
fn addr_range_vectors() {
    let text = load("addr.tsv");
    for row in rows(&text) {
        let n = row.line;
        match row.tag() {
            "rr" => {
                let r = range(row.col(1));
                let o = range(row.col(2));
                assert_eq!(r.contains_range(o), row.bit(3), "line {n}: contains_range");
                assert_eq!(r.overlaps(o), row.bit(4), "line {n}: overlaps");
                let got = r.intersect(o).map_or_else(|| NONE.to_string(), range_str);
                assert_eq!(got, row.col(5), "line {n}: intersect");
                assert_eq!(r.is_empty(), row.bit(6), "line {n}: is_empty");
                assert_eq!(r.len(), row.h64(7), "line {n}: len");
            }
            "ra" => {
                let r = range(row.col(1));
                let parts: Vec<&str> = row.col(2).split(':').collect();
                let space = u16::from_str_radix(parts[0], 16).expect("addr space");
                let off = u64::from_str_radix(parts[1], 16).expect("addr offset");
                let addr = Address::new(AddressSpaceId(space), off);
                assert_eq!(r.contains(addr), row.bit(3), "line {n}: contains");
            }
            other => panic!("line {n}: unknown tag `{other}`"),
        }
    }
}

fn type_entry(s: &str) -> TypeDef {
    let kind = s.get(..1).unwrap_or_default();
    let num: u32 = s
        .get(1..)
        .unwrap_or_default()
        .parse()
        .unwrap_or_else(|e| panic!("bad entry `{s}`: {e}"));
    match kind {
        "O" => TypeDef::Opaque {
            name: format!("lean_opaque_{num}"),
        },
        "D" => TypeDef::Int {
            bits: num + 1,
            signed: false,
        },
        other => panic!("bad entry kind `{other}`"),
    }
}

/// Observe the private `next_id` counter through the public `Serialize` impl.
fn next_id(store: &TypeStore) -> u64 {
    let json = serde_json::to_string(store).expect("serialize TypeStore");
    let start = json.find(NEXT_ID_KEY).expect("next_id key") + NEXT_ID_KEY.len();
    let digits: String = json[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().expect("next_id digits")
}

#[test]
fn typestore_vectors() {
    let text = load("typestore.tsv");
    let mut store = TypeStore::new();
    let mut cur_trace: Option<u64> = None;
    let mut traces = 0usize;
    for row in rows(&text) {
        let n = row.line;
        match row.tag() {
            "nn" => {
                let mut fresh = TypeStore::new();
                fresh
                    .put_with_id(TypeId(row.h64(1)), type_entry("O0"))
                    .expect("put");
                assert_eq!(next_id(&fresh), row.h64(2), "line {n}: next_nonzero_u64");
            }
            "ts" => {
                let tid = row.h64(1);
                if cur_trace != Some(tid) {
                    cur_trace = Some(tid);
                    store = TypeStore::new();
                    traces += 1;
                }
                let res = store.put_with_id(TypeId(row.h64(3)), type_entry(row.col(4)));
                assert_eq!(res.is_ok(), row.bit(5), "line {n}: put_with_id accept");
                assert_eq!(next_id(&store), row.h64(6), "line {n}: next_id");
                let mut probe = store.fork();
                let fresh_id = probe
                    .intern(TypeDef::Float {
                        bits: PROBE_FLOAT_BITS,
                    })
                    .expect("probe intern");
                assert!(
                    !store.contains(fresh_id),
                    "line {n}: alloc reused a live id"
                );
                assert_ne!(fresh_id.0, 0, "line {n}: alloc returned id 0");
            }
            other => panic!("line {n}: unknown tag `{other}`"),
        }
    }
    assert!(traces > 0, "no put_with_id traces");
}
