-- SPDX-License-Identifier: MIT OR Apache-2.0
/-!
# Gondeli Memory Alignment, Address Range & KASAN Granule Proofs

Mechanizes invariants from:
- `crates/gndli-core/src/modes.rs` (`AlignedVpn`, `AlignLog2`)
- `crates/gndli-jit/src/abi.rs` (`TLB_INVALID_TAG`)
- `crates/gndli-core/src/types.rs` (`align_up`) and `bytes.rs` (`align_up_saturating`)
- `crates/gndli-core/src/id.rs` (`AddrRange`)
- `crates/gndli-system/src/sys_sanitizers.rs` (`KasanShadowCheck`)
-/

namespace Gondeli.Memory

/-! ### Part 1: Arbitrary power-of-two page alignment & `AlignedVpn` -/

/-- Round `va` down to a multiple of `2 ^ k`. -/
def alignDownPow2 (va k : Nat) : Nat :=
  (va / 2 ^ k) * 2 ^ k

/-- Bitmask form of rounding a 64-bit address down to a multiple of `2 ^ k`. -/
def alignDownBv64 (va : _root_.BitVec 64) (k : Nat) : _root_.BitVec 64 :=
  va &&& ~~~((1#64 <<< k) - 1#64)

/-- 4 KiB-aligned VPN helpers matching `modes::AlignedVpn`. -/
def pageShift : Nat := 12
def pageSize : Nat := 2 ^ pageShift
def pageMask : _root_.BitVec 64 := ~~~((1#64 <<< pageShift) - 1#64)
def tlbInvalidTag : _root_.BitVec 64 := _root_.BitVec.allOnes 64

def alignedVpnFromVa (va : _root_.BitVec 64) : _root_.BitVec 64 :=
  va &&& pageMask

def alignedVpnIsAligned (va : _root_.BitVec 64) : Bool :=
  (va &&& pageMask) == va

def alignedVpnPfn (va : _root_.BitVec 64) : _root_.BitVec 64 :=
  va >>> pageShift

def alignedVpnCheckedFromPfn (pfn : _root_.BitVec 64) : Option (_root_.BitVec 64) :=
  if pfn.toNat > (_root_.BitVec.allOnes 64 >>> pageShift).toNat then
    none
  else
    some (pfn <<< pageShift)

theorem alignDownPow2_dvd (va k : Nat) : 2 ^ k ∣ alignDownPow2 va k :=
  ⟨va / 2 ^ k, Nat.mul_comm _ _⟩

theorem alignDownPow2_le (va k : Nat) : alignDownPow2 va k ≤ va :=
  Nat.div_mul_le_self va (2 ^ k)

theorem alignDownPow2_lt_add (va k : Nat) : va < alignDownPow2 va k + 2 ^ k := by
  unfold alignDownPow2
  have h1 := Nat.div_add_mod va (2 ^ k)
  rw [Nat.mul_comm] at h1
  have h2 := Nat.mod_lt va (Nat.two_pow_pos (w := k))
  omega

theorem alignDownPow2_idemp (va k : Nat) :
    alignDownPow2 (alignDownPow2 va k) k = alignDownPow2 va k := by
  unfold alignDownPow2
  rw [Nat.mul_div_cancel _ (Nat.two_pow_pos k)]

theorem alignDownPow2_eq_self_iff (va k : Nat) :
    alignDownPow2 va k = va ↔ 2 ^ k ∣ va := by
  constructor
  · intro h; rw [← h]; exact alignDownPow2_dvd va k
  · rintro ⟨q, rfl⟩
    unfold alignDownPow2
    rw [Nat.mul_div_cancel_left _ (Nat.two_pow_pos k), Nat.mul_comm]

theorem alignDownBv64_toNat (va : _root_.BitVec 64) {k : Nat} (hk : k < 64) :
    (alignDownBv64 va k).toNat = alignDownPow2 va.toNat k := by
  have hpow_lt : 2 ^ k < 2 ^ 64 := Nat.pow_lt_pow_right (by omega) hk
  have hmask : ((1#64 <<< k) - 1#64).toNat = 2 ^ k - 1 := by
    have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
    simp [_root_.BitVec.toNat_sub, _root_.BitVec.toNat_shiftLeft,
      Nat.shiftLeft_eq, Nat.mod_eq_of_lt hpow_lt]
    omega
  apply Nat.eq_of_testBit_eq
  intro i
  unfold alignDownBv64 alignDownPow2
  by_cases hi : i < 64
  · have hlhs : (va &&& ~~~((1#64 <<< k) - 1#64)).toNat.testBit i =
        (va.toNat.testBit i && !decide (i < k)) := by
      have hlsb : ∀ (x : _root_.BitVec 64), x.toNat.testBit i = x.getLsbD i := fun _ => rfl
      rw [hlsb, _root_.BitVec.getLsbD_and, _root_.BitVec.getLsbD_not, ← hlsb, ← hlsb,
        hmask, Nat.testBit_two_pow_sub_one]
      simp [hi]
    rw [hlhs]
    by_cases hik : i < k
    · simp only [hik, decide_true, Bool.not_true, Bool.and_false]
      symm
      rw [← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
      simp [show ¬ k ≤ i by omega]
    · simp only [hik, decide_false, Bool.not_false, Bool.and_true]
      symm
      rw [← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
      simp only [show k ≤ i by omega, decide_true, Bool.true_and, Nat.testBit_div_two_pow]
      rw [show i - k + k = i by omega]
  · have hlt_lhs : (va &&& ~~~((1#64 <<< k) - 1#64)).toNat < 2 ^ i :=
      Nat.lt_of_lt_of_le (BitVec.isLt _) (Nat.pow_le_pow_right (by omega) (by omega))
    have hlt_rhs : (va.toNat / 2 ^ k) * 2 ^ k < 2 ^ i :=
      Nat.lt_of_le_of_lt (Nat.div_mul_le_self _ _)
        (Nat.lt_of_lt_of_le va.isLt (Nat.pow_le_pow_right (by omega) (by omega)))
    rw [Nat.testBit_lt_two_pow hlt_lhs, Nat.testBit_lt_two_pow hlt_rhs]

theorem alignedVpn_fromVa_aligned (va : _root_.BitVec 64) :
    alignedVpnIsAligned (alignedVpnFromVa va) = true := by
  simp only [alignedVpnIsAligned, alignedVpnFromVa, beq_iff_eq]
  rw [_root_.BitVec.and_assoc, _root_.BitVec.and_self]

theorem alignedVpn_fromVa_idemp (va : _root_.BitVec 64) :
    alignedVpnFromVa (alignedVpnFromVa va) = alignedVpnFromVa va := by
  simp only [alignedVpnFromVa, _root_.BitVec.and_assoc, _root_.BitVec.and_self]

theorem alignedVpn_pfn_roundtrip (va : _root_.BitVec 64)
    (h : alignedVpnIsAligned va = true) :
    alignedVpnCheckedFromPfn (alignedVpnPfn va) = some va := by
  unfold alignedVpnIsAligned at h
  simp only [beq_iff_eq] at h
  have hdvd : 2 ^ 12 ∣ va.toNat := by
    have hdown := alignDownBv64_toNat va (k := 12) (by omega)
    have heq : (alignDownBv64 va 12).toNat = va.toNat := by
      simpa [alignDownBv64, pageMask, pageShift] using congrArg _root_.BitVec.toNat h
    rw [heq] at hdown
    exact (alignDownPow2_eq_self_iff va.toNat 12).mp hdown.symm
  unfold alignedVpnCheckedFromPfn alignedVpnPfn pageShift
  have hv := va.isLt
  have hle : ¬ (va >>> 12).toNat > (_root_.BitVec.allOnes 64 >>> 12).toNat := by
    simp [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    omega
  simp only [hle, ↓reduceIte, Option.some.injEq]
  apply _root_.BitVec.eq_of_toNat_eq
  rcases hdvd with ⟨q, hq⟩
  simp only [_root_.BitVec.toNat_shiftLeft, _root_.BitVec.toNat_ushiftRight,
    Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, hq]
  rw [Nat.mul_div_cancel_left q (by decide : 0 < 2 ^ 12), Nat.mul_comm]
  exact Nat.mod_eq_of_lt (by omega)

theorem alignedVpn_checkedFromPfn_roundtrip (pfn va : _root_.BitVec 64)
    (h : alignedVpnCheckedFromPfn pfn = some va) :
    alignedVpnPfn va = pfn ∧ alignedVpnIsAligned va = true := by
  unfold alignedVpnCheckedFromPfn pageShift at h
  by_cases hgt : pfn.toNat > (_root_.BitVec.allOnes 64 >>> 12).toNat
  · simp only [hgt, ↓reduceIte, reduceCtorEq] at h
  · simp only [hgt, ↓reduceIte, Option.some.injEq] at h
    subst h
    have hbound : pfn.toNat * 2 ^ 12 < 2 ^ 64 := by
      simp at hgt
      omega
    have hsh : (pfn <<< 12).toNat = pfn.toNat * 2 ^ 12 := by
      simp [_root_.BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hbound]
    constructor
    · apply _root_.BitVec.eq_of_toNat_eq
      simp only [alignedVpnPfn, pageShift, _root_.BitVec.toNat_ushiftRight,
        Nat.shiftRight_eq_div_pow, hsh]
      exact Nat.mul_div_cancel _ (by decide : 0 < 2 ^ 12)
    · simp only [alignedVpnIsAligned, beq_iff_eq]
      apply _root_.BitVec.eq_of_toNat_eq
      have hdown := alignDownBv64_toNat (pfn <<< 12) (k := 12) (by omega)
      have hfix := (alignDownPow2_eq_self_iff (pfn <<< 12).toNat 12).mpr
        ⟨pfn.toNat, by rw [hsh, Nat.mul_comm]⟩
      simpa [alignDownBv64, pageMask, pageShift] using hdown.trans hfix

theorem alignedVpn_checkedFromPfn_none_iff (pfn : _root_.BitVec 64) :
    alignedVpnCheckedFromPfn pfn = none ↔ 2 ^ 64 ≤ pfn.toNat * pageSize := by
  unfold alignedVpnCheckedFromPfn pageSize pageShift
  have hps : 2 ^ 12 = 4096 := rfl
  simp only [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, _root_.BitVec.toNat_allOnes,
    hps]
  by_cases h : pfn.toNat > (2 ^ 64 - 1) / 4096
  · simp only [h, ↓reduceIte, true_iff]; omega
  · simp only [h, ↓reduceIte, reduceCtorEq, false_iff]; omega

theorem tlbInvalidTag_not_aligned : alignedVpnIsAligned tlbInvalidTag = false := by
  decide

/-! ### Part 2: `align_up` soundness (general `Nat`, checked `u64`, saturating `u64`) -/

/-- Mathematical round-up of `val` to a multiple of `a` (unchanged when `a = 0`). -/
def alignUpNat (val a : Nat) : Nat :=
  if a = 0 then val else ((val + a - 1) / a) * a

/-- Checked power-of-two `u64` alignment matching `types::align_up` for `a = 2^k`. -/
def alignUpCheckedPow2 (val : _root_.BitVec 64) (k : Nat) : Option (_root_.BitVec 64) :=
  let mask := (1#64 <<< k) - 1#64
  if val.toNat + mask.toNat ≥ 2 ^ 64 then
    none
  else
    some ((val + mask) &&& ~~~mask)

/-- Saturating `u64` alignment matching `bytes::align_up_saturating`. -/
def alignUpSat64 (val align : Nat) : Nat :=
  if align ≤ 1 then
    val
  else
    let rem := val % align
    if rem = 0 then val else min (val + (align - rem)) (2 ^ 64 - 1)

theorem alignUpNat_ge (val a : Nat) (ha : 0 < a) : val ≤ alignUpNat val a := by
  unfold alignUpNat
  simp only [show a ≠ 0 by omega, ↓reduceIte]
  have h1 := Nat.div_add_mod (val + a - 1) a
  rw [Nat.mul_comm] at h1
  have h2 := Nat.mod_lt (val + a - 1) ha
  omega

theorem alignUpNat_lt_add (val a : Nat) (ha : 0 < a) : alignUpNat val a < val + a := by
  unfold alignUpNat
  simp only [show a ≠ 0 by omega, ↓reduceIte]
  have h1 := Nat.div_mul_le_self (val + a - 1) a
  omega

theorem alignUpNat_dvd (val a : Nat) (ha : 0 < a) : a ∣ alignUpNat val a := by
  unfold alignUpNat
  simp only [show a ≠ 0 by omega, ↓reduceIte]
  exact ⟨(val + a - 1) / a, Nat.mul_comm _ _⟩

theorem alignUpNat_eq_self_iff (val a : Nat) (ha : 0 < a) :
    alignUpNat val a = val ↔ a ∣ val := by
  constructor
  · intro h; rw [← h]; exact alignUpNat_dvd val a ha
  · rintro ⟨q, rfl⟩
    unfold alignUpNat
    simp only [show a ≠ 0 by omega, ↓reduceIte]
    have hq : a * q + a - 1 = a - 1 + q * a := by rw [Nat.mul_comm a q]; omega
    rw [hq, Nat.add_mul_div_right _ _ ha, Nat.div_eq_of_lt (by omega), Nat.zero_add,
      Nat.mul_comm]

theorem alignUpNat_idemp (val a : Nat) : alignUpNat (alignUpNat val a) a = alignUpNat val a := by
  by_cases ha : a = 0
  · subst ha; simp [alignUpNat]
  · have hpos : 0 < a := by omega
    exact (alignUpNat_eq_self_iff _ _ hpos).mpr (alignUpNat_dvd val a hpos)

theorem alignUpNat_mono {x y : Nat} (hxy : x ≤ y) (a : Nat) :
    alignUpNat x a ≤ alignUpNat y a := by
  unfold alignUpNat
  by_cases ha : a = 0
  · simp [ha, hxy]
  · simp only [ha, ↓reduceIte]
    exact Nat.mul_le_mul_right a (Nat.div_le_div_right (by omega))

theorem alignUpNat_min_multiple {val a m : Nat} (ha : 0 < a) (hvm : val ≤ m) (hdvd : a ∣ m) :
    alignUpNat val a ≤ m := by
  have hmono := alignUpNat_mono hvm a
  rwa [(alignUpNat_eq_self_iff m a ha).mpr hdvd] at hmono

theorem alignUpCheckedPow2_none_iff (val : _root_.BitVec 64) {k : Nat} (hk : k < 64) :
    alignUpCheckedPow2 val k = none ↔ 2 ^ 64 ≤ val.toNat + (2 ^ k - 1) := by
  unfold alignUpCheckedPow2
  have hpow_lt : 2 ^ k < 2 ^ 64 := Nat.pow_lt_pow_right (by omega) hk
  have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  have hmask : ((1#64 <<< k) - 1#64).toNat = 2 ^ k - 1 := by
    simp [_root_.BitVec.toNat_sub, _root_.BitVec.toNat_shiftLeft,
      Nat.shiftLeft_eq, Nat.mod_eq_of_lt hpow_lt]
    omega
  dsimp only
  rw [hmask]
  by_cases h : val.toNat + (2 ^ k - 1) ≥ 2 ^ 64
  · simp only [h, ↓reduceIte]
  · simp only [h, ↓reduceIte, reduceCtorEq]

theorem alignUpCheckedPow2_some_sound (val res : _root_.BitVec 64) {k : Nat} (hk : k < 64)
    (hsome : alignUpCheckedPow2 val k = some res) :
    res.toNat = alignUpNat val.toNat (2 ^ k) ∧
    val.toNat ≤ res.toNat ∧
    res.toNat < val.toNat + 2 ^ k ∧
    2 ^ k ∣ res.toNat := by
  unfold alignUpCheckedPow2 at hsome
  have hpow_lt : 2 ^ k < 2 ^ 64 := Nat.pow_lt_pow_right (by omega) hk
  have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  have hmask : ((1#64 <<< k) - 1#64).toNat = 2 ^ k - 1 := by
    simp [_root_.BitVec.toNat_sub, _root_.BitVec.toNat_shiftLeft,
      Nat.shiftLeft_eq, Nat.mod_eq_of_lt hpow_lt]
    omega
  dsimp only at hsome
  rw [hmask] at hsome
  by_cases hov : val.toNat + (2 ^ k - 1) ≥ 2 ^ 64
  · simp [hov] at hsome
  · simp only [hov, ↓reduceIte, Option.some.injEq] at hsome
    subst hsome
    have hbv : ((val + ((1#64 <<< k) - 1#64)) &&& ~~~((1#64 <<< k) - 1#64)).toNat =
        alignDownPow2 (val + ((1#64 <<< k) - 1#64)).toNat k :=
      alignDownBv64_toNat _ hk
    have hadd : (val + ((1#64 <<< k) - 1#64)).toNat = val.toNat + (2 ^ k - 1) := by
      rw [_root_.BitVec.toNat_add, hmask, Nat.mod_eq_of_lt (by omega)]
    rw [hbv, hadd]
    have heq : alignDownPow2 (val.toNat + (2 ^ k - 1)) k = alignUpNat val.toNat (2 ^ k) := by
      unfold alignDownPow2 alignUpNat
      simp only [show 2 ^ k ≠ 0 by omega, ↓reduceIte]
      congr 2; omega
    rw [heq]
    exact ⟨rfl, alignUpNat_ge _ _ (Nat.two_pow_pos k), alignUpNat_lt_add _ _ (Nat.two_pow_pos k),
      alignUpNat_dvd _ _ (Nat.two_pow_pos k)⟩

theorem alignUpSat64_eq_min (val align : Nat) (hval : val < 2 ^ 64) :
    alignUpSat64 val align = min (alignUpNat val align) (2 ^ 64 - 1) := by
  unfold alignUpSat64 alignUpNat
  by_cases ha0 : align = 0
  · subst ha0; simp; omega
  · by_cases ha1 : align = 1
    · subst ha1; simp; omega
    · have hgt : ¬ align ≤ 1 := by omega
      have hpos : 0 < align := by omega
      simp only [hgt, ha0, ↓reduceIte]
      have hdiv := Nat.div_add_mod val align
      rw [Nat.mul_comm] at hdiv
      have hmod := Nat.mod_lt val hpos
      by_cases hrem : val % align = 0
      · simp only [hrem, ↓reduceIte]
        have heq : ((val + align - 1) / align) * align = val := by
          have := (alignUpNat_eq_self_iff val align hpos).mpr (Nat.dvd_of_mod_eq_zero hrem)
          simpa [alignUpNat, ha0] using this
        rw [heq]; omega
      · simp only [hrem, ↓reduceIte]
        have heq : val + (align - val % align) = ((val + align - 1) / align) * align := by
          have h1 : val + align - 1 = (val % align - 1) + (val / align + 1) * align := by
            rw [Nat.add_mul, Nat.one_mul]; omega
          rw [h1, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt (by omega),
            Nat.zero_add, Nat.add_mul, Nat.one_mul]
          omega
        rw [heq]

/-! ### Part 3: `AddrRange` (`crates/gndli-core/src/id.rs`) -/

/-- Half-open address range `[start, stop)` within a single address space. -/
structure AddrRange where
  space : Nat
  start : Nat
  stop : Nat
  deriving DecidableEq, Repr

/-- Qualified address `(space, offset)`. -/
structure Address where
  space : Nat
  offset : Nat
  deriving DecidableEq, Repr

namespace AddrRange

def valid (r : AddrRange) : Prop := r.start ≤ r.stop
def len (r : AddrRange) : Nat := r.stop - r.start
def isEmpty (r : AddrRange) : Bool := r.start ≥ r.stop
def contains (r : AddrRange) (a : Address) : Prop :=
  a.space = r.space ∧ r.start ≤ a.offset ∧ a.offset < r.stop
def containsRange (r o : AddrRange) : Prop :=
  r.space = o.space ∧ o.start ≤ o.stop ∧ r.start ≤ o.start ∧ o.stop ≤ r.stop
def overlaps (r o : AddrRange) : Prop :=
  r.space = o.space ∧ r.start < r.stop ∧ o.start < o.stop ∧ r.start < o.stop ∧ o.start < r.stop
def disjoint (r o : AddrRange) : Prop := ¬ r.overlaps o

def intersect (r o : AddrRange) : Option AddrRange :=
  if r.space = o.space ∧ r.start < r.stop ∧ o.start < o.stop ∧
      r.start < o.stop ∧ o.start < r.stop then
    some { space := r.space, start := max r.start o.start, stop := min r.stop o.stop }
  else
    none

theorem nonempty_iff_len_pos (r : AddrRange) : r.isEmpty = false ↔ 0 < r.len := by
  unfold isEmpty len; simp; omega

theorem nonempty_iff_exists (r : AddrRange) :
    r.isEmpty = false ↔ ∃ a : Address, r.contains a := by
  unfold isEmpty contains
  constructor
  · intro h
    refine ⟨⟨r.space, r.start⟩, rfl, Nat.le_refl _, ?_⟩
    simp at h; omega
  · rintro ⟨a, _, h1, h2⟩
    simp; omega

theorem containsRange_refl {r : AddrRange} (hv : r.valid) : r.containsRange r :=
  ⟨rfl, hv, Nat.le_refl _, Nat.le_refl _⟩

theorem containsRange_trans {a b c : AddrRange}
    (hab : a.containsRange b) (hbc : b.containsRange c) : a.containsRange c :=
  ⟨hab.1.trans hbc.1, hbc.2.1, Nat.le_trans hab.2.2.1 hbc.2.2.1, Nat.le_trans hbc.2.2.2 hab.2.2.2⟩

theorem containsRange_antisymm {a b : AddrRange}
    (hab : a.containsRange b) (hba : b.containsRange a) : a = b := by
  rcases a with ⟨sa, xa, ya⟩
  rcases b with ⟨sb, xb, yb⟩
  unfold containsRange at hab hba
  simp only at hab hba
  have : sa = sb := hab.1
  have : xa = xb := by omega
  have : ya = yb := by omega
  subst_vars; rfl

theorem containsRange_iff_forall_contains {r o : AddrRange} (hne : o.start < o.stop) :
    r.containsRange o ↔ ∀ a, o.contains a → r.contains a := by
  unfold containsRange contains
  constructor
  · rintro ⟨hs, _, h1, h2⟩ a ⟨has, ha1, ha2⟩
    exact ⟨has.trans hs.symm, by omega, by omega⟩
  · intro hall
    have hlo : o.space = r.space ∧ r.start ≤ o.start ∧ o.start < r.stop :=
      hall ⟨o.space, o.start⟩ ⟨rfl, Nat.le_refl _, hne⟩
    have hhi_raw := hall ⟨o.space, o.stop - 1⟩ ⟨rfl, by dsimp; omega, by dsimp; omega⟩
    have hhi : o.space = r.space ∧ r.start ≤ o.stop - 1 ∧ o.stop - 1 < r.stop := hhi_raw
    exact ⟨hlo.1.symm, by omega, hlo.2.1, by omega⟩

theorem overlaps_symm {a b : AddrRange} (h : a.overlaps b) : b.overlaps a :=
  ⟨h.1.symm, h.2.2.1, h.2.1, h.2.2.2.2, h.2.2.2.1⟩

theorem disjoint_symm {a b : AddrRange} (h : a.disjoint b) : b.disjoint a :=
  fun hba => h (overlaps_symm hba)

theorem disjoint_iff_no_common_addr (a b : AddrRange) :
    a.disjoint b ↔ ∀ x : Address, ¬ (a.contains x ∧ b.contains x) := by
  unfold disjoint overlaps contains
  constructor
  · rintro h x ⟨⟨ha0, ha1, ha2⟩, ⟨hb0, hb1, hb2⟩⟩
    exact h ⟨ha0.symm.trans hb0, by omega, by omega, by omega, by omega⟩
  · rintro hall ⟨hs, h1, h2, h3, h4⟩
    exact hall ⟨a.space, max a.start b.start⟩
      ⟨⟨rfl, Nat.le_max_left _ _, Nat.max_lt.mpr ⟨h1, h4⟩⟩,
       ⟨hs, Nat.le_max_right _ _, Nat.max_lt.mpr ⟨h3, h2⟩⟩⟩

theorem disjoint_of_diff_space {a b : AddrRange} (h : a.space ≠ b.space) : a.disjoint b :=
  fun hov => h hov.1

theorem intersect_contains_iff {a b c : AddrRange} (h : a.intersect b = some c) (x : Address) :
    c.contains x ↔ a.contains x ∧ b.contains x := by
  unfold intersect at h
  split at h
  · rename_i hov
    cases h
    unfold contains
    simp only
    constructor
    · rintro ⟨hs, h1, h2⟩
      exact ⟨⟨hs, by omega, by omega⟩, ⟨hs.trans hov.1, by omega, by omega⟩⟩
    · rintro ⟨⟨ha0, ha1, ha2⟩, ⟨_, hb1, hb2⟩⟩
      exact ⟨ha0, by omega, by omega⟩
  · cases h

theorem intersect_sub_and_nonempty {a b c : AddrRange} (h : a.intersect b = some c) :
    a.containsRange c ∧ b.containsRange c ∧ c.isEmpty = false := by
  unfold intersect at h
  split at h
  · rename_i hov
    cases h
    refine ⟨⟨rfl, by dsimp; omega, by dsimp; omega, by dsimp; omega⟩,
      ⟨hov.1.symm, by dsimp; omega, by dsimp; omega, by dsimp; omega⟩, ?_⟩
    unfold isEmpty; simp; omega
  · cases h

theorem intersect_none_iff_disjoint (a b : AddrRange) :
    a.intersect b = none ↔ a.disjoint b := by
  unfold intersect disjoint overlaps
  by_cases h : a.space = b.space ∧ a.start < a.stop ∧ b.start < b.stop ∧
      a.start < b.stop ∧ b.start < a.stop
  · simp [h]
  · simp [h]

end AddrRange

/-! ### Part 4: `KasanShadowCheck` granule mapping (`sys_sanitizers.rs`) -/

/-- KASAN shadow byte address `(addr >> scale).wrapping_add(offset)`. -/
def kasanShadowAddr (addr offset : _root_.BitVec 64) (scale : Nat) : _root_.BitVec 64 :=
  (addr >>> scale) + offset

/-- KASAN single-byte permission predicate matching `check_kasan_span`. -/
def kasanByteAllowed (off : Nat) (sval : _root_.BitVec 8) : Prop :=
  sval = 0#8 ∨ (sval.toNat < 128 ∧ off < sval.toNat)

/-- Clamped shadow scale in `KasanShadowCheck::new` (`clamp(1, 6)`). -/
def kasanClampScale (scale : Nat) : Nat :=
  min (max scale 1) 6

theorem kasan_granule_decomp (addr scale : Nat) :
    alignDownPow2 addr scale + addr % 2 ^ scale = addr := by
  unfold alignDownPow2
  have := Nat.div_add_mod addr (2 ^ scale)
  rw [Nat.mul_comm] at this
  exact this

theorem kasan_same_granule_same_shadow (a b off : _root_.BitVec 64) (scale : Nat)
    (h : a.toNat / 2 ^ scale = b.toNat / 2 ^ scale) :
    kasanShadowAddr a off scale = kasanShadowAddr b off scale := by
  unfold kasanShadowAddr
  have hsh : a >>> scale = b >>> scale := by
    apply _root_.BitVec.eq_of_toNat_eq
    simpa [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow] using h
  rw [hsh]

theorem kasan_shadow_injective_on_granules (a b off : _root_.BitVec 64) (scale : Nat)
    (h : kasanShadowAddr a off scale = kasanShadowAddr b off scale) :
    a.toNat / 2 ^ scale = b.toNat / 2 ^ scale := by
  unfold kasanShadowAddr at h
  have hsh : a >>> scale = b >>> scale := by
    have := congrArg (fun v => v - off) h
    simpa using this
  have ht := congrArg _root_.BitVec.toNat hsh
  simpa [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow] using ht

theorem kasan_clampScale_granule_lt_128 (scale : Nat) :
    2 ≤ 2 ^ kasanClampScale scale ∧ 2 ^ kasanClampScale scale ≤ 64 := by
  unfold kasanClampScale
  have hlo : 1 ≤ min (max scale 1) 6 := by omega
  have hhi : min (max scale 1) 6 ≤ 6 := by omega
  exact ⟨Nat.pow_le_pow_right (n := 2) (by decide) hlo,
    Nat.le_trans (Nat.pow_le_pow_right (n := 2) (by decide) hhi) (by decide)⟩

theorem kasan_negative_poison_rejects_all (off : Nat) (sval : _root_.BitVec 8)
    (hneg : 128 ≤ sval.toNat) : ¬ kasanByteAllowed off sval := by
  rintro (rfl | ⟨hlt, _⟩)
  · simp at hneg
  · omega

theorem kasan_partial_tail_exact {k off scale : Nat}
    (hk_pos : 1 ≤ k) (hk_lt : k < 2 ^ kasanClampScale scale) :
    kasanByteAllowed off (_root_.BitVec.ofNat 8 k) ↔ off < k := by
  have h64 := (kasan_clampScale_granule_lt_128 scale).2
  have hk_val : (_root_.BitVec.ofNat 8 k).toNat = k := by
    simp [_root_.BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show k < 256 by omega)]
  unfold kasanByteAllowed
  rw [hk_val]
  constructor
  · rintro (h0 | ⟨_, hlt⟩)
    · have := congrArg _root_.BitVec.toNat h0
      rw [hk_val] at this
      simp at this; omega
    · exact hlt
  · intro hlt
    exact Or.inr ⟨by omega, hlt⟩

/-- Per-iteration chunk calculation in `check_kasan_span` stays strictly inside a
    single `2 ^ scale` granule and makes strictly positive progress. -/
theorem kasan_span_chunk_bounds {cur remaining scale : Nat} :
    let step := 2 ^ scale
    let off := cur % step
    let maxInGranule := step - off
    let chunk := if remaining ≥ maxInGranule - 1 then maxInGranule else remaining + 1
    1 ≤ chunk ∧ off + chunk ≤ step ∧ (cur + (chunk - 1)) / step = cur / step := by
  intro step off maxInGranule chunk
  have hstep : 0 < step := Nat.two_pow_pos scale
  have hoff : off < step := Nat.mod_lt cur hstep
  have hdiv := Nat.div_add_mod cur step
  rw [Nat.mul_comm] at hdiv
  have hc_pos : 1 ≤ chunk := by
    dsimp [chunk, maxInGranule]
    by_cases h : remaining ≥ step - off - 1 <;> simp [h] <;> omega
  have hc_end : off + chunk ≤ step := by
    dsimp [chunk, maxInGranule]
    by_cases h : remaining ≥ step - off - 1 <;> simp [h] <;> omega
  refine ⟨hc_pos, hc_end, ?_⟩
  have hsame : cur + (chunk - 1) = (off + (chunk - 1)) + (cur / step) * step := by omega
  rw [hsame, Nat.add_mul_div_right _ _ hstep, Nat.div_eq_of_lt (by omega), Nat.zero_add]

end Gondeli.Memory
