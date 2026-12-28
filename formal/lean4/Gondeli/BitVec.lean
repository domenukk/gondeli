-- SPDX-License-Identifier: MIT OR Apache-2.0
/-!
# Gondeli Bit-Vector & Magic-Multiplier Division Proofs

Mechanizes the exact bit-width helpers, algebraic rewrite laws, and unsigned
magic-multiplier division soundness from:
- `crates/gndli-ir/src/ir_ops.rs` (`bit_mask`, `mask_u128`, `sext_u128`)
- `crates/gndli-ir/src/opt_rules.rs` (`eval_binary_const`, `simplify_binary`)
- `crates/gndli-ir/src/opt_idioms.rs` (`verify_unsigned_magic`)
-/

namespace Gondeli.BitVec

/-- 128-bit mask matching `ir_ops::bit_mask`: returns `0` for `0`, `allOnes`
    for `bits ≥ 128`, and `(1 <<< bits) - 1` otherwise. -/
def bitMask (bits : Nat) : _root_.BitVec 128 :=
  if bits = 0 then
    0#128
  else if bits ≥ 128 then
    _root_.BitVec.allOnes 128
  else
    (1#128 <<< bits) - 1#128

/-- Mask `value` to its lowest `bits` bits, matching `ir_ops::mask_u128`. -/
def maskU128 (value : _root_.BitVec 128) (bits : Nat) : _root_.BitVec 128 :=
  value &&& bitMask bits

/-- Sign-extend the lowest `bits` bits of `value` into 128 bits, matching
    `ir_ops::sext_u128` (`((value << shift) as i128) >> shift`). -/
def sextU128 (value : _root_.BitVec 128) (bits : Nat) : _root_.BitVec 128 :=
  if bits = 0 then
    0#128
  else if bits ≥ 128 then
    value
  else
    _root_.BitVec.sshiftRight (value <<< (128 - bits)) (128 - bits)

theorem bitMask_toNat (bits : Nat) :
    (bitMask bits).toNat = 2 ^ min bits 128 - 1 := by
  unfold bitMask
  by_cases h0 : bits = 0
  · subst h0; simp
  · simp only [h0, ↓reduceIte]
    by_cases h128 : bits ≥ 128
    · simp only [h128, ↓reduceIte]
      have hm : min bits 128 = 128 := Nat.min_eq_right h128
      simp [hm]
    · simp only [h128, ↓reduceIte]
      have hlt : bits < 128 := by omega
      have hm : min bits 128 = bits := Nat.min_eq_left (Nat.le_of_lt hlt)
      rw [hm]
      have hpow_lt : 2 ^ bits < 2 ^ 128 := Nat.pow_lt_pow_right (by omega) hlt
      have hpow_pos : 1 ≤ 2 ^ bits := Nat.one_le_two_pow
      simp [_root_.BitVec.toNat_sub, _root_.BitVec.toNat_shiftLeft,
        Nat.shiftLeft_eq, Nat.mod_eq_of_lt hpow_lt]
      omega

theorem bitMask_getLsbD (bits i : Nat) (hi : i < 128) :
    (bitMask bits).getLsbD i = decide (i < bits) := by
  rw [_root_.BitVec.getLsbD_eq_getElem?_getD]
  have : (bitMask bits)[i]?.getD false = (bitMask bits).toNat.testBit i := by
    rw [← _root_.BitVec.getLsbD_eq_getElem?_getD, _root_.BitVec.getLsbD]
  rw [this, bitMask_toNat, Nat.testBit_two_pow_sub_one]
  by_cases h : i < bits <;> simp [h] <;> omega

theorem maskU128_zero (v : _root_.BitVec 128) : maskU128 v 0 = 0#128 := by
  simp [maskU128, bitMask]

theorem maskU128_ge_128 (v : _root_.BitVec 128) {bits : Nat} (h : 128 ≤ bits) :
    maskU128 v bits = v := by
  have hne : bits ≠ 0 := by omega
  have hge : bits ≥ 128 := h
  unfold maskU128 bitMask
  simp only [hne, hge, ↓reduceIte]
  exact _root_.BitVec.and_allOnes

theorem maskU128_getLsbD (v : _root_.BitVec 128) (bits i : Nat) (hi : i < 128) :
    (maskU128 v bits).getLsbD i = (v.getLsbD i && decide (i < bits)) := by
  simp [maskU128, bitMask_getLsbD bits i hi]

theorem maskU128_toNat (v : _root_.BitVec 128) (bits : Nat) :
    (maskU128 v bits).toNat = v.toNat % 2 ^ min bits 128 := by
  simp [maskU128, _root_.BitVec.toNat_and, bitMask_toNat, Nat.and_two_pow_sub_one_eq_mod]

theorem maskU128_min (v : _root_.BitVec 128) (a b : Nat) :
    maskU128 (maskU128 v a) b = maskU128 v (min a b) := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [maskU128_getLsbD _ _ i hi]
  by_cases ha : i < a <;> by_cases hb : i < b <;> simp [ha, hb] <;> omega

theorem maskU128_idemp (v : _root_.BitVec 128) (bits : Nat) :
    maskU128 (maskU128 v bits) bits = maskU128 v bits := by
  rw [maskU128_min, Nat.min_self]

theorem maskU128_mono (v : _root_.BitVec 128) {a b : Nat} (hab : a ≤ b) :
    (maskU128 v a).toNat ≤ (maskU128 v b).toNat := by
  rw [maskU128_toNat, maskU128_toNat]
  have hle : min a 128 ≤ min b 128 := by omega
  have hdiv : 2 ^ min a 128 ∣ 2 ^ min b 128 := Nat.pow_dvd_pow 2 hle
  rw [← Nat.mod_mod_of_dvd v.toNat hdiv]
  exact Nat.mod_le _ _

theorem maskU128_lt_pow (v : _root_.BitVec 128) (bits : Nat) :
    (maskU128 v bits).toNat < 2 ^ bits := by
  rw [maskU128_toNat]
  exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _))
    (Nat.pow_le_pow_right (by omega) (Nat.min_le_left bits 128))

theorem maskU128_le_mask (v : _root_.BitVec 128) (bits : Nat) :
    (maskU128 v bits).toNat ≤ (bitMask bits).toNat := by
  rw [maskU128_toNat, bitMask_toNat]
  have hlt := Nat.mod_lt v.toNat (Nat.two_pow_pos (w := min bits 128))
  omega

theorem maskU128_stable_of_lt (v : _root_.BitVec 128) {bits : Nat}
    (hlt : v.toNat < 2 ^ bits) : maskU128 v bits = v := by
  apply _root_.BitVec.eq_of_toNat_eq
  rw [maskU128_toNat]
  have h128 : v.toNat < 2 ^ 128 := v.isLt
  have hm : v.toNat < 2 ^ min bits 128 := by
    by_cases h : bits ≤ 128
    · rwa [Nat.min_eq_left h]
    · rw [Nat.min_eq_right (by omega)]; exact h128
  exact Nat.mod_eq_of_lt hm

theorem maskU128_le_self (v : _root_.BitVec 128) (bits : Nat) :
    (maskU128 v bits).toNat ≤ v.toNat := by
  rw [maskU128_toNat]
  exact Nat.mod_le _ _

theorem sextU128_zero (v : _root_.BitVec 128) : sextU128 v 0 = 0#128 := by
  simp [sextU128]

theorem sextU128_ge_128 (v : _root_.BitVec 128) {bits : Nat} (h : 128 ≤ bits) :
    sextU128 v bits = v := by
  have hne : bits ≠ 0 := by omega
  have hge : bits ≥ 128 := h
  simp [sextU128, hne, hge]

theorem sextU128_getLsbD_low (v : _root_.BitVec 128) {bits i : Nat}
    (hib : i < bits) (hi : i < 128) :
    (sextU128 v bits).getLsbD i = v.getLsbD i := by
  unfold sextU128
  have hne : bits ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  by_cases h128 : bits ≥ 128
  · simp [h128]
  · simp only [h128, ↓reduceIte]
    rw [_root_.BitVec.getLsbD_sshiftRight]
    have hlt1 : 128 - bits + i < 128 := by omega
    simp only [decide_true, Bool.true_and, hlt1, ↓reduceIte,
      _root_.BitVec.getLsbD_shiftLeft]
    have h1 : ¬ 128 - bits + i < 128 - bits := by omega
    have h3 : 128 - bits + i - (128 - bits) = i := by omega
    simp [h1, h3, hi]

theorem sextU128_getLsbD_high (v : _root_.BitVec 128) {bits i : Nat}
    (hpos : 0 < bits) (hbi : bits ≤ i) (hi : i < 128) :
    (sextU128 v bits).getLsbD i = v.getLsbD (bits - 1) := by
  unfold sextU128
  have hne : bits ≠ 0 := by omega
  have hnot : ¬ bits ≥ 128 := by omega
  simp only [hne, hnot, ↓reduceIte]
  rw [_root_.BitVec.getLsbD_sshiftRight]
  have hnot1 : ¬ 128 - bits + i < 128 := by omega
  simp only [hnot1, ↓reduceIte,
    _root_.BitVec.msb_eq_getLsbD_last, _root_.BitVec.getLsbD_shiftLeft]
  have h2 : ¬ 128 - 1 < 128 - bits := by omega
  have h3 : 128 - 1 - (128 - bits) = bits - 1 := by omega
  simp [h2, h3, hi]

theorem sextU128_sign_bit (v : _root_.BitVec 128) {bits : Nat}
    (hpos : 0 < bits) (hle : bits ≤ 128) :
    (sextU128 v bits).getLsbD 127 = v.getLsbD (bits - 1) := by
  by_cases h128 : bits = 128
  · subst h128; rw [sextU128_ge_128 v (Nat.le_refl 128)]
  · exact sextU128_getLsbD_high v hpos (by omega) (by omega)

theorem sextU128_roundtrip_trunc (v : _root_.BitVec 128) (bits : Nat) :
    maskU128 (sextU128 v bits) bits = maskU128 v bits := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [maskU128_getLsbD _ _ i hi]
  by_cases hib : i < bits
  · simp [hib, sextU128_getLsbD_low v hib hi]
  · simp [hib]

theorem sextU128_nonneg_eq_zext (v : _root_.BitVec 128) (bits : Nat)
    (hsign : 0 < bits → bits < 128 → v.getLsbD (bits - 1) = false) :
    sextU128 v bits = maskU128 v bits := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [maskU128_getLsbD v bits i hi]
  by_cases h0 : bits = 0
  · subst h0; simp [sextU128]
  · by_cases hib : i < bits
    · simp [hib, sextU128_getLsbD_low v hib hi]
    · rw [sextU128_getLsbD_high v (by omega) (by omega) hi,
        hsign (by omega) (by omega)]
      simp [hib]

theorem sextU128_of_mask (v : _root_.BitVec 128) (bits : Nat) :
    sextU128 (maskU128 v bits) bits = sextU128 v bits := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h0 : bits = 0
  · subst h0; simp [sextU128]
  · by_cases hib : i < bits
    · rw [sextU128_getLsbD_low _ hib hi, sextU128_getLsbD_low _ hib hi,
        maskU128_getLsbD _ _ _ hi]
      simp [hib]
    · rw [sextU128_getLsbD_high _ (by omega) (by omega) hi,
        sextU128_getLsbD_high _ (by omega) (by omega) hi,
        maskU128_getLsbD _ _ _ (by omega)]
      simp [show bits - 1 < bits by omega]

theorem sextU128_idemp (v : _root_.BitVec 128) (bits : Nat) :
    sextU128 (sextU128 v bits) bits = sextU128 v bits := by
  rw [← sextU128_of_mask (sextU128 v bits), sextU128_roundtrip_trunc, sextU128_of_mask]

/-! ### Arbitrary-width bit-vector algebraic identities (`opt_rules.rs`) -/

theorem bv_xor_self {w : Nat} (x : _root_.BitVec w) : x ^^^ x = 0 :=
  _root_.BitVec.xor_self

theorem bv_sub_self {w : Nat} (x : _root_.BitVec w) : x - x = 0 :=
  _root_.BitVec.sub_self x

theorem bv_and_zero {w : Nat} (x : _root_.BitVec w) : x &&& 0 = 0 :=
  _root_.BitVec.and_zero

theorem bv_zero_and {w : Nat} (x : _root_.BitVec w) : 0 &&& x = 0 :=
  _root_.BitVec.zero_and

theorem bv_and_allOnes {w : Nat} (x : _root_.BitVec w) : x &&& _root_.BitVec.allOnes w = x :=
  _root_.BitVec.and_allOnes

theorem bv_and_self {w : Nat} (x : _root_.BitVec w) : x &&& x = x :=
  _root_.BitVec.and_self

theorem bv_or_allOnes {w : Nat} (x : _root_.BitVec w) :
    x ||| _root_.BitVec.allOnes w = _root_.BitVec.allOnes w :=
  _root_.BitVec.or_allOnes

theorem bv_or_zero {w : Nat} (x : _root_.BitVec w) : x ||| 0 = x :=
  _root_.BitVec.or_zero

theorem bv_xor_allOnes {w : Nat} (x : _root_.BitVec w) :
    x ^^^ _root_.BitVec.allOnes w = ~~~x :=
  _root_.BitVec.xor_allOnes

theorem bv_not_not {w : Nat} (x : _root_.BitVec w) : ~~~(~~~x) = x :=
  _root_.BitVec.not_not

theorem bv_add_comm {w : Nat} (x y : _root_.BitVec w) : x + y = y + x :=
  _root_.BitVec.add_comm x y

theorem bv_add_assoc {w : Nat} (x y z : _root_.BitVec w) : (x + y) + z = x + (y + z) :=
  _root_.BitVec.add_assoc x y z

theorem bv_mul_comm {w : Nat} (x y : _root_.BitVec w) : x * y = y * x :=
  _root_.BitVec.mul_comm x y

theorem bv_mul_assoc {w : Nat} (x y z : _root_.BitVec w) : (x * y) * z = x * (y * z) :=
  _root_.BitVec.mul_assoc x y z

theorem bv_mul_add {w : Nat} (x y z : _root_.BitVec w) : x * (y + z) = x * y + x * z :=
  _root_.BitVec.mul_add

theorem bv_add_mul {w : Nat} (x y z : _root_.BitVec w) : (x + y) * z = x * z + y * z :=
  _root_.BitVec.add_mul

theorem bv_reassoc_add_sub {w : Nat} (x c1 c2 : _root_.BitVec w) :
    (x + c1) - c2 = x + (c1 - c2) := by
  rw [_root_.BitVec.sub_eq_add_neg, _root_.BitVec.sub_eq_add_neg, _root_.BitVec.add_assoc]

theorem bv_reassoc_sub_sub {w : Nat} (x c1 c2 : _root_.BitVec w) :
    (x - c1) - c2 = x - (c1 + c2) := by
  rw [_root_.BitVec.sub_eq_add_neg, _root_.BitVec.sub_eq_add_neg,
    _root_.BitVec.add_assoc, _root_.BitVec.sub_eq_add_neg, _root_.BitVec.neg_add,
    _root_.BitVec.sub_eq_add_neg]

theorem bv_shl_ge_width {w s : Nat} (x : _root_.BitVec w) (hs : w ≤ s) : x <<< s = 0 :=
  _root_.BitVec.shiftLeft_eq_zero hs

theorem bv_ushiftRight_ge_width {w s : Nat} (x : _root_.BitVec w) (hs : w ≤ s) :
    x >>> s = 0 := by
  apply _root_.BitVec.eq_of_toNat_eq
  simp only [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  exact Nat.div_eq_of_lt (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) hs))

theorem bv_ushiftRight_lt_pow {w s : Nat} (x : _root_.BitVec w) :
    (x >>> s).toNat < 2 ^ (w - s) := by
  simp only [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add]
  exact Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) (by omega))

theorem bv_shift_mask_lt {w : Nat} (x : _root_.BitVec w) :
    (x.toNat &&& (2 ^ w - 1)) < 2 ^ w := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_lt _ (Nat.two_pow_pos _)

/-! ### Unsigned Magic-Multiplier Division Soundness (`opt_idioms.rs`) -/

/-- Exact precondition checked by `opt_idioms::verify_unsigned_magic` over `Nat`. -/
def VerifyUnsignedMagicSpec (maxN m p d : Nat) : Prop :=
  1 ≤ d ∧
  2 ^ p ≤ m * d ∧
  m * maxN < (maxN / d + 1) * 2 ^ p ∧
  (maxN % d < d - 1 → 1 ≤ maxN / d → m * ((maxN / d) * d - 1) < (maxN / d) * 2 ^ p)

/-- Soundness of `opt_idioms::verify_unsigned_magic`: if the two boundary checks
    pass, then `(n * m) >>> p = n / d` for EVERY `0 ≤ n ≤ maxN`. -/
theorem verify_unsigned_magic_sound {maxN m p d : Nat}
    (hspec : VerifyUnsignedMagicSpec maxN m p d) :
    ∀ n : Nat, n ≤ maxN → (n * m) / 2 ^ p = n / d := by
  rcases hspec with ⟨hd, hmd, hchk1, hchk2⟩
  intro n hn
  have hp : 0 < 2 ^ p := Nat.two_pow_pos p
  have hdiv_n : n = (n / d) * d + n % d := by
    have := Nat.div_add_mod n d
    rw [Nat.mul_comm] at this
    exact this.symm
  have hmod_n : n % d < d := Nat.mod_lt n hd
  -- Lower bound: (n / d) * 2^p ≤ n * m.
  have hlo : (n / d) * 2 ^ p ≤ n * m := by
    calc (n / d) * 2 ^ p
        ≤ (n / d) * (m * d) := Nat.mul_le_mul_left _ hmd
      _ = ((n / d) * d) * m := by rw [Nat.mul_comm m d, Nat.mul_assoc]
      _ ≤ n * m := Nat.mul_le_mul_right _ (by omega)
  -- Upper bound: n * m < (n / d + 1) * 2^p.
  have hq_le : n / d ≤ maxN / d := Nat.div_le_div_right hn
  have hhi : n * m < (n / d + 1) * 2 ^ p := by
    by_cases hqeq : n / d = maxN / d
    · rw [hqeq]
      calc n * m = m * n := Nat.mul_comm _ _
        _ ≤ m * maxN := Nat.mul_le_mul_left _ hn
        _ < (maxN / d + 1) * 2 ^ p := hchk1
    · have hqlt : n / d < maxN / d := by omega
      have hdiv_max : maxN = (maxN / d) * d + maxN % d := by
        have := Nat.div_add_mod maxN d
        rw [Nat.mul_comm] at this
        exact this.symm
      have hmod_max : maxN % d < d := Nat.mod_lt maxN hd
      by_cases hr : maxN % d < d - 1
      · have hq1_pos : 1 ≤ maxN / d := Nat.succ_le_of_lt (Nat.lt_of_le_of_lt (Nat.zero_le _) hqlt)
        have hc := hchk2 hr hq1_pos
        have hstep : n + (maxN / d - (n / d + 1)) * d ≤ (maxN / d) * d - 1 := by
          have h1 : (n / d + 1 + (maxN / d - (n / d + 1))) * d = (maxN / d) * d := by
            congr 1; omega
          rw [Nat.add_mul, Nat.add_mul, Nat.one_mul] at h1
          omega
        have hkd : (maxN / d - (n / d + 1)) * 2 ^ p ≤ m * ((maxN / d - (n / d + 1)) * d) := by
          calc (maxN / d - (n / d + 1)) * 2 ^ p
              ≤ (maxN / d - (n / d + 1)) * (m * d) := Nat.mul_le_mul_left _ hmd
            _ = m * ((maxN / d - (n / d + 1)) * d) := by
                  rw [Nat.mul_comm _ (m * d), Nat.mul_assoc, Nat.mul_comm d _]
        have hmul : m * n + m * ((maxN / d - (n / d + 1)) * d) <
            (n / d + 1) * 2 ^ p + (maxN / d - (n / d + 1)) * 2 ^ p := by
          rw [← Nat.mul_add, ← Nat.add_mul,
            show n / d + 1 + (maxN / d - (n / d + 1)) = maxN / d by omega]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left m hstep) hc
        rw [Nat.mul_comm n m]
        omega
      · have hr_eq : maxN % d = d - 1 := by omega
        have hstep : n + (maxN / d - n / d) * d ≤ maxN := by
          have h1 : (n / d + (maxN / d - n / d)) * d = (maxN / d) * d := by
            congr 1; omega
          rw [Nat.add_mul] at h1
          omega
        have hkd : (maxN / d - n / d) * 2 ^ p ≤ m * ((maxN / d - n / d) * d) := by
          calc (maxN / d - n / d) * 2 ^ p
              ≤ (maxN / d - n / d) * (m * d) := Nat.mul_le_mul_left _ hmd
            _ = m * ((maxN / d - n / d) * d) := by
                  rw [Nat.mul_comm _ (m * d), Nat.mul_assoc, Nat.mul_comm d _]
        have hmul : m * n + m * ((maxN / d - n / d) * d) <
            (n / d + 1) * 2 ^ p + (maxN / d - n / d) * 2 ^ p := by
          rw [← Nat.mul_add, ← Nat.add_mul,
            show n / d + 1 + (maxN / d - n / d) = maxN / d + 1 by omega]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left m hstep) hchk1
        rw [Nat.mul_comm n m]
        omega
  -- Conclude quotient uniqueness from `q * 2^p ≤ n * m < (q + 1) * 2^p`.
  have hge_q : n / d ≤ (n * m) / 2 ^ p := by
    rw [Nat.le_div_iff_mul_le hp]
    exact hlo
  have hlt_q : (n * m) / 2 ^ p < n / d + 1 := by
    rw [Nat.div_lt_iff_lt_mul hp]
    exact hhi
  omega

/-- Classic Hacker's Delight (Theorem 10-1) sufficient precondition for unsigned
    magic-multiplier division: if `2^p ≤ m * d` and `maxN * (m * d - 2^p) < 2^p`,
    then `(n * m) >>> p = n / d` for all `0 ≤ n ≤ maxN`. -/
theorem unsigned_magic_div_sound_hd {maxN m p d : Nat}
    (hd : 1 ≤ d)
    (hmd : 2 ^ p ≤ m * d)
    (herr : maxN * (m * d - 2 ^ p) < 2 ^ p) :
    ∀ n : Nat, n ≤ maxN → (n * m) / 2 ^ p = n / d := by
  apply verify_unsigned_magic_sound
  have helper : ∀ x : Nat, x ≤ maxN → m * x < (x / d + 1) * 2 ^ p := by
    intro x hx
    have hdiv : x = (x / d) * d + x % d := by
      have := Nat.div_add_mod x d
      rw [Nat.mul_comm] at this
      exact this.symm
    have hmod : x % d < d := Nat.mod_lt x hd
    have hxd : d * (m * x) = x * (m * d - 2 ^ p) + x * 2 ^ p := by
      have h1 : m * d = (m * d - 2 ^ p) + 2 ^ p := by omega
      calc d * (m * x) = x * (m * d) := by
            rw [Nat.mul_comm d (m * x), Nat.mul_assoc, Nat.mul_comm x d, ← Nat.mul_assoc,
              Nat.mul_comm (m * d) x]
        _ = x * ((m * d - 2 ^ p) + 2 ^ p) := by rw [← h1]
        _ = x * (m * d - 2 ^ p) + x * 2 ^ p := Nat.mul_add _ _ _
    have hrem_bound : x * 2 ^ p + 2 ^ p ≤ d * ((x / d + 1) * 2 ^ p) := by
      have h2 : x + 1 ≤ d * (x / d + 1) := by
        rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm d (x / d)]
        omega
      calc x * 2 ^ p + 2 ^ p = (x + 1) * 2 ^ p := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ d * (x / d + 1) * 2 ^ p := Nat.mul_le_mul_right _ h2
        _ = d * ((x / d + 1) * 2 ^ p) := Nat.mul_assoc _ _ _
    have hxerr : x * (m * d - 2 ^ p) < 2 ^ p :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hx) herr
    have hstrict : d * (m * x) < d * ((x / d + 1) * 2 ^ p) := by omega
    exact Nat.lt_of_mul_lt_mul_left hstrict
  refine ⟨hd, hmd, helper maxN (Nat.le_refl _), ?_⟩
  intro _ hq1
  have hnc_le : (maxN / d) * d - 1 ≤ maxN := by
    have := Nat.div_add_mod maxN d
    rw [Nat.mul_comm] at this
    omega
  have hq_nc : ((maxN / d) * d - 1) / d = maxN / d - 1 := by
    have hp_d : 0 < d := by omega
    have h1 : (maxN / d - 1) * d ≤ (maxN / d) * d - 1 := by
      have hsub : (maxN / d - 1 + 1) * d = (maxN / d) * d := by congr 1; omega
      rw [Nat.add_mul, Nat.one_mul] at hsub
      omega
    have h2 : (maxN / d) * d - 1 < (maxN / d) * d := by
      have : 0 < (maxN / d) * d := Nat.mul_pos (by omega) hp_d
      omega
    have hlo : maxN / d - 1 ≤ ((maxN / d) * d - 1) / d :=
      (Nat.le_div_iff_mul_le hp_d).mpr h1
    have hhi : ((maxN / d) * d - 1) / d < maxN / d :=
      (Nat.div_lt_iff_lt_mul hp_d).mpr h2
    omega
  have hres := helper ((maxN / d) * d - 1) hnc_le
  rw [hq_nc, show maxN / d - 1 + 1 = maxN / d by omega] at hres
  exact hres

/-- Bit-vector formulation of unsigned magic-multiplier division using a widened
    `2 * w`-bit product with no overflow (matching `opt_idioms::match_unsigned_magic_div`). -/
theorem unsigned_magic_div_bv_sound {w m p d : Nat}
    (hspec : VerifyUnsignedMagicSpec (2 ^ w - 1) m p d)
    (hnowide : m * (2 ^ w - 1) < 2 ^ (2 * w))
    (x : _root_.BitVec w) :
    ((_root_.BitVec.setWidth (2 * w) x * _root_.BitVec.ofNat (2 * w) m) >>> p).toNat =
      x.toNat / d := by
  have hx_le : x.toNat ≤ 2 ^ w - 1 := by
    have := x.isLt; omega
  have hm_lt : m < 2 ^ (2 * w) ∨ w = 0 := by
    by_cases hw : w = 0
    · exact Or.inr hw
    · left
      have hpos : 1 ≤ 2 ^ w - 1 := by
        have : 2 ≤ 2 ^ w := Nat.le_self_pow hw 2
        omega
      calc m = m * 1 := (Nat.mul_one m).symm
        _ ≤ m * (2 ^ w - 1) := Nat.mul_le_mul_left m hpos
        _ < 2 ^ (2 * w) := hnowide
  have hprod_lt : x.toNat * m < 2 ^ (2 * w) := by
    rw [Nat.mul_comm]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left m hx_le) hnowide
  have hxw : x.toNat < 2 ^ (2 * w) :=
    Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) (by omega))
  simp only [_root_.BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, _root_.BitVec.toNat_mul,
    _root_.BitVec.toNat_setWidth, _root_.BitVec.toNat_ofNat, Nat.mod_eq_of_lt hxw]
  cases hm_lt with
  | inr hw =>
    subst hw
    have hx0 : x.toNat = 0 := by omega
    simp [hx0]
  | inl hm =>
    rw [Nat.mod_eq_of_lt hm, Nat.mod_eq_of_lt hprod_lt]
    exact verify_unsigned_magic_sound hspec x.toNat hx_le

/-- Concrete non-vacuity witness: 32-bit unsigned division by 3 via
    `m = 0xAAAAAAAB`, `p = 33` satisfies `VerifyUnsignedMagicSpec`. -/
theorem unsigned_magic_div_u32_by_3 (x : _root_.BitVec 32) :
    ((_root_.BitVec.setWidth 64 x * 0xAAAAAAAB#64) >>> 33).toNat = x.toNat / 3 := by
  apply unsigned_magic_div_bv_sound (w := 32) (m := 0xAAAAAAAB) (p := 33) (d := 3)
  · unfold VerifyUnsignedMagicSpec; decide
  · decide

end Gondeli.BitVec
