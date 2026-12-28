-- SPDX-License-Identifier: MIT OR Apache-2.0
/-!
# Gondeli Shadow-Memory, Kleene Cancellation & `0x84` Specialization Proofs

Mechanizes invariants from:
- `crates/gndli-emu/src/vmi.rs` (`ASAN_POISON_BIT`, `TAINT_TAG_MASK`, `AsanAndTaint`
  CAS update closures)
- `crates/gndli-core/src/modes.rs` (`ShadowTagMode` encoding)
- `crates/gndli-emu/src/shadow.rs` (`ShadowState::propagate_op` Kleene cancellations)
- `crates/gndli-jit/src/abi.rs` & `tier2_shadow_plan.rs` (`0x84` constant-bucket
  specialization flat lattice, `smear_abs`, and entry guard)
-/

namespace Gondeli.Shadow

/-! ### Part 1: `AsanAndTaint` packed byte (`0x80` poison, `0x7F` taint) -/

/-- High bit reserved for ASan poison (`vmi::ASAN_POISON_BIT`). -/
def asanPoisonBit : _root_.BitVec 8 := 0x80#8

/-- Low 7 bits holding the inline taint tag (`vmi::TAINT_TAG_MASK`). -/
def taintTagMask : _root_.BitVec 8 := 0x7F#8

/-- Read the ASan poison bit (`AsanAndTaint::is_poisoned`). -/
def isPoisoned (cell : _root_.BitVec 8) : Bool :=
  (cell &&& asanPoisonBit) != 0#8

/-- Read the 7-bit taint tag (`AsanAndTaint::load_taint`). -/
def loadTaint (cell : _root_.BitVec 8) : _root_.BitVec 8 :=
  cell &&& taintTagMask

/-- CAS update closure for `AsanAndTaint::set_taint_preserving_asan`. -/
def setTaintStep (cur tag : _root_.BitVec 8) : _root_.BitVec 8 :=
  (cur &&& asanPoisonBit) ||| (tag &&& taintTagMask)

/-- CAS update closure for `AsanAndTaint::or_taint_preserving_asan`. -/
def orTaintStep (cur tag : _root_.BitVec 8) : _root_.BitVec 8 :=
  (cur &&& asanPoisonBit) ||| ((cur &&& taintTagMask) ||| (tag &&& taintTagMask))

/-- CAS update closure for `AsanAndTaint::clear_taint_preserving_asan`. -/
def clearTaintStep (cur : _root_.BitVec 8) : _root_.BitVec 8 :=
  setTaintStep cur 0#8

/-- CAS update closure for `AsanAndTaint::set_asan_poison_preserving_taint`. -/
def setPoisonStep (cur : _root_.BitVec 8) (poisoned : Bool) : _root_.BitVec 8 :=
  if poisoned then cur ||| asanPoisonBit else cur &&& taintTagMask

/-- Abstract taint-only update action on a single packed cell. -/
inductive TaintOp where
  | set (tag : _root_.BitVec 8)
  | or (tag : _root_.BitVec 8)
  | clear

/-- Apply a single taint-only update. -/
def applyTaintOp (cur : _root_.BitVec 8) : TaintOp → _root_.BitVec 8
  | .set tag => setTaintStep cur tag
  | .or tag => orTaintStep cur tag
  | .clear => clearTaintStep cur

theorem asan_taint_masks_disjoint : asanPoisonBit &&& taintTagMask = 0#8 := rfl

theorem asan_taint_masks_cover : asanPoisonBit ||| taintTagMask = _root_.BitVec.allOnes 8 := rfl

theorem asan_poison_bit_getLsbD (i : Nat) (hi : i < 8) :
    asanPoisonBit.getLsbD i = decide (i = 7) := by
  have : ∀ j : Nat, j < 8 → (0x80#8).getLsbD j = decide (j = 7) := by
    intro j hj
    match j with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl
    | _ + 8 => omega
  exact this i hi

theorem taint_tag_mask_getLsbD (i : Nat) (hi : i < 8) :
    taintTagMask.getLsbD i = decide (i < 7) := by
  have : ∀ j : Nat, j < 8 → (0x7F#8).getLsbD j = decide (j < 7) := by
    intro j hj
    match j with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl
    | _ + 8 => omega
  exact this i hi

theorem isPoisoned_eq_getLsbD (b : _root_.BitVec 8) :
    isPoisoned b = b.getLsbD 7 := by
  unfold isPoisoned
  cases hb : b.getLsbD 7
  · have hz : b &&& asanPoisonBit = 0#8 := by
      apply _root_.BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [_root_.BitVec.getLsbD_and, _root_.BitVec.getLsbD_zero,
        asan_poison_bit_getLsbD i hi]
      by_cases h7 : i = 7
      · subst h7; rw [hb]; rfl
      · simp [h7]
    simp [hz]
  · have hnz : b &&& asanPoisonBit ≠ 0#8 := by
      intro hz
      have h7 := congrArg (fun v : _root_.BitVec 8 => v.getLsbD 7) hz
      rw [_root_.BitVec.getLsbD_and, asan_poison_bit_getLsbD 7 (by omega), hb] at h7
      exact absurd h7 (by decide)
    simp [hnz]

theorem packed_byte_reconstruct (b : _root_.BitVec 8) :
    (b &&& asanPoisonBit) ||| loadTaint b = b := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [loadTaint, _root_.BitVec.getLsbD_or, _root_.BitVec.getLsbD_and,
    asan_poison_bit_getLsbD i hi, taint_tag_mask_getLsbD i hi]
  by_cases h7 : i = 7
  · subst h7; simp
  · have hlt : i < 7 := by omega
    simp [h7, hlt]

theorem setTaint_preserves_poison (cur tag : _root_.BitVec 8) :
    isPoisoned (setTaintStep cur tag) = isPoisoned cur := by
  simp only [isPoisoned_eq_getLsbD, setTaintStep, _root_.BitVec.getLsbD_or,
    _root_.BitVec.getLsbD_and, asan_poison_bit_getLsbD 7 (by omega),
    taint_tag_mask_getLsbD 7 (by omega)]
  simp

theorem setTaint_sets_masked_taint (cur tag : _root_.BitVec 8) :
    loadTaint (setTaintStep cur tag) = tag &&& taintTagMask := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [loadTaint, setTaintStep, _root_.BitVec.getLsbD_and, _root_.BitVec.getLsbD_or,
    asan_poison_bit_getLsbD i hi, taint_tag_mask_getLsbD i hi]
  by_cases h7 : i = 7
  · subst h7; simp
  · simp [h7]

theorem clearTaint_preserves_poison (cur : _root_.BitVec 8) :
    isPoisoned (clearTaintStep cur) = isPoisoned cur :=
  setTaint_preserves_poison cur 0#8

theorem clearTaint_clears_taint (cur : _root_.BitVec 8) :
    loadTaint (clearTaintStep cur) = 0#8 := by
  rw [clearTaintStep, setTaint_sets_masked_taint]
  rfl

theorem orTaint_preserves_poison (cur tag : _root_.BitVec 8) :
    isPoisoned (orTaintStep cur tag) = isPoisoned cur := by
  simp only [isPoisoned_eq_getLsbD, orTaintStep, _root_.BitVec.getLsbD_or,
    _root_.BitVec.getLsbD_and, asan_poison_bit_getLsbD 7 (by omega),
    taint_tag_mask_getLsbD 7 (by omega)]
  simp

theorem orTaint_unions_taint (cur tag : _root_.BitVec 8) :
    loadTaint (orTaintStep cur tag) = loadTaint cur ||| (tag &&& taintTagMask) := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [loadTaint, orTaintStep, _root_.BitVec.getLsbD_and, _root_.BitVec.getLsbD_or,
    asan_poison_bit_getLsbD i hi, taint_tag_mask_getLsbD i hi]
  by_cases h7 : i = 7
  · subst h7; simp
  · have hlt : i < 7 := by omega
    simp [h7, hlt]

theorem orTaint_zero_noop (cur : _root_.BitVec 8) :
    orTaintStep cur 0#8 = cur := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [orTaintStep, _root_.BitVec.getLsbD_and, _root_.BitVec.getLsbD_or,
    _root_.BitVec.getLsbD_zero, asan_poison_bit_getLsbD i hi, taint_tag_mask_getLsbD i hi]
  by_cases h7 : i = 7
  · subst h7; simp
  · have hlt : i < 7 := by omega
    simp [h7, hlt]

theorem setPoison_preserves_taint (cur : _root_.BitVec 8) (p : Bool) :
    loadTaint (setPoisonStep cur p) = loadTaint cur := by
  apply _root_.BitVec.eq_of_getLsbD_eq
  intro i hi
  cases p
  · simp only [loadTaint, setPoisonStep, Bool.false_eq_true, ↓reduceIte,
      _root_.BitVec.getLsbD_and, taint_tag_mask_getLsbD i hi]
    by_cases h7 : i = 7
    · subst h7; simp
    · simp
  · simp only [loadTaint, setPoisonStep, ↓reduceIte,
      _root_.BitVec.getLsbD_and, _root_.BitVec.getLsbD_or,
      asan_poison_bit_getLsbD i hi, taint_tag_mask_getLsbD i hi]
    by_cases h7 : i = 7
    · subst h7; simp
    · simp [h7]

theorem setPoison_sets_bit (cur : _root_.BitVec 8) (p : Bool) :
    isPoisoned (setPoisonStep cur p) = p := by
  cases p
  · simp only [isPoisoned_eq_getLsbD, setPoisonStep, Bool.false_eq_true, ↓reduceIte,
      _root_.BitVec.getLsbD_and, taint_tag_mask_getLsbD 7 (by omega)]
    simp
  · simp only [isPoisoned_eq_getLsbD, setPoisonStep, ↓reduceIte,
      _root_.BitVec.getLsbD_or, asan_poison_bit_getLsbD 7 (by omega)]
    simp

theorem packed_byte_eq_iff (a b : _root_.BitVec 8) :
    a = b ↔ isPoisoned a = isPoisoned b ∧ loadTaint a = loadTaint b := by
  constructor
  · intro h; subst h; exact ⟨rfl, rfl⟩
  · rintro ⟨hp, ht⟩
    apply _root_.BitVec.eq_of_getLsbD_eq
    intro i hi
    by_cases h7 : i = 7
    · subst h7; simpa [isPoisoned_eq_getLsbD] using hp
    · have hlt : i < 7 := by omega
      have hti := congrArg (fun v : _root_.BitVec 8 => v.getLsbD i) ht
      simpa [loadTaint, taint_tag_mask_getLsbD i hi, hlt] using hti

theorem setTaint_setPoison_comm (cur tag : _root_.BitVec 8) (p : Bool) :
    setTaintStep (setPoisonStep cur p) tag = setPoisonStep (setTaintStep cur tag) p := by
  rw [packed_byte_eq_iff]
  simp [setTaint_preserves_poison, setPoison_sets_bit, setPoison_preserves_taint,
    setTaint_sets_masked_taint]

theorem orTaint_setPoison_comm (cur tag : _root_.BitVec 8) (p : Bool) :
    orTaintStep (setPoisonStep cur p) tag = setPoisonStep (orTaintStep cur tag) p := by
  rw [packed_byte_eq_iff]
  simp [orTaint_preserves_poison, setPoison_sets_bit, setPoison_preserves_taint,
    orTaint_unions_taint]

theorem taint_trace_preserves_poison (ops : List TaintOp) (init : _root_.BitVec 8) :
    isPoisoned (ops.foldl applyTaintOp init) = isPoisoned init := by
  induction ops generalizing init with
  | nil => rfl
  | cons op rest ih =>
    simp only [List.foldl_cons]
    rw [ih]
    cases op with
    | set t => exact setTaint_preserves_poison init t
    | or t => exact orTaint_preserves_poison init t
    | clear => exact clearTaint_preserves_poison init

theorem poison_trace_preserves_taint (ops : List Bool) (init : _root_.BitVec 8) :
    loadTaint (ops.foldl setPoisonStep init) = loadTaint init := by
  induction ops generalizing init with
  | nil => rfl
  | cons p rest ih =>
    simp only [List.foldl_cons]
    rw [ih, setPoison_preserves_taint]

/-! ### Part 2: `ShadowTagMode` & Kleene Cancellation Laws -/

/-- Operating mode of the inline shadow-tag plane (`modes::ShadowTagMode`). -/
inductive ShadowTagMode where
  | off
  | bitExact
  | labelU32
  | concolicSymId
  deriving DecidableEq, Repr, Inhabited

/-- Encode discriminant matching `ShadowTagMode::as_u8`. -/
def ShadowTagMode.asU8 : ShadowTagMode → UInt8
  | .off => 0
  | .bitExact => 1
  | .labelU32 => 2
  | .concolicSymId => 3

/-- Decode discriminant matching `ShadowTagMode::from_u8`. -/
def ShadowTagMode.fromU8 : UInt8 → Option ShadowTagMode
  | 0 => some .off
  | 1 => some .bitExact
  | 2 => some .labelU32
  | 3 => some .concolicSymId
  | _ => none

/-- JIT inline `BitExact` specialized block-key discriminants (`abi.rs`). -/
def shadowModeBitExactInline : UInt8 := 0x81
def shadowModeBitExactSpecialized : UInt8 := 0x84

theorem shadowTagMode_roundtrip (m : ShadowTagMode) :
    ShadowTagMode.fromU8 m.asU8 = some m := by
  cases m <;> rfl

theorem shadowTagMode_disjoint_from_jit (m : ShadowTagMode) :
    m.asU8 < shadowModeBitExactInline ∧ m.asU8 ≠ shadowModeBitExactSpecialized := by
  cases m <;> decide

/-- Kleene-relevant binary operators in `ShadowState::propagate_op`. -/
inductive KleeneOp where
  | xor
  | sub
  | and
  | mul
  | or
  deriving DecidableEq

/-- Concrete evaluation of a binary operator on width-`w` bit-vectors. -/
def evalKleene {w : Nat} : KleeneOp → _root_.BitVec w → _root_.BitVec w → _root_.BitVec w
  | .xor, a, b => a ^^^ b
  | .sub, a, b => a - b
  | .and, a, b => a &&& b
  | .mul, a, b => a * b
  | .or, a, b => a ||| b

/-- Abstract shadow propagation matching `ShadowState::propagate_op` lines 863–913,
    where `0` denotes clean/untainted and non-zero denotes tainted (with arbitrary
    non-zero-preserving `merge`). -/
def propagateKleene {w : Nat} (merge : Nat → Nat → Nat) (op : KleeneOp)
    (sameOperand : Bool) (a b : _root_.BitVec w) (ta tb : Nat) : Nat :=
  match op with
  | .xor | .sub => if sameOperand then 0 else merge ta tb
  | .and | .mul =>
    if (ta == 0 && a == 0) || (tb == 0 && b == 0) then 0 else merge ta tb
  | .or =>
    if (ta == 0 && a == _root_.BitVec.allOnes w) ||
       (tb == 0 && b == _root_.BitVec.allOnes w) then 0 else merge ta tb

theorem propagateKleene_xor_self {w : Nat} (merge : Nat → Nat → Nat)
    (x : _root_.BitVec w) (tx : Nat) :
    propagateKleene merge .xor true x x tx tx = 0 := rfl

theorem propagateKleene_sub_self {w : Nat} (merge : Nat → Nat → Nat)
    (x : _root_.BitVec w) (tx : Nat) :
    propagateKleene merge .sub true x x tx tx = 0 := rfl

theorem propagateKleene_and_zero_right {w : Nat} (merge : Nat → Nat → Nat)
    (same : Bool) (x : _root_.BitVec w) (tx : Nat) :
    propagateKleene merge .and same x 0 tx 0 = 0 := by
  simp [propagateKleene]

theorem propagateKleene_mul_zero_right {w : Nat} (merge : Nat → Nat → Nat)
    (same : Bool) (x : _root_.BitVec w) (tx : Nat) :
    propagateKleene merge .mul same x 0 tx 0 = 0 := by
  simp [propagateKleene]

theorem propagateKleene_or_allOnes_right {w : Nat} (merge : Nat → Nat → Nat)
    (same : Bool) (x : _root_.BitVec w) (tx : Nat) :
    propagateKleene merge .or same x (_root_.BitVec.allOnes w) tx 0 = 0 := by
  simp [propagateKleene]

/-- Non-interference soundness of Kleene cancellation: whenever the propagated
    output tag is `0`, any two concrete runs that agree on all untainted inputs
    (and share identical operand values when `sameOperand = true`) produce the
    exact same concrete output bit-vector. -/
theorem propagateKleene_noninterference {w : Nat} {merge : Nat → Nat → Nat}
    (hmerge : ∀ x y, merge x y = 0 → x = 0 ∧ y = 0)
    (op : KleeneOp) (sameOperand : Bool)
    (a1 a2 b1 b2 : _root_.BitVec w) (ta tb : Nat)
    (hsame : sameOperand = true → a1 = b1 ∧ a2 = b2)
    (ha : ta = 0 → a1 = a2)
    (hb : tb = 0 → b1 = b2)
    (hclean : propagateKleene merge op sameOperand a1 b1 ta tb = 0) :
    evalKleene op a1 b1 = evalKleene op a2 b2 := by
  cases op with
  | xor =>
    dsimp only [propagateKleene] at hclean
    cases hso : sameOperand
    · rw [hso] at hclean; simp only [Bool.false_eq_true, ↓reduceIte] at hclean
      rcases hmerge ta tb hclean with ⟨hta, htb⟩; rw [ha hta, hb htb]
    · rcases hsame hso with ⟨rfl, rfl⟩; simp [evalKleene]
  | sub =>
    dsimp only [propagateKleene] at hclean
    cases hso : sameOperand
    · rw [hso] at hclean; simp only [Bool.false_eq_true, ↓reduceIte] at hclean
      rcases hmerge ta tb hclean with ⟨hta, htb⟩; rw [ha hta, hb htb]
    · rcases hsame hso with ⟨rfl, rfl⟩; simp [evalKleene]
  | and =>
    dsimp only [propagateKleene] at hclean
    by_cases hc : ((ta == 0 && a1 == 0) || (tb == 0 && b1 == 0)) = true
    · simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hc
      rcases hc with ⟨hta, ha0⟩ | ⟨htb, hb0⟩
      · have ha2 : a2 = 0 := (ha hta).symm.trans ha0
        simp [evalKleene, ha0, ha2]
      · have hb2 : b2 = 0 := (hb htb).symm.trans hb0
        simp [evalKleene, hb0, hb2]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hclean
      rcases hmerge ta tb hclean with ⟨hta, htb⟩; rw [ha hta, hb htb]
  | mul =>
    dsimp only [propagateKleene] at hclean
    by_cases hc : ((ta == 0 && a1 == 0) || (tb == 0 && b1 == 0)) = true
    · simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hc
      rcases hc with ⟨hta, ha0⟩ | ⟨htb, hb0⟩
      · have ha2 : a2 = 0 := (ha hta).symm.trans ha0
        simp [evalKleene, ha0, ha2]
      · have hb2 : b2 = 0 := (hb htb).symm.trans hb0
        simp [evalKleene, hb0, hb2]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hclean
      rcases hmerge ta tb hclean with ⟨hta, htb⟩; rw [ha hta, hb htb]
  | or =>
    dsimp only [propagateKleene] at hclean
    by_cases hc : ((ta == 0 && a1 == _root_.BitVec.allOnes w) ||
        (tb == 0 && b1 == _root_.BitVec.allOnes w)) = true
    · simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hc
      rcases hc with ⟨hta, ha1⟩ | ⟨htb, hb1⟩
      · have ha2 := (ha hta).symm.trans ha1
        simp [evalKleene, ha1, ha2]
      · have hb2 := (hb htb).symm.trans hb1
        simp [evalKleene, hb1, hb2]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hclean
      rcases hmerge ta tb hclean with ⟨hta, htb⟩; rw [ha hta, hb htb]

/-- Tag normalization matching `ShadowState::normalize_tag`. -/
def normalizeTag (m : ShadowTagMode) (tag : Nat) : Nat :=
  match m with
  | .off => 0
  | .bitExact => if tag != 0 then 1 else 0
  | .labelU32 | .concolicSymId => tag

theorem normalizeTag_idemp (m : ShadowTagMode) (tag : Nat) :
    normalizeTag m (normalizeTag m tag) = normalizeTag m tag := by
  cases m <;> simp [normalizeTag]

theorem normalizeTag_off_zero (tag : Nat) : normalizeTag .off tag = 0 := rfl

/-! ### Part 3: Constant-Bucket `0x84` Specialization Soundness -/

/-- Height-2 flat lattice (`some m` = exact mask `m`, `none` = `⊤` unknown)
    matching `tier2_shadow_plan::compute_const_buckets`. -/
abbrev AbsMask := Option (_root_.BitVec 8)

/-- Concretization relation for `AbsMask`. -/
def gamma (a : AbsMask) (c : _root_.BitVec 8) : Prop :=
  match a with
  | none => True
  | some m => c = m

/-- Lattice ordering (`none` is top). -/
def absLe (a b : AbsMask) : Prop :=
  match a, b with
  | _, none => True
  | some x, some y => x = y
  | none, some _ => False

/-- Abstract mask join matching `apply_dest` (`some x` stays only if unchanged). -/
def absJoin (a b : AbsMask) : AbsMask :=
  match a, b with
  | some x, some y => if x == y then some x else none
  | _, _ => none

/-- Byte mask helper matching `tier2_shadow_plan::mask_u8`. -/
def maskU8 (size : Nat) : _root_.BitVec 8 :=
  if size ≥ 8 then 0xFF#8
  else if size = 0 then 0#8
  else (1#8 <<< size) - 1#8

/-- Concrete smeared `BitExact` binary shadow output. -/
def smearConcrete (a b : _root_.BitVec 8) (dstSize : Nat) : _root_.BitVec 8 :=
  if a == 0#8 && b == 0#8 then 0#8 else maskU8 dstSize

/-- Abstract smeared `BitExact` output matching `tier2_shadow_plan::smear_abs`. -/
def smearAbs (a b : AbsMask) (dstSize : Nat) : AbsMask :=
  let aZero := a == some 0#8
  let bZero := b == some 0#8
  if aZero && bZero then
    some 0#8
  else
    let aNz := match a with | some v => v != 0#8 | none => false
    let bNz := match b with | some v => v != 0#8 | none => false
    if aNz || bNz then
      some (maskU8 dstSize)
    else
      none

/-- Soundness of `smear_abs` with respect to `smearConcrete` and `gamma`
    (including non-zero absorption when one operand is unknown `none`). -/
theorem smearAbs_sound {aa ab : AbsMask} {ca cb : _root_.BitVec 8} (dstSize : Nat)
    (ha : gamma aa ca) (hb : gamma ab cb) :
    gamma (smearAbs aa ab dstSize) (smearConcrete ca cb dstSize) := by
  cases aa with
  | none =>
    cases ab with
    | none => simp [smearAbs, gamma]
    | some mb =>
      simp only [gamma] at hb; subst hb
      by_cases h0 : cb = 0#8
      · subst h0; simp [smearAbs, gamma]
      · simp [smearAbs, smearConcrete, gamma, h0]
  | some ma =>
    simp only [gamma] at ha; subst ha
    cases ab with
    | none =>
      by_cases h0 : ca = 0#8
      · subst h0; simp [smearAbs, gamma]
      · simp [smearAbs, smearConcrete, gamma, h0]
    | some mb =>
      simp only [gamma] at hb; subst hb
      by_cases ha0 : ca = 0#8 <;> by_cases hb0 : cb = 0#8 <;>
        simp [smearAbs, smearConcrete, gamma, ha0, hb0]

theorem absJoin_sound_left {a b : AbsMask} {c : _root_.BitVec 8} (h : gamma a c) :
    gamma (absJoin a b) c := by
  cases a <;> cases b <;> simp_all [absJoin, gamma]
  split <;> simp_all

theorem absJoin_sound_right {a b : AbsMask} {c : _root_.BitVec 8} (h : gamma b c) :
    gamma (absJoin a b) c := by
  cases a <;> cases b <;> simp_all [absJoin, gamma]
  split <;> simp_all

/-- XOR-OR accumulator emitted by `tier2_shadow_plan::emit_const_bucket_guard`. -/
def guardDiff (pairs : List (_root_.BitVec 64 × _root_.BitVec 64))
    (init : _root_.BitVec 64) : _root_.BitVec 64 :=
  pairs.foldl (fun acc p => acc ||| (p.1 ^^^ p.2)) init

/-- Exact soundness and completeness of the `0x84` prologue guard: the accumulated
    OR of `(cur ^^^ expected)` is zero iff every guarded bucket matches its
    specialized constant mask. -/
theorem guardDiff_eq_zero_iff (pairs : List (_root_.BitVec 64 × _root_.BitVec 64))
    (init : _root_.BitVec 64) :
    guardDiff pairs init = 0#64 ↔ init = 0#64 ∧ ∀ p ∈ pairs, p.1 = p.2 := by
  induction pairs generalizing init with
  | nil => simp [guardDiff]
  | cons p rest ih =>
    simp only [guardDiff, List.foldl_cons] at ih ⊢
    rw [ih]
    have hstep : (init ||| (p.1 ^^^ p.2)) = 0#64 ↔ init = 0#64 ∧ p.1 = p.2 := by
      constructor
      · intro h
        have hi : init = 0#64 := by
          apply _root_.BitVec.eq_of_getLsbD_eq
          intro i hi
          have := congrArg (fun v : _root_.BitVec 64 => v.getLsbD i) h
          simp only [_root_.BitVec.getLsbD_or, _root_.BitVec.getLsbD_zero,
            Bool.or_eq_false_iff] at this
          simpa using this.1
        have hp : p.1 = p.2 := by
          apply _root_.BitVec.eq_of_getLsbD_eq
          intro i hi
          have := congrArg (fun v : _root_.BitVec 64 => v.getLsbD i) h
          simp only [_root_.BitVec.getLsbD_or, _root_.BitVec.getLsbD_xor,
            _root_.BitVec.getLsbD_zero, Bool.or_eq_false_iff, bne_eq_false_iff_eq] at this
          exact this.2
        exact ⟨hi, hp⟩
      · rintro ⟨rfl, hp⟩; simp [hp]
    rw [hstep]
    constructor
    · rintro ⟨⟨hi, hp⟩, hrest⟩
      refine ⟨hi, ?_⟩
      intro q hq
      cases hq with
      | head => exact hp
      | tail _ ht => exact hrest q ht
    · rintro ⟨hi, hall⟩
      exact ⟨⟨hi, hall p (List.mem_cons_self ..)⟩, fun q hq => hall q (List.mem_cons_of_mem p hq)⟩

/-- Whole-block `0x84` constant-bucket soundness: if an abstract bucket environment
    `env` is closed under a finite set of sound block writes (the fixed point of
    `compute_const_buckets`) and the concrete entry state passes the entry guard,
    then every execution trace preserves `s q = m` whenever `env q = some m`. -/
def EnvGamma (env : Nat → AbsMask) (s : Nat → _root_.BitVec 8) : Prop :=
  ∀ q, gamma (env q) (s q)

theorem const_bucket_fixedpoint_sound
    {env : Nat → AbsMask}
    {Step : Type}
    {exec : Step → (Nat → _root_.BitVec 8) → (Nat → _root_.BitVec 8)}
    (hsound : ∀ st s, EnvGamma env s → EnvGamma env (exec st s))
    (trace : List Step)
    (s0 : Nat → _root_.BitVec 8)
    (hguard : EnvGamma env s0) :
    EnvGamma env (trace.foldl (fun s st => exec st s) s0) := by
  induction trace generalizing s0 with
  | nil => exact hguard
  | cons st rest ih => exact ih (exec st s0) (hsound st s0 hguard)

/-- Single-bucket update closure: writing `val` into bucket `q` preserves `EnvGamma`
    when `env` stays unchanged under `absJoin (env q) aval` (the `changed == false`
    exit condition of `compute_const_buckets`). -/
theorem const_bucket_write_preserves
    {env : Nat → AbsMask} {s : Nat → _root_.BitVec 8}
    {q : Nat} {aval : AbsMask} {cval : _root_.BitVec 8}
    (hgamma : EnvGamma env s)
    (hval : gamma aval cval)
    (hfix : absJoin (env q) aval = env q) :
    EnvGamma env (fun k => if k = q then cval else s k) := by
  intro k
  by_cases hk : k = q
  · subst hk
    simp only [↓reduceIte]
    rw [← hfix]
    exact absJoin_sound_right hval
  · simp only [hk, ↓reduceIte]
    exact hgamma k

end Gondeli.Shadow
