-- SPDX-License-Identifier: MIT OR Apache-2.0
/-!
# Gondeli `TypeStore` & `merge_type_uids` Invariant Proofs

Mechanizes invariants from:
- `crates/gndli-core/src/id.rs` (`next_nonzero_u64`)
- `crates/gndli-core/src/types.rs` (`TypeStore::put_with_id`, immutability of
  already-defined non-`Opaque` entries, monotonic `next_id`)
- `crates/gndli-agent/src/vcs/merge.rs` (`merge_type_uids` two-pass non-colliding
  key preservation, left-side preservation, base-deletion exclusion, and UID
  injectivity/bijection invariant)
-/

namespace Gondeli.TypeStore

/-! ### Part 1: `next_nonzero_u64` (`crates/gndli-core/src/id.rs`) -/

/-- Advance a `u64` identifier counter, wrapping `u64::MAX` back to `1` (skipping `0`). -/
def nextNonzeroU64 (value : _root_.BitVec 64) : _root_.BitVec 64 :=
  if value == _root_.BitVec.allOnes 64 then 1#64 else value + 1#64

theorem nextNonzeroU64_ne_zero (v : _root_.BitVec 64) : nextNonzeroU64 v ≠ 0#64 := by
  unfold nextNonzeroU64
  by_cases h : v = _root_.BitVec.allOnes 64
  · simp [h]
  · simp only [beq_iff_eq, h, ↓reduceIte]
    intro hz
    have h1 := congrArg _root_.BitVec.toNat hz
    have hv := v.isLt
    have hne : v.toNat ≠ 2 ^ 64 - 1 := fun heq => h (_root_.BitVec.eq_of_toNat_eq (by simpa using heq))
    simp [_root_.BitVec.toNat_add, Nat.mod_eq_of_lt (show v.toNat + 1 < 2 ^ 64 by omega)] at h1

theorem nextNonzeroU64_wraps_max :
    nextNonzeroU64 (_root_.BitVec.allOnes 64) = 1#64 := rfl

theorem nextNonzeroU64_step_of_lt_max (v : _root_.BitVec 64) (h : v.toNat < 2 ^ 64 - 1) :
    (nextNonzeroU64 v).toNat = v.toNat + 1 := by
  unfold nextNonzeroU64
  have hne : v ≠ _root_.BitVec.allOnes 64 := fun heq => by
    have := congrArg _root_.BitVec.toNat heq; simp at this; omega
  have hbeq : (v == _root_.BitVec.allOnes 64) = false := beq_false_of_ne hne
  simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
  simp [_root_.BitVec.toNat_add, Nat.mod_eq_of_lt (show v.toNat + 1 < 2 ^ 64 by omega)]

theorem nextNonzeroU64_ne_self (v : _root_.BitVec 64) : nextNonzeroU64 v ≠ v := by
  intro heq
  by_cases h : v = _root_.BitVec.allOnes 64
  · subst h; exact absurd heq (by decide)
  · have hv := v.isLt
    have hne : v.toNat ≠ 2 ^ 64 - 1 := fun e => h (_root_.BitVec.eq_of_toNat_eq (by simpa using e))
    have hs := nextNonzeroU64_step_of_lt_max v (by omega)
    rw [heq] at hs; omega

theorem nextNonzeroU64_injective_nonzero {a b : _root_.BitVec 64}
    (ha : a ≠ 0#64) (hb : b ≠ 0#64) (heq : nextNonzeroU64 a = nextNonzeroU64 b) :
    a = b := by
  have ha0 : a.toNat ≠ 0 := fun e => ha (_root_.BitVec.eq_of_toNat_eq (by simpa using e))
  have hb0 : b.toNat ≠ 0 := fun e => hb (_root_.BitVec.eq_of_toNat_eq (by simpa using e))
  have hal := a.isLt; have hbl := b.isLt
  by_cases ham : a.toNat = 2 ^ 64 - 1 <;> by_cases hbm : b.toNat = 2 ^ 64 - 1
  · exact _root_.BitVec.eq_of_toNat_eq (by omega)
  · have ha1 : nextNonzeroU64 a = 1#64 := by
      have : a = _root_.BitVec.allOnes 64 := _root_.BitVec.eq_of_toNat_eq (by simpa using ham)
      rw [this]; rfl
    have hbs := nextNonzeroU64_step_of_lt_max b (by omega)
    rw [ha1] at heq
    have := congrArg _root_.BitVec.toNat heq; simp at this; omega
  · have hb1 : nextNonzeroU64 b = 1#64 := by
      have : b = _root_.BitVec.allOnes 64 := _root_.BitVec.eq_of_toNat_eq (by simpa using hbm)
      rw [this]; rfl
    have has := nextNonzeroU64_step_of_lt_max a (by omega)
    rw [hb1] at heq
    have := congrArg _root_.BitVec.toNat heq; simp at this; omega
  · have has := nextNonzeroU64_step_of_lt_max a (by omega)
    have hbs := nextNonzeroU64_step_of_lt_max b (by omega)
    have := congrArg _root_.BitVec.toNat heq
    exact _root_.BitVec.eq_of_toNat_eq (by omega)

theorem nextNonzeroU64_surjective_nonzero {y : _root_.BitVec 64} (hy : y ≠ 0#64) :
    ∃ x : _root_.BitVec 64, x ≠ 0#64 ∧ nextNonzeroU64 x = y := by
  have hy0 : y.toNat ≠ 0 := fun e => hy (_root_.BitVec.eq_of_toNat_eq (by simpa using e))
  have hyl := y.isLt
  by_cases hy1 : y.toNat = 1
  · refine ⟨_root_.BitVec.allOnes 64, by decide, ?_⟩
    exact _root_.BitVec.eq_of_toNat_eq (by simp [nextNonzeroU64, hy1])
  · refine ⟨_root_.BitVec.ofNat 64 (y.toNat - 1), ?_, ?_⟩
    · intro hz
      have := congrArg _root_.BitVec.toNat hz
      simp [_root_.BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show y.toNat - 1 < 2 ^ 64 by omega)] at this
      omega
    · apply _root_.BitVec.eq_of_toNat_eq
      have hxm : (_root_.BitVec.ofNat 64 (y.toNat - 1)).toNat = y.toNat - 1 := by
        simp [_root_.BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show y.toNat - 1 < 2 ^ 64 by omega)]
      rw [nextNonzeroU64_step_of_lt_max _ (by omega), hxm]
      omega

/-! ### Part 2: `TypeStore::put_with_id` (`crates/gndli-core/src/types.rs`) -/

/-- Abstract classification of a stored `TypeDef` into an opaque forward
    declaration or a finalized (non-`Opaque`) definition. -/
inductive TypeEntry where
  | opaqueDecl (name : Nat)
  | definedDecl (desc : Nat)
  deriving DecidableEq, Repr

/-- Functional model of `TypeStore` (`next_id` and `entries` map). -/
structure TypeStore where
  nextId : _root_.BitVec 64
  entries : _root_.BitVec 64 → Option TypeEntry

/-- Empty store (`TypeStore::new`): allocated IDs begin at `TypeId(1)`. -/
def TypeStore.empty : TypeStore :=
  { nextId := 1#64, entries := fun _ => none }

/-- Point update on the entry map. -/
def updateEntry (m : _root_.BitVec 64 → Option TypeEntry)
    (k : _root_.BitVec 64) (v : TypeEntry) : _root_.BitVec 64 → Option TypeEntry :=
  fun x => if x = k then some v else m x

/-- Exact model of `TypeStore::put_with_id` (assuming shape/ref/cycle checks pass). -/
def TypeStore.putWithId (s : TypeStore) (id : _root_.BitVec 64) (d : TypeEntry) :
    Option TypeStore :=
  let bump := if id.toNat ≥ s.nextId.toNat then nextNonzeroU64 id else s.nextId
  match s.entries id with
  | none => some { nextId := bump, entries := updateEntry s.entries id d }
  | some existing =>
    if existing == d then
      some s
    else
      match existing with
      | .opaqueDecl _ => some { nextId := bump, entries := updateEntry s.entries id d }
      | .definedDecl _ => none

theorem empty_nextId_nonzero : TypeStore.empty.nextId ≠ 0#64 := by decide

theorem putWithId_preserves_nextId_nonzero {s s' : TypeStore} {id : _root_.BitVec 64}
    {d : TypeEntry} (hnz : s.nextId ≠ 0#64) (h : s.putWithId id d = some s') :
    s'.nextId ≠ 0#64 := by
  unfold TypeStore.putWithId at h
  dsimp only at h
  have hbump : (if id.toNat ≥ s.nextId.toNat then nextNonzeroU64 id else s.nextId) ≠ 0#64 := by
    by_cases hge : id.toNat ≥ s.nextId.toNat
    · simp [hge, nextNonzeroU64_ne_zero id]
    · simp [hge, hnz]
  cases he : s.entries id with
  | none =>
    rw [he] at h; cases h; exact hbump
  | some existing =>
    rw [he] at h
    by_cases heq : existing == d
    · simp only [heq, ↓reduceIte, Option.some.injEq] at h; subst h; exact hnz
    · simp only [heq, Bool.false_eq_true, ↓reduceIte] at h
      cases existing with
      | opaqueDecl _ => cases h; exact hbump
      | definedDecl _ => cases h

theorem putWithId_nextId_mono {s s' : TypeStore} {id : _root_.BitVec 64} {d : TypeEntry}
    (hlt : id.toNat < 2 ^ 64 - 1) (h : s.putWithId id d = some s') :
    s.nextId.toNat ≤ s'.nextId.toNat := by
  unfold TypeStore.putWithId at h
  dsimp only at h
  have hbump : s.nextId.toNat ≤
      (if id.toNat ≥ s.nextId.toNat then nextNonzeroU64 id else s.nextId).toNat := by
    by_cases hge : id.toNat ≥ s.nextId.toNat
    · simp only [hge, ↓reduceIte]; rw [nextNonzeroU64_step_of_lt_max id hlt]; omega
    · simp only [hge, ↓reduceIte]; omega
  cases he : s.entries id with
  | none => rw [he] at h; cases h; exact hbump
  | some existing =>
    rw [he] at h
    by_cases heq : existing == d
    · simp only [heq, ↓reduceIte, Option.some.injEq] at h; subst h; exact Nat.le_refl _
    · simp only [heq, Bool.false_eq_true, ↓reduceIte] at h
      cases existing with
      | opaqueDecl _ => cases h; exact hbump
      | definedDecl _ => cases h

theorem putWithId_nextId_gt_inserted {s s' : TypeStore} {id : _root_.BitVec 64} {d : TypeEntry}
    (hlt : id.toNat < 2 ^ 64 - 1) (hfresh : s.entries id ≠ some d)
    (h : s.putWithId id d = some s') :
    id.toNat < s'.nextId.toNat := by
  unfold TypeStore.putWithId at h
  dsimp only at h
  have hbump : id.toNat <
      (if id.toNat ≥ s.nextId.toNat then nextNonzeroU64 id else s.nextId).toNat := by
    by_cases hge : id.toNat ≥ s.nextId.toNat
    · simp only [hge, ↓reduceIte]; rw [nextNonzeroU64_step_of_lt_max id hlt]; omega
    · simp only [hge, ↓reduceIte]; omega
  cases he : s.entries id with
  | none => rw [he] at h; cases h; exact hbump
  | some existing =>
    rw [he] at h
    by_cases heq : existing == d
    · simp only [beq_iff_eq] at heq; subst heq; exact absurd he hfresh
    · simp only [heq, Bool.false_eq_true, ↓reduceIte] at h
      cases existing with
      | opaqueDecl _ => cases h; exact hbump
      | definedDecl _ => cases h

theorem putWithId_same_idemp {s : TypeStore} {id : _root_.BitVec 64} {d : TypeEntry}
    (he : s.entries id = some d) : s.putWithId id d = some s := by
  simp [TypeStore.putWithId, he]

theorem putWithId_defined_rejects_overwrite {s : TypeStore} {id : _root_.BitVec 64}
    {desc : Nat} {d : TypeEntry}
    (he : s.entries id = some (.definedDecl desc)) (hne : d ≠ .definedDecl desc) :
    s.putWithId id d = none := by
  simp [TypeStore.putWithId, he, Ne.symm hne]

theorem putWithId_other_unchanged {s s' : TypeStore} {id k : _root_.BitVec 64}
    {d : TypeEntry} (hne : k ≠ id) (h : s.putWithId id d = some s') :
    s'.entries k = s.entries k := by
  unfold TypeStore.putWithId at h
  dsimp only at h
  cases he : s.entries id with
  | none => rw [he] at h; cases h; simp [updateEntry, hne]
  | some existing =>
    rw [he] at h
    by_cases heq : existing == d
    · simp only [heq, ↓reduceIte, Option.some.injEq] at h; subst h; rfl
    · simp only [heq, Bool.false_eq_true, ↓reduceIte] at h
      cases existing with
      | opaqueDecl _ => cases h; simp [updateEntry, hne]
      | definedDecl _ => cases h

theorem putWithId_defined_preserved {s s' : TypeStore} {id k : _root_.BitVec 64}
    {desc : Nat} {d : TypeEntry}
    (he : s.entries k = some (.definedDecl desc)) (h : s.putWithId id d = some s') :
    s'.entries k = some (.definedDecl desc) := by
  by_cases hki : k = id
  · subst hki
    by_cases hd : d = .definedDecl desc
    · subst hd
      rw [putWithId_same_idemp he] at h
      cases h; exact he
    · rw [putWithId_defined_rejects_overwrite he hd] at h
      cases h
  · rw [putWithId_other_unchanged hki h, he]

theorem putWithId_opaque_finalizable {s : TypeStore} {id : _root_.BitVec 64}
    {name : Nat} (he : s.entries id = some (.opaqueDecl name)) (d : TypeEntry) :
    ∃ s', s.putWithId id d = some s' ∧ s'.entries id = some d := by
  unfold TypeStore.putWithId
  rw [he]
  dsimp only
  by_cases hd : TypeEntry.opaqueDecl name = d
  · subst hd; exact ⟨s, by simp, he⟩
  · exact ⟨{ nextId := if id.toNat ≥ s.nextId.toNat then nextNonzeroU64 id else s.nextId
             entries := updateEntry s.entries id d },
      by simp [beq_iff_eq, hd], by simp [updateEntry]⟩

theorem putWithId_trace_preserves_defined :
    ∀ (ops : List (_root_.BitVec 64 × TypeEntry)) {s s' : TypeStore}
      {k : _root_.BitVec 64} {desc : Nat},
      s.entries k = some (.definedDecl desc) →
      ops.foldlM (fun st op => st.putWithId op.1 op.2) s = some s' →
      s'.entries k = some (.definedDecl desc)
  | [], _, _, _, _, he, h => by
    simp [List.foldlM, pure] at h; cases h; exact he
  | op :: rest, s, s', k, desc, he, h => by
    simp [List.foldlM, bind, Option.bind] at h
    cases hp : s.putWithId op.1 op.2 with
    | none => simp [hp] at h
    | some mid =>
      rw [hp] at h
      exact putWithId_trace_preserves_defined rest (putWithId_defined_preserved he hp) h

/-! ### Part 3: `merge_type_uids` two-pass invariant (`vcs/merge.rs`) -/

/-- Point update on a numeric-keyed `TypeId -> UID` map. -/
def updateUid (m : Nat → Option Nat) (k u : Nat) : Nat → Option Nat :=
  fun x => if x = k then some u else m x

/-- Point insertion on a `UID` membership predicate. -/
def insertUid (s : Nat → Bool) (u : Nat) : Nat → Bool :=
  fun x => if x = u then true else s x

/-- Injectivity of a partial `TypeId -> UID` map (bijection onto its image). -/
def InjectiveMap (m : Nat → Option Nat) : Prop :=
  ∀ k1 k2 u, m k1 = some u → m k2 = some u → k1 = k2

/-- Upper bound on all occupied keys in `m`. -/
def MapBound (m : Nat → Option Nat) (hi : Nat) : Prop :=
  ∀ k u, m k = some u → k ≤ hi

/-- Intermediate state of `vcs::merge::merge_type_uids`. -/
structure MergeState where
  merged : Nat → Option Nat
  maxId : Nat
  seenUids : Nat → Bool
  colliding : List Nat

/-- Loop invariant linking `merged`, `maxId`, `seenUids`, and `colliding`. -/
structure MergeWf (st : MergeState) : Prop where
  bound : MapBound st.merged st.maxId
  inj : InjectiveMap st.merged
  seenSound : ∀ k u, st.merged k = some u → st.seenUids u = true
  seenComplete : ∀ u, st.seenUids u = true → (∃ k, st.merged k = some u) ∨ u ∈ st.colliding
  collNodup : st.colliding.Nodup
  collInSeen : ∀ u, u ∈ st.colliding → st.seenUids u = true
  collDisjoint : ∀ u, u ∈ st.colliding → ∀ k, st.merged k ≠ some u
  nonzeroKeys : ∀ k u, st.merged k = some u → k ≠ 0

/-- Pass 1 step: skip already-seen UIDs and base-deleted `(k, uid)` pairs; place
    non-colliding keys directly into `merged`, queue colliding UIDs for Pass 2. -/
def pass1Step (bm : Nat → Option Nat) (st : MergeState) (entry : Nat × Nat) : MergeState :=
  let (k, uid) := entry
  if st.seenUids uid || (bm k == some uid) then
    st
  else
    match st.merged k with
    | none =>
      { merged := updateUid st.merged k uid
        maxId := max st.maxId k
        seenUids := insertUid st.seenUids uid
        colliding := st.colliding }
    | some _ =>
      { merged := st.merged
        maxId := st.maxId
        seenUids := insertUid st.seenUids uid
        colliding := st.colliding ++ [uid] }

def pass1 (bm : Nat → Option Nat) (st : MergeState) (entries : List (Nat × Nat)) : MergeState :=
  entries.foldl (pass1Step bm) st

/-- Pass 2 step: allocate the fresh monotonic key `maxId + 1` for a colliding UID. -/
def pass2Step (st : MergeState) (uid : Nat) : MergeState :=
  let k := st.maxId + 1
  { merged := updateUid st.merged k uid
    maxId := k
    seenUids := st.seenUids
    colliding := st.colliding }

def pass2Loop (st : MergeState) (todo : List Nat) : MergeState :=
  todo.foldl pass2Step st

def mergeTypeUids (bm : Nat → Option Nat) (init : MergeState)
    (rEntries : List (Nat × Nat)) : MergeState :=
  let after1 := pass1 bm init rEntries
  pass2Loop after1 after1.colliding

theorem pass1Step_preserves_existing (bm : Nat → Option Nat) (st : MergeState)
    (e : Nat × Nat) {k u : Nat} (h : st.merged k = some u) :
    (pass1Step bm st e).merged k = some u := by
  rcases e with ⟨ek, euid⟩
  unfold pass1Step
  by_cases hskip : (st.seenUids euid || (bm ek == some euid)) = true
  · simp [hskip, h]
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
    cases hm : st.merged ek with
    | none =>
      dsimp only [updateUid]
      have hne : k ≠ ek := fun heq => by subst heq; rw [hm] at h; cases h
      simp [hne, h]
    | some _ => exact h

theorem pass1_preserves_existing (bm : Nat → Option Nat) (es : List (Nat × Nat))
    (st : MergeState) {k u : Nat} (h : st.merged k = some u) :
    (pass1 bm st es).merged k = some u := by
  induction es generalizing st with
  | nil => exact h
  | cons e rest ih => exact ih _ (pass1Step_preserves_existing bm st e h)

theorem pass1Step_preserves_seen (bm : Nat → Option Nat) (st : MergeState)
    (e : Nat × Nat) {u : Nat} (h : st.seenUids u = true) :
    (pass1Step bm st e).seenUids u = true := by
  rcases e with ⟨ek, euid⟩
  unfold pass1Step
  by_cases hskip : (st.seenUids euid || (bm ek == some euid)) = true
  · simp [hskip, h]
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
    cases st.merged ek <;> simp [insertUid, h]

theorem pass1Step_preserves_colliding (bm : Nat → Option Nat) (st : MergeState)
    (e : Nat × Nat) {u : Nat} (h : u ∈ st.colliding) :
    u ∈ (pass1Step bm st e).colliding := by
  rcases e with ⟨ek, euid⟩
  unfold pass1Step
  by_cases hskip : (st.seenUids euid || (bm ek == some euid)) = true
  · simp [hskip, h]
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
    cases st.merged ek
    · exact h
    · exact List.mem_append_left [euid] h

theorem pass1Step_preserves_wf (bm : Nat → Option Nat) (st : MergeState)
    (e : Nat × Nat) (hek_nz : e.1 ≠ 0) (hwf : MergeWf st) :
    MergeWf (pass1Step bm st e) := by
  rcases e with ⟨ek, euid⟩
  dsimp only at hek_nz
  unfold pass1Step; dsimp only
  by_cases hskip : (st.seenUids euid || (bm ek == some euid)) = true
  · simp [hskip, hwf]
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
    simp only [Bool.or_eq_true, beq_iff_eq, not_or, Bool.not_eq_true] at hskip
    rcases hskip with ⟨hunseen, _⟩
    have hnot_merged : ∀ k, st.merged k ≠ some euid := fun k hk => by
      have := hwf.seenSound k euid hk; rw [hunseen] at this; cases this
    have hnot_coll : euid ∉ st.colliding := fun hc => by
      have := hwf.collInSeen euid hc; rw [hunseen] at this; cases this
    cases hm : st.merged ek with
    | none =>
      refine ⟨?_, ?_, ?_, ?_, hwf.collNodup, ?_, ?_, ?_⟩
      · intro k u hk
        dsimp only [updateUid] at hk ⊢
        by_cases hke : k = ek
        · subst hke; omega
        · simp only [hke, ↓reduceIte] at hk; have := hwf.bound k u hk; omega
      · intro k1 k2 u h1 h2
        dsimp only [updateUid] at h1 h2
        by_cases h1e : k1 = ek <;> by_cases h2e : k2 = ek
        · exact h1e.trans h2e.symm
        · simp only [h1e, h2e, ↓reduceIte, Option.some.injEq] at h1 h2
          subst h1; exact absurd h2 (hnot_merged k2)
        · simp only [h1e, h2e, ↓reduceIte, Option.some.injEq] at h1 h2
          subst h2; exact absurd h1 (hnot_merged k1)
        · simp only [h1e, h2e, ↓reduceIte] at h1 h2
          exact hwf.inj k1 k2 u h1 h2
      · intro k u hk
        dsimp only [updateUid] at hk ⊢
        by_cases hke : k = ek
        · simp only [hke, ↓reduceIte, Option.some.injEq] at hk; subst hk; simp [insertUid]
        · simp only [hke, ↓reduceIte] at hk; simp [insertUid, hwf.seenSound k u hk]
      · intro u hu
        dsimp only [insertUid] at hu ⊢
        by_cases hue : u = euid
        · subst hue; exact Or.inl ⟨ek, by simp [updateUid]⟩
        · simp only [hue, ↓reduceIte] at hu
          cases hwf.seenComplete u hu with
          | inl hex =>
            rcases hex with ⟨k, hk⟩
            have hne : k ≠ ek := fun h => by subst h; rw [hm] at hk; cases hk
            exact Or.inl ⟨k, by simp [updateUid, hne, hk]⟩
          | inr hc => exact Or.inr hc
      · intro u hu; simp [insertUid, hwf.collInSeen u hu]
      · intro u hu k hk
        dsimp only [updateUid] at hk
        by_cases hke : k = ek
        · simp only [hke, ↓reduceIte, Option.some.injEq] at hk; subst hk; exact hnot_coll hu
        · simp only [hke, ↓reduceIte] at hk; exact hwf.collDisjoint u hu k hk
      · intro k u hk
        dsimp only [updateUid] at hk
        by_cases hke : k = ek
        · subst hke; exact hek_nz
        · simp only [hke, ↓reduceIte] at hk; exact hwf.nonzeroKeys k u hk
    | some _ =>
      refine ⟨hwf.bound, hwf.inj, ?_, ?_, ?_, ?_, ?_, hwf.nonzeroKeys⟩
      · intro k u hk; simp [insertUid, hwf.seenSound k u hk]
      · intro u hu
        dsimp only [insertUid] at hu ⊢
        by_cases hue : u = euid
        · subst hue; exact Or.inr (List.mem_append_right _ (List.mem_singleton_self _))
        · simp only [hue, ↓reduceIte] at hu
          cases hwf.seenComplete u hu with
          | inl hex => exact Or.inl hex
          | inr hc => exact Or.inr (List.mem_append_left _ hc)
      · rw [List.nodup_append]
        refine ⟨hwf.collNodup, by simp, ?_⟩
        intro a ha b hb hab
        simp only [List.mem_singleton] at hb
        subst hb; subst hab
        exact hnot_coll ha
      · intro u hu
        simp only [List.mem_append, List.mem_singleton] at hu
        cases hu with
        | inl hc => simp [insertUid, hwf.collInSeen u hc]
        | inr heq => subst heq; simp [insertUid]
      · intro u hu k hk
        simp only [List.mem_append, List.mem_singleton] at hu
        cases hu with
        | inl hc => exact hwf.collDisjoint u hc k hk
        | inr heq => subst heq; exact hnot_merged k hk

theorem pass1_preserves_wf (bm : Nat → Option Nat) (es : List (Nat × Nat))
    (hnz : ∀ e ∈ es, e.1 ≠ 0) (st : MergeState) (hwf : MergeWf st) :
    MergeWf (pass1 bm st es) := by
  induction es generalizing st with
  | nil => exact hwf
  | cons e rest ih =>
    exact ih (fun x hx => hnz x (List.mem_cons_of_mem e hx)) _
      (pass1Step_preserves_wf bm st e (hnz e (List.mem_cons_self ..)) hwf)

theorem pass1Step_maxId_mono (bm : Nat → Option Nat) (st : MergeState) (e : Nat × Nat) :
    st.maxId ≤ (pass1Step bm st e).maxId := by
  rcases e with ⟨ek, euid⟩
  unfold pass1Step; dsimp only
  by_cases hskip : (st.seenUids euid || (bm ek == some euid)) = true
  · simp [hskip]
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
    cases st.merged ek <;> dsimp only <;> omega

theorem pass1_maxId_mono (bm : Nat → Option Nat) (es : List (Nat × Nat)) (st : MergeState) :
    st.maxId ≤ (pass1 bm st es).maxId := by
  induction es generalizing st with
  | nil => exact Nat.le_refl _
  | cons e rest ih => exact Nat.le_trans (pass1Step_maxId_mono bm st e) (ih _)

theorem pass2Step_preserves_existing (st : MergeState) (uid : Nat)
    (hb : MapBound st.merged st.maxId) {k u : Nat} (h : st.merged k = some u) :
    (pass2Step st uid).merged k = some u := by
  unfold pass2Step updateUid
  have hle := hb k u h
  simp [show k ≠ st.maxId + 1 by omega, h]

theorem pass2Step_fresh_vacant (st : MergeState) (hb : MapBound st.merged st.maxId) :
    st.merged (st.maxId + 1) = none := by
  cases hm : st.merged (st.maxId + 1) with
  | none => rfl
  | some u => have := hb _ u hm; omega

theorem pass2Loop_preserves_existing (todo : List Nat) (st : MergeState)
    (hb : MapBound st.merged st.maxId) {k u : Nat} (h : st.merged k = some u) :
    (pass2Loop st todo).merged k = some u := by
  induction todo generalizing st with
  | nil => exact h
  | cons uid rest ih =>
    have hb' : MapBound (pass2Step st uid).merged (pass2Step st uid).maxId := by
      intro x v hx
      unfold pass2Step updateUid at hx ⊢
      dsimp only at hx ⊢
      by_cases hxe : x = st.maxId + 1
      · omega
      · simp only [hxe, ↓reduceIte] at hx; have := hb x v hx; omega
    exact ih _ hb' (pass2Step_preserves_existing st uid hb h)

theorem pass2Loop_maxId_mono (todo : List Nat) (st : MergeState) :
    st.maxId ≤ (pass2Loop st todo).maxId := by
  induction todo generalizing st with
  | nil => exact Nat.le_refl _
  | cons uid rest ih =>
    exact Nat.le_trans (by simp [pass2Step]) (ih _)

theorem pass2Loop_preserves_invariants (todo : List Nat) (st : MergeState)
    (hb : MapBound st.merged st.maxId)
    (hinj : InjectiveMap st.merged)
    (hnz : ∀ k u, st.merged k = some u → k ≠ 0)
    (hnodup : todo.Nodup)
    (hdisj : ∀ u ∈ todo, ∀ k, st.merged k ≠ some u) :
    MapBound (pass2Loop st todo).merged (pass2Loop st todo).maxId ∧
    InjectiveMap (pass2Loop st todo).merged ∧
    (∀ k u, (pass2Loop st todo).merged k = some u → k ≠ 0) ∧
    (∀ u ∈ todo, ∃ k, st.maxId < k ∧ (pass2Loop st todo).merged k = some u) ∧
    (∀ k u, (pass2Loop st todo).merged k = some u →
      st.merged k = some u ∨ u ∈ todo) := by
  induction todo generalizing st with
  | nil =>
    exact ⟨hb, hinj, hnz, (fun _ h => by cases h), (fun _ _ h => Or.inl h)⟩
  | cons uid rest ih =>
    rw [List.nodup_cons] at hnodup
    rcases hnodup with ⟨huid_notin, hrest_nodup⟩
    have huid_disj : ∀ k, st.merged k ≠ some uid := hdisj uid (List.mem_cons_self ..)
    have hb' : MapBound (pass2Step st uid).merged (pass2Step st uid).maxId := by
      intro x v hx
      unfold pass2Step updateUid at hx ⊢; dsimp only at hx ⊢
      by_cases hxe : x = st.maxId + 1
      · omega
      · simp only [hxe, ↓reduceIte] at hx; have := hb x v hx; omega
    have hinj' : InjectiveMap (pass2Step st uid).merged := by
      intro k1 k2 v h1 h2
      unfold pass2Step updateUid at h1 h2; dsimp only at h1 h2
      by_cases h1e : k1 = st.maxId + 1 <;> by_cases h2e : k2 = st.maxId + 1
      · exact h1e.trans h2e.symm
      · simp only [h1e, h2e, ↓reduceIte, Option.some.injEq] at h1 h2
        subst h1; exact absurd h2 (huid_disj k2)
      · simp only [h1e, h2e, ↓reduceIte, Option.some.injEq] at h1 h2
        subst h2; exact absurd h1 (huid_disj k1)
      · simp only [h1e, h2e, ↓reduceIte] at h1 h2
        exact hinj k1 k2 v h1 h2
    have hnz' : ∀ k v, (pass2Step st uid).merged k = some v → k ≠ 0 := by
      intro k v hk
      unfold pass2Step updateUid at hk; dsimp only at hk
      by_cases hke : k = st.maxId + 1
      · omega
      · simp only [hke, ↓reduceIte] at hk; exact hnz k v hk
    have hdisj' : ∀ v ∈ rest, ∀ k, (pass2Step st uid).merged k ≠ some v := by
      intro v hv k hk
      unfold pass2Step updateUid at hk; dsimp only at hk
      by_cases hke : k = st.maxId + 1
      · simp only [hke, ↓reduceIte, Option.some.injEq] at hk; subst hk; exact huid_notin hv
      · simp only [hke, ↓reduceIte] at hk; exact hdisj v (List.mem_cons_of_mem uid hv) k hk
    rcases ih (pass2Step st uid) hb' hinj' hnz' hrest_nodup hdisj' with
      ⟨hb_f, hinj_f, hnz_f, hplaced, hsrc⟩
    refine ⟨hb_f, hinj_f, hnz_f, ?_, ?_⟩
    · intro v hv
      cases hv with
      | head =>
        refine ⟨st.maxId + 1, by omega, ?_⟩
        exact pass2Loop_preserves_existing rest (pass2Step st uid) hb' (by simp [pass2Step, updateUid])
      | tail _ hvr =>
        rcases hplaced v hvr with ⟨k, hgt, hk⟩
        exact ⟨k, by dsimp [pass2Step] at hgt; omega, hk⟩
    · intro k v hk
      cases hsrc k v hk with
      | inl hst' =>
        unfold pass2Step updateUid at hst'; dsimp only at hst'
        by_cases hke : k = st.maxId + 1
        · simp only [hke, ↓reduceIte, Option.some.injEq] at hst'
          subst hst'; exact Or.inr (List.mem_cons_self ..)
        · simp only [hke, ↓reduceIte] at hst'; exact Or.inl hst'
      | inr hvr => exact Or.inr (List.mem_cons_of_mem uid hvr)

/-- Every left-hand `(k, u)` mapping survives `merge_type_uids` at its exact key `k`. -/
theorem mergeTypeUids_preserves_left (bm : Nat → Option Nat) (init : MergeState)
    (es : List (Nat × Nat)) (hnz : ∀ e ∈ es, e.1 ≠ 0) (hwf : MergeWf init)
    {k u : Nat} (hl : init.merged k = some u) :
    (mergeTypeUids bm init es).merged k = some u := by
  have hwf1 := pass1_preserves_wf bm es hnz init hwf
  have h1 := pass1_preserves_existing bm es init hl
  exact pass2Loop_preserves_existing _ _ hwf1.bound h1

/-- Non-colliding key preservation: if `(k, uid)` is a fresh right-hand entry
    (not already in `seenUids`, not deleted from base `bm`, and `k` is vacant
    and not claimed by an earlier right-hand entry), `merge_type_uids` places it
    at its exact original key `k` even when colliding entries exist before or after it. -/
theorem mergeTypeUids_preserves_noncolliding (bm : Nat → Option Nat) (init : MergeState)
    (pre post : List (Nat × Nat)) {k uid : Nat}
    (hnz : ∀ e ∈ pre ++ (k, uid) :: post, e.1 ≠ 0)
    (hwf : MergeWf init)
    (hvac : init.merged k = none)
    (hunseen : init.seenUids uid = false)
    (hnotdel : bm k ≠ some uid)
    (hno_pre_k : ∀ e ∈ pre, e.1 ≠ k)
    (hno_pre_u : ∀ e ∈ pre, e.2 ≠ uid) :
    (mergeTypeUids bm init (pre ++ (k, uid) :: post)).merged k = some uid := by
    have hpre_keep : ∀ (ps : List (Nat × Nat)) (st : MergeState),
        st.merged k = none → st.seenUids uid = false →
        (∀ e ∈ ps, e.1 ≠ k) → (∀ e ∈ ps, e.2 ≠ uid) →
        (pass1 bm st ps).merged k = none ∧ (pass1 bm st ps).seenUids uid = false := by
      intro ps
      induction ps with
      | nil => intro st h1 h2 _ _; exact ⟨h1, h2⟩
      | cons e rest ih =>
        intro st h1 h2 hpk hpu
        have hek : e.1 ≠ k := hpk e (List.mem_cons_self ..)
        have heu : e.2 ≠ uid := hpu e (List.mem_cons_self ..)
        apply ih _ _ _ (fun x hx => hpk x (List.mem_cons_of_mem e hx))
          (fun x hx => hpu x (List.mem_cons_of_mem e hx))
        · rcases e with ⟨ek, eu⟩; dsimp only at hek heu
          unfold pass1Step; dsimp only
          by_cases hskip : (st.seenUids eu || (bm ek == some eu)) = true
          · simp [hskip, h1]
          · simp only [hskip, Bool.false_eq_true, ↓reduceIte]; cases st.merged ek <;> simp [updateUid, Ne.symm hek, h1]
        · rcases e with ⟨ek, eu⟩; dsimp only at hek heu
          unfold pass1Step; dsimp only
          by_cases hskip : (st.seenUids eu || (bm ek == some eu)) = true
          · simp [hskip, h2]
          · simp only [hskip, Bool.false_eq_true, ↓reduceIte]; cases st.merged ek <;> simp [insertUid, Ne.symm heu, h2]
    have hwf1 := pass1_preserves_wf bm (pre ++ (k, uid) :: post) hnz init hwf
    unfold mergeTypeUids
    apply pass2Loop_preserves_existing _ _ hwf1.bound
    have hstep : (pass1Step bm (pass1 bm init pre) (k, uid)).merged k = some uid := by
      rcases hpre_keep pre init hvac hunseen hno_pre_k hno_pre_u with ⟨hk_pre, hu_pre⟩
      unfold pass1Step; dsimp only
      simp only [hu_pre, Bool.false_or, beq_iff_eq, hnotdel, ↓reduceIte, hk_pre]
      simp [updateUid]
    have hsplit : pass1 bm init (pre ++ (k, uid) :: post) =
        pass1 bm (pass1Step bm (pass1 bm init pre) (k, uid)) post := by
      simp [pass1, List.foldl_append, List.foldl_cons]
    rw [hsplit]
    exact pass1_preserves_existing bm post _ hstep

/-- `merge_type_uids` produces a strictly injective `TypeId -> UID` map (bijection
    onto its image UID set) with exclusively non-zero keys. -/
theorem mergeTypeUids_injective_and_nonzero (bm : Nat → Option Nat) (init : MergeState)
    (es : List (Nat × Nat)) (hnz : ∀ e ∈ es, e.1 ≠ 0) (hwf : MergeWf init) :
    InjectiveMap (mergeTypeUids bm init es).merged ∧
    (∀ k u, (mergeTypeUids bm init es).merged k = some u → k ≠ 0) := by
  have hwf1 := pass1_preserves_wf bm es hnz init hwf
  have h2 := pass2Loop_preserves_invariants _ _ hwf1.bound hwf1.inj hwf1.nonzeroKeys
    hwf1.collNodup hwf1.collDisjoint
  exact ⟨h2.2.1, h2.2.2.1⟩

/-- Every colliding right-hand UID queued in Pass 1 receives a fresh monotonic
    key strictly above Pass 1's `maxId`. -/
theorem mergeTypeUids_places_all_colliding (bm : Nat → Option Nat) (init : MergeState)
    (es : List (Nat × Nat)) (hnz : ∀ e ∈ es, e.1 ≠ 0) (hwf : MergeWf init) :
    let after1 := pass1 bm init es
    ∀ u ∈ after1.colliding, ∃ k, after1.maxId < k ∧
      (mergeTypeUids bm init es).merged k = some u := by
  intro after1
  have hwf1 : MergeWf after1 := pass1_preserves_wf bm es hnz init hwf
  exact (pass2Loop_preserves_invariants _ _ hwf1.bound hwf1.inj hwf1.nonzeroKeys
    hwf1.collNodup hwf1.collDisjoint).2.2.2.1

/-- `merge_type_uids` monotonicity of `maxId` across both passes. -/
theorem mergeTypeUids_maxId_mono (bm : Nat → Option Nat) (init : MergeState)
    (es : List (Nat × Nat)) :
    init.maxId ≤ (mergeTypeUids bm init es).maxId := by
  unfold mergeTypeUids
  exact Nat.le_trans (pass1_maxId_mono bm es init) (pass2Loop_maxId_mono _ _)

/-- Base-deleted right-hand entries `(k, uid)` with `bm k = some uid` are never
    resurrected when `uid` was absent from `init` and no other right-hand entry
    carries `uid` with `bm k' ≠ some uid`. -/
theorem mergeTypeUids_skips_base_deleted (bm : Nat → Option Nat) (init : MergeState)
    (es : List (Nat × Nat)) (hnz : ∀ e ∈ es, e.1 ≠ 0) (hwf : MergeWf init)
    {uid : Nat} (hunseen : init.seenUids uid = false)
    (hall : ∀ e ∈ es, e.2 = uid → bm e.1 = some uid) :
    ∀ k, (mergeTypeUids bm init es).merged k ≠ some uid := by
  have hpass1_unseen : ∀ (ps : List (Nat × Nat)) (st : MergeState),
      st.seenUids uid = false →
      (∀ e ∈ ps, e.2 = uid → bm e.1 = some uid) →
      (pass1 bm st ps).seenUids uid = false := by
    intro ps
    induction ps with
    | nil => intro st hs _; exact hs
    | cons e rest ih =>
      intro st hs ha
      apply ih _ _ (fun x hx => ha x (List.mem_cons_of_mem e hx))
      rcases e with ⟨ek, eu⟩
      unfold pass1Step
      by_cases hskip : (st.seenUids eu || (bm ek == some eu)) = true
      · simp [hskip, hs]
      · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
        simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hskip
        have hne : eu ≠ uid := fun heq => hskip.2 (heq ▸ ha (ek, eu) (List.mem_cons_self ..) heq)
        cases st.merged ek <;> simp [insertUid, Ne.symm hne, hs]
  have hwf1 := pass1_preserves_wf bm es hnz init hwf
  have hu1 := hpass1_unseen es init hunseen hall
  have hnot_m1 : ∀ k, (pass1 bm init es).merged k ≠ some uid := fun k hk => by
    have := hwf1.seenSound k uid hk; rw [hu1] at this; cases this
  have hnot_c1 : uid ∉ (pass1 bm init es).colliding := fun hc => by
    have := hwf1.collInSeen uid hc; rw [hu1] at this; cases this
  have hsrc := (pass2Loop_preserves_invariants _ _ hwf1.bound hwf1.inj hwf1.nonzeroKeys
    hwf1.collNodup hwf1.collDisjoint).2.2.2.2
  intro k hk
  cases hsrc k uid hk with
  | inl hm1 => exact hnot_m1 k hm1
  | inr hc1 => exact hnot_c1 hc1

/-- `merge_type_uids` bijection completeness on surviving right-hand UIDs:
    every right-hand entry `(k, uid)` not deleted from base is present in the
    merged map at some unique key. -/
theorem mergeTypeUids_contains_fresh_right (bm : Nat → Option Nat) (init : MergeState)
    (es : List (Nat × Nat)) (hnz : ∀ e ∈ es, e.1 ≠ 0) (hwf : MergeWf init)
    {k uid : Nat} (hmem : (k, uid) ∈ es) (hnotdel : bm k ≠ some uid) :
    ∃ k', (mergeTypeUids bm init es).merged k' = some uid ∧
      ∀ k2, (mergeTypeUids bm init es).merged k2 = some uid → k2 = k' := by
  have hseen1 : ∀ (ps : List (Nat × Nat)) (st : MergeState),
      (k, uid) ∈ ps → (pass1 bm st ps).seenUids uid = true := by
    intro ps
    induction ps with
    | nil => intro _ hm; cases hm
    | cons e rest ih =>
      intro st hm
      cases hm with
      | head =>
        have hstep : (pass1Step bm st (k, uid)).seenUids uid = true := by
          unfold pass1Step
          by_cases hskip : (st.seenUids uid || (bm k == some uid)) = true
          · simp only [hskip, ↓reduceIte]
            simp only [Bool.or_eq_true, beq_iff_eq] at hskip
            exact hskip.resolve_right hnotdel
          · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
            cases st.merged k <;> simp [insertUid]
        have hmono : ∀ (rs : List (Nat × Nat)) (s : MergeState),
            s.seenUids uid = true → (pass1 bm s rs).seenUids uid = true := by
          intro rs; induction rs with
          | nil => intro s hs; exact hs
          | cons r rr ihr => intro s hs; exact ihr _ (pass1Step_preserves_seen bm s r hs)
        exact hmono rest _ hstep
      | tail _ ht => exact ih _ ht
  have hwf1 := pass1_preserves_wf bm es hnz init hwf
  have hinj := (mergeTypeUids_injective_and_nonzero bm init es hnz hwf).1
  have hpl := mergeTypeUids_places_all_colliding bm init es hnz hwf
  have hex : ∃ k', (mergeTypeUids bm init es).merged k' = some uid := by
    cases hwf1.seenComplete uid (hseen1 es init hmem) with
    | inl hm =>
      rcases hm with ⟨k', hk'⟩
      exact ⟨k', pass2Loop_preserves_existing _ _ hwf1.bound hk'⟩
    | inr hc =>
      rcases hpl uid hc with ⟨k', _, hk'⟩
      exact ⟨k', hk'⟩
  rcases hex with ⟨k', hk'⟩
  exact ⟨k', hk', fun k2 hk2 => hinj k2 k' uid hk2 hk'⟩

end Gondeli.TypeStore
