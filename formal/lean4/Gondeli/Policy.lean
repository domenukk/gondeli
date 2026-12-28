-- SPDX-License-Identifier: MIT OR Apache-2.0
/-!
# Gondeli Policy Semilattice & Monotonic Merge Proofs

Mechanizes the exact semantics of `DecompilePolicy` and `AnalysisPolicy` from
`crates/gndli-core/src/policy.rs`:

- Bounded join-semilattice and lattice absorption laws (`Allowed < Forbidden`,
  `true < false`, so `join` always moves toward stricter restrictions).
- Exact correspondence between `join` and the fallible monotonic `merge`
  operation (`merge p q` returns `none` on any attempt to relax an active
  restriction, and `some (join p q)` when `p ≤ q`).
- Soundness of `check_decompile`, `check_ir_output`, and `check_disasm` across
  arbitrary finite merge chains.
-/

namespace Gondeli.Policy

/-- Whether high-level source decompilation is permitted or forbidden. -/
inductive DecompilePolicy where
  | allowed
  | forbidden
  deriving DecidableEq, Repr, Inhabited

namespace DecompilePolicy

/-- Return `true` when decompilation is permitted. -/
def isAllowed : DecompilePolicy → Bool
  | .allowed => true
  | .forbidden => false

/-- Return `true` when decompilation is forbidden. -/
def isForbidden : DecompilePolicy → Bool
  | .allowed => false
  | .forbidden => true

/-- Restriction preorder (`q` is at least as restrictive as `p`). -/
def le (p q : DecompilePolicy) : Prop :=
  match p, q with
  | .allowed, _ => True
  | .forbidden, .forbidden => True
  | .forbidden, .allowed => False

/-- Least upper bound (most restrictive of two policies). -/
def join (p q : DecompilePolicy) : DecompilePolicy :=
  match p, q with
  | .forbidden, _ => .forbidden
  | _, .forbidden => .forbidden
  | .allowed, .allowed => .allowed

/-- Greatest lower bound (least restrictive of two policies). -/
def meet (p q : DecompilePolicy) : DecompilePolicy :=
  match p, q with
  | .allowed, _ => .allowed
  | _, .allowed => .allowed
  | .forbidden, .forbidden => .forbidden

/-- Monotonic merge matching `DecompilePolicy::merge`: rejects downgrades from
    `forbidden` to `allowed` by returning `none`. -/
def merge (p next : DecompilePolicy) : Option DecompilePolicy :=
  match p, next with
  | .forbidden, .allowed => none
  | .forbidden, .forbidden => some .forbidden
  | .allowed, .forbidden => some .forbidden
  | .allowed, .allowed => some .allowed

/-- Policy enforcement check matching `DecompilePolicy::check`. -/
def check (p : DecompilePolicy) : Bool :=
  !p.isForbidden

/-- Apply `merge` sequentially across a list of policy updates. -/
def mergeChain (init : DecompilePolicy) (updates : List DecompilePolicy) :
    Option DecompilePolicy :=
  updates.foldlM merge init

theorem join_comm (p q : DecompilePolicy) : p.join q = q.join p := by
  cases p <;> cases q <;> rfl

theorem join_assoc (p q r : DecompilePolicy) :
    (p.join q).join r = p.join (q.join r) := by
  cases p <;> cases q <;> cases r <;> rfl

theorem join_idem (p : DecompilePolicy) : p.join p = p := by
  cases p <;> rfl

theorem join_allowed_left (p : DecompilePolicy) : DecompilePolicy.allowed.join p = p := by
  cases p <;> rfl

theorem join_allowed_right (p : DecompilePolicy) : p.join .allowed = p := by
  cases p <;> rfl

theorem join_forbidden_left (p : DecompilePolicy) :
    DecompilePolicy.forbidden.join p = .forbidden := by
  cases p <;> rfl

theorem join_forbidden_right (p : DecompilePolicy) :
    p.join .forbidden = .forbidden := by
  cases p <;> rfl

theorem join_absorb_meet (p q : DecompilePolicy) : p.join (p.meet q) = p := by
  cases p <;> cases q <;> rfl

theorem meet_absorb_join (p q : DecompilePolicy) : p.meet (p.join q) = p := by
  cases p <;> cases q <;> rfl

theorem le_iff_join (p q : DecompilePolicy) : p.le q ↔ p.join q = q := by
  cases p <;> cases q <;> simp [le, join]

theorem le_refl (p : DecompilePolicy) : p.le p := by
  cases p <;> trivial

theorem le_trans {p q r : DecompilePolicy} (hpq : p.le q) (hqr : q.le r) : p.le r := by
  cases p <;> cases q <;> cases r <;> simp_all [le]

theorem le_antisymm {p q : DecompilePolicy} (hpq : p.le q) (hqp : q.le p) : p = q := by
  cases p <;> cases q <;> simp_all [le]

theorem join_lub {p q r : DecompilePolicy} (hpr : p.le r) (hqr : q.le r) :
    (p.join q).le r := by
  cases p <;> cases q <;> cases r <;> simp_all [le, join]

theorem merge_eq_some_iff (p q r : DecompilePolicy) :
    p.merge q = some r ↔ p.le q ∧ r = p.join q := by
  cases p <;> cases q <;> cases r <;> simp [merge, le, join]

theorem merge_forbidden_downgrade_none :
    DecompilePolicy.forbidden.merge .allowed = none := rfl

theorem merge_monotone {p q r : DecompilePolicy} (h : p.merge q = some r) : p.le r := by
  cases p <;> cases q <;> cases r <;> simp_all [merge, le]

theorem merge_forbidden_preserves {q r : DecompilePolicy}
    (h : DecompilePolicy.forbidden.merge q = some r) : r = .forbidden := by
  cases q <;> cases r <;> simp_all [merge]

theorem mergeChain_preserves_forbidden :
    ∀ (updates : List DecompilePolicy) {r : DecompilePolicy},
      mergeChain .forbidden updates = some r → r = .forbidden
  | [], _, h => by
    simp [mergeChain, List.foldlM, pure] at h
    exact h.symm
  | u :: us, r, h => by
    simp [mergeChain, List.foldlM, bind, Option.bind] at h
    cases hm : DecompilePolicy.forbidden.merge u with
    | none => simp [hm] at h
    | some mid =>
      rw [hm] at h
      have hmid := merge_forbidden_preserves hm
      subst hmid
      exact mergeChain_preserves_forbidden us h

theorem mergeChain_forbidden_if_mem :
    ∀ (init : DecompilePolicy) (updates : List DecompilePolicy) {r : DecompilePolicy},
      .forbidden ∈ updates → mergeChain init updates = some r → r = .forbidden
  | _, [], _, hmem, _ => by cases hmem
  | init, u :: us, r, hmem, h => by
    simp [mergeChain, List.foldlM, bind, Option.bind] at h
    cases hm : init.merge u with
    | none => simp [hm] at h
    | some mid =>
      rw [hm] at h
      cases hmem with
      | head =>
        have hmid : mid = .forbidden := by
          cases init <;> cases mid <;> simp_all [merge]
        subst hmid
        exact mergeChain_preserves_forbidden us h
      | tail _ htail =>
        exact mergeChain_forbidden_if_mem mid us htail h

theorem check_eq_true_iff_allowed (p : DecompilePolicy) : p.check = true ↔ p = .allowed := by
  cases p <;> simp [check, isForbidden]

end DecompilePolicy

/-- Composite analysis-output policy matching `AnalysisPolicy` in `policy.rs`. -/
structure AnalysisPolicy where
  decompile : DecompilePolicy
  allowIrOutput : Bool
  allowDisasm : Bool
  deriving DecidableEq, Repr, Inhabited

namespace AnalysisPolicy

/-- Default permissive policy (`AnalysisPolicy::new`). -/
def permissive : AnalysisPolicy :=
  { decompile := .allowed, allowIrOutput := true, allowDisasm := true }

/-- Policy with decompilation forbidden, IR and disassembly kept enabled. -/
def noDecompile : AnalysisPolicy :=
  { decompile := .forbidden, allowIrOutput := true, allowDisasm := true }

/-- Most restrictive policy (top of the restriction lattice). -/
def denyAll : AnalysisPolicy :=
  { decompile := .forbidden, allowIrOutput := false, allowDisasm := false }

/-- Restriction partial order (`q` is at least as restrictive as `p`). -/
def le (p q : AnalysisPolicy) : Prop :=
  p.decompile.le q.decompile ∧
    (q.allowIrOutput = true → p.allowIrOutput = true) ∧
    (q.allowDisasm = true → p.allowDisasm = true)

/-- Componentwise join (stricter restriction wins on each axis). -/
def join (p q : AnalysisPolicy) : AnalysisPolicy :=
  { decompile := p.decompile.join q.decompile
    allowIrOutput := p.allowIrOutput && q.allowIrOutput
    allowDisasm := p.allowDisasm && q.allowDisasm }

/-- Componentwise meet (more permissive setting wins on each axis). -/
def meet (p q : AnalysisPolicy) : AnalysisPolicy :=
  { decompile := p.decompile.meet q.decompile
    allowIrOutput := p.allowIrOutput || q.allowIrOutput
    allowDisasm := p.allowDisasm || q.allowDisasm }

/-- Exact model of `AnalysisPolicy::merge`, returning `none` on any downgrade. -/
def merge (p next : AnalysisPolicy) : Option AnalysisPolicy :=
  match p.decompile.merge next.decompile with
  | none => none
  | some d =>
    if !p.allowIrOutput && next.allowIrOutput then
      none
    else if !p.allowDisasm && next.allowDisasm then
      none
    else
      some
        { decompile := d
          allowIrOutput := p.allowIrOutput && next.allowIrOutput
          allowDisasm := p.allowDisasm && next.allowDisasm }

/-- Check decompilation permission (`AnalysisPolicy::check_decompile`). -/
def checkDecompile (p : AnalysisPolicy) : Bool := p.decompile.check

/-- Check IR output permission (`AnalysisPolicy::check_ir_output`). -/
def checkIrOutput (p : AnalysisPolicy) : Bool := p.allowIrOutput

/-- Check disassembly permission (`AnalysisPolicy::check_disasm`). -/
def checkDisasm (p : AnalysisPolicy) : Bool := p.allowDisasm

/-- Apply `merge` sequentially across a list of policy updates. -/
def mergeChain (init : AnalysisPolicy) (updates : List AnalysisPolicy) :
    Option AnalysisPolicy :=
  updates.foldlM merge init

theorem join_comm (p q : AnalysisPolicy) : p.join q = q.join p := by
  cases p; cases q
  simp [join, DecompilePolicy.join_comm, Bool.and_comm]

theorem join_assoc (p q r : AnalysisPolicy) :
    (p.join q).join r = p.join (q.join r) := by
  cases p; cases q; cases r
  simp [join, DecompilePolicy.join_assoc, Bool.and_assoc]

theorem join_idem (p : AnalysisPolicy) : p.join p = p := by
  cases p
  simp [join, DecompilePolicy.join_idem]

theorem join_permissive_left (p : AnalysisPolicy) : permissive.join p = p := by
  cases p
  simp [join, permissive, DecompilePolicy.join_allowed_left]

theorem join_permissive_right (p : AnalysisPolicy) : p.join permissive = p := by
  cases p
  simp [join, permissive, DecompilePolicy.join_allowed_right]

theorem join_denyAll_left (p : AnalysisPolicy) : denyAll.join p = denyAll := by
  cases p
  simp [join, denyAll, DecompilePolicy.join_forbidden_left]

theorem join_denyAll_right (p : AnalysisPolicy) : p.join denyAll = denyAll := by
  cases p
  simp [join, denyAll, DecompilePolicy.join_forbidden_right]

theorem join_absorb_meet (p q : AnalysisPolicy) : p.join (p.meet q) = p := by
  rcases p with ⟨dp, ip, ap⟩
  rcases q with ⟨dq, iq, aq⟩
  cases dp <;> cases dq <;> cases ip <;> cases iq <;> cases ap <;> cases aq <;> rfl

theorem meet_absorb_join (p q : AnalysisPolicy) : p.meet (p.join q) = p := by
  rcases p with ⟨dp, ip, ap⟩
  rcases q with ⟨dq, iq, aq⟩
  cases dp <;> cases dq <;> cases ip <;> cases iq <;> cases ap <;> cases aq <;> rfl

theorem le_refl (p : AnalysisPolicy) : p.le p :=
  ⟨DecompilePolicy.le_refl _, id, id⟩

theorem le_trans {p q r : AnalysisPolicy} (hpq : p.le q) (hqr : q.le r) : p.le r :=
  ⟨DecompilePolicy.le_trans hpq.1 hqr.1, fun h => hpq.2.1 (hqr.2.1 h), fun h => hpq.2.2 (hqr.2.2 h)⟩

theorem le_antisymm {p q : AnalysisPolicy} (hpq : p.le q) (hqp : q.le p) : p = q := by
  rcases p with ⟨dp, ip, ap⟩
  rcases q with ⟨dq, iq, aq⟩
  have hd := DecompilePolicy.le_antisymm hpq.1 hqp.1
  have hi : ip = iq := by cases ip <;> cases iq <;> simp_all [le]
  have ha : ap = aq := by cases ap <;> cases aq <;> simp_all [le]
  subst hd; subst hi; subst ha; rfl

theorem le_iff_join (p q : AnalysisPolicy) : p.le q ↔ p.join q = q := by
  rcases p with ⟨dp, ip, ap⟩
  rcases q with ⟨dq, iq, aq⟩
  cases dp <;> cases dq <;> cases ip <;> cases iq <;> cases ap <;> cases aq <;>
    simp [le, join, DecompilePolicy.le, DecompilePolicy.join]

theorem join_lub {p q r : AnalysisPolicy} (hpr : p.le r) (hqr : q.le r) :
    (p.join q).le r := by
  rcases p with ⟨dp, ip, ap⟩
  rcases q with ⟨dq, iq, aq⟩
  rcases r with ⟨dr, ir, ar⟩
  exact ⟨DecompilePolicy.join_lub hpr.1 hqr.1,
    fun h => Bool.and_eq_true_iff.mpr ⟨hpr.2.1 h, hqr.2.1 h⟩,
    fun h => Bool.and_eq_true_iff.mpr ⟨hpr.2.2 h, hqr.2.2 h⟩⟩

theorem merge_eq_some_iff (p q r : AnalysisPolicy) :
    p.merge q = some r ↔ p.le q ∧ r = p.join q := by
  rcases p with ⟨dp, ip, ap⟩
  rcases q with ⟨dq, iq, aq⟩
  rcases r with ⟨dr, ir, ar⟩
  cases dp <;> cases dq <;> cases ip <;> cases iq <;> cases ap <;> cases aq <;>
    cases dr <;> cases ir <;> cases ar <;>
    simp [merge, le, join, DecompilePolicy.merge, DecompilePolicy.le, DecompilePolicy.join]

theorem merge_monotone {p q r : AnalysisPolicy} (h : p.merge q = some r) :
    p.le r ∧ q.le r := by
  rw [merge_eq_some_iff] at h
  rcases h with ⟨hpq, rfl⟩
  have heq : p.join q = q := (le_iff_join p q).mp hpq
  rw [heq]
  exact ⟨hpq, le_refl q⟩

theorem merge_rejects_downgrade {p q : AnalysisPolicy} (h : ¬ p.le q) :
    p.merge q = none := by
  cases hm : p.merge q with
  | none => rfl
  | some r => exact absurd ((merge_eq_some_iff p q r).mp hm).1 h

theorem mergeChain_monotone :
    ∀ (init : AnalysisPolicy) (updates : List AnalysisPolicy) {r : AnalysisPolicy},
      mergeChain init updates = some r → init.le r
  | init, [], r, h => by
    simp [mergeChain, List.foldlM, pure] at h
    subst h
    exact le_refl init
  | init, u :: us, r, h => by
    simp [mergeChain, List.foldlM, bind, Option.bind] at h
    cases hm : init.merge u with
    | none => simp [hm] at h
    | some mid =>
      rw [hm] at h
      exact le_trans (merge_monotone hm).1 (mergeChain_monotone mid us h)

theorem mergeChain_ge_mem :
    ∀ (init : AnalysisPolicy) (updates : List AnalysisPolicy) {u r : AnalysisPolicy},
      u ∈ updates → mergeChain init updates = some r → u.le r
  | _, [], _, _, hmem, _ => by cases hmem
  | init, x :: xs, u, r, hmem, h => by
    simp [mergeChain, List.foldlM, bind, Option.bind] at h
    cases hm : init.merge x with
    | none => simp [hm] at h
    | some mid =>
      rw [hm] at h
      cases hmem with
      | head =>
        exact le_trans (merge_monotone hm).2 (mergeChain_monotone mid xs h)
      | tail _ htail =>
        exact mergeChain_ge_mem mid xs htail h

/-- Soundness of `check_decompile` across any successful merge chain: if either
    the initial policy or any update in the chain forbids decompilation, the
    resulting policy strictly denies decompilation. -/
theorem checkDecompile_chain_sound {init r : AnalysisPolicy}
    {updates : List AnalysisPolicy}
    (hchain : mergeChain init updates = some r)
    (hforb : init.decompile = .forbidden ∨ ∃ u ∈ updates, u.decompile = .forbidden) :
    r.checkDecompile = false := by
  have hr : r.decompile = .forbidden := by
    cases hforb with
    | inl hi =>
      have hle := (mergeChain_monotone init updates hchain).1
      rw [hi] at hle
      cases hrd : r.decompile <;> simp_all [DecompilePolicy.le]
    | inr hex =>
      rcases hex with ⟨u, hmem, hu⟩
      have hle := (mergeChain_ge_mem init updates hmem hchain).1
      rw [hu] at hle
      cases hrd : r.decompile <;> simp_all [DecompilePolicy.le]
  simp [checkDecompile, DecompilePolicy.check, DecompilePolicy.isForbidden, hr]

/-- Soundness of `check_ir_output` across any successful merge chain. -/
theorem checkIrOutput_chain_sound {init r : AnalysisPolicy}
    {updates : List AnalysisPolicy}
    (hchain : mergeChain init updates = some r)
    (hdeny : init.allowIrOutput = false ∨ ∃ u ∈ updates, u.allowIrOutput = false) :
    r.checkIrOutput = false := by
  cases hdeny with
  | inl hi =>
    have hle := (mergeChain_monotone init updates hchain).2.1
    cases hri : r.allowIrOutput
    · simp [checkIrOutput, hri]
    · rw [hle hri] at hi; cases hi
  | inr hex =>
    rcases hex with ⟨u, hmem, hu⟩
    have hle := (mergeChain_ge_mem init updates hmem hchain).2.1
    cases hri : r.allowIrOutput
    · simp [checkIrOutput, hri]
    · rw [hle hri] at hu; cases hu

/-- Soundness of `check_disasm` across any successful merge chain. -/
theorem checkDisasm_chain_sound {init r : AnalysisPolicy}
    {updates : List AnalysisPolicy}
    (hchain : mergeChain init updates = some r)
    (hdeny : init.allowDisasm = false ∨ ∃ u ∈ updates, u.allowDisasm = false) :
    r.checkDisasm = false := by
  cases hdeny with
  | inl hi =>
    have hle := (mergeChain_monotone init updates hchain).2.2
    cases hra : r.allowDisasm
    · simp [checkDisasm, hra]
    · rw [hle hra] at hi; cases hi
  | inr hex =>
    rcases hex with ⟨u, hmem, hu⟩
    have hle := (mergeChain_ge_mem init updates hmem hchain).2.2
    cases hra : r.allowDisasm
    · simp [checkDisasm, hra]
    · rw [hle hra] at hu; cases hu

end AnalysisPolicy

end Gondeli.Policy
