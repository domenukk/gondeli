-- SPDX-License-Identifier: MIT OR Apache-2.0
import Gondeli.BitVec
import Gondeli.Policy
import Gondeli.Shadow
import Gondeli.Memory
import Gondeli.TypeStore

/-!
# Gondeli Formal Verification Suite (Lean 4)

Root module re-exporting all verified kernel invariant modules for Gondeli.
Every theorem is checked by the Lean 4 kernel with zero external dependencies
and only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).
-/
