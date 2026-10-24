/-!
# Structural facts behind the Hakken link-discovery measurements

Core Lean 4 only (no Mathlib). Each theorem states a fact the benchmark work relies on, and
nothing about predictive accuracy: accuracy is empirical, structure is provable.

1. `lookup_has_zero_errors` / `free_energy_floor`: when the context determines the label, the
   lookup rule has zero residual, so a trained model can only beat its free energy by having a
   shorter description. This is the formal reading of the audit: with the validation target
   edges inside the context, "predict r iff its edge is visible" is a constant-size, zero-error
   model, and the trained GBM merely equalled it.
2. `decayFold_append`, `decayFold_shift`: the exponentially decayed activity accumulator
   `s ↦ w·s + e` (a Hawkes intensity with an exponential kernel) is a fold, and a time block can
   be merged exactly: running a block from state `s` equals `w^len · s` plus the block run from
   zero. That is the affine-monoid law that makes decayed-count features computable by shard.
3. `projection_mono`: the pair graph is the projection of a paper → entity hypergraph; adding
   papers only adds adjacencies. This is why a feature computed from papers up to a cut-off
   cannot depend on later papers (causality of the leak-free split).
4. `rank_invariant`: a strictly increasing transform preserves ordering, so ranking pairs by a
   point-process intensity or by the window-probability `1 - exp(-Λ)` gives the same ranking.
-/

namespace HakkenFE

/-- Free energy in the framework's currency: model code length plus residual code length. -/
structure Ledger where
  bitsM : Nat
  bitsD : Nat

def Ledger.F (l : Ledger) : Nat := l.bitsM + l.bitsD

/-- Residual of a predictor on labelled examples: the number of mispredictions. -/
def errors {C : Type} [DecidableEq Bool] (g : C → Bool) (D : List (C × Bool)) : Nat :=
  (D.filter (fun cy => g cy.1 != cy.2)).length

/-- The label is a function of the context on every example. -/
def Determined {C : Type} (f : C → Bool) (D : List (C × Bool)) : Prop :=
  ∀ cy, cy ∈ D → cy.2 = f cy.1

theorem lookup_has_zero_errors {C : Type} (f : C → Bool) (D : List (C × Bool))
    (h : Determined f D) : errors f D = 0 := by
  unfold errors
  have : D.filter (fun cy => f cy.1 != cy.2) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro cy hcy
    have := h cy hcy
    simp [this]
  simp [this]

/-- Any model's free energy is at least its own description length, while the lookup rule's free
energy is just its description length. So a model beats the lookup only if it is shorter. -/
theorem free_energy_floor (m : Ledger) : m.bitsM ≤ m.F := by
  unfold Ledger.F; omega

theorem beats_lookup_needs_shorter_description (lookup m : Ledger)
    (hzero : lookup.bitsD = 0) (hbeat : m.F < lookup.F) : m.bitsM < lookup.bitsM := by
  unfold Ledger.F at hbeat
  omega

/-- Exponentially decayed accumulator: `s ↦ w·s + e` folded over a time-ordered event list. -/
def decayFold (w : Nat) (es : List Nat) (s : Nat) : Nat :=
  es.foldl (fun acc e => w * acc + e) s

theorem decayFold_append (w : Nat) (xs ys : List Nat) (s : Nat) :
    decayFold w (xs ++ ys) s = decayFold w ys (decayFold w xs s) := by
  unfold decayFold
  exact List.foldl_append

theorem decayFold_shift (w : Nat) (ys : List Nat) :
    ∀ s, decayFold w ys s = w ^ ys.length * s + decayFold w ys 0 := by
  induction ys with
  | nil => intro s; simp [decayFold]
  | cons y ys ih =>
    intro s
    have h1 : decayFold w (y :: ys) s = decayFold w ys (w * s + y) := rfl
    have h2 : decayFold w (y :: ys) 0 = decayFold w ys y := by
      show decayFold w ys (w * 0 + y) = decayFold w ys y
      simp
    rw [h1, h2, ih (w * s + y), ih y]
    simp only [List.length_cons, Nat.pow_succ, Nat.mul_add]
    ac_rfl

/-- Merge law for time blocks: the state after `xs ++ ys` from zero is the state after `xs`
carried through `ys`, i.e. `w^|ys| · (xs state) + (ys state)`. -/
theorem decayFold_merge (w : Nat) (xs ys : List Nat) :
    decayFold w (xs ++ ys) 0 = w ^ ys.length * decayFold w xs 0 + decayFold w ys 0 := by
  rw [decayFold_append]
  exact decayFold_shift w ys (decayFold w xs 0)

/-- A paper is a set of entities; the pair graph is the set of pairs sharing a paper. -/
def Adjacent {E : Type} (papers : List (List E)) (a b : E) : Prop :=
  ∃ p, p ∈ papers ∧ a ∈ p ∧ b ∈ p

theorem projection_mono {E : Type} (old new : List (List E)) (a b : E)
    (h : Adjacent old a b) : Adjacent (old ++ new) a b := by
  obtain ⟨p, hp, ha, hb⟩ := h
  exact ⟨p, List.mem_append_left new hp, ha, hb⟩

/-- Strictly increasing transforms preserve order, so intensity-ranking equals probability-ranking. -/
theorem rank_invariant (f : Nat → Nat) (hf : ∀ a b, a < b → f a < f b) (a b : Nat) :
    a < b ↔ f a < f b := by
  constructor
  · exact hf a b
  · intro h
    rcases Nat.lt_trichotomy a b with hab | hab | hab
    · exact hab
    · subst hab; exact absurd h (Nat.lt_irrefl _)
    · exact absurd (hf b a hab) (Nat.lt_asymm h)

end HakkenFE
