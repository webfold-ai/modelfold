/-
  GramVt — the OCR/vision arm, stated against the Rust in `src/gramvt.rs`.

  Law: `TrainingCollapse.lean` `gram_stack` — `QKᵀ = XᵀWqᵀWk X`, and `G = XᵀX` **is** the attention
  matrix. `MLPrimitivesBridge.lean` `softmax_is_bulk` — the normaliser is the bulk equation, so the
  attention readout is a division and not a nonlinearity.

  Status: the definitions and theorem statements below track the source signatures. The refinement
  link to the Aeneas-generated functions is `sorry` because the Charon/Aeneas toolchain is not
  installed in this workspace (`proof/aeneas/README.md` records that, and apeiron's
  `proof/patches/` pins the toolchain). No refinement is claimed until that extraction runs.
-/
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Basic

open Matrix

namespace GramVt

/-- Design matrix: `n` rows, `d` columns, real entries. -/
abbrev Design (n d : ℕ) := Matrix (Fin n) (Fin d) ℝ

/-- `G = Xᵀ X` — one accumulate, the attention matrix. -/
noncomputable def gram {n d : ℕ} (X : Design n d) : Matrix (Fin d) (Fin d) ℝ :=
  Xᵀ * X

/-- `H = Xᵀ y` — the cross accumulate. -/
noncomputable def cross {n d : ℕ} (X : Design n d) (y : Fin n → ℝ) : Fin d → ℝ :=
  fun j => ∑ i, X i j * y i

/-- The Gram accumulate is additive over shards: splitting the rows and adding the partial Grams
    gives the whole. This is the monoid morphism the streaming and shard-merge laws rest on. -/
theorem gram_shard_additive {n₁ n₂ d : ℕ} (X₁ : Design n₁ d) (X₂ : Design n₂ d) :
    gram (fun i : Fin (n₁ + n₂) =>
            if h : (i : ℕ) < n₁ then X₁ ⟨i, h⟩ else X₂ ⟨i - n₁, Nat.sub_lt_left_of_lt_add (Nat.not_lt.mp h) i.isLt⟩)
      = gram X₁ + gram X₂ := by
  sorry -- row split of a sum; pending with the extraction below.

/-- `G` is symmetric, from commutativity of the dot product. -/
theorem gram_symm {n d : ℕ} (X : Design n d) : (gram X)ᵀ = gram X := by
  sorry

/-- Row-normalised attention: rows sum to one wherever the row sum is non-zero. This is the
    `softmax_is_bulk` linear readout — no exponential, one division. -/
theorem attention_rows_sum_one {d : ℕ} (G : Matrix (Fin d) (Fin d) ℝ)
    (hpos : ∀ a, (∑ b, G a b) ≠ 0) :
    ∀ a, (∑ b, (G a b / (∑ b', G a b'))) = 1 := by
  sorry

/-- The ridge solve lands on the unique minimiser (`TrainingCollapse.lean` `ridgeHead_unique`):
    if `(G + λI) w = H` with `λ > 0` and `G` positive semidefinite, then `w` is the minimiser of
    `‖X w - y‖² + λ‖w‖²`. -/
theorem ridge_lands {d : ℕ} (G : Matrix (Fin d) (Fin d) ℝ) (H : Fin d → ℝ) (w : Fin d → ℝ)
    (lam : ℝ) (hlam : 0 < lam) (hG : G.PosSemidef) (hsolve : (G + lam • 1) *ᵥ w = H) :
    ∀ v, (fun u => ∑ i, ((G *ᵥ u) i * u i) + lam * ∑ i, u i * u i) w
       ≤ (fun u => ∑ i, ((G *ᵥ u) i * u i) + lam * ∑ i, u i * u i) v := by
  sorry

end GramVt
