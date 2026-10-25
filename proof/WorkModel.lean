/-!
# An explicit operation-count model for fold training versus gradient training

Core Lean only (no Mathlib). Everything here is natural-number arithmetic about a COST MODEL that is defined in this
file. It is a statement about counted multiply-adds, not about the quality of any trained model.

The model (assumption-labelled):
* ASSUMPTION F (fold). A one-pass fold of `N` rows with feature width `d` and `out` output columns performs
  `N·d²` multiply-adds for the Gram (full matrix, no symmetry saving), `N·d·out` for the cross term, then one solve
  costing `d³ + d²·out` (a Cholesky factorization plus `out` pair of triangular solves). Merging one shard's
  statistics into another costs `d² + d·out` additions, whatever the shard's row count.
* ASSUMPTION S (SGD). `K` epochs of minibatch SGD over `N` rows on a model with `P` parameters performs at least
  `K·N·P` multiply-adds (one forward-and-backward touch of each parameter per row per epoch; the real count has a
  constant factor of about 3 or more, which only helps the lower bound). Stated as a lower bound, not an equality.

Proved: monotonicity in `N` and `K`; fold cost is additive over row splits; the merge cost does not depend on `N`;
the exact break-even condition `fold ≤ sgd ↔ N·c + s₀ ≤ N·K·P` (with `c` the per-row fold cost and `s₀` the solve);
sufficient conditions on each side of the break-even.

What this file does NOT say, in plain words:
* It says NOTHING about whether the fold-trained model is as good as the gradient-trained one. A cheaper count is
  not a cheaper way to reach the same quality; a ridge head on fixed features and a trained deep network are
  different model classes, and which one reaches a given loss, accuracy or perplexity is an empirical matter.
* Cost per unit of quality is likewise an empirical matter and is not defined here. No dollar, energy or wall-clock
  claim follows: multiply-adds are not seconds (memory traffic, parallelism and hardware differ), and nothing here
  prices them.
* The two counts are assumptions about the two algorithms, labelled above, not facts proved about the Rust code or
  about any particular network. The `P` of the SGD model and the `d` of the fold model may refer to different
  models (the fold fits a head on fixed features; SGD may also train the features), so the break-even compares
  work for two different jobs unless the caller argues they are the same job.
-/

set_option linter.unusedSimpArgs false

namespace WorkModel

/-- Per-row fold cost: Gram plus cross term. -/
def rowCost (d out : Nat) : Nat := d * d + d * out

/-- One solve: Cholesky `d³` plus triangular solves `d²·out`. -/
def solveCost (d out : Nat) : Nat := d * d * d + d * d * out

/-- Multiply-adds to accumulate `N` rows into `(G, C)`. -/
def accCost (N d out : Nat) : Nat := N * d * d + N * d * out

/-- Total one-pass fold: accumulate, then solve once. -/
def foldCost (N d out : Nat) : Nat := accCost N d out + solveCost d out

/-- Lower bound for `K` epochs of SGD over `N` rows with `P` parameters. -/
def sgdCost (K N P : Nat) : Nat := K * N * P

/-- Cost to merge `m` shard summaries into one (adds `G` and `C`); no `N` appears. -/
def mergeCost (m d out : Nat) : Nat := m * (d * d + d * out)

theorem sgd_eq (K N P : Nat) : K * N * P = N * (K * P) := by
  rw [Nat.mul_comm K N, Nat.mul_assoc]

theorem accCost_eq (N d out : Nat) : accCost N d out = N * rowCost d out := by
  unfold accCost rowCost
  rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]

/-- Fold cost is additive over a split of the rows (this is the cost side of the streaming law). -/
theorem accCost_add (N1 N2 d out : Nat) :
    accCost (N1 + N2) d out = accCost N1 d out + accCost N2 d out := by
  rw [accCost_eq, accCost_eq, accCost_eq, Nat.add_mul]

/-- Folding in shards and merging does the same accumulation work as the single pass; only the `m` merges and the
one solve are extra, and neither depends on `N`. -/
theorem sharded_total (N1 N2 d out : Nat) :
    accCost N1 d out + accCost N2 d out + mergeCost 1 d out + solveCost d out
      = foldCost (N1 + N2) d out + rowCost d out := by
  unfold foldCost
  rw [accCost_add]
  unfold mergeCost rowCost
  simp only [Nat.one_mul]
  omega

/-- Folding or unfolding one row costs `rowCost`, independent of how many rows are already folded. -/
theorem fold_one_row (N d out : Nat) : accCost (N + 1) d out - accCost N d out = rowCost d out := by
  rw [accCost_add]
  have : accCost 1 d out = rowCost d out := by rw [accCost_eq, Nat.one_mul]
  omega

theorem foldCost_mono_N {N1 N2 : Nat} (h : N1 ≤ N2) (d out : Nat) : foldCost N1 d out ≤ foldCost N2 d out := by
  unfold foldCost accCost
  have a := Nat.mul_le_mul_right d (Nat.mul_le_mul_right d h)
  have b := Nat.mul_le_mul_right out (Nat.mul_le_mul_right d h)
  omega

theorem sgdCost_mono_N {N1 N2 : Nat} (h : N1 ≤ N2) (K P : Nat) : sgdCost K N1 P ≤ sgdCost K N2 P := by
  unfold sgdCost
  exact Nat.mul_le_mul_right P (Nat.mul_le_mul_left K h)

theorem sgdCost_mono_K {K1 K2 : Nat} (h : K1 ≤ K2) (N P : Nat) : sgdCost K1 N P ≤ sgdCost K2 N P := by
  unfold sgdCost
  exact Nat.mul_le_mul_right P (Nat.mul_le_mul_right N h)

theorem sgdCost_mono_P {P1 P2 : Nat} (h : P1 ≤ P2) (K N : Nat) : sgdCost K N P1 ≤ sgdCost K N P2 := by
  unfold sgdCost
  exact Nat.mul_le_mul_left (K * N) h

/-- The fold has no epoch count: its cost is the same whatever `K` is, while SGD's grows with `K`. -/
theorem sgd_grows_per_epoch (K N P : Nat) : sgdCost (K + 1) N P = sgdCost K N P + N * P := by
  unfold sgdCost
  simp only [Nat.add_mul, Nat.one_mul]

/-- `mergeCost` takes no row count at all: merging `m` shards costs `m` times a per-shard `d² + d·out`, linear in `m`. -/
theorem mergeCost_per_shard (m d out : Nat) : mergeCost (m + 1) d out = mergeCost m d out + rowCost d out := by
  unfold mergeCost rowCost
  rw [Nat.add_mul, Nat.one_mul]

/-- Merging a shard costs the same as folding one row: `d² + d·out`. -/
theorem merge_shard_eq_row (d out : Nat) : mergeCost 1 d out = rowCost d out := by
  unfold mergeCost rowCost; rw [Nat.one_mul]

/-- **Break-even.** The fold is no more expensive than SGD exactly when `N·(d² + d·out) + (d³ + d²·out) ≤ K·N·P`. -/
theorem breakeven_iff (N d out K P : Nat) :
    foldCost N d out ≤ sgdCost K N P ↔ N * rowCost d out + solveCost d out ≤ N * (K * P) := by
  unfold foldCost sgdCost
  rw [accCost_eq, sgd_eq]

/-- If SGD's per-row cost `K·P` strictly exceeds the fold's per-row cost, the fold is cheaper once
`N ≥ solveCost` (the one-off solve is paid back within `d³ + d²·out` rows). -/
theorem fold_cheaper_when (N d out K P : Nat) (hc : rowCost d out < K * P)
    (hN : solveCost d out ≤ N) : foldCost N d out ≤ sgdCost K N P := by
  rw [breakeven_iff]
  have : N * (rowCost d out + 1) ≤ N * (K * P) := Nat.mul_le_mul_left N hc
  rw [Nat.mul_add, Nat.mul_one] at this
  omega

/-- If SGD's per-row cost `K·P` is at most the fold's per-row cost, the fold is never cheaper by this count
(strictly dearer whenever the solve is nonzero). -/
theorem fold_not_cheaper_when (N d out K P : Nat) (hc : K * P ≤ rowCost d out)
    (hs : 0 < solveCost d out) : sgdCost K N P < foldCost N d out := by
  unfold foldCost sgdCost
  rw [accCost_eq, sgd_eq]
  have : N * (K * P) ≤ N * rowCost d out := Nat.mul_le_mul_left N hc
  omega

/-- The number of rows needed to pay back the solve, as a bound: if the per-row saving is at least `g` and `N·g ≥ solveCost`,
the fold is no dearer (`g = K·P − rowCost`; with `g = 1` this is `N ≥ solveCost`). -/
theorem payback_rows (N d out K P g : Nat) (hsave : rowCost d out + g ≤ K * P)
    (hN : solveCost d out ≤ N * g) : foldCost N d out ≤ sgdCost K N P := by
  rw [breakeven_iff]
  have : N * (rowCost d out + g) ≤ N * (K * P) := Nat.mul_le_mul_left N hsave
  rw [Nat.mul_add] at this
  omega

end WorkModel

#print axioms WorkModel.accCost_add
#print axioms WorkModel.sharded_total
#print axioms WorkModel.foldCost_mono_N
#print axioms WorkModel.sgdCost_mono_N
#print axioms WorkModel.sgdCost_mono_K
#print axioms WorkModel.mergeCost_per_shard
#print axioms WorkModel.breakeven_iff
#print axioms WorkModel.fold_cheaper_when
#print axioms WorkModel.fold_not_cheaper_when
#print axioms WorkModel.payback_rows
