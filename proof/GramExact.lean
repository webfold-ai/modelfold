/-!
# Exact Gram merge, unfold and the ridge sufficiency / uniqueness identities

Core Lean only (no Mathlib). Models the algebra behind `modelfold::foldtrain::FoldTrainer`: a dataset is a list of
rows `(x, y)` with an integer feature vector `x : Nat → Int` and an integer scalar target `y`; the Gram is
`G i j = Σ_rows x_i x_j`, the cross term is `b i = Σ_rows y x_i`, and `Σ y²` is the third statistic.
Sums over coordinates run over `i < d`; vectors are functions `Nat → Int` read only below `d`.

Streaming / merge / unlearn (these are the versions of what the drafts cite as `Train.streaming_law` and
`normal_equations_order_free`):
* `gram_append`, `cross_append`, `sumsq_append`: the statistics of a concatenation are the sums of the statistics.
* `gram_perm`, `cross_perm`, `sumsq_perm`: they do not depend on the order of the rows.
* `gram_unfold`, `cross_unfold`, `sumsq_unfold`, `stats_remove_row`: subtracting a shard (or one row) from the total
  gives back exactly the other part, over the integers.

Sufficiency and uniqueness (the version of what the drafts cite as `Train.ridgeHead_unique`):
* `ridge_sufficiency`: `J(W) = Σ (y − ⟨x,W⟩)² + λ⟨W,W⟩` equals `⟨W,GW⟩ − 2⟨b,W⟩ + Σy² + λ⟨W,W⟩`;
  `ridge_depends_only_on_stats`: two datasets with the same `(G, b, Σy²)` (on indices `< d`) have the same `J` for every `W`.
* `drag_posDef`: for `λ > 0` and `v` not zero below `d`, `vᵀ(G + λI)v > 0` (it is a sum of squares).
* `ridge_complete_square`: if `(G + λI)W* = b` (below `d`) then `J(W) = J(W*) + (W−W*)ᵀ(G+λI)(W−W*)`, for every integer `W`.
* `ridge_minimizer`, `ridge_unique`, `normal_solution_unique`: for `λ > 0`, such a `W*` minimizes `J`, any `W`
  with `J(W) ≤ J(W*)` equals `W*` below `d`, and two solutions of the normal equations coincide.

What this file does NOT prove:
* Domain. Everything is over the integers: data, `λ`, `W` and `W*` are integer-valued. The theorems say that IF the
  normal equations `(G + λI)W* = b` have an integer solution, it is the unique minimizer among integer vectors, and
  the completing-the-square identity holds for all integer `W`. They do NOT say the solution exists or is integral:
  the real ridge head is `(G + λI)⁻¹ b`, generally rational, and the statement "unique minimizer over the reals" needs
  rational (or real) arithmetic, which is not done here. (The identity itself is polynomial, so it carries over to any
  commutative ring by the same proof; that transfer is not formalized here.)
* Existence of a solution of the normal equations (needs invertibility of `G + λI` over a field, and a solver).
* That the Rust code implements these definitions: `foldtrain.rs` accumulates in `f64` (merge and unfold are exact only
  up to round-off), augments a bias column, and solves by Cholesky with a jitter fallback; none of that is modeled.
* Anything about generalization, sample complexity, quality, vector-valued outputs (each output column is an
  independent scalar problem of this form, but that is not stated as a theorem), or nonconvex layers.
-/

set_option linter.unusedSimpArgs false

namespace GramExact

/-! ## Sums -/

/-- `Σ_{i<d} f i`. -/
def sumR : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | d + 1, f => sumR d f + f d

/-- Sum of `f` over a list of rows. -/
def lsum {α : Type} : List α → (α → Int) → Int
  | [], _ => 0
  | r :: l, f => f r + lsum l f

theorem sumR_congr (d : Nat) (f g : Nat → Int) (h : ∀ i, i < d → f i = g i) : sumR d f = sumR d g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [sumR]
    rw [ih (fun i hi => h i (by omega)), h d (by omega)]

theorem sumR_const0 (d : Nat) : sumR d (fun _ => 0) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [sumR]; omega

theorem sumR_zero (d : Nat) (f : Nat → Int) (h : ∀ i, i < d → f i = 0) : sumR d f = 0 := by
  rw [sumR_congr d f (fun _ => 0) h]
  exact sumR_const0 d

theorem sumR_add (d : Nat) (f g : Nat → Int) :
    sumR d (fun i => f i + g i) = sumR d f + sumR d g := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [sumR]; omega

theorem sumR_sub (d : Nat) (f g : Nat → Int) :
    sumR d (fun i => f i - g i) = sumR d f - sumR d g := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [sumR]; omega

theorem sumR_smul (d : Nat) (c : Int) (f : Nat → Int) :
    sumR d (fun i => c * f i) = c * sumR d f := by
  induction d with
  | zero => simp [sumR]
  | succ d ih => simp only [sumR, Int.mul_add]; omega

theorem sumR_swap (d e : Nat) (f : Nat → Nat → Int) :
    sumR d (fun i => sumR e (fun j => f i j)) = sumR e (fun j => sumR d (fun i => f i j)) := by
  induction d with
  | zero =>
    simp only [sumR]
    rw [sumR_zero e _ (fun _ _ => rfl)]
  | succ d ih =>
    simp only [sumR]
    rw [sumR_add, ih]

theorem sumR_mul (d e : Nat) (f g : Nat → Int) :
    sumR d f * sumR e g = sumR d (fun i => sumR e (fun j => f i * g j)) := by
  have : ∀ i, sumR e (fun j => f i * g j) = f i * sumR e g := fun i => sumR_smul e (f i) g
  simp only [this]
  induction d with
  | zero => simp [sumR]
  | succ d ih => simp only [sumR, Int.add_mul]; omega

theorem lsum_append {α : Type} (xs ys : List α) (f : α → Int) :
    lsum (xs ++ ys) f = lsum xs f + lsum ys f := by
  induction xs with
  | nil => simp [lsum]
  | cons x xs ih => simp only [List.cons_append, lsum]; omega

theorem lsum_perm {α : Type} (f : α → Int) {xs ys : List α} (h : List.Perm xs ys) :
    lsum xs f = lsum ys f := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [lsum]; omega
  | swap x y l => simp only [lsum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem lsum_congr {α : Type} (xs : List α) (f g : α → Int) (h : ∀ r, f r = g r) :
    lsum xs f = lsum xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [lsum]; rw [ih, h]

theorem lsum_nonneg {α : Type} (xs : List α) (f : α → Int) (h : ∀ r, 0 ≤ f r) : 0 ≤ lsum xs f := by
  induction xs with
  | nil => simp [lsum]
  | cons x xs ih => simp only [lsum]; have := h x; omega

/-- A sum of nonnegative terms is zero only if every term is zero. -/
theorem lsum_eq_zero {α : Type} (xs : List α) (f : α → Int) (h : ∀ r, 0 ≤ f r) (h0 : lsum xs f = 0) :
    ∀ r, r ∈ xs → f r = 0 := by
  induction xs with
  | nil => intro r hr; cases hr
  | cons x xs ih =>
    simp only [lsum] at h0
    have h1 := h x
    have h2 := lsum_nonneg xs f h
    intro r hr
    rcases List.mem_cons.mp hr with e | e
    · subst e; omega
    · exact ih (by omega) r e

theorem sumR_nonneg (d : Nat) (f : Nat → Int) (h : ∀ i, 0 ≤ f i) : 0 ≤ sumR d f := by
  induction d with
  | zero => simp [sumR]
  | succ d ih => simp only [sumR]; have := h d; omega

/-- A sum of nonnegative terms with one strictly positive term (below `d`) is strictly positive. -/
theorem sumR_pos (d : Nat) (f : Nat → Int) (h : ∀ i, 0 ≤ f i) (k : Nat) (hk : k < d) (hp : 0 < f k) :
    0 < sumR d f := by
  induction d with
  | zero => omega
  | succ d ih =>
    simp only [sumR]
    by_cases e : k < d
    · have := ih e; have := h d; omega
    · have : k = d := by omega
      subst this
      have := sumR_nonneg k f h
      omega

theorem sq_nn (a : Int) : 0 ≤ a * a := by
  rcases Int.le_total 0 a with h | h
  · exact Int.mul_nonneg h h
  · have := Int.mul_nonneg (by omega : 0 ≤ -a) (by omega : 0 ≤ -a); grind

theorem sq_pos {a : Int} (h : a ≠ 0) : 0 < a * a := by
  rcases Int.lt_or_gt_of_ne h with h | h
  · have := Int.mul_pos (by omega : 0 < -a) (by omega : 0 < -a); grind
  · exact Int.mul_pos h h

/-! ## Rows, statistics, inner products -/

/-- A training row: feature vector (read below the width `d`) and integer scalar target. -/
abbrev Row := (Nat → Int) × Int

/-- `⟨x, V⟩` over the first `d` coordinates. -/
def ip (d : Nat) (x V : Nat → Int) : Int := sumR d (fun i => x i * V i)

/-- Gram entry `G i j = Σ_rows x_i x_j`. -/
def gram (rows : List Row) (i j : Nat) : Int := lsum rows (fun r => r.1 i * r.1 j)
/-- Cross term `b i = Σ_rows y x_i`. -/
def cross (rows : List Row) (i : Nat) : Int := lsum rows (fun r => r.2 * r.1 i)
/-- `Σ y²`. -/
def sumsq (rows : List Row) : Int := lsum rows (fun r => r.2 * r.2)

/-- The ridge objective `Σ (y − ⟨x,W⟩)² + λ⟨W,W⟩`. -/
def J (d : Nat) (lam : Int) (rows : List Row) (W : Nat → Int) : Int :=
  lsum rows (fun r => (r.2 - ip d r.1 W) * (r.2 - ip d r.1 W)) + lam * ip d W W

/-- `⟨V, G W⟩ = Σ_i V_i Σ_j G_ij W_j`. -/
def quad (d : Nat) (G : Nat → Nat → Int) (V W : Nat → Int) : Int :=
  sumR d (fun i => V i * sumR d (fun j => G i j * W j))

/-- `⟨b, V⟩`. -/
def lin (d : Nat) (b : Nat → Int) (V : Nat → Int) : Int := sumR d (fun i => b i * V i)

/-! ## Streaming law, order-freeness, exact unfold -/

theorem gram_append (xs ys : List Row) (i j : Nat) :
    gram (xs ++ ys) i j = gram xs i j + gram ys i j := lsum_append xs ys _

theorem cross_append (xs ys : List Row) (i : Nat) :
    cross (xs ++ ys) i = cross xs i + cross ys i := lsum_append xs ys _

theorem sumsq_append (xs ys : List Row) : sumsq (xs ++ ys) = sumsq xs + sumsq ys := lsum_append xs ys _

/-- Streaming law for the Gram: folding a stream in two parts and adding the Grams equals folding the whole. -/
theorem gram_merge (xs ys : List Row) : gram (xs ++ ys) = fun i j => gram xs i j + gram ys i j := by
  funext i j; exact gram_append xs ys i j

theorem cross_merge (xs ys : List Row) : cross (xs ++ ys) = fun i => cross xs i + cross ys i := by
  funext i; exact cross_append xs ys i

theorem gram_perm {xs ys : List Row} (h : List.Perm xs ys) (i j : Nat) : gram xs i j = gram ys i j :=
  lsum_perm _ h

theorem cross_perm {xs ys : List Row} (h : List.Perm xs ys) (i : Nat) : cross xs i = cross ys i :=
  lsum_perm _ h

theorem sumsq_perm {xs ys : List Row} (h : List.Perm xs ys) : sumsq xs = sumsq ys := lsum_perm _ h

/-- Exact unfold: removing the shard `ys` from the total `xs ++ ys` leaves the Gram of `xs`. -/
theorem gram_unfold (xs ys : List Row) (i j : Nat) :
    gram (xs ++ ys) i j - gram ys i j = gram xs i j := by
  rw [gram_append]; omega

theorem cross_unfold (xs ys : List Row) (i : Nat) :
    cross (xs ++ ys) i - cross ys i = cross xs i := by
  rw [cross_append]; omega

theorem sumsq_unfold (xs ys : List Row) : sumsq (xs ++ ys) - sumsq ys = sumsq xs := by
  rw [sumsq_append]; omega

/-- Removing one row from a dataset that contains it (in any position) is an exact subtraction of that row's
outer product, cross term and square. -/
theorem stats_remove_row (rows rest : List Row) (r : Row) (h : List.Perm rows (r :: rest)) (i j : Nat) :
    gram rows i j - r.1 i * r.1 j = gram rest i j ∧
    cross rows i - r.2 * r.1 i = cross rest i ∧
    sumsq rows - r.2 * r.2 = sumsq rest := by
  refine ⟨?_, ?_, ?_⟩
  · rw [gram_perm h]; simp only [gram, lsum]; omega
  · rw [cross_perm h]; simp only [cross, lsum]; omega
  · rw [sumsq_perm h]; simp only [sumsq, lsum]; omega

/-! ## Sufficiency -/

theorem quad_add (d : Nat) (G G1 G2 : Nat → Nat → Int) (h : ∀ i j, G i j = G1 i j + G2 i j) (V W : Nat → Int) :
    quad d G V W = quad d G1 V W + quad d G2 V W := by
  unfold quad
  have : ∀ i, V i * sumR d (fun j => G i j * W j) =
      V i * sumR d (fun j => G1 i j * W j) + V i * sumR d (fun j => G2 i j * W j) := by
    intro i
    have e : (fun j => G i j * W j) = fun j => G1 i j * W j + G2 i j * W j := by
      funext j; rw [h, Int.add_mul]
    rw [e, sumR_add, Int.mul_add]
  simp only [this]
  rw [sumR_add]

theorem quad_outer (d : Nat) (x V W : Nat → Int) :
    quad d (fun i j => x i * x j) V W = ip d x V * ip d x W := by
  unfold quad ip
  rw [sumR_mul]
  apply sumR_congr
  intro i _
  have e : sumR d (fun j => x i * x j * W j) = sumR d (fun j => x i * (x j * W j)) :=
    sumR_congr d _ _ (fun j _ => Int.mul_assoc _ _ _)
  rw [e, sumR_smul]
  have e2 : sumR d (fun j => x i * V i * (x j * W j)) = (x i * V i) * sumR d (fun j => x j * W j) :=
    sumR_smul d _ _
  rw [e2]
  grind

theorem quad_gram (d : Nat) (V W : Nat → Int) :
    ∀ rows : List Row, quad d (gram rows) V W = lsum rows (fun r => ip d r.1 V * ip d r.1 W) := by
  intro rows
  induction rows with
  | nil =>
    unfold quad
    simp only [lsum]
    apply sumR_zero
    intro i _
    have : sumR d (fun j => gram [] i j * W j) = 0 := by
      apply sumR_zero; intro j _; simp [gram, lsum]
    rw [this]; simp
  | cons r rest ih =>
    rw [quad_add d (gram (r :: rest)) (fun i j => r.1 i * r.1 j) (gram rest)
      (fun i j => by simp only [gram, lsum]) V W, quad_outer, ih]
    simp only [lsum]

theorem lin_cross (d : Nat) (V : Nat → Int) :
    ∀ rows : List Row, lin d (cross rows) V = lsum rows (fun r => r.2 * ip d r.1 V) := by
  intro rows
  induction rows with
  | nil =>
    unfold lin
    simp only [lsum]
    apply sumR_zero; intro i _; simp [cross, lsum]
  | cons r rest ih =>
    have e : lin d (cross (r :: rest)) V =
        sumR d (fun i => r.2 * (r.1 i * V i)) + lin d (cross rest) V := by
      unfold lin
      rw [← sumR_add]
      apply sumR_congr; intro i _
      simp only [cross, lsum]
      grind
    rw [e, ih]
    simp only [lsum, ip]
    rw [sumR_smul]

theorem lsum_lin3 {α : Type} (l : List α) (a b c : α → Int) :
    lsum l (fun r => a r - 2 * b r + c r) = lsum l a - 2 * lsum l b + lsum l c := by
  induction l with
  | nil => simp [lsum]
  | cons x l ih => simp only [lsum]; omega

/-- The ridge objective depends on the data only through `(G, b, Σy²)`: it equals
`⟨W,GW⟩ − 2⟨b,W⟩ + Σy² + λ⟨W,W⟩`. -/
theorem ridge_sufficiency (d : Nat) (lam : Int) (rows : List Row) (W : Nat → Int) :
    J d lam rows W =
      quad d (gram rows) W W - 2 * lin d (cross rows) W + sumsq rows + lam * ip d W W := by
  unfold J
  rw [quad_gram, lin_cross]
  have e : lsum rows (fun r => (r.2 - ip d r.1 W) * (r.2 - ip d r.1 W)) =
      lsum rows (fun r => ip d r.1 W * ip d r.1 W - 2 * (r.2 * ip d r.1 W) + r.2 * r.2) :=
    lsum_congr _ _ _ (fun r => by grind)
  rw [e, lsum_lin3]
  unfold sumsq
  omega

theorem quad_congr (d : Nat) (G H : Nat → Nat → Int) (h : ∀ i j, i < d → j < d → G i j = H i j)
    (V W : Nat → Int) : quad d G V W = quad d H V W := by
  unfold quad
  apply sumR_congr; intro i hi
  rw [sumR_congr d (fun j => G i j * W j) (fun j => H i j * W j)
    (fun j hj => by show G i j * W j = H i j * W j; rw [h i j hi hj])]

theorem lin_congr (d : Nat) (b c : Nat → Int) (h : ∀ i, i < d → b i = c i) (V : Nat → Int) :
    lin d b V = lin d c V := by
  unfold lin
  apply sumR_congr; intro i hi; rw [h i hi]

/-- Two datasets with the same Gram, cross term (on indices below `d`) and `Σy²` have the same ridge objective at
every `W`, for every `λ`. -/
theorem ridge_depends_only_on_stats (d : Nat) (lam : Int) (rows1 rows2 : List Row)
    (hG : ∀ i j, i < d → j < d → gram rows1 i j = gram rows2 i j)
    (hb : ∀ i, i < d → cross rows1 i = cross rows2 i)
    (hy : sumsq rows1 = sumsq rows2) (W : Nat → Int) :
    J d lam rows1 W = J d lam rows2 W := by
  rw [ridge_sufficiency, ridge_sufficiency, quad_congr d _ (gram rows2) hG, lin_congr d _ _ hb, hy]

/-! ## The drag `G + λI` -/

/-- The drag matrix `G + λI`. -/
def drag (lam : Int) (rows : List Row) (i j : Nat) : Int := gram rows i j + (if i = j then lam else 0)

theorem sumR_ite (d i : Nat) (c : Int) (V : Nat → Int) :
    sumR d (fun j => (if i = j then c else 0) * V j) = if i < d then c * V i else 0 := by
  induction d with
  | zero => simp [sumR]
  | succ d ih =>
    simp only [sumR]
    rw [ih]
    by_cases h1 : i = d
    · subst h1; simp
    · by_cases h2 : i < d
      · have : i < d + 1 := by omega
        simp [h1, h2, this]
      · have : ¬ i < d + 1 := by omega
        simp [h1, h2, this]

theorem quad_drag (d : Nat) (lam : Int) (rows : List Row) (V W : Nat → Int) :
    quad d (drag lam rows) V W = quad d (gram rows) V W + lam * ip d V W := by
  rw [quad_add d (drag lam rows) (gram rows) (fun i j => if i = j then lam else 0) (fun i j => rfl)]
  congr 1
  unfold quad ip
  have : ∀ i, i < d → V i * sumR d (fun j => (if i = j then lam else 0) * W j) = lam * (V i * W i) := by
    intro i hi
    rw [sumR_ite]; simp only [hi, if_true]; grind
  rw [sumR_congr d _ (fun i => lam * (V i * W i)) this, sumR_smul]

/-- `vᵀ(G + λI)v` is the sum of squares `Σ_rows ⟨x,v⟩² + λ⟨v,v⟩`. -/
theorem drag_quad_eq (d : Nat) (lam : Int) (rows : List Row) (v : Nat → Int) :
    quad d (drag lam rows) v v = lsum rows (fun r => ip d r.1 v * ip d r.1 v) + lam * ip d v v := by
  rw [quad_drag, quad_gram]

/-- For `λ > 0`, the drag `G + λI` is positive definite: `vᵀ(G+λI)v > 0` whenever `v` is nonzero below `d`. -/
theorem drag_posDef (d : Nat) (lam : Int) (hlam : 0 < lam) (rows : List Row) (v : Nat → Int)
    (k : Nat) (hk : k < d) (hv : v k ≠ 0) : 0 < quad d (drag lam rows) v v := by
  rw [drag_quad_eq]
  have h1 : 0 ≤ lsum rows (fun r => ip d r.1 v * ip d r.1 v) :=
    lsum_nonneg _ _ (fun r => sq_nn _)
  have h2 : 0 < ip d v v := by
    unfold ip
    exact sumR_pos d _ (fun i => sq_nn _) k hk (sq_pos hv)
  have := Int.mul_pos hlam h2
  omega

theorem drag_nonneg (d : Nat) (lam : Int) (hlam : 0 ≤ lam) (rows : List Row) (v : Nat → Int) :
    0 ≤ quad d (drag lam rows) v v := by
  rw [drag_quad_eq]
  have h1 : 0 ≤ lsum rows (fun r => ip d r.1 v * ip d r.1 v) :=
    lsum_nonneg _ _ (fun r => sq_nn _)
  have h2 : 0 ≤ ip d v v := sumR_nonneg d _ (fun i => sq_nn _)
  have := Int.mul_nonneg hlam h2
  omega

/-! ## Completing the square -/

/-- The normal equations `(G + λI)W* = b`, below `d`. -/
def Normal (d : Nat) (lam : Int) (rows : List Row) (Ws : Nat → Int) : Prop :=
  ∀ i, i < d → sumR d (fun j => drag lam rows i j * Ws j) = cross rows i

theorem lsum_comb {α : Type} (l : List α) (a b c e : α → Int) :
    lsum l (fun r => a r + b r - 2 * (c r - e r)) = lsum l a + lsum l b - 2 * (lsum l c - lsum l e) := by
  induction l with
  | nil => simp [lsum]
  | cons x l ih => simp only [lsum]; omega

theorem ip_split (d : Nat) (x W Ws : Nat → Int) :
    ip d x W = ip d x Ws + ip d x (fun i => W i - Ws i) := by
  unfold ip
  rw [← sumR_add]
  apply sumR_congr; intro i _; grind

theorem ip_split2 (d : Nat) (W Ws : Nat → Int) :
    ip d W W = ip d Ws Ws + 2 * ip d Ws (fun i => W i - Ws i) + ip d (fun i => W i - Ws i) (fun i => W i - Ws i) := by
  unfold ip
  have e : sumR d (fun i => W i * W i) =
      sumR d (fun i => Ws i * Ws i + 2 * (Ws i * (W i - Ws i)) + (W i - Ws i) * (W i - Ws i)) :=
    sumR_congr d _ _ (fun i _ => by grind)
  rw [e, sumR_add, sumR_add, sumR_smul]

/-- First-order condition: the normal equations give `⟨V, (G+λI)W*⟩ = ⟨b, V⟩` for every direction `V`. -/
theorem normal_first_order (d : Nat) (lam : Int) (rows : List Row) (Ws : Nat → Int)
    (hN : Normal d lam rows Ws) (V : Nat → Int) :
    lsum rows (fun r => ip d r.1 V * ip d r.1 Ws) + lam * ip d V Ws = lsum rows (fun r => r.2 * ip d r.1 V) := by
  have h1 : quad d (drag lam rows) V Ws = lin d (cross rows) V := by
    unfold quad lin
    apply sumR_congr; intro i hi
    rw [hN i hi]; grind
  rw [quad_drag, quad_gram, lin_cross] at h1
  exact h1

/-- **Completing the square.** If `(G + λI)W* = b` then for EVERY integer vector `W`,
`J(W) = J(W*) + (W−W*)ᵀ(G+λI)(W−W*)`. -/
theorem ridge_complete_square (d : Nat) (lam : Int) (rows : List Row) (Ws : Nat → Int)
    (hN : Normal d lam rows Ws) (W : Nat → Int) :
    J d lam rows W = J d lam rows Ws + quad d (drag lam rows) (fun i => W i - Ws i) (fun i => W i - Ws i) := by
  have fo := normal_first_order d lam rows Ws hN (fun i => W i - Ws i)
  rw [drag_quad_eq]
  unfold J
  have e : lsum rows (fun r => (r.2 - ip d r.1 W) * (r.2 - ip d r.1 W)) =
      lsum rows (fun r => (r.2 - ip d r.1 Ws) * (r.2 - ip d r.1 Ws)
        + ip d r.1 (fun i => W i - Ws i) * ip d r.1 (fun i => W i - Ws i)
        - 2 * (r.2 * ip d r.1 (fun i => W i - Ws i) - ip d r.1 (fun i => W i - Ws i) * ip d r.1 Ws)) :=
    lsum_congr _ _ _ (fun r => by rw [ip_split d r.1 W Ws]; grind)
  rw [e, lsum_comb, ip_split2 d W Ws]
  have sym : ip d (fun i => W i - Ws i) Ws = ip d Ws (fun i => W i - Ws i) := by
    unfold ip; apply sumR_congr; intro i _; grind
  rw [sym] at fo
  have e3 : lam * (ip d Ws Ws + 2 * ip d Ws (fun i => W i - Ws i) + ip d (fun i => W i - Ws i) (fun i => W i - Ws i)) =
      lam * ip d Ws Ws + 2 * (lam * ip d Ws (fun i => W i - Ws i)) + lam * ip d (fun i => W i - Ws i) (fun i => W i - Ws i) := by grind
  rw [e3]
  omega

theorem ridge_minimizer (d : Nat) (lam : Int) (hlam : 0 ≤ lam) (rows : List Row) (Ws : Nat → Int)
    (hN : Normal d lam rows Ws) (W : Nat → Int) : J d lam rows Ws ≤ J d lam rows W := by
  rw [ridge_complete_square d lam rows Ws hN W]
  have := drag_nonneg d lam hlam rows (fun i => W i - Ws i)
  omega

/-- Uniqueness among integer vectors: for `λ > 0`, any `W` that does as well as the normal-equation solution `W*`
equals it on every index below `d`. -/
theorem ridge_unique (d : Nat) (lam : Int) (hlam : 0 < lam) (rows : List Row) (Ws : Nat → Int)
    (hN : Normal d lam rows Ws) (W : Nat → Int) (hle : J d lam rows W ≤ J d lam rows Ws) :
    ∀ i, i < d → W i = Ws i := by
  intro i hi
  by_cases heq : W i = Ws i
  · exact heq
  exfalso
  have hne := heq
  have hv : (fun i => W i - Ws i) i ≠ 0 := by simp only; omega
  have := drag_posDef d lam hlam rows (fun i => W i - Ws i) i hi hv
  have := ridge_complete_square d lam rows Ws hN W
  omega

/-- Two integer solutions of the normal equations agree below `d` (for `λ > 0`): the ridge head is a function of
`(G, b)` alone. -/
theorem normal_solution_unique (d : Nat) (lam : Int) (hlam : 0 < lam) (rows : List Row) (W1 W2 : Nat → Int)
    (h1 : Normal d lam rows W1) (h2 : Normal d lam rows W2) : ∀ i, i < d → W1 i = W2 i := by
  have a := ridge_minimizer d lam (by omega) rows W1 h1 W2
  have b := ridge_minimizer d lam (by omega) rows W2 h2 W1
  exact ridge_unique d lam hlam rows W2 h2 W1 (by omega)

/-- The normal equations and the minimizer depend on the data only through the statistics: if two datasets agree on
`(G, b)` below `d`, a vector solves one iff it solves the other. -/
theorem normal_depends_only_on_stats (d : Nat) (lam : Int) (rows1 rows2 : List Row)
    (hG : ∀ i j, i < d → j < d → gram rows1 i j = gram rows2 i j)
    (hb : ∀ i, i < d → cross rows1 i = cross rows2 i) (W : Nat → Int)
    (h : Normal d lam rows1 W) : Normal d lam rows2 W := by
  intro i hi
  rw [← hb i hi, ← h i hi]
  apply sumR_congr; intro j hj
  simp only [drag]
  rw [hG i j hi hj]

end GramExact

#print axioms GramExact.gram_append
#print axioms GramExact.gram_perm
#print axioms GramExact.stats_remove_row
#print axioms GramExact.ridge_sufficiency
#print axioms GramExact.ridge_depends_only_on_stats
#print axioms GramExact.drag_posDef
#print axioms GramExact.ridge_complete_square
#print axioms GramExact.ridge_minimizer
#print axioms GramExact.ridge_unique
#print axioms GramExact.normal_solution_unique
#print axioms GramExact.normal_depends_only_on_stats
