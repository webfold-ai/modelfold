# proof

Lean 4 (core only, no Mathlib; checked with `leanprover/lean4:v4.30.0-rc2`, `lean FoldExact.lean`, no `sorry`, no axioms).

`FoldExact.lean` is about the count half of `countlm` and `token_countlm`:

| theorem | says |
|---|---|
| `count_append`, `count_perm`, `merge_assoc`, `merge_comm` | counts of a concatenation are the sum of the counts, in any order |
| `unfold_merge`, `merge_unfold` | subtracting a shard from the merged table leaves the other shard: exact unlearn over the integers |
| `bump_no_overflow` | no count exceeds the number of windows folded, so an `i64` counter is safe below 2^63 windows |
| `windows_append` | the windows of `A ++ B` are the windows of `A`, the crossing windows, then the windows of `B` |
| `crossing_length_le` | at most `n - 1` windows cross a boundary |
| `independent_shards_lose_exactly_the_crossing` | folding two shards as independent byte streams and merging loses exactly the crossing windows |
| `overlapped_shards_exact` | adding the crossing windows back gives the whole table |

The Rust `fold_range` reads its context from the full token array, so a shard folded from a resident array already
includes the crossing windows; the theorem is what a shard fold over separate streams (separate files, separate machines)
must do to stay exact.

Not covered, on purpose: hashed context keys (orders above 8 in `CountLM`, 37-bit context hashes in `TokenCountLM`, so
counts stay additive but can collide), the `link` table (never unfolded in `TokenCountLM`), canonicalization, the
Kneser-Ney read, floating point (the ridge Gram in `foldtrain.rs` is accumulated in `f64`, so its merge and unfold are exact
only up to round-off), and anything about quality or generalization. The theorems the research drafts cite as
`Train.streaming_law`, `ridgeHead_unique` and `suffix_keys_form_a_filtration` are not in this repository.

## GramExact.lean and WorkModel.lean

Same toolchain (`lean GramExact.lean`, `lean WorkModel.lean`, exit 0, no `sorry`, no declared axioms; `#print axioms` at the
end of each file shows only `propext`, `Quot.sound` and, where `grind` is used, `Classical.choice`, which are Lean's standard
axioms). `GramExact.lean` models the Gram `U = XᵀX`, cross term `C = XᵀY` and ridge solve of `foldtrain.rs` for a scalar
output over INTEGER data, integer `λ` and integer weight vectors. `WorkModel.lean` is an operation-count model.

| theorem | file | plain statement | analogue of the drafts' cited name |
|---|---|---|---|
| `gram_append`, `cross_append`, `sumsq_append`, `gram_merge`, `cross_merge` | GramExact | Gram, cross term and `Σy²` of a concatenation are the sums of the parts (shard merge) | `Train.streaming_law` |
| `gram_perm`, `cross_perm`, `sumsq_perm` | GramExact | the statistics are invariant under any reordering of the rows | `normal_equations_order_free` |
| `gram_unfold`, `cross_unfold`, `sumsq_unfold`, `stats_remove_row` | GramExact | subtracting a shard (or one row, anywhere in the list) from the total leaves exactly the rest, over the integers | exact unlearn (`FoldTrainer::unfold`) |
| `ridge_sufficiency` | GramExact | `Σ(y−⟨x,W⟩)² + λ⟨W,W⟩ = ⟨W,GW⟩ − 2⟨b,W⟩ + Σy² + λ⟨W,W⟩` | sufficiency half of `normal_equations_order_free` |
| `ridge_depends_only_on_stats`, `normal_depends_only_on_stats` | GramExact | datasets with equal `(G, b, Σy²)` below `d` have the same objective at every `W` and the same normal-equation solutions | same |
| `drag_posDef` (and `drag_quad_eq`, `drag_nonneg`) | GramExact | for `λ > 0`, `vᵀ(G+λI)v > 0` for `v` nonzero below `d`; it equals `Σ⟨x,v⟩² + λ⟨v,v⟩` | `Train.drag_posDef` |
| `ridge_complete_square` | GramExact | if `(G+λI)W* = b` then `J(W) = J(W*) + (W−W*)ᵀ(G+λI)(W−W*)` for every integer `W` | core of `Train.ridgeHead_unique` |
| `ridge_minimizer`, `ridge_unique`, `normal_solution_unique` | GramExact | for `λ > 0` an integer solution `W*` minimizes `J` over integer vectors, any `W` with `J(W) ≤ J(W*)` equals `W*`, and two integer solutions of the normal equations coincide | `Train.ridgeHead_unique`, integer-domain version only |
| `accCost_add`, `sharded_total` | WorkModel | fold cost is additive over a split of the rows; sharding does the same accumulation plus one merge and one solve | cost side of `streaming_law` |
| `fold_one_row`, `mergeCost_per_shard`, `merge_shard_eq_row` | WorkModel | fold or unfold of one row costs `d² + d·out`; merging a shard costs `d² + d·out`, with no `N` in it | (`TrainingBudget`, merge cost only) |
| `foldCost_mono_N`, `sgdCost_mono_N`, `sgdCost_mono_K`, `sgdCost_mono_P`, `sgd_grows_per_epoch` | WorkModel | both counts are monotone in `N`; the SGD lower bound is monotone in `K` and `P` and grows by `N·P` per extra epoch; the fold has no epoch count | (`TrainingBudget`, arithmetic part) |
| `breakeven_iff`, `fold_cheaper_when`, `fold_not_cheaper_when`, `payback_rows` | WorkModel | `fold ≤ sgd ⇔ N·(d²+d·out) + (d³+d²·out) ≤ N·K·P`; the fold is no dearer once SGD's per-row cost `K·P` exceeds the fold's and `N` pays back the solve; if `K·P ≤ d²+d·out` the fold is dearer | (`TrainingBudget`, break-even part) |

The names in the last column are the drafts' labels for results proved in a private repository that is not available here. These
are re-proofs of what is provable in core Lean from the descriptions, not that repository's statements; a draft that cites
those names should cite these files only for the statements in the table above.

### Not proved, and why

* **Real or rational domain.** All of `GramExact` is over `Int`. The theorems say: IF the normal equations have an integer
  solution it is the unique integer minimizer, and the completing-the-square identity holds for all integer `W`. Existence of a
  solution (invertibility of `G+λI`), and "unique minimizer over the reals" (`W = (G+λI)⁻¹b` is generally rational), need
  rational arithmetic and a solver; not done. The identities are polynomial, so the proofs should transfer to any commutative
  ring, but that transfer is not formalized.
* **Vector-valued output** (`out > 1`): each output column is an independent scalar problem of the proved form; not stated
  as a theorem.
* **Generalization and sample complexity.** No statement about error on unseen data, rates in `N`, or how many rows
  are enough. The theorems are about the training objective on the given rows.
* **Floating point.** `foldtrain.rs` accumulates in `f64`, and its Cholesky has a jitter fallback; merge and unfold are exact only up
  to round-off, and the Cholesky solve of a numerically near-singular drag is not covered. Nothing here bounds round-off.
* **That the Rust implements these definitions** (bias augmentation, backends, row-major layout): checked by tests, not proved.
* **Any quality, accuracy, perplexity, energy or dollar claim.** `WorkModel` counts multiply-adds under two stated assumptions.
  It says nothing about whether the fold-trained model is as good as a gradient-trained one, defines no cost per unit of quality,
  and prices nothing; multiply-adds are not seconds. Those are empirical questions.
* **Nonconvex layers.** The fold is exact for a ridge head on fixed features, because the objective is a convex quadratic.
  Nothing here extends to training nonconvex layers (the features themselves, attention, deep stacks), where no such
  sufficient-statistics identity is claimed.
* **The `WorkModel` assumptions themselves.** The `K·N·P` lower bound for SGD and the `N·d²` Gram count are modeling choices;
  the fold and the SGD model may be fitting different things (a head on fixed features versus the whole network).

### Cloud check

With an Apeiron checkout containing `tools/cloud-proof/core`, set `APEIRON_HOME`
to its absolute path. Run `proof/check-core.sh --install` once, then
`proof/check-core.sh` offline. With the pinned Lean already on PATH,
`proof/check-core.sh --local` runs the same sequential checks.
This checks the core models only. It does not establish a Rust refinement.
The core check includes FoldExact, GramExact and WorkModel. GramVt needs Mathlib.
