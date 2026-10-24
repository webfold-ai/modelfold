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
