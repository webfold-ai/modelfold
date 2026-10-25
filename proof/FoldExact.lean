/-!
# Exact count merge, unlearn and shard boundaries

Core Lean only (no Mathlib). Models the count half of `modelfold::countlm` / `TokenCountLM`: a model's state is a
table from n-gram keys to integer counts, trained by adding one to the count of every length-`n` window of the
text, and merged by adding tables.

* `count_append`, `count_perm`: counts of a concatenation are the sum of counts, and do not depend on order.
  This is why shard tables merge exactly and in any order.
* `unfold_merge`: subtracting a shard's table from the merged table gives back the other shard's table. This is
  exact unlearn for the counts, over the integers.
* `windows_append`: **the shard-boundary law.** The windows of `A ++ B` are the windows of `A`, then the windows that
  cross the boundary, then the windows of `B`; the crossing ones are exactly the windows of the last `n - 1` symbols of `A`
  followed by the first `n - 1` of `B`. So folding two shards as independent byte streams LOSES exactly those crossing
  windows, and a shard fold that is given `n - 1` symbols of overlap loses nothing (`shard_counts`).
* `bump_no_overflow`: a count never exceeds the number of windows folded, so a 63-bit counter is safe below 2^63 windows.

What this file does NOT prove: that the Rust `CountLM`/`TokenCountLM` implements these definitions (it does not model
hashed context keys, the link table, or canonicalization, each of which the Rust code treats separately); anything about
the Kneser-Ney reader; anything about generalization or quality; anything about floating point (the ridge `Gram` is
accumulated in `f64` in `foldtrain.rs`, so its merge is exact only up to round-off, and nothing here covers that).
-/

set_option linter.unusedSimpArgs false

namespace FoldExact

/-- All length-`n` windows of a list, in order of start position. -/
def windows (n : Nat) : List Nat → List (List Nat)
  | [] => []
  | x :: xs => if (x :: xs).length < n then [] else (x :: xs).take n :: windows n xs

/-- A table of integer counts. -/
abbrev Counts := List Nat → Int

def zero : Counts := fun _ => 0
def bump (w : List Nat) (c : Counts) : Counts := fun j => if j = w then c j + 1 else c j

/-- Train: add one for every window. -/
def trainWindows (ws : List (List Nat)) : Counts := ws.foldl (fun c w => bump w c) zero

def merge (a b : Counts) : Counts := fun j => a j + b j
def unfold (a b : Counts) : Counts := fun j => a j - b j

theorem trainWindows_eq_count (ws : List (List Nat)) : ∀ k, trainWindows ws k = (ws.count k : Int) := by
  have gen : ∀ (ws : List (List Nat)) (c : Counts) (k : List Nat),
      (ws.foldl (fun c w => bump w c) c) k = c k + (ws.count k : Int) := by
    intro ws
    induction ws with
    | nil => intro c k; simp
    | cons w ws ih =>
      intro c k
      rw [List.foldl_cons, ih]
      by_cases h : w = k
      · subst h; simp [bump]; omega
      · have h2 : ¬ k = w := fun e => h e.symm
        simp [bump, h, h2]
  intro k
  have := gen ws zero k
  simpa [trainWindows, zero] using this

/-- Counts of a concatenation are the merge of the counts. -/
theorem count_append (xs ys : List (List Nat)) :
    trainWindows (xs ++ ys) = merge (trainWindows xs) (trainWindows ys) := by
  funext k
  simp [merge, trainWindows_eq_count, List.count_append]

/-- Counts do not depend on the order the windows are seen in. -/
theorem count_perm (xs ys : List (List Nat)) (h : List.Perm xs ys) : trainWindows xs = trainWindows ys := by
  funext k
  simp [trainWindows_eq_count, h.count_eq]

theorem merge_comm (a b : Counts) : merge a b = merge b a := by
  funext k; simp only [merge]; omega

theorem merge_assoc (a b c : Counts) : merge (merge a b) c = merge a (merge b c) := by
  funext k; simp only [merge]; omega

/-- Subtracting one shard from the merged table leaves the other shard's table: exact unlearn over the integers. -/
theorem unfold_merge (a b : Counts) : unfold (merge a b) b = a := by
  funext k; simp only [unfold, merge]; omega

theorem merge_unfold (a b : Counts) : merge (unfold a b) b = a := by
  funext k; simp only [unfold, merge]; omega

/-- No count exceeds the number of windows folded, so a signed 64-bit counter cannot overflow below 2^63 windows. -/
theorem bump_no_overflow (ws : List (List Nat)) (k : List Nat) :
    0 ≤ trainWindows ws k ∧ trainWindows ws k ≤ ws.length := by
  rw [trainWindows_eq_count]
  have := List.count_le_length (a := k) (l := ws)
  omega

/-! ## Shard boundaries -/

/-- Windows of `A ++ B` that start in `A` but do not fit inside it: the windows of the last `n - 1` symbols of `A`
followed by the first `n - 1` of `B`. -/
def crossing (n : Nat) (A B : List Nat) : List (List Nat) :=
  windows n (A.drop (A.length - (n - 1)) ++ B.take (n - 1))

theorem windows_short (n : Nat) : ∀ xs : List Nat, xs.length < n → windows n xs = [] := by
  intro xs
  cases xs with
  | nil => intro _; rfl
  | cons x xs => intro h; simp only [windows]; rw [if_pos h]

theorem windows_cons_long (n x : Nat) (xs : List Nat) (h : ¬ (x :: xs).length < n) :
    windows n (x :: xs) = (x :: xs).take n :: windows n xs := by
  simp only [windows]; rw [if_neg h]

theorem take_append_take (n m : Nat) (X B : List Nat) (h : n - X.length ≤ m) :
    (X ++ B.take m).take n = (X ++ B).take n := by
  simp only [List.take_append, List.take_take]
  have : min (n - X.length) m = n - X.length := by omega
  rw [this]

/-- The shard-boundary law. -/
theorem windows_append (n : Nat) (hn : 1 ≤ n) :
    ∀ A B : List Nat, windows n (A ++ B) = windows n A ++ crossing n A B ++ windows n B := by
  intro A B
  induction A with
  | nil =>
    have hB : windows n (B.take (n - 1)) = [] := windows_short n _ (by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega)
    simp [crossing, hB, windows]
  | cons a A ih =>
    by_cases hA : A.length + 1 < n
    · -- the shard so far is too short to hold a window
      have hwA : windows n (a :: A) = [] := windows_short n _ (by simpa using hA)
      have hwA' : windows n A = [] := windows_short n _ (by omega)
      have hc1 : crossing n (a :: A) B = windows n (a :: (A ++ B.take (n - 1))) := by
        have : (a :: A).drop ((a :: A).length - (n - 1)) = a :: A := by
          have : (a :: A).length - (n - 1) = 0 := by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega
          rw [this]; rfl
        show windows n ((a :: A).drop ((a :: A).length - (n - 1)) ++ B.take (n - 1)) = _
        rw [this]; rfl
      have hc2 : crossing n A B = windows n (A ++ B.take (n - 1)) := by
        have : A.drop (A.length - (n - 1)) = A := by
          have : A.length - (n - 1) = 0 := by omega
          rw [this]; rfl
        simp [crossing, this]
      by_cases hAB : A.length + 1 + B.length < n
      · have hBn : B.take (n - 1) = B := by
          apply List.take_of_length_le; omega
        have hw1 : windows n (a :: (A ++ B)) = [] := windows_short n _ (by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega)
        have hw2 : windows n (a :: (A ++ B.take (n - 1))) = [] := by
          rw [hBn]; exact windows_short n _ (by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega)
        have hwB : windows n B = [] := windows_short n _ (by omega)
        simp [hwA, hc1, hw1, hw2, hwB]
      · have hlen : ¬ (a :: (A ++ B)).length < n := by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega
        have hlen2 : ¬ (a :: (A ++ B.take (n - 1))).length < n := by
          simp only [List.length_cons, List.length_append, List.length_take]; omega
        have ih' := ih
        rw [hwA', hc2] at ih'
        simp only [List.nil_append] at ih'
        have hcons : windows n (a :: A ++ B) =
            (a :: (A ++ B)).take n :: windows n (A ++ B) := by
          exact windows_cons_long n a (A ++ B) hlen
        have hcons2 : windows n (a :: (A ++ B.take (n - 1))) =
            (a :: (A ++ B.take (n - 1))).take n :: windows n (A ++ B.take (n - 1)) := by
          exact windows_cons_long n a (A ++ B.take (n - 1)) hlen2
        have htk : (a :: (A ++ B.take (n - 1))).take n = (a :: (A ++ B)).take n := by
          have := take_append_take n (n - 1) (a :: A) B (by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega)
          simpa using this
        rw [hcons, ih', hwA, hc1, hcons2, htk]
        simp
    · -- the shard so far already holds a window starting at its first symbol
      have hA' : n ≤ A.length + 1 := by omega
      have hwA : windows n (a :: A) = (a :: A).take n :: windows n A := by
        have : ¬ (a :: A).length < n := by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega
        exact windows_cons_long n a A this
      have hlen : ¬ (a :: (A ++ B)).length < n := by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega
      have hcons : windows n (a :: A ++ B) = (a :: A).take n :: windows n (A ++ B) := by
        have hh : (a :: (A ++ B)).take n = (a :: A).take n := by
          have : (a :: A ++ B).take n = (a :: A).take n := List.take_append_of_le_length (by simpa using hA')
          simpa using this
        have h2 := windows_cons_long n a (A ++ B) hlen
        rw [hh] at h2
        exact h2
      have hc : crossing n (a :: A) B = crossing n A B := by
        have : (a :: A).drop ((a :: A).length - (n - 1)) = A.drop (A.length - (n - 1)) := by
          have : (a :: A).length - (n - 1) = (A.length - (n - 1)) + 1 := by simp only [List.length_cons, List.length_append, List.length_take, List.length_nil]; omega
          rw [this]; rfl
        show windows n ((a :: A).drop ((a :: A).length - (n - 1)) ++ B.take (n - 1)) = windows n (A.drop (A.length - (n - 1)) ++ B.take (n - 1))
        rw [this]
      rw [hcons, ih, hwA, hc]
      simp

theorem windows_length (n : Nat) (hn : 1 ≤ n) :
    ∀ xs : List Nat, (windows n xs).length = xs.length + 1 - n := by
  intro xs
  induction xs with
  | nil => simp [windows]; omega
  | cons x xs ih =>
    by_cases h : (x :: xs).length < n
    · simp only [windows]; rw [if_pos h]; simp only [List.length_nil, List.length_cons] at h ⊢; omega
    · have := windows_cons_long n x xs h
      rw [this]; simp only [List.length_cons] at h ih ⊢; omega

/-- At most `n - 1` windows cross any one boundary. -/
theorem crossing_length_le (n : Nat) (hn : 1 ≤ n) (A B : List Nat) : (crossing n A B).length ≤ n - 1 := by
  unfold crossing
  rw [windows_length n hn]
  simp only [List.length_append, List.length_drop, List.length_take]
  omega

/-- The counts of the whole text are the merge of the counts of its parts and of the windows that cross the
boundary. -/
theorem whole_counts (n : Nat) (hn : 1 ≤ n) (A B : List Nat) :
    trainWindows (windows n (A ++ B)) =
      merge (merge (trainWindows (windows n A)) (trainWindows (crossing n A B))) (trainWindows (windows n B)) := by
  rw [windows_append n hn, count_append, count_append]

/-- Folding two shards as independent streams and merging loses exactly the crossing windows, and nothing else:
removing the independent merge from the whole leaves the table of the crossing windows. -/
theorem independent_shards_lose_exactly_the_crossing (n : Nat) (hn : 1 ≤ n) (A B : List Nat) :
    unfold (trainWindows (windows n (A ++ B)))
        (merge (trainWindows (windows n A)) (trainWindows (windows n B)))
      = trainWindows (crossing n A B) := by
  rw [whole_counts n hn]
  funext k
  simp only [unfold, merge]
  omega

/-- A shard fold that is given the last `n - 1` symbols of the previous shard as context, and counts only windows
that END in its own symbols, recovers the crossing windows, so the merged table equals the whole. Here the two
pieces are the shard `B` folded alone and the crossing windows folded from the overlap. -/
theorem overlapped_shards_exact (n : Nat) (hn : 1 ≤ n) (A B : List Nat) :
    trainWindows (windows n (A ++ B)) =
      merge (merge (trainWindows (windows n A)) (trainWindows (windows n B))) (trainWindows (crossing n A B)) := by
  rw [whole_counts n hn]
  funext k
  simp only [merge]
  omega

end FoldExact
