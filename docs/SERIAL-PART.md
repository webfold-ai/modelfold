> **Preview build. Unreviewed numbers.** Measurements in this document are not peer reviewed and are not backed by a claim row with a receipt, a control and a same-data baseline unless a link here says so. Comparisons with third-party models or published leaderboards are unverified. Research code, no stability, compatibility or support guarantee.

# Where the serial part of the streaming count-model fold is

The question: `fold_scale --bytes 16000000 --order 6 --path stream` on 1, 2, 3, 4 pinned cores was measured (webtrainer
`docs/LAWS.md`, `scal/threads.log`, n=3) at 9.91, 5.51, 5.23, 4.85 s, about 2.0x on 4 cores, an Amdahl serial fraction of
roughly 0.3 to 0.5, and nobody knew which phase was serial. This document attributes it phase by phase, from clocks
inside the fold, and says what was and was not changed.

Short answer, measured below: **the freeze (`into_reader`) is the serial part.** It takes about 1.8 s at 1 core and
about 1.8 s at 4 cores (1.05x), which is about 13 points of the ~15-point serial fraction measured here. The
partition phase is the second, much smaller, contribution (a load imbalance, partly fixed). Accumulate and link join,
the two phases that look serial in the code, scale 4.2x on 4 cores. Reading the file is 0.1% of the run.

## The phases

`TokenCountLM::fold_phases()` returns a `FoldPhases` (wall-clock seconds, summed over the model's folds and merges):

| key | what it times | threads |
|---|---|---|
| `phase_read_seconds` | `Read::read` into the chunk buffer in `fold_stream` (includes the buffer `resize`); on the resident-buffer paths, `fold_scale` times its own file read | 1 (calling thread) |
| `phase_partition_seconds` | generating every position's keys into per-chunk, per-shard bins | parallel over queue entries |
| `phase_accumulate_seconds` | draining the count bins into the 64 shards | parallel over shards |
| `phase_link_seconds` | draining the `(order, context) -> continuation` bins into the link tables | parallel over shards |
| `phase_free_seconds` | dropping the bins after a batch (added: not in the brief, but it is on the calling thread and is visible at 1 core) | 1 |
| `phase_merge_seconds` | `merge` / `merge_any_order` (only `--check-merge` calls it; zero on a plain fold) | parallel over shards |
| `phase_freeze_seconds` | `into_reader` (= `freeze_seconds`) | 1, see below |
| `phase_score_seconds` | `reader.bits_per_byte` on the held-out text | 1 |
| `phase_other_seconds` | `train_seconds + freeze_seconds` minus read, partition, accumulate, link, free and freeze | |

The accounting check: `read + partition + accumulate + link + free + freeze + other = train_seconds + freeze_seconds` by
construction of `other`; the check is that `other` is non-negative (to 1 ms) and at most
`max(0.05 s, 2% of train + freeze)`, reported as `phase_sum_ok` (and `phase_tolerance_seconds`). Merge and score run
after the freeze, so they are reported but are not part of that sum. The `serial` path is one `fold_range` call with no
batches; it is not instrumented, its fold lands in `other` and `phase_checked` is `false`.

All 11 runs in the table below passed the check with `phase_other_seconds` between 0.0005 and 0.0011 s (0.02% of the
run), against a tolerance of 0.10 to 0.30 s. One earlier 8M-byte run straight after a container restart reported
`other` 0.32 s ("EXCEEDED") with `read` 0.37 s: that was a cold page cache on the first read of enwik8, not an
untimed phase; with the file cached `read` is 0.007 s and `other` is 0.001 s.

### The timing does not change the model, and costs nothing measurable

* `bits_per_byte` on enwik8 first 8,000,000 bytes, order 6, held-out 4,000,000 bytes, `--path stream`: the binary built
  from the tree before this change prints `2.129298930582337`; the instrumented binary prints `2.129298930582337`
  (identical to the last digit, and `--check-merge 4` reported `merge_exact: true`). On the 16M-byte runs below, the
  pre-change binary, the instrumented one and the batching change all print `1.969492189582168` (1M held-out bytes).
* The clocks are `Instant::now()` pairs per batch, not per key or byte: about 5 reads of the clock per batch, 26 batches
  per 16M bytes (50 after the batching change below), so 130 to 250 clock reads in a 5 s run, microseconds in all.
  Measured A/B at 4 cores, `train_seconds` for the pre-change binary: 3.01, 3.18; instrumented: 3.32, 3.19, 3.16. That
  difference is inside the run-to-run spread of this shared box (about 0.15 s), not an overhead.
* `cargo test --lib countlm`: 51 tests (the 50 that existed plus `fold_phases_observe_without_changing_the_model`,
  which checks the streamed fold equals the serial fold bit for bit with the clocks on, that the phases sum to no more
  than the call's wall time, and that only `merge` moves the merge clock).

## Measurement

Build `RUSTFLAGS='-C target-cpu=x86-64-v3'`, release. Data: enwik8, `--bytes 16000000 --order 6 --path stream`,
`taskset -c 0` and `taskset -c 0-3`, every run under `flock` on the shared measure lock, file read into the page cache
beforehand. The held-out suffix was 1,000,000 bytes (`--held-bytes 1000000`) for all runs but two of the 1-core
"before" runs, which used the default 4,000,000 (it only changes `score`; every fold phase is independent of it).

**The box is shared with other jobs and another agent builds on it in parallel; these timings are noisy.** The lock
serialises measurements, not builds: my own `cargo build` of the after-binary ran while a before-run was queued, and
other agents' builds run unlocked. A 1-core pinned run shares core 0 with whatever else is scheduled there. I give the
mean and the spread (min to max) of n=3 for the 4-core rows and the 1-core "before" row, and n=2 for the 1-core "after"
row (the lock was held for over an hour by another job's 30,000-step training run, which limited how many reps fit).
The LAWS.md numbers were taken on another occasion; here the 1-core fold is slower (about 13.5 to 14.8 s against 9.9 s)
while the 4-core one matches (4.9 to 5.2 s against 4.85 s), so the speedup here is 2.8x, not 2.0x, and the serial
fraction is smaller (below). A 1-core run on a core that other jobs also use would produce exactly that.

### Before (the code as merged, with the clocks added): seconds, mean (min to max)

| phase | 1 core (n=3) | 4 cores (n=3) | speedup | at 4 cores, above the ideal T1/4 |
|---|---|---|---|---|
| read | 0.007 | 0.007 | | 0.005 |
| partition | 2.15 (2.08 to 2.26) | 0.87 (0.86 to 0.88) | 2.5x | +0.33 |
| accumulate | 5.80 (5.60 to 6.16) | 1.37 (1.31 to 1.44) | 4.2x | -0.08 |
| link join | 4.01 (3.92 to 4.18) | 0.95 (0.91 to 1.01) | 4.2x | -0.05 |
| free | 0.126 (0.123 to 0.129) | 0.026 (0.011 to 0.041) | 4.8x | -0.005 |
| **freeze** | **1.90 (1.72 to 2.11)** | **1.82 (1.71 to 1.91)** | **1.05x** | **+1.34** |
| other | 0.001 | 0.001 | | |
| **train + freeze** | **13.99 (13.53 to 14.84)** | **5.04 (4.89 to 5.24)** | **2.8x** | **+1.54** |
| (merge) | 0 | 0 | | |
| (score, 1M held-out bytes) | 4.6 (n=1; 17.5 and 17.8 at 4M) | 4.4 to 4.6 | 1.0x | |

The ideal for a perfectly parallel phase is T1/4; the last column is the 4-core time minus that. Amdahl:
`T4 - T1/4 = 0.75 * s * T1` gives `s = 1.54 / (0.75 * 13.99) = 0.147`. Per phase: freeze **0.128**, partition **0.032**,
accumulate and link join about **-0.013** together (they run slightly better than 4x, which is cache and hash-table
locality on smaller per-core working sets, not a violation), read and free about 0. The freeze is 87% of the serial
excess.

### After (partition batching fix, below)

| phase | 1 core (n=2) | 4 cores (n=3) |
|---|---|---|
| read | 0.007 | 0.007 |
| partition | 1.86 (1.83 to 1.88) | 0.73 (0.70 to 0.76) |
| accumulate | 6.05 (5.94 to 6.15) | 1.43 (1.37 to 1.47) |
| link join | 4.20 (4.14 to 4.27) | 1.00 (0.95 to 1.02) |
| free | 0.113 | 0.017 (0.014 to 0.021) |
| freeze | 1.72 (1.68 to 1.75) | 1.75 (1.73 to 1.77) |
| train + freeze | 13.94 (13.72 to 14.17) | 4.93 (4.79 to 5.05) |
| batches | 50 | 50 |

Partition at 4 cores drops from 0.87 to 0.73 s (-16%, outside the spread of either set), (the 1-core partition also dropped, 2.15 to 1.86 s, from the smaller batches fitting cache better, so the partition
speedup stays about 2.5x), and total 4-core time from 5.04 to 4.93 s, which is
inside the spread: the change is real in the phase it targets and small in the total. The 1-core total is unchanged
(13.99 vs 13.94). The model is identical: `bits_per_byte` `1.969492189582168` before and after, 1M held-out bytes.

## What was found, by phase

* **read: 0.1%, not worth a prefetch thread.** The brief's example (a reader thread prefetching the next chunk while
  the current one is partitioned) was considered and not built: with the file in the page cache the whole read phase is
  0.007 s of 5.0 s. A prefetcher would also need `R: Send` on `fold_stream` or a second entry point, double the chunk
  buffer (8 MB), and can save at most those 7 ms. On a cold disk it would matter (the one cold read measured 0.37 s for
  8 MB after a restart), but that is I/O wait, not the serial fraction measured here. The measurement says to document it
  and stop.
* **partition: a real but small imbalance, fixed.** `fold_ranges_par_t` splits the batch's key budget (2M keys) into
  queue entries of `piece = budget / order / threads` positions, so that the four partition tasks are equal. When the
  budget had less than one position left (`1,999,992` of `2,000,000` keys after four entries at order 6) the old code
  pushed a fifth entry of a whole budget (`333,333` positions, four times the others), which ran on one core while the
  other three waited; only the last entry's size mattered, so partition ran at about 2.0x of 4 (measured 2.5x). The fix
  closes the batch instead (a single `drain_ranges` and `continue`, when the queue is non-empty and the budget
  remainder is under one position). It changes batching only: counts commute and every key still sees its joins in
  position order. Batches go from 26 to 50 for 16M bytes; each is smaller, so each of the drains pays its fork/join
  barrier once more (visible as accumulate +0.07 s and link +0.04 s at 4 cores, within spread). Partition is still not
  perfect (2.5x, not 4x) because each batch is 4 tasks of 83k positions with a join at the end and a serial `collect`
  of the bins; a persistent pipeline would fix that and is not cheap.
* **accumulate and link join: parallel in practice (4.2x).** They are drained per shard (64 shards, `par_iter_mut`), so
  there is no serial piece. The link join is a second parallel pass in `apply_bins`, not a serial loop.
* **free: 0.5% at 4 cores**, on the calling thread; negligible.
* **freeze: the serial part.** `into_reader` walks the 64 shard tables with one thread, counts the counts-of-counts,
  builds the `dist` and `cont` row vectors with a hash-table lookup per context into the link, and then
  `Lane::build`s them. 1.7 to 2.1 s at 1 core, 1.7 to 1.9 s at 4 cores: it does not speed up at all. It scales with the
  number of table entries, not directly with the corpus length.
  **Not implemented.** Parallelising it is not cheap and not obviously result-preserving: the row vectors are pushed in
  table-iteration order into `Lane::build`, whose tie behaviour with equal keys decides the lane layout and so every read;
  parallel shard walks would need a proof (or a test over `size_bytes` and every `dist`) that the build is
  order-insensitive, plus the same for `kn_discounts` totals (those are integer sums, so they are safe). It is the
  single largest lever, about 1.3 s of the 5.0 s at 4 cores, and it should be done as its own change with the exactness
  tests (`into_reader_equals_reader_bit_for_bit`, bits per byte bit-identical, `--check-merge`).

## What remains

1. **Freeze** (87% of the serial excess, 0.13 of 0.15 serial fraction): needs a parallel `into_reader`. Measured share
   above; sub-phases (the counts-of-counts walk, the row build, `Lane::build`) are not separated yet, and that split is
   the first thing to measure.
2. **Score** is also single-threaded: 4.4 to 4.6 s per 1,000,000 held-out bytes (17.5 to 17.8 s per 4,000,000), as long
   as the whole fold at 4 cores. It is outside `train_seconds + freeze_seconds`, so it is not in the serial fraction
   above, but it is the dominant wall time of a `fold_scale` run (and of any sweep that scores on 4M bytes). The
   held-out text could be split across threads with per-chunk sums combined in order (needs care so the `f64` total is
   bit-identical; the per-token `p` values are independent).
3. **Partition** barrier per batch (2.5x of 4): a persistent worker pipeline or larger batches (more transient memory:
   the 2M-key budget was chosen to bound peak RSS, see `SCALING-LIMITS.md`).

## Caveats

* Shared box; spreads are given, n is 3 (2 for the 1-core "after" row), and the "before" and "after" were not
  interleaved run for run. The 4-core before/after total difference (5.04 vs 4.93 s) is inside the spread; only the
  partition phase change (0.87 to 0.73 s) is outside it.
* The 1-core row is slower than the earlier LAWS.md figure and may include contention on core 0.
* Phase clocks are wall-clock on the calling thread: `partition` and the drains are the elapsed time of a parallel
  region, not CPU time summed over threads, so they show where the wall time goes, not where the CPU goes.
* Release builds were used for `cargo test --lib countlm` (debug assertions off) because that is what the shared target
  directory had built; the one failure in the first run (`seed_roundtrip`) was a missing `target/` directory under the
  private build copy (the test writes beside the manifest), unrelated to this change, and passed with the directory
  present.
* `rustfmt --check` on `src/arch.rs` and `examples/fold_scale.rs` reports no `Diff in` lines; running it from `src/lib.rs`
  follows the module tree and reports one in `src/auto/mod.rs`, which this change does not touch.
