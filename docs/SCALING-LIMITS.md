> **Preview build. Unreviewed numbers.** Measurements in this document are not peer reviewed and are not backed by a claim row with a receipt, a control and a same-data baseline unless a link here says so. Comparisons with third-party models or published leaderboards are unverified. Research code, no stability, compatibility or support guarantee.

# Scaling limits of the byte-level count model path

Scope: `TokenCountLM` (vocab 256, `src/arch.rs` `token_countlm`) and the byte `CountLM` (`src/countlm.rs`).
Everything below was MEASURED on this machine (4 vCPU, 15 GB RAM, shared with other jobs) on the first N bytes of
enwik8 (the standard 100,000,000-byte file) with the held-out set fixed to the LAST 5,000,000 bytes (every run passed `--held-bytes 5000000` explicitly: the logged
`held_bytes` is 5000000 in all 112 lines of the raw logs; the `fold_scale` default is 4,000,000, which is what `GRADIENT-BASELINE.md` used, so
bits per byte in the two documents are on different suffixes and are not directly comparable). Unmeasured
statements are labelled as extrapolation or as "not fixed". This is not a cloud bill and none of the seconds are a
cost figure.

## What was changed

| # | Limit found by reading the source | Change | Evidence |
|---|---|---|---|
| 1 | `Lane::build` summed duplicate `(context, token)` contributions in `i32` (wraps / panics after saturation) | summed in `i64`, saturated to `i32` once | unit test `lane_build_saturates_instead_of_overflowing` |
| 2 | CSR `(start, len)` offsets were `u32` (4.29e9 pairs), guarded only by `expect` | `(start, len)` packed in one `u64` (`start << 19 \| len`, 45-bit start = 3.5e13 pairs); the index slot stays 16 bytes, so the widening costs no memory | unit test `csr_span_offsets_exceed_u32` (packing round-trip at 5e9 and 2^45-1). **Not exercised end to end**: that needs >4.29e9 pairs (~34 GB of pairs alone) |
| 3 | corpus had to be resident as `&[u32]` (4 B per input byte) | `fold_ranges_par_bytes(&[u8], ..)`, `fold_stream(reader, prefix, limit, chunk)` (streams from any `Read` with an `order`-byte overlap, never holds more than one chunk), `Reader::bits_per_byte(&[u8])`; `fold_scale` streams the training prefix from the file and never allocates it | test `byte_fold_and_stream_equal_the_u32_path_bit_for_bit` (signature, link_signature, link_conflicts, held-out bits equal to the bit, chunk sizes 1..1M, orders 1/4/6), test `streamed_shards_with_prefix_merge_to_the_one_pass_fold`, and the measured table below (bits per byte identical to the last digit on all 18 rows) |
| 4 | `link_join` serial; `merge` serial over the 64 shards | the link table is now 64 shards keyed like the counts; the partition phase emits per-link-shard bins and the drain joins them in parallel (rayon); `merge`/`merge_any_order` fuse count shards and link shards in parallel. Also: one partition queue entry used to fill the whole key budget, which left the partition phase on ONE core; entries are now capped at 1/threads of the budget | test `parallel_drain_and_merge_equal_the_serial_fold`; `fold_scale --check-merge 4` gate **true** at 10M bytes order 6 (totals, link signature, held-out bits); fold seconds below |
| 5 | reader memory | see "Reader memory" below | measured |
| 6 | no memory metrics | `fold_scale` PTYK_METRICS gained `peak_rss_kb` (VmHWM at the end), `rss_after_fold_kb` (VmHWM after the fold, before the freeze) and `bytes_per_input_byte` (table_bytes / train_bytes) | in every row below |

Also: `TokenCountLM::into_reader(self)` and `CountLM::into_reader(self)` (freeze while freeing the count tables), the
byte `CountLM` reader lanes are CSR (sorted pairs + packed span) instead of a `Vec` per context, and
`CountLM`'s `Reader::size_bytes()`. `fold_ranges_par`'s partition budget went from 8M to 2M keys (see below).
Tests: `cargo test --lib countlm` runs 50 tests (all the pre-existing countlm/token_countlm tests plus 7 new ones
here: the three exactness tests above, saturation, span packing, and two `into_reader_equals_reader_bit_for_bit`);
50 passed, 0 failed. One pre-existing test (`reader_saturates_counts_past_i32`) reads a private lane through a new
accessor (`Some(&[..][..])` instead of `Some(&vec![..])`); its assertion is unchanged.

### Exactness: what is and is not claimed

* Counts, link table, discounts, floor and every read are bit-identical to the old path: the 18 before/after rows
  below have **identical held-out bits per byte to full f64 precision** (compared as printed text of the f64), and
  the unit tests compare signatures and `to_bits()`.
* `link_conflicts` is an EVENT count and depends on the order joins arrive in. The old parallel drain joined in
  (chunk, count-shard, position) order; the new one joins each key in plain position order, which is exactly what
  the single-threaded `fold_range` does. Measured: serial reference fold = 21 / 102 / 8 conflicts at
  (order 8, 4M), (order 8, 10M), (order 6, 10M); new parallel fold = 21 / 102 / 8; OLD parallel fold = 21 / 101 / 7.
  So the reported counter moved by +1 on three rows (7->8, 2->3, 101->102 at order 6 4M/10M and order 8 10M) while the
  link table and all reads are identical. The model is unchanged; the counter now agrees with the serial fold.
* Those conflicts are real hash collisions in the 37-bit context hash (not fixed, see the end): 0 at order 4, 8 at
  (order 6, 10M), 102 at (order 8, 10M), 1302 at (order 6, 90M).

## Measurement protocol

* Binary: `cargo build --release --example fold_scale`, the pre-change binary (commit 3908316 + only the metrics and the
  byte-model `size_bytes`) vs the final one. Same box, one run per cell, each run under `flock measure.lock`, with
  `/proc/loadavg` sampled before the run. **Other agents' unlocked builds shared the CPU**, so the load column is
  reported; the 1-minute load average before a run ranged 1.0-4.6. Seconds are therefore noisy (about +-30% on a
  cell); memory and table size are not time sensitive.
* "before" = old library, training prefix widened to `Vec<u32>`, tables pre-sized with `with_capacity(bytes)`,
  `reader()` freeze. For the byte model the old harness read the prefix as u32 then narrowed it, so its peak RSS includes
  that transient (about 4 B per input byte).
* "after" = new library, `--path stream` (training bytes never resident; token model) , `--presize none` (tables
  grow), `--freeze consume` (`into_reader`). Byte model: training prefix resident as `Vec<u8>`, same presize/freeze.
* Peak RSS is `VmHWM` read inside the process at the end: it includes the held-out buffer (5 MB), the binary and
  the allocator's retained arenas. `table_bytes` is `Reader::size_bytes()`: the shipped model, independent of the
  allocator. For the byte model it is **not the same formula before and after** (before: Vec capacity + 24 B header per
  context; after: CSR pairs + packed index), so compare its RSS, not its `table_bytes`, across the change.
  `bytes/input byte` for the token model is identical before/after by construction (the lanes did not change size).
* Fold seconds = `train_seconds` (partition + drain + link joins; for the stream path it includes reading the file),
  freeze seconds = building the reader. Scoring 5 MB is single threaded and not included.

## Results: TokenCountLM (vocab 256), before -> after

| order | train bytes | bits/byte (held 5 MB) | bytes/input byte before -> after | peak RSS MB before -> after | fold s before -> after | freeze s before -> after | load before/after |
|---|---|---|---|---|---|---|---|
| 4 | 1M | 2.5169 | 4.73 -> 4.73 | 212 -> 78 | 0.22 -> 0.13 | 0.05 -> 0.06 | 2.30 / 2.83 |
| 4 | 4M | 2.3453 | 2.76 -> 2.76 | 540 -> 123 | 1.00 -> 0.51 | 0.18 -> 0.15 | 2.66 / 3.37 |
| 4 | 10M | 2.2703 | 1.83 -> 1.83 | 824 -> 166 | 2.30 -> 1.11 | 0.31 -> 0.27 | 3.08 / 3.41 |
| 6 | 1M | 2.4197 | 18.14 -> 18.14 | 271 -> 136 | 0.40 -> 0.25 | 0.18 -> 0.24 | 1.03 / 3.56 |
| 6 | 4M | 2.2001 | 12.30 -> 12.30 | 779 -> 363 | 1.43 -> 0.99 | 0.60 -> 0.65 | 1.12 / 3.10 |
| 6 | 10M | 2.0863 | 9.02 -> 9.02 | 1069 -> 500 | 4.09 -> 2.60 | 1.23 -> 1.45 | 1.30 / 1.99 |
| 8 | 1M | 2.4247 | 41.66 -> 41.66 | 394 -> 216 | 0.88 -> 0.31 | 0.40 -> 0.50 | 3.20 / 1.47 |
| 8 | 4M | 2.1933 | 31.37 -> 31.37 | 608 -> 449 | 2.64 -> 1.71 | 1.60 -> 1.90 | 2.01 / 1.12 |
| 8 | 10M | 2.0658 | 24.62 -> 24.62 | 1188 -> 765 | 7.17 -> 5.10 | 3.03 -> 4.21 | 1.28 / 1.15 |

## Results: byte CountLM (`src/countlm.rs`), before -> after

Serial fold (the byte model has no parallel fold); the fold seconds got slightly WORSE in several cells because the
"after" run lets the table grow (`--presize none`) instead of pre-sizing it to one slot per input byte; that is the
price of the lower RSS, measured, not hidden.

| order | train bytes | bits/byte (held 5 MB) | bytes/input byte before -> after | peak RSS MB before -> after | fold s before -> after | freeze s before -> after | load before/after |
|---|---|---|---|---|---|---|---|
| 4 | 1M | 2.5169 | 11.82 -> 7.80 | 124 -> 34 | 0.12 -> 0.10 | 0.33 -> 0.06 | 2.41 / 1.11 |
| 4 | 4M | 2.3453 | 6.61 -> 4.38 | 360 -> 67 | 0.66 -> 0.36 | 1.02 -> 0.16 | 3.16 / 1.09 |
| 4 | 10M | 2.2703 | 4.27 -> 2.83 | 695 -> 122 | 1.55 -> 0.97 | 1.89 -> 0.30 | 3.81 / 1.08 |
| 6 | 1M | 2.4197 | 54.59 -> 35.79 | 222 -> 112 | 0.23 -> 0.31 | 1.00 -> 0.27 | 3.85 / 1.06 |
| 6 | 4M | 2.2001 | 35.90 -> 23.56 | 548 -> 227 | 1.14 -> 1.27 | 3.28 -> 0.85 | 4.57 / 1.05 |
| 6 | 10M | 2.0863 | 25.82 -> 16.95 | 1056 -> 438 | 3.10 -> 3.55 | 6.83 -> 1.74 | 3.97 / 1.04 |
| 8 | 1M | 2.4247 | 138.50 -> 90.90 | 482 -> 202 | 0.52 -> 0.70 | 1.98 -> 0.67 | 2.38 / 1.03 |
| 8 | 4M | 2.1933 | 101.90 -> 66.85 | 1292 -> 639 | 1.89 -> 2.62 | 7.34 -> 2.36 | 1.76 / 1.02 |
| 8 | 10M | 2.0658 | 78.75 -> 51.66 | 2568 -> 1273 | 5.28 -> 6.78 | 15.72 -> 4.85 | 1.34 / 1.01 |

(`MB` in the RSS columns is MiB = VmHWM kB / 1024; `table` MB is 10^6 bytes.)

## Reader memory: what the measurements said, and what was changed because of it

Peak RSS at 10M training bytes (TokenCountLM, MiB, one run per cell, different builds, so differences of ~5% are noise):

| order | before | new lib only (stream input, 8M partition budget, `reader()` freeze) | + `into_reader` | + tables grow (`--presize none`) | + 2M partition budget = final |
|---|---|---|---|---|---|
| 4 | 824 | 775 | 769 | 342 | 166 |
| 6 | 1069 | 1001 | 998 | 881 | 500 |
| 8 | 1188 | not measured | 766 | 1227 | 765 |

Reading of it, in the order the evidence arrived:

1. `rss_after_fold == peak` for every order-4 and order-6 row before the change, i.e. the high-water mark was the
   FOLD, not the freeze, and it was almost independent of order (824 MiB at order 4 for a 18 MB model). Two causes were
   found by experiment, not guessed: the tables were pre-sized to one slot per input byte (`with_capacity(bytes)`, far
   more than the 1.3M entries order 4 holds at 10M), and the partition bins of an 8M-key batch (24 B per key plus
   `Vec` slack) were resident at the peak. Letting the tables grow cut order 4 from 769 to 342 MiB; cutting the batch
   to 2M keys cut order 6 from 881 to ~500 MiB and order 8 from 1227 to ~735 MiB (two builds of it, 718 and 765).
   Growing the tables alone made order 8 WORSE (766 -> 1227): doubling leaves slack, and only with the smaller bins
   does it pay off. That is why the final column is the combination and not any single step.
2. Order 8 had a large freeze overhead (after-fold 823 MiB, peak 1188 MiB in the old code). `into_reader` drops each
   count shard as it is drained, so the sort scratch no longer coexists with the whole count table; at order 8 it
   moved the peak 1188 -> 766 MiB with the old presizing. It does nothing visible where the fold peak dominates
   (orders 4 and 6 above).
3. Byte `CountLM`: the old reader built a `Vec<(u16,i32)>` per context (one allocation each plus a 24-byte header per
   slot). The CSR lanes + dropping the count table before the lanes are sorted gave 2568 -> 1273 MiB at order 8
   (10M), 1056 -> 438 at order 6, 695 -> 122 at order 4; the freeze fell from 15.7 s to 4.9 s at order 8.
4. The 402 B/entry vs 22 B/entry figure in the `arch.rs` comment is about the old `Vec`-per-context layout against
   CSR; the token model already was CSR. Measured token model, final code, order 6: 500 MiB peak and 90 MB of
   table for 5.4M count entries at 10M bytes; the fixed cost per entry is now about 80 B of peak RSS at 90M bytes
   (below), of which about 33 B is the freeze scratch.
5. With the final code, the `u32`-resident input path (`--path u32`) peaks at 204 / 568 / 1140 MiB (orders 4/6/8,
   10M) vs 166 / 500 / 765 for the streamed path. At order 8 the gap (about 400 MiB, reproduced on a second run:
   1139 MiB twice vs 731 and 743 MiB for stream) is far larger than the 40 MB the `u32` buffer itself costs. I did not
   find the cause (allocator behaviour is suspected, nothing was demonstrated).

## Scale ladder (TokenCountLM, order 6, streamed, final code; the largest the file allows with a 5 MB disjoint held-out set)

| train bytes | bits/byte | count entries | link conflicts | table MB | peak RSS MiB | RSS after fold MiB | fold s | freeze s | load before |
|---|---|---|---|---|---|---|---|---|---|
| 10M | 2.0863 | 5,398,213 | 8 | 90.2 | 500 | 425 | 2.60 | 1.45 | 1.99 |
| 30M | 1.9400 | 11,310,566 | 159 | 184.5 | 934 | 636 | 9.93 | 3.63 | 1.20 |
| 60M | 1.8681 | 17,664,784 | 506 | 284.6 | 1533 | 1036 | 21.88 | 5.89 | 1.35 |
| 90M | 1.8400 | 22,976,505 | 1302 | 367.3 | 1809 | 1060 | 32.38 | 8.02 | 1.56 |

Single run each. bits/byte on the last 5,000,000 bytes of enwik8.

### Largest size that fits in 15 GB at order 6

**Measured:** 90,000,000 bytes (the maximum enwik8 permits here) peaked at 1.81 GiB. Nothing larger was run, and no
run in this work exceeded 2.6 GiB. **The 15 GB figure below is an extrapolation, not a measurement.**

Model: peak RSS = (peak bytes per count entry) x (entries). Measured at 90M: 1,852,204 kB / 22,976,505 entries =
82.5 B per entry (average, including the fixed baseline; the marginal cost between 60M and 90M was 53 B per entry).
Entries per input byte on enwik8 fell with size: 0.54 (10M), 0.38 (30M), 0.29 (60M), 0.255 (90M).

* English-like text, entries per byte held at the 90M value (conservative for text because the ratio was still
  falling): 15e9 / (82.5 x 0.255) = about **710 million input bytes** fit in 15 GB of RAM (about 470M under a 10 GB cap).
* Incompressible data (every position creates 6 new count entries at order 6, ratio 6): 15e9 / (82.5 x 6) = about
  **30 million input bytes**.

The answer depends on the data's redundancy by a factor of ~23; a number for a corpus other than English
Wikipedia XML requires measuring its entries-per-byte at a smaller size first. This ignores the 2 GB or so the OS and
other processes need, and the fold throughput measured at 90M (about 2.8 MB/s) would make 710M bytes take on the
order of 4-5 minutes of fold if it stayed linear (also an extrapolation).

## Parallel fold vs the serial reference (token model, resident `u32`, tables grow, loads were low)

| order | train bytes | serial `fold_range` fold s (load) | final parallel fold s (load) | old parallel fold s (load) |
|---|---|---|---|---|
| 6 | 10M | 17.06 (0.91) | 2.60-2.89 (1.1-2.0) | 4.09 (1.30) |
| 8 | 4M | 11.27 (0.28) | 1.60-1.71 (1.1-1.14) | 2.64 (2.01) |
| 8 | 10M | 33.89 (0.66) | 5.10-5.70 (0.6-1.2) | 7.17 (1.28) |

(Ranges are repeated runs of the same final binary; the serial rows are `--path serial`, which holds the buffer as `u32`.)
Not separately timed: `merge` alone. Its parallelisation is verified for exactness (test and the `--check-merge`
gate), not for speed.

## Still not fixed (plain list)

* **Everything is in RAM.** Count tables, link table and reader are in-memory hash tables / arrays. There is no
  spill, no disk-backed table, no external merge. The corpus can now be streamed but its distinct entries cannot.
* **The 4.29e9-pair path was never run.** The offset is widened and the packing is unit-tested, but no run came near
  4.29e9 pairs (the largest here held 23M count entries), so the end-to-end >4.29e9 behaviour is untested.
* **Nothing above 90M training bytes was run**, and nothing above 2.6 GiB peak. The 15 GB statement is an
  extrapolation from a curve whose slope was still changing.
* **Context hash is 37 bits** (`HASH_BITS`, with 8 order bits and 19 token bits in one u64 key). Truncated-hash
  collisions are real and growing: 1302 link conflicts at 90M order 6 (event count). They merge the counts of distinct
  contexts silently; this was not changed. Orders above 255 and vocabularies above 2^19-1 remain impossible.
* **Byte `CountLM` fold is single threaded** and keys are a `(u8,u64,u16)` Stored-face tuple (24 B per slot);
  `CountLM::with_capacity(order, bytes)` still pre-sizes one slot per byte (the example now bypasses it). Its
  order cap is 64 and orders above 8 use a hashed (not lossless) context.
* `TokenCountLM::with_capacity(order, vocab, tokens)` still pre-sizes `tokens` slots; the library default was left alone
  and only the example changed (`--presize none`), because the sizing choice trades fold seconds for memory (order 4,
  10M: 0.9 s vs 2.2 s fold in the intermediate builds).
* `fold_batch_par`, `fold_labeled_batch_par` keep the 8M-key partition budget (only `fold_ranges_par` was measured
  and changed). `fold_range`, `fold_labeled*` and `from_seed_bytes` still join links one key at a time.
  `unfold`, `prune`, `decay` and the freeze's row gathering are serial.
* `reader()` (borrowing) still holds the count tables during the freeze; only `into_reader()` frees them. The freeze
  still costs about 33 B per entry of scratch at 90M (peak 1852 MiB vs 1060 MiB after the fold).
* Byte streaming exists only for vocab >= 256 with `u8` tokens. A token stream with a larger vocabulary (BPE ids)
  still has to be resident as `u32`; the generic `fold_ranges_par_t` would take `u16` but has no public entry.
* Held-out scoring (`bits_per_byte`) is single threaded and is not included in any fold or freeze seconds.
* Byte-model `size_bytes` changed definition with the layout (see the protocol), so its `bytes/input byte` before/after
  is not a like-for-like column; its RSS is.
* Timings are single runs on a shared 4-core box with other jobs' builds running; treat seconds as +-30%.
* The `u32`-input path's extra ~400 MiB at order 8 is unexplained (see above).
* Not run: `cargo test` for the whole crate (only `cargo test --lib countlm`, which matches the byte and token count-model tests),
  and CI. The measurements used a private copy with git dependencies rewritten to local checkouts; that manifest edit is not in any commit.
