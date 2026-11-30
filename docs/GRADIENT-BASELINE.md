> **Preview build. Unreviewed numbers.** Measurements in this document are not peer reviewed and are not backed by a claim row with a receipt, a control and a same-data baseline unless a link here says so. Comparisons with third-party models or published leaderboards are unverified. Research code, no stability, compatibility or support guarantee.

# Gradient byte baseline (CPU, small scale)

`examples/gradient_bytes.rs` trains a byte-level causal transformer by real backpropagation on CPU and prints a final
`PTYK_METRICS {...}` line in the same contract as `examples/fold_scale.rs` (CountLM). It reuses the in-crate
`arch::nullseed::core` trainer in `Mode::Fp` (hand-written forward and backward, AdamW, global-norm clip 1.0), with
vocab 256 so that nats/ln 2 is bits per byte. No new model code was written; the example adds the byte data path,
the LR schedule, the budget/step stop, the validation-slice mode and unigram/bigram reference rows.

This is a CPU, small-scale comparison on a shared 4-vCPU box. It is not an H100 baseline and says nothing about large scale.

## Protocol

* Corpus: enwik8 (100,000,000 bytes). Train = first N bytes. Held-out = LAST 4,000,000 bytes (`--held-bytes` default), the same
  text `fold_scale` scores. Held-out text was never used for any choice.
* The tables below this line (up to "Evaluation contract") were scored with the OLD rule: the transformer on non-overlapping 128-byte windows, each restarting
  context, whole batches of 32 windows only (3,997,696 of the 4,000,000 held bytes). Early positions in each window see little context, so those numbers
  understate the transformer; "Evaluation contract" below measures by how much and re-states the comparison with sliding-window scoring (now the default of `gradient_bytes`).
  CountLM scores all 4,000,000 bytes with full context.
* Unigram and bigram baselines (add-k, bigram interpolated with unigram, k=2) are trained on the same N bytes and scored on exactly the transformer's positions.
* Seeds 0,1,2 change the init and the batch order. Training stops at `--budget-seconds` wall clock; `steps` and `bytes_seen` (positions processed, with repeats) are reported.
* LR: 100-step linear warmup, then cosine to 10% of peak over the budget (time-based). Batch 32 x 128 bytes, no weight decay, clip 1.0.
* Timed runs ran one at a time under `flock $S/measure.lock`. That lock only serializes agents' measurements: other agents' builds ran concurrently
  (loadavg 1.5-4 around my runs, logged in the raw logs). Treat seconds as a noisy upper bound on a shared box, and `steps` differs between seeds partly for that reason.
* Machine: 4 vCPU Xeon @ 2.1 GHz (AVX-512 flags present), 15 GB. Built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`. This matters a great deal: the first build (no target-cpu, SSE2 baseline)
  took ~20 s/step for the 0.48M model; the v3 build took ~0.8 s/step. All numbers below are from the v3 build. `fold_scale` was built the same way for these runs.
  Cost label: amortized local, not a cloud bill.

## Sweep (validation slice taken from the TRAINING region)

Setup: `--bytes 1000000 --val-bytes 40000`: train on the first 960,000 bytes, score on bytes 960,000-1,000,000 (36,864 scored), 240 s budget, seed 0.
Unigram 4.99, bigram 3.85 bits/byte on this slice.

| layers | embd | params | lr | steps in 240 s | val bits/byte | final train bits |
|---|---|---|---|---|---|---|
| 2 | 128 | 475,776 | 1e-3 | 354 | 3.872 | 3.77 |
| 2 | 128 | 475,776 | 3e-3 | 633 | 3.317 | 2.93 |
| 2 | 128 | 475,776 | **1e-2** | 509 | **3.202** | 2.80 |
| 2 | 128 | 475,776 | 3e-2 | 426 | 3.370 | 3.14 |
| 4 | 256 | 3,311,872 | 1e-3 | 86 | 4.208 | 4.45 |
| 4 | 256 | 3,311,872 | 3e-3 | 175 | 3.674 | 3.60 |
| 4 | 256 | 3,311,872 | 1e-2 | 172 | 3.623 | 3.48 |

Chosen: 2 layers, 128 wide, 4 heads, block 128, lr 1e-2 (0.48M parameters). The 4x256 model is worse at equal wall time
simply because it gets about 5x fewer steps; with a larger budget it would likely win. Each sweep point is one seed and the step counts
moved with machine load, so differences of a few hundredths are not resolved. Three further configs (2x192, 3x128 at lr 1e-2, 2x128 at 5e-3) were queued
but never ran (stuck behind other agents' measurements until my background job hit its time limit), so the sweep is 7 points, not 10.
Two earlier aborted attempts with the SSE2 build (about 20-40 steps) are discarded. Raw lines: `sweep.log` (kept in the scratchpad, summarized above).

## Results: held-out bits per byte (last 4,000,000 bytes of enwik8)

Transformer: 0.476M params, 2x128, lr 1e-2. CountLM: order 6 (`fold_scale --order 6`).

| N train | model | seed | train seconds | bits/byte | steps | byte-positions seen | peak RSS |
|---|---|---|---|---|---|---|---|
| 1,000,000 | unigram | - | - | 5.133 | - | - | - |
| 1,000,000 | bigram | - | - | 4.040 | - | - | - |
| 1,000,000 | CountLM o6 | - | 0.40 (+0.18 freeze) | **2.436** | - | - | table 18.1 MB |
| 1,000,000 | transformer | 0 | 300.0 | 2.630 | 1495 | 6.12M | 173 MB |
| 1,000,000 | transformer | 1 | 300.1 | 2.708 | 1134 | 4.64M | 173 MB |
| 1,000,000 | transformer | 2 | 300.1 | 2.672 | 1366 | 5.60M | 173 MB |
| 1,000,000 | transformer mean | | 300 | 2.670 (range 2.630-2.708) | | | |
| 8,000,000 | unigram | - | - | 5.133 | - | - | - |
| 8,000,000 | bigram | - | - | 3.970 | - | - | - |
| 8,000,000 | CountLM o6 | - | 2.94 (+1.00 freeze) | **2.129** | - | - | table 78.0 MB |
| 8,000,000 | transformer | 0 | 600.1 | 2.311 | 3312 | 13.57M | 228 MB |
| 8,000,000 | transformer | 1 | 600.1 | 2.311 | 3343 | 13.69M | 228 MB |
| 8,000,000 | transformer | 2 | 600.0 | 2.311 | 3268 | 13.39M | 228 MB |
| 8,000,000 | transformer mean | | 600 | 2.311 (range 2.3109-2.3112) | | | |

At N = 8M and a 600 s budget the transformer saw 13.4-13.7M byte-positions (about 1.7 passes over the 8M prefix). At N = 1M it made 4.6-6.1 passes over its 1M prefix.
CountLM is deterministic (seed ignored, one run per N, `merge_exact` not requested). Its timing is a single measurement.

Bits per byte against train seconds (mean over seeds for the transformer):

| N | CountLM o6 | transformer 2x128 |
|---|---|---|
| 1M | 2.436 bpb in 0.4 s | 2.670 bpb in 300 s |
| 8M | 2.129 bpb in 2.9 s | 2.311 bpb in 600 s |

## Reading the numbers

* Competence: the transformer beats the unigram by 2.5 bits (5.13 to 2.67 / 2.31) and the bigram by 1.4 to 1.7 bits (4.04 / 3.97). It is a working neural byte model, not a broken baseline.
* Reference check: the brief expected a bigram near 3.4-3.6 bits/byte on enwik8. Mine measures 3.97-4.04 on this held-out suffix with k=2 interpolated smoothing. I did not reconcile this;
  the gap is plausibly the different text slice (the last 4 MB of enwik8 is not the same as a test split elsewhere) and my bigram's simple smoothing, but I have not tested either explanation.
  The CountLM number (2.13 at 8M, order 6) sits above the 1.6-2.0 range quoted for good small neural models at scale; the transformer at 2.31 is above it too.
* Why the transformer lands where it does: 0.48M parameters, 13M byte-positions of training, context restarts every 128 bytes, and 5-10 minutes of CPU. Published 1.6-2.0 results use tens of millions of parameters and billions of
  tokens on GPUs. This model is far from converged: train loss (final batch) is 2.05-2.46 bits at N = 1M with held-out at 2.63-2.71, and 2.15-2.28 at N = 8M with held-out 2.31, so the gap
  is partly overfitting at 1M and mostly under-training at 8M.
* On this CPU and at this budget CountLM is better than the tuned gradient model at both sizes and costs 100-200x less wall clock. That is the only claim the data supports: it is a statement about this
  0.48M model, 300-600 s, this box. A bigger model trained far longer would very likely pass CountLM; the sweep shows the 3.3M model was still losing only because of step count. Nothing here is evidence about large scale.

## Longer transformer budgets: the transformer does pass CountLM

The section above said a longer-trained transformer would very likely pass CountLM, and that nothing here was evidence for the other case. This section measures it. Same model (2 layers, 128 wide, 4 heads, 0.476M parameters, lr 1e-2, batch 32, block 128), enwik8 first 8,000,000 bytes, held-out the last 4,000,000 bytes, seed 0, **one seed per row**, trained by step count rather than a wall-clock budget so that load on the shared box changes the seconds and not the result.

| model | training bytes | steps | held-out bits/byte | wall seconds (shared box) |
|---|---:|---:|---:|---:|
| transformer (earlier row, 600 s budget) | 8M | 3,300 | 2.311 | 600 |
| transformer | 8M | 10,000 | 2.161 | 1,510 |
| transformer | 8M | 30,000 | **2.105** | 4,582 |
| CountLM order 6 | 8M | 1 pass | 2.129 | 3.9 (2.9 train + 1.0 freeze) |
| CountLM order 6 | 16M | 1 pass | 2.038 | 4.9 train (4 cores, 3 identical reps) |

What the data supports:

* At matched training data (8M bytes) the transformer reaches 2.105 after 30,000 steps, which is 1.1% better than CountLM's 2.129, and it takes about 1,200 times the wall seconds (4,582 against 3.9). At 10,000 steps it is still worse (2.161, windowed) at about 390 times the seconds. (Re-scored with sliding windows the same 10,000-step model is 2.104 and is ahead of CountLM order 6; see "Evaluation contract". The crossing sentence here is a windowed-scoring statement.) It crosses CountLM's 2.129 somewhere between 10,000 and 30,000 steps; that crossing was not located.
* At matched quality the comparison goes the other way: CountLM on 16M bytes reaches 2.038, better than the transformer's best (2.105), in 4.9 s of training. The transformer was not given 16M bytes, so this compares one model with twice the data against another with half, which is the fair comparison only because data is cheap for CountLM and its cost is per byte; a 16M-byte, 30,000-step transformer run was not made.
* The transformer's training loss and the effect of more steps on 900 KB: on the ASCII 1 MB file (900 KB training) the held-out score is 3.135 at 400 steps, 2.495 at 2,000 and 2.603 at 6,000, while its training loss keeps falling (1.76 at step 3,200). It overfits a small corpus; on 8M bytes it does not overfit within 30,000 steps. CountLM scores 2.379 on that same 100 KB split, and foldlm with a cross-entropy readout 2.339.
* Seconds are wall clock on a shared 4-vCPU box with agent builds running; both sides are inflated, the transformer's more (it ran for much longer). The ratio is of order 10^2 to 10^3, not a precise figure. One seed per transformer row; no confidence interval.
* The windowed evaluation (context restart every 128 bytes) understates the transformer. "Evaluation contract" measures the correction at 10,000 steps (2.161 windowed, 2.104 strided); the 30,000-step model was not re-scored, so 2.105 is a windowed number and its strided value is not known.

## Evaluation contract

The sections above compared a transformer scored on restarted 128-byte windows with a count model scored with full context, reported one number per model, and did not size the noise. The tools now fix that. Everything in this section was measured at commit `c692b7a` of this branch, on a 4-vCPU box that reports `Intel Xeon @ 2.80GHz` (the 2.1 GHz box in the Protocol section was a different report; seconds are not comparable across the two), with `RUSTFLAGS="-C target-cpu=x86-64-v3"`, one run at a time under the measurement lock but with other agents' jobs on the box (load 3-8): every seconds figure is a noisy upper bound.

### What every run now declares

`gradient_bytes` and `fold_scale` print these in `PTYK_METRICS` (and write them to the dump sidecar `FILE.json`), so a number can be traced to the exact bytes it was trained and scored on:

| declared | where |
|---|---|
| training region `[train_start, train_end)` and its sha256; scored region `[eval_start, eval_end)` and its sha256; whole-file sha256 and length | `train_*`, `eval_*`, `data_sha256`, `data_len` |
| unique training bytes versus bytes presented (a count fold presents each byte once; the transformer presents `steps x batch x block`) | `train_bytes_unique`, `train_bytes_presented` (`bytes_seen`) |
| scored positions: held bytes `1..len` (held byte 0 has no context and no model scores it) | `scored_bytes`, sidecar `first_scored`, `last_scored`, `count` |
| context rule: `eval_mode` (`strided`, `windows`, `full-context`), `eval_stride`, `block`, `context_bytes` (count models: their order) | metrics and sidecar |
| frozen weights, no online adaptation | `frozen: true`, `eval_online: false` |
| phase seconds | `train_seconds`, `eval_seconds` (gradient_bytes); the `phase_*` fields (fold_scale) |
| peak RSS, hardware, seed, commit | `peak_rss_kb`, `hardware`, `seed`, `commit` (the harness exports `PTYK_COMMIT`; otherwise `unknown`) |

The digests are computed after every timed phase (about 25 s for the 100 MB enwik8 with the in-crate SHA-256) and are reported as `digest_seconds`. The held-out text is never used for a choice: the only quantity chosen on held-out bytes is the interpolation weight below, and it is chosen on the first half and scored on the second.

### Sliding-window scoring (`gradient_bytes --eval strided|windows|both`)

`strided` (the default) is the standard sliding-window perplexity method. Windows of `--block` (128) bytes advance by `--stride` (default `block/2` = 64: every scored byte has at least 65 bytes of context, at twice the forward cost of non-overlapping windows; stride 1 would give every byte 127 bytes at 128x the cost). Only the newest `stride` bytes of each window are scored, the whole first window is, and a final window flush with the end covers a tail shorter than a stride, so every target byte `1..len` is scored exactly once with the longest context any window gives it (4M held bytes: 3,999,999 scored). `windows` is the old rule (non-overlapping, whole batches of 32 only, 3,997,696 scored). `--eval both` scores both on the same trained weights; the primary `bits_per_byte` is the strided one.

The probability is formed from the trainer's own hidden states (`hidden @ head^T`, softmax in f64) and checked against the trainer's cross-entropy on the first four batches of windows: the largest difference is 4.6e-7 nats (`ce_crosscheck_max_abs_nats`).

### What the correction changed

Same trained transformer (2x128, 4 heads, 475,776 parameters, lr 1e-2, batch 32, block 128, seed 0, trained by step count), scored both ways in one run. Positions: strided scores 99,999 / 3,999,999 bytes, windows 98,304 / 3,997,696 (a prefix of them); the paired difference below is on the windows' own positions.

| data (train / held) | steps | windows bits/byte | strided bits/byte | windows minus strided, same positions, 95% interval | relative |
|---|---|---|---|---|---|
| ASCII 1 MB (900,000 / 100,000) | 2,000 | 2.4952 | 2.4577 | +0.0381 [+0.0310, +0.0469] | 1.5% |
| enwik8 (8,000,000 / 4,000,000) | 10,000 | 2.1606 | 2.1041 | +0.0565 [+0.0554, +0.0577] | 2.6% |

The windowed numbers reproduce the earlier ones (2.495 at 2,000 steps on the ASCII file, 2.161 at 10,000 steps on enwik8), so the training is deterministic across these runs. The correction is not small relative to the gaps being discussed: it is 0.057 bits at 8 MB against a CountLM-versus-transformer gap of 0.03 bits, and it is larger at 8 MB than at 1 MB. Where the loss comes from (8 MB, buckets by the context length the windowed model had at each position):

| windowed context (bytes) | positions | windows | strided | CountLM o6 |
|---|---|---|---|---|
| 0-7 | 218,624 | 2.8367 | 2.1022 | 2.1235 |
| 8-31 | 749,568 | 2.1715 | 2.1057 | 2.1324 |
| 32-127 | 2,998,272 | 2.1094 | 2.1041 | 2.1293 |
| 128 | 31,232 | 2.0848 | 2.0848 | 2.1115 |

Almost all of the penalty is in the first 31 bytes of each window (24% of positions); at 32 bytes of context and beyond the windowed model is within 0.005 bits of the strided one. (The 128 row is the same positions scored the same way by both: a byte with a full window of context is scored identically.) Under strided scoring every byte has 65 to 128 bytes of context, so a context-length table of the strided dump alone is degenerate (3,937,469 of 3,999,999 positions in the 32-127 bucket); the table above takes the windowed dump as the reference, which is what `eval_report --bucket-by` is for.

### The comparison, re-stated

Both models on the same 99,999 / 3,999,999 held bytes (held bytes 1..len; CountLM reads at most `order` bytes of context from the held-out text itself, never the training tail). The paired difference is bits(first) minus bits(second); interval: 95% percentile of a moving-block bootstrap (4096-byte blocks, 2000 resamples, fixed seed). Byte-level resampling is not used because per-byte losses are strongly autocorrelated (shared context, repeated words and passages): in these runs it gives intervals 2 to 7 times narrower (for example nn minus o6 at 1 MB: [+0.0622, +0.0839] byte-level against [+0.0224, +0.1108] by blocks), which would overstate the certainty.

| data | model | bits/byte | size |
|---|---|---|---|
| 1 MB | transformer 2x128, 2,000 steps, strided | 2.4577 | 475,776 parameters (1.9 MB as f32) |
| 1 MB | CountLM order 6 | 2.3845 | `table_bytes` 16,276,152 (923,275 entries) |
| 1 MB | CountLM order 7 | 2.3788 | `table_bytes` 25,839,088 (1,382,904 entries) |
| 8 MB | transformer 2x128, 10,000 steps, strided | 2.1041 | 475,776 parameters |
| 8 MB | CountLM order 6 | 2.1293 | `table_bytes` 78,035,528 (4,649,142 entries) |
| 8 MB | CountLM order 7 | 2.1128 | `table_bytes` 134,602,544 (7,526,432 entries) |

| data | pair | difference | 95% interval |
|---|---|---|---|
| 1 MB | transformer - o6 | +0.0732 | [+0.0224, +0.1108] |
| 1 MB | transformer - o7 | +0.0789 | [+0.0344, +0.1123] |
| 1 MB | o6 - o7 | +0.0057 | [-0.0012, +0.0140] |
| 8 MB | transformer - o6 | -0.0252 | [-0.0370, -0.0145] |
| 8 MB | transformer - o7 | -0.0087 | [-0.0196, +0.0011] |
| 8 MB | o6 - o7 | +0.0165 | [+0.0150, +0.0180] |
| 8 MB, windowed transformer, same 3,997,696 positions | transformer(windows) - o6 | +0.0312 | [+0.0210, +0.0410] |

What this changes:

* At 8 MB and 10,000 steps the sign of the transformer-versus-CountLM-order-6 comparison flips. Scored with restarted windows the transformer was worse by 0.031 bits (2.161 against 2.129, interval excluding 0); scored with sliding windows it is better by 0.025 (interval excluding 0). The earlier statement that the transformer needs somewhere between 10,000 and 30,000 steps to pass CountLM at matched data is a windowed-scoring statement; the 10,000-step model already passes order 6. The 30,000-step model was not re-scored.
* Against order 7 the 10,000-step transformer is ahead by 0.009 bits but the interval includes 0: not resolved. Order 7 is itself 0.017 bits better than order 6 here (interval excluding 0).
* At 1 MB (2,000 steps, 900 KB of training text, 9 passes) CountLM is better than the transformer by 0.07-0.08 bits, intervals excluding 0, under either scoring. Order 6 against 7 is not resolved at 1 MB.
* One seed per transformer row; the intervals describe the held-out sample (how far the mean over these particular bytes could move under resampling of contiguous blocks), not the seed-to-seed variation of training, which these runs do not measure.
* "Same model" has two sizes that do not convert into each other: the transformer is a parameter count (475,776, 1.9 MB as f32, no dependence on the training size), CountLM is stored contexts and bytes of tables that grow with the training text (78.0 MB at 8 MB of text for order 6, 134.6 MB for order 7, 16.3 / 25.8 MB at 0.9 MB). The transformer is 40-70 times smaller at 8 MB. Training cost differs the other way: 2,971 s for 40.96M byte positions presented over 8M unique bytes (5.1 passes; 879 s and 9.1 passes at 1 MB) against 3.1 s fold plus 1.8 s freeze for CountLM order 6 (one pass). Peak RSS (whole process, including the data and dumps): transformer 275 MB at 8 MB (143 MB at 1 MB), CountLM order 6 485 MB (139 MB), order 7 739 MB (172 MB). Scoring seconds: transformer 213.6 s for strided plus windows over 4M bytes (shared box), CountLM order 6 24.7 s.

### Mixing the two models (`eval_report`)

The best fixed `lambda` for `p = lambda*p_transformer + (1-lambda)*p_countlm` is chosen on the FIRST half of the held-out bytes and scored on the SECOND half only (two halves of 1,999,999 and 2,000,000 bytes at 8 MB; 49,999 and 50,000 at 1 MB). The second half is easier than the first for every model, so these numbers are lower than the full-held-out ones above and are compared only with each model's own second-half score.

| data | pair | lambda (on transformer) | second-half bits/byte: mix | transformer alone | CountLM alone | mix minus transformer | mix minus CountLM |
|---|---|---|---|---|---|---|---|
| 1 MB | + o6 | 0.527 | 2.4812 [2.4334, 2.5758] | 2.7624 | 2.6109 | -0.2812 [-0.3014, -0.2685] | -0.1297 [-0.1547, -0.1115] |
| 1 MB | + o7 | 0.513 | 2.4712 | 2.7624 | 2.6144 | -0.2912 [-0.3135, -0.2771] | -0.1432 [-0.1638, -0.1278] |
| 8 MB | + o6 | 0.563 | 1.9249 [1.9016, 1.9494] | 2.0783 | 2.0744 | -0.1534 [-0.1579, -0.1490] | -0.1494 [-0.1573, -0.1420] |
| 8 MB | + o7 | 0.539 | 1.9063 [1.8826, 1.9310] | 2.0783 | 2.0618 | -0.1720 [-0.1768, -0.1675] | -0.1556 [-0.1632, -0.1485] |

The mixture is better than the better component by 0.13-0.16 bits (and than the weaker one by 0.15-0.29) on held-out bytes the weight never saw, intervals far from 0: the two models are complementary far more than their near-equal averages suggest. The by-class table says where (8 MB, all 3,999,999 positions):

| class | share | transformer | o6 | o7 |
|---|---|---|---|---|
| letters | 71.4% | 2.2758 | 2.1673 | 2.1537 |
| digits | 2.3% | 4.1955 | 4.2827 | 4.2203 |
| whitespace | 14.5% | 0.8291 | 1.0030 | 0.9983 |
| punctuation | 11.3% | 2.1018 | 2.7736 | 2.7315 |
| high bytes | 0.6% | 4.9195 | 4.8731 | 4.8804 |

CountLM is better on letters (0.11-0.12 bits) and the transformer on punctuation (0.63-0.67 bits) and whitespace (0.17); the transformer's overall lead comes from punctuation and whitespace, not from text. The same pattern holds at 1 MB for letters, whitespace and punctuation. A single fixed lambda is the simplest mix; a per-context weight would do better and was not tried. The rare-versus-frequent split (training-set frequency of the byte's word-like token) was not computed: it needs training text the dumps do not carry.

### Token-level path (`climbmix_train`)

`climbmix_train` (GPT-2 token ids, `TokenLM`) now prints bits per token, perplexity (`2^bits`) and a `PTYK_METRICS` line, and takes `--dump-nll FILE` (per-token `p_true`, unit `token` in the sidecar). Token perplexity depends on the tokenizer and is not comparable across tokenizers, nor with a byte model's bits per byte. The example has no per-token byte counts of its own: bits per raw source byte is printed only when `--tokenizer tokenizer.json` is given (the scored target tokens are decoded together and the bits divided by the byte length of that text); otherwise it says the figure is unavailable and estimates nothing. The climbmix data and its tokenizer are not on this box, so this path was exercised only on a synthetic token file (the ASCII 1 MB file's bytes as token ids, a test `tokenizer.json`): the plumbing and the dump check (the dump reproduces `bits_per_token` to 1e-9) were verified, no climbmix number was produced.

### Tools and tests

* `eval_report` takes minutes on 4M bytes (the byte-level comparison interval it prints next to each block interval resamples 4M entries 2000 times per pair), seconds on 100 KB.
* `eval_report A.f32 B.f32 ...` reads the dumps and refuses dumps of different data, positions or counts (`--truncate-to-common` keeps a common prefix: used above to compare the windowed dump, which drops a tail, with the others), a dump that does not hash to its sidecar, and any `p_true` outside (0, 1]. It prints bits per model, every pairwise difference with its block-bootstrap interval, the context-length and byte-class tables, and the held-out-half interpolation; last line `PTYK_EVAL {...}`.
* `p_true` is stored, not the nll, as little-endian f32 (relative rounding 6e-8; the sidecar's `count`, offsets and `dump_sha256` identify it). `gradient_bytes` and `fold_scale` write dumps for the same positions (held bytes `1..len`); `fold_scale` checks that the dump reproduces `bits_per_byte` to 1e-9 before writing it (observed difference 0).
* Unit tests (17 in all: 8 in `eval_report`, 4 in the shared module, 4 in `gradient_bytes`, 1 in `countlm`; the shared module's 4 also run inside each example that includes it): `eval_report` (block bootstrap on synthetic paired data: zero difference gives an interval containing 0, a constant shift gives one excluding 0, blocks widen the interval of autocorrelated data; lambda selection never reads the evaluation half; the range and compatibility refusals); the shared module (every byte scored exactly once for 7 block/stride pairs and every length from `block+1` to `block+3*stride+5` including 1-byte tails, dump round trip bit-exact, digests); `gradient_bytes` (strided scores every target once with p in (0, 1], batch-size independence, stride = block equals the windows scores bit for bit, the p_true path equals the trainer's loss); `countlm` (`p_true_all` agrees with `bits_per_byte` and a context's `p_true` sums to 1 over the 256 bytes). The tests check mechanics, not the direction of any difference.

### Not verified

* No strided re-score of the 30,000-step model (2.105 windowed); its strided value is unknown, and so is whether it widens the transformer's lead at 8 MB.
* One seed per transformer row, one run per CountLM row; no seed-to-seed spread. Intervals cover held-out sampling only.
* Strided stride 64 only; the effect of stride 1 or 32 was not measured.
* No climbmix token result (data not present); no rare-versus-frequent split; no per-context mixing weights.
* The held-out text is the last 4 MB (1 MB file: last 100 KB) of one file; no other held-out source.
* Seconds are from a shared box and the box differs from the one behind the earlier tables.

## Caveats

* Shared box: other agents' builds ran during timed runs (loadavg 1.5-4). Seconds are inflated relative to an idle machine, and so is the step-count variation between seeds (visible at N = 1M: seed 1 got 1134 steps against 1495 for seed 0 and scored worse).
* Budget-matched, not step-matched: the result for a given seed depends on the steps the machine delivered.
* Sweep: one seed, 240 s, 7 points, validation slice of 36,864 bytes at the end of the first 1M bytes (a different region of the file than the held-out suffix). The chosen lr and size were reused unchanged at 8M. They were never retuned, so 8M may prefer a different lr.
* The tables above use 128-byte windows with context restarts (pessimistic for the transformer); CountLM uses full context. Measured since: sliding-window scoring lowers the transformer by 0.038 bits/byte (1.5%) at 1 MB and 0.057 (2.6%) at 8 MB, see "Evaluation contract".
* `NS_CLIP`/`NS_OPT` environment variables are read by the shared trainer and were left unset (clip 1.0, AdamW). The trainer applies no weight decay.
* Not run: 3.3M-parameter model on the held-out text, a 30,000-step strided re-score, seeds beyond 0-2, an idle-machine rerun.

## Reproduce

```
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --example gradient_bytes --example fold_scale --example eval_report
gradient_bytes --data enwik8 --bytes 1000000 --val-bytes 40000 --budget-seconds 240 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0   # sweep point
gradient_bytes --data enwik8 --bytes 8000000 --budget-seconds 600 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0                    # measurement
fold_scale --data enwik8 --bytes 8000000 --order 6 --held-bytes 4000000
gradient_bytes --data enwik8 --bytes 8000000 --steps 30000 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0                            # longer-budget row (also --steps 10000)
fold_scale --data enwik8 --bytes 16000000 --order 6 --held-bytes 4000000 --path stream                                              # CountLM 16M row

# evaluation contract (the numbers above): same trained model scored both ways, dumps, report
gradient_bytes --data enwik8 --bytes 8000000 --steps 10000 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0 --eval both --dump-nll nn.f32
fold_scale --data enwik8 --bytes 8000000 --held-bytes 4000000 --order 6 --dump-nll c6.f32      # and --order 7 --dump-nll c7.f32
eval_report nn.f32 c6.f32 c7.f32                                                                # --block 4096 --resamples 2000
eval_report nn.f32.windows nn.f32 c6.f32 --truncate-to-common --bucket-by 0                       # windowed dump as the context reference
```
Flags: `--data --bytes --held-bytes --val-bytes --seed --budget-seconds --steps --lr --layers --heads --embd --block --batch --eval --stride --dump-nll`.
