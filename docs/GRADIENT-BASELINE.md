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
* The transformer scores non-overlapping 128-byte windows, each restarting context, whole batches of 32 windows only:
  3,997,696 of the 4,000,000 held bytes (99.99%). Early positions in each window see little context, so the number is
  pessimistic compared with a sliding-window evaluation. CountLM scores all 4,000,000 bytes with full context. The tail difference is negligible; the
  context-restart handicap is not (see caveats).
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

* At matched training data (8M bytes) the transformer reaches 2.105 after 30,000 steps, which is 1.1% better than CountLM's 2.129, and it takes about 1,200 times the wall seconds (4,582 against 3.9). At 10,000 steps it is still worse (2.161) at about 390 times the seconds. It crosses CountLM's 2.129 somewhere between 10,000 and 30,000 steps; that crossing was not located.
* At matched quality the comparison goes the other way: CountLM on 16M bytes reaches 2.038, better than the transformer's best (2.105), in 4.9 s of training. The transformer was not given 16M bytes, so this compares one model with twice the data against another with half, which is the fair comparison only because data is cheap for CountLM and its cost is per byte; a 16M-byte, 30,000-step transformer run was not made.
* The transformer's training loss and the effect of more steps on 900 KB: on the ASCII 1 MB file (900 KB training) the held-out score is 3.135 at 400 steps, 2.495 at 2,000 and 2.603 at 6,000, while its training loss keeps falling (1.76 at step 3,200). It overfits a small corpus; on 8M bytes it does not overfit within 30,000 steps. CountLM scores 2.379 on that same 100 KB split, and foldlm with a cross-entropy readout 2.339.
* Seconds are wall clock on a shared 4-vCPU box with agent builds running; both sides are inflated, the transformer's more (it ran for much longer). The ratio is of order 10^2 to 10^3, not a precise figure. One seed per transformer row; no confidence interval.
* The windowed evaluation (context restart every 128 bytes) is pessimistic for the transformer, so its true quality is somewhat better than 2.105.

## Caveats

* Shared box: other agents' builds ran during timed runs (loadavg 1.5-4). Seconds are inflated relative to an idle machine, and so is the step-count variation between seeds (visible at N = 1M: seed 1 got 1134 steps against 1495 for seed 0 and scored worse).
* Budget-matched, not step-matched: the result for a given seed depends on the steps the machine delivered.
* Sweep: one seed, 240 s, 7 points, validation slice of 36,864 bytes at the end of the first 1M bytes (a different region of the file than the held-out suffix). The chosen lr and size were reused unchanged at 8M. They were never retuned, so 8M may prefer a different lr.
* The held-out score uses 128-byte windows with context restarts (pessimistic for the transformer); CountLM uses full context. A sliding-window evaluation would lower the transformer's number by an amount I did not measure.
* `NS_CLIP`/`NS_OPT` environment variables are read by the shared trainer and were left unset (clip 1.0, AdamW). The trainer applies no weight decay.
* Not run: 3.3M-parameter model on the held-out text, longer budgets, sliding evaluation, seeds beyond 0-2, an idle-machine rerun.

## Reproduce

```
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --example gradient_bytes --example fold_scale
gradient_bytes --data enwik8 --bytes 1000000 --val-bytes 40000 --budget-seconds 240 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0   # sweep point
gradient_bytes --data enwik8 --bytes 8000000 --budget-seconds 600 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0                    # measurement
fold_scale --data enwik8 --bytes 8000000 --order 6 --held-bytes 4000000
gradient_bytes --data enwik8 --bytes 8000000 --steps 30000 --layers 2 --embd 128 --heads 4 --lr 1e-2 --seed 0                            # longer-budget row (also --steps 10000)
fold_scale --data enwik8 --bytes 16000000 --order 6 --held-bytes 4000000 --path stream                                              # CountLM 16M row
```
Flags: `--data --bytes --held-bytes --val-bytes --seed --budget-seconds --steps --lr --layers --heads --embd --block --batch`.
