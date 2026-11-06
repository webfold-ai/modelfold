# Pretrained time-series models, run natively in modelfold

`cast::timesfm`, `cast::chronos2`, `cast::tirex` and `cast::toto` load the **published checkpoints** of four
time-series foundation models and run their forward pass in plain Rust: no torch, no ONNX, no `unsafe`, no
fast-math, no global state. Nothing in them is trained here and nothing is distilled; they are re-implementations
of the reference inference code (each module's doc comment names the reference files it was checked against).

Weights are **not** in this repository. Download them from Hugging Face; each stays under its own licence
(see [`../licenses/README.md`](../licenses/README.md)).

| Module | Model | Weights licence | Runner |
|---|---|---|---|
| `cast::timesfm` | TimesFM-2.5 (200M) | Apache-2.0 | `gift_eval_timesfm` |
| `cast::chronos2` | Chronos-2 (120M) | Apache-2.0 | `gift_eval_chronos2` |
| `cast::toto` | Toto-Open-Base-1.0 | Apache-2.0 | `gift_eval_toto` |
| `cast::tirex` | TiRex (35M) | NXAI Community Licence (*Built with technology from NXAI*) | `gift_eval_tirex` |

Build with `RUSTFLAGS="-C target-cpu=native"`. Without FMA the dense kernels are about 3x slower. Each runner's header
comment lists its flags (`--format f32|bf16|i8`, `--threads`, `--batch`, ...) and the leaderboard recipe it follows.

## What was verified, and what was not

"Leaderboard" means the published row of the model in the GIFT-Eval results (Salesforce/GIFT-Eval), normalised to
seasonal naive. Scores below are produced by the runners above on the 97 official tasks. **No port was run on all 97
tasks**: the long-context tasks cost minutes each on 2 threads and the sweeps were stopped at a compute budget. The
unrun tasks are not extrapolated.

| Model | Tasks run | Agreement with the published row | Notes |
|---|---:|---|---|
| TimesFM-2.5 | 39 / 97 | all 39 within 0.1% (max dMASE 1e-4 %, max dCRPS 2.5e-3 %) | MASE/SN 0.6721, CRPS/SN 0.4558 on those 39, equal to the published value on the same 39 tasks. MSIS is not reproduced: the model has no 0.025/0.975 quantiles and the leaderboard's extrapolation rule could not be matched. |
| Chronos-2 | 52 / 97 | all 52 exact | 45 tasks not run. |
| Toto-Open-Base-1.0 | 56 / 97 | median \|dMASE\| 0.12%, max 3.0% | Sampling model (256 paths): differences are sampling noise. 41 tasks not run. |
| TiRex | 67 / 97 | **not leaderboard-exact**: median \|dMASE\| 2.2%, max 96% | Correct against PyTorch CPU, but the shipped reference rounds its recurrent state to bf16 and its published numbers presumably come from a GPU kernel we do not reproduce. Treat its leaderboard comparison as unresolved. 30 tasks not run. |

### Speed and memory (2 threads, shared machine, PyTorch reference with `torch.compile` where applicable)

* TimesFM-2.5: 1.6x faster than PyTorch on `ett1/H/short` (33 s vs 54 s), 12x on `hospital/M/short` (18.5 s vs 222 s;
  the gap is skipping fully padded patches). Peak RSS 0.95 GB (f32), 0.53 GB (bf16), 0.32 GB (int8) against 2.0 GB.
  bf16 and int8 weights stay within about 0.1% of f32 accuracy and are **memory** savings, not time savings (the
  activations and accumulation stay f32; they run 0-13% slower than f32).
* Chronos-2: no speedup (the reference is large matmuls that oneDNN already runs about as fast; `ett1` was 2.3x
  slower). Lower memory.
* Toto and TiRex: large speedups where the reference is inefficient (Toto about 84-240x on the tasks measured, TiRex
  about 72x on `hospital`), lower memory.

The per-model timing logs live in the session that produced them; the numbers above are the clean runs.

### Silent numerical problems found in the PyTorch references

* TiRex: the bf16 recurrent cell is not batch- or thread-invariant (up to 0.27 absolute); a constant series gets a
  zero-width interval; `inf` produces NaN.
* Chronos-2: NaN or errors on `inf`, empty and subnormal inputs.
* Toto: the cached and uncached XPos paths disagree.
* Robustness of the ports themselves: `timesfm_robust` covers TimesFM-2.5 (constant, 0-3 point, NaN, `inf`, all-NaN,
  scaled and negated series, repeated and re-batched calls; results bit-identical at 1, 2 and 3 threads) and
  `tests/tirex_robust.rs` covers TiRex. Chronos-2 and Toto have their own parity binaries; I have not re-verified
  thread-count invariance for them in this write-up.

## Not included

TimesFM-3 is deliberately not in this repository (non-commercial licence that forbids distributing derivatives, see
[`../licenses/README.md`](../licenses/README.md)).
