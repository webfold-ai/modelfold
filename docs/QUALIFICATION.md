# Trainer qualification (gate 2)

`examples/qualify.rs` is the set of checks that must pass whenever a model, kernel, optimiser or training or
distributed code changes, and before any real run. It prints one `PASS` / `FAIL` / `NOT RUN` line per check with the
measured deviation and the tolerance it was judged against, exits nonzero if any check FAILs, and with
`--report FILE` writes the JSON evidence file the promotion controller reads for its "training correctness" gate.

Two trainer families are qualified, and honestly differently:

* **A. the gradient trainer**, `arch::nullseed::core::NullSeed` (hand-written forward and backward, AdamW,
  global-norm clip, f32; the trainer `examples/gradient_bytes.rs` drives). It has gradients, so it gets a
  numerical gradient check, a causal-mask check, overfit, parity, checkpoint/resume.
* **B. the closed-form fold trainers**: `FoldTrainer` (ridge), `CountLM` and `TokenCountLM` (counts), the foldlm
  `Ledger` and `FoldLmArt`. A count model has no gradients, so none are invented. It gets the properties a fold
  has: order-free merge under random partitions, exact unfold, serialization round trip, merge-order
  equivalence, kill-and-resume from a serialized state.

## Running it

```
# optimised side (the build the runs use) and the default-flags build for the cross-build comparison
RUSTFLAGS='-C target-cpu=x86-64-v3' cargo build --release --example qualify
cargo build --release --example qualify                       # default flags, other target dir

qualify parity --dump DEFAULT.dump            # run from the default-flags build: writes the cross-build reference
qualify all --parity-ref DEFAULT.dump --report qualify.json   # run from the optimised build
qualify causal | grad | overfit | accum | parity | resume | inject | serving | fold | samples   # one group
```

The whole suite takes about 40 s on the 4-vCPU box with the optimised build (the default-flags build is slower).
The injection group spawns a child process per case; the CountLM groups pay the context-mixing codec at ~50 KB/s,
so they use small corpora on purpose.

**Verdicts.** `PASS` and `FAIL` carry a measured number and a tolerance. `NOT RUN` means the property could not be
exercised here: it needs hardware we do not have, or the trainer exposes no surface to exercise it through. A
`NOT RUN` is never a pass. In the JSON, `all_passed` is true iff no executed check failed and at least one passed;
`complete` is true only if nothing was NOT RUN as well, and `not_run` lists each one with its reason. Because the
distributed checks can never run on this host, `complete` is always false here; a consumer that wants "nothing
unverified" must read `complete`, not `all_passed`.

**JSON.** `qualification_version` (bumped when a check or tolerance changes), `all_passed`, `complete`, `passed`,
`failed`, `not_run_count`, `not_run`, `commit`, `dirty_tracked_files`, `toolchain`, `flags` (RUSTFLAGS in the
environment, whether the binary was compiled with avx2/fma, which matmul kernel that selects, the arguments),
`threads`, `seconds`, and `checks[]` each with `group`, `name`, `verdict`, `measured`, `tolerance`, `unit`,
`comparison`, `seconds`, `detail`.

**Tolerances** are constants at the top of each `examples/qualify_parts/*.rs`, each with a comment saying why it is
that number. Where they are not zero they were set to roughly 25-250x the value measured on both builds, and they are
listed below. Tightening or loosening one is a change to `QUALIFICATION_VERSION`.

## The checks

Group names are the subcommands. "Catches" is the bug class the check exists for; "does not cover" is what it
deliberately leaves to something else.

### 1. causal (family A): masking and the one-token target shift

| check | catches | tolerance |
|---|---|---|
| `future_token_invariance` | information flowing backwards: change one future token, or the whole suffix, at every cut of every sequence; the final-norm states and the logits of all earlier positions must be bit-identical. A sensitivity control requires the changed position itself to move, so the check cannot pass vacuously | 0 ulp (causality is structural: same shapes run the same kernels over the same row blocks, so any difference is a mask bug, not rounding) |
| `batch_row_independence` | sequences of a batch leaking into each other (attention or normalisation across the batch) | 0 ulp |
| `target_is_next_token` | an off-by-one between logits and targets: the trainer's loss on a window batch equals the f64 reference loss with `y = seq[i+1..]`; two misaligned targets (`y = x`, shift 2) must be far from it, or the check has no power | 1e-6 nats (measured 5e-9..4e-8); the control gap must be >= 1e-3 (measured 0.02 and 0.07) |
| `gradient_bytes_batch_builders_shift_by_one` | the shift lives in the CALLER, not the trainer. This asserts, on the text of `examples/gradient_bytes.rs`, that both the training and the scoring builders pair `x = w[i..i+B]` with `y = w[i+1..i+1+B]` and that the start bound keeps `i+1+B` in range. It is a source-text assertion: when that file's builders change it fails and forces a re-audit | 0 missing patterns |
| `no_leak_on_unpredictable_data` | a leak through any path, found by behaviour rather than by inspection: on iid uniform tokens the next token is unpredictable, so held-out loss cannot fall below `ln V`; a model that can see the future or the target does | 0.05 nats below `ln V` (~4 sigma of sampling noise on 2k tokens); measured 0 |
| `leak_probe_positive_control` | the probe's own power: with the target equal to the visible input token the same procedure must reach more than 1 nat below `ln V` (measured 0.001) | |
| `masked_positions_zero_loss` | **NOT RUN.** `NullSeed` has no loss mask or ignore-index: `ce_fwd_bwd` averages all `m` rows. Measured instead: changing one target token moves the loss by 5.6e-2 and the gradient by 0.39 (norm-relative), so a padded position would be trained on | |

Does not cover: a caller that pads or masks (none exists; `gradient_bytes` uses fixed full windows and drops a
trailing partial one); the a8 activation fake-quant path; the Muon optimiser (`NS_OPT=muon`) and the GPU offload
(`--features gpu`), which are not built here.

### 2. grad (family A): numerical gradient check

The model cannot run in f64, so the surface differenced is a plain f64 reimplementation of the forward
(`qualify_parts/reference.rs`, no vector kernels, no pool, no cached buffers), validated against the trainer's
own loss first (`reference_loss_matches_trainer_loss`, 1e-6 nats). The tiny model is 2 layers, 2 heads, width 16,
8 positions, 11 tokens, with the head-bias arm on: 6 715 parameters in 17 tensors.

| check | catches | tolerance |
|---|---|---|
| `all_params_l2_vs_f64_central_difference` | a wrong backward in ANY custom kernel: every parameter is differenced (central, eps 1e-5, f64), and the per-tensor norm-relative error `‖g − g_fd‖/‖g‖` is judged. Reaches the embedding scatter (`tok`, `pos`), `rmsnorm_bwd` (`g1`, `g2`, `gf` and every input path), `attention_bwd` (`qkv`, and everything upstream of it), the MLP with `silu_bwd` (`up`, `down`), the head and the bias | 1e-4 (measured 2.8e-7..3.7e-7; the f64 difference is exact to ~1e-9, so the gap is f32 rounding of the backward) |
| `all_params_elementwise_vs_f64_central_difference` | a single wrong coordinate hidden by a good norm: `|g − g_fd| / max|g_fd|` within each tensor | 1e-3 (measured 4.8e-7) |
| `detects_a_0p2_percent_error_in_every_tensor` | the check's own power: scale each tensor's analytic gradient by 1.002 in turn and re-judge; the weakest detection must still exceed twice the tolerance | detection >= 2e-4 (measured 2.0e-3) |
| `f32_forward_finite_difference_sample` | the in-crate gate's method (f32 forward, eps 1e-2) on 4 sampled parameters per tensor, so a divergence between the f32 forward used for training and the f64 reference would show | 5e-2 (measured 0.011 on the optimised build, 0.025 on the default build; the f64 rows are the binding ones) |
| `ternary_ste_gradient_is_fp_gradient_at_dequant` | wrong STE routing: in `Mode::Ternary` the gradient on the float shadow must equal the `Mode::Fp` gradient at `p := dequant(p)`, loss and every coordinate | 0 ulp |

Does not cover: int4 and a8 backward (piecewise-constant forward, no derivative to difference; they share the STE
routing code the ternary check exercises); a bug that is common to the reference and the trainer, since the
reference was written from the same architecture description (rmsNorm with eps 1e-5, `1/sqrt(hd)` attention
scale, SiLU, learned positions). The parity check and the overfit check do not remove that common-mode risk.

### 3. overfit (family A)

| check | catches | tolerance |
|---|---|---|
| `memorise_four_sequences` | a broken gradient, optimiser or clip that the shape tests miss: 4 random sequences (32 target tokens) at AdamW lr 1e-2 with the default clip must reach loss 0.05 nats (from 2.47) | within 600 steps (measured 30) |
| `learns_deterministic_successor_pattern` | learning that generalises: `s[t+1] = s[t]+3 mod 11` from random starts, scored on fresh starts | held-out 0.05 nats (measured 9e-4; chance is 2.398) |

### 4. accum (family A): gradient-accumulation equivalence

`NullSeed::step` zeroes the gradient, clips and applies AdamW in one call, so **there is no accumulation entry
point and K-microbatch training does not exist in this trainer**. What can be verified is the arithmetic a future
implementation must follow, using the raw per-call gradients (`NS_CLIP=0`, lr 0):

* `token_weighted_microbatches_equal_one_batch`: each call's loss is the mean over its own tokens, so microbatch
  gradients combine to the one-batch gradient with weights `n_k / N` (tokens), for splits `[2,2]`, `[1,3]`, `[1,1,2]`
  of a 4-sequence batch. Tolerance 1e-5 relative (measured 1.4e-7).
* `microbatch_mean_differs_on_unequal_split`: the control. Weighting the `[1,3]` microbatches 1/2 each, the usual
  accumulation bug, is off by 0.44 in gradient and 1.2e-2 in loss, so the case separates token weighting from
  microbatch weighting (required gap >= 1e-2).
* `trainer_accumulation_entry_point`: **NOT RUN.** There is no implementation to assert is token-weighted; the
  update equivalence (AdamW applied to an accumulated gradient) cannot be exercised without one. Variable-length
  sequences inside a batch are unsupported too (fixed block, no mask), so "variable-length microbatches" can only
  mean different numbers of full-length sequences, which is what the unequal splits use.

### 5. parity (family A): reference versus optimised

Forward logits and loss of the trainer against the f64 reference on three geometries (width 16; width 20, which
is not a multiple of the 8-lane kernel so the scalar tails run; width 64 with 3 layers, k = 256 in the MLP) in
`Fp` and `Ternary`.

| check | catches | tolerance |
|---|---|---|
| `forward_logits_vs_f64_reference` | a kernel (`dot`, `dot4`, `axpy`, the row blocking, the pool partition) that is wrong at some shape or remainder length on the build being qualified | 1e-5 of `max(max|ref|, 1)` (measured 1.6e-7 optimised, 2.0e-7 default) |
| `loss_vs_f64_reference` | same, through the loss | 1e-6 nats (measured 4e-8) |
| `optimised_build_vs_default_build` | the target-cpu build (avx2+fma intrinsics) disagreeing with the default-flags build (portable `mul_add` fallback) on logits, loss and raw gradient of every case. Needs `--parity-ref` from the other build | 1e-5 (measured 1.5e-7) |

The JSON `flags` block records which kernel the qualified binary contains, so a report from a default-flags build
cannot be mistaken for one from the optimised build.

### 6. resume (family A): checkpoint/resume equivalence

Train 40 steps uninterrupted, versus 20 steps, serialise everything the trainer owns, reload in a FRESH PROCESS
(`qualify __resume_child`) and finish; the final state must be byte-identical. "Everything" is: the float shadow,
both AdamW moments, the step counter (owned by `NullSeed`), and the lr-schedule position, the data RNG state and
the draw count (owned by the loop, carried in the `QCK1` file the example defines).

**What this check found.** Before the fix, `NullSeed` had no way to checkpoint: `adam_m`/`adam_v` are private, and
the only serializer, `save_nsd`, stores the ternary-quantised body (not the float shadow), no moments and no step
counter. A resume from anything the public surface could write restarts the optimiser from zero. The ablation
rows keep the evidence: restoring everything except the moments diverges in 64 725 bytes of the final state; resuming
from `save_nsd`/`load_nsd` diverges in 71 868. The fix is `NullSeed::save_state` / `load_state` (`NSS1`: geometry,
mode, `t`, `p`, `adam_m`, `adam_v`, FNV-1a trailer; the load checks the hash and the geometry-implied length before
allocating), about 140 lines in `src/arch.rs`, including a unit test (`state_roundtrip_resumes_exactly`). With it the
fresh-process resume is bit-exact.

| check | what it shows |
|---|---|
| `uninterrupted_run_is_deterministic` | two uninterrupted runs match byte for byte (the precondition: rows and reductions are owned per task, so a fixed pool width is deterministic; 0 bytes differ) |
| `kill_and_resume_in_fresh_process_is_bit_exact` | 0 bytes differ. On a difference it names the pieces (`weights p`, `adam_m`, `adam_v`, `step counter t`) |
| `state_needed.adam_moments`, `.step_counter`, `.lr_schedule_position`, `.data_rng`, `.nsd_export_is_not_a_checkpoint` | leave-one-out: dropping any one piece changes the result (>= 1 byte; measured 57 239 to 71 868), so each piece must be in the checkpoint and the exact-resume check is sensitive to each |

Does not cover: a different pool width between the two halves (reductions are partitioned by pool width, so a
resume on a machine with a different core count is not claimed to be bit-exact); the wall-clock lr schedule
`gradient_bytes` uses with `--budget-seconds` (it is a function of elapsed time and cannot be restored, see check
10); the Muon path.

### 7. inject (all persisted formats): failure injection

For each format the pristine file is truncated at 26 offsets (the header densely, then fractions of the file, then
just short of the end), one byte is flipped (xor 1) at 76 positions (every byte of the first 48, then spread
through the body and the last four), one byte is appended, and, for the sharded checkpoint, each file is deleted in
turn. Every case runs in a child process under a 3 GiB address-space cap with a 30 s timeout, so a corrupt header
that asks for terabytes, an abort or a hang is a recorded outcome. Two checks per format:
`never_panics_aborts_or_hangs` (panic, abort or hang count must be 0) and `never_loads_a_different_model` (a load
that returns `Ok` with a model different from the saved one must be 0: the loader must return an error, never a
partially or wrongly loaded model). Tolerance 0 for both. Formats: `nsd`, `state` (`NSS1`), `countlm_seed`,
`token_seed`, `flm`, `ledger` (`FLL1`), `fold_blob` (`checkpoint::pack`), `sharded_safetensors`
(`data::safetensors::Checkpoint` over an index and two shards, the only sharded reader in the crate).

What it found is in "What the run found" below. Does not cover: loaders in other repositories (servefold), a
partially written file after a crash mid-write (there is no atomic-rename writer in the crate to test), disk
corruption of more than one byte.

### 8. serving (all): serialization/inference equivalence

Reload through the path the serving code uses and compare outputs on a fixed probe set. Found in the tree:
`save_nsd` -> `load_nsd` (read by `examples/nullseed_finetune.rs` and by servefold's `nullseed_serve`, which lives
outside this repository), `CountLM::save`/`seed_bytes` -> `load`/`from_seed_bytes`, `TokenCountLM::save` ->
`load`, `FoldLmArt::save` -> `load`, `Ledger::save` -> `load`, and the new `NSS1` state.

| check | tolerance |
|---|---|
| `nsd_ternary_logits_after_reload`, `nsd_ternary_a8_logits_after_reload`: train 30 steps, save, load, 4 probe windows, every logit bitwise (the stored body is exactly what the forward reads) | 0 ulp |
| `nsd_export_of_fp_model_is_lossless_or_refused` | 0 (see findings: FAIL) |
| `trainer_state_roundtrip_logits` | 0 ulp |
| `countlm_seed_probabilities_after_reload`: 65 contexts x 256 probabilities via the file loader and the bytes loader; counts equal by exact cancellation | 0 |
| `token_seed_probabilities_after_reload`: full next-token distributions, count and link digests, signature, link_signature | 0 |
| `flm_artifact_roundtrip`: every field and the dequantised head `wq()` bitwise | 0 fields differ |
| `foldlm_ledger_roundtrip`: ridge solve of the loaded ledger bitwise equal | 0 |

### 9. fold (family B): the properties a fold has

Exactness is stated per family. The count models add `i64` counts and take a `max` join over links: integer
arithmetic, bit-exact in any order. `FoldTrainer` and the `Ledger` accumulate f64 second moments: exact only on
integer data, equal to f64 round-off otherwise.

| check | what it shows | tolerance |
|---|---|---|
| `countlm_random_partition_merge_equivalence` | 200 random partitions into 2..9 ranges (random cuts, empty shards allowed), folded with `fold_range` over the whole buffer, merged in a random tree and operand order; signature and exact count cancellation (`merged ⊖ single` leaves no nonzero entry) every trial, a sorted-entry digest on the first two | 0 mismatches |
| `countlm_signature_merged_equals_single_pass` | merged signature equals the single-pass signature (4 shards, reverse order, via `Sum`) | 0 |
| `countlm_exact_unfold` | fold A, merge B, unfold B equals A: counts and the frozen reader's distributions | 0 |
| `countlm_kill_and_resume_from_serialized_state` | fold a prefix, `seed_bytes`, drop, reload (bytes or file), continue from the byte cursor, two kills per run | 0 |
| `token_random_partition_merge_equivalence`, `token_signature_merged_equals_single_pass`, `token_exact_unfold` | the same for `TokenCountLM`, including `link_signature`, sorted count and link digests, and the frozen reader's distributions (links are not unfolded by design; the read is what must match) | 0 |
| `token_kill_and_resume_streamed_fold` | `fold_stream` over a recording reader, killed at two random byte offsets with `seed_bytes` / `from_seed_bytes`, resumed with the `order`-byte prefix (as `fold_scale` does), chunks of 97, 997, 1500 bytes | 0 |
| `foldtrainer_merge_order_free_exact_on_integer_data` | 100 random partitions and merge trees of a small-integer problem; XᵀX, XᵀY and the count compared bit for bit | 0 |
| `foldtrainer_merge_order_on_real_data_within_f64_roundoff` | the same on Gaussian data; f64 addition is not associative | 1e-14 relative (measured 3.7e-16) |
| `foldtrainer_exact_unfold` | merge then unfold on integer data: moments and the solved head's predictions bitwise | 0 |
| `foldtrainer_serialization_and_kill_resume` | **NOT RUN**: `FoldTrainer` has no save/load or state setter; only `Clone` | |
| `foldlm_ledger_*` | integer features bit-exact in any merge order; real features: ridge head within 1e-5 (measured 2.4e-7; each batch is an f32 gemm before the f64 add, and the solve amplifies); save/load and kill-and-resume bit-exact | 0 / 1e-5 / 0 |
| `controls_detect_a_dropped_or_doubled_shard` | each family's own instrument flags a dropped shard (CountLM, TokenCountLM) or doubled rows (FoldTrainer, Ledger): 4 of 4, so the equivalence checks can fail | 4 of 4 |

### 10. samples: sample accounting

Two cursors exist and are judged separately.

* The **streaming fold's byte-range cursor** (`TokenCountLM::fold_stream` fed `[s, e)` with the `order`-byte prefix):
  `stream_resume_cursor_tiles_the_byte_range` (a recording `Read` logs every read; three segments killed and
  reloaded at 5003 and 13001 must tile `[0, n)` with no gap or overlap, and the returned byte counts must sum to
  `n`), `stream_resume_folds_every_position_exactly_once` (an independent instrument: the model's total count must
  equal `sum_i min(order, i)`, since every position adds exactly that many counts), and
  `accounting_detects_a_repeated_or_skipped_sample` (controls: a resume cursor one byte early and one byte late
  must both be flagged by both instruments). Tolerance 0 bytes / 0 counts, controls 2 of 2.
* **`gradient_bytes`' sampler**: windows are drawn i.i.d. with replacement from one `Rng`.
  `gradient_sampler_resumes_exactly_from_its_rng_state` shows the stream continues identically iff that one `u64` is
  carried, and `restart_without_rng_state_repeats_samples` is the control (a re-seeded restart replays the first
  windows). `gradient_bytes_persists_a_resumable_cursor` is a source inspection, and it FAILs (see findings).

## What the run found

Run at commit `e303190` plus this suite, rustc 1.97.0, 4 vCPU. Results are identical (same verdicts, check
by check) on the target-cpu build and on the default-flags build. 58 PASS, 13 FAIL, 5 NOT RUN.

**The gradient trainer's arithmetic is sound.** Causality is exact to 0 ulp; the target is the next token; every one
of the 6 715 parameters' analytic gradients agrees with f64 central differences to 3e-7 (norm-relative) with a
control proving a 0.2% error would be seen; the STE routing is bit-identical; the model memorises and
generalises; accumulation by token count is exact; the optimised kernels agree with the f64 reference and with the
default-flags build to ~2e-7. The checks designed to find a bug found none here.

**It had one real gap, fixed:** no resumable checkpoint (see check 6). The fixed trainer resumes bit-exactly in a
fresh process.

**Real defects found and NOT fixed (each a FAIL; none is in the trainer's arithmetic):**

1. `NullSeed::load_nsd` aborts the process on a corrupt header. Flipping a high byte of `n_layer` (offset 11) or
   `n_embd` (offsets 18, 19) makes it allocate `vec![0f32; cfg.n_params()]` with no sanity check; under the 3 GiB cap
   that is an abort (uncapped it would try to allocate terabytes). 3 of 76 flips. A server loading an `.nsd` from
   disk dies instead of returning an error.
2. `NullSeed::load_nsd` returns `Ok` with a different model for 55 of the 76 flips: the `NSD1` format has no
   checksum, so a flipped bit in any weight, scale or trit is served. (The new `NSS1` state has one and passes
   103 of 103 cases.)
3. `CountLM::load` / `from_seed_bytes` panics on 25 of 26 truncations and on flips (56 crash cases of 103), and
   returns a different model for 30 flips. It indexes the decompressed payload without length checks.
4. `TokenCountLM::load` / `from_seed_bytes` crashes on flips of the entry-count field (offsets 24..27, an abort in
   `with_capacity(n_shard)`) and the vocab field (offsets 9, 11, a panic), 6 cases; returns a different model for
   52. Truncation is handled correctly (26 of 26 errors).
5. `FoldLmArt::load` panics on truncation at offsets 28, 29, 62 and 64 (unchecked slice indexing for `rho`, `tau`,
   `beta`), and returns a different model for 57 flips (no checksum).
6. `Ledger::load` (`FLL1`): never crashes, but 57 flips load a different ledger (no checksum).
7. `checkpoint::unpack` (`FOLD` blob): never crashes, but accepts a blob truncated inside the lineage tail (5 cases,
   offsets 456 and later) and 65 flips load different data (the header carries lengths but no checksum).
8. Sharded safetensors (`data::safetensors::Checkpoint`): deleting a shard or the index, and every truncation, is an
   error (3 of 3 deletions, 78 of 78 truncations): that loader is carefully written. But safetensors has no checksum, so 45 payload
   flips load different tensors; that is a property of the format, not a loader bug.
9. `NullSeed::save_nsd` on a non-ternary model writes flag 2 and quantises with no error: an `Fp`-trained model
   reloads as a different model (max logit change 2.1). The artifact is documented as ternary-only; nothing
   enforces it.
10. `examples/gradient_bytes.rs` has no resumable cursor: no checkpoint flag, the data RNG state is never written,
    with `--budget-seconds` the lr schedule is a function of wall-clock time, and windows are sampled with
    replacement so there is no consumed-id ledger. A killed run restarts from step 0. This is a gap in the example,
    not in the trainer: with `save_state` and the RNG `u64` carried, resume is exact (checks 6 and 10).

The common remedy for 1-7 is a length and magic check before allocation, bounds-checked reads, and a checksum
trailer (`NSS1`'s FNV-1a trailer is the template).

**Footgun recorded, not a verdict.** `NullSeed::load_nsd` returns a model whose `deq` is the exact stored body and
its doc says not to `refresh()` it, but `hidden`'s doc says the caller must have called `refresh()`. For an a8
artifact the two instructions conflict: `refresh()` re-quantises `trit·scale` with a new absmean (it shrinks by the
nonzero fraction) and the logits change completely (measured 2.1e9 ulp between the served and the refreshed model on
the probe set). The serving check follows `load_nsd`'s doc; a serving path that follows `hidden`'s would be wrong.

**NOT RUN, and not claimed:**

* `distributed.multi_device_gradient_equivalence` and `distributed.allreduce_determinism_and_sharded_optimizer_state`:
  need more than one accelerator and an all-reduce path. This host has neither and the crate has no distributed
  trainer to exercise. Distributed multi-device equivalence is **not verified**.
* `causal.masked_positions_zero_loss`: the trainer has no mask; measured the consequence (above).
* `accum.trainer_accumulation_entry_point`: no accumulation API.
* `fold.foldtrainer_serialization_and_kill_resume`: no serialization on `FoldTrainer`.

## What this suite deliberately does not cover

* Anything at scale: it qualifies a 6 715-parameter model, plus a 64-wide 3-layer model for kernel parity. Behaviour
  at the sizes `gradient_bytes` actually runs (millions of parameters, 100k+ steps) is unverified: loss
  spikes, long-horizon optimiser drift, memory.
* The Muon optimiser, the GPU offload (`--features gpu`), int4 and a8 backward, mixed precision: not built or not
  differentiable here.
* Determinism across machines or pool widths: the resume and parity claims are for one box. Row-parallel work is
  owned per task so a fixed pool width is deterministic; a different core count changes the partition of the
  reductions and is not claimed bit-exact.
* Data-pipeline correctness beyond the cursor accounting above (tokenizers, shuffling, dedup, leakage between
  train and held-out splits).
* Loaders outside this repository.
* A common-mode error between the f64 reference and the trainer (see check 2).

## Output

`qualify all` from the optimised build (`RUSTFLAGS='-C target-cpu=x86-64-v3'`), `--parity-ref` from the
default-flags build, stderr progress lines from the count models' `seed_bytes` / `load` filtered out. The
default-flags run gives the same 58/13/5 with the same verdict on every line.

```
== causal
PASS    causal.future_token_invariance  measured 0 ulp tolerance <= 0 ulp (0.00s)  42 perturbations (single future token and whole suffix, every sequence, every cut), states and logits of all earlier positions compared; 0 perturbations left the changed position itself unmoved
PASS    causal.batch_row_independence  measured 0 ulp tolerance <= 0 ulp (0.00s)  each sequence rewritten in turn; the other sequences' states compared
PASS    causal.target_is_next_token  measured 5.326e-9 nats tolerance <= 1.000e-6 nats (0.00s)  trainer 2.4005430 vs reference 2.4005430; misaligned-target control gaps 0.020 (y=x) and 0.070 (y shifted by 2), required >= 0.001
PASS    causal.gradient_bytes_batch_builders_shift_by_one  measured 0 missing patterns tolerance <= 0 missing patterns (0.00s)  train and score builders both pair x = w[i..i+B] with y = w[i+1..i+1+B]; the start bound keeps i+1+B inside the slice (source-text assertion on examples/gradient_bytes.rs)
PASS    causal.no_leak_on_unpredictable_data  measured 0 nats below ln V tolerance <= 0.050000 nats below ln V (1.99s)  held-out loss 2.4014 on iid uniform tokens after 500 steps; entropy floor ln 11 = 2.3979
PASS    causal.leak_probe_positive_control  measured 9.771e-4 nats tolerance <= 1.397895 nats (2.40s)  target = the visible input token (an injected leak): held-out loss 0.0010, must fall more than 1.0 nat below ln V = 2.3979 for the probe to be able to see a leak
NOT RUN causal.masked_positions_zero_loss  NullSeed has no loss mask or ignore-index: every one of the m rows enters the mean. Measured: changing ONE target token moved the loss by 5.575e-2 and the gradient by 3.887e-1 (norm-relative), so a padded position WOULD be trained on. gradient_bytes never pads (fixed windows, trailing partial window dropped), so nothing wrong happens today; any caller that pads needs a mask added to ce_fwd_bwd first
== grad
PASS    grad.reference_loss_matches_trainer_loss  measured 1.636e-8 nats tolerance <= 1.000e-6 nats (0.00s)  the f64 function being differentiated is the function the trainer minimises
PASS    grad.all_params_l2_vs_f64_central_difference  measured 2.825e-7 rel L2 tolerance <= 1.000e-4 rel L2 (0.00s)  6715 parameters in 17 tensors (embedding tok/pos, rmsnorm g1/g2/gf, attention qkv/proj, MLP up/down incl. silu, head, bias), eps 1e-5 f64; worst three: l0.g1 2.83e-7, l1.g2 2.55e-7, l0.proj 2.40e-7
PASS    grad.all_params_elementwise_vs_f64_central_difference  measured 4.759e-7 rel to tensor max tolerance <= 0.001000 rel to tensor max (0.00s)  worst coordinate l0.proj[159]; scale is each tensor's largest |gradient|
PASS    grad.detects_a_0p2_percent_error_in_every_tensor  measured 0.001996 min rel L2 of mutant tolerance >= 2.000e-4 min rel L2 of mutant (0.00s)  scaling one tensor's analytic gradient by 1.002 and re-judging; weakest detection is l0.g1
PASS    grad.f32_forward_finite_difference_sample  measured 0.010988 rel tolerance <= 0.050000 rel (0.02s)  68 sampled parameters (4 per tensor), f32 forward, eps 1e-2, failure = relative error above the bound
PASS    grad.ternary_ste_gradient_is_fp_gradient_at_dequant  measured 0 ulp tolerance <= 0 ulp (0.00s)  ternary-mode gradient at p vs fp-mode gradient at p := dequant(p); loss and every gradient coordinate compared. Not covered: int4/a8 (no derivative to difference; same routing code)
== overfit
PASS    overfit.memorise_four_sequences  measured 30.000000 steps to loss <= 0.05 tolerance <= 600.000000 steps to loss <= 0.05 (0.31s)  32 target tokens, AdamW lr 1e-2, clip 1.0 (the trainer default): loss 2.473 at step 1, 0.0002 at step 600
PASS    overfit.learns_deterministic_successor_pattern  measured 9.367e-4 held-out nats tolerance <= 0.050000 held-out nats (0.27s)  s[t+1] = s[t]+3 mod 11 from random starts, 300 steps; scored on fresh starts (ln 11 = 2.398 at chance)
== accum
PASS    accum.token_weighted_microbatches_equal_one_batch  measured 1.437e-7 rel L2 / rel loss tolerance <= 1.000e-5 rel L2 / rel loss (0.01s)  weights n_k/N over microbatch gradients of splits [2,2], [1,3], [1,1,2] of a 4-sequence batch (each call's loss is the mean over its own tokens); equal split microbatch-weighted gap 9.4e-8 (equal sizes: both weightings agree)
PASS    accum.microbatch_mean_differs_on_unequal_split  measured 0.439543 rel L2 tolerance >= 0.010000 rel L2 (0.00s)  control: weighting [1,3] microbatches 1/2 each (the common accumulation bug) is off by 4.40e-1 in gradient and 1.18e-2 in loss, so the case separates token from microbatch weighting
NOT RUN accum.trainer_accumulation_entry_point  NullSeed::step zeroes the gradient, clips and applies AdamW in one call; there is no accumulate-then-apply API, so the implementation can be neither token- nor microbatch-weighted: K-microbatch training does not exist in this trainer. What was verified is the math a future implementation must follow (n_k/N weights, per-call mean reduction); the update equivalence (AdamW applied to an accumulated gradient) cannot be exercised without such an entry point. Variable-length sequences within a batch are also unsupported (fixed block, no mask)
== parity
PASS    parity.forward_logits_vs_f64_reference  measured 1.560e-7 max|d| / max(|ref|,1) tolerance <= 1.000e-5 max|d| / max(|ref|,1) (0.00s)  this build runs avx2+fma kernels (target-cpu build); cases tiny/Fp tiny/Ternary tail/Fp tail/Ternary mid/Fp mid/Ternary: Fp and Ternary on 3 geometries (width 16, width 20 = scalar-tail lanes, width 64 with 3 layers); reference is a plain f64 reimplementation
PASS    parity.loss_vs_f64_reference  measured 4.037e-8 nats tolerance <= 1.000e-6 nats (0.00s)  same cases
PASS    parity.optimised_build_vs_default_build  measured 1.532e-7 max rel L2 (logits, grad) / loss rel tolerance <= 1.000e-5 max rel L2 (logits, grad) / loss rel (0.00s)  this build (avx2+fma kernels (target-cpu build)) against the dump at /tmp/claude-0/-home-user/c6108ccd-8ce0-5334-a965-7df057175be9/scratchpad/work/parity-default.dump: logits, loss and raw gradient of every case
== resume
PASS    resume.uninterrupted_run_is_deterministic  measured 0 differing state bytes tolerance <= 0 differing state bytes (0.02s)  two uninterrupted runs from the same seed compared byte for byte (the precondition for any resume comparison)
PASS    resume.kill_and_resume_in_fresh_process_is_bit_exact  measured 0 differing state bytes tolerance <= 0 differing state bytes (0.04s)  40 steps vs 20 + serialise (weights, both AdamW moments, t, lr step, RNG state, draw count) + fresh process + 20 more: the whole final state is byte-identical
PASS    resume.state_needed.adam_moments  measured 64725.000000 differing state bytes tolerance >= 1.000000 differing state bytes (0.01s)  weights, t, RNG, schedule restored; AdamW m and v left at zero
PASS    resume.state_needed.nsd_export_is_not_a_checkpoint  measured 71868.000000 differing state bytes tolerance >= 1.000000 differing state bytes (0.02s)  save_nsd then load_nsd then continue: the quantised body replaces the shadow and the moments and t are gone
PASS    resume.state_needed.step_counter  measured 57239.000000 differing state bytes tolerance >= 1.000000 differing state bytes (0.01s)  t reset to 0 (AdamW bias correction restarts) with everything else restored
PASS    resume.state_needed.lr_schedule_position  measured 68245.000000 differing state bytes tolerance >= 1.000000 differing state bytes (0.02s)  the loop's step index (lr schedule) restarted with everything else restored
PASS    resume.state_needed.data_rng  measured 64326.000000 differing state bytes tolerance >= 1.000000 differing state bytes (0.02s)  the data RNG re-seeded (the cursor restarts, early windows repeat) with everything else restored
== inject
FAIL    inject.nsd.never_panics_aborts_or_hangs  measured 3.000000 cases tolerance <= 0 cases (0.00s)  103 cases (1.0s) over 1 file(s): truncate 26 (err 26), flip 76 (err 16, same 2), append 1 (err 0, same 1); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): Flip@file0:11=Crash Flip@file0:18=Crash Flip@file0:19=Crash
FAIL    inject.nsd.never_loads_a_different_model  measured 55.000000 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: Flip@file0:4=Diff Flip@file0:12=Diff Flip@file0:13=Diff Flip@file0:14=Diff Flip@file0:15=Diff Flip@file0:24=Diff ...
PASS    inject.state.never_panics_aborts_or_hangs  measured 0 cases tolerance <= 0 cases (0.00s)  103 cases (0.7s) over 1 file(s): truncate 26 (err 26), flip 76 (err 76, same 0), append 1 (err 1, same 0); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): 
PASS    inject.state.never_loads_a_different_model  measured 0 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: 
FAIL    inject.countlm_seed.never_panics_aborts_or_hangs  measured 56.000000 cases tolerance <= 0 cases (0.00s)  103 cases (5.1s) over 1 file(s): truncate 26 (err 1), flip 76 (err 13, same 2), append 1 (err 0, same 1); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): Truncate@file0:1=Panic Truncate@file0:3=Panic Truncate@file0:4=Panic Truncate@file0:7=Panic Truncate@file0:8=Panic Truncate@file0:11=Panic ...
FAIL    inject.countlm_seed.never_loads_a_different_model  measured 30.000000 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: Flip@file0:23=Diff Flip@file0:24=Diff Flip@file0:25=Diff Flip@file0:26=Diff Flip@file0:27=Diff Flip@file0:28=Diff ...
FAIL    inject.token_seed.never_panics_aborts_or_hangs  measured 6.000000 cases tolerance <= 0 cases (0.00s)  103 cases (2.4s) over 1 file(s): truncate 26 (err 26), flip 76 (err 10, same 8), append 1 (err 0, same 1); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): Flip@file0:9=Panic Flip@file0:11=Panic Flip@file0:24=Crash Flip@file0:25=Crash Flip@file0:26=Crash Flip@file0:27=Crash ...
FAIL    inject.token_seed.never_loads_a_different_model  measured 52.000000 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: Flip@file0:7=Diff Flip@file0:8=Diff Flip@file0:10=Diff Flip@file0:21=Diff Flip@file0:28=Diff Flip@file0:29=Diff ...
FAIL    inject.flm.never_panics_aborts_or_hangs  measured 4.000000 cases tolerance <= 0 cases (0.00s)  103 cases (0.6s) over 1 file(s): truncate 26 (err 22), flip 76 (err 15, same 4), append 1 (err 0, same 1); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): Truncate@file0:28=Panic Truncate@file0:29=Panic Truncate@file0:62=Panic Truncate@file0:64=Panic
FAIL    inject.flm.never_loads_a_different_model  measured 57.000000 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: Flip@file0:4=Diff Flip@file0:12=Diff Flip@file0:13=Diff Flip@file0:14=Diff Flip@file0:15=Diff Flip@file0:16=Diff ...
PASS    inject.ledger.never_panics_aborts_or_hangs  measured 0 cases tolerance <= 0 cases (0.00s)  103 cases (0.7s) over 1 file(s): truncate 26 (err 26), flip 76 (err 19, same 0), append 1 (err 0, same 1); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): 
FAIL    inject.ledger.never_loads_a_different_model  measured 57.000000 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: Flip@file0:12=Diff Flip@file0:20=Diff Flip@file0:21=Diff Flip@file0:22=Diff Flip@file0:23=Diff Flip@file0:24=Diff ...
PASS    inject.fold_blob.never_panics_aborts_or_hangs  measured 0 cases tolerance <= 0 cases (0.00s)  103 cases (0.6s) over 1 file(s): truncate 26 (err 21), flip 76 (err 17, same 0), append 1 (err 0, same 0); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): 
FAIL    inject.fold_blob.never_loads_a_different_model  measured 65.000000 cases tolerance <= 0 cases (0.00s)  103 cases; loader returned Ok with a model that differs from the saved one: Truncate@file0:456=Diff Truncate@file0:513=Diff Truncate@file0:514=Diff Truncate@file0:517=Diff Truncate@file0:521=Diff Flip@file0:8=Diff ...
PASS    inject.sharded_safetensors.never_panics_aborts_or_hangs  measured 0 cases tolerance <= 0 cases (0.00s)  312 cases (2.1s) over 3 file(s): truncate 78 (err 78), flip 228 (err 175, same 8), append 3 (err 1, same 2), delete-a-file 3 (err 3); crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): 
FAIL    inject.sharded_safetensors.never_loads_a_different_model  measured 45.000000 cases tolerance <= 0 cases (0.00s)  312 cases; loader returned Ok with a model that differs from the saved one: Flip@file1:145=Diff Flip@file1:161=Diff Flip@file1:177=Diff Flip@file1:193=Diff Flip@file1:210=Diff Flip@file1:226=Diff ...
== serving
PASS    serving.nsd_ternary_logits_after_reload  measured 0 ulp tolerance <= 0 ulp (0.01s)  train 30 steps in Ternary, save_nsd, load_nsd (the nullseed_finetune/servefold path), 4 probe windows, every logit compared bitwise; vocab chars round-trip too
PASS    serving.nsd_ternary_a8_logits_after_reload  measured 0 ulp tolerance <= 0 ulp (0.03s)  train 30 steps in TernaryA8, save_nsd, load_nsd (the nullseed_finetune/servefold path), 4 probe windows, every logit compared bitwise; vocab chars round-trip too
FAIL    serving.nsd_export_of_fp_model_is_lossless_or_refused  measured 2.104226 max |dlogit| tolerance <= 0 max |dlogit| (0.02s)  DEFECT: save_nsd writes flag 2 (ternary) and quantises the quantised tensors for ANY mode with no error, so an Fp-trained model reloads as a different model (max logit change 2.104). The artifact is documented as ternary-only; nothing enforces it
PASS    serving.trainer_state_roundtrip_logits  measured 0 ulp tolerance <= 0 ulp (0.02s)  NSS1 save_state -> load_state, same probe set
PASS    serving.countlm_seed_probabilities_after_reload  measured 0 max |dp| tolerance <= 0 max |dp| (2.93s)  65 probe contexts x 256 next-byte probabilities, via file (load) and via bytes (from_seed_bytes); counts equal by exact cancellation
PASS    serving.token_seed_probabilities_after_reload  measured 0 max |dp| tolerance <= 0 max |dp| (0.00s)  42 probe contexts, full next-token distributions; count and link digests, signature and link_signature equal
PASS    serving.flm_artifact_roundtrip  measured 0 differing fields tolerance <= 0 differing fields (0.00s)  every field and the dequantised head wq() (the served matrix) compared bitwise after save -> load
PASS    serving.foldlm_ledger_roundtrip  measured 0 differing f64 words tolerance <= 0 differing f64 words (0.00s)  FLL1 save -> load; ridge solve of the loaded ledger compared bitwise with the original's
== fold
PASS    fold.countlm_random_partition_merge_equivalence  measured 0 mismatching trials tolerance <= 0 mismatching trials (7.37s)  200 random partitions into 2..9 ranges (cut points random, 1 empty shards among them), shards folded with fold_range over the whole buffer, merged in random tree order; every trial's signature and exact cancellation (merged ⊖ single leaves no nonzero entry) compared with the single pass, the sorted-entry digest cross-checking the first two
PASS    fold.countlm_signature_merged_equals_single_pass  measured 0 mismatches tolerance <= 0 mismatches (0.00s)  4 shards, reverse order, via the Sum impl: signature (23990, 5855) vs single pass (23990, 5855)
PASS    fold.countlm_exact_unfold  measured 0 mismatches tolerance <= 0 mismatches (0.08s)  40 random cuts: fold A, merge B, unfold B; exact count cancellation and the frozen reader's distributions on 100+ probe contexts equal to A alone
PASS    fold.countlm_kill_and_resume_from_serialized_state  measured 0 mismatches tolerance <= 0 mismatches (4.90s)  6 runs over a 900-byte corpus (order 3) with two random kill points: fold_range, seed_bytes, drop, reload (bytes or file), continue from the byte cursor; final counts vs the single pass by exact cancellation
PASS    fold.token_random_partition_merge_equivalence  measured 0 mismatching trials tolerance <= 0 mismatching trials (0.34s)  60 random partitions (2..8 ranges incl. empty), random merge tree; signature and link_signature every trial, sorted-entry digests and frozen-reader distributions on 29 probe contexts for the first 6
PASS    fold.token_signature_merged_equals_single_pass  measured 0 mismatches tolerance <= 0 mismatches (0.00s)  4 shards merged in reverse order: signature (23990, 5855), link_signature (2024, 6688282709058876130) vs single pass (23990, 5855), (2024, 6688282709058876130)
PASS    fold.token_exact_unfold  measured 0 mismatches tolerance <= 0 mismatches (0.07s)  12 random cuts: fold A, merge B, unfold B; nonzero-count digest, signature and frozen-reader distributions equal to A alone (links are not unfolded by design: the read is what must match)
PASS    fold.token_kill_and_resume_streamed_fold  measured 0 mismatches tolerance <= 0 mismatches (0.18s)  12 streamed folds (chunk 97/997/1500 bytes) killed at two random byte offsets: seed_bytes, drop, from_seed_bytes, resume fold_stream at the byte cursor with the `order`-byte prefix; digests and signatures vs one uninterrupted stream and vs the in-memory single pass
PASS    fold.foldtrainer_merge_order_free_exact_on_integer_data  measured 0 non-bit-exact trials tolerance <= 0 non-bit-exact trials (0.00s)  100 random partitions and merge trees of a 60-row small-integer problem; drag XᵀX, cross term XᵀY and count compared bit for bit with the single fold
PASS    fold.foldtrainer_merge_order_on_real_data_within_f64_roundoff  measured 3.653e-16 max rel deviation tolerance <= 1.000e-14 max rel deviation (0.00s)  same 100 partitions on Gaussian data: f64 addition is not associative, so the merged moments differ from the single fold by round-off; max |dev| / max|entry|
PASS    fold.foldtrainer_exact_unfold  measured 0 max rel deviation tolerance <= 0 max rel deviation (0.00s)  merge(A,B) then unfold(B rows) vs A alone on integer data: moments, count and the solved head's predictions bitwise
NOT RUN fold.foldtrainer_serialization_and_kill_resume  FoldTrainer has no save/load or state setter: its moments are private and `merge` is the only way in, so a serialized fold state cannot be restored into it (only Clone). Order-free merge and unfold are verified above; the serialization round trip and kill-and-resume exist for CountLM, TokenCountLM and the foldlm Ledger, not for this trainer
PASS    fold.foldlm_ledger_merge_order_free_exact_on_integer_features  measured 0 non-bit-exact trials tolerance <= 0 non-bit-exact trials (0.01s)  60 random partitions/merge trees of small-integer features (f32 gemm exact); ledger signature bitwise vs the single fold
PASS    fold.foldlm_ledger_merge_order_on_real_features_solved_head  measured 2.364e-7 max rel deviation of W tolerance <= 1.000e-5 max rel deviation of W (0.01s)  60 random partitions of Gaussian features: ridge head W from the merged ledger vs from the single fold
PASS    fold.foldlm_ledger_save_load_and_kill_resume  measured 0 non-bit-exact trials tolerance <= 0 non-bit-exact trials (0.00s)  20 random cuts: fold the prefix, save (FLL1), drop, load, fold the rest, merge; signature bitwise equal to the single fold (integer features)
PASS    fold.controls_detect_a_dropped_or_doubled_shard  measured 4.000000 mutations detected (of 4) tolerance >= 4.000000 mutations detected (of 4) (0.00s)  CountLM shard dropped: detected; TokenCountLM shard dropped: detected; FoldTrainer rows doubled: detected; Ledger rows doubled: detected
== samples
PASS    samples.stream_resume_cursor_tiles_the_byte_range  measured 0 bytes repeated or skipped tolerance <= 0 bytes repeated or skipped (0.01s)  3 segments killed and reloaded at byte 5003 and 13001, chunk 997: 23 source reads logged, fold_stream reported 20000 bytes folded of 20000; reads tile [0, 20000) with no gap or overlap when the defect is 0
PASS    samples.stream_resume_folds_every_position_exactly_once  measured 0 counts off tolerance <= 0 counts off (0.01s)  total count 79990 vs sum_i min(order, i) = 79990 over 20000 positions: an independent per-position count, not read from the reads log
PASS    samples.accounting_detects_a_repeated_or_skipped_sample  measured 2.000000 controls detected (of 2) tolerance >= 2.000000 controls detected (of 2) (0.02s)  control: both instruments must flag a deliberately wrong cursor; resume cursor one byte early (a repeat): reads log flags it, total count flags it; resume cursor one byte late (a skip): reads log flags it, total count flags it
PASS    samples.gradient_sampler_resumes_exactly_from_its_rng_state  measured 0 window ids that differ tolerance <= 0 window ids that differ (0.00s)  4000 window starts drawn straight vs 2000 + restore Rng.0 + 2000: identical iff the RNG state is carried
PASS    samples.restart_without_rng_state_repeats_samples  measured 2000.000000 repeated window ids (control) tolerance >= 1.000000 repeated window ids (control) (0.00s)  a resume that re-seeds replays the first 2000 windows: 2000 of 2000 are repeated ids; this is the failure the sampler check above rules out when the state is persisted
FAIL    samples.gradient_bytes_persists_a_resumable_cursor  measured 4.000000 gaps tolerance <= 0 gaps (0.00s)  source inspection of examples/gradient_bytes.rs: no --resume/--checkpoint flag and no call to save_state/load_state: a killed run restarts from step 0; the data RNG `g` is derived from --seed each run and its state is never written, so a restart replays the first windows; with --budget-seconds the lr schedule is a function of wall-clock progress, not of the step count, so even a restored step counter cannot restore the schedule position; windows are drawn i.i.d. with replacement (g.below per window): there is no epoch or consumed-id ledger, so 'no sample repeated or skipped' is not a property of the sampler even without a resume (at 32,000 draws, i.e. 1,000 steps of batch 32, over 1M start positions about 1.6% of draws repeat an earlier start, and almost all starts are never drawn)
== distributed
NOT RUN distributed.multi_device_gradient_equivalence  needs more than one accelerator and an all-reduce path; this host has neither, and the crate has no distributed trainer to exercise
NOT RUN distributed.allreduce_determinism_and_sharded_optimizer_state  same: no multi-device hardware here
qualify: 58 PASS, 13 FAIL, 5 NOT RUN in 40.0s

```
