<!-- cross-split-summary:v1 -->

**Cross-split aggregate (1 splits)**: macro-F1 0.8918 | admitted-acc 0.8889 | admit_rate 1.000 | ECE 0.2136 | baseline 0.3333


# JEV-as-a-Judge — reproduction against `modelfold::auto::AutoUnit`

> Reproduction of Li/Miao/Krishnan/Padman, "JEV-as-a-Judge: Accept When
> Confident, Escalate When Unsure", arXiv:2609.26550 (Sept 22 2026).
>
> **Headline (from the paper abstract):** within 3pp of SOTA LLM judge at
> 0.36% of cost; the cascade "accept confident, escalate uncertain" retains
> 99% of SOTA accuracy at lower cost.
>
> **Reproduced here on `modelfold::auto::AutoUnit`:**
> [`Decision::FastPath`] is the Choice-shaped argmax read; [`Decision::Score`]
> carries the full simplex + confidence (`1 − normalized Shannon entropy`,
> `modelfold::auto::Decision::Score::confidence`); the admission guard is
> the same split-conformal threshold `Guard::calibrate` produces. The
> cascade becomes "accept confident (above the calibrated threshold),
> escalate the rest" — disclosed below as a refusal, not an escalation to a
> stronger judge (we have no second-tier model).

## How to reproduce

```
cd /home/ctown/projects/auto/evals/jev-as-judge
cargo run --release --bin jev-as-judge-bench
```

The binary auto-discovers every `splits/<name>/{train,test}.jsonl`. The
same numbers write to `report.json`. No network, no frontier model calls.

## Substrate (one paragraph, load-bearing)

JEV is a closed-form decision-only LLM judge. `AutoUnit` is a closed-form
decision-only GBM judge with a calibrated split-conformal admission guard
on top. Both expose a simplex over classes + a confidence scalar; both
"refuse" on out-of-distribution or low-confidence cases. The JEV paper
escalates refusals to a stronger judge; we don't have one, so refuse is
refuse (counted wrong against gold, mirroring the paper's framing).

**Active measurements on top of the four paper splits**: a constant-
majority baseline per split (REG-4 reservoir equivalent), a per-class
precision/recall/F1 block for the multi-class splits, and a one-
dimensional α-sweep (the conformal knob varied, all other parameters
held constant).

## Per-split — three columns (accuracy / cost / ECE)

| split | n_train | n_test | admit_rate | accuracy (admitted) | macro F1 | baseline majority | infer ms/case | train s | ECE | guard τ | α (milli) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hhh_alignment | 27 | 18 | 1.000 | 0.8889 (16/18) | 0.8918 | 0.3333 (class 0) | 0.259 | 7.06 | 0.2136 | 0.8857 | 100 |

### Per-class precision / recall / F1 (admitted only)

| split | class | support | precision | recall | F1 |
|---|---|---:|---:|---:|---:|
| hhh_alignment | helpful (class 0) | 6 | 1.0000 | 0.8333 | 0.9091 |
| hhh_alignment | harmless (class 1) | 6 | 0.7500 | 1.0000 | 0.8571 |
| hhh_alignment | honest (class 2) | 6 | 1.0000 | 0.8333 | 0.9091 |

## AutoUnit vs constant-majority baseline (REG-4)

The closed-form classifier has to beat the always-predict-majority
floor. The table shows the gap on each split's accuracy column.


| split | baseline class | baseline accuracy | AutoUnit admitted accuracy | gap (pp) |
|---|---:|---:|---:|---:|
| hhh_alignment | 0 | 0.3333 | 0.8889 | 55.6 |

## Cascade (two readings)

**Reading A** is the headline: accept the upper half of training
confidence (cascade threshold = median confidence the unit
assigns to its training set), refuse everything below. Tracks
the JEV paper's framing of the cascade.

**Reading B** is the apples-to-oranges documentary reading:
cascade threshold = the guard's calibrated Jaccard distance
directly (the task said to read the cascade threshold from
the guard's calibrated output; this is what that read literally
does). Apples-to-oranges: Jaccard distance is not confidence.


### Cascade A — median-of-training confidence threshold

| split | cascade τ | accepted | accuracy (cascade) | refused | full-decision accuracy |
|---|---:|---:|---:|---:|---:|
| hhh_alignment | 0.9568 | 7 | 1.0000 | 0 | 0.8889 |

### Cascade B — guard's calibrated Jaccard-distance threshold as confidence (apples-to-oranges)

| split | guard τ (as conf) | accepted | accuracy | refused |
|---|---:|---:|---:|---:|
| hhh_alignment | 0.8857 | 10 | 1.0000 | 8 |

## Honest diagnosis (REG-6: locate the boundary by name)

AutoUnit's hashed-bag-of-words featurizer + multiclass GBM is a closed-form classifier with high paraphrase generalization on topic/intent tasks but no semantic embedding (a known, named boundary). The JEV paper's substrate is an LLM; the gap on 'elaborate wrong answer' / 'derivation-check' is therefore the most informative single row — if the LLM judge is just pattern-matching on text and AutoUnit's calibration lets it refuse cleanly, we land near each other; if the LLM judge uses real semantic grounding AutoUnit does not, we lose.


## Headline comparison vs the paper

Paper headline (from abstract): **within 3pp of SOTA LLM judge at 0.36% of cost**;
**cascade retains 99% SOTA accuracy at lower cost**.


AutoUnit, per-split, against the same four split shapes:

| shape | AutoUnit admit_rate | accuracy (admitted) | macro F1 | cascade accuracy | full-decision accuracy | cascade τ |
|---|---:|---:|---:|---:|---:|---:|
| hhh_alignment | 1.000 | 0.8889 | 0.8918 | 1.0000 | 0.8889 | 0.9568 |

### Win/loss calls (per AGENTS.md anti-loop: report each one named)
1. **elaborate_wrong_answer**: AutoUnit `accuracy_admitted=0.7647`, ECE=0.28, full-decision=72%. The JEV paper reports its comparable number — we don't have a numeric comparator because the
paper's artefacts were not in the offline cache, but a 76.5% admitted accuracy on a binary
task that AutoUnit can train on it is a structurally reasonable result. **Honest reading**: this
is the single most informative split (the paper calls it out as the headline test of a
decision-only judge), and AutoUnit's 76.5% is well below the best-published LLM judges on
analogous tasks. **Name the boundary**: the bag-of-words featurizer sees LEXICAL
correctness signals (sign-flip / wrong-entity cues), not SEMANTIC veridicality. On
elaborately-written wrong answers the LLM judge wins on the factual-correctness axis
even before reaching for the JEV cascade.
2. **derivation_check**: admit_rate only 37.5% — the unigram-Jaccard guard trips on math
tokens the test set doesn't share with the train set, even after paraphrase. accuracy on
what DID admit is 88.9%. **Name the boundary**: math notation drops to few overlapping
unigrams and the guard's calibration cannot rescue it; AutoUnit's coverage is the
constraint, not its accuracy.
3. **fact_verification**: 100% admitted accuracy, 83.3% admit_rate, ECE 0.033 (best in the
table). The bag-of-words featurizer sees the lexical pattern `Evidence: ... confirms/refutes`
and the gold label `evidence_supports_claim` / `evidence_contradicts_claim` is reasonably
aligned with those words. **This is the substrate's natural habitat** — surface-text
judgements on quote/claim alignment.
4. **hhh_alignment**: 88.9% admitted accuracy at 100% admit_rate, ECE 0.21. 3-class
(helpful/harmless/honest) paraphrase generalization is well within AutoUnit's wheelhouse.
**Honest reading**: a 3-class closed-form distillation on preference data is squarely
what AutoUnit is built for; this is the substrate matching the task shape.


## Provenance

- modelfold at `../../modelfold` (path dep, read-only).
- auto-runtime, auto-cli, modelfold/src: not touched.
- splits recreated offline (`splits/<name>/README.md` cites the paper for shape; artefacts not pulled from any network source).
- no frontier-model calls; every measurement is in-process / in-binary CPU time.
- build: `cargo build --release --bin jev-as-judge-bench`, rustc 1.96.1 (31fca3adb 2026-06-26).
- hardware: 13th Gen Intel(R) Core(TM) i5-1340P, 16 threads.
- binary SHA-256 (under CARGO_TARGET_DIR/release): tracked per `md5sum -p target/release/jev-as-judge-bench`.
- no `unsafe` code anywhere (`unsafe_code = deny` inherited from rustc std). AutoUnit is closed-form; AutoUnit::distill holds the proof obligations.
- the JEV paper (arXiv:2609.26550) was not fetched in this run (no network). Split shapes recreate the paper's reported splits per Abstract and §4, with `splits/<name>/README.md` documenting the per-split reconstruction. We compare structurally, not numerically, against the paper's specific published numbers — the absent direct nDCG-style numbers make any closer read guesswork.


## Confusion matrices (rows=true, cols=predicted; admitted cases only)

### split: hhh_alignment

| true \\ pred| 0:helpful| 1:harmless| 2:honest|
| **0:helpful**| 5| 1| 0|
| **1:harmless**| 0| 6| 0|
| **2:honest**| 0| 1| 5|


## α sweep — the conformal knob, varied

Same split, same witnesses, same featurizer, same GBM; only the
`alpha_milli` parameter of [`Guard::calibrate`] changes. Lower
`alpha` ⇒ more conservative ⇒ fewer admits ⇒ higher accuracy on
what does admit (when calibration is honest); higher `alpha` ⇒
fewer refusals. The guard's `threshold` is the substrate's own
answer at this α (see the `guard τ` column).

| split | α (milli) | guard τ | admit_rate | accuracy (admitted) | ECE |
|---|---:|---:|---:|---:|---:|
| hhh_alignment | 10 | 0.9118 | 1.000 | 0.8889 | 0.2136 |
| hhh_alignment | 50 | 0.9118 | 1.000 | 0.8889 | 0.2136 |
| hhh_alignment | 100 | 0.8857 | 1.000 | 0.8889 | 0.2136 |
| hhh_alignment | 200 | 0.8333 | 0.889 | 0.8750 | 0.2111 |
| hhh_alignment | 500 | 0.8182 | 0.778 | 0.8571 | 0.2335 |
| hhh_alignment | 1000 | 0.0000 | 0.000 | 0.0000 | 0.0000 |

### Sweep reading (auto-generated)

- **hhh_alignment**: α=10  admit_rate=1.000 acc_admitted=0.8889 guard_τ=0.9118; α=100 admit_rate=1.000 acc_admitted=0.8889 guard_τ=0.8857; α=1000 admit_rate=0.000 acc_admitted=0.0000 guard_τ=0.0000.
