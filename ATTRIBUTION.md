# Attribution

Preview build. Priors, ports, lifted code, third-party data and dependencies behind `modelfold`. Anything not
verifiable from this repository alone is **UNVERIFIED**; it is never assumed fine. This is a large repository
(about 400 source files); the audit searched comments and headers for ports and copies and read the headers of
the ported modules. It is not a line-by-line review.

*Not legal advice. Lifted-code findings need counsel review.*

## A. Ported or adapted code (needs a decision)

| what | where | source | licence | how much | permission | status |
|---|---|---|---|---|---|---|
| NautilusTrader primitives: `Bar`, `BarType`, `BarBuilder`, `TimeBarAggregator`, `Ema`, `Sma`, `Rsi`, `Atr`, `Bollinger`, `Wilder`, `ReturnsFold` | `src/arch.rs` (module `nautilus`), re-exported in `src/lib.rs` | `nautechsystems/nautilus_trader` Rust core, https://github.com/nautechsystems/nautilus_trader | **LGPL-3.0** (the module reproduces the notice "Copyright (C) 2015-2026 Nautech Systems Pty Ltd") | **adapted**: "keeps each primitive's exact update logic and formulas", re-typed onto `f64`/`u64` (the doc says so) | none on record | **HIGH.** LGPL-3.0 derivative inside an Apache-2.0 crate: the module stays under LGPL-3.0 and obliges relinking and notice; the crate is also a library other code links. Owner options: replace with an independent implementation of textbook indicators, or isolate and relicense that module under LGPL-3.0. Counsel review |
| TiRex inference | `src/cast/tirex.rs` | NXAI `tirex-ts` 1.4.2 (`models/tirex.py` and others), https://github.com/NX-AI/tirex | **NXAI Community Licence** (custom; "All Rights Reserved"; attribution "Built with technology from NXAI"; commercial use above EUR 100M annual revenue needs a licence) | header: "a port of what the reference code does"; "numerics ported **line by line** from the reference code" | the licence's own terms only | **HIGH.** Not clean-room; a derivative of NXAI-licensed code distributed under Apache-2.0. Counsel review; confirm compliance of `licenses/tirex/` and whether Apache-2.0 relicensing of this file is permitted |
| TimesFM-2.5 inference | `src/cast/timesfm.rs` | `google-research/timesfm` 3.0.2, `timesfm_2p5_torch.py` | Apache-2.0 | same header and the same "line by line" statement | Apache-2.0 | notices kept in `licenses/timesfm-2.5/`; verify the NOTICE text is complete |
| Chronos-2 inference | `src/cast/chronos2.rs` | `amazon-science/chronos-forecasting` 2.3.2 | Apache-2.0 | same | Apache-2.0 | notices in `licenses/chronos-2/`; verify |
| Toto inference | `src/cast/toto.rs` | `DataDog/toto` (`toto-ts` 0.2.0: `backbone.py`, `scaler.py`, `transformer.py`) | Apache-2.0 | same | Apache-2.0 | notices in `licenses/toto/`; verify |
| Kronos inference (including "its quirks") | `src/cast/kronos.rs` | `shiyu-coder/Kronos` (`model/kronos.py`, `module.py`) | MIT (copyright 2025 ShiYu) | port, quirks reproduced | MIT | notice in `licenses/kronos/`; the authors ask research use to cite arXiv:2508.02739 |
| GluonTS evaluation helpers (`norm_freq_str`, `seasonal_error`, `quantile_loss`) | `src/cast/gluonts.rs` | `awslabs/gluonts`, read "at its `dev` HEAD" | Apache-2.0 | ported function by function; the file has a Provenance section | Apache-2.0 | **UNVERIFIED** that the Apache notice is reproduced; add it to `licenses/` |
| GPTQ-ternary quantiser | `src/quant.rs` (`gptq`) | `spinor-ttl/bench/ternary_descent.py::gptq_ternary` (a Python repository; origin and licence **UNVERIFIED**); GPTQ: Frantar et al., arXiv:2210.17323 | **UNVERIFIED** | "Port of" | **UNVERIFIED** | **UNVERIFIED** |
| Causal-inference conventions (doubly robust assignment and clipping) | `src/causal.rs` | `Netflix-Skunkworks/oci-agent` (`econml_helpers.py`, `evals/smoketest/eval.py`), read via the GitHub API; hyper-parameter shape "mirrors oci-agent's `configs/xgboost.yaml`" | **UNVERIFIED** | conventions "read from" upstream files; not copied code as far as the header says | **UNVERIFIED** | **UNVERIFIED** |
| `Song/*` ports (`Song/Tabular`, `Song/Evolve`, `Song/LqQuant`), `bedrock::serve::model::quant`, `sanguine proof/Runtime/Model.lean` | `src/data.rs`, `src/train.rs`, `src/quant.rs`, `src/countlm.rs` | in-house Lean and Rust sources not in this repository; the code itself says some of these modules are not found on any branch | **UNVERIFIED** | ported | in-house; **UNVERIFIED** | **UNVERIFIED**: owner to confirm authorship and licence of every in-house source |
| Mixed-in KenLM-style smoothing comparison | `src/countlm.rs` | Heafield, KenLM (LGPL-2.1) is only named as a comparison for constants | n/a | concept | n/a | ok (no code taken as far as the comment says) |

## B. Data and binary artefacts

| what | where | source | licence | status |
|---|---|---|---|---|
| Medical ontology JSON "synthesized from FHIR R4 (Medplum-implemented resources), the RSNA Knee MRI 2020 competition, and the OpenEMR schema" | `assets/ontologies/MEDICAL_ONTOLOGY.json` | FHIR R4 (HL7, CC0); Medplum (Apache-2.0); **OpenEMR (GPL-3.0)** schema; RSNA competition terms | mixed | **UNVERIFIED, HIGH**: a derivative of a GPL-3.0 schema is possible; competition data terms were not checked |
| MAE checkpoint (750 KB binary) and run logs | `eo/results/` | trained by this project's `eo` example on **UNVERIFIED** data (the summary names a local path) | depends on the training data, **UNVERIFIED** | **UNVERIFIED** |
| Results tables comparing against published leaderboards (GIFT-Eval, Salesforce) and third-party models | `docs/PRETRAINED-PORTS.md`, `docs/*.md`, `bench_results/` | third-party published numbers | **UNVERIFIED** | no claim row; each file now carries an "unreviewed numbers" banner |
| Scripts and web assets | `music-pwa/` (JS/HTML), `eo/scripts/*.py`, `scripts/*.py` | in-house | in-house | out of scope of the Rust-only rule for new work; flagged |

## C. Algorithms and papers implemented (reimplemented from the literature)

GPTQ (Frantar et al. 2022); Lloyd and k-means quantisers; ridge regression and Cholesky solve (Hoerl and Kennard
1970); Kneser-Ney style back-off (Kneser and Ney 1995); BPE tokenisation (Sennrich et al. 2016); LFM2/LFM3 and
Gemma 3 and Qwen 3.5 architectures (inference only; weights are the user's; LFM3 parity is stated as **not
established** in `src/arch/lfm3.rs`); ViT and MAE (Dosovitskiy et al. 2020; He et al. 2021); spectral and
sparse-FFT primitives; split-conformal admission via `guardfold`.

## D. Dependencies

See [THIRD-PARTY.md](THIRD-PARTY.md). Git dependencies: `guardfold` (private at the time of this audit),
`tokenizer`, `wirefold`, `apeiron` (a GitHub fork of `sanguinehost/apeiron`; upstream terms **UNVERIFIED**),
`transport`, `transcode` (**no licence field**; **UNKNOWN**), and `relayfold` via `transport`.

## E. Relicensing

`MIT OR Apache-2.0`, then `FSL-1.1-ALv2` (2026-09-26 to 2026-11-07), then `Apache-2.0` (2026-11-07 / 2026-11-08).
Whether every contributor consented is **UNVERIFIED** (owner action). `LICENSE` has no copyright holder line;
`NOTICE` carries a placeholder. Because the ports above are derivatives of code under other licences, relicensing
the repository does not by itself settle the status of those files.
