# modelfold

> **Preview build.** Research code, not published to crates.io (`publish = false`), no stability, compatibility or support guarantee, results not peer reviewed.

Learned-model primitives for the fold substrate, in Rust: closed-form training (`foldtrain`, `ridgefold`,
`countlm`), weight quantisation (`quant`), a Vulkan SPIR-V compute runtime (`simt`, `simt_nn`, `gpu`), native
inference for several published time-series and language models (`cast`, `arch`), and the `auto` distillation
layer. One crate, many feature-gated examples.

## What is in the box

- **Fold training.** Training as an order-free accumulate: a closed-form ridge solve over the Gram matrix
  (the standard mathematical term; the platform's kernel for building it is the syrk / wsyrk family), exactly
  removable (`unfold`), shard-mergeable. `countlm` is a count-based language model.
- **Quantisation and kernels.** GPTQ-style quantisation (`quant`), `seal`, quantised GEMV and DP4A kernels,
  and a runtime that `dlopen`s `libvulkan.so.1` and dispatches SPIR-V (feature `gpu`).
- **Pretrained-model ports.** Rust re-implementations of the inference code of TimesFM-2.5, Chronos-2, Toto,
  Kronos and TiRex (`cast::*`); they contain no weights. **These ports follow the reference code closely and
  are not clean-room**; read [ATTRIBUTION.md](ATTRIBUTION.md), [CLEANROOM.md](CLEANROOM.md) and
  [licenses/README.md](licenses/README.md) before use, in particular for TiRex (NXAI Community Licence).
- **`auto`.** Closed-form distillation and decision units (`AutoUnit`, `DualEngine`) built on the
  `webfold-ai/guardfold` admission guard.
- **Workspace members:** `cast-cli-macro`, `eo` (an earth-observation ViT probe), `music-wasm`.

## Build

```sh
cargo build --release
cargo test --release
```

The crate has git dependencies on `webfold-ai/guardfold`, `tokenizer`, `wirefold`, `apeiron`, `transport` and
`transcode`; all must be readable by you for the build to succeed (`guardfold` is private at the time of this
audit). Most examples are gated behind features (`gpu`, `mrnet`, `ont-tools`, `voice-tools`,
`diagnostic-examples`). Build with `RUSTFLAGS="-C target-cpu=native"` for the dense kernels.

## Claims and results

This README makes no performance or accuracy claims. Documents under `docs/` and `bench_results/` record
unreviewed measurements; none is backed by a claim row with a receipt, a control and a same-data baseline
unless a link says so, and none is peer reviewed. Some tables compare against published leaderboards of
third-party models; treat those as unverified. Weights are never in this repository.

## Licence and attribution

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE); third-party licence texts for the model ports are in
[licenses/](licenses/). Priors, ported code (including LGPL-3.0 and NXAI-licensed material) and everything that
could not be verified are listed in [ATTRIBUTION.md](ATTRIBUTION.md); dependency licences in
[THIRD-PARTY.md](THIRD-PARTY.md). Security: [SECURITY.md](SECURITY.md). Contributing:
[CONTRIBUTING.md](CONTRIBUTING.md).

*Not legal advice. Lifted-code and licence findings need counsel review.*
