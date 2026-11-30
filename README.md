# modelfold

> **Preview build.** Research code, not published to crates.io (`publish = false`), no stability, compatibility or support guarantee, results not peer reviewed.

Learned-model primitives for the fold substrate, in Rust: closed-form training (`foldtrain`, `ridgefold`,
`countlm`), weight quantisation (`quant`), Vulkan SPIR-V kernels and a compute runtime (`simt`, `simt_nn`,
`gpu`), native inference for several published time-series and language models (`cast`, `arch`), and the
`auto` distillation layer.

## What is in the box

- **Fold training.** Training as an order-free accumulate: a closed-form ridge solve over the Gram matrix
  (the standard mathematical term; the platform's kernel for building it is the syrk / wsyrk family), exactly
  removable (`unfold`), shard-mergeable. `countlm` is a count-based language model.
- **Quantisation and kernels.** GPTQ-style quantisation (`quant`), `seal`, quantised GEMV and DP4A kernels,
  and a runtime that `dlopen`s `libvulkan.so.1` and dispatches SPIR-V (feature `gpu`). The runtime paths are
  re-exported from the pinned `apeiron::gpu`; the kernel builders stay local.
- **Pretrained-model ports.** Rust re-implementations of the inference code of TimesFM-2.5, Chronos-2, Toto,
  Kronos and TiRex (`cast::*`); they contain no weights. **These ports follow the reference code closely and
  are not clean-room**; read [ATTRIBUTION.md](ATTRIBUTION.md), [CLEANROOM.md](CLEANROOM.md) and
  [licenses/README.md](licenses/README.md) before use, in particular for TiRex (NXAI Community Licence).
- **`auto`.** Closed-form distillation and decision units (`AutoUnit`, `DualEngine`) built on the
  `webfold-ai/guardfold` admission guard.
- **CLI macro:** the local `cast-cli-macro/` path dependency.

## Surfaces

- **Library `modelfold`** (`modelfold/src/lib.rs:1`) — `simt`/`simt_nn`/`gpu`, `gptq`/`seal`, `foldtrain`/`ridgefold`/`foldnet`/`finetune`/`countlm`, `speclane`/`SpectralFold`, `tokenizer` (BPE), `dna::DnaFold`, `countlm`/`tokenlm`/`token_countlm`, `safetensors` (dep-free reads over the Table).
- **Workspace member `cast-cli-macro`** (`modelfold/cast-cli-macro/`) — the CLI derive macro the example/tooling binaries ride.
- **Examples:** [quickstart](examples/quickstart.rs) (`cargo run --release --example quickstart`) and the retained current-main [matte_fold PNG consumer](examples/matte_fold.rs). The experiments, diagnostics, benches and demo examples moved to [`webfold-ai/webfold-research`](https://github.com/webfold-ai/webfold-research) under `research/experiments/modelfold/` (history preserved; origin rev `4643b1db40bf507fbac0dce65cb79969ec131c0c`); they build there as their own crate against this one by git rev. The per-path record of every move is [MOVES.md](MOVES.md).
- **Music apps:** `music-pwa/` and `music-wasm/` relocated to the Hunter learn kit, not the research archive. Their frozen current-main source is `88a8c7f21f8f8d0e7034f0fdbb229ba597044900`; the destination PR, the exact hash/mode receipt and the destination-first merge gate are recorded in [MOVES.md](MOVES.md). The PWA retains local playback, takes and optional microphone capture; the WASM crate is still a placeholder, not a delivered extraction or JS bridge.

## Build

```sh
cargo build --release
cargo test --release
```

The crate has pinned git dependencies on `webfold-ai/guardfold`, `tokenizer`, `wirefold`, `apeiron`, `boost` and
`transcode`; all must be readable by you for the build to succeed (`guardfold` is private at the time of this
audit). The `gpu` feature forwards to the pinned `apeiron/gpu`. Build with
`RUSTFLAGS="-C target-cpu=native"` for the dense kernels.

## Claims and results

This README makes no performance or accuracy claims. Documents under `docs/` record unreviewed measurements;
none is backed by a claim row with a receipt, a control and a same-data baseline unless a link says so, and
none is peer reviewed. Some tables compare against published leaderboards of third-party models; treat those
as unverified. Weights are never in this repository.

## Licence and attribution

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE); third-party licence texts for the model ports are in
[licenses/](licenses/). Priors, ported code (including LGPL-3.0 and NXAI-licensed material) and everything that
could not be verified are listed in [ATTRIBUTION.md](ATTRIBUTION.md); dependency licences in
[THIRD-PARTY.md](THIRD-PARTY.md). Security: [SECURITY.md](SECURITY.md). Contributing:
[CONTRIBUTING.md](CONTRIBUTING.md).

*Not legal advice. Lifted-code and licence findings need counsel review.*
