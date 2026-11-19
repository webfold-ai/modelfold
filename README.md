# modelfold

The ML primitives of `x = B/U` — **emit**, **carrier**, **the fold** — extracted from the fold monorepo as their own crate. Ptyktos substrate; serves on apeiron and wirefold.

## What it is

The reusable substrate a serving application (the Ptyktos `servefold`) composes. Three faces, one Table underneath (`modelfold/src/lib.rs:1`):

- **emit** — `simt`, `simt_nn`, `gpu`. Computation lowered to metal: a GPU kernel is a fold made parallel, the device is the Table's device-side parallel. The sovereign runtime `dlopen`s `libvulkan.so.1` and dispatches raw SPIR-V; quantized GEMV, DP4A, superblock kernels, the `simt_nn/` suite.
- **carrier** — `gptq`, `seal`. Weights as the Float3 chart: integer codes plus a scale, the one float-op the final round. GPTQ-style quantization that reads back as the same chart, no rescaling on the serving path.
- **the fold** — `foldtrain`, `ridgefold`, `foldnet`, `finetune`, `countlm`. Training as the order-free monoid accumulate: a closed-form ridge solve over the Gram, no SGD, exactly `unfold`-able (order-free, shard-mergeable, exact unlearning). `CountLM` is the language model whose entire state *is* a Table — trains by the count/accumulate merge, reads back via Kneser–Ney.

It stands on the Ptyktos substrate because the lift is fixed (no gradient-trained primary encoder — see `fold/ml-architecture-standard.md` FACE-2) and the training is one fold, not epochs. `countlm` ships the `(B, U)` suffix-filtration ledger over a `apeiron::map::apeiron::FreqMap`; `tokenlm` and `token_countlm` carry the same shape over BPE token streams. The spectral lane (`speclane::SpectralLane`) folds the co-occurrence coupling into its top eigenmodes for position-aware embedding, the closed-form cousin of the trained attention matrix.

## Surfaces

- **Library `modelfold`** (`modelfold/src/lib.rs:1`) — `simt`/`simt_nn`/`gpu`, `gptq`/`seal`, `foldtrain`/`ridgefold`/`foldnet`/`finetune`/`countlm`, `speclane`/`SpectralFold`, `tokenizer` (BPE), `dna::DnaFold`, `countlm`/`tokenlm`/`token_countlm`, `safetensors` (dep-free reads over the Table).
- **Workspace member `cast-cli-macro`** (`modelfold/cast-cli-macro/`) — the CLI derive macro the example/tooling binaries ride.
- **Examples / benchmarks** (`modelfold/examples/`, `modelfold/bench_h2h/`) — the head-to-head harness and the ~100 examples gated behind `gpu`, `mrnet`, `ont-tools`, `voice-tools`, `diagnostic-examples`.

## How it ships

```sh
cargo add modelfold
# or pin against the folder clone:
modelfold = { git = "https://github.com/Ptyktos/modelfold", features = ["codec"] }
```

The `gpu` feature pulls in the sovereign Vulkan runtime; `mrnet` brings arrow/parquet for HuggingFace ingest; `diagnostic-examples` and the tooling flags are off by default and only exist so a featureless build skips them.

## Build

```sh
git clone https://github.com/Ptyktos/modelfold
cd modelfold
cargo build --release
```

## License

Apache-2.0 (see [LICENSE](./LICENSE)). Third-party attributions for the pretrained-model ports are kept in [licenses/NOTICE](./licenses/NOTICE). Ptyktos substrate (fold-extracted).

<!-- webfold-release:start -->
## What this is

**Modelfold** holds the learned-model primitives the folds call: the linear heads, the logistic fit, and the compact models used for routing, ranking, and reranking.

## Quick start

```bash
cargo test --release
```

## Status

Merged on `main`: the closed-form heads and the memorybench-pinned revisions.

## Reproducing the published numbers

The MLCommons atlas, the fleet benchmark, and the pre-print's tables are reproduced by the
`webfold-ai/monoid-train-benchmarks` package (private during the release window): one setup script, one test runner,
and a setup guide that names the dataset, the hardware tiers, and the expected values per tier.
Numbers quoted here are measured outputs of merged `main` commits, not projections.

## Authors and attribution

- **Lucas 'Paperboy' Rose-Winters** — creator of `apeiron` and the machine-proof framework whose Gram/Cholesky path the heads implement; his work inspired and underpins this crate.
- **Clay Townsend** — co-author of the pre-print and of the closed-form head analysis.
- **Clay Townsend** and **Liam Lloyd** — core of the pre-print and of the benchmark narrative.
- **Webfold AI** (Launceston, Tasmania, Australia) — platform integration, production services,
  release engineering, and the business framing.

## License

See `LICENSE` in this repository. Third-party datasets and models keep their own terms; the
reproduction guide names each one and where its licence applies.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
<!-- webfold-release:end -->
