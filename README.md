# modelfold

The ML primitives of `x = B/U` — **emit**, **carrier**, **the fold** — extracted from the fold monorepo as their own crate. Ptyktos substrate; serves on hashtrinity.

## What it is

The reusable substrate a serving application (the Ptyktos `servefold`) composes. Three faces, one Table underneath (`modelfold/src/lib.rs:1`):

- **emit** — `simt`, `simt_nn`, `gpu`. Computation lowered to metal: a GPU kernel is a fold made parallel, the device is the Table's device-side parallel. The sovereign runtime `dlopen`s `libvulkan.so.1` and dispatches raw SPIR-V; quantized GEMV, DP4A, superblock kernels, the `simt_nn/` suite.
- **carrier** — `gptq`, `seal`. Weights as the Float3 chart: integer codes plus a scale, the one float-op the final round. GPTQ-style quantization that reads back as the same chart, no rescaling on the serving path.
- **the fold** — `foldtrain`, `ridgefold`, `foldnet`, `finetune`, `countlm`. Training as the order-free monoid accumulate: a closed-form ridge solve over the Gram, no SGD, exactly `unfold`-able (order-free, shard-mergeable, exact unlearning). `CountLM` is the language model whose entire state *is* a Table — trains by the count/accumulate merge, reads back via Kneser–Ney.

It stands on the Ptyktos substrate because the lift is fixed (no gradient-trained primary encoder — see `fold/ml-architecture-standard.md` FACE-2) and the training is one fold, not epochs. `countlm` ships the `(B, U)` suffix-filtration ledger over a `hashtrinity::FreqMap`; `tokenlm` and `token_countlm` carry the same shape over BPE token streams. The spectral lane (`speclane::SpectralLane`) folds the co-occurrence coupling into its top eigenmodes for position-aware embedding, the closed-form cousin of the trained attention matrix.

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

FSL-1.1-ALv2 (Functional Source License 1.1, Apache 2.0 Change License). Free for internal, educational, and research use; prohibits competing commercial services. Automatically converts to Apache-2.0 two years after publication. Ptyktos substrate (fold-extracted).