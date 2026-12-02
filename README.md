# modelfold

![modelfold](assets/social-card.png)

> **Preview build.** Research code, not published to crates.io (`publish = false`), no stability, compatibility or support guarantee, results not peer reviewed.

Learned-model primitives for the fold substrate, in Rust: closed-form training (`foldtrain`, `ridgefold`,
`countlm`), weight quantisation (`quant`), native CPU inference for published models (`arch`), and the
`auto` distillation layer.

The discretize-and-generate forecast engine (`cast`) and the permissive time-series model ports
(TimesFM-2.5, Chronos-2, Toto, Kronos, GluonTS helpers) are their own crate:
[webfold-ai/cast](https://github.com/webfold-ai/cast).

## What is in the box

- **Fold training.** Training as an order-free accumulate: a closed-form ridge solve over the Gram matrix
  (the standard mathematical term; the platform's kernel for building it is the syrk / wsyrk family), exactly
  removable (`unfold`), shard-mergeable. `countlm` is a count-based language model.
- **Quantisation.** GPTQ-style quantisation (`quant`) and `seal`. GPU runtime and SIMT primitives
  belong to `apeiron::gpu`, not this crate; the local transformer glue kernels and NullSeed GPU offload
  have been removed. NullSeed training uses the existing CPU GEMMs.


## Build

```sh
cargo build --release
cargo test --release
```

The crate has pinned git dependencies on `webfold-ai/guardfold`, `tokenizer`, `wirefold`, `apeiron`, `boost` and
`transcode`; all must be readable by you for the build to succeed (`guardfold` is private at the time of this
audit). Build with
`RUSTFLAGS="-C target-cpu=native"` for the dense kernels.

## Claims and results

This README makes no performance or accuracy claims. Documents under `docs/` record unreviewed measurements;
none is backed by a claim row with a receipt, a control and a same-data baseline unless a link says so, and
none is peer reviewed. Weights are never in this repository.

## Licence and attribution

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE); the model ports' third-party licence texts live in
[webfold-ai/cast](https://github.com/webfold-ai/cast) under `licenses/`; dependency licences in
[THIRD-PARTY.md](THIRD-PARTY.md). Security: [SECURITY.md](SECURITY.md).
Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

TiRex is not in this repository: the port lives in [webfold-ai/cast-tirex](https://github.com/webfold-ai/cast-tirex)
under the NXAI Community Licence.
