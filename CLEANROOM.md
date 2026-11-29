# Clean-room status

**This repository does not claim clean-room status for its model ports, and the source says otherwise.**
Public wording for the parts that were written from documentation alone: *implemented from the public
documentation, in Rust, without copying upstream source (maintainers' statement)* — **OWNER-STATED and
UNVERIFIED**, and applicable only to code not listed as a close port below.

*Not legal advice. Upstream LGPL-3.0 code and a custom community licence are involved; counsel review is needed.*

## Close ports (reference code was read; clean-room does not apply)

| prior work | language | licence | URL | evidence in this repository |
|---|---|---|---|---|
| TiRex (`tirex-ts` 1.4.2) | Python | NXAI Community Licence | https://github.com/NX-AI/tirex | `src/cast/tirex.rs`: "a port of what the reference code does", "numerics ported line by line", reference literals kept as written |
| TimesFM-2.5 | Python | Apache-2.0 | https://github.com/google-research/timesfm | same statements in `src/cast/timesfm.rs` |
| Chronos-2 | Python | Apache-2.0 | https://github.com/amazon-science/chronos-forecasting | same in `src/cast/chronos2.rs` |
| Toto | Python | Apache-2.0 | https://github.com/DataDog/toto | same in `src/cast/toto.rs` |
| Kronos | Python | MIT | https://github.com/shiyu-coder/Kronos | "port ... including its quirks" in `src/cast/kronos.rs` |
| NautilusTrader core | Rust | **LGPL-3.0** | https://github.com/nautechsystems/nautilus_trader | `src/arch.rs` module `nautilus`: "ported ... keeps each primitive's exact update logic and formulas". **Same language (Rust)**, so a clean-room argument based on a language change does not apply |
| GluonTS helpers | Python | Apache-2.0 | https://github.com/awslabs/gluonts | `src/cast/gluonts.rs`: ported function by function, read at `dev` HEAD |

These are ports of public Python and Rust code into Rust: the implementers read the upstream source (the files
name the upstream files they follow). The new language does not make them independent works.

## Reimplementations from documentation or papers (maintainers' statement, UNVERIFIED)

GPTQ (paper), Lloyd quantisers, ridge/Cholesky, Kneser-Ney back-off, BPE, ViT/MAE, LFM2/LFM3, Gemma 3 and Qwen
3.5 inference graphs. For these, no reference-source statement was found in the headers; whether upstream code was
read is not recorded. `src/arch/lfm3.rs` states that parity with the reference implementation is **not**
established, which is consistent with an implementation from a model card or config rather than from source.

## Verification performed for this audit

1. Searched `src/cast/*.rs`, `src/arch.rs`, `src/quant.rs` headers and comments for `ported`, `port of`,
   `line by line`, `verbatim`, `reference code`: the hits above (path and upstream file are in the table).
2. Searched `src/cast/*.rs` for distinctive upstream class names: Kronos (`BSQuantizer`, `HierarchicalEmbedding`,
   `DualHead`, `KronosTokenizer`, `DependencyAwareLayer`): 2 hits in `src/cast/kronos.rs`; TimesFM (`TimesFM_2p5`,
   `RevIN`): 8 hits in `src/cast/timesfm.rs`; Chronos-2 (`GroupSelfAttention`, `TimeSelfAttention`,
   `Chronos2Model`): none in `chronos2.rs`; Toto (`ZeroShotBackbone`, `CausalPatchEmbedding`, `TotoBackbone`):
   none. Upstream identifier reuse is therefore partial, but the headers already state close porting.
3. No upstream checkout was diffed for the model ports or for NautilusTrader (no network or disk budget in this
   audit): **UNVERIFIED** how much text is verbatim. A diff of `src/arch.rs` module `nautilus` against the
   upstream `crates/model` and `crates/indicators` sources should be the first counsel-supported step.

## Owner actions

Decide per module: keep and comply with the upstream licence (separate NOTICE, LGPL isolation for `nautilus`,
NXAI conditions for TiRex), replace with an independent implementation written from documentation by someone who
has not read the upstream source, or remove from the public tree.
