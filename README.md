# `modelfold`

> The ML primitives of `x = B/U` — emit (GPU kernel-gen), carrier
> (quantization), and the fold (closed-form training) — standing
> on the hashtrinity Table. The reusable substrate a serving
> application composes.

`modelfold` is the Ptyktos Rust ML substrate. It exposes:

- `modelfold::auto` — closed-form GBM distillation (`AutoUnit`).
  Direct public API; consumed by
  [`Ptyktos/guardfold/benches/jev-as-judge`](https://github.com/Ptyktos/guardfold/tree/main/benches/jev-as-judge).
- `modelfold::foldtrain` — closed-form ridge solver
  (`FoldTrainer`, the order-free monoid-accumulate the bench counts
  on).
- `modelfold::spectral` — `Coupling::fold`, `SpectralEncoder`,
  `top_modes(k, n_steps)`.
- `modelfold::cast` / `modelfold::simt_nn` / `modelfold::text` /
  `modelfold::pipeline` / … — internal subcrates; some are
  feature-gated, some are dev-only.

## License

[FSL-1.1-ALv2](./LICENSE) (Functional Source License, Version 1.1,
ALv2 Future License). Converts to Apache 2.0 on 2030-01-01. The
same license is in use across the Ptyktos ecosystem:
`guardfold`, `sangsec`, `webfold`, `bedrock-fix`, `ptyktos-qa`,
`glossa`, `apeiron`.

## Run the headline

```rust
use modelfold::auto::{AutoUnit, Decision, DistillConfig, Witness};

let cfg = DistillConfig::default();
let unit = AutoUnit::distill(&witnesses, &cfg)?;  // closed-form, no GPU

match unit.decide(&input_text) {
    Decision::Deopt => { /* deopt / escalate */ }
    Decision::FastPath { class, proba } => { /* proceed */ }
    Decision::Score { probabilities, confidence, .. } => { /* cascaded */ }
    Decision::Noul { noul } => { /* binary gate */ }
}
```

The [`guardfold`](https://github.com/Ptyktos/guardfold) substrate
sits BELOW this; `modelfold::auto::AutoUnit` is the `guardfold::Guard`
+ a multiclass GBM head. `benches/jev-as-judge/` runs both side-by-side.

## Run the bench

The bench lives in
[`Ptyktos/guardfold/benches/jev-as-judge`](https://github.com/Ptyktos/guardfold/tree/main/benches/jev-as-judge)
because the substrate under test is `guardfold`, not `modelfold`.
`modelfold` is one comparator in the bench. The bench's drift
detector catches `modelfold::auto` regressions automatically — no
need to maintain a separate `modelfold/benches/` here.

## Cross-links

`modelfold` is one project in the broader Ptyktos portfolio:

- [`Ptyktos/guardfold`](https://github.com/Ptyktos/guardfold) —
  the substrate under test. `modelfold::auto::AutoUnit` calls
  into `guardfold::Guard::calibrate` for its admission boundary.
- [`Ptyktos/wimse`](https://github.com/Ptyktos/wimse) — Workload
  Identity for Mesh Services. Adjacent Ptyktos consumer of
  `modelfold::auto`.
- [`Ptyktos/hermes-agent`](https://github.com/Ptyktos/hermes-agent) —
  Ptyktos' agent runtime. Routes through `modelfold::auto` for
  tool-call admission.
- [`Ptyktos/sondera-coding-agent-hooks`](https://github.com/Ptyktos/sondera-coding-agent-hooks) —
  Ptyktos' agent-hooks library.
- [`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker) — the
  Ptyktos maintenance control plane. Audits `modelfold`'s
  dependencies.
- [`Ptyktos/json-render`](https://github.com/Ptyktos/json-render) —
  the universal JSON renderer that `modelfold` uses via the
  `hashtrinity` codec.
- [`Tasmanian-Cloud/loro`](https://github.com/Tasmanian-Cloud/loro) —
  the Ptyktos-local event log; pairs with `modelfold::auto` for
  the audit trail.

See [`docs/PORTFOLIO.md`](./docs/PORTFOLIO.md) for the full
cross-reference.

## Development

```bash
git clone https://github.com/Ptyktos/modelfold.git
cd modelfold
cargo build --release
cargo test --release
```

## License

[FSL-1.1-ALv2](./LICENSE). The standard Ptyktos license. See
[`SECURITY.md`](./SECURITY.md) for the security policy and
[`CONTRIBUTING.md`](./CONTRIBUTING.md) for contribution rules.
