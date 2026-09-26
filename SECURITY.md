# Security policy

`modelfold` is a Rust ML substrate: closed-form training primitives,
the fold monoid, hashtrinity codec, AutoUnit distillation, spectral
primitives. The crate is **read-only** in the public release path
(spectators see outputs, never see the underlying witness set).

The Ptyktos ecosystem-wide security policy is at
[Ptyktos/caretaker](https://github.com/Ptyktos/caretaker) — `modelfold`
contributes to that policy and complies with it. This document
covers the `modelfold`-specific surface.

## Threat model

`modelfold` is offline-only by default: training and inference are
in-process. Threats are:

1. **Adversarial witness construction.** `AutoUnit::distill` accepts
   a `Vec<Witness>`; an attacker that controls all witnesses could
   train a unit that admits whatever they want. Same model as
   `guardfold::Guard::calibrate` — see
   [guardfold/SECURITY.md](https://github.com/Ptyktos/guardfold/blob/main/SECURITY.md).
2. **DistillConfig abuse.** `DistillConfig::holdout_frac` and
   `min_holdout_accuracy` exist to prevent the obvious
   over-fit. Don't weaken the default; if you do, the bench's drift
   detector will fire.
3. **`Coupling::fold` DoS.** A witness pool of > 1M entities is
   O(N²) on a `fold` call. Pre-filter at the caller.
4. **`spectral::SpectralEncoder::top_modes(k, n_steps)` without
   bounding `n_steps`.** Infinite loop if `k` is not < the
   matrix dimension. The constructor clamps; the documented contract
   is that `k < dim`.

## Out of scope

- Anything in the workspace that depends on `guardfold::verdict-consult`
  or on the bench in `Ptyktos/guardfold/benches/jev-as-judge` —
  those have their own security policies.
- Anything in Ptyktos-side service / integration code that calls
  modelfold through FFI — that's a Ptyktos-consumer concern, not
  modelfold's.

## Reporting a vulnerability

Ptyktos-wide: **`security@ptyktos.com`**. Use the PGP key in
`docs/PGP-KEY.asc` (or request via the same alias if not yet
public). The Ptyktos security alias coordinates
cross-project response.

## Response targets

| Severity | First response | Triage target | Fix target |
|---|---|---|---|
| Critical (training data exfiltration, model-side RCE) | 24h | 48h | 7d |
| High (admission can be skipped, DoS) | 48h | 7d | 30d |
| Medium (subtle numerical drift, missing fail-closed) | 5d | 14d | 60d |
| Low (perf regression, docs) | next release window | next release window | next release window |

These are Ptyktos-internal targets, not contractual SLAs. Critical
issues are coordinated with downstream consumers (guardfold, opsfold,
bedrock, bedrock-fix, ptyktos-agent, ai-gateway) on the security
advisor list.

## Dependency audit

`cargo-deny` is run by the Ptyktos-wide
[`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker) on every
CI run; see the bench in `Ptyktos/guardfold/benches/jev-as-judge`
for the exact deny.toml shape.

## SBOM

`modelfold` does not currently publish an SBOM. The workspace
can be CycloneDX-bumped on request by
`cargo cyclonedx --format json --workspace` from the root.

## License

This policy applies to `modelfold` under [FSL-1.1-ALv2](./LICENSE).
It will convert to Apache 2.0 on 2030-01-01 alongside the rest of
the project.
