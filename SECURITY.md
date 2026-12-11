# Security policy

`modelfold` is a Rust ML library: closed-form training primitives, the fold monoid, the wirefold codec,
AutoUnit distillation, spectral primitives and native inference kernels. It is a preview build with no
support or response-time guarantee; reports are handled on a best-effort basis. Only the latest `main`
receives fixes.

## Threat model

`modelfold` is offline-only by default: training and inference are in-process. Threats are:

1. **Adversarial witness construction.** `AutoUnit::distill` accepts a `Vec<Witness>`; an attacker that
   controls all witnesses could train a unit that admits whatever they want. Same model as
   `guardfold::Guard::calibrate`.
2. **DistillConfig abuse.** `DistillConfig::holdout_frac` and `min_holdout_accuracy` exist to prevent the
   obvious over-fit. Do not weaken the defaults.
3. **`Coupling::fold` DoS.** A witness pool of more than 1M entities is O(N^2) on a `fold` call. Pre-filter at
   the caller.
4. **`spectral::SpectralEncoder::top_modes(k, n_steps)` without bounding `n_steps`.** The documented contract is
   that `k < dim`; the constructor clamps.
5. **Untrusted model files.** The pretrained-model loaders read checkpoints downloaded by the user; treat
   checkpoints from untrusted sources as untrusted input.

## Reporting a vulnerability

Use GitHub private vulnerability reporting: the **Security** tab of
https://github.com/webfold-ai/modelfold, then **Report a vulnerability**. Please do not open a public issue
for a suspected vulnerability.

## Dependency audit

`cargo-deny` and `cargo-audit` run in CI (see `deny.toml`, `.cargo/audit.toml` and
`.github/workflows/supply-chain.yml`). `modelfold` does not publish an SBOM; one can be generated with
`cargo cyclonedx --format json --workspace`.

## License

This policy applies to `modelfold` under [Apache-2.0](./LICENSE).

## Contact

Security: security@webfold.ai. Privacy requests: privacy@webfold.ai.
