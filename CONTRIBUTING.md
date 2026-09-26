# Contributing to `modelfold`

`modelfold` is the Ptyktos Rust ML substrate: closed-form training
primitives (the fold), hashtrinity codec, AutoUnit distillation,
spectral/auto/sparse_fft/cast / simt_nn submodules. Dual-licensed
under [FSL-1.1-ALv2](./LICENSE) (the Ptyktos standard).

## Repo layout

`modelfold` is a Cargo workspace of ~30+ subcrates. Most are
internal to Ptyktos-only consumers (modelfold::foldtrain, modelfold::cast,
modelfold::simt_nn, …); the public surface is `modelfold::auto`
(closed-form GBM distillation, lives in `src/auto/`).

## Dev setup

```bash
git clone https://github.com/Ptyktos/modelfold.git
cd modelfold
cargo build --release
cargo test --release
```

Most subcrates have a feature flag for the optional dev-only deps
(`simt_nn` needs `candle`; `cast` needs `transcode`; `spectral`
needs `linfa` etc.). The default `cargo build` builds the headless
primitives only.

## Semver

`modelfold` follows strict semver:

- **Major** for any breakage in the `modelfold::auto` public surface
  (`AutoUnit::distill` signature, `Decision` enum variants,
  `Witness` struct fields, `DistillConfig` field types, the
  `DistillError` enum). Also for changes to the `modelfold::foldtrain`
  ridge-solver contract.
- **Minor** for any new public surface — new submodule, new
  feature, new auto-distillation flag.
- **Patch** for documentation, internal refactors, CI changes,
  `bench/` artefact refreshes.

Subcrates internal to Ptyktos-only consumers do not have separate
semver tracks; they move with `modelfold` itself.

## Commit messages

Conventional Commits, scoped to the affected subcrate:

- `auto:` — changes to `modelfold::auto` (AutoUnit, Decision, etc.)
- `foldtrain:` — changes to `modelfold::foldtrain` (the
  closed-form ridge solver, the monoid-accumulate that the bench
  counts on).
- `spectral:` — changes to `modelfold::spectral` (Coupling,
  SpectralEncoder).
- `bench:` — changes to `modelfold/benches/` artefacts.
- `docs:` / `meta:` / `ci:` — tooling, docs, and ops.

Examples:
```
auto: fix AutoUnit::distill to clamp alpha to (0, 1000)
foldtrain: enforce fold's right-is-identity monoid property
bench: refresh jev-as-judge report.json baseline
```

## Pull requests

PRs land when:

1. `cargo build --release` is clean on the workspace.
2. `cargo test --release` is clean on the subcrate you changed.
3. If `modelfold::auto` is touched, the bench in
   [`Ptyktos/guardfold/benches/jev-as-judge`](https://github.com/Ptyktos/guardfold/tree/main/benches/jev-as-judge)
   reports CLEAN at 1pp drift against the committed baseline
   (the bench's drift detector is in the guardfold repo, not here).
4. `[Unreleased]` in `CHANGELOG.md` describes the change.

## Release process

Tagged on `main` by maintainers:

- `git tag v0.5.1` after a minor / patch bump; `git push --tags`.
- The release workflow at `/.github/workflows/release.yml` (when
  added) drafts the GitHub release from `CHANGELOG.md`
  `[Unreleased]` content and publishes the workspace to crates.io.
- The bench in `Ptyktos/guardfold/benches/jev-as-judge` is bumped
  in lockstep with `modelfold`; the bench's `[Unreleased]`
  section notes the substrate bump.

## License

By contributing, you agree your contributions are licensed under the
same [FSL-1.1-ALv2](./LICENSE) terms as the rest of the project.
The Future License clause converts contributions to Apache 2.0 on
2030-01-01 alongside the rest of the codebase.

## Codeowners

`.github/CODEOWNERS` lists the maintainers per directory. New
files in `src/auto/` require a `auto:` maintainer; new files in
`src/foldtrain.rs` require a `foldtrain:` maintainer.
