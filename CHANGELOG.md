# Changelog

All notable changes to `modelfold` are documented in this file.

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
under [Apache-2.0](./LICENSE).

## [Unreleased]

### Changed
- **Licence: Apache-2.0** (relicensed 2026-11-08). Earlier entries that mention FSL-1.1-ALv2 are historical.
- **Caretaker pass** — `CHANGELOG.md` (this file), `CONTRIBUTING.md`,
  `SECURITY.md`, `LICENSE`, `README.md`, `.github/dependabot.yml`,
  `.github/CODEOWNERS`, `docs/PORTFOLIO.md` added.
- **License** — `MIT` → `FSL-1.1-ALv2` (the Ptyktos standard). The
  conversion date is 2030-01-01.

### Added
- **`bench_harness`** — the JEV-as-Judge reproducer's modelfold-side
  hook (`modelfold::auto::AutoUnit`) is now a documented comparator
  in the Ptyktos-wide benchmark story. The bench itself lives at
  [`Ptyktos/guardfold`](https://github.com/Ptyktos/guardfold)'s
  `benches/jev-as-judge/` workspace member.

## [0.5.0] — 2026-09 (extraction)

### Added
- **`modelfold::auto`** — extracted from the pre-port `auto` repo.
  The Ptyktos ecosystem has standardized on `modelfold::auto::AutoUnit`
  as the canonical closed-form GBM distillation layer.
- **AutoUnit distillation** — `AutoUnit::distill(sketches,
  DistillConfig) -> Result<AutoUnit, DistillError>`. The MulticlassGbm
  uses `quantile-bin edges` for the bucket set, a single shared
  soft-max head, and a calibrated split-conformal `Guard` for the
  admission boundary.
- **`Decision::{Deopt, FastPath, Score, Noul}`** — public enum
  covering the same shape Jev / Laya / Cohere all expose. Direct
  cross-comparability is the point.

## [0.4.0] — 2026-08 (pre-extraction, in `auto` repo)

### Added
- The pre-port `auto` crate's full surface — 1,400 files of Ptyktos
  ML primitives, organized around `Coupling::fold`, `Spec::run`,
  `Train::ridge`, and the `run_eval.rs::FoldTrainer` monoid.

This is the entry where the pre-port history ends and the
modelfold-side history begins.
