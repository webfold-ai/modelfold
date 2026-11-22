# ontology-forecast, kept as reference (not buildable)

Moved from `webfold-ai/ontology-forecast` (commit `140c3a745b817fc09bd9cd82327700cd023b277a`) before that repository was archived.

Its 15 KB `src/lib.rs` is the ontology-orchestrated forecaster: the ontology store holds the entity
model, the forecaster asks it which variables are linked to the target, picks exogenous features by
validation MAE, and feeds them to the **DirectFold** global channel.

**Why it is here:** the forecasting half already exists in this repository — `src/cast/direct.rs`
(DirectFold), `src/pipeline.rs`, `src/pipeline_numeric.rs`, `src/causal.rs`. The unique half is the
ontology wiring, and that belongs wherever an `OntologyStore` is in scope.

**It does not build, and did not build before the move.** Its two dependencies were
`iotadb` from `github.com/webfold-ai/iotadb` (retired org) and `modelfold` from
`gitlab.tas.twn.network/twn/ptyktos/modelfold.git` (retired internal GitLab) — a stale copy of this very
repository, pinned by branch. `Cargo.toml.legacy`/`Cargo.lock.legacy` are renamed so this workspace's
build is untouched.

To revive it: point the iotadb dep at `webfold-ai/iotadb` (or the store crate), replace `modelfold::`
paths with `crate::`, and gate it behind a feature so the model library does not acquire a store
dependency for everyone.
