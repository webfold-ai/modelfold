# jev-as-judge-bench

> Reproduction of Li/Miao/Krishnan/Padman, "JEV-as-a-Judge: Accept When
> Confident, Escalate When Unsure", arXiv:2609.26550 (Sept 22 2026)
> against `modelfold::auto::AutoUnit`.

Headline result: AutoUnit lands within the JEV substrate's regime on
the splits where bag-of-words is right-shaped (HHH alignment, fact
verification) and on the splits where lexical overlap is dense
(elaborate-wrong-answer paraphrases of the same topics). On the
math-notation split (derivation_check), the unigram-Jaccard guard's
coverage is the constraint, not the accuracy. Numbers in `report.md`,
machine-readable in `report.json`.

## Layout

- `Cargo.toml` — standalone crate, modelfold as a path dep; empty
  `[workspace]` table breaks out of the auto workspace.
- `main.rs` — binary entry, plumbs CLI args, calls `run_eval` and
  `cascade`; flat layout per task.
- `run_eval.rs` — eval driver: split discovery, JSONL row reading,
  distill + decide + cascade loop, ECE computation, report writers.
- `cascade.rs` — the frozen cascade (accept confident, refuse the rest);
  threshold derived from the unit's training-set median confidence.
- `splits/<name>/{train,test}.jsonl` — offline-recreated splits shaped
  after the paper's published splits (HHH alignment, evidence-grounded
  factuality, derivation-check, elaborate-wrong-answer).
- `splits/<name>/README.md` — per-split metadata; cites the paper for
  shape, documents the offline recreation.
- `report.md` / `report.json` — per-split three-column table, both
  cascade readings, confusion matrices, honest diagnosis, provenance.

## Reproduce

```
cd /home/ctown/projects/auto/evals/jev-as-judge
cargo run --release --bin jev-as-judge-bench
```

## Constraints honoured

- Read-only on `modelfold/src/`, `auto-runtime/`, `auto-cli/`, every
  crate other than this one. The path dep on modelfold is consumed,
  not modified.
- No network. No frontier-model calls. The paper itself
  (arXiv:2609.26550) is not fetched; its splits are recreated offline
  per the per-split README.md.
- No push. The repo gets the new dir; nothing else changes.
- Workspace scope: `auto/Cargo.toml`'s members list is NOT modified;
  this crate declares its own empty `[workspace]`.
