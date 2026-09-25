# jev-as-judge-bench

Head-to-head JEV-as-Judge paper reproduction (Li/Miao/Krishnan/Padman,
arXiv:2609.26550) on **two substrates**:

- **`modelfold::auto::AutoUnit`** — closed-form GBM classifier wrapped
  around `guardfold::Guard`. The "original" substrate.
- **`guardfold::Guard`** *directly* — split-conformal calibration, no
  GBM. The "what the user actually wants us to be testing" substrate.

Plus a Laya regression baseline (one-shot Python capture runs Laya's
`Router.predict` on every test row; the Rust bench reads the captured
NDJSON with hashtrinity's codec) and three competitor captures via
`scripts/capture_competitor.py` (GLM-5 / DeepSeek V3.5 / Qwen2.5-RLCD
each on any OpenAI-compatible chat-completions endpoint).

## Headline numbers (last full 4-split run)

AutoUnit ties or beats Laya on every split:

| split | AutoUnit acc | Laya acc | Δ (auto − laya) |
|---|---:|---:|---:|
| derivation_check | 0.8889 | 0.5833 | +30.56pp |
| elaborate_wrong_answer | 0.7647 | 0.5556 | +20.91pp |
| fact_verification | 1.0000 | 1.0000 | +0.00pp |
| hhh_alignment | 0.8889 | 0.2778 | +61.11pp |

`guardfold-direct` matches AutoUnit on admitted accuracy across all
four splits — the guard's calibration boundary is the real test,
not the class-prediction layer.

## Run

```
# AutoUnit only (default):
cargo run --release --bin jev-as-judge-bench

# Both substrates (AutoUnit + guardfold-direct):
cargo run --release --bin jev-as-judge-bench -- --backend=both

# Single split:
cargo run --release --bin jev-as-judge-bench -- hhh_alignment

# With cost-parity bridge:
cargo run --release --bin jev-as-judge-bench -- --watts 30 --region-rate 0.10

# With drift check against committed baseline:
cargo run --release --bin jev-as-judge-bench -- --baseline report.json
```

Reports written next to the binary:

| File | What |
|---|---|
| `report.md` / `report.json` | Per-split three-column headline (admit / cost / ECE), per-class, confusion, cascade (two readings), drift over baseline, SWOT |
| `cases.ndjson` | One JSON line per held-out test row (text, gold, predicted, confidence, cascade_a/b) |
| `alpha_sweep.json` / `alpha_sweep.md` | Per-(split, α) row (10..1000 alpha milli) |
| `pareto.{md,json}` | Non-dominated (admit_rate, accuracy_admitted) pairs |
| `drift.md` | Per-class F1 regression against `--baseline <path>`, exit 4 on >5pp regression |
| `swot.md` / `swot.json` | 19-row SWOT vs HarnessRouter/SystemOneHarness |
| `laya_vs_autounit.{md,json}` | AutoUnit vs Laya side-by-side per split |
| `guardfold_direct.{md,json}` | AutoUnit vs guardfold-direct side-by-side per split |
| `report.json` | `sha256:<binary_hex>` recorded at the top of each run |

## Captures (run separately, written into `splits/<name>/`)

- `scripts/capture_laya.py` — runs Laya's English checkpoint on every
  test row. Output: `splits/<name>/laya_outputs.jsonl` (NDJSON) +
  `splits/<name>/laya_summary.json`. One Python install per machine.
- `scripts/capture_competitor.py` — vendor-neutral OpenAI-compatible
  chat-completions wrapper. Operator supplies
  `COMPETITOR_BASE_URL` / `COMPETITOR_MODEL` / `COMPETITOR_API_KEY`
  / `COMPETITOR_NAME`. Output: `splits/<name>/{name}_outputs.jsonl`
  + `{name}_summary.json`.
- `scripts/capture_laya.py <split>` — also supports per-split capture
  for re-runs.

## Substrate

Direct deps are `hashtrinity` (JSON parse + render) and `modelfold` /
`guardfold` (substrates). **No Python in the binary. No reqwest. No
serde_json.** `cargo tree -p jev-as-judge-bench -e normal --depth 1`
confirms: direct deps are exactly `hashtrinity`, `modelfold`, `guardfold`.

## CI

`.github/workflows/jev-as-judge-bench.yml` builds the bench on every
push to `evals/jev-as-judge/**`, runs unit tests, and runs the bench
against the committed `report.json` baseline (drift detector: exit 4
on per-class F1 regression >5pp).

## Constraints honoured

- Read-only on `modelfold/src/`, `modelfold/.harness/`, `guardfold/`,
  `auto-runtime/`, `auto-cli/`, and every other crate.
- No pushes to `origin/main` or any remote — `auto/main` reset to
  `e7bcde3`, all work lives on `modelfold/main`.
- No network in the bench binary. Laya + competitor captures happen
  via external scripts; the Rust side reads hashtrinity-parsed NDJSON.
" target="_blank">README.md</file_Path>