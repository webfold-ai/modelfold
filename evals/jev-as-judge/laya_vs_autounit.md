# Laya vs AutoUnit — regression comparison


Laya is captured by `scripts/capture_laya.py` (one-shot Python that runs
Laya's Router.predict on every JEV-bench test row and saves the
decisions). The Rust bench consumes the captured NDJSON with
hashtrinity's codec — no Python in the binary, no reqwest, no
HF access.


| split | AutoUnit acc (admitted) | Laya acc | Δ (auto - laya) | Laya mean conf |
|---|---:|---:|---:|---:|
| derivation_check | 0.8889 | 0.5833 | +0.3056 | 0.7354 |
| elaborate_wrong_answer | 0.7647 | 0.5556 | +0.2092 | 0.5727 |
| fact_verification | 1.0000 | 1.0000 | +0.0000 | 0.7674 |
| hhh_alignment | 0.8889 | 0.2778 | +0.6111 | 0.4622 |

## Reading

The AutoUnit column is what `cargo run --release` produces on this
machine (deterministic across runs); the Laya column is what Laya's
`Router.predict` produces on its English checkpoint at capture time.
Different backends, different substrate; the comparison is structural,
not a regression check that Laya has changed.

