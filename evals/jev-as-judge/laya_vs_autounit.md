# Laya vs AutoUnit — regression comparison


Laya is captured by `scripts/capture_laya.py` (one-shot Python that runs
Laya's Router.predict on every JEV-bench test row and saves the
decisions). The Rust bench consumes the captured NDJSON with
hashtrinity's codec — no Python in the binary, no reqwest, no
HF access.


| split | AutoUnit acc (admitted) | Laya acc | Δ (auto - laya) | Laya mean conf |
|---|---:|---:|---:|---:|
| hhh_alignment | 0.8889 | 0.2778 | +0.6111 | 0.4622 |

## Reading

The AutoUnit column is what `cargo run --release` produces on this
machine (deterministic across runs); the Laya column is what Laya's
`Router.predict` produces on its English checkpoint at capture time.
Different backends, different substrate; the comparison is structural,
not a regression check that Laya has changed.

