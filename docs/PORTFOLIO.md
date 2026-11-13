# `modelfold` cross-portfolio

This document maps `modelfold` to its peer projects in the
[Ptyktos](https://github.com/Ptyktos) and
[Tasmanian-Cloud](https://github.com/Tasmanian-Cloud) GitHub orgs.
`modelfold` is the Ptyktos Rust ML substrate; the substrate under
test in the JEV-as-Judge benchmark is
[`guardfold`](https://github.com/Ptyktos/guardfold). `modelfold::auto`
sits ABOVE `guardfold` and consumes it.

## Direct consumers of `modelfold::auto`

| Consumer | What it uses | How |
|---|---|---|
| [`Ptyktos/guardfold/benches/jev-as-judge`](https://github.com/Ptyktos/guardfold/tree/main/benches/jev-as-judge) | `modelfold::auto::AutoUnit` as the closed-form GBM comparator. | Path-dep `../../../modelfold`; the bench reports drift against a pinned `modelfold::auto`-shaped baseline. |
| `opsfold` | `modelfold::auto` for ops-time decisioning. | Direct path-dep. |
| `bedrock` | `modelfold::auto` (re-exported as a modelfold-shaped API). | Path-dep. |
| `bedrock-fix` | Same as bedrock. | Path-dep. |
| [`Ptyktos/wimse`](https://github.com/Ptyktos/wimse) | `modelfold::auto` (re-exported) for auth-decision. | Path-dep. |
| [`Ptyktos/hermes-agent`](https://github.com/Ptyktos/hermes-agent) | `modelfold::auto` for tool-call admission. | Path-dep. |
| [`Ptyktos/sondera-coding-agent-hooks`](https://github.com/Ptyktos/sondera-coding-agent-hooks) | `modelfold::auto` for per-hook admission. | Path-dep. |
| `ptyktos-agent` (Ptyktos' agent runtime) | `modelfold::auto` for tool-decision. | Path-dep. |
| `sangdb` | Indirect — `modelfold::auto` powers the `auto_unit` decision. | Path-dep. |
| `ai-gateway` | `modelfold::auto::Decision` shape for the verdict flow. | Path-dep. |

## `modelfold` consumes

| Crate | Where | Why |
|---|---|---|
| [`guardfold`](https://github.com/Ptyktos/guardfold) | path-dep | The split-conformal admission guard. `modelfold::auto::AutoUnit::distill` calibrates its admission boundary using `guardfold::Guard::calibrate`. |
| `wirefold` (git ref) | git-dep | The I/O codec (`parse_surface` / `render_surface`). `modelfold::auto::contract.rs` walks `SyntaxTerm` directly. |
| `transcode` (git ref) | path-dep | Optional wire format for the `modelfold::auto::Contract` rule encoding. |
| `candle-core` (optional) | feature-gated | Used by `modelfold::simt_nn` and `modelfold::text` for tensor ops. Not on the headline path. |
| `linfa` (optional) | feature-gated | Used by `modelfold::spectral`. Not on the headline path. |
| `ndarray` | path-dep | Used by `modelfold::text`, `modelfold::spectral`. |

## Ptyktos ecosystem

- [`Ptyktos/guardfold`](https://github.com/Ptyktos/guardfold) — the
  substrate `modelfold::auto` wraps. The
  [`benches/jev-as-judge`](https://github.com/Ptyktos/guardfold/tree/main/benches/jev-as-judge)
  workspace member runs the comparability harness.
- [`Ptyktos/wimse`](https://github.com/Ptyktos/wimse) — Workload
  Identity for Mesh Services. Adjacent consumer of
  `modelfold::auto`.
- [`Ptyktos/hermes-agent`](https://github.com/Ptyktos/hermes-agent) —
  Ptyktos' agent runtime. `modelfold::auto` is the tool-call
  admission primitive.
- [`Ptyktos/sondera-coding-agent-hooks`](https://github.com/Ptyktos/sondera-coding-agent-hooks) —
  Ptyktos' agent-hooks library. `modelfold::auto` powers the
  per-hook admission.
- [`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker) — the
  Ptyktos maintenance control plane. Audits `modelfold`'s deps.
- [`Ptyktos/json-render`](https://github.com/Ptyktos/json-render) —
  Ptyktos' universal JSON renderer (the source of `wirefold`).
- `opsfold`, `bedrock`, `bedrock-fix`, `sangdb`, `ai-gateway`,
  `ptyktos-agent` — other Ptyktos Rust consumers.
- [`Ptyktos/sdirstat`](https://github.com/Ptyktos/sdirstat),
  [`Ptyktos/youtube-transcript-search`](https://github.com/Ptyktos/youtube-transcript-search),
  [`Ptyktos/arxiv-search`](https://github.com/Ptyktos/arxiv-search) —
  Ptyktos-side tooling (not direct consumers).

## Tasmanian-Cloud side (infrastructure)

[Tasmanian-Cloud](https://github.com/Tasmanian-Cloud) is the
infrastructure side of the Ptyktos org. Projects that interact
with `modelfold`:

| Project | What it is | Relation |
|---|---|---|
| [`Tasmanian-Cloud/loro`](https://github.com/Tasmanian-Cloud/loro) | The Ptyktos-local event log (CRDT). | Pairs with `modelfold::auto`'s decision for the audit trail. |
| [`Tasmanian-Cloud/logosgraph`](https://github.com/Tasmanian-Cloud/logosgraph) | Knowledge graph. | Adjacent (powers the `sangdb` ontology store). |
| [`Tasmanian-Cloud/iroh`](https://github.com/Tasmanian-Cloud/iroh) (and `-blobs`, `-gossip`, `-services`, `-doctor`, `-tor-transport`, `-ssh`) | iroh mesh stack. | N/A directly. |
| [`Tasmanian-Cloud/freighter`](https://github.com/Tasmanian-Cloud/freighter) | The Ptyktos container-image registry. | Publishes modelfold images. |
| [`Tasmanian-Cloud/cloud-detect`](https://github.com/Tasmanian-Cloud/cloud-detect) | Small detection utility. | N/A. |
| [`Tasmanian-Cloud/flexprice`](https://github.com/Tasmanian-Cloud/flexprice), [`-front`](https://github.com/Tasmanian-Cloud/flexprice-front) | Ptyktos billing surface. | N/A. |
| `Tasmanian-Cloud/.github`, `Tasmanian-Cloud/followers`, `Tasmanian-Cloud/ansible-playbook-patroni-debian`, `Tasmanian-Cloud/crowdsec-seclists` | Org metadata / infrastructure. | N/A. |

## Why this map exists

Three reasons:

1. **Discoverability for new Ptyktos contributors.** A new
   maintainer opens `modelfold/README.md`, sees the substrate
   description, and needs to know which other crates consume it.
   This page is the answer.
2. **Release coordination.** When `modelfold::auto` does a
   semver-bump release, downstream consumers
   (`guardfold/benches/jev-as-judge`, `opsfold`, `bedrock`,
   `bedrock-fix`, `ai-gateway`, `wimse`, `hermes-agent`,
   `sondera-coding-agent-hooks`) need a heads-up. The release
   workflow's `version-bump` job notifies them via
   [`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker).
3. **CVE response.** When a CVE lands in `wirefold` / `apeiron` / `serde`
   / any dep `modelfold` shares with the consumers, the
   `SECURITY.md` policy at this repo's root calls out the consumer
   list and the response time. This page is the canonical list.

## Cross-references inside this repo

- [`README.md`](../README.md) — project headline.
- [`BENCHMARKS.md`](../BENCHMARKS.md) — the public-claim doc (not in
  this repo; the bench lives at
  [`Ptyktos/guardfold/benches/jev-as-judge`](https://github.com/Ptyktos/guardfold/tree/main/benches/jev-as-judge)).
- [`SECURITY.md`](../SECURITY.md) — security policy + consumer list.
- [`CHANGELOG.md`](../CHANGELOG.md) — releases; consumers notified
  via the Ptyktos-wide `caretaker` release on the same `v*.*.*` tag.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — contribution rules + semver.
