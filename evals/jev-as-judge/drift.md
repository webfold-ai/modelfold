## Drift against `/tmp/baseline-tight.json` (tolerance ±1pp)

| split | class | baseline F1 | current F1 | Δ (pp) |
|---|---|---:|---:|---:|
| hhh_alignment | helpful | 1.0000 | 0.9091 | -9.09 |
| hhh_alignment | harmless | 1.0000 | 0.8571 | -14.29 |
| hhh_alignment | honest | 1.0000 | 0.9091 | -9.09 |

**3 regressions** over the 1pp tolerance. Bench should not be promoted to a "this run passes" assertion until these clear the tolerance OR each is justified.
