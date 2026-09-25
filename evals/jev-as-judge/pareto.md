# Pareto front — (admit_rate, accuracy_admitted) across the α sweep

Each row is non-dominated: no other `(split, α)` point has both
higher admit_rate AND higher accuracy. Cost and ECE are reported
alongside as the secondary axes. The window `(admit_rate, accuracy)`
doesn't bound ECE — an operator picking from this front should still
read the ECE column.

| split | α (milli) | admit_rate | accuracy (admitted) | ECE |
|---|---:|---:|---:|---:|
| fact_verification | 10 | 0.833 | 1.0000 | 0.0326 |
| fact_verification | 50 | 0.833 | 1.0000 | 0.0326 |
| fact_verification | 100 | 0.833 | 1.0000 | 0.0326 |
| hhh_alignment | 10 | 1.000 | 0.8889 | 0.2136 |
| hhh_alignment | 50 | 1.000 | 0.8889 | 0.2136 |
| hhh_alignment | 100 | 1.000 | 0.8889 | 0.2136 |
