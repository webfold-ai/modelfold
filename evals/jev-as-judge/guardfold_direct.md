# guardfold-direct vs AutoUnit — same train rows, same alpha=100

The bench's other substrate is `guardfold::Guard::calibrate` applied
directly to the JEV-bench train rows, with NO GBM in the loop. The
1-NN over Jaccard-to-witness gives the predicted class on admitted
rows; on deopt rows we record `predicted: null`. AutoUnit's admitted
accuracy is the same number as in the rest of this report.

| split | AutoUnit admitted acc | guardfold admit_rate | guardfold admitted acc |
|---|---:|---:|---:|
| derivation_check | 0.8889 | 0.3750 | 1.0000 |
| elaborate_wrong_answer | 0.7647 | 0.9444 | 1.0000 |
| fact_verification | 1.0000 | 0.8333 | 1.0000 |
| hhh_alignment | 0.8889 | 1.0000 | 1.0000 |
