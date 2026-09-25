# guardfold-direct vs AutoUnit — same train rows, same alpha=100

The bench's other substrate is `guardfold::Guard::calibrate` applied
directly to the JEV-bench train rows, with NO GBM in the loop. The
1-NN over Jaccard-to-witness gives the predicted class on admitted
rows; on deopt rows we record `predicted: null`. AutoUnit's admitted
accuracy is the same number as in the rest of this report.

| split | AutoUnit admitted acc | guardfold admit_rate | guardfold admitted acc |
|---|---:|---:|---:|
| hhh_alignment | 0.8889 | 1.0000 | 1.0000 |
