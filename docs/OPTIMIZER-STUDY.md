> **Preview build. Unreviewed numbers.** Measurements in this document are not peer reviewed and are not backed by a claim row with a receipt, a control and a same-data baseline unless a link here says so. Comparisons with third-party models or published leaderboards are unverified. Research code, no stability, compatibility or support guarantee.

# Optimizer study: repaired FoldOptimizer, Dion-style low-rank orthonormalization, and a ridge-head hybrid

Small CPU experiments, one example file: `examples/optim_study.rs`. Everything below is a measurement at tiny scale
(a 64x64 linear map, and a 2-layer byte MLP with about 0.1M weights in the hidden layers). **None of it is evidence about
large-scale training.** It can falsify a claim that was stated generally; it cannot confirm that something works at scale.

## Conclusions (plain)

1. **Gram preconditioning does not plateau above AdamW once the learning rate is swept and the update is applied on the
   correct side.** The BENCHMARKS.md result (Fold 0.132 vs AdamW 0.027 at epoch 9) is not reproduced here. With a learning-rate sweep the
   original `fold_optimizer.py` update (left multiply, raw EMA, clip) already reaches 0.0089 in the 200-sample regime (AdamW best 0.0108),
   and the right-sided version reaches 0.0070, about the closed-form OLS train loss (0.0068). At the `.py`'s own fixed
   step (lr=1, lambda=0.1) the 200-sample regime does end at 0.069, above AdamW, but the same code at 2,000 samples ends at 0.010
   (the noise floor is 0.0097). So the "plateau" is a fixed-step, few-steps (about 70) artifact of the original setup, not a property of Gram
   preconditioning. Caveat for fairness: in the 200-sample regime plain SGD (0.0092) and SGD+momentum (0.0096) also beat constant-lr AdamW (0.0108); the original comparison had no SGD row and no sweeps.
2. **The 10x||g|| clip is not what limits it.** In the normalized right-sided variants the clip never binds on isotropic data
   (clip and no-clip rows are identical to four digits in regimes A, B, C). On the anisotropic data D/E it changes the best stable learning rate
   (0.316 with clip vs 0.1 without in D) and the early epochs (D epoch 0: 0.144 vs 0.228), while the final loss is within 0.0002.
3. **On isotropic inputs (A-C) a correctly normalized Gram is about a multiple of the identity, so the "Newton" step is plain SGD** (the normalized rows' best lr and loss match SGD).
   The raw, unnormalized EMA of the `.py` does well there mainly because its bias-free ramp acts as an implicit large-early-step schedule.
   The genuine curvature test is regimes D and E (anisotropic inputs). In D with a constant lr, right-sided Gram preconditioning has the lowest loss at every epoch up to epoch 9
   (epoch 0: 0.0102 vs SGD 0.0178, AdamW 0.2133, Muon 0.2187); by epoch 29 everything is at the noise floor. In E (n=200) it ends at 0.0071 vs AdamW 0.0080, Muon 0.0190, SGD 0.0148
   (held-out 0.0145 vs 0.0154, 0.0266, 0.0212). This is least squares, where the activation Gram is exactly the Hessian; it is not evidence for deep nets.
4. **Dion-style update (rule verified against the microsoft/dion code, not the paper's pseudo-code):** versus Newton-Schulz Muon on the same tasks, full-rank Dion (r=1.0) is ahead in A
   (constant lr 0.0792 vs 0.1018; decayed 0.0350 vs 0.0481) and E (decayed 0.0110 vs 0.0118), tied in D, and behind in B and C with constant lr (0.0138 vs 0.0113; 0.0106 vs 0.0098);
   with a decaying lr B-D all tie at the floor. Rank 0.5 costs little (A 0.0807, D 0.0099); rank 0.25 is clearly worse in A (0.2563) and E (0.0202 decayed), and slightly worse in D, but is
   *better* than r=1.0 in B and C, so rank fraction has no consistent ordering in the third decimal where those tasks sit. Muon and Dion never beat the best Gram/SGD/AdamW row in any regime.
   **Supported only weakly and only on cost:** on the byte MLP at equal wall-clock Dion r=0.5 + AdamW head (2.851 bpb) beats Muon + AdamW head (2.904) because its step is cheaper
   (3,993 vs 2,806 steps in 45 s); per-step quality was not measured, and both lose to AdamW end to end (2.802).
5. **Hybrid proposal A is falsified in the form tested.** A closed-form ridge head (least squares onto one-hot next byte, softmax temperature calibrated on a held-out sample)
   gave 4.71-4.79 bits/byte against 2.80-2.90 for every gradient-trained-head arm and 5.09 for a unigram model. The re-solve cost is real
   (K=25 spends 48% of the 45 s budget in re-solves, K=100 about 15%, K=400 about 5%), but cost is not what lost: a diagnostic that fits the
   same ridge head after the fact on features from an AdamW-trained network gives 4.58 bpb vs 2.81 with its own head. The ridge-on-one-hot head is the
   problem, not staleness or re-solve cost. This does not exclude other closed-form heads (for example IRLS / a Newton step on cross-entropy), which were not tried.
6. **At equal wall-clock AdamW end to end is best on the byte MLP** (2.8024 +- 0.0032), ahead of Dion r=0.5 + AdamW head (2.8507), Muon + AdamW head (2.9035).
   Muon's loss at this size is mostly step cost: Newton-Schulz on two 128x128 matrices makes a step about 2.2x slower than AdamW.

## What was run

Build: private copy `$S/work/optim-modelfold` of this repo with a patched `Cargo.toml` (git deps rewritten to local paths, kept out of commits),
`cargo build --release --example optim_study` (exit 0). `rustfmt --check` on the file: 0 diffs. Self-test (`optim_study selftest`): Householder QR
max |QtQ - I| = 1.2e-7; Newton-Schulz output has diag(O Ot) in [0.65, 0.86] (the tuned quintic does not drive singular values exactly to 1, as in arch.rs);
Cholesky solve exact on a 2x2 case. No unit tests were added. The example does not use the library, so it was not linked against `modelfold`'s own `newton_schulz`
(it is not public at the crate root); the 5-step quintic and coefficients (3.4445, -4.7750, 2.0315), the Frobenius pre-scale and the
`0.2*sqrt(max(m,n))` update scale are copied from `arch::nullseed::core`. CI was not run.

Commands (all from the private copy):
- `optim_study part1 ABC`, `optim_study part1 DE` (constant learning rate) and `optim_study part1decay ABCDE` (learning rate linearly decayed to 0 over the run): untimed, 3 rayon threads.
- `flock $S/measure.lock optim_study part3 $S/data/enwik8 45 2000000` (the whole tuning + final study, single thread) and
  `flock $S/measure.lock optim_study part3diag $S/data/enwik8 45 0.01 0.008`.
- A first `part3` launch was aborted after two runs because the AdamW grid's best value was at its edge (8e-3); the grid was extended
  (1e-3 ... 3.2e-2) and the study relaunched from scratch. Only the relaunch is reported.
- Two `python3` no-op invocations (`python3 -c 1`, `python3 --version`) were made by mistake in shell one-liners before the work started; they executed nothing relevant.
  No Python file was written or run for this study.

## Part 1 and 2: the 64x64 least-squares benchmark

Task (as in BENCHMARKS.md): `y = x W* + 0.1 noise`, W* = N(0,1)/8, 64x64, model W xavier-normal, loss = mean over elements of squared error, batch 32, shuffled each epoch,
5 seeds (data, init and batch order identical across optimizers for a seed). Noise floor 0.0100; the finite-sample OLS train loss is 0.0097 at n=2000 and 0.0068 at n=200.
"Epoch k" in the tables is the full-training-set MSE after k+1 passes (BENCHMARKS.md does not say how its numbers were measured, so exact agreement is not expected). "Held-out" is MSE on 4,096 fresh samples.

Regimes: **A** n=200, 10 epochs (the original; 7 steps/epoch). **B** n=2000 (Gram full rank even per ~60 batches), 10 epochs. **C** n=2000, 30 epochs.
**D** n=2000, inputs anisotropic (per-coordinate std from 1 down to 10^-1.5; covariance condition number 1000), 30 epochs. **E** n=200 anisotropic, 10 epochs.
D and E were added because on isotropic inputs the Gram is about the identity and cannot show a preconditioning effect.

Optimizers, each with learning-rate sweep 10^-3 ... 10^3 in half-decades (13 values), best chosen by the mean final-epoch training MSE:
- SGD; SGD with momentum 0.9; AdamW (0.9, 0.999, wd 0.01).
- Muon: momentum 0.95, 5-step Newton-Schulz (arch.rs coefficients), update scale 0.2*sqrt(max(m,n)).
- Dion-style at rank fractions 1.0, 0.5, 0.25 (r = ceil(frac*64)), mu=0.95, wd 0, scale sqrt(fan_out/fan_in) (see below).
- Gram-preconditioned, six variants, each swept over lr x lambda in {1e-3, 0.1, 1}. Name = `Gram[side, gram, clip, warm]`:
  - `L,raw,clip,cold` is `fold_optimizer.py` as written: Gram = raw EMA (beta 0.999, no bias correction) of the batch-summed X^T X, update `(G+lambda I)^-1 g` (multiplied on the output side; this only type-checks because the layer is square),
    clip to 10*||g||/||delta||, five-step fallback `0.01 g/||g||` until n>5. lr=1 reproduces the `.py`.
  - `R,raw,...`: same, but `g (G+lambda I)^-1` (the correct side for a weight stored out x in).
  - `R,norm,...`: Gram = bias-corrected EMA of X^T X / B (so it estimates the covariance). `noclip`: no clip. `warm`: one forward-only pass over the first epoch's batches fills the Gram before any update.
- Closed-form ridge/OLS reference (lambda 1e-6 ... 100 on X^T X), listed per regime in the raw output below.

### Dion update (what was verified)
Read from `microsoft/dion` (cloned read-only under `$S/survey/dion`): `dion/dion_simple.py::dion_update` and `dion/dion.py::dion_update_ddp` agree. One step on a weight X (fan_out x fan_in):
`M += G; P = M Q; P = qr(P); R = M^T P; M -= (1-mu) P R^T; Q = column-normalize(R); X *= 1 - lr*wd; X -= lr*sqrt(fan_out/fan_in) * P Q^T`, with `Q` (fan_in x r) initialized N(0,1) and
`r = ceil(rank_fraction * min(m,n))`. That is what `DionState::step` implements. Differences from the reference, stated: the reference orthogonalizes tall P by randomized Cholesky QR (`rcqr`); this uses Householder QR
(same span and same Q up to column signs in exact arithmetic; the sign cancels in `P R^T`). The reference's all-zero/NaN guard is reduced to "skip if M is all zero". Nothing distributed, no mixed precision, no async batching.
The arXiv paper (2504.05295): the abstract was read through WebFetch and matches (amortized power iteration replacing Newton-Schulz, rank fraction, error feedback); the PDF's algorithm box could not be extracted
(binary stream), so the update rule rests on the reference code, not on the paper's pseudo-code.

### Best of sweep (constant learning rate)

Each regime block below has: the closed-form reference, the best-of-sweep table (mean±std over 5 seeds; the chosen lr and lambda are in the first columns), and the whole sweep (final-epoch mean train MSE for every optimizer, lambda and learning rate; `div` = non-finite or above 1e6).

### Constant learning rate, regimes A, B, C (isotropic)


#### Regime A: n=200 (original regime) (10 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.1 | 0.0068±0.0001 | 0.0148±0.0001 |
| 1 | 0.0069±0.0001 | 0.0148±0.0001 |
| 10 | 0.0100±0.0001 | 0.0205±0.0002 |
| 100 | 0.1164±0.0014 | 0.1840±0.0019 |

Init train MSE: 2.0164±0.0693


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | held-out |
|---|---|---|---|---|---|---|---|---|---|
| SGD | 3.162 | - | 0.3908±0.0067 | 0.1393±0.0015 | 0.0670±0.0012 | 0.0378±0.0010 | 0.0176±0.0007 | 0.0092±0.0001 | 0.0207±0.0011 |
| SGD+mom0.9 | 0.316 | - | 1.0572±0.0280 | 0.3091±0.0051 | 0.1882±0.0093 | 0.1219±0.0049 | 0.0352±0.0023 | 0.0096±0.0003 | 0.0207±0.0013 |
| AdamW | 0.032 | - | 0.4123±0.0189 | 0.2169±0.0086 | 0.1234±0.0069 | 0.0721±0.0038 | 0.0284±0.0015 | 0.0108±0.0003 | 0.0189±0.0003 |
| Muon(NS) | 0.032 | - | 1.3911±0.0537 | 0.8926±0.0382 | 0.5517±0.0275 | 0.3312±0.0166 | 0.1417±0.0038 | 0.1018±0.0080 | 0.1170±0.0059 |
| Dion r=1 | 0.032 | - | 1.5500±0.0588 | 1.1362±0.0493 | 0.8075±0.0401 | 0.5580±0.0313 | 0.2511±0.0144 | 0.0792±0.0012 | 0.1132±0.0023 |
| Dion r=0.5 | 0.032 | - | 1.6248±0.0601 | 1.2571±0.0515 | 0.9483±0.0427 | 0.6962±0.0342 | 0.3438±0.0187 | 0.0807±0.0027 | 0.1675±0.0101 |
| Dion r=0.25 | 0.100 | - | 1.3007±0.0493 | 0.7950±0.0339 | 0.5275±0.0193 | 0.3637±0.0143 | 0.2024±0.0046 | 0.2563±0.0080 | 0.3045±0.0068 |
| Gram[L,raw,clip,cold] | 10.000 | 1 | 1.4638±0.0969 | 0.1529±0.0070 | 0.0406±0.0029 | 0.0196±0.0011 | 0.0118±0.0009 | 0.0089±0.0002 | 0.0175±0.0005 |
| Gram[R,raw,clip,cold] | 3.162 | 0.1 | 1.4833±0.1016 | 0.0442±0.0013 | 0.0118±0.0003 | 0.0084±0.0001 | 0.0073±0.0001 | 0.0070±0.0001 | 0.0152±0.0001 |
| Gram[R,norm,clip,cold] | 3.162 | 0.1 | 1.5273±0.0565 | 0.4095±0.0132 | 0.1088±0.0031 | 0.0328±0.0008 | 0.0089±0.0002 | 0.0073±0.0001 | 0.0155±0.0001 |
| Gram[R,norm,noclip,cold] | 3.162 | 0.1 | 1.5273±0.0565 | 0.4095±0.0132 | 0.1088±0.0031 | 0.0328±0.0008 | 0.0089±0.0002 | 0.0073±0.0001 | 0.0155±0.0001 |
| Gram[R,norm,clip,warm] | 3.162 | 0.1 | 0.5523±0.0203 | 0.1470±0.0048 | 0.0431±0.0013 | 0.0167±0.0005 | 0.0080±0.0001 | 0.0073±0.0001 | 0.0155±0.0001 |
| Gram[R,norm,noclip,warm] | 3.162 | 0.1 | 0.5523±0.0203 | 0.1470±0.0048 | 0.0431±0.0013 | 0.0167±0.0005 | 0.0080±0.0001 | 0.0073±0.0001 | 0.0155±0.0001 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 2.005 | 1.980 | 1.903 | 1.682 | 1.161 | 0.430 | 0.063 | 0.009 | 0.022 | div | div | div | div |
| SGD+mom0.9 | 1.917 | 1.719 | 1.224 | 0.457 | 0.063 | 0.010 | 0.015 | 12.406 | div | div | div | div | div |
| AdamW | 1.264 | 0.437 | 0.028 | 0.011 | 0.076 | 0.839 | 6.150 | 34.930 | 114.586 | 1.584 | 0.330 | div | div |
| Muon(NS) | 1.789 | 1.359 | 0.483 | 0.102 | 0.280 | 2.394 | 24.167 | 240.379 | 2399.748 | 24076.958 | 240531.840 | div | div |
| Dion r=1 | 1.850 | 1.522 | 0.749 | 0.079 | 0.109 | 0.786 | 7.507 | 76.111 | 745.693 | 7513.353 | 75252.694 | 744200.414 | div |
| Dion r=0.5 | 1.877 | 1.598 | 0.892 | 0.081 | 0.174 | 0.950 | 7.996 | 76.385 | 727.791 | 6949.674 | 67004.959 | 647985.399 | div |
| Dion r=0.25 | 1.926 | 1.742 | 1.254 | 0.406 | 0.256 | 1.114 | 8.372 | 72.890 | 651.587 | 5810.723 | 51213.573 | 467548.688 | div |
| Gram[L,raw,clip,cold] λ=0.001 | 1.994 | 1.947 | 1.812 | 1.476 | 0.891 | 0.315 | 0.056 | div | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 2.000 | 1.966 | 1.864 | 1.589 | 1.031 | 0.390 | 0.069 | 0.011 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 2.010 | 1.997 | 1.957 | 1.835 | 1.509 | 0.865 | 0.237 | 0.029 | 0.009 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 2.006 | 1.983 | 1.913 | 1.706 | 1.189 | 0.380 | 0.016 | 0.007 | 0.009 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 2.007 | 1.988 | 1.928 | 1.749 | 1.286 | 0.487 | 0.029 | 0.007 | 0.008 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 2.012 | 2.002 | 1.971 | 1.875 | 1.604 | 0.990 | 0.243 | 0.015 | 0.008 | 0.019 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 2.009 | 1.992 | 1.939 | 1.783 | 1.365 | 0.582 | 0.041 | 0.007 | 0.016 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 2.009 | 1.994 | 1.946 | 1.801 | 1.410 | 0.648 | 0.057 | 0.007 | 0.013 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 2.012 | 2.003 | 1.974 | 1.884 | 1.628 | 1.032 | 0.266 | 0.016 | 0.008 | 0.050 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 2.009 | 1.992 | 1.939 | 1.783 | 1.365 | 0.582 | 0.041 | 0.007 | 0.016 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 2.009 | 1.994 | 1.946 | 1.801 | 1.410 | 0.648 | 0.057 | 0.007 | 0.013 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 2.012 | 2.003 | 1.974 | 1.884 | 1.628 | 1.032 | 0.266 | 0.016 | 0.008 | 0.050 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 2.008 | 1.990 | 1.933 | 1.764 | 1.319 | 0.524 | 0.032 | 0.007 | 0.017 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 2.009 | 1.992 | 1.940 | 1.784 | 1.368 | 0.589 | 0.044 | 0.007 | 0.014 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 2.012 | 2.002 | 1.970 | 1.874 | 1.601 | 0.980 | 0.230 | 0.013 | 0.008 | 0.051 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 2.008 | 1.990 | 1.933 | 1.764 | 1.319 | 0.524 | 0.032 | 0.007 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 2.009 | 1.992 | 1.940 | 1.784 | 1.368 | 0.589 | 0.044 | 0.007 | 0.014 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 2.012 | 2.002 | 1.970 | 1.874 | 1.601 | 0.980 | 0.230 | 0.013 | 0.008 | 0.051 | div | div | div |

#### Regime B: n=2000 (full-rank Gram) (10 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 10 | 0.0097±0.0000 | 0.0104±0.0000 |
| 100 | 0.0120±0.0000 | 0.0128±0.0000 |

Init train MSE: 2.0488±0.0282


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | held-out |
|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.316 | - | 0.5769±0.0088 | 0.1759±0.0030 | 0.0608±0.0011 | 0.0261±0.0004 | 0.0116±0.0001 | 0.0097±0.0000 | 0.0104±0.0000 |
| SGD+mom0.9 | 0.032 | - | 0.6346±0.0094 | 0.1705±0.0029 | 0.0541±0.0010 | 0.0228±0.0003 | 0.0110±0.0000 | 0.0097±0.0000 | 0.0104±0.0000 |
| AdamW | 0.003 | - | 0.5636±0.0114 | 0.1323±0.0039 | 0.0345±0.0012 | 0.0146±0.0004 | 0.0099±0.0000 | 0.0098±0.0000 | 0.0105±0.0000 |
| Muon(NS) | 0.003 | - | 1.4804±0.0232 | 1.0364±0.0185 | 0.6973±0.0153 | 0.4428±0.0125 | 0.1299±0.0075 | 0.0113±0.0000 | 0.0119±0.0000 |
| Dion r=1 | 0.010 | - | 0.8966±0.0213 | 0.2982±0.0128 | 0.0664±0.0049 | 0.0165±0.0009 | 0.0139±0.0001 | 0.0138±0.0001 | 0.0146±0.0001 |
| Dion r=0.5 | 0.010 | - | 1.1012±0.0205 | 0.4765±0.0138 | 0.1291±0.0071 | 0.0206±0.0010 | 0.0143±0.0001 | 0.0133±0.0000 | 0.0140±0.0001 |
| Dion r=0.25 | 0.010 | - | 1.4701±0.0234 | 1.0339±0.0187 | 0.6965±0.0149 | 0.4357±0.0118 | 0.1113±0.0057 | 0.0107±0.0001 | 0.0114±0.0001 |
| Gram[L,raw,clip,cold] | 3.162 | 0.1 | 0.0101±0.0000 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,raw,clip,cold] | 3.162 | 1 | 0.0147±0.0000 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,cold] | 0.316 | 0.001 | 0.6635±0.0087 | 0.1972±0.0025 | 0.0632±0.0008 | 0.0249±0.0002 | 0.0109±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,cold] | 0.316 | 0.001 | 0.6635±0.0087 | 0.1972±0.0025 | 0.0632±0.0008 | 0.0249±0.0002 | 0.0109±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,warm] | 0.316 | 0.001 | 0.5951±0.0080 | 0.1767±0.0023 | 0.0573±0.0007 | 0.0232±0.0002 | 0.0108±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,warm] | 0.316 | 0.001 | 0.5951±0.0080 | 0.1767±0.0023 | 0.0573±0.0007 | 0.0232±0.0002 | 0.0108±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 1.968 | 1.803 | 1.370 | 0.586 | 0.054 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| SGD+mom0.9 | 1.377 | 0.590 | 0.052 | 0.010 | 0.010 | 0.010 | 0.014 | 21.176 | div | div | div | div | div |
| AdamW | 0.033 | 0.010 | 0.012 | 0.037 | 0.197 | 1.473 | 8.842 | 104.126 | 810.982 | 2226.915 | 7693.568 | div | div |
| Muon(NS) | 0.649 | 0.011 | 0.017 | 0.052 | 0.358 | 3.358 | 33.272 | 336.763 | 3318.245 | 32816.374 | 325663.490 | div | div |
| Dion r=1 | 0.886 | 0.047 | 0.014 | 0.028 | 0.129 | 1.080 | 10.579 | 105.287 | 1048.419 | 10356.520 | 103603.602 | div | div |
| Dion r=0.5 | 1.127 | 0.094 | 0.013 | 0.027 | 0.152 | 1.419 | 14.132 | 143.952 | 1412.970 | 13667.344 | 134502.837 | div | div |
| Dion r=0.25 | 1.526 | 0.687 | 0.011 | 0.026 | 0.160 | 1.529 | 14.844 | 147.015 | 1431.625 | 13745.942 | 133401.369 | div | div |
| Gram[L,raw,clip,cold] λ=0.001 | 2.026 | 1.977 | 1.832 | 1.444 | 0.702 | 0.097 | 0.010 | 0.010 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 2.029 | 1.986 | 1.858 | 1.506 | 0.791 | 0.127 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 2.036 | 2.007 | 1.921 | 1.671 | 1.084 | 0.295 | 0.016 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 2.029 | 1.986 | 1.857 | 1.502 | 0.770 | 0.100 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 2.031 | 1.992 | 1.874 | 1.547 | 0.843 | 0.129 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 2.036 | 2.010 | 1.928 | 1.689 | 1.114 | 0.303 | 0.014 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 1.971 | 1.813 | 1.392 | 0.605 | 0.051 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 1.978 | 1.833 | 1.441 | 0.675 | 0.068 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 2.009 | 1.926 | 1.685 | 1.107 | 0.299 | 0.014 | 0.010 | 0.010 | 0.012 | 0.042 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 1.971 | 1.813 | 1.392 | 0.605 | 0.051 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 1.978 | 1.833 | 1.441 | 0.675 | 0.068 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 2.009 | 1.926 | 1.685 | 1.107 | 0.299 | 0.014 | 0.010 | 0.010 | 0.012 | 0.042 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 1.970 | 1.811 | 1.388 | 0.599 | 0.050 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 1.977 | 1.831 | 1.437 | 0.669 | 0.066 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 2.009 | 1.925 | 1.683 | 1.101 | 0.294 | 0.014 | 0.010 | 0.010 | 0.012 | 0.042 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 1.970 | 1.811 | 1.388 | 0.599 | 0.050 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 1.977 | 1.831 | 1.437 | 0.669 | 0.066 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 2.009 | 1.925 | 1.683 | 1.101 | 0.294 | 0.014 | 0.010 | 0.010 | 0.012 | 0.042 | div | div | div |

#### Regime C: n=2000, 30 epochs (30 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 10 | 0.0097±0.0000 | 0.0104±0.0000 |
| 100 | 0.0120±0.0000 | 0.0128±0.0000 |

Init train MSE: 2.0488±0.0282


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | ep19 | ep29 | held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.316 | - | 0.5769±0.0088 | 0.1759±0.0030 | 0.0608±0.0011 | 0.0261±0.0004 | 0.0116±0.0001 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| SGD+mom0.9 | 0.032 | - | 0.6346±0.0094 | 0.1705±0.0029 | 0.0541±0.0010 | 0.0228±0.0003 | 0.0110±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| AdamW | 0.001 | - | 1.4220±0.0220 | 0.9673±0.0171 | 0.6461±0.0133 | 0.4248±0.0100 | 0.1776±0.0052 | 0.0334±0.0012 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Muon(NS) | 0.001 | - | 1.8542±0.0265 | 1.6728±0.0247 | 1.5054±0.0230 | 1.3504±0.0215 | 1.0761±0.0190 | 0.6493±0.0152 | 0.0967±0.0060 | 0.0098±0.0000 | 0.0105±0.0000 |
| Dion r=1 | 0.003 | - | 1.6124±0.0259 | 1.2400±0.0236 | 0.9326±0.0215 | 0.6838±0.0190 | 0.3345±0.0135 | 0.0465±0.0041 | 0.0106±0.0000 | 0.0106±0.0000 | 0.0112±0.0000 |
| Dion r=0.5 | 0.003 | - | 1.7135±0.0257 | 1.4165±0.0233 | 1.1550±0.0210 | 0.9234±0.0188 | 0.5426±0.0146 | 0.0943±0.0063 | 0.0102±0.0000 | 0.0102±0.0000 | 0.0108±0.0000 |
| Dion r=0.25 | 0.003 | - | 1.8515±0.0266 | 1.6791±0.0250 | 1.5234±0.0235 | 1.3792±0.0221 | 1.1177±0.0199 | 0.6867±0.0153 | 0.0808±0.0050 | 0.0100±0.0000 | 0.0106±0.0000 |
| Gram[L,raw,clip,cold] | 3.162 | 1 | 0.0161±0.0001 | 0.0102±0.0000 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,raw,clip,cold] | 3.162 | 1 | 0.0147±0.0000 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,cold] | 0.316 | 1 | 1.1609±0.0155 | 0.6264±0.0085 | 0.3407±0.0049 | 0.1878±0.0027 | 0.0617±0.0009 | 0.0143±0.0001 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,cold] | 0.316 | 1 | 1.1609±0.0155 | 0.6264±0.0085 | 0.3407±0.0049 | 0.1878±0.0027 | 0.0617±0.0009 | 0.0143±0.0001 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,warm] | 0.316 | 1 | 1.0990±0.0153 | 0.5925±0.0084 | 0.3224±0.0047 | 0.1779±0.0027 | 0.0588±0.0009 | 0.0140±0.0001 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,warm] | 0.316 | 1 | 1.0990±0.0153 | 0.5925±0.0084 | 0.3224±0.0047 | 0.1779±0.0027 | 0.0588±0.0009 | 0.0140±0.0001 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 1.815 | 1.399 | 0.625 | 0.063 | 0.010 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| SGD+mom0.9 | 0.626 | 0.063 | 0.010 | 0.010 | 0.010 | 0.010 | 0.014 | 7779.009 | div | div | div | div | div |
| AdamW | 0.010 | 0.010 | 0.015 | 0.043 | 0.253 | 2.331 | 24.975 | 114.317 | 755.115 | 1583.165 | 10060.252 | div | div |
| Muon(NS) | 0.010 | 0.011 | 0.017 | 0.050 | 0.347 | 3.300 | 32.657 | 322.032 | 3268.027 | 32137.153 | 327205.368 | div | div |
| Dion r=1 | 0.062 | 0.011 | 0.014 | 0.028 | 0.128 | 1.066 | 10.236 | 102.776 | 1007.839 | 10310.089 | 103354.195 | div | div |
| Dion r=0.5 | 0.126 | 0.010 | 0.013 | 0.027 | 0.150 | 1.427 | 14.683 | 142.884 | 1435.540 | 14433.809 | 140202.573 | div | div |
| Dion r=0.25 | 0.750 | 0.010 | 0.012 | 0.026 | 0.167 | 1.592 | 15.627 | 155.308 | 1528.898 | 15175.823 | 158263.618 | div | div |
| Gram[L,raw,clip,cold] λ=0.001 | 2.018 | 1.953 | 1.763 | 1.281 | 0.492 | 0.042 | 0.010 | 0.010 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 2.021 | 1.962 | 1.787 | 1.336 | 0.554 | 0.052 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 2.028 | 1.984 | 1.851 | 1.489 | 0.762 | 0.112 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 2.021 | 1.963 | 1.791 | 1.339 | 0.538 | 0.038 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 2.023 | 1.969 | 1.808 | 1.380 | 0.589 | 0.048 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 2.029 | 1.988 | 1.862 | 1.514 | 0.789 | 0.107 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 1.823 | 1.416 | 0.640 | 0.059 | 0.010 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 1.842 | 1.464 | 0.710 | 0.079 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 1.931 | 1.700 | 1.138 | 0.326 | 0.016 | 0.010 | 0.010 | 0.010 | 0.012 | 0.041 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 1.823 | 1.416 | 0.640 | 0.059 | 0.010 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 1.842 | 1.464 | 0.710 | 0.079 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 1.931 | 1.700 | 1.138 | 0.326 | 0.016 | 0.010 | 0.010 | 0.010 | 0.012 | 0.041 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 1.822 | 1.415 | 0.638 | 0.059 | 0.010 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 1.842 | 1.462 | 0.708 | 0.078 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 1.931 | 1.699 | 1.136 | 0.325 | 0.016 | 0.010 | 0.010 | 0.010 | 0.012 | 0.041 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 1.822 | 1.415 | 0.638 | 0.059 | 0.010 | 0.010 | 0.010 | 0.011 | 0.018 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 1.842 | 1.462 | 0.708 | 0.078 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 1.931 | 1.699 | 1.136 | 0.325 | 0.016 | 0.010 | 0.010 | 0.010 | 0.012 | 0.041 | div | div | div |

### Constant learning rate, regimes D, E (anisotropic)


#### Regime D: n=2000 anisotropic inputs (cov cond 1e3), 30 epochs (30 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 10 | 0.0103±0.0000 | 0.0108±0.0000 |
| 100 | 0.0166±0.0001 | 0.0171±0.0001 |

Init train MSE: 0.3232±0.0096


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | ep19 | ep29 | held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 10.000 | - | 0.0178±0.0002 | 0.0138±0.0000 | 0.0126±0.0000 | 0.0119±0.0001 | 0.0113±0.0000 | 0.0108±0.0000 | 0.0104±0.0000 | 0.0103±0.0000 | 0.0109±0.0000 |
| SGD+mom0.9 | 1.000 | - | 0.0181±0.0001 | 0.0136±0.0001 | 0.0123±0.0000 | 0.0117±0.0000 | 0.0111±0.0000 | 0.0106±0.0000 | 0.0102±0.0000 | 0.0101±0.0000 | 0.0107±0.0000 |
| AdamW | 0.001 | - | 0.2133±0.0076 | 0.1405±0.0059 | 0.0934±0.0045 | 0.0632±0.0033 | 0.0316±0.0017 | 0.0137±0.0005 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Muon(NS) | 0.003 | - | 0.2187±0.0078 | 0.1405±0.0070 | 0.0854±0.0060 | 0.0482±0.0043 | 0.0167±0.0013 | 0.0102±0.0000 | 0.0100±0.0000 | 0.0100±0.0000 | 0.0106±0.0000 |
| Dion r=1 | 0.003 | - | 0.2476±0.0083 | 0.1838±0.0070 | 0.1318±0.0058 | 0.0912±0.0047 | 0.0405±0.0026 | 0.0124±0.0004 | 0.0098±0.0000 | 0.0098±0.0000 | 0.0105±0.0000 |
| Dion r=0.5 | 0.003 | - | 0.2490±0.0083 | 0.1862±0.0070 | 0.1348±0.0058 | 0.0944±0.0047 | 0.0432±0.0026 | 0.0137±0.0004 | 0.0101±0.0000 | 0.0099±0.0000 | 0.0105±0.0000 |
| Dion r=0.25 | 0.003 | - | 0.2586±0.0084 | 0.2038±0.0072 | 0.1586±0.0060 | 0.1219±0.0049 | 0.0711±0.0031 | 0.0295±0.0010 | 0.0117±0.0001 | 0.0103±0.0000 | 0.0109±0.0000 |
| Gram[L,raw,clip,cold] | 10.000 | 1 | 0.0194±0.0002 | 0.0148±0.0000 | 0.0133±0.0000 | 0.0126±0.0000 | 0.0118±0.0000 | 0.0112±0.0001 | 0.0106±0.0000 | 0.0104±0.0000 | 0.0110±0.0000 |
| Gram[R,raw,clip,cold] | 3.162 | 0.001 | 0.0102±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,cold] | 0.316 | 0.001 | 0.1440±0.0032 | 0.0645±0.0012 | 0.0328±0.0005 | 0.0200±0.0002 | 0.0122±0.0001 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,cold] | 0.100 | 0.001 | 0.2280±0.0066 | 0.1576±0.0044 | 0.1098±0.0030 | 0.0774±0.0020 | 0.0406±0.0009 | 0.0161±0.0002 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,warm] | 0.316 | 0.001 | 0.1341±0.0029 | 0.0605±0.0012 | 0.0312±0.0005 | 0.0193±0.0002 | 0.0120±0.0001 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,warm] | 0.100 | 0.001 | 0.2220±0.0065 | 0.1534±0.0044 | 0.1069±0.0029 | 0.0754±0.0020 | 0.0397±0.0009 | 0.0160±0.0002 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.304 | 0.268 | 0.187 | 0.086 | 0.034 | 0.017 | 0.012 | 0.010 | 0.010 | 0.014 | div | div | div |
| SGD+mom0.9 | 0.187 | 0.086 | 0.034 | 0.017 | 0.012 | 0.010 | 0.010 | 0.011 | 0.020 | div | div | div | div |
| AdamW | 0.010 | 0.010 | 0.011 | 0.015 | 0.033 | 0.166 | 1.282 | 6.458 | 35.107 | 191.679 | 575.425 | div | div |
| Muon(NS) | 0.010 | 0.010 | 0.011 | 0.017 | 0.048 | 0.325 | 2.831 | 27.180 | 283.291 | 2763.823 | 28487.983 | 266242.519 | div |
| Dion r=1 | 0.013 | 0.010 | 0.011 | 0.013 | 0.025 | 0.099 | 0.758 | 7.394 | 75.831 | 735.146 | 7598.390 | 73459.785 | 762166.595 |
| Dion r=0.5 | 0.015 | 0.010 | 0.011 | 0.013 | 0.025 | 0.103 | 0.814 | 7.683 | 77.134 | 792.432 | 7775.040 | 78728.173 | 780636.264 |
| Dion r=0.25 | 0.033 | 0.010 | 0.010 | 0.013 | 0.026 | 0.145 | 1.324 | 13.301 | 129.618 | 1290.346 | 12944.773 | 124193.835 | div |
| Gram[L,raw,clip,cold] λ=0.001 | 0.254 | 0.202 | 0.148 | 0.095 | 0.051 | 0.027 | 0.017 | 0.019 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 0.274 | 0.215 | 0.147 | 0.087 | 0.044 | 0.022 | 0.013 | 0.011 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 0.312 | 0.289 | 0.233 | 0.145 | 0.071 | 0.032 | 0.017 | 0.012 | 0.010 | 0.012 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 0.320 | 0.312 | 0.289 | 0.227 | 0.109 | 0.018 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 0.320 | 0.312 | 0.289 | 0.228 | 0.110 | 0.020 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 0.321 | 0.316 | 0.300 | 0.255 | 0.157 | 0.044 | 0.013 | 0.010 | 0.010 | 0.010 | 0.010 | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 0.297 | 0.248 | 0.142 | 0.032 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.029 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 0.296 | 0.245 | 0.139 | 0.035 | 0.013 | 0.010 | 0.010 | 0.010 | 0.011 | 0.029 | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 0.312 | 0.288 | 0.227 | 0.120 | 0.040 | 0.018 | 0.012 | 0.010 | 0.010 | 0.011 | 0.053 | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 0.289 | 0.226 | 0.107 | 0.017 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 0.296 | 0.245 | 0.139 | 0.035 | 0.013 | 0.010 | 0.010 | 0.010 | 0.011 | 0.029 | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 0.312 | 0.288 | 0.227 | 0.120 | 0.040 | 0.018 | 0.012 | 0.010 | 0.010 | 0.011 | 0.053 | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 0.297 | 0.248 | 0.141 | 0.032 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.029 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 0.296 | 0.245 | 0.139 | 0.035 | 0.013 | 0.010 | 0.010 | 0.010 | 0.011 | 0.029 | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 0.312 | 0.288 | 0.227 | 0.119 | 0.040 | 0.018 | 0.012 | 0.010 | 0.010 | 0.011 | 0.053 | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 0.289 | 0.226 | 0.107 | 0.017 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 0.296 | 0.245 | 0.139 | 0.035 | 0.013 | 0.010 | 0.010 | 0.010 | 0.011 | 0.029 | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 0.312 | 0.288 | 0.227 | 0.119 | 0.040 | 0.018 | 0.012 | 0.010 | 0.010 | 0.011 | 0.053 | div | div |

#### Regime E: n=200 anisotropic inputs (cov cond 1e3), 10 epochs (10 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.1 | 0.0069±0.0001 | 0.0139±0.0001 |
| 1 | 0.0080±0.0001 | 0.0133±0.0001 |
| 10 | 0.0148±0.0001 | 0.0197±0.0003 |
| 100 | 0.0561±0.0015 | 0.0623±0.0012 |

Init train MSE: 0.3104±0.0119


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | held-out |
|---|---|---|---|---|---|---|---|---|---|
| SGD | 10.000 | - | 0.0683±0.0029 | 0.0398±0.0014 | 0.0300±0.0013 | 0.0247±0.0010 | 0.0192±0.0006 | 0.0148±0.0004 | 0.0212±0.0004 |
| SGD+mom0.9 | 3.162 | - | 0.0752±0.0071 | 0.0586±0.0041 | 0.0387±0.0026 | 0.0271±0.0024 | 0.0161±0.0009 | 0.0106±0.0002 | 0.0165±0.0001 |
| AdamW | 0.032 | - | 0.0567±0.0033 | 0.0357±0.0011 | 0.0235±0.0012 | 0.0165±0.0004 | 0.0104±0.0002 | 0.0080±0.0001 | 0.0154±0.0001 |
| Muon(NS) | 0.032 | - | 0.1990±0.0089 | 0.1150±0.0054 | 0.0616±0.0033 | 0.0348±0.0016 | 0.0339±0.0015 | 0.0190±0.0005 | 0.0266±0.0003 |
| Dion r=1 | 0.100 | - | 0.1006±0.0052 | 0.0296±0.0009 | 0.0558±0.0017 | 0.0564±0.0050 | 0.0298±0.0011 | 0.0188±0.0008 | 0.0279±0.0006 |
| Dion r=0.5 | 0.100 | - | 0.1032±0.0051 | 0.0320±0.0009 | 0.0595±0.0020 | 0.0601±0.0053 | 0.0332±0.0017 | 0.0205±0.0007 | 0.0287±0.0006 |
| Dion r=0.25 | 0.032 | - | 0.2399±0.0099 | 0.1798±0.0081 | 0.1314±0.0065 | 0.0944±0.0050 | 0.0519±0.0027 | 0.0321±0.0015 | 0.0402±0.0017 |
| Gram[L,raw,clip,cold] | 10.000 | 1 | 0.1599±0.0054 | 0.0567±0.0020 | 0.0374±0.0016 | 0.0291±0.0011 | 0.0216±0.0007 | 0.0161±0.0004 | 0.0228±0.0004 |
| Gram[R,raw,clip,cold] | 3.162 | 0.001 | 0.2008±0.0068 | 0.0454±0.0009 | 0.0187±0.0006 | 0.0116±0.0003 | 0.0082±0.0002 | 0.0071±0.0001 | 0.0145±0.0001 |
| Gram[R,norm,clip,cold] | 3.162 | 0.001 | 0.2365±0.0082 | 0.0840±0.0024 | 0.0338±0.0015 | 0.0171±0.0006 | 0.0090±0.0002 | 0.0071±0.0001 | 0.0147±0.0001 |
| Gram[R,norm,noclip,cold] | 3.162 | 0.001 | 0.2242±0.0077 | 0.0577±0.0016 | 0.0183±0.0004 | 0.0096±0.0002 | 0.0074±0.0001 | 0.0073±0.0001 | 0.0154±0.0001 |
| Gram[R,norm,clip,warm] | 3.162 | 0.001 | 0.1051±0.0046 | 0.0412±0.0016 | 0.0196±0.0009 | 0.0122±0.0004 | 0.0082±0.0002 | 0.0071±0.0001 | 0.0147±0.0001 |
| Gram[R,norm,noclip,warm] | 3.162 | 0.001 | 0.0790±0.0030 | 0.0234±0.0007 | 0.0109±0.0002 | 0.0081±0.0001 | 0.0073±0.0001 | 0.0073±0.0001 | 0.0154±0.0001 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.310 | 0.308 | 0.303 | 0.287 | 0.245 | 0.160 | 0.069 | 0.028 | 0.015 | 0.020 | div | div | div |
| SGD+mom0.9 | 0.304 | 0.290 | 0.252 | 0.167 | 0.071 | 0.029 | 0.015 | 0.011 | 0.038 | 4187.518 | div | div | div |
| AdamW | 0.187 | 0.062 | 0.010 | 0.008 | 0.014 | 0.091 | 0.715 | 3.964 | 6.117 | 0.045 | 9.379 | div | div |
| Muon(NS) | 0.271 | 0.197 | 0.054 | 0.019 | 0.037 | 0.269 | 2.375 | 23.076 | 228.866 | 2566.585 | 23661.638 | 233265.801 | div |
| Dion r=1 | 0.283 | 0.228 | 0.100 | 0.021 | 0.019 | 0.081 | 0.728 | 7.112 | 70.462 | 716.175 | 7263.257 | 70024.403 | 725187.355 |
| Dion r=0.5 | 0.283 | 0.229 | 0.103 | 0.023 | 0.020 | 0.086 | 0.708 | 6.906 | 66.295 | 682.443 | 6913.105 | 66915.413 | 680945.325 |
| Dion r=0.25 | 0.287 | 0.239 | 0.124 | 0.032 | 0.032 | 0.122 | 0.838 | 7.123 | 68.077 | 647.372 | 6198.849 | 58654.430 | 590440.216 |
| Gram[L,raw,clip,cold] λ=0.001 | 0.306 | 0.298 | 0.274 | 0.223 | 0.155 | 0.102 | 0.077 | 0.137 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 0.306 | 0.296 | 0.268 | 0.204 | 0.116 | 0.052 | 0.023 | 0.017 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 0.310 | 0.308 | 0.304 | 0.291 | 0.254 | 0.175 | 0.081 | 0.032 | 0.016 | 0.018 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 0.309 | 0.307 | 0.301 | 0.282 | 0.229 | 0.121 | 0.021 | 0.007 | 0.008 | 0.023 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 0.309 | 0.307 | 0.299 | 0.277 | 0.217 | 0.106 | 0.024 | 0.010 | 0.008 | 9.190 | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 0.310 | 0.309 | 0.306 | 0.297 | 0.272 | 0.207 | 0.101 | 0.033 | 0.015 | 0.011 | 5.851 | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 0.310 | 0.308 | 0.302 | 0.283 | 0.232 | 0.126 | 0.023 | 0.007 | 0.008 | 0.032 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 0.309 | 0.307 | 0.301 | 0.282 | 0.230 | 0.123 | 0.028 | 0.010 | 0.009 | 0.036 | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 0.310 | 0.309 | 0.306 | 0.298 | 0.272 | 0.208 | 0.103 | 0.033 | 0.015 | 0.012 | 0.084 | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 0.309 | 0.307 | 0.299 | 0.275 | 0.212 | 0.094 | 0.012 | 0.007 | 0.014 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 0.309 | 0.307 | 0.301 | 0.282 | 0.230 | 0.123 | 0.028 | 0.010 | 0.009 | 0.036 | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 0.310 | 0.309 | 0.306 | 0.298 | 0.272 | 0.208 | 0.103 | 0.033 | 0.015 | 0.012 | 0.084 | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 0.309 | 0.307 | 0.301 | 0.281 | 0.228 | 0.118 | 0.020 | 0.007 | 0.008 | 0.032 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 0.309 | 0.307 | 0.300 | 0.280 | 0.225 | 0.116 | 0.025 | 0.010 | 0.009 | 0.037 | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 0.310 | 0.309 | 0.306 | 0.297 | 0.270 | 0.203 | 0.097 | 0.031 | 0.015 | 0.012 | 0.083 | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 0.309 | 0.306 | 0.298 | 0.272 | 0.205 | 0.085 | 0.011 | 0.007 | 0.014 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 0.309 | 0.307 | 0.300 | 0.280 | 0.225 | 0.116 | 0.025 | 0.010 | 0.009 | 0.037 | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 0.310 | 0.309 | 0.306 | 0.297 | 0.270 | 0.203 | 0.097 | 0.031 | 0.015 | 0.012 | 0.083 | div | div |

### Linearly decayed learning rate, all regimes

Same sweep, with lr multiplied by (1 - step/total_steps). Best-of-sweep is again chosen per optimizer by mean final-epoch training MSE.


#### Regime A: n=200 (original regime) (10 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.1 | 0.0068±0.0001 | 0.0148±0.0001 |
| 1 | 0.0069±0.0001 | 0.0148±0.0001 |
| 10 | 0.0100±0.0001 | 0.0205±0.0002 |
| 100 | 0.1164±0.0014 | 0.1840±0.0019 |

Init train MSE: 2.0164±0.0693


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | held-out |
|---|---|---|---|---|---|---|---|---|---|
| SGD | 10.000 | - | 0.2298±0.0320 | 0.0431±0.0018 | 0.0198±0.0011 | 0.0131±0.0006 | 0.0088±0.0003 | 0.0071±0.0001 | 0.0154±0.0002 |
| SGD+mom0.9 | 1.000 | - | 0.3060±0.0070 | 0.3754±0.0250 | 0.1556±0.0131 | 0.1042±0.0072 | 0.0303±0.0017 | 0.0099±0.0003 | 0.0196±0.0005 |
| AdamW | 0.032 | - | 0.4354±0.0204 | 0.2078±0.0080 | 0.1176±0.0058 | 0.0630±0.0035 | 0.0232±0.0017 | 0.0103±0.0005 | 0.0235±0.0023 |
| Muon(NS) | 0.100 | - | 0.5920±0.0301 | 0.2319±0.0119 | 0.2861±0.0082 | 0.3295±0.0155 | 0.1494±0.0042 | 0.0481±0.0021 | 0.0642±0.0023 |
| Dion r=1 | 0.100 | - | 0.8371±0.0397 | 0.3055±0.0170 | 0.1765±0.0052 | 0.1734±0.0036 | 0.1269±0.0064 | 0.0350±0.0021 | 0.0503±0.0020 |
| Dion r=0.5 | 0.100 | - | 0.9950±0.0429 | 0.4207±0.0210 | 0.2055±0.0044 | 0.1596±0.0051 | 0.1467±0.0055 | 0.0596±0.0029 | 0.0850±0.0035 |
| Dion r=0.25 | 0.100 | - | 1.3277±0.0501 | 0.8636±0.0368 | 0.6075±0.0250 | 0.4466±0.0196 | 0.2555±0.0121 | 0.1458±0.0076 | 0.3353±0.0174 |
| Gram[L,raw,clip,cold] | 10.000 | 1 | 1.3674±0.0760 | 0.1399±0.0059 | 0.0419±0.0026 | 0.0223±0.0013 | 0.0135±0.0008 | 0.0109±0.0005 | 0.0282±0.0025 |
| Gram[R,raw,clip,cold] | 10.000 | 0.1 | 18.0879±2.7638 | 6.4640±1.4168 | 0.3024±0.0596 | 0.0153±0.0009 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |
| Gram[R,norm,clip,cold] | 10.000 | 0.1 | 1.0789±0.0393 | 0.0226±0.0006 | 0.0095±0.0001 | 0.0086±0.0002 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |
| Gram[R,norm,noclip,cold] | 10.000 | 0.1 | 1.0789±0.0393 | 0.0226±0.0006 | 0.0095±0.0001 | 0.0086±0.0002 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |
| Gram[R,norm,clip,warm] | 10.000 | 0.1 | 0.0274±0.0023 | 0.0106±0.0003 | 0.0093±0.0002 | 0.0087±0.0003 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |
| Gram[R,norm,noclip,warm] | 10.000 | 0.1 | 0.0274±0.0023 | 0.0106±0.0003 | 0.0093±0.0002 | 0.0087±0.0003 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 2.010 | 1.998 | 1.958 | 1.838 | 1.512 | 0.854 | 0.215 | 0.023 | 0.007 | div | div | div | div |
| SGD+mom0.9 | 1.970 | 1.875 | 1.603 | 0.988 | 0.262 | 0.031 | 0.010 | 0.051 | 2094.392 | div | div | div | div |
| AdamW | 1.590 | 0.923 | 0.161 | 0.010 | 0.014 | 0.068 | 0.540 | 3.294 | 6.188 | 0.542 | 0.059 | div | div |
| Muon(NS) | 1.899 | 1.662 | 1.049 | 0.151 | 0.048 | 0.204 | 1.883 | 18.261 | 182.477 | 1810.358 | 18598.602 | 183130.455 | div |
| Dion r=1 | 1.931 | 1.756 | 1.271 | 0.352 | 0.035 | 0.065 | 0.516 | 4.978 | 49.184 | 496.415 | 5009.457 | 49699.844 | div |
| Dion r=0.5 | 1.945 | 1.797 | 1.376 | 0.480 | 0.060 | 0.104 | 0.682 | 5.917 | 54.812 | 523.003 | 4921.215 | 46474.499 | div |
| Dion r=0.25 | 1.970 | 1.873 | 1.590 | 0.922 | 0.146 | 0.178 | 0.866 | 6.441 | 51.410 | 428.313 | 3777.692 | 34370.011 | div |
| Gram[L,raw,clip,cold] λ=0.001 | 2.002 | 1.971 | 1.880 | 1.635 | 1.133 | 0.507 | 0.120 | 9.098 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 2.007 | 1.986 | 1.922 | 1.739 | 1.304 | 0.638 | 0.155 | 0.021 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 2.013 | 2.006 | 1.984 | 1.917 | 1.722 | 1.249 | 0.529 | 0.093 | 0.011 | 0.064 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 2.010 | 1.995 | 1.949 | 1.812 | 1.438 | 0.694 | 0.075 | 0.007 | 0.007 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 2.011 | 1.999 | 1.961 | 1.846 | 1.526 | 0.837 | 0.132 | 0.007 | 0.007 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 2.014 | 2.008 | 1.991 | 1.937 | 1.776 | 1.354 | 0.598 | 0.074 | 0.008 | 0.007 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 2.013 | 2.005 | 1.980 | 1.904 | 1.682 | 1.133 | 0.318 | 0.011 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 2.013 | 2.006 | 1.983 | 1.913 | 1.707 | 1.189 | 0.374 | 0.014 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 2.014 | 2.010 | 1.996 | 1.953 | 1.824 | 1.469 | 0.752 | 0.111 | 0.008 | 0.007 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 2.013 | 2.005 | 1.980 | 1.904 | 1.682 | 1.133 | 0.318 | 0.011 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 2.013 | 2.006 | 1.983 | 1.913 | 1.707 | 1.189 | 0.374 | 0.014 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 2.014 | 2.010 | 1.996 | 1.953 | 1.824 | 1.469 | 0.752 | 0.111 | 0.008 | 0.007 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 2.012 | 2.003 | 1.974 | 1.885 | 1.630 | 1.026 | 0.233 | 0.008 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 2.012 | 2.004 | 1.978 | 1.896 | 1.659 | 1.087 | 0.282 | 0.010 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 2.014 | 2.009 | 1.993 | 1.943 | 1.794 | 1.397 | 0.644 | 0.075 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 2.012 | 2.003 | 1.974 | 1.885 | 1.630 | 1.026 | 0.233 | 0.008 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 2.012 | 2.004 | 1.978 | 1.896 | 1.659 | 1.087 | 0.282 | 0.010 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 2.014 | 2.009 | 1.993 | 1.943 | 1.794 | 1.397 | 0.644 | 0.075 | 0.007 | 0.007 | div | div | div |

#### Regime B: n=2000 (full-rank Gram) (10 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 10 | 0.0097±0.0000 | 0.0104±0.0000 |
| 100 | 0.0120±0.0000 | 0.0128±0.0000 |

Init train MSE: 2.0488±0.0282


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | held-out |
|---|---|---|---|---|---|---|---|---|---|
| SGD | 1.000 | - | 0.0555±0.0010 | 0.0120±0.0001 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| SGD+mom0.9 | 0.100 | - | 0.0396±0.0007 | 0.0103±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| AdamW | 0.010 | - | 0.0240±0.0008 | 0.0103±0.0000 | 0.0103±0.0000 | 0.0103±0.0000 | 0.0101±0.0000 | 0.0097±0.0000 | 0.0104±0.0000 |
| Muon(NS) | 0.010 | - | 0.7032±0.0153 | 0.1722±0.0085 | 0.0239±0.0018 | 0.0140±0.0002 | 0.0120±0.0000 | 0.0098±0.0000 | 0.0105±0.0000 |
| Dion r=1 | 0.010 | - | 0.9390±0.0217 | 0.3803±0.0144 | 0.1359±0.0082 | 0.0445±0.0038 | 0.0117±0.0004 | 0.0098±0.0000 | 0.0104±0.0000 |
| Dion r=0.5 | 0.010 | - | 1.1408±0.0208 | 0.5784±0.0150 | 0.2540±0.0100 | 0.0875±0.0059 | 0.0139±0.0009 | 0.0097±0.0000 | 0.0104±0.0000 |
| Dion r=0.25 | 0.032 | - | 0.6638±0.0143 | 0.1311±0.0058 | 0.0217±0.0006 | 0.0986±0.0035 | 0.0264±0.0012 | 0.0099±0.0000 | 0.0106±0.0000 |
| Gram[L,raw,clip,cold] | 3.162 | 0.1 | 0.0101±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,raw,clip,cold] | 3.162 | 0.1 | 0.0100±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,cold] | 1.000 | 0.1 | 0.1031±0.0014 | 0.0138±0.0001 | 0.0100±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,cold] | 1.000 | 0.1 | 0.1031±0.0014 | 0.0138±0.0001 | 0.0100±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,warm] | 1.000 | 0.1 | 0.0708±0.0009 | 0.0124±0.0001 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,warm] | 1.000 | 0.1 | 0.0708±0.0009 | 0.0124±0.0001 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 2.008 | 1.922 | 1.674 | 1.086 | 0.291 | 0.015 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| SGD+mom0.9 | 1.683 | 1.102 | 0.297 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div | div |
| AdamW | 0.265 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.012 | 0.018 | 0.029 | div | div |
| Muon(NS) | 1.206 | 0.254 | 0.010 | 0.010 | 0.011 | 0.018 | 0.069 | 0.580 | 5.674 | 55.901 | 567.149 | div | div |
| Dion r=1 | 1.383 | 0.485 | 0.010 | 0.010 | 0.011 | 0.013 | 0.027 | 0.150 | 1.413 | 13.453 | 134.568 | 1363.456 | div |
| Dion r=0.5 | 1.547 | 0.718 | 0.010 | 0.010 | 0.010 | 0.014 | 0.045 | 0.349 | 3.219 | 31.939 | 305.638 | 3014.147 | div |
| Dion r=0.25 | 1.770 | 1.248 | 0.242 | 0.010 | 0.011 | 0.017 | 0.070 | 0.627 | 5.942 | 58.645 | 541.603 | 4791.788 | div |
| Gram[L,raw,clip,cold] λ=0.001 | 2.031 | 1.993 | 1.877 | 1.556 | 0.880 | 0.177 | 0.012 | 0.010 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 2.034 | 2.001 | 1.902 | 1.621 | 0.989 | 0.233 | 0.014 | 0.010 | 0.010 | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 2.040 | 2.020 | 1.960 | 1.782 | 1.321 | 0.529 | 0.044 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 2.033 | 2.000 | 1.899 | 1.612 | 0.962 | 0.195 | 0.011 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 2.035 | 2.006 | 1.916 | 1.658 | 1.050 | 0.251 | 0.012 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 2.040 | 2.022 | 1.965 | 1.795 | 1.349 | 0.549 | 0.040 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 2.010 | 1.928 | 1.691 | 1.117 | 0.305 | 0.014 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 2.013 | 1.939 | 1.720 | 1.180 | 0.361 | 0.017 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 2.029 | 1.987 | 1.860 | 1.509 | 0.782 | 0.106 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 2.010 | 1.928 | 1.691 | 1.117 | 0.305 | 0.014 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 2.013 | 1.939 | 1.720 | 1.180 | 0.361 | 0.017 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 2.029 | 1.987 | 1.860 | 1.509 | 0.782 | 0.106 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 2.009 | 1.926 | 1.686 | 1.106 | 0.295 | 0.014 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 2.013 | 1.937 | 1.716 | 1.169 | 0.351 | 0.017 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 2.029 | 1.986 | 1.856 | 1.500 | 0.768 | 0.101 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 2.009 | 1.926 | 1.686 | 1.106 | 0.295 | 0.014 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 2.013 | 1.937 | 1.716 | 1.169 | 0.351 | 0.017 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 2.029 | 1.986 | 1.856 | 1.500 | 0.768 | 0.101 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |

#### Regime C: n=2000, 30 epochs (30 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 10 | 0.0097±0.0000 | 0.0104±0.0000 |
| 100 | 0.0120±0.0000 | 0.0128±0.0000 |

Init train MSE: 2.0488±0.0282


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | ep19 | ep29 | held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.316 | - | 0.5888±0.0089 | 0.1898±0.0032 | 0.0706±0.0012 | 0.0319±0.0005 | 0.0133±0.0001 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| SGD+mom0.9 | 0.032 | - | 0.6495±0.0096 | 0.1866±0.0032 | 0.0643±0.0012 | 0.0283±0.0004 | 0.0124±0.0001 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| AdamW | 0.003 | - | 0.5773±0.0116 | 0.1461±0.0042 | 0.0414±0.0014 | 0.0172±0.0005 | 0.0102±0.0001 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Muon(NS) | 0.003 | - | 1.4886±0.0233 | 1.0622±0.0187 | 0.7418±0.0156 | 0.5030±0.0134 | 0.1988±0.0092 | 0.0131±0.0009 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Dion r=1 | 0.003 | - | 1.6191±0.0259 | 1.2625±0.0237 | 0.9746±0.0218 | 0.7446±0.0197 | 0.4204±0.0152 | 0.1168±0.0075 | 0.0104±0.0004 | 0.0097±0.0000 | 0.0103±0.0000 |
| Dion r=0.5 | 0.003 | - | 1.7188±0.0258 | 1.4353±0.0234 | 1.1926±0.0213 | 0.9826±0.0194 | 0.6454±0.0159 | 0.2304±0.0098 | 0.0108±0.0006 | 0.0097±0.0000 | 0.0103±0.0000 |
| Dion r=0.25 | 0.010 | - | 1.4786±0.0235 | 1.0602±0.0189 | 0.7428±0.0153 | 0.4994±0.0129 | 0.1830±0.0075 | 0.0190±0.0010 | 0.0100±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[L,raw,clip,cold] | 3.162 | 0.1 | 0.0101±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,raw,clip,cold] | 3.162 | 1 | 0.0151±0.0000 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,cold] | 0.316 | 0.001 | 0.6767±0.0088 | 0.2134±0.0027 | 0.0743±0.0009 | 0.0310±0.0003 | 0.0123±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,cold] | 0.316 | 0.001 | 0.6767±0.0088 | 0.2134±0.0027 | 0.0743±0.0009 | 0.0310±0.0003 | 0.0123±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,warm] | 0.316 | 0.001 | 0.6073±0.0082 | 0.1913±0.0025 | 0.0672±0.0008 | 0.0286±0.0003 | 0.0120±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,warm] | 0.316 | 0.001 | 0.6073±0.0082 | 0.1913±0.0025 | 0.0672±0.0008 | 0.0286±0.0003 | 0.0120±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 1.928 | 1.692 | 1.123 | 0.322 | 0.017 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| SGD+mom0.9 | 1.128 | 0.324 | 0.017 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div | div |
| AdamW | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.012 | 0.015 | div | div |
| Muon(NS) | 0.295 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.018 | 0.077 | 0.656 | 6.273 | 63.311 | div | div |
| Dion r=1 | 0.531 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.013 | 0.029 | 0.165 | 1.553 | 15.359 | 152.869 | div |
| Dion r=0.5 | 0.776 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.014 | 0.050 | 0.407 | 3.983 | 39.404 | 392.940 | div |
| Dion r=0.25 | 1.305 | 0.299 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | 0.089 | 0.733 | 7.284 | 74.052 | 763.831 | div |
| Gram[L,raw,clip,cold] λ=0.001 | 2.025 | 1.973 | 1.821 | 1.417 | 0.663 | 0.084 | 0.010 | 0.010 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 2.027 | 1.982 | 1.846 | 1.477 | 0.746 | 0.109 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 2.034 | 2.003 | 1.908 | 1.637 | 1.017 | 0.246 | 0.014 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 2.028 | 1.982 | 1.846 | 1.475 | 0.727 | 0.085 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 2.029 | 1.988 | 1.863 | 1.518 | 0.796 | 0.109 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 2.035 | 2.006 | 1.916 | 1.657 | 1.047 | 0.250 | 0.012 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 1.933 | 1.704 | 1.145 | 0.329 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 1.943 | 1.733 | 1.206 | 0.387 | 0.019 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 1.989 | 1.867 | 1.527 | 0.813 | 0.119 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 1.933 | 1.704 | 1.145 | 0.329 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 1.943 | 1.733 | 1.206 | 0.387 | 0.019 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 1.989 | 1.867 | 1.527 | 0.813 | 0.119 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 1.932 | 1.702 | 1.141 | 0.326 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 1.942 | 1.731 | 1.203 | 0.384 | 0.019 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 1.989 | 1.866 | 1.525 | 0.808 | 0.117 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 1.932 | 1.702 | 1.141 | 0.326 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 1.942 | 1.731 | 1.203 | 0.384 | 0.019 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 1.989 | 1.866 | 1.525 | 0.808 | 0.117 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |

#### Regime D: n=2000 anisotropic inputs (cov cond 1e3), 30 epochs (30 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.001 | 0.0097±0.0000 | 0.0103±0.0000 |
| 0.1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 1 | 0.0097±0.0000 | 0.0103±0.0000 |
| 10 | 0.0103±0.0000 | 0.0108±0.0000 |
| 100 | 0.0166±0.0001 | 0.0171±0.0001 |

Init train MSE: 0.3232±0.0096


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | ep19 | ep29 | held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 31.623 | - | 0.0172±0.0006 | 0.0147±0.0002 | 0.0138±0.0003 | 0.0136±0.0006 | 0.0128±0.0001 | 0.0118±0.0002 | 0.0103±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| SGD+mom0.9 | 10.000 | - | 0.0274±0.0018 | 0.0198±0.0014 | 0.0184±0.0003 | 0.0177±0.0006 | 0.0162±0.0003 | 0.0146±0.0002 | 0.0114±0.0001 | 0.0097±0.0000 | 0.0104±0.0000 |
| AdamW | 0.003 | - | 0.0831±0.0041 | 0.0276±0.0015 | 0.0148±0.0006 | 0.0114±0.0002 | 0.0101±0.0000 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Muon(NS) | 0.010 | - | 0.0800±0.0054 | 0.0189±0.0010 | 0.0121±0.0002 | 0.0111±0.0000 | 0.0109±0.0001 | 0.0106±0.0000 | 0.0100±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Dion r=1 | 0.010 | - | 0.1268±0.0057 | 0.0393±0.0024 | 0.0160±0.0007 | 0.0116±0.0002 | 0.0104±0.0000 | 0.0102±0.0000 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Dion r=0.5 | 0.010 | - | 0.1297±0.0056 | 0.0416±0.0024 | 0.0174±0.0007 | 0.0125±0.0001 | 0.0108±0.0000 | 0.0103±0.0000 | 0.0099±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Dion r=0.25 | 0.032 | - | 0.0377±0.0011 | 0.0177±0.0002 | 0.0140±0.0001 | 0.0130±0.0001 | 0.0123±0.0001 | 0.0116±0.0001 | 0.0104±0.0001 | 0.0097±0.0000 | 0.0104±0.0000 |
| Gram[L,raw,clip,cold] | 31.623 | 1 | 0.0165±0.0005 | 0.0138±0.0001 | 0.0128±0.0002 | 0.0124±0.0003 | 0.0118±0.0001 | 0.0111±0.0001 | 0.0102±0.0000 | 0.0099±0.0000 | 0.0105±0.0000 |
| Gram[R,raw,clip,cold] | 3.162 | 0.001 | 0.0102±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,cold] | 1.000 | 0.001 | 0.0350±0.0003 | 0.0124±0.0000 | 0.0102±0.0000 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,cold] | 0.316 | 0.001 | 0.1118±0.0030 | 0.0412±0.0009 | 0.0198±0.0003 | 0.0130±0.0001 | 0.0101±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,clip,warm] | 1.000 | 0.001 | 0.0283±0.0002 | 0.0117±0.0000 | 0.0100±0.0000 | 0.0098±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |
| Gram[R,norm,noclip,warm] | 0.316 | 0.001 | 0.1020±0.0028 | 0.0380±0.0008 | 0.0187±0.0003 | 0.0127±0.0001 | 0.0101±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0097±0.0000 | 0.0103±0.0000 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.313 | 0.294 | 0.241 | 0.144 | 0.058 | 0.025 | 0.014 | 0.011 | 0.010 | 0.010 | div | div | div |
| SGD+mom0.9 | 0.242 | 0.145 | 0.058 | 0.025 | 0.014 | 0.011 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| AdamW | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | div | div |
| Muon(NS) | 0.031 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.017 | 0.064 | 0.512 | 4.938 | 46.556 | div |
| Dion r=1 | 0.068 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.013 | 0.022 | 0.102 | 0.906 | 8.935 | 91.766 |
| Dion r=0.5 | 0.071 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.013 | 0.027 | 0.157 | 1.427 | 14.419 | 142.662 |
| Dion r=0.25 | 0.102 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | 0.011 | 0.016 | 0.066 | 0.565 | 5.348 | 51.789 | 500.249 |
| Gram[L,raw,clip,cold] λ=0.001 | 0.279 | 0.229 | 0.172 | 0.115 | 0.066 | 0.035 | 0.021 | 0.017 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 0.292 | 0.245 | 0.173 | 0.106 | 0.055 | 0.026 | 0.015 | 0.011 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 0.317 | 0.304 | 0.268 | 0.193 | 0.102 | 0.044 | 0.021 | 0.013 | 0.011 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 0.321 | 0.315 | 0.298 | 0.250 | 0.144 | 0.031 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 0.320 | 0.315 | 0.297 | 0.249 | 0.144 | 0.033 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 0.322 | 0.318 | 0.307 | 0.276 | 0.197 | 0.078 | 0.019 | 0.011 | 0.010 | 0.010 | 0.010 | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 0.310 | 0.283 | 0.213 | 0.090 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 0.309 | 0.281 | 0.210 | 0.090 | 0.019 | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 0.317 | 0.305 | 0.270 | 0.188 | 0.079 | 0.027 | 0.015 | 0.011 | 0.010 | 0.010 | 0.010 | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 0.305 | 0.270 | 0.185 | 0.059 | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 0.309 | 0.281 | 0.210 | 0.090 | 0.019 | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 0.317 | 0.305 | 0.270 | 0.188 | 0.079 | 0.027 | 0.015 | 0.011 | 0.010 | 0.010 | 0.010 | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 0.310 | 0.283 | 0.212 | 0.090 | 0.015 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 0.309 | 0.281 | 0.210 | 0.089 | 0.019 | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 0.317 | 0.305 | 0.270 | 0.188 | 0.079 | 0.027 | 0.015 | 0.011 | 0.010 | 0.010 | 0.010 | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 0.305 | 0.270 | 0.184 | 0.059 | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 0.309 | 0.281 | 0.210 | 0.089 | 0.019 | 0.011 | 0.010 | 0.010 | 0.010 | 0.010 | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 0.317 | 0.305 | 0.270 | 0.188 | 0.079 | 0.027 | 0.015 | 0.011 | 0.010 | 0.010 | 0.010 | div | div |

#### Regime E: n=200 anisotropic inputs (cov cond 1e3), 10 epochs (10 epochs)

Reference closed-form ridge/OLS (mean±std over seeds; noise floor 0.0100):

| lambda (on XᵀX) | train MSE | held-out MSE |
|---|---|---|
| 0.000001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.001 | 0.0068±0.0001 | 0.0148±0.0001 |
| 0.1 | 0.0069±0.0001 | 0.0139±0.0001 |
| 1 | 0.0080±0.0001 | 0.0133±0.0001 |
| 10 | 0.0148±0.0001 | 0.0197±0.0003 |
| 100 | 0.0561±0.0015 | 0.0623±0.0012 |

Init train MSE: 0.3104±0.0119


##### Best of sweep (selected by mean train MSE after final epoch; epoch k = after k+1 passes)

| optimizer | best lr | best λ | ep0 | ep1 | ep2 | ep3 | ep5 | ep9 | held-out |
|---|---|---|---|---|---|---|---|---|---|
| SGD | 31.623 | - | 0.0533±0.0071 | 0.0276±0.0011 | 0.0222±0.0019 | 0.0178±0.0011 | 0.0136±0.0004 | 0.0114±0.0002 | 0.0175±0.0001 |
| SGD+mom0.9 | 10.000 | - | 0.1318±0.0102 | 0.0898±0.0116 | 0.0640±0.0132 | 0.0405±0.0033 | 0.0202±0.0030 | 0.0102±0.0003 | 0.0164±0.0004 |
| AdamW | 0.100 | - | 0.1257±0.0071 | 0.0624±0.0056 | 0.0407±0.0027 | 0.0276±0.0016 | 0.0139±0.0008 | 0.0079±0.0002 | 0.0159±0.0002 |
| Muon(NS) | 0.100 | - | 0.0628±0.0044 | 0.0444±0.0041 | 0.0740±0.0055 | 0.0426±0.0035 | 0.0287±0.0028 | 0.0118±0.0003 | 0.0198±0.0005 |
| Dion r=1 | 0.100 | - | 0.1067±0.0055 | 0.0327±0.0012 | 0.0363±0.0013 | 0.0436±0.0024 | 0.0200±0.0012 | 0.0110±0.0002 | 0.0186±0.0002 |
| Dion r=0.5 | 0.100 | - | 0.1093±0.0053 | 0.0351±0.0012 | 0.0391±0.0014 | 0.0469±0.0024 | 0.0222±0.0014 | 0.0125±0.0004 | 0.0190±0.0004 |
| Dion r=0.25 | 0.100 | - | 0.1328±0.0066 | 0.0586±0.0032 | 0.0513±0.0018 | 0.0577±0.0025 | 0.0328±0.0020 | 0.0202±0.0006 | 0.0274±0.0008 |
| Gram[L,raw,clip,cold] | 31.623 | 1 | 0.1296±0.0164 | 0.0369±0.0015 | 0.0258±0.0022 | 0.0196±0.0012 | 0.0147±0.0005 | 0.0125±0.0003 | 0.0188±0.0002 |
| Gram[R,raw,clip,cold] | 10.000 | 0.001 | 0.1345±0.0045 | 0.0108±0.0005 | 0.0081±0.0001 | 0.0076±0.0002 | 0.0072±0.0001 | 0.0070±0.0001 | 0.0147±0.0001 |
| Gram[R,norm,clip,cold] | 10.000 | 0.001 | 0.1620±0.0047 | 0.0154±0.0011 | 0.0087±0.0001 | 0.0077±0.0001 | 0.0072±0.0001 | 0.0070±0.0001 | 0.0149±0.0001 |
| Gram[R,norm,noclip,cold] | 10.000 | 0.001 | 0.1476±0.0040 | 0.0108±0.0002 | 0.0092±0.0002 | 0.0086±0.0003 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |
| Gram[R,norm,clip,warm] | 10.000 | 0.001 | 0.0134±0.0012 | 0.0084±0.0003 | 0.0076±0.0001 | 0.0074±0.0002 | 0.0071±0.0001 | 0.0070±0.0001 | 0.0149±0.0001 |
| Gram[R,norm,noclip,warm] | 10.000 | 0.001 | 0.0115±0.0004 | 0.0101±0.0002 | 0.0093±0.0002 | 0.0087±0.0003 | 0.0076±0.0001 | 0.0070±0.0001 | 0.0151±0.0001 |

##### Whole sweep: mean train MSE after final epoch (div = nonfinite or >1e6); columns are lr

| optimizer (λ) | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1e0 | 3e0 | 1e1 | 3e1 | 1e2 | 3e2 | 1e3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SGD | 0.310 | 0.309 | 0.307 | 0.298 | 0.275 | 0.215 | 0.118 | 0.047 | 0.020 | 0.011 | div | div | div |
| SGD+mom0.9 | 0.307 | 0.301 | 0.282 | 0.231 | 0.133 | 0.052 | 0.022 | 0.012 | 0.010 | 0.195 | div | div | div |
| AdamW | 0.240 | 0.134 | 0.025 | 0.008 | 0.008 | 0.013 | 0.052 | 0.251 | 0.467 | 0.028 | 0.013 | div | div |
| Muon(NS) | 0.290 | 0.249 | 0.143 | 0.019 | 0.012 | 0.027 | 0.180 | 1.631 | 16.020 | 150.588 | 1497.155 | 14501.828 | div |
| Dion r=1 | 0.296 | 0.267 | 0.186 | 0.040 | 0.011 | 0.013 | 0.047 | 0.386 | 3.758 | 39.049 | 372.345 | 3684.687 | 37041.263 |
| Dion r=0.5 | 0.296 | 0.268 | 0.187 | 0.043 | 0.013 | 0.014 | 0.050 | 0.398 | 3.963 | 37.769 | 379.251 | 3735.716 | 37574.386 |
| Dion r=0.25 | 0.298 | 0.273 | 0.201 | 0.066 | 0.020 | 0.023 | 0.074 | 0.527 | 4.703 | 43.452 | 383.079 | 3933.512 | 36666.950 |
| Gram[L,raw,clip,cold] λ=0.001 | 0.308 | 0.304 | 0.291 | 0.258 | 0.197 | 0.130 | 0.085 | 0.066 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=0.1 | 0.308 | 0.303 | 0.288 | 0.247 | 0.167 | 0.082 | 0.035 | 0.016 | div | div | div | div | div |
| Gram[L,raw,clip,cold] λ=1 | 0.310 | 0.309 | 0.307 | 0.301 | 0.281 | 0.230 | 0.137 | 0.056 | 0.024 | 0.012 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.001 | 0.310 | 0.309 | 0.305 | 0.295 | 0.264 | 0.186 | 0.064 | 0.010 | 0.007 | 0.007 | div | div | div |
| Gram[R,raw,clip,cold] λ=0.1 | 0.310 | 0.308 | 0.304 | 0.290 | 0.250 | 0.160 | 0.050 | 0.014 | 0.009 | 0.199 | div | div | div |
| Gram[R,raw,clip,cold] λ=1 | 0.310 | 0.310 | 0.308 | 0.303 | 0.289 | 0.249 | 0.162 | 0.064 | 0.023 | 0.012 | 0.019 | div | div |
| Gram[R,norm,clip,cold] λ=0.001 | 0.310 | 0.309 | 0.306 | 0.297 | 0.270 | 0.201 | 0.081 | 0.011 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,clip,cold] λ=0.1 | 0.310 | 0.309 | 0.306 | 0.297 | 0.269 | 0.199 | 0.082 | 0.016 | 0.009 | 0.008 | div | div | div |
| Gram[R,norm,clip,cold] λ=1 | 0.310 | 0.310 | 0.308 | 0.304 | 0.292 | 0.255 | 0.173 | 0.070 | 0.024 | 0.012 | 0.009 | div | div |
| Gram[R,norm,noclip,cold] λ=0.001 | 0.310 | 0.309 | 0.305 | 0.293 | 0.260 | 0.177 | 0.054 | 0.008 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,cold] λ=0.1 | 0.310 | 0.309 | 0.306 | 0.297 | 0.269 | 0.199 | 0.082 | 0.016 | 0.009 | 0.008 | div | div | div |
| Gram[R,norm,noclip,cold] λ=1 | 0.310 | 0.310 | 0.308 | 0.304 | 0.292 | 0.255 | 0.173 | 0.070 | 0.024 | 0.012 | 0.009 | div | div |
| Gram[R,norm,clip,warm] λ=0.001 | 0.310 | 0.309 | 0.306 | 0.295 | 0.265 | 0.188 | 0.066 | 0.009 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,clip,warm] λ=0.1 | 0.310 | 0.309 | 0.305 | 0.295 | 0.263 | 0.186 | 0.068 | 0.014 | 0.009 | 0.008 | div | div | div |
| Gram[R,norm,clip,warm] λ=1 | 0.310 | 0.310 | 0.308 | 0.304 | 0.289 | 0.249 | 0.161 | 0.061 | 0.021 | 0.012 | 0.009 | div | div |
| Gram[R,norm,noclip,warm] λ=0.001 | 0.310 | 0.308 | 0.304 | 0.291 | 0.252 | 0.161 | 0.041 | 0.007 | 0.007 | 0.007 | div | div | div |
| Gram[R,norm,noclip,warm] λ=0.1 | 0.310 | 0.309 | 0.305 | 0.295 | 0.263 | 0.186 | 0.068 | 0.014 | 0.009 | 0.008 | div | div | div |
| Gram[R,norm,noclip,warm] λ=1 | 0.310 | 0.310 | 0.308 | 0.304 | 0.289 | 0.249 | 0.161 | 0.061 | 0.021 | 0.012 | 0.009 | div | div |

### Reading the part 1 tables
- Selection uses the training loss on the same data the table reports (plus a held-out column that was not used for selection). With 5 seeds and a half-decade lr grid, differences in the third decimal (0.0097 vs 0.0100)
  are at the noise floor and should not be ranked. Muon and Dion take a normalized step, so with a constant lr their loss floor scales with lr and the half-decade grid may miss the best value; the decayed tables are the fairer view for them.
- The original `.py` is not run as Python here; the `L,raw,clip,cold` rows are a Rust re-implementation of it from reading, with lr=1 corresponding to its parameter-free step. Its 0.132 could not be matched
  because BENCHMARKS.md does not give the seed, data scale, or the loss definition.

## Part 3: next-byte prediction, byte MLP, equal wall-clock

Data: first 2,000,000 bytes of enwik8 (`$S/data/enwik8`). Train = first 1,800,000 bytes; test = last 200,000, every position scored (the first 8 test positions use context bytes from the end of the train range; targets are never trained on). For tuning, a separate split: train on the first 1,620,000 bytes and validate on a 50,000-position stride through the next 180,000 bytes (the test range is not touched during tuning).
Unigram model (train counts) on the test range: 5.0851 bits/byte (reference).

Model: 8-byte context, learned byte embedding (16 dims, so 128 inputs), two hidden ReLU layers of width 128, softmax head over 256 bytes. Batch 256 positions sampled uniformly with replacement, so each run is less than one epoch (about 0.4-1.6M of the 1.8M positions).
lr schedule: 100-step linear warm-up, then multiplied by (1 - 0.9*elapsed/budget) (time-based). **Budget: 45.0 s of wall-clock per run, single thread**, timing excludes the final evaluation; ridge arms reserve the measured duration of one re-solve so that the final re-solve happens inside the 45 s.
All runs went through `flock $S/measure.lock`. Load average at start was 2.12 (other agents' builds and jobs ran on the same 4-vCPU box between the flocked measurements, so absolute step counts are noisy: AdamW ran 5.4k-6.3k steps per 45 s across runs). Peak RSS 118 MB (VmHWM).

Arms:
1. AdamW end to end (embedding, both hidden layers, head, biases).
2. Muon (5-step Newton-Schulz, momentum 0.95, scale 0.2*sqrt(max(m,n))) on the two hidden matrices; AdamW on embedding, biases and head.
3. Muon hidden + closed-form ridge head re-solved every K steps: least squares of the one-hot next byte on [h2, 1] over 8,192 fresh random training positions, relative ridge 1e-2 on the mean Gram diagonal; the logit scale s (softmax(s*(W h + b))) is chosen from {2,...,128} on 4,096 other fresh training positions. Between re-solves the head is frozen and the hidden layers train through it (gradient scaled by s). K swept {25, 100, 400}. The re-solve time (forward on the samples, Gram, Cholesky, calibration) is inside the budget.
4. Dion-style (r=0.5) hidden + the same ridge head at the K chosen for arm 3. Control: Dion (r=0.5) hidden + AdamW head.

Tuning protocol (seed 0, validation bpb; staged because a full grid does not fit the budget): AdamW lr in {1e-3 ... 3.2e-2} (x2 steps); the AdamW parts of every other arm use the best AdamW lr (8e-3).
Muon lr in {0.005,...,0.08}; arm 3 lr sweep at K=100, then K in {25,100,400} at the best lr; Dion lr in {0.01,...,0.16}. Final: 3 seeds each on the full train range, scored on the test range.
Note the tuning step is noisy (arm 3 at lr 0.04, K=100 scored 4.6638 and 4.7120 on two runs of the same config, because the wall-clock cutoff gives different step counts), so lr and K choices among close values are not meaningful.

### Held-out bits per byte at equal wall-clock (test range, 3 seeds, mean±std)

| arm | lr hidden / AdamW | steps in 45 s | re-solves, seconds in re-solves | test bits/byte |
|---|---|---|---|---|
| (i) AdamW end to end | 8e-3 / 8e-3 | 6,160 | - | **2.8024 ± 0.0032** |
| Dion r=0.5 hidden + AdamW head (control) | 0.02 / 8e-3 | 3,993 | - | 2.8507 ± 0.0081 |
| (ii) Muon hidden + AdamW head | 0.01 / 8e-3 | 2,806 | - | 2.9035 ± 0.0056 |
| (iii) Muon hidden + ridge head, K=25 | 0.04 / 8e-3 | 1,544 | 63, 21.7 s | 4.7404 ± 0.0124 |
| (iii) Muon hidden + ridge head, K=100 | 0.04 / 8e-3 | 1,893 | 20, 6.9 s | 4.7061 ± 0.0277 |
| (iii) Muon hidden + ridge head, K=400 | 0.04 / 8e-3 | 2,065 | 7, 2.3 s | 4.7859 ± 0.0487 |
| (iv) Dion r=0.5 hidden + ridge head, K=100 | 0.04 / 8e-3 | 3,246 | 34, 11.7 s | 4.7297 ± 0.0352 |
| unigram reference | - | - | - | 5.0851 |

### Diagnostic: is the ridge head itself the problem?
After training (seed 0, 45 s) with a gradient-trained head, the head was replaced by the closed-form ridge head fitted on those features (`part3diag`, test range):

| features from | own trained head | ridge head, 8,192 samples | 65,536 samples | 65,536, lambda_rel 1e-4 | 65,536, lambda_rel 1 |
|---|---|---|---|---|---|
| AdamW end to end | 2.8093 | 4.6127 | 4.5785 | 4.5829 | 4.8004 |
| Muon hidden | 2.8745 | 4.6582 | 4.5976 | 4.5967 | 4.8530 |

The chosen logit scale was 24 in all cases (inside the grid). So the ridge-on-one-hot head loses about 1.8 bits/byte on good features no matter how many samples or what regularization;
more frequent re-solves cannot fix that, and neither K nor the optimizer made a difference larger than the seed spread among the ridge arms.

### Does the ridge head help, or does re-solve cost eat the gain?
It does not help, and cost is not the reason. Re-solve cost is large at small K (K=25 uses 48% of the budget and costs the Muon arm about 25% of its steps vs K=400: 1,544 vs 2,065), but all three K values
sit within about 0.08 bpb of each other (per-arm seed std 0.01-0.05), about 1.9 bpb behind the same optimizer with a trained head. The gain being "eaten" never existed in this setup.
Not tested: a closed-form head that fits the cross-entropy rather than squared error (IRLS/Newton on the softmax), ridge on a Gram accumulated over many more samples, larger models, longer training, other tasks.

## Limits and what was not done
- Scale: a 64x64 map and a 0.1M-weight MLP trained for 45 s on one CPU thread. Optimizer rankings at this size are known not to transfer reliably; nothing here is evidence about large-scale training.
- Dion's distributed behaviour (sharding, compressed all-reduce, async batching) is not implemented or tested; only the single-device update rule. The rank-fraction effect on communication cannot show up here.
- The Gram hook on real deep networks (non-square layers, attention, conv, shared weights) was not tested; only a single linear layer, for which the Gram is the exact Hessian.
- Part 3 tuning is staged and single-seed; the AdamW lr was reused for the AdamW portions of the other arms; lr optima between grid points are missed; the wall-clock cutoff makes runs non-deterministic.
- Selection in part 1 used training loss. The held-out column was not used.
- No numbers from the original `.py` were reproduced exactly, and no claim is made about its behaviour on other tasks. CI not run.

## Raw output of the timed run (`part3`)

```
# part3 raw output: bytes=2000000 train=1800000 test=200000 budget=45s/run, B=256, H=128, ctx=8, E=16
unigram (train counts) held-out bpb = 5.0851
machine: 4 vCPU; this process is single-threaded; loadavg at start: 2.12 2.82 3.80 1/117 28141
TUNE AdamW hidden + AdamW head          lr_h=0.001   lr_a=0.001   val_bpb=3.1015 steps=6184 secs=45.0 resolves=0 resolve_secs=0.0
TUNE AdamW hidden + AdamW head          lr_h=0.002   lr_a=0.002   val_bpb=2.9474 steps=6090 secs=45.0 resolves=0 resolve_secs=0.0
TUNE AdamW hidden + AdamW head          lr_h=0.004   lr_a=0.004   val_bpb=2.8573 steps=6010 secs=45.0 resolves=0 resolve_secs=0.0
TUNE AdamW hidden + AdamW head          lr_h=0.008   lr_a=0.008   val_bpb=2.8344 steps=6196 secs=45.0 resolves=0 resolve_secs=0.0
TUNE AdamW hidden + AdamW head          lr_h=0.016   lr_a=0.016   val_bpb=2.8594 steps=6020 secs=45.0 resolves=0 resolve_secs=0.0
TUNE AdamW hidden + AdamW head          lr_h=0.032   lr_a=0.032   val_bpb=3.0362 steps=5594 secs=45.0 resolves=0 resolve_secs=0.0
BEST AdamW hidden + AdamW head lr_h=0.008 lr_a=0.008 val_bpb=2.8344
TUNE Muon hidden + AdamW head           lr_h=0.005   lr_a=0.008   val_bpb=2.9297 steps=2666 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Muon hidden + AdamW head           lr_h=0.01    lr_a=0.008   val_bpb=2.8861 steps=2728 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Muon hidden + AdamW head           lr_h=0.02    lr_a=0.008   val_bpb=2.9133 steps=2721 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Muon hidden + AdamW head           lr_h=0.04    lr_a=0.008   val_bpb=2.9731 steps=2758 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Muon hidden + AdamW head           lr_h=0.08    lr_a=0.008   val_bpb=3.1540 steps=2478 secs=45.0 resolves=0 resolve_secs=0.0
BEST Muon hidden + AdamW head lr_h=0.01 lr_a=0.008 val_bpb=2.8861
TUNE Muon hidden + ridge head K=100     lr_h=0.005   lr_a=0.008   val_bpb=4.6987 steps=2406 secs=45.0 resolves=26 resolve_secs=9.0
TUNE Muon hidden + ridge head K=100     lr_h=0.01    lr_a=0.008   val_bpb=4.6873 steps=2334 secs=45.0 resolves=25 resolve_secs=8.6
TUNE Muon hidden + ridge head K=100     lr_h=0.02    lr_a=0.008   val_bpb=4.7453 steps=1928 secs=45.0 resolves=21 resolve_secs=7.8
TUNE Muon hidden + ridge head K=100     lr_h=0.04    lr_a=0.008   val_bpb=4.6638 steps=1763 secs=45.0 resolves=19 resolve_secs=6.5
TUNE Muon hidden + ridge head K=100     lr_h=0.08    lr_a=0.008   val_bpb=4.7772 steps=1286 secs=45.1 resolves=14 resolve_secs=5.1
BEST Muon hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 val_bpb=4.6638
TUNE Muon hidden + ridge head K=25      lr_h=0.04    lr_a=0.008   val_bpb=4.7428 steps=1475 secs=45.0 resolves=60 resolve_secs=21.6
TUNE Muon hidden + ridge head K=400     lr_h=0.04    lr_a=0.008   val_bpb=4.7612 steps=2069 secs=45.0 resolves=7 resolve_secs=2.4
TUNE Muon hidden + ridge head K=100     lr_h=0.04    lr_a=0.008   val_bpb=4.7120 steps=1997 secs=45.0 resolves=21 resolve_secs=7.5
BEST Muon hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 val_bpb=4.7120
TUNE Dion(r=0.5) hidden + ridge head K=100 lr_h=0.01    lr_a=0.008   val_bpb=4.8604 steps=3070 secs=44.9 resolves=32 resolve_secs=11.7
TUNE Dion(r=0.5) hidden + ridge head K=100 lr_h=0.02    lr_a=0.008   val_bpb=4.7471 steps=3300 secs=44.9 resolves=34 resolve_secs=11.6
TUNE Dion(r=0.5) hidden + ridge head K=100 lr_h=0.04    lr_a=0.008   val_bpb=4.7404 steps=3181 secs=45.0 resolves=33 resolve_secs=11.8
TUNE Dion(r=0.5) hidden + ridge head K=100 lr_h=0.08    lr_a=0.008   val_bpb=4.7564 steps=3203 secs=45.0 resolves=34 resolve_secs=12.0
TUNE Dion(r=0.5) hidden + ridge head K=100 lr_h=0.16    lr_a=0.008   val_bpb=4.7638 steps=3272 secs=44.9 resolves=34 resolve_secs=11.8
BEST Dion(r=0.5) hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 val_bpb=4.7404
TUNE Dion(r=0.5) hidden + AdamW head    lr_h=0.01    lr_a=0.008   val_bpb=2.9078 steps=3971 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Dion(r=0.5) hidden + AdamW head    lr_h=0.02    lr_a=0.008   val_bpb=2.8521 steps=3987 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Dion(r=0.5) hidden + AdamW head    lr_h=0.04    lr_a=0.008   val_bpb=2.8688 steps=4005 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Dion(r=0.5) hidden + AdamW head    lr_h=0.08    lr_a=0.008   val_bpb=2.8813 steps=3899 secs=45.0 resolves=0 resolve_secs=0.0
TUNE Dion(r=0.5) hidden + AdamW head    lr_h=0.16    lr_a=0.008   val_bpb=3.0312 steps=3950 secs=45.0 resolves=0 resolve_secs=0.0
BEST Dion(r=0.5) hidden + AdamW head lr_h=0.02 lr_a=0.008 val_bpb=2.8521

FINAL (3 seeds, test bpb, same wall-clock budget 45s)
FINALRUN AdamW hidden + AdamW head          lr_h=0.008 lr_a=0.008 seed=0 test_bpb=2.8033 train_ce_bpb(ema)=2.4786 steps=6190 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN AdamW hidden + AdamW head          lr_h=0.008 lr_a=0.008 seed=1 test_bpb=2.7981 train_ce_bpb(ema)=2.4511 steps=6084 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN AdamW hidden + AdamW head          lr_h=0.008 lr_a=0.008 seed=2 test_bpb=2.8057 train_ce_bpb(ema)=2.4814 steps=6205 secs=45.0 resolves=0 resolve_secs=0.0
FINALSUM AdamW hidden + AdamW head          lr_h=0.008 lr_a=0.008 test_bpb=2.8024±0.0032 steps=6160 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Muon hidden + AdamW head           lr_h=0.01 lr_a=0.008 seed=0 test_bpb=2.9033 train_ce_bpb(ema)=2.5879 steps=2802 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Muon hidden + AdamW head           lr_h=0.01 lr_a=0.008 seed=1 test_bpb=2.9104 train_ce_bpb(ema)=2.5957 steps=2853 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Muon hidden + AdamW head           lr_h=0.01 lr_a=0.008 seed=2 test_bpb=2.8968 train_ce_bpb(ema)=2.6211 steps=2762 secs=45.0 resolves=0 resolve_secs=0.0
FINALSUM Muon hidden + AdamW head           lr_h=0.01 lr_a=0.008 test_bpb=2.9035±0.0056 steps=2806 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Dion(r=0.5) hidden + AdamW head    lr_h=0.02 lr_a=0.008 seed=0 test_bpb=2.8532 train_ce_bpb(ema)=2.5529 steps=3966 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Dion(r=0.5) hidden + AdamW head    lr_h=0.02 lr_a=0.008 seed=1 test_bpb=2.8397 train_ce_bpb(ema)=2.5247 steps=4026 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Dion(r=0.5) hidden + AdamW head    lr_h=0.02 lr_a=0.008 seed=2 test_bpb=2.8591 train_ce_bpb(ema)=2.5521 steps=3986 secs=45.0 resolves=0 resolve_secs=0.0
FINALSUM Dion(r=0.5) hidden + AdamW head    lr_h=0.02 lr_a=0.008 test_bpb=2.8507±0.0081 steps=3993 secs=45.0 resolves=0 resolve_secs=0.0
FINALRUN Dion(r=0.5) hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 seed=0 test_bpb=4.6873 train_ce_bpb(ema)=4.4946 steps=3248 secs=45.0 resolves=34 resolve_secs=11.8
FINALRUN Dion(r=0.5) hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 seed=1 test_bpb=4.7735 train_ce_bpb(ema)=4.4641 steps=3240 secs=45.0 resolves=34 resolve_secs=11.7
FINALRUN Dion(r=0.5) hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 seed=2 test_bpb=4.7284 train_ce_bpb(ema)=4.4657 steps=3251 secs=45.0 resolves=34 resolve_secs=11.6
FINALSUM Dion(r=0.5) hidden + ridge head K=100 lr_h=0.04 lr_a=0.008 test_bpb=4.7297±0.0352 steps=3246 secs=45.0 resolves=34 resolve_secs=11.7
FINALRUN Muon hidden + ridge head K=25      lr_h=0.04 lr_a=0.008 seed=0 test_bpb=4.7411 train_ce_bpb(ema)=4.5685 steps=1525 secs=44.9 resolves=62 resolve_secs=21.4
FINALRUN Muon hidden + ridge head K=25      lr_h=0.04 lr_a=0.008 seed=1 test_bpb=4.7250 train_ce_bpb(ema)=4.6105 steps=1572 secs=45.0 resolves=64 resolve_secs=21.7
FINALRUN Muon hidden + ridge head K=25      lr_h=0.04 lr_a=0.008 seed=2 test_bpb=4.7552 train_ce_bpb(ema)=4.6111 steps=1534 secs=45.0 resolves=63 resolve_secs=22.0
FINALSUM Muon hidden + ridge head K=25      lr_h=0.04 lr_a=0.008 test_bpb=4.7404±0.0124 steps=1544 secs=45.0 resolves=63 resolve_secs=21.7
FINALRUN Muon hidden + ridge head K=100     lr_h=0.04 lr_a=0.008 seed=0 test_bpb=4.7435 train_ce_bpb(ema)=4.3834 steps=1815 secs=45.0 resolves=20 resolve_secs=6.7
FINALRUN Muon hidden + ridge head K=100     lr_h=0.04 lr_a=0.008 seed=1 test_bpb=4.6772 train_ce_bpb(ema)=4.2928 steps=1883 secs=45.0 resolves=20 resolve_secs=6.8
FINALRUN Muon hidden + ridge head K=100     lr_h=0.04 lr_a=0.008 seed=2 test_bpb=4.6977 train_ce_bpb(ema)=4.3617 steps=1981 secs=45.0 resolves=21 resolve_secs=7.3
FINALSUM Muon hidden + ridge head K=100     lr_h=0.04 lr_a=0.008 test_bpb=4.7061±0.0277 steps=1893 secs=45.0 resolves=20 resolve_secs=6.9
FINALRUN Muon hidden + ridge head K=400     lr_h=0.04 lr_a=0.008 seed=0 test_bpb=4.8041 train_ce_bpb(ema)=3.9854 steps=2169 secs=45.0 resolves=7 resolve_secs=2.4
FINALRUN Muon hidden + ridge head K=400     lr_h=0.04 lr_a=0.008 seed=1 test_bpb=4.7193 train_ce_bpb(ema)=4.0876 steps=2123 secs=45.0 resolves=7 resolve_secs=2.4
FINALRUN Muon hidden + ridge head K=400     lr_h=0.04 lr_a=0.008 seed=2 test_bpb=4.8344 train_ce_bpb(ema)=3.7974 steps=1903 secs=45.1 resolves=6 resolve_secs=2.0
FINALSUM Muon hidden + ridge head K=400     lr_h=0.04 lr_a=0.008 test_bpb=4.7859±0.0487 steps=2065 secs=45.0 resolves=7 resolve_secs=2.3
peak RSS VmHWM = 118524 kB
```

## Raw output of the diagnostic (`part3diag`)

```
DIAG AdamW hidden + AdamW head: test_bpb=2.8048 steps=6184
DIAG AdamW features + post-hoc ridge head S=8192 lam_rel=0.01: test_bpb=4.6013 chosen_logit_scale=24
DIAG AdamW features + post-hoc ridge head S=65536 lam_rel=0.01: test_bpb=4.5544 chosen_logit_scale=24
DIAG AdamW features + post-hoc ridge head S=65536 lam_rel=0.0001: test_bpb=4.5583 chosen_logit_scale=24
DIAG AdamW features + post-hoc ridge head S=65536 lam_rel=1: test_bpb=4.8420 chosen_logit_scale=32
DIAG Muon hidden + AdamW head: test_bpb=2.8949 steps=2871
DIAG Muon features + post-hoc ridge head S=8192 lam_rel=0.01: test_bpb=4.6533 chosen_logit_scale=24
DIAG Muon features + post-hoc ridge head S=65536 lam_rel=0.01: test_bpb=4.6274 chosen_logit_scale=24
DIAG Muon features + post-hoc ridge head S=65536 lam_rel=0.0001: test_bpb=4.6280 chosen_logit_scale=24
DIAG Muon features + post-hoc ridge head S=65536 lam_rel=1: test_bpb=4.8528 chosen_logit_scale=24
```
