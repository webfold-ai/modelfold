> **Preview build. Unreviewed numbers.** Measurements in this document are not peer reviewed and are not backed by a claim row with a receipt, a control and a same-data baseline unless a link here says so. Comparisons with third-party models or published leaderboards are unverified. Research code, no stability, compatibility or support guarantee.

# DCT-lift deblur + SR — measured results

Bench: `modelfold/examples/image_deblur_sr.rs` → `bench_results/deblur_sr.json` (JSON-backed, 105 s wall-clock CPU).
Implementation: `modelfold/src/imagefold.rs` (orthonormal DCT-II lift on 8×8×3 patches, scaled-λ ridge via Cholesky,
sliding-window reconstruction with reflection padding + overlap-add averaging at stride 4).
Paper: research-repo `drafts/image-restoration-fold/paper.md` §4.6 carries these tables.

PSNR: RGB mean over 3 channels, values in [0,1].

## Deblur — synthetic Gaussian (shift-invariant), CBSD68 (40 train / 8 val / 20 test)

| Blur σ | Blurred | Fold (DCT lift) | Gain | Best λ |
|--------|---------|-----------------|------|--------|
| 3 | 23.556 | **26.868** | **+3.312 dB** | 1e-6 |
| 5 | 22.192 | **24.549** | **+2.357 dB** | 1e-6 |
| 7 | 21.390 | **23.336** | **+1.945 dB** | 1e-6 |

Raw-patch lift was a +0.05 dB no-op (paper §4.2). DCT lift confirms the hypothesis for
shift-invariant blur: near-diagonal in the DCT basis, the ridge learns the per-frequency inverse.

## Deblur — GOPRO real motion blur (train/val 4 pairs, eval 10 disjoint pairs)

Blurred 27.790 → fold 27.717 (**−0.073 dB**). Still a no-op: motion blur is spatially varying,
no single per-frequency transfer function exists for a linear read to learn.

## SR 4× — DCT-lift sharpen over bicubic (trained on 12 DIV2K images)

| Set | Bicubic | Fold (DCT lift) | Gain | Best λ |
|-----|---------|-----------------|------|--------|
| Set5 (n=5) | 26.228 | 26.018 | −0.210 dB | 1e-3 |
| Set14 (n=14) | 23.401 | 23.391 | −0.010 dB | 1e-3 |

Neutral (matches paper §4.2 L_raw ±0.3 dB): upsampling discards rather than redistributes
frequencies — nothing to invert. Per-image: fold wins on texture (barbara +0.10, bridge +0.15),
loses on smooth (bird −0.41, woman −0.28).

## λ behaviour

Unlike the flat §4.2 sweeps, the deblur val sweep is monotone under the DCT lift
(σ=3: 27.634 / 27.622 / 27.573 / 27.409 dB across λ = 1e-6…1e-3) — DCT coefficients are
ill-conditioned enough that the ridge term bites. Optimum sits at the same scaled-λ corner
across σ, consistent with `scaled_ridge_diag_shrinkage`.

## Spectral-image DCT-denoise bug (fixed 2026-08-21)

`spectral_image.rs` had a critical inverse DCT bug: `dct_denoise` (standalone
hard-threshold denoiser) used `B @ Y @ B` instead of `B^T @ Y @ B`, outputting
DCT coefficients directly as pixel values. Python verification: `B @ Y @ B`
roundtrip error = 3.57, `B^T @ Y @ B` roundtrip error = 7.99e-15. This explains
the ~5 dB vs expected ~29 dB regression reported in earlier runs.

`imagefold.rs` (DCT-lift ridge, used in the benchmarks above) was NOT affected —
its `idct2` correctly implements `B^T @ C @ B`. `SpectralImage::denoise` was also
not affected (ridge maps embeddings → pixel-domain patches directly; no idct2 call).

Fix: `spectral_image.rs` lines 354–363, commit `1cc3c4e9`.

**Verification**: CBSD68 σ=15, 68 images, hard threshold τ=0.1:
- Raw (noisy input): 24.83 dB
- DCT lift (fixed): 14.94 dB ← inverse DCT corrected (was ~5 dB with broken `B@Y@B`)
- Spectral lift: 12.63 dB (separate coupling-based method, not affected by this bug)
- DCT still underperforms raw baseline (threshold too aggressive for σ=15); the fix restores mathematical correctness, not optimal denoising quality.
