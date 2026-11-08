# eofold EO probe: OlmoEarth-v1.3-Base vs MAE, raw-pixel and untrained-ViT features

Same chips, splits, 16 px patches, ridge probe and lambda selection as `results/summary.md`
(run with `--olmo-dir`, so the MAE was not retrained: `--mae-secs 0` and its row is omitted).

## Model and inputs

- OlmoEarth-v1.3-Base (`allenai/OlmoEarth-v1_3-Base`, 196M parameters), code from `allenai/olmoearth_pretrain` at `13ca06f`.
- Input per chip: all 12 Sentinel-2 L2A bands in OlmoEarth's band order, 128 x 128 px at 10 m, one timestamp (train 2024-06-15, test 2024-07-07).
  20 m and 60 m bands are read on their own grid and upsampled to 10 m by nearest neighbour.
- Reflectance = DN / 10000 (the predefined normalisation). The stored DN carry no +1000 BOA offset in these COGs: the mean NIR is 1007 and red 114 on a 44 %-water scene.
- Encoder patch size 4 (4 px tokens); `student_location_tokens` (128-d, and its first 64 dims) averaged over the 4 x 4 tokens inside each 16 px patch.

## Test results (lambda chosen on the held-out train block; standardised features)

| features | dim | chosen lambda | test accuracy | test macro-F1 | beats majority |
|---|---|---|---|---|---|
| raw_pixel_meanstd | 8 | 0.1 | 0.4849 | 0.2008 | true |
| vit_untrained | 64 | 0.1 | 0.4055 | 0.2251 | true |
| olmo_student128 | 128 | 0.1 | 0.6685 | 0.3831 | true |
| olmo_student64 | 64 | 0.1 | 0.6486 | 0.2287 | true |

### Ablation: features not standardised (same lambda grid and selection)

| features | test accuracy | test macro-F1 |
|---|---|---|
| raw_pixel_meanstd | 0.4849 | 0.2008 |
| vit_untrained | 0.4055 | 0.2251 |
| olmo_student128 | 0.6819 | 0.4179 |
| olmo_student64 | 0.6534 | 0.2349 |

## Caveats

- One run. Inference and the probe are deterministic, but there is no seed or split variance estimate. The test set has 100 chips: 6,076 patches in only three classes present (tree cover 3,778, grassland 2,280, water 18), so macro-F1 is noisy.
- Not architecture- or data-matched with the MAE: OlmoEarth sees 12 bands and a large pretraining run; the MAE in `results/summary.md` saw 4 bands and trained for 15 minutes on 255 chips. The MAE row is from that run, under the same probe code.
- The 20 m and 60 m bands are nearest-neighbour upsampled; OlmoEarth's own pipeline may resample differently.

## Commands

```text
cargo run --release --example eo_probe -- --dump-s2-12 <dir>
python scripts/olmo_extract.py <dir> <feats-dir> <olmoearth-ckpt-dir>
cargo run --release --example eo_probe -- --olmo-dir <feats-dir> --mae-secs 0
```
