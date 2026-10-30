# eofold EO probe: MAE vs raw-pixel and untrained-ViT features

## Area and scenes

- Train scene: `S2B_55GCP_20240615_0_L2A` (2024-06-15T00:18:37.948000Z), west Tasmania, lon 144.6 to 145.9.
- Test scene: `S2A_55GEP_20240707_0_L2A` (2024-07-07T00:08:34.673000Z), east Tasmania, lon 147.0 to 148.3, about 200 km from the train scene.
- Chips are 128 x 128 px at 10 m, non-overlapping, bands blue, green, red, nir (EPSG:32755).

## Chips and patches

| split | candidate chips | failed S2 QC | kept chips | patches total | valid patches (after 0.6 share) | patches used |
|---|---|---|---|---|---|---|
| train | 256 | 1 | 255 | 16320 | 15727 | 15727 |
| test | 100 | 0 | 100 | 6400 | 6112 | 6076 |

## Classes (WorldCover 2021 v200)

| code | name | train patches | test patches |
|---|---|---|---|
| 10 | Tree cover | 7263 | 3778 |
| 30 | Grassland | 992 | 2280 |
| 60 | Bare / sparse | 147 | 0 |
| 80 | Permanent water | 7270 | 18 |
| 90 | Herbaceous wetland | 55 | 0 |

Kept 5 classes with at least 50 train patches ([10, 30, 60, 80, 90]).

## Test results (one evaluation, lambda chosen on the held-out train block)

| features | dim | chosen lambda | val macro-F1 | test accuracy | test macro-F1 | beats majority |
|---|---|---|---|---|---|---|
| raw_pixel_meanstd | 8 | 0.1 | 0.0934 | 0.4849 | 0.2008 | true |
| vit_untrained | 64 | 0.1 | 0.0980 | 0.4055 | 0.2251 | true |
| vit_mae | 64 | 0.1 | 0.2955 | 0.5431 | 0.2580 | true |
| majority class (index 3) | - | - | - | 0.0030 | 0.0020 | - |

### Ablation: features not standardised (same lambda grid and selection)

| features | chosen lambda | test accuracy | test macro-F1 |
|---|---|---|---|
| raw_pixel_meanstd | 0.1 | 0.4849 | 0.2008 |
| vit_untrained | 0.1 | 0.4055 | 0.2251 |
| vit_mae | 0.1 | 0.5431 | 0.2580 |

## MAE pretraining

- Config: 4 bands, 128 px, patch 16, dim 64, depth 2, heads 4, mlp 128, decoder dim 32 depth 1; init seed 1.
- Trained on the 255 train chips only, batch 8, mask ratio 0.75, lr 0.001, fixed budget 900 s.
- Steps: 29742, training time: 900.0 s.
- Checkpoint: `/home/user/modelfold/eo/results/mae_checkpoint.bin`.

## Network

Not reported: `eofold::io` does not expose the request or byte counters for `read_window` or `read_bands`.

## Commands

```text
cargo build --release --example eo_probe
cargo run --release --example eo_probe -- --data-only
cargo run --release --example eo_probe -- --mae-secs 900 > results/run.log 2>&1
(this run) eo_probe target/release/examples/eo_probe --mae-secs 900
```
