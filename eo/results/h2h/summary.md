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
| olmo_student128 | 128 | 0.1 | 0.8549 | 0.6685 | 0.3831 | true |
| olmo_student64 | 64 | 0.1 | 0.6595 | 0.6486 | 0.2287 | true |
| majority class (index 3) | - | - | - | 0.0030 | 0.0020 | - |

### Ablation: features not standardised (same lambda grid and selection)

| features | chosen lambda | test accuracy | test macro-F1 |
|---|---|---|---|
| raw_pixel_meanstd | 0.1 | 0.4849 | 0.2008 |
| vit_untrained | 0.1 | 0.4055 | 0.2251 |
| olmo_student128 | 0.1 | 0.6819 | 0.4179 |
| olmo_student64 | 0.1 | 0.6534 | 0.2349 |

## MAE pretraining

Skipped in this run: `--olmo-dir` replaces the MAE with OlmoEarth features.

## Network

Not reported: `eofold::io` does not expose the request or byte counters for `read_window` or `read_bands`.

## Commands

```text
cargo build --release --example eo_probe
cargo run --release --example eo_probe -- --data-only
cargo run --release --example eo_probe -- --mae-secs 900 > results/run.log 2>&1
(this run) eo_probe target/release/examples/eo_probe --olmo-dir /tmp/claude-0/-home-user/9a141e9a-2e3b-591b-882f-e0535e7e065d/scratchpad/olmo/feats
```
