//! MSX knee-MRI study formats and feature extraction.
//!
//! This module owns the domain geometry, binary readers, hand-engineered MRI
//! features, and the parallel random-feature pass. Generic evaluation,
//! clustering, and ridge primitives remain in their canonical crate modules.

use crate::arch::foldnet::RandomLayer;
use crate::cast::moments::MomentAccum;
use crate::quant::veccode::VecCodebook;
use rayon::prelude::*;
use std::fs;

/// Number of MRI acquisition planes in each study.
pub const PLANES: usize = 3;
/// Width and height of each square raw slice.
pub const HW: usize = 256;
/// Number of stored MSXF2 features per slice.
pub const F_SLICE: usize = 10;
/// Number of slices retained per plane by [`crop_slice_block`].
pub const MAX_SLICES: usize = 32;
/// Number of features returned by [`aggregates`].
pub const N_AGG: usize = 72;
/// Number of MSX model channels used by the original experiment geometry.
pub const N_MSX: usize = 16;
/// Width of a cropped slice block followed by its aggregate block.
pub const TOTAL_FEATURES: usize = MAX_SLICES * F_SLICE * PLANES + N_AGG;
/// Region grid width used by [`slice_features`].
pub const GRID: usize = 16;
/// Number of rich features extracted from one raw slice.
pub const FEAT_D: usize = GRID * GRID + 7;
/// Input width of the whole-slice random projection.
pub const RAND_IN: usize = HW * HW;
/// Default random projection width, overridden by `MSX_RAND_D` at runtime.
pub const RAND_D: usize = 1024;
/// Seed for the deterministic random projection.
pub const SEED: u64 = 42;
/// Maximum number of learned vector codes per plane.
pub const CODES: usize = 16;
/// Number of plane-by-position contexts.
pub const N_CTX: usize = PLANES * 8;
/// Default width of the three-plane aligned representation.
pub const ALIGN_D: usize = PLANES * RAND_D;

const MSXS1_HEADER: usize = 9;
const MSXF2_HEADER: usize = 13;

fn checked_header<'a>(data: &'a [u8], magic: &[u8; 5], header: usize, path: &str) -> &'a [u8] {
    assert!(data.len() >= header, "truncated header in {path}");
    assert_eq!(&data[..5], magic, "bad magic in {path}");
    data
}

fn take<'a>(data: &'a [u8], off: &mut usize, len: usize, path: &str) -> &'a [u8] {
    let end = off.checked_add(len).expect("binary offset overflow");
    assert!(end <= data.len(), "truncated record in {path}");
    let bytes = &data[*off..end];
    *off = end;
    bytes
}

/// Read the MSXS1 raw-slice layout.
///
/// The result is indexed as `studies[study][plane][slice * HW * HW + pixel]`.
#[must_use]
pub fn read_slices(path: &str) -> Vec<Vec<Vec<u8>>> {
    let data = fs::read(path).expect("read slices.bin");
    checked_header(&data, b"MSXS1", MSXS1_HEADER, path);
    let n = u32::from_le_bytes(data[5..9].try_into().unwrap()) as usize;
    let mut off = MSXS1_HEADER;
    let mut studies = Vec::with_capacity(n);
    for _ in 0..n {
        let counts = take(&data, &mut off, PLANES, path);
        let mut planes = Vec::with_capacity(PLANES);
        for &count in counts {
            let len = usize::from(count)
                .checked_mul(RAND_IN)
                .expect("raw plane length overflow");
            planes.push(take(&data, &mut off, len, path).to_vec());
        }
        studies.push(planes);
    }
    assert_eq!(off, data.len(), "trailing bytes in {path}");
    studies
}

/// Read only the per-study labels from an MSXF2 feature file.
#[must_use]
pub fn load_labels(path: &str) -> Vec<u8> {
    let data = fs::read(path).expect("read feature file");
    checked_header(&data, b"MSXF2", MSXF2_HEADER, path);
    let n = u32::from_le_bytes(data[5..9].try_into().unwrap()) as usize;
    let width = u32::from_le_bytes(data[9..13].try_into().unwrap()) as usize;
    assert_eq!(width, F_SLICE, "unexpected MSXF2 feature width in {path}");
    let mut off = MSXF2_HEADER;
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let record = take(&data, &mut off, 1 + PLANES, path);
        labels.push(record[0]);
        let values = record[1..]
            .iter()
            .map(|&count| usize::from(count))
            .sum::<usize>()
            .checked_mul(F_SLICE * size_of::<f32>())
            .expect("feature record length overflow");
        take(&data, &mut off, values, path);
    }
    assert_eq!(off, data.len(), "trailing bytes in {path}");
    labels
}

/// Read labels and per-slice features from an MSXF2 feature file.
#[must_use]
pub fn load_features(path: &str) -> Vec<Study> {
    let data = fs::read(path).expect("read feature file");
    checked_header(&data, b"MSXF2", MSXF2_HEADER, path);
    let n = u32::from_le_bytes(data[5..9].try_into().unwrap()) as usize;
    let width = u32::from_le_bytes(data[9..13].try_into().unwrap()) as usize;
    assert_eq!(width, F_SLICE, "unexpected MSXF2 feature width in {path}");
    let mut off = MSXF2_HEADER;
    let mut studies = Vec::with_capacity(n);
    for _ in 0..n {
        let record = take(&data, &mut off, 1 + PLANES, path);
        let label = record[0];
        let counts = [
            usize::from(record[1]),
            usize::from(record[2]),
            usize::from(record[3]),
        ];
        let mut planes: [Vec<f32>; PLANES] = std::array::from_fn(|_| Vec::new());
        for (plane, &count) in planes.iter_mut().zip(&counts) {
            let values = count
                .checked_mul(F_SLICE)
                .expect("feature plane length overflow");
            let bytes = take(
                &data,
                &mut off,
                values
                    .checked_mul(size_of::<f32>())
                    .expect("feature byte length overflow"),
                path,
            );
            plane.reserve(values);
            for bytes in bytes.chunks_exact(size_of::<f32>()) {
                plane.push(f32::from_le_bytes(bytes.try_into().unwrap()));
            }
        }
        studies.push(Study { label, planes });
    }
    assert_eq!(off, data.len(), "trailing bytes in {path}");
    studies
}

/// One labeled MRI study containing slice-major features for three planes.
#[derive(Clone, Debug, PartialEq)]
pub struct Study {
    /// Binary study label.
    pub label: u8,
    /// Slice-major MSXF2 features for each acquisition plane.
    pub planes: [Vec<f32>; PLANES],
}

impl Study {
    /// Number of feature slices in plane `p`.
    #[must_use]
    pub fn slices(&self, p: usize) -> usize {
        self.planes[p].len() / F_SLICE
    }

    /// Feature `feature` of slice `slice` in plane `p`.
    #[inline]
    #[must_use]
    pub fn f(&self, p: usize, slice: usize, feature: usize) -> f32 {
        self.planes[p][slice * F_SLICE + feature]
    }
}

/// Extract region means, global moments, and knee-MRI signal channels from one raw slice.
///
/// The output is `GRID * GRID` region means followed by mean, standard deviation,
/// skewness, excess kurtosis, bright-pixel fraction, left/right asymmetry, and
/// center-to-global intensity ratio.
pub fn slice_features(px: &[u8], out: &mut [f32]) {
    assert_eq!(out.len(), FEAT_D);
    assert_eq!(px.len(), RAND_IN);
    let region_px = HW / GRID;
    let mut moments = MomentAccum::new();
    let mut region = vec![0.0f64; GRID * GRID];
    for y in 0..HW {
        for x in 0..HW {
            let value = f64::from(px[y * HW + x]);
            region[(y / region_px) * GRID + x / region_px] += value;
            moments.add(value);
        }
    }

    let mean = moments.mean();
    let sd = moments.std().max(1e-9);
    let (mut bright, mut asymmetry, mut center, mut center_n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for y in 0..HW {
        for x in 0..HW {
            let value = f64::from(px[y * HW + x]);
            if value > mean + 1.5 * sd {
                bright += 1.0;
            }
            if x < HW / 2 {
                asymmetry += value;
            } else {
                asymmetry -= value;
            }
            if (96..160).contains(&x) {
                center += value;
                center_n += 1.0;
            }
        }
    }

    for (dst, sum) in out[..GRID * GRID].iter_mut().zip(region) {
        *dst = (sum / (region_px * region_px) as f64) as f32;
    }
    out[GRID * GRID] = mean as f32;
    out[GRID * GRID + 1] = sd as f32;
    out[GRID * GRID + 2] = moments.skewness() as f32;
    out[GRID * GRID + 3] = moments.kurtosis() as f32;
    out[GRID * GRID + 4] = (bright / RAND_IN as f64) as f32;
    out[GRID * GRID + 5] = (asymmetry / RAND_IN as f64 / sd) as f32;
    out[GRID * GRID + 6] = (center / center_n.max(1.0) / mean.abs().max(1e-6)) as f32;
}

/// The MSXF2 per-slice hand features (the framework's `F_SLICE = 10`): mean, std, skew,
/// kurtosis, min, max, p95, bright-fraction (> mean + 1.5 sd), left-right asymmetry, and the
/// center-periphery ratio. The DICOM→MSXF2 ingest contract — mirrors the original
/// `extract_features.py` definitions so `msx_bench`'s readers consume identical files.
#[must_use]
pub fn hand_features_10(px: &[u8]) -> [f32; F_SLICE] {
    let n = px.len() as f64;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut sum3 = 0.0f64;
    let mut sum4 = 0.0f64;
    let (mut mn, mut mx) = (u8::MAX, 0u8);
    for &v in px {
        let f = f64::from(v);
        sum += f;
        sum2 += f * f;
        sum3 += f * f * f;
        sum4 += f * f * f * f;
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let mean = sum / n;
    let variance = (sum2 / n - mean * mean).max(1e-18);
    let sd = variance.sqrt().max(1e-9);
    let skew = if sd > 1e-12 {
        ((sum3 / n - 3.0 * mean * variance - mean.powi(3)) / (sd * sd * sd))
    } else {
        0.0
    };
    let kurt = if sd > 1e-12 {
        (sum4 / n - 4.0 * mean * (sum3 / n) + 6.0 * mean * mean * variance + 3.0 * mean.powi(4))
            / (variance * variance)
            - 3.0
    } else {
        0.0
    };
    // p95 via a partial histogram of the 256 levels.
    let mut hist = [0usize; 256];
    for &v in px {
        hist[v as usize] += 1;
    }
    let target = (n * 0.95).ceil() as usize;
    let mut acc = 0usize;
    let mut p95 = 0u8;
    for (level, count) in hist.iter().enumerate() {
        acc += count;
        if acc >= target {
            p95 = level as u8;
            break;
        }
    }
    let threshold = mean + 1.5 * sd;
    let mut bright = 0.0f64;
    let mut asym = 0.0f64;
    let mut center = 0.0f64;
    let mut center_n = 0.0f64;
    let half = px.len() / 2;
    for (i, &v) in px.iter().enumerate() {
        let f = f64::from(v);
        if f > threshold {
            bright += 1.0;
        }
        if i < half {
            asym += f;
        } else {
            asym -= f;
        }
        if (i % 256) >= 64 && (i % 256) < 192 {
            center += f;
            center_n += 1.0;
        }
    }
    [
        mean as f32,
        sd as f32,
        skew as f32,
        kurt as f32,
        f32::from(mn),
        f32::from(mx),
        f32::from(p95),
        (bright / n) as f32,
        (asym / n / sd) as f32,
        (center / center_n.max(1.0) / mean.abs().max(1e-6)) as f32,
    ]
}

/// Population z-score a raw slice into an equally sized `f32` buffer.
pub fn slice_zscore(px: &[u8], out: &mut [f32]) {
    assert_eq!(px.len(), out.len());
    let mut moments = MomentAccum::new();
    for &value in px {
        moments.add(f64::from(value));
    }
    let mean = moments.mean();
    let sd = moments.std().max(1e-9);
    for (dst, &value) in out.iter_mut().zip(px) {
        *dst = ((f64::from(value) - mean) / sd) as f32;
    }
}

fn col_mean(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| f64::from(x)).sum::<f64>() / xs.len().max(1) as f64
}

fn col_std(xs: &[f32]) -> f64 {
    let mean = col_mean(xs);
    let variance = xs
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / xs.len().max(1) as f64;
    variance.max(0.0).sqrt()
}

/// Compute 72 study-level aggregates.
///
/// Each plane contributes mean and population standard deviation for every
/// stored slice feature, mean adjacent-slice intensity delta, normalized peak
/// positions for bright fraction and absolute asymmetry, and profile entropy.
#[must_use]
pub fn aggregates(study: &Study) -> Vec<f64> {
    let mut out = Vec::with_capacity(N_AGG);
    for p in 0..PLANES {
        let slices = study.slices(p);
        for feature in 0..F_SLICE {
            let values: Vec<f32> = (0..slices)
                .map(|slice| study.f(p, slice, feature))
                .collect();
            out.push(col_mean(&values));
            out.push(col_std(&values));
        }

        let delta = (1..slices)
            .map(|slice| f64::from((study.f(p, slice, 0) - study.f(p, slice - 1, 0)).abs()))
            .sum::<f64>();
        out.push(if slices > 1 {
            delta / (slices - 1) as f64
        } else {
            0.0
        });

        let (mut bright_i, mut bright_v) = (0, f32::MIN);
        let (mut asym_i, mut asym_v) = (0, f32::MIN);
        for slice in 0..slices {
            let bright = study.f(p, slice, 7);
            let asymmetry = study.f(p, slice, 8).abs();
            if bright > bright_v {
                bright_v = bright;
                bright_i = slice;
            }
            if asymmetry > asym_v {
                asym_v = asymmetry;
                asym_i = slice;
            }
        }
        out.push(if slices > 1 {
            bright_i as f64 / (slices - 1) as f64
        } else {
            0.0
        });
        out.push(if slices > 1 {
            asym_i as f64 / (slices - 1) as f64
        } else {
            0.0
        });

        let mut bins = [0u32; 8];
        for slice in 0..slices {
            let value = f64::from(study.f(p, slice, 0));
            let bin = (value.clamp(0.0, 1.0) * 7.999).floor() as usize;
            bins[bin.min(7)] += 1;
        }
        let entropy = bins
            .iter()
            .filter(|&&count| count > 0)
            .map(|&count| {
                let probability = f64::from(count) / slices.max(1) as f64;
                -probability * probability.ln()
            })
            .sum::<f64>();
        out.push(entropy / 8.0f64.ln());
    }
    debug_assert_eq!(out.len(), N_AGG);
    out
}

/// Center-crop every plane to [`MAX_SLICES`] and zero-pad short planes.
#[must_use]
pub fn crop_slice_block(study: &Study) -> Vec<f32> {
    let mut out = Vec::with_capacity(MAX_SLICES * F_SLICE * PLANES);
    for p in 0..PLANES {
        let slices = study.slices(p);
        let start = slices.saturating_sub(MAX_SLICES) / 2;
        for i in 0..MAX_SLICES {
            for feature in 0..F_SLICE {
                out.push(if start + i < slices {
                    study.f(p, start + i, feature)
                } else {
                    0.0
                });
            }
        }
    }
    out
}

/// Return the per-plane means of slice features 0 and 1 as a six-feature control.
#[must_use]
pub fn control_features(study: &Study) -> Vec<f64> {
    (0..PLANES * 2)
        .map(|index| {
            let p = index / 2;
            let feature = index % 2;
            let values: Vec<f32> = (0..study.slices(p))
                .map(|slice| study.f(p, slice, feature))
                .collect();
            col_mean(&values)
        })
        .collect()
}

/// Output of [`one_pass_features`].
pub struct PassOut {
    /// Seeded whole-slice projection used by the pass.
    pub layer: RandomLayer,
    /// Per-plane codebooks fit to projected slices.
    pub codebook: Vec<VecCodebook>,
    /// Slice-major projected features indexed by study and plane.
    pub study_features: Vec<Vec<Vec<f32>>>,
    /// Per-context sums, each exactly [`rand_dim`](Self::rand_dim) wide.
    pub ctx_sum: Vec<Vec<f64>>,
    /// Number of slices accumulated into each context.
    pub ctx_cnt: Vec<u64>,
    /// Runtime-selected random projection width.
    pub rand_dim: usize,
}

impl PassOut {
    /// Mean-and-max pool this pass using its runtime projection width.
    #[must_use]
    pub fn study_pools(&self) -> Vec<f32> {
        study_pools(&self.study_features, self.rand_dim)
    }
}

#[inline]
fn ctx_id(plane: usize, slices: usize, slice: usize) -> usize {
    let position = slice
        .saturating_mul(8)
        .checked_div(slices)
        .unwrap_or(0)
        .min(7);
    plane * 8 + position
}

/// Run the parallel whole-slice feature pass using `MSX_RAND_D` or [`RAND_D`].
#[must_use]
pub fn one_pass_features(train: &[Vec<Vec<u8>>]) -> PassOut {
    let rand_dim = std::env::var("MSX_RAND_D")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(RAND_D);
    one_pass_features_with_dim(train, rand_dim)
}

/// Run the parallel whole-slice feature pass with an explicit projection width.
///
/// Selecting the width once and threading it through every buffer and index
/// keeps non-default `MSX_RAND_D` runs dimensionally coherent.
#[must_use]
pub fn one_pass_features_with_dim(train: &[Vec<Vec<u8>>], rand_dim: usize) -> PassOut {
    assert!(rand_dim > 0, "random projection width must be positive");
    assert!(!train.is_empty(), "at least one training study is required");
    let layer = RandomLayer::new(RAND_IN, rand_dim, SEED);
    let workers = rayon::current_num_threads().max(1);
    let chunk = (train.len() / workers).max(1);
    let shards: Vec<ShardOut> = train
        .par_chunks(chunk)
        .map(|studies| pass_chunk(studies, &layer, rand_dim))
        .collect();

    let mut study_features = vec![vec![Vec::new(); PLANES]; train.len()];
    let mut flat = vec![Vec::new(); PLANES];
    let mut ctx_sum = vec![vec![0.0f64; rand_dim]; N_CTX];
    let mut ctx_cnt = vec![0u64; N_CTX];
    let mut study_offset = 0;
    for shard in shards {
        let ShardOut {
            study_features: shard_features,
            flat: shard_flat,
            ctx_sum: shard_ctx_sum,
            ctx_cnt: shard_ctx_cnt,
        } = shard;
        let shard_studies = shard_features.len() / PLANES;
        for (index, features) in shard_features.into_iter().enumerate() {
            study_features[study_offset + index / PLANES][index % PLANES] = features;
        }
        study_offset += shard_studies;
        for (dst, source) in flat.iter_mut().zip(shard_flat) {
            dst.extend(source);
        }
        for context in 0..N_CTX {
            for (sum, &value) in ctx_sum[context].iter_mut().zip(&shard_ctx_sum[context]) {
                *sum += value;
            }
            ctx_cnt[context] += shard_ctx_cnt[context];
        }
    }

    let codebook = flat
        .iter()
        .map(|features| {
            assert!(
                !features.is_empty(),
                "every plane needs at least one training slice"
            );
            VecCodebook::fit(features, rand_dim, CODES, 12)
        })
        .collect();
    PassOut {
        layer,
        codebook,
        study_features,
        ctx_sum,
        ctx_cnt,
        rand_dim,
    }
}

struct ShardOut {
    study_features: Vec<Vec<f32>>,
    flat: Vec<Vec<f32>>,
    ctx_sum: Vec<Vec<f64>>,
    ctx_cnt: Vec<u64>,
}

fn pass_chunk(studies: &[Vec<Vec<u8>>], layer: &RandomLayer, rand_dim: usize) -> ShardOut {
    let mut zscore = vec![0.0f32; RAND_IN];
    let mut study_features = (0..studies.len() * PLANES)
        .map(|_| Vec::new())
        .collect::<Vec<_>>();
    let mut flat = vec![Vec::new(); PLANES];
    let mut ctx_sum = vec![vec![0.0f64; rand_dim]; N_CTX];
    let mut ctx_cnt = vec![0u64; N_CTX];
    for (study_index, study) in studies.iter().enumerate() {
        assert_eq!(
            study.len(),
            PLANES,
            "each raw study must contain three planes"
        );
        for p in 0..PLANES {
            let plane = &study[p];
            assert_eq!(
                plane.len() % RAND_IN,
                0,
                "raw plane must contain complete slices"
            );
            let slices = plane.len() / RAND_IN;
            if slices == 0 {
                continue;
            }
            let mut batch = Vec::with_capacity(slices * RAND_IN);
            let mut contexts = Vec::with_capacity(slices);
            for slice in 0..slices {
                let px = &plane[slice * RAND_IN..(slice + 1) * RAND_IN];
                slice_zscore(px, &mut zscore);
                batch.extend_from_slice(&zscore);
                contexts.push(ctx_id(p, slices, slice));
            }
            let features = layer.map(&batch, slices);
            for (slice, &context) in contexts.iter().enumerate() {
                let row = &features[slice * rand_dim..(slice + 1) * rand_dim];
                for (sum, &value) in ctx_sum[context].iter_mut().zip(row) {
                    *sum += f64::from(value);
                }
                ctx_cnt[context] += 1;
                study_features[study_index * PLANES + p].extend_from_slice(row);
                flat[p].extend_from_slice(row);
            }
        }
    }
    ShardOut {
        study_features,
        flat,
        ctx_sum,
        ctx_cnt,
    }
}

/// Mean-and-max pool projected slices for every study and plane.
///
/// `study_features[study][plane]` must be slice-major with rows of
/// `feature_dim`. Empty planes produce two zero rows.
#[must_use]
pub fn study_pools(study_features: &[Vec<Vec<f32>>], feature_dim: usize) -> Vec<f32> {
    assert!(feature_dim > 0, "feature width must be positive");
    let row_width = PLANES * 2 * feature_dim;
    let mut out = Vec::with_capacity(study_features.len() * row_width);
    for study in study_features {
        assert_eq!(study.len(), PLANES, "each study must contain three planes");
        for plane in study {
            assert_eq!(
                plane.len() % feature_dim,
                0,
                "plane features must contain complete rows"
            );
            let slices = plane.len() / feature_dim;
            if slices == 0 {
                out.resize(out.len() + 2 * feature_dim, 0.0);
                continue;
            }
            for feature in 0..feature_dim {
                let sum = (0..slices)
                    .map(|slice| f64::from(plane[slice * feature_dim + feature]))
                    .sum::<f64>();
                out.push((sum / slices as f64) as f32);
            }
            for feature in 0..feature_dim {
                let maximum = (0..slices)
                    .map(|slice| plane[slice * feature_dim + feature])
                    .fold(f32::MIN, f32::max);
                out.push(maximum);
            }
        }
    }
    out
}

/// Count complete raw slices across all planes in a study.
#[must_use]
pub fn slices_per_study(study: &[Vec<u8>]) -> usize {
    study.iter().map(|plane| plane.len() / RAND_IN).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    fn temp_file(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("modelfold_msx_{tag}_{}_{}", std::process::id(), id));
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        path
    }

    #[test]
    fn reads_msxs1_counts_and_plane_bytes() {
        let mut bytes = b"MSXS1".to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 0, 0]);
        bytes.extend((0..RAND_IN).map(|i| (i % 251) as u8));
        let path = temp_file("slices", &bytes);

        let studies = read_slices(path.to_str().unwrap());
        assert_eq!(studies.len(), 1);
        assert_eq!(
            studies[0].iter().map(Vec::len).collect::<Vec<_>>(),
            [RAND_IN, 0, 0]
        );
        assert_eq!(studies[0][0][RAND_IN - 1], ((RAND_IN - 1) % 251) as u8);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn reads_msxf2_labels_and_little_endian_features() {
        let mut bytes = b"MSXF2".to_vec();
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(F_SLICE as u32).to_le_bytes());
        bytes.extend_from_slice(&[1, 1, 0, 0]);
        for value in 0..F_SLICE {
            bytes.extend_from_slice(&(value as f32 + 0.25).to_le_bytes());
        }
        bytes.extend_from_slice(&[0, 0, 1, 0]);
        for value in 0..F_SLICE {
            bytes.extend_from_slice(&(-(value as f32) - 0.5).to_le_bytes());
        }
        let path = temp_file("features", &bytes);

        assert_eq!(load_labels(path.to_str().unwrap()), [1, 0]);
        let studies = load_features(path.to_str().unwrap());
        assert_eq!(studies[0].slices(0), 1);
        assert_eq!(studies[0].f(0, 0, 3), 3.25);
        assert_eq!(studies[1].slices(1), 1);
        assert_eq!(studies[1].f(1, 0, 9), -9.5);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_invalid_binary_magic() {
        let path = temp_file("bad_magic", b"WRONG\0\0\0\0");
        let result = std::panic::catch_unwind(|| read_slices(path.to_str().unwrap()));
        assert!(result.is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn constant_slice_features_and_zscore_are_deterministic() {
        let pixels = vec![10u8; RAND_IN];
        let mut features = vec![f32::NAN; FEAT_D];
        slice_features(&pixels, &mut features);
        assert!(features[..GRID * GRID].iter().all(|&value| value == 10.0));
        assert_eq!(
            &features[GRID * GRID..],
            &[10.0, 1e-9, 0.0, 0.0, 0.0, 0.0, 1.0]
        );

        let mut normalized = vec![1.0; pixels.len()];
        slice_zscore(&pixels, &mut normalized);
        assert!(normalized.iter().all(|&value| value == 0.0));
    }

    fn synthetic_study() -> Study {
        let mut row0 = [0.0f32; F_SLICE];
        let mut row1 = [0.0f32; F_SLICE];
        row0[0] = 0.0;
        row1[0] = 1.0;
        row0[1] = 2.0;
        row1[1] = 4.0;
        row0[7] = 0.2;
        row1[7] = 0.8;
        row0[8] = -0.9;
        row1[8] = 0.1;
        let plane = [row0.as_slice(), row1.as_slice()].concat();
        Study {
            label: 1,
            planes: [plane.clone(), plane.clone(), plane],
        }
    }

    #[test]
    fn aggregate_crop_and_control_features_match_synthetic_study() {
        let study = synthetic_study();
        let values = aggregates(&study);
        assert_eq!(values.len(), N_AGG);
        for p in 0..PLANES {
            let base = p * (N_AGG / PLANES);
            assert_eq!(&values[base..base + 4], &[0.5, 0.5, 3.0, 1.0]);
            assert_eq!(values[base + 20], 1.0);
            assert_eq!(values[base + 21], 1.0);
            assert_eq!(values[base + 22], 0.0);
            assert!((values[base + 23] - 1.0 / 3.0).abs() < 1e-12);
        }
        assert_eq!(control_features(&study), [0.5, 3.0, 0.5, 3.0, 0.5, 3.0]);

        let cropped = crop_slice_block(&study);
        assert_eq!(cropped.len(), MAX_SLICES * F_SLICE * PLANES);
        assert_eq!(&cropped[..2 * F_SLICE], &study.planes[0]);
        assert!(cropped[2 * F_SLICE..MAX_SLICES * F_SLICE]
            .iter()
            .all(|&value| value == 0.0));
    }

    #[test]
    fn runtime_width_is_coherent_through_parallel_pass_and_pooling() {
        let plane = vec![7u8; RAND_IN];
        let train = vec![vec![plane.clone(), plane.clone(), plane]];
        let pass = one_pass_features_with_dim(&train, 3);

        assert_eq!(pass.rand_dim, 3);
        assert!(pass.ctx_sum.iter().all(|row| row.len() == 3));
        assert_eq!(
            pass.codebook
                .iter()
                .map(VecCodebook::dim)
                .collect::<Vec<_>>(),
            [3, 3, 3]
        );
        assert!(pass.study_features[0]
            .iter()
            .all(|features| features.len() == 3));
        assert_eq!(pass.ctx_cnt.iter().sum::<u64>(), 3);
        assert_eq!(pass.study_pools().len(), PLANES * 2 * 3);
        assert_eq!(slices_per_study(&train[0]), 3);
    }

    #[test]
    fn pooling_uses_explicit_feature_width() {
        let features = vec![vec![vec![1.0, 3.0, 5.0, 7.0], Vec::new(), vec![2.0, 4.0]]];
        assert_eq!(
            study_pools(&features, 2),
            [3.0, 5.0, 5.0, 7.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 2.0, 4.0]
        );
    }
}
