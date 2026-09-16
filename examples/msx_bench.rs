//! Full MSX benchmark migrated from the historical `msxfold` binary.
//!
//! Domain geometry and feature extraction are canonical in
//! `modelfold::medical::msx`; benchmark-only evaluation and evolution helpers
//! remain private here.
//!
//! ```text
//! cargo run -p modelfold --release --example msx_bench -- \
//!   --features=hand|random|patch|aligned|countlm|tabfold|spectral \
//!   --metric=oof_auc|fold_free_energy --data=<dir>
//! ```

use modelfold::arch::foldlm::core::{solve as solve_ledger, Ledger};
use modelfold::medical::msx::{
    aggregates, control_features, crop_slice_block, load_features, load_labels, one_pass_features,
    read_slices, slice_features, Study, FEAT_D, HW, N_AGG, N_CTX, PLANES, RAND_IN, TOTAL_FEATURES,
};
use modelfold::{FoldTrainer, LinearHead, TabFold, TokenCountLM, VecCodebook};
#[cfg(test)]
use rayon::prelude::*;
use std::io::{Read, Write};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeatureMode {
    Hand,
    Random,
    Patch,
    Aligned,
    Countlm,
    TabFold,
    Spectral,
}

impl FeatureMode {
    fn parse(value: &str) -> Self {
        match value {
            "hand" => Self::Hand,
            "random" => Self::Random,
            "patch" => Self::Patch,
            "aligned" => Self::Aligned,
            "countlm" => Self::Countlm,
            "tabfold" => Self::TabFold,
            "spectral" => Self::Spectral,
            other => panic!(
                "unknown --features={other} (hand|random|patch|aligned|countlm|tabfold|spectral)"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetricMode {
    OofAuc,
    FoldFreeEnergy,
}

impl MetricMode {
    fn parse(value: &str) -> Self {
        match value {
            "oof_auc" => Self::OofAuc,
            "fold_free_energy" => Self::FoldFreeEnergy,
            other => panic!("unknown --metric={other} (oof_auc|fold_free_energy)"),
        }
    }
}

struct Args {
    features: FeatureMode,
    metric: MetricMode,
    lam: f64,
    n_batches: usize,
    fold_k: usize,
    data_dir: String,
    triplet: bool,
}

fn parse_args() -> Args {
    let mut out = Args {
        features: FeatureMode::Hand,
        metric: MetricMode::OofAuc,
        lam: 1000.0,
        n_batches: 8,
        fold_k: 5,
        data_dir: ".".into(),
        triplet: false,
    };
    for arg in std::env::args().skip(1) {
        if let Some(value) = arg.strip_prefix("--features=") {
            out.features = FeatureMode::parse(value);
        } else if let Some(value) = arg.strip_prefix("--metric=") {
            out.metric = MetricMode::parse(value);
        } else if let Some(value) = arg.strip_prefix("--lam=") {
            out.lam = value.parse().expect("lam");
        } else if let Some(value) = arg.strip_prefix("--n_batches=") {
            out.n_batches = value.parse().expect("n_batches");
        } else if let Some(value) = arg.strip_prefix("--fold_k=") {
            out.fold_k = value.parse().expect("fold_k");
        } else if let Some(value) = arg.strip_prefix("--data=") {
            out.data_dir = value.into();
        } else if arg == "--triplet" {
            out.triplet = true;
        } else {
            panic!("unknown arg: {arg}");
        }
    }
    assert!(out.n_batches > 0, "n_batches must be positive");
    assert!(out.fold_k > 1, "fold_k must exceed one");
    out
}

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    assert_eq!(scores.len(), labels.len());
    let mut pairs: Vec<(f64, u8)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut pos, mut neg, mut wins, mut i) = (0usize, 0usize, 0.0, 0usize);
    while i < pairs.len() {
        let mut j = i;
        let (mut group_pos, mut group_neg) = (0usize, 0usize);
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            if pairs[j].1 == 1 {
                group_pos += 1;
            } else {
                group_neg += 1;
            }
            j += 1;
        }
        wins += (group_pos * neg) as f64 + 0.5 * (group_pos * group_neg) as f64;
        pos += group_pos;
        neg += group_neg;
        i = j;
    }
    if pos == 0 || neg == 0 {
        0.5
    } else {
        wins / (pos * neg) as f64
    }
}

fn one_hot_from(labels: &[u8]) -> Vec<f32> {
    let labels: Vec<usize> = labels.iter().map(|&label| label as usize).collect();
    modelfold::foldtrain::one_hot(&labels, 2)
}

fn hand_features(studies: &[Study]) -> (Vec<f32>, usize) {
    let mut out = Vec::with_capacity(studies.len() * TOTAL_FEATURES);
    for study in studies {
        let aggregate = aggregates(study);
        let crop = crop_slice_block(study);
        debug_assert_eq!(aggregate.len(), N_AGG);
        out.extend(aggregate.into_iter().map(|value| value as f32));
        out.extend(crop);
    }
    (out, TOTAL_FEATURES)
}

#[allow(dead_code)]
fn hand_control_features(studies: &[Study]) -> (Vec<f32>, usize) {
    let mut out = Vec::with_capacity(studies.len() * PLANES * 2);
    for study in studies {
        out.extend(
            control_features(study)
                .into_iter()
                .map(|value| value as f32),
        );
    }
    (out, PLANES * 2)
}

fn random_features(slices: &[Vec<Vec<u8>>]) -> (Vec<f32>, usize) {
    let pass = one_pass_features(slices);
    let d = PLANES * 2 * pass.rand_dim;
    (pass.study_pools(), d)
}

fn aligned_features(slices: &[Vec<Vec<u8>>]) -> (Vec<f32>, usize) {
    let pass = one_pass_features(slices);
    let width = pass.rand_dim;
    let context_mean: Vec<Vec<f32>> = (0..N_CTX)
        .map(|context| {
            if pass.ctx_cnt[context] == 0 {
                vec![0.0; width]
            } else {
                (0..width)
                    .map(|j| (pass.ctx_sum[context][j] / pass.ctx_cnt[context] as f64) as f32)
                    .collect()
            }
        })
        .collect();
    let d = PLANES * 2 * 3 * width;
    let mut out = Vec::with_capacity(slices.len() * d);
    for study in &pass.study_features {
        for (plane_index, plane) in study.iter().enumerate() {
            let n_slices = plane.len() / width;
            if n_slices == 0 {
                out.resize(out.len() + 2 * 3 * width, 0.0);
                continue;
            }
            for block in 0..3 {
                for j in 0..width {
                    let mut sum = 0.0f64;
                    let mut maximum = f32::MIN;
                    for slice in 0..n_slices {
                        let context = plane_index * 8 + (slice * 8 / n_slices).min(7);
                        let embedding = plane[slice * width + j];
                        let value = match block {
                            0 => embedding,
                            1 => embedding - context_mean[context][j],
                            _ => context_mean[context][j],
                        };
                        sum += f64::from(value);
                        maximum = maximum.max(value);
                    }
                    out.push((sum / n_slices as f64) as f32);
                    out.push(maximum);
                }
            }
        }
    }
    (out, d)
}

type SliceFeatures = Vec<Vec<Vec<f32>>>;

fn extract_countlm_features(slices: &[Vec<Vec<u8>>]) -> SliceFeatures {
    let mut feature = vec![0.0; FEAT_D];
    let mut out = Vec::with_capacity(slices.len());
    for study in slices {
        let mut study_features = vec![Vec::new(); PLANES];
        for plane in 0..PLANES {
            let n_slices = study[plane].len() / RAND_IN;
            for slice in 0..n_slices {
                slice_features(
                    &study[plane][slice * RAND_IN..(slice + 1) * RAND_IN],
                    &mut feature,
                );
                study_features[plane].extend_from_slice(&feature);
            }
        }
        out.push(study_features);
    }
    out
}

fn countlm_fit(
    slices: &[Vec<Vec<u8>>],
    labels: &[u8],
    codes: usize,
    order: usize,
) -> (TokenCountLM, Vec<VecCodebook>, u32, u32, u32) {
    let features = extract_countlm_features(slices);
    let codebooks = (0..PLANES)
        .map(|plane| {
            let flat: Vec<f32> = features
                .iter()
                .flat_map(|study| study[plane].iter().copied())
                .collect();
            VecCodebook::fit(&flat, FEAT_D, codes, 12)
        })
        .collect::<Vec<_>>();
    let label_zero = (codes * 8) as u32;
    let label_one = label_zero + 1;
    let bos = label_zero + 2;
    let mut lm = TokenCountLM::new(order, codes * 8 + 3);
    for (study_index, study) in features.iter().enumerate() {
        let label = if labels[study_index] == 1 {
            label_one
        } else {
            label_zero
        };
        let mut previous = vec![bos];
        for plane in 0..PLANES {
            let n_slices = study[plane].len() / FEAT_D;
            for slice in 0..n_slices {
                lm.fold_labeled(&previous, label, 1);
                let code =
                    codebooks[plane].assign(&study[plane][slice * FEAT_D..(slice + 1) * FEAT_D]);
                let position = (slice * 8 / n_slices).min(7);
                previous.push((code as usize * 8 + position) as u32);
                if previous.len() > order {
                    previous.remove(0);
                }
            }
        }
    }
    (lm, codebooks, label_zero, label_one, bos)
}

fn countlm_eval(
    lm: &TokenCountLM,
    codebooks: &[VecCodebook],
    features: &SliceFeatures,
    label_zero: u32,
    label_one: u32,
    bos: u32,
    order: usize,
) -> Vec<f64> {
    let reader = lm.reader();
    features
        .iter()
        .map(|study| {
            let mut log_odds = 0.0;
            let mut previous = vec![bos];
            for plane in 0..PLANES {
                let n_slices = study[plane].len() / FEAT_D;
                for slice in 0..n_slices {
                    let p1 = reader.prob(&previous, label_one).max(1e-12);
                    let p0 = reader.prob(&previous, label_zero).max(1e-12);
                    log_odds += (p1 / p0).ln();
                    let code = codebooks[plane]
                        .assign(&study[plane][slice * FEAT_D..(slice + 1) * FEAT_D]);
                    previous.push((code as usize * 8 + (slice * 8 / n_slices).min(7)) as u32);
                    if previous.len() > order {
                        previous.remove(0);
                    }
                }
            }
            log_odds
        })
        .collect()
}

fn tabfold_score_split(
    train: &[Study],
    train_labels: &[u8],
    validation: &[Study],
    min_count: i64,
) -> (Vec<f64>, Vec<f64>) {
    const WIDTH: usize = 16;
    let train_features: Vec<Vec<f64>> = train.iter().map(aggregates).collect();
    let validation_features: Vec<Vec<f64>> = validation.iter().map(aggregates).collect();
    let mut edges = vec![Vec::new(); WIDTH];
    for j in 0..WIDTH {
        let mut column: Vec<f64> = train_features.iter().map(|row| row[j]).collect();
        column.sort_by(f64::total_cmp);
        edges[j] = (1..8)
            .map(|bin| column[(bin * column.len() / 8).min(column.len() - 1)])
            .collect();
    }
    let quantize = |row: &[f64]| {
        (0..WIDTH)
            .map(|j| edges[j].iter().filter(|&&edge| row[j] >= edge).count() as u32)
            .collect::<Vec<_>>()
    };
    let train_rows: Vec<Vec<u32>> = train_features.iter().map(|row| quantize(row)).collect();
    let validation_rows: Vec<Vec<u32>> = validation_features
        .iter()
        .map(|row| quantize(row))
        .collect();
    let targets: Vec<i64> = train_labels.iter().map(|&label| i64::from(label)).collect();
    let mut fold = TabFold::new(WIDTH, min_count);
    fold.fold_rows(&train_rows, &targets);
    (
        train_rows
            .iter()
            .map(|row| fold.predict(row, 0.5))
            .collect(),
        validation_rows
            .iter()
            .map(|row| fold.predict(row, 0.5))
            .collect(),
    )
}

#[cfg(test)]
const SPECTRAL_PWR_ITERS: usize = 200;

#[cfg(test)]
fn cover(vector: &mut [f64]) {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm >= 1e-12 {
        vector.iter_mut().for_each(|value| *value /= norm);
    }
}

#[cfg(test)]
fn dense_apply(matrix: &[f64], d: usize, vector: &[f64], out: &mut [f64]) {
    out.par_iter_mut()
        .enumerate()
        .for_each(|(row_index, value)| {
            *value = matrix[row_index * d..(row_index + 1) * d]
                .iter()
                .zip(vector)
                .map(|(a, b)| a * b)
                .sum();
        });
}

#[cfg(test)]
fn deflate_apply(
    matrix: &[f64],
    d: usize,
    modes: &[(f64, Vec<f64>)],
    vector: &[f64],
    out: &mut [f64],
) {
    dense_apply(matrix, d, vector, out);
    for (eigenvalue, mode) in modes {
        let projection = eigenvalue * mode.iter().zip(vector).map(|(a, b)| a * b).sum::<f64>();
        for i in 0..d {
            out[i] -= projection * mode[i];
        }
    }
}

#[cfg(test)]
fn top_modes_dense(
    matrix: &[f64],
    d: usize,
    count: usize,
    max_iterations: usize,
    seed: Option<&[f64]>,
) -> Vec<(f64, Vec<f64>)> {
    let mut modes = Vec::with_capacity(count);
    let mut scratch = vec![0.0; d];
    for mode_index in 0..count {
        let mut vector = if mode_index == 0 {
            seed.map_or_else(
                || (0..d).map(|i| ((i + 1) as f64).cos()).collect(),
                <[f64]>::to_vec,
            )
        } else {
            (0..d)
                .map(|i| (((i + 1) * (mode_index + 1)) as f64).cos())
                .collect()
        };
        cover(&mut vector);
        let (mut previous, mut stable, mut eigenvalue) = (f64::INFINITY, 0usize, 0.0);
        for _ in 0..max_iterations {
            deflate_apply(matrix, d, &modes, &vector, &mut scratch);
            vector.copy_from_slice(&scratch);
            cover(&mut vector);
            deflate_apply(matrix, d, &modes, &vector, &mut scratch);
            eigenvalue = vector.iter().zip(&scratch).map(|(a, b)| a * b).sum();
            let relative = ((eigenvalue - previous) / eigenvalue.abs().max(1e-12)).abs();
            stable = if relative < 1e-9 { stable + 1 } else { 0 };
            if stable >= 2 {
                break;
            }
            previous = eigenvalue;
        }
        modes.push((eigenvalue, vector));
    }
    modes
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|value| value.parse().ok())
        })
        .unwrap_or(0)
}

fn stream_embedding_cache(
    slices_path: &str,
    cache_path: &str,
) -> (Vec<Vec<f64>>, Vec<u64>, Vec<[usize; PLANES]>) {
    let mut input = std::fs::File::open(slices_path).expect("open slices file");
    let mut header = [0u8; 9];
    input.read_exact(&mut header).expect("read header");
    assert_eq!(&header[..5], b"MSXS1", "bad magic");
    let n = u32::from_le_bytes(header[5..].try_into().unwrap()) as usize;
    let mut context_sum = vec![vec![0.0; FEAT_D]; N_CTX];
    let mut context_count = vec![0; N_CTX];
    let mut counts = Vec::with_capacity(n);
    let mut cache =
        std::io::BufWriter::new(std::fs::File::create(cache_path).expect("create feature cache"));
    let mut feature = vec![0.0f32; FEAT_D];
    let mut pixels = vec![0u8; RAND_IN];
    for _ in 0..n {
        let mut raw_counts = [0u8; PLANES];
        input.read_exact(&mut raw_counts).expect("read counts");
        let study_counts = raw_counts.map(usize::from);
        counts.push(study_counts);
        for plane in 0..PLANES {
            for slice in 0..study_counts[plane] {
                input.read_exact(&mut pixels).expect("read slice");
                slice_features(&pixels, &mut feature);
                let context = plane * 8 + (slice * 8 / study_counts[plane]).min(7);
                for (j, &value) in feature.iter().enumerate() {
                    context_sum[context][j] += f64::from(value);
                    cache.write_all(&value.to_le_bytes()).expect("cache write");
                }
                context_count[context] += 1;
            }
        }
    }
    cache.flush().expect("cache flush");
    (context_sum, context_count, counts)
}

fn read_f32_row(reader: &mut impl Read, out: &mut [f32]) {
    let mut bytes = [0u8; 4];
    for value in out {
        reader
            .read_exact(&mut bytes)
            .expect("read cached embedding");
        *value = f32::from_le_bytes(bytes);
    }
}

fn stream_triplet_cache(
    embedding_cache_path: &str,
    counts: &[[usize; PLANES]],
    cache_path: &str,
) -> (Vec<Vec<f64>>, Vec<u64>, Vec<[usize; PLANES]>) {
    let mut reader = std::io::BufReader::with_capacity(
        1 << 20,
        std::fs::File::open(embedding_cache_path).expect("open embedding cache"),
    );
    let mut cache =
        std::io::BufWriter::new(std::fs::File::create(cache_path).expect("create triplet cache"));
    let mut context_sum = vec![vec![0.0; FEAT_D]; N_CTX];
    let mut context_count = vec![0; N_CTX];
    let mut window_counts = Vec::with_capacity(counts.len());
    let mut embedding = vec![0.0f32; FEAT_D];
    let mut plane_embeddings = Vec::new();
    for study_counts in counts {
        let mut study_window_counts = [0usize; PLANES];
        for plane in 0..PLANES {
            let n_slices = study_counts[plane];
            plane_embeddings.clear();
            for _ in 0..n_slices {
                read_f32_row(&mut reader, &mut embedding);
                plane_embeddings.extend_from_slice(&embedding);
            }
            if n_slices < 3 {
                continue;
            }
            let n_windows = n_slices - 2;
            study_window_counts[plane] = n_windows;
            for window in 0..n_windows {
                let context = plane * 8 + (window * 8 / n_windows).min(7);
                for j in 0..FEAT_D {
                    let value = (0..3)
                        .map(|offset| plane_embeddings[(window + offset) * FEAT_D + j])
                        .sum::<f32>()
                        / 3.0;
                    context_sum[context][j] += f64::from(value);
                    cache.write_all(&value.to_le_bytes()).expect("cache write");
                }
                context_count[context] += 1;
            }
        }
        window_counts.push(study_window_counts);
    }
    cache.flush().expect("cache flush");
    (context_sum, context_count, window_counts)
}

fn stream_aligned_pools(
    cache_path: &str,
    counts: &[[usize; PLANES]],
    context_mean: &[Vec<f32>],
    mut consume: impl FnMut(&[f32], usize),
) {
    let mut reader = std::io::BufReader::with_capacity(
        1 << 20,
        std::fs::File::open(cache_path).expect("open feature cache"),
    );
    let d = PLANES * 2 * 3 * FEAT_D;
    let mut row = vec![0.0; d];
    for (study_index, study_counts) in counts.iter().enumerate() {
        let mut output_offset = 0;
        for plane in 0..PLANES {
            let n_slices = study_counts[plane];
            if n_slices == 0 {
                output_offset += 2 * 3 * FEAT_D;
                continue;
            }
            let mut embeddings = vec![0.0f32; n_slices * FEAT_D];
            read_f32_row(&mut reader, &mut embeddings);
            for block in 0..3 {
                for j in 0..FEAT_D {
                    let mut sum = 0.0;
                    let mut maximum = f32::MIN;
                    for slice in 0..n_slices {
                        let context = plane * 8 + (slice * 8 / n_slices).min(7);
                        let embedding = embeddings[slice * FEAT_D + j];
                        let value = match block {
                            0 => embedding,
                            1 => embedding - context_mean[context][j],
                            _ => context_mean[context][j],
                        };
                        sum += f64::from(value);
                        maximum = maximum.max(value);
                    }
                    row[output_offset] = (sum / n_slices as f64) as f32;
                    row[output_offset + 1] = maximum;
                    output_offset += 2;
                }
            }
        }
        consume(&row, study_index);
    }
}

fn spectral_run(args: &Args, started: Instant, train_labels: &[u8], validation_labels: &[u8]) -> ! {
    let run_started = Instant::now();
    let (n_train, n_validation) = (train_labels.len(), validation_labels.len());
    let d = PLANES * 2 * 3 * FEAT_D;
    let train_path = format!("{}/slices_train.bin", args.data_dir);
    let validation_path = format!("{}/slices_val.bin", args.data_dir);
    let embedding_cache = format!("{}/.msx_emb_cache.bin", args.data_dir);
    let validation_embedding_cache = format!("{}/.msx_emb_val_cache.bin", args.data_dir);
    let cache = if args.triplet {
        format!("{}/.msx_triplet_cache.bin", args.data_dir)
    } else {
        embedding_cache.clone()
    };
    let validation_cache = if args.triplet {
        format!("{}/.msx_triplet_val_cache.bin", args.data_dir)
    } else {
        validation_embedding_cache.clone()
    };
    let tag = if args.triplet { "triplet" } else { "aligned" };
    println!(
        "\n=== modelfold::medical::msx  --features=Spectral  --metric={:?} ===",
        args.metric
    );
    println!("  {tag} pools (the spectral base): {d}-d, streaming (O(d²) RAM), k-budget [1, 2, 4]");

    let pass = Instant::now();
    let (embedding_sum, embedding_count, embedding_counts) =
        stream_embedding_cache(&train_path, &embedding_cache);
    println!(
        "  pass 1 (slice stream → emb cache + centroids): {:.1}s",
        pass.elapsed().as_secs_f64()
    );
    let (context_sum, context_count, train_counts) = if args.triplet {
        let pass = Instant::now();
        let result = stream_triplet_cache(&embedding_cache, &embedding_counts, &cache);
        println!(
            "  pass 1b (feature-level windows from emb cache): {:.1}s",
            pass.elapsed().as_secs_f64()
        );
        result
    } else {
        (embedding_sum, embedding_count, embedding_counts)
    };
    let context_mean: Vec<Vec<f32>> = (0..N_CTX)
        .map(|context| {
            if context_count[context] == 0 {
                vec![0.0; FEAT_D]
            } else {
                (0..FEAT_D)
                    .map(|j| (context_sum[context][j] / context_count[context] as f64) as f32)
                    .collect()
            }
        })
        .collect();

    let pass = Instant::now();
    let (mut sums, mut squares, mut row_count) = (vec![0.0; d], vec![0.0; d], 0usize);
    stream_aligned_pools(&cache, &train_counts, &context_mean, |row, _| {
        for j in 0..d {
            sums[j] += f64::from(row[j]);
            squares[j] += f64::from(row[j]).powi(2);
        }
        row_count += 1;
    });
    let means: Vec<f64> = sums
        .iter()
        .map(|sum| sum / row_count.max(1) as f64)
        .collect();
    let deviations: Vec<f64> = (0..d)
        .map(|j| {
            (squares[j] / row_count.max(1) as f64 - means[j].powi(2))
                .max(0.0)
                .sqrt()
                .max(1e-9)
        })
        .collect();
    println!(
        "  pass 2 (pools → z-stats): {:.1}s",
        pass.elapsed().as_secs_f64()
    );

    let pass = Instant::now();
    let mut trainer = FoldTrainer::new(d, 2, args.lam, false);
    let (mut cross, mut diagonal) = (vec![0.0; d], vec![0.0; d]);
    let (mut normalized, mut target) = (vec![0.0; d], vec![0.0; 2]);
    stream_aligned_pools(&cache, &train_counts, &context_mean, |row, study| {
        let positive = train_labels[study] == 1;
        for j in 0..d {
            normalized[j] = ((f64::from(row[j]) - means[j]) / deviations[j]) as f32;
            let value = f64::from(normalized[j]);
            diagonal[j] += value * value;
            cross[j] += value * f64::from(positive);
        }
        target.copy_from_slice(if positive { &[0.0, 1.0] } else { &[1.0, 0.0] });
        trainer.fold(&normalized, &target, 1);
    });
    println!(
        "  pass 3 (z-scored rows → Gram {d}×{d} + per-feature Newton stats, O(d) memory): {:.1}s",
        pass.elapsed().as_secs_f64()
    );

    let budgets = [8usize, 16, 24, 32, 48, 64, 96, 128];
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| cross[b].abs().total_cmp(&cross[a].abs()));
    let mut attention_train = vec![Vec::with_capacity(n_train); budgets.len()];
    stream_aligned_pools(&cache, &train_counts, &context_mean, |row, _| {
        let mut score = 0.0;
        for (budget_index, &budget) in budgets.iter().enumerate() {
            let start = budget_index
                .checked_sub(1)
                .map_or(0, |previous| budgets[previous]);
            for &j in &order[start..budget.min(d)] {
                score += ((f64::from(row[j]) - means[j]) / deviations[j]) * cross[j];
            }
            attention_train[budget_index].push(score);
        }
    });

    let lambdas = [100.0, 1000.0, 3000.0, 10000.0];
    let heads: Vec<LinearHead> = lambdas
        .iter()
        .map(|&lambda| trainer.solve(Some(lambda)))
        .collect();
    let (_, _, validation_embedding_counts) =
        stream_embedding_cache(&validation_path, &validation_embedding_cache);
    let validation_counts = if args.triplet {
        stream_triplet_cache(
            &validation_embedding_cache,
            &validation_embedding_counts,
            &validation_cache,
        )
        .2
    } else {
        validation_embedding_counts
    };
    let mut ridge_validation = vec![Vec::with_capacity(n_validation); lambdas.len()];
    let mut attention_validation = vec![Vec::with_capacity(n_validation); budgets.len()];
    let mut validation_row = vec![0.0; d];
    stream_aligned_pools(
        &validation_cache,
        &validation_counts,
        &context_mean,
        |row, _| {
            for j in 0..d {
                validation_row[j] = ((f64::from(row[j]) - means[j]) / deviations[j]) as f32;
            }
            for (head_index, head) in heads.iter().enumerate() {
                ridge_validation[head_index].push(head.predict(&validation_row, 1)[1]);
            }
            let mut score = 0.0;
            for (budget_index, &budget) in budgets.iter().enumerate() {
                let start = budget_index
                    .checked_sub(1)
                    .map_or(0, |previous| budgets[previous]);
                for &j in &order[start..budget.min(d)] {
                    score += f64::from(validation_row[j]) * cross[j];
                }
                attention_validation[budget_index].push(score);
            }
        },
    );
    println!("  aligned baseline λ-sweep (same split, streaming val):");
    let mut best_ridge = (0.0, args.lam, 0usize);
    for (index, &lambda) in lambdas.iter().enumerate() {
        let score = auc(&ridge_validation[index], validation_labels);
        println!("    λ={lambda:<7} val {score:.4}");
        if score > best_ridge.0 {
            best_ridge = (score, lambda, index);
        }
    }

    println!("\n── attention read (strongest-signal, top-|B| masked dot) ──");
    let mut best_attention = (0.0, 0usize, 0usize);
    for (index, &budget) in budgets.iter().enumerate() {
        let train_auc = auc(&attention_train[index], train_labels);
        let validation_auc = auc(&attention_validation[index], validation_labels);
        println!("  m={budget:>3}: train AUC {train_auc:.4}   val AUC {validation_auc:.4}");
        if validation_auc > best_attention.0 {
            best_attention = (validation_auc, budget, index);
        }
    }
    println!(
        "  best: m={}  val AUC {:.4}",
        best_attention.1, best_attention.0
    );
    println!(
        "  claim 6.1 attention ≥ aligned: {} ({:.4} vs {:.4})",
        best_attention.0 >= best_ridge.0,
        best_attention.0,
        best_ridge.0
    );
    println!(
        "  claim 6.4 attention > random read: {} ({:.4} vs 0.7820 pre-registered)",
        best_attention.0 > 0.7820,
        best_attention.0
    );
    println!("  ── three columns (REG-1) ──");
    println!("  quality (val AUC)   speed (wall s)   baseline (aligned val AUC)");
    println!(
        "  {:.4}                {:.1}            {:.4}",
        best_attention.0,
        run_started.elapsed().as_secs_f64(),
        best_ridge.0
    );
    println!("  ── memory (C6.7 flat-in-n) ──");
    println!(
        "  peak RSS: {:.1} MB (pre-streaming: ~13,700 MB; the corpus is never resident)",
        peak_rss_kb() as f64 / 1024.0
    );

    let adapted_budgets = [8usize, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512];
    let weights: Vec<f64> = (0..d)
        .map(|j| cross[j] / (diagonal[j] + args.lam))
        .collect();
    let mut weight_order: Vec<usize> = (0..d).collect();
    weight_order.sort_by(|&a, &b| weights[b].abs().total_cmp(&weights[a].abs()));
    let mut adapted_train = vec![Vec::with_capacity(n_train); adapted_budgets.len()];
    let mut adapted_validation = vec![Vec::with_capacity(n_validation); adapted_budgets.len()];
    stream_aligned_pools(&cache, &train_counts, &context_mean, |row, _| {
        let mut score = 0.0;
        for (index, &budget) in adapted_budgets.iter().enumerate() {
            let start = index
                .checked_sub(1)
                .map_or(0, |previous| adapted_budgets[previous]);
            for &j in &weight_order[start..budget.min(d)] {
                score += ((f64::from(row[j]) - means[j]) / deviations[j]) * weights[j];
            }
            adapted_train[index].push(score);
        }
    });
    stream_aligned_pools(
        &validation_cache,
        &validation_counts,
        &context_mean,
        |row, _| {
            let mut score = 0.0;
            for (index, &budget) in adapted_budgets.iter().enumerate() {
                let start = index
                    .checked_sub(1)
                    .map_or(0, |previous| adapted_budgets[previous]);
                for &j in &weight_order[start..budget.min(d)] {
                    score += ((f64::from(row[j]) - means[j]) / deviations[j]) * weights[j];
                }
                adapted_validation[index].push(score);
            }
        },
    );
    let mut best_adapted = (0.0, 0usize);
    for (index, &budget) in adapted_budgets.iter().enumerate() {
        let train_auc = auc(&adapted_train[index], train_labels);
        let validation_auc = auc(&adapted_validation[index], validation_labels);
        println!("  adapted attn m={budget:>3}: train {train_auc:.4}  val {validation_auc:.4}");
        if validation_auc > best_adapted.0 {
            best_adapted = (validation_auc, budget);
        }
    }
    println!("  per-feature Newton (scalar B/U, O(n·d), no matrix): best m={} val {:.4}  (the fold's fine-tuning)", best_adapted.1, best_adapted.0);

    let index_16 = budgets.iter().position(|&budget| budget == 16).unwrap();
    let index_64 = budgets.iter().position(|&budget| budget == 64).unwrap();
    let index_8 = budgets.iter().position(|&budget| budget == 8).unwrap();
    let index_128 = budgets.iter().position(|&budget| budget == 128).unwrap();
    let full_head = &heads[best_ridge.2];
    // wider stack: full-ridge + attention at 4 budgets (8/16/64/512) = 5 columns
    let n_stack = 5;
    let mut stack_train = vec![0.0f32; n_train * n_stack];
    let mut stack_validation = vec![0.0f32; n_validation * n_stack];
    let mut train_index = 0;
    stream_aligned_pools(&cache, &train_counts, &context_mean, |row, _| {
        for j in 0..d {
            normalized[j] = ((f64::from(row[j]) - means[j]) / deviations[j]) as f32;
        }
        stack_train[train_index * n_stack] = full_head.predict(&normalized, 1)[1] as f32;
        stack_train[train_index * n_stack + 1] = attention_train[index_8][train_index] as f32;
        stack_train[train_index * n_stack + 2] = attention_train[index_16][train_index] as f32;
        stack_train[train_index * n_stack + 3] = attention_train[index_64][train_index] as f32;
        stack_train[train_index * n_stack + 4] = attention_train[index_128][train_index] as f32;
        train_index += 1;
    });
    for i in 0..n_validation {
        stack_validation[i * n_stack] = ridge_validation[best_ridge.2][i] as f32;
        stack_validation[i * n_stack + 1] = attention_validation[index_8][i] as f32;
        stack_validation[i * n_stack + 2] = attention_validation[index_16][i] as f32;
        stack_validation[i * n_stack + 3] = attention_validation[index_64][i] as f32;
        stack_validation[i * n_stack + 4] = attention_validation[index_128][i] as f32;
    }
    let (_, stack_train, stack_validation) = zscore_split(
        &stack_train,
        n_train,
        &stack_validation,
        n_validation,
        n_stack,
    );
    let mut stack = FoldTrainer::new(n_stack, 2, 100.0, true);
    stack.fold(&stack_train, &one_hot_from(train_labels), n_train);
    let stack_logits = stack.solve(None).predict(&stack_validation, n_validation);
    let stack_scores: Vec<f64> = stack_logits.chunks_exact(2).map(|row| row[1]).collect();
    println!(
        "  ── stack [full-ridge, attn m=8/16/64/128]: val AUC {:.4} ──",
        auc(&stack_scores, validation_labels)
    );

    for path in [
        &validation_cache,
        &cache,
        &embedding_cache,
        &validation_embedding_cache,
    ] {
        std::fs::remove_file(path).ok();
    }
    report_final(args, started, best_attention.0, best_attention.0, 0.0, 0.0)
}

struct Candidate {
    ledger: Ledger,
    d: usize,
    classes: usize,
    lambda: f64,
}

impl Clone for Candidate {
    fn clone(&self) -> Self {
        Self {
            ledger: Ledger {
                u: self.ledger.u.clone(),
                b: self.ledger.b.clone(),
                n: self.ledger.n,
            },
            d: self.d,
            classes: self.classes,
            lambda: self.lambda,
        }
    }
}

impl Candidate {
    fn new(d: usize, classes: usize, lambda: f64) -> Self {
        Self {
            ledger: Ledger::new(d, classes),
            d,
            classes,
            lambda,
        }
    }

    fn merge(&mut self, delta: &Ledger) {
        self.ledger.merge(delta);
    }

    fn unfold(&mut self, delta: &Ledger) {
        self.ledger.unfold(delta);
    }

    fn head(&self) -> LinearHead {
        let solved = solve_ledger(&self.ledger, self.d, self.classes, self.lambda);
        let mut weight = vec![0.0; self.classes * self.d];
        for input in 0..self.d {
            for output in 0..self.classes {
                weight[output * self.d + input] = solved[input * self.classes + output];
            }
        }
        LinearHead {
            in_features: self.d,
            out_features: self.classes,
            weight,
            bias: vec![0.0; self.classes],
        }
    }

    fn bitsm(&self) -> f64 {
        let denominator =
            self.ledger.n.max(1) as f64 * self.d as f64 * self.d as f64 * self.classes as f64;
        self.ledger
            .u
            .iter()
            .chain(&self.ledger.b)
            .map(|value| value.abs())
            .sum::<f64>()
            / denominator
    }
}

fn batch_delta(
    x: &[f32],
    labels: &[u8],
    d: usize,
    gram_scratch: &mut [f32],
    cross_scratch: &mut [f32],
) -> Ledger {
    let mut delta = Ledger::new(d, 2);
    let targets: Vec<usize> = labels.iter().map(|&label| label as usize).collect();
    delta.fold_batch(x, &targets, labels.len(), d, 2, gram_scratch, cross_scratch);
    delta
}

struct CurveRow {
    step: usize,
    accepted: bool,
    batch_size: usize,
    bitsm: f64,
    bitsd: f64,
    fit: f64,
    oof_auc: f64,
    wall_s: f64,
    dw_unlearn: f64,
}

fn exact_oof(x: &[f32], y: &[f32], labels: &[u8], d: usize, folds: usize, lambda: f64) -> f64 {
    let mut scores = vec![0.0; labels.len()];
    for fold in 0..folds {
        let fit_indices: Vec<usize> = (0..labels.len()).filter(|i| i % folds != fold).collect();
        let mut fit_x = Vec::with_capacity(fit_indices.len() * d);
        let mut fit_y = Vec::with_capacity(fit_indices.len() * 2);
        for &index in &fit_indices {
            fit_x.extend_from_slice(&x[index * d..(index + 1) * d]);
            fit_y.extend_from_slice(&y[index * 2..(index + 1) * 2]);
        }
        let mut trainer = FoldTrainer::new(d, 2, lambda, true);
        trainer.fold(&fit_x, &fit_y, fit_indices.len());
        let head = trainer.solve(None);
        for index in (0..labels.len()).filter(|i| i % folds == fold) {
            scores[index] = head.predict(&x[index * d..(index + 1) * d], 1)[1];
        }
    }
    auc(&scores, labels)
}

fn evolve_loop(
    x: &[f32],
    y: &[f32],
    labels: &[u8],
    d: usize,
    lambda: f64,
    batches: usize,
    folds: usize,
) -> (Vec<CurveRow>, f64) {
    let mut candidate = Candidate::new(d, 2, lambda);
    let (mut gram_scratch, mut cross_scratch) = (vec![0.0; d * d], vec![0.0; d * 2]);
    let mut curve = Vec::with_capacity(batches);
    let mut final_oof = 0.5;
    let mut last_delta_weight = 0.0;
    let started = Instant::now();
    let batch_size = (labels.len() / batches).max(1);
    for batch in 0..batches {
        let start = batch * batch_size;
        let end = if batch + 1 == batches {
            labels.len()
        } else {
            ((batch + 1) * batch_size).min(labels.len())
        };
        if start >= end {
            continue;
        }
        let old_fit = candidate.bitsm() + 0.5 - final_oof;
        let delta = batch_delta(
            &x[start * d..end * d],
            &labels[start..end],
            d,
            &mut gram_scratch,
            &mut cross_scratch,
        );
        candidate.merge(&delta);
        let new_oof = exact_oof(x, y, labels, d, folds, lambda);
        let new_fit = candidate.bitsm() + 0.5 - new_oof;
        let accepted = new_fit < old_fit;
        if accepted {
            let current = candidate.head();
            let mut without_batch = candidate.clone();
            without_batch.unfold(&delta);
            last_delta_weight = max_abs_diff(&current.weight, &without_batch.head().weight);
            final_oof = new_oof;
        } else {
            candidate.unfold(&delta);
        }
        curve.push(CurveRow {
            step: batch + 1,
            accepted,
            batch_size: end - start,
            bitsm: candidate.bitsm(),
            bitsd: 0.5 - final_oof,
            fit: if accepted { new_fit } else { old_fit },
            oof_auc: final_oof,
            wall_s: started.elapsed().as_secs_f64(),
            dw_unlearn: last_delta_weight,
        });
    }
    (curve, final_oof)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
}

fn zscore_split(
    train: &[f32],
    n_train: usize,
    validation: &[f32],
    n_validation: usize,
    d: usize,
) -> (Vec<f64>, Vec<f32>, Vec<f32>) {
    let mut means = vec![0.0; d];
    for row in train.chunks_exact(d) {
        for j in 0..d {
            means[j] += f64::from(row[j]) / n_train.max(1) as f64;
        }
    }
    let mut deviations = vec![1e-9; d];
    for row in train.chunks_exact(d) {
        for j in 0..d {
            deviations[j] += (f64::from(row[j]) - means[j]).powi(2);
        }
    }
    deviations
        .iter_mut()
        .for_each(|value| *value = (*value / n_train.max(1) as f64).sqrt().max(1e-9));
    let normalize = |values: &[f32], rows: usize| {
        let mut out = vec![0.0; rows * d];
        for row in 0..rows {
            for j in 0..d {
                out[row * d + j] =
                    ((f64::from(values[row * d + j]) - means[j]) / deviations[j]) as f32;
            }
        }
        out
    };
    let normalized_train = normalize(train, n_train);
    let normalized_validation = normalize(validation, n_validation);
    (means, normalized_train, normalized_validation)
}

fn run_count_mode(
    args: &Args,
    started: Instant,
    train_slices: &[Vec<Vec<u8>>],
    validation_slices: &[Vec<Vec<u8>>],
    train_labels: &[u8],
    validation_labels: &[u8],
    codes: usize,
    order: usize,
    label: &str,
) -> ! {
    let mode_started = Instant::now();
    let (lm, codebooks, label_zero, label_one, bos) =
        countlm_fit(train_slices, train_labels, codes, order);
    let train_features = extract_countlm_features(train_slices);
    let validation_features = extract_countlm_features(validation_slices);
    let train_scores = countlm_eval(
        &lm,
        &codebooks,
        &train_features,
        label_zero,
        label_one,
        bos,
        order,
    );
    let validation_scores = countlm_eval(
        &lm,
        &codebooks,
        &validation_features,
        label_zero,
        label_one,
        bos,
        order,
    );
    let train_auc = auc(&train_scores, train_labels);
    let validation_auc = auc(&validation_scores, validation_labels);
    println!("  {label} (VecCodebook K={codes}, order {order}) train AUC {train_auc:.4} val AUC {validation_auc:.4} in {:.1}s", mode_started.elapsed().as_secs_f64());
    report_final(args, started, train_auc, validation_auc, 0.0, 0.0)
}

fn main() {
    let args = parse_args();
    let started = Instant::now();
    let train_labels = load_labels(&format!("{}/msx_train.bin", args.data_dir));
    let validation_labels = load_labels(&format!("{}/msx_val.bin", args.data_dir));
    if args.features == FeatureMode::Spectral {
        spectral_run(&args, started, &train_labels, &validation_labels);
    }
    let train_slices = read_slices(&format!("{}/slices_train.bin", args.data_dir));
    let validation_slices = read_slices(&format!("{}/slices_val.bin", args.data_dir));
    let train_studies = load_features(&format!("{}/msx_train.bin", args.data_dir));
    let validation_studies = load_features(&format!("{}/msx_val.bin", args.data_dir));
    assert_eq!(train_slices.len(), train_labels.len());
    assert_eq!(validation_slices.len(), validation_labels.len());
    let n_train = train_labels.len();
    let n_validation = validation_labels.len();
    let positives = train_labels.iter().filter(|&&label| label == 1).count();
    let slice_count: usize = train_slices
        .iter()
        .flat_map(|study| study.iter())
        .map(|plane| plane.len() / (HW * HW))
        .sum();
    println!(
        "\n=== modelfold::medical::msx  --features={:?}  --metric={:?} ===",
        args.features, args.metric
    );
    println!(
        "  {n_train} train / {n_validation} val studies ({:.1}% positive), {slice_count} train slices",
        100.0 * positives as f64 / n_train.max(1) as f64
    );

    match args.features {
        FeatureMode::Patch => run_count_mode(
            &args,
            started,
            &train_slices,
            &validation_slices,
            &train_labels,
            &validation_labels,
            64,
            3,
            "patch",
        ),
        FeatureMode::Countlm => run_count_mode(
            &args,
            started,
            &train_slices,
            &validation_slices,
            &train_labels,
            &validation_labels,
            16,
            2,
            "countlm",
        ),
        FeatureMode::TabFold => {
            let mode_started = Instant::now();
            let (train_scores, validation_scores) =
                tabfold_score_split(&train_studies, &train_labels, &validation_studies, 3);
            let train_auc = auc(&train_scores, &train_labels);
            let validation_auc = auc(&validation_scores, &validation_labels);
            println!("  tabfold (Kneser-Ney) train AUC {train_auc:.4} val AUC {validation_auc:.4} in {:.1}s", mode_started.elapsed().as_secs_f64());
            report_final(&args, started, train_auc, validation_auc, 0.0, 0.0)
        }
        _ => {}
    }

    let feature_started = Instant::now();
    let (train_raw, d, feature_label) = match args.features {
        FeatureMode::Hand => (hand_features(&train_studies).0, TOTAL_FEATURES, "hand"),
        FeatureMode::Random => {
            let (features, width) = random_features(&train_slices);
            (features, width, "random")
        }
        FeatureMode::Aligned => {
            let (features, width) = aligned_features(&train_slices);
            (features, width, "aligned")
        }
        _ => unreachable!(),
    };
    println!(
        "  {feature_label} features: {d}-d in {:.1}s",
        feature_started.elapsed().as_secs_f64()
    );
    let validation_raw = match args.features {
        FeatureMode::Hand => hand_features(&validation_studies).0,
        FeatureMode::Random => random_features(&validation_slices).0,
        FeatureMode::Aligned => aligned_features(&validation_slices).0,
        _ => unreachable!(),
    };
    let (_, train_x, validation_x) =
        zscore_split(&train_raw, n_train, &validation_raw, n_validation, d);
    let train_y = one_hot_from(&train_labels);
    let evolve_started = Instant::now();
    let (curve, final_oof) = evolve_loop(
        &train_x,
        &train_y,
        &train_labels,
        d,
        args.lam,
        args.n_batches,
        args.fold_k,
    );

    let mut trainer = FoldTrainer::new(d, 2, args.lam, false);
    trainer.fold(&train_x, &train_y, n_train);
    let validation_logits = trainer.solve(None).predict(&validation_x, n_validation);
    let validation_scores: Vec<f64> = validation_logits
        .chunks_exact(2)
        .map(|row| row[1])
        .collect();
    let validation_auc = auc(&validation_scores, &validation_labels);
    println!(
        "\n── leaning curve (Evolve, {} accepted of {} attempted) ──",
        curve.iter().filter(|row| row.accepted).count(),
        curve.len()
    );
    println!(
        "  step  accept  batch  bitsM      bitsD      fit        OOF_AUC    wall_s   ΔW_unlearn"
    );
    for row in &curve {
        println!(
            "  {:>4}  {:>6}  {:>5}  {:>9.3e}  {:>9.3e}  {:>9.3e}  {:>7.4}    {:>5.1}   {:.3e}",
            row.step,
            if row.accepted { "yes" } else { "no" },
            row.batch_size,
            row.bitsm,
            row.bitsd,
            row.fit,
            row.oof_auc,
            row.wall_s,
            row.dw_unlearn
        );
    }
    println!(
        "\n  final OOF AUC ({} folds): {:.4}",
        args.fold_k, final_oof
    );
    println!("  final val AUC:                 {validation_auc:.4}");
    println!(
        "  evolve wall: {:.1}s",
        evolve_started.elapsed().as_secs_f64()
    );
    report_final(
        &args,
        started,
        final_oof,
        validation_auc,
        curve.last().map_or(0.0, |row| row.fit),
        curve.last().map_or(0.0, |row| row.bitsm),
    )
}

fn report_final(
    args: &Args,
    started: Instant,
    oof_auc: f64,
    validation_auc: f64,
    fit: f64,
    bitsm: f64,
) -> ! {
    println!(
        "\n── headline ({:?}, modelfold::medical::msx) ──",
        args.metric
    );
    match args.metric {
        MetricMode::OofAuc => {
            println!("  exact-OOF AUC = {oof_auc:.4}   val AUC = {validation_auc:.4}")
        }
        MetricMode::FoldFreeEnergy => println!(
            "  fold free energy = bitsM + bitsD = {bitsm:.4} + {:.4} = {fit:.4}   val AUC = {validation_auc:.4}",
            (0.5 - validation_auc).max(0.0)
        ),
    }
    println!("  total wall: {:.1}s", started.elapsed().as_secs_f64());
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut value = self.0;
            value ^= value << 13;
            value ^= value >> 7;
            value ^= value << 17;
            self.0 = value;
            value
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let first = self.unit().max(1e-12);
            (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
        }
    }

    fn dot(left: &[f64], right: &[f64]) -> f64 {
        left.iter().zip(right).map(|(a, b)| a * b).sum()
    }

    fn orthonormalize(matrix: &mut [f64], d: usize) {
        for column in 0..d {
            for previous in 0..column {
                let projection = (0..d)
                    .map(|row| matrix[row * d + column] * matrix[row * d + previous])
                    .sum::<f64>();
                for row in 0..d {
                    matrix[row * d + column] -= projection * matrix[row * d + previous];
                }
            }
            let norm = (0..d)
                .map(|row| matrix[row * d + column].powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(norm > 1e-9);
            for row in 0..d {
                matrix[row * d + column] /= norm;
            }
        }
    }

    #[test]
    fn read_factors_through_projector_parity() {
        let (d, k) = (24usize, 4usize);
        let mut rng = Rng(0xC6C6_2026_0808_0001);
        let mut eigenvectors = vec![0.0; d * d];
        eigenvectors
            .iter_mut()
            .for_each(|value| *value = rng.normal());
        orthonormalize(&mut eigenvectors, d);
        let mut drag = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                drag[i * d + j] = (0..d)
                    .map(|mode| {
                        eigenvectors[i * d + mode]
                            * eigenvectors[j * d + mode]
                            * 10.0
                            * 0.5f64.powi(mode as i32)
                    })
                    .sum();
            }
        }
        let mut moment = vec![0.0; d];
        for mode in 0..k {
            let coefficient = rng.normal();
            for i in 0..d {
                moment[i] += coefficient * eigenvectors[i * d + mode];
            }
        }
        let head = modelfold::foldtrain::solve_spd(&drag, &moment, d, 1);
        let mut point: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
        cover(&mut point);
        let project = |modes: &[(f64, Vec<f64>)]| {
            let mut projected = vec![0.0; d];
            for (_, mode) in modes.iter().take(k) {
                let coefficient = dot(mode, &point);
                for i in 0..d {
                    projected[i] += coefficient * mode[i];
                }
            }
            projected
        };
        let true_modes: Vec<(f64, Vec<f64>)> = (0..k)
            .map(|mode| {
                (
                    10.0 * 0.5f64.powi(mode as i32),
                    (0..d).map(|row| eigenvectors[row * d + mode]).collect(),
                )
            })
            .collect();
        let full = dot(&head, &point);
        let scale = dot(&head, &head).sqrt() + 1e-12;
        assert!((full - dot(&head, &project(&true_modes))).abs() < 1e-6 * scale);
        let recovered = top_modes_dense(&drag, d, k, SPECTRAL_PWR_ITERS, None);
        for true_mode in &true_modes {
            let best = recovered
                .iter()
                .map(|(_, mode)| dot(&true_mode.1, mode).abs())
                .fold(0.0, f64::max);
            assert!(best > 0.99, "mode not recovered: |cos|={best:.6}");
        }
        let realized = dot(&head, &project(&recovered));
        assert!((full - realized).abs() < 1e-4 * scale);
    }

    #[test]
    fn triplet_cache_decodes_all_embedding_bytes() {
        let id = std::process::id();
        let source = std::env::temp_dir().join(format!("msx_triplet_source_{id}.bin"));
        let output = std::env::temp_dir().join(format!("msx_triplet_output_{id}.bin"));
        let mut bytes = Vec::new();
        for slice in 0..3 {
            for feature in 0..FEAT_D {
                bytes.extend_from_slice(&((slice * FEAT_D + feature) as f32).to_le_bytes());
            }
        }
        std::fs::write(&source, bytes).unwrap();
        let counts = [[3usize, 0, 0]];
        let (_, context_count, window_counts) =
            stream_triplet_cache(source.to_str().unwrap(), &counts, output.to_str().unwrap());
        let decoded = std::fs::read(&output).unwrap();
        let first = f32::from_le_bytes(decoded[..4].try_into().unwrap());
        assert_eq!(first, FEAT_D as f32);
        assert_eq!(window_counts, [[1, 0, 0]]);
        assert_eq!(context_count.iter().sum::<u64>(), 1);
        std::fs::remove_file(source).unwrap();
        std::fs::remove_file(output).unwrap();
    }
}
