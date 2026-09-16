//! **windcast** — a castfold model pretrained on a real multi-site WIND Toolkit corpus, then
//! evaluated zero-shot on held-out sites under WindFM's published protocol.
//!
//! This is the experiment every earlier wind run was missing. WindFM is pretrained on ~150 billion
//! time steps across 126,000 sites and evaluated zero-shot on 7 hold-out sites; measuring a model
//! folded on 420 rows of a single site against that told us nothing. Here the corpus is real:
//! per-site NetCDF pulled from NREL's public S3 bucket
//! (`s3://nrel-pds-wtk/wtk-techno-economic/pywtk-data/met_data/`), the same source WindFM used,
//! downsampled to hourly by the forward 12-sample mean — a rule verified bit-for-bit against the
//! WindFM repository's own `examples/data/121522.csv`.
//!
//! ## Protocol (paper §IV-B)
//!
//! * hourly frequency, horizons T = 24, 48, 72;
//! * **lookback = horizon**;
//! * scored on power, MAE / RMSE / CRPS;
//! * evaluation sites are **held out of the fold entirely** — the zero-shot setting.
//!
//! ## Why multi-site training is a fold and not a training run
//!
//! Each site is folded independently and combined with `+`. That is [`CastFold::merge`]: the
//! corpus can be sharded across machines, extended one site at a time, and a site can be removed
//! later by subtraction. There is no epoch, no optimizer, and no schedule — adding the 49th site
//! costs exactly what adding the first did.

use modelfold::cast::metrics::{crps, mae, rmse};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;
use rayon::prelude::*;

const VARS: [&str; 6] = [
    "wind_speed",
    "wind_direction",
    "power",
    "density",
    "temperature",
    "pressure",
];
const CLIP: f64 = 5.0;
const EPS: f64 = 1e-6;
/// Codebook and context configuration.
const K1: usize = 32;
const K2: usize = 8;
const HIST: usize = 1;
/// Training window length — the model folds overlapping windows of this many hours.
const TRAIN_WIN: usize = 168;
/// Order cap — the memory knob. Schedule-independent, so `merge` stays exact.
const ORDER_CAP: usize = 6;

/// `[month, day-of-month, hour, hour]` — the calendar fields `calc_time_stamps` supplies for the
/// horizon. Hour is repeated last so the diurnal field is the final context token and therefore the
/// last one Kneser–Ney backoff discards.
fn stamp_of(ts: &str) -> Vec<u32> {
    let date = ts.split(' ').next().unwrap_or("");
    let time = ts.split(' ').nth(1).unwrap_or("00:00:00");
    let mut d = date.split('-').skip(1);
    let mo: u32 = d.next().unwrap_or("1").parse().unwrap_or(1);
    let da: u32 = d.next().unwrap_or("1").parse().unwrap_or(1);
    let hh: u32 = time.split(':').next().unwrap_or("0").parse().unwrap_or(0);
    vec![mo.min(63), da.min(63), hh.min(63), hh.min(63)]
}

/// Direction as `(sin, cos)`; returns the matrix and the power column index.
fn build(cols: &[Vec<f64>]) -> (Vec<Vec<f64>>, usize) {
    let rad: Vec<f64> = cols[1].iter().map(|d| d.to_radians()).collect();
    let mut m = vec![cols[0].clone()];
    m.push(rad.iter().map(|r| r.sin()).collect());
    m.push(rad.iter().map(|r| r.cos()).collect());
    for c in &cols[2..] {
        m.push(c.clone());
    }
    (m, 3)
}

/// Window fit with WindFM's `1e-6` epsilon rather than Kronos's `1e-5`.
fn wfit(cols: &[Vec<f64>], start: usize, len: usize) -> Window {
    let mut w = Window::fit(cols, start, len, CLIP);
    for s in &mut w.std {
        *s += EPS - 1e-5;
    }
    w
}

/// Load a site CSV into `(matrix, power column, stamps)`.
fn load(path: &str) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<u32>>) {
    let csv = Csv::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cols = csv.select(&VARS);
    let power = cols[2].clone();
    let (m, _) = build(&cols);
    let stamps = csv.stamps.iter().map(|s| stamp_of(s)).collect();
    (m, power, stamps)
}

fn list_csvs(dir: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().to_string())
        .filter(|p| p.ends_with(".csv"))
        .collect();
    v.sort();
    v
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn main() {
    let root = format!(
        "{}/projects/fold/castfold/bench_wtk/hourly",
        std::env::var("HOME").unwrap()
    );
    let train_files = list_csvs(&format!("{root}/train"));
    let test_files = list_csvs(&format!("{root}/test"));
    let max_rows: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8760);

    println!("# windcast — castfold pretrained on real WIND Toolkit sites");
    println!(
        "- corpus: {} training sites, {} hold-out sites, up to {max_rows} hourly rows each",
        train_files.len(),
        test_files.len()
    );

    // ---- stage 1: fit the tokenizer on normalized windows drawn across sites
    let t0 = std::time::Instant::now();
    let mut sample: Vec<Vec<f64>> = Vec::new();
    for p in train_files.iter().step_by(4) {
        let (m, _, _) = load(p);
        let n = m[0].len().min(max_rows);
        if sample.is_empty() {
            sample = vec![Vec::new(); m.len()];
        }
        let mut s = 0usize;
        while s + TRAIN_WIN <= n {
            let w = wfit(&m, s, TRAIN_WIN);
            for (v, c) in m.iter().enumerate() {
                sample[v].extend(c[s..s + TRAIN_WIN].iter().map(|&x| w.norm(v, x)));
            }
            s += TRAIN_WIN * 6;
        }
    }
    let q = Quantizer::fit(&sample, K1, K2, 12, Coding::Delta);
    println!(
        "- tokenizer: {} slots, fit on {} normalized rows in {:.2}s",
        q.slots(),
        sample[0].len(),
        t0.elapsed().as_secs_f64()
    );
    drop(sample);

    // ---- stage 2: fold every site, merging as we go
    // Sites are independent observations, so folding them concurrently and combining with `+` is
    // the sequential fold's own algebra, not an approximation bolted on for speed: `CastFold::merge`
    // is exact and order-free, so any thread schedule lands the identical model. Chunked so peak
    // memory is one chunk of per-site shards plus the accumulator, never all 48 at once.
    let t1 = std::time::Instant::now();
    let mut model = CastFold::with_order(&q, HIST, ORDER_CAP);
    let mut folded = 0usize;
    // Chunk width is the memory knob at corpus scale: a 7-year site shard is ~250 MB, so 16
    // concurrent shards would need 4 GB on top of the accumulator. Narrower chunks trade some core
    // utilisation for headroom; the merge is exact either way, so this changes only the schedule.
    let threads = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(rayon::current_num_threads());
    for (ci, chunk) in train_files.chunks(threads).enumerate() {
        let shards: Vec<(CastFold, usize)> = chunk
            .par_iter()
            .map(|p| {
                let (m, _, stamps) = load(p);
                let n = m[0].len().min(max_rows);
                let mut local = CastFold::with_order(&q, HIST, ORDER_CAP);
                let mut rows = 0usize;
                let mut s = 0usize;
                while s + TRAIN_WIN <= n {
                    let w = wfit(&m, s, TRAIN_WIN);
                    let norm: Vec<Vec<f64>> = m
                        .iter()
                        .enumerate()
                        .map(|(v, c)| c[s..s + TRAIN_WIN].iter().map(|&x| w.norm(v, x)).collect())
                        .collect();
                    local.fold_stamped(&q, &norm, &stamps[s..s + TRAIN_WIN]);
                    rows += TRAIN_WIN;
                    s += TRAIN_WIN;
                }
                (local, rows)
            })
            .collect();
        for (sh, rows) in &shards {
            model.merge(sh);
            folded += rows;
        }
        println!(
            "  [chunk {}] {folded} rows folded, {} counts live",
            ci + 1,
            model.signature().iter().map(|x| x.0).sum::<i64>()
        );
    }
    let fold_s = t1.elapsed().as_secs_f64();
    let sig: i64 = model.signature().iter().map(|x| x.0).sum();
    println!(
        "- folded {folded} site-rows in {fold_s:.1}s = {:.0} rows/s (order-free: exact merge)",
        folded as f64 / fold_s
    );
    println!("- counts {sig}");
    let r = model.reader();
    println!(
        "- frozen model: {:.2} MB",
        r.size_bytes() as f64 / 1.048_576e6
    );

    // ---- stage 3: zero-shot on the hold-out sites
    println!(
        "\n# ZERO-SHOT on {} hold-out sites — none of their rows were folded",
        test_files.len()
    );
    println!(
        "| T | model | windows | MAE (MW) | RMSE (MW) | CRPS (MW) | MAE (sigma) | RMSE (sigma) |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let opt = Sampling {
        temperature: 1.0,
        top_k: 32,
        count: 20,
        seed: 123,
        mean: false,
    };

    for horizon in [24usize, 48, 72] {
        let (mut pa, mut pr, mut pc) = (vec![], vec![], vec![]);
        let (mut ca, mut cr, mut cc) = (vec![], vec![], vec![]);
        let (mut za, mut zr, mut zc) = (vec![], vec![], vec![]);
        let mut sds = Vec::new();

        for p in &test_files {
            let (m, power, stamps) = load(p);
            let n = power.len().min(max_rows);
            let mu = power[..n].iter().sum::<f64>() / n as f64;
            sds.push(
                (power[..n].iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / n as f64).sqrt(),
            );
            let origins: Vec<usize> = (horizon.max(HIST + 2)..n - horizon).step_by(397).collect();
            for &i in &origins {
                let truth: Vec<f64> = (0..horizon).map(|h| power[i + h]).collect();
                let tm: Vec<Vec<f64>> = truth.iter().map(|&x| vec![x]).collect();

                let last = power[i - 1];
                pa.push(mae(&vec![vec![last]; horizon], &tm));
                pr.push(rmse(&vec![vec![last]; horizon], &tm));
                pc.push(crps(&[vec![last; horizon]], &truth));

                let ctx = &power[i - horizon..i];
                let cm = ctx.iter().sum::<f64>() / ctx.len() as f64;
                ca.push(mae(&vec![vec![cm]; horizon], &tm));
                cr.push(rmse(&vec![vec![cm]; horizon], &tm));
                let cens: Vec<Vec<f64>> = (0..20)
                    .map(|k| {
                        (0..horizon)
                            .map(|h| ctx[(k * 7 + h * 13) % ctx.len()])
                            .collect()
                    })
                    .collect();
                cc.push(crps(&cens, &truth));

                // zero-shot: normalize this site's lookback window, read the PRETRAINED counts
                let prefix: Vec<Vec<f64>> = m.iter().map(|c| c[..i].to_vec()).collect();
                let w = wfit(&prefix, i - horizon, horizon);
                let norm = w.apply(&prefix);
                let pt = r.forecast_stamped(
                    &q,
                    &norm,
                    &stamps,
                    i,
                    horizon,
                    &Sampling { mean: true, ..opt },
                );
                let pv: Vec<Vec<f64>> = pt.steps.iter().map(|s| vec![w.denorm(3, s[3])]).collect();
                za.push(mae(&pv, &tm));
                zr.push(rmse(&pv, &tm));
                let ens = r.ensemble_stamped(&q, &norm, &stamps, i, horizon, &opt);
                let em: Vec<Vec<f64>> = ens
                    .iter()
                    .map(|f| f.steps.iter().map(|s| w.denorm(3, s[3])).collect())
                    .collect();
                zc.push(crps(&em, &truth));
            }
        }
        let sd = mean(&sds);
        let row = |n: &str, w: usize, a: f64, b: f64, c: f64| {
            println!(
                "| {horizon} | {n} | {w} | {a:.3} | {b:.3} | {c:.3} | {:.3} | {:.3} |",
                a / sd,
                b / sd
            );
        };
        row(
            "persistence (last hour)",
            pa.len(),
            mean(&pa),
            mean(&pr),
            mean(&pc),
        );
        row(
            "climatology ensemble",
            ca.len(),
            mean(&ca),
            mean(&cr),
            mean(&cc),
        );
        row(
            "**windcast (zero-shot, pretrained)**",
            za.len(),
            mean(&za),
            mean(&zr),
            mean(&zc),
        );
    }
    println!("\nWindFM published (7 hold-out WIND Toolkit sites, 2013): MAE 0.918 sigma, RMSE 1.480 sigma, CRPS 0.703 sigma.");
    println!("Same dataset and protocol; different sites and year, so this is a reference band, not a paired comparison.");
}
