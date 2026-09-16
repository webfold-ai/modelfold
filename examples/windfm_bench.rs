//! WindFM under the fold, on WindFM's own example protocol and example site.
//!
//! `shiyu-coder/WindFM` ships `examples/prediction_example.py` and `examples/data/121522.csv`   CITATION-EXEMPT: upstream WindFM, a tree outside `fold`
//! (420 hourly rows for one site). The protocol reproduced here is that script's, exactly:
//! `lookback = 240`, `pred_len = 80`, `clip = 5`, variables
//! `[wind_speed, wind_direction, power, density, temperature, pressure]`, scored on **power**.
//!
//! ## What this can and cannot claim
//!
//! WindFM's README publishes **no benchmark numbers** — no MAE, RMSE or CRPS, no baselines, no
//! evaluation datasets — and its 8.1M-parameter checkpoint is pretrained on ~150 billion time
//! steps across 126 000 sites and run *zero-shot*. So unlike the Kronos comparison, there is no
//! published number to stand beside, and no like-for-like setting: this crate carries no
//! pretraining corpus, and 420 rows is not one.
//!
//! What is therefore measured here is narrow and stated as such: whether the **mechanism** — a
//! closed-form hierarchical tokenizer plus a count-fold autoregressive head — produces a working
//! multivariate probabilistic forecast on this site, against controls, with no gradient step. It
//! is **not** a claim of parity with the pretrained checkpoint. Closing that gap needs the
//! pretraining corpus, which is the same missing prior-seed the tabular work already names.
//!
//! ## The circular-variable trap
//!
//! `wind_direction` spans 2.5°–358.2° in this file: it **wraps**. Quantizing degrees linearly puts
//! the codebook's widest gap exactly where the data is continuous, so north reads as maximally far
//! from north. The fix is to carry direction as `(sin θ, cos θ)` — two well-behaved bounded
//! variables — and the cost of not doing it is measured below rather than assumed.

use modelfold::cast::metrics::{crps, mae, rmse};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

/// The variables WindFM's example feeds the model.
const VARS: [&str; 6] = [
    "wind_speed",
    "wind_direction",
    "power",
    "density",
    "temperature",
    "pressure",
];
/// `lookback` in the reference script.
const LOOKBACK: usize = 240;
/// `pred_len` in the reference script.
const PRED_LEN: usize = 80;
/// `WindFMPredictor(clip=5)`.
const CLIP: f64 = 5.0;

/// How `wind_direction` enters the model.
#[derive(Clone, Copy, PartialEq)]
enum Dir {
    /// Raw degrees — the naive encoding, which puts a codebook discontinuity at north.
    Degrees,
    /// `(sin θ, cos θ)` — continuous across the wrap.
    SinCos,
}

/// Build the model's variable matrix, and report which column holds power.
fn build(cols: &[Vec<f64>], dir: Dir) -> (Vec<Vec<f64>>, usize) {
    match dir {
        Dir::Degrees => (cols.to_vec(), 2),
        Dir::SinCos => {
            let rad: Vec<f64> = cols[1].iter().map(|d| d.to_radians()).collect();
            let mut m = vec![cols[0].clone()];
            m.push(rad.iter().map(|r| r.sin()).collect());
            m.push(rad.iter().map(|r| r.cos()).collect());
            for c in &cols[2..] {
                m.push(c.clone());
            }
            (m, 3)
        }
    }
}

/// One configuration.
#[derive(Clone, Copy)]
struct Cfg {
    dir: Dir,
    k1: usize,
    k2: usize,
    hist: usize,
    coding: Coding,
    mean: bool,
}

impl Cfg {
    fn label(&self) -> String {
        let d = if self.dir == Dir::SinCos {
            "sincos"
        } else {
            "degrees"
        };
        let c = if self.coding == Coding::Delta {
            "delta"
        } else {
            "level"
        };
        let e = if self.mean { "mean" } else { "mode" };
        format!("{c} dir={d} k{}x{} h{} {e}", self.k1, self.k2, self.hist)
    }
}

/// Forecast `horizon` steps of every variable from origin `idx`, in raw units.
///
/// As in the Kronos benchmark the series is truncated to `[0, idx)` first, so no fit, fold or
/// rollout path can reach a future value.
fn forecast(
    cols: &[Vec<f64>],
    idx: usize,
    horizon: usize,
    cfg: Cfg,
    opt: &Sampling,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, usize) {
    let (m, pcol) = build(cols, cfg.dir);
    let prefix: Vec<Vec<f64>> = m.iter().map(|c| c[..idx].to_vec()).collect();
    let w = Window::fit(&prefix, idx - LOOKBACK, LOOKBACK, CLIP);
    let norm = w.apply(&prefix);

    let q = Quantizer::fit(&norm, cfg.k1, cfg.k2, 12, cfg.coding);
    let mut model = CastFold::new(&q, cfg.hist);
    model.fold(&q, &norm);
    let r = model.reader();

    let ens = r.ensemble(&q, &norm, idx, horizon, opt);
    let members: Vec<Vec<f64>> = ens
        .iter()
        .map(|f| f.steps.iter().map(|s| w.denorm(pcol, s[pcol])).collect())
        .collect();

    let point = r.forecast(
        &q,
        &norm,
        idx,
        horizon,
        &Sampling {
            mean: cfg.mean,
            ..*opt
        },
    );
    let pt: Vec<Vec<f64>> = point
        .steps
        .iter()
        .map(|s| vec![w.denorm(pcol, s[pcol])])
        .collect();
    (pt, members, r.size_bytes())
}

/// A **climatological ensemble**: `m` members, each step drawn i.i.d. from the empirical
/// distribution of power over the context window.
///
/// This baseline exists because CRPS is not a fair axis on which to compare a probabilistic
/// forecast against a deterministic one. A single-member ensemble's CRPS degenerates to its MAE,
/// so persistence is structurally penalised on that metric and any spread at all looks like a win.
/// Climatology is a genuine probabilistic forecast — poorly *sharpened* but properly calibrated to
/// the site — and is the honest comparator for a CRPS claim.
fn climatology(power: &[f64], idx: usize, horizon: usize, m: usize) -> Vec<Vec<f64>> {
    let ctx = &power[idx - LOOKBACK..idx];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..m)
        .map(|_| {
            (0..horizon)
                .map(|_| ctx[(next() % ctx.len() as u64) as usize])
                .collect()
        })
        .collect()
}

/// Ground-truth power over the forecast window, as a `steps × 1` matrix and a flat vector.
fn truth_power(cols: &[Vec<f64>], idx: usize, horizon: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let flat: Vec<f64> = (0..horizon).map(|h| cols[2][idx + h]).collect();
    (flat.iter().map(|&x| vec![x]).collect(), flat)
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let csv = Csv::read(&format!("{dir}/wind_121522.csv")).expect("wind_121522.csv");
    let cols = csv.select(&VARS);
    println!(
        "# castfold on WindFM's example site — {} hourly rows, {}",
        csv.rows(),
        "examples/data/121522.csv"
    );
    println!("# WindFM: 8.1M params, decoder-only Transformer, pretrained ~150e9 steps / 126,000 sites, run zero-shot.");
    println!("# WindFM publishes no MAE/RMSE/CRPS and no baselines, so there is no published number to sit beside.");
    println!(
        "# These rows measure the MECHANISM in-domain on 240 rows. They are not a parity claim.\n"
    );

    let probabilistic = Sampling {
        temperature: 1.0,
        top_k: 8,
        count: 50,
        seed: 123,
        mean: false,
    };

    let grid = [
        Cfg {
            dir: Dir::SinCos,
            k1: 32,
            k2: 8,
            hist: 3,
            coding: Coding::Delta,
            mean: true,
        },
        Cfg {
            dir: Dir::Degrees,
            k1: 32,
            k2: 8,
            hist: 3,
            coding: Coding::Delta,
            mean: true,
        },
        Cfg {
            dir: Dir::SinCos,
            k1: 32,
            k2: 8,
            hist: 3,
            coding: Coding::Level,
            mean: true,
        },
        Cfg {
            dir: Dir::SinCos,
            k1: 32,
            k2: 8,
            hist: 3,
            coding: Coding::Delta,
            mean: false,
        },
    ];

    // ------------------------------------------------- Protocol W: the author's exact example
    println!("## Protocol W — the reference script exactly: lookback {LOOKBACK}, pred_len {PRED_LEN}, scored on power (MW)");
    println!("| model | MAE | RMSE | CRPS | bytes |");
    println!("|---|---|---|---|---|");
    let (t_mat, t_flat) = truth_power(&cols, LOOKBACK, PRED_LEN);

    let last = cols[2][LOOKBACK - 1];
    let pers: Vec<Vec<f64>> = vec![vec![last]; PRED_LEN];
    println!(
        "| persistence (last hour) | {:.4} | {:.4} | {:.4} | 0 |",
        mae(&pers, &t_mat),
        rmse(&pers, &t_mat),
        crps(&[vec![last; PRED_LEN]], &t_flat)
    );

    let cmean = cols[2][..LOOKBACK].iter().sum::<f64>() / LOOKBACK as f64;
    let clim: Vec<Vec<f64>> = vec![vec![cmean]; PRED_LEN];
    println!(
        "| climatology mean (point) | {:.4} | {:.4} | {:.4} | 0 |",
        mae(&clim, &t_mat),
        rmse(&clim, &t_mat),
        crps(&[vec![cmean; PRED_LEN]], &t_flat)
    );
    let cens = climatology(&cols[2], LOOKBACK, PRED_LEN, 50);
    println!(
        "| climatology ensemble (50 draws) | {:.4} | {:.4} | {:.4} | 0 |",
        mae(&clim, &t_mat),
        rmse(&clim, &t_mat),
        crps(&cens, &t_flat)
    );

    for cfg in grid {
        let (pt, ens, bytes) = forecast(&cols, LOOKBACK, PRED_LEN, cfg, &probabilistic);
        println!(
            "| castfold {} | {:.4} | {:.4} | {:.4} | {bytes} |",
            cfg.label(),
            mae(&pt, &t_mat),
            rmse(&pt, &t_mat),
            crps(&ens, &t_flat)
        );
    }

    // ------------------------------------------------- Protocol WS: every origin, not one
    // One window is one window. The reference script forecasts from a single origin; that cannot
    // separate a working mechanism from a lucky slice, so the same protocol is swept over every
    // origin the 420-row file admits.
    println!("\n## Protocol WS — swept over every valid origin (stride 4), scored on power (MW)");
    println!("| H | model | windows | mean MAE | mean RMSE | mean CRPS | beats persistence |");
    println!("|---|---|---|---|---|---|---|");
    for horizon in [24usize, PRED_LEN] {
        let origins: Vec<usize> = (LOOKBACK..csv.rows() - horizon).step_by(4).collect();
        let truths: Vec<(Vec<Vec<f64>>, Vec<f64>)> = origins
            .iter()
            .map(|&i| truth_power(&cols, i, horizon))
            .collect();

        let pers: Vec<f64> = origins
            .iter()
            .zip(&truths)
            .map(|(&i, (tm, _))| mae(&vec![vec![cols[2][i - 1]]; horizon], tm))
            .collect();
        let pr: Vec<f64> = origins
            .iter()
            .zip(&truths)
            .map(|(&i, (tm, _))| rmse(&vec![vec![cols[2][i - 1]]; horizon], tm))
            .collect();
        let pc: Vec<f64> = origins
            .iter()
            .zip(&truths)
            .map(|(&i, (_, tf))| crps(&[vec![cols[2][i - 1]; horizon]], tf))
            .collect();
        row(horizon, "persistence (last hour)", &pers, &pr, &pc, &pers);

        let cm: Vec<f64> = origins
            .iter()
            .map(|&i| cols[2][i - LOOKBACK..i].iter().sum::<f64>() / LOOKBACK as f64)
            .collect();
        let ca: Vec<f64> = cm
            .iter()
            .zip(&truths)
            .map(|(&m, (tm, _))| mae(&vec![vec![m]; horizon], tm))
            .collect();
        let cr: Vec<f64> = cm
            .iter()
            .zip(&truths)
            .map(|(&m, (tm, _))| rmse(&vec![vec![m]; horizon], tm))
            .collect();
        let cc: Vec<f64> = origins
            .iter()
            .zip(&truths)
            .map(|(&i, (_, tf))| crps(&climatology(&cols[2], i, horizon, 50), tf))
            .collect();
        row(
            horizon,
            "climatology ensemble (50 draws)",
            &ca,
            &cr,
            &cc,
            &pers,
        );

        for cfg in [grid[0], grid[3], grid[1]] {
            let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
            for (&i, (tm, tf)) in origins.iter().zip(&truths) {
                let (pt, ens, _) = forecast(&cols, i, horizon, cfg, &probabilistic);
                a.push(mae(&pt, tm));
                b.push(rmse(&pt, tm));
                c.push(crps(&ens, tf));
            }
            row(
                horizon,
                &format!("castfold {}", cfg.label()),
                &a,
                &b,
                &c,
                &pers,
            );
        }
    }

    // ------------------------------------------------- Protocol WE: the structural properties
    println!("\n## Protocol WE — merge/unfold on the real site");
    let (m, _) = build(&cols, Dir::SinCos);
    let w = Window::fit(&m, 0, LOOKBACK, CLIP);
    let norm = w.apply(&m);
    let q = Quantizer::fit(&norm, 32, 8, 12, Coding::Delta);
    let toks = q.encode(&norm);
    let mut full = CastFold::new(&q, 3);
    full.fold_tokens(&toks, 3, toks.n);
    let half = toks.n / 2;
    let (mut a, mut b) = (CastFold::new(&q, 3), CastFold::new(&q, 3));
    a.fold_tokens(&toks, 3, half);
    b.fold_tokens(&toks, half, toks.n);
    let mut mm = CastFold::new(&q, 3);
    mm.merge(&a);
    mm.merge(&b);
    let merged = mm.signature() == full.signature();
    mm.unfold(&b);
    let unfolded = mm.signature() == a.signature();
    println!("- two half-site shards merge to the union fold, bit-for-bit: **{merged}**");
    println!("- unfolding the second shard reverts to the first, bit-for-bit: **{unfolded}**");
    println!();
    println!(
        "  A fleet operator's real requirement is exactly this: fold each site independently,"
    );
    println!(
        "  combine without retraining, and *remove* a site's contribution on contract exit with"
    );
    println!("  a subtraction rather than a retraining run.");
}

/// One sweep row.
fn row(h: usize, name: &str, a: &[f64], b: &[f64], c: &[f64], control: &[f64]) {
    let m = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let wins = a.iter().zip(control).filter(|(x, y)| x < y).count();
    println!(
        "| {h} | {name} | {} | {:.4} | {:.4} | {:.4} | {:.1}% |",
        a.len(),
        m(a),
        m(b),
        m(c),
        100.0 * wins as f64 / a.len() as f64
    );
}
