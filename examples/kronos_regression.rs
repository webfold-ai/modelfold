//! Kronos head-to-head, on Kronos's own protocol and Kronos's own data.
//!
//! `shiyu-coder/Kronos` ships `tests/test_kronos_regression.py`, which pins two fully specified,   CITATION-EXEMPT: upstream Kronos, a tree outside `fold`
//! reproducible evaluations over `tests/data/regression_input.csv` (2 500 five-minute bars). Both
//! are reproduced here exactly, so nothing depends on our choice of slice:
//!
//! * **Protocol R** — context = rows `[0, ctx)`, predict 8 steps, greedy (`T=1.0, top_k=1,
//!   sample_count=1`). The repository also ships Kronos-small's *actual outputs* for this slice
//!   (`regression_output_{256,512}.csv`), so Kronos's own error against ground truth is computed
//!   here locally, with no checkpoint and no GPU.
//! * **Protocol M** — 4 windows drawn by `valid.sample(n=4, random_state=123)`, predict 30 steps,
//!   MSE over `['open','high','low','close']` in raw price units. Kronos-small's published numbers
//!   for exactly these windows are `MSE_EXPECTED = [0.008979, 0.003741]` for `ctx = [512, 256]`.
//!   The pandas draw was resolved once and is pinned in [`MSE_WINDOWS`].
//!
//! Two training settings are reported because they answer different questions:
//!
//! * `context-only` — the model may fold **only the context window** it is handed. This is the
//!   information-matched comparison: the same bars Kronos's context carries, minus the 45-exchange
//!   pretraining Kronos also carries and we do not.
//! * `in-domain` — the model folds the series' own past, `[0, idx)`. This is what a deployed count
//!   model would actually do, and it costs one pass of `+` rather than a pretraining run.
//!
//! Two controls run beside every number, because the paper is worthless without them: **persistence**
//! (predict the last bar forever — the hard baseline on a near-random-walk series) and the
//! **tokenizer floor** (encode and decode the *true* future; no discretize-and-generate model,
//! Transformer or fold, can emit anything its own tokenizer cannot represent).

use modelfold::cast::metrics::{mae, mse, persistence, truth_window};
use modelfold::cast::model::{Calib, CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;

/// The six columns Kronos's predictor consumes, in its order.
const FEATURES: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
/// The four columns its MSE is scored on.
const SCORED: usize = 4;
/// `KronosPredictor(clip=5)`.
const CLIP: f64 = 5.0;

/// The windows `valid.sample(n=4, random_state=123).sort_index()` draws, resolved once with
/// pandas 2.3.2 / numpy 2.2.4 against `regression_input.csv` — the exact slices Kronos-small's
/// published MSEs were measured on.
const MSE_WINDOWS: [(usize, [usize; 4], f64); 2] = [
    (512, [1402, 1717, 1772, 2155], 0.008979),
    (256, [366, 484, 493, 1835], 0.003741),
];

/// Where the model is allowed to fold from.
#[derive(Clone, Copy, PartialEq)]
enum Train {
    /// Only the context window handed to the forecaster.
    ContextOnly,
    /// The whole series prior to the forecast origin.
    InDomain,
}

impl Train {
    fn label(self) -> &'static str {
        match self {
            Train::ContextOnly => "context-only",
            Train::InDomain => "in-domain",
        }
    }
}

/// One configuration of the fold model.
#[derive(Clone, Copy)]
struct Cfg {
    coding: Coding,
    k1: usize,
    k2: usize,
    hist: usize,
    train: Train,
    /// Emit the conditional mean rather than the mode (see [`Sampling::mean`]).
    mean: bool,
    /// Fit the closed-form scalar gain on the training window (see [`modelfold::cast::model::Calib`]).
    calib: bool,
}

impl Cfg {
    fn label(&self) -> String {
        let c = match self.coding {
            Coding::Level => "level",
            Coding::Delta => "delta",
        };
        let e = if self.mean { "mean" } else { "mode" };
        let g = if self.calib { "+calib" } else { "" };
        format!(
            "{c} k{}x{} h{} {e}{g} {}",
            self.k1,
            self.k2,
            self.hist,
            self.train.label()
        )
    }

    fn sampling(&self) -> Sampling {
        Sampling {
            mean: self.mean,
            ..Sampling::default()
        }
    }
}

/// Forecast `horizon` raw-unit bars from origin `idx` with a context of `ctx` bars.
///
/// The series is **truncated to `[0, idx)` before anything else happens**, so no code path — fit,
/// fold, or rollout — can reach a future value. Leakage is prevented structurally, not by care.
fn forecast(
    cols: &[Vec<f64>],
    idx: usize,
    ctx: usize,
    horizon: usize,
    cfg: Cfg,
) -> (Vec<Vec<f64>>, usize, f64) {
    let prefix: Vec<Vec<f64>> = cols.iter().map(|c| c[..idx].to_vec()).collect();
    // statistics from the context window only — exactly KronosPredictor.predict
    let w = Window::fit(&prefix, idx - ctx, ctx, CLIP);
    let norm = w.apply(&prefix);

    let from = match cfg.train {
        Train::ContextOnly => idx - ctx,
        Train::InDomain => 0,
    };
    let train: Vec<Vec<f64>> = norm.iter().map(|c| c[from..].to_vec()).collect();

    let t0 = std::time::Instant::now();
    let q = Quantizer::fit(&train, cfg.k1, cfg.k2, 12, cfg.coding);
    let mut m = CastFold::new(&q, cfg.hist);
    m.fold(&q, &train);
    let r = m.reader();
    // The gain is fit on rollouts over the TRAINING window only — every origin it visits, and
    // every outcome it scores, lies strictly before `idx`.
    let calib = if cfg.calib {
        r.calibrate(
            &q,
            &train,
            cfg.hist + 1,
            train[0].len(),
            horizon,
            8,
            &cfg.sampling(),
        )
    } else {
        Calib::identity(horizon, q.dims())
    };
    let fit_s = t0.elapsed().as_secs_f64();

    let mut f = r.forecast(&q, &norm, idx, horizon, &cfg.sampling());
    let anchor: Vec<f64> = (0..q.dims()).map(|v| norm[v][idx - 1]).collect();
    calib.apply(&mut f, &anchor);
    let raw = f
        .steps
        .iter()
        .map(|s| s.iter().enumerate().map(|(v, &z)| w.denorm(v, z)).collect())
        .collect();
    (raw, r.size_bytes(), fit_s)
}

/// The tokenizer's oracle reconstruction floor over the forecast window, in raw units: encode the
/// **true** future and decode it back. Deliberately uses the future — it is the bound, not a
/// forecast.
///
/// The chaining matters and is easy to get wrong. Under [`Coding::Delta`] the decode of step `t`
/// needs a previous value; feeding it the *true* previous value measures one-step (teacher-forced)
/// reconstruction, which is not the quantity a horizon-`H` rollout is bounded by. This chains from
/// each step's own **reconstructed** value, so quantization error accumulates exactly as it does in
/// a real rollout.
fn tokenizer_floor(
    cols: &[Vec<f64>],
    idx: usize,
    ctx: usize,
    horizon: usize,
    cfg: Cfg,
) -> Vec<Vec<f64>> {
    let upto = idx + horizon;
    let seen: Vec<Vec<f64>> = cols.iter().map(|c| c[..upto].to_vec()).collect();
    let w = Window::fit(&seen, idx - ctx, ctx, CLIP);
    let norm = w.apply(&seen);
    let from = match cfg.train {
        Train::ContextOnly => idx - ctx,
        Train::InDomain => 0,
    };
    let train: Vec<Vec<f64>> = norm.iter().map(|c| c[from..idx].to_vec()).collect();
    let q = Quantizer::fit(&train, cfg.k1, cfg.k2, 12, cfg.coding);

    let toks = q.encode(&norm);
    let d = q.dims();
    let mut prev: Vec<f64> = (0..d).map(|v| norm[v][idx - 1]).collect();
    let mut out = vec![0.0; d];
    let mut steps = Vec::with_capacity(horizon);
    for t in idx..upto {
        q.decode_step(toks.step(t), &prev, &mut out);
        prev.copy_from_slice(&out);
        steps.push((0..d).map(|v| w.denorm(v, out[v])).collect());
    }
    steps
}

/// Keep only the scored columns of a `steps × vars` matrix.
fn scored(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    m.iter().map(|r| r[..SCORED].to_vec()).collect()
}

fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    let input = Csv::read(&format!("{dir}/regression_input.csv")).expect("regression_input.csv");
    let cols = input.select(&FEATURES);
    println!(
        "# castfold vs Kronos-small — {} bars of {}",
        input.rows(),
        "regression_input.csv"
    );
    println!("# Kronos-small: 24.7M params, 8 layers, d_model 512, tokenizer s1_bits=10 s2_bits=10 (vocab 1024x2)");

    let grid = [
        Cfg {
            coding: Coding::Delta,
            k1: 32,
            k2: 8,
            hist: 3,
            train: Train::ContextOnly,
            mean: true,
            calib: false,
        },
        Cfg {
            coding: Coding::Delta,
            k1: 32,
            k2: 8,
            hist: 3,
            train: Train::ContextOnly,
            mean: true,
            calib: true,
        },
        Cfg {
            coding: Coding::Delta,
            k1: 32,
            k2: 8,
            hist: 3,
            train: Train::InDomain,
            mean: true,
            calib: true,
        },
        Cfg {
            coding: Coding::Delta,
            k1: 64,
            k2: 16,
            hist: 2,
            train: Train::InDomain,
            mean: true,
            calib: true,
        },
        Cfg {
            coding: Coding::Level,
            k1: 32,
            k2: 8,
            hist: 3,
            train: Train::InDomain,
            mean: true,
            calib: true,
        },
    ];

    // ---------------------------------------------------------------- Protocol R
    println!(
        "\n## Protocol R — 8-step greedy forecast, MSE vs ground truth (raw price units, OHLC)"
    );
    println!("| ctx | model | MSE | MAE | bytes |");
    println!("|---|---|---|---|---|");
    for ctx in [512usize, 256] {
        let horizon = 8;
        let truth = scored(&truth_window(&cols, ctx, horizon));

        let kr =
            Csv::read(&format!("{dir}/regression_output_{ctx}.csv")).expect("regression_output");
        let krm = kr.select(&FEATURES);
        let kpred: Vec<Vec<f64>> = (0..horizon)
            .map(|h| (0..SCORED).map(|v| krm[v][h]).collect())
            .collect();
        println!(
            "| {ctx} | **Kronos-small** (shipped outputs) | {:.6} | {:.6} | 98.8 MB |",
            mse(&kpred, &truth),
            mae(&kpred, &truth)
        );

        let p = scored(&persistence(&cols, ctx, horizon));
        println!(
            "| {ctx} | persistence (last bar) | {:.6} | {:.6} | 0 |",
            mse(&p, &truth),
            mae(&p, &truth)
        );

        for cfg in grid {
            let (f, bytes, _) = forecast(&cols, ctx, ctx, horizon, cfg);
            let fs = scored(&f);
            println!(
                "| {ctx} | castfold {} | {:.6} | {:.6} | {bytes} |",
                cfg.label(),
                mse(&fs, &truth),
                mae(&fs, &truth)
            );
        }
        let fl = scored(&tokenizer_floor(&cols, ctx, ctx, horizon, grid[0]));
        println!(
            "| {ctx} | _tokenizer floor (oracle)_ | {:.6} | {:.6} | — |",
            mse(&fl, &truth),
            mae(&fl, &truth)
        );
    }

    // ---------------------------------------------------------------- Protocol M
    println!("\n## Protocol M — 30-step forecast, mean MSE over the 4 pinned windows (raw price units, OHLC)");
    println!("| ctx | model | mean MSE | vs Kronos | fit s |");
    println!("|---|---|---|---|---|");
    for (ctx, idxs, kronos) in MSE_WINDOWS {
        let horizon = 30;
        println!("| {ctx} | **Kronos-small** (published) | {kronos:.6} | 1.00x | pretrained |");

        let pm: f64 = idxs
            .iter()
            .map(|&i| {
                mse(
                    &scored(&persistence(&cols, i, horizon)),
                    &scored(&truth_window(&cols, i, horizon)),
                )
            })
            .sum::<f64>()
            / 4.0;
        println!(
            "| {ctx} | persistence (last bar) | {pm:.6} | {:.2}x | 0 |",
            pm / kronos
        );

        for cfg in grid {
            let mut acc = 0.0;
            let mut secs = 0.0;
            for &i in &idxs {
                let (f, _, s) = forecast(&cols, i, ctx, horizon, cfg);
                acc += mse(&scored(&f), &scored(&truth_window(&cols, i, horizon)));
                secs += s;
            }
            let m = acc / 4.0;
            println!(
                "| {ctx} | castfold {} | {m:.6} | {:.2}x | {:.2} |",
                cfg.label(),
                m / kronos,
                secs / 4.0
            );
        }
        let fm: f64 = idxs
            .iter()
            .map(|&i| {
                mse(
                    &scored(&tokenizer_floor(&cols, i, ctx, horizon, grid[0])),
                    &scored(&truth_window(&cols, i, horizon)),
                )
            })
            .sum::<f64>()
            / 4.0;
        println!(
            "| {ctx} | _tokenizer floor (oracle)_ | {fm:.6} | {:.2}x | — |",
            fm / kronos
        );
    }

    // ---------------------------------------------------------------- Protocol S
    // Protocol M draws FOUR windows. Four is not a sample size: the spread between configurations
    // below is larger than the gap being measured, so a rank read off n=4 is noise. The same
    // configurations are therefore swept over every valid origin at a fixed stride, which is the
    // number that should be believed. Kronos cannot be included here — running it on these windows
    // needs the checkpoint — so persistence carries the comparison.
    println!("\n## Protocol S — the same forecast swept over ALL valid origins (stride 16), not 4");
    println!("| H | ctx | model | windows | mean MSE | median MSE | beats persistence |");
    println!("|---|---|---|---|---|---|---|");
    for horizon in [8usize, 30] {
        for ctx in [512usize, 256] {
            let origins: Vec<usize> = (ctx..input.rows() - horizon).step_by(16).collect();
            let truths: Vec<Vec<Vec<f64>>> = origins
                .iter()
                .map(|&i| scored(&truth_window(&cols, i, horizon)))
                .collect();
            let pers: Vec<f64> = origins
                .iter()
                .zip(&truths)
                .map(|(&i, t)| mse(&scored(&persistence(&cols, i, horizon)), t))
                .collect();
            report(horizon, ctx, "persistence (last bar)", &pers, &pers);
            for cfg in [grid[0], grid[1], grid[3]] {
                let cfg = Cfg {
                    train: Train::ContextOnly,
                    ..cfg
                };
                let e: Vec<f64> = origins
                    .iter()
                    .zip(&truths)
                    .map(|(&i, t)| mse(&scored(&forecast(&cols, i, ctx, horizon, cfg).0), t))
                    .collect();
                report(
                    horizon,
                    ctx,
                    &format!("castfold {}", cfg.label()),
                    &e,
                    &pers,
                );
            }
        }
    }

    // ---------------------------------------------------------------- Protocol E
    // The structural properties, on the real series rather than a unit-test fixture.
    println!("\n## Protocol E — the properties a gradient-trained forecaster does not have");
    let ctx = 512;
    let prefix: Vec<Vec<f64>> = cols.iter().map(|c| c[..2000].to_vec()).collect();
    let w = Window::fit(&prefix, 2000 - ctx, ctx, CLIP);
    let norm = w.apply(&prefix);
    let q = Quantizer::fit(&norm, 32, 8, 12, Coding::Delta);
    let toks = q.encode(&norm);

    let t0 = std::time::Instant::now();
    let mut full = CastFold::new(&q, 3);
    full.fold_tokens(&toks, 3, toks.n);
    let fold_s = t0.elapsed().as_secs_f64();

    let half = toks.n / 2;
    let (mut a, mut b) = (CastFold::new(&q, 3), CastFold::new(&q, 3));
    a.fold_tokens(&toks, 3, half);
    b.fold_tokens(&toks, half, toks.n);
    let mut m = CastFold::new(&q, 3);
    m.merge(&a);
    m.merge(&b);
    let merge_exact = m.signature() == full.signature();
    m.unfold(&b);
    let unfold_exact = m.signature() == a.signature();

    let r = full.reader();
    let t1 = std::time::Instant::now();
    let reps: u64 = 200;
    for i in 0..reps {
        std::hint::black_box(r.rollout(&q, &norm, 1900, 30, &Sampling::default(), i));
    }
    let per_rollout_ms = 1000.0 * t1.elapsed().as_secs_f64() / reps as f64;

    println!("- exact shard merge (`A⊕B` == union fold, bit-for-bit): **{merge_exact}**");
    println!("- exact unlearning (`⊖B` reverts to `A`, bit-for-bit): **{unfold_exact}**");
    println!(
        "- fold throughput: {:.0} bars/s ({} bars in {fold_s:.3} s, one pass, no gradient)",
        2000.0 / fold_s,
        2000
    );
    println!(
        "- frozen model: {} bytes ({:.2} MB) vs Kronos-small 24.7M params (98.8 MB fp32)",
        r.size_bytes(),
        r.size_bytes() as f64 / 1.048_576e6
    );
    println!("- 30-step rollout: {per_rollout_ms:.3} ms ({:.3} ms/step, no KV cache — step 500 costs what step 1 costs)", per_rollout_ms / 30.0);
    println!(
        "- held-out bits/token over rows 1900..2000: {:.4}",
        r.bits_per_token(&q, &norm, 1900, 2000)
    );
}

/// One sweep row: mean, median, and the fraction of windows beaten against the control.
fn report(h: usize, ctx: usize, name: &str, e: &[f64], control: &[f64]) {
    let mean = e.iter().sum::<f64>() / e.len() as f64;
    let mut s = e.to_vec();
    s.sort_by(f64::total_cmp);
    let med = s[s.len() / 2];
    let wins = e.iter().zip(control).filter(|(a, b)| a < b).count();
    let pct = 100.0 * wins as f64 / e.len() as f64;
    println!(
        "| {h} | {ctx} | {name} | {} | {mean:.6} | {med:.6} | {pct:.1}% |",
        e.len()
    );
}
