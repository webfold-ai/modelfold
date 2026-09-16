//! `gift_eval_prior` — Gate 5 (the prior-seed) re-attempted as pure composition of existing
//! primitives, each aimed at one of the three mechanisms the pre-registered record measured as
//! the killers (`6fee580` GATE 5 FAILS; `56362ee`/`aefbc59` pooling fails):
//!
//! 1. **Unit mismatch** (~5.6× of the failure): every series z-scored by its own train stats
//!    ([`MomentAccum`]), and the prior's schema is the TARGET's own —
//!    `DirectFold::fit(target).cleared()` (the frozen-schema mechanism `aefbc59` itself
//!    prescribed), donors folded into it via `fold_more`. Donor values can no longer land in
//!    extremal bins of someone else's scale.
//! 2. **Phase misalignment** (what survived z-matching; seasonal configs −25.8%): `phase = τ mod
//!    season` is an index, not a clock, so each donor is ROTATED before folding — its phase-binned
//!    climatology peak (one tiny fold) aligned to the target's. An index becomes a clock by
//!    aligning the one landmark both series share.
//! 3. **α-saturation / occupied-cell pollution** ("the table gets fuller and the forecast gets
//!    worse"): the prior is NEVER merged into the target's table. It is a **gated fallback**,
//!    blended per step by the target's own [`DfStep::prior_weight`] — the share of the forecast
//!    that already degraded to "I know nothing". Where the target's ladder has evidence, the
//!    prior's contribution is structurally zero; it can only displace ignorance, never knowledge.
//!    This is the Kneser–Ney shape (`tabular.rs`: "the reserved NB mass flows to the
//!    most-specific SEEN coordinate") applied across models: the reserved mass flows to the
//!    donor prior instead of to the unconditional mean.
//!
//! Both arms are always scored: `castfold-direct-solo` (control, bit-identical to the no-prior
//! path) and `castfold-direct-priorgate`. Donors are same-task siblings, leave-one-out (the
//! target's own series is never in its prior).
//!
//! ```text
//! cargo run --release -p modelfold --bin gift_eval_prior -- \
//!   --task hospital/M/short --task car_parts/M/short --out results/castfold/prior_gate.csv
//! ```

use modelfold::arch::foldnet::RandomLayer;
use modelfold::boost::{apply_quantile_edges, fit_quantile_edges, train_gbm, Loss};
use modelfold::cast::gift::{
    dataset_file_name, default_data_dir, domain_and_variates, impute_forward, SeriesSet,
};
use modelfold::cast::gluonts::season_for_freq;
use modelfold::cast::metrics::{self, GiftAccum};
use modelfold::cast::moments::MomentAccum;
use modelfold::cast::phasefold::{DfConfig, DirectFold};
use modelfold::foldtrain::FoldTrainer;
use std::io::Write;

/// Lag features per training pair — the last `LAGS` z-values of the context.
const LAGS: usize = 8;
/// Total feature width: lags + normalized horizon + normalized phase + the prior's own forecast
/// (stacking — every corrector sees what the base model predicted).
const FEAT: usize = LAGS + 3;
/// Reservoir width for the `RandomLayer` arm (the 24-architecture sweep's winner shape:
/// random nonlinear expansion + ridge readout).
const HIDDEN: usize = 64;

/// Donor series folded into each target's prior — bounded so the prior build is O(DONORS), not
/// O(series²) per task.
const DONORS: usize = 8;

fn zstats(xs: &[f64]) -> (f64, f64) {
    let m = MomentAccum::fold(xs);
    (m.mean(), m.std().max(1e-9))
}

/// Phase of the series' climatology peak: mean by `τ mod season`, argmax. One pass, O(n).
fn climatology_peak(z: &[f64], season: usize) -> usize {
    if season < 2 || z.len() < season {
        return 0;
    }
    let mut sum = vec![0.0f64; season];
    let mut cnt = vec![0u32; season];
    for (t, &v) in z.iter().enumerate() {
        sum[t % season] += v;
        cnt[t % season] += 1;
    }
    let mut best = 0;
    let mut best_v = f64::NEG_INFINITY;
    for p in 0..season {
        if cnt[p] > 0 {
            let m = sum[p] / f64::from(cnt[p]);
            if m > best_v {
                best_v = m;
                best = p;
            }
        }
    }
    best
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tasks: Vec<String> = Vec::new();
    let mut out_path = std::path::PathBuf::from("results/castfold/prior_gate.csv");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                tasks.push(args.get(i).cloned().expect("--task needs a value"));
            }
            "--out" => {
                i += 1;
                out_path = std::path::PathBuf::from(args.get(i).expect("--out needs a value"));
            }
            other => panic!("unknown argument {other:?}"),
        }
        i += 1;
    }
    assert!(
        !tasks.is_empty(),
        "usage: gift_eval_prior --task DATASET/FREQ/TERM [--task ...] [--out PATH]"
    );

    std::fs::create_dir_all(
        out_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new(".")),
    )
    .expect("create output dir");
    let mut out = std::fs::File::create(&out_path).expect("create output csv");
    writeln!(out, "dataset,model,eval_metrics/MASE[0.5],eval_metrics/MAE[0.5],eval_metrics/ND[0.5],domain,num_variates").unwrap();

    let t0 = std::time::Instant::now();
    for (ti, task) in tasks.iter().enumerate() {
        let dataset_key = task.split('/').next().unwrap_or(task);
        let path = default_data_dir().join(dataset_file_name(task));
        eprintln!("[{}/{}] {task}", ti + 1, tasks.len());
        let Ok(set) = SeriesSet::load(&path) else {
            eprintln!("  SKIP: could not load {path:?}");
            continue;
        };
        let season = season_for_freq(&set.freq);
        let seasonality = metrics::seasonality_for_freq(&set.freq);
        let mut cfg = DfConfig::default();
        let max_horizon = (0..set.series.len())
            .find_map(|si| set.test_window(si, 0))
            .map(|tw| tw.target.len())
            .unwrap_or(48);
        cfg.max_horizon = max_horizon.max(1);

        // Per-series z-scored trains + climatology peaks, computed once.
        let n = set.series.len();
        let prepped: Vec<Option<(Vec<f64>, f64, f64, usize)>> = (0..n)
            .map(|si| {
                let train = set.train(&set.series[si]);
                if train.len() < 2 {
                    return None;
                }
                let imp = impute_forward(train);
                let (mu, sd) = zstats(&imp);
                let z: Vec<f64> = imp.iter().map(|x| (x - mu) / sd).collect();
                let peak = climatology_peak(&z, season);
                Some((z, mu, sd, peak))
            })
            .collect();

        let mut solo = GiftAccum::default();
        let mut gated = GiftAccum::default();
        let mut inverted = GiftAccum::default();
        let mut a_ridge = GiftAccum::default();
        let mut a_res = GiftAccum::default();
        let mut a_gbm = GiftAccum::default();

        for si in 0..n {
            let Some((z_train, mu, sd, peak)) = &prepped[si] else {
                continue;
            };
            let target = DirectFold::fit(z_train, season, cfg.clone());

            // The prior: target's own frozen schema, donors folded in — never the target itself.
            let mut prior = target.cleared();
            let mut folded_donors = 0usize;
            for step in 1..n {
                if folded_donors >= DONORS {
                    break;
                }
                let dj = (si + step * (n / DONORS).max(1)) % n;
                if dj == si {
                    continue;
                }
                let Some((dz, _, _, dpeak)) = &prepped[dj] else {
                    continue;
                };
                // Rotate the donor so its climatology peak lands on the target's phase index —
                // an index becomes a clock by aligning the shared landmark.
                let k = if season >= 2 {
                    (dpeak + season - peak) % season
                } else {
                    0
                };
                if dz.len() <= k + 2 {
                    continue;
                }
                prior.fold_more(&dz[k..]);
                folded_donors += 1;
            }

            // THE INVERSION — the prior is primary; the target's own train folds a CORRECTION
            // against the prior's forecasts: `(Σ residual, n)` keyed `(phase(τ), h)`, read with
            // the same `n/(n+α)` shrinkage toward zero everything else here uses. This is
            // boostfold's leaf formula (`-Σgrad/(Σhess+λ)` at squared loss = the shrunk mean
            // residual) — one gradient-boosting round with the corpus prior as the base model.
            // v1's gate (below) keeps the target primary and only lets the prior displace
            // ignorance; this arm is the foundation-model shape: prior everywhere, per-series
            // data as the fine-tune, closed-form.
            let n_train = z_train.len();
            let min_ctx = season.max(8).min(n_train.saturating_sub(2)).max(1);
            let stride = ((n_train.saturating_sub(min_ctx)) / 512).max(1);
            let h_max = cfg.max_horizon;
            let mut corr_sum = vec![0.0f64; season.max(1) * h_max];
            let mut corr_n = vec![0u32; season.max(1) * h_max];
            // Training pairs shared by EVERY corrector arm: the cell table (invert), ridge,
            // reservoir, GBM — one pass over strided train origins, each face is one more reader.
            let mut feats: Vec<f32> = Vec::new();
            let mut ys: Vec<f32> = Vec::new();
            let mut o = min_ctx.max(LAGS);
            while o < n_train {
                let avail = n_train - o; // τ = o-1+h needs h ≤ avail
                let h_here = h_max.min(avail);
                if h_here == 0 {
                    break;
                }
                let steps = prior.forecast_steps(&z_train[..o], h_here);
                for (hi_, st) in steps.iter().enumerate() {
                    let tau = o - 1 + hi_ + 1;
                    let cell = (tau % season.max(1)) * h_max + hi_;
                    let r = z_train[tau] - st.value;
                    corr_sum[cell] += r;
                    corr_n[cell] += 1;
                    for &lz in &z_train[o - LAGS..o] {
                        feats.push(lz as f32);
                    }
                    feats.push((hi_ + 1) as f32 / h_max as f32);
                    feats.push((tau % season.max(1)) as f32 / season.max(1) as f32);
                    feats.push(st.value as f32);
                    ys.push(r as f32);
                }
                o += stride;
            }
            let rows = ys.len();

            // Arm: ridge corrector (FoldTrainer — one accumulation, one Cholesky).
            let ridge_head = (rows > FEAT).then(|| {
                let mut t = FoldTrainer::new(FEAT, 1, 0.0, true);
                t.fold(&feats, &ys, rows);
                t.solve(Some(1.0))
            });
            // Arm: reservoir corrector (RandomLayer tanh expansion + ridge readout — the
            // 24-architecture sweep's measured winner shape).
            let res_pair = (rows > HIDDEN).then(|| {
                let layer = RandomLayer::new(FEAT, HIDDEN, 42 + si as u64);
                let hidden = layer.map(&feats, rows);
                let mut t = FoldTrainer::new(HIDDEN, 1, 0.0, true);
                t.fold(&hidden, &ys, rows);
                (layer, t.solve(Some(10.0)))
            });
            // Arm: GBM corrector (boostfold — the real gradient-boosted trees, not one leaf).
            let gbm_pair = (rows > 64).then(|| {
                let cols_f64: Vec<Vec<f64>> = (0..FEAT)
                    .map(|f| (0..rows).map(|r| f64::from(feats[r * FEAT + f])).collect())
                    .collect();
                let y64: Vec<f64> = ys.iter().map(|&v| f64::from(v)).collect();
                let edges: Vec<Vec<f64>> =
                    cols_f64.iter().map(|c| fit_quantile_edges(c, 32)).collect();
                let bins: Vec<Vec<u32>> = cols_f64
                    .iter()
                    .zip(&edges)
                    .map(|(c, e)| apply_quantile_edges(c, e))
                    .collect();
                let model = train_gbm(&bins, &y64, 32, 1.0, 0.0, 3, 20, 30, 0.1, Loss::Squared);
                (edges, model)
            });

            for wi in 0..set.windows {
                let Some(tw) = set.test_window(si, wi) else {
                    continue;
                };
                let horizon = tw.target.len();
                if tw.context.is_empty() {
                    continue;
                }
                let ctx = impute_forward(tw.context);
                let z_ctx: Vec<f64> = ctx.iter().map(|x| (x - mu) / sd).collect();
                let t_steps = target.forecast_steps(&z_ctx, horizon);
                let p_steps = prior.forecast_steps(&z_ctx, horizon);

                let mut m_solo = vec![0.0f64; horizon];
                let mut m_gate = vec![0.0f64; horizon];
                let mut m_inv = vec![0.0f64; horizon];
                let mut m_ridge = vec![0.0f64; horizon];
                let mut m_res = vec![0.0f64; horizon];
                let mut m_gbm = vec![0.0f64; horizon];
                let ctx_last = z_ctx.len() - 1;
                for h in 0..horizon {
                    let tv = mu + sd * t_steps[h].value;
                    let pv = mu + sd * p_steps[h].value;
                    let pw = t_steps[h].prior_weight.clamp(0.0, 1.0);
                    m_solo[h] = tv;
                    m_gate[h] = (1.0 - pw) * tv + pw * pv;
                    let tau = ctx_last + h + 1;
                    let cell = (tau % season.max(1)) * h_max + h.min(h_max - 1);
                    let corr = corr_sum[cell] / (f64::from(corr_n[cell]) + 8.0);
                    m_inv[h] = mu + sd * (p_steps[h].value + corr);

                    // Shared feature row for the three learned correctors.
                    let mut row = [0.0f32; FEAT];
                    if z_ctx.len() >= LAGS {
                        for (k, &lz) in z_ctx[z_ctx.len() - LAGS..].iter().enumerate() {
                            row[k] = lz as f32;
                        }
                    }
                    row[LAGS] = (h + 1) as f32 / h_max as f32;
                    row[LAGS + 1] = (tau % season.max(1)) as f32 / season.max(1) as f32;
                    row[LAGS + 2] = p_steps[h].value as f32;

                    m_ridge[h] = match &ridge_head {
                        Some(head) => mu + sd * (p_steps[h].value + head.predict(&row, 1)[0]),
                        None => pv,
                    };
                    m_res[h] = match &res_pair {
                        Some((layer, head)) => {
                            let hid = layer.map(&row, 1);
                            mu + sd * (p_steps[h].value + head.predict(&hid, 1)[0])
                        }
                        None => pv,
                    };
                    m_gbm[h] = match &gbm_pair {
                        Some((edges, model)) => {
                            let bins: Vec<u32> = (0..FEAT)
                                .map(|f| {
                                    let v = f64::from(row[f]);
                                    edges[f].partition_point(|&e| e < v) as u32
                                })
                                .collect();
                            mu + sd * (p_steps[h].value + model.predict_row(&bins))
                        }
                        None => pv,
                    };
                }
                // Point-forecast arms only: degenerate quantiles, same shape both arms, so
                // MASE/MAE/ND are the comparison and quantile columns are not quoted.
                let seasonal_err = metrics::seasonal_error(tw.context, seasonality);
                for (acc, m) in [
                    (&mut solo, &m_solo),
                    (&mut gated, &m_gate),
                    (&mut inverted, &m_inv),
                    (&mut a_ridge, &m_ridge),
                    (&mut a_res, &m_res),
                    (&mut a_gbm, &m_gbm),
                ] {
                    let q: Vec<[f64; 9]> = m.iter().map(|&v| [v; 9]).collect();
                    acc.update(m, &q, &m.clone(), &m.clone(), tw.target, seasonal_err);
                }
            }
        }

        let (domain, num_variates) = domain_and_variates(dataset_key);
        let arms = [
            ("castfold-direct-solo", solo.finish()),
            ("castfold-direct-priorgate", gated.finish()),
            ("castfold-direct-priorinvert", inverted.finish()),
            ("castfold-direct-priorridge", a_ridge.finish()),
            ("castfold-direct-priorreservoir", a_res.finish()),
            ("castfold-direct-priorgbm", a_gbm.finish()),
        ];
        for (name, r) in &arms {
            writeln!(
                out,
                "{task},{name},{:.6},{:.6},{:.6},{domain},{num_variates}",
                r.mase_median, r.mae_median, r.nd_median
            )
            .unwrap();
        }
        out.flush().unwrap();
        eprintln!(
            "  solo={:.4} gate={:.4} invert={:.4} ridge={:.4} reservoir={:.4} gbm={:.4}  ({:.1}s elapsed)",
            arms[0].1.mase_median,
            arms[1].1.mase_median,
            arms[2].1.mase_median,
            arms[3].1.mase_median,
            arms[4].1.mase_median,
            arms[5].1.mase_median,
            t0.elapsed().as_secs_f64()
        );
    }
    eprintln!("done in {:.1}s -> {out_path:?}", t0.elapsed().as_secs_f64());
}
