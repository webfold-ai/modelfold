//! `geometry_dump` — export the *actual geometry* of a fitted fold model as JSON, for the xy
//! visualization page. Nothing here is synthetic: every dataset is read straight off a model
//! fitted on a real GIFT-Eval series (`ett1/H/short`, series 0), through the same public
//! accessors production code uses.
//!
//! What "the geometry of a fold model" is, dataset by dataset (there is no weight manifold —
//! the model is a measure over a labeled lattice, so every number has an address with units):
//!
//! * `lattice`   — `DirectFold`'s (phase × horizon) marginal cell means + counts, computed from
//!   `code_ledger(0)` (the raw L0 histogram, cell-major) against `codebook().levels()`. The
//!   count-model analog of "the weights", except each pixel is nameable: "the z-space correction
//!   at hour p, h steps out".
//! * `ladder`    — per-level cells vs occupied (`Occupancy`): the backoff tower the forecast
//!   walks coarse-to-fine.
//! * `backoff`   — `DfStep::backoff` at h=1 over rolling origins: the model's own map of where
//!   it knows vs. guesses, through time.
//! * `ridge_w`   — `LinearHead::weight` as the [horizon × lookback] map "which lag drives which
//!   step" (DLinear-class banding is visible at the seasonal period).
//! * `mdl`       — the router's three candidates on the `(bits, mae)` plane (`HeadEvidence`) —
//!   the fold's loss landscape: no trajectory, one point per model.
//! * `series`    — the real tail + the routed champion's forecast and 10/90 band, so the page is
//!   grounded in the data the model actually read.

use modelfold::cast::direct::Anchor;
use modelfold::cast::foundation::Foundation;
use modelfold::cast::gift::SeriesSet;
use modelfold::cast::linear::LinearFold;
use modelfold::cast::moments::MomentAccum;
use modelfold::cast::phasefold::{DfConfig, DirectFold};
use std::fmt::Write as _;

fn json_f(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

fn json_arr(vs: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, v) in vs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&json_f(*v));
    }
    s.push(']');
    s
}

fn main() {
    let set = SeriesSet::load_dataset("ett1_H_short").expect("ett1/H/short exported");
    let season = 24usize;
    let horizon = 24usize;
    let raw = &set.series[0].values;
    let train = &raw[..set.train_end(raw.len())];

    let m = MomentAccum::fold(train);
    let (mu, sd) = (m.mean(), m.std().max(1e-9));
    let z: Vec<f64> = train.iter().map(|x| (x - mu) / sd).collect();
    let n = z.len();

    // ── DirectFold: the lattice, the ladder, the backoff trace ─────────────────────────────
    let cfg = DfConfig {
        max_horizon: horizon,
        ..DfConfig::default()
    };
    let d = DirectFold::fit(&z, season, cfg);
    let occ = d.occupancy();
    let n_phase = occ.n_phase;
    let (n_global, n_dev) = (cfg.n_global, cfg.n_deviation);
    let levels = d.codebook().levels().to_vec();
    let k = levels.len();
    let l0 = d.code_ledger(0);

    // marginal over (g, d): mean coded value + count per (phase, h) cell
    let mut lat_mean = vec![0.0f64; n_phase * horizon];
    let mut lat_n = vec![0.0f64; n_phase * horizon];
    for g in 0..n_global {
        for dv in 0..n_dev {
            for p in 0..n_phase {
                for h in 0..horizon {
                    let cell = ((g * n_dev + dv) * n_phase + p) * horizon + h;
                    let hist = &l0[cell * k..(cell + 1) * k];
                    for (c, &cnt) in hist.iter().enumerate() {
                        let w = f64::from(cnt);
                        lat_mean[p * horizon + h] += w * levels[c];
                        lat_n[p * horizon + h] += w;
                    }
                }
            }
        }
    }
    for i in 0..lat_mean.len() {
        if lat_n[i] > 0.0 {
            lat_mean[i] /= lat_n[i];
        }
    }

    // ── Higher-dimensional views ──────────────────────────────────────────────────────────
    // 4D lattice sliced two ways: (phase × horizon) means per GLOBAL bin (marginal over dev),
    // and per DEVIATION bin (marginal over global) — the two axes the 2D marginal collapsed.
    let mut lat_g = vec![0.0f64; n_global * n_phase * horizon];
    let mut lat_gn = vec![0.0f64; n_global * n_phase * horizon];
    let mut lat_d = vec![0.0f64; n_dev * n_phase * horizon];
    let mut lat_dn = vec![0.0f64; n_dev * n_phase * horizon];
    for g in 0..n_global {
        for dv in 0..n_dev {
            for p in 0..n_phase {
                for h in 0..horizon {
                    let cell = ((g * n_dev + dv) * n_phase + p) * horizon + h;
                    let hist = &l0[cell * k..(cell + 1) * k];
                    for (c, &cnt) in hist.iter().enumerate() {
                        let w = f64::from(cnt);
                        lat_g[(g * n_phase + p) * horizon + h] += w * levels[c];
                        lat_gn[(g * n_phase + p) * horizon + h] += w;
                        lat_d[(dv * n_phase + p) * horizon + h] += w * levels[c];
                        lat_dn[(dv * n_phase + p) * horizon + h] += w;
                    }
                }
            }
        }
    }
    for i in 0..lat_g.len() {
        if lat_gn[i] > 0.0 {
            lat_g[i] /= lat_gn[i];
        }
    }
    for i in 0..lat_d.len() {
        if lat_dn[i] > 0.0 {
            lat_d[i] /= lat_dn[i];
        }
    }

    // The cells' DISTRIBUTIONS (not means): per-phase histogram over codebook levels at h=1,
    // marginal over (g, d) — the model is a measure; this is the measure itself.
    let mut phist = vec![0.0f64; n_phase * k];
    for g in 0..n_global {
        for dv in 0..n_dev {
            for p in 0..n_phase {
                let cell = ((g * n_dev + dv) * n_phase + p) * horizon; // h = 0 (first step)
                let hist = &l0[cell * k..(cell + 1) * k];
                for (c, &cnt) in hist.iter().enumerate() {
                    phist[p * k + c] += f64::from(cnt);
                }
            }
        }
    }

    // Ladder MASS FLOW: effective share of the forecast from each level, averaged over rolling
    // origins at h=1. components() is coarse→fine (slot 3 = L0); the recursive shrinkage means
    // mass_L0 = w0, mass_L1 = (1−w0)·w1, …, mass_prior = ∏(1−wk) = prior_weight.
    let mut mass = [0.0f64; 5];
    let mut mass_n = 0.0f64;
    {
        let start = n.saturating_sub(1200).max(season + 2);
        let mut o = start;
        while o < n {
            let dists = d.forecast_dist(&z[..o], 1);
            let comp = dists[0].components();
            let (w0, w1, w2, w3) = (comp[3].0, comp[2].0, comp[1].0, comp[0].0);
            mass[0] += w0;
            mass[1] += (1.0 - w0) * w1;
            mass[2] += (1.0 - w0) * (1.0 - w1) * w2;
            mass[3] += (1.0 - w0) * (1.0 - w1) * (1.0 - w2) * w3;
            mass[4] += dists[0].step().prior_weight;
            mass_n += 1.0;
            o += 8;
        }
        for m in &mut mass {
            *m /= mass_n.max(1.0);
        }
    }

    // backoff at h=1 over rolling origins (last 300, stride 4)
    let mut bo_t = Vec::new();
    let mut bo_v = Vec::new();
    let start = n.saturating_sub(1200).max(season + 2);
    let mut o = start;
    while o < n {
        let st = d.forecast_steps(&z[..o], 1);
        bo_t.push(o as f64);
        bo_v.push(st[0].backoff);
        o += 4;
    }

    // ── Ridge: the [horizon × lookback] weight map ────────────────────────────────────────
    let lookback = 48usize;
    let mut lf = LinearFold::new(lookback, horizon, Anchor::Seasonal, season, false, 0);
    lf.fold(std::slice::from_ref(&z), &[], 0, n, 1);
    let read = lf.solve(10.0);
    let w = &read.head.weight; // row-major [horizon, lookback]

    // ── Router: the MDL plane + the served forecast ───────────────────────────────────────
    let f = Foundation::fit(train, season, horizon);
    let ev = f.evidence();
    let point = f.forecast(horizon);
    let qs = f.forecast_quantiles(horizon, &[0.1, 0.9]);
    let champion = format!("{}", f.head());

    // ── Emit ──────────────────────────────────────────────────────────────────────────────
    let tail_n = 168usize.min(train.len());
    let tail = &train[train.len() - tail_n..];
    let mut out = String::new();
    out.push('{');
    let _ = write!(out, "\"meta\":{{\"dataset\":\"ett1/H/short s0\",\"season\":{season},\"horizon\":{horizon},\"n_train\":{n},\"champion\":\"{champion}\",\"mu\":{},\"sd\":{}}},", json_f(mu), json_f(sd));
    let _ = write!(
        out,
        "\"lattice\":{{\"n_phase\":{n_phase},\"horizon\":{horizon},\"mean\":{},\"count\":{}}},",
        json_arr(&lat_mean),
        json_arr(&lat_n)
    );
    let _ = write!(
        out,
        "\"lat4\":{{\"n_global\":{n_global},\"n_dev\":{n_dev},\"by_global\":{},\"by_dev\":{}}},",
        json_arr(&lat_g),
        json_arr(&lat_d)
    );
    let _ = write!(
        out,
        "\"phase_hist\":{{\"k\":{k},\"levels\":{},\"counts\":{}}},",
        json_arr(&levels),
        json_arr(&phist)
    );
    let _ = write!(out, "\"ladder_mass\":{},", json_arr(&mass));
    let _ = write!(out, "\"ztrain\":{},", json_arr(&z));
    let _ = write!(
        out,
        "\"ladder\":{{\"cells\":{:?},\"occupied\":{:?}}},",
        occ.cells, occ.occupied
    );
    let _ = write!(
        out,
        "\"backoff\":{{\"t\":{},\"v\":{}}},",
        json_arr(&bo_t),
        json_arr(&bo_v)
    );
    let _ = write!(
        out,
        "\"ridge_w\":{{\"lookback\":{lookback},\"horizon\":{horizon},\"w\":{}}},",
        json_arr(w)
    );
    out.push_str("\"mdl\":[");
    for (i, e) in ev.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"head\":\"{}\",\"mae\":{},\"bits\":{}}}",
            e.head,
            json_f(e.mae),
            json_f(e.bits)
        );
    }
    out.push_str("],");
    let lo: Vec<f64> = qs.iter().map(|r| r[0]).collect();
    let hi: Vec<f64> = qs.iter().map(|r| r[1]).collect();
    let _ = write!(
        out,
        "\"series\":{{\"tail\":{},\"forecast\":{},\"lo\":{},\"hi\":{}}}",
        json_arr(tail),
        json_arr(&point),
        json_arr(&lo),
        json_arr(&hi)
    );
    out.push('}');

    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "results/castfold/geometry.json".to_string());
    if let Some(dir) = std::path::Path::new(&path).parent() {
        std::fs::create_dir_all(dir).expect("create output dir");
    }
    std::fs::write(&path, &out).expect("write json");
    eprintln!("wrote {path} ({} bytes), champion={champion}", out.len());
}
