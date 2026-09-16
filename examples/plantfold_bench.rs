//! plantfold_bench — cross-plant (cross-Type) merge on AI4I 2020 real data.
//!
//! AI4I 2020 ships with three product Types (L/M/H) that form natural "plants" for a
//! cross-plant merge test — different failure-rate base rates (3.9% / 2.8% / 2.1%), different
//! operating regimes, the exact non-IID distribution FL literature predicts will challenge
//! any federation. This measures whether exact count-fold merge (PlantMixture, on
//! CastFold) improves or degrades forecasting and anomaly detection relative to
//! solo per-Type models, and verifies the structural exactness guarantees (merge bit-for-bit,
//! unfold exact removal) on real data.
//!
//! ## Protocols
//!
//! P1. **Forecast vs persistence by Type** — solo per-Type models vs the three-Type merge,
//!      H=10, one multivariate forecast (all sensor channels). Measured as win rate over
//!      persistence origins per Type.
//! P2. **Structural exactness** — merge of Types A+B matches sequential fold; unfold a Type
//!      recovers exactly the remaining Types.
//! P3. **Health-score AUC vs real failure labels** — `CastReader::anomaly_scores` scored on
//!      held-out rows only (no train/test leakage), evaluated per Type against the binary
//!      Machine failure label. AUC computed by the rank-sum form in `plant::sensor::auc`.
//! P4. **Synthetic fidelity** — autoregressive generation from the pooled-quantizer model,
//!      compared to real per-Type distributions (mean ± std). Tool wear is documented as
//!      expectedly poor under Coding::Delta (error accumulates over rollout — a known,
//!      disclosed property cast/mod.rs already warns about).

use std::time::Instant;

use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{read_column_strings, Csv, Window};
use modelfold::cast::Coding;
use modelfold::plant::sensor::{self, PlantMixture, PlantSeed};

const SENSOR_COLS: [&str; 5] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
];
const FAILURE_COL: &str = "Machine failure";

// ═══════════════════════════════════════════════════════════════════════════════
// helpers
// ═══════════════════════════════════════════════════════════════════════════════

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn rho2(series: &[f64], lag: usize) -> f64 {
    let n = series.len().saturating_sub(lag);
    if n < 4 {
        return f64::NAN;
    }
    let m = mean(series);
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let dx = series[i + lag] - series[i];
        num += dx * dx;
    }
    for &x in series {
        let d = x - m;
        den += d * d;
    }
    1.0 - num / (n as f64 * 2.0 * den / series.len().max(1) as f64).max(1e-12)
}

fn load() -> (Vec<Vec<f64>>, Vec<bool>, Vec<String>) {
    let path = format!(
        "{}/projects/fold/data/ai4i2020/ai4i2020.csv",
        std::env::var("HOME").unwrap()
    );
    let csv = Csv::read(&path).unwrap_or_else(|e| panic!("read ai4i2020: {e} — path: {path}"));
    let cols = csv.select(&SENSOR_COLS);
    let labels: Vec<bool> = csv.select(&[FAILURE_COL])[0]
        .iter()
        .map(|&x| x > 0.5)
        .collect();

    // Type column is string (UDI=0, Product_ID=1, Type=2) — Csv::read only retains column 0 as
    // text, so this used to re-read the whole file a second time with its own read_to_string just
    // to pull one field per row. read_column_strings streams that in one pass instead of two.
    let types =
        read_column_strings(&path, 2).unwrap_or_else(|e| panic!("read ai4i2020 Type column: {e}"));

    (cols, labels, types)
}

fn by_type(
    cols: &[Vec<f64>],
    labels: &[bool],
    types: &[String],
    target: &str,
) -> (Vec<Vec<f64>>, Vec<bool>) {
    let idx: Vec<usize> = types
        .iter()
        .enumerate()
        .filter(|(_, t)| *t == target)
        .map(|(i, _)| i)
        .collect();
    let sub: Vec<Vec<f64>> = (0..cols.len())
        .map(|c| idx.iter().map(|&i| cols[c][i]).collect())
        .collect();
    let sub_labels: Vec<bool> = idx.iter().map(|&i| labels[i]).collect();
    (sub, sub_labels)
}

// ═══════════════════════════════════════════════════════════════════════════════
// main
// ═══════════════════════════════════════════════════════════════════════════════

fn main() {
    let (cols, labels, types) = load();
    let n = cols[0].len();
    let n_fail = labels.iter().filter(|&&l| l).count();
    println!("# PlantFold cross-Type merge — AI4I 2020 real data");
    println!(
        "# {n} rows, 5 sensor channels: {v}",
        v = SENSOR_COLS.join(", ")
    );
    println!(
        "# {n_fail} failure rows ({pct:.3}%)",
        pct = 100.0 * n_fail as f64 / n as f64
    );

    // ── Split by Type (L/M/H) ──
    let (cols_l, labels_l) = by_type(&cols, &labels, &types, "L");
    let (cols_m, labels_m) = by_type(&cols, &labels, &types, "M");
    let (cols_h, labels_h) = by_type(&cols, &labels, &types, "H");
    for (name, c, lb) in [
        ("L", &cols_l, &labels_l),
        ("M", &cols_m, &labels_m),
        ("H", &cols_h, &labels_h),
    ] {
        let nf = lb.iter().filter(|&&f| f).count();
        println!(
            "#   Type {name}: {rows} rows, {nf} failures ({pct:.3}%)",
            rows = c[0].len(),
            pct = 100.0 * nf as f64 / c[0].len().max(1) as f64
        );
    }

    // ── ρ² gate per Type on tool wear (the channel with real structure) ──
    println!(
        "# ρ²(tool_wear, lag=1): L={:.3} M={:.3} H={:.3} — gate {}",
        rho2(&cols_l[4], 1),
        rho2(&cols_m[4], 1),
        rho2(&cols_h[4], 1),
        if rho2(&cols_l[4], 1) > 0.01 {
            "OPEN for L/M"
        } else {
            "SHUT"
        }
    );

    // ── Stratified pooled quantizer (equal sample per Type) ──
    let clip = 5.0;
    let (k1, k2, hist, coding) = (32usize, 8usize, 6usize, Coding::Delta);
    // Order cap for every CastFold below — the plain (uncapped) fold writes one entry per order
    // per emitted slot, and order defaults to hist*slots+slots (6*10+10=70 here). Uncapped, this
    // benchmark measured over 1 GB resident memory against a 522 KB input file. See
    // `PlantMixture::new`'s docs for the full accounting.
    let order_cap = 8usize;
    let min_tl = cols_l[0].len().min(cols_m[0].len()).min(cols_h[0].len());
    let mut pooled: Vec<Vec<f64>> = vec![vec![0.0; 0]; SENSOR_COLS.len()];
    for (c, _) in [
        (&cols_l, &labels_l),
        (&cols_m, &labels_m),
        (&cols_h, &labels_h),
    ] {
        for v in 0..SENSOR_COLS.len() {
            pooled[v].extend(c[v][..min_tl].iter().copied());
        }
    }
    let w = Window::fit(&pooled, 0, pooled[0].len(), clip);
    let q = Quantizer::fit(&w.apply(&pooled), k1, k2, 12, coding);
    println!(
        "# Pooled quantizer fit on {n_pool} stratified rows ({min_tl} per Type)",
        n_pool = pooled[0].len()
    );

    // ── Per-Type train/test split ──
    let train_frac = 0.7;
    let types_data = [
        ("L", &cols_l, &labels_l),
        ("M", &cols_m, &labels_m),
        ("H", &cols_h, &labels_h),
    ];

    // ── Protocol 2: structural exactness ──
    println!("\n## P2 — structural exactness (merge bit-for-bit, unfold exact removal)");

    let mut mix = PlantMixture::new(q.clone(), hist, order_cap);
    for &(name, c, _) in &types_data {
        let tl = (c[0].len() as f64 * train_frac) as usize;
        let train_cols: Vec<Vec<f64>> = c.iter().map(|col| col[..tl].to_vec()).collect();
        mix.fold_plant(name, &w.apply(&train_cols), 1);
    }
    // Exactness-preserving memory lever (distinct from `order_cap`, which bounds writes up front):
    // drop rare high-order entries after folding. Merge stays exact over whatever survives —
    // pruning doesn't touch that property, unlike CastFold's escalating-fold path, which trades it
    // away for the same memory win. See `PlantMixture::prune`'s docs for the accounting.
    let pruned = mix.prune(2, 4);
    let merged = mix.build();
    let mr = merged.reader();
    let sig_merged: i64 = merged.signature().iter().map(|(c, _)| c).sum();

    let mut without_l = mix.without("L");
    let sig_without_l: i64 = without_l.signature().iter().map(|(c, _)| c).sum();

    // M+H directly, merged from the SAME seeds already sitting in `mix` — no re-fold of raw data.
    // A genuinely independent computation path from `without_l` (direct merge vs. unfold-from-all)
    // without redundantly re-encoding and re-folding M and H's series a second time.
    let seed_of = |name: &str| &mix.seeds().iter().find(|s| s.name == name).unwrap().fold;
    let mut mh_merged = CastFold::with_order(&q, hist, order_cap);
    mh_merged.merge(seed_of("M"));
    mh_merged.merge(seed_of("H"));
    let sig_mh: i64 = mh_merged.signature().iter().map(|(c, _)| c).sum();

    let merge_exact = without_l.signature() == mh_merged.signature();
    // Unfold L out, then merge L's own (already-folded) seed back on — must reproduce the original
    // three-Type merge exactly. Reuses `mix`'s own L seed rather than re-folding L from raw data.
    // `without_l` isn't needed after this, so merging into it in place needs no clone.
    without_l.merge(seed_of("L"));
    let remerge = without_l.signature() == merged.signature();

    println!(
        "- pruned {pruned} rare high-order entries (min_count=2, min_order>=4) before merging"
    );
    println!("- all three types, merged: {sig_merged} counts");
    println!("- L removed (unfold): {sig_without_l} counts (target={sig_mh})");
    println!("- M+H folded directly: {sig_mh} counts");
    println!(
        "- without(L) == M+H directly: **{ok}**",
        ok = if merge_exact {
            "✓ BIT-EXACT"
        } else {
            "✗ MISMATCH"
        }
    );
    println!(
        "- (mix ⊖ L) ⊕ L == All merged: **{ok}**",
        ok = if remerge {
            "✓ BIT-EXACT"
        } else {
            "✗ MISMATCH"
        }
    );

    // ── Protocol 1: forecast vs persistence by Type, solo vs merged ──
    println!("\n## P1 — forecast vs persistence (H=10), solo vs merged per Type");
    println!("| Type | model | MAE (air temp) | vs persistence | win rate |");
    println!("|---|---|---|---|---|");

    let horizon = 10;
    let opt = Sampling {
        temperature: 1.0,
        top_k: 4,
        count: 16,
        seed: 42,
        mean: true,
    };

    for &(name, c, lb) in &types_data {
        let tl = (c[0].len() as f64 * train_frac) as usize;
        let train: Vec<Vec<f64>> = c.iter().map(|col| col[..tl].to_vec()).collect();
        let test: Vec<Vec<f64>> = c.iter().map(|col| col[tl..].to_vec()).collect();
        let tn = train[0].len();
        let norm_train = w.apply(&train);

        // Solo model
        let mut solo = CastFold::with_order(&q, hist, order_cap);
        solo.fold(&q, &norm_train);
        let sr = solo.reader();

        // Merged model: all Types
        let mr = merged.reader();

        let origins: Vec<usize> = (hist + 1..tn.saturating_sub(horizon))
            .step_by(horizon)
            .collect();
        let (mut mae_solo, mut mae_merged, mut mae_persist) = (0.0, 0.0, 0.0);
        let (mut win_solo, mut win_merged) = (0usize, 0usize);
        let n_orig = origins.len();

        for &origin in &origins {
            // truth in raw units
            let truth: Vec<f64> = (0..horizon).map(|h| train[0][origin + h]).collect();

            let fs = sr.forecast(&q, &norm_train, origin, horizon, &opt);
            let ms: Vec<f64> = fs.steps.iter().map(|s| w.denorm(0, s[0])).collect();
            let mae_s = ms
                .iter()
                .zip(&truth)
                .map(|(p, t)| (p - t).abs())
                .sum::<f64>()
                / horizon as f64;

            let fm = mr.forecast(&q, &norm_train, origin, horizon, &opt);
            let mm: Vec<f64> = fm.steps.iter().map(|s| w.denorm(0, s[0])).collect();
            let mae_m = mm
                .iter()
                .zip(&truth)
                .map(|(p, t)| (p - t).abs())
                .sum::<f64>()
                / horizon as f64;

            let persist = train[0][origin - 1];
            let mae_p = truth.iter().map(|&t| (persist - t).abs()).sum::<f64>() / horizon as f64;

            mae_solo += mae_s;
            mae_merged += mae_m;
            mae_persist += mae_p;
            if mae_s < mae_p {
                win_solo += 1;
            }
            if mae_m < mae_p {
                win_merged += 1;
            }
        }
        let denom = n_orig.max(1) as f64;
        println!(
            "| {name} | solo | {:.3} | {:.3} | {:.1}% |",
            mae_solo / denom,
            mae_persist / denom,
            100.0 * win_solo as f64 / denom
        );
        println!(
            "| {name} | merged (all 3 Types) | {:.3} | {:.3} | {:.1}% |",
            mae_merged / denom,
            mae_persist / denom,
            100.0 * win_merged as f64 / denom
        );
        println!(
            "| {name} | persistence | — | {:.3} | — |",
            mae_persist / denom
        );
    }

    // ── Protocol 3: health-score AUC on held-out rows ──
    println!("\n## P3 — health-score AUC on held-out rows only (no train leakage)");

    for &(name, c, lb) in &types_data {
        let tl = (c[0].len() as f64 * train_frac) as usize;
        let full_norm = w.apply(c);
        let scores = mr.anomaly_scores(&q, &full_norm, &[]);
        // Only held-out rows (shifted by hist from the score alignment)
        let held_out_start = tl.saturating_sub(hist);
        if held_out_start >= scores.len() {
            println!("- {name}: no held-out rows (train={tl})");
            continue;
        }
        let score_ho = &scores[held_out_start..];
        let labels_ho: Vec<bool> = lb[tl..].to_vec();
        let n_ho = labels_ho.len().min(score_ho.len());
        let a = sensor::auc(&score_ho[..n_ho], &labels_ho[..n_ho]);
        let n_fail_ho = labels_ho[..n_ho].iter().filter(|&&f| f).count();
        println!(
            "- {name}: {} held-out rows, {} failures, AUC={:.3}",
            n_ho, n_fail_ho, a
        );
    }

    // ── Protocol 4: synthetic fidelity ──
    println!("\n## P4 — synthetic fidelity (TSTR) against real per-Type distributions");
    println!("| Type | channel | real mean | synth mean | real std | synth std |");
    println!("|---|---|---|---|---|---|");

    let synth_opt = Sampling {
        temperature: 0.9,
        top_k: 8,
        count: 1,
        seed: 99,
        mean: false,
    };
    for &(name, c, _) in &types_data {
        let tl = (c[0].len() as f64 * train_frac) as usize;
        let train_norm = w.apply(&c.iter().map(|col| col[..tl].to_vec()).collect::<Vec<_>>());
        // Synthesize from train context
        let seed_ctx: Vec<Vec<f64>> = train_norm
            .iter()
            .map(|col| col[..hist + 1].to_vec())
            .collect();
        let synth = sensor::synthesize(
            &merged.reader(),
            &q,
            &w,
            &seed_ctx,
            hist + 1,
            horizon,
            &synth_opt,
        );

        for v in 0..SENSOR_COLS.len() {
            let real_seg: Vec<f64> = c[v][tl..(tl + horizon).min(c[v].len())].to_vec();
            let synth_seg: Vec<f64> = synth.iter().map(|s| s[v]).collect();
            let se = synth_seg.len().min(real_seg.len());
            if se == 0 {
                continue;
            }
            println!(
                "| {name} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
                SENSOR_COLS[v],
                mean(&real_seg[..se]),
                mean(&synth_seg[..se]),
                (real_seg[..se]
                    .iter()
                    .map(|x| (x - mean(&real_seg[..se])).powi(2))
                    .sum::<f64>()
                    / se.max(1) as f64)
                    .sqrt(),
                (synth_seg[..se]
                    .iter()
                    .map(|x| (x - mean(&synth_seg[..se])).powi(2))
                    .sum::<f64>()
                    / se.max(1) as f64)
                    .sqrt()
            );
        }
    }

    // ── Summary ──
    let model_kb = merged.size_bytes() as f64 / 1024.0;
    println!("\n## Summary");
    println!("| protocol | result |");
    println!("|---|---|");
    println!(
        "| P2 merge exactness | {} |",
        if merge_exact && remerge {
            "✓ BIT-EXACT"
        } else {
            "✗ FAIL"
        }
    );
    println!("| P1 forecast — merge helps small Types? | see per-Type table above |");
    println!("| P3 anomaly AUC (held-out, per Type) | see per-Type values above |");
    println!("| P4 synthetic fidelity | mean/σ per channel above; tool-wear expectedly off (Coding::Δ) |");
    println!("| model memory | {model_kb:.1} kB |");
    println!();
    println!("  Research record: PLANTFOLD_RESEARCH.md §Measured results. See also");
    println!("  manufacturing_bench.rs for the single-machine ablation protocol (72-config");
    println!("  sweep, resource profiling, different channel selection).");
}
