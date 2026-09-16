//! `cast::common` — the small helpers repeated across the 140 examples: chronological splits,
//! persistence/seasonal/climatology baselines, the forecast→denorm loop, CLI flag parsing,
//! the ASCII bench table, and the instant-measure pattern.
//!
//! Extracted per the DRY analysis (see `ptyktos/drafts/manufacturing-foundation-model/bench/INDEX.md`):
//! patterns 2, 5, 6, 7, 8, 9. Pure functions over `&[f64]` — no model types except where the
//! helper is itself model-dependent (`forecast_denorm`).

/// Chronological split indices: `(train_end, val_end, n)`. Ratios are percentages summing to 100.
/// Default 80/20 (`val_end == n` when `val_pct == 0`).
pub fn chrono_split(n: usize, train_pct: usize, val_pct: usize) -> (usize, usize, usize) {
    let train_end = n * train_pct / 100;
    let val_end = if val_pct == 0 {
        n
    } else {
        train_end + n * val_pct / 100
    };
    (train_end, val_end.min(n), n)
}

/// Persistence (random-walk) MAE over `horizon` steps from origins in `[split, n)`, step `horizon`.
/// Predicts `series[o - 1]` held constant across the horizon.
pub fn persistence_mae(series: &[f64], split: usize, horizon: usize) -> f64 {
    let n = series.len();
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut o = split.max(1);
    while o + horizon <= n {
        let pred = series[o - 1];
        for h in 0..horizon {
            sum += (series[o + h] - pred).abs();
            count += 1;
        }
        o += horizon;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// Seasonal-naive MAE: predict `series[o + h - period]` (index clamped to `>= 0`, falling back to
/// `series[0]`) from origins in `[split, n)`, step `horizon`.
pub fn seasonal_naive_mae(series: &[f64], period: usize, split: usize, horizon: usize) -> f64 {
    let n = series.len();
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut o = split;
    while o + horizon <= n {
        for h in 0..horizon {
            let idx = (o + h).saturating_sub(period);
            sum += (series[o + h] - series[idx]).abs();
            count += 1;
        }
        o += horizon;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// Climatology MAE: predict the train mean from origins in `[split, n)`, step `horizon`.
pub fn climatology_mae(series: &[f64], split: usize, horizon: usize) -> f64 {
    let n = series.len();
    if split == 0 || n == 0 {
        return 0.0;
    }
    let mean = series[..split].iter().sum::<f64>() / split as f64;
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut o = split;
    while o + horizon <= n {
        for h in 0..horizon {
            sum += (series[o + h] - mean).abs();
            count += 1;
        }
        o += horizon;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// Denormalize a forecast's steps for one channel into original units: `w.denorm(ch, value)` per step.
pub fn forecast_denorm(
    f: &crate::cast::model::Forecast,
    w: &crate::cast::series::Window,
    ch: usize,
) -> Vec<f64> {
    f.steps.iter().map(|step| w.denorm(ch, step[ch])).collect()
}

/// Find the column index matching `requested` (case-insensitive) in `header`, else `default`.
pub fn parse_target_col(header: &[String], requested: Option<&str>, default: usize) -> usize {
    match requested {
        Some(name) => header
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .unwrap_or(default),
        None => default,
    }
}

/// Parse `--flag VALUE` from an argv slice. Returns the value if the flag is present, else `None`.
pub fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

/// The standard ASCII bench table for a set of `(label, mae, vs_persistence_pct)` rows.
/// Returns a multi-line string ending in a newline.
pub fn ascii_bench_table(rows: &[(&str, f64, f64)]) -> String {
    let mut out = String::from("| model | MAE | vs persistence |\n|---|---|---|\n");
    for (label, mae, pct) in rows {
        out.push_str(&format!("| {} | {:.4} | {:+.1}% |\n", label, mae, pct));
    }
    out
}

/// Run `f`, print `label: Xms`, return the result. The instant-measure pattern.
pub fn instant_measure<F: FnOnce() -> R, R>(label: &str, f: F) -> R {
    let t0 = std::time::Instant::now();
    let r = f();
    println!("{}: {}ms", label, t0.elapsed().as_millis());
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrono_split_80_20() {
        assert_eq!(chrono_split(100, 80, 0), (80, 100, 100));
        assert_eq!(chrono_split(100, 70, 15), (70, 85, 100));
    }

    #[test]
    fn persistence_basic() {
        // Origins o in {3, 4} (o + 1 <= 5), step 1. Pred series[o-1], truth series[o]:
        // o=3: |4-3| = 1; o=4: |5-4| = 1. MAE = 1.0.
        assert_eq!(persistence_mae(&[1.0, 2.0, 3.0, 4.0, 5.0], 3, 1), 1.0);
    }

    #[test]
    fn seasonal_naive_perfect() {
        // Period-2 series is perfectly predicted by seasonal-naive.
        assert_eq!(
            seasonal_naive_mae(&[1.0, 2.0, 1.0, 2.0, 1.0, 2.0], 2, 2, 1),
            0.0
        );
    }

    #[test]
    fn climatology_train_mean() {
        // Train mean of [1,2] = 1.5 over test {3, 10}: (|1.5-3| + |1.5-10|)/2 = (1.5+8.5)/2 = 5.
        assert_eq!(climatology_mae(&[1.0, 2.0, 3.0, 10.0], 2, 1), 5.0);
    }

    #[test]
    fn target_col_lookup() {
        let header: Vec<String> = ["date", "SA1", "NSW1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(parse_target_col(&header, Some("nsw1"), 1), 2);
        assert_eq!(parse_target_col(&header, None, 1), 1);
        assert_eq!(parse_target_col(&header, Some("missing"), 1), 1);
    }

    #[test]
    fn flag_parsing() {
        let args: Vec<String> = ["x", "--target", "SA1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(parse_flag(&args, "--target"), Some("SA1".to_string()));
        assert_eq!(parse_flag(&args, "--absent"), None);
    }

    #[test]
    fn bench_table_exact() {
        assert_eq!(
            ascii_bench_table(&[("a", 1.5, 25.0)]),
            "| model | MAE | vs persistence |\n|---|---|---|\n| a | 1.5000 | +25.0% |\n"
        );
        assert_eq!(
            ascii_bench_table(&[("plantfold", 1.234, 25.0)]),
            "| model | MAE | vs persistence |\n|---|---|---|\n| plantfold | 1.2340 | +25.0% |\n"
        );
    }

    #[test]
    fn instant_measure_returns_value() {
        let r = instant_measure("noop", || 42);
        assert_eq!(r, 42);
    }
}
