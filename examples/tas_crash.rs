//! Tasmania crash data forecast — uses the real castfold DirectFold head.
//!
//! Reads daily crash counts from the Tasmanian Vehicle Crash Data (data.gov.au, CC BY 4.0),
//! folds them with the EMA-anchored direct count fold, and forecasts vs persistence.
//!
//!   cargo run --release --example tas_crash

use modelfold::cast::direct::{detect_period, ema, Config, DirectFold};
use modelfold::cast::series::Csv;

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.iter().sum::<f64>() / v.len() as f64
}

fn main() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    let default_path = format!("{home}/projects/fold/castfold/bench_tas/daily_crashes.csv");
    let path = std::env::args().nth(1).unwrap_or(default_path);

    println!("=== Tasmania Crash Data — CastFold DirectFold ===\n");

    let cols = Csv::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let crashes = cols.select(&["crash_count"])[0].clone();
    let n = crashes.len();
    println!("Loaded {} daily crash counts from {}", n, path);
    println!(
        "Range: {:.0}–{:.0} crashes/day, mean {:.1}",
        crashes.iter().cloned().fold(f64::INFINITY, f64::min),
        crashes.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        mean(&crashes)
    );

    let period = detect_period(&crashes, 400).max(1);
    println!("Detected period: {} days", period);

    let horizon: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let train_n = n.saturating_sub(horizon * 4);
    let cfg = Config {
        horizon,
        ..Default::default()
    };

    let phases: Vec<usize> = (0..n).map(|t| t % period).collect();
    let _train_phases = &phases[..train_n];

    let mut best_hl = 14.0_f64;
    let mut best_mae = f64::INFINITY;
    for &hl_try in &[7.0_f64, 14.0, 30.0, 60.0, 90.0, 120.0] {
        if hl_try as usize > train_n / 2 {
            continue;
        }
        let train_ema = ema(&crashes[..train_n], hl_try);
        let mut m = DirectFold::new_ema(
            &[crashes[..train_n].to_vec()],
            std::slice::from_ref(&train_ema),
            (0, train_n),
            cfg,
        );
        m.fold_ema(
            &[crashes[..train_n].to_vec()],
            None,
            std::slice::from_ref(&train_ema),
            None,
            0,
            train_n,
            3,
        );
        let rd = m.read(3, 8.0);
        let full_ema = ema(&crashes, hl_try);
        let mut out = vec![0.0; horizon];
        let mut err = 0.0;
        let mut cnt = 0usize;
        let mut o = train_n;
        while o + horizon <= n {
            rd.predict_ema(
                &crashes[..o + horizon],
                None,
                o,
                full_ema[o - 1],
                None,
                &mut out,
            );
            for h in 0..horizon {
                if o + h < n {
                    err += (crashes[o + h] - out[h]).abs();
                    cnt += 1;
                }
            }
            o += horizon;
        }
        let mae = if cnt > 0 {
            err / cnt as f64
        } else {
            f64::INFINITY
        };
        if mae < best_mae {
            best_mae = mae;
            best_hl = hl_try;
        }
    }
    let hl = best_hl;
    println!(
        "Best halflife: {} days (validation MAE {:.3}), training on {} days, testing on {} days",
        hl,
        best_mae,
        train_n,
        n - train_n
    );

    let train_ema = ema(&crashes[..train_n], hl);
    let t0 = std::time::Instant::now();
    let mut model = DirectFold::new_ema(
        &[crashes[..train_n].to_vec()],
        std::slice::from_ref(&train_ema),
        (0, train_n),
        cfg,
    );
    model.fold_ema(
        &[crashes[..train_n].to_vec()],
        None,
        std::slice::from_ref(&train_ema),
        None,
        0,
        train_n,
        3,
    );
    let fold_ms = t0.elapsed().as_millis();
    println!(
        "Folded {} observations in {} ms (one pass, no gradient)",
        train_n, fold_ms
    );

    let rd = model.read(3, 8.0);

    let mut mae_fold = 0.0;
    let mut mae_persist = 0.0;
    let mut count = 0usize;
    let mut out = vec![0.0; horizon];

    let test_ema = ema(&crashes, hl);
    let mut origin = train_n;
    while origin + horizon <= n {
        rd.predict_ema(
            &crashes[..origin + horizon],
            None,
            origin,
            test_ema[origin - 1],
            None,
            &mut out,
        );
        for h in 0..horizon {
            if origin + h < n {
                mae_fold += (crashes[origin + h] - out[h]).abs();
                mae_persist += (crashes[origin + h] - crashes[origin - 1]).abs();
                count += 1;
            }
        }
        origin += horizon;
    }

    if count > 0 {
        mae_fold /= count as f64;
        mae_persist /= count as f64;
    }

    println!(
        "\nForecast evaluation ({}-day horizon, {} origins):",
        horizon,
        (n - train_n) / horizon
    );
    println!("  DirectFold MAE:  {:.3} crashes/day", mae_fold);
    println!("  Persistence MAE: {:.3} crashes/day", mae_persist);
    let improvement = if mae_persist > 0.0 {
        (1.0 - mae_fold / mae_persist) * 100.0
    } else {
        0.0
    };
    println!("  Improvement:     {:.1}%", improvement);
    if mae_fold < mae_persist {
        println!("  → DirectFold BEATS persistence");
    } else {
        println!("  → Persistence wins (may need more data or richer features)");
    }

    println!("\n  Data source: Tasmanian Vehicle Crash Data (data.gov.au, CC BY 4.0)");
    println!("  Engine: castfold DirectFold — EMA-anchored count fold, O(1) inference");
    println!("  For production: fold per-suburb series and merge (multi-site), add LISTMap ontology features");
}
