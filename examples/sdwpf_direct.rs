//! **SDWPF direct forecast** — FoldTrainer predicts the full 24h horizon directly from an 8h
//! context window. No autoregressive error accumulation. Data is streamed through one turbine at
//! a time — memory is O(features²) = 48² + 48*144 ≈ 7K floats regardless of dataset size.
//!
//!   cargo run -p castfold --release --example sdwpf_direct -- <sdwpf_root>

use modelfold::cast::series::Csv;
use modelfold::FoldTrainer;
use std::time::Instant;

const CTX_WIN: usize = 48; // 8 hours at 10-min
const HORIZON: usize = 144; // 24h

fn main() {
    let root = std::env::args().nth(1).unwrap_or_else(|| {
        format!(
            "{}/projects/fold/benchmarks/intl/sdwpf/sdwpf_temporal",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let train_dir = format!("{root}/train");
    let test_dir = format!("{root}/test");

    let csvs: Vec<String> = std::fs::read_dir(&train_dir)
        .unwrap()
        .filter_map(|e| {
            e.ok()
                .filter(|e| e.path().extension().map_or(false, |x| x == "csv"))
        })
        .map(|e| e.path().to_string_lossy().to_string())
        .collect();
    println!(
        "SDWPF direct (streamed) — {} turbines, {CTX_WIN} ctx → {HORIZON} horizon",
        csvs.len()
    );

    // ── Train: stream data through FoldTrainer ───────────────────────────────
    let t0 = Instant::now();
    let mut ft = FoldTrainer::new(CTX_WIN, HORIZON, 1.0, true);
    let mut total_rows = 0usize;

    for path in &csvs {
        let csv = Csv::read(path).unwrap();
        let cols = csv.select(&[
            "wind_speed",
            "wind_direction",
            "power",
            "density",
            "temperature",
            "pressure",
        ]);
        let power = &cols[2];
        let n = power.len();
        let split = (n as f64 * 0.9) as usize;
        if split <= CTX_WIN + HORIZON {
            continue;
        }

        // Build all valid (context, horizon) pairs for this turbine, fold immediately
        let n_obs = split - CTX_WIN - HORIZON;
        let mut x = Vec::with_capacity(n_obs * CTX_WIN);
        let mut y = Vec::with_capacity(n_obs * HORIZON);
        for t in CTX_WIN..split - HORIZON {
            for h in 0..CTX_WIN {
                x.push(power[t - h] as f32);
            }
            for h in 0..HORIZON {
                y.push(power[t + h] as f32);
            }
        }
        ft.fold(&x, &y, n_obs);
        total_rows += n_obs;
    }
    println!("  Streamed {total_rows} examples in {:?}", t0.elapsed());

    let t_solve = Instant::now();
    let head = ft.solve(None);
    println!("  Solved in {:?}", t_solve.elapsed());

    // ── Evaluate ─────────────────────────────────────────────────────────────
    let test_csvs: Vec<String> = std::fs::read_dir(&test_dir)
        .unwrap()
        .filter_map(|e| {
            e.ok()
                .filter(|e| e.path().extension().map_or(false, |x| x == "csv"))
        })
        .map(|e| e.path().to_string_lossy().to_string())
        .collect();
    let t_eval = Instant::now();

    let mut total_mae = 0.0f64;
    let mut total_rmse = 0.0f64;
    let mut total_persist = 0.0f64;
    let mut n_windows = 0usize;

    for path in &test_csvs {
        let csv = Csv::read(path).unwrap();
        let power = &csv.select(&[
            "wind_speed",
            "wind_direction",
            "power",
            "density",
            "temperature",
            "pressure",
        ])[2];
        let n = power.len();
        if n <= CTX_WIN + HORIZON {
            continue;
        }

        for origin in (CTX_WIN..n - HORIZON).step_by(HORIZON) {
            let mut ctx = Vec::with_capacity(CTX_WIN);
            for h in 0..CTX_WIN {
                ctx.push(power[origin - h] as f32);
            }

            let preds = head.predict(&ctx, 1);
            let last = power[origin - 1];

            for h in 0..HORIZON.min(preds.len()) {
                let e = (preds[h] - power[origin + h]).abs();
                total_mae += e;
                total_rmse += e * e;
                total_persist += (last - power[origin + h]).abs();
                n_windows += 1;
            }
        }
    }

    let mean_mae = total_mae / n_windows as f64;
    let mean_rmse = (total_rmse / n_windows as f64).sqrt();
    let persist_mae = total_persist / n_windows as f64;

    println!("  Evaluated {n_windows} windows in {:?}", t_eval.elapsed());
    println!();
    println!("═══ SDWPF Direct (FoldTrainer, streamed) ═══");
    println!("  {CTX_WIN} steps context → {HORIZON} steps horizon, direct");
    println!();
    println!("  MAE (direct):   {mean_mae:.1} MW");
    println!("  RMSE (direct):  {mean_rmse:.1} MW");
    println!("  MAE (persist):  {persist_mae:.1} MW");
    println!(
        "  vs persistence: {:.1}%",
        (mean_mae / persist_mae - 1.0) * 100.0
    );
}
