//! **aemo_demand** — AEMO demand forecast, thin wrapper over `modelfold::cast::harness`.
//!
//!   cargo run -p castfold --release --example aemo_demand -- <aemo_csv> [--target SA1]

use modelfold::cast::harness::*;
use modelfold::cast::series::Window;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let csv = args
        .get(1)
        .expect("Usage: aemo_demand <aemo_csv> [--target REGION]");
    let target = args
        .windows(2)
        .find(|w| w[0] == "--target")
        .and_then(|w| w[1].clone().into());

    let (header, cols, stamps) = load_csv(csv);
    let ti = target
        .and_then(|t| header.iter().position(|h| h.eq_ignore_ascii_case(&t)))
        .unwrap_or(2);
    let n = stamps.len();
    let series = cols[ti].clone();
    let split = n * 8 / 10;
    let horizon = 48;

    let mut stamps = stamps;
    add_context_stamps(&mut stamps, &cols, ti, n);
    let c = vec![series.clone()];
    let w = Window::fit(&c, 0, split, CLIP);
    let norm = w.apply(&c);
    let genome = FoldGenome::seed();
    let f = fit_fold(&norm, &stamps, split, &genome, &w);
    let (mae, rmse, pmae, _) = eval_forecast(&f, &series, &stamps, horizon);

    println!("═══ AEMO DEMAND — {} ({}) ═══", header[ti], n);
    println!("  castfold  MAE {mae:7.1} MW   RMSE {rmse:7.1}");
    println!("  persistence {pmae:7.1} MW");
    println!(
        "  vs persistence {:+.1}%   (GBRT benchmark <32% MAPE)",
        (mae / pmae.max(1e-9) - 1.0) * 100.0
    );
}
