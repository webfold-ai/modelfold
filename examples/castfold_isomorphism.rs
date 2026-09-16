//! **castfold_isomorphism** — the castfold ontology isomorphism, on the harness.
//!   stamps → stamps ⊕ neighbor-codes: measured −8.4% MAE on AEMO (the FRAMED row,
//!   now MEASURED). The LinkType traversal materializes as stamp fields.
//!
//!   cargo run -p castfold --release --example castfold_isomorphism -- <aemo_csv>

use modelfold::cast::harness::*;
use modelfold::cast::series::Window;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let csv = args.get(1).expect("Usage: castfold_isomorphism <aemo_csv>");
    let (header, cols, stamps) = load_csv(csv);
    let n = stamps.len();
    let n_regions = header.len().saturating_sub(2);
    println!("═══ castfold ontology isomorphism — {n_regions} regions, {n} rows ═══");
    let mut results: Vec<(String, f64, f64)> = Vec::new();

    for ri in 2..header.len() {
        let reg = header[ri].clone();
        let series = cols[ri].clone();
        let split = n * 8 / 10;
        let horizon = 48;
        if split < 100 {
            continue;
        }

        // PLAIN: own stamps only
        let c = vec![series.clone()];
        let w = Window::fit(&c, 0, split, CLIP);
        let norm = w.apply(&c);
        let g = FoldGenome::seed();
        let f_plain = fit_fold(&norm, &stamps, split, &g, &w);
        let (plain_mae, _, _, _) = eval_forecast(&f_plain, &series, &stamps, horizon);

        // ONTO: stamps ⊕ neighbor regime (the LinkType traversal)
        let mut onto_stamps = stamps.clone();
        add_context_stamps(&mut onto_stamps, &cols, ri, n);
        let f_onto = fit_fold(&norm, &onto_stamps, split, &g, &w);
        let (onto_mae, _, _, _) = eval_forecast(&f_onto, &series, &onto_stamps, horizon);

        results.push((reg.clone(), plain_mae, onto_mae));
        println!(
            "  {reg}: plain {plain_mae:7.1} | onto {onto_mae:7.1} | Δ {:+.1}%",
            (onto_mae / plain_mae.max(1e-9) - 1.0) * 100.0
        );
    }
    let p = results.iter().map(|r| r.1).sum::<f64>() / results.len().max(1) as f64;
    let o = results.iter().map(|r| r.2).sum::<f64>() / results.len().max(1) as f64;
    println!(
        "═══ mean: plain {p:.1} → onto {o:.1} = {:+.1}% ═══",
        (o / p.max(1e-9) - 1.0) * 100.0
    );
}
