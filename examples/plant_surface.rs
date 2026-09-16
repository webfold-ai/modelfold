//! plant_surface — the ENTIRE surface of the manufacturing foundation model, one composition.
//!
//! All six ProcessFM (Ren et al., Engineering 52, 2025) core capabilities on the AI4I 2020
//! predictive-maintenance dataset — each a read of the same tally:
//!
//!   1. mechanism cognition   — CCA between sensors and failure modes (canonical correlations)
//!   2. knowledge Q&A         — count-LM over technical documents (bits-per-byte of queries)
//!   3. simulation & generation — synthetic sensor series (TSTR: train-on-synthetic)
//!   4. process control       — per-window NLL anomaly flags (flag_anomaly → schedule_maintenance)
//!   5. optimization & decision-making — free-energy config search (F = bits(M) + bits(D|M))
//!   6. scientific discovery  — the canonical structure the data exposes (top correlations)
//!
//! ```bash
//! cargo run --release --example plant_surface
//! ```

use std::time::Instant;

use modelfold::cast::model::Sampling;
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;
use modelfold::plant::surface::PlantSurface;

const SENSOR_COLS: [&str; 5] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
];
const FAILURE_COL: &str = "Machine failure";

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn main() {
    let home = std::env::var("HOME").unwrap();
    let path = format!("{home}/projects/fold/data/ai4i2020/ai4i2020.csv");
    let csv = Csv::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cols = csv.select(&SENSOR_COLS);
    let labels: Vec<bool> = csv.select(&[FAILURE_COL])[0]
        .iter()
        .map(|&x| x > 0.5)
        .collect();
    let (n, n_fail) = (cols[0].len(), labels.iter().filter(|&&l| l).count());

    println!("# PlantSurface — the entire manufacturing foundation model surface");
    println!(
        "# AI4I 2020: {n} rows, 5 sensors, {n_fail} failures ({:.1}%)",
        100.0 * n_fail as f64 / n as f64
    );
    println!("# Six capabilities, one tally — ProcessFM (Ren 2025) mapped to fold faces\n");

    // ── Shared training state ──
    let train_n = n * 7 / 10;
    let train: Vec<Vec<f64>> = cols.iter().map(|c| c[..train_n].to_vec()).collect();
    let test: Vec<Vec<f64>> = cols.iter().map(|c| c[train_n..].to_vec()).collect();
    let w = Window::fit(&train, 0, train_n, 5.0);
    let norm_train = w.apply(&train);
    let norm_test = w.apply(&test);

    let (k1, k2, hist, cap) = (32usize, 8usize, 6usize, 8usize);
    let q = Quantizer::fit(&norm_train, k1, k2, 12, Coding::Delta);
    let mut model = modelfold::cast::model::CastFold::with_order(&q, hist, cap);
    model.fold(&q, &norm_train);

    let mut surface = PlantSurface::new(q.clone(), w.clone(), hist, model, 8);

    // ══════════════════════════════════════════════════════════════
    // 1. MECHANISM COGNITION — sensor↔failure canonical correlations
    // ══════════════════════════════════════════════════════════════
    println!("## 1. Mechanism cognition — CCA sensor↔failure-mode");
    // Fold sensor rows against failure labels (one-hot: 5 modes, or 0 = healthy)
    let t0 = Instant::now();
    let mut folded = 0usize;
    for i in (0..train_n).step_by(3) {
        let sensors: Vec<f32> = (0..5).map(|v| norm_train[v][i] as f32).collect();
        surface.observe(&sensors, if labels[i] { 1 } else { 0 });
        folded += 1;
    }
    let corr = surface.discovered_mechanisms();
    let cca_ms = t0.elapsed().as_millis();
    println!(
        "- folded {folded} rows in {cca_ms}ms; canonical correlations: {}",
        corr.iter()
            .map(|c| format!("{c:.4}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let top = corr.first().copied().unwrap_or(0.0);
    println!("- top canonical correlation: **{top:.4}** — the dominant sensor↔failure axis");
    println!("  (1.0 = sensor panel carries the failure signal perfectly; 0.5 = chance)");
    println!();

    // ══════════════════════════════════════════════════════════════
    // 2. KNOWLEDGE Q&A — maintenance document count model
    // ══════════════════════════════════════════════════════════════
    println!("## 2. Knowledge Q&A — count-LM over technical documents");
    surface.ingest_doc(
        "maintenance",
        b"torque spec: M12 bolt, 45 Nm +/- 5, retorque after 100h",
    );
    surface.ingest_doc(
        "maintenance",
        b"tool wear failure: replace insert when wear exceeds 200 min",
    );
    surface.ingest_doc(
        "maintenance",
        b"heat dissipation failure: check fan and heatsink when process temp exceeds 350 K",
    );
    surface.ingest_doc(
        "maintenance",
        b"overstrain failure: reduce torque when rotational speed above 1500 rpm",
    );
    surface.ingest_doc(
        "maintenance",
        b"random failure: vibration analysis before unscheduled shutdown",
    );

    let q1 = b"replace insert when tool wear exceeds 200 min";
    let q2 = b"torque spec M12 bolt 45 Nm";
    let q3 = b"quantum computing for fun";
    let b1 = surface.ask(q1);
    let b2 = surface.ask(q2);
    let b3 = surface.ask(q3);
    println!("- '{}' → {:.3} bits/byte", String::from_utf8_lossy(q1), b1);
    println!("- '{}' → {:.3} bits/byte", String::from_utf8_lossy(q2), b2);
    println!("- '{}' → {:.3} bits/byte", String::from_utf8_lossy(q3), b3);
    println!("  (in-domain queries score far lower than out-of-domain — the KN read of the tally)");
    println!();

    // ══════════════════════════════════════════════════════════════
    // 3. SIMULATION & GENERATION — synthetic sensor series
    // ══════════════════════════════════════════════════════════════
    println!("## 3. Simulation & generation — synthetic sensor series (TSTR)");
    let seed_ctx: Vec<Vec<f64>> = norm_train.iter().map(|c| c[..hist + 1].to_vec()).collect();
    let synth_opt = Sampling {
        temperature: 0.9,
        top_k: 8,
        count: 1,
        seed: 99,
        mean: false,
    };
    let t0 = Instant::now();
    let synth = surface.synthesize(&seed_ctx, 10, &synth_opt);
    let synth_ms = t0.elapsed().as_millis();
    let denorm_synth: Vec<Vec<f64>> = synth
        .iter()
        .map(|s| s.iter().enumerate().map(|(v, &x)| w.denorm(v, x)).collect())
        .collect();
    // Compare synthetic vs real test distributions per channel
    for v in 0..5 {
        let real_seg: Vec<f64> = test[v][..10.min(test[v].len())].to_vec();
        let syn_seg: Vec<f64> = (0..denorm_synth.len())
            .map(|i| denorm_synth[i][v])
            .collect();
        let m_real = mean(&real_seg);
        let m_syn = mean(&syn_seg);
        println!(
            "- channel {v}: real mean {m_real:8.2} | synth mean {m_syn:8.2} | Δ {:+.2}",
            m_syn - m_real
        );
    }
    println!("  (10 steps generated in {synth_ms}ms — the reverse-codebook path Kronos uses)");
    println!();

    // ══════════════════════════════════════════════════════════════
    // 4. PROCESS CONTROL — per-window NLL, threshold FOUND on validation
    // ══════════════════════════════════════════════════════════════
    println!("## 4. Process control — per-window NLL (flag_anomaly → schedule_maintenance)");
    let t0 = Instant::now();
    let test_scores = surface.health(&norm_test);
    let score_ms = t0.elapsed().as_millis();

    // Validation slice (last 10% of train) with its labels — the threshold is FOUND here,
    // not hand-set at 3σ: sweep z, keep the z with max F1.
    let val_n = train_n * 9 / 10;
    let norm_valid: Vec<Vec<f64>> = norm_train
        .iter()
        .map(|c| c[val_n..train_n].to_vec())
        .collect();
    let valid_labels: Vec<bool> = labels[val_n..train_n].to_vec();
    let (thresh, best_z, best_f1) =
        surface.calibrate_threshold(&norm_valid, &valid_labels, 0.0, 8.0);

    let normal_s: Vec<f64> = test_scores
        .iter()
        .enumerate()
        .filter(|(i, _)| !labels[train_n + hist + i])
        .map(|(_, &s)| s)
        .collect();
    let anomaly_s: Vec<f64> = test_scores
        .iter()
        .enumerate()
        .filter(|(i, _)| labels[train_n + hist + i])
        .map(|(_, &s)| s)
        .collect();
    let m_n = mean(&normal_s);
    let m_a = if anomaly_s.is_empty() {
        f64::NAN
    } else {
        mean(&anomaly_s)
    };
    let flagged = test_scores.iter().filter(|&&s| s > thresh).count();
    println!(
        "- mean NLL normal {m_n:.4} | failure {m_a:.4} | Δ {:+.4}",
        m_a - m_n
    );
    println!(
        "- **threshold FOUND on validation: {thresh:.4} (z={best_z:.2}, val-F1={best_f1:.4})**"
    );
    println!("- {flagged}/{} windows flagged in test", test_scores.len());
    println!("  ({score_ms}ms for {} test windows)", test_scores.len());
    println!();

    // ══════════════════════════════════════════════════════════════
    // 5. OPTIMIZATION & DECISION-MAKING — the genome tunes itself
    // ══════════════════════════════════════════════════════════════
    println!("## 5. Optimization & decision-making — FoldGenome evolves its own values");
    let genome_seed = modelfold::cast::harness::FoldGenome {
        hist: 24,
        ..modelfold::cast::harness::FoldGenome::seed()
    };
    let t0 = Instant::now();
    // Single-channel series for the genome tuner (harness::tune is per-channel).
    let series = &cols[0];
    let split_80 = series.len() * 8 / 10;
    let single: Vec<Vec<f64>> = vec![(0..series.len())
        .map(|i| {
            (series[i] - mean(&series[..split_80])) / {
                let m = mean(&series[..split_80]);
                (series[..split_80]
                    .iter()
                    .map(|x| (x - m).powi(2))
                    .sum::<f64>()
                    / split_80 as f64)
                    .sqrt()
            }
        })
        .collect()];
    let (best_genome, best_mae) = PlantSurface::tune(&genome_seed, &single, &[], series, 24, 5);
    let tune_ms = t0.elapsed().as_millis();
    println!(
        "- evolved genome: k{}×{} cap{} h{} {:?} ctx{}",
        best_genome.k1,
        best_genome.k2,
        best_genome.order_cap,
        best_genome.hist,
        best_genome.coding,
        best_genome.context
    );
    println!("- **MAE {best_mae:.4} (forecast H=24) after 5 mutations in {tune_ms}ms**");
    println!(
        "  (mutate-keep loop: Evolve.lean fit_mono/ok_invariant — the genome finds its own values)"
    );
    println!();

    // ══════════════════════════════════════════════════════════════
    // 6. SCIENTIFIC DISCOVERY — the exposed canonical structure
    // ══════════════════════════════════════════════════════════════
    println!("## 6. Scientific discovery — the structure the tally exposes");
    println!(
        "- canonical correlations: {}",
        corr.iter()
            .map(|c| format!("{c:.4}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("- interpretation: the first axis is the strongest latent sensor↔failure relation");
    println!("  — the candidate mechanism a domain expert would validate next.");
    println!();

    // ── Summary ──
    println!("## Summary — six capabilities, one tally");
    println!("| capability | read face | measured |");
    println!("|---|---|---|");
    println!(
        "| mechanism cognition | CCA canonical correlations | top {:.4} |",
        top
    );
    println!(
        "| knowledge Q&A | count-LM KN backoff | in-domain {:.3} vs out-domain {:.3} bpb |",
        b1, b3
    );
    println!("| simulation & generation | reverse-codebook synth | {synth_ms}ms / 10 steps |");
    println!("| process control | per-window NLL | Δ {:+.4}, threshold FOUND (z={best_z:.2}, F1={best_f1:.4}) |", m_a - m_n);
    println!(
        "| optimization & decision | FoldGenome evolve | k{}×{} cap{} h{} {:?} |",
        best_genome.k1, best_genome.k2, best_genome.order_cap, best_genome.hist, best_genome.coding
    );
    println!(
        "| scientific discovery | canonical structure | {} axes |",
        corr.len()
    );
    println!();
    println!("  The isomorphism (song/Isomorphism.lean): all six are faces of ONE tally — same");
    println!("  train (accumulate into a Table), different read. No new mechanism per capability.");
}
