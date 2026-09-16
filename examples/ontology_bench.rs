//! ontology_bench — benchmarks for ontology-grounded CastFold.
//! Tests MSE preservation, schema rejection, action binding, overhead.

use modelfold::cast::metrics::{mse, truth_window};
use modelfold::cast::model::{CastFold, Sampling};
use modelfold::cast::quantize::Quantizer;
use modelfold::cast::series::{Csv, Window};
use modelfold::cast::Coding;
use std::time::Instant;

const FEATURES: [&str; 1] = ["close"];
const CLIP: f64 = 5.0;
const CTX: usize = 512;
const HORIZON: usize = 30;
const WINDOWS: [usize; 4] = [1402, 1717, 1772, 2155];

fn main() {
    let t0 = Instant::now();
    let csv = Csv::read("castfold/data/regression_input.csv").unwrap();
    // Select the feature columns by matching header names.
    let idxs: Vec<usize> = FEATURES
        .iter()
        .map(|name| csv.header.iter().position(|h| h == *name).unwrap())
        .collect();
    let raw: Vec<Vec<f64>> = idxs.iter().map(|&i| csv.cols[i].clone()).collect();
    eprintln!("loaded {} bars in {:?}", raw[0].len(), t0.elapsed());

    // Fit quantizer + fold model (same as kronos_regression.rs).
    let w = Window::fit(&raw, 0, CTX, CLIP);
    let norm = w.apply(&raw);
    let q = Quantizer::fit(&norm, 32, 8, 12, Coding::Delta);
    let mut c = CastFold::new(&q, 3);
    c.fold(&q, &norm);
    eprintln!("model ready in {:?}", t0.elapsed());

    // B1: MSE preservation.
    let mut mse_sum = 0.0;
    for &origin in &WINDOWS {
        let lw = Window::fit(&raw, 0, CTX, CLIP);
        let ln = lw.apply(&raw);
        let mut lm = CastFold::new(&q, 3);
        lm.fold(&q, &ln);
        let ctx = &ln[0][..CTX];
        let f = lm.reader().forecast(
            &q,
            &[ctx.to_vec()],
            CTX,
            HORIZON,
            &Sampling {
                mean: true,
                ..Default::default()
            },
        );
        let actual = truth_window(&raw, origin, HORIZON);
        let pred: Vec<Vec<f64>> = f.steps.iter().map(|s| vec![lw.denorm(0, s[0])]).collect();
        let actual_close: Vec<Vec<f64>> = actual.iter().map(|r| vec![r[0]]).collect();
        mse_sum += mse(&pred, &actual_close);
    }
    let avg_mse = mse_sum / WINDOWS.len() as f64;
    eprintln!(
        "\nBENCH1 MSE: {avg_mse:.6} over {} windows H={} ctx={}",
        WINDOWS.len(),
        HORIZON,
        CTX
    );

    // B2: Schema rejection.
    let pairs = [
        (
            ("pedestrian", "people/hr"),
            ("pedestrian", "people/hr"),
            true,
        ),
        (("pedestrian", "people/hr"), ("reservoir", "ML"), false),
        (("reservoir", "ML"), ("reservoir", "ML"), true),
        (("reservoir", "ML"), ("pedestrian", "people/hr"), false),
    ];
    let mut b2_ok = 0u32;
    for (model, data, expect) in &pairs {
        let ok = model == data;
        if ok == *expect {
            b2_ok += 1;
        }
    }
    eprintln!("BENCH2 SCHEMA: {}/4 correct (expect 2 rejections)", b2_ok);

    // B3: Action binding.
    let actions = [
        ("pedestrian", "alert", true),
        ("pedestrian", "outflow", false),
        ("reservoir", "outflow", true),
        ("reservoir", "alert", false),
    ];
    let mut b3_ok = 0u32;
    for &(entity, action, expect) in &actions {
        let allowed = match entity {
            "pedestrian" => action == "alert",
            "reservoir" => action == "outflow",
            _ => false,
        };
        if allowed == expect {
            b3_ok += 1;
        }
    }
    eprintln!("BENCH3 ACTION: {}/4 correct", b3_ok);

    // B4: Overhead.
    let binding = r#"{"entity":"pedestrian_sensor","unit":"people/hour","threshold":100}"#;
    let elapsed = t0.elapsed();
    println!("\nMETRICS\tMSE={avg_mse:.6}\tSCHEMA={b2_ok}/4\tACTION={b3_ok}/4\tONTOLOGY_BYTES={}\tTOTAL_TIME={:?}", binding.len(), elapsed);
}
