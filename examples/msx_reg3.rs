//! REG-3 FIRST: cone_fraction over the existing MSXF2 lift.
//!
//! The task's step 1: is there learnable structure in the current features?
//! Build a Coupling over Lloyd-quantized per-slice 10-vectors, fold within-study
//! co-occurrence, measure the cone. Report ONE line.
//!
//!   cargo run -p modelfold --release --example msx_reg3 -- --data=<feats_dir>

use modelfold::medical::msx::{load_features, F_SLICE, PLANES};
use modelfold::spectral::Coupling;
use modelfold::VecCodebook;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args
        .iter()
        .position(|a| a == "--data")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| {
            args.iter()
                .position(|a| a.starts_with("--data="))
                .and_then(|i| args[i].strip_prefix("--data=").map(String::from))
                .expect("--data=<dir>")
        });
    let started = Instant::now();
    let studies = load_features(&format!("{data}/msx_train.bin"));
    println!("msx_reg3: {} train studies", studies.len());

    // simpler: rebuild with codes assigned directly
    let k = 256usize;
    let mut coupling = Coupling::new(k);
    let mut flat2: Vec<f32> = Vec::new();
    for s in &studies {
        for p in 0..PLANES {
            let n = s.slices(p);
            for i in 0..n {
                let mut f = [0.0f32; F_SLICE];
                for j in 0..F_SLICE {
                    f[j] = s.f(p, i, j);
                }
                flat2.extend_from_slice(&f);
            }
        }
    }
    let cb2 = VecCodebook::fit(&flat2, F_SLICE, k, 12);
    let mut codes_per_study: Vec<Vec<u32>> = Vec::with_capacity(studies.len());
    let mut fi = 0usize;
    for s in &studies {
        let mut codes = Vec::new();
        for p in 0..PLANES {
            let n = s.slices(p);
            for _ in 0..n {
                let v = &flat2[fi * F_SLICE..(fi + 1) * F_SLICE];
                codes.push(cb2.assign(v));
                fi += 1;
            }
        }
        codes_per_study.push(codes);
    }

    // fold within-study co-occurrence (the coupling over the lifted slice codes)
    let t0 = Instant::now();
    for codes in &codes_per_study {
        coupling.fold_window(codes);
    }
    println!(
        "coupling fold: {:.1}s over {} studies",
        t0.elapsed().as_secs_f64(),
        studies.len()
    );

    // REG-3: the cone
    let modes = coupling.top_modes(32, 200);
    let cone = coupling.cone_fraction(&modes);
    println!("REG-3 cone_fraction over MSXF2 lift (K={k}, r=32): {cone:.4}");
    println!("  (flat << 0.5 = no learnable structure at this lift; ~1 = dominant cone)",);
    println!("total: {:.1}s", started.elapsed().as_secs_f64());
}
