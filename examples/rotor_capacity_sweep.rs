//! The self-tuning loop for the rotor's `d`, applied for real: `order_sweep.rs` already answers
//! "which capacity?" for CountLM by sweeping and reading the HELD-OUT optimum, never by a hand-picked
//! constant. `ltm_capacity.rs` proves the reason a sweep is the right move: a d-dim closed-form state
//! holds ~d bindings exactly, then falls off a cliff (`RidgeFiltration.over_capacity_crosstalk`) — so
//! there IS a real optimum to find, not an arbitrary knob. This does the same sweep for RotorLM on its
//! own job (char-level sequential bits/char), using the FOLD method `rotor_overfit.rs` verified is the
//! framework's actual training path for the readout: fix the random recurrence, ONE forward pass,
//! closed-form ridge solve — cheap enough to sweep many `d` in the time ONE BPTT run would take.
//!
//!   cargo run --release -p modelfold --example rotor_capacity_sweep -- [fold_chars=200000]
//!   env: NS_DATA (default tinyshakespeare)

use modelfold::rotorlm::RotorLM;
use modelfold::FoldTrainer;
use std::time::Instant;

const LN2: f64 = std::f64::consts::LN_2;

/// The FOLD: fix a random recurrence at capacity `d`, ONE streaming pass over `fold_ids` via
/// `step_hidden` (true O(1)-per-step — no `trace`/`forward`, which retain a full BPTT `Cache`
/// (q/k/v/s/att per timestep) neither this nor the ridge solve needs), accumulating into the
/// framework's OWN `FoldTrainer` (ONE Cholesky factorization shared across all `v` output columns via
/// `solve` — not `v` separate O(d³) factorizations; `FoldTrainer::drag()` is also the exact Gram GPTQ
/// needs, so quantizing this same fit costs nothing extra). Resident memory is `O(d² + v·d)` —
/// the accumulator — regardless of corpus length.
fn fold_fit(v: usize, d: usize, h: usize, layers: usize, seed: u64, fold_ids: &[usize]) -> RotorLM {
    let mut m = RotorLM::new(v, d, h, layers, seed);
    let uoff = m.unembed_offset();
    let mut trainer = FoldTrainer::new(d, v, 1e-2, false);
    let mut st = m.decode_state();
    let mut hv = m.step_hidden(&mut st, fold_ids[0]);
    let mut xf = vec![0f32; d];
    let mut yf = vec![0f32; v];
    for t in 0..fold_ids.len() - 1 {
        let y = fold_ids[t + 1];
        for i in 0..d {
            xf[i] = hv[i] as f32;
        }
        yf.iter_mut().for_each(|e| *e = 0.0);
        yf[y] = 1.0;
        trainer.fold(&xf, &yf, 1);
        hv = m.step_hidden(&mut st, fold_ids[t + 1]);
    }
    let head = trainer.solve(None);
    m.p[uoff..uoff + v * d].copy_from_slice(&head.weight);
    m
}

fn bits_per_char(m: &RotorLM, windows: &[Vec<usize>]) -> f64 {
    let mut nats = 0.0;
    let mut n = 0usize;
    for w in windows {
        nats += m.loss(w);
        n += w.len() - 1;
    }
    nats / n as f64 / LN2
}

fn main() {
    let fold_chars: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);

    let path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let text = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut seen = [false; 256];
    for &b in &text {
        seen[b as usize] = true;
    }
    let chars: Vec<u8> = (0..256).filter(|&i| seen[i]).map(|i| i as u8).collect();
    let mut stoi = [0usize; 256];
    for (i, &c) in chars.iter().enumerate() {
        stoi[c as usize] = i;
    }
    let ids: Vec<usize> = text.iter().map(|&b| stoi[b as usize]).collect();
    let v = chars.len();
    // SAME split convention as rotor_charlm.rs: 90/10, seq=48 held-out windows.
    let split = ids.len() * 9 / 10;
    let (train, held) = (&ids[..split], &ids[split..]);
    let seq = 48usize;
    let n_eval = 64usize;
    let eval_windows: Vec<Vec<usize>> = (0..n_eval)
        .map(|i| held[i * seq..(i * seq + seq).min(held.len())].to_vec())
        .filter(|w| w.len() > 2)
        .collect();
    let fold_ids = &train[..fold_chars.min(train.len())];

    let (h, layers, seed) = (4usize, 2usize, 0x5eedu64);
    println!("rotor capacity sweep: vocab {v} (discovered from data), fold over {} train chars, {} held-out windows", fold_ids.len(), eval_windows.len());
    println!("data {path}\n");
    println!(
        "  {:>5} | {:>10} | {:>10} | {:>8}",
        "d", "bits/char", "fit s", "params"
    );

    let mut best = (0usize, f64::INFINITY);
    let mut prev: Option<f64> = None;
    for &d in &[64usize, 256, 512] {
        let t0 = Instant::now();
        let m = fold_fit(v, d, h, layers, seed, fold_ids);
        let fit_s = t0.elapsed().as_secs_f64();
        let bits = bits_per_char(&m, &eval_windows);
        let np = m.n_params();
        if bits < best.1 {
            best = (d, bits);
        }
        let cliff = match prev {
            Some(p) if bits > p + 0.02 => " <- capacity cliff (past this, held-out WORSENS)",
            _ => "",
        };
        println!("  {d:>5} | {bits:>10.4} | {fit_s:>10.2} | {np:>8}{cliff}");
        prev = Some(bits);
    }
    println!("\n  BEST held-out: d={} @ {:.4} bits/char.", best.0, best.1);
    println!(
        "  This is the discovered capacity for THIS corpus/task, not a hand-picked default — the"
    );
    println!("  same held-out-sweep discipline `order_sweep.rs` already applies to CountLM's order, backed");
    println!("  by the proven cliff in `ltm_capacity.rs` (over_capacity_crosstalk: recall falls past d≈nbind).");
}
