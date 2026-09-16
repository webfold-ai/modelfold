//! One fit, one forecast pass — the actual cost of castfold's streaming fold + O(1) reads, with no
//! hyperparameter grid. This is what the benchmark's per-config inner loop does exactly once.
use modelfold::cast::direct::Anchor;
use modelfold::cast::linear::{Panel, Structure};
use modelfold::cast::ltsf::{window_count, Scaler, Spec};
use std::time::Instant;
fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    for name in ["ETTh2", "Electricity", "Traffic"] {
        let s = Spec::find(name).unwrap();
        let Ok(raw) = s.load(&dir) else { continue };
        let (rows, chans) = (raw[0].len(), raw.len());
        let b = s.borders(rows);
        let cols = Scaler::fit(&raw, b[0].1).apply(&raw);
        let (l, h) = (s.seq_len, 96);
        // FOLD (streaming, one pass)
        let t = Instant::now();
        let mut m = Panel::new(
            Structure::Shared,
            chans,
            l,
            h,
            Anchor::Mean,
            s.periods[0],
            false,
            0,
        );
        m.fold(&cols, &[], b[0].0, b[0].1, 1);
        let t_fold = t.elapsed();
        // SOLVE (one Cholesky)
        let t = Instant::now();
        let r = m.solve(100.0);
        let t_solve = t.elapsed();
        // FORECAST every test origin, all channels (O(1) reads)
        let nt = window_count(b[2].1 - b[2].0, l, h);
        let os: Vec<usize> = (0..nt).map(|i| b[2].0 + i + l).collect();
        let t = Instant::now();
        let mut out = vec![0.0; h];
        let mut n = 0u64;
        for &o in &os {
            for (ci, c) in cols.iter().enumerate() {
                r.predict(ci, c, &[], o, &mut out);
                n += 1;
            }
        }
        let t_fore = t.elapsed();
        println!("{name:<12} {chans:>4}ch {rows:>6}rows | fold {:>6.2}s  solve {:>5.3}s  forecast {} windows×ch {:>6.3}s",
            t_fold.as_secs_f64(), t_solve.as_secs_f64(), n, t_fore.as_secs_f64());
    }
}
