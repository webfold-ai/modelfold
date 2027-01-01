//! Shared input for the streaming and tiled paths, with exact equality required.
use statfold::gram::Gram;
use std::time::Instant;

fn main() {
    let (n, d) = (9950, 600);
    let mut seed = 11u64;
    let mut sample = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as f64 / 2147483648.) - 1.
    };
    let x: Vec<_> = (0..n * d).map(|_| sample()).collect();
    let y: Vec<_> = (0..n).map(|_| sample()).collect();
    let mut jobs = [0, 1, 4];
    let mut oracle = None;
    println!("trial,workers,gram_ms,fit_ms");
    for trial in 0..7 {
        for &threads in &jobs {
            let start = Instant::now();
            let mut g = Gram::new(d);
            if threads == 0 {
                for (row, &target) in x.chunks_exact(d).zip(&y) {
                    assert!(g.push(row, target));
                }
            } else {
                assert!(g.push_batch_with(&x, &y, threads, apeiron::gram::add_upper));
            }
            let gram = start.elapsed();
            let fit = g.fit(0.01).unwrap();
            let elapsed = start.elapsed();
            if let Some(control) = &oracle {
                assert_eq!(&g, control);
            } else {
                oracle = Some(g);
            }
            std::hint::black_box(fit);
            println!(
                "{trial},{threads},{:.3},{:.3}",
                gram.as_secs_f64() * 1000.,
                elapsed.as_secs_f64() * 1000.
            );
        }
        jobs.rotate_left(1);
    }
}
