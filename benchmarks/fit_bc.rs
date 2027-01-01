//! Link the exact three source modules with rustc. See the accompanying instructions.
use offline_rl::clone_actions;
use std::{env, fs, time::Instant};
fn main() {
    let args: Vec<_> = env::args().collect();
    let dim: usize = args[1].parse().unwrap();
    let outputs: usize = args[2].parse().unwrap();
    let data = fs::read(&args[3]).unwrap();
    assert!(dim > 0 && outputs > 0 && data.len() % (4 * (dim + outputs)) == 0);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for row in data.chunks_exact(4 * (dim + outputs)) {
        for (i, b) in row.chunks_exact(4).enumerate() {
            let value = f64::from(f32::from_le_bytes(b.try_into().unwrap()));
            if i < dim {
                x.push(value)
            } else {
                y.push(value)
            }
        }
    }
    drop(data);
    let start = Instant::now();
    let fit = clone_actions(&x, dim, &y, outputs, &|x, d, y, k| {
        statfold::gram::ridge_many_with(x, d, y, k, 0.01, 1, apeiron::gram::add_upper).ok()
    })
    .expect("invalid data or failed regression");
    println!("fit_seconds {}", start.elapsed().as_secs_f64());
    let bytes: Vec<u8> = fit.weights().iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&args[4], bytes).unwrap();
}
