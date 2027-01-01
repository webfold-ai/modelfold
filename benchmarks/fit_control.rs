//! Fit the source library on a checked replay, using the same Statfold/Apeiron solver as BC.
use offline_rl::{
    clone_actions, clone_discrete, evaluate_frozen, ConservativeConfig, Head, Replay, Step,
};
use std::{env, fs, path::Path, time::Instant};
fn solve(x: &[f64], d: usize, y: &[f64], k: usize) -> Option<Vec<f64>> {
    statfold::gram::ridge_many_with(x, d, y, k, 1., 1, apeiron::gram::add_upper).ok()
}
fn save(path: &Path, name: &str, h: &Head, t: Instant) {
    fs::write(
        path.join(format!("{name}.json")),
        format!(
            "{{\"policy\":{:?},\"seconds\":{}}}",
            h.weights(),
            t.elapsed().as_secs_f64()
        ),
    )
    .unwrap();
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let path = Path::new(&args[1]);
    let d: usize = args[2].parse().unwrap();
    let k: usize = args[3].parse().unwrap();
    let classes: usize = args[4].parse().unwrap();
    let read = |name: &str| -> Vec<f64> {
        let bytes = fs::read(path.join(name)).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
            .collect()
    };
    if args.get(5).is_some_and(|s| s == "fqe") {
        let raw = read("fqe");
        let mut x = vec![];
        let mut nx = vec![];
        let mut rewards = vec![];
        let mut done = vec![];
        assert_eq!(raw.len() % (2 * d + 2), 0);
        for row in raw.chunks_exact(2 * d + 2) {
            x.extend_from_slice(&row[..d]);
            nx.extend_from_slice(&row[d..2 * d]);
            rewards.push(row[2 * d]);
            done.push(row[2 * d + 1] == 1.);
        }
        let start = Instant::now();
        let h = evaluate_frozen(&x, &nx, &rewards, &done, 0.99, 10, &solve).unwrap();
        save(path, "rust_fqe", &h, start);
        return;
    }
    let raw = read("data");
    let stride = d * 2 + k + 3;
    assert_eq!(raw.len() % stride, 0);
    let n = raw.len() / stride;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut ids = Vec::new();
    let mut memory = Replay::new(n, d, classes).unwrap();
    let mut episode = Vec::new();
    let codes = read("codes");
    assert_eq!(codes.len(), n);
    for (row, code) in raw.chunks_exact(stride).zip(codes) {
        assert!(code >= 0. && code.fract() == 0. && code < classes as f64);
        let action = code as usize;
        ids.push(action);
        x.extend_from_slice(&row[..d]);
        y.extend_from_slice(&row[2 * d..2 * d + k]);
        let terminal = row[stride - 2] == 1.;
        let truncated = row[stride - 1] == 1.;
        episode.push(Step {
            state: row[..d].to_vec(),
            next: row[d..2 * d].to_vec(),
            action,
            reward: row[stride - 3],
            terminal,
            truncated,
        });
        if terminal || truncated {
            assert!(memory.append(std::mem::take(&mut episode)))
        }
    }
    assert_eq!(memory.len(), n);
    let start = Instant::now();
    let bc = if k == 1 {
        clone_discrete(&x, d, &ids, classes, &solve)
    } else {
        clone_actions(&x, d, &y, k, &solve)
    }
    .unwrap();
    save(path, "rust_bc", &bc, start);
    let start = Instant::now();
    let iql = memory.implicit_q(0.99, 10, 0.7, 3., &solve).unwrap();
    save(path, "rust_iql", &iql.actor, start);
    let samples: Vec<_> = read("samples").iter().map(|v| *v as usize).collect();
    let start = Instant::now();
    let cql = memory
        .conservative_q(
            ConservativeConfig {
                gamma: 0.99,
                alpha: 1.,
                rate: 0.01,
                batch: 64,
                sync: 25,
            },
            &samples,
        )
        .unwrap();
    save(path, "rust_cql", &cql, start);
}
