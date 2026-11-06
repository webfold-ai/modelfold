//! `toto_tail` — tail check of the Rust mixture sampler against the analytic mixture CDF (8M draws), on the mixture
//! parameters dumped from the PyTorch reference (case A, first series, first output step).
use modelfold::cast::toto::{Mixture, Rng};
use modelfold::data::safetensors::Checkpoint;

fn main() {
    let ck = Checkpoint::open("/home/user/mf-toto-py/ref.safetensors").unwrap();
    let g = |n: &str| {
        ck.tensor(&format!("A.{n}")).unwrap().values[..24]
            .iter()
            .map(|&x| f64::from(x))
            .collect::<Vec<f64>>()
    };
    let (df, ml, ms, pr) = (g("df"), g("mloc"), g("mscale"), g("probs"));
    let mx = Mixture {
        df: &df,
        loc: &ml,
        scale: &ms,
        prob: &pr,
    };
    let n = 8_000_000usize;
    let mut rng = Rng::keyed(1, 2, 3, 4);
    let mut xs = Vec::with_capacity(n);
    for _ in 0..n {
        let u = rng.uniform();
        let (mut acc, mut c) = (0.0, 23);
        for (i, p) in pr.iter().enumerate() {
            acc += p;
            if u < acc {
                c = i;
                break;
            }
        }
        xs.push(ml[c] + ms[c] * rng.student_t(df[c]));
    }
    for z in [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0] {
        let up = xs.iter().filter(|&&x| x > z).count();
        let lo = xs.iter().filter(|&&x| x < -z).count();
        println!(
            "z={z:6.0} upper emp {up:8} exp {:10.1} | lower emp {lo:8} exp {:10.1}",
            n as f64 * (1.0 - mx.cdf(z)),
            n as f64 * mx.cdf(-z)
        );
    }
    let mean = xs.iter().sum::<f64>() / n as f64;
    println!(
        "max {:.1} min {:.1} mean {mean:.3}",
        xs.iter().cloned().fold(f64::MIN, f64::max),
        xs.iter().cloned().fold(f64::MAX, f64::min)
    );
}
