//! `toto_diag` — find the cells that dominate MSE[mean] on hospital/M/short (diagnostic).
#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
use modelfold::cast::gift::SeriesSet;
use modelfold::cast::toto::{Group, Toto, WeightFormat};
fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .unwrap();
    let set = SeriesSet::load("/home/user/gifteval_data/hospital_M_short.cfseries").unwrap();
    let model = Toto::load("/home/user/mf-toto-w/open-base", WeightFormat::F32).unwrap();
    let mut gs = Vec::new();
    let mut tg = Vec::new();
    for si in 0..set.series.len() {
        let w = set.test_window(si, 0).unwrap();
        let h = &w.context[w.context.len() - 64..];
        gs.push(Group::univariate(
            &h.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        ));
        tg.push(w.target.to_vec());
    }
    for sd in [1u64, 2, 3, 4, 5, 6, 7, 8] {
        let seeds: Vec<u64> = (0..gs.len() as u64).map(|i| sd * 1_000_003 + i).collect();
        let fc = model.forecast_samples(&gs, 12, 256, &seeds);
        let mut cells = Vec::new();
        let (mut se_mean, mut se_med, mut n) = (0.0, 0.0, 0.0);
        for (i, f) in fc.iter().enumerate() {
            for h in 0..12 {
                let mut s = f.at(0, h).to_vec();
                s.sort_by(|a, b| a.total_cmp(b));
                let mean = s.iter().map(|&x| f64::from(x)).sum::<f64>() / 256.0;
                let med = f64::from(s[128]);
                let y = tg[i][h];
                se_mean += (y - mean).powi(2);
                se_med += (y - med).powi(2);
                n += 1.0;
                cells.push((
                    (y - mean).powi(2),
                    i,
                    h,
                    mean,
                    med,
                    y,
                    f64::from(s[0]),
                    f64::from(s[255]),
                    f64::from(s[250]),
                ));
            }
        }
        println!(
            "seed {sd}: MSE mean {:.1} median {:.1}",
            se_mean / n,
            se_med / n
        );
        cells.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for c in cells.iter().take(1) {
            println!("item {} h {} se {:.3e} mean {:.1} median {:.1} truth {:.1} min {:.1} max {:.1} p98 {:.1} share of total {:.3}", c.1, c.2, c.0, c.3, c.4, c.5, c.6, c.7, c.8, c.0 / se_mean);
        }
    }
}
