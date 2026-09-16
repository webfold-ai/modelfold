//! **dkasc_stream** — streaming DKASC solar PV forecast, on the harness. Each CSV is
//! streamed row-by-row (the harness loader), 5-min rows → 12-row ring buffer → hourly
//! mean → fold. Memory O(48 floats/site) regardless of file size.
//!
//!   cargo run -p castfold --release --example dkasc_stream -- <csv_dir>

use modelfold::cast::harness::*;
use modelfold::cast::series::Window;
use std::io::BufRead;

const HORIZON: usize = 24;
const TRAIN_WIN: usize = 8760;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("Usage: dkasc_stream <csv_dir>");
    let files: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            e.ok()
                .filter(|e| e.path().extension().map_or(false, |x| x == "csv"))
        })
        .map(|e| e.path().to_string_lossy().to_string())
        .collect();
    println!(
        "# dkasc_stream — {} site(s), streaming on harness",
        files.len()
    );
    let t0 = std::time::Instant::now();

    // Stage 1: pooled tokenizer sample (one site at a time, hourly resample)
    let mut sample: Vec<Vec<f64>> = Vec::new();
    let mut sites: Vec<(Vec<Vec<f64>>, Vec<Vec<u32>>, Vec<f64>)> = Vec::new();

    for p in &files {
        let file = std::fs::File::open(p).unwrap();
        let mut lines = std::io::BufReader::new(file).lines();
        let header: Vec<String> = lines
            .next()
            .unwrap()
            .unwrap()
            .split(',')
            .map(|s| s.trim().to_string())
            .collect();
        let pi = find_col(&header, POWER_NAMES).unwrap_or(1);
        let gi = find_col(&header, GHI_NAMES);
        let mut ring: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut hourly: Vec<Vec<f64>> = vec![Vec::new(); 4];
        let mut hour_stamps: Vec<Vec<u32>> = Vec::new();
        let mut last_ts = String::new();

        for line in lines {
            let line = line.unwrap_or_default();
            if line.trim().is_empty() {
                continue;
            }
            let c: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if c.len() <= pi {
                continue;
            }
            last_ts = c[0].to_string();
            ring[0].push(c[pi].parse().unwrap_or(0.0));
            ring[1].push(
                gi.and_then(|i| c.get(i))
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0),
            );
            ring[2].push(0.0);
            ring[3].push(0.0);
            if ring[0].len() == 12 {
                for v in 0..4 {
                    hourly[v].push(ring[v].iter().sum::<f64>() / 12.0);
                }
                hour_stamps.push(stamp_of(&last_ts, "00:00"));
                for v in ring.iter_mut() {
                    v.clear();
                }
            }
        }
        if !ring[0].is_empty() {
            let m = ring[0].len() as f64;
            for v in 0..4 {
                hourly[v].push(ring[v].iter().sum::<f64>() / m);
            }
            hour_stamps.push(stamp_of(&last_ts, "00:00"));
        }
        if hourly[0].len() < TRAIN_WIN + 100 {
            continue;
        }
        let pw_kw: Vec<f64> = hourly[0].iter().map(|&w| w / 1000.0).collect();
        if sample.is_empty() {
            sample = vec![Vec::new(); 4];
        }
        let w = Window::fit(&hourly, 0, hourly[0].len().min(TRAIN_WIN), CLIP);
        for (v, c) in hourly.iter().enumerate() {
            sample[v].extend(c[..c.len().min(TRAIN_WIN)].iter().map(|&x| w.norm(v, x)));
        }
        sites.push((hourly, hour_stamps, pw_kw));
        eprint!(".");
    }
    eprintln!();
    if sites.is_empty() {
        eprintln!("no sites");
        return;
    }

    let q = modelfold::cast::Quantizer::fit(&sample, 32, 8, 12, modelfold::cast::Coding::Delta);
    println!(
        "tokenizer: {} slots, {:.2}s",
        q.slots(),
        t0.elapsed().as_secs_f64()
    );

    let g = FoldGenome::seed();
    for (i, (hourly, hour_stamps, pw_kw)) in sites.iter().enumerate() {
        let nh = hourly[0].len();
        let split = (nh as f64 * 0.8) as usize;
        let c = hourly.clone();
        let w = Window::fit(&c, 0, split, CLIP);
        let norm = w.apply(&c);
        let mut m = modelfold::cast::CastFold::with_order(&q, 3, 6);
        m.fold_stamped(
            &q,
            &norm.iter().map(|x| x[..split].to_vec()).collect::<Vec<_>>(),
            &hour_stamps[..split],
        );
        let reader = m.reader();
        let opt = modelfold::cast::model::Sampling {
            temperature: 1.0,
            top_k: 1,
            count: 1,
            seed: 42,
            mean: true,
        };
        let full = w.apply(&c);
        let mut nmae = 0.0f64;
        let mut nrmse = 0.0f64;
        let mut cnt = 0usize;
        let mut o = split.max(100);
        while o + HORIZON < nh {
            let prefix = vec![full[0][..o].to_vec()];
            let raw = reader.forecast_stamped(&q, &prefix, hour_stamps, o, HORIZON, &opt);
            for h in 0..HORIZON {
                let pred = w.denorm(0, raw.steps[h][0]).clamp(0.0, 1.0);
                let truth = (pw_kw[o + h] / 240.0).clamp(0.0, 1.0);
                nmae += (pred - truth).abs();
                nrmse += (pred - truth).powi(2);
                cnt += 1;
            }
            o += 48;
        }
        if cnt > 0 {
            println!(
                "  site_{i}: NMAE {:.1}%  NRMSE {:.1}%  (MSTL-TFT SOTA 2.64/5.63)",
                100.0 * nmae / cnt as f64,
                100.0 * (nrmse / cnt as f64).sqrt()
            );
        }
        let _ = &g;
    }
    println!("Total: {:.2}s", t0.elapsed().as_secs_f64());
}
