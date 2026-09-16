//! Time a DENSE count fold (stride 1, every observation) on the widest PeMS panels, with the
//! data-sized sparse table. Answers: is dense folding already fast, or does it need sparse reads?
use modelfold::cast::direct::{keyspace, Anchor, Config, DirectFold};
use modelfold::cast::ltsf::{Scaler, Spec};
use std::time::Instant;
fn main() {
    let dir = format!(
        "{}/projects/fold/castfold/data",
        std::env::var("HOME").unwrap()
    );
    for (name, depth0, lv) in [
        ("PEMS07", 3, 16usize),
        ("PEMS07", 4, 8usize),
        ("PEMS08", 3, 16usize),
        ("PEMS08", 4, 8usize),
    ] {
        let s = Spec::find(name).unwrap();
        let Ok(raw) = s.load(&dir) else { continue };
        let (rows, chans) = (raw[0].len(), raw.len());
        let b = s.borders(rows);
        let cols = Scaler::fit(&raw, b[0].1).apply(&raw);
        let mut cfg = Config {
            anchor: Anchor::Mean,
            lookback: s.seq_len,
            horizon: 48,
            period: 288,
            depth: depth0,
            alpha: 16.0,
            levels: lv,
            scale: false,
            global: false,
        };
        while cfg.depth > 1 && keyspace(&cfg) > 4_000_000 {
            cfg.depth -= 1;
        }
        let t = Instant::now();
        let mut m = DirectFold::new(&cols, b[0], cfg);
        m.fold(&cols, None, b[0].0, b[0].1, 1); // stride 1 = DENSE, every origin
        let dt = t.elapsed();
        println!(
            "{name:<8} {chans:>4}ch depth{} levels{lv} | DENSE fold: {:>6.1}s  keys {}",
            cfg.depth,
            dt.as_secs_f64(),
            m.keys()
        );
    }
}
