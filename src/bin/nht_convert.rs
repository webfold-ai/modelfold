//! nht_convert — the lift: sharded BF16 safetensors → quantized `.nht` seed.
//!
//!   cargo run --release -p modelfold --bin nht_convert -- <ckpt-dir> <out.nht>
//!
//! `<ckpt-dir>` is the directory holding `model.safetensors.index.json` + shards (the HF download
//! dir). Reads each tensor via `crate::data::safetensors::Checkpoint` (BF16 → f32), quantizes to q2_0
//! row-padded blocks (2.125 bits/weight), writes the fixed-order `.nht`. Big matrices q2_0; tiny
//! params raw BF16.

use modelfold::arch::nht::core;
use modelfold::data::safetensors::Checkpoint;
use std::io::Write;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: nht_convert <ckpt-dir> <out.nht>");
        std::process::exit(2);
    }
    let (ckpt_dir, out_path) = (&args[1], &args[2]);
    let ckpt = Checkpoint::open(ckpt_dir).expect("open checkpoint");
    let config_json = std::fs::read_to_string(std::path::Path::new(ckpt_dir).join("config.json"))
        .expect("read config.json");
    let t0 = Instant::now();
    let mut out = std::io::BufWriter::new(std::fs::File::create(out_path).expect("create output"));
    let written =
        modelfold::arch::nht::core::convert(&ckpt, &config_json, &mut out, true).expect("convert");
    out.flush().expect("flush");
    eprintln!(
        "── {:.1} GB · {:.1} s · {:.1} MB/s",
        written as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        written as f64 / 1e6 / t0.elapsed().as_secs_f64()
    );
}
