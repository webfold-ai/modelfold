//! The seal `.seed` measurement — SEED_SPEC §5.1 on real weights: bits/weight of the
//! entropy-coded store vs the raw-packed treaty (GGUF-class). Reads an f32 blob, shapes it
//! m×k (k = 4096), packs at 4 and 8 bits, verifies unpack ≡ quantize bit-exactly.
fn stream_sizes(packed: &[u8]) -> Vec<(usize, usize)> {
    // walk the HTSEAL1 frame: 4 × [u64 len | seq frame]; report (coded, decoded) per stream
    let mut p = 29usize;
    let mut out = Vec::new();
    for _ in 0..4 {
        let zl = u64::from_le_bytes(packed[p..p + 8].try_into().unwrap()) as usize;
        p += 8;
        let raw = hashtrinity::codec::lz::decompress(&packed[p..p + zl]).len();
        out.push((zl, raw));
        p += zl;
    }
    out
}

fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let w: Vec<f32> = d
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let k = 4096usize;
    let m = w.len() / k;
    let w = &w[..m * k];
    println!("{} weights as {m}x{k}", m * k);
    for bits in [4u32, 8] {
        let seal = modelfold::quant::seal::Seal::new(bits, 32);
        let t = std::time::Instant::now();
        let packed = seal.pack(w, m, k, None);
        let te = t.elapsed().as_secs_f64();
        let (back, _, _) = modelfold::quant::seal::Seal::unpack(&packed);
        let wq = seal.quantize(w, m, k, None);
        assert!(
            wq.iter()
                .zip(&back)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "roundtrip"
        );
        let bw = 8.0 * packed.len() as f64 / (m * k) as f64;
        let rmse = (w
            .iter()
            .zip(&wq)
            .map(|(&a, &b)| f64::from(a - b) * f64::from(a - b))
            .sum::<f64>()
            / (m * k) as f64)
            .sqrt();
        let maxe = w
            .iter()
            .zip(&wq)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0f32, f32::max);
        // the raw treaty: codes at `bits` + f16 (d,m) per block of 32 = bits + 1.0 (Q4_1's shape)
        let raw = f64::from(bits) + 1.0;
        println!(
            "  bits {bits}: packed {} B = {bw:.3} b/w  (raw f16 floor {raw:.1}, GGUF Q4_0 4.5 / Q4_1 5.0)  rmse {rmse:.3e} maxe {maxe:.3e}  pack {te:.2}s",
            packed.len()
        );
        for (name, (z, r)) in ["codes", "d", "m", "s"].iter().zip(stream_sizes(&packed)) {
            if r > 0 {
                println!(
                    "    {name:<6} {r:>9} B -> {z:>9} B  ({:.3} b/w)",
                    8.0 * z as f64 / (m * k) as f64
                );
            }
        }
    }
}
