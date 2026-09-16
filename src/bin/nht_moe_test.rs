//! nht_moe_test — run my layer-N MoE on a given input, dump the output.
use modelfold::arch::nht::core;
use modelfold::arch::nht::run::moe_block;
use std::fs;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = core::load(&args[1]).expect("load");
    let layer_idx: usize = std::env::var("NHT_MOE_LAYER")
        .unwrap_or("6".into())
        .parse()
        .unwrap();
    let in_path = std::env::var("NHT_MOE_IN").expect("NHT_MOE_IN");
    let x: Vec<f32> = fs::read(in_path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let moe = model.layers[layer_idx].moe.as_ref().expect("moe layer");
    let mut out = vec![0f32; model.cfg.hidden];
    moe_block(&model.cfg, moe, &x, &mut out);
    let mut bytes = Vec::with_capacity(out.len() * 4);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write("/tmp/my_l6_moe.f32", bytes).unwrap();
    println!(
        "my l6 moe output norm {}",
        out.iter().map(|v| v * v).sum::<f32>().sqrt()
    );
}
