//! nht_route_test — dump my engine's router top-k for a layer on a given input.
use modelfold::arch::nht::core;
use modelfold::arch::nht::run::moe_route;
use std::fs;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = core::load(&args[1]).expect("load");
    let layer_idx: usize = std::env::var("NHT_ROUTE_LAYER")
        .unwrap_or("6".into())
        .parse()
        .unwrap();
    let in_path = std::env::var("NHT_ROUTE_IN").expect("NHT_ROUTE_IN");
    let x: Vec<f32> = fs::read(in_path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let layer = &model.layers[layer_idx];
    let moe = layer.moe.as_ref().expect("moe layer");
    let mut idx = Vec::new();
    let mut w = Vec::new();
    let mut logits = vec![0f32; model.cfg.n_routed_experts];
    // replicate gemv via the same code path — but gemv_q is private. Use the gate matmul manually via row()
    // First: what does gate row look like?
    let mut row = vec![0f32; model.cfg.hidden];
    moe.gate.row(0, &mut row);
    println!(
        "gate row0 first4: {:?} norm {}",
        &row[..4],
        row.iter().map(|v| v * v).sum::<f32>().sqrt()
    );
    println!(
        "x first4: {:?} norm {}",
        &x[..4],
        x.iter().map(|v| v * v).sum::<f32>().sqrt()
    );
    moe_route(&model.cfg, moe, &x, &mut idx, &mut w);
    println!("top{}: {:?}", model.cfg.n_experts_per_tok, idx);
    println!("weights: {:?}", w);
}
