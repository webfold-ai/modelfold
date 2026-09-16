//! Debug shapes: print intermediate values to find the parity bug.

use modelfold::qwen35::Qwen35;

fn main() {
    let mut m = Qwen35::load("/home/hermes/models/Qwen3.8-9B-Q4_K_M.gguf").expect("load");

    println!("=== Model ===");
    println!(
        "vocab size (from output): rows={}",
        m.debug_logits_from_hidden(&vec![0.0; 4096]).len()
    );

    // Embed BOS token 0
    let emb = m.debug_embed(0);
    println!("\nemb[0] first 8: {:?}", &emb[..8]);
    println!(
        "emb[0] stats: min={:.4} max={:.4} mean={:.4}",
        emb.iter().fold(f32::INFINITY, |a, &b| a.min(b)),
        emb.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)),
        emb.iter().sum::<f32>() / emb.len() as f32
    );

    // Layer 0 GDN
    let x0 = emb.clone();
    let gdn0 = m.debug_gdn_layer(0, x0);
    println!("\nafter GDN layer 0, first 8: {:?}", &gdn0[..8]);
    println!(
        "GDN layer 0 stats: min={:.4} max={:.4}",
        gdn0.iter().fold(f32::INFINITY, |a, &b| a.min(b)),
        gdn0.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
    );

    // Full forward step
    let logits = m.step(0, 0);
    println!("\nlogits[0..8]: {:?}", &logits[..8]);
    println!(
        "logits stats: min={:.4} max={:.4} mean={:.4}",
        logits.iter().fold(f32::INFINITY, |a, &b| a.min(b)),
        logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)),
        logits.iter().sum::<f32>() / logits.len() as f32
    );

    // Logit at token 11751
    println!("\nlogit[11751] = {}", logits[11751]);
    println!(
        "ours argmax = {}",
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    );

    // Lane reference
    println!("lane argmax = 11751 (\" Paris\")");
    println!("lane logit[11751] = -1.0439");
}
