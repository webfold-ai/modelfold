//! Debug harness: verify GGUF header, census, and one-step parity.
//! cargo run --release -p modelfold --example qwen35_debug

use std::fs::File;
use std::io::{Read, Write};

use modelfold::qwen35::Gguf;

fn main() {
    let path = "/home/hermes/models/Qwen3.8-9B-Q4_K_M.gguf";

    // ── 1. Verify GGUF header parsing ──────────────────────────────────────────
    println!("=== GGUF Header (v3 string-length fix verified) ===");
    let mut f = File::open(path).unwrap();
    let mut hdr = vec![0u8; 1 << 20];
    f.read(&mut hdr).unwrap();

    let ver = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let n_tens = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let n_kv = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    println!("ver={ver}, n_tensors={n_tens}, n_kv={n_kv}");

    // Open trace file
    let mut tf = File::create("/tmp/gguf_trace.txt").unwrap();

    // Parse KV pairs with explicit state (avoid borrow checker issues)
    let mut i = 24usize;
    let mut kv_parsed = 0;

    while kv_parsed < n_kv as usize && i + 4 <= hdr.len() {
        // Read string: first u32 is length
        let n_key = u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap()) as usize;
        i += 4;

        if i + n_key > hdr.len() {
            writeln!(tf, "KV[{kv_parsed}]: key truncated at i={i}, n_key={n_key}").unwrap();
            break;
        }

        let key = String::from_utf8_lossy(&hdr[i..i + n_key]).to_string();
        writeln!(tf, "KV[{kv_parsed}] key={key:?} at i={i}, n_key={n_key}").unwrap();
        i += n_key;

        if i + 4 > hdr.len() {
            writeln!(tf, "  type out of bounds at i={i}").unwrap();
            break;
        }
        let t = u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap());
        i += 4;
        writeln!(tf, "  type={t}").unwrap();

        match t {
            8 => {
                // string
                if i + 4 > hdr.len() {
                    break;
                }
                let n_val = u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap()) as usize;
                i += 4;
                if i + n_val > hdr.len() {
                    break;
                }
                let val = String::from_utf8_lossy(&hdr[i..i + n_val]).to_string();
                writeln!(tf, "  val (str, n={n_val}) = {val:?}").unwrap();
                i += n_val;

                if key.contains("arch")
                    || key.contains("name")
                    || key.contains("vocab")
                    || key.contains("ctx")
                {
                    println!("  {key:?} = {val:?}");
                }
                if key == "general.architecture" {
                    println!("architecture = {:?}", val);
                }
            }
            4 => {
                // f32
                if i + 4 > hdr.len() {
                    break;
                }
                let v = f32::from_le_bytes(hdr[i..i + 4].try_into().unwrap());
                writeln!(tf, "  val f32 = {v}").unwrap();
                i += 4;
            }
            5 => {
                // u32
                if i + 4 > hdr.len() {
                    break;
                }
                let v = u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap());
                writeln!(tf, "  val u32 = {v}").unwrap();
                i += 4;
            }
            9 => {
                // array
                if i + 4 > hdr.len() {
                    break;
                }
                let et = u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap());
                i += 4;
                if i + 8 > hdr.len() {
                    break;
                }
                let n = u64::from_le_bytes(hdr[i..i + 8].try_into().unwrap());
                writeln!(tf, "  val ARRAY[et={et}, n={n}]").unwrap();
                i += 8;
            }
            _ => {
                writeln!(tf, "  !! unknown type {t}").unwrap();
                break;
            }
        }
        kv_parsed += 1;
    }

    drop(tf);
    println!("Trace written to /tmp/gguf_trace.txt");

    // ── 2. Tensor census ────────────────────────────────────────────────────────
    println!("\n=== Tensor Census ===");
    println!("Calling Gguf::open a second time...");
    let g = Gguf::open(path).expect("open");
    let names = g.tensor_names();
    for (name, dims) in names.iter().take(20) {
        println!("  {name:45} {dims:?}");
    }
    println!("  ... ({}/{} total)", names.len(), names.len());

    // Group by layer type
    let gdn = names
        .iter()
        .filter(|(n, _)| n.contains("blk.") && n.contains("ssm_"))
        .count();
    let attn = names
        .iter()
        .filter(|(n, _)| n.contains("blk.") && n.contains("attn_"))
        .count();
    let ffn = names
        .iter()
        .filter(|(n, _)| {
            n.contains("blk.")
                && (n.contains("ffn_gate") || n.contains("ffn_up") || n.contains("ffn_down"))
        })
        .count();
    println!("GDN tensors: {gdn}, Attn tensors: {attn}, FFN tensors: {ffn}");

    // ── 3. Load model + parity step ───────────────────────────────────────────
    println!("\n=== Loading model ===");
    let mut m = modelfold::qwen35::Qwen35::load(path).expect("load");
    println!("model loaded OK");

    // Same prompt as the lane: "The capital of France is"
    let toks = vec![0u32, 6511, 314, 9338, 369];
    println!("tokens: {toks:?}");

    let mut last_logits = vec![];
    for (pos, &t) in toks.iter().enumerate() {
        last_logits = m.step(t, pos);
    }

    // Top-5
    let mut idx: Vec<usize> = (0..last_logits.len()).collect();
    idx.sort_by(|&a, &b| last_logits[b].partial_cmp(&last_logits[a]).unwrap());
    let top5: Vec<(usize, f32)> = idx.iter().take(5).map(|&i| (i, last_logits[i])).collect();
    let argmax = top5[0].0;
    println!("\nours argmax = {argmax}");
    println!("ours top5:");
    for (rank, (id, logit)) in top5.iter().enumerate() {
        println!("  {:2}. token {:6}  logit {:+8.4}", rank + 1, id, logit);
    }

    // Lane reference (empirical, from gguf-native-parity.md):
    // argmax should be 11751, top5: [11751, 264, 279, 3750, 7172]
    let lane_top5 = vec![11751, 264, 279, 3750, 7172];
    let match5: Vec<_> = top5
        .iter()
        .map(|(id, _)| *id as u32)
        .filter(|id| lane_top5.contains(id))
        .collect();
    println!("\nLane reference: argmax=11751, top5={lane_top5:?}");
    println!(
        "top-5 match: {}/5 = {}",
        match5.len(),
        if match5.len() >= 4 {
            "PARITY PASS"
        } else {
            "DIVERGED"
        }
    );
}
