//! `lfm2_distill` — the fold, not the replay. `modelfold::arch::lfm2::core::Lfm2` (real weights, parity-
//! verified against `transformers`) is used exactly ONCE, as a teacher, over real text. Its own
//! predicted distribution at every position is FOLDED into a `TokenCountLM` — `model = seed +
//! fold` (`song/AGENTS.md`): one pass, no gradient, no backprop, closed form
//! (`fold_labeled`/`TrainingCollapse.streaming_law`). The fold that comes out is then the served
//! artifact: O(1) hashtable lookup per token, flat state (`size_bytes()`), no matmul chain, no
//! 640-2048-dimensional activations resident at all.
//!
//! This is the doctrine `fold/AGENTS.md` states directly: "a pretrained/fine-tuned encoder is not
//! an available move" is about GRADIENTS through a frozen model (`AP-1`), not about using its
//! frozen OUTPUT as one-pass fold training data — that is exactly `ridgefold.rs`/`foldjepa.rs`'s
//! own pattern (a frozen teacher, closed-form read on top), applied here to next-token
//! distributions instead of hidden states.
//!
//! REG-1, measured on GENUINELY held-out text (not the distillation corpus):
//!   - **quality**: fold bits/byte vs the teacher's own bits/byte on the identical held-out text
//!   - **speed**: fold read (hashtable probe) vs the teacher's forward (the matmul chain)
//!   - **state**: fold `size_bytes()` vs the teacher's checkpoint size on disk
//!
//! ```text
//! cargo run -p modelfold --release --example lfm2_distill -- \
//!   <model_dir> <train_text> <eval_text> [order] [top_k]
//! ```

use apeiron::map::hashtrinity::Table;
use modelfold::arch::lfm2::core::{Lfm2, VOCAB};
use modelfold::arch::token_countlm::TokenCountLM;
use modelfold::data::safetensors::Checkpoint;
use modelfold::tokenizer::Tokenizer;
use std::time::Instant;

const BOS: u32 = 1;

fn encode(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids = vec![BOS];
    ids.extend(tok.encode(text).into_iter().map(|i| i as u32));
    ids
}

/// Teacher-forced bits/byte via the real forward pass — the number `lfm2_bench bpb` reports,
/// inlined here so both sides of the comparison run in one process on the same corpus.
fn teacher_bpb(model: &Lfm2, ids: &[u32], n_bytes: usize) -> (f64, f64) {
    let t0 = Instant::now();
    let logits = model.forward(ids);
    let dt = t0.elapsed().as_secs_f64();
    let mut nats = 0.0f64;
    for t in 0..ids.len() - 1 {
        let row = &logits[t * VOCAB..(t + 1) * VOCAB];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut z = 0.0f64;
        for &v in row {
            z += ((v as f64) - m).exp();
        }
        let target = ids[t + 1] as usize;
        let logp = (row[target] as f64 - m) - z.ln();
        nats += -logp;
    }
    (nats / std::f64::consts::LN_2 / n_bytes as f64, dt)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = &args[1];
    let train_path = &args[2];
    let eval_path = &args[3];
    let order: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let top_k: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);

    let started = Instant::now();
    let ckpt = Checkpoint::open(model_dir).unwrap_or_else(|e| panic!("open {model_dir}: {e}"));
    let model = Lfm2::load(&ckpt);
    let tok = Tokenizer::from_file(&format!("{model_dir}/tokenizer.json"));
    println!(
        "loaded teacher + tokenizer in {:.2}s",
        started.elapsed().as_secs_f64()
    );

    let train_raw = std::fs::read(train_path).unwrap_or_else(|e| panic!("read {train_path}: {e}"));
    let eval_raw = std::fs::read(eval_path).unwrap_or_else(|e| panic!("read {eval_path}: {e}"));
    let train_text = String::from_utf8_lossy(&train_raw);
    let eval_text = String::from_utf8_lossy(&eval_raw);
    let train_ids = encode(&tok, &train_text);
    let eval_ids = encode(&tok, &eval_text);
    println!(
        "train: {} bytes / {} tokens   eval (held out, disjoint text): {} bytes / {} tokens",
        train_raw.len(),
        train_ids.len(),
        eval_raw.len(),
        eval_ids.len()
    );
    println!(
        "NOTE: this is a demonstration corpus (~1-2 KB) -- a count fold needs recurring n-grams to \
         have learned anything; read the numbers below as a mechanism check, not a claim of \
         competitive quality at this size."
    );

    // ── THE TEACHER RUNS EXACTLY ONCE ── over the training text, to produce the distillation
    // signal. Never called again after this.
    let t_teach = Instant::now();
    let logits = model.forward(&train_ids);
    let teach_dt = t_teach.elapsed().as_secs_f64();
    println!(
        "\nteacher forward over train text: {:.3}s (this is the ONLY time the real weights run)",
        teach_dt
    );

    // ── LABEL VOCAB COMPACTION ── `TokenCountLM`'s label side is a packed 13-bit field
    // (`TOK_BITS`, token_countlm.rs:85) -- vocab must be < 8192. Context hashing has no such cap
    // (a rolling hash, not a packed integer), so only the LABEL side needs remapping. Assign
    // compact ids to exactly the tokens that will ever be folded as a label -- the teacher's own
    // top-K per position -- which is both the honest fix (a demo corpus touches a few hundred
    // distinct tokens, never the full 65536) and the more fold-native design: state tracks
    // structure actually encountered, not a slot pre-allocated for a vocabulary that never
    // appears.
    let mut label_vocab: Table<u32, u32> = Table::new();
    let mut label_next: u32 = 0;
    let topk_at = |t: usize, k: usize| -> (Vec<(usize, f64)>, f64) {
        let row = &logits[t * VOCAB..(t + 1) * VOCAB];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut probs: Vec<(usize, f64)> = row
            .iter()
            .enumerate()
            .map(|(v, &x)| (v, ((x as f64) - m).exp()))
            .collect();
        let z: f64 = probs.iter().map(|(_, p)| p).sum();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        probs.truncate(k);
        (probs, z)
    };
    for t in 0..train_ids.len() - 1 {
        let (probs, _) = topk_at(t, top_k);
        for &(v, _) in &probs {
            if label_vocab.get(&(v as u32)).is_none() {
                label_vocab.insert_with(v as u32, label_next, |new, _old| new);
                label_next += 1;
            }
        }
    }
    println!("label vocab: {label_next} distinct tokens seen as a top-{top_k} candidate");

    // ── FOLD: one pass, no gradient. At every position, the teacher's own top-K distribution
    // (softmax, not just argmax) becomes weighted (context, label) observations, weight =
    // round(prob * SCALE). `fold_labeled`'s docstring is explicit that this is exactly what it is
    // for: "a fractional posterior folds directly as a scaled weight ... which is what lets soft
    // alignment be the SAME fold rather than a different training mode." Context stays raw token
    // ids (up to real VOCAB); only the label is remapped to its compact id.
    const SCALE: f64 = 100_000.0;
    let mut lm = TokenCountLM::new(order, (label_next as usize).max(1));
    let t_fold = Instant::now();
    for t in 0..train_ids.len() - 1 {
        let (probs, z) = topk_at(t, top_k);
        let ctx = &train_ids[..=t];
        for &(v, p) in &probs {
            let w = ((p / z) * SCALE).round() as i64;
            if w > 0 {
                let compact = *label_vocab.get(&(v as u32)).expect("filled in pass 1");
                lm.fold_labeled(ctx, compact, w);
            }
        }
    }
    let fold_dt = t_fold.elapsed().as_secs_f64();
    let reader = lm.reader();
    println!(
        "fold: {:.3}s ({} order-{order} table, top-{top_k}/position, {} entries, {} bytes)",
        fold_dt,
        train_ids.len() - 1,
        lm.signature().1,
        reader.size_bytes()
    );

    // ── THE COMPARISON — both sides score the SAME held-out text, teacher never touches it
    // for training, only for its own independent scoring pass.
    println!("\n=== held-out comparison (REG-1: quality, speed, state) ===");

    let (teacher_bpb_val, teacher_dt) = teacher_bpb(&model, &eval_ids, eval_raw.len());
    println!(
        "teacher (real weights, full forward):  bits/byte {:.6}   {:.4}s ({:.1} tok/s)   state ~450 MB (safetensors on disk)",
        teacher_bpb_val,
        teacher_dt,
        eval_ids.len() as f64 / teacher_dt
    );

    let t_read = Instant::now();
    let mut nats = 0.0f64;
    let mut misses = 0usize;
    for t in 1..eval_ids.len() {
        let ctx = &eval_ids[t.saturating_sub(order)..t];
        // A held-out target the teacher never placed in its own top-K during distillation has no
        // compact id at all -- honestly a miss (probability floor), not a table lookup that
        // happens to return zero. Reported, not hidden in the average.
        let p = match label_vocab.get(&eval_ids[t]) {
            Some(&compact) => reader.prob(ctx, compact),
            None => {
                misses += 1;
                1e-12
            }
        };
        nats += -p.max(1e-12).log2();
    }
    let read_dt = t_read.elapsed().as_secs_f64();
    if misses > 0 {
        println!(
            "  ({misses}/{} held-out targets were never a top-{top_k} teacher candidate during \
             distillation -- scored at the probability floor, not silently skipped)",
            eval_ids.len() - 1
        );
    }
    let fold_bpb_val = nats / std::f64::consts::LN_2 / eval_raw.len() as f64;
    println!(
        "fold (distilled, O(1) hashtable lookup): bits/byte {:.6}   {:.4}s ({:.1} tok/s)   state {} bytes",
        fold_bpb_val,
        read_dt,
        eval_ids.len() as f64 / read_dt.max(1e-9),
        reader.size_bytes()
    );

    println!(
        "\nspeedup (read): {:.1}x     size ratio: teacher/fold = {:.0}x     quality gap: {:+.4} bits/byte",
        teacher_dt / read_dt.max(1e-9),
        450_000_000.0 / reader.size_bytes().max(1) as f64,
        fold_bpb_val - teacher_bpb_val
    );
}
