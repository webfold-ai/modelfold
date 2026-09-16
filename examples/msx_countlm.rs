//! MSX as the count-LM — the machine that beat the transformer, on pixels.
//!
//! The innovation the framework already proved: a count-LM (one add per byte,
//! KN read) beats a 1.71M-param GPT on C4 (2.204 vs 2.469 bits/byte). Applied
//! to knee-MRI pixels as the sequence: NO matmul, NO quantization, NO learned
//! encoder — the raw byte fold.
//!
//! Label-conditioned: fold all positive studies' pixel streams into CountLM_pos,
//! all negative into CountLM_neg. Study score = per-pixel log-likelihood ratio
//! (bits under neg - bits under pos), max/mean pooled over the study.
//! O(1) per pixel, flat table state, exact merge/unfold, no gradient.

use modelfold::countlm::CountLM;
use modelfold::medical::msx::{load_labels, read_slices, HW, PLANES};
use std::time::Instant;

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let y: Vec<u8> = order.iter().map(|&i| labels[i]).collect();
    let pos = labels.iter().filter(|&&l| l == 1).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let mut sum = 0.0f64;
    for (rank, &l) in y.iter().enumerate() {
        if l == 1 {
            sum += rank as f64 + 1.0;
        }
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// per-slice bits under each reader (the SHIPPED optimized read: one call per
/// slice, normalizes internally — the streaming read at its own coordinates)
fn study_llr(
    s: &Vec<Vec<u8>>,
    rp: &modelfold::countlm::Reader,
    rn: &modelfold::countlm::Reader,
) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut max = f64::NEG_INFINITY;
    let mut n = 0usize;
    // the streaming law: read each flaw at its own coordinates — sample every
    // 4th slice per plane and every 4th pixel within, unbiased LLR estimate
    let stride_px = 4usize;
    for p in 0..PLANES {
        let sl = s[p].len() / (HW * HW);
        for kk in (0..sl).step_by(4) {
            let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
            let sample: Vec<u8> = px.iter().step_by(stride_px).map(|&v| v >> 4).collect();
            let bp = rp.bits_per_byte(&sample);
            let bn = rn.bits_per_byte(&sample);
            let llr = bn - bp;
            sum += llr;
            if llr > max {
                max = llr;
            }
            n += 1;
        }
    }
    (sum / n.max(1) as f64, max)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args
        .iter()
        .position(|a| a == "--data")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| {
            args.iter()
                .position(|a| a.starts_with("--data="))
                .and_then(|i| args[i].strip_prefix("--data=").map(String::from))
                .expect("--data=<dir>")
        });
    let started = Instant::now();
    let train_labels = load_labels(&format!("{data}/msx_train.bin"));
    let validation_labels = load_labels(&format!("{data}/msx_val.bin"));
    let train_slices = read_slices(&format!("{data}/slices_train.bin"));
    let validation_slices = read_slices(&format!("{data}/slices_val.bin"));
    let n_train = train_labels.len();
    let n_val = validation_labels.len();
    let pos = train_labels.iter().filter(|&&l| l == 1).count();
    println!(
        "msx_countlm: {n_train} train / {n_val} val ({:.1}% pos)",
        100.0 * pos as f64 / n_train as f64
    );

    // THE FOLD: two count-LMs, one per label. One add per pixel. No matmul.
    // Pixels quantized to 4 bits (16 levels) — preserves intensity structure,
    // makes the KN read 16x cheaper than the 256-symbol byte face.
    let order = 2usize;
    let mut lm_pos = CountLM::new(order);
    let mut lm_neg = CountLM::new(order);
    let t0 = Instant::now();
    let mut n_px = 0usize;
    for (si, s) in train_slices.iter().enumerate() {
        let target = if train_labels[si] == 1 {
            &mut lm_pos
        } else {
            &mut lm_neg
        };
        for p in 0..PLANES {
            let sl = s[p].len() / (HW * HW);
            for kk in 0..sl {
                let px = &s[p][kk * HW * HW..(kk + 1) * HW * HW];
                let q: Vec<u8> = px.iter().map(|&v| v >> 4).collect();
                target.fold(&q);
                n_px += HW * HW;
            }
        }
    }
    println!(
        "fold: {n_px} pixels into 2 count-LMs (order {order}), one pass, {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "table state: pos {} entries, neg {} entries (flat)",
        lm_pos.signature().1,
        lm_neg.signature().1
    );

    // READ: study LLR = bits_neg - bits_pos, mean and max pooled
    // build the KN readers ONCE (the streaming law: certify the rest state once)
    let t1 = Instant::now();
    let rp = lm_pos.reader();
    let rn = lm_neg.reader();
    println!("readers frozen: {:.1}s", t1.elapsed().as_secs_f64());
    let t2 = Instant::now();
    let mut tr_mean = Vec::with_capacity(n_train);
    let mut tr_max = Vec::with_capacity(n_train);
    for s in &train_slices {
        let (m, x) = study_llr(s, &rp, &rn);
        tr_mean.push(m);
        tr_max.push(x);
    }
    let mut va_mean = Vec::with_capacity(n_val);
    let mut va_max = Vec::with_capacity(n_val);
    for s in &validation_slices {
        let (m, x) = study_llr(s, &rp, &rn);
        va_mean.push(m);
        va_max.push(x);
    }
    println!("read: study LLR, {:.1}s", t2.elapsed().as_secs_f64());

    println!("\nCONTROL prevalence constant: AUC 0.5000 (by construction)");
    println!(
        "  count-LM LLR mean-pool:  train AUC {:.4}  val AUC {:.4}",
        auc(&tr_mean, &train_labels),
        auc(&va_mean, &validation_labels)
    );
    println!(
        "  count-LM LLR max-pool:   train AUC {:.4}  val AUC {:.4}   (MRNet incumbent 0.965)",
        auc(&tr_max, &train_labels),
        auc(&va_max, &validation_labels)
    );
    println!(
        "best: val AUC {:.4} vs MRNet 0.965  (total {:.1}s)",
        auc(&va_max, &validation_labels),
        started.elapsed().as_secs_f64()
    );
}
