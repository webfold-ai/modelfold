//! **The device top-k, graded against a float64 CPU reference.**
//!
//! The reference is `bedrock::serve::model::route_topk`'s arithmetic restated here, deliberately
//! independently, so the two can disagree. Both scoring families run, with and without a router
//! bias, because the bug worth catching is a bias that leaks into the mixture weight.
//!
//! This file used to grade `moe_combine` too. That kernel was retired — the mixture weight now
//! rides the down gemv's epilogue (`MUL_ROUTED_WEIGHT`) — and its arithmetic is graded by
//! `moe_gemv_check.rs`'s combine-equivalence section, which was green before it was deleted.
use modelfold::gpu::*;
use modelfold::simt_nn::moe_topk_bytes;

fn ref_route(
    logits: &[f64],
    bias: &[f64],
    k: usize,
    sigmoid: bool,
    norm: bool,
    scale: f64,
) -> (Vec<u32>, Vec<f64>) {
    let n = logits.len();
    let score: Vec<f64> = if sigmoid {
        logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect()
    } else {
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        ex.iter().map(|e| e / z).collect()
    };
    // selection key: score + bias for sigmoid; the raw logit for softmax (monotone in the score)
    let key: Vec<f64> = (0..n)
        .map(|e| {
            if sigmoid {
                score[e] + bias[e]
            } else {
                logits[e] + bias[e]
            }
        })
        .collect();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| key[b].partial_cmp(&key[a]).unwrap());
    idx.truncate(k);
    let mut w: Vec<f64> = idx.iter().map(|&e| score[e]).collect();
    if norm || sigmoid {
        let s: f64 = w.iter().sum();
        if s > 0.0 {
            for v in &mut w {
                *v /= s;
            }
        }
    }
    for v in &mut w {
        *v *= scale;
    }
    (idx.iter().map(|&e| e as u32).collect(), w)
}

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(m) => {
            println!("SKIP: {m}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let mut worst = 0f64;
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };

    for (n_exp, n_used, sigmoid, norm, scale, use_bias) in [
        (128u32, 8u32, false, true, 1.0f32, false), // Qwen3-30B-A3B
        (256, 8, false, true, 1.0, false),          // Qwen3.6-35B-A3B
        (8, 2, false, false, 1.0, false),           // softmax WITHOUT renorm — dropped mass kept
        (64, 6, true, false, 2.5, true),            // DeepSeek shape: sigmoid + bias + scale
        (32, 4, true, true, 1.0, true),
    ] {
        let logits: Vec<f32> = (0..n_exp)
            .map(|_| (rnd() % 2000) as f32 / 200.0 - 5.0)
            .collect();
        let bias: Vec<f32> = (0..n_exp)
            .map(|_| {
                if use_bias {
                    (rnd() % 400) as f32 / 200.0 - 1.0
                } else {
                    0.0
                }
            })
            .collect();

        let bl = gpu.upload(&logits);
        let bb = gpu.upload(&bias);
        let (bsel, bselp) = gpu.host_read_buffer(n_used as usize * 4);
        let (bswt, bswtp) = gpu.host_read_buffer(n_used as usize * 4);
        let spv = moe_topk_bytes(n_exp, n_used, sigmoid, norm, scale);
        let pipe = gpu.pipeline(&spv, 4);
        let ds = gpu.bind(&pipe, &[&bl, &bsel, &bswt, &bb]);
        gpu.run(&[Dispatch {
            pipe,
            dset: ds,
            groups: (1, 1),
        }]);

        let gsel = unsafe { std::slice::from_raw_parts(bselp.cast::<u32>(), n_used as usize) };
        let gswt = unsafe { std::slice::from_raw_parts(bswtp.cast::<f32>(), n_used as usize) };
        let lf: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
        let bf: Vec<f64> = bias.iter().map(|&v| v as f64).collect();
        let (wsel, wswt) = ref_route(&lf, &bf, n_used as usize, sigmoid, norm, scale as f64);

        assert_eq!(
            gsel,
            &wsel[..],
            "expert SELECTION differs (n_exp {n_exp}, sigmoid {sigmoid})"
        );
        let scl = wswt.iter().fold(1e-12, |a: f64, v| a.max(v.abs()));
        let err = gswt
            .iter()
            .zip(&wswt)
            .fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()))
            / scl;
        worst = worst.max(err);
        println!(
            "topk n{n_exp} k{n_used} {} norm{} scale{scale} bias{}: sel ok, weight rel err {err:.3e}  {}",
            if sigmoid { "sigmoid" } else { "softmax" }, norm as u8, use_bias as u8,
            if err < 1e-5 { "ok" } else { "MISMATCH" }
        );
        assert!(err < 1e-5);
    }

    println!("\nworst relative error {worst:.3e}\nMOE_ROUTE_CHECK ok");
}
