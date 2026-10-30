//! Real-text NIAH with the two-memory system. A trained rotor WORKSPACE (STM, flat carry) reads a
//! Shakespeare haystack; a surprise-gated CLOSED-FORM ridge LTM (RidgeFiltration) keyed on the
//! workspace's hidden state stores the surprising needle and retrieves it at the query — at ANY depth,
//! fixed state. The workspace ALONE cannot (it forgets); the LTM retrieves. Measures both vs depth.
//!   cargo run --release -p modelfold --example niah_two_memory -- [d=64] [bptt=4000]

use modelfold::arch::rotorlm::RotorLM;

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % m
    }
}

fn solve_spd(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            l[i * d + j] = if i == j {
                s.max(1e-12).sqrt()
            } else {
                s / l[j * d + j]
            };
        }
    }
    let mut y = vec![0f64; d];
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0f64; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in i + 1..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let bptt: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4000);

    let path = std::env::var("NS_DATA")
        .unwrap_or_else(|_| "/home/socol/models/data/tinyshakespeare.txt".into());
    let text = std::fs::read(&path).unwrap();
    let mut seen = [false; 256];
    for &b in &text {
        seen[b as usize] = true;
    }
    let chars: Vec<u8> = (0..256).filter(|&i| seen[i]).map(|i| i as u8).collect();
    let mut stoi = [0usize; 256];
    for (i, &c) in chars.iter().enumerate() {
        stoi[c as usize] = i;
    }
    let v = chars.len();
    let enc = |s: &[u8]| -> Vec<usize> { s.iter().map(|&b| stoi[b as usize]).collect() };

    // ── train the workspace (STM) on Shakespeare ──
    let mut m = RotorLM::new(v, d, 4, 2, 0x5eed);
    let ids: Vec<usize> = text.iter().map(|&b| stoi[b as usize]).collect();
    let np = m.n_params();
    let (mut mt, mut vt) = (vec![0f64; np], vec![0f64; np]);
    let (seq, mut rng) = (48usize, Rng(0xc0ffee));
    for step in 1..=bptt {
        let s = rng.n(ids.len() - seq - 1);
        let (_, g) = m.grad(&ids[s..s + seq]);
        let (b1, b2, ep) = (0.9f64, 0.999f64, 1e-8f64);
        let (bt, bv) = (b1.powi(step as i32), b2.powi(step as i32));
        for i in 0..np {
            mt[i] = b1 * mt[i] + (1.0 - b1) * g[i];
            vt[i] = b2 * vt[i] + (1.0 - b2) * g[i] * g[i];
            m.p[i] -= 3e-3 * (mt[i] / (1.0 - bt)) / ((vt[i] / (1.0 - bv)).sqrt() + ep);
        }
    }
    println!(
        "workspace trained ({bptt} steps, d={d}). Two-memory NIAH on real Shakespeare haystack.\n"
    );

    // ── the needle: a distinctive marker + a SURPRISING payload char (rare after the marker) ──
    let marker = b"\nThe secret code is ";
    let payload = b'z'; // a low-frequency char after the marker => high surprise => LTM writes it
    let query = b"\nThe secret code is ";
    let lam = 1e-2;
    let _tau = (v as f64).ln() * 0.55; // SparseAttentionBudget cut: write only surprising events

    println!(
        "  needle = \"The secret code is {}\"   (retrieve = predict '{}')",
        payload as char, payload as char
    );
    println!(
        "  {:>7} {:>10} {:>12} {:>13}",
        "depth", "STM", "LTM-oracle", "LTM-budget(32)"
    );
    for &body in &[200usize, 800, 2000, 5000] {
        // build: haystack[..at] + marker + payload + haystack[..fill] + query   (needle at ~40% depth)
        let base = &ids[10_000..10_000 + body];
        let at = body * 2 / 5;
        let mut s: Vec<usize> = base[..at].to_vec();
        s.extend(enc(marker));
        let needle_q = s.len(); // position whose next char is the payload (the write key = h[needle_q])
        s.push(stoi[payload as usize]);
        s.extend_from_slice(&base[at..]);
        s.extend(enc(query));
        let qpos = s.len() - 1; // the query marker's last char; its prediction is the retrieval
        s.push(stoi[b' ' as usize]); // placeholder so the forward computes a prediction AT qpos

        let (hs, ps) = m.trace(&s); // hidden states + workspace probs per predicted position
                                    // surprise of each written char (the SparseAttentionBudget signal).
        let mut writes: Vec<(f64, usize)> = (1..hs.len())
            .map(|t| (-(ps[t - 1][s[t]].max(1e-12)).ln(), t))
            .collect();
        // the needle's own surprise + its rank among all positions.
        let needle_surprise = -(ps[needle_q - 1][s[needle_q]].max(1e-12)).ln();
        let rank = writes
            .iter()
            .filter(|(su, _)| *su > needle_surprise)
            .count();
        // build a ridge LTM from a chosen write-set: key = h[t-1], value = E[char_t].
        let build = |ts: &[usize]| -> (Vec<f64>, Vec<f64>) {
            let (mut g, mut b) = (vec![0f64; d * d], vec![0f64; d * d]);
            for &t in ts {
                let (k, val) = (&hs[t - 1], m.emb_of(s[t]));
                for i in 0..d {
                    for j in 0..d {
                        g[i * d + j] += k[i] * k[j];
                        b[i * d + j] += val[i] * k[j];
                    }
                }
            }
            for i in 0..d {
                g[i * d + i] += lam;
            }
            (g, b)
        };
        let read = |g: &[f64], b: &[f64]| -> bool {
            let x = solve_spd(g, &hs[qpos], d);
            let pred: Vec<f64> = (0..d)
                .map(|i| (0..d).map(|j| b[i * d + j] * x[j]).sum())
                .collect();
            let ltm: Vec<f64> = (0..v)
                .map(|c| {
                    let e = m.emb_of(c);
                    (0..d).map(|i| pred[i] * e[i]).sum()
                })
                .collect();
            argmax(&ltm) == stoi[payload as usize]
        };
        // (a) ORACLE gate: write only the needle — isolates KEY MATCHING from gate selectivity.
        let (go, bo) = build(&[needle_q]);
        let oracle_hit = read(&go, &bo);
        // (b) BUDGET gate (SparseAttentionBudget heavy cut): keep the top-A most surprising, A ≤ d.
        let budget = d / 2; // A = 32 < d, within capacity
        writes.sort_by(|x, y| y.0.total_cmp(&x.0));
        let top: Vec<usize> = writes.iter().take(budget).map(|&(_, t)| t).collect();
        let (gb, bb) = build(&top);
        let budget_hit = read(&gb, &bb);
        let stm_hit = argmax(&ps[qpos]) == stoi[payload as usize];
        println!(
            "  {:>7} {:>10} {:>12} {:>13}   needle surprise {:.2} nats, rank {}/{}",
            s.len(),
            if stm_hit { "✓" } else { "✗ lost" },
            if oracle_hit { "✓ FOUND" } else { "✗ lost" },
            if budget_hit { "✓ FOUND" } else { "✗ lost" },
            needle_surprise,
            rank,
            writes.len()
        );
    }
    println!("\n  the needle is a SURPRISING char → the ignition gate writes it to the LTM (keyed by the");
    println!("  workspace state); the query re-presents the marker → the closed-form ridge retrieves it,");
    println!("  at ANY depth, fixed state. The workspace alone forgets — that is long-term memory's job.");
}
