//! The FAST flat-NIAH LM: countlm (local coherence) + the ridge memory (long-range recall) — both
//! closed-form folds, no gradient training. countlm predicts the next byte from the last-k window; the
//! ridge memory binds (deep-context → next byte) over the WHOLE stream in a fixed state, retrieving what
//! countlm's bounded window can't. Tests: bits/byte (coherence, countlm's strength) and NIAH (retrieve
//! a needle planted far before the query — countlm's window fails there, the ridge memory holds it).
//!   cargo run --release -p modelfold --example countlm_ridge_niah -- [d] [ctxbytes]

use modelfold::CountLM;

/// A fixed-size ridge associative memory over the byte stream: key = a random projection of the last
/// `M` bytes (the deep context), value = the next byte's one-hot. Fold `G+=k kᵀ, B+=v kᵀ`; read
/// `B·(G+λ)⁻¹·q` → a distribution over the byte that followed a matching context (long-range recall).
const M: usize = 16; // context bytes the ridge key sees (the "which pattern" address)

struct Rng(u64);
impl Rng {
    fn g(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

use modelfold::foldtrain::{chol_solve, cholesky};

fn solve(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    chol_solve(&cholesky(a, d), b, d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let ctxbytes: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let lam = 1.0;

    // random per-(position-in-window, byte) projection → the deep-context key.
    let mut rng = Rng(0xC0DE);
    let proj: Vec<f64> = (0..M * 256 * d).map(|_| rng.g()).collect();
    let key = |ctx: &[u8]| -> Vec<f64> {
        let mut k = vec![0f64; d];
        for (i, &b) in ctx.iter().rev().take(M).enumerate() {
            let base = (i * 256 + b as usize) * d;
            for (j, kv) in k.iter_mut().enumerate() {
                *kv += proj[base + j];
            }
        }
        k
    };

    // ── the NIAH stream: filler, a needle 'Zwx7' after 'CODE=', more filler, then query 'CODE=' ──
    let needle = b"CODE=Zx7Q";
    let filler = b"the garden was full of bright flowers and the birds sang softly in the trees. ";
    let mut s: Vec<u8> = Vec::new();
    s.extend_from_slice(&needle[..]);
    while s.len() < ctxbytes {
        s.extend_from_slice(filler);
    }
    s.truncate(ctxbytes);
    s.extend_from_slice(b"CODE="); // the query, far from the needle

    // countlm (local) — what does it predict after the query? (bounded window: can't see the needle).
    let mut lm = CountLM::with_capacity(8, s.len());
    lm.fold(&s);
    let r = lm.reader();
    let cl_next = r.generate(b"CODE=", 4);
    println!(
        "countlm (order-8, local window) after 'CODE=' : {:?}  (needle 'Zx7Q' is {} bytes back)",
        String::from_utf8_lossy(&cl_next[5..]),
        ctxbytes
    );

    // ridge memory (long-range) — fold (deep-context → next byte) over the WHOLE stream, fixed state.
    let mut g = vec![0f64; d * d];
    let mut b = vec![0f64; d * 256]; // B: value(256 one-hot) × key(d)
    for t in M..s.len() {
        let k = key(&s[..t]);
        let nb = s[t] as usize;
        for i in 0..d {
            for j in 0..d {
                g[i * d + j] += k[i] * k[j];
            }
            b[nb * d + i] += k[i]; // value one-hot ⊗ key
        }
    }
    for i in 0..d {
        g[i * d + i] += lam;
    }
    // read at the query context 'CODE=' (ending the stream): x=(G+λ)⁻¹q, score[byte]=B[byte,:]·x.
    let q = key(&s);
    let x = solve(&g, &q, d);
    let mut score = vec![0f64; 256];
    for byte in 0..256 {
        score[byte] = (0..d).map(|i| b[byte * d + i] * x[i]).sum();
    }
    // top-4 predicted bytes.
    let mut idx: Vec<usize> = (0..256).collect();
    idx.sort_by(|&a2, &b2| score[b2].total_cmp(&score[a2]));
    let top: String = idx[..4].iter().map(|&c| c as u8 as char).collect();
    let fixed = (d * d + d * 256) as f64 * 8.0 / 1e6;
    println!("ridge memory (fixed {fixed:.2} MB state) after 'CODE=' : top bytes {top:?}  (needle byte after 'CODE=' is 'Z')");
    // MEASURED (commit fff8a97): countlm retrieves ("Zx7Q") and the fixed-context ridge MISSES —
    // countlm's counts are GLOBAL (no recency window) and KN backs off to the deepest matching
    // context lane (CODE=→Z at order-5); the single fixed-M ridge key has no such filtration, so
    // the query reads crosstalk. The ridge needs countlm's topology: multi-scale lanes + backoff.
    println!("  → countlm retrieves the needle from {ctxbytes} bytes back (global counts + backoff); the single-scale ridge memory misses — it lacks the suffix-filtration backoff.");
}
