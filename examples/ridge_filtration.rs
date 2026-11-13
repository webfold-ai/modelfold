//! The DIAGNOSIS harness for flat-state recurrence: coherence AND long-range recall, measured.
//!
//! The finding this encodes (commit fff8a97): countlm does byte-NIAH because its counts are GLOBAL
//! and KN *backs off* to the deepest context lane with support — the suffix filtration IS the
//! topology. A single fixed-scale ridge memory misses (crosstalk from the mismatched key scale).
//! So: transplant the filtration onto the ridge — a BANK of fixed-state ridge lanes at scales
//! m ∈ {1..16}, each folding (last-m-bytes key → next byte), read by PEAKINESS-GATED BACKOFF:
//! use the deepest lane whose read is concentrated (top-1 mass ≥ τ — the participation-ratio cut,
//! `SparseAttentionBudget.heavy_count_le_PR`), KN's "has support" made soft. State is FIXED
//! (Σ_m d²+256·d), independent of context length — the flat-VRAM candidate.
//!
//! THE CAPACITY LAW this harness measures: a d-dim ridge lane binds ≲ d near-orthogonal contexts;
//! past that the least-squares read is crosstalk (rank pigeonhole). So d must scale with DISTINCT
//! contexts (not context length!) — run with d=64 (under capacity: fails) and d=512 (over: works)
//! to see the law. First run measured: match-mass gate saturates at 1.0 once the Gram is full-rank
//! (dead signal — replaced by the peakiness gate), and d=64 lanes crosstalk on ~350 distinct
//! contexts (0/8 NIAH). countlm sidesteps capacity by growing sparsely (exact keys, dedup).
//!
//!   cargo run --release -p modelfold --example ridge_filtration -- [d=384] [tau=0.35]

use apeiron::map::hashtrinity::Table;
use modelfold::CountLM;

const SCALES: &[usize] = &[1, 2, 3, 4, 5, 6, 8, 16];

/// Distinct m-byte contexts in a stream, per scale — the capacity demand each lane must resolve
/// (a d-dim lane binds ≲ d of them). m ≤ 8 packs exactly; m = 16 counts via an FNV fold.
fn distinct_contexts(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut seen: Table<(u8, u64), bool> = Table::new();
    for t in 1..bytes.len() {
        for &m in SCALES {
            if t < m {
                continue;
            }
            let ctx = &bytes[t - m..t];
            let packed = if m <= 8 {
                ctx.iter().fold(0u64, |p, &b| (p << 8) | b as u64)
            } else {
                ctx.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                    (h ^ b as u64).wrapping_mul(0x100000001b3)
                })
            };
            seen.mark((m as u8, packed));
        }
    }
    SCALES
        .iter()
        .map(|&m| (m, seen.iter().filter(|(&(om, _), _)| om == m as u8).count()))
        .collect()
}

struct Rng(u64);
impl Rng {
    fn g(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

use modelfold::foldtrain::{chol_solve, cholesky as chol};

/// One fixed-state ridge lane at context scale `m`: fold (proj(last m bytes) → onehot(next)).
struct Lane {
    m: usize,
    d: usize,
    proj: Vec<f64>, // m×256×d random projection
    g: Vec<f64>,    // d×d Gram Σ k kᵀ
    b: Vec<f64>,    // 256×d value⊗key ledger
    lfac: Vec<f64>, // cached Cholesky of G+λI (after freeze)
}

impl Lane {
    fn new(m: usize, d: usize, rng: &mut Rng) -> Lane {
        Lane {
            m,
            d,
            proj: (0..m * 256 * d).map(|_| rng.g()).collect(),
            g: vec![0.0; d * d],
            b: vec![0.0; 256 * d],
            lfac: Vec::new(),
        }
    }
    /// The key: sum of per-(position, byte) random vectors over the last m bytes of ctx.
    fn key(&self, ctx: &[u8]) -> Option<Vec<f64>> {
        if ctx.len() < self.m {
            return None; // not enough context for this scale
        }
        let mut k = vec![0f64; self.d];
        for (i, &byte) in ctx.iter().rev().take(self.m).enumerate() {
            let base = (i * 256 + byte as usize) * self.d;
            for (j, kv) in k.iter_mut().enumerate() {
                *kv += self.proj[base + j];
            }
        }
        Some(k)
    }
    /// Fold the whole stream into this lane (each position: G += kkᵀ, B[next] += k).
    fn fold_stream(&mut self, bytes: &[u8]) {
        let d = self.d;
        for t in 1..bytes.len() {
            let Some(k) = self.key(&bytes[..t]) else {
                continue;
            };
            for i in 0..d {
                let ki = k[i];
                let row = &mut self.g[i * d..i * d + d];
                for (j, gv) in row.iter_mut().enumerate() {
                    *gv += ki * k[j];
                }
                self.b[bytes[t] as usize * d + i] += ki;
            }
        }
    }
    fn freeze(&mut self, lam: f64) {
        let d = self.d;
        let mut a = self.g.clone();
        for i in 0..d {
            a[i * d + i] += lam;
        }
        self.lfac = chol(&a, d);
    }
    /// Read → (normalized next-byte distribution, support mass). The support (pre-normalization
    /// score total) approximates the COUNT of matching training contexts — KN's "how much
    /// evidence" signal, used to discount singleton lanes in the mixing read.
    fn read(&self, ctx: &[u8]) -> Option<([f64; 256], f64)> {
        let q = self.key(ctx)?;
        let x = chol_solve(&self.lfac, &q, self.d);
        let mut sc = [0f64; 256];
        let mut tot = 0.0;
        for (byte, s) in sc.iter_mut().enumerate() {
            *s = (0..self.d)
                .map(|i| self.b[byte * self.d + i] * x[i])
                .sum::<f64>()
                .max(0.0);
            tot += *s;
        }
        if tot <= 1e-12 {
            return None;
        }
        for s in sc.iter_mut() {
            *s /= tot;
        }
        Some((sc, tot))
    }
    fn state_bytes(&self) -> usize {
        (self.g.len() + self.b.len()) * 8
    }
}

/// The filtration: all lanes fold every position; the read backs off to the DEEPEST lane whose
/// read is CONCENTRATED (top-1 mass ≥ τ — the participation-ratio heavy cut as the support gate).
struct Filtration {
    lanes: Vec<Lane>,
    tau: f64,
    /// The `+B` arm (`KFormReadout.bias_arm_is_unigram`): the Laplace-smoothed unigram floor —
    /// without it the readout floors BELOW unigram (the missing log-prior, not a tuning choice).
    floor: [f64; 256],
}

impl Filtration {
    fn new(d: usize, tau: f64, rng: &mut Rng) -> Filtration {
        Filtration {
            lanes: SCALES.iter().map(|&m| Lane::new(m, d, rng)).collect(),
            tau,
            floor: [1.0 / 256.0; 256],
        }
    }
    /// Fold + freeze, lanes in parallel (each lane is independent — the order-free merge).
    fn fold_stream(&mut self, bytes: &[u8], lam: f64) {
        let mut uni = [0u64; 256];
        for &b in bytes {
            uni[b as usize] += 1;
        }
        let denom = (bytes.len() + 256) as f64;
        for (f, &c) in self.floor.iter_mut().zip(&uni) {
            *f = (c + 1) as f64 / denom;
        }
        std::thread::scope(|s| {
            for lane in &mut self.lanes {
                s.spawn(move || {
                    lane.fold_stream(bytes);
                    lane.freeze(lam);
                });
            }
        });
    }
    /// HARD backoff read: deepest lane whose read is peaked ≥ tau; else shallower; else the
    /// shallowest lane that reads at all; else uniform. Returns (chosen scale, distribution).
    fn dist_hard(&self, ctx: &[u8]) -> (usize, [f64; 256]) {
        let mut fallback: Option<(usize, [f64; 256])> = None;
        for lane in self.lanes.iter().rev() {
            if let Some((p, _)) = lane.read(ctx) {
                let pmax = p.iter().cloned().fold(0.0, f64::max);
                if pmax >= self.tau {
                    return (lane.m, p);
                }
                fallback = Some((lane.m, p)); // shallowest non-empty read wins as fallback
            }
        }
        fallback.unwrap_or((0, self.floor))
    }
    /// MIXING read — the soft KN analog of `kn_refine`: start from uniform, refine shallow→deep,
    /// each lane blended with weight γ = peak · support/(support+1). Peaked, well-evidenced deep
    /// lanes dominate (NIAH); singleton/over-capacity lanes are discounted (coherence).
    fn dist_mix(&self, ctx: &[u8]) -> (usize, [f64; 256]) {
        let mut p = self.floor;
        let mut deepest = 0usize;
        for lane in &self.lanes {
            if let Some((pl, support)) = lane.read(ctx) {
                let pmax = pl.iter().cloned().fold(0.0, f64::max);
                let gamma = (pmax * (support / (support + 1.0))).min(0.98);
                if gamma > 0.02 {
                    for (pv, lv) in p.iter_mut().zip(&pl) {
                        *pv = (1.0 - gamma) * *pv + gamma * lv;
                    }
                    deepest = lane.m;
                }
            }
        }
        (deepest, p)
    }
    fn argmax(&self, ctx: &[u8]) -> (usize, u8) {
        let (m, p) = self.dist_mix(ctx);
        (
            m,
            (0..256).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap() as u8,
        )
    }
    fn state_bytes(&self) -> usize {
        self.lanes.iter().map(|l| l.state_bytes()).sum()
    }
}

/// Greedy n-byte continuation via a next-byte closure (feed predictions back).
fn gen(mut ctx: Vec<u8>, n: usize, mut next: impl FnMut(&[u8]) -> u8) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..n {
        let b = next(&ctx);
        out.push(b);
        ctx.push(b);
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(384);
    let tau: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.35);
    let lam = 1.0;

    // ── the NIAH stream: needles "%Q<i>=<code>" planted at spread depths in 32 KB of filler ──
    let fillers: [&[u8]; 4] = [
        b"the garden was full of bright flowers and the birds sang softly in the trees. ",
        b"a cool wind moved over the water while the boats rocked gently at the pier. ",
        b"the old clock in the hall struck nine and the house settled into quiet again. ",
        b"rain fell lightly on the roof as the fire burned low in the small stone hearth. ",
    ];
    let codes: [&[u8]; 8] = [
        b"Zx7Q", b"Wm3K", b"Vp9T", b"Hb2N", b"Jf6R", b"Ls4D", b"Gk8Y", b"Xc5P",
    ];
    let total = 32_000usize;
    let depths = [50usize, 250, 1000, 4000, 8000, 16_000, 24_000, 31_000];
    let mut s: Vec<u8> = Vec::with_capacity(total + 64);
    let mut fi = 0usize;
    while s.len() < total {
        s.extend_from_slice(fillers[fi % 4]);
        fi += 1;
    }
    s.truncate(total);
    // plant needles: needle i sits `depths[i]` bytes before the end of the stream.
    for (i, &dep) in depths.iter().enumerate() {
        let tag = format!("%Q{i}=");
        let pos = total - dep;
        let needle: Vec<u8> = tag.bytes().chain(codes[i].iter().copied()).collect();
        s[pos..pos + needle.len()].copy_from_slice(&needle);
    }

    println!(
        "== NIAH: 8 needles in a {total}-byte stream, retrieval by greedy 4-byte continuation =="
    );
    println!("   d={d} tau={tau}  (capacity law: a d-dim lane binds ≲ d distinct contexts)\n");

    // countlm (order-8, global counts + KN backoff) — the reference retriever.
    let mut lm = CountLM::with_capacity(8, s.len());
    lm.fold(&s);
    let r = lm.reader();
    let lm_mb = lm.signature().1 as f64 * 19.0 / 1e6; // raw ledger bytes (pre-.seed compression)

    let mut rng = Rng(0xC0DE);
    let mut filt = Filtration::new(d, tau, &mut rng);
    filt.fold_stream(&s, lam);
    let deep = filt.lanes.len() - 1; // the single-scale M=16 comparison = the deepest lane alone

    println!(
        "{:<8} {:>6}  {:<11} {:<26} {:<11}",
        "depth", "code", "countlm", "filtration (lanes used)", "M=16 only"
    );
    let mut hits = [0usize; 3];
    for (i, &dep) in depths.iter().enumerate() {
        let tag = format!("%Q{i}=");
        let mut ctx = s.clone();
        ctx.extend_from_slice(tag.as_bytes());

        let cl: Vec<u8> = r.generate(&ctx, 4)[ctx.len()..].to_vec();
        let mut lanes_used = Vec::new();
        let ft = gen(ctx.clone(), 4, |c| {
            let (m, b) = filt.argmax(c);
            lanes_used.push(m);
            b
        });
        let single = gen(ctx.clone(), 4, |c| match filt.lanes[deep].read(c) {
            Some((p, _)) => (0..256).max_by(|&x, &y| p[x].total_cmp(&p[y])).unwrap() as u8,
            None => b'?',
        });
        let ok = |v: &[u8]| v == codes[i];
        hits[0] += ok(&cl) as usize;
        hits[1] += ok(&ft) as usize;
        hits[2] += ok(&single) as usize;
        println!(
            "{:<8} {:>6}  {:<11} {:<26} {:<11}",
            dep,
            String::from_utf8_lossy(codes[i]),
            format!(
                "{:?}{}",
                String::from_utf8_lossy(&cl),
                if ok(&cl) { " ✓" } else { " ✗" }
            ),
            format!(
                "{:?}{} m={:?}",
                String::from_utf8_lossy(&ft),
                if ok(&ft) { " ✓" } else { " ✗" },
                lanes_used
            ),
            format!(
                "{:?}{}",
                String::from_utf8_lossy(&single),
                if ok(&single) { " ✓" } else { " ✗" }
            ),
        );
    }
    println!(
        "\nNIAH: countlm {}/8 · filtration {}/8 · single-scale {}/8   (state: countlm {:.2} MB grows; filtration {:.2} MB FIXED)",
        hits[0], hits[1], hits[2], lm_mb, filt.state_bytes() as f64 / 1e6
    );

    // ── coherence: real prose, held-out top-1 % and bits/byte ──
    println!("\n== coherence: prose8.txt, fold 40 KB, eval 2 KB held-out ==\n");
    let prose =
        std::fs::read("/home/socol/Workspace/fold/hashtrinity/prose8.txt").expect("prose8.txt");
    let (fit, eval) = (&prose[..40_000], &prose[40_000..42_000]);

    let mut lm2 = CountLM::with_capacity(8, fit.len());
    lm2.fold(fit);
    let r2 = lm2.reader();
    let mut rng2 = Rng(0xBEEF);
    let mut filt2 = Filtration::new(d, tau, &mut rng2);
    filt2.fold_stream(fit, lam);

    let (mut top1, mut bits) = ([0usize; 3], [0f64; 3]);
    let mut lane_hist = vec![0usize; SCALES.len() + 1];
    let mut n = 0usize;
    for i in 1..eval.len() {
        let ctx_full: Vec<u8> = fit[fit.len().saturating_sub(16)..]
            .iter()
            .chain(&eval[..i])
            .copied()
            .collect();
        let tgt = eval[i] as usize;
        // countlm
        let pc = r2.dist(&ctx_full[ctx_full.len().saturating_sub(8)..]);
        let sc: f64 = pc.iter().sum::<f64>().max(1e-30);
        if (0..256).max_by(|&x, &y| pc[x].total_cmp(&pc[y])).unwrap() == tgt {
            top1[0] += 1;
        }
        bits[0] += -((pc[tgt] / sc).max(1e-12)).log2();
        // filtration, both readers
        let (_, ph) = filt2.dist_hard(&ctx_full);
        if (0..256).max_by(|&x, &y| ph[x].total_cmp(&ph[y])).unwrap() == tgt {
            top1[1] += 1;
        }
        bits[1] += -ph[tgt].max(1e-12).log2();
        let (m, pf) = filt2.dist_mix(&ctx_full);
        if (0..256).max_by(|&x, &y| pf[x].total_cmp(&pf[y])).unwrap() == tgt {
            top1[2] += 1;
        }
        bits[2] += -pf[tgt].max(1e-12).log2();
        let li = SCALES
            .iter()
            .position(|&sm| sm == m)
            .map(|p| p + 1)
            .unwrap_or(0);
        lane_hist[li] += 1;
        n += 1;
    }
    println!(
        "countlm         : top-1 {:.1}%  {:.3} bits/B   state {:.2} MB (grows with distinct n-grams)",
        100.0 * top1[0] as f64 / n as f64,
        bits[0] / n as f64,
        lm2.signature().1 as f64 * 19.0 / 1e6
    );
    println!(
        "filtration hard : top-1 {:.1}%  {:.3} bits/B   state {:.2} MB (FIXED)",
        100.0 * top1[1] as f64 / n as f64,
        bits[1] / n as f64,
        filt2.state_bytes() as f64 / 1e6
    );
    println!(
        "filtration mix  : top-1 {:.1}%  {:.3} bits/B   (same state — KN-style confidence blend)",
        100.0 * top1[2] as f64 / n as f64,
        bits[2] / n as f64
    );
    print!("  mix deepest-lane histogram (0=floor): ");
    for (li, c) in lane_hist.iter().enumerate() {
        if *c > 0 {
            let name = if li == 0 {
                "floor".to_string()
            } else {
                format!("m{}", SCALES[li - 1])
            };
            print!("{name}:{:.0}% ", 100.0 * *c as f64 / n as f64);
        }
    }
    println!();

    // ── the capacity law, made visible: distinct contexts per scale vs the lane dimension d ──
    println!(
        "\n== capacity: distinct m-byte contexts vs lane dimension d={d} (lane binds ≲ d) ==\n"
    );
    let (dn, dp) = (distinct_contexts(&s), distinct_contexts(fit));
    print!("  NIAH stream : ");
    for (m, c) in &dn {
        print!("m{m}:{c}{} ", if *c > d { " OVER" } else { "" });
    }
    print!("\n  prose 40 KB : ");
    for (m, c) in &dp {
        print!("m{m}:{c}{} ", if *c > d { " OVER" } else { "" });
    }
    println!(
        "\n\n  → coherence on real prose demands d ≳ distinct deep-contexts (tens of thousands);"
    );
    println!("    the fixed-d lane resolves ≲ d of them — state must scale with CONTENT novelty,");
    println!("    not context length. countlm's growing table IS that scaling, made sparse+exact.");
}
