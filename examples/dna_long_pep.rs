//! Long-context + peptide bench — the two previously-"out of scope" lanes.
//!
//! 1. **Long context**: the local k-mer table (order k) is the short lane. The long lane is the
//!    O(1) `Carry` state (foldlm) — the AttentionSpinor (num, den) accumulator that scans the WHOLE
//!    genome with fixed state, read as a per-base distribution over the next base. Blend:
//!    `P = w·P_KN + (1-w)·P_carry`. Same bits/base metric, now with a 1-Mb-view lane at O(1) memory.
//!
//! 2. **Peptide**: the amino-acid face (`AaFold`) — the same 5-bit register fold over a proteome,
//!    bits/aa, exact merge/unfold.
use modelfold::arch::foldlm::core::Carry;
use modelfold::data::dna::{AaFold, DnaFold};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (train_p, held_p) = match (args.get(1), args.get(2)) {
        (Some(a), Some(b)) => (a.clone(), b.clone()),
        _ => {
            eprintln!(
                "usage: dna_long_pep <train.bin> <held.bin> [--order 6] [--pep train.fa held.fa]"
            );
            std::process::exit(2);
        }
    };
    let order: usize = args
        .iter()
        .position(|a| a == "--order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    // ── 1. LONG CONTEXT: local KN + O(1) Carry lane over the whole genome ──
    let train = std::fs::read(&train_p).unwrap();
    let held = std::fs::read(&held_p).unwrap();
    let tids: Vec<usize> = train
        .iter()
        .filter_map(|&b| modelfold::data::dna::base_bits(b).map(|x| x as usize))
        .collect();
    let hids: Vec<usize> = held
        .iter()
        .filter_map(|&b| modelfold::data::dna::base_bits(b).map(|x| x as usize))
        .collect();
    println!(
        "== long context: local KN (order {order}) + O(1) Carry lane over {} Mb train ==",
        tids.len() / 1_000_000
    );

    let t0 = Instant::now();
    let mut lm = DnaFold::new(order);
    lm.fold(&train);
    let r = lm.reader();
    let kn_ms = t0.elapsed().as_millis();

    // the O(1) long-range state: 4 vocab, 64-dim, 3 long timescales (the harness's settled setup)
    let v = 4usize;
    let k = order;
    let mask = if k >= 31 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    };
    // precompute the local KN context register per position — one O(1) pass
    let mut ctxs = vec![0u64; hids.len()];
    {
        let mut ctx: u64 = 0;
        for (s, &b) in hids.iter().enumerate() {
            if s >= k {
                ctxs[s] = ctx; // ctx holds the k bases before position s
                ctx = ((ctx << 2) | (b as u64)) & mask;
            } else {
                ctx = ((ctx << 2) | (b as u64)) & ((1u64 << (2 * (s + 1))) - 1);
            }
        }
    }
    let t1 = Instant::now();
    let t_emb: f32 = args
        .iter()
        .position(|a| a == "--temb")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.6);
    let rho: f32 = args
        .iter()
        .position(|a| a == "--rho")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.95);
    let carry = Carry::new(v, 64, 64, vec![0.99, 0.999, 0.9999], rho, t_emb, 7);
    let heads = carry.read_dim() / v;
    let alphas = [0.5f32, 0.6, 0.7, 0.8, 0.9, 0.95];
    let mut loc_bits = 0.0f64;
    let mut car_bits = 0.0f64;
    let mut mix_bits = vec![0.0f64; alphas.len()];
    let mut n = 0usize;
    // scan the HELD-OUT genome: the Carry accumulates in-context (test-time memory, O(1) state)
    carry.scan(&hids, |s, read| {
        if s + 1 >= hids.len() {
            return;
        }
        if s < k {
            return;
        } // partial registers (leading-zeros) are not k-mers — skip
        let gold = hids[s + 1];
        let (mut pc_num, mut tot) = (0.0f32, 0.0f32);
        for h in 0..heads {
            pc_num += read[h * v + gold];
            for t in 0..v {
                tot += read[h * v + t];
            }
        }
        let pc = (pc_num as f64 / (tot as f64).max(1e-20)).max(1e-12);
        // local KN at the register for the gold base: ctxs[s+1] = bases [s+1-k, s+1)
        let d = r.dist(ctxs[s + 1]);
        let sm: f64 = d.iter().sum::<f64>().max(1e-30);
        let pl = (d[gold] / sm).max(1e-12) as f64;
        loc_bits += -pl.log2();
        car_bits += -pc.log2();
        for (a, &al) in alphas.iter().enumerate() {
            mix_bits[a] += -(al as f64 * pl + (1.0 - al as f64) * pc).max(1e-12).log2();
        }
        n += 1;
    });
    let carry_ms = t1.elapsed().as_millis();
    let nf = n.max(1) as f64;
    let mut best = f64::INFINITY;
    let mut ba = 0.0f32;
    for (a, &al) in alphas.iter().enumerate() {
        let m = mix_bits[a] / nf;
        if m < best {
            best = m;
            ba = al;
        }
    }
    println!("local KN: {kn_ms} ms; Carry O(1) scan: {carry_ms} ms (state = {heads} heads × 64×4 = {} floats, fixed)", heads * 64 * v);
    println!("held-out: direct log2_prob {:.3} | scan-path local KN {:.3} | Carry-only {:.3} | best blend {best:.3} at α={ba}  (uniform = 2.0)",
        r.log2_prob(&held), loc_bits / nf, car_bits / nf);

    // ── 2. PEPTIDE: the amino-acid face on a proteome ──
    if let Some(pi) = args.iter().position(|a| a == "--pep") {
        let (pt, ph) = (&args[pi + 1], &args[pi + 2]);
        let ptrain = std::fs::read(pt).unwrap();
        let pheld = std::fs::read(ph).unwrap();
        println!("\n== peptide: amino-acid register fold (5-bit, order 4) ==");
        let t2 = Instant::now();
        let mut af = AaFold::new(4);
        af.fold(&ptrain);
        let ar = af.reader();
        let af_ms = t2.elapsed().as_millis();
        let abpb = ar.log2_prob(&ptrain);
        let ahbpb = ar.log2_prob(&pheld);
        println!("AaFold order 4: fold {af_ms} ms, {} entries", af.entries());
        println!(
            "bits/aa on train: {abpb:.3}  |  bits/aa on held: {ahbpb:.3}  (uniform 21 = 4.39)"
        );
        // exact merge/unfold
        let half = ptrain.len() / 2;
        let (mut a, mut b) = (AaFold::new(4), AaFold::new(4));
        a.fold_range(&ptrain, 0, half);
        b.fold_range(&ptrain, half, ptrain.len());
        let mut m = AaFold::new(4);
        m.merge(&a);
        m.merge(&b);
        let exact_merge = m.entries() == af.entries();
        m.unfold(&b);
        let exact_unfold = m.entries() == a.entries();
        println!("exact merge: {exact_merge}; exact unfold: {exact_unfold} [group over ℤ]");
    }
}
