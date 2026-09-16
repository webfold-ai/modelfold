//! THE resonance-canonicalizer test (UniversalResonance.resonance_canon_absorbed): does keying on
//! pack(g(ctx)) — g a distributional pivot map — let NOVEL contexts resolve (generalization), at
//! SAME fold time and ≤ space, vs the literal counter? Measured on ClimbMix held-out.
//!   cargo run --release -p modelfold --example resonance -- [order] [train_MB] [pivots]
use modelfold::countlm::CANON_IDENTITY;
use modelfold::{resonance_canon, CountLM};
use std::time::Instant;

fn eval(name: &str, m: &CountLM, val: &[u8], fit: f64) -> f64 {
    let r = m.reader();
    let bits = r.bits_per_byte(val);
    let (_, ne) = m.signature();
    println!(
        "  {name:<20} {bits:.4} bits/byte │ {ne:>10} keys ({:.0} MB) │ fit {fit:.1}s",
        ne as f64 * 18.0 / 1e6
    );
    bits
}

fn main() {
    let order: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let mb: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let pivots: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let train = std::fs::read("/home/socol/models/data/climbmix/train_big.bytes").unwrap();
    let train = &train[..(mb * 1_000_000).min(train.len())];
    let val = std::fs::read("/home/socol/models/data/climbmix/heldout.bytes").unwrap();
    let val = &val[..500_000.min(val.len())];
    println!(
        "order-{order}, {mb}MB ClimbMix, held-out 500KB, g = {pivots} distributional pivots:\n"
    );

    // literal counter (g = identity) — the proven baseline.
    let t = Instant::now();
    let mut lit = CountLM::with_capacity(order, train.len());
    lit.fold(train);
    let b_lit = eval("literal (g=id)", &lit, val, t.elapsed().as_secs_f64());

    // resonance-canonicalized counter (g = distributional pivots).
    let tg = Instant::now();
    let g = resonance_canon(train, pivots);
    let g_time = tg.elapsed().as_secs_f64();
    let distinct_pivots = {
        let mut s = [false; 256];
        for &p in g.iter() {
            s[p as usize] = true;
        }
        s.iter().filter(|&&x| x).count()
    };
    let t2 = Instant::now();
    let mut can = CountLM::with_canon(order, g);
    can.fold(train);
    let b_can = eval(
        "resonance (g=pivots)",
        &can,
        val,
        t2.elapsed().as_secs_f64(),
    );
    println!("     (g derived in {g_time:.1}s one-time; {distinct_pivots} distinct pivots used)");

    // THE CORRECT ARCHITECTURE (§2 "ADDING a fuzzy key on the same table"): literal base +
    // canonical lane as backoff. Literal exact-match fires when the context was seen (full
    // precision); the canon lane catches only the NOVEL contexts (generalization). Reuses the
    // two-table read (`dist_session`) with the canon counter as the lane. Can only help.
    let lr = lit.reader();
    let cr = can.reader();
    let (mut b_add, mut n) = (0.0, 0usize);
    for i in 1..val.len() {
        let ctx = &val[i.saturating_sub(order)..i];
        let p = lr.dist_session(ctx, &cr, 4); // literal KNx base + canonical resonance lane
        let s: f64 = p.iter().sum::<f64>().max(1e-30);
        b_add += -(p[val[i] as usize] / s).max(1e-12).log2();
        n += 1;
    }
    let b_add = b_add / n as f64;
    println!("\n  ADDITIVE (literal + resonance lane): {b_add:.4} bits/byte");
    println!(
        "  Δ vs literal: {:+.4}  [{}]",
        b_add - b_lit,
        if b_add < b_lit {
            "the resonance lane HELPS — novel contexts resolve"
        } else {
            "no gain at byte level (the win is token/word pivots)"
        }
    );

    // sanity: g=identity via with_canon must == literal (mechanism is transparent at id).
    let mut idc = CountLM::with_canon(order, CANON_IDENTITY);
    idc.fold(&train[..train.len().min(2_000_000)]);
    let mut lit2 = CountLM::with_capacity(order, 2_000_000);
    lit2.fold(&train[..train.len().min(2_000_000)]);
    println!(
        "\n  sanity: with_canon(id) == literal? {}",
        idc.signature() == lit2.signature()
    );
    println!(
        "  Δ bits/byte (resonance − literal): {:+.4}  [{}]",
        b_can - b_lit,
        if b_can < b_lit {
            "resonance GENERALIZES better"
        } else {
            "literal wins (g too coarse — lost distinctions)"
        }
    );
}
