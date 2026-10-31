//! `ocr_evolve` — the Evolver applied to the DeepSeek-OCR DeepEncoder, CountLM-native.
//!
//! DeepSeek-OCR's headline result is a **trade-off curve**: vision-token compression ratio against
//! decoding precision (~97% at 10×, falling away past it). The curve is swept and a point is picked.
//! "Unlimited OCR" pushes the same curve further out. Either way the compression ratio is a chosen
//! hyperparameter, and the two axes are reported separately because there is no common unit.
//!
//! Under the free energy there IS a common unit, because the vision tokens are part of the code:
//!
//! ```text
//!     F = bits(table) + [ bits(vision stream) + bits(mask | vision, table) ]
//!         └─ model ──┘   └─ optical compression ┘ └───── precision ──────┘
//!                        └──────── the held-out page's code length ───────┘
//! ```
//!
//! A coarser patch spends fewer bits on vision and more on the residual; a finer patch the reverse.
//! **The compression ratio is not tuned — it is the argmin**, and the Evolver finds it. That is the
//! whole point of scoring in bits: two axes DeepSeek must plot against each other become one number.
//!
//! The stack is `examples/sam_countlm.rs`'s — SAM/ViT patch tokens on the trinity alphabet, folded
//! into `TokenCountLM`, decoded by table lookup at O(1) per token, zero parameters. What is new
//! here is that its knobs (`patch`, `order`, the ternary thresholds) are a genome under
//! `modelfold::train::evolve::Layer`, not flags a human sweeps.
//!
//! Speed is the key disqualifier, so it is in `ok`, never in `F`: the static decode cost
//! (tokens/page × order, read off the genome before anything runs) must stay under budget. A
//! candidate with a better `F` is still thrown out for being slower, printed as `GATED`. From the
//! default seed the walk moves toward *cheaper* genomes, so the gate rarely fires; start coarse
//! with a tight budget to watch it bite:
//!
//!   cargo run --release --example ocr_evolve -- [--images 200] [--budget 8000] [--seed-patch 4]
//!   cargo run --release --example ocr_evolve -- --seed-patch 6 --budget 300     # gate fires

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::train::evolve::{run_layer, Layer};
use modelfold::TokenCountLM;

const W: usize = 224;
const H: usize = 224;

/// The trinity alphabet: -1 background, 0 boundary, +1 foreground.
const NEG: u32 = 0;
const ZERO: u32 = 1;
const POS: u32 = 2;

/// log2(3) in millibits — one ternary vision token's code length.
const TERNARY_MILLIBITS: i64 = 1585;
/// A `TokenCountLM` entry is a packed u64 key plus an i64 count.
const ENTRY_BITS: i64 = 128;

/// The FIXED reference resolution the answer is scored at, for every genome. MDL only compares
/// models of the SAME data — if the mask were scored at each genome's own patch size, a coarse
/// genome would win merely by being asked less (49 tokens is cheaper to code than 196 whatever the
/// model does). Scoring every candidate's upsampled prediction against one reference grid is what
/// makes the compression/precision trade-off real, and it is what DeepSeek's precision axis does.
const REF_PATCH: usize = 4;

/// The patch ladder — divisors of 224, so the grid is never ragged.
const PATCHES: [usize; 8] = [4, 7, 8, 14, 16, 28, 32, 56];

// ── The genome: the DeepEncoder's shape ─────────────────────────────────────

/// The evolved candidate. Integer thresholds (×1000) so the genome is exact — the accept test must
/// not depend on float rounding, the same discipline as `song/lean/Song/proof/Float3.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Encoder {
    /// Index into [`PATCHES`] — the optical compression knob (pixels per vision token = patch²).
    pi: usize,
    /// `TokenCountLM` context order.
    order: usize,
    /// Ternary low threshold, ×1000 (below → background).
    lo: u32,
    /// Ternary high threshold, ×1000 (above → foreground).
    hi: u32,
}

impl Encoder {
    fn patch(&self) -> usize {
        PATCHES[self.pi]
    }
    fn grid(&self) -> usize {
        W / self.patch()
    }
    fn tokens_per_page(&self) -> usize {
        self.grid() * (H / self.patch())
    }
    /// The STATIC decode cost — read off the genome, before a single token is folded.
    fn static_cost(&self) -> usize {
        self.tokens_per_page() * self.order
    }
}

// ── The pipeline (parameterised by the genome) ──────────────────────────────

fn ternary(v: f64, lo: u32, hi: u32) -> u32 {
    let m = (v * 1000.0) as u32;
    if m < lo {
        NEG
    } else if m > hi {
        POS
    } else {
        ZERO
    }
}

fn patch_tokens(gray: &[f64], patch: usize, lo: u32, hi: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity((W / patch) * (H / patch));
    for py in (0..H).step_by(patch) {
        for px in (0..W).step_by(patch) {
            let (mut sum, mut n) = (0.0, 0usize);
            for y in py..(py + patch).min(H) {
                for x in px..(px + patch).min(W) {
                    sum += gray[y * W + x];
                    n += 1;
                }
            }
            out.push(ternary(sum / n.max(1) as f64, lo, hi));
        }
    }
    out
}

fn mask_tokens(mask: &[f64], patch: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity((W / patch) * (H / patch));
    for py in (0..H).step_by(patch) {
        for px in (0..W).step_by(patch) {
            let (mut fg, mut bg) = (0usize, 0usize);
            for y in py..(py + patch).min(H) {
                for x in px..(px + patch).min(W) {
                    if mask[y * W + x] > 0.5 {
                        fg += 1
                    } else {
                        bg += 1
                    }
                }
            }
            let frac = fg as f64 / (fg + bg).max(1) as f64;
            out.push(if frac > 0.8 {
                POS
            } else if frac < 0.2 {
                NEG
            } else {
                ZERO
            });
        }
    }
    out
}

fn prompt_tokens(b: (f64, f64, f64, f64), patch: usize) -> Vec<u32> {
    let grid = (W / patch) as u32;
    let q = |v: f64| ((v / patch as f64) as u32).min(grid - 1);
    vec![q(b.0), q(b.1), q(b.2), q(b.3)]
}

/// The same deterministic image generator as `examples/sam_countlm.rs`.
fn gen_image(seed: u64) -> (Vec<f64>, Vec<f64>, (f64, f64, f64, f64)) {
    let (mut img, mut mask) = (vec![0.0f64; W * H], vec![0.0f64; W * H]);
    let s = seed;
    let shape = s % 2;
    let cx = (W / 4 + (s as usize % (W / 2))) as f64;
    let cy = (H / 4 + (s as usize % (H / 2))) as f64;
    let r = (20 + (s % 30) as usize) as f64;
    let bbox = if shape == 0 {
        (cx - r, cy - r, cx + r, cy + r)
    } else {
        (cx - r, cy - r / 2.0, cx + r, cy + r / 2.0)
    };
    for y in 0..H {
        for x in 0..W {
            let (dx, dy) = (x as f64 - cx, y as f64 - cy);
            let inside = if shape == 0 {
                dx * dx + dy * dy <= r * r
            } else {
                x as f64 >= bbox.0 && x as f64 <= bbox.2 && y as f64 >= bbox.1 && y as f64 <= bbox.3
            };
            img[y * W + x] = if inside { 0.9 } else { 0.1 };
            mask[y * W + x] = if inside { 1.0 } else { 0.0 };
        }
    }
    (img, mask, bbox)
}

// ── The measurement: one free energy, three terms ───────────────────────────

/// What a candidate scored, kept split for the report even though only `f()` drives the loop.
#[derive(Clone, Copy, Debug)]
struct Measured {
    bits_table: i64,
    bits_vision: i64,
    bits_resid: i64,
    entries: usize,
    acc: f64,
    ref_cells: usize,
    ref_errs: usize,
}

impl Measured {
    /// `F = bits(M) + bits(D | M)` in millibits — the model plus the held-out pages' code length.
    fn f(&self) -> i64 {
        self.bits_table + self.bits_vision + self.bits_resid
    }
}

fn measure(e: &Encoder, n_img: usize, entry_bits: i64) -> Measured {
    let (patch, order) = (e.patch(), e.order);
    let tpp = e.tokens_per_page();
    let vocab = 3 + e.grid();
    let n_train = n_img * 3 / 4;

    let mut tlm = TokenCountLM::with_capacity(order, vocab, n_train * (2 * tpp + 4));
    let mut held: Vec<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::new();

    for i in 0..n_img {
        let (img, mask, bbox) = gen_image(i as u64);
        let vis = patch_tokens(&img, patch, e.lo, e.hi);
        let pro = prompt_tokens(bbox, patch);
        let msk = mask_tokens(&mask, patch);
        if i < n_train {
            let mut stream = Vec::with_capacity(vis.len() + pro.len() + msk.len());
            stream.extend_from_slice(&vis);
            stream.extend_from_slice(&pro);
            stream.extend_from_slice(&msk);
            tlm.fold(&stream);
        } else {
            held.push((vis, pro, msk, mask_tokens(&mask, REF_PATCH)));
        }
    }

    let (_, entries) = tlm.signature();
    let reader = tlm.reader();

    // bits(D | M): the residual, teacher-forced — the honest code length of the true mask.
    // bits(vision): the optical-compression term, log2(3) per ternary token.
    let (mut _resid_own, mut vision) = (0i64, 0i64);
    let (mut ref_cells, mut ref_errs) = (0usize, 0usize);
    let (mut correct, mut total) = (0usize, 0usize);

    for (vis, pro, msk, ref_gt) in &held {
        // bits(vision): the vision stream's OWN code length under the model that already codes it
        // — not a flat log2(3) unigram ceiling. Charging the ceiling would penalise a fine patch by
        // raw token count, which is exactly the artifact that would fake the compression result
        // (`sang adapt`: read the data's own conditional entropy, never assume the ceiling).
        let mut ctx: Vec<u32> = Vec::with_capacity(vis.len() + pro.len() + msk.len());
        for &v in vis {
            let window = &ctx[ctx.len().saturating_sub(order)..];
            let p = reader.prob(window, v).max(1e-12);
            vision += (-p.log2() * 1000.0).round() as i64;
            ctx.push(v);
        }
        ctx.extend_from_slice(pro);
        for &gt in msk {
            let window = &ctx[ctx.len().saturating_sub(order)..];
            let p = reader.prob(window, gt).max(1e-12);
            _resid_own += (-p.log2() * 1000.0).round() as i64;
            ctx.push(gt);
        }

        // Free-running accuracy, for comparability with `examples/sam_countlm.rs`.
        let mut gen: Vec<u32> = Vec::with_capacity(vis.len() + pro.len() + msk.len());
        gen.extend_from_slice(vis);
        gen.extend_from_slice(pro);
        for _ in 0..msk.len() {
            let window = &gen[gen.len().saturating_sub(order)..];
            let next = reader.argmax(window);
            gen.push(next);
        }
        let pred = &gen[vis.len() + pro.len()..];
        for (p, g) in pred.iter().zip(msk) {
            if p == g {
                correct += 1
            }
            total += 1;
        }

        // Score the prediction at the FIXED reference grid: upsample this genome's coarse mask and
        // compare against the reference ground truth. A coarse genome now pays for the boundary
        // detail it cannot represent, which is the precision half of the trade-off.
        let g_ref = W / REF_PATCH;
        let grid = W / patch;
        for ry in 0..g_ref {
            for rx in 0..g_ref {
                let (cy, cx) = (ry * REF_PATCH / patch, rx * REF_PATCH / patch);
                let pv = pred
                    .get(cy.min(grid - 1) * grid + cx.min(grid - 1))
                    .copied()
                    .unwrap_or(ZERO);
                if pv != ref_gt[ry * g_ref + rx] {
                    ref_errs += 1;
                }
                ref_cells += 1;
            }
        }
    }

    // The correction code: an error-flag stream at the reference grid (binary entropy) plus one bit
    // per error to pick among the two remaining labels. A real code length, fixed-resolution, so it
    // is comparable across every genome.
    let pe = ref_errs as f64 / ref_cells.max(1) as f64;
    let h2 = if pe <= 0.0 || pe >= 1.0 {
        0.0
    } else {
        -pe * pe.log2() - (1.0 - pe) * (1.0 - pe).log2()
    };
    let resid = ((ref_cells as f64 * h2 + ref_errs as f64) * 1000.0).round() as i64;

    Measured {
        bits_table: entries as i64 * entry_bits * 1000,
        bits_vision: vision,
        bits_resid: resid,
        entries,
        acc: correct as f64 / total.max(1) as f64,
        ref_cells,
        ref_errs,
    }
}

// ── The layer ───────────────────────────────────────────────────────────────

struct DeepEncoder {
    images: usize,
    budget: usize,
    entry_bits: i64,
}

impl Layer for DeepEncoder {
    type Cand = Encoder;

    /// Admission: the genome is in range AND the static decode cost is under budget. Speed is a
    /// disqualifier, so it lives here and never in `fit` — no amount of `F` buys a slower genome.
    fn ok(&self, c: &Encoder) -> bool {
        c.pi < PATCHES.len()
            && (1..=8).contains(&c.order)
            && c.lo < c.hi
            && c.hi <= 1000
            && c.static_cost() <= self.budget
    }

    fn fit(&self, c: &Encoder) -> i64 {
        measure(c, self.images, self.entry_bits).f()
    }
}

// ── The operators ───────────────────────────────────────────────────────────

fn coarser(e: &Encoder) -> Encoder {
    Encoder {
        pi: (e.pi + 1).min(PATCHES.len() - 1),
        ..*e
    }
}
fn finer(e: &Encoder) -> Encoder {
    Encoder {
        pi: e.pi.saturating_sub(1),
        ..*e
    }
}
fn deeper(e: &Encoder) -> Encoder {
    Encoder {
        order: (e.order + 1).min(8),
        ..*e
    }
}
fn shallower(e: &Encoder) -> Encoder {
    Encoder {
        order: e.order.saturating_sub(1).max(1),
        ..*e
    }
}
fn widen(e: &Encoder) -> Encoder {
    Encoder {
        lo: e.lo.saturating_sub(50),
        hi: (e.hi + 50).min(1000),
        ..*e
    }
}
fn narrow(e: &Encoder) -> Encoder {
    Encoder {
        lo: e.lo + 50,
        hi: e.hi.saturating_sub(50),
        ..*e
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |n: &str, d: usize| {
        args.iter()
            .position(|a| a == n)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let images = arg("--images", 100);
    let budget = arg("--budget", 8000);
    let entry_bits = arg("--entry-bits", ENTRY_BITS as usize) as i64;
    let seed_patch = arg("--seed-patch", 4).min(PATCHES.len() - 1);

    let layer = DeepEncoder {
        images,
        budget,
        entry_bits,
    };
    // sam_countlm's defaults: patch 16, order 4, thresholds 0.4/0.6.
    let seed = Encoder {
        pi: seed_patch,
        order: 4,
        lo: 400,
        hi: 600,
    };

    println!("═══ ocr_evolve — the DeepEncoder as a genome under F ═══");
    println!("images:  {} (75% train / 25% held-out)", images);
    println!(
        "budget:  {} static decode cost (tokens/page × order)",
        budget
    );
    println!("table:   {} bits/entry", entry_bits);
    println!(
        "seed:    patch {} · order {} · band {}..{}  (sam_countlm defaults)",
        seed.patch(),
        seed.order,
        seed.lo,
        seed.hi
    );
    println!();

    // `ok_invariant` takes an admissible seed as its hypothesis — check it, don't assume it.
    assert!(
        layer.ok(&seed),
        "seed is inadmissible: static cost {} > budget {}",
        seed.static_cost(),
        budget
    );
    let m0 = measure(&seed, images, entry_bits);
    println!(
        "seed     F = {:>12}  acc {:>6.2}%  {} tok/page  cost {}",
        m0.f(),
        100.0 * m0.acc,
        seed.tokens_per_page(),
        seed.static_cost()
    );
    println!();

    // Two passes over the operator set — the ladder walks until nothing improves.
    let ops: Vec<&dyn Fn(&Encoder) -> Encoder> = vec![
        &coarser, &deeper, &widen, &finer, &shallower, &narrow, &coarser, &deeper, &widen, &finer,
        &shallower, &narrow,
    ];

    // Trace: report every proposal's verdict, so a gated candidate is visible as gated.
    let names = ["coarser", "deeper", "widen", "finer", "shallower", "narrow"];
    let mut best = seed;
    let mut f_best = m0.f();
    for (i, op) in ops.iter().enumerate() {
        let c = op(&best);
        let name = names[i % names.len()];
        if !layer.ok(&c) {
            // Name the conjunct that actually failed — `ok` is a conjunction of the speed gate and
            // the shape bounds, and reporting "too slow" for a malformed genome is a lie.
            let why = if c.static_cost() > budget {
                format!("SPEED: cost {} > budget {}", c.static_cost(), budget)
            } else {
                format!("SHAPE: band {}..{} · order {}", c.lo, c.hi, c.order)
            };
            println!(
                "  {:<10} patch {:>2} order {} → GATED ({})",
                name,
                c.patch(),
                c.order,
                why
            );
            continue;
        }
        let m = measure(&c, images, entry_bits);
        let verdict = if m.f() < f_best { "KEEP" } else { "reject" };
        println!(
            "  {:<10} patch {:>2} order {} band {:>3}..{:<3} → F {:>12}  acc {:>6.2}%  [{}]",
            name,
            c.patch(),
            c.order,
            c.lo,
            c.hi,
            m.f(),
            100.0 * m.acc,
            verdict
        );
        if m.f() < f_best {
            best = c;
            f_best = m.f();
        }
    }

    // The loop proper — same semantics, and it must agree with the trace above (fit_mono).
    let (survivor, f_run) = run_layer(&layer, &ops, seed);
    assert_eq!(
        (survivor, f_run),
        (best, f_best),
        "run_layer must match the traced walk"
    );

    let m = measure(&best, images, entry_bits);
    let px_per_token = best.patch() * best.patch();
    println!();
    println!("┌────────────────────────────────────────────────────────────────┐");
    println!("│  SURVIVOR                                                      │");
    println!("├────────────────────────────────────────────────────────────────┤");
    println!(
        "│  patch                  {:>10}                             │",
        best.patch()
    );
    println!(
        "│  order                  {:>10}                             │",
        best.order
    );
    println!(
        "│  ternary band           {:>4}..{:<5}                          │",
        best.lo, best.hi
    );
    println!(
        "│  vision tokens/page     {:>10}                             │",
        best.tokens_per_page()
    );
    println!(
        "│  optical compression    {:>10} px/token                   │",
        px_per_token
    );
    println!(
        "│  static decode cost     {:>10}                             │",
        best.static_cost()
    );
    println!("├────────────────────────────────────────────────────────────────┤");
    println!(
        "│  bits(table)            {:>13} mb                       │",
        m.bits_table
    );
    println!(
        "│  bits(vision)           {:>13} mb                       │",
        m.bits_vision
    );
    println!(
        "│  bits(mask | vision)    {:>13} mb                       │",
        m.bits_resid
    );
    println!(
        "│  F                      {:>13} mb                       │",
        m.f()
    );
    println!("├────────────────────────────────────────────────────────────────┤");
    println!(
        "│  table entries          {:>10}                             │",
        m.entries
    );
    println!(
        "│  mask accuracy          {:>10.2}%  (own grid)                 │",
        100.0 * m.acc
    );
    println!(
        "│  reference accuracy     {:>10.2}%  ({}px grid)                │",
        100.0 * (1.0 - m.ref_errs as f64 / m.ref_cells.max(1) as f64),
        REF_PATCH
    );
    println!(
        "│  params                 {:>10}                             │",
        0
    );
    println!("└────────────────────────────────────────────────────────────────┘");
    let n_hold = images - images * 3 / 4;
    let ceiling = (best.tokens_per_page() * n_hold) as i64 * TERNARY_MILLIBITS;
    println!();
    println!(
        "vision stream: {} mb measured vs {} mb ternary ceiling ({:.2}× optical compression)",
        m.bits_vision,
        ceiling,
        ceiling as f64 / m.bits_vision.max(1) as f64
    );
    println!(
        "F: {} → {}  ({:+.1}%)",
        m0.f(),
        f_best,
        100.0 * (f_best - m0.f()) as f64 / m0.f() as f64
    );
    println!("The compression ratio was not swept — it is the argmin of F.");
}
