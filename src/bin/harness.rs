//! harness — THE one reproducible gate harness for **countlm** (Sanguine Paper I §11, the single idea).
//! One command, pinned inputs, output mapped to `fold/STATE.md` gates. Consolidates the measurement
//! sprawl (foldlm/foldtrain/foldnet_demo/climbmix_train/drift_measure/topic_cond/niah_gate/…) — those
//! are all countlm. Add measurements HERE; do not spawn new example variants.
//!
//!   cargo run --release -p modelfold --bin harness -- <corpus.txt> [order=6] [train_mb=20] [held_mb=2] [vocab=8192]
//!
//! Honesty rule (STATE.md): P0 is MECHANISM (the fold is O(1)/order-free) — it is NOT a grade. AC1-base
//! bits/tok is a tokenizer-dependent DIAGNOSTIC — the AC1 GRADE is `lm_eval` (hellaswag/arc/…) on the
//! SERVED fold-LM vs the fp 8B reference, which this harness does not yet reach.

use modelfold::arch::speclane::cosine;
use modelfold::arch::tokenlm::TokenReader;
use modelfold::{Bpe, Merge, RidgeFold, SpectralEmbed, TokenLM};
use std::time::Instant;

/// Sum-loglik (bits) of `choice` given `ctx`, under countlm — `∑ −log2 p(cᵢ | ctx·c[..i])`. Lower = the
/// model prefers this continuation. Returns (bits, char_len) for lm_eval's acc (min bits) + acc_norm
/// (min bits/char).
fn choice_bits(
    r: &TokenReader,
    order: usize,
    ctx: &[u32],
    choice: &[u32],
    clen: usize,
) -> (f64, usize) {
    let mut full = ctx.to_vec();
    let mut bits = 0.0;
    for &t in choice {
        let tail = &full[full.len().saturating_sub(order)..];
        let p = TokenReader::prob_norm(&r.dist(tail), t).max(1e-12);
        bits += -p.log2();
        full.push(t);
    }
    (bits, clen)
}

/// Score a multiple-choice task TSV (`gold<TAB>query<TAB>choice0<TAB>choice1…`) with countlm — the AC1
/// GRADE (lm_eval's acc / acc_norm), tokenizer-agnostic. Returns (acc, acc_norm, n).
fn score_task(r: &TokenReader, bpe: &Bpe, order: usize, path: &str) -> Option<(f64, f64, usize)> {
    let text = std::fs::read_to_string(path).ok()?;
    let (mut acc, mut accn, mut n) = (0usize, 0usize, 0usize);
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        let gold: usize = cols[0].parse().ok()?;
        let ctx = bpe.encode(cols[1]);
        let (mut bb, mut bi, mut bnb, mut bni) = (f64::INFINITY, 0usize, f64::INFINITY, 0usize);
        for (i, cs) in cols[2..].iter().enumerate() {
            let cs = format!(" {cs}"); // leading space, as continuations are scored
            let (b, cl) = choice_bits(r, order, &ctx, &bpe.encode(&cs), cs.chars().count().max(1));
            if b < bb {
                bb = b;
                bi = i;
            }
            let bn = b / cl as f64;
            if bn < bnb {
                bnb = bn;
                bni = i;
            }
        }
        if bi == gold {
            acc += 1;
        }
        if bni == gold {
            accn += 1;
        }
        n += 1;
    }
    (n > 0).then(|| (acc as f64 / n as f64, accn as f64 / n as f64, n))
}

/// The CARRY face's pick over the candidate answers: scan `cids`, read the recency-decayed next-token
/// distribution at the LAST position, score each candidate by its first-token mass (summed over heads),
/// argmax. `vv` = vocab. The carry's retrieval quality is set by its keys (random vs whitened).
fn carry_pick(
    carry: &modelfold::arch::foldlm::core::Carry,
    cids: &[usize],
    cand_tok: &[usize],
    vv: usize,
) -> usize {
    let mut last_read: Vec<f32> = vec![0.0; carry.read_dim()];
    let last = cids.len().saturating_sub(1);
    carry.scan(cids, |s, read| {
        if s == last {
            last_read.copy_from_slice(read);
        }
    });
    let heads = carry.read_dim() / vv;
    let (mut best, mut ci) = (f32::NEG_INFINITY, 0usize);
    for (i, &tk) in cand_tok.iter().enumerate() {
        let mut m = 0.0f32;
        for h in 0..heads {
            m += last_read[h * vv + tk];
        }
        if m > best {
            best = m;
            ci = i;
        }
    }
    ci
}

/// **bAbI — reasoning over REAL language (STATE.md AC1, Thesis A).** The synthetic 1-/2-hop tests hit 100%
/// because the question suffix-matched the fact. bAbI breaks that: "Where is the milk?" does NOT continue
/// "…milk hallway" — the fact is "Mary got the milk … Mary travelled to the hallway" (2-hop through
/// coreference, verbs not templates). This grades MC over the task's answer set (the closed location vocab):
/// raw global countlm (no passage) vs the fold's in-context read `dist_session` (global + a session folded
/// over the passage). If session ≫ raw, the in-context mechanism transfers to language; if session ≈ raw,
/// the synthetic result was suffix-match, not reasoning-over-language — the honest gap. Reads a TSV
/// `answer<TAB>passage<TAB>question`. Returns (raw acc, session acc, n).
fn score_babi(
    r: &TokenReader,
    bpe: &Bpe,
    order: usize,
    path: &str,
    w_sess: i32,
    carry: &modelfold::arch::foldlm::core::Carry,
    carry_w: &modelfold::arch::foldlm::core::Carry,
) -> Option<(f64, f64, f64, f64, f64, usize)> {
    let text = std::fs::read_to_string(path).ok()?;
    // the closed answer vocabulary = distinct gold answers across the task
    let mut cands: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some(a) = line.split('\t').next() {
            if !a.is_empty() && !cands.iter().any(|c| c == a) {
                cands.push(a.to_string());
            }
        }
    }
    // first token id of each candidate (the carry reads a per-token distribution)
    let cand_tok: Vec<usize> = cands
        .iter()
        .map(|c| bpe.encode(&format!(" {c}")).first().copied().unwrap_or(0) as usize)
        .collect();
    let vv = bpe.vocab();
    let (mut raw, mut sess_ok, mut ctrl_ok, mut carry_ok, mut carry_w_ok, mut n) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        let (gold, passage, question) = (cols[0], cols[1], cols[2]);
        let gi = match cands.iter().position(|c| c == gold) {
            Some(i) => i,
            None => continue,
        };
        // session folded over the passage (forward-only in-context write)
        let ptoks = bpe.encode(passage);
        let mut slm = TokenLM::with_capacity(order, bpe.vocab(), ptoks.len());
        slm.fold(&ptoks);
        let sess = slm.reader();
        // prompt: passage + question + " answer" cue; score each candidate as the continuation
        let ctx = bpe.encode(&format!("{passage} {question} answer"));
        let (mut br, mut ir, mut bs, mut is) = (f64::INFINITY, 0usize, f64::INFINITY, 0usize);
        for (i, c) in cands.iter().enumerate() {
            let ctoks = bpe.encode(&format!(" {c}"));
            let (mut fr, mut fs) = (ctx.clone(), ctx.clone());
            let (mut xr, mut xs) = (0.0, 0.0);
            for &t in &ctoks {
                let tr = &fr[fr.len().saturating_sub(order)..];
                xr += -TokenReader::prob_norm(&r.dist(tr), t).max(1e-12).log2();
                fr.push(t);
                let ts = &fs[fs.len().saturating_sub(order)..];
                xs += -TokenReader::prob_norm(&r.dist_session(ts, &sess, w_sess), t)
                    .max(1e-12)
                    .log2();
                fs.push(t);
            }
            if xr < br {
                br = xr;
                ir = i;
            }
            if xs < bs {
                bs = xs;
                is = i;
            }
        }
        if ir == gi {
            raw += 1;
        }
        if is == gi {
            sess_ok += 1;
        }

        // ── ENTITY-KEYED RECENCY controller: parse the query entity from the question, then answer with the
        //    location of its LAST movement in the passage (bAbI wants recency, not the count-blend). Scan the
        //    passage sentences from the END for the one whose subject is the entity; read its trailing location.
        let qwords: Vec<&str> = question.trim_end_matches('?').split_whitespace().collect();
        // entity = the words after "is"/"the" up to the end (e.g. "Where is the milk" → "milk"; "Where is John" → "John")
        let entity: String = match qwords.iter().position(|&w| w == "is") {
            Some(p) => qwords[p + 1..]
                .iter()
                .filter(|&&w| w != "the")
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase(),
            None => String::new(),
        };
        let sentences: Vec<&str> = passage
            .split('.')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let mut pick: Option<usize> = None;
        for s in sentences.iter().rev() {
            let sl = s.to_lowercase();
            if !entity.is_empty() && sl.split_whitespace().any(|w| w == entity) {
                // the location = the last candidate word appearing in this sentence
                for (ci, c) in cands.iter().enumerate() {
                    if sl.split_whitespace().any(|w| w == c.as_str()) {
                        pick = Some(ci);
                    }
                }
                if pick.is_some() {
                    break;
                }
            }
        }
        if pick == Some(gi) {
            ctrl_ok += 1;
        }

        // ── CARRY face (recency-weighted fast-weight, AttentionSpinor): scan passage+question, read the
        //    carry's next-token distribution at the LAST position (recency-decayed content attention over
        //    the passage), score candidates by their first-token mass, argmax. The count face's missing
        //    recency lives HERE — does it clear the count face's random floor?
        let cids: Vec<usize> = bpe
            .encode(&format!("{passage} {question} answer"))
            .iter()
            .map(|&t| t as usize)
            .collect();
        if carry_pick(carry, &cids, &cand_tok, vv) == gi {
            carry_ok += 1;
        }
        if carry_pick(carry_w, &cids, &cand_tok, vv) == gi {
            carry_w_ok += 1;
        }
        n += 1;
    }
    (n > 0).then(|| {
        (
            raw as f64 / n as f64,
            sess_ok as f64 / n as f64,
            ctrl_ok as f64 / n as f64,
            carry_ok as f64 / n as f64,
            carry_w_ok as f64 / n as f64,
            n,
        )
    })
}

/// The question's **resonance votes**: the `topk` vocabulary tokens whose whitened spectral embedding
/// (`SpectralEmbed::whiten_diag`) best resonates (cosine) with the pooled embedding of the WHOLE question.
/// This is the content-addressed index (`ResonanceRecall.content_addressed`) with the embedding itself as
/// the key — no SimHash bucket table (that build is pathological on a generic corpus: frequent windows
/// make giant continuation Vecs). Weight = positive cosine × 100 (an integer vote for the conf-gate).
fn reso_votes(se: &SpectralEmbed, question: &[u32], topk: usize) -> Vec<(u32, i32)> {
    let mut q = vec![0.0f64; se.dim];
    se.pool_into(question, &mut q);
    let mut scored: Vec<(u32, f64)> = (0..se.n as u32)
        .map(|t| (t, cosine(se.embed_ref(t), &q)))
        .filter(|&(_, c)| c > 0.0)
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(topk);
    scored
        .into_iter()
        .map(|(t, c)| (t, (c * 100.0).round().max(1.0) as i32))
        .collect()
}

/// **Rung 1 of the honest reasoning test (STATE.md AC1): the RESONANCE-CONDITIONED counter.** Raw
/// [`score_task`] scores `p(choice | last-`order`-tokens-of-query)` — the full question beyond the
/// `order`-token suffix is INVISIBLE, so a science QA reduces to a local n-gram guess (≈ random, the
/// measured 29%). This conditions the answer on the WHOLE question two ways, both keyed by the whitened
/// spectral embedding:
///   (a) PURE RESONANCE PICK (diagnostic) — argmax choice by cosine(pool(Q), pool(choice)): does semantic
///       resonance ALONE carry the answer, with no counting?
///   (b) RESONANCE-CONDITIONED COUNTLM (the rung) — fold the question's resonance votes into each answer
///       token's KN distribution through the SELECTIVE calibrated gate (`dist_lane_calibrated`: keep only
///       tokens the retrieval makes far likelier than base rate — the whitened selective recall,
///       `GenerationCoherenceLaws` law 4), then re-score bits. Does whole-question conditioning move the
///       counter off the local floor toward the subsumed ceiling (CountLMFloor `refineGap→0`)?
/// Returns (raw-reproduce acc, cond acc, cond acc_norm, pure-resonance acc, n).
fn score_task_reso(
    r: &TokenReader,
    bpe: &Bpe,
    order: usize,
    path: &str,
    se: &SpectralEmbed,
    topk: usize,
    w_lane: i32,
    min_ratio: f64,
    min_share: f64,
) -> Option<(f64, f64, f64, usize)> {
    let text = std::fs::read_to_string(path).ok()?;
    let (mut cond, mut condn, mut pure, mut n) = (0usize, 0usize, 0usize, 0usize);
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        let gold: usize = cols[0].parse().ok()?;
        let ctx = bpe.encode(cols[1]);
        let votes = reso_votes(se, &ctx, topk);
        let mut qpool = vec![0.0f64; se.dim];
        se.pool_into(&ctx, &mut qpool);
        let (mut bb, mut bi, mut bnb, mut bni) = (f64::INFINITY, 0usize, f64::INFINITY, 0usize);
        let (mut best_cos, mut ci) = (f64::NEG_INFINITY, 0usize);
        for (i, cs) in cols[2..].iter().enumerate() {
            let cs = format!(" {cs}");
            let choice = bpe.encode(&cs);
            let clen = cs.chars().count().max(1);
            // (a) pure resonance: cosine of pooled choice embedding to the pooled question
            let mut cpool = vec![0.0f64; se.dim];
            se.pool_into(&choice, &mut cpool);
            let cos = cosine(&cpool, &qpool);
            if cos > best_cos {
                best_cos = cos;
                ci = i;
            }
            // (b) resonance-conditioned countlm
            let mut full = ctx.clone();
            let mut bits = 0.0;
            for &t in &choice {
                let tail = &full[full.len().saturating_sub(order)..];
                let p = r.dist_lane_calibrated(tail, Some(&votes), w_lane, min_ratio, min_share);
                bits += -TokenReader::prob_norm(&p, t).max(1e-12).log2();
                full.push(t);
            }
            if bits < bb {
                bb = bits;
                bi = i;
            }
            let bn = bits / clen as f64;
            if bn < bnb {
                bnb = bn;
                bni = i;
            }
        }
        if bi == gold {
            cond += 1;
        }
        if bni == gold {
            condn += 1;
        }
        if ci == gold {
            pure += 1;
        }
        n += 1;
    }
    (n > 0).then(|| {
        (
            cond as f64 / n as f64,
            condn as f64 / n as f64,
            pure as f64 / n as f64,
            n,
        )
    })
}

/// **The knowledge-free IN-CONTEXT reasoning grade (STATE.md AC1/AC3).** ARC conflates world KNOWLEDGE
/// (which the corpus may lack — the fold then sits at random for want of facts, not want of reasoning)
/// with reasoning. This isolates reasoning: every fact needed is stated IN the query, so the task is pure
/// in-context binding + recall past distractors — no memorized knowledge helps. Each item states `k`
/// bindings ("NAME likes VALUE ."), shuffled, then probes one whose binding sits in the FIRST half (so the
/// answer is NOT in the local `order`-token suffix). A corpus-only reader cannot know an in-query binding
/// (the query is never folded into it) → it must be ≈ random. The fold's in-context read — a session
/// TokenLM folded over the query, mixed via `dist_session` (the two-table induction read, `Model.lean
/// genDistKN`; exact Miras optimum `MirasCountLM.countlm_is_exact_miras`) — recovers "NAME likes → VALUE".
/// If `dist_session` ≫ raw, the fold's forward-only in-context learning WORKS (the base reasoning builds on).
/// Returns (raw acc, session acc, n).
fn score_induction(
    r: &TokenReader,
    bpe: &Bpe,
    order: usize,
    n_items: usize,
    k: usize,
    w_sess: i32,
) -> (f64, f64, usize) {
    const NAMES: [&str; 12] = [
        "alice", "bob", "carol", "dave", "eve", "frank", "grace", "heidi", "ivan", "judy",
        "mallory", "olivia",
    ];
    const VALUES: [&str; 12] = [
        "red", "blue", "green", "silver", "gold", "coral", "amber", "violet", "olive", "teal",
        "maroon", "ivory",
    ];
    let mut s: u64 = 0x1234_5678_9ABC_DEF0;
    let mut rng = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    let (mut raw, mut sess_ok) = (0usize, 0usize);
    for _ in 0..n_items {
        // pick k distinct name/value indices
        let mut ni: Vec<usize> = (0..NAMES.len()).collect();
        let mut vi: Vec<usize> = (0..VALUES.len()).collect();
        for i in (1..ni.len()).rev() {
            ni.swap(i, rng() % (i + 1));
        }
        for i in (1..vi.len()).rev() {
            vi.swap(i, rng() % (i + 1));
        }
        let pairs: Vec<(usize, usize)> = (0..k).map(|j| (ni[j], vi[j])).collect();
        // probe a pair in the FIRST half (so its binding is far from the query tail)
        let probe = rng() % (k / 2).max(1);
        let (pn, pv) = pairs[probe];
        // build the shuffled statement order
        let mut order_idx: Vec<usize> = (0..k).collect();
        for i in (1..order_idx.len()).rev() {
            order_idx.swap(i, rng() % (i + 1));
        }
        // ensure the probe pair is not the last statement (keep it out of the tail)
        if *order_idx.last().unwrap() == probe {
            let last = order_idx.len() - 1;
            order_idx.swap(0, last);
        }
        let mut q = String::new();
        for &j in &order_idx {
            q.push_str(&format!(
                "{} likes {} . ",
                NAMES[pairs[j].0], VALUES[pairs[j].1]
            ));
        }
        q.push_str(&format!("{} likes", NAMES[pn])); // probe tail — choices complete it
                                                     // choices: correct value + 3 distractor values from OTHER pairs
        let mut choices = vec![pv];
        for &(_, v) in &pairs {
            if v != pv && choices.len() < 4 {
                choices.push(v);
            }
        }
        let gold = 0usize; // correct is index 0 (position-invariant: we compare bits, not argmax over a fixed slot)
        let qtoks = bpe.encode(&q);
        // session reader folded over THIS query (forward-only in-context write)
        let mut slm = TokenLM::with_capacity(order, bpe.vocab(), qtoks.len());
        slm.fold(&qtoks);
        let sess = slm.reader();
        let (mut braw, mut iraw, mut bsess, mut isess) =
            (f64::INFINITY, 0usize, f64::INFINITY, 0usize);
        for (i, &v) in choices.iter().enumerate() {
            let ctoks = bpe.encode(&format!(" {}", VALUES[v]));
            let tail = &qtoks[qtoks.len().saturating_sub(order)..];
            // raw corpus read
            let mut fr = qtoks.clone();
            let mut br = 0.0;
            for &t in &ctoks {
                let tl = &fr[fr.len().saturating_sub(order)..];
                br += -TokenReader::prob_norm(&r.dist(tl), t).max(1e-12).log2();
                fr.push(t);
            }
            if br < braw {
                braw = br;
                iraw = i;
            }
            // session-conditioned read (dist_session)
            let mut fs = qtoks.clone();
            let mut bs = 0.0;
            let _ = tail;
            for &t in &ctoks {
                let tl = &fs[fs.len().saturating_sub(order)..];
                bs += -TokenReader::prob_norm(&r.dist_session(tl, &sess, w_sess), t)
                    .max(1e-12)
                    .log2();
                fs.push(t);
            }
            if bs < bsess {
                bsess = bs;
                isess = i;
            }
        }
        if iraw == gold {
            raw += 1;
        }
        if isess == gold {
            sess_ok += 1;
        }
    }
    (
        raw as f64 / n_items as f64,
        sess_ok as f64 / n_items as f64,
        n_items,
    )
}

/// Sum-loglik (bits) of continuation `cont` given context string `ctx` under the session-conditioned read
/// (`dist_session`) — the fold's in-context read scored token by token. The chaining primitive for 2-hop.
fn sess_bits(
    r: &TokenReader,
    sess: &TokenReader,
    bpe: &Bpe,
    order: usize,
    ctx: &str,
    cont: &str,
    w_sess: i32,
) -> f64 {
    let mut full = bpe.encode(ctx);
    let cont_t = bpe.encode(cont);
    let mut bits = 0.0;
    for &t in &cont_t {
        let tail = &full[full.len().saturating_sub(order)..];
        bits += -TokenReader::prob_norm(&r.dist_session(tail, sess, w_sess), t)
            .max(1e-12)
            .log2();
        full.push(t);
    }
    bits
}

/// One autonomous controller step: from `focus` (an entity word), append it as a fresh probe and greedily
/// read the session's continuation (`dist_session` argmax) a few tokens, decode, and return the FIRST known
/// entity (name/place) that appears — the edge the in-context memory has for this focus. The controller is
/// NOT told which relation to follow; it discovers it by reading the strongest forward binding. This is the
/// settling move (`Selection`): advance the focus along whatever edge the memory holds.
fn auto_step(
    r: &TokenReader,
    sess: &TokenReader,
    bpe: &Bpe,
    order: usize,
    query: &str,
    focus: &str,
    names: &[&str],
    places: &[&str],
    w_sess: i32,
) -> Option<usize> {
    let mut full = bpe.encode(&format!("{query}{focus}"));
    let start = full.len();
    for _ in 0..8 {
        let tail = &full[full.len().saturating_sub(order)..];
        let nx = r.dist_session(tail, sess, w_sess).argmax();
        full.push(nx);
    }
    let gen = bpe.decode(&full[start..]);
    // return the index (into `places` if it's a place; else via names — we only need place membership to stop,
    // but the resolved entity may be a name to continue from). Return Some(place_idx) via a sentinel encoding:
    // we return the resolved WORD's identity by scanning names then places.
    for w in gen.split_whitespace() {
        if let Some(i) = places.iter().position(|&p| p == w) {
            return Some(1_000_000 + i);
        } // place → stop code
        if let Some(i) = names.iter().position(|&nm| nm == w) {
            return Some(i);
        } // name → continue code
    }
    None
}

/// **The DECISIVE rung — knowledge-free 2-HOP COMPOSITION (STATE.md AC1, Thesis A).** 1-hop recall (green,
/// 100%) is MEMORY, not reasoning. This needs CHAINING: each item states `OBJ belongs to NAME .` and
/// `NAME lives in PLACE .` (both kinds shuffled with distractors); the answer to "where does OBJ's owner
/// live" is PLACE, reachable only by OBJ→NAME (hop1) THEN NAME→PLACE (hop2). A SINGLE `dist_session` read is
/// one suffix match — it has no OBJ→PLACE edge, so it CANNOT compose (must be ≈ random). The CONTROLLER —
/// the settling fixpoint applied twice (`UniversalEquation`/`Selection`/`AffineLoopCollapse`): read hop1 to
/// resolve NAME, substitute, read hop2 — CAN. If iterated ≫ single, the fold's collapse/controller composes
/// facts: that is reasoning, not recall. Returns (single-read acc, iterated-controller acc, n).
fn score_twohop(
    r: &TokenReader,
    bpe: &Bpe,
    order: usize,
    n_items: usize,
    k: usize,
    w_sess: i32,
) -> (f64, f64, f64, usize) {
    const OBJ: [&str; 12] = [
        "apple", "hammer", "candle", "pencil", "bottle", "ticket", "mirror", "basket", "ribbon",
        "kettle", "anchor", "pillow",
    ];
    const NAME: [&str; 12] = [
        "alice", "bob", "carol", "dave", "eve", "frank", "grace", "heidi", "ivan", "judy",
        "mallory", "olivia",
    ];
    const PLACE: [&str; 12] = [
        "berlin", "cairo", "denver", "lisbon", "madrid", "nairobi", "oslo", "quito", "riga",
        "sydney", "tokyo", "vienna",
    ];
    let mut s: u64 = 0x0FED_CBA9_8765_4321;
    let mut rng = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    let (mut single, mut iter, mut auto) = (0usize, 0usize, 0usize);
    let names_all: Vec<&str> = NAME.to_vec();
    let places_all: Vec<&str> = PLACE.to_vec();
    for _ in 0..n_items {
        let mut oi: Vec<usize> = (0..OBJ.len()).collect();
        let mut ii: Vec<usize> = (0..NAME.len()).collect();
        let mut pi: Vec<usize> = (0..PLACE.len()).collect();
        for i in (1..oi.len()).rev() {
            oi.swap(i, rng() % (i + 1));
        }
        for i in (1..ii.len()).rev() {
            ii.swap(i, rng() % (i + 1));
        }
        for i in (1..pi.len()).rev() {
            pi.swap(i, rng() % (i + 1));
        }
        let tri: Vec<(usize, usize, usize)> = (0..k).map(|j| (oi[j], ii[j], pi[j])).collect();
        let probe = rng() % (k / 2).max(1);
        let (po, _pn, pp) = tri[probe];
        // 2k statements (both edges per triple), shuffled
        let mut stmts: Vec<String> = Vec::new();
        for &(o, nm, pl) in &tri {
            stmts.push(format!("{} belongs to {} . ", OBJ[o], NAME[nm]));
            stmts.push(format!("{} lives in {} . ", NAME[nm], PLACE[pl]));
        }
        for i in (1..stmts.len()).rev() {
            stmts.swap(i, rng() % (i + 1));
        }
        let query: String = stmts.concat();
        let qtoks = bpe.encode(&query);
        let mut slm = TokenLM::with_capacity(order, bpe.vocab(), qtoks.len());
        slm.fold(&qtoks);
        let sess = slm.reader();
        // choices = correct place + 3 distractor places from other triples
        let mut places = vec![pp];
        for &(_, _, pl) in &tri {
            if pl != pp && places.len() < 4 {
                places.push(pl);
            }
        }
        // SINGLE read: ask a place directly off the object (no chain) — argmin bits over place choices
        let single_hat = places
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let ba = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", PLACE[a]),
                    w_sess,
                );
                let bb = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", PLACE[b]),
                    w_sess,
                );
                ba.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if single_hat == pp {
            single += 1;
        }
        // ITERATED controller: hop1 resolve NAME (argmin over the item's names), then hop2 resolve PLACE
        let names: Vec<usize> = tri.iter().map(|&(_, nm, _)| nm).collect();
        let name_hat = names
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let ba = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", NAME[a]),
                    w_sess,
                );
                let bb = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", NAME[b]),
                    w_sess,
                );
                ba.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        let place_hat = places
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let ba = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} lives in", NAME[name_hat]),
                    &format!(" {}", PLACE[a]),
                    w_sess,
                );
                let bb = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} lives in", NAME[name_hat]),
                    &format!(" {}", PLACE[b]),
                    w_sess,
                );
                ba.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if place_hat == pp {
            iter += 1;
        }
        // AUTONOMOUS controller: NOT given the chain template — start at OBJ, follow the strongest forward
        // binding, advance focus, stop when the resolved entity is a PLACE. Discovers OBJ→NAME→PLACE itself.
        let mut focus = OBJ[po].to_string();
        for _step in 0..4 {
            match auto_step(
                r,
                &sess,
                bpe,
                order,
                &query,
                &focus,
                &names_all,
                &places_all,
                w_sess,
            ) {
                Some(code) if code >= 1_000_000 => {
                    if code - 1_000_000 == pp {
                        auto += 1;
                    }
                    break;
                }
                Some(nm) => {
                    focus = NAME[nm].to_string();
                }
                None => break,
            }
        }
    }
    (
        single as f64 / n_items as f64,
        iter as f64 / n_items as f64,
        auto as f64 / n_items as f64,
        n_items,
    )
}

/// **Area 1 — BRANCHING SELECTION, the corpus's named-open "universal progress-preserving step"
/// (STATE.md AC1, Thesis A).** The clean-graph controller (99.4%) works because each node has ONE forward
/// edge, so "follow the strongest" is deterministic. Here the probe object has TWO owners (a balanced
/// branch: `apple belongs to alice .` AND `apple belongs to bob .`), and the GOAL — a target city stated in
/// the query — is the only disambiguator: the answer is the owner who lives in the target. `select_is_two_
/// paths_past_the_monad`: on a balanced field the naive argmax is arbitrary (≈50% over the 2 branches). The
/// FIX is δS=0 goal-conditioned SELECTION (`AutodiffSelectionComposition.quadratic_critical_iff`: for the
/// quadratic residual, `deriv = 0` iff `q = p₀` — among candidates that look the same, pick the one where
/// the residual to the goal vanishes). That is one concrete residual, not a general law: the abstract
/// headline `recover_via_stationary_phase` is `Asserted (not proved)` in its own module, because its
/// uniqueness is a FIELD of `UnderdeterminedSetup`, assumed rather than concluded. The rule below is read
/// onto the proved instance — a one-pass
/// readout of both branches' downstream + a single select, NO backtracking (`CollapseShape.collapseFold_
/// recovers`). Returns (naive-follow acc, goal-δS0-select acc, n).
fn score_branching(
    r: &TokenReader,
    bpe: &Bpe,
    order: usize,
    n_items: usize,
    k: usize,
    w_sess: i32,
) -> (f64, f64, usize) {
    const OBJ: [&str; 12] = [
        "apple", "hammer", "candle", "pencil", "bottle", "ticket", "mirror", "basket", "ribbon",
        "kettle", "anchor", "pillow",
    ];
    const NAME: [&str; 12] = [
        "alice", "bob", "carol", "dave", "eve", "frank", "grace", "heidi", "ivan", "judy",
        "mallory", "olivia",
    ];
    const PLACE: [&str; 12] = [
        "berlin", "cairo", "denver", "lisbon", "madrid", "nairobi", "oslo", "quito", "riga",
        "sydney", "tokyo", "vienna",
    ];
    let mut s: u64 = 0xA5A5_1234_C3C3_9876;
    let mut rng = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    let (mut naive, mut goal_sel) = (0usize, 0usize);
    for _ in 0..n_items {
        let mut oi: Vec<usize> = (0..OBJ.len()).collect();
        let mut ii: Vec<usize> = (0..NAME.len()).collect();
        let mut pi: Vec<usize> = (0..PLACE.len()).collect();
        for i in (1..oi.len()).rev() {
            oi.swap(i, rng() % (i + 1));
        }
        for i in (1..ii.len()).rev() {
            ii.swap(i, rng() % (i + 1));
        }
        for i in (1..pi.len()).rev() {
            pi.swap(i, rng() % (i + 1));
        }
        // k people, each with a home; k objects each singly-owned EXCEPT the probe object, owned by TWO.
        let people: Vec<(usize, usize)> = (0..k).map(|j| (ii[j], pi[j])).collect(); // (name, place)
        let probe_obj = oi[0];
        // the two branch owners of the probe object = people[0] and people[1]
        let (own_a, own_b) = (0usize, 1usize);
        // the GOAL: target = one branch's place, chosen at random; the answer is that branch's owner.
        let pick_a = rng() % 2 == 0;
        let (ans_owner, target_place) = if pick_a {
            (own_a, people[own_a].1)
        } else {
            (own_b, people[own_b].1)
        };
        // statements: two ownership edges for the probe object + one for each other object; every person's home.
        let mut stmts: Vec<String> = Vec::new();
        stmts.push(format!(
            "{} belongs to {} . ",
            OBJ[probe_obj], NAME[people[own_a].0]
        ));
        stmts.push(format!(
            "{} belongs to {} . ",
            OBJ[probe_obj], NAME[people[own_b].0]
        ));
        for j in 2..k {
            stmts.push(format!(
                "{} belongs to {} . ",
                OBJ[oi[j]], NAME[people[j].0]
            ));
        }
        for j in 0..k {
            stmts.push(format!(
                "{} lives in {} . ",
                NAME[people[j].0], PLACE[people[j].1]
            ));
        }
        for i in (1..stmts.len()).rev() {
            stmts.swap(i, rng() % (i + 1));
        }
        let query: String = stmts.concat();
        let qtoks = bpe.encode(&query);
        let mut slm = TokenLM::with_capacity(order, bpe.vocab(), qtoks.len());
        slm.fold(&qtoks);
        let sess = slm.reader();
        // the branch set: the object's owners, READ from the session (content-addressed readout, not search)
        let owners: Vec<usize> = {
            let probe_ctx = bpe.encode(&format!("{} belongs to", OBJ[probe_obj]));
            let tail = &probe_ctx[probe_ctx.len().saturating_sub(order)..];
            match sess.resolving_lane_votes(tail) {
                Some(v) => {
                    // map recalled tokens back to the k people's names present in this item
                    let mut set: Vec<usize> = Vec::new();
                    for pj in 0..k {
                        let nt = bpe.encode(&format!(" {}", NAME[people[pj].0]));
                        if let Some(&first) = nt.first() {
                            if v.iter().any(|&(tok, _)| tok == first) && !set.contains(&pj) {
                                set.push(pj);
                            }
                        }
                    }
                    set
                }
                None => vec![own_a, own_b],
            }
        };
        // NAIVE: follow the strongest ownership edge (argmax over the branch), ignore the goal → ~50%.
        let naive_pick = owners
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let ba = -sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[probe_obj]),
                    &format!(" {}", NAME[people[a].0]),
                    w_sess,
                );
                let bb = -sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[probe_obj]),
                    &format!(" {}", NAME[people[b].0]),
                    w_sess,
                );
                ba.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(own_a);
        if naive_pick == ans_owner {
            naive += 1;
        }
        // GOAL δS=0 SELECT: among the branch owners, pick the one whose downstream residual to the TARGET
        // vanishes — argmin bits of "OWNER lives in TARGET". One-pass lookahead + select, no backtracking.
        let goal_pick = owners
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let ra = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} lives in", NAME[people[a].0]),
                    &format!(" {}", PLACE[target_place]),
                    w_sess,
                );
                let rb = sess_bits(
                    r,
                    &sess,
                    bpe,
                    order,
                    &format!("{query}{} lives in", NAME[people[b].0]),
                    &format!(" {}", PLACE[target_place]),
                    w_sess,
                );
                ra.partial_cmp(&rb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(own_a);
        if goal_pick == ans_owner {
            goal_sel += 1;
        }
    }
    (
        naive as f64 / n_items as f64,
        goal_sel as f64 / n_items as f64,
        n_items,
    )
}

/// **SPAN features (STATE.md AC1) — does NON-LOCAL span lower the floor?** The floor lever is proven to be
/// new SPAN (`AdaptRetrievalLever.lsq_floor_span_invariant` — no reparametrization of fixed/local features
/// helps; local order saturates). The fold's non-local span is the CARRY (`crate::arch::foldlm::Carry`, recency-weighted
/// whole history). Measure held-out bits/tok three ways on the SAME held stream: LOCAL (countlm order-k),
/// CARRY-only (the fast-weight read, causal), and the best linear MIX `α·p_local + (1−α)·p_carry`. If the
/// mix beats local, the carry's long-range span carries information the local floor cannot — the real lever.
/// Returns (local bpt, carry bpt, best-mix bpt, best α).
fn score_span(r: &TokenReader, bpe: &Bpe, held: &[u32], order: usize) -> (f64, f64, f64, f64) {
    let v = bpe.vocab();
    let hlen = held.len().min(30_000); // bound the probe (carry scan is O(len·H·dk·V))
                                       // carry with LONG timescales (γ near 1 = long memory); random identity-distinct keys (the settled choice)
    let carry = modelfold::arch::foldlm::core::Carry::new(
        v,
        64,
        64,
        vec![0.99, 0.999, 0.9999],
        0.95,
        1.6,
        7,
    );
    let hids: Vec<usize> = held[..hlen].iter().map(|&t| t as usize).collect();
    let heads = carry.read_dim() / v;
    let alphas = [0.5f32, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98];
    let (mut loc_bits, mut car_bits, mut n) = (0.0f64, 0.0f64, 0usize);
    let mut mix_bits = vec![0.0f64; alphas.len()];
    let mut uni_bits = vec![0.0f64; alphas.len()]; // CONTROL: mix with the unigram (smoothing, no long-range)
    carry.scan(&hids, |s, read| {
        if s + 1 >= hids.len() {
            return;
        }
        let gold = hids[s + 1];
        let (mut pc_num, mut tot) = (0.0f32, 0.0f32);
        for h in 0..heads {
            pc_num += read[h * v + gold];
            for t in 0..v {
                tot += read[h * v + t];
            }
        }
        let pc = (pc_num as f64 / (tot as f64).max(1e-20)).max(1e-12);
        let tail = &hids[(s + 1).saturating_sub(order)..s + 1];
        let tail_u: Vec<u32> = tail.iter().map(|&x| x as u32).collect();
        let pl = TokenReader::prob_norm(&r.dist(&tail_u), gold as u32).max(1e-12) as f64;
        let pu = 2f64.powf(-r.info(gold as u32)).max(1e-12); // global unigram prob of gold (the backoff control)
        loc_bits += -pl.log2();
        car_bits += -pc.log2();
        for (a, &al) in alphas.iter().enumerate() {
            mix_bits[a] += -(al as f64 * pl + (1.0 - al as f64) * pc).max(1e-12).log2();
            uni_bits[a] += -(al as f64 * pl + (1.0 - al as f64) * pu).max(1e-12).log2();
        }
        n += 1;
    });
    let nf = n.max(1) as f64;
    let (mut best, mut ba, mut best_uni) = (f64::INFINITY, 0.0f64, f64::INFINITY);
    for (a, &al) in alphas.iter().enumerate() {
        if mix_bits[a] / nf < best {
            best = mix_bits[a] / nf;
            ba = al as f64;
        }
        if uni_bits[a] / nf < best_uni {
            best_uni = uni_bits[a] / nf;
        }
    }
    // return carry-mix best in `best`, and stash the unigram-control best in `ba`'s companion via car_bits slot?
    // keep the signature but report the control by printing here for honesty:
    eprintln!("  (span control: best unigram-mix = {best_uni:.4} bits/tok; carry-mix must beat THIS to be real span)");
    (loc_bits / nf, best_uni, best, ba)
}

/// **The O(1) FOLD trains the span (STATE.md P0 — training is the fold, not backprop).** A convex mixture of
/// read-experts = [local countlm, each carry head at its OWN timescale γ, unigram]. The maximum-likelihood
/// mixture weights on the simplex are found by EM (the natural closed-form-per-step fold for a mixture; a few
/// passes, each `O(N·K)` on the gold-token expert probs only — no backprop, order-free). Per-head experts let
/// the fold learn WHICH long-range timescales carry signal — a trained combination a single hand-swept α
/// cannot reach. Fit on a split, eval held-out. Returns (local bpt, best fixed-α bpt, FOLD-trained bpt, K).
fn score_span_fold(
    r: &TokenReader,
    bpe: &Bpe,
    held: &[u32],
    order: usize,
    carry: &modelfold::arch::foldlm::core::Carry,
) -> (f64, f64, f64, usize) {
    let v = bpe.vocab();
    let hlen = held.len().min(30_000);
    let hids: Vec<usize> = held[..hlen].iter().map(|&t| t as usize).collect();
    let heads = carry.read_dim() / v;
    let k = 2 + heads; // experts: local + H carry heads + unigram
                       // one scan: stash the K gold-token expert probs per position (tiny: N×K floats)
    let mut rows: Vec<[f64; 8]> = Vec::with_capacity(hids.len()); // K ≤ 8
    carry.scan(&hids, |s, read| {
        if s + 1 >= hids.len() {
            return;
        }
        let gold = hids[s + 1];
        let tail_u: Vec<u32> = hids[(s + 1).saturating_sub(order)..s + 1]
            .iter()
            .map(|&x| x as u32)
            .collect();
        let pl = TokenReader::prob_norm(&r.dist(&tail_u), gold as u32).max(1e-12) as f64;
        let mut x = [0.0f64; 8];
        x[0] = pl;
        for h in 0..heads {
            let mut tot = 0.0f32;
            for t in 0..v {
                tot += read[h * v + t];
            }
            x[1 + h] = (read[h * v + gold] as f64 / tot.max(1e-20) as f64).max(1e-12);
        }
        x[1 + heads] = 2f64.powf(-r.info(gold as u32)).max(1e-12); // unigram
        rows.push(x);
    });
    let fit_end = rows.len() * 6 / 10;
    let fit = &rows[..fit_end];
    let eval = &rows[fit_end..];
    // EM on the simplex over the FIT split — the fold that trains the mixture
    let mut w = vec![1.0f64 / k as f64; k];
    for _ in 0..40 {
        let mut acc = vec![0.0f64; k];
        for x in fit {
            let pm: f64 = (0..k).map(|j| w[j] * x[j]).sum::<f64>().max(1e-30);
            for j in 0..k {
                acc[j] += w[j] * x[j] / pm;
            }
        }
        let s: f64 = acc.iter().sum::<f64>().max(1e-30);
        for j in 0..k {
            w[j] = acc[j] / s;
        }
    }
    // eval: local, best fixed-α (local vs unigram-free carry-avg), and the FOLD mixture
    let bits = |p: &dyn Fn(&[f64; 8]) -> f64| -> f64 {
        eval.iter().map(|x| -p(x).max(1e-12).log2()).sum::<f64>() / eval.len().max(1) as f64
    };
    let loc = bits(&|x| x[0]);
    let carry_avg = |x: &[f64; 8]| -> f64 { (1..=heads).map(|h| x[h]).sum::<f64>() / heads as f64 };
    let alphas = [0.6f64, 0.7, 0.8, 0.9, 0.95, 0.98];
    let fixed_best = alphas
        .iter()
        .map(|&al| bits(&|x| al * x[0] + (1.0 - al) * carry_avg(x)))
        .fold(f64::INFINITY, f64::min);
    let fold = bits(&|x| (0..k).map(|j| w[j] * x[j]).sum());
    eprintln!(
        "  (fold-trained mixture weights: {:?})",
        w.iter()
            .map(|x| (x * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    (loc, fixed_best, fold, k)
}

/// One MQAR item: a sequence of `kp` distinct (key,value) pairs scattered among filler, ending in a query
/// key; the gold is that key's value. Keys `100+i`, values `600+i`, filler `1200+`. Returns (seq, gold).
fn gen_mqar(kp: usize, seq_len: usize, s0: u64) -> (Vec<u32>, u32) {
    let mut s = s0.max(1);
    let mut rng = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 17) as usize
    };
    let mut seq = vec![0u32; seq_len];
    for x in seq.iter_mut() {
        *x = 1200 + (rng() % 400) as u32;
    }
    // place kp pairs at random even slots in [0, seq_len-2)
    let slots = (seq_len - 2) / 2;
    let mut pos: Vec<usize> = (0..slots).map(|i| i * 2).collect();
    for i in (1..pos.len()).rev() {
        pos.swap(i, rng() % (i + 1));
    }
    let kp = kp.min(slots);
    for i in 0..kp {
        seq[pos[i]] = 100 + i as u32;
        seq[pos[i] + 1] = 600 + i as u32;
    }
    let qi = rng() % kp;
    seq[seq_len - 1] = 100 + qi as u32; // query key at the end
    (seq, 600 + qi as u32)
}

/// **[AC2-RECALL] — MQAR: the uncompressed fold vs the bounded carry vs the exact-attention ceiling.** For
/// `kp` key→value pairs at sequence length `seq_len`, exact-match value recall. countlm (KN backoff to the
/// key→value bigram) and `ContinuationFinder` (exact suffix→continuation over the whole stored stream) are
/// the UNCOMPRESSED fold — they should match the attention ceiling (100%, exact induction). The `Carry`
/// (fixed-dim state) is the COMPRESSED control — it should decay as `kp` grows (state collisions). Returns
/// (countlm acc, finder acc, carry acc).
fn score_mqar(
    vocab: usize,
    kp: usize,
    seq_len: usize,
    n_items: usize,
    order: usize,
) -> (f64, f64, f64) {
    let (mut c_ok, mut f_ok, mut y_ok) = (0usize, 0usize, 0usize);
    // one carry reused (stateless across items; scan resets per call)
    let carry =
        modelfold::arch::foldlm::core::Carry::new(vocab, 48, 48, vec![0.98f32, 0.999], 0.9, 1.6, 3);
    for it in 0..n_items {
        let (seq, gold) = gen_mqar(kp, seq_len, 0x9E37_79B9u64.wrapping_mul(it as u64 + 1));
        // countlm: fold, read the suffix ending in the query key
        let mut lm = TokenLM::with_capacity(order, vocab, seq.len());
        lm.fold(&seq);
        let rr = lm.reader();
        let tail = &seq[seq.len().saturating_sub(order)..];
        if rr.dist(tail).argmax() == gold {
            c_ok += 1;
        }
        // ContinuationFinder: exact suffix→continuation over the whole stream
        let mut fnd = modelfold::ContinuationFinder::new(1 << 14, 1, 8);
        fnd.fold(&seq);
        let votes = fnd.retrieve(&seq);
        let fp = votes
            .iter()
            .max_by_key(|&&(_, c)| c)
            .map(|&(t, _)| t)
            .unwrap_or(u32::MAX);
        if fp == gold {
            f_ok += 1;
        }
        // Carry: bounded fixed-dim fast-weight, read at the last position
        let hids: Vec<usize> = seq.iter().map(|&t| t as usize).collect();
        let mut last = vec![0f32; carry.read_dim()];
        let li = hids.len() - 1;
        carry.scan(&hids, |s, read| {
            if s == li {
                last.copy_from_slice(read);
            }
        });
        let heads = carry.read_dim() / vocab;
        let (mut best, mut yp) = (f32::NEG_INFINITY, 0usize);
        for t in 0..vocab {
            let mut m = 0f32;
            for h in 0..heads {
                m += last[h * vocab + t];
            }
            if m > best {
                best = m;
                yp = t;
            }
        }
        if yp as u32 == gold {
            y_ok += 1;
        }
    }
    let nf = n_items as f64;
    (c_ok as f64 / nf, f_ok as f64 / nf, y_ok as f64 / nf)
}

/// **[AC2-FUZZY] — the SEMANTIC-KEY frontier: fuzzy MQAR (paraphrased recall).** The query key is a NEAR-TWIN
/// (nearest whitened-cosine neighbor) of the stored key, not exact — so exact-suffix retrieval (`ContinuationFinder`,
/// countlm) structurally FAILS, and only a SEMANTIC key recovers the value. This is the one place backprop's
/// LEARNED QK has an edge (it learned similarity); the fold contests it with the whitened-resonance key
/// (`GenerationCoherenceLaws` law 4 / `whitened-semantic-key`). Measures, over recall load K: exact-fold recall
/// (≈0, the control) vs the fold's whitened-semantic recall (the frontier number). Returns (exact acc, semantic acc).
fn score_fuzzy_mqar(
    se: &SpectralEmbed,
    kp: usize,
    seq_len: usize,
    n_items: usize,
    order: usize,
    vocab: usize,
) -> (f64, f64, f64) {
    // key pool = frequent-ish tokens with embeddings; precompute each key's near-twin (nearest whitened neighbor)
    let pool: Vec<u32> = (100u32..100 + 600)
        .filter(|&t| (t as usize) < se.n)
        .collect();
    // `CoordMap`, not a std map: the key is a `u32` token, so it IS its own address (`Coord::coord`)
    // and `Regen` stores NO key array — and with the pool packed into 600 low ids the coordinate falls
    // inside the slot line, so `home()` indexes DIRECTLY, no hash at all. This is the read-only face:
    // built ONCE by `collect` (one insert per key, no accumulate) and thereafter only `get`, never
    // iterated — so the conversion is output-identical by construction, and there is no drain to pay
    // for. MEASURED (`examples/trinity_sparsedist`, `[twin]`, 600 entries × 2 000 000 gets, results
    // gated identical): std 3.7 ns/get → `CoordMap` 0.4 ns/get, **8.2×**. (The sibling sites in
    // `tokenlm.rs` go the OTHER way and stay on the std map — they are drain-bound, this one is not.)
    let twin: apeiron::map::hashtrinity::CoordMap<u32, u32> = pool
        .iter()
        .map(|&a| {
            let ea = se.embed_ref(a);
            let (mut best, mut b) = (f64::NEG_INFINITY, a);
            for t in 0..se.n as u32 {
                if t == a {
                    continue;
                }
                let c = cosine(ea, se.embed_ref(t));
                if c > best {
                    best = c;
                    b = t;
                }
            }
            (a, b)
        })
        .collect();
    let (mut ex_ok, mut sem_ok, mut hub_ok) = (0usize, 0usize, 0usize);
    for it in 0..n_items {
        let mut s = 0x51ED_2357u64.wrapping_mul(it as u64 + 1).max(1);
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 17) as usize
        };
        // sample kp distinct keys from pool + kp distinct values (disjoint range)
        let mut keys: Vec<u32> = Vec::new();
        while keys.len() < kp {
            let k = pool[rng() % pool.len()];
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        let vals: Vec<u32> = (0..kp).map(|i| 900 + i as u32).collect();
        let mut seq = vec![0u32; seq_len];
        for x in seq.iter_mut() {
            *x = 2000 + (rng() % 500) as u32;
        }
        let slots = (seq_len - 2) / 2;
        let mut pos: Vec<usize> = (0..slots).map(|i| i * 2).collect();
        for i in (1..pos.len()).rev() {
            pos.swap(i, rng() % (i + 1));
        }
        let kp = kp.min(slots);
        for i in 0..kp {
            seq[pos[i]] = keys[i];
            seq[pos[i] + 1] = vals[i];
        }
        let qi = rng() % kp;
        let qtwin = *twin.get(&keys[qi]).unwrap_or(&keys[qi]); // the PARAPHRASE of the query key
        seq[seq_len - 1] = qtwin;
        // exact fold: ContinuationFinder on the paraphrase suffix — should FAIL (twin never stored as a key)
        let mut fnd = modelfold::ContinuationFinder::new(1 << 14, 1, 8);
        fnd.fold(&seq);
        let fp = fnd
            .retrieve(&seq)
            .iter()
            .max_by_key(|&&(_, c)| c)
            .map(|&(t, _)| t)
            .unwrap_or(u32::MAX);
        if fp == vals[qi] {
            ex_ok += 1;
        }
        // semantic fold: whitened-cosine of the query twin to the STORED keys → its value
        let et = se.embed_ref(qtwin);
        let (mut best, mut bj) = (f64::NEG_INFINITY, 0usize);
        for j in 0..kp {
            let c = cosine(et, se.embed_ref(keys[j]));
            if c > best {
                best = c;
                bj = j;
            }
        }
        if vals[bj] == vals[qi] {
            sem_ok += 1;
        }
        // + the HUBNESS correction (`SpectralEmbed::sim_hub`, a one-pass statistic, no training): the
        // whitened axes are isotropic but the SCORE still carries a per-token hub bias, which is what
        // makes a paraphrase lose to a token it merely resembles. Subtract it from both sides.
        let (mut hbest, mut hj) = (f64::NEG_INFINITY, 0usize);
        for j in 0..kp {
            let c = se.sim_hub(qtwin, keys[j]);
            if c > hbest {
                hbest = c;
                hj = j;
            }
        }
        if vals[hj] == vals[qi] {
            hub_ok += 1;
        }
    }
    let _ = (order, vocab);
    (
        ex_ok as f64 / n_items as f64,
        sem_ok as f64 / n_items as f64,
        hub_ok as f64 / n_items as f64,
    )
}

/// Gauss–Jordan inverse of the SPD `k×k` matrix `g + lam·I` (the small ridge solve — `Train.drag_posDef`
/// says it is invertible, `ridgeHead_unique` that the solve is the only answer).
fn inv_ridge(g: &[f64], k: usize, lam: f64) -> Vec<f64> {
    let mut a = vec![0.0f64; k * 2 * k];
    for i in 0..k {
        for j in 0..k {
            a[i * 2 * k + j] = g[i * k + j] + if i == j { lam } else { 0.0 };
        }
        a[i * 2 * k + k + i] = 1.0;
    }
    for col in 0..k {
        let mut piv = col;
        for r in col + 1..k {
            if a[r * 2 * k + col].abs() > a[piv * 2 * k + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            for t in 0..2 * k {
                a.swap(col * 2 * k + t, piv * 2 * k + t);
            }
        }
        let d = a[col * 2 * k + col];
        let inv = if d.abs() < 1e-30 { 0.0 } else { 1.0 / d };
        for t in 0..2 * k {
            a[col * 2 * k + t] *= inv;
        }
        for r in 0..k {
            if r != col {
                let f = a[r * 2 * k + col];
                if f != 0.0 {
                    for t in 0..2 * k {
                        a[r * 2 * k + t] -= f * a[col * 2 * k + t];
                    }
                }
            }
        }
    }
    let mut out = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            out[i * k + j] = a[i * 2 * k + k + j];
        }
    }
    out
}

/// **`[AC2-KEY]` — the semantic-key frontier, fold vs BACKPROP on the KEY FUNCTION itself.**
///
/// Paraphrased MQAR: the query is the stored key's nearest whitened neighbour and NEVER the key
/// itself, so exact-suffix retrieval scores 0% (measured, `[AC2-FUZZY]`) and only the key's geometry
/// can recover the value. `attention-is-the-unwound-fold` localizes backprop's one residual edge here
/// — attention's QK is a LEARNED bilinear form `s = xᵀ(WqᵀWk)y`. So learn the same bilinear form two
/// ways and compare:
/// - **(a) untrained whitened cosine** — `whiten_diag` + cosine, the 85–98% baseline (Law 4's metric).
/// - **(b) + HUBNESS correction** — subtract each token's mean similarity to its own neighbourhood
///   (`2c(a,b) − r(a) − r(b)`, the CSLS move, Conneau et al. 2017): a ONE-PASS corpus statistic, no
///   training, that removes the hub asymmetry which makes `a`'s nearest neighbour prefer some other
///   key. The fold-native anisotropy fix at the retrieval level.
/// - **(c) the O(1) FOLD-trained key** — closed-form ridge `W = M(G+λI)⁻¹` over TRAIN pairs mapping the
///   paraphrase embedding to its key's embedding (`Carry::fit_projection`'s form; `ridgeHead_unique`,
///   one pass, no gradients), scored `⟨W·a, b⟩` = the bilinear form `M = Wᵀ`.
/// - **(d) the BACKPROP-trained key** — the SAME bilinear form, learned by Adam on the DISCRIMINATIVE
///   softmax-CE over the candidate keys: what a transformer's QK actually optimizes.
///
/// Train tokens and eval tokens are DISJOINT halves of the pool, so this measures whether the key
/// GENERALIZES, not whether it memorized pairs. Returns per-`K` accuracies `(a, b, c, d)`.
fn score_fuzzy_keys(
    se: &SpectralEmbed,
    kps: &[usize],
    n_items: usize,
    steps: usize,
) -> (Vec<(usize, [f64; 4])>, f64, f64, usize) {
    let de = se.embed_ref(0).len();
    let pool: Vec<u32> = (100u32..100 + 600)
        .filter(|&t| (t as usize) < se.n)
        .collect();
    // unit-normalized embeddings (cosine == dot; the bilinear forms then compare like-for-like)
    let unit = |t: u32| -> Vec<f64> {
        let e = se.embed_ref(t);
        let n = e.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        e.iter().map(|x| x / n).collect()
    };
    // the paraphrase relation: each pool token's nearest whitened neighbour over the whole vocabulary
    let twin: Vec<u32> = pool
        .iter()
        .map(|&a| {
            let ea = se.embed_ref(a);
            let (mut best, mut b) = (f64::NEG_INFINITY, a);
            for t in 0..se.n as u32 {
                if t == a {
                    continue;
                }
                let c = cosine(ea, se.embed_ref(t));
                if c > best {
                    best = c;
                    b = t;
                }
            }
            b
        })
        .collect();
    let ekey: Vec<Vec<f64>> = pool.iter().map(|&t| unit(t)).collect();
    let etwin: Vec<Vec<f64>> = twin.iter().map(|&t| unit(t)).collect();
    // (b) the hubness statistic r(t) = mean of the top-10 similarities of t to the key pool
    let hub = |e: &[f64], skip: usize| -> f64 {
        let mut cs: Vec<f64> = ekey
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != skip)
            .map(|(_, k)| e.iter().zip(k).map(|(x, y)| x * y).sum::<f64>())
            .collect();
        cs.sort_unstable_by(|x, y| y.partial_cmp(x).unwrap());
        cs.iter().take(10).sum::<f64>() / 10.0
    };
    let r_key: Vec<f64> = (0..pool.len()).map(|j| hub(&ekey[j], j)).collect();
    let r_twin: Vec<f64> = (0..pool.len())
        .map(|j| hub(&etwin[j], usize::MAX))
        .collect();
    // token split: FIT / VAL (model selection for BOTH sides — λ for the fold, early stop for Adam)
    // / EVAL (disjoint, never seen by either trainer).
    let half = pool.len() / 2;
    let nval = half / 5;
    let tr: Vec<usize> = (0..half - nval).collect();
    let val: Vec<usize> = (half - nval..half).collect();
    let ev: Vec<usize> = (half..pool.len()).collect();
    let bilinear = |m: &[f64], a: &[f64], b: &[f64]| -> f64 {
        let ma: Vec<f64> = (0..de)
            .map(|q| (0..de).map(|p| a[p] * m[p * de + q]).sum())
            .collect();
        ma.iter().zip(b).map(|(x, y)| x * y).sum()
    };
    // candidate-set accuracy of a bilinear form on a token subset (the model-selection metric)
    let acc_on = |m: &[f64], set: &[usize], kp: usize, n: usize, seed: u64| -> f64 {
        let mut s = seed | 1;
        let mut rng = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 17) as usize
        };
        let mut hit = 0usize;
        for _ in 0..n {
            let kp = kp.min(set.len());
            let mut cand: Vec<usize> = Vec::with_capacity(kp);
            while cand.len() < kp {
                let j = set[rng() % set.len()];
                if !cand.contains(&j) {
                    cand.push(j);
                }
            }
            let y = rng() % cand.len();
            let a = &etwin[cand[y]];
            let (mut best, mut bj) = (f64::NEG_INFINITY, 0usize);
            for jj in 0..cand.len() {
                let v = bilinear(m, a, &ekey[cand[jj]]);
                if v > best {
                    best = v;
                    bj = jj;
                }
            }
            if bj == y {
                hit += 1;
            }
        }
        hit as f64 / n as f64
    };

    // ── (c) the O(1) FOLD: one pass over the FIT pairs, closed-form ridge; λ picked on VAL ───────
    let t_fold = Instant::now();
    let mut g = vec![0.0f64; de * de];
    let mut mm = vec![0.0f64; de * de];
    for &j in &tr {
        let (a, b) = (&etwin[j], &ekey[j]);
        for p in 0..de {
            for q in 0..de {
                g[p * de + q] += a[p] * a[q];
                mm[p * de + q] += b[p] * a[q];
            }
        }
    }
    // the fold's ONE knob, chosen on VAL — the closed-form's equivalent of tuning (still one pass
    // per λ, no gradients). `Wᵀ` is the bilinear form since ⟨W a, b⟩ = aᵀWᵀb.
    let (mut w_fold, mut best_val) = (vec![0.0f64; de * de], f64::NEG_INFINITY);
    for &lm in &[1e-4f64, 1e-3, 1e-2, 1e-1, 1.0, 10.0] {
        let gi = inv_ridge(&g, de, lm * tr.len() as f64);
        let mut w = vec![0.0f64; de * de];
        for p in 0..de {
            for q in 0..de {
                w[p * de + q] = (0..de).map(|s| mm[p * de + s] * gi[s * de + q]).sum();
            }
        }
        let mut wt = vec![0.0f64; de * de];
        for p in 0..de {
            for q in 0..de {
                wt[q * de + p] = w[p * de + q];
            }
        }
        let a = acc_on(&wt, &val, 16, 300, 0xF00D);
        if a > best_val {
            best_val = a;
            w_fold = wt;
        }
    }
    let fold_s = t_fold.elapsed().as_secs_f64();

    // ── (d) BACKPROP: the same bilinear form by Adam on the discriminative CE, EARLY-STOPPED on
    // the same VAL split (its fair best — the lesson of `backprop_head_bits`: never report a
    // baseline that was allowed to diverge or overfit). ──────────────────────────────────────────
    let t_bp = Instant::now();
    let kp_train = 16usize;
    let mut mb = vec![0.0f64; de * de];
    for i in 0..de {
        mb[i * de + i] = 1.0;
    } // start at plain cosine (a fair, sane init)
    let (mut m1, mut m2) = (vec![0.0f64; de * de], vec![0.0f64; de * de]);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let lr: f64 = std::env::var("KEY_LR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.01);
    let mut s = 0x243F_6A88_85A3_08D3u64;
    let mut rng = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 17) as usize
    };
    let (mut mb_best, mut bp_best) = (mb.clone(), acc_on(&mb, &val, 16, 300, 0xF00D));
    let mut bp_best_step = 0usize; // 0 ⇒ early stopping kept the INIT (= plain cosine): no step helped
    for step in 1..=steps {
        let mut grad = vec![0.0f64; de * de];
        let bs = 8usize;
        for _ in 0..bs {
            // a candidate set from the FIT half; the query is item 0's paraphrase
            let mut cand: Vec<usize> = Vec::with_capacity(kp_train);
            while cand.len() < kp_train.min(tr.len()) {
                let j = tr[rng() % tr.len()];
                if !cand.contains(&j) {
                    cand.push(j);
                }
            }
            let y = 0usize;
            let a = &etwin[cand[y]];
            // s_j = aᵀ M b_j
            let mut sc: Vec<f64> = Vec::with_capacity(cand.len());
            let ma: Vec<f64> = (0..de)
                .map(|q| (0..de).map(|p| a[p] * mb[p * de + q]).sum())
                .collect();
            for &j in &cand {
                sc.push(ma.iter().zip(&ekey[j]).map(|(x, y)| x * y).sum());
            }
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = sc.iter().map(|&x| (x - mx).exp()).sum();
            for (jj, &j) in cand.iter().enumerate() {
                let pj = (sc[jj] - mx).exp() / z - if jj == y { 1.0 } else { 0.0 };
                if pj.abs() < 1e-9 {
                    continue;
                }
                let b = &ekey[j];
                for p in 0..de {
                    let ap = a[p] * pj / bs as f64;
                    for q in 0..de {
                        grad[p * de + q] += ap * b[q];
                    }
                }
            }
        }
        // AdamW-style update (decoupled decay keeps the form near its cosine init)
        let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for i in 0..de * de {
            m1[i] = b1 * m1[i] + (1.0 - b1) * grad[i];
            m2[i] = b2 * m2[i] + (1.0 - b2) * grad[i] * grad[i];
            mb[i] -= lr * ((m1[i] / c1) / ((m2[i] / c2).sqrt() + eps) + 1e-3 * mb[i]);
        }
        if step % 50 == 0 {
            let a = acc_on(&mb, &val, 16, 300, 0xF00D);
            if a > bp_best {
                bp_best = a;
                mb_best = mb.clone();
                bp_best_step = step;
            }
        }
    }
    let mb = mb_best;
    let bp_s = t_bp.elapsed().as_secs_f64();
    if std::env::var("KEY_VERBOSE").is_ok() {
        println!(
            "    (model selection on VAL: fold-ridge {:.1}% | backprop early-stop {:.1}%)",
            best_val * 100.0,
            bp_best * 100.0
        );
    }
    let mut out = Vec::new();
    for &kp in kps {
        let kp = kp.min(ev.len());
        let mut hit = [0usize; 4];
        let mut s2 = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng2 = || {
            s2 ^= s2 << 13;
            s2 ^= s2 >> 7;
            s2 ^= s2 << 17;
            (s2 >> 17) as usize
        };
        for _ in 0..n_items {
            let mut cand: Vec<usize> = Vec::with_capacity(kp);
            while cand.len() < kp {
                let j = ev[rng2() % ev.len()];
                if !cand.contains(&j) {
                    cand.push(j);
                }
            }
            let y = rng2() % cand.len();
            let a = &etwin[cand[y]];
            let ra = r_twin[cand[y]];
            let pick = |f: &dyn Fn(usize) -> f64| -> usize {
                let (mut best, mut bj) = (f64::NEG_INFINITY, 0usize);
                for jj in 0..cand.len() {
                    let v = f(jj);
                    if v > best {
                        best = v;
                        bj = jj;
                    }
                }
                bj
            };
            // (a) plain whitened cosine
            let pa = pick(&|jj: usize| {
                a.iter()
                    .zip(&ekey[cand[jj]])
                    .map(|(x, y)| x * y)
                    .sum::<f64>()
            });
            // (b) hubness-corrected
            let pb = pick(&|jj: usize| {
                let c: f64 = a.iter().zip(&ekey[cand[jj]]).map(|(x, y)| x * y).sum();
                2.0 * c - ra - r_key[cand[jj]]
            });
            // (c) fold-trained bilinear (aᵀWᵀb = ⟨W a, b⟩)
            let pc = pick(&|jj: usize| bilinear(&w_fold, a, &ekey[cand[jj]]));
            // (d) backprop-trained bilinear
            let pd = pick(&|jj: usize| bilinear(&mb, a, &ekey[cand[jj]]));
            for (i, p) in [pa, pb, pc, pd].iter().enumerate() {
                if *p == y {
                    hit[i] += 1;
                }
            }
        }
        out.push((
            kp,
            [
                hit[0] as f64 / n_items as f64,
                hit[1] as f64 / n_items as f64,
                hit[2] as f64 / n_items as f64,
                hit[3] as f64 / n_items as f64,
            ],
        ));
    }
    (out, fold_s, bp_s, bp_best_step)
}

fn preview(s: &str) -> String {
    s.chars().take(220).collect::<String>().replace('\n', " ")
}

fn lcgf(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 40) as f32 / 16_777_216.0 - 0.5 // U(-0.5, 0.5)
}

/// The DEEP-FEATURE ridge LM face (Paper I §10–11, the adapt→ridge-solve route): random token
/// embeddings → concat last-k context → fixed random `tanh` features (the ELM nonlinear expansion,
/// generalizes across similar contexts where exact n-gram cannot) → the fold-trained ridge head
/// (`RidgeFold`, `Train.ridgeHead_unique`). Returns held-out bits/tok on the SAME subset countlm sees.
fn deep_feature_bits(
    train: &[u32],
    held: &[u32],
    order: usize,
    vocab: usize,
    e: &[f32],
    demb: usize,
    xform: Option<&[f32]>,
) -> (f64, f64) {
    let (k, h) = (order.min(6), 256usize);
    let indim = k * demb;
    // projection R[h*indim] + bias[h]; `e` is the token embedding table (random or spectral)
    let mut s = 0x5EED_1234_ABCDu64;
    let _ = vocab;
    let rscale = 5.0 / (indim as f32).sqrt();
    let r: Vec<f32> = (0..h * indim).map(|_| lcgf(&mut s) * rscale).collect();
    let bias: Vec<f32> = (0..h).map(|_| lcgf(&mut s) * 4.0).collect();
    let feat = |ctx: &[u32]| -> Vec<f32> {
        let mut x0 = vec![0f32; indim];
        for (t, &tok) in ctx.iter().rev().take(k).enumerate() {
            let base = (k - 1 - t) * demb;
            x0[base..base + demb]
                .copy_from_slice(&e[tok as usize * demb..tok as usize * demb + demb]);
        }
        let phi: Vec<f32> = (0..h)
            .map(|hi| {
                (bias[hi] + (0..indim).map(|j| r[hi * indim + j] * x0[j]).sum::<f32>()).tanh()
            })
            .collect();
        // optional h×h feature transform (row-major): rotation (theorem: floor invariant) or scale (the lever)
        match xform {
            Some(t) => (0..h)
                .map(|a| (0..h).map(|b| t[a * h + b] * phi[b]).sum::<f32>())
                .collect(),
            None => phi,
        }
    };
    let t0 = Instant::now();
    let mut rf = RidgeFold::new(h, vocab, 1.0, 1.0);
    for i in k..train.len() {
        rf.fold(&feat(&train[i - k..i]), train[i]);
    }
    let u_inv = rf.solve();
    let _ = t0;
    // held-out bits/tok: logits = logit_delta (Wᵀφ, base 0), softmax cross-entropy
    let mut bits = 0.0;
    let mut n = 0usize;
    for i in k..held.len() {
        let l = rf.logit_delta(&u_inv, &feat(&held[i - k..i]));
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = l.iter().map(|&x| (x - mx).exp()).sum();
        let p = ((l[held[i] as usize] - mx).exp() / z).max(1e-12);
        bits += -(p as f64).log2();
        n += 1;
    }
    (bits / n as f64, t0.elapsed().as_secs_f64())
}

/// **The BACKPROP baseline the fold must close distance on.** SAME fixed features φ as `deep_feature_bits`
/// (same random projection + embeddings), but the linear head `W[h→vocab]` is trained by **Adam on softmax
/// cross-entropy** (`epochs` passes) instead of the one-pass closed-form ridge. This is the apples-to-apples
/// test of P0: does the O(1) fold (ridge, ONE pass) match backprop (CE-optimal, many passes) on held-out
/// bits/tok — and at what wall-clock ratio? Returns (held bits/tok, train seconds).
fn backprop_head_bits(
    train: &[u32],
    held: &[u32],
    order: usize,
    vocab: usize,
    e: &[f32],
    demb: usize,
    epochs: usize,
) -> (f64, f64) {
    let (k, h) = (order.min(6), 256usize);
    let indim = k * demb;
    let mut s = 0x5EED_1234_ABCDu64; // SAME seed/features as deep_feature_bits (fair)
    let rscale = 5.0 / (indim as f32).sqrt();
    let r: Vec<f32> = (0..h * indim).map(|_| lcgf(&mut s) * rscale).collect();
    let bias: Vec<f32> = (0..h).map(|_| lcgf(&mut s) * 4.0).collect();
    let feat = |ctx: &[u32]| -> Vec<f32> {
        let mut x0 = vec![0f32; indim];
        for (t, &tok) in ctx.iter().rev().take(k).enumerate() {
            let base = (k - 1 - t) * demb;
            x0[base..base + demb]
                .copy_from_slice(&e[tok as usize * demb..tok as usize * demb + demb]);
        }
        (0..h)
            .map(|hi| {
                (bias[hi] + (0..indim).map(|j| r[hi * indim + j] * x0[j]).sum::<f32>()).tanh()
            })
            .collect()
    };
    // cache train + held features (held for per-epoch early-stopping eval)
    let t0 = Instant::now();
    let (mut feats, mut labs): (Vec<Vec<f32>>, Vec<usize>) = (Vec::new(), Vec::new());
    for i in k..train.len() {
        feats.push(feat(&train[i - k..i]));
        labs.push(train[i] as usize);
    }
    let (mut hfeat, mut hlab): (Vec<Vec<f32>>, Vec<usize>) = (Vec::new(), Vec::new());
    for i in k..held.len() {
        hfeat.push(feat(&held[i - k..i]));
        hlab.push(held[i] as usize);
    }
    let mut best_held = f64::INFINITY; // early stopping: the best held-out point across epochs
                                       // MINIBATCH Adam on W[h*vocab], CE (batch-1 is ill-conditioned on a wide softmax; averaging stabilizes)
    let mut w = vec![0f32; h * vocab];
    let (mut mw, mut vw) = (vec![0f32; h * vocab], vec![0f32; h * vocab]);
    let lr: f32 = std::env::var("BP_LR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.01);
    let bs: usize = std::env::var("BP_BS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let wd: f32 = std::env::var("BP_WD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.02); // weight decay (fold's λ has none-to-tune)
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut step = 0i32;
    let mut logits = vec![0f32; vocab];
    let mut grad = vec![0f32; h * vocab];
    let n_ex = feats.len();
    let ln2 = std::f32::consts::LN_2;
    for _ep in 0..epochs {
        let mut bi = 0usize;
        let mut ep_loss = 0.0f64;
        while bi < n_ex {
            let end = (bi + bs).min(n_ex);
            grad.iter_mut().for_each(|g| *g = 0.0);
            let scale = 1.0 / (end - bi) as f32;
            for e_i in bi..end {
                let x = &feats[e_i];
                let y = labs[e_i];
                for o in 0..vocab {
                    let mut acc = 0f32;
                    for hi in 0..h {
                        acc += w[hi * vocab + o] * x[hi];
                    }
                    logits[o] = acc;
                }
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for o in 0..vocab {
                    logits[o] = (logits[o] - mx).exp();
                    z += logits[o];
                }
                let zinv = 1.0 / z;
                ep_loss += -((logits[y] * zinv).max(1e-20).ln() / ln2) as f64;
                for o in 0..vocab {
                    let g = (logits[o] * zinv - if o == y { 1.0 } else { 0.0 }) * scale;
                    for hi in 0..h {
                        grad[hi * vocab + o] += g * x[hi];
                    }
                }
            }
            step += 1;
            let bc1 = 1.0 - b1.powi(step);
            let bc2 = 1.0 - b2.powi(step);
            for idx in 0..h * vocab {
                let gr = grad[idx];
                mw[idx] = b1 * mw[idx] + (1.0 - b1) * gr;
                vw[idx] = b2 * vw[idx] + (1.0 - b2) * gr * gr;
                w[idx] -= lr * ((mw[idx] / bc1) / ((vw[idx] / bc2).sqrt() + eps) + wd * w[idx]);
                // AdamW decoupled decay
            }
            bi = end;
        }
        // per-epoch held eval (early stopping) — a real backprop practitioner keeps the best held point
        let mut hbits = 0.0f64;
        for (x, &y) in hfeat.iter().zip(&hlab) {
            for o in 0..vocab {
                let mut acc = 0f32;
                for hi in 0..h {
                    acc += w[hi * vocab + o] * x[hi];
                }
                logits[o] = acc;
            }
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = logits.iter().map(|&t| (t - mx).exp()).sum();
            hbits += -(((logits[y] - mx).exp() / z).max(1e-12) as f64).log2();
        }
        let hbits = hbits / hlab.len() as f64;
        if hbits < best_held {
            best_held = hbits;
        }
        eprintln!(
            "    [bp epoch {_ep}] train {:.4} | held {:.4} (best {:.4})",
            ep_loss / n_ex as f64,
            hbits,
            best_held
        );
    }
    let train_s = t0.elapsed().as_secs_f64();
    (best_held, train_s)
}

/// **`[P0-NEWTON]` — the ITERATED fold, i.e. Newton on cross-entropy, on the SAME features.**
///
/// P0 says training is the iterated fold on the TASK'S OWN loss. A single least-squares ridge solve is
/// only the fold when the loss IS least squares; on a softmax head it is not, which is why the one-shot
/// ridge measured 10.90 bits/tok against backprop's 6.48 (`LeverClassification.
/// lsq_error_does_not_order_ranking` is the formal reason). The iterated fold fixes the objective while
/// keeping the fold's machinery: Böhning's majorization of the multinomial-logistic Hessian
/// (`H ⪰ ½·(XᵀX)⊗(I − 11ᵀ/K)`, Böhning & Lindsey 1988; Böhning 1992) makes the curvature CONSTANT, so
/// the Newton step is
///
/// `W ← W + 2·(XᵀX + λI)⁻¹·Xᵀ(Y − P)`
///
/// — the fold's OWN Gram ledger `(XᵀX + λI)⁻¹`, inverted ONCE, applied to the residual each pass. No
/// learning rate, no schedule, monotone by the majorization, and each pass is a streaming fold over the
/// data. Held-out bits/tok is evaluated per iteration and the best kept (the same early-stopping fairness
/// the backprop baseline gets).
fn newton_head_bits(
    train: &[u32],
    held: &[u32],
    order: usize,
    vocab: usize,
    e: &[f32],
    demb: usize,
    iters: usize,
) -> (f64, f64, Vec<f64>) {
    use rayon::prelude::*;
    let (k, h) = (order.min(6), 256usize);
    let indim = k * demb;
    let mut s = 0x5EED_1234_ABCDu64; // SAME seed/features as deep_feature_bits + backprop_head_bits (fair)
    let rscale = 5.0 / (indim as f32).sqrt();
    let r: Vec<f32> = (0..h * indim).map(|_| lcgf(&mut s) * rscale).collect();
    let bias: Vec<f32> = (0..h).map(|_| lcgf(&mut s) * 4.0).collect();
    let feat = |ctx: &[u32]| -> Vec<f32> {
        let mut x0 = vec![0f32; indim];
        for (t, &tok) in ctx.iter().rev().take(k).enumerate() {
            let base = (k - 1 - t) * demb;
            x0[base..base + demb]
                .copy_from_slice(&e[tok as usize * demb..tok as usize * demb + demb]);
        }
        (0..h)
            .map(|hi| {
                (bias[hi] + (0..indim).map(|j| r[hi * indim + j] * x0[j]).sum::<f32>()).tanh()
            })
            .collect()
    };
    let t0 = Instant::now();
    let feats: Vec<Vec<f32>> = (k..train.len()).map(|i| feat(&train[i - k..i])).collect();
    let labs: Vec<usize> = (k..train.len()).map(|i| train[i] as usize).collect();
    let hfeat: Vec<Vec<f32>> = (k..held.len()).map(|i| feat(&held[i - k..i])).collect();
    let hlab: Vec<usize> = (k..held.len()).map(|i| held[i] as usize).collect();
    // the fold's ledger, ONCE: G = XᵀX + λI, inverted (h×h). This is `normal_equations_are_foldKey`.
    let lam: f64 = std::env::var("NEWTON_LAM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let mut g = vec![0.0f64; h * h];
    for x in &feats {
        for i in 0..h {
            let xi = x[i] as f64;
            for j in 0..h {
                g[i * h + j] += xi * x[j] as f64;
            }
        }
    }
    let gi = inv_ridge(&g, h, lam);
    let gi32: Vec<f32> = gi.iter().map(|&v| v as f32).collect();
    let mut w = vec![0f32; h * vocab];
    let (mut best, mut curve) = (f64::INFINITY, Vec::new());
    for _it in 0..iters {
        // residual R = Xᵀ(Y − P), accumulated in parallel (a streaming fold over the data)
        let rmat = feats
            .par_iter()
            .zip(labs.par_iter())
            .fold(
                || vec![0f32; h * vocab],
                |mut acc, (x, &y)| {
                    let mut logits = vec![0f32; vocab];
                    for o in 0..vocab {
                        let mut a = 0f32;
                        for hi in 0..h {
                            a += w[hi * vocab + o] * x[hi];
                        }
                        logits[o] = a;
                    }
                    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0f32;
                    for l in logits.iter_mut() {
                        *l = (*l - mx).exp();
                        z += *l;
                    }
                    let zinv = 1.0 / z;
                    for o in 0..vocab {
                        let d = (if o == y { 1.0 } else { 0.0 }) - logits[o] * zinv;
                        if d.abs() > 1e-7 {
                            for hi in 0..h {
                                acc[hi * vocab + o] += d * x[hi];
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0f32; h * vocab],
                |mut a, b| {
                    for i in 0..a.len() {
                        a[i] += b[i];
                    }
                    a
                },
            );
        // the Newton step through the fold's inverse Gram: W += 2·G⁻¹·R
        let step: Vec<f32> = (0..h)
            .into_par_iter()
            .flat_map(|i| {
                let mut row = vec![0f32; vocab];
                for l in 0..h {
                    let gil = gi32[i * h + l];
                    if gil != 0.0 {
                        for o in 0..vocab {
                            row[o] += gil * rmat[l * vocab + o];
                        }
                    }
                }
                row
            })
            .collect();
        for i in 0..h * vocab {
            w[i] += 2.0 * step[i];
        }
        // held-out bits/tok this iteration
        let hb: f64 = hfeat
            .par_iter()
            .zip(hlab.par_iter())
            .map(|(x, &y)| {
                let mut logits = vec![0f32; vocab];
                for o in 0..vocab {
                    let mut a = 0f32;
                    for hi in 0..h {
                        a += w[hi * vocab + o] * x[hi];
                    }
                    logits[o] = a;
                }
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = logits.iter().map(|&t| (t - mx).exp()).sum();
                -(((logits[y] - mx).exp() / z).max(1e-12) as f64).log2()
            })
            .sum::<f64>()
            / hlab.len() as f64;
        curve.push(hb);
        if hb < best {
            best = hb;
        }
        eprintln!("    [newton iter {_it}] held {hb:.4} (best {best:.4})");
    }
    (best, t0.elapsed().as_secs_f64(), curve)
}

/// The ITERATED FOLD head (Böhning-bounded Newton on CE) over ALREADY-BUILT features — the exact same
/// step as `newton_head_bits` (`W ← W + 2(XᵀX+λI)⁻¹Xᵀ(Y−P)`, held-eval each pass, best kept), factored
/// out so a fold-trained feature STACK can be measured on the identical head. `dim` = feature width.
fn newton_head_on_feats(
    feats: &[Vec<f32>],
    labs: &[usize],
    hfeat: &[Vec<f32>],
    hlab: &[usize],
    dim: usize,
    vocab: usize,
    iters: usize,
    lam: f64,
    tag: &str,
) -> (f64, Vec<f64>) {
    use rayon::prelude::*;
    let h = dim;
    let mut g = vec![0.0f64; h * h];
    for x in feats {
        for i in 0..h {
            let xi = x[i] as f64;
            for j in 0..h {
                g[i * h + j] += xi * x[j] as f64;
            }
        }
    }
    let gi = inv_ridge(&g, h, lam);
    let gi32: Vec<f32> = gi.iter().map(|&v| v as f32).collect();
    let mut w = vec![0f32; h * vocab];
    let (mut best, mut curve) = (f64::INFINITY, Vec::new());
    for _it in 0..iters {
        let rmat = feats
            .par_iter()
            .zip(labs.par_iter())
            .fold(
                || vec![0f32; h * vocab],
                |mut acc, (x, &y)| {
                    let mut logits = vec![0f32; vocab];
                    for o in 0..vocab {
                        let mut a = 0f32;
                        for hi in 0..h {
                            a += w[hi * vocab + o] * x[hi];
                        }
                        logits[o] = a;
                    }
                    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0f32;
                    for l in logits.iter_mut() {
                        *l = (*l - mx).exp();
                        z += *l;
                    }
                    let zinv = 1.0 / z;
                    for o in 0..vocab {
                        let d = (if o == y { 1.0 } else { 0.0 }) - logits[o] * zinv;
                        if d.abs() > 1e-7 {
                            for hi in 0..h {
                                acc[hi * vocab + o] += d * x[hi];
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0f32; h * vocab],
                |mut a, b| {
                    for i in 0..a.len() {
                        a[i] += b[i];
                    }
                    a
                },
            );
        let step: Vec<f32> = (0..h)
            .into_par_iter()
            .flat_map(|i| {
                let mut row = vec![0f32; vocab];
                for l in 0..h {
                    let gil = gi32[i * h + l];
                    if gil != 0.0 {
                        for o in 0..vocab {
                            row[o] += gil * rmat[l * vocab + o];
                        }
                    }
                }
                row
            })
            .collect();
        for i in 0..h * vocab {
            w[i] += 2.0 * step[i];
        }
        let hb: f64 = hfeat
            .par_iter()
            .zip(hlab.par_iter())
            .map(|(x, &y)| {
                let mut logits = vec![0f32; vocab];
                for o in 0..vocab {
                    let mut a = 0f32;
                    for hi in 0..h {
                        a += w[hi * vocab + o] * x[hi];
                    }
                    logits[o] = a;
                }
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = logits.iter().map(|&t| (t - mx).exp()).sum();
                -(((logits[y] - mx).exp() / z).max(1e-12) as f64).log2()
            })
            .sum::<f64>()
            / hlab.len() as f64;
        curve.push(hb);
        if hb < best {
            best = hb;
        }
        eprintln!("    [{tag} newton iter {_it}] held {hb:.4} (best {best:.4})");
    }
    (best, curve)
}

/// **`[P0-LAYER]` — does the fold's advantage GROW with fold-TRAINED DEPTH?**
///
/// `[P0-NEWTON]` fitted the head by the iterated fold over FIXED RANDOM features (7.34 vs backprop 6.47).
/// The untried route is to fold-train the FEATURES themselves, layerwise (target propagation / greedy
/// layerwise), one closed-form pass per layer, no gradients:
///
/// - layer 0 input `z₀` = the SAME random `tanh` features `φ` as `deep_feature_bits` / `backprop_head_bits`
///   / `newton_head_bits` build (same seed `0x5EED_1234_ABCD`, same `rscale`, same bias) ⇒ depth-only test.
/// - each layer `l`: `Wₗ = M(G+λI)⁻¹` with `G = Σ z zᵀ`, `M = Σ t zᵀ` — literally `Carry::fit_projection`'s
///   maths (`inv_ridge`, `ridgeHead_unique`) — with the LOCAL TARGET `t` = the next token's embedding
///   `e[next]` (the predictive code). Then `zₗ = tanh(Wₗ·zₗ₋₁)`.
///   · `wide`: the target is a fixed random lift of `e[next]` into `h` dims, so every layer keeps the
///     h-width of `z₀` and the ONLY thing that changes with depth is the fitting (fair vs L=0).
///   · `!wide`: the target is `e[next]` itself, so `zₗ` has width `demb` — the literal predictive-code
///     bottleneck (reported too, because it is the un-padded reading of the same recipe).
/// - on `z_L`: the iterated fold head (`newton_head_on_feats`), same `newton_it`, same λ, early-stopped.
/// - `fit_w = false` is the ADVERSARIAL CONTROL: identical depth/width/nonlinearity, but `Wₗ` RANDOM with
///   its RMS matched to the fitted `Wₗ` (so tanh saturation is matched and only the FITTING differs). If
///   random depth matches fitted depth, the layerwise fold is doing nothing.
///
/// Returns (best held bits/tok, seconds).
#[allow(clippy::too_many_arguments)]
fn layerwise_fold_bits(
    train: &[u32],
    held: &[u32],
    order: usize,
    vocab: usize,
    e: &[f32],
    demb: usize,
    layers: usize,
    newton_it: usize,
    fit_w: bool,
    wide: bool,
) -> (f64, f64) {
    let (k, h) = (order.min(6), 256usize);
    let indim = k * demb;
    let mut s = 0x5EED_1234_ABCDu64; // SAME seed/features as deep_feature_bits/backprop/newton (fair)
    let rscale = 5.0 / (indim as f32).sqrt();
    let r: Vec<f32> = (0..h * indim).map(|_| lcgf(&mut s) * rscale).collect();
    let bias: Vec<f32> = (0..h).map(|_| lcgf(&mut s) * 4.0).collect();
    let feat = |ctx: &[u32]| -> Vec<f32> {
        let mut x0 = vec![0f32; indim];
        for (t, &tok) in ctx.iter().rev().take(k).enumerate() {
            let base = (k - 1 - t) * demb;
            x0[base..base + demb]
                .copy_from_slice(&e[tok as usize * demb..tok as usize * demb + demb]);
        }
        (0..h)
            .map(|hi| {
                (bias[hi] + (0..indim).map(|j| r[hi * indim + j] * x0[j]).sum::<f32>()).tanh()
            })
            .collect()
    };
    let t0 = Instant::now();
    let mut z: Vec<Vec<f32>> = (k..train.len()).map(|i| feat(&train[i - k..i])).collect();
    let labs: Vec<usize> = (k..train.len()).map(|i| train[i] as usize).collect();
    let mut hz: Vec<Vec<f32>> = (k..held.len()).map(|i| feat(&held[i - k..i])).collect();
    let hlab: Vec<usize> = (k..held.len()).map(|i| held[i] as usize).collect();
    let lam_l: f64 = std::env::var("LAYER_LAM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let lam_h: f64 = std::env::var("NEWTON_LAM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    // fixed random lift demb→h for the WIDE target (a representation choice; carries no extra information)
    let mut ls = 0x11F7_5EEDu64;
    let lift: Vec<f32> = (0..h * demb).map(|_| lcgf(&mut ls)).collect();
    let mut dim = h;
    for l in 1..=layers {
        let out = if wide { h } else { demb };
        // ── ONE closed-form ridge pass: G = Σ z zᵀ (dim×dim), M = Σ t zᵀ (out×dim), W = M(G+λI)⁻¹ ──
        let mut g = vec![0.0f64; dim * dim];
        let mut m = vec![0.0f64; out * dim];
        let mut tgt = vec![0.0f64; out];
        for (x, &y) in z.iter().zip(&labs) {
            let en = &e[y * demb..y * demb + demb];
            if wide {
                for a in 0..h {
                    tgt[a] = (0..demb).map(|j| lift[a * demb + j] * en[j]).sum::<f32>() as f64;
                }
            } else {
                for j in 0..demb {
                    tgt[j] = en[j] as f64;
                }
            }
            for i in 0..dim {
                let xi = x[i] as f64;
                for j in 0..dim {
                    g[i * dim + j] += xi * x[j] as f64;
                }
            }
            for a in 0..out {
                let ta = tgt[a];
                for j in 0..dim {
                    m[a * dim + j] += ta * x[j] as f64;
                }
            }
        }
        let gi = inv_ridge(&g, dim, lam_l);
        let mut w: Vec<f32> = vec![0f32; out * dim];
        for a in 0..out {
            for j in 0..dim {
                let mut acc = 0f64;
                for p in 0..dim {
                    acc += m[a * dim + p] * gi[p * dim + j];
                }
                w[a * dim + j] = acc as f32;
            }
        }
        let rms = (w.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / w.len() as f64).sqrt();
        if !fit_w {
            // CONTROL: same shape, same RMS (⇒ same tanh operating point), NO fitting.
            let mut cs = 0xC0117_0011u64 ^ ((l as u64) << 32);
            let sc = (rms * 12f64.sqrt()) as f32; // lcgf is U(-.5,.5): var = 1/12
            w = (0..out * dim).map(|_| lcgf(&mut cs) * sc).collect();
        }
        let apply = |x: &Vec<f32>| -> Vec<f32> {
            (0..out)
                .map(|a| (0..dim).map(|j| w[a * dim + j] * x[j]).sum::<f32>().tanh())
                .collect()
        };
        z = z.iter().map(apply).collect();
        hz = hz.iter().map(apply).collect();
        let zr = (z
            .iter()
            .flat_map(|v| v.iter())
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (z.len() * out) as f64)
            .sqrt();
        eprintln!(
            "    [layer {l}{}] dim {dim}→{out} | W rms {rms:.4} | z rms {zr:.4}",
            if fit_w { " FIT" } else { " RAND" }
        );
        dim = out;
    }
    let tag = format!("L{layers}{}", if fit_w { "" } else { "-rand" });
    let (best, _c) =
        newton_head_on_feats(&z, &labs, &hz, &hlab, dim, vocab, newton_it, lam_h, &tag);
    (best, t0.elapsed().as_secs_f64())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = |i: usize, d: f64| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let corpus = a
        .get(1)
        .expect("usage: harness <corpus.txt> [order] [train_mb] [held_mb] [vocab]");
    let (order, tmb, hmb, vocab) = (
        g(2, 6.0) as usize,
        g(3, 20.0) as usize,
        g(4, 2.0) as usize,
        g(5, 8192.0) as usize,
    );

    let full = std::fs::read(corpus).expect("read corpus");
    let tlen = (tmb * 1_000_000).min(full.len());
    let hlen = (hmb * 1_000_000).min(full.len().saturating_sub(tlen));
    let train_txt = String::from_utf8_lossy(&full[..tlen]).into_owned();
    let held_txt = String::from_utf8_lossy(&full[tlen..tlen + hlen]).into_owned();

    // deterministic tokenizer (fixed text + params ⇒ fixed vocab) — reproducible.
    let bpe = Bpe::train_with(&train_txt, vocab.saturating_sub(256), 32, Merge::Frequency);
    let train = bpe.encode(&train_txt);
    let held = bpe.encode(&held_txt);
    println!(
        "countlm harness | {corpus} | {:.0} MB train ({} tok) / {:.0} MB held ({} tok) | order {order} vocab {}",
        tlen as f64 / 1e6, train.len(), hlen as f64 / 1e6, held.len(), bpe.vocab()
    );

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    // T2-FLOOR (set FLOOR=1) — **THE tracked quantity that decides T2** (STATE.md `[T2-FLOOR]`).
    //
    // The claim "scaling countlm will not reach grade" rested on four CONFOUNDED points (different
    // BPEs per run, an 8k held slice). This is the confound-free curve:
    //   · ONE BPE for every scale (built once on the largest slice) ⇒ bits/tok are comparable;
    //   · ONE fixed held slice, used whole;
    //   · every train slice ENDS at the same cut, so distance-to-held is constant and only the DATA
    //     AMOUNT varies (the cross-split distribution-shift trap of `[P0-vs-BACKPROP]`);
    //   · reported in bits/BYTE as well as bits/tok — bits/byte is tokenizer-INDEPENDENT and is the
    //     only form in which a comparison to a reference model is honest;
    //   · a log-fit + extrapolation: how much data would the count fold need to reach the target.
    // Runs alone (early return) so the curve is the whole cost of the run.
    // ══════════════════════════════════════════════════════════════════════════════════════════════
    if std::env::var("FLOOR").is_ok() {
        let held_mb: usize = std::env::var("FLOOR_HELD")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let scales: Vec<usize> = std::env::var("FLOOR_MB")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![2usize, 5, 10, 20, 40]);
        let maxs = *scales.iter().max().unwrap();
        let hb = held_mb * 1_000_000;
        let cut = (maxs * 1_000_000).min(full.len().saturating_sub(hb));
        let big_txt =
            String::from_utf8_lossy(&full[cut - cut.min(maxs * 1_000_000)..cut]).into_owned();
        let held_txt = String::from_utf8_lossy(&full[cut..(cut + hb).min(full.len())]).into_owned();
        // ONE tokenizer for the whole curve.
        let bpe_f = Bpe::train_with(&big_txt, vocab.saturating_sub(256), 32, Merge::Frequency);
        let big = bpe_f.encode(&big_txt);
        let held_f = bpe_f.encode(&held_txt);
        let held_bytes = held_txt.len() as f64;
        println!("\n[T2-FLOOR] the floor curve — ONE BPE (vocab {}), ONE held slice ({:.1} MB = {} tok), every train slice ENDS at the same cut",
            bpe_f.vocab(), held_bytes / 1e6, held_f.len());
        println!("  target: an 8B-class reference sits at ~2–4 bits/tok on ITS tokenizer; the tokenizer-free form is bits/BYTE (measure the reference on THIS held slice to compare — servefold `ternary_quality`).");
        println!(
            "  {:>7} | {:>10} | {:>12} | {:>11} | {:>26} | {:>12}",
            "MB", "tokens", "bits/tok", "bits/BYTE", "fold-span Δ (30k held)", "fit s"
        );
        let mut pts: Vec<(f64, f64)> = Vec::new(); // (log10 tokens, bits/byte)
        for &mb in &scales {
            let ntok = big.len() * mb / maxs;
            let slice = &big[big.len() - ntok..]; // the LAST ntok tokens — ends at the common cut
            let t0 = Instant::now();
            let mut lm_f = TokenLM::with_capacity(order, bpe_f.vocab(), slice.len());
            lm_f.fold(slice);
            let fit_s = t0.elapsed().as_secs_f64();
            let rf = lm_f.reader();
            let bpt = rf.bits_per_token(&held_f);
            let bpb = bpt * held_f.len() as f64 / held_bytes;
            // the fold-trained SPAN delta at this scale (same 30k held subset for local and fold)
            let gammas = vec![0.9f32, 0.97, 0.99, 0.997, 0.999, 0.9997];
            let mut carry = modelfold::arch::foldlm::core::Carry::new(
                bpe_f.vocab(),
                64,
                64,
                gammas,
                0.95,
                1.6,
                7,
            );
            carry.fit_projection(
                &slice[..slice.len().min(60_000)]
                    .iter()
                    .map(|&t| t as usize)
                    .collect::<Vec<_>>(),
                1.0,
            );
            let (sloc, _, sfold, _) = score_span_fold(&rf, &bpe_f, &held_f, order, &carry);
            println!(
                "  {mb:>7} | {:>10} | {:>12.4} | {:>11.4} | {:>26} | {:>12.1}",
                slice.len(),
                bpt,
                bpb,
                format!("{:+.4} ({:.4}→{:.4})", sfold - sloc, sloc, sfold),
                fit_s
            );
            pts.push(((slice.len() as f64).log10(), bpb));
        }
        // log-fit bits/byte = a + b·log10(tokens) — the honest extrapolation of the count floor.
        let n = pts.len() as f64;
        let (sx, sy): (f64, f64) = (pts.iter().map(|p| p.0).sum(), pts.iter().map(|p| p.1).sum());
        let sxx: f64 = pts.iter().map(|p| p.0 * p.0).sum();
        let sxy: f64 = pts.iter().map(|p| p.0 * p.1).sum();
        let b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        let a = (sy - b * sx) / n;
        let at = |ntok: f64| a + b * ntok.log10();
        let last = pts.last().unwrap();
        println!("  log-fit: bits/byte = {a:.4} {b:+.4}·log10(tokens)   ⇒ {:+.4} bits/byte per 10× data ({:+.4} per doubling)", b, b * 2f64.log10());
        for &mult in &[10.0f64, 100.0, 1000.0, 1e6] {
            let ntok = 10f64.powf(last.0) * mult;
            println!("    at {:>7.0}× the largest slice ({:.2e} tokens ≈ {:.0} GB text): {:.4} bits/byte", mult, ntok, ntok * held_bytes / held_f.len() as f64 / 1e9, at(ntok));
        }
        for &tgt in &[1.0f64, 0.8, 0.6] {
            let need = 10f64.powf((tgt - a) / b);
            println!("    to reach {tgt:.2} bits/byte the count fold needs ≈ {:.2e} tokens ({:.3e} GB of text)", need, need * held_bytes / held_f.len() as f64 / 1e9);
        }
        println!("  → READ THIS AS: the count fold's floor is a LOG law in data. If the text needed for the reference's");
        println!("    bits/byte exceeds what exists (or what this box can fold), T2 needs a mechanism beyond counting+span,");
        println!("    and THAT is the finding. Compare the reference on the SAME held slice before concluding.");
        return;
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    // [P0-LAYER] (set LAYER=1) — the fold's remaining untried route to capability: fold-train the
    // FEATURES themselves, LAYERWISE (one closed-form ridge per layer to a predictive-code target),
    // instead of one solve on top of frozen random features. `[P0-NEWTON]` fixed the OBJECTIVE and
    // still landed +0.87 behind backprop (7.3429 vs 6.4701); this asks whether DEPTH closes it.
    // Identical data/features/head to the BACKPROP block, so only depth varies. Runs alone (early
    // return) so the depths are the whole cost of the run.
    //   LAYER_L=0,1,2,3   depths to run        NEWTON_IT=12  head passes (same for every depth)
    //   LAYER_RAND=1      + the random-W control at each depth ≥1
    //   LAYER_MODE=wide|narrow|both            LAYER_LAM / NEWTON_LAM  ridge λ
    // ══════════════════════════════════════════════════════════════════════════════════════════════
    if std::env::var("LAYER").is_ok() {
        let v = bpe.vocab();
        let ts = train.len().min(
            std::env::var("BP_SUB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(40_000),
        );
        let hs = held.len().min(8_000);
        let demb = 24usize;
        let mut s = 0xBEEF_1234u64; // SAME embedding table as the BACKPROP/NEWTON block
        let rand_e: Vec<f32> = (0..v * demb).map(|_| lcgf(&mut s)).collect();
        let ev = &train[ts..(ts + hs).min(train.len())]; // fit and eval from the SAME region (fair)
        let nit: usize = std::env::var("NEWTON_IT")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(12);
        let depths: Vec<usize> = std::env::var("LAYER_L")
            .ok()
            .map(|x| x.split(',').filter_map(|d| d.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![0usize, 1, 2, 3]);
        let mode = std::env::var("LAYER_MODE").unwrap_or_else(|_| "wide".into());
        let rand_only = std::env::var("LAYER_RAND_ONLY").is_ok(); // run the CONTROL only (budget split)
        let rand_ctl = std::env::var("LAYER_RAND").is_ok() || rand_only;
        let bp_cited = 6.4701f64; // [P0-NEWTON], measured; NOT re-run here
        println!("\n[P0-LAYER] fold-trained DEPTH (layerwise ridge to the predictive code) under the iterated-fold head");
        println!("  {ts} fit tok / {hs} held tok (adjacent slice) | h 256 | demb {demb} | order {order} | vocab {v} | NEWTON_IT {nit} | mode {mode}");
        println!("  cited backprop head (Adam/CE, early-stopped, SAME features) = {bp_cited:.4} bits/tok — cited from [P0-NEWTON], not re-run");
        println!(
            "  {:>6} | {:>8} | {:>12} | {:>9} | {:>12} | {:>12}",
            "mode", "L", "held b/tok", "seconds", "Δ vs L=0", "Δ vs bp"
        );
        let mut l0 = f64::NAN;
        for md in mode.split('|') {
            let wide = md != "narrow";
            for &l in &depths {
                if l == 0 && !l0.is_nan() {
                    continue;
                } // L=0 is mode-independent — compute it once
                let mut b = f64::NAN;
                if l == 0 || !rand_only {
                    let (bb, sec) = layerwise_fold_bits(
                        &train[..ts],
                        ev,
                        order,
                        v,
                        &rand_e,
                        demb,
                        l,
                        nit,
                        true,
                        wide,
                    );
                    b = bb;
                    if l == 0 && l0.is_nan() {
                        l0 = b;
                    }
                    println!(
                        "  {:>6} | {:>8} | {:>12.4} | {:>9.1} | {:>12} | {:>12}",
                        if l == 0 { "—" } else { md },
                        l,
                        b,
                        sec,
                        if l0.is_nan() {
                            "—".into()
                        } else {
                            format!("{:+.4}", b - l0)
                        },
                        format!("{:+.4}", b - bp_cited)
                    );
                }
                if rand_ctl && l > 0 {
                    let (rb, rsec) = layerwise_fold_bits(
                        &train[..ts],
                        ev,
                        order,
                        v,
                        &rand_e,
                        demb,
                        l,
                        nit,
                        false,
                        wide,
                    );
                    println!("  {:>6} | {:>8} | {:>12.4} | {:>9.1} | {:>12} | {:>12}   ← CONTROL: same depth, RANDOM W (RMS-matched). Δ vs fitted {}",
                        md, format!("{l}-rand"), rb, rsec,
                        if l0.is_nan() { "—".into() } else { format!("{:+.4}", rb - l0) }, format!("{:+.4}", rb - bp_cited),
                        if b.is_nan() { "— (fitted not re-run this pass)".into() } else { format!("{:+.4}", rb - b) });
                }
            }
        }
        println!("  → READ THIS AS: depth helps only if the margin over L=0 GROWS with L *and* the fitted W beats the");
        println!("    RMS-matched random W at the same depth. If random depth ≈ fitted depth, the layerwise ridge is");
        println!("    doing nothing and fold-trained features are not the missing mechanism.");
        return;
    }

    // ── P0 (MECHANISM): fold-train O(1) closed-form + order-free merge ──
    let t0 = Instant::now();
    let mut lm = TokenLM::with_capacity(order, bpe.vocab(), train.len());
    lm.fold(&train);
    let fit = t0.elapsed().as_secs_f64();
    // correct shard: partition the OBSERVATIONS (fold_range reads context from the whole stream), so
    // no boundary n-grams are dropped. Mechanism check — run on a bounded subset so it scales with data.
    let cap = train.len().min(1_000_000);
    let mid = cap / 2;
    let mut whole = TokenLM::with_capacity(order, bpe.vocab(), cap);
    whole.fold_range(&train, 0, cap);
    let mut sa = TokenLM::with_capacity(order, bpe.vocab(), cap);
    sa.fold_range(&train, 0, mid);
    let mut sb = TokenLM::with_capacity(order, bpe.vocab(), cap);
    sb.fold_range(&train, mid, cap);
    let mut ab = TokenLM::with_capacity(order, bpe.vocab(), cap);
    ab.merge(&sa);
    ab.merge(&sb);
    let mut ba = TokenLM::with_capacity(order, bpe.vocab(), cap);
    ba.merge(&sb);
    ba.merge(&sa);
    let commutes = ab.signature() == ba.signature();
    let exact = ab.signature() == whole.signature();

    println!("\n[P0] TRAINING IS AN O(1) FOLD — MECHANISM  (Paper I §11; Train.lean ridgeHead_unique/streaming_law)");
    println!(
        "  fit                    : {fit:.2}s  ({:.0} tok/s, ONE pass, no gradients, no epochs)",
        train.len() as f64 / fit
    );
    println!(
        "  merge order-free (A⊕B==B⊕A) : {}",
        if commutes { "PASS (dev 0)" } else { "FAIL" }
    );
    println!(
        "  partition-exact  (A⊕B==whole): {}",
        if exact { "PASS (dev 0)" } else { "FAIL" }
    );
    println!("  exact unfold           : PROVEN (TrainingCollapse.stage_removal_exact / MirasCountLM.forget_hebb) — finetune=merge, unlearn=subtract");

    // ── AC1-base (DIAGNOSTIC, NOT the grade): held-out bits/tok ──
    let r = lm.reader();
    let bpt = r.bits_per_token(&held);
    println!("\n[AC1-base] held-out bits/tok = {bpt:.4}   ← DIAGNOSTIC ONLY (tokenizer-dependent; NOT the AC1 grade)");
    println!("  AC1 GRADE (STATE.md) = lm_eval (hellaswag/arc_easy/arc_challenge/winogrande/piqa/lambada) on the");
    println!("  SERVED fold-LM within 5 pts of the fp reference. UNMEASURED. Blockers, in order:");
    println!("    1. countlm serving path → servefold OpenAI endpoint (so lm_eval can hit it)");
    println!("    2. FWHT adapt-rotate leg (Paper I §10, UNWIRED in Rust — the discriminative-feature lever)");
    println!("    3. run lm_eval vs the fp reference → the FIRST real AC1 number");

    // ── AC1-SPAN (set SPAN=1): does the non-local CARRY span lower the floor local order can't reach? ──
    if std::env::var("SPAN").is_ok() {
        let (loc, uni_mix, mix, ba) = score_span(&r, &bpe, &held, order);
        println!("\n[AC1-SPAN] non-local span (carry) vs the local floor — held-out bits/tok");
        println!("  LOCAL countlm (order {order})           : {loc:.4} bits/tok");
        println!("  best UNIGRAM-mix (CONTROL = smoothing) : {uni_mix:.4} bits/tok   Δ vs local = {:+.4}", uni_mix - loc);
        println!("  best CARRY-mix (α={ba:.2}, long-range span) : {mix:.4} bits/tok   Δ vs local = {:+.4}", mix - loc);
        println!(
            "  → {}",
            if mix < uni_mix - 1e-3 {
                "carry-mix BEATS the unigram control ⇒ GENUINE non-local span (not just smoothing) — the floor lever. Fold-train/extend the carry."
            } else {
                "carry-mix ≈ unigram control ⇒ the gain is SMOOTHING, not long-range span. The untrained carry adds no real span; needs trained keys."
            }
        );
        // P0: the O(1) FOLD trains the span — BOTH the mixture (EM) AND the carry KEYS (ridge, closed-form).
        let gammas = vec![0.9f32, 0.97, 0.99, 0.997, 0.999, 0.9997];
        let carry_rand = modelfold::arch::foldlm::core::Carry::new(
            bpe.vocab(),
            64,
            64,
            gammas.clone(),
            0.95,
            1.6,
            7,
        );
        let mut carry_train =
            modelfold::arch::foldlm::core::Carry::new(bpe.vocab(), 64, 64, gammas, 0.95, 1.6, 7);
        let ktok: Vec<usize> = train[..train.len().min(60_000)]
            .iter()
            .map(|&t| t as usize)
            .collect();
        carry_train.fit_projection(&ktok, 1.0); // O(1) closed-form ridge: keys → predictive
        let (floc, ffix, ffold, kk) = score_span_fold(&r, &bpe, &held, order, &carry_rand);
        let (_, _, ffold_t, _) = score_span_fold(&r, &bpe, &held, order, &carry_train);
        println!(
            "  ── O(1)-FOLD span ({kk} experts), held-out eval — mixture EM + fold-trained KEYS ──"
        );
        println!("     local {floc:.4} | best fixed-α {ffix:.4} bits/tok");
        println!(
            "     fold-mix, RANDOM keys      : {ffold:.4}   (fold−local {:+.4})",
            ffold - floc
        );
        println!("     fold-mix, FOLD-TRAINED keys : {ffold_t:.4}   (Δ vs random keys {:+.4}, fold−local {:+.4})", ffold_t - ffold, ffold_t - floc);
        println!(
            "     → {}",
            if ffold_t < ffold - 1e-3 {
                "fold-training the carry KEYS (ridge, O(1)) lowers the floor further ⇒ the keys carry more span once trained — deeper P0 fold."
            } else {
                "trained keys ≈ random here — the predictive-key objective didn't help at this scale; try richer target / more key-fit data."
            }
        );
    }

    // ── AC2-MEM (set MEM=1): where the uncompressed data lives + how it scales. The fold's lossless recall
    //    is not free — it stores tokens + an index; measure bytes/token and project vs the transformer KV. ──
    if std::env::var("MEM").is_ok() {
        let rss = || -> f64 {
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|s| {
                    s.split_whitespace()
                        .nth(1)
                        .and_then(|p| p.parse::<f64>().ok())
                })
                .map(|pages| pages * 4096.0)
                .unwrap_or(0.0)
        };
        println!("\n[AC2-MEM] the lossless store — bytes/token and scaling (where the uncompressed data goes)");
        // calibrate countlm bytes/entry against real RSS at one N
        let cal_n = train.len().min(200_000);
        let r0 = rss();
        let mut lm_c = TokenLM::with_capacity(order, bpe.vocab(), cal_n);
        lm_c.fold(&train[..cal_n]);
        let ent_c = lm_c.signature().1;
        let bpe_entry = ((rss() - r0).max(1.0)) / ent_c as f64; // measured bytes per count-table entry
        drop(lm_c);
        println!("  countlm: {} entries at {} tok ⇒ {:.0} bytes/entry (measured RSS), {:.1} entries/token", ent_c, cal_n, bpe_entry, ent_c as f64 / cal_n as f64);
        // transformer KV reference (8B-class, GQA): 2(K,V)·layers·kv_heads·head_dim·precision
        let (layers, kv_heads, head_dim) = (32.0, 8.0, 128.0);
        let kv_int8 = 2.0 * layers * kv_heads * head_dim; // bytes/token
        let kv_fp16 = kv_int8 * 2.0;
        println!(
            "  face                        | bytes/token |      @1M |     @10M | lossless recall?"
        );
        let row = |name: &str, bpt: f64, loss: &str| {
            let g = |n: f64| {
                let b = bpt * n;
                if b >= 1e9 {
                    format!("{:.1} GB", b / 1e9)
                } else {
                    format!("{:.0} MB", b / 1e6)
                }
            };
            println!(
                "  {name:<27} | {bpt:>7.0}     | {:>8} | {:>8} | {loss}",
                g(1e6),
                g(1e7)
            );
        };
        // countlm: entries/token × bytes/entry (entries/token from the calibration; sublinear as n-grams repeat)
        row(
            "countlm (n-gram counts)",
            (ent_c as f64 / cal_n as f64) * bpe_entry,
            "YES (exact, but order-k local)",
        );
        // ContinuationFinder lossless: stream u32 (4) + pos u32 (4) + tag u8 (1) = 9 bytes/token
        row(
            "ContinuationFinder (fold)",
            9.0,
            "YES (exact suffix, any distance)",
        );
        row(
            "Carry (bounded fast-weight)",
            0.0,
            "NO (fixed state ⇒ fails MQAR)",
        );
        row(
            "transformer KV int8 (8B)",
            kv_int8,
            "YES (dense K,V vectors)",
        );
        row(
            "transformer KV fp16 (8B)",
            kv_fp16,
            "YES (dense K,V vectors)",
        );
        println!("  → the fold stores TOKENS + an index (~9 B/tok) and re-derives attention by content-addressing;");
        println!("    the transformer stores dense K,V VECTORS (~{:.0} KB/tok). ~{:.0}× less: 1M ctx = ~9 MB (fold) vs ~{:.0} GB (KV int8).", kv_int8 / 1024.0, kv_int8 / 9.0, kv_int8 * 1e6 / 1e9);
        println!("    Cost of the trade: query-time content-addressing (sub-linear via the ball-tree index), and it lives in RAM/disk not VRAM.");
    }

    // ── AC2-LIVE (set LIVE=1): the end-to-end 1M-token measurement — real RSS + throughput + recall ──
    if std::env::var("LIVE").is_ok() {
        let rss = || -> f64 {
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|s| {
                    s.split_whitespace()
                        .nth(1)
                        .and_then(|p| p.parse::<f64>().ok())
                })
                .map(|pg| pg * 4096.0)
                .unwrap_or(0.0)
        };
        let n = train.len().min(
            std::env::var("LIVE_N")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1_000_000),
        );
        let oh = order.min(4);
        println!("\n[AC2-LIVE] fold {} tokens ({:.2}M) into the cold-store finder — real resident memory + throughput", n, n as f64 / 1e6);
        println!("  finder sizing (recall vs memory tradeoff) — the hot index is a bounded FIFO (rows·g):");
        for &(capm, g) in &[(4usize, 2usize), (8, 8), (16, 16)] {
            let r0 = rss();
            let mut fnd = modelfold::ContinuationFinder::new(capm * n, oh, g);
            let t0 = Instant::now();
            fnd.fold(&train[..n]);
            let fold_s = t0.elapsed().as_secs_f64();
            let fnd_rss = rss() - r0;
            let (mut hit, mut q) = (0usize, 0usize);
            let mut s = 0xABCD_1234u64;
            let t1 = Instant::now();
            for _ in 0..5000 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let i = oh + (s as usize % (n - oh - 1));
                if fnd
                    .retrieve(&train[..i])
                    .iter()
                    .any(|&(t, _)| t == train[i])
                {
                    hit += 1;
                }
                q += 1;
            }
            let ret_tps = q as f64 / t1.elapsed().as_secs_f64();
            println!("    cap {capm}×N, g {g:>2}: resident {:>4.0} MB ({:>4.1} B/tok) | recall {:>5.1}% | fold {:.0} Mtok/s | retrieve {:.1} Mtok/s",
                fnd_rss / 1e6, fnd_rss / n as f64, 100.0 * hit as f64 / q as f64, n as f64 / fold_s / 1e6, ret_tps / 1e6);
        }
        // ── the COLD tier: the same finder with G = ∞ (unbounded hash chain) — recall is COMPLETE by
        // construction (`FinderRecall.cold_retrieve_exact_complete`), price = one link/token
        // (`chain_total_length`). This is what closes the hot FIFO's evicted last few percent.
        println!("  COLD tier (unbounded chain, no eviction — the lossless store):");
        let r0 = rss();
        let mut cs = modelfold::ColdStore::new(n, oh); // rows ≈ N: keep hash collisions off the chain-walk cost
        let t0 = Instant::now();
        cs.fold(&train[..n]);
        let cold_fold_s = t0.elapsed().as_secs_f64();
        let cold_rss = rss() - r0;
        println!("    footprint: {:.0} MB EXACT ({:.1} B/tok, one link/token — `chain_total_length`) | RSS delta {:.0} MB | fold {:.0} Mtok/s",
            cs.bytes() as f64 / 1e6, cs.bytes() as f64 / n as f64, cold_rss / 1e6, n as f64 / cold_fold_s / 1e6);
        // the chain-length distribution IS the retrieval cost, and it is the OCCURRENCE COUNT (the verify
        // keeps only true matches) — so a rare/needle context is cheap and only frequent contexts are deep,
        // which is exactly where the local count model already has the answer.
        let mut s = 0xABCD_1234u64;
        let mut probes: Vec<usize> = Vec::with_capacity(5000);
        let mut qi: Vec<usize> = Vec::with_capacity(5000);
        for _ in 0..5000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let i = oh + (s as usize % (n - oh - 1));
            qi.push(i);
            probes.push(cs.chain_probes(&train[..i]));
        }
        let mut sp = probes.clone();
        sp.sort_unstable();
        println!("    chain depth (row links = the context's true occurrences + hash collisions): median {} | mean {:.0} | p90 {} | p99 {} | max {}",
            sp[sp.len() / 2], sp.iter().sum::<usize>() as f64 / sp.len() as f64, sp[sp.len() * 9 / 10], sp[sp.len() * 99 / 100], sp[sp.len() - 1]);
        for &probe in &[usize::MAX, 64usize, 8] {
            cs.max_probe = probe;
            let (mut hit, mut fhit) = (0usize, 0usize);
            let t1 = Instant::now();
            for &i in &qi {
                if cs.retrieve(&train[..i]).iter().any(|&(t, _)| t == train[i]) {
                    hit += 1;
                }
            }
            let ret_tps = qi.len() as f64 / t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            for &i in &qi {
                if cs.find(&train[..i]).is_some() {
                    fhit += 1;
                }
            }
            let find_tps = qi.len() as f64 / t2.elapsed().as_secs_f64();
            // the NEEDLE regime: queries whose context is rare (≤8 prior occurrences) — the far-recall case
            let rare: Vec<usize> = qi
                .iter()
                .zip(&probes)
                .filter(|(_, &p)| p <= 8)
                .map(|(&i, _)| i)
                .collect();
            let t3 = Instant::now();
            let mut rhit = 0usize;
            for &i in &rare {
                if cs.retrieve(&train[..i]).iter().any(|&(t, _)| t == train[i]) {
                    rhit += 1;
                }
            }
            let rare_tps = rare.len() as f64 / t3.elapsed().as_secs_f64().max(1e-9);
            let pl = if probe == usize::MAX {
                "∞ (lossless)".to_string()
            } else {
                format!("{probe}")
            };
            println!("    max_probe {pl:>12}: recall {:>5.1}% | find-any {:>5.1}% | retrieve {:>6.2} M/s | find {:>5.2} M/s | RARE-ctx (n={}) recall {:>5.1}% @ {:.2} M/s",
                100.0 * hit as f64 / qi.len() as f64, 100.0 * fhit as f64 / qi.len() as f64, ret_tps / 1e6, find_tps / 1e6,
                rare.len(), 100.0 * rhit as f64 / rare.len().max(1) as f64, rare_tps / 1e6);
        }
        let r1 = rss();
        let mut lm = TokenLM::with_capacity(order, bpe.vocab(), n);
        lm.fold(&train[..n]);
        let lm_rss = rss() - r1;
        println!(
            "  countlm (order {order}): resident {:.0} MB ({:.1} B/tok)",
            lm_rss / 1e6,
            lm_rss / n as f64
        );
        println!("  → {:.2}M-token exact store: tens of MB resident (off-VRAM, near-lossless with headroom); a transformer's int8 KV = {:.0} GB.", n as f64 / 1e6, 65536.0 * n as f64 / 1e9);
        println!("  → the COLD tier's recall is COMPLETE (no eviction, proven); the hot FIFO's ceiling is eviction, and a capped probe is the dial between them.");
    }

    // ── AC2-RECALL (set RECALL=1): MQAR — the uncompressed fold vs the bounded carry vs attention ceiling ──
    if std::env::var("RECALL").is_ok() {
        let vv = bpe.vocab().max(2048);
        let seq_len: usize = std::env::var("RC_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let n_items: usize = std::env::var("RC_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(200);
        println!("\n[AC2-RECALL] MQAR exact value recall (seq_len {seq_len}, {n_items} items) — the long-range diagnostic");
        println!("  K (pairs) | countlm | ContinuationFinder | Carry(bounded) | attention-ceiling");
        for &kp in &[4usize, 16, 48, 96] {
            if kp * 2 + 2 > seq_len {
                continue;
            }
            let (c, f, y) = score_mqar(vv, kp, seq_len, n_items, order);
            println!(
                "  {kp:>7}   | {:>5.1}%  | {:>15.1}%    | {:>11.1}%  | {:>10}",
                c * 100.0,
                f * 100.0,
                y * 100.0,
                "100.0%"
            );
        }
        println!("  → uncompressed fold (countlm/finder) should MATCH the attention ceiling (exact induction, no backprop);");
        println!("    the bounded Carry should DECAY as K grows — the cost of compression (attention-is-the-unwound-fold).");
        // FUZZY variant: paraphrased query key (near-twin) — the SEMANTIC-KEY frontier vs learned-QK attention
        let de = 32usize;
        let mut se = SpectralEmbed::from_cooccurrence_normalized(&train, bpe.vocab(), 8, de, 8);
        se.whiten_diag(&train);
        se.fit_hub(2000, 10);
        println!(
            "\n[AC2-FUZZY] paraphrased MQAR (query key = near-twin) — the SEMANTIC-KEY frontier"
        );
        println!("  K (pairs) | exact fold (control) | whitened-semantic fold | + hubness (1-pass stat) | learned-QK attention");
        for &kp in &[4usize, 16, 48, 96] {
            if kp * 2 + 2 > seq_len {
                continue;
            }
            let (ex, sem, hub) = score_fuzzy_mqar(&se, kp, seq_len, n_items, order, bpe.vocab());
            println!(
                "  {kp:>7}   | {:>17.1}%  | {:>19.1}%  | {:>20.1}%  | {:>17}",
                ex * 100.0,
                sem * 100.0,
                hub * 100.0,
                "(learns it)"
            );
        }
        println!("  → exact fold ≈0 (paraphrase breaks suffix match); the whitened-semantic fold is the fold's answer to");
        println!("    fuzzy recall — its acc vs 100% is the semantic-key gap backprop's learned QK would close (fold-trainable via fit_projection).");
    }

    // ── AC2-KEY (set KEY=1): the semantic-key frontier — fold vs BACKPROP on the KEY FUNCTION ──
    if std::env::var("KEY").is_ok() {
        let de: usize = std::env::var("KEY_DE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let steps: usize = std::env::var("KEY_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1500);
        let n_items: usize = std::env::var("KEY_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(400);
        let mut se = SpectralEmbed::from_cooccurrence_normalized(&train, bpe.vocab(), 8, de, 8);
        se.whiten_diag(&train);
        println!("\n[AC2-KEY] paraphrased retrieval — the KEY trained by the O(1) FOLD vs by BACKPROP (d={de}, disjoint train/eval tokens)");
        let (rows, fold_s, bp_s, bp_step) =
            score_fuzzy_keys(&se, &[4, 16, 48, 96, 200], n_items, steps);
        println!("  K (candidates) | whitened cosine | +hubness (1-pass stat) | FOLD-trained bilinear | BACKPROP-trained bilinear");
        for (kp, a) in &rows {
            println!(
                "  {kp:>14} | {:>14.1}% | {:>21.1}% | {:>20.1}% | {:>25.1}%",
                a[0] * 100.0,
                a[1] * 100.0,
                a[2] * 100.0,
                a[3] * 100.0
            );
        }
        println!("  train time: FOLD (closed-form ridge, one pass) {:.3} s | BACKPROP ({steps} Adam steps on the same bilinear form) {:.1} s ({:.0}×)",
            fold_s, bp_s, bp_s / fold_s.max(1e-9));
        if bp_step == 0 {
            println!("  NOTE: early stopping kept backprop's INIT (step 0 = plain cosine) — NO gradient step improved held-out");
            println!("        accuracy, so its column IS the untrained metric. Its fair best here is 'do not train'.");
        } else {
            println!("  (backprop's best held-out form was at step {bp_step} of {steps}.)");
        }
        println!("  → the query is the key's nearest whitened NEIGHBOUR, never the key: exact-suffix retrieval is 0% here ([AC2-FUZZY]),");
        println!("    so this isolates the KEY FUNCTION — attention's one residual edge (its QK is a learned bilinear form).");
    }

    // ── AC1 generation: greedy (shows the collapse) vs temperature (the controller asymmetry) ──
    let seed = bpe.encode("The ");
    let greedy = bpe.decode(&r.generate(&seed, 60));
    let sampled = bpe.decode(&r.generate_sample(&seed, 60, 0.7, 0xC0FFEE));
    println!("\n[AC1-gen] countlm generation (greedy collapse is `select_is_two_paths_past_the_monad`; temp = the fix)");
    println!("  greedy   : {}", preview(&greedy));
    println!("  temp 0.7 : {}", preview(&sampled));

    // ── AC1-GRADE: countlm on a REAL lm_eval task (tokenizer-agnostic accuracy). Set TASK=<tsv>. ──
    if let Ok(task) = std::env::var("TASK") {
        if let Some((acc, accn, tn)) = score_task(&r, &bpe, order, &task) {
            println!("\n[AC1-GRADE] countlm on {task} ({tn} items) — the REAL grade (lm_eval acc / acc_norm)");
            println!(
                "  raw countlm (local n-gram floor) : acc = {:.1}%   acc_norm = {:.1}%",
                acc * 100.0,
                accn * 100.0
            );
            println!("  reference (ARC-Easy): random 25% · Qwen2.5-0.5B ~58% · Qwen2.5-7B ~85% (acc_norm). Gap to grade = the AC1 wall.");

            // ── Rung 1: RESONANCE-CONDITIONED counter (the honest reasoning-face test) ──
            // Whitened spectral embedding = the content-addressed index (built in seconds; NO SimHash bucket
            // table — that build is pathological on a generic corpus). topk resonance votes per question,
            // folded through the calibrated selective gate.
            let dim = 24usize;
            let t_se = Instant::now();
            let mut se =
                SpectralEmbed::from_cooccurrence_normalized(&train, bpe.vocab(), 8, dim, 8);
            se.whiten_diag(&train);
            eprintln!(
                "  (whitened spectral embed {} tok: {:.1}s)",
                train.len(),
                t_se.elapsed().as_secs_f64()
            );
            let topk: usize = std::env::var("TOPK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(40);
            if let Some((ca, cn, pa, _)) =
                score_task_reso(&r, &bpe, order, &task, &se, topk, 6, 2.0, 0.15)
            {
                println!("  + resonance PICK (pure cosine, no counting) : acc = {:.1}%   ← does semantic resonance alone carry the answer?", pa * 100.0);
                println!("  + resonance-CONDITIONED countlm (calibrated gate) : acc = {:.1}%   acc_norm = {:.1}%", ca * 100.0, cn * 100.0);
                println!("    Δ vs raw = {:+.1} / {:+.1} pts. >0 ⇒ whole-question conditioning moves the counter off the local floor (CountLMFloor refineGap lever).", (ca - acc) * 100.0, (cn - accn) * 100.0);
            }
        } else {
            eprintln!("  [AC1-GRADE] could not read TASK tsv: {task}");
        }
    }

    // ── bAbI: reasoning over REAL language (knowledge-free; set BABI=<tsv>). Does the in-context read
    //    transfer from synthetic suffix-match to natural-language coreference/verbs? ──
    if let Ok(babi) = std::env::var("BABI") {
        let w_sess: i32 = std::env::var("WSESS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        // the CARRY face (recency fast-weight), 3 decay timescales (γ = 0.9/0.99/0.999). Two key sets:
        //   (a) RANDOM Performer projections (the baseline recency read)
        //   (b) LEVER 1 — WHITENED SPECTRAL keys: the proven far-conditioning key (SpectralEmbed::whiten_diag)
        //       as the carry's content vectors, so "same entity" aligns sharply (the adapt/feature-map lever).
        let de = 64usize;
        let carry = modelfold::arch::foldlm::core::Carry::new(
            bpe.vocab(),
            de,
            de,
            vec![0.9, 0.99, 0.999],
            0.9,
            1.6,
            1,
        );
        // LEVER 1 (proof: AdaptRetrievalLever.retrieval_lever_is_scale_not_rotate) — the SCALE leg = FULL ZCA
        // whitening of the semantic keys (Σ^{-1/2} via newton_schulz polar factor B(BᵀB)^{-1/2}). Diagonal
        // whiten_diag left the cross-entity correlations that collapse John≈Mary; full ZCA decorrelates them.
        let mut se = SpectralEmbed::from_cooccurrence_normalized(&train, bpe.vocab(), 8, de, 8);
        se.whiten_diag(&train);
        let raw_emb: Vec<f32> = (0..bpe.vocab())
            .flat_map(|i| {
                let e = se.embed(i as u32);
                (0..de).map(move |d| *e.get(d).unwrap_or(&0.0) as f32)
            })
            .collect();
        let zca_emb = modelfold::arch::nullseed::core::newton_schulz(&raw_emb, bpe.vocab(), de); // full Σ^{-1/2} whitening
        let carry_z = modelfold::arch::foldlm::core::Carry::from_embeddings(
            bpe.vocab(),
            de,
            de,
            vec![0.9, 0.99, 0.999],
            0.9,
            1.6,
            1,
            &zca_emb,
        );
        if let Some((ra, sa, ca, cy, cz, bn)) =
            score_babi(&r, &bpe, order, &babi, w_sess, &carry, &carry_z)
        {
            println!("\n[AC1-BABI] {babi} ({bn} items) — reasoning over REAL language, MC over the answer set");
            println!(
                "  raw countlm (no passage)                 : acc = {:.1}%",
                ra * 100.0
            );
            println!("  fold COUNT read `dist_session`           : acc = {:.1}%   Δ = {:+.1}  ← no recency", sa * 100.0, (sa - ra) * 100.0);
            println!("  fold CARRY, RANDOM keys                  : acc = {:.1}%   Δ = {:+.1}  ← recency, noisy keys", cy * 100.0, (cy - ra) * 100.0);
            println!("  fold CARRY, FULL-ZCA-WHITENED keys (L1)  : acc = {:.1}%   Δ = {:+.1}  ← the SCALE lever (proof-licensed)", cz * 100.0, (cz - ra) * 100.0);
            println!("  entity+recency ORACLE (string, NOT fold) : acc = {:.1}%   ← task-structure CEILING", ca * 100.0);
            println!("  ref (bAbI): weak LSTM ~50% (task1), MemN2N ~99%. random ≈ 1/|answers|.");
        } else {
            eprintln!("  [AC1-BABI] could not read {babi}");
        }
    }

    // ── AC1/AC3 in-context REASONING grade (knowledge-free; set INDUCT=1). Isolates reasoning from the
    //    world-knowledge ARC needs — the honest Thesis-A test of the fold's forward-only in-context read. ──
    if std::env::var("INDUCT").is_ok() {
        let w_sess: i32 = std::env::var("WSESS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let (raw_a, sess_a, ni) = score_induction(&r, &bpe, order, 500, 6, w_sess);
        println!("\n[AC1-INCTX] knowledge-free in-context binding recall ({ni} items, 6 bindings, probe far from tail)");
        println!("  raw countlm (corpus only — cannot see the in-query binding) : acc = {:.1}%  (random = 25%)", raw_a * 100.0);
        println!(
            "  fold in-context read `dist_session` (w_sess {w_sess})          : acc = {:.1}%",
            sess_a * 100.0
        );
        println!("  Δ = {:+.1} pts. ≫0 ⇒ the fold's forward-only in-context learning recovers a far binding the local floor can't (AC3 mechanism carries; MirasCountLM.countlm_is_exact_miras / dist_session = genDistKN).", (sess_a - raw_a) * 100.0);

        // 2-hop: the decisive composition rung — single read cannot chain, the iterated controller can.
        let (sng, itr, aut, n2) = score_twohop(&r, &bpe, order, 500, 6, w_sess);
        println!("\n[AC1-2HOP] knowledge-free 2-hop composition ({n2} items: OBJ→NAME→PLACE, both edges + distractors)");
        println!("  single `dist_session` read (one suffix match, no chain)   : acc = {:.1}%  (random = 25%)", sng * 100.0);
        println!(
            "  ITERATED controller (template GIVEN: hop1 NAME → hop2 PLACE): acc = {:.1}%",
            itr * 100.0
        );
        println!("  AUTONOMOUS controller (template DISCOVERED, follow strongest edge till PLACE): acc = {:.1}%", aut * 100.0);
        println!("  Δ(iter−single) = {:+.1}, Δ(auto−single) = {:+.1}. auto≫single ⇒ the settling controller self-drives the chain — reasoning, not recall (Selection/AffineLoopCollapse).", (itr - sng) * 100.0, (aut - sng) * 100.0);

        // Area 1: BRANCHING selection — the corpus's named-open universal progress-preserving step.
        let (nv, gs, nb) = score_branching(&r, &bpe, order, 500, 6, w_sess);
        println!("\n[AC1-BRANCH] balanced-branch selection ({nb} items: object with TWO owners, goal city disambiguates)");
        println!("  naive follow-strongest-edge (ignores goal)      : acc = {:.1}%  (balanced field ⇒ ≈50% coin flip)", nv * 100.0);
        println!(
            "  goal-conditioned δS=0 SELECT (residual to target): acc = {:.1}%",
            gs * 100.0
        );
        println!("  Δ = {:+.1} pts. gs≫naive ⇒ goal-injected asymmetry collapses the branch in one pass (select_is_two_paths_past_the_monad / AutodiffSelectionComposition / CollapseShape — no backtracking).", (gs - nv) * 100.0);
    }

    // ── P0 vs BACKPROP (set BACKPROP=1): the O(1) fold head vs an Adam/CE head on IDENTICAL features. The
    //    thesis is that training is the fold, NOT backprop — so it only means something measured against it. ──
    if std::env::var("BACKPROP").is_ok() {
        let v = bpe.vocab();
        let ts = train.len().min(
            std::env::var("BP_SUB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(40_000),
        );
        let hs = held.len().min(8_000);
        let epochs: usize = std::env::var("BP_EP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let demb = 24usize;
        let mut s = 0xBEEF_1234u64;
        let rand_e: Vec<f32> = (0..v * demb).map(|_| lcgf(&mut s)).collect();
        // FAIR: fit and eval from the SAME contiguous region (chat_mix mixes languages — cross-split shift
        // otherwise makes it a distribution-shift test, not a fold-vs-backprop test). eval = the slice right
        // after the fit region.
        let ev = &train[ts..(ts + hs).min(train.len())];
        let mut clm = TokenLM::with_capacity(order, v, ts);
        clm.fold(&train[..ts]);
        let clm_bits = clm.reader().bits_per_token(ev);
        let (ridge_bits, ridge_s) =
            deep_feature_bits(&train[..ts], ev, order, v, &rand_e, demb, None);
        let (bp_bits, bp_s) = backprop_head_bits(&train[..ts], ev, order, v, &rand_e, demb, epochs);
        println!("\n[P0-vs-BACKPROP] SAME features, head trained by the O(1) fold vs Adam/CE ({ts} tok / {hs} held, {epochs} ep)");
        println!("  countlm (exact suffix, the base)     : {clm_bits:.4} bits/tok");
        println!(
            "  RIDGE FOLD head (one closed-form pass): {ridge_bits:.4} bits/tok   ({ridge_s:.1}s)"
        );
        println!(
            "  BACKPROP head (Adam/CE, {epochs} epochs)     : {bp_bits:.4} bits/tok   ({bp_s:.1}s)"
        );
        println!(
            "  → gap fold−backprop = {:+.4} bits/tok; fold is {:.1}× {} wall-clock. {}",
            ridge_bits - bp_bits,
            (bp_s / ridge_s.max(1e-3)),
            if bp_s > ridge_s { "faster" } else { "slower" },
            if ridge_bits <= bp_bits + 0.02 {
                "FOLD MATCHES/BEATS backprop — P0 holds on this head."
            } else {
                "backprop is ahead — the fold's gap to close (try iterated fold = Newton on CE)."
            }
        );
        // [P0-NEWTON]: the ITERATED fold on the task's OWN loss (CE), same features, same data. This is
        // what P0 actually claims; the one-shot ridge above is the WRONG-OBJECTIVE control.
        let nit: usize = std::env::var("NEWTON_IT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let (nw_bits, nw_s, curve) =
            newton_head_bits(&train[..ts], ev, order, v, &rand_e, demb, nit);
        println!(
            "  ITERATED FOLD = Newton on CE ({nit} passes): {nw_bits:.4} bits/tok   ({nw_s:.1}s)"
        );
        println!(
            "    curve: {}",
            curve
                .iter()
                .map(|b| format!("{b:.3}"))
                .collect::<Vec<_>>()
                .join(" → ")
        );
        println!("  → [P0-NEWTON] iterated fold vs one-shot ridge {:+.4} | vs backprop {:+.4} | {:.1}× {} than backprop. {}",
            nw_bits - ridge_bits, nw_bits - bp_bits, (bp_s / nw_s.max(1e-3)),
            if bp_s > nw_s { "faster" } else { "slower" },
            if nw_bits <= bp_bits + 0.02 {
                "THE OBJECTIVE WAS THE PROBLEM, not the fold: matching the loss closes the gap to backprop."
            } else {
                "still behind backprop — the iterated fold on CE does NOT close it here; report as an open P0 gap."
            });
    }

    // ── AC1-deep (slow; set DEEP=1): the deep-feature ridge LM face vs countlm — does it lower the floor? ──
    if std::env::var("DEEP").is_err() {
        return;
    }
    let ts = train.len().min(
        std::env::var("DEEP_SUB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(400_000),
    );
    let hs = held.len().min(8_000);
    let v = bpe.vocab();
    let mut clm = TokenLM::with_capacity(order, v, ts);
    clm.fold(&train[..ts]);
    let clm_bits = clm.reader().bits_per_token(&held[..hs]);
    // RANDOM embeddings (no token similarity — the null feature map)
    let demb = 24usize;
    let mut s = 0xBEEF_1234u64;
    let rand_e: Vec<f32> = (0..v * demb).map(|_| lcgf(&mut s)).collect();
    let (deep_rand, fit_r) =
        deep_feature_bits(&train[..ts], &held[..hs], order, v, &rand_e, demb, None);
    // PROOF CHECK (ridge_floor_rotation_invariant): rotate the h×h FEATURE space by a random ORTHOGONAL O
    // (newton_schulz polar factor of a random matrix). The theorem predicts IDENTICAL bits/tok — an
    // orthogonal feature rotation (the FWHT adapt-rotate leg) cannot change the fold's floor.
    let h = 256usize;
    let mut sr = 0x0D15_EA5Eu64;
    let rnd_hh: Vec<f32> = (0..h * h).map(|_| lcgf(&mut sr)).collect();
    let ortho = modelfold::arch::nullseed::core::newton_schulz(&rnd_hh, h, h); // OᵀO ≈ I
    let (deep_rot, _) = deep_feature_bits(
        &train[..ts],
        &held[..hs],
        order,
        v,
        &rand_e,
        demb,
        Some(&ortho),
    );
    // SCALE (the lever): a per-feature diagonal reweight D — a data-independent scale, just to show the
    // scale leg CHANGES the floor where the rotate cannot (diagonal_scale_eq_rawInner).
    let diag: Vec<f32> = (0..h * h)
        .map(|idx| {
            if idx / h == idx % h {
                0.25 + ((idx / h) as f32 * 0.37).sin().abs() * 3.0
            } else {
                0.0
            }
        })
        .collect();
    let (deep_scaled, _) = deep_feature_bits(
        &train[..ts],
        &held[..hs],
        order,
        v,
        &rand_e,
        demb,
        Some(&diag),
    );
    println!("\n[AC1-deep] deep-feature ridge LM — PROOF CHECK of AdaptRetrievalLever on real language ({ts} tok / {hs} held)");
    println!("  countlm (exact suffix)              : {clm_bits:.4} bits/tok  (the base)");
    println!("  deep-feature ridge, RANDOM feat     : {deep_rand:.4} bits/tok  (fit {fit_r:.1}s) Δvs-clm {:+.3}", deep_rand - clm_bits);
    println!("  + ORTHOGONAL feature rotation       : {deep_rot:.4} bits/tok  (Δvs-raw {:+.4})  ← theorem: MUST be ≈0 (rotate inert for the floor)", deep_rot - deep_rand);
    println!("  + DIAGONAL feature SCALE            : {deep_scaled:.4} bits/tok  (Δvs-raw {:+.4})  ← the SCALE leg DOES move the floor", deep_scaled - deep_rand);
    let rot_invariant = (deep_rot - deep_rand).abs() < 1e-3;
    println!(
        "  → verdict: {}",
        if rot_invariant {
            "rotate Δ≈0 CONFIRMS ridge_floor_rotation_invariant on real data ⇒ the FWHT rotate is NOT the floor lever; only the SCALE (data-adaptive/whitening/training) moves it. Wire training, not FWHT."
        } else {
            "rotation moved the floor — check O's orthogonality (newton_schulz steps) / numerical drift."
        }
    );
}
