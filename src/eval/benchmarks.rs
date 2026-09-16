//! Built-in benchmarks for `fold-eval`.
//!
//! Each `fn run_*` is a one-shot scorer. The `dispatch` function routes by `kind:` from the YAML.
//! Adding a new benchmark = one `match` arm + one function. No macros, no traits-to-implement
//! (the trait is implicit: `(model, params) -> BenchResult`).
//!
//! Implemented:
//!   - `lm_eval_mc`     — multiple-choice TSV, lm-eval format (`gold<TAB>query<TAB>choice0…`).
//!   - `synthetic`/`induction` — knowledge-free in-context binding (STATE.md AC3/AC1).
//!   - `synthetic_2hop` — knowledge-free 2-hop composition (STATE.md AC1 Thesis A).
//!   - `mqar`           — multi-query associative recall (AC2-RECALL).
//!   - `span`           — local vs carry bits/tok on a held-out stream (AC1 SPAN).
//!
//! Pending (the TODO list, not invented — each is a `match` arm away when wired):
//!   - `swe_bench`      — code task evaluation (S3-backed dataset; loads via the unified Store)
//!   - `arc_agi`        — ARC-AGI grid puzzles (loads via the unified Store)
//!   - `deep_swe`       — DeepSWE-style iterative repair (loads via the unified Store)
//!   - `hellaswag`      — same TSV shape as lm_eval_mc, just a different dataset
//!   - `wikitext`       — bits/tok perplexity on a held-out stream
//!   - `humaneval`      — code completion with pass@k

use super::{BenchConfig, BenchResult, EvalError};
use crate::arch::tokenlm::{TokenLM, TokenReader};
use crate::Bpe;
use std::time::Instant;

/// Run a benchmark by `kind`. The dispatch table — adding a benchmark = one arm.
pub fn dispatch(cfg: &BenchConfig) -> Result<BenchResult, EvalError> {
    let started = Instant::now();
    let result = match cfg.kind.as_str() {
        "lm_eval_mc" => run_lm_eval_mc(cfg),
        "induction" | "synthetic_induction" => run_induction(cfg),
        "synthetic_2hop" | "twohop" => run_twohop(cfg),
        "mqar" => run_mqar(cfg),
        "span" => run_span(cfg),
        // Pending — return a clear "not yet wired" rather than a generic 0.0
        "swe_bench" | "arc_agi" | "deep_swe" | "hellaswag" | "wikitext" | "humaneval" => {
            return Err(EvalError::Bench(format!(
                "kind '{}' recognized but not yet wired — add the match arm in eval::benchmarks::dispatch",
                cfg.kind
            )))
        }
        other => {
            return Err(EvalError::Bench(format!(
                "unknown benchmark kind: {other} — see modelfold/src/eval/benchmarks.rs for the dispatch table"
            )))
        }
    }?;
    let mut result = result;
    let elapsed = started.elapsed();
    result.notes.push((
        "elapsed_secs".into(),
        format!("{:.2}", elapsed.as_secs_f64()),
    ));
    Ok(result)
}

fn param_usize(cfg: &BenchConfig, key: &str, default: usize) -> usize {
    for (k, v) in &cfg.params {
        if k == key {
            if let Ok(n) = v.parse() {
                return n;
            }
        }
    }
    default
}

fn param_str<'a>(cfg: &'a BenchConfig, key: &str) -> Option<&'a str> {
    for (k, v) in &cfg.params {
        if k == key {
            return Some(v.as_str());
        }
    }
    None
}

// ── lm_eval multiple-choice TSV scorer ─────────────────────────────────────────
//
// TSV: `gold<TAB>query<TAB>choice0<TAB>choice1…`
// Score: argmin sum-loglik bits over choices; also report acc_norm (argmin bits/char).
// This is the lm-eval-harness / harbor / codspeed common contract.

fn run_lm_eval_mc(cfg: &BenchConfig) -> Result<BenchResult, EvalError> {
    let path = param_str(cfg, "path")
        .ok_or_else(|| EvalError::Bench("lm_eval_mc requires `path:`".into()))?;
    let limit = param_usize(cfg, "limit", 200);
    let order = param_usize(cfg, "order", 6);
    let vocab = param_usize(cfg, "vocab", 8192);

    let corpus_path = param_str(cfg, "corpus").ok_or_else(|| {
        EvalError::Bench("lm_eval_mc requires `corpus:` for the reader model".into())
    })?;
    let (reader, bpe) = build_byte_reader(corpus_path, vocab, order)?;
    let text =
        std::fs::read_to_string(path).map_err(|e| EvalError::Io(format!("read {path}: {e}")))?;

    let mut acc = 0usize;
    let mut accn = 0usize;
    let mut n = 0usize;
    for line in text.lines().take(limit) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        let gold: usize = match cols[0].parse() {
            Ok(g) => g,
            Err(_) => continue,
        };
        let q = bpe.encode(cols[1]);
        if q.is_empty() {
            continue;
        }
        let (mut bb, mut bi, mut bnb, mut bni) = (f64::INFINITY, 0usize, f64::INFINITY, 0usize);
        for (i, cs) in cols[2..].iter().enumerate() {
            let cs = format!(" {cs}");
            let choice = bpe.encode(&cs);
            let clen = cs.chars().count().max(1);
            let bits = score_continuation(&reader, &q, &choice, order);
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
            acc += 1;
        }
        if bni == gold {
            accn += 1;
        }
        n += 1;
    }
    Ok(BenchResult {
        name: cfg.name.clone(),
        kind: cfg.kind.clone(),
        n,
        primary: acc as f64 / n.max(1) as f64,
        extras: vec![("acc_norm".into(), accn as f64 / n.max(1) as f64)],
        notes: vec![
            ("path".into(), path.into()),
            ("order".into(), order.to_string()),
            ("limit".into(), limit.to_string()),
        ],
    })
}

// ── knowledge-free induction (k bindings, probe one in the first half) ────────

fn run_induction(cfg: &BenchConfig) -> Result<BenchResult, EvalError> {
    let n = param_usize(cfg, "n", 100);
    let k = param_usize(cfg, "k", 6);
    let order = param_usize(cfg, "order", 6);
    let vocab = param_usize(cfg, "vocab", 8192);
    let corpus = param_str(cfg, "corpus")
        .ok_or_else(|| EvalError::Bench("induction requires `corpus:`".into()))?;
    let (reader, bpe) = build_byte_reader(corpus, vocab, order)?;
    let w_sess = param_usize(cfg, "w_sess", 4) as i32;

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
    for _ in 0..n {
        let mut ni: Vec<usize> = (0..NAMES.len()).collect();
        let mut vi: Vec<usize> = (0..VALUES.len()).collect();
        for i in (1..ni.len()).rev() {
            ni.swap(i, rng() % (i + 1));
        }
        for i in (1..vi.len()).rev() {
            vi.swap(i, rng() % (i + 1));
        }
        let pairs: Vec<(usize, usize)> = (0..k).map(|j| (ni[j], vi[j])).collect();
        let probe = rng() % (k / 2).max(1);
        let (pn, pv) = pairs[probe];

        let mut order_idx: Vec<usize> = (0..k).collect();
        for i in (1..order_idx.len()).rev() {
            order_idx.swap(i, rng() % (i + 1));
        }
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
        q.push_str(&format!("{} likes", NAMES[pn]));

        let mut choices = vec![pv];
        for &(_, v) in &pairs {
            if v != pv && choices.len() < 4 {
                choices.push(v);
            }
        }

        let qtoks = bpe.encode(&q);
        let mut slm = TokenLM::with_capacity(order, bpe.vocab(), qtoks.len());
        slm.fold(&qtoks);
        let sess = slm.reader();

        let (mut braw, mut iraw, mut bsess, mut isess) =
            (f64::INFINITY, 0usize, f64::INFINITY, 0usize);
        for (i, &v) in choices.iter().enumerate() {
            let ctoks = bpe.encode(&format!(" {}", VALUES[v]));
            let (mut fr, mut fs) = (qtoks.clone(), qtoks.clone());
            let (mut xr, mut xs) = (0.0, 0.0);
            for &t in &ctoks {
                xr += -TokenReader::prob_norm(&reader.dist(&tail(&fr, order)), t as u32)
                    .max(1e-12)
                    .log2();
                fr.push(t);
                xs += -TokenReader::prob_norm(
                    &reader.dist_session(&tail(&fs, order), &sess, w_sess),
                    t as u32,
                )
                .max(1e-12)
                .log2();
                fs.push(t);
            }
            if xr < braw {
                braw = xr;
                iraw = i;
            }
            if xs < bsess {
                bsess = xs;
                isess = i;
            }
        }
        if iraw == 0 {
            raw += 1;
        }
        if isess == 0 {
            sess_ok += 1;
        }
    }
    Ok(BenchResult {
        name: cfg.name.clone(),
        kind: cfg.kind.clone(),
        n,
        primary: sess_ok as f64 / n.max(1) as f64,
        extras: vec![("raw".into(), raw as f64 / n.max(1) as f64)],
        notes: vec![
            ("k".into(), k.to_string()),
            ("order".into(), order.to_string()),
        ],
    })
}

// ── 2-hop composition (the decisive reasoning rung) ──────────────────────────

fn run_twohop(cfg: &BenchConfig) -> Result<BenchResult, EvalError> {
    let n = param_usize(cfg, "n", 100);
    let k = param_usize(cfg, "k", 6);
    let order = param_usize(cfg, "order", 6);
    let vocab = param_usize(cfg, "vocab", 8192);
    let corpus = param_str(cfg, "corpus")
        .ok_or_else(|| EvalError::Bench("twohop requires `corpus:`".into()))?;
    let (reader, bpe) = build_byte_reader(corpus, vocab, order)?;
    let w_sess = param_usize(cfg, "w_sess", 4) as i32;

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

    let (mut single, mut iter) = (0usize, 0usize);
    for _ in 0..n {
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
        let (po, _, pp) = tri[probe];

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

        let mut places = vec![pp];
        for &(_, _, pl) in &tri {
            if pl != pp && places.len() < 4 {
                places.push(pl);
            }
        }
        let names_idx: Vec<usize> = tri.iter().map(|&(_, nm, _)| nm).collect();

        // SINGLE read
        let single_hat = places
            .iter()
            .copied()
            .min_by(|&a, &b| {
                sess_bits(
                    &reader,
                    &sess,
                    &bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", PLACE[a]),
                    w_sess,
                )
                .partial_cmp(&sess_bits(
                    &reader,
                    &sess,
                    &bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", PLACE[b]),
                    w_sess,
                ))
                .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if single_hat == pp {
            single += 1;
        }
        // ITERATED controller: hop1 → name, hop2 → place
        let name_hat = names_idx
            .iter()
            .copied()
            .min_by(|&a, &b| {
                sess_bits(
                    &reader,
                    &sess,
                    &bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", NAME[a]),
                    w_sess,
                )
                .partial_cmp(&sess_bits(
                    &reader,
                    &sess,
                    &bpe,
                    order,
                    &format!("{query}{} belongs to", OBJ[po]),
                    &format!(" {}", NAME[b]),
                    w_sess,
                ))
                .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        let place_hat = places
            .iter()
            .copied()
            .min_by(|&a, &b| {
                sess_bits(
                    &reader,
                    &sess,
                    &bpe,
                    order,
                    &format!("{query}{} lives in", NAME[name_hat]),
                    &format!(" {}", PLACE[a]),
                    w_sess,
                )
                .partial_cmp(&sess_bits(
                    &reader,
                    &sess,
                    &bpe,
                    order,
                    &format!("{query}{} lives in", NAME[name_hat]),
                    &format!(" {}", PLACE[b]),
                    w_sess,
                ))
                .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if place_hat == pp {
            iter += 1;
        }
    }
    Ok(BenchResult {
        name: cfg.name.clone(),
        kind: cfg.kind.clone(),
        n,
        primary: iter as f64 / n.max(1) as f64,
        extras: vec![("single".into(), single as f64 / n.max(1) as f64)],
        notes: vec![("k".into(), k.to_string())],
    })
}

// ── MQAR — multi-query associative recall ────────────────────────────────────

fn run_mqar(cfg: &BenchConfig) -> Result<BenchResult, EvalError> {
    let kp = param_usize(cfg, "kp", 8);
    let seq_len = param_usize(cfg, "seq_len", 256);
    let n = param_usize(cfg, "n", 100);
    let order = param_usize(cfg, "order", 6);
    let vocab = param_usize(cfg, "vocab", 2048);

    let (mut c_ok, mut f_ok) = (0usize, 0usize);
    for it in 0..n {
        let (seq, gold) = gen_mqar(kp, seq_len, 0x9E37_79B9u64.wrapping_mul(it as u64 + 1));
        let mut lm = TokenLM::with_capacity(order, vocab, seq.len());
        lm.fold(&seq);
        let rr = lm.reader();
        let tail = &seq[seq.len().saturating_sub(order)..];
        if rr.dist(tail).argmax() == gold as u32 {
            c_ok += 1;
        }
        let mut fnd = crate::ContinuationFinder::new(1 << 14, 1, 8);
        fnd.fold(&seq);
        let votes = fnd.retrieve(&seq);
        let fp = votes
            .iter()
            .max_by_key(|&&(_, c)| c)
            .map(|&(t, _)| t)
            .unwrap_or(u32::MAX);
        if fp == gold as u32 {
            f_ok += 1;
        }
    }
    Ok(BenchResult {
        name: cfg.name.clone(),
        kind: cfg.kind.clone(),
        n,
        primary: f_ok as f64 / n.max(1) as f64,
        extras: vec![
            ("countlm".into(), c_ok as f64 / n.max(1) as f64),
            ("finder".into(), f_ok as f64 / n.max(1) as f64),
        ],
        notes: vec![
            ("kp".into(), kp.to_string()),
            ("seq_len".into(), seq_len.to_string()),
        ],
    })
}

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
    seq[seq_len - 1] = 100 + qi as u32;
    (seq, 600 + qi as u32)
}

// ── span — local vs carry bits/tok on a held stream ───────────────────────────
//
// The carry-eval reference is at `modelfold/src/bin/harness.rs::score_span` —
// this is the same measurement routed through the eval harness so the YAML can
// pin a `held:` stream and a `corpus:` to train on.

fn run_span(cfg: &BenchConfig) -> Result<BenchResult, EvalError> {
    let held_path = param_str(cfg, "held")
        .ok_or_else(|| EvalError::Bench("span requires `held:` (held-out stream)".into()))?;
    let corpus_path = param_str(cfg, "corpus")
        .ok_or_else(|| EvalError::Bench("span requires `corpus:`".into()))?;
    let order = param_usize(cfg, "order", 6);
    let vocab = param_usize(cfg, "vocab", 8192);
    let cap = param_usize(cfg, "held_cap", 30_000);

    let (reader, bpe) = build_byte_reader(corpus_path, vocab, order)?;
    let held_text = std::fs::read_to_string(held_path)
        .map_err(|e| EvalError::Io(format!("read {held_path}: {e}")))?;
    let held = bpe.encode(&held_text);
    let held = &held[..held.len().min(cap)];

    let v = bpe.vocab();
    let carry =
        crate::arch::foldlm::core::Carry::new(v, 64, 64, vec![0.99, 0.999, 0.9999], 0.95, 1.6, 7);
    let hids: Vec<usize> = held.iter().map(|&t| t as usize).collect();
    let heads = carry.read_dim() / v;
    let alphas = [0.5f32, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98];
    let (mut loc_bits, mut car_bits, mut n) = (0.0f64, 0.0f64, 0usize);
    let mut mix_bits = vec![0.0f64; alphas.len()];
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
        let tail_u: Vec<u32> = hids[(s + 1).saturating_sub(order)..s + 1]
            .iter()
            .map(|&x| x as u32)
            .collect();
        let pl = TokenReader::prob_norm(&reader.dist(&tail_u), gold as u32).max(1e-12) as f64;
        loc_bits += -pl.log2();
        car_bits += -pc.log2();
        for (a, &al) in alphas.iter().enumerate() {
            mix_bits[a] += -(al as f64 * pl + (1.0 - al as f64) * pc).max(1e-12).log2();
        }
        n += 1;
    });
    let nf = n.max(1) as f64;
    let loc_bpt = loc_bits / nf;
    let car_bpt = car_bits / nf;
    let best = mix_bits.iter().fold(f64::INFINITY, |a, &b| a.min(b)) / nf;
    Ok(BenchResult {
        name: cfg.name.clone(),
        kind: cfg.kind.clone(),
        n,
        primary: best,
        extras: vec![("local_bpt".into(), loc_bpt), ("carry_bpt".into(), car_bpt)],
        notes: vec![("held".into(), held_path.into())],
    })
}

// ── shared helpers ────────────────────────────────────────────────────────────

/// Score a continuation under a reader: sum -log2 p(t | tail) over each t in `choice`.
fn score_continuation(reader: &TokenReader, ctx: &[u32], choice: &[u32], order: usize) -> f64 {
    let mut full = ctx.to_vec();
    let mut bits = 0.0;
    for &t in choice {
        let tail = tail(&full, order);
        let p = TokenReader::prob_norm(&reader.dist(&tail), t as u32).max(1e-12);
        bits += -p.log2();
        full.push(t);
    }
    bits
}

fn sess_bits(
    reader: &TokenReader,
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
        let tl = tail(&full, order);
        bits += -TokenReader::prob_norm(&reader.dist_session(&tl, sess, w_sess), t as u32)
            .max(1e-12)
            .log2();
        full.push(t);
    }
    bits
}

fn tail(seq: &[u32], order: usize) -> Vec<u32> {
    if seq.len() <= order {
        seq.to_vec()
    } else {
        seq[seq.len() - order..].to_vec()
    }
}

/// Train a `Bpe` tokenizer + `TokenLM` reader from `corpus_path`. Mirrors the existing
/// `crate::bin::harness` setup (line 2313) — same deterministic construction so the
/// `eval` harness's numbers reproduce the existing harness's numbers on the same corpus.
fn build_byte_reader(
    corpus_path: &str,
    vocab: usize,
    order: usize,
) -> Result<(TokenReader, Bpe), EvalError> {
    use crate::{Merge, TokenLM};
    let text = std::fs::read_to_string(corpus_path)
        .map_err(|e| EvalError::Io(format!("read {corpus_path}: {e}")))?;
    let bpe = Bpe::train_with(&text, vocab.saturating_sub(256), 32, Merge::Frequency);
    let toks = bpe.encode(&text);
    let mut lm = TokenLM::with_capacity(order, bpe.vocab(), toks.len());
    lm.fold(&toks);
    Ok((lm.reader(), bpe))
}
