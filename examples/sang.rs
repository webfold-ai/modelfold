//! Sang — the counter that learned to talk. A conversational countlm: a GLOBAL table (the trained
//! corpus) + a live SESSION table (the running conversation) read together (`Reader::dist_session`,
//! the `Model.lean genDistKN` mechanism). Order is unbounded (hashed context above 8) so it sees the
//! whole prompt line; the session gives in-context learning (tell it a fact, it repeats it).
//!
//!   cargo run --release -p modelfold --example sang            # REPL (type to Sang)
//!   cargo run --release -p modelfold --example sang -- demo    # scripted demo (no TTY)
use modelfold::CountLM;
use std::io::{BufRead, Write};

const ORDER: usize = 32;
const W_SESS: i32 = 12; // the session boost (Model.lean wSess) — in-context evidence wins its suffix

/// Greedy generate one reply, reading global+session together, stopping at the sentence boundary
/// (a terminator + space, or newline). The stop matters: greedy argmax on a count table LOCKS
/// onto its highest-count continuation and repeats it forever — the "sputter" (`SpinorRecall.lean`
/// `decay_recall_settles`, a settled fixed point). One sentence per turn sidesteps it.
fn reply(
    g: &modelfold::countlm::Reader,
    s: &modelfold::countlm::Reader,
    prompt: &[u8],
    max_sent: usize,
) -> Vec<u8> {
    let mut ctx = prompt.to_vec();
    let mut out = Vec::new();
    let mut sentences = 0usize;
    for _ in 0..160 {
        let nb = g.argmax_session(&ctx[ctx.len().saturating_sub(ORDER)..], s, W_SESS);
        if nb == b'\n' {
            break;
        }
        out.push(nb);
        ctx.push(nb);
        // stop after `max_sent` sentence terminators (the anti-sputter: greedy argmax on a count
        // table LOCKS onto its highest-count continuation — `SpinorRecall.lean decay_recall_settles`,
        // a settled fixed point — so bound the turn by sentence count).
        if matches!(nb, b'.' | b'!' | b'?') {
            sentences += 1;
            if sentences >= max_sent {
                break;
            }
        }
    }
    out
}

fn main() {
    // global = the instruct seed (Sang's trained voice).
    let seed = std::fs::read("/home/socol/Workspace/sanguine/data/instruct_seed.txt").unwrap();
    let mut g = CountLM::new(ORDER);
    g.fold(&seed);
    let gr = g.reader();

    // session = the running conversation, folded live (starts empty).
    let mut sess = CountLM::new(ORDER);
    let mut history: Vec<u8> = Vec::new();

    let demo = std::env::args().nth(1).as_deref() == Some("demo");
    if demo {
        // (1) identity Q&A from the GLOBAL — the prompt is the trained template "U: <q>\nA:"
        //     (NOT history-prefixed: the recent-window read must land on the actual question).
        println!("── identity (global table = the trained voice) ──");
        for u in [
            "who are you",
            "what is your name",
            "what can you do",
            "can you forget",
        ] {
            let a = reply(&gr, &sess.reader(), format!("U: {u}\nA:").as_bytes(), 3);
            println!("U: {u}\nA:{}", String::from_utf8_lossy(&a));
        }
        // (2) in-context COPY from the SESSION — the honest ICL a count model does: SUFFIX
        //     induction. Tell Sang a fact as a statement; a matching suffix completes it. This is
        //     the binding test (a token seen only in-session wins its own suffix). It is copy/recall,
        //     NOT question-inversion ("what is X" → "X is Y" is reasoning a pure counter can't do).
        println!("\n── in-context copy (session table = what you just said) ──");
        for fact in [
            "the launch code is swordfish. ",
            "grass is green. ",
            "sang runs on counts and proofs. ",
        ] {
            sess.fold(fact.as_bytes());
        }
        for probe in ["the launch code is", "grass is", "sang runs on"] {
            // one fact per fresh session so the recall is clean (a shared session bleeds across
            // facts that end in the same " is …" suffix — realistic, but noisy for the demo).
            let mut one = CountLM::new(ORDER);
            let fact = match probe {
                "the launch code is" => "the launch code is swordfish. ",
                "grass is" => "grass is green. ",
                _ => "sang runs on counts and proofs. ",
            };
            one.fold(fact.as_bytes());
            let a = reply(&gr, &one.reader(), probe.as_bytes(), 1);
            println!(
                "  \"{probe}\" -> \"{probe}{}\"",
                String::from_utf8_lossy(&a)
            );
        }
        println!("\n(the completions came from the SESSION — the seed never had them: in-context learning by the fold, exact + unfoldable)");
        let _ = &mut history;
        return;
    }

    println!("Sang — a counter that learned to talk. (empty line to quit)");
    let stdin = std::io::stdin();
    loop {
        print!("U: ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let raw = line.trim_end();
        if raw.is_empty() {
            break;
        }
        // normalize to the seed's own form (lowercase, no trailing punctuation, single spaces) —
        // "Who are you?" must hit the trained "who are you". Byte-exact matching is otherwise
        // punctuation-brittle. This fixes MISSPELLED-AS-DIFFERENT, not OOD: a phrase the seed never
        // contains still has no answer (a 40-pair table is not a chatbot — that is the corpus, not a bug).
        let u = raw.to_lowercase();
        let u = u
            .trim_end_matches(['?', '!', '.', ' '])
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let u = u.as_str();
        // the global reads the current-turn template; the session (folded with the whole
        // conversation so far) supplies in-context recall on the same window.
        let a = reply(&gr, &sess.reader(), format!("U: {u}\nA:").as_bytes(), 3);
        println!("A:{}", String::from_utf8_lossy(&a));
        let turn = format!("U: {u}\nA:{}\n", String::from_utf8_lossy(&a));
        sess.fold(turn.as_bytes());
        sess.fold(format!("{u}. ").as_bytes()); // also fold the user's raw statement (for copy recall)
        history.extend_from_slice(turn.as_bytes());
    }
}
