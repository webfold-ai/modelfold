//! Auto's `spec/synthesis.md` / ADR-0005, restood: bottom-up enumerative program synthesis over a   CITATION-EXEMPT: Auto's own spec, a tree outside `fold`
//! closed, total, straight-line DSL, shortest-first, with observational-equivalence pruning. This
//! is the EXACT-program path for fully-deterministic behavior — complementary to
//! [`crate::auto::AutoUnit`]'s statistical distillation, which handles the fuzzy residue synthesis can't
//! reach. Auto's own architecture tries this first (cheaper, verifiable, zero error) and falls
//! back to a learned model only when no exact program fits.
//!
//! The DSL deliberately has no input-equality branching, so a lookup-table/memo solution is
//! inexpressible by construction — a fitting program is structurally forced to *compute*, exactly
//! Auto's own reasoning for the shape of its DSL.
//!
//! Parameters (delimiters, prefix/suffix lengths, constants) are **mined from the observations
//! themselves**, never invented — Auto's own discipline, reproduced here: a delimiter candidate
//! must actually appear in some input; a `Const` candidate must actually equal some recorded
//! output; a `Prefix`/`Suffix` length candidate must equal some recorded output's length.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::collections::HashSet;

/// One program in the closed DSL. `eval` is total (never panics, never partial) over any input.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Prog {
    /// The identity: return the input unchanged.
    Input,
    /// Ignore the input; always return this constant.
    Const(String),
    Lower(Box<Prog>),
    Upper(Box<Prog>),
    Trim(Box<Prog>),
    /// The first `n` characters (fewer if the string is shorter).
    Prefix(Box<Prog>, usize),
    /// The last `n` characters (fewer if the string is shorter).
    Suffix(Box<Prog>, usize),
    /// Split on `delim`, take field `n` (empty string if there's no such field).
    SplitNth(Box<Prog>, String, usize),
}

impl Prog {
    #[must_use]
    pub fn eval(&self, input: &str) -> String {
        match self {
            Prog::Input => input.to_string(),
            Prog::Const(s) => s.clone(),
            Prog::Lower(p) => p.eval(input).to_lowercase(),
            Prog::Upper(p) => p.eval(input).to_uppercase(),
            Prog::Trim(p) => p.eval(input).trim().to_string(),
            Prog::Prefix(p, n) => p.eval(input).chars().take(*n).collect(),
            Prog::Suffix(p, n) => {
                let s = p.eval(input);
                let len = s.chars().count();
                s.chars().skip(len.saturating_sub(*n)).collect()
            }
            Prog::SplitNth(p, delim, n) => p
                .eval(input)
                .split(delim.as_str())
                .nth(*n)
                .unwrap_or("")
                .to_string(),
        }
    }

    /// Node count — the enumeration order (shortest-first).
    #[must_use]
    pub fn size(&self) -> usize {
        match self {
            Prog::Input | Prog::Const(_) => 1,
            Prog::Lower(p) | Prog::Upper(p) | Prog::Trim(p) => 1 + p.size(),
            Prog::Prefix(p, _) | Prog::Suffix(p, _) => 1 + p.size(),
            Prog::SplitNth(p, _, _) => 1 + p.size(),
        }
    }
}

/// Auto's own three honest outcomes — never a fourth "probably close enough".
#[derive(Debug, Clone, PartialEq)]
pub enum SynthResult {
    /// The smallest program (by [`Prog::size`]) that reproduces every recorded output exactly.
    Found(Prog),
    /// The same input was recorded with two different outputs — refuses before search runs,
    /// matching Auto's own "refuses before search runs" for self-contradicting evidence.
    ConflictingObservations,
    /// Exhausted the depth or state budget without finding an exact program — an honest outcome,
    /// not an error: most real behavior is NOT a pure string transform, and synthesis should say
    /// so plainly rather than force a fit.
    BudgetExhausted { explored: usize },
}

/// Mine delimiter candidates from the inputs themselves: every distinct non-alphanumeric ASCII
/// byte that actually occurs in some input, as a single-character delimiter.
fn mine_delimiters(observations: &[(String, String)]) -> Vec<String> {
    let mut set = HashSet::new();
    for (input, _) in observations {
        for b in input.bytes() {
            if b.is_ascii() && !b.is_ascii_alphanumeric() && !b.is_ascii_whitespace() {
                set.insert((b as char).to_string());
            }
        }
        if input.contains(' ') {
            set.insert(" ".to_string());
        }
    }
    let mut v: Vec<String> = set.into_iter().collect();
    v.sort();
    v
}

/// Mine constant candidates: every distinct recorded output (a `Const` is only ever offered if it
/// actually equals some real recorded output — never invented).
fn mine_consts(observations: &[(String, String)]) -> Vec<String> {
    let mut set: HashSet<&str> = HashSet::new();
    for (_, output) in observations {
        set.insert(output.as_str());
    }
    let mut v: Vec<String> = set.into_iter().map(str::to_string).collect();
    v.sort();
    v
}

/// Mine prefix/suffix length candidates: every distinct character-length among the recorded
/// outputs.
fn mine_lengths(observations: &[(String, String)]) -> Vec<usize> {
    let mut set: HashSet<usize> = HashSet::new();
    for (_, output) in observations {
        set.insert(output.chars().count());
    }
    let mut v: Vec<usize> = set.into_iter().filter(|&n| n > 0).collect();
    v.sort_unstable();
    v
}

/// Bottom-up enumerative synthesis, shortest-first, with observational-equivalence pruning: two
/// candidate programs producing the IDENTICAL output vector across every input collapse into one
/// equivalence class (only the first/smallest is kept to extend further) — this is what makes the
/// enumeration tractable, and is Auto's own stated key mechanism.
pub fn synthesize(
    observations: &[(String, String)],
    max_depth: usize,
    max_states: usize,
) -> SynthResult {
    // Refuse before search runs on self-contradicting evidence (Auto's own rule).
    let mut seen_inputs: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
    for (input, output) in observations {
        if let Some(&prior) = seen_inputs.get(input.as_str()) {
            if prior != output.as_str() {
                return SynthResult::ConflictingObservations;
            }
        } else {
            seen_inputs.insert(input.as_str(), output.as_str());
        }
    }
    if observations.is_empty() {
        return SynthResult::Found(Prog::Input);
    }

    let target: Vec<&str> = observations.iter().map(|(_, o)| o.as_str()).collect();
    let inputs: Vec<&str> = observations.iter().map(|(i, _)| i.as_str()).collect();
    let output_vec = |p: &Prog| -> Vec<String> { inputs.iter().map(|i| p.eval(i)).collect() };
    let matches_target = |v: &[String]| v.iter().zip(target.iter()).all(|(a, b)| a == b);

    let delimiters = mine_delimiters(observations);
    let consts = mine_consts(observations);
    let lengths = mine_lengths(observations);

    let mut explored = 0usize;
    let mut frontier: Vec<Prog> = vec![Prog::Input];
    frontier.extend(consts.iter().map(|c| Prog::Const(c.clone())));

    let mut seen_output_vectors: HashSet<Vec<String>> = HashSet::new();
    let mut all_progs: Vec<Prog> = Vec::new();

    for depth in 0..=max_depth {
        let mut next_frontier = Vec::new();
        for p in &frontier {
            explored += 1;
            if explored > max_states {
                return SynthResult::BudgetExhausted { explored };
            }
            let ov = output_vec(p);
            if matches_target(&ov) {
                return SynthResult::Found(p.clone());
            }
            if seen_output_vectors.insert(ov) {
                all_progs.push(p.clone()); // genuinely new behavior — worth extending
            }
        }
        if depth == max_depth {
            break;
        }
        for p in &all_progs {
            let b = Box::new(p.clone());
            next_frontier.push(Prog::Lower(b.clone()));
            next_frontier.push(Prog::Upper(b.clone()));
            next_frontier.push(Prog::Trim(b.clone()));
            for &n in &lengths {
                next_frontier.push(Prog::Prefix(b.clone(), n));
                next_frontier.push(Prog::Suffix(b.clone(), n));
            }
            for d in &delimiters {
                for field in 0..4 {
                    next_frontier.push(Prog::SplitNth(b.clone(), d.clone(), field));
                }
            }
        }
        all_progs.clear();
        frontier = next_frontier;
    }
    SynthResult::BudgetExhausted { explored }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_lowercase_transform() {
        let obs = vec![
            ("HELLO".to_string(), "hello".to_string()),
            ("World".to_string(), "world".to_string()),
            ("FoO".to_string(), "foo".to_string()),
        ];
        match synthesize(&obs, 3, 10_000) {
            SynthResult::Found(p) => {
                for (i, o) in &obs {
                    assert_eq!(p.eval(i), *o);
                }
            }
            other => panic!("expected Found, got {other:?}"),
        }
    }

    #[test]
    fn finds_split_field_extraction() {
        // "the secretly-a-parser" shape: extract the order number after "order "
        let obs = vec![
            ("refund order 12345 please".to_string(), "12345".to_string()),
            ("refund order 998 please".to_string(), "998".to_string()),
            ("refund order 42 please".to_string(), "42".to_string()),
        ];
        match synthesize(&obs, 3, 50_000) {
            SynthResult::Found(p) => {
                for (i, o) in &obs {
                    assert_eq!(p.eval(i), *o);
                }
                // must actually compute, not memorize -- check it generalizes to an unseen input
                assert_eq!(p.eval("refund order 77777 please"), "77777");
            }
            other => panic!("expected Found, got {other:?}"),
        }
    }

    #[test]
    fn conflicting_observations_refuses_before_search() {
        let obs = vec![
            ("same input".to_string(), "a".to_string()),
            ("same input".to_string(), "b".to_string()),
        ];
        assert_eq!(
            synthesize(&obs, 3, 10_000),
            SynthResult::ConflictingObservations
        );
    }

    #[test]
    fn free_text_generation_honestly_exhausts_the_budget() {
        // no pure string transform produces these outputs from these inputs -- must NOT force a
        // fit; a fitting program simply doesn't exist in this DSL.
        let obs = vec![
            (
                "tell me a joke".to_string(),
                "Why did the chicken cross the road? To get to the other side.".to_string(),
            ),
            (
                "summarize the meeting".to_string(),
                "The team agreed to ship on Friday.".to_string(),
            ),
        ];
        match synthesize(&obs, 2, 5_000) {
            SynthResult::BudgetExhausted { .. } => {}
            other => panic!("expected BudgetExhausted (no fitting program exists), got {other:?}"),
        }
    }

    #[test]
    fn constant_output_finds_the_const_program() {
        let obs = vec![
            ("anything one".to_string(), "OK".to_string()),
            ("anything two".to_string(), "OK".to_string()),
        ];
        match synthesize(&obs, 2, 1_000) {
            SynthResult::Found(Prog::Const(c)) => assert_eq!(c, "OK"),
            other => panic!("expected Found(Const(\"OK\")), got {other:?}"),
        }
    }
}
