//! `medical::report::assertion` — the three-valued assertion layer.
//!
//! API CONTRACT — signatures fixed; `mod.rs` is implemented against them.
//! Content implemented per RSNA-KNEE-PLAN.md §3, evidence base
//! RSNA-KNEE-RESEARCH.md §4h (the ONLY verified source for cues).
//!
//! The asymmetry: negation is cheap, hedging is not.
//!
//! | Class | Lang | Cues (count where the corpus has one) | Evidence |
//! |---|---|---|---|
//! | Negation | Es | no, sin, negativo, negativos, niega (5) | NUBes: 5 cues = 87% of ALL negation, 29,682 sentences |
//! | Negation | Nl | geen (575), geen aanwijzingen voor (98), niet (71), zonder (44), geen tekenen van (21) | ContextD, 1,500 radiology reports: F 87–93%, κ 0.93 |
//! | Negation | En | no, no evidence of, without, absent, intact, negative | CheXpert family (plan §2c); no corpus count |
//! | Hedge | Es | probable, posible, compatible con, sospecha de, parece | NUBes top-5; <48% coverage — tail absorbed by Unknown |
//! | Hedge | En | suspected, likely, cannot exclude, possible | safe family; no corpus count |
//! | Hedge | Nl | (none) | no usable Dutch hedge lexicon (F 0.13–0.44) — never invented |
//! | PostOp | Nl | status na (79), voorgeschiedenis (39), vg (11) | ContextD temporality (plan §4f/§4h) |
//! | PostOp | Es | antecedentes, postoperatorio | high-confidence equivalents; no corpus count |
//! | Excluded | all | pa, oma | 14% of ContextD false positives |
//!
//! Resolution: PostOp > Negated > Hedged > Asserted (a post-op knee's
//! "no tear" is still post-op). `Lang::Other` is ALWAYS `Unknown` — the
//! pipeline must never fabricate negation on an unverified lexicon.
//! ContextD's temporal triggers (`indien`, `als er`) are NOT negation.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use super::Lang;

/// Clause-level assertion state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Assertion {
    Asserted,
    Negated,
    Hedged,
    /// Post-operative marker present: masks meniscus/ligament labels.
    PostOp,
    /// No verified cue resolves the clause (unverified language, or a
    /// clause consisting only of excluded tokens).
    Unknown,
}

/// Resolve one sentence (any case, diacritics tolerated) against the
/// verified cue tables, per language. Negation cue in the same clause →
/// Negated; hedge cue → Hedged; post-op marker → PostOp; nothing →
/// Asserted; language without verified cues, or a clause consisting only
/// of excluded tokens → Unknown. Priority: PostOp > Negated > Hedged.
pub fn assert_clause(sentence: &str, lang: Lang) -> Assertion {
    if lang == Lang::Other {
        return Assertion::Unknown;
    }
    let norm = normalize(sentence);
    let toks = clause_tokens(&norm);
    if toks.iter().all(|t| EXCLUDED_TOKENS.contains(t)) {
        // Empty clause and all-excluded clauses both land here: no
        // verified cue resolves them (plan §3: "pa" alone is dad or
        // pathology — never a finding).
        return Assertion::Unknown;
    }
    if cues_match(&norm, &toks, lang, POSTOP_CUES) {
        Assertion::PostOp
    } else if cues_match(&norm, &toks, lang, NEGATION_CUES) {
        Assertion::Negated
    } else if cues_match(&norm, &toks, lang, HEDGE_CUES) {
        Assertion::Hedged
    } else {
        Assertion::Asserted
    }
}

/// Verified negation cues, (lowercased cue, language). ES five (NUBes —
/// 87% of all negation, no per-cue counts); NL five (ContextD — counts
/// 575/98/71/44/21, F 87–93%, κ 0.93); EN six (CheXpert family — no
/// corpus count). `indien`/`als er` are deliberately absent: they are
/// ContextD temporality triggers, not negation.
pub const NEGATION_CUES: &[(&str, Lang)] = &[
    ("no", Lang::Es),
    ("sin", Lang::Es),
    ("negativo", Lang::Es),
    ("negativos", Lang::Es),
    ("niega", Lang::Es),
    ("geen", Lang::Nl),
    ("geen aanwijzingen voor", Lang::Nl),
    ("niet", Lang::Nl),
    ("zonder", Lang::Nl),
    ("geen tekenen van", Lang::Nl),
    ("no", Lang::En),
    ("no evidence of", Lang::En),
    ("without", Lang::En),
    ("absent", Lang::En),
    ("intact", Lang::En),
    ("negative", Lang::En),
];

/// Verified hedge cues, (lowercased cue, language). Deliberately sparse
/// — under-recall is accepted; the Unknown class absorbs the tail. ES
/// top-5 (NUBes, <48% coverage); EN safe family (no corpus count). NL
/// has NO entries: no usable Dutch radiology hedge lexicon exists
/// (ContextD hypotheticals F 0.13–0.44) — inventing one is forbidden.
pub const HEDGE_CUES: &[(&str, Lang)] = &[
    ("probable", Lang::Es),
    ("posible", Lang::Es),
    ("compatible con", Lang::Es),
    ("sospecha de", Lang::Es),
    ("parece", Lang::Es),
    ("suspected", Lang::En),
    ("likely", Lang::En),
    ("cannot exclude", Lang::En),
    ("possible", Lang::En),
];

/// Post-op / temporality markers: `status na` (79), `voorgeschiedenis`
/// (39), `VG` (11) — ContextD verified. Spanish equivalents only where
/// high-confidence (`antecedentes`, `postoperatorio`; no corpus count).
/// `previa`/`previo` excluded — too frequent as a plain "previous"
/// adjective (would false-positive on non-surgical mentions). English
/// `status post` excluded — unverified (plan §1.4 gate).
pub const POSTOP_CUES: &[(&str, Lang)] = &[
    ("status na", Lang::Nl),
    ("voorgeschiedenis", Lang::Nl),
    ("vg", Lang::Nl),
    ("antecedentes", Lang::Es),
    ("postoperatorio", Lang::Es),
];

/// Lexical-ambiguity exclusions: `pa` (dad or pathology), `oma` (grandma
/// or acute otitis media) — 14% of ContextD false positives. A clause
/// consisting only of excluded tokens is Unknown. Minimal by design; any
/// addition must clear the plan §1.4 verification gate.
pub const EXCLUDED_TOKENS: &[&str] = &["pa", "oma"];

/// Lowercase and fold Latin-1 diacritics so "Lesión" matches "lesion".
/// Shared with the pipeline (`mod.rs`) — both sides of every match are
/// normalized with this.
pub fn normalize(s: &str) -> String {
    s.chars()
        .map(strip_diacritics)
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Fold accented Latin-1 letters to their base ASCII form.
fn strip_diacritics(c: char) -> char {
    match c {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'a',
        'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' => 'o',
        'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
        'ñ' | 'Ñ' => 'n',
        'ç' | 'Ç' => 'c',
        'ý' | 'ÿ' | 'Ý' | 'Ÿ' => 'y',
        other => other,
    }
}

/// Whitespace-split tokens with edge punctuation trimmed ("no." → "no").
fn clause_tokens(norm: &str) -> Vec<&str> {
    norm.split_whitespace()
        .filter_map(|t| {
            let t = t.trim_matches(|c: char| !c.is_alphanumeric());
            (!t.is_empty()).then_some(t)
        })
        .collect()
}

/// Any cue for `lang` firing in the clause. Cues ≤3 chars require a
/// whole-token match ("no" must not hit "node"; "vg" standalone only);
/// longer cues are substring-matched (contract: word-boundary only for
/// short cues).
fn cues_match(norm: &str, toks: &[&str], lang: Lang, cues: &[(&str, Lang)]) -> bool {
    cues.iter()
        .any(|(cue, cue_lang)| *cue_lang == lang && cue_fires(cue, norm, toks))
}

fn cue_fires(cue: &str, norm: &str, toks: &[&str]) -> bool {
    if cue.chars().count() <= 3 {
        toks.contains(&cue)
    } else {
        norm.contains(cue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medical::report::Lang;

    #[test]
    fn es_negation_cues() {
        assert_eq!(
            assert_clause("no hay desgarro del menisco medial", Lang::Es),
            Assertion::Negated
        );
        assert_eq!(
            assert_clause("sin evidencia de rotura", Lang::Es),
            Assertion::Negated
        );
    }

    #[test]
    fn es_hedge_cues() {
        assert_eq!(
            assert_clause("posible lesión del ligamento cruzado anterior", Lang::Es),
            Assertion::Hedged
        );
    }

    #[test]
    fn nl_negation_cues() {
        assert_eq!(
            assert_clause("geen aanwijzingen voor letsel", Lang::Nl),
            Assertion::Negated
        );
        assert_eq!(assert_clause("geen scheur", Lang::Nl), Assertion::Negated);
    }

    #[test]
    fn en_negation_cues() {
        assert_eq!(
            assert_clause("The ACL is intact.", Lang::En),
            Assertion::Negated
        );
        assert_eq!(
            assert_clause("No joint effusion.", Lang::En),
            Assertion::Negated
        );
    }

    #[test]
    fn nl_postop_cues() {
        assert_eq!(
            assert_clause("status na meniscus repair", Lang::Nl),
            Assertion::PostOp
        );
        assert_eq!(
            assert_clause("voorgeschiedenis meniscusletsel", Lang::Nl),
            Assertion::PostOp
        );
        assert_eq!(assert_clause("VG", Lang::Nl), Assertion::PostOp);
    }

    #[test]
    fn excluded_tokens_alone_are_unknown() {
        assert_eq!(assert_clause("pa", Lang::Nl), Assertion::Unknown);
        assert_eq!(assert_clause("oma", Lang::Nl), Assertion::Unknown);
        assert_eq!(assert_clause("pa oma", Lang::Nl), Assertion::Unknown);
    }

    #[test]
    fn short_cues_need_token_boundaries() {
        assert_eq!(
            assert_clause("The meniscus is normal.", Lang::En),
            Assertion::Asserted
        );
        assert_eq!(assert_clause("normal", Lang::En), Assertion::Asserted);
        assert_eq!(assert_clause("node", Lang::En), Assertion::Asserted);
        assert_eq!(assert_clause("No.", Lang::En), Assertion::Negated);
    }

    #[test]
    fn other_language_is_always_unknown() {
        assert_eq!(
            assert_clause("no hay desgarro", Lang::Other),
            Assertion::Unknown
        );
        assert_eq!(
            assert_clause("geen letsel", Lang::Other),
            Assertion::Unknown
        );
        assert_eq!(
            assert_clause("there is a tear", Lang::Other),
            Assertion::Unknown
        );
    }

    #[test]
    fn priority_postop_over_negation() {
        assert_eq!(
            assert_clause("geen scheur, status na reparatie", Lang::Nl),
            Assertion::PostOp
        );
    }

    #[test]
    fn negation_beats_hedge() {
        assert_eq!(
            assert_clause("sin probable desgarro", Lang::Es),
            Assertion::Negated
        );
    }

    #[test]
    fn nl_temporal_triggers_are_not_negation() {
        assert_eq!(
            assert_clause("indien er letsel is", Lang::Nl),
            Assertion::Asserted
        );
        assert_eq!(
            assert_clause("als er letsel is", Lang::Nl),
            Assertion::Asserted
        );
    }

    #[test]
    fn nl_has_no_hedge_cues() {
        assert_eq!(
            assert_clause("mogelijk letsel", Lang::Nl),
            Assertion::Asserted
        );
    }

    #[test]
    fn empty_clause_is_unknown() {
        assert_eq!(assert_clause("", Lang::Nl), Assertion::Unknown);
        assert_eq!(assert_clause("   ", Lang::Nl), Assertion::Unknown);
    }

    #[test]
    fn diacritics_and_case_are_stripped_for_matching() {
        assert_eq!(
            assert_clause("posible lesión del ligamento", Lang::Es),
            Assertion::Hedged
        );
        assert_eq!(
            assert_clause("NO HAY DESGARRO", Lang::Es),
            Assertion::Negated
        );
    }
}
