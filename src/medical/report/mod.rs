//! `medical::report` — the RSNA knee report → four-state label extractor.
//!
//! Four states per (study, label): Positive / Negative / Uncertain /
//! Blank. The state rule (RSNA-KNEE-PLAN.md §1.3):
//!
//!   - Positive: asserted in IMPRESSION ∪ primary slot.
//!   - Negative: negated in the slot only (impression negatives are
//!     ignored — a report that never engages the finding's slot is
//!     low-information).
//!   - Blank: the slot section itself is absent (or post-op-masked for
//!     the meniscus/ligament labels, plan §3).
//!   - Uncertain: hedged, history-conditional without trauma context,
//!     blanket "tricompartmental" (all three OA labels), Degenerative
//!     meniscal signal (not a tear), "thinning"-grade OA, or any
//!     assertion in a language without a verified lexicon (`Lang::Other`
//!     — negation is never fabricated, plan §1.4).
//!
//! Trap 2c — implicit negatives: `normal|unremarkable|intact` is a
//! negation family (CheXpert), and template 303 ships its negatives
//! pre-written. A report-level "Normal MRI" negates all labels UNLESS a
//! slot asserts a positive — slot-positive wins, and the contradiction
//! marks the other labels Uncertain (specific beats global).
//!
//! All matching runs on the NORMALIZED report: lowercase, diacritics
//! folded (`assertion::normalize`). `Evidence.span` is a byte span into
//! that normalized text, not the original.
//!
//! The ontology (`ontology::term_tables`) is the single source of truth
//! for CONCEPTS; the static tables in `lexicon`/`assertion` are the
//! runtime fallback, and the marriage test guarantees they agree.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

pub mod assertion;
pub mod lexicon;
pub mod ontology;

use lexicon::TermKind;

/// The 12 targets, in competition order (matches `examples/knee_mri.rs`
/// and the ontology `knee_finding` codes).
pub const LABELS: [&str; 12] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
];

/// Report language. Detection is corpus-measured (distinctive function
/// words); `En`/`Es`/`Nl` have verified negation lexicons, `Other` falls
/// back to Uncertain on any assertion (never fabricated negation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    En,
    Es,
    Nl,
    Other,
}

/// The four-state label.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Positive,
    Negative,
    Uncertain,
    Blank,
}

/// Template-303 report blocks (RSNA-KNEE-PLAN.md §1.2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    Menisci,
    Ligaments,
    ExtensorMechanism,
    Fluid,
    OsseousArticular,
    Impression,
}

/// One piece of evidence for a label. `span` is a byte span into the
/// NORMALIZED report text.
#[derive(Clone, Debug)]
pub struct Evidence {
    pub slot: Slot,
    pub span: (usize, usize),
    pub cue: String,
    pub state: State,
}

/// The extractor output for one (study, label) pair.
#[derive(Clone, Debug)]
pub struct LabelResult {
    pub label: u8,
    pub state: State,
    pub evidence: Vec<Evidence>,
}

// ── language detection ────────────────────────────────────────────────

/// Distinctive function words per language (no cross-language
/// collisions). Detection is a heuristic: the best count wins only if it
/// is ≥1 and strictly beats the runner-up; ties → `Other`.
const STOP_EN: &[&str] = &[
    "the", "and", "with", "within", "was", "is", "are", "of", "a", "an", "there", "after", "from",
    "for",
];
const STOP_ES: &[&str] = &[
    "el", "la", "los", "las", "hay", "del", "una", "unos", "sin", "con",
];
const STOP_NL: &[&str] = &[
    "het",
    "een",
    "geen",
    "niet",
    "van",
    "aanwijzingen",
    "tekenen",
];

/// Detect the report language: whole-token counts of the distinctive
/// function-word sets over the normalized text. The language with the
/// most hits wins only if it has ≥1 hit and strictly beats the runner-up;
/// otherwise `Other` (an unverified language must not be guessed).
pub fn detect_lang(report: &str) -> Lang {
    detect_lang_norm(&assertion::normalize(report))
}

/// The same on already-normalized text — the pipeline's hot path
/// normalizes once and reuses.
fn detect_lang_norm(norm: &str) -> Lang {
    let count = |set: &[&str]| norm.split_whitespace().filter(|t| set.contains(&t)).count();
    let (n_en, n_es, n_nl) = (count(STOP_EN), count(STOP_ES), count(STOP_NL));
    let best = n_en.max(n_es).max(n_nl);
    if best < 1 {
        return Lang::Other;
    }
    if n_en == best && n_en > n_es && n_en > n_nl {
        Lang::En
    } else if n_es == best && n_es > n_en && n_es > n_nl {
        Lang::Es
    } else if n_nl == best && n_nl > n_en && n_nl > n_es {
        Lang::Nl
    } else {
        Lang::Other
    }
}

// ── section-aware segmentation ───────────────────────────────────────

/// Split the report into template-303 blocks. Offsets are byte spans
/// into the NORMALIZED report. Text before the first header is
/// Impression; text after the last header belongs to that header's slot.
/// No header match → one Impression segment over the whole report
/// (free-text fallback — positive assertions there are still
/// authoritative, §1.3).
pub fn segment(report: &str) -> Vec<(Slot, usize, usize)> {
    segment_norm(&assertion::normalize(report), detect_lang(report))
}

/// The same on already-normalized text with the language known — the
/// pipeline's hot path (one normalize per report, not three).
fn segment_norm(norm: &str, lang: Lang) -> Vec<(Slot, usize, usize)> {
    let mut hits: Vec<(usize, usize, Slot)> = Vec::new(); // (start, len, slot)
    for (header, slot) in lexicon::section_headers(lang) {
        let h = assertion::normalize(header);
        let mut from = 0usize;
        while let Some(p) = norm[from..].find(&h) {
            let pos = from + p;
            hits.push((pos, h.len(), *slot));
            from = pos + h.len();
        }
    }
    if hits.is_empty() {
        return vec![(Slot::Impression, 0, norm.len())];
    }
    // Longest header wins at a shared start ("OSSEOUS/ARTICULAR" over
    // "OSSEOUS"); then order by position.
    hits.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    hits.dedup_by(|a, b| a.0 == b.0);

    let end = norm.len();
    let mut segs: Vec<(Slot, usize, usize)> = Vec::new();
    if hits[0].0 > 0 {
        segs.push((Slot::Impression, 0, hits[0].0));
    }
    for w in hits.windows(2) {
        let (s1, _, slot1) = w[0];
        let (s2, _, _) = w[1];
        if s1 < s2 {
            segs.push((slot1, s1, s2));
        }
    }
    let (last, _, last_slot) = hits[hits.len() - 1];
    if last < end {
        segs.push((last_slot, last, end));
    }
    // Merge adjacent same-slot segments.
    let mut merged: Vec<(Slot, usize, usize)> = Vec::with_capacity(segs.len());
    for (slot, s, e) in segs {
        if let Some(last_m) = merged.last_mut() {
            if last_m.0 == slot && last_m.2 == s {
                last_m.2 = e;
                continue;
            }
        }
        merged.push((slot, s, e));
    }
    merged
}

// ── sentence splitting ───────────────────────────────────────────────

/// Sentence (start, end) spans within a segment, split on `. ; ! ?`
/// and newlines. The assertion layer operates per sentence (clause-level
/// scope, plan §3).
fn sentences(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | ';' | '!' | '?' | '\n') {
            if i > start {
                out.push((start, i));
            }
            start = i + 1;
        }
    }
    if start < text.len() {
        out.push((start, text.len()));
    }
    out
}

// ── term matching ────────────────────────────────────────────────────

/// All (start, end) occurrences of `term` in `text`.
fn term_occurs(text: &str, term: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(p) = text[from..].find(term) {
        let s = from + p;
        out.push((s, s + term.len()));
        from = s + term.len();
    }
    out
}

/// Greedy non-overlapping matches: longest term first at each start,
/// then left-to-right. Prevents "degenerative tear" being read as the
/// Positive "tear". Items are (start, end, payload).
fn non_overlapping(matches: Vec<(usize, usize, usize)>) -> Vec<(usize, usize, usize)> {
    let mut m = matches;
    m.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut taken: Vec<(usize, usize)> = Vec::new();
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    for (s, e, ti) in m {
        if taken.iter().any(|(ts, te)| s < *te && e > *ts) {
            continue;
        }
        taken.push((s, e));
        out.push((s, e, ti));
    }
    out
}

// ── per-label machinery ──────────────────────────────────────────────

/// Post-op masking applies to the meniscus and ligament labels only
/// (plan §3: grade-3 signal persists post-repair; OA/effusion survive
/// the filter).
fn masked_by_postop(label: u8) -> bool {
    matches!(label, 0 | 1 | 2 | 3)
}

/// Primary slot(s) per label (plan §1.2 slot map).
fn primary_slots(label: u8) -> &'static [Slot] {
    match label {
        0 | 1 => &[Slot::Ligaments],
        2 | 3 => &[Slot::Menisci],
        4 | 5 | 6 => &[Slot::OsseousArticular],
        7 | 8 | 9 => &[Slot::Fluid],
        10 | 11 => &[Slot::OsseousArticular],
        _ => &[],
    }
}

/// Anatomy qualifiers per shared-slot label: when a sentence names a
/// SIBLING's anatomy and not this label's, the term does not fire here.
/// (acl_tear vs mcl_tear share the LIGAMENTS terms; medial vs lateral
/// meniscus share the MENISCI terms.) EN/ES/NL forms.
const QUALIFIERS: &[(u8, &[&str])] = &[
    (
        0,
        &[
            "acl",
            "anterior cruciate",
            "ligamento cruzado anterior",
            "cruzado anterior",
            "lca",
            "voorste kruisband",
            "vkb",
        ],
    ),
    (
        1,
        &[
            "mcl",
            "medial collateral",
            "ligamento colateral medial",
            "colateral medial",
            "lcm",
            "mediale collaterale",
        ],
    ),
    (
        2,
        &[
            "medial meniscus",
            "medial menisco",
            "medial meniscal",
            "menisco medial",
            "mediale meniscus",
        ],
    ),
    (
        3,
        &[
            "lateral meniscus",
            "lateral menisco",
            "lateral meniscal",
            "menisco lateral",
            "laterale meniscus",
        ],
    ),
];

/// Cross-slot structure words: a sentence explicitly about a DIFFERENT
/// structure must not fire this label's shared terms ("rotura del
/// menisco medial" is not an ACL tear; "ACL tear" is not a meniscus
/// finding).
const OTHER_ANATOMY: &[(u8, &[&str])] = &[
    (0, &["menisc"]),
    (1, &["menisc"]),
    (
        2,
        &[
            "acl",
            "anterior cruciate",
            "pcl",
            "posterior cruciate",
            "mcl",
            "medial collateral",
            "cruzado",
            "colateral",
            "kruisband",
            "collateraal",
        ],
    ),
    (
        3,
        &[
            "acl",
            "anterior cruciate",
            "pcl",
            "posterior cruciate",
            "mcl",
            "medial collateral",
            "cruzado",
            "colateral",
            "kruisband",
            "collateraal",
        ],
    ),
];

/// The term table for one label: (term, kind). OA descriptors are
/// compartment-split here (trap 2b); contusion/fracture are split by
/// their own vocabulary.
fn label_terms(label: u8, lang: Lang) -> Vec<(String, TermKind)> {
    let mut out: Vec<(String, TermKind)> = Vec::new();
    match label {
        0 | 1 | 2 | 3 => {
            let slot = if label < 2 {
                Slot::Ligaments
            } else {
                Slot::Menisci
            };
            for (t, k) in lexicon::slot_terms(slot, lang) {
                out.push((t.to_string(), *k));
            }
        }
        4 | 5 | 6 => {
            // Medial OA: medial descriptors from both the
            // OsseousArticular and Menisci tables (the medial compartment
            // is often described in the meniscus block). Lateral OA:
            // lateral descriptors only. PF OA: the PF table, searched in
            // both OsseousArticular and ExtensorMechanism segments.
            for (t, k) in lexicon::oa_descriptors(Slot::OsseousArticular, lang) {
                let scoped = match label {
                    4 => t.contains("medial"),
                    5 => t.contains("lateral"),
                    _ => false, // PF terms live in the PF table
                };
                if scoped {
                    out.push((t.to_string(), *k));
                }
            }
            if label == 4 {
                for (t, k) in lexicon::oa_descriptors(Slot::Menisci, lang) {
                    out.push((t.to_string(), *k));
                }
            }
            if label == 6 {
                for (t, k) in lexicon::oa_descriptors(Slot::ExtensorMechanism, lang) {
                    out.push((t.to_string(), *k));
                }
            }
            // Blanket "tricompartmental": Degenerative → Uncertain on
            // all three OA labels (plan §2b / RESEARCH §4e).
            if let Some((t, k)) = lexicon::oa_descriptors(Slot::OsseousArticular, lang)
                .iter()
                .find(|(t, _)| *t == "tricompartmental" || *t == "tricompartimental")
            {
                out.push((t.to_string(), *k));
            }
        }
        // The FLUID slot governs three DISTINCT labels and they must not share a term list.
        // Handing all of `slot_terms(Fluid)` to 7, 8 and 9 alike made any fluid word fire all
        // three, so Effusion / Synovitis / Baker's came out byte-identical — measured
        // 2026-08-15 on the real corpus: the same 1282/1076/1/2048 four-state distribution and
        // the same 0.6096 CV AUC for all three, i.e. 3 of the 12 macro terms were one signal
        // triplicated. The host's spec separates them sharply ("a moderate or large amount of
        // fluid distending the joint" vs "inflammation and thickening of the synovial lining"
        // vs "a moderate or large fluid collection in the characteristic location behind the
        // knee"), so the filter below is the same shape as the Contusion/Fracture split at 10/11.
        7 => {
            for (t, k) in lexicon::slot_terms(Slot::Fluid, lang) {
                if t.contains("effus") || t.contains("derrame") {
                    out.push((t.to_string(), *k));
                }
            }
        }
        8 => {
            for (t, k) in lexicon::slot_terms(Slot::Fluid, lang) {
                if t.contains("synov") || t.contains("sinov") {
                    out.push((t.to_string(), *k));
                }
            }
        }
        9 => {
            for (t, k) in lexicon::slot_terms(Slot::Fluid, lang) {
                if t.contains("baker") || t.contains("poplite") || t.contains("poplíte") {
                    out.push((t.to_string(), *k));
                }
            }
        }
        10 => {
            // Contusion: the contusion/bruise/edema family (excludes
            // "fracture" words — the fracture line is a different label).
            for (t, k) in lexicon::slot_terms(Slot::OsseousArticular, lang) {
                if !t.contains("fracture") {
                    out.push((t.to_string(), *k));
                }
            }
        }
        11 => {
            for (t, k) in lexicon::slot_terms(Slot::OsseousArticular, lang) {
                if t.contains("fracture") {
                    out.push((t.to_string(), *k));
                }
            }
        }
        _ => {}
    }
    out
}

/// OA grade rule (plan §2b): "loss"/"full-thickness" → Positive;
/// "thinning"/mild/minimal → Uncertain (grade-I cartilage is 8.8%
/// sensitive, reader ICC 0.34); a descriptor with neither grade word
/// (osteophyte, joint-space narrowing) → Positive.
const POSITIVE_GRADE: &[&str] = &[
    "loss",
    "full thickness",
    "full-thickness",
    "complete",
    "severe",
    "denuded",
];
const UNCERTAIN_GRADE: &[&str] = &[
    "thinning", "mild", "minimal", "subtle", "grade 1", "grade i",
];

/// Does the sentence carry anatomy that is NOT this label's — a
/// sibling-slot qualifier or a cross-slot structure word — without
/// naming this label's own anatomy? If so the term does not fire here.
fn other_anatomy(sentence: &str, label: u8) -> bool {
    // This label's own anatomy named → always fire.
    if QUALIFIERS
        .iter()
        .find(|(l, _)| *l == label)
        .map(|(_, q)| q.iter().any(|q| sentence.contains(q)))
        .unwrap_or(false)
    {
        return false;
    }
    // A same-slot sibling's anatomy, or a cross-slot structure word.
    for (l, quals) in QUALIFIERS {
        if *l != label
            && primary_slots(*l)
                .iter()
                .any(|s| primary_slots(label).contains(s))
            && quals.iter().any(|q| sentence.contains(q))
        {
            return true;
        }
    }
    OTHER_ANATOMY
        .iter()
        .find(|(l, _)| *l == label)
        .map(|(_, w)| w.iter().any(|q| sentence.contains(q)))
        .unwrap_or(false)
}

/// Term fire: kind + clause assertion → a state, or None (not fired).
/// `report_norm` is the full normalized report (history context is
/// report-wide, plan §2a).
fn resolve_kind(
    label: u8,
    kind: lexicon::TermKind,
    sentence: &str,
    report_norm: &str,
    lang: Lang,
) -> Option<State> {
    use lexicon::TermKind as K;
    let a = assertion::assert_clause(sentence, lang);
    // PostOp priority: masks meniscus/ligament labels; for other labels
    // the marker does not change the finding's assertion.
    if a == assertion::Assertion::PostOp {
        return if masked_by_postop(label) {
            Some(State::Blank)
        } else {
            None
        };
    }
    match kind {
        K::Positive => match a {
            assertion::Assertion::Negated => Some(State::Negative),
            assertion::Assertion::Hedged => Some(State::Uncertain),
            // Asserted, or Unknown (Lang::Other — never fabricate):
            // an unverified-language assertion is Uncertain, plan §1.4.
            assertion::Assertion::Asserted => Some(State::Positive),
            assertion::Assertion::Unknown => Some(State::Uncertain),
            assertion::Assertion::PostOp => unreachable!(),
        },
        K::HistoryConditional => {
            // Trap 2a: "lesion" is a tear only under trauma/acute
            // context; otherwise Uncertain — never a weak positive.
            if a == assertion::Assertion::Negated {
                Some(State::Negative)
            } else if a == assertion::Assertion::Hedged || a == assertion::Assertion::Unknown {
                Some(State::Uncertain)
            } else {
                let ctx = lexicon::history_conditionals(lang);
                let has_context = ctx
                    .iter()
                    .any(|w| !is_lesion_word(w) && report_norm.contains(w));
                if has_context {
                    Some(State::Positive)
                } else {
                    Some(State::Uncertain)
                }
            }
        }
        K::Degenerative => {
            // Meniscal degeneration ≠ tear; blanket "tricompartmental" →
            // Uncertain on all three OA. Never a positive.
            if a == assertion::Assertion::Negated {
                Some(State::Negative)
            } else {
                Some(State::Uncertain)
            }
        }
        K::ImplicitNegative => match a {
            assertion::Assertion::Hedged => Some(State::Uncertain),
            // Asserted ("intact" outside the cue list in ES/NL) is still
            // a negative — that is the point of the family (trap 2c).
            _ => Some(State::Negative),
        },
        K::OaDescriptor => {
            if a == assertion::Assertion::Negated {
                Some(State::Negative)
            } else if a == assertion::Assertion::Hedged || a == assertion::Assertion::Unknown {
                Some(State::Uncertain)
            } else if POSITIVE_GRADE.iter().any(|g| sentence.contains(g)) {
                Some(State::Positive)
            } else if UNCERTAIN_GRADE.iter().any(|g| sentence.contains(g)) {
                Some(State::Uncertain)
            } else {
                Some(State::Positive)
            }
        }
    }
}

/// The lesion-family words (the first entries of `history_conditionals`);
/// everything after them in that table is trauma/acute context.
fn is_lesion_word(w: &str) -> bool {
    w.starts_with("lesion") || w.starts_with("lesión") || w.starts_with("laes")
}

/// Scan one segment's text for one label's terms. `seg_start` offsets
/// the spans into the normalized report. `impression` switches the
/// assertion handling: impression negatives are IGNORED (slot-only
/// negatives, §1.3); hedged impression assertions are Uncertain.
fn scan_segment(
    label: u8,
    seg: &str,
    seg_start: usize,
    lang: Lang,
    terms: &[(String, lexicon::TermKind)],
    report_norm: &str,
    impression: bool,
) -> Vec<Evidence> {
    let sents = sentences(seg);
    let mut ev: Vec<Evidence> = Vec::new();
    let mut raw: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, term_idx)
    for (ti, (t, _)) in terms.iter().enumerate() {
        for (s, e) in term_occurs(seg, t) {
            raw.push((s, e, ti));
        }
    }
    for (s, e, ti) in non_overlapping(raw) {
        // The clause containing the match start; sentence-level scope
        // is the assertion contract (plan §3).
        let sentence = sents
            .iter()
            .find(|(ss, ee)| s >= *ss && s < *ee)
            .map(|(ss, ee)| &seg[*ss..*ee])
            .unwrap_or(seg);
        if other_anatomy(sentence, label) {
            continue;
        }
        let kind = terms[ti].1;
        if impression && kind == lexicon::TermKind::ImplicitNegative {
            // The global-normal rule is handled by the caller; an
            // implicit negative inside the impression is not a
            // slot-negative.
            continue;
        }
        let state = resolve_kind(label, kind, sentence, report_norm, lang);
        if let Some(st) = state {
            if impression && st == State::Negative {
                // Impression negatives are ignored (§1.3) — the slot
                // owns the negative.
                continue;
            }
            ev.push(Evidence {
                slot: if impression {
                    Slot::Impression
                } else {
                    primary_slots(label)[0]
                },
                span: (seg_start + s, seg_start + e),
                cue: terms[ti].0.clone(),
                state: st,
            });
        }
    }
    ev
}

/// The extractor pipeline: four-state labels for all 12 targets.
/// One normalization of the report total — every helper below runs on
/// the normalized text.
pub fn extract(report: &str) -> Vec<LabelResult> {
    let norm = assertion::normalize(report);
    let lang = detect_lang_norm(&norm);
    let segs = segment_norm(&norm, lang);

    let _seg_text = |slot: Slot| -> Vec<&str> {
        segs.iter()
            .filter(|(s, _, _)| *s == slot)
            .map(|(_, s, e)| &norm[*s..*e])
            .collect()
    };
    let has_slot = |slot: Slot| segs.iter().any(|(s, _, _)| *s == slot);

    let mut results: Vec<LabelResult> = Vec::with_capacity(12);
    // ES/NL reports have no verified section headers (lexicon boundary),
    // so the whole report is one Impression segment; negatives there are
    // the only negatives available and must NOT be discarded.
    let sectionless = !segs.iter().any(|(s, _, _)| *s != Slot::Impression);
    for label in 0..12u8 {
        let mut terms = label_terms(label, lang);
        // Trap 2c: the implicit-negative family fires inside a slot and
        // marks it as having fired ("intact" = negative, not absence).
        for t in lexicon::implicit_negatives(lang) {
            terms.push((t.to_string(), lexicon::TermKind::ImplicitNegative));
        }
        let mut evidence: Vec<Evidence> = Vec::new();
        let mut impression_text: Vec<&str> = Vec::new();

        // Slot scan: PF OA additionally scans ExtensorMechanism (its
        // patellar descriptors live there, plan §1.2).
        let scan_slots: Vec<Slot> = if label == 6 {
            vec![Slot::OsseousArticular, Slot::ExtensorMechanism]
        } else {
            primary_slots(label).to_vec()
        };
        for slot in &scan_slots {
            for (s, e) in segs
                .iter()
                .filter(|(sl, _, _)| sl == slot)
                .map(|(_, s, e)| (*s, *e))
            {
                evidence.extend(scan_segment(
                    label,
                    &norm[s..e],
                    s,
                    lang,
                    &terms,
                    &norm,
                    false,
                ));
            }
        }
        // Impression scan — positive assertion is authoritative; the
        // label's own terms are the union (plan §1.3). In a sectionless
        // report the impression IS the slot: negatives survive.
        if has_slot(Slot::Impression) {
            for (s, e) in segs
                .iter()
                .filter(|(sl, _, _)| *sl == Slot::Impression)
                .map(|(_, s, e)| (*s, *e))
            {
                let t = &norm[s..e];
                impression_text.push(t);
                evidence.extend(scan_segment(label, t, s, lang, &terms, &norm, !sectionless));
            }
        }

        // Trap 2c — report-level normal: "Normal MRI" negates everything
        // unless a slot asserts a positive; specific beats global.
        let global_normal = impression_text.iter().any(|t| {
            lexicon::implicit_negatives(lang)
                .iter()
                .any(|w| t.contains(w))
        });
        let any_positive = evidence.iter().any(|ev| ev.state == State::Positive);

        // State priority: Positive > Negative > Uncertain > Blank
        // (a slot-positive with an impression negative reads Positive).
        let mut state = if evidence.iter().any(|ev| ev.state == State::Positive) {
            State::Positive
        } else if evidence.iter().any(|ev| ev.state == State::Negative) {
            State::Negative
        } else if evidence.iter().any(|ev| ev.state == State::Uncertain) {
            State::Uncertain
        } else {
            State::Blank
        };

        if state == State::Blank {
            if global_normal && !any_positive {
                // A genuinely normal report: every label is negated
                // (CheXpert normal-rule, trap 2c).
                state = State::Negative;
            } else if global_normal && any_positive {
                // Contradiction: slot-positive wins; the rest of the
                // report is stale template text — Uncertain.
                state = State::Uncertain;
            }
        }

        results.push(LabelResult {
            label,
            state,
            evidence,
        });
    }
    results
}

/// Validation harness against the 58 gold studies (validation only,
/// never training — RESEARCH §1). Per label: extracted-vs-gold agreement
/// vs the ~82% published report/gold ceiling, and the labelable fraction
/// (share of studies where the slot fired at all — the plan §1.5
/// meter). Gold is [u8; 12], 1 = positive.
pub fn validate_on_gold(reports: &[(String, [u8; 12])]) -> String {
    let n = reports.len();
    let mut per_label_agree = [0usize; 12];
    let mut per_label_labelable = [0usize; 12];
    let mut total_agree = 0usize;
    let mut total_labelable = 0usize;

    for (text, gold) in reports {
        let res = extract(text);
        for r in res {
            let i = r.label as usize;
            if r.state != State::Blank {
                per_label_labelable[i] += 1;
                total_labelable += 1;
            }
            let gold_pos = gold[i] == 1;
            let pred_pos = r.state == State::Positive;
            if pred_pos == gold_pos {
                per_label_agree[i] += 1;
                total_agree += 1;
            }
        }
    }

    let mut out = String::new();
    out.push_str(&format!(
        "# validate_on_gold — {} studies (58-gold protocol, validation only)\n",
        n
    ));
    out.push_str(&format!(
        "{:<18} {:>10} {:>10} {:>10}\n",
        "label", "agreement", "labelable", "labelable%"
    ));
    for i in 0..12 {
        let labelable_pct = if n == 0 {
            0.0
        } else {
            100.0 * per_label_labelable[i] as f64 / n as f64
        };
        let agree = if per_label_labelable[i] == 0 {
            0.0
        } else {
            100.0 * per_label_agree[i] as f64 / per_label_labelable[i] as f64
        };
        out.push_str(&format!(
            "{:<18} {:>9.1}% {:>10} {:>9.1}%\n",
            LABELS[i], agree, per_label_labelable[i], labelable_pct
        ));
    }
    if total_labelable > 0 {
        out.push_str(&format!(
            "\npooled agreement (labelable): {:.1}%  (published report/gold ceiling ~82% — RESEARCH §2.2)\n",
            100.0 * total_agree as f64 / total_labelable as f64
        ));
    }
    out.push_str(&format!(
        "labelable fraction: {}/{}\n",
        total_labelable,
        n * 12
    ));
    out.push_str(
        "The 58 gold give ±0.10–0.23 CI on AUC — validation only, never training (plan §1.5).\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medical::report::{Lang, State};

    /// The template-303 normal report: pre-written negatives only, no
    /// positive named anywhere (trap 2c — a radiologist who deletes
    /// nothing emits negatives and names no positive).
    const NORMAL_REPORT: &str = "MENISCI:\nMedial meniscus is intact. Lateral meniscus is intact.\nLIGAMENTS:\nACL is intact. PCL is intact. MCL is intact.\nEXTENSOR MECHANISM:\nExtensor mechanism is intact.\nFLUID:\nNo joint effusion. No Baker's cyst.\nOSSEOUS/ARTICULAR:\nNo fracture. No contusion.\nIMPRESSION:\nNormal MRI of the right knee.";

    fn state_of(report: &str, label: u8) -> State {
        extract(report)[label as usize].state
    }

    #[test]
    fn normal_report_is_all_negative_no_positives() {
        let res = extract(NORMAL_REPORT);
        for r in &res {
            assert_eq!(
                r.state,
                State::Negative,
                "label {} must be Negative, got {:?}",
                LABELS[r.label as usize],
                r.state
            );
            assert!(
                !r.evidence.iter().any(|ev| ev.state == State::Positive),
                "no positive evidence for {}",
                LABELS[r.label as usize]
            );
        }
        // The slot negatives come from the slots; the impression
        // "Normal MRI" is the global normal.
        assert!(res[0].evidence.iter().any(|ev| ev.slot == Slot::Ligaments));
        assert!(res[7].evidence.iter().any(|ev| ev.slot == Slot::Fluid));
    }

    #[test]
    fn torn_acl_is_positive_mcl_stays_negative() {
        let report = "LIGAMENTS:\nComplete tear of the anterior cruciate ligament. MCL is intact.\nIMPRESSION:\nACL tear.";
        assert_eq!(state_of(report, 0), State::Positive);
        assert_eq!(state_of(report, 1), State::Negative);
        // the impression assertion is authoritative
        assert_eq!(state_of(report, 0), State::Positive);
    }

    #[test]
    fn meniscus_tear_with_laterality() {
        let report = "MENISCI:\nMedial meniscus tear with a flap. Lateral meniscus is intact.\nIMPRESSION:\nMedial meniscal tear.";
        assert_eq!(state_of(report, 2), State::Positive);
        assert_eq!(state_of(report, 3), State::Negative);
    }

    #[test]
    fn lesion_without_trauma_is_uncertain_not_weak_positive() {
        // Trap 2a: "lesion" without trauma context → Uncertain.
        let report = "MENISCI:\nThere is a meniscal lesion. Lateral meniscus is intact.";
        assert_eq!(state_of(report, 2), State::Uncertain);
        assert_eq!(state_of(report, 3), State::Negative);
        // ... and with trauma context it is a tear (Positive).
        let report2 = "MENISCI:\nMeniscal lesion after an acute twisting injury.";
        assert_eq!(state_of(report2, 2), State::Positive);
    }

    #[test]
    fn postop_masks_meniscus_and_ligaments() {
        // Dutch post-op report: "status na" fires PostOp → the meniscus
        // labels are masked to Blank; effusion survives the filter.
        let report = "MENISCI:\nstatus na meniscushechting, geen scheur.\nFLUID:\ngeen effusie.";
        assert_eq!(state_of(report, 2), State::Blank, "medial meniscus masked");
        assert_eq!(state_of(report, 3), State::Blank, "lateral meniscus masked");
        assert_eq!(
            state_of(report, 7),
            State::Negative,
            "effusion survives the filter"
        );
    }

    #[test]
    fn tricompartmental_is_uncertain_on_all_three_oa() {
        let report = "OSSEOUS/ARTICULAR:\nTricompartmental degeneration of the knee.";
        assert_eq!(state_of(report, 4), State::Uncertain);
        assert_eq!(state_of(report, 5), State::Uncertain);
        assert_eq!(state_of(report, 6), State::Uncertain);
    }

    #[test]
    fn spanish_meniscus_rotura_is_positive() {
        // No ES section headers exist (lexicon boundary) — the report is
        // sectionless; the impression IS the slot, and negatives there
        // are real (plan §1.4 fallback).
        let report =
            "Rotura del menisco medial. Sin evidencia de lesión del ligamento cruzado anterior.";
        assert_eq!(state_of(report, 2), State::Positive);
        assert_eq!(state_of(report, 0), State::Negative);
    }

    #[test]
    fn oa_descriptor_thinning_vs_loss() {
        // "thinning" → Uncertain (grade-I, 8.8% sensitive); "loss" →
        // Positive.
        let report = "OSSEOUS/ARTICULAR:\nMild thinning of the medial femoral cartilage.";
        assert_eq!(state_of(report, 4), State::Uncertain);
        let report2 = "OSSEOUS/ARTICULAR:\nFull-thickness loss of the medial femoral cartilage.";
        assert_eq!(state_of(report2, 4), State::Positive);
    }

    #[test]
    fn absent_slot_is_blank() {
        // No FLUID section anywhere → effusion/synovitis/Baker's are
        // Blank (synovitis has no template block at all — blank means
        // unknown there, plan §4).
        let report = "LIGAMENTS:\nACL is intact.";
        assert_eq!(state_of(report, 7), State::Blank);
        assert_eq!(state_of(report, 8), State::Blank);
    }

    #[test]
    fn language_detection() {
        assert_eq!(
            detect_lang("The knee MRI shows normal findings with the ACL intact."),
            Lang::En
        );
        assert_eq!(
            detect_lang("Rotura del menisco medial sin derrame articular."),
            Lang::Es
        );
        assert_eq!(
            detect_lang("Geen aanwijzingen voor letsel van het meniscus."),
            Lang::Nl
        );
        assert_eq!(detect_lang("この膝のMRIは正常です"), Lang::Other);
    }

    #[test]
    fn validate_on_gold_renders_table() {
        let gold: [u8; 12] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let rep = NORMAL_REPORT.to_string();
        // normal report vs an ACL-positive gold: disagreement on ACL.
        let out = validate_on_gold(&[(rep, gold)]);
        assert!(out.contains("ACL"));
        assert!(out.contains("ceiling"));
        let out2 = validate_on_gold(&[]);
        assert!(out2.contains("0 studies"));
    }
}
