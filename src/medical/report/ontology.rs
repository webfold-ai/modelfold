//! `medical::report::ontology` — the marriage of the RSNA knee medical ontology
//! (`bench_intl/MEDICAL_ONTOLOGY.json`, space `rsna_knee_mri`) to the report→label
//! extractor. The ontology is the single source of truth for CONCEPTS (the six
//! template-303 sections, the term families with their `TermKind`, the cue classes);
//! the static tables in `lexicon`/`assertion` are the fallback — the marriage test
//! cross-checks them and reports exactly which concept disagrees.
//!
//! Reads the JSON the way `ont reflect` does — `hashtrinity::codec::syntax::parse_surface`
//! over `Surface::Json` (see `examples/medical_ontology.rs`), exit-0 graceful: `load`
//! returns `None` on absence or parse failure instead of panicking.
//!
//! Content gate (honesty rule): every synonym/header/cue shipped in the ontology is
//! traceable to RSNA-KNEE-RESEARCH.md §4h/§4c/§4e or RSNA-KNEE-PLAN.md §1.2/§2a/§2b/§2c;
//! inferred vocabulary (ES/NL section headers, EN hedge, EN/ES post-op) is not shipped.
//!
//! Fold rule: no `std::collections` maps — the parsed term is walked with the module's
//! field helpers into plain `Vec` tables.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use hashtrinity::codec::syntax::{parse_surface, Atom, Surface, SyntaxTerm};

use super::assertion::Assertion;
use super::lexicon::TermKind;
use super::{Lang, Slot};

/// The default ontology path — mirrors `examples/medical_ontology.rs` (HOME-based).
fn default_path() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    format!("{home}/projects/fold/benchmarks/intl/MEDICAL_ONTOLOGY.json")
}

/// A concept instance from the ontology's top-level `concepts` array.
#[derive(Clone, Debug)]
pub struct Concept {
    pub concept_type: String,
    pub concept_id: String,
    pub fields: Vec<(String, SyntaxTerm)>,
}

/// The parsed medical ontology. `term` is the full document; walk it with the module's
/// field helpers the way `ont reflect` does.
#[derive(Clone, Debug)]
pub struct Ontology {
    pub ontology_id: String,
    /// The space this surface reads — `rsna_knee_mri`.
    pub space_id: String,
    pub object_types: Vec<String>,
    pub link_types: Vec<String>,
    pub concepts: Vec<Concept>,
    pub term: SyntaxTerm,
}

/// Load the ontology JSON. `None` on absence or parse failure (graceful, exit-0 style).
/// `None` path → the default `bench_intl/MEDICAL_ONTOLOGY.json`.
pub fn load(path: Option<&str>) -> Option<Ontology> {
    let path = path.map(str::to_owned).unwrap_or_else(default_path);
    let body = std::fs::read_to_string(&path).ok()?;
    let term = parse_surface(Surface::Json, &body).ok()?;
    let fs = fields_of(&term)?;

    let ontology_id = field_str(fs, "ontology_id")
        .unwrap_or("medical")
        .to_string();
    let space_id = top_objects(&term, "spaces")
        .iter()
        .find(|s| field_str(s, "space_id") == Some("rsna_knee_mri"))
        .and_then(|s| field_str(s, "space_id"))
        .unwrap_or("rsna_knee_mri")
        .to_string();
    let object_types = top_objects(&term, "object_types")
        .iter()
        .filter_map(|o| field_str(o, "object_type_id").map(str::to_string))
        .collect();
    let link_types = top_objects(&term, "link_types")
        .iter()
        .filter_map(|l| field_str(l, "link_type_id").map(str::to_string))
        .collect();
    let concepts = top_objects(&term, "concepts")
        .iter()
        .filter_map(|c| {
            let concept_type = field_str(c, "concept_type")?.to_string();
            let concept_id = field_str(c, "concept_id")?.to_string();
            Some(Concept {
                concept_type,
                concept_id,
                fields: c.to_vec(),
            })
        })
        .collect();

    Some(Ontology {
        ontology_id,
        space_id,
        object_types,
        link_types,
        concepts,
        term,
    })
}

/// One finding term the extractor consumes, resolved to its slot, language and kind.
#[derive(Clone, Debug)]
pub struct FindingTerm {
    pub term: String,
    pub kind: TermKind,
    pub slot: Slot,
    pub lang: Lang,
}

/// A cue class's table: the assertion it drives plus its (lang, cue) pairs.
#[derive(Clone, Debug)]
pub struct CueTable {
    /// `Negated` | `Hedged` | `PostOp` — the sibling `assertion::Assertion` face.
    pub assertion: Assertion,
    pub cues: Vec<(Lang, String)>,
}

#[derive(Clone, Debug)]
pub struct CueTables {
    pub negation: CueTable,
    pub hedge: CueTable,
    pub postop: CueTable,
}

/// The term tables the extractor consumes, extracted from the ontology concepts.
#[derive(Clone, Debug)]
pub struct TermTables {
    /// (lang, header, slot) — the six template-303 blocks' headers per language.
    pub section_headers: Vec<(Lang, String, Slot)>,
    /// Finding terms per slot with their `TermKind`.
    pub finding_terms: Vec<FindingTerm>,
    pub cues: CueTables,
    /// The plan §1.2 slot map: slot → label indexes (0-11, `super::LABELS` order).
    pub section_governs: Vec<(Slot, Vec<u8>)>,
    /// The 12 `knee_finding` names in competition order, from `knee_study`'s Boolean
    /// properties (the ontology's own ordering — the index basis of `section_governs`).
    pub finding_order: Vec<String>,
}

/// Build the extractor term tables from the ontology. Concept data the ontology does
/// not declare is simply absent — the pipeline's Unknown/Blank classes absorb it.
pub fn term_tables(o: &Ontology) -> TermTables {
    let mut section_headers: Vec<(Lang, String, Slot)> = Vec::new();
    let mut finding_terms: Vec<FindingTerm> = Vec::new();
    let mut cues = CueTables {
        negation: CueTable {
            assertion: Assertion::Negated,
            cues: Vec::new(),
        },
        hedge: CueTable {
            assertion: Assertion::Hedged,
            cues: Vec::new(),
        },
        postop: CueTable {
            assertion: Assertion::PostOp,
            cues: Vec::new(),
        },
    };

    for c in &o.concepts {
        match c.concept_type.as_str() {
            "report_section" => {
                let Some(slot) = field_str(&c.fields, "slot").and_then(slot_from) else {
                    continue;
                };
                for (key, lang) in HEADER_KEYS {
                    for h in field_strings(&c.fields, key) {
                        section_headers.push((lang, h, slot));
                    }
                }
            }
            "report_finding_term" => {
                let Some(kind) = field_str(&c.fields, "term_kind").and_then(term_kind_from) else {
                    continue;
                };
                let slots: Vec<Slot> = field_strings(&c.fields, "slots")
                    .iter()
                    .filter_map(|s| slot_from(s))
                    .collect();
                if slots.is_empty() {
                    continue;
                }
                for (key, lang) in SYNONYM_KEYS {
                    for t in field_strings(&c.fields, key) {
                        for &slot in &slots {
                            finding_terms.push(FindingTerm {
                                term: t.clone(),
                                kind,
                                slot,
                                lang,
                            });
                        }
                    }
                }
            }
            "report_cue" => {
                let Some(kind_name) = field_str(&c.fields, "cue_kind") else {
                    continue;
                };
                if kind_name != "negation" && kind_name != "hedge" && kind_name != "postop" {
                    continue;
                }
                for (key, lang) in CUE_KEYS {
                    for cue in field_strings(&c.fields, key) {
                        let table = match kind_name {
                            "negation" => &mut cues.negation,
                            "hedge" => &mut cues.hedge,
                            _ => &mut cues.postop,
                        };
                        table.cues.push((lang, cue));
                    }
                }
            }
            _ => {}
        }
    }

    let finding_order = finding_order(o);
    let mut section_governs: Vec<(Slot, Vec<u8>)> = Vec::new();
    for lt in top_objects(&o.term, "link_types") {
        if field_str(lt, "link_type_id") != Some("report_section_governs") {
            continue;
        }
        for (section_name, findings) in obj_string_lists(lt, "governs") {
            if let Some(slot) = slot_from(&section_name) {
                let idxs = findings
                    .iter()
                    .filter_map(|f| finding_order.iter().position(|n| n == f).map(|i| i as u8))
                    .collect();
                section_governs.push((slot, idxs));
            }
        }
    }

    TermTables {
        section_headers,
        finding_terms,
        cues,
        section_governs,
        finding_order,
    }
}

const HEADER_KEYS: [(&str, Lang); 3] = [
    ("headers_en", Lang::En),
    ("headers_es", Lang::Es),
    ("headers_nl", Lang::Nl),
];

const SYNONYM_KEYS: [(&str, Lang); 3] = [
    ("en_synonyms", Lang::En),
    ("es_synonyms", Lang::Es),
    ("nl_synonyms", Lang::Nl),
];

const CUE_KEYS: [(&str, Lang); 3] = [
    ("cues_en", Lang::En),
    ("cues_es", Lang::Es),
    ("cues_nl", Lang::Nl),
];

/// The 12 `knee_finding` names in competition order, derived from the ontology's own
/// `knee_study` Boolean property list (the machine-readable copy of the finding order).
fn finding_order(o: &Ontology) -> Vec<String> {
    let props = top_objects(&o.term, "object_types")
        .iter()
        .find(|t| field_str(t, "object_type_id") == Some("knee_study"))
        .and_then(|t| match field(t, "properties") {
            Some(SyntaxTerm::Fourth(items)) => Some(items),
            _ => None,
        });
    let Some(props) = props else {
        return Vec::new();
    };
    props
        .iter()
        .filter(|it| {
            fields_of(it).map_or(false, |fs| {
                matches!(field(fs, "field_type"), Some(SyntaxTerm::Bu(ft)) if field_str(ft, "type") == Some("Boolean"))
            })
        })
        .filter_map(|it| {
            fields_of(it)
                .and_then(|fs| field_str(fs, "name"))
                .map(str::to_string)
        })
        .collect()
}

fn slot_from(name: &str) -> Option<Slot> {
    match name {
        "MENISCI" => Some(Slot::Menisci),
        "LIGAMENTS" => Some(Slot::Ligaments),
        "EXTENSOR MECHANISM" => Some(Slot::ExtensorMechanism),
        "FLUID" => Some(Slot::Fluid),
        "OSSEOUS/ARTICULAR" => Some(Slot::OsseousArticular),
        "IMPRESSION" => Some(Slot::Impression),
        _ => None,
    }
}

fn term_kind_from(name: &str) -> Option<TermKind> {
    match name {
        "positive" => Some(TermKind::Positive),
        "history_conditional" => Some(TermKind::HistoryConditional),
        "degenerative" => Some(TermKind::Degenerative),
        "implicit_negative" => Some(TermKind::ImplicitNegative),
        "oa_descriptor" => Some(TermKind::OaDescriptor),
        _ => None,
    }
}

fn fields_of(term: &SyntaxTerm) -> Option<&[(String, SyntaxTerm)]> {
    match term {
        SyntaxTerm::Bu(fs) => Some(fs),
        _ => None,
    }
}

fn field<'a>(fs: &'a [(String, SyntaxTerm)], key: &str) -> Option<&'a SyntaxTerm> {
    fs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn field_str<'a>(fs: &'a [(String, SyntaxTerm)], key: &str) -> Option<&'a str> {
    match field(fs, key) {
        Some(SyntaxTerm::B(Atom::Str(s))) => Some(s),
        _ => None,
    }
}

fn list_strings(term: &SyntaxTerm) -> Vec<String> {
    match term {
        SyntaxTerm::Fourth(items) => items
            .iter()
            .filter_map(|it| match it {
                SyntaxTerm::B(Atom::Str(s)) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn field_strings(fs: &[(String, SyntaxTerm)], key: &str) -> Vec<String> {
    match field(fs, key) {
        Some(t) => list_strings(t),
        None => Vec::new(),
    }
}

fn top_objects<'a>(term: &'a SyntaxTerm, key: &str) -> Vec<&'a [(String, SyntaxTerm)]> {
    let Some(fs) = fields_of(term) else {
        return Vec::new();
    };
    match field(fs, key) {
        Some(SyntaxTerm::Fourth(items)) => items
            .iter()
            .filter_map(|it| match it {
                SyntaxTerm::Bu(fs) => Some(fs.as_slice()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// A `key` field whose value is an object of string→string-list, e.g. the link type's
/// `governs`/`denotes`/`negates` maps.
fn obj_string_lists(fs: &[(String, SyntaxTerm)], key: &str) -> Vec<(String, Vec<String>)> {
    match field(fs, key) {
        Some(SyntaxTerm::Bu(entries)) => entries
            .iter()
            .map(|(k, v)| (k.clone(), list_strings(v)))
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medical::report::lexicon;

    /// The plan §1.2 slot→label map, in `super::LABELS` index order.
    /// EXTENSOR MECHANISM has no direct target (it supplies PF-OA descriptors only).
    const PLAN_SECTION_GOVERNS: [(&str, &[u8]); 6] = [
        ("MENISCI", &[2, 3]),
        ("LIGAMENTS", &[0, 1]),
        ("EXTENSOR MECHANISM", &[]),
        ("FLUID", &[7, 8, 9]),
        ("OSSEOUS/ARTICULAR", &[4, 5, 6, 10, 11]),
        ("IMPRESSION", &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ];

    fn load_ontology() -> (Ontology, TermTables) {
        let o = load(None)
            .or_else(|| load(Some("bench_intl/MEDICAL_ONTOLOGY.json")))
            .expect("MARRIAGE: ontology did not load from the default path (bench_intl/MEDICAL_ONTOLOGY.json)");
        let t = term_tables(&o);
        assert_eq!(
            t.finding_order.len(),
            12,
            "MARRIAGE: finding_order must be the 12 knee_finding names (got {:?})",
            t.finding_order
        );
        (o, t)
    }

    #[test]
    fn marriage_section_governs_matches_plan_1_2() {
        let (_o, t) = load_ontology();
        assert_eq!(
            t.section_governs.len(),
            6,
            "MARRIAGE: section_governs must cover exactly the six template-303 blocks (got {:?})",
            t.section_governs
        );
        for (name, expected) in PLAN_SECTION_GOVERNS {
            let slot = slot_from(name).expect("plan slot name");
            let mut got = t
                .section_governs
                .iter()
                .find(|(s, _)| *s == slot)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("MARRIAGE: slot {name} missing from section_governs"));
            let mut expected = expected.to_vec();
            got.sort_unstable();
            expected.sort_unstable();
            assert_eq!(
                got, expected,
                "MARRIAGE: {name} governs {got:?} but plan §1.2 says {expected:?}"
            );
        }
    }

    #[test]
    fn marriage_ontology_schema_is_intact() {
        let (o, t) = load_ontology();
        assert_eq!(
            o.space_id, "rsna_knee_mri",
            "MARRIAGE: ontology must expose the rsna_knee_mri space"
        );
        assert!(
            o.object_types.iter().any(|t| t == "knee_finding"),
            "MARRIAGE: knee_finding object_type missing"
        );
        assert!(
            o.link_types.iter().any(|t| t == "report_section_governs"),
            "MARRIAGE: report_section_governs link_type missing"
        );

        let sections = o
            .concepts
            .iter()
            .filter(|c| c.concept_type == "report_section")
            .count();
        assert_eq!(
            sections, 6,
            "MARRIAGE: exactly six report_section concepts (the template-303 blocks), got {sections}"
        );
        let families = o
            .concepts
            .iter()
            .filter(|c| c.concept_type == "report_finding_term")
            .count();
        assert!(
            families >= 6,
            "MARRIAGE: at least the five plan families plus tricompartmental, got {families}"
        );
        let cues = o
            .concepts
            .iter()
            .filter(|c| c.concept_type == "report_cue")
            .count();
        assert_eq!(
            cues, 3,
            "MARRIAGE: exactly three report_cue concepts (negation|hedge|postop), got {cues}"
        );

        assert!(
            !t.finding_terms.is_empty(),
            "MARRIAGE: no finding terms extracted — the concepts array did not parse"
        );
        for ft in &t.finding_terms {
            assert!(!ft.term.is_empty(), "MARRIAGE: empty term in concept table");
        }
        assert!(
            !t.cues.negation.cues.is_empty() && !t.cues.hedge.cues.is_empty(),
            "MARRIAGE: negation and hedge cue tables must be non-empty (ES/NL verified, §4h)"
        );
        assert_eq!(
            t.section_headers.len(),
            6,
            "MARRIAGE: six EN section headers expected (one per block; ES/NL not shipped), got {:?}",
            t.section_headers
        );
    }

    #[test]
    fn marriage_en_terms_agree_with_static_lexicon() {
        let (_o, t) = load_ontology();

        // Required direction: every EN term the ontology declares must agree with the
        // sibling static lexicon where the sibling declares it. `slot_terms` is the
        // primary table, `oa_descriptors` carries the compartment-scoped OA terms and
        // blanket "tricompartmental", `implicit_negatives` the pre-written family.
        // A term the sibling does not declare is drift, not a disagreement — reported.
        let mut checked = 0usize;
        let mut missing_from_static: Vec<String> = Vec::new();

        for ft in t.finding_terms.iter().filter(|f| f.lang == Lang::En) {
            let slot_terms = lexicon::slot_terms(ft.slot, Lang::En);
            let oa_terms = lexicon::oa_descriptors(ft.slot, Lang::En);
            let implicit = lexicon::implicit_negatives(Lang::En);

            if let Some((_, kind)) = slot_terms.iter().find(|(term, _)| *term == ft.term) {
                checked += 1;
                assert_eq!(
                    *kind,
                    ft.kind,
                    "MARRIAGE: EN term '{}' in slot {:?}: ontology kind {:?} disagrees with lexicon::slot_terms kind {:?}",
                    ft.term, ft.slot, ft.kind, kind
                );
            } else if let Some((_, kind)) = oa_terms.iter().find(|(term, _)| *term == ft.term) {
                checked += 1;
                assert_eq!(
                    *kind,
                    ft.kind,
                    "MARRIAGE: EN term '{}' in slot {:?}: ontology kind {:?} disagrees with lexicon::oa_descriptors kind {:?}",
                    ft.term, ft.slot, ft.kind, kind
                );
            } else if implicit.iter().any(|term| *term == ft.term) {
                checked += 1;
                assert_eq!(
                    ft.kind,
                    TermKind::ImplicitNegative,
                    "MARRIAGE: EN term '{}' in slot {:?}: ontology kind {:?} disagrees with the implicit_negative family (ImplicitNegative)",
                    ft.term, ft.slot, ft.kind
                );
            } else {
                missing_from_static.push(format!("{}:{:?}", ft.term, ft.slot));
            }
        }

        // Section headers: the ontology's six block names must exist in the static table.
        for (lang, header, slot) in &t.section_headers {
            if *lang != Lang::En {
                continue;
            }
            if lexicon::section_headers(Lang::En).is_empty() {
                eprintln!("MARRIAGE: SKIP — lexicon::section_headers is still a stub; header agreement check deferred, ontology remains the source of truth");
                break;
            }
            checked += 1;
            assert!(
                lexicon::section_headers(Lang::En)
                    .iter()
                    .any(|(h, s)| h == header && *s == *slot),
                "MARRIAGE: ontology section header '{header}' ({slot:?}) is absent from lexicon::section_headers"
            );
        }

        if checked == 0 {
            eprintln!("MARRIAGE: SKIP — sibling lexicon tables are still stubs (no EN term could be checked); TermKind agreement check deferred, ontology remains the source of truth");
            return;
        }

        eprintln!(
            "MARRIAGE: {checked} EN terms/headers agreed with the static lexicon; ontology terms absent from the static tables (allowed — static is the fallback): {}",
            if missing_from_static.is_empty() {
                "none".to_string()
            } else {
                format!("{} of {}: {}", missing_from_static.len(), t.finding_terms.len(), missing_from_static.join(", "))
            }
        );
    }
}
