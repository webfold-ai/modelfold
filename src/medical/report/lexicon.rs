//! `medical::report::lexicon` — finding terms per slot per language, and
//! the three traps encoded as term kinds (RSNA-KNEE-PLAN.md §2a–2c).
//!
//! API CONTRACT — signatures fixed; `mod.rs` is implemented against them
//! (do not change).
//!
//! - `slot_terms`: the finding lexicon per (slot, lang). Positive terms
//!   (tear/flap/oblique signal …), HistoryConditional ("lesion" family —
//!   tear only under trauma context), Degenerative (meniscal
//!   degeneration — NOT a tear; two kinds of evidence, not two slices,
//!   RESEARCH §4c).
//! - `oa_descriptors`: trap 2b — compartment-scoped OA descriptors
//!   (cartilage thinning/loss, osteophytes, subchondral sclerosis/cysts,
//!   joint-space narrowing, chondromalacia). Never the "osteoarthritis"
//!   lemma. Blanket "tricompartmental" without compartment descriptors
//!   is a `Degenerative` term that the pipeline maps to Uncertain on all
//!   three OA labels (RESEARCH §4e).
//! - `implicit_negatives`: trap 2c — the intact/normal/unremarkable
//!   family (template 303 ships these pre-written). A match in a slot
//!   counts as the slot having fired; blank is only true absence.
//! - `history_conditionals`: trap 2a — the "lesion" family first, then
//!   the trauma/acute context words that upgrade them to Positive.
//!   The lesion words are always the first N entries; the context words
//!   are the rest. The caller needs both.
//! - `section_headers`: template-303 block headers per language for
//!   `mod.rs::segment`.
//!
//! Scope: EN/ES/NL only (verified-lexicon languages, RESEARCH §4h).
//! `Lang::Other` is always empty — the pipeline falls back to Uncertain.
//!
//! Matching contract: terms match as substrings of the normalized
//! (lowercased, diacritic-stripped — `assertion::normalize`) report
//! text. Terms are STORED with diacritics ("lesión", "íntegro",
//! "tróclea" …): normalize both sides before matching. No term here is
//! ≤3 chars, so the assertion layer's whole-token rule does not apply.
//!
//! Boundaries (VERF-6): `slot_terms` for ExtensorMechanism and
//! Impression is deliberately empty — ExtensorMechanism has no direct
//! target (its PF descriptors live in `oa_descriptors`), and Impression
//! is read by the caller unioning the primary-slot tables (§1.3).
//! `section_headers` for ES/NL is empty: the research's inferred header
//! terminology failed verification (RESEARCH §4h — sources 403/404'd)
//! and is not built on; the segmenter falls back to Impression, where a
//! positive assertion is still authoritative. The OA grade rule
//! ("thinning" → Uncertain, "loss"/"full-thickness" → Positive, plan
//! §2b) is the CALLER's rule: this lexicon ships the descriptor stems
//! without grade qualification. ES/NL vocabulary beyond §4h's verified
//! negation cues is standard radiology vocabulary shipped on domain
//! knowledge, not corpus counts — additions beyond EN/ES/NL must clear
//! the §1.4 verification gate.

use super::Lang;
use super::Slot;

/// What a term contributes when it fires.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TermKind {
    /// Asserts the finding (tear, rupture, rupture-equivalent).
    Positive,
    /// History-conditional: positive only when a trauma/acute context
    /// word (see `history_conditionals`) is present in the same report;
    /// otherwise Uncertain.
    HistoryConditional,
    /// Degenerative change — NOT the finding (meniscal degeneration ≠
    /// tear; blanket "tricompartmental" → Uncertain on all three OA).
    Degenerative,
    /// Pre-written negative family ("intact", "unremarkable").
    ImplicitNegative,
    /// Compartment-scoped OA descriptor (trap 2b).
    OaDescriptor,
}

const EMPTY_TERMS: &[(&str, TermKind)] = &[];
const EMPTY_WORDS: &[&str] = &[];
const EMPTY_HEADERS: &[(&str, Slot)] = &[];

// ── Menisci — trap 2a: the tear lexicon is the DISTORTION family;
//    "lesion" is history-conditional; degeneration is a separate kind.

/// EN meniscus: distortion family (tear/flap/displaced fragment/bucket
/// handle/parrot beak/oblique signal), lesion family, degeneration.
const MENISCI_EN: &[(&str, TermKind)] = &[
    ("tear", TermKind::Positive),
    ("torn", TermKind::Positive),
    ("flap", TermKind::Positive),
    ("displaced fragment", TermKind::Positive),
    ("oblique signal", TermKind::Positive),
    ("bucket handle", TermKind::Positive),
    ("bucket-handle", TermKind::Positive),
    ("parrot beak", TermKind::Positive),
    ("vertical tear", TermKind::Positive),
    ("radial tear", TermKind::Positive),
    ("horizontal tear", TermKind::Positive),
    ("complex tear", TermKind::Positive),
    ("oblique tear", TermKind::Positive),
    ("lesion", TermKind::HistoryConditional),
    ("lesions", TermKind::HistoryConditional),
    ("degenerative signal", TermKind::Degenerative),
    ("degenerative tear", TermKind::Degenerative),
    ("intrasubstance", TermKind::Degenerative),
    ("degeneration", TermKind::Degenerative),
    ("myxoid degeneration", TermKind::Degenerative),
    ("degenerative changes", TermKind::Degenerative),
];

/// ES meniscus: rotura/desgarro family, lesion family, degeneration.
const MENISCI_ES: &[(&str, TermKind)] = &[
    ("rotura", TermKind::Positive),
    ("roturas", TermKind::Positive),
    ("desgarro", TermKind::Positive),
    ("desgarros", TermKind::Positive),
    ("colgajo", TermKind::Positive),
    ("asa de cubo", TermKind::Positive),
    ("pico de loro", TermKind::Positive),
    ("fragmento desplazado", TermKind::Positive),
    ("señal oblicua", TermKind::Positive),
    ("lesión", TermKind::HistoryConditional),
    ("lesiones", TermKind::HistoryConditional),
    ("degeneración", TermKind::Degenerative),
    ("degenerativa", TermKind::Degenerative),
    ("degenerativo", TermKind::Degenerative),
    ("intrasustancia", TermKind::Degenerative),
    ("intrameniscal", TermKind::Degenerative),
    ("degeneración mixoide", TermKind::Degenerative),
];

/// NL meniscus: scheur/ruptuur family, lesion family, degeneration.
const MENISCI_NL: &[(&str, TermKind)] = &[
    ("scheur", TermKind::Positive),
    ("scheuren", TermKind::Positive),
    ("scheurvorming", TermKind::Positive),
    ("ruptuur", TermKind::Positive),
    ("flap", TermKind::Positive),
    ("emmerhandgreep", TermKind::Positive),
    ("papegaaibek", TermKind::Positive),
    ("gedisloceerd fragment", TermKind::Positive),
    ("laesie", TermKind::HistoryConditional),
    ("laesies", TermKind::HistoryConditional),
    ("laesio", TermKind::HistoryConditional),
    ("degeneratie", TermKind::Degenerative),
    ("degeneratief", TermKind::Degenerative),
    ("degeneratieve scheur", TermKind::Degenerative),
    ("degeneratief signaal", TermKind::Degenerative),
];

// ── Ligaments (ACL/MCL) — same trap-2a structure: tear/rupture family
//    is Positive, "lesion" family is history-conditional.

/// EN ligaments: tear/rupture/avulsion family. "sprain" is shipped only
/// in ligament-qualified phrases (bare "sprain" cannot be label-assigned
/// and is not a tear word); "acl sprain"/"mcl sprain" are positive.
const LIGAMENTS_EN: &[(&str, TermKind)] = &[
    ("tear", TermKind::Positive),
    ("torn", TermKind::Positive),
    ("rupture", TermKind::Positive),
    ("ruptured", TermKind::Positive),
    ("complete tear", TermKind::Positive),
    ("complete rupture", TermKind::Positive),
    ("partial tear", TermKind::Positive),
    ("full-thickness tear", TermKind::Positive),
    ("full thickness tear", TermKind::Positive),
    ("avulsion", TermKind::Positive),
    ("avulsed", TermKind::Positive),
    ("disruption", TermKind::Positive),
    ("disrupted", TermKind::Positive),
    ("acl sprain", TermKind::Positive),
    ("mcl sprain", TermKind::Positive),
    ("lesion", TermKind::HistoryConditional),
    ("lesions", TermKind::HistoryConditional),
];

/// ES ligaments: rotura/desgarro/avulsión family + lesion family.
/// "esguince" (sprain) is deliberately absent — it cannot be
/// label-assigned and is not a tear word (VERF-6).
const LIGAMENTS_ES: &[(&str, TermKind)] = &[
    ("rotura", TermKind::Positive),
    ("roturas", TermKind::Positive),
    ("desgarro", TermKind::Positive),
    ("desgarros", TermKind::Positive),
    ("avulsión", TermKind::Positive),
    ("arrancamiento", TermKind::Positive),
    ("lesión", TermKind::HistoryConditional),
    ("lesiones", TermKind::HistoryConditional),
];

/// NL ligaments: scheur/ruptuur/avulsie family + lesion family.
const LIGAMENTS_NL: &[(&str, TermKind)] = &[
    ("scheur", TermKind::Positive),
    ("scheuren", TermKind::Positive),
    ("ruptuur", TermKind::Positive),
    ("rupturen", TermKind::Positive),
    ("avulsie", TermKind::Positive),
    ("afscheuring", TermKind::Positive),
    ("laesie", TermKind::HistoryConditional),
    ("laesies", TermKind::HistoryConditional),
    ("laesio", TermKind::HistoryConditional),
];

// ── Fluid — effusion / synovitis / Baker's cyst.

const FLUID_EN: &[(&str, TermKind)] = &[
    ("effusion", TermKind::Positive),
    ("joint effusion", TermKind::Positive),
    ("synovitis", TermKind::Positive),
    ("synovial thickening", TermKind::Positive),
    ("synovial hypertrophy", TermKind::Positive),
    ("baker cyst", TermKind::Positive),
    ("baker's cyst", TermKind::Positive),
    ("bakers cyst", TermKind::Positive),
    ("popliteal cyst", TermKind::Positive),
];

const FLUID_ES: &[(&str, TermKind)] = &[
    ("derrame", TermKind::Positive),
    ("derrame articular", TermKind::Positive),
    ("sinovitis", TermKind::Positive),
    ("engrosamiento sinovial", TermKind::Positive),
    ("quiste de baker", TermKind::Positive),
    ("quiste poplíteo", TermKind::Positive),
];

const FLUID_NL: &[(&str, TermKind)] = &[
    ("effusie", TermKind::Positive),
    ("gewrichtseffusie", TermKind::Positive),
    ("synovitis", TermKind::Positive),
    ("synoviale verdikking", TermKind::Positive),
    ("baker cyste", TermKind::Positive),
    ("cyste van baker", TermKind::Positive),
    ("popliteacyste", TermKind::Positive),
];

// ── Osseous/articular — contusion + fracture terms. The OA descriptors
//    of this slot live in `oa_descriptors(OsseousArticular)`.

const OSSEOUS_EN: &[(&str, TermKind)] = &[
    ("contusion", TermKind::Positive),
    ("bone contusion", TermKind::Positive),
    ("bone bruise", TermKind::Positive),
    ("bone bruising", TermKind::Positive),
    ("bruise", TermKind::Positive),
    ("marrow edema", TermKind::Positive),
    ("marrow oedema", TermKind::Positive),
    ("bone marrow edema", TermKind::Positive),
    ("bone marrow oedema", TermKind::Positive),
    ("fracture", TermKind::Positive),
    ("fractures", TermKind::Positive),
    ("fracture line", TermKind::Positive),
    ("trabecular fracture", TermKind::Positive),
    ("subchondral fracture", TermKind::Positive),
    ("stress fracture", TermKind::Positive),
    ("insufficiency fracture", TermKind::Positive),
    ("cortical fracture", TermKind::Positive),
];

const OSSEOUS_ES: &[(&str, TermKind)] = &[
    ("contusión", TermKind::Positive),
    ("contusiones", TermKind::Positive),
    ("contusión ósea", TermKind::Positive),
    ("edema óseo", TermKind::Positive),
    ("edema de médula ósea", TermKind::Positive),
    ("fractura", TermKind::Positive),
    ("fracturas", TermKind::Positive),
    ("línea de fractura", TermKind::Positive),
    ("fractura trabecular", TermKind::Positive),
];

const OSSEOUS_NL: &[(&str, TermKind)] = &[
    ("contusie", TermKind::Positive),
    ("botcontusie", TermKind::Positive),
    ("beenmergoedeem", TermKind::Positive),
    ("fractuur", TermKind::Positive),
    ("fracturen", TermKind::Positive),
    ("fractuurlijn", TermKind::Positive),
    ("subchondrale fractuur", TermKind::Positive),
];

// ── Trap 2b — OA descriptors, compartment-scoped per slot. No
//    "osteoarthritis"/"osteoartritis"/"artrosis"/"artrose" anywhere:
//    the OA lemma is never a term. Blanket "tricompartmental" is
//    Degenerative → Uncertain on all three OA labels (§4e).

/// EN medial TF descriptors — the Menisci slot (medial compartment is
/// the one described there).
const OA_MEDIAL_EN: &[(&str, TermKind)] = &[
    ("medial femoral cartilage", TermKind::OaDescriptor),
    ("medial tibial cartilage", TermKind::OaDescriptor),
    ("medial cartilage", TermKind::OaDescriptor),
    ("medial joint space", TermKind::OaDescriptor),
    ("medial osteophyte", TermKind::OaDescriptor),
    ("medial osteophytes", TermKind::OaDescriptor),
    ("medial subchondral", TermKind::OaDescriptor),
    ("medial compartment", TermKind::OaDescriptor),
];

/// ES medial TF descriptors.
const OA_MEDIAL_ES: &[(&str, TermKind)] = &[
    ("cartílago femoral medial", TermKind::OaDescriptor),
    ("cartílago tibial medial", TermKind::OaDescriptor),
    ("cartílago medial", TermKind::OaDescriptor),
    ("interlínea articular medial", TermKind::OaDescriptor),
    ("interlínea medial", TermKind::OaDescriptor),
    ("osteofito medial", TermKind::OaDescriptor),
    ("osteofitos mediales", TermKind::OaDescriptor),
    ("esclerosis subcondral medial", TermKind::OaDescriptor),
    ("quiste subcondral medial", TermKind::OaDescriptor),
    ("compartimento medial", TermKind::OaDescriptor),
];

/// NL medial TF descriptors.
const OA_MEDIAL_NL: &[(&str, TermKind)] = &[
    ("mediale femurcondyl", TermKind::OaDescriptor),
    ("mediale tibiaplateau", TermKind::OaDescriptor),
    ("mediale femur", TermKind::OaDescriptor),
    ("mediale tibia", TermKind::OaDescriptor),
    ("mediale gewrichtsspleet", TermKind::OaDescriptor),
    ("mediale osteofyt", TermKind::OaDescriptor),
    ("mediale osteofyten", TermKind::OaDescriptor),
    ("mediale subchondrale", TermKind::OaDescriptor),
    ("mediale kraakbeen", TermKind::OaDescriptor),
    ("mediale compartiment", TermKind::OaDescriptor),
];

/// EN medial+lateral — the OsseousArticular slot; the caller splits the
/// medial-scoped vs lateral-scoped terms onto Medial OA / Lateral OA.
/// "tricompartmental" and "degenerative joint disease" are blanket
/// Degenerative (uncertain on all three OA labels).
const OA_BOTH_EN: &[(&str, TermKind)] = &[
    ("medial femoral cartilage", TermKind::OaDescriptor),
    ("medial tibial cartilage", TermKind::OaDescriptor),
    ("medial cartilage", TermKind::OaDescriptor),
    ("medial joint space", TermKind::OaDescriptor),
    ("medial osteophyte", TermKind::OaDescriptor),
    ("medial osteophytes", TermKind::OaDescriptor),
    ("medial subchondral", TermKind::OaDescriptor),
    ("medial compartment", TermKind::OaDescriptor),
    ("lateral femoral cartilage", TermKind::OaDescriptor),
    ("lateral tibial cartilage", TermKind::OaDescriptor),
    ("lateral cartilage", TermKind::OaDescriptor),
    ("lateral joint space", TermKind::OaDescriptor),
    ("lateral osteophyte", TermKind::OaDescriptor),
    ("lateral osteophytes", TermKind::OaDescriptor),
    ("lateral subchondral", TermKind::OaDescriptor),
    ("lateral compartment", TermKind::OaDescriptor),
    ("tricompartmental", TermKind::Degenerative),
    ("degenerative joint disease", TermKind::Degenerative),
];

/// ES medial+lateral descriptors + blanket "tricompartimental".
const OA_BOTH_ES: &[(&str, TermKind)] = &[
    ("cartílago femoral medial", TermKind::OaDescriptor),
    ("cartílago tibial medial", TermKind::OaDescriptor),
    ("cartílago medial", TermKind::OaDescriptor),
    ("interlínea articular medial", TermKind::OaDescriptor),
    ("interlínea medial", TermKind::OaDescriptor),
    ("osteofito medial", TermKind::OaDescriptor),
    ("osteofitos mediales", TermKind::OaDescriptor),
    ("esclerosis subcondral medial", TermKind::OaDescriptor),
    ("quiste subcondral medial", TermKind::OaDescriptor),
    ("compartimento medial", TermKind::OaDescriptor),
    ("cartílago femoral lateral", TermKind::OaDescriptor),
    ("cartílago tibial lateral", TermKind::OaDescriptor),
    ("cartílago lateral", TermKind::OaDescriptor),
    ("interlínea articular lateral", TermKind::OaDescriptor),
    ("interlínea lateral", TermKind::OaDescriptor),
    ("osteofito lateral", TermKind::OaDescriptor),
    ("osteofitos laterales", TermKind::OaDescriptor),
    ("esclerosis subcondral lateral", TermKind::OaDescriptor),
    ("quiste subcondral lateral", TermKind::OaDescriptor),
    ("compartimento lateral", TermKind::OaDescriptor),
    ("tricompartimental", TermKind::Degenerative),
];

/// NL medial+lateral descriptors (no blanket term — the Dutch
/// "tricompartimenteel" phrase is not confident enough to ship).
const OA_BOTH_NL: &[(&str, TermKind)] = &[
    ("mediale femurcondyl", TermKind::OaDescriptor),
    ("mediale tibiaplateau", TermKind::OaDescriptor),
    ("mediale femur", TermKind::OaDescriptor),
    ("mediale tibia", TermKind::OaDescriptor),
    ("mediale gewrichtsspleet", TermKind::OaDescriptor),
    ("mediale osteofyt", TermKind::OaDescriptor),
    ("mediale osteofyten", TermKind::OaDescriptor),
    ("mediale subchondrale", TermKind::OaDescriptor),
    ("mediale kraakbeen", TermKind::OaDescriptor),
    ("mediale compartiment", TermKind::OaDescriptor),
    ("laterale femurcondyl", TermKind::OaDescriptor),
    ("laterale tibiaplateau", TermKind::OaDescriptor),
    ("laterale femur", TermKind::OaDescriptor),
    ("laterale tibia", TermKind::OaDescriptor),
    ("laterale gewrichtsspleet", TermKind::OaDescriptor),
    ("laterale osteofyt", TermKind::OaDescriptor),
    ("laterale osteofyten", TermKind::OaDescriptor),
    ("laterale subchondrale", TermKind::OaDescriptor),
    ("laterale kraakbeen", TermKind::OaDescriptor),
    ("laterale compartiment", TermKind::OaDescriptor),
];

/// EN PF/patellar descriptors — the ExtensorMechanism slot.
/// Chondromalacia is here (it never matches the OA lemma).
const OA_PF_EN: &[(&str, TermKind)] = &[
    ("patellar cartilage", TermKind::OaDescriptor),
    ("trochlear cartilage", TermKind::OaDescriptor),
    ("trochlea", TermKind::OaDescriptor),
    ("patellofemoral", TermKind::OaDescriptor),
    ("patellofemoral joint", TermKind::OaDescriptor),
    ("chondromalacia", TermKind::OaDescriptor),
    ("chondromalacia patellae", TermKind::OaDescriptor),
    ("retropatellar", TermKind::OaDescriptor),
    ("retropatellar cartilage", TermKind::OaDescriptor),
    ("pf joint", TermKind::OaDescriptor),
];

/// ES PF/patellar descriptors.
const OA_PF_ES: &[(&str, TermKind)] = &[
    ("cartílago rotuliano", TermKind::OaDescriptor),
    ("tróclea", TermKind::OaDescriptor),
    ("cartílago troclear", TermKind::OaDescriptor),
    ("patelofemoral", TermKind::OaDescriptor),
    ("articulación patelofemoral", TermKind::OaDescriptor),
    ("condromalacia", TermKind::OaDescriptor),
    ("condromalacia rotuliana", TermKind::OaDescriptor),
    ("retropatelar", TermKind::OaDescriptor),
];

/// NL PF/patellar descriptors.
const OA_PF_NL: &[(&str, TermKind)] = &[
    ("patellofemoraal", TermKind::OaDescriptor),
    ("retropatellair kraakbeen", TermKind::OaDescriptor),
    ("trochleair kraakbeen", TermKind::OaDescriptor),
    ("trochlea", TermKind::OaDescriptor),
    ("chondromalacie", TermKind::OaDescriptor),
];

// ── Trap 2c — implicit negatives (template-303 pre-written family).
//    General negation cues ("no", "sin", "geen", "niet", "zonder") live
//    in `assertion::NEGATION_CUES`, not here; this table is the
//    "this slot is normal" family that also marks the slot as fired.

const IMPLICIT_NEG_EN: &[&str] = &[
    "intact",
    "normal",
    "unremarkable",
    "within normal limits",
    "no evidence of",
    "no evidence for",
    "no sign of",
    "no signs of",
    "no abnormality",
    "no abnormalities",
    "no findings",
    "without",
];

const IMPLICIT_NEG_ES: &[&str] = &[
    "íntegro",
    "íntegros",
    "normal",
    "normales",
    "sin hallazgos",
    "sin hallazgos patológicos",
    "sin signos de",
    "sin evidencia de",
    "sin alteraciones",
];

/// NL implicit negatives — "geen aanwijzingen voor" / "geen tekenen
/// van" are ContextD-verified (RESEARCH §4h); "geen afwijkingen" and
/// "zonder afwijkingen" are the standard slot-normal phrases.
const IMPLICIT_NEG_NL: &[&str] = &[
    "intact",
    "normaal",
    "normale",
    "geen afwijkingen",
    "geen aanwijzingen voor",
    "geen tekenen van",
    "zonder afwijkingen",
];

// ── Trap 2a — history conditionals. The lesion family first (ESSR:
//    radiologists write "lesion" rather than "tear" absent trauma
//    history), then the trauma/acute context words that upgrade a
//    lesion match to Positive. Order is part of the contract.

const HC_EN: &[&str] = &[
    "lesion",
    "lesions",
    "trauma",
    "traumatic",
    "injury",
    "injuries",
    "injured",
    "acute",
    "twist",
    "twisting",
    "pivoting",
    "varus",
    "valgus",
    "hyperextension",
    "contusion",
    "contusions",
    "bruise",
    "bruises",
    "bruising",
    "fall",
];

const HC_ES: &[&str] = &[
    "lesión",
    "lesiones",
    "traumatismo",
    "trauma",
    "traumático",
    "traumática",
    "agudo",
    "aguda",
    "torcedura",
    "giro",
    "varo",
    "valgo",
    "hiperextensión",
    "contusión",
    "contusiones",
    "esguince",
];

const HC_NL: &[&str] = &[
    "laesie",
    "laesies",
    "laesio",
    "trauma",
    "traumatisch",
    "acuut",
    "letsel",
    "verdraaiing",
    "rotatie",
    "varus",
    "valgus",
    "hyperextensie",
    "contusie",
];

// ── Template-303 section headers. EN only: ES/NL header terminology is
//    unverified (RESEARCH §4h) — the segmenter falls back to Impression.
//    Each header ships in canonical, lowercase, and lowercase-colon
//    forms (matching happens on normalized text).

const HEADERS_EN: &[(&str, Slot)] = &[
    ("MENISCI", Slot::Menisci),
    ("menisci", Slot::Menisci),
    ("menisci:", Slot::Menisci),
    ("LIGAMENTS", Slot::Ligaments),
    ("ligaments", Slot::Ligaments),
    ("ligaments:", Slot::Ligaments),
    ("EXTENSOR MECHANISM", Slot::ExtensorMechanism),
    ("extensor mechanism", Slot::ExtensorMechanism),
    ("extensor mechanism:", Slot::ExtensorMechanism),
    ("FLUID", Slot::Fluid),
    ("fluid", Slot::Fluid),
    ("fluid:", Slot::Fluid),
    ("OSSEOUS/ARTICULAR", Slot::OsseousArticular),
    ("osseous/articular", Slot::OsseousArticular),
    ("osseous/articular:", Slot::OsseousArticular),
    ("OSSEOUS ARTICULAR", Slot::OsseousArticular),
    ("osseous articular", Slot::OsseousArticular),
    ("osseous articular:", Slot::OsseousArticular),
    ("IMPRESSION", Slot::Impression),
    ("impression", Slot::Impression),
    ("impression:", Slot::Impression),
];

/// Finding terms per (slot, lang). Term is a lowercase word/phrase.
pub fn slot_terms(slot: Slot, lang: Lang) -> &'static [(&'static str, TermKind)] {
    match (slot, lang) {
        (Slot::Menisci, Lang::En) => MENISCI_EN,
        (Slot::Menisci, Lang::Es) => MENISCI_ES,
        (Slot::Menisci, Lang::Nl) => MENISCI_NL,
        (Slot::Ligaments, Lang::En) => LIGAMENTS_EN,
        (Slot::Ligaments, Lang::Es) => LIGAMENTS_ES,
        (Slot::Ligaments, Lang::Nl) => LIGAMENTS_NL,
        (Slot::Fluid, Lang::En) => FLUID_EN,
        (Slot::Fluid, Lang::Es) => FLUID_ES,
        (Slot::Fluid, Lang::Nl) => FLUID_NL,
        (Slot::OsseousArticular, Lang::En) => OSSEOUS_EN,
        (Slot::OsseousArticular, Lang::Es) => OSSEOUS_ES,
        (Slot::OsseousArticular, Lang::Nl) => OSSEOUS_NL,
        // ExtensorMechanism: no direct target (§1.2) — PF descriptors
        // come from `oa_descriptors(ExtensorMechanism)`. Impression:
        // read by the caller unioning the primary-slot tables (§1.3).
        _ => EMPTY_TERMS,
    }
}

/// Compartment-scoped OA descriptors per compartment slot. The
/// compartment is encoded in the slot passed by the caller
/// (Menisci → medial TF, ExtensorMechanism → PF/patellar,
/// OsseousArticular → medial + lateral, split by the caller). Blanket
/// "tricompartmental" is Degenerative → Uncertain on all three OA
/// labels. The "thinning" vs "loss" grade rule (plan §2b) is the
/// caller's, applied to the fired descriptor stem.
pub fn oa_descriptors(slot: Slot, lang: Lang) -> &'static [(&'static str, TermKind)] {
    match (slot, lang) {
        (Slot::Menisci, Lang::En) => OA_MEDIAL_EN,
        (Slot::Menisci, Lang::Es) => OA_MEDIAL_ES,
        (Slot::Menisci, Lang::Nl) => OA_MEDIAL_NL,
        (Slot::OsseousArticular, Lang::En) => OA_BOTH_EN,
        (Slot::OsseousArticular, Lang::Es) => OA_BOTH_ES,
        (Slot::OsseousArticular, Lang::Nl) => OA_BOTH_NL,
        (Slot::ExtensorMechanism, Lang::En) => OA_PF_EN,
        (Slot::ExtensorMechanism, Lang::Es) => OA_PF_ES,
        (Slot::ExtensorMechanism, Lang::Nl) => OA_PF_NL,
        _ => EMPTY_TERMS,
    }
}

/// Implicit-negative family (trap 2c): normal, unremarkable, intact …
/// per language. A match in a slot is a Negative for that slot's labels
/// and marks the slot as fired. General negation cues are the assertion
/// layer's (`assertion::NEGATION_CUES`).
pub fn implicit_negatives(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::En => IMPLICIT_NEG_EN,
        Lang::Es => IMPLICIT_NEG_ES,
        Lang::Nl => IMPLICIT_NEG_NL,
        Lang::Other => EMPTY_WORDS,
    }
}

/// History-conditional family (trap 2a): the "lesion" words first, then
/// the trauma/acute context words that upgrade them to Positive (a
/// lesion match with any context word present in the report is a
/// Positive; without one it is Uncertain — never a weak positive).
pub fn history_conditionals(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::En => HC_EN,
        Lang::Es => HC_ES,
        Lang::Nl => HC_NL,
        Lang::Other => EMPTY_WORDS,
    }
}

/// Template-303 section headers per language, for `mod.rs::segment`.
/// Block order in the template: MENISCI → LIGAMENTS → EXTENSOR MECHANISM
/// → FLUID → OSSEOUS/ARTICULAR → IMPRESSION. ES/NL are deliberately
/// empty — unverified header terminology is not built on (RESEARCH §4h);
/// the segmenter falls back to Impression, where positive assertions
/// are still authoritative (§1.3).
pub fn section_headers(lang: Lang) -> &'static [(&'static str, Slot)] {
    match lang {
        Lang::En => HEADERS_EN,
        _ => EMPTY_HEADERS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medical::report::{Lang, Slot};

    const TERM_SLOTS: [Slot; 6] = [
        Slot::Menisci,
        Slot::Ligaments,
        Slot::ExtensorMechanism,
        Slot::Fluid,
        Slot::OsseousArticular,
        Slot::Impression,
    ];
    const OA_SLOTS: [Slot; 3] = [
        Slot::Menisci,
        Slot::OsseousArticular,
        Slot::ExtensorMechanism,
    ];
    const LANGS: [Lang; 3] = [Lang::En, Lang::Es, Lang::Nl];

    fn kind_of(slot: Slot, lang: Lang, term: &str) -> Option<TermKind> {
        slot_terms(slot, lang)
            .iter()
            .find(|(t, _)| *t == term)
            .map(|(_, k)| *k)
    }

    fn oa_kind_of(slot: Slot, lang: Lang, term: &str) -> Option<TermKind> {
        oa_descriptors(slot, lang)
            .iter()
            .find(|(t, _)| *t == term)
            .map(|(_, k)| *k)
    }

    #[test]
    fn lesion_is_history_conditional_but_distortion_family_is_positive() {
        assert_eq!(
            kind_of(Slot::Menisci, Lang::En, "lesion"),
            Some(TermKind::HistoryConditional)
        );
        assert_eq!(
            kind_of(Slot::Menisci, Lang::En, "tear"),
            Some(TermKind::Positive)
        );
        assert_eq!(
            kind_of(Slot::Menisci, Lang::Es, "rotura"),
            Some(TermKind::Positive)
        );
        assert_eq!(
            kind_of(Slot::Menisci, Lang::Es, "desgarro"),
            Some(TermKind::Positive)
        );
        assert_eq!(
            kind_of(Slot::Menisci, Lang::Nl, "scheur"),
            Some(TermKind::Positive)
        );
        assert_eq!(
            kind_of(Slot::Menisci, Lang::Nl, "laesie"),
            Some(TermKind::HistoryConditional)
        );
        assert_eq!(
            kind_of(Slot::Menisci, Lang::En, "intrasubstance"),
            Some(TermKind::Degenerative)
        );
        assert_eq!(
            kind_of(Slot::Ligaments, Lang::En, "lesion"),
            Some(TermKind::HistoryConditional)
        );
        assert_eq!(
            kind_of(Slot::Ligaments, Lang::En, "rupture"),
            Some(TermKind::Positive)
        );
    }

    #[test]
    fn no_oa_lemma_in_any_oa_table() {
        for slot in OA_SLOTS {
            for lang in LANGS {
                for (term, _) in oa_descriptors(slot, lang) {
                    assert!(
                        !term.contains("osteoarthritis"),
                        "lemma in {slot:?}/{lang:?}: {term}"
                    );
                    assert!(
                        !term.contains("osteoartritis"),
                        "lemma in {slot:?}/{lang:?}: {term}"
                    );
                    assert!(
                        !term.contains("artrosis"),
                        "ES lemma in {slot:?}/{lang:?}: {term}"
                    );
                    assert!(
                        !term.contains("artrose"),
                        "NL lemma in {slot:?}/{lang:?}: {term}"
                    );
                }
            }
        }
    }

    #[test]
    fn chondromalacia_is_in_the_pf_lexicon() {
        assert_eq!(
            oa_kind_of(Slot::ExtensorMechanism, Lang::En, "chondromalacia"),
            Some(TermKind::OaDescriptor)
        );
        assert_eq!(
            oa_kind_of(Slot::ExtensorMechanism, Lang::Es, "condromalacia"),
            Some(TermKind::OaDescriptor)
        );
        assert_eq!(
            oa_kind_of(Slot::ExtensorMechanism, Lang::Nl, "chondromalacie"),
            Some(TermKind::OaDescriptor)
        );
    }

    #[test]
    fn blanket_tricompartmental_is_degenerative_not_positive() {
        assert_eq!(
            oa_kind_of(Slot::OsseousArticular, Lang::En, "tricompartmental"),
            Some(TermKind::Degenerative)
        );
        assert_eq!(
            oa_kind_of(Slot::OsseousArticular, Lang::Es, "tricompartimental"),
            Some(TermKind::Degenerative)
        );
    }

    #[test]
    fn intact_is_an_en_implicit_negative() {
        assert!(implicit_negatives(Lang::En).contains(&"intact"));
        assert!(implicit_negatives(Lang::En).contains(&"normal"));
        assert!(implicit_negatives(Lang::En).contains(&"unremarkable"));
        assert!(implicit_negatives(Lang::Es).contains(&"íntegro"));
        assert!(implicit_negatives(Lang::Nl).contains(&"geen aanwijzingen voor"));
        assert!(implicit_negatives(Lang::Nl).contains(&"geen tekenen van"));
    }

    #[test]
    fn es_nl_meniscus_and_acl_tables_are_not_empty() {
        for lang in [Lang::Es, Lang::Nl] {
            assert!(
                !slot_terms(Slot::Menisci, lang).is_empty(),
                "meniscus {lang:?} is empty"
            );
            assert!(
                !slot_terms(Slot::Ligaments, lang).is_empty(),
                "ligaments {lang:?} is empty"
            );
        }
    }

    #[test]
    fn diacritics_are_stored_in_es_nl_tables() {
        assert_eq!(
            kind_of(Slot::Menisci, Lang::Es, "lesión"),
            Some(TermKind::HistoryConditional)
        );
        assert!(implicit_negatives(Lang::Es).contains(&"íntegro"));
        assert!(oa_descriptors(Slot::ExtensorMechanism, Lang::Es)
            .iter()
            .any(|(t, _)| *t == "tróclea"));
    }

    #[test]
    fn all_terms_are_lowercase() {
        for lang in LANGS {
            for slot in TERM_SLOTS {
                for (term, _) in slot_terms(slot, lang) {
                    assert_eq!(
                        term,
                        &term.to_lowercase(),
                        "uppercase term {term} in {slot:?}/{lang:?}"
                    );
                }
            }
            for slot in OA_SLOTS {
                for (term, _) in oa_descriptors(slot, lang) {
                    assert_eq!(
                        term,
                        &term.to_lowercase(),
                        "uppercase term {term} in oa {slot:?}/{lang:?}"
                    );
                }
            }
            for term in implicit_negatives(lang) {
                assert_eq!(
                    term,
                    &term.to_lowercase(),
                    "uppercase implicit negative {term} in {lang:?}"
                );
            }
            for term in history_conditionals(lang) {
                assert_eq!(
                    term,
                    &term.to_lowercase(),
                    "uppercase history conditional {term} in {lang:?}"
                );
            }
        }
    }

    #[test]
    fn en_headers_shipped_es_nl_deliberately_empty() {
        assert!(section_headers(Lang::En).contains(&("MENISCI", Slot::Menisci)));
        assert!(section_headers(Lang::En).contains(&("impression:", Slot::Impression)));
        assert!(section_headers(Lang::En).contains(&("OSSEOUS/ARTICULAR", Slot::OsseousArticular)));
        assert!(section_headers(Lang::Es).is_empty());
        assert!(section_headers(Lang::Nl).is_empty());
        assert!(section_headers(Lang::Other).is_empty());
    }

    #[test]
    fn history_conditionals_carry_lesion_and_context_words() {
        assert!(history_conditionals(Lang::En).contains(&"lesion"));
        assert!(history_conditionals(Lang::En).contains(&"trauma"));
        assert!(history_conditionals(Lang::En).contains(&"hyperextension"));
        assert!(history_conditionals(Lang::Es).contains(&"lesión"));
        assert!(history_conditionals(Lang::Es).contains(&"hiperextensión"));
        assert!(history_conditionals(Lang::Nl).contains(&"laesio"));
        assert!(history_conditionals(Lang::Nl).contains(&"hyperextensie"));
        assert!(history_conditionals(Lang::Nl).contains(&"letsel"));
    }

    #[test]
    fn extensor_mechanism_and_impression_have_no_direct_terms() {
        assert!(slot_terms(Slot::ExtensorMechanism, Lang::En).is_empty());
        assert!(slot_terms(Slot::Impression, Lang::En).is_empty());
    }

    #[test]
    fn other_language_is_always_empty() {
        assert!(slot_terms(Slot::Menisci, Lang::Other).is_empty());
        assert!(oa_descriptors(Slot::OsseousArticular, Lang::Other).is_empty());
        assert!(implicit_negatives(Lang::Other).is_empty());
        assert!(history_conditionals(Lang::Other).is_empty());
    }
}
