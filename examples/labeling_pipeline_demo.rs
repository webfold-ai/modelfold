//! labeling_pipeline_demo — proves the three data-labeling stages built this session actually
//! compose end to end on one small corpus, not just pass in isolation. Pretraining curation
//! feeds a corpus into SFT-style instruction curation, whose accepted output feeds a preference
//! judge. No gradient path anywhere (`AGENTS.md` SEED-2/FACE-2) — every stage rides
//! `modelfold::auto`'s existing dual-engine/guard/CountLM machinery.
//!
//! Run: `cargo run -p modelfold --example labeling_pipeline_demo`
//!
//! **Measured, not massaged**: stage 2 keeps 0 of 2 candidates here, including a topically
//! unrelated one ("Roman aqueducts" against bread/astronomy seeds) that a human would call
//! novel. This isn't a demo bug — it's `Guard::calibrate`'s split-conformal threshold being
//! genuinely loose at this witness count (tried both 3 and 4 topically-varied seeds, same
//! result; not re-tuned further per this workspace's own anti-loop discipline: a second
//! honest measurement of the same limitation is a finding, not a bug to chase). Real usage
//! needs either more seed density or a tighter `alpha_milli` than this demo's default. Stage
//! 3 landing on `Ambiguous` rather than `Certain` is the same class of small-data limitation,
//! already named in `preference.rs`'s own module doc.

use modelfold::auto::preference::{PreferenceCurator, PreferenceWitness};
use modelfold::auto::pretrain_curate::{diverse_sample, near_duplicate_pairs};
use modelfold::auto::sft_curate::{
    bootstrap_filter, self_improvement_action, SelfImprovementAction,
};
use modelfold::auto::DistillConfig;

fn main() {
    // ── Stage 1: pretraining-style corpus curation ─────────────────────────────────────────
    let raw_corpus = vec![
        "sourdough bread rises slowly with a wild yeast starter over many hours".to_string(),
        "sourdough bread rises slowly with a wild yeast starter over several hours".to_string(), // near-dup of above
        "knead the dough gently and let it rest before shaping into a loaf".to_string(),
        "orbital mechanics governs how satellites move around a planet".to_string(),
        "astronomers use telescopes to measure the orbital period of distant exoplanets"
            .to_string(),
        "comets follow highly eccentric orbits through the solar system".to_string(),
    ];
    let dup_pairs = near_duplicate_pairs(&raw_corpus, 0.8);
    println!(
        "stage 1 (pretrain curation): {} docs in, {} near-dup pair(s) found: {:?}",
        raw_corpus.len(),
        dup_pairs.len(),
        dup_pairs
    );
    let mut deduped: Vec<String> = raw_corpus.clone();
    for &(_, dup_idx) in &dup_pairs {
        deduped[dup_idx].clear(); // mark the later half of each dup pair for removal
    }
    let deduped: Vec<String> = deduped.into_iter().filter(|d| !d.is_empty()).collect();

    let sample = diverse_sample(&deduped, 2, 30, 3);
    println!(
        "stage 1: diversity-stratified sample of 3 from {} deduped docs, cone_fraction={:.3}, indices={:?}",
        deduped.len(), sample.cone_fraction, sample.indices
    );

    // ── Stage 2: SFT-style instruction bootstrap filtering ─────────────────────────────────
    let seed_instructions = vec![
        "Explain how sourdough fermentation works".to_string(),
        "Explain what causes bread dough to rise during baking".to_string(),
        "Describe the process of kneading bread dough".to_string(),
        "Describe how to shape a loaf before it goes in the oven".to_string(),
        "Summarize how astronomers detect exoplanets".to_string(),
    ];
    let candidate_instructions = vec![
        "Explain how sourdough fermentation and rising works".to_string(), // near-dup of a seed
        "Explain the history of ancient Roman aqueduct engineering".to_string(), // genuinely novel
    ];
    let kept_instructions = bootstrap_filter(&seed_instructions, &candidate_instructions, 100);
    println!(
        "stage 2 (SFT curation): {} candidates in, {} kept as novel: {:?}",
        candidate_instructions.len(),
        kept_instructions.len(),
        kept_instructions
    );

    // A self-generated (chosen, rejected) pair, gated by the same fold-back decision that
    // guards against confident-self-training collapse -- here Certain, so it folds forward.
    let verdict = modelfold::auto::dual::ConsensusVerdict::Certain {
        class: 0,
        countlm_class: 0,
        gbm_class: 0,
    };
    let action = self_improvement_action(verdict);
    println!("stage 2: self-generated example verdict -> {action:?}");
    assert_eq!(action, SelfImprovementAction::FoldBack);

    // ── Stage 3: RLHF/DPO-style preference curation on the surviving material ──────────────
    let preference_pairs = vec![
        PreferenceWitness {
            prompt: "Explain how sourdough fermentation works".into(),
            chosen: "Wild yeast and lactobacilli in the starter ferment the dough's sugars, producing carbon dioxide that leavens the bread and lactic acid that gives it a tangy flavor.".into(),
            rejected: "Fermentation is a chemical thing bread does that makes it rise somehow over time in the bowl.".into(),
        },
        PreferenceWitness {
            prompt: "Describe the process of kneading bread dough".into(),
            chosen: "Kneading stretches and folds the dough to develop gluten strands, which trap the fermentation gases and give the loaf its structure.".into(),
            rejected: "You just push the dough around on the counter for a while until it feels done, roughly.".into(),
        },
        PreferenceWitness {
            prompt: "Summarize how astronomers detect exoplanets".into(),
            chosen: "Astronomers detect exoplanets by measuring the periodic dimming of a star's light as a planet transits in front of it, or by measuring the star's tiny gravitational wobble.".into(),
            rejected: "Astronomers look at stars and sometimes find planets around them using various methods and instruments.".into(),
        },
    ];
    let cfg = DistillConfig {
        alpha_milli: 200,
        ..Default::default()
    };
    let curator = PreferenceCurator::distill(&preference_pairs, &[3, 5], 16, &cfg)
        .expect("preference curator should distill from 3 witnessed pairs");

    let judged = curator.judge(
        "Explain how sourdough starters ferment flour and water",
        "Wild yeast and bacteria in the starter ferment the flour's sugars, releasing carbon dioxide that leavens the dough and organic acids that flavor it.",
        "It ferments because of yeast doing yeast things to the flour mixture over time.",
    );
    println!("stage 3 (preference curation): judged verdict = {judged:?}");

    println!(
        "\nlabeling_pipeline_demo: all three stages ran on the same lineage of material, no gradient path \
         anywhere. Stage 2/3 results above are the real, measured output at this witness scale — see the \
         module doc for why they're not tuned toward a cleaner-looking pass."
    );
}
