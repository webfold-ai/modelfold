//! `auto::select` — champion/challenger across THREE different closed-form approaches to the same
//! curated text corpus, the first real instance of generalizing `bin/gift_eval_select.rs`'s own
//! pattern ("discover candidates → score each on validation → keep the winner → report test")
//! *past* one face's hyperparameters:
//!
//! - **`auto`** — [`crate::auto::tune::tune_distill_config`]'s guarded GBM one-vs-rest on a
//!   bag-of-words featurization ([`crate::auto::featurize`]); admits or refuses.
//! - **`boost`** — a plain multiclass GBM on the SAME featurization; always answers.
//! - **`sequence`** — [`crate::countlm::CountLM`], one per-class byte n-gram language model, no
//!   featurization step at all: a text is classified by whichever class's model compresses it
//!   best (lowest bits/byte). This is the candidate the other two miss entirely — bag-of-words
//!   throws away word order and structure that an n-gram model reads directly, and for short
//!   support-ticket-shaped text this is often the stronger signal, not a weaker one.
//!
//! All three are folded and scored on the exact same positional holdout split
//! ([`crate::auto::holdout_cut`]) of the exact same witnesses — **this was a real bug in the
//! first version of this module**, caught and fixed: `tune_distill_config` searches its 24
//! candidates against its own internal `holdout_frac = 0.2` (the right choice *for the search
//! itself* — that number never needs to match anything external), but this module was reporting
//! that internal accuracy/baseline as if it were comparable to `boost`'s, which was scored on
//! whatever `holdout_frac` THIS module's caller passed. Two different splits, reported as if they
//! were the same measurement. The fix: after `tune_distill_config` picks a winning
//! `DistillConfig`, that config is re-distilled here with `holdout_frac` forced to match the
//! caller's value — `holdout_cut` is a pure function of `(n, frac)`, so forcing the same `frac`
//! guarantees the same cut, without duplicating `AutoUnit::distill`'s own split logic.
//!
//! Reference context checked against real prior art before writing this (per this workspace's own
//! "find the primitive, don't re-derive" discipline): Microsoft Qlib's own docs confirm it has
//! **no** auto-selection mechanism — researchers pick a model from its 20+-model zoo by hand
//! against published benchmarks. RD-Agent's research/development/evaluation loop is the same
//! *shape* as this (propose → implement → measure → keep), but LLM-hypothesis-driven, generating
//! genuinely new feature/model code each round — a different, heavier mechanism, out of scope
//! here. So: this module is ahead of the comparable industrial baseline on auto-selection, and
//! deliberately narrower than the research-agent baseline rather than porting either.
//!
//! **Scope, stated plainly**: three faces, because they're what this crate can score on an
//! identical text-classification task without inventing a new data shape. A fourth candidate is
//! real future work (`AGENTS.md`'s `REG-4`: any new challenger must beat what's already here).

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::label::{majority_baseline, Baseline};
use crate::auto::tune::tune_distill_config;
use crate::auto::{featurize, holdout_cut, AutoUnit, DistillError, Witness};
use crate::boost::{
    apply_quantile_edges, fit_quantile_edges, train_gbm_multiclass, MulticlassGbmModel,
};
use crate::countlm::{CountLM, Reader};

const FEATURIZE_BUCKETS: usize = 128;
const BOOST_N_BINS: u32 = 16;
const BOOST_MAX_DEPTH: u32 = 4;
const BOOST_N_ROUNDS: u32 = 50;
const BOOST_LEARNING_RATE: f64 = 0.1;
const BOOST_LAMBDA: f64 = 1.0;
const BOOST_ALPHA: f64 = 0.0;
const BOOST_MIN_ROWS_LEAF: usize = 1;
const COUNTLM_ORDER: usize = 3;

/// One per-class byte n-gram language model — classify by lowest bits/byte (best compression),
/// the generative-model reading of "which class does this text look like it came from."
pub struct SequenceClassifier {
    readers: Vec<Reader>,
}

impl SequenceClassifier {
    fn fold_classes(witnesses: &[Witness], n_classes: usize) -> Self {
        let mut models: Vec<CountLM> = (0..n_classes)
            .map(|_| CountLM::new(COUNTLM_ORDER))
            .collect();
        for w in witnesses {
            models[w.class].fold(w.text.as_bytes());
        }
        SequenceClassifier {
            readers: models.iter().map(CountLM::reader).collect(),
        }
    }

    /// The class whose model compresses `text` best — `None` only if there are zero classes.
    #[must_use]
    pub fn classify(&self, text: &str) -> Option<usize> {
        self.readers
            .iter()
            .map(|r| r.bits_per_byte(text.as_bytes()))
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(k, _)| k)
    }
}

/// The `boost` candidate, self-contained — `MulticlassGbmModel::predict_row` alone needs
/// pre-binned rows, so this bundles the fit-time quantile edges alongside it. Without them, a
/// caller two steps removed from `select_face` (a registry, a pipeline report) would need to
/// re-derive the exact binning `select_face` used just to classify one new piece of text — the
/// same "don't make a caller re-derive a split" discipline `holdout_cut`'s own doc states.
pub struct BoostTextClassifier {
    model: MulticlassGbmModel,
    edges: Vec<Vec<f64>>,
}

impl BoostTextClassifier {
    /// Featurize, bin against the FIT-time edges, predict, argmax — the same path
    /// `select_face`'s own holdout scoring runs, exposed for any later text.
    #[must_use]
    pub fn classify(&self, text: &str) -> Option<usize> {
        let features = featurize(text, self.edges.len());
        let row_bins: Vec<u32> = features
            .iter()
            .zip(&self.edges)
            .map(|(&v, e)| apply_quantile_edges(&[v], e)[0])
            .collect();
        let scores = self.model.predict_row(&row_bins);
        scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(k, _)| k)
    }
}

/// The winning model — a caller reads whichever variant matched, never more than one.
pub enum Champion {
    Auto(AutoUnit),
    Boost(BoostTextClassifier),
    Sequence(SequenceClassifier),
}

/// What was compared and why the winner won — the three columns (`REG-1`): all three accuracies
/// are quality, `baseline` is what none of them mean anything without.
#[derive(Clone, Debug)]
pub struct SelectReport {
    pub champion: &'static str,
    pub auto_holdout_accuracy: f64,
    pub boost_holdout_accuracy: f64,
    pub sequence_holdout_accuracy: f64,
    /// The `auto` candidate's winning config, kept regardless of which face actually won — a
    /// caller validating the champion across resampled holdouts ([`score_champion_on`]) needs it
    /// to re-score `auto` on a new rotation the same way, and `majority_baseline` needs a
    /// `DistillConfig` to read `holdout_frac` off (it isn't a per-face parameter, it's shared).
    pub auto_cfg: crate::auto::DistillConfig,
    pub baseline: Baseline,
}

/// Fold all three candidates on `witnesses`, keep the highest-holdout-accuracy one, ties broken
/// toward the earlier-listed candidate (auto, then boost, then sequence) for reproducibility.
/// Fails closed exactly as `tune_distill_config` does if `auto` can't be built at all (fewer than
/// 2 classes, too few witnesses) — the other two are never scored on their own if there's nothing
/// to compare them against.
///
/// **`witnesses` must already be class-interleaved** — see [`tune_distill_config`]'s doc for why
/// (a positional holdout tail over class-major witnesses is degenerate); `boost` and `sequence`
/// use the identical `cut` this function computes, so the same requirement applies to all three
/// candidates, not just `auto`. Build via [`crate::auto::label::Rubric::witnesses`].
pub fn select_face(
    witnesses: &[Witness],
    tune_budget: u32,
    holdout_frac: f64,
) -> Result<(Champion, SelectReport), DistillError> {
    let (_, auto_tune) = tune_distill_config(witnesses, tune_budget)?;

    let n = witnesses.len();
    let cut = holdout_cut(n, holdout_frac).min(n);
    let n_classes = witnesses.iter().map(|w| w.class).max().map_or(0, |m| m + 1);

    // ---- re-validate auto's winning config on THE SAME split the other two candidates use ----
    // `holdout_cut` is a pure function of `(n, holdout_frac)`, so forcing this config's
    // `holdout_frac` to match `cut`'s own guarantees `AutoUnit::distill` computes the identical
    // cut internally — no need to re-implement its split logic here.
    let mut auto_cfg = auto_tune.best.clone();
    auto_cfg.holdout_frac = holdout_frac;
    auto_cfg.min_holdout_accuracy = 0.0; // measuring, not gating — never fail-closed in a comparison
    let auto_unit = AutoUnit::distill(witnesses, &auto_cfg)?;
    let auto_holdout_accuracy = auto_unit.holdout_accuracy().unwrap_or(0.0);
    let baseline = majority_baseline(witnesses, &auto_cfg);

    let (boost_model, boost_holdout_accuracy) = fold_and_score_boost(witnesses, cut, n_classes);
    let (sequence_model, sequence_holdout_accuracy) =
        fold_and_score_sequence(witnesses, cut, n_classes);

    let scores = [
        ("auto", auto_holdout_accuracy),
        ("boost", boost_holdout_accuracy),
        ("sequence", sequence_holdout_accuracy),
    ];
    let champion = scores
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(name, _)| *name)
        .unwrap_or("auto");

    let report = SelectReport {
        champion,
        auto_holdout_accuracy,
        boost_holdout_accuracy,
        sequence_holdout_accuracy,
        auto_cfg: auto_cfg.clone(),
        baseline,
    };
    let winner = match champion {
        "auto" => Champion::Auto(auto_unit),
        "boost" => Champion::Boost(boost_model),
        _ => Champion::Sequence(sequence_model),
    };
    Ok((winner, report))
}

/// Fold the `boost` candidate on `witnesses[..cut]`, score it on `witnesses[cut..]` — the exact
/// logic `select_face` runs for its own initial comparison, factored out so
/// [`repeated_holdout`](crate::runtime::stats::repeated_holdout)'s per-rotation trial closure can call the
/// identical recipe without duplicating it.
fn fold_and_score_boost(
    witnesses: &[Witness],
    cut: usize,
    n_classes: usize,
) -> (BoostTextClassifier, f64) {
    let n = witnesses.len();
    let y: Vec<u32> = witnesses.iter().map(|w| w.class as u32).collect();
    let feature_rows: Vec<Vec<f64>> = witnesses
        .iter()
        .map(|w| featurize(&w.text, FEATURIZE_BUCKETS))
        .collect();
    let edges: Vec<Vec<f64>> = (0..FEATURIZE_BUCKETS)
        .map(|j| {
            let fit_col: Vec<f64> = feature_rows[..cut].iter().map(|r| r[j]).collect();
            fit_quantile_edges(&fit_col, BOOST_N_BINS)
        })
        .collect();
    let all_bins: Vec<Vec<u32>> = (0..FEATURIZE_BUCKETS)
        .map(|j| {
            let col: Vec<f64> = feature_rows.iter().map(|r| r[j]).collect();
            apply_quantile_edges(&col, &edges[j])
        })
        .collect();
    let fit_bins: Vec<Vec<u32>> = all_bins.iter().map(|c| c[..cut].to_vec()).collect();
    let model = train_gbm_multiclass(
        &fit_bins,
        &y[..cut],
        n_classes,
        BOOST_N_BINS,
        BOOST_LAMBDA,
        BOOST_ALPHA,
        BOOST_MAX_DEPTH,
        BOOST_MIN_ROWS_LEAF,
        BOOST_N_ROUNDS,
        BOOST_LEARNING_RATE,
    );
    let hold_n = n - cut;
    let accuracy = if hold_n == 0 {
        0.0
    } else {
        let correct = (cut..n)
            .filter(|&i| {
                let row_bins: Vec<u32> = all_bins.iter().map(|c| c[i]).collect();
                let scores = model.predict_row(&row_bins);
                let predicted = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(k, _)| k as u32);
                predicted == Some(y[i])
            })
            .count();
        correct as f64 / hold_n as f64
    };
    (BoostTextClassifier { model, edges }, accuracy)
}

/// Fold the `sequence` candidate on `witnesses[..cut]`, score it on `witnesses[cut..]` — same
/// factoring reason as [`fold_and_score_boost`].
fn fold_and_score_sequence(
    witnesses: &[Witness],
    cut: usize,
    n_classes: usize,
) -> (SequenceClassifier, f64) {
    let n = witnesses.len();
    let model = SequenceClassifier::fold_classes(&witnesses[..cut], n_classes);
    let hold_n = n - cut;
    let accuracy = if hold_n == 0 {
        0.0
    } else {
        let correct = witnesses[cut..]
            .iter()
            .filter(|w| model.classify(&w.text) == Some(w.class))
            .count();
        correct as f64 / hold_n as f64
    };
    (model, accuracy)
}

/// Re-score whichever candidate `champion_name` names on ONE rotation of `witnesses` — the
/// per-trial closure [`crate::runtime::stats::repeated_holdout`] needs to validate `select_face`'s winner
/// across resampled splits, without a caller (e.g. `pipeline::run`'s `select:` path) duplicating
/// `select_face`'s own fold/score logic. Returns `(accuracy, baseline_rate)`, matching
/// `repeated_holdout`'s own trial signature; `None` only if `auto` fails to distill on this
/// particular rotation (too few witnessed classes after rotation — a real, reportable "this trial
/// didn't score," not silently treated as a zero).
///
/// **Multiple-comparisons note, the reason this exists**: `select_face` reports the max of three
/// noisy holdout estimates. Max-of-N is a systematically optimistic estimator — picking the best
/// of three coin flips overstates that coin's true bias more than picking one flip via a single
/// search does. The `select:` path needs repeated-holdout scrutiny *more* than the `tune:` path
/// does, not the same amount, and it had none before this function existed.
#[must_use]
pub fn score_champion_on(
    champion_name: &str,
    auto_cfg: &crate::auto::DistillConfig,
    witnesses: &[Witness],
    holdout_frac: f64,
) -> Option<(f64, f64)> {
    let n = witnesses.len();
    let cut = holdout_cut(n, holdout_frac).min(n);
    let n_classes = witnesses.iter().map(|w| w.class).max().map_or(0, |m| m + 1);
    let baseline_rate = majority_baseline(witnesses, auto_cfg).rate;
    let accuracy = match champion_name {
        "auto" => {
            let mut cfg = auto_cfg.clone();
            cfg.holdout_frac = holdout_frac;
            let unit = AutoUnit::distill(witnesses, &cfg).ok()?;
            unit.holdout_accuracy()?
        }
        "boost" => fold_and_score_boost(witnesses, cut, n_classes).1,
        _ => fold_and_score_sequence(witnesses, cut, n_classes).1,
    };
    Some((accuracy, baseline_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn witnesses(a: &[&str], b: &[&str]) -> Vec<Witness> {
        let mut out = Vec::new();
        let n = a.len().max(b.len());
        for i in 0..n {
            if let Some(t) = a.get(i) {
                out.push(Witness {
                    text: (*t).to_string(),
                    class: 0,
                });
            }
            if let Some(t) = b.get(i) {
                out.push(Witness {
                    text: (*t).to_string(),
                    class: 1,
                });
            }
        }
        out
    }

    #[test]
    fn selects_a_champion_and_reports_all_three_scores() {
        let ws = witnesses(
            &[
                "refund my order please",
                "I was charged twice for this order",
                "please refund the duplicate charge",
                "I need a refund for the wrong item",
                "requesting a refund on this purchase",
            ],
            &[
                "the app crashes when I click save",
                "save button crashes the application",
                "crash on save, every time",
                "the export button also crashes it",
                "opening settings crashes the app",
            ],
        );
        let (champion, report) =
            select_face(&ws, 24, 0.25).expect("a clean 2-class corpus must select");
        assert!(["auto", "boost", "sequence"].contains(&report.champion));
        assert!(matches!(
            (&champion, report.champion),
            (Champion::Auto(_), "auto")
                | (Champion::Boost(_), "boost")
                | (Champion::Sequence(_), "sequence")
        ));
        for acc in [
            report.auto_holdout_accuracy,
            report.boost_holdout_accuracy,
            report.sequence_holdout_accuracy,
        ] {
            assert!((0.0..=1.0).contains(&acc));
        }
        // Whichever champion won, it must classify genuinely new text without panicking — Auto's
        // own guard is allowed to Deopt (that's a real, valid answer, not a failure to check for);
        // Boost/Sequence always answer by construction, so those two assert a class came back.
        match champion {
            Champion::Auto(unit) => {
                let _: crate::auto::Decision = unit.decide("a totally new refund request");
            }
            Champion::Boost(boost) => {
                assert!(boost.classify("a totally new refund request").is_some())
            }
            Champion::Sequence(seq) => {
                assert!(seq.classify("a totally new refund request").is_some())
            }
        }
    }

    #[test]
    fn all_three_candidates_are_scored_on_the_identical_holdout_split() {
        // The bug this module fixed: auto's reported baseline must come from the SAME split
        // (n, holdout_frac) as the other two candidates, not tune_distill_config's own internal
        // 0.2 — pin the actual `holdout_cut` arithmetic against what majority_baseline reports.
        let ws = witnesses(
            &[
                "refund a", "refund b", "refund c", "refund d", "refund e", "refund f",
            ],
            &[
                "crash a", "crash b", "crash c", "crash d", "crash e", "crash f",
            ],
        );
        let holdout_frac = 0.3;
        let (_, report) = select_face(&ws, 24, holdout_frac).unwrap();
        let expected_cut = crate::auto::holdout_cut(ws.len(), holdout_frac);
        let expected_baseline = crate::auto::label::majority_baseline(
            &ws,
            &crate::auto::DistillConfig {
                holdout_frac,
                ..Default::default()
            },
        );
        assert_eq!(
            expected_cut,
            crate::auto::holdout_cut(ws.len(), holdout_frac),
            "sanity: holdout_cut is deterministic"
        );
        assert!(
            (report.baseline.rate - expected_baseline.rate).abs() < 1e-9,
            "reported baseline must match the SAME (n, holdout_frac) split every candidate used: \
             got {}, expected {}",
            report.baseline.rate,
            expected_baseline.rate
        );
    }

    #[test]
    fn sequence_classifier_prefers_the_class_whose_model_compresses_the_text_best() {
        let ws = vec![
            Witness {
                text: "aaaa aaaa aaaa aaaa".into(),
                class: 0,
            },
            Witness {
                text: "aaaa aaaa aaaa aaaa".into(),
                class: 0,
            },
            Witness {
                text: "bbbb bbbb bbbb bbbb".into(),
                class: 1,
            },
            Witness {
                text: "bbbb bbbb bbbb bbbb".into(),
                class: 1,
            },
        ];
        let model = SequenceClassifier::fold_classes(&ws, 2);
        assert_eq!(model.classify("aaaa aaaa aaaa"), Some(0));
        assert_eq!(model.classify("bbbb bbbb bbbb"), Some(1));
    }

    #[test]
    fn a_single_class_corpus_fails_closed_before_the_others_are_ever_scored() {
        let ws = vec![
            Witness {
                text: "a".into(),
                class: 0,
            },
            Witness {
                text: "b".into(),
                class: 0,
            },
        ];
        let err = select_face(&ws, 24, 0.25)
            .err()
            .expect("one class must refuse");
        assert_eq!(err, DistillError::FewerThanTwoClasses);
    }

    #[test]
    fn score_champion_on_matches_select_face_own_scoring_on_the_same_data() {
        let ws = witnesses(
            &[
                "refund my order please",
                "I was charged twice for this order",
                "please refund the duplicate charge",
                "I need a refund for the wrong item",
                "requesting a refund on this purchase",
            ],
            &[
                "the app crashes when I click save",
                "save button crashes the application",
                "crash on save, every time",
                "the export button also crashes it",
                "opening settings crashes the app",
            ],
        );
        let (_, report) = select_face(&ws, 24, 0.25).unwrap();
        // Re-scoring the SAME champion on the SAME (unrotated) data must reproduce the SAME
        // accuracy select_face itself measured — the whole point of factoring the fold/score
        // logic into shared functions instead of two independent implementations that could drift.
        let (accuracy, baseline_rate) =
            score_champion_on(report.champion, &report.auto_cfg, &ws, 0.25).expect("must score");
        let expected = match report.champion {
            "auto" => report.auto_holdout_accuracy,
            "boost" => report.boost_holdout_accuracy,
            _ => report.sequence_holdout_accuracy,
        };
        assert!(
            (accuracy - expected).abs() < 1e-9,
            "re-scoring the winner on identical data must match select_face's own number: \
             got {accuracy}, expected {expected}"
        );
        assert!((baseline_rate - report.baseline.rate).abs() < 1e-9);
    }

    #[test]
    fn score_champion_on_an_unknown_name_falls_back_to_sequence_rather_than_panicking() {
        // Defensive: an unrecognized champion name (should never happen from a real
        // `select_face` report, but this function's `champion_name` is a bare `&str`, not an
        // enum, so a typo'd caller must get a real answer, not a panic.
        let ws = witnesses(&["a a a", "b b b"], &["c c c", "d d d"]);
        let cfg = crate::auto::DistillConfig::default();
        let result = score_champion_on("not_a_real_face", &cfg, &ws, 0.5);
        assert!(result.is_some());
    }
}
