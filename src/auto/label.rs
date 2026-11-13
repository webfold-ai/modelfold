//! `auto::label` — the labelling machine: declare a taxonomy, get a **guarded** classifier plus
//! an honest deopt queue.
//!
//! ## Why this is thin on purpose
//!
//! Labelling agent traces — friction patterns, correction types, failure classes, or any other
//! taxonomy a question needs — is not a new mechanism. It is [`AutoUnit`] with a taxonomy on the
//! front: featurize, calibrate the guard, distil one-vs-rest, admit or deopt. This module supplies
//! only what composing those by hand keeps getting wrong, and nothing else:
//!
//! 1. **Class-interleaved witness order.** [`AutoUnit::distill`]'s holdout is a *positional* split
//!    (`witnesses.split_at(cut)`, no shuffle). Build the witness set class-by-class — the obvious
//!    way — and the entire holdout is the last class, so the measured accuracy is meaningless and
//!    `min_holdout_accuracy` gates on noise. [`Rubric::witnesses`] emits round-robin across
//!    classes: deterministic, no RNG, class-balanced tail by construction.
//! 2. **The baseline column.** `distill` reports holdout accuracy and no baseline; `AGENTS.md`
//!    `REG-1` requires quality, speed and baseline on the same held-out data. [`Baseline`] is
//!    majority-class accuracy on the *identical* split (via [`crate::auto::holdout_cut`], the same
//!    function `distill` splits on — not a re-derivation that can drift). A labeller whose
//!    accuracy does not beat its baseline is drag, and this makes that visible instead of
//!    flattering.
//! 3. **The deopt queue as a first-class output.** What the guard refuses is not a failure to hide
//!    — it is the exact work list for the oracle, and feeding those answers back is what
//!    [`crate::auto::ratchet::Ratchet`] closes. [`LabelRun::deopted`] keeps them.
//!
//! ## Why not a regex bank
//!
//! Measured, on this workspace's own corpus: the Python regex labeller at
//! `~/projects/friction.py` produced 1165 events over 175 sessions and left **769 of them
//! `UNCATEGORISED`** — 66%. A regex bank can only recognise the phrasings someone already thought
//! of, and it has no notion of "I am not sure." The guard does: it refuses out-of-distribution
//! text rather than forcing it into the nearest class, so the uncovered 66% arrives as a named
//! queue instead of a silent bucket.
//!
//! ## Bootstrapping
//!
//! [`Rubric::from_labelled`] builds a taxonomy from `(class_name, text)` pairs that already exist
//! — a prior labelling run, a hand-labelled sample, an exported spreadsheet. No exemplars are
//! invented here: a rubric with fabricated seeds would be a `VERF-6` synthetic result wearing a
//! real one's clothes.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use crate::auto::{holdout_cut, AutoUnit, Decision, DistillConfig, DistillError, Witness};
use apeiron::map::hashtrinity::Table;

/// One named class and the seed texts that witness it.
#[derive(Clone, Debug)]
pub struct LabelClass {
    pub name: String,
    pub seeds: Vec<String>,
}

/// A taxonomy: what the classes are called, and what each looks like.
#[derive(Clone, Debug, Default)]
pub struct Rubric {
    pub name: String,
    pub classes: Vec<LabelClass>,
}

/// Majority-class accuracy on the same holdout split the unit was gated on — the baseline column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Baseline {
    /// The class index that occurs most often in the fit portion.
    pub majority_class: usize,
    /// Predicting `majority_class` for every held-out item scores this.
    pub rate: f64,
    /// How many items the holdout contained. `0` means no holdout ran, and `rate` is not a
    /// measurement — do not quote it.
    pub holdout_n: usize,
}

/// The verdict for one text.
#[derive(Clone, Debug, PartialEq)]
pub enum Labelled {
    /// The guard admitted and the distilled unit read a class.
    Class {
        index: usize,
        name: String,
        proba: f64,
    },
    /// The guard tripped — this text is not close enough to anything witnessed. It goes to the
    /// oracle (the real agent/LLM, or a human), never guessed here.
    Deopt,
}

/// A compiled taxonomy: the guarded unit plus the names and the baseline it must beat.
pub struct Labeller {
    unit: AutoUnit,
    class_names: Vec<String>,
    baseline: Baseline,
    rubric_name: String,
}

/// What one labelling pass produced.
#[derive(Clone, Debug, Default)]
pub struct LabelRun {
    /// How many texts were labelled.
    pub n: usize,
    /// Count per class index, aligned with [`Labeller::class_names`].
    pub per_class: Vec<usize>,
    /// A **capped sample** of the texts the guard refused — the oracle's work list. Capped
    /// because a corpus pass can refuse millions and an unbounded `Vec` of them is exactly the
    /// RAM-load this crate avoids elsewhere. Never read `deopted.len()` as the deopt count; read
    /// [`Self::n_deopted_exact`].
    pub deopted: Vec<String>,
    /// How many texts the guard refused, in total — exact regardless of the retention cap. The
    /// cap must never flatter the admit rate, so the rate is computed from this.
    pub n_deopted_exact: usize,
}

impl LabelRun {
    /// The fraction the unit answered without an oracle call. This is the number the ratchet is
    /// supposed to drive up over successive recompiles.
    #[must_use]
    pub fn admit_rate(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        (self.n - self.n_deopted_exact) as f64 / self.n as f64
    }
}

impl Rubric {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Rubric {
            name: name.into(),
            classes: Vec::new(),
        }
    }

    /// Declare a class and its seed texts. Builder form so a taxonomy reads as a list.
    #[must_use]
    pub fn class(mut self, name: impl Into<String>, seeds: &[&str]) -> Self {
        self.classes.push(LabelClass {
            name: name.into(),
            seeds: seeds.iter().map(|s| (*s).to_string()).collect(),
        });
        self
    }

    /// Build a rubric from pairs that are already labelled — a prior run's output, a hand-labelled
    /// sample. Class order follows first appearance, so the same input file always yields the same
    /// class indices.
    #[must_use]
    pub fn from_labelled(name: impl Into<String>, pairs: &[(String, String)]) -> Self {
        let mut order: Vec<String> = Vec::new();
        let mut seen: Table<String, i64> = Table::new();
        let mut by_class: Table<String, Vec<String>> = Table::new();
        for (class, text) in pairs {
            if seen.count(class) == 0 {
                seen.add(class.clone(), 1);
                order.push(class.clone());
            }
            by_class.push(class.clone(), text.clone());
        }
        Rubric {
            name: name.into(),
            classes: order
                .into_iter()
                .map(|c| LabelClass {
                    seeds: by_class.neighbors(&c).to_vec(),
                    name: c,
                })
                .collect(),
        }
    }

    /// The witness set, **round-robin across classes**.
    ///
    /// This ordering is the point of the function. `AutoUnit::distill` holds out a positional
    /// tail, so a class-major order would put one class — and only one — in the holdout. Emitting
    /// `c0[0], c1[0], c2[0], c0[1], …` makes any tail of the sequence approximately class-balanced,
    /// which is what makes the holdout accuracy and the baseline comparable numbers rather than
    /// artefacts of the append order.
    #[must_use]
    pub fn witnesses(&self) -> Vec<Witness> {
        let deepest = self
            .classes
            .iter()
            .map(|c| c.seeds.len())
            .max()
            .unwrap_or(0);
        let mut out = Vec::new();
        for round in 0..deepest {
            for (class, c) in self.classes.iter().enumerate() {
                if let Some(text) = c.seeds.get(round) {
                    out.push(Witness {
                        text: text.clone(),
                        class,
                    });
                }
            }
        }
        out
    }

    #[must_use]
    pub fn class_names(&self) -> Vec<String> {
        self.classes.iter().map(|c| c.name.clone()).collect()
    }

    /// Total seed count across every class.
    #[must_use]
    pub fn n_seeds(&self) -> usize {
        self.classes.iter().map(|c| c.seeds.len()).sum()
    }

    /// Compile the taxonomy into a guarded labeller. Fails closed exactly as
    /// [`AutoUnit::distill`] does — a rubric that cannot clear its own declared floor produces no
    /// labeller at all, rather than a quietly bad one.
    pub fn compile(&self, cfg: &DistillConfig) -> Result<Labeller, DistillError> {
        let witnesses = self.witnesses();
        let baseline = majority_baseline(&witnesses, cfg);
        let unit = AutoUnit::distill(&witnesses, cfg)?;
        Ok(Labeller {
            unit,
            class_names: self.class_names(),
            baseline,
            rubric_name: self.name.clone(),
        })
    }
}

/// Majority-class accuracy on the split [`AutoUnit::distill`] will use, computed the same way it
/// computes it — fit portion decides the majority, holdout portion scores it.
#[must_use]
pub fn majority_baseline(witnesses: &[Witness], cfg: &DistillConfig) -> Baseline {
    if cfg.holdout_frac <= 0.0 || witnesses.len() < 2 {
        return Baseline {
            majority_class: 0,
            rate: 0.0,
            holdout_n: 0,
        };
    }
    let cut = holdout_cut(witnesses.len(), cfg.holdout_frac);
    let (fit, held) = witnesses.split_at(cut);
    let mut counts: Table<usize, i64> = Table::new();
    for w in fit {
        counts.add(w.class, 1);
    }
    // Ties resolve to the lowest class index so the baseline is reproducible.
    let mut best = (0usize, i64::MIN);
    for (class, n) in counts.iter() {
        if *n > best.1 || (*n == best.1 && *class < best.0) {
            best = (*class, *n);
        }
    }
    let correct = held.iter().filter(|w| w.class == best.0).count();
    Baseline {
        majority_class: best.0,
        rate: correct as f64 / held.len() as f64,
        holdout_n: held.len(),
    }
}

impl Labeller {
    /// Label one text. `Deopt` is a real answer, not a failure — it means "ask the oracle."
    #[must_use]
    pub fn label(&self, text: &str) -> Labelled {
        match self.unit.decide(text) {
            Decision::Deopt => Labelled::Deopt,
            Decision::FastPath { class, proba } => Labelled::Class {
                index: class,
                name: self
                    .class_names
                    .get(class)
                    .cloned()
                    .unwrap_or_else(|| format!("class{class}")),
                proba,
            },
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!(
                "AutoUnit::decide never returns Score/Noul; those come from decide_score/decide_noul"
            ),
        }
    }

    /// Label a stream, keeping the deopts. `max_deopts` bounds how many refused texts are
    /// retained — a corpus pass can refuse millions, and an unbounded `Vec` of them is the
    /// RAM-load this crate exists to avoid. The COUNT is always exact
    /// ([`LabelRun::admit_rate`] stays honest); only the retained sample is capped.
    pub fn label_all<'a>(
        &self,
        texts: impl IntoIterator<Item = &'a str>,
        max_deopts: usize,
    ) -> LabelRun {
        let mut run = LabelRun {
            per_class: vec![0; self.class_names.len()],
            ..Default::default()
        };
        let mut deopt_count = 0usize;
        for t in texts {
            run.n += 1;
            match self.label(t) {
                Labelled::Class { index, .. } => {
                    if let Some(c) = run.per_class.get_mut(index) {
                        *c += 1;
                    }
                }
                Labelled::Deopt => {
                    deopt_count += 1;
                    if run.deopted.len() < max_deopts {
                        run.deopted.push(t.to_string());
                    }
                }
            }
        }
        // `admit_rate` reads `deopted.len()`, which the cap would understate. Pad the count back
        // to the truth by recording it separately rather than letting the cap flatter the number.
        run.n_deopted_exact = deopt_count;
        run
    }

    #[must_use]
    pub fn class_names(&self) -> &[String] {
        &self.class_names
    }

    /// The measured holdout accuracy, if a holdout ran. Compare against [`Self::baseline`].
    #[must_use]
    pub fn holdout_accuracy(&self) -> Option<f64> {
        self.unit.holdout_accuracy()
    }

    /// The number the accuracy has to beat to be worth anything.
    #[must_use]
    pub fn baseline(&self) -> Baseline {
        self.baseline
    }

    /// Did this labeller actually beat predicting the majority class? `None` when no holdout ran,
    /// which is not a pass — it is the absence of a measurement.
    #[must_use]
    pub fn beats_baseline(&self) -> Option<bool> {
        self.holdout_accuracy().map(|a| a > self.baseline.rate)
    }

    #[must_use]
    pub fn rubric_name(&self) -> &str {
        &self.rubric_name
    }

    /// The underlying unit — for sealing to an [`crate::auto::artifact::Artifact`] or driving a
    /// [`crate::auto::ratchet::Ratchet`].
    #[must_use]
    pub fn unit(&self) -> &AutoUnit {
        &self.unit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> DistillConfig {
        DistillConfig {
            holdout_frac: 0.25,
            ..Default::default()
        }
    }

    #[test]
    fn witnesses_interleave_classes_so_the_holdout_is_not_one_class() {
        let r = Rubric::new("t")
            .class("a", &["a1", "a2", "a3"])
            .class("b", &["b1", "b2", "b3"]);
        let ws = r.witnesses();
        let classes: Vec<usize> = ws.iter().map(|w| w.class).collect();
        assert_eq!(classes, vec![0, 1, 0, 1, 0, 1]);
        // The tail — which is what distill holds out — contains both classes.
        let tail: Vec<usize> = classes[classes.len() - 2..].to_vec();
        assert!(tail.contains(&0) && tail.contains(&1));
    }

    #[test]
    fn uneven_class_sizes_still_interleave_without_dropping_seeds() {
        let r = Rubric::new("t")
            .class("a", &["a1", "a2", "a3"])
            .class("b", &["b1"]);
        let ws = r.witnesses();
        assert_eq!(ws.len(), 4, "no seed is lost when classes are uneven");
        assert_eq!(
            ws.iter().map(|w| w.class).collect::<Vec<_>>(),
            vec![0, 1, 0, 0]
        );
    }

    #[test]
    fn from_labelled_keeps_first_appearance_class_order() {
        let pairs = vec![
            ("drift".to_string(), "you're right".to_string()),
            ("wall".to_string(), "this is a hard ceiling".to_string()),
            ("drift".to_string(), "I was wrong".to_string()),
        ];
        let r = Rubric::from_labelled("friction", &pairs);
        assert_eq!(r.class_names(), vec!["drift", "wall"]);
        assert_eq!(r.classes[0].seeds.len(), 2);
        assert_eq!(r.n_seeds(), 3);
    }

    #[test]
    fn a_single_class_rubric_refuses_to_compile() {
        let r = Rubric::new("t").class("only", &["x", "y", "z", "w"]);
        assert_eq!(
            r.compile(&cfg()).err(),
            Some(DistillError::FewerThanTwoClasses)
        );
    }

    #[test]
    fn baseline_is_measured_on_the_same_split_distill_uses() {
        // 8 witnesses, holdout_frac 0.25 -> cut 6, holdout = last 2.
        let r = Rubric::new("t")
            .class("a", &["a1", "a2", "a3", "a4"])
            .class("b", &["b1", "b2", "b3", "b4"]);
        let ws = r.witnesses();
        let b = majority_baseline(&ws, &cfg());
        assert_eq!(b.holdout_n, 2);
        // Interleaved, so the fit portion is 3 of each; the tie resolves to the lowest index and
        // the balanced holdout scores exactly one of two.
        assert_eq!(b.majority_class, 0);
        assert!((b.rate - 0.5).abs() < 1e-9);
    }

    #[test]
    fn no_holdout_means_no_baseline_measurement_not_a_zero_that_looks_like_one() {
        let ws = Rubric::new("t")
            .class("a", &["a1", "a2"])
            .class("b", &["b1", "b2"])
            .witnesses();
        let b = majority_baseline(&ws, &DistillConfig::default()); // holdout_frac 0.0
        assert_eq!(b.holdout_n, 0, "0 is the signal that nothing was measured");
    }

    #[test]
    fn the_guard_deopts_text_unlike_anything_witnessed() {
        let r = Rubric::new("friction")
            .class(
                "drift",
                &[
                    "you're right I was wrong about that",
                    "you are right I got it wrong",
                    "fair point I was wrong there",
                    "I was wrong you're right",
                ],
            )
            .class(
                "wall",
                &[
                    "this is a hard ceiling we cannot pass",
                    "that is a hard ceiling here",
                    "we hit a hard ceiling on this",
                    "a hard ceiling blocks this",
                ],
            );
        let lab = r.compile(&cfg()).expect("two classes, enough seeds");
        // Far out of distribution — the guard must refuse rather than force a class.
        assert_eq!(
            lab.label("zx qq vv unrelated tokens nothing like the witnesses"),
            Labelled::Deopt
        );
    }

    #[test]
    fn label_all_counts_every_deopt_even_when_the_sample_is_capped() {
        let r = Rubric::new("t")
            .class(
                "a",
                &["alpha alpha", "alpha beta", "alpha gamma", "alpha rho"],
            )
            .class("b", &["beta beta", "beta gamma", "beta rho", "beta zeta"]);
        let lab = r.compile(&cfg()).unwrap();
        let odd = ["qqq www eee", "rrr ttt yyy", "uuu iii ooo", "ppp aaa sss"];
        let run = lab.label_all(odd.iter().copied(), 1);
        assert_eq!(run.n, 4);
        assert!(run.deopted.len() <= 1, "the retained sample is capped");
        assert_eq!(
            run.n_deopted_exact + run.per_class.iter().sum::<usize>(),
            4,
            "counts still add up to everything seen"
        );
    }
}
