//! `cast::skill` — the canonical bench output: the standard `Skill`/`SkillSet` row
//! (persistence / seasonal-naive / climatology / model MAE + vs-persistence + win-rate +
//! the three-faces diagnostics) and the ASCII table formatter. The 20+ `println!("| model | MAE | ...")`
//! blocks across the examples become one call.

#![forbid(unsafe_code)]

use crate::cast::entropy::Face;

/// One bench row: a model's MAE vs persistence over `n` cells.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Skill {
    /// Mean absolute error.
    pub mae: f64,
    /// Number of cells scored.
    pub n: usize,
    /// `100 * (1 - mae / persistence_mae)` — positive ⇒ better than persistence.
    pub vs_persistence: f64,
    /// `%` of cells where this prediction beat persistence.
    pub win_rate: f64,
}

/// The full bench skill-set: the standard four-way table + the three-faces diagnostics.
#[derive(Clone, Debug)]
pub struct SkillSet {
    /// The persistence baseline (vs_persistence = 0 by definition).
    pub persistence: Skill,
    /// Seasonal-naive: this cycle's value at the same phase.
    pub seasonal_naive: Skill,
    /// The climatology (the series mean).
    pub climatology: Skill,
    /// The throne alone — climatology + seasonal, no residual fold.
    pub throne: Skill,
    /// The full three faces — throne + residual fold + NB gate.
    pub three_faces: Skill,
    /// The decomposition's variance-explained R² (the Seasonal-face signal).
    pub window_seasonal_r2: f64,
    /// The NB spike in robust-σ units (the Break-face signal).
    pub break_surprise_sigma: f64,
    /// The classifier verdict — which face dominates this series.
    pub dominant_face: Face,
}

impl Default for SkillSet {
    fn default() -> Self {
        Self {
            persistence: Skill::default(),
            seasonal_naive: Skill::default(),
            climatology: Skill::default(),
            throne: Skill::default(),
            three_faces: Skill::default(),
            window_seasonal_r2: 0.0,
            break_surprise_sigma: 0.0,
            dominant_face: Face::Seasonal,
        }
    }
}

/// Score one predictor against persistence: MAE + vs_persistence% + win-rate% over
/// (prediction, truth, persistence-error) triples, zipped by index. `preds` holds the model's
/// forecasts, `truths` the actuals, and `persistences` the persistence baseline's per-cell
/// absolute error (`|persistence_forecast − truth|` — the caller already computes it when
/// benching, so it is not recomputed here). All three must be equal length.
/// Empty input ⇒ [`Skill::default`].
pub fn skill_score(preds: &[f64], truths: &[f64], persistences: &[f64]) -> Skill {
    assert_eq!(preds.len(), truths.len(), "preds/truths length mismatch");
    assert_eq!(
        preds.len(),
        persistences.len(),
        "preds/persistences length mismatch"
    );
    let n = preds.len();
    if n == 0 {
        return Skill::default();
    }
    let mut acc = 0.0_f64;
    let mut acc_p = 0.0_f64;
    let mut wins = 0usize;
    for i in 0..n {
        let err = (preds[i] - truths[i]).abs();
        let err_p = persistences[i].abs();
        if err < err_p {
            wins += 1;
        }
        acc += err;
        acc_p += err_p;
    }
    let d = n as f64;
    let mae = acc / d;
    let persistence_mae = acc_p / d;
    Skill {
        mae,
        n,
        vs_persistence: 100.0 * (1.0 - mae / persistence_mae.max(1e-12)),
        win_rate: 100.0 * wins as f64 / d,
    }
}

/// The standard ASCII four-way bench table.
///
/// Format (exact): header line `| model | MAE | vs persistence |`, separator `|---|---|---|`,
/// then one row per scored (label, skill) — rows with `n == 0` are skipped — with
/// `| {label} | {mae:.4} | {vs:+.1}% |`, then
/// `| win rate (three-faces vs persistence) | {wr:.1}% |`. Each line ends with `\n`.
pub fn ascii_table(set: &SkillSet) -> String {
    let mut s = String::from("| model | MAE | vs persistence |\n|---|---|---|\n");
    let rows: [(&str, Skill); 5] = [
        ("persistence", set.persistence),
        ("seasonal-naive", set.seasonal_naive),
        ("climatology", set.climatology),
        ("throne", set.throne),
        ("three-faces", set.three_faces),
    ];
    for (label, skill) in rows {
        if skill.n == 0 {
            continue;
        }
        s.push_str(&format!(
            "| {label} | {:.4} | {:+.1}% |\n",
            skill.mae, skill.vs_persistence
        ));
    }
    s.push_str(&format!(
        "| win rate (three-faces vs persistence) | {:.1}% |\n",
        set.three_faces.win_rate
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (1) `preds == truths` ⇒ zero MAE; vs_persistence follows from the persistence column.
    #[test]
    fn perfect_prediction_has_zero_mae() {
        let truths = [1.0, 2.0, 3.0, 4.0];
        let persistences = [2.0, 4.0, 6.0, 8.0]; // persistence per-cell errors; mean = 5.0
        let s = skill_score(&truths, &truths, &persistences);
        assert_eq!(s.mae, 0.0);
        assert_eq!(s.n, 4);
        assert_eq!(s.vs_persistence, 100.0);
        assert_eq!(s.win_rate, 100.0);
    }

    /// (2) The single-cell contract: pred 2 vs truth 1 vs persistence 5.
    #[test]
    fn single_cell_contract() {
        let s = skill_score(&[2.0], &[1.0], &[5.0]);
        assert_eq!(s.mae, 1.0);
        assert_eq!(s.vs_persistence, 80.0); // persistence err = 5, 100*(1 - 1/5)
        assert_eq!(s.win_rate, 100.0); // model err |2-1| = 1 < persistence err 5
        assert_eq!(s.n, 1);
    }

    /// (3) Exact string match: header + separator + rows + win-rate line.
    #[test]
    #[allow(clippy::field_reassign_with_default)] // builds the config field by field, as the test documents it
    fn ascii_table_exact_format() {
        let mut set = SkillSet::default();
        set.seasonal_naive = Skill {
            mae: 0.25,
            n: 10,
            vs_persistence: 50.0,
            win_rate: 70.0,
        };
        set.three_faces = Skill {
            mae: 0.1,
            n: 10,
            vs_persistence: 80.0,
            win_rate: 90.0,
        };
        let expected = "| model | MAE | vs persistence |\n\
                        |---|---|---|\n\
                        | seasonal-naive | 0.2500 | +50.0% |\n\
                        | three-faces | 0.1000 | +80.0% |\n\
                        | win rate (three-faces vs persistence) | 90.0% |\n";
        assert_eq!(ascii_table(&set), expected);
    }

    /// (4) `SkillSet::default()` is all zeros.
    #[test]
    fn default_skill_set_is_zeroed() {
        let set = SkillSet::default();
        assert_eq!(set.persistence.mae, 0.0);
        assert_eq!(set.seasonal_naive.mae, 0.0);
        assert_eq!(set.climatology.mae, 0.0);
        assert_eq!(set.throne.mae, 0.0);
        assert_eq!(set.three_faces.mae, 0.0);
        assert_eq!(set.window_seasonal_r2, 0.0);
        assert_eq!(set.break_surprise_sigma, 0.0);
    }
}
