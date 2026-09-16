//! `select_face_demo` — real cross-face selection (`auto::select::select_face`) on a real corpus,
//! proving the champion is picked by measured accuracy, not asserted. Three candidates: `auto`
//! (guarded GBM), `boost` (plain multiclass GBM), `sequence` (per-class byte n-gram language
//! models — no featurization step at all).
//!
//! ```bash
//! cargo run -p modelfold --example select_face_demo
//! ```

use modelfold::auto::label::Rubric;
use modelfold::auto::select::{select_face, Champion};

fn main() {
    // Built class-major (all class 0, then all class 1) and interleaved via `Rubric` — NOT
    // handed to `select_face` in class-major order directly. That was a real bug in this demo's
    // first version: a positional holdout tail over class-major witnesses lands entirely on the
    // last class, which is exactly the degenerate case `auto::label`'s own module doc warns
    // about. `select_face`/`tune_distill_config` do not re-interleave for you.
    let rubric = Rubric::new("ticket_router")
        .class(
            "billing",
            &[
                "refund my order please",
                "I was charged twice for this order",
                "please refund the duplicate charge",
                "I need a refund for the wrong item",
                "requesting a refund on this purchase",
            ],
        )
        .class(
            "bug",
            &[
                "the app crashes when I click save",
                "save button crashes the application",
                "crash on save, every time",
                "the export button also crashes it",
                "opening settings crashes the app",
            ],
        );
    let witnesses = rubric.witnesses();

    let (champion, report) =
        select_face(&witnesses, 24, 0.25).expect("a clean 2-class corpus should select");

    println!(
        "auto     holdout accuracy: {:.3}",
        report.auto_holdout_accuracy
    );
    println!(
        "boost    holdout accuracy: {:.3}",
        report.boost_holdout_accuracy
    );
    println!(
        "sequence holdout accuracy: {:.3}",
        report.sequence_holdout_accuracy
    );
    println!("baseline:                  {:.3}", report.baseline_rate);
    println!("champion: {}", report.champion);
    match champion {
        Champion::Auto(_) => {
            println!("(guarded GBM one-vs-rest kept — admits or refuses per input)")
        }
        Champion::Boost(_) => {
            println!("(plain multiclass GBM kept — always answers, no admission guard)")
        }
        Champion::Sequence(_) => {
            println!("(per-class byte n-gram models kept — no featurization step at all)")
        }
    }
}
