//! commit_classifier — "use auto on the traces": classify ~12 months of real commit messages
//! across the org's repos into feature/bugfix/chore, using `modelfold::auto`'s own distillation
//! pipeline (the real "Auto: The AGI Compiler" restanding already in this crate) instead of a
//! hand-rolled prefix-matcher. 50 real commit subjects, hand-read and labeled below, train a
//! guard-gated GBM classifier that then runs over the full corpus — the guard means a commit
//! message unlike anything in the witness set gets `Decision::Deopt` (honestly unclassified),
//! never a guessed label.
//!
//! Classes: 0 = feature, 1 = bugfix, 2 = chore/maintenance (deps, docs, refactor, release, CI
//! plumbing, merge/CLA-bot boilerplate). This mirrors Auto's own flagship 3-class ticket-triage
//! shape (billing/bug/feature), just relabeled for commit messages.
//!
//! Input: `commit_log_12mo.tsv` (repo, sha, author_email, author_name, date, insertions,
//! deletions, files_changed, subject) — pulled from the live `git log --shallow-since` batch run
//! against all real org repos this session, path passed as argv[1].
//!
//! Run: `cargo run --manifest-path modelfold/Cargo.toml --example commit_classifier --features native -- /path/to/commit_log_12mo.tsv`

use modelfold::auto::{AutoUnit, Decision, DistillConfig, Witness};
use std::collections::HashMap;
use std::env;
use std::fs;

const FEATURE: usize = 0;
const BUGFIX: usize = 1;
const CHORE: usize = 2;

/// 50 real commit subjects sampled from the live corpus, hand-read and labeled — the witness set
/// Auto's own distillation trains from. Not synthetic examples.
fn witness_set() -> Vec<Witness> {
    let raw: &[(&str, usize)] = &[
        ("feat(prm): flatten create form and add edit page for License Deals", FEATURE),
        ("modelfold: one solver surface — consolidate 5 SPD solvers onto foldtrain (cholesky/chol_solve/solve_spd)", CHORE),
        ("fix(): availability api path (#526)", BUGFIX),
        ("Add standards required license sections (based on script licence checks)", FEATURE),
        ("prettification", CHORE),
        ("refactor(enterprise): migrate Notice to Alert", CHORE),
        ("feat: track active filters in directory", FEATURE),
        ("fix(ui): show variant duplicate-name error inline inside add-variant dialog (#1793) (#1799)", BUGFIX),
        ("Add tooltip to autocomplete fields for complete label visibility", FEATURE),
        ("add sft data preprocessing script (#494)", FEATURE),
        ("Merge pull request #4537 from KelvinTegelaar/dev", CHORE),
        ("Feature/fix docker compose dev build (#595)", BUGFIX),
        ("fix running average min samples calc (backward comparison) (#219)", BUGFIX),
        ("Remove NEXT_PUBLIC Envs (#517)", CHORE),
        ("release: v2.4.4", CHORE),
        ("Remove ingress-nginx for Local SaaS (#1231)", CHORE),
        ("fix(non-interactive-env): use export for env vars to apply to all chained commands", BUGFIX),
        ("Implement GCS Checkpoint (#463)", FEATURE),
        ("add missing schema components", FEATURE),
        ("add data shuffling to train example (#366)", FEATURE),
        ("chore(deps): update dependency pyroscope to v1.16.0 (#856)", CHORE),
        ("catalog stuff", CHORE),
        ("cicd auto build tests", CHORE),
        ("Render the Web primitive itself, not a density field", FEATURE),
        ("docs: add comprehensive local LLM setup guide", CHORE),
        ("sync", CHORE),
        ("removes failed harlem shake and updates report generation", BUGFIX),
        ("chore: changes by sisyphus-dev-ai", CHORE),
        ("fix(test): stabilize CF multi-select edit specs — poll the eventually-consistent query index (#2549)", BUGFIX),
        ("refactor(partnerships): migrate agencies, tiers routes to makeCrudRoute", CHORE),
        ("feat(agents): add agent override configuration support", FEATURE),
        ("release: v0.4.6", CHORE),
        ("pass scratch dir env var in (#430)", CHORE),
        ("Fix: Change to use refactored ExecGetRecoveryKey function to get key instead Fixes [Bug]: Retrieving FileVault key results in an error Fixes #4880", BUGFIX),
        ("tweak ca policy template page", CHORE),
        ("STATE: 343 -> 333 lines, detail to the archive, every conclusion and citation kept", CHORE),
        ("Updates", CHORE),
        ("customers: migrate knex→Kysely (v7)", CHORE),
        ("autofold: dual-engine consensus — 94.5% certain accuracy", FEATURE),
        ("Add README social preview card", CHORE),
        ("@atripathy86 has signed the CLA in code-yeongyu/oh-my-opencode#550", CHORE),
        ("fix: revise feature request template for clarity", CHORE),
        ("docs: add Korean README translation (#546)", CHORE),
        ("Device heartbeat", FEATURE),
        ("Update getOrm method", CHORE),
        ("Fix Registration job for OSS/SaaS (#955)", BUGFIX),
        ("[Gamma-2] feat: implement corpus-level CDTA synthesis (arXiv:2601.05265)", FEATURE),
        ("fix; docs fixes", BUGFIX),
        ("fix(i18n): sort attachment locale keys alphabetically", BUGFIX),
    ];
    raw.iter()
        .map(|(text, class)| Witness {
            text: text.to_string(),
            class: *class,
        })
        .collect()
}

fn class_name(c: usize) -> &'static str {
    match c {
        FEATURE => "feature",
        BUGFIX => "bugfix",
        CHORE => "chore",
        _ => "?",
    }
}

fn main() {
    let path = env::args()
        .nth(1)
        .expect("usage: commit_classifier <commit_log_12mo.tsv>");
    let raw = fs::read_to_string(&path).expect("read commit log");

    let witnesses = witness_set();
    let cfg = DistillConfig {
        holdout_frac: 0.2,
        min_holdout_accuracy: 0.4,
        ..Default::default()
    };
    let unit = AutoUnit::distill(&witnesses, &cfg).expect(
        "distillation failed the holdout floor — the witness set doesn't generalize at 0.4; \
         widen it rather than lowering the floor to make this pass",
    );
    println!(
        "distilled: {} witnesses, {} classes, holdout accuracy = {:?}",
        witnesses.len(),
        unit.n_classes(),
        unit.holdout_accuracy()
    );

    let mut counts: HashMap<usize, u64> = HashMap::new();
    let mut deopt_count: u64 = 0;
    let mut per_repo_bugfix: HashMap<String, u64> = HashMap::new();
    let mut per_repo_total: HashMap<String, u64> = HashMap::new();
    let mut total = 0u64;

    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 9 {
            continue;
        }
        let repo = cols[0];
        let subject = cols[8];
        if subject.is_empty() {
            continue;
        }
        total += 1;
        *per_repo_total.entry(repo.to_string()).or_insert(0) += 1;
        match unit.decide(subject) {
            Decision::Deopt => deopt_count += 1,
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
            Decision::FastPath { class, .. } => {
                *counts.entry(class).or_insert(0) += 1;
                if class == BUGFIX {
                    *per_repo_bugfix.entry(repo.to_string()).or_insert(0) += 1;
                }
            }
        }
    }

    println!("\n== classified {total} real commits ==");
    for c in [FEATURE, BUGFIX, CHORE] {
        let n = counts.get(&c).copied().unwrap_or(0);
        let pct = n as f64 / total as f64 * 100.0;
        println!("  {:8}: {n:6} ({pct:5.1}%)", class_name(c));
    }
    println!(
        "  deopt (guard didn't recognize): {deopt_count:6} ({:5.1}%)",
        deopt_count as f64 / total as f64 * 100.0
    );

    println!("\n== highest bugfix-share repos (min 20 commits) ==");
    let mut ranked: Vec<(&String, f64, u64, u64)> = per_repo_total
        .iter()
        .filter(|(_, &t)| t >= 20)
        .map(|(repo, &t)| {
            let bf = per_repo_bugfix.get(repo).copied().unwrap_or(0);
            (repo, bf as f64 / t as f64, bf, t)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (repo, share, bf, t) in ranked.iter().take(15) {
        println!("  {repo:45} {bf:4}/{t:4} bugfix ({:5.1}%)", share * 100.0);
    }
}
