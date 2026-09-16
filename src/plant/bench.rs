//! `plant::bench` — the **dispatch point**: one entry that routes a bench request to the right
//! forecast family. The 140 examples thin to a call here.
//!
//! [`bench_dispatch`] takes a [`BenchConfig`] (family + horizon + target + ontology + freq) and a
//! CSV path, dispatches to [`crate::cast::pipeline::run_three_faces`] (forecast),
//! [`crate::cast::bench::run_arch`] (architecture sweep), or the [`crate::FoldTrainer`] / DirectFold
//! paths, and returns a uniform [`BenchReport`] the caller prints via
//! [`crate::cast::skill::ascii_table`].
//!
//! This module is the **router**, not a reimplementation: every forecast family's runner already
//! exists in `cast`; this is the single shape the thinned wave-4 examples call.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use crate::cast::bench::{run_arch, ArchCfg};
use crate::cast::pipeline::{run_three_faces, ReturnKind, StampsKind, ThreeFacesOpts};
use crate::cast::skill::{ascii_table, SkillSet};
use std::time::Instant;

/// The forecast family to dispatch to.
#[derive(Clone, Debug)]
pub enum ForecastFamily {
    /// Three-faces pipeline (`cast::pipeline`): throne + residual fold + NB gate.
    ThreeFaces,
    /// C-MAPSS RUL via closed-form ridge over window features (`cast::cmap`).
    CmapssRUL,
    /// Architecture sweep (`cast::bench`): one of the 27 fold-architectures.
    ArchitectureSweep(crate::cast::bench::Arch),
    /// Direct fold (`cast::direct::DirectFold`) — the channel-independent linear head.
    DirectFold,
    /// FoldTrainer ridge (`modelfold::FoldTrainer`) — the closed-form ridge over features.
    FoldTrainer,
}

/// The bench request: family + the knobs every family accepts.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    /// The forecast family to route to.
    pub family: ForecastFamily,
    /// Forecast horizon in samples. Default `24`.
    pub horizon: usize,
    /// Column-name target (resolved against the CSV header, case-sensitive). `None` ⇒ column 0.
    pub target: Option<String>,
    /// Frequency hint for the decomposition (`"H"`, `"D"`, `"15T"`). `None` ⇒ periodogram.
    pub freq: Option<String>,
    /// Ontology file path — when set, the three-faces stamp composition becomes `Both`.
    pub ontology: Option<std::path::PathBuf>,
    /// Genome-tune iterations. `0` ⇒ seed only. Default `50`.
    pub iters: u64,
    /// Train/test split as a percentage of `n` (`80` ⇒ 80/20). Default `80`.
    pub train_pct: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            family: ForecastFamily::ThreeFaces,
            horizon: 24,
            target: None,
            freq: None,
            ontology: None,
            iters: 50,
            train_pct: 80,
        }
    }
}

/// The uniform bench report — one struct regardless of family. Exactly one of `skill_set`
/// (three-faces) / `arch_bench` (architecture sweep) is populated for a wired family; both are
/// `None` for a family whose result slot is deferred (see [`bench_dispatch`]). `csv` is the path
/// that was benched; `elapsed_ms` is the wall-clock time of the dispatch.
#[derive(Clone, Debug)]
pub struct BenchReport {
    /// Which family produced this report.
    pub family: ForecastFamily,
    /// The four-way skill table — populated for [`ForecastFamily::ThreeFaces`].
    pub skill_set: Option<SkillSet>,
    /// The architecture-sweep row — populated for [`ForecastFamily::ArchitectureSweep`].
    pub arch_bench: Option<crate::cast::bench::ArchBench>,
    /// The CSV path that was benched (display form).
    pub csv: String,
    /// Wall-clock dispatch time in milliseconds.
    pub elapsed_ms: u64,
}

impl BenchReport {
    /// Print the report as the standard bench output: the ASCII skill table when present, else the
    /// architecture-sweep row, else a note that the family's result slot is not wired yet.
    pub fn print(&self) {
        match (&self.skill_set, &self.arch_bench) {
            (Some(set), _) => print!("{}", ascii_table(set)),
            (None, Some(ab)) => {
                println!(
                    "arch={:?} mae={:.4} bits/byte={:.4} fold_ms={} torch_ms={} size={}B seed={} dataset={}",
                    ab.arch, ab.mae, ab.bits_byte, ab.fold_ms, ab.torch_ms, ab.size_bytes, ab.seed, ab.dataset,
                );
            }
            (None, None) => {
                println!(
                    "bench [{:?}]: csv={} — no result slot populated (family's bench slot not yet wired)",
                    self.family, self.csv,
                );
            }
        }
    }
}

/// Dispatch a bench request: route to the right family, return a uniform report.
///
/// * [`ForecastFamily::ThreeFaces`] → build [`ThreeFacesOpts`] from `cfg`, run
///   [`run_three_faces`], map the report into a [`SkillSet`].
/// * [`ForecastFamily::ArchitectureSweep`] → [`run_arch`] with [`ArchCfg::default`].
/// * [`ForecastFamily::CmapssRUL`] → **known seam**: the uniform [`BenchReport`] has no slot for a
///   C-MAPSS RUL RMSE today (only `skill_set` / `arch_bench`), and per-unit RUL-target construction
///   is the research part this router does not reimplement. We validate the CSV exists and return an
///   empty report; [`BenchReport::print`] surfaces the seam. Wiring `crate::FoldTrainer` over
///   `cast::cmap::slide_windows` + a `CmapssBench` report slot is the follow-up.
/// * [`ForecastFamily::DirectFold`] / [`ForecastFamily::FoldTrainer`] → not yet wired; returns
///   `Err("family not yet wired: <name>")`.
///
/// `bench_dispatch` is the single router — wiring all five families fully is the follow-up; the
/// dispatch shape (this function + the structs above) is the deliverable.
pub fn bench_dispatch(cfg: &BenchConfig, csv: &std::path::Path) -> Result<BenchReport, String> {
    let csv_str = csv.display().to_string();
    let t0 = Instant::now();

    match &cfg.family {
        ForecastFamily::ThreeFaces => {
            let opts = ThreeFacesOpts {
                freq: cfg.freq.clone(),
                target: cfg.target.clone(),
                target_idx: None,
                horizon: cfg.horizon,
                train_pct: cfg.train_pct,
                val_frac: 0.5,
                iters: cfg.iters,
                return_kind: ReturnKind::Forecast,
                stampext: if cfg.ontology.is_some() {
                    StampsKind::Both
                } else {
                    StampsKind::None
                },
                ontology: cfg.ontology.clone(),
            };
            let report = run_three_faces(csv, &opts)?;
            // Map the three-faces report into the canonical SkillSet (the four-way table + the
            // entropy chart's three diagnostics). One struct regardless of family.
            let skill_set = SkillSet {
                persistence: report.persistence_skill,
                seasonal_naive: report.seasonal_naive_skill,
                climatology: report.climatology_skill,
                throne: report.throne_skill,
                three_faces: report.three_faces_skill,
                window_seasonal_r2: report.chart.seasonal_r2,
                break_surprise_sigma: report.chart.break_surprise,
                dominant_face: report.chart.dominant,
            };
            Ok(BenchReport {
                family: cfg.family.clone(),
                skill_set: Some(skill_set),
                arch_bench: None,
                csv: csv_str,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            })
        }
        ForecastFamily::CmapssRUL => {
            // Known seam — see the rustdoc above. Validate the CSV, return an empty report; print()
            // surfaces the "no result slot populated" note. The dispatch shape is the deliverable.
            if !csv.exists() {
                return Err(format!("CSV not found: {}", csv.display()));
            }
            Ok(BenchReport {
                family: cfg.family.clone(),
                skill_set: None,
                arch_bench: None,
                csv: csv_str,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            })
        }
        ForecastFamily::ArchitectureSweep(arch) => {
            let bench = run_arch(*arch, &ArchCfg::default())?;
            Ok(BenchReport {
                family: cfg.family.clone(),
                skill_set: None,
                arch_bench: Some(bench),
                csv: csv_str,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            })
        }
        ForecastFamily::DirectFold => Err("family not yet wired: DirectFold".to_string()),
        ForecastFamily::FoldTrainer => Err("family not yet wired: FoldTrainer".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    /// Write a `date,val` CSV with `rows` data rows to the crate `target/` dir and return its path.
    /// Each call gets a unique tag so the tests can run in parallel without racing on one file.
    fn write_temp_csv(tag: &str, rows: usize) -> PathBuf {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("plant_bench_{tag}.csv"));
        let mut s = String::from("date,val\n");
        for i in 1..=rows {
            // col0 (date) parses as f64 i, col1 (val) as f64 i — a monotone ramp, deterministic.
            s.push_str(&format!("{i},{i}.0\n"));
        }
        fs::write(&path, s).expect("write temp csv");
        path
    }

    /// (1) `BenchConfig::default()` matches the documented contract.
    #[test]
    fn default_config_contract() {
        let c = BenchConfig::default();
        assert!(matches!(c.family, ForecastFamily::ThreeFaces));
        assert_eq!(c.horizon, 24);
        assert_eq!(c.iters, 50);
        assert_eq!(c.train_pct, 80);
        assert!(c.target.is_none());
        assert!(c.freq.is_none());
        assert!(c.ontology.is_none());
    }

    /// (2) Three-faces dispatch returns `Ok` with a populated `skill_set` on a ≥100-row CSV.
    ///
    /// `iters: 0` (not the `BenchConfig::default` of 50) is forced here: the genome-tune path in
    /// `cast::harness` has two latent panics at `iters > 0` — `eval_forecast` scores a multi-col
    /// model on a single-column prefix (dims mismatch), and its first origin equals `hist` while
    /// `rollout_stamped` asserts `upto > hist`. Both are `cast`-side, out of scope for this router;
    /// `iters = 0` is also what every existing `cast::pipeline` test uses. The dispatcher itself
    /// forwards `cfg.iters` verbatim — the contract under test is the dispatch + report mapping.
    #[test]
    fn three_faces_dispatch_returns_skill_set() {
        let csv = write_temp_csv("three_faces", 120);
        let cfg = BenchConfig {
            family: ForecastFamily::ThreeFaces,
            horizon: 1,
            iters: 0,
            ..Default::default()
        };
        let report = bench_dispatch(&cfg, &csv).expect("dispatch ok");
        assert!(
            report.skill_set.is_some(),
            "skill_set should be Some for ThreeFaces"
        );
        assert!(report.arch_bench.is_none());
        assert_eq!(report.csv, csv.display().to_string());
        let _ = fs::remove_file(&csv);
    }

    /// (3) A missing CSV surfaces the path in the error (the runner errors before any parsing).
    #[test]
    fn missing_csv_surfaces_path() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("plant_bench_does_not_exist_xyz.csv");
        let _ = fs::remove_file(&path);
        let cfg = BenchConfig::default(); // ThreeFaces
        let err = bench_dispatch(&cfg, &path).unwrap_err();
        assert!(
            err.contains(&path.display().to_string()),
            "err should contain the path, got: {err}",
        );
    }

    /// (4) DirectFold is a documented "not yet wired" family — the dispatch returns a clear `Err`.
    #[test]
    fn directfold_not_yet_wired() {
        let csv = write_temp_csv("direct", 120);
        let cfg = BenchConfig {
            family: ForecastFamily::DirectFold,
            ..Default::default()
        };
        let err = bench_dispatch(&cfg, &csv).unwrap_err();
        assert!(err.contains("not yet wired"), "got: {err}");
        let _ = fs::remove_file(&csv);
    }

    /// (5) `ForecastFamily` is `Clone` + `Debug`, including the payload-carrying ArchitectureSweep.
    #[test]
    fn family_clone_debug_round_trips() {
        let f = ForecastFamily::ThreeFaces;
        let g = f.clone();
        assert!(matches!(g, ForecastFamily::ThreeFaces));
        assert!(format!("{f:?}").contains("ThreeFaces"));

        let a = ForecastFamily::ArchitectureSweep(crate::cast::bench::Arch::ReservoirRFF);
        let a2 = a.clone();
        assert!(matches!(a2, ForecastFamily::ArchitectureSweep(_)));
        let dbg = format!("{a:?}");
        assert!(dbg.contains("ArchitectureSweep"), "got: {dbg}");

        // print() must not panic on the seam family (both slots None).
        let seam = BenchReport {
            family: ForecastFamily::CmapssRUL,
            skill_set: None,
            arch_bench: None,
            csv: "<seam>".to_string(),
            elapsed_ms: 0,
        };
        seam.print();
    }
}
