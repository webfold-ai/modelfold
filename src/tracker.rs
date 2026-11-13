//! `tracker` — the sovereign experiment-tracking surface: the **wandb/MLflow subsumption**, migrated
//! from `twn-group/peregrine-unsloth/gguf-compare/src/{tracker,monitor,gpu}.rs` into modelfold.
//!
//! A RUN is a local directory (sovereign: no SaaS, no login, no network, no telemetry):
//!   - `config.tsv`    — hyperparameters (key \t value)
//!   - `metrics.jsonl` — one flat JSON record per logged step (the metric time series)
//!   - `checkpoints/`  — manifested checkpoints with lineage (handled by the trainer, not here)
//!   - `report.html`   — charts + summary, generated at run-end (the wandb "report")
//!
//! This covers wandb's run/metric/report core; live visibility is `tail metrics.jsonl` or a stream to
//! OpenObserve. Beside [`Run`] (the tracking core) this module carries the **resource telemetry**
//! ([`Monitor`], `/proc`-based, zero deps) and **GPU telemetry** ([`gpu_stats`], an `nvidia-smi`
//! shell-out), unified by [`telemetry`] into the one record the trainer logs per step. No serde —
//! metrics are a flat numeric record written by hand; no `std::collections` (everything is a `Vec`).
//!
//! [`telemetry`] is the fixed-key, single-GPU, always-log-this-array form. [`telemetry_resolved`] /
//! [`snapshot`] / [`MetricNamespace`] are the same `/proc`+`nvidia-smi` reads for a caller that wants
//! every GPU and wants raw hardware names remapped through an ontology/evolution-derived namespace
//! before they hit the experiment store — folded in here rather than left as the separate,
//! independently-reimplemented `telemetry` module it used to be, since both read the identical
//! `/proc` counters.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::time::Instant;

// ───────────────────────── Run — the tracking core (the wandb subsumption) ─────────────────────────

/// A single experiment run: a directory owning its `config.tsv` + `metrics.jsonl`. The handle holds
/// an open append-handle to `metrics.jsonl` so per-step logging is one `write(2)`.
pub struct Run {
    /// The run directory (config.tsv, metrics.jsonl, checkpoints/, … live here).
    pub dir: String,
    metrics: Option<File>,
}

impl Run {
    /// Open (or create) a run directory and write the config snapshot. Idempotent on the config:
    /// re-opening rewrites `config.tsv` and appends to the existing `metrics.jsonl`.
    pub fn new(dir: &str, config: &[(&str, String)]) -> Self {
        let _ = std::fs::create_dir_all(dir);
        let cfg: String = config.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
        let _ = std::fs::write(format!("{dir}/config.tsv"), cfg);
        let metrics = OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{dir}/metrics.jsonl"))
            .ok();
        Run {
            dir: dir.into(),
            metrics,
        }
    }

    /// Append one step's metrics as a flat JSON line: `{"step":N,"loss":..,"ppl":..,...}`. Non-finite
    /// values (NaN/inf) serialize as `null` so the record stays valid JSON.
    pub fn log(&mut self, step: usize, kv: &[(&str, f64)]) {
        if let Some(f) = self.metrics.as_mut() {
            let body: String = kv
                .iter()
                .map(|(k, v)| {
                    if v.is_finite() {
                        format!("\"{k}\":{v}")
                    } else {
                        format!("\"{k}\":null")
                    }
                })
                .collect::<Vec<_>>()
                .join(",");
            let _ = writeln!(f, "{{\"step\":{step},{body}}}");
            let _ = f.flush();
        }
    }

    /// Like [`log`](Self::log) but with owned keys — for dynamic metric names
    /// (per-layer `grad_norm_l{N}`, etc.).
    pub fn log_owned(&mut self, step: usize, kv: &[(String, f64)]) {
        let refs: Vec<(&str, f64)> = kv.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        self.log(step, &refs);
    }
}

/// Parse a run's `metrics.jsonl` back into rows of `(key -> value)` for report generation /
/// inspection. Tiny flat-JSON reader (numbers + `null` only — matches what [`Run::log`] writes);
/// `null` and the wrapping braces are dropped. Returns an empty vec if the file is absent.
pub fn read_metrics(dir: &str) -> Vec<Vec<(String, f64)>> {
    let Ok(s) = std::fs::read_to_string(format!("{dir}/metrics.jsonl")) else {
        return vec![];
    };
    s.lines()
        .filter(|l| l.starts_with('{'))
        .map(|l| {
            l.trim_matches(|c| c == '{' || c == '}')
                .split(',')
                .filter_map(|kvp| {
                    let mut it = kvp.splitn(2, ':');
                    let k = it.next()?.trim().trim_matches('"').to_string();
                    let v = it.next()?.trim();
                    if v == "null" {
                        return None;
                    }
                    Some((k, v.parse().ok()?))
                })
                .collect()
        })
        .collect()
}

/// Convenience reader: extract ONE metric's time series as parallel vectors
/// `(steps, values)` — the bridge a dashboard plots. `steps` is the `"step"` field of each record;
/// `values` is the named metric. Rows missing the named metric are skipped; rows missing `"step"`
/// fall back to `0.0`.
pub fn read_metrics_as_columns(dir: &str, metric_name: &str) -> (Vec<f64>, Vec<f64>) {
    let mut steps = Vec::new();
    let mut values = Vec::new();
    for row in read_metrics(dir) {
        let mut step = 0.0_f64;
        let mut found_step = false;
        let mut val: Option<f64> = None;
        for (k, v) in &row {
            if k == "step" {
                step = *v;
                found_step = true;
            } else if k == metric_name {
                val = Some(*v);
            }
        }
        if let Some(v) = val {
            steps.push(if found_step { step } else { 0.0 });
            values.push(v);
        }
    }
    (steps, values)
}

// ───────────────────────── Monitor — resource telemetry (/proc-based, zero deps) ─────────────────────────

/// Current resident set size (MB) — `/proc/self/status` `VmRSS`.
pub fn cur_rss_mb() -> u64 {
    proc_status_field("VmRSS:") / 1024
}
/// Peak resident set size (MB) — `/proc/self/status` `VmHWM` (the high-water mark, monotonic).
pub fn peak_rss_mb() -> u64 {
    proc_status_field("VmHWM:") / 1024
}
/// Number of OS threads in this process (`/proc/self/status` `Threads`).
pub fn threads() -> u64 {
    proc_status_field("Threads:")
}

/// CPU seconds consumed by this process so far (utime + stime from `/proc/self/stat`, in clock ticks
/// → seconds via `_SC_CLK_TCK`; we assume the Linux standard 100 Hz).
pub fn cpu_secs() -> f64 {
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let f: Vec<&str> = s.split_whitespace().collect();
            if f.len() > 14 {
                let u: f64 = f[13].parse().ok()?;
                let k: f64 = f[14].parse().ok()?;
                Some((u + k) / 100.0)
            } else {
                None
            }
        })
        .unwrap_or(0.0)
}

/// Read the first numeric field (in raw units, usually kB or a count) after `key` from
/// `/proc/self/status`. Returns `0` if `/proc` is unavailable (non-Linux) or the key is absent.
fn proc_status_field(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

/// In-process resource monitor — per-stage wall time, CPU time, and RSS. Instrument a pipeline with
/// [`mark`](Self::mark) after each stage, then [`report`](Self::report) prints the table;
/// [`peak_rss_mb`] is the high-water mark across the whole run.
pub struct Monitor {
    t0: Instant,
    last: Instant,
    cpu0: f64,
    /// Per-stage `(stage, wall_s, cpu_s, rss_mb_at_end)` records, in insertion order.
    marks: Vec<(String, f64, f64, u64)>,
}

impl Default for Monitor {
    fn default() -> Self {
        Self::new()
    }
}

impl Monitor {
    /// Begin monitoring now (wall clock + CPU baseline captured).
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            t0: now,
            last: now,
            cpu0: cpu_secs(),
            marks: Vec::new(),
        }
    }

    /// Record the stage that just finished: wall + CPU time since the previous mark, RSS sampled now.
    pub fn mark(&mut self, stage: &str) {
        let now = Instant::now();
        let wall = now.duration_since(self.last).as_secs_f64();
        let cpu = cpu_secs() - self.cpu0;
        self.marks
            .push((stage.to_string(), wall, cpu, cur_rss_mb()));
        self.last = now;
        self.cpu0 = cpu_secs();
    }

    /// Print the per-stage table + totals (wall, CPU, parallel-efficiency, peak RSS, threads) to
    /// stderr. Best-effort; never panics.
    pub fn report(&self, tag: &str) {
        let total: f64 = self.t0.elapsed().as_secs_f64();
        eprintln!(
            "\n┌─ resource report [{tag}] ─ {} threads, peak RSS {} MB",
            threads(),
            peak_rss_mb()
        );
        eprintln!(
            "│ {:<22} {:>9} {:>9} {:>8} {:>8}",
            "stage", "wall(s)", "cpu(s)", "par×", "rss(MB)"
        );
        for (s, wall, cpu, rss) in &self.marks {
            let par = if *wall > 1e-6 { cpu / wall } else { 0.0 };
            eprintln!("│ {s:<22} {wall:>9.2} {cpu:>9.2} {par:>7.1}× {rss:>8}");
        }
        eprintln!("└─ total wall {total:.2}s · peak RSS {} MB", peak_rss_mb());
    }

    /// The recorded per-stage marks: `&[(stage, wall_s, cpu_s, rss_mb)]`.
    pub fn marks(&self) -> &[(String, f64, f64, u64)] {
        &self.marks
    }

    /// Total wall-clock seconds since [`new`](Self::new).
    pub fn total_s(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

// ───────────────────────── GPU telemetry (nvidia-smi shell-out, zero deps) ─────────────────────────

/// Best-effort GPU telemetry via `nvidia-smi`. Returns `(gpu_util_%, gpu_mem_mb, gpu_temp_c,
/// gpu_power_w)`, all zeros if `nvidia-smi` is absent or the parse fails. Never panics.
pub fn gpu_stats() -> (f64, f64, f64, f64) {
    if let Ok(o) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if let Ok(s) = String::from_utf8(o.stdout) {
            let v: Vec<f64> = s
                .lines()
                .next()
                .unwrap_or("")
                .split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect();
            if v.len() >= 4 {
                return (v[0], v[1], v[2], v[3]);
            }
        }
    }
    (0.0, 0.0, 0.0, 0.0)
}

/// Collect ALL live telemetry (RSS + CPU + threads + GPU) into one flat record the trainer logs per
/// step. Returns a fixed array of `(&'static str, f64)` pairs; borrow it (`&telemetry()`) to pass to
/// [`Run::log`] as a `&[(&str, f64)]` slice. GPU keys are always present but read `0.0` when no
/// `nvidia-smi` is available.
pub fn telemetry() -> [(&'static str, f64); 8] {
    let (gpu_util, gpu_mem_mb, gpu_temp_c, gpu_power) = gpu_stats();
    [
        ("rss_mb", cur_rss_mb() as f64),
        ("peak_rss_mb", peak_rss_mb() as f64),
        ("cpu_secs", cpu_secs()),
        ("threads", threads() as f64),
        ("gpu_util", gpu_util),
        ("gpu_mem_mb", gpu_mem_mb),
        ("gpu_temp_c", gpu_temp_c),
        ("gpu_power", gpu_power),
    ]
}

// ───────────────────────── ontology-resolved telemetry (multi-GPU, namespaced keys) ─────────────────────────
//
// [`telemetry`] above is the fixed-key, single-GPU form. This is the same underlying `/proc` +
// `nvidia-smi` reads, but for a caller that wants ALL GPUs (not just the first) and wants the raw
// hardware names remapped through an ontology/evolution-derived namespace before they hit the
// experiment store, rather than hardcoded literals.

/// Best-effort GPU telemetry via `nvidia-smi`, one entry per GPU: `(index, util%, mem_mb, temp_c,
/// power_w)`. Empty if `nvidia-smi` is unavailable. The multi-GPU counterpart of [`gpu_stats`],
/// which only ever reads the first device.
pub fn gpu_stats_all() -> Vec<(u32, f64, f64, f64, f64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(o) = out else { return Vec::new() };
    if !o.status.success() {
        return Vec::new();
    }
    let Ok(s) = String::from_utf8(o.stdout) else {
        return Vec::new();
    };
    s.lines()
        .filter_map(|line| {
            let v: Vec<f64> = line
                .split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect();
            if v.len() >= 5 {
                Some((v[0] as u32, v[1], v[2], v[3], v[4]))
            } else {
                None
            }
        })
        .collect()
}

/// One named telemetry sample.
#[derive(Clone, Debug)]
pub struct Sample {
    pub name: String,
    pub value: f64,
    pub at: Instant,
}

/// Snapshot current resource + all-GPU readings as [`Sample`]s — the multi-GPU, `Sample`-shaped
/// counterpart of [`telemetry`]'s fixed 8-entry array.
#[must_use]
pub fn snapshot() -> Vec<Sample> {
    let now = Instant::now();
    let mut out = vec![
        Sample {
            name: "rss_mb".into(),
            value: cur_rss_mb() as f64,
            at: now,
        },
        Sample {
            name: "peak_rss_mb".into(),
            value: peak_rss_mb() as f64,
            at: now,
        },
        Sample {
            name: "cpu_secs".into(),
            value: cpu_secs(),
            at: now,
        },
        Sample {
            name: "threads".into(),
            value: threads() as f64,
            at: now,
        },
    ];
    for (i, (idx, util, mem, temp, power)) in gpu_stats_all().into_iter().enumerate() {
        let prefix = if i == 0 {
            "gpu_".to_string()
        } else {
            format!("gpu{idx}_")
        };
        out.push(Sample {
            name: format!("{prefix}util"),
            value: util,
            at: now,
        });
        out.push(Sample {
            name: format!("{prefix}mem_mb"),
            value: mem,
            at: now,
        });
        out.push(Sample {
            name: format!("{prefix}temp"),
            value: temp,
            at: now,
        });
        out.push(Sample {
            name: format!("{prefix}power_w"),
            value: power,
            at: now,
        });
    }
    out
}

/// The ontology-driven metric-name resolver. A caller reads a raw name off [`snapshot`], hands it
/// here, gets the canonical key the experiment store should record. Default is identity; the user
/// (or evolution, or the ontology) supplies a populated namespace.
#[derive(Clone, Debug, Default)]
pub struct MetricNamespace {
    pub map: apeiron::map::hashtrinity::Table<String, String>,
}

impl MetricNamespace {
    pub fn new() -> Self {
        Self::default()
    }
    /// Populate with the default `system.*` ontology mapping.
    #[must_use]
    pub fn with_default_ontology() -> Self {
        let mut ns = Self::new();
        for (raw, onto) in [
            ("rss_mb", "system.memory.rss_mb"),
            ("peak_rss_mb", "system.memory.peak_rss_mb"),
            ("cpu_secs", "system.cpu.secs"),
            ("threads", "system.cpu.threads"),
            ("gpu_util", "system.gpu.utilization_pct"),
            ("gpu_mem_mb", "system.gpu.memory_mb"),
            ("gpu_temp", "system.gpu.temperature_c"),
            ("gpu_power_w", "system.gpu.power_w"),
        ] {
            ns.map.put(raw.to_string(), onto.to_string());
        }
        ns
    }
    /// Resolve a raw hardware name to its canonical (ontology/evolution-derived) key. Returns the
    /// original name if no mapping exists (pass-through).
    #[must_use]
    pub fn resolve<'a>(&'a self, name: &'a str) -> std::borrow::Cow<'a, str> {
        match self.map.get(&name.to_string()) {
            Some(v) => std::borrow::Cow::Owned(v.clone()),
            None => std::borrow::Cow::Borrowed(name),
        }
    }
}

/// One-call "log everything", ontology-resolved: [`snapshot`] read through `namespace`. The
/// namespaced, multi-GPU counterpart of [`telemetry`]'s fixed raw-key array.
#[must_use]
pub fn telemetry_resolved(namespace: &MetricNamespace) -> Vec<(String, f64)> {
    snapshot()
        .into_iter()
        .map(|s| (namespace.resolve(&s.name).into_owned(), s.value))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_creates_dir_config_and_round_trips() {
        let dir = std::env::temp_dir().join("modelfold_tracker_run_test");
        let dir = dir.to_str().unwrap();
        let _ = std::fs::remove_dir_all(dir);
        let mut r = Run::new(dir, &[("d", "256".into()), ("dataset", "builtin".into())]);
        r.log(0, &[("loss", 6.02), ("ppl", 411.3), ("lr", 0.0)]);
        r.log(10, &[("loss", 4.01), ("ppl", 55.1), ("lr", 0.006)]);
        drop(r);
        let rows = read_metrics(dir);
        assert_eq!(rows.len(), 2);
        // row 1: step + loss + ppl + lr = 4 keys
        assert!(rows[1]
            .iter()
            .any(|(k, v)| k == "loss" && (*v - 4.01).abs() < 1e-6));
        assert!(rows[1].iter().any(|(k, _)| k == "step"));
        assert!(std::fs::read_to_string(format!("{dir}/config.tsv"))
            .unwrap()
            .contains("d\t256"));
    }

    #[test]
    fn monitor_records_marks_and_total() {
        let mut m = Monitor::new();
        std::thread::sleep(std::time::Duration::from_millis(25));
        m.mark("stage_a");
        std::thread::sleep(std::time::Duration::from_millis(25));
        m.mark("stage_b");
        assert_eq!(m.marks().len(), 2);
        assert_eq!(m.marks()[0].0, "stage_a");
        assert_eq!(m.marks()[1].0, "stage_b");
        assert!(m.total_s() > 0.0);
    }

    #[test]
    fn telemetry_has_rss_cpu_and_gpu_keys() {
        let t = telemetry();
        let keys: Vec<&str> = t.iter().map(|(k, _)| *k).collect();
        assert!(!t.is_empty());
        assert!(keys.contains(&"rss_mb"));
        assert!(keys.contains(&"cpu_secs"));
        // GPU keys must be PRESENT; values may be 0.0 if no nvidia-smi.
        assert!(keys.contains(&"gpu_util"));
        assert!(keys.contains(&"gpu_mem_mb"));
        // RSS should be a sane positive number on a real process.
        let rss = t.iter().find(|(k, _)| *k == "rss_mb").unwrap().1;
        assert!(rss >= 0.0);
    }

    #[test]
    fn read_metrics_as_columns_extracts_one_series() {
        let dir = std::env::temp_dir().join("modelfold_tracker_cols_test");
        let dir = dir.to_str().unwrap();
        let _ = std::fs::remove_dir_all(dir);
        let mut r = Run::new(dir, &[("d", "8".into())]);
        r.log(0, &[("loss", 6.0), ("ppl", 400.0)]);
        r.log(5, &[("loss", 5.0), ("ppl", 150.0)]);
        r.log(10, &[("loss", 4.0), ("ppl", 55.0)]);
        drop(r);
        let (steps, vals) = read_metrics_as_columns(dir, "loss");
        assert_eq!(steps.len(), 3);
        assert_eq!(vals.len(), 3);
        assert!((steps[0] - 0.0).abs() < 1e-9);
        assert!((steps[2] - 10.0).abs() < 1e-9);
        assert!((vals[0] - 6.0).abs() < 1e-9);
        assert!((vals[2] - 4.0).abs() < 1e-9);
        // A metric that was never logged → empty series.
        let (s2, v2) = read_metrics_as_columns(dir, "nonexistent");
        assert!(s2.is_empty() && v2.is_empty());
    }

    #[test]
    fn namespace_resolves_default_ontology() {
        let ns = MetricNamespace::with_default_ontology();
        assert_eq!(ns.resolve("rss_mb").as_ref(), "system.memory.rss_mb");
        assert_eq!(
            ns.resolve("gpu_util").as_ref(),
            "system.gpu.utilization_pct"
        );
        assert_eq!(ns.resolve("custom_metric").as_ref(), "custom_metric");
    }

    #[test]
    fn namespace_supports_evolution() {
        // The namespace is data, not code: the evolutionary algo / ontology can populate it.
        let mut ns = MetricNamespace::new();
        ns.map
            .put("rss_mb".to_string(), "system.memory.rss_mb".to_string());
        ns.map
            .put("loss".to_string(), "model.train.loss".to_string());
        assert_eq!(ns.resolve("loss").as_ref(), "model.train.loss");
    }

    #[test]
    fn telemetry_resolved_returns_at_least_host_metrics() {
        // GPU metrics may be empty if nvidia-smi is unavailable; host metrics always present.
        let ns = MetricNamespace::with_default_ontology();
        let t = telemetry_resolved(&ns);
        assert!(!t.is_empty());
        let names: Vec<&str> = t.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"system.memory.rss_mb"));
        assert!(names.contains(&"system.cpu.threads"));
    }

    #[test]
    fn snapshot_has_at_least_the_four_host_samples() {
        let snap = snapshot();
        let names: Vec<&str> = snap.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"rss_mb"));
        assert!(names.contains(&"peak_rss_mb"));
        assert!(names.contains(&"cpu_secs"));
        assert!(names.contains(&"threads"));
    }
}

// ───────────────────────── report — HTML rendering + dashboard bridge over Run/read_metrics ─────────────────────────
//
// Folded in here (not a separate top-level module) because its only real dependency is this
// module's own `read_metrics`, and nothing outside `tracker` ever called it standalone.
pub mod report {
    //! Sovereign training report — renders a run's `metrics.jsonl` + `config.tsv` into one `report.html`
    //! with inline SVG charts. ZERO dependencies (hand-rolled SVG), builds + runs anywhere (no GPU, no
    //! glibc constraint — generate locally on the pulled jsonl). This is the wandb "report", local +
    //! sovereign. Ported from `peregrine-unsloth/gguf-compare/src/report.rs`, plus a **dashboard bridge**
    //! ([`QueryResult`]) so the same sovereign metrics feed `bedrock::ui::dashboard` panels without a
    //! cross-crate dependency (the struct is trivially convertible to
    //! `bedrock::ui::dashboard::datasource::QueryResult`).

    #![forbid(unsafe_code)]

    use super::read_metrics;

    /// A simplified `QueryResult` compatible with
    /// `bedrock::ui::dashboard::datasource::QueryResult`.
    /// (Defined inline to avoid a cross-crate dependency; trivially convertible.)
    pub struct QueryResult {
        /// Column headers (the first row of a table / the series labels of a chart).
        pub columns: Vec<String>,
        /// The data rows, each a `Vec<String>` aligned with [`columns`](Self::columns).
        pub rows: Vec<Vec<String>>,
    }

    /// One inline SVG line chart. `logy` plots log10(value) (for ppl, which spans orders of magnitude).
    fn svg_line(title: &str, xs: &[f64], ys: &[f64], logy: bool, color: &str) -> String {
        let (w, h) = (520.0_f64, 200.0_f64);
        let (ml, mr, mt, mb) = (56.0_f64, 12.0_f64, 24.0_f64, 30.0_f64);
        let (pw, ph) = (w - ml - mr, h - mt - mb);
        if xs.len() < 2 {
            return format!(
            "<svg width='{w}' height='{h}'><text x='10' y='20'>{title}: not enough data</text></svg>"
        );
        }
        let tf = |v: f64| if logy { v.max(1e-9).log10() } else { v };
        let (x0, x1) = (xs[0], *xs.last().unwrap());
        let yv: Vec<f64> = ys.iter().map(|&v| tf(v)).collect();
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in &yv {
            if v.is_finite() {
                ymin = ymin.min(v);
                ymax = ymax.max(v);
            }
        }
        if !ymin.is_finite() {
            ymin = 0.0;
            ymax = 1.0;
        }
        if (ymax - ymin).abs() < 1e-12 {
            ymax = ymin + 1.0;
        }
        let sx = |x: f64| ml + (x - x0) / (x1 - x0).max(1e-9) * pw;
        let sy = |v: f64| mt + (ymax - v) / (ymax - ymin) * ph;
        let pts: String = xs
            .iter()
            .zip(&yv)
            .filter(|(_, v)| v.is_finite())
            .map(|(&x, &v)| format!("{:.1},{:.1}", sx(x), sy(v)))
            .collect::<Vec<_>>()
            .join(" ");
        // axis ticks: y at min/mid/max, x at start/end
        let ytick = |v: f64| {
            if logy {
                format!("{:.3}", 10f64.powf(v))
            } else {
                format!("{v:.3}")
            }
        };
        let mut s = format!("<svg width='{w}' height='{h}' style='font:11px sans-serif'>");
        s += &format!(
            "<text x='{ml}' y='14' style='font:13px sans-serif;font-weight:bold'>{title}{}</text>",
            if logy { " (log)" } else { "" }
        );
        // frame + gridlines
        for frac in [0.0, 0.5, 1.0] {
            let yy = mt + frac * ph;
            let v = ymax - frac * (ymax - ymin);
            s += &format!(
                "<line x1='{ml}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}' stroke='#eee'/>",
                ml + pw
            );
            s += &format!(
                "<text x='{:.1}' y='{:.1}' text-anchor='end'>{}</text>",
                ml - 4.0,
                yy + 3.0,
                ytick(v)
            );
        }
        s += &format!("<text x='{ml}' y='{:.1}'>{:.0}</text>", h - 6.0, x0);
        s += &format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>{:.0}</text>",
            ml + pw,
            h - 6.0,
            x1
        );
        s += &format!("<polyline fill='none' stroke='{color}' stroke-width='1.5' points='{pts}'/>");
        s += "</svg>";
        s
    }

    /// Multi-line chart (one polyline + legend label per series) — for per-layer breakdowns.
    fn svg_multiline(title: &str, series: &[(String, Vec<f64>, Vec<f64>)]) -> String {
        let (w, h) = (560.0_f64, 240.0_f64);
        let (ml, mr, mt, mb) = (56.0_f64, 70.0_f64, 24.0_f64, 30.0_f64);
        let (pw, ph) = (w - ml - mr, h - mt - mb);
        let (mut x0, mut x1, mut ymin, mut ymax) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for (_, xs, ys) in series {
            for &x in xs {
                x0 = x0.min(x);
                x1 = x1.max(x);
            }
            for &y in ys {
                if y.is_finite() {
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                }
            }
        }
        if !x0.is_finite() || !ymin.is_finite() {
            return format!(
                "<svg width='{w}' height='{h}'><text x='10' y='20'>{title}: no data</text></svg>"
            );
        }
        if (ymax - ymin).abs() < 1e-12 {
            ymax = ymin + 1.0;
        }
        let sx = |x: f64| ml + (x - x0) / (x1 - x0).max(1e-9) * pw;
        let sy = |v: f64| mt + (ymax - v) / (ymax - ymin) * ph;
        let colors = [
            "#2980b9", "#c0392b", "#27ae60", "#e67e22", "#8e44ad", "#16a085", "#d35400", "#2c3e50",
            "#7f8c8d", "#f39c12", "#1abc9c", "#9b59b6",
        ];
        let mut s = format!("<svg width='{w}' height='{h}' style='font:11px sans-serif'>");
        s += &format!(
            "<text x='{ml}' y='14' style='font:13px sans-serif;font-weight:bold'>{title}</text>"
        );
        for frac in [0.0, 0.5, 1.0] {
            let yy = mt + frac * ph;
            let v = ymax - frac * (ymax - ymin);
            s += &format!(
                "<line x1='{ml}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}' stroke='#eee'/>",
                ml + pw
            );
            s += &format!(
                "<text x='{:.1}' y='{:.1}' text-anchor='end'>{v:.3}</text>",
                ml - 4.0,
                yy + 3.0
            );
        }
        for (si, (label, xs, ys)) in series.iter().enumerate() {
            let c = colors[si % colors.len()];
            let pts: String = xs
                .iter()
                .zip(ys)
                .filter(|(_, v)| v.is_finite())
                .map(|(&x, &v)| format!("{:.1},{:.1}", sx(x), sy(v)))
                .collect::<Vec<_>>()
                .join(" ");
            s += &format!("<polyline fill='none' stroke='{c}' stroke-width='1.3' points='{pts}'/>");
            s += &format!(
                "<text x='{:.1}' y='{:.1}' fill='{c}'>{label}</text>",
                ml + pw + 6.0,
                mt + 12.0 + si as f64 * 13.0
            );
        }
        s += "</svg>";
        s
    }

    /// Bar chart for a value-distribution histogram (x = symmetric value range, y = count).
    fn svg_bars(title: &str, counts: &[f64], absmax: f64) -> String {
        let (w, h) = (520.0_f64, 200.0_f64);
        let (ml, mr, mt, mb) = (40.0_f64, 12.0_f64, 24.0_f64, 30.0_f64);
        let (pw, ph) = (w - ml - mr, h - mt - mb);
        let _ = mb;
        let n = counts.len().max(1);
        let cmax = counts.iter().cloned().fold(1.0_f64, f64::max);
        let bw = pw / n as f64;
        let mut s = format!("<svg width='{w}' height='{h}' style='font:11px sans-serif'>");
        s += &format!(
            "<text x='{ml}' y='14' style='font:13px sans-serif;font-weight:bold'>{title}</text>"
        );
        for (i, &c) in counts.iter().enumerate() {
            let bh = c / cmax * ph;
            let x = ml + i as f64 * bw;
            let y = mt + ph - bh;
            s += &format!(
                "<rect x='{x:.1}' y='{y:.1}' width='{:.1}' height='{bh:.1}' fill='#8e44ad'/>",
                (bw - 1.0).max(1.0)
            );
        }
        s += &format!("<text x='{ml}' y='{:.1}'>-{absmax:.3}</text>", h - 6.0);
        s += &format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>+{absmax:.3}</text>",
            ml + pw,
            h - 6.0
        );
        s += "</svg>";
        s
    }

    /// Extract one metric's `(steps, values)` from the parsed metric rows.
    fn series(rows: &[Vec<(String, f64)>], key: &str) -> (Vec<f64>, Vec<f64>) {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for r in rows {
            let step = r.iter().find(|(k, _)| k == "step").map(|(_, v)| *v);
            let y = r.iter().find(|(k, _)| k == key).map(|(_, v)| *v);
            if let (Some(x), Some(y)) = (step, y) {
                xs.push(x);
                ys.push(y);
            }
        }
        (xs, ys)
    }

    /// Format an `f64` for a dashboard cell: whole numbers without a trailing `.0`, everything else via
    /// the default `Display`. Keeps step columns tidy (`0`, `10`, …) while preserving precision otherwise.
    fn fmt_num(v: f64) -> String {
        if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e16 {
            format!("{}", v as i64)
        } else {
            format!("{v}")
        }
    }

    /// The run id for a dir: the `run_id` row of `config.tsv` if present, else the dir's basename.
    fn run_id_of(dir: &str) -> String {
        let cfg = std::fs::read_to_string(format!("{dir}/config.tsv")).unwrap_or_default();
        for line in cfg.lines() {
            let mut it = line.splitn(2, '\t');
            let k = it.next().unwrap_or("").trim();
            if k == "run_id" {
                if let Some(v) = it.next() {
                    return v.trim().to_string();
                }
            }
        }
        dir.trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or(dir)
            .to_string()
    }

    /// The status for a dir: the `status` row of `config.tsv` if present, else inferred — `completed` if
    /// `report.html` exists, `running` if metrics were logged, `pending` otherwise.
    fn status_of(dir: &str, n_rows: usize) -> String {
        let cfg = std::fs::read_to_string(format!("{dir}/config.tsv")).unwrap_or_default();
        for line in cfg.lines() {
            let mut it = line.splitn(2, '\t');
            let k = it.next().unwrap_or("").trim();
            if k == "status" {
                if let Some(v) = it.next() {
                    return v.trim().to_string();
                }
            }
        }
        if std::path::Path::new(&format!("{dir}/report.html")).exists() {
            "completed".into()
        } else if n_rows > 0 {
            "running".into()
        } else {
            "pending".into()
        }
    }

    /// Generate the full `report.html` for a run dir (the sovereign wandb report — ported from peregrine).
    /// Reads `dir/config.tsv` + `dir/metrics.jsonl` and writes `dir/report.html` with auto-grouped SVG
    /// charts (objective / optimization / throughput / hardware / rotor diagnostics), per-layer
    /// multi-line breakdowns, the latest weight-distribution histogram, and the generation sample if any.
    pub fn run_report(dir: &str) {
        let rows = read_metrics(dir);
        let config = std::fs::read_to_string(format!("{dir}/config.tsv")).unwrap_or_default();
        let cfg_rows: String = config
            .lines()
            .filter_map(|l| {
                let mut it = l.splitn(2, '\t');
                Some(format!(
                    "<tr><td><b>{}</b></td><td>{}</td></tr>",
                    it.next()?,
                    it.next()?
                ))
            })
            .collect();

        let groups: [(&str, &[(&str, &str, bool, &str)]); 5] = [
            (
                "objective",
                &[
                    ("held_ppl", "held-out perplexity", true, "#c0392b"),
                    ("loss", "train loss (CE)", false, "#2980b9"),
                    ("bits_per_byte", "held-out bits/byte", false, "#8e44ad"),
                ],
            ),
            (
                "optimization",
                &[
                    ("lr", "learning rate", false, "#27ae60"),
                    ("grad_norm", "gradient norm", false, "#e67e22"),
                    ("grad_clip_frac", "grad-clip fraction", false, "#d35400"),
                    ("weight_norm", "weight norm", false, "#16a085"),
                    ("update_ratio", "update/weight ratio", false, "#2c3e50"),
                ],
            ),
            (
                "throughput",
                &[
                    ("tok_per_s", "tokens / sec", false, "#2980b9"),
                    ("step_ms", "step time (ms)", false, "#7f8c8d"),
                    ("tokens_seen", "tokens seen", false, "#34495e"),
                ],
            ),
            (
                "hardware",
                &[
                    ("gpu_util", "GPU util %", false, "#27ae60"),
                    ("gpu_mem_mb", "GPU mem (MB)", false, "#e67e22"),
                    ("gpu_temp", "GPU temp °C", false, "#c0392b"),
                    ("gpu_power_w", "GPU power (W)", false, "#8e44ad"),
                ],
            ),
            (
                "rotor diagnostics (beyond wandb)",
                &[
                    (
                        "rotor_theta_abs_mean",
                        "mean |θ| rotor angle",
                        false,
                        "#16a085",
                    ),
                    (
                        "rotor_theta_pi4_frac",
                        "π/4-lock fraction",
                        false,
                        "#c0392b",
                    ),
                ],
            ),
        ];
        let mut svgs = String::new();
        for (gname, gcharts) in groups {
            let present: Vec<_> = gcharts
                .iter()
                .filter(|(k, ..)| rows.iter().any(|r| r.iter().any(|(rk, _)| rk == k)))
                .collect();
            if present.is_empty() {
                continue;
            }
            svgs += &format!("<h3>{gname}</h3>");
            for (key, title, logy, color) in present {
                let (xs, ys) = series(&rows, key);
                svgs += &format!(
                    "<div style='display:inline-block;margin:6px'>{}</div>",
                    svg_line(title, &xs, &ys, *logy, color)
                );
            }
        }

        // per-layer breakdowns (multi-line): auto-discover grad_norm_l* / weight_norm_l* keys
        for (prefix, title) in [
            ("grad_norm_l", "per-layer gradient norm"),
            ("weight_norm_l", "per-layer weight norm"),
        ] {
            let mut keys: Vec<String> = Vec::new();
            for r in &rows {
                for (k, _) in r {
                    if k.starts_with(prefix) && !keys.contains(k) {
                        keys.push(k.clone());
                    }
                }
            }
            keys.sort();
            if keys.is_empty() {
                continue;
            }
            let ser: Vec<(String, Vec<f64>, Vec<f64>)> = keys
                .iter()
                .map(|k| {
                    let (xs, ys) = series(&rows, k);
                    (
                        k.trim_start_matches("grad_norm_")
                            .trim_start_matches("weight_norm_")
                            .to_string(),
                        xs,
                        ys,
                    )
                })
                .collect();
            svgs += &format!(
                "<h3>{title}</h3><div style='margin:6px'>{}</div>",
                svg_multiline(title, &ser)
            );
        }

        // weight distribution histogram (latest snapshot) — bar chart
        if let Some(last) = rows.last() {
            let mut bins: Vec<(usize, f64)> = last
                .iter()
                .filter_map(|(k, v)| {
                    k.strip_prefix("hist_w_")
                        .and_then(|n| n.parse::<usize>().ok())
                        .map(|i| (i, *v))
                })
                .collect();
            if !bins.is_empty() {
                bins.sort_by_key(|(i, _)| *i);
                let counts: Vec<f64> = bins.iter().map(|(_, c)| *c).collect();
                let absmax = last
                    .iter()
                    .find(|(k, _)| k == "hist_w_absmax")
                    .map(|(_, v)| *v)
                    .unwrap_or(1.0);
                svgs += &format!(
                "<h3>weight distribution (latest, layer 0)</h3><div style='margin:6px'>{}</div>",
                svg_bars("weight histogram", &counts, absmax)
            );
            }
        }

        // generation sample (if present) — qualitative output panel
        if let Ok(sample) = std::fs::read_to_string(format!("{dir}/samples.txt")) {
            let esc = sample
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            svgs += &format!(
            "<h3>generation sample</h3><pre style='background:#f6f6f6;padding:10px;border-radius:4px;white-space:pre-wrap;max-width:1000px'>{esc}</pre>"
        );
        }

        // summary: first + last + best held
        let (_, held) = series(&rows, "held_ppl");
        let summary = if let (Some(&first), Some(&last)) = (held.first(), held.last()) {
            let best = held.iter().cloned().fold(f64::INFINITY, f64::min);
            format!(
            "<p>steps logged: <b>{}</b> · held-ppl: {first:.1} → {last:.1} · <b>best {best:.1}</b></p>",
            rows.len()
        )
        } else {
            format!("<p>{} steps logged</p>", rows.len())
        };

        let html = format!(
        "<!doctype html><html><head><meta charset='utf-8'><title>modelfold run report</title>\
         <style>body{{font:14px sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse}}\
         td{{padding:2px 10px;border-bottom:1px solid #eee}}</style></head><body>\
         <h2>modelfold training run</h2>{summary}\
         {svgs}\
         <h3>config</h3><table>{cfg_rows}</table>\
         <p style='color:#999;margin-top:30px'>sovereign report — generated from metrics.jsonl, no external services.</p>\
         </body></html>"
    );
        let out = format!("{dir}/report.html");
        std::fs::write(&out, html).expect("write report.html");
        let n_charts = rows.first().map(|r| r.len().saturating_sub(1)).unwrap_or(0);
        println!("report → {out}  ({} steps, {n_charts} metrics)", rows.len());
    }

    /// Build a [`QueryResult`] for one metric's time series (the dashboard timeseries panel reads this).
    /// Columns are `["step", metric]`; one row per logged step that carries the metric.
    pub fn metric_to_query_result(dir: &str, metric: &str) -> QueryResult {
        let rows = read_metrics(dir);
        let (xs, ys) = series(&rows, metric);
        let data: Vec<Vec<String>> = xs
            .iter()
            .zip(&ys)
            .map(|(&x, &y)| vec![fmt_num(x), fmt_num(y)])
            .collect();
        QueryResult {
            columns: vec!["step".into(), metric.into()],
            rows: data,
        }
    }

    /// Build a [`QueryResult`] for the runs-list table (the dashboard table panel reads this). Columns are
    /// `run_id`, `status`, `steps`, `held_ppl_best`; one row per dir.
    pub fn runs_table(dirs: &[&str]) -> QueryResult {
        let mut rows = Vec::new();
        for dir in dirs {
            let m = read_metrics(dir);
            let (_, held) = series(&m, "held_ppl");
            let best = held.iter().cloned().fold(f64::INFINITY, f64::min);
            let best_s = if best.is_finite() {
                fmt_num(best)
            } else {
                String::new()
            };
            rows.push(vec![
                run_id_of(dir),
                status_of(dir, m.len()),
                m.len().to_string(),
                best_s,
            ]);
        }
        QueryResult {
            columns: vec![
                "run_id".into(),
                "status".into(),
                "steps".into(),
                "held_ppl_best".into(),
            ],
            rows,
        }
    }

    /// Build a [`QueryResult`] for a comparison chart (multiple runs' metric curves aligned by step).
    /// Columns are `["step", run_id₁, run_id₂, …]`; one row per distinct step across the runs, with an
    /// empty cell where a run has no value at that step.
    pub fn compare_to_query_result(dirs: &[&str], metric: &str) -> QueryResult {
        let mut run_data: Vec<(String, Vec<(f64, f64)>)> = Vec::new();
        let mut all_steps: Vec<f64> = Vec::new();
        for dir in dirs {
            let rows = read_metrics(dir);
            let (xs, ys) = series(&rows, metric);
            let rid = run_id_of(dir);
            for &x in &xs {
                if !all_steps.contains(&x) {
                    all_steps.push(x);
                }
            }
            run_data.push((rid, xs.into_iter().zip(ys).collect()));
        }
        all_steps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut cols = vec!["step".to_string()];
        for (rid, _) in &run_data {
            cols.push(rid.clone());
        }
        let mut out_rows = Vec::new();
        for &step in &all_steps {
            let mut row = vec![fmt_num(step)];
            for (_, pts) in &run_data {
                let v = pts
                    .iter()
                    .find(|(s, _)| (*s - step).abs() < 1e-9)
                    .map(|(_, v)| *v);
                row.push(v.map(fmt_num).unwrap_or_default());
            }
            out_rows.push(row);
        }
        QueryResult {
            columns: cols,
            rows: out_rows,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Log a synthetic 10-step run into `dir` (loss + held_ppl + lr + grad_norm + bits_per_byte).
        fn synth_run(dir: &str, run_id: &str, status: &str) {
            let _ = std::fs::remove_dir_all(dir);
            let mut r = crate::tracker::Run::new(
                dir,
                &[
                    ("d", "256".into()),
                    ("dataset", "synthetic".into()),
                    ("run_id", run_id.into()),
                    ("status", status.into()),
                ],
            );
            for s in 0..10 {
                r.log(
                    s * 10,
                    &[
                        ("loss", 6.0 - s as f64 * 0.4),
                        ("held_ppl", (6.0 - s as f64 * 0.4).exp()),
                        ("lr", 0.006),
                        ("grad_norm", 40.0 - s as f64),
                        ("bits_per_byte", 8.6 - s as f64 * 0.5),
                    ],
                );
            }
            drop(r);
        }

        #[test]
        fn run_report_generates_html_with_svg_and_title() {
            let dir = std::env::temp_dir().join("modelfold_report_run_test");
            let dir = dir.to_str().unwrap();
            synth_run(dir, "alpha", "running");
            run_report(dir);
            let html = std::fs::read_to_string(format!("{dir}/report.html")).unwrap();
            assert!(html.contains("<svg"), "report must contain inline SVG");
            assert!(
                html.contains("held-out perplexity"),
                "report must contain the held-out perplexity chart title"
            );
            assert!(
                html.contains("d</b></td><td>256"),
                "config table must render d=256"
            );
        }

        #[test]
        fn metric_to_query_result_has_step_and_loss_columns() {
            let dir = std::env::temp_dir().join("modelfold_report_metric_test");
            let dir = dir.to_str().unwrap();
            synth_run(dir, "alpha", "running");
            let qr = metric_to_query_result(dir, "loss");
            assert_eq!(qr.columns, vec!["step".to_string(), "loss".to_string()]);
            assert_eq!(qr.rows.len(), 10, "one row per logged step");
            // first row: step 0, loss 6.0
            assert_eq!(qr.rows[0][0], "0");
            let v: f64 = qr.rows[0][1].parse().unwrap();
            assert!((v - 6.0).abs() < 1e-9);
            // last row: step 90, loss 2.4
            assert_eq!(qr.rows[9][0], "90");
            let v9: f64 = qr.rows[9][1].parse().unwrap();
            assert!((v9 - 2.4).abs() < 1e-9);
        }

        #[test]
        fn runs_table_has_run_id_status_and_rows() {
            let dir = std::env::temp_dir().join("modelfold_report_runs_test");
            let dir = dir.to_str().unwrap();
            synth_run(dir, "alpha", "running");
            let qr = runs_table(&[dir]);
            assert!(
                qr.columns.contains(&"run_id".to_string())
                    && qr.columns.contains(&"status".to_string()),
                "columns must include run_id and status"
            );
            assert!(qr.rows.len() >= 1, "at least one row");
            let rid_col = qr.columns.iter().position(|c| c == "run_id").unwrap();
            let status_col = qr.columns.iter().position(|c| c == "status").unwrap();
            assert_eq!(qr.rows[0][rid_col], "alpha");
            assert_eq!(qr.rows[0][status_col], "running");
        }

        #[test]
        fn compare_to_query_result_columns_include_both_run_ids() {
            let dir1 = std::env::temp_dir().join("modelfold_report_cmp_a");
            let dir2 = std::env::temp_dir().join("modelfold_report_cmp_b");
            let dir1 = dir1.to_str().unwrap();
            let dir2 = dir2.to_str().unwrap();
            synth_run(dir1, "run_a", "running");
            synth_run(dir2, "run_b", "running");
            let qr = compare_to_query_result(&[dir1, dir2], "loss");
            assert!(
                qr.columns.contains(&"run_a".to_string()),
                "columns must include run_a"
            );
            assert!(
                qr.columns.contains(&"run_b".to_string()),
                "columns must include run_b"
            );
            // both runs share the same steps (0..90), so 10 rows and every cell populated
            assert_eq!(qr.rows.len(), 10);
            assert!(qr.rows.iter().all(|r| r.len() == 3
                && r[1].parse::<f64>().is_ok()
                && r[2].parse::<f64>().is_ok()));
        }
    }
} // end mod report
