//! The qualification harness: one `Check` per named test, a runner that times it and turns a panic into a FAIL,
//! the PASS/FAIL line, and the JSON evidence file. Nothing here knows about a model.

use std::time::Instant;

/// Bumped when a check is added, removed or its tolerance changes, so a consumer of the evidence file can tell
/// which suite produced it.
pub const QUALIFICATION_VERSION: u32 = 2;

/// Outcome of one check. `NotRun` is never counted as a pass: it means the property could not be exercised here
/// (needs hardware we do not have, or the trainer exposes no surface to exercise it through).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Pass,
    Fail,
    NotRun,
}

impl Verdict {
    pub fn word(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::NotRun => "NOT RUN",
        }
    }
}

/// How a measured value is judged against its tolerance.
#[derive(Clone, Copy, Debug)]
pub enum Tol {
    /// Pass iff `value <= tol` (and the value is not NaN). `0.0` means exact.
    AtMost(f64),
    /// Pass iff `value >= tol` (a control that must discriminate).
    AtLeast(f64),
}

/// What a check body returns.
pub enum Out {
    /// A measured number; the runner compares it with the check's `Tol`.
    Measured(f64, String),
    /// The check found the property false and wants FAIL regardless of the number.
    Fail(f64, String),
    /// The property cannot be exercised; the reason goes in the report.
    NotRun(String),
}

pub struct Check {
    pub group: &'static str,
    pub name: String,
    pub verdict: Verdict,
    pub measured: Option<f64>,
    pub tolerance: Option<f64>,
    pub unit: &'static str,
    pub cmp: &'static str,
    pub detail: String,
    pub seconds: f64,
}

#[derive(Default)]
pub struct Suite {
    pub checks: Vec<Check>,
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic".to_string()
    }
}

impl Suite {
    /// Run one named check: time it, judge it against `tol`, print its line, record it.
    pub fn run(
        &mut self,
        group: &'static str,
        name: &str,
        unit: &'static str,
        tol: Tol,
        body: impl FnOnce() -> Out,
    ) {
        let t0 = Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
        let seconds = t0.elapsed().as_secs_f64();
        let (tolerance, cmp) = match tol {
            Tol::AtMost(t) => (t, "<="),
            Tol::AtLeast(t) => (t, ">="),
        };
        let (verdict, measured, detail) = match r {
            Ok(Out::Measured(v, d)) => {
                let ok = match tol {
                    Tol::AtMost(t) => v <= t,
                    Tol::AtLeast(t) => v >= t,
                };
                (if ok { Verdict::Pass } else { Verdict::Fail }, Some(v), d)
            }
            Ok(Out::Fail(v, d)) => (Verdict::Fail, Some(v), d),
            Ok(Out::NotRun(d)) => (Verdict::NotRun, None, d),
            Err(p) => (Verdict::Fail, None, format!("panicked: {}", panic_text(p))),
        };
        let c = Check {
            group,
            name: name.to_string(),
            verdict,
            measured,
            tolerance: if verdict == Verdict::NotRun {
                None
            } else {
                Some(tolerance)
            },
            unit,
            cmp,
            detail,
            seconds,
        };
        c.print();
        self.checks.push(c);
    }

    /// Record a check that was not run, without a body.
    pub fn not_run(&mut self, group: &'static str, name: &str, reason: &str) {
        self.run(group, name, "", Tol::AtMost(0.0), || {
            Out::NotRun(reason.to_string())
        });
    }

    pub fn count(&self, v: Verdict) -> usize {
        self.checks.iter().filter(|c| c.verdict == v).count()
    }
}

fn fmt_num(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e-3 && v.abs() < 1e6 {
        format!("{v:.6}")
    } else {
        format!("{v:.3e}")
    }
}

impl Check {
    pub fn print(&self) {
        match (self.verdict, self.measured, self.tolerance) {
            (Verdict::NotRun, _, _) => println!(
                "{:<8}{}.{}  {}",
                self.verdict.word(),
                self.group,
                self.name,
                self.detail
            ),
            (v, m, t) => println!(
                "{:<8}{}.{}  measured {} {} tolerance {} {} {} ({:.2}s)  {}",
                v.word(),
                self.group,
                self.name,
                m.map_or("n/a".to_string(), fmt_num),
                self.unit,
                self.cmp,
                t.map_or("n/a".to_string(), fmt_num),
                self.unit,
                self.seconds,
                self.detail
            ),
        }
    }
}

/// Distance in representable f32 values (ulp) between `a` and `b`; `u64::MAX` if either is NaN.
pub fn ulp_dist(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    let key = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    };
    (key(a) - key(b)).unsigned_abs()
}

/// Max ulp distance over two equally long slices.
pub fn max_ulp(a: &[f32], b: &[f32]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| ulp_dist(x, y))
        .max()
        .unwrap_or(0)
}

/// `‖a − b‖₂ / max(‖a‖₂, ‖b‖₂, floor)` in f64: the norm-relative difference of two vectors.
pub fn l2_rel(a: &[f64], b: &[f64]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += (x - y) * (x - y);
        na += x * x;
        nb += y * y;
    }
    if d.is_nan() {
        return f64::NAN;
    }
    d.sqrt() / na.sqrt().max(nb.sqrt()).max(1e-30)
}

pub fn l2_rel32(a: &[f32], b: &[f32]) -> f64 {
    let a: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    let b: Vec<f64> = b.iter().map(|&x| f64::from(x)).collect();
    l2_rel(&a, &b)
}

/// Run `cmd args` and return trimmed stdout, or `"unknown"`.
pub fn cmd_out(cmd: &str, args: &[&str]) -> String {
    std::process::Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

/// The JSON evidence file the promotion controller reads for its "training correctness" gate.
pub fn report_json(suite: &Suite, args: &[String], total_seconds: f64) -> serde_json::Value {
    use serde_json::json;
    let checks: Vec<_> = suite
        .checks
        .iter()
        .map(|c| {
            json!({
                "group": c.group,
                "name": c.name,
                "verdict": c.verdict.word(),
                "measured": c.measured,
                "tolerance": c.tolerance,
                "unit": c.unit,
                "comparison": c.cmp,
                "seconds": c.seconds,
                "detail": c.detail,
            })
        })
        .collect();
    let failed = suite.count(Verdict::Fail);
    let passed = suite.count(Verdict::Pass);
    let not_run: Vec<_> = suite
        .checks
        .iter()
        .filter(|c| c.verdict == Verdict::NotRun)
        .map(|c| json!({"name": format!("{}.{}", c.group, c.name), "reason": c.detail}))
        .collect();
    let dirty = !cmd_out("git", &["status", "--porcelain", "--untracked-files=no"]).is_empty();
    json!({
        "qualification_version": QUALIFICATION_VERSION,
        "all_passed": failed == 0 && passed > 0,
        "all_passed_scope": "every check that was run passed; NOT RUN checks are listed in not_run and are never counted as passes (complete is false while any exist)",
        "complete": failed == 0 && not_run.is_empty() && passed > 0,
        "passed": passed,
        "failed": failed,
        "not_run_count": not_run.len(),
        "not_run": not_run,
        "commit": cmd_out("git", &["rev-parse", "HEAD"]),
        "dirty_tracked_files": dirty,
        "toolchain": cmd_out("rustc", &["--version"]),
        "flags": {
            "rustflags_env": std::env::var("RUSTFLAGS").unwrap_or_default(),
            "cfg_target_feature_avx2": cfg!(target_feature = "avx2"),
            "cfg_target_feature_fma": cfg!(target_feature = "fma"),
            "matmul_kernel": if cfg!(all(target_arch = "x86_64", target_feature = "fma")) { "avx2+fma intrinsics" } else { "portable mul_add fallback" },
            "debug_assertions": cfg!(debug_assertions),
            "args": args,
        },
        "threads": std::thread::available_parallelism().map_or(0, |n| n.get()),
        "seconds": total_seconds,
        "checks": checks,
    })
}

/// FNV-1a 64 — a fingerprint for "is this the same model", not a security hash.
pub fn fnv64(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h = (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
