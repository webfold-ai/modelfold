//! Check 7: failure injection. For every persisted format, truncate a file at many byte offsets, flip one byte
//! at many positions, append a byte, and delete each file of a multi-file checkpoint; the loader must return an
//! error (or, where the damaged byte carries nothing, the identical model) and must never panic, abort or hand
//! back a different model.
//!
//! Each case runs in a CHILD PROCESS (`qualify __case FMT CANDIDATE_DIR FIRST_FILE WANT_FINGERPRINT`) with a 3 GiB address-space
//! cap and a timeout, so a corrupt header that asks for terabytes, an abort, or a hang is a recorded outcome and
//! not the end of the suite. A panic is caught in the child and reported as such.

use super::artifacts::{load_fp, load_path, materialize, pristine, FORMATS};
use super::harness::{Out, Suite, Tol};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Violations tolerated: none. A loader that panics, aborts, hangs, or returns a model that differs from the
/// saved one without saying so has failed the contract, whatever the cause of the damage.
const INJECT_VIOLATIONS: f64 = 0.0;
/// One case's wall-clock limit before it is recorded as a hang.
const CASE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Truncate,
    Flip,
    Append,
    Delete,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    Err,
    Same,
    Diff,
    Panic,
    Crash,
    Hang,
}

struct Case {
    kind: Kind,
    file: usize,
    at: usize,
    out: Outcome,
}

/// The child half: load the candidate with the format's own loader, compare its fingerprint with the pristine one
/// the parent passed (`want_hex`), and print what happened.
pub fn child(fmt: &str, cand_dir: &str, first: &str, want_hex: &str) -> ! {
    // cap the address space so a corrupt header that requests a huge allocation fails fast instead of thrashing
    let lim = libc::rlimit {
        rlim_cur: 3 << 30,
        rlim_max: 3 << 30,
    };
    unsafe {
        libc::setrlimit(libc::RLIMIT_AS, &lim);
    }
    std::panic::set_hook(Box::new(|_| {}));
    let files = vec![(first.to_string(), Vec::new())];
    let want = u64::from_str_radix(want_hex, 16).unwrap_or(0);
    let cp = load_path(fmt, Path::new(cand_dir), &files);
    let r = std::panic::catch_unwind(|| load_fp(fmt, &cp));
    match r {
        Ok(Err(e)) => println!("ERR {}", e.chars().take(80).collect::<String>()),
        Ok(Ok(h)) if h == want => println!("SAME"),
        Ok(Ok(_)) => println!("DIFF"),
        Err(_) => println!("PANIC"),
    }
    std::process::exit(0)
}

fn run_case(fmt: &str, cdir: &Path, first: &str, want: u64) -> Outcome {
    let exe = std::env::current_exe().unwrap();
    let mut ch = Command::new(exe)
        .args([
            "__case",
            fmt,
            cdir.to_str().unwrap(),
            first,
            &format!("{want:x}"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    loop {
        match ch.try_wait().unwrap() {
            Some(st) => {
                let mut s = String::new();
                if let Some(mut o) = ch.stdout.take() {
                    std::io::Read::read_to_string(&mut o, &mut s).ok();
                }
                return if !st.success() {
                    Outcome::Crash
                } else if s.starts_with("ERR") {
                    Outcome::Err
                } else if s.starts_with("SAME") {
                    Outcome::Same
                } else if s.starts_with("DIFF") {
                    Outcome::Diff
                } else if s.starts_with("PANIC") {
                    Outcome::Panic
                } else {
                    Outcome::Crash
                };
            }
            None if t0.elapsed() > CASE_TIMEOUT => {
                ch.kill().ok();
                ch.wait().ok();
                return Outcome::Hang;
            }
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    }
}

/// Truncation offsets: the header region densely, then fractions of the file, then just short of the end.
fn trunc_points(len: usize) -> Vec<usize> {
    let mut v: Vec<usize> = vec![0, 1, 3, 4, 7, 8, 11, 16, 27, 28, 29, 40, 47, 48, 64];
    for f in [1usize, 2, 3, 4, 5, 6, 7] {
        v.push(len * f / 8);
    }
    v.extend([
        len.saturating_sub(9),
        len.saturating_sub(8),
        len.saturating_sub(5),
        len.saturating_sub(1),
    ]);
    v.retain(|&x| x < len);
    v.sort_unstable();
    v.dedup();
    v
}

/// Flip positions: every byte of the first 48 (magic and geometry words), then spread through the body, then the
/// last four bytes.
fn flip_points(len: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..48.min(len)).collect();
    for i in 1..=24usize {
        v.push(48 + (len.saturating_sub(52)) * i / 25);
    }
    v.extend((len.saturating_sub(4))..len);
    v.retain(|&x| x < len);
    v.sort_unstable();
    v.dedup();
    v
}

fn tally(cases: &[Case], pred: impl Fn(&Case) -> bool, outs: &[Outcome]) -> usize {
    cases
        .iter()
        .filter(|c| pred(c) && outs.contains(&c.out))
        .count()
}

pub fn inject(s: &mut Suite) {
    let root = std::env::temp_dir().join(format!("qualify-inject-{}", std::process::id()));
    for fmt in FORMATS {
        let files = pristine(fmt);
        let pdir = root.join(fmt).join("pristine");
        let cdir = root.join(fmt).join("cand");
        materialize(&pdir, &files);
        let want =
            load_fp(fmt, &load_path(fmt, &pdir, &files)).expect("the pristine artifact must load");
        let mut cases: Vec<Case> = Vec::new();
        let t_fmt = Instant::now();
        for (fi, (_, bytes)) in files.iter().enumerate() {
            let mut run = |kind: Kind, at: usize, mutated: Option<Vec<u8>>| {
                // candidate = pristine with file `fi` replaced (or removed)
                let mut c = files.clone();
                match mutated {
                    Some(b) => c[fi].1 = b,
                    None => {
                        c.remove(fi);
                    }
                }
                materialize(&cdir, &c);
                let out = run_case(fmt, &cdir, &files[0].0, want);
                cases.push(Case {
                    kind,
                    file: fi,
                    at,
                    out,
                });
            };
            for at in trunc_points(bytes.len()) {
                run(Kind::Truncate, at, Some(bytes[..at].to_vec()));
            }
            for at in flip_points(bytes.len()) {
                let mut b = bytes.clone();
                b[at] ^= 0x01;
                run(Kind::Flip, at, Some(b));
            }
            let mut b = bytes.clone();
            b.push(0x5a);
            run(Kind::Append, bytes.len(), Some(b));
            if files.len() > 1 {
                run(Kind::Delete, 0, None);
            }
        }
        std::fs::remove_dir_all(root.join(fmt)).ok();
        let took = t_fmt.elapsed().as_secs_f64();

        let all = |_: &Case| true;
        let crash = tally(
            &cases,
            all,
            &[Outcome::Panic, Outcome::Crash, Outcome::Hang],
        );
        let silent = tally(&cases, all, &[Outcome::Diff]);
        let n = cases.len();
        let by = |k: Kind, o: &[Outcome]| tally(&cases, |c| c.kind == k, o);
        let breakdown = format!(
            "{n} cases ({took:.1}s) over {} file(s): truncate {} (err {}), flip {} (err {}, same {}), append {} (err {}, same {}){}",
            files.len(),
            by(Kind::Truncate, &[Outcome::Err, Outcome::Same, Outcome::Diff, Outcome::Panic, Outcome::Crash, Outcome::Hang]),
            by(Kind::Truncate, &[Outcome::Err]),
            by(Kind::Flip, &[Outcome::Err, Outcome::Same, Outcome::Diff, Outcome::Panic, Outcome::Crash, Outcome::Hang]),
            by(Kind::Flip, &[Outcome::Err]),
            by(Kind::Flip, &[Outcome::Same]),
            by(Kind::Append, &[Outcome::Err, Outcome::Same, Outcome::Diff, Outcome::Panic, Outcome::Crash, Outcome::Hang]),
            by(Kind::Append, &[Outcome::Err]),
            by(Kind::Append, &[Outcome::Same]),
            if files.len() > 1 {
                format!(", delete-a-file {} (err {})", by(Kind::Delete, &[Outcome::Err, Outcome::Same, Outcome::Diff, Outcome::Panic, Outcome::Crash, Outcome::Hang]), by(Kind::Delete, &[Outcome::Err]))
            } else {
                String::new()
            }
        );
        let list = |outs: &[Outcome]| -> String {
            let mut v: Vec<String> = cases
                .iter()
                .filter(|c| outs.contains(&c.out))
                .take(6)
                .map(|c| format!("{:?}@file{}:{}={:?}", c.kind, c.file, c.at, c.out))
                .collect();
            if v.len() == 6 {
                v.push("...".into());
            }
            v.join(" ")
        };
        let (crash_list, silent_list) = (
            list(&[Outcome::Panic, Outcome::Crash, Outcome::Hang]),
            list(&[Outcome::Diff]),
        );
        s.run("inject", &format!("{fmt}.never_panics_aborts_or_hangs"), "cases", Tol::AtMost(INJECT_VIOLATIONS), || {
            Out::Measured(crash as f64, format!("{breakdown}; crashes (panic/abort/hang, incl. a huge allocation under the 3 GiB cap): {crash_list}"))
        });
        // An OLD-version file has no checksum, so a flipped payload byte that leaves the structure intact cannot be
        // told from valid data: for those rows the different-model count is a documented ceiling (the number
        // measured when the check was written), not zero, and a regression past it fails.
        let ceiling = legacy_silent_ceiling(fmt);
        let name = if ceiling.is_some() {
            format!("{fmt}.silent_different_model_cases_without_a_checksum")
        } else {
            format!("{fmt}.never_loads_a_different_model")
        };
        s.run("inject", &name, "cases", Tol::AtMost(ceiling.unwrap_or(INJECT_VIOLATIONS)), || {
            Out::Measured(silent as f64, format!("{n} cases; loader returned Ok with a model that differs from the saved one: {silent_list}"))
        });
    }
    std::fs::remove_dir_all(&root).ok();
    let _: Option<PathBuf> = None;
}

/// The different-model cases measured for an OLD-version format (`None` for a current one, which must be 0).
/// Each is a payload byte flip (or a cut at an offset that leaves a whole shorter structure) that no
/// structural check can see; raising one of these numbers is a regression in the loader's validation.
fn legacy_silent_ceiling(fmt: &str) -> Option<f64> {
    match fmt {
        "nsd_v1" => Some(49.0),
        "countlm_seed_v1" => Some(0.0),
        "token_seed_v2" => Some(51.0),
        "flm_v2" => Some(50.0),
        "ledger_v1" => Some(56.0),
        "fold_blob_v1" => Some(59.0),
        _ => None,
    }
}
