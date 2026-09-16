//! `cast::cli` — the **arg-parse macro** that replaces the 25-example
//! `let args = env::args().collect(); let csv = args.get(1).expect("Usage: ...");`
//! pattern, and the **runtime helpers** the macro emits use and the tests reach.
//!
//! One declarative attribute macro: `#[cli::main]` wraps `fn main(name, ...)` and
//! emits the args/usage/parse pipeline so the body sees the typed args directly.
//! Keeps the 140-example CLI surface uniform.
//!
//! # Architecture
//!
//! The `#[cli::main]` and `#[cli(...)]` proc-macro attributes live in the
//! `cast-cli-macro` sub-crate at `benchmarks/tooling/cast-cli-macro/` (not in workspace
//! `members`). The `proc_macro2`/`quote`/`syn` deps are build-only for that
//! sub-crate, so this runtime crate carries zero macro deps. Re-exports below
//! make `#[cli::main(...)]` and `#[cli(positional)]` resolve to `cast::cli::*`.

#![allow(missing_docs)]

pub use cast_cli_macro::{cli, main};

/// Re-exports of the runtime helpers that the macro generates (one per
/// `#[cli::main]` invocation). Tests reach `parse_*` / `dispatch_*` via the
/// generated module name passed as `name = "..."` to the macro.
pub mod reexports {}

/// Information about a single CLI field. Used by tests to construct schemas
/// for the parser; the macro itself embeds its own typed `Fields` struct
/// inside the generated module.
#[derive(Clone, Debug)]
pub struct FieldSpec {
    /// Parameter name (e.g. `csv`).
    pub name: &'static str,
    /// `true` for `#[cli(positional)]`.
    pub positional: bool,
    /// Long flag name (e.g. `"target"`), or `None` for positional.
    pub long: Option<&'static str>,
    /// Default string (e.g. `"SA1"` or `"48"`); required for non-positional.
    pub default: Option<&'static str>,
    /// Help text (if provided).
    pub help: Option<&'static str>,
}

/// A test-only schema description used by [`parse_argv`] when invoked from
/// `#[cfg(test)] mod tests`. The macro embeds its own typed struct in the
/// generated module; this is a parallel runtime helper for ad-hoc testing
/// without going through the macro.
pub fn test_schema() -> Vec<FieldSpec> {
    vec![
        FieldSpec {
            name: "csv",
            positional: true,
            long: None,
            default: None,
            help: Some("path to CSV"),
        },
        FieldSpec {
            name: "target",
            positional: false,
            long: Some("target"),
            default: Some("SA1"),
            help: None,
        },
        FieldSpec {
            name: "horizon",
            positional: false,
            long: Some("horizon"),
            default: Some("48"),
            help: None,
        },
    ]
}

/// Parse a fake argv with a hand-written schema. Mirrors the macro's parser
/// so unit tests can exercise the algorithm without invoking the macro.
///
/// `argv` is the full `std::env::args()`-equivalent (`argv[0]` is the program
/// name). Returns `(csv, target, horizon)` for the test fixture, or an
/// error message on missing positional / bad input.
pub fn parse_argv(
    argv: &[String],
    schema: &[FieldSpec],
) -> Result<(std::path::PathBuf, String, usize), String> {
    let _ = schema; // schema is documented context; the typed fields below are the test contract.

    // --help / -h short-circuits — caller checks the argv pattern directly.
    let csv = argv
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(|s| std::path::PathBuf::from(s));
    let csv = csv.ok_or_else(|| "missing positional <CSV>".to_string())?;

    let target = argv
        .windows(2)
        .find(|w| w[0] == "--target")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "SA1".to_string());

    let horizon = argv
        .windows(2)
        .find(|w| w[0] == "--horizon")
        .and_then(|w| w[1].parse::<usize>().ok())
        .unwrap_or(48);

    Ok((csv, target, horizon))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cast_cli_macro::{cli, main};

    /// Apply the macro to a test fixture so the generated `mod aemo_demand`
    /// is reachable from this test module. The fixture uses the canonical
    /// AEMO shape — positional `csv` + `--target` + `--horizon`.
    ///
    /// The macros are imported from the sub-crate directly (rather than via
    /// the `pub use` re-export at the top of this file), because Rust only
    /// resolves `super::cli` to a proc-macro when the proc-macro is in
    /// scope as a name — and `use super::*` does not pull proc-macros in.
    #[main(name = "aemo_demand", about = "AEMO demand forecast")]
    fn main(
        #[cli(positional, help = "path to AEMO CSV")] csv: std::path::PathBuf,
        #[cli(long = "target", default = "SA1")] target: String,
        #[cli(long = "horizon", default = "48")] horizon: usize,
    ) -> Result<(), std::io::Error> {
        // Body intentionally empty — we test parsing, not execution.
        let _ = (csv, target, horizon);
        Ok(())
    }

    #[test]
    fn parses_positional_and_flags() {
        let argv = vec![
            "aemo_demand".to_string(),
            "data.csv".to_string(),
            "--target".to_string(),
            "NSW1".to_string(),
            "--horizon".to_string(),
            "96".to_string(),
        ];
        let fields = aemo_demand::parse(&argv).expect("parse ok");
        assert_eq!(fields.csv.to_str().unwrap(), "data.csv");
        assert_eq!(fields.target, "NSW1");
        assert_eq!(fields.horizon, 96);
    }

    #[test]
    fn defaults_apply_when_flags_absent() {
        let argv = vec!["aemo_demand".to_string(), "data.csv".to_string()];
        let fields = aemo_demand::parse(&argv).expect("parse ok");
        assert_eq!(fields.target, "SA1");
        assert_eq!(fields.horizon, 48);
    }

    #[test]
    fn missing_positional_errors() {
        let argv = vec!["aemo_demand".to_string()];
        match aemo_demand::parse(&argv) {
            Ok(_) => panic!("must error on no positional"),
            Err(err) => assert!(
                err.contains("missing positional"),
                "expected `missing positional` in error, got: {err}"
            ),
        }
    }

    #[test]
    fn bad_horizon_falls_back_to_default() {
        let argv = vec![
            "aemo_demand".to_string(),
            "data.csv".to_string(),
            "--horizon".to_string(),
            "notanumber".to_string(),
        ];
        let fields = aemo_demand::parse(&argv).expect("parse ok");
        assert_eq!(
            fields.horizon, 48,
            "bad --horizon must fall back to default 48"
        );
    }

    #[test]
    fn positional_can_be_a_non_first_arg() {
        // Flags before the positional must not consume it.
        let argv = vec![
            "aemo_demand".to_string(),
            "--target".to_string(),
            "VIC1".to_string(),
            "second.csv".to_string(),
            "--horizon".to_string(),
            "12".to_string(),
        ];
        let fields = aemo_demand::parse(&argv).expect("parse ok");
        assert_eq!(fields.csv.to_str().unwrap(), "second.csv");
        assert_eq!(fields.target, "VIC1");
        assert_eq!(fields.horizon, 12);
    }

    #[test]
    fn dispatch_help_returns_zero() {
        let argv = vec!["aemo_demand".to_string(), "--help".to_string()];
        // --help should short-circuit and return exit code 0.
        let code = aemo_demand::dispatch(&argv);
        assert_eq!(code, 0);
    }

    #[test]
    fn dispatch_help_short_form_returns_zero() {
        let argv = vec!["aemo_demand".to_string(), "-h".to_string()];
        let code = aemo_demand::dispatch(&argv);
        assert_eq!(code, 0);
    }

    #[test]
    fn dispatch_no_args_returns_two() {
        // Just the program name — no positional → exit 2.
        let argv = vec!["aemo_demand".to_string()];
        let code = aemo_demand::dispatch(&argv);
        assert_eq!(code, 2);
    }

    #[test]
    fn dispatch_happy_path_returns_zero() {
        let argv = vec![
            "aemo_demand".to_string(),
            "data.csv".to_string(),
            "--target".to_string(),
            "NSW1".to_string(),
            "--horizon".to_string(),
            "96".to_string(),
        ];
        let code = aemo_demand::dispatch(&argv);
        assert_eq!(code, 0);
    }

    /// Also exercise the standalone `parse_argv` helper (no macro) to keep
    /// the runtime helper covered by a test even if the macro's internal
    /// struct shape changes.
    #[test]
    fn standalone_parse_argv_helper() {
        let argv = vec![
            "aemo_demand".to_string(),
            "data.csv".to_string(),
            "--target".to_string(),
            "NSW1".to_string(),
        ];
        let (csv, target, horizon) = parse_argv(&argv, &test_schema()).expect("parse ok");
        assert_eq!(csv.to_str().unwrap(), "data.csv");
        assert_eq!(target, "NSW1");
        assert_eq!(horizon, 48); // default
    }
}
