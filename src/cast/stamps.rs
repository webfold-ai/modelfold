//! The **system of context** — calendar facts and per-domain ontology → context stamp vectors.
//!
//! `plantfold` discards the timestamp column (`let (header, series, _stamps) = harness::load_csv(...)`)
//! and never loads per-domain regime facts, so the fold is blind to "this is hour 3 of a weekday in
//! the week before Christmas" or "this is a Light-Load steel shift". This module wires the EXISTING
//! stamp primitives — [`crate::cast::harness::stamp_of`] (date+time parser) — plus a tiny ontology
//! loader, so plantfold can pass real context stamps to [`crate::cast::harness::fit_fold`] /
//! [`crate::cast::model::anomaly_scores`].
//!
//! The model consumes stamps positionally: `stamps[t]` is one `Vec<u32>` whose entries are field
//! values, and [`CastFold::stamp_tok`](crate::cast::model::CastFold::stamp_tok)`(field, value)`
//! maps `(field_index, value)` to a token. So fields are positional — field 0 is the first calendar
//! fact (month), etc. [`merge`] concatenates the calendar fields (from [`calendar_stamps`]) with the
//! ontology fields (from [`ontology_stamps`]) per row, calendar first — matching that contract.
//!
//! ## Ontology format
//!
//! `modelfold` does **not** depend on `serde_json` (adding one is forbidden by the task), so the
//! ontology is a deliberately tiny **line-based** text format — no parser dependency, no quoting:
//!
//! ```text
//! # comments and blank lines are ignored
//! domain: steel
//! fact load = Load_Type
//! fact shift = Shift
//! ```
//!
//! Each `fact` line names one discrete regime column to project: `fact <name> = <csv column>`.
//! [`ontology_stamps`] finds that column in the header and quantizes its values into enum indices by
//! order of first appearance (first-seen value → 0, next new value → 1, …).

#![forbid(unsafe_code)]

use crate::cast::harness::stamp_of;
use apeiron::map::hashtrinity::{FoldExt, Table};

/// One discrete regime column to project into a stamp field.
///
/// `column` is matched case-insensitively against the CSV header; its values are quantized to enum
/// indices (first occurrence → 0). `name` is informational (the human fact name, e.g. `"load"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntologyFact {
    /// Human-readable fact name (e.g. `"load"`, `"shift"`).
    pub name: String,
    /// The CSV header column whose values define this discrete regime (e.g. `"Load_Type"`).
    pub column: String,
}

/// A per-domain ontology: a domain label plus its discrete regime facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ontology {
    /// The domain this ontology describes (e.g. `"steel"`, `"maritime"`).
    pub domain: String,
    /// The discrete regime facts, in projection order (field index = position here among resolved
    /// facts).
    pub facts: Vec<OntologyFact>,
}

/// Load an [`Ontology`] from the line-based text format documented at the module root.
///
/// Returns `None` only if the file cannot be read; a readable but empty file yields an [`Ontology`]
/// with an empty `domain` and no `facts` (graceful — never panics).
#[must_use]
pub fn load_ontology(path: &str) -> Option<Ontology> {
    let text = std::fs::read_to_string(path).ok()?;
    Some(parse_ontology(&text))
}

/// Parse the line-based ontology text (see module docs for the grammar).
fn parse_ontology(text: &str) -> Ontology {
    let mut domain = String::new();
    let mut facts = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("domain:") {
            domain = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("domain") {
            // tolerate `domain : x` and `domain x`
            let rest = rest.trim_start_matches(|c: char| c == ':' || c.is_whitespace());
            domain = rest.to_string();
        } else {
            let mut it = line.split_whitespace();
            if it.next() == Some("fact") {
                let rest: String = it.collect::<Vec<_>>().join(" ");
                if let Some(eq) = rest.find('=') {
                    let name = rest[..eq].trim().to_string();
                    let column = rest[eq + 1..].trim().to_string();
                    if !name.is_empty() && !column.is_empty() {
                        facts.push(OntologyFact { name, column });
                    }
                }
            }
        }
    }
    Ontology { domain, facts }
}

/// Build per-row calendar stamp vectors from the timestamp column.
///
/// Each string is parsed robustly; accepted surfaces:
/// - ISO `2023-01-02 03:04:05` (space-separated) and `2023-01-02T03:04:05` (T-separated),
/// - `2023-01-02 03:04` (seconds optional),
/// - date-only `2023-01-02` (treated as midnight → hour 0),
/// - unix seconds (a bare integer, e.g. `1672632245`).
///
/// For any date+time surface the result is exactly [`stamp_of`]`(date, time)` — `[month, day, hour]`
/// — so this stays byte-consistent with the harness's own stamp builder. An unparseable string
/// yields an empty `Vec` for that row (graceful — never panics).
#[must_use]
pub fn calendar_stamps(stamps_text: &[String]) -> Vec<Vec<u32>> {
    stamps_text.iter().map(|s| calendar_one(s)).collect()
}

/// Parse one timestamp string into calendar fields, or `[]` if unparseable.
fn calendar_one(s: &str) -> Vec<u32> {
    let s = s.trim();
    if s.is_empty() {
        return Vec::new();
    }
    // Bare integer → unix seconds → civil date.
    if let Ok(secs) = s.parse::<i64>() {
        return unix_stamp(secs);
    }
    // Split date / time on the first 'T' or space (T- or space-separated ISO).
    let (date, time) = match s.find(|c: char| c == 'T' || c == ' ') {
        Some(idx) => (s[..idx].trim(), s[idx + 1..].trim()),
        None => (s, ""), // date-only
    };
    // Gate on a Y-M-D shape so junk falls through to `[]` rather than feeding stamp_of garbage.
    let mut dp = date.split('-');
    let y = dp.next().and_then(|x| x.parse::<i32>().ok());
    let m = dp.next().and_then(|x| x.parse::<u32>().ok());
    let d = dp.next().and_then(|x| x.parse::<u32>().ok());
    match (y, m, d) {
        (Some(_), Some(_), Some(_)) => stamp_of(date, time),
        _ => Vec::new(),
    }
}

/// Unix seconds → `[month, day, hour]` via Howard Hinnant's civil-from-days algorithm (no float).
fn unix_stamp(secs: i64) -> Vec<u32> {
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400); // seconds-of-day, [0, 86_400)
    let hh = (sod / 3600) as u32;
    let (_, mo, da) = civil_from_days(days);
    vec![mo.min(63), da.min(63), hh.min(63)]
}

/// `days_since_epoch` (1970-01-01 = 0) → `(year, month, day)` — Hinnant's closed-form civil calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146_096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Project the ontology's discrete regime facts onto the data columns, per row.
///
/// For each fact whose `column` is found in `header` (case-insensitive), that column's values are
/// quantized into enum indices by order of first appearance (first-seen value → 0, the next new
/// value → 1, …). Each row's output `Vec` holds one field per **resolved** fact, in `facts` order;
/// facts whose column is missing are skipped. Rows are aligned to `cols[0]`'s length.
///
/// The enum-assignment map is built with `apeiron`'s `index_by` collector (no `HashMap`), per
/// the fold substrate rule.
#[must_use]
pub fn ontology_stamps(ontology: &Ontology, header: &[String], cols: &[Vec<f64>]) -> Vec<Vec<u32>> {
    let n = cols.first().map_or(0, |c| c.len());
    // One per-row field vector per resolved fact, in order.
    let mut fact_cols: Vec<Vec<u32>> = Vec::new();
    for fact in &ontology.facts {
        let Some(idx) = header
            .iter()
            .position(|h| h.eq_ignore_ascii_case(&fact.column))
        else {
            continue; // column missing → skip this fact
        };
        let Some(col) = cols.get(idx) else { continue };
        if col.len() < n {
            continue; // ragged column → skip rather than truncate silently
        }
        fact_cols.push(enum_ranks(&col[..n]));
    }
    // Transpose: row t = [fact0[t], fact1[t], …].
    let mut out: Vec<Vec<u32>> = (0..n)
        .map(|_| Vec::with_capacity(fact_cols.len()))
        .collect();
    for fc in &fact_cols {
        for (t, &v) in fc.iter().enumerate() {
            out[t].push(v);
        }
    }
    out
}

/// Quantize a column into first-appearance enum indices: first-seen value → 0, next new → 1, …
///
/// Uses `apeiron::map::hashtrinity::Table` for the membership set and `FoldExt::index_by` for the value→rank map
/// (the fold substrate — no `HashMap`/`HashSet`).
fn enum_ranks(col: &[f64]) -> Vec<u32> {
    // Distinct values in first-appearance order (membership via Table::mark / Table::has).
    let mut seen: Table<u64, bool> = Table::new();
    let mut distinct: Vec<u64> = Vec::new();
    for &v in col {
        let k = v.to_bits(); // u64 key: Eq + Coord, NaN folds to one bucket
        if !seen.has(&k) {
            seen.mark(k);
            distinct.push(k);
        }
    }
    // value → rank (distinct, so last-write == first-write == correct rank).
    let to_rank: Table<u64, u32> = distinct
        .into_iter()
        .enumerate()
        .index_by(|(i, k): (usize, u64)| (k, i as u32));
    col.iter()
        .map(|&v| *to_rank.get(&v.to_bits()).unwrap_or(&0))
        .collect()
}

/// Row-wise field concatenation: `a`'s fields first, then `b`'s, per row.
///
/// Calendar stamps (from [`calendar_stamps`]) and ontology stamps (from [`ontology_stamps`]) are
/// merged this way to satisfy the positional-field contract — calendar fields occupy the low field
/// indices, ontology fields the high ones. Output length is `max(a.len(), b.len())`; a missing row
/// on either side contributes no fields for that row.
#[must_use]
pub fn merge(a: Vec<Vec<u32>>, b: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
    let len = a.len().max(b.len());
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let mut row = a.get(i).cloned().unwrap_or_default();
        if let Some(br) = b.get(i) {
            row.extend_from_slice(br);
        }
        out.push(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::harness::stamp_of;

    /// Test 1: space-separated ISO parses to exactly what the harness's `stamp_of` produces.
    #[test]
    fn calendar_matches_harness_stamp_of() {
        let s = calendar_stamps(&["2023-01-02 03:04:05".to_string()]);
        assert_eq!(s, vec![vec![1, 2, 3]]);
        // Byte-consistent with the harness primitive (the contract plantfold relies on).
        assert_eq!(s[0], stamp_of("2023-01-02", "03:04:05"));
    }

    /// Test 2: date-only and T-separated variants parse to the same calendar facts as the
    /// space-separated form.
    #[test]
    fn calendar_variants_agree() {
        let date_only = calendar_stamps(&["2023-01-02".to_string()])[0].clone();
        let midnight = calendar_stamps(&["2023-01-02 00:00:00".to_string()])[0].clone();
        assert_eq!(date_only, midnight);
        assert_eq!(date_only, vec![1, 2, 0]); // Mon Jan 2 2023, midnight
        let tsep = calendar_stamps(&["2023-01-02T03:04:05".to_string()])[0].clone();
        let space = calendar_stamps(&["2023-01-02 03:04:05".to_string()])[0].clone();
        assert_eq!(tsep, space);
        // Seconds-optional also agrees.
        let nosec = calendar_stamps(&["2023-01-02 03:04".to_string()])[0].clone();
        assert_eq!(nosec, vec![1, 2, 3]);
    }

    /// Test 3: an unparseable string yields an empty row (no panic); mixed rows are independent.
    #[test]
    fn calendar_unparseable_is_empty() {
        let s = calendar_stamps(&["garbage!!!".to_string()]);
        let empty: Vec<Vec<u32>> = vec![vec![]];
        assert_eq!(s, empty);
        let mixed = calendar_stamps(&[
            "2023-01-02 03:04:05".to_string(),
            "nope".to_string(),
            "".to_string(),
        ]);
        let mixed_exp: Vec<Vec<u32>> = vec![vec![1, 2, 3], vec![], vec![]];
        assert_eq!(mixed, mixed_exp);
    }

    /// A bare unix-seconds value round-trips to the right civil calendar fields.
    #[test]
    fn calendar_unix_seconds() {
        // 1672628645 = 2023-01-02 03:04:05 UTC → month 1, day 2, hour 3.
        let s = calendar_stamps(&["1672628645".to_string()])[0].clone();
        assert_eq!(s, vec![1, 2, 3]);
    }

    /// Test 4a: line-based ontology parses to the right structure.
    #[test]
    fn ontology_parses() {
        let o = parse_ontology("domain: steel\nfact load = Load_Type\nfact shift = Shift\n");
        assert_eq!(o.domain, "steel");
        assert_eq!(
            o.facts,
            vec![
                OntologyFact {
                    name: "load".into(),
                    column: "Load_Type".into()
                },
                OntologyFact {
                    name: "shift".into(),
                    column: "Shift".into()
                },
            ]
        );
        // Comments and blank lines ignored; tolerant `domain :` form.
        let o2 = parse_ontology("# header\n\ndomain : retail\nfact holiday = Is_Holiday\n");
        assert_eq!(o2.domain, "retail");
        assert_eq!(o2.facts.len(), 1);
    }

    /// Test 4b: load_ontology reads a file (and None on a missing path).
    #[test]
    fn load_ontology_file() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("modelfold_stamps_onto_test.txt");
        std::fs::write(&path, "domain: steel\nfact load = Load_Type\n").unwrap();
        let o = load_ontology(path.to_str().unwrap()).expect("ontology loaded");
        assert_eq!(o.domain, "steel");
        assert_eq!(o.facts.len(), 1);
        assert_eq!(o.facts[0].column, "Load_Type");
        let _ = std::fs::remove_file(&path);
        assert!(load_ontology("/nonexistent/modelfold_stamps_no_such_file.txt").is_none());
    }

    /// Test 4c: ontology_stamps projects a discrete column to first-appearance enum indices.
    #[test]
    fn ontology_stamps_projects_discrete_column() {
        let header = vec!["val".to_string(), "Load_Type".to_string()];
        let cols = vec![
            vec![1.0, 2.0, 3.0, 4.0],     // ignored
            vec![10.0, 20.0, 10.0, 20.0], // discrete: 10→0, 20→1
        ];
        let onto = Ontology {
            domain: "steel".into(),
            facts: vec![OntologyFact {
                name: "load".into(),
                column: "Load_Type".into(),
            }],
        };
        let stamps = ontology_stamps(&onto, &header, &cols);
        assert_eq!(stamps, vec![vec![0], vec![1], vec![0], vec![1]]);
    }

    /// A missing column is skipped (no field emitted); case-insensitive header match works.
    #[test]
    fn ontology_stamps_skips_missing_column() {
        let header = vec!["Load_Type".to_string()];
        let cols = vec![vec![10.0, 20.0, 10.0]];
        let onto = Ontology {
            domain: "steel".into(),
            facts: vec![
                OntologyFact {
                    name: "load".into(),
                    column: "load_type".into(),
                }, // case differs
                OntologyFact {
                    name: "ghost".into(),
                    column: "Nonexistent".into(),
                }, // missing
            ],
        };
        let stamps = ontology_stamps(&onto, &header, &cols);
        // Only the case-insensitive match resolves → one field per row; ghost skipped.
        assert_eq!(stamps, vec![vec![0], vec![1], vec![0]]);
    }

    /// Test 5: merge concatenates fields per row and preserves length.
    #[test]
    fn merge_concatenates_per_row() {
        let a = vec![vec![1, 2], vec![3, 4]];
        let b = vec![vec![10], vec![20]];
        let m = merge(a, b);
        assert_eq!(m.len(), 2);
        assert_eq!(m, vec![vec![1, 2, 10], vec![3, 4, 20]]);
    }

    /// End-to-end: calendar ++ ontology merge feeds the positional-field contract.
    #[test]
    fn merge_calendar_with_ontology() {
        let cal = calendar_stamps(&[
            "2023-01-02 03:04:05".to_string(),
            "2023-01-02 04:04:05".to_string(),
        ]);
        let header = vec!["Load_Type".to_string()];
        let cols = vec![vec![10.0, 20.0]];
        let onto = Ontology {
            domain: "steel".into(),
            facts: vec![OntologyFact {
                name: "load".into(),
                column: "Load_Type".into(),
            }],
        };
        let ont = ontology_stamps(&onto, &header, &cols);
        let merged = merge(cal, ont);
        assert_eq!(merged, vec![vec![1, 2, 3, 0], vec![1, 2, 4, 1]]);
    }
}
