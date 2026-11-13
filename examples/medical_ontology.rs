//! **medical_ontology** — the FHIR/EMR/RSNA medical ontology applied to a synthetic vital-sign
//! dataset, mirroring the `ont` CLI workflow (`reflect` → `ingest` → `forecast` → action).
//!
//! The ontology lives in `bench_intl/MEDICAL_ONTOLOGY.json` (3 spaces — rsna_knee_mri, fhir_r4,
//! openemr — 11 code-system value_types, 14 object_types, 12 link_types, 2 action_types). This
//! example walks one clinical surface over it:
//!
//!   1. synthesize ~500 deterministic patient-visit rows (a tiny inline LCG — no data files);
//!   2. `ingest` them through the harness streaming reader (`load_csv`) — per-visit vitals,
//!      each column mapped to its LOINC code (the `loinc` value_type);
//!   3. build the ontology graph as `apeiron::map::hashtrinity::Table`s (Patient → Encounter, Encounter →
//!      Observation) with the `FoldExt` collectors, and aggregate the vital-sign distribution;
//!   4. `forecast` one vital (heart rate) per patient across visits — the trajectory — via the
//!      harness fold (`FoldGenome::seed()` → `Window::fit` → `fit_fold` → `eval_forecast`),
//!      MAE vs persistence;
//!   5. run the `flag_abnormality` action: flag patients whose *forecast* heart rate stays
//!      above 100 bpm across the 3-step horizon (the anomaly-detection surface).
//!
//! Run: `cargo run --release -p modelfold --example medical_ontology [--ontology <path>]`
//!
//! (The CSV is date,time-led — the harness `load_csv` stamp contract reads calendar fields from
//! columns 0/1; `study_id` is the Encounter id for this surface.)

#![forbid(unsafe_code)]

use apeiron::map::hashtrinity::{FoldExt, Table};
use modelfold::cast::harness::{eval_forecast, find_col, fit_fold, load_csv, FoldGenome, CLIP};
use modelfold::cast::model::Sampling;
use modelfold::cast::series::Window;
use wirefold::codec::syntax::{parse_surface, Atom, Surface, SyntaxTerm};

/// The vital columns of the clinical CSV, each mapped to its LOINC code (the `loinc` value_type).
/// LOINC: hr 8867-4, BP 8480-6 / 8462-4, temp 8310-5, SpO2 2708-6, weight 29463-7, height 8302-2.
const VITALS: [(&str, &str, &str, &str); 7] = [
    ("hr", "8867-4", "Heart rate", "bpm"),
    ("bp_sys", "8480-6", "Systolic blood pressure", "mmHg"),
    ("bp_dia", "8462-4", "Diastolic blood pressure", "mmHg"),
    ("temp", "8310-5", "Body temperature", "degC"),
    ("spo2", "2708-6", "Oxygen saturation", "%"),
    ("weight", "29463-7", "Body weight", "kg"),
    ("height", "8302-2", "Body height", "cm"),
];

const N_PATIENTS: usize = 46;
const DENSE_MIN: u64 = 12;
const DENSE_SPAN: u64 = 3;
const HR_THRESHOLD: f64 = 100.0;
const HORIZON: usize = 3;

/// A tiny deterministic LCG (the same constants the fold-genome tuner uses) — no `rand` crate.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0 >> 33
    }
}

/// Synthesize the vital-sign CSV and write it to `path`. Returns `(patient_id, first_row, end_row)`
/// boundaries so each patient's trajectory can be sliced straight out of the loaded columns.
fn gen_csv(path: &str, rng: &mut Lcg) -> Vec<(u32, usize, usize)> {
    let mut out = String::with_capacity(40 * 1024);
    out.push_str("date,time,study_id,patient_id,hr,bp_sys,bp_dia,temp,spo2,weight,height\n");
    let mut boundaries = Vec::new();
    let mut study: u32 = 0;
    let mut day: u64 = 0;
    // LOOP-EXEMPT: synthetic-data synthesis (per-patient vital generation), not a keyed lookup
    for p in 0..N_PATIENTS {
        let p = p as u32;
        // ~1/8 of patients are tachycardic at baseline — the anomaly surface for flag_abnormality.
        let tachy = rng.next() % 8 == 0;
        let base_hr: i64 = if tachy {
            101 + (rng.next() % 7) as i64
        } else {
            62 + (rng.next() % 30) as i64
        };
        // ~1/6 of patients are "sparse" (1-2 visits); the rest get 12-14 visits.
        let n_visits: u64 = if rng.next() % 6 == 0 {
            1 + rng.next() % 2
        } else {
            DENSE_MIN + rng.next() % DENSE_SPAN
        };
        let lo = study as usize;
        let mut prev = base_hr;
        for _ in 0..n_visits {
            let revert = (prev - base_hr) * 6 / 10; // mean reversion toward the patient baseline
            let hr = base_hr + revert + (rng.next() % 13) as i64 - 6;
            let bp_sys = 105 + rng.next() % 40;
            let bp_dia = 65 + rng.next() % 25;
            let temp = (365 + rng.next() % 16) as f64 / 10.0;
            let spo2 = 95 + rng.next() % 5;
            let weight = 60 + rng.next() % 45;
            let height = 150 + rng.next() % 35;
            let mo = 1 + (day / 28) % 12;
            let da = 1 + day % 28;
            out.push_str(&format!(
                "2025-{mo:02}-{da:02},09:30,{study},{p},{hr},{bp_sys},{bp_dia},{temp:.1},{spo2},{weight},{height}\n"
            ));
            prev = hr;
            study += 1;
            day += 21;
        }
        boundaries.push((p, lo, study as usize));
    }
    std::fs::write(path, out).expect("write temp vital-sign csv");
    boundaries
}

/// The `ontology_id` field of the ontology file.
fn onto_id(term: &SyntaxTerm) -> String {
    let SyntaxTerm::Bu(fields) = term else {
        return "medical".into();
    };
    fields
        .iter()
        .find(|(k, _)| k == "ontology_id")
        .and_then(|(_, v)| match v {
            SyntaxTerm::B(Atom::Str(s)) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "medical".into())
}

/// Collect every `<id_key>` inside the top-level `<key>` array — e.g. the `object_type_id`s of
/// `object_types`. Parsed straight off the file with `parse_surface`, exactly as `ont reflect` does.
fn onto_list(term: &SyntaxTerm, key: &str, id_key: &str) -> Vec<String> {
    let SyntaxTerm::Bu(fields) = term else {
        return vec![];
    };
    fields
        .iter()
        .filter(|(k, _)| k == key)
        .filter_map(|(_, v)| match v {
            SyntaxTerm::Fourth(items) => Some(items),
            _ => None,
        })
        .flat_map(|items| items.iter())
        .filter_map(|it| match it {
            SyntaxTerm::Bu(fs) => Some(fs),
            _ => None,
        })
        .flat_map(|fs| fs.iter())
        .filter(|(fk, _)| fk == id_key)
        .filter_map(|(_, fv)| match fv {
            SyntaxTerm::B(Atom::Str(s)) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    let onto_path = args
        .windows(2)
        .find(|w| w[0] == "--ontology")
        .and_then(|w| w[1].clone().into())
        .unwrap_or_else(|| format!("{home}/projects/fold/benchmarks/intl/MEDICAL_ONTOLOGY.json"));

    println!("# medical_ontology — FHIR/EMR ontology + vital-sign trajectory");

    let Ok(body) = std::fs::read_to_string(&onto_path) else {
        println!("# ontology file not found at {onto_path}");
        println!("# pass --ontology <path/to/MEDICAL_ONTOLOGY.json> — exiting 0 (graceful)");
        std::process::exit(0);
    };
    let term = parse_surface(Surface::Json, &body).expect("parse MEDICAL_ONTOLOGY.json");

    // ── reflect: the ontology file, read the way `ont reflect` reads it ────────────────────
    let spaces = onto_list(&term, "spaces", "space_id");
    let value_types = onto_list(&term, "value_types", "value_type_id");
    let objects = onto_list(&term, "object_types", "object_type_id");
    let links = onto_list(&term, "link_types", "link_type_id");
    let actions = onto_list(&term, "action_types", "action_type_id");
    println!(
        "# ontology: {} (spaces: {}; {} object_types, {} links, {} actions)",
        onto_id(&term),
        spaces.join(", "),
        objects.len(),
        links.len(),
        actions.len()
    );
    println!("# object_types: {}", objects.join(", "));
    println!(
        "# value_types: {} ({} code systems, incl. loinc)",
        value_types.join(", "),
        value_types.len()
    );

    // ── ingest: synthesize ~500 visit rows (deterministic), stream through the harness ──────
    let csv_path = std::env::temp_dir().join("medical_ontology_visits.csv");
    let csv_path = csv_path.to_str().expect("temp path");
    let boundaries = gen_csv(csv_path, &mut Lcg(0x5EED_5EED));
    let (header, cols, stamps) = load_csv(csv_path);
    let n = stamps.len();
    let hr_i = find_col(&header, &["hr"]).expect("hr column");
    let study_i = find_col(&header, &["study_id"]).expect("study_id column");
    let pat_i = find_col(&header, &["patient_id"]).expect("patient_id column");
    println!("# csv: {n} visit rows generated deterministically → {csv_path}");
    println!("#   header: {header:?}  (date,time lead — the harness stamp contract)");

    // vital → LOINC mapping (the `loinc` value_type)
    println!(
        "# vital → LOINC mapping: {}",
        VITALS
            .iter()
            .map(|(c, code, name, _)| format!("{c} → {code} ({name})"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // ── the ontology graph: Patient→Encounter and Encounter→Observation, apeiron Tables ──
    let encounters_by_patient: Table<u32, Vec<u32>> = (0..n)
        .map(|i| (cols[pat_i][i] as u32, cols[study_i][i] as u32))
        .group_by(|kv| kv);
    let obs_by_encounter: Table<u32, Vec<String>> = (0..n)
        .flat_map(|i| {
            let study = cols[study_i][i] as u32;
            VITALS
                .iter()
                .map(move |(_, code, _, _)| (study, format!("{study}:{code}")))
        })
        .group_by(|kv| kv);
    let visits_by_patient: Table<u32, i64> = (0..n).map(|i| cols[pat_i][i] as u32).count_by(|p| p);
    let loinc_counts: Table<String, i64> = (0..n)
        .flat_map(|_| VITALS.iter().map(|(_, code, _, _)| *code))
        .count_by(|code| code.to_string());
    let last_hr_by_patient: Table<u32, f64> = (0..n)
        .map(|i| (cols[pat_i][i] as u32, cols[hr_i][i]))
        .index_by(|kv| kv);

    let n_patients = encounters_by_patient.len();
    let n_encounters = obs_by_encounter.len();
    let n_obs: usize = obs_by_encounter.iter().map(|(_, obs)| obs.len()).sum();
    let n_edges_pe: usize = encounters_by_patient.iter().map(|(_, enc)| enc.len()).sum();
    let ge3 = visits_by_patient.values().filter(|&&c| c >= 3).count();
    println!(
        "# graph: {n_patients} patients, {n_encounters} encounters, {n_obs} observations | observations/encounter {:.1} | patients with ≥3 visits {ge3}",
        n_obs as f64 / n_encounters.max(1) as f64
    );
    println!(
        "# graph edges (per-study): patient→encounter {n_edges_pe} | encounter→observation {n_obs}"
    );

    // the vital-sign count distribution (count_by over the LOINC codes)
    let dist = VITALS
        .iter()
        .map(|(_, code, _, _)| format!("{code}={}", loinc_counts.count(&code.to_string())))
        .collect::<Vec<_>>()
        .join(" ");
    println!("# vital-sign count distribution (loinc): {dist}");

    // ── forecast: heart-rate trajectory per patient (H=3), MAE vs persistence ──────────────
    // A per-patient trajectory is a short series (12-14 visits), so the genome starts from
    // `FoldGenome::seed()` but clamps its context to the last 3 visits — seed's hist=168 is a
    // week of hourly bars, far longer than any trajectory here.
    let opt = Sampling {
        temperature: 1.0,
        top_k: 1,
        count: 1,
        seed: 42,
        mean: true,
    };
    let mut sum_mae = 0.0;
    let mut sum_pmae = 0.0;
    let mut n_fc = 0usize;
    let mut flagged = 0usize;
    // LOOP-EXEMPT: per-patient model fit + forecast rollout (short trajectories, not a keyed lookup)
    for (_pid, lo, hi) in &boundaries {
        let series = cols[hr_i][*lo..*hi].to_vec();
        if series.len() < 11 {
            continue; // too short for a train/test split with test origins
        }
        let pstamps = stamps[*lo..*hi].to_vec();
        let split = series.len() * 8 / 10;
        let genome = FoldGenome {
            k1: 8,
            k2: 4,
            hist: 3,
            order_cap: 4,
            ..FoldGenome::seed()
        };
        let c = vec![series.clone()];
        let w = Window::fit(&c, 0, split, CLIP);
        let norm = w.apply(&c);
        let f = fit_fold(&norm, &pstamps, split, &genome, &w);
        let (mae, _, pmae, cnt) = eval_forecast(&f, &series, &pstamps, HORIZON);
        if cnt > 0 && mae.is_finite() {
            sum_mae += mae;
            sum_pmae += pmae;
            n_fc += 1;
        }
        // flag_abnormality: forecast the next 3 visits from the trajectory's end; the patient is
        // flagged iff every forecast step stays above the HR threshold (sustained across ≥3 visits).
        let fc = f.reader.forecast_stamped(
            &f.quantizer,
            &[norm[0].clone()],
            &pstamps,
            series.len(),
            HORIZON,
            &opt,
        );
        if fc.steps.iter().all(|s| w.denorm(0, s[0]) > HR_THRESHOLD) {
            flagged += 1;
        }
    }
    let avg_mae = sum_mae / n_fc.max(1) as f64;
    let avg_pmae = sum_pmae / n_fc.max(1) as f64;
    println!(
        "# forecast (heart rate, per-patient, H={HORIZON}): MAE {avg_mae:.2} vs persistence {avg_pmae:.2} = {:+.1}% ({n_fc} patients)",
        (avg_mae / avg_pmae.max(1e-9) - 1.0) * 100.0
    );

    let last_gt100 = last_hr_by_patient
        .iter()
        .filter(|(_, &v)| v > HR_THRESHOLD)
        .count();
    println!(
        "# flag_abnormality: {flagged} patients flagged (forecast HR >{HR_THRESHOLD:.0} sustained ≥{HORIZON} visits) of {n_patients} | last-visit HR >{HR_THRESHOLD:.0}: {last_gt100}"
    );
    println!("# workflow (ont mirror): reflect → ingest → graph → forecast → flag_abnormality");
}
