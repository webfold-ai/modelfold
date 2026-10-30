//! Seven bounded AutoFold demonstrations using its existing public APIs.
//! Fixtures are SYNTHETIC. These are behavioral checks, not production savings.
//! Run: cargo run --release -p modelfold --example autofold_demo -- 1
use modelfold::auto::{
    guard::{Guard, Sketch},
    route::Router,
    trace::CensusFold,
};
use modelfold::auto::{AutoUnit, Decision, DistillConfig, Witness};
use serde_json::{json, Value};
use std::{hint::black_box, time::Instant};

fn args(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn witnesses() -> Vec<Witness> {
    let rows = [
        (
            "my invoice was charged twice please refund the duplicate payment",
            0,
        ),
        (
            "billing charged my credit card twice refund the duplicate invoice",
            0,
        ),
        ("please refund an incorrect charge on my invoice", 0),
        ("my payment invoice has a duplicate charge refund it", 0),
        ("the application crashes when I open settings", 1),
        ("opening settings crashes the application with an error", 1),
        ("the application crashes and the settings page is broken", 1),
        ("please fix the application error in settings", 1),
        ("please add a feature to export data as CSV", 2),
        ("feature request please support CSV data export", 2),
        ("please add CSV export support to the application", 2),
        ("I request a new feature for exporting CSV data", 2),
    ];
    rows.into_iter()
        .map(|(text, class)| Witness {
            text: text.into(),
            class,
        })
        .collect()
}

fn held() -> Vec<(&'static str, usize)> {
    vec![
        (
            "please refund the duplicate invoice payment charged twice",
            0,
        ),
        ("incorrect billing charge on my credit card invoice", 0),
        (
            "opening application settings causes an error and crashes",
            1,
        ),
        ("please fix the broken settings page in the application", 1),
        ("please support a new feature exporting data as CSV", 2),
        ("I request CSV export support for my data", 2),
    ]
}

fn unit() -> AutoUnit {
    AutoUnit::distill(&witnesses(), &DistillConfig::default()).expect("fixture distillation")
}

fn timed<T>(mut f: impl FnMut() -> T) -> Value {
    black_box(f());
    let mut times = Vec::new();
    // LOOP-EXEMPT: benchmark sampling of an existing API.
    for _ in 0..1000 {
        let t = Instant::now();
        black_box(f());
        times.push(t.elapsed().as_nanos() as u64);
    }
    times.sort_unstable();
    json!({"samples":times.len(),"p50_ns":times[499],"p95_ns":times[949],"mean_ns":times.iter().sum::<u64>() as f64 / times.len() as f64})
}

fn demo(n: u32) -> Value {
    match n {
        1 => {
            let mut c = CensusFold::new();
            for (input, output) in [
                ("invoice", "billing"),
                ("invoice", "billing"),
                ("crash", "bug"),
                ("crash", "bug"),
                ("ambiguous", "bug"),
                ("ambiguous", "feature"),
                ("once", "billing"),
            ] {
                c.record("classification", "triage", input, output);
            }
            let r = c.report();
            let passed = r.distinct_signatures == 4
                && r.witnessed_signatures == 3
                && r.deterministic_signatures == 2
                && r.divergent_signatures == 1;
            json!({"check_passed":passed,"distinct":r.distinct_signatures,"repeated":r.witnessed_signatures,"stable":r.deterministic_signatures,"divergent":r.divergent_signatures,"stable_fraction_of_repeated":r.deterministic_rate(),"baseline":"all 7 fixture decisions go to oracle; oracle cost unmeasured"})
        }
        2 => {
            let t = Instant::now();
            let u = unit();
            let fit_ms = t.elapsed().as_secs_f64() * 1000.;
            let mut admitted = 0;
            let mut correct = 0;
            let rows:Vec<_>=held().into_iter().map(|(text,gold)| {
                match u.decide(text) {
                    Decision::FastPath{class,..} => {admitted+=1; correct+=usize::from(class==gold);json!({"text":text,"gold":gold,"predicted":class,"route":"local"})},
                    Decision::Deopt => json!({"text":text,"gold":gold,"predicted":null,"route":"fallback_required"}),
                    Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide() only"),
                }
            }).collect();
            json!({"check_passed":correct==admitted && admitted>0,"train_rows":12,"heldout_rows":6,"split":"distinct hand-written phrasings; same author and topic; synthetic","admitted":admitted,"correct_admitted":correct,"admit_rate":admitted as f64/6.,"accuracy_admitted":if admitted>0{Some(correct as f64/admitted as f64)}else{None},"fit_ms":fit_ms,"guard_and_decision":timed(||u.decide(black_box("please refund the duplicate invoice payment charged twice"))),"baseline":{"name":"constant majority class 0","correct":2,"total":6,"timing":timed(||black_box(0usize))},"oracle_calls_measured":0,"rows":rows})
        }
        3 => {
            let u = unit();
            let texts = [
                "forecast the sea temperature around Antarctica",
                "rotate the production encryption credentials",
                "compose a sonnet about autumn",
            ];
            let rows: Vec<_> = texts
                .iter()
                .map(|text| json!({"text":text,"deopt":matches!(u.decide(text),Decision::Deopt)}))
                .collect();
            let deopts = rows.iter().filter(|r| r["deopt"] == true).count();
            json!({"check_passed":deopts==3,"novel_cases":3,"deopts":deopts,"fallback":"required, no external model invoked in this demonstration","rows":rows,"baseline":"always-oracle would route 3 of 3; its correctness and latency are unmeasured"})
        }
        4 => {
            let u = unit();
            let bytes = u.to_bytes();
            let t = Instant::now();
            let restored = AutoUnit::from_bytes(&bytes).expect("restore artifact");
            let restore_us = t.elapsed().as_secs_f64() * 1e6;
            let exact = held()
                .iter()
                .filter(|(q, _)| {
                    format!("{:?}", u.decide(q)) == format!("{:?}", restored.decide(q))
                })
                .count();
            json!({"check_passed":exact==6,"artifact_bytes":bytes.len(),"restore_us":restore_us,"identical_decisions":exact,"cases":6,"boundary":"in-memory serialization round-trip; not process restart or durable deployment","baseline":"original in-memory unit on the same six cases"})
        }
        5 => {
            // Read the existing guard before/after observing a changed vocabulary.
            // No fake oracle latency, no automatically executed side effects.
            let old = [
                "refund invoice payment",
                "please refund my invoice payment",
                "invoice payment refund request",
            ];
            let fresh = [
                "shipment parcel tracking",
                "parcel shipment tracking",
                "track my parcel shipment",
            ];
            let before = Guard::calibrate(old.iter().map(|x| Sketch::of(x)).collect(), 100);
            let after = Guard::calibrate(fresh.iter().map(|x| Sketch::of(x)).collect(), 100);
            let q = Sketch::of("shipment parcel tracking");
            json!({"check_passed":!before.admits(&q)&&after.admits(&q),"before_admits":before.admits(&q),"after_admits":after.admits(&q),"replacement_observations":3,"reference_policy":"replace","boundary":"guard recalibration fixture; caller replaces the reference set; no automatic improvement guarantee","baseline":"same query against the old guard"})
        }
        6 => {
            let mut r = Router::new("/demo", "/demo");
            r.observe(
                "Bash",
                &args(&[("command", "ls /demo")]),
                "/demo/report.csv\n",
            );
            let known = r.route("Read", &args(&[("file_path", "/demo/report.csv")]));
            let unseen = r.route("Read", &args(&[("file_path", "/elsewhere/report.csv")]));
            json!({"check_passed":known.is_argument()&&!known.is_served()&&unseen.is_deopt(),"known_path":format!("{known:?}"),"unseen_path":format!("{unseen:?}"),"tool_executions_avoided":0,"boundary":"argument supplied from observed context; the file must still be read","baseline":"agent constructs both path arguments; cost unmeasured"})
        }
        7 => {
            let mut r = Router::new("/demo", "/demo");
            let q = args(&[("query", "select:Read")]);
            r.observe("ToolSearch", &q, "{\"tools\":[\"Read\"]}");
            let repeat = r.route("ToolSearch", &q);
            let novel = r.route("ToolSearch", &args(&[("query", "notebook jupyter")]));
            let mut cache = Router::new("/demo", "/demo");
            cache.serve_content_cache(true);
            let file = args(&[("file_path", "/demo/report.txt")]);
            cache.observe("Read", &file, "version one");
            let unchanged = cache.route("Read", &file).is_served();
            cache.observe("Edit", &file, "written");
            let stale_blocked = !cache.route("Read", &file).is_served();
            json!({"check_passed":repeat.is_served()&&novel.is_deopt()&&unchanged&&stale_blocked,"repeat_registry":format!("{repeat:?}"),"novel_registry_deopts":novel.is_deopt(),"unchanged_content_served":unchanged,"after_edit_content_not_served":stale_blocked,"content_cache":"explicitly opted in for fixture; disabled by default","baseline":"execute the original discovery/read each time; latency unmeasured"})
        }
        _ => panic!("choose a demo from 1 to 7"),
    }
}

fn main() {
    let n = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1".into())
        .parse()
        .expect("demo number");
    let t = Instant::now();
    let result = demo(n);
    println!(
        "{}",
        json!({"demo":n,"dataset":"SYNTHETIC","status":"MEASURED","verdict":if result["check_passed"]==true{"PASS"}else{"BOUNDARY"},"wall_ms":t.elapsed().as_secs_f64()*1000.,"result":result})
    );
}
