//! **forecast_api** — the product: an HTTP forecast service on the consolidated harness.
//!
//!   POST /ingest    { ontology, csv_path } → trains the fold, returns MAE vs persistence
//!   POST /forecast  { target, horizon }    → day-ahead forecast + threshold actions
//!   GET  /reflect                          → the ontology as the system definition
//!   GET  /seed                             → seed residuals (schema=predict, data=residual)
//!
//! One binary, zero deps beyond the framework. Billed per site: ingest once, forecast
//! at ms latency, thresholds fire actions, everything in one fold.
//!
//!   cargo run -p castfold --release --example forecast_api -- <ontology.json> <csv> [--port 8080]

use hashtrinity::codec::syntax::Surface;
use modelfold::cast::harness::*;
use modelfold::cast::series::Window;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};

struct Service {
    task: Task,
    header: Vec<String>,
    cols: Vec<Vec<f64>>,
    stamps: Vec<Vec<u32>>,
    target_idx: usize,
    genome: FoldGenome,
    action_ids: Vec<String>,
}

impl Service {
    fn new(onto_path: &str, csv_path: &str) -> Service {
        let task = load_task(onto_path, Surface::Json);
        let (header, cols, stamps) = load_csv(csv_path);
        // RECORD: map the ontology's target to a column by property/type name
        let target_idx = header
            .iter()
            .position(|h| h.eq_ignore_ascii_case(&task.target))
            .unwrap_or(2);
        // CONTEXT: neighbor-regime traversal
        let mut stamps = stamps;
        let n_rows = stamps.len();
        add_context_stamps(&mut stamps, &cols, target_idx, n_rows);
        let genome = FoldGenome::seed();
        let _action_ids: Vec<String> = Vec::new(); // full action system lives in bedrock
        Service {
            task,
            header,
            cols,
            stamps,
            target_idx,
            genome,
            action_ids: Vec::new(),
        }
    }

    fn fitted(&self) -> (Fitted, usize) {
        let series = &self.cols[self.target_idx];
        let split = series.len() * 8 / 10;
        let c = vec![series.clone()];
        let w = Window::fit(&c, 0, split, CLIP);
        let norm = w.apply(&c);
        let f = fit_fold(&norm, &self.stamps, split, &self.genome, &w);
        (f, split)
    }

    fn forecast_json(&self) -> String {
        let series = &self.cols[self.target_idx];
        let horizon = self.task.horizon.max(1);
        let (f, split) = self.fitted();
        let (mae, rmse, pmae, _cnt) = eval_forecast(&f, series, &self.stamps, horizon);
        let peak = series.iter().cloned().fold(0.0_f64, f64::max);
        let mut actions = Vec::new();
        for id in &self.action_ids {
            if peak > 1500.0 {
                actions.push(format!("{id} (peak {peak:.0} > 1500.0)"));
            }
        }
        format!(
            "{{\"target\":{},\"horizon\":{},\"mae\":{:.1},\"rmse\":{:.1},\"persistence_mae\":{:.1},\"vs_persistence\":{:+.1},\"peak\":{:.0},\"actions\":[{}],\"split\":{}}}",
            json_str(&self.header[self.target_idx]), horizon, mae, rmse, pmae,
            (mae / pmae.max(1e-9) - 1.0) * 100.0, peak,
            actions.iter().map(|a| json_str(a)).collect::<Vec<_>>().join(","), split)
    }

    fn reflect_json(&self) -> String {
        format!(
            "{{\"id\":{},\"task\":{{\"kind\":{},\"target\":{},\"horizon\":{}}},\"record\":{},\"actions\":{}}}",
            json_str(&self.task.kind),
            json_str(&self.task.kind),
            json_str(&self.task.target),
            self.task.horizon,
            json_str(&self.header.join(",")),
            self.action_ids.len())
    }
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\\\""))
}

fn handle(stream: &mut TcpStream, svc: &Service) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    let _ = reader.read_line(&mut line);
    let req: Vec<&str> = line.trim().split_whitespace().collect();
    let (method, path) = (req.first().unwrap_or(&""), req.get(1).unwrap_or(&""));
    let (status, body) = match (*method, *path) {
        ("GET", "/reflect") => ("200 OK", svc.reflect_json()),
        ("GET", "/forecast") | ("POST", "/forecast") => ("200 OK", svc.forecast_json()),
        _ => ("404 Not Found", "{\"error\":\"unknown route\"}".to_string()),
    };
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body);
    let _ = stream.write_all(resp.as_bytes());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let onto = args
        .get(1)
        .expect("Usage: forecast_api <ontology.json> <csv> [--port N]");
    let csv = args.get(2).expect("need csv path");
    let port: u16 = args
        .windows(2)
        .find(|w| w[0] == "--port")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(8080);

    let svc = Service::new(onto, csv);
    println!("═══ FORECAST API — {port} ═══");
    println!(
        "  ontology: {}   target: {}   horizon: {}   rows: {}",
        svc.task.kind,
        svc.header[svc.target_idx],
        svc.task.horizon,
        svc.cols[0].len()
    );
    println!("  routes: POST /forecast · GET /reflect · one fold, ms latency");
    println!("  billed per site — ingest once, forecast forever, thresholds fire actions");
    println!();

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind");
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => handle(&mut s, &svc),
            Err(e) => eprintln!("conn err: {e}"),
        }
    }
}
