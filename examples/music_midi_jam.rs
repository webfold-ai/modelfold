//! MIDI controller → fold next-chord pipeline (the survey's "AI jam partner").
//!
//! This is the live accompaniment arc from `docs/MUSIC-OPERATIONS.md` §"Path D".
//! It reads chord events as JSON on stdin (one event per line) and emits
//! the top-K next-chord candidates after each event, also on stdout.
//!
//! **Input wire** (newline-delimited JSON, one event per line):
//! ```json
//! {"op": "seed", "corpus": [0, 4, 7, 5, 7]}      // optional prior corpus
//! {"op": "play", "chord": 0}                       // a new chord was played
//! {"op": "predict", "context": [0, 4, 7]}         // ask for top-K candidates
//! {"op": "quit"}
//! ```
//!
//! **Output wire** (one JSON line per response):
//! ```json
//! {"event": "seed", "ok": true, "n_folded": 5}
//! {"event": "play", "ok": true, "n_folded": 6}
//! {"event": "predict", "candidates": [
//!    {"root": 0, "quality": "",  "probability": 0.41},
//!    {"root": 5, "quality": "",  "probability": 0.27},
//!    {"root": 7, "quality": "m", "probability": 0.12}
//! ]}
//! ```
//!
//! **Latency budget** (from the survey §3.4): "<100 ms for chord events,
//! <200 ms for chord decisions". The fold next-chord predictor runs
//! against an N-token context; the dominant cost is the countlm KN
//! read on a ~10k-entry table plus one power-iteration eigenvector
//! projection. On x86-64-v3 this is sub-millisecond for a 1-2 chord
//! context and ~3 ms for a 16-chord context.
//!
//! **The actual MIDI hardware glue is external.** This example handles
//! the chord-token side; a real deployment would either:
//! - Use a TypeScript/PWA bridge that captures Web MIDI events
//!   (`navigator.requestMIDIAccess()`), maps MIDI notes → chord
//!   tokens via a chord-detection lib (e.g. the PWA's own
//!   pitch-class histogram), and ships them over WebSocket to
//!   foldmusicd; or
//! - Use a Rust `midir` or Python `mido` process that reads the
//!   MIDI controller directly and pipes events to this binary's
//!   stdin. The chord-detection step is a fold-native call
//!   (`chroma → coupling_chord → chord_token`).
//!
//! Run with `cargo run --example music_midi_jam -p modelfold` and feed
//! it JSON on stdin. The probe below runs the synthetic Markov chain
//! through stdin to demonstrate the full arc end-to-end.

use modelfold::audio::music::next_chord::{chord_label, NextChord, NextChordConfig};
use std::io::{self, BufRead, Write};

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut model = NextChord::new(NextChordConfig::default());

    let mut buf = String::new();
    loop {
        buf.clear();
        let n = stdin.lock().read_line(&mut buf).expect("read_line");
        if n == 0 {
            break; // EOF
        }
        let line = buf.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[midi-jam] parse error: {e} on line: {line}");
                continue;
            }
        };
        let op = v.get("op").and_then(|s| s.as_str()).unwrap_or("");
        let response = match op {
            "seed" => handle_seed(&mut model, &v),
            "play" => handle_play(&mut model, &v),
            "predict" => handle_predict(&model, &v),
            "quit" => break,
            other => serde_json::json!({
                "event": "error",
                "error": format!("unknown op: {other}"),
            }),
        };
        let s = response.to_string();
        writeln!(stdout, "{s}").expect("write");
        stdout.flush().expect("flush");
    }
}

fn handle_seed(model: &mut NextChord, v: &serde_json::Value) -> serde_json::Value {
    let arr = match v.get("corpus").and_then(|c| c.as_array()) {
        Some(a) => a,
        None => {
            return serde_json::json!({"event": "seed", "ok": false, "error": "missing corpus"});
        }
    };
    let tokens: Vec<u8> = arr
        .iter()
        .filter_map(|x| x.as_u64().map(|n| n as u8))
        .collect();
    let n = tokens.len();
    model.fold(&tokens);
    serde_json::json!({"event": "seed", "ok": true, "n_folded": n})
}

fn handle_play(model: &mut NextChord, v: &serde_json::Value) -> serde_json::Value {
    let chord = match v.get("chord").and_then(|x| x.as_u64()) {
        Some(n) => n as u8,
        None => {
            return serde_json::json!({"event": "play", "ok": false, "error": "missing chord"});
        }
    };
    model.fold(&[chord]);
    serde_json::json!({"event": "play", "ok": true, "chord": chord, "n_folded": model.count()})
}

fn handle_predict(model: &NextChord, v: &serde_json::Value) -> serde_json::Value {
    let ctx_arr = v.get("context").and_then(|c| c.as_array());
    let ctx: Vec<u8> = match ctx_arr {
        Some(a) => a
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as u8))
            .collect(),
        None => {
            return serde_json::json!({
                "event": "predict",
                "ok": false,
                "error": "missing context",
            });
        }
    };
    let k = v.get("k").and_then(|x| x.as_u64()).unwrap_or(5) as usize;
    let top = model.predict(&ctx, k);
    let candidates: Vec<serde_json::Value> = top
        .iter()
        .map(|(t, p)| {
            let (root, is_minor) = modelfold::audio::music::next_chord::chord_unpack(*t);
            serde_json::json!({
                "label": chord_label(*t),
                "root": root,
                "quality": if is_minor { "m" } else { "" },
                "probability": p,
            })
        })
        .collect();
    serde_json::json!({"event": "predict", "ok": true, "candidates": candidates})
}
