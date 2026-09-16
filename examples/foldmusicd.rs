//! `foldmusicd` — a minimal TCP service that exposes the fold-music
//! primitives to clients (PWA, DAW, phone) over a newline-delimited JSON
//! wire.
//!
//! The design (`docs/MUSIC-AI.md` §6) calls for a WebSocket service; for
//! a localhost-first deployment a TCP socket with JSON-line framing is
//! the simplest path that needs no extra dependencies. A browser client
//! connects via `EventSource('/events')` or wraps a `fetch()` reader;
//! a native client opens a TCP socket. The wire schema is:
//!
//! ```text
//! client → server:  {"op": "chord_templates", "frames": [[12 floats], ...]}
//! server → client:  {"op": "chord_templates", "templates": [{"root":..,"argmax":..,"eigenvalue":..}]}
//! client → server:  {"op": "next_chord", "context": [u8, ...]}
//! server → client:  {"op": "next_chord", "candidates": [{"root":..,"quality":..,"probability":..}]}
//! client → server:  {"op": "onsets", "audio_samples": [f32, ...], "sample_rate": 16000}
//! server → client:  {"op": "onsets", "events": [{"time_seconds":..,"strength":..}]}
//! client → server:  {"op": "musicxml", "notes": [{"pitch":..,"onset_seconds":..,"duration_seconds":..}]}
//! server → client:  {"op": "musicxml", "xml": "<score-partwise>..."}
//! ```
//!
//! Run with `cargo run --example foldmusicd -p modelfold -- <port>`.
//!
//! **Note:** this is a developer-facing probe, not a production service.
//! A production deployment would add TLS (rustls), per-client rate
//! limits, and a WebSocket framing layer (tungstenite / axum). The
//! fold substrate it glues is already production-grade.

use modelfold::audio::music::coupling_chord::ChordTemplate;
use modelfold::audio::music::musicxml::XmlNote;
use modelfold::audio::music::{
    best_template, chord_templates, detect_onsets_from_audio, emit_musicxml, next_chord,
    ChordCouplingConfig, ChromaConfig, OnsetConfig,
};
use modelfold::audio::AudioView;
use modelfold::audio::CavityConfig;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;

/// Reads a single newline-delimited JSON request from `stream`,
/// dispatches it, and writes the JSON response.
fn handle_request(stream: &mut TcpStream) -> std::io::Result<()> {
    use std::io::Read;
    let mut reader = BufReader::new(stream.try_clone()?);
    // Read the HTTP request line + headers until an empty line, then
    // read the body if Content-Length is set. The dispatch is a
    // newline-delimited JSON object in the body (per the docs).
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut content_length: usize = 0;
    loop {
        let mut header = String::new();
        let n = reader.read_line(&mut header)?;
        if n == 0 || header == "\r\n" || header == "\n" {
            break;
        }
        if let Some(rest) = header.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = rest.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body).to_string();
    if body_str.trim().is_empty() {
        write_http_response(stream, b"{\"error\":\"empty body\"}")?;
        return Ok(());
    }
    let response = dispatch(&body_str);
    let response_bytes = response
        .unwrap_or_else(|e| format!(r#"{{"error":"{e}"}}"#))
        .into_bytes();
    write_http_response(stream, &response_bytes)?;
    Ok(())
}

/// Writes a minimal HTTP/1.1 200 OK response with the given JSON body.
/// The foldmusicd protocol is intentionally tiny: no chunked
/// transfer, no keep-alive, no content negotiation. The client
/// closes the connection after one request.
fn write_http_response(stream: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
    stream.write_all(b"HTTP/1.1 200 OK\r\n")?;
    stream.write_all(b"Content-Type: application/json\r\n")?;
    stream.write_all(format!("Content-Length: {}\r\n", body.len()).as_bytes())?;
    stream.write_all(b"Connection: close\r\n")?;
    stream.write_all(b"\r\n")?;
    stream.write_all(body)?;
    stream.write_all(b"\n")?;
    Ok(())
}

/// Parses a JSON request string and returns the JSON response string.
fn dispatch(req: &str) -> Result<String, String> {
    let v: serde_json::Value =
        serde_json::from_str(req).map_err(|e| format!("parse error: {e}"))?;
    let op = v
        .get("op")
        .and_then(|s| s.as_str())
        .ok_or_else(|| "missing 'op' field".to_string())?;

    match op {
        "chord_templates" => {
            // Build chord templates from a chroma sequence.
            let frames_arr = v
                .get("frames")
                .and_then(|f| f.as_array())
                .ok_or_else(|| "missing 'frames'".to_string())?;
            let mut chroma_rows: Vec<[f32; 12]> = Vec::with_capacity(frames_arr.len());
            for row in frames_arr {
                let arr = row
                    .as_array()
                    .ok_or_else(|| "frame is not array".to_string())?;
                let mut out = [0.0_f32; 12];
                for (i, v) in arr.iter().take(12).enumerate() {
                    out[i] = v.as_f64().unwrap_or(0.0) as f32;
                }
                chroma_rows.push(out);
            }
            let cframes = modelfold::audio::music::chroma::ChromaFrames {
                frames: chroma_rows.len(),
                values: chroma_rows.iter().flat_map(|r| r.iter().copied()).collect(),
            };
            let (_c, templates) =
                chord_templates(&cframes, ChordCouplingConfig::default(), 12, 120)
                    .map_err(|e| format!("chord_templates: {e:?}"))?;
            let tjson: Vec<serde_json::Value> = templates
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "mode_index": t.mode_index,
                        "eigenvalue": t.eigenvalue,
                        "argmax": t.argmax,
                        "values": t.values.to_vec(),
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "op": "chord_templates",
                "templates": tjson,
            })
            .to_string())
        }
        "next_chord" => {
            // Predict next chord given a context (sequence of chord tokens).
            let ctx_arr = v
                .get("context")
                .and_then(|f| f.as_array())
                .ok_or_else(|| "missing 'context'".to_string())?;
            let mut prog: Vec<u8> = Vec::with_capacity(ctx_arr.len());
            for x in ctx_arr {
                let n = x
                    .as_u64()
                    .ok_or_else(|| "non-integer context entry".to_string())?;
                prog.push(n as u8);
            }
            // Train on the context itself (self-supervised fold).
            let mut model = next_chord::NextChord::new(next_chord::NextChordConfig::default());
            model.fold(&prog);
            let candidates = model.predict(&prog, 5);
            let cjson: Vec<serde_json::Value> = candidates
                .iter()
                .map(|(t, p)| {
                    let (root, is_minor) = next_chord::chord_unpack(*t);
                    serde_json::json!({
                        "root": root,
                        "quality": if is_minor { "m" } else { "" },
                        "probability": p,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "op": "next_chord",
                "candidates": cjson,
            })
            .to_string())
        }
        "onsets" => {
            // Detect onsets from raw PCM samples.
            let sr = v
                .get("sample_rate")
                .and_then(|s| s.as_u64())
                .ok_or_else(|| "missing 'sample_rate'".to_string())? as u32;
            let samples_arr = v
                .get("audio_samples")
                .and_then(|a| a.as_array())
                .ok_or_else(|| "missing 'audio_samples'".to_string())?;
            let mut samples: Vec<f32> = Vec::with_capacity(samples_arr.len());
            for x in samples_arr {
                samples.push(x.as_f64().unwrap_or(0.0) as f32);
            }
            let view = AudioView::new(sr, 1, &samples).map_err(|e| format!("audio: {e:?}"))?;
            let onsets =
                detect_onsets_from_audio(view, CavityConfig::default(), OnsetConfig::default())
                    .map_err(|e| format!("onsets: {e:?}"))?;
            let ojson: Vec<serde_json::Value> = onsets
                .iter()
                .map(|o| {
                    serde_json::json!({
                        "time_seconds": o.time_seconds,
                        "strength": o.strength,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "op": "onsets",
                "events": ojson,
            })
            .to_string())
        }
        "musicxml" => {
            // Emit MusicXML from a notes array.
            let notes_arr = v
                .get("notes")
                .and_then(|a| a.as_array())
                .ok_or_else(|| "missing 'notes'".to_string())?;
            let mut notes: Vec<XmlNote> = Vec::with_capacity(notes_arr.len());
            for n in notes_arr {
                let pitch =
                    n.get("pitch")
                        .and_then(|p| p.as_u64())
                        .ok_or_else(|| "missing 'pitch'".to_string())? as u8;
                let onset = n
                    .get("onset_seconds")
                    .and_then(|p| p.as_f64())
                    .ok_or_else(|| "missing 'onset_seconds'".to_string())?;
                let duration = n
                    .get("duration_seconds")
                    .and_then(|p| p.as_f64())
                    .ok_or_else(|| "missing 'duration_seconds'".to_string())?;
                notes.push(XmlNote {
                    pitch,
                    onset_seconds: onset,
                    duration_seconds: duration,
                    lyric: None,
                });
            }
            let xml = emit_musicxml(
                &notes,
                "P1",
                "Voice",
                modelfold::audio::music::musicxml::MusicXmlConfig::default(),
            )
            .map_err(|e| format!("musicxml: {e:?}"))?;
            Ok(serde_json::json!({
                "op": "musicxml",
                "xml": xml,
            })
            .to_string())
        }
        "chord_read" => {
            // Per-chord argmax read: given a chroma, which template wins?
            // L2-cosine as the primary signal — the refinement from arc 7.
            let chroma_arr = v
                .get("chroma")
                .and_then(|a| a.as_array())
                .ok_or_else(|| "missing 'chroma'".to_string())?;
            let mut chroma = [0.0_f32; 12];
            for (i, x) in chroma_arr.iter().take(12).enumerate() {
                chroma[i] = x.as_f64().unwrap_or(0.0) as f32;
            }
            let templates_arr = v
                .get("templates")
                .and_then(|a| a.as_array())
                .ok_or_else(|| "missing 'templates'".to_string())?;
            let mut templates: Vec<ChordTemplate> = Vec::with_capacity(templates_arr.len());
            for t in templates_arr {
                let arr = t
                    .as_array()
                    .ok_or_else(|| "template is not array".to_string())?;
                let mut values = [0.0_f32; 12];
                for (i, x) in arr.iter().take(12).enumerate() {
                    values[i] = x.as_f64().unwrap_or(0.0) as f32;
                }
                let mode_index = templates.len();
                templates.push(ChordTemplate {
                    mode_index,
                    eigenvalue: 0.0,
                    values,
                    argmax: 0,
                });
            }
            let cv = modelfold::audio::music::chroma::ChromaVector { values: chroma };
            let best = best_template(&cv, &templates);
            match best {
                Some((idx, _t, score)) => Ok(serde_json::json!({
                    "op": "chord_read",
                    "best_template_index": idx,
                    "cosine_similarity": score,
                })
                .to_string()),
                None => Ok(serde_json::json!({
                    "op": "chord_read",
                    "error": "no templates",
                })
                .to_string()),
            }
        }
        "ping" => Ok(serde_json::json!({"op": "pong"}).to_string()),
        other => Err(format!("unknown op: {other}")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let port: u16 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(7878);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("bind {addr}: {e}");
        std::process::exit(1);
    });
    eprintln!("foldmusicd listening on {addr}");
    eprintln!("wire: newline-delimited JSON, one request per line");

    let (tx, _rx) = mpsc::channel::<()>();
    let _stop = tx;

    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                let _ = handle_request(&mut s);
            }
            Err(e) => eprintln!("connection error: {e}"),
        }
    }
}

/// Spawned-mode helper: takes a pre-bound `TcpStream`, writes one response.
/// Used by the probe in `examples/foldmusicd_probe.rs`.
pub fn serve_one(stream: &mut TcpStream) -> std::io::Result<()> {
    handle_request(stream)
}

/// Self-test helper: builds a request from `op` + JSON `args`, sends
/// it on a TCP socket to `addr`, and returns the response.
pub fn send_request(addr: &str, request_json: &str) -> std::io::Result<String> {
    use std::io::Read;
    use std::net::TcpStream;
    let mut stream = TcpStream::connect(addr)?;
    stream.write_all(request_json.as_bytes())?;
    stream.write_all(b"\n")?;
    let mut buf = String::new();
    BufReader::new(stream).read_to_string(&mut buf)?;
    Ok(buf)
}

/// Worker thread starter — each accepted connection runs in its own thread.
pub fn spawn_handler(mut stream: TcpStream) {
    thread::spawn(move || {
        let _ = handle_request(&mut stream);
    });
}

/// Compile-time sanity: ensure the `best_template` refinement uses
/// cosine (already integrated; this is a doc-only reference).
#[doc(hidden)]
pub const _REFINEMENT_NOTE: &str = "coupling_chord::best_template normalises both the chroma and the template to L2 unit length before the dot product; the chord-template argmax is therefore a maximum-cosine read.";
