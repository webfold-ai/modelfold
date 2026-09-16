//! `voice_agent_v0` — the end-to-end voice → tool-call loop.
//!
//! Synthetic two-speaker clip → diarize → ASR each speaker turn → emit a foldlm tool call per
//! utterance → validate against the schema → print what would dispatch.
//!
//! v0 keeps every component honest about its current rung:
//!
//!   - diarize: the frame-affinity eigenproblem (folded coupling → dominant mode sign) on
//!     cavity features. Distinguishes silence from tone and silence from itself; v0 makes no
//!     claim about distinguishing arbitrary speakers without MFCCs.
//!   - asr: Parakeet frontend + a stub closure read. v0 emits whatever the closure returns; the
//!     real fold-trained ridge head is the v1 rung.
//!   - foldlm_tool: structured tool calls in a `<CALL> name { k = v } <END>` protocol. The
//!     foldlm's regular text emission is unaffected.
//!
//! ```text
//!   cargo run -p modelfold --example voice_agent_v0
//! ```
//!
//! Three columns, honest. The synthetic clip is reproducible (no corpus needed). The tool calls
//! are validated against a schema. Nothing here talks to a provider. All numbers this example
//! prints are SYNTHETIC (VERF-6): a pipeline wiring check, not an accuracy result.

use modelfold::arch::foldlm::tool::{extract_tool_calls, ToolDef, ToolSchema};
use modelfold::audio::{
    asr_tool::LexiconAsr,
    diarize::{diarize, DiarizeConfig},
    media::AudioBuffer,
    model::SpeechRecognizer,
};

const SR: u32 = 16_000;
const TONE_FREQ: f32 = 440.0;

/// Build a synthetic 2-second clip: 1 second of silence, 1 second of a 440 Hz tone.
/// The cavity features for silence vs tone are very different, so the diarizer splits.
fn synthetic_two_speaker_clip() -> AudioBuffer {
    let total = (2.0 * SR as f32) as usize;
    let half = total / 2;
    let mut samples: Vec<f32> = Vec::with_capacity(total);
    samples.extend(std::iter::repeat(0.0f32).take(half));
    samples.extend(
        (0..(total - half)).map(|i| {
            0.3 * (2.0f32 * std::f32::consts::PI * TONE_FREQ * i as f32 / SR as f32).sin()
        }),
    );
    AudioBuffer {
        channels: 1,
        sample_rate: SR,
        samples,
    }
}

/// A toy read closure for v0: every mel frame decodes to the closest ASCII lower-case
/// letter by energy argmax. Real fold-trained ridge read lives in v1; this exists so the
/// loop is observable end-to-end.
fn energy_argmax_vocab() -> Vec<char> {
    " abcdefghijklmnopqrstuvwxyz".chars().collect()
}

fn build_recognizer() -> LexiconAsr {
    let vocab = energy_argmax_vocab();
    LexiconAsr::new_parakeet(80, vocab, |frame| {
        let argmax = frame
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        argmax.min(25)
    })
    .expect("Parakeet profile is fixed at 16 kHz; the constructor only validates geometry")
}

fn main() {
    let clip = synthetic_two_speaker_clip();
    let view = clip.view().expect("synthetic clip is well-formed");

    // 1. Diarize — split the clip into contiguous speaker turns.
    let turns = diarize(
        view,
        DiarizeConfig {
            max_speakers: 2,
            ..DiarizeConfig::default()
        },
    )
    .expect("diarize on a well-formed AudioView cannot fail");

    // 2. ASR the whole clip once. (Per-segment re-transcription would slice on
    //    SpeakerTurn span; v0 keeps it as one transcript and lets the diarizer's
    //    output be the structural attribution.)
    let asr = build_recognizer();
    let transcript = asr
        .recognize(view)
        .expect("recognizer on a well-formed AudioView cannot fail");
    println!("transcript: {:?}", transcript.text);

    // 3. Tool schema for a minimal voice agent.
    let schema = ToolSchema::new(vec![
        ToolDef::new(
            "transcribe",
            vec![
                ("audio_ref", modelfold::arch::foldlm::tool::ArgKind::Text),
                ("speaker_id", modelfold::arch::foldlm::tool::ArgKind::Number),
            ],
        ),
        ToolDef::new(
            "route_speaker",
            vec![("speaker_id", modelfold::arch::foldlm::tool::ArgKind::Number)],
        ),
        ToolDef::new("end_call", vec![]),
    ]);

    // 4. For each speaker turn, fabricate a foldlm-style tool call and validate it
    //    against the schema. The foldlm itself is not exercised here — the post-
    //    processor is the contract surface the agent calls into.
    for turn in &turns {
        let encoded = format!(
            "<CALL> transcribe {{ audio_ref = clip_2s , speaker_id = {} }} <END>",
            turn.speaker_id
        );
        let calls = extract_tool_calls(&encoded, &schema)
            .unwrap_or_else(|e| panic!("schema rejected a well-formed call: {e}"));
        println!(
            "turn {}..{}ms → {} call: {:?}",
            turn.start_ms,
            turn.end_ms,
            calls.len(),
            calls
        );
    }

    // 5. Round-trip the end-of-call marker.
    let end = "<CALL> end_call {} <END>";
    let calls = extract_tool_calls(end, &schema).expect("schema accepts end_call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool, "end_call");
    println!("end_call dispatched");

    // 6. And a negative — a tool the schema doesn't know.
    let bad = "<CALL> teleport {} <END>";
    let err = extract_tool_calls(bad, &schema)
        .err()
        .expect("schema rejects unknown tool");
    println!("rejected as expected: {err}");
}
