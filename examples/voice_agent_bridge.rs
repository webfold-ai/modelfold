//! `voice_agent_bridge` — the voice → tool-call loop, dispatched through appfold's
//! consent-gated agent bridge instead of a demo stub.
//!
//! This is the wiring test for the integration the workspace's examples cannot build
//! from `modelfold` alone (appfold's subtree is 205 crates; modelfold's own dev build
//! is 24 — the same measured 9x inflation that forced `ont_tools/` into its own
//! workspace). Build it from `voice_tools/`:
//!
//! ```text
//!   cargo run -p modelfold-voice --bin voice-agent-bridge
//! ```
//!
//! The seam, end to end:
//!
//!   1. `diarize` — the frame-affinity eigenproblem splits the clip into speaker turns.
//!   2. `LexiconAsr` — Parakeet frontend + CTC collapse; the read is a stub closure
//!      (the fold-trained ridge head is the next rung).
//!   3. `foldlm_tool::ToolSchema` — the tool schema IS the bridge's MCP surface. A tool
//!      call is a structured sub-sequence of the foldlm's ordinary text output.
//!   4. `extract_tool_calls` — validates emitted text against the schema (unknown tool
//!      or arg → error, never a silent pass).
//!   5. `AgentBridge::resolve_call` — consent is checked BEFORE anything else; the
//!      resolved [`AgentTool`] is what a handler registry dispatches (L15 MUST 8).
//!   6. `ToolPartState` — the dispatched call's wire lifecycle walks
//!      `InputStreaming → InputAvailable → OutputAvailable`.
//!
//! All numbers here are SYNTHETIC (VERF-6): a pipeline wiring check on a synthetic
//! silence/tone clip, not an accuracy result. No provider is contacted.

use appfold::agent_bridge::AgentBridge;
use appfold::agent_tools::AgentTool;
use appfold::mcp_catalog::{Consent, McpToolMeta};
use appfold::tool_state::ToolPartState;
use appfold::vargraph::{HandlerInfo, VarGraph, VarInfo};
use modelfold::arch::foldlm::tool::{extract_tool_calls, ArgKind, ToolDef, ToolSchema};
use modelfold::audio::{
    asr_tool::LexiconAsr,
    diarize::{diarize, DiarizeConfig},
    media::AudioBuffer,
    model::SpeechRecognizer,
};

const SR: u32 = 16_000;
const TONE_FREQ: f32 = 440.0;

/// Synthetic two-second clip: 1 second of silence, 1 second of a 440 Hz tone. The
/// cavity profiles are very different, so the eigenproblem's first non-trivial mode
/// splits them (the same clip `voice_agent_v0` uses).
fn synthetic_two_speaker_clip() -> AudioBuffer {
    let total = (2.0 * SR as f32) as usize;
    let half = total / 2;
    let mut samples: Vec<f32> = Vec::with_capacity(total);
    samples.extend(std::iter::repeat(0.0f32).take(half));
    samples.extend(
        (0..(total - half))
            .map(|i| 0.3 * (2.0f32 * std::f32::consts::PI * TONE_FREQ * i as f32 / SR as f32).sin())
            .collect::<Vec<f32>>(),
    );
    AudioBuffer {
        channels: 1,
        sample_rate: SR,
        samples,
    }
}

/// The bridge surface as a foldlm schema. The bridge understands exactly three tools
/// (`read_var`, `call_handler`, `propose_write`); the foldlm emits calls in that same
/// vocabulary, so schema validation and consent checking agree on the same names.
fn bridge_schema() -> ToolSchema {
    ToolSchema::new(vec![
        ToolDef::new("read_var", vec![("var", ArgKind::Text)]),
        ToolDef::new(
            "call_handler",
            vec![("handler", ArgKind::Text), ("arg", ArgKind::Text)],
        ),
        ToolDef::new(
            "propose_write",
            vec![("var", ArgKind::Text), ("value", ArgKind::Text)],
        ),
    ])
}

/// Convert a validated [`ToolCall`]'s keyed args into the positional `Vec<String>`
/// the bridge expects, in schema-declared order. A missing arg is an empty string;
/// the schema already rejected unknown keys at extraction.
fn positional_args(
    call: &modelfold::arch::foldlm::tool::ToolCall,
    schema: &ToolSchema,
) -> Vec<String> {
    let def = schema
        .find(&call.tool)
        .expect("extract_tool_calls already validated this tool name");
    def.args
        .iter()
        .map(|a| call.arg(&a.name).unwrap_or("").to_string())
        .collect()
}

/// A bridge pre-wired for one counter app, with `call_handler` granted and
/// `propose_write` requiring human approval.
fn counter_bridge() -> AgentBridge {
    let mut bridge = AgentBridge::new();
    let mut graph = VarGraph::new();
    graph.declare_var(VarInfo {
        name: "count".into(),
        kind: "i64".into(),
        readonly: false,
    });
    graph.declare_handler(HandlerInfo {
        name: "increment".into(),
        arity: 0,
        deps: vec!["count".into()],
    });
    bridge.set_graph(graph);
    bridge.consent().grant(
        "call_handler",
        McpToolMeta {
            consent: Consent::Granted,
            auth: None,
        },
    );
    bridge.consent().grant(
        "propose_write",
        McpToolMeta {
            consent: Consent::Ask,
            auth: None,
        },
    );
    bridge.consent().grant(
        "read_var",
        McpToolMeta {
            consent: Consent::Granted,
            auth: None,
        },
    );
    bridge
}

fn main() {
    let clip = synthetic_two_speaker_clip();
    let view = clip.view().expect("synthetic clip is well-formed");

    // 1. Diarize — the eigenproblem's dominant-mode sign splits silence from tone.
    let turns = diarize(
        view,
        DiarizeConfig {
            max_speakers: 2,
            ..DiarizeConfig::default()
        },
    )
    .expect("diarize on a well-formed AudioView cannot fail");

    // 2. ASR — Parakeet frontend + CTC collapse; stub closure read (SYNTHETIC).
    let vocab: Vec<char> = " abcdefghijklmnopqrstuvwxyz".chars().collect();
    let asr = LexiconAsr::new_parakeet(80, vocab, |_| 1).unwrap();
    let transcript = asr.recognize(view).unwrap();

    // 3-4. The foldlm emits one call per turn in its ordinary output; the schema
    //      validates and extraction returns the typed calls.
    let schema = bridge_schema();
    let text = format!(
        "<CALL> call_handler {{ handler = increment }} <END> <CALL> read_var {{ var = count }} <END>"
    );
    let calls = extract_tool_calls(&text, &schema).expect("emitted calls validate against schema");

    // 5-6. Dispatch through the consent-gated bridge, walking the wire lifecycle.
    let mut bridge = counter_bridge();
    println!("transcript: {:?} (SYNTHETIC)", transcript.text);
    println!(
        "turns: {} ({}..{}ms)",
        turns.len(),
        turns[0].start_ms,
        turns.last().unwrap().end_ms
    );

    for call in &calls {
        let args = positional_args(call, &schema);
        match bridge.resolve_call(&call.tool, &args) {
            Ok(tool) => {
                let label = match &tool {
                    AgentTool::CallHandler { handler, .. } => format!("call_handler({handler})"),
                    AgentTool::ReadVar { var } => format!("read_var({var})"),
                    AgentTool::ProposeWrite { var, .. } => format!("propose_write({var})"),
                };
                println!("dispatched: {label}");
                // The wire lifecycle: streamed args, then input available, then output.
                let mut state = ToolPartState::InputStreaming;
                while let Some(next) = state.next() {
                    state = next;
                }
                println!("  wire: {state:?}");
            }
            Err(e) => println!("refused: {e}"),
        }
    }

    // Consent gate is the point of the bridge: propose_write is Ask and must NOT
    // dispatch without a human decision.
    let proposal = modelfold::arch::foldlm::tool::extract_tool_calls(
        "<CALL> propose_write { var = count , value = 5 } <END>",
        &schema,
    )
    .unwrap()
    .remove(0);
    let args = positional_args(&proposal, &schema);
    match bridge.resolve_call(&proposal.tool, &args) {
        Ok(tool) => println!("UNEXPECTED: Ask tool dispatched: {tool:?}"),
        Err(e) => println!("consent-gated: {e} (propose_write requires a human decision)"),
    }
}
