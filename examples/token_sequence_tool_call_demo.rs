//! Demonstrates the actual seam between a `token_sequence` face and
//! `crate::arch::foldlm::tool::{ToolSchema, extract_tool_calls}` — the honest answer to "how does
//! ToolSchema plug into the front door": it doesn't need to. It composes downstream of any face's
//! generated text, and the front door's only job is not blocking the path to it.
//!
//! ```bash
//! cargo run -p modelfold --example token_sequence_tool_call_demo
//! ```
//!
//! 1. Train a `token_sequence` face through the already-config-driven `RegistryConfig`/
//!    `apply_config` path (zero pipeline changes needed for this).
//! 2. Generate a continuation via the new `ModelRegistry::generate_token_sequence`.
//! 3. Detokenize caller-side (the vocab table is this example's concern, not the crate's — same
//!    precedent as `pipeline::DataSource::Pairs`).
//! 4. Wrap the detokenized output as one tool-call argument and run `extract_tool_calls` against
//!    a hand-built `ToolSchema`.

use modelfold::arch::foldlm::tool::{extract_tool_calls, ArgDef, ArgKind, ToolDef, ToolSchema};
use modelfold::runtime::registry::{FaceConfig, ModelRegistry, NamedFaceConfig, RegistryConfig};

/// A 10-token vocabulary standing in for a real tokenizer — tokens 0..9 are digits '0'..'9'. Any
/// real deployment supplies its own vocab; this crate has no business owning one (see module doc).
fn detokenize(tokens: &[u32]) -> String {
    tokens
        .iter()
        .map(|&t| char::from(b'0' + (t % 10) as u8))
        .collect()
}

fn main() {
    // 1. Train, through the config-driven path that already exists today (no pipeline changes).
    let cfg = RegistryConfig {
        models: vec![NamedFaceConfig {
            id: "zipcode_model".to_string(),
            face: FaceConfig::TokenSequence {
                order: 3,
                vocab: 10,
            },
        }],
    };
    let mut registry = ModelRegistry::new();
    registry.apply_config(&cfg);
    // Fold a repeated, deterministic digit pattern so generation isn't just noise.
    let stream: Vec<u32> = "941029410294102941029410294102941029410294102"
        .bytes()
        .map(|b| u32::from(b - b'0'))
        .collect();
    let n_tokens = registry
        .train_token_sequence("zipcode_model", &[stream])
        .expect("zipcode_model was just registered");
    println!("trained on {n_tokens} tokens");

    // 2. Generate a continuation — the multi-token generation predict_token_sequence doesn't offer.
    let seed = [9u32, 4, 1];
    let generated = registry
        .generate_token_sequence("zipcode_model", &seed, 5)
        .expect("zipcode_model is trained");
    println!("generated tokens: {generated:?}");

    // 3. Detokenize caller-side.
    let zip = detokenize(&generated[seed.len()..]); // just the newly generated tail
    println!("detokenized argument: {zip}");

    // 4. Compose: wrap the model's own output as a tool-call argument, then extract it back out —
    //    proving the schema/extraction machinery works on real (if toy) generated content, not a
    //    hand-typed string unrelated to what the model produced.
    let schema = ToolSchema::new(vec![ToolDef {
        name: "lookup_weather".to_string(),
        args: vec![ArgDef::new("zip", ArgKind::Text)],
    }]);
    let wire = format!("<CALL>lookup_weather {{ zip = {zip} }}<END>");
    let calls = extract_tool_calls(&wire, &schema).expect("well-formed call must extract");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool, "lookup_weather");
    assert_eq!(calls[0].arg("zip"), Some(zip.as_str()));
    println!(
        "extracted call: {} {{ zip = {} }}",
        calls[0].tool,
        calls[0].arg("zip").unwrap()
    );
}
