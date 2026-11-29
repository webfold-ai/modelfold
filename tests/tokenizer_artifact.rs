//! Artifact tokenization through modelfold's public and compatibility paths.

#[test]
fn root_and_compatibility_paths_load_the_same_gguf_reader() {
    let tok: modelfold::Tokenizer = modelfold::tokenizer::Tokenizer::from_gguf_parts(
        "gpt2",
        "gpt2",
        ["a", "b", "ab", "<|endoftext|>"].map(String::from).to_vec(),
        vec!["a b".into()],
        &[1, 1, 1, 3],
    );
    assert_eq!(tok.vocab_size(), 4);
    assert_eq!(tok.special_id("<|endoftext|>"), Some(3));
    assert_eq!(tok.eos_id(), Some(3));
    assert_eq!(tok.encode("ab<|endoftext|>ba"), [2, 3, 1, 0]);
    assert_eq!(tok.decode(&[2, 3, 1, 0]), "ab<|endoftext|>ba");
}

#[test]
fn json_reader_preserves_byte_level_unicode_merges() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/artifact_tokenizer.json"
    );
    let tok = modelfold::Tokenizer::from_file(path);
    assert_eq!(tok.encode("é"), [2]);
    assert_eq!(tok.decode(&[2]), "é");
}

#[test]
#[should_panic(expected = "is not a pre-tokenizer this build knows")]
fn unsupported_gguf_family_does_not_silently_fall_back() {
    modelfold::Tokenizer::from_gguf_parts("gpt2", "unknown-family", vec![], vec![], &[]);
}
