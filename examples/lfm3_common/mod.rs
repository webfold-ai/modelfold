//! Shared by the `lfm3_*` examples with `#[path = "lfm3_common/mod.rs"] mod lfm3_common;`. A subdirectory with no
//! `main.rs`, so cargo does not build it as an example of its own.
//!
//! `LfmTok` is `modelfold::tokenizer::Tokenizer` plus the one thing LFM3's `tokenizer.json` declares that `Tokenizer`
//! does not read: `model.ignore_merges: true`. With it, a pre-token that is itself a vocabulary entry is emitted as that
//! one token without running the merges (HF `tokenizers`' BPE `merge_word`); without it the merges are run and, for the
//! pre-tokens whose vocabulary entry no merge sequence reaches, give several smaller tokens. `lfm3_check ignore-merges`
//! counts how often that happens (0.008% to 0.06% of pre-tokens on the ladder held-out files).

#![allow(dead_code)]

use modelfold::tokenizer::Tokenizer;

/// LFM3's tokenizer: `Tokenizer` with `ignore_merges` applied on top.
pub struct LfmTok {
    pub tok: Tokenizer,
    /// `(symbol string, id)` sorted by the string.
    vocab: Vec<(String, u32)>,
    /// `(symbol char, byte)` sorted by the char: the inverse of GPT-2's `bytes_to_unicode`.
    u2b: Vec<(char, u8)>,
}

impl LfmTok {
    /// Load `<dir>/tokenizer.json`.
    pub fn load(dir: &str) -> LfmTok {
        let tok = Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
        let (mut vocab, _) = tok.bench_tables();
        vocab.sort();
        let printable: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut u2b: Vec<(char, u8)> = printable
            .iter()
            .map(|&b| (char::from_u32(b).unwrap(), b as u8))
            .collect();
        let mut n = 0u32;
        for b in 0..=255u32 {
            if !printable.contains(&b) {
                u2b.push((char::from_u32(256 + n).unwrap(), b as u8));
                n += 1;
            }
        }
        u2b.sort();
        LfmTok { tok, vocab, u2b }
    }

    /// The text a byte-level symbol string stands for.
    pub fn decode_symbols(&self, symbols: &str) -> String {
        let bytes: Vec<u8> = symbols
            .chars()
            .map(|c| {
                self.u2b[self
                    .u2b
                    .binary_search_by(|(k, _)| k.cmp(&c))
                    .expect("symbol char")]
                .1
            })
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The vocabulary id of a whole pre-token, if it is an entry.
    pub fn whole(&self, symbols: &str) -> Option<u32> {
        self.vocab
            .binary_search_by(|(k, _)| k.as_str().cmp(symbols))
            .ok()
            .map(|i| self.vocab[i].1)
    }

    /// Token ids of `text`, with `ignore_merges`. Text containing a special-token string (`<|`) goes through
    /// `Tokenizer::encode` unchanged (its special-token splitting), merges and all.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.contains("<|") {
            return self.encode_merges(text);
        }
        let mut out = Vec::with_capacity(text.len() / 3);
        for syms in self.tok.bench_words(text) {
            let s = syms.concat();
            match self.whole(&s) {
                Some(id) => out.push(id),
                None => out.extend(
                    self.tok
                        .encode(&self.decode_symbols(&s))
                        .into_iter()
                        .map(|i| i as u32),
                ),
            }
        }
        out
    }

    /// `Tokenizer::encode` as it is (merges only, no `ignore_merges`).
    pub fn encode_merges(&self, text: &str) -> Vec<u32> {
        self.tok
            .encode(text)
            .into_iter()
            .map(|i| i as u32)
            .collect()
    }

    /// Text of token ids.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.tok
            .decode(&ids.iter().map(|&i| i as usize).collect::<Vec<_>>())
    }
}
