//! Numbers of tokens, for lookups by the hash of the last tokens.
//!
//! Tokens that only differ in case, accents or whitespace share a number. Some checkpoints come with a
//! table of these numbers. Others leave it to their reader to make one from the tokenizer.

use crate::OcpError;
use cria_recipes::arch::TokenTable;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::DecodeOptions;
use tokenizers::normalizers::{Lowercase, NFD, NFKC, StripAccents};
use tokenizers::pipeline::{Normalizer, normalize_all};

fn fail(e: impl std::fmt::Display) -> OcpError {
    OcpError::Tokenizer(e.to_string())
}

/// What is left of a text for its number.
fn plain(steps: &[Normalizer], text: &str) -> Result<String, OcpError> {
    let text = normalize_all(steps, text).map_err(fail)?;
    // Any run of these is one space.
    let blank = |c: char| matches!(c, ' ' | '\t' | '\r' | '\n');
    let mut joined = String::with_capacity(text.len());
    for c in text.chars() {
        if !blank(c) {
            joined.push(c);
        } else if !joined.ends_with(' ') {
            joined.push(' ');
        }
    }
    // A single space is a token of its own, and not an empty one.
    Ok(if joined == " " {
        joined
    } else {
        joined.trim().to_string()
    })
}

/// The table that the tokenizer in `dir` gives. Numbers go up in the order in which new texts occur.
pub(super) fn token_numbers(dir: &Path, table: &TokenTable) -> Result<Vec<f32>, OcpError> {
    let path = dir.join("tokenizer.json");
    let tokenizer =
        tokenizers::from_file(&path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let steps = [
        Normalizer::NFKC(NFKC),
        Normalizer::NFD(NFD),
        Normalizer::StripAccents(StripAccents::new()),
        Normalizer::Lowercase(Lowercase),
    ];
    let known = tokenizer.get_vocab_size(true).min(table.tokens);
    let options = DecodeOptions::keep_specials();
    let mut numbers: HashMap<String, usize> = HashMap::new();
    let mut found = Vec::with_capacity(table.tokens);
    for id in 0..known as u32 {
        let text = tokenizer.decode(&[id], &options).map_err(fail)?;
        // Tokens that are only a part of a character count as they are.
        let key = if text.contains('\u{FFFD}') {
            tokenizer.id_to_token(id).unwrap_or(text)
        } else {
            let plain = plain(&steps, &text)?;
            if plain.is_empty() { text } else { plain }
        };
        let next = numbers.len();
        found.push(*numbers.entry(key).or_insert(next) as f32);
    }
    if let Some(expected) = table.numbers.filter(|n| *n != numbers.len()) {
        return Err(fail(format!(
            "{} gives {} different numbers for tokens, but the model was trained with {expected}",
            path.display(),
            numbers.len()
        )));
    }
    let pad = found.get(table.pad as usize).copied();
    let pad = pad.ok_or_else(|| fail(format!("there is no token {}", table.pad)))?;
    found.resize(table.tokens, pad);
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_texts_share_a_number() {
        let steps = [
            Normalizer::NFKC(NFKC),
            Normalizer::NFD(NFD),
            Normalizer::StripAccents(StripAccents::new()),
            Normalizer::Lowercase(Lowercase),
        ];
        let plain = |text: &str| plain(&steps, text).unwrap();
        for (text, expected) in [
            (" The", "the"),
            ("THE", "the"),
            ("Café", "cafe"),
            ("ﬁne", "fine"),
            ("a \t\n b", "a b"),
            (" ", " "),
            ("\n\n", " "),
            ("", ""),
        ] {
            assert_eq!(plain(text), expected, "{text:?}");
        }
    }
}
