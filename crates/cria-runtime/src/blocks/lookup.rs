//! Embeddings for the last tokens, which are looked up by their hash.

use super::normalize;
use super::numpy::Generator;
use crate::RuntimeError;
use cria_ocp::{OcpBundle, e4m3_to_f32, f32_to_e4m3_rne};
use cria_recipes::Lookup;

/// The part of a lookup that stays on the host. Its table is far larger than the memory of a device,
/// and only a few rows of it are read for a token.
pub(super) struct LookupTable {
    settings: Lookup,
    name: String,
    /// Number of every token in the hash. Similar tokens share one.
    numbers: Vec<u32>,
    /// Odd factor for each place in a run, the current token first.
    factors: Vec<i64>,
    /// Norm of the embeddings of every hash.
    norms: Vec<Vec<f32>>,
}

impl LookupTable {
    pub(super) fn load(bundle: &OcpBundle, prefix: &str, l: &Lookup) -> Result<Self, RuntimeError> {
        let read = |name: String| bundle.dequantize(&format!("{prefix}.{name}"));
        let numbers: Vec<u32> = read("tokens".into())?
            .into_iter()
            .map(|n| n as u32)
            .collect();
        // Products of numbers and factors stay below 2^63. So the factors depend on how many different
        // numbers there are, which only the table tells.
        let count = u64::from(numbers.iter().copied().max().unwrap_or(0)) + 1;
        let end = i64::MAX as u64 / count / 2;
        let mut generator = Generator::new(l.seed);
        let odd = |_| (generator.below(end) * 2 + 1) as i64;
        let factors = (0..l.longest).map(odd).collect();
        let norms = (0..l.rows.len()).map(|i| read(format!("embed_norm.{i}.weight")));
        Ok(Self {
            settings: l.clone(),
            name: format!("{prefix}.embed.weight"),
            numbers,
            factors,
            norms: norms.collect::<Result<_, _>>()?,
        })
    }

    /// Channels of all embeddings of a token.
    pub(super) fn width(&self) -> usize {
        self.settings.rows.len() * self.settings.dim
    }

    /// Rows of the table for the last of `tokens`, one for every hash.
    fn rows(&self, tokens: &[u32]) -> Vec<usize> {
        let l = &self.settings;
        let product = |(back, factor): (usize, &i64)| {
            let token = tokens.iter().rev().nth(back).copied();
            let token = token.filter(|t| (*t as usize) < l.tokens).unwrap_or(l.pad);
            i64::from(self.numbers[token as usize]).wrapping_mul(*factor)
        };
        let products: Vec<i64> = self.factors.iter().enumerate().map(product).collect();
        let heads = l.rows.len() / (l.longest - 1);
        let mut first = 0;
        let mut found = Vec::new();
        for (i, &count) in l.rows.iter().enumerate() {
            let run = &products[..2 + i / heads];
            let hash = run.iter().fold(0, |hash, product| hash ^ product);
            found.push(first + hash.rem_euclid(count as i64) as usize);
            first += count;
        }
        found
    }

    /// Normalized embeddings for the last of `tokens`, one hash after the other. The token that stands
    /// for missing ones has none.
    pub(super) fn embeddings(
        &self,
        bundle: &OcpBundle,
        tokens: &[u32],
    ) -> Result<Option<Vec<f32>>, RuntimeError> {
        if tokens.last() == Some(&self.settings.pad) {
            return Ok(None);
        }
        let mut all = Vec::with_capacity(self.width());
        for (row, norm) in self.rows(tokens).into_iter().zip(&self.norms) {
            let mut embedding = bundle.row(&self.name, row)?;
            // The model was trained with embeddings that are rounded to E4M3.
            let high = embedding.iter().fold(1e-12f32, |high, v| high.max(v.abs()));
            let scale = high / 448.0;
            for v in &mut embedding {
                *v = e4m3_to_f32(f32_to_e4m3_rne((*v / scale).clamp(-448.0, 448.0))) * scale;
            }
            normalize(&mut embedding, Some(norm), self.settings.eps as f32);
            all.extend(embedding);
        }
        Ok(Some(all))
    }
}
