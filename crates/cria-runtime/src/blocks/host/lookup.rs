//! Taking up embeddings of the last tokens in plain arithmetic.

use super::super::lookup::LookupTable;
use super::super::normalize;
use crate::RuntimeError;
use crate::math::sigmoid;
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::Lookup;

/// A matrix with a bias.
struct Affine {
    matrix: Vec<f32>,
    bias: Vec<f32>,
}

impl Affine {
    fn load(bundle: &OcpBundle, prefix: &str) -> Result<Self, RuntimeError> {
        Ok(Self {
            matrix: bundle.dequantize(&format!("{prefix}.weight"))?,
            bias: bundle.dequantize(&format!("{prefix}.bias"))?,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = linear(&self.matrix, x);
        y.iter_mut().zip(&self.bias).for_each(|(y, b)| *y += b);
        y
    }
}

/// What a stream needs to take up embeddings.
struct Taker {
    key: Affine,
    key_norm: Vec<f32>,
    stream_norm: Vec<f32>,
    factors: Vec<f32>,
}

pub(super) struct HostLookup {
    table: LookupTable,
    value: Affine,
    value_factors: Vec<f32>,
    streams: Vec<Taker>,
    eps: f32,
}

impl HostLookup {
    pub(super) fn load(
        bundle: &OcpBundle,
        prefix: &str,
        l: &Lookup,
        streams: usize,
    ) -> Result<Self, RuntimeError> {
        let read = |name: String| bundle.dequantize(&format!("{prefix}.{name}"));
        let taker = |s: usize| {
            Ok::<_, RuntimeError>(Taker {
                key: Affine::load(bundle, &format!("{prefix}.key_proj.{s}"))?,
                key_norm: read(format!("key_norm.{s}.weight"))?,
                stream_norm: read(format!("stream_norm.{s}.weight"))?,
                factors: read(format!("stream_factors.{s}"))?,
            })
        };
        Ok(Self {
            table: LookupTable::load(bundle, prefix, l)?,
            value: Affine::load(bundle, &format!("{prefix}.value_proj"))?,
            value_factors: read("value_factors".into())?,
            streams: (0..streams).map(taker).collect::<Result<_, _>>()?,
            eps: l.eps as f32,
        })
    }

    /// Add the embeddings for the last of `tokens` to its streams.
    pub(super) fn apply(
        &self,
        bundle: &OcpBundle,
        tokens: &[u32],
        x: &mut [f32],
    ) -> Result<(), RuntimeError> {
        if !self.table.knows(tokens) {
            return Ok(());
        }
        let embeddings = self.table.embeddings(bundle, &[tokens.to_vec()])?;
        let mut value = self.value.apply(&embeddings);
        normalize(&mut value, Some(&self.value_factors), self.eps);
        let h = value.len();
        for (x, s) in x.chunks_exact_mut(h).zip(&self.streams) {
            let mut key = s.key.apply(&embeddings);
            normalize(&mut key, Some(&s.key_norm), self.eps);
            let mut query = x.to_vec();
            normalize(&mut query, Some(&s.stream_norm), self.eps);
            let dot: f32 = key.iter().zip(&query).map(|(k, q)| k * q).sum();
            let fit = dot / (h as f32).sqrt();
            // The root of the size, with the sign. Zero has none.
            let sign = if fit == 0.0 { 0.0 } else { fit.signum() };
            let gate = sigmoid(sign * fit.abs().max(1e-6).sqrt());
            for ((x, value), factor) in x.iter_mut().zip(&value).zip(&s.factors) {
                *x += (gate + factor) * value;
            }
        }
        Ok(())
    }
}
