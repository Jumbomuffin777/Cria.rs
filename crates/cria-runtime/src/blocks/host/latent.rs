//! Latent attention in plain arithmetic.

use super::super::{normalize, rotation};
use super::Cache;
use crate::RuntimeError;
use crate::math::{sigmoid, softmax_inplace};
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::{LatentAttention, LatentIndex};

/// Finds tokens in groups with a common key.
struct HostGroups {
    settings: LatentIndex,
    queries: Vec<f32>,
    keys: Vec<f32>,
    heads: Vec<f32>,
    key_norm: Vec<f32>,
    /// Matrices for what the tokens of a group add to its key, and for their weights. A place in the
    /// group adds to the weights as well.
    values: Vec<f32>,
    gates: Vec<f32>,
    places: Vec<f32>,
    norm: Vec<f32>,
}

pub(super) struct HostLatent {
    settings: LatentAttention,
    query_down: Vec<f32>,
    query_norm: Vec<f32>,
    query_up: Vec<f32>,
    down: Vec<f32>,
    norm: Vec<f32>,
    /// Makes keys and then values for a head, one head after the other.
    up: Vec<f32>,
    gates: Option<Vec<f32>>,
    sinks: Option<Vec<f32>>,
    out: Vec<f32>,
    index: Option<HostGroups>,
    /// Where the tokens of this block start inside a page.
    pub(super) place: usize,
}

/// Values that a token leaves for later ones: the latent vector, the part of its key that turns, its
/// own key for the index, and the key of its group if it is the last one there.
pub(super) fn token_len(a: &LatentAttention) -> usize {
    a.latent + a.rotary + a.index.map_or(0, |i| 2 * i.dim)
}

/// Turn pairs of neighboring channels.
fn turn_pairs(x: &mut [f32], turns: &[f32]) {
    let half = x.len() / 2;
    for (i, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (cos, sin) = (turns[i], turns[i + half]);
        *pair = [pair[0] * cos - pair[1] * sin, pair[1] * cos + pair[0] * sin];
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl HostLatent {
    pub(super) fn load(
        bundle: &OcpBundle,
        prefix: &str,
        a: &LatentAttention,
        place: usize,
    ) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        let index = a.index.map(|settings| {
            Ok::<_, RuntimeError>(HostGroups {
                settings,
                queries: read("index.q_proj.weight")?,
                keys: read("index.k_proj.weight")?,
                heads: read("index.head_proj.weight")?,
                key_norm: read("index.k_norm.weight")?,
                values: read("index.pool.value_proj.weight")?,
                gates: read("index.pool.gate_proj.weight")?,
                places: read("index.pool.places")?,
                norm: read("index.pool.norm.weight")?,
            })
        });
        Ok(Self {
            settings: a.clone(),
            query_down: read("q_down_proj.weight")?,
            query_norm: read("q_norm.weight")?,
            query_up: read("q_up_proj.weight")?,
            down: read("kv_down_proj.weight")?,
            norm: read("kv_norm.weight")?,
            up: read("kv_up_proj.weight")?,
            gates: a.gate.then(|| read("gate_proj.weight")).transpose()?,
            sinks: a.sink.then(|| read("sink")).transpose()?,
            out: read("o_proj.weight")?,
            index: index.transpose()?,
            place,
        })
    }

    pub(super) fn token_len(&self) -> usize {
        token_len(&self.settings)
    }

    /// Output for the token at `pos`, which leaves its own values in the cache.
    pub(super) fn apply(&self, x: &[f32], pos: usize, cache: &mut Cache<'_>) -> Vec<f32> {
        let a = &self.settings;
        let eps = a.eps as f32;
        let turns: Vec<f32> = rotation(a.rope_theta, a.rotary, pos).collect();
        let mut source = linear(&self.query_down, x);
        normalize(&mut source, Some(&self.query_norm), eps);
        let mut kept = linear(&self.down, x);
        let (latent, rotary) = kept.split_at_mut(a.latent);
        normalize(latent, Some(&self.norm), eps);
        turn_pairs(rotary, &turns);
        cache.token(pos)[..kept.len()].copy_from_slice(&kept);

        let first = a.window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let mut seen: Vec<usize> = (first..=pos).collect();
        if let Some(index) = &self.index {
            index.keep(x, pos, a, cache);
            if let Some(picks) = index.pick(x, &source, &turns, pos, a, cache) {
                seen = picks;
            }
        }
        // Keys and values of all heads for every token in sight, and the part that all heads share
        let expand = |token: usize| {
            let kept = &cache.token(token)[..a.latent + a.rotary];
            let (latent, rotary) = kept.split_at(a.latent);
            (linear(&self.up, latent), rotary.to_vec())
        };
        let seen: Vec<(Vec<f32>, Vec<f32>)> = seen.into_iter().map(expand).collect();

        let n = a.plain + a.rotary;
        let mut queries = linear(&self.query_up, &source);
        let mut y = Vec::new();
        for (h, q) in queries.chunks_exact_mut(n).enumerate() {
            let (plain, rotary) = q.split_at_mut(a.plain);
            turn_pairs(rotary, &turns);
            let keys = h * (a.plain + a.value);
            let values = keys + a.plain;
            let score = |(up, own): &(Vec<f32>, Vec<f32>)| {
                (dot(plain, &up[keys..values]) + dot(rotary, own)) / (n as f32).sqrt()
            };
            let mut weights: Vec<f32> = seen.iter().map(score).collect();
            // The last weight stands for seeing nothing.
            weights.extend(self.sinks.as_ref().map(|sinks| sinks[h]));
            softmax_inplace(&mut weights);
            let mut sum = vec![0.0; a.value];
            for (weight, (up, _)) in weights.iter().zip(&seen) {
                for (sum, value) in sum.iter_mut().zip(&up[values..]) {
                    *sum += weight * value;
                }
            }
            y.extend(sum);
        }
        if let Some(gates) = &self.gates {
            let gates = linear(gates, x);
            y.iter_mut().zip(gates).for_each(|(y, g)| *y *= sigmoid(g));
        }
        linear(&self.out, &y)
    }
}

impl HostGroups {
    /// Store the token's key, and that of its group if the token completes it.
    fn keep(&self, x: &[f32], pos: usize, a: &LatentAttention, cache: &mut Cache<'_>) {
        let (n, group) = (self.settings.dim, self.settings.group);
        let eps = self.settings.eps as f32;
        let own = a.latent + a.rotary;
        let mut key = linear(&self.keys, x);
        normalize(&mut key, Some(&self.key_norm), eps);
        cache.token(pos)[own..][..n].copy_from_slice(&key);
        if !(pos + 1).is_multiple_of(group) {
            return;
        }
        let start = pos + 1 - group;
        let keys: Vec<Vec<f32>> = (start..=pos)
            .map(|token| cache.token(token)[own..][..n].to_vec())
            .collect();
        let values: Vec<Vec<f32>> = keys.iter().map(|k| linear(&self.values, k)).collect();
        let gates: Vec<Vec<f32>> = keys.iter().map(|k| linear(&self.gates, k)).collect();
        // Every channel weights the tokens on its own.
        let channel = |c: usize| {
            let gate = |t: usize| gates[t][c] + self.places[t * n + c];
            let mut weights: Vec<f32> = (0..group).map(gate).collect();
            softmax_inplace(&mut weights);
            weights.iter().zip(&values).map(|(w, v)| w * v[c]).sum()
        };
        let mut pooled: Vec<f32> = (0..n).map(channel).collect();
        normalize(&mut pooled, Some(&self.norm), eps);
        let turns: Vec<f32> = rotation(a.rope_theta, a.rotary, start).collect();
        turn_pairs(&mut pooled[n - a.rotary..], &turns);
        cache.token(pos)[own + n..][..n].copy_from_slice(&pooled);
    }

    /// Tokens of the best earlier groups and of the own group, in order. `None` if all are in sight.
    fn pick(
        &self,
        x: &[f32],
        source: &[f32],
        turns: &[f32],
        pos: usize,
        a: &LatentAttention,
        cache: &mut Cache<'_>,
    ) -> Option<Vec<usize>> {
        let i = &self.settings;
        let (n, own) = (i.dim, pos / i.group);
        let budget = i.picks / i.group - 1;
        if own <= budget {
            return None;
        }
        let mut queries = linear(&self.queries, source);
        for query in queries.chunks_exact_mut(n) {
            turn_pairs(&mut query[n - a.rotary..], turns);
        }
        let weights = linear(&self.heads, x);
        let score = |group: usize| {
            let last = (group + 1) * i.group - 1;
            let key = &cache.token(last)[a.latent + a.rotary + n..][..n];
            let heads = queries.chunks_exact(n).zip(&weights);
            // Sums of nothing but zeros can have either sign.
            heads.map(|(q, w)| dot(q, key).max(0.0) * w).sum::<f32>() + 0.0
        };
        let scores: Vec<f32> = (0..own).map(score).collect();
        let mut order: Vec<usize> = (0..own).collect();
        // The sort is stable, so the first of equal groups wins.
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(budget);
        order.sort_unstable();
        let best = order
            .into_iter()
            .flat_map(|g| g * i.group..(g + 1) * i.group);
        Some(best.chain(own * i.group..pos + 1).collect())
    }
}
