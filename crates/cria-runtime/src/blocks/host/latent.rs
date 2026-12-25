//! Latent attention in plain arithmetic.

use super::super::{normalize, rotation};
use super::{Cache, HostLayerNorm, best, dot, turn_pairs};
use crate::RuntimeError;
use crate::math::{sigmoid, softmax_inplace};
use crate::qwen4::linear;
use cria_ocp::OcpBundle;
use cria_recipes::{LatentAttention, LatentIndex};

/// Tokens that an index has picked. Without a list, all tokens are in sight.
pub(super) type Picks = Option<Vec<usize>>;

/// What a block sees of its first run while it is in a later one.
pub(super) struct FirstRun<'a> {
    /// Where the tokens of that run start inside a page.
    pub(super) place: usize,
    /// What the block has seen then.
    pub(super) picks: &'a Picks,
    /// How many tokens it sees of the current run.
    pub(super) window: usize,
}

/// Finds tokens one by one.
struct HostTokens {
    settings: LatentIndex,
    queries: Vec<f32>,
    keys: Vec<f32>,
    heads: Vec<f32>,
    key_norm: HostLayerNorm,
}

enum HostIndex {
    Tokens(HostTokens),
    Groups(HostGroups),
}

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
    index: Option<HostIndex>,
    /// Where the tokens of this block start inside a page.
    pub(super) place: usize,
}

/// Values that a token leaves for later ones: the latent vector, the part of its key that turns, its
/// own key for the index, and the key of its group if it is the last one there.
pub(super) fn token_len(a: &LatentAttention) -> usize {
    let keys = |i: LatentIndex| if i.group > 1 { 2 * i.dim } else { i.dim };
    a.latent + a.rotary + a.index.map_or(0, keys)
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
            let queries = read("index.q_proj.weight")?;
            let keys = read("index.k_proj.weight")?;
            let heads = read("index.head_proj.weight")?;
            let key_norm = read("index.k_norm.weight")?;
            Ok::<_, RuntimeError>(if settings.group == 1 {
                HostIndex::Tokens(HostTokens {
                    settings,
                    queries,
                    keys,
                    heads,
                    key_norm: HostLayerNorm {
                        factors: key_norm,
                        offsets: read("index.k_norm.bias")?,
                        eps: settings.eps as f32,
                    },
                })
            } else {
                HostIndex::Groups(HostGroups {
                    settings,
                    queries,
                    keys,
                    heads,
                    key_norm,
                    values: read("index.pool.value_proj.weight")?,
                    gates: read("index.pool.gate_proj.weight")?,
                    places: read("index.pool.places")?,
                    norm: read("index.pool.norm.weight")?,
                })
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

    /// Output for the token at `pos`, which leaves its own values in the cache. `picks` are those of the last
    /// index, and `first` is given if this is a later run.
    pub(super) fn apply(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut Cache<'_>,
        picks: &mut Picks,
        first: Option<FirstRun<'_>>,
    ) -> Vec<f32> {
        let a = &self.settings;
        let eps = a.eps as f32;
        let turns: Vec<f32> = rotation(a.rope_theta, a.rotary, pos);
        let mut source = linear(&self.query_down, x);
        normalize(&mut source, Some(&self.query_norm), eps);
        let mut kept = linear(&self.down, x);
        let (latent, rotary) = kept.split_at_mut(a.latent);
        normalize(latent, Some(&self.norm), eps);
        turn_pairs(rotary, &turns);
        cache.token(pos)[..kept.len()].copy_from_slice(&kept);

        match (&self.index, &first) {
            (Some(HostIndex::Tokens(index)), None) => {
                *picks = index.pick(x, &source, &turns, pos, a, cache);
            }
            (Some(HostIndex::Groups(index)), None) => {
                index.keep(x, pos, a, cache);
                *picks = index.pick(x, &source, &turns, pos, a, cache);
            }
            _ => {}
        }
        let last = |window: usize| (pos + 1).saturating_sub(window)..pos + 1;
        // Where tokens start inside a page, and which ones are in sight there
        let mut views: Vec<(usize, Vec<usize>)> = Vec::new();
        let picked = |picks: &Picks| picks.clone().unwrap_or_else(|| (0..pos + 1).collect());
        if let Some(first) = &first {
            views.push((first.place, picked(first.picks)));
            views.push((cache.place, last(first.window).collect()));
        } else if self.index.is_some() || a.follows {
            views.push((cache.place, picked(picks)));
        } else {
            let window = a.window.unwrap_or(pos + 1);
            views.push((cache.place, last(window).collect()));
        }
        // Keys and values of all heads for every token in sight, and the part that all heads share
        let mut seen: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for (place, tokens) in views {
            let len = cache.len;
            let mut view = cache.at(place, len);
            seen.extend(tokens.into_iter().map(|token| {
                let kept = &view.token(token)[..a.latent + a.rotary];
                let (latent, rotary) = kept.split_at(a.latent);
                (linear(&self.up, latent), rotary.to_vec())
            }));
        }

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

impl HostTokens {
    /// Store the token's key, and pick the best tokens up to itself.
    fn pick(
        &self,
        x: &[f32],
        source: &[f32],
        turns: &[f32],
        pos: usize,
        a: &LatentAttention,
        cache: &mut Cache<'_>,
    ) -> Picks {
        let i = &self.settings;
        let (n, own) = (i.dim, a.latent + a.rotary);
        let from = if i.leading { 0 } else { n - a.rotary };
        // The official code also mixes all channels of keys and queries with the same orthogonal matrix.
        // That leaves their products as they are.
        let turn = |vector: &mut [f32]| turn_pairs(&mut vector[from..from + a.rotary], turns);
        let mut key = linear(&self.keys, x);
        self.key_norm.apply(&mut key);
        turn(&mut key);
        cache.token(pos)[own..].copy_from_slice(&key);
        if pos < i.picks {
            return None;
        }
        let mut queries = linear(&self.queries, source);
        queries.chunks_exact_mut(n).for_each(turn);
        let weights = linear(&self.heads, x);
        let score = |token: usize| {
            let key = &cache.token(token)[own..];
            let heads = queries.chunks_exact(n).zip(&weights);
            // Sums of nothing but zeros can have either sign.
            heads.map(|(q, w)| dot(q, key).max(0.0) * w).sum::<f32>() + 0.0
        };
        let scores: Vec<f32> = (0..=pos).map(score).collect();
        Some(best(&scores, i.picks))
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
        let turns: Vec<f32> = rotation(a.rope_theta, a.rotary, start);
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
    ) -> Picks {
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
        let picked = best(&scores, budget).into_iter();
        let picked = picked.flat_map(|g| g * i.group..(g + 1) * i.group);
        Some(picked.chain(own * i.group..pos + 1).collect())
    }
}
