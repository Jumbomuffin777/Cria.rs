//! Attention with one vector per token in plain arithmetic.

use super::super::{normalize, speeds, turns};
use super::{Cache, best, dot, turn_pairs};
use crate::RuntimeError;
use crate::math::softmax_inplace;
use crate::qwen4::linear;
use cria_ocp::{OcpBundle, e2m1_to_f32, e4m3_to_f32, f32_to_e2m1_rne, f32_to_e4m3_rne};
use cria_recipes::{GroupIndex, VectorAttention};

/// Values that share a scale in the vectors of tokens, and in keys and queries of an index.
const BLOCK: usize = 32;
/// The same in the vectors of groups.
const GROUP_BLOCK: usize = 16;
/// Largest numbers in E4M3 and E2M1.
const E4M3_MAX: f32 = 448.0;
const E2M1_MAX: f32 = 6.0;

/// The least power of two that scales numbers up to `high` into a format, whose largest number is `most`. The
/// kernels for GPUs find it in the same way.
fn fitting_power(high: f32, most: f32) -> f32 {
    let mantissa = |x: f32| x.to_bits() & 0x007F_FFFF;
    let exponent = |x: f32| x.to_bits() >> 23;
    let places = exponent(most) - exponent(1.0);
    let over = u32::from(mantissa(high) > mantissa(most));
    let fitting = (exponent(high) + over).saturating_sub(places);
    f32::from_bits(fitting.max(1) << 23)
}

fn largest(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |high, v| high.max(v.abs()))
}

/// Round to E4M3 with a power of two as scale.
fn round_e4m3(x: &mut [f32]) {
    for block in x.chunks_mut(BLOCK) {
        let scale = fitting_power(largest(block).max(1e-4), E4M3_MAX);
        for v in block {
            let scaled = (*v / scale).clamp(-E4M3_MAX, E4M3_MAX);
            *v = e4m3_to_f32(f32_to_e4m3_rne(scaled)) * scale;
        }
    }
}

/// Round to E2M1, with a scale that `scale` makes from the largest value of a block.
fn round_e2m1(x: &mut [f32], size: usize, scale: impl Fn(f32) -> f32) {
    for block in x.chunks_mut(size) {
        let scale = scale(largest(block));
        for v in block {
            let scaled = (*v / scale).clamp(-E2M1_MAX, E2M1_MAX);
            *v = e2m1_to_f32(f32_to_e2m1_rne(scaled)) * scale;
        }
    }
}

/// Round keys and queries of an index. The scales are powers of two.
fn round_key(x: &mut [f32]) {
    let least = E2M1_MAX * f32::MIN_POSITIVE;
    round_e2m1(x, BLOCK, |high| fitting_power(high.max(least), E2M1_MAX));
}

/// Round the vector of a group. The scales are E4M3 themselves, and never zero.
fn round_group(x: &mut [f32]) {
    let scale = |high: f32| high.max(E2M1_MAX / 512.0) / E2M1_MAX;
    round_e2m1(x, GROUP_BLOCK, |high| {
        e4m3_to_f32(f32_to_e4m3_rne(scale(high)))
    });
}

/// What blocks leave for those behind them, while a token goes through the layers.
#[derive(Default)]
pub(super) struct Shared {
    /// Groups that the last index picked, in order.
    picks: Vec<usize>,
    /// Whether an area was kept.
    areas: Vec<bool>,
}

/// Makes vectors and keys for groups of tokens.
struct Maker {
    vectors: Vec<f32>,
    /// For groups of more than one token.
    gates: Option<Vec<f32>>,
    norm: Vec<f32>,
    keys: Vec<f32>,
    key_norm: Vec<f32>,
}

struct Picker {
    settings: GroupIndex,
    queries: Vec<f32>,
    heads: Vec<f32>,
}

/// Where a block that makes groups keeps them: the start of its tokens inside a page, how many values each
/// has, and where the vector and the key of a group are among the values of its last token.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct GroupPlace {
    start: usize,
    len: usize,
    vector: usize,
    key: usize,
}

impl GroupPlace {
    /// Behind its vector, a token of a larger group keeps what it adds to the group and its weights.
    pub(super) fn of(a: &VectorAttention, start: usize) -> Option<Self> {
        let g = a.groups.filter(|g| g.source)?;
        let vector = if g.size > 1 { 3 * a.dim } else { a.dim };
        let key = vector + a.dim;
        Some(Self {
            start,
            len: key + g.index.map_or(0, |i| i.dim),
            vector,
            key,
        })
    }
}

/// How many values a token leaves for later ones.
pub(super) fn token_len(a: &VectorAttention) -> usize {
    GroupPlace::of(a, 0).map_or(a.dim, |groups| groups.len)
}

pub(super) struct HostVector {
    settings: VectorAttention,
    speeds: Vec<f64>,
    query_down: Vec<f32>,
    query_norm: Vec<f32>,
    query_up: Vec<f32>,
    vectors: Vec<f32>,
    norm: Vec<f32>,
    sinks: Vec<f32>,
    out_down: Vec<f32>,
    out_up: Vec<f32>,
    maker: Option<Maker>,
    picker: Option<Picker>,
    /// Where the tokens of this block start inside a page.
    pub(super) place: usize,
    /// The groups that this block reads.
    groups: GroupPlace,
}

impl HostVector {
    pub(super) fn load(
        bundle: &OcpBundle,
        prefix: &str,
        a: &VectorAttention,
        place: usize,
        groups: GroupPlace,
    ) -> Result<Self, RuntimeError> {
        let read = |name: &str| bundle.dequantize(&format!("{prefix}.{name}"));
        let maker = a.groups.filter(|g| g.source).map(|g| {
            let gates = || read("groups.gate_proj.weight");
            Ok::<_, RuntimeError>(Maker {
                vectors: read("groups.kv_proj.weight")?,
                gates: (g.size > 1).then(gates).transpose()?,
                norm: read("groups.norm.weight")?,
                keys: read("groups.k_proj.weight")?,
                key_norm: read("groups.k_norm.weight")?,
            })
        });
        let picker = a.groups.and_then(|g| g.index).map(|settings| {
            Ok::<_, RuntimeError>(Picker {
                settings,
                queries: read("index.q_proj.weight")?,
                heads: read("index.head_proj.weight")?,
            })
        });
        Ok(Self {
            settings: a.clone(),
            speeds: speeds(&a.positions, a.rotary),
            query_down: read("q_down_proj.weight")?,
            query_norm: read("q_norm.weight")?,
            query_up: read("q_up_proj.weight")?,
            vectors: read("kv_proj.weight")?,
            norm: read("kv_norm.weight")?,
            sinks: read("sink")?,
            out_down: read("o_down_proj.weight")?,
            out_up: read("o_up_proj.weight")?,
            maker: maker.transpose()?,
            picker: picker.transpose()?,
            place,
            groups,
        })
    }

    pub(super) fn token_len(&self) -> usize {
        token_len(&self.settings)
    }

    /// Output for the token at `pos`, which leaves its own values in the cache.
    pub(super) fn apply(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut Cache<'_>,
        shared: &mut Shared,
    ) -> Vec<f32> {
        let a = &self.settings;
        let (dim, plain, eps) = (a.dim, a.dim - a.rotary, a.eps as f32);
        let ahead: Vec<f32> = turns(&self.speeds, pos).collect();
        let mut source = linear(&self.query_down, x);
        normalize(&mut source, Some(&self.query_norm), eps);
        let mut vector = linear(&self.vectors, x);
        normalize(&mut vector, Some(&self.norm), eps);
        turn_pairs(&mut vector[plain..], &ahead);
        round_e4m3(&mut vector);
        cache.token(pos)[..dim].copy_from_slice(&vector);

        let first = (pos + 1).saturating_sub(a.window);
        let mut seen: Vec<Vec<f32>> = (first..=pos)
            .map(|t| cache.token(t)[..dim].to_vec())
            .collect();
        if let Some(g) = &a.groups {
            if let Some(maker) = &self.maker {
                self.make(maker, x, pos, cache);
            }
            let mut groups = cache.at(self.groups.start, self.groups.len);
            let mut last = |group: usize| groups.token((group + 1) * g.size - 1).to_vec();
            if let Some(picker) = &self.picker {
                let keys =
                    (0..(pos + 1) / g.size).map(|group| last(group)[self.groups.key..].to_vec());
                let keys: Vec<Vec<f32>> = keys.collect();
                picker.pick(x, &source, &ahead, &keys, shared);
            }
            let picked = shared.picks.iter();
            seen.extend(picked.map(|&group| last(group)[self.groups.vector..][..dim].to_vec()));
        }

        let back: Vec<f32> = ahead
            .iter()
            .enumerate()
            .map(|(i, v)| if i < a.rotary / 2 { *v } else { -v })
            .collect();
        let mut found = Vec::new();
        let mut queries = linear(&self.query_up, &source);
        for (q, sink) in queries.chunks_exact_mut(dim).zip(&self.sinks) {
            turn_pairs(&mut q[plain..], &ahead);
            let score = |vector: &Vec<f32>| dot(q, vector) / (dim as f32).sqrt();
            let mut weights: Vec<f32> = seen.iter().map(score).collect();
            // The last weight stands for seeing nothing.
            weights.push(*sink);
            softmax_inplace(&mut weights);
            let mut sum = vec![0.0; dim];
            for (weight, vector) in weights.iter().zip(&seen) {
                sum.iter_mut()
                    .zip(vector)
                    .for_each(|(s, v)| *s += weight * v);
            }
            turn_pairs(&mut sum[plain..], &back);
            found.extend(sum);
        }
        round_e4m3(&mut found);
        let heads = found.len() / a.out_groups;
        let matrices = self.out_down.chunks_exact(a.out_latent * heads);
        let parts = matrices.zip(found.chunks_exact(heads));
        let parts: Vec<f32> = parts.flat_map(|(matrix, x)| linear(matrix, x)).collect();
        linear(&self.out_up, &parts)
    }

    /// Keep what the token adds to its group. If it completes the group, make its vector and its key.
    fn make(&self, maker: &Maker, x: &[f32], pos: usize, cache: &mut Cache<'_>) {
        let a = &self.settings;
        let (dim, eps) = (a.dim, a.eps as f32);
        let size = a.groups.map_or(1, |g| g.size);
        let mut vector = linear(&maker.vectors, x);
        if let Some(gates) = &maker.gates {
            let kept = &mut cache.token(pos)[dim..];
            kept[..dim].copy_from_slice(&vector);
            kept[dim..][..dim].copy_from_slice(&linear(gates, x));
        }
        if !(pos + 1).is_multiple_of(size) {
            return;
        }
        let start = pos + 1 - size;
        if size > 1 {
            let kept: Vec<Vec<f32>> = (start..=pos)
                .map(|t| cache.token(t)[dim..3 * dim].to_vec())
                .collect();
            // Every channel weights the tokens on its own.
            let channel = |c: usize| {
                let mut weights: Vec<f32> = kept.iter().map(|t| t[dim + c]).collect();
                softmax_inplace(&mut weights);
                weights.iter().zip(&kept).map(|(w, t)| w * t[c]).sum()
            };
            vector = (0..dim).map(channel).collect();
        }
        normalize(&mut vector, Some(&maker.norm), eps);
        let mut key = linear(&maker.keys, &vector);
        normalize(&mut key, Some(&maker.key_norm), eps);
        // A group is where its first token is.
        let ahead: Vec<f32> = turns(&self.speeds, start).collect();
        let still = key.len() - a.rotary;
        turn_pairs(&mut key[still..], &ahead);
        round_key(&mut key);
        turn_pairs(&mut vector[dim - a.rotary..], &ahead);
        round_group(&mut vector);
        let kept = cache.token(pos);
        kept[self.groups.vector..][..dim].copy_from_slice(&vector);
        kept[self.groups.key..].copy_from_slice(&key);
    }
}

impl Picker {
    /// Choose among the groups with these keys, for this block and those behind it.
    fn pick(
        &self,
        x: &[f32],
        source: &[f32],
        ahead: &[f32],
        keys: &[Vec<f32>],
        shared: &mut Shared,
    ) {
        let i = &self.settings;
        let mut queries = linear(&self.queries, source);
        for query in queries.chunks_exact_mut(i.dim) {
            turn_pairs(&mut query[i.dim - ahead.len()..], ahead);
        }
        round_key(&mut queries);
        let weights = linear(&self.heads, x);
        let score = |key: &Vec<f32>| {
            let heads = queries.chunks_exact(i.dim).zip(&weights);
            // Sums of nothing but zeros can have either sign.
            heads.map(|(q, w)| dot(q, key).max(0.0) * w).sum::<f32>() + 0.0
        };
        let mut scores: Vec<f32> = keys.iter().map(score).collect();
        if let Some(areas) = i.areas.filter(|areas| areas.source) {
            let highest = |area: &[f32]| area.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut values: Vec<f32> = scores.chunks(areas.size).map(highest).collect();
            // It has the newest groups, but might not be full yet.
            if let Some(newest) = values.last_mut() {
                *newest = f32::INFINITY;
            }
            shared.areas = vec![false; values.len()];
            for area in best(&values, areas.picks) {
                shared.areas[area] = true;
            }
        } else if let Some(areas) = i.areas {
            let kept = |group: usize| shared.areas[group / areas.size];
            let left_out = scores
                .iter_mut()
                .enumerate()
                .filter(|(group, _)| !kept(*group));
            left_out.for_each(|(_, score)| *score = f32::NEG_INFINITY);
        }
        shared.picks = best(&scores, i.picks);
    }
}

#[cfg(test)]
#[test]
fn scales_are_those_of_the_published_code() {
    // It takes the least power of two that is not smaller than this product.
    let published = |high: f32, most: f32| {
        let least = high * (1.0 / most);
        f32::from_bits((least.to_bits() + 0x007F_FFFF) & 0x7F80_0000)
    };
    for most in [E4M3_MAX, E2M1_MAX] {
        for mantissa in 0..1 << 23 {
            let high = f32::from_bits(most.to_bits() & 0x7F80_0000 | mantissa);
            assert_eq!(fitting_power(high, most), published(high, most), "{high}");
        }
        for exponent in 10..240 {
            let high = f32::from_bits(exponent << 23 | most.to_bits() & 0x007F_FFFF);
            assert_eq!(fitting_power(high, most), published(high, most), "{high}");
        }
    }
}
