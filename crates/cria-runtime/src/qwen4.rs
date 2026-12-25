use crate::RuntimeError;
use crate::gpu_engine::GpuQuantMatrix;
use crate::math::{matvec_f32, rmsnorm, rope_neox_inplace};
use cria_kernels::recurrent::LexicalWeights;
use cria_kernels::{MmapPleTable, PleLookupOp};
use cria_ocp::OcpBundle;
use cria_recipes::{AttentionConfig, ModelRecipe};
use cubecl::prelude::Client;
use rayon::prelude::*;
use std::sync::Arc;

pub(crate) fn linear(w: &[f32], x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.; w.len() / x.len()];
    matvec_f32(w, x, out.len(), x.len(), &mut out);
    out
}

pub(crate) fn offset_norm(mut w: Vec<f32>) -> Vec<f32> {
    for v in &mut w {
        *v += 1.;
    }
    w
}

/// N-gram tables in mapped memory plus the device tensors that gate them into the streams.
pub(crate) struct Lexical {
    tables: Vec<MmapPleTable>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    multipliers: Vec<i64>,
    pub key: GpuQuantMatrix,
    pub value: GpuQuantMatrix,
    /// `[key, value]` as one matrix.
    pub joined: Option<GpuQuantMatrix>,
    pub weights: LexicalWeights,
}
impl Lexical {
    pub fn load(
        client: &Client,
        bundle: &Arc<OcpBundle>,
        model: &ModelRecipe,
    ) -> Result<Self, RuntimeError> {
        let q = model.qwen4.as_ref().unwrap();
        let prefix = format!("model.layers.{}.ple", model.ple.inject_layer);
        let ints = |name: &str| {
            bundle
                .manifest
                .integer_metadata
                .get(&format!("{prefix}.ple_embedding.{name}"))
                .cloned()
                .ok_or_else(|| RuntimeError::Model(format!("missing PLE metadata {name}")))
        };
        let mut tables = Vec::new();
        for name in Self::table_names(model) {
            if bundle.tensor_view(&name)?.entry.format != cria_recipes::QuantFormat::Fp8E4m3 {
                return Err(RuntimeError::Model("PLE requires FP8 E4M3".into()));
            }
            tables.push(MmapPleTable::from_bundle(bundle.clone(), name)?);
        }
        let sizes = ints("ngram_heads_vocab_sizes")?;
        let offsets = ints("ngram_heads_offsets")?;
        let multipliers = ints("layer_multipliers")?;
        if sizes.len() != q.ple_heads_per_order * model.ple.ngram_orders.len()
            || offsets.len() != sizes.len()
            || multipliers.len() != 3
            || offsets.iter().zip(&sizes).any(|(&o, &n)| {
                o < 0
                    || n <= 0
                    || o.checked_add(n)
                        .is_none_or(|end| end as usize > model.ple.table_entries)
            })
        {
            return Err(RuntimeError::Model("invalid PLE integer metadata".into()));
        }
        let read = |k: &str| bundle.dequantize(&format!("{prefix}.{k}.weight"));
        let upload = |v: Vec<f32>| client.create_from_slice(bytemuck::cast_slice(&v));
        let names = ["key_proj", "value_proj"].map(|k| format!("{prefix}.{k}.weight"));
        let (joined, [key, value]) = GpuQuantMatrix::upload_group(client, bundle, names)?;
        Ok(Self {
            tables,
            offsets,
            sizes,
            multipliers,
            key,
            value,
            joined,
            weights: LexicalWeights {
                conv: upload(read("conv1d")?),
                key_norm: upload(offset_norm(read("norm_key")?)),
                query_norm: upload(offset_norm(read("norm_query")?)),
                conv_norm: upload(offset_norm(read("norm_conv")?)),
                streams: model.residual.branches,
                hidden: model.dimensions.hidden_size,
                taps: q.ple_kernel,
                dilation: 3,
            },
        })
    }

    /// Concatenated n-gram rows of the newest token. An earlier EOS ends the visible history.
    pub fn embedding(&self, model: &ModelRecipe, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        let mut embedding = vec![0.; model.ple.embed_dim];
        let dim = self.tables[0].embed_dim();
        let window = Self::window(model, tokens);
        for (i, row) in embedding.chunks_exact_mut(dim).enumerate() {
            self.lookup(model, &window, i, row)?;
        }
        Ok(embedding)
    }

    /// Rows of several tokens, one after another. A lookup may have to wait for the disk, so many of
    /// them run at once.
    pub fn embeddings(
        &self,
        model: &ModelRecipe,
        histories: &[Vec<u32>],
    ) -> Result<Vec<f32>, RuntimeError> {
        let (width, dim) = (model.ple.embed_dim, self.tables[0].embed_dim());
        let heads = width / dim;
        let windows: Vec<_> = histories.iter().map(|t| Self::window(model, t)).collect();
        let mut rows = vec![0.; histories.len() * width];
        rows.par_chunks_exact_mut(dim)
            .enumerate()
            .try_for_each(|(i, row)| self.lookup(model, &windows[i / heads], i % heads, row))?;
        Ok(rows)
    }

    /// The newest three tokens, newest first.
    fn window(model: &ModelRecipe, tokens: &[u32]) -> [u32; 3] {
        let q = model.qwen4.as_ref().unwrap();
        let mut window = [q.eos; 3];
        for (i, &token) in tokens.iter().rev().take(3).enumerate() {
            if i > 0 && token == q.eos {
                break;
            }
            window[i] = token;
        }
        window
    }

    fn lookup(
        &self,
        model: &ModelRecipe,
        window: &[u32; 3],
        head: usize,
        row: &mut [f32],
    ) -> Result<(), RuntimeError> {
        let q = model.qwen4.as_ref().unwrap();
        let order = model.ple.ngram_orders[head / q.ple_heads_per_order];
        let hash = window
            .iter()
            .zip(&self.multipliers)
            .take(order)
            .fold(0i64, |x, (&t, &m)| x ^ (t as i64).wrapping_mul(m));
        let idx = (hash.rem_euclid(self.sizes[head]) + self.offsets[head]) as usize;
        let rows = self.tables[0].table_entries();
        self.tables[idx / rows].lookup_rows(&[(idx % rows) as u64], row)?;
        Ok(())
    }

    /// Names of the mapped tables.
    pub fn table_names(model: &ModelRecipe) -> Vec<String> {
        let shards = model.qwen4.as_ref().map_or(0, |q| q.ple_shards);
        let prefix = format!("model.layers.{}.ple", model.ple.inject_layer);
        (0..shards)
            .map(|i| format!("{prefix}.ple_embedding.ngram_embedding.shard_{i}.weight"))
            .collect()
    }
}

pub(crate) fn partial_rope(x: &mut [f32], pos: usize, attn: &AttentionConfig) {
    let dim = (attn.head_dim as f64 * attn.partial_rotary_factor) as usize;
    rope_neox_inplace(&mut x[..dim], pos, attn.rope_theta);
}

pub(crate) struct Indexer {
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}
impl Indexer {
    pub fn project(
        &self,
        mut fused: Vec<f32>,
        pos: usize,
        attn: &AttentionConfig,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.q_norm.len();
        let mut k = fused.split_off(fused.len() - d);
        for q in fused.chunks_exact_mut(d) {
            let raw = q.to_vec();
            rmsnorm(&raw, &self.q_norm, eps, q);
            partial_rope(q, pos, attn);
        }
        // Cache uncompressed keys. The selector applies normalization after pooling.
        k.resize(attn.head_dim, 0.);
        fused.extend_from_slice(&self.k_norm);
        (fused, k)
    }
}

pub(crate) fn select_groups(
    attn: &AttentionConfig,
    seq: usize,
    iq: &[f32],
    eps: f32,
    mut key: impl FnMut(usize, &mut [f32]),
) -> Vec<usize> {
    let bs = attn.indexer_block_size.unwrap();
    let budget = attn.top_k_blocks.unwrap();
    let dim = attn.head_dim / 2;
    let (queries, norm) = iq.split_at(iq.len() - dim);
    let mut groups = Vec::new();
    let mut raw = vec![0.; attn.head_dim];
    for group in 0..seq / bs {
        let mut avg = vec![0.; dim];
        for t in group * bs..(group + 1) * bs {
            key(t, &mut raw);
            for (v, x) in avg.iter_mut().zip(&raw) {
                *v += x / bs as f32;
            }
        }
        rmsnorm(&avg.clone(), norm, eps, &mut avg);
        partial_rope(&mut avg, group * bs, attn);
        let score = queries
            .chunks_exact(dim)
            .map(|q| q.iter().zip(&avg).map(|(a, b)| a * b).sum::<f32>().max(0.))
            .sum::<f32>();
        groups.push((group, score));
    }
    groups.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut ids: Vec<_> = groups
        .into_iter()
        .take(budget)
        .flat_map(|(g, _)| g * bs..(g + 1) * bs)
        .collect();
    ids.extend(seq / bs * bs..seq);
    ids.sort_unstable();
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learned_rate_and_rotary_tail() {
        let mut rates = [0., 1.];
        crate::learned_decay(&mut rates, &[0., 2f32.ln()], &[0., -1.]);
        assert!((rates[0].exp() - 0.5).abs() < 1e-6);
        assert!((rates[1].exp() - 0.25).abs() < 1e-6);
        let m =
            ModelRecipe::from_toml_str(include_str!("../../../recipes/models/qwen4-35b-a3b.toml"))
                .unwrap();
        let mut head = vec![1.; 256];
        partial_rope(&mut head, 1, m.attention.as_ref().unwrap());
        assert_ne!(head[0], 1.);
        assert!(head[64..].iter().all(|&x| x == 1.));
    }
}
