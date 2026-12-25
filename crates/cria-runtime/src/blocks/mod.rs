//! Engines for models that are described as a list of blocks.
//!
//! [`HostBlocks`] computes everything in full precision on the CPU and is the measure for
//! [`BlockEngine`], which runs batched steps on the device. Both are [`Executor`](crate::Executor)s,
//! so the scheduler, the server and the drafters work with either.

mod device;
mod host;
mod linear;

pub use device::BlockEngine;
pub use host::HostBlocks;

use crate::RuntimeError;
use cria_ocp::OcpBundle;
use cria_recipes::{Decoder, ModelRecipe, Norm, Output};

fn decoder(model: &ModelRecipe) -> Result<&Decoder, RuntimeError> {
    let decoder = model.decoder.as_ref();
    decoder.ok_or_else(|| RuntimeError::Model("the model is not described by blocks".into()))
}

/// Index of the last block of each of these layers.
fn ends(model: &ModelRecipe, layers: &[usize]) -> Result<Vec<usize>, RuntimeError> {
    let d = decoder(model)?;
    let blocks: Vec<usize> = d
        .sequence(model.dimensions.num_layers)
        .map(|(layer, _)| layer)
        .collect();
    let end = |layer: &usize| blocks.iter().rposition(|l| l == layer);
    let ends: Option<Vec<_>> = layers.iter().map(end).collect();
    ends.ok_or_else(|| RuntimeError::Model(format!("the model has no layers {layers:?}")))
}

/// Factors of a norm over `n` channels with their offset applied. Norms without weights get ones.
fn norm_factors(
    bundle: &OcpBundle,
    name: &str,
    norm: &Norm,
    n: usize,
) -> Result<Vec<f32>, RuntimeError> {
    if !norm.weight {
        return Ok(vec![1.0; n]);
    }
    let mut factors = bundle.dequantize(name)?;
    factors.iter_mut().for_each(|f| *f += norm.offset);
    Ok(factors)
}

/// What the first block reads for a token.
fn embedding(bundle: &OcpBundle, d: &Decoder, token: u32) -> Result<Vec<f32>, RuntimeError> {
    let mut x = bundle.row("model.embed_tokens.weight", token as usize)?;
    if let Some(norm) = &d.input_norm {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let gain = 1.0 / (mean + norm.eps as f32).sqrt();
        x.iter_mut().for_each(|v| *v *= gain);
    }
    Ok(x)
}

/// Cosines, then sines, of all angles by which position `pos` turns a head.
fn rotation(theta: f64, dim: usize, pos: usize) -> impl Iterator<Item = f32> {
    let angle = move |i: usize| {
        let exponent = (2 * i) as f64 / dim as f64;
        (pos as f64 / theta.powf(exponent)) as f32
    };
    let cosines = (0..dim / 2).map(move |i| angle(i).cos());
    cosines.chain((0..dim / 2).map(move |i| angle(i).sin()))
}

/// Turn the products of the output matrix into logits.
fn finish_logits(output: &Output, logits: &mut [f32]) {
    let scale = output.scale as f32;
    match output.cap.map(|cap| cap as f32) {
        Some(cap) => logits
            .iter_mut()
            .for_each(|x| *x = cap * (*x * scale / cap).tanh()),
        None if scale != 1.0 => logits.iter_mut().for_each(|x| *x *= scale),
        None => {}
    }
}
