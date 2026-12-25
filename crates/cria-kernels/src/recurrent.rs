//! Device-resident Qwen4 recurrent state: gated DeltaNet and lexical (PLE) short convolutions.
//!
//! State buffers are updated in place. A state shared with a snapshot is copied first, so cloning
//! a sequence state is cheap and a checkpoint never changes. All dimensions are element counts.

use crate::ops::dequant::{exp_neg_cube, silu_f32_cube};
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};
use std::sync::Arc;

/// One buffer of sequence state with copy-on-write snapshots.
#[derive(Debug, Clone)]
pub struct DeviceState {
    data: Arc<Handle>,
    len: usize,
}

impl DeviceState {
    pub fn zeros(client: &Client, len: usize) -> Self {
        Self {
            data: Arc::new(client.create_from_slice(&vec![0; len * 4])),
            len,
        }
    }

    pub fn bytes(&self) -> usize {
        self.len * 4
    }

    /// Handle that is safe to write. Copies the buffer when a snapshot still refers to it.
    fn writable(&mut self, client: &Client) -> Handle {
        if Arc::strong_count(&self.data) > 1 {
            self.data = Arc::new(crate::resident::copy(client, &self.data, self.len));
        }
        (*self.data).clone()
    }
}

/// `ln(1 + exp(x))` without device math libraries. Accurate to about 1e-7.
#[cube]
pub(crate) fn softplus_cube(x: f32) -> f32 {
    let magnitude = select(x < 0.0f32, -x, x);
    let u = exp_neg_cube(magnitude);
    // ln(1 + u) = 2 atanh(u / (2 + u)), and the argument is at most 1/3.
    let z = u / (2.0f32 + u);
    let s = z * z;
    let series = 1.0f32
        + s * (0.33333334f32
            + s * (0.2f32
                + s * (0.14285715f32
                    + s * (0.11111111f32 + s * (0.09090909f32 + s * 0.07692308f32)))));
    select(x < 0.0f32, 0.0f32, x) + 2.0f32 * z * series
}

/// Depthwise causal convolution over a ring of `slots` past inputs, followed by SiLU.
/// Tap `t` of `taps` reads the input from `(taps - 1 - t) * dilation` steps ago.
/// The result is added to `base` when `residual` is set.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ring_conv(
    x: &[f32],
    base: &[f32],
    w: &[f32],
    ring: &mut [f32],
    out: &mut [f32],
    n: u32,
    taps: u32,
    dilation: u32,
    slots: u32,
    pos: u32,
    #[comptime] residual: bool,
) {
    let c = ABSOLUTE_POS as u32;
    if c < n {
        let now = pos % slots;
        ring[(now * n + c) as usize] = x[c as usize];
        let mut acc = 0.0f32;
        for t in 0..taps {
            let back = (taps - 1u32 - t) * dilation;
            let slot = (now + slots - back) % slots;
            acc += ring[(slot * n + c) as usize] * w[(c * taps + t) as usize];
        }
        let y = silu_f32_cube(acc);
        if residual {
            out[c as usize] = base[c as usize] + y;
        } else {
            out[c as usize] = y;
        }
    }
}

/// One gated delta-rule step. Each cube owns a value head and each unit one state column.
///
/// With unit-norm `q` and `k`, the reference decays `S`, reads `m = kS`, writes
/// `S += beta * k (v - m)` and returns `qS`. Both projections of the decayed state are collected in
/// one pass, so the output needs no second read of the updated state.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn delta_rule(
    qkv: &[f32],
    a: &[f32],
    b: &[f32],
    rate: &[f32],
    bias: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    key_heads: u32,
    group: u32,
    dk: u32,
    dv: u32,
    eps: f32,
) {
    let h = CUBE_POS_X;
    let j = UNIT_POS_X;
    let q0 = h / group * dk;
    let k0 = q0 + key_heads * dk;
    let s0 = h * dk * dv + j;
    let mut qq = 0.0f32;
    let mut kk = 0.0f32;
    let mut qk = 0.0f32;
    let mut qs = 0.0f32;
    let mut ks = 0.0f32;
    for i in 0..dk {
        let q = qkv[(q0 + i) as usize];
        let k = qkv[(k0 + i) as usize];
        let s = state[(s0 + i * dv) as usize];
        qq += q * q;
        kk += k * k;
        qk += q * k;
        qs += q * s;
        ks += k * s;
    }
    let iq = 1.0f32 / (f32::sqrt(qq + eps) * f32::sqrt(dk as f32));
    let ik = 1.0f32 / f32::sqrt(kk + eps);
    let decay = exp_neg_cube(rate[h as usize] * softplus_cube(a[h as usize] + bias[h as usize]));
    let beta = 1.0f32 / (1.0f32 + exp_neg_cube(b[h as usize]));
    let v = qkv[(2u32 * key_heads * dk + h * dv + j) as usize];
    let delta = beta * (v - decay * ks * ik);
    out[(h * dv + j) as usize] = decay * qs * iq + qk * iq * ik * delta;
    for i in 0..dk {
        let at = (s0 + i * dv) as usize;
        state[at] = decay * state[at] + qkv[(k0 + i) as usize] * ik * delta;
    }
}

/// RMS-normalize each head with shared weights and gate it: `norm(x) * w * sigmoid(z)`.
#[cube(launch_unchecked)]
fn gated_head_norm(x: &[f32], w: &[f32], z: &[f32], out: &mut [f32], width: u32, eps: f32) {
    let lanes = row_lanes().comptime();
    let start = (CUBE_POS_X * width) as usize;
    let mut sum = 0.0f32;
    let mut j = UNIT_POS_X as usize;
    while j < width as usize {
        let v = x[start + j];
        sum += v * v;
        j += lanes;
    }
    let inv = 1.0f32 / f32::sqrt(row_sum(sum) / (width as f32) + eps);
    let mut i = UNIT_POS_X as usize;
    while i < width as usize {
        let gate = 1.0f32 + exp_neg_cube(z[start + i]);
        out[start + i] = x[start + i] * inv * w[i] / gate;
        i += lanes;
    }
}

/// Learned tensors of one DeltaNet layer that stay in full precision.
#[derive(Debug, Clone)]
pub struct DeltaNetWeights {
    pub conv: Handle,
    pub norm: Handle,
    /// `exp(A_log)`.
    pub rate: Handle,
    pub bias: Handle,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub taps: usize,
}

impl DeltaNetWeights {
    fn conv_dim(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

/// Convolution ring and per-head matrices of one DeltaNet layer.
#[derive(Debug, Clone)]
pub struct DeviceDeltaNet {
    ring: DeviceState,
    heads: DeviceState,
}

impl DeviceDeltaNet {
    pub fn new(client: &Client, w: &DeltaNetWeights) -> Self {
        Self {
            ring: DeviceState::zeros(client, w.conv_dim() * w.taps),
            heads: DeviceState::zeros(client, w.value_heads * w.key_dim * w.value_dim),
        }
    }

    pub fn bytes(&self) -> usize {
        self.ring.bytes() + self.heads.bytes()
    }

    /// Read back the `[value_heads, key_dim, value_dim]` state.
    pub fn head_state(&self, client: &Client) -> Vec<f32> {
        let bytes = client.read_one((*self.heads.data).clone());
        bytemuck::cast_slice(&bytes.expect("device state readback")).to_vec()
    }

    /// Advance one token at sequence position `pos`. Returns the input of the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        c: &Client,
        w: &DeltaNetWeights,
        pos: usize,
        qkv: Handle,
        z: Handle,
        a: Handle,
        b: Handle,
        eps: f32,
    ) -> Handle {
        let n = w.conv_dim();
        let width = w.value_heads * w.value_dim;
        let heads = self.heads.writable(c);
        let mixed = conv(
            c,
            &mut self.ring,
            qkv,
            None,
            w.conv.clone(),
            n,
            w.taps,
            1,
            pos,
        );
        let raw = c.empty(width * 4);
        let out = c.empty(width * 4);
        unsafe {
            delta_rule::launch_unchecked(
                c,
                CubeCount::Static(w.value_heads as u32, 1, 1),
                CubeDim::new_1d(w.value_dim as u32),
                BufferArg::from_raw_parts(mixed, n),
                BufferArg::from_raw_parts(a, w.value_heads),
                BufferArg::from_raw_parts(b, w.value_heads),
                BufferArg::from_raw_parts(w.rate.clone(), w.value_heads),
                BufferArg::from_raw_parts(w.bias.clone(), w.value_heads),
                BufferArg::from_raw_parts(heads, self.heads.len),
                BufferArg::from_raw_parts(raw.clone(), width),
                w.key_heads as u32,
                (w.value_heads / w.key_heads) as u32,
                w.key_dim as u32,
                w.value_dim as u32,
                eps,
            );
            gated_head_norm::launch_unchecked(
                c,
                CubeCount::Static(w.value_heads as u32, 1, 1),
                rows::single(c),
                BufferArg::from_raw_parts(raw, width),
                BufferArg::from_raw_parts(w.norm.clone(), w.value_dim),
                BufferArg::from_raw_parts(z, width),
                BufferArg::from_raw_parts(out.clone(), width),
                w.value_dim as u32,
                eps,
            );
        }
        out
    }
}

/// Run [`ring_conv`] on a ring that holds `ring.len / n` steps.
#[allow(clippy::too_many_arguments)]
fn conv(
    c: &Client,
    ring: &mut DeviceState,
    x: Handle,
    residual: Option<Handle>,
    w: Handle,
    n: usize,
    taps: usize,
    dilation: usize,
    pos: usize,
) -> Handle {
    let slots = ring.len / n;
    assert!(slots > (taps - 1) * dilation);
    let data = ring.writable(c);
    let out = c.empty(n * 4);
    unsafe {
        ring_conv::launch_unchecked(
            c,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x.clone(), n),
            BufferArg::from_raw_parts(residual.clone().unwrap_or(x), n),
            BufferArg::from_raw_parts(w, n * taps),
            BufferArg::from_raw_parts(data, ring.len),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
            taps as u32,
            dilation as u32,
            slots as u32,
            (pos % slots) as u32,
            residual.is_some(),
        );
    }
    out
}

/// Gate the shared lexical value into every residual stream.
#[cube(launch_unchecked)]
fn lexical_gate(key: &[f32], query: &[f32], value: &[f32], out: &mut [f32], width: u32) {
    let lanes = row_lanes().comptime();
    let start = (CUBE_POS_X * width) as usize;
    let mut dot = 0.0f32;
    let mut j = UNIT_POS_X as usize;
    while j < width as usize {
        dot += key[start + j] * query[start + j];
        j += lanes;
    }
    let raw = row_sum(dot) / f32::sqrt(width as f32);
    let magnitude = select(raw < 0.0f32, -raw, raw);
    let root = f32::sqrt(select(magnitude < 0.000001f32, 0.000001f32, magnitude));
    let signed = select(raw < 0.0f32, -root, select(raw > 0.0f32, root, 0.0f32));
    let gate = 1.0f32 / (1.0f32 + exp_neg_cube(signed));
    let mut i = UNIT_POS_X as usize;
    while i < width as usize {
        out[start + i] = gate * value[i];
        i += lanes;
    }
}

/// Past normalized lexical deltas for the dilated short convolution.
#[derive(Debug, Clone)]
pub struct DeviceLexical {
    ring: DeviceState,
}

/// Full-precision tensors of the lexical layer. Norm weights already include their `1 +` offset.
#[derive(Debug, Clone)]
pub struct LexicalWeights {
    pub conv: Handle,
    pub key_norm: Handle,
    pub query_norm: Handle,
    pub conv_norm: Handle,
    pub streams: usize,
    pub hidden: usize,
    pub taps: usize,
    pub dilation: usize,
}

impl DeviceLexical {
    pub fn new(client: &Client, w: &LexicalWeights) -> Self {
        let slots = (w.taps - 1) * w.dilation + 1;
        Self {
            ring: DeviceState::zeros(client, slots * w.streams * w.hidden),
        }
    }

    pub fn bytes(&self) -> usize {
        self.ring.bytes()
    }

    /// Delta to add to the residual streams `x` at sequence position `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        c: &Client,
        w: &LexicalWeights,
        pos: usize,
        x: Handle,
        key: Handle,
        value: Handle,
        eps: f32,
    ) -> Handle {
        let (b, h, n) = (w.streams, w.hidden, w.streams * w.hidden);
        let norm = |x, weight: &Handle| crate::resident::normalize(c, x, weight.clone(), b, h, eps);
        let key = norm(key, &w.key_norm);
        let query = norm(x, &w.query_norm);
        let gated = c.empty(n * 4);
        unsafe {
            lexical_gate::launch_unchecked(
                c,
                CubeCount::Static(b as u32, 1, 1),
                rows::single(c),
                BufferArg::from_raw_parts(key, n),
                BufferArg::from_raw_parts(query, n),
                BufferArg::from_raw_parts(value, h),
                BufferArg::from_raw_parts(gated.clone(), n),
                h as u32,
            );
        }
        let normed = norm(gated.clone(), &w.conv_norm);
        conv(
            c,
            &mut self.ring,
            normed,
            Some(gated),
            w.conv.clone(),
            n,
            w.taps,
            w.dilation,
            pos,
        )
    }
}
