//! Recurrent state of all slots, advanced by whole segments.
//!
//! Every unit owns its state column and its convolution channels for the whole segment, so rows are
//! applied strictly in order. The column stays in registers and is stored once, after the last
//! certain row. Drafted rows leave only their inputs behind, and the next step replays the accepted
//! ones.

use super::{ROWS, SEGMENT_WORDS, SEGMENTS, Step, UNITS, arg, cube_sum};
use crate::ops::dequant::{exp_neg_cube, silu_f32_cube};
use crate::recurrent::{DeltaNetWeights, LexicalWeights, softplus_cube};
use crate::rows::{self, rows_of};
use cubecl::{prelude::*, server::Handle};

/// Inputs per unit and row that a convolution window keeps: query, key and value channel.
const CHANNELS: usize = 3;

/// Gated DeltaNet for one value head of one segment: causal convolution, delta rule, then a gated
/// RMS norm. `proj` holds `[qkv, a, b, z]` per row.
///
/// Two units share a state column, each with one half of its rows. A whole column would not leave
/// enough registers and would spill.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn delta_rows(
    header: &[u32],
    segments: &[u32],
    proj: &[f32],
    conv: &[f32],
    norm: &[f32],
    rate: &[f32],
    bias: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    width: u32,
    key_heads: u32,
    heads: u32,
    stride: u32,
    matrices: u32,
    windows: u32,
    eps: f32,
    #[comptime] keys: usize,
    #[comptime] dv: usize,
    #[comptime] taps: usize,
    #[comptime] drafts: usize,
) {
    let planes = rows_of(2 * dv).comptime();
    let segment = CUBE_POS_Y;
    if segment >= header[SEGMENTS] {
        terminate!();
    }
    let h = CUBE_POS_X;
    let j = UNIT_POS % (dv as u32);
    let half = UNIT_POS / dv as u32;
    let lead = half == 0u32;
    let part = comptime!(keys / 2usize);
    let at = (segment * SEGMENT_WORDS as u32) as usize;
    let slot = segments[at];
    let first = segments[at + 1];
    let rows = segments[at + 2];
    // Always zero without drafts.
    let replay = segments[at + 4];
    let kept = replay + segments[at + 5];

    let units = dv as u32;
    let dk = keys as u32;
    let own = slot * stride + matrices + (h * dk + half * part as u32) * units + j;
    let entry = CHANNELS as u32 * units + 2u32;
    let window = slot * stride + windows + h * (taps + drafts - 1) as u32 * entry;
    let pending = window + (taps - 1) as u32 * entry;

    let qkv = 2u32 * key_heads * dk + heads * units;
    let query = h / (heads / key_heads) * dk + j;
    let mut channel = Array::<u32>::new(CHANNELS);
    channel[0] = query;
    channel[1] = key_heads * dk + query;
    channel[2] = 2u32 * key_heads * dk + h * units + j;

    let mut past = Array::<f32>::new(CHANNELS * taps);
    let mut weight = Array::<f32>::new(CHANNELS * taps);
    #[unroll]
    for n in 0..CHANNELS {
        #[unroll]
        for p in 0..taps {
            weight[p * CHANNELS + n] = conv[channel[n] as usize * taps + p];
            if comptime!(p + 1 < taps) {
                // Entry 0 is dropped by the first shift below.
                past[(p + 1) * CHANNELS + n] =
                    state[(window + p as u32 * entry + n as u32 * units + j) as usize];
            }
        }
    }

    let mut column = Array::<f32>::new(part);
    #[unroll]
    for i in 0..part {
        column[i] = state[(own + i as u32 * units) as usize];
    }
    let mut pairs = Shared::<[f32]>::new_slice(4usize * dv);
    let mut squares = Shared::<[f32]>::new_slice(6usize);
    let mut shared_q = Shared::<[f32]>::new_slice(keys);
    let mut shared_k = Shared::<[f32]>::new_slice(keys);
    let mut partial = Shared::<[f32]>::new_slice(planes);
    let root = f32::sqrt(dk as f32);

    for t in 0..replay + rows {
        let live = t >= replay;
        let row = select(live, first + t - replay, 0u32);
        let line = row * width;
        let saved = pending + t * entry;
        #[unroll]
        for p in 0..taps - 1 {
            #[unroll]
            for n in 0..CHANNELS {
                past[p * CHANNELS + n] = past[(p + 1) * CHANNELS + n];
            }
        }
        #[unroll]
        for n in 0..CHANNELS {
            past[(taps - 1) * CHANNELS + n] = if live {
                proj[(line + channel[n]) as usize]
            } else {
                state[(saved + n as u32 * units + j) as usize]
            };
        }
        let a = if live {
            proj[(line + qkv + h) as usize]
        } else {
            state[(saved + CHANNELS as u32 * units) as usize]
        };
        let b = if live {
            proj[(line + qkv + heads + h) as usize]
        } else {
            state[(saved + CHANNELS as u32 * units + 1u32) as usize]
        };
        let mut mixed = Array::<f32>::new(CHANNELS);
        #[unroll]
        for n in 0..CHANNELS {
            let mut sum = 0.0f32;
            #[unroll]
            for p in 0..taps {
                sum += past[p * CHANNELS + n] * weight[p * CHANNELS + n];
            }
            mixed[n] = silu_f32_cube(sum);
        }
        if lead && j < dk {
            shared_q[j as usize] = mixed[0];
            shared_k[j as usize] = mixed[1];
        }
        sync_cube();

        let mut qq = 0.0f32;
        let mut kk = 0.0f32;
        let mut qk = 0.0f32;
        let mut qs = 0.0f32;
        let mut ks = 0.0f32;
        let mine = half as usize * part;
        #[unroll]
        for i in 0..part {
            let q = shared_q[mine + i];
            let k = shared_k[mine + i];
            qq += q * q;
            kk += k * k;
            qk += q * k;
            qs += q * column[i];
            ks += k * column[i];
        }
        let pair = j as usize * 4usize;
        pairs[pair + half as usize * 2usize] = qs;
        pairs[pair + half as usize * 2usize + 1usize] = ks;
        if j == 0u32 {
            squares[half as usize * 3usize] = qq;
            squares[half as usize * 3usize + 1usize] = kk;
            squares[half as usize * 3usize + 2usize] = qk;
        }
        sync_cube();
        let qs = pairs[pair] + pairs[pair + 2usize];
        let ks = pairs[pair + 1usize] + pairs[pair + 3usize];
        let qq = squares[0usize] + squares[3usize];
        let kk = squares[1usize] + squares[4usize];
        let qk = squares[2usize] + squares[5usize];
        let iq = 1.0f32 / (f32::sqrt(qq + eps) * root);
        let ik = 1.0f32 / f32::sqrt(kk + eps);
        let decay = exp_neg_cube(rate[h as usize] * softplus_cube(a + bias[h as usize]));
        let beta = 1.0f32 / (1.0f32 + exp_neg_cube(b));
        let delta = beta * (mixed[2] - decay * ks * ik);
        let y = decay * qs * iq + qk * iq * ik * delta;
        let write = ik * delta;
        #[unroll]
        for i in 0..part {
            column[i] = decay * column[i] + shared_k[mine + i] * write;
        }

        if t + 1u32 == kept {
            #[unroll]
            for i in 0..part {
                state[(own + i as u32 * units) as usize] = column[i];
            }
            if lead {
                #[unroll]
                for p in 0..taps - 1 {
                    #[unroll]
                    for n in 0..CHANNELS {
                        state[(window + p as u32 * entry + n as u32 * units + j) as usize] =
                            past[(p + 1) * CHANNELS + n];
                    }
                }
            }
        }
        let ss = cube_sum(&mut partial, 0, select(lead, y * y, 0.0f32));
        // Replayed inputs were read before the barriers above, so they can be overwritten. Without
        // drafts every row is certain, and this never happens.
        if t >= kept && lead {
            let saved = pending + (t - kept) * entry;
            #[unroll]
            for n in 0..CHANNELS {
                state[(saved + n as u32 * units + j) as usize] = past[(taps - 1) * CHANNELS + n];
            }
            if j == 0u32 {
                state[(saved + CHANNELS as u32 * units) as usize] = a;
                state[(saved + CHANNELS as u32 * units + 1u32) as usize] = b;
            }
        }
        if live && lead {
            let inv = 1.0f32 / f32::sqrt(ss / (units as f32) + eps);
            let z = proj[(line + qkv + 2u32 * heads + h * units + j) as usize];
            out[((row * heads + h) * units + j) as usize] =
                y * inv * norm[j as usize] / (1.0f32 + exp_neg_cube(z));
        }
    }
}

/// Where the state of one layer lives inside the state buffer, in values.
#[derive(Debug, Clone, Copy)]
pub struct Place {
    /// Values per slot.
    pub stride: usize,
    /// Offset of the layer's head matrices inside a slot. Unused by the lexical layer.
    pub matrices: usize,
    /// Offset of the layer's convolution window inside a slot.
    pub windows: usize,
}

/// The state buffer of all slots.
#[derive(Debug, Clone)]
pub struct StateBuffer {
    pub data: Handle,
    pub len: usize,
    /// Drafted rows per segment that can be replayed later.
    pub drafts: usize,
}

/// Values of one layer's head matrices.
pub fn delta_matrices(w: &DeltaNetWeights) -> usize {
    w.value_heads * w.key_dim * w.value_dim
}

/// Values of one layer's convolution windows, with room for the inputs of `drafts` rows.
pub fn delta_windows(w: &DeltaNetWeights, drafts: usize) -> usize {
    w.value_heads * (w.taps - 1 + drafts) * (CHANNELS * w.value_dim + 2)
}

/// Columns of the joint projection `[qkv, a, b, z]`.
pub fn delta_columns(w: &DeltaNetWeights) -> usize {
    2 * w.key_heads * w.key_dim + 2 * w.value_heads * w.value_dim + 2 * w.value_heads
}

/// Advance the segments of a step and write the output projection's input for every row.
#[allow(clippy::too_many_arguments)]
pub fn delta_step(
    c: &Client,
    s: &Step,
    capacity: usize,
    segments: usize,
    w: &DeltaNetWeights,
    proj: &Handle,
    state: &StateBuffer,
    place: Place,
    out: &Handle,
    eps: f32,
) {
    assert!(w.key_dim <= w.value_dim && w.key_dim.is_multiple_of(2));
    assert!(w.value_dim.is_multiple_of(32));
    let columns = delta_columns(w);
    let qkv = 2 * w.key_heads * w.key_dim + w.value_heads * w.value_dim;
    unsafe {
        delta_rows::launch_unchecked(
            c,
            CubeCount::Static(w.value_heads as u32, segments as u32, 1),
            rows::cube(c, 2 * w.value_dim),
            s.header_arg(),
            s.segments_arg(),
            arg(proj, capacity * columns),
            arg(&w.conv, qkv * w.taps),
            arg(&w.norm, w.value_dim),
            arg(&w.rate, w.value_heads),
            arg(&w.bias, w.value_heads),
            arg(&state.data, state.len),
            arg(out, capacity * w.value_heads * w.value_dim),
            columns as u32,
            w.key_heads as u32,
            w.value_heads as u32,
            place.stride as u32,
            place.matrices as u32,
            place.windows as u32,
            eps,
            w.key_dim,
            w.value_dim,
            w.taps,
            state.drafts,
        );
    }
}

/// Gate the lexical value into one stream of one row, and normalize it for the convolution.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lexical_gates(
    header: &[u32],
    x: &[f32],
    proj: &[f32],
    key_norm: &[f32],
    query_norm: &[f32],
    conv_norm: &[f32],
    gated: &mut [f32],
    normed: &mut [f32],
    h: u32,
    streams: u32,
    eps: f32,
) {
    let planes = rows_of(UNITS).comptime();
    let row = CUBE_POS_Y;
    if row >= header[ROWS] {
        terminate!();
    }
    let mut partial = Shared::<[f32]>::new_slice(3 * planes);
    let b = CUBE_POS_X;
    let stream = (row * streams + b) * h;
    let key = row * (streams + 1u32) * h + b * h;
    let value = row * (streams + 1u32) * h + streams * h;
    let mut kk = 0.0f32;
    let mut qq = 0.0f32;
    let mut kq = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let k = proj[(key + i) as usize];
        let q = x[(stream + i) as usize];
        kk += k * k;
        qq += q * q;
        kq += (k * key_norm[(b * h + i) as usize]) * (q * query_norm[(b * h + i) as usize]);
        i += UNITS as u32;
    }
    let width = h as f32;
    let ik = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, kk) / width + eps);
    let iq = 1.0f32 / f32::sqrt(cube_sum(&mut partial, planes, qq) / width + eps);
    let raw = cube_sum(&mut partial, 2 * planes, kq) * ik * iq / f32::sqrt(width);
    let magnitude = select(raw < 0.0f32, -raw, raw);
    let root = f32::sqrt(select(magnitude < 0.000001f32, 0.000001f32, magnitude));
    let signed = select(raw < 0.0f32, -root, select(raw > 0.0f32, root, 0.0f32));
    let gate = 1.0f32 / (1.0f32 + exp_neg_cube(signed));
    let mut vv = 0.0f32;
    let mut i = UNIT_POS;
    while i < h {
        let v = gate * proj[(value + i) as usize];
        vv += v * v;
        i += UNITS as u32;
    }
    sync_cube();
    let iv = 1.0f32 / f32::sqrt(cube_sum(&mut partial, 0, vv) / width + eps);
    let mut i = UNIT_POS;
    while i < h {
        let v = gate * proj[(value + i) as usize];
        gated[(stream + i) as usize] = v;
        normed[(stream + i) as usize] = v * iv * conv_norm[(b * h + i) as usize];
        i += UNITS as u32;
    }
}

/// Dilated causal convolution over past lexical values. Adds its output to the residual streams.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lexical_rows(
    header: &[u32],
    segments: &[u32],
    gated: &[f32],
    normed: &[f32],
    conv: &[f32],
    state: &mut [f32],
    x: &mut [f32],
    n: u32,
    stride: u32,
    windows: u32,
    #[comptime] taps: usize,
    #[comptime] dilation: usize,
) {
    let segment = CUBE_POS_Y;
    let channel = CUBE_POS_X * UNITS as u32 + UNIT_POS;
    if segment >= header[SEGMENTS] || channel >= n {
        terminate!();
    }
    let at = (segment * SEGMENT_WORDS as u32) as usize;
    let first = segments[at + 1];
    let rows = segments[at + 2];
    // Always zero without drafts.
    let replay = segments[at + 4];
    let kept = replay + segments[at + 5];
    let window = segments[at] * stride + windows + channel;
    let pending = window + ((taps - 1) * dilation) as u32 * n;
    let mut past = Array::<f32>::new((taps - 1) * dilation + 1);
    #[unroll]
    for p in 0..(taps - 1) * dilation {
        past[p + 1] = state[(window + p as u32 * n) as usize];
    }
    let mut weight = Array::<f32>::new(taps);
    #[unroll]
    for p in 0..taps {
        weight[p] = conv[channel as usize * taps + p];
    }
    for t in 0..replay + rows {
        let live = t >= replay;
        let line = select(live, first + t - replay, 0u32) * n + channel;
        #[unroll]
        for p in 0..(taps - 1) * dilation {
            past[p] = past[p + 1];
        }
        past[(taps - 1) * dilation] = if live {
            normed[line as usize]
        } else {
            state[(pending + t * n) as usize]
        };
        if t + 1u32 == kept {
            #[unroll]
            for p in 0..(taps - 1) * dilation {
                state[(window + p as u32 * n) as usize] = past[p + 1];
            }
        }
        // Never happens without drafts, because then every row is certain.
        if t >= kept {
            state[(pending + (t - kept) * n) as usize] = past[(taps - 1) * dilation];
        }
        if live {
            let mut sum = 0.0f32;
            #[unroll]
            for p in 0..taps {
                sum += past[p * dilation] * weight[p];
            }
            x[line as usize] += gated[line as usize] + silu_f32_cube(sum);
        }
    }
}

/// Values of the lexical convolution window, with room for the inputs of `drafts` rows.
pub fn lexical_window(w: &LexicalWeights, drafts: usize) -> usize {
    ((w.taps - 1) * w.dilation + drafts) * w.streams * w.hidden
}

/// Row buffers of the lexical layer, each `[rows, streams, hidden]`.
#[derive(Debug, Clone)]
pub struct LexicalBuffers {
    pub gated: Handle,
    pub normed: Handle,
}

/// Add the lexical memory to the residual streams `x`. `proj` holds `[key, value]` per row.
#[allow(clippy::too_many_arguments)]
pub fn lexical_step(
    c: &Client,
    s: &Step,
    capacity: usize,
    segments: usize,
    w: &LexicalWeights,
    proj: &Handle,
    x: &Handle,
    buffers: &LexicalBuffers,
    state: &StateBuffer,
    place: Place,
    eps: f32,
) {
    let (b, h) = (w.streams, w.hidden);
    let n = b * h;
    unsafe {
        lexical_gates::launch_unchecked(
            c,
            CubeCount::Static(b as u32, capacity as u32, 1),
            rows::cube(c, UNITS),
            s.header_arg(),
            arg(x, capacity * n),
            arg(proj, capacity * (n + h)),
            arg(&w.key_norm, n),
            arg(&w.query_norm, n),
            arg(&w.conv_norm, n),
            arg(&buffers.gated, capacity * n),
            arg(&buffers.normed, capacity * n),
            h as u32,
            b as u32,
            eps,
        );
        lexical_rows::launch_unchecked(
            c,
            CubeCount::Static(n.div_ceil(UNITS) as u32, segments as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            s.header_arg(),
            s.segments_arg(),
            arg(&buffers.gated, capacity * n),
            arg(&buffers.normed, capacity * n),
            arg(&w.conv, n * w.taps),
            arg(&state.data, state.len),
            arg(x, capacity * n),
            n as u32,
            place.stride as u32,
            place.windows as u32,
            w.taps,
            w.dilation,
        );
    }
}
