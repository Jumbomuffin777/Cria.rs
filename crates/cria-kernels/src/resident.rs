//! Device-side decode primitives. All dimensions are element counts.
use crate::rows::{self, row_lanes, row_sum};
use cubecl::{prelude::*, server::Handle};

#[cube(launch_unchecked)]
fn add_kernel(x: &[f32], y: &[f32], out: &mut [f32], n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        out[i] = x[i] + y[i];
    }
}

pub fn add(client: &Client, x: Handle, y: Handle, n: usize) -> Handle {
    let out = client.empty(n * 4);
    unsafe {
        add_kernel::launch_unchecked(
            client,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x, n),
            BufferArg::from_raw_parts(y, n),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
        );
    }
    out
}

#[cube(launch_unchecked)]
fn copy_cache(src: &[f32], dst: &mut [f32], n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        dst[i] = src[i];
    }
}

/// Copy the first `used` elements into a new buffer of `len` elements.
pub(crate) fn copy_into(client: &Client, src: &Handle, used: usize, len: usize) -> Handle {
    let dst = client.empty(len * 4);
    if used > 0 {
        // Two axes keep long caches within per-axis work-group limits.
        let cubes = used.div_ceil(256);
        let rows = cubes.div_ceil(65535);
        unsafe {
            copy_cache::launch_unchecked(
                client,
                CubeCount::Static(cubes.div_ceil(rows) as u32, rows as u32, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(src.clone(), used),
                BufferArg::from_raw_parts(dst.clone(), len),
                used as u32,
            );
        }
    }
    dst
}

pub(crate) fn copy(client: &Client, src: &Handle, len: usize) -> Handle {
    copy_into(client, src, len, len)
}

/// One plane per query/key head. Store the current key and value as a single cache row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn prepare(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    qn: &[f32],
    kn: &[f32],
    rope: &[f32],
    query: &mut [f32],
    cache: &mut [f32],
    nq: u32,
    nk: u32,
    d: u32,
    pos: u32,
    eps: f32,
) {
    let lanes = row_lanes().comptime();
    let key = CUBE_POS_X >= nq;
    let head = select(key, CUBE_POS_X - nq, CUBE_POS_X) as usize;
    let width = d as usize;
    let start = head * width;
    let mut ss = 0.0f32;
    let mut j = UNIT_POS_X as usize;
    while j < width {
        let val = if key { k[start + j] } else { q[start + j] };
        ss += val * val;
        j += lanes;
    }
    let inv = 1.0f32 / f32::sqrt(row_sum(ss) / (d as f32) + eps);
    let half = width / 2usize;
    let mut i = UNIT_POS_X as usize;
    while i < half {
        let a = start + i;
        let b = a + half;
        let cos = rope[i];
        let sin = rope[i + half];
        if key {
            let u = k[a] * inv * kn[i];
            let w = k[b] * inv * kn[i + half];
            let stride = (nk * d) as usize;
            let row = (pos as usize) * stride * 2usize;
            cache[row + a] = u * cos - w * sin;
            cache[row + b] = w * cos + u * sin;
            cache[row + stride + a] = v[a];
            cache[row + stride + b] = v[b];
        } else {
            let u = q[a] * inv * qn[i];
            let w = q[b] * inv * qn[i + half];
            query[a] = u * cos - w * sin;
            query[b] = w * cos + u * sin;
        }
        i += lanes;
    }
}

#[cube(launch_unchecked)]
fn score(q: &[f32], kv: &[f32], scores: &mut [f32], nq: u32, nk: u32, d: u32, count: u32) {
    let lanes = row_lanes().comptime();
    // Keep the time dimension on X to support sequences beyond the CUDA Y limit.
    let h = CUBE_POS_Y;
    let t = CUBE_POS_X;
    let q0 = (h * d) as usize;
    let k0 = ((t * 2u32 * nk + h / (nq / nk)) * d) as usize;
    let mut dot = 0.0f32;
    let mut j = UNIT_POS_X as usize;
    while j < d as usize {
        dot += q[q0 + j] * kv[k0 + j];
        j += lanes;
    }
    let total = row_sum(dot);
    if UNIT_POS_X == 0u32 {
        scores[(h * count + t) as usize] = total / f32::sqrt(d as f32);
    }
}

#[cube(launch_unchecked)]
fn weighted(scores: &[f32], kv: &[f32], out: &mut [f32], nq: u32, nk: u32, d: u32, count: u32) {
    let h = CUBE_POS_X;
    let i = UNIT_POS_X;
    let row = (h * count) as usize;
    let mut high = scores[row];
    for t in 0..count {
        let val = scores[row + t as usize];
        high = select(val > high, val, high);
    }
    let mut sum = 0.0f32;
    let mut acc = 0.0f32;
    for t in 0..count {
        let weight = crate::ops::dequant::exp_neg_cube(high - scores[row + t as usize]);
        sum += weight;
        acc += weight * kv[(((t * 2u32 + 1u32) * nk + h / (nq / nk)) * d + i) as usize];
    }
    out[(h * d + i) as usize] = acc / sum;
}

#[derive(Debug, Clone)]
pub struct DeviceKv {
    data: std::sync::Arc<Handle>,
    capacity: usize,
    pub seq_len: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn attention(
    client: &Client,
    kv: &mut Option<DeviceKv>,
    pos: usize,
    q: Handle,
    k: Handle,
    v: Handle,
    qn: Handle,
    kn: Handle,
    rope: Handle,
    nq: usize,
    nk: usize,
    d: usize,
    eps: f32,
) -> Handle {
    let stride = 2 * nk * d;
    let len = pos + 1;
    if kv
        .as_ref()
        .is_none_or(|s| s.capacity < len || std::sync::Arc::strong_count(&s.data) > 1)
    {
        let capacity = len.max(16).next_power_of_two();
        let used = pos * stride;
        let next = match kv.as_ref() {
            Some(old) => {
                assert!(pos <= old.capacity);
                copy_into(client, &old.data, used, capacity * stride)
            }
            None => {
                assert_eq!(pos, 0);
                client.empty(capacity * stride * 4)
            }
        };
        *kv = Some(DeviceKv {
            data: std::sync::Arc::new(next),
            capacity,
            seq_len: len,
        });
    }
    let current = kv.as_mut().unwrap();
    current.seq_len = len;
    let cache = (*current.data).clone();
    let query = client.empty(nq * d * 4);
    let scores = client.empty(nq * len * 4);
    let out = client.empty(nq * d * 4);
    unsafe {
        prepare::launch_unchecked(
            client,
            CubeCount::Static((nq + nk) as u32, 1, 1),
            rows::single(client),
            BufferArg::from_raw_parts(q, nq * d),
            BufferArg::from_raw_parts(k, nk * d),
            BufferArg::from_raw_parts(v, nk * d),
            BufferArg::from_raw_parts(qn, d),
            BufferArg::from_raw_parts(kn, d),
            BufferArg::from_raw_parts(rope, d),
            BufferArg::from_raw_parts(query.clone(), nq * d),
            BufferArg::from_raw_parts(cache.clone(), len * stride),
            nq as u32,
            nk as u32,
            d as u32,
            pos as u32,
            eps,
        );
        score::launch_unchecked(
            client,
            CubeCount::Static(len as u32, nq as u32, 1),
            rows::single(client),
            BufferArg::from_raw_parts(query, nq * d),
            BufferArg::from_raw_parts(cache.clone(), len * stride),
            BufferArg::from_raw_parts(scores.clone(), nq * len),
            nq as u32,
            nk as u32,
            d as u32,
            len as u32,
        );
        weighted::launch_unchecked(
            client,
            CubeCount::Static(nq as u32, 1, 1),
            CubeDim::new_1d(d as u32),
            BufferArg::from_raw_parts(scores, nq * len),
            BufferArg::from_raw_parts(cache, len * stride),
            BufferArg::from_raw_parts(out.clone(), nq * d),
            nq as u32,
            nk as u32,
            d as u32,
            len as u32,
        );
    }
    out
}

/// Every unit ranks one expert. Experts ranked below `k` store their id and unnormalized weight.
/// Ties go to the lower index, so ranks are unique.
#[cube(launch_unchecked)]
fn rank_experts(logits: &[f32], ids: &mut [u32], weights: &mut [f32], n: u32, k: u32) {
    let id = ABSOLUTE_POS as u32;
    if id < n {
        let own = logits[id as usize];
        let mut rank = 0u32;
        let mut high = own;
        for other in 0..n {
            let logit = logits[other as usize];
            let better = logit > own || (logit == own && other < id);
            rank += select(better, 1u32, 0u32);
            high = select(logit > high, logit, high);
        }
        if rank < k {
            ids[rank as usize] = id;
            weights[rank as usize] = crate::ops::dequant::exp_neg_cube(high - own);
        }
    }
}

#[cube(launch_unchecked)]
fn normalize_weights(raw: &[f32], weights: &mut [f32], k: u32) {
    let slot = ABSOLUTE_POS as u32;
    if slot < k {
        let mut sum = 0.0f32;
        for i in 0..k {
            sum += raw[i as usize];
        }
        weights[slot as usize] = raw[slot as usize] / sum;
    }
}

/// Ids and softmax weights of the `k` best experts, best first.
pub fn route(client: &Client, logits: Handle, n: usize, k: usize) -> (Handle, Handle) {
    let ids = client.empty(k * 4);
    let raw = client.empty(k * 4);
    let weights = client.empty(k * 4);
    unsafe {
        rank_experts::launch_unchecked(
            client,
            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(logits, n),
            BufferArg::from_raw_parts(ids.clone(), k),
            BufferArg::from_raw_parts(raw.clone(), k),
            n as u32,
            k as u32,
        );
        normalize_weights::launch_unchecked(
            client,
            CubeCount::Static(k.div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(raw, k),
            BufferArg::from_raw_parts(weights.clone(), k),
            k as u32,
        );
    }
    (ids, weights)
}

#[cube(launch_unchecked)]
fn group_norm(x: &[f32], w: &[f32], out: &mut [f32], width: u32, eps: f32) {
    let lanes = row_lanes().comptime();
    let start = (CUBE_POS_X * width) as usize;
    let mut j = UNIT_POS_X as usize;
    let mut ss = 0.0f32;
    while j < width as usize {
        let v = x[start + j];
        ss += v * v;
        j += lanes;
    }
    let inv = 1.0f32 / f32::sqrt(row_sum(ss) / (width as f32) + eps);
    let mut i = UNIT_POS_X as usize;
    while i < width as usize {
        out[start + i] = x[start + i] * inv * w[start + i];
        i += lanes;
    }
}

pub fn normalize(c: &Client, x: Handle, w: Handle, b: usize, h: usize, eps: f32) -> Handle {
    let n = b * h;
    let out = c.empty(n * 4);
    unsafe {
        group_norm::launch_unchecked(
            c,
            CubeCount::Static(b as u32, 1, 1),
            rows::single(c),
            BufferArg::from_raw_parts(x, n),
            BufferArg::from_raw_parts(w, n),
            BufferArg::from_raw_parts(out.clone(), n),
            h as u32,
            eps,
        );
    }
    out
}

#[cube(launch_unchecked)]
fn scaled_silu(x: &[f32], y: &mut [f32], n: u32, b: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        y[i] = crate::ops::dequant::silu_f32_cube(x[i] / (b as f32));
    }
}

pub fn activate(c: &Client, x: Handle, n: usize, b: usize) -> Handle {
    let out = c.empty(n * 4);
    unsafe {
        scaled_silu::launch_unchecked(
            c,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x, n),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
            b as u32,
        );
    }
    out
}

#[cube(launch_unchecked)]
fn collapse(x: &[f32], gates: &[f32], out: &mut [f32], b: u32, h: u32) {
    let i = ABSOLUTE_POS;
    if i < h as usize {
        let mut sum = 0.0f32;
        for stream in 0..b {
            let idx = (stream * h) as usize + i;
            sum += x[idx] / (1.0f32 + crate::ops::dequant::exp_neg_cube(gates[idx]));
        }
        out[i] = sum / (b as f32);
    }
}

pub fn mix(c: &Client, x: Handle, g: Handle, b: usize, h: usize) -> Handle {
    let out = c.empty(h * 4);
    unsafe {
        collapse::launch_unchecked(
            c,
            CubeCount::Static(h.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x, b * h),
            BufferArg::from_raw_parts(g, b * h),
            BufferArg::from_raw_parts(out.clone(), h),
            b as u32,
            h as u32,
        );
    }
    out
}

#[cube(launch_unchecked)]
fn gated_add(x: &[f32], delta: &[f32], gates: &[f32], out: &mut [f32], b: u32, h: u32, scale: f32) {
    let i = ABSOLUTE_POS;
    if i < (b * h) as usize {
        let g = gates[i / (h as usize)] / (b as f32);
        out[i] = x[i]
            + delta[i % (h as usize)] * (scale / (1.0f32 + crate::ops::dequant::exp_neg_cube(g)));
    }
}

pub fn inject(
    c: &Client,
    x: Handle,
    delta: Handle,
    gates: Handle,
    b: usize,
    h: usize,
    scale: f32,
) -> Handle {
    let out = c.empty(b * h * 4);
    unsafe {
        gated_add::launch_unchecked(
            c,
            CubeCount::Static((b * h).div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x, b * h),
            BufferArg::from_raw_parts(delta, h),
            BufferArg::from_raw_parts(gates, b),
            BufferArg::from_raw_parts(out.clone(), b * h),
            b as u32,
            h as u32,
            scale,
        );
    }
    out
}
