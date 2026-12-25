//! Measures kernel variants on the engine's own weights and buffers.

use super::batch::{BatchEngine, Block};
use super::*;
use crate::tuning::{Operation, TuneCache, Winner};
use cria_kernels::batch::gemm::{Fuse, Geometry, Matrix, gemm};
use cria_kernels::batch::moe::{ExpertBuffers, ExpertGeometry, experts};
use cria_kernels::batch::{OUTPUTS, ROWS};
use std::cell::Cell;
use std::collections::HashMap;
use std::time::Instant;

/// Tuned variants. Anything that was not tuned uses the built-in choice.
#[derive(Debug, Clone, Default)]
pub(super) struct Tuned {
    choices: HashMap<Operation, Winner>,
}

/// Result of [`BatchEngine::tune`].
#[derive(Debug, Clone, Default)]
pub struct TuneReport {
    /// Operations found in the cache, and measured now.
    pub cached: usize,
    pub measured: usize,
    /// Operations that keep the built-in choice, because other programs disturbed the measurements.
    pub disturbed: usize,
    pub seconds: f64,
    /// Those from the cache, and then those measured now.
    pub winners: Vec<(Operation, Winner)>,
}

impl TuneReport {
    /// What was measured now.
    pub fn new_winners(&self) -> &[(Operation, Winner)] {
        &self.winners[self.cached..]
    }
}

fn dtype(w: &Matrix) -> &'static str {
    if w.scales.is_some() { "mxfp8" } else { "bf16" }
}

fn product_name(fuse: Fuse) -> &'static str {
    match fuse {
        Fuse::None => "product",
        Fuse::Activate { .. } => "activated product",
        Fuse::Glu => "gated product",
    }
}

impl Tuned {
    pub fn product(&self, w: &Matrix, fuse: Fuse, rows: usize) -> Geometry {
        let op = Operation {
            name: product_name(fuse),
            shape: [w.m, w.k],
            dtype: dtype(w),
            rows,
        };
        match self.choices.get(&op) {
            Some(c) => Geometry {
                tile: c.tile,
                run: c.run,
                split: c.split,
            },
            None => default_product(w, rows),
        }
    }

    pub fn experts(
        &self,
        e: &cria_kernels::batch::moe::ExpertPlanes,
        rows: usize,
    ) -> ExpertGeometry {
        match self
            .choices
            .get(&expert_operation(e.nv, e.inner, e.hidden, rows))
        {
            Some(c) => ExpertGeometry {
                grouped: c.tile > 0,
                run: c.run,
            },
            None => default_experts(rows),
        }
    }
}

fn expert_operation(nv: bool, inner: usize, hidden: usize, rows: usize) -> Operation {
    Operation {
        name: "experts",
        shape: [inner, hidden],
        dtype: if nv { "nvfp4" } else { "mxfp4" },
        rows,
    }
}

/// Launch shape of a product. Few, wide rows are split so that enough planes take part.
fn default_product(w: &Matrix, rows: usize) -> Geometry {
    // Reading a huge matrix takes longer than using it, so more rows share each read.
    let huge = w.m > 1 << 16;
    Geometry {
        tile: rows.min(if huge { 16 } else { 8 }),
        run: if w.m <= 512 || huge { 4 } else { 2 },
        split: w.m <= 512,
    }
}

/// A few rows share too little to pay for the grouping.
fn default_experts(rows: usize) -> ExpertGeometry {
    ExpertGeometry {
        grouped: rows >= 8,
        run: 2,
    }
}

/// Measures launches, and notices when other programs use the device too.
struct Stopwatch {
    /// Keep every measurement.
    anyway: bool,
    /// Measurements of the current operation and of all, and how many of them were steady.
    current: Cell<(usize, usize)>,
    total: Cell<(usize, usize)>,
}

impl Stopwatch {
    fn new(anyway: bool) -> Self {
        Self {
            anyway,
            current: Cell::default(),
            total: Cell::default(),
        }
    }

    /// Typical time of a launch. `run` launches as often as it is told, and returns the microseconds of one.
    /// Work of another program in between spreads the samples, and then they are taken again.
    fn measure(
        &self,
        run: &dyn Fn(usize) -> Result<f64, RuntimeError>,
    ) -> Result<f64, RuntimeError> {
        run(1)?;
        let count = ((1200.0 / run(4)?) as usize).clamp(2, 40);
        let mut typical = f64::INFINITY;
        let mut steady = false;
        for _ in 0..3 {
            let mut times = [0.0; 5];
            for time in &mut times {
                *time = run(count)?;
            }
            times.sort_by(f64::total_cmp);
            typical = typical.min(times[1]);
            steady = times[3] < 1.2 * times[0];
            if steady {
                break;
            }
        }
        for counter in [&self.current, &self.total] {
            let (all, good) = counter.get();
            counter.set((all + 1, good + usize::from(steady)));
        }
        Ok(typical)
    }

    /// Whether the measurements since the last call can tell variants apart.
    fn settle(&self) -> bool {
        let (all, good) = self.current.take();
        self.anyway || 10 * good >= 9 * all
    }

    /// Whether the device is so busy that measuring more makes no sense.
    fn is_hopeless(&self) -> bool {
        let (all, good) = self.total.get();
        !self.anyway && all >= 40 && 2 * good < all
    }
}

/// Runs `launch` as often as it is told, and returns the microseconds of one.
fn timed<'a>(
    c: &'a Client,
    launch: impl Fn() + 'a,
) -> impl Fn(usize) -> Result<f64, RuntimeError> + 'a {
    move |count| {
        let start = Instant::now();
        (0..count).for_each(|_| launch());
        let done = pollster::block_on(c.sync());
        done.map_err(|e| RuntimeError::Readback(format!("{e:?}")))?;
        Ok(start.elapsed().as_secs_f64() * 1e6 / count as f64)
    }
}

/// Launch shapes worth trying. More accumulators than this spill on some devices.
fn candidates(w: &Matrix, rows: usize) -> Vec<Geometry> {
    let tiles: Vec<usize> = match rows {
        0..=4 => vec![rows],
        5..=8 => vec![4, 8],
        _ => vec![8, 16],
    };
    let mut all = Vec::new();
    for split in [false, true] {
        // Splitting pays off when there are too few rows to keep all planes busy.
        if (split && w.m > 4096) || (!split && w.m < 128) {
            continue;
        }
        for &tile in &tiles {
            for run in [1, 2, 4, 8] {
                if tile * run <= 64 {
                    all.push(Geometry { tile, run, split });
                }
            }
        }
    }
    all
}

impl BatchEngine {
    /// Take the fastest kernel variants from `cache`, and measure the ones it does not know. The
    /// engine must not hold sequences, because the measurements overwrite its row buffers.
    ///
    /// Measurements that other programs on the device disturbed are only used with `anyway`.
    pub fn tune(
        &mut self,
        cache: Option<&TuneCache>,
        anyway: bool,
    ) -> Result<TuneReport, RuntimeError> {
        crate::recording::ignore_other_recordings();
        let start = Instant::now();
        let watch = Stopwatch::new(anyway);
        let mut report = TuneReport::default();
        let capacities: Vec<usize> = std::iter::successors(Some(1), |r| Some(r * 2))
            .take_while(|&r| r <= self.step.max_rows)
            .collect();
        let products = self.tuned_products();
        let mut new = Vec::new();
        self.fill_inputs();
        for (w, fuse) in &products {
            let large = w.m == self.lm_head.m;
            let limit = if large {
                self.step.max_outputs
            } else {
                self.step.max_rows
            };
            // Only the capacities that steps really dispatch.
            let rows: Vec<usize> = if large {
                vec![limit]
            } else {
                capacities.clone()
            };
            let op = |rows| Operation {
                name: product_name(*fuse),
                shape: [w.m, w.k],
                dtype: dtype(w),
                rows,
            };
            let known = match &cache {
                Some(cache) => rows
                    .iter()
                    .map(|&r| cache.find(&op(r)))
                    .collect::<Result<Option<Vec<_>>, _>>()?,
                None => None,
            };
            if let Some(known) = known {
                report.cached += known.len();
                report
                    .winners
                    .extend(rows.iter().map(|&r| op(r)).zip(known));
                continue;
            }
            if !watch.is_hopeless() {
                let winners = self.tune_product(&watch, w, *fuse, &rows)?;
                if watch.settle() {
                    new.extend(rows.iter().map(|&r| op(r)).zip(winners));
                    continue;
                }
            }
            report.disturbed += rows.len();
        }
        let e = self.layers[0].experts.clone();
        for &rows in &capacities {
            let op = expert_operation(e.nv, e.inner, e.hidden, rows);
            let known = cache.as_ref().map(|c| c.find(&op)).transpose()?.flatten();
            if let Some(winner) = known {
                report.cached += 1;
                report.winners.push((op, winner));
                continue;
            }
            if !watch.is_hopeless() {
                let winner = self.tune_experts(&watch, rows)?;
                if watch.settle() {
                    new.push((op, winner));
                    continue;
                }
            }
            report.disturbed += 1;
        }
        report.measured = new.len();
        report.winners.extend(new);
        self.tuned.choices = report.winners.iter().copied().collect();
        self.graphs.recorded.clear();
        report.seconds = start.elapsed().as_secs_f64();
        Ok(report)
    }

    /// Every different product of a step.
    fn tuned_products(&self) -> Vec<(Matrix, Fuse)> {
        let activate = |up: &Matrix| Fuse::Activate {
            rows: up.k,
            divisor: self.streams.count as f32,
        };
        let mut all = Vec::new();
        for layer in &self.layers {
            let (Block::DeltaNet { proj, out, .. } | Block::Attention { proj, out, .. }) =
                &layer.block;
            for mixer in [&layer.attention_mixer, &layer.expert_mixer] {
                all.push((mixer.down.clone(), activate(&mixer.up)));
            }
            all.push((proj.clone(), Fuse::None));
            all.push((out.clone(), Fuse::None));
            all.push((layer.router.clone(), Fuse::None));
            all.push((layer.shared.clone(), Fuse::None));
            all.push((layer.shared_down.clone(), Fuse::Glu));
        }
        if let Some(lexical) = &self.lexical {
            all.push((lexical.proj.clone(), Fuse::None));
        }
        let last = &self.final_mixer;
        all.push((last.down.clone(), activate(&last.up)));
        all.push((self.lm_head.clone(), Fuse::None));
        let mut seen = std::collections::HashSet::new();
        all.retain(|(w, fuse)| seen.insert((w.m, w.k, dtype(w), product_name(*fuse))));
        all
    }

    /// Uneven activations for every row.
    fn fill_inputs(&self) {
        let n = self.step.max_rows * self.streams.count * self.streams.hidden;
        let values: Vec<f32> = (0..n)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        self.refresh(&self.streams.normed, &values);
        self.refresh(
            &self.buffers.input,
            &values[..self.step.max_rows * self.streams.hidden],
        );
    }

    fn set_rows(&self, rows: usize) {
        self.refresh(&self.step.header, &[rows as u32, 1, rows as u32, 0]);
    }

    fn tune_product(
        &self,
        watch: &Stopwatch,
        w: &Matrix,
        fuse: Fuse,
        capacities: &[usize],
    ) -> Result<Vec<Winner>, RuntimeError> {
        let (c, x) = (&self.client, &self.streams.normed);
        let most = capacities.last().expect("at least one row");
        let b = &self.buffers;
        let room = |buffer: &&Handle| buffer.size_in_used() >= (most * w.m * 4) as u64;
        let buffers = [&b.proj, &b.lexical_proj, &b.logits];
        let out = buffers.into_iter().find(room).expect("steps store it too");
        let at = if w.m == self.lm_head.m { OUTPUTS } else { ROWS };
        let launch = |g: Geometry, rows: usize| {
            let counted = self.step.count(at, rows);
            gemm(c, w, x.clone(), out.clone(), &counted, g, fuse);
        };
        let mut best: [Vec<Option<Winner>>; 2] = [Vec::new(), Vec::new()];
        for &rows in capacities {
            self.set_rows(rows);
            let default = default_product(w, rows);
            let base = watch.measure(&timed(c, || launch(default, rows)))?;
            let mut round: [Option<Winner>; 2] = [None, None];
            for g in candidates(w, rows) {
                let time = if g == default {
                    base
                } else {
                    watch.measure(&timed(c, || launch(g, rows)))?
                };
                let entry = &mut round[usize::from(g.split)];
                if entry.is_none_or(|e| time < e.microseconds) {
                    *entry = Some(Winner {
                        tile: g.tile,
                        run: g.run,
                        split: g.split,
                        microseconds: time,
                        default_microseconds: base,
                    });
                }
            }
            for (all, entry) in best.iter_mut().zip(round) {
                all.push(entry);
            }
        }
        // `split` changes the order of additions. It must be the same at every capacity, or a
        // result would depend on the batch.
        let total = |all: &Vec<Option<Winner>>| -> f64 {
            let relative = |w: &Winner| w.microseconds / w.default_microseconds;
            all.iter()
                .map(|w| w.as_ref().map_or(f64::INFINITY, relative))
                .sum()
        };
        let choice = usize::from(total(&best[1]) < total(&best[0]));
        let winners: Vec<Winner> = std::mem::take(&mut best[choice])
            .into_iter()
            .map(|w| w.expect("one candidate per capacity"))
            .collect();
        for (&rows, winner) in capacities.iter().zip(&winners) {
            let g = Geometry {
                tile: winner.tile,
                run: winner.run,
                split: winner.split,
            };
            let plain = Geometry {
                tile: 1,
                run: 1,
                split: winner.split,
            };
            self.set_rows(rows);
            let read = |g| {
                launch(g, rows);
                let rest = out.size_in_used() - (rows * w.m * 4) as u64;
                read_f32_handle(c, out.clone().offset_end(rest))
            };
            if read(g)? != read(plain)? {
                return Err(RuntimeError::Model(format!(
                    "a tuned kernel changed results: {}x{} with {g:?}",
                    w.m, w.k
                )));
            }
        }
        Ok(winners)
    }

    fn tune_experts(&self, watch: &Stopwatch, rows: usize) -> Result<Winner, RuntimeError> {
        let (c, k) = (&self.client, self.picks());
        let e = &self.layers[0].experts;
        self.set_rows(rows);
        // Tokens of one text share experts about as often as these picks: half of the picks are
        // distinct with 8 rows and a fifth with 64.
        let mut state = 7u64;
        let mut picks = Vec::new();
        for _ in 0..rows {
            let mut row = Vec::new();
            while row.len() < k {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(11);
                let u = (state >> 40) as f64 / (1u64 << 24) as f64;
                let expert = (e.count as f64 * u.powi(3)) as u32;
                if !row.contains(&expert) || e.count < k {
                    row.push(expert);
                }
            }
            picks.extend(row);
        }
        self.refresh(&self.experts.slots, &picks);
        self.refresh(&self.experts.weights, &vec![1.0f32 / k as f32; rows * k]);
        let x = &self.buffers.input;
        let buffers: &ExpertBuffers = &self.experts;
        let launch = |g| experts(c, &self.step, rows, e, k, x, buffers, g);
        let default = default_experts(rows);
        let base = watch.measure(&timed(c, || launch(default)))?;
        let mut best = (default, base);
        for grouped in [false, true] {
            for run in [1, 2, 4] {
                let g = ExpertGeometry { grouped, run };
                let time = watch.measure(&timed(c, || launch(g)))?;
                if time < best.1 {
                    best = (g, time);
                }
            }
        }
        let read = |g| {
            launch(g);
            let picked = &buffers.picked;
            let rest = picked.size_in_used() - (rows * k * e.hidden * 4) as u64;
            read_f32_handle(c, picked.clone().offset_end(rest))
        };
        let plain = ExpertGeometry {
            grouped: false,
            run: 1,
        };
        if read(best.0)? != read(plain)? {
            return Err(RuntimeError::Model(format!(
                "a tuned expert kernel changed results: {:?}",
                best.0
            )));
        }
        Ok(Winner {
            tile: usize::from(best.0.grouped),
            run: best.0.run,
            split: false,
            microseconds: best.1,
            default_microseconds: base,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disturbed_measurements_do_not_count() {
        let calls = Cell::new(0usize);
        let every = |n: usize, slow: f64| {
            let calls = &calls;
            move |_| {
                calls.set(calls.get() + 1);
                Ok(if calls.get().is_multiple_of(n) {
                    slow
                } else {
                    10.0
                })
            }
        };
        // Nobody else uses the device, or only for a moment.
        let watch = Stopwatch::new(false);
        for _ in 0..30 {
            assert_eq!(watch.measure(&every(1, 10.0)).unwrap(), 10.0);
        }
        assert_eq!(watch.measure(&every(8, 90.0)).unwrap(), 10.0);
        assert!(watch.settle() && !watch.is_hopeless());

        // Every other launch waits for another program. That spoils only this operation, unless it goes on.
        for _ in 0..10 {
            watch.measure(&every(2, 90.0)).unwrap();
        }
        assert!(!watch.settle() && !watch.is_hopeless());
        assert!(watch.settle());
        for _ in 0..30 {
            watch.measure(&every(2, 90.0)).unwrap();
        }
        assert!(watch.is_hopeless());

        let watch = Stopwatch::new(true);
        for _ in 0..50 {
            watch.measure(&every(2, 90.0)).unwrap();
        }
        assert!(watch.settle() && !watch.is_hopeless());
    }
}
