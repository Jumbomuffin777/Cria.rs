//! Token sampling. A request with a fixed seed gets the same tokens under any load, because logits
//! do not depend on what else runs in the same step.

use crate::RuntimeError;
use crate::math::top1_argmax;
use std::path::Path;

/// How tokens are drawn. The default is greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Zero always takes the most likely token.
    pub temperature: f32,
    /// Keep this many of the most likely tokens. Zero keeps all.
    pub top_k: usize,
    /// Keep the smallest set of tokens that reaches this probability.
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

impl Sampling {
    /// The settings that a model was published with, from `generation_config.json` in `dir`. Without
    /// that file, tokens are drawn just as likely as the model says.
    pub fn from_dir(dir: &Path) -> Result<Self, RuntimeError> {
        #[derive(Default, serde::Deserialize)]
        struct File {
            do_sample: Option<bool>,
            temperature: Option<f32>,
            top_k: Option<usize>,
            top_p: Option<f32>,
        }
        let path = dir.join("generation_config.json");
        let fail =
            |e: &dyn std::fmt::Display| RuntimeError::Model(format!("{}: {e}", path.display()));
        let file = match std::fs::read(&path) {
            Ok(json) => serde_json::from_slice(&json).map_err(|e| fail(&e))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => File::default(),
            Err(e) => return Err(fail(&e)),
        };
        if file.do_sample == Some(false) {
            return Ok(Self::default());
        }
        Ok(Self {
            temperature: file.temperature.unwrap_or(1.0),
            top_k: file.top_k.unwrap_or(0),
            top_p: file.top_p.unwrap_or(1.0),
            seed: 0,
        })
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    /// Draw the next token after `logits`, and tell how likely it was. Greedy requests do not use up
    /// random numbers.
    ///
    /// The random number is a point on the line of all tokens, most likely first. Two models that
    /// mostly agree therefore draw the same token with the same number.
    pub fn draw(&self, logits: &[f32], dice: &mut Dice) -> (u32, f32) {
        if self.is_greedy() {
            return (top1_argmax(logits) as u32, 1.0);
        }
        let roll = f64::from(dice.roll());
        let high = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let weight = |logit: f32| (f64::from(logit - high) / f64::from(self.temperature)).exp();
        let (most, everything) = match self.top_k {
            0 => (logits.len(), logits.iter().map(|&l| weight(l)).sum()),
            k => (k.min(logits.len()), 0.0),
        };
        // Few tokens carry most of the weight, so sorting more of them is rarely needed.
        let mut count = if self.top_k == 0 { most.min(64) } else { most };
        loop {
            let kept = most_likely(logits, count);
            let sums: Vec<f64> = kept
                .iter()
                .scan(0.0, |sum, k| {
                    *sum += weight(k.0);
                    Some(*sum)
                })
                .collect();
            let last = *sums.last().expect("at least one token");
            let total = if self.top_k == 0 { everything } else { last };
            let nucleus = match self.top_p {
                p if p >= 1.0 => Some(total),
                p => {
                    let enough = f64::from(p) * total;
                    sums.iter().copied().find(|&sum| sum >= enough)
                }
            };
            let nucleus = nucleus.or((count == most).then_some(last));
            let token = nucleus.and_then(|n| sums.iter().position(|&sum| sum > roll * n));
            if let Some((n, i)) = nucleus.zip(token.or((count == most).then_some(count - 1))) {
                return (kept[i].1, (weight(kept[i].0) / n) as f32);
            }
            count = (8 * count).min(most);
        }
    }
}

/// The `count` most likely tokens with their logits, in order. Equal ones are ordered by number.
fn most_likely(logits: &[f32], count: usize) -> Vec<(f32, u32)> {
    const BLOCK: usize = 256;
    let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let mut best = Vec::with_capacity(4 * count + BLOCK);
    // At least `count` tokens reach this, so blocks below it can be skipped.
    let mut floor = f32::NEG_INFINITY;
    for (start, block) in (0u32..).step_by(BLOCK).zip(logits.chunks(BLOCK)) {
        let high = block.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        if high < floor {
            continue;
        }
        let tokens = block.iter().copied().zip(start..);
        best.extend(tokens.filter(|t| t.0 >= floor));
        if best.len() >= 4 * count {
            best.select_nth_unstable_by(count - 1, order);
            best.truncate(count);
            floor = best[count - 1].0;
        }
    }
    best.sort_unstable_by(order);
    best.truncate(count);
    best
}

/// Random numbers of one request (SplitMix64).
#[derive(Debug, Clone)]
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// A number in `[0, 1)`.
    pub fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every token that `s` can draw, with its probability, most likely first.
    fn distribution(s: &Sampling, logits: &[f32]) -> Vec<(u32, f32)> {
        let mut seen = Vec::new();
        for seed in 0..1000 {
            let drawn = s.draw(logits, &mut Dice::new(seed));
            if !seen.contains(&drawn) {
                seen.push(drawn);
            }
        }
        seen.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        seen
    }

    #[test]
    fn filters_keep_the_most_likely_tokens() {
        let logits = [1.0, 3.0, 2.0, 3.0, -1.0];
        assert_eq!(distribution(&Sampling::default(), &logits), [(1, 1.0)]);
        let mut s = Sampling {
            temperature: 1.0,
            ..Default::default()
        };
        let all = distribution(&s, &logits);
        let order: Vec<_> = all.iter().map(|d| d.0).collect();
        assert_eq!(order, [1, 3, 2, 0, 4]);
        assert!((all.iter().map(|d| d.1).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((all[2].1 / all[0].1 - (-1.0f32).exp()).abs() < 1e-6);
        s.top_k = 3;
        assert_eq!(distribution(&s, &logits).len(), 3);
        // The two best tokens hold 0.84 of these three.
        s.top_p = 0.8;
        assert_eq!(distribution(&s, &logits), [(1, 0.5), (3, 0.5)]);
        s.top_p = 0.0;
        assert_eq!(distribution(&s, &logits), [(1, 1.0)]);
        // At low temperature the third one has no measurable share left.
        s.temperature = 0.01;
        s.top_p = 1.0;
        assert_eq!(distribution(&s, &logits), [(1, 0.5), (3, 0.5)]);
    }

    /// Logits of a large vocabulary with many equal values.
    fn many(seed: u64) -> Vec<f32> {
        let mut dice = Dice::new(seed);
        (0..3000)
            .map(|_| (dice.roll() * 400.0).floor() / 40.0)
            .collect()
    }

    #[test]
    fn published_settings_are_read() {
        let dir = tempfile::tempdir().unwrap();
        let read = |json: &str| {
            std::fs::write(dir.path().join("generation_config.json"), json).unwrap();
            Sampling::from_dir(dir.path())
        };
        let likely = Sampling {
            temperature: 1.0,
            ..Default::default()
        };
        assert_eq!(Sampling::from_dir(dir.path()).unwrap(), likely);
        let s = read(r#"{"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95}"#);
        assert_eq!((s.unwrap().temperature, likely.top_k), (0.6, 0));
        assert!(
            read(r#"{"do_sample": false, "top_k": 20}"#)
                .unwrap()
                .is_greedy()
        );
        assert!(read("{").is_err());
    }

    #[test]
    fn finds_the_same_tokens_as_a_full_sort() {
        let logits = many(3);
        let mut sorted: Vec<_> = logits.iter().copied().zip(0u32..).collect();
        sorted.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for count in [1, 20, 64, 700, 3000] {
            assert_eq!(most_likely(&logits, count), sorted[..count]);
        }
    }

    #[test]
    fn draws_follow_the_probabilities() {
        // The weight is spread over hundreds of tokens here, so a first look at a few is not enough.
        let logits = many(4);
        let weights: Vec<f64> = logits.iter().map(|&l| f64::from(l).exp()).collect();
        let total: f64 = weights.iter().sum();
        let s = Sampling {
            temperature: 1.0,
            ..Default::default()
        };
        let mut dice = Dice::new(7);
        let mut above = 0;
        for _ in 0..1000 {
            let (token, chance) = s.draw(&logits, &mut dice);
            let expected = weights[token as usize] / total;
            assert!((f64::from(chance) / expected - 1.0).abs() < 1e-5);
            above += usize::from(logits[token as usize] >= 9.0);
        }
        let likely = logits.iter().zip(&weights).filter(|(l, _)| **l >= 9.0);
        let share = likely.map(|(_, w)| w).sum::<f64>() / total;
        assert!(
            (above as f64 / 1000.0 - share).abs() < 0.06,
            "{above}, {share}"
        );
        // A request draws the same tokens every time.
        let draws = |seed| {
            let mut dice = Dice::new(seed);
            (0..8)
                .map(|_| s.draw(&logits, &mut dice).0)
                .collect::<Vec<_>>()
        };
        assert_eq!(draws(1), draws(1));
        assert_ne!(draws(1), draws(2));
    }
}
