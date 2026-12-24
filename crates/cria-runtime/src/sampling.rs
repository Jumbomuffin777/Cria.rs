//! Token sampling. A request with a fixed seed gets the same tokens under any load, because logits
//! do not depend on what else runs in the same step.

use crate::math::top1_argmax;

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
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    /// The next token after `logits`. Greedy requests do not use up random numbers.
    pub fn draw(&self, logits: &[f32], dice: &mut Dice) -> u32 {
        if self.is_greedy() {
            top1_argmax(logits) as u32
        } else {
            dice.draw(&self.distribution(logits))
        }
    }

    /// Tokens that can be drawn after `logits`, most likely first. The probabilities add up to one.
    pub fn distribution(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        if self.is_greedy() {
            return vec![(top1_argmax(logits) as u32, 1.0)];
        }
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let by_logit = |a: &u32, b: &u32| {
            let (x, y) = (logits[*a as usize], logits[*b as usize]);
            y.total_cmp(&x).then(a.cmp(b))
        };
        if self.top_k > 0 && self.top_k < order.len() {
            order.select_nth_unstable_by(self.top_k - 1, by_logit);
            order.truncate(self.top_k);
        }
        order.sort_unstable_by(by_logit);
        let high = logits[order[0] as usize];
        let weight = |t: &u32| f64::from((logits[*t as usize] - high) / self.temperature).exp();
        let total: f64 = order.iter().map(weight).sum();
        let mut kept = Vec::new();
        let mut sum = 0.0;
        for t in &order {
            let p = weight(t) / total;
            kept.push((*t, p));
            sum += p;
            if sum >= f64::from(self.top_p) {
                break;
            }
        }
        kept.into_iter()
            .map(|(t, p)| (t, (p / sum) as f32))
            .collect()
    }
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

    /// Draw from `(token, weight)` pairs. The weights need not add up to one.
    pub fn draw(&mut self, weights: &[(u32, f32)]) -> u32 {
        let total: f32 = weights.iter().map(|w| w.1).sum();
        let mut left = self.roll() * total;
        for &(token, weight) in weights {
            left -= weight;
            if left < 0.0 {
                return token;
            }
        }
        weights.last().expect("nothing to draw from").0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_keep_the_most_likely_tokens() {
        let logits = [1.0, 3.0, 2.0, 3.0, -1.0];
        assert_eq!(Sampling::default().distribution(&logits[..3]), [(1, 1.0)]);
        let mut s = Sampling {
            temperature: 1.0,
            ..Default::default()
        };
        let all = s.distribution(&logits);
        let order: Vec<_> = all.iter().map(|d| d.0).collect();
        assert_eq!(order, [1, 3, 2, 0, 4]);
        assert!((all.iter().map(|d| d.1).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((all[2].1 / all[0].1 - (-1.0f32).exp()).abs() < 1e-6);
        s.top_k = 3;
        assert_eq!(s.distribution(&logits).len(), 3);
        // The two best tokens hold 0.84 of these three.
        s.top_p = 0.8;
        assert_eq!(s.distribution(&logits), [(1, 0.5), (3, 0.5)]);
        // At low temperature the third one has no measurable share left.
        s.temperature = 0.01;
        s.top_p = 1.0;
        assert_eq!(s.distribution(&logits), [(1, 0.5), (3, 0.5)]);
    }

    #[test]
    fn draws_follow_the_weights() {
        let mut dice = Dice::new(7);
        let weights = [(5, 0.2), (6, 0.5), (9, 0.3)];
        let mut counts = std::collections::HashMap::new();
        for _ in 0..20_000 {
            *counts.entry(dice.draw(&weights)).or_insert(0) += 1;
        }
        for (token, p) in weights {
            let share = counts[&token] as f32 / 20_000.0;
            assert!((share - p).abs() < 0.015, "token {token}: {share}");
        }
        let draws = |seed| {
            let mut dice = Dice::new(seed);
            (0..8).map(|_| dice.draw(&weights)).collect::<Vec<_>>()
        };
        assert_eq!(draws(1), draws(1));
        assert_ne!(draws(1), draws(2));
    }
}
