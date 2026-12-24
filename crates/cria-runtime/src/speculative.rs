//! Speculative decoding: a drafter guesses the next tokens, and the model checks all of them in one
//! step.
//!
//! The check draws every token from the model's own distribution, with the same random number as
//! without drafts, and keeps a guess only if it is the token that was drawn. Drafts can therefore
//! never change an answer, greedy or sampled. For a single guess this is rejection sampling: it is
//! accepted with the probability that the model gives it, and otherwise replaced by a draw from the
//! rest.

use crate::RuntimeError;
use crate::executor::Executor;
use crate::sampling::{Dice, Sampling};
use std::ops::Range;

/// One sequence after a step.
#[derive(Debug, Clone)]
pub struct DraftSlot<'a> {
    pub slot: usize,
    /// Every known token. The last one may not have been processed yet.
    pub tokens: &'a [u32],
    /// Rows of the last step that belong to the sequence, and the position of the first one.
    /// Rejected drafts are left out.
    pub rows: Range<usize>,
    pub pos: usize,
    /// Most tokens to guess. Zero while the prompt is not complete.
    pub limit: usize,
    pub sampling: Sampling,
    /// Copy of the random numbers that the check will use.
    pub dice: Dice,
    /// How well earlier guesses for this sequence matched their estimated chances.
    pub calibration: &'a Calibration,
}

/// Guesses for one sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    tokens: Vec<u32>,
    /// Estimated chance of each guess, given that the ones before it are right.
    chances: Vec<f32>,
    /// Leading guesses that are worth checking, and the chance that all of them are right.
    rows: usize,
    combined: f32,
}

impl Default for Draft {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            chances: Vec::new(),
            rows: 0,
            combined: 1.0,
        }
    }
}

impl Draft {
    /// Add a guess. Returns whether it is worth checking. If not, further ones are not either, but
    /// this one still shows later whether the estimate was fair.
    pub fn push(&mut self, token: u32, chance: f32, slot: &DraftSlot<'_>, worth: f32) -> bool {
        let depth = self.tokens.len();
        debug_assert_eq!(depth, self.rows, "the last guess was not worth checking");
        self.tokens.push(token);
        self.chances.push(chance);
        self.combined *= (chance * slot.calibration.factor(depth)).min(1.0);
        let pays = self.combined >= worth;
        self.rows += usize::from(pays);
        pays
    }

    /// Guesses to check in the next step.
    pub fn worthy(&self) -> &[u32] {
        &self.tokens[..self.rows]
    }
}

/// Source of guesses. It may be wrong, but never changes what is generated.
pub trait SpeculativeDrafter {
    fn name(&self) -> &'static str;

    /// Guess the next tokens of every sequence that took part in the last step. Guesses whose
    /// combined chance falls below `worth` do not pay for their row.
    fn draft(
        &mut self,
        executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        worth: f32,
    ) -> Result<Vec<Draft>, RuntimeError>;

    /// A new sequence starts in `slot`.
    fn reset(&mut self, _slot: usize) {}
}

/// Continues with what followed the last few tokens earlier in the same sequence. This costs no
/// device memory and works well when an answer repeats its prompt, as in code edits.
#[derive(Debug, Clone)]
pub struct NgramLookupDrafter {
    /// Shortest and longest run of tokens to look for.
    pub shortest: usize,
    pub longest: usize,
}

impl Default for NgramLookupDrafter {
    fn default() -> Self {
        Self {
            shortest: 2,
            longest: 8,
        }
    }
}

impl NgramLookupDrafter {
    /// End and length of the longest earlier copy of the last tokens. The latest one wins.
    fn find(&self, tokens: &[u32]) -> Option<(usize, usize)> {
        let (&last, head) = tokens.split_last()?;
        let mut best = None;
        let mut length = self.shortest - 1;
        for end in (0..head.len()).rev() {
            if head[end] != last {
                continue;
            }
            let same = head[..end].iter().rev().zip(head.iter().rev());
            let run = 1 + same
                .take(self.longest - 1)
                .take_while(|(a, b)| a == b)
                .count();
            if run > length {
                (best, length) = (Some((end + 1, run)), run);
                if run == self.longest {
                    break;
                }
            }
        }
        best
    }
}

impl SpeculativeDrafter for NgramLookupDrafter {
    fn name(&self) -> &'static str {
        "ngram"
    }

    fn draft(
        &mut self,
        _executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        worth: f32,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let guess = |s: &DraftSlot<'_>| {
            let mut draft = Draft::default();
            if s.limit == 0 {
                return draft;
            }
            let Some((from, run)) = self.find(s.tokens) else {
                return draft;
            };
            // A copy that reaches the end of the sequence repeats itself.
            let period = s.tokens.len() - from;
            for i in 0..s.limit {
                // Longer copies are more likely to go on.
                let chance = 1.0 - 0.5 / (run + i) as f32;
                if !draft.push(s.tokens[from + i % period], chance, s, worth) {
                    break;
                }
            }
            draft
        };
        Ok(slots.iter().map(guess).collect())
    }
}

/// Compares the estimated chances of guesses with what really happened, by their place in a draft.
#[derive(Debug, Clone)]
pub struct Calibration {
    expected: [f32; 3],
    right: [f32; 3],
}

impl Default for Calibration {
    fn default() -> Self {
        // Start by believing the drafter, but let a few dozen guesses change that.
        Self {
            expected: [8.0; 3],
            right: [8.0; 3],
        }
    }
}

impl Calibration {
    /// Correction for the estimated chance of guess `depth`.
    pub fn factor(&self, depth: usize) -> f32 {
        let i = depth.min(2);
        self.right[i] / self.expected[i]
    }

    /// Compare a draft with the tokens that were generated instead.
    pub(crate) fn record(&mut self, draft: &Draft, tokens: &[u32]) {
        let guesses = draft.tokens.iter().zip(&draft.chances);
        for (depth, ((guess, chance), token)) in guesses.zip(tokens).enumerate() {
            let (i, right) = (depth.min(2), guess == token);
            // Old guesses fade, so the correction follows the text.
            self.expected[i] = self.expected[i] * 0.98 + chance;
            self.right[i] = self.right[i] * 0.98 + if right { 1.0 } else { 0.0 };
            if !right {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_prefers_long_then_recent_copies() {
        let d = NgramLookupDrafter::default();
        assert_eq!(d.find(&[]), None);
        assert_eq!(d.find(&[1, 2, 3]), None);
        // One equal token is not enough.
        assert_eq!(d.find(&[7, 2, 9, 2]), None);
        assert_eq!(d.find(&[1, 2, 5, 1, 2, 6, 1, 2]), Some((5, 2)));
        assert_eq!(d.find(&[9, 1, 2, 5, 1, 2, 6, 9, 1, 2]), Some((3, 3)));
        // A repeated token overlaps with itself.
        assert_eq!(d.find(&[4, 4, 4]), Some((2, 2)));
    }

    #[test]
    fn drafts_stop_where_they_no_longer_pay() {
        fn slot(calibration: &Calibration) -> DraftSlot<'_> {
            DraftSlot {
                slot: 0,
                tokens: &[1, 2],
                rows: 0..1,
                pos: 0,
                limit: 3,
                sampling: Sampling::default(),
                dice: Dice::new(0),
                calibration,
            }
        }
        let mut calibration = Calibration::default();
        let draft = |c: &Calibration| {
            let mut draft = Draft::default();
            let pushed = [5, 6, 7]
                .iter()
                .take_while(|&&t| draft.push(t, 0.8, &slot(c), 0.6));
            (pushed.count(), draft)
        };
        let (pays, last) = draft(&calibration);
        assert_eq!((pays, last.worthy()), (2, &[5, 6][..]));
        // The third guess is not checked, but it was made.
        assert_eq!(last.tokens, [5, 6, 7]);
        for _ in 0..200 {
            calibration.record(&last, &[9]);
        }
        assert!(calibration.factor(0) < 0.1);
        assert_eq!(calibration.factor(1), 1.0);
        let (pays, last) = draft(&calibration);
        assert_eq!((pays, last.worthy()), (0, &[][..]));
        // The guess alone is enough to find out that the drafter has become useful again.
        for _ in 0..200 {
            calibration.record(&last, &[5]);
        }
        assert!((calibration.factor(0) - 1.25).abs() < 0.05);
        // Now the first guess is as good as certain, so the third one pays too.
        assert_eq!(draft(&calibration).0, 3);
    }
}
