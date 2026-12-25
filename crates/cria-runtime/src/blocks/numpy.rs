//! The random numbers of `numpy.random.default_rng(seed)`.
//!
//! Some models hash tokens with factors that their code draws, and that no checkpoint has.

/// PCG64 behind numpy's seed sequence.
pub(super) struct Generator {
    state: u128,
    increment: u128,
}

impl Generator {
    pub(super) fn new(seed: u64) -> Self {
        let pool = pool(seed);
        let mut hash = 0x8b51_f9dd_u32;
        let mut words = [0u32; 8];
        for (i, word) in words.iter_mut().enumerate() {
            let value = pool[i % 4] ^ hash;
            hash = hash.wrapping_mul(0x58f3_8ded);
            let value = value.wrapping_mul(hash);
            *word = value ^ (value >> 16);
        }
        // Two 128-bit numbers, the high half first and each half with its low word first
        let half = |i: usize| u128::from(words[2 * i]) | u128::from(words[2 * i + 1]) << 32;
        let (start, stream) = (half(0) << 64 | half(1), half(2) << 64 | half(3));
        let mut generator = Self {
            state: 0,
            increment: stream << 1 | 1,
        };
        generator.advance();
        generator.state = generator.state.wrapping_add(start);
        generator.advance();
        generator
    }

    fn advance(&mut self) {
        const FACTOR: u128 = 2_549_297_995_355_413_924 << 64 | 4_865_540_595_714_422_341;
        let state = self.state.wrapping_mul(FACTOR);
        self.state = state.wrapping_add(self.increment);
    }

    fn next(&mut self) -> u64 {
        self.advance();
        let mixed = (self.state >> 64) as u64 ^ self.state as u64;
        mixed.rotate_right((self.state >> 122) as u32)
    }

    /// A number from zero up to `end`, which is not included and has to be larger than 2^32.
    pub(super) fn below(&mut self, end: u64) -> u64 {
        assert!(end > 1 << 32, "numpy draws smaller numbers in another way");
        let mut product = u128::from(self.next()) * u128::from(end);
        // Reject what would make some numbers more likely than others.
        let least = end.wrapping_neg() % end;
        while (product as u64) < least {
            product = u128::from(self.next()) * u128::from(end);
        }
        (product >> 64) as u64
    }
}

/// Entropy pool of a seed sequence.
fn pool(seed: u64) -> [u32; 4] {
    let mut hash = 0x43b0_d7e5_u32;
    let mut hashed = |value: u32| {
        let value = value ^ hash;
        hash = hash.wrapping_mul(0x931e_8875);
        let value = value.wrapping_mul(hash);
        value ^ (value >> 16)
    };
    let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0].map(&mut hashed);
    for from in 0..4 {
        for to in (0..4).filter(|to| *to != from) {
            let left = 0xca01_f9dd_u32.wrapping_mul(pool[to]);
            let mixed = left.wrapping_sub(0x4973_f715_u32.wrapping_mul(hashed(pool[from])));
            pool[to] = mixed ^ (mixed >> 16);
        }
    }
    pool
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `default_rng(seed).random()`, which numpy makes from the upper 53 bits of a number.
    #[test]
    fn numbers_are_those_of_numpy() {
        for (seed, expected) in [
            (0, [0.6369616873214543, 0.2697867137638703]),
            (42, [0.7739560485559633, 0.4388784397520523]),
        ] {
            let mut generator = Generator::new(seed);
            let drawn = [(); 2].map(|()| (generator.next() >> 11) as f64 / (1u64 << 53) as f64);
            assert_eq!(drawn, expected);
        }
    }

    /// `default_rng(20014).integers(0, end, size=3)`, as the first lookup of Hy4.1 Flash would draw them
    /// for 120,818 different numbers.
    #[test]
    fn bounded_numbers_are_those_of_numpy() {
        let mut generator = Generator::new(20_014);
        let end = i64::MAX as u64 / 120_818 / 2;
        let factors = [(); 3].map(|()| generator.below(end) * 2 + 1);
        assert_eq!(factors, [62749575316035, 30426722171175, 18574837598557]);
    }
}
