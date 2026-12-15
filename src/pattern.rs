//! Exact-weight random subset selection and fixed-weight bit corruption (`Domain::PatternSupport`).

use core::num::NonZeroU64;

use crate::binary::{BitOrder, Bits, BitsMut, Layout};
use crate::error::{ChannelError, check_len};
use crate::rng::{Domain, SimRng, StreamKey};

/// Fixed-weight support sampler using partial Fisher–Yates over `0..population`.
#[derive(Clone, Debug)]
pub struct PatternSampler {
    rng: SimRng,
}

impl PatternSampler {
    /// Construct a pattern sampler bound to `key` under `Domain::PatternSupport`.
    #[must_use]
    pub fn new(key: StreamKey) -> Self {
        Self {
            rng: key.rng(Domain::PatternSupport),
        }
    }

    /// Sample `selected.len()` distinct coordinates uniformly in random order without allocation.
    ///
    /// Uses V1 partial Fisher–Yates over `0..population` in caller-owned `scratch`.
    /// When `selected.is_empty()`, draws no randomness and leaves `scratch` untouched.
    ///
    /// # Panics
    /// Panics if `selected.len() > population` or `scratch.len() < population`.
    #[track_caller]
    pub fn support_into(
        &mut self,
        population: usize,
        selected: &mut [usize],
        scratch: &mut [usize],
    ) {
        let t = selected.len();
        assert!(
            t <= population,
            "PatternSampler::support_into: selected.len() = {t} exceeds population = {population}"
        );
        assert!(
            scratch.len() >= population,
            "PatternSampler::support_into: scratch.len() = {} < population = {population}",
            scratch.len()
        );
        if t == 0 {
            return;
        }
        for (i, slot) in scratch[..population].iter_mut().enumerate() {
            *slot = i;
        }
        for i in 0..t {
            let bound = NonZeroU64::new((population - i) as u64).expect("i < population");
            let j = i + self.rng.below_u64(bound) as usize;
            scratch.swap(i, j);
        }
        selected.copy_from_slice(&scratch[..t]);
    }

    /// Convenience allocating wrapper returning `weight` distinct coordinates in selection order.
    ///
    /// # Panics
    /// Panics if `weight > population`.
    #[track_caller]
    pub fn support(&mut self, population: usize, weight: usize) -> Vec<usize> {
        assert!(
            weight <= population,
            "PatternSampler::support: weight = {weight} exceeds population = {population}"
        );
        if weight == 0 {
            return Vec::new();
        }
        let mut scratch = vec![0usize; population];
        let mut selected = vec![0usize; weight];
        self.support_into(population, &mut selected, &mut scratch);
        selected
    }

    /// Flip exactly `weight` distinct logical bits in `bits` without allocating.
    ///
    /// Short-circuits `weight == 0` and `weight == bits.n_bits()` without consuming support RNG.
    ///
    /// # Panics
    /// Panics if `weight > bits.n_bits()`, `scratch.len() < bits.n_bits()`, or packed capacity mismatches.
    #[track_caller]
    pub fn flip_bits_in_place(
        &mut self,
        mut bits: BitsMut<'_>,
        weight: usize,
        scratch: &mut [usize],
    ) -> Result<(), ChannelError> {
        bits.as_bits().validate()?;
        let n = bits.n_bits();
        assert!(
            weight <= n,
            "PatternSampler::flip_bits_in_place: weight = {weight} > n_bits = {n}"
        );
        assert!(
            scratch.len() >= n,
            "PatternSampler::flip_bits_in_place: scratch.len() = {} < n_bits = {n}",
            scratch.len()
        );
        if weight == 0 {
            return Ok(());
        }
        if weight == n {
            match bits.layout {
                Layout::Unpacked => {
                    for b in bits.bytes.iter_mut() {
                        *b ^= 1;
                    }
                }
                Layout::Packed { order, n_bits } => {
                    let full = n_bits / 8;
                    for b in &mut bits.bytes[..full] {
                        *b ^= 0xFF;
                    }
                    let rem = n_bits % 8;
                    if rem > 0 {
                        let mask = match order {
                            BitOrder::LsbFirst => (1u8 << rem) - 1,
                            BitOrder::MsbFirst => 0xFFu8 << (8 - rem),
                        };
                        bits.bytes[full] ^= mask;
                    }
                }
            }
            return Ok(());
        }

        partial_fisher_yates(&mut self.rng, n, weight, scratch);
        for &pos in &scratch[..weight] {
            bits.flip_logical(pos);
        }
        Ok(())
    }

    /// Erase exactly `weight` distinct logical bits from `input` into `output` (`Option<bool>`).
    ///
    /// Short-circuits `weight == 0` and `weight == input.n_bits()` without consuming support RNG.
    ///
    /// # Panics
    /// Panics if `output.len() != input.n_bits()`, `weight > input.n_bits()`,
    /// `scratch.len() < input.n_bits()`, or packed capacity mismatches.
    #[track_caller]
    pub fn erase_bits_into(
        &mut self,
        input: Bits<'_>,
        weight: usize,
        output: &mut [Option<bool>],
        scratch: &mut [usize],
    ) -> Result<(), ChannelError> {
        input.validate()?;
        let n = input.n_bits();
        check_len("PatternSampler::erase_bits_into", "output", output.len(), n);
        assert!(
            weight <= n,
            "PatternSampler::erase_bits_into: weight = {weight} > n_bits = {n}"
        );
        assert!(
            scratch.len() >= n,
            "PatternSampler::erase_bits_into: scratch.len() = {} < n_bits = {n}",
            scratch.len()
        );
        if weight == n {
            output.fill(None);
            return Ok(());
        }
        for (i, dst) in output.iter_mut().enumerate() {
            *dst = Some(input.get_logical(i));
        }
        if weight == 0 {
            return Ok(());
        }
        partial_fisher_yates(&mut self.rng, n, weight, scratch);
        for &pos in &scratch[..weight] {
            output[pos] = None;
        }
        Ok(())
    }
}

pub(crate) fn partial_fisher_yates(
    rng: &mut SimRng,
    population: usize,
    t: usize,
    scratch: &mut [usize],
) {
    for (i, slot) in scratch[..population].iter_mut().enumerate() {
        *slot = i;
    }
    for i in 0..t {
        let bound = NonZeroU64::new((population - i) as u64).expect("i < population");
        let j = i + rng.below_u64(bound) as usize;
        scratch.swap(i, j);
    }
}
