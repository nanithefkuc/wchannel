//! Exact-weight random subset selection, sparse large-domain sampling, subset-restricted
//! sampling, mask-to-index conversion, lazy combination stepping, and fixed-weight bit
//! corruption (`Domain::PatternSupport`).

use core::num::NonZeroU64;

use crate::binary::{BitOrder, Bits, BitsMut, Layout};
use crate::error::{ChannelError, check_len};
use crate::rng::{Domain, SimRng, StreamKey};

/// Fixed-weight support sampler using V1 partial Fisher–Yates and sparse Floyd selection.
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

    /// Sample `selected.len()` distinct coordinates uniformly in random selection order without allocation.
    ///
    /// Uses V1 partial Fisher–Yates over `0..population` in caller-owned `scratch`.
    /// When `selected.is_empty()`, draws no randomness and leaves `scratch` untouched.
    ///
    /// **Nested-prefix property:** Within a single ordered draw `selected` of length `k`,
    /// every prefix `&selected[..j]` (`j <= k`) is a uniformly sampled support of weight `j`
    /// in random selection order (strictly nested `S_0 ⊂ S_1 ⊂ ... ⊂ S_k`). Sorting
    /// `selected` destroys this uniform-prefix property, and separate consecutive calls to
    /// `support_into` are independent rather than nested.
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
        partial_fisher_yates(&mut self.rng, population, t, scratch);
        selected.copy_from_slice(&scratch[..t]);
    }

    /// Convenience allocating wrapper returning `weight` distinct coordinates in selection order.
    ///
    /// Inherits the single-selection nested-prefix property of [`support_into`](Self::support_into).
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

    /// Sample disjoint `errors` and `erasures` supports over `0..population` in V1 selection order.
    ///
    /// Bit-identical to the internal support split of [`crate::symbol::SymbolChannel::fixed_weight_in_place`]:
    /// short-circuits without RNG draws when `errors.len() + erasures.len() == 0`, when
    /// `errors.len() == population` (writing `0..population` into `errors`), or when
    /// `erasures.len() == population` (writing `0..population` into `erasures`).
    ///
    /// # Panics
    /// Panics if `errors.len() > population`, `erasures.len() > population - errors.len()`,
    /// or `scratch.len() < population`.
    #[track_caller]
    pub fn error_erasure_support_into(
        &mut self,
        population: usize,
        errors: &mut [usize],
        erasures: &mut [usize],
        scratch: &mut [usize],
    ) {
        let e = errors.len();
        let s = erasures.len();
        assert!(
            e <= population && s <= population - e,
            "PatternSampler::error_erasure_support_into: errors ({e}) + erasures ({s}) > population ({population})"
        );
        assert!(
            scratch.len() >= population,
            "PatternSampler::error_erasure_support_into: scratch.len() = {} < population = {population}",
            scratch.len()
        );
        let total = e + s;
        if total == 0 {
            return;
        }
        if e == population {
            for (i, slot) in errors.iter_mut().enumerate() {
                *slot = i;
            }
            return;
        }
        if s == population {
            for (i, slot) in erasures.iter_mut().enumerate() {
                *slot = i;
            }
            return;
        }
        partial_fisher_yates(&mut self.rng, population, total, scratch);
        errors.copy_from_slice(&scratch[..e]);
        erasures.copy_from_slice(&scratch[e..total]);
    }

    /// Sample `selected.len()` distinct coordinates uniformly from caller-supplied `subset`
    /// in random selection order without allocation.
    ///
    /// Writes actual coordinate values from `subset` (not ranks into `subset`). Short-circuits
    /// without RNG draws when `selected.is_empty()`.
    ///
    /// # Panics
    /// Panics if `selected.len() > subset.len()`, `scratch.len() < subset.len()`, or `subset`
    /// contains duplicate coordinates.
    #[track_caller]
    pub fn support_in_subset_into(
        &mut self,
        subset: &[usize],
        selected: &mut [usize],
        scratch: &mut [usize],
    ) {
        let m = subset.len();
        let t = selected.len();
        assert!(
            t <= m,
            "PatternSampler::support_in_subset_into: selected.len() = {t} exceeds subset.len() = {m}"
        );
        assert!(
            scratch.len() >= m,
            "PatternSampler::support_in_subset_into: scratch.len() = {} < subset.len() = {m}",
            scratch.len()
        );
        validate_distinct_values("PatternSampler::support_in_subset_into", subset);
        if t == 0 {
            return;
        }
        partial_fisher_yates(&mut self.rng, m, t, scratch);
        for (dst, &rank) in selected.iter_mut().zip(&scratch[..t]) {
            *dst = subset[rank];
        }
    }

    /// Sample `selected.len()` distinct coordinates uniformly over `0..population` in random
    /// selection order using `O(weight)` space and zero scratch buffer.
    ///
    /// Uses Robert Floyd's Algorithm F (exact uniform `t`-subset in `t` bounded `below_u64` draws,
    /// zero rejection loops) followed by an in-place Fisher–Yates shuffle of `selected` (`t - 1`
    /// draws) so every ordered `t`-tuple is equiprobable and every prefix `&selected[..j]`
    /// (`j <= t`) is uniformly distributed.
    ///
    /// This is a distinct frozen algorithm from [`support_into`](Self::support_into) intended for
    /// huge coordinate domains (such as 24-bit symbol IDs) where `O(population)` scratch is
    /// impractical. Short-circuits without RNG draws when `selected.is_empty()`.
    ///
    /// # Panics
    /// Panics if `selected.len() as u64 > population`.
    #[track_caller]
    pub fn sparse_support_into(&mut self, population: u64, selected: &mut [u64]) {
        let t = selected.len();
        let t_u64 = u64::try_from(t).unwrap_or(u64::MAX);
        assert!(
            t_u64 <= population,
            "PatternSampler::sparse_support_into: selected.len() = {t} exceeds population = {population}"
        );
        if t == 0 {
            return;
        }
        let start = population - t_u64;
        for i in 0..t {
            let m = start + (i as u64) + 1;
            let bound = NonZeroU64::new(m).expect("m >= 1");
            let candidate = self.rng.below_u64(bound);
            let value = if selected[..i].contains(&candidate) {
                m - 1
            } else {
                candidate
            };
            selected[i] = value;
        }
        for i in 0..t.saturating_sub(1) {
            let bound = NonZeroU64::new((t - i) as u64).expect("t - i >= 2");
            let j = i + self.rng.below_u64(bound) as usize;
            selected.swap(i, j);
        }
    }

    /// Convenience allocating wrapper around [`sparse_support_into`](Self::sparse_support_into).
    ///
    /// # Panics
    /// Panics if `weight as u64 > population`.
    #[track_caller]
    pub fn sparse_support(&mut self, population: u64, weight: usize) -> Vec<u64> {
        let w_u64 = u64::try_from(weight).unwrap_or(u64::MAX);
        assert!(
            w_u64 <= population,
            "PatternSampler::sparse_support: weight = {weight} exceeds population = {population}"
        );
        if weight == 0 {
            return Vec::new();
        }
        let mut selected = vec![0u64; weight];
        self.sparse_support_into(population, &mut selected);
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

/// Write the indices `i` where `mask[i]` is `true` into `out` in strictly ascending order,
/// returning the number of indices written.
///
/// # Panics
/// Panics before mutating `out` if `out.len()` is smaller than the number of `true` entries
/// in `mask`.
#[track_caller]
pub fn mask_to_support_into(mask: &[bool], out: &mut [usize]) -> usize {
    let count = mask.iter().filter(|&&flag| flag).count();
    assert!(
        out.len() >= count,
        "pattern::mask_to_support_into: out.len() = {} < true count = {count}",
        out.len()
    );
    let mut written = 0usize;
    for (idx, &flag) in mask.iter().enumerate() {
        if flag {
            out[written] = idx;
            written += 1;
        }
    }
    written
}

/// Initialize `indices` to the first lexicographic `k`-combination `[0, 1, ..., k - 1]`
/// over `0..population` (`k = indices.len()`).
///
/// # Panics
/// Panics if `indices.len() > population`.
#[track_caller]
pub fn first_combination(indices: &mut [usize], population: usize) {
    let k = indices.len();
    assert!(
        k <= population,
        "pattern::first_combination: indices.len() = {k} exceeds population = {population}"
    );
    for (i, slot) in indices.iter_mut().enumerate() {
        *slot = i;
    }
}

/// Advance `indices` in place to the next lexicographic `k`-combination over `0..population`.
///
/// Returns `true` if a successor combination was written into `indices`, or `false` when
/// `indices` is already at the final combination (or when `indices.is_empty()` or
/// `indices.len() == population`), leaving `indices` unchanged.
///
/// # Panics
/// Panics if `indices.len() > population`, any entry is `>= population`, or `indices` is
/// not strictly ascending.
#[track_caller]
pub fn next_combination(indices: &mut [usize], population: usize) -> bool {
    let k = indices.len();
    assert!(
        k <= population,
        "pattern::next_combination: indices.len() = {k} exceeds population = {population}"
    );
    for i in 0..k {
        assert!(
            indices[i] < population,
            "pattern::next_combination: indices[{i}] = {} >= population ({population})",
            indices[i]
        );
        if i > 0 {
            assert!(
                indices[i - 1] < indices[i],
                "pattern::next_combination: indices must be strictly ascending (indices[{}] = {} >= indices[{i}] = {})",
                i - 1,
                indices[i - 1],
                indices[i]
            );
        }
    }
    if k == 0 || k == population {
        return false;
    }
    let mut pivot = k;
    while pivot > 0 {
        pivot -= 1;
        let max_val = population - k + pivot;
        if indices[pivot] < max_val {
            let base = indices[pivot] + 1;
            for (offset, slot) in indices[pivot..].iter_mut().enumerate() {
                *slot = base + offset;
            }
            return true;
        }
    }
    false
}

#[track_caller]
pub(crate) fn validate_distinct_values(op: &str, coords: &[usize]) {
    let t = coords.len();
    if t <= 1 {
        return;
    }
    let mut strictly_ascending = true;
    for w in coords.windows(2) {
        if w[0] >= w[1] {
            strictly_ascending = false;
            break;
        }
    }
    if strictly_ascending {
        return;
    }
    for i in 0..t {
        for j in (i + 1)..t {
            assert_ne!(
                coords[i], coords[j],
                "{op}: duplicate coordinate {} at indices {i} and {j}",
                coords[i]
            );
        }
    }
}

#[track_caller]
pub(crate) fn validate_distinct_coords(op: &str, coords: &[usize], population: usize) {
    let t = coords.len();
    let mut strictly_ascending = true;
    for (idx, &c) in coords.iter().enumerate() {
        assert!(
            c < population,
            "{op}: coordinate[{idx}] = {c} out of range for length {population}"
        );
        if idx > 0 && coords[idx - 1] >= c {
            strictly_ascending = false;
        }
    }
    if t <= 1 || strictly_ascending {
        return;
    }
    for i in 0..t {
        for j in (i + 1)..t {
            assert_ne!(
                coords[i], coords[j],
                "{op}: duplicate coordinate {} at indices {i} and {j}",
                coords[i]
            );
        }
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
