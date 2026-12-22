//! Discrete binary channel models, layouts, fast BSC/BEC kernels, Markov links,
//! Gilbert–Elliott fitting/analysis, and Fritchman moment estimation & diagnostics.

use std::sync::Arc;

use crate::channel::InitialState;
use crate::error::{ChannelError, ConfigError, FitReason, Model, check_len, check_prob};
use crate::output::Event;
use crate::pattern::validate_distinct_coords;
use crate::rng::{Domain, SimRng, StreamKey};
use crate::sampler::{BitBernoulliStream, ExactProb};
use crate::solver::{CompiledChain, sample_categorical_state};

/// Bit ordering within packed bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOrder {
    /// Bit `0` sits at `byte[0] & 0x01`.
    LsbFirst,
    /// Bit `0` sits at `byte[0] & 0x80`.
    MsbFirst,
}

/// Representation of binary coordinates in a `&[u8]` or `&mut [u8]` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One coordinate per byte, strictly `0` or `1`.
    Unpacked,
    /// Packed 8 bits per byte with `n_bits` logical coordinates.
    Packed {
        /// Bit order inside each byte.
        order: BitOrder,
        /// Exact count of logical bits (trailing padding bits are untouched).
        n_bits: usize,
    },
}

/// Immutable view over binary coordinates with an explicit [`Layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bits<'a> {
    /// Underlying byte slice.
    pub bytes: &'a [u8],
    /// Bit layout.
    pub layout: Layout,
}

impl<'a> Bits<'a> {
    /// Wrap an unpacked `0 | 1` byte slice.
    #[must_use]
    pub const fn unpacked(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            layout: Layout::Unpacked,
        }
    }

    /// Wrap an LSB-first packed byte slice with `n_bits` logical coordinates.
    ///
    /// # Panics
    /// Panics if `bytes.len() != n_bits.div_ceil(8)`.
    #[must_use]
    #[track_caller]
    pub fn lsb(bytes: &'a [u8], n_bits: usize) -> Self {
        check_len("Bits::lsb", "bytes", bytes.len(), n_bits.div_ceil(8));
        Self {
            bytes,
            layout: Layout::Packed {
                order: BitOrder::LsbFirst,
                n_bits,
            },
        }
    }

    /// Wrap an MSB-first packed byte slice with `n_bits` logical coordinates.
    ///
    /// # Panics
    /// Panics if `bytes.len() != n_bits.div_ceil(8)`.
    #[must_use]
    #[track_caller]
    pub fn msb(bytes: &'a [u8], n_bits: usize) -> Self {
        check_len("Bits::msb", "bytes", bytes.len(), n_bits.div_ceil(8));
        Self {
            bytes,
            layout: Layout::Packed {
                order: BitOrder::MsbFirst,
                n_bits,
            },
        }
    }

    /// Number of logical bit coordinates.
    #[must_use]
    pub const fn n_bits(&self) -> usize {
        match self.layout {
            Layout::Unpacked => self.bytes.len(),
            Layout::Packed { n_bits, .. } => n_bits,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ChannelError> {
        match self.layout {
            Layout::Unpacked => {
                for (index, &b) in self.bytes.iter().enumerate() {
                    if b > 1 {
                        return Err(ChannelError::InvalidBit { index, value: b });
                    }
                }
                Ok(())
            }
            Layout::Packed { n_bits, .. } => {
                check_len("Bits", "bytes", self.bytes.len(), n_bits.div_ceil(8));
                Ok(())
            }
        }
    }

    #[inline]
    pub(crate) fn get_logical(&self, i: usize) -> bool {
        match self.layout {
            Layout::Unpacked => self.bytes[i] != 0,
            Layout::Packed {
                order: BitOrder::LsbFirst,
                ..
            } => (self.bytes[i / 8] & (1u8 << (i % 8))) != 0,
            Layout::Packed {
                order: BitOrder::MsbFirst,
                ..
            } => (self.bytes[i / 8] & (0x80u8 >> (i % 8))) != 0,
        }
    }
}

/// Mutable view over binary coordinates with an explicit [`Layout`].
#[derive(Debug, PartialEq, Eq)]
pub struct BitsMut<'a> {
    /// Underlying mutable byte slice.
    pub bytes: &'a mut [u8],
    /// Bit layout.
    pub layout: Layout,
}

impl<'a> BitsMut<'a> {
    /// Wrap a mutable unpacked `0 | 1` byte slice.
    #[must_use]
    pub const fn unpacked(bytes: &'a mut [u8]) -> Self {
        Self {
            bytes,
            layout: Layout::Unpacked,
        }
    }

    /// Wrap a mutable LSB-first packed byte slice with `n_bits` logical coordinates.
    ///
    /// # Panics
    /// Panics if `bytes.len() != n_bits.div_ceil(8)`.
    #[must_use]
    #[track_caller]
    pub fn lsb(bytes: &'a mut [u8], n_bits: usize) -> Self {
        check_len("BitsMut::lsb", "bytes", bytes.len(), n_bits.div_ceil(8));
        Self {
            bytes,
            layout: Layout::Packed {
                order: BitOrder::LsbFirst,
                n_bits,
            },
        }
    }

    /// Wrap a mutable MSB-first packed byte slice with `n_bits` logical coordinates.
    ///
    /// # Panics
    /// Panics if `bytes.len() != n_bits.div_ceil(8)`.
    #[must_use]
    #[track_caller]
    pub fn msb(bytes: &'a mut [u8], n_bits: usize) -> Self {
        check_len("BitsMut::msb", "bytes", bytes.len(), n_bits.div_ceil(8));
        Self {
            bytes,
            layout: Layout::Packed {
                order: BitOrder::MsbFirst,
                n_bits,
            },
        }
    }

    /// Number of logical bit coordinates.
    #[must_use]
    pub const fn n_bits(&self) -> usize {
        match self.layout {
            Layout::Unpacked => self.bytes.len(),
            Layout::Packed { n_bits, .. } => n_bits,
        }
    }

    pub(crate) fn as_bits(&self) -> Bits<'_> {
        Bits {
            bytes: self.bytes,
            layout: self.layout,
        }
    }

    #[inline]
    pub(crate) fn flip_logical(&mut self, i: usize) {
        match self.layout {
            Layout::Unpacked => self.bytes[i] ^= 1,
            Layout::Packed {
                order: BitOrder::LsbFirst,
                ..
            } => self.bytes[i / 8] ^= 1u8 << (i % 8),
            Layout::Packed {
                order: BitOrder::MsbFirst,
                ..
            } => self.bytes[i / 8] ^= 0x80u8 >> (i % 8),
        }
    }
}

/// Deterministically flip each logical bit coordinate in `positions` without allocation.
///
/// Respects [`Layout::Unpacked`] and packed [`BitOrder::LsbFirst`] / [`BitOrder::MsbFirst`]
/// while leaving unused trailing padding bits untouched. Validates unpacked bit values (`0 | 1`)
/// and distinct in-range coordinates before mutating `bits`.
///
/// # Panics
/// Panics if any coordinate in `positions` is `>= bits.n_bits()`, if `positions` contains
/// duplicates, or if packed byte storage length mismatches `n_bits.div_ceil(8)`.
#[track_caller]
pub fn flip_at_in_place(mut bits: BitsMut<'_>, positions: &[usize]) -> Result<(), ChannelError> {
    bits.as_bits().validate()?;
    validate_distinct_coords("binary::flip_at_in_place", positions, bits.n_bits());
    for &pos in positions {
        bits.flip_logical(pos);
    }
    Ok(())
}

/// Deterministically copy logical bits from `input` into `output`, erasing every coordinate
/// listed in `positions` (`None`) without allocation.
///
/// # Panics
/// Panics if `output.len() != input.n_bits()`, if any coordinate in `positions` is
/// `>= input.n_bits()`, if `positions` contains duplicates, or if packed capacity mismatches.
#[track_caller]
pub fn erase_at_into(
    input: Bits<'_>,
    positions: &[usize],
    output: &mut [Option<bool>],
) -> Result<(), ChannelError> {
    input.validate()?;
    let n = input.n_bits();
    check_len("binary::erase_at_into", "output", output.len(), n);
    validate_distinct_coords("binary::erase_at_into", positions, n);
    for (i, dst) in output.iter_mut().enumerate() {
        *dst = Some(input.get_logical(i));
    }
    for &pos in positions {
        output[pos] = None;
    }
    Ok(())
}

/// Reusable memoryless binary symmetric channel (`Domain::BitFlip`).
#[derive(Clone, Debug)]
pub struct Bsc {
    rng: SimRng,
    stream: BitBernoulliStream,
}

impl Bsc {
    /// Construct a BSC with crossover probability `crossover` in `[0, 1]`.
    pub fn new(key: StreamKey, crossover: f64) -> Result<Self, ConfigError> {
        let p = check_prob("crossover", crossover)?;
        Ok(Self {
            rng: key.rng(Domain::BitFlip),
            stream: BitBernoulliStream::new(p),
        })
    }

    /// Flip bits in place according to the BSC law, returning the flip count.
    ///
    /// Validates packed capacities and unpacked `0 | 1` values before consuming
    /// randomness or modifying `bits`. Trailing packed padding bits stay intact.
    #[track_caller]
    pub fn apply_in_place(&mut self, bits: BitsMut<'_>) -> Result<usize, ChannelError> {
        bits.as_bits().validate()?;
        Ok(apply_bernoulli_flips(bits, &mut self.stream, &mut self.rng))
    }

    /// Copy `input` to `output` and flip bits, returning the flip count.
    ///
    /// # Panics
    /// Panics if `output.len() != input.bytes.len()` or `input` packed capacity mismatches.
    #[track_caller]
    pub fn apply_into(
        &mut self,
        input: Bits<'_>,
        output: &mut [u8],
    ) -> Result<usize, ChannelError> {
        input.validate()?;
        check_len("Bsc::apply_into", "output", output.len(), input.bytes.len());
        output.copy_from_slice(input.bytes);
        Ok(apply_bernoulli_flips(
            BitsMut {
                bytes: output,
                layout: input.layout,
            },
            &mut self.stream,
            &mut self.rng,
        ))
    }

    /// Convenience allocating wrapper around [`apply_into`](Bsc::apply_into).
    #[track_caller]
    pub fn apply(&mut self, input: Bits<'_>) -> Result<Vec<u8>, ChannelError> {
        input.validate()?;
        let mut out = input.bytes.to_vec();
        apply_bernoulli_flips(
            BitsMut {
                bytes: &mut out,
                layout: input.layout,
            },
            &mut self.stream,
            &mut self.rng,
        );
        Ok(out)
    }
}

pub(crate) fn apply_bernoulli_flips(
    mut bits: BitsMut<'_>,
    stream: &mut BitBernoulliStream,
    rng: &mut SimRng,
) -> usize {
    let n_bits = bits.n_bits();
    if n_bits == 0 {
        return 0;
    }
    if matches!(stream, BitBernoulliStream::Zero) {
        return 0;
    }
    if matches!(stream, BitBernoulliStream::One) {
        match bits.layout {
            Layout::Unpacked => {
                for b in bits.bytes.iter_mut() {
                    *b ^= 1;
                }
            }
            Layout::Packed { order, n_bits } => {
                let full_bytes = n_bits / 8;
                for b in &mut bits.bytes[..full_bytes] {
                    *b ^= 0xFF;
                }
                let rem = n_bits % 8;
                if rem > 0 {
                    let tail_mask = match order {
                        BitOrder::LsbFirst => (1u8 << rem) - 1,
                        BitOrder::MsbFirst => 0xFFu8 << (8 - rem),
                    };
                    bits.bytes[full_bytes] ^= tail_mask;
                }
            }
        }
        return n_bits;
    }

    if stream.is_sparse_noncomplement() {
        let mut idx = 0usize;
        let mut flips = 0usize;
        while idx < n_bits {
            let (clean, hit) = stream.sparse_next_run(rng, n_bits - idx);
            idx += clean;
            if hit {
                bits.flip_logical(idx);
                flips += 1;
                idx += 1;
            }
        }
        return flips;
    }

    let mut flips = 0usize;
    let mut done = 0usize;
    while done < n_bits {
        let count = (n_bits - done).min(64) as u8;
        let mask = stream.next_u64_chunk(rng, count);
        if mask != 0 {
            flips += mask.count_ones() as usize;
            match bits.layout {
                Layout::Unpacked => {
                    let mut m = mask;
                    while m != 0 {
                        let tz = m.trailing_zeros() as usize;
                        bits.bytes[done + tz] ^= 1;
                        m &= m - 1;
                    }
                }
                Layout::Packed { order, .. } => {
                    let byte_off = done / 8;
                    let xor_mask = match order {
                        BitOrder::LsbFirst => mask,
                        BitOrder::MsbFirst => mask.reverse_bits().swap_bytes(),
                    };
                    if count == 64 {
                        let dst = &mut bits.bytes[byte_off..byte_off + 8];
                        let mut word = u64::from_le_bytes(dst.try_into().expect("8 bytes"));
                        word ^= xor_mask;
                        dst.copy_from_slice(&word.to_le_bytes());
                    } else {
                        let num_bytes = usize::from(count).div_ceil(8);
                        for k in 0..num_bytes {
                            bits.bytes[byte_off + k] ^= ((xor_mask >> (8 * k)) & 0xFF) as u8;
                        }
                    }
                }
            }
        }
        done += usize::from(count);
    }
    flips
}

/// Reusable memoryless binary erasure channel (`Domain::BitErase`).
#[derive(Clone, Debug)]
pub struct Bec {
    rng: SimRng,
    stream: BitBernoulliStream,
}

impl Bec {
    /// Construct a BEC with per-bit erasure probability `erasure` in `[0, 1]`.
    pub fn new(key: StreamKey, erasure: f64) -> Result<Self, ConfigError> {
        let p = check_prob("erasure", erasure)?;
        Ok(Self {
            rng: key.rng(Domain::BitErase),
            stream: BitBernoulliStream::new(p),
        })
    }

    /// Write `None` (erased) or `Some(bit)` into `output`, returning the erasure count.
    ///
    /// # Panics
    /// Panics if `output.len() != input.n_bits()` or `input` packed capacity mismatches.
    #[track_caller]
    pub fn apply_into(
        &mut self,
        input: Bits<'_>,
        output: &mut [Option<bool>],
    ) -> Result<usize, ChannelError> {
        input.validate()?;
        let n_bits = input.n_bits();
        check_len("Bec::apply_into", "output", output.len(), n_bits);
        if n_bits == 0 {
            return Ok(0);
        }
        if matches!(self.stream, BitBernoulliStream::One) {
            output.fill(None);
            return Ok(n_bits);
        }
        if matches!(self.stream, BitBernoulliStream::Zero) {
            for (i, dst) in output.iter_mut().enumerate() {
                *dst = Some(input.get_logical(i));
            }
            return Ok(0);
        }

        let mut erasures = 0usize;
        let mut done = 0usize;
        while done < n_bits {
            let count = (n_bits - done).min(64) as u8;
            let mask = self.stream.next_u64_chunk(&mut self.rng, count);
            erasures += mask.count_ones() as usize;
            for j in 0..usize::from(count) {
                let i = done + j;
                output[i] = if ((mask >> j) & 1) != 0 {
                    None
                } else {
                    Some(input.get_logical(i))
                };
            }
            done += usize::from(count);
        }
        Ok(erasures)
    }

    /// Populate every slot in `erased` (`len == n_bits`) with `true` (erased) or `false`.
    ///
    /// # Panics
    /// Panics if `erased.len() != n_bits`.
    #[track_caller]
    pub fn mask_into(&mut self, n_bits: usize, erased: &mut [bool]) -> usize {
        check_len("Bec::mask_into", "erased", erased.len(), n_bits);
        apply_bernoulli_mask(n_bits, erased, &mut self.stream, &mut self.rng)
    }

    /// Convenience allocating wrapper around [`apply_into`](Bec::apply_into).
    #[track_caller]
    pub fn apply(&mut self, input: Bits<'_>) -> Result<Vec<Option<bool>>, ChannelError> {
        input.validate()?;
        let mut out = vec![None; input.n_bits()];
        self.apply_into(input, &mut out)?;
        Ok(out)
    }
}

pub(crate) fn apply_bernoulli_mask(
    n_bits: usize,
    erased: &mut [bool],
    stream: &mut BitBernoulliStream,
    rng: &mut SimRng,
) -> usize {
    if n_bits == 0 {
        return 0;
    }
    if matches!(stream, BitBernoulliStream::Zero) {
        erased.fill(false);
        return 0;
    }
    if matches!(stream, BitBernoulliStream::One) {
        erased.fill(true);
        return n_bits;
    }
    if stream.is_sparse_noncomplement() {
        erased.fill(false);
        let mut idx = 0usize;
        let mut count = 0usize;
        while idx < n_bits {
            let (clean, hit) = stream.sparse_next_run(rng, n_bits - idx);
            idx += clean;
            if hit {
                erased[idx] = true;
                count += 1;
                idx += 1;
            }
        }
        return count;
    }
    let mut count = 0usize;
    let mut done = 0usize;
    while done < n_bits {
        let chunk = (n_bits - done).min(64) as u8;
        let mask = stream.next_u64_chunk(rng, chunk);
        count += mask.count_ones() as usize;
        for j in 0..usize::from(chunk) {
            erased[done + j] = ((mask >> j) & 1) != 0;
        }
        done += usize::from(chunk);
    }
    count
}

/// Per-state bit-flip and erasure probabilities.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StateLaw {
    /// Bit-flip probability in this state.
    pub flip: f64,
    /// Erasure probability in this state (per bit or at logical octet entry).
    pub erase: f64,
}

impl StateLaw {
    /// Construct a state law (validated when attached to a [`BitChannel`]).
    #[must_use]
    pub const fn new(flip: f64, erase: f64) -> Self {
        Self { flip, erase }
    }
}

/// Erasure sampling granularity for [`BitLink`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErasureUnit {
    /// One erasure decision per logical bit coordinate (partition-invariant).
    Bit,
    /// One erasure decision per logical 8-bit octet, sampled at octet entry.
    Byte,
}

/// Summary counts returned by [`BitLink`] operations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct BitCounts {
    /// Logical bits processed.
    pub bits: usize,
    /// Logical bits physically flipped.
    pub flipped: usize,
    /// Coordinates flagged erased (bits under `ErasureUnit::Bit`, octets under `ErasureUnit::Byte`).
    pub erased: usize,
}

/// Immutable validated finite-state Markov bit/erasure channel model.
#[derive(Clone, Debug, PartialEq)]
pub struct BitChannel {
    chain: Arc<CompiledChain>,
    laws: Arc<Vec<StateLaw>>,
    flip_probs: Arc<Vec<ExactProb>>,
    erase_probs: Arc<Vec<ExactProb>>,
}

impl BitChannel {
    /// Single-state memoryless channel.
    pub fn memoryless(ber: f64, erase: f64) -> Result<Self, ConfigError> {
        let ber = check_prob("ber", ber)?;
        let erase = check_prob("erase", erase)?;
        Self::from_parts(vec![vec![1.0]], vec![StateLaw::new(ber, erase)])
    }

    /// Two-state Gilbert–Elliott channel.
    pub fn gilbert_elliott(params: GEParams) -> Result<Self, ConfigError> {
        params.validate()?;
        Self::from_parts(
            vec![
                vec![1.0 - params.p_g2b, params.p_g2b],
                vec![params.p_b2g, 1.0 - params.p_b2g],
            ],
            vec![
                StateLaw::new(params.ber_good, params.erase_good),
                StateLaw::new(params.ber_bad, params.erase_bad),
            ],
        )
    }

    /// Generic `N`-state Markov channel; rows must sum to `1` within `1e-9`.
    pub fn from_parts(
        transitions: Vec<Vec<f64>>,
        laws: Vec<StateLaw>,
    ) -> Result<Self, ConfigError> {
        let n = laws.len();
        let chain = CompiledChain::compile(&transitions, n)?;
        let mut flip_probs = Vec::with_capacity(n);
        let mut erase_probs = Vec::with_capacity(n);
        let mut clean_laws = Vec::with_capacity(n);
        for (state, law) in laws.into_iter().enumerate() {
            if !law.flip.is_finite() || !(0.0..=1.0).contains(&law.flip) {
                return Err(ConfigError::InvalidStateLaw {
                    state,
                    parameter: "flip",
                    value: law.flip,
                });
            }
            if !law.erase.is_finite() || !(0.0..=1.0).contains(&law.erase) {
                return Err(ConfigError::InvalidStateLaw {
                    state,
                    parameter: "erase",
                    value: law.erase,
                });
            }
            let flip = if law.flip == 0.0 { 0.0 } else { law.flip };
            let erase = if law.erase == 0.0 { 0.0 } else { law.erase };
            flip_probs.push(ExactProb::from_validated(flip));
            erase_probs.push(ExactProb::from_validated(erase));
            clean_laws.push(StateLaw::new(flip, erase));
        }
        Ok(Self {
            chain: Arc::new(chain),
            laws: Arc::new(clean_laws),
            flip_probs: Arc::new(flip_probs),
            erase_probs: Arc::new(erase_probs),
        })
    }

    /// Number of Markov states.
    #[must_use]
    pub fn num_states(&self) -> usize {
        self.laws.len()
    }

    /// Compute the initial state probability vector for `policy`.
    pub fn initial_distribution(&self, policy: InitialState) -> Result<Vec<f64>, ConfigError> {
        let n = self.num_states();
        match policy {
            InitialState::Zero => {
                let mut dist = vec![0.0; n];
                dist[0] = 1.0;
                Ok(dist)
            }
            InitialState::Fixed(i) => {
                if i >= n {
                    return Err(ConfigError::InitialStateOutOfRange {
                        index: i,
                        states: n,
                    });
                }
                let mut dist = vec![0.0; n];
                dist[i] = 1.0;
                Ok(dist)
            }
            InitialState::Stationary => self.chain.stationary_from_zero(),
            InitialState::AbsorptionWeighted => self.chain.absorption_weighted_from_zero(),
        }
    }
}

/// Stateful Markov bit-channel realization over a validated [`BitChannel`].
#[derive(Clone, Debug)]
pub struct BitLink {
    model: BitChannel,
    state: usize,
    erasure_unit: ErasureUnit,
    trans_rng: SimRng,
    flip_rng: SimRng,
    erase_rng: SimRng,
    single_flip: Option<BitBernoulliStream>,
    single_erase: Option<BitBernoulliStream>,
}

impl BitLink {
    /// Instantiate a persistent link starting according to `initial`.
    pub fn new(
        model: BitChannel,
        key: StreamKey,
        initial: InitialState,
        erasure_unit: ErasureUnit,
    ) -> Result<Self, ConfigError> {
        let dist = model.initial_distribution(initial)?;
        let mut init_rng = key.rng(Domain::BitInitial);
        let state = sample_categorical_state(&dist, &mut init_rng);
        let (single_flip, single_erase) = if model.num_states() == 1 {
            (
                Some(BitBernoulliStream::new(model.laws[0].flip)),
                Some(BitBernoulliStream::new(model.laws[0].erase)),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            model,
            state,
            erasure_unit,
            trans_rng: key.rng(Domain::BitTransition),
            flip_rng: key.rng(Domain::BitFlip),
            erase_rng: key.rng(Domain::BitErase),
            single_flip,
            single_erase,
        })
    }

    /// Current Markov state index.
    #[must_use]
    pub const fn state(&self) -> usize {
        self.state
    }

    /// Borrow the underlying validated channel model.
    #[must_use]
    pub const fn model(&self) -> &BitChannel {
        &self.model
    }

    /// Corrupt `bits` in place and overwrite every slot of `erased`.
    ///
    /// # Panics
    /// Panics if `erased.len()` does not match `n_bits` (`ErasureUnit::Bit`) or
    /// `n_bits.div_ceil(8)` (`ErasureUnit::Byte`), or if packed capacity mismatches.
    #[track_caller]
    pub fn apply_in_place(
        &mut self,
        bits: BitsMut<'_>,
        erased: &mut [bool],
    ) -> Result<BitCounts, ChannelError> {
        bits.as_bits().validate()?;
        let n_bits = bits.n_bits();
        let expected_erased = match self.erasure_unit {
            ErasureUnit::Bit => n_bits,
            ErasureUnit::Byte => n_bits.div_ceil(8),
        };
        check_len(
            "BitLink::apply_in_place",
            "erased",
            erased.len(),
            expected_erased,
        );
        Ok(self.apply_validated(bits, erased))
    }

    /// Copy `input` to `output`, corrupt valid bits, and overwrite `erased`.
    ///
    /// # Panics
    /// Panics if `output.len() != input.bytes.len()`, `erased.len()` disagrees
    /// with `erasure_unit`, or packed capacity mismatches.
    #[track_caller]
    pub fn apply_into(
        &mut self,
        input: Bits<'_>,
        output: &mut [u8],
        erased: &mut [bool],
    ) -> Result<BitCounts, ChannelError> {
        input.validate()?;
        check_len(
            "BitLink::apply_into",
            "output",
            output.len(),
            input.bytes.len(),
        );
        let n_bits = input.n_bits();
        let expected_erased = match self.erasure_unit {
            ErasureUnit::Bit => n_bits,
            ErasureUnit::Byte => n_bits.div_ceil(8),
        };
        check_len(
            "BitLink::apply_into",
            "erased",
            erased.len(),
            expected_erased,
        );
        output.copy_from_slice(input.bytes);
        Ok(self.apply_validated(
            BitsMut {
                bytes: output,
                layout: input.layout,
            },
            erased,
        ))
    }

    fn apply_validated(&mut self, mut bits: BitsMut<'_>, erased: &mut [bool]) -> BitCounts {
        let n_bits = bits.n_bits();
        if n_bits == 0 {
            return BitCounts::default();
        }
        if let (Some(sf), Some(se)) = (self.single_flip.as_mut(), self.single_erase.as_mut()) {
            let erased_count = apply_bernoulli_mask(erased.len(), erased, se, &mut self.erase_rng);
            let flipped = apply_bernoulli_flips(bits, sf, &mut self.flip_rng);
            return BitCounts {
                bits: n_bits,
                flipped,
                erased: erased_count,
            };
        }

        let mut flipped = 0usize;
        let mut erased_count = 0usize;
        match self.erasure_unit {
            ErasureUnit::Bit => {
                for (i, flag) in erased.iter_mut().enumerate() {
                    let s = self.state;
                    let e = self.model.erase_probs[s].sample(&mut self.erase_rng);
                    *flag = e;
                    if e {
                        erased_count += 1;
                    }
                    if self.model.flip_probs[s].sample(&mut self.flip_rng) {
                        bits.flip_logical(i);
                        flipped += 1;
                    }
                    self.state = self.model.chain.step(s, &mut self.trans_rng);
                }
            }
            ErasureUnit::Byte => {
                for (bi, flag) in erased.iter_mut().enumerate() {
                    let entry_state = self.state;
                    let e = self.model.erase_probs[entry_state].sample(&mut self.erase_rng);
                    *flag = e;
                    if e {
                        erased_count += 1;
                    }
                    let start = bi * 8;
                    let end = (start + 8).min(n_bits);
                    for i in start..end {
                        let s = self.state;
                        if self.model.flip_probs[s].sample(&mut self.flip_rng) {
                            bits.flip_logical(i);
                            flipped += 1;
                        }
                        self.state = self.model.chain.step(s, &mut self.trans_rng);
                    }
                }
            }
        }

        BitCounts {
            bits: n_bits,
            flipped,
            erased: erased_count,
        }
    }

    pub(crate) fn corrupt_payload_msb(
        &mut self,
        payload: &[u8],
        payload_idx: u64,
        copy_no: u8,
        mut events: Option<&mut Vec<Event>>,
        runs: &mut RunTracker,
    ) -> (Vec<u8>, Vec<bool>, u64, u64) {
        let mut bytes = payload.to_vec();
        let mut erased = vec![false; bytes.len()];
        if bytes.is_empty() {
            return (bytes, erased, 0, 0);
        }

        let mut bits_flipped = 0u64;
        let mut bytes_erased = 0u64;

        if let (Some(sf), Some(se)) = (self.single_flip.as_mut(), self.single_erase.as_mut()) {
            let erased_count =
                apply_bernoulli_mask(bytes.len(), &mut erased, se, &mut self.erase_rng);
            bytes_erased = erased_count as u64;
            if erased_count > 0 {
                if let Some(evts) = events.as_deref_mut() {
                    for (bi, &flag) in erased.iter().enumerate() {
                        if flag {
                            evts.push(Event::ByteErased {
                                payload: payload_idx,
                                copy_no,
                                byte: bi,
                            });
                        }
                    }
                }
            }

            let n_bits = bytes.len() * 8;
            match sf {
                BitBernoulliStream::Zero => {
                    runs.observe_clean_run(n_bits as u64);
                }
                BitBernoulliStream::One => {
                    for (bi, b) in bytes.iter_mut().enumerate() {
                        *b ^= 0xFF;
                        if let Some(evts) = events.as_deref_mut() {
                            for bit in 0..8u8 {
                                evts.push(Event::BitFlip {
                                    payload: payload_idx,
                                    copy_no,
                                    byte: bi,
                                    bit,
                                });
                            }
                        }
                    }
                    bits_flipped = n_bits as u64;
                    runs.observe_error_run(n_bits as u64);
                }
                _ if sf.is_sparse_noncomplement() && events.is_none() => {
                    let mut idx = 0usize;
                    while idx < n_bits {
                        let (clean, hit) = sf.sparse_next_run(&mut self.flip_rng, n_bits - idx);
                        if clean > 0 {
                            runs.observe_clean_run(clean as u64);
                        }
                        idx += clean;
                        if hit {
                            bytes[idx / 8] ^= 0x80u8 >> (idx % 8);
                            bits_flipped += 1;
                            runs.observe(true);
                            idx += 1;
                        }
                    }
                }
                _ => {
                    for (bi, b) in bytes.iter_mut().enumerate() {
                        let mask = sf.next_u64_chunk(&mut self.flip_rng, 8) as u8;
                        for bit in 0..8u8 {
                            let flipped = ((mask >> bit) & 1) != 0;
                            if flipped {
                                *b ^= 0x80u8 >> bit;
                                bits_flipped += 1;
                                if let Some(evts) = events.as_deref_mut() {
                                    evts.push(Event::BitFlip {
                                        payload: payload_idx,
                                        copy_no,
                                        byte: bi,
                                        bit,
                                    });
                                }
                            }
                            runs.observe(flipped);
                        }
                    }
                }
            }
            return (bytes, erased, bits_flipped, bytes_erased);
        }

        for (bi, b) in bytes.iter_mut().enumerate() {
            let entry_state = self.state;
            if self.model.erase_probs[entry_state].sample(&mut self.erase_rng) {
                erased[bi] = true;
                bytes_erased += 1;
                if let Some(evts) = events.as_deref_mut() {
                    evts.push(Event::ByteErased {
                        payload: payload_idx,
                        copy_no,
                        byte: bi,
                    });
                }
            }
            let mut mask = 0x80u8;
            for bit in 0..8u8 {
                let s = self.state;
                let flipped = self.model.flip_probs[s].sample(&mut self.flip_rng);
                if flipped {
                    *b ^= mask;
                    bits_flipped += 1;
                    if let Some(evts) = events.as_deref_mut() {
                        evts.push(Event::BitFlip {
                            payload: payload_idx,
                            copy_no,
                            byte: bi,
                            bit,
                        });
                    }
                }
                runs.observe(flipped);
                self.state = self.model.chain.step(s, &mut self.trans_rng);
                mask >>= 1;
            }
        }
        (bytes, erased, bits_flipped, bytes_erased)
    }
}

#[derive(Default, Clone, Debug)]
struct RunAcc {
    count: u64,
    total: u64,
    max: u64,
}

impl RunAcc {
    fn push(&mut self, len: u64) {
        self.count += 1;
        self.total += len;
        self.max = self.max.max(len);
    }
}

#[derive(Default, Clone, Debug)]
pub(crate) struct RunTracker {
    err_len: u64,
    gap_len: u64,
    err_acc: RunAcc,
    gap_acc: RunAcc,
    observed: bool,
}

impl RunTracker {
    pub(crate) fn observe(&mut self, bit_errored: bool) {
        self.observed = true;
        if bit_errored {
            if self.gap_len > 0 {
                self.gap_acc.push(self.gap_len);
                self.gap_len = 0;
            }
            self.err_len += 1;
        } else {
            if self.err_len > 0 {
                self.err_acc.push(self.err_len);
                self.err_len = 0;
            }
            self.gap_len += 1;
        }
    }

    pub(crate) fn observe_clean_run(&mut self, len: u64) {
        if len == 0 {
            return;
        }
        self.observed = true;
        if self.err_len > 0 {
            self.err_acc.push(self.err_len);
            self.err_len = 0;
        }
        self.gap_len += len;
    }

    pub(crate) fn observe_error_run(&mut self, len: u64) {
        if len == 0 {
            return;
        }
        self.observed = true;
        if self.gap_len > 0 {
            self.gap_acc.push(self.gap_len);
            self.gap_len = 0;
        }
        self.err_len += len;
    }

    pub(crate) fn finish(&mut self) {
        if self.err_len > 0 {
            self.err_acc.push(self.err_len);
            self.err_len = 0;
        }
    }

    pub(crate) fn snapshot(&self) -> (crate::output::RunStats, crate::output::RunStats) {
        (
            crate::output::RunStats::new(self.err_acc.count, self.err_acc.total, self.err_acc.max),
            crate::output::RunStats::new(self.gap_acc.count, self.gap_acc.total, self.gap_acc.max),
        )
    }

    pub(crate) fn saw_bits(&self) -> bool {
        self.observed
    }
}

/// Gilbert–Elliott channel parameters (transition rates and per-state error/erasure laws).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct GEParams {
    /// `P(good -> bad)` per bit step.
    pub p_g2b: f64,
    /// `P(bad -> good)` per bit step.
    pub p_b2g: f64,
    /// Bit-error rate in the good state.
    pub ber_good: f64,
    /// Bit-error rate in the bad state.
    pub ber_bad: f64,
    /// Byte-erasure rate in the good state.
    pub erase_good: f64,
    /// Byte-erasure rate in the bad state.
    pub erase_bad: f64,
}

/// Target statistics for [`GEParams::from_stats`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GETarget {
    /// Desired stationary bit-error rate in `[0, 1]`.
    pub target_ber: f64,
    /// Desired mean error-run length (`>= 1`, finite).
    pub mean_error_run: f64,
    /// Bad-state bit-error rate (defaults to `0.5`).
    pub ber_bad: f64,
    /// Optional fixed bad-state occupancy; `None` selects the clean-good branch.
    pub pi_bad: Option<f64>,
}

impl GETarget {
    /// Target stationary BER and mean error-run length (`ber_bad = 0.5`, clean-good branch).
    #[must_use]
    pub const fn new(target_ber: f64, mean_error_run: f64) -> Self {
        Self {
            target_ber,
            mean_error_run,
            ber_bad: 0.5,
            pi_bad: None,
        }
    }

    /// Set the bad-state BER.
    #[must_use]
    pub const fn ber_bad(mut self, ber_bad: f64) -> Self {
        self.ber_bad = ber_bad;
        self
    }

    /// Fix the bad-state stationary occupancy (`0 < pi_bad < 1`).
    #[must_use]
    pub const fn pi_bad(mut self, pi_bad: f64) -> Self {
        self.pi_bad = Some(pi_bad);
        self
    }
}

/// Closed-form stationary statistics of a [`GEParams`] configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GEAnalysis {
    /// Stationary bit-error rate.
    pub ber: f64,
    /// Stationary mean error-run length; `None` when `ber == 0`, `Some(inf)` when nonterminating.
    pub mean_error_run: Option<f64>,
    /// Stationary bad-state occupancy fraction.
    pub pi_bad: f64,
}

fn ge_err(reason: FitReason) -> ConfigError {
    ConfigError::InfeasibleTarget {
        model: Model::GilbertElliott,
        reason,
    }
}

impl GEParams {
    /// Validate all six probabilities lie cleanly in `[0, 1]`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        check_prob("p_g2b", self.p_g2b)?;
        check_prob("p_b2g", self.p_b2g)?;
        check_prob("ber_good", self.ber_good)?;
        check_prob("ber_bad", self.ber_bad)?;
        check_prob("erase_good", self.erase_good)?;
        check_prob("erase_bad", self.erase_bad)?;
        Ok(())
    }

    /// Compute closed-form stationary BER, occupancy, and mean error-run length.
    ///
    /// When `p_g2b == 0 && p_b2g == 0`, evaluates the minimum-index reachable class
    /// from state `0` (`pi_good = 1, pi_bad = 0`).
    pub fn analyze(&self) -> Result<GEAnalysis, ConfigError> {
        self.validate()?;
        let a = self.p_g2b;
        let b = self.p_b2g;
        let k = self.ber_good;
        let h = self.ber_bad;

        let sum = a + b;
        let (pi_g, pi_b) = if sum > 0.0 {
            (b / sum, a / sum)
        } else {
            (1.0, 0.0)
        };
        let ber = pi_g * k + pi_b * h;
        if ber == 0.0 {
            return Ok(GEAnalysis {
                ber: 0.0,
                mean_error_run: None,
                pi_bad: pi_b,
            });
        }

        // Exact error-run termination probability D = P(E_t, !E_{t+1}).
        let t_g = pi_g * k * ((1.0 - a) * (1.0 - k) + a * (1.0 - h));
        let t_b = pi_b * h * (b * (1.0 - k) + (1.0 - b) * (1.0 - h));
        let term = t_g + t_b;

        let structurally_nonterminating = ((pi_g * k == 0.0)
            || ((1.0 - a) * (1.0 - k) == 0.0 && a * (1.0 - h) == 0.0))
            && ((pi_b * h == 0.0) || (b * (1.0 - k) == 0.0 && (1.0 - b) * (1.0 - h) == 0.0));

        let mean_error_run = if structurally_nonterminating {
            Some(f64::INFINITY)
        } else if term > 0.0 {
            Some(ber / term)
        } else {
            // Avoid spurious INF when tiny products underflowed below binary64 subnormals:
            // scale conditionally via log space.
            let g_term = if pi_g > 0.0 && k > 0.0 {
                let c_g = (1.0 - a) * (1.0 - k) + a * (1.0 - h);
                if c_g > 0.0 {
                    Some((pi_g.ln() + k.ln() + c_g.ln(), pi_g.ln() + k.ln()))
                } else {
                    None
                }
            } else {
                None
            };
            let b_term = if pi_b > 0.0 && h > 0.0 {
                let c_b = b * (1.0 - k) + (1.0 - b) * (1.0 - h);
                if c_b > 0.0 {
                    Some((pi_b.ln() + h.ln() + c_b.ln(), pi_b.ln() + h.ln()))
                } else {
                    None
                }
            } else {
                None
            };
            match (g_term, b_term) {
                (Some((lg, _)), None) => Some((ber.ln() - lg).exp()),
                (None, Some((lb, _))) => Some((ber.ln() - lb).exp()),
                (Some((lg, _)), Some((lb, _))) => {
                    let hi = lg.max(lb);
                    let log_term = hi + ((lg - hi).exp() + (lb - hi).exp()).ln();
                    Some((ber.ln() - log_term).exp())
                }
                (None, None) => Some(f64::INFINITY),
            }
        };

        Ok(GEAnalysis {
            ber,
            mean_error_run,
            pi_bad: pi_b,
        })
    }

    /// Invert target stationary BER and mean error run into [`GEParams`] (`erase_* = 0`).
    pub fn from_stats(target: GETarget) -> Result<Self, ConfigError> {
        let x = check_prob("target_ber", target.target_ber)?;
        let h = check_prob("ber_bad", target.ber_bad)?;
        let l = target.mean_error_run;
        if !l.is_finite() || l < 1.0 {
            return Err(ge_err(FitReason::ImpossibleRunLength));
        }
        match target.pi_bad {
            None => Self::from_stats_clean_good(x, l, h),
            Some(v) => Self::from_stats_fixed_pi(x, l, h, v),
        }
    }

    fn from_stats_clean_good(x: f64, l: f64, h: f64) -> Result<Self, ConfigError> {
        if x == 0.0 {
            return Ok(Self {
                p_g2b: 0.0,
                p_b2g: 0.0,
                ber_good: 0.0,
                ber_bad: h,
                erase_good: 0.0,
                erase_bad: 0.0,
            });
        }
        if x >= h {
            return Err(ge_err(FitReason::ImpossibleEmission));
        }
        let v = x / h;
        if v <= 0.0 || v >= 1.0 || !v.is_finite() {
            return Err(ge_err(FitReason::ImpossibleOccupancy));
        }
        let b = if h == 1.0 {
            1.0 / l
        } else {
            let inv_l = 1.0 / l;
            if inv_l <= 1.0 - h {
                return Err(ge_err(FitReason::ImpossibleRunLength));
            }
            (inv_l - (1.0 - h)) / h
        };
        if !b.is_finite() || b <= 0.0 || b > 1.0 {
            return Err(ge_err(FitReason::ImpossibleRunLength));
        }
        let a = v * b / (1.0 - v);
        if !a.is_finite() || a <= 0.0 || a > 1.0 {
            return Err(ge_err(FitReason::ImpossibleTransition));
        }
        let params = Self {
            p_g2b: a,
            p_b2g: b,
            ber_good: 0.0,
            ber_bad: h,
            erase_good: 0.0,
            erase_bad: 0.0,
        };
        let _ = params.analyze()?;
        Ok(params)
    }

    fn from_stats_fixed_pi(x: f64, l: f64, h: f64, v_raw: f64) -> Result<Self, ConfigError> {
        let v = check_prob("pi_bad", v_raw)?;
        if v <= 0.0 || v >= 1.0 {
            return Err(ge_err(FitReason::ImpossibleOccupancy));
        }
        let w = 1.0 - v;
        if x == 0.0 {
            if h > 0.0 {
                return Err(ge_err(FitReason::ImpossibleEmission));
            }
            return Ok(Self {
                p_g2b: v,
                p_b2g: w,
                ber_good: 0.0,
                ber_bad: 0.0,
                erase_good: 0.0,
                erase_bad: 0.0,
            });
        }
        let vh = v * h;
        let round_tol = 16.0 * f64::EPSILON * (x + vh + w);
        if x + round_tol < vh || x > vh + w + round_tol {
            return Err(ge_err(FitReason::ImpossibleEmission));
        }
        let k = ((-v).mul_add(h, x) / w).clamp(0.0, 1.0);

        let inv_l = 1.0 / l;
        let iid_term = 1.0 - x;
        let iid_tol = 64.0 * f64::EPSILON * (inv_l + iid_term);
        let is_iid_run = x < 1.0 && (inv_l - iid_term).abs() <= iid_tol;
        let equal_emissions = (h - k).abs() <= 16.0 * f64::EPSILON * (h + k);

        if equal_emissions {
            if is_iid_run {
                return Ok(Self {
                    p_g2b: v,
                    p_b2g: w,
                    ber_good: k,
                    ber_bad: h,
                    erase_good: 0.0,
                    erase_bad: 0.0,
                });
            }
            return Err(ge_err(FitReason::ImpossibleRunLength));
        }

        if is_iid_run {
            return Ok(Self {
                p_g2b: v,
                p_b2g: w,
                ber_good: k,
                ber_bad: h,
                erase_good: 0.0,
                erase_bad: 0.0,
            });
        }

        let d0 = w * k * (1.0 - k) + v * h * (1.0 - h);
        let diff = h - k;
        let big_v = v * w * diff * diff;
        if big_v == 0.0 || !big_v.is_finite() {
            return Err(ge_err(FitReason::Unrepresentable));
        }
        let target_term = x * inv_l;
        let num = target_term - d0;
        let s_raw = num / big_v;
        let s_max = 1.0 / v.max(w);
        let s_tol = 64.0 * f64::EPSILON * s_max;
        if !s_raw.is_finite() || s_raw <= 0.0 || s_raw > s_max + s_tol {
            return Err(ge_err(FitReason::ImpossibleRunLength));
        }
        let s = s_raw.min(s_max);
        let a = v * s;
        let b = w * s;
        if a <= 0.0 || b <= 0.0 || a > 1.0 || b > 1.0 || !a.is_finite() || !b.is_finite() {
            return Err(ge_err(FitReason::Unrepresentable));
        }
        let params = Self {
            p_g2b: a,
            p_b2g: b,
            ber_good: k,
            ber_bad: h,
            erase_good: 0.0,
            erase_bad: 0.0,
        };
        let _ = params.analyze()?;
        Ok(params)
    }
}

/// Build a Fritchman channel with `k_good` error-free states and one bad state (`ber_bad`).
///
/// `p_exit[i]` = `P(good[i] -> bad)`, `p_stay_bad` = `P(bad -> bad)`, and
/// `p_return[i]` = `P(bad -> good[i] | leaving bad)` summing to `1` within `1e-9`.
pub fn fritchman(
    k_good: usize,
    p_exit: &[f64],
    p_stay_bad: f64,
    p_return: &[f64],
    ber_bad: f64,
) -> Result<BitChannel, ConfigError> {
    if k_good == 0 {
        return Err(ConfigError::EmptyChain);
    }
    if p_exit.len() != k_good {
        return Err(ConfigError::MatrixShape {
            row: None,
            expected: k_good,
            actual: p_exit.len(),
        });
    }
    if p_return.len() != k_good {
        return Err(ConfigError::MatrixShape {
            row: None,
            expected: k_good,
            actual: p_return.len(),
        });
    }
    let p_stay_bad = check_prob("p_stay_bad", p_stay_bad)?;
    let ber_bad = check_prob("ber_bad", ber_bad)?;
    let mut ret_sum = 0.0;
    for (i, (&pe, &pr)) in p_exit.iter().zip(p_return).enumerate() {
        check_prob("p_exit", pe)?;
        let pr = check_prob("p_return", pr)?;
        ret_sum += pr;
        let _ = i;
    }
    if (ret_sum - 1.0).abs() > 1e-9 {
        return Err(ConfigError::InvalidRowSum {
            row: k_good,
            sum: ret_sum,
        });
    }
    let n = k_good + 1;
    let mut transitions = vec![vec![0.0; n]; n];
    for i in 0..k_good {
        transitions[i][i] = 1.0 - p_exit[i];
        transitions[i][k_good] = p_exit[i];
        transitions[k_good][i] = (1.0 - p_stay_bad) * (p_return[i] / ret_sum);
    }
    transitions[k_good][k_good] = p_stay_bad;
    let mut laws = vec![StateLaw::new(0.0, 0.0); k_good];
    laws.push(StateLaw::new(ber_bad, 0.0));
    BitChannel::from_parts(transitions, laws)
}

fn fritchman_err(reason: FitReason) -> ConfigError {
    ConfigError::InfeasibleTarget {
        model: Model::Fritchman,
        reason,
    }
}

/// Single-pass streaming moment estimator for a single-good-state Fritchman
/// (clean-good Gilbert) model from a binary error trace (`true` = bit error).
///
/// Uses the finite-window run convention (`leading errors included, trailing errors
/// flushed, leading clean gaps counted once terminated by an error, trailing clean
/// gaps censored`). Does not perform a goodness-of-fit test; see
/// [`gap_survival_into`] for gap-distribution validation.
pub fn fit_fritchman1(trace: &[bool], ber_bad: f64) -> Result<(GEParams, f64), ConfigError> {
    let ber_bad = check_prob("ber_bad", ber_bad)?;
    if ber_bad == 0.0 {
        return Err(fritchman_err(FitReason::ImpossibleEmission));
    }
    if trace.is_empty() {
        return Err(fritchman_err(FitReason::EmptyTrace));
    }
    let n = trace.len() as u64;
    let mut errors = 0u64;
    let mut error_runs = 0u64;
    let mut cur_err = 0u64;

    for &bit_err in trace {
        if bit_err {
            errors += 1;
            cur_err += 1;
        } else if cur_err > 0 {
            error_runs += 1;
            cur_err = 0;
        }
    }
    if cur_err > 0 {
        error_runs += 1;
    }

    if errors == 0 {
        return Err(fritchman_err(FitReason::NoErrors));
    }
    if errors == n {
        return Err(fritchman_err(FitReason::NoCleanBits));
    }

    let x_hat = errors as f64 / n as f64;
    let l_hat = errors as f64 / error_runs as f64;
    let params = GEParams::from_stats(GETarget::new(x_hat, l_hat).ber_bad(ber_bad)).map_err(
        |err| match err {
            ConfigError::InfeasibleTarget { reason, .. } => fritchman_err(reason),
            other => other,
        },
    )?;
    let pi_state = x_hat / ber_bad;
    Ok((params, pi_state))
}

/// Empirical vs model clean-gap survival probability `P(G >= length | G >= 1)` for clean-good GE.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct GapSurvival {
    /// Gap length threshold (`>= 1`).
    pub length: u64,
    /// Empirical fraction of complete interior clean gaps with length `>= length`.
    pub empirical: Option<f64>,
    /// Exact clean-good GE survival probability `P(G >= length | G >= 1)`.
    pub model: f64,
    /// Total complete interior clean gaps observed in `trace`.
    pub completed_gaps: u64,
}

/// Compare empirical complete-interior clean-gap survival against a clean-good
/// [`GEParams`] model (`ber_good == 0 && ber_bad > 0`).
///
/// # Panics
/// Panics if `lengths.len() != output.len()`.
#[track_caller]
pub fn gap_survival_into(
    trace: &[bool],
    params: GEParams,
    lengths: &[u64],
    output: &mut [GapSurvival],
) -> Result<(), ConfigError> {
    check_len("gap_survival_into", "output", output.len(), lengths.len());
    params.validate()?;
    if params.ber_good != 0.0 || params.ber_bad <= 0.0 {
        return Err(fritchman_err(FitReason::ImpossibleEmission));
    }
    for &len in lengths {
        if len == 0 {
            return Err(ConfigError::InvalidParameter {
                parameter: "length",
                value: 0.0,
            });
        }
    }

    let a = params.p_g2b;
    let b = params.p_b2g;
    let h = params.ber_bad;
    // M = P * diag(1, 1 - h)
    let m = [[1.0 - a, a * (1.0 - h)], [b, (1.0 - b) * (1.0 - h)]];
    let denom = m[1][0] + m[1][1];
    if !denom.is_finite() || denom <= 0.0 {
        return Err(fritchman_err(FitReason::ImpossibleRunLength));
    }

    // Collect complete interior gaps (strictly bounded between two `true` bits).
    let mut interior_gaps = Vec::new();
    let mut saw_error = false;
    let mut cur_gap = 0u64;
    for &bit_err in trace {
        if bit_err {
            if saw_error && cur_gap > 0 {
                interior_gaps.push(cur_gap);
            }
            saw_error = true;
            cur_gap = 0;
        } else if saw_error {
            cur_gap += 1;
        }
    }
    let completed_gaps = interior_gaps.len() as u64;

    for (dst, &len) in output.iter_mut().zip(lengths) {
        let p_pow = mat2_pow(m, len);
        let num = p_pow[1][0] + p_pow[1][1];
        let model = (num / denom).clamp(0.0, 1.0);
        let empirical = if completed_gaps > 0 {
            let count = interior_gaps.iter().filter(|&&g| g >= len).count() as u64;
            Some(count as f64 / completed_gaps as f64)
        } else {
            None
        };
        *dst = GapSurvival {
            length: len,
            empirical,
            model,
            completed_gaps,
        };
    }
    Ok(())
}

fn mat2_mul(x: [[f64; 2]; 2], y: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            x[0][0] * y[0][0] + x[0][1] * y[1][0],
            x[0][0] * y[0][1] + x[0][1] * y[1][1],
        ],
        [
            x[1][0] * y[0][0] + x[1][1] * y[1][0],
            x[1][0] * y[0][1] + x[1][1] * y[1][1],
        ],
    ]
}

fn mat2_pow(mut base: [[f64; 2]; 2], mut exp: u64) -> [[f64; 2]; 2] {
    let mut acc = [[1.0, 0.0], [0.0, 1.0]];
    while exp > 0 {
        if exp & 1 != 0 {
            acc = mat2_mul(acc, base);
        }
        exp >>= 1;
        if exp > 0 {
            base = mat2_mul(base, base);
        }
    }
    acc
}
