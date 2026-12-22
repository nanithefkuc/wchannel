//! Continuous and soft-decision channel observation generators:
//! - Binary-input AWGN (`BiAwgn`, unfaded and real-amplitude faded),
//! - Real-valued vector AWGN (`RealAwgn`),
//! - Zero-allocation reference constellations (`Labeling`, `pam_into`, `psk_into`, `qam_into`)
//!   and modulators (`modulate_into`, `modulate_bits_into`),
//! - Complex baseband AWGN (`ComplexAwgn`),
//! - Decoupled Rayleigh/Rician block fading with per-block exact-MMSE CSI (`FlatFading`),
//! - Permutation-symmetric `q`-ary orthogonal AWGN (`OrthogonalAwgn`).
//!
//! Produces raw noisy floating-point observations while keeping deterministic
//! LLR and `q`-ary likelihood conversion in `softmetric`.

use core::f64::consts::TAU;
use core::num::NonZeroU64;

use crate::binary::Bits;
use crate::error::{ChannelError, ConfigError, Error, check_len};
use crate::rng::{Domain, SimRng, StreamKey};
use crate::snr::{sigma_from_eb_n0_db, sigma_from_eb_n0_db_with_efficiency, sigma_from_es_n0_db};
use crate::symbol::Symbol;

/// Maximum constellation order supported by reference table constructors (`65,536`).
const MAX_CONSTELLATION_ORDER: usize = 65_536;

/// Binary-input AWGN observation generator (`0 -> +1.0_f32`, `1 -> -1.0_f32` plus `sigma * N(0,1)`).
///
/// Validates at construction that any positive `sigma` also produces a finite positive
/// `f32` variance (`sigma * sigma > 0.0`) compatible with downstream `softmetric` LLR calls.
#[derive(Clone, Debug)]
pub struct BiAwgn {
    sigma: f32,
    variance: f32,
    rng: SimRng,
}

impl BiAwgn {
    /// Construct from explicit `f32` noise standard deviation `sigma >= 0.0`.
    ///
    /// Allows `sigma == 0.0` (noiseless `±1.0` without Gaussian RNG draws).
    /// Rejects positive `sigma` whose `f32` square underflows to `0.0` or overflows.
    pub fn new(key: StreamKey, sigma: f32) -> Result<Self, ConfigError> {
        let (sigma, variance) = validate_biawgn_sigma(sigma)?;
        Ok(Self {
            sigma,
            variance,
            rng: key.rng(Domain::Gaussian),
        })
    }

    /// Construct from unit-energy coded `Eb/N0` (dB) and `0 < code_rate <= 1`.
    pub fn from_eb_n0_db(
        key: StreamKey,
        eb_n0_db: f64,
        code_rate: f64,
    ) -> Result<Self, ConfigError> {
        let sigma_f64 = sigma_from_eb_n0_db(eb_n0_db, code_rate)?;
        let sigma = sigma_f64 as f32;
        if !sigma.is_finite() || sigma == 0.0 {
            return Err(ConfigError::UnrepresentableScale { parameter: "sigma" });
        }
        Self::new(key, sigma)
    }

    /// Configured `f32` noise standard deviation.
    #[must_use]
    pub const fn sigma(&self) -> f32 {
        self.sigma
    }

    /// Precomputed `f32` noise variance (`sigma * sigma`).
    #[must_use]
    pub const fn variance(&self) -> f32 {
        self.variance
    }

    /// Modulate `bits` (`0 -> +1`, `1 -> -1`) and add `sigma * N(0, 1)` into `received`.
    ///
    /// Consumes zero Gaussian draws when `sigma == 0.0`.
    ///
    /// # Panics
    /// Panics if `received.len() != bits.n_bits()` or `bits` packed capacity mismatches.
    #[track_caller]
    pub fn apply_into(&mut self, bits: Bits<'_>, received: &mut [f32]) -> Result<(), ChannelError> {
        bits.validate()?;
        let n = bits.n_bits();
        check_len("BiAwgn::apply_into", "received", received.len(), n);
        if self.sigma == 0.0 {
            for (i, dst) in received.iter_mut().enumerate() {
                *dst = if bits.get_logical(i) { -1.0 } else { 1.0 };
            }
            return Ok(());
        }
        for (i, dst) in received.iter_mut().enumerate() {
            let s = if bits.get_logical(i) {
                -1.0_f32
            } else {
                1.0_f32
            };
            let z = self.rng.standard_normal_f32();
            let y = s + self.sigma * z;
            if !y.is_finite() {
                return Err(ChannelError::SampleOverflow { index: i });
            }
            *dst = y;
        }
        Ok(())
    }

    /// Convenience allocating wrapper around [`apply_into`](BiAwgn::apply_into).
    #[track_caller]
    pub fn apply(&mut self, bits: Bits<'_>) -> Result<Vec<f32>, ChannelError> {
        bits.validate()?;
        let mut out = vec![0.0_f32; bits.n_bits()];
        self.apply_into(bits, &mut out)?;
        Ok(out)
    }

    /// Deterministically transform `bits` using caller-supplied `standard_normal` corpus `z`.
    ///
    /// # Panics
    /// Panics if `standard_normal.len() != bits.n_bits()`, `received.len() != bits.n_bits()`,
    /// or `bits` packed capacity mismatches.
    #[track_caller]
    pub fn with_noise_into(
        &self,
        bits: Bits<'_>,
        standard_normal: &[f32],
        received: &mut [f32],
    ) -> Result<(), ChannelError> {
        bpsk_validated_into(bits, standard_normal, self.sigma, received)
    }

    /// Modulate `bits` (`0 -> +1`, `1 -> -1`), scale by real amplitudes `amplitudes[i]`,
    /// and add `sigma * N(0, 1)` into `received`.
    ///
    /// Validates `bits` and finiteness of all `amplitudes` before drawing randomness or
    /// writing `received`. Consumes zero Gaussian draws when `sigma == 0.0`. With
    /// `amplitudes` all `1.0`, output is bit-identical to [`apply_into`](BiAwgn::apply_into).
    ///
    /// # Panics
    /// Panics if `amplitudes.len() != bits.n_bits()`, `received.len() != bits.n_bits()`,
    /// or `bits` packed capacity mismatches.
    #[track_caller]
    pub fn apply_faded_into(
        &mut self,
        bits: Bits<'_>,
        amplitudes: &[f32],
        received: &mut [f32],
    ) -> Result<(), ChannelError> {
        bits.validate()?;
        let n = bits.n_bits();
        check_len(
            "BiAwgn::apply_faded_into",
            "amplitudes",
            amplitudes.len(),
            n,
        );
        check_len("BiAwgn::apply_faded_into", "received", received.len(), n);
        validate_finite_f32(amplitudes)?;
        if self.sigma == 0.0 {
            for (i, (&a, dst)) in amplitudes.iter().zip(received.iter_mut()).enumerate() {
                let s = if bits.get_logical(i) {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let y = a * s;
                if !y.is_finite() {
                    return Err(ChannelError::SampleOverflow { index: i });
                }
                *dst = y;
            }
            return Ok(());
        }
        for (i, (&a, dst)) in amplitudes.iter().zip(received.iter_mut()).enumerate() {
            let s = if bits.get_logical(i) {
                -1.0_f32
            } else {
                1.0_f32
            };
            let z = self.rng.standard_normal_f32();
            let y = a * s + self.sigma * z;
            if !y.is_finite() {
                return Err(ChannelError::SampleOverflow { index: i });
            }
            *dst = y;
        }
        Ok(())
    }

    /// Deterministically transform `bits` scaled by `amplitudes` using caller-supplied
    /// `standard_normal` corpus `z`: `amplitudes[i] * s_i + sigma * z[i]`.
    ///
    /// # Panics
    /// Panics if slice lengths differ from `bits.n_bits()` or packed capacity mismatches.
    #[track_caller]
    pub fn with_faded_noise_into(
        &self,
        bits: Bits<'_>,
        amplitudes: &[f32],
        standard_normal: &[f32],
        received: &mut [f32],
    ) -> Result<(), ChannelError> {
        bits.validate()?;
        let n = bits.n_bits();
        check_len(
            "BiAwgn::with_faded_noise_into",
            "amplitudes",
            amplitudes.len(),
            n,
        );
        check_len(
            "BiAwgn::with_faded_noise_into",
            "standard_normal",
            standard_normal.len(),
            n,
        );
        check_len(
            "BiAwgn::with_faded_noise_into",
            "received",
            received.len(),
            n,
        );
        validate_finite_f32(amplitudes)?;
        validate_finite_f32(standard_normal)?;
        for (i, ((&a, &z), dst)) in amplitudes
            .iter()
            .zip(standard_normal.iter())
            .zip(received.iter_mut())
            .enumerate()
        {
            let s = if bits.get_logical(i) {
                -1.0_f32
            } else {
                1.0_f32
            };
            let y = if self.sigma == 0.0 {
                a * s
            } else {
                a * s + self.sigma * z
            };
            if !y.is_finite() {
                return Err(ChannelError::SampleOverflow { index: i });
            }
            *dst = y;
        }
        Ok(())
    }
}

/// Bit-to-point labeling rule for reference constellations ([`pam_into`], [`psk_into`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Labeling {
    /// Natural ascending index order (supports any order `2..=65_536`, including odd primes).
    Natural,
    /// Gray adjacency labeling (requires a power-of-two order `2..=65_536`).
    Gray,
}

/// Fill `out` with a unit-average-energy `M`-PAM constellation (`[I, 0.0]`) indexed by label `0..M`.
///
/// Supports `M = out.len()` in `2..=65_536`:
/// - [`Labeling::Natural`]: maps `a` to `((M - 1) - 2a) / sqrt((M^2 - 1) / 3)` (`0 -> +max`,
///   reducing to `0 -> +1, 1 -> -1` at `M = 2`).
/// - [`Labeling::Gray`]: requires power-of-two `M = 2^k` and follows 3GPP TS 38.211 §5.1
///   recursive nested Gray labeling with LSB-first bit extraction `c_j = (a >> j) & 1`
///   (`c_0` is the sign bit: `0 -> +`, `1 -> -`).
pub fn pam_into(labeling: Labeling, out: &mut [[f32; 2]]) -> Result<(), ConfigError> {
    let m = out.len();
    if !(2..=MAX_CONSTELLATION_ORDER).contains(&m) {
        return Err(ConfigError::InvalidAlphabet { q: m as u128 });
    }
    if matches!(labeling, Labeling::Gray) && !m.is_power_of_two() {
        return Err(ConfigError::InvalidAlphabet { q: m as u128 });
    }
    let mf = m as f64;
    let scale = (3.0 / ((mf - 1.0) * (mf + 1.0))).sqrt();
    match labeling {
        Labeling::Natural => {
            for (a, slot) in out.iter_mut().enumerate() {
                let level = (m as i64 - 1) - 2 * (a as i64);
                *slot = [(level as f64 * scale) as f32, 0.0_f32];
            }
        }
        Labeling::Gray => {
            let bits = m.trailing_zeros();
            for (a, slot) in out.iter_mut().enumerate() {
                let level = gray_pam_level_i64(a, bits);
                *slot = [(level as f64 * scale) as f32, 0.0_f32];
            }
        }
    }
    Ok(())
}

/// Fill `out` with a unit-energy `M`-PSK constellation (`[cos(2pi k / M), sin(2pi k / M)]`)
/// indexed by label `0..M` with zero phase offset (`0 -> [+1, 0]`).
///
/// Supports `M = out.len()` in `2..=65_536`:
/// - [`Labeling::Natural`]: label `a = k` for all `M >= 2` (including odd primes).
/// - [`Labeling::Gray`]: requires power-of-two `M = 2^k`, mapping physical index `k`
///   to label `a = k ^ (k >> 1)` (cyclic Gray adjacency). For diagonal 3GPP QPSK, use
///   [`qam_into`] with length `4`.
pub fn psk_into(labeling: Labeling, out: &mut [[f32; 2]]) -> Result<(), ConfigError> {
    let m = out.len();
    if !(2..=MAX_CONSTELLATION_ORDER).contains(&m) {
        return Err(ConfigError::InvalidAlphabet { q: m as u128 });
    }
    if matches!(labeling, Labeling::Gray) && !m.is_power_of_two() {
        return Err(ConfigError::InvalidAlphabet { q: m as u128 });
    }
    let mf = m as f64;
    for k in 0..m {
        let pt = if k == 0 {
            [1.0_f32, 0.0_f32]
        } else if m % 2 == 0 && k == m / 2 {
            [-1.0_f32, 0.0_f32]
        } else if m % 4 == 0 && k == m / 4 {
            [0.0_f32, 1.0_f32]
        } else if m % 4 == 0 && k == 3 * (m / 4) {
            [0.0_f32, -1.0_f32]
        } else {
            let theta = TAU * (k as f64) / mf;
            [theta.cos() as f32, theta.sin() as f32]
        };
        let label = match labeling {
            Labeling::Natural => k,
            Labeling::Gray => k ^ (k >> 1),
        };
        out[label] = pt;
    }
    Ok(())
}

/// Fill `out` with a unit-average-energy square `M`-QAM constellation following
/// 3GPP TS 38.211 §5.1 recursive nested Gray labeling (`M = 4^k` in `4..=65_536`).
///
/// With LSB-first logical label bits `b_j = (label >> j) & 1`, even bits `(b_0, b_2, ...)`
/// drive the `I` axis and odd bits `(b_1, b_3, ...)` drive the `Q` axis via nested Gray PAM,
/// scaled by `1 / sqrt(2 * (M - 1) / 3)`. At `M = 4`, this yields exact diagonal 3GPP QPSK
/// `[1 - 2*b_0, 1 - 2*b_1] / sqrt(2)`.
pub fn qam_into(out: &mut [[f32; 2]]) -> Result<(), ConfigError> {
    let m = out.len();
    if !(4..=MAX_CONSTELLATION_ORDER).contains(&m)
        || !m.is_power_of_two()
        || (m.trailing_zeros() % 2 != 0)
    {
        return Err(ConfigError::InvalidAlphabet { q: m as u128 });
    }
    let axis_bits = m.trailing_zeros() / 2;
    let scale = (3.0 / (2.0 * (m - 1) as f64)).sqrt();
    for (label, slot) in out.iter_mut().enumerate() {
        let mut i_label = 0usize;
        let mut q_label = 0usize;
        for r in 0..axis_bits {
            i_label |= ((label >> (2 * r)) & 1) << r;
            q_label |= ((label >> (2 * r + 1)) & 1) << r;
        }
        let xi = gray_pam_level_i64(i_label, axis_bits) as f64 * scale;
        let xq = gray_pam_level_i64(q_label, axis_bits) as f64 * scale;
        *slot = [xi as f32, xq as f32];
    }
    Ok(())
}

/// Map unsigned symbol labels `labels` through constellation table `points` into `out`.
///
/// Validates all `points` are finite and all `labels[i] < points.len()` before writing `out`.
///
/// # Panics
/// Panics if `points.len() < 2` or `out.len() != labels.len()`.
#[track_caller]
pub fn modulate_into<T: Symbol>(
    points: &[[f32; 2]],
    labels: &[T],
    out: &mut [[f32; 2]],
) -> Result<(), ChannelError> {
    assert!(
        points.len() >= 2,
        "modulate_into: points.len() = {} < 2",
        points.len()
    );
    check_len("modulate_into", "out", out.len(), labels.len());
    validate_finite_complex_f32(points)?;
    let q = points.len() as u128;
    for (index, &sym) in labels.iter().enumerate() {
        let v = sym.to_index();
        if v >= q {
            return Err(ChannelError::InvalidSymbol { index, value: v, q });
        }
    }
    for (&sym, dst) in labels.iter().zip(out.iter_mut()) {
        *dst = points[sym.to_index() as usize];
    }
    Ok(())
}

/// Pack groups of `m = log2(points.len())` logical bits (LSB-first within each symbol)
/// and map them through constellation table `points` into `out`.
///
/// Validates `bits` and finiteness of all `points` before writing `out`.
///
/// # Panics
/// Panics if `points.len() < 2`, `!points.len().is_power_of_two()`,
/// `bits.n_bits() % m != 0`, `out.len() != bits.n_bits() / m`, or packed capacity mismatches.
#[track_caller]
pub fn modulate_bits_into(
    points: &[[f32; 2]],
    bits: Bits<'_>,
    out: &mut [[f32; 2]],
) -> Result<(), ChannelError> {
    let order = points.len();
    assert!(
        order >= 2 && order.is_power_of_two(),
        "modulate_bits_into: points.len() = {order} must be a power of two >= 2"
    );
    let m = order.trailing_zeros() as usize;
    let n_bits = bits.n_bits();
    assert!(
        n_bits % m == 0,
        "modulate_bits_into: n_bits ({n_bits}) is not divisible by bits_per_symbol ({m})"
    );
    check_len("modulate_bits_into", "out", out.len(), n_bits / m);
    bits.validate()?;
    validate_finite_complex_f32(points)?;
    for (sym_idx, dst) in out.iter_mut().enumerate() {
        let base = sym_idx * m;
        let mut label = 0usize;
        for bit_pos in 0..m {
            if bits.get_logical(base + bit_pos) {
                label |= 1usize << bit_pos;
            }
        }
        *dst = points[label];
    }
    Ok(())
}

/// Complex baseband AWGN channel (`y = h * x + sigma * (z_I + j z_Q)` in `[f32; 2]`).
///
/// Uses `Domain::Gaussian` drawing `I` then `Q` per symbol via `standard_normal_f32()`.
/// `sigma` and `variance()` represent the **per-real-dimension** noise scale (`sigma^2 = N0 / 2`),
/// so total complex noise power is `E|n|^2 = 2 * variance() = N0`.
#[derive(Clone, Debug)]
pub struct ComplexAwgn {
    sigma: f32,
    variance: f32,
    rng: SimRng,
}

impl ComplexAwgn {
    /// Construct from explicit per-real-dimension `f32` standard deviation `sigma >= 0.0`.
    ///
    /// Allows `sigma == 0.0` (noiseless, consuming zero Gaussian draws).
    /// Rejects positive `sigma` whose `f32` square underflows to `0.0` or overflows.
    pub fn new(key: StreamKey, sigma: f32) -> Result<Self, ConfigError> {
        let (sigma, variance) = validate_biawgn_sigma(sigma)?;
        Ok(Self {
            sigma,
            variance,
            rng: key.rng(Domain::Gaussian),
        })
    }

    /// Construct from unit-energy symbol SNR `es_n0_db` (dB): `sigma = 10^(-es_n0_db / 20) / sqrt(2)`.
    pub fn from_es_n0_db(key: StreamKey, es_n0_db: f64) -> Result<Self, ConfigError> {
        let sigma_f64 = sigma_from_es_n0_db(es_n0_db)?;
        let sigma = sigma_f64 as f32;
        if !sigma.is_finite() || sigma == 0.0 {
            return Err(ConfigError::UnrepresentableScale { parameter: "sigma" });
        }
        Self::new(key, sigma)
    }

    /// Construct from `eb_n0_db` (dB) and arbitrary positive spectral efficiency `bits_per_symbol`
    /// (`R * log2(M)`, which may exceed `1.0`).
    pub fn from_eb_n0_db_with_efficiency(
        key: StreamKey,
        eb_n0_db: f64,
        bits_per_symbol: f64,
    ) -> Result<Self, ConfigError> {
        let sigma_f64 = sigma_from_eb_n0_db_with_efficiency(eb_n0_db, bits_per_symbol)?;
        let sigma = sigma_f64 as f32;
        if !sigma.is_finite() || sigma == 0.0 {
            return Err(ConfigError::UnrepresentableScale { parameter: "sigma" });
        }
        Self::new(key, sigma)
    }

    /// Configured per-real-dimension `f32` noise standard deviation (`sqrt(N0 / 2)`).
    #[must_use]
    pub const fn sigma(&self) -> f32 {
        self.sigma
    }

    /// Precomputed per-real-dimension `f32` noise variance (`sigma^2 = N0 / 2`).
    #[must_use]
    pub const fn variance(&self) -> f32 {
        self.variance
    }

    /// Add complex AWGN `y[i] = input[i] + sigma * [z_I, z_Q]` into `received`.
    ///
    /// Pre-validates finiteness of `input` before consuming randomness.
    ///
    /// # Panics
    /// Panics if `received.len() != input.len()`.
    #[track_caller]
    pub fn apply_into(
        &mut self,
        input: &[[f32; 2]],
        received: &mut [[f32; 2]],
    ) -> Result<(), ChannelError> {
        check_len(
            "ComplexAwgn::apply_into",
            "received",
            received.len(),
            input.len(),
        );
        validate_finite_complex_f32(input)?;
        if self.sigma == 0.0 {
            received.copy_from_slice(input);
            return Ok(());
        }
        for (index, (&x, dst)) in input.iter().zip(received.iter_mut()).enumerate() {
            let zi = self.rng.standard_normal_f32();
            let zq = self.rng.standard_normal_f32();
            let yi = x[0] + self.sigma * zi;
            let yq = x[1] + self.sigma * zq;
            if !yi.is_finite() || !yq.is_finite() {
                return Err(ChannelError::SampleOverflow { index });
            }
            *dst = [yi, yq];
        }
        Ok(())
    }

    /// Multiply `input` by complex fading coefficients `gains` and add complex AWGN into `received`:
    /// `y[i] = gains[i] * input[i] + sigma * [z_I, z_Q]`.
    ///
    /// Pre-validates finiteness of `input` and `gains` before consuming randomness.
    ///
    /// # Panics
    /// Panics if `gains.len() != input.len()` or `received.len() != input.len()`.
    #[track_caller]
    pub fn apply_faded_into(
        &mut self,
        input: &[[f32; 2]],
        gains: &[[f32; 2]],
        received: &mut [[f32; 2]],
    ) -> Result<(), ChannelError> {
        check_len(
            "ComplexAwgn::apply_faded_into",
            "gains",
            gains.len(),
            input.len(),
        );
        check_len(
            "ComplexAwgn::apply_faded_into",
            "received",
            received.len(),
            input.len(),
        );
        validate_finite_complex_f32(input)?;
        validate_finite_complex_f32(gains)?;
        if self.sigma == 0.0 {
            for (index, ((&x, &h), dst)) in input
                .iter()
                .zip(gains.iter())
                .zip(received.iter_mut())
                .enumerate()
            {
                let yi = h[0] * x[0] - h[1] * x[1];
                let yq = h[0] * x[1] + h[1] * x[0];
                if !yi.is_finite() || !yq.is_finite() {
                    return Err(ChannelError::SampleOverflow { index });
                }
                *dst = [yi, yq];
            }
            return Ok(());
        }
        for (index, ((&x, &h), dst)) in input
            .iter()
            .zip(gains.iter())
            .zip(received.iter_mut())
            .enumerate()
        {
            let zi = self.rng.standard_normal_f32();
            let zq = self.rng.standard_normal_f32();
            let yi = (h[0] * x[0] - h[1] * x[1]) + self.sigma * zi;
            let yq = (h[0] * x[1] + h[1] * x[0]) + self.sigma * zq;
            if !yi.is_finite() || !yq.is_finite() {
                return Err(ChannelError::SampleOverflow { index });
            }
            *dst = [yi, yq];
        }
        Ok(())
    }

    /// Deterministically transform `input` (optionally faded by `gains`) with caller-supplied
    /// complex `standard_normal` corpus `z`.
    ///
    /// # Panics
    /// Panics if slice lengths differ from `input.len()`.
    #[track_caller]
    pub fn with_noise_into(
        &self,
        input: &[[f32; 2]],
        gains: Option<&[[f32; 2]]>,
        standard_normal: &[[f32; 2]],
        received: &mut [[f32; 2]],
    ) -> Result<(), ChannelError> {
        let n = input.len();
        if let Some(h) = gains {
            check_len("ComplexAwgn::with_noise_into", "gains", h.len(), n);
        }
        check_len(
            "ComplexAwgn::with_noise_into",
            "standard_normal",
            standard_normal.len(),
            n,
        );
        check_len(
            "ComplexAwgn::with_noise_into",
            "received",
            received.len(),
            n,
        );
        validate_finite_complex_f32(input)?;
        if let Some(h) = gains {
            validate_finite_complex_f32(h)?;
        }
        validate_finite_complex_f32(standard_normal)?;
        for (index, ((&x, &z), dst)) in input
            .iter()
            .zip(standard_normal.iter())
            .zip(received.iter_mut())
            .enumerate()
        {
            let (si, sq) = match gains {
                Some(h) => (
                    h[index][0] * x[0] - h[index][1] * x[1],
                    h[index][0] * x[1] + h[index][1] * x[0],
                ),
                None => (x[0], x[1]),
            };
            let (yi, yq) = if self.sigma == 0.0 {
                (si, sq)
            } else {
                (si + self.sigma * z[0], sq + self.sigma * z[1])
            };
            if !yi.is_finite() || !yq.is_finite() {
                return Err(ChannelError::SampleOverflow { index });
            }
            *dst = [yi, yq];
        }
        Ok(())
    }
}

/// Fading distribution law for [`FlatFading`] (normalized to unit average power `E|h|^2 = 1`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FadingLaw {
    /// Circularly symmetric complex normal `h ~ CN(0, 1)`.
    Rayleigh,
    /// Rician fading with linear `K >= 0` and line-of-sight component along `+I`:
    /// `h = sqrt(K / (K + 1)) + sqrt(1 / (2 * (K + 1))) * (u + j v)`.
    /// `k_factor == 0.0` produces bit-identical realizations to [`FadingLaw::Rayleigh`].
    Rician {
        /// Linear Rician `K`-factor (`finite && >= 0.0`).
        k_factor: f64,
    },
}

/// Temporal coherence structure for [`FlatFading`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coherence {
    /// Piecewise-constant block fading holding each coefficient for `len` channel uses
    /// (`len = 1` is i.i.d. fast fading; residual block state persists across calls).
    Block {
        /// Block length in channel uses (`>= 1`).
        len: NonZeroU64,
    },
}

/// Decoupled Rayleigh/Rician flat-fading generator (`Domain::Fading`) with optional
/// per-coherence-block exact orthogonal MMSE CSI estimates (`Domain::CsiNoise`).
///
/// Always satisfies `E|h|^2 = 1`. When configured with [`with_csi_error`](FlatFading::with_csi_error)
/// (`error_variance > 0`), both the true gain `h` and its MMSE estimate `h_hat` are drawn once
/// per coherence block boundary in `f64` regardless of which `fill_*` method advances the block,
/// guaranteeing exact `h | h_hat ~ CN(h_hat, error_variance)` and aligned block boundaries.
///
/// Note on receiver inference: passing `h_hat` with scalar variance
/// `noise_variance + 0.5 * csi_error_variance()` gives the exact single-symbol matched
/// marginal metric for constant-modulus modulations (BPSK/PSK/QPSK, `|x|^2 == 1`); for
/// multi-ring constellations (PAM/QAM), the exact matched likelihood includes a
/// symbol-energy-dependent variance and log-determinant term, so scalar-variance demapping
/// acts as an average-energy / plug-in receiver experiment.
#[derive(Clone, Debug)]
pub struct FlatFading {
    mu: f64,
    scatter_sigma: f64,
    scattered_var: f64,
    block_len: u64,
    remaining: u64,
    cur_h: [f32; 2],
    cur_amp: f32,
    cur_hat: [f32; 2],
    csi_error_var: f64,
    csi_shrink: f64,
    csi_sigma: f64,
    fading_rng: SimRng,
    csi_rng: SimRng,
}

impl FlatFading {
    /// Construct a flat-fading generator bound to `key` with exact CSI (`csi_error_variance == 0.0`).
    pub fn new(key: StreamKey, law: FadingLaw, coherence: Coherence) -> Result<Self, ConfigError> {
        let (mu, scatter_sigma, scattered_var) = match law {
            FadingLaw::Rayleigh => (0.0_f64, 0.5_f64.sqrt(), 1.0_f64),
            FadingLaw::Rician { k_factor } => {
                if !k_factor.is_finite() || k_factor < 0.0 {
                    return Err(ConfigError::InvalidParameter {
                        parameter: "k_factor",
                        value: k_factor,
                    });
                }
                if k_factor == 0.0 {
                    (0.0_f64, 0.5_f64.sqrt(), 1.0_f64)
                } else if k_factor <= 1.0 {
                    let kp1 = k_factor + 1.0;
                    let scattered_var = 1.0 / kp1;
                    (
                        (k_factor / kp1).sqrt(),
                        (0.5 * scattered_var).sqrt(),
                        scattered_var,
                    )
                } else {
                    let inv_k = 1.0 / k_factor;
                    let kp1_over_k = 1.0 + inv_k;
                    let scattered_var = inv_k / kp1_over_k;
                    let scatter_sigma = (0.5 * scattered_var).sqrt();
                    if !(scattered_var > 0.0 && scatter_sigma.is_finite() && scatter_sigma > 0.0) {
                        return Err(ConfigError::UnrepresentableScale {
                            parameter: "k_factor",
                        });
                    }
                    ((1.0 / kp1_over_k).sqrt(), scatter_sigma, scattered_var)
                }
            }
        };
        let Coherence::Block { len } = coherence;
        Ok(Self {
            mu,
            scatter_sigma,
            scattered_var,
            block_len: len.get(),
            remaining: 0,
            cur_h: [1.0_f32, 0.0_f32],
            cur_amp: 1.0_f32,
            cur_hat: [1.0_f32, 0.0_f32],
            csi_error_var: 0.0,
            csi_shrink: 1.0,
            csi_sigma: 0.0,
            fading_rng: key.rng(Domain::Fading),
            csi_rng: key.rng(Domain::CsiNoise),
        })
    }

    /// Configure exact per-block orthogonal MMSE CSI estimation error variance `sigma_e^2`.
    ///
    /// Requires `0.0 <= error_variance < 1.0 / (K + 1.0)` (strictly less than scattered power).
    /// Setting `error_variance == 0.0` leaves exact CSI and consumes zero `Domain::CsiNoise` draws.
    ///
    /// Reconfiguration is permitted before the first sample or at a coherence-block boundary
    /// (`remaining == 0`), or mid-block when `error_variance` is unchanged. Changing the variance
    /// partway through an active coherence block returns [`ConfigError::ActiveBlockReconfiguration`]
    /// without perturbing the underlying fading stream.
    pub fn with_csi_error(mut self, error_variance: f64) -> Result<Self, ConfigError> {
        if !error_variance.is_finite()
            || error_variance < 0.0
            || error_variance >= self.scattered_var
        {
            return Err(ConfigError::InvalidParameter {
                parameter: "error_variance",
                value: error_variance,
            });
        }
        let normalized = if error_variance == 0.0 {
            0.0
        } else {
            error_variance
        };
        if self.remaining > 0 {
            if normalized == self.csi_error_var {
                return Ok(self);
            }
            return Err(ConfigError::ActiveBlockReconfiguration);
        }
        if normalized == 0.0 {
            self.csi_error_var = 0.0;
            self.csi_shrink = 1.0;
            self.csi_sigma = 0.0;
            return Ok(self);
        }
        let c = 1.0 - normalized / self.scattered_var;
        let csi_sigma = (0.5 * normalized * c).sqrt();
        if !(c > 0.0 && csi_sigma.is_finite() && csi_sigma > 0.0) {
            return Err(ConfigError::UnrepresentableScale {
                parameter: "error_variance",
            });
        }
        self.csi_error_var = normalized;
        self.csi_shrink = c;
        self.csi_sigma = csi_sigma;
        Ok(self)
    }

    /// Configured total complex MMSE CSI estimation error variance `E|h - h_hat|^2`.
    #[must_use]
    pub const fn csi_error_variance(&self) -> f64 {
        self.csi_error_var
    }

    /// Fill `gains` with complex fading coefficients `[h_I, h_Q]`.
    pub fn fill_into(&mut self, gains: &mut [[f32; 2]]) {
        for slot in gains.iter_mut() {
            if self.remaining == 0 {
                self.sample_block();
            }
            *slot = self.cur_h;
            self.remaining -= 1;
        }
    }

    /// Fill `gains` with true complex gains `h` and `estimates` with per-block MMSE estimates `h_hat`.
    ///
    /// When `csi_error_variance() == 0.0`, `estimates` receives exact copies of `gains` without
    /// drawing from `Domain::CsiNoise`.
    ///
    /// # Panics
    /// Panics if `estimates.len() != gains.len()`.
    #[track_caller]
    pub fn fill_with_estimates_into(&mut self, gains: &mut [[f32; 2]], estimates: &mut [[f32; 2]]) {
        check_len(
            "FlatFading::fill_with_estimates_into",
            "estimates",
            estimates.len(),
            gains.len(),
        );
        for (h_dst, hat_dst) in gains.iter_mut().zip(estimates.iter_mut()) {
            if self.remaining == 0 {
                self.sample_block();
            }
            *h_dst = self.cur_h;
            *hat_dst = self.cur_hat;
            self.remaining -= 1;
        }
    }

    /// Fill `amplitudes` with real fading magnitudes `|h|` from the same underlying process.
    pub fn fill_amplitudes_into(&mut self, amplitudes: &mut [f32]) {
        for slot in amplitudes.iter_mut() {
            if self.remaining == 0 {
                self.sample_block();
            }
            *slot = self.cur_amp;
            self.remaining -= 1;
        }
    }

    fn sample_block(&mut self) {
        let u = self.fading_rng.standard_normal_f64();
        let v = self.fading_rng.standard_normal_f64();
        let h_re = self.mu + self.scatter_sigma * u;
        let h_im = self.scatter_sigma * v;
        self.cur_h = [h_re as f32, h_im as f32];
        self.cur_amp = h_re.hypot(h_im) as f32;
        if self.csi_error_var > 0.0 {
            let w0 = self.csi_rng.standard_normal_f64();
            let w1 = self.csi_rng.standard_normal_f64();
            let hat_re = self.mu + self.csi_shrink * (h_re - self.mu) + self.csi_sigma * w0;
            let hat_im = self.csi_shrink * h_im + self.csi_sigma * w1;
            self.cur_hat = [hat_re as f32, hat_im as f32];
        } else {
            self.cur_hat = self.cur_h;
        }
        self.remaining = self.block_len;
    }
}

/// Permutation-symmetric `q`-ary orthogonal AWGN generator (`Domain::Gaussian`).
///
/// Transmitting symbol `a in 0..order` emits the `order`-dimensional vector
/// `y[r] = (if r == a { 1.0 } else { 0.0 }) + sigma * z[r]` (`Es = 1`, per-dimension variance `sigma^2 = N0 / 2`).
/// Draws Gaussian samples in coordinate-major, candidate-index-major order.
#[derive(Clone, Debug)]
pub struct OrthogonalAwgn {
    order: usize,
    sigma: f32,
    variance: f32,
    rng: SimRng,
}

impl OrthogonalAwgn {
    /// Construct a `q`-ary orthogonal AWGN generator (`order >= 2`, `sigma >= 0.0`).
    pub fn new(key: StreamKey, order: usize, sigma: f32) -> Result<Self, ConfigError> {
        if order < 2 {
            return Err(ConfigError::InvalidAlphabet { q: order as u128 });
        }
        let (sigma, variance) = validate_biawgn_sigma(sigma)?;
        Ok(Self {
            order,
            sigma,
            variance,
            rng: key.rng(Domain::Gaussian),
        })
    }

    /// Construct from `eb_n0_db` (dB) and `0 < code_rate <= 1` using spectral efficiency
    /// `bits_per_symbol = code_rate * log2(order)`.
    pub fn from_eb_n0_db(
        key: StreamKey,
        order: usize,
        eb_n0_db: f64,
        code_rate: f64,
    ) -> Result<Self, ConfigError> {
        if order < 2 {
            return Err(ConfigError::InvalidAlphabet { q: order as u128 });
        }
        if !code_rate.is_finite() || code_rate <= 0.0 || code_rate > 1.0 {
            return Err(ConfigError::InvalidParameter {
                parameter: "code_rate",
                value: code_rate,
            });
        }
        let efficiency = code_rate * (order as f64).log2();
        let sigma_f64 = sigma_from_eb_n0_db_with_efficiency(eb_n0_db, efficiency)?;
        let sigma = sigma_f64 as f32;
        if !sigma.is_finite() || sigma == 0.0 {
            return Err(ConfigError::UnrepresentableScale { parameter: "sigma" });
        }
        Self::new(key, order, sigma)
    }

    /// Configured alphabet order `q`.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Configured per-dimension `f32` noise standard deviation (`sqrt(N0 / 2)`).
    #[must_use]
    pub const fn sigma(&self) -> f32 {
        self.sigma
    }

    /// Precomputed per-dimension `f32` noise variance (`sigma^2 = N0 / 2`).
    #[must_use]
    pub const fn variance(&self) -> f32 {
        self.variance
    }

    /// Write noisy orthogonal correlator outputs into `received` (`received.len() == labels.len() * order`).
    ///
    /// Pre-validates all `labels[i] < order` before consuming randomness.
    /// Consumes zero Gaussian draws when `sigma == 0.0`.
    ///
    /// # Panics
    /// Panics if `labels.len() * order` overflows `usize` or differs from `received.len()`.
    #[track_caller]
    pub fn apply_into<T: Symbol>(
        &mut self,
        labels: &[T],
        received: &mut [f32],
    ) -> Result<(), ChannelError> {
        let expected = labels
            .len()
            .checked_mul(self.order)
            .expect("OrthogonalAwgn::apply_into: labels.len() * order overflowed usize");
        check_len(
            "OrthogonalAwgn::apply_into",
            "received",
            received.len(),
            expected,
        );
        let q = self.order as u128;
        for (index, &sym) in labels.iter().enumerate() {
            let v = sym.to_index();
            if v >= q {
                return Err(ChannelError::InvalidSymbol { index, value: v, q });
            }
        }
        if self.sigma == 0.0 {
            for (sym_idx, &sym) in labels.iter().enumerate() {
                let row = &mut received[sym_idx * self.order..(sym_idx + 1) * self.order];
                row.fill(0.0_f32);
                row[sym.to_index() as usize] = 1.0_f32;
            }
            return Ok(());
        }
        for (sym_idx, &sym) in labels.iter().enumerate() {
            let target = sym.to_index() as usize;
            let base = sym_idx * self.order;
            for r in 0..self.order {
                let z = self.rng.standard_normal_f32();
                let s = if r == target { 1.0_f32 } else { 0.0_f32 };
                let y = s + self.sigma * z;
                if !y.is_finite() {
                    return Err(ChannelError::SampleOverflow { index: base + r });
                }
                received[base + r] = y;
            }
        }
        Ok(())
    }

    /// Deterministically transform `labels` using caller-supplied `standard_normal` corpus `z`.
    ///
    /// # Panics
    /// Panics if `standard_normal.len()` or `received.len()` differs from `labels.len() * order`.
    #[track_caller]
    pub fn with_noise_into<T: Symbol>(
        &self,
        labels: &[T],
        standard_normal: &[f32],
        received: &mut [f32],
    ) -> Result<(), ChannelError> {
        let expected = labels
            .len()
            .checked_mul(self.order)
            .expect("OrthogonalAwgn::with_noise_into: labels.len() * order overflowed usize");
        check_len(
            "OrthogonalAwgn::with_noise_into",
            "standard_normal",
            standard_normal.len(),
            expected,
        );
        check_len(
            "OrthogonalAwgn::with_noise_into",
            "received",
            received.len(),
            expected,
        );
        let q = self.order as u128;
        for (index, &sym) in labels.iter().enumerate() {
            let v = sym.to_index();
            if v >= q {
                return Err(ChannelError::InvalidSymbol { index, value: v, q });
            }
        }
        validate_finite_f32(standard_normal)?;
        for (sym_idx, &sym) in labels.iter().enumerate() {
            let target = sym.to_index() as usize;
            let base = sym_idx * self.order;
            for r in 0..self.order {
                let s = if r == target { 1.0_f32 } else { 0.0_f32 };
                let y = if self.sigma == 0.0 {
                    s
                } else {
                    s + self.sigma * standard_normal[base + r]
                };
                if !y.is_finite() {
                    return Err(ChannelError::SampleOverflow { index: base + r });
                }
                received[base + r] = y;
            }
        }
        Ok(())
    }
}

fn gray_pam_level_i64(label: usize, bits: u32) -> i64 {
    let mut t = if ((label >> (bits - 1)) & 1) != 0 {
        -1_i64
    } else {
        1_i64
    };
    let mut j = bits - 1;
    while j > 0 {
        j -= 1;
        let sign = if ((label >> j) & 1) != 0 {
            -1_i64
        } else {
            1_i64
        };
        let shift = bits - 1 - j;
        t = sign * ((1_i64 << shift) - t);
    }
    t
}

fn validate_finite_f32(values: &[f32]) -> Result<(), ChannelError> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(ChannelError::NonFiniteSample {
                index,
                value: f64::from(v),
            });
        }
    }
    Ok(())
}

fn validate_finite_complex_f32(values: &[[f32; 2]]) -> Result<(), ChannelError> {
    for (index, &[re, im]) in values.iter().enumerate() {
        if !re.is_finite() {
            return Err(ChannelError::NonFiniteSample {
                index,
                value: f64::from(re),
            });
        }
        if !im.is_finite() {
            return Err(ChannelError::NonFiniteSample {
                index,
                value: f64::from(im),
            });
        }
    }
    Ok(())
}

/// Real-valued vector AWGN generator (`y[i] = x[i] + sigma * z[i]` in `f64`).
#[derive(Clone, Debug)]
pub struct RealAwgn {
    sigma: f64,
    rng: SimRng,
}

impl RealAwgn {
    /// Construct from explicit `f64` per-dimension standard deviation `sigma >= 0.0`.
    pub fn new(key: StreamKey, sigma: f64) -> Result<Self, ConfigError> {
        let sigma = validate_real_sigma(sigma)?;
        Ok(Self {
            sigma,
            rng: key.rng(Domain::Gaussian),
        })
    }

    /// Construct from per-dimension `signal_power >= 0.0` and positive linear `snr_linear`.
    pub fn from_snr_linear(
        key: StreamKey,
        signal_power: f64,
        snr_linear: f64,
    ) -> Result<Self, ConfigError> {
        let sigma = crate::snr::sigma_from_snr_linear(signal_power, snr_linear)?;
        Self::new(key, sigma)
    }

    /// Configured `f64` per-dimension standard deviation.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Generate `y[i] = input[i] + sigma * N(0, 1)` into `received`.
    ///
    /// Validates all `input` entries are finite before consuming randomness.
    ///
    /// # Panics
    /// Panics if `received.len() != input.len()`.
    #[track_caller]
    pub fn apply_into(&mut self, input: &[f64], received: &mut [f64]) -> Result<(), ChannelError> {
        check_len(
            "RealAwgn::apply_into",
            "received",
            received.len(),
            input.len(),
        );
        validate_finite_f64(input)?;
        if self.sigma == 0.0 {
            received.copy_from_slice(input);
            return Ok(());
        }
        for (index, (&x, dst)) in input.iter().zip(received.iter_mut()).enumerate() {
            let z = self.rng.standard_normal_f64();
            let y = x + self.sigma * z;
            if !y.is_finite() {
                return Err(ChannelError::SampleOverflow { index });
            }
            *dst = y;
        }
        Ok(())
    }

    /// Add `sigma * N(0, 1)` in place across `samples`.
    ///
    /// Validates all entries are finite before advancing RNG or mutating `samples`.
    pub fn apply_in_place(&mut self, samples: &mut [f64]) -> Result<(), ChannelError> {
        validate_finite_f64(samples)?;
        if self.sigma == 0.0 {
            return Ok(());
        }
        for (index, slot) in samples.iter_mut().enumerate() {
            let z = self.rng.standard_normal_f64();
            let y = *slot + self.sigma * z;
            if !y.is_finite() {
                return Err(ChannelError::SampleOverflow { index });
            }
            *slot = y;
        }
        Ok(())
    }

    /// Convenience allocating wrapper around [`apply_into`](RealAwgn::apply_into).
    pub fn apply(&mut self, input: &[f64]) -> Result<Vec<f64>, ChannelError> {
        validate_finite_f64(input)?;
        let mut out = vec![0.0_f64; input.len()];
        self.apply_into(input, &mut out)?;
        Ok(out)
    }

    /// Deterministically add `sigma * standard_normal[i]` to `input[i]` into `received`.
    ///
    /// # Panics
    /// Panics if `standard_normal.len() != input.len()` or `received.len() != input.len()`.
    #[track_caller]
    pub fn with_noise_into(
        &self,
        input: &[f64],
        standard_normal: &[f64],
        received: &mut [f64],
    ) -> Result<(), ChannelError> {
        real_awgn_validated_into(input, standard_normal, self.sigma, received)
    }
}

/// Deterministic corpus BI-AWGN transform (`s_i + sigma * standard_normal[i]`).
///
/// Matches [`BiAwgn::apply_into`] arithmetic without constructing an RNG.
///
/// # Panics
/// Panics if `standard_normal.len() != bits.n_bits()`, `received.len() != bits.n_bits()`,
/// or packed capacity mismatches.
#[track_caller]
pub fn bpsk_with_noise_into(
    bits: Bits<'_>,
    standard_normal: &[f32],
    sigma: f32,
    received: &mut [f32],
) -> Result<(), Error> {
    let (sigma, _) = validate_biawgn_sigma(sigma)?;
    Ok(bpsk_validated_into(bits, standard_normal, sigma, received)?)
}

/// Deterministic corpus real-vector AWGN transform (`input[i] + sigma * standard_normal[i]`).
///
/// Matches [`RealAwgn::apply_into`] arithmetic without constructing an RNG.
///
/// # Panics
/// Panics if `standard_normal.len() != input.len()` or `received.len() != input.len()`.
#[track_caller]
pub fn add_scaled_noise_into(
    input: &[f64],
    standard_normal: &[f64],
    sigma: f64,
    received: &mut [f64],
) -> Result<(), Error> {
    let sigma = validate_real_sigma(sigma)?;
    Ok(real_awgn_validated_into(
        input,
        standard_normal,
        sigma,
        received,
    )?)
}

fn validate_biawgn_sigma(sigma: f32) -> Result<(f32, f32), ConfigError> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(ConfigError::InvalidParameter {
            parameter: "sigma",
            value: f64::from(sigma),
        });
    }
    let sigma = if sigma == 0.0 { 0.0 } else { sigma };
    let variance = sigma * sigma;
    if sigma > 0.0 && !(variance.is_finite() && variance > 0.0) {
        return Err(ConfigError::UnrepresentableScale {
            parameter: "noise_variance",
        });
    }
    Ok((sigma, variance))
}

fn validate_real_sigma(sigma: f64) -> Result<f64, ConfigError> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(ConfigError::InvalidParameter {
            parameter: "sigma",
            value: sigma,
        });
    }
    Ok(if sigma == 0.0 { 0.0 } else { sigma })
}

fn validate_finite_f64(values: &[f64]) -> Result<(), ChannelError> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(ChannelError::NonFiniteSample { index, value: v });
        }
    }
    Ok(())
}

#[track_caller]
fn bpsk_validated_into(
    bits: Bits<'_>,
    standard_normal: &[f32],
    sigma: f32,
    received: &mut [f32],
) -> Result<(), ChannelError> {
    bits.validate()?;
    let n = bits.n_bits();
    check_len(
        "bpsk_with_noise_into",
        "standard_normal",
        standard_normal.len(),
        n,
    );
    check_len("bpsk_with_noise_into", "received", received.len(), n);
    for (index, &z) in standard_normal.iter().enumerate() {
        if !z.is_finite() {
            return Err(ChannelError::NonFiniteSample {
                index,
                value: f64::from(z),
            });
        }
    }
    for (i, (&z, dst)) in standard_normal.iter().zip(received.iter_mut()).enumerate() {
        let s = if bits.get_logical(i) {
            -1.0_f32
        } else {
            1.0_f32
        };
        let y = if sigma == 0.0 { s } else { s + sigma * z };
        if !y.is_finite() {
            return Err(ChannelError::SampleOverflow { index: i });
        }
        *dst = y;
    }
    Ok(())
}

#[track_caller]
fn real_awgn_validated_into(
    input: &[f64],
    standard_normal: &[f64],
    sigma: f64,
    received: &mut [f64],
) -> Result<(), ChannelError> {
    let n = input.len();
    check_len(
        "add_scaled_noise_into",
        "standard_normal",
        standard_normal.len(),
        n,
    );
    check_len("add_scaled_noise_into", "received", received.len(), n);
    validate_finite_f64(input)?;
    validate_finite_f64(standard_normal)?;
    if sigma == 0.0 {
        received.copy_from_slice(input);
        return Ok(());
    }
    for (index, ((&x, &z), dst)) in input
        .iter()
        .zip(standard_normal.iter())
        .zip(received.iter_mut())
        .enumerate()
    {
        let y = x + sigma * z;
        if !y.is_finite() {
            return Err(ChannelError::SampleOverflow { index });
        }
        *dst = y;
    }
    Ok(())
}
