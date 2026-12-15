//! Continuous and soft-decision channel observation generators (`BiAwgn`, `RealAwgn`).
//!
//! Produces raw noisy floating-point observations (`f32` BI-AWGN and `f64` additive
//! real-vector AWGN) while keeping deterministic LLR / likelihood conversion in `softmetric`.

use crate::binary::Bits;
use crate::error::{ChannelError, ConfigError, Error, check_len};
use crate::rng::{Domain, SimRng, StreamKey};
use crate::snr::sigma_from_eb_n0_db;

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
