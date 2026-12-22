//! Deterministic seed hierarchy, frame addressing, and frozen V1 primitive samplers.
//!
//! All streams derive deterministically from a 64-bit [`Seed`] via SplitMix64
//! and nested `ChaCha12Rng` stream keys (`SamplerVersion::V1`), without relying
//! on `rand::SeedableRng::seed_from_u64` or external distribution crates.
//!
//! In `0.2.0`, passing a [`StreamKey`] to any channel constructor implicitly
//! selects [`SamplerVersion::V1`] for all primitive and discrete realizations.

use core::f64::consts::TAU;
use core::num::{NonZeroU64, NonZeroU128};

use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;

use crate::error::ConfigError;
use crate::sampler::ExactProb;

/// Master 64-bit simulation seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Seed(u64);

impl Seed {
    /// Wrap a 64-bit master seed.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Raw 64-bit seed value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Derive a persistent-link key (stateful evolution across calls).
    #[must_use]
    pub const fn stream(self, link: u64) -> StreamKey {
        StreamKey {
            seed: self,
            link,
            frame: None,
        }
    }

    /// Derive a frame-addressed common-random-number key.
    #[must_use]
    pub const fn frame(self, address: FrameAddress) -> StreamKey {
        StreamKey {
            seed: self,
            link: address.link,
            frame: Some(address.frame),
        }
    }
}

/// Independent `(link, frame)` coordinate for common-random-number sweeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameAddress {
    /// Logical link identifier.
    pub link: u64,
    /// Logical frame index.
    pub frame: u64,
}

/// Logical stream key selecting either a persistent link or a specific frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StreamKey {
    seed: Seed,
    link: u64,
    frame: Option<u64>,
}

impl StreamKey {
    /// Return a frame-addressed key sharing this key's master seed and link ID.
    #[must_use]
    pub const fn at_frame(self, frame: u64) -> Self {
        Self {
            seed: self.seed,
            link: self.link,
            frame: Some(frame),
        }
    }

    /// Instantiate an independent [`SimRng`] for `domain` under V1.
    #[must_use]
    pub fn rng(self, domain: Domain) -> SimRng {
        self.rng_versioned(domain, SamplerVersion::V1)
    }

    /// Instantiate an independent [`SimRng`] for `domain` under `version`.
    #[must_use]
    pub fn rng_versioned(self, domain: Domain, version: SamplerVersion) -> SimRng {
        match version {
            SamplerVersion::V1 => SimRng::from_raw(derive_domain_chacha12_v1(self, domain)),
        }
    }
}

/// Version identifier for the frozen stream-derivation and sampling specification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerVersion {
    /// Initial frozen V1 stream derivation and discrete/Box–Muller samplers.
    V1,
}

/// Domain separation identifiers ensuring independent substreams per channel aspect.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    /// Bit-layer Markov initial state draw.
    BitInitial,
    /// Bit-layer Markov transition draws.
    BitTransition,
    /// Bit-layer flip realization.
    BitFlip,
    /// Bit-layer erasure realization.
    BitErase,
    /// Symbol-layer outcome (erasure/substitution) draws.
    SymbolOutcome,
    /// Symbol-layer alternative replacement index draws.
    SymbolReplacement,
    /// Exact-weight or grouped support sampling.
    PatternSupport,
    /// Packet-layer Markov initial state draw.
    PacketInitial,
    /// Packet-layer Markov transition draws.
    PacketTransition,
    /// Packet drop / admission decisions.
    PacketLoss,
    /// Packet extra-copy / duplication count draws.
    PacketDuplication,
    /// Packet delivery delay jitter draws.
    PacketDelay,
    /// Standardized Gaussian noise draws (real, binary, complex, and orthogonal AWGN).
    Gaussian,
    /// Complex Gaussian fading innovations (Rayleigh and Rician).
    Fading,
    /// Independent per-block CSI estimation error innovations.
    CsiNoise,
    /// Independent randomized erased-symbol fill draws (`ErasedFill::Distinct`).
    ErasureFill,
    /// Dev and benchmark source-payload generation, independent of all channel domains.
    ///
    /// Strictly for test/benchmark payload data; never use as a runtime wire-normative PRNG.
    Source,
}

impl Domain {
    pub(crate) const fn stream_id(self) -> u64 {
        match self {
            Domain::BitInitial => 0,
            Domain::BitTransition => 1,
            Domain::BitFlip => 2,
            Domain::BitErase => 3,
            Domain::SymbolOutcome => 4,
            Domain::SymbolReplacement => 5,
            Domain::PatternSupport => 6,
            Domain::PacketInitial => 7,
            Domain::PacketTransition => 8,
            Domain::PacketLoss => 9,
            Domain::PacketDuplication => 10,
            Domain::PacketDelay => 11,
            Domain::Gaussian => 12,
            Domain::Fading => 13,
            Domain::CsiNoise => 14,
            Domain::ErasureFill => 15,
            Domain::Source => 16,
        }
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn derive_key_v1(key: [u8; 32], stream: u64) -> [u8; 32] {
    let mut chacha = ChaCha12Rng::from_seed(key);
    chacha.set_stream(stream);
    let mut out = [0u8; 32];
    for chunk in out.chunks_exact_mut(4) {
        chunk.copy_from_slice(&chacha.next_u32().to_le_bytes());
    }
    out
}

fn derive_domain_chacha12_v1(key: StreamKey, domain: Domain) -> ChaCha12Rng {
    let mut sm = key.seed.0;
    let mut master = [0u8; 32];
    for chunk in master.chunks_exact_mut(8) {
        chunk.copy_from_slice(&splitmix64(&mut sm).to_le_bytes());
    }
    let link_key = derive_key_v1(master, key.link);
    let mode_key = derive_key_v1(link_key, u64::from(key.frame.is_some()));
    let leaf_key = match key.frame {
        Some(frame) => derive_key_v1(mode_key, frame),
        None => mode_key,
    };
    let mut chacha = ChaCha12Rng::from_seed(leaf_key);
    chacha.set_stream(domain.stream_id());
    chacha
}

/// Deterministic simulation RNG implementing frozen V1 primitive samplers.
///
/// Cloning a `SimRng` clones both its ChaCha12 state and any cached Box–Muller
/// spare variate so subsequent realizations match identically.
#[derive(Clone, Debug)]
pub struct SimRng {
    core: ChaCha12Rng,
    normal_spare: Option<f64>,
}

impl SimRng {
    fn from_raw(core: ChaCha12Rng) -> Self {
        Self {
            core,
            normal_spare: None,
        }
    }

    /// Generate the next raw 32-bit unsigned word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.core.next_u32()
    }

    /// Generate the next raw 64-bit unsigned word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.core.next_u64()
    }

    /// Fill `dest` with deterministic bytes drawn from little-endian [`next_u64`](SimRng::next_u64) words.
    ///
    /// Consumes exactly `dest.len().div_ceil(8)` 64-bit words, writing little-endian bytes for
    /// each full 8-byte chunk and discarding any unused high bytes of the final partial word.
    pub fn fill_bytes(&mut self, dest: &mut [u8]) {
        let mut chunks = dest.chunks_exact_mut(8);
        for chunk in &mut chunks {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }

    /// Uniform `f32` in `[0, 1)`: `(next_u32() >> 8) * 2^-24`.
    #[inline]
    pub fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0_f32)
    }

    /// Uniform `f64` in `[0, 1)`: `(next_u64() >> 11) * 2^-53`.
    #[inline]
    pub fn uniform_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0_f64)
    }

    /// Strictly open uniform `f32` in `(0, 1)`: `((next_u32() >> 9) + 0.5) * 2^-23`.
    #[inline]
    pub fn open_f32(&mut self) -> f32 {
        ((self.next_u32() >> 9) as f32 + 0.5_f32) * (1.0 / 8_388_608.0_f32)
    }

    /// Strictly open uniform `f64` in `(0, 1)`: `((next_u64() >> 12) + 0.5) * 2^-52`.
    #[inline]
    pub fn open_f64(&mut self) -> f64 {
        ((self.next_u64() >> 12) as f64 + 0.5_f64) * (1.0 / 4_503_599_627_370_496.0_f64)
    }

    /// Unbiased uniform integer in `0..bound.get()` via Lemire multiply-high rejection.
    pub fn below_u64(&mut self, bound: NonZeroU64) -> u64 {
        let n = bound.get();
        if n == 1 {
            return 0;
        }
        let threshold = n.wrapping_neg() % n;
        loop {
            let product = u128::from(self.next_u64()) * u128::from(n);
            if (product as u64) >= threshold {
                return (product >> 64) as u64;
            }
        }
    }

    /// Unbiased uniform integer in `0..bound.get()` through `u128::MAX`.
    ///
    /// Delegates to [`below_u64`](SimRng::below_u64) when `bound <= u64::MAX`,
    /// and consumes low word then high word (`lo`, `hi`) for larger bounds.
    pub fn below_u128(&mut self, bound: NonZeroU128) -> u128 {
        let n = bound.get();
        if let Ok(n64) = u64::try_from(n) {
            return u128::from(self.below_u64(NonZeroU64::new(n64).expect("non-zero")));
        }
        let threshold = n.wrapping_neg() % n;
        loop {
            let lo = self.next_u64();
            let hi = self.next_u64();
            let x = (u128::from(hi) << 64) | u128::from(lo);
            if x >= threshold {
                return x % n;
            }
        }
    }

    /// Exact dyadic Bernoulli trial against the IEEE-754 binary expansion of `p`.
    ///
    /// Rejects nonfinite or out-of-range probabilities before consuming any random words.
    pub fn bernoulli(&mut self, p: f64) -> Result<bool, ConfigError> {
        let prob = ExactProb::new("probability", p)?;
        Ok(prob.sample(self))
    }

    /// Sample one standard normal `f64` (`N(0, 1)`) via Box–Muller V1.
    ///
    /// Uses `normal_spare` first when populated; otherwise draws `open_f64()`
    /// then `uniform_f64()` and caches the second variate.
    pub fn standard_normal_f64(&mut self) -> f64 {
        if let Some(spare) = self.normal_spare.take() {
            return spare;
        }
        let u = self.open_f64();
        let v = self.uniform_f64();
        let r = (-2.0 * u.ln()).sqrt();
        let theta = TAU * v;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.normal_spare = Some(z1);
        z0
    }

    /// Sample one standard normal `f32` by rounding [`standard_normal_f64`](SimRng::standard_normal_f64).
    #[inline]
    pub fn standard_normal_f32(&mut self) -> f32 {
        self.standard_normal_f64() as f32
    }

    /// Fill `out` with standard normal `f32` variates, preserving spare continuity across calls.
    pub fn fill_standard_normal_f32(&mut self, out: &mut [f32]) {
        for slot in out.iter_mut() {
            *slot = self.standard_normal_f32();
        }
    }

    /// Fill `out` with standard normal `f64` variates, preserving spare continuity across calls.
    pub fn fill_standard_normal_f64(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.standard_normal_f64();
        }
    }
}
