//! Deterministic seeded noisy channel simulator for codec verification and testing.
//!
//! `wchannel` provides three decoupled simulation surfaces built over one
//! frozen V1 ChaCha12 seed-addressing and sampling specification:
//!
//! - **Discrete channels** ([`binary`], [`symbol`], [`pattern`]): memoryless
//!   BSC/BEC, Gilbert–Elliott, Fritchman, and arbitrary finite-state Markov bit
//!   channels (packed LSB-first, packed MSB-first, or unpacked `0 | 1`),
//!   exact-weight / sparse / subset-restricted support samplers, lazy combination
//!   stepping, prescribed coordinate appliers, unsigned `q`-ary substitution/erasure
//!   channels up to `u128`, and explicit erased-slot fill policies.
//! - **Packet delivery channels** ([`packet`]): payload-independent drop,
//!   calibrated correlated drop, two-state packet Gilbert–Elliott, network-copy
//!   vs physical-retransmission duplication, delay jitter, chronological causal
//!   queuing ([`packet::DeliveryQueue`]), and prescribed copy-plan replay.
//! - **Continuous observations** ([`observation`], [`snr`]): `f32` BI-AWGN (with
//!   optional real fading), `f64` real-vector AWGN, complex baseband AWGN,
//!   decoupled Rayleigh/Rician block fading with exact orthogonal MMSE CSI error,
//!   `q`-ary orthogonal AWGN, unit-energy PAM/PSK/3GPP QAM reference constellations
//!   and modulators, standardized Gaussian common-random-number streams, rate/efficiency
//!   SNR helpers, and high-accuracy analytical BER/SER references.
//!
//! The crate root retains [`Channel`] as a convenience composition of a
//! byte-oriented [`binary::BitChannel`] with [`packet::DeliveryParams`].
//! Event collection defaults to `false` and duplication defaults to identical
//! [`packet::DuplicationMode::NetworkCopy`] clones.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod binary;
pub mod error;
pub mod observation;
pub mod packet;
pub mod pattern;
pub mod rng;
pub mod snr;
pub mod symbol;

mod channel;
mod output;
mod sampler;
mod solver;

pub use channel::{Channel, ChannelBuilder, ErasureHandling, InitialState};
pub use output::{ChannelOutput, DelayStats, Delivered, Event, RunStats, Stats};
