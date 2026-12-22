# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-12-22

### Added
- **Constellations & modulation (`wchannel::observation`):** Zero-allocation unit-energy reference constellation table builders (`Labeling::{Natural, Gray}`, `pam_into`, `psk_into`, 3GPP TS 38.211 §5.1 nested-Gray `qam_into`) and stateless label/bit modulators (`modulate_into`, `modulate_bits_into`) over primitive `[f32; 2]` IQ tables.
- **Complex AWGN, fading & per-block MMSE CSI (`wchannel::observation`, `wchannel::rng`, `wchannel::error`):** Added `ComplexAwgn` (`apply_into`, `apply_faded_into`, `with_noise_into`), faded `BiAwgn::{apply_faded_into, with_faded_noise_into}`, decoupled `FlatFading` (`FadingLaw::{Rayleigh, Rician}`, `Coherence::Block`, `with_csi_error` with `ConfigError::ActiveBlockReconfiguration`, `fill_into`, `fill_with_estimates_into`, `fill_amplitudes_into`), and `OrthogonalAwgn` for permutation-symmetric `q`-ary soft channels, appending `Domain::Fading` (`13`) and `Domain::CsiNoise` (`14`) while preserving frozen V1 streams `0..=12`.
- **Higher-order SNR & SER helpers (`wchannel::snr`):** Added `es_n0_db_from_eb_n0_db`, `sigma_from_es_n0_db`, `variance_from_es_n0_db`, `sigma_from_eb_n0_db_with_efficiency`, `variance_from_eb_n0_db_with_efficiency`, `pam_ser_awgn`, and `qam_ser_awgn`.
- **Deterministic supports, prescribed effects & erased-slot fill (`wchannel::pattern`, `wchannel::binary`, `wchannel::symbol`, `wchannel::rng`):**
  - Added `PatternSampler::{error_erasure_support_into, support_in_subset_into, sparse_support_into, sparse_support}`, `mask_to_support_into`, `first_combination`, and `next_combination`, and documented/pinned the single-selection nested-prefix invariant on partial Fisher–Yates.
  - Added prescribed coordinate appliers `binary::{flip_at_in_place, erase_at_into}` and `SymbolChannel::{substitute_at_in_place, set_at_in_place, fill_erased_in_place, fill_erased_at_in_place}` with `ErasedFill::{Keep, Fixed, Distinct}`.
  - Appended `Domain::ErasureFill` (`15`) and `Domain::Source` (`16`, dev/benchmark payloads only) plus deterministic little-endian `SimRng::fill_bytes`.
- **Causal queue cloning & prescribed packet replay (`wchannel::packet`, `wchannel::error`):** Added bound-free `impl<T> Clone for DeliveryQueue<T>`, `CopyPlan::{delivered, dropped}`, `DeliveryQueue::submit_plan` (bypassing stochastic link evolution), and `ChannelError::InvalidPlan`.
- **Tooling:** Added standalone `justfile` covering `doctor`, `test`, `validate`, and `bench`.

## [0.2.0] - 2026-12-15

### Changed
- **Breaking:** **Canonical module reorganization:** Removed duplicate root re-exports and consolidated public APIs into eight canonical modules (`binary`, `error`, `observation`, `packet`, `pattern`, `rng`, `snr`, `symbol`) plus composed `Channel`, `ChannelBuilder`, `ErasureHandling`, `InitialState`, and output types at the crate root.
- **Breaking:** **Composed defaults & signatures:** `Channel::transmit*` returns `Result<ChannelOutput, ChannelError>` with full transaction rollback; `ChannelBuilder::collect_events` defaults to `false`; `DeliveryParams` uses `LossModel` and `DuplicationMode::NetworkCopy` (cloning corrupted payloads identically rather than corrupting duplicates independently); `Event` variants carry `copy_no` and include `ErasureDropped`; `GEParams::analyze()` returns `Result<GEAnalysis, ConfigError>`.
- **Breaking:** **Error taxonomy:** Replaced string-allocating `ConfigError` variants with non-allocating `Copy` error enums (`ConfigError`, `ChannelError`, `Error`).
- **Breaking:** **Removed `rand_distr`:** Replaced external distribution samplers with frozen V1 Box–Muller Gaussian, overflow-guarded Pareto, Lemire bounded `u64`/`u128`, and exact binary-expansion Bernoulli samplers over `rand_chacha::ChaCha12Rng`.

### Added
- **RNG & CRN (`wchannel::rng`):** `Seed`, `StreamKey`, `FrameAddress`, `SamplerVersion::V1`, `Domain`, `SimRng`, frame-addressed common-random-number streams, and standardized Gaussian buffer fills.
- **Discrete binary & patterns (`wchannel::binary`, `wchannel::pattern`):** `Bits`/`BitsMut` (`Unpacked`, `Packed` `LsbFirst`/`MsbFirst`), partition-invariant fast `Bsc`/`Bec`/`BitLink`, `InitialState::AbsorptionWeighted`, `PatternSampler`, and `gap_survival_into`.
- **Finite-alphabet symbols (`wchannel::symbol`):** Full-width `Symbol` (`u8`–`u128`) `SymbolChannel` supporting QSC, QEC, exact mixed categorical draws, fixed-weight errors/erasures, and contiguous/column bursts.
- **Packet & causal delivery (`wchannel::packet`):** Calibrated `LossModel::from_stationary_loss`, two-state `PacketGeParams`, zero-allocation `PacketLink::sample_into`, and chronological two-heap `DeliveryQueue<T>`.
- **Observations & accurate SNR (`wchannel::observation`, `wchannel::snr`):** `BiAwgn` (`f32`), `RealAwgn` (`f64`), deterministic corpus transforms, rate/power SNR helpers, Cody rational `CALERF` `bpsk_ber_awgn`, and dual-branch overflow-safe `bpsk_ber_rayleigh`.
- **Benchmarks (`benches/throughput.rs`, `BENCHMARKS.md`):** Reproducible zero-dependency steady-state throughput benchmark harness and native single-core baseline measurements across binary, symbol, continuous Gaussian, and packet layers.

### Fixed
- Fixed iterative Tarjan low-link propagation and sorted minimum-index closed-class selection in Markov stationary initialization, adding row-scaled LU conditioning and residual verification.
- Fixed `GEParams::from_stats_fixed_pi` memoryless-limit occupancy preservation, zero-BER feasibility checks, and rare-state scaling tolerances.
- Replaced the tautological `fit_fritchman1` gap-mean rejection with a single-pass `u64` moment estimator plus independent `gap_survival_into` diagnostics.
- Fixed `bpsk_ber_rayleigh` `NaN` at large/infinite SNR, `arrival`/`delay_sum` overflow, and aligned `out_of_order_pairs` / `max_displacement` copy ordering.
- Tracked `Cargo.lock` so clean `--locked` CI checkouts succeed and standardized `LICENSE` (MIT).

## [0.1.0] - 2026-09-26

Initial release: deterministic seeded bursty bit-erasure + packet-delivery channel simulator (memoryless / Gilbert-Elliott / Fritchman bit layer, drop-dup-delay delivery layer, SNR front end, trace fitting).
