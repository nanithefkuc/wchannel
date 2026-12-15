# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
