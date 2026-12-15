# AGENTS.md — `wchannel`

Standalone verification and channel-simulation testing tool for `etale` codecs.

## Role, Exceptions & Dependencies

- **Standalone testing apparatus:** `wchannel` is verification tooling (for `[dev-dependencies]`), not a runtime `etale` product library and not listed in root `ARCHITECTURE.md`'s layer graph.
- **`U5` tooling exception:** Retains `rand = { version = "0.9", default-features = false }` and `rand_chacha = "0.9"` at runtime for raw ChaCha12 words; `rand_distr` is removed.
- **`std`-only, zero `etale` deps:** Uses `std`, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, Edition 2024, MSRV `1.85`. Keep zero dependencies on `fgf`, `softmetric`, or any other `etale` crate. `softmetric` retains ownership of LLR/log-likelihood conversion.

## Closed Public Module Set (`A1`)

One canonical export path per item; no duplicate root re-exports:

| Path | Owned Surface |
| --- | --- |
| `wchannel` (root) | `Channel`, `ChannelBuilder`, `ErasureHandling`, `InitialState`, `ChannelOutput`, `Delivered`, `Event`, `Stats`, `RunStats`, `DelayStats` |
| `wchannel::error` | `Error`, `ConfigError`, `ChannelError`, `Model`, `FitReason`, `SolveKind`, `NumericFailure` |
| `wchannel::rng` | `Seed`, `StreamKey`, `FrameAddress`, `SamplerVersion`, `Domain`, `SimRng` |
| `wchannel::binary` | `BitOrder`, `Layout`, `Bits`, `BitsMut`, `Bsc`, `Bec`, `BitChannel`, `BitLink`, `StateLaw`, `ErasureUnit`, `BitCounts`, `GEParams`, `GETarget`, `GEAnalysis`, `GapSurvival`, `fritchman`, `fit_fritchman1`, `gap_survival_into` |
| `wchannel::symbol` | Sealed `Symbol` (`u8`–`u128`), `SymbolChannel`, `SymbolCounts`, `Groups`, `GroupSelection`, `GroupEffect` |
| `wchannel::pattern` | `PatternSampler` |
| `wchannel::packet` | `MAX_EXTRA_COPIES`, `DuplicationMode`, `JitterDist`, `PacketGeParams`, `PacketGeTransitions`, `LossModel`, `DeliveryParams`, `PacketLink`, `CopyPlan`, `PacketCounts`, `DeliveryQueue`, `Arrival` |
| `wchannel::observation` | `BiAwgn`, `RealAwgn`, `bpsk_with_noise_into`, `add_scaled_noise_into` |
| `wchannel::snr` | `sigma_from_eb_n0_db`, `variance_from_eb_n0_db`, `sigma_from_snr_linear`, `bpsk_ber_awgn`, `bpsk_ber_rayleigh` |

## Error & Replay Rules (`A3`, `A4`)

- **Precondition panics (`#[track_caller]`):** Mismatched slice lengths, packed byte lengths `!= n_bits.div_ceil(8)`, invalid group geometry, `weight > population`, `errors + erasures > len`, `copies.len() < 1 + dup_max_extra`.
- **Classified `Result` errors:** `ConfigError` (invalid probabilities/scales, infeasible models, `Numerical` solver checks) and `ChannelError` (unpacked bit `> 1`, symbol `>= q`, width mismatch, nonfinite samples, overflow, late queue submissions/closed queue).
- **V1 replay guarantee:** Freeze raw ChaCha12 streams, key derivation, exact binary-expansion Bernoulli, fixed-block sparse skip, dense 64-lane mask, Lemire `u64`/`u128`, and partial Fisher–Yates. Always track `Cargo.lock` in git.
- **Validation commands (run on remote compute node per `U1`):**
  - `cargo fmt --all -- --check`
  - `cargo clippy --locked --all-targets -- -D warnings`
  - `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps`
  - `cargo test --locked` and `cargo test --locked --release`
  - `cargo llvm-cov --locked --lib --tests --fail-under-lines 95`
