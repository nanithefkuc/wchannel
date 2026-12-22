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
| `wchannel::binary` | `BitOrder`, `Layout`, `Bits`, `BitsMut`, `flip_at_in_place`, `erase_at_into`, `Bsc`, `Bec`, `BitChannel`, `BitLink`, `StateLaw`, `ErasureUnit`, `BitCounts`, `GEParams`, `GETarget`, `GEAnalysis`, `GapSurvival`, `fritchman`, `fit_fritchman1`, `gap_survival_into` |
| `wchannel::symbol` | Sealed `Symbol` (`u8`–`u128`), `ErasedFill`, `SymbolChannel`, `SymbolCounts`, `Groups`, `GroupSelection`, `GroupEffect` |
| `wchannel::pattern` | `PatternSampler`, `mask_to_support_into`, `first_combination`, `next_combination` |
| `wchannel::packet` | `MAX_EXTRA_COPIES`, `DuplicationMode`, `JitterDist`, `PacketGeParams`, `PacketGeTransitions`, `LossModel`, `DeliveryParams`, `PacketLink`, `CopyPlan`, `PacketCounts`, `DeliveryQueue`, `Arrival` |
| `wchannel::observation` | `BiAwgn`, `RealAwgn`, `ComplexAwgn`, `FlatFading`, `FadingLaw`, `Coherence`, `OrthogonalAwgn`, `Labeling`, `pam_into`, `psk_into`, `qam_into`, `modulate_into`, `modulate_bits_into`, `bpsk_with_noise_into`, `add_scaled_noise_into` |
| `wchannel::snr` | `sigma_from_eb_n0_db`, `variance_from_eb_n0_db`, `es_n0_db_from_eb_n0_db`, `sigma_from_es_n0_db`, `variance_from_es_n0_db`, `sigma_from_eb_n0_db_with_efficiency`, `variance_from_eb_n0_db_with_efficiency`, `sigma_from_snr_linear`, `bpsk_ber_awgn`, `bpsk_ber_rayleigh`, `pam_ser_awgn`, `qam_ser_awgn` |

## Error, Allocation (`A3`, `A4`) & V1 Replay Contracts

- **Precondition panics (`A3`, `#[track_caller]`):** Mismatched slice lengths, packed byte lengths `!= n_bits.div_ceil(8)`, invalid group geometry, `weight > population`, `errors + erasures > len`, out-of-range or duplicate support coordinates, invalid combination indices, `copies.len() < 1 + dup_max_extra`.
- **Classified `Result` errors (`A3`):** `ConfigError` (invalid probabilities/scales, infeasible models, `Numerical` solver checks, `ActiveBlockReconfiguration`) and `ChannelError` (unpacked bit `> 1`, symbol `>= q`, width mismatch, nonfinite samples, overflow, late queue submissions/closed queue, `InvalidPlan`).
- **Zero-allocation steady state (`A4`):** Every promised steady-state `_into` / `_in_place` / combinadic stepper path is proven zero-allocation under the counting `GlobalAlloc` in `tests/zero_alloc.rs`.
- **V1 replay freeze (crate-local):** Freeze raw ChaCha12 streams, key derivation, `Domain` IDs (`0..=16`, with `Source` strictly for dev/benchmark payloads — never runtime `X7` wire PRNGs), `SimRng::fill_bytes` LE `next_u64` chunking, exact binary-expansion Bernoulli, fixed-block sparse skip, dense 64-lane mask, Lemire `u64`/`u128`, partial Fisher–Yates (including single-selection nested prefixes), and sparse Floyd+shuffle selection. Always track `Cargo.lock` in git.
- **Validation commands (run on remote compute node per `U1`):** `just validate` (`lint`, `deps`, `doc`, `test`, `test-release`, `coverage >= 95%`), plus `just validate package`.
