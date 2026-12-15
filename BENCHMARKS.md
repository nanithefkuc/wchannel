# Benchmarks

## How to Read These Results
- Host order in paired cells: `Intel Core i7-12700K / Intel Core i5-1135G7` (`-` means not applicable or unmeasured).
- Direction: higher `GiB/s`, `Gbit/s`, `Msym/s`, `Msamps/s`, and `Mpkts/s` are better; lower `ns/op` is better.
- Cells report medians across 9 rounds; per-round min/max ranges and spreads live in [benchmarks/sessions.json](benchmarks/sessions.json).
- Bulk `GiB/s` uses binary gigabytes (`1,073,741,824 B`). Mask-only, unpacked `0 | 1`, and packet metadata operations without contiguous byte buffers omit `GiB/s` (`-`).

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | `v3GfniCrypto` | Scalar / ChaCha12 upstream SIMD | Linux 7.2.6-1-cachyos x86_64 | `rustc 1.100.1` | `1664354` |
| Intel Core i5-1135G7 | `v4x` | Scalar / ChaCha12 upstream SIMD | Linux 7.2.7-arch1-1 x86_64 | `rustc 1.100.1` | `1664354` |

## Competitors
No direct non-copyleft Rust competitor found covering deterministic CRN-seeded discrete bit/symbol, Gilbert–Elliott Markov, causal packet queue, and continuous AWGN channel simulation in one harness.

## Discrete Binary Channels (`wchannel::binary`, `wchannel::pattern`)
| Operation | Shape | Parameters | Logical (`Gbit/s`) | Throughput (`GiB/s`) | Latency (`ns/op`) |
| --- | --- | --- | ---: | ---: | ---: |
| `Bsc::apply_in_place` | Packed LSB, 64 KiB (524,288 b) | `p = 1e-4` | 209.82 / 130.57 | 24.43 / 15.20 | 2,499 / 4,015 |
| `Bsc::apply_in_place` | Packed LSB, 64 KiB (524,288 b) | `p = 1e-3` | 20.41 / 12.43 | 2.38 / 1.45 | 25,684 / 42,175 |
| `Bsc::apply_in_place` | Packed LSB, 64 KiB (524,288 b) | `p = 1e-2` | 2.16 / 1.31 | 0.251 / 0.153 | 242,929 / 399,158 |
| `Bsc::apply_in_place` | Packed LSB, 64 KiB (524,288 b) | `p = 0.10` | 1.86 / 1.13 | 0.216 / 0.132 | 282,402 / 462,471 |
| `Bsc::apply_in_place` | Packed LSB, 64 KiB (524,288 b) | `p = 0.50` | 9.11 / 4.65 | 1.06 / 0.541 | 57,531 / 112,814 |
| `Bsc::apply_in_place` | Unpacked `0 \| 1`, 8,192 b | `p = 0.10` | 1.15 / 0.709 | - | 7,134 / 11,561 |
| `Bec::mask_into` | Bool slice, 524,288 b | `e = 1e-3` (sparse) | 16.34 / 10.20 | - | 32,095 / 51,418 |
| `Bec::mask_into` | Bool slice, 524,288 b | `e = 0.10` (dense) | 1.27 / 0.750 | - | 411,663 / 698,866 |
| `PatternSampler::flip_bits_in_place` | Packed LSB, 8,192 b | `t = 16` | 8.04 / 5.46 | - | 1,019 / 1,501 |
| `BitLink::apply_in_place` | Packed MSB, 8,192 b | GE (`ber = 0.01`, `ber_bad = 0.9`, burst `4`), byte erase | 0.123 / 0.0653 | 0.0143 / 0.00760 | 66,576 / 125,450 |

## Finite-Alphabet Symbol Channels (`wchannel::symbol`)
| Operation | Shape | Parameters | Rate (`Msym/s`) | Throughput (`GiB/s`) | Latency (`ns/op`) |
| --- | --- | --- | ---: | ---: | ---: |
| `SymbolChannel::qsc` | `u8`, 65,536 syms | `q = 256`, `p = 0.05` | 124.89 / 67.10 | 0.116 / 0.0625 | 524,749 / 976,679 |
| `SymbolChannel::qsc` | `u16`, 65,536 syms | `q = 65536`, `p = 0.05` | 125.91 / 66.70 | 0.235 / 0.124 | 520,517 / 982,522 |
| `SymbolChannel::qsc` | `u128`, 4,096 syms | `q = 2^100`, `p = 0.05` | 120.67 / 63.16 | 1.80 / 0.941 | 33,944 / 64,851 |
| `SymbolChannel::fixed_weight_in_place` | `u8`, 255 syms (RS block) | `q = 256`, `t = 16`, `0` erasures | 984.98 / 545.82 | - | 259 / 467 |

## Continuous AWGN Channels (`wchannel::observation`)
| Operation | Shape | Parameters | Rate (`Msamps/s`) | Throughput (`GiB/s`) | Latency (`ns/op`) |
| --- | --- | --- | ---: | ---: | ---: |
| `BiAwgn::apply_into` | `f32`, Packed LSB 8,192 b (32 KiB out) | On-the-fly Box–Muller | 65.25 / 40.40 | 0.243 / 0.151 | 125,543 / 202,772 |
| `BiAwgn::with_noise_into` | `f32`, Packed LSB 8,192 b (32 KiB out) | CRN standardized noise reuse | 831.15 / 470.59 | 3.10 / 1.75 | 9,856 / 17,408 |
| `RealAwgn::apply_into` | `f64`, 4,096 dims (32 KiB out) | On-the-fly Box–Muller | 64.78 / 40.13 | 0.483 / 0.299 | 63,226 / 102,065 |
| `RealAwgn::with_noise_into` | `f64`, 4,096 dims (32 KiB out) | CRN standardized noise reuse | 742.42 / 401.52 | 5.53 / 2.99 | 5,517 / 10,201 |

## Packet Links & Causal Queue (`wchannel::packet`)
| Operation | Shape | Parameters | Rate (`Mpkts/s`) | Latency (`ns/op`) |
| --- | --- | --- | ---: | ---: |
| `PacketLink::sample_into` | 1 packet (`CopyPlan` slice len 1) | Packet GE + uniform jitter | 17.78 / 9.17 | 56.3 / 109 |
| `DeliveryQueue` (`submit` + `release_through`) | 1,000 packets per batch | Independent 5% loss + uniform jitter | 8.62 / 4.99 | 116,020 / 200,348 |

## Composed Channel (`wchannel`)
| Operation | Shape | Parameters | Logical (`Gbit/s`) | Throughput (`GiB/s`) | Latency (`ns/op`) |
| --- | --- | --- | ---: | ---: | ---: |
| `Channel::transmit` | 256 x 1 KiB payloads (2,097,152 b) | Sparse `ber = 1e-3`, 5% loss, events off | 9.98 / 6.01 | 1.16 / 0.700 | 210,166 / 348,694 |

## Unstable Cells
None (maximum cross-round spread `(max - min) / median` was `1.31%` on Intel Core i7-12700K and `3.93%` on Intel Core i5-1135G7).

## Caveats & Measurement Details
- Measured via [benches/throughput.rs](benches/throughput.rs) built with `cargo bench --locked --bench throughput --no-run` (`bench` profile, single thread).
- Each workload ran 8 warmup calls, adaptive iteration calibration targeting 40 ms per round, and 9 timed rounds under exclusive target CPU lock, ASLR disabled (`setarch x86_64 -R`), and core pinning (`ETALE_CORE=8` on Intel Core i7-12700K, `ETALE_CORE=3` on Intel Core i5-1135G7).
- Raw machine-readable session records live in [benchmarks/sessions.json](benchmarks/sessions.json).
