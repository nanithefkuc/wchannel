> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# wchannel

Deterministic, seeded noisy channel simulator for error-correcting code verification and repeatable testing.

`wchannel` provides three independent simulation surfaces sharing one frozen V1 ChaCha12 seed hierarchy and versioned sampler specification:

- **Discrete channels (`binary`, `symbol`, `pattern`):** Fast BSC/BEC, Gilbert–Elliott, Fritchman, and arbitrary `N`-state Markov bit channels across `Unpacked` (`0 | 1`), `LsbFirst`, and `MsbFirst` bit layouts with exact bit lengths; exact-weight, sparse large-domain (`O(weight)`), and subset-restricted support samplers; lazy lexicographic combination stepping and mask-to-index conversion; prescribed coordinate bit/symbol appliers; unsigned `q`-ary substitution/erasure/grouped channels up to `u128`; and isolated-domain erased-slot fill policies (`ErasedFill`).
- **Packet delivery (`packet`):** Independent, calibrated correlated (`from_stationary_loss`), and two-state packet Gilbert–Elliott loss models; explicit `NetworkCopy` vs `Retransmit` duplication; uniform/normal/Pareto delay jitter; zero-allocation `PacketLink::sample_into`; and cloneable chronological cross-call `DeliveryQueue<T>` with prescribed `CopyPlan` replay (`submit_plan`).
- **Continuous observations & SNR (`observation`, `snr`):** Reusable `f32` BI-AWGN (with optional real fading), `f64` real-vector AWGN, complex baseband AWGN (`ComplexAwgn`), decoupled Rayleigh/Rician block fading with exact orthogonal MMSE CSI error (`FlatFading`), `q`-ary orthogonal AWGN (`OrthogonalAwgn`), unit-energy PAM/PSK/3GPP TS 38.211 QAM reference constellations and modulators, standardized Gaussian CRN streams (`SimRng::fill_standard_normal_*`), rate/efficiency SNR helpers, Cody rational AWGN BER/SER (`bpsk_ber_awgn`, `pam_ser_awgn`, `qam_ser_awgn`), and dual-branch Rayleigh BER (`bpsk_ber_rayleigh`).

The crate root retains [`Channel`](src/channel.rs) as a convenience composition of a byte-oriented bit channel and packet delivery layer. See [BENCHMARKS.md](BENCHMARKS.md) for measured throughput.

## Examples

### Composed Packet + Bursty Bit-Erasure Channel

```rust
use wchannel::binary::GETarget;
use wchannel::error::Error;
use wchannel::packet::{DeliveryParams, JitterDist, LossModel};
use wchannel::Channel;

fn main() -> Result<(), Error> {
    let payloads = vec![vec![0xAAu8; 64]; 100];
    let mut ch = Channel::builder(0xC0FFEE)
        .try_gilbert_elliott_from_stats(GETarget::new(0.01, 1.8).ber_bad(0.9))?
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.02)?,
            base_delay: 5.0,
            jitter: 8.0,
            dist: JitterDist::Normal,
            dup_prob: 0.05,
            ..Default::default()
        })
        .build()?;

    let out = ch.transmit(&payloads)?;
    assert_eq!(
        out.stats().delivered,
        out.stats().inputs + out.stats().duplicates
            - out.stats().network_dropped
            - out.stats().erasure_dropped
    );
    Ok(())
}
```

### Frame-Addressed BI-AWGN & Real-Vector Common Random Numbers

```rust
use wchannel::binary::Bits;
use wchannel::error::Error;
use wchannel::observation::{BiAwgn, add_scaled_noise_into};
use wchannel::rng::{Domain, FrameAddress, Seed};

fn main() -> Result<(), Error> {
    let master = Seed::new(0x5769_4669);
    let key = master.frame(FrameAddress { link: 0, frame: 7 });

    // 1. Frame-addressed BI-AWGN observations (pass `received` + `ch.variance()` to LLR converter).
    let ch = BiAwgn::from_eb_n0_db(key, 2.5, 0.5)?;
    let mut z32 = vec![0.0_f32; 648];
    key.rng(Domain::Gaussian).fill_standard_normal_f32(&mut z32);
    let bits = vec![0u8; 648];
    let mut received = vec![0.0_f32; 648];
    ch.with_noise_into(Bits::unpacked(&bits), &z32, &mut received)?;

    // 2. Identical standardized noise corpus reused across real-vector noise levels.
    let mut z64 = [0.0_f64; 8];
    key.rng(Domain::Gaussian).fill_standard_normal_f64(&mut z64);
    let tx = [0.5_f64; 8];
    let mut rx = [0.0_f64; 8];
    add_scaled_noise_into(&tx, &z64, 0.25, &mut rx)?;
    Ok(())
}
```

## V1 Frozen Replay & Behavioral Contracts

- **Frozen V1 streams:** `Seed -> StreamKey -> Domain` derives independent `ChaCha12Rng` generators via SplitMix64 and chained ChaCha12 stream keys without `rand_distr` or `seed_from_u64`. Discrete algorithms (IEEE-754 binary-expansion Bernoulli, partition-invariant dense bit-sliced / sparse fixed-block first-hit, unbiased `u64`/`u128` integers, partial Fisher–Yates) are explicitly specified and regression-pinned. Continuous Box–Muller Gaussian and Pareto transforms use specified formulas (`std` transcendentals; cross-platform bitwise float identity is not promised unless verified per platform).
- **Duplication modes:** `DuplicationMode::NetworkCopy` (default in `0.2.0`) corrupts surviving payloads once and clones identical corrupted bytes/erasure masks across copies; `DuplicationMode::Retransmit` simulates `1 + extra` physical attempts with independent network loss and channel corruption per attempt.
- **Stationary vs. absorption initialization:** `InitialState::Stationary` selects the minimum-state-index closed communicating class reachable from state `0` using fixed iterative Tarjan SCC discovery and row-scaled LU solving (`rcond` + componentwise residual checks, returning `ConfigError::Numerical` on failure rather than falling back to uniform). `InitialState::AbsorptionWeighted` weights all reachable closed classes by `(I - Q) H = R` (the true Cesàro limit from state `0`).
- **Event logging & rollback:** `ChannelBuilder::collect_events` defaults to `false`. `Channel::transmit*`, `PacketLink::sample_into`, and `DeliveryQueue::{advance_to, release_through, drain_all}` roll back all mutable state cleanly on timing or counter errors.
