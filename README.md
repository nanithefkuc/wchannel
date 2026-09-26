# wchannel

Deterministic, seeded simulator for a bursty bit-erasure + packet-delivery channel.
Feed in payload batches, get back corrupted / erased / dropped / duplicated /
reordered deliveries plus exact statistics. Same seed replays identically.

```rust
use wchannel::{Channel, DeliveryParams, JitterDist};

let payloads: Vec<Vec<u8>> = vec![vec![0xAAu8; 64]; 100];
let mut ch = Channel::builder(0xC0FFEE)
    .try_gilbert_elliott_from_stats(
        wchannel::GETarget::new(0.01, 1.8).ber_bad(0.9),
    )?
    .delivery(DeliveryParams {
        base_delay: 5.0, jitter: 8.0,
        dist: JitterDist::Normal,
        drop_prob: 0.02, dup_prob: 0.05,
        ..Default::default()
    })
    .build()?;

let out = ch.transmit(&payloads);
println!("BER {:?}", out.stats().empirical_ber);
```

## Model

Two independent layers, applied in order per payload:

1. **Bit layer** — each bit is flipped with probability `flip[state]`,
   where `state` follows a discrete-time Markov chain advanced **once per
   bit, MSB-first** (`src/law.rs:corrupt`). Each byte is additionally flagged
   erased with probability `erase[state-at-byte-entry]`. Under the default
   `ErasureHandling::Flag`, `Delivered.bytes` keeps the (possibly flipped)
   content and `Delivered.erased[i] == true` marks it — **check `erased`,
   ignoring it silently consumes bad bytes.** `Zero` additionally zeroes
   erased bytes; `Drop` discards the whole delivered copy (counted in
   `stats.erasure_dropped`, bits still counted; the copy still counts in
   `stats.duplicates` and still emits `PayloadDuplicated`). Presets:
   - `BitChannel::memoryless(ber, erase)` — 1 state.
   - `BitChannel::gilbert_elliott(GEParams)` — 2 states (good/bad).
   - `fritchman(k_good, p_exit, p_stay_bad, p_return, ber_bad)` — K
     error-free states + one error state with geometric burst continuation
     `p_stay_bad`; good states never transition among themselves. With
     `k_good == 1` this is exactly clean-good Gilbert, so `fit_fritchman1`
     output round-trips through it.
   - `BitChannel::from_parts(transitions, laws)` — generic N-state
     (validated: square, rows sum to 1 within 1e-9).
2. **Delivery layer** — per payload: drop decision (dropped payloads consume
   **no** bit-chain steps); else up to `dup_max_extra` (default 1, max 8)
   extra copies via Bernoulli(`dup_prob`) trials that stop at the first
   failure (truncated geometric); each copy gets
   `delay = max(0, base_delay + jitter_draw)` and `arrival = clock + delay`,
   then all deliveries are sorted by `(arrival, orig_index, copy_no)` **within
   the call only** — no global ordering across calls.

### Theory

The Gilbert–Elliott model compresses a fading environment into a good/bad
Markov abstraction that retains burstiness for ARQ/queueing analysis.
`GEParams::from_stats(GETarget { target_ber, mean_error_run, ber_bad,
pi_bad })` inverts closed-form stationary statistics (`GEParams::analyze`)
to transitions. `GETarget::new` defaults to `ber_bad = 0.5`; `mean_error_run`
must be finite and ≥ 1. Branches:

- `target_ber == 0` short-circuit: absorbing clean channel (`p_g2b =
  p_b2g = 0`, erasures forced to 0).
- Clean-good (`ber_good = 0`, `pi_bad` inferred): requires `target_ber <
  ber_bad` and `mean_error_run < 1/(1-ber_bad)`.
- Fixed-`pi_bad` (solves `ber_good`, scales transitions): accepts
  `target_ber ≥ ber_bad` when consistent; bound is transition scale `s ≤
  1/max(pb, 1-pb)`; includes a memoryless-limit special case.
- Out-of-range probabilities surface as
  `ConfigError::ProbabilityOutOfRange`; only structurally infeasible targets
  are `ConfigError::InfeasibleTarget`.
- **Fitted params always set `erase_* = 0`** — erasure burstiness is not
  fittable; set `erase_*` manually afterwards if needed.
- `mean_error_run` counts runs of *erroneous bits* (flips), erasures excluded.

`snr::{bpsk_ber_awgn, bpsk_ber_rayleigh}` give closed-form uncoded-BPSK BER
from Eb/N0 in dB for use as `ber` in `BitChannel::memoryless` or a manual
Markov law. `fit_fritchman1(trace, ber_bad)` moment-matches a binary error
trace to a clean-good Gilbert model with known `ber_bad`, returning
`(GEParams, pi_state)`; it rejects empty/one-sided traces and gap means more
than 50% off the model.

### Determinism

Master seed is split via splitmix64 into 6 independent ChaCha12 substreams:
state / flip / erase / drop / dup / delay. Same seed + same call sequence =
identical output. `Channel` state (chain + all RNGs + `next_index` +
`prev_dropped`) persists across `transmit` calls, so drop correlation spans
call boundaries, but `RunTracker` resets per call — runs never span calls.
`InitialState` selects the chain start: `Zero` (default; short runs start
optimistic), `Fixed(i)` (out of range →
`ConfigError::InitialStateOutOfRange` at `build()`), or `Stationary` — a
deterministic draw from the exact stationary distribution of the bottom
SCC reachable from state 0 (Gaussian elimination; transient states including
a transient state 0 get zero mass; ties across several closed SCCs break
toward the smallest state index).

### Delivery semantics

- Default clock is the payload index; `transmit_with_times(&payloads,
  &times)` (lengths must match or it panics; times must be finite) uses
  explicit send timestamps instead. `Delivered.send_time` is `Some` only for
  that entry point. Reorder metrics compare arrival order against
  `orig_index` order, so non-monotone caller times read as reordering.
- `drop_corr` in [0, 1) (0 = i.i.d.): applies only after a drop — the
  previous decision repeats with probability `drop_corr`, else a fresh
  `drop_prob` coin is tossed. So P(drop | prev drop) = c + (1−c)·p while
  P(drop | prev ok) = p; the long-run rate exceeds `drop_prob`.
- Jitter draws: `Uniform` on [−j, j], `Normal(0, σ = j)`, `Pareto` one-sided
  `(Pareto(1,α) − 1)·j`; negative totals clamp to 0. Validation: `base_delay`
  finite and ≥ 0, `jitter` finite and ≥ 0, Pareto additionally needs `jitter
  > 0` and finite `α > 0`.
- `out_of_order_pairs` counts adjacent inversions in the sorted output only;
  `max_displacement` is max |arrival-sorted position − rank in
  `(orig_index, copy_no)` order|, 0 when orders agree.
  `stats.delay: DelayStats { count, mean, max }` summarizes per-copy delays
  (`max` 0.0 / `mean` `None` when nothing delivered).
- `transmit(&[P])` is batch-in / whole-buffer-out; unbounded memory in the
  returned `ChannelOutput`. `collect_events(false)` disables **all** events
  (drops/dups/erasures/flips) while keeping aggregate `Stats`; the enabled
  log grows with flips + erasures + payloads (O(bits) worst case).
- `transmit_one(&payload)` transmits a single payload with the persistent
  stream index; mixing `transmit`/`transmit_one`/`transmit_with_times` keeps
  `orig_index` continuous.
- Stats identity: `delivered = inputs − dropped + duplicates −
  erasure_dropped`.

### Run statistics

`RunTracker` accumulates runs of flipped bits across one `transmit` call (all
payloads concatenated, duplicates included). Error runs are flushed at end
of transmission; a trailing gap run is **censored** (never counted as
complete), so `gap_runs` is biased low on short runs. Leading gaps count once
an error is observed.

### Bit-event indexing

`Event::BitFlip.bit` is the MSB-first index (`mask.leading_zeros()`): 0 =
most significant bit.

### Roadmap

Deferred, not defects — tracked for future releases:

- **Time-driven chain evolution.** Only transmitted bits advance the Markov
  chain; drops and idle wall-clock gaps freeze the fade. Plan: advance the
  chain by elapsed bit-times (or explicit idle injection) in
  `transmit_with_times`.
- **Cross-call delivery queue.** Arrival sorting is per call; streaming via
  `transmit_one` never reorders across calls. Plan: optional ordered-release
  buffer keyed by arrival.
- **Fading-to-Markov front end.** No FSMC from Doppler/level-crossing rate
  (Wang–Moayeri), no per-packet SNR, modulations beyond BPSK, or coding /
  BER→PER mapping. `snr` helpers are static BER lookups.
- **Richer fitting.** No K>1 Fritchman fit, no erasure fitting, no
  goodness-of-fit output (e.g. KS test on run lengths), no trace I/O.
- **Packet-level loss models.** No 2-/4-state Gilbert packet-loss process with
  a target loss rate (`drop_corr` inflates the raw rate without an inverse
  helper); no rate/serialization/queue modelling (delay ignores payload size).
- **Run accumulation across calls.** `RunTracker` resets per call; long-run
  statistics need manual aggregation.
- **CI niceties applied:** `?Sized` payloads, `#[must_use]` builders,
  `ChannelOutput::into_parts`, `Debug`+`Clone` on channel types.

### Builder errors

`BitChannel::*` constructors return `Result`. The `ChannelBuilder` wrappers
come in both flavors: `try_bit_memoryless / try_gilbert_elliott /
try_gilbert_elliott_from_stats` return `Result<Self, ConfigError>` for
fallible pipelines, while `bit_memoryless / gilbert_elliott /
gilbert_elliott_from_stats` panic on invalid params. Builder defaults:
`memoryless(0,0)`, default delivery, events on, `Flag`, `Zero` start.
