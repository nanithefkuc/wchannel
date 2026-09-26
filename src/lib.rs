//! Deterministic bursty bit-erasure + packet-delivery channel simulator.
//!
//! Two layers, applied in order: a Markov bit-flip / byte-erasure law
//! advanced once per bit (MSB-first), then a drop / duplicate / delay +
//! arrival-sort delivery stage (drops optionally correlated, duplicates
//! multi-copy). See `README.md` for theory, determinism, and semantic limits.
//!
//! Erasure handling is configurable ([`ErasureHandling`]); under the default
//! `Flag`, [`Delivered`] keeps corrupted bytes alongside
//! an `erased` mask that consumers MUST check.
//!
//! Determinism contract: the same seed and call sequence replay identically
//! for a fixed crate version and dependency set. RNG streams and sampling
//! depend on `rand`/`rand_chacha`/`rand_distr`; a dependency upgrade may
//! change exact outputs (pinned by the golden-vector test in
//! `tests/integration.rs`).
#![forbid(unsafe_code)]
#![warn(missing_docs)]
mod config;
mod delivery;
pub mod fritchman;
mod ge;
mod law;
mod output;
pub mod snr;
mod state;

pub use config::{BitChannel, ConfigError, DeliveryParams, GEParams, JitterDist, StateLaw};
pub use fritchman::{fit_fritchman1, fritchman};
pub use ge::{GEAnalysis, GETarget};
pub use output::{ChannelOutput, DelayStats, Delivered, Event, RunStats, Stats};
pub use snr::{bpsk_ber_awgn, bpsk_ber_rayleigh};

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;

const STREAM_STATE: u64 = 0;
const STREAM_FLIP: u64 = 1;
const STREAM_ERASE: u64 = 2;
const STREAM_DROP: u64 = 3;
const STREAM_DUP: u64 = 4;
const STREAM_DELAY: u64 = 5;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn substream(master: u64, stream: u64) -> ChaCha12Rng {
    let mut st = master ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ChaCha12Rng::seed_from_u64(splitmix64(&mut st))
}

/// What to do with bytes flagged erased by the bit layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ErasureHandling {
    /// Keep corrupted bytes alongside the `erased` mask (consumer MUST check it).
    #[default]
    Flag,
    /// Zero erased bytes in addition to setting the mask.
    Zero,
    /// Drop the whole delivered copy when any byte is erased.
    Drop,
}

/// Initial Markov-chain state at `build()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum InitialState {
    /// Always start in state 0 (short runs start optimistic).
    #[default]
    Zero,
    /// Sample the initial state from the stationary distribution (exact
    /// solve over the closed recurrent class reachable from state 0, then
    /// one draw from the state substream; deterministic per seed).
    Stationary,
    /// Start in a fixed state index (validated at `build()`).
    Fixed(usize),
}

/// Deterministic bursty channel: Markov bit layer plus drop/dup/delay delivery.
/// Build with [`Channel::builder`]; state persists across `transmit` calls.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Channel {
    bit: BitChannel,
    chain: state::MarkovChain<ChaCha12Rng>,
    deliv: delivery::DeliveryEngine<ChaCha12Rng>,
    flip_rng: ChaCha12Rng,
    erase_rng: ChaCha12Rng,
    drop_rng: ChaCha12Rng,
    dup_rng: ChaCha12Rng,
    collect_events: bool,
    erasure: ErasureHandling,
    next_index: usize,
    prev_dropped: bool,
}

impl Channel {
    #[cfg(test)]
    pub(crate) fn bit_state(&self) -> usize {
        self.chain.state()
    }

    /// Start a builder with `memoryless(0, 0)`, default delivery, events on,
    /// [`ErasureHandling::Flag`](crate::ErasureHandling), [`InitialState::Zero`](crate::InitialState).
    #[must_use]
    pub fn builder(seed: u64) -> ChannelBuilder {
        ChannelBuilder {
            seed,
            bit: BitChannel::memoryless(0.0, 0.0).expect("default config is valid"),
            delivery: DeliveryParams::default(),
            collect_events: true,
            erasure: ErasureHandling::Flag,
            initial: InitialState::Zero,
        }
    }

    /// Transmit one payload with a persistent stream index.
    ///
    /// `orig_index`/`arrival` use an internal counter that survives across
    /// calls, so `transmit` and `transmit_one` can be mixed and arrivals stay
    /// continuous. Output for the single input is already arrival-sorted.
    /// Run statistics cover this payload only.
    pub fn transmit_one<P: AsRef<[u8]> + ?Sized>(&mut self, payload: &P) -> ChannelOutput {
        let out = self.transmit_inner(
            core::slice::from_ref(&payload),
            self.next_index,
            core::iter::repeat(None),
        );
        self.next_index += 1;
        out
    }

    /// Transmit a batch; output is arrival-sorted within the call. `orig_index`
    /// continues from an internal counter shared with [`transmit_one`](Channel::transmit_one).
    pub fn transmit<P: AsRef<[u8]>>(&mut self, payloads: &[P]) -> ChannelOutput {
        let out = self.transmit_inner(payloads, self.next_index, core::iter::repeat(None));
        self.next_index += payloads.len();
        out
    }

    /// Transmit with explicit send timestamps; `arrival = send_time + delay`.
    /// `times.len()` must equal `payloads.len()`. `next_index` still provides
    /// `orig_index` continuity across calls.
    /// Transmit with explicit send timestamps (`arrival = send_time + delay`).
    ///
    /// # Panics
    /// Panics if `payloads.len() != times.len()` or any time is non-finite.
    pub fn transmit_with_times<P: AsRef<[u8]>>(
        &mut self,
        payloads: &[P],
        times: &[f64],
    ) -> ChannelOutput {
        assert_eq!(
            payloads.len(),
            times.len(),
            "payloads and send times must match"
        );
        assert!(
            times.iter().all(|x| x.is_finite()),
            "send times must be finite"
        );
        let out = self.transmit_inner(payloads, self.next_index, times.iter().copied().map(Some));
        self.next_index += payloads.len();
        out
    }

    fn transmit_inner<P: AsRef<[u8]>, T: Iterator<Item = Option<f64>>>(
        &mut self,
        payloads: &[P],
        base: usize,
        times: T,
    ) -> ChannelOutput {
        let mut delivered = Vec::new();
        let mut events = Vec::new();
        let mut runs = law::RunTracker::default();

        let drop_prob = self.deliv.params().drop_prob;
        let dup_prob = self.deliv.params().dup_prob;
        let drop_corr = self.deliv.params().drop_corr;
        let dup_max_extra = self.deliv.params().dup_max_extra;
        let mut bits_transmitted = 0u64;
        let mut bits_flipped = 0u64;
        let mut bytes_transmitted = 0u64;
        let mut bytes_erased = 0u64;
        let mut dropped = 0usize;
        let mut duplicates = 0usize;
        let mut erasure_dropped = 0usize;

        for ((off, payload), send_time) in payloads.iter().enumerate().zip(times) {
            let idx = base + off;
            let bytes_in = payload.as_ref();
            let payload_bits = bytes_in.len() as u64 * 8;

            let drop = if self.prev_dropped && self.drop_rng.random::<f64>() < drop_corr {
                true
            } else {
                self.drop_rng.random::<f64>() < drop_prob
            };
            self.prev_dropped = drop;
            if drop {
                dropped += 1;
                if self.collect_events {
                    events.push(Event::PayloadDropped { payload: idx });
                }
                continue;
            }

            let mut extra = 0usize;
            for _ in 0..dup_max_extra {
                if self.dup_rng.random::<f64>() < dup_prob {
                    extra += 1;
                } else {
                    break;
                }
            }
            let copies = 1 + extra;
            if copies > 1 {
                duplicates += extra;
                if self.collect_events {
                    for _ in 0..extra {
                        events.push(Event::PayloadDuplicated { payload: idx });
                    }
                }
            }

            for copy in 0..copies {
                let ctx = law::CorruptCtx {
                    chain: &mut self.chain,
                    laws: &self.bit.laws,
                    flip_rng: &mut self.flip_rng,
                    erase_rng: &mut self.erase_rng,
                    payload_idx: idx,
                    events: self.collect_events.then_some(&mut events),
                    runs: &mut runs,
                };
                let mut res = law::corrupt(bytes_in, ctx);
                bits_transmitted += payload_bits;
                bits_flipped += res.bits_flipped;
                bytes_transmitted += bytes_in.len() as u64;
                bytes_erased += res.bytes_erased;
                if res.bytes_erased > 0 {
                    match self.erasure {
                        ErasureHandling::Flag => {}
                        ErasureHandling::Zero => {
                            for (b, e) in res.bytes.iter_mut().zip(res.erased.iter()) {
                                if *e {
                                    *b = 0;
                                }
                            }
                        }
                        ErasureHandling::Drop => {
                            erasure_dropped += 1;
                            continue;
                        }
                    }
                }

                let delay = self.deliv.sample_delay();
                let clock = send_time.unwrap_or(idx as f64);
                delivered.push(Delivered {
                    orig_index: idx,
                    copy_no: copy,
                    bytes: res.bytes,
                    erased: res.erased,
                    delay,
                    arrival: clock + delay,
                    send_time,
                });
            }
        }

        delivered.sort_by(|a, b| {
            a.arrival
                .total_cmp(&b.arrival)
                .then(a.orig_index.cmp(&b.orig_index))
                .then(a.copy_no.cmp(&b.copy_no))
        });
        let out_of_order_pairs = delivered
            .windows(2)
            .filter(|w| w[0].orig_index > w[1].orig_index)
            .count() as u64;
        // Displacement: sorted position vs. position in orig_index order.
        let mut by_index: Vec<usize> = (0..delivered.len()).collect();
        by_index.sort_by_key(|&i| (delivered[i].orig_index, delivered[i].copy_no));
        let mut pos_of = vec![0usize; delivered.len()];
        for (sorted_pos, &i) in by_index.iter().enumerate() {
            pos_of[i] = sorted_pos;
        }
        let max_displacement = (0..delivered.len())
            .map(|sorted_pos| {
                // delivered[] is in sorted order; find this element's index-order rank.
                let rank = pos_of[sorted_pos];
                sorted_pos.abs_diff(rank) as u64
            })
            .max()
            .unwrap_or(0);
        let (delay_count, delay_sum, delay_max) = delivered
            .iter()
            .fold((0u64, 0.0f64, 0.0f64), |(n, s, m), d| {
                (n + 1, s + d.delay, m.max(d.delay))
            });

        runs.finish();
        let (error_runs, gap_runs) = if runs.saw_bits() {
            runs.snapshot()
        } else {
            Default::default()
        };

        let stats = Stats {
            inputs: payloads.len(),
            delivered: delivered.len(),
            dropped,
            duplicates,
            erasure_dropped,
            bits_transmitted,
            bits_flipped,
            empirical_ber: (bits_transmitted > 0)
                .then(|| bits_flipped as f64 / bits_transmitted as f64),
            bytes_transmitted,
            bytes_erased,
            empirical_erasure_rate: (bytes_transmitted > 0)
                .then(|| bytes_erased as f64 / bytes_transmitted as f64),
            out_of_order_pairs,
            max_displacement,
            delay: crate::output::DelayStats {
                count: delay_count,
                mean: (delay_count > 0).then(|| delay_sum / delay_count as f64),
                max: delay_max,
            },
            error_runs,
            gap_runs,
        };

        ChannelOutput::new(delivered, events, stats)
    }
}

/// Builder for [`Channel`]; all setters are `#[must_use]`-style consuming.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ChannelBuilder {
    seed: u64,
    bit: BitChannel,
    delivery: DeliveryParams,
    collect_events: bool,
    erasure: ErasureHandling,
    initial: InitialState,
}

impl ChannelBuilder {
    /// Set a prebuilt bit channel.
    #[must_use]
    pub fn bit_channel(mut self, bit: BitChannel) -> Self {
        self.bit = bit;
        self
    }

    /// Fallible memoryless bit channel.
    pub fn try_bit_memoryless(self, ber: f64, erase: f64) -> Result<Self, ConfigError> {
        Ok(self.bit_channel(BitChannel::memoryless(ber, erase)?))
    }

    /// Fallible Gilbert-Elliott bit channel.
    pub fn try_gilbert_elliott(self, p: GEParams) -> Result<Self, ConfigError> {
        Ok(self.bit_channel(BitChannel::gilbert_elliott(p)?))
    }

    /// Fallible GE channel fitted from target statistics.
    pub fn try_gilbert_elliott_from_stats(self, target: GETarget) -> Result<Self, ConfigError> {
        Ok(self.bit_channel(BitChannel::gilbert_elliott(GEParams::from_stats(target)?)?))
    }

    /// Memoryless bit channel.
    ///
    /// # Panics
    /// Panics on out-of-range probabilities.
    #[must_use]
    pub fn bit_memoryless(self, ber: f64, erase: f64) -> Self {
        self.try_bit_memoryless(ber, erase)
            .expect("invalid memoryless params")
    }

    /// Gilbert-Elliott bit channel.
    ///
    /// # Panics
    /// Panics on invalid params.
    #[must_use]
    pub fn gilbert_elliott(self, p: GEParams) -> Self {
        self.try_gilbert_elliott(p).expect("invalid GE params")
    }

    /// GE channel fitted from target statistics.
    ///
    /// # Panics
    /// Panics on infeasible targets.
    #[must_use]
    pub fn gilbert_elliott_from_stats(self, target: GETarget) -> Self {
        self.try_gilbert_elliott_from_stats(target)
            .expect("infeasible GE statistics target")
    }

    /// Set delivery impairments (validated at [`build`](ChannelBuilder::build)).
    #[must_use]
    pub fn delivery(mut self, delivery: DeliveryParams) -> Self {
        self.delivery = delivery;
        self
    }

    /// Toggle the per-bit/byte event log (stats are always collected).
    #[must_use]
    pub fn collect_events(mut self, collect: bool) -> Self {
        self.collect_events = collect;
        self
    }

    /// Set erased-byte handling.
    #[must_use]
    pub fn erasure(mut self, erasure: ErasureHandling) -> Self {
        self.erasure = erasure;
        self
    }

    /// Set the initial Markov-chain state policy.
    #[must_use]
    pub fn initial_state(mut self, initial: InitialState) -> Self {
        self.initial = initial;
        self
    }

    /// Validate and build the channel.
    pub fn build(self) -> Result<Channel, ConfigError> {
        self.bit.validate()?;
        self.delivery.validate()?;
        let n = self.bit.num_states();
        let mut state_rng = substream(self.seed, STREAM_STATE);
        let start = match self.initial {
            InitialState::Zero => 0,
            InitialState::Fixed(i) => {
                if i >= n {
                    return Err(ConfigError::InitialStateOutOfRange {
                        index: i,
                        states: n,
                    });
                }
                i
            }
            InitialState::Stationary => {
                let pi = stationary(&self.bit.transitions);
                let u: f64 = state_rng.random();
                let mut acc = 0.0;
                let mut s = n - 1;
                for (i, &p) in pi.iter().enumerate() {
                    acc += p;
                    if u < acc {
                        s = i;
                        break;
                    }
                }
                s
            }
        };
        let mut chain = state::MarkovChain::new(self.bit.transitions.clone(), state_rng);
        chain.set_state(start);
        Ok(Channel {
            chain,
            deliv: delivery::DeliveryEngine::new(self.delivery, substream(self.seed, STREAM_DELAY)),
            flip_rng: substream(self.seed, STREAM_FLIP),
            erase_rng: substream(self.seed, STREAM_ERASE),
            drop_rng: substream(self.seed, STREAM_DROP),
            dup_rng: substream(self.seed, STREAM_DUP),
            bit: self.bit,
            collect_events: self.collect_events,
            erasure: self.erasure,
            next_index: 0,
            prev_dropped: false,
        })
    }
}

/// Stationary distribution of the bottom strongly-connected component (BSCC)
/// reachable from state 0, via exact Gaussian elimination on π(P−I) = 0,
/// Σπ = 1. This is the Cesàro limit of a chain started at state 0: transient
/// states (including a transient state 0, e.g. `P = [[0, 1], [0, 1]]`)
/// correctly receive zero mass. If several BSCCs are reachable from 0, the
/// one with the smallest state index wins (documented, deterministic).
/// A numerically singular system (e.g. transition probabilities near 2^-53)
/// falls back to uniform over the class instead of panicking. Deterministic;
/// rows validated to sum to 1 at `build()`.
fn stationary(transitions: &[Vec<f64>]) -> Vec<f64> {
    let n = transitions.len();
    // States reachable from 0.
    let mut reach = vec![false; n];
    reach[0] = true;
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        for (j, &p) in transitions[i].iter().enumerate() {
            if p > 0.0 && !reach[j] {
                reach[j] = true;
                stack.push(j);
            }
        }
    }
    // Tarjan SCCs over the reachable set; keep closed ones (no outgoing edge
    // to a different SCC) and pick the smallest-indexed.
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut next_index = 0usize;
    let mut bscc: Option<Vec<usize>> = None;
    for start in 0..n {
        if !reach[start] || index[start] != usize::MAX {
            continue;
        }
        let mut work: Vec<(usize, usize)> = vec![(start, 0)];
        while let Some((v, child)) = work.pop() {
            if child == 0 {
                index[v] = next_index;
                low[v] = next_index;
                next_index += 1;
                tarjan_stack.push(v);
                on_stack[v] = true;
            }
            if child < n {
                work.push((v, child + 1));
                let w = child;
                if reach[w] && transitions[v][w] > 0.0 {
                    if index[w] == usize::MAX {
                        work.push((w, 0));
                    } else if on_stack[w] {
                        low[v] = low[v].min(index[w]);
                    }
                }
            } else if low[v] == index[v] {
                let mut comp = Vec::new();
                while let Some(w) = tarjan_stack.pop() {
                    on_stack[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                let closed = comp
                    .iter()
                    .all(|&i| (0..n).all(|j| transitions[i][j] == 0.0 || comp.contains(&j)));
                if closed && bscc.as_ref().is_none_or(|b: &Vec<usize>| comp < *b) {
                    bscc = Some(comp);
                }
                if let Some((parent, _)) = work.last() {
                    low[*parent] = low[*parent].min(low[v]);
                }
            }
        }
    }
    let idx: Vec<usize> = bscc.unwrap_or_else(|| vec![0]);
    let m = idx.len();
    // Solve πQ = 0 with last row replaced by Σπ = 1, Q = P−I restricted.
    // Equation r belongs to target state j: Σ_i π_i (P_ij − δ_ij) = 0.
    let mut a = vec![vec![0.0; m + 1]; m];
    for (r, &j) in idx.iter().enumerate() {
        for (c, &i) in idx.iter().enumerate() {
            a[r][c] = transitions[i][j] - f64::from(i == j);
        }
    }
    for v in a[m - 1].iter_mut().take(m) {
        *v = 1.0;
    }
    a[m - 1][m] = 1.0;
    let mut singular = false;
    for col in 0..m {
        let mut piv = col;
        for r in col..m {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        a.swap(col, piv);
        let d = a[col][col];
        if d.abs() <= 1e-300 {
            singular = true;
            break;
        }
        #[allow(clippy::needless_range_loop)]
        for c in col..=m {
            a[col][c] /= d;
        }
        for r in 0..m {
            if r != col {
                let f = a[r][col];
                #[allow(clippy::needless_range_loop)]
                for c in col..=m {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    let mut pi = vec![0.0; n];
    if singular {
        for &i in &idx {
            pi[i] = 1.0 / m as f64;
        }
        return pi;
    }
    for (r, &i) in idx.iter().enumerate() {
        pi[i] = a[r][m].max(0.0);
    }
    let sum: f64 = pi.iter().sum();
    if sum > 0.0 {
        for v in pi.iter_mut() {
            *v /= sum;
        }
    } else {
        for &i in &idx {
            pi[i] = 1.0 / m as f64;
        }
    }
    pi
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payloads() -> [Vec<u8>; 4] {
        [
            vec![0u8; 32],
            vec![1u8; 32],
            vec![0xAAu8; 32],
            vec![0x55u8; 32],
        ]
    }

    #[test]
    fn deterministic_same_seed() {
        let mut a = Channel::builder(1234)
            .bit_memoryless(0.25, 0.05)
            .build()
            .unwrap();
        let mut b = Channel::builder(1234)
            .bit_memoryless(0.25, 0.05)
            .build()
            .unwrap();
        assert_eq!(a.transmit(&payloads()), b.transmit(&payloads()));
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = Channel::builder(1)
            .bit_memoryless(0.5, 0.0)
            .build()
            .unwrap();
        let mut b = Channel::builder(2)
            .bit_memoryless(0.5, 0.0)
            .build()
            .unwrap();
        assert_ne!(a.transmit(&payloads()), b.transmit(&payloads()));
    }

    #[test]
    fn empty_input_empty_output() {
        let mut ch = Channel::builder(7).build().unwrap();
        let empty: [Vec<u8>; 0] = [];
        let out = ch.transmit(&empty);
        assert_eq!(out.stats(), &Stats::default());
        assert_eq!(out.stats().inputs, 0);
    }

    #[test]
    fn zero_len_payload_delivered_with_mask() {
        let mut ch = Channel::builder(7).build().unwrap();
        let out = ch.transmit(&[Vec::<u8>::new()]);
        assert_eq!(out.delivered().len(), 1);
        assert_eq!(out.delivered()[0].bytes.len(), 0);
        assert_eq!(out.stats().bits_transmitted, 0);
        assert_eq!(out.stats().empirical_ber, None);
    }

    #[test]
    fn memoryless_ber_converges() {
        let p = 0.01;
        let mut ch = Channel::builder(99).bit_memoryless(p, 0.0).build().unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 1024]; 400];
        let st = ch.transmit(&payloads).stats().clone();
        assert_eq!(st.bits_transmitted, 400 * 1024 * 8);
        let emp = st.empirical_ber.unwrap();
        assert!((emp - p).abs() < 0.002, "empirical BER {emp} vs {p}");
    }

    #[test]
    fn erasure_rate_converges_and_masks_set() {
        let e = 0.02;
        let mut ch = Channel::builder(100)
            .bit_memoryless(0.0, e)
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![9u8; 512]; 300];
        let out = ch.transmit(&payloads);
        let rate = out.stats().empirical_erasure_rate.unwrap();
        assert!((rate - e).abs() < 0.005, "erasure rate {rate} vs {e}");
        let total_erased_flags: usize = out
            .delivered()
            .iter()
            .map(|d| d.erased.iter().filter(|f| **f).count())
            .sum();
        assert_eq!(total_erased_flags as u64, out.stats().bytes_erased);
    }

    #[test]
    fn ge_bursts_are_long() {
        let p = GEParams {
            p_g2b: 0.005,
            p_b2g: 0.005,
            ber_good: 0.0,
            ber_bad: 1.0,
            ..GEParams::default()
        };
        let mut ch = Channel::builder(555).gilbert_elliott(p).build().unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 64]; 2000];
        let st = ch.transmit(&payloads).stats().clone();
        let ber = st.empirical_ber.unwrap();
        assert!((ber - 0.5).abs() < 0.03, "GE BER {ber} not ~0.5");
        let mean_err_run = st.error_runs.mean.expect("error runs exist");
        assert!(
            mean_err_run > 50.0,
            "mean error run {mean_err_run}, expected ~200"
        );
        assert!(
            st.gap_runs.mean.unwrap_or(0.0) > 50.0,
            "gap runs should also be long"
        );
    }

    #[test]
    fn drop_rate_converges() {
        let mut ch = Channel::builder(11)
            .delivery(DeliveryParams {
                drop_prob: 0.1,
                ..Default::default()
            })
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 16]; 2000];
        let st = ch.transmit(&payloads).stats().clone();
        assert_eq!(st.inputs, 2000);
        assert!(
            (st.dropped as f64 / 2000.0 - 0.1).abs() < 0.02,
            "dropped {}",
            st.dropped
        );
        assert_eq!(st.inputs, st.delivered + st.dropped);
    }

    #[test]
    fn full_drop_drops_everything() {
        let mut ch = Channel::builder(11)
            .delivery(DeliveryParams {
                drop_prob: 1.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let out = ch.transmit(&payloads());
        assert_eq!(out.delivered().len(), 0);
        assert_eq!(out.stats().dropped, 4);
    }

    #[test]
    fn certain_duplication_duplicates_every_payload() {
        let mut ch = Channel::builder(11)
            .delivery(DeliveryParams {
                dup_prob: 1.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![3u8; 8]; 500];
        let out = ch.transmit(&payloads);
        assert_eq!(out.stats().duplicates, 500);
        assert_eq!(out.delivered().len(), 1000);
        for idx in 0..500 {
            let copies: Vec<&Delivered> = out
                .delivered()
                .iter()
                .filter(|d| d.orig_index == idx)
                .collect();
            assert_eq!(copies.len(), 2);
            assert_eq!(copies[0].copy_no, 0);
            assert_eq!(copies[1].copy_no, 1);
        }
    }

    #[test]
    fn no_jitter_preserves_order() {
        let mut ch = Channel::builder(21)
            .delivery(DeliveryParams {
                base_delay: 42.0,
                jitter: 0.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = (0..200u8).map(|i| vec![i; 8]).collect();
        let out = ch.transmit(&payloads);
        assert_eq!(out.stats().out_of_order_pairs, 0);
        let indices: Vec<usize> = out.delivered().iter().map(|d| d.orig_index).collect();
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        assert_eq!(indices, sorted);
    }

    #[test]
    fn large_jitter_reorders() {
        let mut ch = Channel::builder(21)
            .delivery(DeliveryParams {
                base_delay: 0.0,
                jitter: 500.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 4]; 500];
        let out = ch.transmit(&payloads);
        assert!(out.stats().out_of_order_pairs > 0);
        assert!(out.delivered()[0].arrival >= 0.0);
    }

    #[test]
    fn arrival_equals_index_plus_delay() {
        let mut ch = Channel::builder(31)
            .bit_memoryless(0.1, 0.0)
            .delivery(DeliveryParams {
                base_delay: 5.0,
                jitter: 2.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let out = ch.transmit(&payloads());
        for d in out.delivered() {
            assert!((d.arrival - (d.orig_index as f64 + d.delay)).abs() < 1e-9);
        }
    }

    #[test]
    fn events_disabled_still_counts_stats() {
        let mut ch = Channel::builder(77)
            .bit_memoryless(0.5, 0.0)
            .collect_events(false)
            .build()
            .unwrap();
        let out = ch.transmit(&payloads());
        assert!(out.events().is_empty());
        assert!(out.stats().bits_flipped > 0);
    }

    #[test]
    fn events_present_by_default() {
        let mut ch = Channel::builder(77)
            .bit_memoryless(0.5, 0.5)
            .build()
            .unwrap();
        let out = ch.transmit(&payloads());
        let flips = out
            .events()
            .iter()
            .filter(|e| matches!(e, Event::BitFlip { .. }))
            .count() as u64;
        let erases = out
            .events()
            .iter()
            .filter(|e| matches!(e, Event::ByteErased { .. }))
            .count() as u64;
        assert_eq!(flips, out.stats().bits_flipped);
        assert_eq!(erases, out.stats().bytes_erased);
    }

    #[test]
    fn invalid_config_surfaces_through_builder() {
        let err =
            BitChannel::from_parts(vec![vec![0.5]], vec![StateLaw::new(0.0, 0.0)]).unwrap_err();
        assert!(err.to_string().contains("transition"));
        let res = Channel::builder(1)
            .delivery(DeliveryParams {
                drop_prob: 2.0,
                ..Default::default()
            })
            .build();
        assert!(matches!(
            res,
            Err(ConfigError::ProbabilityOutOfRange { .. })
        ));
    }

    #[test]
    fn drops_do_not_advance_bit_state() {
        let bc = BitChannel::from_parts(
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            vec![StateLaw::new(0.0, 0.0), StateLaw::new(1.0, 0.0)],
        )
        .unwrap();
        let mut ch = Channel::builder(5)
            .bit_channel(bc)
            .delivery(DeliveryParams {
                drop_prob: 1.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let out = ch.transmit(&[vec![0u8; 4]]);
        assert_eq!(out.delivered().len(), 0);
        assert_eq!(ch.bit_state(), 0);
    }

    #[test]
    fn bit_state_advances_per_bit_within_transmit() {
        let bc = BitChannel::from_parts(
            vec![vec![0.0, 1.0], vec![0.0, 1.0]],
            vec![StateLaw::new(1.0, 0.0), StateLaw::new(0.0, 0.0)],
        )
        .unwrap();
        let mut ch = Channel::builder(5).bit_channel(bc).build().unwrap();
        let out = ch.transmit(&[vec![0u8; 2]]);
        assert_eq!(out.delivered()[0].bytes, vec![0x80, 0x00]);
        assert_eq!(ch.bit_state(), 1);
        let second = ch.transmit(&[vec![0u8; 1]]);
        assert_eq!(second.delivered()[0].bytes, vec![0x00]);
        assert_eq!(ch.bit_state(), 1);
    }

    #[test]
    fn repeated_transmit_continues_state() {
        let bc = BitChannel::from_parts(
            vec![vec![0.0, 1.0], vec![0.0, 1.0]],
            vec![StateLaw::new(0.5, 0.0), StateLaw::new(0.0, 0.0)],
        )
        .unwrap();
        let mut ch = Channel::builder(5).bit_channel(bc).build().unwrap();
        let _first = ch.transmit(&[vec![0u8; 8]]);
        assert_eq!(ch.bit_state(), 1);
        let second = ch.transmit(&[vec![0u8; 64]]);
        assert_eq!(second.stats().bits_flipped, 0);
        assert_eq!(second.delivered()[0].bytes, vec![0u8; 64]);
        assert_eq!(ch.bit_state(), 1);
    }
    #[test]
    fn try_builders_return_errors_instead_of_panicking() {
        assert!(Channel::builder(1).try_bit_memoryless(2.0, 0.0).is_err());
        assert!(
            Channel::builder(1)
                .try_gilbert_elliott(GEParams {
                    p_g2b: 2.0,
                    ..Default::default()
                })
                .is_err()
        );
        assert!(
            Channel::builder(1)
                .try_gilbert_elliott_from_stats(GETarget::new(0.9, 2.0))
                .is_err()
        );
        assert!(
            Channel::builder(1)
                .initial_state(InitialState::Fixed(3))
                .build()
                .is_err()
        );
    }

    #[test]
    fn transmit_one_keeps_continuous_indices() {
        let mut a = Channel::builder(9).build().unwrap();
        let o1 = a.transmit_one(&vec![1u8; 4]);
        let o2 = a.transmit_one(&vec![2u8; 4]);
        assert_eq!(o1.delivered()[0].orig_index, 0);
        assert_eq!(o2.delivered()[0].orig_index, 1);
        let mut b = Channel::builder(9).build().unwrap();
        let batch = b.transmit(&[vec![1u8; 4], vec![2u8; 4]]);
        let mut got = Vec::new();
        got.extend(o1.into_delivered());
        got.extend(o2.into_delivered());
        assert_eq!(got, batch.into_delivered());
    }

    #[test]
    fn erasure_zero_clobbers_flagged_bytes() {
        let mut ch = Channel::builder(3)
            .bit_memoryless(0.0, 1.0)
            .erasure(ErasureHandling::Zero)
            .build()
            .unwrap();
        let out = ch.transmit(&[vec![0xFFu8; 4]]);
        assert_eq!(out.delivered()[0].bytes, vec![0u8; 4]);
        assert!(out.delivered()[0].erased.iter().all(|e| *e));
    }

    #[test]
    fn erasure_drop_discards_copies() {
        let mut ch = Channel::builder(3)
            .bit_memoryless(0.0, 1.0)
            .erasure(ErasureHandling::Drop)
            .build()
            .unwrap();
        let out = ch.transmit(&[vec![0xFFu8; 4], vec![0xFFu8; 4]]);
        assert_eq!(out.delivered().len(), 0);
        assert_eq!(out.stats().erasure_dropped, 2);
        assert_eq!(out.stats().bytes_erased, 8);
    }

    #[test]
    fn correlated_drops_come_in_bursts() {
        let mut plain = Channel::builder(42)
            .delivery(DeliveryParams {
                drop_prob: 0.2,
                ..Default::default()
            })
            .build()
            .unwrap();
        let mut corr = Channel::builder(42)
            .delivery(DeliveryParams {
                drop_prob: 0.2,
                drop_corr: 0.9,
                ..Default::default()
            })
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 8]; 5000];
        let burst_len = |out: ChannelOutput| -> f64 {
            let mut runs = Vec::new();
            let mut cur = 0u32;
            let mut dropped_set: std::collections::HashSet<usize> = out
                .events()
                .iter()
                .filter_map(|e| match e {
                    Event::PayloadDropped { payload } => Some(*payload),
                    _ => None,
                })
                .collect();
            for i in 0..out.stats().inputs {
                if dropped_set.remove(&i) {
                    cur += 1;
                } else if cur > 0 {
                    runs.push(cur);
                    cur = 0;
                }
            }
            if cur > 0 {
                runs.push(cur);
            }
            runs.iter().sum::<u32>() as f64 / runs.len().max(1) as f64
        };
        let plain_mean = burst_len(plain.transmit(&payloads));
        let corr_mean = burst_len(corr.transmit(&payloads));
        assert!(plain_mean < 1.5, "plain mean burst {plain_mean}");
        assert!(corr_mean > plain_mean + 1.0, "corr mean burst {corr_mean}");
    }

    #[test]
    fn multi_copy_dup_produces_extra_copies() {
        let mut ch = Channel::builder(11)
            .delivery(DeliveryParams {
                dup_prob: 1.0,
                dup_max_extra: 3,
                ..Default::default()
            })
            .build()
            .unwrap();
        let out = ch.transmit(&[vec![3u8; 8], vec![3u8; 8]]);
        assert_eq!(out.delivered().len(), 8);
        assert_eq!(out.stats().duplicates, 6);
        for d in out.delivered() {
            assert!(d.copy_no <= 3);
        }
    }

    #[test]
    fn transmit_with_times_sets_arrival() {
        let mut ch = Channel::builder(21)
            .delivery(DeliveryParams {
                base_delay: 2.0,
                ..Default::default()
            })
            .build()
            .unwrap();
        let out = ch.transmit_with_times(&[vec![0u8; 4], vec![0u8; 4]], &[100.0, 50.0]);
        assert_eq!(out.delivered()[0].orig_index, 1);
        assert_eq!(out.delivered()[0].send_time, Some(50.0));
        assert!((out.delivered()[0].arrival - 52.0).abs() < 1e-9);
        assert_eq!(out.stats().max_displacement, 1);
        assert_eq!(out.stats().delay.mean, Some(2.0));
    }

    #[test]
    fn dup_without_events_still_counts() {
        let mut ch = Channel::builder(11)
            .delivery(DeliveryParams {
                dup_prob: 1.0,
                dup_max_extra: 2,
                ..Default::default()
            })
            .collect_events(false)
            .build()
            .unwrap();
        let out = ch.transmit(&[vec![3u8; 8]]);
        assert_eq!(out.stats().duplicates, 2);
        assert!(out.events().is_empty());
        let (delivered, events, stats) = out.into_parts();
        assert_eq!(delivered.len(), 3);
        assert!(events.is_empty());
        assert_eq!(stats.duplicates, 2);
    }

    #[test]
    fn stationary_fallbacks_cover_singular_and_zero_sum() {
        // Reducible to a single absorbing state not containing 0's class:
        // P = [[0, 1], [0, 1]] already covered; singular path via 2^-53 rates.
        let bit = BitChannel::gilbert_elliott(GEParams {
            p_g2b: 2f64.powi(-53),
            p_b2g: 2f64.powi(-53),
            ..Default::default()
        })
        .unwrap();
        let pi = stationary(&bit.transitions);
        let sum: f64 = pi.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "pi {pi:?}");
    }

    #[test]
    fn stationary_transient_zero_gets_no_mass() {
        // P = [[0, 1], [0, 1]]: unique stationary law is [0, 1].
        let bc = BitChannel::from_parts(
            vec![vec![0.0, 1.0], vec![0.0, 1.0]],
            vec![StateLaw::new(1.0, 0.0), StateLaw::new(0.0, 0.0)],
        )
        .unwrap();
        for seed in 0..50 {
            let ch = Channel::builder(seed)
                .bit_channel(bc.clone())
                .initial_state(InitialState::Stationary)
                .build()
                .unwrap();
            assert_eq!(ch.bit_state(), 1, "seed {seed}");
        }
    }

    #[test]
    fn stationary_tiny_rates_do_not_panic() {
        let bit = BitChannel::gilbert_elliott(GEParams {
            p_g2b: 2f64.powi(-53),
            p_b2g: 2f64.powi(-53),
            ..Default::default()
        })
        .unwrap();
        let ch = Channel::builder(1)
            .bit_channel(bit)
            .initial_state(InitialState::Stationary)
            .build()
            .unwrap();
        assert!(ch.bit_state() < 2);
    }

    #[test]
    fn stationary_start_matches_distribution() {
        let bit = BitChannel::gilbert_elliott(GEParams {
            p_g2b: 0.1,
            p_b2g: 0.4,
            ..Default::default()
        })
        .unwrap();
        let mut in_bad = 0u32;
        for seed in 0..2000 {
            let ch = Channel::builder(seed)
                .bit_channel(bit.clone())
                .initial_state(InitialState::Stationary)
                .build()
                .unwrap();
            in_bad += u32::from(ch.bit_state() == 1);
        }
        let frac = f64::from(in_bad) / 2000.0;
        assert!(
            (frac - 0.2).abs() < 0.05,
            "stationary fraction {frac} not ~0.2"
        );
    }
}
