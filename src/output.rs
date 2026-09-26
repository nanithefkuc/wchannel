//! Output types: [`Delivered`](crate::Delivered) copies, [`Event`](crate::Event)
//! log entries, run/delay summaries, per-call [`Stats`](crate::Stats), and the
//! [`ChannelOutput`](crate::ChannelOutput) container.

#[derive(Debug, Clone, PartialEq)]
/// One delivered copy: corrupted bytes plus the erasure mask, timing, and identity.
#[non_exhaustive]
pub struct Delivered {
    /// Stream index of the source payload.
    pub orig_index: usize,
    /// Copy number (0 = original, ≥ 1 = duplicates).
    pub copy_no: usize,
    /// Corrupted bytes (see [`ErasureHandling`](crate::ErasureHandling) for erasure semantics).
    pub bytes: Vec<u8>,
    /// Per-byte erasure mask; always check before using `bytes`.
    pub erased: Vec<bool>,
    /// Sampled delivery delay.
    pub delay: f64,
    /// Arrival time (`clock + delay`).
    pub arrival: f64,
    /// Explicit send timestamp supplied by the caller (`None` = index-as-clock).
    pub send_time: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Progress event emitted when `collect_events` is on.
#[non_exhaustive]
pub enum Event {
    /// One flipped bit (`bit` is the MSB-first index: 0 = most significant).
    BitFlip {
        /// Source payload index.
        payload: usize,
        /// Byte index.
        byte: usize,
        /// MSB-first bit index.
        bit: u8,
    },
    /// One erased byte.
    ByteErased {
        /// Source payload index.
        payload: usize,
        /// Byte index.
        byte: usize,
    },
    /// One extra copy (emitted per extra copy).
    PayloadDuplicated {
        /// Source payload index.
        payload: usize,
    },
    /// One dropped payload.
    PayloadDropped {
        /// Source payload index.
        payload: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
/// Run-length summary (error runs or gap runs of flipped bits).
#[non_exhaustive]
pub struct RunStats {
    /// Number of complete runs.
    pub count: u64,
    /// Mean run length; `None` when no run completed.
    pub mean: Option<f64>,
    /// Longest run.
    pub max: u64,
}

impl RunStats {
    pub(crate) fn new(count: u64, total: u64, max: u64) -> Self {
        let mean = if count > 0 {
            Some(total as f64 / count as f64)
        } else {
            None
        };
        Self { count, mean, max }
    }
}

/// Delay summary over all delivered copies. `max` is 0.0 when nothing was
/// delivered; `mean` is `None` in that case.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct DelayStats {
    /// Number of delivered copies.
    pub count: u64,
    /// Mean delay; `None` when nothing delivered.
    pub mean: Option<f64>,
    /// Maximum delay (0.0 when nothing delivered).
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq, Default)]
/// Aggregate statistics for one `transmit` call.
#[non_exhaustive]
pub struct Stats {
    /// Payloads given.
    pub inputs: usize,
    /// Copies delivered.
    pub delivered: usize,
    /// Payloads dropped before corruption.
    pub dropped: usize,
    /// Extra copies produced.
    pub duplicates: usize,
    /// Copies discarded by [`ErasureHandling::Drop`](crate::ErasureHandling)
    /// after bit-layer corruption (bits still counted as transmitted).
    pub erasure_dropped: usize,
    /// Bits corrupted (includes duplicates and erasure-dropped copies).
    pub bits_transmitted: u64,
    /// Bits flipped.
    pub bits_flipped: u64,
    /// `bits_flipped / bits_transmitted`; `None` when no bits.
    pub empirical_ber: Option<f64>,
    /// Bytes corrupted.
    pub bytes_transmitted: u64,
    /// Bytes flagged erased.
    pub bytes_erased: u64,
    /// `bytes_erased / bytes_transmitted`; `None` when no bytes.
    pub empirical_erasure_rate: Option<f64>,
    /// Adjacent inversions in arrival order.
    pub out_of_order_pairs: u64,
    /// Maximum displacement: for each delivery, |arrival-sorted position minus
    /// rank in `(orig_index, copy_no)` order|; the max over all deliveries.
    /// 0 means arrival order matches index order exactly.
    pub max_displacement: u64,
    /// Delay summary.
    pub delay: DelayStats,
    /// Error-run summary (flushed at end of call).
    pub error_runs: RunStats,
    /// Gap-run summary (trailing gap censored).
    pub gap_runs: RunStats,
}

#[derive(Debug, Clone, PartialEq, Default)]
/// Whole-buffer output of one `transmit` call: sorted deliveries, events, stats.
#[non_exhaustive]
pub struct ChannelOutput {
    delivered: Vec<Delivered>,
    events: Vec<Event>,
    stats: Stats,
}

impl ChannelOutput {
    pub(crate) fn new(delivered: Vec<Delivered>, events: Vec<Event>, stats: Stats) -> Self {
        Self {
            delivered,
            events,
            stats,
        }
    }

    /// Arrival-sorted delivered copies.
    pub fn delivered(&self) -> &[Delivered] {
        &self.delivered
    }

    /// Event log (empty when `collect_events(false)`).
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Aggregate statistics.
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Consume into the delivered copies.
    pub fn into_delivered(self) -> Vec<Delivered> {
        self.delivered
    }

    /// Consume into `(delivered, events, stats)`.
    pub fn into_parts(self) -> (Vec<Delivered>, Vec<Event>, Stats) {
        (self.delivered, self.events, self.stats)
    }
}
