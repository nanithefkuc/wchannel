//! Composed channel output containers: deliveries, opt-in events, run/delay stats, and aggregate counts.

/// One delivered copy from [`Channel::transmit`](crate::Channel::transmit).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Delivered {
    /// Persistent stream payload index.
    pub orig_index: u64,
    /// Logical copy index (`0` = original, `>= 1` = extra copies).
    pub copy_no: u8,
    /// Corrupted payload bytes (check `erased` before consuming).
    pub bytes: Vec<u8>,
    /// Per-byte erasure flags (`true` = erased).
    pub erased: Vec<bool>,
    /// Sampled delivery delay.
    pub delay: f64,
    /// Arrival timestamp (`clock + delay`).
    pub arrival: f64,
    /// Explicit caller send time (`None` when using index-as-clock).
    pub send_time: Option<f64>,
}

/// Opt-in event recorded during [`Channel`](crate::Channel) transmission when `collect_events(true)` is set.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// One flipped bit (`bit` is MSB-first index: `0` = MSB).
    BitFlip {
        /// Source payload index.
        payload: u64,
        /// Physical attempt copy index (`0` under `NetworkCopy`).
        copy_no: u8,
        /// Byte offset within payload.
        byte: usize,
        /// MSB-first bit offset (`0..8`).
        bit: u8,
    },
    /// One erased byte.
    ByteErased {
        /// Source payload index.
        payload: u64,
        /// Physical attempt copy index (`0` under `NetworkCopy`).
        copy_no: u8,
        /// Byte offset within payload.
        byte: usize,
    },
    /// One extra logical copy generated.
    PayloadDuplicated {
        /// Source payload index.
        payload: u64,
        /// Assigned copy number (`>= 1`).
        copy_no: u8,
    },
    /// One network-layer payload drop.
    PayloadDropped {
        /// Source payload index.
        payload: u64,
        /// Copy/attempt index (`0` under `NetworkCopy`).
        copy_no: u8,
    },
    /// One logical copy discarded by [`ErasureHandling::Drop`](crate::ErasureHandling::Drop).
    ErasureDropped {
        /// Source payload index.
        payload: u64,
        /// Logical copy index.
        copy_no: u8,
    },
}

/// Run-length summary (error runs or gap runs of flipped bits).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RunStats {
    /// Number of complete runs.
    pub count: u64,
    /// Mean run length (`None` when `count == 0`).
    pub mean: Option<f64>,
    /// Maximum run length (`0` when `count == 0`).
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

/// Welford-accumulated delay summary over delivered copies.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DelayStats {
    /// Number of delivered copies.
    pub count: u64,
    /// Mean delay (`None` when nothing delivered).
    pub mean: Option<f64>,
    /// Maximum delay (`0.0` when nothing delivered).
    pub max: f64,
}

/// Aggregate statistics for one [`Channel`](crate::Channel) call.
///
/// Satisfies `delivered == inputs + duplicates - network_dropped - erasure_dropped`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Stats {
    /// Source payloads submitted.
    pub inputs: u64,
    /// Physical network admission attempts (`inputs` under `NetworkCopy`, `inputs + duplicates` under `Retransmit`).
    pub attempts: u64,
    /// Extra logical copies generated (including extra retransmission attempts).
    pub duplicates: u64,
    /// Attempts dropped by the packet loss model before physical transmission.
    pub network_dropped: u64,
    /// Surviving logical copies discarded by `ErasureHandling::Drop`.
    pub erasure_dropped: u64,
    /// Copies delivered in `ChannelOutput::delivered()`.
    pub delivered: u64,
    /// Physical bits processed by the bit channel.
    pub bits_transmitted: u64,
    /// Physical bits flipped.
    pub bits_flipped: u64,
    /// Empirical bit-error rate (`bits_flipped / bits_transmitted`; `None` when `bits_transmitted == 0`).
    pub empirical_ber: Option<f64>,
    /// Physical bytes processed by the bit channel.
    pub bytes_transmitted: u64,
    /// Physical bytes flagged erased.
    pub bytes_erased: u64,
    /// Empirical byte-erasure rate (`None` when `bytes_transmitted == 0`).
    pub empirical_erasure_rate: Option<f64>,
    /// Adjacent inversions of `(orig_index, copy_no)` in arrival-sorted output.
    pub out_of_order_pairs: u64,
    /// Maximum absolute rank difference between arrival order and `(orig_index, copy_no)` source order.
    pub max_displacement: u64,
    /// Delivery delay summary.
    pub delay: DelayStats,
    /// Flipped-bit error run summary (flushed at end of call).
    pub error_runs: RunStats,
    /// Clean gap run summary (trailing gap censored).
    pub gap_runs: RunStats,
}

/// Whole-buffer output of one [`Channel`](crate::Channel) transmission call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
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
    #[must_use]
    pub fn delivered(&self) -> &[Delivered] {
        &self.delivered
    }

    /// Event log (empty unless `collect_events(true)`).
    #[must_use]
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Aggregate statistics.
    #[must_use]
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Consume into delivered copies.
    #[must_use]
    pub fn into_delivered(self) -> Vec<Delivered> {
        self.delivered
    }

    /// Consume into `(delivered, events, stats)`.
    #[must_use]
    pub fn into_parts(self) -> (Vec<Delivered>, Vec<Event>, Stats) {
        (self.delivered, self.events, self.stats)
    }
}
