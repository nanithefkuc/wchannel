//! Composed byte-oriented channel (`Channel`, `ChannelBuilder`, `ErasureHandling`, `InitialState`).

use crate::binary::{BitChannel, BitLink, ErasureUnit, GEParams, GETarget, RunTracker};
use crate::error::{ChannelError, ConfigError, check_len};
use crate::output::{ChannelOutput, DelayStats, Delivered, Event, Stats};
use crate::packet::{
    CompiledPacketModel, DeliveryParams, DuplicationMode, PacketEngineState, validate_nonneg_time,
};
use crate::rng::{Seed, StreamKey};

/// What to do with payloads whose bit-layer bytes are flagged erased in [`Channel`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ErasureHandling {
    /// Keep corrupted bytes alongside the `erased` mask (`default`).
    #[default]
    Flag,
    /// Zero erased bytes in addition to setting the `erased` mask.
    Zero,
    /// Discard any delivered copy with one or more erased bytes before delay sampling.
    Drop,
}

/// Initial state selection policy for finite-state Markov bit and packet channels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitialState {
    /// Start in state `0` (`default` for [`ChannelBuilder`]).
    #[default]
    Zero,
    /// Start in explicit state `index` (validated at construction).
    Fixed(usize),
    /// Sample from the stationary distribution of the minimum-index closed communicating class
    /// reachable from state `0`.
    Stationary,
    /// Sample from the actual Cesàro limiting distribution from state `0`, weighting all
    /// reachable closed classes by transient absorption probabilities `(I - Q) H = R`.
    AbsorptionWeighted,
}

/// Deterministic composed byte-oriented channel (Markov bit layer + packet delivery layer).
///
/// Build via [`Channel::builder`] or [`Channel::builder_for`]. State persists
/// across [`transmit`](Channel::transmit), [`transmit_one`](Channel::transmit_one),
/// and [`transmit_with_times`](Channel::transmit_with_times) calls, while
/// failed calls roll back all observable channel and RNG state cleanly.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Channel {
    bit_link: BitLink,
    packet_model: CompiledPacketModel,
    packet_state: PacketEngineState,
    collect_events: bool,
    erasure: ErasureHandling,
    next_index: u64,
}

impl Channel {
    /// Start a builder for `Seed::new(seed).stream(0)` with `memoryless(0, 0)`,
    /// default delivery, `collect_events(false)`, [`ErasureHandling::Flag`], and
    /// [`InitialState::Zero`].
    #[must_use]
    pub fn builder(seed: u64) -> ChannelBuilder {
        Self::builder_for(Seed::new(seed).stream(0))
    }

    /// Start a builder bound to an explicit [`StreamKey`].
    #[must_use]
    pub fn builder_for(key: StreamKey) -> ChannelBuilder {
        ChannelBuilder {
            key,
            bit: BitChannel::memoryless(0.0, 0.0).expect("clean memoryless channel is valid"),
            delivery: DeliveryParams::default(),
            collect_events: false,
            erasure: ErasureHandling::Flag,
            initial: InitialState::Zero,
        }
    }

    /// Current bit-channel Markov state index.
    #[must_use]
    pub const fn bit_state(&self) -> usize {
        self.bit_link.state()
    }

    /// Transmit one payload with continuous index-as-clock ordering.
    ///
    /// Returns [`Err`] with all channel state rolled back if timing or counter limits overflow.
    pub fn transmit_one<P: AsRef<[u8]> + ?Sized>(
        &mut self,
        payload: &P,
    ) -> Result<ChannelOutput, ChannelError> {
        self.transmit_inner(core::slice::from_ref(&payload), None)
    }

    /// Transmit a batch of payloads using index-as-clock (`orig_index as f64`); output
    /// is arrival-sorted within this call.
    pub fn transmit<P: AsRef<[u8]>>(
        &mut self,
        payloads: &[P],
    ) -> Result<ChannelOutput, ChannelError> {
        self.transmit_inner(payloads, None)
    }

    /// Transmit a batch with explicit nonnegative send timestamps (`arrival = send_time + delay`).
    ///
    /// Physical Markov evolution proceeds in payload slice order while delivered
    /// copies are arrival-sorted by `(arrival, orig_index, copy_no)`. For chronological
    /// packet-loss evolution across out-of-order submissions, use
    /// [`DeliveryQueue`](crate::packet::DeliveryQueue).
    ///
    /// # Panics
    /// Panics if `payloads.len() != times.len()`.
    #[track_caller]
    pub fn transmit_with_times<P: AsRef<[u8]>>(
        &mut self,
        payloads: &[P],
        times: &[f64],
    ) -> Result<ChannelOutput, ChannelError> {
        check_len(
            "Channel::transmit_with_times",
            "times",
            times.len(),
            payloads.len(),
        );
        self.transmit_inner(payloads, Some(times))
    }

    fn transmit_inner<P: AsRef<[u8]>>(
        &mut self,
        payloads: &[P],
        times: Option<&[f64]>,
    ) -> Result<ChannelOutput, ChannelError> {
        // Validate timestamps and counter overflow BEFORE cloning or mutating any state.
        let count = payloads.len() as u64;
        let next_index_after =
            self.next_index
                .checked_add(count)
                .ok_or(ChannelError::CounterOverflow {
                    counter: "orig_index",
                })?;
        if let Some(ts) = times {
            for &t in ts {
                let _ = validate_nonneg_time("send_time", t)?;
            }
        }

        let mut bit_link = self.bit_link.clone();
        let mut packet_state = self.packet_state.clone();

        let mut items: Vec<(Delivered, usize)> = Vec::new();
        let mut events: Vec<Event> = Vec::new();
        let mut runs = RunTracker::default();

        let mut attempts = 0u64;
        let mut duplicates = 0u64;
        let mut network_dropped = 0u64;
        let mut erasure_dropped = 0u64;
        let mut bits_transmitted = 0u64;
        let mut bits_flipped = 0u64;
        let mut bytes_transmitted = 0u64;
        let mut bytes_erased = 0u64;

        let mut delay_count = 0u64;
        let mut delay_mean = 0.0_f64;
        let mut delay_max = 0.0_f64;

        for (off, payload) in payloads.iter().enumerate() {
            let idx = self.next_index + off as u64;
            let bytes_in = payload.as_ref();
            let payload_bytes_len = bytes_in.len() as u64;
            let payload_bits_len =
                payload_bytes_len
                    .checked_mul(8)
                    .ok_or(ChannelError::CounterOverflow {
                        counter: "bits_transmitted",
                    })?;

            let explicit_time = times.map(|ts| {
                let v = ts[off];
                if v == 0.0 { 0.0 } else { v }
            });
            let clock = explicit_time.unwrap_or(idx as f64);

            let plan = packet_state.plan_attempts(&self.packet_model);
            attempts += u64::from(plan.attempts);

            match self.packet_model.duplication {
                DuplicationMode::NetworkCopy => {
                    if plan.dropped[0] {
                        network_dropped += 1;
                        if self.collect_events {
                            events.push(Event::PayloadDropped {
                                payload: idx,
                                copy_no: 0,
                            });
                        }
                        continue;
                    }
                    let extra = plan.copies - 1;
                    duplicates += u64::from(extra);
                    if self.collect_events {
                        for c in 1..=extra {
                            events.push(Event::PayloadDuplicated {
                                payload: idx,
                                copy_no: c,
                            });
                        }
                    }
                    let (mut bytes, mut erased, flipped, erased_bytes) = bit_link
                        .corrupt_payload_msb(
                            bytes_in,
                            idx,
                            0,
                            self.collect_events.then_some(&mut events),
                            &mut runs,
                        );
                    bits_transmitted = bits_transmitted.checked_add(payload_bits_len).ok_or(
                        ChannelError::CounterOverflow {
                            counter: "bits_transmitted",
                        },
                    )?;
                    bits_flipped += flipped;
                    bytes_transmitted = bytes_transmitted.checked_add(payload_bytes_len).ok_or(
                        ChannelError::CounterOverflow {
                            counter: "bytes_transmitted",
                        },
                    )?;
                    bytes_erased += erased_bytes;

                    if erased_bytes > 0 {
                        match self.erasure {
                            ErasureHandling::Flag => {}
                            ErasureHandling::Zero => {
                                for (b, &e) in bytes.iter_mut().zip(erased.iter()) {
                                    if e {
                                        *b = 0;
                                    }
                                }
                            }
                            ErasureHandling::Drop => {
                                erasure_dropped += u64::from(plan.copies);
                                if self.collect_events {
                                    for c in 0..plan.copies {
                                        events.push(Event::ErasureDropped {
                                            payload: idx,
                                            copy_no: c,
                                        });
                                    }
                                }
                                continue;
                            }
                        }
                    }

                    for copy_no in 0..plan.copies {
                        let (delay, arrival) = packet_state.sample_survivor_delay(
                            &self.packet_model,
                            clock,
                            idx,
                            copy_no,
                        )?;
                        delay_count += 1;
                        delay_mean += (delay - delay_mean) / delay_count as f64;
                        delay_max = delay_max.max(delay);

                        let copy_bytes = if copy_no + 1 == plan.copies {
                            core::mem::take(&mut bytes)
                        } else {
                            bytes.clone()
                        };
                        let copy_erased = if copy_no + 1 == plan.copies {
                            core::mem::take(&mut erased)
                        } else {
                            erased.clone()
                        };
                        let rank = items.len();
                        items.push((
                            Delivered {
                                orig_index: idx,
                                copy_no,
                                bytes: copy_bytes,
                                erased: copy_erased,
                                delay,
                                arrival,
                                send_time: explicit_time,
                            },
                            rank,
                        ));
                    }
                }
                DuplicationMode::Retransmit => {
                    let extra = plan.copies - 1;
                    duplicates += u64::from(extra);
                    if self.collect_events {
                        for c in 1..plan.copies {
                            events.push(Event::PayloadDuplicated {
                                payload: idx,
                                copy_no: c,
                            });
                        }
                    }
                    for copy_no in 0..plan.copies {
                        if plan.dropped[usize::from(copy_no)] {
                            network_dropped += 1;
                            if self.collect_events {
                                events.push(Event::PayloadDropped {
                                    payload: idx,
                                    copy_no,
                                });
                            }
                            continue;
                        }
                        let (mut bytes, erased, flipped, erased_bytes) = bit_link
                            .corrupt_payload_msb(
                                bytes_in,
                                idx,
                                copy_no,
                                self.collect_events.then_some(&mut events),
                                &mut runs,
                            );
                        bits_transmitted = bits_transmitted.checked_add(payload_bits_len).ok_or(
                            ChannelError::CounterOverflow {
                                counter: "bits_transmitted",
                            },
                        )?;
                        bits_flipped += flipped;
                        bytes_transmitted = bytes_transmitted
                            .checked_add(payload_bytes_len)
                            .ok_or(ChannelError::CounterOverflow {
                                counter: "bytes_transmitted",
                            })?;
                        bytes_erased += erased_bytes;

                        if erased_bytes > 0 {
                            match self.erasure {
                                ErasureHandling::Flag => {}
                                ErasureHandling::Zero => {
                                    for (b, &e) in bytes.iter_mut().zip(erased.iter()) {
                                        if e {
                                            *b = 0;
                                        }
                                    }
                                }
                                ErasureHandling::Drop => {
                                    erasure_dropped += 1;
                                    if self.collect_events {
                                        events.push(Event::ErasureDropped {
                                            payload: idx,
                                            copy_no,
                                        });
                                    }
                                    continue;
                                }
                            }
                        }

                        let (delay, arrival) = packet_state.sample_survivor_delay(
                            &self.packet_model,
                            clock,
                            idx,
                            copy_no,
                        )?;
                        delay_count += 1;
                        delay_mean += (delay - delay_mean) / delay_count as f64;
                        delay_max = delay_max.max(delay);

                        let rank = items.len();
                        items.push((
                            Delivered {
                                orig_index: idx,
                                copy_no,
                                bytes,
                                erased,
                                delay,
                                arrival,
                                send_time: explicit_time,
                            },
                            rank,
                        ));
                    }
                }
            }
        }

        // All fallible steps succeeded: commit mutated channel state atomically.
        self.bit_link = bit_link;
        self.packet_state = packet_state;
        self.next_index = next_index_after;

        items.sort_by(|a, b| {
            a.0.arrival
                .total_cmp(&b.0.arrival)
                .then_with(|| a.0.orig_index.cmp(&b.0.orig_index))
                .then_with(|| a.0.copy_no.cmp(&b.0.copy_no))
        });

        let out_of_order_pairs = items.windows(2).filter(|w| w[0].1 > w[1].1).count() as u64;
        let max_displacement = items
            .iter()
            .enumerate()
            .map(|(sorted_pos, &(_, source_rank))| sorted_pos.abs_diff(source_rank) as u64)
            .max()
            .unwrap_or(0);

        let delivered: Vec<Delivered> = items.into_iter().map(|(d, _)| d).collect();

        runs.finish();
        let (error_runs, gap_runs) = if runs.saw_bits() {
            runs.snapshot()
        } else {
            Default::default()
        };

        let stats = Stats {
            inputs: count,
            attempts,
            duplicates,
            network_dropped,
            erasure_dropped,
            delivered: delivered.len() as u64,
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
            delay: DelayStats {
                count: delay_count,
                mean: (delay_count > 0).then_some(delay_mean),
                max: delay_max,
            },
            error_runs,
            gap_runs,
        };

        Ok(ChannelOutput::new(delivered, events, stats))
    }
}

/// Consuming builder for [`Channel`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ChannelBuilder {
    key: StreamKey,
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
    pub fn try_bit_memoryless(self, ber: f64, byte_erase: f64) -> Result<Self, ConfigError> {
        Ok(self.bit_channel(BitChannel::memoryless(ber, byte_erase)?))
    }

    /// Fallible Gilbert–Elliott bit channel.
    pub fn try_gilbert_elliott(self, params: GEParams) -> Result<Self, ConfigError> {
        Ok(self.bit_channel(BitChannel::gilbert_elliott(params)?))
    }

    /// Fallible Gilbert–Elliott channel fitted from target statistics.
    pub fn try_gilbert_elliott_from_stats(self, target: GETarget) -> Result<Self, ConfigError> {
        Ok(self.bit_channel(BitChannel::gilbert_elliott(GEParams::from_stats(target)?)?))
    }

    /// Memoryless bit channel convenience wrapper (panics on invalid parameters).
    ///
    /// # Panics
    /// Panics if `ber` or `byte_erase` lies outside `[0, 1]`.
    #[must_use]
    #[track_caller]
    pub fn bit_memoryless(self, ber: f64, byte_erase: f64) -> Self {
        self.try_bit_memoryless(ber, byte_erase)
            .expect("ChannelBuilder::bit_memoryless: invalid memoryless parameters")
    }

    /// Gilbert–Elliott bit channel convenience wrapper (panics on invalid parameters).
    ///
    /// # Panics
    /// Panics if any parameter in `params` lies outside `[0, 1]`.
    #[must_use]
    #[track_caller]
    pub fn gilbert_elliott(self, params: GEParams) -> Self {
        self.try_gilbert_elliott(params)
            .expect("ChannelBuilder::gilbert_elliott: invalid GE parameters")
    }

    /// Fitted Gilbert–Elliott convenience wrapper (panics on infeasible targets).
    ///
    /// # Panics
    /// Panics if `target` is infeasible or invalid.
    #[must_use]
    #[track_caller]
    pub fn gilbert_elliott_from_stats(self, target: GETarget) -> Self {
        self.try_gilbert_elliott_from_stats(target)
            .expect("ChannelBuilder::gilbert_elliott_from_stats: infeasible GE statistics target")
    }

    /// Set packet-delivery parameters.
    #[must_use]
    pub fn delivery(mut self, delivery: DeliveryParams) -> Self {
        self.delivery = delivery;
        self
    }

    /// Toggle opt-in event log collection (`false` by default).
    #[must_use]
    pub fn collect_events(mut self, enabled: bool) -> Self {
        self.collect_events = enabled;
        self
    }

    /// Set erased-byte handling policy.
    #[must_use]
    pub fn erasure(mut self, handling: ErasureHandling) -> Self {
        self.erasure = handling;
        self
    }

    /// Set the initial Markov-chain state policy for the bit channel.
    #[must_use]
    pub fn initial_state(mut self, initial: InitialState) -> Self {
        self.initial = initial;
        self
    }

    /// Validate all settings and build the [`Channel`].
    pub fn build(self) -> Result<Channel, ConfigError> {
        let bit_link = BitLink::new(self.bit, self.key, self.initial, ErasureUnit::Byte)?;
        let packet_model = CompiledPacketModel::compile(&self.delivery)?;
        let packet_state = PacketEngineState::new(&packet_model, self.key);
        Ok(Channel {
            bit_link,
            packet_model,
            packet_state,
            collect_events: self.collect_events,
            erasure: self.erasure,
            next_index: 0,
        })
    }
}
