//! Packet-level loss models, duplication modes, timing jitter, zero-allocation
//! [`PacketLink`], and chronological causal [`DeliveryQueue`].

use core::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use crate::channel::InitialState;
use crate::error::{ChannelError, ConfigError, FitReason, Model, check_prob};
use crate::rng::{Domain, SimRng, StreamKey};
use crate::sampler::{ExactProb, pareto_excess};
use crate::solver::{CompiledChain, sample_categorical_state};

/// Maximum extra copies permitted per payload (`dup_max_extra <= 8`).
pub const MAX_EXTRA_COPIES: u8 = 8;

/// How extra copies behave under [`DeliveryParams`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DuplicationMode {
    /// Clone the surviving corrupted payload and erasure mask across extra copies (`default`).
    #[default]
    NetworkCopy,
    /// Attempt `1 + extra` physical transmissions, each with independent drop and channel draws.
    Retransmit,
}

/// Delay jitter distribution (`Uniform`: `[-j, j]`, `Normal`: `N(0, j)`, `Pareto`: one-sided).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum JitterDist {
    /// Uniform draw on `[-jitter, jitter]`.
    #[default]
    Uniform,
    /// Normal draw with mean `0` and standard deviation `jitter`.
    Normal,
    /// One-sided heavy-tailed Pareto `(Pareto(1, alpha) - 1) * jitter`.
    Pareto {
        /// Shape parameter (`finite && > 0`).
        alpha: f64,
    },
}

/// Target statistics for a genuine two-state packet Gilbert–Elliott loss model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PacketGeParams {
    /// Stationary occupancy of the bad state (`0 < pi_bad < 1`).
    pub pi_bad: f64,
    /// Mean bad-state dwell length in packets (`finite && >= 1`).
    pub mean_bad_len: f64,
    /// Packet drop probability while in the good state.
    pub loss_good: f64,
    /// Packet drop probability while in the bad state.
    pub loss_bad: f64,
}

/// Explicit transitions and per-state drop laws for a packet Gilbert–Elliott process.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PacketGeTransitions {
    /// `P(good -> bad)` per attempted transmission.
    pub p_g2b: f64,
    /// `P(bad -> good)` per attempted transmission.
    pub p_b2g: f64,
    /// Packet drop probability in the good state.
    pub loss_good: f64,
    /// Packet drop probability in the bad state.
    pub loss_bad: f64,
}

/// Packet loss process configured on [`DeliveryParams`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum LossModel {
    /// Never drop packets at the network layer (0 RNG draws).
    #[default]
    None,
    /// Independent i.i.d. drop probability per network admission attempt.
    Independent {
        /// Drop probability in `[0, 1]`.
        probability: f64,
    },
    /// One-sided correlated drop process: `P(D_t | !D_{t-1}) = p`,
    /// `P(D_t | D_{t-1}) = c + (1 - c) * p`.
    Correlated {
        /// Fresh drop probability `p` after a non-dropped packet.
        fresh_probability: f64,
        /// Repeat conditional parameter `c` in `[0, 1)`.
        repeat_probability: f64,
    },
    /// Two-state packet-level Gilbert–Elliott Markov loss process.
    GilbertElliott(PacketGeTransitions),
}

impl LossModel {
    /// Construct an independent i.i.d. packet loss model.
    pub fn independent(probability: f64) -> Result<Self, ConfigError> {
        let p = check_prob("probability", probability)?;
        Ok(Self::Independent { probability: p })
    }

    /// Construct a calibrated correlated drop process matching `target_loss` (`lambda`)
    /// with conditional repeat parameter `drop_corr` (`c` in `[0, 1)`):
    /// `p = lambda * (1 - c) / ((1 - lambda) + lambda * (1 - c))`.
    pub fn from_stationary_loss(target_loss: f64, drop_corr: f64) -> Result<Self, ConfigError> {
        let lambda = check_prob("target_loss", target_loss)?;
        let c = check_prob("drop_corr", drop_corr)?;
        if c >= 1.0 {
            return Err(ConfigError::InvalidProbability {
                parameter: "drop_corr",
                value: drop_corr,
            });
        }
        if lambda == 0.0 {
            return Ok(Self::Correlated {
                fresh_probability: 0.0,
                repeat_probability: c,
            });
        }
        if lambda == 1.0 {
            return Ok(Self::Correlated {
                fresh_probability: 1.0,
                repeat_probability: c,
            });
        }
        let one_minus_c = 1.0 - c;
        let denom = (1.0 - lambda) + lambda * one_minus_c;
        let p = (lambda * one_minus_c) / denom;
        if p == 0.0 || !p.is_finite() {
            return Err(ConfigError::InfeasibleTarget {
                model: Model::CorrelatedLoss,
                reason: FitReason::Unrepresentable,
            });
        }
        Ok(Self::Correlated {
            fresh_probability: p,
            repeat_probability: c,
        })
    }

    /// Construct a genuine recurrent two-state packet Gilbert–Elliott model from
    /// bad-state occupancy `pi_bad` and mean dwell length `mean_bad_len`.
    pub fn gilbert_elliott(params: PacketGeParams) -> Result<Self, ConfigError> {
        let b = check_prob("pi_bad", params.pi_bad)?;
        if b <= 0.0 || b >= 1.0 {
            return Err(ConfigError::InfeasibleTarget {
                model: Model::PacketGe,
                reason: FitReason::ImpossibleOccupancy,
            });
        }
        let len = params.mean_bad_len;
        if !len.is_finite() || len < 1.0 {
            return Err(ConfigError::InfeasibleTarget {
                model: Model::PacketGe,
                reason: FitReason::ImpossibleRunLength,
            });
        }
        let loss_good = check_prob("loss_good", params.loss_good)?;
        let loss_bad = check_prob("loss_bad", params.loss_bad)?;

        let p_b2g = 1.0 / len;
        let p_g2b = (b / (1.0 - b)) * p_b2g;
        if !p_g2b.is_finite() || p_g2b > 1.0 {
            return Err(ConfigError::InfeasibleTarget {
                model: Model::PacketGe,
                reason: FitReason::ImpossibleTransition,
            });
        }
        if p_b2g == 0.0 || p_g2b == 0.0 {
            return Err(ConfigError::InfeasibleTarget {
                model: Model::PacketGe,
                reason: FitReason::Unrepresentable,
            });
        }
        Ok(Self::GilbertElliott(PacketGeTransitions {
            p_g2b,
            p_b2g,
            loss_good,
            loss_bad,
        }))
    }

    /// Construct from explicit two-state transitions and emission probabilities.
    pub fn from_transitions(params: PacketGeTransitions) -> Result<Self, ConfigError> {
        let p_g2b = check_prob("p_g2b", params.p_g2b)?;
        let p_b2g = check_prob("p_b2g", params.p_b2g)?;
        let loss_good = check_prob("loss_good", params.loss_good)?;
        let loss_bad = check_prob("loss_bad", params.loss_bad)?;
        Ok(Self::GilbertElliott(PacketGeTransitions {
            p_g2b,
            p_b2g,
            loss_good,
            loss_bad,
        }))
    }

    /// Analytical stationary packet-drop rate.
    ///
    /// For absorbing `p_g2b == 0 && p_b2g == 0`, returns `loss_good` (state `0` start).
    pub fn stationary_loss(&self) -> Result<f64, ConfigError> {
        match *self {
            LossModel::None => Ok(0.0),
            LossModel::Independent { probability } => check_prob("probability", probability),
            LossModel::Correlated {
                fresh_probability,
                repeat_probability,
            } => {
                let p = check_prob("fresh_probability", fresh_probability)?;
                let c = check_prob("repeat_probability", repeat_probability)?;
                if c >= 1.0 {
                    return Err(ConfigError::InvalidProbability {
                        parameter: "repeat_probability",
                        value: c,
                    });
                }
                if p == 0.0 {
                    return Ok(0.0);
                }
                let denom = (1.0 - p) * (1.0 - c) + p;
                Ok((p / denom).min(1.0))
            }
            LossModel::GilbertElliott(t) => {
                let p_g2b = check_prob("p_g2b", t.p_g2b)?;
                let p_b2g = check_prob("p_b2g", t.p_b2g)?;
                let lg = check_prob("loss_good", t.loss_good)?;
                let lb = check_prob("loss_bad", t.loss_bad)?;
                let sum = p_g2b + p_b2g;
                if sum == 0.0 {
                    Ok(lg)
                } else {
                    Ok((p_b2g * lg + p_g2b * lb) / sum)
                }
            }
        }
    }
}

/// Packet-delivery impairment configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeliveryParams {
    /// Network packet-loss model.
    pub loss: LossModel,
    /// Initial state policy for stateful packet-loss models (`Correlated`, `GilbertElliott`).
    pub initial: InitialState,
    /// Constant non-negative base delivery delay (`finite && >= 0`).
    pub base_delay: f64,
    /// Non-negative jitter scale (`finite && >= 0`; Pareto requires `> 0`).
    pub jitter: f64,
    /// Jitter probability distribution.
    pub dist: JitterDist,
    /// Per-trial truncated-geometric duplication probability `P(E >= k) = dup_prob^k`.
    pub dup_prob: f64,
    /// Maximum extra copies per payload (`<= MAX_EXTRA_COPIES = 8`).
    pub dup_max_extra: u8,
    /// Duplication behavior (`NetworkCopy` vs `Retransmit`).
    pub duplication: DuplicationMode,
}

impl Default for DeliveryParams {
    fn default() -> Self {
        Self {
            loss: LossModel::None,
            initial: InitialState::Stationary,
            base_delay: 0.0,
            jitter: 0.0,
            dist: JitterDist::Uniform,
            dup_prob: 0.0,
            dup_max_extra: 1,
            duplication: DuplicationMode::NetworkCopy,
        }
    }
}

impl DeliveryParams {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        let _ = self.loss.stationary_loss()?;
        let _ = check_prob("dup_prob", self.dup_prob)?;
        if self.dup_max_extra > MAX_EXTRA_COPIES {
            return Err(ConfigError::InvalidCopyLimit {
                extra: self.dup_max_extra,
            });
        }
        if !self.base_delay.is_finite() || self.base_delay < 0.0 {
            return Err(ConfigError::InvalidParameter {
                parameter: "base_delay",
                value: self.base_delay,
            });
        }
        if !self.jitter.is_finite() || self.jitter < 0.0 {
            return Err(ConfigError::InvalidParameter {
                parameter: "jitter",
                value: self.jitter,
            });
        }
        match self.dist {
            JitterDist::Uniform | JitterDist::Normal => {}
            JitterDist::Pareto { alpha } => {
                if self.jitter <= 0.0 {
                    return Err(ConfigError::InvalidParameter {
                        parameter: "jitter",
                        value: self.jitter,
                    });
                }
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(ConfigError::InvalidParameter {
                        parameter: "alpha",
                        value: alpha,
                    });
                }
            }
        }
        match self.loss {
            LossModel::None | LossModel::Independent { .. } => {
                if let InitialState::Fixed(idx) = self.initial {
                    if idx >= 1 {
                        return Err(ConfigError::InitialStateOutOfRange {
                            index: idx,
                            states: 1,
                        });
                    }
                }
            }
            LossModel::Correlated { .. } | LossModel::GilbertElliott(_) => {
                if let InitialState::Fixed(idx) = self.initial {
                    if idx >= 2 {
                        return Err(ConfigError::InitialStateOutOfRange {
                            index: idx,
                            states: 2,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum CompiledLoss {
    None,
    Independent(ExactProb),
    Correlated {
        fresh: ExactProb,
        repeat: ExactProb,
        stationary_loss: ExactProb,
    },
    GilbertElliott {
        chain: Arc<CompiledChain>,
        loss_probs: [ExactProb; 2],
        init_dist: Vec<f64>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledPacketModel {
    pub(crate) loss: CompiledLoss,
    pub(crate) initial: InitialState,
    pub(crate) base_delay: f64,
    pub(crate) jitter: f64,
    pub(crate) dist: JitterDist,
    pub(crate) dup_prob: ExactProb,
    pub(crate) dup_max_extra: u8,
    pub(crate) duplication: DuplicationMode,
}

impl CompiledPacketModel {
    pub(crate) fn compile(params: &DeliveryParams) -> Result<Self, ConfigError> {
        params.validate()?;
        let dup_prob = ExactProb::from_validated(if params.dup_prob == 0.0 {
            0.0
        } else {
            params.dup_prob
        });
        let loss = match params.loss {
            LossModel::None => CompiledLoss::None,
            LossModel::Independent { probability } => {
                CompiledLoss::Independent(ExactProb::from_validated(probability))
            }
            LossModel::Correlated {
                fresh_probability,
                repeat_probability,
            } => {
                let stat = params.loss.stationary_loss()?;
                CompiledLoss::Correlated {
                    fresh: ExactProb::from_validated(fresh_probability),
                    repeat: ExactProb::from_validated(repeat_probability),
                    stationary_loss: ExactProb::from_validated(stat),
                }
            }
            LossModel::GilbertElliott(t) => {
                let chain = CompiledChain::compile(
                    &[vec![1.0 - t.p_g2b, t.p_g2b], vec![t.p_b2g, 1.0 - t.p_b2g]],
                    2,
                )?;
                let init_dist = match params.initial {
                    InitialState::Zero => vec![1.0, 0.0],
                    InitialState::Fixed(i) => {
                        if i >= 2 {
                            return Err(ConfigError::InitialStateOutOfRange {
                                index: i,
                                states: 2,
                            });
                        }
                        let mut d = vec![0.0; 2];
                        d[i] = 1.0;
                        d
                    }
                    InitialState::Stationary => chain.stationary_from_zero()?,
                    InitialState::AbsorptionWeighted => chain.absorption_weighted_from_zero()?,
                };
                CompiledLoss::GilbertElliott {
                    chain: Arc::new(chain),
                    loss_probs: [
                        ExactProb::from_validated(t.loss_good),
                        ExactProb::from_validated(t.loss_bad),
                    ],
                    init_dist,
                }
            }
        };
        Ok(Self {
            loss,
            initial: params.initial,
            base_delay: normalize_zero(params.base_delay),
            jitter: normalize_zero(params.jitter),
            dist: params.dist,
            dup_prob,
            dup_max_extra: params.dup_max_extra,
            duplication: params.duplication,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PacketEngineState {
    prev_dropped: bool,
    ge_state: usize,
    trans_rng: SimRng,
    loss_rng: SimRng,
    dup_rng: SimRng,
    delay_rng: SimRng,
}

impl PacketEngineState {
    pub(crate) fn new(model: &CompiledPacketModel, key: StreamKey) -> Self {
        let mut init_rng = key.rng(Domain::PacketInitial);
        let (prev_dropped, ge_state) = match &model.loss {
            CompiledLoss::None | CompiledLoss::Independent(_) => (false, 0),
            CompiledLoss::Correlated {
                stationary_loss, ..
            } => {
                let d = match model.initial {
                    InitialState::Zero | InitialState::Fixed(0) => false,
                    InitialState::Fixed(1) => true,
                    InitialState::Fixed(_) => unreachable!("validated"),
                    InitialState::Stationary | InitialState::AbsorptionWeighted => {
                        stationary_loss.sample(&mut init_rng)
                    }
                };
                (d, usize::from(d))
            }
            CompiledLoss::GilbertElliott { init_dist, .. } => {
                let s = sample_categorical_state(init_dist, &mut init_rng);
                (false, s)
            }
        };
        Self {
            prev_dropped,
            ge_state,
            trans_rng: key.rng(Domain::PacketTransition),
            loss_rng: key.rng(Domain::PacketLoss),
            dup_rng: key.rng(Domain::PacketDuplication),
            delay_rng: key.rng(Domain::PacketDelay),
        }
    }

    fn draw_drop(&mut self, model: &CompiledPacketModel) -> bool {
        match &model.loss {
            CompiledLoss::None => false,
            CompiledLoss::Independent(p) => p.sample(&mut self.loss_rng),
            CompiledLoss::Correlated { fresh, repeat, .. } => {
                let drop = if self.prev_dropped && repeat.sample(&mut self.loss_rng) {
                    true
                } else {
                    fresh.sample(&mut self.loss_rng)
                };
                self.prev_dropped = drop;
                drop
            }
            CompiledLoss::GilbertElliott {
                chain, loss_probs, ..
            } => {
                let drop = loss_probs[self.ge_state].sample(&mut self.loss_rng);
                self.ge_state = chain.step(self.ge_state, &mut self.trans_rng);
                drop
            }
        }
    }

    fn draw_extra_copies(&mut self, model: &CompiledPacketModel) -> u8 {
        let max_extra = model.dup_max_extra;
        if max_extra == 0 {
            return 0;
        }
        match model.dup_prob {
            ExactProb::Zero => 0,
            ExactProb::One => max_extra,
            prob => {
                let mut extra = 0u8;
                for _ in 0..max_extra {
                    if prob.sample(&mut self.dup_rng) {
                        extra += 1;
                    } else {
                        break;
                    }
                }
                extra
            }
        }
    }

    pub(crate) fn plan_attempts(&mut self, model: &CompiledPacketModel) -> AttemptPlan {
        let mut plan = AttemptPlan {
            dropped: [false; 9],
            attempts: 0,
            copies: 0,
            network_dropped: 0,
        };
        match model.duplication {
            DuplicationMode::NetworkCopy => {
                if self.draw_drop(model) {
                    plan.attempts = 1;
                    plan.copies = 1;
                    plan.network_dropped = 1;
                    plan.dropped[0] = true;
                } else {
                    let extra = self.draw_extra_copies(model);
                    plan.attempts = 1;
                    plan.copies = 1 + extra;
                }
            }
            DuplicationMode::Retransmit => {
                let extra = self.draw_extra_copies(model);
                let total = 1 + extra;
                plan.attempts = total;
                plan.copies = total;
                for c in 0..usize::from(total) {
                    let drop = self.draw_drop(model);
                    plan.dropped[c] = drop;
                    if drop {
                        plan.network_dropped += 1;
                    }
                }
            }
        }
        plan
    }

    pub(crate) fn sample_survivor_delay(
        &mut self,
        model: &CompiledPacketModel,
        send_time: f64,
        seq: u64,
        copy_no: u8,
    ) -> Result<(f64, f64), ChannelError> {
        let excess = if model.jitter == 0.0 {
            0.0
        } else {
            match model.dist {
                JitterDist::Uniform => model.jitter * (2.0 * self.delay_rng.uniform_f64() - 1.0),
                JitterDist::Normal => model.jitter * self.delay_rng.standard_normal_f64(),
                JitterDist::Pareto { alpha } => {
                    pareto_excess(&mut self.delay_rng, model.jitter, alpha, seq, copy_no)?
                }
            }
        };
        if !excess.is_finite() {
            return Err(ChannelError::TimeOverflow { seq, copy_no });
        }
        let delay = normalize_zero((model.base_delay + excess).max(0.0));
        if !delay.is_finite() || send_time > f64::MAX - delay {
            return Err(ChannelError::TimeOverflow { seq, copy_no });
        }
        let arrival = send_time + delay;
        if !arrival.is_finite() {
            return Err(ChannelError::TimeOverflow { seq, copy_no });
        }
        Ok((delay, normalize_zero(arrival)))
    }
}

pub(crate) struct AttemptPlan {
    pub(crate) dropped: [bool; 9],
    pub(crate) attempts: u8,
    pub(crate) copies: u8,
    pub(crate) network_dropped: u8,
}

/// Realization of a single logical copy returned by [`PacketLink::sample_into`]
/// or constructed for [`DeliveryQueue::submit_plan`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct CopyPlan {
    /// Zero-based copy index (`0` = original).
    pub copy_no: u8,
    /// Whether this copy was dropped by the network loss model (`delay == 0.0, arrival == 0.0`).
    pub dropped: bool,
    /// Sampled nonnegative delay (`0.0` when dropped).
    pub delay: f64,
    /// Computed arrival time (`send_time + delay`, or `0.0` when dropped).
    pub arrival: f64,
}

impl CopyPlan {
    /// Construct a delivered copy plan at `send_time` with nonnegative finite `delay`.
    ///
    /// Computes `arrival = send_time + delay`, returning [`ChannelError::InvalidTime`]
    /// for negative/nonfinite inputs or [`ChannelError::TimeOverflow`] if `arrival` overflows.
    pub fn delivered(copy_no: u8, send_time: f64, delay: f64) -> Result<Self, ChannelError> {
        let send_time = validate_nonneg_time("send_time", send_time)?;
        let delay = validate_nonneg_time("delay", delay)?;
        let arrival = normalize_zero(send_time + delay);
        if !arrival.is_finite() {
            return Err(ChannelError::TimeOverflow { seq: 0, copy_no });
        }
        Ok(Self {
            copy_no,
            dropped: false,
            delay,
            arrival,
        })
    }

    /// Construct a dropped copy plan (`delay == 0.0`, `arrival == 0.0`).
    #[must_use]
    pub const fn dropped(copy_no: u8) -> Self {
        Self {
            copy_no,
            dropped: true,
            delay: 0.0,
            arrival: 0.0,
        }
    }
}

/// Counts summarizing one [`PacketLink::sample_into`] realization.
///
/// The valid prefix of `copies` written by `sample_into` is `copies[..counts.copies as usize]`,
/// containing `counts.copies - counts.network_dropped` surviving deliveries.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PacketCounts {
    /// Physical network attempts (`1` for `NetworkCopy`, `copies` for `Retransmit`).
    pub attempts: u8,
    /// Number of populated [`CopyPlan`] entries in the output prefix (`>= 1`).
    pub copies: u8,
    /// Dropped entries among `plans[..copies]`.
    pub network_dropped: u8,
}

/// Zero-allocation packet-only loss, duplication, and delay simulator.
#[derive(Clone, Debug)]
pub struct PacketLink {
    pub(crate) model: CompiledPacketModel,
    pub(crate) state: PacketEngineState,
    seq: u64,
}

impl PacketLink {
    /// Construct a packet-only channel realization from `params`.
    pub fn new(key: StreamKey, params: DeliveryParams) -> Result<Self, ConfigError> {
        let model = CompiledPacketModel::compile(&params)?;
        let state = PacketEngineState::new(&model, key);
        Ok(Self {
            model,
            state,
            seq: 0,
        })
    }

    /// Current packet-loss Markov state (`0` for stateless/none, `0 | 1` for correlated/GE).
    #[must_use]
    pub const fn loss_state(&self) -> usize {
        self.state.ge_state
    }

    /// Realize drop, duplication, and delivery times for one packet submitted at `send_time`
    /// without allocating.
    ///
    /// On error (`InvalidTime`, `TimeOverflow`, or `CounterOverflow`), all mutable
    /// link state and RNGs remain rolled back to their pre-call state.
    ///
    /// # Panics
    /// Panics if `copies.len() < 1 + usize::from(params.dup_max_extra)`.
    #[track_caller]
    pub fn sample_into(
        &mut self,
        send_time: f64,
        copies: &mut [CopyPlan],
    ) -> Result<PacketCounts, ChannelError> {
        let required = 1 + usize::from(self.model.dup_max_extra);
        assert!(
            copies.len() >= required,
            "PacketLink::sample_into: copies.len() = {}, expected >= {required}",
            copies.len()
        );
        let send_time = validate_nonneg_time("send_time", send_time)?;
        let next_seq = self
            .seq
            .checked_add(1)
            .ok_or(ChannelError::CounterOverflow { counter: "seq" })?;

        let mut staged = self.state.clone();
        let mut local = [CopyPlan::default(); 9];
        let plan = staged.plan_attempts(&self.model);
        for (c, slot) in local.iter_mut().enumerate().take(usize::from(plan.copies)) {
            let copy_no = c as u8;
            if plan.dropped[c] {
                *slot = CopyPlan {
                    copy_no,
                    dropped: true,
                    delay: 0.0,
                    arrival: 0.0,
                };
            } else {
                let (delay, arrival) =
                    staged.sample_survivor_delay(&self.model, send_time, self.seq, copy_no)?;
                *slot = CopyPlan {
                    copy_no,
                    dropped: false,
                    delay,
                    arrival,
                };
            }
        }

        let count = usize::from(plan.copies);
        copies[..count].copy_from_slice(&local[..count]);
        self.state = staged;
        self.seq = next_seq;
        Ok(PacketCounts {
            attempts: plan.attempts,
            copies: plan.copies,
            network_dropped: plan.network_dropped,
        })
    }
}

/// Delivered packet metadata and shared payload emitted by [`DeliveryQueue`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Arrival<T> {
    /// Monotonic submission sequence number.
    pub seq: u64,
    /// Copy number (`0` = original).
    pub copy_no: u8,
    /// Submission send timestamp.
    pub send_time: f64,
    /// Sampled nonnegative delay.
    pub delay: f64,
    /// Computed arrival timestamp (`send_time + delay`).
    pub arrival: f64,
    /// Shared immutable payload (`Arc` prevents duplicate cloning conflicts).
    pub payload: Arc<T>,
}

#[derive(Clone, Copy, Debug)]
struct OrdTime(f64);

impl PartialEq for OrdTime {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrdTime {}

impl PartialOrd for OrdTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdTime {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

struct PendingItem<T> {
    send_time: OrdTime,
    seq: u64,
    payload: Arc<T>,
}

impl<T> Clone for PendingItem<T> {
    fn clone(&self) -> Self {
        Self {
            send_time: self.send_time,
            seq: self.seq,
            payload: Arc::clone(&self.payload),
        }
    }
}

impl<T> PartialEq for PendingItem<T> {
    fn eq(&self, other: &Self) -> bool {
        self.send_time == other.send_time && self.seq == other.seq
    }
}

impl<T> Eq for PendingItem<T> {}

impl<T> PartialOrd for PendingItem<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for PendingItem<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.send_time
            .cmp(&other.send_time)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

struct ReadyItem<T> {
    arrival: OrdTime,
    seq: u64,
    copy_no: u8,
    send_time: f64,
    delay: f64,
    payload: Arc<T>,
}

impl<T> Clone for ReadyItem<T> {
    fn clone(&self) -> Self {
        Self {
            arrival: self.arrival,
            seq: self.seq,
            copy_no: self.copy_no,
            send_time: self.send_time,
            delay: self.delay,
            payload: Arc::clone(&self.payload),
        }
    }
}

impl<T> PartialEq for ReadyItem<T> {
    fn eq(&self, other: &Self) -> bool {
        self.arrival == other.arrival && self.seq == other.seq && self.copy_no == other.copy_no
    }
}

impl<T> Eq for ReadyItem<T> {}

impl<T> PartialOrd for ReadyItem<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for ReadyItem<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.arrival
            .cmp(&other.arrival)
            .then_with(|| self.seq.cmp(&other.seq))
            .then_with(|| self.copy_no.cmp(&other.copy_no))
    }
}

/// Chronological cross-call causal packet delivery queue.
///
/// Defers stochastic realization until a submission's `send_time` becomes due
/// under [`advance_to`](DeliveryQueue::advance_to) / [`drain_all`](DeliveryQueue::drain_all),
/// ensuring future scheduled retransmissions never evolve packet Markov state out of
/// chronological transmission order.
///
/// `Clone` performs an in-process simulation-state snapshot sharing immutable `Arc<T>`
/// payloads without requiring `T: Clone` (heap structures are cloned).
pub struct DeliveryQueue<T> {
    link: PacketLink,
    pending: BinaryHeap<Reverse<PendingItem<T>>>,
    ready: BinaryHeap<Reverse<ReadyItem<T>>>,
    watermark: Option<f64>,
    next_seq: u64,
    closed: bool,
}

impl<T> Clone for DeliveryQueue<T> {
    fn clone(&self) -> Self {
        Self {
            link: self.link.clone(),
            pending: self.pending.clone(),
            ready: self.ready.clone(),
            watermark: self.watermark,
            next_seq: self.next_seq,
            closed: self.closed,
        }
    }
}

impl<T> DeliveryQueue<T> {
    /// Construct a causal delivery queue with default initial capacity.
    pub fn new(key: StreamKey, params: DeliveryParams) -> Result<Self, ConfigError> {
        Self::with_capacity(key, params, 0)
    }

    /// Construct a causal delivery queue preallocating heap space for `capacity` pending items.
    pub fn with_capacity(
        key: StreamKey,
        params: DeliveryParams,
        capacity: usize,
    ) -> Result<Self, ConfigError> {
        let link = PacketLink::new(key, params)?;
        Ok(Self {
            link,
            pending: BinaryHeap::with_capacity(capacity),
            ready: BinaryHeap::with_capacity(capacity),
            watermark: None,
            next_seq: 0,
            closed: false,
        })
    }

    /// Schedule `payload` for transmission at `send_time`, returning its monotonic `seq`.
    ///
    /// Rejects nonfinite or negative `send_time` (`InvalidTime`), times `<= watermark`
    /// (`LateSubmission`), or submissions after [`drain_all`](DeliveryQueue::drain_all) (`QueueClosed`).
    pub fn submit(&mut self, payload: T, send_time: f64) -> Result<u64, ChannelError> {
        if self.closed {
            return Err(ChannelError::QueueClosed);
        }
        let send_time = validate_nonneg_time("send_time", send_time)?;
        if let Some(w) = self.watermark {
            if send_time <= w {
                return Err(ChannelError::LateSubmission {
                    send_time,
                    watermark: w,
                });
            }
        }
        let seq = self.next_seq;
        let next = self
            .next_seq
            .checked_add(1)
            .ok_or(ChannelError::CounterOverflow { counter: "seq" })?;
        self.next_seq = next;
        self.pending.push(Reverse(PendingItem {
            send_time: OrdTime(send_time),
            seq,
            payload: Arc::new(payload),
        }));
        Ok(seq)
    }

    /// Submit `payload` at `send_time` with caller-prescribed copy realizations `plans`,
    /// returning its monotonic `seq`.
    ///
    /// Enforces queue closure, `send_time` validity, causal `send_time > watermark`, and
    /// copy-plan invariants (nonempty, `<= 1 + MAX_EXTRA_COPIES`, contiguous `copy_no == 0..len`,
    /// `dropped => delay == 0.0 && arrival == 0.0`, `!dropped => delay >= 0.0 && arrival == send_time + delay`)
    /// transactionally before mutating queue state. Prescribed submissions consume zero stochastic
    /// RNG draws and perform zero packet Markov state transitions.
    pub fn submit_plan(
        &mut self,
        payload: T,
        send_time: f64,
        plans: &[CopyPlan],
    ) -> Result<u64, ChannelError> {
        if self.closed {
            return Err(ChannelError::QueueClosed);
        }
        let send_time = validate_nonneg_time("send_time", send_time)?;
        if let Some(w) = self.watermark {
            if send_time <= w {
                return Err(ChannelError::LateSubmission {
                    send_time,
                    watermark: w,
                });
            }
        }
        if plans.is_empty() || plans.len() > 1 + usize::from(MAX_EXTRA_COPIES) {
            return Err(ChannelError::InvalidPlan { index: 0 });
        }
        for (index, plan) in plans.iter().enumerate() {
            if usize::from(plan.copy_no) != index {
                return Err(ChannelError::InvalidPlan { index });
            }
            if plan.dropped {
                if plan.delay != 0.0 || plan.arrival != 0.0 {
                    return Err(ChannelError::InvalidPlan { index });
                }
            } else {
                if !plan.delay.is_finite() || plan.delay < 0.0 || !plan.arrival.is_finite() {
                    return Err(ChannelError::InvalidPlan { index });
                }
                let expected = normalize_zero(send_time + plan.delay);
                if !expected.is_finite() || normalize_zero(plan.arrival) != expected {
                    return Err(ChannelError::InvalidPlan { index });
                }
            }
        }
        let seq = self.next_seq;
        let next = self
            .next_seq
            .checked_add(1)
            .ok_or(ChannelError::CounterOverflow { counter: "seq" })?;
        self.next_seq = next;

        let shared = Arc::new(payload);
        for plan in plans {
            if !plan.dropped {
                self.ready.push(Reverse(ReadyItem {
                    arrival: OrdTime(normalize_zero(plan.arrival)),
                    seq,
                    copy_no: plan.copy_no,
                    send_time,
                    delay: normalize_zero(plan.delay),
                    payload: Arc::clone(&shared),
                }));
            }
        }
        Ok(seq)
    }

    /// Advance the causal clock to `watermark`, realizing all pending items with `send_time <= watermark`
    /// in chronological `(send_time, seq)` order.
    ///
    /// On error (`InvalidTime`, `WatermarkRegression`, `TimeOverflow`, `QueueClosed`),
    /// restores all pending items and rolls back link state and watermark cleanly.
    pub fn advance_to(&mut self, watermark: f64) -> Result<(), ChannelError> {
        if self.closed {
            return Err(ChannelError::QueueClosed);
        }
        let watermark = validate_nonneg_time("watermark", watermark)?;
        if let Some(prev) = self.watermark {
            if watermark < prev {
                return Err(ChannelError::WatermarkRegression {
                    previous: prev,
                    requested: watermark,
                });
            }
            if watermark == prev {
                return Ok(());
            }
        }

        let mut due = Vec::new();
        while let Some(Reverse(top)) = self.pending.peek() {
            if top.send_time.0 <= watermark {
                due.push(self.pending.pop().expect("peeked").0);
            } else {
                break;
            }
        }

        let mut staged_state = self.link.state.clone();
        let mut staged_ready = Vec::new();
        for item in &due {
            let plan = staged_state.plan_attempts(&self.link.model);
            for (c, &dropped) in plan
                .dropped
                .iter()
                .enumerate()
                .take(usize::from(plan.copies))
            {
                if !dropped {
                    let copy_no = c as u8;
                    match staged_state.sample_survivor_delay(
                        &self.link.model,
                        item.send_time.0,
                        item.seq,
                        copy_no,
                    ) {
                        Ok((delay, arrival)) => {
                            staged_ready.push(Reverse(ReadyItem {
                                arrival: OrdTime(arrival),
                                seq: item.seq,
                                copy_no,
                                send_time: item.send_time.0,
                                delay,
                                payload: Arc::clone(&item.payload),
                            }));
                        }
                        Err(err) => {
                            for back in due {
                                self.pending.push(Reverse(back));
                            }
                            return Err(err);
                        }
                    }
                }
            }
        }

        self.link.state = staged_state;
        for ready_item in staged_ready {
            self.ready.push(ready_item);
        }
        self.watermark = Some(watermark);
        Ok(())
    }

    /// Pop the next ready delivery whose `arrival <= watermark`, ordered by `(arrival, seq, copy_no)`.
    ///
    /// Before the first [`advance_to`](DeliveryQueue::advance_to) (or `drain_all`), returns `None`.
    pub fn pop_ready(&mut self) -> Option<Arrival<T>> {
        let w = if self.closed {
            f64::INFINITY
        } else {
            self.watermark?
        };
        let top = self.ready.peek()?;
        if top.0.arrival.0 <= w {
            let item = self.ready.pop().expect("peeked").0;
            Some(Arrival {
                seq: item.seq,
                copy_no: item.copy_no,
                send_time: item.send_time,
                delay: item.delay,
                arrival: item.arrival.0,
                payload: item.payload,
            })
        } else {
            None
        }
    }

    /// Advance cleanly to `watermark` and invoke `emit` on every delivery arriving `<= watermark`.
    ///
    /// If advancing fails, restores queue state and invokes `emit` zero times.
    pub fn release_through(
        &mut self,
        watermark: f64,
        mut emit: impl FnMut(Arrival<T>),
    ) -> Result<(), ChannelError> {
        self.advance_to(watermark)?;
        while let Some(arrival) = self.pop_ready() {
            emit(arrival);
        }
        Ok(())
    }

    /// Realize all remaining pending transmissions in chronological order, emit every
    /// arrival in global `(arrival, seq, copy_no)` order, and close the queue.
    ///
    /// If any realization overflows, restores all pending items without closing the queue
    /// or invoking `emit`.
    pub fn drain_all(&mut self, mut emit: impl FnMut(Arrival<T>)) -> Result<(), ChannelError> {
        if self.closed {
            return Err(ChannelError::QueueClosed);
        }
        let mut due = Vec::with_capacity(self.pending.len());
        while let Some(Reverse(item)) = self.pending.pop() {
            due.push(item);
        }

        let mut staged_state = self.link.state.clone();
        let mut staged_ready = Vec::new();
        for item in &due {
            let plan = staged_state.plan_attempts(&self.link.model);
            for (c, &dropped) in plan
                .dropped
                .iter()
                .enumerate()
                .take(usize::from(plan.copies))
            {
                if !dropped {
                    let copy_no = c as u8;
                    match staged_state.sample_survivor_delay(
                        &self.link.model,
                        item.send_time.0,
                        item.seq,
                        copy_no,
                    ) {
                        Ok((delay, arrival)) => {
                            staged_ready.push(Reverse(ReadyItem {
                                arrival: OrdTime(arrival),
                                seq: item.seq,
                                copy_no,
                                send_time: item.send_time.0,
                                delay,
                                payload: Arc::clone(&item.payload),
                            }));
                        }
                        Err(err) => {
                            for back in due {
                                self.pending.push(Reverse(back));
                            }
                            return Err(err);
                        }
                    }
                }
            }
        }

        self.link.state = staged_state;
        for ready_item in staged_ready {
            self.ready.push(ready_item);
        }
        self.closed = true;
        while let Some(Reverse(item)) = self.ready.pop() {
            emit(Arrival {
                seq: item.seq,
                copy_no: item.copy_no,
                send_time: item.send_time,
                delay: item.delay,
                arrival: item.arrival.0,
                payload: item.payload,
            });
        }
        Ok(())
    }

    /// Current closed watermark, or `None` if [`advance_to`](DeliveryQueue::advance_to) has not run.
    #[must_use]
    pub const fn watermark(&self) -> Option<f64> {
        self.watermark
    }

    /// Total pending + unreleased-arrival items still held inside the queue.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending.len() + self.ready.len()
    }

    /// Whether no pending transmissions or unreleased arrivals remain in the queue.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty() && self.ready.is_empty()
    }
}

#[inline]
pub(crate) fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

pub(crate) fn validate_nonneg_time(parameter: &'static str, v: f64) -> Result<f64, ChannelError> {
    if v.is_finite() && v >= 0.0 {
        Ok(normalize_zero(v))
    } else {
        Err(ChannelError::InvalidTime {
            parameter,
            value: v,
        })
    }
}
