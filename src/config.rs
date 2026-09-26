//! Channel configuration: bit-channel laws, delivery params, jitter distributions,
//! and the [`ConfigError`](crate::ConfigError) taxonomy. All probabilities validate
//! to [0, 1]; transition matrices must be square with rows summing to 1.

use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Per-state bit-flip (`flip`) and byte-erasure (`erase`) probabilities.
#[non_exhaustive]
pub struct StateLaw {
    /// Bit-flip probability in this state.
    pub flip: f64,
    /// Byte-erasure probability at byte entry in this state.
    pub erase: f64,
}

impl StateLaw {
    /// Build a state law; validated on use.
    pub const fn new(flip: f64, erase: f64) -> Self {
        Self { flip, erase }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
/// Gilbert-Elliott parameters: transitions plus per-state laws.
pub struct GEParams {
    /// P(good → bad) per bit step.
    pub p_g2b: f64,
    /// P(bad → good) per bit step.
    pub p_b2g: f64,
    /// Bit-error rate in the good state.
    pub ber_good: f64,
    /// Bit-error rate in the bad state.
    pub ber_bad: f64,
    /// Byte-erasure rate in the good state.
    pub erase_good: f64,
    /// Byte-erasure rate in the bad state.
    pub erase_bad: f64,
}

#[derive(Debug, Clone, PartialEq)]
/// Bit-error / erasure channel: Markov transitions plus per-state laws.
#[non_exhaustive]
pub struct BitChannel {
    pub(crate) transitions: Vec<Vec<f64>>,
    pub(crate) laws: Vec<StateLaw>,
}

impl BitChannel {
    /// Single-state (memoryless) channel.
    pub fn memoryless(ber: f64, erase: f64) -> Result<Self, ConfigError> {
        checked("ber", ber)?;
        checked("erase", erase)?;
        Ok(Self {
            transitions: vec![vec![1.0]],
            laws: vec![StateLaw::new(ber, erase)],
        })
    }

    /// Two-state Gilbert-Elliott channel.
    pub fn gilbert_elliott(p: GEParams) -> Result<Self, ConfigError> {
        checked("p_g2b", p.p_g2b)?;
        checked("p_b2g", p.p_b2g)?;
        checked("ber_good", p.ber_good)?;
        checked("ber_bad", p.ber_bad)?;
        checked("erase_good", p.erase_good)?;
        checked("erase_bad", p.erase_bad)?;
        Ok(Self {
            transitions: vec![vec![1.0 - p.p_g2b, p.p_g2b], vec![p.p_b2g, 1.0 - p.p_b2g]],
            laws: vec![
                StateLaw::new(p.ber_good, p.erase_good),
                StateLaw::new(p.ber_bad, p.erase_bad),
            ],
        })
    }

    /// Generic N-state channel; transitions must be square with rows summing to 1.
    pub fn from_parts(
        transitions: Vec<Vec<f64>>,
        laws: Vec<StateLaw>,
    ) -> Result<Self, ConfigError> {
        let bc = Self { transitions, laws };
        bc.validate()?;
        Ok(bc)
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        let n = self.laws.len();
        if n == 0 {
            return Err(ConfigError::TransitionMatrix {
                reason: "at least one state is required".into(),
            });
        }
        if self.transitions.len() != n {
            return Err(ConfigError::TransitionMatrix {
                reason: format!(
                    "expected {n} transition rows, found {}",
                    self.transitions.len()
                ),
            });
        }
        for (row_idx, row) in self.transitions.iter().enumerate() {
            if row.len() != n {
                return Err(ConfigError::TransitionMatrix {
                    reason: format!(
                        "transition row {row_idx} has {} entries, expected {n}",
                        row.len()
                    ),
                });
            }
            let mut sum = 0.0;
            for (col_idx, &v) in row.iter().enumerate() {
                if !(0.0..=1.0).contains(&v) {
                    return Err(ConfigError::ProbabilityOutOfRange {
                        name: format!("transitions[{row_idx}][{col_idx}]"),
                        value: v,
                    });
                }
                sum += v;
            }
            if (sum - 1.0).abs() > 1e-9 {
                return Err(ConfigError::TransitionMatrix {
                    reason: format!("transition row {row_idx} sums to {sum}, expected 1"),
                });
            }
        }
        for (idx, law) in self.laws.iter().enumerate() {
            checked(&format!("laws[{idx}].flip"), law.flip)?;
            checked(&format!("laws[{idx}].erase"), law.erase)?;
        }
        Ok(())
    }

    /// Number of Markov states (laws and transition rows).
    pub fn num_states(&self) -> usize {
        self.laws.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
/// Delay jitter distribution. `Uniform` draws on [−j, j], `Normal` is N(0, σ = j),
/// `Pareto` is one-sided `(Pareto(1, α) − 1)·j`. Negative totals clamp to 0.
#[non_exhaustive]
pub enum JitterDist {
    #[default]
    /// Uniform draw on [−jitter, jitter].
    /// Uniform draw on [−jitter, jitter].
    Uniform,
    /// Normal draw with mean 0 and σ = jitter.
    Normal,
    /// One-sided heavy tail; requires `jitter > 0` and finite `alpha > 0`.
    Pareto {
        /// Pareto shape; must be finite and > 0.
        alpha: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Packet-delivery impairments. Drops/duplications apply per payload;
/// delay is `max(0, base_delay + jitter_draw)` and `arrival = clock + delay`.
pub struct DeliveryParams {
    /// Constant part of the delay; must be finite and ≥ 0.
    pub base_delay: f64,
    /// Jitter scale; finite, ≥ 0 (Pareto needs > 0).
    pub jitter: f64,
    /// Jitter distribution.
    pub dist: JitterDist,
    /// Per-payload drop probability.
    pub drop_prob: f64,
    /// Per-trial duplication probability (trials stop at first failure).
    pub dup_prob: f64,
    /// One-sided drop correlation in [0, 1): after a drop, the next payload
    /// repeats the drop with this probability instead of a fresh `drop_prob`
    /// coin. 0 = i.i.d. Long-run drop rate exceeds `drop_prob`.
    pub drop_corr: f64,
    /// Maximum extra copies per payload (0 = never duplicate). 1 preserves
    /// the original single-duplicate behavior; extras are Bernoulli(`dup_prob`)
    /// trials, so `dup_prob` keeps its per-trial meaning.
    pub dup_max_extra: u8,
}

impl Default for DeliveryParams {
    fn default() -> Self {
        Self {
            base_delay: 0.0,
            jitter: 0.0,
            dist: JitterDist::Uniform,
            drop_prob: 0.0,
            dup_prob: 0.0,
            drop_corr: 0.0,
            dup_max_extra: 1,
        }
    }
}

impl DeliveryParams {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        checked("drop_prob", self.drop_prob)?;
        checked("dup_prob", self.dup_prob)?;
        if !(0.0..1.0).contains(&self.drop_corr) {
            return Err(ConfigError::ProbabilityOutOfRange {
                name: "drop_corr".into(),
                value: self.drop_corr,
            });
        }
        if self.dup_max_extra > 8 {
            return Err(ConfigError::InvalidDelivery {
                reason: "dup_max_extra must be <= 8".into(),
            });
        }
        if !self.base_delay.is_finite() || self.base_delay < 0.0 {
            return Err(ConfigError::InvalidDelivery {
                reason: "base_delay must be finite and >= 0".into(),
            });
        }
        if !self.jitter.is_finite() || self.jitter < 0.0 {
            return Err(ConfigError::InvalidDelivery {
                reason: "jitter must be finite and >= 0".into(),
            });
        }
        if self.jitter > f64::MAX / 2.0 {
            return Err(ConfigError::InvalidDelivery {
                reason: "jitter must be <= f64::MAX / 2 (2 * jitter must be finite)".into(),
            });
        }
        if self.base_delay > f64::MAX / 2.0 {
            return Err(ConfigError::InvalidDelivery {
                reason: "base_delay must be <= f64::MAX / 2".into(),
            });
        }
        match self.dist {
            JitterDist::Pareto { alpha } => {
                if self.jitter <= 0.0 {
                    return Err(ConfigError::InvalidDelivery {
                        reason: "Pareto jitter must be > 0".into(),
                    });
                }
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(ConfigError::InvalidDelivery {
                        reason: "Pareto alpha must be finite and > 0".into(),
                    });
                }
            }
            JitterDist::Normal | JitterDist::Uniform => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Configuration or fitting failure.
#[non_exhaustive]
pub enum ConfigError {
    /// A probability lay outside [0, 1].
    /// A probability lay outside [0, 1].
    ProbabilityOutOfRange {
        /// Parameter name.
        name: String,
        /// Offending value.
        value: f64,
    },
    /// A transition matrix was malformed.
    /// A transition matrix was malformed.
    TransitionMatrix {
        /// What was wrong.
        reason: String,
    },
    /// `DeliveryParams` failed validation.
    /// `DeliveryParams` failed validation.
    InvalidDelivery {
        /// What was wrong.
        reason: String,
    },
    /// Requested GE/trace statistics are unattainable.
    /// Requested GE/trace statistics are unattainable.
    InfeasibleTarget {
        /// Why no model fits.
        reason: String,
    },
    /// `InitialState::Fixed(i)` exceeded the state count.
    /// `InitialState::Fixed(i)` exceeded the state count.
    InitialStateOutOfRange {
        /// Requested index.
        index: usize,
        /// Number of states.
        states: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::ProbabilityOutOfRange { name, value } => {
                write!(f, "probability `{name}` = {value} is outside [0, 1]")
            }
            ConfigError::TransitionMatrix { reason } => {
                write!(f, "invalid transition matrix: {reason}")
            }
            ConfigError::InvalidDelivery { reason } => {
                write!(f, "invalid delivery params: {reason}")
            }
            ConfigError::InfeasibleTarget { reason } => {
                write!(f, "infeasible GE statistics target: {reason}")
            }
            ConfigError::InitialStateOutOfRange { index, states } => {
                write!(f, "initial state {index} out of range for {states} states")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

pub(crate) fn checked(name: &str, v: f64) -> Result<f64, ConfigError> {
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(ConfigError::ProbabilityOutOfRange {
            name: name.into(),
            value: v,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ge(p_g2b: f64, p_b2g: f64, ber_good: f64, ber_bad: f64) -> GEParams {
        GEParams {
            p_g2b,
            p_b2g,
            ber_good,
            ber_bad,
            ..GEParams::default()
        }
    }

    #[test]
    fn memoryless_accepts_valid() {
        let bc = BitChannel::memoryless(0.01, 0.0).unwrap();
        assert_eq!(bc.num_states(), 1);
        assert_eq!(bc.laws[0], StateLaw::new(0.01, 0.0));
    }

    #[test]
    fn memoryless_rejects_invalid() {
        assert!(BitChannel::memoryless(-0.1, 0.0).is_err());
        assert!(BitChannel::memoryless(1.5, 0.0).is_err());
        assert!(BitChannel::memoryless(f64::NAN, 0.0).is_err());
    }

    #[test]
    fn gilbert_elliott_rows_stochastic() {
        let bc = BitChannel::gilbert_elliott(ge(0.3, 0.7, 0.001, 0.4)).unwrap();
        assert_eq!(bc.num_states(), 2);
        for row in &bc.transitions {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn from_parts_validates() {
        assert!(BitChannel::from_parts(vec![], vec![]).is_err());
        assert!(BitChannel::from_parts(vec![vec![0.5]], vec![StateLaw::new(0.0, 0.0); 2]).is_err());
        assert!(
            BitChannel::from_parts(vec![vec![0.5, 0.6]], vec![StateLaw::new(0.0, 0.0); 2]).is_err()
        );
        assert!(
            BitChannel::from_parts(vec![vec![2.0, -1.0]], vec![StateLaw::new(0.0, 0.0)]).is_err()
        );
        assert!(BitChannel::from_parts(vec![vec![1.0]], vec![StateLaw::new(0.0, 0.0)]).is_ok());
    }

    #[test]
    fn validation_rejects_bad_rows_and_ranges() {
        // Bad transition entry.
        assert!(BitChannel::from_parts(vec![vec![2.0]], vec![StateLaw::new(0.0, 0.0)]).is_err());
        // Delivery validation: each arm.
        for params in [
            DeliveryParams {
                drop_corr: 1.0,
                ..Default::default()
            },
            DeliveryParams {
                drop_corr: -0.1,
                ..Default::default()
            },
            DeliveryParams {
                dup_max_extra: 9,
                ..Default::default()
            },
            DeliveryParams {
                base_delay: -1.0,
                ..Default::default()
            },
            DeliveryParams {
                base_delay: f64::INFINITY,
                ..Default::default()
            },
            DeliveryParams {
                base_delay: f64::MAX,
                ..Default::default()
            },
            DeliveryParams {
                jitter: -1.0,
                ..Default::default()
            },
            DeliveryParams {
                jitter: f64::NAN,
                ..Default::default()
            },
            DeliveryParams {
                jitter: f64::MAX,
                ..Default::default()
            },
        ] {
            assert!(params.validate().is_err(), "{params:?}");
        }
        // Display impls render without panic.
        for e in [
            ConfigError::ProbabilityOutOfRange {
                name: "x".into(),
                value: 2.0,
            },
            ConfigError::TransitionMatrix { reason: "r".into() },
            ConfigError::InvalidDelivery { reason: "r".into() },
            ConfigError::InfeasibleTarget { reason: "r".into() },
            ConfigError::InitialStateOutOfRange {
                index: 3,
                states: 2,
            },
        ] {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn delivery_validation() {
        let ok = DeliveryParams {
            base_delay: 10.0,
            jitter: 1.0,
            dist: JitterDist::Pareto { alpha: 2.0 },
            drop_prob: 0.1,
            dup_prob: 0.1,
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
        assert!(
            DeliveryParams {
                dist: JitterDist::Pareto { alpha: 2.0 },
                jitter: 0.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            DeliveryParams {
                dist: JitterDist::Pareto { alpha: 0.0 },
                jitter: 1.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            DeliveryParams {
                base_delay: -1.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            DeliveryParams {
                drop_prob: 1.4,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            DeliveryParams {
                dist: JitterDist::Normal,
                jitter: 0.0,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn error_display_mentions_name() {
        let err = BitChannel::memoryless(2.0, 0.0).unwrap_err();
        assert!(err.to_string().contains("ber"));
    }
}
