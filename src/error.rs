//! Structured configuration and runtime error taxonomy for `wchannel`.
//!
//! All public error enums are `#[non_exhaustive]` and free of heap-allocated
//! error messages. Slice-length and workspace-geometry precondition violations
//! panic contextually via `#[track_caller]`.

use core::fmt;

/// Named stochastic model family referenced in [`ConfigError::InfeasibleTarget`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// Two-state Gilbert–Elliott bit channel.
    GilbertElliott,
    /// Partitioned-Markov Fritchman bit channel.
    Fritchman,
    /// Two-state packet-level Gilbert–Elliott loss model.
    PacketGe,
    /// One-sided correlated packet-loss model.
    CorrelatedLoss,
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Model::GilbertElliott => f.write_str("Gilbert-Elliott"),
            Model::Fritchman => f.write_str("Fritchman"),
            Model::PacketGe => f.write_str("packet Gilbert-Elliott"),
            Model::CorrelatedLoss => f.write_str("correlated packet loss"),
        }
    }
}

/// Reason a target specification or trace fit could not be satisfied.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitReason {
    /// Input trace contained no samples.
    EmptyTrace,
    /// Input trace contained zero error bits.
    NoErrors,
    /// Input trace contained zero clean bits.
    NoCleanBits,
    /// Requested state occupancy lies outside the attainable range.
    ImpossibleOccupancy,
    /// Requested emission rates conflict with the target BER or bounds.
    ImpossibleEmission,
    /// Requested run length or dwell length cannot be attained.
    ImpossibleRunLength,
    /// Derived transition probability fell outside the valid range.
    ImpossibleTransition,
    /// Equal good/bad emissions force a degenerate model inconsistent with target.
    DegenerateModel,
    /// Positive result underflowed or lost numerical identifiability in `f64`.
    Unrepresentable,
}

impl fmt::Display for FitReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitReason::EmptyTrace => f.write_str("empty input trace"),
            FitReason::NoErrors => f.write_str("trace contains no error bits"),
            FitReason::NoCleanBits => f.write_str("trace contains no clean bits"),
            FitReason::ImpossibleOccupancy => f.write_str("unattainable state occupancy"),
            FitReason::ImpossibleEmission => f.write_str("inconsistent emission rates"),
            FitReason::ImpossibleRunLength => f.write_str("unattainable mean run or dwell length"),
            FitReason::ImpossibleTransition => f.write_str("derived transition outside [0, 1]"),
            FitReason::DegenerateModel => {
                f.write_str("degenerate model cannot satisfy distinct target")
            }
            FitReason::Unrepresentable => {
                f.write_str("target parameters unrepresentable in floating point")
            }
        }
    }
}

/// Linear system solved during Markov chain initialization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveKind {
    /// Stationary balance solve `(P_C^T - I) pi = 0`, `sum(pi) = 1`.
    Stationary,
    /// Transient absorption solve `(I - Q) H = R`.
    Absorption,
}

impl fmt::Display for SolveKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveKind::Stationary => f.write_str("stationary"),
            SolveKind::Absorption => f.write_str("absorption"),
        }
    }
}

/// Numerical failure mode during Markov matrix compilation or linear solving.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericFailure {
    /// Zero or nonfinite row scale or pivot encountered during factorization.
    Singular,
    /// Augmented system exceeded the reciprocal condition bound.
    IllConditioned,
    /// Nonfinite intermediate or output entry encountered.
    NonFinite,
    /// Unscaled componentwise backward residual exceeded tolerance.
    ExcessiveResidual,
    /// Solved vector violated nonnegativity or normalization constraints.
    InvalidProbabilityVector,
    /// Positive transition entry underflowed to zero during row normalization.
    UnrepresentableTransition,
}

impl fmt::Display for NumericFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumericFailure::Singular => f.write_str("singular linear system"),
            NumericFailure::IllConditioned => f.write_str("ill-conditioned linear system"),
            NumericFailure::NonFinite => f.write_str("nonfinite numerical value"),
            NumericFailure::ExcessiveResidual => f.write_str("excessive balance residual"),
            NumericFailure::InvalidProbabilityVector => {
                f.write_str("invalid probability vector solution")
            }
            NumericFailure::UnrepresentableTransition => {
                f.write_str("positive transition underflowed during normalization")
            }
        }
    }
}

/// Configuration, model-fitting, SNR-scaling, or numerical linear-solve failure.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfigError {
    /// A probability parameter was nonfinite or outside `[0, 1]`.
    InvalidProbability {
        /// Parameter name.
        parameter: &'static str,
        /// Offending value.
        value: f64,
    },
    /// A non-probability numeric parameter violated its domain constraint.
    InvalidParameter {
        /// Parameter name.
        parameter: &'static str,
        /// Offending value.
        value: f64,
    },
    /// A Markov chain was constructed with zero states.
    EmptyChain,
    /// Transition matrix or state law dimensions did not match.
    MatrixShape {
        /// Row index when an individual row had the wrong length.
        row: Option<usize>,
        /// Expected row/column count.
        expected: usize,
        /// Observed length.
        actual: usize,
    },
    /// A transition matrix entry was nonfinite or outside `[0, 1]`.
    InvalidTransition {
        /// Source state row.
        row: usize,
        /// Destination state column.
        col: usize,
        /// Offending value.
        value: f64,
    },
    /// A transition matrix row did not sum to `1` within tolerance.
    InvalidRowSum {
        /// Source state row.
        row: usize,
        /// Computed row sum.
        sum: f64,
    },
    /// A per-state law probability was invalid.
    InvalidStateLaw {
        /// State index.
        state: usize,
        /// Parameter name (`"flip"` or `"erase"`).
        parameter: &'static str,
        /// Offending value.
        value: f64,
    },
    /// `InitialState::Fixed(index)` exceeded the chain's state count.
    InitialStateOutOfRange {
        /// Requested state index.
        index: usize,
        /// Total states in the chain.
        states: usize,
    },
    /// Symbol alphabet size `q` was less than `2`.
    InvalidAlphabet {
        /// Requested alphabet size.
        q: u128,
    },
    /// `dup_max_extra` exceeded the supported limit.
    InvalidCopyLimit {
        /// Requested extra-copy cap.
        extra: u8,
    },
    /// Requested model target or trace fit was infeasible.
    InfeasibleTarget {
        /// Target model family.
        model: Model,
        /// Specific infeasibility cause.
        reason: FitReason,
    },
    /// Linear solver or matrix normalization failed numerical checks.
    Numerical {
        /// Solve kind.
        solve: SolveKind,
        /// Failure cause.
        failure: NumericFailure,
    },
    /// Computed scale (`sigma` or `variance`) could not be represented cleanly.
    UnrepresentableScale {
        /// Parameter name.
        parameter: &'static str,
    },
    /// Attempted to change a fading generator's CSI error variance partway through a coherence block.
    ActiveBlockReconfiguration,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::InvalidProbability { parameter, value } => {
                write!(f, "probability `{parameter}` = {value} is outside [0, 1]")
            }
            ConfigError::InvalidParameter { parameter, value } => {
                write!(f, "invalid parameter `{parameter}` = {value}")
            }
            ConfigError::EmptyChain => f.write_str("Markov chain requires at least one state"),
            ConfigError::MatrixShape {
                row: Some(row),
                expected,
                actual,
            } => {
                write!(
                    f,
                    "transition row {row} has length {actual}, expected {expected}"
                )
            }
            ConfigError::MatrixShape {
                row: None,
                expected,
                actual,
            } => {
                write!(f, "expected {expected} transition rows, found {actual}")
            }
            ConfigError::InvalidTransition { row, col, value } => {
                write!(
                    f,
                    "transition[{row}][{col}] = {value} is not a valid probability"
                )
            }
            ConfigError::InvalidRowSum { row, sum } => {
                write!(f, "transition row {row} sums to {sum}, expected 1")
            }
            ConfigError::InvalidStateLaw {
                state,
                parameter,
                value,
            } => {
                write!(
                    f,
                    "state {state} law `{parameter}` = {value} is outside [0, 1]"
                )
            }
            ConfigError::InitialStateOutOfRange { index, states } => {
                write!(f, "initial state {index} out of range for {states} states")
            }
            ConfigError::InvalidAlphabet { q } => {
                write!(f, "invalid alphabet size q = {q}, expected q >= 2")
            }
            ConfigError::InvalidCopyLimit { extra } => {
                write!(f, "dup_max_extra = {extra} exceeds maximum 8")
            }
            ConfigError::InfeasibleTarget { model, reason } => {
                write!(f, "infeasible {model} target: {reason}")
            }
            ConfigError::Numerical { solve, failure } => {
                write!(f, "{solve} numerical failure: {failure}")
            }
            ConfigError::UnrepresentableScale { parameter } => {
                write!(f, "computed `{parameter}` is not representable")
            }
            ConfigError::ActiveBlockReconfiguration => {
                f.write_str("cannot change CSI error variance partway through a coherence block")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Runtime input validation, timing, overflow, or queue lifecycle failure.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChannelError {
    /// Unpacked binary input byte was neither `0` nor `1`.
    InvalidBit {
        /// Bit coordinate index.
        index: usize,
        /// Offending byte value.
        value: u8,
    },
    /// Input symbol exceeded `q - 1`.
    InvalidSymbol {
        /// Symbol coordinate index.
        index: usize,
        /// Offending symbol value.
        value: u128,
        /// Configured alphabet size.
        q: u128,
    },
    /// Configured `q - 1` does not fit in the chosen unsigned storage integer.
    AlphabetDoesNotFit {
        /// Configured alphabet size.
        q: u128,
        /// Bit width of storage type `T`.
        storage_bits: u32,
    },
    /// Caller-supplied floating-point sample or noise entry was nonfinite.
    NonFiniteSample {
        /// Sample index.
        index: usize,
        /// Offending sample value.
        value: f64,
    },
    /// Send timestamp or watermark was negative or nonfinite.
    InvalidTime {
        /// Parameter name.
        parameter: &'static str,
        /// Offending value.
        value: f64,
    },
    /// Packet was submitted at or before an already-closed queue watermark.
    LateSubmission {
        /// Requested send time.
        send_time: f64,
        /// Current closed watermark.
        watermark: f64,
    },
    /// Requested watermark moved backward relative to the previous watermark.
    WatermarkRegression {
        /// Previous watermark.
        previous: f64,
        /// Requested watermark.
        requested: f64,
    },
    /// Computed delay or arrival time overflowed finite `f64` bounds.
    TimeOverflow {
        /// Payload sequence index.
        seq: u64,
        /// Copy number (`0` for original).
        copy_no: u8,
    },
    /// Computed continuous observation overflowed finite float bounds.
    SampleOverflow {
        /// Sample index.
        index: usize,
    },
    /// Monotonic counter (`seq`, `orig_index`, or aggregate counter) overflowed `u64`.
    CounterOverflow {
        /// Counter name.
        counter: &'static str,
    },
    /// Queue was already closed by `drain_all`.
    QueueClosed,
    /// Caller-supplied packet copy plan violated copy numbering, count, or timing invariants.
    InvalidPlan {
        /// Offending plan entry index (or `0` for an empty/oversized plan slice).
        index: usize,
    },
}

impl fmt::Display for ChannelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChannelError::InvalidBit { index, value } => {
                write!(
                    f,
                    "unpacked bit at index {index} is {value}, expected 0 or 1"
                )
            }
            ChannelError::InvalidSymbol { index, value, q } => {
                write!(f, "symbol at index {index} is {value}, expected < {q}")
            }
            ChannelError::AlphabetDoesNotFit { q, storage_bits } => {
                write!(
                    f,
                    "alphabet size q = {q} does not fit in {storage_bits}-bit symbol storage"
                )
            }
            ChannelError::NonFiniteSample { index, value } => {
                write!(f, "nonfinite sample at index {index}: {value}")
            }
            ChannelError::InvalidTime { parameter, value } => {
                write!(f, "invalid time `{parameter}` = {value}")
            }
            ChannelError::LateSubmission {
                send_time,
                watermark,
            } => {
                write!(
                    f,
                    "late submission at send_time = {send_time} <= watermark {watermark}"
                )
            }
            ChannelError::WatermarkRegression {
                previous,
                requested,
            } => {
                write!(
                    f,
                    "watermark regression: requested {requested} < previous {previous}"
                )
            }
            ChannelError::TimeOverflow { seq, copy_no } => {
                write!(
                    f,
                    "delay or arrival time overflow for seq {seq}, copy {copy_no}"
                )
            }
            ChannelError::SampleOverflow { index } => {
                write!(f, "observation overflow at index {index}")
            }
            ChannelError::CounterOverflow { counter } => {
                write!(f, "counter `{counter}` overflowed u64")
            }
            ChannelError::QueueClosed => f.write_str("delivery queue is closed after drain_all"),
            ChannelError::InvalidPlan { index } => {
                write!(f, "invalid packet copy plan at index {index}")
            }
        }
    }
}

impl std::error::Error for ChannelError {}

/// Combined error type for helpers that validate both configuration scales and runtime samples.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    /// Configuration, parameter, or numerical validation error.
    Config(ConfigError),
    /// Runtime sample, input, timing, or queue error.
    Channel(ChannelError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Config(err) => err.fmt(f),
            Error::Channel(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Config(err) => Some(err),
            Error::Channel(err) => Some(err),
        }
    }
}

impl From<ConfigError> for Error {
    fn from(err: ConfigError) -> Self {
        Error::Config(err)
    }
}

impl From<ChannelError> for Error {
    fn from(err: ChannelError) -> Self {
        Error::Channel(err)
    }
}

#[track_caller]
pub(crate) fn check_len(op: &str, name: &str, actual: usize, expected: usize) {
    assert_eq!(
        actual, expected,
        "{op}: {name}.len() = {actual}, expected {expected}"
    );
}

pub(crate) fn check_prob(parameter: &'static str, v: f64) -> Result<f64, ConfigError> {
    if v.is_finite() && (0.0..=1.0).contains(&v) {
        Ok(if v == 0.0 { 0.0 } else { v })
    } else {
        Err(ConfigError::InvalidProbability {
            parameter,
            value: v,
        })
    }
}
