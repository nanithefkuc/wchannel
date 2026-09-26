//! Fritchman partitioned-Markov channels and trace fitting.
//!
//! Fritchman's model: K good states (error-free) plus one bad state
//! (errors with probability `h`). Good states never transition among
//! themselves; all inter-group transitions go through the bad state, which
//! may self-loop (`p_stay_bad`) so error bursts are geometric.
//!
//! `fit_fritchman1` estimates the single-good-state (i.e. Gilbert with
//! `ber_good = 0` and no erasures) parameters from a binary error trace via
//! moment matching: stationary bad fraction, mean error run, mean gap run.

use crate::config::{BitChannel, ConfigError, GEParams, StateLaw};

/// Build a Fritchman channel with `k_good` error-free states and one error
/// state with bit-error rate `ber_bad`.
///
/// `p_exit[i]` = P(good\[i\] → bad); `p_stay_bad` = P(bad → bad) (error-burst
/// continuation); `p_return[i]` = P(bad → good\[i\] | leaving bad), must sum
/// to 1 across `i`. With `k_good == 1` this is exactly a clean-good Gilbert
/// channel, so `fit_fritchman1` results are expressible here.
pub fn fritchman(
    k_good: usize,
    p_exit: &[f64],
    p_stay_bad: f64,
    p_return: &[f64],
    ber_bad: f64,
) -> Result<BitChannel, ConfigError> {
    if k_good == 0 || p_exit.len() != k_good || p_return.len() != k_good {
        return Err(ConfigError::TransitionMatrix {
            reason: format!(
                "fritchman needs {k_good} p_exit and p_return entries, got {} and {}",
                p_exit.len(),
                p_return.len()
            ),
        });
    }
    let ret_sum: f64 = p_return.iter().sum();
    if (ret_sum - 1.0).abs() > 1e-9 {
        return Err(ConfigError::TransitionMatrix {
            reason: format!("p_return sums to {ret_sum}, expected 1"),
        });
    }
    let n = k_good + 1;
    let mut transitions = vec![vec![0.0; n]; n];
    if !(0.0..=1.0).contains(&p_stay_bad) {
        return Err(ConfigError::ProbabilityOutOfRange {
            name: "p_stay_bad".into(),
            value: p_stay_bad,
        });
    }
    if !(0.0..=1.0).contains(&ber_bad) {
        return Err(ConfigError::ProbabilityOutOfRange {
            name: "ber_bad".into(),
            value: ber_bad,
        });
    }
    for i in 0..k_good {
        if !(0.0..=1.0).contains(&p_exit[i]) || !(0.0..=1.0).contains(&p_return[i]) {
            return Err(ConfigError::ProbabilityOutOfRange {
                name: format!("fritchman[{i}]"),
                value: if !(0.0..=1.0).contains(&p_exit[i]) {
                    p_exit[i]
                } else {
                    p_return[i]
                },
            });
        }
        transitions[i][i] = 1.0 - p_exit[i];
        transitions[i][k_good] = p_exit[i];
        transitions[k_good][i] = (1.0 - p_stay_bad) * p_return[i];
    }
    transitions[k_good][k_good] = p_stay_bad;
    let mut laws = vec![StateLaw::new(0.0, 0.0); k_good];
    laws.push(StateLaw::new(ber_bad, 0.0));
    BitChannel::from_parts(transitions, laws)
}

/// Fit a single-good-state Fritchman (clean-good Gilbert) model from a
/// binary error trace (`true` = bit errored) with **known** bad-state BER
/// `ber_bad`, via moment matching.
///
/// Error runs are geometric with continuation `rho * ber_bad`
/// (`rho = 1 - p_b2g`), so the error-run mean identifies `rho`; the
/// empirical error fraction identifies `pi_bad` via
/// `pi_err = pi_state * ber_bad`. Gap-run mean cross-checks the solution.
/// Returns `(GEParams, pi_state)`: the fitted params and the stationary
/// bad-state fraction. Requires at least one error and one gap.
pub fn fit_fritchman1(trace: &[bool], ber_bad: f64) -> Result<(GEParams, f64), ConfigError> {
    if !(0.0..=1.0).contains(&ber_bad) || ber_bad == 0.0 {
        return Err(ConfigError::InfeasibleTarget {
            reason: "ber_bad must lie in (0, 1]".into(),
        });
    }
    if trace.is_empty() {
        return Err(ConfigError::InfeasibleTarget {
            reason: "empty error trace".into(),
        });
    }
    let n_err = trace.iter().filter(|b| **b).count();
    if n_err == 0 || n_err == trace.len() {
        return Err(ConfigError::InfeasibleTarget {
            reason: "trace needs both errors and clean bits".into(),
        });
    }
    let pi_bad = n_err as f64 / trace.len() as f64;
    let mut err_runs = Vec::new();
    let mut gap_runs = Vec::new();
    let mut cur_err = 0u32;
    let mut cur_gap = 0u32;
    for &b in trace {
        if b {
            if cur_gap > 0 {
                gap_runs.push(cur_gap);
                cur_gap = 0;
            }
            cur_err += 1;
        } else {
            if cur_err > 0 {
                err_runs.push(cur_err);
                cur_err = 0;
            }
            cur_gap += 1;
        }
    }
    if cur_err > 0 {
        err_runs.push(cur_err);
    }
    if cur_gap > 0 {
        gap_runs.push(cur_gap);
    }
    // The leading edge run is censored (its start is unobserved); drop it
    // when it shares its type with the trailing edge and a second
    // observation of that type exists. The trailing run stays, matching
    // RunTracker's error-flush / gap-censor convention.
    if trace[0] == trace[trace.len() - 1] && err_runs.len() > 1 && gap_runs.len() > 1 {
        if trace[0] {
            err_runs.remove(0);
        } else {
            gap_runs.remove(0);
        }
    }
    let mean = |rs: &[u32]| f64::from(rs.iter().sum::<u32>()) / rs.len() as f64;
    let mean_err = mean(&err_runs);
    let mean_gap = mean(&gap_runs);
    let pi_state = pi_bad / ber_bad;
    if pi_state >= 1.0 {
        return Err(ConfigError::InfeasibleTarget {
            reason: format!(
                "error fraction {pi_bad:.4} exceeds ber_bad {ber_bad}: no clean-good model"
            ),
        });
    }
    let rho = (1.0 - 1.0 / mean_err) / ber_bad;
    if !(0.0..1.0).contains(&rho) {
        return Err(ConfigError::InfeasibleTarget {
            reason: format!("error-run mean {mean_err:.2} implies invalid rho {rho:.4}"),
        });
    }
    let p_b2g = 1.0 - rho;
    let p_g2b = pi_state * p_b2g / (1.0 - pi_state);
    // Model gap mean: errors occupy fraction pi_bad of bits, and each error
    // run has `mean_err` errors, so gaps complete at rate
    // pi_bad / mean_err per clean bit: mean_gap = (1 - pi_bad) * mean_err / pi_bad.
    let mean_gap_model = (1.0 - pi_bad) * mean_err / pi_bad;
    if (mean_gap - mean_gap_model).abs() / mean_gap_model > 0.5 {
        return Err(ConfigError::InfeasibleTarget {
            reason: format!(
                "trace gap mean {mean_gap:.2} inconsistent with clean-good model {mean_gap_model:.2}; try more states"
            ),
        });
    }
    let params = GEParams {
        p_g2b,
        p_b2g,
        ber_good: 0.0,
        ber_bad,
        erase_good: 0.0,
        erase_bad: 0.0,
    };
    // Reject transition probabilities outside [0, 1] (e.g. p_g2b > 1 from an
    // inconsistent trace) at fit time instead of downstream construction.
    BitChannel::gilbert_elliott(params)?;
    Ok((params, pi_state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fritchman_two_good_matches_ge_shape() {
        let bc = fritchman(2, &[0.1, 0.2], 0.6, &[0.7, 0.3], 0.5).unwrap();
        assert_eq!(bc.num_states(), 3);
        // No good->good transitions; bad self-loop models error bursts.
        let t = &bc.transitions;
        assert_eq!(t[0][1], 0.0);
        assert_eq!(t[1][0], 0.0);
        assert_eq!(t[2][2], 0.6);
    }

    #[test]
    fn fritchman_rejects_bad_probabilities() {
        assert!(fritchman(1, &[2.0], 0.0, &[1.0], 0.5).is_err());
        assert!(fritchman(1, &[0.1], 0.0, &[2.0], 0.5).is_err());
        // Bad p_exit selects the p_exit arm; bad p_return-only selects the else arm.
        assert!(fritchman(1, &[2.0], 0.0, &[0.5], 0.5).is_err());
        assert!(fritchman(1, &[0.1], 0.0, &[-0.5], 0.5).is_err());
        assert!(fritchman(1, &[0.1], 0.0, &[1.0], 2.0).is_err());
        assert!(fritchman(1, &[0.1], 0.0, &[1.0], 0.5).is_ok());
    }

    #[test]
    fn fit_trims_leading_error_edge_run() {
        let trace = [
            true, true, false, false, true, true, false, false, true, true,
        ];
        let (params, _) = fit_fritchman1(&trace, 0.9).unwrap();
        assert!(params.p_g2b > 0.0);
    }

    #[test]
    fn fit_trims_leading_clean_edge_run() {
        // Starts and ends clean with 2+ gap runs: leading censored gap dropped.
        let mut trace = vec![false, false, true];
        trace.extend([false; 50]);
        trace.push(true);
        trace.extend([false; 50]);
        let (p, _) = fit_fritchman1(&trace, 0.9).unwrap();
        assert!(p.p_g2b > 0.0);
    }

    #[test]
    fn fit_rejects_inconsistent_traces() {
        // Error fraction exceeds ber_bad.
        assert!(fit_fritchman1(&[true, true, false], 0.5).is_err());
        // Mean error run 1 with tiny ber_bad implies rho <= 0.
        assert!(fit_fritchman1(&[true, false, true, false], 0.01).is_err());
        // Gap mean far from model.
        let mut trace = vec![true];
        trace.extend([false; 200]);
        trace.push(true);
        assert!(fit_fritchman1(&trace, 0.9).is_err());
    }

    #[test]
    fn fritchman_rejects_bad_return_sum() {
        assert!(fritchman(2, &[0.1, 0.2], 0.6, &[0.5, 0.6], 0.5).is_err());
        assert!(fritchman(0, &[], 0.0, &[], 0.5).is_err());
        assert!(fritchman(1, &[0.1], 1.5, &[1.0], 0.5).is_err());
    }

    #[test]
    fn fit_result_expressible_as_fritchman1() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha12Rng;
        let (p_g2b, p_b2g) = (0.02, 0.2);
        let mut rng = ChaCha12Rng::seed_from_u64(99);
        let mut bad = false;
        let mut trace = Vec::with_capacity(100_000);
        for _ in 0..100_000 {
            let u: f64 = rng.random();
            bad = if bad { u > p_b2g } else { u < p_g2b };
            let err_u: f64 = rng.random();
            trace.push(bad && err_u < 0.5);
        }
        let (p, _) = fit_fritchman1(&trace, 0.5).unwrap();
        let bc = fritchman(1, &[p.p_g2b], 1.0 - p.p_b2g, &[1.0], p.ber_bad).unwrap();
        assert_eq!(bc.num_states(), 2);
    }

    #[test]
    fn fit_recovers_known_params() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha12Rng;
        // Simulate a clean-good Gilbert channel trace directly.
        let (p_g2b, p_b2g) = (0.02, 0.2);
        let mut rng = ChaCha12Rng::seed_from_u64(7);
        let mut bad = false;
        let mut trace = Vec::with_capacity(200_000);
        for _ in 0..200_000 {
            let u: f64 = rng.random();
            bad = if bad { u > p_b2g } else { u < p_g2b };
            let err_u: f64 = rng.random();
            trace.push(bad && err_u < 0.5);
        }
        let (p, pi) = fit_fritchman1(&trace, 0.5).unwrap();
        assert!((pi - p_g2b / (p_g2b + p_b2g)).abs() < 0.02, "pi {pi}");
        assert!((p.p_b2g - p_b2g).abs() < 0.05, "p_b2g {}", p.p_b2g);
        assert!((p.p_g2b - p_g2b).abs() < 0.01, "p_g2b {}", p.p_g2b);
    }

    #[test]
    fn fit_rejects_degenerate_traces() {
        assert!(fit_fritchman1(&[], 0.5).is_err());
        assert!(fit_fritchman1(&[false; 10], 0.5).is_err());
        assert!(fit_fritchman1(&[true; 10], 0.5).is_err());
        assert!(fit_fritchman1(&[true, false], 0.0).is_err());
    }
}
