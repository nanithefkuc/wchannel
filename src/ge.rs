//! Gilbert-Elliott statistics: closed-form analysis and the
//! `(BER, mean_error_run) → transitions` inverse (`from_stats`) with its
//! clean-good and fixed-`pi_bad` branches.

use crate::config::{ConfigError, GEParams, checked};

const EPS: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Target statistics for [`GEParams::from_stats`](crate::GEParams::from_stats).
/// Defaults: `ber_bad = 0.5`, clean-good branch (`pi_bad = None`).
#[non_exhaustive]
pub struct GETarget {
    /// Desired stationary bit-error rate.
    pub target_ber: f64,
    /// Desired mean error-run length (bit errors, erasures excluded); finite and ≥ 1.
    pub mean_error_run: f64,
    /// Bad-state BER (default 0.5).
    pub ber_bad: f64,
    /// Fixed bad-state fraction; `None` selects the clean-good branch.
    pub pi_bad: Option<f64>,
}

impl GETarget {
    /// Target BER and mean error run; `ber_bad` defaults to 0.5.
    pub fn new(target_ber: f64, mean_error_run: f64) -> Self {
        Self {
            target_ber,
            mean_error_run,
            ber_bad: 0.5,
            pi_bad: None,
        }
    }

    /// Set the bad-state BER.
    pub fn ber_bad(mut self, v: f64) -> Self {
        self.ber_bad = v;
        self
    }

    /// Fix the bad-state fraction (selects the fixed-`pi_bad` branch).
    pub fn pi_bad(mut self, v: f64) -> Self {
        self.pi_bad = Some(v);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Closed-form stationary statistics of a [`GEParams`](crate::GEParams) set.
#[non_exhaustive]
pub struct GEAnalysis {
    /// Stationary BER.
    pub ber: f64,
    /// Mean error-run length; `None` when BER is 0.
    pub mean_error_run: Option<f64>,
    /// Stationary bad-state fraction.
    pub pi_bad: f64,
}

fn infeasible(reason: impl Into<String>) -> ConfigError {
    ConfigError::InfeasibleTarget {
        reason: reason.into(),
    }
}

impl GEParams {
    /// Fit transitions from target statistics (clean-good or fixed-`pi_bad` branch).
    pub fn from_stats(t: GETarget) -> Result<Self, ConfigError> {
        checked("target_ber", t.target_ber)?;
        checked("ber_bad", t.ber_bad)?;
        if !t.mean_error_run.is_finite() || t.mean_error_run < 1.0 {
            return Err(infeasible("mean_error_run must be finite and >= 1"));
        }
        if let Some(pb) = t.pi_bad {
            checked("pi_bad", pb)?;
        }
        if t.target_ber == 0.0 {
            return Ok(Self {
                p_g2b: 0.0,
                p_b2g: 0.0,
                ber_good: 0.0,
                ber_bad: t.ber_bad,
                erase_good: 0.0,
                erase_bad: 0.0,
            });
        }
        match t.pi_bad {
            None => Self::from_stats_clean_good(t),
            Some(pb) => Self::from_stats_fixed_pi(t, pb),
        }
    }

    fn from_stats_clean_good(t: GETarget) -> Result<Self, ConfigError> {
        let x = t.target_ber;
        let l1 = t.mean_error_run;
        let h = t.ber_bad;
        if x >= h {
            return Err(infeasible(format!(
                "clean-good derivation requires target_ber ({x}) < ber_bad ({h})"
            )));
        }
        let pi_b = x / h;
        let rho = 1.0 - 1.0 / l1;
        if rho >= h {
            return Err(infeasible(format!(
                "mean_error_run {l1} exceeds the maximum 1/(1-ber_bad) = {} attainable with ber_bad {h}",
                1.0 / (1.0 - h)
            )));
        }
        let r = 1.0 - rho / h;
        let p = r * pi_b / (1.0 - pi_b);
        if !(0.0..=1.0).contains(&p) {
            return Err(infeasible(format!(
                "clean-good derivation yields p_g2b = {p} outside [0, 1]; target_ber {x} with mean_error_run {l1} needs a fixed-pi_bad branch"
            )));
        }
        Ok(Self {
            p_g2b: p,
            p_b2g: r,
            ber_good: 0.0,
            ber_bad: h,
            erase_good: 0.0,
            erase_bad: 0.0,
        })
    }

    fn from_stats_fixed_pi(t: GETarget, pb: f64) -> Result<Self, ConfigError> {
        if pb <= 0.0 || pb >= 1.0 {
            return Err(infeasible("pi_bad must lie strictly inside (0, 1)"));
        }
        let x = t.target_ber;
        let l1 = t.mean_error_run;
        let h = t.ber_bad;
        let k_raw = (x - pb * h) / (1.0 - pb);
        if !(-EPS..=1.0 + EPS).contains(&k_raw) {
            return Err(infeasible(format!(
                "target_ber {x} unattainable with pi_bad {pb} and ber_bad {h}: needs ber_good in [0,1]"
            )));
        }
        let k = k_raw.clamp(0.0, 1.0);
        let rho = 1.0 - 1.0 / l1;
        let den = pb * (1.0 - pb) * (2.0 * k * h - k * k - h * h);
        if den.abs() <= EPS {
            let iid_run = 1.0 / (1.0 - h);
            if (x - h).abs() <= EPS && (l1 - iid_run).abs() <= EPS && h < 1.0 {
                return Ok(Self {
                    p_g2b: 1.0,
                    p_b2g: 1.0,
                    ber_good: h,
                    ber_bad: h,
                    erase_good: 0.0,
                    erase_bad: 0.0,
                });
            }
            return Err(infeasible(
                "ber_good equals ber_bad, which forces a memoryless channel: only target_ber = ber_bad with mean_error_run = 1/(1-ber_bad) is attainable",
            ));
        }
        let num = rho * x - (1.0 - pb) * k * k - pb * h * h;
        let s_raw = num / den;
        let s_max = 1.0 / pb.max(1.0 - pb);
        if !(s_raw > EPS && s_raw <= s_max * (1.0 + EPS)) {
            return Err(infeasible(format!(
                "no valid transition scale for the requested statistics (solved s = {s_raw}, allowed up to {s_max}); adjust target_ber, mean_error_run, pi_bad or ber_bad"
            )));
        }
        let s = s_raw.min(s_max);
        Ok(Self {
            p_g2b: pb * s,
            p_b2g: (1.0 - pb) * s,
            ber_good: k,
            ber_bad: h,
            erase_good: 0.0,
            erase_bad: 0.0,
        })
    }

    /// Closed-form stationary statistics of these params.
    pub fn analyze(&self) -> GEAnalysis {
        let sum = self.p_g2b + self.p_b2g;
        let pi_b = if sum > 0.0 { self.p_g2b / sum } else { 0.0 };
        let pi_g = 1.0 - pi_b;
        let k = self.ber_good;
        let h = self.ber_bad;
        let ber = pi_g * k + pi_b * h;
        let joint = pi_g * (1.0 - self.p_g2b) * k * k
            + (pi_g * self.p_g2b + pi_b * self.p_b2g) * k * h
            + pi_b * (1.0 - self.p_b2g) * h * h;
        let mean_error_run = if ber > 0.0 {
            Some(1.0 / (1.0 - joint / ber))
        } else {
            None
        };
        GEAnalysis {
            ber,
            mean_error_run,
            pi_bad: pi_b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Channel;
    use crate::output::Stats;

    #[test]
    fn clean_good_round_trip_analytic() {
        let target = GETarget::new(0.01, 1.8).ber_bad(0.9);
        let p = GEParams::from_stats(target).unwrap();
        let a = p.analyze();
        assert!((a.ber - 0.01).abs() < 1e-12, "ber {}", a.ber);
        let run = a.mean_error_run.unwrap();
        assert!((run - 1.8).abs() < 1e-9, "run {run}");
        assert!((a.pi_bad - 0.01 / 0.9).abs() < 1e-12);
        assert_eq!(p.ber_good, 0.0);
        assert!(crate::BitChannel::gilbert_elliott(p).is_ok());
    }

    #[test]
    fn fixed_pi_round_trip_analytic() {
        let target = GETarget::new(0.2, 1.5).ber_bad(0.5).pi_bad(0.3);
        let p = GEParams::from_stats(target).unwrap();
        let a = p.analyze();
        assert!((a.ber - 0.2).abs() < 1e-12, "ber {}", a.ber);
        let run = a.mean_error_run.unwrap();
        assert!((run - 1.5).abs() < 1e-9, "run {run}");
        assert!((a.pi_bad - 0.3).abs() < 1e-12);
    }

    #[test]
    fn memoryless_limit_branch() {
        let h = 0.25;
        let target = GETarget::new(h, 1.0 / (1.0 - h)).ber_bad(h).pi_bad(0.4);
        let p = GEParams::from_stats(target).unwrap();
        assert_eq!(p.ber_good, h);
        assert_eq!(p.ber_bad, h);
        let a = p.analyze();
        assert!((a.ber - h).abs() < 1e-12);
    }

    #[test]
    fn zero_ber_is_absorbing_clean() {
        let p = GEParams::from_stats(GETarget::new(0.0, 5.0)).unwrap();
        assert_eq!(p.p_g2b, 0.0);
        let a = p.analyze();
        assert_eq!(a.ber, 0.0);
        assert_eq!(a.mean_error_run, None);
    }

    #[test]
    fn rejects_degenerate_and_unscalable_targets() {
        // den == 0 but not the memoryless limit: x == h with the wrong run.
        let e = GEParams::from_stats(GETarget::new(0.5, 3.0).ber_bad(0.5).pi_bad(0.5)).unwrap_err();
        assert!(e.to_string().contains("ber_good equals ber_bad"));
        assert!(GEParams::from_stats(GETarget::new(0.3, 2.0).ber_bad(0.5).pi_bad(0.5)).is_err());
        // s_raw out of range (long error runs with tiny bad fraction).
        assert!(
            GEParams::from_stats(GETarget::new(0.001, 8.0).ber_bad(0.9).pi_bad(0.001)).is_err()
        );
        // p_g2b outside [0, 1] on the clean-good branch.
        assert!(GEParams::from_stats(GETarget::new(0.8, 1.0).ber_bad(0.9)).is_err());
    }

    #[test]
    fn rejects_infeasible_targets() {
        assert!(GEParams::from_stats(GETarget::new(0.9, 2.0).ber_bad(0.5)).is_err());
        assert!(GEParams::from_stats(GETarget::new(0.1, 20.0).ber_bad(0.9)).is_err());
        assert!(GEParams::from_stats(GETarget::new(0.1, 0.5)).is_err());
        assert!(GEParams::from_stats(GETarget::new(0.1, 2.0).pi_bad(0.0)).is_err());
        assert!(GEParams::from_stats(GETarget::new(0.01, 2.0).ber_bad(0.5).pi_bad(0.5)).is_err());
        assert!(GEParams::from_stats(GETarget::new(0.01, 2.0).ber_bad(0.9).pi_bad(0.999)).is_err());
        assert!(GEParams::from_stats(GETarget::new(f64::NAN, 2.0)).is_err());
    }

    #[test]
    fn simulated_clean_good_matches_target() {
        let target = GETarget::new(0.01, 1.8).ber_bad(0.9);
        let mut ch = Channel::builder(4242)
            .gilbert_elliott(GEParams::from_stats(target).unwrap())
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 256]; 2000];
        let st: Stats = ch.transmit(&payloads).stats().clone();
        let ber = st.empirical_ber.unwrap();
        assert!((ber - 0.01).abs() < 0.0005, "simulated BER {ber}");
        let run = st.error_runs.mean.unwrap();
        assert!((run - 1.8).abs() < 0.2, "simulated mean error run {run}");
    }

    #[test]
    fn simulated_fixed_pi_matches_target() {
        let target = GETarget::new(0.2, 1.5).ber_bad(0.5).pi_bad(0.3);
        let mut ch = Channel::builder(777)
            .gilbert_elliott(GEParams::from_stats(target).unwrap())
            .build()
            .unwrap();
        let payloads: Vec<Vec<u8>> = vec![vec![0u8; 128]; 500];
        let st: Stats = ch.transmit(&payloads).stats().clone();
        let ber = st.empirical_ber.unwrap();
        assert!((ber - 0.2).abs() < 0.005, "simulated BER {ber}");
        let run = st.error_runs.mean.unwrap();
        assert!((run - 1.5).abs() < 0.1, "simulated mean error run {run}");
    }

    #[test]
    fn builder_accepts_derived_params() {
        let target = GETarget::new(0.05, 1.4).ber_bad(0.7);
        let mut a = Channel::builder(9)
            .gilbert_elliott_from_stats(target)
            .build()
            .unwrap();
        let mut b = Channel::builder(9)
            .gilbert_elliott_from_stats(target)
            .build()
            .unwrap();
        let data = vec![vec![0u8; 32]; 100];
        assert_eq!(a.transmit(&data), b.transmit(&data));
    }

    #[test]
    #[should_panic(expected = "infeasible GE statistics target")]
    fn builder_panics_on_infeasible_target() {
        Channel::builder(9)
            .gilbert_elliott_from_stats(GETarget::new(0.9, 2.0))
            .build()
            .unwrap();
    }
}
