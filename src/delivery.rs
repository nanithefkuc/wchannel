//! Packet-delivery engine: per-copy delay sampling (Uniform/Normal/Pareto)
//! clamped at zero. Drop/duplication decisions live in `Channel::transmit_inner`.

use crate::config::{DeliveryParams, JitterDist};
use rand::Rng;
use rand::distr::Distribution;
use rand_distr::{Normal, Pareto, Uniform};

#[derive(Debug, Clone)]
pub(crate) struct DeliveryEngine<R> {
    params: DeliveryParams,
    rng: R,
}

impl<R: Rng> DeliveryEngine<R> {
    pub(crate) fn new(params: DeliveryParams, rng: R) -> Self {
        Self { params, rng }
    }

    pub(crate) fn params(&self) -> &DeliveryParams {
        &self.params
    }

    pub(crate) fn sample_delay(&mut self) -> f64 {
        let base = self.params.base_delay;
        let j = self.params.jitter;
        if j <= 0.0 {
            return base;
        }
        let excess = match self.params.dist {
            JitterDist::Uniform => Uniform::new(-j, j)
                .expect("validated jitter")
                .sample(&mut self.rng),
            JitterDist::Normal => Normal::new(0.0, j)
                .expect("validated jitter")
                .sample(&mut self.rng),
            JitterDist::Pareto { alpha } => {
                (Pareto::new(1.0, alpha)
                    .expect("validated alpha")
                    .sample(&mut self.rng)
                    - 1.0)
                    * j
            }
        };
        (base + excess).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha12Rng;

    fn engine(dist: JitterDist, jitter: f64, seed: u64) -> DeliveryEngine<ChaCha12Rng> {
        DeliveryEngine::new(
            DeliveryParams {
                base_delay: 10.0,
                jitter,
                dist,
                ..Default::default()
            },
            ChaCha12Rng::seed_from_u64(seed),
        )
    }

    #[test]
    fn zero_jitter_is_constant_base() {
        let mut e = engine(JitterDist::Uniform, 0.0, 1);
        for _ in 0..100 {
            assert_eq!(e.sample_delay(), 10.0);
        }
    }

    #[test]
    fn uniform_stays_within_bounds() {
        let mut e = engine(JitterDist::Uniform, 5.0, 2);
        for _ in 0..10_000 {
            let d = e.sample_delay();
            assert!((5.0..=15.0).contains(&d), "delay {d} out of range");
        }
    }

    #[test]
    fn normal_centers_on_base() {
        let mut e = engine(JitterDist::Normal, 3.0, 3);
        let n = 50_000;
        let sum: f64 = (0..n).map(|_| e.sample_delay()).sum();
        let mean = sum / n as f64;
        assert!((mean - 10.0).abs() < 0.1, "mean {mean}");
    }

    #[test]
    fn pareto_is_one_sided_and_never_negative() {
        let mut e = engine(JitterDist::Pareto { alpha: 1.5 }, 4.0, 4);
        let mut max_excess = 0.0f64;
        for _ in 0..50_000 {
            let d = e.sample_delay();
            assert!(d >= 10.0);
            assert!(d.is_finite());
            max_excess = max_excess.max(d);
        }
        assert!(max_excess > 30.0, "expected heavy tail, max {max_excess}");
    }

    #[test]
    fn negative_draws_clamped_at_zero() {
        let mut e = DeliveryEngine::new(
            DeliveryParams {
                base_delay: 0.0,
                jitter: 5.0,
                dist: JitterDist::Uniform,
                ..Default::default()
            },
            ChaCha12Rng::seed_from_u64(5),
        );
        for _ in 0..10_000 {
            assert!(e.sample_delay() >= 0.0);
        }
    }
}
