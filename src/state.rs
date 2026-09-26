//! Generic discrete-time Markov chain with inverse-CDF row sampling.
//! Starts at state 0; use `set_state` or the `InitialState::Stationary` solver
//! in `crate` for other starts.

use rand::Rng;

#[derive(Debug, Clone)]
pub(crate) struct MarkovChain<R> {
    transitions: Vec<Vec<f64>>,
    state: usize,
    rng: R,
}

impl<R: Rng> MarkovChain<R> {
    pub(crate) fn new(transitions: Vec<Vec<f64>>, rng: R) -> Self {
        debug_assert!(!transitions.is_empty());
        Self {
            transitions,
            state: 0,
            rng,
        }
    }

    pub(crate) fn state(&self) -> usize {
        self.state
    }

    pub(crate) fn set_state(&mut self, state: usize) {
        debug_assert!(state < self.transitions.len());
        self.state = state;
    }

    pub(crate) fn advance(&mut self) {
        let u: f64 = self.rng.random();
        let row = &self.transitions[self.state];
        let last = row.len() - 1;
        let mut next = last;
        let mut acc = 0.0;
        for (col, &p) in row.iter().enumerate() {
            acc += p;
            if u < acc {
                next = col;
                break;
            }
        }
        self.state = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha12Rng;

    #[test]
    fn deterministic_toggle() {
        let mut chain = MarkovChain::new(
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            ChaCha12Rng::seed_from_u64(1),
        );
        assert_eq!(chain.state(), 0);
        chain.advance();
        assert_eq!(chain.state(), 1);
        chain.advance();
        assert_eq!(chain.state(), 0);
    }

    #[test]
    fn absorbing_state() {
        let mut chain = MarkovChain::new(vec![vec![1.0]], ChaCha12Rng::seed_from_u64(2));
        for _ in 0..10 {
            chain.advance();
            assert_eq!(chain.state(), 0);
        }
    }

    #[test]
    fn stationary_fraction_symmetric() {
        let p = 0.1;
        let mut chain = MarkovChain::new(
            vec![vec![1.0 - p, p], vec![p, 1.0 - p]],
            ChaCha12Rng::seed_from_u64(42),
        );
        let n = 200_000;
        let mut in_bad = 0u64;
        for _ in 0..n {
            chain.advance();
            in_bad += u64::from(chain.state() == 1);
        }
        let frac = in_bad as f64 / n as f64;
        assert!(
            (frac - 0.5).abs() < 0.03,
            "stationary fraction {frac} not ~0.5"
        );
    }
}
