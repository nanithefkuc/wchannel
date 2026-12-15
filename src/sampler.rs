//! Private frozen V1 sampling kernels: exact IEEE-754 binary-expansion
//! Bernoulli, partition-invariant dense/sparse bit streams, shared-uniform
//! categorical sampling, and overflow-safe Pareto excess sampling.

use core::num::NonZeroU64;

use crate::error::{ChannelError, ConfigError, check_prob};
use crate::rng::SimRng;

/// Validated binary probability represented by its exact IEEE-754 dyadic expansion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ExactProb {
    Zero,
    One,
    Frac {
        m: u64,
        k: u32,
        lo_pos: u32,
        num_words: u32,
    },
}

impl ExactProb {
    pub(crate) fn new(parameter: &'static str, p: f64) -> Result<Self, ConfigError> {
        let p = check_prob(parameter, p)?;
        Ok(Self::from_validated(p))
    }

    pub(crate) fn from_validated(p: f64) -> Self {
        if p == 0.0 {
            return Self::Zero;
        }
        if p == 1.0 {
            return Self::One;
        }
        let bits = p.to_bits();
        let e = ((bits >> 52) & 0x7FF) as u32;
        let f = bits & ((1u64 << 52) - 1);
        let (mut m, mut k) = if e == 0 {
            (f, 1074u32)
        } else {
            ((1u64 << 52) | f, 1075u32 - e)
        };
        let tz = m.trailing_zeros();
        m >>= tz;
        k -= tz;
        let m_bits = 64 - m.leading_zeros();
        let lo_pos = k + 1 - m_bits;
        let num_words = k.div_ceil(64);
        Self::Frac {
            m,
            k,
            lo_pos,
            num_words,
        }
    }

    #[inline]
    pub(crate) fn threshold_word(m: u64, k: u32, lo_pos: u32, word_idx: u32) -> u64 {
        let start = word_idx * 64 + 1;
        let end = start + 63;
        if end < lo_pos || start > k {
            0
        } else if end <= k {
            m >> (k - end)
        } else {
            m << (end - k)
        }
    }

    #[inline]
    pub(crate) fn digit(m: u64, k: u32, lo_pos: u32, pos: u32) -> bool {
        if pos < lo_pos || pos > k {
            false
        } else {
            ((m >> (k - pos)) & 1) != 0
        }
    }

    pub(crate) fn sample(self, rng: &mut SimRng) -> bool {
        match self {
            Self::Zero => false,
            Self::One => true,
            Self::Frac {
                m,
                k,
                lo_pos,
                num_words,
            } => {
                for w in 0..num_words {
                    let r = rng.next_u64();
                    let tw = Self::threshold_word(m, k, lo_pos, w);
                    if r < tw {
                        return true;
                    }
                    if r > tw {
                        return false;
                    }
                }
                false
            }
        }
    }
}

/// Partition-invariant binary Bernoulli stream supporting zero-draw endpoints,
/// exact fixed-block sparse skipping (`min(p, 1-p) <= 1/64`), and dense
/// 64-lane bit-sliced generation (`1/64 < p < 63/64`).
#[derive(Clone, Debug)]
pub(crate) enum BitBernoulliStream {
    Zero,
    One,
    Sparse {
        complement: bool,
        block_len: u64,
        block_prob: ExactProb,
        pending_clean: u64,
        pending_hit: bool,
    },
    Dense {
        prob: ExactProb,
        mask: u64,
        rem: u8,
    },
}

impl BitBernoulliStream {
    pub(crate) fn new(p: f64) -> Self {
        if p == 0.0 {
            return Self::Zero;
        }
        if p == 1.0 {
            return Self::One;
        }
        let complement = p > 0.5;
        let r = if complement { 1.0 - p } else { p };
        if r <= 1.0 / 64.0 {
            // Find largest power of two B <= 2^63 such that B * r <= 0.5.
            let mut shift = 63u32;
            loop {
                let b = 1u64 << shift;
                let prod = (b as f64) * r;
                if prod <= 0.5 {
                    return Self::Sparse {
                        complement,
                        block_len: b,
                        block_prob: ExactProb::from_validated(prod),
                        pending_clean: 0,
                        pending_hit: false,
                    };
                }
                shift -= 1;
            }
        } else {
            Self::Dense {
                prob: ExactProb::from_validated(p),
                mask: 0,
                rem: 0,
            }
        }
    }

    /// Sample `n` logical bit flip decisions (`mask` bits in LSB order `0..n`)
    /// into caller-supplied word chunks (`1` bit = event). Actually exposes a
    /// cursor-style chunked mask API for `Bsc`, `Bec`, and 1-state `BitLink`.
    pub(crate) fn next_u64_chunk(&mut self, rng: &mut SimRng, count: u8) -> u64 {
        debug_assert!(count > 0 && count <= 64);
        match self {
            Self::Zero => 0,
            Self::One => mask_low(count),
            Self::Dense { prob, mask, rem } => {
                if *rem >= count {
                    let out = *mask & mask_low(count);
                    if count == 64 {
                        *mask = 0;
                        *rem = 0;
                    } else {
                        *mask >>= count;
                        *rem -= count;
                    }
                    return out;
                }
                let mut out = *mask;
                let have = *rem;
                let need = count - have;
                let fresh = sample_dense_64(*prob, rng);
                out |= (fresh & mask_low(need)) << have;
                if need == 64 {
                    *mask = 0;
                    *rem = 0;
                } else {
                    *mask = fresh >> need;
                    *rem = 64 - need;
                }
                out
            }
            Self::Sparse {
                complement,
                block_len,
                block_prob,
                pending_clean,
                pending_hit,
            } => {
                let mut out = 0u64;
                let mut pos = 0u8;
                while pos < count {
                    if *pending_clean == 0 && !*pending_hit {
                        match first_hit_in_block(*block_len, *block_prob, rng) {
                            Some(i) => {
                                *pending_clean = i;
                                *pending_hit = true;
                            }
                            None => {
                                *pending_clean = *block_len;
                                *pending_hit = false;
                            }
                        }
                    }
                    let rem_chunk = u64::from(count - pos);
                    if *pending_clean > 0 {
                        let skip = (*pending_clean).min(rem_chunk);
                        *pending_clean -= skip;
                        pos += skip as u8;
                    } else if *pending_hit {
                        out |= 1u64 << pos;
                        *pending_hit = false;
                        pos += 1;
                    }
                }
                if *complement {
                    (!out) & mask_low(count)
                } else {
                    out
                }
            }
        }
    }

    /// Consume up to `remaining` clean coordinates quickly in sparse mode
    /// without bit-by-bit loops, returning `(clean_run, hit)` when a hit lands
    /// or `(remaining, false)` if the whole slice has no minority hits.
    #[inline]
    pub(crate) fn is_sparse_noncomplement(&self) -> bool {
        matches!(
            self,
            Self::Sparse {
                complement: false,
                ..
            }
        )
    }

    pub(crate) fn sparse_next_run(&mut self, rng: &mut SimRng, max_len: usize) -> (usize, bool) {
        let Self::Sparse {
            complement: false,
            block_len,
            block_prob,
            pending_clean,
            pending_hit,
        } = self
        else {
            unreachable!("sparse_next_run called on non-sparse stream");
        };
        if max_len == 0 {
            return (0, false);
        }
        let max_u64 = max_len as u64;
        if *pending_clean == 0 && !*pending_hit {
            match first_hit_in_block(*block_len, *block_prob, rng) {
                Some(i) => {
                    *pending_clean = i;
                    *pending_hit = true;
                }
                None => {
                    *pending_clean = *block_len;
                    *pending_hit = false;
                }
            }
        }
        if *pending_clean > 0 {
            let take = (*pending_clean).min(max_u64);
            *pending_clean -= take;
            if *pending_clean == 0 && *pending_hit && take < max_u64 {
                *pending_hit = false;
                (take as usize, true)
            } else {
                (take as usize, false)
            }
        } else {
            // *pending_hit is true and max_len >= 1
            *pending_hit = false;
            (0, true)
        }
    }
}

#[inline]
fn mask_low(count: u8) -> u64 {
    if count == 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

fn first_hit_in_block(block_len: u64, block_prob: ExactProb, rng: &mut SimRng) -> Option<u64> {
    let bound = NonZeroU64::new(block_len).expect("power of two >= 1");
    let mut m = block_len;
    let mut first: Option<u64> = None;
    let mut odd = false;
    while m != 0 {
        if !block_prob.sample(rng) {
            break;
        }
        let i = rng.below_u64(bound);
        if i >= m {
            break;
        }
        if first.is_none() {
            first = Some(i);
        }
        odd = !odd;
        m = i;
    }
    if odd { first } else { None }
}

fn sample_dense_64(prob: ExactProb, rng: &mut SimRng) -> u64 {
    match prob {
        ExactProb::Zero => 0,
        ExactProb::One => u64::MAX,
        ExactProb::Frac { m, k, lo_pos, .. } => {
            let mut hit = 0u64;
            let mut unres = u64::MAX;
            for pos in 1..=k {
                let r = rng.next_u64();
                if ExactProb::digit(m, k, lo_pos, pos) {
                    hit |= unres & !r;
                    unres &= r;
                } else {
                    unres &= !r;
                }
                if unres == 0 {
                    break;
                }
            }
            hit
        }
    }
}

/// Outcome of a disjoint categorical draw `(erasure, substitution, unchanged)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CategoricalOutcome {
    Erased,
    Substituted,
    Unchanged,
}

/// Exact shared-uniform categorical sampler for mutually exclusive `(erasure, error)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CategoricalPair {
    erasure: ExactProb,
    error: ExactProb,
}

impl CategoricalPair {
    pub(crate) fn new(error: f64, erasure: f64) -> Result<Self, ConfigError> {
        let error = check_prob("error", error)?;
        let erasure = check_prob("erasure", erasure)?;
        let hi = error.max(erasure);
        let lo = error.min(erasure);
        if hi > 0.5 && lo > 1.0 - hi {
            return Err(ConfigError::InvalidParameter {
                parameter: "error + erasure",
                value: error + erasure,
            });
        }
        Ok(Self {
            erasure: ExactProb::from_validated(erasure),
            error: ExactProb::from_validated(error),
        })
    }

    pub(crate) fn sample(self, rng: &mut SimRng) -> CategoricalOutcome {
        let mut e_res = match self.erasure {
            ExactProb::Zero => Some(false),
            ExactProb::One => return CategoricalOutcome::Erased,
            ExactProb::Frac { .. } => None,
        };
        let mut p_res = match self.error {
            ExactProb::Zero => Some(false),
            ExactProb::One => return CategoricalOutcome::Substituted,
            ExactProb::Frac { .. } => None,
        };

        let e_words = match self.erasure {
            ExactProb::Frac { num_words, .. } => num_words,
            _ => 0,
        };
        let p_words = match self.error {
            ExactProb::Frac { num_words, .. } => num_words,
            _ => 0,
        };
        let max_words = e_words.max(p_words);

        for w in 0..max_words {
            if e_res == Some(true) {
                return CategoricalOutcome::Erased;
            }
            if e_res == Some(false) && p_res == Some(true) {
                return CategoricalOutcome::Substituted;
            }
            if e_res == Some(false) && p_res == Some(false) {
                return CategoricalOutcome::Unchanged;
            }

            let word = rng.next_u64();
            if e_res.is_none() {
                if let ExactProb::Frac {
                    m,
                    k,
                    lo_pos,
                    num_words,
                } = self.erasure
                {
                    let tw = ExactProb::threshold_word(m, k, lo_pos, w);
                    if word < tw {
                        return CategoricalOutcome::Erased;
                    }
                    if word > tw || w + 1 >= num_words {
                        e_res = Some(false);
                    }
                }
            }
            if p_res.is_none() {
                if let ExactProb::Frac {
                    m,
                    k,
                    lo_pos,
                    num_words,
                } = self.error
                {
                    let comp = !word;
                    let tw = ExactProb::threshold_word(m, k, lo_pos, w);
                    if comp < tw {
                        p_res = Some(true);
                    } else if comp > tw || w + 1 >= num_words {
                        p_res = Some(false);
                    }
                }
            }
        }

        match (e_res, p_res) {
            (Some(true), _) => CategoricalOutcome::Erased,
            (_, Some(true)) => CategoricalOutcome::Substituted,
            _ => CategoricalOutcome::Unchanged,
        }
    }
}

/// Sample shifted scaled Pareto excess `j * (U^(-1/alpha) - 1)` safely.
pub(crate) fn pareto_excess(
    rng: &mut SimRng,
    jitter: f64,
    alpha: f64,
    seq: u64,
    copy_no: u8,
) -> Result<f64, ChannelError> {
    let u = rng.open_f64();
    let neg_ln_u = -u.ln();
    let x = neg_ln_u / alpha;
    if x == 0.0 {
        let ln_val = jitter.ln() + neg_ln_u.ln() - alpha.ln();
        if !ln_val.is_finite() || ln_val > f64::MAX.ln() {
            if ln_val == f64::NEG_INFINITY {
                return Ok(0.0);
            }
            return Err(ChannelError::TimeOverflow { seq, copy_no });
        }
        let v = ln_val.exp();
        if v.is_finite() {
            Ok(v)
        } else {
            Err(ChannelError::TimeOverflow { seq, copy_no })
        }
    } else if x > 709.0 {
        let ln_val = jitter.ln() + x + (-(-x).exp()).ln_1p();
        if !ln_val.is_finite() || ln_val > f64::MAX.ln() {
            return Err(ChannelError::TimeOverflow { seq, copy_no });
        }
        let v = ln_val.exp();
        if v.is_finite() {
            Ok(v)
        } else {
            Err(ChannelError::TimeOverflow { seq, copy_no })
        }
    } else {
        let v = jitter * x.exp_m1();
        if v.is_finite() {
            Ok(v)
        } else {
            Err(ChannelError::TimeOverflow { seq, copy_no })
        }
    }
}
