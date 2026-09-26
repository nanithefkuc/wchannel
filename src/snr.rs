//! SNR-to-BER front end: map link budget to a memoryless [`crate::BitChannel`].
//!
//! Closed forms for uncoded BPSK (AWGN: `Q(sqrt(2·γ))`; Rayleigh fading:
//! `½(1−√(γ/(1+γ)))`, `γ` linear Eb/N0). Use the result as `ber` for
//! [`BitChannel::memoryless`](crate::BitChannel::memoryless), or as one
//! law of a manually-built Markov channel. Deterministic pure functions.

/// BPSK bit-error rate over AWGN at `snr_db` (Eb/N0 in dB).
pub fn bpsk_ber_awgn(snr_db: f64) -> f64 {
    let snr = 10f64.powf(snr_db / 10.0);
    0.5 * erfc(snr.sqrt())
}

/// Average BPSK bit-error rate over Rayleigh fading at `snr_db`
/// (average Eb/N0 in dB). Uses `1 − s = (1 − s²)/(1 + s)` so high SNRs stay
/// nonzero down to ~1e-308 instead of cancelling to 0.
pub fn bpsk_ber_rayleigh(snr_db: f64) -> f64 {
    let snr = 10f64.powf(snr_db / 10.0);
    let s = (snr / (1.0 + snr)).sqrt();
    0.5 / ((1.0 + snr) * (1.0 + s))
}

/// Complementary error function, Abramowitz–Stegun 7.1.26 (relative error
/// ≤ 1.5e-7; the tail is returned directly so small BERs stay nonzero down
/// to ~1e-300 instead of cancelling to 0).
fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    let z = x.abs();
    // AS 7.1.26 approximates erf; return the tail directly instead of
    // 1 - erf to avoid catastrophic cancellation for small BERs.
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly =
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592;
    let tail = poly * t * (-z * z).exp();
    if x >= 0.0 { tail } else { 2.0 - tail }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn awgn_known_values() {
        // Q(sqrt(2)) at 0 dB; Q(sqrt(20)) at 10 dB.
        assert!((bpsk_ber_awgn(0.0) - 0.078_650).abs() < 2e-6);
        let b10 = bpsk_ber_awgn(10.0);
        assert!((b10 - 3.88e-6).abs() < 1e-7, "awgn 10dB {b10}");
    }

    #[test]
    fn rayleigh_known_values() {
        assert!((bpsk_ber_rayleigh(0.0) - 0.146_447).abs() < 1e-6);
        assert!((bpsk_ber_rayleigh(10.0) - 0.023_269).abs() < 1e-6);
    }

    #[test]
    fn rayleigh_high_snr_stays_nonzero() {
        // 1/(4·10¹⁶) ≈ 2.5e-17; naive 1-sqrt form cancels to 0 in f64.
        let b = bpsk_ber_rayleigh(160.0);
        assert!((b - 2.5e-17).abs() < 1e-18, "rayleigh 160dB {b}");
    }

    #[test]
    fn erfc_edge_cases_propagate() {
        assert!(bpsk_ber_awgn(f64::NAN).is_nan());
        assert_eq!(bpsk_ber_awgn(f64::INFINITY), 0.0);
        assert!((bpsk_ber_awgn(f64::NEG_INFINITY) - 0.5).abs() < 1e-7);
    }

    #[test]
    fn monotone_in_snr() {
        let a: Vec<f64> = (-5..12).map(|d| bpsk_ber_awgn(f64::from(d))).collect();
        let r: Vec<f64> = (-5..20).map(|d| bpsk_ber_rayleigh(f64::from(d))).collect();
        assert!(a.windows(2).all(|w| w[0] > w[1]));
        assert!(r.windows(2).all(|w| w[0] >= w[1]));
        assert!(r.windows(2).zip(a.windows(2)).all(|(rw, aw)| rw[1] > aw[1]));
    }
}
