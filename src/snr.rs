//! Deterministic SNR conversions and high-accuracy analytical BER helpers.
//!
//! Covers rate-aware coded BPSK conversions (`sigma_from_eb_n0_db`,
//! `variance_from_eb_n0_db`), power-based real-vector AWGN scaling
//! (`sigma_from_snr_linear`), Cody rational `CALERF` AWGN BER (`bpsk_ber_awgn`),
//! and overflow-safe dual-branch Rayleigh BER (`bpsk_ber_rayleigh`).

use core::f64::consts::LN_10;

use crate::error::ConfigError;

#[allow(clippy::excessive_precision)]
const SQRPI: f64 = 5.641_895_835_477_562_869_5e-1;
const THRESH: f64 = 0.46875;
const XSMALL: f64 = 1.11e-16;

#[allow(clippy::excessive_precision)]
const A: [f64; 5] = [
    3.161_123_743_870_565_60e00,
    1.138_641_541_510_501_56e02,
    3.774_852_376_853_020_21e02,
    3.209_377_589_138_469_47e03,
    1.857_777_061_846_031_53e-1,
];
#[allow(clippy::excessive_precision)]
const B: [f64; 4] = [
    2.360_129_095_234_412_09e01,
    2.440_246_379_344_441_73e02,
    1.282_616_526_077_372_28e03,
    2.844_236_833_439_170_62e03,
];
#[allow(clippy::excessive_precision)]
const C: [f64; 9] = [
    5.641_884_969_886_700_89e-1,
    8.883_149_794_388_375_94e00,
    6.611_919_063_714_162_95e01,
    2.986_351_381_974_001_31e02,
    8.819_522_212_417_690_90e02,
    1.712_047_612_634_070_58e03,
    2.051_078_377_826_071_47e03,
    1.230_339_354_797_997_25e03,
    2.153_115_354_744_038_46e-8,
];
#[allow(clippy::excessive_precision)]
const D: [f64; 8] = [
    1.574_492_611_070_983_47e01,
    1.176_939_508_913_124_99e02,
    5.371_811_018_620_098_58e02,
    1.621_389_574_566_690_19e03,
    3.290_799_235_733_459_63e03,
    4.362_619_090_143_247_16e03,
    3.439_367_674_143_721_64e03,
    1.230_339_354_803_749_42e03,
];
#[allow(clippy::excessive_precision)]
const P: [f64; 6] = [
    3.053_266_349_612_323_44e-1,
    3.603_448_999_498_044_39e-1,
    1.257_817_261_112_292_46e-1,
    1.608_378_514_874_227_66e-2,
    6.587_491_615_298_378_03e-4,
    1.631_538_713_730_209_78e-2,
];
#[allow(clippy::excessive_precision)]
const Q: [f64; 5] = [
    2.568_520_192_289_822_42e00,
    1.872_952_849_923_460_47e00,
    5.279_051_029_514_284_12e-1,
    6.051_834_131_244_131_91e-2,
    2.335_204_976_268_691_85e-3,
];

/// Noise standard deviation `sigma` for unit-energy coded BPSK (`±1`) at `eb_n0_db` and `code_rate`.
///
/// Computes `10^(-eb_n0_db / 20) / sqrt(2 * code_rate)` with a log-domain fallback
/// when intermediate terms overflow or underflow.
pub fn sigma_from_eb_n0_db(eb_n0_db: f64, code_rate: f64) -> Result<f64, ConfigError> {
    if !eb_n0_db.is_finite() {
        return Err(ConfigError::InvalidParameter {
            parameter: "eb_n0_db",
            value: eb_n0_db,
        });
    }
    if !code_rate.is_finite() || code_rate <= 0.0 || code_rate > 1.0 {
        return Err(ConfigError::InvalidParameter {
            parameter: "code_rate",
            value: code_rate,
        });
    }
    let num = 10.0_f64.powf(-eb_n0_db / 20.0);
    let den = (2.0 * code_rate).sqrt();
    let direct = if num.is_finite() && num > 0.0 && den.is_finite() && den > 0.0 {
        num / den
    } else {
        let log_sigma = (-eb_n0_db / 20.0) * LN_10 - 0.5 * (2.0 * code_rate).ln();
        log_sigma.exp()
    };
    if direct.is_finite() && direct > 0.0 {
        Ok(direct)
    } else {
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    }
}

/// Noise variance `sigma^2` for unit-energy coded BPSK (`±1`) at `eb_n0_db` and `code_rate`.
///
/// Computes `10^(-eb_n0_db / 10) / (2 * code_rate)` with a log-domain fallback.
pub fn variance_from_eb_n0_db(eb_n0_db: f64, code_rate: f64) -> Result<f64, ConfigError> {
    if !eb_n0_db.is_finite() {
        return Err(ConfigError::InvalidParameter {
            parameter: "eb_n0_db",
            value: eb_n0_db,
        });
    }
    if !code_rate.is_finite() || code_rate <= 0.0 || code_rate > 1.0 {
        return Err(ConfigError::InvalidParameter {
            parameter: "code_rate",
            value: code_rate,
        });
    }
    let num = 10.0_f64.powf(-eb_n0_db / 10.0);
    let den = 2.0 * code_rate;
    let direct = if num.is_finite() && num > 0.0 && den.is_finite() && den > 0.0 {
        num / den
    } else {
        let log_var = (-eb_n0_db / 10.0) * LN_10 - den.ln();
        log_var.exp()
    };
    if direct.is_finite() && direct > 0.0 {
        Ok(direct)
    } else {
        Err(ConfigError::UnrepresentableScale {
            parameter: "variance",
        })
    }
}

/// Noise standard deviation `sigma = sqrt(signal_power) / sqrt(snr_linear)` for real vectors.
///
/// Roots numerator and denominator separately so extreme ratios (such as
/// `signal_power = 1e300, snr_linear = 1e-100`) stay representable when `sigma` is finite.
pub fn sigma_from_snr_linear(signal_power: f64, snr_linear: f64) -> Result<f64, ConfigError> {
    if !signal_power.is_finite() || signal_power < 0.0 {
        return Err(ConfigError::InvalidParameter {
            parameter: "signal_power",
            value: signal_power,
        });
    }
    if !snr_linear.is_finite() || snr_linear <= 0.0 {
        return Err(ConfigError::InvalidParameter {
            parameter: "snr_linear",
            value: snr_linear,
        });
    }
    if signal_power == 0.0 {
        return Ok(0.0);
    }
    let sigma = signal_power.sqrt() / snr_linear.sqrt();
    if sigma.is_finite() && sigma > 0.0 {
        Ok(sigma)
    } else {
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    }
}

/// Uncoded BPSK bit-error rate over AWGN at `eb_n0_db` (Eb/N0 in dB): `0.5 * erfc(sqrt(gamma))`.
///
/// Uses W. J. Cody's three-region rational `CALERF` approximation with split
/// exponent scaling and preserves representable IEEE binary64 subnormals down
/// to the underflow floor (`eb_n0_db >= 29.0` returns `0.0`).
#[must_use]
pub fn bpsk_ber_awgn(eb_n0_db: f64) -> f64 {
    if eb_n0_db.is_nan() {
        return f64::NAN;
    }
    if eb_n0_db == f64::NEG_INFINITY {
        return 0.5;
    }
    if eb_n0_db == f64::INFINITY || eb_n0_db >= 29.0 {
        return 0.0;
    }
    let x = 10.0_f64.powf(eb_n0_db / 20.0);
    if x >= 28.0 {
        return 0.0;
    }
    0.5 * erfc_cody(x)
}

/// Average uncoded BPSK bit-error rate over Rayleigh fading at `average_eb_n0_db`.
///
/// Uses a dual-branch rationalized formulation avoiding both cancellation and
/// `inf / inf` overflow (`3090 dB` remains positive subnormal; `+inf` gives `0.0`).
#[must_use]
pub fn bpsk_ber_rayleigh(average_eb_n0_db: f64) -> f64 {
    if average_eb_n0_db.is_nan() {
        return f64::NAN;
    }
    if average_eb_n0_db == f64::NEG_INFINITY {
        return 0.5;
    }
    if average_eb_n0_db == f64::INFINITY {
        return 0.0;
    }
    if average_eb_n0_db <= 0.0 {
        let g = 10.0_f64.powf(average_eb_n0_db / 10.0);
        let s = (g / (1.0 + g)).sqrt();
        0.5 * (1.0 - s)
    } else {
        let u = 10.0_f64.powf(-average_eb_n0_db / 20.0);
        let r = (1.0 + u * u).sqrt();
        (u / (2.0 * r * (r + 1.0))) * u
    }
}

fn erfc_cody(x: f64) -> f64 {
    debug_assert!((0.0..28.0).contains(&x));
    if x <= THRESH {
        let ysq = if x > XSMALL { x * x } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf = x * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf
    } else if x <= 4.0 {
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        let erfcx = (xnum + C[7]) / (xden + D[7]);
        let a = (x * 16.0).trunc() / 16.0;
        let d = (x - a) * (x + a);
        (-a * a).exp() * (-d).exp() * erfcx
    } else {
        let ysq = 1.0 / (x * x);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let tail = ysq * (xnum + P[4]) / (xden + Q[4]);
        let erfcx = (SQRPI - tail) / x;
        let a = (x * 16.0).trunc() / 16.0;
        let d = (x - a) * (x + a);
        let a2 = a * a;
        if a2 > 708.0 {
            let half_exp = (-0.5 * a2).exp();
            ((erfcx * (-d).exp()) * half_exp) * half_exp
        } else {
            (-a2).exp() * (-d).exp() * erfcx
        }
    }
}
