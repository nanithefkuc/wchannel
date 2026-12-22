//! Mathematical, replay, statistical, and error-edge verification for `wchannel`
//! constellations, `ComplexAwgn`, `FlatFading` (+ per-block MMSE CSI),
//! faded `BiAwgn`, `OrthogonalAwgn`, and higher-order `snr` helpers.

use core::f64::consts::PI;
use core::num::NonZeroU64;

use wchannel::binary::Bits;
use wchannel::error::{ChannelError, ConfigError};
use wchannel::observation::{
    BiAwgn, Coherence, ComplexAwgn, FadingLaw, FlatFading, Labeling, OrthogonalAwgn,
    modulate_bits_into, modulate_into, pam_into, psk_into, qam_into,
};
use wchannel::rng::{Domain, FrameAddress, Seed};
use wchannel::snr::{
    bpsk_ber_awgn, bpsk_ber_rayleigh, es_n0_db_from_eb_n0_db, pam_ser_awgn, qam_ser_awgn,
    sigma_from_eb_n0_db, sigma_from_eb_n0_db_with_efficiency, sigma_from_es_n0_db,
    variance_from_eb_n0_db, variance_from_eb_n0_db_with_efficiency, variance_from_es_n0_db,
};

fn assert_unit_energy(points: &[[f32; 2]], tol: f64) {
    let avg: f64 = points
        .iter()
        .map(|&[re, im]| f64::from(re) * f64::from(re) + f64::from(im) * f64::from(im))
        .sum::<f64>()
        / (points.len() as f64);
    assert!(
        (avg - 1.0).abs() < tol,
        "average energy {avg} differed from 1.0 by {}",
        (avg - 1.0).abs()
    );
}

#[test]
fn constellations_match_3gpp_38_211_energy_and_gray_adjacency() {
    // 1. PAM (M = 2 matches BPSK 0 -> +1, 1 -> -1 for both Natural and Gray).
    for labeling in [Labeling::Natural, Labeling::Gray] {
        let mut p2 = [[0.0_f32; 2]; 2];
        pam_into(labeling, &mut p2).unwrap();
        assert_eq!(p2[0], [1.0, 0.0]);
        assert_eq!(p2[1], [-1.0, 0.0]);
    }

    // 3GPP nested Gray 4-PAM, 8-PAM, 16-PAM: unit energy, zero mean, 1-bit neighbor Gray adjacency.
    for m in [4usize, 8, 16] {
        let mut pts = vec![[0.0_f32; 2]; m];
        pam_into(Labeling::Gray, &mut pts).unwrap();
        assert_unit_energy(&pts, 1e-6);
        let mean: f64 = pts.iter().map(|p| f64::from(p[0])).sum::<f64>() / (m as f64);
        assert!(mean.abs() < 1e-6);
        for (a, p) in pts.iter().enumerate() {
            assert_eq!(p[1], 0.0);
            // Bit 0 is always the sign bit: 0 -> +, 1 -> -.
            if (a & 1) == 0 {
                assert!(p[0] > 0.0);
            } else {
                assert!(p[0] < 0.0);
            }
        }
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| pts[a][0].total_cmp(&pts[b][0]));
        for pair in order.windows(2) {
            assert_eq!(
                (pair[0] ^ pair[1]).count_ones(),
                1,
                "PAM-{m} neighbors {:?} not Gray-adjacent",
                pair
            );
        }
    }

    // Odd-prime Natural PAM and PSK (q = 3, 5, 7, 17).
    for q in [3usize, 5, 7, 17] {
        let mut pam = vec![[0.0_f32; 2]; q];
        pam_into(Labeling::Natural, &mut pam).unwrap();
        assert_unit_energy(&pam, 1e-6);
        for pair in pam.windows(2) {
            assert!(
                pair[0][0] > pair[1][0],
                "Natural PAM must descend from +max"
            );
        }

        let mut psk = vec![[0.0_f32; 2]; q];
        psk_into(Labeling::Natural, &mut psk).unwrap();
        assert_unit_energy(&psk, 1e-6);
        assert_eq!(psk[0], [1.0, 0.0]);
    }

    // PSK exact cardinals and Gray cyclic adjacency.
    let mut psk2 = [[0.0_f32; 2]; 2];
    psk_into(Labeling::Gray, &mut psk2).unwrap();
    assert_eq!(psk2[0], [1.0, 0.0]);
    assert_eq!(psk2[1], [-1.0, 0.0]);

    let mut psk4 = [[0.0_f32; 2]; 4];
    psk_into(Labeling::Gray, &mut psk4).unwrap();
    assert_eq!(psk4[0], [1.0, 0.0]);
    assert_eq!(psk4[1], [0.0, 1.0]);
    assert_eq!(psk4[3], [-1.0, 0.0]);
    assert_eq!(psk4[2], [0.0, -1.0]);

    let mut psk8 = [[0.0_f32; 2]; 8];
    psk_into(Labeling::Gray, &mut psk8).unwrap();
    assert_unit_energy(&psk8, 1e-6);
    for k in 0..8usize {
        let l0 = k ^ (k >> 1);
        let l1 = ((k + 1) % 8) ^ (((k + 1) % 8) >> 1);
        assert_eq!((l0 ^ l1).count_ones(), 1);
    }

    // 3GPP TS 38.211 §5.1.3 QPSK (M = 4).
    let mut qpsk = [[0.0_f32; 2]; 4];
    qam_into(&mut qpsk).unwrap();
    let s2 = (0.5_f64).sqrt() as f32;
    assert_eq!(qpsk[0], [s2, s2]);
    assert_eq!(qpsk[1], [-s2, s2]);
    assert_eq!(qpsk[2], [s2, -s2]);
    assert_eq!(qpsk[3], [-s2, -s2]);

    // 3GPP TS 38.211 §5.1.4 16-QAM exact formula check.
    let mut qam16 = [[0.0_f32; 2]; 16];
    qam_into(&mut qam16).unwrap();
    assert_unit_energy(&qam16, 1e-6);
    let inv_s10 = (1.0 / 10.0_f64).sqrt();
    for (a, &pt) in qam16.iter().enumerate() {
        let b0 = f64::from((a & 1) as u8);
        let b1 = f64::from(((a >> 1) & 1) as u8);
        let b2 = f64::from(((a >> 2) & 1) as u8);
        let b3 = f64::from(((a >> 3) & 1) as u8);
        let exp_i = ((1.0 - 2.0 * b0) * (2.0 - (1.0 - 2.0 * b2)) * inv_s10) as f32;
        let exp_q = ((1.0 - 2.0 * b1) * (2.0 - (1.0 - 2.0 * b3)) * inv_s10) as f32;
        assert_eq!(pt, [exp_i, exp_q], "16-QAM label {a} mismatch");
    }

    // 3GPP TS 38.211 §5.1.5 64-QAM exact formula check.
    let mut qam64 = [[0.0_f32; 2]; 64];
    qam_into(&mut qam64).unwrap();
    assert_unit_energy(&qam64, 1e-6);
    let inv_s42 = (1.0 / 42.0_f64).sqrt();
    for (a, &pt) in qam64.iter().enumerate() {
        let b = |j: usize| f64::from(((a >> j) & 1) as u8);
        let exp_i = ((1.0 - 2.0 * b(0))
            * (4.0 - (1.0 - 2.0 * b(2)) * (2.0 - (1.0 - 2.0 * b(4))))
            * inv_s42) as f32;
        let exp_q = ((1.0 - 2.0 * b(1))
            * (4.0 - (1.0 - 2.0 * b(3)) * (2.0 - (1.0 - 2.0 * b(5))))
            * inv_s42) as f32;
        assert_eq!(pt, [exp_i, exp_q], "64-QAM label {a} mismatch");
    }

    // 3GPP TS 38.211 §5.1.6 256-QAM exact formula check.
    let mut qam256 = [[0.0_f32; 2]; 256];
    qam_into(&mut qam256).unwrap();
    assert_unit_energy(&qam256, 1e-6);
    let inv_s170 = (1.0 / 170.0_f64).sqrt();
    for (a, &pt) in qam256.iter().enumerate() {
        let b = |j: usize| f64::from(((a >> j) & 1) as u8);
        let exp_i = ((1.0 - 2.0 * b(0))
            * (8.0 - (1.0 - 2.0 * b(2)) * (4.0 - (1.0 - 2.0 * b(4)) * (2.0 - (1.0 - 2.0 * b(6)))))
            * inv_s170) as f32;
        let exp_q = ((1.0 - 2.0 * b(1))
            * (8.0 - (1.0 - 2.0 * b(3)) * (4.0 - (1.0 - 2.0 * b(5)) * (2.0 - (1.0 - 2.0 * b(7)))))
            * inv_s170) as f32;
        assert_eq!(pt, [exp_i, exp_q], "256-QAM label {a} mismatch");
    }

    // Nearest-neighbor Gray check on 16-QAM.
    let d_min = 2.0 * inv_s10;
    for i in 0..16usize {
        for j in (i + 1)..16usize {
            let dx = f64::from(qam16[i][0]) - f64::from(qam16[j][0]);
            let dy = f64::from(qam16[i][1]) - f64::from(qam16[j][1]);
            let dist = dx.hypot(dy);
            if (dist - d_min).abs() < 1e-5 {
                assert_eq!((i ^ j).count_ones(), 1, "16-QAM ({i}, {j}) not Gray");
            }
        }
    }
}

#[test]
fn modulate_layouts_and_replay_invariants() {
    let mut qam16 = [[0.0_f32; 2]; 16];
    qam_into(&mut qam16).unwrap();

    // Unpacked, LSB-packed, MSB-packed must produce identical modulated symbols.
    let labels: [u8; 8] = [0, 1, 2, 3, 5, 10, 12, 15];
    let mut unpacked = [0u8; 32];
    let mut lsb = [0u8; 4];
    let mut msb = [0u8; 4];
    for (s, &lab) in labels.iter().enumerate() {
        for j in 0..4usize {
            let bit = (lab >> j) & 1;
            let idx = s * 4 + j;
            unpacked[idx] = bit;
            if bit != 0 {
                lsb[idx / 8] |= 1u8 << (idx % 8);
                msb[idx / 8] |= 0x80u8 >> (idx % 8);
            }
        }
    }

    let mut out_sym = [[0.0_f32; 2]; 8];
    let mut out_unp = [[0.0_f32; 2]; 8];
    let mut out_lsb = [[0.0_f32; 2]; 8];
    let mut out_msb = [[0.0_f32; 2]; 8];
    modulate_into(&qam16, &labels, &mut out_sym).unwrap();
    modulate_bits_into(&qam16, Bits::unpacked(&unpacked), &mut out_unp).unwrap();
    modulate_bits_into(&qam16, Bits::lsb(&lsb, 32), &mut out_lsb).unwrap();
    modulate_bits_into(&qam16, Bits::msb(&msb, 32), &mut out_msb).unwrap();
    assert_eq!(out_sym, out_unp);
    assert_eq!(out_sym, out_lsb);
    assert_eq!(out_sym, out_msb);

    // BiAwgn::apply_faded_into with unity amplitudes == BiAwgn::apply_into bit-for-bit.
    let key = Seed::new(0xFA_DE01).frame(FrameAddress { link: 3, frame: 9 });
    let mut ch_a = BiAwgn::from_eb_n0_db(key, 2.5, 0.5).unwrap();
    let mut ch_b = BiAwgn::from_eb_n0_db(key, 2.5, 0.5).unwrap();
    let ones = [1.0_f32; 32];
    let mut rx_a = [0.0_f32; 32];
    let mut rx_b = [0.0_f32; 32];
    ch_a.apply_into(Bits::unpacked(&unpacked), &mut rx_a)
        .unwrap();
    ch_b.apply_faded_into(Bits::unpacked(&unpacked), &ones, &mut rx_b)
        .unwrap();
    assert_eq!(rx_a, rx_b);

    // BiAwgn::with_faded_noise_into matches apply_faded_into with Domain::Gaussian corpus.
    let mut z32 = [0.0_f32; 32];
    key.rng(Domain::Gaussian).fill_standard_normal_f32(&mut z32);
    let amps = [0.75_f32; 32];
    let mut ch_c = BiAwgn::from_eb_n0_db(key, 2.5, 0.5).unwrap();
    let mut rx_c = [0.0_f32; 32];
    let mut rx_d = [0.0_f32; 32];
    ch_c.apply_faded_into(Bits::unpacked(&unpacked), &amps, &mut rx_c)
        .unwrap();
    ch_c.with_faded_noise_into(Bits::unpacked(&unpacked), &amps, &z32, &mut rx_d)
        .unwrap();
    assert_eq!(rx_c, rx_d);

    // FlatFading: Rayleigh == Rician { k_factor: 0.0 } bit-for-bit, split-call & clone invariance,
    // and CSI error does NOT perturb Domain::Fading gains.
    let block4 = Coherence::Block {
        len: NonZeroU64::new(4).unwrap(),
    };
    let mut f_ray = FlatFading::new(key, FadingLaw::Rayleigh, block4).unwrap();
    let mut f_ric0 = FlatFading::new(key, FadingLaw::Rician { k_factor: 0.0 }, block4).unwrap();
    let mut g_ray = [[0.0_f32; 2]; 15];
    let mut g_ric0 = [[0.0_f32; 2]; 15];
    f_ray.fill_into(&mut g_ray);
    f_ric0.fill_into(&mut g_ric0);
    assert_eq!(g_ray, g_ric0);

    // Split across block boundaries + interleaved fill methods + CSI independence.
    let mut f_whole = FlatFading::new(key, FadingLaw::Rician { k_factor: 2.5 }, block4)
        .unwrap()
        .with_csi_error(0.1)
        .unwrap();
    let mut f_split = f_whole.clone();
    let mut f_no_csi = FlatFading::new(key, FadingLaw::Rician { k_factor: 2.5 }, block4).unwrap();

    let mut g_whole = [[0.0_f32; 2]; 14];
    let mut hat_whole = [[0.0_f32; 2]; 14];
    f_whole.fill_with_estimates_into(&mut g_whole, &mut hat_whole);

    let mut g_no_csi = [[0.0_f32; 2]; 14];
    let mut hat_exact = [[0.0_f32; 2]; 14];
    f_no_csi.fill_with_estimates_into(&mut g_no_csi, &mut hat_exact);
    assert_eq!(g_whole, g_no_csi);
    assert_eq!(g_no_csi, hat_exact);

    // Split: empty call -> 2 via fill_into -> 3 via fill_amplitudes_into -> 9 via fill_with_estimates_into.
    f_split.fill_into(&mut []);
    let mut g_part1 = [[0.0_f32; 2]; 2];
    f_split.fill_into(&mut g_part1);
    assert_eq!(g_part1, g_whole[..2]);
    let mut a_part2 = [0.0_f32; 3];
    f_split.fill_amplitudes_into(&mut a_part2);
    for (idx, &amp) in a_part2.iter().enumerate() {
        let h = g_whole[2 + idx];
        let expected = f64::from(h[0]).hypot(f64::from(h[1])) as f32;
        assert!((amp - expected).abs() < 1e-6);
    }
    let mut f_cloned = f_split.clone();
    let mut g_part3 = [[0.0_f32; 2]; 9];
    let mut hat_part3 = [[0.0_f32; 2]; 9];
    f_split.fill_with_estimates_into(&mut g_part3, &mut hat_part3);
    assert_eq!(g_part3, g_whole[5..]);
    assert_eq!(hat_part3, hat_whole[5..]);

    let mut g_clone = [[0.0_f32; 2]; 9];
    let mut hat_clone = [[0.0_f32; 2]; 9];
    f_cloned.fill_with_estimates_into(&mut g_clone, &mut hat_clone);
    assert_eq!(g_clone, g_part3);
    assert_eq!(hat_clone, hat_part3);

    // ComplexAwgn::apply_faded_into matches with_noise_into on Domain::Gaussian corpus.
    let mut c_awgn = ComplexAwgn::from_es_n0_db(key, 7.0).unwrap();
    let mut c_rx1 = [[0.0_f32; 2]; 8];
    let mut c_rx2 = [[0.0_f32; 2]; 8];
    c_awgn
        .apply_faded_into(&out_sym, &g_whole[..8], &mut c_rx1)
        .unwrap();
    let mut z_iq_flat = [0.0_f32; 16];
    key.rng(Domain::Gaussian)
        .fill_standard_normal_f32(&mut z_iq_flat);
    let mut z_iq = [[0.0_f32; 2]; 8];
    for i in 0..8 {
        z_iq[i] = [z_iq_flat[2 * i], z_iq_flat[2 * i + 1]];
    }
    c_awgn
        .with_noise_into(&out_sym, Some(&g_whole[..8]), &z_iq, &mut c_rx2)
        .unwrap();
    assert_eq!(c_rx1, c_rx2);

    // OrthogonalAwgn::apply_into matches with_noise_into and sigma == 0 consumes zero draws.
    let q = 5usize;
    let ortho_labels: [u8; 4] = [0, 2, 4, 1];
    let mut ortho = OrthogonalAwgn::from_eb_n0_db(key, q, 3.0, 0.5).unwrap();
    let mut o_rx1 = [0.0_f32; 20];
    let mut o_rx2 = [0.0_f32; 20];
    ortho.apply_into(&ortho_labels, &mut o_rx1).unwrap();
    let mut o_z = [0.0_f32; 20];
    key.rng(Domain::Gaussian).fill_standard_normal_f32(&mut o_z);
    ortho
        .with_noise_into(&ortho_labels, &o_z, &mut o_rx2)
        .unwrap();
    assert_eq!(o_rx1, o_rx2);

    let mut ortho0 = OrthogonalAwgn::new(key, q, 0.0).unwrap();
    let mut o_clean = [9.0_f32; 20];
    ortho0.apply_into(&ortho_labels, &mut o_clean).unwrap();
    for (i, &lab) in ortho_labels.iter().enumerate() {
        for r in 0..q {
            assert_eq!(
                o_clean[i * q + r],
                if r == lab as usize { 1.0 } else { 0.0 }
            );
        }
    }
}

#[test]
fn snr_helpers_exact_identities_and_edges() {
    // Equivalence with legacy BPSK formulas at eta = code_rate <= 1.
    for db in [-10.0, 0.0, 4.5, 25.0] {
        for r in [0.25, 0.5, 1.0] {
            assert!(
                (sigma_from_eb_n0_db(db, r).unwrap()
                    - sigma_from_eb_n0_db_with_efficiency(db, r).unwrap())
                .abs()
                    < 1e-15
            );
            assert!(
                (variance_from_eb_n0_db(db, r).unwrap()
                    - variance_from_eb_n0_db_with_efficiency(db, r).unwrap())
                .abs()
                    < 1e-15
            );
        }
        assert!(
            (sigma_from_es_n0_db(db).unwrap()
                - sigma_from_eb_n0_db_with_efficiency(db, 1.0).unwrap())
            .abs()
                < 1e-15
        );
        assert!(
            (variance_from_es_n0_db(db).unwrap()
                - variance_from_eb_n0_db_with_efficiency(db, 1.0).unwrap())
            .abs()
                < 1e-15
        );
    }

    // Efficiency > 1 (rate 3/4 16-QAM => eta = 3.0 bits/sym).
    let es_db = es_n0_db_from_eb_n0_db(4.0, 3.0).unwrap();
    let s1 = sigma_from_es_n0_db(es_db).unwrap();
    let s2 = sigma_from_eb_n0_db_with_efficiency(4.0, 3.0).unwrap();
    assert!((s1 - s2).abs() < 1e-14);
    let v1 = variance_from_es_n0_db(es_db).unwrap();
    let v2 = variance_from_eb_n0_db_with_efficiency(4.0, 3.0).unwrap();
    assert!((v1 - v2).abs() < 1e-14);
    assert!((s1 * s1 - v1).abs() < 1e-14);

    // Log-domain extreme-scale survival.
    assert!(sigma_from_es_n0_db(6000.0).unwrap() > 0.0);
    assert!(variance_from_es_n0_db(3000.0).unwrap() > 0.0);
    assert!(sigma_from_eb_n0_db_with_efficiency(-6000.0, 1e300).unwrap() > 0.0);
    assert!(variance_from_eb_n0_db_with_efficiency(-3000.0, 1e300).unwrap() > 0.0);

    // PAM(2) SER == BPSK AWGN BER, QAM(4) SER == 1 - (1 - Q(sqrt(gamma_s)))^2.
    for db in [-5.0, 0.0, 6.0, 15.0] {
        let p2 = pam_ser_awgn(2, db).unwrap();
        let b = bpsk_ber_awgn(db);
        assert!((p2 - b).abs() < 1e-15);

        let q4 = qam_ser_awgn(4, db).unwrap();
        let p_axis = bpsk_ber_awgn(db - 10.0 * 2.0_f64.log10());
        let expected_q4 = p_axis * (2.0 - p_axis);
        assert!((q4 - expected_q4).abs() < 1e-14);
    }

    // Endpoints for PAM/QAM SER.
    assert!(pam_ser_awgn(4, f64::NAN).unwrap().is_nan());
    assert_eq!(pam_ser_awgn(4, f64::NEG_INFINITY).unwrap(), 0.75);
    assert_eq!(pam_ser_awgn(4, f64::INFINITY).unwrap(), 0.0);
    assert_eq!(pam_ser_awgn(4, 500.0).unwrap(), 0.0);
    assert!(qam_ser_awgn(16, f64::NAN).unwrap().is_nan());
    assert!((qam_ser_awgn(16, f64::NEG_INFINITY).unwrap() - 15.0 / 16.0).abs() < 1e-15);
    assert_eq!(qam_ser_awgn(16, f64::INFINITY).unwrap(), 0.0);
    assert_eq!(qam_ser_awgn(16, 500.0).unwrap(), 0.0);

    // Invalid parameters.
    assert!(matches!(
        es_n0_db_from_eb_n0_db(f64::NAN, 1.0),
        Err(ConfigError::InvalidParameter {
            parameter: "eb_n0_db",
            ..
        })
    ));
    assert!(matches!(
        es_n0_db_from_eb_n0_db(0.0, 0.0),
        Err(ConfigError::InvalidParameter {
            parameter: "bits_per_symbol",
            ..
        })
    ));
    assert!(matches!(
        sigma_from_es_n0_db(f64::INFINITY),
        Err(ConfigError::InvalidParameter {
            parameter: "es_n0_db",
            ..
        })
    ));
    assert!(matches!(
        variance_from_es_n0_db(f64::NEG_INFINITY),
        Err(ConfigError::InvalidParameter {
            parameter: "es_n0_db",
            ..
        })
    ));
    assert!(matches!(
        sigma_from_eb_n0_db_with_efficiency(0.0, -1.0),
        Err(ConfigError::InvalidParameter {
            parameter: "bits_per_symbol",
            ..
        })
    ));
    assert!(matches!(
        variance_from_eb_n0_db_with_efficiency(f64::NAN, 2.0),
        Err(ConfigError::InvalidParameter {
            parameter: "eb_n0_db",
            ..
        })
    ));
    assert!(matches!(
        pam_ser_awgn(1, 5.0),
        Err(ConfigError::InvalidAlphabet { q: 1 })
    ));
    assert!(matches!(
        qam_ser_awgn(8, 5.0),
        Err(ConfigError::InvalidAlphabet { q: 8 })
    ));
    assert!(matches!(
        qam_ser_awgn(2, 5.0),
        Err(ConfigError::InvalidAlphabet { q: 2 })
    ));
}

/// 16-node Gauss-Legendre rule on `[0, pi/2]` for Craig's exact Rician BPSK BER integral.
fn bpsk_ber_rician_oracle(k: f64, average_eb_n0_db: f64) -> f64 {
    // 16-point Gauss-Legendre nodes/weights on [-1, 1] (symmetric pairs).
    const NODES: [f64; 8] = [
        0.095_012_509_837_637_44,
        0.281_603_550_779_258_9,
        0.458_016_777_657_227_4,
        0.617_876_244_402_643_8,
        0.755_404_408_355_003,
        0.865_631_202_387_831_8,
        0.944_575_023_073_232_6,
        0.989_400_934_991_649_9,
    ];
    const WEIGHTS: [f64; 8] = [
        0.189_450_610_455_068_5,
        0.182_603_415_044_923_58,
        0.169_156_519_395_002_54,
        0.149_595_988_816_576_74,
        0.124_628_971_255_533_88,
        0.095_158_511_682_492_79,
        0.062_253_523_938_647_894,
        0.027_152_459_411_754_095,
    ];
    let gamma = 10.0_f64.powf(average_eb_n0_db / 10.0);
    let half = PI / 4.0;
    let integrand = |theta: f64| {
        let s2 = theta.sin().powi(2);
        let denom = (1.0 + k) * s2 + gamma;
        ((1.0 + k) * s2 / denom) * (-(k * gamma) / denom).exp()
    };
    let mut sum = 0.0;
    for (&x, &w) in NODES.iter().zip(&WEIGHTS) {
        sum += w * (integrand(half * (1.0 + x)) + integrand(half * (1.0 - x)));
    }
    (half / PI) * sum
}

/// Trapezoidal quadrature of `1 - integral phi(z) Phi(z + 1/sigma)^(q-1) dz` on `[-12, 12]`.
fn orthogonal_ser_oracle(q: usize, sigma: f64) -> f64 {
    let steps = 4096usize;
    let lo = -12.0_f64;
    let hi = 12.0_f64;
    let h = (hi - lo) / (steps as f64);
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    // Standard normal CDF Phi(t) = 1 - Q(t) = 1 - bpsk_ber_awgn(20*log10(t/sqrt(2))) for t > 0.
    let phi_cdf = |t: f64| -> f64 {
        if t == 0.0 {
            0.5
        } else if t > 0.0 {
            let db = 20.0 * (t / core::f64::consts::SQRT_2).log10();
            1.0 - bpsk_ber_awgn(db)
        } else {
            let db = 20.0 * ((-t) / core::f64::consts::SQRT_2).log10();
            bpsk_ber_awgn(db)
        }
    };
    let shift = 1.0 / sigma;
    let mut acc = 0.0;
    for i in 0..=steps {
        let z = lo + (i as f64) * h;
        let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
        let pdf = inv_sqrt_2pi * (-0.5 * z * z).exp();
        acc += weight * pdf * phi_cdf(z + shift).powi((q - 1) as i32);
    }
    1.0 - acc * h
}

#[test]
fn statistical_ser_fading_mmse_and_orthogonal_oracles() {
    let seed = Seed::new(0x57A7_1571_C501);

    // 1. 4-PAM and 16-QAM Monte Carlo SER match pam_ser_awgn / qam_ser_awgn within 5 SE.
    let n = 80_000usize;
    let mut pam4 = [[0.0_f32; 2]; 4];
    pam_into(Labeling::Gray, &mut pam4).unwrap();
    let labels4: Vec<u8> = (0..n).map(|i| (i % 4) as u8).collect();
    let mut tx = vec![[0.0_f32; 2]; n];
    let mut rx = vec![[0.0_f32; 2]; n];
    modulate_into(&pam4, &labels4, &mut tx).unwrap();
    let es_pam = 7.0;
    let mut ch_pam = ComplexAwgn::from_es_n0_db(seed.stream(1), es_pam).unwrap();
    ch_pam.apply_into(&tx, &mut rx).unwrap();
    let errs_pam = rx
        .iter()
        .zip(&labels4)
        .filter(|&(&y, &lab)| {
            let best = pam4
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (y[0] - a[0]).powi(2);
                    let db = (y[0] - b[0]).powi(2);
                    da.total_cmp(&db)
                })
                .unwrap()
                .0;
            best != lab as usize
        })
        .count();
    let p_pam = pam_ser_awgn(4, es_pam).unwrap();
    let se_pam = (p_pam * (1.0 - p_pam) / (n as f64)).sqrt();
    let emp_pam = errs_pam as f64 / (n as f64);
    assert!(
        (emp_pam - p_pam).abs() < 5.0 * se_pam,
        "4-PAM SER {emp_pam} vs exact {p_pam} (5*SE={})",
        5.0 * se_pam
    );

    let mut qam16 = [[0.0_f32; 2]; 16];
    qam_into(&mut qam16).unwrap();
    let labels16: Vec<u8> = (0..n).map(|i| (i % 16) as u8).collect();
    modulate_into(&qam16, &labels16, &mut tx).unwrap();
    let es_qam = 10.0;
    let mut ch_qam = ComplexAwgn::from_es_n0_db(seed.stream(2), es_qam).unwrap();
    ch_qam.apply_into(&tx, &mut rx).unwrap();
    let errs_qam = rx
        .iter()
        .zip(&labels16)
        .filter(|&(&y, &lab)| {
            let best = qam16
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (y[0] - a[0]).powi(2) + (y[1] - a[1]).powi(2);
                    let db = (y[0] - b[0]).powi(2) + (y[1] - b[1]).powi(2);
                    da.total_cmp(&db)
                })
                .unwrap()
                .0;
            best != lab as usize
        })
        .count();
    let p_qam = qam_ser_awgn(16, es_qam).unwrap();
    let se_qam = (p_qam * (1.0 - p_qam) / (n as f64)).sqrt();
    let emp_qam = errs_qam as f64 / (n as f64);
    assert!(
        (emp_qam - p_qam).abs() < 5.0 * se_qam,
        "16-QAM SER {emp_qam} vs exact {p_qam} (5*SE={})",
        5.0 * se_qam
    );

    // 2. Rayleigh and Rician (K=3) coherent BPSK BER + fading power & MMSE orthogonality.
    let m_fade = 100_000usize;
    let fast = Coherence::Block {
        len: NonZeroU64::new(1).unwrap(),
    };
    let eb_db = 4.0;
    let bits = vec![0u8; m_fade];
    let mut amps = vec![0.0_f32; m_fade];
    let mut rx_r = vec![0.0_f32; m_fade];

    let mut f_ray = FlatFading::new(seed.stream(3), FadingLaw::Rayleigh, fast).unwrap();
    f_ray.fill_amplitudes_into(&mut amps);
    let mut b_ray = BiAwgn::from_eb_n0_db(seed.stream(3), eb_db, 1.0).unwrap();
    b_ray
        .apply_faded_into(Bits::unpacked(&bits), &amps, &mut rx_r)
        .unwrap();
    let emp_ray = rx_r.iter().filter(|&&y| y < 0.0).count() as f64 / (m_fade as f64);
    let exp_ray = bpsk_ber_rayleigh(eb_db);
    let se_ray = (exp_ray * (1.0 - exp_ray) / (m_fade as f64)).sqrt();
    assert!(
        (emp_ray - exp_ray).abs() < 5.0 * se_ray,
        "Rayleigh BER {emp_ray} vs exact {exp_ray}"
    );

    // Rician K = 3.0 BER vs Craig MGF oracle + variance of |h|^2 + exact MMSE CSI orthogonality.
    let k_ric = 3.0;
    let err_var = 0.08;
    let mut f_ric = FlatFading::new(seed.stream(4), FadingLaw::Rician { k_factor: k_ric }, fast)
        .unwrap()
        .with_csi_error(err_var)
        .unwrap();
    assert_eq!(f_ric.csi_error_variance(), err_var);
    let mut gains = vec![[0.0_f32; 2]; m_fade];
    let mut hats = vec![[0.0_f32; 2]; m_fade];
    f_ric.fill_with_estimates_into(&mut gains, &mut hats);

    let mut mean_p = 0.0;
    let mut mean_p2 = 0.0;
    let mut mean_err2 = 0.0;
    let mut cross_re = 0.0;
    let mut cross_im = 0.0;
    for (i, (&h, &hat)) in gains.iter().zip(&hats).enumerate() {
        let h_re = f64::from(h[0]);
        let h_im = f64::from(h[1]);
        let p = h_re * h_re + h_im * h_im;
        mean_p += p;
        mean_p2 += p * p;
        amps[i] = p.sqrt() as f32;

        let e_re = h_re - f64::from(hat[0]);
        let e_im = h_im - f64::from(hat[1]);
        mean_err2 += e_re * e_re + e_im * e_im;
        // E[(h - h_hat) * conj(h_hat)] == 0 by orthogonality principle.
        cross_re += e_re * f64::from(hat[0]) + e_im * f64::from(hat[1]);
        cross_im += e_im * f64::from(hat[0]) - e_re * f64::from(hat[1]);
    }
    mean_p /= m_fade as f64;
    let emp_var_p = mean_p2 / (m_fade as f64) - mean_p * mean_p;
    let exp_var_p = (1.0 + 2.0 * k_ric) / ((1.0 + k_ric) * (1.0 + k_ric));
    mean_err2 /= m_fade as f64;
    cross_re /= m_fade as f64;
    cross_im /= m_fade as f64;
    assert!((mean_p - 1.0).abs() < 0.02, "E|h|^2 = {mean_p}");
    assert!(
        (emp_var_p - exp_var_p).abs() < 0.03,
        "Var(|h|^2) = {emp_var_p} vs {exp_var_p}"
    );
    assert!(
        (mean_err2 - err_var).abs() < 0.005,
        "MMSE E|h-h_hat|^2 = {mean_err2} vs {err_var}"
    );
    assert!(cross_re.abs() < 0.01 && cross_im.abs() < 0.01);

    let mut b_ric = BiAwgn::from_eb_n0_db(seed.stream(4), eb_db, 1.0).unwrap();
    b_ric
        .apply_faded_into(Bits::unpacked(&bits), &amps, &mut rx_r)
        .unwrap();
    let emp_ric = rx_r.iter().filter(|&&y| y < 0.0).count() as f64 / (m_fade as f64);
    let exp_ric = bpsk_ber_rician_oracle(k_ric, eb_db);
    let se_ric = (exp_ric * (1.0 - exp_ric) / (m_fade as f64)).sqrt();
    assert!(
        (emp_ric - exp_ric).abs() < 5.0 * se_ric,
        "Rician BER {emp_ric} vs Craig oracle {exp_ric}"
    );
    // Sanity: Craig oracle at K = 0 matches bpsk_ber_rayleigh to 1e-12.
    assert!((bpsk_ber_rician_oracle(0.0, eb_db) - exp_ray).abs() < 1e-12);

    // 3. OrthogonalAwgn SER oracle (q = 3, q = 5) and uniform wrong-symbol symmetry.
    let n_o = 60_000usize;
    let q = 5usize;
    let sigma_o = 0.35_f32;
    let o_labels = vec![0u8; n_o];
    let mut o_rx = vec![0.0_f32; n_o * q];
    let mut ortho = OrthogonalAwgn::new(seed.stream(5), q, sigma_o).unwrap();
    ortho.apply_into(&o_labels, &mut o_rx).unwrap();
    let mut counts = [0usize; 5];
    for row in o_rx.chunks_exact(q) {
        let best = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0;
        counts[best] += 1;
    }
    let emp_ser = (n_o - counts[0]) as f64 / (n_o as f64);
    let exp_ser = orthogonal_ser_oracle(q, f64::from(sigma_o));
    let se_o = (exp_ser * (1.0 - exp_ser) / (n_o as f64)).sqrt();
    assert!(
        (emp_ser - exp_ser).abs() < 5.0 * se_o,
        "Orthogonal-5 SER {emp_ser} vs oracle {exp_ser}"
    );
    // Wrong outcomes 1..5 must be permutation-symmetric around (errors / 4).
    let expected_wrong = (n_o - counts[0]) as f64 / 4.0;
    let wrong_se = (expected_wrong * 0.75).sqrt();
    for &c in &counts[1..] {
        assert!(
            ((c as f64) - expected_wrong).abs() < 5.0 * wrong_se,
            "wrong-symbol counts {counts:?} skewed"
        );
    }
}

#[test]
fn observation_errors_overflows_and_prevalidation_preserve_rng() {
    let key = Seed::new(0xE123).stream(0);

    // Invalid constellation sizes.
    assert!(matches!(
        pam_into(Labeling::Natural, &mut [[0.0; 2]; 1]),
        Err(ConfigError::InvalidAlphabet { q: 1 })
    ));
    assert!(matches!(
        pam_into(Labeling::Gray, &mut [[0.0; 2]; 3]),
        Err(ConfigError::InvalidAlphabet { q: 3 })
    ));
    assert!(matches!(
        psk_into(Labeling::Gray, &mut [[0.0; 2]; 5]),
        Err(ConfigError::InvalidAlphabet { q: 5 })
    ));
    assert!(matches!(
        qam_into(&mut [[0.0; 2]; 8]),
        Err(ConfigError::InvalidAlphabet { q: 8 })
    ));

    // Invalid fading / CSI / ComplexAwgn / OrthogonalAwgn configs.
    let b1 = Coherence::Block {
        len: NonZeroU64::new(1).unwrap(),
    };
    assert!(matches!(
        FlatFading::new(key, FadingLaw::Rician { k_factor: -0.1 }, b1),
        Err(ConfigError::InvalidParameter {
            parameter: "k_factor",
            ..
        })
    ));
    assert!(matches!(
        FlatFading::new(
            key,
            FadingLaw::Rician {
                k_factor: f64::INFINITY
            },
            b1
        ),
        Err(ConfigError::InvalidParameter {
            parameter: "k_factor",
            ..
        })
    ));
    assert!(FlatFading::new(key, FadingLaw::Rician { k_factor: 1e200 }, b1).is_ok());
    assert!(FlatFading::new(key, FadingLaw::Rician { k_factor: 0.5 }, b1).is_ok());
    assert!(matches!(
        FlatFading::new(key, FadingLaw::Rayleigh, b1)
            .unwrap()
            .with_csi_error(1.0),
        Err(ConfigError::InvalidParameter {
            parameter: "error_variance",
            ..
        })
    ));
    assert!(
        FlatFading::new(key, FadingLaw::Rayleigh, b1)
            .unwrap()
            .with_csi_error(0.0)
            .is_ok()
    );
    assert!(matches!(
        ComplexAwgn::from_es_n0_db(key, 5000.0),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));
    assert!(matches!(
        ComplexAwgn::from_eb_n0_db_with_efficiency(key, 5000.0, 4.0),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));
    assert!(ComplexAwgn::from_eb_n0_db_with_efficiency(key, 3.0, 2.0).is_ok());
    assert!(matches!(
        OrthogonalAwgn::new(key, 1, 0.5),
        Err(ConfigError::InvalidAlphabet { q: 1 })
    ));
    assert!(matches!(
        OrthogonalAwgn::from_eb_n0_db(key, 1, 3.0, 0.5),
        Err(ConfigError::InvalidAlphabet { q: 1 })
    ));
    assert!(matches!(
        OrthogonalAwgn::from_eb_n0_db(key, 4, 3.0, 1.5),
        Err(ConfigError::InvalidParameter {
            parameter: "code_rate",
            ..
        })
    ));
    assert!(matches!(
        OrthogonalAwgn::from_eb_n0_db(key, 4, 5000.0, 0.5),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));

    // Pre-validation rejects bad inputs WITHOUT advancing RNG!
    let mut c1 = ComplexAwgn::new(key, 0.5).unwrap();
    let mut c2 = c1.clone();
    let mut dst_iq = [[0.0_f32; 2]; 2];
    assert!(matches!(
        c1.apply_into(&[[1.0, 0.0], [f32::NAN, 0.0]], &mut dst_iq),
        Err(ChannelError::NonFiniteSample { index: 1, .. })
    ));
    assert!(matches!(
        c1.apply_faded_into(
            &[[1.0, 0.0], [0.0, 1.0]],
            &[[1.0, 0.0], [0.0, f32::INFINITY]],
            &mut dst_iq
        ),
        Err(ChannelError::NonFiniteSample { index: 1, .. })
    ));
    let mut r1 = [[0.0_f32; 2]; 2];
    let mut r2 = [[0.0_f32; 2]; 2];
    c1.apply_into(&[[1.0, 0.0], [0.0, 1.0]], &mut r1).unwrap();
    c2.apply_into(&[[1.0, 0.0], [0.0, 1.0]], &mut r2).unwrap();
    assert_eq!(
        r1, r2,
        "failed pre-validation must not advance ComplexAwgn RNG"
    );

    // Zero-sigma paths & overflow checks.
    let mut c0 = ComplexAwgn::new(key, 0.0).unwrap();
    c0.apply_into(&[[1.0, -2.0], [3.0, 4.0]], &mut r1).unwrap();
    assert_eq!(r1, [[1.0, -2.0], [3.0, 4.0]]);
    c0.apply_faded_into(
        &[[1.0, 2.0], [0.0, 1.0]],
        &[[0.0, 1.0], [2.0, 0.0]],
        &mut r1,
    )
    .unwrap();
    assert_eq!(r1, [[-2.0, 1.0], [0.0, 2.0]]);
    assert!(matches!(
        c0.apply_faded_into(&[[f32::MAX, 0.0]], &[[2.0, 0.0]], &mut [[0.0; 2]; 1]),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));
    assert!(matches!(
        c0.with_noise_into(
            &[[f32::MAX, 0.0]],
            Some(&[[2.0, 0.0]]),
            &[[0.0, 0.0]],
            &mut [[0.0; 2]; 1]
        ),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));

    // BiAwgn zero-sigma faded & overflow.
    let mut b0 = BiAwgn::new(key, 0.0).unwrap();
    let mut brx = [0.0_f32; 2];
    b0.apply_faded_into(Bits::unpacked(&[0, 1]), &[2.0, 3.0], &mut brx)
        .unwrap();
    assert_eq!(brx, [2.0, -3.0]);
    assert!(matches!(
        b0.with_faded_noise_into(Bits::unpacked(&[0]), &[f32::MAX], &[0.0], &mut [0.0]),
        Ok(())
    ));
    let b1_hi = BiAwgn::new(key, 1.0).unwrap();
    assert!(matches!(
        b1_hi.with_faded_noise_into(Bits::unpacked(&[0]), &[f32::MAX], &[f32::MAX], &mut [0.0]),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));

    // modulate_into & OrthogonalAwgn InvalidSymbol.
    let mut p4 = [[0.0_f32; 2]; 4];
    pam_into(Labeling::Natural, &mut p4).unwrap();
    assert!(matches!(
        modulate_into(&p4, &[0u8, 4u8], &mut [[0.0; 2]; 2]),
        Err(ChannelError::InvalidSymbol {
            index: 1,
            value: 4,
            q: 4
        })
    ));
    let mut ortho = OrthogonalAwgn::new(key, 3, 0.5).unwrap();
    assert_eq!(ortho.order(), 3);
    assert_eq!(ortho.sigma(), 0.5);
    assert_eq!(ortho.variance(), 0.25);
    assert!(matches!(
        ortho.apply_into(&[0u8, 3u8], &mut [0.0_f32; 6]),
        Err(ChannelError::InvalidSymbol {
            index: 1,
            value: 3,
            q: 3
        })
    ));
    assert!(matches!(
        ortho.with_noise_into(&[0u8], &[f32::MAX, 0.0, 0.0], &mut [0.0_f32; 3]),
        Ok(())
    ));
    let ortho_big = OrthogonalAwgn::new(key, 2, 1e10).unwrap();
    assert!(matches!(
        ortho_big.with_noise_into(&[0u8], &[f32::MAX, 0.0], &mut [0.0_f32; 2]),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));

    // Additional coverage: ComplexAwgn accessors, overflows, zero-sigma OrthogonalAwgn,
    // subnormal CSI error underflow, and SNR extreme log-domain fallbacks.
    assert_eq!(c0.sigma(), 0.0);
    assert_eq!(c0.variance(), 0.0);
    assert!(matches!(
        ComplexAwgn::new(key, -0.5),
        Err(ConfigError::InvalidParameter {
            parameter: "sigma",
            ..
        })
    ));
    assert!(matches!(
        psk_into(Labeling::Natural, &mut [[0.0; 2]; 1]),
        Err(ConfigError::InvalidAlphabet { q: 1 })
    ));
    // ComplexAwgn non-finite imaginary component, unrepresentable sigma^2, & apply_faded_into overflow.
    assert!(matches!(
        ComplexAwgn::new(key, f32::MAX),
        Err(ConfigError::UnrepresentableScale {
            parameter: "noise_variance"
        })
    ));
    assert!(matches!(
        c1.apply_into(&[[0.0, f32::NAN]], &mut [[0.0; 2]; 1]),
        Err(ChannelError::NonFiniteSample { index: 0, .. })
    ));
    assert!(matches!(
        c1.apply_faded_into(&[[f32::MAX, 0.0]], &[[2.0, 0.0]], &mut [[0.0; 2]; 1]),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));
    // BiAwgn apply_faded_into non-finite amplitude.
    let mut b_norm = BiAwgn::new(key, 1.0).unwrap();
    assert!(matches!(
        b_norm.apply_faded_into(Bits::unpacked(&[0]), &[f32::NAN], &mut [0.0]),
        Err(ChannelError::NonFiniteSample { index: 0, .. })
    ));
    // Subnormal CSI error variance where 0.5 * error_variance underflows to 0.0.
    assert!(matches!(
        FlatFading::new(key, FadingLaw::Rayleigh, b1)
            .unwrap()
            .with_csi_error(f64::from_bits(1)),
        Err(ConfigError::UnrepresentableScale {
            parameter: "error_variance"
        })
    ));
    // Zero-sigma OrthogonalAwgn apply_into & with_noise_into + invalid symbol.
    let mut ortho0 = OrthogonalAwgn::new(key, 3, 0.0).unwrap();
    let mut o_out = [0.0_f32; 6];
    ortho0.apply_into(&[2u8, 0u8], &mut o_out).unwrap();
    assert_eq!(o_out, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    ortho0
        .with_noise_into(&[1u8, 2u8], &[1.0; 6], &mut o_out)
        .unwrap();
    assert_eq!(o_out, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(matches!(
        ortho0.with_noise_into(&[3u8], &[0.0; 3], &mut [0.0; 3]),
        Err(ChannelError::InvalidSymbol {
            index: 0,
            value: 3,
            q: 3
        })
    ));

    // SNR extreme log-domain fallback and UnrepresentableScale branches.
    assert!(sigma_from_es_n0_db(-6165.5).unwrap().is_finite());
    assert!(matches!(
        sigma_from_es_n0_db(7000.0),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));
    assert!(variance_from_es_n0_db(-3084.0).unwrap().is_finite());
    assert!(matches!(
        variance_from_es_n0_db(4000.0),
        Err(ConfigError::UnrepresentableScale {
            parameter: "variance"
        })
    ));
    assert!(matches!(
        sigma_from_eb_n0_db_with_efficiency(f64::NAN, 2.0),
        Err(ConfigError::InvalidParameter {
            parameter: "eb_n0_db",
            ..
        })
    ));
    assert!(matches!(
        sigma_from_eb_n0_db_with_efficiency(3.0, 0.0),
        Err(ConfigError::InvalidParameter {
            parameter: "bits_per_symbol",
            ..
        })
    ));
    assert!(
        sigma_from_eb_n0_db_with_efficiency(-6170.0, 100.0)
            .unwrap()
            .is_finite()
    );
    assert!(matches!(
        sigma_from_eb_n0_db_with_efficiency(7000.0, 1.0),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));
    assert!(matches!(
        variance_from_eb_n0_db_with_efficiency(f64::INFINITY, 2.0),
        Err(ConfigError::InvalidParameter {
            parameter: "eb_n0_db",
            ..
        })
    ));
    assert!(matches!(
        variance_from_eb_n0_db_with_efficiency(3.0, -1.0),
        Err(ConfigError::InvalidParameter {
            parameter: "bits_per_symbol",
            ..
        })
    ));
    assert!(
        variance_from_eb_n0_db_with_efficiency(-3090.0, 100.0)
            .unwrap()
            .is_finite()
    );
    assert!(matches!(
        variance_from_eb_n0_db_with_efficiency(4000.0, 1.0),
        Err(ConfigError::UnrepresentableScale {
            parameter: "variance"
        })
    ));
    assert_eq!(pam_ser_awgn(4, 7000.0).unwrap(), 0.0);
    assert_eq!(pam_ser_awgn(4, -7000.0).unwrap(), 0.75);
    assert_eq!(pam_ser_awgn(4, 500.0).unwrap(), 0.0);
    assert_eq!(qam_ser_awgn(16, 7000.0).unwrap(), 0.0);
    assert!((qam_ser_awgn(16, -7000.0).unwrap() - 0.9375).abs() < 1e-12);
    assert_eq!(qam_ser_awgn(16, 500.0).unwrap(), 0.0);

    // FlatFading::with_csi_error active-block reconfiguration checks.
    let b4 = Coherence::Block {
        len: NonZeroU64::new(4).unwrap(),
    };
    let mut ff_exact = FlatFading::new(key, FadingLaw::Rayleigh, b4).unwrap();
    let mut g2 = [[0.0_f32; 2]; 2];
    let mut h2 = [[0.0_f32; 2]; 2];
    ff_exact.fill_with_estimates_into(&mut g2, &mut h2);
    // Unchanged variance (0.0 -> 0.0 / -0.0) mid-block succeeds without touching state.
    let ff_exact = ff_exact.with_csi_error(-0.0).unwrap();
    assert_eq!(ff_exact.csi_error_variance(), 0.0);
    // Exact -> imperfect mid-block returns ActiveBlockReconfiguration.
    let err = ff_exact.clone().with_csi_error(0.1).unwrap_err();
    assert_eq!(err, ConfigError::ActiveBlockReconfiguration);
    assert!(format!("{err}").contains("coherence block"));
    // Completing the 4-symbol block allows reconfiguration at the block boundary (remaining == 0).
    let mut ff_exact_done = ff_exact;
    let mut g_rem = [[0.0_f32; 2]; 2];
    let mut h_rem = [[0.0_f32; 2]; 2];
    ff_exact_done.fill_with_estimates_into(&mut g_rem, &mut h_rem);
    assert_eq!(g_rem, g2);
    let mut ff_reconf = ff_exact_done.with_csi_error(0.1).unwrap();
    assert_eq!(ff_reconf.csi_error_variance(), 0.1);
    let mut g_next = [[0.0_f32; 2]; 2];
    let mut h_next = [[0.0_f32; 2]; 2];
    ff_reconf.fill_with_estimates_into(&mut g_next, &mut h_next);
    // Imperfect -> exact and imperfect -> different imperfect mid-block both fail.
    assert_eq!(
        ff_reconf.clone().with_csi_error(0.0).unwrap_err(),
        ConfigError::ActiveBlockReconfiguration
    );
    assert_eq!(
        ff_reconf.clone().with_csi_error(0.2).unwrap_err(),
        ConfigError::ActiveBlockReconfiguration
    );
    // Unchanged imperfect variance mid-block succeeds.
    assert_eq!(
        ff_reconf.with_csi_error(0.1).unwrap().csi_error_variance(),
        0.1
    );
}
