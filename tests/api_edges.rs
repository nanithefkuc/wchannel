//! Edge-case, validation, Display/Error, and alternate API wrapper coverage.

use std::error::Error as StdError;
use std::num::{NonZeroU64, NonZeroU128};

use wchannel::binary::{
    Bec, BitChannel, BitLink, Bits, BitsMut, Bsc, ErasureUnit, GEParams, GETarget, StateLaw,
    fit_fritchman1, fritchman, gap_survival_into,
};
use wchannel::error::{
    ChannelError, ConfigError, Error, FitReason, Model, NumericFailure, SolveKind,
};
use wchannel::observation::{BiAwgn, RealAwgn, add_scaled_noise_into, bpsk_with_noise_into};
use wchannel::packet::{
    CopyPlan, DeliveryParams, DeliveryQueue, DuplicationMode, JitterDist, LossModel,
    PacketGeParams, PacketGeTransitions, PacketLink,
};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{FrameAddress, SamplerVersion, Seed};
use wchannel::snr::{
    bpsk_ber_awgn, sigma_from_eb_n0_db, sigma_from_snr_linear, variance_from_eb_n0_db,
};
use wchannel::symbol::{GroupEffect, GroupSelection, Groups, SymbolChannel};
use wchannel::{Channel, ErasureHandling, InitialState};

#[test]
fn error_display_and_std_error_sources() {
    let models = [
        (Model::GilbertElliott, "Gilbert"),
        (Model::Fritchman, "Fritchman"),
        (Model::PacketGe, "packet"),
        (Model::CorrelatedLoss, "correlated"),
    ];
    for (m, sub) in models {
        assert!(m.to_string().contains(sub));
    }

    let reasons = [
        FitReason::EmptyTrace,
        FitReason::NoErrors,
        FitReason::NoCleanBits,
        FitReason::ImpossibleOccupancy,
        FitReason::ImpossibleEmission,
        FitReason::ImpossibleRunLength,
        FitReason::ImpossibleTransition,
        FitReason::DegenerateModel,
        FitReason::Unrepresentable,
    ];
    for r in reasons {
        assert!(!r.to_string().is_empty());
    }

    assert_eq!(SolveKind::Stationary.to_string(), "stationary");
    assert_eq!(SolveKind::Absorption.to_string(), "absorption");

    let failures = [
        NumericFailure::Singular,
        NumericFailure::IllConditioned,
        NumericFailure::NonFinite,
        NumericFailure::ExcessiveResidual,
        NumericFailure::InvalidProbabilityVector,
        NumericFailure::UnrepresentableTransition,
    ];
    for f in failures {
        assert!(!f.to_string().is_empty());
    }

    let cfg_errors = [
        ConfigError::InvalidProbability {
            parameter: "p",
            value: 1.5,
        },
        ConfigError::InvalidParameter {
            parameter: "x",
            value: -1.0,
        },
        ConfigError::EmptyChain,
        ConfigError::MatrixShape {
            row: Some(0),
            expected: 2,
            actual: 1,
        },
        ConfigError::MatrixShape {
            row: None,
            expected: 2,
            actual: 1,
        },
        ConfigError::InvalidTransition {
            row: 0,
            col: 1,
            value: 2.0,
        },
        ConfigError::InvalidRowSum { row: 0, sum: 0.5 },
        ConfigError::InvalidStateLaw {
            state: 0,
            parameter: "flip",
            value: 1.2,
        },
        ConfigError::InitialStateOutOfRange {
            index: 3,
            states: 2,
        },
        ConfigError::InvalidAlphabet { q: 1 },
        ConfigError::InvalidCopyLimit { extra: 9 },
        ConfigError::InfeasibleTarget {
            model: Model::GilbertElliott,
            reason: FitReason::ImpossibleOccupancy,
        },
        ConfigError::Numerical {
            solve: SolveKind::Stationary,
            failure: NumericFailure::Singular,
        },
        ConfigError::UnrepresentableScale { parameter: "sigma" },
    ];
    for err in cfg_errors {
        assert!(!err.to_string().is_empty());
        assert!(err.source().is_none());
        let wrapped: Error = err.into();
        assert_eq!(wrapped.to_string(), err.to_string());
        assert!(wrapped.source().is_some());
    }

    let ch_errors = [
        ChannelError::InvalidBit { index: 1, value: 2 },
        ChannelError::InvalidSymbol {
            index: 0,
            value: 9,
            q: 4,
        },
        ChannelError::AlphabetDoesNotFit {
            q: 300,
            storage_bits: 8,
        },
        ChannelError::NonFiniteSample {
            index: 2,
            value: f64::NAN,
        },
        ChannelError::InvalidTime {
            parameter: "t",
            value: -1.0,
        },
        ChannelError::LateSubmission {
            send_time: 1.0,
            watermark: 2.0,
        },
        ChannelError::WatermarkRegression {
            previous: 5.0,
            requested: 2.0,
        },
        ChannelError::TimeOverflow { seq: 1, copy_no: 0 },
        ChannelError::SampleOverflow { index: 0 },
        ChannelError::CounterOverflow { counter: "bits" },
        ChannelError::QueueClosed,
    ];
    for err in ch_errors {
        assert!(!err.to_string().is_empty());
        assert!(err.source().is_none());
        let wrapped: Error = err.into();
        assert_eq!(wrapped.to_string(), err.to_string());
        assert!(wrapped.source().is_some());
    }
}

#[test]
fn snr_and_observation_edges() {
    // Low-SNR region of Cody CALERF (`x <= 0.46875` and `x <= XSMALL`).
    let b_m10 = bpsk_ber_awgn(-10.0);
    let exact_m10 = 0.327_360_423_009_288_5_f64;
    assert!((b_m10 - exact_m10).abs() / exact_m10 < 1e-12);
    let b_m300 = bpsk_ber_awgn(-300.0);
    let exact_m300 = 0.499_999_999_999_999_44_f64;
    assert!((b_m300 - exact_m300).abs() < 1e-12);

    // Negative / subnormal / overflow SNR helper branches.
    assert!(sigma_from_eb_n0_db(f64::NAN, 0.5).is_err());
    assert!(sigma_from_eb_n0_db(0.0, 0.0).is_err());
    assert!(sigma_from_eb_n0_db(0.0, 1.5).is_err());
    assert!(matches!(
        sigma_from_eb_n0_db(-7000.0, 0.5),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));
    assert!(matches!(
        sigma_from_eb_n0_db(7000.0, 0.5),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));

    assert!(variance_from_eb_n0_db(f64::INFINITY, 0.5).is_err());
    assert!(variance_from_eb_n0_db(0.0, -0.5).is_err());
    assert!(matches!(
        variance_from_eb_n0_db(-5000.0, 0.5),
        Err(ConfigError::UnrepresentableScale {
            parameter: "variance"
        })
    ));
    assert!(matches!(
        variance_from_eb_n0_db(5000.0, 0.5),
        Err(ConfigError::UnrepresentableScale {
            parameter: "variance"
        })
    ));

    assert_eq!(sigma_from_snr_linear(0.0, 1.0).unwrap(), 0.0);
    assert!(sigma_from_snr_linear(-1.0, 1.0).is_err());
    assert!(sigma_from_snr_linear(1.0, 0.0).is_err());
    assert!(matches!(
        sigma_from_snr_linear(1e300, 1e-320),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));

    // BiAwgn edge cases & zero-noise paths.
    let key = Seed::new(42).stream(3);
    assert!(matches!(
        BiAwgn::from_eb_n0_db(key, 1000.0, 0.5),
        Err(ConfigError::UnrepresentableScale { parameter: "sigma" })
    ));
    let mut bi0 = BiAwgn::new(key, 0.0).unwrap();
    assert_eq!(bi0.sigma(), 0.0);
    let bits_src = [0u8, 1, 0, 1];
    let y_zero = bi0.apply(Bits::unpacked(&bits_src)).unwrap();
    assert_eq!(y_zero, vec![1.0, -1.0, 1.0, -1.0]);
    let mut y_zero2 = [0.0_f32; 4];
    bi0.apply_into(Bits::unpacked(&bits_src), &mut y_zero2)
        .unwrap();
    assert_eq!(y_zero2, [1.0, -1.0, 1.0, -1.0]);

    let bi_big = BiAwgn::new(key, 1e19_f32).unwrap();
    let mut rx32 = [0.0_f32; 2];
    assert!(matches!(
        bi_big.with_noise_into(Bits::unpacked(&[0, 1]), &[1e25_f32, 0.0], &mut rx32),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));
    assert!(matches!(
        bpsk_with_noise_into(Bits::unpacked(&[0, 1]), &[f32::NAN, 0.0], 1.0, &mut rx32),
        Err(Error::Channel(ChannelError::NonFiniteSample {
            index: 0,
            ..
        }))
    ));
    assert!(matches!(
        bpsk_with_noise_into(
            Bits::unpacked(&[0, 1]),
            &[1e25_f32, 0.0],
            1e18_f32,
            &mut rx32
        ),
        Err(Error::Channel(ChannelError::SampleOverflow { index: 0 }))
    ));
    let mut zero_rx32 = [0.0_f32; 2];
    bpsk_with_noise_into(Bits::unpacked(&[0, 1]), &[99.0, -99.0], 0.0, &mut zero_rx32).unwrap();
    assert_eq!(zero_rx32, [1.0, -1.0]);

    // RealAwgn zero-noise, allocating apply, in-place apply, and overflow errors.
    assert!(RealAwgn::new(key, -0.5).is_err());
    let mut ra0 = RealAwgn::new(key, 0.0).unwrap();
    assert_eq!(ra0.sigma(), 0.0);
    let inp = [1.5, -2.5];
    assert_eq!(ra0.apply(&inp).unwrap(), vec![1.5, -2.5]);
    let mut ip = [3.0, -4.0];
    ra0.apply_in_place(&mut ip).unwrap();
    assert_eq!(ip, [3.0, -4.0]);

    let mut rx64 = [0.0_f64; 2];
    add_scaled_noise_into(&inp, &[10.0, -10.0], 0.0, &mut rx64).unwrap();
    assert_eq!(rx64, inp);
    assert!(matches!(
        add_scaled_noise_into(&[f64::MAX, 0.0], &[1e308, 0.0], 2.0, &mut rx64),
        Err(Error::Channel(ChannelError::SampleOverflow { index: 0 }))
    ));

    let mut ra_huge = RealAwgn::new(key, 1e308).unwrap();
    let max_in = [f64::MAX; 16];
    let mut rx16 = [0.0_f64; 16];
    assert!(matches!(
        ra_huge.apply_into(&max_in, &mut rx16),
        Err(ChannelError::SampleOverflow { .. })
    ));
    let mut ip_huge = [f64::MAX; 16];
    assert!(matches!(
        ra_huge.apply_in_place(&mut ip_huge),
        Err(ChannelError::SampleOverflow { .. })
    ));
}

#[test]
fn binary_bec_fritchman_and_ge_edges() {
    let key = Seed::new(9).stream(1);

    // Invalid unpacked bit.
    let mut bad_unp = [0u8, 2, 1];
    let mut bsc = Bsc::new(key, 0.5).unwrap();
    assert!(matches!(
        bsc.apply_in_place(BitsMut::unpacked(&mut bad_unp)),
        Err(ChannelError::InvalidBit { index: 1, value: 2 })
    ));
    assert_eq!(bsc.apply(Bits::unpacked(&[])).unwrap(), Vec::<u8>::new());
    let mut empty_er = [];
    assert_eq!(Bec::new(key, 0.5).unwrap().mask_into(0, &mut empty_er), 0);

    // BEC p=0, p=1, dense p=0.5, sparse mask_into.
    let src = [1u8, 0, 1, 1, 0];
    let mut bec0 = Bec::new(key, 0.0).unwrap();
    let mut out_opt = vec![None; 5];
    assert_eq!(
        bec0.apply_into(Bits::unpacked(&src), &mut out_opt).unwrap(),
        0
    );
    assert_eq!(
        out_opt,
        vec![Some(true), Some(false), Some(true), Some(true), Some(false)]
    );

    let mut bec1 = Bec::new(key, 1.0).unwrap();
    assert_eq!(bec1.apply(Bits::unpacked(&src)).unwrap(), vec![None; 5]);
    let mut m_ones = [false; 5];
    assert_eq!(bec1.mask_into(5, &mut m_ones), 5);
    assert_eq!(m_ones, [true; 5]);

    let mut bec_dense = Bec::new(key, 0.5).unwrap();
    let res_dense = bec_dense.apply(Bits::unpacked(&[0u8; 80])).unwrap();
    let erased_n = res_dense.iter().filter(|x| x.is_none()).count();
    assert!(erased_n > 15 && erased_n < 65);

    let mut bec_sparse = Bec::new(key, 0.01).unwrap();
    let mut mask_sparse = vec![false; 1000];
    let c_sp = bec_sparse.mask_into(1000, &mut mask_sparse);
    assert!(c_sp > 0 && c_sp < 50);

    // Multi-state BitChannel, AbsorptionWeighted across 2 closed classes, and BitLink methods.
    let multi = BitChannel::from_parts(
        vec![
            vec![0.5, 0.3, 0.2, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.5, 0.5],
            vec![0.0, 0.0, 0.5, 0.5],
        ],
        vec![
            StateLaw::new(0.0, 0.0),
            StateLaw::new(0.25, 0.1),
            StateLaw::new(0.5, 0.2),
            StateLaw::new(0.5, 0.2),
        ],
    )
    .unwrap();
    let abs_dist = multi
        .initial_distribution(InitialState::AbsorptionWeighted)
        .unwrap();
    assert!((abs_dist[0]).abs() < 1e-14);
    assert!((abs_dist[1] - 0.6).abs() < 1e-12);
    assert!((abs_dist[2] - 0.2).abs() < 1e-12);
    assert!((abs_dist[3] - 0.2).abs() < 1e-12);
    assert!(multi.initial_distribution(InitialState::Fixed(4)).is_err());

    let mut bl_bit = BitLink::new(
        multi.clone(),
        key,
        InitialState::AbsorptionWeighted,
        ErasureUnit::Bit,
    )
    .unwrap();
    assert_eq!(bl_bit.model().num_states(), 4);
    let mut out_bytes = [0u8; 2];
    let mut erased_bits = [false; 13];
    let cnt_zero = bl_bit
        .apply_into(Bits::msb(&[], 0), &mut [], &mut [])
        .unwrap();
    assert_eq!(cnt_zero.bits, 0);
    let cnt_lsb = bl_bit
        .apply_into(
            Bits::lsb(&[0xAA, 0x15], 13),
            &mut out_bytes,
            &mut erased_bits,
        )
        .unwrap();
    assert_eq!(cnt_lsb.bits, 13);

    // BitChannel validation errors.
    assert!(matches!(
        BitChannel::from_parts(vec![], vec![]),
        Err(ConfigError::EmptyChain)
    ));
    assert!(matches!(
        BitChannel::from_parts(vec![vec![1.0]], vec![StateLaw::new(0.0, 0.0); 2]),
        Err(ConfigError::MatrixShape { row: None, .. })
    ));
    assert!(matches!(
        BitChannel::from_parts(vec![vec![1.0, 0.0]], vec![StateLaw::new(0.0, 0.0)]),
        Err(ConfigError::MatrixShape { row: Some(0), .. })
    ));
    assert!(matches!(
        BitChannel::from_parts(
            vec![vec![-0.1, 1.1], vec![0.0, 1.0]],
            vec![StateLaw::new(0.0, 0.0); 2]
        ),
        Err(ConfigError::InvalidTransition { row: 0, col: 0, .. })
    ));
    assert!(matches!(
        BitChannel::from_parts(vec![vec![0.5]], vec![StateLaw::new(0.0, 0.0)]),
        Err(ConfigError::InvalidRowSum { row: 0, .. })
    ));
    assert!(matches!(
        BitChannel::from_parts(vec![vec![1.0]], vec![StateLaw::new(1.5, 0.0)]),
        Err(ConfigError::InvalidStateLaw {
            state: 0,
            parameter: "flip",
            ..
        })
    ));
    assert!(matches!(
        BitChannel::from_parts(vec![vec![1.0]], vec![StateLaw::new(0.0, -0.1)]),
        Err(ConfigError::InvalidStateLaw {
            state: 0,
            parameter: "erase",
            ..
        })
    ));

    // GEParams validation, extreme log-domain analysis, and infeasible targets.
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.1, 0.5)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleRunLength,
            ..
        })
    ));
    let zero_ge = GEParams::from_stats(GETarget::new(0.0, 2.0)).unwrap();
    assert_eq!(zero_ge.analyze().unwrap().ber, 0.0);
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.5, 2.0).ber_bad(0.5)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleEmission,
            ..
        })
    ));
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.2, 100.0).ber_bad(0.5)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleRunLength,
            ..
        })
    ));
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.2, 2.0).pi_bad(0.0)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleOccupancy,
            ..
        })
    ));
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.2, 2.0).ber_bad(0.8).pi_bad(0.5)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleEmission,
            ..
        })
    ));
    // Distinct emissions but exact IID mean run length 1 / (1 - x) triggers memoryless transitions.
    let iid_distinct =
        GEParams::from_stats(GETarget::new(0.2, 1.25).ber_bad(0.5).pi_bad(0.2)).unwrap();
    assert!((iid_distinct.p_g2b - 0.2).abs() < 1e-14);
    assert!((iid_distinct.p_b2g - 0.8).abs() < 1e-14);
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.2, 1000.0).ber_bad(0.5).pi_bad(0.3)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleRunLength,
            ..
        })
    ));
    // Extremely rare tiny BER where direct numerator/denominator underflows -> log-domain fallback.
    let tiny_log = GEParams {
        p_g2b: 1e-200,
        p_b2g: 0.5,
        ber_good: 1e-200,
        ber_bad: 1e-200,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert!(tiny_log.mean_error_run.unwrap().is_finite());

    // Fritchman validation & construction.
    assert!(matches!(
        fritchman(0, &[], 0.5, &[], 0.5),
        Err(ConfigError::EmptyChain)
    ));
    assert!(matches!(
        fritchman(2, &[0.1], 0.5, &[0.5, 0.5], 0.5),
        Err(ConfigError::MatrixShape { row: None, .. })
    ));
    assert!(matches!(
        fritchman(2, &[0.1, 0.2], 0.5, &[0.5], 0.5),
        Err(ConfigError::MatrixShape { row: None, .. })
    ));
    assert!(matches!(
        fritchman(2, &[0.1, 0.2], 0.5, &[0.2, 0.2], 0.5),
        Err(ConfigError::InvalidRowSum { row: 2, .. })
    ));
    let f2 = fritchman(2, &[0.01, 0.05], 0.5, &[0.4, 0.6], 0.9).unwrap();
    assert_eq!(f2.num_states(), 3);

    assert!(fit_fritchman1(&[], 0.9).is_err());
    assert!(fit_fritchman1(&[true], 0.0).is_err());
    assert!(fit_fritchman1(&[false; 4], 0.9).is_err());
    assert!(fit_fritchman1(&[true; 4], 0.9).is_err());
    assert!(fit_fritchman1(&[true, true, false], 0.5).is_err());

    let mut gs = [wchannel::binary::GapSurvival::default(); 1];
    assert!(
        gap_survival_into(
            &[true, false, true],
            GEParams {
                p_g2b: 0.1,
                p_b2g: 0.5,
                ber_good: 0.01,
                ber_bad: 0.5,
                ..Default::default()
            },
            &[1],
            &mut gs,
        )
        .is_err()
    );
    assert!(
        gap_survival_into(
            &[true, false, true],
            GEParams {
                ber_bad: 0.9,
                ..Default::default()
            },
            &[0],
            &mut gs,
        )
        .is_err()
    );
}

#[test]
fn pattern_symbol_and_rng_edges() {
    let seed = Seed::new(777);
    assert_eq!(seed.value(), 777);
    let fk = seed.frame(FrameAddress { link: 3, frame: 5 });
    let mut r_v1 = fk.rng_versioned(wchannel::rng::Domain::BitFlip, SamplerVersion::V1);
    let mut r_def = fk.rng(wchannel::rng::Domain::BitFlip);
    assert_eq!(r_v1.next_u64(), r_def.next_u64());
    assert_eq!(r_def.below_u128(NonZeroU128::new(1).unwrap()), 0);
    let big_bound = NonZeroU128::new((1u128 << 127) + 123_456_789).unwrap();
    for _ in 0..32 {
        assert!(r_def.below_u128(big_bound) < big_bound.get());
    }
    assert_eq!(r_def.below_u64(NonZeroU64::new(1).unwrap()), 0);

    // PatternSampler: zero weight, full weight across Unpacked/MSB/LSB, erase_bits_into.
    let mut ps = PatternSampler::new(fk);
    assert!(ps.support(5, 0).is_empty());
    assert_eq!(ps.support(5, 5).len(), 5);
    let mut scratch = vec![0usize; 11];
    let mut sel_empty = [];
    ps.support_into(11, &mut sel_empty, &mut scratch);

    let mut unp = [0u8, 1, 0];
    ps.flip_bits_in_place(BitsMut::unpacked(&mut unp), 0, &mut scratch)
        .unwrap();
    assert_eq!(unp, [0, 1, 0]);
    ps.flip_bits_in_place(BitsMut::unpacked(&mut unp), 3, &mut scratch)
        .unwrap();
    assert_eq!(unp, [1, 0, 1]);

    let mut lsb = [0x00u8, 0x00];
    ps.flip_bits_in_place(BitsMut::lsb(&mut lsb, 11), 11, &mut scratch)
        .unwrap();
    assert_eq!(lsb, [0xFF, 0x07]);

    let mut msb = [0x00u8, 0x00];
    ps.flip_bits_in_place(BitsMut::msb(&mut msb, 11), 11, &mut scratch)
        .unwrap();
    assert_eq!(msb, [0xFF, 0xE0]);

    let mut er_out = [None; 3];
    ps.erase_bits_into(Bits::unpacked(&unp), 0, &mut er_out, &mut scratch)
        .unwrap();
    assert_eq!(er_out, [Some(true), Some(false), Some(true)]);
    ps.erase_bits_into(Bits::unpacked(&unp), 3, &mut er_out, &mut scratch)
        .unwrap();
    assert_eq!(er_out, [None; 3]);
    ps.erase_bits_into(Bits::unpacked(&unp), 1, &mut er_out, &mut scratch)
        .unwrap();
    assert_eq!(er_out.iter().filter(|x| x.is_none()).count(), 1);

    // SymbolChannel edge paths and errors.
    let mut sym_ch = SymbolChannel::mixed(fk, 16, 0.25, 0.25).unwrap();
    assert_eq!(sym_ch.alphabet_size(), 16);
    assert!(matches!(
        SymbolChannel::qsc(fk, 1, 0.1),
        Err(ConfigError::InvalidAlphabet { q: 1 })
    ));
    let allocated_qec = SymbolChannel::qec(fk, 16, 1.0)
        .unwrap()
        .apply(&[1u8, 2, 3])
        .unwrap();
    assert_eq!(allocated_qec, vec![None, None, None]);
    assert!(sym_ch.apply_in_place(&mut [1u8], &mut [false]).is_ok());
    let mut bad_q = SymbolChannel::qsc(fk, 300, 0.5).unwrap();
    assert!(matches!(
        bad_q.apply_in_place(&mut [0u8], &mut [false]),
        Err(ChannelError::AlphabetDoesNotFit {
            q: 300,
            storage_bits: 8
        })
    ));
    assert!(matches!(
        sym_ch.apply_in_place(&mut [20u8], &mut [false]),
        Err(ChannelError::InvalidSymbol {
            index: 0,
            value: 20,
            q: 16
        })
    ));

    let mut s_buf = [0u16, 1, 2, 3, 4, 5];
    let mut s_er = [true; 6];
    let mut s_sc = [0usize; 6];
    assert_eq!(
        sym_ch
            .fixed_weight_in_place(&mut s_buf, 0, 0, &mut s_er, &mut s_sc)
            .unwrap()
            .errors,
        0
    );
    assert_eq!(
        sym_ch
            .fixed_weight_in_place(&mut s_buf, 6, 0, &mut s_er, &mut s_sc)
            .unwrap()
            .errors,
        6
    );
    assert_eq!(
        sym_ch
            .fixed_weight_in_place(&mut s_buf, 0, 6, &mut s_er, &mut s_sc)
            .unwrap()
            .erasures,
        6
    );
    assert!(s_er.iter().all(|&e| e));

    let g1 = sym_ch
        .grouped_in_place(
            &mut s_buf,
            Groups::Contiguous { width: 2 },
            GroupSelection::Uniform { count: 2 },
            GroupEffect::SubstituteAll,
            &mut s_er,
            &mut s_sc,
        )
        .unwrap();
    assert_eq!(g1.errors, 4);
    let g2 = sym_ch
        .grouped_in_place(
            &mut s_buf,
            Groups::Columns { rows: 2, cols: 3 },
            GroupSelection::Burst { count: 1 },
            GroupEffect::SubstituteAll,
            &mut s_er,
            &mut s_sc,
        )
        .unwrap();
    assert_eq!(g2.errors, 2);
    let g0 = sym_ch
        .grouped_in_place(
            &mut s_buf,
            Groups::Columns { rows: 2, cols: 3 },
            GroupSelection::Burst { count: 0 },
            GroupEffect::EraseAll,
            &mut s_er,
            &mut s_sc,
        )
        .unwrap();
    assert_eq!(g0.erasures, 0);
}

#[test]
fn channel_packet_delivery_edges() {
    let key = Seed::new(2026).stream(0);

    // LossModel & DeliveryParams validation errors.
    assert!(LossModel::from_stationary_loss(0.2, 1.0).is_err());
    assert_eq!(
        LossModel::from_stationary_loss(0.0, 0.5)
            .unwrap()
            .stationary_loss()
            .unwrap(),
        0.0
    );
    assert_eq!(
        LossModel::from_stationary_loss(1.0, 0.5)
            .unwrap()
            .stationary_loss()
            .unwrap(),
        1.0
    );
    assert!(
        LossModel::Correlated {
            fresh_probability: 0.2,
            repeat_probability: 1.0
        }
        .stationary_loss()
        .is_err()
    );
    assert!(
        LossModel::gilbert_elliott(PacketGeParams {
            pi_bad: 0.0,
            mean_bad_len: 2.0,
            loss_good: 0.1,
            loss_bad: 0.9,
        })
        .is_err()
    );
    assert!(
        LossModel::gilbert_elliott(PacketGeParams {
            pi_bad: 0.5,
            mean_bad_len: 0.5,
            loss_good: 0.1,
            loss_bad: 0.9,
        })
        .is_err()
    );
    assert!(
        LossModel::gilbert_elliott(PacketGeParams {
            pi_bad: 0.9,
            mean_bad_len: 1.0,
            loss_good: 0.1,
            loss_bad: 0.9,
        })
        .is_err()
    );
    assert!(
        LossModel::from_transitions(PacketGeTransitions {
            p_g2b: 0.1,
            p_b2g: 0.2,
            loss_good: 0.1,
            loss_bad: 0.5,
        })
        .unwrap()
        .stationary_loss()
        .is_ok()
    );

    assert!(matches!(
        PacketLink::new(
            key,
            DeliveryParams {
                dup_max_extra: 9,
                ..Default::default()
            }
        ),
        Err(ConfigError::InvalidCopyLimit { extra: 9 })
    ));
    assert!(
        PacketLink::new(
            key,
            DeliveryParams {
                base_delay: -1.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        PacketLink::new(
            key,
            DeliveryParams {
                jitter: -1.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        PacketLink::new(
            key,
            DeliveryParams {
                jitter: 0.0,
                dist: JitterDist::Pareto { alpha: 2.0 },
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        PacketLink::new(
            key,
            DeliveryParams {
                jitter: 1.0,
                dist: JitterDist::Pareto { alpha: 0.0 },
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        PacketLink::new(
            key,
            DeliveryParams {
                loss: LossModel::None,
                initial: InitialState::Fixed(1),
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        PacketLink::new(
            key,
            DeliveryParams {
                loss: LossModel::from_stationary_loss(0.2, 0.5).unwrap(),
                initial: InitialState::Fixed(2),
                ..Default::default()
            }
        )
        .is_err()
    );

    // Channel builder variants, ErasureHandling::{Zero, Drop} on NetworkCopy & Retransmit, and BitFlip events.
    let mut ch_all_err = Channel::builder(11)
        .bit_memoryless(1.0, 1.0)
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.5).unwrap(),
            duplication: DuplicationMode::NetworkCopy,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .erasure(ErasureHandling::Zero)
        .initial_state(InitialState::Zero)
        .collect_events(true)
        .build()
        .unwrap();
    let out_nc = ch_all_err
        .transmit(&[vec![], vec![0xAAu8, 0x55], vec![0xFFu8; 2]])
        .unwrap();
    let (_, _, st_nc) = out_nc.into_parts();
    assert_eq!(st_nc.inputs, 3);

    let mut ch_retx = Channel::builder(12)
        .gilbert_elliott_from_stats(GETarget::new(0.2, 1.5))
        .delivery(DeliveryParams {
            loss: LossModel::from_stationary_loss(0.3, 0.5).unwrap(),
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            initial: InitialState::Fixed(1),
            ..Default::default()
        })
        .erasure(ErasureHandling::Drop)
        .collect_events(true)
        .build()
        .unwrap();
    let _ = ch_retx
        .transmit_one(b"hello world")
        .unwrap()
        .into_delivered();

    let mut ch_retx_zero = Channel::builder(13)
        .gilbert_elliott(GEParams {
            p_g2b: 0.2,
            p_b2g: 0.5,
            ber_good: 0.1,
            ber_bad: 0.9,
            erase_good: 1.0,
            erase_bad: 1.0,
        })
        .delivery(DeliveryParams {
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .erasure(ErasureHandling::Zero)
        .collect_events(true)
        .build()
        .unwrap();
    let rz_out = ch_retx_zero.transmit_one(&[0xFFu8; 4]).unwrap();
    assert!(rz_out.delivered().iter().all(|d| d.bytes == vec![0u8; 4]));

    // Pareto overflow + DeliveryQueue drain_all rollback + is_empty.
    let mut pkt_pareto = PacketLink::new(
        key,
        DeliveryParams {
            jitter: 1e307,
            dist: JitterDist::Pareto { alpha: 1e-4 },
            ..Default::default()
        },
    )
    .unwrap();
    let mut plans = [CopyPlan::default(); 2];
    let mut saw_pareto_overflow = false;
    for _ in 0..32 {
        if pkt_pareto.sample_into(0.0, &mut plans).is_err() {
            saw_pareto_overflow = true;
            break;
        }
    }
    assert!(saw_pareto_overflow);

    let mut dq = DeliveryQueue::new(
        key,
        DeliveryParams {
            base_delay: 1e308,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(dq.is_empty());
    dq.submit("ok", 0.0).unwrap();
    dq.submit("boom", 1.5e308).unwrap();
    assert!(dq.drain_all(|_| {}).is_err());
    assert!(!dq.is_empty());
}

#[test]
fn remaining_branch_and_policy_coverage() {
    let key = Seed::new(31415).stream(7);

    // 1. Multi-state BitLink ErasureUnit::Byte (MSB + LSB) and 3-way transition step.
    let trans_chain = BitChannel::from_parts(
        vec![
            vec![0.2, 0.3, 0.5],
            vec![0.0, 0.9, 0.1],
            vec![0.1, 0.0, 0.9],
        ],
        vec![
            StateLaw::new(0.25, 0.2),
            StateLaw::new(0.5, 0.5),
            StateLaw::new(0.1, 0.0),
        ],
    )
    .unwrap();
    let mut bl_byte =
        BitLink::new(trans_chain, key, InitialState::Zero, ErasureUnit::Byte).unwrap();
    let mut msb_buf = [0xAAu8, 0x55, 0x0F];
    let mut er_bytes = [false; 3];
    let c = bl_byte
        .apply_in_place(BitsMut::msb(&mut msb_buf, 20), &mut er_bytes)
        .unwrap();
    assert_eq!(c.bits, 20);

    // Single closed class reachable from transient state 0 (AbsorptionWeighted k == 1).
    let single_abs = BitChannel::from_parts(
        vec![vec![0.5, 0.5], vec![0.0, 1.0]],
        vec![StateLaw::new(0.0, 0.0), StateLaw::new(0.1, 0.0)],
    )
    .unwrap();
    let d1 = single_abs
        .initial_distribution(InitialState::AbsorptionWeighted)
        .unwrap();
    assert_eq!(d1, vec![0.0, 1.0]);
    assert!(
        single_abs
            .initial_distribution(InitialState::Fixed(0))
            .unwrap()
            == vec![1.0, 0.0]
    );

    // 2. Sparse fast path without events and all-flip fast path without events in Channel.
    let mut ch_sparse = Channel::builder(15)
        .bit_memoryless(0.002, 0.0)
        .build()
        .unwrap();
    let sp_out = ch_sparse.transmit(&[vec![0u8; 256]]).unwrap();
    assert_eq!(sp_out.stats().bytes_transmitted, 256);

    let mut ch_allflip = Channel::builder(16)
        .bit_memoryless(1.0, 0.0)
        .build()
        .unwrap();
    let af_out = ch_allflip.transmit_one(&[0u8; 4]).unwrap();
    assert_eq!(af_out.stats().bits_flipped, 32);

    // 3. NetworkCopy & Retransmit under ErasureHandling::{Flag, Zero, Drop} and independent drop with events.
    let mut ch_nc_drop = Channel::builder(17)
        .bit_memoryless(0.1, 1.0)
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.5).unwrap(),
            duplication: DuplicationMode::NetworkCopy,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .erasure(ErasureHandling::Drop)
        .collect_events(true)
        .build()
        .unwrap();
    let nc_drop_out = ch_nc_drop.transmit(&vec![vec![0u8; 4]; 24]).unwrap();
    assert!(nc_drop_out.stats().network_dropped > 0);
    assert!(nc_drop_out.stats().erasure_dropped > 0);

    let mut ch_retx_drop = Channel::builder(18)
        .bit_memoryless(0.1, 1.0)
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.4).unwrap(),
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .erasure(ErasureHandling::Drop)
        .collect_events(true)
        .build()
        .unwrap();
    let retx_drop_out = ch_retx_drop.transmit(&vec![vec![0u8; 4]; 24]).unwrap();
    assert!(retx_drop_out.stats().network_dropped > 0);
    assert!(retx_drop_out.stats().erasure_dropped > 0);

    let mut ch_retx_mixed = Channel::builder(19)
        .bit_memoryless(0.2, 0.5)
        .delivery(DeliveryParams {
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .erasure(ErasureHandling::Zero)
        .build()
        .unwrap();
    let mixed_out = ch_retx_mixed.transmit(&vec![vec![0xFFu8; 8]; 12]).unwrap();
    assert_eq!(mixed_out.stats().delivered, 24);

    let mut ch_retx_flag = Channel::builder(20)
        .bit_memoryless(0.0, 0.5)
        .delivery(DeliveryParams {
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .erasure(ErasureHandling::Flag)
        .build()
        .unwrap();
    let flag_out = ch_retx_flag.transmit_one(&[0xAAu8; 4]).unwrap();
    assert_eq!(flag_out.stats().delivered, 2);

    // 4. PacketLink state/initial/unrepresentable/time-error coverage + tiny-x Pareto + Normal overflow.
    assert!(LossModel::from_stationary_loss(1e-320, 1.0 - 1e-6).is_err());
    assert!(
        LossModel::gilbert_elliott(PacketGeParams {
            pi_bad: 1e-20,
            mean_bad_len: f64::MAX,
            loss_good: 0.0,
            loss_bad: 1.0,
        })
        .is_err()
    );

    let pkt_corr_stat = PacketLink::new(
        key,
        DeliveryParams {
            loss: LossModel::from_stationary_loss(0.3, 0.5).unwrap(),
            initial: InitialState::Stationary,
            ..Default::default()
        },
    )
    .unwrap();
    let _ = pkt_corr_stat.loss_state();
    let pkt_corr_f1 = PacketLink::new(
        key,
        DeliveryParams {
            loss: LossModel::from_stationary_loss(0.3, 0.5).unwrap(),
            initial: InitialState::Fixed(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pkt_corr_f1.loss_state(), 1);

    let pkt_ge_f1 = PacketLink::new(
        key,
        DeliveryParams {
            loss: LossModel::from_transitions(PacketGeTransitions {
                p_g2b: 0.2,
                p_b2g: 0.5,
                loss_good: 0.1,
                loss_bad: 0.9,
            })
            .unwrap(),
            initial: InitialState::Fixed(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pkt_ge_f1.loss_state(), 1);
    let _ = PacketLink::new(
        key,
        DeliveryParams {
            loss: LossModel::from_transitions(PacketGeTransitions {
                p_g2b: 0.2,
                p_b2g: 0.5,
                loss_good: 0.1,
                loss_bad: 0.9,
            })
            .unwrap(),
            initial: InitialState::AbsorptionWeighted,
            ..Default::default()
        },
    )
    .unwrap();

    // Negative / NaN send_time rejected cleanly.
    let mut pkt_tiny_pareto = PacketLink::new(
        key,
        DeliveryParams {
            jitter: 1.0,
            dist: JitterDist::Pareto { alpha: f64::MAX },
            ..Default::default()
        },
    )
    .unwrap();
    let mut plans = [CopyPlan::default(); 2];
    assert!(matches!(
        pkt_tiny_pareto.sample_into(-1.0, &mut plans),
        Err(ChannelError::InvalidTime {
            parameter: "send_time",
            ..
        })
    ));
    let cnt_p = pkt_tiny_pareto.sample_into(0.0, &mut plans).unwrap();
    assert!(cnt_p.copies >= 1);

    let mut pkt_norm_big = PacketLink::new(
        key,
        DeliveryParams {
            jitter: 1e308,
            dist: JitterDist::Normal,
            ..Default::default()
        },
    )
    .unwrap();
    let mut norm_overflowed = false;
    for _ in 0..32 {
        if pkt_norm_big.sample_into(0.0, &mut plans).is_err() {
            norm_overflowed = true;
            break;
        }
    }
    assert!(norm_overflowed);

    // 5. Dense non-dyadic SymbolChannel CategoricalPair (1/3, 1/3) and Bsc/Bec empty slices.
    let mut sc_thirds = SymbolChannel::mixed(key, 8, 1.0 / 3.0, 1.0 / 3.0).unwrap();
    let mut s_data = vec![0u8; 128];
    let mut s_er = vec![false; 128];
    let s_cnt = sc_thirds.apply_in_place(&mut s_data, &mut s_er).unwrap();
    assert!(s_cnt.errors > 10 && s_cnt.erasures > 10);

    let mut bsc_empty = Bsc::new(key, 0.5).unwrap();
    assert_eq!(bsc_empty.apply_into(Bits::msb(&[], 0), &mut []).unwrap(), 0);
    let mut bec_empty = Bec::new(key, 0.5).unwrap();
    assert_eq!(bec_empty.apply_into(Bits::msb(&[], 0), &mut []).unwrap(), 0);

    // 6. GEParams log-domain mean_error_run underflow recovery + ImpossibleTransition.
    let log_b = GEParams {
        p_g2b: 1e-150,
        p_b2g: 1e-20,
        ber_good: 0.0,
        ber_bad: 1e-160,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert!(log_b.mean_error_run.unwrap() >= 1.0);
    let log_g = GEParams {
        p_g2b: 1e-20,
        p_b2g: 0.5,
        ber_good: 1e-310,
        ber_bad: 0.0,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert!(log_g.mean_error_run.unwrap() >= 1.0);
    assert!(GEParams::from_stats(GETarget::new(0.2, 2.0).ber_bad(1.0)).is_ok());
    assert!(matches!(
        GEParams::from_stats(GETarget::new(0.99, 1.01).ber_bad(1.0)),
        Err(ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleTransition,
            ..
        })
    ));
}

#[test]
fn additional_line_coverage() {
    let key = Seed::new(98765).stream(11);

    // 1. Symbol trait u32 and u64 implementations.
    let mut sc = SymbolChannel::qsc(key, 100, 0.5).unwrap();
    let mut s32 = [0u32, 10, 50, 99];
    let mut er4 = [false; 4];
    sc.apply_in_place(&mut s32, &mut er4).unwrap();
    let mut s64 = [0u64, 10, 50, 99];
    sc.apply_in_place(&mut s64, &mut er4).unwrap();

    // 2. GE log-domain fallback (ber > 0 while direct term rounds to 0.0).
    let tiny = f64::from_bits(1);
    let sub_log_b = GEParams {
        p_g2b: tiny,
        p_b2g: 0.1,
        ber_good: 0.0,
        ber_bad: 0.8,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert!(sub_log_b.mean_error_run.unwrap() >= 1.0);
    let sub_log_both = GEParams {
        p_g2b: tiny * 16.0,
        p_b2g: 0.1,
        ber_good: tiny,
        ber_bad: 0.8,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert!(sub_log_both.mean_error_run.unwrap() >= 1.0);
    let sub_log_g = GEParams {
        p_g2b: 0.8,
        p_b2g: tiny,
        ber_good: 0.8,
        ber_bad: 0.0,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert!(sub_log_g.mean_error_run.unwrap() >= 1.0);

    // 3. PacketLink dup_max_extra == 0, DeliveryQueue exact same watermark, pop_ready before/after.
    let mut pkt0 = PacketLink::new(
        key,
        DeliveryParams {
            dup_max_extra: 0,
            dup_prob: 0.5,
            loss: LossModel::independent(1.0).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    let mut p1 = [CopyPlan::default(); 1];
    assert_eq!(pkt0.sample_into(0.0, &mut p1).unwrap().network_dropped, 1);

    let mut dq = DeliveryQueue::new(
        key,
        DeliveryParams {
            loss: LossModel::independent(1.0).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    dq.submit("drop_me", 1.0).unwrap();
    dq.advance_to(2.0).unwrap();
    dq.advance_to(2.0).unwrap();
    assert!(dq.pop_ready().is_none());
    dq.drain_all(|_| {}).unwrap();
    assert!(dq.pop_ready().is_none());
    assert!(dq.advance_to(3.0).is_err());

    // 4. Chunk-aligned (64-bit) Zero/One/Dense/Sparse Bec/Bsc masks for sampler::next_u64_chunk.
    let mut er128 = [false; 128];
    assert_eq!(Bec::new(key, 0.0).unwrap().mask_into(128, &mut er128), 0);
    assert_eq!(Bec::new(key, 1.0).unwrap().mask_into(128, &mut er128), 128);
    let mut b_in = [0u8; 16];
    let mut b_out = [0u8; 16];
    let mut bec_d = Bec::new(key, 0.5).unwrap();
    let mut opt128 = [None; 128];
    let _ = bec_d
        .apply_into(Bits::msb(&b_in, 128), &mut opt128)
        .unwrap();
    let mut bsc0 = Bsc::new(key, 0.0).unwrap();
    assert_eq!(
        bsc0.apply_into(Bits::msb(&b_in, 128), &mut b_out).unwrap(),
        0
    );
    let mut bsc1 = Bsc::new(key, 1.0).unwrap();
    assert_eq!(
        bsc1.apply_into(Bits::msb(&b_in, 128), &mut b_out).unwrap(),
        128
    );
    let mut bsc_sp = Bsc::new(key, 0.005).unwrap();
    let _ = bsc_sp.apply_in_place(BitsMut::msb(&mut b_in, 128)).unwrap();

    // 5. Additional deterministic line hits across binary, channel, packet, sampler, snr, solver.
    let all_er_chain = BitChannel::from_parts(
        vec![
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0],
        ],
        vec![StateLaw::new(0.2, 1.0); 3],
    )
    .unwrap();
    let _ = all_er_chain
        .initial_distribution(InitialState::Stationary)
        .unwrap();
    let mut bl_b = BitLink::new(all_er_chain, key, InitialState::Zero, ErasureUnit::Byte).unwrap();
    let mut er8 = [false; 4];
    let _ = bl_b
        .apply_in_place(BitsMut::msb(&mut [0u8; 4], 32), &mut er8)
        .unwrap();

    assert_eq!(
        Channel::builder(22)
            .bit_memoryless(0.0, 0.0)
            .build()
            .unwrap()
            .transmit(&[Vec::<u8>::new()])
            .unwrap()
            .stats()
            .bytes_transmitted,
        0
    );
    assert_eq!(
        Channel::builder(23)
            .bit_memoryless(1.0, 0.0)
            .build()
            .unwrap()
            .transmit(&[Vec::<u8>::new()])
            .unwrap()
            .stats()
            .bits_flipped,
        0
    );
    assert!(
        Channel::builder(24)
            .bit_memoryless(0.01, 0.0)
            .build()
            .unwrap()
            .transmit(&[vec![0u8; 512]])
            .unwrap()
            .stats()
            .bits_flipped
            > 0
    );
    assert!(
        Channel::builder(25)
            .bit_memoryless(0.01, 0.0)
            .collect_events(true)
            .build()
            .unwrap()
            .transmit(&[vec![0u8; 256]])
            .unwrap()
            .stats()
            .bits_flipped
            > 0
    );
    let mut opt512 = [None; 512];
    assert!(
        Bec::new(key, 0.02)
            .unwrap()
            .apply_into(Bits::msb(&[0u8; 64], 512), &mut opt512)
            .unwrap()
            > 0
    );

    let mut pkt_zero_extra = PacketLink::new(
        key,
        DeliveryParams {
            dup_max_extra: 0,
            dup_prob: 0.5,
            loss: LossModel::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pkt_zero_extra.sample_into(0.0, &mut p1).unwrap().copies, 1);
    let _ = PacketLink::new(
        key,
        DeliveryParams {
            loss: LossModel::from_stationary_loss(0.2, 0.5).unwrap(),
            initial: InitialState::Zero,
            ..Default::default()
        },
    )
    .unwrap();

    let mut pkt_pareto_big_x = PacketLink::new(
        key,
        DeliveryParams {
            jitter: 1e-100,
            dist: JitterDist::Pareto { alpha: 1.5e-3 },
            ..Default::default()
        },
    )
    .unwrap();
    let mut p2 = [CopyPlan::default(); 2];
    let mut got_ok = false;
    for _ in 0..64 {
        match pkt_pareto_big_x.sample_into(0.0, &mut p2) {
            Ok(c) if c.copies >= 1 => got_ok = true,
            Err(ChannelError::TimeOverflow { .. }) => {}
            other => panic!("unexpected Pareto result: {other:?}"),
        }
    }
    assert!(got_ok);

    assert!(matches!(
        dq.drain_all(|_| {}),
        Err(ChannelError::QueueClosed)
    ));
    assert_eq!(bpsk_ber_awgn(20.0 * 28.1_f64.log10()), 0.0);

    // 6. Final deterministic branch coverage: BitLink Byte apply_into, BiAwgn non-zero bits,
    //    multi-word CategoricalPair (num_words = 2), large-x finite Pareto, below_u64 retry,
    //    and ExactProb multi-word branch.
    let mut bl_b_into = BitLink::new(
        all_er_chain_clone(),
        key,
        InitialState::Zero,
        ErasureUnit::Byte,
    )
    .unwrap();
    let mut out_b4 = [0u8; 4];
    let mut er_b4 = [false; 4];
    let _ = bl_b_into
        .apply_into(Bits::msb(&[0x55u8; 4], 32), &mut out_b4, &mut er_b4)
        .unwrap();

    let mut bi_mix = BiAwgn::new(key, 0.5).unwrap();
    let _ = bi_mix.apply(Bits::unpacked(&[0, 1, 1, 0, 1, 0])).unwrap();

    let mut sc_2word =
        SymbolChannel::mixed(key, 8, 0.25 + 2.0_f64.powi(-70), 0.25 + 2.0_f64.powi(-70)).unwrap();
    let mut d64 = [0u8; 64];
    let mut e64 = [false; 64];
    let c2w = sc_2word.apply_in_place(&mut d64, &mut e64).unwrap();
    assert!(c2w.errors > 0 && c2w.erasures > 0);

    let mut pkt_pareto_med = PacketLink::new(
        key,
        DeliveryParams {
            jitter: 1e-300,
            dist: JitterDist::Pareto { alpha: 1e-3 },
            ..Default::default()
        },
    )
    .unwrap();
    let mut ok_large_x = false;
    for _ in 0..64 {
        if pkt_pareto_med.sample_into(0.0, &mut p2).is_ok() {
            ok_large_x = true;
        }
    }
    assert!(ok_large_x);

    let mut r_rej = key.rng(wchannel::rng::Domain::BitFlip);
    let rej_bound = NonZeroU64::new((1u64 << 63) + 1).unwrap();
    for _ in 0..64 {
        assert!(r_rej.below_u64(rej_bound) < rej_bound.get());
    }
    let mut true_cnt = 0usize;
    for _ in 0..64 {
        if r_rej.bernoulli(0.25 + 2.0_f64.powi(-70)).unwrap() {
            true_cnt += 1;
        }
    }
    assert!(true_cnt < 64);

    // 7. Partial NetworkCopy/Retransmit Zero/Drop without events + multi-word 2^-70 CategoricalPair
    //    + extended Pareto large-x draws.
    let nc_mix_zero = Channel::builder(30)
        .bit_memoryless(0.0, 0.5)
        .erasure(ErasureHandling::Zero)
        .build()
        .unwrap()
        .transmit_one(&[0xFFu8; 64])
        .unwrap();
    assert!(nc_mix_zero.stats().bytes_erased > 0);

    let _ = Channel::builder(31)
        .bit_memoryless(0.0, 1.0)
        .erasure(ErasureHandling::Drop)
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.5).unwrap(),
            duplication: DuplicationMode::NetworkCopy,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .build()
        .unwrap()
        .transmit(&vec![vec![0u8; 4]; 32])
        .unwrap();

    let _ = Channel::builder(32)
        .bit_memoryless(0.0, 1.0)
        .erasure(ErasureHandling::Drop)
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.5).unwrap(),
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .build()
        .unwrap()
        .transmit(&vec![vec![0u8; 4]; 32])
        .unwrap();

    let mut sc_tiny_2word =
        SymbolChannel::mixed(key, 4, 2.0_f64.powi(-70), 2.0_f64.powi(-70)).unwrap();
    let mut s32 = [0u8; 32];
    let mut e32 = [false; 32];
    let _ = sc_tiny_2word.apply_in_place(&mut s32, &mut e32).unwrap();

    let mut pkt_pareto_256 = PacketLink::new(
        key,
        DeliveryParams {
            jitter: 1e-300,
            dist: JitterDist::Pareto { alpha: 1e-3 },
            ..Default::default()
        },
    )
    .unwrap();
    let mut p2_tmp = [CopyPlan::default(); 2];
    for _ in 0..256 {
        let _ = pkt_pareto_256.sample_into(0.0, &mut p2_tmp);
    }
}

fn all_er_chain_clone() -> BitChannel {
    BitChannel::from_parts(
        vec![
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0],
        ],
        vec![StateLaw::new(0.2, 1.0); 3],
    )
    .unwrap()
}
