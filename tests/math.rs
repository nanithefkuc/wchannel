use wchannel::binary::{
    BitChannel, Bits, BitsMut, GEParams, GETarget, GapSurvival, StateLaw, fit_fritchman1,
    fritchman, gap_survival_into,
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
use wchannel::rng::Seed;
use wchannel::snr::{
    bpsk_ber_awgn, bpsk_ber_rayleigh, sigma_from_eb_n0_db, sigma_from_snr_linear,
    variance_from_eb_n0_db,
};
use wchannel::symbol::SymbolChannel;
use wchannel::{Channel, ErasureHandling, Event, InitialState};

#[test]
fn tarjan_stationary_3cycle_4nested_and_tiebreak() {
    // 3-state deterministic cycle => exact uniform [1/3, 1/3, 1/3].
    let cyc = BitChannel::from_parts(
        vec![
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0],
        ],
        vec![StateLaw::new(0.0, 0.0); 3],
    )
    .unwrap();
    let pi = cyc.initial_distribution(InitialState::Stationary).unwrap();
    for p in &pi {
        assert!((p - 1.0 / 3.0).abs() < 1e-13, "3-cycle pi {pi:?}");
    }
    assert_eq!(
        cyc.initial_distribution(InitialState::AbsorptionWeighted)
            .unwrap(),
        pi
    );

    // 4-state nested non-root child low-link propagation:
    // 0 -> 1 -> 2 -> 3 -> 1 (closed SCC {1,2,3}), plus 0 transient.
    let nested = BitChannel::from_parts(
        vec![
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.0, 1.0, 0.0, 0.0],
        ],
        vec![StateLaw::new(0.0, 0.0); 4],
    )
    .unwrap();
    let pi_nested = nested
        .initial_distribution(InitialState::Stationary)
        .unwrap();
    assert_eq!(pi_nested[0], 0.0);
    for &p in &pi_nested[1..] {
        assert!((p - 1.0 / 3.0).abs() < 1e-13, "nested pi {pi_nested:?}");
    }

    // Multiple reachable closed classes whose pop order vs min state index differs:
    // Class {1, 3} (visited 3 -> 1, pops [1, 3] or [3, 1]) vs {2}: min state index MUST pick {1, 3}.
    let tie = BitChannel::from_parts(
        vec![
            vec![0.0, 0.0, 0.5, 0.5],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
        ],
        vec![StateLaw::new(0.0, 0.0); 4],
    )
    .unwrap();
    let pi_tie = tie.initial_distribution(InitialState::Stationary).unwrap();
    assert!((pi_tie[1] - 0.5).abs() < 1e-13);
    assert!((pi_tie[3] - 0.5).abs() < 1e-13);
    assert_eq!(pi_tie[2], 0.0);

    // Reverse edge order 0 -> {2, 1} and 0 -> {3, 2}: test both!
    let tie2 = BitChannel::from_parts(
        vec![
            vec![0.0, 0.0, 0.25, 0.75],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.5, 0.0, 0.5],
        ],
        vec![StateLaw::new(0.0, 0.0); 4],
    )
    .unwrap();
    // Closed classes reachable from 0: {2} (prob 0.25 via 0->2) and {1} (prob 0.75 * 1.0 via 0->3->1).
    let stat = tie2.initial_distribution(InitialState::Stationary).unwrap();
    assert_eq!(stat, vec![0.0, 1.0, 0.0, 0.0]);
    let cesaro = tie2
        .initial_distribution(InitialState::AbsorptionWeighted)
        .unwrap();
    assert!((cesaro[1] - 0.75).abs() < 1e-13, "cesaro {cesaro:?}");
    assert!((cesaro[2] - 0.25).abs() < 1e-13, "cesaro {cesaro:?}");
}

#[test]
fn stationary_degenerate_tiny_and_ill_conditioned() {
    // Singleton BSCC & no transient states.
    let single = BitChannel::memoryless(0.1, 0.0).unwrap();
    assert_eq!(
        single
            .initial_distribution(InitialState::Stationary)
            .unwrap(),
        vec![1.0]
    );
    assert_eq!(
        single
            .initial_distribution(InitialState::AbsorptionWeighted)
            .unwrap(),
        vec![1.0]
    );

    // Symmetric 2^-53 transitions solve cleanly via row scaling (not uniform fallback).
    let tiny = BitChannel::gilbert_elliott(GEParams {
        p_g2b: 2.0_f64.powi(-53),
        p_b2g: 2.0_f64.powi(-53),
        ..Default::default()
    })
    .unwrap();
    let pi_tiny = tiny.initial_distribution(InitialState::Stationary).unwrap();
    assert!((pi_tiny[0] - 0.5).abs() < 1e-12);
    assert!((pi_tiny[1] - 0.5).abs() < 1e-12);

    // Asymmetric tiny rates (1e-12 vs 3e-12 => pi = [0.75, 0.25]).
    let asym = BitChannel::gilbert_elliott(GEParams {
        p_g2b: 1e-12,
        p_b2g: 3e-12,
        ..Default::default()
    })
    .unwrap();
    let pi_asym = asym.initial_distribution(InitialState::Stationary).unwrap();
    assert!((pi_asym[0] - 0.75).abs() < 1e-12, "pi_asym {pi_asym:?}");
    assert!((pi_asym[1] - 0.25).abs() < 1e-12, "pi_asym {pi_asym:?}");

    // Unreachable closed class never selected from state 0 (0 -> 0, while 1 <-> 2 is unreachable).
    let unreach = BitChannel::from_parts(
        vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![0.0, 1.0, 0.0],
        ],
        vec![StateLaw::new(0.0, 0.0); 3],
    )
    .unwrap();
    assert_eq!(
        unreach
            .initial_distribution(InitialState::Stationary)
            .unwrap(),
        vec![1.0, 0.0, 0.0]
    );

    // Ill-conditioned 3-state closed class (row-scaled condition exceeds rcond bound) MUST fail cleanly.
    let eps = 1e-15_f64;
    let ill = BitChannel::from_parts(
        vec![
            vec![0.5 - eps, 0.5, eps],
            vec![0.5, 0.5 - eps, eps],
            vec![eps, eps, 1.0 - 2.0 * eps],
        ],
        vec![StateLaw::new(0.0, 0.0); 3],
    )
    .unwrap();
    let err = ill
        .initial_distribution(InitialState::Stationary)
        .unwrap_err();
    assert!(matches!(
        err,
        ConfigError::Numerical {
            solve: SolveKind::Stationary,
            failure: NumericFailure::IllConditioned | NumericFailure::ExcessiveResidual
        }
    ));
}

#[test]
fn ge_fixed_occupancy_rare_state_and_degenerate_regressions() {
    // Fixed occupancy in memoryless limit must preserve pi_bad = 0.4.
    let mem =
        GEParams::from_stats(GETarget::new(0.25, 4.0 / 3.0).ber_bad(0.25).pi_bad(0.4)).unwrap();
    assert!((mem.p_g2b - 0.4).abs() < 1e-14);
    assert!((mem.p_b2g - 0.6).abs() < 1e-14);
    let a_mem = mem.analyze().unwrap();
    assert!((a_mem.ber - 0.25).abs() < 1e-14);
    assert!((a_mem.pi_bad - 0.4).abs() < 1e-14);

    // Equal emissions with incompatible mean run length MUST fail.
    let err_iid =
        GEParams::from_stats(GETarget::new(0.5, 3.0).ber_bad(0.5).pi_bad(0.4)).unwrap_err();
    assert!(matches!(
        err_iid,
        ConfigError::InfeasibleTarget {
            model: Model::GilbertElliott,
            reason: FitReason::ImpossibleRunLength
        }
    ));

    // Rare-state regression (pb = 1e-10, h = 1.0, x = 1e-10, L = 2.0).
    let rare = GEParams::from_stats(GETarget::new(1e-10, 2.0).ber_bad(1.0).pi_bad(1e-10)).unwrap();
    assert_eq!(rare.ber_good, 0.0);
    assert!((rare.p_b2g - 0.5).abs() < 1e-14);
    assert!((rare.p_g2b - 5e-11).abs() < 1e-16);
    let a_rare = rare.analyze().unwrap();
    assert!((a_rare.ber - 1e-10).abs() < 1e-22);
    assert!((a_rare.mean_error_run.unwrap() - 2.0).abs() < 1e-9);

    // Zero BER with positive pi_bad and positive ber_bad is infeasible.
    let zero_bad =
        GEParams::from_stats(GETarget::new(0.0, 2.0).ber_bad(0.5).pi_bad(0.5)).unwrap_err();
    assert!(matches!(
        zero_bad,
        ConfigError::InfeasibleTarget {
            reason: FitReason::ImpossibleEmission,
            ..
        }
    ));

    // Zero BER with zero emissions preserves occupancy.
    let zero_both =
        GEParams::from_stats(GETarget::new(0.0, 2.0).ber_bad(0.0).pi_bad(0.35)).unwrap();
    let a_zb = zero_both.analyze().unwrap();
    assert_eq!(a_zb.ber, 0.0);
    assert_eq!(a_zb.mean_error_run, None);
    assert!((a_zb.pi_bad - 0.35).abs() < 1e-14);

    // Manually constructed invalid GEParams fails analyze().
    let bad_ge = GEParams {
        ber_bad: 1.5,
        ..Default::default()
    };
    assert!(matches!(
        bad_ge.analyze(),
        Err(ConfigError::InvalidProbability {
            parameter: "ber_bad",
            ..
        })
    ));

    // All-error absorbing channel returns Some(INFINITY).
    let all_err = GEParams {
        p_g2b: 0.0,
        p_b2g: 0.0,
        ber_good: 1.0,
        ber_bad: 1.0,
        ..Default::default()
    }
    .analyze()
    .unwrap();
    assert_eq!(all_err.mean_error_run, Some(f64::INFINITY));
}

#[test]
fn fritchman_bimodal_moment_fit_and_gap_survival_diagnostics() {
    let mut trace = Vec::new();
    for _ in 0..20 {
        trace.extend([true, true]);
        trace.push(false);
        trace.extend([true, true]);
        trace.extend([false; 200]);
    }
    let (params, _) = fit_fritchman1(&trace, 0.9).unwrap();

    let mut out = [GapSurvival::default(); 3];
    gap_survival_into(&trace, params, &[1, 2, 200], &mut out).unwrap();
    assert_eq!(out[0].empirical, Some(1.0));
    assert!((out[1].empirical.unwrap() - 19.0 / 39.0).abs() < 1e-12);
    assert!((out[1].empirical.unwrap() - out[1].model).abs() > 0.3);
    assert!((out[2].empirical.unwrap() - out[2].model).abs() > 0.25);

    // No complete interior gap yields empirical = None while model remains finite.
    let single_err = [false, true, false, false];
    let mut g_none = [out[0]; 1];
    gap_survival_into(&single_err, params, &[2], &mut g_none).unwrap();
    assert_eq!(g_none[0].empirical, None);
    assert_eq!(g_none[0].completed_gaps, 0);
    assert!(g_none[0].model.is_finite());

    // Impossible gap starting probability (p_b2g == 0, ber_bad == 1.0) returns InfeasibleTarget.
    let stuck_bad = GEParams {
        p_g2b: 0.0,
        p_b2g: 0.0,
        ber_good: 0.0,
        ber_bad: 1.0,
        ..Default::default()
    };
    assert!(matches!(
        gap_survival_into(&trace, stuck_bad, &[1], &mut g_none),
        Err(ConfigError::InfeasibleTarget {
            model: Model::Fritchman,
            ..
        })
    ));

    // Fritchman constructor error formats cleanly (no GE string).
    let f_err = fritchman(1, &[0.1], 0.5, &[0.5], 0.5).unwrap_err();
    assert!(!f_err.to_string().contains("GE"));
}

#[test]
fn snr_accuracy_and_extreme_bounds() {
    // Exact erfc(10^(db/20)) / 2 reference values across [-5, 28] dB.
    for &(db, exact) in &[
        (-5.0, 0.213_228_018_357_620_34),
        (0.0, 0.078_649_603_525_142_57),
        (5.0, 0.005_953_867_147_778_661),
        (10.0, 3.872_108_215_522_037e-6),
        (14.0, 6.810_189_128_780_765e-13),
        (20.0, 1.044_243_791_881_272_4e-45),
        (28.0, 1.068_460_737_556_413_4e-276),
    ] {
        let got = bpsk_ber_awgn(db);
        let rel = (got - exact).abs() / exact;
        assert!(
            rel < 1e-12,
            "awgn db={db}: got={got:e} exact={exact:e} rel={rel:e}"
        );
    }

    // Deep subnormal near x = 27.1 (10^(db/20) = 27.1 => db = 20*log10(27.1) ≈ 28.65938 dB).
    let db_sub = 20.0 * 27.1_f64.log10();
    let b_sub = bpsk_ber_awgn(db_sub);
    assert!(b_sub > 0.0 && b_sub < f64::MIN_POSITIVE, "b_sub={b_sub:e}");

    assert_eq!(bpsk_ber_awgn(29.0), 0.0);
    assert_eq!(bpsk_ber_awgn(f64::INFINITY), 0.0);
    assert_eq!(bpsk_ber_awgn(f64::NEG_INFINITY), 0.5);
    assert!(bpsk_ber_awgn(f64::NAN).is_nan());

    // Rayleigh BER across normal and extreme SNRs.
    for &(db, exact) in &[
        (-5.0, 0.254_921_913_794_785_5),
        (0.0, 0.146_446_609_406_726_24),
        (10.0, 0.023_268_705_377_203_84),
        (20.0, 0.002_481_404_895_005_432),
        (100.0, 2.499_999_999_812_5e-11),
    ] {
        let got = bpsk_ber_rayleigh(db);
        let rel = (got - exact).abs() / exact;
        assert!(rel < 1e-12, "rayleigh db={db}: got={got:e} exact={exact:e}");
    }
    let r3090 = bpsk_ber_rayleigh(3090.0);
    assert!(
        r3090 > 0.0 && (r3090 - 2.5e-310).abs() / 2.5e-310 < 1e-9,
        "r3090={r3090:e}"
    );
    assert_eq!(bpsk_ber_rayleigh(f64::INFINITY), 0.0);
    assert_eq!(bpsk_ber_rayleigh(f64::NEG_INFINITY), 0.5);
    assert!(bpsk_ber_rayleigh(f64::NAN).is_nan());

    // SNR conversions avoid intermediate ratio overflow.
    let sig = sigma_from_snr_linear(1e300, 1e-100).unwrap();
    assert!((sig - 1e200).abs() / 1e200 < 1e-12);
    assert!((sigma_from_eb_n0_db(0.0, 0.5).unwrap() - 1.0).abs() < 1e-14);
    assert!((variance_from_eb_n0_db(0.0, 0.5).unwrap() - 1.0).abs() < 1e-14);

    // BiAwgn positive f32 subnormal variance vs zero-rounded variance.
    let key = Seed::new(1).stream(0);
    assert!(matches!(
        BiAwgn::new(key, 1e-25_f32),
        Err(ConfigError::UnrepresentableScale {
            parameter: "noise_variance"
        })
    ));
    let sub_ok = BiAwgn::new(key, 1e-20_f32).unwrap();
    assert!(sub_ok.variance() > 0.0 && sub_ok.variance() < f32::MIN_POSITIVE);
    assert!(BiAwgn::new(key, 0.0).is_ok());
    assert!(BiAwgn::new(key, -0.0).unwrap().sigma() == 0.0);
    assert!(BiAwgn::new(key, 1e20_f32).is_err());

    let mut r = [0.0_f32; 2];
    assert!(matches!(
        bpsk_with_noise_into(Bits::unpacked(&[0, 1]), &[0.0, 0.0], -1.0, &mut r),
        Err(Error::Config(_))
    ));
    let mut r64 = [0.0_f64; 2];
    assert!(matches!(
        add_scaled_noise_into(&[0.0, f64::NAN], &[0.0, 0.0], 1.0, &mut r64),
        Err(Error::Channel(ChannelError::NonFiniteSample {
            index: 1,
            ..
        }))
    ));
    let raw = RealAwgn::new(key, 1.0).unwrap();
    assert!(matches!(
        raw.with_noise_into(&[f64::MAX, 0.0], &[1e308, 0.0], &mut r64),
        Err(ChannelError::SampleOverflow { index: 0 })
    ));
}

#[test]
fn rollback_and_erasure_phase_ordering_regressions() {
    // 1. Batch final-payload TimeOverflow rolls back ALL observable Channel state.
    let mut ch = Channel::builder(123)
        .try_gilbert_elliott(GEParams {
            p_g2b: 0.3,
            p_b2g: 0.4,
            ber_good: 0.1,
            ber_bad: 0.4,
            ..Default::default()
        })
        .unwrap()
        .delivery(DeliveryParams {
            base_delay: 1e308,
            ..Default::default()
        })
        .build()
        .unwrap();
    let ch_clone = ch.clone();
    let payloads = vec![vec![0x55u8; 8], vec![0x55u8; 8]];
    let err = ch
        .transmit_with_times(&payloads, &[0.0, 1e308])
        .unwrap_err();
    assert!(matches!(
        err,
        ChannelError::TimeOverflow { seq: 1, copy_no: 0 }
    ));
    assert_eq!(ch.bit_state(), ch_clone.bit_state());
    assert_eq!(
        ch.transmit(&[vec![0xAAu8; 16]]).unwrap(),
        ch_clone.clone().transmit(&[vec![0xAAu8; 16]]).unwrap()
    );

    // 2. Erasure-dropped packet whose unused delay WOULD overflow must succeed without consuming delay.
    let mut ch_edrop = Channel::builder(55)
        .try_bit_memoryless(0.0, 1.0)
        .unwrap()
        .erasure(ErasureHandling::Drop)
        .delivery(DeliveryParams {
            base_delay: 1e308,
            dup_prob: 1.0,
            dup_max_extra: 2,
            ..Default::default()
        })
        .collect_events(true)
        .build()
        .unwrap();
    let out = ch_edrop
        .transmit_with_times(&[vec![0u8; 4]], &[1e308])
        .unwrap();
    assert_eq!(out.stats().inputs, 1);
    assert_eq!(out.stats().duplicates, 2);
    assert_eq!(out.stats().erasure_dropped, 3);
    assert_eq!(out.stats().delivered, 0);
    assert_eq!(
        out.events()
            .iter()
            .filter(|e| matches!(e, Event::ErasureDropped { .. }))
            .count(),
        3
    );

    // 3. Copy-number inversions inside same orig_index.
    let mut ch_inv = Channel::builder(88)
        .delivery(DeliveryParams {
            base_delay: 50.0,
            jitter: 40.0,
            dist: JitterDist::Uniform,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .build()
        .unwrap();
    let out_inv = ch_inv.transmit(&vec![vec![0u8; 2]; 20]).unwrap();
    // Verify out_of_order_pairs agrees with (orig_index, copy_no) inversions!
    let expected_inv = out_inv
        .delivered()
        .windows(2)
        .filter(|w| (w[0].orig_index, w[0].copy_no) > (w[1].orig_index, w[1].copy_no))
        .count() as u64;
    assert_eq!(out_inv.stats().out_of_order_pairs, expected_inv);

    // 4. DeliveryQueue failure after multiple due transmissions restores ALL pending & link state!
    let key = Seed::new(77).stream(0);
    let mut dq = DeliveryQueue::new(
        key,
        DeliveryParams {
            loss: LossModel::gilbert_elliott(PacketGeParams {
                pi_bad: 0.5,
                mean_bad_len: 2.0,
                loss_good: 0.0,
                loss_bad: 0.0,
            })
            .unwrap(),
            base_delay: 1e308,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dq.watermark(), None);
    assert_eq!(dq.pop_ready(), None);
    dq.submit("first", -0.0).unwrap();
    dq.submit("second", 1.5e308).unwrap();
    let err_dq = dq.advance_to(1.5e308).unwrap_err();
    assert!(matches!(
        err_dq,
        ChannelError::TimeOverflow { seq: 1, copy_no: 0 }
    ));
    assert_eq!(dq.watermark(), None);
    assert_eq!(dq.pending(), 2);
    // Advancing to 1e308 delivers "first" cleanly!
    let mut got = Vec::new();
    dq.release_through(1e308, |a| got.push((*a.payload, a.seq)))
        .unwrap();
    assert_eq!(got, vec![("first", 0)]);
    assert_eq!(dq.watermark(), Some(1e308));
    assert!(matches!(
        dq.submit("late", 1e308),
        Err(ChannelError::LateSubmission { .. })
    ));
    assert!(matches!(
        dq.advance_to(10.0),
        Err(ChannelError::WatermarkRegression { .. })
    ));

    // Equal arrival with reversed submission/transmission tie-breaking.
    let mut dq2 = DeliveryQueue::new(key, DeliveryParams::default()).unwrap();
    dq2.submit("t2", 2.0).unwrap();
    dq2.submit("t1_a", 1.0).unwrap();
    dq2.submit("t1_b", 1.0).unwrap();
    let mut order = Vec::new();
    dq2.drain_all(|a| order.push((*a.payload, a.seq))).unwrap();
    assert_eq!(order, vec![("t1_a", 1), ("t1_b", 2), ("t2", 0)]);
    assert!(matches!(
        dq2.submit("after", 5.0),
        Err(ChannelError::QueueClosed)
    ));

    // 5. All-true erased slice overwritten cleanly + mixed error=1, erasure=2^-60 rejected!
    let mut sc = SymbolChannel::qsc(key, 256, 0.0).unwrap();
    let mut buf = [0u8, 255];
    let mut erased = [true, true];
    sc.apply_in_place(&mut buf, &mut erased).unwrap();
    assert_eq!(erased, [false, false]);
    assert!(SymbolChannel::mixed(key, 256, 1.0, 2.0_f64.powi(-60)).is_err());
    assert!(SymbolChannel::qsc(key, u128::MAX, 0.1).is_ok());

    let mut scratch = vec![0usize; 6];
    let mut syms = [0u16, 1, 2, 3, 4, 5];
    let mut er6 = [false; 6];
    let cnt = SymbolChannel::qsc(key, 10, 0.0)
        .unwrap()
        .fixed_weight_in_place(&mut syms, 3, 3, &mut er6, &mut scratch)
        .unwrap();
    assert_eq!(cnt.errors, 3);
    assert_eq!(cnt.erasures, 3);

    let mut bits_buf = [0u8; 5];
    let mut ps = PatternSampler::new(key);
    let mut b_scratch = vec![0usize; 5];
    ps.flip_bits_in_place(BitsMut::unpacked(&mut bits_buf), 5, &mut b_scratch)
        .unwrap();
    assert_eq!(bits_buf, [1; 5]);

    let mut pkt = PacketLink::new(key, DeliveryParams::default()).unwrap();
    let mut plans = [CopyPlan::default(); 2];
    let pc = pkt.sample_into(-0.0, &mut plans).unwrap();
    assert_eq!(pc.copies, 1);
    assert_eq!(plans[0].arrival, 0.0);

    // NetworkCopy vs Retransmit event accounting and PacketGe calibration.
    let _lm = LossModel::from_stationary_loss(0.2, 0.9).unwrap();
    let _gep = LossModel::from_transitions(PacketGeTransitions {
        p_g2b: 0.0,
        p_b2g: 0.0,
        loss_good: 0.12,
        loss_bad: 0.9,
    })
    .unwrap();
    assert!((_gep.stationary_loss().unwrap() - 0.12).abs() < 1e-14);
    let mut ch_retx = Channel::builder(10)
        .try_bit_memoryless(0.5, 0.0)
        .unwrap()
        .delivery(DeliveryParams {
            duplication: DuplicationMode::Retransmit,
            dup_prob: 1.0,
            dup_max_extra: 1,
            ..Default::default()
        })
        .collect_events(true)
        .build()
        .unwrap();
    let retx_out = ch_retx.transmit(&[vec![0u8; 32]]).unwrap();
    let flip_events = retx_out
        .events()
        .iter()
        .filter(|e| matches!(e, Event::BitFlip { .. }))
        .count() as u64;
    assert_eq!(flip_events, retx_out.stats().bits_flipped);
    assert_eq!(retx_out.stats().attempts, 2);
}
