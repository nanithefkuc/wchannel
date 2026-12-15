use core::num::NonZeroU64;
use wchannel::binary::{BitChannel, BitLink, BitsMut, Bsc, ErasureUnit, StateLaw};
use wchannel::observation::RealAwgn;
use wchannel::packet::{DeliveryParams, JitterDist, LossModel, PacketGeParams, PacketLink};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, Seed};
use wchannel::snr::bpsk_ber_awgn;
use wchannel::symbol::{GroupEffect, GroupSelection, Groups, SymbolChannel};
use wchannel::{Channel, InitialState};

#[test]
fn bsc_sparse_and_dense_binomial_counts() {
    for &p in &[0.004, 0.25, 0.992] {
        let key = Seed::new(1001).stream(0);
        let mut bsc = Bsc::new(key, p).unwrap();
        let n = 100_000usize;
        let mut buf = vec![0u8; n];
        let flips = bsc.apply_in_place(BitsMut::unpacked(&mut buf)).unwrap();
        let mean = n as f64 * p;
        let sd = (n as f64 * p * (1.0 - p)).sqrt();
        assert!(
            ((flips as f64) - mean).abs() < 6.0 * sd,
            "p={p}: flips={flips}, expected {mean} +/- 6*{sd}"
        );
    }
}

#[test]
fn qsc_uniform_chi_square_and_large_q_bins() {
    let key = Seed::new(2026).stream(4);
    let q = 7u128;
    let mut sc = SymbolChannel::qsc(key, q, 1.0).unwrap();
    let n = 60_000usize;
    let mut syms = vec![3u8; n];
    let mut erased = vec![false; n];
    let cnt = sc.apply_in_place(&mut syms, &mut erased).unwrap();
    assert_eq!(cnt.errors, n);

    let mut counts = [0usize; 7];
    for &s in &syms {
        assert_ne!(s, 3);
        counts[usize::from(s)] += 1;
    }
    let expected = n as f64 / 6.0;
    let chi2: f64 = counts
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != 3)
        .map(|(_, &c)| {
            let d = c as f64 - expected;
            d * d / expected
        })
        .sum();
    // 5 dof: 99.9% threshold is ~20.5
    assert!(chi2 < 25.0, "chi2={chi2} counts={counts:?}");

    // Large q = 2^64 - 2^32 + 1 (Goldilocks) residue bins across 60k trials.
    let q_gold = (1u128 << 64) - (1u128 << 32) + 1;
    let mut sc_big = SymbolChannel::qsc(key, q_gold, 1.0).unwrap();
    let mut big_syms = vec![0u64; 12_000];
    let mut er_big = vec![false; 12_000];
    sc_big.apply_in_place(&mut big_syms, &mut er_big).unwrap();
    let mut bins = [0usize; 6];
    for &s in &big_syms {
        assert!(s > 0 && u128::from(s) < q_gold);
        bins[(s % 6) as usize] += 1;
    }
    let exp_b = 12_000.0 / 6.0;
    let chi2_b: f64 = bins
        .iter()
        .map(|&c| {
            let d = c as f64 - exp_b;
            d * d / exp_b
        })
        .sum();
    assert!(chi2_b < 25.0, "large-q chi2={chi2_b} bins={bins:?}");
}

#[test]
fn fixed_weight_subset_uniformity_and_sparse_gap_survival() {
    // Exhaustive C(5, 2) = 10 subset uniformity test.
    let key = Seed::new(333).stream(1);
    let mut ps = PatternSampler::new(key);
    let mut scratch = [0usize; 5];
    let mut sel = [0usize; 2];
    let mut mask_counts = [0usize; 32];
    let trials = 20_000usize;
    for _ in 0..trials {
        ps.support_into(5, &mut sel, &mut scratch);
        let mask = (1usize << sel[0]) | (1usize << sel[1]);
        mask_counts[mask] += 1;
    }
    let exp = trials as f64 / 10.0;
    let chi2: f64 = mask_counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let d = c as f64 - exp;
            d * d / exp
        })
        .sum();
    assert_eq!(mask_counts.iter().filter(|&&c| c > 0).count(), 10);
    assert!(chi2 < 30.0, "subset chi2={chi2}");

    // Sparse geometric gap survival P(gap >= k) = (1 - p)^k at p = 0.005.
    let p = 0.005;
    let mut bsc = Bsc::new(key, p).unwrap();
    let mut buf = vec![0u8; 400_000];
    bsc.apply_in_place(BitsMut::unpacked(&mut buf)).unwrap();
    let mut gaps = Vec::new();
    let mut cur = 0usize;
    for &b in &buf {
        if b == 1 {
            gaps.push(cur);
            cur = 0;
        } else {
            cur += 1;
        }
    }
    let surv_100 = gaps.iter().filter(|&&g| g >= 100).count() as f64 / gaps.len() as f64;
    let expected_s = (1.0 - p).powi(100);
    assert!(
        (surv_100 - expected_s).abs() < 0.05,
        "sparse gap survival {surv_100} vs {expected_s}"
    );
}

#[test]
fn packet_ge_correlated_loss_and_stationary_occupancy() {
    let key = Seed::new(8080).stream(0);
    let target = 0.20;
    let corr = 0.80;
    let params = DeliveryParams {
        loss: LossModel::from_stationary_loss(target, corr).unwrap(),
        initial: InitialState::Stationary,
        ..Default::default()
    };
    let mut pl = PacketLink::new(key, params).unwrap();
    let mut plans = [Default::default(); 2];
    let n = 40_000usize;
    let mut drops = 0usize;
    let mut consec_drops = 0usize;
    let mut prev = false;
    for i in 0..n {
        let c = pl.sample_into(i as f64, &mut plans).unwrap();
        let d = c.network_dropped > 0;
        if d {
            drops += 1;
            if prev {
                consec_drops += 1;
            }
        }
        prev = d;
    }
    let emp_loss = drops as f64 / n as f64;
    assert!((emp_loss - target).abs() < 0.02, "emp_loss={emp_loss}");
    // P(D_t=1 & D_{t-1}=1) = lambda * (corr + (1-corr)*p)
    let p_fresh = target * (1.0 - corr) / ((1.0 - target) + target * (1.0 - corr));
    let expected_consec = target * (corr + (1.0 - corr) * p_fresh);
    let emp_consec = consec_drops as f64 / (n - 1) as f64;
    assert!(
        (emp_consec - expected_consec).abs() < 0.02,
        "emp_consec={emp_consec} vs {expected_consec}"
    );

    // Genuine PacketGE stationary loss rate.
    let pge = LossModel::gilbert_elliott(PacketGeParams {
        pi_bad: 0.25,
        mean_bad_len: 8.0,
        loss_good: 0.01,
        loss_bad: 0.61,
    })
    .unwrap();
    let expected_ge_loss = pge.stationary_loss().unwrap(); // 0.75*0.01 + 0.25*0.61 = 0.16
    let mut pl_ge = PacketLink::new(
        key,
        DeliveryParams {
            loss: pge,
            initial: InitialState::Stationary,
            ..Default::default()
        },
    )
    .unwrap();
    let mut ge_drops = 0usize;
    for i in 0..40_000 {
        let c = pl_ge.sample_into(i as f64, &mut plans).unwrap();
        ge_drops += usize::from(c.network_dropped);
    }
    assert!((ge_drops as f64 / 40_000.0 - expected_ge_loss).abs() < 0.025);

    // Stationary Markov occupancy empirical match on 3-state chain.
    let mc = BitChannel::from_parts(
        vec![
            vec![0.8, 0.2, 0.0],
            vec![0.0, 0.5, 0.5],
            vec![0.5, 0.0, 0.5],
        ],
        vec![StateLaw::new(0.0, 0.0); 3],
    )
    .unwrap();
    let pi_exact = mc.initial_distribution(InitialState::Stationary).unwrap();
    let mut counts = [0u64; 3];
    for s in 0..500u64 {
        let link = BitLink::new(
            mc.clone(),
            Seed::new(s).stream(0),
            InitialState::Stationary,
            ErasureUnit::Bit,
        )
        .unwrap();
        counts[link.state()] += 1;
    }
    for (idx, &p_ex) in pi_exact.iter().enumerate() {
        let emp = counts[idx] as f64 / 500.0;
        assert!(
            (emp - p_ex).abs() < 0.07,
            "state {idx} emp={emp} exact={p_ex}"
        );
    }
}

#[test]
fn gaussian_pareto_and_awgn_hard_decision_ber() {
    let key = Seed::new(5150).stream(0);
    let mut rng = key.rng(Domain::Gaussian);
    let n = 50_000usize;
    let mut z = vec![0.0_f64; n];
    rng.fill_standard_normal_f64(&mut z);
    let mean = z.iter().sum::<f64>() / n as f64;
    let var = z.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let frac_pos = z.iter().filter(|&&v| v > 0.0).count() as f64 / n as f64;
    let frac_1sd = z.iter().filter(|&&v| v.abs() <= 1.0).count() as f64 / n as f64;
    assert!(mean.abs() < 0.025, "mean={mean}");
    assert!((var - 1.0).abs() < 0.03, "var={var}");
    assert!((frac_pos - 0.5).abs() < 0.02);
    assert!((frac_1sd - 0.68268949).abs() < 0.02);

    // Hard-decision BPSK over uncoded AWGN at 2.0 dB vs bpsk_ber_awgn(2.0).
    let mut awgn = RealAwgn::from_snr_linear(key, 1.0, 2.0 * 10.0_f64.powf(0.2)).unwrap();
    let tx = vec![1.0_f64; 100_000];
    let mut rx = vec![0.0_f64; 100_000];
    awgn.apply_into(&tx, &mut rx).unwrap();
    let emp_ber = rx.iter().filter(|&&y| y < 0.0).count() as f64 / 100_000.0;
    let ana_ber = bpsk_ber_awgn(2.0);
    assert!(
        (emp_ber - ana_ber).abs() < 0.005,
        "emp={emp_ber} ana={ana_ber}"
    );

    // Pareto tail CDF survival: P(excess >= t) = (1 + t / j)^(-alpha).
    let j = 2.0;
    let alpha = 2.0;
    let mut ch = Channel::builder(19)
        .delivery(DeliveryParams {
            base_delay: 0.0,
            jitter: j,
            dist: JitterDist::Pareto { alpha },
            ..Default::default()
        })
        .build()
        .unwrap();
    let out = ch.transmit(&vec![vec![0u8; 1]; 20_000]).unwrap();
    let t = 4.0;
    let surv = out.delivered().iter().filter(|d| d.delay >= t).count() as f64 / 20_000.0;
    let expected = (1.0_f64 + t / j).powf(-alpha); // (1 + 2)^(-2) = 1/9
    assert!(
        (surv - expected).abs() < 0.015,
        "pareto surv={surv} vs {expected}"
    );

    // Grouped column burst coverage check.
    let mut sc = SymbolChannel::qsc(key, 16, 0.0).unwrap();
    let mut grid = vec![0u8; 12];
    let mut er = vec![false; 12];
    let mut scratch = vec![0usize; 4];
    let gcnt = sc
        .grouped_in_place(
            &mut grid,
            Groups::Columns { rows: 3, cols: 4 },
            GroupSelection::Burst { count: 2 },
            GroupEffect::SubstituteAll,
            &mut er,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(gcnt.errors, 6);
    assert_eq!(grid.iter().filter(|&&x| x != 0).count(), 6);
    let _ = rng.below_u64(NonZeroU64::new(3).unwrap());
}
