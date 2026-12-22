//! Integration tests for deterministic supports, sparse/subset sampling, lazy combinations,
//! prescribed bit/symbol effects, erased-slot fill isolation, and causal packet plan replay.

use std::collections::HashSet;

use wchannel::binary::{Bits, BitsMut, erase_at_into, flip_at_in_place};
use wchannel::error::ChannelError;
use wchannel::packet::{
    CopyPlan, DeliveryParams, DeliveryQueue, JitterDist, LossModel, MAX_EXTRA_COPIES,
    PacketGeParams, PacketLink,
};
use wchannel::pattern::{
    PatternSampler, first_combination, mask_to_support_into, next_combination,
};
use wchannel::rng::Seed;
use wchannel::symbol::{ErasedFill, SymbolChannel};

#[test]
fn sparse_support_large_domain_uniformity_and_edges() {
    let key = Seed::new(0x5A1E_59A2).stream(1);
    let mut pat = PatternSampler::new(key);

    // 24-bit ESI population (16,777,216) with weight 102 — zero O(population) scratch!
    let pop = 1u64 << 24;
    let chosen = pat.sparse_support(pop, 102);
    assert_eq!(chosen.len(), 102);
    let unique: HashSet<u64> = chosen.iter().copied().collect();
    assert_eq!(unique.len(), 102);
    assert!(chosen.iter().all(|&x| x < pop));

    // Edge cases: weight 0 draws no RNG; weight == population yields a full permutation.
    let mut p_empty = PatternSampler::new(key);
    let mut p_ref = PatternSampler::new(key);
    assert!(p_empty.sparse_support(pop, 0).is_empty());
    let mut zero_buf = [];
    p_empty.sparse_support_into(0, &mut zero_buf);
    assert_eq!(p_empty.sparse_support(10, 3), p_ref.sparse_support(10, 3));

    let mut full = [0u64; 8];
    pat.sparse_support_into(8, &mut full);
    let mut sorted = full.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, (0u64..8).collect::<Vec<_>>());

    // Statistical uniformity check on ordered pairs (n = 6, t = 2 -> 30 ordered pairs).
    let trials = 30_000usize;
    let mut pair_counts = [[0usize; 6]; 6];
    let mut first_counts = [0usize; 6];
    let mut buf = [0u64; 2];
    for _ in 0..trials {
        pat.sparse_support_into(6, &mut buf);
        assert_ne!(buf[0], buf[1]);
        pair_counts[buf[0] as usize][buf[1] as usize] += 1;
        first_counts[buf[0] as usize] += 1;
    }
    let expected_pair = trials as f64 / 30.0;
    let mut chi2 = 0.0;
    for (a, row) in pair_counts.iter().enumerate() {
        for (b, &c) in row.iter().enumerate() {
            if a != b {
                let d = c as f64 - expected_pair;
                chi2 += d * d / expected_pair;
            }
        }
    }
    assert!(chi2 < 75.0, "ordered pair chi2 = {chi2} too large (df=29)");
    let expected_first = trials as f64 / 6.0;
    for &c in &first_counts {
        assert!(
            ((c as f64) - expected_first).abs() < 350.0,
            "first coordinate marginal skewed: {first_counts:?}"
        );
    }
}

#[test]
fn subset_sampling_mask_conversion_and_combinations() {
    let key = Seed::new(0x50B5_E701).stream(2);
    let mut pat = PatternSampler::new(key);

    // Subset-restricted sampling on both sorted and unsorted subsets.
    let subset_sorted = [2usize, 5, 7, 11, 13, 17, 19, 23];
    let subset_unsorted = [23usize, 2, 17, 5, 19, 7, 13, 11];
    let mut sel = [0usize; 4];
    let mut scratch = [0usize; 8];

    // Zero weight consumes zero RNG.
    let mut p0 = PatternSampler::new(key);
    let mut p1 = PatternSampler::new(key);
    p0.support_in_subset_into(&subset_sorted, &mut [], &mut scratch);
    p0.support_in_subset_into(&subset_sorted, &mut sel, &mut scratch);
    let mut sel1 = [0usize; 4];
    p1.support_in_subset_into(&subset_sorted, &mut sel1, &mut scratch);
    assert_eq!(sel, sel1);
    assert!(sel.iter().all(|c| subset_sorted.contains(c)));
    assert_eq!(sel.iter().copied().collect::<HashSet<_>>().len(), 4);

    // Full subset returns exact permutation of unsorted subset.
    let mut full = [0usize; 8];
    pat.support_in_subset_into(&subset_unsorted, &mut full, &mut scratch);
    let mut sorted = full.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, subset_sorted);

    // mask_to_support_into
    let mask = [false, true, false, true, true, false, true];
    let mut out = [99usize; 6];
    let n_true = mask_to_support_into(&mask, &mut out);
    assert_eq!(n_true, 4);
    assert_eq!(&out[..n_true], &[1, 3, 4, 6]);
    assert_eq!(mask_to_support_into(&[false; 4], &mut []), 0);

    // Lazy lexicographic combinations: C(16, 3) == 560 distinct strictly-ascending tuples.
    let mut c3 = [0usize; 3];
    first_combination(&mut c3, 16);
    let mut seen = HashSet::new();
    let mut prev: Option<[usize; 3]> = None;
    loop {
        if let Some(p) = prev {
            assert!(c3 > p, "combinations must advance lexicographically");
        }
        assert!(c3[0] < c3[1] && c3[1] < c3[2] && c3[2] < 16);
        assert!(seen.insert(c3));
        prev = Some(c3);
        if !next_combination(&mut c3, 16) {
            break;
        }
    }
    assert_eq!(seen.len(), 560);
    assert_eq!(c3, [13, 14, 15]);
    assert!(!next_combination(&mut c3, 16));

    // Edge cases k = 0, k = n, n = 0.
    let mut empty = [];
    first_combination(&mut empty, 5);
    assert!(!next_combination(&mut empty, 5));
    first_combination(&mut empty, 0);
    assert!(!next_combination(&mut empty, 0));
    let mut all4 = [0usize; 4];
    first_combination(&mut all4, 4);
    assert_eq!(all4, [0, 1, 2, 3]);
    assert!(!next_combination(&mut all4, 4));
}

#[test]
fn prescribed_binary_and_symbol_effects_with_erased_fill_isolation() {
    let key = Seed::new(0xE2A5_ED01).stream(7);

    // 1. Binary flip_at_in_place and erase_at_into across unpacked, LSB, and MSB layouts.
    let mut unpacked = [0u8, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    let mut lsb = [0b1010_1010_u8, 0b1111_1110_u8]; // top 6 bits of byte 1 are padding!
    let mut msb = [0b0101_0101_u8, 0b0111_1111_u8]; // bottom 6 bits of byte 1 are padding!
    let pos = [9usize, 0, 4, 2]; // unsorted distinct coordinates

    flip_at_in_place(BitsMut::unpacked(&mut unpacked), &pos).unwrap();
    flip_at_in_place(BitsMut::lsb(&mut lsb, 10), &pos).unwrap();
    flip_at_in_place(BitsMut::msb(&mut msb, 10), &pos).unwrap();
    assert_eq!(lsb[1] & 0xFC, 0xFC, "LSB tail padding must stay intact");
    assert_eq!(msb[1] & 0x3F, 0x3F, "MSB tail padding must stay intact");
    for (i, &u) in unpacked.iter().enumerate() {
        let bl = (lsb[i / 8] >> (i % 8)) & 1;
        let bm = (msb[i / 8] >> (7 - (i % 8))) & 1;
        assert_eq!(u, bl);
        assert_eq!(u, bm);
    }

    let mut opt_u = [None; 10];
    let mut opt_l = [None; 10];
    let mut opt_m = [None; 10];
    erase_at_into(Bits::unpacked(&unpacked), &pos, &mut opt_u).unwrap();
    erase_at_into(Bits::lsb(&lsb, 10), &pos, &mut opt_l).unwrap();
    erase_at_into(Bits::msb(&msb, 10), &pos, &mut opt_m).unwrap();
    assert_eq!(opt_u, opt_l);
    assert_eq!(opt_u, opt_m);
    for (i, slot) in opt_u.iter().enumerate() {
        if pos.contains(&i) {
            assert!(slot.is_none());
        } else {
            assert_eq!(*slot, Some(unpacked[i] != 0));
        }
    }

    // Invalid unpacked bit rejected without mutating buffer.
    let mut bad = [0u8, 2, 1];
    assert!(matches!(
        flip_at_in_place(BitsMut::unpacked(&mut bad), &[0, 2]),
        Err(ChannelError::InvalidBit { index: 1, value: 2 })
    ));
    assert_eq!(bad, [0, 2, 1]);

    // 2. SymbolChannel ErasedFill isolation: toggling Keep vs Fixed vs Distinct must NOT
    //    perturb Domain::SymbolReplacement draws or ordinary substitution values!
    let orig = [0u8, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4];
    let err_pos = [1usize, 5, 9];
    let era_pos = [0usize, 3, 7, 11];
    let mut er_mask = [false; 12];
    for &p in &era_pos {
        er_mask[p] = true;
    }

    let mut ch_keep = SymbolChannel::qsc(key, 7, 0.0).unwrap();
    let mut ch_fixed = SymbolChannel::qsc(key, 7, 0.0).unwrap();
    let mut ch_dist = SymbolChannel::qsc(key, 7, 0.0).unwrap();

    let mut s_keep = orig;
    let mut s_fixed = orig;
    let mut s_dist = orig;

    ch_keep
        .substitute_at_in_place(&mut s_keep, &err_pos)
        .unwrap();
    ch_fixed
        .substitute_at_in_place(&mut s_fixed, &err_pos)
        .unwrap();
    ch_dist
        .substitute_at_in_place(&mut s_dist, &err_pos)
        .unwrap();

    assert_eq!(
        ch_keep
            .fill_erased_in_place(&mut s_keep, &er_mask, ErasedFill::Keep)
            .unwrap(),
        0
    );
    let fixed_changed = ch_fixed
        .fill_erased_in_place(&mut s_fixed, &er_mask, ErasedFill::Fixed(6))
        .unwrap();
    assert_eq!(fixed_changed, 4);
    let dist_changed = ch_dist
        .fill_erased_in_place(&mut s_dist, &er_mask, ErasedFill::Distinct)
        .unwrap();
    assert_eq!(dist_changed, 4);

    // Every non-erased coordinate (including substituted ones!) is identical across all three.
    for i in 0..12 {
        if er_mask[i] {
            assert_eq!(s_keep[i], orig[i]);
            assert_eq!(s_fixed[i], 6);
            assert_ne!(s_dist[i], orig[i]);
            assert!(s_dist[i] < 7);
        } else {
            assert_eq!(s_keep[i], s_fixed[i]);
            assert_eq!(s_keep[i], s_dist[i]);
        }
    }

    // Subsequent SymbolReplacement draws remain bit-identical across Keep, Fixed, and Distinct!
    let mut follow_keep = [0u8; 6];
    let mut follow_fixed = [0u8; 6];
    let mut follow_dist = [0u8; 6];
    ch_keep
        .substitute_at_in_place(&mut follow_keep, &[0, 1, 2, 3, 4, 5])
        .unwrap();
    ch_fixed
        .substitute_at_in_place(&mut follow_fixed, &[0, 1, 2, 3, 4, 5])
        .unwrap();
    ch_dist
        .substitute_at_in_place(&mut follow_dist, &[0, 1, 2, 3, 4, 5])
        .unwrap();
    assert_eq!(follow_keep, follow_fixed);
    assert_eq!(follow_keep, follow_dist);
    // Zero-buffer substitute_at produces uniform nonzero 1..q offsets.
    assert!(follow_keep.iter().all(|&v| (1..7).contains(&v)));

    // fill_erased_at_in_place matches fill_erased_in_place on ascending order, and handles Keep/Fixed/Distinct.
    let mut ch_at = SymbolChannel::qsc(key, 7, 0.0).unwrap();
    let mut s_at = orig;
    assert_eq!(
        ch_at
            .fill_erased_at_in_place(&mut s_at, &era_pos, ErasedFill::Keep)
            .unwrap(),
        0
    );
    assert_eq!(
        ch_at
            .fill_erased_at_in_place(&mut s_at, &era_pos, ErasedFill::Distinct)
            .unwrap(),
        4
    );
    for &p in &era_pos {
        assert_eq!(s_at[p], s_dist[p]);
    }
    let ch_at_fixed = ch_at
        .fill_erased_at_in_place(&mut s_at, &[0, 3], ErasedFill::Fixed(0))
        .unwrap();
    assert!(ch_at_fixed <= 2);
    assert_eq!((s_at[0], s_at[3]), (0, 0));

    // set_at_in_place writes explicit values and returns changed count.
    let mut buf = [0u8, 1, 2, 3, 4];
    let changed = ch_at
        .set_at_in_place(&mut buf, &[4, 1, 0], &[4, 6, 5])
        .unwrap();
    assert_eq!(changed, 2); // index 4 stayed 4; indices 1 and 0 changed
    assert_eq!(buf, [5, 6, 2, 3, 4]);

    // Invalid Fixed value rejected before mutating symbols.
    let before = buf;
    assert!(matches!(
        ch_at.fill_erased_in_place(
            &mut buf,
            &[true, false, false, false, false],
            ErasedFill::Fixed(7)
        ),
        Err(ChannelError::InvalidSymbol { value: 7, q: 7, .. })
    ));
    assert!(matches!(
        ch_at.fill_erased_at_in_place(&mut buf, &[0], ErasedFill::Fixed(7)),
        Err(ChannelError::InvalidSymbol { value: 7, q: 7, .. })
    ));
    assert!(matches!(
        ch_at.set_at_in_place(&mut buf, &[0], &[7]),
        Err(ChannelError::InvalidSymbol { value: 7, q: 7, .. })
    ));
    assert_eq!(buf, before);
}

#[test]
fn delivery_queue_clone_non_clone_payload_and_submit_plan_isolation() {
    // Non-Clone payload proves `impl<T> Clone for DeliveryQueue<T>` needs no `T: Clone` bound!
    #[derive(Debug, PartialEq, Eq)]
    struct NonClonePkt(u32);

    let key = Seed::new(0x0AC4_E701).stream(3);
    let params = DeliveryParams {
        loss: LossModel::gilbert_elliott(PacketGeParams {
            pi_bad: 0.25,
            mean_bad_len: 2.5,
            loss_good: 0.02,
            loss_bad: 0.85,
        })
        .unwrap(),
        base_delay: 2.0,
        jitter: 3.0,
        dist: JitterDist::Uniform,
        dup_prob: 0.2,
        dup_max_extra: 2,
        ..Default::default()
    };

    // 1. Bound-free clone matches original queue delivery-for-delivery.
    let mut q1: DeliveryQueue<NonClonePkt> = DeliveryQueue::new(key, params).unwrap();
    q1.submit(NonClonePkt(10), 1.0).unwrap();
    q1.submit(NonClonePkt(20), 4.0).unwrap();
    q1.advance_to(2.0).unwrap();

    let mut q2 = q1.clone();
    q1.submit(NonClonePkt(30), 6.0).unwrap();
    q2.submit(NonClonePkt(30), 6.0).unwrap();

    let mut out1 = Vec::new();
    let mut out2 = Vec::new();
    q1.drain_all(|a| out1.push((a.seq, a.copy_no, a.arrival, a.payload.0)))
        .unwrap();
    q2.drain_all(|a| out2.push((a.seq, a.copy_no, a.arrival, a.payload.0)))
        .unwrap();
    assert_eq!(out1, out2);

    // 2. Round-trip PacketLink::sample_into -> DeliveryQueue::submit_plan matches identically.
    let mut link = PacketLink::new(key, params).unwrap();
    let mut q_replay: DeliveryQueue<u32> =
        DeliveryQueue::new(Seed::new(0x9999).stream(0), DeliveryParams::default()).unwrap();
    let mut expected_arrivals = Vec::new();
    let mut plans = [CopyPlan::default(); 3];
    for i in 0..20u32 {
        let send_time = f64::from(i) * 1.5;
        let counts = link.sample_into(send_time, &mut plans).unwrap();
        let seq = q_replay
            .submit_plan(i, send_time, &plans[..usize::from(counts.copies)])
            .unwrap();
        assert_eq!(seq, u64::from(i));
        for p in &plans[..usize::from(counts.copies)] {
            if !p.dropped {
                expected_arrivals.push((p.arrival, seq, p.copy_no, i));
            }
        }
    }
    expected_arrivals.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut got_arrivals = Vec::new();
    q_replay
        .drain_all(|a| got_arrivals.push((a.arrival, a.seq, a.copy_no, *a.payload)))
        .unwrap();
    assert_eq!(got_arrivals, expected_arrivals);

    // 3. Interleaved prescribed submit_plan leaves stochastic Markov state & RNG completely untouched!
    let mut q_stoch: DeliveryQueue<u32> = DeliveryQueue::new(key, params).unwrap();
    let mut q_mixed: DeliveryQueue<u32> = DeliveryQueue::new(key, params).unwrap();

    for i in 0..8u32 {
        let t = f64::from(i) * 2.0;
        q_stoch.submit(i, t).unwrap();
        q_mixed.submit(i, t).unwrap();
        if i == 2 {
            // Prescribed drop at t = 4.5 (still allocates a seq, delivers nothing).
            q_mixed
                .submit_plan(1000, 4.5, &[CopyPlan::dropped(0)])
                .unwrap();
        }
        if i == 4 {
            // Prescribed reordered + delayed duplicate at t = 8.5.
            let p0 = CopyPlan::delivered(0, 8.5, 5.0).unwrap();
            let p1 = CopyPlan::delivered(1, 8.5, 1.0).unwrap();
            q_mixed.submit_plan(2000, 8.5, &[p0, p1]).unwrap();
        }
    }

    let mut stoch_ev = Vec::new();
    let mut mixed_stoch_ev = Vec::new();
    let mut mixed_prescribed_ev = Vec::new();
    q_stoch
        .drain_all(|a| stoch_ev.push((*a.payload, a.copy_no, a.send_time, a.delay, a.arrival)))
        .unwrap();
    q_mixed
        .drain_all(|a| {
            if *a.payload >= 1000 {
                mixed_prescribed_ev.push((*a.payload, a.copy_no, a.arrival));
            } else {
                mixed_stoch_ev.push((*a.payload, a.copy_no, a.send_time, a.delay, a.arrival));
            }
        })
        .unwrap();
    assert_eq!(
        mixed_stoch_ev, stoch_ev,
        "prescribed submit_plan must not perturb stochastic packet evolution"
    );
    assert_eq!(
        mixed_prescribed_ev,
        vec![(2000, 1, 9.5), (2000, 0, 13.5)],
        "prescribed copies must release in exact (arrival, seq, copy_no) order"
    );

    // 4. Error taxonomy and transactional preservation on invalid plans.
    assert!(matches!(
        CopyPlan::delivered(0, -1.0, 0.0),
        Err(ChannelError::InvalidTime {
            parameter: "send_time",
            ..
        })
    ));
    assert!(matches!(
        CopyPlan::delivered(0, 1.0, f64::NAN),
        Err(ChannelError::InvalidTime {
            parameter: "delay",
            ..
        })
    ));
    assert!(matches!(
        CopyPlan::delivered(0, f64::MAX, f64::MAX),
        Err(ChannelError::TimeOverflow { seq: 0, copy_no: 0 })
    ));

    let mut q_err: DeliveryQueue<u32> = DeliveryQueue::new(key, DeliveryParams::default()).unwrap();
    assert!(matches!(
        q_err.submit_plan(0, 1.0, &[]),
        Err(ChannelError::InvalidPlan { index: 0 })
    ));
    let too_many = [CopyPlan::dropped(0); (MAX_EXTRA_COPIES as usize) + 2];
    assert!(matches!(
        q_err.submit_plan(0, 1.0, &too_many),
        Err(ChannelError::InvalidPlan { index: 0 })
    ));
    // Non-contiguous copy_no
    let bad_copy_no = [CopyPlan::dropped(1)];
    assert!(matches!(
        q_err.submit_plan(0, 1.0, &bad_copy_no),
        Err(ChannelError::InvalidPlan { index: 0 })
    ));
    // Mismatched arrival (plan built for send_time 2.0 submitted at send_time 1.0)
    let mismatch = [CopyPlan::delivered(0, 2.0, 1.0).unwrap()];
    let err = q_err.submit_plan(0, 1.0, &mismatch).unwrap_err();
    assert_eq!(err, ChannelError::InvalidPlan { index: 0 });
    assert!(format!("{err}").contains("invalid packet copy plan"));

    // Queue remains untouched: valid submission still gets seq 0.
    assert_eq!(
        q_err
            .submit_plan(7, 1.0, &[CopyPlan::delivered(0, 1.0, 0.5).unwrap()])
            .unwrap(),
        0
    );
    q_err.advance_to(1.2).unwrap();
    assert!(q_err.pop_ready().is_none()); // arrival 1.5 > watermark 1.2
    assert!(matches!(
        q_err.submit_plan(8, 1.0, &[CopyPlan::dropped(0)]),
        Err(ChannelError::LateSubmission { .. })
    ));
    q_err.advance_to(1.5).unwrap();
    let arr = q_err.pop_ready().unwrap();
    assert_eq!((*arr.payload, arr.seq, arr.arrival), (7, 0, 1.5));
    q_err.drain_all(|_| {}).unwrap();
    assert!(matches!(
        q_err.submit_plan(9, 2.0, &[CopyPlan::dropped(0)]),
        Err(ChannelError::QueueClosed)
    ));
}

#[test]
#[should_panic(expected = "duplicate coordinate")]
fn flip_at_panics_on_duplicate_unsorted_coordinate() {
    let mut bits = [0u8; 8];
    let _ = flip_at_in_place(BitsMut::unpacked(&mut bits), &[5, 1, 3, 5]);
}

#[test]
#[should_panic(expected = "duplicate coordinate")]
fn subset_sampling_panics_on_duplicate_subset_entries() {
    let key = Seed::new(1).stream(0);
    let mut pat = PatternSampler::new(key);
    let mut sel = [0usize; 2];
    let mut scratch = [0usize; 4];
    pat.support_in_subset_into(&[4, 2, 7, 2], &mut sel, &mut scratch);
}

#[test]
#[should_panic(expected = "true count")]
fn mask_to_support_panics_when_out_too_small() {
    let mask = [true, false, true, true];
    let mut out = [0usize; 2];
    let _ = mask_to_support_into(&mask, &mut out);
}

#[test]
#[should_panic(expected = "strictly ascending")]
fn next_combination_panics_on_unsorted_indices() {
    let mut bad = [2usize, 1, 3];
    let _ = next_combination(&mut bad, 6);
}
