use core::num::{NonZeroU64, NonZeroU128};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;
use wchannel::binary::{BitChannel, BitLink, Bits, BitsMut, Bsc, ErasureUnit};
use wchannel::observation::{
    BiAwgn, Coherence, ComplexAwgn, FadingLaw, FlatFading, OrthogonalAwgn,
};
use wchannel::packet::{DeliveryParams, JitterDist, LossModel, PacketLink};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, FrameAddress, SamplerVersion, Seed};
use wchannel::symbol::SymbolChannel;
use wchannel::{Channel, ErasureHandling, InitialState};

fn ref_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn ref_derive(key: [u8; 32], stream: u64) -> [u8; 32] {
    let mut chacha = ChaCha12Rng::from_seed(key);
    chacha.set_stream(stream);
    let mut out = [0u8; 32];
    for chunk in out.chunks_exact_mut(4) {
        chunk.copy_from_slice(&chacha.next_u32().to_le_bytes());
    }
    out
}

fn ref_rng(seed: u64, link: u64, frame: Option<u64>, domain_id: u64) -> ChaCha12Rng {
    let mut sm = seed;
    let mut master = [0u8; 32];
    for chunk in master.chunks_exact_mut(8) {
        chunk.copy_from_slice(&ref_splitmix64(&mut sm).to_le_bytes());
    }
    let link_key = ref_derive(master, link);
    let mode_key = ref_derive(link_key, u64::from(frame.is_some()));
    let leaf_key = match frame {
        Some(f) => ref_derive(mode_key, f),
        None => mode_key,
    };
    let mut c = ChaCha12Rng::from_seed(leaf_key);
    c.set_stream(domain_id);
    c
}

#[test]
fn v1_seed_derivation_and_raw_words_match_reference() {
    let domains = [
        (Domain::BitInitial, 0),
        (Domain::BitTransition, 1),
        (Domain::BitFlip, 2),
        (Domain::BitErase, 3),
        (Domain::SymbolOutcome, 4),
        (Domain::SymbolReplacement, 5),
        (Domain::PatternSupport, 6),
        (Domain::PacketInitial, 7),
        (Domain::PacketTransition, 8),
        (Domain::PacketLoss, 9),
        (Domain::PacketDuplication, 10),
        (Domain::PacketDelay, 11),
        (Domain::Gaussian, 12),
        (Domain::Fading, 13),
        (Domain::CsiNoise, 14),
        (Domain::ErasureFill, 15),
        (Domain::Source, 16),
    ];
    let seed = Seed::new(0xDEAD_BEEF_CAFE_BABE);
    let stream_key = seed.stream(17);
    let frame_key = seed.frame(FrameAddress {
        link: 17,
        frame: 99,
    });
    assert_eq!(stream_key.at_frame(99), frame_key);

    for (dom, id) in domains {
        let mut r_stream = stream_key.rng_versioned(dom, SamplerVersion::V1);
        let mut ref_stream = ref_rng(0xDEAD_BEEF_CAFE_BABE, 17, None, id);
        for _ in 0..8 {
            assert_eq!(r_stream.next_u64(), ref_stream.next_u64());
        }

        let mut r_frame = frame_key.rng(dom);
        let mut ref_frame = ref_rng(0xDEAD_BEEF_CAFE_BABE, 17, Some(99), id);
        for _ in 0..8 {
            assert_eq!(r_frame.next_u64(), ref_frame.next_u64());
        }
    }
}

#[test]
fn uniform_and_bounded_integer_golden_contracts() {
    let key = Seed::new(0x1234_5678_9ABC_DEF0).stream(0);
    let mut r1 = key.rng(Domain::Gaussian);
    let mut raw = ref_rng(0x1234_5678_9ABC_DEF0, 0, None, 12);

    assert_eq!(
        r1.uniform_f64().to_bits(),
        ((raw.next_u64() >> 11) as f64 * 2.0_f64.powi(-53)).to_bits()
    );
    assert_eq!(
        r1.uniform_f32().to_bits(),
        ((raw.next_u32() >> 8) as f32 * 2.0_f32.powi(-24)).to_bits()
    );
    assert_eq!(
        r1.open_f64().to_bits(),
        (((raw.next_u64() >> 12) as f64 + 0.5) * 2.0_f64.powi(-52)).to_bits()
    );
    assert_eq!(
        r1.open_f32().to_bits(),
        (((raw.next_u32() >> 9) as f32 + 0.5) * 2.0_f32.powi(-23)).to_bits()
    );

    // Bound 1 draws zero words.
    let before = raw.clone();
    assert_eq!(r1.below_u64(NonZeroU64::new(1).unwrap()), 0);
    assert_eq!(r1.next_u64(), {
        let mut b = before;
        b.next_u64()
    });

    // below_u128 with n <= u64::MAX delegates identically to below_u64.
    let mut a = key.rng(Domain::SymbolReplacement);
    let mut b = key.rng(Domain::SymbolReplacement);
    assert_eq!(
        a.below_u128(NonZeroU128::new(0xFFFF_FFFF_FFFF_FFF5).unwrap()),
        u128::from(b.below_u64(NonZeroU64::new(0xFFFF_FFFF_FFFF_FFF5).unwrap()))
    );

    // below_u128 with large bound (including u128::MAX) draws lo then hi word.
    let large_n = NonZeroU128::new(u128::MAX).unwrap();
    let mut r_large = key.rng(Domain::PatternSupport);
    let mut raw_large = ref_rng(0x1234_5678_9ABC_DEF0, 0, None, 6);
    let expected = {
        let thresh = u128::MAX.wrapping_neg() % u128::MAX;
        loop {
            let lo = raw_large.next_u64();
            let hi = raw_large.next_u64();
            let x = (u128::from(hi) << 64) | u128::from(lo);
            if x >= thresh {
                break x % u128::MAX;
            }
        }
    };
    assert_eq!(r_large.below_u128(large_n), expected);
}

#[test]
fn bernoulli_exact_words_subnormal_and_invalid_prob_noop() {
    let key = Seed::new(777).stream(3);
    // Invalid probabilities must return Err without consuming RNG words.
    let mut r_err = key.rng(Domain::BitFlip);
    let mut r_clean = key.rng(Domain::BitFlip);
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1e-16,
        1.0 + 1e-15,
    ] {
        assert!(r_err.bernoulli(bad).is_err());
    }
    let expected_w0 = r_clean.next_u64();
    assert_eq!(r_err.next_u64(), expected_w0);

    // 0.0 / -0.0 / 1.0 draw zero words.
    let mut r_zero = key.rng(Domain::BitFlip);
    assert!(!r_zero.bernoulli(0.0).unwrap());
    assert!(!r_zero.bernoulli(-0.0).unwrap());
    assert!(r_zero.bernoulli(1.0).unwrap());
    assert_eq!(r_zero.next_u64(), expected_w0);

    // Reference check against 17-word probability decomposition for p = 2^-1074 and p = 1 - 2^-53.
    let tiny = f64::from_bits(1); // 2^-1074
    let mut r_tiny = key.rng(Domain::BitFlip);
    let mut raw = ref_rng(777, 3, None, 2);
    let got_tiny = r_tiny.bernoulli(tiny).unwrap();
    let w0 = raw.next_u64();
    assert!(!got_tiny || w0 == 0);
    // In normal random stream, w0 > 0 so tiny returns false in 1 word and both stay synchronized.
    assert!(!got_tiny);
    assert_eq!(r_tiny.next_u64(), raw.next_u64());

    let near_one = 1.0 - 2.0_f64.powi(-53);
    let mut r_near = key.rng(Domain::BitFlip);
    let mut raw2 = ref_rng(777, 3, None, 2);
    let got_near = r_near.bernoulli(near_one).unwrap();
    let rw = raw2.next_u64();
    let tw = 0xFFFF_FFFF_FFFF_F800_u64;
    if rw < tw {
        assert!(got_near);
    } else if rw > tw {
        assert!(!got_near);
    } else {
        assert!(!got_near); // terminal equality => false
    }
    assert_eq!(r_near.next_u64(), raw2.next_u64());
}

#[test]
fn sparse_dense_partition_and_layout_invariance() {
    for p in [0.0, 1.0, 0.01, 0.99, 1.0 - 2.0_f64.powi(-53), 0.25, 0.75] {
        let key = Seed::new(4242).stream(1);
        let input_unpacked: Vec<u8> = (0..1300).map(|i| ((i * 7 + 3) % 2) as u8).collect();

        // Pack into LSB and MSB with 4 padding bits set to 1 in the final byte (1300 % 8 = 4).
        let packed_len = 1300usize.div_ceil(8);
        let mut lsb_in = vec![0u8; packed_len];
        let mut msb_in = vec![0u8; packed_len];
        for (i, &b) in input_unpacked.iter().enumerate() {
            if b == 1 {
                lsb_in[i / 8] |= 1 << (i % 8);
                msb_in[i / 8] |= 0x80 >> (i % 8);
            }
        }
        lsb_in[packed_len - 1] |= 0xF0; // padding bits in LSB top nibble
        msb_in[packed_len - 1] |= 0x0F; // padding bits in MSB bottom nibble

        let mut bsc_u = Bsc::new(key, p).unwrap();
        let mut bsc_l = Bsc::new(key, p).unwrap();
        let mut bsc_m = Bsc::new(key, p).unwrap();

        let mut out_u = vec![0u8; 1300];
        let mut out_l = vec![0u8; packed_len];
        let mut out_m = vec![0u8; packed_len];

        let fu = bsc_u
            .apply_into(Bits::unpacked(&input_unpacked), &mut out_u)
            .unwrap();
        let fl = bsc_l
            .apply_into(Bits::lsb(&lsb_in, 1300), &mut out_l)
            .unwrap();
        let fm = bsc_m
            .apply_into(Bits::msb(&msb_in, 1300), &mut out_m)
            .unwrap();
        assert_eq!(fu, fl);
        assert_eq!(fu, fm);
        assert_eq!(out_l[packed_len - 1] & 0xF0, 0xF0);
        assert_eq!(out_m[packed_len - 1] & 0x0F, 0x0F);

        for i in 0..1300 {
            let bl = (out_l[i / 8] >> (i % 8)) & 1;
            let bm = (out_m[i / 8] >> (7 - (i % 8))) & 1;
            assert_eq!(out_u[i], bl, "p={p} bit {i} unpacked vs lsb");
            assert_eq!(out_u[i], bm, "p={p} bit {i} unpacked vs msb");
        }

        // Partition invariance: split at arbitrary boundaries, empty slices, dense 63/64/65,
        // and sparse B-1/B/B+1 / before-pending-hit.
        for splits in [
            &[0, 63, 1, 64, 65, 0, 200, 907][..],
            &[31, 32, 33, 500, 704][..],
        ] {
            let mut bsc_split = Bsc::new(key, p).unwrap();
            let mut split_out = vec![0u8; 1300];
            let mut pos = 0usize;
            let mut total_flips = 0usize;
            for &len in splits {
                total_flips += bsc_split
                    .apply_into(
                        Bits::unpacked(&input_unpacked[pos..pos + len]),
                        &mut split_out[pos..pos + len],
                    )
                    .unwrap();
                pos += len;
            }
            assert_eq!(pos, 1300);
            assert_eq!(total_flips, fu);
            assert_eq!(split_out, out_u, "partition invariance failed at p={p}");

            // Continuation after split must also match single-call continuation!
            let mut bsc_whole_cont = bsc_u.clone();
            let mut cont_whole = vec![0u8; 97];
            let mut cont_split = vec![0u8; 97];
            let next_in = vec![0u8; 97];
            assert_eq!(
                bsc_whole_cont
                    .apply_into(Bits::unpacked(&next_in), &mut cont_whole)
                    .unwrap(),
                bsc_split
                    .apply_into(Bits::unpacked(&next_in), &mut cont_split)
                    .unwrap()
            );
            assert_eq!(cont_whole, cont_split);
        }
    }

    // Explicit split right before and after a pending sparse hit (p = 0.01 => B = 32).
    let key = Seed::new(999).stream(0);
    let mut bsc_find = Bsc::new(key, 0.01).unwrap();
    let probe = vec![0u8; 512];
    let out_probe = bsc_find.apply(Bits::unpacked(&probe)).unwrap();
    let first_hit = out_probe.iter().position(|&b| b == 1).expect("has hit");
    assert!(first_hit > 0);
    for split_pt in [first_hit - 1, first_hit, first_hit + 1, 31, 32, 33] {
        let mut bsc_s = Bsc::new(key, 0.01).unwrap();
        let mut part = vec![0u8; 512];
        bsc_s
            .apply_into(Bits::unpacked(&probe[..split_pt]), &mut part[..split_pt])
            .unwrap();
        bsc_s.apply_into(Bits::unpacked(&[]), &mut []).unwrap();
        bsc_s
            .apply_into(Bits::unpacked(&probe[split_pt..]), &mut part[split_pt..])
            .unwrap();
        assert_eq!(part, out_probe);
    }
}

#[test]
fn gaussian_box_muller_f32_f64_spare_and_composed_replay() {
    let key = Seed::new(0xC0FFEE).frame(FrameAddress { link: 2, frame: 5 });
    let mut g1 = key.rng(Domain::Gaussian);
    let mut g2 = key.rng(Domain::Gaussian);
    let mut g3 = key.rng(Domain::Gaussian);

    let mut buf8 = [0.0_f64; 8];
    g1.fill_standard_normal_f64(&mut buf8);

    let mut a = [0.0_f64; 3];
    let mut b = [0.0_f64; 5];
    g2.fill_standard_normal_f64(&mut a);
    let cloned = g2.clone();
    g2.fill_standard_normal_f64(&mut b);
    assert_eq!([a[0], a[1], a[2], b[0], b[1], b[2], b[3], b[4]], buf8);

    let mut b_cloned = [0.0_f64; 5];
    let mut cloned = cloned;
    cloned.fill_standard_normal_f64(&mut b_cloned);
    assert_eq!(b_cloned, b);

    let mut buf8_f32 = [0.0_f32; 8];
    g3.fill_standard_normal_f32(&mut buf8_f32);
    for (x32, x64) in buf8_f32.iter().zip(&buf8) {
        assert_eq!(*x32, *x64 as f32);
    }

    // Same seed/params replay identically on composed Channel and standalone PacketLink/SymbolChannel/BitLink.
    let build_ch = || {
        Channel::builder(0xC0FFEE)
            .try_bit_memoryless(0.05, 0.02)
            .unwrap()
            .delivery(DeliveryParams {
                loss: LossModel::independent(0.1).unwrap(),
                base_delay: 3.0,
                jitter: 4.0,
                dist: JitterDist::Pareto { alpha: 2.2 },
                dup_prob: 0.2,
                ..Default::default()
            })
            .erasure(ErasureHandling::Flag)
            .collect_events(true)
            .build()
            .unwrap()
    };
    let payloads = vec![vec![0xAAu8; 16]; 12];
    assert_eq!(
        build_ch().transmit(&payloads).unwrap(),
        build_ch().transmit(&payloads).unwrap()
    );

    let mut p1 = PacketLink::new(key, DeliveryParams::default()).unwrap();
    let mut p2 = PacketLink::new(key, DeliveryParams::default()).unwrap();
    let mut c1 = [Default::default(); 2];
    let mut c2 = [Default::default(); 2];
    assert_eq!(
        p1.sample_into(1.0, &mut c1).unwrap(),
        p2.sample_into(1.0, &mut c2).unwrap()
    );
    assert_eq!(c1, c2);

    let mut s1 = SymbolChannel::mixed(key, 17, 0.1, 0.05).unwrap();
    let mut s2 = SymbolChannel::mixed(key, 17, 0.1, 0.05).unwrap();
    let syms: Vec<u16> = (0..17).collect();
    assert_eq!(s1.apply(&syms).unwrap(), s2.apply(&syms).unwrap());

    let bc = BitChannel::from_parts(
        vec![vec![0.9, 0.1], vec![0.4, 0.6]],
        vec![
            wchannel::binary::StateLaw::new(0.01, 0.0),
            wchannel::binary::StateLaw::new(0.3, 0.02),
        ],
    )
    .unwrap();
    let mut bl1 =
        BitLink::new(bc.clone(), key, InitialState::Stationary, ErasureUnit::Bit).unwrap();
    let mut bl2 = BitLink::new(bc, key, InitialState::Stationary, ErasureUnit::Bit).unwrap();
    let mut d1 = vec![0u8; 32];
    let mut d2 = vec![0u8; 32];
    let mut e1 = vec![false; 32];
    let mut e2 = vec![false; 32];
    assert_eq!(
        bl1.apply_in_place(BitsMut::unpacked(&mut d1), &mut e1)
            .unwrap(),
        bl2.apply_in_place(BitsMut::unpacked(&mut d2), &mut e2)
            .unwrap()
    );
    assert_eq!(d1, d2);
    assert_eq!(e1, e2);

    // Deterministic replay for ComplexAwgn, FlatFading (+ MMSE CSI), faded BiAwgn, and OrthogonalAwgn.
    let mut ca1 = ComplexAwgn::from_es_n0_db(key, 6.0).unwrap();
    let mut ca2 = ComplexAwgn::from_es_n0_db(key, 6.0).unwrap();
    let tx = [[1.0_f32, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
    let mut rca1 = [[0.0_f32; 2]; 4];
    let mut rca2 = [[0.0_f32; 2]; 4];
    ca1.apply_into(&tx, &mut rca1).unwrap();
    ca2.apply_into(&tx, &mut rca2).unwrap();
    assert_eq!(rca1, rca2);

    let blk = Coherence::Block {
        len: NonZeroU64::new(3).unwrap(),
    };
    let mut ff1 = FlatFading::new(key, FadingLaw::Rician { k_factor: 2.0 }, blk)
        .unwrap()
        .with_csi_error(0.05)
        .unwrap();
    let mut ff2 = FlatFading::new(key, FadingLaw::Rician { k_factor: 2.0 }, blk)
        .unwrap()
        .with_csi_error(0.05)
        .unwrap();
    let mut g1 = [[0.0_f32; 2]; 8];
    let mut g2 = [[0.0_f32; 2]; 8];
    let mut h1 = [[0.0_f32; 2]; 8];
    let mut h2 = [[0.0_f32; 2]; 8];
    ff1.fill_with_estimates_into(&mut g1, &mut h1);
    ff2.fill_with_estimates_into(&mut g2, &mut h2);
    assert_eq!(g1, g2);
    assert_eq!(h1, h2);

    let mut ba1 = BiAwgn::new(key, 0.5).unwrap();
    let mut ba2 = BiAwgn::new(key, 0.5).unwrap();
    let mut br1 = [0.0_f32; 4];
    let mut br2 = [0.0_f32; 4];
    ba1.apply_faded_into(
        Bits::unpacked(&[0, 1, 0, 1]),
        &[0.5, 1.2, 0.8, 1.5],
        &mut br1,
    )
    .unwrap();
    ba2.apply_faded_into(
        Bits::unpacked(&[0, 1, 0, 1]),
        &[0.5, 1.2, 0.8, 1.5],
        &mut br2,
    )
    .unwrap();
    assert_eq!(br1, br2);

    let mut oa1 = OrthogonalAwgn::new(key, 3, 0.4).unwrap();
    let mut oa2 = OrthogonalAwgn::new(key, 3, 0.4).unwrap();
    let mut or1 = [0.0_f32; 9];
    let mut or2 = [0.0_f32; 9];
    oa1.apply_into(&[0u8, 1, 2], &mut or1).unwrap();
    oa2.apply_into(&[0u8, 1, 2], &mut or2).unwrap();
    assert_eq!(or1, or2);
}

#[test]
fn fill_bytes_nested_prefix_sparse_and_fixed_weight_v1_identity() {
    let key = Seed::new(0xA55A_C33C_1357_2468).stream(4);

    // 1. SimRng::fill_bytes frozen LE next_u64 word contract (empty, 3, 8, 13 bytes) + continuation.
    for len in [0usize, 3, 8, 13, 16, 17] {
        let mut r_fill = key.rng(Domain::Source);
        let mut r_words = key.rng(Domain::Source);
        let mut buf = vec![0xAAu8; len];
        r_fill.fill_bytes(&mut buf);

        let mut expected = Vec::with_capacity(len);
        for _ in 0..len.div_ceil(8) {
            let bytes = r_words.next_u64().to_le_bytes();
            let take = (len - expected.len()).min(8);
            expected.extend_from_slice(&bytes[..take]);
        }
        assert_eq!(buf, expected, "fill_bytes mismatch at len={len}");
        assert_eq!(
            r_fill.next_u64(),
            r_words.next_u64(),
            "fill_bytes continuation mismatch at len={len}"
        );
    }

    // 2. Single-selection nested-prefix invariance on PatternSampler::support_into.
    let n = 64usize;
    let mut scratch = vec![0usize; n];
    let mut max_sel = vec![0usize; 20];
    PatternSampler::new(key).support_into(n, &mut max_sel, &mut scratch);
    for w in 0..=20 {
        let mut sub_sel = vec![0usize; w];
        PatternSampler::new(key).support_into(n, &mut sub_sel, &mut scratch);
        assert_eq!(
            sub_sel,
            max_sel[..w],
            "nested prefix violated at weight {w}"
        );
    }

    // 3. PatternSampler::error_erasure_support_into + SymbolChannel::substitute_at_in_place
    //    matches SymbolChannel::fixed_weight_in_place bit-for-bit across all (e, s) edge cases.
    let input_syms: Vec<u16> = (0..32).map(|i| (i * 7 + 3) % 257).collect();
    for &(e, s) in &[
        (0usize, 0usize),
        (32, 0),
        (0, 32),
        (5, 7),
        (12, 20),
        (1, 0),
        (0, 1),
    ] {
        let mut ch_direct = SymbolChannel::qsc(key, 257, 0.0).unwrap();
        let mut syms_direct = input_syms.clone();
        let mut er_direct = vec![false; 32];
        let mut scratch_a = vec![0usize; 32];
        let counts = ch_direct
            .fixed_weight_in_place(&mut syms_direct, e, s, &mut er_direct, &mut scratch_a)
            .unwrap();
        assert_eq!((counts.errors, counts.erasures), (e, s));

        let mut sampler = PatternSampler::new(key);
        let mut err_pos = vec![0usize; e];
        let mut era_pos = vec![0usize; s];
        let mut scratch_b = vec![0usize; 32];
        sampler.error_erasure_support_into(32, &mut err_pos, &mut era_pos, &mut scratch_b);

        let mut ch_split = SymbolChannel::qsc(key, 257, 0.0).unwrap();
        let mut syms_split = input_syms.clone();
        let sub_count = ch_split
            .substitute_at_in_place(&mut syms_split, &err_pos)
            .unwrap();
        assert_eq!(sub_count, e);
        let mut er_split = vec![false; 32];
        for &pos in &era_pos {
            er_split[pos] = true;
        }
        assert_eq!(
            syms_split, syms_direct,
            "symbol mismatch for (e={e}, s={s})"
        );
        assert_eq!(er_split, er_direct, "erasure mismatch for (e={e}, s={s})");

        // Verify replacement RNG continuation matches identically!
        let mut next_direct = [0u16; 4];
        let mut next_split = [0u16; 4];
        ch_direct
            .substitute_at_in_place(&mut next_direct, &[0, 1, 2, 3])
            .unwrap();
        ch_split
            .substitute_at_in_place(&mut next_split, &[0, 1, 2, 3])
            .unwrap();
        assert_eq!(
            next_direct, next_split,
            "replacement continuation mismatch for (e={e}, s={s})"
        );
    }

    // 4. PatternSampler::sparse_support_into matches frozen Floyd + Fisher-Yates reference word-for-word.
    let pop = 1u64 << 24;
    let weight = 12usize;
    let mut got_sparse = vec![0u64; weight];
    PatternSampler::new(key).sparse_support_into(pop, &mut got_sparse);

    let mut ref_rng = key.rng(Domain::PatternSupport);
    let mut exp_sparse = vec![0u64; weight];
    let start = pop - (weight as u64);
    for i in 0..weight {
        let m = start + (i as u64) + 1;
        let cand = ref_rng.below_u64(NonZeroU64::new(m).unwrap());
        exp_sparse[i] = if exp_sparse[..i].contains(&cand) {
            m - 1
        } else {
            cand
        };
    }
    for i in 0..weight - 1 {
        let j = i + ref_rng.below_u64(NonZeroU64::new((weight - i) as u64).unwrap()) as usize;
        exp_sparse.swap(i, j);
    }
    assert_eq!(got_sparse, exp_sparse);
}
