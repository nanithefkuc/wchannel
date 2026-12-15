use wchannel::binary::{Bits, BitsMut, Bsc};
use wchannel::observation::{BiAwgn, add_scaled_noise_into};
use wchannel::packet::{DeliveryParams, DeliveryQueue, DuplicationMode, LossModel, PacketGeParams};
use wchannel::rng::{Domain, FrameAddress, Seed};
use wchannel::symbol::{GroupEffect, GroupSelection, Groups, SymbolChannel};
use wchannel::{Channel, InitialState};

#[test]
fn mirror_bp_engine_and_ldpc_biawgn_lsb_unpacked() {
    let master = Seed::new(0x5769_4669);
    let eb_n0_db = 2.5;
    let rate = 0.5;
    let n_bits = 648usize;
    let unpacked_cw = vec![0u8; n_bits];
    let packed_cw = vec![0u8; n_bits / 8];

    // Frame-addressed CRN generates identical standardized noise across decoder variants / SNR sweeps.
    let key = master.frame(FrameAddress { link: 0, frame: 7 });
    let ch = BiAwgn::from_eb_n0_db(key, eb_n0_db, rate).unwrap();
    let mut z = vec![0.0_f32; n_bits];
    key.rng(Domain::Gaussian).fill_standard_normal_f32(&mut z);

    let mut rx_unpacked = vec![0.0_f32; n_bits];
    let mut rx_packed = vec![0.0_f32; n_bits];
    ch.with_noise_into(Bits::unpacked(&unpacked_cw), &z, &mut rx_unpacked)
        .unwrap();
    ch.with_noise_into(Bits::lsb(&packed_cw, n_bits), &z, &mut rx_packed)
        .unwrap();
    assert_eq!(rx_unpacked, rx_packed);
    assert!(ch.variance() > 0.0 && ch.variance().is_finite());

    // Non-byte-aligned codeword (n_bits = 100, 13 packed bytes with trailing 4 padding bits).
    let mut padded = vec![0u8; 13];
    padded[12] = 0xF0;
    let mut bsc = Bsc::new(key, 0.1).unwrap();
    bsc.apply_in_place(BitsMut::lsb(&mut padded, 100)).unwrap();
    assert_eq!(padded[12] & 0xF0, 0xF0);
}

#[test]
fn mirror_latticode_real_vector_crn_corpus() {
    let key = Seed::new(0xAB1A).frame(FrameAddress { link: 1, frame: 3 });
    let mut z = [0.0_f64; 8];
    key.rng(Domain::Gaussian).fill_standard_normal_f64(&mut z);
    let x = [0.5_f64, -0.5, 0.25, -0.25, 0.125, -0.125, 0.0, 0.75];
    let mut y_a = [0.0_f64; 8];
    let mut y_b = [0.0_f64; 8];

    // Same standardized noise corpus reused across multiple noise scales!
    add_scaled_noise_into(&x, &z, 0.25, &mut y_a).unwrap();
    add_scaled_noise_into(&x, &z, 0.30, &mut y_b).unwrap();
    for i in 0..8 {
        if z[i] != 0.0 {
            assert_ne!(y_a[i], y_b[i]);
            let recovered_z_a = (y_a[i] - x[i]) / 0.25;
            let recovered_z_b = (y_b[i] - x[i]) / 0.30;
            assert!((recovered_z_a - recovered_z_b).abs() < 1e-12);
        }
    }
}

#[test]
fn mirror_grs_codec_and_contort_wide_symbols() {
    let key = Seed::new(0x6F1D).stream(2);
    // Goldilocks prime field q = 2^64 - 2^32 + 1
    let q_gold = (1u128 << 64) - (1u128 << 32) + 1;
    let mut sc = SymbolChannel::mixed(key, q_gold, 0.1, 0.05).unwrap();
    let input = vec![0u64, 1, u64::MAX - (1u64 << 32)];
    let mut output = vec![0u64; 3];
    let mut erased = vec![true; 3];
    sc.apply_into(&input, &mut output, &mut erased).unwrap();
    for (&o, &e) in output.iter().zip(&erased) {
        if !e {
            assert!(u128::from(o) < q_gold);
        }
    }

    // Contort interleaved columns: 4 rows x 5 columns, erase 2 columns.
    let mut sc_col = SymbolChannel::qec(key, 256, 0.0).unwrap();
    let mut cw = vec![0u16; 20];
    let mut er = vec![false; 20];
    let mut scratch = vec![0usize; 5];
    let cnt = sc_col
        .grouped_in_place(
            &mut cw,
            Groups::Columns { rows: 4, cols: 5 },
            GroupSelection::Uniform { count: 2 },
            GroupEffect::EraseAll,
            &mut er,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(cnt.erasures, 8);
}

#[test]
fn mirror_mix_dpc_causal_harq_and_raptorq_immutable_duplicates() {
    let key = Seed::new(0x46_47).stream(0);
    let owd = 2.0;
    let rtt = 4.0;
    let mut queue: DeliveryQueue<(&'static str, u32)> = DeliveryQueue::new(
        key,
        DeliveryParams {
            loss: LossModel::gilbert_elliott(PacketGeParams {
                pi_bad: 0.1,
                mean_bad_len: 4.0,
                loss_good: 0.0,
                loss_bad: 0.5,
            })
            .unwrap(),
            initial: InitialState::Zero,
            base_delay: owd,
            dup_prob: 0.5,
            ..Default::default()
        },
    )
    .unwrap();

    // Pre-schedule sources at t = 0..10; reactive HARQ scheduled at send_time = t + rtt - owd
    // so it arrives at t + rtt!
    for t in 0..10u32 {
        queue.submit(("src", t), f64::from(t)).unwrap();
    }

    let mut delivered = Vec::new();
    for tick in 0..20 {
        let now = f64::from(tick);
        queue
            .release_through(now, |arr| {
                delivered.push((arr.seq, arr.copy_no, *arr.payload, arr.arrival));
            })
            .unwrap();
        if tick == 3 {
            // Schedule reactive HARQ arriving at now + rtt => send_time = now + rtt - owd.
            let send_t = now + rtt - owd;
            queue.submit(("harq", 99), send_t).unwrap();
        }
    }
    queue
        .drain_all(|arr| delivered.push((arr.seq, arr.copy_no, *arr.payload, arr.arrival)))
        .unwrap();
    assert!(delivered.iter().any(|(_, _, p, _)| p.0 == "src"));

    // RaptorQ / streaming-rs offline immutable network copies:
    let mut ch = Channel::builder(0xAC)
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.1).unwrap(),
            dup_prob: 1.0,
            dup_max_extra: 1,
            duplication: DuplicationMode::NetworkCopy,
            ..Default::default()
        })
        .build()
        .unwrap();
    let syms: Vec<Vec<u8>> = (0..10u8).map(|i| vec![i; 16]).collect();
    let out = ch.transmit(&syms).unwrap();
    for pair in out.delivered().chunks(2) {
        if pair.len() == 2 && pair[0].orig_index == pair[1].orig_index {
            assert_eq!(pair[0].bytes, pair[1].bytes);
        }
    }
}
