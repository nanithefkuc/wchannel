use wchannel::{BitChannel, Channel, DeliveryParams, GEParams, JitterDist};

#[test]
fn end_to_end_bursty_channel_pipeline() {
    let payloads: Vec<Vec<u8>> = (0..1000u32)
        .map(|i| i.to_le_bytes().to_vec().repeat(16))
        .collect();

    let mut chan = Channel::builder(0xC0FFEE)
        .bit_channel(
            BitChannel::gilbert_elliott(GEParams {
                p_g2b: 0.01,
                p_b2g: 0.1,
                ber_good: 0.0001,
                ber_bad: 0.05,
                erase_good: 0.0,
                erase_bad: 0.001,
            })
            .unwrap(),
        )
        .delivery(DeliveryParams {
            base_delay: 5.0,
            jitter: 8.0,
            dist: JitterDist::Normal,
            drop_prob: 0.02,
            dup_prob: 0.05,
            ..Default::default()
        })
        .build()
        .unwrap();

    let out = chan.transmit(&payloads);
    let stats = out.stats();

    assert_eq!(stats.inputs, 1000);
    assert_eq!(
        stats.inputs,
        stats.delivered + stats.dropped - stats.duplicates
    );
    assert!(stats.delivered > 1000);
    assert_eq!(
        out.delivered().len() as u64 - stats.inputs as u64 + stats.dropped as u64,
        stats.duplicates as u64
    );
    assert_eq!(stats.bits_transmitted % 128, 0);

    for d in out.delivered() {
        assert_eq!(d.bytes.len(), d.erased.len());
        assert_eq!(d.bytes.len(), 64);
        assert!(d.arrival >= d.orig_index as f64);
        assert!(d.delay >= 0.0);
    }

    let flips: usize = out
        .events()
        .iter()
        .filter(|e| matches!(e, wchannel::Event::BitFlip { .. }))
        .count();
    assert_eq!(flips as u64, stats.bits_flipped);
    assert!(stats.bits_flipped > 0);

    let deterministic = {
        let mut c = Channel::builder(0xC0FFEE)
            .bit_channel(
                BitChannel::gilbert_elliott(GEParams {
                    p_g2b: 0.01,
                    p_b2g: 0.1,
                    ber_good: 0.0001,
                    ber_bad: 0.05,
                    erase_bad: 0.001,
                    ..GEParams::default()
                })
                .unwrap(),
            )
            .delivery(DeliveryParams {
                base_delay: 5.0,
                jitter: 8.0,
                dist: JitterDist::Normal,
                drop_prob: 0.02,
                dup_prob: 0.05,
                ..Default::default()
            })
            .build()
            .unwrap();
        c.transmit(&payloads)
    };
    assert_eq!(out, deterministic);
}

#[test]
fn golden_vector_pins_determinism_across_versions() {
    // Exact-output pin: guards against silent RNG/dependency drift
    // (rand, ChaCha, `random::<f64>` mapping). Regenerate deliberately only.
    let mut chan = Channel::builder(0xC0FFEE)
        .try_bit_memoryless(0.01, 0.0)
        .unwrap()
        .build()
        .unwrap();
    let payloads: Vec<Vec<u8>> = vec![vec![0xAAu8; 8]; 16];
    let out = chan.transmit(&payloads);
    let st = out.stats();
    assert_eq!(st.bits_flipped, 11);
    assert_eq!(st.bits_transmitted, 1024);
    let first: Vec<u8> = out.delivered()[0].bytes.clone();
    assert_eq!(first, vec![0xAA; 8]);
    let flips: Vec<(usize, usize, u8)> = out
        .events()
        .iter()
        .filter_map(|e| match *e {
            wchannel::Event::BitFlip { payload, byte, bit } => Some((payload, byte, bit)),
            _ => None,
        })
        .collect();
    assert_eq!(flips.len(), 11);
    assert_eq!(flips[0], (1, 0, 3));
    assert_eq!(flips[10], (15, 5, 2));
}

#[test]
fn readme_example_compiles_and_runs() -> Result<(), wchannel::ConfigError> {
    use wchannel::{Channel, DeliveryParams, JitterDist};
    let payloads: Vec<Vec<u8>> = vec![vec![0xAAu8; 64]; 100];
    let mut ch = Channel::builder(0xC0FFEE)
        .try_gilbert_elliott_from_stats(wchannel::GETarget::new(0.01, 1.8).ber_bad(0.9))?
        .delivery(DeliveryParams {
            base_delay: 5.0,
            jitter: 8.0,
            dist: JitterDist::Normal,
            drop_prob: 0.02,
            dup_prob: 0.05,
            ..Default::default()
        })
        .build()?;
    let out = ch.transmit(&payloads);
    assert!(out.stats().empirical_ber.is_some());
    Ok(())
}
