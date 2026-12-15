//! Reproducible steady-state throughput benchmarks for `wchannel` 0.2.0.
//!
//! Run with `cargo bench --locked --bench throughput` (pass `--json` to emit
//! machine-readable per-round metrics for `benchmarks/sessions.json`).

use std::hint::black_box;
use std::time::{Duration, Instant};

use wchannel::Channel;
use wchannel::binary::{Bec, BitChannel, BitLink, Bits, BitsMut, Bsc, ErasureUnit, GETarget};
use wchannel::observation::{BiAwgn, RealAwgn};
use wchannel::packet::{
    CopyPlan, DeliveryParams, DeliveryQueue, DuplicationMode, JitterDist, LossModel,
    PacketGeParams, PacketLink,
};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, Seed};
use wchannel::symbol::SymbolChannel;

const ROUNDS: usize = 9;
const TARGET_ROUND_TIME: Duration = Duration::from_millis(40);
const MIN_ROUND_TIME: Duration = Duration::from_millis(15);
const GIB: f64 = 1_073_741_824.0;

struct BenchResult {
    name: &'static str,
    unit: &'static str,
    units_per_iter: u64,
    bytes_per_iter: Option<u64>,
    iters_per_round: u64,
    med_rate: f64,
    min_rate: f64,
    max_rate: f64,
    med_gib_s: Option<f64>,
    med_ns_op: f64,
    spread_pct: f64,
}

fn bench_unit(
    name: &'static str,
    units_per_iter: u64,
    unit: &'static str,
    bytes_per_iter: Option<u64>,
    mut f: impl FnMut() -> u64,
) -> BenchResult {
    let mut sum = 0u64;
    for _ in 0..8 {
        sum ^= f();
    }
    let mut iters: u64 = 1;
    let cal_elapsed = loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            sum ^= f();
        }
        let d = t0.elapsed();
        if d >= MIN_ROUND_TIME || iters >= (1u64 << 28) {
            break d;
        }
        iters *= 2;
    };
    let scaled = ((iters as f64)
        * (TARGET_ROUND_TIME.as_secs_f64() / cal_elapsed.as_secs_f64().max(1e-9)))
    .round()
    .max(1.0) as u64;
    let iters_per_round = scaled.max(1);

    let mut secs = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..iters_per_round {
            sum ^= f();
        }
        secs.push(t0.elapsed().as_secs_f64());
    }
    black_box(sum);

    let mut rates: Vec<f64> = secs
        .iter()
        .map(|&s| (iters_per_round as f64) * (units_per_iter as f64) / s)
        .collect();
    rates.sort_by(f64::total_cmp);
    secs.sort_by(f64::total_cmp);

    let med_sec = secs[ROUNDS / 2];
    let med_rate = rates[ROUNDS / 2];
    let min_rate = rates[0];
    let max_rate = rates[ROUNDS - 1];
    let med_ns_op = med_sec * 1e9 / (iters_per_round as f64);
    let med_gib_s = bytes_per_iter.map(|b| (iters_per_round as f64) * (b as f64) / med_sec / GIB);
    let spread_pct = 100.0 * (max_rate - min_rate) / med_rate;

    BenchResult {
        name,
        unit,
        units_per_iter,
        bytes_per_iter,
        iters_per_round,
        med_rate,
        min_rate,
        max_rate,
        med_gib_s,
        med_ns_op,
        spread_pct,
    }
}

fn format_rate(r: f64) -> String {
    if r >= 1e9 {
        format!("{:.3} G", r / 1e9)
    } else if r >= 1e6 {
        format!("{:.3} M", r / 1e6)
    } else if r >= 1e3 {
        format!("{:.2} k", r / 1e3)
    } else {
        format!("{r:.1}  ")
    }
}

fn format_ns(ns: f64) -> String {
    if ns >= 1e6 {
        format!("{:.3} ms", ns / 1e6)
    } else if ns >= 1e3 {
        format!("{:.2} us", ns / 1e3)
    } else {
        format!("{ns:.1} ns")
    }
}

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    let seed = Seed::new(0xDEC0_DE20_2600_0001);
    let mut results = Vec::new();

    // 1. Discrete binary channels (in-place / zero-alloc _into)
    let n_bytes_64k = 65_536usize;
    let n_bits_512k = (n_bytes_64k * 8) as u64;
    let mut buf_64k = vec![0xA5u8; n_bytes_64k];

    for (label, p) in [
        ("Bsc::apply_in_place (LSB 64 KiB, p=1e-4)", 1e-4_f64),
        ("Bsc::apply_in_place (LSB 64 KiB, p=1e-3)", 1e-3_f64),
        ("Bsc::apply_in_place (LSB 64 KiB, p=1e-2)", 1e-2_f64),
        ("Bsc::apply_in_place (LSB 64 KiB, p=0.10)", 0.10_f64),
        ("Bsc::apply_in_place (LSB 64 KiB, p=0.50)", 0.50_f64),
    ] {
        let mut bsc = Bsc::new(seed.stream(1), p).unwrap();
        results.push(bench_unit(
            label,
            n_bits_512k,
            "bits/s",
            Some(n_bytes_64k as u64),
            || {
                let bits = BitsMut::lsb(black_box(&mut buf_64k), n_bits_512k as usize);
                bsc.apply_in_place(bits).unwrap() as u64
            },
        ));
    }

    let mut unpacked_8k = vec![0u8; 8_192];
    let mut bsc_unp = Bsc::new(seed.stream(2), 0.10).unwrap();
    results.push(bench_unit(
        "Bsc::apply_in_place (Unpacked 8,192b, p=0.10)",
        8_192,
        "bits/s",
        None,
        || {
            bsc_unp
                .apply_in_place(BitsMut::unpacked(black_box(&mut unpacked_8k)))
                .unwrap() as u64
        },
    ));

    let mut erased_64k = vec![false; n_bits_512k as usize];
    for (label, e) in [
        ("Bec::mask_into (64 KiB bits, e=1e-3 sparse)", 1e-3_f64),
        ("Bec::mask_into (64 KiB bits, e=0.10 dense)", 0.10_f64),
    ] {
        let mut bec = Bec::new(seed.stream(3), e).unwrap();
        results.push(bench_unit(label, n_bits_512k, "bits/s", None, || {
            bec.mask_into(n_bits_512k as usize, black_box(&mut erased_64k)) as u64
        }));
    }

    let ge_channel = BitChannel::gilbert_elliott(
        wchannel::binary::GEParams::from_stats(GETarget::new(0.01, 4.0).ber_bad(0.9)).unwrap(),
    )
    .unwrap();
    let mut bit_link = BitLink::new(
        ge_channel,
        seed.stream(4),
        wchannel::InitialState::Stationary,
        ErasureUnit::Byte,
    )
    .unwrap();
    let mut buf_1k = vec![0x5Au8; 1_024];
    let mut er_1k = vec![false; 1_024];
    results.push(bench_unit(
        "BitLink GE Markov (MSB 8,192b, byte-erase)",
        8_192,
        "bits/s",
        Some(1_024),
        || {
            bit_link
                .apply_in_place(
                    BitsMut::msb(black_box(&mut buf_1k), 8_192),
                    black_box(&mut er_1k),
                )
                .unwrap()
                .flipped as u64
        },
    ));

    let mut pat = PatternSampler::new(seed.stream(5));
    let mut scratch_8k = vec![0usize; 8_192];
    results.push(bench_unit(
        "PatternSampler::flip_bits (8,192b, t=16)",
        8_192,
        "bits/s",
        None,
        || {
            pat.flip_bits_in_place(
                BitsMut::lsb(black_box(&mut buf_1k), 8_192),
                16,
                &mut scratch_8k,
            )
            .unwrap();
            u64::from(buf_1k[0])
        },
    ));

    // 2. Finite-alphabet symbol channels
    let mut syms_u8 = vec![0u8; 65_536];
    let mut sym_er_64k = vec![false; 65_536];
    let mut sc_u8 = SymbolChannel::qsc(seed.stream(6), 256, 0.05).unwrap();
    results.push(bench_unit(
        "SymbolChannel::qsc (u8, q=256, 65,536 syms, p=0.05)",
        65_536,
        "syms/s",
        Some(65_536),
        || {
            sc_u8
                .apply_in_place(black_box(&mut syms_u8), black_box(&mut sym_er_64k))
                .unwrap()
                .errors as u64
        },
    ));

    let mut syms_u16 = vec![0u16; 65_536];
    let mut sc_u16 = SymbolChannel::qsc(seed.stream(7), 65_536, 0.05).unwrap();
    results.push(bench_unit(
        "SymbolChannel::qsc (u16, q=65536, 65,536, p=0.05)",
        65_536,
        "syms/s",
        Some(131_072),
        || {
            sc_u16
                .apply_in_place(black_box(&mut syms_u16), black_box(&mut sym_er_64k))
                .unwrap()
                .errors as u64
        },
    ));

    let mut syms_u128 = vec![0u128; 4_096];
    let mut sym_er_4k = vec![false; 4_096];
    let mut sc_u128 = SymbolChannel::qsc(seed.stream(8), 1u128 << 100, 0.05).unwrap();
    results.push(bench_unit(
        "SymbolChannel::qsc (u128, q=2^100, 4,096, p=0.05)",
        4_096,
        "syms/s",
        Some(65_536),
        || {
            sc_u128
                .apply_in_place(black_box(&mut syms_u128), black_box(&mut sym_er_4k))
                .unwrap()
                .errors as u64
        },
    ));

    let mut rs_255 = vec![0u8; 255];
    let mut rs_er_255 = vec![false; 255];
    let mut rs_scratch = vec![0usize; 255];
    let mut sc_rs = SymbolChannel::qsc(seed.stream(9), 256, 0.05).unwrap();
    results.push(bench_unit(
        "SymbolChannel::fixed_weight (RS n=255, t=16)",
        255,
        "syms/s",
        None,
        || {
            sc_rs
                .fixed_weight_in_place(
                    black_box(&mut rs_255),
                    16,
                    0,
                    black_box(&mut rs_er_255),
                    &mut rs_scratch,
                )
                .unwrap()
                .errors as u64
        },
    ));

    // 3. Continuous soft channels & CRN reuse
    let bits_1k = vec![0xA5u8; 1_024];
    let mut rx_f32 = vec![0.0_f32; 8_192];
    let mut z_f32 = vec![0.0_f32; 8_192];
    seed.stream(10)
        .rng(Domain::Gaussian)
        .fill_standard_normal_f32(&mut z_f32);
    let mut biawgn = BiAwgn::from_eb_n0_db(seed.stream(11), 2.5, 0.5).unwrap();
    results.push(bench_unit(
        "BiAwgn::apply_into (f32 Box-Muller, 8,192b)",
        8_192,
        "samps/s",
        Some(32_768),
        || {
            biawgn
                .apply_into(
                    Bits::lsb(black_box(&bits_1k), 8_192),
                    black_box(&mut rx_f32),
                )
                .unwrap();
            u64::from(rx_f32[0].to_bits())
        },
    ));
    results.push(bench_unit(
        "BiAwgn::with_noise_into (CRN reuse, 8,192b)",
        8_192,
        "samps/s",
        Some(32_768),
        || {
            biawgn
                .with_noise_into(
                    Bits::lsb(black_box(&bits_1k), 8_192),
                    black_box(&z_f32),
                    black_box(&mut rx_f32),
                )
                .unwrap();
            u64::from(rx_f32[0].to_bits())
        },
    ));

    let x_f64 = vec![1.0_f64; 4_096];
    let mut rx_f64 = vec![0.0_f64; 4_096];
    let mut z_f64 = vec![0.0_f64; 4_096];
    seed.stream(12)
        .rng(Domain::Gaussian)
        .fill_standard_normal_f64(&mut z_f64);
    let mut real_awgn = RealAwgn::new(seed.stream(13), 0.75).unwrap();
    results.push(bench_unit(
        "RealAwgn::apply_into (f64 Box-Muller, 4,096d)",
        4_096,
        "samps/s",
        Some(32_768),
        || {
            real_awgn
                .apply_into(black_box(&x_f64), black_box(&mut rx_f64))
                .unwrap();
            rx_f64[0].to_bits()
        },
    ));
    results.push(bench_unit(
        "RealAwgn::with_noise_into (CRN reuse, 4,096d)",
        4_096,
        "samps/s",
        Some(32_768),
        || {
            real_awgn
                .with_noise_into(black_box(&x_f64), black_box(&z_f64), black_box(&mut rx_f64))
                .unwrap();
            rx_f64[0].to_bits()
        },
    ));

    // 4. Packet links, causal queue, and composed channel
    let mut pkt = PacketLink::new(
        seed.stream(14),
        DeliveryParams {
            loss: LossModel::gilbert_elliott(PacketGeParams {
                pi_bad: 0.1,
                mean_bad_len: 4.0,
                loss_good: 0.01,
                loss_bad: 0.4,
            })
            .unwrap(),
            base_delay: 10.0,
            jitter: 2.0,
            dist: JitterDist::Uniform,
            dup_prob: 0.0,
            dup_max_extra: 0,
            duplication: DuplicationMode::NetworkCopy,
            initial: wchannel::InitialState::Stationary,
        },
    )
    .unwrap();
    let mut plans = [CopyPlan::default(); 1];
    let mut send_t = 0.0_f64;
    results.push(bench_unit(
        "PacketLink::sample_into (GE + uniform jitter)",
        1,
        "pkts/s",
        None,
        || {
            send_t += 1.0;
            u64::from(
                pkt.sample_into(send_t, black_box(&mut plans))
                    .unwrap()
                    .copies,
            )
        },
    ));

    results.push(bench_unit(
        "DeliveryQueue (1,000-pkt batch submit+release)",
        1_000,
        "pkts/s",
        None,
        || {
            let mut dq = DeliveryQueue::with_capacity(
                seed.stream(15),
                DeliveryParams {
                    loss: LossModel::independent(0.05).unwrap(),
                    base_delay: 5.0,
                    jitter: 2.0,
                    dist: JitterDist::Uniform,
                    dup_prob: 0.0,
                    dup_max_extra: 0,
                    ..Default::default()
                },
                1_000,
            )
            .unwrap();
            for i in 0..1_000usize {
                dq.submit(i, i as f64).unwrap();
            }
            let mut count = 0u64;
            dq.release_through(1_010.0, |_| count += 1).unwrap();
            count
        },
    ));

    let payloads: Vec<Vec<u8>> = (0..256).map(|i| vec![i as u8; 1_024]).collect();
    let mut ch = Channel::builder(99)
        .try_bit_memoryless(1e-3, 0.0)
        .unwrap()
        .delivery(DeliveryParams {
            loss: LossModel::independent(0.05).unwrap(),
            base_delay: 5.0,
            jitter: 1.0,
            dist: JitterDist::Uniform,
            dup_prob: 0.0,
            dup_max_extra: 0,
            ..Default::default()
        })
        .collect_events(false)
        .build()
        .unwrap();
    results.push(bench_unit(
        "Channel::transmit (256 x 1 KiB, p=1e-3, no events)",
        (256 * 1_024 * 8) as u64,
        "bits/s",
        Some(256 * 1_024),
        || {
            ch.transmit(black_box(&payloads))
                .unwrap()
                .stats()
                .bits_flipped
        },
    ));

    if emit_json {
        println!("[");
        for (i, r) in results.iter().enumerate() {
            let comma = if i + 1 == results.len() { "" } else { "," };
            let gib_json = match r.med_gib_s {
                Some(v) => format!("{v:.6}"),
                None => "null".to_string(),
            };
            let bytes_json = match r.bytes_per_iter {
                Some(b) => b.to_string(),
                None => "null".to_string(),
            };
            println!(
                "  {{\"name\":{:?},\"unit\":{:?},\"units_per_iter\":{},\"bytes_per_iter\":{},\"iters_per_round\":{},\"median_rate\":{:.6},\"min_rate\":{:.6},\"max_rate\":{:.6},\"median_gib_s\":{},\"median_ns_op\":{:.3},\"spread_pct\":{:.3}}}{comma}",
                r.name,
                r.unit,
                r.units_per_iter,
                bytes_json,
                r.iters_per_round,
                r.med_rate,
                r.min_rate,
                r.max_rate,
                gib_json,
                r.med_ns_op,
                r.spread_pct,
            );
        }
        println!("]");
        return;
    }

    for r in &results {
        let extra = match r.med_gib_s {
            Some(g) => format!(" | {g:7.3} GiB/s"),
            None => String::new(),
        };
        println!(
            "{:<50} | {:>12} {:<8} | {:<11}{extra} | spread {:4.1}% [{}..{}]",
            r.name,
            format_rate(r.med_rate),
            r.unit,
            format_ns(r.med_ns_op),
            r.spread_pct,
            format_rate(r.min_rate),
            format_rate(r.max_rate),
        );
    }
}
