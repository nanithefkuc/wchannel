//! Steady-state allocation proofs (`A4`) using a sequential thread-local
//! `GlobalAlloc` shim (`Counting`).

use core::num::{NonZeroU64, NonZeroU128};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use wchannel::InitialState;
use wchannel::binary::{Bec, BitChannel, BitLink, Bits, BitsMut, Bsc, ErasureUnit, GEParams};
use wchannel::observation::{BiAwgn, RealAwgn, add_scaled_noise_into, bpsk_with_noise_into};
use wchannel::packet::{CopyPlan, DeliveryParams, LossModel, PacketLink};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, Seed};
use wchannel::symbol::{GroupEffect, GroupSelection, Groups, SymbolChannel};

thread_local! {
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn snapshot() -> (usize, usize, usize) {
    (
        ALLOC_CALLS.with(Cell::get),
        REALLOC_CALLS.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

struct Counting;

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: `alloc`, `alloc_zeroed`, `dealloc`, and `realloc` forward identical
//        layouts, pointers, and sizes directly to `std::alloc::System`.
// THUS: memory validity, alignment, and ownership behavior satisfy `GlobalAlloc`.
// THREAD SAFETY & UNWINDING
// SINCE: thread-local counters use `const`-initialized `Cell<usize>` accessed via
//        `try_with` and `wrapping_add` (never triggering lazy TLS allocation inside hooks),
//        and `std::alloc::System` is thread-safe and non-unwinding.
// THUS: hooks never re-enter allocation, race, or unwind across FFI/allocator boundaries.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
        // SAFETY: `layout` satisfies `GlobalAlloc::alloc` caller preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
        // SAFETY: `layout` satisfies `GlobalAlloc::alloc_zeroed` caller preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated from `System` with `layout` per `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = REALLOC_CALLS.try_with(|r| r.set(r.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
        // SAFETY: `ptr`, `layout`, and `new_size` satisfy `GlobalAlloc::realloc` preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn assert_zero_alloc(label: &str, f: impl FnOnce()) {
    let before = snapshot();
    f();
    let after = snapshot();
    assert_eq!(
        after, before,
        "{label}: unexpected heap activity (allocs, reallocs, bytes): before={before:?}, after={after:?}"
    );
}

#[test]
fn steady_state_reusable_paths_allocate_zero_bytes() {
    let key = Seed::new(0xA4_5EED).stream(0);

    // Pre-construct all channels and caller buffers before measuring.
    let mut bsc_clean = Bsc::new(key, 0.0).unwrap();
    let mut bsc_sparse = Bsc::new(key, 0.005).unwrap();
    let mut bsc_dense = Bsc::new(key, 0.25).unwrap();
    let mut bec = Bec::new(key, 0.1).unwrap();

    let n_bits = 650usize;
    let packed_len = n_bits.div_ceil(8);
    let in_unpacked = vec![0u8; n_bits];
    let in_packed = vec![0xAAu8; packed_len];
    let mut out_unpacked = vec![0u8; n_bits];
    let mut out_packed = vec![0u8; packed_len];
    let mut opt_bits = vec![None; n_bits];
    let mut bit_erased = vec![false; n_bits];
    let mut byte_erased = vec![false; packed_len];

    let ge_model = BitChannel::gilbert_elliott(GEParams {
        p_g2b: 0.02,
        p_b2g: 0.1,
        ber_good: 0.001,
        ber_bad: 0.4,
        erase_good: 0.0,
        erase_bad: 0.05,
    })
    .unwrap();
    let mem_model = BitChannel::memoryless(0.05, 0.02).unwrap();
    let mut ge_link =
        BitLink::new(ge_model, key, InitialState::Stationary, ErasureUnit::Bit).unwrap();
    let mut mem_link = BitLink::new(mem_model, key, InitialState::Zero, ErasureUnit::Byte).unwrap();

    let mut pat = PatternSampler::new(key);
    let mut pat_sel = vec![0usize; 32];
    let mut pat_scratch = vec![0usize; n_bits];

    let mut sym_u8 = SymbolChannel::mixed(key, 256, 0.05, 0.05).unwrap();
    let mut sym_u128 = SymbolChannel::mixed(key, u128::MAX, 0.05, 0.05).unwrap();
    let in_u8 = vec![17u8; 64];
    let mut out_u8 = vec![0u8; 64];
    let mut sym_er = vec![false; 64];
    let mut sym_scratch = vec![0usize; 64];
    let mut out_u128 = vec![42u128; 64];

    let mut pkt = PacketLink::new(
        key,
        DeliveryParams {
            loss: LossModel::from_stationary_loss(0.1, 0.5).unwrap(),
            dup_prob: 0.1,
            dup_max_extra: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let mut plans = [CopyPlan::default(); 5];

    let mut rng = key.rng(Domain::Gaussian);
    let mut z32 = vec![0.0_f32; 129]; // odd length tests spare handling
    let mut z64 = vec![0.0_f64; 129];
    let mut rx32 = vec![0.0_f32; n_bits];
    let z32_bits = vec![0.0_f32; n_bits];
    let in64 = vec![1.0_f64; 129];
    let mut rx64 = vec![0.0_f64; 129];
    let mut bi_awgn = BiAwgn::from_eb_n0_db(key, 2.0, 0.5).unwrap();
    let mut real_awgn = RealAwgn::new(key, 0.3).unwrap();

    assert_zero_alloc("SimRng primitives", || {
        black_box(rng.bernoulli(0.125).unwrap());
        black_box(rng.below_u64(NonZeroU64::new(13).unwrap()));
        black_box(rng.below_u128(NonZeroU128::new(u128::MAX).unwrap()));
        rng.fill_standard_normal_f32(&mut z32);
        rng.fill_standard_normal_f64(&mut z64);
    });
    assert_zero_alloc("BSC clean/sparse/dense", || {
        bsc_clean
            .apply_into(Bits::lsb(&in_packed, n_bits), &mut out_packed)
            .unwrap();
        bsc_sparse
            .apply_in_place(BitsMut::unpacked(&mut out_unpacked))
            .unwrap();
        bsc_dense
            .apply_into(Bits::msb(&in_packed, n_bits), &mut out_packed)
            .unwrap();
    });
    assert_zero_alloc("BEC apply_into & mask_into", || {
        bec.apply_into(Bits::unpacked(&in_unpacked), &mut opt_bits)
            .unwrap();
        bec.mask_into(n_bits, &mut bit_erased);
    });
    assert_zero_alloc("BitLink Markov & memoryless", || {
        ge_link
            .apply_into(
                Bits::lsb(&in_packed, n_bits),
                &mut out_packed,
                &mut bit_erased,
            )
            .unwrap();
        mem_link
            .apply_in_place(BitsMut::msb(&mut out_packed, n_bits), &mut byte_erased)
            .unwrap();
    });
    assert_zero_alloc("PatternSampler", || {
        pat.support_into(n_bits, &mut pat_sel, &mut pat_scratch);
        pat.flip_bits_in_place(BitsMut::lsb(&mut out_packed, n_bits), 16, &mut pat_scratch)
            .unwrap();
        pat.erase_bits_into(
            Bits::unpacked(&in_unpacked),
            16,
            &mut opt_bits,
            &mut pat_scratch,
        )
        .unwrap();
    });
    assert_zero_alloc("SymbolChannel mixed, fixed_weight, grouped", || {
        sym_u8.apply_into(&in_u8, &mut out_u8, &mut sym_er).unwrap();
        sym_u8
            .fixed_weight_in_place(&mut out_u8, 5, 4, &mut sym_er, &mut sym_scratch)
            .unwrap();
        sym_u8
            .grouped_in_place(
                &mut out_u8,
                Groups::Columns { rows: 8, cols: 8 },
                GroupSelection::Uniform { count: 2 },
                GroupEffect::SubstituteAll,
                &mut sym_er,
                &mut sym_scratch,
            )
            .unwrap();
        sym_u128.apply_in_place(&mut out_u128, &mut sym_er).unwrap();
    });
    assert_zero_alloc("PacketLink sample_into", || {
        black_box(pkt.sample_into(12.5, &mut plans).unwrap());
    });
    assert_zero_alloc("Observation BiAwgn / RealAwgn / deterministic", || {
        bi_awgn
            .apply_into(Bits::unpacked(&in_unpacked), &mut rx32)
            .unwrap();
        bi_awgn
            .with_noise_into(Bits::unpacked(&in_unpacked), &z32_bits, &mut rx32)
            .unwrap();
        bpsk_with_noise_into(Bits::unpacked(&in_unpacked), &z32_bits, 0.5, &mut rx32).unwrap();
        real_awgn.apply_into(&in64, &mut rx64).unwrap();
        real_awgn.apply_in_place(&mut rx64).unwrap();
        real_awgn.with_noise_into(&in64, &z64, &mut rx64).unwrap();
        add_scaled_noise_into(&in64, &z64, 0.25, &mut rx64).unwrap();
    });
}
