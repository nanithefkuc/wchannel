//! Bit-layer corruption: per-bit flip with the current state's law (MSB-first,
//! chain advanced once per bit), per-byte erasure with the byte-entry state's
//! law, plus cross-payload error/gap run tracking.

use crate::config::StateLaw;
use crate::output::Event;
use crate::state::MarkovChain;
use rand::Rng;
use rand_chacha::ChaCha12Rng;

pub(crate) struct Corruption {
    pub(crate) bytes: Vec<u8>,
    pub(crate) erased: Vec<bool>,
    pub(crate) bits_flipped: u64,
    pub(crate) bytes_erased: u64,
}

pub(crate) struct CorruptCtx<'a> {
    pub chain: &'a mut MarkovChain<ChaCha12Rng>,
    pub laws: &'a [StateLaw],
    pub flip_rng: &'a mut ChaCha12Rng,
    pub erase_rng: &'a mut ChaCha12Rng,
    pub payload_idx: usize,
    pub events: Option<&'a mut Vec<Event>>,
    pub runs: &'a mut RunTracker,
}

#[derive(Default)]
struct RunAcc {
    count: u64,
    total: u64,
    max: u64,
}

impl RunAcc {
    fn push(&mut self, len: u64) {
        self.count += 1;
        self.total += len;
        self.max = self.max.max(len);
    }
}

#[derive(Default)]
pub(crate) struct RunTracker {
    err_len: u64,
    gap_len: u64,
    err_acc: RunAcc,
    gap_acc: RunAcc,
    observed: bool,
}

impl RunTracker {
    pub(crate) fn observe(&mut self, bit_errored: bool) {
        self.observed = true;
        if bit_errored {
            if self.gap_len > 0 {
                self.gap_acc.push(self.gap_len);
                self.gap_len = 0;
            }
            self.err_len += 1;
        } else {
            if self.err_len > 0 {
                self.err_acc.push(self.err_len);
                self.err_len = 0;
            }
            self.gap_len += 1;
        }
    }

    pub(crate) fn finish(&mut self) {
        if self.err_len > 0 {
            self.err_acc.push(self.err_len);
            self.err_len = 0;
        }
    }

    pub(crate) fn snapshot(&self) -> (crate::output::RunStats, crate::output::RunStats) {
        (
            crate::output::RunStats::new(self.err_acc.count, self.err_acc.total, self.err_acc.max),
            crate::output::RunStats::new(self.gap_acc.count, self.gap_acc.total, self.gap_acc.max),
        )
    }

    pub(crate) fn saw_bits(&self) -> bool {
        self.observed
    }
}

pub(crate) fn corrupt(payload: &[u8], ctx: CorruptCtx<'_>) -> Corruption {
    let CorruptCtx {
        chain,
        laws,
        flip_rng,
        erase_rng,
        payload_idx,
        mut events,
        runs,
    } = ctx;
    let mut bytes = payload.to_vec();
    let mut erased = vec![false; bytes.len()];
    let mut bits_flipped = 0u64;
    let mut bytes_erased = 0u64;

    for (bi, b) in bytes.iter_mut().enumerate() {
        let byte_law = laws[chain.state()];
        let mut mask = 0x80u8;
        while mask != 0 {
            let flipped = flip_rng.random::<f64>() < laws[chain.state()].flip;
            if flipped {
                *b ^= mask;
                bits_flipped += 1;
                if let Some(evts) = events.as_deref_mut() {
                    evts.push(Event::BitFlip {
                        payload: payload_idx,
                        byte: bi,
                        bit: mask.leading_zeros() as u8,
                    });
                }
            }
            runs.observe(flipped);
            chain.advance();
            mask >>= 1;
        }
        if erase_rng.random::<f64>() < byte_law.erase {
            erased[bi] = true;
            bytes_erased += 1;
            if let Some(evts) = events.as_deref_mut() {
                evts.push(Event::ByteErased {
                    payload: payload_idx,
                    byte: bi,
                });
            }
        }
    }

    Corruption {
        bytes,
        erased,
        bits_flipped,
        bytes_erased,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha12Rng;

    fn run(payload: &[u8], law: StateLaw, seed: u64) -> (Corruption, Vec<Event>) {
        let mut events = Vec::new();
        let mut runs = RunTracker::default();
        let ctx = CorruptCtx {
            chain: &mut MarkovChain::new(
                vec![vec![1.0]],
                ChaCha12Rng::seed_from_u64(seed.wrapping_mul(7)),
            ),
            laws: &[law],
            flip_rng: &mut ChaCha12Rng::seed_from_u64(seed),
            erase_rng: &mut ChaCha12Rng::seed_from_u64(seed ^ 999),
            payload_idx: 3,
            events: Some(&mut events),
            runs: &mut runs,
        };
        let out = corrupt(payload, ctx);
        (out, events)
    }

    fn run_chain(
        payload: &[u8],
        transitions: Vec<Vec<f64>>,
        laws: &[StateLaw],
        seed: u64,
    ) -> Corruption {
        let mut runs = RunTracker::default();
        let ctx = CorruptCtx {
            chain: &mut MarkovChain::new(transitions, ChaCha12Rng::seed_from_u64(seed)),
            laws,
            flip_rng: &mut ChaCha12Rng::seed_from_u64(seed ^ 1),
            erase_rng: &mut ChaCha12Rng::seed_from_u64(seed ^ 2),
            payload_idx: 0,
            events: None,
            runs: &mut runs,
        };
        corrupt(payload, ctx)
    }

    #[test]
    fn clean_law_is_identity() {
        let data = vec![0b1010_0101u8; 7];
        let (out, events) = run(&data, StateLaw::new(0.0, 0.0), 1);
        assert_eq!(out.bytes, data);
        assert!(out.erased.iter().all(|e| !*e));
        assert_eq!(out.bits_flipped, 0);
        assert_eq!(out.bytes_erased, 0);
        assert!(events.is_empty());
    }

    #[test]
    fn full_flip_inverts_every_bit_msb_first() {
        let data = vec![0b0000_1111u8, 0xffu8];
        let (out, _) = run(&data, StateLaw::new(1.0, 0.0), 2);
        assert_eq!(out.bytes, vec![!data[0], !data[1]]);
        assert_eq!(out.bits_flipped, 16);
    }

    #[test]
    fn full_erase_masks_every_byte_but_keeps_content() {
        let data = vec![42u8; 5];
        let (out, events) = run(&data, StateLaw::new(0.0, 1.0), 3);
        assert_eq!(out.bytes.len(), 5);
        assert!(out.erased.iter().all(|e| *e));
        assert_eq!(out.bytes_erased, 5);
        assert_eq!(events.len(), 5);
        assert!(matches!(
            events[0],
            Event::ByteErased {
                payload: 3,
                byte: 0
            }
        ));
    }

    #[test]
    fn flip_events_reference_correct_positions() {
        let data = vec![0u8; 4];
        let (out, events) = run(&data, StateLaw::new(1.0, 0.0), 4);
        assert_eq!(events.len(), 32);
        assert_eq!(out.bits_flipped, 32);
        for (i, ev) in events.iter().enumerate() {
            match *ev {
                Event::BitFlip { payload, byte, bit } => {
                    assert_eq!(payload, 3);
                    assert_eq!(byte, i / 8);
                    assert_eq!(bit, (i % 8) as u8);
                }
                Event::ByteErased { .. }
                | Event::PayloadDuplicated { .. }
                | Event::PayloadDropped { .. } => {
                    panic!("unexpected event {ev:?}")
                }
            }
        }
    }

    #[test]
    fn empty_payload_produces_empty_corruption() {
        let (out, events) = run(&[], StateLaw::new(1.0, 1.0), 5);
        assert!(out.bytes.is_empty());
        assert!(out.erased.is_empty());
        assert!(events.is_empty());
    }

    #[test]
    fn chain_steps_per_bit_across_bytes() {
        let data = vec![0u8; 2];
        let out = run_chain(
            &data,
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            &[StateLaw::new(0.0, 0.0), StateLaw::new(1.0, 0.0)],
            6,
        );
        assert_eq!(out.bytes, vec![0b0101_0101, 0b0101_0101]);
        assert_eq!(out.bits_flipped, 8);
    }

    #[test]
    fn run_tracker_closes_runs() {
        let mut t = RunTracker::default();
        let seq = [false, false, true, true, false, true, false];
        for &b in &seq {
            t.observe(b);
        }
        t.finish();
        let (err, gap) = t.snapshot();
        assert_eq!(err.count, 2);
        assert_eq!(err.mean, Some(1.5));
        assert_eq!(err.max, 2);
        assert_eq!(gap.count, 2);
        assert_eq!(gap.mean, Some(1.5));
        assert_eq!(gap.max, 2);
    }

    #[test]
    fn run_tracker_leading_gap_counted_trailing_gap_censored() {
        let mut t = RunTracker::default();
        for _ in 0..4 {
            t.observe(false);
        }
        let (gap_before, _) = {
            let g = &t.gap_acc;
            (g.count, g.total)
        };
        assert_eq!(gap_before, 0);
        t.observe(true);
        t.finish();
        let (_, gap) = t.snapshot();
        assert_eq!(gap.count, 1);
        assert_eq!(gap.mean, Some(4.0));
    }
}
