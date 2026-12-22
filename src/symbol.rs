//! Unsigned finite-alphabet symbol channels (QSC, QEC, mixed, fixed-weight, and grouped bursts).
//!
//! Operates purely on unsigned index widths (`u8` through `u128`) without field
//! coupling, validating `q - 1 <= T::MAX_INDEX` and every symbol `< q` before
//! touching outputs or advancing RNG streams.

use core::num::NonZeroU128;

use crate::error::{ChannelError, ConfigError, check_len};
use crate::pattern::{partial_fisher_yates, validate_distinct_coords};
use crate::rng::{Domain, SimRng, StreamKey};
use crate::sampler::{CategoricalOutcome, CategoricalPair};

mod private {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for u128 {}
}

/// Sealed unsigned integer symbol storage supporting alphabet indices up to `u128::MAX`.
pub trait Symbol: private::Sealed + Copy + Eq {
    /// Storage bit width (`8`, `16`, `32`, `64`, or `128`).
    const BITS: u32;
    /// Maximum representable zero-based index (`2^BITS - 1`).
    const MAX_INDEX: u128;

    /// Widen to `u128`.
    fn to_index(self) -> u128;
    /// Narrow from a validated index `<= Self::MAX_INDEX`.
    fn from_index(index: u128) -> Self;
}

impl Symbol for u8 {
    const BITS: u32 = u8::BITS;
    const MAX_INDEX: u128 = u8::MAX as u128;
    #[inline]
    fn to_index(self) -> u128 {
        u128::from(self)
    }
    #[inline]
    fn from_index(index: u128) -> Self {
        index as Self
    }
}

impl Symbol for u16 {
    const BITS: u32 = u16::BITS;
    const MAX_INDEX: u128 = u16::MAX as u128;
    #[inline]
    fn to_index(self) -> u128 {
        u128::from(self)
    }
    #[inline]
    fn from_index(index: u128) -> Self {
        index as Self
    }
}

impl Symbol for u32 {
    const BITS: u32 = u32::BITS;
    const MAX_INDEX: u128 = u32::MAX as u128;
    #[inline]
    fn to_index(self) -> u128 {
        u128::from(self)
    }
    #[inline]
    fn from_index(index: u128) -> Self {
        index as Self
    }
}

impl Symbol for u64 {
    const BITS: u32 = u64::BITS;
    const MAX_INDEX: u128 = u64::MAX as u128;
    #[inline]
    fn to_index(self) -> u128 {
        u128::from(self)
    }
    #[inline]
    fn from_index(index: u128) -> Self {
        index as Self
    }
}

impl Symbol for u128 {
    const BITS: u32 = u128::BITS;
    const MAX_INDEX: u128 = u128::MAX;
    #[inline]
    fn to_index(self) -> u128 {
        self
    }
    #[inline]
    fn from_index(index: u128) -> Self {
        index
    }
}

/// Summary counts returned by [`SymbolChannel`] methods.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SymbolCounts {
    /// Symbols substituted to a distinct alternative in `0..q`.
    pub errors: usize,
    /// Symbols flagged erased.
    pub erasures: usize,
}

/// Coordinate grouping layout for [`SymbolChannel::grouped_in_place`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Groups {
    /// Partition into consecutive blocks of `width` symbols.
    Contiguous {
        /// Group size (`>= 1`, must divide `symbols.len()`).
        width: usize,
    },
    /// Partition a row-major `rows x cols` matrix into columns (`row * cols + col`).
    Columns {
        /// Matrix rows (`>= 1`).
        rows: usize,
        /// Matrix columns (`>= 1`; each column is one group of `rows` elements).
        cols: usize,
    },
}

/// How groups are selected for [`SymbolChannel::grouped_in_place`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupSelection {
    /// Select `count` distinct groups uniformly without replacement.
    Uniform {
        /// Number of selected groups (`<= group_count`).
        count: usize,
    },
    /// Select `count` consecutive groups uniformly without wraparound.
    Burst {
        /// Burst length in groups (`<= group_count`).
        count: usize,
    },
}

/// Effect applied to every coordinate inside each selected group.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupEffect {
    /// Independently substitute every coordinate in ascending logical index order.
    SubstituteAll,
    /// Flag every coordinate in the selected groups as erased.
    EraseAll,
}

/// Policy controlling what value is written into erased symbol coordinates by
/// [`SymbolChannel::fill_erased_in_place`] and [`SymbolChannel::fill_erased_at_in_place`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErasedFill<T> {
    /// Leave erased coordinates holding their underlying symbol value (matches default behavior).
    Keep,
    /// Overwrite every erased coordinate with a fixed valid alphabet symbol `< q`.
    Fixed(T),
    /// Overwrite every erased coordinate with a uniformly chosen distinct valid symbol `!= current`,
    /// drawn from `Domain::ErasureFill` without perturbing `Domain::SymbolReplacement`.
    Distinct,
}

/// Stateless-per-symbol finite-alphabet substitution and erasure channel.
///
/// Uses independent RNG domains for outcome decisions (`Domain::SymbolOutcome`),
/// alternative replacements (`Domain::SymbolReplacement`), exact support
/// sampling (`Domain::PatternSupport`), and randomized erased-slot filling
/// (`Domain::ErasureFill`).
#[derive(Clone, Debug)]
pub struct SymbolChannel {
    q: u128,
    cat: CategoricalPair,
    outcome_rng: SimRng,
    replace_rng: SimRng,
    support_rng: SimRng,
    erased_fill_rng: SimRng,
}

impl SymbolChannel {
    /// Construct a q-ary symmetric channel (`error` probability of substituting to
    /// any distinct symbol uniformly among the `q - 1` alternatives, zero erasures).
    pub fn qsc(key: StreamKey, q: u128, error: f64) -> Result<Self, ConfigError> {
        Self::mixed(key, q, error, 0.0)
    }

    /// Construct a q-ary erasure channel (`erasure` probability, zero substitutions).
    pub fn qec(key: StreamKey, q: u128, erasure: f64) -> Result<Self, ConfigError> {
        Self::mixed(key, q, 0.0, erasure)
    }

    /// Construct a combined q-ary erasure + substitution channel with mutually
    /// exclusive `erasure` and `error` outcomes (`error + erasure <= 1`).
    pub fn mixed(key: StreamKey, q: u128, error: f64, erasure: f64) -> Result<Self, ConfigError> {
        if q < 2 {
            return Err(ConfigError::InvalidAlphabet { q });
        }
        let cat = CategoricalPair::new(error, erasure)?;
        Ok(Self {
            q,
            cat,
            outcome_rng: key.rng(Domain::SymbolOutcome),
            replace_rng: key.rng(Domain::SymbolReplacement),
            support_rng: key.rng(Domain::PatternSupport),
            erased_fill_rng: key.rng(Domain::ErasureFill),
        })
    }

    /// Configured alphabet size `q`.
    #[must_use]
    pub const fn alphabet_size(&self) -> u128 {
        self.q
    }

    /// Corrupt `symbols` in place and overwrite every slot of `erased`.
    ///
    /// Erased coordinates keep their input symbol value while receiving
    /// `erased[i] = true`; non-erased coordinates receive `erased[i] = false`.
    ///
    /// # Panics
    /// Panics if `symbols.len() != erased.len()`.
    #[track_caller]
    pub fn apply_in_place<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        erased: &mut [bool],
    ) -> Result<SymbolCounts, ChannelError> {
        check_len(
            "SymbolChannel::apply_in_place",
            "erased",
            erased.len(),
            symbols.len(),
        );
        validate_symbols(symbols, self.q)?;
        Ok(self.apply_validated(symbols, erased))
    }

    /// Copy `input` to `output`, corrupt, and overwrite every slot of `erased`.
    ///
    /// # Panics
    /// Panics if `output.len() != input.len()` or `erased.len() != input.len()`.
    #[track_caller]
    pub fn apply_into<T: Symbol>(
        &mut self,
        input: &[T],
        output: &mut [T],
        erased: &mut [bool],
    ) -> Result<SymbolCounts, ChannelError> {
        check_len(
            "SymbolChannel::apply_into",
            "output",
            output.len(),
            input.len(),
        );
        check_len(
            "SymbolChannel::apply_into",
            "erased",
            erased.len(),
            input.len(),
        );
        validate_symbols(input, self.q)?;
        output.copy_from_slice(input);
        Ok(self.apply_validated(output, erased))
    }

    /// Convenience allocating wrapper returning `None` for erased symbols and `Some(val)` otherwise.
    pub fn apply<T: Symbol>(&mut self, input: &[T]) -> Result<Vec<Option<T>>, ChannelError> {
        validate_symbols(input, self.q)?;
        let mut out_syms = input.to_vec();
        let mut erased = vec![false; input.len()];
        self.apply_validated(&mut out_syms, &mut erased);
        Ok(out_syms
            .into_iter()
            .zip(erased)
            .map(|(s, e)| if e { None } else { Some(s) })
            .collect())
    }

    /// Corrupt exactly `errors` symbols and erase exactly `erasures` disjoint symbols in place.
    ///
    /// Overwrites every slot of `erased`. Short-circuits support draws only when
    /// `errors == 0 && erasures == 0`, `(errors == n && erasures == 0)` (still
    /// drawing replacements when `q > 2`), or `(errors == 0 && erasures == n)`.
    ///
    /// # Panics
    /// Panics if `erased.len() != symbols.len()`, `errors > symbols.len()`,
    /// `erasures > symbols.len() - errors`, or `scratch.len() < symbols.len()`.
    #[track_caller]
    pub fn fixed_weight_in_place<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        errors: usize,
        erasures: usize,
        erased: &mut [bool],
        scratch: &mut [usize],
    ) -> Result<SymbolCounts, ChannelError> {
        let n = symbols.len();
        check_len(
            "SymbolChannel::fixed_weight_in_place",
            "erased",
            erased.len(),
            n,
        );
        assert!(
            errors <= n && erasures <= n - errors,
            "SymbolChannel::fixed_weight_in_place: errors ({errors}) + erasures ({erasures}) > len ({n})"
        );
        assert!(
            scratch.len() >= n,
            "SymbolChannel::fixed_weight_in_place: scratch.len() = {} < len = {n}",
            scratch.len()
        );
        validate_symbols(symbols, self.q)?;

        erased.fill(false);
        let total = errors + erasures;
        if total == 0 {
            return Ok(SymbolCounts::default());
        }

        if errors == n {
            let alt_bound = NonZeroU128::new(self.q - 1).expect("q >= 2");
            for slot in symbols.iter_mut() {
                *slot = substitute_symbol(*slot, self.q, alt_bound, &mut self.replace_rng);
            }
            return Ok(SymbolCounts {
                errors,
                erasures: 0,
            });
        }
        if erasures == n {
            erased.fill(true);
            return Ok(SymbolCounts {
                errors: 0,
                erasures,
            });
        }

        partial_fisher_yates(&mut self.support_rng, n, total, scratch);
        // Apply substitutions in Fisher-Yates selection order (`scratch[..errors]`).
        self.substitute_at_unchecked(symbols, &scratch[..errors]);
        for &pos in &scratch[errors..total] {
            erased[pos] = true;
        }
        Ok(SymbolCounts { errors, erasures })
    }

    /// Substitute each coordinate listed in `positions` in caller order using `Domain::SymbolReplacement`.
    ///
    /// Pre-validates all symbols `< q` and distinct in-range `positions` before mutating or
    /// drawing randomness. Calling `PatternSampler::error_erasure_support_into` followed by
    /// `substitute_at_in_place` reproduces [`fixed_weight_in_place`](Self::fixed_weight_in_place)
    /// bit-for-bit. Running `substitute_at_in_place` on an all-zero buffer yields uniform
    /// nonzero alphabet indices in `1..q` suitable for consumer finite-field addition.
    ///
    /// # Panics
    /// Panics if any coordinate in `positions` is `>= symbols.len()` or repeated.
    #[track_caller]
    pub fn substitute_at_in_place<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        positions: &[usize],
    ) -> Result<usize, ChannelError> {
        validate_distinct_coords(
            "SymbolChannel::substitute_at_in_place",
            positions,
            symbols.len(),
        );
        validate_symbols(symbols, self.q)?;
        self.substitute_at_unchecked(symbols, positions);
        Ok(positions.len())
    }

    /// Write caller-supplied replacement `values` into `symbols` at `positions` in caller order.
    ///
    /// Pre-validates all existing symbols and replacement `values` against `q` and verifies
    /// `positions` are distinct and in-range before mutating. Returns the number of coordinates
    /// whose value actually changed.
    ///
    /// # Panics
    /// Panics if `positions.len() != values.len()`, or if any coordinate in `positions` is
    /// `>= symbols.len()` or repeated.
    #[track_caller]
    pub fn set_at_in_place<T: Symbol>(
        &self,
        symbols: &mut [T],
        positions: &[usize],
        values: &[T],
    ) -> Result<usize, ChannelError> {
        check_len(
            "SymbolChannel::set_at_in_place",
            "values",
            values.len(),
            positions.len(),
        );
        validate_distinct_coords("SymbolChannel::set_at_in_place", positions, symbols.len());
        validate_symbols(symbols, self.q)?;
        validate_symbols(values, self.q)?;
        let mut changed = 0usize;
        for (&pos, &val) in positions.iter().zip(values.iter()) {
            if symbols[pos] != val {
                symbols[pos] = val;
                changed += 1;
            }
        }
        Ok(changed)
    }

    /// Apply [`ErasedFill`] policy to every coordinate marked `true` in `erased`, in ascending order.
    ///
    /// Returns the number of erased coordinates whose underlying symbol value changed (hidden
    /// erased-slot mutations, kept distinct from decoder-visible [`SymbolCounts::errors`]).
    /// Pre-validates `symbols` and `ErasedFill::Fixed(v)` against `q` before mutating or advancing
    /// `Domain::ErasureFill`.
    ///
    /// # Panics
    /// Panics if `erased.len() != symbols.len()`.
    #[track_caller]
    pub fn fill_erased_in_place<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        erased: &[bool],
        policy: ErasedFill<T>,
    ) -> Result<usize, ChannelError> {
        check_len(
            "SymbolChannel::fill_erased_in_place",
            "erased",
            erased.len(),
            symbols.len(),
        );
        validate_symbols(symbols, self.q)?;
        if let ErasedFill::Fixed(val) = policy {
            validate_symbols(&[val], self.q)?;
        }
        let mut changed = 0usize;
        match policy {
            ErasedFill::Keep => {}
            ErasedFill::Fixed(val) => {
                for (slot, &flag) in symbols.iter_mut().zip(erased.iter()) {
                    if flag && *slot != val {
                        *slot = val;
                        changed += 1;
                    }
                }
            }
            ErasedFill::Distinct => {
                let alt_bound = NonZeroU128::new(self.q - 1).expect("q >= 2");
                for (slot, &flag) in symbols.iter_mut().zip(erased.iter()) {
                    if flag {
                        *slot =
                            substitute_symbol(*slot, self.q, alt_bound, &mut self.erased_fill_rng);
                        changed += 1;
                    }
                }
            }
        }
        Ok(changed)
    }

    /// Apply [`ErasedFill`] policy to every coordinate listed in `positions`, in caller order.
    ///
    /// Returns the number of erased coordinates whose underlying symbol value changed.
    /// Pre-validates `symbols`, `ErasedFill::Fixed(v)`, and distinct in-range `positions`
    /// before mutating or advancing `Domain::ErasureFill`.
    ///
    /// # Panics
    /// Panics if any coordinate in `positions` is `>= symbols.len()` or repeated.
    #[track_caller]
    pub fn fill_erased_at_in_place<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        positions: &[usize],
        policy: ErasedFill<T>,
    ) -> Result<usize, ChannelError> {
        validate_distinct_coords(
            "SymbolChannel::fill_erased_at_in_place",
            positions,
            symbols.len(),
        );
        validate_symbols(symbols, self.q)?;
        if let ErasedFill::Fixed(val) = policy {
            validate_symbols(&[val], self.q)?;
        }
        let mut changed = 0usize;
        match policy {
            ErasedFill::Keep => {}
            ErasedFill::Fixed(val) => {
                for &pos in positions {
                    if symbols[pos] != val {
                        symbols[pos] = val;
                        changed += 1;
                    }
                }
            }
            ErasedFill::Distinct => {
                let alt_bound = NonZeroU128::new(self.q - 1).expect("q >= 2");
                for &pos in positions {
                    symbols[pos] = substitute_symbol(
                        symbols[pos],
                        self.q,
                        alt_bound,
                        &mut self.erased_fill_rng,
                    );
                    changed += 1;
                }
            }
        }
        Ok(changed)
    }

    fn substitute_at_unchecked<T: Symbol>(&mut self, symbols: &mut [T], positions: &[usize]) {
        let alt_bound = NonZeroU128::new(self.q - 1).expect("q >= 2");
        for &pos in positions {
            symbols[pos] =
                substitute_symbol(symbols[pos], self.q, alt_bound, &mut self.replace_rng);
        }
    }

    /// Corrupt or erase whole groups (contiguous blocks or row-major columns) in place.
    ///
    /// Overwrites every slot of `erased`. For `SubstituteAll`, applies substitutions
    /// in strictly ascending logical coordinate order (`0..symbols.len()`).
    ///
    /// # Panics
    /// Panics on mismatched `erased`, invalid group dimensions, `count > group_count`,
    /// or `scratch.len() < group_count`.
    #[track_caller]
    pub fn grouped_in_place<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        groups: Groups,
        selection: GroupSelection,
        effect: GroupEffect,
        erased: &mut [bool],
        scratch: &mut [usize],
    ) -> Result<SymbolCounts, ChannelError> {
        let n = symbols.len();
        check_len("SymbolChannel::grouped_in_place", "erased", erased.len(), n);
        let group_count = match groups {
            Groups::Contiguous { width } => {
                assert!(width > 0, "Groups::Contiguous width must be > 0");
                assert_eq!(
                    n % width,
                    0,
                    "Groups::Contiguous width {width} must divide len {n}"
                );
                n / width
            }
            Groups::Columns { rows, cols } => {
                assert!(
                    rows > 0 && cols > 0,
                    "Groups::Columns dimensions must be > 0"
                );
                assert_eq!(
                    rows.checked_mul(cols),
                    Some(n),
                    "Groups::Columns {rows}x{cols} != len {n}"
                );
                cols
            }
        };
        let count = match selection {
            GroupSelection::Uniform { count } | GroupSelection::Burst { count } => count,
        };
        assert!(
            count <= group_count,
            "SymbolChannel::grouped_in_place: selected count {count} > group_count {group_count}"
        );
        assert!(
            scratch.len() >= group_count,
            "SymbolChannel::grouped_in_place: scratch.len() = {} < group_count = {group_count}",
            scratch.len()
        );
        validate_symbols(symbols, self.q)?;

        erased.fill(false);
        if count == 0 || n == 0 {
            return Ok(SymbolCounts::default());
        }

        // Skip touching `scratch` on full-group selection and contiguous burst ranges.
        let mut selected_errors = 0usize;
        let mut selected_erasures = 0usize;

        let (burst_start, use_uniform_table) = match selection {
            GroupSelection::Uniform { .. } if count == group_count => (Some(0usize), false),
            GroupSelection::Burst { .. } if count == group_count => (Some(0usize), false),
            GroupSelection::Burst { .. } => {
                let choices = group_count - count + 1;
                let bound = core::num::NonZeroU64::new(choices as u64).expect("choices >= 1");
                let start = self.support_rng.below_u64(bound) as usize;
                (Some(start), false)
            }
            GroupSelection::Uniform { .. } => {
                partial_fisher_yates(&mut self.support_rng, group_count, count, scratch);
                // Sort the selected prefix in place for zero-allocation O(log count) lookup.
                scratch[..count].sort_unstable();
                (None, true)
            }
        };

        let is_selected = |g: usize| -> bool {
            if let Some(start) = burst_start {
                g >= start && g < start + count
            } else if use_uniform_table {
                scratch[..count].binary_search(&g).is_ok()
            } else {
                false
            }
        };

        let alt_bound = NonZeroU128::new(self.q - 1).expect("q >= 2");
        for (coord, slot) in symbols.iter_mut().enumerate() {
            let group_id = match groups {
                Groups::Contiguous { width } => coord / width,
                Groups::Columns { cols, .. } => coord % cols,
            };
            if is_selected(group_id) {
                match effect {
                    GroupEffect::SubstituteAll => {
                        *slot = substitute_symbol(*slot, self.q, alt_bound, &mut self.replace_rng);
                        selected_errors += 1;
                    }
                    GroupEffect::EraseAll => {
                        erased[coord] = true;
                        selected_erasures += 1;
                    }
                }
            }
        }

        Ok(SymbolCounts {
            errors: selected_errors,
            erasures: selected_erasures,
        })
    }

    fn apply_validated<T: Symbol>(
        &mut self,
        symbols: &mut [T],
        erased: &mut [bool],
    ) -> SymbolCounts {
        let alt_bound = NonZeroU128::new(self.q - 1).expect("q >= 2");
        let mut errors = 0usize;
        let mut erasures = 0usize;
        for (slot, flag) in symbols.iter_mut().zip(erased.iter_mut()) {
            match self.cat.sample(&mut self.outcome_rng) {
                CategoricalOutcome::Erased => {
                    *flag = true;
                    erasures += 1;
                }
                CategoricalOutcome::Substituted => {
                    *flag = false;
                    *slot = substitute_symbol(*slot, self.q, alt_bound, &mut self.replace_rng);
                    errors += 1;
                }
                CategoricalOutcome::Unchanged => {
                    *flag = false;
                }
            }
        }
        SymbolCounts { errors, erasures }
    }
}

fn validate_symbols<T: Symbol>(symbols: &[T], q: u128) -> Result<(), ChannelError> {
    if q - 1 > T::MAX_INDEX {
        return Err(ChannelError::AlphabetDoesNotFit {
            q,
            storage_bits: T::BITS,
        });
    }
    for (index, &s) in symbols.iter().enumerate() {
        let v = s.to_index();
        if v >= q {
            return Err(ChannelError::InvalidSymbol { index, value: v, q });
        }
    }
    Ok(())
}

#[inline]
fn substitute_symbol<T: Symbol>(
    original: T,
    q: u128,
    alt_bound: NonZeroU128,
    rng: &mut SimRng,
) -> T {
    let x = original.to_index();
    let r = if q == 2 { 0 } else { rng.below_u128(alt_bound) };
    let replacement = if r < x { r } else { r + 1 };
    T::from_index(replacement)
}
