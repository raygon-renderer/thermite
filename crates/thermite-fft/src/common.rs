//! Shared vocabulary: radix factors, and the cold error paths.

/// A radix a Stockham stage can be built from.
///
/// The planner factorizes a size into a schedule of these, largest first. Radix-4
/// is the workhorse (25% fewer multiplies than radix-2, better ILP, fewer memory
/// passes), with at most one radix-2 stage as the parity fixup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Radix {
    /// A radix-2 stage.
    Radix2,
    /// A radix-3 stage.
    Radix3,
    /// A radix-4 stage.
    Radix4,
    /// A radix-5 stage.
    Radix5,
    /// A radix-7 stage.
    Radix7,
    /// A radix-8 stage.
    Radix8,
    /// A prime from 11 to [`Radix::MAX_PRIME`], run by the generic `O(p^2)` codelet
    /// (`crate::algorithm::codelets::dft_prime`).
    Prime(u8),
}

impl Radix {
    /// The largest prime the planner runs as a stage of its own. Lengths with a larger
    /// prime factor go to Bluestein.
    pub const MAX_PRIME: usize = 31;

    /// The radix as a number.
    #[inline(always)]
    #[must_use]
    pub const fn get(self) -> usize {
        match self {
            Radix::Radix2 => 2,
            Radix::Radix3 => 3,
            Radix::Radix4 => 4,
            Radix::Radix5 => 5,
            Radix::Radix7 => 7,
            Radix::Radix8 => 8,
            Radix::Prime(p) => p as usize,
        }
    }

    /// How many twiddle factors one column of this stage consumes: `radix - 1`
    /// (the zeroth row is always untwiddled).
    #[inline(always)]
    #[must_use]
    pub const fn twiddles_per_column(self) -> usize {
        self.get() - 1
    }

    /// Table entries a stage of this radix holds after its twiddles: the `(p - 1) / 2`
    /// internal roots of a [`Radix::Prime`] stage, none otherwise.
    #[inline(always)]
    #[must_use]
    pub const fn stage_roots(self) -> usize {
        match self {
            Radix::Prime(p) => (p as usize - 1) / 2,
            _ => 0,
        }
    }

    /// Table entries a stage of this radix consumes over `columns` columns.
    #[inline(always)]
    #[must_use]
    pub const fn stage_table_len(self, columns: usize) -> usize {
        columns * self.twiddles_per_column() + self.stage_roots()
    }

    /// Whether this radix's codelet reads the odd-radix internal roots
    /// (`algorithm::codelets::OddRoots`).
    #[inline(always)]
    #[must_use]
    pub const fn is_odd(self) -> bool {
        matches!(self, Radix::Radix3 | Radix::Radix5 | Radix::Radix7)
    }
}

/// Validate the buffers handed to an execute call, and panic helpfully if they are wrong.
///
/// Returns `Err(())` rather than panicking so the caller can hand off to
/// [`fft_error`], which is `#[cold] #[inline(never)]`: it keeps the whole
/// formatting apparatus out of every monomorphized execute body. We have far more
/// monomorphizations to protect than a non-generic library does (backends x widths
/// x element types), so this is worth the awkwardness.
#[inline(always)]
pub(crate) fn validate(len: usize, buf_len: usize, scratch_len: usize, required_scratch: usize) -> Result<(), ()> {
    if buf_len < len || !buf_len.is_multiple_of(len) || scratch_len < required_scratch {
        return Err(());
    }

    Ok(())
}

/// The panic path for a failed [`validate`]. Never inlined, never on a hot path.
#[cold]
#[inline(never)]
pub(crate) fn fft_error(expected_len: usize, actual_len: usize, expected_scratch: usize, actual_scratch: usize) -> ! {
    assert!(
        actual_len >= expected_len,
        "FFT buffer is too small: the plan is for {expected_len} complex values, the buffer holds {actual_len}"
    );

    assert_eq!(
        actual_len % expected_len,
        0,
        "FFT buffer must be a whole number of transforms: the plan is for {expected_len} complex values, the buffer holds {actual_len}"
    );

    assert!(
        actual_scratch >= expected_scratch,
        "not enough scratch: the plan needs {expected_scratch} complex values, {actual_scratch} were provided"
    );

    unreachable!("validate() rejected buffers that every assert above accepts - the two have drifted apart")
}

/// Why a `try_execute*` call refused to run. The matching `execute*` panics with this
/// as its message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecuteError {
    /// A forward call on an inverse plan, or the reverse.
    Direction,
    /// The input holds `found` values where the plan takes `expected`.
    Input { expected: usize, found: usize },
    /// The output holds `found` values where the plan writes `expected`.
    Output { expected: usize, found: usize },
    /// The scratch holds `found` values and the plan needs at least `needed`.
    Scratch { needed: usize, found: usize },
    /// A batched buffer holds `found` values, which is not a whole, nonzero number of
    /// `unit`-value transforms (or not the same number as the other buffer).
    Count { unit: usize, found: usize },
    /// A lane-major buffer is laid out for `found_bins` bins at `found_lanes` lanes, and
    /// the plan on this machine takes `bins` at `lanes` (its `make_buffer`).
    Layout { bins: usize, lanes: usize, found_bins: usize, found_lanes: usize },
    /// The buffer called `name` holds `found` elements and the call needs at least `needed`.
    Buffer { name: &'static str, needed: usize, found: usize },
    /// The plan was built for `plan` lanes and the call runs at `found`.
    Lanes { plan: usize, found: usize },
    /// The plan cannot run this call at all, whatever the buffers.
    Unsupported,
}

impl core::fmt::Display for ExecuteError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::Direction => f.write_str("the plan runs the other direction"),
            Self::Input { expected, found } => write!(f, "input must hold {expected} values, it holds {found}"),
            Self::Output { expected, found } => write!(f, "output must hold {expected} values, it holds {found}"),
            Self::Scratch { needed, found } => {
                write!(f, "scratch must hold at least {needed} complex values, it holds {found}")
            }
            Self::Count { unit, found } => {
                write!(f, "buffer must hold a whole number of {unit}-value transforms, it holds {found}")
            }
            Self::Layout { bins, lanes, found_bins, found_lanes } => write!(
                f,
                "lane-major buffer must be laid out for {bins} bins at {lanes} lanes, it has {found_bins} bins at {found_lanes} lanes"
            ),
            Self::Buffer { name, needed, found } => {
                write!(f, "{name} must hold at least {needed} elements, it holds {found}")
            }
            Self::Lanes { plan, found } => write!(f, "the plan was built for {plan} lanes but is running on {found}"),
            Self::Unsupported => f.write_str("the plan cannot run this call"),
        }
    }
}

impl core::error::Error for ExecuteError {}

/// The panic path of an `execute*` whose `try_execute*` refused. Never inlined, so the
/// formatting stays out of every monomorphized execute body.
#[cold]
#[inline(never)]
pub(crate) fn execute_error(e: ExecuteError) -> ! {
    panic!("{e}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts_whole_multiples_and_enough_scratch() {
        // Exactly one transform, exactly enough scratch.
        assert!(validate(64, 64, 64, 64).is_ok());

        // A batch of four, and more scratch than asked for.
        assert!(validate(64, 256, 128, 64).is_ok());
    }

    #[test]
    fn validate_rejects_bad_buffers() {
        assert!(validate(64, 32, 64, 64).is_err(), "buffer too small");
        assert!(validate(64, 100, 64, 64).is_err(), "not a whole number of transforms");
        assert!(validate(64, 64, 32, 64).is_err(), "not enough scratch");
    }

    #[test]
    #[should_panic(expected = "FFT buffer is too small")]
    fn error_buffer_too_small() {
        fft_error(64, 32, 64, 64);
    }

    #[test]
    #[should_panic(expected = "whole number of transforms")]
    fn error_ragged_batch() {
        fft_error(64, 100, 64, 64);
    }

    #[test]
    #[should_panic(expected = "not enough scratch")]
    fn error_short_scratch() {
        fft_error(64, 64, 64, 32);
    }

    #[test]
    fn radix_arithmetic() {
        assert_eq!(Radix::Radix4.get(), 4);
        assert_eq!(Radix::Radix4.twiddles_per_column(), 3);
        assert_eq!(Radix::Radix2.twiddles_per_column(), 1);
    }
}
