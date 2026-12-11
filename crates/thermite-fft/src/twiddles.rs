//! Twiddle-factor generation and table layout.
//!
//! Three rules, all of them critical:
//!
//! 1. **Generated at the element type's own precision**, via [`FftReal::twiddle`]:
//!    `f32` computes in `f64` and rounds once, and a `Compensated<f64>` plan computes
//!    in double-double. Twiddle error enters the transform multiplicatively, which makes
//!    it the biggest single line item in the accuracy budget.
//! 2. **The index is reduced modulo the modulus in integer arithmetic** before it
//!    ever becomes a float, so the angle handed to `sin_cos` is in `[0, 2 pi)`.
//!    Without this, Bluestein's `j^2` is garbage, though only above `N ~ 2^26`
//!    (see [`build_chirp`]).
//! 3. **Tables are scalar and laid out in consumption order**, one contiguous block
//!    per stage. Both entry points broadcast a scalar twiddle in every vertical
//!    stage. In `execute` the twiddle depends on `p` while the kernel vectorizes
//!    over `q`, and in `execute_batched` every lane is the same transform, so every lane
//!    wants the same twiddle. So the table is `[Complex<E>]` and the kernel splats
//!    it with `ComplexVector::from_parts`. The single path's prologue wants a
//!    lane-varying table, and has its own.
//!
//! Generation happens once per plan and is amortized over every execute, so it runs at
//! Thermite's `Precision` tier throughout ([`FftMathPolicy`]): accuracy is free here.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::math::ScalarMathWithPolicy;

use thermite_complex::Complex;

use crate::common::Radix;
use crate::policy::{DefaultFft, FftMathPolicy, FftPolicy, PlanGen};
use crate::{Direction, FftReal};

/// `e^{i * sign * 2 pi * index / modulus}` in `f64`, under [`DefaultFft`] (see [`compute_in`]).
#[inline]
#[must_use]
pub fn compute(index: usize, modulus: usize, dir: Direction) -> Complex<f64> {
    compute_in::<DefaultFft>(index, modulus, dir)
}

/// `e^{i * sign * 2 pi * index / modulus}` in `f64`, under [`FftMathPolicy<P>`].
///
/// `index` is reduced modulo `modulus` in integer arithmetic first (rule 2). This
/// is the `f64` primitive that [`FftReal::twiddle_p`] impls are built on. Call the
/// trait method rather than this, so composite element types get their own
/// precision.
#[inline]
#[must_use]
pub fn compute_in<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<f64> {
    debug_assert!(modulus > 0);

    // In half-turns, `sincos_pi(2k/n)`, not `sin_cos(2 pi k/n)`: the angle then carries no
    // rounded `pi`, is exact whenever `n` is a power of two, and the quarter turns come out
    // exactly `0` and `+-1` instead of `cos(RN(pi/2)) = 6e-17`.
    let t = dir.sign() * ((2 * (index % modulus)) as f64) / (modulus as f64);

    let (sin, cos) = ScalarMathWithPolicy::scalar_sincos_pi_p::<FftMathPolicy<P>>(t);

    Complex::new(cos, sin)
}

/// How many twiddle factors a Stockham schedule consumes, in total.
///
/// Each stage splits a sub-transform of length `n` into `radix` pieces and needs
/// `radix - 1` twiddles per column, over `n / radix` columns. Summed over the
/// schedule this is a geometric series, so a radix-4 pow2 plan lands at roughly
/// `N` complex values, worth stating in the plan's memory footprint.
#[must_use]
pub fn count(len: usize, schedule: &[Radix]) -> usize {
    let mut n = len;
    let mut total = 0;

    for &radix in schedule {
        debug_assert!(n.is_multiple_of(radix.get()), "schedule does not divide the length");

        let columns = n / radix.get();
        total += radix.stage_table_len(columns);

        n = columns;
    }

    total
}

/// Build the twiddle table for a Stockham schedule, in consumption order.
///
/// Stage `s` (splitting length `n` by `radix`) contributes a contiguous block of
/// `(n / radix) * (radix - 1)` values, ordered column-major within the stage:
///
/// ```text
/// [ w(1*0), w(2*0), ..., w((r-1)*0),   // column 0, rows 1..r
///   w(1*1), w(2*1), ..., w((r-1)*1),   // column 1
///   ... ]
/// ```
///
/// so the kernel's inner loop over columns reads straight through, and the stage
/// loop advances a sliding window past each stage's block.
///
/// # Panics
///
/// Panics if `schedule` is not a divisor chain of `len`.
#[must_use]
pub fn build_stockham<E: FftReal>(len: usize, schedule: &[Radix], dir: Direction) -> Box<[Complex<E>]> {
    build_stockham_with::<E>(len, schedule, dir, &PlanGen::default())
}

/// [`build_stockham`] with the twiddles generated under `g`'s policy.
pub(crate) fn build_stockham_with<E: FftReal>(
    len: usize,
    schedule: &[Radix],
    dir: Direction,
    g: &PlanGen<E>,
) -> Box<[Complex<E>]> {
    build_stockham_except::<E>(len, schedule, dir, 0, g)
}

/// [`build_stockham`] without the blocks of the stages whose bit is set in `skip` (those read
/// a [`TwoLevel`] table instead). Prime roots and the odd-radix tail are always kept.
fn build_stockham_except<E: FftReal>(
    len: usize,
    schedule: &[Radix],
    dir: Direction,
    skip: u64,
    g: &PlanGen<E>,
) -> Box<[Complex<E>]> {
    let mut table = Vec::with_capacity(table_len(len, schedule));

    let mut n = len;

    for (stage, &radix) in schedule.iter().enumerate() {
        assert!(
            n.is_multiple_of(radix.get()),
            "radix {} does not divide sub-length {n}",
            radix.get()
        );

        let columns = n / radix.get();

        // The modulus is the sub-transform length this stage is splitting, not the
        // total length: the whole point of Stockham is that each stage's twiddles
        // belong to its own sub-transform.
        if skip >> stage & 1 == 0 {
            for p in 0..columns {
                for k in 1..radix.get() {
                    table.push(g.twiddle(p * k, n, dir));
                }
            }
        }

        // A generic prime stage's internal roots follow its block: `(cos, +sin)` of
        // `2 pi k / p` for `k in 1..=(p-1)/2`.
        for k in 1..=radix.stage_roots() {
            table.push(g.twiddle(k, radix.get(), Direction::Inverse));
        }

        n = columns;
    }

    if schedule.iter().any(|r| r.is_odd()) {
        push_odd_roots::<E>(&mut table, g);
    }

    debug_assert!(skip != 0 || table.len() == table.capacity());

    table.into_boxed_slice()
}

/// How a plan stores its stage twiddles: an [`FftPolicy`] parameter
/// ([`FftPolicyParameters::twiddles`](crate::FftPolicyParameters::twiddles)). The two-level
/// executors are compiled only for policies that choose [`TwiddleStorage::Compact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwiddleStorage {
    /// One precomputed factor per use, about `N` complex values per plan. The fastest.
    #[default]
    Flat,
    /// The low-memory mode: every stage twiddle is a power of `w_N`, read as
    /// `w_N^j = coarse[j >> b] * fine[j & (2^b - 1)]` from tables of about `sqrt(N)` entries
    /// (coarse stored hi/lo, fine as `w - 1`). Costs about one complex multiply per twiddle.
    /// Accuracy matches `Flat` (for `f64`, with the `compensated` feature). Covers the
    /// radix-2/4/8 Stockham stages (batched plans, and the single path's interior) and the
    /// single path's planar prologue. Odd and prime stages, codelets, Bluestein/Rader inner
    /// plans and the six-step keep their flat tables.
    Compact,
}

/// Which stages a two-level plan routes through the [`TwoLevel`] tables. The experiment's
/// knob. [`TwiddleStorage::Compact`] is [`TwoLevelPolicy::All`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TwoLevelPolicy {
    /// Every radix-2/4/8 body stage.
    All,
    /// Stages whose flat block would exceed this many bytes.
    AboveBytes(usize),
    /// Stages entered at stride `s >= this`, where the batched kernel reuses each twiddle
    /// over `s` blocks.
    StrideAtLeast(usize),
}

/// The two-level twiddle tables: `w_N^j = c + (c_lo + c * fine[j & (2^bits - 1)])`,
/// `c = coarse[j >> bits]`, `c_lo = coarse_lo[j >> bits]`, the large `c` added last.
///
/// A stage splitting sub-length `n` reads `w_n^(p*k) = w_N^(p*k*N/n)`, so one pair of
/// tables serves every stage of the plan.
#[derive(Debug)]
pub struct TwoLevel<E> {
    /// Transform length `N`.
    pub len: usize,
    /// `log2` of the fine table's length.
    pub bits: u32,
    /// `w_N^(h << bits)` for `h in 0..ceil(N / 2^bits)`.
    pub coarse: Box<[Complex<E>]>,
    /// The rounding residuals of [`Self::coarse`] ([`FftReal::twiddle_hi_lo`]).
    pub coarse_lo: Box<[Complex<E>]>,
    /// `w_N^l - 1` for `l in 0..2^bits` ([`FftReal::twiddle_delta`]): readers form
    /// `c + c * d` rather than `c * (1 + d)`, keeping the fine factor's rounding relative to
    /// its small distance from 1.
    pub fine: Box<[Complex<E>]>,
    /// Bit `i` set: stage `i` reads these tables and has no block in the flat table.
    pub stages: u64,
}

impl<E> TwoLevel<E> {
    /// Complex values held, both tables.
    #[must_use]
    pub fn entries(&self) -> usize {
        self.coarse.len() + self.coarse_lo.len() + self.fine.len()
    }
}

/// Which stages of `schedule` `policy` routes through the two-level tables, as a bit mask.
/// Only radix-2/4/8 body stages (never the twiddle-free last stage) qualify.
#[must_use]
pub fn two_level_mask<E>(len: usize, schedule: &[Radix], policy: TwoLevelPolicy) -> u64 {
    let mut mask = 0u64;
    let (mut n, mut s) = (len, 1usize);

    for (stage, &radix) in schedule.iter().enumerate() {
        let r = radix.get();
        let body = stage + 1 < schedule.len() && stage < 64;

        if body && matches!(radix, Radix::Radix2 | Radix::Radix4 | Radix::Radix8) {
            let take = match policy {
                TwoLevelPolicy::All => true,
                TwoLevelPolicy::AboveBytes(b) => (n - n / r) * size_of::<Complex<E>>() > b,
                TwoLevelPolicy::StrideAtLeast(t) => s >= t,
            };
            if take {
                mask |= 1 << stage;
            }
        }

        n /= r;
        s *= r;
    }

    mask
}

/// Build a Stockham plan's tables under `policy`: the flat table holding only the stages the
/// policy leaves flat (plus every root), and the two-level tables, if any stage uses them.
#[must_use]
pub fn build_two_level<E: FftReal>(
    len: usize,
    schedule: &[Radix],
    dir: Direction,
    policy: TwoLevelPolicy,
) -> (Box<[Complex<E>]>, Option<TwoLevel<E>>) {
    build_two_level_with::<E>(len, schedule, dir, policy, &PlanGen::default())
}

/// [`build_two_level`] with the twiddles generated under `g`'s policy.
pub(crate) fn build_two_level_with<E: FftReal>(
    len: usize,
    schedule: &[Radix],
    dir: Direction,
    policy: TwoLevelPolicy,
    g: &PlanGen<E>,
) -> (Box<[Complex<E>]>, Option<TwoLevel<E>>) {
    let stages = two_level_mask::<E>(len, schedule, policy);

    if stages == 0 {
        return (build_stockham_with::<E>(len, schedule, dir, g), None);
    }

    let flat = build_stockham_except::<E>(len, schedule, dir, stages, g);

    (flat, Some(TwoLevel::new_with(len, dir, stages, g)))
}

impl<E: FftReal> TwoLevel<E> {
    /// The tables for `w_N^j`, `j in 0..len`, serving the stages in `stages`.
    #[must_use]
    pub fn new(len: usize, dir: Direction, stages: u64) -> Self {
        Self::new_with(len, dir, stages, &PlanGen::default())
    }

    /// [`Self::new`] with the twiddles generated under `g`'s policy.
    pub(crate) fn new_with(len: usize, dir: Direction, stages: u64, g: &PlanGen<E>) -> Self {
        // Balanced split: `bits = ceil(log2(N) / 2)`.
        let log2 = usize::BITS - len.saturating_sub(1).leading_zeros();
        let bits = log2.div_ceil(2);

        let fine = (0..1usize << bits).map(|l| g.twiddle_delta(l, len, dir)).collect();
        let (coarse, coarse_lo): (Vec<_>, Vec<_>) = (0..len.div_ceil(1 << bits))
            .map(|h| g.twiddle_hi_lo(h << bits, len, dir))
            .unzip();

        Self {
            len,
            bits,
            coarse: coarse.into_boxed_slice(),
            coarse_lo: coarse_lo.into_boxed_slice(),
            fine,
            stages,
        }
    }
}

/// Append the odd-radix codelets' internal roots: `(cos, +sin)` of `2 pi k / p` for
/// `(p, k)` = (3,1), (5,1), (5,2), (7,1), (7,2), (7,3), at the element's own precision.
///
/// They live at the table's **tail**, so every suffix window the stage driver slides
/// through still ends with them.
fn push_odd_roots<E: FftReal>(table: &mut Vec<Complex<E>>, g: &PlanGen<E>) {
    for (p, k) in [(3, 1), (5, 1), (5, 2), (7, 1), (7, 2), (7, 3)] {
        table.push(g.twiddle(k, p, Direction::Inverse));
    }
}

/// Table length [`build_stockham`] produces: [`count`] plus the odd-radix roots, if any.
#[must_use]
pub fn table_len(len: usize, schedule: &[Radix]) -> usize {
    let tail = if schedule.iter().any(|r| r.is_odd()) {
        crate::algorithm::codelets::ODD_ROOTS
    } else {
        0
    };

    count(len, schedule) + tail
}

/// Build the Bluestein chirp `e^{i * sign * pi * j^2 / N}` for `j in 0..len`.
///
/// **The precision trap.** The exponent is `j^2`, which must be reduced modulo
/// `2 * len` in _integer_ arithmetic before it is ever converted to a float.
///
/// What makes this trap survive casual testing: below about `N = 2^26`, `j^2` still
/// fits exactly in an `f64` mantissa and the naive route is bit-for-bit correct. It
/// only breaks once `j^2 > 2^53`, and then it breaks quietly: the angle comes out
/// ~1e-8 radians wrong and the spectrum looks entirely plausible.
#[must_use]
pub fn build_chirp<E: FftReal>(len: usize, dir: Direction) -> Box<[Complex<E>]> {
    build_chirp_with::<E>(len, dir, &PlanGen::default())
}

/// [`build_chirp`] with the twiddles generated under `g`'s policy.
pub(crate) fn build_chirp_with<E: FftReal>(len: usize, dir: Direction, g: &PlanGen<E>) -> Box<[Complex<E>]> {
    let modulus = 2 * len;

    let mut chirp = Vec::with_capacity(len);

    for j in 0..len {
        let j_squared_mod = if len <= u32::MAX as usize {
            let j = j as u64;
            ((j * j) % (modulus as u64)) as usize
        } else {
            let j = j as u128;
            ((j * j) % (modulus as u128)) as usize
        };

        chirp.push(g.twiddle(j_squared_mod, modulus, dir));
    }

    chirp.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar_ref;
    use crate::{CompactFft, SizeFft};
    use thermite::math::policy::policies::Precision;

    /// The lengths and indices the policy gates sweep: every pow2 to 2^16, odd, prime and
    /// mixed lengths, and the Bluestein chirp modulus form.
    fn sweep() -> impl Iterator<Item = (usize, usize)> {
        let lens = (0..=16).map(|b| 1usize << b).chain([3, 5, 7, 11, 12, 13, 31, 97, 360, 1000, 1001, 4093, 6000, 65538]);
        lens.flat_map(|n| {
            let step = (n / 2048).max(1);
            (0..n).step_by(step).chain([n - 1, n, 3 * n + 1]).map(move |k| (k, n))
        })
    }

    /// The pre-policy generator: `sincos_pi` at the `Precision` policy.
    fn precision_twiddle(k: usize, n: usize, dir: Direction) -> (f64, f64) {
        let t = dir.sign() * ((2 * (k % n)) as f64) / (n as f64);
        let (s, c) = ScalarMathWithPolicy::scalar_sincos_pi_p::<Precision>(t);
        (c, s)
    }

    /// The pre-policy `w - 1` generator.
    fn precision_delta(k: usize, n: usize, dir: Direction) -> (f64, f64) {
        let k = k % n;
        let (sh, _) = ScalarMathWithPolicy::scalar_sincos_pi_p::<Precision>(dir.sign() * (k as f64) / (n as f64));
        (-2.0 * sh * sh, precision_twiddle(k, n, dir).1)
    }

    /// The accuracy gate for the FFT policies: the built-in policies generate twiddles
    /// bit-identical to the `Precision` policy's, for `f64`, `f32` (rounded from `f64`), the
    /// compact tables' deltas and hi/lo pairs.
    #[test]
    fn policy_twiddles_match_precision() {
        fn check<P: FftPolicy>() {
            for (k, n) in sweep() {
                for dir in [Direction::Forward, Direction::Inverse] {
                    let (c, s) = precision_twiddle(k, n, dir);
                    let w = f64::twiddle_p::<P>(k, n, dir);
                    assert_eq!((w.re.to_bits(), w.im.to_bits()), (c.to_bits(), s.to_bits()), "f64 k={k} n={n}");

                    let w = f32::twiddle_p::<P>(k, n, dir);
                    assert_eq!((w.re, w.im), (c as f32, s as f32), "f32 k={k} n={n}");

                    let (dr, di) = precision_delta(k, n, dir);
                    let d = f64::twiddle_delta_p::<P>(k, n, dir);
                    assert_eq!((d.re.to_bits(), d.im.to_bits()), (dr.to_bits(), di.to_bits()), "delta k={k} n={n}");
                    let d = f32::twiddle_delta_p::<P>(k, n, dir);
                    assert_eq!((d.re, d.im), (dr as f32, di as f32), "f32 delta k={k} n={n}");

                    let (h, l) = f32::twiddle_hi_lo_p::<P>(k, n, dir);
                    assert_eq!((h.re, h.im), (c as f32, s as f32), "f32 hi k={k} n={n}");
                    assert_eq!((l.re, l.im), ((c - h.re as f64) as f32, (s - h.im as f64) as f32), "f32 lo k={k} n={n}");
                }
            }
        }
        check::<DefaultFft>();
        check::<CompactFft>();
        check::<SizeFft>();
    }

    /// As [`policy_twiddles_match_precision`] for the double-double generator behind the `f64`
    /// hi/lo tables.
    #[test]
    #[cfg(feature = "compensated")]
    fn policy_compensated_twiddles_match_precision() {
        use thermite::math::TranscendentalMathWithPolicy;
        use thermite::prelude::*;
        use thermite_compensated::Compensated;

        type Dd = Compensated<Vector<f64>>;

        fn check<P: FftPolicy>() {
            for (k, n) in sweep() {
                for dir in [Direction::Forward, Direction::Inverse] {
                    let kk = Dd::new(Vector::splat((k % n) as f64));
                    let nn = Dd::new(Vector::splat(n as f64));
                    let sign = Dd::new(Vector::splat(dir.sign()));
                    let (s, c) = TranscendentalMathWithPolicy::sincos_pi_p::<Precision>(sign * (kk + kk) / nn);
                    let (s, c) = (s.extract::<0>(), c.extract::<0>());

                    let w = <Compensated<f64> as FftReal>::twiddle_p::<P>(k, n, dir);
                    let bits = |x: Compensated<f64>| (x.uncompensated().to_bits(), x.error().to_bits());
                    assert_eq!((bits(w.re), bits(w.im)), (bits(c), bits(s)), "dd k={k} n={n}");

                    let (h, l) = f64::twiddle_hi_lo_p::<P>(k, n, dir);
                    let (h0, l0) = f64::twiddle_hi_lo_p::<DefaultFft>(k, n, dir);
                    assert_eq!((h.re, h.im, l.re, l.im), (h0.re, h0.im, l0.re, l0.im), "f64 hi/lo k={k} n={n}");
                }
            }
        }
        check::<DefaultFft>();
        check::<CompactFft>();
        check::<SizeFft>();
    }

    /// The f64 generator and the oracle's twiddle must be the same function.
    #[test]
    fn agrees_with_the_oracle() {
        for &n in &[1usize, 2, 3, 5, 16, 1000, 65536] {
            for k in [0usize, 1, 2, n / 3, n - 1, n, 5 * n + 1] {
                for dir in [Direction::Forward, Direction::Inverse] {
                    let z = compute(k, n, dir);
                    let (want_c, want_s) = scalar_ref::twiddle(k, n, dir);

                    assert_eq!((z.re, z.im), (want_c, want_s), "k={k} n={n} {dir:?}");
                }
            }
        }
    }

    /// `f32` twiddles must be the f64 value rounded once, not an f32 evaluation.
    #[test]
    fn f32_twiddles_round_from_f64() {
        for k in 0..1024 {
            let wide = compute(k, 65536, Direction::Forward);
            let narrow = f32::twiddle(k, 65536, Direction::Forward);

            assert_eq!(narrow.re, wide.re as f32, "k={k}");
            assert_eq!(narrow.im, wide.im as f32, "k={k}");
        }
    }

    /// Inverse twiddles are the conjugates of the forward ones.
    #[test]
    fn inverse_is_the_conjugate() {
        for k in 0..64 {
            let f = f64::twiddle(k, 64, Direction::Forward);
            let i = f64::twiddle(k, 64, Direction::Inverse);

            assert_eq!(f.re, i.re);
            assert_eq!(f.im, -i.im);
        }
    }

    /// The table is the size `count` promised, and each stage's block is laid out
    /// column-major over rows `1..radix` at the sub-transform's own modulus.
    #[test]
    fn stockham_table_layout() {
        let len = 64;
        let schedule = [Radix::Radix4, Radix::Radix4, Radix::Radix4];

        // 16*3 + 4*3 + 1*3
        assert_eq!(count(len, &schedule), 63);

        let table = build_stockham::<f64>(len, &schedule, Direction::Forward);
        assert_eq!(table.len(), 63);

        let mut offset = 0;
        let mut n = len;

        for &radix in &schedule {
            let columns = n / radix.get();

            for p in 0..columns {
                for k in 1..radix.get() {
                    let want = f64::twiddle(p * k, n, Direction::Forward);

                    assert_eq!(table[offset].re, want.re, "stage n={n} column {p} row {k}");
                    assert_eq!(table[offset].im, want.im, "stage n={n} column {p} row {k}");

                    offset += 1;
                }
            }

            n = columns;
        }

        assert_eq!(offset, 63);
    }

    /// Table error of the hi/lo + delta form, `c + (c_lo + c * d)` evaluated exactly (f64 over
    /// f32 entries).
    ///
    /// `c + c_lo` is the f64 twiddle to within `u |c_lo| <= u^2` per part (`u = eps / 2`), and
    /// that f64 twiddle is within `2^-53` of exact. Each part of `d` is within `u` relative, so
    /// `|dd| <= u |d|`, and dropping `c_lo * d` costs `|c_lo| |d| <= sqrt(2) u |d|`. With
    /// `|1 + d| = 1` the error is at most `(1 + sqrt(2)) u |d| + sqrt(2) (u^2 + 2^-53)`. The
    /// plain product `c * w_l` carries `sqrt(2) u` from each rounded factor, and
    /// `|d| <= 2 sin(pi / 2^b)` is small, so the hi/lo form must be inside its bound and
    /// tighter in aggregate.
    #[test]
    fn two_level_delta_matches_the_direct_twiddle() {
        let u = f32::EPSILON as f64 / 2.0;

        for &len in &[64usize, 1536, 1 << 16, 3 << 13] {
            let schedule = crate::algorithm::stockham::schedule_mixed(len).unwrap();
            let (_, tl) = build_two_level::<f32>(len, &schedule, Direction::Forward, TwoLevelPolicy::All);
            let tl = tl.expect("a multi-stage pow2-ish plan takes two-level stages");
            let mask = (1usize << tl.bits) - 1;
            let (mut sq_delta, mut sq_plain) = (0.0f64, 0.0f64);

            for j in (0..len).step_by(7) {
                let (c, lo, d) = (tl.coarse[j >> tl.bits], tl.coarse_lo[j >> tl.bits], tl.fine[j & mask]);
                let (cr, ci, dr, di) = (c.re as f64, c.im as f64, d.re as f64, d.im as f64);
                let got = (
                    cr + (lo.re as f64 + (cr * dr - ci * di)),
                    ci + (lo.im as f64 + (cr * di + ci * dr)),
                );
                let want = compute(j, len, Direction::Forward);
                let err = (got.0 - want.re).hypot(got.1 - want.im);
                let bound = ((1.0 + 2f64.sqrt()) * u * dr.hypot(di) + 2f64.sqrt() * (u * u + f64::EPSILON / 2.0))
                    * (1.0 + 1e-6)
                    + 1e-16;

                assert!(err <= bound, "j={j} len={len}: {err:e} > {bound:e}");

                let w = f32::twiddle(j & mask, len, Direction::Forward);
                let (wr, wi) = (w.re as f64, w.im as f64);
                let plain = (cr * wr - ci * wi, cr * wi + ci * wr);
                sq_delta += err * err;
                sq_plain += (plain.0 - want.re).powi(2) + (plain.1 - want.im).powi(2);
            }

            assert!(sq_delta < sq_plain, "len={len}: delta {sq_delta:e} vs plain {sq_plain:e}");
        }
    }

    /// A two-level plan's flat table holds only the stages left flat, plus every root.
    #[test]
    fn two_level_flat_table_skips_covered_stages() {
        let len = 64;
        let schedule = [Radix::Radix4, Radix::Radix4, Radix::Radix4];

        let (flat, tl) = build_two_level::<f64>(len, &schedule, Direction::Forward, TwoLevelPolicy::All);
        let tl = tl.unwrap();
        assert_eq!(tl.stages, 0b011, "the last stage is twiddle-free and stays flat");
        assert_eq!(flat.len(), 3, "only the last stage's block remains");
        assert_eq!((tl.bits, tl.fine.len(), tl.coarse.len()), (3, 8, 8));

        // Above 16 * 3 * 16 B = 768 bytes is the first stage only.
        let (flat, tl) = build_two_level::<f64>(len, &schedule, Direction::Forward, TwoLevelPolicy::AboveBytes(200));
        assert_eq!(tl.unwrap().stages, 0b001);
        assert_eq!(flat.len(), 12 + 3);

        let mixed = [Radix::Radix4, Radix::Radix3, Radix::Radix2, Radix::Radix5];
        let (flat, tl) = build_two_level::<f64>(120, &mixed, Direction::Forward, TwoLevelPolicy::All);
        assert_eq!(tl.unwrap().stages, 0b101, "odd stages keep flat blocks");
        // Stage 1 (n = 30, radix 3): 10 * 2, last (radix 5): 4, then the odd-root tail.
        assert_eq!(flat.len(), 20 + 4 + crate::algorithm::codelets::ODD_ROOTS);
    }

    /// The chirp table agrees with the reduced-index reference at every spot check.
    #[test]
    fn chirp_matches_the_reduced_reference() {
        let len = 1 << 16;
        let chirp = build_chirp::<f64>(len, Direction::Forward);

        let modulus = 2 * len;

        for &j in &[0usize, 1, 12345, len - 1] {
            let reduced = ((j as u64 * j as u64) % modulus as u64) as usize;
            let want = f64::twiddle(reduced, modulus, Direction::Forward);

            assert_eq!((chirp[j].re, chirp[j].im), (want.re, want.im), "j={j}");
        }
    }

    /// The integer reduction is not a nicety. It is the difference between a correct
    /// chirp and a wrong one.
    ///
    /// The trap only bites once `j^2` exceeds `f64`'s 53-bit mantissa, which is why it
    /// survives casual testing: at `N = 2^20` the squared index is still exact and the
    /// naive route agrees to the last bit. Here `j ~ 2^28`, so `j^2 ~ 2^56` rounds on
    /// conversion, and the resulting angle is off by ~1e-8 radians, a wrong twiddle
    /// that looks entirely plausible.
    /// Quarter and half turns are exact: `cos(pi/2)` is 0, not `cos(RN(pi/2)) = 6e-17`.
    /// The generator works in half-turns (`sincos_pi(2k/n)`), where these angles are
    /// exact for any `n` divisible by four.
    #[test]
    fn quarter_turns_are_exact() {
        for &n in &[4usize, 8, 12, 16, 1000, 1024, 1 << 20] {
            for dir in [Direction::Forward, Direction::Inverse] {
                let s = dir.sign();
                for (k, want) in [(0, (1.0, 0.0)), (n / 4, (0.0, s)), (n / 2, (-1.0, 0.0)), (3 * n / 4, (0.0, -s))] {
                    let z = compute(k, n, dir);
                    assert_eq!((z.re, z.im), want, "k={k} n={n} {dir:?}");
                }
            }
        }
    }

    #[test]
    fn chirp_reduction_is_load_bearing() {
        let len: usize = 1 << 29;
        let modulus = 2 * len;

        let j: usize = (1 << 28) + 12345;

        // What `build_chirp` does: reduce in integers, then convert.
        let good = f64::twiddle(
            ((j as u64 * j as u64) % modulus as u64) as usize,
            modulus,
            Direction::Forward,
        );

        // What the obvious code does: convert, then reduce (inside sin_cos).
        let naive_angle = -core::f64::consts::TAU / 2.0 * (j as f64 * j as f64) / len as f64;
        let (naive_s, naive_c) = ScalarMathWithPolicy::scalar_sin_cos_p::<Precision>(naive_angle);

        let err = (naive_c - good.re).abs().max((naive_s - good.im).abs());

        assert!(
            err > 1e-9,
            "the unreduced chirp agreed to {err:e} here, so this test is guarding nothing"
        );
    }
}
