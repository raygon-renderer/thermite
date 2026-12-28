//! Bluestein's chirp-z algorithm: any `N` as a cyclic convolution of a smooth length `M`.
//!
//! With `jk = (j^2 + k^2 - (k - j)^2) / 2`, the DFT becomes
//!
//! ```text
//! X_k = c_k * sum_j (x_j c_j) * conj(c_{k-j}),     c_j = e^{sigma i pi j^2 / N}
//! ```
//!
//! a convolution of the chirped input with the conjugate chirp. Zero-padded to
//! `M >= 2N - 1`, it is computed by a length-`M` Stockham transform pair:
//!
//! 1. `a = x * c` (zero past `N`).
//! 2. A forward transform of `a`, whose last stage multiplies by the precomputed spectrum
//!    of the conjugate chirp (already scaled by `1/M`) and conjugates.
//! 3. A second **forward** transform, whose last stage conjugates back (so the pair is a
//!    forward and an inverse transform from one forward twiddle table), multiplies by the
//!    output chirp and the normalization, and stores only the first `N` bins.
//!
//! Steps 2 and 3 ride the Stockham driver's last-stage hooks, so the only pass of its own is
//! the chirp-and-pad in step 1.
//!
//! **Precision trap:** the chirp exponent `j^2` is reduced modulo `2N` in integer arithmetic
//! before it becomes a float ([`crate::twiddles::build_chirp`]).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::stockham::{Post, RealElement, StageSink, schedule_mixed_max, splat_twiddle};
use crate::common::Radix;
use crate::policy::PlanGen;
use crate::{Direction, FftReal, twiddles};

/// The convolution length for a length-`len` Bluestein transform: the cheapest
/// `2^a * {1, 3, 5, 9}` that is at least `2 * len - 1`.
///
/// # Panics
///
/// Panics if no such length fits in `usize`.
#[must_use]
pub fn conv_len(len: usize) -> usize {
    // `2 * len - 1`, without the overflow of `2 * len` at the top of the range.
    let need = match len {
        0 => 1,
        _ => len.checked_add(len - 1).expect("the Bluestein convolution length overflows usize"),
    };

    let mut best = (usize::MAX, u128::MAX);

    // (odd cofactor, extra cost per point in tenths of one radix-2 level)
    for (c, extra) in [(1usize, 0u128), (3, 6), (5, 12), (9, 12)] {
        let Some(m) = double_until(c, need) else {
            continue;
        };

        let cost = m as u128 * (10 * u128::from(m.ilog2()) + extra);
        if cost < best.1 {
            best = (m, cost);
        }
    }

    assert!(best.1 != u128::MAX, "the Bluestein convolution length overflows usize");
    best.0
}

/// The least `c * 2^a >= need`, or `None` if it overflows `usize`. Requires `c > 0`.
const fn double_until(c: usize, need: usize) -> Option<usize> {
    let mut m = c;
    while m < need {
        m = match m.checked_mul(2) {
            Some(next) => next,
            None => return None,
        };
    }
    Some(m)
}

/// Plan-time data for one Bluestein transform.
#[derive(Debug)]
pub struct Bluestein<E: FftReal> {
    /// Transform length `N`.
    pub len: usize,
    /// Convolution length `M >= 2N - 1`.
    pub m: usize,
    /// Forward Stockham schedule for length `M`.
    pub schedule: Box<[Radix]>,
    /// Forward Stockham twiddles for length `M`.
    pub twiddles: Box<[Complex<E>]>,
    /// `c_j` for `j in 0..N`, in the plan's direction.
    pub chirp: Box<[Complex<E>]>,
    /// The forward spectrum of the wrapped conjugate chirp, times `1/M`. Length `M`.
    pub filter: Box<[Complex<E>]>,
}

impl<E: FftReal> Bluestein<E> {
    /// Plan a length-`len` transform in direction `dir`.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero.
    #[must_use]
    pub fn new(len: usize, dir: Direction) -> Self {
        Self::with_conv_len(len, conv_len(len), dir)
    }

    /// [`Bluestein::new`] with the twiddles generated under `g`'s policy.
    pub(crate) fn new_with(len: usize, dir: Direction, g: &PlanGen<E>) -> Self {
        Self::with_conv_len_with(len, conv_len(len), dir, g)
    }

    /// [`Bluestein::new`] with a chosen convolution length `m`.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero, `m < 2 * len - 1`, or `m` has a prime factor above `Radix::MAX_PRIME`.
    #[must_use]
    pub fn with_conv_len(len: usize, m: usize, dir: Direction) -> Self {
        Self::with_conv_len_with(len, m, dir, &PlanGen::default())
    }

    /// [`Bluestein::with_conv_len`] with the twiddles generated under `g`'s policy.
    pub(crate) fn with_conv_len_with(len: usize, m: usize, dir: Direction, g: &PlanGen<E>) -> Self {
        assert!(len > 0, "Bluestein needs a non-empty transform");
        assert!(m >= len && m - len >= len - 1, "convolution length {m} is short for N={len}");

        let schedule = schedule_mixed_max(m, g.max_prime).expect("Bluestein convolution lengths are smooth");
        let twiddles = twiddles::build_stockham_with::<E>(m, &schedule, Direction::Forward, g);
        let chirp = twiddles::build_chirp_with::<E>(len, dir, g);

        // b_j = conj(c_j) for |j| < N, wrapped into 0..M.
        let zero = Complex { re: E::ZERO, im: E::ZERO };
        let mut b = vec![zero; m];
        for (j, c) in chirp.iter().enumerate() {
            let cc = Complex { re: c.re, im: -c.im };
            b[j] = cc;
            if j > 0 {
                b[m - j] = cc;
            }
        }

        // Divided at `E`'s precision: `1/M` is inexact for `M = 3 * 2^a`, and rounding it to
        // f64 first would cap a double-double plan at f64 accuracy.
        let inv_m = E::ONE / E::from_f64(m as f64);
        let filter: Vec<Complex<E>> = scalar_dft(&b, g)
            .into_iter()
            .map(|z| Complex {
                re: z.re * inv_m,
                im: z.im * inv_m,
            })
            .collect();

        Self {
            len,
            m,
            schedule: schedule.into_boxed_slice(),
            twiddles,
            chirp,
            filter: filter.into_boxed_slice(),
        }
    }

    /// Blocks of scratch a batched execute needs: two length-`M` buffers.
    #[inline(always)]
    #[must_use]
    pub const fn scratch_len(&self) -> usize {
        2 * self.m
    }
}

/// A forward DFT of `x` at `E`'s own precision, for plan time: a recursive mixed-radix
/// decimation in time over one table of `N` roots, `O(N log N)` for smooth `N`.
pub(crate) fn scalar_dft<E: FftReal>(x: &[Complex<E>], g: &PlanGen<E>) -> Vec<Complex<E>> {
    let n = x.len();
    let w: Vec<Complex<E>> = (0..n).map(|k| g.twiddle(k, n, Direction::Forward)).collect();

    let mut out = vec![Complex { re: E::ZERO, im: E::ZERO }; n];
    scalar_dft_rec(x, 0, 1, &mut out, &w, 1);

    out
}

#[inline(always)]
fn cmul<E: FftReal>(a: Complex<E>, b: Complex<E>) -> Complex<E> {
    Complex {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

/// `out = DFT(x[start], x[start + stride], ...)`, `out.len()` points, where `w[k * wstride]` is
/// `W_{out.len()}^k`.
fn scalar_dft_rec<E: FftReal>(
    x: &[Complex<E>],
    start: usize,
    stride: usize,
    out: &mut [Complex<E>],
    w: &[Complex<E>],
    wstride: usize,
) {
    let n = out.len();

    if n == 1 {
        out[0] = x[start];
        return;
    }

    let r = (2..=n).find(|r| n.is_multiple_of(*r)).unwrap_or(n);
    let m = n / r;

    for j in 0..r {
        scalar_dft_rec(x, start + j * stride, stride * r, &mut out[j * m..(j + 1) * m], w, wstride * r);
    }

    let zero = Complex { re: E::ZERO, im: E::ZERO };
    let mut y = vec![zero; r];

    for k in 0..m {
        for (j, yj) in y.iter_mut().enumerate() {
            *yj = cmul(out[j * m + k], w[(j * k % n) * wstride]);
        }

        for q in 0..r {
            let mut acc = zero;
            for (j, yj) in y.iter().enumerate() {
                let t = cmul(*yj, w[(j * q * m % n) * wstride]);
                acc = Complex {
                    re: acc.re + t.re,
                    im: acc.im + t.im,
                };
            }
            out[k + m * q] = acc;
        }
    }
}

/// Step 2's last-stage hook: multiply by the filter and conjugate.
#[derive(Clone, Copy)]
pub(crate) struct FilterConj<E>(pub(crate) *const Complex<E>);

impl<C: ComplexVector> Post<C> for FilterConj<RealElement<C>> {
    #[inline(always)]
    fn apply(self, idx: usize, value: C) -> C {
        // SAFETY: the driver only stores indices below `M`, the filter's length.
        let f = splat_twiddle::<C>(unsafe { *self.0.add(idx) });
        (value * f).conj()
    }
}

/// Step 3's sink: conjugate, multiply by the output chirp and the scale, keep the first `N`.
pub(crate) struct ChirpOut<C: ComplexVector> {
    out: *mut C,
    chirp: *const Complex<RealElement<C>>,
    len: usize,
    scale: C::Real,
}

impl<C: ComplexVector> StageSink<C> for ChirpOut<C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        if idx < self.len {
            // SAFETY: `idx < len`, the length of both `out` and `chirp`.
            unsafe {
                let c = splat_twiddle::<C>(*self.chirp.add(idx));
                self.out.add(idx).write(value.conj() * c * self.scale);
            }
        }
    }
}

impl<E: FftReal> Bluestein<E> {
    /// Step 2's last-stage post for this plan.
    #[inline(always)]
    pub(crate) fn filter_post(&self) -> FilterConj<E> {
        FilterConj(self.filter.as_ptr())
    }

}

/// Step 3's sink for `bp`, writing `out` (`N` blocks) times `scale`.
///
/// # Safety
///
/// `out` is valid for writes of `N` blocks while the sink is used.
#[inline(always)]
pub(crate) unsafe fn chirp_out<C: ComplexVector>(bp: &Bluestein<RealElement<C>>, out: *mut C, scale: C::Real) -> ChirpOut<C>
where
    RealElement<C>: FftReal,
{
    ChirpOut {
        out,
        chirp: bp.chirp.as_ptr(),
        len: bp.len,
        scale,
    }
}

/// Step 1 of a Bluestein transform: `a = data * chirp`, zero-padded to `M` blocks, into the
/// front of `scratch`. Returns `(a, b)`, the two length-`M` halves of `scratch` the
/// convolution ping-pongs over.
///
/// Steps 2 and 3 are two forward Stockham chains over `(a, b)` finished by
/// `Bluestein::filter_post` and `chirp_out`; [`crate::plan::execute_generic`]
/// runs them in one loop so the stage kernels are stamped once.
///
/// # Panics
///
/// Panics if `data` is not `N` blocks or `scratch` is short.
#[inline(always)]
pub fn chirp_in<'s, C: ComplexVector>(
    bp: &Bluestein<RealElement<C>>,
    data: &[C],
    scratch: &'s mut [C],
) -> (&'s mut [C], &'s mut [C])
where
    RealElement<C>: FftReal,
{
    let (n, m) = (bp.len, bp.m);

    assert!(
        data.len() == n && scratch.len() >= 2 * m && bp.chirp.len() == n && bp.filter.len() == m,
        "Bluestein buffers do not match the plan"
    );

    let (a, b) = scratch[..2 * m].split_at_mut(m);

    // 1. Chirp and zero-pad.
    let zero = <C::Real as NumericVector>::ZERO;
    let mut j = 0;
    while j < n {
        // SAFETY: j < n <= m, and `chirp` has n entries.
        unsafe {
            *a.get_unchecked_mut(j) = *data.get_unchecked(j) * splat_twiddle::<C>(*bp.chirp.get_unchecked(j));
        }
        j += 1;
    }
    while j < m {
        // SAFETY: j < m.
        unsafe { *a.get_unchecked_mut(j) = C::from_parts(zero, zero) };
        j += 1;
    }

    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan-time DFT matches the naive DFT at a few mixed lengths.
    #[test]
    fn scalar_dft_matches_the_oracle() {
        for n in [1usize, 2, 3, 6, 12, 25, 48, 49, 96] {
            let x: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex {
                    re: (i as f64 * 0.37).sin(),
                    im: (i as f64 * 1.1).cos() - 0.5,
                })
                .collect();
            let re: Vec<f64> = x.iter().map(|z| z.re).collect();
            let im: Vec<f64> = x.iter().map(|z| z.im).collect();
            let (wr, wi) = crate::scalar_ref::naive_dft(&re, &im, Direction::Forward);

            let got = scalar_dft(&x, &PlanGen::default());
            for k in 0..n {
                assert!(
                    (got[k].re - wr[k]).abs() < 1e-11 && (got[k].im - wi[k]).abs() < 1e-11,
                    "n={n} k={k}"
                );
            }
        }
    }

    #[test]
    fn conv_len_covers_the_linear_convolution() {
        for n in 1..2000 {
            let m = conv_len(n);
            assert!(m >= 2 * n - 1, "n={n} m={m}");
            assert!(crate::algorithm::stockham::is_smooth(m));
        }
    }
}
