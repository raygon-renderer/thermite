//! Scalar reference implementations, the oracles everything else is tested against.
//!
//! Two independent implementations, deliberately:
//!
//! * [`naive_dft`] is the definition of the transform, `O(N^2)`, no clever
//!   index algebra to get wrong. It is the ground truth for correctness.
//! * [`stockham`] is the scalar Stockham autosort FFT. It is the _index-algebra_
//!   reference: the vector kernels are the same algorithm with each scalar op
//!   replaced by a lane-wise vector op, so a stride bug in a kernel shows up as
//!   a per-stage disagreement with this function rather than as plausible-looking
//!   end-to-end garbage.
//!
//! Both work in `f64` regardless of the plan's element type: for an `f32` plan
//! this is the higher-precision oracle. For an `f64` plan the `Compensated`
//! instantiation (feature `compensated`) is.
//!
//! Neither is fast, and neither is on any hot path. Clarity wins here.

use alloc::vec;
use alloc::vec::Vec;


use thermite::math::ScalarMathWithPolicy;
use thermite::prelude::*;

use crate::policy::{DefaultFft, FftMathPolicy, FftPolicy};
use crate::{Direction, Normalization};

/// `e^{i * sign * 2 pi * k / n}` in `f64`, under [`DefaultFft`] (see [`twiddle_p`]).
#[inline]
#[must_use]
pub fn twiddle(k: usize, n: usize, dir: Direction) -> (f64, f64) {
    twiddle_p::<DefaultFft>(k, n, dir)
}

/// `e^{i * sign * 2 pi * k / n}` in `f64`, evaluated under [`FftMathPolicy<P>`].
///
/// `k` is reduced modulo `n` in integer arithmetic _before_ the float divide, so
/// the angle handed to `sin_cos` is always in `[0, 2 pi)` and never loses ULPs to
/// argument formation. The same discipline is what keeps the Bluestein chirp
/// honest at large `N`.
#[inline]
#[must_use]
pub fn twiddle_p<P: FftPolicy>(k: usize, n: usize, dir: Direction) -> (f64, f64) {
    debug_assert!(n > 0);

    // Half-turns, as `twiddles::compute` (which must be the same function).
    let t = dir.sign() * ((2 * (k % n)) as f64) / (n as f64);

    let (sin, cos) = ScalarMathWithPolicy::scalar_sincos_pi_p::<FftMathPolicy<P>>(t);

    (cos, sin)
}

/// [`twiddle_p`] evaluated in `f32` (the half-turn argument formed in `f64` and rounded once),
/// for policies that do not widen.
#[inline]
#[must_use]
pub fn twiddle_narrow_p<P: FftPolicy>(k: usize, n: usize, dir: Direction) -> (f32, f32) {
    debug_assert!(n > 0);

    let t = (dir.sign() * ((2 * (k % n)) as f64) / (n as f64)) as f32;

    let (sin, cos) = ScalarMathWithPolicy::scalar_sincos_pi_p::<FftMathPolicy<P>>(t);

    (cos, sin)
}

/// `w - 1` for `w = e^{i * sign * 2 pi * k / n}` in `f64`, under [`DefaultFft`] (see
/// [`twiddle_delta_p`]).
#[inline]
#[must_use]
pub fn twiddle_delta(k: usize, n: usize, dir: Direction) -> (f64, f64) {
    twiddle_delta_p::<DefaultFft>(k, n, dir)
}

/// `w - 1` for `w = e^{i * sign * 2 pi * k / n}`, without cancellation: the real part is
/// `-2 sin^2(theta / 2)` from the half angle, the imaginary part `sin(theta)`.
#[inline]
#[must_use]
pub fn twiddle_delta_p<P: FftPolicy>(k: usize, n: usize, dir: Direction) -> (f64, f64) {
    debug_assert!(n > 0);

    let k = k % n;
    // Half-turns of `theta / 2`: `k / n`, in `[0, 1)`.
    let (sh, _) = ScalarMathWithPolicy::scalar_sincos_pi_p::<FftMathPolicy<P>>(dir.sign() * (k as f64) / (n as f64));
    let (_, sin) = twiddle_p::<P>(k, n, dir);

    (-2.0 * sh * sh, sin)
}

/// [`twiddle_delta_p`] evaluated in `f32`.
#[inline]
#[must_use]
pub fn twiddle_delta_narrow_p<P: FftPolicy>(k: usize, n: usize, dir: Direction) -> (f32, f32) {
    debug_assert!(n > 0);

    let k = k % n;
    let t = (dir.sign() * (k as f64) / (n as f64)) as f32;
    let (sh, _) = ScalarMathWithPolicy::scalar_sincos_pi_p::<FftMathPolicy<P>>(t);
    let (_, sin) = twiddle_narrow_p::<P>(k, n, dir);

    (-2.0 * sh * sh, sin)
}

/// The naive `O(N^2)` DFT, straight from the definition. The ground-truth oracle.
///
/// Reads `re`/`im` and writes the transform to freshly allocated slices.
///
/// # Panics
///
/// Panics if `re.len() != im.len()`.
#[must_use]
pub fn naive_dft(re: &[f64], im: &[f64], dir: Direction) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(re.len(), im.len(), "real and imaginary halves must be the same length");

    let n = re.len();

    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];

    for j in 0..n {
        let mut acc_re = 0.0;
        let mut acc_im = 0.0;

        for k in 0..n {
            // (j * k) can exceed n by a lot, so reduce it mod n before forming the angle.
            let (w_re, w_im) = twiddle(j.wrapping_mul(k) % n.max(1), n, dir);

            acc_re += re[k] * w_re - im[k] * w_im;
            acc_im += re[k] * w_im + im[k] * w_re;
        }

        out_re[j] = acc_re;
        out_im[j] = acc_im;
    }

    (out_re, out_im)
}

/// The scalar Stockham autosort FFT, radix-2, in place over a power-of-two length.
///
/// This is the reference for the stage geometry the vector kernels implement:
/// each stage reads one buffer at natural order and writes the other at a
/// transposed stride, so the output comes out ordered with no bit-reversal pass
/// anywhere. Because the stage count is `log2(N)` and the buffers ping-pong, the
/// result lands in the scratch buffer when `log2(N)` is odd. This function hides
/// that by copying back (the vector driver writes its last stage in place instead).
///
/// # Panics
///
/// Panics if `re.len() != im.len()` or if the length is not a power of two.
pub fn stockham(re: &mut [f64], im: &mut [f64], dir: Direction) {
    stockham_traced(re, im, dir, |_, _, _| {});
}

/// [`stockham`], but invoking `on_stage(stage_index, re, im)` on the live buffer
/// after every stage.
///
/// This is the hook the per-stage differential tests use: end-to-end tests can
/// tell you a kernel is wrong, but only a per-stage comparison tells you _which_
/// stride is wrong.
///
/// # Panics
///
/// Panics if `re.len() != im.len()` or if the length is not a power of two.
pub fn stockham_traced(
    re: &mut [f64],
    im: &mut [f64],
    dir: Direction,
    mut on_stage: impl FnMut(usize, &[f64], &[f64]),
) {
    assert_eq!(re.len(), im.len(), "real and imaginary halves must be the same length");

    let len = re.len();

    assert!(
        len.is_power_of_two(),
        "the scalar Stockham reference only handles power-of-two lengths, got {len}"
    );

    if len == 1 {
        return;
    }

    let mut scratch_re = vec![0.0f64; len];
    let mut scratch_im = vec![0.0f64; len];

    // src is the buffer the current stage reads, dst the one it writes. They swap
    // every stage. `n` is the length of the sub-transform being split, `s` the
    // stride between consecutive elements of one sub-transform (which doubles as
    // the number of independent sub-transforms, which is what the vector kernels
    // vectorize across).
    let (mut src_re, mut src_im) = (&mut *re, &mut *im);
    let (mut dst_re, mut dst_im) = (&mut *scratch_re, &mut *scratch_im);

    let mut n = len;
    let mut s = 1;
    let mut stage = 0;

    while n > 1 {
        let half = n / 2;

        for p in 0..half {
            let (w_re, w_im) = twiddle(p, n, dir);

            for q in 0..s {
                let a_re = src_re[q + s * p];
                let a_im = src_im[q + s * p];
                let b_re = src_re[q + s * (p + half)];
                let b_im = src_im[q + s * (p + half)];

                // Sum goes out untwiddled...
                dst_re[q + s * 2 * p] = a_re + b_re;
                dst_im[q + s * 2 * p] = a_im + b_im;

                // ...difference gets the twiddle. This complex multiply is the one
                // the vector kernels express as 2 muls + 2 `mul_adde`s (plan, 2.7).
                let d_re = a_re - b_re;
                let d_im = a_im - b_im;

                dst_re[q + s * (2 * p + 1)] = d_re * w_re - d_im * w_im;
                dst_im[q + s * (2 * p + 1)] = d_re * w_im + d_im * w_re;
            }
        }

        core::mem::swap(&mut src_re, &mut dst_re);
        core::mem::swap(&mut src_im, &mut dst_im);

        on_stage(stage, src_re, src_im);

        n = half;
        s *= 2;
        stage += 1;
    }

    // Odd stage count => the result is sitting in the scratch buffers.
    if stage % 2 == 1 {
        re.copy_from_slice(&scratch_re);
        im.copy_from_slice(&scratch_im);
    }
}

/// Apply a [`Normalization`] to a transform of length `n`.
pub fn normalize(re: &mut [f64], im: &mut [f64], norm: Normalization, n: usize) {
    let scale = match norm {
        Normalization::None => return,
        Normalization::Unitary => 1.0 / (n as f64),
        // `sqrt` is a vector op rather than a scalar-math one, and `f64::sqrt` is
        // std-only. A 1-lane Vector is the no_std way to get at it.
        Normalization::Symmetric => 1.0 / Vector::<f64>::splat(n as f64).sqrt().extract::<0>(),
    };

    for x in re.iter_mut().chain(im.iter_mut()) {
        *x *= scale;
    }
}
