//! Straight-line small-N DFT codelets, computed _across_ registers.
//!
//! Each `dftR` takes `R` complex-vector registers and returns the `R`-point DFT of them,
//! as vertical arithmetic between registers: no loops, no shuffles, no twiddle _loads_
//! (the internal `W_R` roots are `+/-i` rotations and a single `1/sqrt(2)` scale, all
//! compile-time). They are the reusable leaves of the whole crate, called from two
//! places:
//!
//! * The **radix stages** ([`crate::algorithm::stockham`]) apply `dft4` / `dft8` per
//!   butterfly column. A radix-R stage _is_ the codelet used as a stage.
//! * The **single-transform prologue** ([`crate::algorithm::single`]) applies `dft8`
//!   (= `dft_LANES`) as its one across-register stage.
//!
//! # Register pressure is real
//!
//! `dftR` holds `R` complex accumulators = `2*R` vector registers. On AVX2 (16 ymm),
//! `dft8` already exceeds the file and spills, which is why radix-8 _stages_ only pay
//! once a transform is DRAM-bound (see [`crate::algorithm::stockham::RADIX8_THRESHOLD`]).
//! [`dft16`] is the AVX-512 prologue radix (32 zmm registers, exactly its 16 accumulators).
//!
//! # Derivation
//!
//! These are derived directly from the DFT-R matrices (the six-step / split forms in van
//! Loan). `dft4` is the memory-bound workhorse, and wider radices are reserved for the DRAM
//! regime.

use thermite::prelude::*;
use thermite_complex::prelude::ComplexVector;

use crate::vector_utils::rotate;

/// A 2-point DFT across two registers. No twiddles, no rotation.
#[inline(always)]
pub fn dft2<C: ComplexVector>(a: [C; 2]) -> [C; 2] {
    [a[0] + a[1], a[0] - a[1]]
}

/// A 4-point DFT across four registers.
///
/// ```text
/// t0 = a0 + a2      b0 = t0 + t2
/// t1 = a0 - a2      b1 = t1 + rot(t3)
/// t2 = a1 + a3      b2 = t0 - t2
/// t3 = a1 - a3      b3 = t1 - rot(t3)
/// ```
///
/// where `rot` is the `+/-i` rotation ([`rotate`]): `-i*t3` forward, `+i*t3` inverse.
/// Folding the direction into `rot` lets the same four lines serve both directions with no
/// branch, and the rotation is two `xorps`, never a multiply.
#[inline(always)]
pub fn dft4<C: ComplexVector>(a: [C; 4], sign: C::Real, neg_sign: C::Real) -> [C; 4] {
    let t0 = a[0] + a[2];
    let t1 = a[0] - a[2];
    let t2 = a[1] + a[3];
    let t3 = rotate::<C>(a[1] - a[3], sign, neg_sign);

    [t0 + t2, t1 + t3, t0 - t2, t1 - t3]
}

/// An 8-point DFT across eight registers: the prologue radix for AVX2 f32 (LANES = 8).
///
/// Decimation-in-frequency, built from two 4-point DFTs over the even/odd halves after a
/// pre-twiddle. The only non-trivial constant is `w8 = e^{-i*pi/4} = (1 - i)/sqrt(2)`, and
/// the two rotations by `+/-i` are [`rotate`] - so the whole thing needs exactly one real
/// constant, `sqrt(1/2)`.
#[inline(always)]
pub fn dft8<C: ComplexVector>(a: [C; 8], sign: C::Real, neg_sign: C::Real) -> [C; 8] {
    // Radix-2 split: sums feed one DFT-4, differences get twiddled and feed the other.
    let s0 = a[0] + a[4];
    let s1 = a[1] + a[5];
    let s2 = a[2] + a[6];
    let s3 = a[3] + a[7];

    let d0 = a[0] - a[4];
    let d1 = a[1] - a[5];
    let d2 = a[2] - a[6];
    let d3 = a[3] - a[7];

    // Pre-twiddles on the odd half: 1, w8, -i (== w8^2), w8^3.
    //
    // w8   * z = (re + im, im - re) * sqrt(1/2)   [forward]
    // w8^3 * z = (im - re, -(re + im)) * sqrt(1/2)
    //
    // Both are a rotation composed with a scale, so they cost an add, a sub and a multiply
    // - never a general complex multiply.
    let half_root2 = <C::Real as FloatConsts>::FRAC_1_SQRT_2;

    let d1 = {
        let r = rotate::<C>(d1, sign, neg_sign); // -i * d1 (forward)
        C::from_parts((d1.re() + r.re()) * half_root2, (d1.im() + r.im()) * half_root2)
    };

    let d2 = rotate::<C>(d2, sign, neg_sign); // -i * d2

    let d3 = {
        let r = rotate::<C>(d3, sign, neg_sign); // -i * d3
        C::from_parts((r.re() - d3.re()) * half_root2, (r.im() - d3.im()) * half_root2)
    };

    let even = dft4::<C>([s0, s1, s2, s3], sign, neg_sign);
    let odd = dft4::<C>([d0, d1, d2, d3], sign, neg_sign);

    // Interleave the two halves back into natural bin order.
    [even[0], odd[0], even[1], odd[1], even[2], odd[2], even[3], odd[3]]
}

/// `p*z + q*rot(z)`: a multiply by `p + q*rot`, which with `(p, q) = (cos, sin)` of a
/// multiple of `pi/8` is a `W_16` root in the transform's own direction.
#[inline(always)]
fn rot_comb<C: ComplexVector>(z: C, p: C::Real, q: C::Real, sign: C::Real, neg_sign: C::Real) -> C {
    let r = rotate::<C>(z, sign, neg_sign);
    C::from_parts(z.re().mul_adde(p, r.re() * q), z.im().mul_adde(p, r.im() * q))
}

/// A 16-point DFT across sixteen registers: the prologue radix for AVX-512 f32 (LANES = 16).
///
/// Mixed radix 4x4: with `n = 4*n1 + n2` and `k = k1 + 4*k2`, four column DFT-4s over `n1`,
/// the internal twiddle `W_16^{n2*k1}`, then four row DFT-4s over `n2`. The nine non-trivial
/// twiddles are `W^4 = rot` (free), `W^2`/`W^6` (the [`dft8`] rotate-and-scale trick), and
/// `W^1`/`W^3`/`W^9` as `p*z + q*rot(z)` with `(p, q)` from `cos8 = cos(pi/8)` and
/// `sin8 = sin(pi/8)`. Those two are passed in (planned at the element's own precision)
/// rather than baked in, since the generic real type has no such constant.
#[inline(always)]
pub fn dft16<C: ComplexVector>(a: [C; 16], sign: C::Real, neg_sign: C::Real, cos8: C::Real, sin8: C::Real) -> [C; 16] {
    let y0 = dft4::<C>([a[0], a[4], a[8], a[12]], sign, neg_sign);
    let y1 = dft4::<C>([a[1], a[5], a[9], a[13]], sign, neg_sign);
    let y2 = dft4::<C>([a[2], a[6], a[10], a[14]], sign, neg_sign);
    let y3 = dft4::<C>([a[3], a[7], a[11], a[15]], sign, neg_sign);

    let h = <C::Real as FloatConsts>::FRAC_1_SQRT_2;

    // W^2 = (z + rot z) * sqrt(1/2), W^6 = (rot z - z) * sqrt(1/2), W^4 = rot z.
    let r12 = rotate::<C>(y1[2], sign, neg_sign);
    let y12 = C::from_parts((y1[2].re() + r12.re()) * h, (y1[2].im() + r12.im()) * h);
    let r21 = rotate::<C>(y2[1], sign, neg_sign);
    let y21 = C::from_parts((y2[1].re() + r21.re()) * h, (y2[1].im() + r21.im()) * h);
    let r23 = rotate::<C>(y2[3], sign, neg_sign);
    let y23 = C::from_parts((r23.re() - y2[3].re()) * h, (r23.im() - y2[3].im()) * h);
    let r32 = rotate::<C>(y3[2], sign, neg_sign);
    let y32 = C::from_parts((r32.re() - y3[2].re()) * h, (r32.im() - y3[2].im()) * h);

    let y22 = rotate::<C>(y2[2], sign, neg_sign);

    let y11 = rot_comb::<C>(y1[1], cos8, sin8, sign, neg_sign);
    let y13 = rot_comb::<C>(y1[3], sin8, cos8, sign, neg_sign);
    let y31 = rot_comb::<C>(y3[1], sin8, cos8, sign, neg_sign);
    let y33 = rot_comb::<C>(y3[3], -cos8, -sin8, sign, neg_sign);

    let z0 = dft4::<C>([y0[0], y1[0], y2[0], y3[0]], sign, neg_sign);
    let z1 = dft4::<C>([y0[1], y11, y21, y31], sign, neg_sign);
    let z2 = dft4::<C>([y0[2], y12, y22, y32], sign, neg_sign);
    let z3 = dft4::<C>([y0[3], y13, y23, y33], sign, neg_sign);

    [
        z0[0], z1[0], z2[0], z3[0], z0[1], z1[1], z2[1], z3[1], z0[2], z1[2], z2[2], z3[2], z0[3], z1[3], z2[3], z3[3],
    ]
}

/// How many internal roots the odd-radix codelets read: `W_3^1`, `W_5^{1,2}`, `W_7^{1,2,3}`.
pub const ODD_ROOTS: usize = 6;

/// The internal roots of the odd-radix codelets, splatted: `c[i] = cos`, `s[i] = +sin` of
/// `2 pi k / p` for the [`ODD_ROOTS`] pairs `(p, k)` = (3,1), (5,1), (5,2), (7,1), (7,2), (7,3).
///
/// The sine is always the positive-angle one, and the direction enters through [`rotate`].
#[derive(Clone, Copy)]
pub struct OddRoots<R> {
    /// The cosines.
    pub c: [R; ODD_ROOTS],
    /// The (positive-angle) sines.
    pub s: [R; ODD_ROOTS],
}

impl<R: GenericVector> OddRoots<R> {
    /// Splat the roots from `roots`, which holds [`ODD_ROOTS`] values `(cos, +sin)` in the
    /// order above (the tail of a Stockham twiddle table, see
    /// [`crate::twiddles::build_stockham`]).
    ///
    /// # Panics
    ///
    /// Panics if `roots` is shorter than [`ODD_ROOTS`].
    #[inline(always)]
    pub fn splat(roots: &[thermite_complex::Complex<R::Element>]) -> Self {
        let r: &[thermite_complex::Complex<R::Element>; ODD_ROOTS] =
            roots[..ODD_ROOTS].try_into().expect("odd-radix root table is short");

        Self {
            c: [
                R::splat(r[0].re),
                R::splat(r[1].re),
                R::splat(r[2].re),
                R::splat(r[3].re),
                R::splat(r[4].re),
                R::splat(r[5].re),
            ],
            s: [
                R::splat(r[0].im),
                R::splat(r[1].im),
                R::splat(r[2].im),
                R::splat(r[3].im),
                R::splat(r[4].im),
                R::splat(r[5].im),
            ],
        }
    }
}

/// `acc + z * c` for a real `c`, fused per part.
#[inline(always)]
fn mac<C: ComplexVector>(acc: C, z: C, c: C::Real) -> C {
    C::from_parts(z.re().mul_adde(c, acc.re()), z.im().mul_adde(c, acc.im()))
}

/// `acc - z * c` for a real `c`, fused per part.
#[inline(always)]
fn nmac<C: ComplexVector>(acc: C, z: C, c: C::Real) -> C {
    C::from_parts(z.re().nmul_adde(c, acc.re()), z.im().nmul_adde(c, acc.im()))
}

/// `z * c` for a real `c`.
#[inline(always)]
fn scale<C: ComplexVector>(z: C, c: C::Real) -> C {
    C::from_parts(z.re() * c, z.im() * c)
}

/// A 3-point DFT across three registers.
///
/// The odd-radix codelets all use the conjugate-pair split: with `s_k = a_k + a_{p-k}` and
/// `d_k = a_k - a_{p-k}`, output pair `(j, p-j)` is `R_j +/- i*sigma*T_j`, where
/// `R_j = a_0 + sum_k cos(2 pi jk/p) s_k` and `T_j = sum_k sin(2 pi jk/p) d_k`. The
/// `i*sigma` factor is [`rotate`], so one root table serves both directions.
#[inline(always)]
pub fn dft3<C: ComplexVector>(a: [C; 3], sign: C::Real, neg_sign: C::Real, k: &OddRoots<C::Real>) -> [C; 3] {
    let s1 = a[1] + a[2];
    let d1 = a[1] - a[2];

    let r1 = mac::<C>(a[0], s1, k.c[0]);
    let t1 = rotate::<C>(scale::<C>(d1, k.s[0]), sign, neg_sign);

    [a[0] + s1, r1 + t1, r1 - t1]
}

/// A 5-point DFT across five registers. See [`dft3`] for the form.
#[inline(always)]
pub fn dft5<C: ComplexVector>(a: [C; 5], sign: C::Real, neg_sign: C::Real, k: &OddRoots<C::Real>) -> [C; 5] {
    let (c1, c2, s1, s2) = (k.c[1], k.c[2], k.s[1], k.s[2]);

    let p1 = a[1] + a[4];
    let p2 = a[2] + a[3];
    let d1 = a[1] - a[4];
    let d2 = a[2] - a[3];

    let r1 = mac::<C>(mac::<C>(a[0], p1, c1), p2, c2);
    let r2 = mac::<C>(mac::<C>(a[0], p1, c2), p2, c1);

    let t1 = rotate::<C>(mac::<C>(scale::<C>(d1, s1), d2, s2), sign, neg_sign);
    let t2 = rotate::<C>(nmac::<C>(scale::<C>(d1, s2), d2, s1), sign, neg_sign);

    [a[0] + p1 + p2, r1 + t1, r2 + t2, r2 - t2, r1 - t1]
}

/// A 7-point DFT across seven registers. See [`dft3`] for the form.
#[inline(always)]
pub fn dft7<C: ComplexVector>(a: [C; 7], sign: C::Real, neg_sign: C::Real, k: &OddRoots<C::Real>) -> [C; 7] {
    let (c1, c2, c3) = (k.c[3], k.c[4], k.c[5]);
    let (s1, s2, s3) = (k.s[3], k.s[4], k.s[5]);

    let p1 = a[1] + a[6];
    let p2 = a[2] + a[5];
    let p3 = a[3] + a[4];
    let d1 = a[1] - a[6];
    let d2 = a[2] - a[5];
    let d3 = a[3] - a[4];

    let r1 = mac::<C>(mac::<C>(mac::<C>(a[0], p1, c1), p2, c2), p3, c3);
    let r2 = mac::<C>(mac::<C>(mac::<C>(a[0], p1, c2), p2, c3), p3, c1);
    let r3 = mac::<C>(mac::<C>(mac::<C>(a[0], p1, c3), p2, c1), p3, c2);

    // sin(2 pi jk/7) for jk mod 7 in 4..6 is the negated sine of 7 - (jk mod 7).
    let t1 = rotate::<C>(mac::<C>(mac::<C>(scale::<C>(d1, s1), d2, s2), d3, s3), sign, neg_sign);
    let t2 = rotate::<C>(nmac::<C>(nmac::<C>(scale::<C>(d1, s2), d2, s3), d3, s1), sign, neg_sign);
    let t3 = rotate::<C>(mac::<C>(nmac::<C>(scale::<C>(d1, s3), d2, s1), d3, s2), sign, neg_sign);

    [a[0] + p1 + p2 + p3, r1 + t1, r2 + t2, r3 + t3, r3 - t3, r2 - t2, r1 - t1]
}

/// A `p`-point DFT for an odd prime `p <= Radix::MAX_PRIME`, across `p` registers: the
/// conjugate-pair form of [`dft3`] with runtime loops, `O(p^2 / 2)` real multiply-adds.
///
/// Reads `x[0..p]`, writes `y[0..p]`, and `sd` is scratch for `p - 1` registers. `roots` holds
/// `(cos, +sin)` of `2 pi k / p` for `k in 1..=(p-1)/2`.
///
/// # Safety
///
/// `x`, `y` and `sd` are valid for `p`, `p` and `p - 1` registers and do not overlap `y`.
/// `roots` is valid for `(p - 1) / 2` values.
#[inline(always)]
pub unsafe fn dft_prime<C: ComplexVector>(
    x: *const C,
    y: *mut C,
    sd: *mut C,
    p: usize,
    roots: *const thermite_complex::Complex<<C::Real as GenericVector>::Element>,
    sign: C::Real,
    neg_sign: C::Real,
) {
    let h = (p - 1) / 2;

    // SAFETY (whole body): every index is below `p` (x, y), `2h = p - 1` (sd) or `h` (roots).
    unsafe {
        let x0 = *x;
        let mut sum = x0;

        let mut k = 1;
        while k <= h {
            let (a, b) = (*x.add(k), *x.add(p - k));
            let s = a + b;
            sum += s;
            *sd.add(2 * k - 2) = s;
            *sd.add(2 * k - 1) = a - b;
            k += 1;
        }

        *y = sum;

        let zero = <C::Real as NumericVector>::ZERO;

        let mut j = 1;
        while j <= h {
            let mut r = x0;
            let mut t = C::from_parts(zero, zero);

            // `e = j*k mod p`, stepped rather than divided.
            let mut e = 0;
            let mut k = 1;
            while k <= h {
                e += j;
                if e >= p {
                    e -= p;
                }

                // sin(2 pi e / p) for e past p/2 is the negated sine of p - e.
                let (idx, neg) = if e <= h { (e, false) } else { (p - e, true) };
                let w = *roots.add(idx - 1);
                let sn = if neg { -w.im } else { w.im };

                r = mac::<C>(r, *sd.add(2 * k - 2), C::Real::splat(w.re));
                t = mac::<C>(t, *sd.add(2 * k - 1), C::Real::splat(sn));

                k += 1;
            }

            let t = rotate::<C>(t, sign, neg_sign);
            *y.add(j) = r + t;
            *y.add(p - j) = r - t;

            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use alloc::vec::Vec;

    use thermite_complex::Complex;

    use crate::Direction;
    use crate::vector_utils::rotation_signs;

    /// The DFTs across registers must agree with the naive DFT of the same values, in both
    /// directions (the inverse is where a mis-signed rotation hides).
    #[test]
    fn small_dfts_match_the_definition() {
        type C = Complex<Vector<f64>>;

        let naive = |x: &[Complex<f64>], dir: Direction| -> Vec<Complex<f64>> {
            let n = x.len();

            (0..n)
                .map(|k| {
                    let mut acc = Complex::new(0.0, 0.0);

                    for (j, xj) in x.iter().enumerate() {
                        let (c, s) = crate::scalar_ref::twiddle(j * k, n, dir);

                        acc.re += xj.re * c - xj.im * s;
                        acc.im += xj.re * s + xj.im * c;
                    }

                    acc
                })
                .collect()
        };

        let lift = |z: Complex<f64>| C::new(Vector::splat(z.re), Vector::splat(z.im));
        let drop = |c: C| Complex::new(c.re.extract::<0>(), c.im.extract::<0>());

        // An asymmetric input. A constant or impulse would let a wrong sign or a swapped
        // output slot pass.
        let x: Vec<Complex<f64>> = (0..8)
            .map(|i| Complex::new((i as f64 * 1.7).sin(), (i as f64 * 0.4).cos()))
            .collect();

        for dir in [Direction::Forward, Direction::Inverse] {
            let (sign, neg_sign) = rotation_signs::<C>(dir);

            // dft2
            let want = naive(&x[..2], dir);
            let got = dft2::<C>([lift(x[0]), lift(x[1])]);
            for (i, w) in want.iter().enumerate() {
                let g = drop(got[i]);
                assert!(
                    (g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12,
                    "dft2 {dir:?} bin {i}"
                );
            }

            // dft4
            let want = naive(&x[..4], dir);
            let got = dft4::<C>([lift(x[0]), lift(x[1]), lift(x[2]), lift(x[3])], sign, neg_sign);
            for (i, w) in want.iter().enumerate() {
                let g = drop(got[i]);
                assert!(
                    (g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12,
                    "dft4 {dir:?} bin {i}: {g:?} vs {w:?}"
                );
            }

            // dft8
            let want = naive(&x, dir);
            let got = dft8::<C>(
                [
                    lift(x[0]),
                    lift(x[1]),
                    lift(x[2]),
                    lift(x[3]),
                    lift(x[4]),
                    lift(x[5]),
                    lift(x[6]),
                    lift(x[7]),
                ],
                sign,
                neg_sign,
            );
            for (i, w) in want.iter().enumerate() {
                let g = drop(got[i]);
                assert!(
                    (g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12,
                    "dft8 {dir:?} bin {i}: {g:?} vs {w:?}"
                );
            }

            // dft16, with cos/sin(pi/8) from the scalar reference's W_16^1 (forward = c - i*s).
            let x16: Vec<Complex<f64>> = (0..16)
                .map(|i| Complex::new((i as f64 * 0.9).cos() - 0.3, (i as f64 * 2.3).sin()))
                .collect();
            let (c8, neg_s8) = crate::scalar_ref::twiddle(1, 16, Direction::Forward);
            let want = naive(&x16, dir);
            let mut a = [lift(x16[0]); 16];
            for (slot, z) in a.iter_mut().zip(&x16) {
                *slot = lift(*z);
            }
            let got = dft16::<C>(a, sign, neg_sign, Vector::splat(c8), Vector::splat(-neg_s8));
            for (i, w) in want.iter().enumerate() {
                let g = drop(got[i]);
                assert!(
                    (g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12,
                    "dft16 {dir:?} bin {i}: {g:?} vs {w:?}"
                );
            }
        }
    }

    /// The generic prime codelet against the naive DFT, every prime it serves, both directions.
    #[test]
    fn prime_dft_matches_the_definition() {
        type C = Complex<Vector<f64>>;

        let lift = |z: (f64, f64)| C::new(Vector::splat(z.0), Vector::splat(z.1));
        let zero = lift((0.0, 0.0));

        for p in [3usize, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
            let roots: Vec<Complex<f64>> = (1..=(p - 1) / 2)
                .map(|k| {
                    let (c, s) = crate::scalar_ref::twiddle(k, p, Direction::Inverse);
                    Complex::new(c, s)
                })
                .collect();

            let x: Vec<(f64, f64)> = (0..p)
                .map(|i| ((i as f64 * 1.3).sin() + 0.2, (i as f64 * 0.7).cos() - 0.1))
                .collect();
            let (re, im): (Vec<f64>, Vec<f64>) = x.iter().copied().unzip();

            for dir in [Direction::Forward, Direction::Inverse] {
                let (sign, neg_sign) = rotation_signs::<C>(dir);
                let (want_re, want_im) = crate::scalar_ref::naive_dft(&re, &im, dir);

                let xs: Vec<C> = x.iter().map(|&z| lift(z)).collect();
                let mut ys = alloc::vec![zero; p];
                let mut sd = alloc::vec![zero; p];

                // SAFETY: the buffers hold `p` registers and `roots` `(p - 1) / 2` values.
                unsafe { dft_prime::<C>(xs.as_ptr(), ys.as_mut_ptr(), sd.as_mut_ptr(), p, roots.as_ptr(), sign, neg_sign) };

                for i in 0..p {
                    let (gr, gi) = (ys[i].re.extract::<0>(), ys[i].im.extract::<0>());
                    assert!(
                        (gr - want_re[i]).abs() < 1e-12 && (gi - want_im[i]).abs() < 1e-12,
                        "dft_prime p={p} {dir:?} bin {i}"
                    );
                }
            }
        }
    }

    /// The odd-radix codelets against the naive DFT, both directions.
    #[test]
    fn odd_dfts_match_the_definition() {
        type C = Complex<Vector<f64>>;

        let lift = |z: (f64, f64)| C::new(Vector::splat(z.0), Vector::splat(z.1));

        let roots: Vec<Complex<f64>> = [(3, 1), (5, 1), (5, 2), (7, 1), (7, 2), (7, 3)]
            .iter()
            .map(|&(p, k)| {
                let (c, s) = crate::scalar_ref::twiddle(k, p, Direction::Inverse);
                Complex::new(c, s)
            })
            .collect();
        let k = OddRoots::<Vector<f64>>::splat(&roots);

        for dir in [Direction::Forward, Direction::Inverse] {
            let (sign, neg_sign) = rotation_signs::<C>(dir);

            for p in [3usize, 5, 7] {
                let x: Vec<(f64, f64)> = (0..p)
                    .map(|i| ((i as f64 * 1.3).sin() + 0.2, (i as f64 * 0.7).cos() - 0.1))
                    .collect();
                let (re, im): (Vec<f64>, Vec<f64>) = x.iter().copied().unzip();
                let (want_re, want_im) = crate::scalar_ref::naive_dft(&re, &im, dir);

                let got: Vec<C> = match p {
                    3 => dft3::<C>([lift(x[0]), lift(x[1]), lift(x[2])], sign, neg_sign, &k).to_vec(),
                    5 => dft5::<C>([lift(x[0]), lift(x[1]), lift(x[2]), lift(x[3]), lift(x[4])], sign, neg_sign, &k)
                        .to_vec(),
                    _ => dft7::<C>(
                        [lift(x[0]), lift(x[1]), lift(x[2]), lift(x[3]), lift(x[4]), lift(x[5]), lift(x[6])],
                        sign,
                        neg_sign,
                        &k,
                    )
                    .to_vec(),
                };

                for i in 0..p {
                    let (gr, gi) = (got[i].re.extract::<0>(), got[i].im.extract::<0>());
                    assert!(
                        (gr - want_re[i]).abs() < 1e-12 && (gi - want_im[i]).abs() < 1e-12,
                        "dft{p} {dir:?} bin {i}: ({gr}, {gi}) vs ({}, {})",
                        want_re[i],
                        want_im[i]
                    );
                }
            }
        }
    }
}
