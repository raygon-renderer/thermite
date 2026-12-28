//! The Farrow structure: a fractional-delay FIR whose taps are polynomials in the delay.

use alloc::vec;
use alloc::vec::Vec;

use num_traits::NumCast;
use thermite::math::ScalarMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::LaneRing;
use super::fractional::{count, read, shortest, split};
use crate::node::SliceNode;

/// The branch filters of a Farrow structure: `TAPS x (degree + 1)` coefficients
/// `$C_{n,m}$` such that the taps for a delay of `$c + \mu$` samples past the first
/// (`$c = (\text{TAPS} - 1) / 2$`, `$\mu \in [-1/2, 1/2]$`) are `$h_n(\mu) = \sum_m C_{n,m}
/// \mu^m$` (C. W. Farrow, "A continuously variable digital delay element", Proc. IEEE
/// ISCAS 1988). Running the `degree + 1` fixed FIRs and combining their outputs by Horner
/// in `$\mu$` gives any delay at the cost of one design. With the centred `$\mu$` every
/// branch is symmetric or antisymmetric, `$C_{T-1-n,m} = (-1)^m C_{n,m}$`.
#[derive(Debug, Clone, PartialEq)]
pub struct FarrowCoefs<E> {
    pub(super) taps: usize,
    pub(super) degree: usize,
    /// Row-major: `c[n * (degree + 1) + m]`.
    pub(super) c: Vec<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> FarrowCoefs<E> {
    /// Lagrange interpolation over `taps` samples as a Farrow structure (degree `taps -
    /// 1`): the exact polynomials of [`lagrange`](super::lagrange) in `$\mu$`.
    #[may_panic]
    pub fn lagrange(taps: usize) -> Self {
        assert!(taps >= 2, "at least two taps");
        let order = taps - 1;
        let pow = taps;
        let centre = E::from_int(order as thermite::LargeInt) / E::from_int(2);
        let mut c = vec![E::ZERO; taps * pow];
        for n in 0..taps {
            // prod_{k != n} (mu + centre - k) / (n - k), expanded in mu (lowest power first).
            let mut poly = vec![E::ZERO; pow];
            poly[0] = E::ONE;
            let mut len = 1;
            for k in 0..taps {
                if k == n {
                    continue;
                }
                let root = centre - E::from_int(k as thermite::LargeInt);
                let scale = E::ONE / (E::from_int(n as thermite::LargeInt) - E::from_int(k as thermite::LargeInt));
                // poly *= (mu + root) * scale.
                let mut j = len;
                while j > 0 {
                    poly[j] = (poly[j - 1] + poly[j] * root) * scale;
                    j -= 1;
                }
                poly[0] = poly[0] * root * scale;
                len += 1;
            }
            c[n * pow..][..pow].copy_from_slice(&poly);
        }
        Self { taps, degree: order, c }
    }

    /// The least-squares Farrow design over `taps` samples with branch polynomials of
    /// `degree`: the coefficients minimizing
    ///
    /// ```math
    /// \int_{-1/2}^{1/2} \int_0^{\omega_p} \Bigl|\sum_{n,m} C_{n,m} \mu^m e^{-j\omega n}
    /// - e^{-j\omega (c + \mu)}\Bigr|^2 d\omega\, d\mu,
    /// ```
    ///
    /// the error of every fractional delay over the band up to `passband` Hz (below
    /// `sample_rate / 2`), unweighted (Farrow's criterion, without his end-point
    /// constraints). The normal equations separate: the Gram matrix is the Kronecker
    /// product of the moment matrix `$\int \mu^{m+m'} d\mu$` and the Toeplitz matrix
    /// `$\int_0^{\omega_p} \cos \omega (n - n') d\omega$`, so `C` is `$K^{-1} B M^{-1}$` with
    /// `$B_{n,m} = \int \mu^m \sin(\omega_p t) / t \, d\mu$`, `$t = n - c - \mu$` (by
    /// Simpson's rule on 2048 intervals, as the integrand is entire). `K` is ill-conditioned
    /// when the band is narrow and the filter long (its eigenvalues are those of the
    /// discrete prolate spheroidal sequences): design in `f64`.
    ///
    /// # Panics
    ///
    /// If `taps < 2` or the passband is not inside `(0, sample_rate / 2]`.
    #[may_panic]
    pub fn least_squares(taps: usize, degree: usize, passband: E, sample_rate: E) -> Self {
        assert!(taps >= 2, "at least two taps");
        let two = E::from_int(2);
        assert!(passband > E::ZERO && passband * two <= sample_rate, "passband out of range");
        let wp = two * E::PI * passband / sample_rate;
        let pow = degree + 1;
        let centre = E::from_int((taps - 1) as thermite::LargeInt) / two;
        let int_e = |n: usize| E::from_int(n as thermite::LargeInt);
        // sin(wp t) / t, wp at t = 0.
        let kernel = |t: E| if t == E::ZERO { wp } else { (wp * t).scalar_sin() / t };
        // K: Toeplitz, K[n][n'] = kernel(n - n').
        let mut k = vec![E::ZERO; taps * taps];
        for i in 0..taps {
            for j in 0..taps {
                let d = if i > j { int_e(i - j) } else { -int_e(j - i) };
                k[i * taps + j] = kernel(d);
            }
        }
        let mut m = moments::<E>(pow);
        // B by Simpson's rule in mu.
        let intervals = 2048;
        let h = E::ONE / int_e(intervals);
        let mut b = vec![E::ZERO; taps * pow];
        for s in 0..=intervals {
            let mu = int_e(s) * h - E::FRAC_1_2;
            let simpson = if s == 0 || s == intervals {
                E::ONE
            } else if s % 2 == 1 {
                E::from_int(4)
            } else {
                two
            };
            let weight = simpson * h / E::from_int(3);
            for n in 0..taps {
                let g = kernel(int_e(n) - centre - mu) * weight;
                let mut p = g;
                for j in 0..pow {
                    b[n * pow + j] = b[n * pow + j] + p;
                    p = p * mu;
                }
            }
        }
        // C = K^-1 B M^-1: solve K X = B column by column, then M C^T = X^T row by row.
        cholesky(&mut k, taps);
        cholesky(&mut m, pow);
        let mut col = vec![E::ZERO; taps];
        for j in 0..pow {
            for n in 0..taps {
                col[n] = b[n * pow + j];
            }
            solve(&k, &mut col, taps);
            for n in 0..taps {
                b[n * pow + j] = col[n];
            }
        }
        for n in 0..taps {
            solve(&m, &mut b[n * pow..][..pow], pow);
        }
        Self { taps, degree, c: b }
    }

    /// Taps per branch.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// The branch polynomials' degree.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// `$C_{n,m}$`.
    #[may_panic]
    pub fn coefficient(&self, n: usize, m: usize) -> E {
        self.c[n * (self.degree + 1) + m]
    }

    /// The taps `$h_n(\mu)$` for the delay `$c + \mu$`.
    #[may_panic]
    pub fn taps_at(&self, mu: E) -> Vec<E> {
        let pow = self.degree + 1;
        (0..self.taps)
            .map(|n| {
                let row = &self.c[n * pow..][..pow];
                row.iter().rev().fold(E::ZERO, |acc, &v| acc * mu + v)
            })
            .collect()
    }
}

/// The `pow x pow` moment matrix `$\int_{-1/2}^{1/2} \mu^{i+j} d\mu$`: `$2^{-s} / (s + 1)$`
/// for even `s = i + j`, 0 for odd.
pub(super) fn moments<E: FloatElement>(pow: usize) -> Vec<E> {
    let two = E::from_int(2);
    let mut m = vec![E::ZERO; pow * pow];
    for i in 0..pow {
        for j in 0..pow {
            let s = i + j;
            if s % 2 == 0 {
                let mut v = E::ONE / E::from_int((s + 1) as thermite::LargeInt);
                for _ in 0..s {
                    v = v / two;
                }
                m[i * pow + j] = v;
            }
        }
    }
    m
}

/// Cholesky factorization in place (lower triangle) of a symmetric positive definite
/// `n x n` matrix.
pub(super) fn cholesky<E: FloatElement + ScalarMath>(a: &mut [E], n: usize) {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d = d - a[j * n + k] * a[j * n + k];
        }
        let d = d.scalar_sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s = s - a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
}

/// Solves `L L^T x = b` in place with the factor from [`cholesky`].
pub(super) fn solve<E: FloatElement>(l: &[E], b: &mut [E], n: usize) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s = s - l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s = s - l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// Variable fractional delay by a Farrow structure over `TAPS` samples with branch
/// polynomials of `POW - 1` degree (coefficients from [`FarrowCoefs`]), each lane at its
/// own `delay` (samples), clamped to `(TAPS - 2) / 2 ..= max`. Per sample: `POW` dot
/// products of `TAPS` (the branch outputs), then Horner in the lane's `$\mu$`.
pub struct TapFarrow<V, const TAPS: usize, const POW: usize> {
    ring: LaneRing,
    c: [[V; POW]; TAPS],
    /// Delay per lane, in samples.
    pub delay: V,
    lo: V,
    hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, const TAPS: usize, const POW: usize> TapFarrow<V, TAPS, POW> {
    /// A tap reaching back up to `max_samples` with branch filters `coefs`, starting at
    /// the shortest delay.
    ///
    /// # Panics
    ///
    /// If `coefs` is not `TAPS` taps of degree `POW - 1`.
    // RULE ZERO: construction only; splats the coefficients once.
    #[may_panic]
    pub fn new(coefs: &FarrowCoefs<V::Element>, max_samples: usize) -> Self {
        assert!(coefs.taps == TAPS && coefs.degree + 1 == POW, "coefficients do not match the tap");
        let mut c = [[V::ZERO; POW]; TAPS];
        for (n, row) in c.iter_mut().enumerate() {
            for (m, v) in row.iter_mut().enumerate() {
                *v = V::splat(coefs.c[n * POW + m]);
            }
        }
        let lo = shortest::<V>(TAPS);
        let (ring, max_samples) = LaneRing::for_delay(max_samples, TAPS + 1, TAPS);
        Self {
            ring,
            c,
            delay: lo,
            lo,
            hi: count::<V>(max_samples).max(lo),
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, const TAPS: usize, const POW: usize> SliceNode<V> for TapFarrow<V, TAPS, POW>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    const LATENCY: usize = 1;
    const FMA_OPS: usize = TAPS * POW + POW;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.len::<V>()
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.ring.len::<V>(), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // SAFETY: `buf` holds the ring, per this function's contract.
        unsafe { self.ring.push_unchecked::<V>(buf, x) };
        let (skip, local) = split(self.delay.max(self.lo).min(self.hi), TAPS);
        let mu = local - count::<V>(TAPS - 1) * V::HALF;
        // SAFETY: `buf` holds the ring, as above, and the ring reaches `TAPS` samples.
        let y = unsafe { read::<V, TAPS>(&self.ring, buf, skip) };
        let mut out = V::ZERO;
        let mut m = POW;
        while m > 0 {
            m -= 1;
            let mut branch = V::ZERO;
            let mut n = 0;
            while n < TAPS {
                branch = self.c[n][m].mul_adde(y[TAPS - 1 - n], branch);
                n += 1;
            }
            out = out.mul_adde(mu, branch);
        }
        out
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
    }
}
