//! The chirp-z transform ([`Czt`]) on spirals, arcs and frequency bands ([`Contour`]),
//! with exactly reduced chirp phases ([`Turns`]).

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Neg;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use crate::conv::FftBackend;

/// Largest denominator of a [`Turns::Ratio`]: `$2^{62}$`, so the reduction modulo twice
/// the denominator fits in `u128` products.
pub const MAX_TURNS_DENOMINATOR: u64 = 1 << 62;

/// An angle in turns (one turn is `$2\pi$` radians), in a form whose integer multiples
/// reduce exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Turns<E> {
    /// `num / den` turns, exactly, with `den` in `1..=`[`MAX_TURNS_DENOMINATOR`].
    Ratio(i64, u64),
    /// `hi + lo` turns (a double-word value, `lo` usually zero), taken as exact.
    Float(E, E),
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Turns<E> {
    /// `num / den` turns.
    ///
    /// # Panics
    ///
    /// If `den` is zero or above [`MAX_TURNS_DENOMINATOR`].
    #[may_panic]
    pub fn ratio(num: i64, den: u64) -> Self {
        assert!(
            (1..=MAX_TURNS_DENOMINATOR).contains(&den),
            "turns denominator must be in 1..=2^62"
        );
        Self::Ratio(num, den)
    }

    /// `t` turns.
    pub fn new(t: E) -> Self {
        Self::Float(t, E::ZERO)
    }

    /// `theta` radians, as the double-word quotient `$\theta / 2\pi$` (with `$2\pi$` held
    /// as two words from `PI` and `PI_MINUS_3`). The quotient is good to about 6 bits
    /// beyond one rounding. A [`Ratio`](Self::Ratio) or an exact float number of turns is
    /// better where the angle is known in that form.
    pub fn from_radians(theta: E) -> Self {
        let two = E::from_int(2);
        let hi = E::PI * two;
        // pi = PI + ((3 - PI) + (pi - 3)); `3 - PI` is exact (Sterbenz).
        let lo = ((E::from_int(3) - E::PI) + E::PI_MINUS_3) * two;
        let (q, ql) = dw_div((theta, E::ZERO), (hi, lo));
        Self::Float(q, ql)
    }

    /// The fractional part of `self * p / 2` turns, in `[-1/2, 1/2]`.
    #[may_panic]
    fn half_times(self, p: i128) -> E {
        match self {
            Self::Ratio(num, den) => {
                assert!(
                    (1..=MAX_TURNS_DENOMINATOR).contains(&den),
                    "turns denominator must be in 1..=2^62"
                );
                let m = 2 * den as u128;
                let a = (num as i128).rem_euclid(m as i128) as u128;
                let b = p.rem_euclid(m as i128) as u128;
                // a, b < 2^63, so the product fits.
                let r = a * b % m;
                if r > den as u128 {
                    -(uint_to_e::<E>(m - r) / uint_to_e::<E>(m))
                } else {
                    uint_to_e::<E>(r) / uint_to_e::<E>(m)
                }
            }
            Self::Float(hi, lo) => {
                let p_abs = p.unsigned_abs();
                let f = reduce(frac_times(hi * E::FRAC_1_2, p_abs) + frac_times(lo * E::FRAC_1_2, p_abs));
                if p < 0 { -f } else { f }
            }
        }
    }
}

#[thermite::no_panic_all]
impl<E: Neg<Output = E>> Neg for Turns<E> {
    type Output = Self;

    fn neg(self) -> Self {
        match self {
            Self::Ratio(num, den) => Self::Ratio(-num, den),
            Self::Float(hi, lo) => Self::Float(-hi, -lo),
        }
    }
}

/// A nonzero complex number `$r e^{2\pi i t}$`, radius and angle in turns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Polar<E> {
    /// The modulus `r`, positive and finite.
    pub radius: E,
    /// The argument `t`.
    pub angle: Turns<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Polar<E> {
    /// `$r e^{2\pi i t}$`.
    ///
    /// # Panics
    ///
    /// If `radius` is not positive and finite.
    #[may_panic]
    pub fn new(radius: E, angle: Turns<E>) -> Self {
        assert!(
            radius > E::ZERO && radius < E::ONE / E::ZERO,
            "radius must be positive and finite"
        );
        Self { radius, angle }
    }

    /// `$e^{2\pi i t}$`.
    pub fn unit(angle: Turns<E>) -> Self {
        Self { radius: E::ONE, angle }
    }

    /// `$z^{p/2} = r^{p/2} e^{\pi i t p}$` as (real, imaginary), with the phase reduced
    /// exactly (see [`Czt`]'s accuracy notes). With `$p = k^2$` this is the chirp sample
    /// `$W^{k^2/2}$`.
    ///
    /// # Panics
    ///
    /// If `$|p| \ge 2^{64}$`.
    #[may_panic]
    pub fn pow_half(&self, p: i128) -> (E, E) {
        assert!(p.unsigned_abs() < 1 << 64, "pow_half exponent must be below 2^64 in magnitude");
        let (log, turns) = half_power(ln_radius(self.radius), self.angle, p);
        cart(log, turns)
    }
}

/// The spiral `$z_k = A W^{-k}$` of a chirp-z transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contour<E> {
    /// The first point `A`.
    pub start: Polar<E>,
    /// The ratio `W` between consecutive points, inverted: `$z_{k+1} = z_k / W$`. `$|W| > 1$`
    /// spirals inward, `$|W| < 1$` outward.
    pub ratio: Polar<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Contour<E> {
    /// The spiral `$z_k = A W^{-k}$`.
    pub fn new(start: Polar<E>, ratio: Polar<E>) -> Self {
        Self { start, ratio }
    }

    /// The `m`-point DFT: `A = 1`, `$W = e^{-2\pi i / m}$`, so `$X_k = \sum_j x_j e^{-2\pi i
    /// jk/m}$` (the input aliased modulo `m` when it is longer, zero padded when shorter).
    ///
    /// # Panics
    ///
    /// If `m` is zero.
    #[may_panic]
    pub fn dft(m: usize) -> Self {
        assert!(m >= 1, "DFT length must be positive");
        Self::arc(Turns::Ratio(0, 1), Turns::ratio(1, m as u64))
    }

    /// Points `$z_k = e^{2\pi i (s + k \Delta)}$` on the unit circle, from `start` turns
    /// `s` in steps of `step` turns `$\Delta$` (counterclockwise for positive steps).
    pub fn arc(start: Turns<E>, step: Turns<E>) -> Self {
        Self { start: Polar::unit(start), ratio: Polar::unit(-step) }
    }

    /// The zoom FFT of `scipy.signal.ZoomFFT`: `m` DFT points on the band `[f1, f2)` for
    /// sample rate `fs`, at frequencies `$f_1 + j (f_2 - f_1) / m$`, or `$f_1 + j (f_2 -
    /// f_1) / (m - 1)$` with `endpoint` (so the last point is `f2`). One point (`m = 1`)
    /// is `f1` either way (scipy divides by zero there).`zoom(m, 0, fs, fs, false)` is
    /// the `m`-point DFT, as is scipy's default `fs = 2` with `f2 = 2`.
    ///
    /// The angles `$f_1 / f_s$` and the step are formed as double-word quotients, so the
    /// chirp phase stays exact to about `$\epsilon^2 k^2$` turns.
    ///
    /// # Panics
    ///
    /// If `m` is zero or `fs` is not positive and finite.
    #[may_panic]
    pub fn zoom(m: usize, f1: E, f2: E, fs: E, endpoint: bool) -> Self {
        assert!(m >= 1, "zoom length must be positive");
        assert!(fs > E::ZERO && fs < E::ONE / E::ZERO, "sample rate must be positive and finite");
        let start = dw_div((f1, E::ZERO), (fs, E::ZERO));
        let steps = if endpoint { m - 1 } else { m };
        let step = if steps == 0 {
            (E::ZERO, E::ZERO)
        } else {
            let d = uint_to_e::<E>(steps as u128);
            let den = (fs * d, fs.mul_add(d, -(fs * d)));
            dw_div(two_diff(f2, f1), den)
        };
        Self::arc(Turns::Float(start.0, start.1), Turns::Float(step.0, step.1))
    }

    /// The point `$z_k = A W^{-k}$` as (real, imaginary).
    // `half_times` asserts the turns denominator.
    #[may_panic]
    pub fn point(&self, k: usize) -> (E, E) {
        let k = k as i128;
        let (la, ta) = half_power(ln_radius(self.start.radius), self.start.angle, 2);
        let (lw, tw) = half_power(ln_radius(self.ratio.radius), self.ratio.angle, -2 * k);
        cart(la + lw, reduce(ta + tw))
    }
}

/// A planned chirp-z transform of `n` complex samples to `m` points on a [`Contour`],
/// over a real FFT backend of even length `L >= n + m - 1` ([`czt_fft_len`] gives the
/// smallest power of two).
///
/// The transform is the z-transform at the points `$z_k = A W^{-k}$`,
///
/// ```math
/// X_k = \sum_{j=0}^{n-1} x_j z_k^{-j} = \sum_{j=0}^{n-1} x_j A^{-j} W^{jk}, \quad k < m,
/// ```
///
/// computed by Bluestein's identity `$jk = (j^2 + k^2 - (k - j)^2) / 2$`, which turns the
/// sum into a convolution with the chirp `$W^{-d^2/2}$` (L. R. Rabiner, R. W. Schafer and
/// C. M. Rader, "The chirp z-transform algorithm and its application", Bell System
/// Technical Journal 48(5), 1969; L. I. Bluestein, "A linear filtering approach to the
/// computation of discrete Fourier transform", IEEE Trans. Audio Electroacoust. 18(4),
/// 1970):
///
/// ```math
/// X_k = W^{k^2/2} \sum_{j} \big(x_j A^{-j} W^{j^2/2}\big)\, W^{-(k-j)^2/2}.
/// ```
///
/// The plan holds the pre-chirp, the post-chirp and the spectrum of the chirp kernel.
/// Each call costs two forward and two inverse real FFTs of length `L` (one complex FFT
/// each way). A [`Contour::dft`] contour gives an `m`-point DFT of any length on any FFT
/// size, [`Contour::zoom`] gives the DFT on a frequency band (the zoom FFT), and
/// [`Contour::new`] takes any spiral. The conventions (`$z_k = A W^{-k}$`, `$X_k = \sum
/// x_j z_k^{-j}$`) and the zoom parameters are those of `scipy.signal.czt` and
/// `scipy.signal.ZoomFFT` (BSD-3-Clause).
///
/// # Accuracy
///
/// The chirps are where a careless CZT loses accuracy: the phase of `$W^{k^2/2}$` grows
/// like `$k^2$`, so an angle rounded before the multiplication by `$k^2$` (as in
/// `scipy.signal.czt` for an explicit `w`, or `ZoomFFT`) has an error that grows like
/// `$\epsilon k^2$`. Here angles are held in turns ([`Turns`]) and the products are
/// reduced exactly:
/// - A rational angle [`Turns::Ratio`] (`p / q` turns, as in [`Contour::dft`]) reduces
///   `$p k^2 \bmod 2q$` in integers before one `$\sin\pi$` / `$\cos\pi$`: the phase is
///   correct to a few ulps for every `k`.
/// - A float angle [`Turns::Float`] (`hi + lo` turns) has `$k^2$` split into 16-bit
///   chunks. Each partial product is formed exactly (an FMA residual) and only its
///   fractional part is kept, so the reduced phase is again correct to a few ulps of a
///   turn for every `k`. What remains is the representation of the angle itself: an angle
///   that `hi + lo` does not hold exactly is off by `$\delta$` turns, and the chirp phase by
///   `$\delta k^2 / 2$`. [`Contour::zoom`] forms its angles as double-word quotients
///   (`$\delta \approx \epsilon^2 |t|$`), [`Turns::from_radians`] divides by a
///   double-word `$2\pi$` (`$\delta$` about `$2^{-6} \epsilon |t|$`, limited by the
///   constant).
/// - Off the unit circle the magnitude `$|W|^{k^2/2}$` is `exp` of `$\tfrac{k^2}{2}
///   \ln|W|$`, with relative error about `$\epsilon (1 + \tfrac{k^2}{2} |\ln|W||)$` (the
///   conditioning of `exp`), and it overflows or underflows once `$\tfrac{\max(n, m)^2}{2}
///   |\ln|W||$` passes the exponent range (about 88 in `f32`, 709 in `f64`): keep spirals
///   close to the unit circle, or split the contour (Rabiner, Schafer and Rader).
///
/// The convolution itself has the error of an FFT convolution, about `$\epsilon \log_2 L$`
/// relative to `$\lVert V \rVert_\infty \lVert y \rVert_2$` (`V` the kernel's spectrum, `y`
/// the pre-chirped input) in every bin: the dynamic range of a zoomed spectrum is set by
/// the strongest component of the whole input, not by the band.
pub struct Czt<E, F> {
    n: usize,
    m: usize,
    fft: F,
    /// `$A^{-j} W^{j^2/2}$`, `j < n`.
    pre: (Vec<E>, Vec<E>),
    /// `$W^{k^2/2}$`, `k < m`.
    post: (Vec<E>, Vec<E>),
    /// All `L` bins of the kernel's spectrum, scaled by `1 / (2L)`.
    kernel: (Vec<E>, Vec<E>),
    time: (Vec<E>, Vec<E>),
    spec_a: (Vec<E>, Vec<E>),
    spec_b: (Vec<E>, Vec<E>),
}

/// The smallest power of two (at least 2) that holds the linear convolution of a
/// chirp-z transform of `n` samples to `m` points: `n + m - 1` rounded up.
#[thermite::no_panic]
pub fn czt_fft_len(n: usize, m: usize) -> usize {
    (n + m - 1).max(2).next_power_of_two()
}

impl<E: FloatElement + ScalarMath, F: FftBackend<E>> Czt<E, F> {
    /// Plans the transform of `n` samples to the first `m` points of `contour` on `fft`.
    ///
    /// # Panics
    ///
    /// If `n` or `m` is zero or not below `$2^{31}$`, or `fft.len()` is odd or below `n + m
    /// - 1`.
    pub fn new(n: usize, m: usize, contour: Contour<E>, mut fft: F) -> Self {
        assert!(n >= 1 && m >= 1, "CZT lengths must be positive");
        assert!(n < 1 << 31 && m < 1 << 31, "CZT lengths must be below 2^31");
        let l = fft.len();
        assert!(
            l.is_multiple_of(2) && l >= n + m - 1,
            "FFT length must be even and at least n + m - 1"
        );
        let la = ln_radius(contour.start.radius);
        let lw = ln_radius(contour.ratio.radius);
        let (alpha, omega) = (contour.start.angle, contour.ratio.angle);

        let mut pre = (vec![E::ZERO; n], vec![E::ZERO; n]);
        for j in 0..n {
            let ji = j as i128;
            let (l1, t1) = half_power(la, alpha, -2 * ji);
            let (l2, t2) = half_power(lw, omega, ji * ji);
            (pre.0[j], pre.1[j]) = cart(l1 + l2, reduce(t1 + t2));
        }
        let mut post = (vec![E::ZERO; m], vec![E::ZERO; m]);
        for k in 0..m {
            let ki = k as i128;
            let (lg, t) = half_power(lw, omega, ki * ki);
            (post.0[k], post.1[k]) = cart(lg, t);
        }

        // Kernel v_d = W^{-d^2/2} for d in -(n-1)..m, at index d mod L.
        let mut time = (vec![E::ZERO; l], vec![E::ZERO; l]);
        let chirp = |d: usize| {
            let di = d as i128;
            let (lg, t) = half_power(lw, omega, -di * di);
            cart(lg, t)
        };
        for d in 0..m {
            (time.0[d], time.1[d]) = chirp(d);
        }
        for d in 1..n {
            (time.0[l - d], time.1[l - d]) = chirp(d);
        }
        let h = l / 2;
        let mut spec_a = (vec![E::ZERO; h + 1], vec![E::ZERO; h + 1]);
        let mut spec_b = (vec![E::ZERO; h + 1], vec![E::ZERO; h + 1]);
        fft.forward(&time.0, &mut spec_a.0, &mut spec_a.1);
        fft.forward(&time.1, &mut spec_b.0, &mut spec_b.1);
        let scale = E::ONE / uint_to_e::<E>(2 * l as u128);
        let mut kernel = (vec![E::ZERO; l], vec![E::ZERO; l]);
        for k in 0..=h {
            let (pr, pi, qr, qi) = (spec_a.0[k], spec_a.1[k], spec_b.0[k], spec_b.1[k]);
            // V = P + i Q, the upper half from Hermitian symmetry of P and Q.
            kernel.0[k] = (pr - qi) * scale;
            kernel.1[k] = (pi + qr) * scale;
            if k != 0 && k != h {
                kernel.0[l - k] = (pr + qi) * scale;
                kernel.1[l - k] = (qr - pi) * scale;
            }
        }
        Self { n, m, fft, pre, post, kernel, time, spec_a, spec_b }
    }

    /// Plans the `m`-point DFT of `n` samples ([`Contour::dft`]).
    pub fn dft(n: usize, m: usize, fft: F) -> Self {
        Self::new(n, m, Contour::dft(m), fft)
    }

    /// Input length `n`.
    pub fn input_len(&self) -> usize {
        self.n
    }

    /// Output length `m`.
    pub fn output_len(&self) -> usize {
        self.m
    }

    /// The FFT backend.
    pub fn fft(&self) -> &F {
        &self.fft
    }

    /// `$X_k$`, `k < m`, of the complex input `x_re + i x_im` (`n` samples each) into
    /// `out_re`, `out_im` (`m` each).
    ///
    /// # Panics
    ///
    /// If a slice length differs from `n` or `m`.
    pub fn transform(&mut self, x_re: &[E], x_im: &[E], out_re: &mut [E], out_im: &mut [E]) {
        assert!(x_re.len() == self.n && x_im.len() == self.n, "CZT input length must be n");
        let (yr, yi) = (&mut self.time.0[..self.n], &mut self.time.1[..self.n]);
        for ((((yr, yi), (&xr, &xi)), &pr), &pi) in yr
            .iter_mut()
            .zip(yi.iter_mut())
            .zip(x_re.iter().zip(x_im))
            .zip(&self.pre.0)
            .zip(&self.pre.1)
        {
            *yr = xr.mul_sube(pr, xi * pi);
            *yi = xr.mul_adde(pi, xi * pr);
        }
        self.convolve(out_re, out_im);
    }

    /// `$X_k$`, `k < m`, of the real input `x` (`n` samples) into `out_re`, `out_im`
    /// (`m` each).
    ///
    /// # Panics
    ///
    /// If a slice length differs from `n` or `m`.
    pub fn transform_real(&mut self, x: &[E], out_re: &mut [E], out_im: &mut [E]) {
        assert!(x.len() == self.n, "CZT input length must be n");
        let (yr, yi) = (&mut self.time.0[..self.n], &mut self.time.1[..self.n]);
        for ((((yr, yi), &x), &pr), &pi) in yr.iter_mut().zip(yi.iter_mut()).zip(x).zip(&self.pre.0).zip(&self.pre.1) {
            *yr = x * pr;
            *yi = x * pi;
        }
        self.convolve(out_re, out_im);
    }

    /// The chirp convolution of the pre-chirped input in `time[..n]`, and the post-chirp.
    fn convolve(&mut self, out_re: &mut [E], out_im: &mut [E]) {
        assert!(out_re.len() == self.m && out_im.len() == self.m, "CZT output length must be m");
        let l = self.kernel.0.len();
        let h = l / 2;
        self.time.0[self.n..].fill(E::ZERO);
        self.time.1[self.n..].fill(E::ZERO);
        let (a, b) = (&mut self.spec_a, &mut self.spec_b);
        self.fft.forward(&self.time.0, &mut a.0, &mut a.1);
        self.fft.forward(&self.time.1, &mut b.0, &mut b.1);
        // Sliced to their used lengths so the loop's indexing needs no bounds checks.
        let (vr, vi) = (&self.kernel.0[..l], &self.kernel.1[..l]);
        let (a0, a1, b0, b1) = (&mut a.0[..=h], &mut a.1[..=h], &mut b.0[..=h], &mut b.1[..=h]);
        for k in 0..=h {
            let j = if k == 0 { 0 } else { l - k };
            let (ar, ai, br, bi) = (a0[k], a1[k], b0[k], b1[k]);
            // Y = A + i B at k and at L - k (A, B Hermitian).
            let (ykr, yki) = (ar - bi, ai + br);
            let (yjr, yji) = (ar + bi, br - ai);
            let (gkr, gki) = cmul(ykr, yki, vr[k], vi[k]);
            let (gjr, gji) = cmul(yjr, yji, vr[j], vi[j]);
            // Real output: the Hermitian part G_k + conj(G_j) (the 1/2 is in V).
            // Imaginary output: -i times the anti-Hermitian part G_k - conj(G_j).
            (a0[k], a1[k]) = (gkr + gjr, gki - gji);
            (b0[k], b1[k]) = (gki + gji, gjr - gkr);
        }
        self.fft.inverse(&a.0, &a.1, &mut self.time.0);
        self.fft.inverse(&b.0, &b.1, &mut self.time.1);
        for ((((or, oi), &gr), &gi), (&pr, &pi)) in out_re
            .iter_mut()
            .zip(out_im.iter_mut())
            .zip(&self.time.0)
            .zip(&self.time.1)
            .zip(self.post.0.iter().zip(&self.post.1))
        {
            (*or, *oi) = cmul(gr, gi, pr, pi);
        }
    }
}

#[inline(always)]
#[thermite::no_panic]
fn cmul<E: FloatElement>(ar: E, ai: E, br: E, bi: E) -> (E, E) {
    (ar.mul_sube(br, ai * bi), ar.mul_adde(bi, ai * br))
}

/// `x` minus the nearest integer: exact, in `[-1/2, 1/2]`.
#[inline(always)]
#[thermite::no_panic]
fn reduce<E: FloatElement>(x: E) -> E {
    x - <E as FloatElement>::round(x)
}

#[inline(always)]
#[thermite::no_panic]
fn ln_radius<E: FloatElement + ScalarMath>(r: E) -> E {
    if r == E::ONE { E::ZERO } else { r.scalar_ln() }
}

/// `$\ln |z^{p/2}|$` and `$\arg z^{p/2}$` in turns (reduced) for `$z = e^{\ln r} e^{2\pi i
/// t}$`.
#[inline(always)]
fn half_power<E: FloatElement + ScalarMath>(ln_r: E, angle: Turns<E>, p: i128) -> (E, E) {
    let log = if ln_r == E::ZERO {
        E::ZERO
    } else {
        let pe = uint_to_e::<E>(p.unsigned_abs()) * E::FRAC_1_2;
        if p < 0 { -(ln_r * pe) } else { ln_r * pe }
    };
    (log, angle.half_times(p))
}

/// `$e^{\text{log}} e^{2\pi i t}$` as (real, imaginary), for `t` in `[-1, 1]`.
#[inline(always)]
#[thermite::no_panic]
fn cart<E: FloatElement + ScalarMath>(log: E, turns: E) -> (E, E) {
    let (s, c) = (turns + turns).scalar_sincos_pi();
    if log == E::ZERO {
        (c, s)
    } else {
        let mag = log.scalar_exp();
        (mag * c, mag * s)
    }
}

/// The fractional part of `t p` (in `[-1/2, 1/2]`) for an integer `p` below `$2^{64}$`:
/// `p` is split into 16-bit chunks `c_i`, each product `$t 2^{16 i} c_i$` is formed
/// exactly as a rounded value plus its FMA residual, and only the fractional parts of
/// those are summed. The error is a few ulps of one half, whatever `p`.
#[thermite::no_panic]
fn frac_times<E: FloatElement>(t: E, mut p: u128) -> E {
    let chunk = E::from_int(1 << 16);
    let mut s = reduce(t);
    let mut acc = E::ZERO;
    while p != 0 {
        let c = E::from_int((p & 0xFFFF) as thermite::LargeInt);
        let hi = s * c;
        let lo = s.mul_add(c, -hi);
        acc = reduce(acc + reduce(hi));
        acc = reduce(acc + reduce(lo));
        s = s * chunk;
        p >>= 16;
    }
    acc
}

/// `u` in `E`, correct to within an ulp or two (21-bit chunks, each exact).
#[thermite::no_panic]
fn uint_to_e<E: FloatElement>(u: u128) -> E {
    const BITS: u32 = 21;
    let top = (128 - u.leading_zeros()).div_ceil(BITS);
    let step = E::from_int(1 << BITS);
    let mut acc = E::ZERO;
    for i in (0..top).rev() {
        let c = ((u >> (i * BITS)) & ((1 << BITS) - 1)) as thermite::LargeInt;
        acc = acc * step + E::from_int(c);
    }
    acc
}

/// `a - b` as an exact (rounded, error) pair (Knuth's 2Sum).
#[inline(always)]
#[thermite::no_panic]
fn two_diff<E: FloatElement>(a: E, b: E) -> (E, E) {
    let s = a - b;
    let bb = s - a;
    (s, (a - (s - bb)) - (b + bb))
}

/// The double-word quotient `n / d` of double-word values, good to about `$\epsilon^2$`
/// relative.
#[inline(always)]
#[thermite::no_panic]
fn dw_div<E: FloatElement>(n: (E, E), d: (E, E)) -> (E, E) {
    let q = n.0 / d.0;
    // n.0 - q d.0 exactly (the residual of a correctly rounded quotient is representable).
    let r = (-q).mul_add(d.0, n.0);
    let r = (r + n.1) - q * d.1;
    (q, r / d.0)
}
