//! Classic IIR filter designs (Butterworth, Chebyshev types I and II, Bessel) as cascades of
//! state-variable sections.
//!
//! A design starts from the analog lowpass prototype (cutoff 1 rad/s), moves it to the
//! requested band with the standard frequency transforms, and maps it to the digital
//! domain by the bilinear transform with the band edges prewarped, as `scipy.signal`'s
//! `iirfilter` does. Instead of factoring the result into direct-form biquads, every
//! conjugate pole pair becomes one [`Svf`] section straight from its analog form
//! `$s^2 + k \omega_0 s + \omega_0^2$`: in units where the bilinear transform is `$s =
//! (1 - z^{-1}) / (1 + z^{-1})$` (analog frequency `$\tan(\omega / 2)$`), the SVF's
//! integrator gain is `$g = \omega_0$` and its damping is `k`. Nothing passes through
//! digital pole positions, so low cutoffs keep their precision (direct-form coefficients
//! put the poles within rounding of `z = 1`). An odd lowpass or highpass order adds one
//! [`FirstOrder`] section.
//!
//! Every value is per lane: lanes can hold different cutoffs (or ripples) of the same
//! family, band type and order.

use alloc::vec::Vec;

use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

use crate::filter::{Bin, BiquadCoefs, FirstOrder, FirstOrderCoefs, FrequencyResponse, GroupDelay, Svf, SvfCoefs};
use crate::node::{Node, Settle};
use thermite::math::policy::Policy;

mod order;

pub use order::{Edges, Order, butterworth_order, chebyshev1_order, chebyshev2_order};

/// The band a design passes, with edges in Hz (below half the sample rate).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Band<V> {
    /// Passes below the cutoff.
    Lowpass(V),
    /// Passes above the cutoff.
    Highpass(V),
    /// Passes between the two edges (`low < high`).
    Bandpass(V, V),
    /// Stops between the two edges (`low < high`).
    Bandstop(V, V),
}

/// A designed filter: second-order [`SvfCoefs`] sections and, for odd lowpass and
/// highpass orders, one first-order section, applied in series.
#[derive(Debug, Clone)]
pub struct SvfCascade<V> {
    /// Second-order sections, lowest Q first.
    pub sections: Vec<SvfCoefs<V>>,
    /// The first-order section of an odd order.
    pub first: Option<FirstOrderCoefs<V>>,
}

#[thermite::no_panic_all]
impl<V: FloatVector> SvfCascade<V> {
    /// The cascade as a filter at rest.
    // RULE ZERO: construction only; copies coefficients into filter state.
    #[may_panic]
    pub fn filter(&self) -> Cascade<V> {
        Cascade {
            sections: self.sections.iter().map(|c| Svf::new(*c)).collect(),
            first: self.first.map(FirstOrder::new),
        }
    }

    /// The cascade as direct-form second-order sections (scipy's `sos`, normalized
    /// `$a_0 = 1$`): the first-order section (if any) first, as a biquad with `$b_2 = a_2 =
    /// 0$`, then each SVF section by [`SvfCoefs::to_biquad`]. Every section keeps its own
    /// gain (scipy puts the whole gain in the first section). For interop: near DC the
    /// direct form loses its poles to rounding, so run the cascade itself.
    // RULE ZERO: one-shot conversion; a negation and a copy per section.
    #[may_panic]
    pub fn to_sos(&self) -> Vec<BiquadCoefs<V>> {
        let mut out = Vec::with_capacity(self.sections.len() + 1);
        if let Some(f) = &self.first {
            out.push(BiquadCoefs {
                a1: -f.p,
                a2: V::ZERO,
                b0: f.b0,
                b1: f.b1,
                b2: V::ZERO,
            });
        }
        for s in &self.sections {
            out.push(s.to_biquad());
        }
        out
    }
}

/// A digital filter's zeros, poles and gain: `$H(z) = K \prod (z - z_i) / \prod (z - p_i)$`.
#[derive(Debug, Clone)]
pub struct Zpk<V> {
    /// The zeros (conjugate pairs listed together), each lane its own filter's.
    pub zeros: Vec<Complex<V>>,
    /// The poles, in the same order of sections as the zeros.
    pub poles: Vec<Complex<V>>,
    /// The gain `K`.
    pub gain: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue> SvfCascade<V> {
    /// The cascade's zeros, poles and gain. Each SVF section's roots come from its analog
    /// form (`$s'^2 + k s' + 1$` and `$n_2 s'^2 + n_1 s' + n_0$`, `$s' = s / g$`) through
    /// `$z = (1 + g s') / (1 - g s')$`, so no polynomial in `z` is solved and poles near
    /// `z = 1` keep their precision. An analog zero at infinity lands at `z = -1`.
    // RULE ZERO: one-shot analysis, a few dozen vector ops per section. Move into a
    // dispatched helper if it grows.
    #[may_panic]
    pub fn zpk(&self) -> Zpk<V> {
        let mut out = Zpk {
            zeros: Vec::new(),
            poles: Vec::new(),
            gain: V::ONE,
        };
        if let Some(f) = &self.first {
            out.zeros.push(Complex::real(-(f.b1 / f.b0)));
            out.poles.push(Complex::real(f.p));
            out.gain *= f.b0;
        }
        let to_z = |s: Complex<V>, g: V| (Complex::real(V::ONE) + s * g) / (Complex::real(V::ONE) - s * g);
        for c in &self.sections {
            let [p1, p2] = roots(V::ONE, c.k, V::ONE);
            out.poles.push(to_z(p1, c.g));
            out.poles.push(to_z(p2, c.g));
            let (n2, n1, n0) = (c.m0, c.m0 * c.k + c.m1, c.m0 + c.m2);
            let [z1, z2] = roots(n2, n1, n0);
            // n2 = 0: one zero at -n0 / n1 and one at infinity. n1 = 0 too: both at infinity.
            let lin = Complex::real(-(n0 / n1));
            let minus_one = Complex::real(-V::ONE);
            let (deg2, deg1) = (n2.cmp_ne(V::ZERO), n1.cmp_ne(V::ZERO));
            let pick = |m: V::Mask, a: Complex<V>, b: Complex<V>| Complex {
                re: m.select(a.re, b.re),
                im: m.select(a.im, b.im),
            };
            let z1 = pick(deg2, to_z(z1, c.g), pick(deg1, to_z(lin, c.g), minus_one));
            let z2 = pick(deg2, to_z(z2, c.g), minus_one);
            out.zeros.push(z1);
            out.zeros.push(z2);
            out.gain *= c.to_biquad().b0;
        }
        out
    }
}

/// The roots of `$a x^2 + b x + c$` (real coefficients, `a != 0` where used): a conjugate
/// pair for a negative discriminant, otherwise the larger-magnitude real root
/// `$-(b + \mathrm{sign}(b) \sqrt{d}) / 2a$` and `$c / (a x_1)$` so neither cancels.
#[inline(always)]
#[thermite::no_panic]
fn roots<V: TranscendentalMath + RealValue>(a: V, b: V, c: V) -> [Complex<V>; 2] {
    let two_a = a + a;
    let d = b.mul_adde(b, -((two_a + two_a) * c));
    let complex = d.cmp_lt(V::ZERO);
    let sq = d.abs().sqrt();
    // Complex pair: -b / 2a +- j sqrt(-d) / 2a.
    let (re_c, im_c) = (-b / two_a, sq / two_a);
    // Real pair.
    let q = -(b + b.cmp_lt(V::ZERO).select(-sq, sq)) / V::TWO;
    // q = 0 only for b = c = 0: a double root at 0.
    let (r1, r2) = (q / a, q.cmp_eq(V::ZERO).select(V::ZERO, c / q));
    [
        Complex {
            re: complex.select(re_c, r1),
            im: complex.select(im_c, V::ZERO),
        },
        Complex {
            re: complex.select(re_c, r2),
            im: complex.select(-im_c, V::ZERO),
        },
    ]
}

/// The product of the sections' responses.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue> FrequencyResponse<V> for SvfCascade<V> {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let mut h = match &self.first {
            Some(f) => f.response_at(bin),
            None => Complex::ONE,
        };
        for s in &self.sections {
            h *= s.response_at(bin);
        }
        h
    }
}

/// The sum of the sections' delays.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue> GroupDelay<V> for SvfCascade<V> {
    #[inline(always)]
    fn group_delay_at(&self, bin: &Bin<V>) -> V {
        let mut t = match &self.first {
            Some(f) => f.group_delay_at(bin),
            None => V::ZERO,
        };
        for s in &self.sections {
            t += s.group_delay_at(bin);
        }
        t
    }
}

/// A running [`SvfCascade`]: its first-order section (if any), then the SVF sections.
///
/// `LATENCY` and `FMA_OPS` are one SVF section's (the section count is only known at run
/// time), so [`process_block`](crate::node::process_block) tiles it as one section.
#[derive(Debug, Clone)]
pub struct Cascade<V> {
    /// The second-order sections, input first.
    pub sections: Vec<Svf<V>>,
    /// The first-order section, run before the others.
    pub first: Option<FirstOrder<V>>,
}

/// Each section settles at the previous one's steady output.
#[thermite::no_panic_all]
impl<V: FloatVector + IntoVector<V>> Settle<V> for Cascade<V> {
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        let mut y = match &mut self.first {
            Some(f) => f.settle(x),
            None => x,
        };
        for s in self.sections.iter_mut() {
            y = s.settle(y);
        }
        y
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + IntoVector<V>> Node<V> for Cascade<V> {
    const LATENCY: usize = <Svf<V> as Node<V>>::LATENCY;
    const FMA_OPS: usize = <Svf<V> as Node<V>>::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let mut y = match &mut self.first {
            Some(f) => f.tick_p::<P>(x),
            None => x,
        };
        for s in self.sections.iter_mut() {
            y = s.tick_p::<P>(y);
        }
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        if let Some(f) = &mut self.first {
            Node::reset(f);
        }
        for s in self.sections.iter_mut() {
            Node::reset(s);
        }
    }
}

/// Butterworth: maximally flat passband, `$|H|^2 = 1 / (1 + x^{2N})$` in the prototype
/// frequency `x`.
///
/// # Panics
///
/// If `order` is zero.
#[thermite::dispatch(V, outline)]
pub fn butterworth<V: TranscendentalMath + RealValue>(order: usize, band: Band<V>, sample_rate: V) -> SvfCascade<V> {
    assert!(order > 0, "order must be nonzero");
    let mut proto = Prototype::empty();
    for m in 0..order / 2 {
        let (s, c) = angle::<V>(m, order).sin_cos();
        proto.pairs.push(Complex { re: -s, im: c });
    }
    if order % 2 == 1 {
        proto.real = Some(V::ONE);
    }
    proto.design(band, sample_rate)
}

/// Chebyshev type I: equiripple passband of `ripple_db` dB (peak to trough), the band
/// edge where the response leaves the ripple band. `$|H|^2 = 1 / (1 + \epsilon^2
/// T_N(x)^2)$` with `$\epsilon^2 = 10^{r / 10} - 1$`.
///
/// # Panics
///
/// If `order` is zero.
#[thermite::dispatch(V, outline)]
pub fn chebyshev1<V: TranscendentalMath + RealValue>(
    order: usize,
    ripple_db: V,
    band: Band<V>,
    sample_rate: V,
) -> SvfCascade<V> {
    assert!(order > 0, "order must be nonzero");
    let eps2 = (ripple_db * V::LN_10 / V::splat(<V::Element as FloatElement>::from_int(10))).exp_m1();
    let mu = (V::ONE / eps2.sqrt()).asinh() / int::<V>(order);
    let (sh, ch) = mu.sinh_cosh();
    let mut proto = Prototype::empty();
    for m in 0..order / 2 {
        let (s, c) = angle::<V>(m, order).sin_cos();
        proto.pairs.push(Complex { re: -(sh * s), im: ch * c });
    }
    if order % 2 == 1 {
        proto.real = Some(sh);
    } else {
        // Even orders start the ripple at its trough: T_N(0)^2 = 1.
        proto.gain = V::ONE / (V::ONE + eps2).sqrt();
    }
    proto.design(band, sample_rate)
}

/// Chebyshev type II (inverse Chebyshev): flat passband, equiripple stopband at least
/// `attenuation_db` dB down, the band edge where the stopband starts. `$|H|^2 = \epsilon^2
/// T_N(1/x)^2 / (1 + \epsilon^2 T_N(1/x)^2)$` with `$\epsilon^2 = 1 / (10^{a / 10} - 1)$`.
///
/// # Panics
///
/// If `order` is zero.
#[thermite::dispatch(V, outline)]
pub fn chebyshev2<V: TranscendentalMath + RealValue>(
    order: usize,
    attenuation_db: V,
    band: Band<V>,
    sample_rate: V,
) -> SvfCascade<V> {
    assert!(order > 0, "order must be nonzero");
    let inv_eps2 = (attenuation_db * V::LN_10 / V::splat(<V::Element as FloatElement>::from_int(10))).exp_m1();
    let mu = inv_eps2.sqrt().asinh() / int::<V>(order);
    let (sh, ch) = mu.sinh_cosh();
    let mut proto = Prototype::empty();
    for m in 0..order / 2 {
        let (s, c) = angle::<V>(m, order).sin_cos();
        // The reciprocal of the type I pole shape: q / |q|^2 keeps it in the upper half.
        let q = Complex { re: -(sh * s), im: ch * c };
        proto.pairs.push(q / q.norm_sqr());
        // Zeros where T_N(1/x) = 0: x = 1 / cos(phi_m).
        proto.zeros.push(V::ONE / c);
    }
    if order % 2 == 1 {
        proto.real = Some(V::ONE / sh);
    }
    proto.design(band, sample_rate)
}

/// How a [`bessel`] design places its cutoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BesselNorm {
    /// The poles' product is 1, so the high-frequency asymptote `$|H| \to (\omega_c /
    /// \omega)^N$` matches the Butterworth filter of the same order and cutoff
    /// (`scipy.signal`'s default). The phase is then close to half its final shift at the
    /// cutoff (`$-N \pi / 4$`, exactly for `N <= 2`, while order 3 reaches -134.3 degrees, not
    /// -135).
    Phase,
    /// The group delay at DC is `1 / cutoff` (in prewarped units): the unscaled reverse
    /// Bessel polynomial.
    Delay,
    /// The magnitude is 3 dB down (`$|H|^2 = 1/2$`) at the cutoff.
    Magnitude,
}

/// Bessel (Thomson): maximally flat group delay. The prototype is `$H(s) = \theta_N(0) /
/// \theta_N(s)$` with the reverse Bessel polynomial `$\theta_N(s) = \sum_k a_k s^k$`,
/// `$a_k = (2N - k)! / (2^{N - k} k! (N - k)!)$`, rescaled in frequency by `norm`. Its
/// poles have no closed form. They come from Aberth-Ehrlich iteration on `$\theta_N$`
/// from Campos and Calderon's approximation of the Bessel polynomial zeros
/// (arXiv:1105.0957), the same start as `scipy.signal.besselap`.
///
/// The prototype does not depend on the lanes, so every lane computes the same poles.
///
/// # Panics
///
/// If `order` is zero or above 25 (beyond that the polynomial's coefficients overflow
/// `f32`).
#[thermite::dispatch(V, outline)]
pub fn bessel<V: TranscendentalMath + RealValue>(order: usize, norm: BesselNorm, band: Band<V>, sample_rate: V) -> SvfCascade<V> {
    assert!((1..=25).contains(&order), "order must be in 1..=25");
    let n = order;
    // Coefficients a_k, k = 0..=N, from a_N = 1 and a_k = a_{k+1} (2N - k)(k + 1) / (2 (N - k)).
    let mut a: Vec<V> = alloc::vec![V::ZERO; n + 1];
    a[n] = V::ONE;
    for k in (0..n).rev() {
        a[k] = a[k + 1] * int::<V>((2 * n - k) * (k + 1)) / int::<V>(2 * (n - k));
    }
    let mut roots = bessel_roots(&a);
    // The iteration keeps root k and root N - 1 - k conjugate only to rounding. Make it
    // exact before normalizing, so the scale is computed for the poles actually used.
    for k in 0..n / 2 {
        let avg = (roots[k] + roots[n - 1 - k].conj()) * (V::ONE / V::TWO);
        roots[k] = avg;
        roots[n - 1 - k] = avg.conj();
    }
    if n % 2 == 1 {
        roots[n / 2] = Complex::real(roots[n / 2].re);
    }
    let scale = match norm {
        // The DC group delay of the computed poles, `$-\sum \mathrm{Re}(1/p)$`, which is
        // exactly 1 for the true roots (`$a_1 = a_0$`) and absorbs the roots' rounding.
        BesselNorm::Delay => {
            let mut d = V::ZERO;
            for p in &roots {
                d -= (Complex::ONE / *p).re;
            }
            d
        }
        // Poles scaled so the constant term (their product) is 1.
        BesselNorm::Phase => (-(a[0].ln()) / int::<V>(n)).exp(),
        BesselNorm::Magnitude => V::ONE / half_power(&roots),
    };
    for r in roots.iter_mut() {
        *r *= scale;
    }
    let mut proto = Prototype::empty();
    for k in 0..n / 2 {
        proto.pairs.push(upper(roots[k]));
    }
    if n % 2 == 1 {
        proto.real = Some(-roots[n / 2].re);
    }
    proto.design(band, sample_rate)
}

/// The roots of `$\sum_k a_k s^k$` (`$a_N = 1$`) by Aberth-Ehrlich iteration from the
/// reciprocals of Campos and Calderon's fitted Bessel polynomial zeros, a fixed number of
/// iterations (the starts are close, and convergence is cubic).
#[inline(always)]
fn bessel_roots<V: TranscendentalMath + RealValue>(a: &[V]) -> Vec<Complex<V>> {
    let n = a.len() - 1;
    let mut x: Vec<Complex<V>> = Vec::with_capacity(n);
    if n == 1 {
        x.push(Complex::real(-a[0]));
        return x;
    }
    let nf = int::<V>(n);
    let poly = |c: &[i64]| {
        let mut acc = V::ZERO;
        for &ci in c.iter().rev() {
            let ci = V::splat(<V::Element as FloatElement>::from_int(ci as thermite::LargeInt));
            acc = acc.mul_adde(nf, ci);
        }
        acc
    };
    let s = poly(&[0, 0, 2, 0, -3, 1]);
    let b3 = poly(&[16, -8]) / s;
    let b2 = poly(&[-24, -12, 12]) / s;
    let b1 = poly(&[8, 24, -12, -2]) / s;
    let b0 = poly(&[0, -6, 0, 5, -1]) / s;
    let r = poly(&[0, 0, 2, 1]);
    let a1 = poly(&[-6, -6]) / r;
    let a2 = V::splat(<V::Element as FloatElement>::from_int(6)) / r;
    for k in 1..=n {
        let kf = int::<V>(k);
        let zr = kf * a2.mul_adde(kf, a1);
        let zi = b3.mul_adde(kf, b2).mul_adde(kf, b1).mul_adde(kf, b0);
        // The reverse polynomial's roots are the reciprocals.
        x.push(Complex::ONE / Complex { re: zr, im: zi });
    }
    // Iterate in `t = s / r` with `r` the geometric mean root magnitude and the polynomial
    // divided by `a_0`, so its coefficients stay moderate (`$\theta_{25}$'s reach 1e32, and
    // `f32` complex division squares them).
    let r = (a[0].ln() / nf).exp();
    let inv_r = V::ONE / r;
    let mut b: Vec<V> = Vec::with_capacity(n + 1);
    let mut rk = V::ONE;
    for &ak in a {
        b.push(ak / a[0] * rk);
        rk *= r;
    }
    for p in x.iter_mut() {
        *p *= inv_r;
    }
    let a = &b[..];
    for _ in 0..24 {
        let mut next = x.clone();
        for k in 0..n {
            let (f, fp) = horner(a, x[k]);
            let alpha = f / fp;
            let mut beta = Complex::<V>::ZERO;
            for j in 0..n {
                if j != k {
                    beta += Complex::ONE / (x[k] - x[j]);
                }
            }
            next[k] = x[k] - alpha / (Complex::ONE - alpha * beta);
        }
        x = next;
    }
    for p in x.iter_mut() {
        *p *= r;
    }
    x
}

/// The polynomial `$\sum_k a_k s^k$` and its derivative at `s`.
#[inline(always)]
#[thermite::no_panic]
fn horner<V: TranscendentalMath + RealValue>(a: &[V], s: Complex<V>) -> (Complex<V>, Complex<V>) {
    // Highest power first. An empty `a` is the zero polynomial.
    let mut coeffs = a.iter().rev();
    let Some(&top) = coeffs.next() else {
        return (Complex::<V>::ZERO, Complex::<V>::ZERO);
    };
    let mut f = Complex::real(top);
    let mut fp = Complex::<V>::ZERO;
    for &ak in coeffs {
        fp = fp * s + f;
        f = f * s + Complex::real(ak);
    }
    (f, fp)
}

/// The frequency where `$|H(j\omega)|^2 = 1/2$` for the all-pole prototype with these
/// roots (`$H(0) = 1$`), by Newton's method on `$\ln |H|^2 + \ln 2$` from 1.5.
#[inline(always)]
#[thermite::no_panic]
fn half_power<V: TranscendentalMath + RealValue>(roots: &[Complex<V>]) -> V {
    let mut w = V::splat(<V::Element as FloatElement>::from_int(3)) / V::TWO;
    let mut log_dc = V::ZERO;
    for p in roots {
        log_dc += p.norm_sqr().ln();
    }
    let ln2 = V::LN_2;
    for _ in 0..32 {
        let (mut f, mut fp) = (log_dc + ln2, V::ZERO);
        for p in roots {
            let d = w - p.im;
            let m = d.mul_adde(d, p.re * p.re);
            f -= m.ln();
            fp -= (d + d) / m;
        }
        w -= f / fp;
    }
    w
}

/// `$\phi_m = \pi (2m + 1) / (2N)$`.
#[inline(always)]
#[thermite::no_panic]
fn angle<V: TranscendentalMath>(m: usize, order: usize) -> V {
    V::PI * int::<V>(2 * m + 1) / int::<V>(2 * order)
}

#[inline(always)]
#[thermite::no_panic]
fn int<V: FloatVector>(n: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt))
}

/// An analog lowpass prototype, cutoff 1: conjugate pole pairs (the upper pole of each),
/// an optional real pole at `-real`, imaginary zero pairs `$\pm j z_m$` (one per pole pair,
/// or none for all-pole families), and the gain at DC.
struct Prototype<V> {
    pairs: Vec<Complex<V>>,
    zeros: Vec<V>,
    real: Option<V>,
    gain: V,
}

/// An analog second-order section in prewarped units, `$(n_2 s^2 + n_1 s + n_0) / (s^2 + k
/// w_0 s + w_0^2)$`.
struct Second<V> {
    w0: V,
    k: V,
    n: [V; 3],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue> Second<V> {
    /// The section with upper pole `p` (so `$w_0 = |p|$`, `$k = -2\,\mathrm{Re}(p) / |p|$`).
    #[inline(always)]
    fn from_pole(p: Complex<V>, n: [V; 3]) -> Self {
        let w0 = p.norm_sqr().sqrt();
        Self {
            w0,
            k: -(p.re + p.re) / w0,
            n,
        }
    }

    /// `|H(s)|` at `s = 0`, `s = j w` or `s = infinity`.
    #[inline(always)]
    fn magnitude(&self, at: Ref<V>) -> V {
        let [n2, n1, n0] = self.n;
        match at {
            Ref::Dc => n0 / (self.w0 * self.w0),
            Ref::Infinity => n2,
            Ref::Jw(w) => {
                let num = Complex {
                    re: n2.nmul_adde(w * w, n0),
                    im: n1 * w,
                };
                let den = Complex {
                    re: self.w0.mul_adde(self.w0, -(w * w)),
                    im: self.k * self.w0 * w,
                };
                (num.norm_sqr() / den.norm_sqr()).sqrt()
            }
        }
    }

    /// The SVF section: `$g = w_0$`, and the mix that splits the numerator over the input,
    /// band and low outputs.
    #[inline(always)]
    fn to_svf(&self) -> SvfCoefs<V> {
        let [n2, n1, n0] = self.n;
        let w0 = self.w0;
        SvfCoefs::general_v(w0, self.k, n2, n1 / w0 - n2 * self.k, n0 / (w0 * w0) - n2)
    }
}

/// Where a design's gain is set: the point the prototype's DC maps to.
#[derive(Clone, Copy)]
enum Ref<V> {
    Dc,
    Infinity,
    Jw(V),
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue> Prototype<V> {
    #[inline(always)]
    #[may_panic]
    fn empty() -> Self {
        Self {
            pairs: Vec::new(),
            zeros: Vec::new(),
            real: None,
            gain: V::ONE,
        }
    }

    /// The prototype at `band`, bilinear-mapped at `sample_rate`. Called only from the
    /// four dispatched design functions.
    #[inline(always)]
    #[may_panic]
    fn design(&self, band: Band<V>, sample_rate: V) -> SvfCascade<V> {
        // Prewarped edges in units of 2 fs: tan(pi f / fs).
        let warp = |f: V| (V::PI * f / sample_rate).tan();
        let all_pole = self.zeros.is_empty();
        let mut secs: Vec<Second<V>> = Vec::new();
        let mut first: Option<(V, [V; 2])> = None;
        let zero = V::ZERO;
        let one = V::ONE;

        let reference = match band {
            Band::Lowpass(fc) => {
                let wc = warp(fc);
                for (i, &p) in self.pairs.iter().enumerate().rev() {
                    let n = if all_pole {
                        [zero, zero, one]
                    } else {
                        let z = self.zeros[i] * wc;
                        [one, zero, z * z]
                    };
                    secs.push(Second::from_pole(p * wc, n));
                }
                if let Some(a) = self.real {
                    first = Some((a * wc, [zero, one]));
                }
                Ref::Dc
            }
            Band::Highpass(fc) => {
                let wc = warp(fc);
                for (i, &p) in self.pairs.iter().enumerate().rev() {
                    let n = if all_pole {
                        [one, zero, zero]
                    } else {
                        let z = wc / self.zeros[i];
                        [one, zero, z * z]
                    };
                    // wc / p, reflected into the upper half: wc p / |p|^2.
                    secs.push(Second::from_pole(p * (wc / p.norm_sqr()), n));
                }
                if let Some(a) = self.real {
                    first = Some((wc / a, [one, zero]));
                }
                Ref::Infinity
            }
            Band::Bandpass(lo, hi) => {
                let (t1, t2) = (warp(lo), warp(hi));
                let (w0, bw) = ((t1 * t2).sqrt(), t2 - t1);
                for (i, &p) in self.pairs.iter().enumerate().rev() {
                    // s^2 - p bw s + w0^2 = 0.
                    let (r1, r2) = quadratic(p * bw, w0 * w0);
                    let (n1, n2) = if all_pole {
                        ([zero, one, zero], [zero, one, zero])
                    } else {
                        // Zeros s^2 + (z bw) s ... at j wa and j wb, wa - wb = z bw, wa wb = w0^2.
                        let zb = self.zeros[i] * bw;
                        let wa = (zb + (zb.mul_adde(zb, (w0 * w0) * V::TWO * V::TWO)).sqrt()) / V::TWO;
                        let wb = w0 * w0 / wa;
                        ([one, zero, wa * wa], [one, zero, wb * wb])
                    };
                    // r1 is the larger root, so it takes the higher zero.
                    secs.push(Second::from_pole(r1, n1));
                    secs.push(Second::from_pole(r2, n2));
                }
                if let Some(a) = self.real {
                    // s^2 + a bw s + w0^2: k = a bw / w0, real poles past k = 2.
                    secs.push(Second {
                        w0,
                        k: a * bw / w0,
                        n: [zero, one, zero],
                    });
                }
                Ref::Jw(w0)
            }
            Band::Bandstop(lo, hi) => {
                let (t1, t2) = (warp(lo), warp(hi));
                let (w0, bw) = ((t1 * t2).sqrt(), t2 - t1);
                for (i, &p) in self.pairs.iter().enumerate().rev() {
                    // s^2 - (bw / p) s + w0^2 = 0, with bw / p = bw conj(p) / |p|^2.
                    let (r1, r2) = quadratic(p.conj() * (bw / p.norm_sqr()), w0 * w0);
                    let (n1, n2) = if all_pole {
                        let w2 = w0 * w0;
                        ([one, zero, w2], [one, zero, w2])
                    } else {
                        // z w^2 + bw w - z w0^2 = 0: wa wb = w0^2, wa - wb = bw / z.
                        let bz = bw / self.zeros[i];
                        let wa = (bz + (bz.mul_adde(bz, (w0 * w0) * V::TWO * V::TWO)).sqrt()) / V::TWO;
                        let wb = w0 * w0 / wa;
                        ([one, zero, wa * wa], [one, zero, wb * wb])
                    };
                    secs.push(Second::from_pole(r1, n1));
                    secs.push(Second::from_pole(r2, n2));
                }
                if let Some(a) = self.real {
                    // s^2 + (bw / a) s + w0^2.
                    secs.push(Second {
                        w0,
                        k: bw / (a * w0),
                        n: [one, zero, w0 * w0],
                    });
                }
                Ref::Dc
            }
        };

        // Unit magnitude per section at the reference, then the prototype's DC gain.
        let mut sections: Vec<SvfCoefs<V>> = Vec::with_capacity(secs.len());
        let mut gain = self.gain;
        let first = first.map(|(a, [n1, n0])| {
            let m = match reference {
                Ref::Infinity => n1,
                _ => n0 / a,
            };
            let (n1, n0) = (n1 * gain / m, n0 * gain / m);
            gain = V::ONE;
            // Bilinear with s = (1 - z^-1) / (1 + z^-1): pole (1 - a) / (1 + a).
            let d = V::ONE / (V::ONE + a);
            FirstOrderCoefs::new((n1 + n0) * d, (n0 - n1) * d, (V::ONE - a) * d)
        });
        for s in &mut secs {
            let m = gain / s.magnitude(reference);
            gain = V::ONE;
            s.n = [s.n[0] * m, s.n[1] * m, s.n[2] * m];
            sections.push(s.to_svf());
        }
        SvfCascade { sections, first }
    }
}

/// The roots of `$s^2 - b s + c = 0$` (complex `b`, real `c > 0`), the larger first:
/// `$r_1 = (b + \sqrt{b^2 - 4c}) / 2$` with the square root's sign chosen so the sum
/// does not cancel, and `$r_2 = c / r_1$`. Both are returned in the upper half plane
/// (each stands for a conjugate pair).
#[inline(always)]
#[thermite::no_panic]
fn quadratic<V: TranscendentalMath + RealValue>(b: Complex<V>, c: V) -> (Complex<V>, Complex<V>) {
    let four = V::TWO * V::TWO;
    let disc = b * b - Complex::real(four * c);
    let mut d = csqrt(disc);
    // Align d with b: Re(conj(b) d) >= 0.
    let flip = (b.re * d.re + b.im * d.im).cmp_lt(V::ZERO);
    d = Complex {
        re: flip.select(-d.re, d.re),
        im: flip.select(-d.im, d.im),
    };
    let r1 = (b + d) * (V::ONE / V::TWO);
    let r2 = Complex::real(c) / r1;
    (upper(r1), upper(r2))
}

/// `z` or its conjugate, whichever has `Im >= 0`.
#[inline(always)]
#[thermite::no_panic]
fn upper<V: TranscendentalMath + RealValue>(z: Complex<V>) -> Complex<V> {
    Complex {
        re: z.re,
        im: z.im.abs(),
    }
}

/// The principal square root, `$\sqrt{(|z| + x) / 2} + j\,\mathrm{sign}(y) \sqrt{(|z| - x) /
/// 2}$`, with the smaller part from `y / (2 \cdot \text{larger})` to avoid cancellation.
#[inline(always)]
#[thermite::no_panic]
fn csqrt<V: TranscendentalMath + RealValue>(z: Complex<V>) -> Complex<V> {
    let r = z.norm_sqr().sqrt();
    let half = V::ONE / V::TWO;
    let t = ((r + z.re.abs()) * half).sqrt();
    let small = z.im.abs() / (t + t);
    let small = t.cmp_eq(V::ZERO).select(V::ZERO, small);
    let pos = z.re.cmp_ge(V::ZERO);
    let re = pos.select(t, small);
    let im_mag = pos.select(small, t);
    let im = z.im.cmp_lt(V::ZERO).select(-im_mag, im_mag);
    Complex { re, im }
}
