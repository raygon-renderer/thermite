//! Basis functions: the local parameter `t` in a segment to the weights of the
//! `WIDTH` coefficients that segment reads.

use thermite::math::{CoreMath, PerLane};
use thermite::prelude::*;

use crate::convert::ToMonomial;
use crate::spline::dot;

/// A fixed-width polynomial basis over one segment.
///
/// Segment `i` reads coefficients `j .. j + WIDTH` with `j = i * STRIDE`, and
/// the value is `$\sum_k w_k(t)\, c_{j+k}$`, with `w` from `weights`. The weights depend only on
/// `t`, so with shared knots one call serves every spline.
///
/// Per-segment forms (`STRIDE == WIDTH`) are exact on [`NonUniform`](crate::NonUniform)
/// knots: each segment's coefficients already include its width. The
/// control-point bases assume equal widths.
///
/// # Safety
///
/// The evaluators read `WIDTH` coefficients per segment without bounds checks,
/// into and out of [`Taps`](Self::Taps), so an implementation must guarantee that
/// `Taps<V>`'s `as_ref` and `as_mut` are always exactly `WIDTH` long, and that
/// `WIDTH` is at least 1.
#[thermite::no_panic_all]
pub unsafe trait Basis {
    /// Coefficients read per segment (4 for cubics).
    const WIDTH: usize;

    /// Offset between consecutive segments' first coefficients. 1 for
    /// control-point bases, whose windows overlap, and `WIDTH` for per-segment
    /// forms, where each segment owns its coefficients. A spline with `n`
    /// segments has `(n - 1) * STRIDE + WIDTH` coefficients.
    const STRIDE: usize = 1;

    /// One vector per coefficient, `WIDTH` long.
    type Taps<V: FloatVector>: Copy + AsRef<[V]> + AsMut<[V]>;

    /// Taps with every entry set to `fill`.
    fn taps<V: FloatVector>(fill: V) -> Self::Taps<V>;

    /// Weights at local parameter `t` in `[0, 1]`.
    fn weights<V: FloatVector>(t: V) -> Self::Taps<V>;

    /// `$\frac{d}{dt}$` of [`weights`](Self::weights). Divide the result by the
    /// segment width for `$\frac{d}{dx}$`.
    fn d_weights<V: FloatVector>(t: V) -> Self::Taps<V>;

    /// `$\frac{d^2}{dt^2}$` of [`weights`](Self::weights).
    fn d2_weights<V: FloatVector>(t: V) -> Self::Taps<V>;

    /// One segment's value from its `WIDTH` taps `c`: `$\sum_k w_k(t)\, c_k$`.
    /// Power forms override it with Horner, which needs no weights.
    // Taking `Taps` rather than a slice puts the length in the type: every index
    // into `c` folds, even in an outlined body.
    #[inline(always)]
    fn combine<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V
    where
        Self: Sized,
    {
        dot::<V, Self>(Self::weights(t).as_ref(), c.as_ref())
    }

    /// `$\frac{d}{dt}$` of [`combine`](Self::combine).
    #[inline(always)]
    fn combine_d<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V
    where
        Self: Sized,
    {
        dot::<V, Self>(Self::d_weights(t).as_ref(), c.as_ref())
    }

    /// `$\frac{d^2}{dt^2}$` of [`combine`](Self::combine).
    #[inline(always)]
    fn combine_d2<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V
    where
        Self: Sized,
    {
        dot::<V, Self>(Self::d2_weights(t).as_ref(), c.as_ref())
    }

    /// [`combine`](Self::combine) through the power form of the taps. Slower
    /// per point unless the taps are loop-invariant (single-segment knots),
    /// where the conversion hoists out and only Horner remains.
    #[inline(always)]
    fn combine_power<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V
    where
        Self: Sized,
    {
        Self::combine(t, c)
    }

    /// Value and first two `t`-derivatives together. Cubic bases override it
    /// with the power form of the taps, which needs no weights and keeps fewer
    /// vectors live when several tables share `t` (a curve's coordinates).
    #[inline(always)]
    fn combine_jet<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> [V; 3]
    where
        Self: Sized,
    {
        [Self::combine(t, c), Self::combine_d(t, c), Self::combine_d2(t, c)]
    }

    /// Normalized Taylor coefficients `$\frac{1}{k!}\frac{d^k}{dt^k}$` of one segment at `t`,
    /// `k < C`. The default supplies orders 0 to 2 from the derivative weights
    /// and rejects `C > 3` at compile time. Cubic bases override it through
    /// the power form, exact to any order (zero past the third).
    #[inline(always)]
    fn combine_taylor<V: FloatVector + CoreMath, const C: usize>(t: V, c: &Self::Taps<V>) -> [V; C]
    where
        Self: Sized,
    {
        const { assert!(C <= 3, "this basis supplies derivatives through order 2") };
        let mut out = [V::ZERO; C];
        if const { C > 0 } {
            out[0] = Self::combine(t, c);
        }
        if const { C > 1 } {
            out[1] = Self::combine_d(t, c);
        }
        if const { C > 2 } {
            let half: V = thermite::const_splat!(ratio <V::Element>: 1 / 2);
            out[2] = Self::combine_d2(t, c) * half;
        }
        out
    }
}

/// Normalized Taylor coefficients of `$a_0 + a_1 t + a_2 t^2 + a_3 t^3$` at `t`
/// (the Taylor shift): value, `$a_1 + 2 a_2 t + 3 a_3 t^2$`, `$a_2 + 3 a_3 t$`, `$a_3$`,
/// then zeros.
#[inline(always)]
#[thermite::no_panic]
fn power_taylor<V: FloatVector + CoreMath, const C: usize>(t: V, a: [V; 4]) -> [V; C] {
    let three: V = thermite::const_splat!(int <V::Element>: 3);
    let a3x3 = a[3] * three;
    let mut out = [V::ZERO; C];
    if const { C > 0 } {
        out[0] = t.poly(PerLane(&a));
    }
    if const { C > 1 } {
        out[1] = t.poly(PerLane(&[a[1], a[2] + a[2], a3x3]));
    }
    if const { C > 2 } {
        out[2] = a3x3.mul_adde(t, a[2]);
    }
    if const { C > 3 } {
        out[3] = a[3];
    }
    out
}

/// Value, `$\frac{d}{dt}$` and `$\frac{d^2}{dt^2}$` of `$a_0 + a_1 t + a_2 t^2 + a_3 t^3$`.
#[inline(always)]
#[thermite::no_panic]
fn power_jet<V: FloatVector + CoreMath>(t: V, a: [V; 4]) -> [V; 3] {
    let three: V = thermite::const_splat!(int <V::Element>: 3);
    let six: V = thermite::const_splat!(int <V::Element>: 6);
    let a2x2 = a[2] + a[2];
    [
        t.poly(PerLane(&a)),
        t.poly(PerLane(&[a[1], a2x2, a[3] * three])),
        (a[3] * six).mul_adde(t, a2x2),
    ]
}

/// Uniform cubic B-spline: C2, approximating (does not pass through the
/// coefficients).
///
/// ```math
/// w = \tfrac{1}{6}\left(s^3,\; 3t^3 - 6t^2 + 4,\; 3s^3 - 6s^2 + 4,\; t^3\right),\quad s = 1 - t
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct CubicBSpline;

// SAFETY: `Taps` is `[V; 4]` and `WIDTH` is 4.
#[thermite::no_panic_all]
unsafe impl Basis for CubicBSpline {
    const WIDTH: usize = 4;

    #[inline(always)]
    fn combine_power<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V {
        t.poly(PerLane(&<Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]])))
    }

    #[inline(always)]
    fn combine_jet<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> [V; 3] {
        power_jet(t, <Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]]))
    }

    #[inline(always)]
    fn combine_taylor<V: FloatVector + CoreMath, const C: usize>(t: V, c: &Self::Taps<V>) -> [V; C] {
        power_taylor(t, <Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]]))
    }
    type Taps<V: FloatVector> = [V; 4];

    #[inline(always)]
    fn taps<V: FloatVector>(fill: V) -> [V; 4] {
        [fill; 4]
    }

    #[inline(always)]
    fn weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let (t2, s2) = (t * t, s * s);
        let (t3, s3) = (t2 * t, s2 * s);
        let sixth: V = thermite::const_splat!(ratio <V::Element>: 1 / 6);
        let two_thirds: V = thermite::const_splat!(ratio <V::Element>: 2 / 3);
        // w1(t) = 2/3 - t^2 + t^3/2, and w2(t) = w1(s) by symmetry.
        [
            s3 * sixth,
            t3.mul_adde(V::HALF, two_thirds - t2),
            s3.mul_adde(V::HALF, two_thirds - s2),
            t3 * sixth,
        ]
    }

    /// `$\left(-\tfrac{s^2}{2},\; \tfrac{3t^2}{2} - 2t,\; 2s - \tfrac{3s^2}{2},\; \tfrac{t^2}{2}\right)$`
    #[inline(always)]
    fn d_weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let (t2, s2) = (t * t, s * s);
        let three_halves: V = thermite::const_splat!(ratio <V::Element>: 3 / 2);
        [
            -(s2 * V::HALF),
            t2.mul_adde(three_halves, -(t + t)),
            s2.mul_adde(-three_halves, s + s),
            t2 * V::HALF,
        ]
    }

    /// `(s, 3t - 2, 3s - 2, t)`
    #[inline(always)]
    fn d2_weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        [s, t.mul_adde(three, -V::TWO), s.mul_adde(three, -V::TWO), t]
    }
}

/// Uniform Catmull-Rom (cardinal spline, tension `$\tfrac12$`): C1, passes through the
/// coefficients. Segment `i` runs from `c[i + 1]` to `c[i + 2]`.
///
/// Written through the Hermite basis with tangents `(c[i+2] - c[i]) / 2`:
///
/// ```math
/// w = \left(-\tfrac{t s^2}{2},\; s^2 + 2 t s^2 + \tfrac{t^2 s}{2},\; t^2 + 2 t^2 s + \tfrac{t s^2}{2},\; -\tfrac{t^2 s}{2}\right)
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct CatmullRom;

// SAFETY: `Taps` is `[V; 4]` and `WIDTH` is 4.
#[thermite::no_panic_all]
unsafe impl Basis for CatmullRom {
    const WIDTH: usize = 4;

    #[inline(always)]
    fn combine_power<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V {
        t.poly(PerLane(&<Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]])))
    }

    #[inline(always)]
    fn combine_jet<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> [V; 3] {
        power_jet(t, <Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]]))
    }

    #[inline(always)]
    fn combine_taylor<V: FloatVector + CoreMath, const C: usize>(t: V, c: &Self::Taps<V>) -> [V; C] {
        power_taylor(t, <Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]]))
    }
    type Taps<V: FloatVector> = [V; 4];

    #[inline(always)]
    fn taps<V: FloatVector>(fill: V) -> [V; 4] {
        [fill; 4]
    }

    #[inline(always)]
    fn weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let (t2, s2) = (t * t, s * s);
        let (ts2, t2s) = (t * s2, t2 * s);
        let (hts2, ht2s) = (ts2 * V::HALF, t2s * V::HALF);
        [
            -hts2,
            ts2.mul_adde(V::TWO, s2 + ht2s),
            t2s.mul_adde(V::TWO, t2 + hts2),
            -ht2s,
        ]
    }

    /// `$\left(\tfrac{s(3t-1)}{2},\; \tfrac{t(9t-10)}{2},\; \tfrac{s(9t+1)}{2},\; \tfrac{t(3t-2)}{2}\right)$`
    #[inline(always)]
    fn d_weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let (hs, ht) = (s * V::HALF, t * V::HALF);
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let nine: V = thermite::const_splat!(int <V::Element>: 9);
        let ten: V = thermite::const_splat!(int <V::Element>: 10);
        [
            hs * t.mul_adde(three, -V::ONE),
            ht * t.mul_adde(nine, -ten),
            hs * t.mul_adde(nine, V::ONE),
            ht * t.mul_adde(three, -V::TWO),
        ]
    }

    /// `(2 - 3t, 9t - 5, 4 - 9t, 3t - 1)`
    #[inline(always)]
    fn d2_weights<V: FloatVector>(t: V) -> [V; 4] {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let four: V = thermite::const_splat!(int <V::Element>: 4);
        let five: V = thermite::const_splat!(int <V::Element>: 5);
        let nine: V = thermite::const_splat!(int <V::Element>: 9);
        [
            t.mul_adde(-three, V::TWO),
            t.mul_adde(nine, -five),
            t.mul_adde(-nine, four),
            t.mul_adde(three, -V::ONE),
        ]
    }
}

/// Per-segment cubic in the power basis of the local parameter:
/// `$c_0 + c_1 t + c_2 t^2 + c_3 t^3$` (scipy's `PPoly` form, with `t` in
/// `[0, 1]`).
/// The fewest operations per point of any basis here.
///
/// For a segment `[a, a + h]` of a function `f`, the coefficients are the
/// Taylor terms of `$f(a + h t)$`: `$f(a)$`, `$h f'(a)$`, `$\frac{h^2 f''(a)}{2}$`, `$\frac{h^3 f'''(a)}{6}$`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Monomial;

// SAFETY: `Taps` is `[V; 4]` and `WIDTH` is 4.
#[thermite::no_panic_all]
unsafe impl Basis for Monomial {
    const WIDTH: usize = 4;

    #[inline(always)]
    fn combine_jet<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> [V; 3] {
        power_jet(t, [c[0], c[1], c[2], c[3]])
    }

    #[inline(always)]
    fn combine_taylor<V: FloatVector + CoreMath, const C: usize>(t: V, c: &Self::Taps<V>) -> [V; C] {
        power_taylor(t, [c[0], c[1], c[2], c[3]])
    }
    const STRIDE: usize = 4;
    type Taps<V: FloatVector> = [V; 4];

    #[inline(always)]
    fn taps<V: FloatVector>(fill: V) -> [V; 4] {
        [fill; 4]
    }

    #[inline(always)]
    fn weights<V: FloatVector>(t: V) -> [V; 4] {
        let t2 = t * t;
        [V::ONE, t, t2, t2 * t]
    }

    /// `$(0,\; 1,\; 2t,\; 3t^2)$`
    #[inline(always)]
    fn d_weights<V: FloatVector>(t: V) -> [V; 4] {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        [V::ZERO, V::ONE, t + t, three * t * t]
    }

    /// `(0, 0, 2, 6t)`
    #[inline(always)]
    fn d2_weights<V: FloatVector>(t: V) -> [V; 4] {
        let six: V = thermite::const_splat!(int <V::Element>: 6);
        [V::ZERO, V::ZERO, V::TWO, six * t]
    }

    /// Horner: three FMAs, no powers of `t`.
    #[inline(always)]
    fn combine<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V {
        t.poly(PerLane(&[c[0], c[1], c[2], c[3]]))
    }

    #[inline(always)]
    fn combine_d<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        t.poly(PerLane(&[c[1], c[2] + c[2], c[3] * three]))
    }

    #[inline(always)]
    fn combine_d2<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V {
        let six: V = thermite::const_splat!(int <V::Element>: 6);
        (c[3] * six).mul_adde(t, c[2] + c[2])
    }
}

/// Per-segment cubic Hermite: each segment stores its end values and its end
/// slopes scaled by the segment width, as `(y0, h m0, y1, h m1)`.
///
/// ```math
/// w = \left(s^2 (1 + 2t),\; t s^2,\; t^2 (1 + 2s),\; -t^2 s\right),\quad s = 1 - t
/// ```
///
/// Reproduces cubics exactly on any knots. Monotone fits (PCHIP, Akima) produce
/// this form.
#[derive(Debug, Clone, Copy, Default)]
pub struct CubicHermite;

// SAFETY: `Taps` is `[V; 4]` and `WIDTH` is 4.
#[thermite::no_panic_all]
unsafe impl Basis for CubicHermite {
    const WIDTH: usize = 4;

    #[inline(always)]
    fn combine_power<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> V {
        t.poly(PerLane(&<Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]])))
    }

    #[inline(always)]
    fn combine_jet<V: FloatVector + CoreMath>(t: V, c: &Self::Taps<V>) -> [V; 3] {
        power_jet(t, <Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]]))
    }

    #[inline(always)]
    fn combine_taylor<V: FloatVector + CoreMath, const C: usize>(t: V, c: &Self::Taps<V>) -> [V; C] {
        power_taylor(t, <Self as ToMonomial>::monomial([c[0], c[1], c[2], c[3]]))
    }
    const STRIDE: usize = 4;
    type Taps<V: FloatVector> = [V; 4];

    #[inline(always)]
    fn taps<V: FloatVector>(fill: V) -> [V; 4] {
        [fill; 4]
    }

    #[inline(always)]
    fn weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let (t2, s2) = (t * t, s * s);
        let (ts2, t2s) = (t * s2, t2 * s);
        [ts2.mul_adde(V::TWO, s2), ts2, t2s.mul_adde(V::TWO, t2), -t2s]
    }

    /// `(-6ts, s(1 - 3t), 6ts, t(3t - 2))`
    #[inline(always)]
    fn d_weights<V: FloatVector>(t: V) -> [V; 4] {
        let s = V::ONE - t;
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let six: V = thermite::const_splat!(int <V::Element>: 6);
        let six_ts = six * (t * s);
        [
            -six_ts,
            s * t.mul_adde(-three, V::ONE),
            six_ts,
            t * t.mul_adde(three, -V::TWO),
        ]
    }

    /// `(12t - 6, 6t - 4, 6 - 12t, 6t - 2)`
    #[inline(always)]
    fn d2_weights<V: FloatVector>(t: V) -> [V; 4] {
        let four: V = thermite::const_splat!(int <V::Element>: 4);
        let six: V = thermite::const_splat!(int <V::Element>: 6);
        let twelve: V = thermite::const_splat!(int <V::Element>: 12);
        [
            t.mul_adde(twelve, -six),
            t.mul_adde(six, -four),
            t.mul_adde(-twelve, six),
            t.mul_adde(six, -V::TWO),
        ]
    }
}
