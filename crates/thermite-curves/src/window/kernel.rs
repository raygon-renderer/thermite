//! Reconstruction kernels: resampling impulse responses rather than tapers. They share the
//! [`Window`] machinery (span, separable and radial use) but are not unit-peak and may go
//! negative.

use thermite::{
    const_splat,
    register::well_formed::WellFormedFloatElement,
    math::{RealMath, policy::Policy},
    prelude::*,
};

use super::cosine::sinc_window;
use super::{Fx1, Knots, PrimalElement, Profile, Reduced, Span, WindowQuadrature, lane0, quadrature};
use thermite_quadrature::tables::gauss_legendre::GaussLegendreTables as _;

/// Mitchell-Netravali cubic, `$k(x)$` on `$|x| < 2$` with `$x = 2a/R$` (Mitchell, Netravali,
/// "Reconstruction filters in computer graphics", SIGGRAPH 1988). The
/// `radius` of pbrt-v4's `MitchellFilter` is `R` here.
///
/// `$(B, C) = (1/3, 1/3)$` is Mitchell's recommendation, `$(0, 1/2)$` Catmull-Rom, `(1, 0)` the cubic
/// B-spline. The outer piece is written in `$v = 2 - x = 2d/R$`, where it is
/// `$\frac{v^2}{6}((B + 6C)v - 6C)$`, exact relative to the zero at the edge. The inner piece is
/// expanded about `x = 1` past `$x = 1/2$`, as
/// `$\frac{B}{6} + \frac{B + 2C}{2}w + \frac{18 - 15B - 12C}{6}w^2 - \frac{12 - 9B - 6C}{6}w^3$`,
/// `$w = 1 - x$`, so Catmull-Rom's zero at `x = 1` keeps its relative accuracy.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct MitchellNetravali<S> {
    span: Span<S>,
    /// `i3, i2, i0, j3, j2, j1, j0, o3, o2`.
    c: [S; 9],
}

#[thermite::no_panic_all]
impl<F: WellFormedFloatElement> MitchellNetravali<F> {
    /// The Mitchell-Netravali kernel with parameters `b`, `c` on `span`, its coefficients formed
    /// in the 1-lane register of ISA `S`.
    #[inline(always)]
    pub fn new<S: FloatSimd<F>>(span: Span<F>, b: F, c: F) -> Self
    where
        Fx1<S, F>: RealMath + GenericVector<Element = F>,
    {
        type X<S, F> = Fx1<S, F>;
        let w = MitchellNetravali::<X<S, F>>::build(span.splat(), X::<S, F>::splat(b), X::<S, F>::splat(c));
        let mut out = [<F as thermite::element::Element>::ZERO; 9];
        let mut i = 0;
        while i < 9 {
            out[i] = lane0(w.c[i]);
            i += 1;
        }
        MitchellNetravali { span, c: out }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath> MitchellNetravali<V> {
    /// As [`new`](MitchellNetravali::new), from a span and parameters that convert into `V`.
    #[inline(always)]
    pub fn new_v<A: IntoVector<V>, B: IntoVector<V>, C: IntoVector<V>>(span: Span<A>, b: B, c: C) -> Self {
        Self::build(span.into_vector(), b.into_vector(), c.into_vector())
    }

    /// The coefficients, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, b: V, c: V) -> Self {
        let sixth: V = const_splat!(ratio <V::Element>: 1 / 6);
        let two: V = const_splat!(int <V::Element>: 2);
        let six: V = const_splat!(int <V::Element>: 6);
        let nine: V = const_splat!(int <V::Element>: 9);
        let twelve: V = const_splat!(int <V::Element>: 12);
        let fifteen: V = const_splat!(int <V::Element>: 15);
        let eighteen: V = const_splat!(int <V::Element>: 18);
        let i3 = (twelve - nine * b - six * c) * sixth;
        MitchellNetravali {
            span,
            c: [
                i3,
                (twelve * b + six * c - eighteen) * sixth,
                (six - two * b) * sixth,
                -i3,
                (eighteen - fifteen * b - twelve * c) * sixth,
                (b + c + c) * V::HALF,
                b * sixth,
                (b + six * c) * sixth,
                -c,
            ],
        }
    }
}

stored_span!(MitchellNetravali, LanczosKernel);

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for MitchellNetravali<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let [i3, i2, i0, j3, j2, j1, j0, o3, o2]: [V; 9] = [
            self.c[0].into_vector(),
            self.c[1].into_vector(),
            self.c[2].into_vector(),
            self.c[3].into_vector(),
            self.c[4].into_vector(),
            self.c[5].into_vector(),
            self.c[6].into_vector(),
            self.c[7].into_vector(),
            self.c[8].into_vector(),
        ];
        let x = (r.a + r.a).approx_div_p::<P>(span.half);
        let v = (r.d + r.d).approx_div_p::<P>(span.half);
        let w = v - V::ONE;
        let inner_lo = (x * x).mul_adde(x.mul_adde(i3, i2), i0);
        let inner_hi = w.mul_adde(w.mul_adde(w.mul_adde(j3, j2), j1), j0);
        let inner = x.cmp_le(V::HALF).select(inner_lo, inner_hi);
        let outer = (v * v) * v.mul_adde(o3, o2);
        x.cmp_lt(V::ONE).select(inner, outer)
    }

    /// The join of the two cubics, `x = 1`.
    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        let half: V = self.span.half.into_vector();
        Knots::one(half * V::HALF)
    }

    /// Exact: the 2-point Gauss rule integrates each cubic piece exactly.
    #[inline(always)]
    #[may_panic]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        quadrature::<P, V, S, Self, A, B, false, false, 1>(self, a, b, &<PrimalElement<V>>::GL2)
    }
}

/// Lanczos resampling kernel, `$\mathrm{sinc}(x)\,\mathrm{sinc}(x/n)$` on `$|x| < n$` lobes, with
/// `$x = n a/R$` (so the span is `n` sample spacings). The second factor is the
/// [`Lanczos`](super::Lanczos) window.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct LanczosKernel<S> {
    span: Span<S>,
    lobes: S,
}

#[thermite::no_panic_all]
impl<S> LanczosKernel<S> {
    /// The Lanczos kernel with `lobes` lobes (2 and 3 are usual) on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, lobes: S) -> Self {
        LanczosKernel { span, lobes }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for LanczosKernel<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let lobes: V = self.lobes.into_vector();
        let x = (lobes * r.a).approx_div_p::<P>(span.half);
        x.sinc_pi_p::<P>() * sinc_window::<P, V>(&r, span.half)
    }
}
