//! Windows as 1D curves, with no wrapper type.
//!
//! Jets follow the value path: the input is reduced once, in jet arithmetic, and the reduced
//! jets go to [`Profile::profile_jet`], so adapters hand their parts the exact edge distance as
//! they do for values. A blanket `CurveAt` over `Profile` would overlap the generic curve
//! combinators' impls (E0119), so each window gets one from [`curve_at!`].

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use super::{
    Bartlett, BartlettHann, Hann, I1Cosh, Kaiser, Normalized, Pedestal, Power, PowerComplementary, Product,
    Profile, Reduced, Span, Sqrt, Square, Taper, Welch,
};
use crate::TaylorJet;
use crate::{Curve, CurveAt};

/// The plain support under a jet's.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn span_values<V: Copy, const C: usize>(s: &Span<TaylorJet<V, C>>) -> Span<V> {
    Span {
        centre: s.centre.c[0],
        half: s.half.c[0],
        half_sq: s.half_sq.c[0],
        width: s.width.c[0],
    }
}

/// The plain reduced input under a jet's: every field's value.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn values<V: Copy, const C: usize>(r: &Reduced<TaylorJet<V, C>>) -> Reduced<V> {
    Reduced {
        a: r.a.c[0],
        a2: r.a2.c[0],
        d: r.d.c[0],
        rr: r.rr.c[0],
        a2_lo: r.a2_lo.c[0],
        rr_lo: r.rr_lo.c[0],
    }
}

/// Breakpoint `i` of a window as a curve: the left edge, the knots mirrored on the left, the
/// centre, the knots on the right, the right edge.
#[inline(always)]
pub(super) fn breakpoint<V: RealMath, S: IntoVector<V>, W: Profile<V, S>>(w: &W, i: V) -> V {
    let s: Span<V> = w.span().into_vector();
    // `b[0] = 0`, the sorted knots, `b[n - 1] = R`.
    let (b, n) = w.knots().panels(s.half);
    let mut out = s.centre - s.half;
    let mut j = 1;
    while j <= 2 * (n - 1) {
        let p = if j < n - 1 {
            s.centre - b[n - 1 - j]
        } else {
            s.centre + b[j - (n - 1)]
        };
        let jv = V::splat(<V::Element as FloatElement>::from_int(j as LargeInt));
        out = i.cmp_eq(jv).select(p, out);
        j += 1;
    }
    out
}

/// `CurveAt<V, 1, S>` for a window: `[extra generics] Type`, with `V` and `S` supplied.
macro_rules! curve_at {
    ([$($g:ident),*] $t:ty) => {
        impl<V: RealMath, S: IntoVector<V> $(, $g)*> CurveAt<V, 1, S> for $t
        where
            $t: Profile<V, S> + Curve<1, S>,
        {
            #[inline(always)]
            fn breakpoint(&self, i: V) -> V {
                breakpoint(self, i)
            }

            #[inline(always)]
            fn eval(&self, x: V) -> crate::Point<V, 1> {
                crate::Point([super::Window::eval::<thermite::math::policy::DefaultPolicy, V>(self, x)])
            }

            /// Reduced once in jet arithmetic, as [`Window::eval`](super::Window::eval) reduces
            /// a value. The position is the window's own value: jet arithmetic can round the
            /// value coefficient differently.
            #[inline(always)]
            fn jet<const C: usize>(&self, x: V) -> crate::Jet<V, 1, C>
            where
                V: thermite::math::PrimalProjection<Primal = V> + thermite_jet::JetMathVector,
                S: IntoVector<V>,
            {
                let s: Span<TaylorJet<V, C>> = thermite::into_vector::Promote::<V>::promote(&super::Window::span(self));
                let t = crate::analytic::variable::<V, C>(x);
                let r = super::reduce::<thermite::math::policy::DefaultPolicy, TaylorJet<V, C>>((t - s.centre).abs(), s.half);
                let mut w = super::clip(r.d, self.profile_jet(&s, r));
                w.c[0] = super::Window::eval::<thermite::math::policy::DefaultPolicy, V>(self, x);
                crate::Jet { coords: [w] }
            }
        }
    };
}

/// `Curve<1, S>` for leaf windows with a fixed knot count, so `segments()` needs no `V`.
macro_rules! leaf_curve {
    ($($name:ident: $knots:expr),* $(,)?) => {$(
        #[thermite::no_panic_all]
        impl<S: Copy> Curve<1, S> for $name<S> {
            #[inline(always)]
            fn segments(&self) -> usize {
                2 + 2 * $knots
            }
        }

        curve_at!([] $name<S>);
    )*};
}

leaf_curve!(Hann: 0, Welch: 0, Bartlett: 0, BartlettHann: 0, Kaiser: 0, I1Cosh: 0);
curve_at!([A, B] Product<A, B>);
curve_at!([W] Taper<W, S>);
curve_at!([W] Power<W, S>);
curve_at!([W] Pedestal<W, S>);
curve_at!([W] PowerComplementary<W>);
curve_at!([W] Normalized<W, S>);
curve_at!([W] Square<W>);
curve_at!([W] Sqrt<W>);
