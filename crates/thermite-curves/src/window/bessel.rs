//! Bessel and hyperbolic windows: Kaiser and its closed-form relatives, all functions of
//! `$y = Y\sqrt{1 - (a/R)^2}$` normalized at `$y = Y$`.
//!
//! Each evaluates `$y$` and `$y - Y$` through [`arg`], so the exponent that every overflow-safe
//! form carries is formed as `$-(Y/R)\,a^2 / (\sqrt{R^2 - a^2} + R)$`, never as a difference.
//!
//! Kaiser-Bessel-derived is not here: it is a running sum of Kaiser samples, with no pointwise form.

use thermite::{
    register::well_formed::WellFormedFloatElement,
    math::{RealMath, TranscendentalMath as _, policy::Policy},
    prelude::*,
};

use super::util::{best, exp_dw, ratio_dw};
use thermite::LargeInt;
use thermite::element::FloatElement;
use thermite::math::PrimalProjection;
use thermite::math::policy::{DefaultPolicy, policies::Precision};
use thermite_jet::JetMathVector;

use super::curve_impls::{span_values, values};
use super::{Fx1, Profile, Reduced, Span, lane0};
use crate::TaylorJet;
use thermite_special::bessel::{I, Scaled};
use thermite_special::{RealSpecialMath, SpecialMath as _};

/// `$y = (Y/R)\sqrt{R^2 - a^2}$` and the exponent `$y - Y$` as a double word, given
/// `yr + yr_lo = Y/R` (see [`ratio_dw`]).
///
/// Every window here multiplies by `$e^{y - Y}$`, which turns the exponent's rounding into
/// `$|y - Y|$` times as much relative error, so under `Best` the exponent is carried to a
/// second word: `$\sqrt{R^2 - a^2}$` by one Newton correction, then the exact product and
/// quotient. The second word stays zero otherwise.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn arg<P: Policy, V: RealMath>(r: &Reduced<V>, yr: V, yr_lo: V, half: V) -> (V, V, V) {
    let q = r.rr.sqrt();
    if const { best::<P>() } {
        let dw = thermite::with_bits!([q, r.rr, r.rr_lo, r.a2, r.a2_lo, yr, yr_lo, half]: [V; 8] as fn(v: [W; _]) -> [V; 2] {
            let [q, rr, rr_lo, a2, a2_lo, yr, yr_lo, half] = v;
            let (q2, q2_lo) = q.two_square();
            let q_lo = ((rr - q2) - q2_lo + rr_lo) / (q + q);
            let q_lo = q.cmp_eq(W::ZERO).select(W::ZERO, q_lo);
            let (s, s_lo) = q.two_sum(half);
            let (n, n_lo) = a2.two_prod(yr);
            let n_lo = a2_lo.mul_adde(yr, a2.mul_adde(yr_lo, n_lo));
            let (e, rem) = n.two_quot(s);
            let e_lo = (rem + (-e).mul_adde(s_lo + q_lo, n_lo)) / s;
            [W::cast_into(-e), W::cast_into(-e_lo)]
        });
        if let Some([e, e_lo]) = dw {
            return (q * yr, e, e_lo);
        }
    }
    (q * yr, -(yr * r.a2).approx_div_p::<P>(q + half), V::ZERO)
}

/// A window of this family: its span, `Y/R` in two words, and the normalization at `y = Y`,
/// with its constructors: `new::<S>` for scalar parameters (constants formed in ISA `S`'s
/// 1-lane register) and `new_v` for anything that converts into `V`, both over the window's own
/// `build`.
macro_rules! bessel_window {
    ($(#[$meta:meta])* $name:ident, $param:ident: $bound:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, thermite::Promote)]
        pub struct $name<S> {
            span: Span<S>,
            yr: S,
            yr_lo: S,
            norm: S,
        }

        stored_span!($name);

        #[thermite::no_panic_all]
        impl<F: WellFormedFloatElement> $name<F> {
            #[doc = concat!("The ", stringify!($name), " window with shape `", stringify!($param), "` on `span`, its constants formed in the 1-lane register of ISA `S`.")]
            #[inline(always)]
            pub fn new<S: FloatSimd<F>>(span: Span<F>, $param: F) -> Self
            where
                Fx1<S, F>: $bound + GenericVector<Element = F>,
            {
                let w = $name::<Fx1<S, F>>::build(span.splat(), <Fx1<S, F>>::splat($param));
                $name {
                    span,
                    yr: lane0(w.yr),
                    yr_lo: lane0(w.yr_lo),
                    norm: lane0(w.norm),
                }
            }
        }

        #[thermite::no_panic_all]
        impl<V: $bound> $name<V> {
            #[doc = concat!("As [`new`](", stringify!($name), "::new), from a span and `", stringify!($param), "` that convert into `V`: per-lane parameters, or composite ones whose derivatives carry through the constants.")]
            #[inline(always)]
            pub fn new_v<A: IntoVector<V>, B: IntoVector<V>>(span: Span<A>, $param: B) -> Self {
                Self::build(span.into_vector(), $param.into_vector())
            }
        }
    };
}

bessel_window!(
    /// Kaiser: `$I_0(\beta \sqrt{1 - (a/R)^2}) / I_0(\beta)$`, with `beta` as in scipy and NumPy
    /// (`$\beta = \pi\alpha$`).
    ///
    /// Evaluated through the exponentially scaled `$I_0$`, as
    /// `$\tilde I_0(y)\,e^{y - \beta} / \tilde I_0(\beta)$`.
    Kaiser, beta: RealSpecialMath
);

#[thermite::no_panic_all]
impl<V: RealSpecialMath> Kaiser<V> {
    /// The constants, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, beta: V) -> Self {
        let i0e = beta.bessel_n_p::<Precision, Scaled<I>, 0>();
        let (yr, yr_lo) = ratio_dw(beta, span.half);
        Kaiser {
            span,
            yr,
            yr_lo,
            norm: V::ONE / i0e,
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealSpecialMath, S: IntoVector<V>> Profile<V, S> for Kaiser<S> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let (y, expo, expo_lo) = arg::<P, V>(&r, self.yr.into_vector(), self.yr_lo.into_vector(), span.half);
        y.bessel_n_p::<P, Scaled<I>, 0>() * exp_dw::<P, V>(expo, expo_lo) * self.norm.into_vector()
    }

    /// The jet in `$u = (r/R)^2$` from its Bessel-series coefficients, and the value from the
    /// profile itself.
    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let s = span_values(span);
        let mut w = bessel_u_jet::<V, C, 0>(self.yr.into_vector(), self.norm.into_vector(), &s, r.rr);
        w.c[0] = self.profile::<DefaultPolicy>(&s, values(&r));
        w
    }
}

/// The jet of `$\mathrm{norm}\, e^{-\beta} I_n(z)/z^n$`, `$n = k + $` `OFF` at derivative order
/// `k`, `$z = \beta\sqrt u$`, in `$u = (R^2 - a^2)/R^2$` from the `rr` jet (`$\beta = $` `yr R`):
/// Kaiser (`OFF = 0`) and I1-cosh (`OFF = 1`). Analytic in `u` up to the edge, with
/// `$\frac{d^k}{du^k} \frac{I_n(z)}{z^n} = (\beta^2/2)^k \frac{I_{n+k}(z)}{z^{n+k}}$`, from the
/// scaled `$I_n$` and the limit `$1/(2^n n!)$` at `z = 0`.
#[inline(always)]
#[thermite::no_panic]
fn bessel_u_jet<V, const C: usize, const OFF: usize>(yr: V, norm: V, s: &Span<V>, rr: TaylorJet<V, C>) -> TaylorJet<V, C>
where
    V: RealSpecialMath + JetMathVector,
{
    const { assert!(C + OFF <= 9, "Bessel window jets carry orders below 8") };
    let beta = yr * s.half;
    let u = rr * TaylorJet::constant(V::ONE / s.half_sq);
    let u0 = u.c[0];
    let mut h = u;
    h.c[0] = V::ZERO;
    let z0 = beta * u0.max(V::ZERO).sqrt();
    let mut q = [V::ZERO; 9];
    macro_rules! scaled_i {
        ($($n:literal),*) => {$(
            if const { C + OFF > $n && $n >= OFF } {
                q[$n] = z0.bessel_n::<Scaled<I>, $n>();
            }
        )*};
    }
    scaled_i!(0, 1, 2, 3, 4, 5, 6, 7, 8);
    let half_b2 = beta * beta * V::HALF;
    let scale = norm * (z0 - beta).exp();
    #[inline(always)]
    fn int<V: FloatVector>(n: usize) -> V {
        V::splat(<V::Element as FloatElement>::from_int(n as LargeInt))
    }
    // `z^n` and `1/(2^n n!)` at `n = OFF`.
    let (mut zn, mut lim) = if OFF == 1 { (z0, V::HALF) } else { (V::ONE, V::ONE) };
    let (mut fact, mut pk) = (V::ONE, V::ONE);
    let mut g = [V::ZERO; C];
    let mut k = 0;
    while k < C {
        if k > 0 {
            let n = int::<V>(k + OFF);
            (zn, lim, fact, pk) = (zn * z0, lim * V::HALF / n, fact * int::<V>(k), pk * half_b2);
        }
        let ratio = z0.cmp_eq(V::ZERO).select(lim, q[k + OFF] / zn);
        g[k] = scale * pk / fact * ratio;
        k += 1;
    }
    let mut w = TaylorJet::constant(g[C - 1]);
    let mut k = C - 1;
    while k > 0 {
        k -= 1;
        w = w * h + TaylorJet::constant(g[k]);
    }
    w
}

bessel_window!(
    /// Cosh (van der Maas): `$\cosh(\pi\alpha s)/\cosh(\pi\alpha)$`, `$s = \sqrt{1 - (a/R)^2}$`
    /// (Doerry, "Catalog of Window Taper Functions for Sidelobe Control", Sandia SAND2017-4042,
    /// 2017, section 4.39, without its DC normalization). A closed-form Kaiser approximation.
    ///
    /// Evaluated as `$e^{y - Y}(1 + e^{-2y})/(1 + e^{-2Y})$`, finite for any `alpha`.
    Cosh, alpha: RealMath
);

#[thermite::no_panic_all]
impl<V: RealMath> Cosh<V> {
    /// The constants, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, alpha: V) -> Self {
        let y = alpha * V::PI;
        let (yr, yr_lo) = ratio_dw(y, span.half);
        Cosh {
            span,
            yr,
            yr_lo,
            norm: V::ONE / (V::ONE + (-(y + y)).exp_p::<Precision>()),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Cosh<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let (y, expo, expo_lo) = arg::<P, V>(&r, self.yr.into_vector(), self.yr_lo.into_vector(), span.half);
        let tail = V::ONE + (-(y + y)).exp_p::<P>();
        exp_dw::<P, V>(expo, expo_lo) * tail * self.norm.into_vector()
    }
}

/// `$(1 - e^{-2y})/2y$`, 1 at `y = 0`.
#[inline(always)]
#[thermite::no_panic]
fn sinhc_scaled<P: Policy, V: RealMath>(y: V) -> V {
    let y2 = y + y;
    let h = (-(-y2).exp_m1_p::<P>()).approx_div_p::<P>(y2);
    y.cmp_eq(V::ZERO).select(V::ONE, h)
}

bessel_window!(
    /// Knab: `$\sinh(\pi\alpha s) / (s \sinh(\pi\alpha))$`, `$s = \sqrt{1 - (a/R)^2}$`, which is
    /// `$\mathrm{sinhc}(y)/\mathrm{sinhc}(Y)$` (Doerry 2017, section 4.41, without its DC
    /// normalization). Nonzero at the edge.
    ///
    /// Evaluated as `$e^{y - Y} h(y)/h(Y)$` with `$h(y) = \mathrm{sinhc}(y)\,e^{-y} = (1 - e^{-2y})/2y$`,
    /// finite for any `alpha`.
    Knab, alpha: RealMath
);

#[thermite::no_panic_all]
impl<V: RealMath> Knab<V> {
    /// The constants, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, alpha: V) -> Self {
        let y = alpha * V::PI;
        let (yr, yr_lo) = ratio_dw(y, span.half);
        Knab {
            span,
            yr,
            yr_lo,
            norm: V::ONE / sinhc_scaled::<Precision, V>(y),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Knab<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let (y, expo, expo_lo) = arg::<P, V>(&r, self.yr.into_vector(), self.yr_lo.into_vector(), span.half);
        sinhc_scaled::<P, V>(y) * exp_dw::<P, V>(expo, expo_lo) * self.norm.into_vector()
    }
}

bessel_window!(
    /// Modified first-order Bessel (I1-cosh, Kaiser 1964): `$\frac{I_1(y)/y}{I_1(Y)/Y}$`,
    /// `$y = \pi\alpha s$` (Doerry 2017, section 4.46, without its DC normalization). Its Fourier
    /// transform is closed-form. Nonzero at the edge, where `$I_1(y)/y \to 1/2$`.
    ///
    /// Evaluated through the scaled `$I_1$`, as `$e^{y - Y} (\tilde I_1(y)/y)/(\tilde I_1(Y)/Y)$`.
    I1Cosh, alpha: RealSpecialMath
);

#[thermite::no_panic_all]
impl<V: RealSpecialMath> I1Cosh<V> {
    /// The constants, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, alpha: V) -> Self {
        let y = alpha * V::PI;
        let (yr, yr_lo) = ratio_dw(y, span.half);
        I1Cosh {
            span,
            yr,
            yr_lo,
            norm: y / y.bessel_n_p::<Precision, Scaled<I>, 1>(),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealSpecialMath, S: IntoVector<V>> Profile<V, S> for I1Cosh<S> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let (y, expo, expo_lo) = arg::<P, V>(&r, self.yr.into_vector(), self.yr_lo.into_vector(), span.half);
        let ratio = y.bessel_n_p::<P, Scaled<I>, 1>().approx_div_p::<P>(y);
        let ratio = y.cmp_eq(V::ZERO).select(V::HALF, ratio);
        ratio * exp_dw::<P, V>(expo, expo_lo) * self.norm.into_vector()
    }

    /// The jet in `$u = (r/R)^2$` from its Bessel-series coefficients, and the value from the
    /// profile itself.
    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let s = span_values(span);
        let mut w = bessel_u_jet::<V, C, 1>(self.yr.into_vector(), self.norm.into_vector(), &s, r.rr);
        w.c[0] = self.profile::<DefaultPolicy>(&s, values(&r));
        w
    }
}
