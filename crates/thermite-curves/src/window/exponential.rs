//! Exponential windows: Gaussian and its relatives, the exponential (Poisson) family, and the
//! Planck taper.

use core::ops::{Add, Mul};

use thermite::{
    register::well_formed::WellFormedFloatElement,
    math::{
        RealMath,
        policy::{Policy, policies::Precision},
    },
    prelude::*,
};

use super::bessel::arg;
use super::cosine::Hann;
use super::util::{diff_dw, exp_dw, prod_dw, quot_dw, ratio_dw};
use super::{Fx1, Knots, Profile, Reduced, Span, Window, WindowQuadrature, integrate, lane0};

/// Gaussian, `$e^{-a^2 / 2\sigma^2}$`, truncated to the span (scipy `gaussian`, `sigma` its `std`
/// in input units). Nonzero at the edge.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Gaussian<S> {
    span: Span<S>,
    two_sigma2: S,
}

#[thermite::no_panic_all]
impl<S: Copy + Add<Output = S> + Mul<Output = S>> Gaussian<S> {
    /// The Gaussian window with standard deviation `sigma` on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, sigma: S) -> Self {
        let s2 = sigma * sigma;
        Gaussian {
            span,
            two_sigma2: s2 + s2,
        }
    }
}

// The confined Gaussian's edge factor `$1 - e^{-4kRd}$` is order 1. Planck's bump vanishes faster
// than any power, which is no order (its knots handle it).
stored_span!(Gaussian, GeneralizedGaussian, Exponential, PlanckTaper, ConfinedGaussian: 2, AvciNacaroglu);

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Gaussian<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, r: Reduced<V>) -> V {
        let (e, e_lo) = quot_dw::<P, V>(r.a2, r.a2_lo, self.two_sigma2.into_vector(), V::ZERO);
        exp_dw::<P, V>(-e, -e_lo)
    }
}

/// Generalized normal, `$e^{-\frac12 |a/\sigma|^{2p}}$` (scipy `general_gaussian`). `p = 1` is the
/// Gaussian, and large `p` approaches the rectangle.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct GeneralizedGaussian<S> {
    span: Span<S>,
    sigma2: S,
    p: S,
}

#[thermite::no_panic_all]
impl<S: Copy + Mul<Output = S>> GeneralizedGaussian<S> {
    /// The generalized normal window with scale `sigma` and shape `p` on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, sigma: S, p: S) -> Self {
        GeneralizedGaussian {
            span,
            sigma2: sigma * sigma,
            p,
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for GeneralizedGaussian<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, r: Reduced<V>) -> V {
        let q = r
            .a2
            .approx_div_p::<P>(self.sigma2.into_vector())
            .powf_p::<P>(self.p.into_vector());
        (-(q * V::HALF)).exp_p::<P>()
    }
}

/// Exponential (Poisson), `$e^{-a/\tau}$` (scipy `exponential`, `tau` in input units). Nonzero at
/// the edge.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Exponential<S> {
    span: Span<S>,
    tau: S,
}

#[thermite::no_panic_all]
impl<S> Exponential<S> {
    /// The exponential window with decay length `tau` on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, tau: S) -> Self {
        Exponential { span, tau }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for Exponential<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, r: Reduced<V>) -> V {
        let (e, e_lo) = quot_dw::<P, V>(r.a, V::ZERO, self.tau.into_vector(), V::ZERO);
        exp_dw::<P, V>(-e, -e_lo)
    }
}

/// Hann-Poisson, Hann times `$e^{-\alpha a/R}$`. No sidelobes for `$\alpha \ge 2$`.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct HannPoisson<S> {
    hann: Hann<S>,
    alpha: S,
}

#[thermite::no_panic_all]
impl<S> HannPoisson<S> {
    /// The Hann-Poisson window with decay `alpha` on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, alpha: S) -> Self {
        HannPoisson {
            hann: Hann::new(span),
            alpha,
        }
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Window<S> for HannPoisson<S> {
    const EDGE_HALF_ORDER: u32 = 4;

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.hann.span()
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for HannPoisson<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let (p, p_lo) = prod_dw::<P, V>(r.a, V::ZERO, self.alpha.into_vector());
        let (e, e_lo) = quot_dw::<P, V>(p, p_lo, span.half, V::ZERO);
        let decay = exp_dw::<P, V>(-e, -e_lo);
        self.hann.profile::<P>(span, r) * decay
    }
}

/// Planck taper: 1 over the middle and the `$C^\infty$` bump
/// `$1/(1 + e^{z})$`, `$z = D(D - 2d)/(d(D - d))$`, over the outer `$D = 2\varepsilon R$` of each
/// side (McKechan, Robinson, Sathyaprakash, "A tapering window for time-domain templates and
/// simulated signals in the detection of gravitational waves from coalescing compact binaries",
/// Class. Quantum Grav. 27, 2010, eq. 7, with `$\varepsilon \in (0, 1/2]$`).
///
/// `z` is the paper's `$\varepsilon/u + \varepsilon/(u - \varepsilon)$` over a common
/// denominator, and both ends of the taper are selected explicitly rather than reached through
/// an infinite `z`.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct PlanckTaper<S> {
    span: Span<S>,
    taper: S,
}

#[thermite::no_panic_all]
impl<S: Copy + Mul<Output = S>> PlanckTaper<S> {
    /// The Planck taper with taper fraction `epsilon` on `span`.
    #[inline(always)]
    pub fn new(span: Span<S>, epsilon: S) -> Self {
        PlanckTaper {
            span,
            taper: epsilon * span.width,
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for PlanckTaper<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, r: Reduced<V>) -> V {
        let big: V = self.taper.into_vector();
        let (m, m_lo) = diff_dw::<P, V>(big, r.d + r.d);
        let (n, n_lo) = prod_dw::<P, V>(m, m_lo, big);
        let (k, k_lo) = diff_dw::<P, V>(big, r.d);
        let (dd, dd_lo) = prod_dw::<P, V>(k, k_lo, r.d);
        let (z, z_lo) = quot_dw::<P, V>(n, n_lo, dd, dd_lo);
        let bump = V::ONE.approx_div_p::<P>(V::ONE + exp_dw::<P, V>(z, z_lo));
        let w = r.d.cmp_ge(big).select(V::ONE, bump);
        r.d.cmp_le(V::ZERO).select(V::ZERO, w)
    }

    /// The bump's ends, and points closing on each geometrically (`D/2, D/4, ...` from each).
    ///
    /// `$e^{-D/d}$` is smooth at both ends of the bump but not analytic, so no rule converges
    /// geometrically on a panel that touches one. Panels whose distance from the end is
    /// proportional to their width converge geometrically again: five levels a side bring the
    /// 16-point rule to tens of ulp and the 32-point rule to rounding.
    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        let (r, taper): (V, V) = (self.span.half.into_vector(), self.taper.into_vector());
        let mut k = Knots::one(r - taper);
        let mut step = taper;
        let mut level = 0;
        while level < PLANCK_LEVELS {
            step = step * V::HALF;
            k.push(r - step);
            k.push(r - (taper - step));
            level += 1;
        }
        k
    }
}

/// Levels of geometric refinement toward each end of the Planck bump.
const PLANCK_LEVELS: usize = 5;

/// Approximate confined Gaussian (Starosielec, Hagele, "Discrete-time windows with minimal RMS
/// bandwidth for given RMS temporal width", Signal Processing 102, 2014, in Wikipedia's form):
/// `$G(a) - G(R)\,\frac{G(a + 2R) + G(a - 2R)}{G(R) + G(3R)}$` with
/// `$G(t) = e^{-(t / 4R\sigma_t)^2}$`, `$\sigma_t$` relative to the full width `2R`.
///
/// Wikipedia's `N + 1`-point form is [`Sampling::Centered`](super::Sampling::Centered) over
/// those points.
///
/// That form is a difference that cancels to zero at the edge. With `$G(t) = e^{-kt^2}$` it
/// factors exactly into
/// `$\frac{G(a)}{1 + e^{-8kR^2}} \left(1 - e^{-4kRd}\right)\left(1 - e^{-4kR(R + a)}\right)$`,
/// which is evaluated instead: no cancellation, so relative accuracy holds to the edge.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct ConfinedGaussian<S> {
    span: Span<S>,
    k: S,
    k4r: S,
    c: S,
}

#[thermite::no_panic_all]
impl<F: WellFormedFloatElement> ConfinedGaussian<F> {
    /// The approximate confined Gaussian with relative temporal width `sigma_t` on `span`, its
    /// constants formed in the 1-lane register of ISA `S`.
    #[inline(always)]
    pub fn new<S: FloatSimd<F>>(span: Span<F>, sigma_t: F) -> Self
    where
        Fx1<S, F>: RealMath + GenericVector<Element = F>,
    {
        let w = ConfinedGaussian::<Fx1<S, F>>::build(span.splat(), <Fx1<S, F>>::splat(sigma_t));
        ConfinedGaussian {
            span,
            k: lane0(w.k),
            k4r: lane0(w.k4r),
            c: lane0(w.c),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath> ConfinedGaussian<V> {
    /// As [`new`](ConfinedGaussian::new), from a span and `sigma_t` that convert into `V`.
    #[inline(always)]
    pub fn new_v<A: IntoVector<V>, B: IntoVector<V>>(span: Span<A>, sigma_t: B) -> Self {
        Self::build(span.into_vector(), sigma_t.into_vector())
    }

    /// The constants, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, sigma_t: V) -> Self {
        let s = span.width * (sigma_t + sigma_t);
        let k = V::ONE / (s * s);
        let k4r = k * (span.width + span.width);
        ConfinedGaussian {
            span,
            k,
            k4r,
            c: V::ONE / (V::ONE + (-(k4r * span.width)).exp_p::<Precision>()),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for ConfinedGaussian<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let k4r: V = self.k4r.into_vector();
        let (e, e_lo) = prod_dw::<P, V>(r.a2, r.a2_lo, self.k.into_vector());
        let g_a = exp_dw::<P, V>(-e, -e_lo);
        let edge = -(-(k4r * r.d)).exp_m1_p::<P>();
        let far = -(-(k4r * (span.half + r.a))).exp_m1_p::<P>();
        self.c.into_vector() * g_a * edge * far
    }
}

/// Avci-Nacaroglu exponential, `$e^{\pi\alpha(\sqrt{1 - (a/R)^2} - 1)}$` (Doerry 2017, section
/// 4.40, without its DC normalization), a closed-form Kaiser approximation. The exponent is formed
/// as `$-\pi\alpha a^2 / (R(R + \sqrt{R^2 - a^2}))$`.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct AvciNacaroglu<S> {
    span: Span<S>,
    yr: S,
    yr_lo: S,
}

#[thermite::no_panic_all]
impl<F: WellFormedFloatElement> AvciNacaroglu<F> {
    /// The Avci-Nacaroglu window with shape `alpha` on `span`, its constants formed in the
    /// 1-lane register of ISA `S`.
    #[inline(always)]
    pub fn new<S: FloatSimd<F>>(span: Span<F>, alpha: F) -> Self
    where
        Fx1<S, F>: RealMath + GenericVector<Element = F>,
    {
        let w = AvciNacaroglu::<Fx1<S, F>>::build(span.splat(), <Fx1<S, F>>::splat(alpha));
        AvciNacaroglu {
            span,
            yr: lane0(w.yr),
            yr_lo: lane0(w.yr_lo),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath> AvciNacaroglu<V> {
    /// As [`new`](AvciNacaroglu::new), from a span and `alpha` that convert into `V`.
    #[inline(always)]
    pub fn new_v<A: IntoVector<V>, B: IntoVector<V>>(span: Span<A>, alpha: B) -> Self {
        Self::build(span.into_vector(), alpha.into_vector())
    }

    /// The constants, formed in `V`.
    #[inline(always)]
    fn build(span: Span<V>, alpha: V) -> Self {
        let (yr, yr_lo) = ratio_dw(alpha * V::PI, span.half);
        AvciNacaroglu { span, yr, yr_lo }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath, S: IntoVector<V>> Profile<V, S> for AvciNacaroglu<S> {
    jet_via_profile!();

    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let (_, expo, expo_lo) = arg::<P, V>(&r, self.yr.into_vector(), self.yr_lo.into_vector(), span.half);
        exp_dw::<P, V>(expo, expo_lo)
    }

    /// In `$\tau = \sqrt d$`: the profile's `$\sqrt{R^2 - a^2}$` sits outside an `exp`, which is
    /// not even, so it is a branch point at the edge that slows plain Gauss-Legendre to
    /// algebraic convergence, and is analytic in `$\tau$`.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        integrate::<P, V, S, Self, A, B, false, true>(self, a, b)
    }
}
