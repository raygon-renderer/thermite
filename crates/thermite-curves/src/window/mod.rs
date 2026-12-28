//! Window functions (tapers).
//!
//! A window is a struct holding its support, a [`Span`], and its parameters, with every
//! per-window constant precomputed at construction. The struct is generic over how its
//! parameters are stored: scalar parameters (`Hann<f64>`) are the same for every lane, vector
//! parameters (`Hann<f64x4>`) give each lane its own size and shape. [`Window<S>`] evaluates
//! in any `V` the storage `S` converts into through [`IntoVector`] and the window has a
//! [`Profile<V, S>`] in, so one scalar window evaluates at any width and on composites alike.
//! Each window's profile sets its own bound on `V`. Built from `Dual` parameters, a
//! window carries their derivatives through its constants, so `$\partial/\partial\beta$` and `$\partial/\partial R$` come out
//! alongside `$\partial/\partial t$`. Combinators take one storage type across their parts.
//!
//! Windows whose constants need only arithmetic take either storage in `new`. Those whose
//! constants need the math library (a Bessel normalization, a two-word ratio) take scalar
//! parameters in `new::<S>`, which forms the constants in the 1-lane register of ISA `S`
//! ([`Fx1`]), and anything that converts into `V` in `new_v` (name `V`: `Kaiser::<V>::new_v`).
//!
//! [`Profile::integral`] and [`Window::cell_average`] take their ends through [`IntoVector`]
//! too. When the window and the ends are all scalar, every lane has the same integral, so it is
//! computed once with the rule's nodes spread across the lanes. [`Uniform`] marks ends formed in
//! a vector as scalar.
//!
//! [`Window::eval_radial`] is any window's rotationally symmetric form (Huang's method,
//! `$w(\sqrt{x^2 + y^2})$`), evaluated from a squared radius.
//!
//! # Families
//!
//! | Family | Windows |
//! |---|---|
//! | Polynomial and rational | [`Rectangular`], [`Bartlett`], [`Welch`], [`Parzen`], [`Bohman`], [`Cauchy`] |
//! | Trigonometric | [`Hann`], [`CosineSum`] (Hamming, Blackman, Nuttall, Blackman-Harris, flat-tops via [`CosineSumCoeffs`]; Taylor via [`CosineSum::taylor`]), [`PowerCosine`], [`BartlettHann`], [`Tukey`], [`Vorbis`], [`Lanczos`] |
//! | Exponential | [`Gaussian`], [`GeneralizedGaussian`], [`ConfinedGaussian`], [`Exponential`], [`HannPoisson`], [`PlanckTaper`], [`AvciNacaroglu`] |
//! | Bessel and hyperbolic | [`Kaiser`], [`Cosh`], [`Knab`], [`I1Cosh`] |
//! | Reconstruction kernels | [`MitchellNetravali`], [`LanczosKernel`] |
//! | Adapters on a profile | [`Product`], [`Power`], [`Square`], [`Sqrt`], [`Pedestal`], [`PowerComplementary`], [`Taper`], [`Normalized`] |
//! | Adapters on the input | [`Asymmetric`], [`FadeIn`], [`FadeOut`], [`TimeWeighted`], [`CellAverage`] |
//!
//! Not provided, as they have no pointwise form: DPSS (Slepian) and the exact confined Gaussian
//! are eigenvectors, Kaiser-Bessel-derived is a running sum, and Dolph-Chebyshev and its
//! ultraspherical relatives are inverse DFTs of length `N`.
//!
//! # Precision
//!
//! The span is folded into the window rather than rescaling a unit-support kernel. Before any
//! rounding, the input `t` is reduced to its distance from the centre `a = |t - c|` and from the
//! edge `d = R - a`. For a sample index on a discrete span, both are exact: `c` and `R` are
//! integers or half-integers. For a continuous `t`, `d` is exact by Sterbenz wherever `a >= R/2`,
//! which is everywhere a window approaches its edge zero. Each window then evaluates in terms of
//! whichever of `a`, `d`, `$R^2 - a^2$` keeps it accurate relative to its own value, and the only
//! division by the span is one `approx_div`, so the policy decides between a true divide and a
//! reciprocal estimate.

use core::ops::{Add, Mul};

use thermite::{
    element::{FloatElement, FloatElementWithBits},
    math::{
        PrimalFloatProjection, PrimalProjection, RealMath,
        policy::{Policy, PrecisionPolicy},
    },
    prelude::*,
};

use thermite_jet::JetMathVector;
use thermite_quadrature::tables::gauss_legendre::GaussLegendreTables;

use crate::TaylorJet;

use util::{add_dw, lows_1d, lows_from_edge, lows_radial};

/// [`Profile::profile_jet`] for a window whose profile evaluates on jets: the profile itself, in
/// `TaylorJet`, on the window with its parameters [promoted](thermite::into_vector::Promote) to constant jets.
macro_rules! jet_via_profile {
    () => {
        #[inline(always)]
        fn profile_jet<const C: usize>(
            &self,
            span: &$crate::window::Span<$crate::TaylorJet<V, C>>,
            r: $crate::window::Reduced<$crate::TaylorJet<V, C>>,
        ) -> $crate::TaylorJet<V, C>
        where
            V: ::thermite::math::PrimalProjection<Primal = V> + ::thermite_jet::JetMathVector,
            S: ::thermite::prelude::IntoVector<V>,
        {
            let w = ::thermite::into_vector::Promote::<V>::promote::<$crate::TaylorJet<V, C>>(self);
            $crate::window::Profile::<$crate::TaylorJet<V, C>, $crate::TaylorJet<V, C>>::profile::<
                ::thermite::math::policy::DefaultPolicy,
            >(&w, span, r)
        }
    };
}

/// [`Window`] for windows that keep their span in a `span` field, each with its
/// [edge order](Window::EDGE_HALF_ORDER) in halves (0 if omitted).
macro_rules! stored_span {
    ($($name:ident $(: $order:expr)?),* $(,)?) => {$(
        #[thermite::no_panic_all]
        impl<S: Copy> $crate::window::Window<S> for $name<S> {
            $(const EDGE_HALF_ORDER: u32 = $order;)?

            #[inline(always)]
            fn span(&self) -> $crate::window::Span<S> {
                self.span
            }
        }
    )*};
}

mod adapters;
mod bessel;
mod coeffs;
mod cosine;
mod curve_impls;
mod exponential;
mod kernel;
mod polynomial;
mod sample;
mod util;

pub use adapters::{
    Asymmetric, CellAverage, FadeIn, FadeOut, Normalized, Pedestal, Power, PowerComplementary, Product, Sqrt,
    Square, Taper, TimeWeighted,
};
pub use bessel::{Cosh, I1Cosh, Kaiser, Knab};
pub use coeffs::CosineSumCoeffs;
pub use cosine::{BartlettHann, CosineSum, CosineTable, Hann, Lanczos, PowerCosine, Tukey, Vorbis};
pub use exponential::{
    AvciNacaroglu, ConfinedGaussian, Exponential, Gaussian, GeneralizedGaussian, HannPoisson, PlanckTaper,
};
pub use kernel::{LanczosKernel, MitchellNetravali};
pub use polynomial::{Bartlett, Bohman, Cauchy, Parzen, Rectangular, Welch};
pub use sample::{
    Edge, Layout, Resample, Weights, fill, fill_radial, quantize_weights, resample_weights, resample_weights_warp,
};

/// The 1-lane float vector of ISA `S` with element `F`, where the scalar constructors form
/// their constants: one lane of work, on the ISA's own instructions (FMA included).
pub type Fx1<S, F> = Vector<
    <S as SizedSimd<F, <F as FloatElementWithBits>::SignedBits, <F as FloatElementWithBits>::Bits>>::fx1,
>;

/// Lane 0, for the scalar constructors that form their constants in a vector.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn lane0<V: GenericVector>(v: V) -> V::Element {
    v.extract::<0>()
}

/// How sample indices `0..N` map onto a discrete window's support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// `w[0] = w[N-1]`, both on the edges: the filter-design form (scipy `sym=True`, MATLAB
    /// `'symmetric'`). A single sample is the centre of a half-width of 1/2, so its value is
    /// the window's peak, as in both.
    Symmetric,
    /// One period of an `N`-periodic window, `w[0]` on the edge and `w[N]` implied: the
    /// spectral-analysis form (scipy `sym=False`, MATLAB `'periodic'`, "DFT-even").
    Periodic,
    /// Samples at cell centres, half a sample in from each edge (scipy `cosine` and `taylor`,
    /// the Vorbis and MDCT windows).
    Centered,
    /// Every sample strictly inside, the zeros one sample beyond each end (MATLAB `triang`,
    /// the `L = N + 1` Bartlett, the approximate confined Gaussian).
    Open,
}

/// The support of a window: a centre `c` and half-width `R`, so `w` is nonzero on `[c - R, c + R]`.
///
/// A continuous span takes centred offsets (`c = 0`). A discrete span takes sample indices: `c`
/// and `R` are then integers or half-integers, so the reduction to `(a, d)` is exact.
#[derive(Clone, Copy, Debug, thermite::Promote)]
pub struct Span<S> {
    centre: S,
    half: S,
    half_sq: S,
    width: S,
}


#[thermite::no_panic_all]
impl<S: Copy + Add<Output = S> + Mul<Output = S>> Span<S> {
    /// Support `[centre - half, centre + half]`.
    #[inline(always)]
    pub fn new(centre: S, half: S) -> Self {
        Span {
            centre,
            half,
            half_sq: half * half,
            width: half + half,
        }
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Span<S> {
    /// The half-width `R`.
    #[inline(always)]
    pub fn half_width(&self) -> S {
        self.half
    }
}

/// The span in `V`, field by field: per lane where the storage is.
#[thermite::no_panic_all]
impl<V, S: IntoVector<V>> IntoVector<Span<V>> for Span<S> {
    const IS_VECTOR: bool = S::IS_VECTOR;

    #[inline(always)]
    fn into_vector(self) -> Span<V> {
        Span {
            centre: self.centre.into_vector(),
            half: self.half.into_vector(),
            half_sq: self.half_sq.into_vector(),
            width: self.width.into_vector(),
        }
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement> Span<E> {
    /// Support `[-half_width, half_width]`, evaluated at centred offsets.
    #[inline(always)]
    pub fn continuous(half_width: E) -> Self {
        Self::new(E::ZERO, half_width)
    }

    /// `len` samples, evaluated at indices `0..len` held in a float vector.
    ///
    /// `len` must be below `$2^{24}$` for `f32` (`$2^{53}$` for `f64`), so every index is exact.
    #[inline(always)]
    pub fn discrete(len: u32, sampling: Sampling) -> Self {
        let (c2, r2) = discrete_doubled(len as i64, sampling);
        let half = E::from_ratio(1, 2);
        Self::new(E::from_int(c2) * half, E::from_int(r2) * half)
    }

    /// This span splatted across `V`, to build a window's constants in.
    #[inline(always)]
    pub(crate) fn splat<V: GenericVector<Element = E>>(&self) -> Span<V> {
        Span {
            centre: V::splat(self.centre),
            half: V::splat(self.half),
            half_sq: V::splat(self.half_sq),
            width: V::splat(self.width),
        }
    }
}

#[thermite::no_panic_all]
impl<V: RealMath> Span<V> {
    /// Support `[-half_width, half_width]` with a half-width per lane.
    #[inline(always)]
    pub fn continuous_v(half_width: V) -> Self {
        Self::new(V::ZERO, half_width)
    }

    /// As [`discrete`](Span::discrete), with a length per lane, each a whole number.
    #[inline(always)]
    pub fn discrete_v(len: V, sampling: Sampling) -> Self {
        let n1 = len - V::ONE;
        match sampling {
            Sampling::Symmetric => {
                let twice = n1.cmp_eq(V::ZERO).select(V::ONE, n1);
                Self::new(n1 * V::HALF, twice * V::HALF)
            }
            Sampling::Periodic => Self::new(len * V::HALF, len * V::HALF),
            Sampling::Centered => Self::new(n1 * V::HALF, len * V::HALF),
            Sampling::Open => Self::new(n1 * V::HALF, (len + V::ONE) * V::HALF),
        }
    }
}

/// `(2c, 2R)` for a discrete span of `len` samples, in integers.
const fn discrete_doubled(len: i64, sampling: Sampling) -> (i64, i64) {
    match sampling {
        // One sample sits at the centre. It needs a width for the profiles to divide by.
        Sampling::Symmetric if len == 1 => (0, 1),
        Sampling::Symmetric => (len - 1, len - 1),
        Sampling::Periodic => (len, len),
        Sampling::Centered => (len - 1, len),
        Sampling::Open => (len - 1, len + 1),
    }
}

/// The input reduced against a [`Span`], handed to [`Profile::profile`]. Only the fields a window
/// reads survive inlining.
#[derive(Clone, Copy, Debug)]
pub struct Reduced<V> {
    /// Distance from the centre, `|t - c|`.
    pub a: V,
    /// `$a^2$`. Exact `$r^2$` on the radial path.
    pub a2: V,
    /// Distance from the edge, `R - a`. Negative outside the support.
    pub d: V,
    /// `$R^2 - a^2$`, formed as `d (R + a)`. Exact `$R^2 - r^2$` near the edge on the radial path.
    pub rr: V,
    /// The rounding error of `a2`, so `a2 + a2_lo` is `$a^2$` exactly. Zero below `Best`
    /// precision, or on a backend without bit access.
    pub a2_lo: V,
    /// The rounding error of `rr`, likewise.
    pub rr_lo: V,
}

/// A window function with parameters stored as `S`: a [`Span`] and, through [`Profile`], a
/// profile over the reduced input in each evaluation type `V`.
///
/// Every method is generic over `V` and bounded on what it needs. It is available where the
/// window has a [`Profile`] in `V`, so each window's own math bound decides which `V` it reaches.
/// The reduction, the zero outside the support, and the radial form are shared. Windows written
/// in `a2` or `rr` get the radial form without a square-root rounding.
///
/// `S` is how the window is stored, so its [`IS_VECTOR`](IntoVector::IS_VECTOR) says whether
/// the window can differ per lane. Combinators take one `S` across their parts.
pub trait Window<S>: Copy {
    /// The window's edge order in **half-powers of `d`**: the window vanishes at its edge like
    /// `$w \sim d^m$`, and this is `2m`. Hann (`$d^2$`) is 4, Bartlett and Welch (`d`) 2,
    /// `$\sqrt{\mathrm{Welch}}$` (`$d^{1/2}$`) 1, and Kaiser, nonzero at the edge, 0.
    ///
    /// Composed windows read it to pick their integration rule at the edge: an integrand
    /// `$d^m g(d)$` with `g` analytic is analytic in `d` for whole `m`, and in `$\sqrt d$` for
    /// half-odd `m`, so an odd value integrates in `$\sqrt d$`. 0 by default, and also for
    /// windows whose order is a runtime parameter, which keeps the plain rule. A branch point
    /// inside the edge factor (Avci-Nacaroglu's `$\sqrt{R^2 - a^2}$` in an exponent) is not an
    /// order, and such a window picks its own rule.
    const EDGE_HALF_ORDER: u32 = 0;

    /// The window's support, as stored.
    fn span(&self) -> Span<S>;

    /// The average over the cell of width `h` centred on `t`, `$\frac1h \int_{t - h/2}^{t + h/2} w$`:
    /// the weight for data that are cell averages (pixels under area sampling, histogram bins)
    /// rather than point samples. Over a grid of cells the weights sum to the window's area
    /// divided by `h` exactly, up to rounding.
    #[inline(always)]
    fn cell_average<P: Policy, V, T: IntoVector<V>, H: IntoVector<V>>(&self, t: T, h: H) -> V
    where
        V: WindowQuadrature,
        S: IntoVector<V>,
        Self: Profile<V, S>,
    {
        let (t, h): (V, V) = (t.into_vector(), h.into_vector());
        let half = h * V::HALF;
        let area = if const { T::IS_VECTOR || H::IS_VECTOR } {
            self.integral::<P, V, V>(t - half, t + half)
        } else {
            self.integral::<P, _, _>(Uniform(t - half), Uniform(t + half))
        };
        area.approx_div_p::<P>(h)
    }

    /// The window at `t`: a centred offset on a continuous span, or a sample index on a discrete
    /// one, and zero outside the support.
    #[inline(always)]
    fn eval<P: Policy, V: RealMath>(&self, t: V) -> V
    where
        S: IntoVector<V>,
        Self: Profile<V, S>,
    {
        let s: Span<V> = self.span().into_vector();
        let r = reduce::<P, _>((t - s.centre).abs(), s.half);
        clip(r.d, self.profile::<P>(&s, r))
    }

    /// The rotationally symmetric form at squared radius `r2`, `$w(\sqrt{r_2})$`. The span's
    /// centre is ignored.
    #[inline(always)]
    fn eval_radial<P: Policy, V: RealMath>(&self, r2: V) -> V
    where
        S: IntoVector<V>,
        Self: Profile<V, S>,
    {
        let s: Span<V> = self.span().into_vector();
        let r = reduce_radial::<P, _>(r2, &s);
        clip(r.d, self.profile::<P>(&s, r))
    }
}

/// A window's profile in `V`: the part each window writes. `V` is a trait parameter so each
/// impl sets its own bound on it (`RealMath` for most, `RealSpecialMath` for the Bessel
/// windows), and so adapters can require their parts' profiles in the same `V`.
pub trait Profile<V: RealMath, S>: Window<S> {
    /// The window's value at a point inside the support (`d >= 0`), given its support in `V`.
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V;

    /// The profile's jet, given the support and the reduced input as jets (the input is reduced
    /// once, in jet arithmetic, as a value is). Plain vectors only. Windows whose profile
    /// evaluates on jets take it from that profile, and the others compose or hand-write it.
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>;

    /// Distances from the centre, inside the support, where the profile is not smooth (a
    /// derivative jumps). Integrators split there (see [`Knots`]). The centre itself is always
    /// a split point and never needs listing. None by default.
    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        Knots::none()
    }

    /// `$\int_a^b w(t)\,dt$`, in input coordinates, `a <= b`. The part outside the support is zero.
    ///
    /// By default Gauss-Legendre on panels split at the centre, the [knots](Self::knots) and
    /// the support's edges, so each panel is smooth: 8 points per panel below `Average`
    /// precision, 16 at it, 32 from `Best`. The nodes are placed by distance from the edge, as
    /// a point evaluation reduces them, so a cell at the edge keeps its relative accuracy.
    /// Polynomial windows override this with their exact integrals.
    ///
    /// When the window and both ends are scalar, every lane has the same integral: it is
    /// computed once with the nodes spread across the lanes, and splatted.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
        S: IntoVector<V>,
    {
        integrate::<P, V, S, Self, A, B, false, false>(self, a, b)
    }
}

/// Zero outside the support. NaN input stays NaN.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn clip<V: RealMath>(d: V, w: V) -> V {
    d.cmp_lt(V::ZERO).select(V::ZERO, w)
}

/// The 1D reduction for a distance `a` from the centre against half-width `half`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn reduce<P: Policy, V: RealMath>(a: V, half: V) -> Reduced<V> {
    let d = half - a;
    let (a2_lo, rr_lo) = lows_1d::<P, _>(a, half);
    Reduced {
        a,
        a2: a * a,
        d,
        rr: d * (half + a),
        a2_lo,
        rr_lo,
    }
}

/// The radial reduction for a squared radius `r2` against `span`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn reduce_radial<P: Policy, V: RealMath>(r2: V, span: &Span<V>) -> Reduced<V> {
    let a = r2.sqrt();
    let rr = span.half_sq - r2;
    // `d` and `rr` round apart: on the rim `rr` can be below 0 where `d` is 0, inside.
    let past = rr.cmp_lt(V::ZERO);
    Reduced {
        a,
        a2: r2,
        d: span.half - a,
        rr: past.select(V::ZERO, rr),
        a2_lo: V::ZERO,
        rr_lo: past.select(V::ZERO, lows_radial::<P, _>(span.half_sq, r2)),
    }
}

/// The 1D reduction from an exact distance `d` to the edge, against half-width `half`: `a`
/// is formed from `d`, so `d` keeps its exactness. Under `Best` the second words account for
/// `a`'s rounding.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn reduce_from_edge<P: Policy, V: RealMath>(d: V, half: V) -> Reduced<V> {
    let a = half - d;
    let (a2_lo, rr_lo) = lows_from_edge::<P, _>(d, half);
    Reduced {
        a,
        a2: a * a,
        d,
        rr: d * (half + a),
        a2_lo,
        rr_lo,
    }
}

/// The element of a vector's primal type, which carries the quadrature tables.
pub type PrimalElement<V> = <<V as PrimalProjection>::Primal as GenericVector>::Element;

/// A window vector that can integrate: its primal element has Gauss-Legendre tables. Every
/// float vector and `Dual` qualify.
pub trait WindowQuadrature:
    RealMath + IntoVector<Self> + PrimalFloatProjection<Primal: GenericVector<Element: GaussLegendreTables>>
{
}

impl<V> WindowQuadrature for V where
    V: RealMath + IntoVector<V> + PrimalFloatProjection<Primal: GenericVector<Element: GaussLegendreTables>>
{
}

/// `[a, b]` within the support, as one range of edge distances `[d0, d1]` per side of the
/// centre (positive side first, empty as `d0 == d1`). For the exact integrals of the
/// polynomial windows, which integrate in `d`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn edge_ranges<V: RealMath, A: IntoVector<V>, B: IntoVector<V>>(a: A, b: B, span: &Span<V>) -> [(V, V); 2] {
    let (a, b): (V, V) = (a.into_vector(), b.into_vector());
    let (lo, hi) = (a - span.centre, b - span.centre);
    let (p0, p1) = (clamp_distance(lo, span.half), clamp_distance(hi, span.half));
    let (n0, n1) = (clamp_distance(-hi, span.half), clamp_distance(-lo, span.half));
    [(span.half - p1, span.half - p0), (span.half - n1, span.half - n0)]
}

/// `x` clamped to `[0, half]`.
#[inline(always)]
#[thermite::no_panic]
fn clamp_distance<V: RealMath>(x: V, half: V) -> V {
    let x = x.cmp_lt(V::ZERO).select(V::ZERO, x);
    x.cmp_gt(half).select(half, x)
}

/// [`quadrature`] with the rule the policy picks: 8 points per panel below `Average`, 16 at
/// it, 32 from `Best`.
///
/// Measured against 34-digit references, worst over cell positions: analytic windows reach
/// binary64 with 4-8 points on cells up to an eighth of the support, 12-16 on the whole support,
/// and 24 for `HFT248D` over the whole support. Binary32 with half that.
#[inline(always)]
pub(super) fn integrate<P, V, S, W, A, B, const SQUARE: bool, const SQRT_EDGE: bool>(w: &W, a: A, b: B) -> V
where
    P: Policy,
    V: WindowQuadrature,
    S: IntoVector<V>,
    W: Profile<V, S>,
    A: IntoVector<V>,
    B: IntoVector<V>,
{
    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        quadrature::<P, V, S, W, A, B, SQUARE, SQRT_EDGE, 16>(w, a, b, &<PrimalElement<V>>::GL32)
    } else if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
        quadrature::<P, V, S, W, A, B, SQUARE, SQRT_EDGE, 8>(w, a, b, &<PrimalElement<V>>::GL16)
    } else {
        quadrature::<P, V, S, W, A, B, SQUARE, SQRT_EDGE, 4>(w, a, b, &<PrimalElement<V>>::GL8)
    }
}

/// A vector known to hold one value in every lane: passes ends formed in `V` (a cell's edges,
/// a support's ends) to [`Profile::integral`] without losing the scalar path.
///
/// Only plain vectors take the scalar path this way. The scalar path sums the lanes of the
/// primal, so a composite (`Dual`, a jet) would lose its derivative parts there: a composite
/// `Uniform` stays per lane.
#[derive(Clone, Copy, Debug)]
pub struct Uniform<V>(pub V);

#[thermite::no_panic_all]
impl<V: GenericVector> IntoVector<V> for Uniform<V> {
    const IS_VECTOR: bool = V::IS_COMPOSITE;

    #[inline(always)]
    fn into_vector(self) -> V {
        self.0
    }
}

/// A rule node as a vector.
#[inline(always)]
#[thermite::no_panic]
fn node<V: WindowQuadrature>(x: PrimalElement<V>) -> V {
    V::from_primal(<V::Primal as GenericVector>::splat(x))
}

/// `$\int_a^b w^m$` (`m` 1, or 2 with `SQUARE`) by the half-rule `rule` on each smooth panel.
///
/// Works by distance from the centre on each side of it: a side's part of `[a, b]` is a range
/// of distances, split at the knots, and each panel's nodes are placed by distance from the
/// edge, `d = R - a`, and evaluated through [`reduce_from_edge`].
///
/// With `SQRT_EDGE` each panel is integrated in `$\tau = \sqrt d$` instead
/// (`$\int f\,dd = \int f(\tau^2)\,2\tau\,d\tau$`), which makes a profile analytic in
/// `$\sqrt{d}$` (a `$\sqrt{R^2 - a^2}$` outside an even function) analytic in `$\tau$`, so the
/// rule converges exponentially again.
///
/// When the window and both ends are scalar, every lane would compute the same integral, so
/// instead the rule's nodes are spread across the lanes and the lanes summed at the end.
#[inline(always)]
pub(super) fn quadrature<P, V, S, W, A, B, const SQUARE: bool, const SQRT_EDGE: bool, const M: usize>(
    w: &W,
    a: A,
    b: B,
    rule: &[[PrimalElement<V>; 2]; M],
) -> V
where
    P: Policy,
    V: WindowQuadrature,
    S: IntoVector<V>,
    W: Profile<V, S>,
    A: IntoVector<V>,
    B: IntoVector<V>,
{
    let (a, b): (V, V) = (a.into_vector(), b.into_vector());
    if const { S::IS_VECTOR || A::IS_VECTOR || B::IS_VECTOR } {
        quadrature_in::<P, V, S, W, SQUARE, SQRT_EDGE, false, M>(w, a, b, rule)
    } else {
        quadrature_in::<P, V, S, W, SQUARE, SQRT_EDGE, true, M>(w, a, b, rule)
    }
}

/// [`quadrature`]'s body. With `SPREAD`, `a`, `b` and the window are uniform across the lanes:
/// each step evaluates `LANES` distinct nodes of one panel (the tail padded with weight-0 nodes
/// at the panel's midpoint), and the lanes are summed at the end.
#[thermite::dispatch(V, outline)]
fn quadrature_in<P, V, S, W, const SQUARE: bool, const SQRT_EDGE: bool, const SPREAD: bool, const M: usize>(
    w: &W,
    a: V,
    b: V,
    rule: &[[PrimalElement<V>; 2]; M],
) -> V
where
    P: Policy,
    V: WindowQuadrature,
    S: IntoVector<V>,
    W: Profile<V, S>,
{
    let zero = V::ZERO;
    // The rule's positive nodes and weights, for loading `LANES` at a time.
    let (mut xs, mut ws) = ([PrimalElement::<V>::ZERO; M], [PrimalElement::<V>::ZERO; M]);
    if const { SPREAD } {
        let mut k = 0;
        while k < M {
            (xs[k], ws[k]) = (rule[k][0], rule[k][1]);
            k += 1;
        }
    }
    let s: Span<V> = w.span().into_vector();
    let (lo, hi) = (a - s.centre, b - s.centre);
    let (bounds, n) = w.knots().panels(s.half);
    // `panels` returns at most `bounds.len()`. The clamp makes the panel loop's
    // indexing check-free.
    let n = n.min(bounds.len());
    let (mut acc, mut acc_lo) = (zero, zero);

    // Distances covered on the positive side, then the negative side.
    let sides = [
        (lo.cmp_lt(zero).select(zero, lo), hi.cmp_lt(zero).select(zero, hi)),
        (
            (-hi).cmp_lt(zero).select(zero, -hi),
            (-lo).cmp_lt(zero).select(zero, -lo),
        ),
    ];
    for (from, to) in sides {
        let mut i = 0;
        while i + 1 < n {
            let a0 = bounds[i].cmp_lt(from).select(from, bounds[i]);
            let a1 = bounds[i + 1].cmp_gt(to).select(to, bounds[i + 1]);
            if a1.cmp_gt(a0).any() {
                // By distance from the edge, or its square root.
                let (mut d0, mut d1) = (s.half - a1, s.half - a0);
                d1 = d1.cmp_lt(d0).select(d0, d1);
                // The rounded root moves the panel's ends by `eps d`: rescale to the exact width,
                // or a narrow cell far from the edge loses `R / h` ulp.
                let mut width_fix = V::ONE;
                if const { SQRT_EDGE } {
                    let width = d1 - d0;
                    (d0, d1) = (d0.sqrt(), d1.sqrt());
                    let mapped = (d1 - d0) * (d1 + d0);
                    width_fix = mapped.cmp_gt(zero).select(width.approx_div_p::<P>(mapped), width_fix);
                }
                let dh = (d1 - d0) * V::HALF;
                let dm = d0 + dh;
                let mut sum = zero;
                if const { SPREAD } {
                    let mut k = 0;
                    while k < M {
                        let x = V::from_primal(<V::Primal as GenericVector>::from_slice_or(&xs[k..], PrimalElement::<V>::ZERO));
                        let wt = V::from_primal(<V::Primal as GenericVector>::from_slice_or(&ws[k..], PrimalElement::<V>::ZERO));
                        sum = node_pair::<P, V, S, W, SQUARE, SQRT_EDGE>(w, &s, dm, dh * x).mul_adde(wt, sum);
                        k += V::LANES;
                    }
                } else {
                    for [x, wt] in rule {
                        sum = node_pair::<P, V, S, W, SQUARE, SQRT_EDGE>(w, &s, dm, dh * node::<V>(*x))
                            .mul_adde(node::<V>(*wt), sum);
                    }
                }
                (acc, acc_lo) = add_dw(acc, acc_lo, sum * (dh * width_fix), zero);
            }
            i += 1;
        }
    }
    if const { SPREAD } {
        let total = acc.to_primal().sum_elements() + acc_lo.to_primal().sum_elements();
        return V::from_primal(<V::Primal as GenericVector>::splat(total));
    }
    acc + acc_lo
}

/// `$f(m + o) + f(m - o)$` for the integrand `f` (the profile, squared with `SQUARE`, times
/// `$2\tau$` in `$\tau$` with `SQRT_EDGE`), at edge distances (or their roots) `m +- o`.
#[inline(always)]
fn node_pair<P, V, S, W, const SQUARE: bool, const SQRT_EDGE: bool>(w: &W, s: &Span<V>, m: V, o: V) -> V
where
    P: Policy,
    V: WindowQuadrature,
    S: IntoVector<V>,
    W: Profile<V, S>,
{
    let mut pair = V::ZERO;
    for u in [m + o, m - o] {
        let d = if SQRT_EDGE { u * u } else { u };
        let v = w.profile::<P>(s, reduce_from_edge::<P, _>(d, s.half));
        let v = if SQUARE { v * v } else { v };
        pair = if SQRT_EDGE { (u + u).mul_adde(v, pair) } else { pair + v };
    }
    pair
}

/// Most knots a window reports.
pub const MAX_KNOTS: usize = 16;

/// The points, as distances from the centre, where a window's profile is not smooth.
///
/// Gauss-Legendre quadrature converges exponentially on a smooth integrand but only
/// algebraically across a kink, so an integral over a window (its area, equivalent noise
/// bandwidth, a numerical Fourier transform) splits its panels at these points. Per lane, in any
/// order. Values outside `[0, R]` are clamped.
#[derive(Clone, Copy, Debug)]
pub struct Knots<V> {
    at: [V; MAX_KNOTS],
    len: usize,
}

#[thermite::no_panic_all]
impl<V: RealMath> Knots<V> {
    /// No knots.
    #[inline(always)]
    pub fn none() -> Self {
        Knots {
            at: [V::ZERO; MAX_KNOTS],
            len: 0,
        }
    }

    /// One knot at distance `a`.
    #[inline(always)]
    pub fn one(a: V) -> Self {
        let mut k = Self::none();
        k.push(a);
        k
    }

    /// Adds a knot at distance `a`.
    ///
    /// # Panics
    ///
    /// Past [`MAX_KNOTS`].
    #[inline(always)]
    #[may_panic]
    pub fn push(&mut self, a: V) {
        assert!(self.len < MAX_KNOTS, "a window reports at most MAX_KNOTS knots");
        self.at[self.len] = a;
        self.len += 1;
    }

    /// Both sets of knots, as far as [`MAX_KNOTS`] holds them. A knot left out only slows the
    /// convergence of the panel it falls in.
    #[inline(always)]
    pub fn merge(mut self, other: Self) -> Self {
        for &a in other.as_slice() {
            if self.len < MAX_KNOTS {
                self.push(a);
            }
        }
        self
    }

    /// Every knot moved out by `by`.
    #[inline(always)]
    pub fn shifted(mut self, by: V) -> Self {
        for a in &mut self.at[..self.len] {
            *a = *a + by;
        }
        self
    }

    /// The knots.
    #[inline(always)]
    pub fn as_slice(&self) -> &[V] {
        &self.at[..self.len]
    }

    /// The panel boundaries over `[0, half]`: 0, the knots clamped and sorted per lane, then
    /// `half`. Returns the boundaries and how many are used.
    #[inline(always)]
    pub(super) fn panels(&self, half: V) -> ([V; MAX_KNOTS + 2], usize) {
        let mut b = [V::ZERO; MAX_KNOTS + 2];
        // `push` keeps `len <= MAX_KNOTS`; the clamp never binds.
        let n = self.len.min(MAX_KNOTS);
        let mut i = 0;
        while i < n {
            let a = self.at[i];
            let a = a.cmp_lt(V::ZERO).select(V::ZERO, a);
            b[i + 1] = a.cmp_gt(half).select(half, a);
            i += 1;
        }
        // Insertion sort, lane-wise by min/max swaps.
        i = 2;
        while i <= n {
            let mut j = i;
            while j > 1 {
                let (x, y) = (b[j - 1], b[j]);
                let swap = y.cmp_lt(x);
                b[j - 1] = swap.select(y, x);
                b[j] = swap.select(x, y);
                j -= 1;
            }
            i += 1;
        }
        b[n + 1] = half;
        (b, n + 2)
    }
}

