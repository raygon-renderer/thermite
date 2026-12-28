//! Adapters: windows built from other windows.
//!
//! Those that transform a window's profile ([`Product`], [`Power`], [`Pedestal`],
//! [`PowerComplementary`], [`Taper`], [`Normalized`]) are themselves [`Window`]s: they keep the
//! zero outside the support, nest in each other, and have a radial form. Those that need the
//! signed offset from the centre ([`Asymmetric`], [`FadeIn`], [`FadeOut`], [`TimeWeighted`]) or
//! integrate ([`CellAverage`]) only evaluate, through their own `eval`.
//!
//! The profile adapters keep relative accuracy at the edge wherever their inputs have it:
//! products and powers of relatively accurate values stay relatively accurate, and
//! [`PowerComplementary`] forms `$\sin(\pi w / 2)$` through `sin_pi`.

use core::ops::{Add, Mul};

use thermite::{
    element::FloatElement,
    math::{
        RealMath,
        policy::{DefaultPolicy, Policy, policies::Precision},
    },
    prelude::*,
};

use thermite::math::PrimalProjection;
use thermite_jet::JetMathVector;

use super::util::{add_dw, quot_dw, sqrt_dw};
use crate::TaylorJet;
use super::{
    Knots, PrimalElement, Profile, Reduced, Span, Uniform, Window, WindowQuadrature, clip, edge_ranges, integrate,
    lane0, reduce, reduce_from_edge,
};
use thermite::LargeInt;

/// The product of two windows, `$w_a w_b$`: Planck-Bessel (Planck times Kaiser), Hann-Poisson,
/// a Lanczos kernel as sinc times a [`Lanczos`](super::Lanczos) window.
///
/// The support is `A`'s. `B` is evaluated at the same distance from the centre against its own
/// half-width (and is zero past it), so both should share a centre.
#[derive(Clone, Copy, Debug)]
pub struct Product<A, B> {
    a: A,
    b: B,
}

#[thermite::no_panic_all]
impl<A, B> Product<A, B> {
    /// `a` times `b`, on `a`'s support.
    #[inline(always)]
    pub fn new(a: A, b: B) -> Self {
        Product { a, b }
    }
}

impl<S, A: Window<S>, B: Window<S>> Window<S> for Product<A, B> {
    /// The sum of the parts' orders, for parts on the same support.
    const EDGE_HALF_ORDER: u32 = A::EDGE_HALF_ORDER + B::EDGE_HALF_ORDER;

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.a.span()
    }
}

impl<V: RealMath, S: IntoVector<V>, A: Profile<V, S>, B: Profile<V, S>> Profile<V, S> for Product<A, B> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let sb: Span<V> = self.b.span().into_vector();
        let rb = reduce::<P, _>(r.a, sb.half);
        self.a.profile::<P>(span, r) * clip(rb.d, self.b.profile::<P>(&sb, rb))
    }

    /// As [`profile`](Profile::profile), on jets.
    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let sb: Span<TaylorJet<V, C>> = thermite::into_vector::Promote::<V>::promote(&self.b.span());
        let rb = reduce::<DefaultPolicy, _>(r.a, sb.half);
        self.a.profile_jet(span, r) * clip(rb.d, self.b.profile_jet(&sb, rb))
    }

    /// Both windows' knots, and `B`'s edge, where it is clipped.
    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        let mut k = self.a.knots().merge(self.b.knots());
        k.push(self.b.span().half.into_vector());
        k
    }

    /// The default rule, in `$\sqrt d$` when the [edge order](Window::EDGE_HALF_ORDER) is half-odd.
    #[inline(always)]
    fn integral<P: Policy, X: IntoVector<V>, Y: IntoVector<V>>(&self, a: X, b: Y) -> V
    where
        V: WindowQuadrature,
    {
        integrate_by_order::<P, V, S, Self, X, Y>(self, a, b)
    }
}

/// The default rule for `w` by its [edge order](Window::EDGE_HALF_ORDER): in `$\sqrt d$` when it is
/// half-odd.
#[inline(always)]
fn integrate_by_order<P, V, S, W, X, Y>(w: &W, a: X, b: Y) -> V
where
    P: Policy,
    V: WindowQuadrature,
    S: IntoVector<V>,
    W: Profile<V, S>,
    X: IntoVector<V>,
    Y: IntoVector<V>,
{
    if const { W::EDGE_HALF_ORDER % 2 == 1 } {
        integrate::<P, V, S, W, X, Y, false, true>(w, a, b)
    } else {
        integrate::<P, V, S, W, X, Y, false, false>(w, a, b)
    }
}

impl<S, A: crate::Curve<1, S>, B: crate::Curve<1, S>> crate::Curve<1, S> for Product<A, B> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.a.segments() + self.b.segments()
    }
}

/// A window raised to a power, `$w^p$`: the sinc powers (Fejer `p = 2`, de la Vallee Poussin
/// `p = 4` of [`Lanczos`](super::Lanczos)), Avci-Nacaroglu's powers of [`Cosh`](super::Cosh),
/// and the square roots used as STFT analysis/synthesis pairs.
///
/// NaN where the window is negative (flat-tops' negative lobes, reconstruction kernels) and `p`
/// is not an integer. For `p = 2` and `p = 1/2`, [`Square`] and [`Sqrt`] are exact.
#[derive(Clone, Copy, Debug)]
pub struct Power<W, S> {
    w: W,
    p: S,
}

#[thermite::no_panic_all]
impl<W, S> Power<W, S> {
    /// `w` to the power `p`.
    #[inline(always)]
    pub fn new(w: W, p: S) -> Self {
        Power { w, p }
    }
}

impl<W: Window<S>, S: Copy> Window<S> for Power<W, S> {
    // `m p` with a runtime `p`: 0, the plain rule, for windows composed with it. Its own
    // integral picks per lane.

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.w.span()
    }
}

impl<V: RealMath, W: Profile<V, S>, S: IntoVector<V>> Profile<V, S> for Power<W, S> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        self.w.profile::<P>(span, r).powf_p::<P>(self.p.into_vector())
    }

    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        self.w.profile_jet(span, r).powf_p::<DefaultPolicy>(thermite::into_vector::promote_value(self.p))
    }

    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        self.w.knots()
    }

    /// The default rule, in `$\sqrt d$` in the lanes where `$w^p \sim d^{mp}$` has a branch point
    /// at the edge (`mp` not whole, `m` the inner window's [edge order](Window::EDGE_HALF_ORDER)).
    #[inline(always)]
    fn integral<P: Policy, X: IntoVector<V>, Y: IntoVector<V>>(&self, a: X, b: Y) -> V
    where
        V: WindowQuadrature,
    {
        if const { W::EDGE_HALF_ORDER == 0 } {
            return integrate::<P, V, S, Self, X, Y, false, false>(self, a, b);
        }
        let half_m = V::splat(<V::Element as FloatElement>::from_int(W::EDGE_HALF_ORDER as LargeInt)) * V::HALF;
        let mp = half_m * self.p.into_vector();
        let whole = mp.floor().cmp_eq(mp);
        if whole.all() {
            integrate::<P, V, S, Self, X, Y, false, false>(self, a, b)
        } else if !whole.any() {
            integrate::<P, V, S, Self, X, Y, false, true>(self, a, b)
        } else {
            // Mixed lanes: `p` is per lane, so the ends go per lane as well.
            let (a, b): (V, V) = (a.into_vector(), b.into_vector());
            let plain = integrate::<P, V, S, Self, V, V, false, false>(self, a, b);
            whole.select(plain, integrate::<P, V, S, Self, V, V, false, true>(self, a, b))
        }
    }
}

/// A window squared, `$w^2$`, as [`Power`] with `p = 2` but one exact multiply: Fejer's kernel
/// as a squared [`Lanczos`](super::Lanczos), energy densities.
#[derive(Clone, Copy, Debug)]
pub struct Square<W> {
    w: W,
}

#[thermite::no_panic_all]
impl<W> Square<W> {
    /// `w` squared.
    #[inline(always)]
    pub fn new(w: W) -> Self {
        Square { w }
    }
}

impl<S, W: Window<S>> Window<S> for Square<W> {
    const EDGE_HALF_ORDER: u32 = 2 * W::EDGE_HALF_ORDER;

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.w.span()
    }
}

impl<V: RealMath, S: IntoVector<V>, W: Profile<V, S>> Profile<V, S> for Square<W> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let v = self.w.profile::<P>(span, r);
        v * v
    }

    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let v = self.w.profile_jet(span, r);
        v * v
    }

    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        self.w.knots()
    }
}

/// The square root of a window, `$\sqrt w$`, as [`Power`] with `p = 1/2` but correctly rounded:
/// the root-Hann (sine) and other STFT analysis/synthesis pairs, the semicircle as
/// `$\sqrt{\mathrm{Welch}}$`. NaN where the window is negative.
///
/// Its [edge order](Window::EDGE_HALF_ORDER) is half `w`'s, so the root of a window of odd order
/// (Bartlett, Welch) integrates in `$\sqrt d$`.
#[derive(Clone, Copy, Debug)]
pub struct Sqrt<W> {
    w: W,
}

#[thermite::no_panic_all]
impl<W> Sqrt<W> {
    /// The square root of `w`.
    #[inline(always)]
    pub fn new(w: W) -> Self {
        Sqrt { w }
    }
}

impl<S, W: Window<S>> Window<S> for Sqrt<W> {
    /// Half `w`'s, rounded up to a half: a quarter order still integrates better in `$\sqrt d$`.
    const EDGE_HALF_ORDER: u32 = W::EDGE_HALF_ORDER.div_ceil(2);

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.w.span()
    }
}

impl<V: RealMath, S: IntoVector<V>, W: Profile<V, S>> Profile<V, S> for Sqrt<W> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        self.w.profile::<P>(span, r).sqrt()
    }

    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        self.w.profile_jet(span, r).sqrt()
    }

    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        self.w.knots()
    }

    /// The default rule, in `$\sqrt d$` when the [edge order](Window::EDGE_HALF_ORDER) is half-odd.
    #[inline(always)]
    fn integral<P: Policy, X: IntoVector<V>, Y: IntoVector<V>>(&self, a: X, b: Y) -> V
    where
        V: WindowQuadrature,
    {
        integrate_by_order::<P, V, S, Self, X, Y>(self, a, b)
    }
}

impl<W: crate::Curve<1, S>, S> crate::Curve<1, S> for Square<W> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments()
    }
}

impl<W: crate::Curve<1, S>, S> crate::Curve<1, S> for Sqrt<W> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments()
    }
}

/// A window on a pedestal, `$p + (1 - p)w$`, still zero outside the support: the "raised"
/// family. Hamming is a Hann on a pedestal of 0.08.
#[derive(Clone, Copy, Debug)]
pub struct Pedestal<W, S> {
    w: W,
    p: S,
}

#[thermite::no_panic_all]
impl<W, S> Pedestal<W, S> {
    /// `w` raised onto a pedestal of height `p`.
    #[inline(always)]
    pub fn new(w: W, p: S) -> Self {
        Pedestal { w, p }
    }
}

impl<W: Window<S>, S: Copy> Window<S> for Pedestal<W, S> {
    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.w.span()
    }
}

impl<V: RealMath, W: Profile<V, S>, S: IntoVector<V>> Profile<V, S> for Pedestal<W, S> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        let p: V = self.p.into_vector();
        self.w.profile::<P>(span, r).mul_adde(V::ONE - p, p)
    }

    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let p: TaylorJet<V, C> = thermite::into_vector::promote_value(self.p);
        self.w.profile_jet(span, r).mul_adde(TaylorJet::<V, C>::ONE - p, p)
    }

    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        self.w.knots()
    }

    /// `p` times the length inside the support, plus `1 - p` times `w`'s own integral.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        let p: V = self.p.into_vector();
        let [(p0, p1), (n0, n1)] = edge_ranges(a, b, &self.w.span().into_vector());
        self.w
            .integral::<P, A, B>(a, b)
            .mul_adde(V::ONE - p, ((p1 - p0) + (n1 - n0)) * p)
    }
}

/// `$\sin(\tfrac{\pi}{2} w)$`, the Princen-Bradley construction: for a `w` whose 50%-overlapped
/// copies sum to 1 (Hann, Bartlett, any constant-overlap-add window), the result's squares sum to
/// 1, which is what an MDCT window needs. [`Vorbis`](super::Vorbis) is this applied to Hann.
#[derive(Clone, Copy, Debug)]
pub struct PowerComplementary<W> {
    w: W,
}

#[thermite::no_panic_all]
impl<W> PowerComplementary<W> {
    /// The power-complementary form of `w`.
    #[inline(always)]
    pub fn new(w: W) -> Self {
        PowerComplementary { w }
    }
}

impl<S, W: Window<S>> Window<S> for PowerComplementary<W> {
    /// `$\sin(\pi w/2) \sim w$`.
    const EDGE_HALF_ORDER: u32 = W::EDGE_HALF_ORDER;

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.w.span()
    }
}

impl<V: RealMath, S: IntoVector<V>, W: Profile<V, S>> Profile<V, S> for PowerComplementary<W> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        (self.w.profile::<P>(span, r) * V::HALF).sin_pi_p::<P>()
    }

    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        (self.w.profile_jet(span, r) * TaylorJet::<V, C>::HALF).sin_pi_p::<DefaultPolicy>()
    }

    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        self.w.knots()
    }

    /// The default rule, in `$\sqrt d$` when the [edge order](Window::EDGE_HALF_ORDER) is half-odd.
    #[inline(always)]
    fn integral<P: Policy, X: IntoVector<V>, Y: IntoVector<V>>(&self, a: X, b: Y) -> V
    where
        V: WindowQuadrature,
    {
        integrate_by_order::<P, V, S, Self, X, Y>(self, a, b)
    }
}

/// A flat-topped window whose edges are the outer halves of another: 1 in the middle, and over
/// the outermost `h` of each side (`h` the half-width of `w`'s span) the matching half of `w`.
/// [`Tukey`](super::Tukey) is a Hann taper. A Kaiser or Blackman taper gives a flat top with
/// better sidelobes.
///
/// `w` is handed the exact distance from the outer edge, so the taper keeps `w`'s relative
/// accuracy there.
#[derive(Clone, Copy, Debug)]
pub struct Taper<W, S> {
    span: Span<S>,
    w: W,
}

#[thermite::no_panic_all]
impl<W, S> Taper<W, S> {
    /// The taper over `span`, its edges `w`, whose own half-width is the taper length.
    #[inline(always)]
    pub fn new(span: Span<S>, w: W) -> Self {
        Taper { span, w }
    }
}

impl<W, S: Copy + Add<Output = S> + Mul<Output = S>> Taper<W, S> {
    /// The taper over `span` with each edge a fraction `r` of the half-width, `w` built by
    /// `make` on a span of that length (pass a window's `new`, e.g. `Hann::new`).
    #[inline(always)]
    pub fn with_fraction(span: Span<S>, r: S, make: impl FnOnce(Span<S>) -> W) -> Self {
        let w = make(Span::new(span.centre, r * span.half));
        Taper { span, w }
    }
}

impl<W: Window<S>, S: Copy> Window<S> for Taper<W, S> {
    /// The taper's, at the outer edge.
    const EDGE_HALF_ORDER: u32 = W::EDGE_HALF_ORDER;

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.span
    }
}

impl<V: RealMath, W: Profile<V, S>, S: IntoVector<V>> Profile<V, S> for Taper<W, S> {
    #[inline(always)]
    fn profile<P: Policy>(&self, _: &Span<V>, r: Reduced<V>) -> V {
        let sw: Span<V> = self.w.span().into_vector();
        let inner = self.w.profile::<P>(&sw, reduce_from_edge::<P, _>(r.d, sw.half));
        r.d.cmp_ge(sw.half).select(V::ONE, inner)
    }

    /// As [`profile`](Profile::profile), on jets: the inner window gets the exact edge-distance
    /// jet.
    #[inline(always)]
    fn profile_jet<const C: usize>(&self, _: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let sw: Span<TaylorJet<V, C>> = thermite::into_vector::Promote::<V>::promote(&self.w.span());
        let inner = self.w.profile_jet(&sw, reduce_from_edge::<DefaultPolicy, _>(r.d, sw.half));
        r.d.cmp_ge(sw.half).select(TaylorJet::<V, C>::ONE, inner)
    }

    /// Where the flat top meets the taper, and the taper's own knots, moved out to it.
    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        let half: V = self.span.half.into_vector();
        let join = half - self.w.span().half.into_vector();
        Knots::one(join).merge(self.w.knots().shifted(join))
    }

    /// The default rule, in `$\sqrt d$` when the [edge order](Window::EDGE_HALF_ORDER) is half-odd.
    #[inline(always)]
    fn integral<P: Policy, X: IntoVector<V>, Y: IntoVector<V>>(&self, a: X, b: Y) -> V
    where
        V: WindowQuadrature,
    {
        integrate_by_order::<P, V, S, Self, X, Y>(self, a, b)
    }
}

impl<W: crate::Curve<1, S>, S: Copy> crate::Curve<1, S> for Power<W, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments()
    }
}

impl<W: crate::Curve<1, S>, S: Copy> crate::Curve<1, S> for Pedestal<W, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments()
    }
}

impl<W: crate::Curve<1, S>, S> crate::Curve<1, S> for PowerComplementary<W> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments()
    }
}

impl<W: crate::Curve<1, S>, S: Copy> crate::Curve<1, S> for Normalized<W, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments()
    }
}

impl<W: crate::Curve<1, S>, S: Copy> crate::Curve<1, S> for Taper<W, S> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.w.segments() + 2
    }
}

/// A window times a constant: unit sum, unit energy, unit area or unit `$L^2$` norm, the
/// constant formed once at construction, under the `Precision` policy, in two words. The scalar
/// constructors form it in `V` and keep lane 0, and the `_v` ones keep a constant per lane.
///
/// Under `Best` the product takes both words, `$w s_h + w s_l$`, so the scale adds no rounding of
/// its own.
#[derive(Clone, Copy, Debug)]
pub struct Normalized<W, S> {
    w: W,
    scale: S,
    scale_lo: S,
}

#[thermite::no_panic_all]
impl<W, S: Default> Normalized<W, S> {
    /// `w` times `scale`.
    #[inline(always)]
    pub fn with_scale(w: W, scale: S) -> Self {
        Normalized {
            w,
            scale,
            scale_lo: S::default(),
        }
    }
}

#[thermite::no_panic_all]
impl<W, S> Normalized<W, S> {
    /// `w` times the double word `scale + scale_lo`.
    #[inline(always)]
    pub fn with_scale_dw(w: W, scale: S, scale_lo: S) -> Self {
        Normalized { w, scale, scale_lo }
    }

    /// `x` times the scale: both words under `Best`.
    #[inline(always)]
    fn scaled<P: Policy, V: RealMath>(&self, x: V) -> V
    where
        S: IntoVector<V> + Copy,
    {
        let s: V = self.scale.into_vector();
        if const { super::util::best::<P>() } {
            let s_lo: V = self.scale_lo.into_vector();
            return x.mul_adde(s, x * s_lo);
        }
        x * s
    }
}

/// `$1/x$` or `$1/\sqrt{x}$` (with `ROOT`) for a double word `x`, as a double word.
#[inline(always)]
#[thermite::no_panic]
fn inverse_dw<V: RealMath, const ROOT: bool>((h, l): (V, V)) -> (V, V) {
    let (h, l) = if ROOT { sqrt_dw::<Precision, V>(h, l) } else { (h, l) };
    quot_dw::<Precision, V>(V::ONE, V::ZERO, h, l)
}

/// The sum of the lanes of `h + l`, in two words, in every lane.
#[inline(always)]
#[thermite::no_panic]
fn lane_sum_dw<V: WindowQuadrature>(h: V, l: V) -> (V, V) {
    let (h, l) = (h.to_primal(), l.to_primal());
    let (mut acc, mut acc_lo) = (V::ZERO, V::ZERO);
    let mut i = 0;
    while i < V::LANES {
        let (x, x_lo) = (
            V::from_primal(<V::Primal as GenericVector>::splat(h.extractv(i))),
            V::from_primal(<V::Primal as GenericVector>::splat(l.extractv(i))),
        );
        (acc, acc_lo) = add_dw(acc, acc_lo, x, x_lo);
        i += 1;
    }
    (acc, acc_lo)
}

/// `$\sum_n w(n)^m$` (`m` 1, or 2 with `SQUARE`) over the integer points of `w`'s support, in two
/// words, under `Precision`. A scalar window spreads the samples across the lanes and sums them
/// at the end.
#[thermite::dispatch(V, outline)]
fn sample_sum<V: WindowQuadrature, S: IntoVector<V>, W: Profile<V, S>, const SQUARE: bool>(w: &W) -> (V, V) {
    let s: Span<V> = w.span().into_vector();
    let last = s.centre + s.half;
    let (mut t, step) = if const { S::IS_VECTOR } {
        (V::ZERO, V::ONE)
    } else {
        let lanes = <PrimalElement<V> as FloatElement>::from_int(V::LANES as LargeInt);
        (
            V::from_primal(<V::Primal as NumericVector>::indexed()),
            V::from_primal(<V::Primal as GenericVector>::splat(lanes)),
        )
    };
    let (mut acc, mut acc_lo) = (V::ZERO, V::ZERO);
    while t.cmp_le(last).any() {
        let v = w.eval::<Precision, V>(t);
        let v = if SQUARE { v * v } else { v };
        (acc, acc_lo) = add_dw(acc, acc_lo, v, V::ZERO);
        t = t + step;
    }
    if const { !S::IS_VECTOR } {
        return lane_sum_dw(acc, acc_lo);
    }
    (acc, acc_lo)
}

/// `$\int w^m$` over the whole support, under the `Precision` rule.
#[inline(always)]
fn support_integral<V: WindowQuadrature, S: IntoVector<V>, W: Profile<V, S>, const SQUARE: bool>(w: &W) -> V {
    let s: Span<V> = w.span().into_vector();
    let (a, b) = (s.centre - s.half, s.centre + s.half);
    if const { S::IS_VECTOR } {
        if SQUARE {
            integrate::<Precision, V, S, W, V, V, true, false>(w, a, b)
        } else {
            w.integral::<Precision, V, V>(a, b)
        }
    } else if SQUARE {
        integrate::<Precision, V, S, W, _, _, true, false>(w, Uniform(a), Uniform(b))
    } else {
        w.integral::<Precision, _, _>(Uniform(a), Uniform(b))
    }
}

impl<W, E: FloatElement> Normalized<W, E> {
    /// Lane 0 of a scale formed in `V`.
    #[inline(always)]
    #[thermite::no_panic]
    fn narrow<V: GenericVector<Element = E>>(w: W, (s, s_lo): (V, V)) -> Self {
        Normalized {
            w,
            scale: lane0(s),
            scale_lo: lane0(s_lo),
        }
    }

    /// Scaled to unit sum over its samples, `$\sum_n w(n) = 1$`: unit gain at DC for a
    /// [discrete](Span::discrete) window, the coherent-gain normalization. The samples are
    /// spread across the lanes of `V`.
    #[inline(always)]
    pub fn unit_sum<V: WindowQuadrature + GenericVector<Element = E>>(w: W) -> Self
    where
        E: IntoVector<V>,
        W: Profile<V, E>,
    {
        let scale = inverse_dw::<V, false>(sample_sum::<V, E, W, false>(&w));
        Self::narrow(w, scale)
    }

    /// Scaled to unit energy over its samples, `$\sum_n w(n)^2 = 1$`. The samples are spread
    /// across the lanes of `V`.
    #[inline(always)]
    pub fn unit_energy<V: WindowQuadrature + GenericVector<Element = E>>(w: W) -> Self
    where
        E: IntoVector<V>,
        W: Profile<V, E>,
    {
        let scale = inverse_dw::<V, true>(sample_sum::<V, E, W, true>(&w));
        Self::narrow(w, scale)
    }

    /// Scaled to unit area, `$\int w = 1$`: a reconstruction filter that preserves DC. The area
    /// is `w`'s own [`integral`](Profile::integral) under the `Precision` policy, its nodes
    /// spread across the lanes of `V`.
    #[inline(always)]
    pub fn unit_area<V: WindowQuadrature + GenericVector<Element = E>>(w: W) -> Self
    where
        E: IntoVector<V>,
        W: Profile<V, E>,
    {
        let scale = inverse_dw::<V, false>((support_integral::<V, E, W, false>(&w), V::ZERO));
        Self::narrow(w, scale)
    }

    /// Scaled to unit `$L^2$` norm, `$\int w^2 = 1$`, by the `Precision` rule on `w`'s smooth
    /// panels, its nodes spread across the lanes of `V`.
    #[inline(always)]
    pub fn unit_l2<V: WindowQuadrature + GenericVector<Element = E>>(w: W) -> Self
    where
        E: IntoVector<V>,
        W: Profile<V, E>,
    {
        let scale = inverse_dw::<V, true>((support_integral::<V, E, W, true>(&w), V::ZERO));
        Self::narrow(w, scale)
    }
}

impl<W, V: WindowQuadrature> Normalized<W, V> {
    /// As [`unit_sum`](Normalized::unit_sum), a constant per lane.
    #[inline(always)]
    pub fn unit_sum_v(w: W) -> Self
    where
        W: Profile<V, V>,
    {
        let (scale, scale_lo) = inverse_dw::<V, false>(sample_sum::<V, V, W, false>(&w));
        Normalized { w, scale, scale_lo }
    }

    /// As [`unit_energy`](Normalized::unit_energy), a constant per lane.
    #[inline(always)]
    pub fn unit_energy_v(w: W) -> Self
    where
        W: Profile<V, V>,
    {
        let (scale, scale_lo) = inverse_dw::<V, true>(sample_sum::<V, V, W, true>(&w));
        Normalized { w, scale, scale_lo }
    }

    /// As [`unit_area`](Normalized::unit_area), a constant per lane.
    #[inline(always)]
    pub fn unit_area_v(w: W) -> Self
    where
        W: Profile<V, V>,
    {
        let (scale, scale_lo) = inverse_dw::<V, false>((support_integral::<V, V, W, false>(&w), V::ZERO));
        Normalized { w, scale, scale_lo }
    }

    /// As [`unit_l2`](Normalized::unit_l2), a constant per lane.
    #[inline(always)]
    pub fn unit_l2_v(w: W) -> Self
    where
        W: Profile<V, V>,
    {
        let (scale, scale_lo) = inverse_dw::<V, true>((support_integral::<V, V, W, true>(&w), V::ZERO));
        Normalized { w, scale, scale_lo }
    }
}

impl<W: Window<S>, S: Copy> Window<S> for Normalized<W, S> {
    const EDGE_HALF_ORDER: u32 = W::EDGE_HALF_ORDER;

    #[inline(always)]
    fn span(&self) -> Span<S> {
        self.w.span()
    }
}

impl<V: RealMath, W: Profile<V, S>, S: IntoVector<V>> Profile<V, S> for Normalized<W, S> {
    #[inline(always)]
    fn profile<P: Policy>(&self, span: &Span<V>, r: Reduced<V>) -> V {
        self.scaled::<P, V>(self.w.profile::<P>(span, r))
    }

    #[inline(always)]
    fn profile_jet<const C: usize>(&self, span: &Span<TaylorJet<V, C>>, r: Reduced<TaylorJet<V, C>>) -> TaylorJet<V, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let scale: TaylorJet<V, C> = thermite::into_vector::promote_value(self.scale);
        self.w.profile_jet(span, r) * scale
    }

    #[inline(always)]
    fn knots(&self) -> Knots<V> {
        self.w.knots()
    }

    /// `w`'s own integral, scaled.
    #[inline(always)]
    fn integral<P: Policy, A: IntoVector<V>, B: IntoVector<V>>(&self, a: A, b: B) -> V
    where
        V: WindowQuadrature,
    {
        self.scaled::<P, V>(self.w.integral::<P, A, B>(a, b))
    }
}

/// Different windows either side of the peak: `left` below the centre, `right` from it on. Low
/// delay analysis windows (AAC-LD, speech codecs) rise slowly and fall fast.
///
/// Both spans should share the centre, the peak. Build them with [`Span::new`], e.g. a peak at
/// sample `m` of `N` as `Span::new(m, m)` and `Span::new(m, N - 1 - m)`.
#[derive(Clone, Copy, Debug)]
pub struct Asymmetric<L, R> {
    left: L,
    right: R,
}

impl<L, R> Asymmetric<L, R> {
    /// `left` before the peak, `right` after.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn new(left: L, right: R) -> Self {
        Asymmetric { left, right }
    }

    /// The window at `t`.
    #[inline(always)]
    pub fn eval<P: Policy, V: RealMath, S: IntoVector<V>>(&self, t: V) -> V
    where
        L: Profile<V, S>,
        R: Profile<V, S>,
    {
        let c: V = self.left.span().centre.into_vector();
        t.cmp_lt(c).select(self.left.eval::<P, V>(t), self.right.eval::<P, V>(t))
    }
}

/// The rising half of a window, and 1 from its centre on: a fade-in over `[c - R, c]`. With
/// [`PowerComplementary`] and a [`FadeOut`] of the same shape over the same interval, the
/// squares sum to 1, an equal-power crossfade.
#[derive(Clone, Copy, Debug)]
pub struct FadeIn<W> {
    w: W,
}

impl<W> FadeIn<W> {
    /// The fade-in along the rising half of `w`.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn new(w: W) -> Self {
        FadeIn { w }
    }

    /// The fade at `t`.
    #[inline(always)]
    pub fn eval<P: Policy, V: RealMath, S: IntoVector<V>>(&self, t: V) -> V
    where
        W: Profile<V, S>,
    {
        let c: V = self.w.span().centre.into_vector();
        t.cmp_ge(c).select(V::ONE, self.w.eval::<P, V>(t))
    }
}

/// The falling half of a window, and 1 up to its centre: a fade-out over `[c, c + R]`.
#[derive(Clone, Copy, Debug)]
pub struct FadeOut<W> {
    w: W,
}

impl<W> FadeOut<W> {
    /// The fade-out along the falling half of `w`.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn new(w: W) -> Self {
        FadeOut { w }
    }

    /// The fade at `t`.
    #[inline(always)]
    pub fn eval<P: Policy, V: RealMath, S: IntoVector<V>>(&self, t: V) -> V
    where
        W: Profile<V, S>,
    {
        let c: V = self.w.span().centre.into_vector();
        t.cmp_le(c).select(V::ONE, self.w.eval::<P, V>(t))
    }
}

/// `$(t - c)\,w(t)$`, the time-weighted window that the reassignment method (Auger, Flandrin
/// 1995) pairs with `w` to locate each STFT bin's energy in time. The frequency estimate takes
/// `$w'$`, which is `w` evaluated on `Dual`.
#[derive(Clone, Copy, Debug)]
pub struct TimeWeighted<W> {
    w: W,
}

impl<W> TimeWeighted<W> {
    /// `w` weighted by the offset from its centre.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn new(w: W) -> Self {
        TimeWeighted { w }
    }

    /// The weighted window at `t`.
    #[inline(always)]
    pub fn eval<P: Policy, V: RealMath, S: IntoVector<V>>(&self, t: V) -> V
    where
        W: Profile<V, S>,
    {
        let c: V = self.w.span().centre.into_vector();
        (t - c) * self.w.eval::<P, V>(t)
    }
}

/// A window averaged over cells of width `h`: at `t`, `$\frac1h \int_{t - h/2}^{t + h/2} w$`, by
/// [`Window::cell_average`]. The weights for data that are cell averages rather than point
/// samples: pixels under area sampling, histogram bins, finite-volume cells. Nonzero up to half a
/// cell past the support.
#[derive(Clone, Copy, Debug)]
pub struct CellAverage<W, S> {
    w: W,
    h: S,
}

impl<W, S> CellAverage<W, S> {
    /// `w` averaged over cells of width `h`.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn new(w: W, h: S) -> Self {
        CellAverage { w, h }
    }

    /// The cell average at `t`.
    #[inline(always)]
    pub fn eval<P: Policy, V: WindowQuadrature, SW: IntoVector<V>, T: IntoVector<V>>(&self, t: T) -> V
    where
        W: Profile<V, SW>,
        S: IntoVector<V>,
    {
        self.w.cell_average::<P, V, T, S>(t, self.h)
    }
}
