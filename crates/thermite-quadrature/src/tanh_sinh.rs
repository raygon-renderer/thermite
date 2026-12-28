//! Tanh-sinh (double exponential) quadrature.

use thermite::{element::FloatElement, math::policy::Policy, prelude::*};

use super::exp_sinh::{diverges, outer_three, outermost, shift, tail3};
use super::*;

/// Tanh-sinh quadrature, levels `MIN..=MAX`: level `L` halves the step in `t` to `$2^{-L}$` and
/// reuses every earlier node.
///
/// Levels 0-6 come from tables, and deeper ones are formed on the fly, up to 10 (about 25 000
/// evaluations). Smooth and endpoint-singular integrands converge by level 3 or 4 (about
/// 100-200 evaluations per lane). Poles close to the real axis (`$1/(1 + 25x^2)$`) take level 6.
/// An integrand that has not converged by level 10 wants splitting at its trouble spot.
///
/// `MIN` defaults to 3. Stopping earlier risks missing a narrow feature that the
/// coarse levels step over.
#[derive(Clone, Copy, Debug, Default)]
pub struct TanhSinh<const MIN: u32 = 3, const MAX: u32 = 10>;

/// The deepest level [`TanhSinh`] accepts.
pub(super) const DEEPEST: u32 = 10;

/// `(x, 1 - x, w)` at `t`, for the levels past the tables: `$u = \tfrac{\pi}{2}\sinh t$`,
/// `$q = e^{-2u}$`, `$x = (1 - q)/(1 + q)$`, `$1 - x = 2q/(1 + q)$`, `$w = 2\pi \cosh t\, q/(1 + q)^2$`.
/// None of them overflows at any depth.
#[inline(always)]
#[thermite::no_panic]
fn node_at<P: Policy, T: RealMath>(t: T) -> (T, T, T) {
    let q = (-(t.sinh_p::<P>() * T::PI)).exp_p::<P>();
    let rcp = T::ONE / (T::ONE + q);
    let x = (T::ONE - q) * rcp;
    let xc = (q + q) * rcp;
    let w = (t.cosh_p::<P>() * T::TAU) * q * rcp * rcp;
    (x, xc, w)
}

/// One level's new nodes: `$\sum w (f_- + f_+)$`, `$\sum w (|f_-| + |f_+|)$`, and the second of
/// those for the outermost node alone, the estimate of what truncating the rule at `T` leaves
/// out. Nodes with a dropped point (a value not finite, or a point on
/// its end) do not count as outermost: the area they lose is what the term must estimate, and
/// their own term is missing it.
pub(super) struct Row<V: GenericVector> {
    sum: V,
    l1: V,
    edge: V,
    /// Whether offset times `|f|` (summed over the node pair) at the outermost kept nodes shows
    /// the sign of a divergent end ([`diverges`](super::exp_sinh::diverges)).
    pub(super) rising: V::Mask,
    /// Whether a value away from the ends was lost (see [`Geometry::values`]).
    lost: V::Mask,
    /// The area between the ends and the outermost kept nodes as their decay predicts
    /// ([`tail3`](super::exp_sinh::tail3)), in units of the half-width: what a slow
    /// singularity like `$1 / (x \ln^2 x)$` hides there, which the edge term misses.
    tail: V,
}

/// The new nodes of `level` on `g`, every lane at every node.
#[inline(always)]
fn row<P: Policy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, level: u32, g: &Geometry<V>) -> Row<V> {
    // `l1` only scales the tolerance and its terms are nonnegative: no compensation.
    let (mut s, mut l1, mut edge) = (Sum::zero(), V::ZERO, V::ZERO);
    // Offset times |f| at the three outermost kept nodes (outermost first), and their offsets.
    let (mut o, mut ox) = ([V::ZERO; 3], [V::ZERO; 3]);
    let mut lost = V::ZERO.cmp_lt(V::ZERO);
    // One loop for tabulated and formed nodes, so the integrand is inlined once.
    let table = (level as usize) < <Elem<V>>::TS_LEVELS;
    let (start, end) = if table {
        let rows = <Elem<V>>::TS_ROW;
        (rows[level as usize], rows[level as usize + 1])
    } else {
        (0, ((<Elem<V>>::TS_T_MAX as LargeInt) << (level - 1)) as usize)
    };
    // Sliced once, so the per-node indexing needs no bounds checks (empty past the tables).
    let r = if table { start..end } else { 0..0 };
    let (xs, xcs, ws) = (
        &<Elem<V>>::TS_X[r.clone()],
        &<Elem<V>>::TS_XC[r.clone()],
        &<Elem<V>>::TS_W[r],
    );
    // Past the tables: odd multiples of 2^-level below T, formed in the primal type.
    let scale = Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << level));
    let mut j = 0;
    while j < end - start {
        let (x, xc, w, near) = if table && j < xs.len() && j < xcs.len() && j < ws.len() {
            (promote_element::<V>(xs[j]), promote_element::<V>(xcs[j]), promote_element::<V>(ws[j]), xcs[j] < xs[j])
        } else {
            let t = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2 * j as LargeInt + 1)) * scale;
            let (x, xc, w) = node_at::<P, Pr<V>>(t);
            let near = xc.extract::<0>() < x.extract::<0>();
            (V::from_primal(x), V::from_primal(xc), V::from_primal(w), near)
        };
        let (ds, dl, kept, gone) = g.pair_node(f, x, xc, near);
        lost |= gone;
        s.add(ds * w);
        let term = dl * w;
        edge = kept.select(term, edge);
        (o, ox) = (shift(kept, o, xc * dl), shift(kept, ox, xc));
        l1 += term;
        j += 1;
    }
    Row {
        sum: s.value(),
        l1,
        edge,
        rising: diverges(o, ox),
        lost,
        tail: tail3(o, ox),
    }
}

/// [`row`] with the level's nodes spread across the lanes, `LANES` at a time, and summed
/// across them (every lane holds the result). Padding lanes carry weight 0. The edge term is
/// the outermost node's, as in [`row`] (the whole last vector would overstate it by orders of
/// magnitude on a slowly decaying singularity like `$x^{-0.9}$`).
///
/// Outlined: the adaptive integrator calls it from several places, and an inlined copy at each
/// made that body's optimization superlinear.
#[thermite::dispatch(V, outline)]
pub(super) fn row_lanes<P: Policy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(
    f: &mut F,
    level: u32,
    g: &Geometry<V>,
) -> Row<V> {
    let (zero, one) = zero_one::<V>();
    // The last vector with a kept node (dropped lanes NaN) and its node count: the edge term
    // is taken once, after the row.
    let (mut s, mut l1, mut last, mut n_last) = (Sum::zero(), V::ZERO, V::ZERO, 1);
    // Offset times |f| at the kept nodes of that vector (dropped lanes NaN), and of the two
    // vectors with a kept node before it (newest first), and the nodes' offsets.
    let (mut rise, mut at) = ([V::NAN; 3], [V::ZERO; 3]);
    let mut lost = false;
    // One loop for tabulated and formed nodes, so the integrand is inlined once.
    let table = (level as usize) < <Elem<V>>::TS_LEVELS;
    let (mut j, end) = if table {
        let rows = <Elem<V>>::TS_ROW;
        (rows[level as usize], rows[level as usize + 1])
    } else {
        (0, ((<Elem<V>>::TS_T_MAX as LargeInt) << (level - 1)) as usize)
    };
    // Past the tables: the odd multiples 2k + 1 of `scale`, one per lane, stepped by 2 LANES
    // (exact integers).
    let scale = Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << level));
    let two = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2));
    let mut odd = Pr::<V>::indexed().mul_adde(two, Pr::<V>::ONE);
    let step = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2 * V::LANES as LargeInt));
    while j < end {
        let n = (end - j).min(V::LANES);
        let (x, xc, w) = if table {
            (
                promote_slice::<V>(&<Elem<V>>::TS_X[j..end], zero),
                promote_slice::<V>(&<Elem<V>>::TS_XC[j..end], one),
                promote_slice::<V>(&<Elem<V>>::TS_W[j..end], zero),
            )
        } else {
            // Padding lanes sit at the first node, weight 0.
            let used = Pr::<V>::prefix_mask(n);
            let (x, xc, w) = node_at::<P, Pr<V>>(used.select(odd, Pr::<V>::ONE) * scale);
            odd += step;
            (
                V::from_primal(x),
                V::from_primal(xc),
                V::from_primal(used.select(w, Pr::<V>::ZERO)),
            )
        };
        let (ds, dl, kept, gone) = g.pair(f, x, xc);
        lost |= (gone & V::prefix_mask(n)).any();
        s.add(ds * w);
        let term = dl * w;
        if (kept & V::prefix_mask(n)).any() {
            (last, n_last) = (kept.select(term, V::NAN), n);
            let all = V::ZERO.cmp_eq(V::ZERO);
            (rise, at) = (shift(all, rise, kept.select(xc * dl, V::NAN)), shift(all, at, xc));
        }
        l1 += term;
        j += V::LANES;
    }
    let (o, ox) = outer_three(rise, n_last, at);
    Row {
        sum: V::splat(s.value().sum_elements()),
        l1: V::splat(l1.sum_elements()),
        edge: outermost(last, n_last),
        rising: diverges(o, ox),
        lost: V::ZERO.cmp_lt(if lost { V::ONE } else { V::ZERO }),
        tail: tail3(o, ox),
    }
}

/// The running trapezoid sums behind [`Levels`]: the `t = 0` term, then each level's row.
pub(super) struct Running<V: GenericVector> {
    pub(super) sum: Sum<V>,
    pub(super) abs: Sum<V>,
    /// The step of the last level added.
    pub(super) h: V,
    half: V,
    /// Whether a value away from the ends was lost, at any level so far.
    lost: V::Mask,
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Running<V> {
    #[inline(always)]
    fn new(centre: (V, V), half: V, lost: V::Mask) -> Self {
        let (mut sum, mut abs) = (Sum::zero(), Sum::zero());
        sum.add(centre.0);
        abs.add(centre.1);
        Running {
            sum,
            abs,
            h: V::TWO,
            half,
            lost,
        }
    }

    /// The sums with the `t = 0` term on `g`, its nodes across the lanes.
    #[may_panic]
    #[inline(always)]
    pub(super) fn lanes<F: FnMut(V, V, V) -> V>(f: &mut F, g: &Geometry<V>) -> Self {
        // Counted once, in lane 0.
        let (y0, lost) = g.centre_value(f);
        let y0 = V::prefix_mask(1).select(y0, V::ZERO);
        let centre = (
            V::splat((y0 * V::FRAC_PI_2).sum_elements()),
            V::splat((y0.component_abs() * V::FRAC_PI_2).sum_elements()),
        );
        let lost = V::ZERO.cmp_lt(if (lost & V::prefix_mask(1)).any() {
            V::ONE
        } else {
            V::ZERO
        });
        Running::new(centre, g.half, lost)
    }

    /// Sums saved after a level of step `h`, resumed on a panel of half-width `half`.
    #[inline(always)]
    pub(super) fn resume(sum: Sum<V>, abs: Sum<V>, h: V, half: V) -> Self {
        Running {
            sum,
            abs,
            h,
            half,
            lost: V::ZERO.cmp_lt(V::ZERO),
        }
    }

    #[inline(always)]
    pub(super) fn level(&mut self, r: Row<V>) -> Estimate<V> {
        self.h *= V::HALF;
        self.sum.add(r.sum);
        self.abs.add(r.l1);
        self.lost |= r.lost;
        let scale = self.h * self.half;
        Estimate {
            value: self.sum.value() * scale,
            l1: self.abs.value() * scale.abs(),
            edge: (r.edge * scale.abs()).max(r.tail * self.half.abs()),
            rising: r.rising,
            lost: self.lost,
        }
    }
}

/// The per-lane form, at `Q`'s tolerance (formed here, inside the dispatch).
#[thermite::dispatch(V, outline)]
pub(super) fn per_lane<Q, V, F, const MIN: u32, const MAX: u32>(f: F, a: V, b: V) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let g = Geometry::whole(a, b);

    // t = 0: x = 0, w = pi/2.
    let (y0, lost) = g.centre_value(&mut f);
    let mut run = Running::new((y0 * V::FRAC_PI_2, y0.component_abs() * V::FRAC_PI_2), g.half, lost);
    let mut lv = Levels::<V, MIN, MAX, false, true>::new(tolerance::<Q, V>(), 0)
        .trending(policy::trend_quiet::<Q, V>())
        .only(a.cmp_ne(b));
    while let Some(level) = lv.next() {
        lv.add(run.level(row::<QuadratureMath<Q>, V, F>(&mut f, level, &g)));
    }
    lv.finish()
}

/// The one-integral form, at `Q`'s tolerance.
#[thermite::dispatch(V, outline)]
pub(super) fn lanes<Q, V, F, const MIN: u32, const MAX: u32>(
    f: F,
    a: V::Element,
    b: V::Element,
) -> Integral<V::Element, bool>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let g = Geometry::whole(V::splat(a), V::splat(b));
    let mut run = Running::lanes(&mut f, &g);
    let mut lv = Levels::<V, MIN, MAX, false, true>::new(tolerance::<Q, V>(), 0)
        .trending(policy::trend_quiet::<Q, V>())
        .only(g.a.cmp_ne(g.b));
    while let Some(level) = lv.next() {
        lv.add(run.level(row_lanes::<QuadratureMath<Q>, V, _>(&mut f, level, &g)));
    }
    lane0(lv.finish())
}

impl<const MIN: u32, const MAX: u32> Quadrature for TanhSinh<MIN, MAX> {
    #[inline(always)]
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "TanhSinh levels stop at 10") };
        per_lane::<Q, V, F, MIN, MAX>(f, a, b)
    }
}

impl<const MIN: u32, const MAX: u32> QuadratureLanes for TanhSinh<MIN, MAX> {
    #[inline(always)]
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "TanhSinh levels stop at 10") };
        lanes::<Q, V, F, MIN, MAX>(f, a, b)
    }
}
