//! Sinh-sinh quadrature, for the whole real line.

use thermite::{element::FloatElement, math::policy::Policy, prelude::*};

use super::exp_sinh::{DEEPEST, Row, Trapezoid, checked, diverges, outer_three, outermost, shift, signed, tail3};
use super::*;

/// Sinh-sinh quadrature on `$(-\infty, \infty)$`, levels `MIN..=MAX`: after
/// `$x = \sinh(\tfrac{\pi}{2}\sinh t)$` an integrand decaying at least algebraically decays
/// double-exponentially in `t`, and the trapezoid rule in `t` converges exponentially. Level `L`
/// halves the step in `t` to `$2^{-L}$` and reuses every earlier node.
///
/// `a = -inf`, `b = +inf` (swapped, the result is negated). A lane with any other ends returns
/// NaN, not converged. The `_with_offset` forms call `f(x, end, offset)` with `end = 0` and
/// `offset = x`.
///
/// The nodes run over `$t \in (-T, T)$`, `T` = 4 in binary32 and 6 in binary64: `|x|` up to
/// about `$10^{18}$` (binary32) or `$10^{137}$` (binary64), so `$x^2$` and the weights still fit.
/// An integrand still significant out there is truncated, and the edge term in the error estimate
/// reports it.
///
/// Levels 0-6 come from tables, and deeper ones are formed on the fly, up to 10. `MIN` defaults to
/// 3, as for [`TanhSinh`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SinhSinh<const MIN: u32 = 3, const MAX: u32 = 10>;

/// `$(\sinh u, w)$` at `t`, for the levels past the tables: `$u = \tfrac{\pi}{2}\sinh t$`,
/// `$w = \tfrac{\pi}{2}\cosh t \cosh u$`. Below `T` neither overflows, and `sinh` keeps the small
/// nodes accurate where `$(e^u - e^{-u})/2$` would cancel.
#[inline(always)]
#[thermite::no_panic]
fn node_at<P: Policy, T: RealMath>(t: T) -> (T, T) {
    let (s, c) = t.sinh_cosh_p::<P>();
    let (x, cu) = (s * T::FRAC_PI_2).sinh_cosh_p::<P>();
    (x, (c * T::FRAC_PI_2) * cu)
}

/// The sign of `$\int_a^b$` relative to `$\int_{-\infty}^\infty$`: NaN unless the ends are
/// both infinite and opposite.
#[inline(always)]
#[thermite::no_panic]
fn line_sign<V: RealMath>(a: V, b: V) -> V {
    let up = a.cmp_eq(-V::INFINITY) & b.cmp_eq(V::INFINITY);
    let down = a.cmp_eq(V::INFINITY) & b.cmp_eq(-V::INFINITY);
    up.select(V::ONE, down.select(-V::ONE, V::NAN))
}

/// `$w (f(x) + f(-x))$`, `$w (|f(x)| + |f(-x)|)$`, whether both points were kept, and
/// `$x (|f(x)| + |f(-x)|)$` for [`rises`]. A non-finite value contributes nothing.
#[inline(always)]
fn pair<V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, x: V, w: V, valid: V::Mask) -> (V, V, V::Mask, V) {
    let (mut s, mut l1, mut kept) = (V::ZERO, V::ZERO, V::ZERO.cmp_eq(V::ZERO));
    for p in [-x, x] {
        let y = f(p, V::ZERO, p);
        let ok = y.all_components_finite() & valid;
        kept &= ok;
        let y = ok.select(y, V::ZERO);
        s += y;
        l1 += y.component_abs();
    }
    (s * w, l1 * w, kept, x * l1)
}

/// The new nodes of `level`, every lane at every node.
#[inline(always)]
fn row<P: Policy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, level: u32, valid: V::Mask) -> Row<V> {
    // `$x |f|$` at the three outermost kept pairs (outermost first), and their nodes.
    let (mut o, mut ox) = ([V::ZERO; 3], [V::ZERO; 3]);
    let (mut s, mut l1, mut edge) = (Sum::zero(), V::ZERO, V::ZERO);
    // One loop for tabulated and formed nodes, so the integrand is inlined once.
    let table = (level as usize) < <Elem<V>>::SS_LEVELS;
    let (start, end) = if table {
        let rows = <Elem<V>>::SS_ROW;
        (rows[level as usize], rows[level as usize + 1])
    } else {
        (0, ((<Elem<V>>::SS_T_MAX as LargeInt) << (level - 1)) as usize)
    };
    // Sliced once, so the per-node indexing needs no bounds checks (empty past the tables).
    let r = if table { start..end } else { 0..0 };
    let (xs, ws) = (&<Elem<V>>::SS_X[r.clone()], &<Elem<V>>::SS_W[r]);
    let scale = Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << level));
    let mut j = 0;
    while j < end - start {
        let (x, w) = if table && j < xs.len() && j < ws.len() {
            (promote_element::<V>(xs[j]), promote_element::<V>(ws[j]))
        } else {
            let t = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2 * j as LargeInt + 1)) * scale;
            let (x, w) = node_at::<P, Pr<V>>(t);
            (V::from_primal(x), V::from_primal(w))
        };
        let (ds, dl, kept, far) = pair(f, x, w, valid);
        (o, ox) = (shift(kept, o, far), shift(kept, ox, x));
        s.add(ds);
        edge = kept.select(dl, edge);
        l1 += dl;
        j += 1;
    }
    Row {
        sum: s.value(),
        l1,
        edge,
        rising: diverges(o, ox),
        tail: tail3(o, ox),
    }
}

/// [`row`] with the level's nodes spread across the lanes and summed across them (every lane
/// holds the result). Padding lanes sit at `x = 0` with weight 0.
#[inline(always)]
fn row_lanes<P: Policy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, level: u32) -> Row<V> {
    let (zero, _) = zero_one::<V>();
    // The last vector with a kept pair (dropped lanes NaN) and its node count.
    let (mut s, mut l1, mut last, mut n_last) = (Sum::zero(), V::ZERO, V::ZERO, 1);
    // `$x |f|$` at that vector's kept pairs (dropped lanes NaN), and at the two vectors with a
    // kept pair before it (newest first), and their nodes.
    let (mut rise, mut at) = ([V::NAN; 3], [V::ZERO; 3]);
    // One loop for tabulated and formed nodes, so the integrand is inlined once.
    let table = (level as usize) < <Elem<V>>::SS_LEVELS;
    let (mut j, end) = if table {
        let rows = <Elem<V>>::SS_ROW;
        (rows[level as usize], rows[level as usize + 1])
    } else {
        (0, ((<Elem<V>>::SS_T_MAX as LargeInt) << (level - 1)) as usize)
    };
    // Past the tables: the odd multiples 2k + 1 of `scale`, one per lane, stepped by 2 LANES
    // (exact integers).
    let scale = Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << level));
    let two = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2));
    let mut odd = Pr::<V>::indexed().mul_adde(two, Pr::<V>::ONE);
    let step = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2 * V::LANES as LargeInt));
    while j < end {
        let n = (end - j).min(V::LANES);
        let (x, w) = if table {
            (
                promote_slice::<V>(&<Elem<V>>::SS_X[j..end], zero),
                promote_slice::<V>(&<Elem<V>>::SS_W[j..end], zero),
            )
        } else {
            // Padding lanes sit at the first node, weight 0.
            let used = Pr::<V>::prefix_mask(n);
            let (x, w) = node_at::<P, Pr<V>>(used.select(odd, Pr::<V>::ONE) * scale);
            odd += step;
            (V::from_primal(x), V::from_primal(used.select(w, Pr::<V>::ZERO)))
        };
        let (ds, dl, kept, far) = pair(f, x, w, V::ZERO.cmp_eq(V::ZERO));
        s.add(ds);
        if (kept & V::prefix_mask(n)).any() {
            (last, n_last) = (kept.select(dl, V::NAN), n);
            let all = V::ZERO.cmp_eq(V::ZERO);
            (rise, at) = (shift(all, rise, kept.select(far, V::NAN)), shift(all, at, x));
        }
        l1 += dl;
        j += V::LANES;
    }
    let (o, ox) = outer_three(rise, n_last, at);
    Row {
        sum: V::splat(s.value().sum_elements()),
        l1: V::splat(l1.sum_elements()),
        edge: outermost(last, n_last),
        rising: diverges(o, ox),
        tail: tail3(o, ox),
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
    let sign = line_sign(a, b);
    // Lanes without a whole line contribute nothing, so they do not drive the levels deeper.
    let valid = sign.is_finite();
    let mut run = Trapezoid::new(valid.select(finite(f(V::ZERO, V::ZERO, V::ZERO)), V::ZERO), false);
    let mut lv = Levels::<V, MIN, MAX, true>::new(tolerance::<Q, V>(), 0)
        .predicting(policy::nested_tolerance::<Q, V>())
        .only(valid);
    while let Some(level) = lv.next() {
        lv.add(run.level(row::<QuadratureMath<Q>, V, F>(&mut f, level, valid)));
    }
    signed(lv.finish(), sign)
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
    let sign = line_sign(V::splat(a), V::splat(b));
    let y0 = V::prefix_mask(1).select(finite(f(V::ZERO, V::ZERO, V::ZERO)), V::ZERO);
    let mut run = Trapezoid::new(y0, true);
    let mut lv =
        Levels::<V, MIN, MAX, true>::new(tolerance::<Q, V>(), 0).predicting(policy::nested_tolerance::<Q, V>());
    while let Some(level) = lv.next() {
        lv.add(run.level(row_lanes::<QuadratureMath<Q>, V, _>(&mut f, level)));
    }
    checked(lane0(signed(lv.finish(), sign)), sign)
}

impl<const MIN: u32, const MAX: u32> Quadrature for SinhSinh<MIN, MAX> {
    #[inline(always)]
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "SinhSinh levels stop at 10") };
        checked(per_lane::<Q, V, F, MIN, MAX>(f, a, b), line_sign(a, b))
    }
}

impl<const MIN: u32, const MAX: u32> QuadratureLanes for SinhSinh<MIN, MAX> {
    #[inline(always)]
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "SinhSinh levels stop at 10") };
        lanes::<Q, V, F, MIN, MAX>(f, a, b)
    }
}
