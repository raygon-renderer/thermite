//! Exp-sinh quadrature, for half-infinite intervals.

use thermite::{element::FloatElement, math::policy::Policy, prelude::*};

use super::*;

/// Exp-sinh quadrature on `$[a, \infty)$` or `$(-\infty, b]$`, levels `MIN..=MAX`: after
/// `$x = a + e^{\frac{\pi}{2}\sinh t}$` the integrand decays double-exponentially in `t` at both
/// ends (`$x \to a$` and `$x \to \infty$`), and the trapezoid rule in `t` converges exponentially,
/// through an endpoint singularity at `a` (`$x^{-1/2} e^{-x}$`) and for algebraic decay
/// (`$1/(1 + x)^2$`). Level `L` halves the step in `t` to `$2^{-L}$` and reuses every earlier
/// node.
///
/// One of `a`, `b` must be finite and the other infinite: `b = +inf` gives `$\int_a^\infty$`,
/// `a = -inf` gives `$\int_{-\infty}^b$` (by reflection), and swapped ends negate the result as
/// usual. A lane with both ends finite, both infinite, or a NaN end returns NaN, not converged.
/// The `_with_offset` forms call `f(x, end, offset)` with `end` the finite end and `offset` the
/// exact `x - end`.
///
/// The nodes run over `$t \in (-T, T)$`, `T` = 4 in binary32 and 6 in binary64: `x - a` from
/// about `$10^{-19}$` to `$10^{18}$` (binary32) or `$10^{-138}$` to `$10^{137}$` (binary64), so
/// `$x^2$` and the weights still fit. An integrand still significant out there is truncated, and
/// the edge term in the error estimate reports it.
///
/// Levels 0-6 come from tables, and deeper ones are formed on the fly, up to 10. `MIN` defaults to
/// 3, as for [`TanhSinh`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpSinh<const MIN: u32 = 3, const MAX: u32 = 10>;

/// The deepest level [`ExpSinh`] and [`SinhSinh`](super::SinhSinh) accept.
pub(super) const DEEPEST: u32 = 10;

/// `$(e^u, e^{-u}, w_+, w_-)$` at `t`, for the levels past the tables: `$u = \tfrac{\pi}{2}\sinh t$`,
/// `$w_\pm = \tfrac{\pi}{2}\cosh t\, e^{\pm u}$`. Below `T` neither node nor weight overflows,
/// and the weights scale the rounded nodes, so each pair stays consistent.
#[inline(always)]
#[thermite::no_panic]
fn node_at<P: Policy, T: RealMath>(t: T) -> (T, T, T, T) {
    let (s, c) = t.sinh_cosh_p::<P>();
    let xp = (s * T::FRAC_PI_2).exp_p::<P>();
    let xm = T::ONE / xp;
    let c = c * T::FRAC_PI_2;
    (xp, xm, c * xp, c * xm)
}

/// The half line from `end` towards `dir` (`$\pm 1$`) times infinity.
#[derive(Clone, Copy)]
struct HalfLine<V: GenericVector> {
    end: V,
    dir: V,
    /// Lanes with exactly one infinite end. The others contribute nothing, so they converge at
    /// once instead of driving the shared levels deeper.
    valid: V::Mask,
    /// The length scale `L`: nodes at `end + dir L x`, weights times `L` (1 unless a first pass
    /// saw only zeros, [`lane_scale`]).
    scale: V,
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> HalfLine<V> {
    /// The half line of `$\int_a^b$` and the sign of the result relative to it: NaN for a lane
    /// without exactly one infinite end (contributing nothing, so it converges at once).
    #[inline(always)]
    fn new(a: V, b: V) -> (Self, V) {
        let (a_inf, b_inf) = (a.abs().cmp_eq(V::INFINITY), b.abs().cmp_eq(V::INFINITY));
        let valid = (a_inf & b.is_finite()) | (b_inf & a.is_finite());
        let dir = b_inf.select(b, a).cmp_gt(V::ZERO).select(V::ONE, -V::ONE);
        let dir = valid.select(dir, V::ONE);
        let end = valid.select(b_inf.select(a, b), V::ZERO);
        // `$\int_a^{\pm\infty} = \pm\int_0^\infty f(a \pm y)$`, negated when `a` is the infinite end.
        let sign = valid.select(b_inf.select(dir, -dir), V::NAN);
        (
            HalfLine {
                end,
                dir,
                valid,
                scale: V::ONE,
            },
            sign,
        )
    }

    /// `f` at `t = 0` (`x = 1` past the end, or 0 if not finite).
    #[may_panic]
    #[inline(always)]
    fn centre<F: FnMut(V, V, V) -> V>(&self, f: &mut F) -> V {
        self.valid.select(
            finite(f(self.end + self.dir * self.scale, self.end, self.dir * self.scale)) * self.scale,
            V::ZERO,
        )
    }

    /// `$w_+ f_+ + w_- f_-$`, `$w_+ |f_+| + w_- |f_-|$` and whether both points were kept, at the
    /// node pair `$x_\pm$`. A non-finite value contributes nothing.
    /// Also `$x |f|$` at each point (`$x_-$`, then `$x_+$`), for [`rises`] and [`tail`], and the
    /// two distances `x` from the end.
    #[may_panic]
    #[inline(always)]
    #[allow(clippy::type_complexity)]
    fn pair<F: FnMut(V, V, V) -> V>(&self, f: &mut F, xp: V, xm: V, wp: V, wm: V) -> (V, V, V::Mask, [V; 2], [V; 2]) {
        let (mut s, mut l1, mut kept) = (V::ZERO, V::ZERO, V::ZERO.cmp_eq(V::ZERO));
        let (mut far, mut at) = ([V::ZERO; 2], [V::ZERO; 2]);
        let mut i = 0;
        for (x, w) in [(xm, wm), (xp, wp)] {
            let (x, w) = (x * self.scale, w * self.scale);
            let o = self.dir * x;
            let y = f(self.end + o, self.end, o);
            let ok = y.all_components_finite() & self.valid;
            kept &= ok;
            let y = ok.select(y, V::ZERO);
            let a = y.component_abs();
            s = w.mul_adde(y, s);
            l1 = w.mul_adde(a, l1);
            far[i] = x * a;
            at[i] = x;
            i += 1;
        }
        (s, l1, kept, far, at)
    }
}

/// One level's new nodes: `$\sum w f$`, `$\sum w |f|$`, the outermost kept pair's second
/// sum, the estimate of what truncating the rule at `T` leaves out at both ends, and whether
/// either end shows the sign of divergence ([`diverges`]).
pub(super) struct Row<V: GenericVector> {
    pub(super) sum: V,
    pub(super) l1: V,
    pub(super) edge: V,
    pub(super) rising: V::Mask,
    /// The area past the outermost kept nodes as their decay predicts ([`tail`]), already in
    /// the integral's units.
    pub(super) tail: V,
}

/// `$\int_X^\infty |f|$` past the outermost kept node `X` (`x`, `$x |f|$` = `outer`), from the
/// decay of `$x |f| \propto x^{-\varepsilon}$` between it and the kept node inside it (`xi`,
/// `inner`): `$X |f(X)| / \varepsilon$`, with
/// `$\varepsilon = \ln(\text{inner}/\text{outer}) / |\ln(X / x_i)|$`. The same toward a
/// finite end, with offsets for `x`. Exact for a power law, where the edge term (the outermost
/// node's own term) underestimates a slow tail like `$x^{-1.05}$` by orders of magnitude. Tiny
/// for a fast decay. 0 where `$x |f|$` does not fall outward ([`rises`] covers those), or is
/// subnormal there (too coarse to measure a decay).
#[inline(always)]
#[thermite::no_panic]
pub(super) fn tail<V: QuadratureVector>(outer: V, inner: V, x: V, xi: V) -> V {
    let decays = outer.cmp_ge(<V as SignedVector>::MIN_POSITIVE) & inner.cmp_gt(outer) & x.cmp_ne(xi);
    let t = outer * (x / xi).ln().abs() / (inner / outer).ln();
    decays.select(t, V::ZERO)
}

/// [`tail`] past the outermost of three kept nodes (`o` = `$x |f|$`, outermost first, at
/// distances `x`), corrected where the decay exponent itself falls outward: for
/// `$x |f| \propto u^{-p}$`, `$u = |\ln x|$`, the exponent is `$\varepsilon = p / u$` and the area
/// past `X` is `$X |f(X)| / \varepsilon \cdot p / (p - 1)$`, which the power law's estimate
/// misses by `$(p - 1) / p$`. `p` comes from the exponents between the outer two nodes and the
/// inner two: `$1/\varepsilon$` grows linearly in `u` with slope `$1/p$`. A power law (constant
/// exponent) or a decay that steepens outward is left as [`tail`] has it. `$p \le 1$` diverges,
/// which [`diverges`] reports. Doubled for safety.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn tail3<V: QuadratureVector>(o: [V; 3], x: [V; 3]) -> V {
    let base = tail(o[0], o[1], x[0], x[1]);
    let inner = tail(o[1], o[2], x[1], x[2]);
    let (l0, l1) = ((x[0] / x[1]).ln().abs(), (x[1] / x[2]).ln().abs());
    // 1 / exponent between each pair: tail / (x |f|) at its outer node.
    let (r0, r1) = (base / o[0], inner / o[1]);
    let slope = (r0 - r1) / ((l0 + l1) * V::HALF);
    let p = V::ONE / slope;
    let int = |k: LargeInt| V::splat(<V::Element as FloatElement>::from_int(k));
    let factor = (p / (p - V::ONE)).min(int(1 << 20));
    let falling = base.cmp_gt(V::ZERO) & inner.cmp_gt(V::ZERO) & slope.cmp_gt(V::ZERO) & p.cmp_gt(V::ONE);
    // Twice the model's figure: the exponents are differences over finite node spacings, and
    // the model holds only asymptotically.
    falling.select(base * factor, base) * V::TWO
}

/// Whether `$x |f|$` (or offset times `|f|` at a finite end) is at least as large at the
/// outermost kept node as at the one inside it, to `$2^{-10}$` (`$1/x$` ties, up to rounding),
/// both positive: the sign of a divergent end, where `$|f|$` falls no faster than
/// `$1/|x - c|$` toward a finite end `c` or `$1/|x|$` toward infinity.
#[inline(always)]
#[thermite::no_panic]
fn rises<V: QuadratureVector>(outer: V, inner: V) -> V::Mask {
    let int = |k: LargeInt| V::splat(<V::Element as FloatElement>::from_int(k));
    (outer * int(1024)).cmp_ge(inner * int(1023)) & inner.cmp_gt(V::ZERO)
}

/// The last three finite lanes of the vectors `rise` (newest first, where the newest has `n`
/// nodes and the others are full), outermost first and splatted, and the same lanes of `at`.
/// Zero where
/// there are not three.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn outer_three<V: QuadratureVector>(rise: [V; 3], n: usize, at: [V; 3]) -> ([V; 3], [V; 3]) {
    let (mut found, mut x) = ([V::ZERO; 3], [V::ZERO; 3]);
    let mut k = 0;
    let mut v = 0;
    while v < 3 && k < 3 {
        let (a, xa) = (rise[v].into_array(), at[v].into_array());
        // `n <= LANES` at every call; the clamp never binds.
        let mut i = if v == 0 { n.min(V::LANES) } else { V::LANES };
        while i > 0 && k < 3 {
            i -= 1;
            let t = V::splat(a[i]);
            if t.is_finite().all() {
                (found[k], x[k]) = (t, V::splat(xa[i]));
                k += 1;
            }
        }
        v += 1;
    }
    (found, x)
}

/// Whether the outermost kept nodes show the sign of a divergent end: `$x |f|$` (`o`, outermost
/// first, at distances `x` from the end) does not fall toward it ([`rises`]), or falls but the
/// area [`tail`] predicts past the outermost node is at least that past the one inside it (to
/// `$2^{-10}$`), as for `$1 / (x |\ln x|)$`, whose `$x |f|$` falls only logarithmically.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn diverges<V: QuadratureVector>(o: [V; 3], x: [V; 3]) -> V::Mask {
    let int = |k: LargeInt| V::splat(<V::Element as FloatElement>::from_int(k));
    let (t0, t1) = (tail(o[0], o[1], x[0], x[1]), tail(o[1], o[2], x[1], x[2]));
    rises(o[0], o[1]) | ((t0 * int(1024)).cmp_ge(t1 * int(1023)) & t1.cmp_gt(V::ZERO))
}

/// `v` pushed onto the front of `h` (newest first) where `m`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn shift<V: QuadratureVector>(m: V::Mask, h: [V; 3], v: V) -> [V; 3] {
    [m.select(v, h[0]), m.select(h[0], h[1]), m.select(h[1], h[2])]
}

/// The new nodes of `level` on `g`, every lane at every node.
#[inline(always)]
fn row<P: Policy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, level: u32, g: &HalfLine<V>) -> Row<V> {
    let (mut s, mut l1, mut edge) = (Sum::zero(), V::ZERO, V::ZERO);
    // `$x |f|$` toward the finite end and toward infinity at the three outermost kept pairs
    // (outermost first), and their distances from the end.
    let (mut o, mut ox) = ([[V::ZERO; 3]; 2], [[V::ZERO; 3]; 2]);
    // One loop for tabulated and formed nodes, so the integrand is inlined once.
    let table = (level as usize) < <Elem<V>>::ES_LEVELS;
    let (start, end) = if table {
        let rows = <Elem<V>>::ES_ROW;
        (rows[level as usize], rows[level as usize + 1])
    } else {
        (0, ((<Elem<V>>::ES_T_MAX as LargeInt) << (level - 1)) as usize)
    };
    // Sliced once, so the per-node indexing needs no bounds checks (empty past the tables).
    let r = if table { start..end } else { 0..0 };
    let (xps, xms, wps, wms) = (
        &<Elem<V>>::ES_XP[r.clone()],
        &<Elem<V>>::ES_XM[r.clone()],
        &<Elem<V>>::ES_WP[r.clone()],
        &<Elem<V>>::ES_WM[r],
    );
    let scale = Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << level));
    let mut j = 0;
    while j < end - start {
        let (xp, xm, wp, wm) = if table && j < xps.len() && j < xms.len() && j < wps.len() && j < wms.len() {
            (promote_element(xps[j]), promote_element(xms[j]), promote_element(wps[j]), promote_element(wms[j]))
        } else {
            let t = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2 * j as LargeInt + 1)) * scale;
            let (xp, xm, wp, wm) = node_at::<P, Pr<V>>(t);
            (
                V::from_primal(xp),
                V::from_primal(xm),
                V::from_primal(wp),
                V::from_primal(wm),
            )
        };
        let (ds, dl, kept, far, at) = g.pair(f, xp, xm, wp, wm);
        s.add(ds);
        edge = kept.select(dl, edge);
        for k in 0..2 {
            (o[k], ox[k]) = (shift(kept, o[k], far[k]), shift(kept, ox[k], at[k]));
        }
        l1 += dl;
        j += 1;
    }
    Row {
        sum: s.value(),
        l1,
        edge,
        rising: diverges(o[0], ox[0]) | diverges(o[1], ox[1]),
        tail: tail3(o[0], ox[0]) + tail3(o[1], ox[1]),
    }
}

/// [`row`] with the level's nodes spread across the lanes and summed across them (every lane
/// holds the result). Padding lanes sit at `x = 1` with weight 0.
#[inline(always)]
fn row_lanes<P: Policy, V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, level: u32, g: &HalfLine<V>) -> Row<V> {
    let (zero, one) = zero_one::<V>();
    // The last vector with a kept pair (dropped lanes NaN) and its node count.
    let (mut s, mut l1, mut last, mut n_last) = (Sum::zero(), V::ZERO, V::ZERO, 1);
    // `$x |f|$` toward each end at that vector's kept pairs (dropped lanes NaN), and at the two
    // vectors with a kept pair before it (newest first), and the points' distances from the end.
    let (mut rise, mut at) = ([[V::NAN; 3]; 2], [[V::ZERO; 3]; 2]);
    // One loop for tabulated and formed nodes, so the integrand is inlined once.
    let table = (level as usize) < <Elem<V>>::ES_LEVELS;
    let (mut j, end) = if table {
        let rows = <Elem<V>>::ES_ROW;
        (rows[level as usize], rows[level as usize + 1])
    } else {
        (0, ((<Elem<V>>::ES_T_MAX as LargeInt) << (level - 1)) as usize)
    };
    // Past the tables: the odd multiples 2k + 1 of `scale`, one per lane, stepped by 2 LANES
    // (exact integers).
    let scale = Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int((1 as LargeInt) << level));
    let two = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2));
    let mut odd = Pr::<V>::indexed().mul_adde(two, Pr::<V>::ONE);
    let step = Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(2 * V::LANES as LargeInt));
    while j < end {
        let n = (end - j).min(V::LANES);
        let (xp, xm, wp, wm) = if table {
            (
                promote_slice::<V>(&<Elem<V>>::ES_XP[j..end], one),
                promote_slice::<V>(&<Elem<V>>::ES_XM[j..end], one),
                promote_slice::<V>(&<Elem<V>>::ES_WP[j..end], zero),
                promote_slice::<V>(&<Elem<V>>::ES_WM[j..end], zero),
            )
        } else {
            // Padding lanes sit at the first node, weight 0.
            let used = Pr::<V>::prefix_mask(n);
            let (xp, xm, wp, wm) = node_at::<P, Pr<V>>(used.select(odd, Pr::<V>::ONE) * scale);
            odd += step;
            (
                V::from_primal(xp),
                V::from_primal(xm),
                V::from_primal(used.select(wp, Pr::<V>::ZERO)),
                V::from_primal(used.select(wm, Pr::<V>::ZERO)),
            )
        };
        let (ds, dl, kept, far, x) = g.pair(f, xp, xm, wp, wm);
        s.add(ds);
        if (kept & V::prefix_mask(n)).any() {
            (last, n_last) = (kept.select(dl, V::NAN), n);
            let all = V::ZERO.cmp_eq(V::ZERO);
            for k in 0..2 {
                rise[k] = shift(all, rise[k], kept.select(far[k], V::NAN));
                at[k] = shift(all, at[k], x[k]);
            }
        }
        l1 += dl;
        j += V::LANES;
    }
    let ((o0, x0), (o1, x1)) = (outer_three(rise[0], n_last, at[0]), outer_three(rise[1], n_last, at[1]));
    Row {
        sum: V::splat(s.value().sum_elements()),
        l1: V::splat(l1.sum_elements()),
        edge: outermost(last, n_last),
        rising: diverges(o0, x0) | diverges(o1, x1),
        tail: tail3(o0, x0) + tail3(o1, x1),
    }
}

/// The outermost term of a vector of `n` nodes whose points were kept (dropped ones are NaN),
/// in every lane.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn outermost<V: QuadratureVector>(terms: V, n: usize) -> V {
    let buf = terms.into_array();
    let mut i = n;
    while i > 0 {
        i -= 1;
        let t = V::splat(buf[i]);
        if t.is_finite().all() {
            return t;
        }
    }
    V::ZERO
}

/// The running trapezoid sums of a rule on the whole `t` line: the `t = 0` term (weight
/// `$\pi/2$`), then each level's row, the step `$2^{-L}$` at level `L`.
pub(super) struct Trapezoid<V> {
    sum: Sum<V>,
    abs: Sum<V>,
    h: V,
}

#[thermite::no_panic_all]
impl<V: QuadratureVector> Trapezoid<V> {
    /// From `f` at the centre (lanes form: in lane 0 only, the rest 0).
    #[inline(always)]
    pub(super) fn new(y0: V, lanes: bool) -> Self {
        let (mut term, mut abs) = (y0 * V::FRAC_PI_2, y0.component_abs() * V::FRAC_PI_2);
        if lanes {
            (term, abs) = (V::splat(term.sum_elements()), V::splat(abs.sum_elements()));
        }
        let (mut sum, mut a) = (Sum::zero(), Sum::zero());
        sum.add(term);
        a.add(abs);
        Trapezoid { sum, abs: a, h: V::TWO }
    }

    #[inline(always)]
    pub(super) fn level(&mut self, r: Row<V>) -> Estimate<V> {
        self.h *= V::HALF;
        self.sum.add(r.sum);
        self.abs.add(r.l1);
        Estimate {
            value: self.sum.value() * self.h,
            l1: self.abs.value() * self.h,
            edge: (r.edge * self.h).max(r.tail),
            rising: r.rising,
            // On a half or whole line a value that is not finite far out is usually a decaying
            // `f` formed as inf/inf, not a lost region.
            lost: V::ZERO.cmp_lt(V::ZERO),
        }
    }
}

/// The result scaled by `sign`. A NaN sign marks a lane whose ends the rule does not take.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn signed<V: RealMath>(mut r: Integral<V, V::Mask>, sign: V) -> Integral<V, V::Mask> {
    r.value *= sign;
    r.converged &= sign.is_finite();
    r
}

/// `r` with [`Outcome::InvalidInterval`] where a lane has ends the rule does not take (a NaN
/// `sign`). For the rules' own entry points: [`Auto`] runs them with such lanes on purpose.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn checked<T, M, V: RealMath>(mut r: Integral<T, M>, sign: V) -> Integral<T, M> {
    if !sign.is_finite().all() {
        r.outcome = Outcome::InvalidInterval;
    }
    r
}

/// Per lane, the length scale of the half line from `end` toward `dir` times infinity (or of
/// the whole line, `whole`: both directions from 0): the power of 4 `L` (from `$4^{-K}$` to
/// `$4^K$`, K = 32 in binary64, 16 in binary32) at which `$L |f|$` there is largest, 1 where
/// `f` is zero or not finite at every probe, or where the mass at unit scale is not negligible
/// next to it (as [`half_scale`](super::auto) decides). A lane that saw only zeros, or did not
/// converge, at unit scale runs again at this one where it differs: a density centred at 1000
/// or a decay over a microsecond falls between the unit-scale nodes.
#[inline(always)]
pub(super) fn lane_scale<V: QuadratureVector, F: FnMut(V, V, V) -> V>(f: &mut F, end: V, dir: V, whole: bool) -> V {
    let int = |k: LargeInt| V::splat(<V::Element as FloatElement>::from_int(k));
    let narrow =
        <V as FloatConsts>::EPSILON.cmp_gt(V::splat(<V::Element as FloatElement>::from_ratio(1, 10_000_000_000)));
    let k_max = if narrow.all() { 16 } else { 32 };
    let quarter = V::ONE / int(4);
    let mut l = V::ONE;
    let mut k = 0;
    while k < k_max {
        l *= quarter;
        k += 1;
    }
    let (mut best, mut best_mass, mut unit) = (V::ONE, V::ZERO, V::ZERO);
    // Both directions for the whole line: one call site, the sign alternating per probe.
    let probes = if whole { 2 } else { 1 };
    let mut k = 0;
    while k <= 2 * k_max * probes {
        let side = if whole && k % 2 == 1 { -V::ONE } else { V::ONE };
        let o = dir * side * l;
        let mass = l * f(end + o, end, o).component_abs();
        let fine = mass.is_finite();
        let better = fine & mass.cmp_gt(best_mass);
        (best, best_mass) = (better.select(l, best), better.select(mass, best_mass));
        if k / probes == k_max as usize {
            unit = fine.select(unit.max(mass), unit);
        }
        if !whole || k % 2 == 1 {
            l *= int(4);
        }
        k += 1;
    }
    // Unit scale unless the mass there is negligible next to the best, as for the lanes form.
    unit.cmp_ge(best_mass / int(1024)).select(V::ONE, best)
}

/// The per-lane form, at `Q`'s tolerance (formed here, inside the dispatch). Lanes that saw
/// only zeros, or did not converge, at unit scale run again at their own scale where that
/// differs ([`lane_scale`]).
#[thermite::dispatch(V, outline)]
pub(super) fn per_lane<Q, V, F, const MIN: u32, const MAX: u32>(f: F, a: V, b: V) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let (mut g, sign) = HalfLine::new(a, b);
    let mut result: Option<Integral<V, V::Mask>> = None;
    let mut rerun = V::ZERO.cmp_lt(V::ZERO);
    // One call site for the integrand's rows: the second pass reruns the same loop.
    let mut pass = 0;
    while pass < 2 {
        let mut run = Trapezoid::new(g.centre(&mut f), false);
        let mut lv = Levels::<V, MIN, MAX, true>::new(tolerance::<Q, V>(), 0)
            .predicting(policy::nested_tolerance::<Q, V>())
            .only(g.valid);
        while let Some(level) = lv.next() {
            lv.add(run.level(row::<QuadratureMath<Q>, V, F>(&mut f, level, &g)));
        }
        let r = lv.finish();
        match result {
            None => {
                let doubtful = (r.l1.cmp_eq(V::ZERO) | !r.converged) & g.valid;
                let mut s = V::ONE;
                if doubtful.any() {
                    s = lane_scale(&mut f, g.end, g.dir, false);
                    rerun = doubtful & s.cmp_ne(V::ONE);
                }
                if !rerun.any() {
                    return signed(r, sign);
                }
                g.scale = rerun.select(s, V::ONE);
                result = Some(r);
            }
            Some(first) => {
                let converged = (rerun & r.converged) | (!rerun & first.converged);
                let r = Integral {
                    value: rerun.select(r.value, first.value),
                    error: rerun.select(r.error, first.error),
                    l1: rerun.select(r.l1, first.l1),
                    levels: r.levels.max(first.levels),
                    converged,
                    outcome: if converged.all() {
                        Outcome::Converged
                    } else {
                        // This pass reran the other lanes unchanged, so its outcome
                        // covers every lane.
                        r.outcome
                    },
                };
                return signed(r, sign);
            }
        }
        pass += 1;
    }
    signed(result.expect("two passes"), sign)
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
    let (g, sign) = HalfLine::new(V::splat(a), V::splat(b));
    let y0 = V::prefix_mask(1).select(g.centre(&mut f), V::ZERO);
    let mut run = Trapezoid::new(y0, true);
    let mut lv =
        Levels::<V, MIN, MAX, true>::new(tolerance::<Q, V>(), 0).predicting(policy::nested_tolerance::<Q, V>());
    while let Some(level) = lv.next() {
        lv.add(run.level(row_lanes::<QuadratureMath<Q>, V, _>(&mut f, level, &g)));
    }
    checked(lane0(signed(lv.finish(), sign)), sign)
}

impl<const MIN: u32, const MAX: u32> Quadrature for ExpSinh<MIN, MAX> {
    #[inline(always)]
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "ExpSinh levels stop at 10") };
        checked(per_lane::<Q, V, F, MIN, MAX>(f, a, b), HalfLine::new(a, b).1)
    }
}

impl<const MIN: u32, const MAX: u32> QuadratureLanes for ExpSinh<MIN, MAX> {
    #[inline(always)]
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "ExpSinh levels stop at 10") };
        lanes::<Q, V, F, MIN, MAX>(f, a, b)
    }
}
