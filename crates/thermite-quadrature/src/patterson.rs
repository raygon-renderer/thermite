//! Gauss-Kronrod-Patterson nested quadrature.

use super::policy::rule_tolerance;
use super::*;

/// The nested Gauss-Kronrod-Patterson rules, levels `MIN..=MAX`: level `k` is the
/// `$2^{k+2} - 1$`-point rule (3, 7, 15, 31, 63, 127, 255 points), each keeping every node of
/// the one before, so a level costs only its new nodes. A level extending one of `p` points is
/// exact through degree `$3p + 2$`, which makes it the cheapest of the rules on an integrand
/// analytic around the interval. Endpoint singularities converge slowly (see [`TanhSinh`]).
///
/// `MIN` defaults to 2 (15 points): agreement between the 3- and 7-point rules can be an
/// accident of a feature both miss.
#[derive(Clone, Copy, Debug, Default)]
pub struct Patterson<const MIN: u32 = 2, const MAX: u32 = 6>;

/// The deepest level tabulated.
const DEEPEST: u32 = 6;

/// The node index to evaluate up to before the estimate at `level`: all of the levels below
/// `MIN` at once (no estimate before `MIN` is used), then one level at a time.
#[inline(always)]
#[thermite::no_panic]
fn upto<E: QuadratureTables, const MIN: u32>(nest: &Nest<E>, level: u32, next: usize) -> usize {
    if level == 0 {
        nest.start[MIN as usize]
    } else if level >= MIN {
        nest.start[level as usize + 1]
    } else {
        next
    }
}

/// The per-lane form, with `BAIL` stopping lanes that converge only algebraically (at `Q`'s
/// `bail_ratio`), at `Q`'s tolerance or, with `SQUARED`, [`Auto`]'s.
#[thermite::dispatch(V, outline)]
pub(super) fn per_lane<Q, V, F, const MIN: u32, const MAX: u32, const BAIL: bool, const SQUARED: bool>(
    f: F,
    a: V,
    b: V,
) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let g = Geometry::whole(a, b);
    let nest = Nest::<Elem<V>>::patterson();
    // Every level's estimate accumulates as its nodes arrive.
    let (mut acc, mut abs) = ([V::ZERO; NEST_LEVELS], [V::ZERO; NEST_LEVELS]);
    let mut next = 0;
    let bail = if BAIL { Q::PARAMS.bail_ratio } else { 0 };
    let mut lv = Levels::<V, MIN, MAX, false, true>::new(rule_tolerance::<Q, V, SQUARED>(), bail)
        .trending(policy::trend_quiet::<Q, V>())
        .trending_until(MIN)
        .only(a.cmp_ne(b));
    let mut lost = V::ZERO.cmp_lt(V::ZERO);
    while let Some(level) = lv.next() {
        let end = upto::<_, MIN>(&nest, level, next);
        lost |= nested_lanewise(&mut f, &nest, &g, next, end, MAX as usize, &mut acc, &mut abs);
        next = next.max(end);
        lv.add(Estimate {
            value: acc[level as usize] * g.half,
            l1: abs[level as usize] * g.half.abs(),
            edge: V::ZERO,
            rising: V::ZERO.cmp_lt(V::ZERO),
            lost,
        });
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
    let nest = Nest::<Elem<V>>::patterson();
    let (mut acc, mut abs) = ([V::ZERO; NEST_LEVELS], [V::ZERO; NEST_LEVELS]);
    let mut next = 0;
    let mut lv = Levels::<V, MIN, MAX, false, true>::new(tolerance::<Q, V>(), 0)
        .trending(policy::trend_quiet::<Q, V>())
        .trending_until(MIN)
        .only(g.a.cmp_ne(g.b));
    let mut lost = false;
    while let Some(level) = lv.next() {
        let end = upto::<_, MIN>(&nest, level, next);
        lost |= nested_lanes(&mut f, &nest, &g, next, end, MAX as usize, &mut acc, &mut abs).1;
        next = next.max(end);
        let never = V::ZERO.cmp_lt(V::ZERO);
        lv.add(Estimate {
            value: V::splat(acc[level as usize].sum_elements()) * g.half,
            l1: V::splat(abs[level as usize].sum_elements()) * g.half.abs(),
            edge: V::ZERO,
            rising: never,
            lost: V::ZERO.cmp_lt(if lost { V::ONE } else { V::ZERO }),
        });
    }
    lane0(lv.finish())
}

impl<const MIN: u32, const MAX: u32> Quadrature for Patterson<MIN, MAX> {
    #[inline(always)]
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "Patterson levels stop at 6 (255 points)") };
        per_lane::<Q, V, F, MIN, MAX, false, false>(f, a, b)
    }
}

impl<const MIN: u32, const MAX: u32> QuadratureLanes for Patterson<MIN, MAX> {
    #[inline(always)]
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= DEEPEST, "Patterson levels stop at 6 (255 points)") };
        lanes::<Q, V, F, MIN, MAX>(f, a, b)
    }
}
