//! Gauss-Kronrod quadrature.

use thermite::{element::FloatElement, generic_array::GenericArray, prelude::*};

use super::adaptive::{Kind, no_room};
use super::*;

/// A Gauss-Kronrod pair, the `n`-point Gauss rule and its `N = 2n + 1`-point Kronrod
/// extension (`N` one of 15, 21, 31, 41, 51, 61), with `$|K - G|$` each panel's error
/// estimate, refined by bisection to depth `MAX`.
///
/// - One integral across lanes ([`QuadratureLanesIn`]) refines adaptively: the subintervals
///   with the largest error are bisected first, half a vector of them at a time, the lanes
///   each evaluating one half. That finds interior kinks and narrow peaks the nested rules
///   smear over. The subintervals live in the caller's [`Panels`].
/// - Every lane its own integral ([`Quadrature`]) refines uniformly: level `k` covers the
///   interval with `$2^k$` panels, so `MAX` is best kept small there.
///
/// The estimate `$|K - G|$` is the error of the Gauss rule, while the result is the Kronrod
/// one, typically far more accurate.
#[derive(Clone, Copy, Debug, Default)]
pub struct GaussKronrod<const N: usize = 15, const MAX: u32 = 10>;

/// The `[x, 1 - x, Kronrod weight, Gauss weight]` rows of the `N`-point rule.
#[inline(always)]
#[thermite::no_panic]
fn rule<E: GaussKronrodTables, const N: usize>() -> &'static [[E; 4]] {
    const {
        assert!(
            matches!(N, 15 | 21 | 31 | 41 | 51 | 61),
            "Gauss-Kronrod N is 15, 21, 31, 41, 51 or 61"
        )
    };
    thermite::const_match! { N;
        15 => E::GK15,
        21 => E::GK21,
        31 => E::GK31,
        41 => E::GK41,
        51 => E::GK51,
        _ => E::GK61,
    }
}

/// `(K, G, $\int |f|$)` on the panel `g`, per lane, and the lanes where a value was lost
/// ([`Geometry::values`]): `f` is not finite over a region there, and counted as 0.
#[inline(always)]
fn panel<V: QuadratureVector, F: FnMut(V, V, V) -> V, const N: usize>(
    f: &mut F,
    g: &Geometry<V>,
) -> (V, V, V, V::Mask) {
    let t = rule::<Elem<V>, N>();
    let (y, mut lost) = g.centre_value(f);
    let (wk, wg) = (promote_element::<V>(t[0][2]), promote_element::<V>(t[0][3]));
    let (mut k, mut ga, mut l1) = (wk * y, wg * y, wk * y.component_abs());
    let mut i = 1;
    while i < t.len() {
        let (s, sa, _, gone) = g.pair_at(f, t[i][0], t[i][1]);
        lost |= gone;
        let (wk, wg) = (promote_element::<V>(t[i][2]), promote_element::<V>(t[i][3]));
        k = wk.mul_adde(s, k);
        ga = wg.mul_adde(s, ga);
        l1 = wk.mul_adde(sa, l1);
        i += 1;
    }
    (k * g.half, ga * g.half, l1 * g.half.abs(), lost)
}

#[thermite::dispatch(V, outline)]
fn per_lane<Q, V, F, const N: usize, const MAX: u32>(f: F, a: V, b: V) -> Integral<V, V::Mask>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
{
    let mut f = f;
    let tolerance = tolerance::<Q, V>().component(0);
    let never = V::ZERO.cmp_lt(V::ZERO);
    let whole = Geometry::whole(a, b);
    // An empty interval is done from the start.
    let empty = a.cmp_eq(b);
    let (mut value, mut error, mut norm) = (V::ZERO, empty.select(V::ZERO, V::INFINITY), V::ZERO);
    let (mut done, mut converged) = (empty, empty);
    // Lanes where `f`, or a sum, left the format: finer panels only find more of it.
    let mut blown = never;
    let mut level = 0;
    loop {
        let panels = 1u64 << level;
        let width = (b - a) * exp2_neg::<V>(level);
        let (mut sum, mut err, mut l1) = (Sum::zero(), V::ZERO, V::ZERO);
        let (mut pa, mut p) = (a, 0);
        let mut lost = never;
        while p < panels {
            let pb = if p + 1 == panels {
                b
            } else {
                width.mul_adde(
                    V::from_primal(Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(p as LargeInt + 1))),
                    a,
                )
            };
            let (k, g, l, gone) = panel::<V, F, N>(&mut f, &whole.panel(pa, pb));
            lost |= gone;
            sum.add(k);
            err += scaled_error::<Q, V>((k - g).error_abs(), l);
            l1 += l;
            pa = pb;
            p += 1;
        }
        let total = sum.value();
        let gone = (lost | !(total.all_components_finite() & l1.all_components_finite())) & !done;
        let err = gone.select(V::INFINITY, err);
        let ok = fits(err, l1, tolerance) & !done;
        value = done.select(value, total);
        error = done.select(error, err);
        norm = done.select(norm, l1);
        converged |= ok;
        blown |= gone;
        done |= ok | gone;
        if done.all() || level == MAX {
            break;
        }
        level += 1;
    }
    Integral {
        value,
        error,
        l1: norm,
        levels: level,
        converged,
        outcome: if converged.all() {
            Outcome::Converged
        } else if blown.any() {
            Outcome::Overflow
        } else {
            Outcome::MaxDepth
        },
    }
}

/// One lane's worth of an element, a slot index or a depth: lane buffers sized by the vector,
/// so nothing oversized is zeroed per round.
type LaneArray<V, T> = GenericArray<T, <V as GenericVector>::Lanes>;

/// Evaluates the panels `[la[i], lb[i]]`, one per lane, the first `n` of them into
/// `slots[i]` at `depths[i]` (the rest are padding). A panel that lost a value is blind, its
/// error infinite until bisection isolates the region, and one with nothing but zeros besides
/// is spent.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_panels<Q: QuadraturePolicy, V: QuadratureVector, F: FnMut(V, V, V) -> V, const N: usize>(
    f: &mut F,
    whole: &Geometry<V>,
    store: &mut [Panel<V>],
    la: &LaneArray<V, V::Element>,
    lb: &LaneArray<V, V::Element>,
    slots: &LaneArray<V, usize>,
    depths: &LaneArray<V, u8>,
    n: usize,
) {
    let (pa, pb) = (V::from_slice(la), V::from_slice(lb));
    let (k, g, l, lost) = panel::<V, F, N>(f, &whole.panel(pa, pb));
    let e = lost.select(V::INFINITY, scaled_error::<Q, V>((k - g).error_abs(), l));
    // 1 where nothing was lost, 0 where something was, -1 where nothing else was seen.
    let state = lost
        .select(l.cmp_eq(V::ZERO).select(-V::ONE, V::ZERO), V::ONE)
        .into_array();
    let (kb, lbuf, eb, keys) = (
        k.into_array(),
        l.into_array(),
        e.into_array(),
        e.max_component().into_array(),
    );
    let mut i = 0;
    while i < n {
        let p = &mut store[slots[i]];
        (p.a, p.b, p.value, p.l1, p.err, p.key) = (la[i], lb[i], kb[i], lbuf[i], eb[i], keys[i]);
        let s = V::splat(state[i]);
        p.blind = s.cmp_le(V::ZERO).all();
        p.kind = if s.cmp_lt(V::ZERO).all() { Kind::Spent } else { Kind::Nested };
        p.depth = depths[i];
        i += 1;
    }
}

#[thermite::dispatch(V, outline)]
fn lanes_in<Q, V, F, S, const N: usize, const MAX: u32>(
    scratch: &mut S,
    f: F,
    a: V::Element,
    b: V::Element,
) -> Integral<V::Element, bool>
where
    Q: QuadraturePolicy,
    V: QuadratureVector,
    F: FnMut(V, V, V) -> V,
    S: Panels<V> + ?Sized,
{
    let mut f = f;
    let tolerance = tolerance::<Q, V>().component(0);
    let lanes = V::LANES;
    if !scratch.reserve_panels(lanes) {
        return no_room::<V>();
    }
    let (av, bv) = (V::splat(a), V::splat(b));
    if av.cmp_eq(bv).all() {
        // An empty interval: every node would sit on its end, where `f` is never sampled.
        let zero = V::ZERO.extract::<0>();
        return Integral {
            value: zero,
            error: zero,
            l1: zero,
            levels: 0,
            converged: true,
            outcome: Outcome::Converged,
        };
    }
    let whole = Geometry::whole(av, bv);

    // Start from LANES equal panels: one round of calls either way.
    let mut slots = LaneArray::<V, usize>::default();
    let mut depths = LaneArray::<V, u8>::default();
    let mut i = 0;
    while i < lanes {
        slots[i] = i;
        i += 1;
    }
    let width = (bv - av)
        * V::from_primal(Pr::<V>::ONE / Pr::<V>::splat(<Elem<V> as FloatElement>::from_int(lanes as LargeInt)));
    let idx = V::from_primal(Pr::<V>::indexed());
    let left = width.mul_adde(idx, av);
    let right = V::prefix_mask(lanes - 1).select(width.mul_adde(idx + V::ONE, av), bv);
    let (mut la, mut lb) = (left.into_array(), right.into_array());
    eval_panels::<Q, V, F, N>(&mut f, &whole, scratch.slots(), &la, &lb, &slots, &depths, lanes);
    let mut count = lanes;

    // Bisect the worst subintervals, half a vector of them per round, until the summed
    // error estimate meets the tolerance.
    let per_round = (lanes / 2).max(1);
    let mut deepest = 0;
    loop {
        let store = &scratch.slots()[..count];
        // The totals and the worst refinable subintervals in one pass: `pick[..n]` by key,
        // largest first, an earlier panel first among equals. The value total (a compensated
        // sum, the longest chain) is formed only at the stop.
        // `open` is the error bisection can still remove, and `stuck` whether a blind panel is
        // past refining, which leaves the total error infinite for good.
        let (mut l1, mut err, mut open, mut stuck) = (V::ZERO, V::ZERO, V::ZERO, false);
        let mut pick = LaneArray::<V, usize>::default();
        let mut n = 0;
        let mut i = 0;
        while i < count {
            let p = &store[i];
            l1 += V::splat(p.l1);
            err += V::splat(p.err);
            if p.kind != Kind::Spent && (p.depth as u32) < MAX {
                open += V::splat(p.err);
                let mut j = n;
                while j > 0 && p.key > store[pick[j - 1]].key {
                    j -= 1;
                }
                if j < per_round {
                    let mut k = n.min(per_round - 1);
                    while k > j {
                        pick[k] = pick[k - 1];
                        k -= 1;
                    }
                    pick[j] = i;
                    n = (n + 1).min(per_round);
                }
            } else {
                stuck |= p.blind;
            }
            i += 1;
        }
        let converged = fits(err, l1, tolerance).all();
        // With a blind panel stuck, stop once what is left to refine is negligible.
        let futile = stuck
            && (open * V::splat(<V::Element as FloatElement>::from_int(8)))
                .within(l1, tolerance)
                .all();
        if converged || futile {
            n = 0;
        }
        let full = n != 0 && !scratch.reserve_panels(count + n);
        if n == 0 || full {
            let mut value = Sum::<V>::zero();
            for p in &scratch.slots()[..count] {
                value.add(V::splat(p.value));
            }
            let outcome = if converged {
                Outcome::Converged
            } else if stuck {
                Outcome::Overflow
            } else if full {
                Outcome::OutOfScratch
            } else {
                Outcome::MaxDepth
            };
            return Integral {
                value: value.value().extract::<0>(),
                error: err.extract::<0>(),
                l1: l1.extract::<0>(),
                levels: deepest,
                converged,
                outcome,
            };
        }

        // Halves `0..n` the left ones, `n..2n` the right, `LANES` per call. Padding lanes
        // repeat a chunk's first panel.
        let store = scratch.slots();
        // The parents' ends and child depth, read before any left half overwrites its parent's
        // slot (one lane: the halves take two calls).
        let (mut pa, mut pb) = (la.clone(), lb.clone());
        let mut pd = LaneArray::<V, u8>::default();
        let mut i = 0;
        while i < lanes {
            let p = &store[pick[if i < n { i } else { 0 }]];
            (pa[i], pb[i], pd[i]) = (p.a, p.b, p.depth + 1);
            i += 1;
        }
        let (lo, hi) = (V::from_slice(&pa), V::from_slice(&pb));
        let mid = (lo + (hi - lo) * V::HALF).into_array();
        let mut j = 0;
        while j < 2 * n {
            let end = (j + lanes).min(2 * n);
            let mut c = 0;
            while c < lanes {
                let h = if j + c < end { j + c } else { j };
                let i = if h < n { h } else { h - n };
                let d = pd[i];
                deepest = deepest.max(d as u32);
                (la[c], lb[c], slots[c], depths[c]) = if h < n {
                    (pa[i], mid[i], pick[i], d)
                } else {
                    (mid[i], pb[i], count + i, d)
                };
                c += 1;
            }
            eval_panels::<Q, V, F, N>(&mut f, &whole, store, &la, &lb, &slots, &depths, end - j);
            j = end;
        }
        count += n;
    }
}

impl<const N: usize, const MAX: u32> Quadrature for GaussKronrod<N, MAX> {
    #[inline(always)]
    fn integrate_with_offset<Q, V, F>(f: F, a: V, b: V) -> Integral<V, V::Mask>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        const { assert!(MAX <= 20, "GaussKronrod refines uniformly per lane: depth stops at 20") };
        per_lane::<Q, V, F, N, MAX>(f, a, b)
    }
}

impl<const N: usize, const MAX: u32> QuadratureLanesIn for GaussKronrod<N, MAX> {
    #[inline(always)]
    fn integrate_lanes_in_with_offset<Q, V, F, S>(
        scratch: &mut S,
        f: F,
        a: V::Element,
        b: V::Element,
    ) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
        S: Panels<V> + ?Sized,
    {
        const { assert!(MAX < 64, "GaussKronrod depth stops at 63") };
        lanes_in::<Q, V, F, S, N, MAX>(scratch, f, a, b)
    }
}

#[cfg(feature = "alloc")]
impl<const N: usize, const MAX: u32> QuadratureLanes for GaussKronrod<N, MAX> {
    #[inline(always)]
    fn integrate_lanes_with_offset<Q, V, F>(f: F, a: V::Element, b: V::Element) -> Integral<V::Element, bool>
    where
        Q: QuadraturePolicy,
        V: QuadratureVector,
        F: FnMut(V, V, V) -> V,
    {
        let mut scratch = alloc::vec::Vec::new();
        Self::integrate_lanes_in_with_offset::<Q, V, F, _>(&mut scratch, f, a, b)
    }
}
