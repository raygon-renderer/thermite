//! Curves laid end to end on one domain.

use thermite::math::{PrimalProjection, RealMath};
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use super::{breakpoint_at, breakpoint_pair, splat_index};
use crate::arc::sum_integral;
use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Integral, Jet, Point};

/// Per-lane select between two jets.
#[inline(always)]
#[thermite::no_panic]
fn select_jet<V: FloatVector, const D: usize, const C: usize>(
    m: V::Mask,
    on: &Jet<V, D, C>,
    off: Jet<V, D, C>,
) -> Jet<V, D, C> {
    let mut out = off;
    let mut k = 0;
    while k < C {
        for_each_coord!(D, d => {
            out.coords[d].c[k] = m.select(on.coords[d].c[k], out.coords[d].c[k]);
        });
        k += 1;
    }
    out
}

#[inline(always)]
#[thermite::no_panic]
fn select_point<V: FloatVector, const D: usize>(m: V::Mask, on: Point<V, D>, mut off: Point<V, D>) -> Point<V, D> {
    for_each_coord!(D, d => {
        off[d] = m.select(on[d], off[d]);
    });
    off
}


/// `a` on its own domain `[a_0, a_1]`, then `b` shifted to start at `a_1`:
/// `$r(x) = a(x)$` for `$x < a_1$` and `$b(x - (a_1 - b_0))$` from `a_1` on,
/// over `$[a_0, a_1 + (b_1 - b_0)]$`.
///
/// # Breakpoints
///
/// `a`'s, then `b`'s shifted: `segments() = a.segments() + b.segments()`,
/// and the join `a_1` is breakpoint `a.segments()`, so arc length and
/// sampling never integrate across it.
///
/// # Jets
///
/// Each lane takes the jet of its own piece. Both pieces are evaluated (each
/// skipped when no lane needs it) and selected per lane. A lane exactly at
/// the join takes `b`. Lanes past either end extrapolate the end piece.
///
/// The pieces are not made to meet: if `$a(a_1) \ne b(b_0)$` the chain jumps
/// at the join (translate `b` with an [`Affine`](super::Affine) to close
/// the gap), and it is only as smooth there as the pieces' jets agree. The
/// shift `$a_1 - b_0$` is rounded once at construction.
#[derive(Clone, Copy, Debug)]
pub struct Chain<A, B, E> {
    a: A,
    b: B,
    join: E,
    shift: E,
    na: usize,
    nb: usize,
}

impl<A, B, E: FloatElement> Chain<A, B, E> {
    /// Reads both domains through their breakpoints, evaluated in `V`.
    #[inline(always)]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(a: A, b: B) -> Self
    where
        A: CurveAt<V, D, E>,
        B: CurveAt<V, D, E>,
    {
        let (na, nb) = (a.segments(), b.segments());
        let join = breakpoint_at::<V, A, D>(&a, na);
        let shift = join - breakpoint_at::<V, B, D>(&b, 0);
        Self {
            a,
            b,
            join,
            shift,
            na,
            nb,
        }
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn first(&self) -> &A {
        &self.a
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn second(&self) -> &B {
        &self.b
    }

    /// The parameter where `b` takes over.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn join(&self) -> E {
        self.join
    }
}

#[thermite::no_panic_all]
impl<E, S, A, B, const D: usize> Curve<D, S> for Chain<A, B, E> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.na + self.nb
    }
}

impl<E: FloatElement + IntoVector<V>, V: RealMath, S, A, B, const D: usize> CurveAt<V, D, S> for Chain<A, B, E>
where
    A: CurveAt<V, D, S>,
    B: CurveAt<V, D, S>,
{
    /// The pieces' lengths added.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        sum_integral(self.a.length(), self.b.length())
    }

    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let na = splat_index::<V, E>(self.na);
        let on_a = i.cmp_le(na);
        let mut bp = V::ZERO;
        if on_a.any() {
            bp = self.a.breakpoint(i.min(na));
        }
        if !on_a.all() {
            let ib = (i - na).max(V::ZERO);
            bp = on_a.select(bp, self.b.breakpoint(ib) + self.shift.into_vector());
        }
        bp
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let on_b = x.cmp_ge(self.join.into_vector());
        let ja = if on_b.all() { Jet::zero() } else { self.a.jet::<C>(x) };
        if on_b.none() {
            return ja;
        }
        let jb = self.b.jet::<C>(x - self.shift.into_vector());
        select_jet(on_b, &jb, ja)
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        let on_b = x.cmp_ge(self.join.into_vector());
        let pa = if on_b.all() { Point::ZERO } else { self.a.eval(x) };
        if on_b.none() {
            return pa;
        }
        select_point(on_b, self.b.eval(x - self.shift.into_vector()), pa)
    }
}

/// `N` curves of one type laid end to end, the `N`-ary [`Chain`]: piece `p`
/// starts where piece `p - 1` ends, its domain shifted to match.
///
/// Breakpoints are every piece's in order, each join counted once
/// (`segments()` is the sum). A lane evaluates only its own piece's jet.
/// Pieces with no lane are skipped, so the cost is one jet per distinct
/// piece among the lanes plus `N` compares. A lane exactly at a join takes
/// the later piece, lanes past either end extrapolate the end pieces, and NaN
/// lanes go to piece 0. Shifts are rounded once at construction, and the
/// pieces are not made to meet (see [`Chain`]).
#[derive(Clone, Copy, Debug)]
pub struct ChainN<K, E, const N: usize> {
    pieces: [K; N],
    /// Chain parameter where piece `p` starts (`starts[0]` unused).
    starts: [E; N],
    /// Piece parameter = chain parameter - `shifts[p]`.
    shifts: [E; N],
    /// First chain breakpoint index of piece `p`.
    offsets: [usize; N],
    segments: usize,
}

impl<K, E: FloatElement, const N: usize> ChainN<K, E, N> {
    /// Reads every domain through its breakpoints. Piece 0 keeps its own
    /// parameter. Breakpoints are evaluated in `V`.
    #[inline(always)]
    pub fn new<V: CurveVector<Element = E>, const D: usize>(pieces: [K; N]) -> Self
    where
        K: CurveAt<V, D, E>,
    {
        const { assert!(N >= 1, "ChainN needs at least one piece") };
        let zero = E::from_int(0);
        let (mut starts, mut shifts, mut offsets) = ([zero; N], [zero; N], [0; N]);
        let mut segments = pieces[0].segments();
        let mut end = breakpoint_at::<V, K, D>(&pieces[0], segments);
        let mut p = 1;
        while p < N {
            let n = pieces[p].segments();
            starts[p] = end;
            let (lo, hi) = breakpoint_pair::<V, K, D>(&pieces[p], 0, n);
            shifts[p] = end - lo;
            offsets[p] = segments;
            end = hi + shifts[p];
            segments += n;
            p += 1;
        }
        Self {
            pieces,
            starts,
            shifts,
            offsets,
            segments,
        }
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn pieces(&self) -> &[K; N] {
        &self.pieces
    }

    /// Lanes of `x` on piece `p`.
    #[inline(always)]
    #[thermite::no_panic]
    fn lanes<V: RealMath>(&self, x: V, p: usize) -> V::Mask
    where
        E: IntoVector<V>,
    {
        let after_next = if p + 1 < N {
            x.cmp_ge(self.starts[p + 1].into_vector())
        } else {
            <V::Mask as GenericMask>::FALSY
        };
        if p == 0 {
            !after_next
        } else {
            x.cmp_ge(self.starts[p].into_vector()) & !after_next
        }
    }
}

#[thermite::no_panic_all]
impl<E, S, K, const D: usize, const N: usize> Curve<D, S> for ChainN<K, E, N> {
    #[inline(always)]
    fn segments(&self) -> usize {
        self.segments
    }
}

impl<E: FloatElement + IntoVector<V>, V: RealMath, S, K, const D: usize, const N: usize> CurveAt<V, D, S>
    for ChainN<K, E, N>
where
    K: CurveAt<V, D, S>,
{
    /// The pieces' lengths added.
    #[inline(always)]
    fn length(&self) -> Integral<V, V::Mask>
    where
        V: CurveVector,
        S: IntoVector<V>,
        Self: Sized,
    {
        let mut total = self.pieces[0].length();
        let mut p = 1;
        while p < N {
            total = sum_integral(total, self.pieces[p].length());
            p += 1;
        }
        total
    }

    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        let n0 = splat_index::<V, E>(self.pieces[0].segments());
        let mut bp = self.pieces[0].breakpoint(i.min(n0).max(V::ZERO));
        let mut p = 1;
        while p < N {
            let off = splat_index::<V, E>(self.offsets[p]);
            let m = i.cmp_gt(off);
            if m.any() {
                let n = splat_index::<V, E>(self.pieces[p].segments());
                let local = (i - off).min(n);
                bp = m.select(self.pieces[p].breakpoint(local) + self.shifts[p].into_vector(), bp);
            }
            p += 1;
        }
        bp
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        let mut out = Jet::zero();
        let mut p = 0;
        while p < N {
            let m = self.lanes(x, p);
            if m.any() {
                let j = self.pieces[p].jet::<C>(x - self.shifts[p].into_vector());
                out = select_jet(m, &j, out);
            }
            p += 1;
        }
        out
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        let mut out = Point::ZERO;
        let mut p = 0;
        while p < N {
            let m = self.lanes(x, p);
            if m.any() {
                out = select_point(m, self.pieces[p].eval(x - self.shifts[p].into_vector()), out);
            }
            p += 1;
        }
        out
    }
}

impl<E: FloatElement, S, A, B, const D: usize> AnalyticCurve<E, D, S> for Chain<A, B, E>
where
    E: FloatElement,
    A: AnalyticCurve<E, D, S>,
    B: AnalyticCurve<E, D, S>,
{
    /// Both pieces, selected per lane on the value of `x`.
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let on_b = x.cmp_ge(promote_value::<T>(self.join));
        let (mut pa, pb) = (self.a.position(x), self.b.position(x - promote_value::<T>(self.shift)));
        for_each_coord!(D, d => {
            pa[d] = on_b.select(pb[d], pa[d]);
        });
        pa
    }
}

impl<E: FloatElement, S, K, const D: usize, const N: usize> AnalyticCurve<E, D, S> for ChainN<K, E, N>
where
    E: FloatElement,
    K: AnalyticCurve<E, D, S>,
{
    /// Every piece, selected per lane on the value of `x`.
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let mut out = self.pieces[0].position(x);
        let mut p = 1;
        while p < N {
            let m = x.cmp_ge(promote_value::<T>(self.starts[p]));
            let q = self.pieces[p].position(x - promote_value::<T>(self.shifts[p]));
            for_each_coord!(D, d => {
                out[d] = m.select(q[d], out[d]);
            });
            p += 1;
        }
        out
    }
}
