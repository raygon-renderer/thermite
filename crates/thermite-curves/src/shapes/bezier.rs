//! Polynomial Bezier curves of any degree.

use core::mem::MaybeUninit;

use thermite::math::{PolyCoeffs, PrimalProjection};
use thermite::prelude::*;
use thermite_jet::JetMathVector;

use thermite::into_vector::promote_value;
use crate::{AnalyticCurve, Curve, CurveAt, CurveNumber, CurveVector, Jet, Point};

/// Largest point count evaluated in the centered power basis. More points use
/// the de Casteljau triangle.
///
/// Measured against exact rational evaluation (random control points in
/// `[-1, 1]`, f64, worst over the parameter grid), in units of
/// `eps * binom(n, k)` for coefficient `k` of degree `n`:
///
/// | degree | power, `k` = 0 / 1 / 2 | de Casteljau, `k` = 0 / 1 / 2 |
/// |---|---|---|
/// | 3 | 0.6 / 1.0 / 1.1 | 0.6 / 1.9 / 1.8 |
/// | 7 | 2.0 / 1.6 / 2.8 | 0.9 / 1.4 / 3.1 |
/// | 10 | 2.5 / 4.2 / 4.6 | 1.2 / 1.6 / 1.8 |
/// | 11 | 7.0 / 6.5 / 5.8 | 1.4 / 1.5 / 1.5 |
/// | 16 | 19 / 23 / 14 | 1.3 / 1.3 / 2.6 |
///
/// Orders 3 and up are within a factor of two between the two at every
/// degree measured. The power form needs its table rounded once from the exact
/// coefficients (built here in double-word arithmetic). Rounding it in plain
/// arithmetic costs another factor of 5 to 50 from degree 6 on.
pub const BEZIER_POWER_MAX_POINTS: usize = 11;

/// A Bezier curve with `N` control points (degree `N - 1`, `N >= 1`) in `D`
/// dimensions, over `x` in `[0, 1]`:
///
/// ```math
/// r(x) = \sum_{i=0}^{n} P_i \binom{n}{i} x^i (1 - x)^{n - i}, \quad n = N - 1
/// ```
///
/// `S` is the parameter storage: `E` for one curve on every lane
/// ([`new`](Bezier::new), [`batch`](Bezier::batch) for many), or a vector for a
/// different curve per lane ([`new_v`](Bezier::new_v)). Constructors build the
/// tables in a caller-chosen vector type `V`. `jet` gives every order exactly
/// (coefficients past the degree are zero).
///
/// Representation, chosen by measured accuracy (see
/// [`BEZIER_POWER_MAX_POINTS`]):
///
/// - `N <= 11`: the Taylor expansion about `$x = 1/2$`, stored as one table row
///   per order, `$c_k(x) = \sum_{j \ge k} \binom{j}{k} b_j (x - 1/2)^{j - k}$`
///   with `$b_j = r^{(j)}(1/2) / j!$` rounded once from the exact value.
///   Order `k` costs `N - 1 - k` FMAs per coordinate.
/// - `N > 11`: the de Casteljau triangle at `x`. Coefficient `k` is
///   `$\binom{n}{k} \Delta^k$` of the `k + 1` points left after `n - k` steps.
///   Costs about `N^2 / 2` lerps per coordinate for any order.
///
/// The power table takes `N * N * D` scalars and is kept (unused) on the
/// de Casteljau path too.
#[derive(Debug, Clone, Copy)]
pub struct Bezier<S, const D: usize, const N: usize> {
    pub(crate) points: [[S; D]; N],
    /// Row `n` of Pascal's triangle, for the de Casteljau path.
    pub(crate) binom: [S; N],
    /// `taylor[d][k][i]` = `binom(i + k, k) b_{i + k}` for `i < N - k`, else 0.
    pub(crate) taylor: [[[S; N]; N]; D],
}

#[thermite::no_panic_all]
impl<S: Copy + Default, const D: usize, const N: usize> Default for Bezier<S, D, N> {
    /// Every control point zero: the constant curve at the origin, whose
    /// tables are all zero. A placeholder for [`batch`](Bezier::batch) output.
    fn default() -> Self {
        let z = S::default();
        Self {
            points: [[z; D]; N],
            binom: [z; N],
            taylor: [[[z; N]; N]; D],
        }
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, const D: usize, const N: usize> Bezier<E, D, N> {
    /// From the control points `P_0 .. P_{N-1}` (scalar parameters). The
    /// tables are built in `V`, its lanes across the coordinates.
    #[inline(always)]
    pub fn new<V: CurveVector<Element = E>>(points: [[E; D]; N]) -> Self {
        let mut out = MaybeUninit::uninit();
        Self::new_in::<V>(points, &mut out);
        // SAFETY: `new_in` initialized `out`.
        unsafe { out.assume_init() }
    }

    /// [`new`](Self::new), built directly in `out`.
    #[inline(always)]
    pub fn new_in<V: CurveVector<Element = E>>(points: [[E; D]; N], out: &mut MaybeUninit<Self>) -> &mut Self {
        let p = out.as_mut_ptr();
        // SAFETY: raw writes to fields of `*p` initialize every field before
        // the only reference to it (`taylor`, after its write) is made.
        unsafe {
            (&raw mut (*p).points).write(points);
            (&raw mut (*p).binom).write(pascal_row::<E, N>());
            (&raw mut (*p).taylor).write([[[E::ZERO; N]; N]; D]);
            if const { N <= BEZIER_POWER_MAX_POINTS } {
                scalar_tables::<V, D, N, false>(&points, &[E::ONE; N], &mut (*p).taylor);
            }
            out.assume_init_mut()
        }
    }

    /// One scalar-parameter curve per entry of `points`, into `out`, built
    /// `V::LANES` curves at a time (lanes are curves, as in
    /// [`new_v`](Bezier::new_v)). Each curve equals [`new`](Self::new)'s.
    ///
    /// # Panics
    ///
    /// If `points` and `out` differ in length.
    #[inline(always)]
    #[may_panic]
    pub fn batch<V: CurveVector<Element = E>>(points: &[[[E; D]; N]], out: &mut [Self]) {
        assert_eq!(points.len(), out.len(), "one output per curve");
        let binom = pascal_row::<E, N>();
        for (o, p) in out.iter_mut().zip(points) {
            o.points = *p;
            o.binom = binom;
        }
        if const { N <= BEZIER_POWER_MAX_POINTS } {
            bezier_batch::<V, D, N>(points, out);
        }
    }
}

#[thermite::no_panic_all]
impl<V: CurveVector, const D: usize, const N: usize> Bezier<V, D, N> {
    /// From control points that differ per lane (per-lane parameters): lane
    /// `l` is the curve through lane `l` of every point. Built in `V`.
    #[inline(always)]
    pub fn new_v(points: [[V; D]; N]) -> Self {
        let mut out = MaybeUninit::uninit();
        Self::new_in_v(points, &mut out);
        // SAFETY: `new_in_v` initialized `out`.
        unsafe { out.assume_init() }
    }

    /// [`new_v`](Self::new_v), built directly in `out` (the tables are
    /// written in place, never moved).
    #[inline(always)]
    pub fn new_in_v(points: [[V; D]; N], out: &mut MaybeUninit<Self>) -> &mut Self {
        let p = out.as_mut_ptr();
        // SAFETY: raw writes and `vector_tables` initialize every field of
        // `*p`, and nothing reads it before.
        unsafe {
            (&raw mut (*p).binom).write(splat_row(pascal_row::<V::Element, N>()));
            vector_tables::<V, D, N, false>(&points, &[V::ONE; N], &mut *(&raw mut (*p).taylor).cast());
            (&raw mut (*p).points).write(points);
            out.assume_init_mut()
        }
    }
}

/// Every coordinate's power table of per-lane control values (the exact
/// products `points[i][d] * weights[i]` as double words when `PRODUCT`) into
/// `taylor`, every entry written.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn vector_tables<V: CurveVector, const D: usize, const N: usize, const PRODUCT: bool>(
    points: &[[V; D]; N],
    weights: &[V; N],
    taylor: &mut MaybeUninit<[[[V; N]; N]; D]>,
) {
    let taylor = taylor.as_mut_ptr();
    let mut d = 0;
    while d < D {
        // SAFETY: `d < D` indexes inside `*taylor`. A raw place, so no reference
        // to uninitialized data beyond the `MaybeUninit` view.
        let table = unsafe { &mut *(&raw mut (*taylor)[d]).cast::<MaybeUninit<[[V; N]; N]>>() };
        if const { N <= BEZIER_POWER_MAX_POINTS } {
            let mut dd = [(V::ZERO, V::ZERO); N];
            let mut i = 0;
            while i < N {
                dd[i] = if PRODUCT {
                    two_prod(points[i][d], weights[i])
                } else {
                    (points[i][d], V::ZERO)
                };
                i += 1;
            }
            power_table::<V, N>(&mut dd, table);
        } else {
            table.write([[V::ZERO; N]; N]);
        }
        d += 1;
    }
}

/// [`power_table`] into a local table.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn local_table<W: CurveVector, const N: usize>(dd: &mut [(W, W); N]) -> [[W; N]; N] {
    let mut t = MaybeUninit::uninit();
    power_table::<W, N>(dd, &mut t);
    // SAFETY: `power_table` writes every entry.
    unsafe { t.assume_init() }
}

#[thermite::no_panic_all]
impl<S, const D: usize, const N: usize> Bezier<S, D, N> {
    /// The control points as given (for a rational curve's numerator, the
    /// weighted points, each rounded).
    #[inline(always)]
    pub fn points(&self) -> &[[S; D]; N] {
        &self.points
    }
}

/// `V` with lane `l` set from `f(l)` for `l < count`, the other lanes `f(0)`
/// (a padded tail stays finite and is never read back).
#[inline(always)]
pub(crate) fn stage<V: CurveVector>(count: usize, f: impl Fn(usize) -> V::Element) -> V {
    let mut v = V::splat(f(0));
    let mut l = 1;
    while l < V::LANES {
        if l < count {
            v = v.insertv(l, f(l));
        }
        l += 1;
    }
    v
}

/// The power tables of `C` scalar columns, the column-`c` control values the
/// exact products `a[i][c] * m[i]` as double words when `PRODUCT` (otherwise `a`
/// itself). Lanes are columns, `V::LANES` per builder pass.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub(crate) fn scalar_tables<V: CurveVector, const C: usize, const N: usize, const PRODUCT: bool>(
    a: &[[V::Element; C]; N],
    m: &[V::Element; N],
    taylor: &mut [[[V::Element; N]; N]; C],
) {
    let mut c0 = 0;
    while c0 < C {
        let count = (C - c0).min(V::LANES);
        let mut dd = [(V::ZERO, V::ZERO); N];
        let mut i = 0;
        while i < N {
            let ai: V = stage(
                count,
                #[inline(always)]
                |l| a[i][c0 + l],
            );
            dd[i] = if PRODUCT {
                two_prod(ai, V::splat(m[i]))
            } else {
                (ai, V::ZERO)
            };
            i += 1;
        }
        let t = local_table::<V, N>(&mut dd);
        let mut k = 0;
        while k < N {
            let mut i = 0;
            while i < N - k {
                let s = t[k][i];
                // Columns `c0 .. c0 + count`, walked rather than indexed: `c0 + l < C`
                // did not fold when `C` is not a multiple of the lane count.
                let cols = taylor.get_mut(c0..).unwrap_or_default();
                for (l, col) in cols.iter_mut().take(count).enumerate() {
                    col[k][i] = s.extractv(l);
                }
                i += 1;
            }
            k += 1;
        }
        c0 += V::LANES;
    }
}

/// [`Bezier::batch`]'s tables: `V::LANES` curves per pass, one builder pass per
/// coordinate, the ragged tail padded.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn bezier_batch<V: CurveVector, const D: usize, const N: usize>(
    points: &[[[V::Element; D]; N]],
    out: &mut [Bezier<V::Element, D, N>],
) {
    // Chunks keep every lane index below its own chunk's length.
    for (pts, out) in points.chunks(V::LANES).zip(out.chunks_mut(V::LANES)) {
        // SAFETY: `chunks` never yields an empty chunk (`stage` reads lane 0).
        unsafe { core::hint::assert_unchecked(!pts.is_empty()) };
        let mut d = 0;
        while d < D {
            let mut dd = [(V::ZERO, V::ZERO); N];
            let mut i = 0;
            while i < N {
                dd[i].0 = stage(
                    pts.len(),
                    #[inline(always)]
                    |l| pts[l][i][d],
                );
                i += 1;
            }
            let t = local_table::<V, N>(&mut dd);
            let mut l = 0;
            while l < V::LANES {
                if l < out.len() {
                    copy_lane(&t, &mut out[l].taylor[d], l);
                }
                l += 1;
            }
            d += 1;
        }
    }
}

/// Lane `l` of the vector table `t` into the scalar table `out`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn copy_lane<V: CurveVector, const N: usize>(t: &[[V; N]; N], out: &mut [[V::Element; N]; N], l: usize) {
    let mut k = 0;
    while k < N {
        let mut i = 0;
        while i < N - k {
            out[k][i] = t[k][i].extractv(l);
            i += 1;
        }
        k += 1;
    }
}

/// Point counts up to which [`power_table`] is fully unrolled. Past it the
/// straight-line code outgrows the instruction cache.
const POWER_UNROLL_MAX_POINTS: usize = 6;

/// `for i in 0..n { body }` in a builder over `N` points. Up to
/// [`POWER_UNROLL_MAX_POINTS`] points the iterations are stamped with literal
/// indices, so the loops inside get constant trip counts and unroll fully.
/// Past it, a plain loop.
macro_rules! for_points {
    (<$N:ident> $i:ident < $n:expr => $body:block) => {
        if const { $N <= POWER_UNROLL_MAX_POINTS } {
            for_points!(@emit $i, $n, $body, 0 1 2 3 4 5)
        } else {
            let mut $i: usize = 0;
            while $i < $n {
                $body
                $i += 1;
            }
        }
    };
    (@emit $i:ident, $n:expr, $body:block, $($lit:literal)*) => {
        {
            $({
                let $i: usize = $lit;
                if $i < $n $body
            })*
        }
    };
}

/// The power-basis table (see [`Bezier`]) of one coordinate per lane, every
/// entry written into `out`, from its control values as unevaluated sums
/// `hi + lo` in `dd` (used as scratch).
#[thermite::dispatch(W, outline)]
#[thermite::no_panic]
pub(crate) fn power_table<W: CurveVector, const N: usize>(dd: &mut [(W, W); N], out: &mut MaybeUninit<[[W; N]; N]>) {
    const { assert!(N >= 1, "a Bezier curve needs at least one control point") };
    let (zero, one) = (W::Element::from_int(0), W::Element::from_int(1));
    // pascal[k][j] = binom(j, k): column k + 1 of Pascal's triangle from column k.
    let mut pascal = [[zero; N]; N];
    pascal[0] = [one; N];
    for_points!(<N> k < N - 1 => {
        let mut j = k + 1;
        pascal[k + 1][j] = one;
        while j + 1 < N {
            pascal[k + 1][j + 1] = pascal[k + 1][j] + pascal[k][j];
            j += 1;
        }
    });
    let mut binom = [zero; N];
    let mut j = 0;
    while j < N {
        binom[j] = pascal[j][N - 1];
        j += 1;
    }
    // `b_j` is now `dd[N - 1 - j]`.
    centered_coefficients::<W, N>(dd, &binom);
    let out = out.as_mut_ptr();
    for_points!(<N> k < N => {
        let mut i = 0;
        while i < N {
            let c = if i + k < N {
                dw_mul(dd[N - 1 - (i + k)], W::splat(pascal[k][i + k])).0
            } else {
                W::ZERO
            };
            // SAFETY: `k, i < N` index inside `*out`. A raw write, so the
            // uninitialized entry is never read or dropped.
            unsafe { (&raw mut (*out)[k][i]).write(c) };
            i += 1;
        }
    });
}

/// Coefficients in parameter storage, converted into the evaluated vector one at a
/// time: scalar storage reads its table directly (one broadcast per
/// coefficient, as an element slice does), vector storage passes through.
#[derive(Clone, Copy)]
struct Stored<'a, S>(&'a [S]);

#[thermite::no_panic_all]
impl<S: IntoVector<V>, V: FloatVector> PolyCoeffs<V> for Stored<'_, S> {
    const LEN: usize = 0;

    #[inline(always)]
    fn coeff_count(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    unsafe fn coeff_unchecked(self, i: usize) -> V {
        unsafe { *self.0.get_unchecked(i) }.into_vector()
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize, const N: usize> Bezier<S, D, N> {
    /// Row `k` of coordinate `d`'s power table at `$u = x - 1/2$`.
    #[inline(always)]
    fn power_row<V: CurveVector>(&self, u: V, d: usize, k: usize) -> V
    where
        S: IntoVector<V>,
    {
        // `d < D`, `k < N` at every call: the empty fallback is never taken.
        let row = match self.taylor.get(d).and_then(|t| t.get(k)) {
            Some(r) => r.get(..N - k).unwrap_or(&[]),
            None => &[],
        };
        u.poly(Stored(row))
    }

    /// Normalized coefficients `k < C` at `x`, coordinate by coordinate.
    #[inline(always)]
    fn jet_impl<V: CurveVector, const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        S: IntoVector<V>,
    {
        let mut out = Jet::zero();
        if const { N <= BEZIER_POWER_MAX_POINTS } {
            let u = x - V::HALF;
            for_each_coord!(D, d => {
                let mut k = 0;
                while k < C && k < N {
                    out.coords[d].c[k] = self.power_row(u, d, k);
                    k += 1;
                }
            });
        } else {
            for_each_coord!(D, d => {
                let mut q = [V::ZERO; N];
                let mut i = 0;
                while i < N {
                    q[i] = self.points[i][d].into_vector();
                    i += 1;
                }
                // `l` points remain. When `l - 1 < C` take coefficient `l - 1`.
                let mut l = N;
                loop {
                    if l <= C {
                        let k = l - 1;
                        let mut t = [V::ZERO; C];
                        for (ti, qi) in t.iter_mut().zip(q.iter()).take(l) {
                            *ti = *qi;
                        }
                        let mut r = 0;
                        while r < k {
                            // Pairwise by slice pattern: an index loop kept a bounds
                            // check after vectorization.
                            let mut s = t.get_mut(..=k - r).unwrap_or_default();
                            while let [a, rest @ ..] = core::mem::take(&mut s)
                                && let [b, ..] = rest
                            {
                                *a = *b - *a;
                                s = rest;
                            }
                            r += 1;
                        }
                        // `1 <= l <= min(C, N)`: every lookup below succeeds.
                        if let (Some(o), Some(&t0)) = (out.coords[d].c.get_mut(k), t.first()) {
                            *o = match self.binom.get(k) {
                                Some(bk) if k != 0 => t0 * bk.into_vector(),
                                _ => t0,
                            };
                        }
                    }
                    if l <= 1 {
                        break;
                    }
                    let mut s = q.get_mut(..l).unwrap_or_default();
                    while let [a, rest @ ..] = core::mem::take(&mut s)
                        && let [b, ..] = rest
                    {
                        *a = x.mix(*a, *b);
                        s = rest;
                    }
                    l -= 1;
                }
            });
        }
        out
    }
}

#[thermite::no_panic_all]
impl<S: Copy, const D: usize, const N: usize> Curve<D, S> for Bezier<S, D, N> {
    #[inline(always)]
    fn segments(&self) -> usize {
        1
    }
}

#[thermite::no_panic_all]
impl<V: CurveVector, S: Copy + IntoVector<V>, const D: usize, const N: usize> CurveAt<V, D, S> for Bezier<S, D, N> {
    #[inline(always)]
    fn breakpoint(&self, i: V) -> V {
        i
    }

    #[inline(always)]
    fn eval(&self, x: V) -> Point<V, D> {
        self.jet_impl::<V, 1>(x).position()
    }

    #[inline(always)]
    fn jet<const C: usize>(&self, x: V) -> Jet<V, D, C>
    where
        V: PrimalProjection<Primal = V> + JetMathVector,
        S: IntoVector<V>,
    {
        self.jet_impl::<V, C>(x)
    }
}

/// Every entry of `row` broadcast.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn splat_row<V: CurveVector, const N: usize>(row: [V::Element; N]) -> [V; N] {
    let mut out = [V::ZERO; N];
    let mut i = 0;
    while i < N {
        out[i] = V::splat(row[i]);
        i += 1;
    }
    out
}

/// `[w_i]` per entry: the weights as one-dimensional points.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn as_points<S: Copy, const N: usize>(w: &[S; N]) -> [[S; 1]; N] {
    let mut out = [[w[0]]; N];
    let mut i = 1;
    while i < N {
        out[i] = [w[i]];
        i += 1;
    }
    out
}

/// Row `N - 1` of Pascal's triangle, by additions (exact while representable).
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn pascal_row<E: FloatElement, const N: usize>() -> [E; N] {
    let mut row = [E::ZERO; N];
    row[0] = E::ONE;
    for n in 1..N {
        let mut j = n;
        while j > 0 {
            row[j] = row[j] + row[j - 1];
            j -= 1;
        }
    }
    row
}

/// `$b_j = r^{(j)}(1/2) / j!$`: `$\binom{n}{j}$` times `$\Delta^j P$` averaged `n - j` times
/// at 1/2, in double-word arithmetic (the halvings are exact). In place: `w`
/// holds the control values and ends with `b_j` at `w[N - 1 - j]` (step `j`
/// leaves only `w[..N - 1 - j]` live for later steps).
#[inline(always)]
#[thermite::no_panic]
fn centered_coefficients<V: FloatVector, const N: usize>(w: &mut [(V, V); N], binom: &[V::Element; N]) {
    let half: V = thermite::const_splat!(ratio <V::Element>: 1 / 2);
    let mut t = [(V::ZERO, V::ZERO); N];
    for_points!(<N> j < N => {
        let top = N - 1 - j;
        // Level `l = top - m`, from `top` down to 1. The first reads `w`.
        for_points!(<N> m < top => {
            let l = top - m;
            let mut i = 0;
            while i < l {
                let s = if m == 0 { dw_add(w[i], w[i + 1]) } else { dw_add(t[i], t[i + 1]) };
                t[i] = (s.0 * half, s.1 * half);
                i += 1;
            }
        });
        let bj = dw_mul(if top == 0 { w[0] } else { t[0] }, V::splat(binom[j]));
        let mut i = 0;
        while i < top {
            w[i] = dw_add(w[i + 1], (-w[i].0, -w[i].1));
            i += 1;
        }
        w[top] = bj;
    });
}

// Double-word helpers on the core error-free transforms. A vector type without
// bit access has none, so it keeps plain arithmetic and a zero low word.

/// Accurate double-word sum.
#[inline(always)]
#[thermite::no_panic]
fn dw_add<V: FloatVector>(a: (V, V), b: (V, V)) -> (V, V) {
    let words = thermite::with_bits!([a.0, a.1, b.0, b.1]: [V; 4] as fn(v: [W; _]) -> [V; 2] {
        let [ah, al, bh, bl] = v;
        let (s, e) = ah.two_sum(bh);
        let (t, f) = al.two_sum(bl);
        let (s, e) = s.fast_two_sum(e + t);
        let (s, e) = s.fast_two_sum(e + f);
        [W::cast_into(s), W::cast_into(e)]
    });
    match words {
        Some([s, e]) => (s, e),
        None => ((a.0 + a.1) + (b.0 + b.1), V::ZERO),
    }
}

/// Double-word times a single word.
#[inline(always)]
#[thermite::no_panic]
fn dw_mul<V: FloatVector>(a: (V, V), b: V) -> (V, V) {
    let words = thermite::with_bits!([a.0, a.1, b]: [V; 3] as fn(v: [W; _]) -> [V; 2] {
        let [ah, al, b] = v;
        let (p, e) = ah.two_prod(b);
        let (s, e) = p.fast_two_sum(al.mul_add(b, e));
        [W::cast_into(s), W::cast_into(e)]
    });
    match words {
        Some([s, e]) => (s, e),
        None => ((a.0 + a.1) * b, V::ZERO),
    }
}

/// `a * b` exactly, as `hi + lo`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn two_prod<V: FloatVector>(a: V, b: V) -> (V, V) {
    let words = thermite::with_bits!([a, b]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
        let (p, e) = v[0].two_prod(v[1]);
        [W::cast_into(p), W::cast_into(e)]
    });
    match words {
        Some([p, e]) => (p, e),
        None => (a * b, V::ZERO),
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy, const D: usize, const N: usize> AnalyticCurve<E, D, S> for Bezier<S, D, N> {
    /// The de Casteljau triangle on the control points.
    #[inline(always)]
    fn position<T: CurveNumber<E>>(&self, x: T) -> [T; D]
    where
        S: IntoVector<T::Primal>,
    {
        let mut p = [T::ZERO; D];
        for_each_coord!(D, d => {
            p[d] = de_casteljau::<E, S, T, D, N>(x, &self.points, d, None);
        });
        p
    }
}

/// Coordinate `d` of the Bezier curve with control points `points` (each
/// times `weights[i]` when given) at `x`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn de_casteljau<E: FloatElement, S, T: CurveNumber<E>, const D: usize, const N: usize>(
    x: T,
    points: &[[S; D]; N],
    d: usize,
    weights: Option<&[S; N]>,
) -> T
where
    S: Copy + IntoVector<T::Primal>,
{
    let mut q = [T::ZERO; N];
    // Every caller passes `d < D`.
    if d >= D {
        return T::ZERO;
    }
    let mut i = 0;
    while i < N {
        q[i] = match weights {
            Some(w) => promote_value::<T>(points[i][d]) * promote_value::<T>(w[i]),
            None => promote_value::<T>(points[i][d]),
        };
        i += 1;
    }
    let mut l = N;
    while l > 1 {
        if let Some(s) = q.get_mut(..l) {
            let mut i = 0;
            while i + 1 < s.len() {
                s[i] = x.mix(s[i], s[i + 1]);
                i += 1;
            }
        }
        l -= 1;
    }
    match q.first() {
        Some(&q0) => q0,
        None => T::ZERO,
    }
}
