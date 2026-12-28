//! Rotation-minimizing frames along 3D curves.

use thermite::prelude::*;

use thermite_geometry::soa::prim::vector::VectorOps as _;

use crate::{Point, Vector};
use crate::util::{index_splat, load_window, shift_up, store_lanes};
use crate::{CurveAt, CurveVector, ParamMap};

// 3D curve algorithms built on `Curve`. Each writes one frame sequence for
// every lane, so the curve takes scalar parameters
// (`Curve<E, 3>`). Called as `rotation_minimizing::<V, _>(&curve, ..)`.

/// Rotation-minimizing frames along a 3D curve: for each sample parameter
/// `xs[i]` (in order along the curve), the unit "up" vector `r_i`,
/// perpendicular to the tangent and turning as little as possible from one
/// sample to the next. Unlike the Frenet normal it never flips and is
/// defined on straight pieces. The third axis is `T x r`.
///
/// `up` seeds the first frame: it is projected off the first tangent and
/// normalized.
///
/// Double reflection (Wang, Juttler, Zheng, Liu, _Computation of rotation
/// minimizing frames_, ACM TOG 2008). Each step `r_{i+1} = M_i r_i` is a
/// product of two reflections that depends only on the curve, never on
/// `r`, so the steps are computed in parallel (lanes are steps) and
/// chained with a log-depth prefix product of the `3 x 3` matrices within
/// each vector. Each vector's last frame is re-orthonormalized before it
/// seeds the next, so rounding does not drift across vectors.
///
/// Accuracy follows the sample spacing: the method is fourth order, so
/// sample densely enough to resolve the curve's turning.
///
/// # Panics
///
/// If `xs` is empty, an output's length differs from `xs`, or `up` is
/// parallel to the first tangent.
#[inline(always)]
pub fn rotation_minimizing<V: CurveVector<Element = E>, E: FloatElement>(
    curve: &impl CurveAt<V, 3, V::Element>,
    xs: &[E],
    up: [E; 3],
    out: [&mut [E]; 3],
) {
    assert!(!xs.is_empty(), "at least one sample");
    assert!(out.iter().all(|o| o.len() == xs.len()), "one frame per sample");
    rmf_impl::<V, _, &[E], false, false>(curve, &xs, up, out, Default::default());
}

/// Complete moving frames at each sample parameter `xs[i]`: position, unit
/// forward (the tangent), up (rotation-minimizing, as
/// [`rotation_minimizing`](crate::rotation_minimizing)) and side
/// (`forward x up`), in one pass. `(forward, up, side)` is right-handed and
/// orthonormal.
///
/// # Panics
///
/// As [`rotation_minimizing`](crate::rotation_minimizing), for every output
/// slice.
#[inline(always)]
pub fn frames<V: CurveVector<Element = E>, E: FloatElement>(
    curve: &impl CurveAt<V, 3, V::Element>,
    xs: &[E],
    up: [E; 3],
    out: Frames<'_, E>,
) {
    assert!(!xs.is_empty(), "at least one sample");
    assert!(out.all_len(xs.len()), "one frame per sample");
    let (up_out, extra) = out.split();
    rmf_impl::<V, _, &[E], true, false>(curve, &xs, up, up_out, extra);
}

/// [`frames`](crate::frames) at distances along the curve instead of
/// parameters, for constant-speed motion: `inverse` is the map built by
/// [`arc_length`](crate::arc_length), and each `distances[i]` is
/// turned into a parameter inside the same pass.
///
/// # Panics
///
/// As [`frames`](crate::frames), with `distances` in place of `xs`.
#[inline(always)]
pub fn frames_by_length<V: CurveVector<Element = E>, E: FloatElement, M: ParamMap<E>>(
    curve: &impl CurveAt<V, 3, V::Element>,
    inverse: &M,
    distances: &[E],
    up: [E; 3],
    out: Frames<'_, E>,
) {
    assert!(!distances.is_empty(), "at least one sample");
    assert!(out.all_len(distances.len()), "one frame per sample");
    let (up_out, extra) = out.split();
    let src = ByLength { inverse, distances };
    rmf_impl::<V, _, ByLength<'_, M, E>, true, false>(curve, &src, up, up_out, extra);
}

/// [`rotation_minimizing`](crate::rotation_minimizing) on a closed curve:
/// the samples go once around the loop, and the frames meet up again.
///
/// A rotation-minimizing frame carried once around a loop comes back
/// rotated about the tangent. Following Wang et al. (2008, sec. 6.3), that
/// closing angle is spread over the loop linearly in arc length (measured
/// along the sample polyline, closing chord included), which keeps the
/// total squared twist rate smallest. The closing angle is taken in
/// `$(-\pi, \pi]$`, plus `extra_turns` whole turns, right-handed about forward.
///
/// The curve must be closed and smooth through its seam, since the step from
/// the last sample back to the first is part of the loop. A last sample
/// repeating the first is allowed.
///
/// # Panics
///
/// As [`rotation_minimizing`](crate::rotation_minimizing).
#[inline(always)]
pub fn rotation_minimizing_closed<V: CurveVector<Element = E>, E: FloatElement>(
    curve: &impl CurveAt<V, 3, V::Element>,
    xs: &[E],
    up: [E; 3],
    extra_turns: i32,
    mut out: [&mut [E]; 3],
) {
    assert!(!xs.is_empty(), "at least one sample");
    assert!(out.iter().all(|o| o.len() == xs.len()), "one frame per sample");
    let loop_ = rmf_impl::<V, _, &[E], false, true>(curve, &xs, up, reborrow3(&mut out), Default::default());
    close_impl::<V, _, &[E], false>(curve, &xs, loop_, extra_turns, out, Default::default());
}

/// [`frames`](crate::frames) on a closed curve, closed up as
/// [`rotation_minimizing_closed`](crate::rotation_minimizing_closed).
#[inline(always)]
pub fn frames_closed<V: CurveVector<Element = E>, E: FloatElement>(
    curve: &impl CurveAt<V, 3, V::Element>,
    xs: &[E],
    up: [E; 3],
    extra_turns: i32,
    out: Frames<'_, E>,
) {
    assert!(!xs.is_empty(), "at least one sample");
    assert!(out.all_len(xs.len()), "one frame per sample");
    let (mut up_out, mut extra) = out.split();
    let loop_ = rmf_impl::<V, _, &[E], true, true>(curve, &xs, up, reborrow3(&mut up_out), reborrow9(&mut extra));
    close_impl::<V, _, &[E], true>(curve, &xs, loop_, extra_turns, up_out, extra);
}

/// [`frames_by_length`](crate::frames_by_length) on a closed curve, closed
/// up as [`rotation_minimizing_closed`](crate::rotation_minimizing_closed).
#[inline(always)]
pub fn frames_by_length_closed<V: CurveVector<Element = E>, E: FloatElement, M: ParamMap<E>>(
    curve: &impl CurveAt<V, 3, V::Element>,
    inverse: &M,
    distances: &[E],
    up: [E; 3],
    extra_turns: i32,
    out: Frames<'_, E>,
) {
    assert!(!distances.is_empty(), "at least one sample");
    assert!(out.all_len(distances.len()), "one frame per sample");
    let (mut up_out, mut extra) = out.split();
    let src = ByLength { inverse, distances };
    let loop_ = rmf_impl::<V, _, ByLength<'_, M, E>, true, true>(
        curve,
        &src,
        up,
        reborrow3(&mut up_out),
        reborrow9(&mut extra),
    );
    close_impl::<V, _, ByLength<'_, M, E>, true>(curve, &src, loop_, extra_turns, up_out, extra);
}

#[thermite::no_panic]
fn reborrow3<'s, E>(a: &'s mut [&mut [E]; 3]) -> [&'s mut [E]; 3] {
    let [a0, a1, a2] = a;
    [a0, a1, a2]
}

#[thermite::no_panic]
fn reborrow9<'s, E>(a: &'s mut [&mut [E]; 9]) -> [&'s mut [E]; 9] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8] = a;
    [a0, a1, a2, a3, a4, a5, a6, a7, a8]
}

/// What the first pass hands the closing pass: the first frame, the last
/// frame carried back to the first sample, and the loop's polyline length.
#[derive(Clone, Copy)]
struct Loop<E> {
    r0: [E; 3],
    t0: [E; 3],
    r_end: [E; 3],
    length: E,
}

/// Output slices for [`frames`]: one slice per coordinate of each
/// vector, every slice as long as the sample list.
#[derive(Debug)]
pub struct Frames<'b, E> {
    pub position: [&'b mut [E]; 3],
    pub forward: [&'b mut [E]; 3],
    pub up: [&'b mut [E]; 3],
    pub side: [&'b mut [E]; 3],
}

#[thermite::no_panic_all]
impl<'b, E> Frames<'b, E> {
    fn all_len(&self, n: usize) -> bool {
        [&self.position, &self.forward, &self.up, &self.side]
            .iter()
            .all(|v| v.iter().all(|s| s.len() == n))
    }

    /// `(up, [position, forward, side])`, the kernel's argument order.
    fn split(self) -> ([&'b mut [E]; 3], [&'b mut [E]; 9]) {
        let [p0, p1, p2] = self.position;
        let [f0, f1, f2] = self.forward;
        let [s0, s1, s2] = self.side;
        (self.up, [p0, p1, p2, f0, f1, f2, s0, s1, s2])
    }
}

/// Where the frame kernel reads its sample parameters from.
trait SampleSource<E: FloatElement> {
    fn len(&self) -> usize;

    /// Parameters of samples `start .. start + LANES`. Lanes outside the
    /// sample list are unspecified.
    fn window<V: CurveVector<Element = E>>(&self, start: isize) -> V;
}

#[thermite::no_panic_all]
impl<E: FloatElement> SampleSource<E> for &[E] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[E]>::len(self)
    }

    #[inline(always)]
    fn window<V: CurveVector<Element = E>>(&self, start: isize) -> V {
        load_window::<V>(self, start)
    }
}

/// Samples given as distances, mapped to parameters by an arc-length inverse.
struct ByLength<'s, M, E> {
    inverse: &'s M,
    distances: &'s [E],
}

#[thermite::no_panic_all]
impl<E: FloatElement, M: ParamMap<E>> SampleSource<E> for ByLength<'_, M, E> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.distances.len()
    }

    #[inline(always)]
    #[may_panic]
    fn window<V: CurveVector<Element = E>>(&self, start: isize) -> V {
        self.inverse.map(load_window::<V>(self.distances, start))
    }
}

/// `A B` for `3 x 3` matrices held row-major, one matrix per lane.
#[inline(always)]
#[thermite::no_panic]
fn mat_mul<V: FloatVector>(a: &[V; 9], b: &[V; 9]) -> [V; 9] {
    let mut c = [V::ZERO; 9];
    for_each_coord!(@ [0, 1, 2], r => {
        for_each_coord!(@ [0, 1, 2], col => {
            c[3 * r + col] = a[3 * r + 2].mul_adde(b[6 + col], a[3 * r + 1].mul_adde(b[3 + col], a[3 * r] * b[col]));
        });
    });
    c
}

#[inline(always)]
#[thermite::no_panic]
fn splat3<V: FloatVector>(a: [V::Element; 3]) -> [V; 3] {
    [V::splat(a[0]), V::splat(a[1]), V::splat(a[2])]
}

/// Lane `count - 1` of `v` in every lane, `1 <= count <= LANES`: the last sample of a
/// vector that may be partly full.
#[inline(always)]
fn last_valid<V: CurveVector>(v: V, count: usize) -> V {
    if count == V::LANES {
        v.reverse().broadcast::<0>()
    } else {
        v.permutev(index_splat::<V>(count - 1))
    }
}

/// One double-reflection step: the frame vector `ra` at `(pa, ta)` carried
/// to the point `pb` with tangent `tb`.
#[inline(always)]
#[thermite::no_panic]
fn reflect_step<V: CurveVector>(
    pa: Point<V, 3>,
    ta: Vector<V, 3>,
    ra: Vector<V, 3>,
    pb: Point<V, 3>,
    tb: Vector<V, 3>,
) -> Vector<V, 3> {
    let v1 = pb - pa;
    let c1 = v1.dot(&v1);
    let a1 = c1.cmp_gt(V::ZERO).select(V::TWO / c1, V::ZERO);
    let (sr, st) = (a1 * v1.dot(&ra), a1 * v1.dot(&ta));
    let (mut rl, mut v2) = (Vector::<V, 3>::ZERO, Vector::<V, 3>::ZERO);
    for_each_coord!(@ [0, 1, 2], d => {
        rl[d] = ra[d] - sr * v1[d];
        v2[d] = tb[d] - (ta[d] - st * v1[d]);
    });
    let c2 = v2.dot(&v2);
    let s2 = c2.cmp_gt(V::ZERO).select(V::TWO / c2, V::ZERO) * v2.dot(&rl);
    for_each_coord!(@ [0, 1, 2], d => {
        rl[d] -= s2 * v2[d];
    });
    rl
}

/// The first pass. With `CLOSED` it also carries the last frame back to the
/// first sample and measures the loop's polyline length.
#[thermite::dispatch(V, outline)]
fn rmf_impl<
    V: CurveVector,
    C: CurveAt<V, 3, V::Element>,
    S: SampleSource<V::Element>,
    const FULL: bool,
    const CLOSED: bool,
>(
    curve: &C,
    src: &S,
    up: [V::Element; 3],
    out: [&mut [V::Element]; 3],
    extra: [&mut [V::Element]; 9],
) -> Loop<V::Element> {
    let n = src.len();
    // First frame: `up` projected off the first tangent.
    let j0 = curve.jet::<2>(src.window::<V>(0).broadcast::<0>());
    let (p0, t0) = (j0.position(), j0.velocity().normalize());
    let (mut carry_p, mut carry_t) = (p0, t0);
    let up = Vector([V::splat(up[0]), V::splat(up[1]), V::splat(up[2])]);
    let along = up.dot(&t0);
    let mut r = Vector([
        up[0].mul_adde(V::ONE, -(along * t0[0])),
        up[1] - along * t0[1],
        up[2] - along * t0[2],
    ]);
    // Rounding leaves a residue of a few ulps of `up` when the two are parallel.
    let noise = up.dot(&up).sqrt() * V::splat(V::Element::EPSILON * V::Element::from_int(16));
    let len = r.dot(&r).sqrt();
    assert!(
        len.extract::<0>() > noise.extract::<0>(),
        "up is parallel to the first tangent"
    );
    r = r.normalize();
    let r0 = r;
    let mut length = V::ZERO;
    let side0 = t0.cross(r);
    for_each_coord!(@ [0, 1, 2], d => {
        out[d][0] = r[d].extract::<0>();
        if FULL {
            extra[d][0] = p0[d].extract::<0>();
            extra[3 + d][0] = t0[d].extract::<0>();
            extra[6 + d][0] = side0[d].extract::<0>();
        }
    });
    let identity = [
        V::ONE,
        V::ZERO,
        V::ZERO,
        V::ZERO,
        V::ONE,
        V::ZERO,
        V::ZERO,
        V::ZERO,
        V::ONE,
    ];
    let mut b = 0;
    // Steps i -> i + 1 for i in b .. b + LANES.
    while b + 1 < n {
        let count = (n - 1 - b).min(V::LANES);
        // Each sample is evaluated once: the step's start values are its end
        // values moved up one lane, the bottom lane carried from the last vector.
        let jb = curve.jet::<2>(src.window::<V>(b as isize + 1));
        let (pb, tb) = (jb.position(), jb.velocity().normalize());
        let mut pa = Point::<V, 3>::ZERO;
        let mut ta = Vector::<V, 3>::ZERO;
        for_each_coord!(@ [0, 1, 2], d => {
            pa[d] = shift_up(pb[d], 1, carry_p[d]);
            ta[d] = shift_up(tb[d], 1, carry_t[d]);
            carry_p[d] = last_valid(pb[d], count);
            carry_t[d] = last_valid(tb[d], count);
        });
        let v1 = pb - pa;
        let c1 = v1.dot(&v1);
        // Coincident samples: no first reflection.
        let a1 = c1.cmp_gt(V::ZERO).select(V::TWO / c1, V::ZERO);
        let s1 = a1 * v1.dot(&ta);
        let mut v2 = Vector::<V, 3>::ZERO;
        for_each_coord!(@ [0, 1, 2], d => {
            v2[d] = tb[d] - ta[d].mul_adde(V::ONE, -(s1 * v1[d]));
        });
        let c2 = v2.dot(&v2);
        // Tangent already matched: no second reflection.
        let a2 = c2.cmp_gt(V::ZERO).select(V::TWO / c2, V::ZERO);
        let g = a1 * a2 * v2.dot(&v1);
        // M = (I - a2 v2 v2^T)(I - a1 v1 v1^T).
        let mut m = identity;
        for_each_coord!(@ [0, 1, 2], row => {
            for_each_coord!(@ [0, 1, 2], col => {
                let e = m[3 * row + col] - (a1 * v1[row]) * v1[col];
                let e = e - (a2 * v2[row]) * v2[col];
                m[3 * row + col] = (g * v2[row]).mul_adde(v1[col], e);
            });
        });
        let valid = V::prefix_mask(count);
        if const { CLOSED } {
            length += valid.select(c1.sqrt(), V::ZERO);
        }
        for_each_coord!(@ [0, 1, 2, 3, 4, 5, 6, 7, 8], e => {
            m[e] = valid.select(m[e], identity[e]);
        });
        // Prefix product: lane l becomes M_l M_{l-1} ... M_0 of this vector.
        let mut k = 1;
        while k < V::LANES {
            let mut s = identity;
            for_each_coord!(@ [0, 1, 2, 3, 4, 5, 6, 7, 8], e => {
                s[e] = shift_up(m[e], k, identity[e]);
            });
            m = mat_mul(&m, &s);
            k += k;
        }
        // Apply to the frame entering this vector, then re-orthonormalize
        // against the tangent at the end of each step.
        let mut rn = Vector::<V, 3>::ZERO;
        for_each_coord!(@ [0, 1, 2], row => {
            rn[row] = m[3 * row + 2].mul_adde(r[2], m[3 * row + 1].mul_adde(r[1], m[3 * row] * r[0]));
        });
        let along = rn.dot(&tb);
        for_each_coord!(@ [0, 1, 2], d => {
            rn[d] -= along * tb[d];
        });
        let rn = rn.normalize();
        let side = tb.cross(rn);
        for_each_coord!(@ [0, 1, 2], d => {
            store_lanes(rn[d], out[d], b + 1, count);
            if FULL {
                store_lanes(pb[d], extra[d], b + 1, count);
                store_lanes(tb[d], extra[3 + d], b + 1, count);
                store_lanes(side[d], extra[6 + d], b + 1, count);
            }
            r[d] = last_valid(rn[d], count);
        });
        b += V::LANES;
    }
    let mut lp = Loop {
        r0: [V::Element::ZERO; 3],
        t0: [V::Element::ZERO; 3],
        r_end: [V::Element::ZERO; 3],
        length: V::Element::ZERO,
    };
    if const { CLOSED } {
        // The closing step: last sample back to the first.
        let r_end = reflect_step(carry_p, carry_t, r, p0, t0);
        let closing = p0 - carry_p;
        for_each_coord!(@ [0, 1, 2], d => {
            lp.r0[d] = r0[d].extract::<0>();
            lp.t0[d] = t0[d].extract::<0>();
            lp.r_end[d] = r_end[d].extract::<0>();
        });
        lp.length = length.sum_elements() + closing.dot(&closing).sqrt().extract::<0>();
    }
    lp
}

/// The closing pass: rotates each frame about its tangent by the share of
/// the closing angle its arc length gives it.
#[thermite::dispatch(V, outline)]
fn close_impl<V: CurveVector, C: CurveAt<V, 3, V::Element>, S: SampleSource<V::Element>, const FULL: bool>(
    curve: &C,
    src: &S,
    lp: Loop<V::Element>,
    extra_turns: i32,
    out: [&mut [V::Element]; 3],
    extra: [&mut [V::Element]; 9],
) {
    let (r0, t0, r_end) = (
        Vector(splat3::<V>(lp.r0)),
        Vector(splat3::<V>(lp.t0)),
        Vector(splat3::<V>(lp.r_end)),
    );
    // Signed angle from r0 to r_end about t0, in units of pi, in (-1, 1].
    let drift = r0.cross(r_end).dot(&t0).atan2(r0.dot(&r_end)) * V::FRAC_1_PI;
    let drift = drift.cmp_le(-V::ONE).select(drift + V::TWO, drift);
    let turns = V::splat(V::Element::from_int(extra_turns as thermite::LargeInt));
    // Total rotation over the loop (units of pi), spread per unit length.
    let rate = (turns + turns - drift) / V::splat(lp.length);
    let n = src.len();
    let mut carry_s = V::ZERO;
    let mut carry_p = Point::<V, 3>::ZERO;
    let mut b = 0;
    while b < n {
        let count = (n - b).min(V::LANES);
        let bi = b as isize;
        let (p, t) = if const { FULL } {
            let mut p = Point::<V, 3>::ZERO;
            let mut t = Vector::<V, 3>::ZERO;
            for_each_coord!(@ [0, 1, 2], d => {
                p[d] = load_window::<V>(extra[d], bi);
                t[d] = load_window::<V>(extra[3 + d], bi);
            });
            (p, t)
        } else {
            let j = curve.jet::<2>(src.window::<V>(bi));
            (j.position(), j.velocity().normalize())
        };
        if b == 0 {
            for_each_coord!(@ [0, 1, 2], d => {
                carry_p[d] = p[d].broadcast::<0>();
            });
        }
        let mut chord = Vector::<V, 3>::ZERO;
        for_each_coord!(@ [0, 1, 2], d => {
            chord[d] = p[d] - shift_up(p[d], 1, carry_p[d]);
            carry_p[d] = p[d].reverse().broadcast::<0>();
        });
        let step = V::prefix_mask(count).select(chord.dot(&chord).sqrt(), V::ZERO);
        let s = step.prefix_sum() + carry_s;
        carry_s = s.reverse().broadcast::<0>();
        let (sin, cos) = (s * rate).sincos_pi();
        let mut r = Vector::<V, 3>::ZERO;
        for_each_coord!(@ [0, 1, 2], d => {
            r[d] = load_window::<V>(out[d], bi);
        });
        let side = t.cross(r);
        let mut rn = Vector::<V, 3>::ZERO;
        for_each_coord!(@ [0, 1, 2], d => {
            rn[d] = r[d].mul_adde(cos, side[d] * sin);
        });
        for_each_coord!(@ [0, 1, 2], d => {
            store_lanes(rn[d], out[d], b, count);
        });
        if const { FULL } {
            let side = t.cross(rn);
            for_each_coord!(@ [0, 1, 2], d => {
                store_lanes(side[d], extra[6 + d], b, count);
            });
        }
        b += V::LANES;
    }
}
