//! The AoS types at `D = 2`, on a true 2-lane register, and at `D = 3` on the
//! alpha-padded `f32x3A` register. Both exercise the one generic body, and the
//! expected values are derived by hand from the definitions.

use thermite::{prelude::*, simd::Simd3AVectors};

use thermite_geometry::aos::{
    Aabo, Aabo2, AosFloat, Bounds, Bounds2, Bounds3, DownSimplex2, PointExt as _, Ray2, UpSimplex, UpSimplex2,
    VectorExt as _,
};

type S = thermite::backend::x86_v3::X86V3;
type V2 = <f32 as AosFloat<S>>::V2;

/// Every SIMD backend aliases its true `f32x3` to the padded `f32x3A`, so the
/// two are the same type there and a comparison proves nothing. The scalar
/// backend is where they differ: `ArrayRegister<f32, 3>` versus
/// `ReducedRegister<ArrayRegister<f32, 4>, U1>`.
type Sc = thermite::backend::scalar::Scalar;
type V3 = <f32 as AosFloat<Sc>>::V3;
type V3A = <Sc as Simd3AVectors>::f32x3A;

fn v2(x: f32, y: f32) -> V2 {
    V2::from_slice(&[x, y])
}

fn arr2(v: V2) -> [f32; 2] {
    [v.extract::<0>(), v.extract::<1>()]
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn vector_ext_in_2d() {
    let a = v2(3.0, 4.0);

    assert!(close(a.norm_sqr(), 25.0));
    assert!(close(a.norm(), 5.0));
    assert!(close(a.l1_norm_h(), 7.0));
    assert!(close(a.linf_norm_h(), 4.0));
    assert_eq!(arr2(a.normalize()), [0.6, 0.8]);

    // (1, 0) reflected about the normal (0, 1) is unchanged. About (1, 0) it flips.
    assert_eq!(arr2(v2(1.0, 0.0).reflect(v2(0.0, 1.0))), [1.0, 0.0]);
    assert_eq!(arr2(v2(1.0, 0.0).reflect(v2(1.0, 0.0))), [-1.0, 0.0]);

    // Projection of (2, 2) onto the x axis.
    assert_eq!(arr2(v2(2.0, 2.0).project_onto(v2(3.0, 0.0))), [2.0, 0.0]);
    assert_eq!(arr2(v2(2.0, 2.0).reject_from(v2(3.0, 0.0))), [0.0, 2.0]);

    assert!(close(v2(0.0, 0.0).distance(v2(3.0, 4.0)), 5.0));
    assert_eq!(arr2(v2(0.0, 0.0).midpoint(v2(2.0, 4.0))), [1.0, 2.0]);
}

#[test]
fn bounds_in_2d() {
    let b = Bounds2::<S, f32>::new(v2(-1.0, -2.0), v2(1.0, 2.0));

    assert_eq!(arr2(b.diagonal()), [2.0, 4.0]);
    assert_eq!(arr2(b.centroid()), [0.0, 0.0]);

    // area = 2 * 4; perimeter = 2 * (2 + 4)
    assert!(close(b.volume(), 8.0));
    assert!(close(b.surface_area(), 12.0));
    assert_eq!(b.max_extent_axis(), 1);

    assert!(b.contains(v2(0.0, 0.0)));
    assert!(b.contains(v2(1.0, 2.0)));
    assert!(!b.contains(v2(1.1, 0.0)));

    // Four corners, bit 0 = x, bit 1 = y.
    let corners = b.vertices();
    assert_eq!(corners.len(), 4);
    assert_eq!(arr2(corners[0]), [-1.0, -2.0]);
    assert_eq!(arr2(corners[1]), [1.0, -2.0]);
    assert_eq!(arr2(corners[2]), [-1.0, 2.0]);
    assert_eq!(arr2(corners[3]), [1.0, 2.0]);
    assert_eq!(arr2(b.vertex(3)), [1.0, 2.0]);

    let inner = Bounds2::<S, f32>::new(v2(-0.5, -0.5), v2(0.5, 0.5));
    assert!(b.contains_bounds(&inner));
    assert!(b.overlaps(&inner));

    let disjoint_in_y = Bounds2::<S, f32>::new(v2(-1.0, 100.0), v2(1.0, 101.0));
    assert!(!b.overlaps(&disjoint_in_y));
    assert!((b & disjoint_in_y).is_empty());

    assert_eq!(arr2(b.offset(b.min)), [0.0, 0.0]);
    assert_eq!(arr2(b.offset(b.max)), [1.0, 1.0]);

    assert_eq!(arr2(b.closest_point(v2(5.0, 0.0))), [1.0, 0.0]);
    assert!(close(b.distance_sqr(v2(4.0, 0.0)), 9.0));

    let (center, radius) = b.bounding_sphere();
    assert_eq!(arr2(center), [0.0, 0.0]);
    assert!(close(radius, 5.0f32.sqrt()));

    let folded: Bounds2<S, f32> = [v2(1.0, -2.0), v2(-3.0, 4.0)].into_iter().collect();
    assert_eq!(arr2(folded.min), [-3.0, -2.0]);
    assert_eq!(arr2(folded.max), [1.0, 4.0]);
    assert_eq!(Bounds2::<S, f32>::EMPTY | folded, folded);
}

#[test]
fn ray_slab_in_2d() {
    let b = Bounds2::<S, f32>::new(v2(-1.0, -1.0), v2(1.0, 1.0));

    // From (-5, 0) along +x: enters at 4, exits at 6.
    let r = Ray2::<S, f32>::new(v2(-5.0, 0.0), v2(1.0, 0.0));
    let inv = r.inv_direction();
    assert!(!inv.is_nan().any());

    let (t0, t1) = b.intersect_ray(r.origin, inv).expect("axis-aligned ray must hit");
    assert!(close(t0, 4.0), "t0 = {t0}");
    assert!(close(t1, 6.0), "t1 = {t1}");
    assert_eq!(arr2(r.at(4.0)), [-1.0, 0.0]);

    // Same ray shifted to y = 2 misses.
    let miss = Ray2::<S, f32>::new(v2(-5.0, 2.0), v2(1.0, 0.0));
    assert!(b.intersect_ray(miss.origin, miss.inv_direction()).is_none());

    // Behind the box (pointing away) misses.
    let away = -r;
    assert!(b.intersect_ray(away.origin, away.inv_direction()).is_none());
}

#[test]
fn simplex_in_2d() {
    // Triangle (0,0), (2,0), (0,2): up = { x >= 0, y >= 0, x + y <= 2 }.
    let up: UpSimplex2<S, f32> = [v2(0.0, 0.0), v2(2.0, 0.0), v2(0.0, 2.0)].into_iter().collect();
    assert_eq!(arr2(up.lo), [0.0, 0.0]);
    assert_eq!(up.sum_hi, 2.0);

    // A right triangle with the corner at the origin IS its own up-simplex.
    assert!(up.contains(v2(1.0, 1.0)));
    assert!(!up.contains(v2(1.01, 1.01)));

    // Query point (3, -1): y <= -1 puts it entirely below: reject.
    assert!(!up.overlaps(&DownSimplex2::<S, f32>::from_point(v2(3.0, -1.0))));
    // Query point (1, 1): on the hypotenuse: overlap.
    assert!(up.overlaps(&DownSimplex2::<S, f32>::from_point(v2(1.0, 1.0))));

    // Two corner triangles of the unit square: same box, slabs [0,1] and [1,2].
    let a: Aabo2<S, f32> = [v2(0.0, 0.0), v2(1.0, 0.0), v2(0.0, 1.0)].into_iter().collect();
    let b: Aabo2<S, f32> = [v2(1.0, 1.0), v2(1.0, 0.0), v2(0.0, 1.0)].into_iter().collect();
    assert_eq!((a.sum_lo, a.sum_hi), (0.0, 1.0));
    assert_eq!((b.sum_lo, b.sum_hi), (1.0, 2.0));
    assert!(a.bounds.overlaps(&b.bounds));
    // They share the diagonal edge, so touching counts as overlap...
    assert!(a.overlaps(&b));
    // ...and pulling b's lower diagonal up past a's separates them.
    let b_open = Aabo2::<S, f32> { sum_lo: 1.5, ..b };
    assert!(!a.overlaps(&b_open));
    assert!(!a.up().overlaps(&b_open.down()));

    // Cross-check every verdict against the SoA implementation.
    use thermite_geometry::soa::prim::{self as soa, Point};
    type L = thermite::Vector<f32>;
    let pt = |p: V2| Point::<L, 2>::new([L::splat(p.extract::<0>()), L::splat(p.extract::<1>())]);

    let pts = [v2(0.2, -1.0), v2(1.4, 0.3), v2(-0.6, 0.9)];
    let aos_up: UpSimplex2<S, f32> = pts.into_iter().collect();
    let soa_up: soa::UpSimplex<L, 2> = pts.into_iter().map(pt).collect();
    for p in [v2(0.0, 0.0), v2(1.4, 0.9), v2(-0.6, -1.0), v2(2.0, 2.0), v2(0.3, 0.1)] {
        assert_eq!(aos_up.contains(p), soa_up.contains(pt(p)).all(), "contains {:?}", arr2(p));
        let q = DownSimplex2::<S, f32>::from_point(p);
        assert_eq!(aos_up.overlaps(&q), soa_up.overlaps(&soa::DownSimplex::from_point(pt(p))).all());
    }
}

/// The alpha-padded 3-in-4 register is a valid `AosVector<3>`: the generic
/// bodies must agree with the true 3-lane register, pad lane and all. Runs on
/// the scalar backend, the only one where the two registers are distinct types.
#[test]
fn padded_register_matches_true_three_lane() {
    let a3 = |x: f32, y: f32, z: f32| V3A::from_slice(&[x, y, z]);
    let v3 = |x: f32, y: f32, z: f32| V3::from_slice(&[x, y, z]);

    let padded = Bounds::<V3A, 3>::new(a3(-1.0, -2.0, -3.0), a3(1.0, 2.0, 3.0));
    let exact = Bounds3::<Sc, f32>::new(v3(-1.0, -2.0, -3.0), v3(1.0, 2.0, 3.0));

    assert!(close(padded.volume(), exact.volume()));
    assert!(close(padded.volume(), 48.0));
    assert!(close(padded.surface_area(), exact.surface_area()));
    assert!(close(padded.surface_area(), 88.0));
    assert_eq!(padded.max_extent_axis(), 2);
    assert_eq!(padded.vertices().len(), 8);

    assert!(padded.contains(a3(0.0, 0.0, 0.0)));
    assert!(!padded.contains(a3(1.1, 0.0, 0.0)));

    // Slab test: from (-5, 0, 0) along +x, enters at 4, exits at 6.
    let inv = a3(1.0, 0.0, 0.0).reciprocal_exact();
    let (t0, t1) = padded.intersect_ray(a3(-5.0, 0.0, 0.0), inv).expect("hit");
    assert!(close(t0, 4.0) && close(t1, 6.0), "({t0}, {t1})");

    // Simplex: the diagonal sum must ignore the pad lane.
    let up: UpSimplex<V3A, 3> = [a3(1.0, 0.0, 0.0), a3(0.0, 1.0, 0.0), a3(0.0, 0.0, 1.0)].into_iter().collect();
    assert_eq!(up.sum_hi, 1.0);
    let aabo: Aabo<V3A, 3> = [a3(1.0, 0.0, 0.0), a3(0.0, 1.0, 0.0), a3(0.0, 0.0, 1.0)].into_iter().collect();
    assert!(!aabo.contains(a3(0.0, 0.0, 0.0)));
    assert!(!aabo.contains(a3(1.0, 1.0, 1.0)));
}

#[test]
fn two_d_vector_extras() {
    use thermite_geometry::aos::{AosVector, Vector2Ext as _};

    // perp is a quarter turn counter-clockwise: (1, 0) -> (0, 1) -> (-1, 0).
    assert_eq!(arr2(v2(1.0, 0.0).perp()), [0.0, 1.0]);
    assert_eq!(arr2(v2(0.0, 1.0).perp()), [-1.0, 0.0]);
    assert_eq!(arr2(v2(3.0, -2.0).perp()), [2.0, 3.0]);

    // perp_dot is the signed parallelogram area: x1*y2 - y1*x2.
    assert!(close(v2(1.0, 0.0).perp_dot(v2(0.0, 1.0)), 1.0));
    assert!(close(v2(0.0, 1.0).perp_dot(v2(1.0, 0.0)), -1.0));
    assert!(close(v2(2.0, 3.0).perp_dot(v2(4.0, 5.0)), 2.0 * 5.0 - 3.0 * 4.0));

    assert!(close(v2(1.0, 0.0).angle_between(v2(1.0, 1.0)), core::f32::consts::FRAC_PI_4));
    assert!(close(v2(1.0, 0.0).angle_between(v2(-1.0, 0.0)), core::f32::consts::PI));

    // basis::<I> is the unit vector along axis I, in any dimension.
    assert_eq!(arr2(<V2 as AosVector<2>>::basis::<0>()), [1.0, 0.0]);
    assert_eq!(arr2(<V2 as AosVector<2>>::basis::<1>()), [0.0, 1.0]);
    let z = <V3 as AosVector<3>>::basis::<2>();
    assert_eq!([z.extract::<0>(), z.extract::<1>(), z.extract::<2>()], [0.0, 0.0, 1.0]);

    // Cross-check perp_dot against the SoA 2D `cross` on a few pairs.
    use thermite_geometry::soa::prim::Vector as SoaVector;
    type L = thermite::Vector<f32>;
    for (a, b) in [((1.0, 2.0), (3.0, 4.0)), ((-0.5, 0.25), (2.0, -1.0)), ((0.0, 1.0), (0.0, 1.0))] {
        let soa = SoaVector::<L, 2>::new([L::splat(a.0), L::splat(a.1)])
            .cross(SoaVector::new([L::splat(b.0), L::splat(b.1)]))
            .extract::<0>();
        assert!(close(v2(a.0, a.1).perp_dot(v2(b.0, b.1)), soa), "{a:?} x {b:?}");
    }
}

#[test]
fn bounds_scale_and_empty() {
    let b = Bounds2::<S, f32>::new(v2(-1.0, -2.0), v2(1.0, 2.0));

    let scaled = b * v2(2.0, 0.5);
    assert_eq!(arr2(scaled.min), [-2.0, -1.0]);
    assert_eq!(arr2(scaled.max), [2.0, 1.0]);

    let mut assigned = b;
    assigned *= v2(2.0, 0.5);
    assert_eq!(assigned, scaled);

    assert!(Bounds2::<S, f32>::empty().is_empty());
    assert_eq!(Bounds2::<S, f32>::empty(), Bounds2::<S, f32>::EMPTY);
}

#[test]
fn angle_between_is_dimension_generic_and_policy_parameterized() {
    use thermite::math::policy::policies::{HighPerformance, Precision};
    use thermite_geometry::aos::VectorExt as _;

    let v3 = |x: f32, y: f32, z: f32| V3::from_slice(&[x, y, z]);

    // 2D and 3D share one body on VectorExt<D>, backed by AosVector::cross_norm.
    assert!(close(v2(1.0, 0.0).angle_between(v2(0.0, 1.0)), core::f32::consts::FRAC_PI_2));
    assert!(close(v2(1.0, 0.0).angle_between(v2(1.0, 1.0)), core::f32::consts::FRAC_PI_4));
    assert!(close(v3(1.0, 0.0, 0.0).angle_between(v3(0.0, 0.0, 1.0)), core::f32::consts::FRAC_PI_2));

    // Non-unit inputs need no normalization.
    assert!(close(v3(3.0, 0.0, 0.0).angle_between(v3(0.0, 0.0, 7.0)), core::f32::consts::FRAC_PI_2));

    // The tiers compute the same angle.
    let (a, b) = (v3(1.0, 2.0, 3.0), v3(-4.0, 5.0, 6.0));
    let precise = a.angle_between_p::<Precision>(b);
    assert!(close(a.angle_between(b), precise));
    assert!((a.angle_between_p::<HighPerformance>(b) - precise).abs() < 1e-3);

    // And they agree with the SoA implementation, which is an independent body.
    use thermite_geometry::soa::prim::{Vector as SoaVector, vector::VectorOps as _};
    type L = thermite::Vector<f32>;

    for (p, q) in [((1.0, 2.0, 3.0), (-4.0, 5.0, 6.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))] {
        let soa = SoaVector::<L, 3>::new([L::splat(p.0), L::splat(p.1), L::splat(p.2)])
            .angle_between(&SoaVector::new([L::splat(q.0), L::splat(q.1), L::splat(q.2)]))
            .extract::<0>();

        assert!(close(v3(p.0, p.1, p.2).angle_between(v3(q.0, q.1, q.2)), soa), "{p:?} vs {q:?}");
    }
}

// ---- AoS -> SoA broadcast through IntoVector ----

mod into_soa {
    use super::S;
    use thermite::{element::FloatElement, prelude::*, vector::FloatVector};
    use thermite_geometry::{
        aos::{self, AosFloat},
        soa::prim as soa,
    };

    fn val<E: FloatElement>(i: usize) -> E {
        E::from_ratio(i as _, 7)
    }

    #[inline(always)]
    fn same<W: FloatVector>(w: W, e: W::Element) -> bool {
        let mut l = 0;
        while l < W::LANES {
            if w.extractv(l) != e {
                return false;
            }
            l += 1;
        }
        true
    }

    #[inline(always)]
    fn same_all<W: FloatVector, const N: usize>(w: &[W; N], e: impl Fn(usize) -> W::Element) -> bool {
        (0..N).all(|i| same(w[i], e(i)))
    }

    #[thermite::dispatch(W, outline)]
    fn check<E: AosFloat<S>, W: FloatVector<Element = E>>() -> bool
    where
        E::V3: IntoVector<soa::Point<W, 3>> + IntoVector<soa::Vector<W, 3>>,
    {
        type V3<E> = aos::V3<S, E>;
        let v = |o: usize| V3::<E>::from_slice(&[val::<E>(o), val::<E>(o + 1), val::<E>(o + 2)]);
        let (a, b) = (v(1), v(10));
        let mut ok = true;

        // Point, Vector
        let p: soa::Point<W, 3> = a.into_vector();
        ok &= same_all(&p.0, |i| a.extractv(i));
        let d: soa::Vector<W, 3> = a.into_vector();
        ok &= same_all(&d.0, |i| a.extractv(i));
        ok &= !<V3<E> as IntoVector<soa::Point<W, 3>>>::IS_VECTOR;

        // Ray, RayError
        let r: soa::Ray<W, 3> = aos::Ray::new(a, b).into_vector();
        ok &= same_all(&r.origin.0, |i| a.extractv(i)) && same_all(&r.direction.0, |i| b.extractv(i));
        let re: soa::RayError<W, 3> = aos::RayError::new(a, b).into_vector();
        ok &= same_all(&re.pos.0, |i| a.extractv(i)) && same_all(&re.dir.0, |i| b.extractv(i));

        // Bounds repack: [axis][min, max]
        let bd: soa::Bounds<W, 3> = aos::Bounds::new(a, b).into_vector();
        ok &= (0..3).all(|i| same(bd.0[i][0], a.extractv(i)) && same(bd.0[i][1], b.extractv(i)));

        // Simplices
        let up: soa::UpSimplex<W, 3> = aos::UpSimplex { lo: a, sum_hi: val::<E>(40) }.into_vector();
        ok &= same_all(&up.lo, |i| a.extractv(i)) && same(up.sum_hi, val::<E>(40));
        let dn: soa::DownSimplex<W, 3> = aos::DownSimplex { hi: b, sum_lo: val::<E>(41) }.into_vector();
        ok &= same_all(&dn.hi, |i| b.extractv(i)) && same(dn.sum_lo, val::<E>(41));
        let ab = aos::Aabo::from_bounds(aos::Bounds::new(a, b));
        let abs: soa::Aabo<W, 3> = ab.into_vector();
        ok &= (0..3).all(|i| same(abs.bounds.0[i][0], a.extractv(i)) && same(abs.bounds.0[i][1], b.extractv(i)));
        ok &= same(abs.sum[0], ab.sum_lo) && same(abs.sum[1], ab.sum_hi);

        // Quaternion
        let q = aos::Quaternion::<S, E>::new(val::<E>(1), val::<E>(2), val::<E>(3), val::<E>(4));
        let qs: soa::Quaternion<W> = q.into_vector();
        ok &= same_all(&qs.0, |i| val::<E>(i + 1));

        // Matrix4 and Transform: element (r, c) is [c][r]
        let m = aos::Matrix4::<S, E>::from_array(core::array::from_fn(val::<E>));
        let ms: soa::Matrix<W, 4, 4> = m.into_vector();
        ok &= (0..4).all(|c| (0..4).all(|r| same(ms.0[c][r], val::<E>(c * 4 + r))));
        let t = aos::Transform::new(aos::Matrix4::<S, E>::from_array(core::array::from_fn(|i| {
            val::<E>(if i % 5 == 0 { i + 20 } else { i })
        })))
        .unwrap();
        let ts: soa::Transform<W> = t.into_vector();
        ok &= (0..4).all(|c| {
            (0..4).all(|r| same(ts.forward.0[c][r], t.forward.get(r, c)) && same(ts.inverse.0[c][r], t.inverse.get(r, c)))
        });

        // TangentFrame
        let tf = aos::TangentFrame::<S, E> { normal: a, tangent: b, bitangent: v(20) };
        let tfs: soa::TangentFrame<W> = tf.into_vector();
        ok &= same_all(&tfs.normal.0, |i| tf.normal.extractv(i))
            && same_all(&tfs.tangent.0, |i| tf.tangent.extractv(i))
            && same_all(&tfs.bitangent.0, |i| tf.bitangent.extractv(i));

        ok
    }

    #[test]
    fn aos_broadcasts_into_soa_f32() {
        assert!(check::<f32, thermite::backend::x86_v3::f32x8>());
    }

    #[test]
    fn aos_broadcasts_into_soa_f64() {
        assert!(check::<f64, thermite::backend::x86_v3::f64x4>());
    }

    /// `A` is any D-lane register (true, padded or portable). Every shape built
    /// from it broadcasts component by component into `W`.
    #[thermite::dispatch(W, outline)]
    fn check_shapes<A, W, const D: usize>() -> bool
    where
        A: aos::AosVector<D> + IntoVector<soa::Point<W, D>> + IntoVector<soa::Vector<W, D>>,
        A::Element: FloatElement,
        W: FloatVector<Element = A::Element>,
    {
        type E<A> = <A as GenericVector>::Element;
        let comps = |o: usize| -> [E<A>; D] { core::array::from_fn(|k| val::<E<A>>(o + k)) };
        let v = |o: usize| A::from_slice(&comps(o));
        let (a, b) = (v(1), v(10));
        let (ca, cb) = (comps(1), comps(10));
        let mut ok = true;

        let p: soa::Point<W, D> = a.into_vector();
        let d: soa::Vector<W, D> = a.into_vector();
        ok &= same_all(&p.0, |i| ca[i]) && same_all(&d.0, |i| ca[i]);

        let r: soa::Ray<W, D> = aos::Ray::new(a, b).into_vector();
        ok &= same_all(&r.origin.0, |i| ca[i]) && same_all(&r.direction.0, |i| cb[i]);
        let re: soa::RayError<W, D> = aos::RayError::new(a, b).into_vector();
        ok &= same_all(&re.pos.0, |i| ca[i]) && same_all(&re.dir.0, |i| cb[i]);

        let bd: soa::Bounds<W, D> = aos::Bounds::new(a, b).into_vector();
        ok &= (0..D).all(|i| same(bd.0[i][0], ca[i]) && same(bd.0[i][1], cb[i]));

        let up: soa::UpSimplex<W, D> = aos::UpSimplex { lo: a, sum_hi: val::<E<A>>(40) }.into_vector();
        ok &= same_all(&up.lo, |i| ca[i]) && same(up.sum_hi, val::<E<A>>(40));
        let dn: soa::DownSimplex<W, D> = aos::DownSimplex { hi: b, sum_lo: val::<E<A>>(41) }.into_vector();
        ok &= same_all(&dn.hi, |i| cb[i]) && same(dn.sum_lo, val::<E<A>>(41));

        let ab = aos::Aabo { bounds: aos::Bounds::new(a, b), sum_lo: val::<E<A>>(42), sum_hi: val::<E<A>>(43) };
        let abs: soa::Aabo<W, D> = ab.into_vector();
        ok &= (0..D).all(|i| same(abs.bounds.0[i][0], ca[i]) && same(abs.bounds.0[i][1], cb[i]));
        ok &= same(abs.sum[0], val::<E<A>>(42)) && same(abs.sum[1], val::<E<A>>(43));
        ok
    }

    type Sc = thermite::backend::scalar::Scalar;
    type ScW32 = <Sc as thermite::simd::SimdVectors>::f32x4;
    type X2 = <f32 as AosFloat<S>>::V2;
    type ScV2 = <f32 as AosFloat<Sc>>::V2;
    type ScV3 = <f32 as AosFloat<Sc>>::V3;
    type ScV3A = <Sc as thermite::simd::Simd3AVectors>::f32x3A;
    type XV3A = <S as thermite::simd::Simd3AVectors>::f32x3A;

    #[test]
    fn aos_into_soa_2d_x86() {
        assert!(check_shapes::<X2, thermite::backend::x86_v3::f32x8, 2>());
    }

    #[test]
    fn aos_into_soa_padded_x86() {
        assert!(check_shapes::<XV3A, thermite::backend::x86_v3::f32x8, 3>());
    }

    #[test]
    fn aos_into_soa_portable_sources() {
        assert!(check_shapes::<ScV2, ScW32, 2>());
        assert!(check_shapes::<ScV3, ScW32, 3>());
        assert!(check_shapes::<ScV3A, ScW32, 3>());
        assert!(check_shapes::<ScV3A, thermite::backend::x86_v3::f32x8, 3>());
    }
}
