//! Bounding simplex / AABO tests. Every expected value below is derived from
//! the half-space definitions by hand, never read off the implementation.
//!
//! Up-simplex:   { x_i >= lo_i }  and  x + y + z <= sum_hi
//! Down-simplex: { x_i <= hi_i }  and  x + y + z >= sum_lo
//! AABO:         box  and  sum_lo <= x + y + z <= sum_hi

use thermite::prelude::*;

use thermite_geometry::soa::prim::{Aabo, Bounds, DownSimplex, Point, UpSimplex, Vector as GVector};

type V = thermite::Vector<f32>;

fn v(x: f32) -> V {
    V::splat(x)
}

fn s(x: V) -> f32 {
    x.extract::<0>()
}

fn vec3(x: f32, y: f32, z: f32) -> GVector<V, 3> {
    GVector::new([v(x), v(y), v(z)])
}

fn pt3(x: f32, y: f32, z: f32) -> Point<V, 3> {
    Point::new([v(x), v(y), v(z)])
}

fn unit_cube() -> Bounds<V, 3> {
    Bounds::from_corners(vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0))
}

/// The four vertices of the corner tetrahedron at the origin: box [0,1]^3,
/// diagonal sums all in [0, 1].
fn origin_corner_tetra() -> [Point<V, 3>; 4] {
    [pt3(0.0, 0.0, 0.0), pt3(1.0, 0.0, 0.0), pt3(0.0, 1.0, 0.0), pt3(0.0, 0.0, 1.0)]
}

/// The opposite corner tetrahedron: box [0,1]^3, diagonal sums all in [2, 3].
fn far_corner_tetra() -> [Point<V, 3>; 4] {
    [pt3(1.0, 1.0, 1.0), pt3(0.0, 1.0, 1.0), pt3(1.0, 0.0, 1.0), pt3(1.0, 1.0, 0.0)]
}

#[test]
fn up_simplex_from_points_is_axis_minima_and_max_sum() {
    // sums: 1 - 2 + 0.5 = -0.5; -3 + 4 + 0 = 1; 0 + 0 + 2 = 2
    let pts = [pt3(1.0, -2.0, 0.5), pt3(-3.0, 4.0, 0.0), pt3(0.0, 0.0, 2.0)];

    let up: UpSimplex<V, 3> = pts.into_iter().collect();

    assert_eq!(up.lo.map(s), [-3.0, -2.0, 0.0]);
    assert_eq!(s(up.sum_hi), 2.0);

    // Folding one point at a time through union must agree with the collect.
    let folded = UpSimplex::from_point(pts[0]).union(UpSimplex::from_point(pts[1])).union_point(pts[2]);
    assert_eq!(folded, up);

    // Every input point lies inside (faces inclusive).
    for p in pts {
        assert!(up.contains(p).all());
    }
}

#[test]
fn down_simplex_from_points_is_axis_maxima_and_min_sum() {
    let pts = [pt3(1.0, -2.0, 0.5), pt3(-3.0, 4.0, 0.0), pt3(0.0, 0.0, 2.0)];

    let down: DownSimplex<V, 3> = pts.into_iter().collect();

    assert_eq!(down.hi.map(s), [1.0, 4.0, 2.0]);
    assert_eq!(s(down.sum_lo), -0.5);

    for p in pts {
        assert!(down.contains(p).all());
    }
}

#[test]
fn empty_is_the_union_identity_and_contains_nothing() {
    let p = pt3(1.0, 2.0, 3.0);

    assert!(UpSimplex::<V, 3>::EMPTY.is_empty().all());
    assert!(DownSimplex::<V, 3>::EMPTY.is_empty().all());
    assert!(Aabo::<V, 3>::EMPTY.is_empty().all());

    assert_eq!(UpSimplex::<V, 3>::EMPTY.union_point(p), UpSimplex::from_point(p));
    assert_eq!(DownSimplex::<V, 3>::EMPTY.union_point(p), DownSimplex::from_point(p));
    assert_eq!(Aabo::<V, 3>::EMPTY.union_point(p), Aabo::from_point(p));

    assert!(!UpSimplex::<V, 3>::EMPTY.contains(p).any());
    assert!(!DownSimplex::<V, 3>::EMPTY.contains(p).any());
    assert!(!Aabo::<V, 3>::EMPTY.contains(p).any());

    // An empty simplex on either side of the test must never overlap.
    let q = DownSimplex::from_point(p);
    assert!(!UpSimplex::<V, 3>::EMPTY.overlaps(&q).any());
    assert!(!UpSimplex::from_point(p).overlaps(&DownSimplex::EMPTY).any());
    assert!(!Aabo::<V, 3>::EMPTY.overlaps(&Aabo::from_point(p)).any());
}

#[test]
fn up_simplex_contains_is_the_half_space_conjunction() {
    // { x >= -3, y >= -2, z >= 0, x + y + z <= 2 }
    let up = UpSimplex::<V, 3> {
        lo: [v(-3.0), v(-2.0), v(0.0)],
        sum_hi: v(2.0),
    };

    assert!(up.contains(pt3(0.0, 0.0, 0.0)).all());
    assert!(up.contains(pt3(0.0, 0.0, 2.0)).all()); // on the diagonal face
    assert!(up.contains(pt3(-3.0, -2.0, 0.0)).all()); // the corner
    assert!(!up.contains(pt3(1.0, 1.0, 1.0)).any()); // sum 3 > 2
    assert!(!up.contains(pt3(-4.0, 0.0, 0.0)).any()); // x < -3
    assert!(!up.contains(pt3(0.0, 0.0, -0.5)).any()); // z < 0
    assert!(!up.is_empty().any());

    // Inverted: the corner (0,0,0) has sum 0 > -1, so nothing fits.
    let inverted = UpSimplex::<V, 3> {
        lo: [v(0.0); 3],
        sum_hi: v(-1.0),
    };
    assert!(inverted.is_empty().all());
}

#[test]
fn from_bounds_circumscribes_the_box() {
    // Unit cube -> { x, y, z >= 0, x + y + z <= 3 }: the tetrahedron with
    // legs of length 3, volume 27/6 = 4.5x the cube.
    let up = UpSimplex::from_bounds(&unit_cube());
    assert_eq!(up.lo.map(s), [0.0; 3]);
    assert_eq!(s(up.sum_hi), 3.0);

    let down = DownSimplex::from_bounds(&unit_cube());
    assert_eq!(down.hi.map(s), [1.0; 3]);
    assert_eq!(s(down.sum_lo), 0.0);

    // All eight box corners are inside both halves...
    for i in 0..8 {
        let c = unit_cube().vertex(i);
        assert!(up.contains(c).all(), "corner {i} not in up-simplex");
        assert!(down.contains(c).all(), "corner {i} not in down-simplex");
    }

    // ...and so is a point well outside the box: that is the looseness.
    assert!(up.contains(pt3(1.5, 1.5, 0.0)).all());
    assert!(!unit_cube().contains(pt3(1.5, 1.5, 0.0)).any());

    // Whereas the AABO built from the box is exactly the box: the diagonal
    // slab [0, 3] already contains every sum a box point can have.
    let aabo = Aabo::from_bounds(unit_cube());
    assert_eq!(aabo.sum.map(s), [0.0, 3.0]);
    assert!(!aabo.contains(pt3(1.5, 1.5, 0.0)).any());
}

#[test]
fn simplex_overlap_rejects_on_any_axis_or_the_diagonal() {
    // Object: the unit cube's up-simplex { x,y,z >= 0, sum <= 3 }.
    let object = UpSimplex::from_bounds(&unit_cube());

    // Query [2,3]^3 -> { x,y,z <= 3, sum >= 6 }: sum_hi 3 < 6, the diagonal
    // plane rejects even though every axis test passes.
    let far = DownSimplex::from_bounds(&Bounds::from_corners(vec3(2.0, 2.0, 2.0), vec3(3.0, 3.0, 3.0)));
    assert!(!object.overlaps(&far).any());
    assert!(!far.overlaps(&object).any());

    // Query [-3,-2]^3 -> { x,y,z <= -2, sum >= -9 }: lo_x = 0 > -2 rejects.
    let behind = DownSimplex::from_bounds(&Bounds::from_corners(vec3(-3.0, -3.0, -3.0), vec3(-2.0, -2.0, -2.0)));
    assert!(!object.overlaps(&behind).any());

    // Query [0.5,1.5]^3 -> { x,y,z <= 1.5, sum >= 1.5 }: overlapping.
    let near = DownSimplex::from_bounds(&Bounds::from_corners(vec3(0.5, 0.5, 0.5), vec3(1.5, 1.5, 1.5)));
    assert!(object.overlaps(&near).all());

    // Touching faces count: query whose min corner is the object's max sum.
    // Query [1,2] x [1,2] x [1,2] has sum_lo = 3 = object.sum_hi.
    let touching = DownSimplex::from_bounds(&Bounds::from_corners(vec3(1.0, 1.0, 1.0), vec3(2.0, 2.0, 2.0)));
    assert!(object.overlaps(&touching).all());
}

#[test]
fn a_bare_simplex_is_looser_than_the_box_and_the_aabo_is_not() {
    // Object box [0,1]^3, query box [1.1,1.5] x [-0.5,0.5] x [-0.5,0.5].
    // The boxes are disjoint in x (1.1 > 1).
    let object = unit_cube();
    let query = Bounds::from_corners(vec3(1.1, -0.5, -0.5), vec3(1.5, 0.5, 0.5));
    assert!(!object.overlaps(&query).any());

    // The circumscribing simplices DO intersect: (1.2, 0, 0) lies in both
    // { x,y,z >= 0, sum <= 3 } and { x <= 1.5, y <= 0.5, z <= 0.5, sum >= 0.1 }.
    let up = UpSimplex::from_bounds(&object);
    let down = DownSimplex::from_bounds(&query);
    assert!(up.contains(pt3(1.2, 0.0, 0.0)).all());
    assert!(down.contains(pt3(1.2, 0.0, 0.0)).all());
    assert!(up.overlaps(&down).all());

    // The AABOs keep the box planes, so they separate again.
    let a = Aabo::from_bounds(object);
    let b = Aabo::from_bounds(query);
    assert!(!a.overlaps(&b).any());
}

#[test]
fn aabo_cuts_the_corners_the_box_keeps() {
    // Three points at unit distance along each axis: box [0,1]^3, but every
    // point has sum 1, so the diagonal slab is [1, 1].
    let aabo: Aabo<V, 3> = [pt3(1.0, 0.0, 0.0), pt3(0.0, 1.0, 0.0), pt3(0.0, 0.0, 1.0)].into_iter().collect();

    assert_eq!(aabo.bounds, unit_cube());
    assert_eq!(aabo.sum.map(s), [1.0, 1.0]);
    assert!(!aabo.is_empty().any());

    // The face centroid (1/3, 1/3, 1/3) has sum 1: inside.
    let third = 1.0 / 3.0;
    assert!(aabo.contains(pt3(third, third, third)).all());

    // Both extreme corners of the box are cut off.
    assert!(unit_cube().contains(pt3(0.0, 0.0, 0.0)).all());
    assert!(!aabo.contains(pt3(0.0, 0.0, 0.0)).any());
    assert!(unit_cube().contains(pt3(1.0, 1.0, 1.0)).all());
    assert!(!aabo.contains(pt3(1.0, 1.0, 1.0)).any());

    // up()/down() are the two halves and agree with fitting them directly.
    let up: UpSimplex<V, 3> = [pt3(1.0, 0.0, 0.0), pt3(0.0, 1.0, 0.0), pt3(0.0, 0.0, 1.0)].into_iter().collect();
    let down: DownSimplex<V, 3> = [pt3(1.0, 0.0, 0.0), pt3(0.0, 1.0, 0.0), pt3(0.0, 0.0, 1.0)].into_iter().collect();
    assert_eq!(aabo.up(), up);
    assert_eq!(aabo.down(), down);
}

#[test]
fn aabo_separates_what_the_box_cannot() {
    // Two corner tetrahedra of the same unit cube: identical boxes, but their
    // diagonal slabs are [0,1] and [2,3], and the solids are disjoint
    // (every point of one has sum <= 1, of the other sum >= 2).
    let a: Aabo<V, 3> = origin_corner_tetra().into_iter().collect();
    let b: Aabo<V, 3> = far_corner_tetra().into_iter().collect();

    assert_eq!(a.bounds, unit_cube());
    assert_eq!(b.bounds, unit_cube());
    assert_eq!(a.sum.map(s), [0.0, 1.0]);
    assert_eq!(b.sum.map(s), [2.0, 3.0]);

    assert!(a.bounds.overlaps(&b.bounds).all());
    assert!(!a.overlaps(&b).any());
    assert!(!b.overlaps(&a).any());

    // The staged form: the object's up-simplex alone against the query's
    // down-simplex already rejects (sum_hi 1 < sum_lo 2).
    assert!(!a.up().overlaps(&b.down()).any());
    // The other pairing does not separate them on its own: a.down() has
    // sum_lo 0 and b.up() has sum_hi 3, and every axis passes.
    assert!(a.down().overlaps(&b.up()).all());
}

#[test]
fn aabo_union_is_the_union_of_both_halves() {
    let a: Aabo<V, 3> = origin_corner_tetra().into_iter().collect();
    let b: Aabo<V, 3> = far_corner_tetra().into_iter().collect();

    let u = a.union(b);
    assert_eq!(u.bounds, unit_cube());
    assert_eq!(u.sum.map(s), [0.0, 3.0]);
    assert_eq!(u, Aabo::from_bounds(unit_cube()));

    let all: Aabo<V, 3> = [a, b].into_iter().collect();
    assert_eq!(all, u);
}

#[test]
fn two_dimensional_case() {
    // Triangle (0,0), (2,0), (0,2): up = { x >= 0, y >= 0, x + y <= 2 }.
    let tri = [
        Point::<V, 2>::new([v(0.0), v(0.0)]),
        Point::new([v(2.0), v(0.0)]),
        Point::new([v(0.0), v(2.0)]),
    ];
    let up: UpSimplex<V, 2> = tri.into_iter().collect();
    assert_eq!(up.lo.map(s), [0.0, 0.0]);
    assert_eq!(s(up.sum_hi), 2.0);

    // The up-simplex of a right triangle with the right angle at the origin is
    // the triangle itself, so the hypotenuse midpoint (1,1) is on the boundary
    // and (1.01, 1.01) is out.
    assert!(up.contains(Point::new([v(1.0), v(1.0)])).all());
    assert!(!up.contains(Point::new([v(1.01), v(1.01)])).any());

    // Query: down-simplex of the single point (3, -1), which is degenerate:
    // { x <= 3, y <= -1, x + y >= 2 }. Every axis passes (0 <= 3, 2 >= 2)
    // except y: lo_y = 0 > -1, so it rejects.
    let q = DownSimplex::from_point(Point::new([v(3.0), v(-1.0)]));
    assert!(!up.overlaps(&q).any());

    // Query point (1, 1): on the hypotenuse, overlap (faces inclusive).
    let q = DownSimplex::from_point(Point::new([v(1.0), v(1.0)]));
    assert!(up.overlaps(&q).all());
}

/// Lanes are independent: one wide register holding eight different queries
/// against one object must produce a per-lane answer, not a broadcast one.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn lanes_are_independent_on_a_wide_backend() {
    use thermite::backend::x86_v3::f32x8;

    type W = f32x8;

    let lane = |vals: [f32; 8]| W::from_slice(&vals);

    // Object: unit cube's up-simplex in every lane.
    let object = UpSimplex::<W, 3> {
        lo: [W::ZERO; 3],
        sum_hi: W::splat(3.0),
    };

    // Query down-simplices: per lane, hi = (h, h, h), sum_lo = l.
    // Overlap iff 0 <= h  and  3 >= l.
    let h = [1.0, -1.0, 1.0, 0.0, 5.0, -0.1, 2.0, 1.0];
    let l = [0.0, 0.0, 4.0, 3.0, 3.1, -9.0, -2.0, 3.0];
    let expected = [true, false, false, true, false, false, true, true];

    let query = DownSimplex::<W, 3> {
        hi: [lane(h); 3],
        sum_lo: lane(l),
    };

    let bits = object.overlaps(&query).native_bitmask().expect("8-lane mask has a native bitmask");
    for i in 0..8 {
        assert_eq!((bits >> i) & 1 == 1, expected[i], "lane {i}: h = {}, l = {}", h[i], l[i]);
    }
}

#[test]
fn expand_is_the_cube_minkowski_sum() {
    // Unit cube's up-simplex { x,y,z >= 0, sum <= 3 }, padded by 0.5:
    // { x,y,z >= -0.5, sum <= 3 + 3 * 0.5 = 4.5 }.
    let up = UpSimplex::from_bounds(&unit_cube()).expand(v(0.5));
    assert_eq!(up.lo.map(s), [-0.5; 3]);
    assert_eq!(s(up.sum_hi), 4.5);

    // The padded cube's far corner (1.5, 1.5, 1.5) has sum 4.5: on the face.
    assert!(up.contains(pt3(1.5, 1.5, 1.5)).all());
    assert!(!up.contains(pt3(1.6, 1.5, 1.5)).any());
    assert!(up.contains(pt3(-0.5, -0.5, -0.5)).all());
    assert!(!up.contains(pt3(-0.6, 0.0, 0.0)).any());

    // Down-simplex and AABO pad the same way.
    let down = DownSimplex::from_bounds(&unit_cube()).expand(v(0.5));
    assert_eq!(down.hi.map(s), [1.5; 3]);
    assert_eq!(s(down.sum_lo), -1.5);

    let aabo = Aabo::from_bounds(unit_cube()).expand(v(0.5));
    assert_eq!(aabo.bounds, unit_cube().expand(v(0.5)));
    assert_eq!(aabo.sum.map(s), [-1.5, 4.5]);

    // The query use: a point query at (2, 2, 2) with a cube radius. The cube's
    // corner (1, 1, 1) is reached exactly by radius 1 (sum_lo 6 - 3 = 3 ==
    // sum_hi), and not by radius 0.5 (sum_lo 4.5 > 3).
    let object = UpSimplex::from_bounds(&unit_cube());
    let q = DownSimplex::from_point(pt3(2.0, 2.0, 2.0));
    assert!(!object.overlaps(&q.expand(v(0.5))).any());
    assert!(object.overlaps(&q.expand(v(1.0))).all());
}

#[test]
fn union_all_matches_the_fold() {
    let a: UpSimplex<V, 3> = origin_corner_tetra().into_iter().collect();
    let b: UpSimplex<V, 3> = far_corner_tetra().into_iter().collect();
    assert_eq!(UpSimplex::union_all([a, b]), a.union(b));

    let a: DownSimplex<V, 3> = origin_corner_tetra().into_iter().collect();
    let b: DownSimplex<V, 3> = far_corner_tetra().into_iter().collect();
    assert_eq!(DownSimplex::union_all([a, b]), a.union(b));

    let a: Aabo<V, 3> = origin_corner_tetra().into_iter().collect();
    let b: Aabo<V, 3> = far_corner_tetra().into_iter().collect();
    assert_eq!(Aabo::union_all([a, b]), Aabo::from_bounds(unit_cube()));
}
