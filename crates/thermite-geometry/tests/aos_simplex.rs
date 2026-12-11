//! AoS bounding simplex / AABO tests, plus a cross-layout check against the
//! SoA implementation. Expected values are derived from the half-space
//! definitions by hand, exactly as in `tests/simplex.rs`.

use thermite::prelude::*;

use thermite_geometry::aos::{Aabo3, AosFloat, Bounds3, DownSimplex3, UpSimplex3};

type S = thermite::backend::x86_v3::X86V3;
type V3 = <f32 as AosFloat<S>>::V3;

fn v3(x: f32, y: f32, z: f32) -> V3 {
    V3::from_slice(&[x, y, z])
}

fn arr(v: V3) -> [f32; 3] {
    [v.extract::<0>(), v.extract::<1>(), v.extract::<2>()]
}

fn unit_cube() -> Bounds3<S, f32> {
    Bounds3::<S, f32>::new(v3(0.0, 0.0, 0.0), v3(1.0, 1.0, 1.0))
}

fn origin_corner_tetra() -> [V3; 4] {
    [v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0)]
}

fn far_corner_tetra() -> [V3; 4] {
    [v3(1.0, 1.0, 1.0), v3(0.0, 1.0, 1.0), v3(1.0, 0.0, 1.0), v3(1.0, 1.0, 0.0)]
}

#[test]
fn up_and_down_from_points() {
    // sums: -0.5, 1, 2
    let pts = [v3(1.0, -2.0, 0.5), v3(-3.0, 4.0, 0.0), v3(0.0, 0.0, 2.0)];

    let up: UpSimplex3<S, f32> = pts.into_iter().collect();
    assert_eq!(arr(up.lo), [-3.0, -2.0, 0.0]);
    assert_eq!(up.sum_hi, 2.0);

    let down: DownSimplex3<S, f32> = pts.into_iter().collect();
    assert_eq!(arr(down.hi), [1.0, 4.0, 2.0]);
    assert_eq!(down.sum_lo, -0.5);

    let folded = UpSimplex3::<S, f32>::from_point(pts[0]).union(UpSimplex3::<S, f32>::from_point(pts[1])).union_point(pts[2]);
    assert_eq!(folded, up);
    assert_eq!(UpSimplex3::<S, f32>::union_all([UpSimplex3::<S, f32>::from_point(pts[0]), folded]), up);

    for p in pts {
        assert!(up.contains(p));
        assert!(down.contains(p));
    }
}

#[test]
fn empty_is_the_union_identity_and_contains_nothing() {
    let p = v3(1.0, 2.0, 3.0);

    assert!(UpSimplex3::<S, f32>::EMPTY.is_empty());
    assert!(DownSimplex3::<S, f32>::EMPTY.is_empty());
    assert!(Aabo3::<S, f32>::EMPTY.is_empty());

    assert_eq!(UpSimplex3::<S, f32>::EMPTY.union_point(p), UpSimplex3::<S, f32>::from_point(p));
    assert_eq!(DownSimplex3::<S, f32>::EMPTY.union_point(p), DownSimplex3::<S, f32>::from_point(p));
    assert_eq!(Aabo3::<S, f32>::EMPTY.union_point(p), Aabo3::<S, f32>::from_point(p));

    assert!(!UpSimplex3::<S, f32>::EMPTY.contains(p));
    assert!(!DownSimplex3::<S, f32>::EMPTY.contains(p));
    assert!(!Aabo3::<S, f32>::EMPTY.contains(p));

    assert!(!UpSimplex3::<S, f32>::EMPTY.overlaps(&DownSimplex3::<S, f32>::from_point(p)));
    assert!(!UpSimplex3::<S, f32>::from_point(p).overlaps(&DownSimplex3::<S, f32>::EMPTY));
    assert!(!Aabo3::<S, f32>::EMPTY.overlaps(&Aabo3::<S, f32>::from_point(p)));
}

#[test]
fn contains_is_the_half_space_conjunction() {
    // { x >= -3, y >= -2, z >= 0, x + y + z <= 2 }
    let up = UpSimplex3::<S, f32> {
        lo: v3(-3.0, -2.0, 0.0),
        sum_hi: 2.0,
    };

    assert!(up.contains(v3(0.0, 0.0, 0.0)));
    assert!(up.contains(v3(0.0, 0.0, 2.0)));
    assert!(up.contains(v3(-3.0, -2.0, 0.0)));
    assert!(!up.contains(v3(1.0, 1.0, 1.0)));
    assert!(!up.contains(v3(-4.0, 0.0, 0.0)));
    assert!(!up.contains(v3(0.0, 0.0, -0.5)));
    assert!(!up.is_empty());

    let inverted = UpSimplex3::<S, f32> {
        lo: v3(0.0, 0.0, 0.0),
        sum_hi: -1.0,
    };
    assert!(inverted.is_empty());
}

#[test]
fn from_bounds_circumscribes_the_box() {
    let up = UpSimplex3::<S, f32>::from_bounds(&unit_cube());
    assert_eq!(arr(up.lo), [0.0; 3]);
    assert_eq!(up.sum_hi, 3.0);

    let down = DownSimplex3::<S, f32>::from_bounds(&unit_cube());
    assert_eq!(arr(down.hi), [1.0; 3]);
    assert_eq!(down.sum_lo, 0.0);

    for c in unit_cube().vertices() {
        assert!(up.contains(c));
        assert!(down.contains(c));
    }

    // Looseness: outside the box, inside the simplex.
    assert!(up.contains(v3(1.5, 1.5, 0.0)));
    assert!(!unit_cube().contains(v3(1.5, 1.5, 0.0)));

    // The AABO from the box IS the box.
    let aabo = Aabo3::<S, f32>::from_bounds(unit_cube());
    assert_eq!((aabo.sum_lo, aabo.sum_hi), (0.0, 3.0));
    assert!(!aabo.contains(v3(1.5, 1.5, 0.0)));
}

#[test]
fn simplex_overlap_rejects_on_any_axis_or_the_diagonal() {
    let object = UpSimplex3::<S, f32>::from_bounds(&unit_cube());

    // [2,3]^3: sum_lo 6 > sum_hi 3, the diagonal rejects.
    let far = DownSimplex3::<S, f32>::from_bounds(&Bounds3::<S, f32>::new(v3(2.0, 2.0, 2.0), v3(3.0, 3.0, 3.0)));
    assert!(!object.overlaps(&far));
    assert!(!far.overlaps(&object));

    // [-3,-2]^3: lo_x 0 > hi_x -2 rejects.
    let behind = DownSimplex3::<S, f32>::from_bounds(&Bounds3::<S, f32>::new(v3(-3.0, -3.0, -3.0), v3(-2.0, -2.0, -2.0)));
    assert!(!object.overlaps(&behind));

    // [0.5,1.5]^3: overlapping.
    let near = DownSimplex3::<S, f32>::from_bounds(&Bounds3::<S, f32>::new(v3(0.5, 0.5, 0.5), v3(1.5, 1.5, 1.5)));
    assert!(object.overlaps(&near));

    // [1,2]^3 has sum_lo 3 == sum_hi: touching counts.
    let touching = DownSimplex3::<S, f32>::from_bounds(&Bounds3::<S, f32>::new(v3(1.0, 1.0, 1.0), v3(2.0, 2.0, 2.0)));
    assert!(object.overlaps(&touching));
}

#[test]
fn a_bare_simplex_is_looser_than_the_box_and_the_aabo_is_not() {
    let object = unit_cube();
    let query = Bounds3::<S, f32>::new(v3(1.1, -0.5, -0.5), v3(1.5, 0.5, 0.5));
    assert!(!object.overlaps(&query));

    let up = UpSimplex3::<S, f32>::from_bounds(&object);
    let down = DownSimplex3::<S, f32>::from_bounds(&query);
    assert!(up.contains(v3(1.2, 0.0, 0.0)));
    assert!(down.contains(v3(1.2, 0.0, 0.0)));
    assert!(up.overlaps(&down));

    assert!(!Aabo3::<S, f32>::from_bounds(object).overlaps(&Aabo3::<S, f32>::from_bounds(query)));
}

#[test]
fn aabo_cuts_corners_and_separates_what_the_box_cannot() {
    // Three axis points: box [0,1]^3, diagonal slab [1,1].
    let aabo: Aabo3<S, f32> = [v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0)].into_iter().collect();
    assert_eq!(aabo.bounds, unit_cube());
    assert_eq!((aabo.sum_lo, aabo.sum_hi), (1.0, 1.0));

    let third = 1.0 / 3.0;
    assert!(aabo.contains(v3(third, third, third)));
    assert!(!aabo.contains(v3(0.0, 0.0, 0.0)));
    assert!(!aabo.contains(v3(1.0, 1.0, 1.0)));

    // Two corner tetrahedra of one cube: same box, slabs [0,1] and [2,3].
    let a: Aabo3<S, f32> = origin_corner_tetra().into_iter().collect();
    let b: Aabo3<S, f32> = far_corner_tetra().into_iter().collect();
    assert_eq!((a.sum_lo, a.sum_hi), (0.0, 1.0));
    assert_eq!((b.sum_lo, b.sum_hi), (2.0, 3.0));

    assert!(a.bounds.overlaps(&b.bounds));
    assert!(!a.overlaps(&b));
    assert!(!a.up().overlaps(&b.down()));
    assert!(a.down().overlaps(&b.up()));

    let u = a.union(b);
    assert_eq!(u, Aabo3::<S, f32>::from_bounds(unit_cube()));
    assert_eq!(Aabo3::<S, f32>::union_all([a, b]), u);
}

/// The two layouts are independent implementations, so agreement is evidence
/// about both.
#[test]
fn layouts_agree() {
    use thermite_geometry::soa::prim::{self as soa, Point};

    type L = thermite::Vector<f32>;

    let pt = |p: V3| {
        let a = arr(p);
        Point::<L, 3>::new([L::splat(a[0]), L::splat(a[1]), L::splat(a[2])])
    };

    let object_pts = [v3(0.2, -1.0, 0.7), v3(1.4, 0.3, -0.2), v3(-0.6, 0.9, 1.1)];
    let probes = [
        v3(0.0, 0.0, 0.0),
        v3(0.5, 0.5, 0.5),
        v3(1.4, 0.9, 1.1),
        v3(-0.6, -1.0, -0.2),
        v3(2.0, 2.0, 2.0),
        v3(0.3, 0.1, 0.9),
    ];

    let aos_up: UpSimplex3<S, f32> = object_pts.into_iter().collect();
    let soa_up: soa::UpSimplex<L, 3> = object_pts.into_iter().map(pt).collect();
    let aos_aabo: Aabo3<S, f32> = object_pts.into_iter().collect();
    let soa_aabo: soa::Aabo<L, 3> = object_pts.into_iter().map(pt).collect();

    assert_eq!(arr(aos_up.lo), soa_up.lo.map(|x| x.extract::<0>()));
    assert_eq!(aos_up.sum_hi, soa_up.sum_hi.extract::<0>());

    for p in probes {
        assert_eq!(aos_up.contains(p), soa_up.contains(pt(p)).all(), "up.contains {:?}", arr(p));
        assert_eq!(aos_aabo.contains(p), soa_aabo.contains(pt(p)).all(), "aabo.contains {:?}", arr(p));

        // Each probe as a degenerate query against the object.
        let q = DownSimplex3::<S, f32>::from_point(p);
        let sq = soa::DownSimplex::from_point(pt(p));
        assert_eq!(aos_up.overlaps(&q), soa_up.overlaps(&sq).all(), "overlaps {:?}", arr(p));
    }
}

#[test]
fn expand_is_the_cube_minkowski_sum() {
    // { x,y,z >= 0, sum <= 3 } padded by 0.5 -> { x,y,z >= -0.5, sum <= 4.5 }.
    let up = UpSimplex3::<S, f32>::from_bounds(&unit_cube()).expand(0.5);
    assert_eq!(arr(up.lo), [-0.5; 3]);
    assert_eq!(up.sum_hi, 4.5);
    assert!(up.contains(v3(1.5, 1.5, 1.5)));
    assert!(!up.contains(v3(1.6, 1.5, 1.5)));

    let down = DownSimplex3::<S, f32>::from_bounds(&unit_cube()).expand(0.5);
    assert_eq!(arr(down.hi), [1.5; 3]);
    assert_eq!(down.sum_lo, -1.5);

    let aabo = Aabo3::<S, f32>::from_bounds(unit_cube()).expand(0.5);
    assert_eq!(aabo.bounds, unit_cube().expand(0.5));
    assert_eq!((aabo.sum_lo, aabo.sum_hi), (-1.5, 4.5));

    // Point query at (2, 2, 2): radius 1 reaches the corner (1, 1, 1) exactly,
    // radius 0.5 does not.
    let object = UpSimplex3::<S, f32>::from_bounds(&unit_cube());
    let q = DownSimplex3::<S, f32>::from_point(v3(2.0, 2.0, 2.0));
    assert!(!object.overlaps(&q.expand(0.5)));
    assert!(object.overlaps(&q.expand(1.0)));
}
