# thermite-geometry

Geometric primitives on the float-vector traits. Everything lives under the
`soa` module (structure-of-arrays): each component is a separate SIMD vector, so
`Vector3<f32x8>` holds x/y/z of **8 points** at once. The `aos` module is the
counterpart -- one object per register, lanes are the components, predicates
return `bool` -- see the AoS section at the end.

```rust
use thermite::prelude::*;
use thermite_geometry::soa::prim::{Vector3, Point3, Ray3, Bounds3, Matrix4x4, Quaternion, Transform, TangentFrame};
use thermite_geometry::soa::prim::vector::VectorOps as _;   // dot/normalize/... live on this trait
use thermite_geometry::soa::prim::ray::RayOps as _;         // intersects_aabb/... live on this trait
```

**One object per lane.** A `Bounds<f32x8, 3>` is eight independent boxes, not one
box of eight-wide coordinates. So every predicate returns a `V::Mask` (one answer
per lane), never a `bool`, and there is no branching on data anywhere in the
crate -- the AoS originals' `if`/`panic!` paths are all mask `select`s here.
Degenerate lanes stay finite rather than trapping: `try_normalize` gives zero,
`try_invert`/`try_new` hand back a validity mask, and a collapsed ray direction
reports length 0 instead of panicking.

## Core types (`src/soa/prim/`)

```rust
pub struct Vector<V: FloatVector, const N: usize>(pub [V; N]);   // direction/displacement
pub struct Point<V: FloatVector, const N: usize>(pub [V; N]);    // position (affine)
pub struct Ray<V: FloatVector, const N: usize>   { pub origin, pub direction }
pub struct Bounds<V: FloatVector, const N: usize>(pub [[V; 2]; N]);      // [min,max] per axis (AABB)
pub struct Matrix<V: FloatVector, const C, const R>(pub [[V; R]; C]);    // column-major: C columns of R rows
pub struct Quaternion<V: FloatVector>(pub [V; 4]);                       // [x, y, z, w], w scalar
pub struct Transform<V: FloatVector> { pub forward, pub inverse }        // paired 4x4s
pub struct TangentFrame<V: FloatVector> { pub normal, pub tangent, pub bitangent }
pub struct RayError<V: FloatVector, const N: usize> { pub pos, pub dir }  // conservative FP error bounds
```

Aliases: `Vector2/3/4`, `Point2/3/4`, `Ray2/3/4`, `Bounds2/3/4`, `Matrix2x2/3x3/4x4`.

## Operations

```rust
// Vector -- full arithmetic: + - * / (by Self or by scalar V), Neg, and every *Assign form
Vector3::splat(v)  Vector3::new([x,y,z])  Vector3::basis::<I>()  Vector3::ZERO/ONE
a.min(b)  a.max(b)  a.clamp(lo,hi)  a.abs()  a.signum()  a.mix(b, t)   // mix == lerp
a.cross(b)         // 2D: scalar perp-dot; 3D: Vector3.   2D also has a.perp()
a.mul_adde(scalar, acc)  a.nmul_adde(scalar, acc)
a.is_finite() -> V::Mask   a.is_nan() -> V::Mask
// VectorOps trait (import it): each also has a `_p::<Policy>` form
a.dot(&b)  a.norm_sqr()  a.l2_norm()  a.l1_norm()  a.linf_norm()
a.normalize()  a.normalize_norm() -> (Self, V)  a.try_normalize()  a.approx_reciprocal()  a.reciprocal_exact()
a.project_onto(&b)  a.reject_from(&b)          // VectorOps, any N
a.angle_between(&b)  a.angle_between_p::<P>(&b)   // any N, method-level bound V: RealMathWithPolicy
    // ^ atan2(|a x b|, a.b): no normalization needed, stable near parallel (acos(dot) loses ~half its
    //   digits there). Const-N ladder: perp-dot at N=2, cross at N=3, Kahan's form at N>=4 (4 norms,
    //   ~1.9x the cross form, measured, which is why it is not used at low N).

// Point (affine algebra)
point + vector -> Point    point - point -> Vector    point - vector -> Point   (+ AddAssign/SubAssign)
p.min(q)  p.max(q)  p.mix(q, t)  p.midpoint(q)  p.distance(q)  p.distance_sqr(q)

// Bounds (AABB)
Bounds3::EMPTY      // min=+inf, max=-inf: the identity for UNION -- start folds here
Bounds3::UNIVERSE   // min=-inf, max=+inf: the identity for INTERSECTION
Bounds3::from_corners(min, max)  Bounds3::from_point(p)  Bounds3::symmetric(half)
b | other   b |= point   b.union(o)  b.union_point(p)      // union
b & other   b.intersection(o)                              // intersection (may invert -> is_empty)
points.into_iter().collect::<Bounds3<V>>()                 // FromIterator<Point> and <Bounds>
b.contains(p) / b.contains_bounds(&o) / b.overlaps(&o) / b.is_empty()   // -> V::Mask
b.diagonal()  b.centroid()  b.volume()  b.surface_area()   // surface_area = the SAH cost metric
b.max_extent_axis() -> V::Unsigned      // per-lane split axis for a BVH
b.offset(p)          // normalized [0,1] coords -- what a Morton/Hilbert code is built from
b.closest_point(p)  b.distance_sqr(p)  b.bounding_sphere() -> (Point, V)
b.expand(amount)  b.expand_axes(v)  b.min_point()  b.max_point()  b.vertex(i)
b.vertices()         // [Point; 4] in 2D, [Point; 8] in 3D (BoxCorners<N> trait; only N = 2, 3)
b.union_all(iter)  b.transform(&m4)   // same as collect::<Bounds>() / m4.transform_bounds(&b); AoS-parity spellings

// Bounding simplex + AABO (src/soa/prim/simplex.rs; McNett 2026). N+1 half-spaces on
// axes {x_0..x_{N-1}, -(sum)} instead of the box's 2N. Object side stores an UpSimplex
// { x_i >= lo_i, sum <= sum_hi }; query side a DownSimplex { x_i <= hi_i, sum >= sum_lo }.
UpSimplex3::EMPTY / from_point(p) / from_bounds(&b) / union / union_point / collect()
up.overlaps(&down) -> V::Mask       // N+1 compares; conservative, exact in 2D; EMPTY never overlaps
up.contains(p)  up.is_empty()       // DownSimplex mirrors all of the above
up.expand(r)                        // cube Minkowski pad: axes by r, diagonal by N*r (conservative for a ball)
Aabo3 { bounds, sum: [lo, hi] }     // box with its two extreme corners cut = up ∩ down; never looser than the box
Aabo3::from_bounds(b)               // == the box (diagonals through its corners); fit from POINTS to gain tightness
a.up() / a.down()                   // the two halves: test a.up().overlaps(&b.down()) first, full a.overlaps(&b) on survivors
// from_bounds on a bare simplex is LOOSE (unit cube -> tetrahedron of volume 4.5); fit from points.
// AoS twins: aos::{UpSimplex3, DownSimplex3, Aabo3}<S, E> - same methods, bool predicates,
// union_all instead of FromIterator<Self> (coherence, as Bounds3).

// Matrix -- column-major (matrix[c][r])
Matrix::<V,N,N>::IDENTITY   m.transpose()  m.trace()  Matrix::from_diagonal(d)  m.is_identity(tol)
m.determinant()   m.invert()   m.try_invert() -> (Self, V::Mask)
    // ^ one generic method, specialized by a const-N ladder: closed forms at 2x2 (6 ops),
    //   3x3 (three cross products), 4x4 (branch-free Laplace adjugate); Gauss-Jordan with
    //   lane-wise partial pivoting beyond. Singular lanes -> inf/NaN; try_invert reports them.
// 4x4 only:
m.transform_point(p)     // w = 1: translation APPLIES        (also `m * point`)
m.transform_vector(v)    // w = 0: translation does NOT apply
m.project_point(p)       // full projective, with the w-divide
m.transform_bounds(&b)   // union of the 8 transformed corners (also `m * bounds`)
m.linear() -> Matrix3x3  m.translation() -> Vector3
Matrix4x4::from_translation/from_scale/from_basis/from_axis_angle/perspective/orthographic
// conservative float-error bounds (PBRT ch. 3.9), for watertight self-intersection offsets:
gamma::<V>(n)   m.transform_point_with_error(p) -> (Point, Vector)   m.transform_vector_with_error(v)
m.transform_point_propagate_error(p, e)

// Quaternion
Quaternion::IDENTITY  ::new(x,y,z,w)  ::from_axis_angle(axis_angle)  ::from_axis_angle_raw(axis, angle)
::from_euler(yaw,pitch,roll)  ::from_rotation_arc(a, b)  ::look_at(origin, target)  ::from_matrix(&m)
q.to_matrix()  q.rotate_vector(v)  q.transform_point(p)  q.slerp(other, t)   // slerp takes the shortest arc
q.dot/norm/norm_sqr/normalize/try_normalize/conjugate/inverse/is_finite;  q * q (Hamilton), + - Neg, * V

// Transform -- keeps forward AND inverse so the hot path never inverts
Transform::IDENTITY  ::from_raw(f, i)  ::new(f)  ::try_new(f) -> (Self, V::Mask)  ::new_inverse(i)
::translate(v)  ::scale(v)  ::rotate(axis_angle)  ::rotate_raw(axis, angle)  ::from_quaternion(q)
::look_at(origin, target, up)  ::look_at_dir(origin, dir, up)  ::ortho(near, far)  ::perspective(fov, n, f)
t.invert()   // free: just swaps the pair
t.transform_point/transform_vector/transform_bounds/transform_axis/is_identity(tol)
t.transform_normal(n)   // inverse-transpose -- a normal does NOT transform like a direction
t.reverse_transform_normal(n)
t1 * t2   // composition; the inverse composes in reverse order
// The constructors with a known closed-form inverse (translate/scale/rotate/ortho/perspective/
// look_at/from_quaternion) supply it directly and never call invert().

// TangentFrame -- branchless Frisvad/Duff (JCGT 2017) orthonormal basis
TangentFrame::new(unit_normal)          // arbitrary tangent; stable at both poles
TangentFrame::partial(normal, tangent)  // uses a mesh tangent, falls back where it is degenerate
f.to_world(local)  f.to_local(world)    // shading space has +Z = normal
f.to_transform()                        // orthonormal, so the inverse is the transpose

// Ray
Ray::new(origin, direction)   r.at(t)   r.move_to(t)   r.inv_direction()   -r
r.intersects_aabb(&aabb, &inv_dir) -> (t_min, t_max)                 // slab test
r.intersects_aabb_mask(&aabb, &inv_dir) -> (t_min, t_max, V::Mask)   // ... plus the hit mask
// t_max carries a 4-ulp widening (jcgt.org/published/0002/02/02) so thin boxes are not missed.
r.transform(&m)                       // plain map; PRESERVES the t parameterization
r.transform_normalized(&m) -> (Self, V)   // renormalizes, returns |M d| so you can rescale your own t
r.transform_with_error(&m) / r.transform_propagate_error(&m, e) -> (Self, RayError)
// AoS <-> SoA: Vector/Point/Ray have load_interleaved/store_interleaved (NEON LD3/ST3).
```

Algorithms live in `src/soa/algo/` (currently 2D only: `point_on_ellipse`).

For single-object 3D/4D matrix and quaternion math (one object per *register*),
the core `LinAlg3Vector`/`LinAlg4Vector` traits are often the better tool -- see
[vector-api.md](vector-api.md) section 11. They are also what a future `aos`
module would be built on.

`thermite-sdf` is built on these types ([sdf.md](sdf.md)).

## AoS layout (`src/aos/`)

One object per register; the lanes are the components. Shape types are generic
over the register `V` and dimension `D` = lane count (`aos::AosVector<D>`,
impl'd for every 2-lane float register and every `LinAlg3Vector` with 3 lanes,
so `f32x3` AND the padded `f32x3A` both work at `D = 3`). One body per type
serves 2D and 3D; `Matrix4`/`Quaternion`/`Transform`/`TangentFrame` are 3D-only.

```rust
use thermite_geometry::aos::{AosFloat, Bounds, Bounds3, Bounds2, Ray3, Ray2, UpSimplex3, Aabo2,
                             VectorExt as _, Vector3Ext as _, PointExt as _};
type S = thermite::backend::x86_v3::X86V3;
type V3 = <f32 as AosFloat<S>>::V3;          // S::f32x3;  V2 likewise = S::f32x2
// aliases: Bounds3<S, E> = Bounds<V3<S, E>, 3>, Bounds2<S, E> = Bounds<V2<S, E>, 2>; same for
// Ray/RayError/UpSimplex/DownSimplex/Aabo. Inference cannot see through the alias's projection:
Bounds3::<S, f32>::new(min, max)             // name S, E ...
Bounds::new(min, max)                        // ... or use the generic type, V infers from args
b.volume()  b.surface_area()  b.vertices()   // area/perimeter in 2D; vertices() -> [V; 4] or [V; 8]
b.intersect_ray(origin, ray.inv_direction()) -> Option<(E, E)>   // any D
b.transform(&m)  ray.transform(&m)           // 3D only, (S, E) inferred from the Matrix4
v.dot(w)  v.hsum()  v.hmin()  v.hmax()       // AosVector reductions (dot3/sum_elements3 at D = 3)
v.norm()  v.normalize()  v.reflect(n)  v.l1_norm_h()  v.linf_norm_h()   // VectorExt, any D
v.project_onto(w)  v.reject_from(w)  v.lerp(w, t)  V::basis::<I>()       // VectorExt / AosVector, any D
v.angle_between(w)  v.angle_between_p::<P>(w)  v.cross_norm(w)          // VectorExt/AosVector, any D
v.refract_checked(n, eta)                                                // Vector3Ext, 3D only
v.perp()  v.perp_dot(w)                                                  // Vector2Ext, 2D only (perp_dot = SoA 2D cross)
b * v  b *= v  Bounds::empty()   m4 / s  -m4   q / s                      // operators mirroring the SoA side
// Functional parity with SoA is maintained (audit 2026-09-17); only spellings differ (new vs from_corners,
// norm vs l2_norm, new -> Option vs try_new -> Mask, invert -> Option vs try_invert -> Mask).
// FromIterator takes POINTS only; fold streams of bounds with union_all (coherence: V is a
// type parameter, so BitOr<V> and FromIterator<Self> cannot both exist).
```
