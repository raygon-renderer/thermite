use thermite::{math::SpatialMath, prelude::*};

use crate::soa::prim::{Point2, Vector, Vector2, vector::VectorOps};

/// Computes the point on the ellipse defined by the radii `e` that is closest
/// to the given point `p`.
///
/// Based on https://github.com/0xfaded/ellipse_demo/issues/1
#[inline(always)]
#[thermite::no_panic]
pub fn point_on_ellipse<V: FloatVector + SpatialMath>(p: Point2<V>, e: Vector2<V>) -> Point2<V> {
    let p_abs: Vector2<V> = p.abs().into();
    let ei = e.approx_reciprocal();
    let e2 = e * e;
    let ve = ei * Vector2::new([e2[0] - e2[1], e2[1] - e2[0]]);

    let mut t = Vector2::splat(V::FRAC_1_SQRT_2);

    // if V is a float vector with known bit size, we can determine a
    // max iteration count to avoid convergence checks.
    let precision = thermite::with_bits!([V::ZERO]: [V; 1] as fn(v: [W; _]) -> u32 {
        // determine max iterations based on float size, f32 -> 3, f64 -> 4
        size_of::<<W::Bits as GenericVector>::Element>().ilog2() + 1
    });

    // Other vectors test convergence, which is slow near the evolute, so it is
    // capped as well.
    const UNKNOWN_PRECISION_ITERS: u32 = 24;

    let max_iters = precision.unwrap_or(UNKNOWN_PRECISION_ITERS);

    let mut i = 0;

    loop {
        // Center of curvature at the current guess, and the offsets from it to
        // `p` and to the ellipse.
        let v = ve * t * t * t;
        let to_p = p_abs - v;
        let to_e = e * t - v;

        // `p` on the center of curvature names no direction, so keep the guess.
        let to_p = to_p.l1_norm().cmp_gt(V::ZERO).select(to_p, to_e);

        let u = to_p.normalize() * to_e.l2_norm();
        let w = ei * (v + u);
        let nt = w.clamp(Vector::ZERO, Vector::ONE).normalize();

        let step = (nt - t).l1_norm();

        t = nt;
        i += 1;

        if i >= max_iters || (precision.is_none() && step.cmp_lt(<V as FloatVector>::EPSILON).all()) {
            break;
        }
    }

    // Solved in the first quadrant, so put the signs of `p` back.
    let q = t * e;

    Point2::new([q[0].copysign(p[0]), q[1].copysign(p[1])])
}
