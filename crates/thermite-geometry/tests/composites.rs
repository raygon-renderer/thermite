//! Everything in the crate is bounded on `FloatVector`, so the composite
//! number types plug in unchanged: `Dual` turns a transform chain into its
//! derivative, `Compensated` runs it in double-double. These tests turn that
//! from a hope into a claim.

use thermite::{math::TranscendentalMath, prelude::*};
use thermite_compensated::Compensated;
use thermite_dual::AutoDiff;
use thermite_geometry::soa::prim::{Point, Transform, Vector as GVector};

type V = thermite::Vector<f64>;

/// The y coordinate of (1, 0, 0) rotated about z by `angle`: sin(angle).
fn rotated_y<W: FloatVector + TranscendentalMath>(angle: W) -> W {
    let axis = GVector::new([W::ZERO, W::ZERO, W::ONE]);
    let p = Point::new([W::ONE, W::ZERO, W::ZERO]);

    Transform::<W>::rotate_raw(axis, angle).transform_point(p)[1]
}

#[test]
fn dual_differentiates_a_rotation() {
    let angle = 0.7_f64;
    let r = rotated_y.ad([V::splat(angle)]);

    // d/dθ sin θ = cos θ.
    assert!((r.re.extract::<0>() - angle.sin()).abs() < 1e-15, "value {}", r.re.extract::<0>());
    assert!(
        (r.dual[0].extract::<0>() - angle.cos()).abs() < 1e-14,
        "derivative {}",
        r.dual[0].extract::<0>()
    );
}

/// Forward then inverse through a scale-and-translate chain, and the distance
/// back to the start.
fn round_trip_error<W: FloatVector>(scale: [W; 3], delta: [W; 3], p: [W; 3]) -> W {
    let t = Transform::<W>::scale(GVector::new(scale)) * Transform::<W>::translate(GVector::new(delta));
    let p = Point::new(p);

    let q = t.invert().transform_point(t.transform_point(p));

    let d = q - p;

    d[0].abs() + d[1].abs() + d[2].abs()
}

#[test]
fn compensated_round_trips_at_double_double_precision() {
    // Scales and offsets chosen to be inexact in binary, so plain f64 pays
    // rounding on every multiply and the inverse's reciprocals.
    let scale = [0.1, 0.7, 1.3];
    let delta = [0.3, -0.9, 2.1];
    let p = [1.1, -2.2, 3.3];

    let c = |x: f64| Compensated::new(V::splat(x));
    let err_dd = round_trip_error(scale.map(c), delta.map(c), p.map(c)).value().extract::<0>();

    let s = |x: f64| V::splat(x);
    let err_f64 = round_trip_error(scale.map(s), delta.map(s), p.map(s)).extract::<0>();

    // Double-double carries ~106 bits: on values of magnitude ~1 the residual
    // sits near 1e-32, and 1e-28 leaves four orders of slack. Plain f64 lands
    // near 1e-16.
    assert!(err_dd < 1e-28, "double-double residual {err_dd:e}");
    assert!(err_dd < err_f64, "double-double {err_dd:e} should beat f64 {err_f64:e}");
}
