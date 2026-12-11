//! `IntoVector`: uniform storage broadcasts, varying storage passes through.

use thermite::prelude::*;
use thermite::simd::Simd;

use thermite::backend::scalar::Scalar;

type F64x4 = Vector<<Scalar as Simd>::f64x4>;
type F32x8 = Vector<<Scalar as Simd>::f32x8>;
type I32x8 = Vector<<Scalar as Simd>::i32x8>;

#[test]
fn uniform_broadcasts() {
    let a: F64x4 = 0.25f64.into_vector();
    assert_eq!(a.into_array().as_slice(), &[0.25; 4]);
    let b: F32x8 = (-3.5f32).into_vector();
    assert_eq!(b.into_array().as_slice(), &[-3.5; 8]);
    let c: Vector<f64> = 2.0f64.into_vector();
    assert_eq!(c.extract::<0>(), 2.0);
    let i: I32x8 = 7i32.into_vector();
    assert_eq!(i.into_array().as_slice(), &[7; 8]);
    assert!(!<f64 as IntoVector<F64x4>>::IS_VECTOR);
    assert!(!<i32 as IntoVector<I32x8>>::IS_VECTOR);
}

#[test]
fn varying_passes_through() {
    let v = F64x4::new([1.0, 2.0, 3.0, 4.0]);
    let w: F64x4 = v.into_vector();
    assert_eq!(w.into_array().as_slice(), &[1.0, 2.0, 3.0, 4.0]);
    assert!(<F64x4 as IntoVector<F64x4>>::IS_VECTOR);
    assert!(<Vector<f64> as IntoVector<Vector<f64>>>::IS_VECTOR);
}

/// Generic code takes either storage and only asks for lanes.
fn scaled<S: IntoVector<F64x4>>(radius: S, x: F64x4) -> F64x4 {
    radius.into_vector() * x
}

#[test]
fn generic_over_storage() {
    let x = F64x4::new([1.0, 2.0, 3.0, 4.0]);
    assert_eq!(scaled(2.0, x).into_array().as_slice(), &[2.0, 4.0, 6.0, 8.0]);
    let per_lane = F64x4::new([1.0, 0.5, 0.25, 0.0]);
    assert_eq!(scaled(per_lane, x).into_array().as_slice(), &[1.0, 1.0, 0.75, 0.0]);
}
