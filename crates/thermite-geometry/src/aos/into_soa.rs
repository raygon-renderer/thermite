//! `IntoVector` from the AoS types to their SoA counterparts: one object, broadcast.
//!
//! Component `k` of the AoS value fills SoA component `k` in every lane, so every lane
//! holds the same object and `IS_VECTOR` is `false`. Only the `D` real components of a
//! register are read, never the pad lane of a padded 3-lane register. Gathering many
//! AoS values into the lanes of one SoA value is a different operation (see the
//! `load_interleaved` constructors).

use thermite::{
    into_vector::IntoVector,
    register::Register,
    simd::Simd3Vectors,
    vector::{FloatVector, GenericVector},
};

use super::{
    Aabo, AosFloat, AosVector, Bounds, DownSimplex, Matrix4, Quaternion, Ray, RayError, TangentFrame, Transform,
    UpSimplex, V3, V4,
};
use crate::soa::prim as soa;

/// Each component `0..N` of the register `a` broadcast to every lane of its own `W`.
#[inline(always)]
#[thermite::no_panic]
fn broadcast_components<A: GenericVector, W: FloatVector<Element = A::Element>, const N: usize>(a: A) -> [W; N] {
    let mut out = [W::ZERO; N];
    let mut i = 0;
    while i < N {
        out[i] = W::splat(a.extractv(i));
        i += 1;
    }
    out
}

/// A register as an SoA point: the register is a bare position.
#[thermite::no_panic_all]
impl<R: Register, W: FloatVector<Element = <thermite::Vector<R> as GenericVector>::Element>, const N: usize>
    IntoVector<soa::Point<W, N>> for thermite::Vector<R>
where
    thermite::Vector<R>: AosVector<N>,
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Point<W, N> {
        soa::Point(broadcast_components(self))
    }
}

/// A register as an SoA vector: the register is a bare direction.
#[thermite::no_panic_all]
impl<R: Register, W: FloatVector<Element = <thermite::Vector<R> as GenericVector>::Element>, const N: usize>
    IntoVector<soa::Vector<W, N>> for thermite::Vector<R>
where
    thermite::Vector<R>: AosVector<N>,
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Vector<W, N> {
        soa::Vector(broadcast_components(self))
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize> IntoVector<soa::Ray<W, D>> for Ray<V, D> {
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Ray<W, D> {
        soa::Ray {
            origin: soa::Point(broadcast_components(self.origin)),
            direction: soa::Vector(broadcast_components(self.direction)),
        }
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize> IntoVector<soa::RayError<W, D>>
    for RayError<V, D>
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::RayError<W, D> {
        soa::RayError {
            pos: soa::Vector(broadcast_components(self.pos)),
            dir: soa::Vector(broadcast_components(self.dir)),
        }
    }
}

/// `[axis][min, max]` from the AoS `min`/`max` registers.
#[inline(always)]
#[thermite::no_panic]
fn bounds_to_soa<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize>(
    b: &Bounds<V, D>,
) -> soa::Bounds<W, D> {
    let lo: [W; D] = broadcast_components(b.min);
    let hi: [W; D] = broadcast_components(b.max);
    let mut out = [[W::ZERO; 2]; D];
    let mut i = 0;
    while i < D {
        out[i] = [lo[i], hi[i]];
        i += 1;
    }
    soa::Bounds(out)
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize> IntoVector<soa::Bounds<W, D>>
    for Bounds<V, D>
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Bounds<W, D> {
        bounds_to_soa(&self)
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize> IntoVector<soa::UpSimplex<W, D>>
    for UpSimplex<V, D>
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::UpSimplex<W, D> {
        soa::UpSimplex {
            lo: broadcast_components(self.lo),
            sum_hi: W::splat(self.sum_hi),
        }
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize> IntoVector<soa::DownSimplex<W, D>>
    for DownSimplex<V, D>
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::DownSimplex<W, D> {
        soa::DownSimplex {
            hi: broadcast_components(self.hi),
            sum_lo: W::splat(self.sum_lo),
        }
    }
}

#[thermite::no_panic_all]
impl<V: AosVector<D>, W: FloatVector<Element = V::Element>, const D: usize> IntoVector<soa::Aabo<W, D>> for Aabo<V, D> {
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Aabo<W, D> {
        soa::Aabo {
            bounds: bounds_to_soa(&self.bounds),
            sum: [W::splat(self.sum_lo), W::splat(self.sum_hi)],
        }
    }
}

#[thermite::no_panic_all]
impl<S: Simd3Vectors, E: AosFloat<S>, W: FloatVector<Element = E>> IntoVector<soa::Quaternion<W>> for Quaternion<S, E> {
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Quaternion<W> {
        soa::Quaternion(broadcast_components(self.0))
    }
}

/// Column `c`, row `r` of the AoS matrix is `[c][r]` of the SoA one.
#[inline(always)]
#[thermite::no_panic]
fn matrix_to_soa<S: Simd3Vectors, E: AosFloat<S>, W: FloatVector<Element = E>>(m: &Matrix4<S, E>) -> soa::Matrix<W, 4, 4> {
    let mut out = [[W::ZERO; 4]; 4];
    let mut c = 0;
    while c < 4 {
        out[c] = broadcast_components::<V4<S, E>, W, 4>(m.0[c]);
        c += 1;
    }
    soa::Matrix(out)
}

#[thermite::no_panic_all]
impl<S: Simd3Vectors, E: AosFloat<S>, W: FloatVector<Element = E>> IntoVector<soa::Matrix<W, 4, 4>> for Matrix4<S, E> {
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Matrix<W, 4, 4> {
        matrix_to_soa(&self)
    }
}

#[thermite::no_panic_all]
impl<S: Simd3Vectors, E: AosFloat<S>, W: FloatVector<Element = E>> IntoVector<soa::Transform<W>> for Transform<S, E> {
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::Transform<W> {
        soa::Transform {
            forward: matrix_to_soa(&self.forward),
            inverse: matrix_to_soa(&self.inverse),
        }
    }
}

#[thermite::no_panic_all]
impl<S: Simd3Vectors, E: AosFloat<S>, W: FloatVector<Element = E>> IntoVector<soa::TangentFrame<W>>
    for TangentFrame<S, E>
{
    const IS_VECTOR: bool = false;

    #[inline(always)]
    fn into_vector(self) -> soa::TangentFrame<W> {
        soa::TangentFrame {
            normal: soa::Vector(broadcast_components::<V3<S, E>, W, 3>(self.normal)),
            tangent: soa::Vector(broadcast_components::<V3<S, E>, W, 3>(self.tangent)),
            bitangent: soa::Vector(broadcast_components::<V3<S, E>, W, 3>(self.bitangent)),
        }
    }
}
