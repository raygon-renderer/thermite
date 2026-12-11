//! Shared vector machinery: the small DFTs that run _across registers_, and the lane
//! transpose that joins them to memory.
//!
//! This is the vector vocabulary the algorithms are written against: a thin layer over
//! `FloatVector`, written once instead of once per ISA.
//!
//! # The insight that makes the "hard" SIMD stages easy
//!
//! The sub-register stages look like the hard problem of a SIMD FFT, because the butterfly
//! partners fall inside one register. In the _Stockham_ formulation they do not.
//! The first stage reads `src[p + j*m]` for `j in 0..r`, so vectorizing over `p` puts those
//! `r` inputs in `r` **separate registers** (each holding `LANES` different `p` values).
//! An `r`-point DFT there is ordinary vertical complex arithmetic between registers: no
//! shuffles, no horizontal adds, nothing.
//!
//! The shuffle appears only in the _write_: `dst[r*p + j]`, which for `LANES` consecutive
//! `p` is an `r`-way lane interleave. That is a `transpose`, built from `interleave`, which
//! the backends already lower to `unpck`/`zip` (an `ST4` on NEON).
//!
//! So there is no shuffle network to hand-write per (LANES, radix) pair. There is one
//! `r`-point DFT (vertical) and one transpose (structural).

use thermite::prelude::*;
use thermite_complex::prelude::ComplexVector;

use crate::Direction;

/// The `+/- i` rotation. `-i * z` forward, `+i * z` inverse.
///
/// **Never a complex multiply.** Multiplying by `i` is a component swap plus a sign flip,
/// and a sign flip is an `xor` with the sign mask. Hence `mul_sign`, which multiplies
/// _sign bits_. Two `xorps`, and the asm gate proves it stays that way.
#[inline(always)]
pub fn rotate<C: ComplexVector>(z: C, sign: C::Real, neg_sign: C::Real) -> C {
    C::from_parts(z.im().mul_sign(sign), z.re().mul_sign(neg_sign))
}

/// The `+/-1` sign pair the rotation needs, hoisted out of the loops.
#[inline(always)]
pub fn rotation_signs<C: ComplexVector>(dir: Direction) -> (C::Real, C::Real) {
    let one = <C::Real as NumericVector>::ONE;

    match dir {
        Direction::Forward => (one, -one),
        Direction::Inverse => (-one, one),
    }
}

/// Transpose `R` registers of `R` lanes: `out[j].lane(l) == input[l].lane(j)`.
///
/// Built from `log2(R)` rounds of `interleave`, which the backends lower to
/// `unpck`/`zip`-class instructions. Round `k` pairs element `i` with element `i + R/2`
/// and writes the two results adjacently, the classic perfect-shuffle network.
///
/// **Superseded in the hot paths** by `deinterleave_radix_by::<R, 1>` (the same square
/// transpose as a core primitive), which has native backend sequences the network lacks
/// (far fewer cross-lane permutes on f32x8, and a native 4x4 on f64x4). The prologue and
/// `fused_square` use the primitive. This network is kept as the portable
/// reference implementation and the asm-probe baseline (`__asm_probe_transpose8`).
macro_rules! impl_transpose {
    ($name:ident, $r:literal, $rounds:literal) => {
        /// See [`transpose`](self).
        #[inline(always)]
        pub fn $name<V: GenericVector>(mut rows: [V; $r]) -> [V; $r] {
            let mut out = [rows[0]; $r];

            let mut round = 0;
            while round < $rounds {
                let half = $r / 2;

                let mut i = 0;
                while i < half {
                    let (lo, hi) = rows[i].interleave(rows[i + half]);

                    out[2 * i] = lo;
                    out[2 * i + 1] = hi;

                    i += 1;
                }

                rows = out;
                round += 1;
            }

            out
        }
    };
}

impl_transpose!(transpose2, 2, 1);
impl_transpose!(transpose4, 4, 2);
impl_transpose!(transpose8, 8, 3);
impl_transpose!(transpose16, 16, 4);

#[cfg(test)]
mod tests {
    use super::*;

    use thermite::backend::x86_v3::X86V3;
    use thermite::simd::Simd;

    /// The transpose network must actually transpose.
    #[test]
    fn transpose_is_a_transpose() {
        type V8 = Vector<<X86V3 as Simd>::f32x8>;

        // rows[i].lane(j) = i * 8 + j
        let mut rows = [V8::default(); 8];

        for (i, row) in rows.iter_mut().enumerate() {
            let mut values = [0.0f32; 8];

            for (j, v) in values.iter_mut().enumerate() {
                *v = (i * 8 + j) as f32;
            }

            *row = V8::new(values);
        }

        let out = transpose8(rows);

        for (j, col) in out.iter().enumerate() {
            let got = col.into_array();

            for (i, &v) in got.iter().enumerate() {
                assert_eq!(v, (i * 8 + j) as f32, "transpose8: out[{j}].lane({i})");
            }
        }
    }
}
