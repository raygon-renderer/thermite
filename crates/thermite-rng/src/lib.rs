#![cfg_attr(docsrs, feature(doc_cfg))]

use thermite::{prelude::*, register::Lanes, simd::FixedWidthSimd as FWS};

pub mod chacha;
pub mod distr;
mod layout;
pub mod philox;
pub mod squares;
pub mod xoshiro;

/// SIMD Random Number Generator trait.
///
/// Contains internal state suitable for generating `Width`-wide SIMD random numbers
/// using the SIMD backend `S`.
#[thermite::no_panic_all]
pub trait SimdRng<Width: Lanes, S: FWS<Width>> {
    fn reseed(&mut self, seed: Vector<<S as FWS<Width>>::u64xN>);

    #[inline(always)]
    fn next_u32(&mut self) -> Vector<<S as FWS<Width>>::u32xN> {
        // use higher bits in case there is low linear complexity in low bits
        (self.next_u64() >> 32).cast()
    }

    fn next_u64(&mut self) -> Vector<<S as FWS<Width>>::u64xN>;

    #[inline(always)]
    fn next_f32(&mut self) -> Vector<<S as FWS<Width>>::f32xN> {
        let bits = (self.next_u32() >> 9) | thermite::const_splat!(u32: 0x3F800000);

        Vector::<<S as FWS<Width>>::f32xN>::from_bits(bits) - Vector::ONE
    }

    #[inline(always)]
    fn next_f64(&mut self) -> Vector<<S as FWS<Width>>::f64xN> {
        let bits = (self.next_u64() >> 12) | thermite::const_splat!(u64: 0x3FF0000000000000);

        Vector::<<S as FWS<Width>>::f64xN>::from_bits(bits) - Vector::ONE
    }
}
