use generic_array::{GenericArray, typenum};

use crate::{
    Vector,
    divider::Denominator,
    register::{Element, IntegerRegister, Lanes, Register},
    vector::{GenericVector as _, VectorWithRegister as _},
};

/// Precomputed multipliers and shifts for branchless vectorized division
pub struct VectorDivider<R: Register> {
    pub multipliers: Vector<R>,
    pub shifts: Vector<R>,
}

#[thermite_macros::no_panic_all(crate)]
impl<R: Register> Clone for VectorDivider<R> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<R: Register> Copy for VectorDivider<R> {}

#[thermite_macros::no_panic_all(crate)]
impl<R: IntegerRegister> VectorDivider<R>
where
    R::Element: Denominator,
{
    #[may_panic]
    #[inline]
    pub fn new(divisor: Vector<R>) -> Self {
        Self::try_new(divisor).unwrap()
    }

    #[inline]
    pub fn try_new(divisor: Vector<R>) -> Result<Self, super::UnsupportedDivisor> {
        let mut multipliers = GenericArray::default();
        let mut shifts = GenericArray::default();

        for ((m, s), d) in multipliers.iter_mut().zip(shifts.iter_mut()).zip(divisor.as_slice()) {
            // A zero lane is fine here: its branchfree constants divide to 0, the same
            // `x / 0 == 0` as the SIMD `/`. Only the scalar `try_` constructors reject 0.
            let divisor = if *d == <R::Element as Element>::ZERO {
                d.to_branchfree_divider()
            } else {
                d.try_to_branchfree_divider()?
            };

            *m = divisor.multiplier();
            *s = Element::from_i8(divisor.shift() as i8);
        }

        Ok(VectorDivider {
            multipliers: Vector(R::new(multipliers)),
            shifts: Vector(R::new(shifts)),
        })
    }
}
