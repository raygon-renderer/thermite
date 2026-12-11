//! Polynomial evaluation shared by the f32 and f64 backends.
//!
//! NOTE: These use explicit loops because LLVM doesn't want to
//! unroll behind iterator machinery. The `iter().rev().skip(1)`
//! form is particularly bad. It peels one iteration and leaves
//! the rest as a runtime loop, even on a const-length array.
//! Use index loops instead.

use super::super::*;

/// The length an evaluator walks: the type's own when it has one, so it folds.
#[inline(always)]
fn poly_len<V: FloatVector, C: PolyCoeffs<V>>(coeffs: C) -> usize {
    if const { C::LEN > 0 } {
        C::LEN
    } else {
        coeffs.coeff_count()
    }
}

/// Plain Horner over any coefficient source.
///
/// The fallback arm of [`poly_internal`], and the body of the composite
/// `SpecializedCoreMath` defaults, which is why it asks only for [`FloatVector`]. Each step
/// is the source's own [`mul_add_coeff_unchecked`](PolyCoeffs::mul_add_coeff_unchecked), so primal
/// coefficients add through `mul_add_primal`. `REV` reads the coefficients
/// leading-term-first. The empty polynomial is `0`.
#[inline(always)]
pub fn horner<V, P, const REV: bool, C>(x: V, coeffs: C) -> V
where
    V: FloatVector,
    P: Policy,
    C: PolyCoeffs<V>,
{
    let n = poly_len(coeffs);

    if const { C::LEN == 0 } {
        if crate::unlikely(n == 0) {
            return V::ZERO;
        }
    }

    // SAFETY: every index below is in `0..n`, and `n > 0`.
    unsafe {
        if REV {
            let mut res = coeffs.coeff_unchecked(0);
            let mut i = 1;
            while i < n {
                res = coeffs.mul_add_coeff_unchecked::<P>(res, x, i);
                i += 1;
            }
            res
        } else {
            let mut res = coeffs.coeff_unchecked(n - 1);
            let mut i = n - 1;
            while i > 0 {
                i -= 1;
                res = coeffs.mul_add_coeff_unchecked::<P>(res, x, i);
            }
            res
        }
    }
}

/// The polynomial at `x`, behind the real-vector `poly`/`poly_rev` overrides in `ps.rs`/`pd.rs`.
///
/// Compensated Horner when the policy opts in. Plain Horner when unrolling is off, the
/// policy is `Best`+, or the ISA has no ILP. Otherwise the Estrin-style ILP lowering of
/// `fast_polynomial`. `REV` reads the coefficients leading-term-first.
///
/// Bounded on `FloatVectorWithBits` on purpose. Estrin and the compensated arm trade
/// extra operations for ILP or exact error terms, which only pays on real lanes. A
/// composite (`Complex`, `Dual`, `Compensated`) already saturates the ILP, and an
/// error-free transformation is not well posed on a type whose addition is more than one
/// rounding. Those take [`horner`] through the trait defaults.
#[inline(always)]
pub fn poly_internal<V, P, const REV: bool, C>(x: V, coeffs: C) -> V
where
    V: FloatVectorWithBits,
    P: Policy,
    C: PolyCoeffs<V>,
{
    // Opt-in only: no standard policy sets `use_compensation`.
    if const { P::POLICY.use_compensation } {
        return compensated_horner::<V, REV, C>(x, coeffs);
    }

    if const {
        !P::POLICY.unroll_loops
            || P::POLICY.precision.ge(PrecisionPolicy::Best)
            || !V::ISA.has_instruction_level_parallelism()
    } {
        // SPIR-V is terrible at unrolling loops like this, so we do it ourselves.
        #[cfg(all(feature = "spirv", target_arch = "spirv"))]
        {
            if const { C::LEN > 0 } {
                return unrolled_horner::<V, REV, C>(x, coeffs);
            }
        }

        return horner::<V, P, REV, C>(x, coeffs);
    }

    // Const-generic arrays reach `poly_f_n::<N>` here. Slices and typenum lengths reach
    // `poly_f`. `probes/poly_primal_probe` showed the typenum path folding to the same
    // asm as `poly_f_n` at N=13 on AVX2; `probes/poly_coeffs_probe` covers the rest.
    coeffs.poly_f::<REV>(x)
}

/// The SPIR-V form of [`horner`] at a known length, unrolled by hand.
#[cfg(all(feature = "spirv", target_arch = "spirv"))]
#[inline(always)]
fn unrolled_horner<V, const REV: bool, C>(x: V, coeffs: C) -> V
where
    V: FloatVector,
    C: PolyCoeffs<V>,
{
    use crunchy::unroll;

    // SAFETY: only reached with `C::LEN > 0`, and every index is in `0..C::LEN`.
    let mut res = unsafe { coeffs.coeff_unchecked(if REV { 0 } else { C::LEN - 1 }) };

    macro_rules! unroll_poly {
        ($($len:tt),*) => {
            $(if const { C::LEN == $len } {
                unroll! {
                    for i in 1..$len {
                        res = res.mul_adde(x, unsafe {
                            coeffs.coeff_unchecked(if REV { i } else { $len - 1 - i })
                        });
                    }
                }
            } else )* {
                let mut i = 1usize;
                while i < C::LEN {
                    res = res.mul_adde(x, unsafe {
                        coeffs.coeff_unchecked(if REV { i } else { C::LEN - 1 - i })
                    });
                    i += 1;
                }
            }
        };
    }

    unroll_poly!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);

    res
}

/// Compensated Horner (Graillat-Langlois-Louvet): the value plus a running error term.
///
/// `REV` picks the coefficient order: `false` is constant-term-first (`poly`), `true` is
/// leading-term-first (`poly_rev`).
///
/// Opt-in only, about 10 operations per term against 1 FMA. A call site asks for it with
/// `UseCompensation<P, true>`, which is how the Bessel rationals reach it.
///
/// With a native FMA this is the full scheme: both error sources captured, condition
/// number entering squared. Without one (including wasm's `Indeterminate`) the product
/// error is dropped and only the sums are compensated, improving the bound from
/// `gamma_{2n}` to `gamma_n`. The emulated correctly-rounded FMA would keep the full
/// scheme but measured 27x on the 1-lane f64 seed and 4x on f64x4 for roughly 2x of
/// accuracy, which is also why this does not call [`FloatVectorWithBits::two_prod`].
#[inline(always)]
pub fn compensated_horner<V, const REV: bool, C>(x: V, coeffs: C) -> V
where
    V: FloatVectorWithBits,
    C: PolyCoeffs<V>,
{
    let n = poly_len(coeffs);

    if const { C::LEN == 0 } {
        if crate::unlikely(n == 0) {
            return V::ZERO;
        }
    }

    // Leading coefficient: last slot when constant-first, first slot when leading-first.
    // SAFETY: every index here and in the loop is in `0..n`, and `n > 0`.
    let mut s = unsafe { coeffs.coeff_unchecked(if REV { 0 } else { n - 1 }) };
    let mut e = V::ZERO;

    let mut i = 1usize;
    while i < n {
        let c = unsafe { coeffs.coeff_unchecked(if REV { i } else { n - 1 - i }) };

        let p = s * x;

        // Knuth's 2Sum, since the operands are not magnitude-ordered. Through the register
        // layer so the scalar backend keeps it strict under `algebraic-scalar`.
        let (t, sigma) = p.two_sum(c);

        let inc = if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
            s.mul_add(x, -p) + sigma
        } else {
            sigma
        };

        // The error terms follow the same recurrence. `mul_adde`, not `mul_add`: `e` is
        // already ~eps, so its own rounding is second order, and a correctly-rounded FMA
        // here would use the slow emulated FMA on backends without a native one.
        e = e.mul_adde(x, inc);
        s = t;

        i += 1;
    }

    s + e
}
