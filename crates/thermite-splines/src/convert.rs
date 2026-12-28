//! Converting a spline's coefficients to the [`Monomial`] form.
//!
//! `Monomial` is the cheapest form to evaluate, but each segment owns its four
//! coefficients: `4 n` values for `n` segments, against `n + 3` for the
//! control-point bases. Per lookup both read one 4-value window, and the larger
//! table costs only once it falls out of cache. So this is an explicit choice,
//! never a default: convert when the table is small enough to stay cached.

use thermite::prelude::*;

use crate::{Basis, CatmullRom, CubicBSpline, CubicHermite, Monomial, SplineVector};

/// Width-4 bases whose segments can be rewritten as `$c_0 + c_1 t + c_2 t^2 + c_3 t^3$`.
pub trait ToMonomial: Basis {
    /// One segment's coefficients (`c[0..4]`, this basis's order) to the
    /// monomial coefficients of the same cubic in the local `t`.
    fn monomial<V: FloatVector>(c: [V; 4]) -> [V; 4];
}

#[thermite::no_panic_all]
impl ToMonomial for Monomial {
    #[inline(always)]
    fn monomial<V: FloatVector>(c: [V; 4]) -> [V; 4] {
        c
    }
}

#[thermite::no_panic_all]
impl ToMonomial for CubicBSpline {
    /// ```math
    /// a = \left(\tfrac{c_0 + 4 c_1 + c_2}{6},\; \tfrac{c_2 - c_0}{2},\; \tfrac{c_0 + c_2}{2} - c_1,\; \tfrac{(c_3 - c_0) + 3 (c_1 - c_2)}{6}\right)
    /// ```
    #[inline(always)]
    fn monomial<V: FloatVector>(c: [V; 4]) -> [V; 4] {
        let sixth: V = thermite::const_splat!(ratio <V::Element>: 1 / 6);
        let two_thirds: V = thermite::const_splat!(ratio <V::Element>: 2 / 3);
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let outer = c[0] + c[2];
        [
            c[1].mul_adde(two_thirds, outer * sixth),
            (c[2] - c[0]) * V::HALF,
            outer.mul_adde(V::HALF, -c[1]),
            (c[1] - c[2]).mul_adde(three, c[3] - c[0]) * sixth,
        ]
    }
}

#[thermite::no_panic_all]
impl ToMonomial for CatmullRom {
    /// ```math
    /// a = \left(c_1,\; \tfrac{c_2 - c_0}{2},\; c_0 - \tfrac{5}{2} c_1 + 2 c_2 - \tfrac{1}{2} c_3,\; \tfrac{(c_3 - c_0) + 3 (c_1 - c_2)}{2}\right)
    /// ```
    #[inline(always)]
    fn monomial<V: FloatVector>(c: [V; 4]) -> [V; 4] {
        let five_halves: V = thermite::const_splat!(ratio <V::Element>: 5 / 2);
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        [
            c[1],
            (c[2] - c[0]) * V::HALF,
            c[2].mul_adde(V::TWO, c[0]) - c[1].mul_adde(five_halves, c[3] * V::HALF),
            (c[1] - c[2]).mul_adde(three, c[3] - c[0]) * V::HALF,
        ]
    }
}

#[thermite::no_panic_all]
impl ToMonomial for CubicHermite {
    /// From `(y0, D0, y1, D1)`, `D` the slopes scaled by the segment width:
    ///
    /// ```math
    /// a = \left(y_0,\; D_0,\; 3 (y_1 - y_0) - 2 D_0 - D_1,\; 2 (y_0 - y_1) + D_0 + D_1\right)
    /// ```
    #[inline(always)]
    fn monomial<V: FloatVector>(c: [V; 4]) -> [V; 4] {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let dy = c[2] - c[0];
        [
            c[0],
            c[1],
            dy.mul_adde(three, -(c[1].mul_adde(V::TWO, c[3]))),
            dy.mul_adde(-V::TWO, c[1] + c[3]),
        ]
    }
}

pub use crate::layout::monomial_rows;

/// Converts a bank of `segments`-segment splines in basis `B` to [`Monomial`],
/// in the [`SplineBank`](crate::SplineBank) row layout (`coeffs[j * stride + s]`).
/// For one spline, pass `stride = 1` and a 1-lane `V`. The result evaluates to
/// the same cubics, up to rounding, on the same knots.
///
/// # Panics
///
/// If `stride` is not a positive multiple of `V::LANES`, `segments` is zero,
/// `coeffs` is not `(segments - 1) * B::STRIDE + 4` rows, or `out` is not
/// [`monomial_rows(segments)`](monomial_rows) rows.
#[inline(always)]
pub fn to_monomial<V: SplineVector, B: ToMonomial>(
    coeffs: &[V::Element],
    stride: usize,
    segments: usize,
    out: &mut [V::Element],
) {
    // The conversion reads four rows per segment.
    const { assert!(B::WIDTH >= 4, "to_monomial needs WIDTH >= 4") };
    assert!(
        stride > 0 && stride % V::LANES == 0,
        "stride must be a positive multiple of V::LANES"
    );
    assert!(segments > 0, "at least one segment");
    assert_eq!(
        Some(coeffs.len()),
        crate::coeff_count::<B>(segments).checked_mul(stride),
        "coeffs has the wrong length"
    );
    assert_eq!(
        Some(out.len()),
        monomial_rows(segments).checked_mul(stride),
        "out has the wrong length"
    );
    to_monomial_impl::<V, B>(coeffs, stride, segments, out);
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn to_monomial_impl<V: SplineVector, B: ToMonomial>(
    coeffs: &[V::Element],
    stride: usize,
    segments: usize,
    out: &mut [V::Element],
) {
    let (src, dst) = (coeffs.as_ptr(), out.as_mut_ptr());
    let mut i = 0;
    while i < segments {
        let mut c = 0;
        while c < stride {
            let (r_in, r_out) = crate::layout::monomial_offsets(i, c, segments, stride, B::STRIDE, B::WIDTH);
            // SAFETY: the four rows from each offset end inside the checked lengths
            // (`monomial_offsets`, proved in `layout`), and c + LANES <= stride.
            unsafe {
                let p = src.add(r_in);
                let a = B::monomial([
                    V::load_unaligned(p),
                    V::load_unaligned(p.add(stride)),
                    V::load_unaligned(p.add(2 * stride)),
                    V::load_unaligned(p.add(3 * stride)),
                ]);
                let q = dst.add(r_out);
                a[0].store_unaligned(q);
                a[1].store_unaligned(q.add(stride));
                a[2].store_unaligned(q.add(2 * stride));
                a[3].store_unaligned(q.add(3 * stride));
            }
            c += V::LANES;
        }
        i += 1;
    }
}
