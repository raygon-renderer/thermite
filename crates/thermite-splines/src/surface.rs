//! Tensor-product surfaces: a spline in `x` of splines in `y`, over a grid.
//!
//! Lanes are query points `(x, y)`. Each axis is located and weighted once.
//! The `4 x 4` coefficient patch is read as four contiguous row windows with
//! the same [`Fetch`] strategies as a curve, then contracted along `x` and
//! then `y`.

use core::marker::PhantomData;

use thermite::prelude::*;

use crate::fetch::{self, Fetch};
use crate::spline::{dot, window};
use crate::{Basis, Knots, SplineVector, coeff_count, segment_start};

/// A surface `f(x, y)` over a grid: knots `kx` along `x`, `ky` along `y`, and a
/// row-major coefficient grid with `rows = coeff_count(ky)` rows of
/// `cols = coeff_count(kx)` coefficients (`coeffs[r * cols + c]`), where
/// `coeff_count(k) = (segments - 1) * STRIDE + WIDTH`.
///
/// The same basis is used along both axes. Width-4 bases only.
#[derive(Debug)]
pub struct SplineSurface<'a, E, KX, KY, B> {
    kx: KX,
    ky: KY,
    coeffs: &'a [E],
    cols: usize,
    _basis: PhantomData<B>,
}

#[thermite::no_panic_all]
impl<E, KX: Clone, KY: Clone, B> Clone for SplineSurface<'_, E, KX, KY, B> {
    fn clone(&self) -> Self {
        Self {
            kx: self.kx.clone(),
            ky: self.ky.clone(),
            coeffs: self.coeffs,
            cols: self.cols,
            _basis: PhantomData,
        }
    }
}

#[thermite::no_panic_all]
impl<'a, E: FloatElement, KX: Knots<E>, KY: Knots<E>, B: Basis> SplineSurface<'a, E, KX, KY, B> {
    /// # Panics
    ///
    /// If the basis is not width 4, `coeffs.len()` is not `rows * cols`, or it
    /// exceeds `i32::MAX`.
    #[may_panic]
    pub fn new(kx: KX, ky: KY, coeffs: &'a [E]) -> Self {
        assert_eq!(B::WIDTH, 4, "surfaces take width-4 bases");
        let cols = coeff_count::<B>(kx.segments());
        let rows = coeff_count::<B>(ky.segments());
        assert_eq!(
            Some(coeffs.len()),
            rows.checked_mul(cols),
            "coefficients must be rows * cols"
        );
        assert!(coeffs.len() <= i32::MAX as usize, "too many coefficients");
        Self {
            kx,
            ky,
            coeffs,
            cols,
            _basis: PhantomData,
        }
    }

    /// Coefficients per grid row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The patch rows for each lane: row `r` holds the four `x` coefficients of
    /// grid row `iy * STRIDE + r`, starting at column `ix * STRIDE`.
    #[inline(always)]
    fn patch<V: SplineVector<Element = E>, F: Fetch>(&self, ix: V::Unsigned, iy: V::Unsigned) -> [B::Taps<V>; 4] {
        // `new` caps the table at i32::MAX, so `cols` fits the lane type. The
        // fallback (0) is never taken and keeps every window in row 0.
        let cols = V::Unsigned::splat(self.cols.try_into().unwrap_or_default());
        let start = segment_start::<V, B>(iy) * cols + segment_start::<V, B>(ix);
        // SAFETY: iy * STRIDE + 3 < rows and ix * STRIDE + 3 < cols, so each
        // window lies inside its row of `coeffs`.
        unsafe {
            [
                window::<V, B, F>(self.coeffs, start),
                window::<V, B, F>(self.coeffs, start + cols),
                window::<V, B, F>(self.coeffs, start + cols + cols),
                window::<V, B, F>(self.coeffs, start + cols + cols + cols),
            ]
        }
    }

    /// `f(x, y)` per lane.
    #[inline(always)]
    pub fn eval<V: SplineVector<Element = E>>(&self, x: V, y: V) -> V {
        self.eval_with::<V, fetch::Transposed>(x, y)
    }

    /// [`eval`](Self::eval) with a chosen coefficient-read strategy.
    #[inline(always)]
    pub fn eval_with<V: SplineVector<Element = E>, F: Fetch>(&self, x: V, y: V) -> V {
        let ((ix, tx), (iy, ty)) = (self.kx.locate(x), self.ky.locate(y));
        let p = self.patch::<V, F>(ix, iy);
        let wx = B::weights(tx);
        let wx = wx.as_ref();
        let rows = [
            dot::<V, B>(wx, p[0].as_ref()),
            dot::<V, B>(wx, p[1].as_ref()),
            dot::<V, B>(wx, p[2].as_ref()),
            dot::<V, B>(wx, p[3].as_ref()),
        ];
        dot::<V, B>(B::weights(ty).as_ref(), &rows)
    }

    /// `$\left(f,\; \frac{\partial f}{\partial x},\; \frac{\partial f}{\partial y}\right)$` per lane, from one read of the patch.
    #[inline(always)]
    pub fn eval_grad<V: SplineVector<Element = E>>(&self, x: V, y: V) -> (V, V, V) {
        self.eval_grad_with::<V, fetch::Transposed>(x, y)
    }

    /// [`eval_grad`](Self::eval_grad) with a chosen coefficient-read strategy.
    #[inline(always)]
    pub fn eval_grad_with<V: SplineVector<Element = E>, F: Fetch>(&self, x: V, y: V) -> (V, V, V) {
        let ((ix, tx, sx), (iy, ty, sy)) = (self.kx.locate_scaled(x), self.ky.locate_scaled(y));
        let p = self.patch::<V, F>(ix, iy);
        let (wx, dwx) = (B::weights(tx), B::d_weights(tx));
        let (wx, dwx) = (wx.as_ref(), dwx.as_ref());
        // Each patch row contracted along x, plain and differentiated.
        let r = [
            dot::<V, B>(wx, p[0].as_ref()),
            dot::<V, B>(wx, p[1].as_ref()),
            dot::<V, B>(wx, p[2].as_ref()),
            dot::<V, B>(wx, p[3].as_ref()),
        ];
        let rx = [
            dot::<V, B>(dwx, p[0].as_ref()),
            dot::<V, B>(dwx, p[1].as_ref()),
            dot::<V, B>(dwx, p[2].as_ref()),
            dot::<V, B>(dwx, p[3].as_ref()),
        ];
        let (wy, dwy) = (B::weights(ty), B::d_weights(ty));
        (
            dot::<V, B>(wy.as_ref(), &r),
            dot::<V, B>(wy.as_ref(), &rx) * sx,
            dot::<V, B>(dwy.as_ref(), &r) * sy,
        )
    }

    /// Unit normal of the height field `z = f(x, y)`: `(-f_x, -f_y, 1)`,
    /// normalized. Always defined.
    #[inline(always)]
    pub fn normal<V: SplineVector<Element = E>>(&self, x: V, y: V) -> [V; 3] {
        let (_, fx, fy) = self.eval_grad(x, y);
        let inv = V::ONE / fx.mul_adde(fx, fy.mul_adde(fy, V::ONE)).sqrt();
        [-fx * inv, -fy * inv, inv]
    }
}
