//! Diode ring modulator.

use thermite::prelude::*;

/// J. Parker's piecewise diode curve ("A simple digital model of the diode-based
/// ring-modulator", DAFx 2011, eq. 2): 0 up to the knee `vb`, a parabola from `vb` to
/// `vl`, then a line of slope `h`, joined with continuous slope:
///
/// ```math
/// f(v) = \begin{cases} 0 & v \le v_b \\ h \frac{(v - v_b)^2}{2 v_l - 2 v_b} & v_b < v \le v_l \\
/// h v - h v_l + h \frac{(v_l - v_b)^2}{2 v_l - 2 v_b} & v > v_l \end{cases}
/// ```
#[inline(always)]
#[thermite::no_panic]
pub fn diode_curve<V: FloatVector>(v: V, vb: V, vl: V, h: V) -> V {
    let inv = V::HALF / (vl - vb);
    let u = (v - vb).max(V::ZERO);
    let quad = h * u * u * inv;
    let knee = vl - vb;
    let lin = h * (v - vl + knee * knee * inv);
    v.cmp_gt(vl).select(lin, quad)
}

/// Diode ring modulator after Parker's model: the ring's four diodes see `$c \pm x / 2$`
/// in both directions, and the output is
///
/// ```math
/// y = g(c + x/2) - g(c - x/2), \qquad g(v) = f(v) + f(-v),
/// ```
///
/// with `f` the [`diode_curve`]. `g` is even, so either input alone gives silence
/// (carrier and modulator both cancel). A carrier well past the knee (`$|c| \ge v_l +
/// |x| / 2$`) switches the diodes fully: `$y = h \operatorname{sgn}(c)\, x$`, the
/// modulator times a square wave. Near the knee the curve rounds the switching, and
/// inputs inside the knee are blocked. The defaults
/// (`vb = 0.2`, `vl = 0.4`, `h = 1`) are a starting point to tune by ear, not the
/// paper's circuit values. Its harmonics alias: run it oversampled (Parker uses 8x to
/// 32x).
#[derive(Debug, Clone, Copy)]
pub struct DiodeRing<V> {
    /// Diode knee, where conduction starts.
    pub vb: V,
    /// End of the curved region.
    pub vl: V,
    /// Slope above `vl`.
    pub h: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> DiodeRing<V> {
    /// The default curve.
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            vb: thermite::const_splat!(ratio <V::Element>: 1 / 5),
            vl: thermite::const_splat!(ratio <V::Element>: 2 / 5),
            h: V::ONE,
        }
    }

    /// `g(v) = f(v) + f(-v)`.
    #[inline(always)]
    fn pair(&self, v: V) -> V {
        diode_curve(v, self.vb, self.vl, self.h) + diode_curve(-v, self.vb, self.vl, self.h)
    }

    /// Modulates `x` by the carrier `c`.
    #[inline(always)]
    pub fn tick(&self, x: V, c: V) -> V {
        let half = x * V::HALF;
        self.pair(c + half) - self.pair(c - half)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for DiodeRing<V> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}
