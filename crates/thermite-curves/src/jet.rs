use thermite::math::SpatialMathWithPolicy;
use thermite::prelude::*;
use thermite_geometry::soa::prim::vector::VectorOps as _;
use thermite_geometry::soa::prim::{Point, Vector};
use thermite_jet::TaylorJet;

/// Position and its derivatives through order `C - 1` at a set of points: one
/// [`TaylorJet`] per coordinate, holding the normalized coefficients
/// `$c_k = r^{(k)} / k!$`.
///
/// Normalized coefficients make products plain convolutions, so the jets carry
/// on through `TaylorJet` arithmetic. Orders 0 to 2 convert to true
/// derivatives exactly (`$k!$` is 1, 1, 2). Higher orders round once more.
///
/// Methods that need an order the jet does not carry fail to compile.
#[derive(Debug, Clone, Copy)]
pub struct Jet<V, const D: usize, const C: usize> {
    pub coords: [TaylorJet<V, C>; D],
}

#[thermite::no_panic_all]
impl<V: FloatVector, const D: usize, const C: usize> Jet<V, D, C> {
    /// Every coefficient zero.
    #[inline(always)]
    pub fn zero() -> Self {
        Self {
            coords: [TaylorJet::from_coeffs([V::ZERO; C]); D],
        }
    }

    /// From true derivatives, `derivs[k]` = `$r^{(k)}$` for `k < C` (entries
    /// past `C` are ignored, and `derivs[0]` is the position's coordinates), one
    /// vector per coordinate. Each is divided by `$k!$` once, so orders 0 to 2 are
    /// exact and higher orders correctly rounded.
    #[inline(always)]
    pub fn from_derivatives<const N: usize>(derivs: [[V; D]; N]) -> Self {
        const { assert!(C <= N, "one derivative per coefficient") };
        let mut j = Self::zero();
        let mut f = V::Element::from_int(1);
        let mut k = 0;
        while k < C {
            if k >= 2 {
                f = f * V::Element::from_int(k as thermite::LargeInt);
            }
            let fv = V::splat(f);
            for_each_coord!(D, d => {
                j.coords[d].c[k] = if k >= 2 { derivs[k][d] / fv } else { derivs[k][d] };
            });
            k += 1;
        }
        j
    }

    /// The normalized coefficient `$r^{(k)} / k!$` of every coordinate. Coefficient 0 is
    /// the position, as a vector from the origin. [`position`](Self::position) gives it as a
    /// [`Point`].
    ///
    /// # Panics
    ///
    /// If `k >= C`.
    #[inline(always)]
    #[may_panic]
    pub fn coefficient(&self, k: usize) -> Vector<V, D> {
        let mut p = Vector::ZERO;
        for_each_coord!(D, d => {
            p[d] = self.coords[d].c[k];
        });
        p
    }

    /// The derivative `$r^{(k)}$` of every coordinate: the coefficient times `k!`.
    ///
    /// # Panics
    ///
    /// If `k >= C`.
    #[inline(always)]
    #[may_panic]
    pub fn derivative(&self, k: usize) -> Vector<V, D> {
        // Built by multiplication: `from_int(k!)` would panic past 2^24 in f32.
        let mut f = V::Element::from_int(1);
        for i in 2..=k {
            f = f * V::Element::from_int(i as thermite::LargeInt);
        }
        let mut p = self.coefficient(k);
        if k >= 2 {
            let f = V::splat(f);
            for_each_coord!(D, d => {
                p[d] *= f;
            });
        }
        p
    }

    #[inline(always)]
    pub fn position(&self) -> Point<V, D> {
        Point(self.coefficient(0).0)
    }

    /// `$\mathrm{d}r/\mathrm{d}x$`: the (unnormalized) tangent.
    #[inline(always)]
    pub fn velocity(&self) -> Vector<V, D> {
        const { assert!(C >= 2, "velocity needs a jet with C >= 2") };
        self.coefficient(1)
    }

    /// `$\mathrm{d}^2r/\mathrm{d}x^2$`.
    #[inline(always)]
    pub fn acceleration(&self) -> Vector<V, D> {
        const { assert!(C >= 3, "acceleration needs a jet with C >= 3") };
        let mut a = self.coefficient(2);
        for_each_coord!(D, d => {
            a[d] = a[d] + a[d];
        });
        a
    }

    /// `$\mathrm{d}^3r/\mathrm{d}x^3$`.
    #[inline(always)]
    pub fn jerk(&self) -> Vector<V, D> {
        const { assert!(C >= 4, "jerk needs a jet with C >= 4") };
        self.derivative(3)
    }

    /// `$\mathrm{d}^4r/\mathrm{d}x^4$`.
    #[inline(always)]
    pub fn snap(&self) -> Vector<V, D> {
        const { assert!(C >= 5, "snap needs a jet with C >= 5") };
        self.derivative(4)
    }

    /// `$\mathrm{d}^5r/\mathrm{d}x^5$`.
    #[inline(always)]
    pub fn crackle(&self) -> Vector<V, D> {
        const { assert!(C >= 6, "crackle needs a jet with C >= 6") };
        self.derivative(5)
    }

    /// `$\mathrm{d}^6r/\mathrm{d}x^6$`.
    #[inline(always)]
    pub fn pop(&self) -> Vector<V, D> {
        const { assert!(C >= 7, "pop needs a jet with C >= 7") };
        self.derivative(6)
    }

    /// `r'` and `r''/2`, the stored coefficients 1 and 2.
    #[inline(always)]
    fn velocity_half_acceleration(&self) -> (Vector<V, D>, Vector<V, D>) {
        const { assert!(C >= 3, "this needs a jet with C >= 3") };
        (self.coefficient(1), self.coefficient(2))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + SpatialMathWithPolicy, const D: usize, const C: usize> Jet<V, D, C> {
    /// Unit tangent `T = r' / |r'|`. NaN where `r' = 0`.
    #[inline(always)]
    pub fn tangent(&self) -> Vector<V, D> {
        self.velocity().normalize()
    }

    /// Principal (Frenet) normal: the part of `r''` perpendicular to the
    /// tangent, normalized. It points toward the centre of curvature, in any
    /// dimension. NaN where the curve is locally straight (`r''` parallel to
    /// `r'`), where it is undefined. A curve that straightens and bends the
    /// other way flips it. For a frame that does not flip, use
    /// [`rotation_minimizing`](crate::rotation_minimizing).
    ///
    /// Computed as `$r'' |r'|^2 - r' (r' \cdot r'')$`, normalized, which needs no
    /// unit tangent first (`$r''/2$` in place of `r''`: the direction is the same).
    #[inline(always)]
    pub fn normal(&self) -> Vector<V, D> {
        let (v, h) = self.velocity_half_acceleration();
        let (vv, vh) = (v.dot(&v), v.dot(&h));
        let mut u = Vector::ZERO;
        for_each_coord!(D, d => {
            u[d] = h[d].mul_adde(vv, -(v[d] * vh));
        });
        u.normalize()
    }

    /// Curvature `$\kappa = \sqrt{|r'|^2 |r''|^2 - (r' \cdot r'')^2} / |r'|^3$`, any
    /// dimension (Lagrange's identity in place of `$|r' \times r''|$`). 0 on straight
    /// pieces, NaN where `r' = 0`. The difference under the root cancels when
    /// the curve is nearly straight, so small curvatures carry a large
    /// relative error.
    #[inline(always)]
    pub fn curvature(&self) -> V {
        let (v, h) = self.velocity_half_acceleration();
        let (vv, hh, vh) = (v.dot(&v), h.dot(&h), v.dot(&h));
        let cross2 = vv.mul_adde(hh, -(vh * vh)).max(V::ZERO);
        let half_k = cross2.sqrt() / (vv * vv.sqrt());
        half_k + half_k
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + SpatialMathWithPolicy, const C: usize> Jet<V, 2, C> {
    /// The tangent turned a quarter turn counterclockwise, `(-T_y, T_x)`. Unlike
    /// [`normal`](Self::normal) it never flips side, and is defined on straight
    /// pieces.
    #[inline(always)]
    pub fn normal_left(&self) -> Vector<V, 2> {
        self.tangent().perp()
    }

    /// Signed curvature: positive when the curve turns counterclockwise.
    /// `$(x' y'' - y' x'') / |r'|^3$`.
    #[inline(always)]
    pub fn signed_curvature(&self) -> V {
        let (v, h) = self.velocity_half_acceleration();
        let vv = v.dot(&v);
        let half_k = v[0].mul_adde(h[1], -(v[1] * h[0])) / (vv * vv.sqrt());
        half_k + half_k
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + SpatialMathWithPolicy, const C: usize> Jet<V, 3, C> {
    /// Binormal `B = T x N`, completing the Frenet frame. Undefined (NaN)
    /// wherever [`normal`](Self::normal) is.
    #[inline(always)]
    pub fn binormal(&self) -> Vector<V, 3> {
        self.tangent().cross(self.normal())
    }

    /// The Frenet frame `(T, N, B)`.
    #[inline(always)]
    pub fn frame(&self) -> [Vector<V, 3>; 3] {
        let (t, n) = (self.tangent(), self.normal());
        [t, n, t.cross(n)]
    }

    /// Torsion `$\tau = (r' \times r'') \cdot r''' / |r' \times r''|^2$`: how fast the curve
    /// twists out of its osculating plane, signed (right-handed positive).
    /// 0 for a plane curve, NaN where the curvature is 0.
    ///
    /// From the stored coefficients `r'`, `$r''/2$`, `$r'''/6$` the factors
    /// collapse to `$3 (c_1 \times c_2) \cdot c_3 / |c_1 \times c_2|^2$`.
    #[inline(always)]
    pub fn torsion(&self) -> V {
        const { assert!(C >= 4, "torsion needs a jet with C >= 4") };
        let b = self.coefficient(1).cross(self.coefficient(2));
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        three * b.dot(&self.coefficient(3)) / b.dot(&b)
    }
}
