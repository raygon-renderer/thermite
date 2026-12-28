//! Univariate truncated Taylor arithmetic.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{JetValue, factorial};

pub mod math;
pub mod vector;

/// A truncated Taylor series in one variable: `C` normalized coefficients,
/// hence derivatives up to order `C - 1`.
///
/// ```text
/// TaylorJet<V, C>  =>  [c_0, c_1, ..., c_{C-1}]      c_k = f^(k)(x) / k!
/// ```
///
/// # Why the parameter is the coefficient count
///
/// `C` is the number of coefficients, **not** the order: `TaylorJet<f64, 5>`
/// tracks derivatives through the fourth. That is a Rust limitation rather than
/// a preference. An array length may _use_ a const parameter but not do
/// arithmetic on it, so `[V; K + 1]` does not compile on stable. Read the order
/// off [`ORDER`](Self::ORDER) instead of counting in your head.
///
/// # Normalized coefficients
///
/// Storing `f^(k)/k!` rather than `f^(k)` keeps the product a plain convolution
/// with no binomial factors in the hot loop. [`derivative`](Self::derivative)
/// multiplies back up by `k!` at extraction, which is the cheap end to pay it.
///
/// # SIMD
///
/// Storage is struct-of-arrays: each coefficient is a full `V`, so when `V` is
/// a Thermite vector the lanes stay the data-parallel axis, untouched by the
/// derivative structure. The type behaves identically at `Vector<f64>` (one
/// lane) and at `f64x8`.
///
/// # Choosing `C`
///
/// A product of two jets holds `3 * C` values live, so at a 256-bit element
/// type (16 registers) the practical ceiling is **`C = 13`**, where the
/// multiply still prices at the machine's fused-multiply-add throughput
/// limit. Past that it degrades sharply rather than gradually: measured on
/// znver3 at `f64x4`, `C = 17` spills every intermediate to the stack and runs
/// about 3x its arithmetic cost, and from `C = 21` the convolution stops
/// unrolling altogether. Orders that high are better served by a different
/// algorithm than by a bigger jet.
///
/// None of this applies when `V` is a scalar (`f32`, `f64`, `Vector<f64>`),
/// where the coefficients are individually register-sized and much larger `C`
/// stays flat.
///
/// # Examples
///
/// ```
/// use thermite_jet::TaylorJet;
///
/// // Five coefficients => derivatives through order 4.
/// let x = TaylorJet::<f64, 5>::variable(2.0);
/// assert_eq!(TaylorJet::<f64, 5>::ORDER, 4);
///
/// let y = x * x * x;
/// assert_eq!(y.value(), 8.0);          // x^3
/// assert_eq!(y.derivative(1), 12.0);   // 3x^2
/// assert_eq!(y.derivative(2), 12.0);   // 6x
/// assert_eq!(y.derivative(3), 6.0);    // 6
/// assert_eq!(y.derivative(4), 0.0);
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, thermite::ComponentVector, thermite::ErrorNorm)]
pub struct TaylorJet<V, const C: usize> {
    /// Normalized coefficients in ascending order: `c[k] == f^(k)(x) / k!`.
    pub c: [V; C],
}

impl<V, const C: usize> TaylorJet<V, C> {
    /// Highest derivative order tracked, `C - 1`.
    pub const ORDER: usize = C - 1;

    /// Number of stored coefficients, `C`.
    pub const COUNT: usize = C;

    /// Builds a jet from its full coefficient array, ascending.
    #[inline(always)]
    pub const fn from_coeffs(c: [V; C]) -> Self {
        Self { c }
    }
}

impl<V: Copy, const C: usize> TaylorJet<V, C> {
    /// The primal value, `c[0]`.
    #[inline(always)]
    pub const fn value(self) -> V {
        self.c[0]
    }

    /// The normalized coefficient `c[k] == f^(k)/k!`.
    ///
    /// # Panics
    /// If `k >= C`.
    #[inline(always)]
    pub const fn coefficient(self, k: usize) -> V {
        self.c[k]
    }

    /// The coefficients, ascending.
    #[inline(always)]
    pub const fn coeffs(&self) -> &[V; C] {
        &self.c
    }
}

/// Un-normalized derivative extraction, for the scalar element types where
/// scaling by `k!` is expressible without a vector splat.
macro_rules! impl_scalar_derivative {
    ($($t:ty),*) => {$(
        impl<const C: usize> TaylorJet<$t, C> {
            /// The raw derivative `f^(k)(x)`, i.e. the stored coefficient
            /// scaled back up by `k!`.
            ///
            /// # Panics
            /// If `k >= C`.
            #[inline(always)]
            pub fn derivative(self, k: usize) -> $t {
                self.c[k] * (factorial(k) as $t)
            }
        }
    )*};
}

impl_scalar_derivative!(f32, f64);

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> TaylorJet<V, C> {
    /// The zero jet.
    pub const ZERO: Self = Self { c: [V::VAL_ZERO; C] };

    /// A constant: primal `re`, every derivative zero.
    ///
    /// Use this for values that do not depend on the differentiated variable.
    #[inline(always)]
    pub const fn constant(re: V) -> Self {
        let mut c = [V::VAL_ZERO; C];
        c[0] = re;
        Self { c }
    }

    /// The jet of the constant `1`.
    #[inline(always)]
    pub const fn one() -> Self {
        Self::constant(V::VAL_ONE)
    }

    /// Seeds the independent variable: primal `re`, first derivative one.
    ///
    /// There is only one variable, so unlike a multidual there is no index to
    /// pass. An order-zero jet (`C == 1`) has nowhere to put the seed and holds the value alone.
    #[inline(always)]
    pub const fn variable(re: V) -> Self {
        let mut c = [V::VAL_ZERO; C];
        c[0] = re;
        if C > 1 {
            c[1] = V::VAL_ONE;
        }
        Self { c }
    }

    /// Reciprocal, `1 / self`.
    ///
    /// Solves `u * r = 1`: `r_0 = 1/u_0` and
    /// `r_k = -(1/u_0) * sum_{j>=1} u_j r_{k-j}`. Cheaper than
    /// [`one()`](Self::one) `/ self`, which spends the same recurrence plus a
    /// pass over an all-zero numerator.
    #[inline(always)]
    pub fn recip(self) -> Self {
        let inv = V::VAL_ONE / self.c[0];

        let mut out = Self::ZERO;
        out.c[0] = inv;

        let mut k = 1;
        while k < C {
            let mut acc = V::VAL_ZERO;
            let mut j = 1;
            while j <= k {
                acc = self.c[j].mul_adde(out.c[k - j], acc);
                j += 1;
            }
            out.c[k] = -(acc * inv);
            k += 1;
        }
        out
    }

    /// Square root.
    ///
    /// Solves `s * s = self`. Splitting the two `j in {0, k}` terms out of
    /// `sum_{j<=k} s_j s_{k-j} = u_k` leaves
    /// `s_k = (u_k - sum_{0<j<k} s_j s_{k-j}) / (2 s_0)`, so one forward pass
    /// suffices.
    ///
    /// The primal must be positive. A non-positive primal gives a NaN leading
    /// coefficient which then poisons the whole expansion, exactly as it would
    /// for a scalar `sqrt`.
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        let s0 = self.c[0].val_sqrt();
        let half_inv = V::VAL_ONE / (s0 + s0);

        let mut out = Self::ZERO;
        out.c[0] = s0;

        let mut k = 1;
        while k < C {
            let mut acc = self.c[k];
            let mut j = 1;
            while j < k {
                // acc <- acc - s_j * s_{k-j}
                acc = out.c[j].nmul_adde(out.c[k - j], acc);
                j += 1;
            }
            out.c[k] = acc * half_inv;
            k += 1;
        }
        out
    }
}

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> Neg for TaylorJet<V, C> {
    type Output = Self;

    #[inline(always)]
    fn neg(mut self) -> Self {
        let mut k = 0;
        while k < C {
            self.c[k] = -self.c[k];
            k += 1;
        }
        self
    }
}

macro_rules! impl_componentwise {
    ($trait:ident, $method:ident, $op:tt) => {
        #[thermite::no_panic_all]
        impl<V: JetValue, const C: usize> $trait for TaylorJet<V, C> {
            type Output = Self;

            #[inline(always)]
            fn $method(mut self, rhs: Self) -> Self {
                let mut k = 0;
                while k < C {
                    self.c[k] = self.c[k] $op rhs.c[k];
                    k += 1;
                }
                self
            }
        }
    };
}

impl_componentwise!(Add, add, +);
impl_componentwise!(Sub, sub, -);

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> Mul for TaylorJet<V, C> {
    type Output = Self;

    /// Truncated convolution, `c_k = sum_{j<=k} a_j b_{k-j}`.
    ///
    /// Written in outer-product order (each `a_i` swept across `b` into
    /// `out[i..]`) rather than one output chain at a time. Per element the
    /// two orders do the identical additions in the identical sequence
    /// (ascending `a` index), so results are bit-equal. The difference is
    /// codegen. At wide element types the chain form loads both operands of
    /// every product fresh and goes load-bound, while this form reuses `a_i`
    /// across its whole sweep and prices at the FMA-port floor. It also
    /// helps the 1-lane scalar case, where it is the classic broadcast-FMA
    /// shape SLP vectorizes. The seeded FMA variants deliberately do NOT
    /// use this order (see `jet_fma!` in `taylor/vector.rs`). Both loop
    /// bounds derive from the const parameter, so this unrolls into a flat
    /// branch-free FMA sequence.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = Self::ZERO;
        let mut i = 0;
        while i < C {
            let a = self.c[i];
            let mut j = 0;
            while j < C - i {
                out.c[i + j] = a.mul_adde(rhs.c[j], out.c[i + j]);
                j += 1;
            }
            i += 1;
        }
        out
    }
}

#[thermite::no_panic_all]
impl<V: JetValue, const C: usize> Div for TaylorJet<V, C> {
    type Output = Self;

    /// Solves `b * q = a` one coefficient at a time.
    ///
    /// Splitting the `j = 0` term off `sum_{j<=k} b_j q_{k-j} = a_k` gives
    /// `q_k = (a_k - sum_{j>=1} b_j q_{k-j}) / b_0`, and every `q` on the right
    /// has a lower index than `q_k`, so one forward pass suffices.
    #[allow(clippy::suspicious_arithmetic_impl)]
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // One reciprocal for all the higher coefficients. The primal divides directly, so it
        // is the plain quotient.
        let inv = V::VAL_ONE / rhs.c[0];

        let mut out = Self::ZERO;
        out.c[0] = self.c[0] / rhs.c[0];

        let mut k = 1;
        while k < C {
            let mut acc = self.c[k];
            let mut j = 1;
            while j <= k {
                // acc <- acc - b_j * q_{k-j}
                acc = rhs.c[j].nmul_adde(out.c[k - j], acc);
                j += 1;
            }
            out.c[k] = acc * inv;
            k += 1;
        }
        out
    }
}

macro_rules! impl_assign {
    ($($trait:ident, $method:ident, $base:ident, $base_method:ident;)*) => {$(
        #[thermite::no_panic_all]
        impl<V: JetValue, const C: usize> $trait for TaylorJet<V, C> {
            #[inline(always)]
            fn $method(&mut self, rhs: Self) {
                *self = $base::$base_method(*self, rhs);
            }
        }
    )*};
}

impl_assign! {
    AddAssign, add_assign, Add, add;
    SubAssign, sub_assign, Sub, sub;
    MulAssign, mul_assign, Mul, mul;
    DivAssign, div_assign, Div, div;
}
