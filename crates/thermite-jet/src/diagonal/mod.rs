//! Axis-wise ("diagonal") jets: `N` univariate expansions sharing one primal.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{JetValue, factorial};

pub mod math;
pub mod vector;

/// `N` independent univariate jets over a shared primal: every **pure**
/// derivative `d^k f / dx_i^k` up to order `K`, and nothing else.
///
/// ```text
/// DiagonalJet<V, K, N>  =>  value, plus deriv[k][i] = (d^{k+1} f / dx_i^{k+1}) / (k+1)!
/// ```
///
/// # What this deliberately does not compute
///
/// **Mixed partials are never computed, and cannot be recovered afterwards.**
/// Order `k` in `N` variables has `C(N+k-1, k)` distinct partials but this type
/// stores `N` of them, so there is no slot for `d^2 f / dx dy` and the
/// information is discarded at the first multiply. Seeding `x` and `y` and
/// forming `x * y` leaves an all-zero second-order row.
///
/// That is not a bug: single-variable Leibniz never reaches across variables,
/// so per-axis propagation is _exact for what it stores_, and the type is
/// closed under arithmetic. It costs `1 + K*N` slots against the `C(N+K, K)` a
/// full multivariate jet would need (at `K = 4, N = 10` that is 41 against
/// 1001).
///
/// Reach for it when you want pure derivatives along each axis: separable
/// Laplacians (a sum of pure second derivatives is exactly this diagonal),
/// per-parameter sensitivity curves, axis-wise Taylor expansion. Do **not**
/// reach for it when you need a Hessian off-diagonal, curvature, or anything
/// else built from cross terms.
///
/// For those, two options exist and neither is this type. Nesting
/// `thermite_dual::Dual` gives a Hessian at first order in many variables. A
/// [`TaylorJet`](crate::TaylorJet) of `TaylorJet` gives full mixed partials to
/// arbitrary order but costs the PRODUCT of the two coefficient counts, so it
/// is practical for two or three variables at most.
///
/// # Layout
///
/// `deriv[0]` is the ordinary gradient. `deriv[k]` holds the normalized pure
/// derivatives of order `k + 1`. Coefficients are normalized the same way as
/// [`TaylorJet`](crate::TaylorJet), so extraction scales by `k!`.
///
/// # Choosing `K` and `N`
///
/// The two parameters are not equally priced: **keep `K` small and let `N` be
/// as large as you like.** Arithmetic walks one axis at a time, so a large `N`
/// simply becomes a loop over independent columns whose body is already
/// optimal, and `N = 32` costs nothing structurally. Raising `K` instead grows
/// both that per-column working set and the whole struct, and it degrades
/// quickly: measured on znver3 at `f64x4`, `K = 8` already runs at twice its
/// arithmetic cost and past `K = 12` the loop nest stops unrolling.
///
/// This suits what the type is for. Separable Laplacians and per-parameter
/// sensitivity curves want a low order across many axes, which is exactly the
/// cheap direction. If you need a high order, you want one
/// [`TaylorJet`](crate::TaylorJet) per axis instead.
///
/// # Examples
///
/// ```
/// use thermite_jet::DiagonalJet;
///
/// // Order 2, two variables, at (3, 4).
/// let x = DiagonalJet::<f64, 2, 2>::variable(3.0, 0);
/// let y = DiagonalJet::<f64, 2, 2>::variable(4.0, 1);
///
/// let f = x * x * x + y * y;            // x^3 + y^2
/// assert_eq!(f.value(), 43.0);
/// assert_eq!(f.derivative(1, 0), 27.0); // df/dx = 3x^2
/// assert_eq!(f.derivative(1, 1), 8.0);  // df/dy = 2y
/// assert_eq!(f.derivative(2, 0), 18.0); // d2f/dx2 = 6x
/// assert_eq!(f.derivative(2, 1), 2.0);  // d2f/dy2 = 2
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, thermite::ComponentVector, thermite::ErrorNorm)]
pub struct DiagonalJet<V, const K: usize, const N: usize> {
    /// The shared primal value.
    pub value: V,
    /// `deriv[k][i]` is the normalized pure derivative of order `k + 1` with
    /// respect to variable `i`. `deriv[0]` is the gradient.
    pub deriv: [[V; N]; K],
}

impl<V: Copy, const K: usize, const N: usize> DiagonalJet<V, K, N> {
    /// Highest derivative order tracked.
    pub const ORDER: usize = K;

    /// Number of independent variables.
    pub const VARS: usize = N;

    /// Builds a jet from a primal and its pure-derivative table.
    #[inline(always)]
    pub const fn new(value: V, deriv: [[V; N]; K]) -> Self {
        Self { value, deriv }
    }

    /// The primal value.
    #[inline(always)]
    pub const fn value(self) -> V {
        self.value
    }

    /// The gradient, `deriv[0]`. An order-zero jet (`K == 0`) has none, and asking for it does
    /// not compile.
    #[inline(always)]
    pub const fn gradient(self) -> [V; N] {
        const { assert!(K > 0, "an order-zero DiagonalJet carries no gradient") };
        self.deriv[0]
    }

    /// The normalized order-`k` pure coefficient for variable `i`, where
    /// `k = 0` is the primal.
    ///
    /// Takes `&self` deliberately: the convolutions call this in their hot
    /// loops, and a by-value receiver copies the whole struct per call once
    /// it is too large for LLVM to elide (measured as a memcpy storm at wide
    /// element types).
    ///
    /// # Panics
    /// If `k > K` or `i >= N`.
    #[inline(always)]
    pub fn coefficient(&self, k: usize, i: usize) -> V {
        if k == 0 { self.value } else { self.deriv[k - 1][i] }
    }
}

/// Un-normalized derivative extraction, for the scalar element types where
/// scaling by `k!` is expressible without a vector splat.
macro_rules! impl_scalar_derivative {
    ($($t:ty),*) => {$(
        impl<const K: usize, const N: usize> DiagonalJet<$t, K, N> {
            /// The raw pure derivative `d^k f / dx_i^k`.
            ///
            /// # Panics
            /// If `k > K` or `i >= N`.
            #[inline(always)]
            pub fn derivative(self, k: usize, i: usize) -> $t {
                self.coefficient(k, i) * (factorial(k) as $t)
            }
        }
    )*};
}

impl_scalar_derivative!(f32, f64);

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> DiagonalJet<V, K, N> {
    /// The zero jet.
    pub const ZERO: Self = Self {
        value: V::VAL_ZERO,
        deriv: [[V::VAL_ZERO; N]; K],
    };

    /// A constant: primal `re`, every derivative zero.
    #[inline(always)]
    pub const fn constant(re: V) -> Self {
        Self {
            value: re,
            deriv: [[V::VAL_ZERO; N]; K],
        }
    }

    /// The jet of the constant `1`.
    #[inline(always)]
    pub const fn one() -> Self {
        Self::constant(V::VAL_ONE)
    }

    /// Seeds independent variable `i`: primal `re`, with `df/dx_i = 1`.
    ///
    /// # Panics
    /// If `i >= N`.
    #[inline(always)]
    #[may_panic]
    pub fn variable(re: V, i: usize) -> Self {
        assert!(i < N, "jet variable index {i} out of range for N = {N}");
        let mut out = Self::constant(re);
        // An order-zero jet has nowhere to put the seed.
        if K > 0 {
            out.deriv[0][i] = V::VAL_ONE;
        }
        out
    }

    /// Reciprocal, `1 / self`, run independently down each column.
    #[inline(always)]
    pub fn recip(self) -> Self {
        let inv = V::VAL_ONE / self.value;

        let mut out = Self::ZERO;
        out.value = inv;

        let mut i = 0;
        while i < N {
            let mut k = 1;
            while k <= K {
                let mut acc = V::VAL_ZERO;
                let mut j = 1;
                while j <= k {
                    acc = self.coefficient(j, i).mul_adde(out.coefficient(k - j, i), acc);
                    j += 1;
                }
                out.deriv[k - 1][i] = -(acc * inv);
                k += 1;
            }
            i += 1;
        }
        out
    }

    /// Square root, run independently down each column.
    ///
    /// The primal must be positive (see [`TaylorJet::sqrt`](crate::TaylorJet::sqrt)).
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        let s0 = self.value.val_sqrt();
        let half_inv = V::VAL_ONE / (s0 + s0);

        let mut out = Self::ZERO;
        out.value = s0;

        let mut i = 0;
        while i < N {
            let mut k = 1;
            while k <= K {
                let mut acc = self.coefficient(k, i);
                let mut j = 1;
                while j < k {
                    // acc <- acc - s_j * s_{k-j}
                    acc = out.coefficient(j, i).nmul_adde(out.coefficient(k - j, i), acc);
                    j += 1;
                }
                out.deriv[k - 1][i] = acc * half_inv;
                k += 1;
            }
            i += 1;
        }
        out
    }
}

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> Neg for DiagonalJet<V, K, N> {
    type Output = Self;

    #[inline(always)]
    fn neg(mut self) -> Self {
        self.value = -self.value;
        let mut k = 0;
        while k < K {
            let mut i = 0;
            while i < N {
                self.deriv[k][i] = -self.deriv[k][i];
                i += 1;
            }
            k += 1;
        }
        self
    }
}

macro_rules! impl_componentwise {
    ($trait:ident, $method:ident, $op:tt) => {
        #[thermite::no_panic_all]
        impl<V: JetValue, const K: usize, const N: usize> $trait for DiagonalJet<V, K, N> {
            type Output = Self;

            #[inline(always)]
            fn $method(mut self, rhs: Self) -> Self {
                self.value = self.value $op rhs.value;
                let mut k = 0;
                while k < K {
                    let mut i = 0;
                    while i < N {
                        self.deriv[k][i] = self.deriv[k][i] $op rhs.deriv[k][i];
                        i += 1;
                    }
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
impl<V: JetValue, const K: usize, const N: usize> Mul for DiagonalJet<V, K, N> {
    type Output = Self;

    /// Per-axis truncated convolution over the column
    /// `[value, deriv[0][i], ..., deriv[K-1][i]]`.
    ///
    /// Correct precisely because single-variable Leibniz stays within one
    /// variable: `(fg)` differentiated `k` times along `x_i` needs only `f` and
    /// `g`'s own pure derivatives along `x_i`.
    ///
    /// The variable axis runs outermost and each column accumulates in one
    /// register. A row-major sweep with the variable axis innermost was
    /// measured WORSE at wide element types: it keeps every output row live
    /// at once and the accumulation spills. Wide is the regime
    /// that matters, and the 1-lane scalar case trades the other way and loses.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = Self::ZERO;
        out.value = self.value * rhs.value;
        let mut i = 0;
        while i < N {
            let mut k = 1;
            while k <= K {
                let mut acc = V::VAL_ZERO;
                let mut j = 0;
                while j <= k {
                    acc = self.coefficient(j, i).mul_adde(rhs.coefficient(k - j, i), acc);
                    j += 1;
                }
                out.deriv[k - 1][i] = acc;
                k += 1;
            }
            i += 1;
        }
        out
    }
}

#[thermite::no_panic_all]
impl<V: JetValue, const K: usize, const N: usize> Div for DiagonalJet<V, K, N> {
    type Output = Self;

    /// Per-axis version of [`TaylorJet`](crate::TaylorJet)'s division
    /// recurrence: `q_k = (a_k - sum_{j>=1} b_j q_{k-j}) / b_0`, run
    /// independently down each column.
    #[allow(clippy::suspicious_arithmetic_impl)]
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let inv = V::VAL_ONE / rhs.value;

        let mut out = Self::ZERO;
        // divided directly, so the primal is the plain quotient
        out.value = self.value / rhs.value;

        let mut i = 0;
        while i < N {
            let mut k = 1;
            while k <= K {
                let mut acc = self.coefficient(k, i);
                let mut j = 1;
                while j <= k {
                    // acc <- acc - b_j * q_{k-j}
                    acc = rhs.coefficient(j, i).nmul_adde(out.coefficient(k - j, i), acc);
                    j += 1;
                }
                out.deriv[k - 1][i] = acc * inv;
                k += 1;
            }
            i += 1;
        }
        out
    }
}

macro_rules! impl_assign {
    ($($trait:ident, $method:ident, $base:ident, $base_method:ident;)*) => {$(
        #[thermite::no_panic_all]
        impl<V: JetValue, const K: usize, const N: usize> $trait for DiagonalJet<V, K, N> {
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
