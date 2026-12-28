//! Newton-family root finders, composed from a stopping criterion and an optional bracket.
//!
//! ```ignore
//! let (t, converged) = RelativeNewton::new(tol)
//!     .bounded(V::ZERO, V::ONE)
//!     .solve::<P, _>(t0, active, |t| (f(t), f_prime(t)));
//! ```
//!
//! [`solve_halley`](RootFinder::solve_halley) runs the same loop with Halley's step, for a
//! closure that also returns `f''(x)`.
//!
//! The finders differ only in when a lane stops:
//!
//! | Finder | Stops when | Suits |
//! |---|---|---|
//! | [`StandardNewton`] | `\|f(x)\| <= tol` | roots whose scale is known, `f` of order one |
//! | [`RelativeNewton`] | `\|f(x)/f'(x)\| <= tol * \|x\|` | roots spanning many binades, tiny roots |
//!
//! An absolute residual test says nothing about `x` wherever `f` is small for a wide range of
//! `x`: `x^8 - 1e-300` has `|f| < 1e-15` everywhere below `x ~ 0.013`, so a `StandardNewton`
//! lane stops there, 36 orders of magnitude from the root. The relative step test is scale-free:
//! near a simple root the error after a Newton step is about the square of the step, so a step of
//! `tol * |x|` means `x` is already resolved to that precision.
//!
//! [`Bounded`] wraps either one with a bracket: Newton steps that leave it are replaced by
//! bisection, and a lane also stops once the bracket is within the inner finder's tolerance
//! (absolute or relative, to match) or collapses to floating-point resolution.

use crate::mask::GenericMask as _;

use super::super::*;

/// A Newton-family root finder: a stopping criterion plus a step rule, driven by
/// [`solve`](Self::solve).
///
/// The loop is written once, in `solve`, and implementors supply the hooks. `f` returns
/// `(f(x), f'(x))`. Lanes are tracked independently: a converged lane is frozen while the rest
/// keep iterating, and `solve` returns `(root, converged)` with `converged` per lane. The policy
/// supplies `max_iterations` and `check_overflow`.
pub trait RootFinder<V: FloatVector>: Sized {
    /// Called once before the loop with the initial guess, which it may adjust (a bracket
    /// clamps it). Only the lanes in `active` matter. The default returns it unchanged.
    #[inline(always)]
    fn init<F: FnMut(V) -> (V, V)>(&mut self, x: V, active: V::Mask, f: &mut F) -> V {
        let _ = (active, f);
        x
    }

    /// Lanes converged from the residual alone, before the Newton step is formed. Checked first
    /// so that when every lane has stopped the loop exits without the division.
    fn residual_converged(&self, x: V, fx: V) -> V::Mask;

    /// Lanes converged given the Newton step `step = f(x)/f'(x)`.
    fn step_converged(&self, x: V, step: V) -> V::Mask;

    /// Lanes converged given a bracket of this `width` around `x`. Only [`Bounded`] asks.
    fn width_converged(&self, x: V, width: V) -> V::Mask;

    /// Updates any per-iteration state from `(x, f(x))` and returns extra converged lanes. A
    /// bracket shrinks here. The default does nothing.
    #[inline(always)]
    fn observe<P: Policy>(&mut self, x: V, fx: V) -> V::Mask {
        let _ = (x, fx);
        V::Mask::FALSY
    }

    /// The next iterate from `x` and the Newton step. The default is the plain Newton step.
    #[inline(always)]
    fn next(&self, x: V, step: V) -> V {
        x - step
    }

    /// Runs the finder from `x0` on the lanes in `active`. Inactive lanes count as converged
    /// and keep their starting value, which the caller must discard.
    #[inline(always)]
    fn solve<P: Policy, F>(self, x0: V, active: V::Mask, mut f: F) -> (V, V::Mask)
    where
        F: FnMut(V) -> (V, V),
    {
        // If f'(x) is 0 this is +-inf or NaN; SIMD handles it non-trapping, a bracket
        // rejects it in favour of bisection, and an unbounded finder trusts it regardless.
        self.drive::<P, (), _, _>(
            x0,
            active,
            move |x| {
                let (y, d1) = f(x);
                (y, d1, ())
            },
            |y, y_prime, ()| y / y_prime,
        )
    }

    /// [`solve`](Self::solve) with Halley's step `2 f f' / (2 f'^2 - f f'')` in place of
    /// Newton's `f / f'`: `f` returns `(f(x), f'(x), f''(x))`. Convergence is cubic rather
    /// than quadratic, for two more multiplies per step and still one division, so it pays
    /// wherever `f''` is cheap (a polynomial, or a function whose derivatives share most of
    /// their work). The stopping criteria, bracket and bisection fallback are the same.
    #[inline(always)]
    fn solve_halley<P: Policy, F>(self, x0: V, active: V::Mask, f: F) -> (V, V::Mask)
    where
        F: FnMut(V) -> (V, V, V),
    {
        self.drive::<P, V, _, _>(x0, active, f, |y, d1, d2| {
            ((y + y) * d1) / (d1 + d1).mul_adde(d1, -(y * d2))
        })
    }

    /// The loop behind [`solve`](Self::solve) and [`solve_halley`](Self::solve_halley): `f`
    /// returns `(f(x), f'(x), extra)`, and `step` forms the step from all three.
    #[doc(hidden)]
    #[inline(always)]
    fn drive<P: Policy, X: Copy, F, S>(mut self, x0: V, active: V::Mask, mut f: F, step: S) -> (V, V::Mask)
    where
        F: FnMut(V) -> (V, V, X),
        S: Fn(V, V, X) -> V,
    {
        let mut x = {
            let mut value_slope = |x: V| {
                let (y, d1, _) = f(x);
                (y, d1)
            };
            self.init(x0, active, &mut value_slope)
        };

        if active.none() {
            return (x, active);
        }

        let mut converged = V::Mask::FALSY;

        for _ in 0..P::POLICY.max_iterations {
            V::_loop_hint();

            let (y, d1, extra) = f(x);

            // Lanes that converged on an earlier step stay frozen: re-testing an unchanged x
            // would re-stop a residual lane, but a step lane could be moved again.
            let mut stop = self.residual_converged(x, y) | !active | converged;
            stop |= self.observe::<P>(x, y);

            if stop.all() {
                return (x, stop);
            }

            let step = step(y, d1, extra);
            let next_x = self.next(x, step);

            // A lane converging on its step still takes that step: after it the error is about
            // step^2, so it is the better value to freeze. It takes the raw Newton step, not
            // `next`: an exact root (f(x) = 0) collapses a bracket onto x, and a zero step is
            // then "outside" it and would be replaced by bisection, moving off the root.
            let step_stop = self.step_converged(x, step) & !stop;

            x = stop.select(x, step_stop.select(x - step, next_x));
            converged = stop | step_stop;

            if converged.all() {
                return (x, converged);
            }
        }

        (x, converged)
    }

    /// Wraps this finder in a bracket `[min, max]`, which must contain a sign change of `f`.
    #[inline(always)]
    fn bounded(self, min: V, max: V) -> Bounded<Self, V> {
        Bounded {
            inner: self,
            min,
            max,
            min_is_negative: V::Mask::FALSY,
            bisection: min,
        }
    }
}

/// Stops a lane when `|f(x)| <= tolerance`, and with a bracket, also when the bracket width is
/// `<= tolerance`. See the [module docs](self) for when an absolute test misleads.
#[derive(Debug, Clone, Copy)]
pub struct StandardNewton<V> {
    /// Absolute tolerance on `|f(x)|` and on the bracket width.
    pub tolerance: V,
}

impl<V> StandardNewton<V> {
    /// A finder with the given absolute tolerance.
    #[inline(always)]
    pub const fn new(tolerance: V) -> Self {
        Self { tolerance }
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<V: FloatVector> RootFinder<V> for StandardNewton<V> {
    #[inline(always)]
    fn residual_converged(&self, _x: V, fx: V) -> V::Mask {
        fx.abs().cmp_le(self.tolerance)
    }

    #[inline(always)]
    fn step_converged(&self, _x: V, _step: V) -> V::Mask {
        V::Mask::FALSY
    }

    #[inline(always)]
    fn width_converged(&self, _x: V, width: V) -> V::Mask {
        width.cmp_le(self.tolerance)
    }
}

/// Stops a lane when the Newton step is within `tolerance * |x|`, and with a bracket, also when
/// the bracket width is. Scale-free, so tiny roots converge as cleanly as ones near 1.
///
/// A root at exactly zero never satisfies a relative test. There the bracket collapsing to
/// floating-point resolution (with [`Bounded`]) or an exact `f(x) = 0` step ends the lane.
#[derive(Debug, Clone, Copy)]
pub struct RelativeNewton<V> {
    /// Relative tolerance, typically a small multiple of `EPSILON`.
    pub tolerance: V,
}

impl<V> RelativeNewton<V> {
    /// A finder with the given relative tolerance.
    #[inline(always)]
    pub const fn new(tolerance: V) -> Self {
        Self { tolerance }
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<V: FloatVector> RootFinder<V> for RelativeNewton<V> {
    #[inline(always)]
    fn residual_converged(&self, _x: V, _fx: V) -> V::Mask {
        V::Mask::FALSY
    }

    #[inline(always)]
    fn step_converged(&self, x: V, step: V) -> V::Mask {
        step.abs().cmp_le(self.tolerance * x.abs())
    }

    #[inline(always)]
    fn width_converged(&self, x: V, width: V) -> V::Mask {
        width.cmp_le(self.tolerance * x.abs())
    }
}

/// A root finder confined to a bracket `[min, max]` over which `f` changes sign.
///
/// The initial guess is clamped into the bracket, the bracket shrinks around every iterate
/// (without assuming `f` is monotonic), and a Newton step that would leave it, including the
/// infinite step from `f'(x) = 0`, is replaced by the midpoint. A lane stops on the inner
/// finder's criteria, when the bracket is within the inner finder's width tolerance, or when it
/// has collapsed to floating-point resolution, which guarantees termination even for a
/// tolerance below one ulp.
///
/// With `check_overflow`, a non-finite `f(x)` leaves the bracket untouched, so a transient
/// NaN/inf cannot discard the root. Otherwise `f` is assumed finite on the bracket.
pub struct Bounded<T, V: FloatVector> {
    inner: T,
    min: V,
    max: V,
    min_is_negative: V::Mask,
    bisection: V,
}

impl<T: RootFinder<V>, V: FloatVector> RootFinder<V> for Bounded<T, V> {
    #[inline(always)]
    fn init<F: FnMut(V) -> (V, V)>(&mut self, x: V, active: V::Mask, f: &mut F) -> V {
        // Which side has f < 0, evaluated once and used throughout to shrink-wrap the bracket
        // without assuming monotonicity. f(max)'s sign is implied by the bracket invariant, so
        // it is only evaluated to check that invariant in debug builds.
        self.min_is_negative = f(self.min).0.is_negative();

        debug_assert!(
            ((self.min_is_negative ^ f(self.max).0.is_negative()) | !active).all(),
            "Bounded: bounds do not bracket a root (f(min) and f(max) must have opposite signs)"
        );

        self.inner.init(x.clamp(self.min, self.max), active, f)
    }

    #[inline(always)]
    fn residual_converged(&self, x: V, fx: V) -> V::Mask {
        self.inner.residual_converged(x, fx)
    }

    #[inline(always)]
    fn step_converged(&self, x: V, step: V) -> V::Mask {
        self.inner.step_converged(x, step)
    }

    #[inline(always)]
    fn width_converged(&self, x: V, width: V) -> V::Mask {
        self.inner.width_converged(x, width)
    }

    #[inline(always)]
    fn observe<P: Policy>(&mut self, x: V, fx: V) -> V::Mask {
        let mut stop = self.inner.observe::<P>(x, fx);

        // Replace the bound whose sign matches f(x). `x` is always inside [min, max] (clamped
        // guess, and every later step is bisection or an in-bracket Newton step), so this can never
        // widen the bracket. XOR: true where f(x) has f(max)'s sign, so x replaces max.
        let same_sign_as_max = fx.is_negative() ^ self.min_is_negative;

        if const { P::POLICY.check_overflow } {
            let live = fx.is_finite();
            self.min = ((!same_sign_as_max) & live).select(x, self.min);
            self.max = (same_sign_as_max & live).select(x, self.max);
        } else {
            self.min = same_sign_as_max.select(self.min, x);
            self.max = same_sign_as_max.select(x, self.max);
        }

        let width = self.max - self.min;

        // min + (max - min) / 2 avoids overflow and cancellation.
        self.bisection = width.mul_adde(V::HALF, self.min);

        // Within tolerance, or collapsed to FP resolution: the midpoint no longer lands strictly
        // inside, so the bracket cannot shrink further.
        stop |= self.inner.width_converged(x, width);
        stop |= self.bisection.cmp_le(self.min) | self.bisection.cmp_ge(self.max);

        stop
    }

    #[inline(always)]
    fn next(&self, x: V, step: V) -> V {
        let newton = self.inner.next(x, step);
        let inside = newton.cmp_gt(self.min) & newton.cmp_lt(self.max);

        inside.select(newton, self.bisection)
    }
}
