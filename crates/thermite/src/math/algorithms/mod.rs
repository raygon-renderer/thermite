use crate::mask::GenericMask as _;

use super::*;

// Public so the module docs are reachable: they carry the three-discipline table explaining
// which driver a given kernel wants, which is the part that is easy to get wrong.
pub mod iterate;
pub mod roots;

pub use iterate::{lentz, prod_f, sum_counted, sum_f, sum_pair, sum_pair_counted, sum_ratio};
pub use roots::{Bounded, RelativeNewton, RootFinder, StandardNewton};

/// Newton's method for finding roots of a function.
///
/// Returns `(root, converged)`, where `converged` is a per-lane mask: a lane is `true` when it
/// reached `tolerance` within `P::POLICY.max_iterations`. That means `|f(x)| <= tolerance`
/// or, when bounds are given, a bracket that shrank to within `tolerance` or collapsed to
/// floating-point resolution. Use `converged.all()` to test for full convergence.
///
/// `root` always holds the best per-lane estimate; lanes that did not converge contain the latest
/// iterate. Each lane is tracked independently, so partial convergence is reported precisely.
///
/// The given function `f` should return a tuple `(f(x), f'(x))`, where `f(x)` is the function value
/// and `f'(x)` is its derivative at point `x`.
///
/// If bounds are provided, this will use a hybrid approach with bisection to ensure
/// the root remains within the specified bounds. If there are points where the derivative is zero,
/// this will help avoid divergence.
///
/// The bounds must form a bracket: `f(min)` and `f(max)` must have opposite signs. No assumption
/// is made about whether the function is increasing or decreasing. When `P::POLICY.check_overflow`
/// is set, a non-finite `f(x)` will not move the bracket, preventing a NaN/Inf from discarding the
/// root; otherwise `f` is assumed finite on the bracket.
///
/// This is [`StandardNewton`], wrapped in [`Bounded`] when `bounds` is `Some`. For roots that
/// span many binades, or tiny roots, use [`RelativeNewton`] from [`roots`] instead: the absolute
/// `|f(x)| <= tolerance` test can stop far from a root wherever `f` is small.
#[inline(always)]
pub fn newtons_method<V: FloatVector, P: Policy, F>(
    x: V,
    tolerance: V,
    active: V::Mask,
    bounds: Option<(V, V)>,
    f: F,
) -> (V, V::Mask)
where
    F: FnMut(V) -> (V, V),
{
    let finder = StandardNewton::new(tolerance);

    match bounds {
        Some((min, max)) => finder.bounded(min, max).solve::<P, F>(x, active, f),
        None => finder.solve::<P, F>(x, active, f),
    }
}

/// Accelerates a linearly converging series using Aitken's Δ^2 process.
///
/// Given a term-generating function `f(n)` that produces the n-th term of a series,
/// this computes partial sums and applies Aitken's delta-squared extrapolation to
/// accelerate convergence. For a series converging at geometric rate r, the accelerated
/// sequence converges at rate r^2.
///
/// Returns `Ok(sum)` when the extrapolated estimate converges within `tolerance`,
/// or `Err(best)` with the best estimate if the iteration limit is reached.
///
/// The extrapolation formula is:
/// ```text
///     S'_n = S_n - (S_{n+1} - S_n)^2 / (S_{n+2} - 2*S_{n+1} + S_n)
/// ```
///
/// When the denominator (second forward difference) is near zero, the raw partial sum
/// is used instead, as this indicates the sequence has already converged or is not
/// amenable to acceleration.
///
/// If the policy enables compensation (`use_compensation`), Kahan summation is used
/// for the underlying partial sum accumulation.
///
/// # Examples
///
/// Accelerating the slowly-converging Leibniz series
/// `$\frac{\pi}{4} = \sum_{n=0}^{\infty} \frac{(-1)^n}{2n+1}$`,
/// which needs on the order of `1/tolerance` terms when summed naively:
///
/// ```
/// use thermite::prelude::*;
/// use thermite::math::algorithms::aitken_sum;
/// use thermite::math::policy::policies::Precision;
///
/// type V = Vector<f64>;
///
/// let leibniz = |n: i64| {
///     let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
///     V::splat(sign / (2 * n + 1) as f64)
/// };
///
/// let sum = match aitken_sum::<V, Precision, _>(V::splat(1e-12), GenericMask::TRUTHY, 0, 100_000, leibniz) {
///     Ok(v) | Err(v) => v.extract::<0>(),
/// };
/// assert!((sum - core::f64::consts::FRAC_PI_4).abs() < 1e-10);
/// ```
#[inline(always)]
pub fn aitken_sum<V: FloatVector, P: Policy, F>(
    tolerance: V,
    active: V::Mask,
    start: i64,
    end: i64,
    mut f: F,
) -> Result<V, V>
where
    F: FnMut(i64) -> V,
{
    if active.none() {
        return Ok(V::ZERO);
    }

    let mut sum = V::ZERO;
    let mut c = V::ZERO; // Kahan compensation

    // Sliding window of three consecutive partial sums for Δ^2 extrapolation
    let mut s0 = V::ZERO;
    let mut s1 = V::ZERO;
    let mut s2;

    let mut n = start;
    let mut best = V::ZERO;
    let mut phase = 0u32; // counts how many partial sums we've accumulated in the current window

    let mut _iter = 0usize;
    while _iter < P::POLICY.max_iterations {
        V::_loop_hint();

        _iter += 1;
        if n >= end {
            break;
        }

        // Accumulate next term
        let mut term = f(n);
        let t = sum + term;

        if const { P::POLICY.use_compensation } {
            let abs_term = term.abs();
            sum.abs().cmp_lt(abs_term).swap(&mut sum, &mut term);
            c += (sum - t) + term;
        }

        sum = t;
        n += 1;

        let res = if const { P::POLICY.use_compensation } {
            sum + c
        } else {
            sum
        };

        // Fill the sliding window
        match phase {
            0 => {
                s0 = res;
                phase = 1;
                continue;
            }
            1 => {
                s1 = res;
                phase = 2;
                continue;
            }
            _ => {
                s2 = res;
            }
        }

        // Aitken's Δ^2 extrapolation
        let d1 = s1 - s0; // ΔS_n
        let d2 = s2 - s1; // ΔS_{n+1}
        let denom = d2 - d1; // Δ^2S_n = second forward difference

        // Where |denom| is too small, the sequence has effectively converged
        // or the extrapolation is numerically unstable, so fall back to the raw sum.
        let denom_ok = denom.abs().cmp_gt(tolerance);
        let a0 = (d2 * d2) / denom;
        let accelerated = s2 - a0;

        best = denom_ok.select(accelerated, s2);

        // Check convergence: |accelerated - s1_accelerated_prev| <= tolerance
        // We use the simpler check: |d2| <= tolerance (the raw sequence has converged)
        // OR the extrapolated value is stable (|s2 - accelerated| <= tolerance when denom is healthy)
        if (a0.zz(denom_ok).abs().cmp_le(tolerance) | !active).all() {
            return Ok(best);
        }

        // Slide the window
        s0 = s1;
        s1 = s2;
    }

    // If we never filled the window, just return the raw sum
    if phase < 2 {
        best = if const { P::POLICY.use_compensation } {
            sum + c
        } else {
            sum
        };
    }

    Err(best)
}

/// Reduces the elements of `values` in place using the binary operation `op` in O(n) steps, but
/// with a dependency depth of O(log n), allowing for better instruction-level parallelism.
///
/// The end result is stored in `values[0]`.
#[inline(always)]
pub fn reduce_in_place<V: Copy, F>(values: &mut [V], mut op: F)
where
    F: FnMut(V, V) -> V,
{
    let mut stride = 1;

    while stride < values.len() {
        let mut i = 0;
        let next_stride = stride << 1; // x2

        while i + stride < values.len() {
            values[i] = op(values[i], values[i + stride]);
            i += next_stride;
        }

        stride = next_stride;
    }
}

/// Reduces the elements of `values` using the binary operation `op` in O(n) steps, but
/// with a dependency depth of O(log n), allowing for better instruction-level parallelism.
///
/// The end result is returned.
#[inline(always)]
pub fn reduce_array<V: Copy, const N: usize, F>(mut values: [V; N], op: F) -> V
where
    F: FnMut(V, V) -> V,
{
    reduce_in_place(&mut values, op);

    values[0]
}

/// [`reduce_array`] over values produced on demand: `at(i)` is called once for
/// each `i in 0..N`, in order, and the results are reduced with `op` at
/// O(log n) dependency depth.
///
/// This is the shape for reducing across several arrays indexed in lockstep
/// (`|i| lo[i].cmp_le(p[i])`) without materializing the intermediate array by
/// hand. It uses a plain index loop rather than `core::array::from_fn`,
/// which does not reliably inline inside `target_feature` code.
#[inline(always)]
pub fn reduce_with<V: Copy, const N: usize, G, F>(mut at: G, op: F) -> V
where
    G: FnMut(usize) -> V,
    F: FnMut(V, V) -> V,
{
    let mut values = [const { core::mem::MaybeUninit::<V>::uninit() }; N];

    let mut i = 0;
    while i < N {
        values[i].write(at(i));
        i += 1;
    }

    // SAFETY: every slot 0..N was written above, and `V: Copy` so there is
    // nothing to drop.
    let values: &mut [V; N] = unsafe { &mut *values.as_mut_ptr().cast::<[V; N]>() };

    reduce_in_place(values, op);

    values[0]
}
