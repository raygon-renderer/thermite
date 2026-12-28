//! The math policy DSP code runs under by default.
//!
//! # Denormals
//!
//! Recursive filters, smoothers, resonators and feedback loops decay toward zero once
//! their input stops, and their state passes through the denormal range on the way.
//! Arithmetic on denormals is very slow on most x86 CPUs, so a silent tail can cost
//! more than a loud one. Every node removes denormals from its feedback state with
//! [`flush`](crate::math::flush), as its policy's
//! [`DenormalBehavior`] says:
//!
//! - `Ignore` when the hardware already flushes them: wrap processing in a
//!   [`DisableDenormals`](thermite::simd::DisableDenormals) guard (x86, aarch64) and run
//!   under [`IgnoreDenormals<DefaultDspPolicy>`](thermite::math::policy::policies::IgnoreDenormals).
//!   The flushes then compile away.
//! - `Crush` otherwise: two subtractions per state value, exact above about `2e-31`
//!   (`f32`) and `2e-292` (`f64`), far below any useful signal level. Below that it
//!   rounds to a grid of twice the smallest normal, so a slow decay can settle on a tiny
//!   normal value instead of 0 (for `f32`, about `5.9e-36` for a one-pole at
//!   `p = 0.999`, around -700 dB): no denormal cost and no measurable error, but test
//!   silence with a threshold, not `== 0`. `FlushToZero` reaches exactly 0, for a compare and a
//!   select more.
//!
//! [`DefaultDspPolicy`] picks per target: `Ignore` on aarch64, where denormals are
//! cheap on most cores, and `Crush` everywhere else (x86, and WASM, which cannot flush
//! in hardware). Core's own default is `Ignore` on aarch64 too.

use thermite::math::policy::{DefaultPolicy, DenormalBehavior, Policy, PolicyParameters};
use thermite::prelude::*;

/// [`DefaultPolicy`] with the denormal behavior for feedback DSP: `Ignore` on aarch64,
/// `Crush` elsewhere. The policy of every `tick` / `process` without a `_p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DefaultDspPolicy;

impl Policy for DefaultDspPolicy {
    const POLICY: PolicyParameters = PolicyParameters {
        denormal_behavior: if cfg!(target_arch = "aarch64") {
            DenormalBehavior::Ignore
        } else {
            DenormalBehavior::Crush
        },
        ..DefaultPolicy::POLICY
    };
}

/// True when `P` asks for the accurate form of a speed-versus-accuracy trade-off:
/// precision `Best` or `Reference`. Below that, kernels may multiply by a cached
/// reciprocal, reassociate sums into several accumulators and use `mul_adde`.
#[inline(always)]
pub const fn accurate<P: Policy>() -> bool {
    P::POLICY.precision.ge(thermite::math::policy::PrecisionPolicy::Best)
}

/// True when `P` allows crude optimizations: precision `Medium` or `Worst` (acceptable for
/// audio and visual work, not for scientific use), such as resyncing running sums less often.
#[inline(always)]
pub const fn crude<P: Policy>() -> bool {
    P::POLICY.precision.le(thermite::math::policy::PrecisionPolicy::Medium)
}

/// Knuth's 2Sum `(RN(a + b), error)` where the vector has bit access. Elsewhere (e.g.
/// composite types) the plain sum with a zero error, so compensation drops out and a plain
/// `V: FloatVector` bound suffices.
#[inline(always)]
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[thermite::no_panic]
pub(crate) fn two_sum<V: thermite::prelude::FloatVector>(a: V, b: V) -> (V, V) {
    let words = thermite::with_bits!([a, b]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
        let [a, b] = v;
        let (s, e) = a.two_sum(b);
        [W::cast_into(s), W::cast_into(e)]
    });
    match words {
        Some([s, e]) => (s, e),
        None => (a + b, V::ZERO),
    }
}

/// 2Product `(RN(a b), error)` with `p + e = a b` exactly where the vector has bit access.
/// Elsewhere the plain product with a zero error.
#[inline(always)]
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[thermite::no_panic]
pub(crate) fn two_prod<V: thermite::prelude::FloatVector>(a: V, b: V) -> (V, V) {
    let words = thermite::with_bits!([a, b]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
        let [a, b] = v;
        let (p, e) = a.two_prod(b);
        [W::cast_into(p), W::cast_into(e)]
    });
    match words {
        Some([p, e]) => (p, e),
        None => (a * b, V::ZERO),
    }
}

/// Knuth's 2Sum on scalar elements.
#[inline(always)]
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[thermite::no_panic]
pub(crate) fn two_sum_e<E: thermite::element::FloatElement>(a: E, b: E) -> (E, E) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `sum_j h[j] w[j]` as a compensated dot product (Ogita, Rump and Oishi, "Accurate sum and
/// dot product", SIAM J. Sci. Comput. 26(6), 2005, `Dot2`): as accurate as the plain dot
/// in twice the working precision, rounded once.
#[inline(always)]
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[thermite::no_panic]
pub(crate) fn dot2_splat<V: thermite::prelude::FloatVector>(h: &[V::Element], w: &[V]) -> V {
    let (mut s, mut c) = (V::ZERO, V::ZERO);
    for (&k, &v) in h.iter().zip(w) {
        let (p, pe) = two_prod(V::splat(k), v);
        let (t, se) = two_sum(s, p);
        s = t;
        c += pe + se;
    }
    s + c
}

/// `sum_i a[i] b[i]` as a compensated dot product (see [`dot2_splat`]), lane-wise.
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn dot2<V: thermite::prelude::FloatVector>(a: &[V], b: &[V]) -> V {
    let (mut s, mut c) = (V::ZERO, V::ZERO);
    for (&x, &y) in a.iter().zip(b) {
        let (p, pe) = two_prod(x, y);
        let (t, se) = two_sum(s, p);
        s = t;
        c += pe + se;
    }
    s + c
}
