//! Quadrature policies: the tolerance, the adaptive integrator's switching thresholds, and
//! the knobs of the math the integrators do themselves, modelled on Thermite's math
//! [`Policy`] and thermite-fft's `FftPolicy`.
//!
//! The integrators' own math (tanh-sinh nodes past the tables) always runs at
//! [`Precision`] ([`QuadratureMath`]): an integral is no better than its nodes and weights,
//! and only `use_native` and `unroll_loops` come from the quadrature policy. The integrand's
//! math is the caller's own.

use core::fmt::Debug;
use core::hash::Hash;
use core::marker::PhantomData;

use thermite::LargeInt;
use thermite::element::FloatElement;
use thermite::math::RealMath;
use thermite::math::policy::policies::Precision;
use thermite::math::policy::{DenormalBehavior, Policy, PolicyParameters, UseNative};
use thermite::prelude::*;

/// A tolerance, relative to the `$L^1$` norm `$\int |f|$`, as a constant of the element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tolerance {
    /// `$\sqrt\varepsilon$`. Rules whose error squares each level (tanh-sinh, and the nested
    /// rules on smooth integrands) then land near `$\varepsilon$`.
    SqrtEpsilon,
    /// `$\varepsilon^{1/4}$`: about half the digits, a level or two sooner.
    FourthRootEpsilon,
    /// `k` times `$\varepsilon$`.
    Epsilon(u32),
    /// `num / den`, rounded once, for a tolerance independent of the element type
    /// (`Fraction(1, 1_000_000)`).
    Fraction(LargeInt, LargeInt),
}

#[thermite::no_panic_all]
impl Tolerance {
    /// This tolerance in `V`'s element type.
    #[inline(always)]
    pub fn value<V: RealMath>(self) -> V {
        match self {
            Tolerance::SqrtEpsilon => V::SQRT_EPSILON,
            Tolerance::FourthRootEpsilon => V::FOURTH_ROOT_EPSILON,
            Tolerance::Epsilon(k) => {
                <V as FloatConsts>::EPSILON * V::splat(<V::Element as FloatElement>::from_int(k as LargeInt))
            }
            Tolerance::Fraction(num, den) => V::splat(<V::Element as FloatElement>::from_ratio(num, den)),
        }
    }
}

/// Customizable quadrature policy parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuadraturePolicyParameters {
    /// The tolerance every rule stops at, relative to `$\int |f|$`.
    pub tolerance: Tolerance,

    /// Tanh-sinh stopped at a tolerance `$\tau$` is typically accurate to about `$\tau^2$`,
    /// because its error squares each level. The other rules, on an integrand they converge
    /// on only algebraically, stop with their error near `$\tau$`. When true, [`Auto`] holds
    /// them to what tanh-sinh would deliver, `$\max(\tau^2, k\varepsilon)$` with `k` =
    /// [`floor`](Self::floor). Without it, `Auto`'s non-tanh-sinh results returned 88-179 ulp
    /// on endpoint singularities at `$\tau = \sqrt\varepsilon$`.
    ///
    /// [`Auto`]: super::Auto
    pub squared: bool,
    /// The floor of the squared tolerance, in multiples of `$\varepsilon$`.
    pub floor: u32,

    /// Per lane, [`Auto`](super::Auto)'s Patterson stage stops a lane whose error shrinks by
    /// less than this factor from one level to the next: it converges only algebraically, and
    /// tanh-sinh will do better.
    pub bail_ratio: u32,
    /// Per lane, the last Patterson level [`Auto`](super::Auto) tries before tanh-sinh, 2 to 6
    /// (15 to 255 points). Past 4 (63 points), an integrand that has not converged is cheaper
    /// on tanh-sinh.
    pub patterson_levels: u32,

    /// Gauss-Kronrod panels report a scaled error estimate,
    /// `$\int|f| \min(1, (200 |K - G| / \int|f|)^{3/2})$`, floored at `$\varepsilon \int|f|$`,
    /// instead of `$|K - G|$`, which measures the coarser rule's error and overstates the
    /// finer one's by orders of magnitude. QUADPACK scales by `$\int|f - \bar f|$`, but this
    /// uses `$\int|f|$`, which the panels already carry.
    pub scaled_error: bool,

    /// Adaptive: a nested panel is raised a level while its error drops by at least this
    /// factor per level.
    pub raise_ratio: u32,
    /// Adaptive: a freshly bisected panel keeping more than `1 / split_ratio` of its parent's
    /// error is converging slowly (a smooth one keeps a tiny fraction).
    pub split_ratio: u32,
    /// Adaptive: a slowly converging panel touching an endpoint switches to tanh-sinh from
    /// this bisection depth on. Earlier, an interior kink near the end would be mistaken for an
    /// endpoint singularity. Each step deeper costs a true endpoint singularity one bisection
    /// and halves the band near the end where a kink is mistaken.
    pub tanh_sinh_depth: u8,
    /// Adaptive: before that depth, a child panel at an endpoint keeping more than
    /// `1 / endpoint_ratio` of its parent's error switches to tanh-sinh at once. An endpoint
    /// power singularity keeps half or more. Off (0) by default: it also sends a flat but
    /// smooth end like `$e^{-1/x}$` to tanh-sinh, which costs more than it saves elsewhere,
    /// and below 2 it catches kinks.
    pub endpoint_ratio: u32,
    /// Adaptive: an interior panel that has been the only slowly converging child this many
    /// bisections in a row is searched for a singularity. One found becomes the shared end of
    /// two tanh-sinh segments, its offsets exact. 0 turns the search off.
    pub locate_chain: u8,
    /// Adaptive: how much `|f|` must grow from the search's first grid to its last for the
    /// peak to count as a singularity rather than a kink or a smooth maximum.
    pub locate_growth: u32,
    /// Learning (`QuadraturePlanner::learn_lanes_in`): a nested panel at least this many
    /// bisections deep, deeper than its neighbours, marks a kink or a jump, and its boundary is
    /// learned as a breakpoint. Smooth integrands rarely bisect more than a few times.
    pub learn_depth: u8,
    /// Adaptive: a tanh-sinh panel takes another level while its error drops by at least this
    /// factor (past level 4), and is bisected back to Gauss-Kronrod when not.
    pub tanh_sinh_ratio: u32,
    /// Adaptive: a tanh-sinh panel whose edge term is at least `1 / edge_ratio` of its error
    /// cannot improve (the format cannot place nodes closer to the end) and is left as is.
    pub edge_ratio: u32,
    /// Tanh-sinh stops only on a level whose difference from the last also looks converged:
    /// either it squared, as it does on a smooth integrand, or the trend of the last two
    /// differences predicts it. An interior kink makes the levels converge slowly and
    /// oscillate, and two of them can agree by accident well below the true error. A difference
    /// below `1 / trend_margin` of the tolerance is accepted without the check: an accident
    /// that far below is unlikely, and the check would cost a level (twice the evaluations).
    /// 1 turns the check off, 0 always applies it.
    pub trend_margin: u32,
    /// Adaptive: the deepest bisection.
    pub max_depth: u8,
    /// Adaptive: the most refinements in one integration.
    pub max_refinements: usize,
    /// Adaptive: a run that ends in [`Outcome::Overflow`](super::Outcome::Overflow) runs again on
    /// `f` scaled down by a power of 2 (`$2^{-64}$`, `$2^{-32}$` in binary32), the result scaled
    /// back: the node sums can overflow on an integral that fits. A cold path costing nothing
    /// until an overflow, and then a second run.
    pub rescale_on_overflow: bool,

    /// How much hardware-native math the integrators' own math may use. See [`UseNative`].
    pub use_native: UseNative,
    /// Forwarded to [`QuadratureMath`].
    pub unroll_loops: bool,
}

impl QuadraturePolicyParameters {
    /// The [`DefaultQuadrature`] policy's parameters. Custom policies can start from it with
    /// struct update syntax (`..QuadraturePolicyParameters::DEFAULT`) and stay compilable
    /// when a parameter is added.
    pub const DEFAULT: QuadraturePolicyParameters = QuadraturePolicyParameters {
        tolerance: Tolerance::SqrtEpsilon,
        squared: true,
        floor: 8,
        bail_ratio: 16,
        patterson_levels: 4,
        scaled_error: true,
        raise_ratio: 64,
        split_ratio: 8,
        tanh_sinh_depth: 2,
        endpoint_ratio: 0,
        locate_chain: 4,
        locate_growth: 1 << 20,
        learn_depth: 8,
        tanh_sinh_ratio: 4,
        edge_ratio: 2,
        trend_margin: 16,
        max_depth: 40,
        max_refinements: 1 << 14,
        rescale_on_overflow: true,
        use_native: UseNative::Basic,
        unroll_loops: true,
    };
}

/// A quadrature policy. Like [`Policy`], a constant, so the choices fold.
pub trait QuadraturePolicy: Debug + Clone + Copy + PartialEq + Eq + PartialOrd + Ord + Hash + 'static {
    /// The parameters of this policy.
    const PARAMS: QuadraturePolicyParameters;
}

/// The default: `$\sqrt\varepsilon$` relative to `$\int |f|$`, which typically converges to
/// about `$\varepsilon$`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DefaultQuadrature;

impl QuadraturePolicy for DefaultQuadrature {
    const PARAMS: QuadraturePolicyParameters = QuadraturePolicyParameters::DEFAULT;
}

/// About half the digits: `$\varepsilon^{1/4}$`, and no squaring in [`Auto`](super::Auto).
/// Its adaptive form switches to tanh-sinh at depth 4: at this tolerance a kink or interior
/// singularity near an end, mistaken for an endpoint singularity, would otherwise be accepted
/// after a few tanh-sinh levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FastQuadrature;

impl QuadraturePolicy for FastQuadrature {
    const PARAMS: QuadraturePolicyParameters = QuadraturePolicyParameters {
        tolerance: Tolerance::FourthRootEpsilon,
        squared: false,
        tanh_sinh_depth: 4,
        ..QuadraturePolicyParameters::DEFAULT
    };
}

/// The math policy of the integrators' own math under `Q`.
///
/// [`Precision`] with the parts that cannot matter for nodes switched off: the arguments are
/// bounded (`t` within the tables' `[0, T]`, `T` 4 or 6), so there is no overflow or
/// large-argument case to check and no data-dependent branch worth taking, and the smallest
/// quantity formed, `$q = e^{-\pi \sinh t}$`, stays normal in both formats (`$e^{-86}$` in
/// binary32, `$e^{-634}$` in binary64). Precision and compensation stay at [`Precision`]'s.
/// Only `use_native` and `unroll_loops` come from `Q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct QuadratureMath<Q>(PhantomData<Q>);

impl<Q: QuadraturePolicy> Policy for QuadratureMath<Q> {
    const POLICY: PolicyParameters = PolicyParameters {
        check_overflow: false,
        avoid_branching: true,
        max_iterations: 1000,
        denormal_behavior: DenormalBehavior::Ignore,
        use_native: Q::PARAMS.use_native,
        unroll_loops: Q::PARAMS.unroll_loops,
        ..Precision::POLICY
    };
}

/// `Q`'s tolerance in `V`.
#[inline(always)]
#[thermite::no_panic]
pub fn tolerance<Q: QuadraturePolicy, V: RealMath>() -> V {
    Q::PARAMS.tolerance.value::<V>()
}

/// [`nested_tolerance`] when `SQUARED`, else [`tolerance`]. Form it inside the dispatched
/// integrator: outside, the vector arithmetic runs at the baseline ISA.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn rule_tolerance<Q: QuadraturePolicy, V: RealMath, const SQUARED: bool>() -> V {
    if const { SQUARED } {
        nested_tolerance::<Q, V>()
    } else {
        tolerance::<Q, V>()
    }
}

/// The difference below which tanh-sinh stops without its trend check
/// ([`trend_margin`](QuadraturePolicyParameters::trend_margin)).
#[inline(always)]
#[thermite::no_panic]
pub(super) fn trend_quiet<Q: QuadraturePolicy, V: RealMath>() -> V {
    if const { Q::PARAMS.trend_margin == 0 } {
        V::ZERO
    } else {
        tolerance::<Q, V>()
            / V::splat(<V::Element as FloatElement>::from_int(
                Q::PARAMS.trend_margin as LargeInt,
            ))
    }
}

/// The tolerance [`Auto`](super::Auto) holds the rules other than tanh-sinh to.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn nested_tolerance<Q: QuadraturePolicy, V: RealMath>() -> V {
    let t = tolerance::<Q, V>();
    if const { Q::PARAMS.squared } {
        let floor =
            <V as FloatConsts>::EPSILON * V::splat(<V::Element as FloatElement>::from_int(Q::PARAMS.floor as LargeInt));
        (t * t).max(floor)
    } else {
        t
    }
}
