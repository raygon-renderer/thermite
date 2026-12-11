//! FFT policies: compile-time knobs for codegen size, twiddle storage and generation, and
//! denormal handling, modelled on Thermite's math [`Policy`].
//!
//! A plan is generic over an [`FftPolicy`] (`Plan<E, P = DefaultFft>`). Its parameters are a
//! constant, so every choice prunes with `if const` and a policy never instantiates the paths
//! it turns off. Twiddle math runs under [`FftMathPolicy`], which takes only `use_native` and
//! `unroll_loops` from the FFT policy and fixes the rest.

use core::fmt::Debug;
use core::hash::Hash;
use core::marker::PhantomData;

use thermite::math::policy::policies::Precision;
use thermite::math::policy::{DenormalBehavior, Policy, PolicyParameters, UseNative};
use thermite_complex::Complex;

use crate::common::Radix;
use crate::twiddles::TwiddleStorage;
use crate::{Direction, FftReal, InputPolicy};

/// Customizable FFT policy parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FftPolicyParameters {
    /// How much hardware-native math the twiddle generation may use. See [`UseNative`].
    pub use_native: UseNative,

    /// If true, small transforms and stages run on generated straight-line bodies and
    /// unrolled codelets. If false, they fall back to the generic Stockham stages and the
    /// runtime prime loop: smaller code and faster builds, slower small transforms. Also
    /// forwarded to [`FftMathPolicy`].
    pub unroll_loops: bool,

    /// If true, every `execute*` call disables denormals at the CPU level for its duration
    /// ([`DisableDenormals`](thermite::simd::DisableDenormals)), restoring the previous state
    /// after. A no-op where the backend cannot (WASM, which runs denormals at full speed).
    /// The guard lives inside each dispatched execute body, so it costs nothing when off.
    /// When on, it is two control-register writes per call: for hot loops of tiny transforms,
    /// hold a guard around the loop instead. Same caveat as the core guard: LLVM assumes the
    /// default floating-point environment.
    pub disable_denormals: bool,

    /// How plans store their stage twiddles. See [`TwiddleStorage`].
    pub twiddles: TwiddleStorage,

    /// If true, twiddles are generated wider than the element type: in `f64` for `f32` plans,
    /// and as a double-double residual for `f64` plans (with the `compensated` feature). The
    /// stage, prologue, cross, chirp and filter tables follow this. The in-register codelets'
    /// small constant tables are always generated as [`DefaultFft`]'s.
    pub twiddle_widen: bool,

    /// The largest prime factor run by the generic `O(p^2)` codelet, capped at
    /// [`Radix::MAX_PRIME`]. Larger primes go to Rader or Bluestein.
    pub max_generic_prime: usize,

    /// The default input policy of plans built under this policy. Planners can still
    /// override it per plan.
    pub input: InputPolicy,
}

impl FftPolicyParameters {
    /// The [`DefaultFft`] policy's parameters. Custom policies can start from it with struct
    /// update syntax (`..FftPolicyParameters::DEFAULT`) and stay compilable when a parameter
    /// is added.
    pub const DEFAULT: FftPolicyParameters = FftPolicyParameters {
        use_native: UseNative::Basic,
        unroll_loops: true,
        disable_denormals: false,
        twiddles: TwiddleStorage::Flat,
        twiddle_widen: true,
        max_generic_prime: Radix::MAX_PRIME,
        input: InputPolicy::Preserve,
    };
}

/// FFT execution policy. Like [`Policy`], a constant so unused paths are compiled out.
pub trait FftPolicy: Debug + Clone + Copy + PartialEq + Eq + PartialOrd + Ord + Hash + 'static {
    /// The parameters of this policy.
    const PARAMS: FftPolicyParameters;
}

/// The default: fastest execution, flat twiddles, IEEE denormals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DefaultFft;

impl FftPolicy for DefaultFft {
    const PARAMS: FftPolicyParameters = FftPolicyParameters::DEFAULT;
}

/// Low memory: two-level twiddle tables of about `sqrt(N)` entries instead of about `N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct CompactFft;

impl FftPolicy for CompactFft {
    const PARAMS: FftPolicyParameters = FftPolicyParameters {
        twiddles: TwiddleStorage::Compact,
        ..FftPolicyParameters::DEFAULT
    };
}

/// Small code: no generated bodies or unrolled codelets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SizeFft;

impl FftPolicy for SizeFft {
    const PARAMS: FftPolicyParameters = FftPolicyParameters {
        unroll_loops: false,
        ..FftPolicyParameters::DEFAULT
    };
}

/// The math policy for twiddle generation under the FFT policy `P`.
///
/// [`Precision`] with the parts that cannot matter for twiddles switched off: the argument
/// is in half-turns within `[-2, 2]`, so there is no overflow or large-argument case to
/// check and no data-dependent branch worth taking, and `|w| = 1`, so no output is ever
/// subnormal. Precision and compensation stay at [`Precision`]'s. Only `use_native` and
/// `unroll_loops` come from `P`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FftMathPolicy<P>(PhantomData<P>);

impl<P: FftPolicy> Policy for FftMathPolicy<P> {
    const POLICY: PolicyParameters = PolicyParameters {
        check_overflow: false,
        avoid_branching: true,
        max_iterations: 1000,
        denormal_behavior: DenormalBehavior::Ignore,
        use_native: P::PARAMS.use_native,
        unroll_loops: P::PARAMS.unroll_loops,
        ..Precision::POLICY
    };
}

/// Whether plans under `P` run the generated straight-line bodies and unrolled codelets.
#[inline(always)]
pub(crate) const fn unrolled<P: FftPolicy>() -> bool {
    P::PARAMS.unroll_loops
}

/// Whether plans under `P` store two-level twiddle tables (and run their executors).
#[inline(always)]
pub(crate) const fn compact<P: FftPolicy>() -> bool {
    matches!(P::PARAMS.twiddles, TwiddleStorage::Compact)
}

/// Whether every dispatched execute under `P` flushes denormals for its duration.
#[inline(always)]
pub(crate) const fn flushes<P: FftPolicy>() -> bool {
    P::PARAMS.disable_denormals
}

/// Whether `P` runs the executors compiled into this crate for [`DefaultFft`]: unrolled, flat
/// twiddles, IEEE denormals. Other policies instantiate their own copies where they are used.
#[inline(always)]
pub(crate) const fn default_codegen<P: FftPolicy>() -> bool {
    unrolled::<P>() && !compact::<P>() && !flushes::<P>()
}

/// Calls the executor `$f` for `$P`'s codegen: `$default` (a call to a non-generic function, so
/// the default executors compile once, in this crate) or `$f::<UNROLL, COMPACT, FLUSH>(args)`.
/// An `if const` chain, so a policy instantiates only its own arm.
macro_rules! codegen_switch {
    ($P:ty, $default:expr, [$($f:tt)*], ($($arg:expr),* $(,)?)) => {{
        use $crate::policy::{compact as c, flushes as d, unrolled as u};
        if const { $crate::policy::default_codegen::<$P>() } {
            $default
        } else if const { u::<$P>() && c::<$P>() && d::<$P>() } {
            $($f)*::<true, true, true>($($arg),*)
        } else if const { u::<$P>() && c::<$P>() } {
            $($f)*::<true, true, false>($($arg),*)
        } else if const { u::<$P>() && d::<$P>() } {
            $($f)*::<true, false, true>($($arg),*)
        } else if const { c::<$P>() && d::<$P>() } {
            $($f)*::<false, true, true>($($arg),*)
        } else if const { c::<$P>() } {
            $($f)*::<false, true, false>($($arg),*)
        } else if const { d::<$P>() } {
            $($f)*::<false, false, true>($($arg),*)
        } else {
            $($f)*::<false, false, false>($($arg),*)
        }
    }};
}
pub(crate) use codegen_switch;

/// Calls `$f` for whether `$P` flushes denormals: `$default` (non-generic, compiled here) or
/// `$f::<true>(args)`. For the dispatched entries that only run generated bodies.
macro_rules! flush_switch {
    ($P:ty, $default:expr, [$($f:tt)*], ($($arg:expr),* $(,)?)) => {
        if const { $crate::policy::flushes::<$P>() } { $($f)*::<true>($($arg),*) } else { $default }
    };
}
pub(crate) use flush_switch;

/// Inside a dispatched execute body for backend `$S`: a
/// [`DisableDenormals`](thermite::simd::DisableDenormals) guard when `$D`, else `None` (an
/// `if const`, so nothing is emitted when off). Bind it to a named `_guard` so it lives to the
/// end of the body.
macro_rules! denormal_guard {
    ($S:ty, $D:expr) => {
        if const { $D } {
            // SAFETY: the kernels do not depend on subnormal arithmetic, and the guard restores
            // the previous state on drop.
            Some(unsafe { thermite::simd::DisableDenormals::<$S>::disable_denormals() })
        } else {
            None
        }
    };
}
pub(crate) use denormal_guard;

/// The plan-time view of a policy: its twiddle generators (under [`FftMathPolicy`]) and the
/// planning choices it makes. A value rather than a type parameter, so the plan builders
/// compile once per element type whatever the policy.
#[derive(Clone, Copy)]
pub(crate) struct PlanGen<E> {
    twiddle: fn(usize, usize, Direction) -> Complex<E>,
    delta: fn(usize, usize, Direction) -> Complex<E>,
    hi_lo: fn(usize, usize, Direction) -> (Complex<E>, Complex<E>),
    /// [`FftPolicyParameters::max_generic_prime`], capped at what the kernels run.
    pub max_prime: usize,
    /// [`FftPolicyParameters::unroll_loops`]: plan the generated bodies and codelets.
    pub unroll: bool,
    /// Two-level twiddle tables ([`TwiddleStorage::Compact`]).
    pub compact: bool,
}

impl<E: FftReal> PlanGen<E> {
    /// The plan-time view of `P`.
    #[must_use]
    pub(crate) const fn of<P: FftPolicy>() -> Self {
        let p = P::PARAMS.max_generic_prime;
        Self {
            twiddle: E::twiddle_p::<P>,
            delta: E::twiddle_delta_p::<P>,
            hi_lo: E::twiddle_hi_lo_p::<P>,
            max_prime: if p < Radix::MAX_PRIME { p } else { Radix::MAX_PRIME },
            unroll: unrolled::<P>(),
            compact: compact::<P>(),
        }
    }

    /// [`DefaultFft`]'s view.
    #[must_use]
    pub(crate) const fn default() -> Self {
        Self::of::<DefaultFft>()
    }

    /// This view with flat twiddle tables (for inner plans that keep them).
    #[must_use]
    pub(crate) const fn flat(&self) -> Self {
        Self { compact: false, ..*self }
    }

    /// [`FftReal::twiddle_p`] under the policy.
    #[inline]
    pub(crate) fn twiddle(&self, index: usize, modulus: usize, dir: Direction) -> Complex<E> {
        (self.twiddle)(index, modulus, dir)
    }

    /// [`FftReal::twiddle_delta_p`] under the policy.
    #[inline]
    pub(crate) fn twiddle_delta(&self, index: usize, modulus: usize, dir: Direction) -> Complex<E> {
        (self.delta)(index, modulus, dir)
    }

    /// [`FftReal::twiddle_hi_lo_p`] under the policy.
    #[inline]
    pub(crate) fn twiddle_hi_lo(&self, index: usize, modulus: usize, dir: Direction) -> (Complex<E>, Complex<E>) {
        (self.hi_lo)(index, modulus, dir)
    }
}
