#![cfg_attr(docsrs, feature(doc_cfg))]

//! ISA-portable SIMD FFT built on Thermite's generic vector traits.
//!
//! One generic kernel source compiles to SSE2/SSE4.2/AVX2 (and opt-in AVX-512), NEON,
//! WASM SIMD128 and scalar, selected by runtime dispatch, and instantiates unchanged at the
//! composite element types (`Dual` for a differentiable FFT, `Compensated` for
//! a double-double FFT that doubles as this crate's accuracy oracle).
//!
//! # Conventions (fixed, everything else is built on them)
//!
//! ## Sign
//!
//! The forward transform is
//!
//! ```math
//! X_j = \sum_{k=0}^{N-1} x_k e^{-2 \pi i jk / N}
//! ```
//!
//! i.e. forward carries the _negative_ exponent, the same sign convention as FFTW,
//! NumPy and RustFFT. The inverse carries the positive exponent and is
//! **unnormalized by default** (see [`Normalization`]).
//!
//! ## Layout
//!
//! The stage kernels work on planar blocks: a [`Complex<V>`] from `thermite-complex`,
//! `#[repr(C)] { re: V, im: V }`, i.e. split _within_ a register and interleaved
//! _across_ registers. One block holds one bin of `V::LANES` independent transforms
//! ("lane-major"), so butterflies are pure lane-wise vector ops (`a + b`, `a - b`,
//! `d * w` on the type itself). The direction is baked into a plan's twiddles.
//!
//! # Which entry point
//!
//! | You have | Plan with | Run with |
//! |---|---|---|
//! | one complex signal, `[Complex<E>]` | [`Planner::plan_single`] | [`SinglePlan::execute`], [`SinglePlan::execute_to`] |
//! | many complex signals back to back | [`Planner::plan_single`] | [`SinglePlan::execute_batched_aos`] |
//! | many complex signals you can keep lane-major | [`Planner::plan`] | [`Plan::execute_batched`] |
//! | one real signal, `[E]` | [`Planner::plan_real_single`] | [`RealSinglePlan::execute_r2c`], [`RealSinglePlan::execute_c2r`] |
//! | many real signals back to back | [`Planner::plan_real_single`] | [`RealSinglePlan::execute_r2c_many`], [`RealSinglePlan::execute_c2r_many`] |
//! | many real signals lane-major | [`Planner::plan_real`] | [`RealPlan::execute_batched`] |
//! | a row-major N-D array | [`Planner::plan_nd`], [`Planner::plan_real_nd`] | [`PlanNd::execute`], [`RealPlanNd::execute_r2c`], [`RealPlanNd::execute_c2r`] |
//! | a length known at compile time, no allocation | [`FixedFft::new`], [`FixedRfft`] | [`FixedFft::process`] |
//! | code already inside `#[thermite::dispatch]`, or `Dual` / `Compensated` elements | [`Planner::plan`], [`Planner::plan_real`] | [`execute_generic`], [`execute_real_generic`], [`execute_nd_generic`] |
//!
//! `E` is `f32` or `f64` in every row except the last, which takes any [`FftReal`].
//! [`SinglePlan::execute_batched_aos`] decides per length whether to run one single transform
//! per signal or the lane-major kernel, while [`Plan::execute_batched_aos`] always runs the
//! lane-major kernel.
//!
//! ## Three layers
//!
//! Each layer has its own buffer type, so the layout is part of the signature.
//!
//! 1. **Vector API**, `&[C]` blocks: [`execute_generic`] and [`execute_real_generic`], plus
//!    their `_p` policy forms. The caller is already inside a `#[thermite::dispatch]` context
//!    and picks the complex vector type `C`. Block `k` is bin `k` of `C::LANES` signals.
//!    These are plain generic functions, so they also run at `Complex<Dual<..>>` and
//!    `Complex<Compensated<..>>`. [`execute_nd_generic`] is the N-D member, and it's the odd
//!    one out: its array is row-major AoS, because the axis passes load lane-major strips
//!    straight out of it without a transpose. Only its working buffers are blocks.
//! 2. **Lane-major, runtime-dispatched**, [`LaneMajor`]: [`Plan::execute_batched`] and
//!    [`RealPlan::execute_batched`] pick the backend at run time and run at its native width,
//!    [`Planner::lanes`] transforms per group (8 for `f32` on AVX2, for example). The plan
//!    builds the buffer ([`Plan::make_buffer`], [`RealPlan::make_signal_buffer`],
//!    [`RealPlan::make_spectrum_buffer`]), so it's aligned by construction. Fill and read it
//!    with its `pack*` / `unpack*` methods, or view it as blocks with [`LaneMajor::as_blocks`].
//!    The packing is scalar code, so it pays off only when the data stays lane-major across
//!    many transforms.
//! 3. **Plain AoS**, `&[Complex<E>]` (or `&[E]` for real signals): [`SinglePlan`],
//!    [`RealSinglePlan`], [`Plan::execute_batched_aos`], [`PlanNd`], [`RealPlanNd`] and
//!    [`FixedFft`]. There's no alignment requirement. The layout change is fused into the
//!    first and last stages, and small lengths run in-register codelets directly on the
//!    interleaved data.
//!
//! # Scratch
//!
//! Every plan sizes its own scratch. `scratch_len()` gives the count in complex values for the
//! plan's main entry points, and `make_scratch()` allocates that much as a zeroed,
//! [`ALIGN`]-aligned [`AlignedComplex`]. Entries that need a different amount have their own
//! pair:
//!
//! - `destroying_scratch_len` / `make_destroying_scratch` for the `*_destroying` entries.
//! - `batched_aos_scratch_len` / `make_batched_aos_scratch` for the AoS batches.
//! - `scratch_blocks()` for the vector API, which counts in blocks instead
//!   ([`Plan::scratch_blocks`], [`RealPlan::scratch_blocks`]).
//! - [`PlanNd::make_scratch`] and [`RealPlanNd::make_scratch`], which return their own types.
//! - [`FixedScratch`] for [`FixedFft`], which makes one on the stack if you don't pass it.
//!
//! Every length check is "at least", so allocate once and reuse. One buffer as long as the
//! largest `scratch_len` serves several plans. The contents belong to the kernels and every
//! call clobbers them.
//!
//! Keep in mind that lane-major sizes scale with this machine's lane count, which is only
//! known at run time. Ask the plan for a size rather than computing one.
//!
//! # Policies
//!
//! Every plan and planner carries an [`FftPolicy`] as a type parameter, [`DefaultFft`] unless
//! you pick another. A policy is a constant, so a path it turns off is never compiled.
//!
//! | Policy | What changes |
//! |---|---|
//! | [`DefaultFft`] | The fastest code. Flat twiddle tables of about `N` entries, IEEE denormals. |
//! | [`CompactFft`] | Two-level twiddle tables, on the order of `sqrt(N)` entries, for callers short on memory. Large plans stay on the flat Stockham chain, since the two-pass forms need a full-size cross-twiddle table. |
//! | [`SizeFft`] | No generated straight-line bodies or unrolled codelets. A much smaller binary, but small transforms run slower. From about a thousand points up the speed is the same. |
//!
//! [`Planner::with_policy`] builds a planner for one. A custom policy is a type with
//! [`FftPolicyParameters`], and it should start from [`FftPolicyParameters::DEFAULT`] so it
//! keeps compiling when a parameter is added:
//!
//! ```
//! use thermite_fft::{Direction, FftPolicy, FftPolicyParameters, Planner};
//!
//! #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
//! struct FlushDenormals;
//!
//! impl FftPolicy for FlushDenormals {
//!     const PARAMS: FftPolicyParameters = FftPolicyParameters {
//!         disable_denormals: true,
//!         ..FftPolicyParameters::DEFAULT
//!     };
//! }
//!
//! let planner = Planner::<f32>::with_policy::<FlushDenormals>();
//! let plan = planner.plan(48, Direction::Forward);
//! assert_eq!(plan.len(), 48);
//! ```
//!
//! [`DefaultFft`]'s executors are compiled once, in this crate. Any other policy's executors
//! are instantiated in the crate that uses the policy, so that crate pays the build time.
//!
//! # Destroying the input
//!
//! A planner built with [`with_input(InputPolicy::Destroy)`](Planner::with_input) makes plans
//! whose `*_destroying` entries ([`SinglePlan::execute_to_destroying`],
//! [`Plan::execute_batched_to_destroying`]) may use the input buffer as scratch. The output
//! is bit-identical to the preserving call.
//!
//! What it buys is memory. A lane-major mixed-radix plan below the two-pass sizes needs no
//! scratch at all, and the large two-pass transforms keep their intermediate in the input, so
//! `destroying_scratch_len` drops to their strip buffers. When the smaller working set then
//! fits in cache, the call gets faster as well.
//!
//! However, it only covers those two cases. The single two-pass form stops destroying above
//! 32 MB of signal by default (beyond the L3, streaming the intermediate out wins). Every
//! other plan kind, and the non-destroying entries of a `Destroy` plan, run as they would
//! under `Preserve`.
//!
//! # Plan cache
//!
//! `plan_*` builds a new plan on every call. The `cached_*` forms ([`Planner::cached_plan`],
//! [`Planner::cached_real`], `cached_single`, `cached_real_single`, `cached_nd` and
//! `cached_real_nd`) keep plans in the planner and hand out `&Arc`, so with one long-lived
//! planner each plan is built once per key.
//!
//! There is no global cache. A cache lives exactly as long as its planner, and it's unbounded
//! (a 2^24-point plan holds about 2^24 twiddles), so trim it with [`Planner::clear_cache`] or
//! [`Planner::retain_cached`] if plans pile up.
//!
//! # Examples
//!
//! One complex signal, in place and out of place:
//!
//! ```
//! use thermite_complex::Complex;
//! use thermite_fft::{Direction, Planner};
//!
//! let planner = Planner::<f32>::new();
//! let fft = planner.plan_single(1000, Direction::Forward);
//! let mut scratch = fft.make_scratch();
//!
//! let mut x = vec![Complex::new(0.0f32, 0.0); 1000];
//! x[0] = Complex::new(1.0, 0.0);
//!
//! let mut spectrum = vec![Complex::new(0.0f32, 0.0); 1000];
//! fft.execute_to(&x, &mut spectrum, &mut scratch); // `x` is left as it was
//! fft.execute(&mut x, &mut scratch); // in place
//!
//! // The spectrum of an impulse is flat.
//! for z in x.iter().chain(&spectrum) {
//!     assert!((z.re - 1.0).abs() < 1e-6 && z.im.abs() < 1e-6);
//! }
//! ```
//!
//! Many signals at once, lane-major. One group is [`Planner::lanes`] transforms:
//!
//! ```
//! use thermite_complex::Complex;
//! use thermite_fft::Planner;
//!
//! let planner = Planner::<f64>::new();
//! let plan = planner.plan_forward(256);
//! let mut data = plan.make_buffer(2); // two groups
//! let mut scratch = plan.make_scratch();
//!
//! let signal: Vec<Complex<f64>> = (0..256).map(|k| Complex::new(k as f64, 0.0)).collect();
//! for t in 0..data.transforms() {
//!     data.pack_signal(t, &signal);
//! }
//!
//! plan.execute_batched(&mut data, &mut scratch);
//!
//! let mut spectrum = vec![Complex::new(0.0, 0.0); 256];
//! data.unpack(0, &mut spectrum);
//! assert!((spectrum[0].re - 255.0 * 256.0 / 2.0).abs() < 1e-6);
//! ```
//!
//! Real signals through the vector API, called from your own dispatched function. This is how
//! `thermite-audio`'s lane convolver runs its transforms. Signal block `n` holds samples `2n`
//! and `2n + 1` of every lane in `re` and `im`, so viewed as scalars the buffer is plain
//! `[sample][lane]`:
//!
//! ```
//! use thermite::prelude::*;
//! use thermite_complex::{Complex, RealFloatVector};
//! use thermite_fft::{FftReal, Planner, RealPlan, execute_real_generic};
//!
//! #[thermite::dispatch(V)]
//! fn forward<V: RealFloatVector>(plan: &RealPlan<V::Element>, signal: &[Complex<V>], spectrum: &mut [Complex<V>], scratch: &mut [Complex<V>])
//! where
//!     V::Element: FftReal,
//! {
//!     execute_real_generic::<Complex<V>>(plan, signal, spectrum, scratch);
//! }
//!
//! // Any vector type works. This one is four lanes on every machine.
//! type V = thermite::backend::scalar::f64x4;
//!
//! let n = 64;
//! let plan = Planner::<f64>::new().plan_real_forward(n);
//! let zero = Complex { re: V::ZERO, im: V::ZERO };
//! let mut signal = vec![zero; n / 2];
//! let mut spectrum = vec![zero; plan.bins()];
//! let mut scratch = vec![zero; plan.scratch_blocks()];
//!
//! signal[0].re = V::splat(1.0); // an impulse at sample 0, in every lane
//! forward::<V>(&plan, &signal, &mut spectrum, &mut scratch);
//! let bin = spectrum[5];
//! assert!((bin.re.extract::<0>() - 1.0).abs() < 1e-12 && bin.im.extract::<0>().abs() < 1e-12);
//! ```

#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(
    // Kernels take several buffers plus their geometry and direction.
    clippy::too_many_arguments,
    // Plan-time entry-point signatures, each written once where it is stored.
    clippy::type_complexity
)]

extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

// The implementation modules. Public only with the unstable `internals` feature (this crate's
// own tests and benches). The API is the re-exports below.
#[cfg(any(test, feature = "internals"))]
pub mod internals;
#[cfg(not(any(test, feature = "internals")))]
#[allow(dead_code, reason = "the probes and oracles in here are reached only through the `internals` feature")]
mod internals;
pub mod fixed;

// Crate-internal paths (`crate::plan`, ...) to the modules behind `internals`.
use internals::{
    algorithm, buffers, cache, common, interleaved, interleaved_c2, multidim, plan, policy, scalar_ref, small,
    small_planar, small_real, stage_bodies, tuning, twiddles, vector_utils,
};

pub use algorithm::real::{
    RealPlan, RealSinglePlan, execute_real_generic, execute_real_generic_p, try_execute_real_generic, try_execute_real_generic_p,
};
pub use algorithm::single::AosComplex;
pub use algorithm::stockham::RealElement;
pub use buffers::{ALIGN, AlignedComplex, LaneMajor};
pub use common::{ExecuteError, Radix};
pub use fixed::{FixedElement, FixedFft, FixedRealElement, FixedRfft, FixedScratch};
pub use multidim::{
    NdScratch, PlanNd, RealNdScratch, RealPlanNd, execute_nd_generic, execute_nd_generic_p, try_execute_nd_generic, try_execute_nd_generic_p,
};
pub use plan::{Plan, PlanCore, Planner, SinglePlan, execute_generic, execute_generic_p, try_execute_generic, try_execute_generic_p};
pub use policy::{CompactFft, DefaultFft, FftMathPolicy, FftPolicy, FftPolicyParameters, SizeFft};
pub use twiddles::TwiddleStorage;

use thermite::element::FloatElement;
use thermite_complex::Complex;

/// Which direction a plan transforms in.
///
/// The sign of the twiddle exponent is the only difference between the two. A plan bakes it
/// into its twiddle tables, so both directions run the same kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// `X_j = sum_k x_k e^{-2 pi i jk / N}`
    Forward,
    /// `x_k = sum_j X_j e^{+2 pi i jk / N}` (unnormalized unless the plan says otherwise)
    Inverse,
}

impl Direction {
    /// The sign of the exponent: `-1.0` forward, `+1.0` inverse.
    #[inline]
    #[must_use]
    pub const fn sign(self) -> f64 {
        match self {
            Direction::Forward => -1.0,
            Direction::Inverse => 1.0,
        }
    }

    /// The opposite direction.
    #[inline]
    #[must_use]
    pub const fn reversed(self) -> Self {
        match self {
            Direction::Forward => Direction::Inverse,
            Direction::Inverse => Direction::Forward,
        }
    }
}

/// Scale factor applied after a transform.
///
/// The default is [`Normalization::None`] in both directions, which means a
/// forward-then-inverse roundtrip multiplies the input by `N`. FFTW and RustFFT
/// behave the same way, while NumPy normalizes the inverse by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Normalization {
    /// No scaling. Roundtrip yields `N * x`.
    #[default]
    None,
    /// Scale by `1/N`. Applied to whichever direction the plan is for.
    Unitary,
    /// Scale by `1/sqrt(N)`, so that both directions are unitary and Parseval
    /// holds without a correction factor.
    Symmetric,
}

/// What an out-of-place execute may do with its input buffer.
///
/// A planner option ([`Planner::with_input`]), stored on [`Plan`] and [`SinglePlan`]. It only
/// changes where intermediates live, never the result: a `Destroy` plan's output is
/// bit-identical to a `Preserve` plan's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum InputPolicy {
    /// The input is left untouched. The `*_destroying` entry points behave as their
    /// preserving forms.
    #[default]
    Preserve,
    /// The `*_destroying` entry points may use the input as scratch and leave it holding
    /// anything. The two-pass forms then keep their intermediate in the input, so
    /// [`Plan::destroying_scratch_len`] / [`SinglePlan::destroying_scratch_len`] report the
    /// smaller figure those entries need. The other entries still need `scratch_len()`.
    Destroy,
}

/// The **real scalar** an FFT is planned for: the element of the real half of a
/// [`Complex`] buffer value.
///
/// Deliberately **not sealed to `f32`/`f64`**. A composite vector's element is a
/// composite scalar (`Dual<V, N>::Element = Dual<V::Element, N>`,
/// `Compensated<V>::Element = Compensated<V::Element>`), so a sealed trait would
/// make `Complex<Dual<..>>` and `Complex<Compensated<..>>` uninstantiable, which
/// is half the reason this crate exists.
///
/// The trait's real job is **"produce a twiddle at my own precision"**. For `f32`
/// that means computing in `f64` and rounding once (direct `f32` evaluation of
/// `2*pi*j*k/N` loses ULPs to argument formation well before `N = 2^16`, and that
/// error multiplies into every butterfly). For `Compensated<f64>` it means computing
/// in double-double. Splatting an `f64` twiddle into a double-double FFT would leave
/// the low word zero, making the "accuracy oracle" no more accurate than the thing it
/// audits.
/// The supertrait is [`FloatElement`], deliberately **not**
/// `WellFormedFloatElement`: the composite scalars (`Dual<f32, N>`,
/// `Compensated<f64>`) implement `FloatElement` but not the `*WithBits` layer
/// underneath `WellFormedFloatElement`, since they have no meaningful bit
/// representation. Requiring the stronger bound is exactly the mistake that would
/// make `Complex<Dual<..>>` uninstantiable, and it is _only_ visible when you try to
/// instantiate one.
pub trait FftReal: FloatElement {
    /// Machine epsilon, used to derive test tolerances from the
    /// `sqrt(log N) * eps` error model rather than from hand-tuned magic numbers.
    const EPSILON: f64;

    /// `e^{i * sign * 2 pi * index / modulus}`, at this type's own precision, generated
    /// under the FFT policy `P` ([`FftMathPolicy`], and [`FftPolicyParameters::twiddle_widen`]).
    ///
    /// `index` must be reduced modulo `modulus` in **integer** arithmetic before it
    /// is ever converted to a float (as `twiddles::compute` does).
    fn twiddle_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self>;

    /// `twiddle(index, modulus, dir) - 1`, computed without cancellation (half-angle real
    /// part), at this type's own precision, under `P`. The compact tables' fine factors.
    fn twiddle_delta_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self>;

    /// `(hi, lo)` under `P`: the twiddle rounded to this type, and the rounding residual
    /// `w - hi` rounded too, where a wider source is available and `P` widens (`f32` from
    /// `f64`, `f64` from double-double with the `compensated` feature). Zero `lo` otherwise.
    fn twiddle_hi_lo_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> (Complex<Self>, Complex<Self>);

    /// [`Self::twiddle_p`] under [`DefaultFft`].
    #[inline]
    fn twiddle(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
        Self::twiddle_p::<DefaultFft>(index, modulus, dir)
    }

    /// [`Self::twiddle_delta_p`] under [`DefaultFft`].
    #[inline]
    fn twiddle_delta(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
        Self::twiddle_delta_p::<DefaultFft>(index, modulus, dir)
    }

    /// [`Self::twiddle_hi_lo_p`] under [`DefaultFft`].
    #[inline]
    fn twiddle_hi_lo(index: usize, modulus: usize, dir: Direction) -> (Complex<Self>, Complex<Self>) {
        Self::twiddle_hi_lo_p::<DefaultFft>(index, modulus, dir)
    }

    /// Round an `f64` (a normalization factor) into this type.
    fn from_f64(x: f64) -> Self;

    /// Widen to `f64`, for the oracles and for accuracy accounting.
    fn to_f64(self) -> f64;
}

impl FftReal for f32 {
    const EPSILON: f64 = f32::EPSILON as f64;

    #[inline]
    fn twiddle_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
        if const { P::PARAMS.twiddle_widen } {
            // Compute in f64, round once.
            let z = f64::twiddle_p::<P>(index, modulus, dir);
            Complex::new(z.re as f32, z.im as f32)
        } else {
            let (re, im) = scalar_ref::twiddle_narrow_p::<P>(index, modulus, dir);
            Complex::new(re, im)
        }
    }

    #[inline]
    fn twiddle_delta_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
        if const { P::PARAMS.twiddle_widen } {
            let (re, im) = scalar_ref::twiddle_delta_p::<P>(index, modulus, dir);
            Complex::new(re as f32, im as f32)
        } else {
            let (re, im) = scalar_ref::twiddle_delta_narrow_p::<P>(index, modulus, dir);
            Complex::new(re, im)
        }
    }

    #[inline]
    fn twiddle_hi_lo_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> (Complex<Self>, Complex<Self>) {
        if !P::PARAMS.twiddle_widen {
            return (Self::twiddle_p::<P>(index, modulus, dir), Complex::new(0.0, 0.0));
        }
        let w = f64::twiddle_p::<P>(index, modulus, dir);
        let (hr, hi) = (w.re as f32, w.im as f32);

        (
            Complex::new(hr, hi),
            Complex::new((w.re - hr as f64) as f32, (w.im - hi as f64) as f32),
        )
    }

    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x as f32
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl FftReal for f64 {
    const EPSILON: f64 = f64::EPSILON;

    #[inline]
    fn twiddle_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
        let (cos, sin) = scalar_ref::twiddle_p::<P>(index, modulus, dir);

        Complex::new(cos, sin)
    }

    #[inline]
    fn twiddle_delta_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
        let (re, im) = scalar_ref::twiddle_delta_p::<P>(index, modulus, dir);

        Complex::new(re, im)
    }

    #[inline]
    fn twiddle_hi_lo_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> (Complex<Self>, Complex<Self>) {
        if !P::PARAMS.twiddle_widen {
            return (Self::twiddle_p::<P>(index, modulus, dir), Complex::new(0.0, 0.0));
        }
        #[cfg(feature = "compensated")]
        {
            let w = <thermite_compensated::Compensated<f64> as FftReal>::twiddle_p::<P>(index, modulus, dir);
            // Renormalize each double-double part (Fast2Sum: `|value| >= |error|`).
            let split = |c: thermite_compensated::Compensated<f64>| {
                let (a, b) = (c.uncompensated(), c.error());
                let s = a + b;
                (s, b - (s - a))
            };
            let ((hr, lr), (hi, li)) = (split(w.re), split(w.im));
            (Complex::new(hr, hi), Complex::new(lr, li))
        }
        #[cfg(not(feature = "compensated"))]
        {
            (Self::twiddle_p::<P>(index, modulus, dir), Complex::new(0.0, 0.0))
        }
    }

    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}
