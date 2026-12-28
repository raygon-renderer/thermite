use policies::*;

/// The default math policy, which may be different depending on the platform.
///
/// For example, this defaults to [`Size`] on WASM. On most CPU platforms this
/// defaults to [`Performance`].
///
/// With the `strict_ieee754` feature the default becomes [`Precision`] (Best
/// tier): spec-exactness is the entire point of that feature, so the default
/// policy opts into the expensive-correctness paths (e.g. Payne-Hanek trig
/// range reduction) that the performance tiers deliberately skip.
pub type DefaultPolicy = cfg_select! {
    feature = "strict_ieee754" => Precision,
    all(feature = "wasm", any(target_arch = "wasm32", target_arch = "wasm64")) => Size,
    all(feature = "spirv", target_arch = "spirv") => GpuDefault,
    _ => Performance,
};

/** Precision Policy, tradeoffs between precision and performance.

The precision policy modifies how functions are evaluated to provide extra precision
at the cost of performance, or sacrifice precision for extra performance.

For example, some functions have a generic solution that is technically correct but due to floating
point errors will not be very precise, and it's often better to fallback to another solution that
does not accrue such errors, at the cost of performance.
*/
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum PrecisionPolicy {
    /// Precision is not important, so prefer simpler or faster algorithms.
    ///
    /// Has every range limitation of [`Medium`](Self::Medium).
    Worst = 0,
    /// Precision is not that important, so prefer faster algorithms.
    ///
    /// Range is traded for speed at the edges of the format. The `exp` family
    /// (`exp`, `exp2`, `exp10`, the `_m1` forms, and scaled variants) scales its
    /// result by one power of two, so:
    ///
    /// - results in the top half-binade come back **halved**: f32 `exp(x)` for `x` in
    ///   `[88.37, 88.72]`, f64 for `x` in `[709.09, 709.78]`;
    /// - results below about `MIN_POSITIVE / sqrt(2)` flush to zero.
    ///
    /// Without `check_overflow`, f32 `powf` saturates at `2^127`: every larger result
    /// reads `1.7e38`. Use `Average` or above for the full range.
    ///
    /// Some f32 kernels also skip special values here, **even with `check_overflow`**:
    ///
    /// - `asin` and `acos` clamp to the edge of the domain, so for NaN or `x > 1` they
    ///   return `pi/2` and `0`;
    /// - `atan` of an infinity is NaN, and `atan2(NaN, 0)` is `0`;
    /// - `ln1m_expnx(x)` is NaN for `x` past about `1e8`, and `logsubexp(a, b)` for
    ///   `a - b` past it. The true value rounds to zero from `x = 104`, so clamping `x`
    ///   to `104` first is enough.
    Medium = 1,
    /// Precision is important, but not the focus, so avoid expensive fallbacks.
    Average = 2,
    /// Precision is very important, so do everything to improve it.
    Best = 3,
    /// Precision is the only factor, use infinite sums to compute reference solutions.
    Reference = 9,
}

/// Which hardware-native math a backend may substitute for Thermite's own kernels.
///
/// A backend advertises what it has through
/// [`FloatVectorWithBits::NATIVE_CAP`](crate::vector::FloatVectorWithBits::NATIVE_CAP).
/// This says how much of it a policy is willing to use. Today only the SPIR-V backend
/// advertises anything (GLSL.std.450), so on CPU every level compiles to the same code.
/// The levels nest: each one includes everything below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum UseNative {
    /// Never. Even `ldexp`/`frexp` take the software path.
    None = 0,
    /// Exact bit-level helpers only: `ldexp`, `frexp`. A codegen choice, never an
    /// accuracy one.
    Basic,
    /// One-for-one substitutions whose accuracy is the hardware's: `exp2`/`exp`/`log2`/`ln`
    /// for a fixed base, `sin`/`cos`/`tan`, and the logarithm's reduction (so `log(y, x)`
    /// and `ln_1p`-shaped logs are quotients or one-word `1 + x` on the native log).
    Transcendentals,
    /// The composed forms too: `powf` for a dynamic base, `exp2(y * log2(1 + x))` for
    /// `compound`, and `b^y - 1` as the native `b^y` minus one, accepting the
    /// cancellation near zero.
    All,
}

impl UseNative {
    pub const fn ge(self, other: UseNative) -> bool {
        (self as u8) >= (other as u8)
    }
    pub const fn lt(self, other: UseNative) -> bool {
        (self as u8) < (other as u8)
    }
}

/// Denormal/Subnormal numbers cause performance hiccups even in
/// well-behaved code. They are a side-effect of IEEE-754 gracefully degrading
/// with very small numbers, rather than immediately going to zero on underflow.
///
/// However, due to how some processors handle this, even simple operations on
/// denormal numbers can be over 100x slower. They do this because subnormal values
/// are valid IEEE754 values, and sometimes you want them to exist.
///
/// Most PrecisionPolicy's will default to `FlushToZero`, while the high performance oriented
/// policies will default to `Crush` for the faster happy path. On wasm and aarch64, every
/// built-in policy defaults to `Ignore` instead, since flushing there costs more than it saves.
///
/// However, there are two crate features that influence the default behavior. `ignore_denormals`
/// will cause all policies to default to `Ignore`, and the `preserve_denormal` will
/// cause all policies to default to `Preserve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DenormalBehavior {
    /// Do nothing to remove or specially handle denormal values. This is good if the application
    /// being targeted will have denormals disabled on the hardware level, removing the
    /// performance penalty, or when the hardware handles them at full speed (the default on
    /// wasm and aarch64).
    Ignore,

    /// Use exact bitwise operations to flush denormals to zero. This has a non-zero performance
    /// cost, but is a good default since the cost is constant.
    FlushToZero,

    /// Uses a "crush denormals" trick of `(a - (a - x))` where `a` is a very small constant. This
    /// removes denormals and is very fast in the happy path where the number is NOT denormal,
    /// but will incur a heavy cost if the number is denormal.
    ///
    /// # Precision
    ///
    /// **This is a lossy operation on small normal values, not only on denormals.** The two
    /// roundings snap the result onto a grid of `ulp(a)`, which is twice the smallest normal
    /// (`2^-1021` for f64, `2^-125` for f32), so every bit below that grid step is discarded.
    ///
    /// `a` is [`FloatElementWithBits::DENORMAL_TRICK`](crate::element::FloatElementWithBits::DENORMAL_TRICK):
    /// `2^-969 * (1 + 2^-52)` = 2.0042e-292 for f64, `2^-102 * (1 + 2^-23)` = 1.9722e-31 for f32.
    /// That is the smallest constant that still flushes *every* denormal to exactly zero. A grid
    /// step of twice the minimum normal is what puts the whole subnormal range on the zero side of
    /// a round-to-nearest tie. Halving it would land the top half of that range on the minimum
    /// normal instead, which removes the denormal but is no longer flush-to-zero.
    ///
    /// The price is paid by normal values below `a`:
    ///
    /// - `|x| >= a` is exact (2.0042e-292 for f64, 1.9722e-31 for f32).
    /// - Below that the absolute error is at most half a grid step (the minimum normal itself),
    ///   so the relative error runs at roughly `MIN_POSITIVE / |x|`. For f64 that is ~8e-9
    ///   (27 bits) at 1e-300 and ~1e-3 at 1e-305, and for f32, ~1e-7 at 1e-31 and ~1e-3 at 1e-35.
    /// - `MIN_POSITIVE` itself is doubled rather than preserved, and everything under it is zero.
    ///
    /// So do not select `Crush` for code where small normals carry information: log-space
    /// probabilities, `ln_1p`/`exp_m1` chains, `powf_m1` at a tiny exponent. [`FlushToZero`] costs
    /// a compare and a select more, and is exact for every normal value.
    ///
    /// [`FlushToZero`]: DenormalBehavior::FlushToZero
    Crush,

    /// Actively try to preserve and handle denormal values. This has a non-zero performance cost,
    /// but is necessary if the application being targeted needs to handle denormal values correctly.
    Preserve,
}

/// Customizable Policy Parameters
///
/// # Without `check_overflow`
///
/// [`HighPerformance`] and [`UltraPerformance`] turn [`check_overflow`](Self::check_overflow) off. NaN, infinite and out-of-domain inputs then give unspecified values. So do some ordinary
/// ones, because the code that handles them is part of the checks. If your data can contain these,
/// guard them at the call site or use a policy with the checks on:
///
/// | Function | Input | Result |
/// |---|---|---|
/// | `sinc`, `sinc_pi`, `versinc`, `sinhc`, `atanhc` | `0` | NaN |
/// | `nth_root`, `nth_root_n`, degree 5 and up | `0` | NaN |
/// | `logmean` | equal arguments | NaN |
/// | `logmean` | one argument is `0` | a small positive number, not `0` |
/// | `powf` | base `0` | can be a tiny positive number, not `0` |
/// | `ldexp` | `0` | not `0`, and an infinity for some negative exponents |
/// | `frexp` | `0` | a nonzero fraction and exponent |
/// | `exp`, `exph`, `exp10`, `exp_m1` | below about `-1e13` (f32), `-1e40` (f64) | NaN, not `0` or `-1` |
/// | `tanh` | magnitude past about `1e7` (f32), `1e16` (f64) | NaN, not `1` or `-1` |
/// | `logaddexp`, `logsumexp` | values further apart than about `1e13` (f32), `1e40` (f64) | too low by about 88 (f32), 710 (f64) |
/// | `ln1m_expnx`, `logsubexp` | `x` or a gap past about `1e8` (f32), `1e40` (f64) | NaN (f32), about 710 (f64), not `0` |
///
/// The large-magnitude rows matter for masked data: a softmax mask of `f32::MIN` reaches them,
/// while one of `-1e4` does not. For `exp` and `tanh`, clamping the input to the range where the
/// result still changes is enough.
///
/// Functions built from these share the limits.
pub struct PolicyParameters {
    /// If true, methods will check for infinity/NaN/invalid domain issues and give a well-formed standard result,
    /// apart from the f32 exceptions listed at [`PrecisionPolicy::Medium`].
    ///
    /// If false, all of that work is avoided, and the result is unspecified in those cases. Garbage in, garbage out.
    /// That includes a few ordinary inputs, such as `sinc(0)`: see [the list](Self#without-check_overflow).
    ///
    /// However, those checks can be expensive.
    pub check_overflow: bool,

    /// If true, unrolled and optimized versions of some algorithms will be used. These can be much faster than
    /// the linear variants. If code size is important, this will improve codegen when used with `opt-level=z`
    pub unroll_loops: bool,

    /// Controls if precision should be emphasized or de-emphasized.
    pub precision: PrecisionPolicy,

    /// If true, methods will not try to avoid extra work by branching. Some of the internal branches are expensive,
    /// but branchless may be desired in some cases, such as minimizing code size.
    pub avoid_branching: bool,

    /// Some special functions require many, many iterations of a function to converge on an accurate result.
    /// This parameter controls the maximum iterations allowed. Setting this too low may result in loss of precision.
    ///
    /// Note that this is the upper limit allowed for pathological cases, and many loops will
    /// terminate dynamically before this.
    pub max_iterations: usize,

    /// If true, use compensated algorithms where available (such as Kahan summation).
    ///
    /// This attribute will change depending on the precision policy selected, and selecting
    /// a new precision policy may overwrite this value. Apply combinators carefully.
    pub use_compensation: bool,

    /// Specifies how denormals are handled. See [`DenormalBehavior`] for more info.
    pub denormal_behavior: DenormalBehavior,

    /// How much hardware-native math to substitute for Thermite's kernels, where a backend
    /// has any. See [`UseNative`].
    pub use_native: UseNative,
    // /// If NaN was an input or a result of internal computations, if true this will always return the same bit pattern of NaN
    // /// regardless of the input or intermediate NaN value. This is useful for testing and debugging, since it allows
    // /// for consistent NaN values that can be compared against.
    // pub strict_nan: bool,
}

#[cfg(all(feature = "spirv", target_arch = "spirv"))]
pub struct GpuDefault;

/// Execution policy used for controlling performance/precision/size tradeoffs in mathematical functions.
pub trait Policy: core::fmt::Debug + Clone + Copy + PartialEq + Eq + PartialOrd + Ord + core::hash::Hash {
    /// The specific policy used. This is a constant to allow for dead-code elimination of branches.
    const POLICY: PolicyParameters;
}

impl PrecisionPolicy {
    pub const fn eq(self, other: PrecisionPolicy) -> bool {
        (self as u32) == (other as u32)
    }
    pub const fn gt(self, other: PrecisionPolicy) -> bool {
        (self as u32) > (other as u32)
    }
    pub const fn ge(self, other: PrecisionPolicy) -> bool {
        (self as u32) >= (other as u32)
    }
    pub const fn lt(self, other: PrecisionPolicy) -> bool {
        (self as u32) < (other as u32)
    }
    pub const fn le(self, other: PrecisionPolicy) -> bool {
        (self as u32) <= (other as u32)
    }

    /// Returns the multiple of `EPSILON` to use as the tolerance for this precision policy.
    #[inline(always)]
    pub const fn tolerance(self) -> crate::LargeInt {
        match self {
            PrecisionPolicy::Worst => 100_000,
            PrecisionPolicy::Medium => 10_000,
            PrecisionPolicy::Average => 100,
            PrecisionPolicy::Best => 20,
            PrecisionPolicy::Reference => 8,
        }
    }
}

impl DenormalBehavior {
    const fn preserve_any(a: Self, b: Self) -> Self {
        match (a, b) {
            (DenormalBehavior::Preserve, _) | (_, DenormalBehavior::Preserve) => DenormalBehavior::Preserve,
            _ => a,
        }
    }

    const fn select_default(crush: bool) -> Self {
        // Software flushing exists to avoid the hardware penalty on denormal operands, and on
        // wasm that penalty cannot be avoided. The spec mandates exact IEEE-754 subnormal
        // results, so the engine may not set FTZ/DAZ on the module's behalf, and the host CPU
        // charges the same cost either way. The flush would be pure overhead: two to three
        // instructions on every kernel entry, paid on all inputs to avoid a stall on rare ones.
        // It also only covers _inputs_ (a denormal produced inside a polynomial is not
        // flushed).
        //
        // Not flushing is also usually closer than flushing to zero, though not exact (that is
        // `Preserve`: under `Ignore` a denormal runs the normal fast path). Every kernel that flushes has a denormal input
        // whose true result is `x` or `1`, so leaving the value alone matches libm, while
        // flushing returns zero. `cbrt` is the clearest case: the cube root of a
        // denormal is normal (cbrt(5e-324) = 1.7e-108), and flushing discards it outright.
        // Nothing here needs the flush to be correct. `ln` is the one kernel that mishandles a
        // denormal input, identically under every behavior but `Preserve`.
        let wasm = cfg!(all(
            feature = "wasm",
            any(target_arch = "wasm32", target_arch = "wasm64")
        ));

        // The same holds on aarch64, where the penalty the flush avoids is absent or
        // negligible, so skipping the flush is faster. AArch64 has no trapped support
        // code, so subnormals run in hardware: measured at full speed on Neoverse V3
        // (Graviton 5) and Apple M4 Max (Lemire, 2026), with no visible slowdown on
        // Apple M1. Arm's optimization guides for A57/A72/A76/A77/A78/X2/A510/A520 and
        // Neoverse N1/N2/N3/V1/V3/E1 list no subnormal cost, while A55's does flag one,
        // a single cycle per subnormal operand on its divide and sqrt. The known
        // exception is Fujitsu A64FX (scalar FADD around 90 cycles in its subnormal
        // mode). Code that cares there should pick `FlushToZero` or set FPCR.FZ.
        let aarch64 = cfg!(target_arch = "aarch64");

        if cfg!(feature = "preserve_denormals") {
            DenormalBehavior::Preserve
        } else if cfg!(feature = "ignore_denormals") || wasm || aarch64 {
            DenormalBehavior::Ignore
        } else if crush {
            DenormalBehavior::Crush
        } else {
            DenormalBehavior::FlushToZero
        }
    }
}

impl PolicyParameters {
    /// The [`Performance`] policy's parameters. Custom policies can start from it with
    /// struct update syntax (`..PolicyParameters::DEFAULT`) and stay compilable when a
    /// parameter is added.
    pub const DEFAULT: PolicyParameters = Performance::POLICY;

    /// Returns true if the policy says to avoid branches at the cost of precision
    #[inline(always)]
    pub const fn avoid_precision_branches(self) -> bool {
        self.avoid_branching && self.precision.le(PrecisionPolicy::Worst)
    }
}

#[cfg(all(feature = "spirv", target_arch = "spirv"))]
impl Policy for GpuDefault {
    const POLICY: PolicyParameters = PolicyParameters {
        check_overflow: true,
        unroll_loops: true,
        precision: PrecisionPolicy::Average,
        avoid_branching: true,
        max_iterations: 10000,
        use_compensation: false,
        denormal_behavior: DenormalBehavior::select_default(true),
        use_native: UseNative::All,
    };
}

/** Execution Policies (precision, performance, etc.)

To define a custom policy:
```rust,ignore
pub struct MyPolicy;

impl Policy for MyPolicy {
    const POLICY: Parameters = Parameters {
        check_overflow: false,
        unroll_loops: false,
        precision: PrecisionPolicy::Average,
        avoid_branching: true,
        max_iterations: 10000,
        use_compensation: false,
        denormal_behavior: DenormalBehavior::FlushToZero,
        use_native: UseNative::Transcendentals,
    };
}

let y = x.cbrt_p::<MyPolicy>();
```
*/
pub mod policies {
    use core::marker::PhantomData;

    use super::{DenormalBehavior, Policy, PolicyParameters, PrecisionPolicy, UseNative};

    /// Policy adapter that increases the precision requires by one level,
    /// e.g.: `Worst` -> `Medium`, `Medium` -> `Average`, `Average` -> `Best`, `Best` -> `Reference`
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct ExtraPrecision<P: Policy>(PhantomData<P>);

    /// Policy adapter that decreases the precision required by one level,
    /// e.g.: `Reference` -> `Best`, `Best` -> `Average`, `Average` -> `Medium`, `Medium` -> `Worst`
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct LessPrecision<P: Policy>(PhantomData<P>);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct UseCompensation<P: Policy, const USE_COMPENSATION: bool>(PhantomData<P>);

    /// Policy adapter that modifies the base policy to change overflow checking.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct CheckOverflow<P: Policy, const CHECK_OVERFLOW: bool>(PhantomData<P>);

    /// Policy adapter that modifies the base policy to change loop unrolling.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct UnrollLoops<P: Policy, const UNROLL_LOOPS: bool>(PhantomData<P>);

    /// Policy adapter that modifies the base policy to change branching behavior.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct AvoidBranching<P: Policy, const AVOID_BRANCHING: bool>(PhantomData<P>);

    /// Preserves denormal values rather than flushing or crushing them.
    ///
    /// Reach for this on a *part* of a computation whose magnitude runs below the rest of
    /// it. The motivating case is the low word of a double-double: it sits ~53 binades
    /// under the value, so scaling can push it into the subnormal range while the value
    /// is still normal. Flushing it there discards the extra precision the representation
    /// exists to carry.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct PreserveDenormals<P: Policy>(PhantomData<P>);

    /// Leaves denormal values alone ([`DenormalBehavior::Ignore`]): the choice when the
    /// hardware already flushes them, e.g. under a
    /// [`DisableDenormals`](crate::simd::DisableDenormals) guard.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct IgnoreDenormals<P: Policy>(PhantomData<P>);

    /// Removes denormal values with the "crush" trick ([`DenormalBehavior::Crush`]): fast
    /// for normal values, lossy only far below them. The software choice when the hardware
    /// cannot flush (WASM).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct CrushDenormals<P: Policy>(PhantomData<P>);

    /// Policy adapter that modifies the base policy to change the maximum number of iterations for numerical methods.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct MaxIterations<P: Policy, const MAX_ITERATIONS: usize>(PhantomData<P>);

    /// No hardware-native math at all. See [`UseNative::None`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct NoNative<P: Policy>(PhantomData<P>);
    /// Hardware-native `ldexp`/`frexp` only. See [`UseNative::Basic`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct NativeBasic<P: Policy>(PhantomData<P>);
    /// Hardware-native one-for-one transcendentals. See [`UseNative::Transcendentals`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct NativeTranscendentals<P: Policy>(PhantomData<P>);
    /// Every hardware-native form, composed ones included. See [`UseNative::All`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct NativeAll<P: Policy>(PhantomData<P>);

    /// Policy for worst precision, which is the least precise and fastest.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct WorstPrecision<P: Policy>(PhantomData<P>);
    /// Policy for medium precision, which is a balance between performance and precision.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct MediumPrecision<P: Policy>(PhantomData<P>);
    /// Policy for average precision, which is more precise than medium but less than best.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct AveragePrecision<P: Policy>(PhantomData<P>);
    /// Policy for best precision, which is the most precise and may be slower.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct BestPrecision<P: Policy>(PhantomData<P>);
    /// Policy for reference precision, which is the most precise and may be very slow.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct ReferencePrecision<P: Policy>(PhantomData<P>);

    /// Takes the precision of the second policy only if it is less than the first policy,
    /// but otherwise uses the first policy's other parameters.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct CmpLessPrecision<A: Policy, B: Policy>(PhantomData<(A, B)>);

    /// Optimize for performance at the cost of precision and safety (doesn't handle special cases such as NaNs or overflow).
    ///
    /// On instruction sets with FMA, this usually doesn't hurt precision too much, but will still avoid overflow/underflow checking,
    /// which gives unspecified values for some inputs, `0` included for functions such as `sinc`. See
    /// [the list](super::PolicyParameters#without-check_overflow) of what to guard against.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct UltraPerformance;

    /// Optimize for performance at the cost of safety, but try to keep some precision.
    ///
    /// This avoids checking for special cases such as NaNs or overflow, but will still try to
    /// provide a reasonable result for most inputs. The exceptions include `0` for functions such as
    /// `sinc`: see [the list](super::PolicyParameters#without-check_overflow) of what to guard against.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct HighPerformance;

    /// Optimize for performance, ideally without losing precision.
    ///
    /// This is the default policy for the non-policy-specific math functions,
    /// and tries to provide as much precision and performance as possible.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Performance;

    /// Optimize for precision, at the cost of performance if necessary.
    ///
    /// On instruction sets with FMA, performance may not be hurt too much.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Precision;

    /// Optimize for code size, avoids hard-coded equations or loop unrolling.
    ///
    /// Performance is not a priority for this policy.
    ///
    /// Best used in conjunction with `opt-level=z`
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Size;

    /// Calculates a reference value for operations where possible, which can be very expensive.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Reference;

    const fn extra_precision(p: PrecisionPolicy) -> PrecisionPolicy {
        match p {
            PrecisionPolicy::Worst => PrecisionPolicy::Medium,
            PrecisionPolicy::Medium => PrecisionPolicy::Average,
            PrecisionPolicy::Average => PrecisionPolicy::Best,
            PrecisionPolicy::Best => PrecisionPolicy::Reference,
            PrecisionPolicy::Reference => PrecisionPolicy::Reference, // no change
        }
    }

    const fn less_precision(p: PrecisionPolicy) -> PrecisionPolicy {
        match p {
            PrecisionPolicy::Reference => PrecisionPolicy::Best,
            PrecisionPolicy::Best => PrecisionPolicy::Average,
            PrecisionPolicy::Average => PrecisionPolicy::Medium,
            PrecisionPolicy::Medium => PrecisionPolicy::Worst,
            PrecisionPolicy::Worst => PrecisionPolicy::Worst, // no change
        }
    }

    impl<P: Policy> Policy for ExtraPrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: extra_precision(P::POLICY.precision),

            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for LessPrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: less_precision(P::POLICY.precision),

            ..P::POLICY
        };
    }

    impl<P: Policy, const USE_COMPENSATION: bool> Policy for UseCompensation<P, USE_COMPENSATION> {
        const POLICY: PolicyParameters = PolicyParameters {
            use_compensation: USE_COMPENSATION,

            ..P::POLICY
        };
    }

    impl<P: Policy, const CHECK_OVERFLOW: bool> Policy for CheckOverflow<P, CHECK_OVERFLOW> {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: CHECK_OVERFLOW,

            ..P::POLICY
        };
    }

    impl<P: Policy, const UNROLL_LOOPS: bool> Policy for UnrollLoops<P, UNROLL_LOOPS> {
        const POLICY: PolicyParameters = PolicyParameters {
            unroll_loops: UNROLL_LOOPS,

            ..P::POLICY
        };
    }

    impl<P: Policy, const AVOID_BRANCHING: bool> Policy for AvoidBranching<P, AVOID_BRANCHING> {
        const POLICY: PolicyParameters = PolicyParameters {
            avoid_branching: AVOID_BRANCHING,

            ..P::POLICY
        };
    }

    impl<P: Policy, const MAX_ITERATIONS: usize> Policy for MaxIterations<P, MAX_ITERATIONS> {
        const POLICY: PolicyParameters = PolicyParameters {
            max_iterations: MAX_ITERATIONS,

            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for PreserveDenormals<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            denormal_behavior: DenormalBehavior::Preserve,
            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for IgnoreDenormals<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            denormal_behavior: DenormalBehavior::Ignore,
            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for CrushDenormals<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            denormal_behavior: DenormalBehavior::Crush,
            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for WorstPrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: PrecisionPolicy::Worst,

            use_compensation: false,

            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for MediumPrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: PrecisionPolicy::Medium,

            use_compensation: false,

            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for AveragePrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: PrecisionPolicy::Average,

            use_compensation: false,

            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for BestPrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: PrecisionPolicy::Best,

            use_compensation: false,

            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for ReferencePrecision<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: PrecisionPolicy::Reference,

            use_compensation: false,

            ..P::POLICY
        };
    }

    impl<A: Policy, B: Policy> Policy for CmpLessPrecision<A, B> {
        const POLICY: PolicyParameters = PolicyParameters {
            precision: if B::POLICY.precision.lt(A::POLICY.precision) {
                B::POLICY.precision
            } else {
                A::POLICY.precision
            },
            use_compensation: A::POLICY.use_compensation && B::POLICY.use_compensation,
            denormal_behavior: DenormalBehavior::preserve_any(A::POLICY.denormal_behavior, B::POLICY.denormal_behavior),

            ..A::POLICY
        };
    }

    impl<P: Policy> Policy for NoNative<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            use_native: UseNative::None,
            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for NativeBasic<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            use_native: UseNative::Basic,
            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for NativeTranscendentals<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            use_native: UseNative::Transcendentals,
            ..P::POLICY
        };
    }

    impl<P: Policy> Policy for NativeAll<P> {
        const POLICY: PolicyParameters = PolicyParameters {
            use_native: UseNative::All,
            ..P::POLICY
        };
    }

    impl Policy for UltraPerformance {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: false,
            unroll_loops: true,
            precision: PrecisionPolicy::Worst,
            avoid_branching: true,
            max_iterations: 1000,
            use_compensation: false,
            denormal_behavior: DenormalBehavior::select_default(true),
            use_native: UseNative::All,
        };
    }

    impl Policy for HighPerformance {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: false,
            unroll_loops: true,
            precision: PrecisionPolicy::Medium,
            avoid_branching: false,
            max_iterations: 10000,
            use_compensation: false,
            denormal_behavior: DenormalBehavior::select_default(true),
            use_native: UseNative::All,
        };
    }

    impl Policy for Performance {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: true,
            unroll_loops: true,
            precision: PrecisionPolicy::Average,
            avoid_branching: false,
            max_iterations: 10000,
            use_compensation: false,
            denormal_behavior: DenormalBehavior::select_default(false),
            use_native: UseNative::Transcendentals,
        };
    }

    impl Policy for Precision {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: true,
            unroll_loops: true,
            precision: PrecisionPolicy::Best,
            avoid_branching: false,
            max_iterations: 50000,
            use_compensation: false,
            denormal_behavior: DenormalBehavior::select_default(false),
            use_native: UseNative::Basic,
        };
    }

    impl Policy for Size {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: true,
            unroll_loops: false,
            precision: PrecisionPolicy::Average,

            // debatable, but for WASM it can't use
            // instruction-level parallelism anyway.
            avoid_branching: false,
            max_iterations: 10000,
            use_compensation: false,
            denormal_behavior: DenormalBehavior::select_default(true),
            use_native: UseNative::Transcendentals,
        };
    }

    impl Policy for Reference {
        const POLICY: PolicyParameters = PolicyParameters {
            check_overflow: true,
            unroll_loops: true,
            precision: PrecisionPolicy::Reference,
            avoid_branching: false,
            max_iterations: 100000,
            use_compensation: false,
            denormal_behavior: DenormalBehavior::select_default(false),
            use_native: UseNative::None,
        };
    }
}
