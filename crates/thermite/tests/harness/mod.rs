//! Differential test harness for Thermite.
//!
//! The strategy is *differential testing*: every concrete SIMD backend
//! (`X86V2`, `X86V3`, ...) is run against the `Scalar` backend, which is the
//! reference implementation that operates element-by-element on primitive
//! types. Identical inputs (a mix of hand-picked edge cases and deterministic
//! pseudo-random values) are fed to both, and the resulting lanes are compared
//! with an op-appropriate tolerance.
//!
//! This is the same philosophy the `diff_swizzle` tests use (`scalar_*` as
//! ground truth), generalised to the whole register API and parametrised over
//! the backend x element-type x width matrix.
//!
//! Used by:
//!   - `diff_ops.rs`     - arithmetic / bitwise / shift / compare / rounding
//!   - `diff_math.rs`    - transcendental math vs `libm`
//!
//! Suites are written once as `fn name<S: Simd>()` and stamped per backend by
//! `for_each_backend!` (below), which also gates each row on the host ISA at
//! runtime. x86-v4 rows only exist under an `avx512-tier*` feature and only run
//! under Intel SDE on this host (`just features=std,avx512-tier1 sde-test 1
//! "--test diff_ops"`).

#![allow(dead_code)]

use generic_array::{GenericArray, sequence::GenericSequence, typenum::Unsigned};
use rand::{RngExt, SeedableRng, rngs::SmallRng};

use thermite::isa::InstructionSet;
use thermite::register::{CoreRegister, MaskRegister, Register, Storage};
use thermite::simd::HasIsa;

/// Comparison tolerance for a single op.
#[derive(Clone, Copy, Debug)]
pub enum Tol {
    /// Bit-exact. `NaN` compares equal to `NaN` (any payload); signed zeros
    /// must match exactly.
    Exact,
    /// Within `n` units in the last place. `NaN`/`Inf` must still match exactly.
    Ulp(i64),
    /// `|a - b| <= eps * max(1, |b|)` once cast to `f64`. For approximate ops
    /// (`rcp`, `rsqrt`) and order-sensitive reductions.
    Rel(f64),
    /// Bit-exact, but any lane where *either* side is `NaN` is ignored. Used
    /// for `min`/`max`, whose `NaN` propagation is explicitly *not* IEEE and is
    /// known to diverge between the scalar and x86 backends.
    ExactOrNan,
    /// Bit-exact, except that `+0.0` and `-0.0` compare equal.
    ///
    /// For the `_c` variants of the additive float ops. Where the mask register
    /// is the same width as the data register, `op_c` is lowered as
    /// `op(lhs, rhs & mask)` rather than a `blendv` of the result: an `and`
    /// plus the op instead of the op plus a select. `+0.0` is not quite the
    /// additive identity under round-to-nearest (`-0.0 + 0.0 == +0.0`), so a
    /// masked-off `-0.0` lane comes back as `+0.0`. The scalar oracle has no
    /// equal-size mask and keeps the `blendv` form, so it preserves the sign.
    /// That divergence is accepted. The magnitude is not.
    ExactOrZeroSign,
}

/// A scalar element type that can be differentially tested: it knows its own
/// interesting edge cases, how to draw a random value, and how to compare two
/// results under a [`Tol`].
pub trait Diff: Copy + core::fmt::Debug + 'static {
    /// Hand-picked edge cases (zeros, signs, infinities, limits, ...).
    fn edges() -> &'static [Self];
    /// A random value drawn from a wide, representative distribution.
    fn rand(rng: &mut SmallRng) -> Self;
    /// Does `got` match `want` under `tol`?
    fn close(got: Self, want: Self, tol: Tol) -> bool;
    /// Finite (not `NaN`/`Inf`). Always true for integers.
    fn finite(self) -> bool {
        true
    }
}

macro_rules! impl_diff_float {
    ($t:ty, $bits:ty, $ibits:ty) => {
        impl Diff for $t {
            fn edges() -> &'static [Self] {
                &[
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                    0.5,
                    -0.5,
                    <$t>::MIN,
                    <$t>::MAX,
                    <$t>::MIN_POSITIVE,
                    -<$t>::MIN_POSITIVE,
                    <$t>::EPSILON,
                    <$t>::INFINITY,
                    <$t>::NEG_INFINITY,
                    <$t>::NAN,
                    3.0,
                    -3.0,
                    0.1,
                    -0.1,
                    1e9,
                    -1e9,
                    1e-9,
                    -1e-9,
                    core::f64::consts::PI as $t,
                    -core::f64::consts::PI as $t,
                    core::f64::consts::E as $t,
                ]
            }
            fn finite(self) -> bool {
                <$t>::is_finite(self)
            }
            fn rand(rng: &mut SmallRng) -> Self {
                // Mix of "normal-ish" values and full-range bit patterns so we
                // hit denormals, huge magnitudes and odd exponents too.
                if rng.random::<bool>() {
                    let m: $t = rng.random_range(-1000.0..1000.0);
                    let e: i32 = rng.random_range(-30..30);
                    m * (2.0 as $t).powi(e)
                } else {
                    <$t>::from_bits(rng.random::<$bits>())
                }
            }
            fn close(got: Self, want: Self, tol: Tol) -> bool {
                // Under `strict_ieee754` a NaN operand has one right answer (the other operand).
                if let Tol::ExactOrNan = tol {
                    if cfg!(not(feature = "strict_ieee754")) && (got.is_nan() || want.is_nan()) {
                        return true;
                    }
                }
                if got.is_nan() || want.is_nan() {
                    return got.is_nan() && want.is_nan();
                }
                match tol {
                    Tol::Exact => got.to_bits() == want.to_bits(),
                    // Relaxed (non-strict) min/max may return +0.0 or -0.0 for an
                    // opposite-signed-zero input pair (impl-defined, e.g. wasm
                    // `f32x4_relaxed_min`), so accept either, unless `strict_ieee754`
                    // pins the deterministic result. (`Exact`, used by copysign /
                    // signum, still distinguishes the sign of zero.)
                    Tol::ExactOrNan => {
                        (!cfg!(feature = "strict_ieee754") && got == 0.0 && want == 0.0)
                            || got.to_bits() == want.to_bits()
                    }
                    // `got == want` is already sign-of-zero-blind for floats.
                    Tol::ExactOrZeroSign => (got == 0.0 && want == 0.0) || got.to_bits() == want.to_bits(),
                    Tol::Ulp(n) => {
                        if got == want {
                            return true;
                        }
                        if got.is_infinite() || want.is_infinite() {
                            return got == want;
                        }
                        // Map to a monotonic ordering so ULP distance is well
                        // defined across the sign boundary.
                        let order = |x: $t| -> $ibits {
                            let b = x.to_bits() as $ibits;
                            if b < 0 { <$ibits>::MIN - b } else { b }
                        };
                        (order(got) - order(want)).unsigned_abs() as i64 <= n
                    }
                    Tol::Rel(eps) => {
                        if got == want {
                            return true;
                        }
                        if got.is_infinite() || want.is_infinite() {
                            return got == want;
                        }
                        let (g, w) = (got as f64, want as f64);
                        (g - w).abs() <= eps * w.abs().max(1.0)
                    }
                }
            }
        }
    };
}

impl_diff_float!(f32, u32, i32);
impl_diff_float!(f64, u64, i64);

macro_rules! impl_diff_int {
    ($t:ty) => {
        impl Diff for $t {
            fn edges() -> &'static [Self] {
                &[
                    0,
                    1,
                    2,
                    3,
                    7,
                    42,
                    <$t>::MAX,
                    <$t>::MIN,
                    <$t>::MAX - 1,
                    <$t>::MIN + 1,
                    <$t>::MAX / 2,
                    // Narrowing-cast boundaries (each narrower type's MAX and MAX + 1,
                    // MIN and MIN - 1), wrapped into this width. Random draws almost
                    // never land here.
                    0x7Fi128 as $t,
                    0x80i128 as $t,
                    0xFFi128 as $t,
                    0x100i128 as $t,
                    -0x80i128 as $t,
                    -0x81i128 as $t,
                    0x7FFFi128 as $t,
                    0x8000i128 as $t,
                    0xFFFFi128 as $t,
                    0x1_0000i128 as $t,
                    -0x8000i128 as $t,
                    -0x8001i128 as $t,
                    0x7FFF_FFFFi128 as $t,
                    0x8000_0000i128 as $t,
                    0xFFFF_FFFFi128 as $t,
                    0x1_0000_0000i128 as $t,
                    -0x8000_0000i128 as $t,
                    -0x8000_0001i128 as $t,
                ]
            }
            fn rand(rng: &mut SmallRng) -> Self {
                rng.random::<$t>()
            }
            fn close(got: Self, want: Self, tol: Tol) -> bool {
                match tol {
                    Tol::Exact => got == want,
                    // Integers only ever use Exact, so treat the rest as exact too.
                    _ => got == want,
                }
            }
        }
    };
}

impl_diff_int!(i8);
impl_diff_int!(u8);
impl_diff_int!(i16);
impl_diff_int!(u16);
impl_diff_int!(i32);
impl_diff_int!(u32);
impl_diff_int!(i64);
impl_diff_int!(u64);

/// How many random trials each differential test runs (in addition to the
/// exhaustive edge-case sweep).
pub const TRIALS: usize = 4096;

/// The random generator every suite draws from. Fixed seed, so a failure reproduces.
pub fn rng() -> SmallRng {
    SmallRng::seed_from_u64(0x7E81_317E_5EED_0001)
}

/// One input array of exactly `LANES` elements.
#[inline(always)]
pub fn make_array<R>(values: &[R::Element]) -> Storage<R>
where
    R: Register,
    R::Element: Copy,
{
    let lanes = <R::Lanes as Unsigned>::USIZE;
    debug_assert!(values.len() >= lanes);
    let arr: GenericArray<R::Element, R::Lanes> = GenericArray::generate(|i| values[i]);
    R::new(arr)
}

/// Read a register's lanes back as a `Vec`.
#[inline(always)]
pub fn read<R>(storage: &Storage<R>) -> Vec<R::Element>
where
    R: Register,
    R::Element: Copy,
{
    R::as_slice(storage).to_vec()
}

/// Build a mask register from a known boolean pattern (`bools.len()` must be
/// at least `LANES`). Shared by the mask / comparison / predicate suites.
#[inline(always)]
pub fn build_mask<R: Register>(bools: &[bool]) -> Storage<R::Mask> {
    let arr: GenericArray<bool, <R::Mask as CoreRegister>::Lanes> = GenericArray::generate(|i| bools[i]);
    <R::Mask as MaskRegister>::new_mask(arr)
}

/// Read a mask register back into a `Vec<bool>`, lane by lane.
#[inline(always)]
pub fn read_mask<R: Register>(mask: Storage<R::Mask>, lanes: usize) -> Vec<bool> {
    (0..lanes).map(|i| <R::Mask as MaskRegister>::test(mask, i)).collect()
}

/// A corpus of boolean mask patterns: all-true, all-false, the two alternating
/// patterns, then deterministic random fills (one per `count` so each value
/// array in a differential loop can get its own mask).
pub fn mask_patterns(lanes: usize, count: usize, rng: &mut SmallRng) -> Vec<Vec<bool>> {
    let mut out: Vec<Vec<bool>> = vec![
        vec![true; lanes],
        vec![false; lanes],
        (0..lanes).map(|i| i % 2 == 0).collect(),
        (0..lanes).map(|i| i % 2 == 1).collect(),
    ];
    while out.len() < count {
        out.push((0..lanes).map(|_| rng.random::<bool>()).collect());
    }
    out
}

/// Generate the full corpus of input arrays for `lanes` lanes: an exhaustive
/// sweep over the cartesian-ish product of edge cases, followed by `TRIALS`
/// fully random arrays.
pub fn corpus<E: Diff>(lanes: usize, rng: &mut SmallRng) -> Vec<Vec<E>> {
    let edges = E::edges();
    let mut out: Vec<Vec<E>> = Vec::new();

    // Every edge value broadcast to all lanes.
    for &e in edges {
        out.push(vec![e; lanes]);
    }
    // Sliding window over the edge list so adjacent lanes differ, which
    // catches lane-routing / horizontal-op bugs the broadcasts miss.
    for start in 0..edges.len() {
        out.push((0..lanes).map(|i| edges[(start + i) % edges.len()]).collect());
    }
    // Random arrays, plus some arrays that splice an edge into a random one.
    for t in 0..TRIALS {
        let mut a: Vec<E> = (0..lanes).map(|_| E::rand(rng)).collect();
        if t % 4 == 0 {
            let idx = rng.random_range(0..lanes);
            a[idx] = edges[rng.random_range(0..edges.len())];
        }
        out.push(a);
    }
    out
}

/// Two input sets for a two-operand op, to be zipped: every ordered pair of edge values in some
/// lane, then a [`corpus`] each. Two plain corpora list the edges in the same order, so each
/// edge would meet only itself.
pub fn corpus_pair<E: Diff>(lanes: usize, rng: &mut SmallRng) -> (Vec<Vec<E>>, Vec<Vec<E>>) {
    let edges = E::edges();
    let n = edges.len();
    let (mut xs, mut ys): (Vec<Vec<E>>, Vec<Vec<E>>) = (Vec::new(), Vec::new());
    for start in (0..n * n).step_by(lanes) {
        let pairs = (start..start + lanes).map(|p| p % (n * n));
        xs.push(pairs.clone().map(|p| edges[p / n]).collect());
        ys.push(pairs.map(|p| edges[p % n]).collect());
    }
    xs.extend(corpus::<E>(lanes, rng));
    ys.extend(corpus::<E>(lanes, rng));
    (xs, ys)
}

/// Compare two lane slices, panicking with a precise diagnostic on the first
/// mismatch. `label` identifies the op + backend + type under test.
pub fn assert_lanes_eq<E: Diff>(label: &str, inputs: &[&[E]], got: &[E], want: &[E], tol: Tol) {
    assert_eq!(got.len(), want.len(), "{label}: lane count mismatch");
    for (lane, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !E::close(g, w, tol) {
            let mut ins = String::new();
            for (n, input) in inputs.iter().enumerate() {
                ins.push_str(&format!(
                    "\n  in{n}[{lane}] = {:?}\n  in{n} (full) = {input:?}",
                    input[lane]
                ));
            }
            panic!(
                "{label}: lane {lane} mismatch (tol = {tol:?})\n  got  = {g:?}\n  want = {w:?}{ins}\n  full got  = {got:?}\n  full want = {want:?}"
            );
        }
    }
}

// ===========================================================================
// Backend enumeration. Tests are written ONCE as `fn name<S: Simd>()` and
// `for_each_backend!` stamps one `#[test]` per compiled backend, each behind a
// runtime ISA gate so a row the host cannot execute skips instead of SIGILLing
// (the x86-v4 rows on an AVX2 host, outside Intel SDE).
// ===========================================================================

/// Can the host execute backend `S`? Capability order is the enum's declaration
/// order within an architecture, and `InstructionSet::get()` is constant on NEON
/// and WASM, so `<=` is the whole check. `Scalar` is always available.
#[inline(always)]
pub fn available<S: HasIsa>() -> bool {
    S::ISA <= InstructionSet::get()
}

/// `"X86V3 f32x4"`-style label for a (backend, slot) pair, for assertion messages.
#[inline(always)]
pub fn label<S: HasIsa>(slot: &str) -> String {
    format!("{:?} {slot}", S::ISA)
}

/// Run one backend row, or skip it (visibly) when the host lacks the ISA.
#[inline(always)]
pub fn run<S: HasIsa>(test: fn()) {
    if !available::<S>() {
        eprintln!(
            "skipped: {:?} is not available on this host (detected {:?})",
            S::ISA,
            InstructionSet::get()
        );
        return;
    }
    test();
}

/// Stamp a suite of `fn name<S: Simd>()` tests once per compiled backend.
///
/// Each fn gets `#[thermite::dispatch(S)]`, so its body compiles under the
/// backend's `#[target_feature]` set exactly as user kernels do (intrinsics
/// inline instead of one out-of-line call each). One module per backend
/// (`scalar`, `x86_v1`..`x86_v4`, `neon`, `wasm`) holds a `#[test]` per fn
/// that goes through [`run`], so nextest names them `x86_v3::float_f32x4`.
///
/// Bodies cannot contain `type` aliases naming `S` (E0401). Spell the slot
/// out (`<S as Simd>::f32x4`) or pass it to a macro as `$ut:ty`.
#[macro_export]
macro_rules! for_each_backend {
    ($( $(#[$m:meta])* fn $name:ident<$s:ident: $bound:path>() $body:block )*) => {
        $(
            #[allow(dead_code)]
            #[thermite::dispatch($s)]
            fn $name<$s: $bound>() $body
        )*

        // Attributes (`///`, `#[should_panic]`) go on the `#[test]` wrappers.
        $crate::__backend_mod!(scalar, ::thermite::backend::scalar::Scalar, all(), $( $(#[$m])* $name )*);
        $crate::__backend_mod!(x86_v1, ::thermite::backend::x86_v1::X86V1,
            any(target_arch = "x86", target_arch = "x86_64"), $( $(#[$m])* $name )*);
        $crate::__backend_mod!(x86_v2, ::thermite::backend::x86_v2::X86V2,
            any(target_arch = "x86", target_arch = "x86_64"), $( $(#[$m])* $name )*);
        $crate::__backend_mod!(x86_v3, ::thermite::backend::x86_v3::X86V3,
            any(target_arch = "x86", target_arch = "x86_64"), $( $(#[$m])* $name )*);
        $crate::__backend_mod!(x86_v4, ::thermite::backend::x86_v4::X86V4Default,
            all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"), $( $(#[$m])* $name )*);
        $crate::__backend_mod!(neon, ::thermite::backend::neon::Neon, target_arch = "aarch64", $( $(#[$m])* $name )*);
        $crate::__backend_mod!(wasm, ::thermite::backend::wasm::Wasm,
            all(target_arch = "wasm32", feature = "wasm"), $( $(#[$m])* $name )*);
    };
}

/// The concrete-alias flavor of [`for_each_backend!`]: the body is stamped once
/// per compiled backend inside a module where `S` is a _type alias_ for that
/// backend (`type S = X86V3;`) and the backend's `prelude` is glob-imported, so
/// `f32x4`-style aliases resolve to that backend.
///
/// Use this instead of the generic flavor when the body must contain `type`
/// items naming `S` (`type V = Vector<<S as Simd3A>::f32x3A>;`), which a
/// generic fn body cannot (E0401), or when a suite is written against the
/// prelude aliases. Each fn still gets `#[thermite::dispatch(S)]` and the ISA
/// gate. Costs one parse + codegen of the body per backend.
#[macro_export]
macro_rules! for_each_backend_concrete {
    ($( $(#[$m:meta])* fn $name:ident() $body:block )*) => {
        $crate::__backend_mod_concrete!(scalar, ::thermite::backend::scalar::Scalar,
            ::thermite::backend::scalar::prelude, all(), $( $(#[$m])* fn $name() $body )*);
        $crate::__backend_mod_concrete!(x86_v1, ::thermite::backend::x86_v1::X86V1,
            ::thermite::backend::x86_v1::prelude,
            any(target_arch = "x86", target_arch = "x86_64"), $( $(#[$m])* fn $name() $body )*);
        $crate::__backend_mod_concrete!(x86_v2, ::thermite::backend::x86_v2::X86V2,
            ::thermite::backend::x86_v2::prelude,
            any(target_arch = "x86", target_arch = "x86_64"), $( $(#[$m])* fn $name() $body )*);
        $crate::__backend_mod_concrete!(x86_v3, ::thermite::backend::x86_v3::X86V3,
            ::thermite::backend::x86_v3::prelude,
            any(target_arch = "x86", target_arch = "x86_64"), $( $(#[$m])* fn $name() $body )*);
        $crate::__backend_mod_concrete!(x86_v4, ::thermite::backend::x86_v4::X86V4Default,
            ::thermite::backend::x86_v4::prelude,
            all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"),
            $( $(#[$m])* fn $name() $body )*);
        $crate::__backend_mod_concrete!(neon, ::thermite::backend::neon::Neon,
            ::thermite::backend::neon::prelude, target_arch = "aarch64", $( $(#[$m])* fn $name() $body )*);
        $crate::__backend_mod_concrete!(wasm, ::thermite::backend::wasm::Wasm,
            ::thermite::backend::wasm::prelude,
            all(target_arch = "wasm32", feature = "wasm"), $( $(#[$m])* fn $name() $body )*);
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __backend_mod_concrete {
    ($modname:ident, $backend:ty, $prelude:path, $cfg:meta, $( $(#[$m:meta])* fn $name:ident() $body:block )*) => {
        #[cfg($cfg)]
        mod $modname {
            mod imp {
                #[allow(unused_imports)]
                use super::super::*;
                #[allow(unused_imports)]
                use $prelude::*;
                #[allow(dead_code)]
                pub type S = $backend;
                $(
                    #[allow(dead_code)]
                    #[thermite::dispatch(S)]
                    pub fn $name() $body
                )*
            }
            $(
                $(#[$m])*
                #[test]
                fn $name() {
                    $crate::harness::run::<imp::S>(imp::$name);
                }
            )*
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __backend_mod {
    ($modname:ident, $backend:ty, $cfg:meta, $( $(#[$m:meta])* $name:ident )*) => {
        #[cfg($cfg)]
        mod $modname {
            $(
                $(#[$m])*
                #[test]
                fn $name() {
                    $crate::harness::run::<$backend>(super::$name::<$backend>);
                }
            )*
        }
    };
}

/// Stamp a differential test for a **unary** register op.
///
/// `$ut` is the backend register under test, `$rf` the scalar reference
/// register (same `Element` and `Lanes`). `$method` is the trait method name
/// shared by both (e.g. `sqrt`, `neg`, `not`).
#[macro_export]
macro_rules! diff_unary {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        for input in $crate::harness::corpus::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng) {
            let a_ut = $crate::harness::make_array::<$ut>(&input);
            let a_rf = $crate::harness::make_array::<$rf>(&input);
            let got = $crate::harness::read::<$ut>(&<$ut>::$method(a_ut));
            let want = $crate::harness::read::<$rf>(&<$rf>::$method(a_rf));
            $crate::harness::assert_lanes_eq(
                &format!("{} [{}]", $label, stringify!($method)),
                &[input.as_slice()],
                &got,
                &want,
                $tol,
            );
        }
    }};
}

/// Stamp a differential test for a **binary** register op.
#[macro_export]
macro_rules! diff_binary {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let (xs, ys) = $crate::harness::corpus_pair::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng);
        for (x, y) in xs.iter().zip(ys.iter()) {
            let got = $crate::harness::read::<$ut>(&<$ut>::$method(
                $crate::harness::make_array::<$ut>(x),
                $crate::harness::make_array::<$ut>(y),
            ));
            let want = $crate::harness::read::<$rf>(&<$rf>::$method(
                $crate::harness::make_array::<$rf>(x),
                $crate::harness::make_array::<$rf>(y),
            ));
            $crate::harness::assert_lanes_eq(
                &format!("{} [{}]", $label, stringify!($method)),
                &[x.as_slice(), y.as_slice()],
                &got,
                &want,
                $tol,
            );
        }
    }};
}

/// Stamp a differential test for a **horizontal reduction** (`Storage -> Element`).
#[macro_export]
macro_rules! diff_reduce {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        for input in $crate::harness::corpus::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng) {
            let got = <$ut>::$method($crate::harness::make_array::<$ut>(&input));
            let want = <$rf>::$method($crate::harness::make_array::<$rf>(&input));
            $crate::harness::assert_lanes_eq(
                &format!("{} [{}]", $label, stringify!($method)),
                &[input.as_slice()],
                &[got],
                &[want],
                $tol,
            );
        }
    }};
}

/// Stamp a differential test for a **per-lane variable shift** (`shlv`/`shrv`/
/// `srav`), where the shift amount is itself a vector, one count per lane.
///
/// Distinct from [`diff_shift!`]-style uniform-amount coverage in two ways that
/// each hide a real bug class:
///
/// - On SSE the 64-bit forms have no native instruction and are polyfilled, and a
///   lane-swap in that polyfill (v1/v2) silently transposes lanes, which a
///   uniform amount cannot see.
/// - The 8-bit forms have no native x86 instruction at any level and must be
///   emulated by widening, shifting, and narrowing. Narrowing with a saturating
///   pack instead of a truncating one is the defect fearless_simd shipped in
///   their `shl` (their #287/#289); the variable-amount path is the same shape.
///
/// Amounts are drawn per lane from `[0, bits)` ONLY.
///
/// Counts `>= bits` are deliberately excluded: the shift traits define the
/// result there as unspecified, so the backends legitimately disagree (x86
/// flushes to zero, NEON reads the low 8 bits of the count as signed, the
/// emulated paths wrap) and a differential against the scalar oracle would be
/// asserting a guarantee that was explicitly not made. Widening this range
/// tests the docs, not the code.

/// Integer `div`/`rem` against a pure-Rust oracle, not the scalar backend. They never
/// panic: overflow wraps (`MIN / -1 == MIN`, `MIN % -1 == 0`), and a zero divisor
/// gives `x / 0 == 0`, `x % 0 == x`. Lane 0 of every input is the overflow case
/// (`0 / MAX` when unsigned), lane 1 has a zero divisor, and lanes 2 and 3 are
/// `MAX / 1` and `MIN / 1`: the full-range quotients a float-path division has to
/// convert back (unsigned quotients reach `2^31` only when dividing by 1).
#[macro_export]
macro_rules! diff_int_div {
    ($label:expr, $ut:ty) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let corpus = $crate::harness::corpus::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng);
        for (x, y) in corpus.iter().zip(corpus.iter().rev()) {
            let mut x = x.clone();
            let mut y = y.clone();
            x[0] = <<$ut as ::thermite::register::Register>::Element>::MIN;
            y[0] = (0 as <$ut as ::thermite::register::Register>::Element).wrapping_sub(1);
            if lanes > 1 {
                y[1] = 0;
            }
            if lanes > 3 {
                (x[2], y[2]) = (<<$ut as ::thermite::register::Register>::Element>::MAX, 1);
                (x[3], y[3]) = (<<$ut as ::thermite::register::Register>::Element>::MIN, 1);
            }
            let (vx, vy) = (
                $crate::harness::make_array::<$ut>(&x),
                $crate::harness::make_array::<$ut>(&y),
            );
            let q: Vec<_> = x
                .iter()
                .zip(&y)
                .map(|(&a, &b)| if b == 0 { 0 } else { a.wrapping_div(b) })
                .collect();
            let r: Vec<_> = x
                .iter()
                .zip(&y)
                .map(|(&a, &b)| if b == 0 { a } else { a.wrapping_rem(b) })
                .collect();
            let inputs = [x.as_slice(), y.as_slice()];
            let got_q = $crate::harness::read::<$ut>(&<$ut>::div(vx, vy));
            let got_r = $crate::harness::read::<$ut>(&<$ut>::rem(vx, vy));
            $crate::harness::assert_lanes_eq(
                &format!("{} [div]", $label),
                &inputs,
                &got_q,
                &q,
                $crate::harness::Tol::Exact,
            );
            $crate::harness::assert_lanes_eq(
                &format!("{} [rem]", $label),
                &inputs,
                &got_r,
                &r,
                $crate::harness::Tol::Exact,
            );
        }
    }};
}

/// Every `(a, b)` i8 pair through `div`, against `a.wrapping_div(b)` with
/// `x / 0 == 0` (so `-128 / -1 == -128`). The SIMD lowerings divide by reciprocal
/// estimates, whose margin this checks on every divisor. The divisors are rotated so
/// each pair lands in every byte position of a dword, which some lowerings treat
/// differently.
#[inline(always)]
pub fn div_i8_exhaustive<R: thermite::register::NumericRegister<Element = i8>>(label: &str) {
    let n = <R::Lanes as Unsigned>::USIZE;
    for a in i8::MIN..=i8::MAX {
        let va = make_array::<R>(&vec![a; n]);
        for r in 0..n.min(4) {
            for b0 in (0..256).step_by(n) {
                let b: Vec<i8> = (0..n).map(|i| (b0 + r + i) as u8 as i8).collect();
                let q = read::<R>(&R::div(va, make_array::<R>(&b)));
                for i in 0..n {
                    let want = if b[i] == 0 { 0 } else { a.wrapping_div(b[i]) };
                    assert_eq!(q[i], want, "{label}: {a} / {} (lane {i})", b[i]);
                }
            }
        }
    }
}

#[macro_export]
macro_rules! diff_varshift {
    ($label:expr, $ut:ty, $rf:ty, $method:ident) => {{
        use ::rand::RngExt as _;
        // No `type` aliases here: the caller is usually generic over `S`, and items
        // inside a fn body cannot name the outer generics (E0401).
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let bits = (core::mem::size_of::<<$ut as ::thermite::register::Register>::Element>() * 8)
            as <<$ut as ::thermite::register::Register>::Unsigned as ::thermite::register::Register>::Element;
        for input in $crate::harness::corpus::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng) {
            // Distinct per-lane shift amounts so a lane transposition is visible.
            let sh: Vec<_> = (0..lanes)
                .map(|_| {
                    rng.random::<<<$ut as ::thermite::register::Register>::Unsigned as ::thermite::register::Register>::Element>()
                        % bits
                })
                .collect();
            let ut_sh = $crate::harness::make_array::<<$ut as ::thermite::register::Register>::Unsigned>(&sh);
            let rf_sh = $crate::harness::make_array::<<$rf as ::thermite::register::Register>::Unsigned>(&sh);
            let got = $crate::harness::read::<$ut>(&<$ut>::$method($crate::harness::make_array::<$ut>(&input), ut_sh));
            let want = $crate::harness::read::<$rf>(&<$rf>::$method($crate::harness::make_array::<$rf>(&input), rf_sh));
            $crate::harness::assert_lanes_eq(
                &format!("{} [{}]", $label, stringify!($method)),
                &[input.as_slice()],
                &got,
                &want,
                $crate::harness::Tol::Exact,
            );
        }
    }};
}

/// Like [`diff_binary!`], but skips any input array containing a non-finite
/// element. Used for `min`/`max`, whose `NaN`/`Inf` behaviour is explicitly
/// non-IEEE and configurable via the `strict_ieee754` feature.
#[macro_export]
macro_rules! diff_binary_finite {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {{
        use $crate::harness::Diff as _;
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let (xs, ys) = $crate::harness::corpus_pair::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng);
        for (x, y) in xs.iter().zip(ys.iter()) {
            if x.iter().chain(y.iter()).any(|v| !v.finite()) {
                continue;
            }
            let got = $crate::harness::read::<$ut>(&<$ut>::$method(
                $crate::harness::make_array::<$ut>(x),
                $crate::harness::make_array::<$ut>(y),
            ));
            let want = $crate::harness::read::<$rf>(&<$rf>::$method(
                $crate::harness::make_array::<$rf>(x),
                $crate::harness::make_array::<$rf>(y),
            ));
            $crate::harness::assert_lanes_eq(
                &format!("{} [{}]", $label, stringify!($method)),
                &[x.as_slice(), y.as_slice()],
                &got,
                &want,
                $tol,
            );
        }
    }};
}

/// Like [`diff_reduce!`], but skips any input array containing a non-finite
/// element (see [`diff_binary_finite!`]).
#[macro_export]
macro_rules! diff_reduce_finite {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {{
        use $crate::harness::Diff as _;
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        for input in $crate::harness::corpus::<<$ut as ::thermite::register::Register>::Element>(lanes, &mut rng) {
            if input.iter().any(|v| !v.finite()) {
                continue;
            }
            let got = <$ut>::$method($crate::harness::make_array::<$ut>(&input));
            let want = <$rf>::$method($crate::harness::make_array::<$rf>(&input));
            $crate::harness::assert_lanes_eq(
                &format!("{} [{}]", $label, stringify!($method)),
                &[input.as_slice()],
                &[got],
                &[want],
                $tol,
            );
        }
    }};
}

// ===========================================================================
// Independent-oracle macros. Instead of differencing against the `Scalar`
// backend (which may share a generic polyfill with the SIMD backend and so
// mask a shared bug), these compare against a pure-Rust closure. This is the
// strongest test for *polyfill-backed* register ops.
// ===========================================================================

/// Backend unary op vs. a `Fn($elem) -> $elem` Rust oracle.
#[macro_export]
macro_rules! oracle_unary {
    ($label:expr, $ut:ty, $elem:ty, $method:ident, $oracle:expr, $tol:expr) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let oracle: fn($elem) -> $elem = $oracle;
        for input in $crate::harness::corpus::<$elem>(lanes, &mut rng) {
            let got = $crate::harness::read::<$ut>(&<$ut>::$method($crate::harness::make_array::<$ut>(&input)));
            let want: Vec<$elem> = input.iter().map(|&x| oracle(x)).collect();
            $crate::harness::assert_lanes_eq(
                &format!("{} [{} vs Rust]", $label, stringify!($method)),
                &[input.as_slice()],
                &got,
                &want,
                $tol,
            );
        }
    }};
}

/// Backend binary op vs. a `Fn($elem, $elem) -> $elem` Rust oracle.
#[macro_export]
macro_rules! oracle_binary {
    ($label:expr, $ut:ty, $elem:ty, $method:ident, $oracle:expr, $tol:expr) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let oracle: fn($elem, $elem) -> $elem = $oracle;
        let (xs, ys) = $crate::harness::corpus_pair::<$elem>(lanes, &mut rng);
        for (x, y) in xs.iter().zip(ys.iter()) {
            let got = $crate::harness::read::<$ut>(&<$ut>::$method(
                $crate::harness::make_array::<$ut>(x),
                $crate::harness::make_array::<$ut>(y),
            ));
            let want: Vec<$elem> = x.iter().zip(y.iter()).map(|(&a, &b)| oracle(a, b)).collect();
            $crate::harness::assert_lanes_eq(
                &format!("{} [{} vs Rust]", $label, stringify!($method)),
                &[x.as_slice(), y.as_slice()],
                &got,
                &want,
                $tol,
            );
        }
    }};
}

/// Backend `fn(Storage, u32) -> Storage` shift/rotate op vs. a
/// `Fn($elem, u32) -> $elem` Rust oracle, swept over every shift amount.
#[macro_export]
macro_rules! oracle_shift {
    ($label:expr, $ut:ty, $elem:ty, $method:ident, $oracle:expr) => {{
        let mut rng = $crate::harness::rng();
        let lanes = <<$ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let bits = (core::mem::size_of::<$elem>() * 8) as u32;
        let oracle: fn($elem, u32) -> $elem = $oracle;
        for input in $crate::harness::corpus::<$elem>(lanes, &mut rng) {
            for sh in 0..bits {
                let got = $crate::harness::read::<$ut>(&<$ut>::$method($crate::harness::make_array::<$ut>(&input), sh));
                let want: Vec<$elem> = input.iter().map(|&x| oracle(x, sh)).collect();
                $crate::harness::assert_lanes_eq(
                    &format!("{} [{} vs Rust]", $label, stringify!($method)),
                    &[input.as_slice()],
                    &got,
                    &want,
                    $crate::harness::Tol::Exact,
                );
            }
        }
    }};
}

/// Differential test for a float -> int `saturating_cast`
/// (`<Dst as CastRegister<Src>>`) against the scalar backend, whose
/// float -> int saturating impl is literally `value as _`. Unlike `cast_diff!`
/// there is no domain prep: saturating casts are total (`as` semantics:
/// NaN -> 0, out-of-range clamps), so the raw corpus (NaN, infinities, and
/// out-of-range values included) is valid input and must be bit-exact.
#[macro_export]
macro_rules! sat_cast_diff {
    ($label:expr, $src_ut:ty, $dst_ut:ty, $src_rf:ty, $dst_rf:ty, $se:ty) => {{
        use ::thermite::register::CastRegister;
        let mut rng = $crate::harness::rng();
        let lanes =
            <<$src_ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        for input in $crate::harness::corpus::<$se>(lanes, &mut rng) {
            let got = $crate::harness::read::<$dst_ut>(&<$dst_ut as CastRegister<$src_ut>>::saturating_cast_from(
                $crate::harness::make_array::<$src_ut>(&input),
            ));
            let want = $crate::harness::read::<$dst_rf>(&<$dst_rf as CastRegister<$src_rf>>::saturating_cast_from(
                $crate::harness::make_array::<$src_rf>(&input),
            ));
            $crate::harness::assert_lanes_eq(
                &format!("{} [saturating_cast vs scalar `as`]", $label),
                &[],
                &got,
                &want,
                Tol::Exact,
            );
        }
    }};
}

/// Differential test for `fast_cast` (`<Dst as CastRegister<Src>>::fast_cast_from`).
///
/// `fast_cast` is the deliberately-narrow-domain conversion: out of range it
/// returns unspecified values by contract, so `$prep` must map the corpus into
/// the domain where it *is* defined, and, for float sources, onto integral
/// values, because the magic-number lowerings round to nearest where `as`
/// truncates.
///
/// The scalar backend is the oracle and is a genuinely independent one here: it
/// has no `fast_cast` override at all, so it falls through to `cast_from`, which
/// is plain `as`. It cannot share a bug with the magic-number path under test.
#[macro_export]
macro_rules! fast_cast_diff {
    ($label:expr, $src_ut:ty, $dst_ut:ty, $src_rf:ty, $dst_rf:ty, $se:ty, $prep:expr) => {{
        use ::thermite::register::CastRegister;
        let mut rng = $crate::harness::rng();
        let lanes =
            <<$src_ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let prep: fn($se) -> $se = $prep;
        for raw in $crate::harness::corpus::<$se>(lanes, &mut rng) {
            let input: Vec<$se> = raw.iter().map(|&x| prep(x)).collect();
            let got = $crate::harness::read::<$dst_ut>(&<$dst_ut as CastRegister<$src_ut>>::fast_cast_from(
                $crate::harness::make_array::<$src_ut>(&input),
            ));
            let want = $crate::harness::read::<$dst_rf>(&<$dst_rf as CastRegister<$src_rf>>::cast_from(
                $crate::harness::make_array::<$src_rf>(&input),
            ));
            $crate::harness::assert_lanes_eq(
                &format!("{} [fast_cast vs scalar `as`]", $label),
                &[],
                &got,
                &want,
                Tol::Exact,
            );
        }
    }};
}

/// Differential test for a numeric `cast` (`<Dst as CastRegister<Src>>`).
///
/// The scalar backend's `cast_from` is literally `value as _`, so this is a
/// differential against Rust's built-in `as` (the documented "like `as`"
/// contract). `$prep` maps each source element before the cast (applied
/// identically to both backends) so float->int gates can stay in the
/// in-range domain where the contract is unambiguous. Pass `|x| x` otherwise.
#[macro_export]
macro_rules! cast_diff {
    ($label:expr, $src_ut:ty, $dst_ut:ty, $src_rf:ty, $dst_rf:ty, $se:ty, $prep:expr, $tol:expr) => {{
        use ::thermite::register::CastRegister;
        let mut rng = $crate::harness::rng();
        let lanes =
            <<$src_ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        let prep: fn($se) -> $se = $prep;
        for raw in $crate::harness::corpus::<$se>(lanes, &mut rng) {
            let input: Vec<$se> = raw.iter().map(|&x| prep(x)).collect();
            let got = $crate::harness::read::<$dst_ut>(&<$dst_ut as CastRegister<$src_ut>>::cast_from(
                $crate::harness::make_array::<$src_ut>(&input),
            ));
            let want = $crate::harness::read::<$dst_rf>(&<$dst_rf as CastRegister<$src_rf>>::cast_from(
                $crate::harness::make_array::<$src_rf>(&input),
            ));
            $crate::harness::assert_lanes_eq(&format!("{} [cast vs scalar `as`]", $label), &[], &got, &want, $tol);
        }
    }};
}

/// Stamp a differential test for a same-size `BitCastRegister::from_bits` (a byte
/// reinterpret, e.g. `i8 <-> u8`). The SIMD `from_bits` is compared against the scalar
/// backend's, which is the same byte reinterpret, so the result is bit-exact. `$se` is the
/// SOURCE element type the corpus is generated over.
#[macro_export]
macro_rules! bitcast_diff {
    ($label:expr, $src_ut:ty, $dst_ut:ty, $src_rf:ty, $dst_rf:ty, $se:ty) => {{
        use ::thermite::register::BitCastRegister;
        let mut rng = $crate::harness::rng();
        let lanes =
            <<$src_ut as ::thermite::register::CoreRegister>::Lanes as ::generic_array::typenum::Unsigned>::USIZE;
        for input in $crate::harness::corpus::<$se>(lanes, &mut rng) {
            let got = $crate::harness::read::<$dst_ut>(&<$dst_ut as BitCastRegister<$src_ut>>::from_bits(
                $crate::harness::make_array::<$src_ut>(&input),
            ));
            let want = $crate::harness::read::<$dst_rf>(&<$dst_rf as BitCastRegister<$src_rf>>::from_bits(
                $crate::harness::make_array::<$src_rf>(&input),
            ));
            $crate::harness::assert_lanes_eq(&format!("{} [bitcast vs scalar]", $label), &[], &got, &want, Tol::Exact);
        }
    }};
}

/// ULP error of `got` relative to `want` for `f64`. Bit-equal values and matching NaNs
/// return `0.0`; mismatched non-finite values return `f64::INFINITY`.
pub fn ulp_f64(got: f64, want: f64) -> f64 {
    if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
        return 0.0;
    }
    if !got.is_finite() || !want.is_finite() {
        return f64::INFINITY;
    }
    let ulp = f64::from_bits(want.abs().to_bits() + 1) - want.abs();
    (got - want).abs() / ulp
}

/// ULP error of `got` relative to `want` for `f32`. Bit-equal values and matching NaNs
/// return `0.0`; mismatched non-finite values return `f64::INFINITY`.
pub fn ulp_f32(got: f32, want: f32) -> f64 {
    if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
        return 0.0;
    }
    if !got.is_finite() || !want.is_finite() {
        return f64::INFINITY;
    }
    let ulp = f32::from_bits(want.abs().to_bits() + 1) - want.abs();
    ((got - want).abs() / ulp) as f64
}
