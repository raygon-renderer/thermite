//! `rem_quot` and `FloatMath::fmod` against libm.
//!
//! Every reference comes from libm or std, never from the kernel:
//!
//! - `Trunc`: `fmod`. `Nearest`: `remainder`, with the quotient bits from `remquo`.
//! - `Floor`: `fmod` plus `y` when the result's sign differs from `y`'s, which is one
//!   correctly rounded add. A zero takes the sign of `y`.
//! - `Euclid`: std's `rem_euclid`.
//! - Quotients: `remquo` rounds to nearest, so the truncated magnitude is one less
//!   wherever that rounded away from zero (the IEEE remainder's sign opposes `x`'s).
//!   `Floor` and `Euclid` add one where they wrap.
//!
//! `Trunc` and `Nearest` are exact, so every comparison is bit-exact, with any NaN
//! matching any NaN except where `Reference` promises libm's payload.
//!
//! Every compiled backend runs the same corpus. The test binaries are built without
//! `+fma`, so the scalar, x86_v1 and x86_v2 backends take the Dekker `two_prod` arm and
//! x86_v3 the fused one.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]

mod harness;

use thermite::math::policy::policies::{Performance, Precision, PreserveDenormals, Reference};
use thermite::math::policy::{DenormalBehavior, PolicyParameters, PrecisionPolicy};
use thermite::prelude::*;
use thermite::rem::{Euclid, Floor, Nearest, RemMode, RemRounding, Trunc};
use thermite::simd::Simd;

/// splitmix64, so the corpus is identical on every run and backend.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Pads to a multiple of 16 lanes with `(1, 1)`, which every lane width divides.
fn pad<T: Copy>(mut pairs: Vec<(T, T)>, one: T) -> Vec<(T, T)> {
    while pairs.len() % 16 != 0 {
        pairs.push((one, one));
    }
    pairs
}

/// Best at the flushing default, to check `fmod` applies the policy's flush.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct FlushBest;

impl Policy for FlushBest {
    const POLICY: PolicyParameters = PolicyParameters {
        precision: PrecisionPolicy::Best,
        denormal_behavior: DenormalBehavior::FlushToZero,
        ..PolicyParameters::DEFAULT
    };
}

macro_rules! element_suite {
    ($t:ident, $bits:ty, $it:ty, $p:expr, $fmod:path, $remainder:path, $remquo:path) => {
        pub mod $t {
            use super::*;

            pub fn corpus() -> Vec<($t, $t)> {
                let min_sub = <$t>::from_bits(1);
                let max_sub = <$t>::from_bits(<$t>::MIN_POSITIVE.to_bits() - 1);

                let specials: &[$t] = &[
                    0.0,
                    -0.0,
                    min_sub,
                    -min_sub,
                    max_sub,
                    <$t>::MIN_POSITIVE,
                    0.1,
                    -0.1,
                    0.7,
                    1.0,
                    -1.0,
                    1.5,
                    2.5,
                    3.0,
                    -3.0,
                    1e20,
                    <$t>::MAX / 3.0,
                    <$t>::MAX,
                    -<$t>::MAX,
                    <$t>::INFINITY,
                    <$t>::NEG_INFINITY,
                    <$t>::NAN,
                ];

                let mut pairs = Vec::new();
                for &x in specials {
                    for &y in specials {
                        pairs.push((x, y));
                    }
                }

                // A quotient that rounds up onto an integer (1 / 0.1 == 10.0 while the true
                // quotient is just under 10), one far past 2^p, zero results that must carry
                // the sign of x, and exact halves for the ties-to-even rule.
                pairs.extend_from_slice(&[
                    (1.0, 0.1),
                    (1e20, 0.7),
                    (-3.0, 3.0),
                    (-6.0, 1.5),
                    (<$t>::MAX, 1.0),
                    (2.5, 1.0),
                    (3.5, 1.0),
                    (-2.5, 1.0),
                    (-3.5, -1.0),
                ]);

                let mut rng = Rng(0x5EED_F00D ^ $p);

                // Arbitrary bit patterns: every exponent, subnormals, infinities and NaNs.
                for _ in 0..40_000 {
                    let x = <$t>::from_bits(rng.next() as $bits);
                    let y = <$t>::from_bits(rng.next() as $bits);
                    pairs.push((x, y));
                }

                // Near-integer and near-half quotients: x = n * y, (n + 1/2) * y and their
                // neighbours.
                for _ in 0..20_000 {
                    let y = <$t>::from_bits(rng.next() as $bits).abs();
                    if !y.is_finite() || y == 0.0 {
                        continue;
                    }
                    let n = (rng.next() % (1 << 20)) as $t + 1.0;
                    for x in [n * y, (n + 0.5) * y] {
                        if !x.is_finite() {
                            continue;
                        }
                        pairs.push((x, y));
                        pairs.push((x.next_up(), y));
                        pairs.push((-x.next_down(), -y));
                    }
                }

                pad(pairs, 1.0)
            }

            /// Pairs whose quotient is certainly below `2^bits`: the rounded division is
            /// within a factor of two, so this filters at `2^(bits - 1)`. Non-finite and
            /// zero cases stay in, since every setting must handle them.
            pub fn within(pairs: &[($t, $t)], bits: i32) -> Vec<($t, $t)> {
                let bound = (2.0 as $t).powi(bits - 1);
                let kept = pairs
                    .iter()
                    .copied()
                    .filter(|&(x, y)| !x.is_finite() || !y.is_finite() || y == 0.0 || (x / y).abs() < bound)
                    .collect();
                pad(kept, 1.0)
            }

            /// Subnormals replaced by a zero of the same sign.
            pub fn flush(v: $t) -> $t {
                if v.is_subnormal() { (0.0 as $t).copysign(v) } else { v }
            }

            /// Reference remainder and quotient for `mode`, with the quotient reduced to its
            /// low `n` bits and given the sign of `x / y`, zero where the result is NaN.
            pub fn reference(mode: RemRounding, x: $t, y: $t, n: u32) -> ($t, i64) {
                let rt = $fmod(x, y);
                let (rn, quo) = $remquo(x, y);

                if rt.is_nan() {
                    return (rt, 0);
                }

                // |trunc(x/y)| from the nearest quotient
                let rounded_up = rn != 0.0 && (rn < 0.0) != (x < 0.0);
                let mut mag = (quo as i64).abs() - rounded_up as i64;

                let r = match mode {
                    RemRounding::Trunc => rt,
                    RemRounding::Nearest => {
                        mag = (quo as i64).abs();
                        $remainder(x, y)
                    }
                    RemRounding::Floor => {
                        let wrap = rt != 0.0 && (rt < 0.0) != (y < 0.0);
                        mag += wrap as i64;
                        if wrap { rt + y } else if rt == 0.0 { (0.0 as $t).copysign(y) } else { rt }
                    }
                    RemRounding::Euclid => {
                        mag += (rt < 0.0) as i64;
                        x.rem_euclid(y)
                    }
                };

                let mag = mag & ((1i64 << n) - 1);
                let neg = (x < 0.0) != (y < 0.0);
                (r, if neg { -mag } else { mag })
            }

            #[inline(always)]
            pub fn run_fmod<V: FloatVectorWithBits<Element = $t>, P: Policy>(pairs: &[($t, $t)]) -> Vec<$t> {
                let xs: Vec<$t> = pairs.iter().map(|p| p.0).collect();
                let ys: Vec<$t> = pairs.iter().map(|p| p.1).collect();
                let mut out = vec![0.0; pairs.len()];

                for ((x, y), o) in xs
                    .chunks_exact(V::LANES)
                    .zip(ys.chunks_exact(V::LANES))
                    .zip(out.chunks_exact_mut(V::LANES))
                {
                    V::from_slice(x).fmod_p::<P>(V::from_slice(y)).copy_to_slice(o);
                }

                out
            }

            #[inline(always)]
            pub fn run_rem_quot<V, M: RemMode, const QBITS: u32, const QRANGE: u32>(
                pairs: &[($t, $t)],
            ) -> (Vec<$t>, Vec<$it>)
            where
                V: FloatVectorWithBits<Element = $t, SignedBits: GenericVector<Element = $it>>,
            {
                let xs: Vec<$t> = pairs.iter().map(|p| p.0).collect();
                let ys: Vec<$t> = pairs.iter().map(|p| p.1).collect();
                let mut out = vec![0.0; pairs.len()];
                let mut quo = vec![0; pairs.len()];

                for (((x, y), o), q) in xs
                    .chunks_exact(V::LANES)
                    .zip(ys.chunks_exact(V::LANES))
                    .zip(out.chunks_exact_mut(V::LANES))
                    .zip(quo.chunks_exact_mut(V::LANES))
                {
                    let (r, n) = V::from_slice(x).rem_quot::<M, QBITS, QRANGE>(V::from_slice(y));
                    r.copy_to_slice(o);
                    n.copy_to_slice(q);
                }

                (out, quo)
            }

            #[inline(always)]
            pub fn run_remainder<V: FloatVectorWithBits<Element = $t>, P: Policy>(pairs: &[($t, $t)]) -> Vec<$t> {
                let xs: Vec<$t> = pairs.iter().map(|p| p.0).collect();
                let ys: Vec<$t> = pairs.iter().map(|p| p.1).collect();
                let mut out = vec![0.0; pairs.len()];

                for ((x, y), o) in xs
                    .chunks_exact(V::LANES)
                    .zip(ys.chunks_exact(V::LANES))
                    .zip(out.chunks_exact_mut(V::LANES))
                {
                    V::from_slice(x).remainder_p::<P>(V::from_slice(y)).copy_to_slice(o);
                }

                out
            }

            #[inline(always)]
            pub fn run_divmod<V, P: Policy, M: RemMode>(pairs: &[($t, $t)]) -> (Vec<$t>, Vec<$it>)
            where
                V: FloatVectorWithBits<Element = $t, SignedBits: GenericVector<Element = $it>>,
            {
                let xs: Vec<$t> = pairs.iter().map(|p| p.0).collect();
                let ys: Vec<$t> = pairs.iter().map(|p| p.1).collect();
                let mut out = vec![0.0; pairs.len()];
                let mut quo = vec![0; pairs.len()];

                for (((x, y), o), q) in xs
                    .chunks_exact(V::LANES)
                    .zip(ys.chunks_exact(V::LANES))
                    .zip(out.chunks_exact_mut(V::LANES))
                    .zip(quo.chunks_exact_mut(V::LANES))
                {
                    let (n, r) = V::from_slice(x).divmod_p::<P, M>(V::from_slice(y));
                    r.copy_to_slice(o);
                    n.copy_to_slice(q);
                }

                (out, quo)
            }

            /// `divmod` against the reference: the remainder bit-exact, the quotient's sign
            /// and its magnitude mod `2^min(m, 31)` (`remquo` reports 31 bits, and `divmod`
            /// keeps `m`).
            pub fn check_divmod(mode: RemRounding, pairs: &[($t, $t)], got: (Vec<$t>, Vec<$it>), what: &str) {
                let n = ($p - 1).min(31);
                let low = (1i64 << n) - 1;
                let (r, q) = got;
                let q: Vec<$it> = q
                    .iter()
                    .map(|&v| {
                        let v = v as i64;
                        (v.signum() * (v.abs() & low)) as $it
                    })
                    .collect();
                check_rem_quot(mode, n as u32, pairs, (r, q), what);
            }

            /// `fmod` bit-exact against libm on `pairs`, with inputs passed through `prep`.
            pub fn check_fmod(pairs: &[($t, $t)], got: &[$t], nan_bits: bool, prep: fn($t) -> $t, what: &str) {
                check_libm(pairs, got, nan_bits, prep, $fmod, what)
            }

            /// `remainder` bit-exact against libm, as [`check_fmod`].
            pub fn check_remainder(pairs: &[($t, $t)], got: &[$t], nan_bits: bool, prep: fn($t) -> $t, what: &str) {
                check_libm(pairs, got, nan_bits, prep, $remainder, what)
            }

            fn check_libm(
                pairs: &[($t, $t)],
                got: &[$t],
                nan_bits: bool,
                prep: fn($t) -> $t,
                reference: fn($t, $t) -> $t,
                what: &str,
            ) {
                let mut failures = 0;
                for (&(x, y), &got) in pairs.iter().zip(got) {
                    let want = reference(prep(x), prep(y));

                    // With two NaN operands Rust leaves the payload unspecified (LLVM may
                    // commute the multiply), so only one-NaN cases can be held to exact bits.
                    let exact_nan = nan_bits && !(x.is_nan() && y.is_nan());
                    let ok = if want.is_nan() && !exact_nan { got.is_nan() } else { got.to_bits() == want.to_bits() };

                    if !ok {
                        if failures < 10 {
                            eprintln!(
                                "{what}: ({x:e}, {y:e}) = {got:e} ({:#x}), want {want:e} ({:#x})",
                                got.to_bits(),
                                want.to_bits()
                            );
                        }
                        failures += 1;
                    }
                }
                assert_eq!(failures, 0, "{what}: {failures} of {} lanes differ from libm", pairs.len());
            }

            pub fn check_rem_quot(mode: RemRounding, n: u32, pairs: &[($t, $t)], got: (Vec<$t>, Vec<$it>), what: &str) {
                let mut failures = 0;
                for (i, &(x, y)) in pairs.iter().enumerate() {
                    let (want_r, want_q) = reference(mode, x, y, n);
                    let (got_r, got_q) = (got.0[i], got.1[i] as i64);

                    let r_ok = if want_r.is_nan() { got_r.is_nan() } else { got_r.to_bits() == want_r.to_bits() };
                    let q_ok = n == 0 || got_q == want_q;

                    if !(r_ok && q_ok) {
                        if failures < 10 {
                            eprintln!(
                                "{what}: ({x:e}, {y:e}) = ({got_r:e} [{:#x}], {got_q}), want ({want_r:e} [{:#x}], {want_q})",
                                got_r.to_bits(),
                                want_r.to_bits()
                            );
                        }
                        failures += 1;
                    }
                }
                assert_eq!(failures, 0, "{what}: {failures} of {} lanes differ from the reference", pairs.len());
            }
        }
    };
}

element_suite!(f64, u64, i64, 53, libm::fmod, libm::remainder, libm::remquo);
element_suite!(f32, u32, i32, 24, libm::fmodf, libm::remainderf, libm::remquof);

fn id64(v: f64) -> f64 {
    v
}

fn id32(v: f32) -> f32 {
    v
}

/// wasm learns whether its relaxed `nmadd` fuses only at run time, and `rem_quot` picks
/// an arm by it, so a given engine only ever runs one. Both arms are correct on any
/// engine (an unfused `nmul_add` falls back to the correctly rounded emulation), so run
/// each explicitly.
#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
mod wasm_arms {
    use super::*;
    use thermite::backend::generic::polyfills::rem_quot_with;
    use thermite::backend::wasm::registers::{F32x4Wasm, F64x2Wasm};
    use thermite::register::FloatRegister;

    macro_rules! arm {
        ($t:ident, $it:ty, $reg:ty, $mode:ty, $rounding:expr, $fused:literal) => {{
            let pairs = $t::corpus();
            let mut out = vec![0.0; pairs.len()];
            let mut quo: Vec<$it> = vec![0; pairs.len()];
            let lanes = <Vector<$reg> as GenericVector>::LANES;

            for (i, chunk) in pairs.chunks_exact(lanes).enumerate() {
                let xs: Vec<$t> = chunk.iter().map(|p| p.0).collect();
                let ys: Vec<$t> = chunk.iter().map(|p| p.1).collect();
                let (r, q) = rem_quot_with::<$reg, $mode, 3, { u32::MAX }, $fused, false>(
                    Vector::<$reg>::from_slice(&xs).0,
                    Vector::<$reg>::from_slice(&ys).0,
                );
                Vector::<$reg>(r).copy_to_slice(&mut out[i * lanes..][..lanes]);
                Vector::<<$reg as FloatRegister>::SignedBits>(q).copy_to_slice(&mut quo[i * lanes..][..lanes]);
            }

            $t::check_rem_quot(
                $rounding,
                3,
                &pairs,
                (out, quo),
                concat!(stringify!($reg), " fused=", $fused),
            );
        }};
    }

    #[test]
    fn both_arms() {
        eprintln!(
            "engine: f64 nmadd fused = {}, f32 nmadd fused = {}",
            thermite::backend::wasm::polyfills::math::f64x2_nmadd_is_fused(),
            thermite::backend::wasm::polyfills::math::f32x4_nmadd_is_fused(),
        );

        arm!(f64, i64, F64x2Wasm, Trunc, RemRounding::Trunc, true);
        arm!(f64, i64, F64x2Wasm, Trunc, RemRounding::Trunc, false);
        arm!(f64, i64, F64x2Wasm, Nearest, RemRounding::Nearest, true);
        arm!(f64, i64, F64x2Wasm, Nearest, RemRounding::Nearest, false);
        arm!(f32, i32, F32x4Wasm, Trunc, RemRounding::Trunc, true);
        arm!(f32, i32, F32x4Wasm, Trunc, RemRounding::Trunc, false);
        arm!(f32, i32, F32x4Wasm, Nearest, RemRounding::Nearest, true);
        arm!(f32, i32, F32x4Wasm, Nearest, RemRounding::Nearest, false);
    }
}

/// `divmod` in every rounding mode, which also covers `modulo` (its remainder half).
macro_rules! divmod_modes {
    ($t:ident, $v:ty, $p:ty, $pairs:expr, $what:literal) => {{
        let pairs = $pairs;
        $t::check_divmod(
            RemRounding::Trunc,
            &pairs,
            $t::run_divmod::<$v, $p, Trunc>(&pairs),
            concat!($what, " Trunc"),
        );
        $t::check_divmod(
            RemRounding::Nearest,
            &pairs,
            $t::run_divmod::<$v, $p, Nearest>(&pairs),
            concat!($what, " Nearest"),
        );
        $t::check_divmod(
            RemRounding::Floor,
            &pairs,
            $t::run_divmod::<$v, $p, Floor>(&pairs),
            concat!($what, " Floor"),
        );
        $t::check_divmod(
            RemRounding::Euclid,
            &pairs,
            $t::run_divmod::<$v, $p, Euclid>(&pairs),
            concat!($what, " Euclid"),
        );
    }};
}

macro_rules! modes {
    ($t:ident, $v:ty, $pairs:expr, $range:literal, $what:literal) => {{
        let pairs = $pairs;
        $t::check_rem_quot(
            RemRounding::Trunc,
            3,
            &pairs,
            $t::run_rem_quot::<$v, Trunc, 3, $range>(&pairs),
            concat!($what, " Trunc"),
        );
        $t::check_rem_quot(
            RemRounding::Nearest,
            20,
            &pairs,
            $t::run_rem_quot::<$v, Nearest, 20, $range>(&pairs),
            concat!($what, " Nearest"),
        );
        $t::check_rem_quot(
            RemRounding::Nearest,
            0,
            &pairs,
            $t::run_rem_quot::<$v, Nearest, 0, $range>(&pairs),
            concat!($what, " Nearest, no quotient"),
        );
        $t::check_rem_quot(
            RemRounding::Floor,
            3,
            &pairs,
            $t::run_rem_quot::<$v, Floor, 3, $range>(&pairs),
            concat!($what, " Floor"),
        );
        $t::check_rem_quot(
            RemRounding::Euclid,
            3,
            &pairs,
            $t::run_rem_quot::<$v, Euclid, 3, $range>(&pairs),
            concat!($what, " Euclid"),
        );
    }};
}

for_each_backend! {
    // --- rem_quot, every mode, at full range and at the one- and multi-pass limits ---

    fn rem_quot_f64_full<S: Simd>() {
        modes!(f64, Vector<S::f64x4>, f64::corpus(), 4294967295, "f64x4 full");
    }

    fn rem_quot_f64_one_pass<S: Simd>() {
        modes!(f64, Vector<S::f64x4>, f64::within(&f64::corpus(), 53), 0, "f64x4 one pass");
    }

    fn rem_quot_f64_range_64<S: Simd>() {
        modes!(f64, Vector<S::f64x4>, f64::within(&f64::corpus(), 64), 64, "f64x4 range 64");
    }

    fn rem_quot_f32_full<S: Simd>() {
        modes!(f32, Vector<S::f32x8>, f32::corpus(), 4294967295, "f32x8 full");
    }

    fn rem_quot_f32_one_pass<S: Simd>() {
        modes!(f32, Vector<S::f32x8>, f32::within(&f32::corpus(), 24), 0, "f32x8 one pass");
    }

    fn rem_quot_f32_range_64<S: Simd>() {
        modes!(f32, Vector<S::f32x8>, f32::within(&f32::corpus(), 64), 64, "f32x8 range 64");
    }

    // The other widths, since a backend may override each register separately.
    fn rem_quot_widths<S: Simd>() {
        modes!(f64, Vector<S::f64x2>, f64::corpus(), 4294967295, "f64x2 full");
        modes!(f64, Vector<S::f64x8>, f64::corpus(), 4294967295, "f64x8 full");
        modes!(f32, Vector<S::f32x4>, f32::corpus(), 4294967295, "f32x4 full");
        modes!(f32, Vector<S::f32x16>, f32::corpus(), 4294967295, "f32x16 full");
    }

    // --- FloatMath::fmod ---

    fn fmod_f64_best<S: Simd>() {
        let all = f64::corpus();
        let got = f64::run_fmod::<Vector<S::f64x4>, PreserveDenormals<Precision>>(&all);
        f64::check_fmod(&all, &got, false, id64, "f64x4 Best");
    }

    fn fmod_f64_average<S: Simd>() {
        let pairs = f64::within(&f64::corpus(), 64);
        let got = f64::run_fmod::<Vector<S::f64x4>, PreserveDenormals<Performance>>(&pairs);
        f64::check_fmod(&pairs, &got, false, id64, "f64x4 Average");
    }

    fn fmod_f64_flush<S: Simd>() {
        let all = f64::corpus();
        let got = f64::run_fmod::<Vector<S::f64x4>, FlushBest>(&all);
        f64::check_fmod(&all, &got, false, f64::flush, "f64x4 flushed");
    }

    // `Reference` promises libm's exact bits, NaN payloads and subnormals included.
    fn fmod_f64_reference<S: Simd>() {
        let all = f64::corpus();
        let got = f64::run_fmod::<Vector<S::f64x4>, Reference>(&all);
        f64::check_fmod(&all, &got, true, id64, "f64x4 Reference");
    }

    fn fmod_f32_best<S: Simd>() {
        let all = f32::corpus();
        let got = f32::run_fmod::<Vector<S::f32x8>, PreserveDenormals<Precision>>(&all);
        f32::check_fmod(&all, &got, false, id32, "f32x8 Best");
    }

    fn fmod_f32_average<S: Simd>() {
        let pairs = f32::within(&f32::corpus(), 64);
        let got = f32::run_fmod::<Vector<S::f32x8>, PreserveDenormals<Performance>>(&pairs);
        f32::check_fmod(&pairs, &got, false, id32, "f32x8 Average");
    }

    fn fmod_f32_flush<S: Simd>() {
        let all = f32::corpus();
        let got = f32::run_fmod::<Vector<S::f32x8>, FlushBest>(&all);
        f32::check_fmod(&all, &got, false, f32::flush, "f32x8 flushed");
    }

    fn fmod_f32_reference<S: Simd>() {
        let all = f32::corpus();
        let got = f32::run_fmod::<Vector<S::f32x8>, Reference>(&all);
        f32::check_fmod(&all, &got, true, id32, "f32x8 Reference");
    }

    // --- FloatMath::divmod (and so modulo), every mode, Best and Average ---

    fn divmod_f64<S: Simd>() {
        let all = f64::corpus();
        divmod_modes!(f64, Vector<S::f64x4>, PreserveDenormals<Precision>, all.clone(), "f64x4 divmod Best");
        divmod_modes!(f64, Vector<S::f64x4>, PreserveDenormals<Performance>, f64::within(&all, 64), "f64x4 divmod Average");
    }

    fn divmod_f32<S: Simd>() {
        let all = f32::corpus();
        divmod_modes!(f32, Vector<S::f32x8>, PreserveDenormals<Precision>, all.clone(), "f32x8 divmod Best");
        divmod_modes!(f32, Vector<S::f32x8>, PreserveDenormals<Performance>, f32::within(&all, 64), "f32x8 divmod Average");
    }

    // `modulo` is `divmod`'s remainder half by construction, so one direct row per element
    // keeps the method itself exercised.
    fn modulo_direct<S: Simd>() {
        let all = f64::corpus();
        let mut got = vec![0.0; all.len()];
        let lanes = <Vector<S::f64x4> as GenericVector>::LANES;
        for (i, c) in all.chunks_exact(lanes).enumerate() {
            let x: Vec<f64> = c.iter().map(|p| p.0).collect();
            let y: Vec<f64> = c.iter().map(|p| p.1).collect();
            Vector::<S::f64x4>::from_slice(&x)
                .modulo_p::<PreserveDenormals<Precision>, Floor>(Vector::<S::f64x4>::from_slice(&y))
                .copy_to_slice(&mut got[i * lanes..][..lanes]);
        }
        let zeros = vec![0i64; all.len()];
        f64::check_rem_quot(RemRounding::Floor, 0, &all, (got, zeros), "f64x4 modulo Floor");
    }

    // --- cppreference's `std::remquo` example, ported ---
    //
    // `cos(pi * x)` loses accuracy once `pi * x` is large, because the product rounds
    // before `cos` sees it. Reducing `x` mod 1 first (nearest rounding, `|r| <= 1/2`) and
    // flipping the sign on odd quotients keeps it exact: `cos(pi (n + r)) = (-1)^n cos(pi r)`.
    // All four inputs run as one f64x4.
    fn cos_pi_remquo_example<S: Simd>() {
        type V<S> = Vector<<S as Simd>::f64x4>;

        let xs = [0.25, 1.25, 2.25, 1000000000000.25];
        let x = V::<S>::from_slice(&xs);

        let naive = (x * V::<S>::PI).cos();

        let (n, r) = x.divmod::<Nearest>(V::<S>::ONE);
        let c = (r * V::<S>::PI).cos();
        let odd = (n & <V<S> as FloatVectorWithBits>::SignedBits::ONE).cmp_ne(<V<S> as FloatVectorWithBits>::SignedBits::ZERO);
        let smart = odd.cast::<<V<S> as GenericVector>::Mask>().select(-c, c);

        let (mut naive_out, mut smart_out) = ([0.0; 4], [0.0; 4]);
        naive.copy_to_slice(&mut naive_out);
        smart.copy_to_slice(&mut smart_out);

        // The fourth has an even integer part as well, so one more with an odd one.
        let x5 = V::<S>::splat(1000000000001.25);
        let (n5, r5) = x5.divmod::<Nearest>(V::<S>::ONE);
        let c5 = (r5 * V::<S>::PI).cos().extract::<0>();
        let smart5 = if n5.extract::<0>() & 1 != 0 { -c5 } else { c5 };
        let naive5 = (x5 * V::<S>::PI).cos().extract::<0>();

        eprintln!("naive:");
        for (x, v) in xs.iter().zip(naive_out).chain([(&1000000000001.25, naive5)]) {
            eprintln!("  cos(pi * {x}) = {v:+}");
        }
        eprintln!("smart:");
        for (x, v) in xs.iter().zip(smart_out).chain([(&1000000000001.25, smart5)]) {
            eprintln!("  cos(pi * {x}) = {v:+}");
        }

        // cos(pi/4) = 1/sqrt(2). Every input is n + 1/4, exactly representable, so the
        // true values are +-FRAC_1_SQRT_2 with the sign of (-1)^n.
        let h = core::f64::consts::FRAC_1_SQRT_2;
        let want = [h, -h, h, h];
        for i in 0..4 {
            let ulps = (smart_out[i].to_bits() as i64 - want[i].to_bits() as i64).abs();
            assert!(ulps <= 2, "smart cos(pi * {}) = {:+}, want {:+} ({ulps} ulp)", xs[i], smart_out[i], want[i]);
        }
        let ulps = (smart5.to_bits() as i64 - (-h).to_bits() as i64).abs();
        assert!(ulps <= 2, "smart cos(pi * 1000000000001.25) = {smart5:+}, want {:+}", -h);

        // Thermite's own `cos_pi` reduces the same way internally.
        let mut builtin = [0.0; 4];
        x.cos_pi().copy_to_slice(&mut builtin);
        eprintln!("cos_pi:");
        for (x, v) in xs.iter().zip(builtin) {
            eprintln!("  cos_pi({x}) = {v:+}");
        }

        // `remquo(+inf, 1)`: NaN, and `divmod` reports a zero quotient for NaN lanes.
        // (There is no FE_INVALID to test: Thermite does not surface floating-point
        // exception flags.)
        let (n_inf, r_inf) = V::<S>::splat(f64::INFINITY).divmod::<Nearest>(V::<S>::ONE);
        eprintln!("divmod::<Nearest>(+inf, 1) = ({}, {})", n_inf.extract::<0>(), r_inf.extract::<0>());
        assert!(r_inf.extract::<0>().is_nan());
        assert_eq!(n_inf.extract::<0>(), 0);
    }

    // --- FloatMath::remainder, same tiers against libm::remainder ---

    fn remainder_f64<S: Simd>() {
        let all = f64::corpus();
        let got = f64::run_remainder::<Vector<S::f64x4>, PreserveDenormals<Precision>>(&all);
        f64::check_remainder(&all, &got, false, id64, "f64x4 remainder Best");

        let bounded = f64::within(&all, 64);
        let got = f64::run_remainder::<Vector<S::f64x4>, PreserveDenormals<Performance>>(&bounded);
        f64::check_remainder(&bounded, &got, false, id64, "f64x4 remainder Average");

        let got = f64::run_remainder::<Vector<S::f64x4>, FlushBest>(&all);
        f64::check_remainder(&all, &got, false, f64::flush, "f64x4 remainder flushed");

        let got = f64::run_remainder::<Vector<S::f64x4>, Reference>(&all);
        f64::check_remainder(&all, &got, true, id64, "f64x4 remainder Reference");
    }

    fn remainder_f32<S: Simd>() {
        let all = f32::corpus();
        let got = f32::run_remainder::<Vector<S::f32x8>, PreserveDenormals<Precision>>(&all);
        f32::check_remainder(&all, &got, false, id32, "f32x8 remainder Best");

        let bounded = f32::within(&all, 64);
        let got = f32::run_remainder::<Vector<S::f32x8>, PreserveDenormals<Performance>>(&bounded);
        f32::check_remainder(&bounded, &got, false, id32, "f32x8 remainder Average");

        let got = f32::run_remainder::<Vector<S::f32x8>, FlushBest>(&all);
        f32::check_remainder(&all, &got, false, f32::flush, "f32x8 remainder flushed");

        let got = f32::run_remainder::<Vector<S::f32x8>, Reference>(&all);
        f32::check_remainder(&all, &got, true, id32, "f32x8 remainder Reference");
    }
}
