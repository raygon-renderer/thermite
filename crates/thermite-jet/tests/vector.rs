//! The vector-trait surface of `TaylorJet`.
//!
//! The point of the crate is that an UNMODIFIED generic kernel, written once
//! over `V: FloatVector`, computes its own higher derivatives when instantiated
//! at `TaylorJet<Vector<R>, C>`. Every kernel below names no concrete type.

use thermite::prelude::*;
use thermite_jet::TaylorJet;

type S = Vector<f64>;
const C: usize = 5;
type J = TaylorJet<S, C>;

// =====================================================================================
// The generic kernels. No concrete vector type, lane count or element appears here.
// =====================================================================================

/// `x^3 - 2x + 1`.
fn cubic<V: FloatVector + Copy>(x: V) -> V {
    x * x * x - (x + x) + V::ONE
}

/// `1 / (1 + x^2)`, exercising the multiply and the reciprocal recurrence.
fn lorentzian<V: FloatVector + Copy>(x: V) -> V {
    (x * x + V::ONE).rcp()
}

/// `sqrt(x)`, exercising the square-root recurrence.
fn root<V: FloatVector + Copy>(x: V) -> V {
    x.sqrt()
}

/// A mixed expression: `sqrt(x) / (x + 1)`.
fn root_ratio<V: FloatVector + Copy>(x: V) -> V {
    x.sqrt() / (x + V::ONE)
}

// =====================================================================================
// Helpers
// =====================================================================================

fn seed(x: f64) -> J {
    J::variable(S::splat(x))
}

/// The un-normalized derivative `f^(k)(x)` out of lane 0.
fn deriv(j: J, k: usize) -> f64 {
    j.extractv(0).derivative(k)
}

#[track_caller]
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} != {b}");
}

// =====================================================================================
// The headline test: one kernel, two instantiations
// =====================================================================================

#[test]
fn same_kernel_at_vector_and_at_jet() {
    // Plain vector instantiation: value only.
    let plain = cubic(S::splat(2.0)).extract::<0>();
    assert_eq!(plain, 8.0 - 4.0 + 1.0);

    // Jet instantiation of the SAME function: value plus derivatives, free.
    let j = cubic(seed(2.0));

    assert_eq!(deriv(j, 0), plain); // primal agrees with the plain run
    assert_eq!(deriv(j, 1), 3.0 * 4.0 - 2.0); // 3x^2 - 2
    assert_eq!(deriv(j, 2), 6.0 * 2.0); // 6x
    assert_eq!(deriv(j, 3), 6.0);
    assert_eq!(deriv(j, 4), 0.0);
}

#[test]
fn reciprocal_kernel_gives_exact_higher_derivatives() {
    // 1/(1 + x^2) = 1 - x^2 + x^4 - ... at x = 0.
    let j = lorentzian(seed(0.0));

    assert_eq!(j.extractv(0).coefficient(0), 1.0);
    assert_eq!(j.extractv(0).coefficient(1), 0.0);
    assert_eq!(j.extractv(0).coefficient(2), -1.0);
    assert_eq!(j.extractv(0).coefficient(3), 0.0);
    assert_eq!(j.extractv(0).coefficient(4), 1.0);

    // And the plain-vector instantiation still just computes the value.
    assert_eq!(lorentzian(S::splat(0.0)).extract::<0>(), 1.0);
}

#[test]
fn sqrt_kernel_uses_the_exact_recurrence_not_a_chain_rule() {
    // sqrt(4 + h) = 2 + h/4 - h^2/64 + h^3/512 - 5 h^4/16384
    let j = root(seed(4.0));
    let e = j.extractv(0);

    close(e.coefficient(0), 2.0, 0.0);
    close(e.coefficient(1), 0.25, 1e-15);
    close(e.coefficient(2), -1.0 / 64.0, 1e-14);
    close(e.coefficient(3), 1.0 / 512.0, 1e-13);
    close(e.coefficient(4), -5.0 / 16384.0, 1e-12);

    assert_eq!(root(S::splat(4.0)).extract::<0>(), 2.0);
}

#[test]
fn rsqrt_is_the_reciprocal_of_sqrt() {
    let x = seed(4.0);
    let r = FloatVector::rsqrt(x);

    // r * sqrt(x) == 1 as a whole jet.
    let one = r * FloatVector::sqrt(x);
    let e = one.extractv(0);
    close(e.coefficient(0), 1.0, 1e-15);
    for k in 1..C {
        assert!(e.coefficient(k).abs() < 1e-14, "coefficient {k} = {}", e.coefficient(k));
    }

    // The flags are a promise: these recurrences are exact, not estimates.
    const {
        assert!(!<J as FloatVector>::HAS_APPROX_RCP);
        assert!(!<J as FloatVector>::HAS_APPROX_RSQRT);
    }
}

#[test]
fn mixed_expression_satisfies_its_defining_identity() {
    // root_ratio(x) * (x + 1) == sqrt(x), coefficient for coefficient.
    let x = seed(3.0);
    let lhs = root_ratio(x) * (x + <J as NumericVector>::ONE);
    let rhs = root(x);

    for k in 0..C {
        close(lhs.extractv(0).coefficient(k), rhs.extractv(0).coefficient(k), 1e-12);
    }
}

// =====================================================================================
// Whole-jet movement: select / min / max / clamp
// =====================================================================================

#[test]
fn select_min_max_carry_whole_jets() {
    let small = cubic(seed(0.5)); // primal 0.125 - 1 + 1 = 0.125
    let large = cubic(seed(2.0)); // primal 5.0

    assert!(small.value().extract::<0>() < large.value().extract::<0>());

    let picked = small.cmp_lt(large).select(small, large);
    let lo = small.min(large);
    let hi = small.max(large);

    for k in 0..C {
        let s = small.extractv(0).coefficient(k);
        let l = large.extractv(0).coefficient(k);

        assert_eq!(picked.extractv(0).coefficient(k), s, "select dropped coefficient {k}");
        assert_eq!(lo.extractv(0).coefficient(k), s, "min dropped coefficient {k}");
        assert_eq!(hi.extractv(0).coefficient(k), l, "max dropped coefficient {k}");
    }

    // A jet whose primal is not merely the smaller value: min must not mix a
    // primal from one operand with coefficients from the other.
    assert_ne!(small.extractv(0).coefficient(1), large.extractv(0).coefficient(1));
}

#[test]
fn clamp_carries_whole_jets() {
    let lo = J::constant(S::splat(-1.0));
    let hi = J::constant(S::splat(1.0));

    // Primal above the upper bound: the whole jet becomes the (constant) bound.
    let over = seed(5.0);
    let clamped = over.clamp(lo, hi);
    assert_eq!(clamped.extractv(0).coefficient(0), 1.0);
    assert_eq!(clamped.extractv(0).coefficient(1), 0.0);

    // Primal inside: untouched, derivative intact.
    let inside = seed(0.25);
    let kept = inside.clamp(lo, hi);
    assert_eq!(kept.extractv(0).coefficient(0), 0.25);
    assert_eq!(kept.extractv(0).coefficient(1), 1.0);
}

// =====================================================================================
// Piecewise-constant / pass-through / sign semantics
// =====================================================================================

#[test]
fn floor_ceil_round_trunc_collapse_the_expansion() {
    let x = cubic(seed(1.3)); // a jet with genuinely non-zero coefficients
    assert_ne!(x.extractv(0).coefficient(1), 0.0);

    for collapsed in [x.floor(), x.ceil(), x.round(), x.trunc(), x.signum(), x.signed_zero()] {
        for k in 1..C {
            assert_eq!(collapsed.extractv(0).coefficient(k), 0.0, "coefficient {k} survived");
        }
    }

    assert_eq!(x.floor().extractv(0).coefficient(0), x.value().extract::<0>().floor());
    assert_eq!(x.ceil().extractv(0).coefficient(0), x.value().extract::<0>().ceil());
}

#[test]
fn fract_passes_the_higher_coefficients_through() {
    let x = seed(2.75);
    let f = x.fract();

    close(f.extractv(0).coefficient(0), 0.75, 1e-15);
    assert_eq!(f.extractv(0).coefficient(1), 1.0); // derivative of fract is 1
    for k in 2..C {
        assert_eq!(f.extractv(0).coefficient(k), 0.0);
    }
}

#[test]
fn abs_negates_the_whole_jet_when_the_primal_is_negative() {
    let neg = seed(-3.0);
    let a = SignedVector::abs(neg);

    assert_eq!(a.extractv(0).coefficient(0), 3.0);
    assert_eq!(a.extractv(0).coefficient(1), -1.0); // d|x|/dx = -1 for x < 0
    for k in 2..C {
        assert_eq!(a.extractv(0).coefficient(k), 0.0);
    }

    // Positive primal: identity.
    let pos = seed(3.0);
    let b = SignedVector::abs(pos);
    assert_eq!(b.extractv(0).coefficient(0), 3.0);
    assert_eq!(b.extractv(0).coefficient(1), 1.0);
}

#[test]
fn next_up_down_step_only_the_primal() {
    let x = seed(1.5);
    let up = x.next_up();

    assert!(up.extractv(0).coefficient(0) > 1.5);
    assert_eq!(up.extractv(0).coefficient(1), 1.0);

    let down = x.next_down();
    assert!(down.extractv(0).coefficient(0) < 1.5);
    assert_eq!(down.extractv(0).coefficient(1), 1.0);
}

#[test]
fn predicates_read_the_primal_only() {
    let finite = seed(1.0);
    assert!(finite.is_finite().all());
    assert!(!finite.is_nan().any());

    let nan = J::constant(S::NAN) + seed(0.0);
    assert!(nan.is_nan().all());
}

// =====================================================================================
// Lane-agnosticism: one lane vs many
// =====================================================================================

#[test]
fn lanes_agree_with_the_one_lane_backend() {
    let all = [
        0.5, 1.25, 2.0, 3.75, 4.5, 6.0, 7.25, 8.5, 9.0, 10.5, 11.25, 12.0, 13.5, 14.25, 15.0, 16.5,
    ];
    let seeds: &[f64] = &all;

    // One-lane reference: run the kernel once per seed.
    let reference: Vec<TaylorJet<f64, C>> = seeds
        .iter()
        .map(|&x| root_ratio(J::variable(S::splat(x))).extractv(0))
        .collect();

    // Native-width run: every lane carries an independent jet through the SAME kernel.
    let (lanes, wide) = thermite::dispatch_dyn!(for<B> |seeds: &[f64]| -> (usize, Vec<[f64; C]>) {
        let mut primal = f64xN::ZERO;
        for (i, &x) in seeds.iter().enumerate().take(f64xN::lanes()) {
            primal = primal.insertv(i, x);
        }

        let out = root_ratio(TaylorJet::<f64xN, C>::variable(primal));

        let mut rows = Vec::new();
        for i in 0..f64xN::lanes() {
            let lane = out.extractv(i);
            let mut row = [0.0; C];
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = lane.coefficient(k);
            }
            rows.push(row);
        }
        (f64xN::lanes(), rows)
    });

    assert_eq!(wide.len(), lanes);
    for (i, row) in wide.iter().enumerate() {
        for (k, &got) in row.iter().enumerate() {
            close(got, reference[i].coefficient(k), 1e-12);
        }
    }
}

// =====================================================================================
// Memory and lane movement stay componentwise
// =====================================================================================

#[test]
fn load_store_round_trips() {
    let original = cubic(seed(1.75));
    let element = original.extractv(0);

    let mut buf = [TaylorJet::<f64, C>::ZERO; 8];
    for slot in buf.iter_mut().take(<J as GenericVector>::LANES) {
        *slot = element;
    }

    let loaded = unsafe { J::load_unaligned(buf.as_ptr()) };
    for k in 0..C {
        assert_eq!(loaded.extractv(0).coefficient(k), element.coefficient(k));
    }

    let mut out = [TaylorJet::<f64, C>::ZERO; 8];
    unsafe { loaded.store_unaligned(out.as_mut_ptr()) };
    for k in 0..C {
        assert_eq!(out[0].coefficient(k), element.coefficient(k));
    }
}

/// The non-temporal store interleaves in registers, and it must lay memory out exactly
/// like `store`.
#[test]
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
fn store_streaming_matches_store() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    type W = thermite::backend::x86_v2::f64x2;
    #[cfg(target_arch = "aarch64")]
    type W = thermite::backend::neon::f64x2;
    type JW = TaylorJet<W, C>;

    let jw = cubic(JW::variable(W::new([1.5, -2.25])));

    #[repr(align(64))]
    struct Aligned([TaylorJet<f64, C>; 4]);
    let mut plain = Aligned([TaylorJet::<f64, C>::ZERO; 4]);
    let mut streamed = Aligned([TaylorJet::<f64, C>::ZERO; 4]);
    unsafe {
        jw.store(plain.0.as_mut_ptr());
        jw.store_streaming(streamed.0.as_mut_ptr());
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

    for i in 0..JW::LANES {
        for k in 0..C {
            assert_eq!(streamed.0[i].coefficient(k), plain.0[i].coefficient(k), "lane {i} coefficient {k}");
            assert_eq!(plain.0[i].coefficient(k), jw.extractv(i).coefficient(k));
        }
    }
}

#[test]
fn sum_elements_is_linear_across_lanes() {
    let (n, total, lane0) = thermite::dispatch_dyn!(for<B> || -> (f64, [f64; C], [f64; C]) {
        let y = cubic(TaylorJet::<f64xN, C>::variable(f64xN::splat(2.0)));

        let summed = y.sum_elements();
        let first = y.extractv(0);

        let mut a = [0.0; C];
        let mut b = [0.0; C];
        for k in 0..C {
            a[k] = summed.coefficient(k);
            b[k] = first.coefficient(k);
        }
        (f64xN::lanes() as f64, a, b)
    });

    for k in 0..C {
        close(total[k], n * lane0[k], 1e-12);
    }
}

#[test]
fn splat_of_a_jet_element_preserves_every_coefficient() {
    let element = cubic(seed(1.5)).extractv(0);
    let splatted = <J as GenericVector>::splat(element);

    for k in 0..C {
        assert_eq!(splatted.extractv(0).coefficient(k), element.coefficient(k));
    }
}

#[test]
fn constants_are_constant_jets() {
    for c in [
        <J as NumericVector>::ONE,
        <J as NumericVector>::TWO,
        <J as FloatVector>::HALF,
        <J as thermite::math::FloatConsts>::PI,
    ] {
        for k in 1..C {
            assert_eq!(c.extractv(0).coefficient(k), 0.0);
        }
    }

    assert_eq!(<J as NumericVector>::ONE.value().extract::<0>(), 1.0);
    assert_eq!(<J as FloatVector>::HALF.value().extract::<0>(), 0.5);
}

// =====================================================================================
// PrimalProjection: the prerequisite for Thermite's policy math library
// =====================================================================================

#[test]
fn primal_projection_lifts_to_a_constant_jet() {
    use thermite::math::PrimalProjection;

    let p = S::splat(3.5);
    let j = <J as PrimalProjection>::from_primal(p);

    // A lifted constant carries the value in the primal...
    assert_eq!(j.value().extract::<0>(), 3.5);
    // ...and has identically zero higher coefficients. That is exactly what
    // makes a jet a "wide" composite, and it is why `mul_add_primal` can skip
    // C-1 lifted-zero adds per Horner step.
    for k in 1..C {
        assert_eq!(j.coefficient(k).extract::<0>(), 0.0, "coefficient {k}");
    }

    // Projecting back drops the augmentation and recovers the value.
    assert_eq!(<J as PrimalProjection>::to_primal(j).extract::<0>(), 3.5);

    // A seeded variable projects to its primal, discarding the derivative.
    let v = seed(2.25);
    assert_eq!(<J as PrimalProjection>::to_primal(v).extract::<0>(), 2.25);
}

// =====================================================================================
// FMA: the addend folds into the convolution, and the primal is a genuine FMA
// =====================================================================================

#[test]
fn mul_add_primal_is_a_single_fused_fma() {
    use thermite::vector::ops::MulAddExt;

    // 0.1 * 0.1 is not exactly representable in binary64. Evaluating
    // `fma(x, x, -round(x*x))` recovers the rounding residual and is NONZERO,
    // while an unfused `(x*x) - round(x*x)` is exactly zero. So this value
    // distinguishes a fused primal from a composed one.
    let x = 0.1_f64;
    let p = x * x; // the rounded product

    let jx = J::constant(S::splat(x));
    let jnp = J::constant(S::splat(-p));

    let fused = jx.mul_add(jx, jnp).value().extract::<0>();
    assert_ne!(fused, 0.0, "jet primal must be a single fused multiply-add");

    // ...and it must match a true scalar FMA bit for bit.
    assert_eq!(fused, x.mul_add(x, -p));
}

#[test]
fn has_native_fma_forwards_the_inner_flag() {
    use thermite::vector::ops::MulAddExt;
    assert_eq!(
        <J as MulAddExt<J, J>>::HAS_NATIVE_FMA,
        <S as MulAddExt<S, S>>::HAS_NATIVE_FMA,
    );
}

#[test]
fn fma_variants_agree_with_their_composed_forms() {
    use thermite::vector::ops::MulAddExt;

    let a = cubic(seed(1.3));
    let b = lorentzian(seed(0.7));
    let c = root(seed(2.1));

    // Every variant must equal its composed definition to within rounding. The
    // fused form is the more accurate of the two, so a loose tolerance is right.
    let cases: [(J, J); 4] = [
        (a.mul_add(b, c), a * b + c),
        (a.mul_sub(b, c), a * b - c),
        (a.nmul_add(b, c), c - a * b),
        (a.nmul_sub(b, c), -(a * b) - c),
    ];
    for (n, (fused, composed)) in cases.iter().enumerate() {
        for k in 0..C {
            close(
                fused.coefficient(k).extract::<0>(),
                composed.coefficient(k).extract::<0>(),
                1e-12,
            );
            let _ = n;
        }
    }
}

#[test]
fn fma_carries_derivatives_not_just_the_value() {
    use thermite::vector::ops::MulAddExt;

    // d/dx [x^2 * x^3 + x] = 5x^4 + 1. At x = 2 that is 81.
    let x = seed(2.0);
    let f = (x * x).mul_add(x * x * x, x);
    assert_eq!(deriv(f, 0), 32.0 + 2.0);
    assert_eq!(deriv(f, 1), 5.0 * 16.0 + 1.0);
    assert_eq!(deriv(f, 2), 20.0 * 8.0); // 20x^3
}

#[test]
fn mul_add_primal_matches_its_lifted_definition() {
    use thermite::math::PrimalProjection;
    use thermite::math::policy::DefaultPolicy;
    use thermite::math::specialized::SpecializedCoreMath;
    use thermite::vector::ops::MulAddExt;

    // The trait defines these as `self * m (+/-) lift(a)`. The overrides keep
    // the convolution uniform for SLP and redo only the primal, so they must
    // still agree with that definition coefficient for coefficient.
    let a = cubic(seed(1.3));
    let m = lorentzian(seed(0.7));
    let p = S::splat(2.5);
    let lifted = <J as PrimalProjection>::from_primal(p);

    let got = a.mul_add_primal::<DefaultPolicy>(m, p);
    let want = a.mul_adde(m, lifted);
    for k in 0..C {
        close(
            got.coefficient(k).extract::<0>(),
            want.coefficient(k).extract::<0>(),
            1e-13,
        );
    }

    let ngot = a.nmul_add_primal::<DefaultPolicy>(m, p);
    let nwant = a.nmul_adde(m, lifted);
    for k in 0..C {
        close(
            ngot.coefficient(k).extract::<0>(),
            nwant.coefficient(k).extract::<0>(),
            1e-13,
        );
    }

    // Whether the primal is genuinely fused follows the INNER type's FMA
    // support, because the trait defines this in terms of the estimating
    // `mul_adde`, which is licensed to split into a multiply and an add when
    // `HAS_NATIVE_FMA` is not `True`. Where the inner vector really fuses, the jet's
    // primal must too: 0.1*0.1 is inexact, so a fused evaluation leaves a
    // nonzero residual where an unfused one gives exactly zero.
    if matches!(<S as MulAddExt<S, S>>::HAS_NATIVE_FMA, thermite::tribool::True) {
        let x = 0.1_f64;
        let sq = x * x;
        let jx = J::constant(S::splat(x));
        let fused = jx
            .mul_add_primal::<DefaultPolicy>(jx, S::splat(-sq))
            .value()
            .extract::<0>();
        assert_ne!(fused, 0.0, "mul_add_primal primal must stay fused");
        assert_eq!(fused, x.mul_add(x, -sq));
    }
}

/// `BlockVector` on `TaylorJet<V, C>` and `DiagonalJet<V, K, N>`: every op
/// checked lane by lane against slices of the component inputs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod blocks {
    use thermite::prelude::*;
    use thermite::swizzle_in_blocks;
    use thermite_jet::{DiagonalJet, JetFloatVector, TaylorJet};

    /// Component split and rebuild, so one checker serves every composite.
    trait Parts<V>: Sized {
        fn parts(self) -> Vec<V>;
        fn build(p: &[V]) -> Self;
    }

    impl<V: JetFloatVector, const C: usize> Parts<V> for TaylorJet<V, C> {
        fn parts(self) -> Vec<V> {
            self.c.to_vec()
        }

        fn build(p: &[V]) -> Self {
            TaylorJet { c: core::array::from_fn(|k| p[k]) }
        }
    }

    impl<V: JetFloatVector, const K: usize, const N: usize> Parts<V> for DiagonalJet<V, K, N> {
        fn parts(self) -> Vec<V> {
            let mut out = vec![self.value];
            out.extend(self.deriv.iter().flatten());
            out
        }

        fn build(p: &[V]) -> Self {
            DiagonalJet {
                value: p[0],
                deriv: core::array::from_fn(|k| core::array::from_fn(|i| p[1 + k * N + i])),
            }
        }
    }

    fn lanes<V: GenericVector>(v: V) -> Vec<V::Element> {
        (0..V::LANES).map(|i| v.extractv(i)).collect()
    }

    fn float_block<T: FloatBlockVector>() {}

    macro_rules! block_suite {
        ($name:ident, $V:ty, $E:ty, $T:ty, perm: $perm:tt, shuf: $shuf:tt) => {
            #[test]
            fn $name() {
                type V = $V;
                type T = $T;
                type B = <T as BlockVector>::Block;
                type VB = <V as BlockVector>::Block;

                float_block::<T>();

                let n = V::LANES;
                let bl = V::BLOCK_LANES;
                let nb = V::BLOCKS;
                assert_eq!((T::BLOCKS, T::BLOCK_LANES), (nb, bl));

                let ramp = |off: $E, step: $E, len: usize| -> Vec<$E> { (0..len).map(|i| off + step * i as $E).collect() };
                let np = <T as Parts<V>>::parts(T::EMPTY).len();

                // Distinct lanes in every component of z, w and the block b.
                let zin: Vec<Vec<$E>> = (0..np).map(|c| ramp(1.0 + 64.0 * c as $E, 1.0, n)).collect();
                let win: Vec<Vec<$E>> = (0..np).map(|c| ramp(-500.0 + 64.0 * c as $E, -1.0, n)).collect();
                let bin: Vec<Vec<$E>> = (0..np).map(|c| ramp(1000.0 + 64.0 * c as $E, 0.5, bl)).collect();

                let z = T::build(&zin.iter().map(|l| V::from_slice(l)).collect::<Vec<_>>());
                let w = T::build(&win.iter().map(|l| V::from_slice(l)).collect::<Vec<_>>());
                let b = B::build(&bin.iter().map(|l| VB::from_slice(l)).collect::<Vec<_>>());

                let check = |what: &str, got: T, want: &dyn Fn(usize, usize) -> $E| {
                    for (c, p) in got.parts().into_iter().enumerate() {
                        let want: Vec<$E> = (0..n).map(|i| want(c, i)).collect();
                        assert_eq!(lanes(p), want, "{} component {c}", what);
                    }
                };

                // Mask oracle: lane i set iff `bits[i]`.
                fn mask_of(bits: &[bool]) -> <V as GenericVector>::Mask {
                    let ones: Vec<$E> = bits.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
                    V::from_slice(&ones).cmp_eq(V::splat(1.0))
                }

                // Mask threshold for z's first component and b's first component.
                const ZT: $E = 4.5;
                const BT: $E = 1001.25;

                fn at_k<const K: usize>(z: T, b: B, zin: &[Vec<$E>], bin: &[Vec<$E>]) {
                    if K >= <T as BlockVector>::BLOCKS {
                        return;
                    }

                    let (n, bl) = (V::LANES, V::BLOCK_LANES);
                    let window = K * bl..(K + 1) * bl;

                    let got = z.extract_block::<K>().parts();
                    for (c, p) in got.into_iter().enumerate() {
                        assert_eq!(lanes(p), &zin[c][window.clone()], "extract_block::<{K}> component {c}");
                    }

                    let got = z.insert_block::<K>(b).parts();
                    for (c, p) in got.into_iter().enumerate() {
                        let mut want = zin[c].clone();
                        want[window.clone()].copy_from_slice(&bin[c]);
                        assert_eq!(lanes(p), want, "insert_block::<{K}> component {c}");
                    }

                    let m = mask_of(&zin[0].iter().map(|&x| x > ZT).collect::<Vec<_>>());
                    let got = T::extract_block_mask::<K>(m);
                    let want = VB::from_slice(&zin[0][window.clone()]).cmp_gt(VB::splat(ZT));
                    assert!((got ^ want).none(), "extract_block_mask::<{K}>");

                    let bm = VB::from_slice(&bin[0]).cmp_lt(VB::splat(BT));
                    let got = T::insert_block_mask::<K>(m, bm);
                    let mut want: Vec<bool> = zin[0].iter().map(|&x| x > ZT).collect();
                    for (j, &x) in bin[0].iter().enumerate() {
                        want[K * bl + j] = x < BT;
                    }
                    assert!((got ^ mask_of(&want)).none(), "insert_block_mask::<{K}>");
                    assert_eq!(want.len(), n);
                }

                at_k::<0>(z, b, &zin, &bin);
                at_k::<1>(z, b, &zin, &bin);
                at_k::<2>(z, b, &zin, &bin);
                at_k::<3>(z, b, &zin, &bin);
                at_k::<4>(z, b, &zin, &bin);
                at_k::<5>(z, b, &zin, &bin);
                at_k::<6>(z, b, &zin, &bin);
                at_k::<7>(z, b, &zin, &bin);

                let bm = VB::from_slice(&bin[0]).cmp_lt(VB::splat(BT));
                let want: Vec<bool> = (0..n).map(|i| bin[0][i % bl] < BT).collect();
                assert!((T::broadcast_block_mask(bm) ^ mask_of(&want)).none(), "broadcast_block_mask");

                check("broadcast_block", T::broadcast_block(b), &|c, i| bin[c][i % bl]);

                let split = z.to_blocks();
                assert_eq!(split.len(), nb);
                for k in 0..nb {
                    for (c, p) in split[k].parts().into_iter().enumerate() {
                        assert_eq!(lanes(p), &zin[c][k * bl..(k + 1) * bl], "to_blocks[{k}] component {c}");
                    }
                }
                check("from_blocks", T::from_blocks(split), &|c, i| zin[c][i]);

                let perm: Vec<usize> = $perm.to_vec();
                check("permute_in_blocks", swizzle_in_blocks!(z, $perm), &|c, i| {
                    zin[c][i - i % bl + perm[i % bl]]
                });

                let shuf: Vec<usize> = $shuf.to_vec();
                check("shuffle_in_blocks", swizzle_in_blocks!(z, w, $shuf), &|c, i| {
                    let (base, j) = (i - i % bl, shuf[i % bl]);
                    if j < bl { zin[c][base + j] } else { win[c][base + j - bl] }
                });

                check("interleave_lower_in_blocks", z.interleave_lower_in_blocks(w), &|c, i| {
                    let (base, j) = (i - i % bl, i % bl);
                    if j % 2 == 0 { zin[c][base + j / 2] } else { win[c][base + j / 2] }
                });

                check("interleave_upper_in_blocks", z.interleave_upper_in_blocks(w), &|c, i| {
                    let (base, j) = (i - i % bl, i % bl);
                    if j % 2 == 0 { zin[c][base + bl / 2 + j / 2] } else { win[c][base + bl / 2 + j / 2] }
                });

                check("select_blocks", z.select_blocks::<0b0101>(w), &|c, i| {
                    if (0b0101 >> (i / bl)) & 1 != 0 { win[c][i] } else { zin[c][i] }
                });
            }
        };
    }

    block_suite!(taylor_f32x16_v2_c3, thermite::backend::x86_v2::f32x16, f32, TaylorJet<V, 3>, perm: [3, 0, 2, 1], shuf: [0, 5, 7, 2]);
    block_suite!(taylor_f64x4_v2_c2, thermite::backend::x86_v2::f64x4, f64, TaylorJet<V, 2>, perm: [1, 0], shuf: [3, 0]);
    block_suite!(taylor_f32x8_v1_c4, thermite::backend::x86_v1::f32x8, f32, TaylorJet<V, 4>, perm: [2, 2, 0, 1], shuf: [4, 1, 6, 3]);
    block_suite!(diagonal_f32x16_v2_k2_n2, thermite::backend::x86_v2::f32x16, f32, DiagonalJet<V, 2, 2>, perm: [3, 0, 2, 1], shuf: [0, 5, 7, 2]);
    block_suite!(diagonal_f64x4_v2_k1_n3, thermite::backend::x86_v2::f64x4, f64, DiagonalJet<V, 1, 3>, perm: [1, 0], shuf: [3, 0]);
    block_suite!(diagonal_f32x8_v1_k3_n1, thermite::backend::x86_v1::f32x8, f32, DiagonalJet<V, 3, 1>, perm: [2, 2, 0, 1], shuf: [4, 1, 6, 3]);
}

/// `is_finite`, `is_infinite` and `is_nan` partition, by `c[0]` unless any coefficient is NaN.
#[test]
fn classification_partitions() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for (c0, ck, want) in [
        (1.0, inf, (true, false, false)),
        (1.0, nan, (false, false, true)),
        (inf, nan, (false, false, true)),
        (inf, 1.0, (false, true, false)),
        (1.0, 1.0, (true, false, false)),
    ] {
        let mut c = [S::ZERO; C];
        (c[0], c[C - 1]) = (S::splat(c0), S::splat(ck));
        let j = J::from_coeffs(c);
        let got = (j.is_finite().all(), j.is_infinite().all(), j.is_nan().all());
        assert_eq!(got, want, "c0 {c0}, c{} {ck}", C - 1);
    }
}

// =====================================================================================
// IntoVector: uniform and varying storage lift to constant jets.
// =====================================================================================

#[test]
fn into_vector_lifts_to_constant_jets() {
    let a: J = 0.75f64.into_vector();
    let b: J = S::splat(-1.5).into_vector();
    assert_eq!(a.c[0].extract::<0>(), 0.75);
    assert_eq!(b.c[0].extract::<0>(), -1.5);
    for k in 1..C {
        assert_eq!((a.c[k].extract::<0>(), b.c[k].extract::<0>()), (0.0, 0.0), "coefficient {k}");
    }
    // A jet of a jet lifts the same way.
    let nested: TaylorJet<J, 3> = 2.0f64.into_vector();
    assert_eq!(nested.c[0].c[0].extract::<0>(), 2.0);
    assert_eq!(nested.c[1].c[0].extract::<0>(), 0.0);
}
