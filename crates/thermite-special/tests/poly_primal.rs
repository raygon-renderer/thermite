//! `poly`/`poly_rev` across coefficient sources and composite types.
//!
//! Element coefficients carry the constant in `Self`, storing and then adding the
//! augmented fields of a constant (which are zero). [`Primal`] coefficients carry it in
//! `Self::Primal` and add only to the value part. Each pair evaluates the same polynomial,
//! so any disagreement means a composite's `mul_add_primal` override is wrong.
//!
//! [`PerLane`] coefficients are checked here too: per-lane coefficients on real
//! registers, and `Dual` coefficients.

use thermite::generic_array::GenericArray;
use thermite::generic_array::sequence::GenericSequence;
use thermite::generic_array::typenum::U6;
use thermite::math::{CoreMath, CoreMathWithPolicy, PerLane, Primal};
use thermite::prelude::*;
use thermite_compensated::Compensated;
use thermite_complex::Complex;
use thermite_dual::Dual;

type V = Vector<f64>;

const COEFFS: [f64; 6] = [1.5, -0.25, 3.0, 0.75, -1.125, 2.0];

fn splat_primal<T: CoreMathWithPolicy>(c: [f64; 6]) -> GenericArray<T::Primal, U6>
where
    T::Primal: GenericVector<Element = f64>,
{
    GenericArray::generate(|i| T::Primal::splat(c[i]))
}

#[test]
fn primal_matches_elements_on_real_vectors() {
    for x in [-2.0f64, -0.5, 0.0, 0.25, 1.0, 3.5] {
        let a = V::splat(x).poly(&COEFFS).extract::<0>();
        let b = V::splat(x).poly(Primal(&splat_primal::<V>(COEFFS))).extract::<0>();
        assert_eq!(a, b, "real poly at {x}: elements {a}, primal {b}");

        let a = V::splat(x).poly_rev(&COEFFS).extract::<0>();
        let b = V::splat(x).poly_rev(Primal(&splat_primal::<V>(COEFFS))).extract::<0>();
        assert_eq!(a, b, "real poly_rev at {x}: poly_rev {a}, poly_rev_n_primal {b}");
    }
}

#[test]
fn primal_matches_elements_on_dual() {
    type D = Dual<V, 2>;

    for x in [-2.0f64, -0.5, 0.25, 1.0, 3.5] {
        // Seeded as a variable so the derivative is exercised, not just the value.
        let d = D::variable(V::splat(x), 0);

        let promoted:[Dual<f64, 2>; 6] = core::array::from_fn(|i| Dual::constant(COEFFS[i]));
        let a = d.poly(&promoted);
        let b = d.poly(Primal(&splat_primal::<D>(COEFFS)));

        assert_eq!(a.value().extract::<0>(), b.value().extract::<0>(), "dual value at {x}");
        for j in 0..2 {
            assert_eq!(
                a.gradient()[j].extract::<0>(),
                b.gradient()[j].extract::<0>(),
                "dual d/d{j} at {x}"
            );
        }

        let a = d.poly_rev(&promoted);
        let b = d.poly_rev(Primal(&splat_primal::<D>(COEFFS)));

        assert_eq!(
            a.value().extract::<0>(),
            b.value().extract::<0>(),
            "dual rev value at {x}"
        );
        for j in 0..2 {
            assert_eq!(
                a.gradient()[j].extract::<0>(),
                b.gradient()[j].extract::<0>(),
                "dual rev d/d{j} at {x}"
            );
        }
    }
}

#[test]
fn primal_matches_elements_on_complex() {
    type C = Complex<V>;

    for (re, im) in [(0.5f64, 0.25f64), (-1.5, 2.0), (0.0, -0.75), (3.0, 0.0)] {
        let z = C::new(V::splat(re), V::splat(im));

        let promoted:[Complex<f64>; 6] = core::array::from_fn(|i| Complex::new(COEFFS[i], 0.0));
        let a = z.poly(&promoted);
        let b = z.poly(Primal(&splat_primal::<C>(COEFFS)));

        assert_eq!(a.re.extract::<0>(), b.re.extract::<0>(), "complex re at ({re},{im})");
        assert_eq!(a.im.extract::<0>(), b.im.extract::<0>(), "complex im at ({re},{im})");

        let a = z.poly_rev(&promoted);
        let b = z.poly_rev(Primal(&splat_primal::<C>(COEFFS)));

        assert_eq!(
            a.re.extract::<0>(),
            b.re.extract::<0>(),
            "complex rev re at ({re},{im})"
        );
        assert_eq!(
            a.im.extract::<0>(),
            b.im.extract::<0>(),
            "complex rev im at ({re},{im})"
        );
    }
}

#[test]
fn primal_matches_elements_on_compensated() {
    // `Compensated` is its own primal (the low word of a double-double constant is
    // precision, not augmentation), so its primal coefficients are themselves
    // `Compensated`, and `Primal` coefficients must reduce to element ones exactly.
    type C = Compensated<V>;

    for x in [-2.0f64, 0.25, 1.0, 3.5] {
        let c = C::new(V::splat(x));

        let promoted:[Compensated<f64>; 6] = core::array::from_fn(|i| Compensated::new(COEFFS[i]));
        let splatted: GenericArray<C, U6> = GenericArray::generate(|i| C::new(V::splat(COEFFS[i])));

        let a = c.poly(&promoted).value().extract::<0>();
        let b = c.poly(Primal(&splatted)).value().extract::<0>();

        assert_eq!(a, b, "compensated poly at {x}: elements {a}, primal {b}");

        let a = c.poly_rev(&promoted).value().extract::<0>();
        let b = c.poly_rev(Primal(&splatted)).value().extract::<0>();

        assert_eq!(a, b, "compensated poly_rev at {x}: elements {a}, primal {b}");
    }
}

/// Real vectors must agree across sources under _every_ policy, not just the default.
///
/// The lowerings diverge on policy: `unroll_loops` with less-than-`Best` precision takes
/// the Estrin/ILP path, anything else takes Horner. Real vectors route every source,
/// `Primal` included, through that split rather than the primal-Horner default, so both
/// arms need checking. The typenum `Primal` table takes `poly_f`, the element array
/// `poly_f_n`.
#[test]
fn primal_matches_elements_under_each_policy() {
    use thermite::math::policy::policies::{Performance, Precision, Reference, UltraPerformance};

    macro_rules! check {
        ($($policy:ty),*) => {$(
            for x in [-2.0f64, -0.5, 0.0, 0.25, 1.0, 3.5] {
                let v = V::splat(x);
                let a = v.poly_p::<$policy, _>(&COEFFS).extract::<0>();
                let b = v.poly_p::<$policy, _>(Primal(&splat_primal::<V>(COEFFS))).extract::<0>();
                assert!(
                    (a - b).abs() <= 1e-14 * (1.0 + a.abs()),
                    "{} at {x}: elements {a}, primal {b}",
                    core::any::type_name::<$policy>()
                );

                let a = v.poly_rev_p::<$policy, _>(&COEFFS).extract::<0>();
                let b = v.poly_rev_p::<$policy, _>(Primal(&splat_primal::<V>(COEFFS))).extract::<0>();
                assert!(
                    (a - b).abs() <= 1e-14 * (1.0 + a.abs()),
                    "{} rev at {x}: elements {a}, primal {b}",
                    core::any::type_name::<$policy>()
                );
            }
        )*};
    }

    check!(UltraPerformance, Performance, Precision, Reference);
}

/// [`PerLane`] coefficients, array and slice, on a packet whose lanes each carry their own
/// polynomial, against the element forms run on the same register one lane at a time.
///
/// Both spellings go through the same lowering on the same lane values, so agreement is
/// bit-exact. The three policies take the three arms: Estrin (`Performance`, on an ISA
/// with ILP), Horner (`Precision`), and compensated Horner.
macro_rules! per_lane_check {
    ($w:ty, $e:ty, $policy:ty) => {{
        const N: usize = 6;

        let lanes = <$w as GenericVector>::LANES;
        let coef = |k: usize, l: usize| (COEFFS[k] + 0.375 * l as f64 - 0.0625 * (k * l) as f64) as $e;
        let point = |l: usize| (-1.75 + 0.5 * l as f64) as $e;

        let mut x = <$w>::ZERO;
        let mut c = [<$w>::ZERO; N];
        for l in 0..lanes {
            x = x.insertv(l, point(l));
            for k in 0..N {
                c[k] = c[k].insertv(l, coef(k, l));
            }
        }

        let nv = x.poly_p::<$policy, _>(PerLane(&c));
        let rev_nv = x.poly_rev_p::<$policy, _>(PerLane(&c));
        let v = x.poly_p::<$policy, _>(PerLane(&c[..]));
        let rev_v = x.poly_rev_p::<$policy, _>(PerLane(&c[..]));

        for l in 0..lanes {
            let lane: [$e; N] = core::array::from_fn(|k| coef(k, l));
            let xl = <$w>::splat(point(l));

            let cases = [
                ("PerLane array", nv, xl.poly_p::<$policy, _>(&lane)),
                ("PerLane array rev", rev_nv, xl.poly_rev_p::<$policy, _>(&lane)),
                ("PerLane slice", v, xl.poly_p::<$policy, _>(&lane[..])),
                ("PerLane slice rev", rev_v, xl.poly_rev_p::<$policy, _>(&lane[..])),
            ];
            for (name, got, want) in cases {
                let (got, want) = (got.extractv(l), want.extractv(l));
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{name} {} {} lane {l}: {got:e} vs element form {want:e}",
                    stringify!($w),
                    core::any::type_name::<$policy>()
                );
            }
        }

        let none: [$w; 0] = [];
        assert_eq!(x.poly_p::<$policy, _>(PerLane(&none[..])).extractv(0), 0.0);
        assert_eq!(x.poly_rev_p::<$policy, _>(PerLane(&none[..])).extractv(0), 0.0);
    }};
}

#[thermite::dispatch(S)]
fn per_lane_coefficients<S: thermite::simd::Simd>() {
    use thermite::math::policy::policies::{Performance, Precision, UseCompensation};

    macro_rules! each_policy {
        ($w:ty, $e:ty) => {
            per_lane_check!($w, $e, Performance);
            per_lane_check!($w, $e, Precision);
            per_lane_check!($w, $e, UseCompensation<Performance, true>);
        };
    }

    each_policy!(Vector<<S as thermite::simd::Simd>::f64x4>, f64);
    each_policy!(Vector<<S as thermite::simd::Simd>::f32x8>, f32);
}

#[test]
fn per_lane_coefficients_scalar() {
    per_lane_coefficients::<thermite::backend::scalar::Scalar>();
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn per_lane_coefficients_x86() {
    per_lane_coefficients::<thermite::backend::x86_v1::X86V1>();
    per_lane_coefficients::<thermite::backend::x86_v2::X86V2>();
    per_lane_coefficients::<thermite::backend::x86_v3::X86V3>();
}

#[cfg(target_arch = "aarch64")]
#[test]
fn per_lane_coefficients_neon() {
    per_lane_coefficients::<thermite::backend::neon::Neon>();
}

/// `Self` coefficients on a composite are full composites: a `Dual` coefficient carries
/// its own derivative through the polynomial.
///
/// With `c_2` seeded as a variable, `dp/dc_2 = x^2`, exact at these points. The value and
/// `dp/dx` must match the element form bit for bit, since the coefficient's derivative
/// lives in a component they never read. `poly_rev` over the reversed slice walks the
/// same Horner order, so it must agree exactly too.
#[test]
fn per_lane_dual_coefficients_differentiate() {
    type D = Dual<V, 2>;

    for x in [-2.0f64, -0.5, 0.5, 1.5] {
        let d = D::variable(V::splat(x), 0);

        let c: [D; 6] = core::array::from_fn(|k| {
            if k == 2 {
                D::variable(V::splat(COEFFS[k]), 1)
            } else {
                D::constant(V::splat(COEFFS[k]))
            }
        });
        let promoted:[Dual<f64, 2>; 6] = core::array::from_fn(|i| Dual::constant(COEFFS[i]));

        let p = d.poly(PerLane(&c));
        let q = d.poly(&promoted);

        assert_eq!(p.value().extract::<0>(), q.value().extract::<0>(), "value at {x}");
        assert_eq!(
            p.gradient()[0].extract::<0>(),
            q.gradient()[0].extract::<0>(),
            "d/dx at {x}"
        );
        assert_eq!(p.gradient()[1].extract::<0>(), x * x, "d/dc_2 at {x}");

        let mut rev = c;
        rev.reverse();
        let r = d.poly_rev(PerLane(&rev[..]));

        assert_eq!(r.value().extract::<0>(), p.value().extract::<0>(), "rev value at {x}");
        for j in 0..2 {
            assert_eq!(
                r.gradient()[j].extract::<0>(),
                p.gradient()[j].extract::<0>(),
                "rev d/d{j} at {x}"
            );
        }
    }
}
