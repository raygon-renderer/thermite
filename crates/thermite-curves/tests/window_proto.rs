//! Scratch: feel out the `Window<S>` + `Profile<V, S>` design. Archive when it settles.

use thermite::backend::scalar::Scalar;
use thermite::math::policy::DefaultPolicy;
use thermite::prelude::*;
use thermite_dual::Dual;
use thermite_curves::window::{Hann, Kaiser, Product, Profile, Sampling, Span, Welch, Window};

type V = Vector<f64>;
type D1 = Dual<V, 1>;

#[test]
fn scalar_params_any_eval_type() {
    let hann = Hann::new(Span::<f64>::discrete(8, Sampling::Periodic));
    let w: V = hann.eval::<DefaultPolicy, _>(V::splat(2.0));
    // sin^2(pi n / N) at n = 2, N = 8.
    assert!((w.extract::<0>() - 0.5).abs() < 1e-15);

    // Same window value, now on Dual: d/dn of sin^2(pi n/8) = (pi/8) sin(pi n/4).
    let wd: D1 = hann.eval::<DefaultPolicy, _>(D1::variable(V::splat(2.0), 0));
    assert_eq!(wd.re.extract::<0>(), w.extract::<0>());
    let want = core::f64::consts::PI / 8.0;
    assert!((wd.dual[0].extract::<0>() - want).abs() < 1e-14, "{:?}", wd.dual[0]);
}

#[test]
fn kaiser_scalar_matches_vector() {
    let span = Span::<f64>::discrete(33, Sampling::Symmetric);
    let ks = Kaiser::<f64>::new::<Scalar>(span, 8.6);
    let kv = Kaiser::<V>::new_v(span, 8.6);
    for n in 0..33 {
        let t = V::splat(n as f64);
        let a: V = ks.eval::<DefaultPolicy, _>(t);
        let b: V = kv.eval::<DefaultPolicy, _>(t);
        assert_eq!(a.extract::<0>().to_bits(), b.extract::<0>().to_bits(), "n = {n}");
    }
}

/// Constants formed in the ISA's 1-lane register match those formed at full width, bit for bit.
#[cfg(target_arch = "x86_64")]
#[test]
fn kaiser_x1_matches_full_width() {
    use thermite::backend::x86_v3::X86V3;
    use thermite::simd::f64x4;
    type W = f64x4<X86V3>;

    let span = Span::<f64>::discrete(33, Sampling::Symmetric);
    for beta in [0.5, 3.0, 8.6, 14.0, 40.0] {
        let ks = Kaiser::<f64>::new::<X86V3>(span, beta);
        let kv = Kaiser::<W>::new_v(span, beta);
        let ts = W::from_slice(&[0.0, 5.0, 16.0, 31.0]);
        let a: W = ks.eval::<DefaultPolicy, _>(ts);
        let b: W = kv.eval::<DefaultPolicy, _>(ts);
        let bits = |v: W| v.into_array().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a), bits(b), "beta = {beta}");
    }
}

/// Scalar windows with scalar ends integrate with the nodes spread across the lanes. The same
/// integral by the lane path (vector ends) agrees to rounding, for every rule variant.
#[test]
fn spread_integral_matches_lanes() {
    use thermite::math::policy::policies::Precision;
    use thermite_curves::window::*;
    type W4 = thermite::simd::f64x4<Scalar>;

    #[thermite::dispatch(W4, outline)]
    fn check<S: IntoVector<W4>, W: Profile<W4, S>>(name: &str, w: W) {
        let r = IntoVector::<W4>::into_vector(w.span().half_width()).extract::<0>();
        let mut cells = vec![(-r, r)];
        for i in -8..=8 {
            let c = i as f64 / 8.0 * r;
            cells.push((c - 0.1 * r, c + 0.1 * r));
        }
        let area = Profile::<W4, S>::integral::<Precision, f64, f64>(&w, -r, r).extract::<0>().abs();
        for (a, b) in cells {
            let spread = Profile::<W4, S>::integral::<Precision, f64, f64>(&w, a, b);
            let lanes = Profile::<W4, S>::integral::<Precision, W4, W4>(&w, W4::splat(a), W4::splat(b));
            let (s, l) = (spread.extract::<0>(), lanes.extract::<0>());
            assert!((s - l).abs() <= 4e-16 * area.max(1e-300), "{name} [{a}, {b}]: {s} vs {l}");
            assert_eq!(spread.extract::<3>().to_bits(), s.to_bits(), "{name}: not splatted");
        }
        // Cell averages: scalar centre and width take the spread path too.
        let ca = w.cell_average::<Precision, W4, f64, f64>(0.3 * r, 0.2 * r).extract::<0>();
        let cl = w.cell_average::<Precision, W4, W4, W4>(W4::splat(0.3 * r), W4::splat(0.2 * r));
        assert!((ca - cl.extract::<0>()).abs() <= 4e-16 * area.max(1.0) / 0.2, "{name} cell");
    }

    let s = Span::<f64>::continuous(1.0);
    check("hann", Hann::new(s));
    check("kaiser", Kaiser::new::<Scalar>(s, 8.6));
    check("hft248d", CosineSum::from_table(s, &f64::HFT248D)); // 32-point rule
    check("avci", AvciNacaroglu::new::<Scalar>(s, 3.0)); // sqrt-edge rule
    check("parzen", Parzen::new(s)); // 2-point rule, knot
    check("mitchell", MitchellNetravali::new::<Scalar>(Span::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0));
    check("planck", PlanckTaper::new(s, 0.2)); // geometric knots
    check("tukey", Tukey::new(s, 0.5)); // knot
    check("product", Product::new(Hann::new(s), Kaiser::new::<Scalar>(s, 4.0)));
    check("pedestal", Pedestal::new(Hann::new(s), 0.08)); // exact composition over w's integral
    check("power", Power::new(Hann::new(s), 0.5));

    // Normalized: the scalar constructors run spread, the `_v` ones per lane.
    let n = Normalized::unit_area::<W4>(Kaiser::new::<Scalar>(s, 8.6));
    let a = Profile::<W4, f64>::integral::<Precision, f64, f64>(&n, -1.0, 1.0).extract::<0>();
    assert!((a - 1.0).abs() < 4e-16, "unit_area: {a}");
    let k = Kaiser::new::<Scalar>(Span::<f64>::discrete(33, Sampling::Symmetric), 8.6);
    let n = Normalized::unit_sum::<W4>(k);
    let mut sum = 0.0;
    for i in 0..33 {
        sum += n.eval::<DefaultPolicy, W4>(W4::splat(i as f64)).extract::<0>();
    }
    assert!((sum - 1.0).abs() < 1e-15, "unit_sum: {sum}");
}

/// A composite end through `Uniform` stays per lane, so its derivative survives:
/// `d/db int_a^b w = w(b)`.
#[test]
fn uniform_keeps_dual_derivatives() {
    use thermite::math::policy::policies::Precision;
    use thermite_curves::window::Uniform;

    let w = Hann::new(Span::<f64>::continuous(1.0));
    let (a, b): (D1, D1) = ((-0.5f64).into_vector(), D1::variable(V::splat(0.3), 0));
    let i: D1 = Profile::<D1, f64>::integral::<Precision, _, _>(&w, Uniform(a), Uniform(b));
    let wb = w.eval::<Precision, V>(V::splat(0.3)).extract::<0>();
    let d = i.dual[0].extract::<0>();
    assert!((d - wb).abs() < 1e-15, "{d} vs {wb}");
}

/// A scalar-element `Dual` broadcasts component-wise into a vector `Dual`.
#[test]
fn dual_scalar_converts_componentwise() {
    let d: Dual<f64, 2> = Dual { re: 2.5, dual: [1.0, -3.0] };
    let w: Dual<V, 2> = d.into_vector();
    assert_eq!(w.re.extract::<0>(), 2.5);
    assert_eq!(w.dual[0].extract::<0>(), 1.0);
    assert_eq!(w.dual[1].extract::<0>(), -3.0);
    let same: Dual<V, 2> = w.into_vector();
    assert_eq!(same.dual[1].extract::<0>(), -3.0);
}

#[test]
fn kaiser_dbeta_through_dual_params() {
    // Vector parameters of the evaluation type itself: derivatives flow through construction.
    let span = Span::<f64>::discrete(33, Sampling::Symmetric);
    let beta = 8.6;
    let k = Kaiser::<D1>::new_v(span, D1::variable(V::splat(beta), 0)); // scalar span, Dual beta
    let t: D1 = V::splat(5.0).into_vector();
    let got: D1 = k.eval::<DefaultPolicy, _>(t);

    let f = |b: f64| -> f64 {
        let k = Kaiser::<f64>::new::<Scalar>(Span::discrete(33, Sampling::Symmetric), b);
        k.eval::<DefaultPolicy, V>(V::splat(5.0)).extract::<0>()
    };
    let h = 1e-5;
    let fd = (f(beta + h) - f(beta - h)) / (2.0 * h);
    let d = got.dual[0].extract::<0>();
    assert!((d - fd).abs() < 1e-8 * fd.abs().max(1.0), "{d} vs {fd}");
}

/// Every window and profile adapter with scalar parameters: the `Dual` value equals the plain
/// evaluation bit for bit, and `d/dt` matches a central difference.
#[test]
fn every_window_on_dual() {
    use thermite_curves::window::CosineSumCoeffs;

    #[thermite::dispatch(V, outline)]
    fn check<S: IntoVector<V> + IntoVector<D1>, W: Profile<V, S> + Profile<D1, S>>(name: &str, w: W, t: f64) {
        let plain: V = w.eval::<DefaultPolicy, _>(V::splat(t));
        let dual: D1 = w.eval::<DefaultPolicy, _>(D1::variable(V::splat(t), 0));
        assert_eq!(dual.re.extract::<0>().to_bits(), plain.extract::<0>().to_bits(), "{name}");
        let h = 1e-6;
        let f = |x: f64| w.eval::<DefaultPolicy, V>(V::splat(x)).extract::<0>();
        let fd = (f(t + h) - f(t - h)) / (2.0 * h);
        let d = dual.dual[0].extract::<0>();
        assert!((d - fd).abs() < 1e-6 * fd.abs().max(1.0), "{name}: {d} vs {fd}");
    }

    let s = Span::<f64>::continuous(1.0);
    let t = 0.37;
    use thermite_curves::window::*;
    check("rect", Rectangular::new(s), t);
    check("bartlett", Bartlett::new(s), t);
    check("welch", Welch::new(s), t);
    check("parzen", Parzen::new(s), t);
    check("bohman", Bohman::new(s), t);
    check("cauchy", Cauchy::new(s, 3.0), t);
    check("hann", Hann::new(s), t);
    check("blackman", CosineSum::from_table(s, &f64::BLACKMAN), t);
    check("cosine_rt", CosineSum::new::<Scalar>(s, &[0.42, 0.5, 0.08]), t);
    check("taylor", CosineSum::<f64, 4>::taylor::<Scalar>(s, 30.0), t);
    check("powercos", PowerCosine::new(s, 3.0), t);
    check("barthann", BartlettHann::new(s), t);
    check("tukey", Tukey::new(s, 0.5), t);
    check("vorbis", Vorbis::new(s), t);
    check("lanczos", Lanczos::new(s), t);
    check("gaussian", Gaussian::new(s, 0.4), t);
    check("gengauss", GeneralizedGaussian::new(s, 0.5, 1.5), t);
    check("exponential", Exponential::new(s, 0.3), t);
    check("hannpoisson", HannPoisson::new(s, 2.0), t);
    check("planck", PlanckTaper::new(s, 0.2), 0.9);
    check("acg", ConfinedGaussian::new::<Scalar>(s, 0.1), t);
    check("avci", AvciNacaroglu::new::<Scalar>(s, 3.0), t);
    check("kaiser", Kaiser::new::<Scalar>(s, 8.6), t);
    check("cosh", Cosh::new::<Scalar>(s, 2.0), t);
    check("knab", Knab::new::<Scalar>(s, 2.0), t);
    check("i1cosh", I1Cosh::new::<Scalar>(s, 2.0), t);
    check("mitchell", MitchellNetravali::new::<Scalar>(Span::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0), t);
    check("lanczos3k", LanczosKernel::new(Span::continuous(3.0), 3.0), t);
    check("power", Power::new(Hann::new(s), 0.5), t);
    check("pedestal", Pedestal::new(Hann::new(s), 0.08), t);
    check("powercomp", PowerComplementary::new(Hann::new(s)), t);
    check("taper", Taper::with_fraction(s, 0.5, Hann::new), 0.8);
    check("normalized", Normalized::unit_area::<V>(Hann::new(s)), t);
}

/// Promoted storage runs the same arithmetic as converting the original storage: every leaf window
/// on a jet input, bit for bit in every coefficient.
#[test]
fn promoted_matches_direct() {
    use thermite_curves::window::*;
    use thermite::into_vector::Promote;
    use thermite_curves::TaylorJet;
    type J = TaylorJet<V, 6>;

    #[thermite::dispatch(V, outline)]
    fn check<W: Profile<J, f64> + Promote<V>>(name: &str, w: W)
    where
        W::Promoted<J>: Profile<J, J>,
    {
        let p = w.promote::<J>();
        for t in [0.0, 0.37, -0.81, 0.95, -0.999, 0.99999] {
            let x = J::from_coeffs([V::splat(t), V::ONE, V::ZERO, V::ZERO, V::ZERO, V::ZERO]);
            let (a, b): (J, J) = (w.eval::<DefaultPolicy, _>(x), p.eval::<DefaultPolicy, _>(x));
            for k in 0..6 {
                let (a, b) = (a.c[k].extract::<0>(), b.c[k].extract::<0>());
                assert!(a.to_bits() == b.to_bits(), "{name} t={t} c{k}: {a:e} vs {b:e}");
            }
        }
    }

    let s = Span::<f64>::continuous(1.0);
    check("rect", Rectangular::new(s));
    check("bartlett", Bartlett::new(s));
    check("welch", Welch::new(s));
    check("parzen", Parzen::new(s));
    check("bohman", Bohman::new(s));
    check("cauchy", Cauchy::new(s, 3.0));
    check("hann", Hann::new(s));
    check("blackman", CosineSum::from_table(s, &f64::BLACKMAN));
    check("taylor", CosineSum::<f64, 4>::taylor::<Scalar>(s, 30.0));
    check("powercos", PowerCosine::new(s, 3.0));
    check("barthann", BartlettHann::new(s));
    check("tukey", Tukey::new(s, 0.5));
    check("vorbis", Vorbis::new(s));
    check("lanczos", Lanczos::new(s));
    check("gaussian", Gaussian::new(s, 0.4));
    check("gengauss", GeneralizedGaussian::new(s, 0.5, 1.5));
    check("exponential", Exponential::new(s, 0.3));
    check("hannpoisson", HannPoisson::new(s, 2.0));
    check("planck", PlanckTaper::new(s, 0.2));
    check("acg", ConfinedGaussian::new::<Scalar>(s, 0.1));
    check("avci", AvciNacaroglu::new::<Scalar>(s, 3.0));
    check("cosh", Cosh::new::<Scalar>(s, 2.0));
    check("knab", Knab::new::<Scalar>(s, 2.0));
    check("mitchell", MitchellNetravali::new::<Scalar>(Span::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0));
    check("lanczos3k", LanczosKernel::new(Span::continuous(3.0), 3.0));
}

/// Each window's own bound decides where it evaluates: Hann (and an adapter around it) reaches a
/// Taylor jet, which has no `RealSpecialMath`, so Kaiser on a jet does not compile.
#[test]
fn hann_on_jet() {
    use thermite_curves::TaylorJet;
    use thermite_curves::window::Normalized;
    type W4 = thermite::simd::f64x4<Scalar>;
    type J3 = TaylorJet<V, 3>;

    let s = Span::<f64>::continuous(1.0);
    let t = 0.37;
    let x = J3::from_coeffs([V::splat(t), V::ONE, V::ZERO]);
    // w = cos^2(pi t / 2), w' = -(pi / 2) sin(pi t).
    let want = -core::f64::consts::FRAC_PI_2 * (core::f64::consts::PI * t).sin();
    let j: J3 = Hann::new(s).eval::<DefaultPolicy, _>(x);
    assert!((j.c[1].extract::<0>() - want).abs() < 1e-14, "{:?}", j.c[1]);

    let n = Normalized::unit_area::<W4>(Hann::new(s));
    let jn: J3 = n.eval::<DefaultPolicy, _>(x);
    let scale = n.eval::<DefaultPolicy, _>(V::ZERO).extract::<0>();
    assert!((jn.c[1].extract::<0>() - scale * want).abs() < 1e-14, "{:?}", jn.c[1]);
}

#[test]
fn product_and_radial() {
    let span = Span::<f64>::continuous(2.0);
    let p = Product::new(Hann::new(span), Welch::new(span));
    let x = 0.7;
    let w: V = p.eval::<DefaultPolicy, _>(V::splat(x));
    let want = (core::f64::consts::PI * x / 4.0).cos().powi(2) * (1.0 - (x / 2.0).powi(2));
    assert!((w.extract::<0>() - want).abs() < 1e-15);

    let r: V = p.eval_radial::<DefaultPolicy, _>(V::splat(x * x));
    assert!((r.extract::<0>() - want).abs() < 1e-15);
}

/// Scratch: windows as 1D curves on the `curve_split` traits, with no wrapper type.
mod as_curve {
    use thermite::backend::scalar::Scalar;
    use thermite::math::policy::DefaultPolicy;
    use thermite::prelude::*;
    use thermite_curves::combinators::Sum;
    use thermite_curves::CurveAt;
    use thermite_curves::window::{Hann, Kaiser, Product, Span, Taper, Window};
    use thermite_curves::{Jet, TaylorJet};
    use thermite_dual::Dual;

    type V = Vector<f64>;
    type W4 = thermite::simd::f64x4<Scalar>;
    type D1 = Dual<V, 1>;
    const C: usize = 8;

    fn jet<K: CurveAt<V, 1, f64>>(k: &K, x: f64) -> [f64; C] {
        let j: Jet<V, 1, C> = k.jet::<C>(V::splat(x));
        core::array::from_fn(|i| j.coords[0].c[i].extract::<0>())
    }

    /// Every order: `c_1` against `Dual`, and `d/dx c_{k-1} = k c_k` by central differences
    /// of the jet itself.
    fn check_jet<K: CurveAt<V, 1, f64> + CurveAt<D1, 1, f64>>(name: &str, k: &K, xs: &[f64]) {
        let h = 1e-5;
        for &x in xs {
            let c = jet(k, x);
            let p0 = CurveAt::<V, 1, f64>::eval(k, V::splat(x))[0].extract::<0>();
            assert_eq!(c[0].to_bits(), p0.to_bits(), "{name} c0 at {x}");
            let d = CurveAt::<D1, 1, f64>::eval(k, D1::variable(V::splat(x), 0))[0].dual[0].extract::<0>();
            assert!((c[1] - d).abs() <= 1e-13 * d.abs().max(1.0), "{name} c1 at {x}: {} vs {d}", c[1]);
            let (cp, cm) = (jet(k, x + h), jet(k, x - h));
            for i in 1..C {
                let fd = (cp[i - 1] - cm[i - 1]) / (2.0 * h) / i as f64;
                let scale = c[i].abs().max(cp[i - 1].abs()).max(1.0);
                assert!((c[i] - fd).abs() <= 1e-6 * scale, "{name} c{i} at {x}: {} vs {fd}", c[i]);
            }
        }
    }

    #[test]
    fn hann_and_kaiser_jets() {
        let s = Span::<f64>::continuous(1.0);
        let xs = [0.0, 0.3, -0.7, 0.95, -0.999, 0.99999];
        check_jet("hann", &Hann::new(s), &xs);
        check_jet("kaiser", &Kaiser::new::<Scalar>(s, 8.6), &xs);
        check_jet("kaiser2", &Kaiser::new::<Scalar>(s, 2.0), &xs);
        check_jet("i1cosh", &thermite_curves::window::I1Cosh::new::<Scalar>(s, 2.0), &xs);
        // Hann against its closed form, w = (1 + cos(pi t)) / 2.
        let pi = core::f64::consts::PI;
        let c = jet(&Hann::new(s), 0.3);
        let (sn, cs) = (pi * 0.3).sin_cos();
        let want = [(1.0 + cs) / 2.0, -pi / 2.0 * sn, -pi * pi / 4.0 * cs, pi.powi(3) / 12.0 * sn];
        for i in 0..4 {
            assert!((c[i] - want[i]).abs() <= 1e-14 * want[i].abs().max(1.0), "hann c{i}");
        }
    }

    #[test]
    fn adapter_jets() {
        let s = Span::<f64>::continuous(1.0);
        let xs = [0.0, 0.3, -0.7, 0.95];
        check_jet("product", &Product::new(Hann::new(s), Kaiser::new::<Scalar>(s, 4.0)), &xs);
        use thermite_curves::window::{Normalized, Pedestal, Power, PowerComplementary};
        check_jet("power", &Power::new(Kaiser::new::<Scalar>(s, 4.0), 2.5), &xs);
        check_jet("pedestal", &Pedestal::new(Hann::new(s), 0.08), &xs);
        check_jet("powercomp", &PowerComplementary::new(Hann::new(s)), &xs);
        check_jet("normalized", &Normalized::unit_area::<V>(Kaiser::new::<Scalar>(s, 8.6)), &xs);
        let taper = Taper::with_fraction(s, 0.5, Hann::new);
        check_jet("taper", &taper, &[0.1, 0.6, -0.6, 0.9, -0.95]);
        // Against the taper's own profile evaluated on a jet (Hann reaches jets).
        for x in [0.6, -0.6, 0.9, 0.2] {
            let mut t = TaylorJet::<V, C>::from_coeffs([V::ZERO; C]);
            (t.c[0], t.c[1]) = (V::splat(x), V::ONE);
            let direct: TaylorJet<V, C> = Window::eval::<DefaultPolicy, _>(&taper, t);
            let c = jet(&taper, x);
            for i in 0..C {
                let w = direct.c[i].extract::<0>();
                assert!((c[i] - w).abs() <= 1e-12 * w.abs().max(1.0), "taper c{i} at {x}: {} vs {w}", c[i]);
            }
        }
    }

    /// A unimodal window's graph has total variation `2 (w(c) - w(edge))`: its curve length.
    #[test]
    fn window_curve_length() {
        let s = Span::<f64>::continuous(1.0);
        let len = CurveAt::<W4, 1, f64>::length(&Hann::new(s)).value.extract::<0>();
        assert!((len - 2.0).abs() <= 1e-13, "hann length {len}");
        let k = Kaiser::new::<Scalar>(s, 8.6);
        let edge = Window::eval::<DefaultPolicy, V>(&k, V::ONE).extract::<0>();
        let len = CurveAt::<W4, 1, f64>::length(&k).value.extract::<0>();
        assert!((len - 2.0 * (1.0 - edge)).abs() <= 1e-13, "kaiser length {len} vs {}", 2.0 * (1.0 - edge));
    }

    /// Windows join curve combinators directly.
    #[test]
    fn windows_in_curve_combinators() {
        let s = Span::<f64>::continuous(1.0);
        let (h, k) = (Hann::new(s), Kaiser::new::<Scalar>(s, 8.6));
        let sum = Sum::new(h, k);
        for x in [0.0, 0.4, -0.8] {
            let xv = V::splat(x);
            let got = CurveAt::<V, 1, f64>::eval(&sum, xv)[0].extract::<0>();
            let want = Window::eval::<DefaultPolicy, V>(&h, xv).extract::<0>()
                + Window::eval::<DefaultPolicy, V>(&k, xv).extract::<0>();
            assert_eq!(got.to_bits(), want.to_bits(), "sum at {x}");
            let (js, jh, jk) = (jet(&sum, x), jet(&h, x), jet(&k, x));
            for i in 0..C {
                assert_eq!(js[i].to_bits(), (jh[i] + jk[i]).to_bits(), "sum c{i} at {x}");
            }
        }
    }
}

/// Windows sampled into buffers: dense fills and resampling filter banks.
mod sample {
    use thermite::backend::scalar::Scalar;
    use thermite::math::policy::DefaultPolicy;
    use thermite::prelude::*;
    use thermite_curves::window::*;

    type V = Vector<f64>;
    const EPS: f64 = f64::EPSILON;

    /// A filled Hann against `$\sin^2(\pi n/(N - 1))$`, at lengths with ragged vector tails.
    #[test]
    fn fill_matches_closed_form() {
        for n in [5u32, 9, 33] {
            let w = Hann::new(Span::<f64>::discrete(n, Sampling::Symmetric));
            let mut one = vec![0.0; n as usize];
            let mut wide = vec![0.0; n as usize];
            fill::<V, DefaultPolicy, _>(&w, &mut one);
            thermite::dispatch_dyn!(for<S> |w: &Hann<f64>, wide: &mut [f64]| {
                fill::<f64xN, DefaultPolicy, _>(w, wide);
            });
            for i in 0..n as usize {
                let want = (core::f64::consts::PI * i as f64 / (n - 1) as f64).sin().powi(2);
                for (got, which) in [(one[i], "1-lane"), (wide[i], "wide")] {
                    assert!((got - want).abs() <= 4.0 * EPS, "{which} N={n} n={i}: {got} vs {want}");
                }
            }
        }
    }

    /// The filter of `$r` for the window `$w` (of type `$t`) as `(starts, tap-major weights)`, on
    /// one lane and on the widest. A macro: `dispatch_dyn!` cannot capture a generic window.
    macro_rules! bank {
        ($r:expr, $w:expr, $t:ty) => {{
            let (r, w): (&Resample<f64>, &$t) = ($r, $w);
            let (dst, taps) = (r.dst(), r.taps());
            let (mut s1, mut w1) = (vec![0u64;dst], vec![0.0; taps * dst]);
            resample_weights::<V, DefaultPolicy, _>(r, w, &mut s1, &mut w1);
            let (mut sw, mut ww) = (vec![0u64;dst], vec![0.0; taps * dst]);
            thermite::dispatch_dyn!(for<S> |r: &Resample<f64>, w: &$t, sw: &mut [u64], ww: &mut [f64]| {
                resample_weights::<f64xN, DefaultPolicy, _>(r, w, sw, ww);
            });
            (s1, w1, sw, ww)
        }};
    }

    #[test]
    fn identity_resample_is_exact() {
        // A triangle of half-width 1 at the same size: centres land on pixels, so pixel `j`
        // gets weight 1 and its neighbours sit on the triangle's zero.
        let w = Bartlett::new(Span::<f64>::continuous(1.0));
        let r = Resample::new::<V>(1.0, 10, 10, Weights::Point, Edge::Clamp);
        let (s, wt, _, _) = bank!(&r, &w, Bartlett<f64>);
        for j in 0..10 {
            for k in 0..r.taps() {
                let want = if s[j] as usize + k == j { 1.0 } else { 0.0 };
                assert_eq!(wt[k * 10 + j], want, "output {j} tap {k}");
            }
        }
    }

    #[test]
    fn box_halving_averages_pairs() {
        // Area weights of a box at 8 -> 4: output `j` covers source pixels `2j` and `2j + 1`
        // exactly, half each.
        let w = Rectangular::new(Span::<f64>::continuous(0.5));
        let r = Resample::new::<V>(0.5, 8, 4, Weights::Area, Edge::Clamp);
        let (s, wt, _, _) = bank!(&r, &w, Rectangular<f64>);
        for j in 0..4 {
            for k in 0..r.taps() {
                let i = s[j] as usize + k;
                let want = if i == 2 * j || i == 2 * j + 1 { 0.5 } else { 0.0 };
                assert!((wt[k * 4 + j] - want).abs() <= 2.0 * EPS, "output {j} pixel {i}: {}", wt[k * 4 + j]);
            }
        }
    }

    #[test]
    fn box_area_keeps_partial_pixels() {
        // 1920 -> 1080: output 2 covers source positions 3.0556 to 4.8333, so pixel 3
        // (2.5 to 3.5) holds (4/9) / (16/9) of the weight.
        let w = Rectangular::new(Span::<f64>::continuous(0.5));
        let r = Resample::new::<V>(0.5, 1920, 1080, Weights::Area, Edge::Clamp);
        let (s, wt, _, _) = bank!(&r, &w, Rectangular<f64>);
        let k = 3 - s[2] as usize;
        assert!((wt[k * 1080 + 2] - 0.25).abs() <= 1e-12, "{}", wt[k * 1080 + 2]);
    }

    #[test]
    fn one_symmetric_sample_is_the_peak() {
        let hann = Hann::new(Span::<f64>::discrete(1, Sampling::Symmetric));
        let mut out = [f64::NAN];
        fill::<V, DefaultPolicy, _>(&hann, &mut out);
        assert_eq!(out[0], 1.0);
    }

    /// The kernel at source pixel `i` for output `j`, as the filter defines it: centre
    /// `(j + 1/2) src/dst - 1/2`, kernel stretched by `max(src/dst, 1)`.
    fn raw<W: Window<f64> + Profile<V, f64>>(w: &W, src: usize, dst: usize, j: usize, i: f64) -> f64 {
        let s = src as f64 / dst as f64;
        let c = (j as f64 + 0.5) * s - 0.5;
        w.eval::<DefaultPolicy, V>(V::splat((i - c) / s.max(1.0))).extract::<0>()
    }

    #[test]
    fn filter_banks_are_normalized_and_in_range() {
        let lanczos = LanczosKernel::new(Span::<f64>::continuous(3.0), 3.0);
        let mitchell = MitchellNetravali::new::<Scalar>(Span::<f64>::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0);
        for (src, dst) in [(100u32, 37u32), (37, 100), (64, 64), (5, 3), (3, 17)] {
            for weights in [Weights::Point, Weights::Area] {
                for (name, half) in [("lanczos3", 3.0), ("mitchell", 2.0)] {
                    let rc = Resample::new::<V>(half, src, dst, weights, Edge::Clamp);
                    let rr = Resample::new::<V>(half, src, dst, weights, Edge::Renormalize);
                    let ((s, wt, sw, ww), (_, wr, _, _)) = if name == "lanczos3" {
                        (bank!(&rc, &lanczos, LanczosKernel<f64>), bank!(&rr, &lanczos, LanczosKernel<f64>))
                    } else {
                        (bank!(&rc, &mitchell, MitchellNetravali<f64>), bank!(&rr, &mitchell, MitchellNetravali<f64>))
                    };
                    let (d, taps) = (dst as usize, rc.taps());
                    let what = format!("{name} {src}->{dst} {weights:?}");
                    assert_eq!(s, sw, "{what}: starts, wide vs 1-lane");
                    for j in 0..d {
                        assert!(s[j] as usize + taps <= src as usize, "{what}: start {j} out of range");
                        let sum: f64 = (0..taps).map(|k| wt[k * d + j]).sum();
                        assert!((sum - 1.0).abs() <= 8.0 * EPS * taps as f64, "{what}: output {j} sums to {sum}");
                        for k in 0..taps {
                            let (a, b) = (wt[k * d + j], ww[k * d + j]);
                            assert!((a - b).abs() <= 8.0 * EPS, "{what}: wide vs 1-lane at {j}/{k}: {a} vs {b}");
                        }
                        // Away from the ends nothing is clamped or dropped: both edges agree.
                        let s = src as f64 / dst as f64;
                        let reach = half * s.max(1.0);
                        let c = (j as f64 + 0.5) * s - 0.5;
                        if c - reach >= 0.0 && c + reach <= (src - 1) as f64 {
                            for k in 0..taps {
                                assert_eq!(wt[k * d + j].to_bits(), wr[k * d + j].to_bits(), "{what}: edges differ inside at {j}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn clamp_folds_outside_weight_into_the_edge() {
        // Mitchell 100 -> 37, Point: output 0's weight on pixel 0 is the kernel's mass at and
        // below pixel 0 over its whole mass, summed here over the raw kernel independently.
        let w = MitchellNetravali::new::<Scalar>(Span::<f64>::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0);
        let (src, dst) = (100usize, 37usize);
        let r = Resample::new::<V>(2.0, src as u32, dst as u32, Weights::Point, Edge::Clamp);
        let (s, wt, _, _) = bank!(&r, &w, MitchellNetravali<f64>);
        assert_eq!(s[0], 0);
        let mass = |range: core::ops::RangeInclusive<i64>| -> f64 { range.map(|i| raw(&w, src, dst, 0, i as f64)).sum() };
        let (low, all) = (mass(-10..=0), mass(-10..=20));
        let want = low / all;
        assert!((wt[0] - want).abs() <= 16.0 * EPS, "pixel 0: {} vs {want}", wt[0]);
        // The other taps are the raw kernel over the same total.
        for k in 1..r.taps() {
            let want = raw(&w, src, dst, 0, k as f64) / all;
            assert!((wt[k * dst] - want).abs() <= 16.0 * EPS, "tap {k}: {} vs {want}", wt[k * dst]);
        }
    }

    fn mitchell() -> MitchellNetravali<f64> {
        MitchellNetravali::new::<Scalar>(Span::<f64>::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0)
    }

    /// The kernel at source pixel `i` for an output centred at `c`, stretched by `stretch`.
    fn raw_at<W: Window<f64> + Profile<V, f64>>(w: &W, c: f64, stretch: f64, i: i64) -> f64 {
        w.eval::<DefaultPolicy, V>(V::splat((i as f64 - c) / stretch)).extract::<0>()
    }

    /// The pixels a support of half-width `reach` around `c` can touch.
    fn support(c: f64, reach: f64) -> core::ops::RangeInclusive<i64> {
        (c - reach).ceil() as i64..=(c + reach).floor() as i64
    }

    fn reflect(i: i64, n: i64) -> i64 {
        let q = i.rem_euclid(2 * n);
        if q >= n { 2 * n - 1 - q } else { q }
    }

    fn reflect101(i: i64, n: i64) -> i64 {
        if n == 1 {
            return 0;
        }
        let q = i.rem_euclid(2 * (n - 1));
        if q >= n { 2 * (n - 1) - q } else { q }
    }

    #[test]
    fn reflections_fold_onto_their_mirror_pixels() {
        let w = mitchell();
        let (src, dst) = (100usize, 37usize);
        let s = src as f64 / dst as f64;
        for (edge, map) in [(Edge::Reflect, reflect as fn(i64, i64) -> i64), (Edge::Reflect101, reflect101)] {
            let r = Resample::new::<V>(2.0, src as u32, dst as u32, Weights::Point, edge);
            let (st, wt, sw, ww) = bank!(&r, &w, MitchellNetravali<f64>);
            assert_eq!(st, sw, "{edge:?} starts wide vs 1-lane");
            for j in [0usize, 1, 2, 34, 35, 36] {
                let c = (j as f64 + 0.5) * s - 0.5;
                let mut want = vec![0.0; src];
                let mut total = 0.0;
                for i in support(c, 2.0 * s) {
                    let v = raw_at(&w, c, s, i);
                    want[map(i, src as i64) as usize] += v;
                    total += v;
                }
                for p in 0..src {
                    let k = p as i64 - st[j] as i64;
                    let got = if (0..r.taps() as i64).contains(&k) { wt[k as usize * dst + j] } else { 0.0 };
                    let wide = if (0..r.taps() as i64).contains(&k) { ww[k as usize * dst + j] } else { 0.0 };
                    let want = want[p] / total;
                    assert!((got - want).abs() <= 16.0 * EPS, "{edge:?} output {j} pixel {p}: {got} vs {want}");
                    assert!((wide - want).abs() <= 16.0 * EPS, "{edge:?} wide output {j} pixel {p}: {wide} vs {want}");
                }
            }
        }
    }

    #[test]
    fn wrap_reads_a_padded_source() {
        let w = mitchell();
        let (src, dst) = (100usize, 37usize);
        let s = src as f64 / dst as f64;
        let r = Resample::new::<V>(2.0, src as u32, dst as u32, Weights::Point, Edge::Wrap);
        assert_eq!(r.margin(), r.taps());
        let (st, wt, _, _) = bank!(&r, &w, MitchellNetravali<f64>);
        for j in 0..dst {
            let c = (j as f64 + 0.5) * s - 0.5;
            let first = st[j] as i64 - r.margin() as i64;
            assert!(st[j] as usize + r.taps() <= src + 2 * r.margin(), "output {j} reads past the padding");
            let total: f64 = (0..r.taps() as i64).map(|k| raw_at(&w, c, s, first + k)).sum();
            for k in 0..r.taps() {
                let want = raw_at(&w, c, s, first + k as i64) / total;
                assert!((wt[k * dst + j] - want).abs() <= 16.0 * EPS, "output {j} tap {k}: {} vs {want}", wt[k * dst + j]);
            }
            // The support lies inside the taps, so nothing of the kernel is lost.
            let full: f64 = support(c, 2.0 * s).map(|i| raw_at(&w, c, s, i)).sum();
            assert!((total - full).abs() <= 8.0 * EPS * full.abs(), "output {j}: support outside the taps");
        }
    }

    #[test]
    fn row_major_is_the_transpose() {
        let w = mitchell();
        for edge in [Edge::Clamp, Edge::Renormalize, Edge::Reflect, Edge::Reflect101, Edge::Wrap] {
            for (src, dst) in [(100u32, 37u32), (37, 100)] {
                let rt = Resample::new::<V>(2.0, src, dst, Weights::Area, edge);
                let rr = rt.with_layout(Layout::RowMajor);
                let (st, wt, _, _) = bank!(&rt, &w, MitchellNetravali<f64>);
                let (sr, wr, srw, wrw) = bank!(&rr, &w, MitchellNetravali<f64>);
                assert_eq!(st, sr, "{edge:?} {src}->{dst} starts");
                assert_eq!(sr, srw, "{edge:?} {src}->{dst} starts wide");
                let (d, taps) = (dst as usize, rt.taps());
                for j in 0..d {
                    for k in 0..taps {
                        let (a, b) = (wt[k * d + j], wr[j * taps + k]);
                        assert_eq!(a.to_bits(), b.to_bits(), "{edge:?} {src}->{dst} output {j} tap {k}");
                        assert!((b - wrw[j * taps + k]).abs() <= 8.0 * EPS, "{edge:?} wide row-major {j}/{k}");
                    }
                }
            }
        }
    }

    /// A warp with the uniform mapping's centres and scales is the uniform filter, bit for bit.
    /// With varying scales each output's kernel is stretched by its own scale.
    #[test]
    fn warps_stretch_per_output() {
        let w = mitchell();
        let (src, dst) = (100usize, 37usize);
        let s = src as f64 / dst as f64;
        let ru = Resample::new::<V>(2.0, src as u32, dst as u32, Weights::Point, Edge::Clamp);
        let rw = Resample::warp::<V>(2.0, src as u32, dst as u32, s, Weights::Point, Edge::Clamp);
        assert_eq!(ru.taps(), rw.taps());
        let (su, wu, _, _) = bank!(&ru, &w, MitchellNetravali<f64>);
        let centres: Vec<f64> = (0..dst).map(|j| (j as f64 + 0.5) * s - 0.5).collect();
        let scales = vec![s; dst];
        let (mut sw, mut ww) = (vec![0u64;dst], vec![0.0; rw.taps() * dst]);
        resample_weights_warp::<V, DefaultPolicy, _>(&rw, &w, &centres, &scales, &mut sw, &mut ww);
        assert_eq!(su, sw, "uniform warp starts");
        for (a, b) in wu.iter().zip(&ww) {
            assert_eq!(a.to_bits(), b.to_bits(), "uniform warp weights");
        }

        // Scales from magnifying to 4x minifying, centres bunched and spread.
        let (src, dst) = (64usize, 40usize);
        let centres: Vec<f64> = (0..dst).map(|j| 63.0 * (j as f64 / 39.0).powf(1.7)).collect();
        let scales: Vec<f64> = (0..dst).map(|j| 0.5 + 3.5 * j as f64 / 39.0).collect();
        let r = Resample::warp::<V>(2.0, src as u32, dst as u32, 4.0, Weights::Point, Edge::Renormalize);
        let taps = r.taps();
        let (mut st, mut wt) = (vec![0u64;dst], vec![0.0; taps * dst]);
        resample_weights_warp::<V, DefaultPolicy, _>(&r, &w, &centres, &scales, &mut st, &mut wt);
        for j in 0..dst {
            let (c, stretch) = (centres[j], scales[j].max(1.0));
            assert!(st[j] as usize + taps <= src, "output {j} start out of range");
            let kept = |i: i64| (0..src as i64).contains(&i) && support(c, 2.0 * stretch).contains(&i);
            let total: f64 = support(c, 2.0 * stretch).filter(|&i| kept(i)).map(|i| raw_at(&w, c, stretch, i)).sum();
            for k in 0..taps {
                let i = st[j] as i64 + k as i64;
                let want = if kept(i) { raw_at(&w, c, stretch, i) / total } else { 0.0 };
                assert!((wt[k * dst + j] - want).abs() <= 16.0 * EPS, "output {j} pixel {i}: {} vs {want}", wt[k * dst + j]);
            }
        }
    }

    #[test]
    fn fixed_point_rows_sum_exactly() {
        let w = LanczosKernel::new(Span::<f64>::continuous(3.0), 3.0);
        for layout in [Layout::TapMajor, Layout::RowMajor] {
            let r = Resample::new::<V>(3.0, 100, 37, Weights::Point, Edge::Clamp).with_layout(layout);
            let (_, wt, _, _) = bank!(&r, &w, LanczosKernel<f64>);
            let (d, taps) = (r.dst(), r.taps());
            let at = |j: usize, k: usize| if layout == Layout::TapMajor { k * d + j } else { j * taps + k };
            let mut q16 = vec![0i16; taps * d];
            quantize_weights::<V, Vector<i16>>(&r, &wt, 14, &mut q16);
            let mut q32 = vec![0i32; taps * d];
            quantize_weights::<V, Vector<i32>>(&r, &wt, 20, &mut q32);
            for j in 0..d {
                let s16: i64 = (0..taps).map(|k| q16[at(j, k)] as i64).sum();
                let s32: i64 = (0..taps).map(|k| q32[at(j, k)] as i64).sum();
                assert_eq!(s16, 1 << 14, "{layout:?} i16 output {j}");
                assert_eq!(s32, 1 << 20, "{layout:?} i32 output {j}");
                // Every weight but the corrected one is the plain rounding.
                let off = (0..taps).filter(|&k| q16[at(j, k)] as f64 != (wt[at(j, k)] * 16384.0).round_ties_even()).count();
                assert!(off <= 1, "{layout:?} output {j}: {off} weights moved");
            }
        }
    }

    #[test]
    fn radial_fill_is_hann_of_the_distance() {
        // Hann of half-width 1 is `cos^2(pi r / 2)` inside, zero outside.
        let w = Hann::new(Span::<f64>::continuous(1.0));
        let (wd, ht, step) = (9usize, 7usize, 0.25);
        let mut out = vec![0.0; wd * ht];
        fill_radial::<V, DefaultPolicy, _>(&w, wd, ht, step, &mut out);
        for y in 0..ht {
            for x in 0..wd {
                let (dx, dy) = ((x as f64 - 4.0) * step, (y as f64 - 3.0) * step);
                let r = (dx * dx + dy * dy).sqrt();
                let want = if r < 1.0 { (core::f64::consts::FRAC_PI_2 * r).cos().powi(2) } else { 0.0 };
                assert!((out[y * wd + x] - want).abs() <= 8.0 * EPS, "({x}, {y}): {} vs {want}", out[y * wd + x]);
            }
        }
    }
}

// ---- accuracy: double-word scales, exact powers, edge orders

/// `Normalized`'s scale is formed in two words, so at a sample where the window is exactly 1 the
/// normalized value is the correctly rounded constant (references from mpmath at 50 digits).
#[test]
fn normalized_scale_is_correctly_rounded() {
    use thermite::math::policy::policies::Precision;
    use thermite_curves::window::Normalized;
    type W4 = thermite::simd::f64x4<Scalar>;

    // int cos^4(pi a / 2) over [-1, 1] = 3/4: scale 2/sqrt(3).
    let n = Normalized::unit_l2::<W4>(Hann::new(Span::<f64>::continuous(1.0)));
    let v: V = n.eval::<Precision, _>(V::splat(0.0));
    assert_eq!(v.extract::<0>(), f64::from_bits(0x3ff279a74590331c), "unit_l2");
    // sum sin^4(pi n / 16), n = 0..=16, = 6: scale 1/sqrt(6), the sample at n = 8 is 1.
    let n = Normalized::unit_energy::<W4>(Hann::new(Span::<f64>::discrete(17, Sampling::Symmetric)));
    let v: V = n.eval::<Precision, _>(V::splat(8.0));
    assert_eq!(v.extract::<0>(), f64::from_bits(0x3fda20bd700c2c3e), "unit_energy");
    // Per lane, the same.
    let n = Normalized::unit_energy_v(Hann::new(Span::<W4>::discrete_v(W4::splat(17.0), Sampling::Symmetric)));
    let v: W4 = n.eval::<Precision, _>(W4::splat(8.0));
    assert_eq!(v.extract::<2>(), f64::from_bits(0x3fda20bd700c2c3e), "unit_energy_v");
}

/// `Square` and `Sqrt` are one exact operation on the window's value.
#[test]
fn square_and_sqrt_are_exact() {
    use thermite::math::policy::policies::Precision;
    use thermite_curves::window::{Bartlett, Sqrt, Square};
    let b = Bartlett::new(Span::<f64>::continuous(1.0));
    // Bartlett is `d` on R = 1: 0.75 at 0.25, 0.25 at 0.75.
    let sq: V = Square::new(b).eval::<DefaultPolicy, _>(V::splat(0.25));
    assert_eq!(sq.extract::<0>(), 0.5625);
    let rt: V = Sqrt::new(b).eval::<DefaultPolicy, _>(V::splat(0.75));
    assert_eq!(rt.extract::<0>(), 0.5);
    let rt: V = Sqrt::new(b).eval::<Precision, _>(V::splat(-0.75));
    assert_eq!(rt.extract::<0>(), 0.5);
}

/// The edge orders, in half-powers of `d`, and the ones adapters derive from them.
#[test]
fn edge_half_orders() {
    use thermite_curves::window::{Bartlett, Pedestal, Power, Sqrt, Square};
    fn order<W: Window<f64>>(_: &W) -> u32 {
        W::EDGE_HALF_ORDER
    }
    let s = Span::<f64>::continuous(1.0);
    assert_eq!(order(&Hann::new(s)), 4);
    assert_eq!(order(&Bartlett::new(s)), 2);
    assert_eq!(order(&Welch::new(s)), 2);
    assert_eq!(order(&Kaiser::new::<Scalar>(s, 8.6)), 0);
    assert_eq!(order(&Sqrt::new(Welch::new(s))), 1);
    assert_eq!(order(&Square::new(Bartlett::new(s))), 4);
    assert_eq!(order(&Product::new(Sqrt::new(Welch::new(s)), Hann::new(s))), 5);
    assert_eq!(order(&Power::new(Hann::new(s), 0.5)), 0);
    assert_eq!(order(&Pedestal::new(Hann::new(s), 0.08)), 0);
}

/// Integrands with a half-odd edge order integrate in `sqrt d`, by the adapter's rule:
/// `Sqrt`, `Product` by the sum of orders, `Power` per lane by `m p`. References are closed forms
/// or mpmath at 40 digits.
#[test]
fn half_order_edges_integrate_exactly() {
    use thermite::math::policy::policies::Precision;
    use thermite_curves::window::{Bartlett, Power, Sqrt};
    type W4 = thermite::simd::f64x4<Scalar>;

    #[thermite::dispatch(W4, outline)]
    fn check<S: IntoVector<W4>, W: Profile<W4, S>>(name: &str, w: &W, a: f64, b: f64, want: f64) {
        for (spread, got) in [
            (true, w.integral::<Precision, f64, f64>(a, b)),
            (false, w.integral::<Precision, W4, W4>(W4::splat(a), W4::splat(b))),
        ] {
            let got = got.extract::<0>();
            assert!((got - want).abs() <= 4.0 * f64::EPSILON * want, "{name} [{a}, {b}] spread {spread}: {got} vs {want}");
        }
    }

    let s = Span::<f64>::continuous(1.0);
    let semi = Sqrt::new(Welch::new(s));
    check("semicircle", &semi, -1.0, 1.0, f64::from_bits(0x3ff921fb54442d18));
    check("semicircle cell", &semi, 0.9, 1.0, f64::from_bits(0x3f9e115272ef3a3c));
    check("sqrt bartlett", &Sqrt::new(Bartlett::new(s)), -1.0, 1.0, 4.0 / 3.0);
    check("sqrt bartlett cell", &Sqrt::new(Bartlett::new(s)), 0.9, 1.0, f64::from_bits(0x3f95967b13804dec));
    check("power bartlett 1/2", &Power::new(Bartlett::new(s), 0.5), 0.9, 1.0, f64::from_bits(0x3f95967b13804dec));
    check("semicircle hann", &Product::new(semi, Hann::new(s)), -1.0, 1.0, f64::from_bits(0x3fedafc425b2869d));

    // Per-lane exponents, mixing the two rules: int (1 - |t|)^p = 2 / (p + 1).
    let w = Power::new(Bartlett::new(Span::<W4>::continuous_v(W4::splat(1.0))), W4::from_slice(&[0.5, 1.0, 1.5, 2.0]));
    let got = Profile::<W4, W4>::integral::<Precision, W4, W4>(&w, W4::splat(-1.0), W4::splat(1.0)).into_array();
    let want = [4.0 / 3.0, 1.0, 0.8, 2.0 / 3.0];
    for k in 0..4 {
        assert!((got[k] - want[k]).abs() <= 4.0 * f64::EPSILON, "lane {k}: {} vs {}", got[k], want[k]);
    }
}
