//! Coverage for the algebraic `RealMath`/`SpatialMath`/`FloatVector` functions
//! that `diff_math` (transcendentals) doesn't touch: norms, angle conversion and
//! wrapping, linear/affine maps, and smoothstep. Implementations live mostly in
//! `math/specialized/mod.rs`.
//!
//! Most are exact-ish arithmetic checked against an `f64` oracle. The angle
//! wrappers are checked *by property* (result in range, and congruent mod 2π) to
//! avoid floating-point boundary ambiguity at ±π.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use rand::RngExt;

use thermite::Vector;
use thermite::prelude::*;
use thermite::simd::Simd;

const TRIALS: usize = 400;
const PI: f64 = core::f64::consts::PI;

macro_rules! ctx {
    ($reg:ident, $e:ty, $rel:expr) => {
        #[allow(dead_code)]
        type V = Vector<<S as Simd>::$reg>;
        #[allow(dead_code)]
        const L: usize = <V as GenericVector>::LANES;
        #[allow(dead_code)]
        fn label() -> String {
            harness::label::<S>(stringify!($reg))
        }

            #[allow(dead_code)]
            fn rd(v: V) -> Vec<f64> {
                v.into_array().as_slice().iter().map(|&x| x as f64).collect()
            }
            #[allow(dead_code)]
            fn mk(rng: &mut rand::rngs::SmallRng, lo: f64, hi: f64) -> (V, Vec<f64>) {
                let a: Vec<$e> = (0..L).map(|_| rng.random_range(lo..hi) as $e).collect();
                (V::from_slice(&a), a.iter().map(|&x| x as f64).collect())
            }
            #[allow(dead_code)]
            #[track_caller]
            fn close(name: &str, got: &[f64], want: &[f64]) {
                for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (g - w).abs() <= ($rel) * w.abs().max(1.0),
                        "{} [{}] lane {}: got {} want {}",
                        label(), name, i, g, w
                    );
                }
            }
    };
}

macro_rules! real_suite {
    ($($sfx:ident: $reg:ident, $e:ty, $rel:expr),+ $(,)?) => { paste::paste! { for_each_backend_concrete! { $(
            fn [<norms_and_scale _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();
                for _ in 0..TRIALS {
                    let (v, x) = mk(&mut rng, -50.0, 50.0);
                    close("l1_norm", &rd(v.l1_norm()), &x.iter().map(|&x| x.abs()).collect::<Vec<_>>());
                    close("l2_norm", &rd(v.l2_norm()), &x.iter().map(|&x| x.abs()).collect::<Vec<_>>());
                    close("l2_norm_squared", &rd(v.l2_norm_squared()), &x.iter().map(|&x| x * x).collect::<Vec<_>>());
                    close("to_degrees", &rd(v.to_degrees()), &x.iter().map(|&x| x * 180.0 / PI).collect::<Vec<_>>());
                    close("to_radians", &rd(v.to_radians()), &x.iter().map(|&x| x * PI / 180.0).collect::<Vec<_>>());
                }
            }

            fn [<angle_wrapping _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();
                let tol = ($rel as f64).max(1e-5) * 8.0;
                for _ in 0..TRIALS {
                    let (v, x) = mk(&mut rng, -20.0, 20.0);
                    // wrap_angle: in [-π, π) and congruent to x mod 2π.
                    let w = rd(v.wrap_angle());
                    for (i, &g) in w.iter().enumerate() {
                        assert!(g >= -PI - tol && g < PI + tol, "{} wrap_angle lane {} out of range: {}", label(), i, g);
                        let d = g - x[i];
                        let k = (d / (2.0 * PI)).round();
                        assert!((d - k * 2.0 * PI).abs() <= tol, "{} wrap_angle lane {} not congruent: {} vs {}", label(), i, g, x[i]);
                    }
                    // angle_diff(a, b): in [-π, π) and congruent to (a-b) mod 2π.
                    let (vb, xb) = mk(&mut rng, -20.0, 20.0);
                    let dgot = rd(v.angle_diff(vb));
                    for (i, &g) in dgot.iter().enumerate() {
                        assert!(g >= -PI - tol && g < PI + tol, "{} angle_diff lane {} out of range: {}", label(), i, g);
                        let d = g - (x[i] - xb[i]);
                        let k = (d / (2.0 * PI)).round();
                        assert!((d - k * 2.0 * PI).abs() <= tol, "{} angle_diff lane {} not congruent", label(), i);
                    }
                }
            }

            fn [<interpolation _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();
                for _ in 0..TRIALS {
                    let (vt, t) = mk(&mut rng, 0.0, 1.0);
                    let (va, a) = mk(&mut rng, -10.0, 10.0);
                    let (vb, b) = mk(&mut rng, -10.0, 10.0);

                    // lerp(t, a, b) = a + (b - a) * t
                    let want: Vec<f64> = (0..L).map(|i| a[i] + (b[i] - a[i]) * t[i]).collect();
                    close("lerp", &rd(vt.lerp(va, vb)), &want);
                    // mix(t, a, b) = a*(1-t) + b*t  (== lerp)
                    let want: Vec<f64> = (0..L).map(|i| a[i] * (1.0 - t[i]) + b[i] * t[i]).collect();
                    close("mix", &rd(vt.mix(va, vb)), &want);

                    // rescale from [im, iM] to [om, oM]
                    let (im, iM, om, oM) = (-2.0_f64, 5.0_f64, 10.0_f64, 20.0_f64);
                    let (vx, x) = mk(&mut rng, -2.0, 5.0);
                    let want: Vec<f64> = (0..L).map(|i| om + (x[i] - im) / (iM - im) * (oM - om)).collect();
                    let got = vx.rescale(V::splat(im as $e), V::splat(iM as $e), V::splat(om as $e), V::splat(oM as $e));
                    close("rescale", &rd(got), &want);
                }
            }

            fn [<step_and_smoothstep _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();
                for _ in 0..TRIALS {
                    // step(x, edge): 1 if x >= edge else 0
                    let (vx, x) = mk(&mut rng, -5.0, 5.0);
                    let (ve, e) = mk(&mut rng, -5.0, 5.0);
                    let want: Vec<f64> = (0..L).map(|i| if x[i] >= e[i] { 1.0 } else { 0.0 }).collect();
                    close("step", &rd(vx.step(ve)), &want);

                    // smoothstep over the default [0, 1] edges, inputs spanning the clamp region.
                    let (vs, s) = mk(&mut rng, -0.5, 1.5);
                    let clamp01 = |v: f64| v.clamp(0.0, 1.0);
                    // N=1: linear (clamped)
                    close("smoothstep<1>", &rd(vs.smoothstep::<1>(None)), &s.iter().map(|&v| clamp01(v)).collect::<Vec<_>>());
                    // N=2: 3t^2 - 2t^3
                    let want: Vec<f64> = s.iter().map(|&v| { let t = clamp01(v); t * t * (3.0 - 2.0 * t) }).collect();
                    close("smoothstep<2>", &rd(vs.smoothstep::<2>(None)), &want);
                    // derivative of N=2: 6t - 6t^2 (0 in the clamped tails)
                    let want: Vec<f64> = s.iter().map(|&v| { let t = clamp01(v); 6.0 * t * (1.0 - t) }).collect();
                    close("smoothstep_derivative<2>", &rd(vs.smoothstep_derivative::<2>(None)), &want);

                    // N=3 "smootherstep": 6t^5 - 15t^4 + 10t^3
                    let want: Vec<f64> = s.iter().map(|&v| { let t = clamp01(v); t * t * t * (t * (t * 6.0 - 15.0) + 10.0) }).collect();
                    close("smoothstep<3>", &rd(vs.smoothstep::<3>(None)), &want);

                    // inverse_smoothstep round-trips smoothstep on [0,1] for N=1,2,3
                    let (vx, _x) = mk(&mut rng, 0.02, 0.98);
                    // the N>=3 inverse is an iterative (Newton) solve, so under the default
                    // policy the round-trip is only good to ~1e-2; the closed forms are tighter.
                    let rt = |g: V, want: V, tag: &str| {
                        for (i, (&a, &b)) in rd(g).iter().zip(rd(want).iter()).enumerate() {
                            assert!((a - b).abs() <= 1.0e-2 + 80.0 * ($rel), "{} {} lane {}: got {} want {}", label(), tag, i, a, b);
                        }
                    };
                    rt(vx.smoothstep::<1>(None).inverse_smoothstep::<1>(None), vx, "inv_smoothstep<1>");
                    rt(vx.smoothstep::<2>(None).inverse_smoothstep::<2>(None), vx, "inv_smoothstep<2>");
                    rt(vx.smoothstep::<3>(None).inverse_smoothstep::<3>(None), vx, "inv_smoothstep<3>"); // Newton path

                    // with explicit edges [a,b]: smoothstep maps [a,b]->[0,1], inverse maps back
                    let edges = Some((V::splat(-2.0 as $e), V::splat(5.0 as $e)));
                    let (vxe, _) = mk(&mut rng, -1.8, 4.8);
                    rt(vxe.smoothstep::<2>(edges).inverse_smoothstep::<2>(edges), vxe, "inv_smoothstep<2>+edges");
                    rt(vxe.smoothstep::<3>(edges).inverse_smoothstep::<3>(edges), vxe, "inv_smoothstep<3>+edges");

                    // N=0 is the (non-invertible) step function, so just exercise both paths
                    let _ = vx.inverse_smoothstep::<0>(None);
                    let _ = vx.inverse_smoothstep::<0>(edges);
                }
            }

            fn [<power_variants _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();
                let loose = 5e-3_f64.max(60.0 * ($rel));
                for _ in 0..TRIALS {
                    let (vx, x) = mk(&mut rng, 0.4, 3.0); // positive base, moderate magnitude
                    // powiv: per-lane integer exponent (indexed = [0, 1, 2, ...])
                    let e = <V as GenericVector>::Signed::indexed();
                    let want: Vec<f64> = (0..L).map(|i| x[i].powi(i as i32)).collect();
                    for (i, (&g, &w)) in rd(vx.powiv(e)).iter().zip(&want).enumerate() {
                        assert!((g - w).abs() <= loose * w.abs().max(1.0), "{} powiv lane {}: {} vs {}", label(), i, g, w);
                    }
                    // nth_root_n::<N> == x^(1/N)
                    for (n, root) in [(2i32, 0.5f64), (3, 1.0 / 3.0), (4, 0.25), (5, 0.2)] {
                        let want: Vec<f64> = x.iter().map(|&v| v.powf(root)).collect();
                        let got = match n { 2 => rd(vx.nth_root_n::<2>()), 3 => rd(vx.nth_root_n::<3>()), 4 => rd(vx.nth_root_n::<4>()), _ => rd(vx.nth_root_n::<5>()) };
                        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                            assert!((g - w).abs() <= loose * w.abs().max(1.0), "{} nth_root_n<{}> lane {}: {} vs {}", label(), n, i, g, w);
                        }
                    }
                }
            }

            fn [<smooth_interpolator_props _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let k = V::splat(0.5 as $e);
                // midpoint maps to 0.5 (e == 0 -> 1/(exp(0)+1))
                for &v in rd(V::splat(0.5 as $e).smooth_interpolator(None, k)).iter() {
                    assert!((v - 0.5).abs() <= 1e-3, "{} smooth_interpolator(0.5) = {}", label(), v);
                }
                // clamps outside [0,1]
                for &v in rd(V::splat(-0.3 as $e).smooth_interpolator(None, k)).iter() {
                    assert!(v.abs() <= 1e-6, "{} smooth_interpolator(-0.3) = {}", label(), v);
                }
                for &v in rd(V::splat(1.3 as $e).smooth_interpolator(None, k)).iter() {
                    assert!((v - 1.0).abs() <= 1e-6, "{} smooth_interpolator(1.3) = {}", label(), v);
                }
                // in-range outputs stay within [0,1]; exercise the edges-rescale path too
                let mut rng = harness::rng();
                let edges = Some((V::splat(-2.0 as $e), V::splat(5.0 as $e)));
                for _ in 0..TRIALS {
                    let (vt, _) = mk(&mut rng, 0.05, 0.95);
                    for &v in rd(vt.smooth_interpolator(None, k)).iter() {
                        assert!((-1e-6..=1.0 + 1e-6).contains(&v), "{} smooth_interpolator out of [0,1]: {}", label(), v);
                    }
                    let (vte, _) = mk(&mut rng, -1.8, 4.8);
                    for &v in rd(vte.smooth_interpolator(edges, k)).iter() {
                        assert!((-1e-6..=1.0 + 1e-6).contains(&v), "{} smooth_interpolator+edges out of [0,1]: {}", label(), v);
                    }
                }
            }

            fn [<n_dimensional_hypot _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();
                for _ in 0..TRIALS {
                    let (va, a) = mk(&mut rng, -10.0, 10.0);
                    let (vb, b) = mk(&mut rng, -10.0, 10.0);
                    let (vc, c) = mk(&mut rng, -10.0, 10.0);

                    close("hypot_n<1>", &rd(V::hypot_n([va])), &a.iter().map(|&x| x.abs()).collect::<Vec<_>>());
                    let h2: Vec<f64> = (0..L).map(|i| (a[i] * a[i] + b[i] * b[i]).sqrt()).collect();
                    close("hypot_n<2>", &rd(V::hypot_n([va, vb])), &h2);
                    let h3: Vec<f64> = (0..L).map(|i| (a[i] * a[i] + b[i] * b[i] + c[i] * c[i]).sqrt()).collect();
                    close("hypot_n<3>", &rd(V::hypot_n([va, vb, vc])), &h3);

                    // inv_hypot_n = 1/hypot_n, with approximate rsqrt under Performance, so loose,
                    // and skip near-zero magnitudes where 1/h blows up.
                    let inv = rd(V::inv_hypot_n([va, vb]));
                    for i in 0..L {
                        if h2[i] > 0.5 {
                            let want = 1.0 / h2[i];
                            assert!((inv[i] - want).abs() <= 1e-2 * want.abs().max(1.0), "{} inv_hypot_n<2> lane {}: {} vs {}", label(), i, inv[i], want);
                        }
                    }
                }
            }

            /// `logsumexp_n` against a direct oracle over a domain where the naive
            /// `ln(sum(exp))` is safe, plus the large-magnitude shift that makes the
            /// function worth having, plus the log-domain edge cases.
            fn [<log_domain_sum _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();

                for _ in 0..TRIALS {
                    let (va, a) = mk(&mut rng, -12.0, 12.0);
                    let (vb, b) = mk(&mut rng, -12.0, 12.0);
                    let (vc, c) = mk(&mut rng, -12.0, 12.0);
                    let (vd, d) = mk(&mut rng, -12.0, 12.0);

                    let lse = |xs: &[f64]| xs.iter().map(|&x| x.exp()).sum::<f64>().ln();

                    // N = 2 delegates to logaddexp; 3 and 4 take the general path.
                    let w2: Vec<f64> = (0..L).map(|i| lse(&[a[i], b[i]])).collect();
                    close("logsumexp_n<2>", &rd(V::logsumexp_n([va, vb])), &w2);

                    let w3: Vec<f64> = (0..L).map(|i| lse(&[a[i], b[i], c[i]])).collect();
                    close("logsumexp_n<3>", &rd(V::logsumexp_n([va, vb, vc])), &w3);

                    let w4: Vec<f64> = (0..L).map(|i| lse(&[a[i], b[i], c[i], d[i]])).collect();
                    close("logsumexp_n<4>", &rd(V::logsumexp_n([va, vb, vc, vd])), &w4);

                    // Shifting every input by a constant shifts the result by it exactly,
                    // which is the whole point: `exp(1000.0)` alone is +inf.
                    let k = 1000.0;
                    let shifted = rd(V::logsumexp_n([
                        va + V::splat(k as $e), vb + V::splat(k as $e), vc + V::splat(k as $e),
                    ]));
                    let want: Vec<f64> = w3.iter().map(|&w| w + k).collect();
                    close("logsumexp_n<3> shifted", &shifted, &want);
                }

                // N = 1 is the identity, N = 0 the identity element of logaddexp.
                let x = V::splat(2.5 as $e);
                assert_eq!(rd(V::logsumexp_n([x]))[0], 2.5, "{} logsumexp_n<1>", label());
                assert!(rd(V::logsumexp_n::<0>([]))[0] == f64::NEG_INFINITY, "{} logsumexp_n<0>", label());

                // Ties must all count: three equal terms are ln(3) above one of them.
                let t = V::splat(4.0 as $e);
                close("logsumexp_n ties", &rd(V::logsumexp_n([t, t, t])), &[4.0 + 3.0f64.ln(); L]);

                // The log-domain zero stays zero rather than going NaN.
                let zero = V::NEG_INFINITY;
                assert_eq!(
                    rd(V::logsumexp_n([zero, zero, zero]))[0],
                    f64::NEG_INFINITY,
                    "{} logsumexp_n(all -inf)", label()
                );
                // ...and a -inf term is simply absent from the sum.
                close("logsumexp_n with -inf term", &rd(V::logsumexp_n([t, zero, t])), &[4.0 + 2.0f64.ln(); L]);
                assert!(
                    rd(V::logsumexp_n([V::INFINITY, t, t]))[0].is_infinite(),
                    "{} logsumexp_n(+inf)", label()
                );
            }

            /// `logsubexp` inverts `logaddexp`, and holds up where the naive
            /// `ln(e^a - e^b)` overflows.
            fn [<log_domain_difference _ $sfx>]() {
                ctx!($reg, $e, $rel);
                let mut rng = harness::rng();

                for _ in 0..TRIALS {
                    let (va, a) = mk(&mut rng, -12.0, 12.0);
                    let (vg, g) = mk(&mut rng, 0.5, 12.0);

                    // b = a - gap, so a > b strictly (the domain of logsubexp).
                    let vb = va - vg;
                    let b: Vec<f64> = (0..L).map(|i| a[i] - g[i]).collect();

                    let want: Vec<f64> = (0..L).map(|i| (a[i].exp() - b[i].exp()).ln()).collect();
                    close("logsubexp", &rd(va.logsubexp(vb)), &want);

                    // It undoes logaddexp: logsubexp(logaddexp(a, b), b) == a.
                    close("logsubexp(logaddexp(a,b),b)", &rd(va.logaddexp(vb).logsubexp(vb)), &a);

                    // Same shift-invariance as the sum, past where exp() overflows.
                    let k = 1000.0;
                    let shifted = rd((va + V::splat(k as $e)).logsubexp(vb + V::splat(k as $e)));
                    close("logsubexp shifted", &shifted, &want.iter().map(|&w| w + k).collect::<Vec<_>>());
                }

                // Both ends of the gap, where the single-expression `(1 - exp(-d)).ln()`
                // form fails: a small gap cancels it to zero (it returns -inf), and a
                // large one rounds `1 - exp(-d)` to exactly 1 (it returns exactly 0).
                // Checked by RELATIVE error, since the large-gap answer is ~1e-9 and an
                // absolute tolerance would not notice a wrong one.
                for &(a, d) in &[(0.0, 1.0e-14), (0.0, 1.0e-6), (5.0, 1.0e-5), (0.0, 12.0), (0.0, 40.0)] {
                    let va = V::splat(a as $e);
                    let vb = V::splat((a - d) as $e);

                    // The gap the kernel actually receives, which is not the one named
                    // above whenever `a` is too large to hold it (f32 at a = 5 cannot
                    // represent a 1e-5 gap at all). Judge against that, or this measures
                    // the test's own input encoding instead of the function.
                    let (a_act, d_act) = (rd(va)[0], rd(va - vb)[0]);
                    // Branch-correct scalar oracle: the small-gap form alone reads 0
                    // past d ~ 36, where `expm1(-d)` has already rounded to -1.
                    let want = a_act + if d_act <= core::f64::consts::LN_2 {
                        (-(-d_act).exp_m1()).ln()
                    } else {
                        (-(-d_act).exp()).ln_1p()
                    };

                    let got = rd(va.logsubexp(vb))[0];

                    assert!(
                        (got - want).abs() <= 1.0e-5 * want.abs(),
                        "{} logsubexp(a={}, gap={:e}): got {} want {} (rel {:e})",
                        label(), a, d_act, got, want, (got - want).abs() / want.abs()
                    );
                }

                // a < b is out of domain above the Worst policy.
                assert!(
                    rd(V::splat(1.0 as $e).logsubexp(V::splat(2.0 as $e)))[0].is_nan(),
                    "{} logsubexp(a < b) should be NaN", label()
                );

                // The `ln1m_expnx` kernel logsubexp delegates to, directly: a log-spaced
                // sweep of the whole gap range against the branch-correct scalar oracle,
                // by RELATIVE error (the large-x answer is ~-e^-x, far below any
                // absolute tolerance). This is the only coverage that kernel has.
                use thermite::math::TranscendentalMath;
                for k in -60..=11 {
                    let x = (10.0f64).powf(k as f64 / 2.0) as $e;
                    let xa = rd(V::splat(x))[0];

                    let want = if xa <= core::f64::consts::LN_2 {
                        (-(-xa).exp_m1()).ln()
                    } else {
                        (-(-xa).exp()).ln_1p()
                    };

                    // Past the format's reach the exact answer (~-e^-x) is subnormal
                    // or below in the element type, and the default denormal policy
                    // flushes: a 0 there is tier behavior, not a kernel error. (This
                    // also skips where the f64 oracle itself has degenerated to 0.)
                    if want.abs() < <$e>::MIN_POSITIVE as f64 {
                        continue;
                    }

                    let got = rd(V::splat(x).ln1m_expnx())[0];

                    assert!(
                        (got - want).abs() <= 1.0e-5 * want.abs(),
                        "{} ln1m_expnx({xa:e}): got {got:e} want {want:e}", label()
                    );
                }

                // Domain edges: ln(1 - e^0) = ln(0) = -inf, and negative x is NaN.
                assert_eq!(rd(V::ZERO.ln1m_expnx())[0], f64::NEG_INFINITY, "{} ln1m_expnx(0)", label());
                assert!(rd(V::splat(-1.0 as $e).ln1m_expnx())[0].is_nan(), "{} ln1m_expnx(-1)", label());

                // a == b is the log-domain zero, and all-(-inf) is 0 - 0 and must not be NaN.
                let x = V::splat(3.0 as $e);
                assert_eq!(rd(x.logsubexp(x))[0], f64::NEG_INFINITY, "{} logsubexp(a, a)", label());
                assert_eq!(
                    rd(V::NEG_INFINITY.logsubexp(V::NEG_INFINITY))[0],
                    f64::NEG_INFINITY,
                    "{} logsubexp(-inf, -inf)", label()
                );
            }
        )+ } } };
}

real_suite! {
    f32: f32x4, f32, 2.0e-4,
    f64: f64x4, f64, 1.0e-10,
}

/// High-order smoothstep, its derivative and the centered form against mpmath (50 digits),
/// in ulp of the true value. The monomial form these replace was 2400 ulp off at N = 6 and
/// unusable by N = 10.
#[test]
fn smoothstep_high_order_accuracy() {
    type V = Vector<f64>;
    fn ulps(got: f64, want: f64) -> f64 {
        (got - want).abs() / (want.abs() * f64::EPSILON)
    }
    macro_rules! check {
        ($what:literal, $n:literal, $f:ident, $tol:expr, [$(($x:expr, $want:expr)),* $(,)?]) => {$(
            let got = V::splat($x).$f::<$n>().extract::<0>();
            assert!(ulps(got, $want) <= $tol, "{}<{}>({}) = {got}, want {} ({} ulp)", $what, $n, $x, $want, ulps(got, $want));
        )*};
    }
    trait Unit {
        fn s<const N: usize>(self) -> Self;
        fn ds<const N: usize>(self) -> Self;
    }
    impl Unit for V {
        fn s<const N: usize>(self) -> Self {
            self.smoothstep::<N>(None)
        }
        fn ds<const N: usize>(self) -> Self {
            self.smoothstep_derivative::<N>(None)
        }
    }
    check!(
        "smoothstep",
        6,
        s,
        4.0,
        [
            (0.3, 0.078224790959999987431),
            (0.575, 0.69561610861989715338),
            (0.9, 0.99970429392000000036),
            (0.999, 0.99999999999999953998)
        ]
    );
    check!(
        "smoothstep",
        10,
        s,
        6.0,
        [
            (0.3, 0.032553356881300947854),
            (0.575, 0.74738378903495793486),
            (0.9, 0.99999607011767287201)
        ]
    );
    check!(
        "smoothstep",
        20,
        s,
        10.0,
        [
            (0.3, 0.0043369321347843085717),
            (0.575, 0.82847427418323402859),
            (0.9, 0.99999999989660880556)
        ]
    );
    check!(
        "smoothstep_derivative",
        6,
        ds,
        4.0,
        [(0.3, 1.1321127971999998803), (0.9, 0.016368382799999983847)]
    );
    check!(
        "smoothstep_derivative",
        10,
        ds,
        6.0,
        [(0.3, 0.73374002143059604035), (0.9, 0.00035789129932841936426)]
    );
    check!(
        "smoothstep_derivative",
        20,
        ds,
        10.0,
        [(0.3, 0.18262592739530632334), (0.9, 1.8621022023175590903e-8)]
    );
    check!(
        "smoothstep_centered",
        2,
        smoothstep_centered,
        2.0,
        [
            (1e-6, 1.4999999999979999321e-6),
            (0.1, 0.14800000000000000799),
            (0.3, 0.39599999999999998934),
            (0.499, 0.49999700199999999999)
        ]
    );
    check!(
        "smoothstep_centered",
        6,
        smoothstep_centered,
        4.0,
        [
            (1e-6, 2.7070312499819530025e-6),
            (0.1, 0.25349813248000001225),
            (0.3, 0.48834579455999999677),
            (0.499, 0.49999999999999953998)
        ]
    );
    check!(
        "smoothstep_centered",
        10,
        smoothstep_centered,
        6.0,
        [
            (1e-6, 3.5239410399967750481e-6),
            (0.1, 0.31390797858458830155),
            (0.3, 0.4984208794508328953)
        ]
    );
    check!(
        "smoothstep_centered",
        20,
        smoothstep_centered,
        10.0,
        [
            (1e-6, 5.014827504656127774e-6),
            (0.1, 0.39794136871059180684),
            (0.3, 0.49998664041826540458)
        ]
    );
    // Odd, and the reflection S(t) + S(1 - t) = 1 holds exactly at the fold.
    for x in [0.0, 0.125, 0.375, 0.5] {
        let (a, b) = (
            V::splat(x).smoothstep_centered::<7>(),
            V::splat(-x).smoothstep_centered::<7>(),
        );
        assert_eq!(a.extract::<0>(), -b.extract::<0>(), "odd at {x}");
    }
    assert_eq!(V::splat(0.5).smoothstep::<9>(None).extract::<0>(), 0.5);
    assert_eq!(V::splat(1.0).smoothstep::<9>(None).extract::<0>(), 1.0);
    assert_eq!(V::splat(0.5).smoothstep_centered::<9>().extract::<0>(), 0.5);
}

/// The f32 forms against the f64 forms (the same f32 input widened exactly), up to
/// order 10, the highest single precision supports: its coefficients just fit f32's
/// exact integer range there.
#[test]
fn smoothstep_high_order_f32() {
    macro_rules! check {
        ($n:literal, $tol:expr) => {
            for x in [0.05f32, 0.3, 0.45, 0.575, 0.9] {
                let got = Vector::<f32>::splat(x).smoothstep::<$n>(None).extract::<0>();
                let want = Vector::<f64>::splat(x as f64).smoothstep::<$n>(None).extract::<0>();
                let ulp = ((got as f64 - want).abs() / (want.abs() * f32::EPSILON as f64));
                assert!(ulp <= $tol, "smoothstep<{}>({x}) = {got}, want {want} ({ulp} ulp)", $n);

                let c = x - 0.5;
                let got = Vector::<f32>::splat(c).smoothstep_centered::<$n>().extract::<0>();
                let want = Vector::<f64>::splat(c as f64).smoothstep_centered::<$n>().extract::<0>();
                let ulp = ((got as f64 - want).abs() / (want.abs() * f32::EPSILON as f64));
                assert!(ulp <= $tol, "smoothstep_centered<{}>({c}) = {got}, want {want} ({ulp} ulp)", $n);
            }
        };
    }
    check!(6, 4.0);
    check!(10, 6.0);
}

/// `inverse_smoothstep` at high order against mpmath roots of `S(t) = y` at the binary `y`
/// (bisection to 45 digits), in ulp of the root.
#[test]
fn inverse_smoothstep_high_order_accuracy() {
    type V = Vector<f64>;
    macro_rules! check {
        ($n:literal, $tol:expr, [$(($y:expr, $want:expr)),* $(,)?]) => {$(
            let got = V::splat($y).inverse_smoothstep::<$n>(None).extract::<0>();
            let ulps = (got - $want).abs() / ($want * f64::EPSILON);
            assert!(ulps <= $tol, "inverse_smoothstep<{}>({}) = {got}, want {} ({ulps} ulp)", $n, $y, $want);
        )*};
    }
    check!(
        6,
        8.0,
        [
            (1e-30, 3.5966163960261295434e-6),
            (0.01, 0.19397672057857813806),
            (0.3, 0.42318027775467585366),
            (0.7, 0.57681972224532412323),
            (0.99, 0.80602327942142182845)
        ]
    );
    check!(
        10,
        8.0,
        [
            (1e-30, 0.00031882799608401085135),
            (0.01, 0.2539530795145170334),
            (0.3, 0.44084258179591082746),
            (0.7, 0.55915741820408915466),
            (0.99, 0.74604692048548293675)
        ]
    );
    check!(
        20,
        8.0,
        [
            (1e-30, 0.0091557606477885053358),
            (0.01, 0.3211064089591568914),
            (0.3, 0.45835525531645576872),
            (0.7, 0.54164474468354421865),
            (0.99, 0.67889359104084308525)
        ]
    );
}
