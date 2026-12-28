//! End-to-end checks ported from the original `hyperdual` crate's doctests:
//! forward-mode gradients of a multivariate function, evaluated SIMD-parallel
//! through a Thermite vector.

use thermite::math::{CoreMath, RealMath, SpatialMath, TranscendentalMath};
use thermite::prelude::*;
use thermite::vector::ops::{MulAddExt, Square};
use thermite_dual::{AutoDiff, Dual};

/// Inner vector: the 1-lane scalar `f64` backend (no target features needed).
type V = Vector<f64>;
/// Dual carrying a value + 2 partials (df/dx, df/dy).
type D = Dual<V, 2>;

fn close(a: f64, b: f64, eps: f64) -> bool {
    let d = a - b;
    let d = if d < 0.0 { -d } else { d };
    d < eps
}

// A function generic over any float/math vector, which is the whole point of Thermite.
fn gaussian<W: FloatVector + TranscendentalMath>(v: W) -> W {
    (-(v * v)).exp()
}

#[test]
fn autodiff_generic_math_function() {
    // `gaussian` is generic over any FloatVector + TranscendentalMath. AutoDiff infers and
    // instantiates it at W = Dual<Vector<f64>, 1> directly from the input array, with no
    // turbofish or closure wrapper needed.
    let r = gaussian.ad([V::splat(0.5)]);

    let x = 0.5_f64;
    let g = (-(x * x)).exp();
    assert!(close(r.re.extract::<0>(), g, 1e-12));
    // d/dx exp(-x^2) = -2x exp(-x^2)
    assert!(close(r.dual[0].extract::<0>(), -2.0 * x * g, 1e-12));

    // A multi-arg generic also works: gaussian-like product over two seeded variables.
    fn prod<W: FloatVector + TranscendentalMath>(a: W, b: W) -> W {
        (a * b).exp()
    }
    let r2 = prod.ad([V::splat(1.5), V::splat(2.0)]);
    let (a, b) = (1.5_f64, 2.0_f64);
    let p = (a * b).exp();
    assert!(close(r2.re.extract::<0>(), p, 1e-9));
    // d/da exp(ab) = b exp(ab); d/db = a exp(ab)
    assert!(close(r2.dual[0].extract::<0>(), b * p, 1e-9));
    assert!(close(r2.dual[1].extract::<0>(), a * p, 1e-9));
}

#[test]
fn autodiff_trait_matches_manual_seeding() {
    type D3 = Dual<V, 3>;

    // A closure of three variables over the SIMD-capable inner type (V = Vector<f64>).
    let f = |x: D3, y: D3, z: D3| x * x + y * z;

    let inputs = [V::splat(2.0), V::splat(3.0), V::splat(4.0)];

    // Trait entry point: seeds each input as an independent variable and evaluates.
    let auto = f.ad(inputs);

    // Manual equivalent.
    let manual = f(
        D3::variable(inputs[0], 0),
        D3::variable(inputs[1], 1),
        D3::variable(inputs[2], 2),
    );

    assert!(close(auto.re.extract::<0>(), manual.re.extract::<0>(), 1e-15));
    for i in 0..3 {
        assert!(close(auto.dual[i].extract::<0>(), manual.dual[i].extract::<0>(), 1e-15));
    }

    // f = x^2 + y*z at (2,3,4): value 16, gradient [2x, z, y] = [4, 4, 3].
    assert!(close(auto.re.extract::<0>(), 16.0, 1e-12));
    assert!(close(auto.dual[0].extract::<0>(), 4.0, 1e-12));
    assert!(close(auto.dual[1].extract::<0>(), 4.0, 1e-12));
    assert!(close(auto.dual[2].extract::<0>(), 3.0, 1e-12));
}

#[test]
fn multivariate_gradient() {
    // f(x, y) = x*x + sin(x*y) + y^3, evaluated at (4, 5).
    // Seed x as variable 0 and y as variable 1.
    let x = D::variable(V::splat(4.0), 0);
    let y = D::variable(V::splat(5.0), 1);

    let f = x * x + (x * y).sin() + y.powi(3);

    let value = f.re.extract::<0>();
    let dfdx = f.dual[0].extract::<0>();
    let dfdy = f.dual[1].extract::<0>();

    // Reference values from the original hyperdual crate.
    assert!(close(value, 141.91294525072763, 1e-10), "f(4,5) = {value}");
    assert!(close(dfdx, 10.04041030906696, 1e-10), "df/dx = {dfdx}");
    assert!(close(dfdy, 76.63232824725357, 1e-10), "df/dy = {dfdy}");
}

#[test]
fn univariate_sqrt_derivative() {
    // d/dx sqrt(x) at x = 4 is 1/(2*sqrt(4)) = 0.25.
    let x = D::variable(V::splat(4.0), 0);
    let r = x.sqrt() + D::constant(V::ONE);

    assert!(close(r.re.extract::<0>(), 3.0, 1e-12)); // sqrt(4) + 1
    assert!(close(r.dual[0].extract::<0>(), 0.25, 1e-12));
    assert!(close(r.dual[1].extract::<0>(), 0.0, 1e-12)); // no dependence on var 1
}

#[test]
fn exp_ln_roundtrip_and_chain() {
    // d/dx exp(x) = exp(x); d/dx ln(x) = 1/x.
    let x = D::variable(V::splat(2.0), 0);

    let e = x.exp();
    assert!(close(e.re.extract::<0>(), 2.0_f64.exp(), 1e-9));
    assert!(close(e.dual[0].extract::<0>(), 2.0_f64.exp(), 1e-9));

    let l = x.ln();
    assert!(close(l.re.extract::<0>(), 2.0_f64.ln(), 1e-12));
    assert!(close(l.dual[0].extract::<0>(), 0.5, 1e-12));
}

#[test]
fn product_and_quotient_rules() {
    // h(x) = x / (x + 1) at x = 3; h'(x) = 1/(x+1)^2 = 1/16.
    let x = D::variable(V::splat(3.0), 0);
    let h = x / (x + D::constant(V::ONE));

    assert!(close(h.re.extract::<0>(), 0.75, 1e-12));
    assert!(close(h.dual[0].extract::<0>(), 1.0 / 16.0, 1e-12));
}

#[test]
fn powi_and_chain() {
    // f(x) = sin(x^2); f'(x) = 2x cos(x^2), at x = 1.3 (exercises powi + chain).
    let xi = 1.3_f64;
    let x = D::variable(V::splat(xi), 0);
    let f = x.powi(2).sin();

    assert!(close(f.re.extract::<0>(), (xi * xi).sin(), 1e-9));
    assert!(close(f.dual[0].extract::<0>(), 2.0 * xi * (xi * xi).cos(), 1e-9));
}

#[test]
fn lowered_square_scale_clamp_fract() {
    // square: (x^2)' = 2x, at x = 3 -> 9, 6
    let sq = D::variable(V::splat(3.0), 0).square();
    assert!(close(sq.re.extract::<0>(), 9.0, 1e-12));
    assert!(close(sq.dual[0].extract::<0>(), 6.0, 1e-12));

    // scale by a constant element (3): 3x -> value 15, derivative 3
    let s = D::variable(V::splat(5.0), 0).scale(Dual::<f64, 2>::constant(3.0));
    assert!(close(s.re.extract::<0>(), 15.0, 1e-12));
    assert!(close(s.dual[0].extract::<0>(), 3.0, 1e-12));

    // scale by a *dual* element exercises the product rule:
    // x=5 (dx/dv0=1), factor=3 (df/dv0=2) -> (xf)' wrt v0 = x*f' + x'*f = 5*2 + 1*3 = 13
    let sd = D::variable(V::splat(5.0), 0).scale(Dual::<f64, 2>::new(3.0, [2.0, 0.0]));
    assert!(close(sd.re.extract::<0>(), 15.0, 1e-12));
    assert!(close(sd.dual[0].extract::<0>(), 13.0, 1e-12));

    // clamp: in-range keeps value + derivative, out-of-range takes the (constant) bound
    let lo = D::constant(V::splat(0.0));
    let hi = D::constant(V::splat(3.0));
    let inside = D::variable(V::splat(2.0), 0).clamp(lo, hi);
    assert!(close(inside.re.extract::<0>(), 2.0, 1e-12));
    assert!(close(inside.dual[0].extract::<0>(), 1.0, 1e-12));
    let above = D::variable(V::splat(5.0), 0).clamp(lo, hi);
    assert!(close(above.re.extract::<0>(), 3.0, 1e-12));
    assert!(close(above.dual[0].extract::<0>(), 0.0, 1e-12)); // pinned to constant hi

    // fract: fract(2.7) = 0.7, derivative 1
    let f = D::variable(V::splat(2.7), 0).fract();
    assert!(close(f.re.extract::<0>(), 0.7, 1e-9));
    assert!(close(f.dual[0].extract::<0>(), 1.0, 1e-12));
}

#[test]
fn tan_dedicated_override() {
    // d/dx tan(x) = 1 + tan(x)^2 = sec^2(x), at x = 0.7.
    let xi = 0.7_f64;
    let x = D::variable(V::splat(xi), 0);
    let t = x.tan();

    let tv = xi.tan();
    assert!(close(t.re.extract::<0>(), tv, 1e-12));
    assert!(close(t.dual[0].extract::<0>(), 1.0 + tv * tv, 1e-12));
}

#[test]
fn fma_variants_value_and_derivative() {
    // Validate each fused variant's primal AND derivative against the naive form,
    // with a = x (var), b = x, c = const, at x = 3.
    let x = D::variable(V::splat(3.0), 0);
    let c = D::constant(V::splat(2.0));
    let xv = 3.0_f64;

    // mul_add: x*x + 2  => 11, d = 2x = 6
    let r = x.mul_add(x, c);
    assert!(close(r.re.extract::<0>(), xv * xv + 2.0, 1e-12));
    assert!(close(r.dual[0].extract::<0>(), 2.0 * xv, 1e-12));

    // mul_sub: x*x - 2  => 7, d = 2x = 6
    let r = x.mul_sub(x, c);
    assert!(close(r.re.extract::<0>(), xv * xv - 2.0, 1e-12));
    assert!(close(r.dual[0].extract::<0>(), 2.0 * xv, 1e-12));

    // nmul_add: -(x*x) + 2  => -7, d = -2x = -6
    let r = x.nmul_add(x, c);
    assert!(close(r.re.extract::<0>(), -(xv * xv) + 2.0, 1e-12));
    assert!(close(r.dual[0].extract::<0>(), -2.0 * xv, 1e-12));

    // nmul_sub: -(x*x) - 2  => -11, d = -2x = -6
    let r = x.nmul_sub(x, c);
    assert!(close(r.re.extract::<0>(), -(xv * xv) - 2.0, 1e-12));
    assert!(close(r.dual[0].extract::<0>(), -2.0 * xv, 1e-12));

    // estimating variants must agree with the exact ones here
    assert!(close(x.mul_adde(x, c).dual[0].extract::<0>(), 2.0 * xv, 1e-12));
    assert!(close(x.nmul_sube(x, c).dual[0].extract::<0>(), -2.0 * xv, 1e-12));
}

#[test]
fn hypot_gradient() {
    // h = hypot(x, y) at (3, 4) = 5; dh/dx = x/h = 0.6, dh/dy = y/h = 0.8.
    let x = D::variable(V::splat(3.0), 0);
    let y = D::variable(V::splat(4.0), 1);
    let h = x.hypot(y);

    assert!(close(h.re.extract::<0>(), 5.0, 1e-9));
    assert!(close(h.dual[0].extract::<0>(), 0.6, 1e-9));
    assert!(close(h.dual[1].extract::<0>(), 0.8, 1e-9));
}

/// Points where a slope is infinite, or where the real-valued form takes a limit by a select.
#[test]
fn limit_point_gradients() {
    let var = |x: f64, i: usize| D::variable(V::splat(x), i);
    let grad = |d: D| [d.dual[0].extract::<0>(), d.dual[1].extract::<0>()];

    // A constant on a singular point has no gradient.
    for d in [D::ONE.asin(), D::ONE.acosh(), D::ZERO.ln(), D::ZERO.cbrt(), D::ZERO.nth_root(5)] {
        assert_eq!(grad(d), [0.0, 0.0]);
    }

    // Ties share the weight.
    assert_eq!(grad(var(1.0, 0).logaddexp(var(1.0, 1))), [0.5, 0.5]);
    let s = grad(D::logsumexp_n([var(1.0, 0), var(1.0, 1), D::constant(V::NEG_INFINITY)]));
    assert!(close(s[0], 0.5, 1e-15) && close(s[1], 0.5, 1e-15));
    let m = grad(var(2.0, 0).logmean(var(2.0, 1)));
    assert!(close(m[0], 0.5, 1e-15) && close(m[1], 0.5, 1e-15));

    // x^0 = 1, and d/dy 0^y = 0 for y > 0 with a constant base.
    assert_eq!(grad(var(0.0, 0).powf(D::constant(V::ZERO))), [0.0, 0.0]);
    assert_eq!(grad(D::ZERO.powf(var(0.5, 1))), [0.0, 0.0]);

    // d expm1(-40) = e^-40, and d tanh(20) = 4 e^-40 to first order.
    let e = (-40.0f64).exp();
    assert!(close(grad(var(-40.0, 0).exp_m1())[0] / e, 1.0, 1e-13));
    assert!(close(grad(var(20.0, 0).tanh())[0] / (4.0 * e), 1.0, 1e-13));

    // d/dx atan2(y, x) = -y/(x^2 + y^2), and d/dy = x/(x^2 + y^2).
    let g = grad(var(1e-200, 0).atan2(var(1e-200, 1)));
    assert!(close(g[0] / 5e199, 1.0, 1e-13) && close(g[1] / -5e199, 1.0, 1e-13));
}

/// A stationary exponent still carries its second derivative: `f(t) = x^(t^2)` has
/// `f''(0) = 2 ln x`.
#[test]
fn stationary_exponent_on_a_nested_dual() {
    type D1 = Dual<V, 1>;
    type D2 = Dual<D1, 1>;

    let t = D2::variable(D1::variable(V::ZERO, 0), 0);
    let f = D2::constant(D1::constant(V::splat(3.0))).powf(t * t);
    assert!(close(f.dual[0].dual[0].extract::<0>(), 2.0 * 3.0f64.ln(), 1e-12));
}

/// The max/select and mask work inside the log-domain sum/difference must not sever the
/// dual part.
#[test]
fn log_domain_gradients() {
    // d/dx_i logsumexp = softmax_i, so the partials sum to 1.
    let (a, b) = (0.5_f64, 2.0_f64);
    let x = D::variable(V::splat(a), 0);
    let y = D::variable(V::splat(b), 1);

    let s = D::logsumexp_n([x, y, D::constant(V::splat(-1.0))]);
    let total = (a.exp() + b.exp() + (-1.0f64).exp()).ln();

    assert!(close(s.re.extract::<0>(), total, 1e-12));
    assert!(close(s.dual[0].extract::<0>(), (a - total).exp(), 1e-12));
    assert!(close(s.dual[1].extract::<0>(), (b - total).exp(), 1e-12));

    // ln(e^b - e^a): d/db = e^b/(e^b - e^a), d/da = -e^a/(e^b - e^a).
    let d = y.logsubexp(x);
    let denom = b.exp() - a.exp();

    assert!(close(d.re.extract::<0>(), denom.ln(), 1e-12));
    assert!(close(d.dual[1].extract::<0>(), b.exp() / denom, 1e-9));
    assert!(close(d.dual[0].extract::<0>(), -a.exp() / denom, 1e-9));
}

#[test]
fn inverse_smoothstep_implicit_derivative() {
    // N=3 inverse_smoothstep runs a Newton loop internally, so the Dual override must
    // round-trip (inverse(smoothstep(x)) == x) and give the implicit-function-theorem
    // derivative d/dy inverse(y) = 1 / smoothstep'(x), NOT a value from differentiating
    // through Newton.
    let x0 = 0.3_f64;
    let y0 = V::splat(x0).smoothstep::<3>(None).extract::<0>();

    let y = D::variable(V::splat(y0), 0);
    let t = y.inverse_smoothstep::<3>(None);

    assert!(close(t.re.extract::<0>(), x0, 1e-6)); // round-trip

    let sd = V::splat(x0).smoothstep_derivative::<3>(None).extract::<0>();
    assert!(close(t.dual[0].extract::<0>(), 1.0 / sd, 1e-6));
}

#[test]
fn nth_root_override() {
    // d/dx x^(1/3) = 1/(3 x^(2/3)), at x = 8: value 2, deriv 1/(3*4) = 1/12.
    let x = D::variable(V::splat(8.0), 0);
    let r = x.nth_root_n::<3>();

    assert!(close(r.re.extract::<0>(), 2.0, 1e-9));
    assert!(close(r.dual[0].extract::<0>(), 1.0 / 12.0, 1e-9));
}

#[test]
fn hypot_gradient_at_origin_is_finite() {
    // ||v|| is not differentiable at the origin: h = 0 -> 1/h = inf, dotted with a
    // zero numerator -> NaN. The guard must pin the gradient to a finite 0 instead.
    let x = D::variable(V::splat(0.0), 0);
    let y = D::variable(V::splat(0.0), 1);
    let h = x.hypot(y);

    assert!(close(h.re.extract::<0>(), 0.0, 1e-12));
    for k in 0..2 {
        let d = h.dual[k].extract::<0>();
        assert!(!d.is_nan(), "hypot gradient at origin was NaN (k={k})");
        assert!(close(d, 0.0, 1e-12), "hypot gradient at origin = {d}");
    }
}

/// The slice-taking `hypot_s`/`inv_hypot_s` are a second implementation of the analytic
/// gradient, so both of the const form's properties have to be pinned on them separately:
/// the ordinary gradient, and the origin guard.
///
/// Without the override these route through the trait default, which is a dual square, a
/// dual sum and a dual sqrt, correct away from the origin and `0/0` at it.
#[test]
fn slice_hypot_gradient_matches_the_const_form() {
    let x = D::variable(V::splat(3.0), 0);
    let y = D::variable(V::splat(4.0), 1);

    // h = 5; dh/dx = x/h = 0.6, dh/dy = y/h = 0.8.
    let h = D::hypot_s(&[x, y]);
    assert!(close(h.re.extract::<0>(), 5.0, 1e-12));
    assert!(close(h.dual[0].extract::<0>(), 0.6, 1e-12));
    assert!(close(h.dual[1].extract::<0>(), 0.8, 1e-12));

    // ih = 1/5; d(1/h)/dx = -x/h^3 = -3/125, and -4/125 for y.
    let ih = D::inv_hypot_s(&[x, y]);
    assert!(close(ih.re.extract::<0>(), 0.2, 1e-12));
    assert!(close(ih.dual[0].extract::<0>(), -3.0 / 125.0, 1e-12));
    assert!(close(ih.dual[1].extract::<0>(), -4.0 / 125.0, 1e-12));

    // Agreement with the const form it mirrors, at a length the const form can also take.
    let hn = D::hypot_n([x, y]);
    assert!(close(h.re.extract::<0>(), hn.re.extract::<0>(), 1e-15));
    for k in 0..2 {
        assert!(close(h.dual[k].extract::<0>(), hn.dual[k].extract::<0>(), 1e-15));
    }

    // N = 2 recip-scaled fallback must propagate NaN in either slot (not drop [NaN, 1.0]),
    // while keeping hypot(+-inf, NaN) = +inf (and inv_hypot = 0.0).
    let nan = D::constant(V::splat(f64::NAN));
    let one = D::constant(V::splat(1.0));
    let inf = D::constant(V::splat(f64::INFINITY));
    assert!(D::hypot_n([nan, one]).re.extract::<0>().is_nan());
    assert!(D::hypot_n([one, nan]).re.extract::<0>().is_nan());
    assert!(D::inv_hypot_n([nan, one]).re.extract::<0>().is_nan());
    assert!(D::inv_hypot_n([one, nan]).re.extract::<0>().is_nan());
    assert_eq!(D::hypot_n([inf, nan]).re.extract::<0>(), f64::INFINITY);
    assert_eq!(D::hypot_n([nan, inf]).re.extract::<0>(), f64::INFINITY);
    assert_eq!(D::inv_hypot_n([inf, nan]).re.extract::<0>(), 0.0);
    assert_eq!(D::inv_hypot_n([nan, inf]).re.extract::<0>(), 0.0);
}

#[test]
fn slice_hypot_gradient_at_origin_is_finite() {
    let x = D::variable(V::splat(0.0), 0);
    let y = D::variable(V::splat(0.0), 1);

    let h = D::hypot_s(&[x, y]);
    assert!(close(h.re.extract::<0>(), 0.0, 1e-12));

    let ih = D::inv_hypot_s(&[x, y]);
    assert!(
        ih.re.extract::<0>().is_infinite(),
        "1/0 is the norm's inverse at the origin"
    );

    for k in 0..2 {
        let d = h.dual[k].extract::<0>();
        assert!(!d.is_nan(), "hypot_s gradient at origin was NaN (k={k})");
        assert!(close(d, 0.0, 1e-12), "hypot_s gradient at origin = {d}");

        let d = ih.dual[k].extract::<0>();
        assert!(!d.is_nan(), "inv_hypot_s gradient at origin was NaN (k={k})");
        assert!(close(d, 0.0, 1e-12), "inv_hypot_s gradient at origin = {d}");
    }
}

/// Longer than any const form here, and the gradient is still the analytic one: for `n`
/// equal components `v`, `||v|| = v sqrt(n)` and each partial is `1/sqrt(n)`.
#[test]
fn slice_hypot_gradient_over_a_long_slice() {
    let vars = [D::variable(V::splat(2.0), 0), D::variable(V::splat(2.0), 1)];

    for n in [3usize, 8, 9, 65] {
        let arr: Vec<D> = (0..n).map(|i| vars[i % 2]).collect();
        let h = D::hypot_s(&arr);

        let want = 2.0 * (n as f64).sqrt();
        assert!(close(h.re.extract::<0>(), want, 1e-12), "n = {n}");

        // Each variable appears in ceil(n/2) or floor(n/2) terms, and every term is 2, so
        // d||v||/dx_k = (count_k * 2) / ||v||.
        for k in 0..2 {
            let count = (n + 1 - k) / 2;
            let want = (count as f64 * 2.0) / (2.0 * (n as f64).sqrt());
            let got = h.dual[k].extract::<0>();
            assert!(close(got, want, 1e-12), "n = {n}, k = {k}: {got} vs {want}");
        }
    }
}

/// The value of a dual slice norm is the inner vector's own `hypot_s` / `inv_hypot_s`, bit for
/// bit, at every length and scale.
#[test]
fn slice_hypot_value_is_the_plain_one() {
    // Mantissas with no pattern to them, over exponents where the unscaled squares overflow,
    // underflow and stay in range.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        1.0 + (state >> 12) as f64 * f64::EPSILON
    };

    for exp in [-1040, -600, -1, 0, 3, 600, 1020] {
        // In two exact halves, since `2^1040` has no `f64`.
        let (lo, hi) = (2f64.powi(exp / 2), 2f64.powi(exp - exp / 2));
        for n in 1..=9usize {
            for _ in 0..50 {
                let re: Vec<V> = (0..n).map(|_| V::splat(next() * lo * hi)).collect();
                let duals: Vec<D> = re.iter().map(|&x| D::variable(x, 0)).collect();

                let (got, want) = (D::hypot_s(&duals).re.extract::<0>(), V::hypot_s(&re).extract::<0>());
                assert_eq!(got.to_bits(), want.to_bits(), "hypot_s {re:?}: {got:e} vs {want:e}");

                let (got, want) = (D::inv_hypot_s(&duals).re.extract::<0>(), V::inv_hypot_s(&re).extract::<0>());
                assert_eq!(got.to_bits(), want.to_bits(), "inv_hypot_s {re:?}: {got:e} vs {want:e}");
            }
        }
    }
}

#[test]
fn abs_derivative_sign() {
    // d/dx |x| = sign(x): +1 for x>0, -1 for x<0.
    let xp = D::variable(V::splat(2.5), 0).abs();
    let xn = D::variable(V::splat(-2.5), 0).abs();

    assert!(close(xp.re.extract::<0>(), 2.5, 1e-12));
    assert!(close(xp.dual[0].extract::<0>(), 1.0, 1e-12));
    assert!(close(xn.re.extract::<0>(), 2.5, 1e-12));
    assert!(close(xn.dual[0].extract::<0>(), -1.0, 1e-12));
}

#[test]
fn inverse_trig_hyperbolic_derivatives() {
    // asin'(x)=1/sqrt(1-x^2), acos'(x)=-1/sqrt(1-x^2) at x=0.5.
    let x = D::variable(V::splat(0.5), 0);
    let d_as = x.asin().dual[0].extract::<0>();
    let d_ac = x.acos().dual[0].extract::<0>();
    let inv = 1.0 / (1.0_f64 - 0.25).sqrt();
    assert!(close(d_as, inv, 1e-7), "asin' = {d_as}");
    assert!(close(d_ac, -inv, 1e-7), "acos' = {d_ac}");

    // asinh'(x)=1/sqrt(x^2+1) at x=0.5; acosh'(x)=1/sqrt(x^2-1) at x=2.
    let d_ash = D::variable(V::splat(0.5), 0).asinh().dual[0].extract::<0>();
    assert!(close(d_ash, 1.0 / (0.25_f64 + 1.0).sqrt(), 1e-7), "asinh' = {d_ash}");
    let d_ach = D::variable(V::splat(2.0), 0).acosh().dual[0].extract::<0>();
    assert!(close(d_ach, 1.0 / (4.0_f64 - 1.0).sqrt(), 1e-7), "acosh' = {d_ach}");
}

#[test]
fn mix_and_lerp() {
    // mix(t) = a*(1-t) + b*t. Differentiate wrt t at t=0.25 with a=2, b=10:
    // value = 2*0.75 + 10*0.25 = 4; d/dt = b - a = 8.
    let t = D::variable(V::splat(0.25), 0);
    let a = D::constant(V::splat(2.0));
    let b = D::constant(V::splat(10.0));

    let m = t.mix(a, b);
    assert!(close(m.re.extract::<0>(), 4.0, 1e-12));
    assert!(close(m.dual[0].extract::<0>(), 8.0, 1e-12));

    // `lerp` is a trait default that lowers to `mix`, so Dual has to reach it too.
    let l = t.lerp(a, b);
    assert!(close(l.re.extract::<0>(), 4.0, 1e-12));
    assert!(close(l.dual[0].extract::<0>(), 8.0, 1e-12));
}

/// The value part rounds as the plain `mix` does, and the partials with respect to `t`, `a` and
/// `b` are `b - a`, `1 - t` and `t`, at inputs where the lerp forms round differently.
#[test]
fn mix_value_matches_plain() {
    type D3 = Dual<V, 3>;
    for (t, a, b) in [(0.4, 0.1, 0.8), (0.3, -1.7, 2.9e3), (1.0 / 3.0, 0.7, 0.1), (0.0, 5.5, -2.0), (1.0, 5.5, -2.0)] {
        let (tv, av, bv) = (V::splat(t), V::splat(a), V::splat(b));
        let m = D3::variable(tv, 0).mix(D3::variable(av, 1), D3::variable(bv, 2));
        let plain = tv.mix(av, bv).extract::<0>();
        assert_eq!(m.re.extract::<0>().to_bits(), plain.to_bits(), "value at ({t}, {a}, {b})");
        let want = [b - a, 1.0 - t, t];
        for (i, w) in want.iter().enumerate() {
            let g = m.dual[i].extract::<0>();
            assert!(close(g, *w, 1e-12 * w.abs().max(1.0)), "d{i} at ({t}, {a}, {b}): {g} vs {w}");
        }
    }
}

#[test]
fn powf_constant_exponent_negative_base() {
    // f(x) = x^2 written via powf with a *constant* exponent, at x = -2.
    // Value (-2)^2 = 4, derivative 2x = -4. ln(x) is NaN for x<0, but a constant
    // exponent must not let that NaN poison d/dx.
    let x = D::variable(V::splat(-2.0), 0);
    let r = x.powf(D::constant(V::splat(2.0)));

    assert!(close(r.re.extract::<0>(), 4.0, 1e-9));
    let d = r.dual[0].extract::<0>();
    assert!(!d.is_nan(), "powf d/dx was NaN-poisoned");
    assert!(close(d, -4.0, 1e-9), "d/dx = {d}");
}

#[test]
fn log2_log10_derivatives() {
    // d/dx log2(x) = 1/(x ln2); d/dx log10(x) = 1/(x ln10), at x = 8.
    let x = D::variable(V::splat(8.0), 0);

    let l2 = x.log2();
    assert!(close(l2.re.extract::<0>(), 3.0, 1e-12)); // log2(8)
    assert!(close(l2.dual[0].extract::<0>(), 1.0 / (8.0 * 2.0_f64.ln()), 1e-12));

    let l10 = x.log10();
    assert!(close(l10.re.extract::<0>(), 8.0_f64.log10(), 1e-12));
    assert!(close(l10.dual[0].extract::<0>(), 1.0 / (8.0 * 10.0_f64.ln()), 1e-12));
}

#[test]
fn masked_variants_select_and_propagate() {
    // The `_c`/`_m`/`_z` masked ops must blend value AND derivative per the mask.
    // Use a 1-lane mask that is all-true / all-false.
    let x = D::variable(V::splat(4.0), 0); // sqrt -> 2, d = 0.25
    let all = x.re.cmp_gt(V::splat(0.0)); // true
    let none = x.re.cmp_lt(V::splat(0.0)); // false

    // sqrt_c: where true -> sqrt(x); where false -> self.
    let on = x.sqrt_c(all);
    assert!(close(on.re.extract::<0>(), 2.0, 1e-12));
    assert!(close(on.dual[0].extract::<0>(), 0.25, 1e-12));
    let off = x.sqrt_c(none);
    assert!(close(off.re.extract::<0>(), 4.0, 1e-12)); // unchanged self
    assert!(close(off.dual[0].extract::<0>(), 1.0, 1e-12)); // self derivative

    // sqrt_z: where false -> zero (value and derivative).
    let z = x.sqrt_z(none);
    assert!(close(z.re.extract::<0>(), 0.0, 1e-12));
    assert!(close(z.dual[0].extract::<0>(), 0.0, 1e-12));

    // binary masked: min_c with a smaller other.
    let other = D::constant(V::splat(1.0));
    let mn = x.min_c(all, other); // 1 < 4 -> takes other (constant, deriv 0)
    assert!(close(mn.re.extract::<0>(), 1.0, 1e-12));
    assert!(close(mn.dual[0].extract::<0>(), 0.0, 1e-12));
}

#[test]
fn log1pmx_carries_its_closed_form_derivative() {
    // d/dx [ln(1 + x) - x] = -x/(1 + x). The override exists so the derivative is taken in
    // that closed form rather than differentiating the primal's cancelling difference.
    fn f<W: FloatVector + TranscendentalMath>(v: W) -> W {
        v.log1pmx()
    }

    // Values from mpmath at 50 digits. They cannot be computed inline as `(1+x).ln() - x`,
    // which is the very form log1pmx replaces: at x = -1e-9 that gives +2.78e-17, the wrong
    // sign and 56 times the magnitude.
    #[rustfmt::skip]
    let rows: [(f64, f64); 8] = [
        (-0.75,  -0.6362943611198906),
        (-0.5,   -0.19314718055994531),
        (-0.25,  -0.03768207245178093),
        (-1e-9,  -5.000000003333333e-19),
        ( 1e-9,  -4.999999996666666e-19),
        ( 0.25,  -0.026856448685790246),
        ( 1.0,   -0.3068528194400547),
        ( 3.0,   -1.6137056388801094),
    ];

    for (x, want) in rows {
        let r = f.ad([V::splat(x)]);
        // The derivative is a plain rational, so f64 evaluates it directly without loss.
        let dwant = -x / (1.0 + x);

        assert!(
            close(r.re.extract::<0>(), want, want.abs() * 1e-14),
            "log1pmx({x}) = {}",
            r.re.extract::<0>()
        );
        assert!(
            close(r.dual[0].extract::<0>(), dwant, 1e-14),
            "d log1pmx({x}) = {}",
            r.dual[0].extract::<0>()
        );
    }

    // At x = 0 both the value and the derivative are exactly zero.
    let r = f.ad([V::splat(0.0)]);
    assert_eq!(r.re.extract::<0>(), 0.0);
    assert_eq!(r.dual[0].extract::<0>(), 0.0);
}

#[test]
fn sinhc_and_cosh_m1_derivatives() {
    // d/dx sinh(x)/x = (cosh(x) - sinhc(x))/x, and 0 at the origin (sinhc is even).
    fn sh<W: FloatVector + TranscendentalMath>(v: W) -> W {
        v.sinhc()
    }
    // d/dx [cosh(x) - 1] = sinh(x). No override for this one: cosh_m1 is the exact
    // composition 2*sinh(x/2)^2, so the chain rule through it already gives
    // 2 * 2*sinh(x/2)*cosh(x/2)*(1/2) = sinh(x). Asserted because it is automatic, not
    // because it is hand-written. If someone later "optimizes" cosh_m1, this catches it.
    fn cm<W: FloatVector + TranscendentalMath>(v: W) -> W {
        v.cosh_m1()
    }

    for &x in &[-3.0, -0.5, 1e-6, 0.5, 1.0, 3.0] {
        let r = sh.ad([V::splat(x)]);
        let want = x.sinh() / x;
        // `(cosh x - sinhc x) / x` cancels at small x (both terms tend to 1), so the oracle is
        // the series there, as for cosh_m1 below: x/3 + x^3/30, next term x^5/840.
        let dwant = if x.abs() < 1e-3 {
            x / 3.0 + x.powi(3) / 30.0
        } else {
            (x.cosh() - want) / x
        };
        assert!(close(r.re.extract::<0>(), want, want.abs() * 1e-13), "sinhc({x})");
        assert!(
            close(r.dual[0].extract::<0>(), dwant, dwant.abs() * 1e-9 + 1e-13),
            "d sinhc({x})"
        );

        let r = cm.ad([V::splat(x)]);
        // `x.cosh() - 1.0` is the very form cosh_m1 replaces (8.9e-5 off at 1e-6), so the
        // oracle has to be the series once x is small.
        let want = if x.abs() < 1e-3 {
            0.5 * x * x + x.powi(4) / 24.0
        } else {
            x.cosh() - 1.0
        };
        assert!(close(r.re.extract::<0>(), want, want.abs() * 1e-13), "cosh_m1({x})");
        assert!(
            close(r.dual[0].extract::<0>(), x.sinh(), x.sinh().abs() * 1e-13),
            "d cosh_m1({x})"
        );
    }

    // At the origin both the value and the derivative are the filled-in limits.
    let r = sh.ad([V::splat(0.0)]);
    assert_eq!(r.re.extract::<0>(), 1.0);
    assert_eq!(r.dual[0].extract::<0>(), 0.0);

    let r = cm.ad([V::splat(0.0)]);
    assert_eq!(r.re.extract::<0>(), 0.0);
    assert_eq!(r.dual[0].extract::<0>(), 0.0);
}

#[test]
fn xlogy_keeps_its_gradient_at_a_zero_first_argument() {
    // x*ln(y) is LINEAR in x, so d/dx is ln(y) at the origin like everywhere else. The
    // trait default guards x == 0 with a select, which is right for the value and would
    // propagate a zero gradient; Dual overrides it for exactly this reason. The gradient
    // at a probability that has reached zero is what a cross-entropy needs.
    fn f<W: FloatVector + TranscendentalMath>(x: W, y: W) -> W {
        x.xlogy(y)
    }

    let r = f.ad([V::splat(0.0), V::splat(4.0)]);
    assert_eq!(r.re.extract::<0>(), 0.0, "the value is still guarded to 0");
    assert!(
        close(r.dual[0].extract::<0>(), 4.0_f64.ln(), 1e-14),
        "d/dx must be ln y, got {}",
        r.dual[0].extract::<0>()
    );
    assert_eq!(r.dual[1].extract::<0>(), 0.0, "d/dy = x/y = 0 at x = 0");

    // Away from the guard both partials are the ordinary ones.
    for &(x, y) in &[(2.0_f64, 3.0_f64), (0.5, 0.25), (1.0, 1.0)] {
        let r = f.ad([V::splat(x), V::splat(y)]);
        assert!(close(r.re.extract::<0>(), x * y.ln(), 1e-13), "xlogy({x},{y})");
        assert!(close(r.dual[0].extract::<0>(), y.ln(), 1e-13), "d/dx xlogy({x},{y})");
        assert!(close(r.dual[1].extract::<0>(), x / y, 1e-13), "d/dy xlogy({x},{y})");
    }

    // xlog1py shifts the second argument: d/dx = ln(1+y), d/dy = x/(1+y).
    fn g<W: FloatVector + TranscendentalMath>(x: W, y: W) -> W {
        x.xlog1py(y)
    }
    let r = g.ad([V::splat(0.0), V::splat(3.0)]);
    assert_eq!(r.re.extract::<0>(), 0.0);
    assert!(
        close(r.dual[0].extract::<0>(), 4.0_f64.ln(), 1e-14),
        "d/dx must be ln(1+y)"
    );

    let r = g.ad([V::splat(2.0), V::splat(3.0)]);
    assert!(close(r.re.extract::<0>(), 2.0 * 4.0_f64.ln(), 1e-13));
    assert!(close(r.dual[0].extract::<0>(), 4.0_f64.ln(), 1e-13));
    assert!(close(r.dual[1].extract::<0>(), 2.0 / 4.0, 1e-13));
}

#[test]
fn harmonic_mean_gradient() {
    // d/dx_k of N/sum(1/x_i) is HM^2 / (N * x_k^2). Worth pinning on Dual specifically
    // because `Dual::min` orders on the real part alone and carries the whole Dual along,
    // so if the min-scaled path ever reached this type, `m` would drag one input's
    // derivative into the result. It must not: composites take the direct form.
    fn hm2<W: FloatVector + CoreMath>(a: W, b: W) -> W {
        W::harmonic_mean_n([a, b])
    }

    for &(a, b) in &[(1.0_f64, 2.0_f64), (3.0, 3.0), (0.25, 8.0), (2.0, 1.0)] {
        let r = hm2.ad([V::splat(a), V::splat(b)]);

        let h = 2.0 / (1.0 / a + 1.0 / b);
        assert!(close(r.re.extract::<0>(), h, 1e-13), "harmonic_mean({a},{b})");

        // dH/da = H^2/(N a^2), likewise for b.
        assert!(
            close(r.dual[0].extract::<0>(), h * h / (2.0 * a * a), 1e-12),
            "dH/da at ({a},{b})"
        );
        assert!(
            close(r.dual[1].extract::<0>(), h * h / (2.0 * b * b), 1e-12),
            "dH/db at ({a},{b})"
        );
    }

    // Equal arguments are exactly the tie case a min-based scaling would have to break, and
    // the gradient there is the clean 1/N each.
    let r = hm2.ad([V::splat(4.0), V::splat(4.0)]);
    assert!(close(r.re.extract::<0>(), 4.0, 1e-14));
    assert!(
        close(r.dual[0].extract::<0>(), 0.5, 1e-14),
        "tied inputs split the gradient evenly"
    );
    assert!(close(r.dual[1].extract::<0>(), 0.5, 1e-14));

    // inv_sum_inv is the same function over N, so its gradient is too.
    fn si2<W: FloatVector + CoreMath>(a: W, b: W) -> W {
        W::inv_sum_inv_n([a, b])
    }
    let (a, b) = (1.0_f64, 3.0_f64);
    let r = si2.ad([V::splat(a), V::splat(b)]);
    let s = 1.0 / (1.0 / a + 1.0 / b);
    assert!(close(r.re.extract::<0>(), s, 1e-14));
    assert!(close(r.dual[0].extract::<0>(), s * s / (a * a), 1e-13));
    assert!(close(r.dual[1].extract::<0>(), s * s / (b * b), 1e-13));
}

#[test]
fn atanhc_derivative() {
    // f(x) = atanh(x)/x, f'(x) = (1/(1-x^2) - f(x))/x, and f'(0) = 0 since f is even.
    fn f<W: FloatVector + TranscendentalMath>(v: W) -> W {
        v.atanhc()
    }

    // (x, atanhc'(x)) from mpmath at 40 digits. Not a truncated series: it converges far
    // too slowly near |x| = 1 to serve as an oracle there.
    #[rustfmt::skip]
    let rows: [(f64, f64); 6] = [
        (-0.9,   -4.030398290962886),
        (-0.5,   -0.4694420893304473),
        (-1e-6,  -6.666666666674666e-07),
        ( 0.25,   0.1800616765387412),
        ( 0.5,    0.4694420893304473),
        ( 0.9,    4.030398290962886),
    ];

    for (x, d) in rows {
        let r = f.ad([V::splat(x)]);

        // The primal is accurate everywhere.
        let v = x.atanh() / x;
        assert!(close(r.re.extract::<0>(), v, v.abs() * 1e-13), "atanhc({x})");

        // The derivative is not, near zero, so the tolerance scales with the loss.
        // Both terms of (1/(1-x^2) - atanhc(x)) tend to 1 and differ by 2x^2/3, so the
        // subtraction loses ~1.5*eps/x^2 in relative terms, a couple of ulp by |x| = 0.2,
        // about 2e-4 at 1e-6. `sinc`'s override has the identical shape and the identical
        // limitation, and fixing either properly wants an `atanhc_m1`-style primitive.
        let cond = (1.5 * f64::EPSILON / (x * x)).max(1e-14);
        assert!(
            close(r.dual[0].extract::<0>(), d, d.abs() * cond),
            "d atanhc({x}): got {} want {d} at conditioning {cond:e}",
            r.dual[0].extract::<0>()
        );
    }

    // The origin: value 1, derivative 0, both filled in rather than 0/0.
    let r = f.ad([V::splat(0.0)]);
    assert_eq!(r.re.extract::<0>(), 1.0);
    assert_eq!(r.dual[0].extract::<0>(), 0.0);
}

/// Second derivative of `sqrt` through `Dual<Dual>` where the argument is stationary.
/// `f = sqrt(g)`, `g = x^2 - 2x + 5`: at x = 1, g = 4, g' = 0, g'' = 2, so f' = 0 and
/// f'' = g'' / (2 sqrt(g)) = 0.5. The zero-tangent guard in `sqrt` must only fire at the
/// singularity (g = 0), not wherever the first-order tangent happens to vanish.
#[test]
fn nested_sqrt_at_a_stationary_argument() {
    type DD = Dual<Dual<V, 1>, 1>;
    let x = DD::variable(Dual::variable(V::splat(1.0), 0), 0);
    let g = x * x - (x + x) + DD::constant(Dual::constant(V::splat(5.0)));
    let f = g.sqrt();
    assert_eq!(f.re.re.extract::<0>(), 2.0);
    assert_eq!(f.dual[0].re.extract::<0>(), 0.0, "f'(1)");
    assert_eq!(f.dual[0].dual[0].extract::<0>(), 0.5, "f''(1)");
}

/// `Dual` as a bag of components: a non-finite tangent is caught even with a finite value,
/// both by `is_finite`/`is_nan` and by the component traits.
#[test]
fn bag_semantics_catch_tangent_only_non_finite() {
    use thermite::math::ErrorNorm;

    let v = |x: f64| V::splat(x);
    let inf = D::new(v(1.0), [v(0.0), v(f64::INFINITY)]);
    let nan = D::new(v(1.0), [v(f64::NAN), v(0.0)]);
    let ok = D::new(v(1.0), [v(2.0), v(-3.0)]);

    // Classification goes by the value (an infinite tangent is finite-classified), and the
    // component traits are the strict check.
    assert!(inf.is_finite().all() && !inf.all_components_finite().all());
    assert!(!inf.is_nan().any());
    assert!(nan.is_nan().all() && nan.any_component_nan().all() && !nan.is_finite().all());
    assert!(ok.is_finite().all() && !ok.is_nan().any());

    // Components in field order. Elementwise ops ignore the product rule.
    assert_eq!(D::COMPONENTS, 3);
    assert_eq!(ok.component(2).extract::<0>(), -3.0);
    let sq = ok.component_mul(ok);
    assert_eq!(
        [sq.re, sq.dual[0], sq.dual[1]].map(|c| c.extract::<0>()),
        [1.0, 4.0, 9.0]
    );
    assert_eq!(ok.component_abs().max_component().extract::<0>(), 3.0);
    assert_eq!(ok.min_component().extract::<0>(), -3.0);
    assert_eq!(ok.sum_components().extract::<0>(), 0.0);

    // Each part against its own scale: a converged value with a large derivative error
    // is not within tolerance.
    let tol = v(1e-3);
    let scale = D::new(v(1.0), [v(1.0), v(1.0)]);
    let err = D::new(v(1e-6), [v(1e-6), v(0.5)]);
    assert!(!err.within(scale, tol).any());
    assert!(err.exceeds(scale, tol).all());
    assert!(D::new(v(1e-6), [v(1e-6), v(1e-4)]).within(scale, tol).all());
    assert_eq!(err.error_ratio(scale).extract::<0>(), 0.5);
}

/// Nested composites flatten: `Dual<Dual<V, 2>, 3>` is a bag of `3 * 4` plain vectors.
#[test]
fn nested_dual_flattens() {
    type DD = Dual<Dual<V, 2>, 3>;
    assert_eq!(DD::COMPONENTS, 12);
    let mut x = DD::splat_components(V::splat(0.0));
    let mut i = 0;
    while i < DD::COMPONENTS {
        x = x.with_component(i, V::splat(i as f64));
        i += 1;
    }
    // Depth first: the value's bag, then each tangent's.
    assert_eq!(x.re.dual[1].extract::<0>(), 2.0);
    assert_eq!(x.dual[0].re.extract::<0>(), 3.0);
    assert_eq!(x.dual[2].dual[1].extract::<0>(), 11.0);
    assert_eq!(x.max_component().extract::<0>(), 11.0);
    assert_eq!(x.sum_components().extract::<0>(), 66.0);
    assert!(!x.with_component(7, V::splat(f64::NAN)).all_components_finite().any());
}

/// `is_finite`, `is_infinite` and `is_nan` partition: exactly one holds for every value.
#[test]
fn classification_partitions() {
    let v = |x: f64| V::splat(x);
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    // (value, tangent) -> expected (finite, infinite, nan)
    for (re, t, want) in [
        (1.0, inf, (true, false, false)),
        (1.0, nan, (false, false, true)),
        (inf, nan, (false, false, true)),
        (inf, 1.0, (false, true, false)),
        (nan, 1.0, (false, false, true)),
        (1.0, 1.0, (true, false, false)),
    ] {
        let d = D::new(v(re), [v(0.0), v(t)]);
        let got = (d.is_finite().all(), d.is_infinite().all(), d.is_nan().all());
        assert_eq!(got, want, "value {re}, tangent {t}");
    }
}

#[test]
fn into_vector_lifts_to_constant_duals() {
    type D = Dual<Vector<f64>, 2>;
    let a: D = 0.5f64.into_vector();
    let b: D = Vector::<f64>::splat(3.0).into_vector();
    assert_eq!((a.re.extract::<0>(), b.re.extract::<0>()), (0.5, 3.0));
    assert!(a.dual.iter().chain(&b.dual).all(|d| d.extract::<0>() == 0.0));
}
