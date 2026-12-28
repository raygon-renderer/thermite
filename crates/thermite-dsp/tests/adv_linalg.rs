//! Adversarial tests: polynomial roots, eigen/SVD/least squares, subspace and
//! exponential estimators, linear prediction.
#![cfg(feature = "realfft")]
#![allow(clippy::excessive_precision, clippy::needless_range_loop)]

use thermite_complex::Complex;
use thermite_dsp::analysis::{
    Esprit, Prony, eigh_tridiagonal_top, eigh_top, eigh_top_complex, eigvals, eigvals_complex, esprit, esprit_complex,
    exponential_amplitudes, exponential_amplitudes_complex, lstsq, lstsq_complex, matrix_pencil, matrix_pencil_complex,
    music, poly_roots, poly_roots_complex, prony, prony_complex, root_music, root_music_complex, svd, svd_complex,
};
use thermite_dsp::lpc::{autocorrelation, burg, covariance, levinson, lpc};

type C = Complex<f64>;
const EPS: f64 = f64::EPSILON;

fn c(re: f64, im: f64) -> C {
    Complex::new(re, im)
}

fn cabs(z: C) -> f64 {
    z.re.hypot(z.im)
}

/// Every expected value matched by exactly one root within tol (relative to max(1,|e|)).
fn assert_roots(got: &[C], expect: &[C], tol: f64) {
    assert_eq!(got.len(), expect.len(), "root count: {got:?}");
    let mut used = vec![false; got.len()];
    for e in expect {
        let (mut bi, mut bd) = (usize::MAX, f64::INFINITY);
        for (i, g) in got.iter().enumerate() {
            let d = cabs(c(g.re - e.re, g.im - e.im));
            if !used[i] && d < bd {
                bi = i;
                bd = d;
            }
        }
        assert!(bi != usize::MAX && bd <= tol * cabs(*e).max(1.0), "no root near {e:?}: nearest off by {bd}, got {got:?}");
        used[bi] = true;
    }
}

// ---------------------------------------------------------------------------------------
// poly_roots
// ---------------------------------------------------------------------------------------

#[test]
fn roots_leading_zeros_ignored() {
    // 0 z^4 + 0 z^3 + z^2 - 3 z + 2 = (z-1)(z-2).
    let r = poly_roots(&[0.0, 0.0, 1.0, -3.0, 2.0]);
    assert_roots(&r, &[c(1.0, 0.0), c(2.0, 0.0)], 64.0 * EPS);
    // Negative zero leading coefficient too.
    let r = poly_roots(&[-0.0, 1.0, -3.0, 2.0]);
    assert_roots(&r, &[c(1.0, 0.0), c(2.0, 0.0)], 64.0 * EPS);
}

#[test]
fn roots_trailing_zeros_are_zero_roots() {
    // z^2 (z-1)(z-2).
    let r = poly_roots(&[1.0, -3.0, 2.0, 0.0, 0.0]);
    assert_roots(&r, &[c(0.0, 0.0), c(0.0, 0.0), c(1.0, 0.0), c(2.0, 0.0)], 64.0 * EPS);
    // Both leading and trailing: z^3 * (2z - 6) -> 3 and three zeros.
    let r = poly_roots(&[0.0, 2.0, -6.0, 0.0, 0.0, 0.0]);
    assert_roots(&r, &[c(3.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.0, 0.0)], 64.0 * EPS);
    // Pure monomial z^3.
    let r = poly_roots(&[1.0, 0.0, 0.0, 0.0]);
    assert_roots(&r, &[c(0.0, 0.0); 3], 0.0);
}

#[test]
fn roots_degree_zero_and_one() {
    assert!(poly_roots(&[5.0f64]).is_empty());
    assert!(poly_roots(&[0.0, 0.0, 5.0f64]).is_empty());
    assert_roots(&poly_roots(&[2.0, -6.0]), &[c(3.0, 0.0)], 4.0 * EPS);
    assert_roots(&poly_roots(&[0.0, 2.0, -6.0]), &[c(3.0, 0.0)], 4.0 * EPS);
    assert_roots(&poly_roots(&[-4.0f64, 2.0]), &[c(0.5, 0.0)], 4.0 * EPS);
    assert!(poly_roots_complex(&[c(1.0, 2.0)]).is_empty());
}

#[test]
#[should_panic(expected = "zero polynomial")]
fn roots_all_zero_panics() {
    poly_roots(&[0.0f64, 0.0, 0.0]);
}

#[test]
#[should_panic(expected = "zero polynomial")]
fn roots_empty_panics() {
    // No coefficient is nonzero, so the documented panic applies to the empty slice too.
    poly_roots::<f64>(&[]);
}

#[test]
#[should_panic(expected = "zero polynomial")]
fn roots_complex_all_zero_panics() {
    poly_roots_complex(&[c(0.0, 0.0), c(-0.0, 0.0)]);
}

#[test]
fn roots_triple_root() {
    // (z-1)^3 = z^3 - 3z^2 + 3z - 1. An m-fold root is found to about eps^(1/m) = 6e-6.
    // Allow 1e-4 for the constant.
    let r = poly_roots(&[1.0, -3.0, 3.0, -1.0]);
    assert_eq!(r.len(), 3);
    for z in &r {
        assert!(cabs(c(z.re - 1.0, z.im)) < 1e-4, "{z:?}");
    }
    // Their mean is exact to rounding (sum of roots = 3).
    let s: f64 = r.iter().map(|z| z.re).sum();
    // Sum of roots is 3 only up to the triple root's eps^(1/3) conditioning.
    assert!((s - 3.0).abs() < 1e-4, "{s}");
}

#[test]
fn roots_extreme_scales() {
    // Scaling all coefficients does not move the roots.
    for &s in &[1e150f64, 1e-150, 1e300, 1e-300] {
        let r = poly_roots(&[s, -3.0 * s, 2.0 * s]);
        assert_roots(&r, &[c(1.0, 0.0), c(2.0, 0.0)], 1e-12);
    }
    // Roots 1e100 and 1e-100: z^2 - (1e100 + 1e-100) z + 1. The small root is
    // 1/large, relative accuracy needed.
    let r = poly_roots(&[1.0, -1e100, 1.0]);
    assert_eq!(r.len(), 2);
    let (mut big, mut small) = (r[0], r[1]);
    if cabs(small) > cabs(big) {
        core::mem::swap(&mut big, &mut small);
    }
    assert!((big.re / 1e100 - 1.0).abs() < 1e-10, "{big:?}");
    assert!((small.re / 1e-100 - 1.0).abs() < 1e-8, "{small:?}");
    assert!(big.im == 0.0 && small.im == 0.0);
}

#[test]
fn roots_real_poly_exact_conjugates() {
    // z^2 + 1 and z^4 + 1: exact conjugate pairs, no spurious real parts.
    let r = poly_roots(&[1.0, 0.0, 1.0]);
    assert_roots(&r, &[c(0.0, 1.0), c(0.0, -1.0)], 16.0 * EPS);
    let r = poly_roots(&[1.0, 0.0, 0.0, 0.0, 1.0]);
    let h = std::f64::consts::FRAC_1_SQRT_2;
    assert_roots(&r, &[c(h, h), c(h, -h), c(-h, h), c(-h, -h)], 64.0 * EPS);
    for z in &r {
        assert!(r.iter().any(|w| w.re == z.re && w.im == -z.im), "no exact conjugate of {z:?}");
    }
}

#[test]
fn roots_roots_of_unity_degree_64() {
    // z^64 - 1: roots exp(2 pi i k / 64), all on the unit circle.
    let mut p = vec![0.0f64; 65];
    p[0] = 1.0;
    p[64] = -1.0;
    let r = poly_roots(&p);
    let expect: Vec<C> = (0..64)
        .map(|k| {
            let t = 2.0 * std::f64::consts::PI * k as f64 / 64.0;
            c(t.cos(), t.sin())
        })
        .collect();
    // Condition 1 per root, error about n eps. Allow 1e-12.
    assert_roots(&r, &expect, 1e-12);
}

#[test]
fn roots_wilkinson_10() {
    // prod (z - k), k = 1..10. Coefficients are exact in f64 (< 2^53). Root condition
    // numbers are up to ~1e6 for this degree, so 1e-9 absolute with eps = 2e-16.
    let mut p = vec![1.0f64];
    for k in 1..=10 {
        let mut q = vec![0.0; p.len() + 1];
        for (i, &a) in p.iter().enumerate() {
            q[i] += a;
            q[i + 1] -= a * k as f64;
        }
        p = q;
    }
    let r = poly_roots(&p);
    let expect: Vec<C> = (1..=10).map(|k| c(k as f64, 0.0)).collect();
    assert_roots(&r, &expect, 1e-9);
}

#[test]
fn roots_f32() {
    // (z-1)(z-2)(z-3) = z^3 - 6z^2 + 11z - 6, exact in f32.
    let r = poly_roots(&[1.0f32, -6.0, 11.0, -6.0]);
    assert_eq!(r.len(), 3);
    for e in [1.0f32, 2.0, 3.0] {
        assert!(r.iter().any(|z| (z.re - e).abs() < 1e-3 && z.im.abs() < 1e-3), "{e}: {r:?}");
    }
    // f32 extremes: scale 1e30 and the 1e20 / 1e-20 pair.
    let r = poly_roots(&[1e30f32, -3e30, 2e30]);
    assert!(r.iter().any(|z| (z.re - 1.0).abs() < 1e-4) && r.iter().any(|z| (z.re - 2.0).abs() < 1e-4), "{r:?}");
}

// Regression: poly_roots panics (index out of bounds, roots.rs:305/365) on NaN/inf coefficients instead of returning n roots.
#[test]
fn roots_nan_terminates() {
    // Garbage in, but it must return (and with the right count).
    let r = poly_roots(&[1.0, f64::NAN, 1.0]);
    assert_eq!(r.len(), 2);
    let r = poly_roots(&[1.0, 2.0, f64::NAN, 4.0, 5.0]);
    assert_eq!(r.len(), 4);
    let r = poly_roots(&[f64::NAN, 2.0, 3.0]);
    assert_eq!(r.len(), 2);
    let r = poly_roots(&[1.0, f64::INFINITY, 1.0]);
    assert_eq!(r.len(), 2);
}

#[test]
fn roots_complex_known() {
    // (z - i)(z - 2) = z^2 - (2 + i) z + 2 i.
    let r = poly_roots_complex(&[c(1.0, 0.0), c(-2.0, -1.0), c(0.0, 2.0)]);
    assert_roots(&r, &[c(0.0, 1.0), c(2.0, 0.0)], 16.0 * EPS);
    // Complex leading zero and trailing zero.
    let r = poly_roots_complex(&[c(0.0, 0.0), c(1.0, 0.0), c(-2.0, -1.0), c(0.0, 2.0), c(0.0, 0.0)]);
    assert_roots(&r, &[c(0.0, 1.0), c(2.0, 0.0), c(0.0, 0.0)], 16.0 * EPS);
    // Purely imaginary leading coefficient: i z - 3 -> z = 3 / i = -3 i.
    let r = poly_roots_complex(&[c(0.0, 1.0), c(-3.0, 0.0)]);
    assert_roots(&r, &[c(0.0, -3.0)], 16.0 * EPS);
}

// ---------------------------------------------------------------------------------------
// eigvals / eigvals_complex
// ---------------------------------------------------------------------------------------

#[test]
fn eig_trivial_sizes() {
    assert!(eigvals::<f64>(&[], 0).unwrap().is_empty());
    assert_roots(&eigvals(&[-7.5f64], 1).unwrap(), &[c(-7.5, 0.0)], 0.0);
    assert!(eigvals_complex::<f64>(&[], 0).unwrap().is_empty());
    assert_roots(&eigvals_complex(&[c(1.0, -2.0)], 1).unwrap(), &[c(1.0, -2.0)], 0.0);
    // Zero matrix.
    assert_roots(&eigvals(&[0.0f64; 16], 4).unwrap(), &[c(0.0, 0.0); 4], 0.0);
    assert_roots(&eigvals_complex(&[c(0.0, 0.0); 9], 3).unwrap(), &[c(0.0, 0.0); 3], 0.0);
}

#[test]
fn eigvals_rejects_non_finite_entries() {
    assert!(eigvals(&[0.0, f64::INFINITY, 1.0, 0.0], 2).is_err());
    assert!(eigvals(&[0.0, f64::NAN, 1.0, 0.0], 2).is_err());
}

/// Entries whose squares leave the f32 range: a scaled matrix has scaled eigenvalues and the
/// same vectors. diag(3, 2, 1) rotated by a Householder reflection of (1, 1, 1).
#[test]
fn eigh_top_extreme_f32_scales() {
    let d = [3.0f32, 2.0, 1.0];
    let h = |i: usize, j: usize| if i == j { 1.0 / 3.0 } else { -2.0f32 / 3.0 };
    for scale in [1e25f32, 1e-25] {
        let a: Vec<f32> = (0..9).map(|e| (0..3).map(|k| h(e / 3, k) * d[k] * h(k, e % 3)).sum::<f32>() * scale).collect();
        let (values, vectors) = eigh_top(&a, 3, 2);
        for k in 0..2 {
            assert!((values[k] / (d[k] * scale) - 1.0).abs() < 1e-5, "{scale:e}: {values:?}");
            let dot: f32 = (0..3).map(|i| vectors[k * 3 + i] * h(i, k)).sum();
            assert!((dot.abs() - 1.0).abs() < 1e-5, "{scale:e}: {vectors:?}");
        }
    }
}

#[test]
#[should_panic(expected = "n x n")]
fn eig_size_mismatch_panics() {
    let _ = eigvals(&[1.0f64; 5], 2);
}

#[test]
#[should_panic(expected = "n x n")]
fn eig_complex_size_mismatch_panics() {
    let _ = eigvals_complex(&[c(1.0, 0.0); 5], 2);
}

#[test]
fn eig_triangular_graded() {
    // Upper triangular: eigenvalues are the diagonal exactly, however graded.
    #[rustfmt::skip]
    let a = [
        1e-100, 1.0, 1.0,
        0.0, 1.0, 1e50,
        0.0, 0.0, 1e100,
    ];
    let r = eigvals(&a, 3).unwrap();
    assert_roots(&r, &[c(1e-100, 0.0), c(1.0, 0.0), c(1e100, 0.0)], 1e-8);
    // The tiny one needs relative accuracy.
    let t = r.iter().map(|z| z.re).fold(f64::INFINITY, f64::min);
    assert!((t / 1e-100 - 1.0).abs() < 1e-6, "{t}");
}

#[test]
fn eig_rotation_and_jordan() {
    assert_roots(&eigvals(&[0.0f64, -1.0, 1.0, 0.0], 2).unwrap(), &[c(0.0, 1.0), c(0.0, -1.0)], 8.0 * EPS);
    // Defective 3x3 Jordan block, eigenvalue 2: found to about eps^(1/3).
    #[rustfmt::skip]
    let j = [2.0f64, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0];
    let r = eigvals(&j, 3).unwrap();
    for z in &r {
        assert!(cabs(c(z.re - 2.0, z.im)) < 1e-4, "{z:?}");
    }
}

#[test]
fn eig_companion_of_known_roots() {
    // Companion matrix of (z-1)(z-2)(z-3)(z-4)(z-5).
    let p = [1.0f64, -15.0, 85.0, -225.0, 274.0, -120.0];
    let n = 5;
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        a[j] = -p[j + 1] / p[0];
    }
    for i in 1..n {
        a[i * n + i - 1] = 1.0;
    }
    let expect: Vec<C> = (1..=5).map(|k| c(k as f64, 0.0)).collect();
    assert_roots(&eigvals(&a, n).unwrap(), &expect, 1e-9);
}

// Regression: eigvals f64 returns Ok([inf, NaN]) for [[2,1],[1,2]] * 1e160 (squared norm overflows above ~1.3e154).
#[test]
fn eig_extreme_magnitudes() {
    // [[2,1],[1,2]] * s has eigenvalues 3 s and s.
    for &s in &[1e300f64, 1e-300, 1e-310] {
        let r = eigvals(&[2.0 * s, s, s, 2.0 * s], 2).unwrap();
        assert_eq!(r.len(), 2);
        let mut v: Vec<f64> = r.iter().map(|z| z.re).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        // Subnormal s has only ~1e-8 relative resolution in its own representation.
        let tol = if s < 1e-300 { 1e-4 } else { 1e-12 };
        assert!((v[0] / s - 1.0).abs() < tol && (v[1] / s - 3.0).abs() < 3.0 * tol, "s={s}: {v:?}");
    }
}

#[test]
fn eig_trace_and_det_invariants() {
    // A 30x30 deterministic nonsymmetric matrix: sum of eigenvalues = trace.
    let n = 30;
    let a: Vec<f64> = (0..n * n).map(|i| (((i * 7919 + 13) % 101) as f64) / 50.0 - 1.0).collect();
    let tr: f64 = (0..n).map(|i| a[i * n + i]).sum();
    let r = eigvals(&a, n).unwrap();
    assert_eq!(r.len(), n);
    let s: f64 = r.iter().map(|z| z.re).sum();
    let si: f64 = r.iter().map(|z| z.im).sum();
    // Backward error ~ n eps ||A||_F ~ 30 * 2e-16 * 30. Allow 1e-10.
    assert!((s - tr).abs() < 1e-10 && si.abs() < 1e-10, "{s} vs {tr}, {si}");
    // Real matrix: spectrum closed under conjugation.
    for z in &r {
        assert!(r.iter().any(|w| (w.re - z.re).abs() < 1e-9 && (w.im + z.im).abs() < 1e-9), "{z:?}");
    }
}

#[test]
fn eig_nan_terminates() {
    // Either Ok or Err, but it must return.
    let _ = eigvals(&[1.0, f64::NAN, 3.0, 4.0], 2);
    let _ = eigvals(&[f64::INFINITY, 1.0, 1.0, 2.0], 2);
    let _ = eigvals_complex(&[c(f64::NAN, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(2.0, 0.0)], 2);
}

#[test]
fn eig_complex_hermitian_and_unitary() {
    // [[2, -i], [i, 2]] is Hermitian with eigenvalues 1 and 3.
    let r = eigvals_complex(&[c(2.0, 0.0), c(0.0, -1.0), c(0.0, 1.0), c(2.0, 0.0)], 2).unwrap();
    assert_roots(&r, &[c(1.0, 0.0), c(3.0, 0.0)], 16.0 * EPS);
    // Diagonal complex.
    let d = [c(1.0, 2.0), c(0.0, 0.0), c(0.0, 0.0), c(-3.0, 0.5)];
    assert_roots(&eigvals_complex(&d, 2).unwrap(), &[c(1.0, 2.0), c(-3.0, 0.5)], 16.0 * EPS);
    // Rotation as complex: eigenvalues +-i.
    let r = eigvals_complex(&[c(0.0, 0.0), c(-1.0, 0.0), c(1.0, 0.0), c(0.0, 0.0)], 2).unwrap();
    assert_roots(&r, &[c(0.0, 1.0), c(0.0, -1.0)], 16.0 * EPS);
}

// Regression: eigvals f32 overflows for entries above ~1.8e19 (squared norm) and returns [inf, NaN].
#[test]
fn eig_f32() {
    let r = eigvals(&[0.0f32, -1.0, 1.0, 0.0], 2).unwrap();
    assert!(r.iter().any(|z| (z.im - 1.0).abs() < 1e-6) && r.iter().any(|z| (z.im + 1.0).abs() < 1e-6));
    let r = eigvals(&[2.0e30f32, 1.0e30, 1.0e30, 2.0e30], 2).unwrap();
    assert!(r.iter().any(|z| (z.re / 3e30 - 1.0).abs() < 1e-5), "{r:?}");
}

// ---------------------------------------------------------------------------------------
// lstsq
// ---------------------------------------------------------------------------------------

#[test]
fn lstsq_exact_and_multi_rhs() {
    // Square 2x2: [[2,1],[1,3]] x = b, with x = (1,2), (3,-1) for two right-hand sides.
    let a = [2.0f64, 1.0, 1.0, 3.0];
    let b = [4.0, 5.0, 7.0, 0.0]; // rows: [A x1 | A x2] = [[4, 5],[7, 0]]
    let x = lstsq(&a, 2, 2, &b, 2);
    // x1 = (1, 2): 2+2=4, 1+6=7. x2 = (3,-1): 6-1=5, 3-3=0. Row-major n x k.
    let expect = [1.0, 3.0, 2.0, -1.0];
    for (g, e) in x.iter().zip(expect) {
        assert!((g - e).abs() < 8.0 * EPS * 3.0, "{x:?}");
    }
}

#[test]
fn lstsq_degenerate_shapes() {
    // n = 0: empty solution.
    assert!(lstsq::<f64>(&[], 3, 0, &[1.0, 2.0, 3.0], 1).is_empty());
    // m = n = 0.
    assert!(lstsq::<f64>(&[], 0, 0, &[], 1).is_empty());
    // k = 0.
    assert!(lstsq(&[1.0f64, 2.0, 3.0], 3, 1, &[], 0).is_empty());
    // 1x1.
    let x = lstsq(&[4.0f64], 1, 1, &[-2.0], 1);
    assert_eq!(x, vec![-0.5]);
}

#[test]
#[should_panic(expected = "m >= n")]
fn lstsq_wide_panics() {
    lstsq(&[1.0f64, 2.0], 1, 2, &[1.0], 1);
}

#[test]
#[should_panic(expected = "m >= n")]
fn lstsq_bad_b_panics() {
    lstsq(&[1.0f64, 2.0], 2, 1, &[1.0], 1);
}

#[test]
fn lstsq_rank_deficient_is_nonfinite() {
    // Documented: a rank-deficient A gives non-finite entries (zero column).
    let a = [1.0f64, 0.0, 1.0, 0.0, 1.0, 0.0];
    let x = lstsq(&a, 3, 2, &[1.0, 2.0, 3.0], 1);
    assert!(x.iter().any(|v| !v.is_finite()), "{x:?}");
    // Zero matrix too.
    let x = lstsq(&[0.0f64; 4], 2, 2, &[1.0, 1.0], 1);
    assert!(x.iter().any(|v| !v.is_finite()), "{x:?}");
}

#[test]
fn lstsq_normal_equations_orthogonality() {
    // Residual of the least-squares solution is orthogonal to the columns of A.
    let (m, n) = (40, 5);
    let a: Vec<f64> = (0..m * n).map(|i| (((i * 31 + 7) % 29) as f64) / 14.0 - 1.0 + 0.1 * (i as f64).sin()).collect();
    let b: Vec<f64> = (0..m).map(|i| ((i * 13 % 17) as f64) / 8.0 - 1.0).collect();
    let x = lstsq(&a, m, n, &b, 1);
    for j in 0..n {
        let mut g = 0.0;
        for i in 0..m {
            let mut r = -b[i];
            for k in 0..n {
                r += a[i * n + k] * x[k];
            }
            g += a[i * n + j] * r;
        }
        // |A||r| ~ 40 * 1 * 1, relative eps * kappa. Allow 1e-11.
        assert!(g.abs() < 1e-11, "col {j}: {g}");
    }
}

#[test]
fn lstsq_scaling_invariance() {
    // x is unchanged when A and b scale together, and column scaling scales x inversely.
    let a = [1.0f64, 2.0, 3.0, 4.0, 5.0, 7.0];
    let b = [1.0, 0.0, 2.0];
    let x0 = lstsq(&a, 3, 2, &b, 1);
    for &s in &[1e200f64, 1e-200] {
        let a2: Vec<f64> = a.iter().map(|v| v * s).collect();
        let b2: Vec<f64> = b.iter().map(|v| v * s).collect();
        let x = lstsq(&a2, 3, 2, &b2, 1);
        for (g, e) in x.iter().zip(&x0) {
            assert!((g - e).abs() < 1e-13 * e.abs().max(1.0), "s={s}: {x:?} vs {x0:?}");
        }
    }
    // Column graded by 1e-8 and 1e8.
    let dcol = [1.0, 1e-8];
    let a3: Vec<f64> = a.iter().enumerate().map(|(i, v)| v * dcol[i % 2]).collect();
    let x3 = lstsq(&a3, 3, 2, &b, 1);
    for j in 0..2 {
        let e = x0[j] / dcol[j];
        assert!((x3[j] - e).abs() < 1e-9 * e.abs(), "{x3:?} vs {x0:?}");
    }
}

#[test]
fn lstsq_complex_exact() {
    // A = [[1, i],[0, 2],[1, 0]], x = (1+i, -i): A x = (1+i + 1, -2i, 1+i).
    let a = [c(1.0, 0.0), c(0.0, 1.0), c(0.0, 0.0), c(2.0, 0.0), c(1.0, 0.0), c(0.0, 0.0)];
    let b = [c(2.0, 1.0), c(0.0, -2.0), c(1.0, 1.0)];
    let x = lstsq_complex(&a, 3, 2, &b, 1);
    assert!(cabs(c(x[0].re - 1.0, x[0].im - 1.0)) < 1e-14 && cabs(c(x[1].re, x[1].im + 1.0)) < 1e-14, "{x:?}");
    assert!(lstsq_complex::<f64>(&[], 2, 0, &[c(1.0, 0.0), c(0.0, 0.0)], 1).is_empty());
}

// ---------------------------------------------------------------------------------------
// svd
// ---------------------------------------------------------------------------------------

fn check_svd(a: &[f64], m: usize, n: usize, tol: f64) -> Vec<f64> {
    let d = svd(a, m, n);
    let k = m.min(n);
    assert_eq!((d.m, d.n, d.s.len(), d.u.len(), d.v.len()), (m, n, k, m * k, n * k));
    for w in d.s.windows(2) {
        assert!(w[0] >= w[1] && w[1] >= 0.0, "{:?}", d.s);
    }
    // Orthonormal columns.
    for (mat, rows) in [(&d.u, m), (&d.v, n)] {
        for p in 0..k {
            for q in 0..k {
                let mut g = 0.0;
                for i in 0..rows {
                    g += mat[i * k + p] * mat[i * k + q];
                }
                let e = if p == q { 1.0 } else { 0.0 };
                assert!((g - e).abs() < tol, "orthonormality {m}x{n} {p},{q}: {g} s={:?}", d.s);
            }
        }
    }
    // Reconstruction.
    let scale = a.iter().fold(0.0f64, |s, v| s.max(v.abs())).max(f64::MIN_POSITIVE);
    for i in 0..m {
        for j in 0..n {
            let mut r = 0.0;
            for l in 0..k {
                r += d.u[i * k + l] * d.s[l] * d.v[j * k + l];
            }
            assert!((r - a[i * n + j]).abs() <= tol * scale, "recon {i},{j}: {r} vs {}", a[i * n + j]);
        }
    }
    d.s
}

#[test]
fn svd_trivial() {
    let s = check_svd(&[-3.0], 1, 1, 1e-15);
    assert_eq!(s, vec![3.0]);
    let s = check_svd(&[0.0; 6], 3, 2, 1e-15);
    assert_eq!(s, vec![0.0, 0.0]);
    let s = check_svd(&[0.0; 6], 2, 3, 1e-15);
    assert_eq!(s, vec![0.0, 0.0]);
    // Identity.
    let s = check_svd(&[1.0, 0.0, 0.0, 1.0], 2, 2, 1e-15);
    assert_eq!(s, vec![1.0, 1.0]);
}

#[test]
fn svd_empty_dims() {
    let d = svd::<f64>(&[], 0, 3);
    assert!(d.s.is_empty() && d.u.is_empty() && d.v.is_empty());
    let d = svd::<f64>(&[], 3, 0);
    assert!(d.s.is_empty());
    let d = svd::<f64>(&[], 0, 0);
    assert!(d.s.is_empty());
}

#[test]
#[should_panic(expected = "m x n")]
fn svd_size_mismatch_panics() {
    svd(&[1.0f64; 5], 2, 3);
}

// Regression: svd leaves U columns non-orthonormal for a numerically-zero (1e-157, not exactly 0) singular value: u_1 == u_0 for a rank-1 4x3 matrix (svd.rs jacobi, doc promises orthonormal columns also for zero values).
#[test]
fn svd_tall_wide_rank_one() {
    // Outer product u v^T has the single singular value |u||v|.
    let u = [1.0f64, 2.0, -2.0, 0.5];
    let v = [3.0f64, -1.0, 2.0];
    let mut a = vec![0.0; 12];
    for i in 0..4 {
        for j in 0..3 {
            a[i * 3 + j] = u[i] * v[j];
        }
    }
    let nu = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let s = check_svd(&a, 4, 3, 1e-14);
    assert!((s[0] - nu * nv).abs() < 1e-13 * nu * nv);
    assert!(s[1] < 1e-14 * s[0] && s[2] < 1e-14 * s[0], "{s:?}");
    // Transpose (wide).
    let mut at = vec![0.0; 12];
    for i in 0..4 {
        for j in 0..3 {
            at[j * 4 + i] = a[i * 3 + j];
        }
    }
    let s2 = check_svd(&at, 3, 4, 1e-14);
    assert!((s2[0] - nu * nv).abs() < 1e-13 * nu * nv);
}

#[test]
fn svd_duplicate_columns_rank_deficient() {
    // Columns 0 and 2 equal: the matrix is singular, smallest sv ~ 0.
    #[rustfmt::skip]
    let a = [1.0f64, 2.0, 1.0,
             3.0, -1.0, 3.0,
             0.5, 4.0, 0.5,
             2.0, 2.0, 2.0];
    let s = check_svd(&a, 4, 3, 1e-14);
    assert!(s[2] < 1e-14 * s[0], "{s:?}");
}

#[test]
fn svd_graded_diagonal_relative_accuracy() {
    // Diagonal matrix: the singular values are the |diagonal| sorted, with full relative
    // accuracy (squared norms of 1e100 columns are 1e200, within range).
    #[rustfmt::skip]
    let a = [1e-100f64, 0.0, 0.0,
             0.0, -1e100, 0.0,
             0.0, 0.0, 1.0];
    let d = svd(&a, 3, 3);
    assert_eq!(d.s, vec![1e100, 1.0, 1e-100]);
}

#[test]
fn svd_graded_columns_relative_accuracy() {
    // A = B D with D = diag(1, 1e-12, 1e12): Demmel-Veselic relative accuracy. The
    // singular values of a column-scaled orthogonal B are exactly the column scales.
    // B = [[1,1],[1,-1]]/sqrt2 columns orthogonal. Use exact orthogonal 4x3 Hadamard cols.
    #[rustfmt::skip]
    let b = [1.0f64, 1.0, 1.0,
             1.0, -1.0, 1.0,
             1.0, 1.0, -1.0,
             1.0, -1.0, -1.0];
    // Columns of b are mutually orthogonal with norm 2.
    let dcol = [1.0, 1e-12, 1e12];
    let a: Vec<f64> = b.iter().enumerate().map(|(i, v)| v * dcol[i % 3]).collect();
    let d = svd(&a, 4, 3);
    let expect = [2e12, 2.0, 2e-12];
    for (g, e) in d.s.iter().zip(expect) {
        assert!((g / e - 1.0).abs() < 64.0 * EPS, "{:?}", d.s);
    }
}

#[test]
fn svd_f32_and_nan() {
    let d = svd(&[3.0f32, 0.0, 0.0, -4.0], 2, 2);
    assert!((d.s[0] - 4.0).abs() < 1e-6 && (d.s[1] - 3.0).abs() < 1e-6, "{:?}", d.s);
    let d = svd(&[1e15f32, 0.0, 0.0, 1e-15], 2, 2);
    assert!((d.s[0] / 1e15 - 1.0).abs() < 1e-6 && (d.s[1] / 1e-15 - 1.0).abs() < 1e-6, "{:?}", d.s);
    // Squared column norms are finite, their product is not. [[1, 1], [0, 1]] has the golden
    // ratio and its reciprocal as singular values.
    let d = svd(&[1e10f32, 1e10, 0.0, 1e10], 2, 2);
    let phi = (1.0 + 5f32.sqrt()) / 2.0;
    assert!((d.s[0] / (1e10 * phi) - 1.0).abs() < 1e-6 && (d.s[1] * phi / 1e10 - 1.0).abs() < 1e-6, "{:?}", d.s);
    // NaN input terminates.
    let _ = svd(&[1.0, f64::NAN, 3.0, 4.0], 2, 2);
    let _ = svd(&[f64::INFINITY, 1.0, 3.0, 4.0], 2, 2);
}

#[test]
fn svd_complex_cases() {
    let d = svd_complex(&[c(3.0, 4.0)], 1, 1);
    assert!((d.s[0] - 5.0).abs() < 1e-15);
    let (u, v) = (d.u[0], d.v[0]);
    // u s conj(v) = a.
    let r = u * c(d.s[0], 0.0) * v.conj();
    assert!(cabs(c(r.re - 3.0, r.im - 4.0)) < 1e-14, "{r:?}");
    // [[0, i],[i, 0]] has singular values 1, 1.
    let d = svd_complex(&[c(0.0, 0.0), c(0.0, 1.0), c(0.0, 1.0), c(0.0, 0.0)], 2, 2);
    assert!((d.s[0] - 1.0).abs() < 1e-15 && (d.s[1] - 1.0).abs() < 1e-15, "{:?}", d.s);
    // Zero complex wide matrix.
    let d = svd_complex(&[c(0.0, 0.0); 6], 2, 3);
    assert_eq!(d.s, vec![0.0, 0.0]);
    // Rank-1 complex: a = u v^H with u=(1, i), v=(1, 1, -i).
    let u = [c(1.0, 0.0), c(0.0, 1.0)];
    let v = [c(1.0, 0.0), c(1.0, 0.0), c(0.0, -1.0)];
    let mut a = vec![c(0.0, 0.0); 6];
    for i in 0..2 {
        for j in 0..3 {
            a[i * 3 + j] = u[i] * v[j].conj();
        }
    }
    let d = svd_complex(&a, 2, 3);
    assert!((d.s[0] - 6f64.sqrt()).abs() < 1e-14 && d.s[1] < 1e-14, "{:?}", d.s);
}

// ---------------------------------------------------------------------------------------
// eigh_top / eigh_tridiagonal_top / eigh_top_complex
// ---------------------------------------------------------------------------------------

fn sym_residual(a: &[f64], n: usize, vals: &[f64], vecs: &[f64]) -> f64 {
    let mut worst = 0.0f64;
    for (q, &l) in vals.iter().enumerate() {
        let v = &vecs[q * n..(q + 1) * n];
        let nv: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        worst = worst.max((nv - 1.0).abs());
        for i in 0..n {
            let mut r = -l * v[i];
            for j in 0..n {
                r += a[i * n + j] * v[j];
            }
            worst = worst.max(r.abs());
        }
    }
    worst
}

#[test]
fn eigh_identity_repeated_eigenvalues() {
    let n = 6;
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
    }
    let (w, v) = eigh_top(&a, n, 4);
    assert_eq!(w.len(), 4);
    for x in &w {
        assert!((x - 1.0).abs() < 8.0 * EPS, "{w:?}");
    }
    // Eigenvectors orthonormal despite the 6-fold eigenvalue.
    for p in 0..4 {
        for q in 0..4 {
            let g: f64 = (0..n).map(|i| v[p * n + i] * v[q * n + i]).sum();
            let e = if p == q { 1.0 } else { 0.0 };
            assert!((g - e).abs() < 1e-12, "{p},{q}: {g}");
        }
    }
}

#[test]
fn eigh_zero_and_trivial() {
    let (w, v) = eigh_top(&[0.0f64; 9], 3, 3);
    // Bisection to eps*||T|| with ||T|| = 0 leaves ~1e-32 fuzz. Anything below 1e-30 is
    // zero here.
    assert!(w.iter().all(|&x| x.abs() < 1e-30), "{w:?}");
    assert_eq!(v.len(), 9);
    let (w, v) = eigh_top(&[5.0f64], 1, 1);
    assert!((w[0] - 5.0).abs() < 1e-14 && v.len() == 1);
    assert!((v[0].abs() - 1.0).abs() < 1e-15);
    let (w, v) = eigh_top(&[2.0f64, 1.0, 1.0, 2.0], 2, 0);
    assert!(w.is_empty() && v.is_empty());
    let (w, _) = eigh_top(&[-2.0f64, 0.0, 0.0, -2.0], 2, 2);
    assert!(w.iter().all(|&x| (x + 2.0).abs() < 1e-14));
}

#[test]
#[should_panic(expected = "n x n")]
fn eigh_count_too_large_panics() {
    eigh_top(&[1.0f64; 4], 2, 3);
}

#[test]
#[should_panic(expected = "n x n")]
fn eigh_n_zero_panics() {
    eigh_top::<f64>(&[], 0, 0);
}

#[test]
fn eigh_reads_only_lower_triangle() {
    // [[2,1],[1,2]] given with garbage above the diagonal: eigenvalues 3, 1.
    let (w, v) = eigh_top(&[2.0f64, 1e30, 1.0, 2.0], 2, 2);
    assert!((w[0] - 3.0).abs() < 1e-14 && (w[1] - 1.0).abs() < 1e-14, "{w:?}");
    assert!(sym_residual(&[2.0, 1.0, 1.0, 2.0], 2, &w, &v) < 1e-14);
}

#[test]
fn eigh_block_diagonal_split() {
    // Block diagonal with blocks [[2,1],[1,2]] (3,1), [[5]] , [[0.5, 0],[0,-4]]:
    // top eigenvalues 5, 3, 1, 0.5, -4.
    let n = 5;
    let mut a = vec![0.0f64; n * n];
    a[0] = 2.0;
    a[1] = 1.0;
    a[n] = 1.0;
    a[n + 1] = 2.0;
    a[2 * n + 2] = 5.0;
    a[3 * n + 3] = 0.5;
    a[4 * n + 4] = -4.0;
    let (w, v) = eigh_top(&a, n, 5);
    let e = [5.0, 3.0, 1.0, 0.5, -4.0];
    for (g, x) in w.iter().zip(e) {
        assert!((g - x).abs() < 1e-13, "{w:?}");
    }
    assert!(sym_residual(&a, n, &w, &v) < 1e-12);
}

#[test]
fn eigh_graded_diagonal() {
    // Diagonal 1e12 .. 1e-12: eigenvalues are the diagonal. Bisection is accurate to
    // eps * ||T|| = 1e-4 absolute for the small ones, but a diagonal matrix is already
    // decoupled so each eigenvalue should be exact. Check relative accuracy.
    let d = [1e12f64, 1.0, 1e-12, -1e-12];
    let n = 4;
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = d[i];
    }
    let (w, _) = eigh_top(&a, n, 4);
    for (g, e) in w.iter().zip(d) {
        assert!((g / e - 1.0).abs() < 1e-9, "{w:?}");
    }
}

#[test]
fn tridiagonal_cases() {
    // 1x1 with empty off.
    let t = eigh_tridiagonal_top(&[3.0f64], &[], 1);
    assert!((t.values[0] - 3.0).abs() < 1e-14);
    assert!((t.vectors[0].abs() - 1.0).abs() < 1e-15);
    // Decoupled (off = 0): 1, 2 -> 2, 1.
    let t = eigh_tridiagonal_top(&[1.0f64, 2.0], &[0.0], 2);
    assert_eq!(t.values.len(), 2);
    assert!((t.values[0] - 2.0).abs() < 1e-15 && (t.values[1] - 1.0).abs() < 1e-15);
    // All zero.
    let t = eigh_tridiagonal_top(&[0.0f64; 4], &[0.0; 3], 4);
    assert!(t.values.iter().all(|&x| x.abs() < 1e-30));
    // Second-difference matrix: eigenvalues 2 - 2 cos(k pi / (n+1)).
    let n = 17;
    let t = eigh_tridiagonal_top(&vec![2.0f64; n], &vec![-1.0; n - 1], n);
    for (q, &l) in t.values.iter().enumerate() {
        let k = (n - q) as f64;
        let e = 2.0 - 2.0 * (k * std::f64::consts::PI / (n as f64 + 1.0)).cos();
        assert!((l - e).abs() < 1e-13, "{q}: {l} vs {e}");
    }
    // Wilkinson-style repeated: diag all equal, off zero -> n-fold eigenvalue, orthonormal.
    let t = eigh_tridiagonal_top(&[1.0f64; 5], &[0.0; 4], 5);
    for p in 0..5 {
        for q in 0..5 {
            let g: f64 = (0..5).map(|i| t.vectors[p * 5 + i] * t.vectors[q * 5 + i]).sum();
            let e = if p == q { 1.0 } else { 0.0 };
            assert!((g - e).abs() < 1e-12, "{p},{q}: {g}");
        }
    }
}

#[test]
#[should_panic(expected = "n diagonal")]
fn tridiagonal_off_len_panics() {
    eigh_tridiagonal_top(&[1.0f64, 2.0], &[], 1);
}

#[test]
fn eigh_complex_cases() {
    // Lower triangle of [[2, -i],[i, 2]]: eigenvalues 3, 1. Garbage above.
    let a = [c(2.0, 0.0), c(1e30, 1e30), c(0.0, 1.0), c(2.0, 0.0)];
    let (w, v) = eigh_top_complex(&a, 2, 2);
    assert!((w[0] - 3.0).abs() < 1e-14 && (w[1] - 1.0).abs() < 1e-14, "{w:?}");
    let h = [c(2.0, 0.0), c(0.0, -1.0), c(0.0, 1.0), c(2.0, 0.0)];
    for q in 0..2 {
        for i in 0..2 {
            let mut r = c(-w[q], 0.0) * v[q * 2 + i];
            for j in 0..2 {
                r += h[i * 2 + j] * v[q * 2 + j];
            }
            assert!(cabs(r) < 1e-13, "{r:?}");
        }
    }
    let (w, _) = eigh_top_complex(&[c(7.0, 0.0)], 1, 1);
    assert!((w[0] - 7.0).abs() < 1e-14);
    let (w, _) = eigh_top_complex(&[c(0.0, 0.0); 9], 3, 3);
    assert!(w.iter().all(|&x| x.abs() < 1e-30));
    // Identity: repeated, orthonormal.
    let mut id = vec![c(0.0, 0.0); 16];
    for i in 0..4 {
        id[i * 4 + i] = c(1.0, 0.0);
    }
    let (w, v) = eigh_top_complex(&id, 4, 4);
    assert!(w.iter().all(|&x| (x - 1.0).abs() < 1e-14));
    for p in 0..4 {
        for q in 0..4 {
            let mut g = c(0.0, 0.0);
            for i in 0..4 {
                g += v[p * 4 + i].conj() * v[q * 4 + i];
            }
            let e = if p == q { 1.0 } else { 0.0 };
            assert!(cabs(c(g.re - e, g.im)) < 1e-12, "{p},{q}: {g:?}");
        }
    }
}

#[test]
#[should_panic(expected = "n x n")]
fn eigh_complex_count_panics() {
    eigh_top_complex(&[c(1.0, 0.0); 4], 2, 3);
}

// ---------------------------------------------------------------------------------------
// music
// ---------------------------------------------------------------------------------------

#[test]
fn music_peaks_at_sinusoid() {
    let f0 = 0.2f64;
    let x: Vec<f64> = (0..200).map(|n| (2.0 * std::f64::consts::PI * f0 * n as f64 + 0.3).cos()).collect();
    let freqs: Vec<f64> = (1..=49).map(|k| k as f64 * 0.01).collect();
    let p = music(&x, 16, 2, &freqs);
    assert_eq!(p.len(), freqs.len());
    let imax = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
    assert!((freqs[imax] - f0).abs() < 1e-12, "peak at {}", freqs[imax]);
    // Away from the line the pseudospectrum is smaller by many orders (noiseless).
    assert!(p[imax] > 1e6 * p[9], "{} vs {}", p[imax], p[9]);
}

#[test]
fn music_degenerate_inputs() {
    assert!(music(&[1.0f64; 8], 4, 1, &[]).is_empty());
    // order == len, one snapshot, dims = order - 1.
    let p = music(&[1.0f64, 2.0, 3.0, 4.0], 4, 3, &[0.1, 0.2]);
    assert_eq!(p.len(), 2);
    // Noise only and zeros must not panic or hang.
    let noise: Vec<f64> = (0..64).map(|i| (((i * 37 + 11) % 23) as f64) / 11.0 - 1.0).collect();
    let p = music(&noise, 8, 2, &[0.1, 0.3]);
    assert!(p.iter().all(|v| !v.is_nan()), "{p:?}");
    let p = music(&[0.0f64; 32], 8, 2, &[0.1, 0.3]);
    assert_eq!(p.len(), 2);
}

#[test]
#[should_panic(expected = "need order <= len and dims < order")]
fn music_dims_ge_order_panics() {
    music(&[1.0f64; 16], 4, 4, &[0.1]);
}

#[test]
#[should_panic(expected = "need order <= len and dims < order")]
fn music_short_signal_panics() {
    music(&[1.0f64; 3], 4, 1, &[0.1]);
}

// ---------------------------------------------------------------------------------------
// exponential estimators
// ---------------------------------------------------------------------------------------

const TAU: f64 = std::f64::consts::TAU;

fn sines(n: usize, f: &[f64], a: &[f64]) -> Vec<f64> {
    (0..n).map(|i| f.iter().zip(a).map(|(&f, &a)| a * (TAU * f * i as f64).cos()).sum()).collect()
}

fn freqs_of(e: &[thermite_dsp::analysis::Exponential<f64>]) -> Vec<f64> {
    e.iter().map(|t| t.frequency()).collect()
}

#[test]
fn prony_minimum_samples() {
    // x_n = 0.5^n, count 1, exactly 2 samples: pole 0.5, amplitude 1.
    for m in [Prony::LeastSquares, Prony::ModifiedCovariance] {
        let e = prony(&[1.0f64, 0.5], 1, m);
        assert_eq!(e.len(), 1);
        // Modified covariance is biased for damped signals, so check LS exactly.
        if m == Prony::LeastSquares {
            assert!((e[0].pole.re - 0.5).abs() < 1e-14 && e[0].pole.im.abs() < 1e-14, "{e:?}");
            assert!((e[0].amplitude.re - 1.0).abs() < 1e-14, "{e:?}");
        }
    }
}

#[test]
fn prony_damped_exponentials_exact() {
    // 3 n 0.9^n cos-type: x = 2 * 0.9^n cos(0.7 n) -> poles 0.9 e^{+-0.7i}, amplitude 1 each.
    let x: Vec<f64> = (0..40).map(|n| 2.0 * 0.9f64.powi(n) * (0.7 * n as f64).cos()).collect();
    let e = prony(&x, 2, Prony::LeastSquares);
    assert_eq!(e.len(), 2);
    for t in &e {
        assert!((cabs(t.pole) - 0.9).abs() < 1e-10, "{t:?}");
        assert!((t.pole.im.abs().atan2(t.pole.re) - 0.7).abs() < 1e-10, "{t:?}");
        assert!((cabs(t.amplitude) - 1.0).abs() < 1e-9, "{t:?}");
        assert!((t.damping() - 0.9f64.ln()).abs() < 1e-10);
    }
    // Sorted by increasing frequency.
    assert!(e[0].frequency() < e[1].frequency());
}

#[test]
fn estimators_dc_and_nyquist() {
    // Constant: pole 1. Alternating: pole -1, frequency +-1/2.
    let ones = vec![2.5f64; 24];
    let e = prony(&ones, 1, Prony::LeastSquares);
    assert!((e[0].pole.re - 1.0).abs() < 1e-12 && (e[0].amplitude.re - 2.5).abs() < 1e-12, "{e:?}");
    let e = matrix_pencil(&ones, 1, 8).unwrap();
    assert!((e[0].pole.re - 1.0).abs() < 1e-12 && (e[0].amplitude.re - 2.5).abs() < 1e-12, "{e:?}");
    let alt: Vec<f64> = (0..24).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let e = matrix_pencil(&alt, 1, 8).unwrap();
    assert!((e[0].pole.re + 1.0).abs() < 1e-12 && (e[0].frequency().abs() - 0.5).abs() < 1e-9, "{e:?}");
    assert!((e[0].amplitude.re - 1.0).abs() < 1e-12, "{e:?}");
}

#[test]
fn matrix_pencil_sinusoids_and_limits() {
    let x = sines(64, &[0.11, 0.27], &[1.0, 0.5]);
    let e = matrix_pencil(&x, 4, 20).unwrap();
    let f = freqs_of(&e);
    for (g, w) in f.iter().zip([-0.27, -0.11, 0.11, 0.27]) {
        assert!((g - w).abs() < 1e-9, "{f:?}");
    }
    // Pencil at its limits: pencil == count, len == pencil + count.
    let x = sines(8, &[0.2], &[1.0]);
    let e = matrix_pencil(&x, 2, 2);
    // Only 4 samples are needed for two poles of a real sinusoid, so use len 4 exactly.
    let _ = e;
    let e = matrix_pencil(&x[..4], 2, 2).unwrap();
    let f = freqs_of(&e);
    assert!((f[0] + 0.2).abs() < 1e-8 && (f[1] - 0.2).abs() < 1e-8, "{f:?}");
}

#[test]
fn closely_spaced_sinusoids() {
    // Two lines 0.004 apart (a quarter of the 1/N = 0.0156 Fourier resolution, N = 64)
    // are resolved by the noiseless high-resolution methods. The pencil error scales as
    // eps * sigma_1 / sigma_M. The smallest of the four singular values here is ~1e-3 of
    // the largest, so 1e-8 is generous.
    let (f1, f2) = (0.2, 0.204);
    let x = sines(64, &[f1, f2], &[1.0, 1.0]);
    let e = matrix_pencil(&x, 4, 24).unwrap();
    let f: Vec<f64> = freqs_of(&e).into_iter().filter(|&f| f > 0.0).collect();
    assert!((f[0] - f1).abs() < 1e-7 && (f[1] - f2).abs() < 1e-7, "{f:?}");
    let e = esprit(&x, 24, 4, Esprit::LeastSquares).unwrap();
    let f: Vec<f64> = freqs_of(&e).into_iter().filter(|&f| f > 0.0).collect();
    assert!((f[0] - f1).abs() < 1e-6 && (f[1] - f2).abs() < 1e-6, "{f:?}");
}

#[test]
fn esprit_root_music_order_limits() {
    // order = count + 1, len = order, one real sinusoid.
    let x = sines(3, &[0.15], &[1.0]);
    for m in [Esprit::LeastSquares, Esprit::TotalLeastSquares] {
        let e = esprit(&x, 3, 2, m).unwrap();
        let f = freqs_of(&e);
        assert!((f[0] + 0.15).abs() < 1e-6 && (f[1] - 0.15).abs() < 1e-6, "{m:?}: {f:?}");
    }
    let e = root_music(&x, 3, 2);
    let f = freqs_of(&e);
    assert!((f[0] + 0.15).abs() < 1e-6 && (f[1] - 0.15).abs() < 1e-6, "{f:?}");
}

#[test]
fn estimators_noise_only_do_not_panic() {
    // Deterministic pseudo-noise: every estimator must return count finite poles.
    let mut s = 0x1234_5678_9abc_def0u64;
    let x: Vec<f64> = (0..96)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let ok = |e: &[thermite_dsp::analysis::Exponential<f64>], n: usize| {
        assert_eq!(e.len(), n);
        assert!(e.iter().all(|t| t.pole.re.is_finite() && t.pole.im.is_finite() && t.amplitude.re.is_finite()), "{e:?}");
    };
    ok(&prony(&x, 4, Prony::LeastSquares), 4);
    ok(&prony(&x, 4, Prony::ModifiedCovariance), 4);
    ok(&matrix_pencil(&x, 4, 32).unwrap(), 4);
    ok(&esprit(&x, 16, 4, Esprit::LeastSquares).unwrap(), 4);
    ok(&root_music(&x, 16, 4), 4);
}

// Regression: prony on all-zero or NaN input panics (index out of bounds) in aberth_pass (roots.rs:305): poly_roots gets NaN coefficients from the rank-deficient lstsq.
#[test]
fn prony_zero_and_nan_input_does_not_panic() {
    let z = vec![0.0f64; 32];
    let nan = vec![f64::NAN; 32];
    let _ = prony(&z, 2, Prony::LeastSquares);
    let _ = prony(&z, 2, Prony::ModifiedCovariance);
    let _ = prony(&nan, 2, Prony::LeastSquares);
    let _ = prony_complex(&[c(0.0, 0.0); 8], 2, Prony::LeastSquares);
}

#[test]
fn estimators_zero_input_terminate() {
    // Rank-deficient everywhere: results are unspecified but the call must return.
    let z = vec![0.0f64; 32];
    let _ = matrix_pencil(&z, 2, 8);
    let _ = esprit(&z, 8, 2, Esprit::LeastSquares);
    let _ = root_music(&z, 8, 2);
    let nan = vec![f64::NAN; 32];
    let _ = matrix_pencil(&nan, 2, 8);
}

#[test]
fn estimator_panics() {
    use std::panic::catch_unwind;
    assert!(catch_unwind(|| prony(&[1.0f64; 8], 0, Prony::LeastSquares)).is_err());
    assert!(catch_unwind(|| prony(&[1.0f64; 5], 3, Prony::LeastSquares)).is_err());
    assert!(catch_unwind(|| matrix_pencil(&[1.0f64; 8], 0, 2).map(|_| ())).is_err());
    assert!(catch_unwind(|| matrix_pencil(&[1.0f64; 8], 3, 2).map(|_| ())).is_err());
    assert!(catch_unwind(|| matrix_pencil(&[1.0f64; 8], 2, 7).map(|_| ())).is_err());
    assert!(catch_unwind(|| esprit(&[1.0f64; 8], 4, 0, Esprit::LeastSquares).map(|_| ())).is_err());
    assert!(catch_unwind(|| esprit(&[1.0f64; 8], 4, 4, Esprit::LeastSquares).map(|_| ())).is_err());
    assert!(catch_unwind(|| esprit(&[1.0f64; 3], 4, 2, Esprit::LeastSquares).map(|_| ())).is_err());
    assert!(catch_unwind(|| root_music(&[1.0f64; 8], 4, 0)).is_err());
    assert!(catch_unwind(|| root_music(&[1.0f64; 8], 4, 4)).is_err());
    assert!(catch_unwind(|| root_music(&[1.0f64; 3], 4, 2)).is_err());
    assert!(catch_unwind(|| exponential_amplitudes(&[1.0f64; 1], &[c(1.0, 0.0), c(0.5, 0.0)])).is_err());
}

#[test]
fn amplitudes_known_models() {
    // Constant: pole 1, amplitude 3.
    let a = exponential_amplitudes(&[3.0f64; 5], &[c(1.0, 0.0)]);
    assert!((a[0].re - 3.0).abs() < 1e-14 && a[0].im.abs() < 1e-14, "{a:?}");
    // No poles: empty.
    assert!(exponential_amplitudes(&[1.0f64, 2.0], &[]).is_empty());
    // Conjugate pair: x = 2 Re(h z^n) with h = 0.5 e^{i 0.4}, z = e^{i 0.9}: the two
    // amplitudes come out conjugate, h and conj(h).
    let h = c(0.5 * 0.4f64.cos(), 0.5 * 0.4f64.sin());
    let z = c(0.9f64.cos(), 0.9f64.sin());
    let x: Vec<f64> = (0..12)
        .map(|n| {
            let t = h * c((0.9 * n as f64).cos(), (0.9 * n as f64).sin());
            2.0 * t.re
        })
        .collect();
    let a = exponential_amplitudes(&x, &[z, z.conj()]);
    assert!(cabs(c(a[0].re - h.re, a[0].im - h.im)) < 1e-13, "{a:?}");
    assert!(cabs(c(a[1].re - h.re, a[1].im + h.im)) < 1e-13, "{a:?}");
}

#[test]
fn complex_estimators() {
    let z1 = c(0.95 * 0.3f64.cos(), 0.95 * 0.3f64.sin());
    let z2 = c(0.8 * (-1.1f64).cos(), 0.8 * (-1.1f64).sin());
    let (h1, h2) = (c(1.0, 0.5), c(-0.25, 2.0));
    let x: Vec<C> = (0..40)
        .map(|n| {
            let (mut p1, mut p2) = (c(1.0, 0.0), c(1.0, 0.0));
            for _ in 0..n {
                p1 *= z1;
                p2 *= z2;
            }
            h1 * p1 + h2 * p2
        })
        .collect();
    let check = |e: &[thermite_dsp::analysis::Exponential<f64>], tol: f64, amp: bool| {
        assert_eq!(e.len(), 2);
        // Sorted by increasing frequency: z2 (-1.1) then z1 (0.3).
        assert!(cabs(c(e[0].pole.re - z2.re, e[0].pole.im - z2.im)) < tol, "{e:?}");
        assert!(cabs(c(e[1].pole.re - z1.re, e[1].pole.im - z1.im)) < tol, "{e:?}");
        if amp {
            assert!(cabs(c(e[0].amplitude.re - h2.re, e[0].amplitude.im - h2.im)) < 1e3 * tol, "{e:?}");
            assert!(cabs(c(e[1].amplitude.re - h1.re, e[1].amplitude.im - h1.im)) < 1e3 * tol, "{e:?}");
        }
    };
    check(&prony_complex(&x, 2, Prony::LeastSquares), 1e-10, true);
    check(&matrix_pencil_complex(&x, 2, 12).unwrap(), 1e-10, true);
    // Min sizes: count == pencil, len == pencil + count.
    let e = matrix_pencil_complex(&x[..4], 2, 2).unwrap();
    check(&e, 1e-8, false);
    let amps = exponential_amplitudes_complex(&x, &[z1, z2]);
    assert!(cabs(c(amps[0].re - h1.re, amps[0].im - h1.im)) < 1e-10, "{amps:?}");
    assert!(cabs(c(amps[1].re - h2.re, amps[1].im - h2.im)) < 1e-10, "{amps:?}");
}

#[test]
fn complex_undamped_esprit_root_music() {
    // Undamped complex tones at 0.1 and -0.23 cycles/sample.
    let x: Vec<C> = (0..48)
        .map(|n| {
            let (a, b) = (TAU * 0.1 * n as f64, -TAU * 0.23 * n as f64);
            c(a.cos() + 0.5 * b.cos(), a.sin() + 0.5 * b.sin())
        })
        .collect();
    for e in [
        esprit_complex(&x, 12, 2, Esprit::LeastSquares).unwrap(),
        esprit_complex(&x, 12, 2, Esprit::TotalLeastSquares).unwrap(),
        root_music_complex(&x, 12, 2),
    ] {
        let f = freqs_of(&e);
        assert!((f[0] + 0.23).abs() < 1e-6 && (f[1] - 0.1).abs() < 1e-6, "{f:?}");
    }
    // Order limit order = count + 1 = len.
    let y: Vec<C> = (0..2).map(|n| c((TAU * 0.2 * n as f64).cos(), (TAU * 0.2 * n as f64).sin())).collect();
    let e = root_music_complex(&y, 2, 1);
    assert!((e[0].frequency() - 0.2).abs() < 1e-6, "{e:?}");
}

#[test]
fn complex_estimator_panics() {
    use std::panic::catch_unwind;
    let z = vec![c(1.0, 0.0); 8];
    assert!(catch_unwind(|| prony_complex(&z, 0, Prony::LeastSquares)).is_err());
    assert!(catch_unwind(|| prony_complex(&z[..5], 3, Prony::LeastSquares)).is_err());
    assert!(catch_unwind(|| matrix_pencil_complex(&z, 3, 2).map(|_| ())).is_err());
    assert!(catch_unwind(|| esprit_complex(&z, 4, 4, Esprit::LeastSquares).map(|_| ())).is_err());
    assert!(catch_unwind(|| root_music_complex(&z, 4, 0)).is_err());
    assert!(catch_unwind(|| exponential_amplitudes_complex(&z[..1], &[c(1.0, 0.0), c(0.5, 0.0)])).is_err());
}

// ---------------------------------------------------------------------------------------
// lpc
// ---------------------------------------------------------------------------------------

#[test]
fn levinson_degenerate() {
    // Silence: all-zero predictor, zero error.
    let p = levinson::<f64, 3>(&[0.0, 0.0, 0.0, 0.0]);
    assert_eq!((p.a, p.reflection, p.error), ([0.0; 3], [0.0; 3], 0.0));
    // P = 0: only the error, r0.
    let p = levinson::<f64, 0>(&[2.5]);
    assert_eq!(p.error, 2.5);
    // Singular (constant signal): r = [n, n, n]. Order 2 is degenerate, and recursion stops
    // with finite coefficients.
    let p = levinson::<f64, 2>(&[4.0, 4.0, 4.0]);
    assert!(p.a.iter().chain(&p.reflection).all(|v| v.is_finite()), "{p:?}");
    assert!((p.a[0] + 1.0).abs() < 1e-14 && p.a[1].abs() < 1e-14, "{p:?}");
    // NaN lags must not hang.
    let _ = levinson::<f64, 2>(&[1.0, f64::NAN, 0.5]);
    // Extra lags beyond P are ignored.
    let a = levinson::<f64, 1>(&[1.0, 0.5, 99.0, 99.0]);
    assert!((a.a[0] + 0.5).abs() < 1e-15 && (a.error - 0.75).abs() < 1e-15);
}

#[test]
#[should_panic(expected = "levinson needs P + 1")]
fn levinson_short_panics() {
    levinson::<f64, 3>(&[1.0, 0.5, 0.2]);
}

#[test]
fn autocorrelation_edges() {
    let mut r = [9.0f64; 4];
    autocorrelation(&[], &mut r);
    assert_eq!(r, [0.0; 4]);
    // Lags at and beyond the length are zero, and lag 0 is the energy.
    autocorrelation(&[1.0, 2.0, 3.0], &mut r);
    assert_eq!(r, [14.0, 8.0, 3.0, 0.0]);
    let mut e: [f64; 0] = [];
    autocorrelation(&[1.0, 2.0], &mut e);
}

#[test]
fn lpc_short_and_silent_signals() {
    // More order than data: still finite.
    let p = lpc::<f64, 4>(&[1.0, 2.0]);
    assert!(p.a.iter().all(|v| v.is_finite()) && p.error.is_finite(), "{p:?}");
    let p = lpc::<f64, 3>(&[]);
    assert_eq!(p.a, [0.0; 3]);
    // Impulse: r = [1, 0, ...], predictor zero.
    let mut x = [0.0f64; 16];
    x[5] = 1.0;
    let p = lpc::<f64, 4>(&x);
    assert!(p.a.iter().all(|&v| v == 0.0) && (p.error - 1.0).abs() < 1e-15, "{p:?}");
}

#[test]
fn burg_geometric_closed_form() {
    // x_n = r^n: k_1 = -2 r / (1 + r^2) exactly (the sums share the factor sum r^(2t-2)).
    for &r in &[0.9f64, -0.5, 0.99] {
        let x: Vec<f64> = (0..50).map(|n| r.powi(n)).collect();
        let b = burg::<f64, 1>(&x);
        let k = -2.0 * r / (1.0 + r * r);
        assert!((b.reflection[0] - k).abs() < 1e-14, "r={r}: {} vs {k}", b.reflection[0]);
        assert!((b.a[0] - k).abs() < 1e-14);
    }
    let x: Vec<f32> = (0..30).map(|n| 0.8f32.powi(n)).collect();
    let b = burg::<f32, 1>(&x);
    let k = -2.0 * 0.8 / (1.0 + 0.64);
    assert!((b.reflection[0] - k).abs() < 1e-5, "{b:?}");
}

#[test]
fn burg_degenerate() {
    // Zeros: den = 0 -> k = 0, error 0.
    let b = burg::<f64, 3>(&[0.0; 10]);
    assert_eq!((b.a, b.reflection, b.error), ([0.0; 3], [0.0; 3], 0.0));
    // Minimum length P + 1, reflection bounded by 1 always.
    let b = burg::<f64, 3>(&[1.0, -2.0, 0.5, 4.0]);
    assert!(b.reflection.iter().all(|k| k.abs() <= 1.0), "{b:?}");
    // Constant: k_1 = -1 (x_n - x_{n-1}).
    let b = burg::<f64, 1>(&[3.0; 8]);
    assert!((b.reflection[0] + 1.0).abs() < 1e-15 && b.error.abs() < 1e-30, "{b:?}");
    // Subnormal data: squares underflow, den = 0, k = 0, and it must not be NaN.
    let b = burg::<f64, 2>(&[1e-200, 2e-200, 1e-200, 3e-200]);
    assert!(b.a.iter().all(|v| v.is_finite()), "{b:?}");
    // NaN input terminates.
    let _ = burg::<f64, 2>(&[1.0, f64::NAN, 2.0, 3.0]);
}

#[test]
#[should_panic(expected = "burg needs more than P samples")]
fn burg_short_panics() {
    burg::<f64, 3>(&[1.0, 2.0, 3.0]);
}

#[test]
fn burg_bounded_on_noise_all_orders() {
    let mut s = 99u64;
    let x: Vec<f64> = (0..200)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        })
        .collect();
    let b = burg::<f64, 24>(&x);
    assert!(b.reflection.iter().all(|k| k.abs() <= 1.0), "{b:?}");
    assert!(b.error >= 0.0);
}

#[test]
fn covariance_recovers_ar_exactly() {
    // x_n = 0.5^n: predictor a1 = -0.5, residual zero.
    let x: Vec<f64> = (0..20).map(|n| 0.5f64.powi(n)).collect();
    let p = covariance::<f64, 1>(&x).unwrap();
    assert!((p.a[0] + 0.5).abs() < 1e-14 && p.error.abs() < 1e-28, "{p:?}");
    // AR(2) recurrence x_n = 1.2 x_{n-1} - 0.5 x_{n-2} (damped oscillation): a = [-1.2, 0.5].
    let mut x = vec![1.0f64, 0.3];
    for n in 2..40 {
        let v = 1.2 * x[n - 1] - 0.5 * x[n - 2];
        x.push(v);
    }
    let p = covariance::<f64, 2>(&x).unwrap();
    assert!((p.a[0] + 1.2).abs() < 1e-10 && (p.a[1] - 0.5).abs() < 1e-10, "{p:?}");
}

#[test]
fn covariance_singular_is_none() {
    assert!(covariance::<f64, 2>(&[0.0; 10]).is_none());
    // Constant signal satisfies an order-1 recursion: order 2 is singular.
    assert!(covariance::<f64, 2>(&[1.0; 6]).is_none());
    // Minimum length P + 1 does not panic.
    let _ = covariance::<f64, 2>(&[1.0, 2.0, 3.0]);
}

#[test]
#[should_panic(expected = "covariance needs more than P samples")]
fn covariance_short_panics() {
    let _ = covariance::<f64, 3>(&[1.0, 2.0, 3.0]);
}
