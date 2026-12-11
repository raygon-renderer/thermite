//! The straight-line small bodies (one complex per register) at explicit 2-lane registers,
//! against the naive DFT. Its own binary: the size x backend matrix is the largest single
//! block of instantiations in the suite.

mod common;

use common::*;

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite::backend::scalar::Scalar;
use thermite::backend::x86_v1::X86V1;
use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;

use thermite_fft::{Direction, FftReal};

/// One [`thermite_fft::small`] body of size `N` on one AoS signal at an explicit 2-lane register.
#[thermite::dispatch(V, outline)]
fn exec_small<V, const N: usize>(scalars: &mut [V::Element], k: &[V::Element])
where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    thermite_fft::internals::small::run::<V, N>(scalars, k);
}

/// The size-`N` small body at `V` against the naive DFT, both directions.
#[inline(never)]
fn check_small_one<V, const N: usize>(label: &str, rng: &mut StdRng)
where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let e = |x: f64| <V::Element as FftReal>::from_f64(x);

    for dir in [Direction::Forward, Direction::Inverse] {
        let signal: Vec<Complex<f64>> = random_signal(N, rng)
            .into_iter()
            .map(|z| Complex::new(e(z.re).to_f64(), e(z.im).to_f64()))
            .collect();

        let mut scalars: Vec<V::Element> = signal.iter().flat_map(|z| [e(z.re), e(z.im)]).collect();
        let k = thermite_fft::internals::small::build_table::<V::Element>(N, dir, 2);
        exec_small::<V, N>(&mut scalars, &k);

        let got: Vec<Complex<f64>> = scalars
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| Complex::new(p[0].to_f64(), p[1].to_f64()))
            .collect();
        assert_close(
            &got,
            &oracle(&signal, dir),
            tol::<V::Element>(N),
            &format!("{label} small N={N} {dir:?}"),
        );
    }
}

#[inline(never)]
fn check_small_at<V>(label: &str, rng: &mut StdRng)
where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    macro_rules! sizes {
        ($($n:literal),*) => {$(
            assert!(thermite_fft::internals::small::covers($n));
            check_small_one::<V, $n>(label, rng);
        )*};
    }

    sizes!(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 29, 31, 33, 34, 38, 46);
}

/// The straight-line small bodies, one complex per register, at 2-lane registers of several
/// backends.
#[test]
fn small_bodies_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_3004);

    check_small_at::<Vector<<X86V3 as Simd>::f32x4>>("v3 f32x4 low half", &mut rng);
    check_small_at::<Vector<<X86V3 as Simd>::f64x2>>("v3 f64x2", &mut rng);
    check_small_at::<Vector<<X86V1 as Simd>::f32x4>>("v1 f32x4 low half", &mut rng);
    check_small_at::<Vector<<X86V1 as Simd>::f64x2>>("v1 f64x2", &mut rng);
    check_small_at::<Vector<<Scalar as Simd>::f32x4>>("scalar f32x4 low half", &mut rng);
}
