//! The multi-complex odd-prime bodies (two, four or eight complexes per register) at explicit
//! vector types, against the naive DFT.

mod common;

use common::*;

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite::backend::x86_v1::X86V1;
use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;

use thermite_fft::{Direction, FftReal};

/// One two-complex body of size `N` on one AoS signal, `V` of 4 lanes.
#[thermite::dispatch(V, outline)]
fn exec_pair2<V, const N: usize>(scalars: &mut [V::Element], k: &[V::Element])
where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let input = scalars.to_vec();
    let mut out = vec![V::Element::from_f64(7.0); 2 * N];
    assert!(scalars.len() >= 2 * N);
    let x = scalars.as_mut_ptr();
    // SAFETY: out of place over two `2 N` buffers, then in place.
    unsafe {
        thermite_fft::internals::small::run_pair2::<V, N>(input.as_ptr(), out.as_mut_ptr(), k);
        thermite_fft::internals::small::run_pair2::<V, N>(x, x, k);
    }
    assert!(out[..] == scalars[..2 * N], "pair2 N={N}: out of place differs from in place");
}

/// One four-complex body of size `N` on one AoS signal, `V` of 8 lanes.
#[thermite::dispatch(V, outline)]
fn exec_pair4<V, const N: usize>(scalars: &mut [V::Element], k: &[V::Element])
where
    V: FloatVector + BitwiseVector + BlockVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let input = scalars.to_vec();
    let mut out = vec![V::Element::from_f64(7.0); 2 * N];
    assert!(scalars.len() >= 2 * N);
    let x = scalars.as_mut_ptr();
    // SAFETY: out of place over two `2 N` buffers, then in place.
    unsafe {
        thermite_fft::internals::small::run_pair4::<V, N>(input.as_ptr(), out.as_mut_ptr(), k);
        thermite_fft::internals::small::run_pair4::<V, N>(x, x, k);
    }
    assert!(out[..] == scalars[..2 * N], "pair4 N={N}: out of place differs from in place");
}

/// One eight-complex body of size `N` on one AoS signal, `V` of 16 `f32` lanes.
#[thermite::dispatch(V, outline)]
fn exec_pair8<V, const N: usize>(scalars: &mut [V::Element], k: &[V::Element])
where
    V: FloatVector + BitwiseVector + BlockVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let input = scalars.to_vec();
    let mut out = vec![V::Element::from_f64(7.0); 2 * N];
    assert!(scalars.len() >= 2 * N);
    let x = scalars.as_mut_ptr();
    // SAFETY: out of place over two `2 N` buffers, then in place.
    unsafe {
        thermite_fft::internals::small::run_pair8::<V, N>(input.as_ptr(), out.as_mut_ptr(), k);
        thermite_fft::internals::small::run_pair8::<V, N>(x, x, k);
    }
    assert!(out[..] == scalars[..2 * N], "pair8 N={N}: out of place differs from in place");
}

/// The size-`N` multi-complex body `exec` (`c` complexes per register) against the naive DFT,
/// both directions.
#[inline(never)]
fn check_pair_one<E: FftReal, const N: usize>(label: &str, rng: &mut StdRng, c: usize, exec: fn(&mut [E], &[E])) {
    let e = |x: f64| E::from_f64(x);
    assert!(thermite_fft::internals::small::pair_covers(N));
    for dir in [Direction::Forward, Direction::Inverse] {
        let signal: Vec<Complex<f64>> = random_signal(N, rng)
            .into_iter()
            .map(|z| Complex::new(e(z.re).to_f64(), e(z.im).to_f64()))
            .collect();
        let mut scalars: Vec<E> = signal.iter().flat_map(|z| [e(z.re), e(z.im)]).collect();
        let k = thermite_fft::internals::small::build_pair_table::<E>(N, dir, c);
        exec(&mut scalars, &k);
        let got: Vec<Complex<f64>> =
            scalars.as_chunks::<2>().0.iter().map(|p| Complex::new(p[0].to_f64(), p[1].to_f64())).collect();
        assert_close(&got, &oracle(&signal, dir), tol::<E>(N), &format!("{label} N={N} {dir:?}"));
    }
}

/// Every multi-complex size through `$exec::<.., N>` at `$E` with `$c` complexes per register.
macro_rules! check_pair_sizes {
    ($label:expr, $rng:expr, $E:ty, $c:literal, $exec:ident::<$($T:ty),*>) => {{
        check_pair_one::<$E, 11>($label, $rng, $c, $exec::<$($T,)* 11>);
        check_pair_one::<$E, 13>($label, $rng, $c, $exec::<$($T,)* 13>);
        check_pair_one::<$E, 17>($label, $rng, $c, $exec::<$($T,)* 17>);
        check_pair_one::<$E, 19>($label, $rng, $c, $exec::<$($T,)* 19>);
        check_pair_one::<$E, 23>($label, $rng, $c, $exec::<$($T,)* 23>);
        check_pair_one::<$E, 29>($label, $rng, $c, $exec::<$($T,)* 29>);
        check_pair_one::<$E, 31>($label, $rng, $c, $exec::<$($T,)* 31>);
    }};
}

/// The multi-complex odd-prime bodies: two complexes per 4-lane register, four per 8-lane one,
/// eight per 16-lane `f32` one.
#[test]
fn pair_bodies_match_the_oracle() {
    type F16 = Vector<<X86V3 as Simd>::f32x16>;
    type F8 = Vector<<X86V3 as Simd>::f32x8>;
    type F4 = Vector<<X86V3 as Simd>::f32x4>;
    type D8 = Vector<<X86V3 as Simd>::f64x8>;
    type D4 = Vector<<X86V3 as Simd>::f64x4>;
    type F4v1 = Vector<<X86V1 as Simd>::f32x4>;

    let mut rng = StdRng::seed_from_u64(0xF17_3006);
    let rng = &mut rng;

    check_pair_sizes!("v3 f32x16", rng, f32, 8, exec_pair8::<F16>);
    check_pair_sizes!("v3 f32x8", rng, f32, 4, exec_pair4::<F8>);
    check_pair_sizes!("v3 f64x8", rng, f64, 4, exec_pair4::<D8>);
    check_pair_sizes!("v3 f32x4", rng, f32, 2, exec_pair2::<F4>);
    check_pair_sizes!("v3 f64x4", rng, f64, 2, exec_pair2::<D4>);
    check_pair_sizes!("v1 f32x4", rng, f32, 2, exec_pair2::<F4v1>);
}
