//! The `C = 2` interleaved codelets at explicit vector types, against the naive DFT. The other
//! in-register bodies are in `tests/small.rs` (one complex per register) and `tests/pair.rs`
//! (multi-complex odd primes).

mod common;

use common::*;

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite::backend::x86_v2::X86V2;
use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;

use thermite_fft::{Direction, FftReal};

/// One `C = 2` interleaved codelet of size `N`, one function per size.
#[thermite::dispatch(V, outline)]
fn exec_c2<V, const N: usize>(
    scalars: &mut [V::Element],
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    use thermite_fft::internals::interleaved_c2;

    if const { N >= 64 } {
        interleaved_c2::run_mixed_n::<V, N>(scalars, scratch, tw_r, tw_i, dir);
    } else {
        interleaved_c2::run_codelet_n::<V, N>(scalars, tw_r, tw_i, dir);
    }
}

/// [`exec_c2`] out of place.
#[thermite::dispatch(V, outline)]
fn exec_c2_to<V, const N: usize>(
    src: &[V::Element],
    dst: &mut [V::Element],
    scratch: &mut [V::Element],
    tw_r: &[V::Element],
    tw_i: &[V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    use thermite_fft::internals::interleaved_c2;

    assert!(src.len() >= 2 * N && dst.len() >= 2 * N);
    // SAFETY: two distinct borrows of `2 N` scalars.
    unsafe {
        if const { N >= 64 } {
            interleaved_c2::run_mixed_n_to::<V, N>(src.as_ptr(), dst.as_mut_ptr(), scratch, tw_r, tw_i, dir);
        } else {
            interleaved_c2::run_codelet_n_to::<V, N>(src.as_ptr(), dst.as_mut_ptr(), tw_r, tw_i, dir);
        }
    }
}

/// One width of [`c2_codelets_match_the_oracle`]: every size the `C = 2` interleaved family
/// covers, both directions, at an explicit 4-lane register `V`, against the naive DFT.
/// Its own `#[inline(never)]` fn so each type is a separate LLVM function.
#[inline(never)]
fn check_c2_codelets<V>(label: &str, rng: &mut StdRng)
where
    V: FloatVector + BitwiseVector + thermite::swizzle::Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    use thermite_fft::internals::interleaved_c2;

    assert_eq!(V::LANES, 4, "{label}: the C=2 family needs 4-lane registers");
    let e = <V::Element as FftReal>::from_f64;

    for n in [8usize, 16, 32, 64, 128, 256, 512] {
        if !interleaved_c2::covers(n) {
            continue;
        }

        for dir in [Direction::Forward, Direction::Inverse] {
            // Element-exact inputs, so the oracle sees exactly what the kernel sees.
            let mut scalars: Vec<V::Element> = (0..2 * n).map(|_| e(rng.random_range(-1.0..1.0))).collect();
            let wide: Vec<Complex<f64>> = scalars
                .as_chunks::<2>()
                .0
                .iter()
                .map(|z| Complex::new(z[0].to_f64(), z[1].to_f64()))
                .collect();

            let (tw_r, tw_i) = interleaved_c2::build_twiddles_flat::<V::Element>(n, dir);
            let mut scratch = vec![e(0.0); 2 * n];

            type Run<E> = fn(&mut [E], &mut [E], &[E], &[E], Direction);
            let run: Run<V::Element> = match n {
                8 => exec_c2::<V, 8>,
                16 => exec_c2::<V, 16>,
                32 => exec_c2::<V, 32>,
                64 => exec_c2::<V, 64>,
                128 => exec_c2::<V, 128>,
                256 => exec_c2::<V, 256>,
                _ => exec_c2::<V, 512>,
            };
            type RunTo<E> = fn(&[E], &mut [E], &mut [E], &[E], &[E], Direction);
            let run_to: RunTo<V::Element> = match n {
                8 => exec_c2_to::<V, 8>,
                16 => exec_c2_to::<V, 16>,
                32 => exec_c2_to::<V, 32>,
                64 => exec_c2_to::<V, 64>,
                128 => exec_c2_to::<V, 128>,
                256 => exec_c2_to::<V, 256>,
                _ => exec_c2_to::<V, 512>,
            };

            // Out of place first (input untouched), then in place: bit-identical.
            let input = scalars.clone();
            let mut out = vec![e(7.0); 2 * n];
            run_to(&input, &mut out, &mut scratch, &tw_r, &tw_i, dir);
            run(&mut scalars, &mut scratch, &tw_r, &tw_i, dir);
            assert!(out == scalars, "{label} C=2 N={n} {dir:?}: out of place differs from in place");

            let got: Vec<Complex<f64>> = scalars
                .as_chunks::<2>()
                .0
                .iter()
                .map(|z| Complex::new(z[0].to_f64(), z[1].to_f64()))
                .collect();
            assert_close(
                &got,
                &oracle(&wide, dir),
                tol::<V::Element>(n),
                &format!("{label} C=2 N={n} {dir:?}"),
            );
        }
    }
}

/// The `C = 2` interleaved codelets (f64 on AVX2, f32 on 4-lane backends) at X86V3 `f64x4` and
/// X86V2 `f32x4`, not dispatched, so both instantiations are checked on any x86-v3 host.
#[test]
fn c2_codelets_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_C002);

    check_c2_codelets::<Vector<<X86V3 as Simd>::f64x4>>("v3 f64x4", &mut rng);
    check_c2_codelets::<Vector<<X86V2 as Simd>::f32x4>>("v2 f32x4", &mut rng);
}
