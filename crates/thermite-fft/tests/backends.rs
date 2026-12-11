//! The batched (lane-major) Stockham driver at explicit vector types, against the scalar oracles.
//!
//! Layers, in increasing order of what they can localize:
//!
//! 1. [`per_stage_matches_the_scalar_reference`]: the index algebra, stage by stage.
//!    An end-to-end test can only tell you a stride is wrong. This tells you _which_
//!    stage it went wrong in.
//! 2. [`all_backends_agree_with_the_oracle`]: the kernel at every backend and every
//!    lane width, including the emulated `ArrayRegister` widths where interleave
//!    bugs historically hide.
//!
//! The public entry points, through the real dispatch boundary, are in `tests/batched.rs`.

mod common;

use common::*;

use rand::rngs::StdRng;
use rand::prelude::*;

use thermite::backend::scalar::Scalar;
use thermite::backend::x86_v1::X86V1;
use thermite::backend::x86_v2::X86V2;
use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use thermite_fft::internals::algorithm::stockham::{
    StageObserver, schedule_radix2, schedule_radix4, schedule_radix8, stockham, stockham_observed,
};
use thermite_fft::internals::scalar_ref::stockham_traced;
use thermite_fft::internals::twiddles;
use thermite_fft::{Direction, RealElement};

/// Records the live buffer after every stage.
struct Recorder(Vec<Vec<Complex<f64>>>);

impl StageObserver<Complex<Vector<f64>>> for Recorder {
    fn on_stage(&mut self, _stage: usize, data: &[Complex<Vector<f64>>]) {
        self.0.push(
            data.iter()
                .map(|z| Complex::new(z.re.extract::<0>(), z.im.extract::<0>()))
                .collect(),
        );
    }
}

/// **The per-stage gate.** At `LANES = 1` the vector driver must agree with the
/// scalar reference _stage by stage_, not merely at the end.
#[test]
fn per_stage_matches_the_scalar_reference() {
    let mut rng = StdRng::seed_from_u64(0xF17_1000);

    type C = Complex<Vector<f64>>;

    for k in 0..=10 {
        let n = 1usize << k;

        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(n, &mut rng);

            // What the scalar reference does, stage by stage.
            let (mut re, mut im) = to_split(&signal);
            let mut want = Vec::new();

            stockham_traced(&mut re, &mut im, dir, |_, re, im| {
                want.push(
                    re.iter()
                        .zip(im)
                        .map(|(&re, &im)| Complex::new(re, im))
                        .collect::<Vec<_>>(),
                );
            });

            // What the vector driver does, stage by stage. The scalar reference is
            // radix-2, so this comparison uses the radix-2 schedule: it is validating the
            // _index algebra_, which is what a per-stage trace can localize.
            let schedule = schedule_radix2(n);
            let table = twiddles::build_stockham::<f64>(n, &schedule, dir);

            let mut data: Vec<C> = signal
                .iter()
                .map(|z| C::from_parts(Vector::splat(z.re), Vector::splat(z.im)))
                .collect();
            let mut scratch: Vec<C> = vec![C::from_parts(Vector::splat(0.0), Vector::splat(0.0)); n];

            let mut got = Recorder(Vec::new());

            stockham_observed::<C>(&mut data, &mut scratch, &schedule, &table, dir, &mut got);

            assert_eq!(got.0.len(), want.len(), "N={n}: stage count differs");

            for (stage, (g, w)) in got.0.iter().zip(&want).enumerate() {
                assert_close(g, w, tol::<f64>(n), &format!("N={n} {dir:?} stage {stage}"));
            }
        }
    }
}

/// **The radix gate.** Every radix schedule must agree with the all-radix-2 schedule on
/// the same input. They are exact-arithmetic-equivalent, so only rounding separates them.
///
/// This is tighter than "each matches the oracle": it compares the radices against each
/// other at f64 with a tolerance far below what the oracle comparison allows, so a subtly
/// wrong butterfly (a `+/-i` rotation that happens to preserve the spectrum's magnitude,
/// a mis-ordered DFT-8 output slot) cannot hide in the slack.
#[test]
fn radices_agree_with_radix2() {
    let mut rng = StdRng::seed_from_u64(0xF17_1004);

    type C = Complex<Vector<f64>>;

    for k in 0..=13 {
        let n = 1usize << k;

        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(n, &mut rng);

            let run = |schedule: &[thermite_fft::Radix]| -> Vec<Complex<f64>> {
                let table = twiddles::build_stockham::<f64>(n, schedule, dir);

                let mut data: Vec<C> = signal
                    .iter()
                    .map(|z| C::from_parts(Vector::splat(z.re), Vector::splat(z.im)))
                    .collect();
                let mut scratch: Vec<C> = vec![C::from_parts(Vector::splat(0.0), Vector::splat(0.0)); n];

                stockham::<C>(&mut data, &mut scratch, schedule, &table, dir);

                data.iter()
                    .map(|z| Complex::new(z.re.extract::<0>(), z.im.extract::<0>()))
                    .collect()
            };

            let by_2 = run(&schedule_radix2(n));
            let by_4 = run(&schedule_radix4(n));
            // `schedule_pow2` only turns radix-8 at 2^18, so ask for it directly.
            let by_8 = run(&schedule_radix8(n));

            assert_close(
                &by_4,
                &by_2,
                1e-12 * (n as f64),
                &format!("radix4 vs radix2 N={n} {dir:?}"),
            );
            assert_close(
                &by_8,
                &by_2,
                1e-12 * (n as f64),
                &format!("radix8 vs radix2 N={n} {dir:?}"),
            );
        }
    }
}

/// Every backend, every lane width, both element types, against the naive DFT.
///
/// The widths that are not native to a backend go through `ArrayRegister` emulation,
/// which is historically where shuffle/interleave bugs hide, so they are in the
/// matrix deliberately.
#[test]
fn all_backends_agree_with_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_1001);

    macro_rules! check {
        ($label:expr, $c:ty) => {{
            type C = $c;

            // Powers of two through the flat chain, then the batched two-pass kernel forced on,
            // out of place and (where the split is a multiple of the strip width) in place.
            let cases = (0..=8).map(|k| (1usize << k, None)).chain([
                (6, Some(false)),
                (64, Some(false)),
                (360, Some(false)),
                (256, Some(true)),
                (1536, Some(true)),
            ]);

            for (n, two_pass) in cases {
                for dir in [Direction::Forward, Direction::Inverse] {
                    let signals: Vec<_> = (0..<C as GenericVector>::LANES)
                        .map(|_| random_signal(n, &mut rng))
                        .collect();

                    let got = run_generic_with::<C>(&signals, dir, two_pass);

                    for (lane, (out, signal)) in got.iter().zip(&signals).enumerate() {
                        let want = oracle(signal, dir);

                        assert_close(
                            out,
                            &want,
                            tol::<RealElement<C>>(n),
                            &format!("{} lane {lane} N={n} {dir:?} two-pass {two_pass:?}", $label),
                        );
                    }
                }
            }
        }};
    }

    // Scalar backend: LANES = 1, the degenerate case every kernel must still handle.
    check!("scalar f32x1", Complex<Vector<f32>>);
    check!("scalar f64x1", Complex<Vector<f64>>);

    // The scalar backend's wider (fully emulated) widths.
    check!("scalar f32x4 (emulated)", Complex<Vector<<Scalar as Simd>::f32x4>>);

    // Native widths.
    check!("v1 f32x4", Complex<Vector<<X86V1 as Simd>::f32x4>>);
    check!("v1 f64x2", Complex<Vector<<X86V1 as Simd>::f64x2>>);
    check!("v2 f32x4", Complex<Vector<<X86V2 as Simd>::f32x4>>);
    check!("v2 f64x2", Complex<Vector<<X86V2 as Simd>::f64x2>>);
    check!("v3 f32x8", Complex<Vector<<X86V3 as Simd>::f32x8>>);
    check!("v3 f64x4", Complex<Vector<<X86V3 as Simd>::f64x4>>);

    // Emulated (ArrayRegister) widths: wider than the backend's native register.
    check!("v2 f32x8 (emulated)", Complex<Vector<<X86V2 as Simd>::f32x8>>);
    check!("v3 f32x16 (emulated)", Complex<Vector<<X86V3 as Simd>::f32x16>>);
}
