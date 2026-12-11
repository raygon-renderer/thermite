//! Ambisonic weight encoding at 3rd order on AVX2 `f32x8` (8 voices per call).
//!
//! Every measured loop runs inside an `#[target_feature(enable = "avx2,fma")]`
//! function so the kernels inline with their intrinsics. Driving x86_v3 code straight
//! from a Criterion closure compiles it without AVX2, and every intrinsic becomes an
//! out-of-line call, which measures call overhead rather than the kernel.
//!
//! Compared on the same inputs in one process:
//! - `encode/folded`: the shipped `Encoder`, SN3D gains folded into a runtime SH table,
//!   evaluated by `spherical_harmonics_with`.
//! - `encode/const+gains`: the unfolded form, the unrolled compile-time SH kernel then
//!   16 gain multiplies, with the same transposes and stores.
//! - `sh/const`, `sh/with`: the raw SH evaluations alone.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use thermite::backend::x86_v3::X86V3;
use thermite::generic_array::GenericArray;
use thermite::prelude::*;
use thermite_audio::spatial::ambisonics::Encoder;
use thermite_special::{RealSpecialMath, ShTable};

type V = Vector<<X86V3 as Simd>::f32x8>;
const L: usize = 3;
const N: usize = 16;

/// A spread of unit directions, eight per vector, so nothing folds.
fn directions(count: usize) -> Vec<(V, V, V)> {
    (0..count)
        .map(|i| {
            let mut c = [[0.0f32; 8]; 3];
            for q in 0..8 {
                let t = (i * 8 + q) as f32 * 0.7391 + 0.13;
                let u = (i * 8 + q) as f32 * 1.3247 + 0.29;
                let (st, ct) = t.sin_cos();
                let (su, cu) = u.sin_cos();
                (c[0][q], c[1][q], c[2][q]) = (st * cu, st * su, ct);
            }
            (V::from_slice(&c[0]), V::from_slice(&c[1]), V::from_slice(&c[2]))
        })
        .collect()
}

#[target_feature(enable = "avx2,fma")]
fn encode_folded(enc: &Encoder<V, L, N>, dirs: &[(V, V, V)], out: &mut [f32; 8 * N]) {
    for &(x, y, z) in dirs {
        enc.encode(black_box(x), y, z, out);
        black_box(&*out);
    }
}

#[target_feature(enable = "avx2,fma")]
fn encode_const_gains(gains: &[V; N], dirs: &[(V, V, V)], out: &mut [f32; 8 * N]) {
    for &(x, y, z) in dirs {
        let mut sh = [V::ZERO; N];
        V::spherical_harmonics::<L, N, false>(black_box(x), y, z, &mut sh);
        for c in 0..N {
            sh[c] = sh[c] * gains[c];
        }
        for base in [0, 8] {
            let t = V::transpose_lanes(GenericArray::from_slice(&sh[base..base + 8]).clone());
            for q in 0..8 {
                t[q].copy_to_slice(&mut out[q * N + base..][..8]);
            }
        }
        black_box(&*out);
    }
}

#[target_feature(enable = "avx2,fma")]
fn sh_const(dirs: &[(V, V, V)], out: &mut [V; N]) {
    for &(x, y, z) in dirs {
        V::spherical_harmonics::<L, N, false>(black_box(x), y, z, out);
        black_box(&*out);
    }
}

#[target_feature(enable = "avx2,fma")]
fn sh_with(table: &ShTable<V, N>, dirs: &[(V, V, V)], out: &mut [V; N]) {
    for &(x, y, z) in dirs {
        V::spherical_harmonics_with::<L, N>(table, black_box(x), y, z, out);
        black_box(&*out);
    }
}

fn bench(c: &mut Criterion) {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let dirs = directions(256);

    let enc = Encoder::<V, L, N>::new();
    let mut gains = [V::ZERO; N];
    for l in 0..=L {
        let g = (4.0 * std::f32::consts::PI / (2 * l + 1) as f32).sqrt();
        for ch in l * l..(l + 1) * (l + 1) {
            gains[ch] = V::splat(g);
        }
    }
    let mut table = ShTable::<V, N>::zeroed();
    V::spherical_harmonics_table::<L, N, false>(&mut table);

    let mut group = c.benchmark_group("ambisonics/L3/f32x8");
    group.throughput(criterion::Throughput::Elements((dirs.len() * V::LANES) as u64));

    // SAFETY (all four): AVX2 and FMA are asserted present above.
    group.bench_function("encode/folded", |b| {
        let mut out = [0.0f32; 8 * N];
        b.iter(|| unsafe { encode_folded(&enc, &dirs, &mut out) })
    });
    group.bench_function("encode/const+gains", |b| {
        let mut out = [0.0f32; 8 * N];
        b.iter(|| unsafe { encode_const_gains(&gains, &dirs, &mut out) })
    });
    group.bench_function("sh/const", |b| {
        let mut out = [V::ZERO; N];
        b.iter(|| unsafe { sh_const(&dirs, &mut out) })
    });
    group.bench_function("sh/with", |b| {
        let mut out = [V::ZERO; N];
        b.iter(|| unsafe { sh_with(&table, &dirs, &mut out) })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
