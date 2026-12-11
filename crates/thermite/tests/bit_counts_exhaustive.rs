//! Exhaustive check of the 32-bit bit-count polyfills over every `u32` input.
//!
//! `leading_zeros`, `ilog2p1` and `trailing_zeros` go through the f32 exponent,
//! whose exactness rests on a rounding argument (see `_mm_lzcnt_epi32x_v1`), so
//! every pattern is checked rather than a sample. The 2^32 inputs are split
//! into `CHUNKS` tests so the runner spreads them across cores. Expected
//! values come from the scalar `u32` methods.
//!
//! The 64-bit forms (f64 exponent, inverted nibble table) cannot be swept, so
//! `sweep_u64` covers every bit position's boundary patterns plus 2^21 values
//! spread over all magnitudes. 8- and 16-bit inputs are exhaustive.
//!
//! Run in release: `cargo nextest run -p thermite --release --test bit_counts_exhaustive`.
//! On wasm: `just wasm-test "--release --test bit_counts_exhaustive"`.
#![cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use thermite::backend::x86_v3::arch;

const CHUNKS: u64 = 64;
const PER_CHUNK: u64 = (1u64 << 32) / CHUNKS;

#[inline(always)]
fn expected(x: u32) -> [u32; 3] {
    let lz = x.leading_zeros();
    [lz, 32 - lz, x.trailing_zeros()]
}

#[inline(always)]
fn expected64(x: u64) -> [u64; 3] {
    let lz = x.leading_zeros() as u64;
    [lz, 64 - lz, x.trailing_zeros() as u64]
}

/// 64-bit inputs can't be swept, so cover every top-bit and low-bit position:
/// runs of ones and their neighbours at every `k` (the f64 path's rounding and
/// half-boundary cases), plus xorshift values shifted to every magnitude.
fn inputs64() -> Vec<u64> {
    // Includes 0 and MAX (`k = 0`), and the length stays a multiple of 4.
    let mut v = Vec::new();
    for k in 0..64 {
        let p = 1u64 << k;
        v.extend([
            p,
            p - 1,
            p | 1,
            p | (p - 1),
            !p,
            !(p - 1),
            p | (p >> 1),
            (p - 1) << (63 - k),
        ]);
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..1 << 20 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(s >> (s % 64));
        v.push(s << (s.rotate_left(17) % 64));
    }
    v
}

fn check64(label: &str, xs: &[u64], got: &[[u64; 3]]) {
    assert_eq!(xs.len(), got.len(), "{label}: result count");
    for (&x, &g) in xs.iter().zip(got) {
        assert_eq!(
            g,
            expected64(x),
            "{label}: x = {x:#018x}: expected [lz, ilog2p1, tz], got {g:?}"
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn sweep_128(start: u32) -> Option<(u32, [u32; 3], [u32; 3])> {
    unsafe {
        let step = _mm_setr_epi32(0, 1, 2, 3);
        let mut base = start;
        for _ in 0..PER_CHUNK / 4 {
            let v = _mm_add_epi32(_mm_set1_epi32(base as i32), step);
            let got = [
                arch::_mm_lzcnt_epi32x_v1(v),
                arch::_mm_ilog2p1_epi32x_v1(v),
                arch::_mm_tzcnt_epi32x_v1(v),
            ];
            let mut out = [[0u32; 4]; 3];
            for (o, g) in out.iter_mut().zip(got) {
                _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, g);
            }
            for lane in 0..4 {
                let x = base.wrapping_add(lane as u32);
                let e = expected(x);
                let g = [out[0][lane], out[1][lane], out[2][lane]];
                if g != e {
                    return Some((x, e, g));
                }
            }
            base = base.wrapping_add(4);
        }
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,lzcnt,bmi1")]
unsafe fn sweep_256(start: u32) -> Option<(u32, [u32; 3], [u32; 3])> {
    unsafe {
        let step = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut base = start;
        for _ in 0..PER_CHUNK / 8 {
            let v = _mm256_add_epi32(_mm256_set1_epi32(base as i32), step);
            let got = [
                arch::_mm256_lzcnt_epi32x_v3(v),
                arch::_mm256_ilog2p1_epi32x_v3(v),
                arch::_mm256_tzcnt_epi32x_v3(v),
            ];
            let mut out = [[0u32; 8]; 3];
            for (o, g) in out.iter_mut().zip(got) {
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, g);
            }
            for lane in 0..8 {
                let x = base.wrapping_add(lane as u32);
                let e = expected(x);
                let g = [out[0][lane], out[1][lane], out[2][lane]];
                if g != e {
                    return Some((x, e, g));
                }
            }
            base = base.wrapping_add(8);
        }
        None
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use core::arch::wasm32::*;

    use thermite::backend::wasm::arch;

    pub fn sweep_32(start: u32) -> Option<(u32, [u32; 3], [u32; 3])> {
        let step = u32x4(0, 1, 2, 3);
        let mut base = start;
        for _ in 0..super::PER_CHUNK / 4 {
            let v = i32x4_add(u32x4_splat(base), step);
            let got = [
                arch::wasm_lzcnt_u32x4(v),
                arch::wasm_ilog2p1_u32x4(v),
                arch::wasm_tzcnt_u32x4(v),
            ];
            for lane in 0..4 {
                let x = base.wrapping_add(lane as u32);
                let e = super::expected(x);
                let g = got.map(|r| {
                    let a: [u32; 4] = unsafe { core::mem::transmute(r) };
                    a[lane]
                });
                if g != e {
                    return Some((x, e, g));
                }
            }
            base = base.wrapping_add(4);
        }
        None
    }

    #[test]
    fn exhaustive_u8() {
        for x in 0..=255u8 {
            let v = u8x16_splat(x);
            let got: [[u8; 16]; 3] = unsafe {
                core::mem::transmute([
                    arch::wasm_lzcnt_u8x16(v),
                    arch::wasm_ilog2p1_u8x16(v),
                    arch::wasm_tzcnt_u8x16(v),
                ])
            };
            let lz = x.leading_zeros() as u8;
            let want = [lz, 8 - lz, x.trailing_zeros() as u8];
            for (g, w) in got.iter().zip(want) {
                assert!(g.iter().all(|&b| b == w), "x = {x:#04x}: want {want:?}, got {got:?}");
            }
        }
    }

    #[test]
    fn sweep_u64() {
        let xs = super::inputs64();
        let mut got = Vec::new();
        for c in xs.chunks_exact(2) {
            let v = u64x2(c[0], c[1]);
            let r: [[u64; 2]; 3] = unsafe {
                core::mem::transmute([
                    arch::wasm_lzcnt_u64x2(v),
                    arch::wasm_ilog2p1_u64x2(v),
                    arch::wasm_tzcnt_u64x2(v),
                ])
            };
            let pop: [u64; 2] = unsafe { core::mem::transmute(arch::wasm_popcnt_u64x2(v)) };
            for lane in 0..2 {
                got.push([r[0][lane], r[1][lane], r[2][lane]]);
                assert_eq!(
                    pop[lane],
                    c[lane].count_ones() as u64,
                    "wasm popcnt: x = {:#018x}",
                    c[lane]
                );
            }
        }
        super::check64("wasm", &xs, &got);
    }

    #[test]
    fn exhaustive_u16() {
        for x in 0..=u16::MAX {
            let v = u16x8_splat(x);
            let got: [[u16; 8]; 2] =
                unsafe { core::mem::transmute([arch::wasm_lzcnt_u16x8(v), arch::wasm_tzcnt_u16x8(v)]) };
            let want = [x.leading_zeros() as u16, x.trailing_zeros() as u16];
            for (g, w) in got.iter().zip(want) {
                assert!(g.iter().all(|&b| b == w), "x = {x:#06x}: want {want:?}, got {got:?}");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_small {
    use core::arch::x86_64::*;

    use thermite::backend::x86_v3::arch;

    #[target_feature(enable = "avx2")]
    unsafe fn u8_all() {
        unsafe {
            for x in 0..=255u8 {
                let v = _mm_set1_epi8(x as i8);
                let w = _mm256_set1_epi8(x as i8);
                let lz = x.leading_zeros() as u8;
                let want = [lz, 8 - lz, x.trailing_zeros() as u8];
                let got128: [[u8; 16]; 3] = core::mem::transmute([
                    arch::_mm_lzcnt_epi8x_v2(v),
                    arch::_mm_ilog2p1_epi8x_v2(v),
                    arch::_mm_tzcnt_epi8x_v2(v),
                ]);
                let got256: [[u8; 32]; 3] = core::mem::transmute([
                    arch::_mm256_lzcnt_epi8x_v3(w),
                    arch::_mm256_ilog2p1_epi8x_v3(w),
                    arch::_mm256_tzcnt_epi8x_v3(w),
                ]);
                for k in 0..3 {
                    assert!(
                        got128[k].iter().all(|&b| b == want[k]),
                        "128 x = {x:#04x}: want {want:?}, op {k}"
                    );
                    assert!(
                        got256[k].iter().all(|&b| b == want[k]),
                        "256 x = {x:#04x}: want {want:?}, op {k}"
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn u16_all() {
        unsafe {
            for x in 0..=u16::MAX {
                let want = x.leading_zeros() as u16;
                let g128: [u16; 8] = core::mem::transmute(arch::_mm_lzcnt_epi16x_v2(_mm_set1_epi16(x as i16)));
                let g256: [u16; 16] = core::mem::transmute(arch::_mm256_lzcnt_epi16x_v3(_mm256_set1_epi16(x as i16)));
                assert!(
                    g128.iter().all(|&b| b == want),
                    "128 x = {x:#06x}: want lz {want}, got {g128:?}"
                );
                assert!(
                    g256.iter().all(|&b| b == want),
                    "256 x = {x:#06x}: want lz {want}, got {g256:?}"
                );

                let want = x.trailing_zeros() as u16;
                let g128: [u16; 8] = core::mem::transmute(arch::_mm_tzcnt_epi16x_v2(_mm_set1_epi16(x as i16)));
                let g256: [u16; 16] = core::mem::transmute(arch::_mm256_tzcnt_epi16x_v3(_mm256_set1_epi16(x as i16)));
                assert!(
                    g128.iter().all(|&b| b == want),
                    "128 x = {x:#06x}: want tz {want}, got {g128:?}"
                );
                assert!(
                    g256.iter().all(|&b| b == want),
                    "256 x = {x:#06x}: want tz {want}, got {g256:?}"
                );
            }
        }
    }

    /// The 64-bit polyfills: v1 and v2 `leading_zeros`/`ilog2p1` (each paired
    /// with the v2 `trailing_zeros`, v1 has none), and the 256-bit v3 trio.
    #[target_feature(enable = "avx2")]
    unsafe fn u64_all() {
        unsafe {
            let xs = super::inputs64();
            let (mut v1, mut v2, mut v3) = (Vec::new(), Vec::new(), Vec::new());
            for c in xs.chunks_exact(4) {
                let w = _mm256_loadu_si256(c.as_ptr().cast());
                for h in [_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w)] {
                    let tz = arch::_mm_tzcnt_epi64x_v2(h);
                    let r1: [[u64; 2]; 3] =
                        core::mem::transmute([arch::_mm_lzcnt_epi64x_v1(h), arch::_mm_ilog2p1_epi64x_v1(h), tz]);
                    let r2: [[u64; 2]; 3] =
                        core::mem::transmute([arch::_mm_lzcnt_epi64x_v2(h), arch::_mm_ilog2p1_epi64x_v2(h), tz]);
                    for lane in 0..2 {
                        v1.push([r1[0][lane], r1[1][lane], r1[2][lane]]);
                        v2.push([r2[0][lane], r2[1][lane], r2[2][lane]]);
                    }
                }
                let r3: [[u64; 4]; 3] = core::mem::transmute([
                    arch::_mm256_lzcnt_epi64x_v3(w),
                    arch::_mm256_ilog2p1_epi64x_v3(w),
                    arch::_mm256_tzcnt_epi64x_v3(w),
                ]);
                for lane in 0..4 {
                    v3.push([r3[0][lane], r3[1][lane], r3[2][lane]]);
                }
            }
            super::check64("128-bit v1", &xs, &v1);
            super::check64("128-bit v2", &xs, &v2);
            super::check64("256-bit v3", &xs, &v3);
        }
    }

    #[test]
    fn sweep_u64() {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { u64_all() }
        }
    }

    #[test]
    fn exhaustive_u8() {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { u8_all() }
        }
    }

    #[test]
    fn exhaustive_u16() {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { u16_all() }
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn run_chunk(chunk: u64) {
    let start = (chunk * PER_CHUNK) as u32;
    if let Some((x, e, g)) = wasm::sweep_32(start) {
        panic!("wasm: x = {x:#010x}: expected [lz, ilog2p1, tz] = {e:?}, got {g:?}");
    }
}

#[cfg(target_arch = "x86_64")]
fn run_chunk(chunk: u64) {
    let start = (chunk * PER_CHUNK) as u32;
    if let Some((x, e, g)) = unsafe { sweep_128(start) } {
        panic!("128-bit: x = {x:#010x}: expected [lz, ilog2p1, tz] = {e:?}, got {g:?}");
    }
    if !std::arch::is_x86_feature_detected!("avx2") {
        eprintln!("skipping 256-bit: no AVX2");
        return;
    }
    if let Some((x, e, g)) = unsafe { sweep_256(start) } {
        panic!("256-bit: x = {x:#010x}: expected [lz, ilog2p1, tz] = {e:?}, got {g:?}");
    }
}

macro_rules! chunks {
    ($($name:ident = $i:expr),* $(,)?) => {$(
        #[test]
        fn $name() {
            run_chunk($i);
        }
    )*};
}

chunks!(
    c00 = 0,
    c01 = 1,
    c02 = 2,
    c03 = 3,
    c04 = 4,
    c05 = 5,
    c06 = 6,
    c07 = 7,
    c08 = 8,
    c09 = 9,
    c10 = 10,
    c11 = 11,
    c12 = 12,
    c13 = 13,
    c14 = 14,
    c15 = 15,
    c16 = 16,
    c17 = 17,
    c18 = 18,
    c19 = 19,
    c20 = 20,
    c21 = 21,
    c22 = 22,
    c23 = 23,
    c24 = 24,
    c25 = 25,
    c26 = 26,
    c27 = 27,
    c28 = 28,
    c29 = 29,
    c30 = 30,
    c31 = 31,
    c32 = 32,
    c33 = 33,
    c34 = 34,
    c35 = 35,
    c36 = 36,
    c37 = 37,
    c38 = 38,
    c39 = 39,
    c40 = 40,
    c41 = 41,
    c42 = 42,
    c43 = 43,
    c44 = 44,
    c45 = 45,
    c46 = 46,
    c47 = 47,
    c48 = 48,
    c49 = 49,
    c50 = 50,
    c51 = 51,
    c52 = 52,
    c53 = 53,
    c54 = 54,
    c55 = 55,
    c56 = 56,
    c57 = 57,
    c58 = 58,
    c59 = 59,
    c60 = 60,
    c61 = 61,
    c62 = 62,
    c63 = 63,
);
