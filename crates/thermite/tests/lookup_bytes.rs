//! `lookup` across element widths, oracled against a plain Rust indexing loop.
//! The length sweeps hit every arm of the x86 overrides:
//!
//! - bytes (v2/v3 `pshufb`): exact 16/32/48/64 blocks, the overlapping last block
//!   of other lengths up to 64, the padded copy under 16; past 64 (128 on AVX-512),
//!   four clamped dword gathers on v3/v4 and the scalar loop on v2. 300 exceeds
//!   what a `u8` index can reach.
//! - 16-bit (v2/v3 via the byte path up to 32 entries, v3/v4 clamped dword-gather
//!   pairs past the shuffle range): 2 and 65536 are the clamp's extremes, and
//!   70000 exceeds what a `u16` index can reach.
//! - 32/64-bit: in-register permute up to `LANES` entries, hardware gather past it.
//!
//! Every index used here is in range, as `Register::lookup`'s safety contract
//! requires. The overrides do not clamp or mask, so out-of-range indices are
//! deliberately not exercised.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::Vector;
use thermite::simd::{NativeSimd, Simd};
use thermite::vector::GenericVector;

const BYTE_LENS: &[usize] = &[
    1, 5, 15, 16, 17, 20, 31, 32, 33, 40, 47, 48, 49, 63, 64, 65, 100, 255, 256, 300,
];
const WORD_LENS: &[usize] = &[
    1, 2, 7, 8, 9, 16, 17, 24, 31, 32, 33, 63, 64, 65, 100, 1000, 65536, 70000,
];
const WIDE_LENS: &[usize] = &[1, 2, 3, 4, 5, 8, 9, 16, 17, 100, 1000];

/// Table values in `0..=127`, so one generator serves every element type.
/// Neighbouring entries always differ, so a lane that reads the adjacent element
/// (the gather pairs' failure mode) shows up as a mismatch.
fn table_value(i: usize) -> i8 {
    ((i * 5 + 11) % 128) as i8
}

/// Index rows for a table whose reachable prefix is `reach` entries: rotations
/// at strides 1/3/7 (every offset for small tables, both ends for large ones),
/// constant rows at the ends, and rows alternating `0` with `reach - 1` so both
/// lane parities see both ends.
fn index_rows(reach: usize, lanes: usize) -> Vec<Vec<usize>> {
    let offsets: Vec<usize> = if reach <= 128 {
        (0..reach).collect()
    } else {
        (0..64).chain(reach - 64..reach).collect()
    };

    let mut rows: Vec<Vec<usize>> = Vec::new();
    for stride in [1usize, 3, 7] {
        for &offset in &offsets {
            rows.push((0..lanes).map(|j| (offset + j * stride) % reach).collect());
        }
    }
    rows.push(vec![0; lanes]);
    rows.push(vec![reach - 1; lanes]);
    rows.push((0..lanes).map(|j| if j % 2 == 0 { 0 } else { reach - 1 }).collect());
    rows.push((0..lanes).map(|j| if j % 2 == 0 { reach - 1 } else { 0 }).collect());
    rows
}

#[inline(always)]
fn check_lookup<V>(label: &str, lens: &[usize], index_limit: usize)
where
    V: GenericVector<Element: TryFrom<i8> + PartialEq + core::fmt::Debug + Copy>,
    <V::Unsigned as GenericVector>::Element: TryFrom<usize>,
{
    for &len in lens {
        let table: Vec<V::Element> = (0..len)
            .map(|i| <V::Element as TryFrom<i8>>::try_from(table_value(i)).ok().unwrap())
            .collect();

        for idxs in &index_rows(len.min(index_limit), V::LANES) {
            let elems: Vec<<V::Unsigned as GenericVector>::Element> = idxs
                .iter()
                .map(|&u| {
                    <<V::Unsigned as GenericVector>::Element as TryFrom<usize>>::try_from(u)
                        .ok()
                        .unwrap()
                })
                .collect();

            let got = V::lookup(&table, <V::Unsigned as GenericVector>::from_slice(&elems));
            let got = got.into_array().as_slice().to_vec();

            let want: Vec<V::Element> = idxs.iter().map(|&i| table[i]).collect();

            assert_eq!(got, want, "{label} len={len} indices={idxs:?}");
        }
    }
}

/// An empty table has no first element to fall back to.
#[test]
#[should_panic(expected = "lookup table is empty")]
fn empty_table_panics() {
    type V = Vector<f32>;
    let _ = V::lookup(&[], <<V as GenericVector>::Unsigned as GenericVector>::EMPTY);
}

for_each_backend! {
    fn u8x16<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::u8x16>>(&harness::label::<S>("u8x16"), BYTE_LENS, 256);
    }

    fn i8x16<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::i8x16>>(&harness::label::<S>("i8x16"), BYTE_LENS, 256);
    }

    // The native byte width: 128-bit on SSE/NEON/WASM, u8x32 on AVX2, u8x64 on AVX-512.
    fn u8xn<S: NativeSimd>() {
        check_lookup::<Vector<<S as NativeSimd>::u8xN>>(&harness::label::<S>("u8xN"), BYTE_LENS, 256);
    }

    fn i8xn<S: NativeSimd>() {
        check_lookup::<Vector<<S as NativeSimd>::i8xN>>(&harness::label::<S>("i8xN"), BYTE_LENS, 256);
    }

    fn u16x8<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::u16x8>>(&harness::label::<S>("u16x8"), WORD_LENS, 1 << 16);
    }

    fn i16x8<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::i16x8>>(&harness::label::<S>("i16x8"), WORD_LENS, 1 << 16);
    }

    fn i16x16<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::i16x16>>(&harness::label::<S>("i16x16"), WORD_LENS, 1 << 16);
    }

    fn u16xn<S: NativeSimd>() {
        check_lookup::<Vector<<S as NativeSimd>::u16xN>>(&harness::label::<S>("u16xN"), WORD_LENS, 1 << 16);
    }

    fn i16xn<S: NativeSimd>() {
        check_lookup::<Vector<<S as NativeSimd>::i16xN>>(&harness::label::<S>("i16xN"), WORD_LENS, 1 << 16);
    }

    fn f32xn<S: NativeSimd>() {
        check_lookup::<Vector<<S as NativeSimd>::f32xN>>(&harness::label::<S>("f32xN"), WIDE_LENS, usize::MAX);
    }

    fn u32x4<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::u32x4>>(&harness::label::<S>("u32x4"), WIDE_LENS, usize::MAX);
    }

    fn i64x2<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::i64x2>>(&harness::label::<S>("i64x2"), WIDE_LENS, usize::MAX);
    }

    fn f64x2<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::f64x2>>(&harness::label::<S>("f64x2"), WIDE_LENS, usize::MAX);
    }

    fn u64x4<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::u64x4>>(&harness::label::<S>("u64x4"), WIDE_LENS, usize::MAX);
    }

    fn f64x4<S: Simd>() {
        check_lookup::<Vector<<S as Simd>::f64x4>>(&harness::label::<S>("f64x4"), WIDE_LENS, usize::MAX);
    }

    fn f64xn<S: NativeSimd>() {
        check_lookup::<Vector<<S as NativeSimd>::f64xN>>(&harness::label::<S>("f64xN"), WIDE_LENS, usize::MAX);
    }
}
