//! Coverage for SIMD slice iteration: the `SimdSlice` extension trait
//! (`slice.rs`), the `Unaligned`/`UnalignedMut` iterators (`vector/unaligned.rs`),
//! and the `StreamingVector`/`StreamingVectorMut` handles (`vector/streaming.rs`).
//!
//! Strategy: build `[elem]` filled with `0..n`, run each iteration strategy, and
//! check the result reconstructs (or transforms) the slice exactly. Lengths span
//! the interesting cases: empty, sub-lane, exact multiples, and odd remainders.
//! Values `0..257` and `+-1` are exactly representable in f32/i32, so equality is
//! exact. Every slot below runs on every backend (a slot is native on some and
//! `ArrayRegister`-emulated on others, and the iterators must not care).
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use core::marker::PhantomData;

use thermite::Vector;
use thermite::generic_array::ArrayLength;
use thermite::generic_array::typenum::{U1, U2, U4, U8};
use thermite::map::MapReduceKernel;
use thermite::prelude::*;
use thermite::simd::{Simd, Simd3A};

/// Per-slot context: the vector type, its lane count and the three helpers.
/// Emitted as items at the top of each test body (the concrete stamper allows
/// `type` items because `S` is an alias there).
macro_rules! ctx {
    ($reg:ident, $elem:ty) => {
        type V = Vector<<S as Simd>::$reg>;
        const LANES: usize = <V as GenericVector>::LANES;

        fn lengths() -> Vec<usize> {
            let l = LANES;
            vec![0, 1, l - 1, l, l + 1, 2 * l, 2 * l + 3, 5 * l + 1, 257]
        }
        fn fill(n: usize) -> Vec<$elem> {
            (0..n).map(|i| i as $elem).collect()
        }
        /// Aligned-middle bounds `[hl, end)` of `data`, as found by `align_slice`
        /// (the region with no leading/trailing scalar remainder). Must be computed
        /// from the _same_ allocation it will index, since a different `Vec` of equal
        /// length can have different pointer alignment.
        fn mid_bounds(data: &[$elem]) -> (usize, usize) {
            let (head, _chunks, tail) = data.try_aligned_simd_iter::<V>();
            (head.len(), data.len() - tail.len())
        }
    };
}

macro_rules! try_aligned_shared {
    ($reg:ident, $elem:ty) => {{
        ctx!($reg, $elem);
        for &n in &lengths() {
            let data = fill(n);
            let (head, chunks, tail) = data.try_aligned_simd_iter::<V>();
            assert!(head.len() < LANES, "head >= LANES");
            assert!(tail.len() < LANES, "tail >= LANES");
            let mut recon: Vec<$elem> = head.to_vec();
            for c in chunks {
                recon.extend_from_slice(c.as_slice());
            }
            recon.extend_from_slice(tail);
            assert_eq!(recon, data, "try_aligned reconstruct, n={}", n);
        }
    }};
}

macro_rules! aligned_and_streaming_shared {
    ($reg:ident, $elem:ty) => {{
        ctx!($reg, $elem);
        for &n in &lengths() {
            let data = fill(n);
            let (hl, end) = mid_bounds(&data);
            let mid = &data[hl..end];

            let mut recon = Vec::new();
            for c in mid.aligned_simd_iter::<V>() {
                recon.extend_from_slice(c.as_slice());
            }
            assert_eq!(recon.as_slice(), mid, "aligned_simd_iter, n={}", n);

            let mut recon2 = Vec::new();
            for sv in mid.streaming_simd_iter::<V>() {
                let nt = sv.load();
                let cached = sv.load_cached();
                assert_eq!(nt.as_slice(), cached.as_slice(), "NT vs cached load");
                recon2.extend_from_slice(nt.as_slice());
            }
            assert_eq!(recon2.as_slice(), mid, "streaming load, n={}", n);
        }
    }};
}

macro_rules! aligned_mut_and_streaming_mut {
    ($reg:ident, $elem:ty) => {{
        ctx!($reg, $elem);
        for &n in &lengths() {
            let mut data = fill(n);
            let (hl, end) = mid_bounds(&data);
            let mut expected = data.clone();

            for e in &mut expected[hl..end] {
                *e = *e + 1 as $elem;
            }
            {
                let (_h, chunks, _t) = data.try_aligned_simd_iter_mut::<V>();
                for c in chunks {
                    *c = *c + V::ONE;
                }
            }
            assert_eq!(data, expected, "try_aligned_mut +1, n={}", n);

            for e in &mut expected[hl..end] {
                *e = *e + 1 as $elem;
            }
            {
                let mid = &mut data[hl..end];
                for mut sv in mid.streaming_simd_iter_mut::<V>() {
                    let v = sv.load();
                    sv.store_cached(v); // no-op round-trip through the cached path
                    sv.store(v + V::ONE);
                }
            }
            assert_eq!(data, expected, "streaming_mut +1, n={}", n);

            for e in &mut expected[hl..end] {
                *e = *e - 1 as $elem;
            }
            {
                let mid = &mut data[hl..end];
                for c in mid.aligned_simd_iter_mut::<V>() {
                    *c = *c - V::ONE;
                }
            }
            assert_eq!(data, expected, "aligned_mut -1, n={}", n);
        }
    }};
}

macro_rules! unaligned_shared {
    ($reg:ident, $elem:ty) => {{
        ctx!($reg, $elem);
        for &n in &lengths() {
            let data = fill(n);
            let (it, rem) = data.unaligned_simd_iter::<V>();
            assert!(rem.len() < LANES, "unaligned rem >= LANES");
            assert_eq!(it.len(), n / LANES, "Unaligned::len");
            assert_eq!(it.count(), n / LANES, "Unaligned::count");

            let (itf, rem) = data.unaligned_simd_iter::<V>();
            let mut recon = Vec::new();
            for v in itf {
                recon.extend_from_slice(v.as_slice());
            }
            recon.extend_from_slice(rem);
            assert_eq!(recon, data, "unaligned reconstruct, n={}", n);

            let (itr, _) = data.unaligned_simd_iter::<V>();
            for i in 0..itr.len() {
                let v = itr.read(i).unwrap();
                assert_eq!(v.as_slice(), &data[i * LANES..(i + 1) * LANES], "read({})", i);
            }
            assert!(itr.read(itr.len()).is_none(), "read OOB should be None");
            assert_eq!(itr.as_slice(), &data[..(n / LANES) * LANES], "as_slice");

            let (fa, _) = data.unaligned_simd_iter::<V>();
            let fwd: Vec<Vec<$elem>> = fa.map(|v| v.as_slice().to_vec()).collect();
            let (ba, _) = data.unaligned_simd_iter::<V>();
            let mut bwd: Vec<Vec<$elem>> = ba.rev().map(|v| v.as_slice().to_vec()).collect();
            bwd.reverse();
            assert_eq!(fwd, bwd, "DoubleEnded, n={}", n);

            let (fc, _) = data.unaligned_simd_iter::<V>();
            assert_eq!(fc.fold(0usize, |acc, _| acc + 1), n / LANES, "fold");

            let (hl, endb) = mid_bounds(&data);
            let mid = &data[hl..endb];
            let (mit, mrem) = mid.unaligned_simd_iter::<V>();
            assert_eq!(mrem.len(), 0, "aligned middle has no remainder");
            if endb > hl {
                let aligned = mit.try_aligned().expect("try_aligned should be Some on aligned middle");
                assert_eq!(aligned.len(), (endb - hl) / LANES, "try_aligned len");
            }
        }
    }};
}

macro_rules! unaligned_mut {
    ($reg:ident, $elem:ty) => {{
        ctx!($reg, $elem);
        for &n in &lengths() {
            let mut data = fill(n);
            let full = (n / LANES) * LANES;
            let mut expected = data.clone();
            for e in &mut expected[..full] {
                *e = *e + 1 as $elem;
            }
            {
                // Random access: read/write by vector index.
                let (mut it, _rem) = data.unaligned_simd_iter_mut::<V>();
                let cnt = it.len();
                assert_eq!(cnt, n / LANES, "len");
                for i in 0..cnt {
                    let v = it.read(i).unwrap();
                    assert!(it.write(i, v + V::ONE), "write in-bounds");
                }
                assert!(it.read(cnt).is_none(), "read OOB should be None");
                assert!(!it.write(cnt, V::ZERO), "write OOB should be false");
            }
            assert_eq!(data, expected, "unaligned_mut +1, n={}", n);

            // Iteration: each piece loads and stores its own vector.
            for e in &mut expected[..full] {
                *e = *e + 1 as $elem;
            }
            {
                let (it, _rem) = data.unaligned_simd_iter_mut::<V>();
                let it = it.into_iter();
                assert_eq!(it.len(), n / LANES, "iter len");
                for mut v in it {
                    v.store(v.load() + V::ONE);
                }
            }
            assert_eq!(data, expected, "unaligned_mut iter +1, n={}", n);

            // Back to front, subtracting: every piece visited once, in reverse.
            for e in &mut expected[..full] {
                *e = *e - 1 as $elem;
            }
            {
                let (it, _rem) = data.unaligned_simd_iter_mut::<V>();
                for mut v in it.into_iter().rev() {
                    v.store(v.load() - V::ONE);
                }
            }
            assert_eq!(data, expected, "unaligned_mut rev -1, n={}", n);
        }
    }};
}

/// `try_aligned` on an aligned slice: `Some` covering every whole vector for
/// unpadded types, `None` for padded ones (a `[V]` would stride past the data).
macro_rules! try_aligned_padding {
    ($t:ty, $elem:ty) => {{
        type V = Vector<$t>;
        const LANES: usize = <V as GenericVector>::LANES;
        let padded = size_of::<V>() != LANES * size_of::<$elem>();

        let mut data: Vec<$elem> = (0..8 * LANES + 16).map(|i| i as $elem).collect();
        let off = data.as_ptr().align_offset(align_of::<V>());
        let span = &mut data[off..off + 4 * LANES];

        let (it, _) = span.unaligned_simd_iter::<V>();
        match it.try_aligned() {
            Some(v) => {
                assert!(!padded, "try_aligned on a padded type");
                assert_eq!(v.len(), 4, "try_aligned len");
            }
            None => assert!(padded, "try_aligned None on an aligned unpadded slice"),
        }

        let (it, _) = span.unaligned_simd_iter_mut::<V>();
        match it.try_aligned_mut() {
            Ok(v) => {
                assert!(!padded, "try_aligned_mut on a padded type");
                assert_eq!(v.len(), 4, "try_aligned_mut len");
            }
            Err(_) => assert!(padded, "try_aligned_mut Err on an aligned unpadded slice"),
        }
    }};
}

/// Every slot, for one of the per-strategy macros above.
macro_rules! all_slots {
    ($m:ident) => {{
        $m!(f32x4, f32);
        $m!(f32x8, f32);
        $m!(f32x16, f32);
        $m!(f64x2, f64);
        $m!(f64x4, f64);
        $m!(i32x8, i32);
        $m!(i64x2, i64);
        $m!(i64x4, i64);
        $m!(u64x2, u64);
        $m!(u64x4, u64);
    }};
}

for_each_backend_concrete! {
    fn try_aligned_shared() { all_slots!(try_aligned_shared) }
    fn aligned_and_streaming_shared() { all_slots!(aligned_and_streaming_shared) }
    fn aligned_mut_and_streaming_mut() { all_slots!(aligned_mut_and_streaming_mut) }
    fn unaligned_shared() { all_slots!(unaligned_shared) }
    fn unaligned_mut() { all_slots!(unaligned_mut) }

    fn try_aligned_padded() {
        try_aligned_padding!(<S as Simd>::f32x4, f32);
        try_aligned_padding!(<S as Simd>::f32x2, f32);
        try_aligned_padding!(<S as Simd3A>::f32x3A, f32);
        try_aligned_padding!(<S as Simd3A>::i64x3A, i64);
    }

    #[should_panic]
    fn aligned_panics_on_remainder() {
        ctx!(f32x8, f32);
        let data = fill(2 * LANES + 1);
        let _ = data.aligned_simd_iter::<V>().count();
    }

    fn map_slices_all_lengths() {
        map_slices_case!(<S as Simd>::f32x4, f32);
        map_slices_case!(<S as Simd>::f32x8, f32);
        map_slices_case!(<S as Simd>::f32x16, f32);
        map_slices_case!(<S as Simd>::f64x2, f64);
        map_slices_case!(<S as Simd>::f64x4, f64);
        map_slices_case!(<S as Simd>::i32x8, i32);
        map_slices_case!(<S as Simd>::i64x4, i64);
        map_slices_case!(<S as Simd3A>::f32x3A, f32);
        map_slices_case!(<S as Simd3A>::i64x3A, i64);
    }

    #[should_panic]
    fn map_slices_panics_on_length_mismatch() {
        let x = [1.0f32; 5];
        let mut out = [0.0f32; 4];
        thermite::map::map_slices::<Vector<<S as Simd>::f32x4>, _, 2, 1>([&x, &x], [&mut out], &Lin);
    }

    fn map_reduce_all_lengths() {
        map_reduce_case!(<S as Simd>::f32x4, f32);
        map_reduce_case!(<S as Simd>::f32x8, f32);
        map_reduce_case!(<S as Simd>::f32x16, f32);
        map_reduce_case!(<S as Simd>::f64x2, f64);
        map_reduce_case!(<S as Simd>::f64x4, f64);
        map_reduce_case!(<S as Simd>::i32x8, i32);
        map_reduce_case!(<S as Simd>::i64x4, i64);
        map_reduce_case!(<S as Simd3A>::f32x3A, f32);
        map_reduce_case!(<S as Simd3A>::i64x3A, i64);
    }

    #[should_panic]
    fn map_reduce_panics_on_length_mismatch() {
        let x = [1.0f32; 5];
        let y = [1.0f32; 4];
        let mut out = [0.0f32; 5];
        let mut out2 = [0.0f32; 5];
        let _ = thermite::map::map_reduce_slices::<Vector<<S as Simd>::f32x4>, _, 2, 2, 2>(
            [&x, &y],
            [&mut out, &mut out2],
            &Fold::<U1>(PhantomData),
        );
    }
}

/// `([a + 1, b], [a + b, a - b])`: two accumulators and two outputs. The first
/// contribution is 1 on the zero padding, so a tail lane that leaked into the
/// accumulator would change the sum.
struct Fold<U>(PhantomData<U>);

impl<V: NumericVector, U: ArrayLength> MapReduceKernel<V, 2, 2, 2> for Fold<U> {
    type Output = (V::Element, V::Element);
    type Unroll = U;

    #[inline(always)]
    fn identity(&self) -> [V; 2] {
        [V::ZERO, V::ZERO]
    }

    #[inline(always)]
    fn map(&self, [a, b]: [V; 2]) -> ([V; 2], [V; 2]) {
        ([a + V::ONE, b], [a + b, a - b])
    }

    #[inline(always)]
    fn reduce(&self, [s, t]: [V; 2], [c, d]: [V; 2]) -> [V; 2] {
        [s + c, t + d]
    }

    #[inline(always)]
    fn finish(&self, [s, t]: [V; 2]) -> (V::Element, V::Element) {
        (s.sum_elements(), t.sum_elements())
    }
}

/// `map_reduce_slices` / `map_reduce_slices_mut` (and `_unchecked`) over every
/// length class and unroll, against scalar folds of the inputs. Integer-valued
/// data keeps every float sum exact. Also checks nothing past each slice changes.
macro_rules! map_reduce_case {
    ($reg:ty, $elem:ty) => {{
        map_reduce_case!(@u $reg, $elem, U1);
        map_reduce_case!(@u $reg, $elem, U2);
        map_reduce_case!(@u $reg, $elem, U4);
        map_reduce_case!(@u $reg, $elem, U8);
    }};
    (@u $reg:ty, $elem:ty, $U:ty) => {{
        type V = Vector<$reg>;
        let l = <V as GenericVector>::LANES;
        let what = concat!(stringify!($reg), " ", stringify!($U));

        for n in [0, 1, l - 1, l, l + 1, 2 * l, 2 * l + 3, 5 * l + 1, 8 * l, 8 * l + 5, 17 * l + 3, 257] {
            let x: Vec<$elem> = (0..n).map(|i| i as $elem).collect();
            let y: Vec<$elem> = (0..n).map(|i| (3 * i + 1) as $elem).collect();

            let mut sx = 0 as $elem;
            let mut sy = 0 as $elem;
            for i in 0..n {
                sx += x[i] + 1 as $elem;
                sy += y[i];
            }

            let kernel = Fold::<$U>(PhantomData);

            let mut o1 = vec![-7 as $elem; n + 1];
            let mut o2 = vec![-7 as $elem; n + 1];
            let r = thermite::map::map_reduce_slices::<V, _, 2, 2, 2>([&x, &y], [&mut o1[..n], &mut o2[..n]], &kernel);
            assert_eq!(r, (sx, sy), "{what}: map_reduce_slices n={n}");
            for i in 0..n {
                assert_eq!((o1[i], o2[i]), (x[i] + y[i], x[i] - y[i]), "{what}: map_reduce_slices n={n} i={i}");
            }
            assert_eq!((o1[n], o2[n]), (-7 as $elem, -7 as $elem), "{what}: map_reduce_slices wrote past n={n}");

            let (mut u1, mut u2) = (vec![0 as $elem; n], vec![0 as $elem; n]);
            let r = unsafe {
                thermite::map::map_reduce_slices_unchecked::<V, _, 2, 2, 2>([&x, &y], [&mut u1, &mut u2], &kernel)
            };
            assert_eq!((r, &u1[..], &u2[..]), ((sx, sy), &o1[..n], &o2[..n]), "{what}: map_reduce_slices_unchecked n={n}");

            let mut a = x.clone();
            let mut b = y.clone();
            a.push(-7 as $elem);
            b.push(-7 as $elem);
            let r = thermite::map::map_reduce_slices_mut::<V, _, 2, 2>([&mut a[..n], &mut b[..n]], &kernel);
            assert_eq!(r, (sx, sy), "{what}: map_reduce_slices_mut n={n}");
            assert_eq!((&a[..n], &b[..n]), (&o1[..n], &o2[..n]), "{what}: map_reduce_slices_mut n={n}");
            assert_eq!((a[n], b[n]), (-7 as $elem, -7 as $elem), "{what}: map_reduce_slices_mut wrote past n={n}");

            let (mut a2, mut b2) = (x.clone(), y.clone());
            let r = unsafe { thermite::map::map_reduce_slices_mut_unchecked::<V, _, 2, 2>([&mut a2, &mut b2], &kernel) };
            assert_eq!((r, &a2[..], &b2[..]), ((sx, sy), &o1[..n], &o2[..n]), "{what}: map_reduce_slices_mut_unchecked n={n}");
        }
    }};
}
use map_reduce_case;

/// `2x + y`: two inputs, one output.
struct Lin;

impl<V: NumericVector> thermite::map::MapKernel<V, 2, 1> for Lin {
    #[inline(always)]
    fn map(&self, [x, y]: [V; 2]) -> [V; 1] {
        [x + x + y]
    }
}

/// `(a + b, a - b)`: in place, every output depends on both inputs, so a block
/// that wrote before reading would be caught.
struct SumDiff;

impl<V: NumericVector> thermite::map::MapKernel<V, 2, 2> for SumDiff {
    #[inline(always)]
    fn map(&self, [a, b]: [V; 2]) -> [V; 2] {
        [a + b, a - b]
    }
}

/// `map_slices` and `map_slices_mut` over every length class, checked element by
/// element against the same arithmetic done on the inputs. Also checks that
/// nothing past each slice changes (the slices are windows into longer buffers).
macro_rules! map_slices_case {
    ($reg:ty, $elem:ty) => {{
        type V = Vector<$reg>;
        let l = <V as GenericVector>::LANES;

        for n in [0, 1, l - 1, l, l + 1, 2 * l, 2 * l + 3, 5 * l + 1, 257] {
            let x: Vec<$elem> = (0..n).map(|i| i as $elem).collect();
            let y: Vec<$elem> = (0..n).map(|i| (3 * i + 1) as $elem).collect();

            // One guard element after the output window.
            let mut out = vec![-7 as $elem; n + 1];
            thermite::map::map_slices::<V, _, 2, 1>([&x, &y], [&mut out[..n]], &Lin);
            for i in 0..n {
                assert_eq!(
                    out[i],
                    x[i] + x[i] + y[i],
                    "{}: map_slices n={n} i={i}",
                    stringify!($reg)
                );
            }
            assert_eq!(out[n], -7 as $elem, "{}: map_slices wrote past n={n}", stringify!($reg));

            let mut out2 = vec![-7 as $elem; n];
            unsafe { thermite::map::map_slices_unchecked::<V, _, 2, 1>([&x, &y], [&mut out2], &Lin) };
            assert_eq!(out2, out[..n], "{}: map_slices_unchecked n={n}", stringify!($reg));

            let mut a = x.clone();
            let mut b = y.clone();
            a.push(-7 as $elem);
            b.push(-7 as $elem);
            thermite::map::map_slices_mut::<V, _, 2>([&mut a[..n], &mut b[..n]], &SumDiff);
            for i in 0..n {
                assert_eq!(
                    a[i],
                    x[i] + y[i],
                    "{}: map_slices_mut sum n={n} i={i}",
                    stringify!($reg)
                );
                assert_eq!(
                    b[i],
                    x[i] - y[i],
                    "{}: map_slices_mut diff n={n} i={i}",
                    stringify!($reg)
                );
            }
            assert_eq!(
                (a[n], b[n]),
                (-7 as $elem, -7 as $elem),
                "{}: map_slices_mut wrote past n={n}",
                stringify!($reg)
            );

            let (mut a2, mut b2) = (x.clone(), y.clone());
            unsafe { thermite::map::map_slices_mut_unchecked::<V, _, 2>([&mut a2, &mut b2], &SumDiff) };
            assert_eq!(
                (&a2[..], &b2[..]),
                (&a[..n], &b[..n]),
                "{}: map_slices_mut_unchecked n={n}",
                stringify!($reg)
            );
        }
    }};
}
use map_slices_case;

/// The macro inside `dispatch_dyn!`: its body is a generic fn, so only the bound
/// form can compile there. Also covers captures and the `unsafe` form.
#[test]
fn map_slices_macro_in_dispatch_dyn() {
    let data: Vec<f32> = (0..37).map(|i| i as f32).collect();
    let mut result = vec![0.0f32; 37];
    let mut result2 = vec![0.0f32; 37];

    let x: &[f32] = &data;
    let o: &mut [f32] = &mut result;
    let o2: &mut [f32] = &mut result2;
    let k = 3.0f32;

    thermite::dispatch_dyn!(for<S> |x: &[f32], o: &mut [f32], o2: &mut [f32], k: f32| {
        thermite::map_slices!(Vector<S::f32xN>: FloatVector<Element = f32>, [k: f32],
            &x, &mut o, |x| x * V::splat(k) + V::ONE);
        // SAFETY: `x` and `o2` have the same length.
        unsafe {
            thermite::map_slices!(unsafe Vector<S::f32xN>: FloatVector<Element = f32>,
                &x, &x, &mut o2, |a, b| a * b);
        }
    });

    for i in 0..37 {
        assert_eq!(result[i], data[i] * 3.0 + 1.0, "i={i}");
        assert_eq!(result2[i], data[i] * data[i], "i={i}");
    }
}
