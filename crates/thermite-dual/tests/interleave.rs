//! `load_deinterleaved` / `store_interleaved` for `Dual` vectors.
//!
//! A `Dual<E, N>` element is `#[repr(C)]` over `N + 1` floats (primal, then the
//! derivative parts), so an array-of-structures of `M` dual streams is really
//! `M * (N + 1)` interleaved float streams, and the vector impl de-interleaves
//! it by handing that flattened view to the inner vector. The contract is the
//! same as for a plain vector, just with a composite element:
//!
//!   load_deinterleaved:  out[j].extract(lane) == ptr[lane * M + j]
//!   store_interleaved:   ptr[lane * M + j] == values[j].extract(lane)
//!
//! The grouped register engine covers every `M` and `N` directly, with no dispatch
//! ladder and no scalar fallback, so `M` is swept generously here just to
//! exercise a range of stream counts, and every component of every element
//! gets a distinct value: a de-interleave that crossed two components or two
//! streams would still produce plausible-looking floats, so only exact
//! routing checks catch it.

use thermite::prelude::*;
use thermite_dual::Dual;

/// Distinct, exactly-representable value for (element index, component index).
fn tag(elem: usize, comp: usize) -> f32 {
    (elem * 100 + comp) as f32
}

/// Round-trip + reference check for one dual vector type at one stream count.
macro_rules! check {
    ($label:expr, $v:ty, $n:literal, $m:literal) => {{
        type D = Dual<$v, $n>;

        let lanes = <D as GenericVector>::LANES;
        let total = $m * lanes;

        // AoS source: element `e` carries `tag(e, 0)` in its primal and
        // `tag(e, 1 + k)` in derivative `k`.
        let src: Vec<Dual<f32, $n>> = (0..total)
            .map(|e| Dual {
                re: tag(e, 0),
                dual: core::array::from_fn(|k| tag(e, 1 + k)),
            })
            .collect();

        // --- load_deinterleaved against the reference ---
        let out: [D; $m] = unsafe { D::load_deinterleaved::<$m>(src.as_ptr()) };

        for j in 0..$m {
            for lane in 0..lanes {
                let got = out[j].extractv(lane);
                let want = src[lane * $m + j];

                assert_eq!(
                    got, want,
                    "{}: load_deinterleaved<{}> stream {j} lane {lane}",
                    $label, $m
                );
            }
        }

        // --- store_interleaved must invert it exactly ---
        let mut dst = vec![Dual::<f32, $n>::default(); total];
        unsafe { D::store_interleaved::<$m>(dst.as_mut_ptr(), out) };

        assert_eq!(dst, src, "{}: store_interleaved<{}> round-trip", $label, $m);
    }};
}

/// Sweep the stream count for one `(vector, N)` pair. The grouped engine
/// handles every `M * (N + 1)` product directly, so this just spans a range
/// of realistic stream counts.
macro_rules! check_all_m {
    ($label:expr, $v:ty, $n:literal) => {{
        check!($label, $v, $n, 1);
        check!($label, $v, $n, 2);
        check!($label, $v, $n, 3);
        check!($label, $v, $n, 4);
        check!($label, $v, $n, 6);
    }};
}

/// The 1-lane scalar backend: the oracle, and the only one that needs no
/// target features.
#[test]
fn scalar_streams() {
    check_all_m!("scalar Dual<f32, 0>", Vector<f32>, 0);
    check_all_m!("scalar Dual<f32, 1>", Vector<f32>, 1);
    check_all_m!("scalar Dual<f32, 2>", Vector<f32>, 2);
    check_all_m!("scalar Dual<f32, 3>", Vector<f32>, 3);
    check_all_m!("scalar Dual<f32, 4>", Vector<f32>, 4);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::*;

    #[test]
    fn v3_streams() {
        use thermite::backend::x86_v3::{f32x4, f32x8, f32x16};

        check_all_m!("x86_v3 Dual<f32x4, 1>", f32x4, 1);
        check_all_m!("x86_v3 Dual<f32x8, 1>", f32x8, 1);
        check_all_m!("x86_v3 Dual<f32x8, 2>", f32x8, 2);
        check_all_m!("x86_v3 Dual<f32x8, 3>", f32x8, 3);
        check_all_m!("x86_v3 Dual<f32x8, 4>", f32x8, 4);
        // f32x16 is an ArrayRegister on AVX2, so this covers its per-chunk grouped override.
        check_all_m!("x86_v3 Dual<f32x16, 2>", f32x16, 2);
    }

    #[test]
    fn v2_streams() {
        use thermite::backend::x86_v2::f32x4;

        check_all_m!("x86_v2 Dual<f32x4, 2>", f32x4, 2);
    }
}

/// `BlockVector` on `Dual<V, N>`: every op checked lane by lane against slices
/// of the component inputs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod blocks {
    use thermite::prelude::*;
    use thermite::swizzle_in_blocks;
    use thermite_dual::{Dual, DualFloatVector};

    /// Component split and rebuild, so one checker serves every composite.
    trait Parts<V>: Sized {
        fn parts(self) -> Vec<V>;
        fn build(p: &[V]) -> Self;
    }

    impl<V: DualFloatVector, const N: usize> Parts<V> for Dual<V, N> {
        fn parts(self) -> Vec<V> {
            let mut out = vec![self.re];
            out.extend(self.dual);
            out
        }

        fn build(p: &[V]) -> Self {
            Dual { re: p[0], dual: core::array::from_fn(|k| p[1 + k]) }
        }
    }

    fn lanes<V: GenericVector>(v: V) -> Vec<V::Element> {
        (0..V::LANES).map(|i| v.extractv(i)).collect()
    }

    fn float_block<T: FloatBlockVector>() {}

    macro_rules! block_suite {
        ($name:ident, $V:ty, $E:ty, $T:ty, perm: $perm:tt, shuf: $shuf:tt) => {
            #[test]
            fn $name() {
                type V = $V;
                type T = $T;
                type B = <T as BlockVector>::Block;
                type VB = <V as BlockVector>::Block;

                float_block::<T>();

                let n = V::LANES;
                let bl = V::BLOCK_LANES;
                let nb = V::BLOCKS;
                assert_eq!((T::BLOCKS, T::BLOCK_LANES), (nb, bl));

                let ramp = |off: $E, step: $E, len: usize| -> Vec<$E> { (0..len).map(|i| off + step * i as $E).collect() };
                let np = <T as Parts<V>>::parts(T::EMPTY).len();

                // Distinct lanes in every component of z, w and the block b.
                let zin: Vec<Vec<$E>> = (0..np).map(|c| ramp(1.0 + 64.0 * c as $E, 1.0, n)).collect();
                let win: Vec<Vec<$E>> = (0..np).map(|c| ramp(-500.0 + 64.0 * c as $E, -1.0, n)).collect();
                let bin: Vec<Vec<$E>> = (0..np).map(|c| ramp(1000.0 + 64.0 * c as $E, 0.5, bl)).collect();

                let z = T::build(&zin.iter().map(|l| V::from_slice(l)).collect::<Vec<_>>());
                let w = T::build(&win.iter().map(|l| V::from_slice(l)).collect::<Vec<_>>());
                let b = B::build(&bin.iter().map(|l| VB::from_slice(l)).collect::<Vec<_>>());

                let check = |what: &str, got: T, want: &dyn Fn(usize, usize) -> $E| {
                    for (c, p) in got.parts().into_iter().enumerate() {
                        let want: Vec<$E> = (0..n).map(|i| want(c, i)).collect();
                        assert_eq!(lanes(p), want, "{} component {c}", what);
                    }
                };

                // Mask oracle: lane i set iff `bits[i]`.
                fn mask_of(bits: &[bool]) -> <V as GenericVector>::Mask {
                    let ones: Vec<$E> = bits.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
                    V::from_slice(&ones).cmp_eq(V::splat(1.0))
                }

                // Mask threshold for z's first component and b's first component.
                const ZT: $E = 4.5;
                const BT: $E = 1001.25;

                fn at_k<const K: usize>(z: T, b: B, zin: &[Vec<$E>], bin: &[Vec<$E>]) {
                    if K >= <T as BlockVector>::BLOCKS {
                        return;
                    }

                    let (n, bl) = (V::LANES, V::BLOCK_LANES);
                    let window = K * bl..(K + 1) * bl;

                    let got = z.extract_block::<K>().parts();
                    for (c, p) in got.into_iter().enumerate() {
                        assert_eq!(lanes(p), &zin[c][window.clone()], "extract_block::<{K}> component {c}");
                    }

                    let got = z.insert_block::<K>(b).parts();
                    for (c, p) in got.into_iter().enumerate() {
                        let mut want = zin[c].clone();
                        want[window.clone()].copy_from_slice(&bin[c]);
                        assert_eq!(lanes(p), want, "insert_block::<{K}> component {c}");
                    }

                    let m = mask_of(&zin[0].iter().map(|&x| x > ZT).collect::<Vec<_>>());
                    let got = T::extract_block_mask::<K>(m);
                    let want = VB::from_slice(&zin[0][window.clone()]).cmp_gt(VB::splat(ZT));
                    assert!((got ^ want).none(), "extract_block_mask::<{K}>");

                    let bm = VB::from_slice(&bin[0]).cmp_lt(VB::splat(BT));
                    let got = T::insert_block_mask::<K>(m, bm);
                    let mut want: Vec<bool> = zin[0].iter().map(|&x| x > ZT).collect();
                    for (j, &x) in bin[0].iter().enumerate() {
                        want[K * bl + j] = x < BT;
                    }
                    assert!((got ^ mask_of(&want)).none(), "insert_block_mask::<{K}>");
                    assert_eq!(want.len(), n);
                }

                at_k::<0>(z, b, &zin, &bin);
                at_k::<1>(z, b, &zin, &bin);
                at_k::<2>(z, b, &zin, &bin);
                at_k::<3>(z, b, &zin, &bin);
                at_k::<4>(z, b, &zin, &bin);
                at_k::<5>(z, b, &zin, &bin);
                at_k::<6>(z, b, &zin, &bin);
                at_k::<7>(z, b, &zin, &bin);

                let bm = VB::from_slice(&bin[0]).cmp_lt(VB::splat(BT));
                let want: Vec<bool> = (0..n).map(|i| bin[0][i % bl] < BT).collect();
                assert!((T::broadcast_block_mask(bm) ^ mask_of(&want)).none(), "broadcast_block_mask");

                check("broadcast_block", T::broadcast_block(b), &|c, i| bin[c][i % bl]);

                let split = z.to_blocks();
                assert_eq!(split.len(), nb);
                for k in 0..nb {
                    for (c, p) in split[k].parts().into_iter().enumerate() {
                        assert_eq!(lanes(p), &zin[c][k * bl..(k + 1) * bl], "to_blocks[{k}] component {c}");
                    }
                }
                check("from_blocks", T::from_blocks(split), &|c, i| zin[c][i]);

                let perm: Vec<usize> = $perm.to_vec();
                check("permute_in_blocks", swizzle_in_blocks!(z, $perm), &|c, i| {
                    zin[c][i - i % bl + perm[i % bl]]
                });

                let shuf: Vec<usize> = $shuf.to_vec();
                check("shuffle_in_blocks", swizzle_in_blocks!(z, w, $shuf), &|c, i| {
                    let (base, j) = (i - i % bl, shuf[i % bl]);
                    if j < bl { zin[c][base + j] } else { win[c][base + j - bl] }
                });

                check("interleave_lower_in_blocks", z.interleave_lower_in_blocks(w), &|c, i| {
                    let (base, j) = (i - i % bl, i % bl);
                    if j % 2 == 0 { zin[c][base + j / 2] } else { win[c][base + j / 2] }
                });

                check("interleave_upper_in_blocks", z.interleave_upper_in_blocks(w), &|c, i| {
                    let (base, j) = (i - i % bl, i % bl);
                    if j % 2 == 0 { zin[c][base + bl / 2 + j / 2] } else { win[c][base + bl / 2 + j / 2] }
                });

                check("select_blocks", z.select_blocks::<0b0101>(w), &|c, i| {
                    if (0b0101 >> (i / bl)) & 1 != 0 { win[c][i] } else { zin[c][i] }
                });
            }
        };
    }

    block_suite!(f32x16_v2_n2, thermite::backend::x86_v2::f32x16, f32, Dual<V, 2>, perm: [3, 0, 2, 1], shuf: [0, 5, 7, 2]);
    block_suite!(f64x4_v2_n3, thermite::backend::x86_v2::f64x4, f64, Dual<V, 3>, perm: [1, 0], shuf: [3, 0]);
    block_suite!(f32x8_v1_n1, thermite::backend::x86_v1::f32x8, f32, Dual<V, 1>, perm: [2, 2, 0, 1], shuf: [4, 1, 6, 3]);
}
