use rand::{Rng, SeedableRng, rngs};
use thermite::{
    backend::scalar::Scalar,
    generic_array::typenum::{U4, U8},
    prelude::*,
    register::Lanes,
    simd::FixedWidthSimd as FWS,
};
use thermite_rng::{
    SimdRng,
    xoshiro::{Xoshiro128PlusPlus, Xoshiro256PlusPlus},
};

fn lanes<V: GenericVector>(v: V) -> Vec<V::Element> {
    let mut out = vec![V::Element::default(); V::LANES];
    v.copy_to_slice(&mut out);
    out
}

fn seeds(n: usize) -> Vec<u64> {
    (0..n as u64).map(|i| i.wrapping_mul(0x2545f4914f6cdd1d) ^ 0x5eed).collect()
}

/// Vigna's reference outputs for state `[1, 2, 3, 4]`, as pinned in rand's own
/// tests (`rand/src/rngs/xoshiro{256,128}plusplus.rs`).
const REF_256: [u64; 10] = [
    41943041,
    58720359,
    3588806011781223,
    3591011842654386,
    9228616714210784205,
    9973669472204895162,
    14011001112246962877,
    12406186145184390807,
    15849039046786891736,
    10450023813501588000,
];
const REF_128: [u32; 10] = [
    641, 1573767, 3222811527, 3517856514, 836907274, 4247214768, 3867114732, 1355841295, 495546011, 621204420,
];

fn check256<V: UnsignedIntegerVector<Element = u64>>() {
    let mut rng = Xoshiro256PlusPlus::<V>::from_state([1, 2, 3, 4].map(V::splat));
    for e in REF_256 {
        assert!(lanes(rng.next_u64()).into_iter().all(|x| x == e));
    }

    let s = seeds(V::LANES);
    let mut rng = Xoshiro256PlusPlus::<V>::from_seeds(&s);
    let mut refs: Vec<_> = s.iter().map(|&x| rngs::Xoshiro256PlusPlus::seed_from_u64(x)).collect();
    for _ in 0..100 {
        for (x, r) in lanes(rng.next_u64()).into_iter().zip(&mut refs) {
            assert_eq!(x, r.next_u64());
        }
    }

    // An all-zero lane falls back to seed 0, like rand's `from_seed([0; 32])`.
    let lane0 = V::indexed().cmp_eq(V::ZERO);
    let mut rng = Xoshiro256PlusPlus::<V>::from_state([1, 2, 3, 4].map(|k| lane0.select(V::ZERO, V::splat(k))));
    let mut zero = rngs::Xoshiro256PlusPlus::from_seed([0; 32]);
    for e in REF_256 {
        let v = lanes(rng.next_u64());
        assert_eq!(v[0], zero.next_u64());
        assert!(v[1..].iter().all(|&x| x == e));
    }
}

fn check128<V: UnsignedIntegerVector<Element = u32>>() {
    let mut rng = Xoshiro128PlusPlus::<V>::from_state([1, 2, 3, 4].map(V::splat));
    for e in REF_128 {
        assert!(lanes(rng.next_u32()).into_iter().all(|x| x == e));
    }

    let s = seeds(V::LANES);
    let mut rng = Xoshiro128PlusPlus::<V>::from_seeds(&s);
    let mut refs: Vec<_> = s.iter().map(|&x| rngs::Xoshiro128PlusPlus::seed_from_u64(x)).collect();
    for _ in 0..100 {
        for (x, r) in lanes(rng.next_u32()).into_iter().zip(&mut refs) {
            assert_eq!(x, r.next_u32());
        }
    }

    let lane0 = V::indexed().cmp_eq(V::ZERO);
    let mut rng = Xoshiro128PlusPlus::<V>::from_state([1, 2, 3, 4].map(|k| lane0.select(V::ZERO, V::splat(k))));
    let mut zero = rngs::Xoshiro128PlusPlus::from_seed([0; 16]);
    for e in REF_128 {
        let v = lanes(rng.next_u32());
        assert_eq!(v[0], zero.next_u32());
        assert!(v[1..].iter().all(|&x| x == e));
    }
}

/// The reference jump loop (Blackman-Vigna), scalar.
fn jump_scalar<T: Copy + Default + core::ops::BitXorAssign + core::ops::BitAnd<Output = T> + PartialEq>(
    s: &mut [T; 4],
    poly: &[T; 4],
    bits: u32,
    bit: impl Fn(T, u32) -> bool,
    mut step: impl FnMut(&mut [T; 4]),
) {
    let mut acc = [T::default(); 4];
    for &w in poly {
        for b in 0..bits {
            if bit(w, b) {
                for i in 0..4 {
                    acc[i] ^= s[i];
                }
            }
            step(s);
        }
    }
    *s = acc;
}

fn step256(s: &mut [u64; 4]) {
    let t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = s[3].rotate_left(45);
}

fn step128(s: &mut [u32; 4]) {
    let t = s[1] << 9;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = s[3].rotate_left(11);
}

/// Same words as `xoshiro.rs`, from `scripts/xoshiro_jump.py`.
const JUMP_256: [u64; 4] = [0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c];
const LONG_JUMP_256: [u64; 4] = [0x76e15d3efefdcbbf, 0xc5004e441c522fb3, 0x77710069854ee241, 0x39109bb02acbe635];
const JUMP_128: [u32; 4] = [0x8764000b, 0xf542d2d3, 0x6fa035c3, 0x77f2db5b];
const LONG_JUMP_128: [u32; 4] = [0xb523952e, 0x0b6f099f, 0xccf5a0ef, 0x1c580662];

fn check_jumps256<V: UnsignedIntegerVector<Element = u64>>() {
    let seed = 0xdead_beef;
    let rng = Xoshiro256PlusPlus::<V>::from_jumps(seed);
    let st = rng.state().map(lanes);
    let first = Xoshiro256PlusPlus::<Vector<u64>>::from_seeds(&[seed]).state().map(|v| v.extract::<0>());
    let mut s = first;
    for lane in 0..V::LANES {
        assert_eq!([st[0][lane], st[1][lane], st[2][lane], st[3][lane]], s, "lane {lane}");
        jump_scalar(&mut s, &JUMP_256, 64, |w, b| (w >> b) & 1 == 1, step256);
    }

    let mut rng = rng;
    rng.long_jump();
    let st = rng.state().map(lanes);
    let mut s0 = first;
    jump_scalar(&mut s0, &LONG_JUMP_256, 64, |w, b| (w >> b) & 1 == 1, step256);
    assert_eq!([st[0][0], st[1][0], st[2][0], st[3][0]], s0);
}

fn check_jumps128<V: UnsignedIntegerVector<Element = u32>>() {
    let seed = 0xdead_beef;
    let rng = Xoshiro128PlusPlus::<V>::from_jumps(seed);
    let st = rng.state().map(lanes);
    let first = Xoshiro128PlusPlus::<Vector<u32>>::from_seeds(&[seed]).state().map(|v| v.extract::<0>());
    let mut s = first;
    for lane in 0..V::LANES {
        assert_eq!([st[0][lane], st[1][lane], st[2][lane], st[3][lane]], s, "lane {lane}");
        jump_scalar(&mut s, &JUMP_128, 32, |w, b| (w >> b) & 1 == 1, step128);
    }

    let mut rng = rng;
    rng.long_jump();
    let st = rng.state().map(lanes);
    let mut s0 = first;
    jump_scalar(&mut s0, &LONG_JUMP_128, 32, |w, b| (w >> b) & 1 == 1, step128);
    assert_eq!([st[0][0], st[1][0], st[2][0], st[3][0]], s0);
}

/// `SimdRng` path: `reseed` and `next_u64` match rand per lane, floats in `[0, 1)`.
fn check_simd_rng<W: Lanes, S: FWS<W>>() {
    let s = seeds(W::USIZE);
    let seed = Vector::<<S as FWS<W>>::u64xN>::from_slice(&s);

    let mut a = Xoshiro256PlusPlus::<Vector<<S as FWS<W>>::u64xN>>::from_seeds(&[0; 64][..W::USIZE]);
    SimdRng::<W, S>::reseed(&mut a, seed);
    let mut b = Xoshiro128PlusPlus::<Vector<<S as FWS<W>>::u32xN>>::from_seeds(&[0; 64][..W::USIZE]);
    SimdRng::<W, S>::reseed(&mut b, seed);

    let mut ra: Vec<_> = s.iter().map(|&x| rngs::Xoshiro256PlusPlus::seed_from_u64(x)).collect();
    let mut rb: Vec<_> = s.iter().map(|&x| rngs::Xoshiro128PlusPlus::seed_from_u64(x)).collect();
    for _ in 0..20 {
        for (x, r) in lanes(SimdRng::<W, S>::next_u64(&mut a)).into_iter().zip(&mut ra) {
            assert_eq!(x, r.next_u64());
        }
        for (x, r) in lanes(SimdRng::<W, S>::next_u64(&mut b)).into_iter().zip(&mut rb) {
            assert_eq!(x, r.next_u64());
        }
    }

    for _ in 0..1000 {
        for x in lanes(SimdRng::<W, S>::next_f64(&mut a)) {
            assert!((0.0..1.0).contains(&x));
        }
        for x in lanes(SimdRng::<W, S>::next_f32(&mut b)) {
            assert!((0.0..1.0).contains(&x));
        }
    }
}

#[test]
fn scalar_backend() {
    check256::<Vector<u64>>();
    check128::<Vector<u32>>();
    check_jumps256::<Vector<u64>>();
    check_jumps128::<Vector<u32>>();
    check_simd_rng::<U4, Scalar>();
}

#[test]
fn native_backend() {
    thermite::dispatch_dyn!(for<S> || {
        check256::<u64xN>();
        check128::<u32xN>();
        check_jumps256::<u64xN>();
        check_jumps128::<u32xN>();
        check_simd_rng::<U8, S>();
    });
}
