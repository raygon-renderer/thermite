use thermite::{backend::scalar::Scalar, generic_array::typenum::U4, prelude::*, register::Lanes, simd::FixedWidthSimd as FWS};
use thermite_rng::{
    SimdRng,
    philox::{Philox4x32Rng, philox4x32},
};

/// Random123 `tests/kat_vectors`, `philox4x32` lines: rounds, counter, key, output.
const KAT: [(usize, [u32; 4], [u32; 2], [u32; 4]); 6] = [
    (7, [0; 4], [0; 2], [0x5f6fb709, 0x0d893f64, 0x4f121f81, 0x4f730a48]),
    (7, [u32::MAX; 4], [u32::MAX; 2], [0x5207ddc2, 0x45165e59, 0x4d8ee751, 0x8c52f662]),
    (
        7,
        [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
        [0xa4093822, 0x299f31d0],
        [0x4dfccaba, 0x190a87f0, 0xc47362ba, 0xb6b5242a],
    ),
    (10, [0; 4], [0; 2], [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]),
    (10, [u32::MAX; 4], [u32::MAX; 2], [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]),
    (
        10,
        [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
        [0xa4093822, 0x299f31d0],
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
    ),
];

/// Random123's `philox4x32_R` in scalar arithmetic, for arbitrary inputs.
fn reference(rounds: usize, mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for r in 0..rounds {
        if r > 0 {
            k = [k[0].wrapping_add(0x9E3779B9), k[1].wrapping_add(0xBB67AE85)];
        }
        let p0 = u64::from(0xD2511F53u32) * u64::from(c[0]);
        let p1 = u64::from(0xCD9E8D57u32) * u64::from(c[2]);
        c = [(p1 >> 32) as u32 ^ c[1] ^ k[0], p1 as u32, (p0 >> 32) as u32 ^ c[3] ^ k[1], p0 as u32];
    }
    c
}

fn lanes<V: GenericVector>(v: V) -> Vec<V::Element> {
    let mut out = vec![V::Element::default(); V::LANES];
    v.copy_to_slice(&mut out);
    out
}

/// Lane `i` runs KAT case `i % 3` of the requested round count, so lanes are
/// distinct and any lane mixing shows.
fn kat_lanes<V: UnsignedIntegerVector<Element = u32>, const R: usize>() {
    let cases: Vec<_> = KAT.iter().filter(|c| c.0 == R).collect();
    let pick = |f: &dyn Fn(usize) -> u32| V::indexed().map(|i| f(i as usize % cases.len()));

    let ctr: [V; 4] = core::array::from_fn(|w| pick(&|c| cases[c].1[w]));
    let key: [V; 2] = core::array::from_fn(|w| pick(&|c| cases[c].2[w]));
    let out = philox4x32::<V, R>(ctr, key).map(lanes);
    for i in 0..V::LANES {
        let case = cases[i % cases.len()];
        assert_eq!([out[0][i], out[1][i], out[2][i], out[3][i]], case.3, "R={R} lane {i}");
    }
}

fn check<V: UnsignedIntegerVector<Element = u32>>() {
    for case in KAT {
        assert_eq!(reference(case.0, case.1, case.2), case.3);
    }
    kat_lanes::<V, 7>();
    kat_lanes::<V, 10>();

    // Stream: draw k of a refill, lane i == word k of counter base + i, with
    // carries across every 32-bit word of the counter.
    let key = 0x0123_4567_89ab_cdefu64;
    let kw = [key as u32, (key >> 32) as u32];
    for base in [0u128, (1u128 << 32) - 2, u128::from(u64::MAX) - 1, u128::MAX - 2, (1u128 << 96) - 1] {
        let mut rng = Philox4x32Rng::<V>::new(key);
        rng.set_counter(base);
        for b in 0..3u128 {
            let words: Vec<Vec<u32>> = (0..4).map(|_| lanes(rng.next_u32())).collect();
            for i in 0..V::LANES {
                let c = base.wrapping_add(b * V::LANES as u128 + i as u128);
                let cw = [c as u32, (c >> 32) as u32, (c >> 64) as u32, (c >> 96) as u32];
                let expect = reference(10, cw, kw);
                for k in 0..4 {
                    assert_eq!(words[k][i], expect[k], "base {base:#x} batch {b} lane {i} word {k}");
                }
            }
        }
    }
}

/// `SimdRng` reseed = key from lane 0, counter 0, floats in `[0, 1)`.
fn check_simd_rng<W: Lanes, S: FWS<W>>() {
    type U32<W, S> = Vector<<S as FWS<W>>::u32xN>;
    let mut rng = Philox4x32Rng::<U32<W, S>>::new(0);
    SimdRng::<W, S>::reseed(&mut rng, Vector::<<S as FWS<W>>::u64xN>::splat(77));
    let mut expect = Philox4x32Rng::<U32<W, S>>::new(77);
    for _ in 0..20 {
        assert_eq!(lanes(SimdRng::<W, S>::next_u32(&mut rng)), lanes(expect.next_u32()));
    }
    for _ in 0..1000 {
        assert!(lanes(SimdRng::<W, S>::next_f32(&mut rng)).iter().all(|x| (0.0..1.0).contains(x)));
        assert!(lanes(SimdRng::<W, S>::next_f64(&mut rng)).iter().all(|x| (0.0..1.0).contains(x)));
    }
}

#[test]
fn scalar_backend() {
    check::<Vector<u32>>();
    check_simd_rng::<U4, Scalar>();
}

#[test]
fn native_backend() {
    thermite::dispatch_dyn!(for<S> || {
        check::<u32xN>();
        check::<u32x4>();
    });
}
