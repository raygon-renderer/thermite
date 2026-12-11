use thermite::prelude::*;
use thermite_rng::squares::{Squares, SquaresVector, squares32, squares64};

/// Upper and lower 8 hex digits each mutually distinct, per the paper's key rule.
const KEY: u64 = 0xc8e4fd154ce32f6d;

/// The paper's `squares32` C listing in scalar wrapping arithmetic.
fn ref32(ctr: u64, key: u64) -> u64 {
    let y = ctr.wrapping_mul(key);
    let z = y.wrapping_add(key);
    let mut x = y;
    x = x.wrapping_mul(x).wrapping_add(y).rotate_left(32);
    x = x.wrapping_mul(x).wrapping_add(z).rotate_left(32);
    x = x.wrapping_mul(x).wrapping_add(y).rotate_left(32);
    x.wrapping_mul(x).wrapping_add(z) >> 32
}

/// The paper's `squares64` C listing in scalar wrapping arithmetic.
fn ref64(ctr: u64, key: u64) -> u64 {
    let y = ctr.wrapping_mul(key);
    let z = y.wrapping_add(key);
    let mut x = y;
    x = x.wrapping_mul(x).wrapping_add(y).rotate_left(32);
    x = x.wrapping_mul(x).wrapping_add(z).rotate_left(32);
    x = x.wrapping_mul(x).wrapping_add(y).rotate_left(32);
    let t = x.wrapping_mul(x).wrapping_add(z);
    x = t.rotate_left(32);
    t ^ (x.wrapping_mul(x).wrapping_add(y) >> 32)
}

/// Pins the transcription against an independent Python bigint transcription of
/// the same listings, so a shared typo in `ref32`/`ref64` cannot pass silently.
#[test]
fn reference_matches_python_oracle() {
    let cases = [
        (0, 0x800c823e, 0x800c823ecc9b9607),
        (1, 0x5f4f366d, 0x5f4f366db727a9f6),
        (2, 0xeee77e31, 0xeee77e310b90add2),
        (u64::MAX, 0xa3c3ef54, 0xa3c3ef54c9d27cff),
    ];

    for (ctr, e32, e64) in cases {
        assert_eq!(ref32(ctr, KEY), e32, "squares32 ctr={ctr:#x}");
        assert_eq!(ref64(ctr, KEY), e64, "squares64 ctr={ctr:#x}");
    }
}

/// Round 4 of `squares64` is the whole of `squares32`, and round 5 only xors
/// into the low half, so the high halves agree for every input.
#[test]
fn squares64_high_half_is_squares32() {
    for ctr in (0..1000).chain(u64::MAX - 1000..=u64::MAX) {
        assert_eq!(ref64(ctr, KEY) >> 32, ref32(ctr, KEY));
    }
}

fn lanes<V: GenericVector<Element = u64>>(v: V) -> Vec<u64> {
    let mut out = vec![0; V::LANES];
    v.copy_to_slice(&mut out);
    out
}

/// Kernel lanes against the scalar reference, and stream lanes against the
/// scalar sequence `ctr = base, base + 1, ...` in storage order.
fn check<V: SquaresVector>() {
    let n = V::LANES as u64;
    let key = V::splat(KEY);

    for base in [0, 12345, u64::MAX - 3 * n] {
        let ctr = V::splat(base) + V::indexed();
        for (i, (a, b)) in lanes(squares32(ctr, key)).into_iter().zip(lanes(squares64(ctr, key))).enumerate() {
            let c = base.wrapping_add(i as u64);
            assert_eq!(a, ref32(c, KEY), "squares32 ctr={c:#x}");
            assert_eq!(b, ref64(c, KEY), "squares64 ctr={c:#x}");
        }

        // Wraps past u64::MAX for the last base, like the scalar counter.
        let mut s = Squares::<V>::with_counter(key, base);
        let mut c = base;
        for t in 0..8 {
            let v = if t % 2 == 0 { lanes(s.next_u64()) } else { lanes(s.next_u32()) };
            for x in v {
                let expect = if t % 2 == 0 { ref64(c, KEY) } else { ref32(c, KEY) };
                assert_eq!(x, expect, "stream ctr={c:#x}");
                c = c.wrapping_add(1);
            }
        }
    }

    // Distinct per-lane keys: lane i draws every LANES-th value of its own key.
    let keys: Vec<u64> = (0..n).map(|i| KEY ^ (i << 40)).collect();
    let mut s = Squares::<V>::with_counter(V::from_slice(&keys), 7);
    for t in 0..4 {
        for (i, x) in lanes(s.next_u64()).into_iter().enumerate() {
            assert_eq!(x, ref64(7 + t * n + i as u64, keys[i]));
        }
    }
}

#[test]
fn scalar_backend() {
    check::<Vector<u64>>();
}

#[test]
fn native_backend() {
    thermite::dispatch_dyn!(for<S> || { check::<u64xN>() });
}
