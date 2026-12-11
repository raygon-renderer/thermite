use rand::{Rng, SeedableRng};
use thermite::{backend::scalar::Scalar, generic_array::typenum::U4, prelude::*, register::Lanes, simd::FixedWidthSimd as FWS};
use thermite_rng::{
    SimdRng,
    chacha::{BLOCK_WORDS, ChaCha, ChaChaRng},
};

const SEED: [u8; 32] = {
    let mut s = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        s[i] = (i as u8).wrapping_mul(37) ^ 0xa5;
        i += 1;
    }
    s
};

/// The `chacha20` crate's generator with `DR` double rounds, as a word source.
trait Reference: Rng + SeedableRng<Seed = [u8; 32]> {
    fn seek(&mut self, stream: u64, block: u64);
}

macro_rules! reference {
    ($($t:ty),*) => {$(
        impl Reference for $t {
            fn seek(&mut self, stream: u64, block: u64) {
                self.set_stream(stream);
                self.set_block_pos(block);
            }
        }
    )*};
}

reference!(chacha20::ChaCha8Rng, chacha20::ChaCha12Rng, chacha20::ChaCha20Rng);

fn words<R: Reference>(r: &mut R, n: usize) -> Vec<u32> {
    (0..n).map(|_| r.next_u32()).collect()
}

fn check<V: UnsignedIntegerVector<Element = u32>, const DR: usize, R: Reference>() {
    let batch = BLOCK_WORDS * V::LANES;

    // Stream order across whole batches and every tail length, continuing
    // from the block after each partial one.
    let mut ours = ChaCha::<V, DR>::from_seed(SEED);
    for len in [batch, 2 * batch, 1, 15, 16, 17, batch - 1, batch + 1, 3 * batch + 33] {
        let mut out = vec![0; len];
        ours.fill(&mut out);
        let pos = ours.block_pos();
        let mut r = R::from_seed(SEED);
        r.seek(0, pos - (len.div_ceil(BLOCK_WORDS) as u64));
        assert_eq!(out, words(&mut r, len), "len {len}");
    }

    // Counter carry into the high word, on a non-zero stream.
    for (stream, block) in [(7, (1u64 << 32) - 3), (u64::MAX, u64::MAX - 1), (1 << 40, 0xffff_fffe_0000_0000)] {
        let mut ours = ChaCha::<V, DR>::from_seed(SEED);
        ours.set_stream(stream);
        ours.set_block_pos(block);
        let mut out = vec![0; 2 * batch];
        ours.fill(&mut out);
        let mut r = R::from_seed(SEED);
        r.seek(stream, block);
        assert_eq!(out, words(&mut r, 2 * batch), "stream {stream:#x} block {block:#x}");
    }

    // seed_from_u64 matches rand_core's PCG32 key expansion.
    let mut ours = ChaCha::<V, DR>::seed_from_u64(0x1234_5678_9abc_def0);
    let mut out = vec![0; batch];
    ours.fill(&mut out);
    assert_eq!(out, words(&mut R::seed_from_u64(0x1234_5678_9abc_def0), batch));

    // Buffered draws: draw k of batch b, lane i == word k of block b*LANES + i.
    let mut rng = ChaChaRng::new(ChaCha::<V, DR>::from_seed(SEED));
    let mut stream = vec![0; 3 * batch];
    ChaCha::<V, DR>::from_seed(SEED).fill(&mut stream);
    for b in 0..3 {
        for k in 0..BLOCK_WORDS {
            let mut lanes = vec![0; V::LANES];
            rng.next_u32().copy_to_slice(&mut lanes);
            for (i, x) in lanes.into_iter().enumerate() {
                assert_eq!(x, stream[(b * V::LANES + i) * BLOCK_WORDS + k]);
            }
        }
    }
}

fn check_all<V: UnsignedIntegerVector<Element = u32>>() {
    check::<V, 4, chacha20::ChaCha8Rng>();
    check::<V, 6, chacha20::ChaCha12Rng>();
    check::<V, 10, chacha20::ChaCha20Rng>();
}

/// `SimdRng` reseed = `seed_from_u64(lane 0)`, floats in `[0, 1)`.
fn check_simd_rng<W: Lanes, S: FWS<W>>() {
    type U32<W, S> = Vector<<S as FWS<W>>::u32xN>;
    let mut rng = ChaChaRng::new(ChaCha::<U32<W, S>, 6>::from_seed([0; 32]));
    SimdRng::<W, S>::reseed(&mut rng, Vector::<<S as FWS<W>>::u64xN>::splat(99));
    let mut expect = ChaChaRng::new(ChaCha::<U32<W, S>, 6>::seed_from_u64(99));
    for _ in 0..40 {
        let (a, b) = (SimdRng::<W, S>::next_u32(&mut rng), expect.next_u32());
        let (mut x, mut y) = (vec![0; W::USIZE], vec![0; W::USIZE]);
        a.copy_to_slice(&mut x);
        b.copy_to_slice(&mut y);
        assert_eq!(x, y);
    }
    for _ in 0..1000 {
        let mut f = vec![0.0; W::USIZE];
        SimdRng::<W, S>::next_f32(&mut rng).copy_to_slice(&mut f);
        assert!(f.iter().all(|x| (0.0..1.0).contains(x)));
    }
}

#[test]
fn scalar_backend() {
    check_all::<Vector<u32>>();
    check_simd_rng::<U4, Scalar>();
}

#[test]
fn native_backend() {
    thermite::dispatch_dyn!(for<S> || {
        check_all::<u32xN>();
        check_all::<u32x4>();
    });
}
