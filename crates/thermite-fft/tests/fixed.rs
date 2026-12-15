//! `fixed::FixedFft` against the oracles: the naive f64 DFT (RustFFT in f64 above 4096), the
//! heap `SinglePlan` it shares kernels with, and the heap table builders its layouts mirror.
//! Every kernel call goes through the dispatched `process`, so nothing here compiles a
//! featureless kernel copy.

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite_complex::Complex;

use thermite_fft::fixed::{self, FixedElement, FixedFft, FixedRealElement, FixedRfft, FixedScratch};
#[cfg(not(feature = "const-twiddles"))]
use thermite_fft::fixed::Kind;
use thermite_fft::internals::algorithm::stockham::schedule_mixed;
use thermite_fft::internals::scalar_ref::naive_dft;
use thermite_fft::{Direction, FftReal, Planner};

const DIRS: [Direction; 2] = [Direction::Forward, Direction::Inverse];

/// The f64 reference spectrum of `x`: the naive DFT up to 4096, RustFFT in f64 above.
fn oracle(x: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
    if x.len() <= 4096 {
        let re: Vec<f64> = x.iter().map(|z| z.re).collect();
        let im: Vec<f64> = x.iter().map(|z| z.im).collect();
        let (r, i) = naive_dft(&re, &im, dir);
        return r.iter().zip(&i).map(|(&re, &im)| Complex::new(re, im)).collect();
    }

    let mut buf: Vec<rustfft::num_complex::Complex<f64>> =
        x.iter().map(|z| rustfft::num_complex::Complex::new(z.re, z.im)).collect();
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = match dir {
        Direction::Forward => planner.plan_fft_forward(x.len()),
        Direction::Inverse => planner.plan_fft_inverse(x.len()),
    };
    fft.process(&mut buf);
    buf.iter().map(|z| Complex::new(z.re, z.im)).collect()
}

/// Per-component bound for `[-1, 1]` inputs: `|X| ~ sqrt(N)`, and the transform's error
/// grows as `log2 N` roundings of that, plus the oracle's own (`eps_64 * N` for the naive sum).
fn tol(n: usize, eps: f64) -> f64 {
    let log2 = (usize::BITS - n.leading_zeros()) as f64;
    8.0 * (log2 + 1.0) * eps * (n as f64).sqrt() + 4.0 * f64::EPSILON * n as f64
}

fn boxed_signal<E: FftReal, const N: usize>(seed: u64) -> (Box<[Complex<E>; N]>, Vec<Complex<f64>>) {
    let mut rng = StdRng::seed_from_u64(seed ^ N as u64);
    let mut wide = Vec::with_capacity(N);
    let mut narrow = Vec::with_capacity(N);
    for _ in 0..N {
        let (re, im) = (E::from_f64(rng.random_range(-1.0..1.0)), E::from_f64(rng.random_range(-1.0..1.0)));
        narrow.push(Complex { re, im });
        wide.push(Complex::new(re.to_f64(), im.to_f64()));
    }
    (narrow.into_boxed_slice().try_into().unwrap(), wide)
}

/// A plan on the heap (large plans would overflow a test thread's stack).
fn boxed_plan<E: FixedElement, const N: usize>(dir: Direction) -> Box<FixedFft<E, N>> {
    FixedFft::<E, N>::new_boxed(dir)
}

fn boxed_scratch<E: FixedElement, const N: usize>() -> Box<FixedScratch<E, N>> {
    FixedScratch::<E, N>::new_boxed()
}

/// The heap `SinglePlan`, whose planner is per element type.
trait Heap: FixedElement {
    fn heap_single(x: &mut [Complex<Self>], dir: Direction);
}

macro_rules! heap {
    ($($E:ty),*) => {$(
        impl Heap for $E {
            fn heap_single(x: &mut [Complex<Self>], dir: Direction) {
                let single = Planner::<$E>::new().plan_single(x.len(), dir);
                single.execute(x, &mut single.make_scratch());
            }
        }
    )*};
}
heap!(f32, f64);

/// One size at one element type, both directions: the oracle, the heap single plan, and
/// `process` agreeing with `process_with_scratch`.
fn check<E: Heap, const N: usize>() {
    let eps = <E as FftReal>::EPSILON;

    for dir in DIRS {
        let plan = boxed_plan::<E, N>(dir);
        let (input, wide) = boxed_signal::<E, N>(7);

        let mut got = input.clone();
        let mut scratch = boxed_scratch::<E, N>();
        plan.process_with_scratch(&mut got, &mut scratch);

        // The oracle.
        let want = oracle(&wide, dir);
        let t = tol(N, eps);
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            let (dr, di) = ((g.re.to_f64() - w.re).abs(), (g.im.to_f64() - w.im).abs());
            assert!(dr <= t && di <= t, "N={N} {dir:?} bin {k}: off by ({dr:e}, {di:e}) > {t:e}");
        }

        // The stack-scratch entry agrees bit for bit (same kernel, same tables).
        if N <= 4096 {
            let mut again = input.clone();
            plan.process(&mut again);
            assert!(got.iter().zip(again.iter()).all(|(a, b)| a.re == b.re && a.im == b.im), "N={N} {dir:?}: process differs");
        }

        // The heap single plan: bit for bit where both take the same path, else within a
        // few roundings of the output scale.
        let mut heap = input.to_vec();
        E::heap_single(&mut heap, dir);

        let exact = heap.iter().zip(got.iter()).all(|(a, b)| a.re == b.re && a.im == b.im);
        if !exact {
            let bound = 4.0 * eps * (N as f64).sqrt() * ((usize::BITS - N.leading_zeros()) as f64);
            for (k, (h, g)) in heap.iter().zip(got.iter()).enumerate() {
                let (dr, di) = ((h.re.to_f64() - g.re.to_f64()).abs(), (h.im.to_f64() - g.im.to_f64()).abs());
                assert!(dr <= bound && di <= bound, "N={N} {dir:?} bin {k}: fixed vs SinglePlan ({dr:e}, {di:e}) > {bound:e}");
            }
        }
        exact_log(N, size_of::<E>(), dir, exact);
    }
}

/// Paths that are not bit-identical to the heap plan show up in `--nocapture` output.
fn exact_log(n: usize, size: usize, dir: Direction, exact: bool) {
    if !exact {
        std::println!("not bit-exact vs SinglePlan: N={n} f{} {dir:?}", 8 * size);
    }
}

macro_rules! sizes {
    ($($name:ident: $n:literal),* $(,)?) => {$(
        #[test]
        fn $name() {
            check::<f32, $n>();
            check::<f64, $n>();
        }
    )*};
}

sizes!(
    n1: 1, n2: 2, n3: 3, n4: 4, n5: 5, n6: 6, n7: 7, n8: 8, n9: 9, n10: 10, n11: 11, n12: 12,
    n13: 13, n15: 15, n16: 16, n18: 18, n20: 20, n24: 24, n29: 29, n30: 30, n31: 31, n32: 32,
    n48: 48, n60: 60, n64: 64, n96: 96, n100: 100, n120: 120, n128: 128, n150: 150, n256: 256,
    n360: 360, n512: 512, n1000: 1000, n1001: 1001, n1024: 1024, n2048: 2048, n3000: 3000,
    n4095: 4095, n4096: 4096, n6144: 6144, n8192: 8192, n16384: 16384, n32768: 32768,
);

/// The inline schedule is the heap planner's, for every length the fixed path plans.
#[test]
fn schedule_matches_the_heap_planner() {
    for n in 1..=32768usize {
        let heap = schedule_mixed(n);
        assert_eq!(fixed::supported(n), heap.is_some(), "N={n}");
        if let Some(h) = heap {
            assert_eq!(fixed::schedule(n).as_slice(), &h[..], "N={n}");
        }
    }
}

/// The inline table equals the heap builders' tables, for every path at every lane count.
#[cfg(not(feature = "const-twiddles"))]
fn layout<E: FixedElement, const N: usize>() {
    for lanes in [1usize, 2, 4, 8, 16] {
        for dir in DIRS {
            let plan = FixedFft::<E, N>::__with_lanes(lanes, dir);
            let t = plan.__table();
            let k = fixed::kind(N, lanes, E::NARROW);
            let what = format!("N={N} lanes={lanes} {dir:?} {k:?}");

            let same = |got: &[E], want: &[E], part: &str| {
                assert_eq!(got.len(), want.len(), "{what} {part} length");
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!(g.to_f64().to_bits() == w.to_f64().to_bits(), "{what} {part}[{i}]: {g:?} vs {w:?}");
                }
            };
            let flat = |c: &[Complex<E>]| -> Vec<E> { c.iter().flat_map(|z| [z.re, z.im]).collect() };

            match k {
                Kind::Small => {
                    let want = thermite_fft::internals::small::build_table::<E>(N, dir, 2);
                    same(&t[..want.len()], &want, "small");
                }
                Kind::Codelet8 | Kind::Codelet4 => {
                    let (r, i) = if matches!(k, Kind::Codelet8) {
                        thermite_fft::internals::interleaved::build_codelet_twiddles_flat::<E>(N, dir)
                    } else {
                        thermite_fft::internals::interleaved_c2::build_twiddles_flat::<E>(N, dir)
                    };
                    same(&t[..r.len()], &r, "codelet re");
                    same(&t[r.len()..2 * r.len()], &i, "codelet im");
                }
                Kind::Planar { lanes: p } => {
                    let parts = thermite_fft::internals::algorithm::single::plan::<E>(N, p, dir);
                    let g = parts.prologue_tw_re.len();
                    same(&t[..g], &parts.prologue_tw_re, "prologue re");
                    same(&t[g..2 * g], &parts.prologue_tw_im, "prologue im");
                    same(&t[2 * g..2 * g + 2], &parts.pi8, "pi8");
                    if N != p * p {
                        let inner = flat(&parts.inner_twiddles);
                        same(&t[2 * g + 2..2 * g + 2 + inner.len()], &inner, "interior");
                    }
                }
                Kind::Lane0 => {
                    let sched = schedule_mixed(N).unwrap();
                    let want = flat(&thermite_fft::internals::twiddles::build_stockham::<E>(N, &sched, dir));
                    same(&t[..want.len()], &want, "stockham");
                }
            }
        }
    }
}

#[cfg(not(feature = "const-twiddles"))]
macro_rules! layouts {
    ($($n:literal),* $(,)?) => {
        #[test]
        fn tables_match_the_heap_builders() {
            $(
                layout::<f32, $n>();
                layout::<f64, $n>();
            )*
        }
    };
}

#[cfg(not(feature = "const-twiddles"))]
layouts!(
    1, 2, 3, 4, 5, 8, 9, 12, 16, 20, 24, 30, 32, 48, 60, 64, 96, 100, 128, 150, 256, 360, 512, 1000, 1001, 1024,
    4095, 4096
);

/// A plan built for one backend's width refuses to run on another's.
#[test]
#[cfg(not(feature = "const-twiddles"))]
#[should_panic(expected = "another backend")]
fn wrong_lane_count_panics() {
    let plan = FixedFft::<f32, 64>::__with_lanes(3, Direction::Forward);
    let mut x = [Complex { re: 0.0f32, im: 0.0 }; 64];
    plan.process(&mut x);
}

/// Forward then inverse returns `N x`.
#[test]
fn roundtrip() {
    fn go<E: FixedElement, const N: usize>() {
        let (input, _) = boxed_signal::<E, N>(3);
        let mut x = input.clone();
        FixedFft::<E, N>::new(Direction::Forward).process(&mut x);
        FixedFft::<E, N>::new(Direction::Inverse).process(&mut x);
        let s = E::from_f64(1.0 / N as f64);
        let bound = 16.0 * <E as FftReal>::EPSILON * (usize::BITS - N.leading_zeros()) as f64;
        for (a, b) in x.iter().zip(input.iter()) {
            assert!((a.re * s - b.re).to_f64().abs() <= bound && (a.im * s - b.im).to_f64().abs() <= bound, "N={N}");
        }
    }
    go::<f32, 240>();
    go::<f64, 240>();
    go::<f32, 2048>();
}

/// The compile-time twiddle source against `FftReal::twiddle`, every index of every
/// modulus a table can use up to 32768 (f32 after its single rounding).
#[test]
fn const_twiddles_match_the_runtime_ones() {
    let mut worst64 = 0u64;
    let mut moduli: Vec<usize> = (1..=4096).collect();
    moduli.extend([6144, 8192, 12288, 16384, 32768, 3 * 7 * 11 * 13]);
    for n in moduli {
        for dir in DIRS {
            for k in 0..n {
                let (c, s) = fixed::const_twiddle_f64(k, n, dir);
                let w = f64::twiddle(k, n, dir);
                let ulps = |a: f64, b: f64| (a.to_bits() as i64).wrapping_sub(b.to_bits() as i64).unsigned_abs();
                worst64 = worst64.max(ulps(c, w.re)).max(ulps(s, w.im));
                let (c32, s32) = fixed::const_twiddle_f32(k, n, dir);
                let w32 = f32::twiddle(k, n, dir);
                assert!(c32.to_bits() == w32.re.to_bits() && s32.to_bits() == w32.im.to_bits(), "f32 k={k} n={n} {dir:?}");
            }
        }
    }
    assert_eq!(worst64, 0, "f64 const twiddles differ by up to {worst64} ulp");
}

/// Counts allocations made on the current thread, so the no-allocation test below can see
/// any heap use inside `FixedFft` (the crate itself still links `alloc` until it is gated).
struct Counting;

std::thread_local! {
    static ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// SAFETY: forwards to the system allocator, and the counter is a const-initialized thread-local
// `Cell`, which never allocates.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Planning and transforming never touch the heap, on any path.
#[test]
fn never_allocates() {
    fn go<E: FixedElement, const N: usize>() {
        let mut x = [Complex { re: E::from_f64(0.5), im: E::from_f64(-0.25) }; N];
        let before = ALLOCS.with(std::cell::Cell::get);
        let fwd = FixedFft::<E, N>::new(Direction::Forward);
        fwd.process(&mut x);
        let mut s = FixedScratch::<E, N>::new();
        FixedFft::<E, N>::new(Direction::Inverse).process_with_scratch(&mut x, &mut s);
        let after = ALLOCS.with(std::cell::Cell::get);
        assert_eq!(after, before, "N={N} allocated");
    }
    // Small, codelet, two-phase codelet, planar, fused square, one-lane.
    go::<f32, 5>();
    go::<f32, 32>();
    go::<f32, 256>();
    go::<f32, 1024>();
    go::<f64, 16>();
    go::<f32, 1001>();
    go::<f64, 1024>();
}

/// The real transforms against the naive DFT of the real signal, and c2r(r2c(x)) == N x.
fn check_real<E: FixedRealElement, const H: usize>() {
    let n = 2 * H;
    let eps = <E as FftReal>::EPSILON;
    let mut rng = StdRng::seed_from_u64(11 ^ n as u64);
    let x: Vec<E> = (0..n).map(|_| E::from_f64(rng.random_range(-1.0..1.0))).collect();
    let wide: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();

    let (re, im) = naive_dft(&wide, &vec![0.0; n], Direction::Forward);
    let zero = E::from_f64(0.0);
    let mut spec = vec![Complex { re: zero, im: zero }; H + 1];
    let mut scratch = boxed_scratch::<E, H>();
    FixedRfft::<E, H>::new(Direction::Forward).process_r2c(&x, &mut spec, Some(&mut scratch));

    let t = tol(n, eps);
    for k in 0..=H {
        let (dr, di) = ((spec[k].re.to_f64() - re[k]).abs(), (spec[k].im.to_f64() - im[k]).abs());
        assert!(dr <= t && di <= t, "real N={n} bin {k}: off by ({dr:e}, {di:e}) > {t:e}");
    }
    assert!(spec[0].im.to_f64() == 0.0 && spec[H].im.to_f64() == 0.0, "real N={n}: DC/Nyquist imaginary");

    let mut back = vec![zero; n];
    FixedRfft::<E, H>::new(Direction::Inverse).process_c2r(&spec, &mut back, None);
    let bound = 16.0 * eps * ((usize::BITS - n.leading_zeros()) as f64) * n as f64;
    for (j, (b, a)) in back.iter().zip(&wide).enumerate() {
        let d = (b.to_f64() - n as f64 * a).abs();
        assert!(d <= bound, "real N={n} sample {j}: roundtrip off by {d:e} > {bound:e}");
    }
}

#[test]
fn real_transforms() {
    check_real::<f32, 1>();
    check_real::<f32, 8>();
    check_real::<f64, 8>();
    check_real::<f32, 32>();
    check_real::<f64, 64>();
    check_real::<f32, 128>();
    check_real::<f32, 1024>();
    check_real::<f64, 512>();
    check_real::<f32, 60>();
    check_real::<f64, 1001>();
}

/// Real plans built on the heap and in place give what `new` gives, bit for bit; and a
/// length whose plan would overflow a test thread's stack runs from the heap.
#[test]
fn real_plans_off_the_stack() {
    fn same<E: FixedRealElement, const H: usize>() {
        let n = 2 * H;
        let mut rng = StdRng::seed_from_u64(17 ^ n as u64);
        let x: Vec<E> = (0..n).map(|_| E::from_f64(rng.random_range(-1.0..1.0))).collect();
        let zero = E::from_f64(0.0);
        let mut scratch = boxed_scratch::<E, H>();
        let mut want = vec![Complex { re: zero, im: zero }; H + 1];
        FixedRfft::<E, H>::new(Direction::Forward).process_r2c(&x, &mut want, Some(&mut scratch));
        let mut got = vec![Complex { re: zero, im: zero }; H + 1];
        FixedRfft::<E, H>::new_boxed(Direction::Forward).process_r2c(&x, &mut got, Some(&mut scratch));
        assert!(got == want, "H={H}: boxed differs");
        #[cfg(not(feature = "const-twiddles"))]
        {
            let mut slot = Box::new(core::mem::MaybeUninit::<FixedRfft<E, H>>::uninit());
            FixedRfft::<E, H>::new_in(&mut slot, Direction::Forward).process_r2c(&x, &mut got, Some(&mut scratch));
            assert!(got == want, "H={H}: in place differs");
        }
    }
    same::<f32, 8>();
    same::<f32, 1024>();
    same::<f64, 512>();

    // 2^17 samples: r2c then c2r gives N x back
    const H: usize = 1 << 16;
    let n = 2 * H;
    let mut rng = StdRng::seed_from_u64(23);
    let x: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let mut scratch = FixedScratch::<f32, H>::new_boxed();
    let mut spec = vec![Complex { re: 0.0f32, im: 0.0 }; H + 1];
    FixedRfft::<f32, H>::new_boxed(Direction::Forward).process_r2c(&x, &mut spec, Some(&mut scratch));
    let mut back = vec![0.0f32; n];
    FixedRfft::<f32, H>::new_boxed(Direction::Inverse).process_c2r(&spec, &mut back, Some(&mut scratch));
    let bound = 16.0 * f64::from(f32::EPSILON) * 17.0 * n as f64;
    for (j, (b, a)) in back.iter().zip(&x).enumerate() {
        let d = (f64::from(*b) - n as f64 * f64::from(*a)).abs();
        assert!(d <= bound, "N={n} sample {j}: roundtrip off by {d:e} > {bound:e}");
    }
}

/// A fixed backend through `process_with`: the scalar backend (one lane, every length on the
/// Stockham chain) against the dispatched native result.
#[test]
fn scalar_backend() {
    use thermite::backend::scalar::Scalar;

    fn go<E: FixedElement, const N: usize>() {
        for dir in DIRS {
            let (input, _) = boxed_signal::<E, N>(5);
            let mut native = input.clone();
            FixedFft::<E, N>::new(dir).process(&mut native);
            let mut scalar = input.clone();
            FixedFft::<E, N>::new_for::<Scalar>(dir).process_with::<Scalar>(&mut scalar, None);
            let bound = 8.0 * <E as FftReal>::EPSILON * (N as f64).sqrt() * ((usize::BITS - N.leading_zeros()) as f64);
            for (a, b) in native.iter().zip(scalar.iter()) {
                assert!((a.re - b.re).to_f64().abs() <= bound && (a.im - b.im).to_f64().abs() <= bound, "N={N} {dir:?}");
            }
        }
    }
    go::<f32, 16>();
    go::<f32, 1024>();
    go::<f64, 60>();
    go::<f32, 1001>();
}
