//! Convolution engines (direct, sparse, uniform / non-uniform / MIMO partitioned) and
//! the block adapters, against f64 direct sums with derived error bounds, and the
//! `thermite-fft` backend against closed-form spectra.

#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_dsp::conv::{CostModel, DirectFir, Partitioning, SparseFir, Tap};
use thermite_dsp::node::{BlockSliceNode, BorrowedBlock, OwnedBlock, stream_len};

type V4 = thermite::backend::scalar::f64x4;
type F8 = thermite::backend::scalar::f32x8;

/// xorshift64 uniform in (0, 1].
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal by Box-Muller.
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Deterministic values in [-1, 1).
#[cfg(feature = "realfft")]
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// `y_c[n] = sum_k h_c[k] x[n - k]` in f64, with `x` zero before the start.
fn convolve(h: &[f64], x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..h.len().min(n + 1)).map(|k| h[k] * x[n - k]).sum())
        .collect()
}

/// `sum_k |h[k] x[n - k]|`, the scale of the rounding error in output `n`.
fn convolve_abs(h: &[f64], x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| (0..h.len().min(n + 1)).map(|k| (h[k] * x[n - k]).abs()).sum())
        .collect()
}

/// Runs a block node over whole blocks of mono `input`, returning `[T][outputs]` frames.
fn run_blocks<V: GenericVector, A: BlockSliceNode<V>>(
    node: &mut A,
    buf: &mut [V::Element],
    input: &[V::Element],
) -> Vec<V::Element> {
    let (b, c) = (node.block(), node.outputs());
    let mut out = vec![V::Element::ZERO; input.len() * c];
    for (x, y) in input.chunks_exact(b).zip(out.chunks_exact_mut(b * c)) {
        node.process(buf, x, y);
    }
    out
}

/// Direct FIR against the f64 convolution of the same (f32-rounded) taps and input.
/// Each output is a sum of `L` products rounded once per FMA, so `|error| <= gamma_L
/// sum_k |h_k x_{n-k}|` with `gamma_L = L eps / (1 - L eps)` (Higham, *Accuracy and
/// Stability of Numerical Algorithms*, eq. 3.4 for dot products).
#[test]
fn direct_fir_matches_direct_convolution() {
    let mut rng = Rng(5);
    // 13 vectors per block: the 8-, 4- and 1-vector tiles all run.
    let (taps, outputs, block) = (37, 2, 104);
    let h: Vec<Vec<f32>> = (0..outputs)
        .map(|_| (0..taps).map(|_| rng.normal() as f32).collect())
        .collect();
    let x: Vec<f32> = (0..12 * block).map(|_| rng.normal() as f32).collect();

    let mut fir = DirectFir::<F8>::new(taps, outputs, block);
    let mut buf = vec![0f32; fir.buffer_len()];
    for (c, hc) in h.iter().enumerate() {
        fir.set_taps(&mut buf, c, hc);
    }
    let y = run_blocks(&mut fir, &mut buf, &x);

    let eps = f32::EPSILON as f64 / 2.0;
    let gamma = taps as f64 * eps / (1.0 - taps as f64 * eps);
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    for (c, hc) in h.iter().enumerate() {
        let hd: Vec<f64> = hc.iter().map(|&v| v as f64).collect();
        let (want, scale) = (convolve(&hd, &xd), convolve_abs(&hd, &xd));
        for n in 0..x.len() {
            let err = (y[n * outputs + c] as f64 - want[n]).abs();
            assert!(
                err <= gamma * scale[n],
                "output {c} sample {n}: error {err:e} over bound {:e}",
                gamma * scale[n]
            );
        }
    }
}

/// Streaming adapters: output lags input by exactly one block whatever the chunking,
/// so every chunking gives bit-identical output, equal to whole-block calls shifted by
/// one block. Borrowed and owned buffers agree, and `reset` returns to the fresh state.
#[test]
fn block_adapters_stream_one_block_late() {
    let mut rng = Rng(11);
    let (taps, outputs, block) = (20, 3, 8);
    let h: Vec<Vec<f64>> = (0..outputs)
        .map(|_| (0..taps).map(|_| rng.normal()).collect())
        .collect();
    let x: Vec<f64> = (0..50 * block + 5).map(|_| rng.normal()).collect();
    let make = || {
        let mut node = OwnedBlock::new(DirectFir::<V4>::new(taps, outputs, block));
        let (fir, buf) = node.parts();
        for (c, hc) in h.iter().enumerate() {
            fir.set_taps(buf, c, hc);
        }
        node
    };

    let whole = x.len() / block * block;
    let mut direct = make();
    let (fir, buf) = direct.parts();
    let reference = run_blocks(fir, buf, &x[..whole]);

    let mut outs = Vec::new();
    for chunk in [1, 7, 64, 333] {
        let mut node = make();
        assert_eq!(node.latency(), block);
        let mut y = vec![0.0; x.len() * outputs];
        for (xs, ys) in x.chunks(chunk).zip(y.chunks_mut(chunk * outputs)) {
            node.process(xs, ys);
        }
        outs.push(y);
    }
    for y in &outs[1..] {
        assert_eq!(y, &outs[0], "chunking changed the output");
    }
    let y = &outs[0];
    assert!(y[..block * outputs].iter().all(|&v| v == 0.0), "first block is silent");
    assert_eq!(
        &y[block * outputs..],
        &reference[..y.len() - block * outputs],
        "one block late"
    );

    // Borrowed buffer and reset.
    let fir = {
        let mut f = DirectFir::<V4>::new(taps, outputs, block);
        let mut tmp = vec![0.0; f.buffer_len()];
        for (c, hc) in h.iter().enumerate() {
            f.set_taps(&mut tmp, c, hc);
        }
        (f, tmp)
    };
    let mut mem = vec![0.0; stream_len::<V4, _>(&fir.0)];
    mem[..fir.1.len()].copy_from_slice(&fir.1);
    let mut borrowed = BorrowedBlock::<V4, _>::new(fir.0, &mut mem);
    let mut first = vec![0.0; x.len() * outputs];
    borrowed.process(&x, &mut first);
    assert_eq!(&first, y, "borrowed == owned");
    borrowed.reset();
    let mut again = vec![0.0; x.len() * outputs];
    borrowed.process(&x, &mut again);
    assert_eq!(again, first, "reset keeps taps, clears history");
}

#[cfg(feature = "realfft")]
mod upols {
    use super::*;
    use thermite_dsp::conv::{RealFft, Upols};

    /// UPOLS error bound per output block `m`, derived from the exact identity
    /// `||y_p||_2 <= ||h_p||_1 ||x_p||_2` (each partition's circular convolution, by
    /// Parseval and `|H_p[k]| <= ||h_p||_1`): each partition's contribution is perturbed
    /// relatively by the forward transforms of input and taps and the inverse transform
    /// (each `log2(2B) eta`, `eta = 6 eps`: Higham, *Accuracy and Stability*, ch. 24,
    /// `eta = mu + gamma_4 (sqrt 2 + mu)` with accurate twiddles), the complex product
    /// (`2 eps`) and the `P`-term accumulation (`P eps`). So `||e_m||_2 <= (3 log2(2B)
    /// eta + (P + 2) eps) sum_p ||h_p||_1 ||x_{m-p}||_2`, `x_{m-p}` the transformed
    /// window of `2B` inputs. The f64 reference adds its own summation error.
    fn check<V: FloatVector>(eps: f64, to: impl Fn(f64) -> V::Element, from: impl Fn(V::Element) -> f64)
    where
        RealFft<V::Element>: thermite_dsp::conv::FftBackend<V::Element>,
        V::Element: realfft::FftNum,
    {
        let mut rng = Rng(21);
        let (block, len, outputs, blocks) = (64usize, 300usize, 3usize, 20usize);
        let h: Vec<Vec<f64>> = (0..outputs)
            .map(|_| (0..len).map(|_| from(to(rng.normal()))).collect())
            .collect();
        let x: Vec<f64> = (0..block * blocks).map(|_| from(to(rng.normal()))).collect();

        let mut conv = Upols::<V, _>::new(RealFft::new(2 * block), block, len, outputs);
        let p_n = conv.parts();
        assert_eq!(p_n, 5);
        let mut buf = vec![to(0.0); conv.buffer_len()];
        // Output 0 by `set_ir`, the rest by `set_ir_frames` on a frame copy.
        let frames: Vec<V::Element> = (0..len)
            .flat_map(|t| (0..outputs).map(move |c| (t, c)))
            .map(|(t, c)| to(h[c][t]))
            .collect();
        conv.set_ir_frames(&mut buf, &frames);
        let h0: Vec<V::Element> = h[0].iter().map(|&v| to(v)).collect();
        conv.set_ir(&mut buf, 0, &h0);
        let xs: Vec<V::Element> = x.iter().map(|&v| to(v)).collect();
        let y = run_blocks(&mut conv, &mut buf, &xs);

        let eta = 6.0 * eps;
        let rel = 3.0 * (2.0 * block as f64).log2() * eta + (p_n + 2) as f64 * eps;
        let gamma = len as f64 * 1.12e-16;
        let win = |m: isize| -> f64 {
            let start = (m - 1) * block as isize;
            (start..start + 2 * block as isize)
                .filter(|&i| i >= 0)
                .map(|i| x[i as usize].powi(2))
                .sum::<f64>()
                .sqrt()
        };
        for c in 0..outputs {
            let (want, scale) = (convolve(&h[c], &x), convolve_abs(&h[c], &x));
            let norm1: Vec<f64> = (0..p_n)
                .map(|p| {
                    h[c][p * block..((p + 1) * block).min(len)]
                        .iter()
                        .map(|v| v.abs())
                        .sum()
                })
                .collect();
            for m in 0..blocks {
                let span = m * block..(m + 1) * block;
                let err = span
                    .clone()
                    .map(|n| (from(y[n * outputs + c]) - want[n]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let reference = span.map(|n| (gamma * scale[n]).powi(2)).sum::<f64>().sqrt();
                let bound = rel * (0..p_n).map(|p| norm1[p] * win(m as isize - p as isize)).sum::<f64>() + reference;
                assert!(err <= bound, "output {c} block {m}: error {err:e} over bound {bound:e}");
            }
        }
    }

    #[test]
    fn upols_matches_direct_convolution_f32() {
        check::<F8>(f32::EPSILON as f64 / 2.0, |v| v as f32, |v| v as f64);
    }

    #[test]
    fn upols_matches_direct_convolution_f64() {
        check::<V4>(f64::EPSILON / 2.0, |v| v, |v| v);
    }
}

/// Cost per sample of a plan under `cost`, from the formula in
/// [`Partitioning::optimal`]'s docs: per segment `(1 + C) a 2P floor(log2 2P) / P + C 4 n
/// (P + 1) / P`.
fn plan_cost(plan: &Partitioning, outputs: usize, cost: CostModel) -> f64 {
    let (c, a) = (outputs as f64, cost.fft_num as f64 / cost.fft_den as f64);
    (0..plan.count())
        .map(|j| {
            let (_, p, n) = plan.segment(j);
            let p = p as f64;
            (1.0 + c) * a * 2.0 * p * (2.0 * p).log2().floor() / p + c * 4.0 * n as f64 * (p + 1.0) / p
        })
        .sum()
}

/// Every segment starts at the sum of the earlier spans, no earlier than `size - block`,
/// and the plan covers `len`.
fn assert_legal(plan: &Partitioning, len: usize) {
    let b = plan.block();
    let mut offset = 0;
    for j in 0..plan.count() {
        let (o, p, n) = plan.segment(j);
        assert_eq!(o, offset, "segment {j} contiguous");
        assert!(p % b == 0 && n > 0 && o + b >= p, "segment {j} = ({o}, {p}, {n}) legal");
        offset += p * n;
    }
    assert_eq!(plan.len(), offset);
    assert!(offset >= len, "covers {len}");
}

/// Plans by hand: Gardner with one partition per size starts size `2^k B` at its earliest
/// tap `(2^k - 1) B`, two per size at `2 (2^k - 1) B`. The size cap hands the rest to the
/// last segment. `optimal` equals a brute-force search over every increasing legal plan
/// (small case), and is no costlier than the uniform and Gardner plans (long case).
#[test]
fn nupols_partitionings() {
    let g1 = Partitioning::gardner(32, 1500, 1, 512);
    let want = [(0, 32, 1), (32, 64, 1), (96, 128, 1), (224, 256, 1), (480, 512, 2)];
    assert_eq!(g1.count(), want.len());
    for (j, &w) in want.iter().enumerate() {
        assert_eq!(g1.segment(j), w);
    }
    let g2 = Partitioning::gardner(32, 1500, 2, 256);
    let want = [(0, 32, 2), (64, 64, 2), (192, 128, 2), (448, 256, 5)];
    assert_eq!(g2.count(), want.len());
    for (j, &w) in want.iter().enumerate() {
        assert_eq!(g2.segment(j), w);
    }
    assert_eq!(Partitioning::uniform(64, 300).segment(0), (0, 64, 5));
    for plan in [g1, g2] {
        assert_legal(&plan, 1500);
    }

    // Brute force: increasing sizes `b 2^k <= max`, minimal last segment.
    #[allow(clippy::too_many_arguments)]
    fn search(
        b: usize,
        l: usize,
        max: usize,
        o: usize,
        k_min: usize,
        plan: &mut Vec<(usize, usize)>,
        best: &mut (f64, Vec<(usize, usize)>),
        c: usize,
    ) {
        if o >= l {
            let p = Partitioning::new(b, plan);
            let cost = plan_cost(&p, c, CostModel::default());
            if cost < best.0 {
                *best = (cost, plan.clone());
            }
            return;
        }
        let mut k = k_min;
        while b << k <= max {
            let step = 1 << k;
            if o + 1 >= step {
                let mut n = 1;
                loop {
                    plan.push((b << k, n));
                    search(b, l, max, o + n * step, k + 1, plan, best, c);
                    plan.pop();
                    if o + n * step >= l {
                        break;
                    }
                    n += 1;
                }
            }
            k += 1;
        }
    }
    for (b, len, c, max) in [(4usize, 100usize, 2, 64), (8, 200, 1, 64), (4, 90, 4, 32)] {
        let mut best = (f64::INFINITY, Vec::new());
        search(b, len.div_ceil(b), max, 0, 0, &mut Vec::new(), &mut best, c);
        let opt = Partitioning::optimal(b, len, c, max, CostModel::default());
        assert_legal(&opt, len);
        let got = plan_cost(&opt, c, CostModel::default());
        assert!(
            (got - best.0).abs() <= 1e-12 * best.0,
            "optimal {got} vs brute force {} ({:?})",
            best.0,
            best.1
        );
    }

    let cost = CostModel::default();
    let len = 72_000;
    let opt = Partitioning::optimal(256, len, 2, 16_384, cost);
    assert_legal(&opt, len);
    let opt_cost = plan_cost(&opt, 2, cost);
    for other in [
        Partitioning::uniform(256, len),
        Partitioning::gardner(256, len, 1, 16_384),
        Partitioning::gardner(256, len, 2, 16_384),
    ] {
        assert!(
            opt_cost <= plan_cost(&other, 2, cost) * (1.0 + 1e-12),
            "optimal beats {other:?}"
        );
    }
}

#[test]
#[should_panic(expected = "starts before size - block")]
fn nupols_rejects_early_large_segment() {
    // A 64-tap segment at tap 32 with block 16: its outputs would answer input 48
    // samples old, which has not been transformed in time.
    Partitioning::new(16, &[(16, 2), (64, 1)]);
}

#[cfg(feature = "realfft")]
mod nupols {
    use super::*;
    use thermite_dsp::conv::{Nupols, RealFft, Upols};

    /// Error bound per base block, from the UPOLS bound (see `upols::check`) applied to
    /// each segment: a base block lies inside exactly one output block of every segment,
    /// so its error is at most the sum over segments of that output block's bound,
    /// `rel_j sum_p ||h_{j,p}||_1 ||x window_{j,p}||_2`, with `rel_j = 3 log2(2 P_j) eta +
    /// (n_j + 2) eps`. Segment `j` (first tap `o_j`, input delay `d_j = o_j + B - P_j`)
    /// covering base block `m` fires at the `t_f` in `(mB + B - P_j, mB + B]` with `t_f =
    /// d_j mod P_j`. Partition `p` multiplies the window `[t_f - d_j - (p + 2) P_j, t_f -
    /// d_j - p P_j)`.
    fn check<V: FloatVector>(
        eps: f64,
        plan: Partitioning,
        len: usize,
        to: impl Fn(f64) -> V::Element,
        from: impl Fn(V::Element) -> f64,
    ) where
        RealFft<V::Element>: thermite_dsp::conv::FftBackend<V::Element>,
        V::Element: realfft::FftNum,
    {
        let mut rng = Rng(23);
        let (block, outputs) = (plan.block(), 2usize);
        let blocks = 3 * plan.len() / block;
        let h: Vec<Vec<f64>> = (0..outputs)
            .map(|_| (0..len).map(|_| from(to(rng.normal()))).collect())
            .collect();
        let x: Vec<f64> = (0..block * blocks).map(|_| from(to(rng.normal()))).collect();

        let mut conv = Nupols::<V, _>::new(&plan, outputs, RealFft::new);
        let mut buf = vec![to(0.0); conv.buffer_len()];
        let frames: Vec<V::Element> = (0..len)
            .flat_map(|t| (0..outputs).map(move |c| (t, c)))
            .map(|(t, c)| to(h[c][t]))
            .collect();
        conv.set_ir_frames(&mut buf, &frames);
        let h0: Vec<V::Element> = h[0].iter().map(|&v| to(v)).collect();
        conv.set_ir(&mut buf, 0, &h0);
        let xs: Vec<V::Element> = x.iter().map(|&v| to(v)).collect();
        let y = run_blocks(&mut conv, &mut buf, &xs);

        let eta = 6.0 * eps;
        let gamma = len as f64 * 1.12e-16;
        let win = |start: i64, n: i64| -> f64 {
            (start.max(0)..(start + n).max(0))
                .map(|i| x[i as usize].powi(2))
                .sum::<f64>()
                .sqrt()
        };
        for c in 0..outputs {
            let (want, scale) = (convolve(&h[c], &x), convolve_abs(&h[c], &x));
            for m in 0..blocks {
                let mut bound = 0.0;
                for j in 0..plan.count() {
                    let (o, p, n) = plan.segment(j);
                    let (b, p, d) = (block as i64, p as i64, (o + block - p) as i64);
                    let end = m as i64 * b + b;
                    let t_f = end - (end - d).rem_euclid(p);
                    let rel = 3.0 * (2.0 * p as f64).log2() * eta + (n + 2) as f64 * eps;
                    for q in 0..n as i64 {
                        let taps =
                            &h[c][((o as i64 + q * p) as usize).min(len)..((o as i64 + (q + 1) * p) as usize).min(len)];
                        let norm1: f64 = taps.iter().map(|v| v.abs()).sum();
                        bound += rel * norm1 * win(t_f - d - (q + 2) * p, 2 * p);
                    }
                }
                let span = m * block..(m + 1) * block;
                let err = span
                    .clone()
                    .map(|n| (from(y[n * outputs + c]) - want[n]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let reference = span.map(|n| (gamma * scale[n]).powi(2)).sum::<f64>().sqrt();
                assert!(
                    err <= bound + reference,
                    "output {c} block {m}: error {err:e} over bound {:e}",
                    bound + reference
                );
            }
        }
    }

    #[test]
    fn nupols_matches_direct_convolution_f32() {
        let eps = f32::EPSILON as f64 / 2.0;
        check::<F8>(
            eps,
            Partitioning::gardner(32, 1500, 1, 512),
            1500,
            |v| v as f32,
            |v| v as f64,
        );
        check::<F8>(
            eps,
            Partitioning::gardner(32, 1200, 2, 256),
            1100,
            |v| v as f32,
            |v| v as f64,
        );
        check::<F8>(
            eps,
            Partitioning::optimal(16, 900, 2, 256, CostModel::default()),
            900,
            |v| v as f32,
            |v| v as f64,
        );
    }

    #[test]
    fn nupols_matches_direct_convolution_f64() {
        check::<V4>(
            f64::EPSILON / 2.0,
            Partitioning::gardner(32, 1500, 1, 512),
            1500,
            |v| v,
            |v| v,
        );
        check::<V4>(
            f64::EPSILON / 2.0,
            Partitioning::new(32, &[(32, 3), (128, 2), (256, 4)]),
            1300,
            |v| v,
            |v| v,
        );
    }

    /// A one-segment plan is UPOLS: same windows, transforms and accumulation order, so
    /// the outputs are bit-identical. Then streaming through `OwnedBlock` in any chunking
    /// equals whole blocks one block late, and `reset` replays it.
    #[test]
    fn nupols_uniform_equals_upols_and_streams() {
        let mut rng = Rng(29);
        let (block, len, outputs) = (32usize, 200usize, 2usize);
        let h: Vec<Vec<f32>> = (0..outputs)
            .map(|_| (0..len).map(|_| rng.normal() as f32).collect())
            .collect();
        let x: Vec<f32> = (0..40 * block + 7).map(|_| rng.normal() as f32).collect();
        let whole = x.len() / block * block;

        let mut up = Upols::<F8, _>::with_real_fft(block, len, outputs);
        let mut ubuf = vec![0.0f32; up.buffer_len()];
        let mut nu = Nupols::<F8, _>::new(&Partitioning::uniform(block, len), outputs, RealFft::new);
        let mut nbuf = vec![0.0f32; nu.buffer_len()];
        for (c, hc) in h.iter().enumerate() {
            up.set_ir(&mut ubuf, c, hc);
            nu.set_ir(&mut nbuf, c, hc);
        }
        assert_eq!(
            run_blocks(&mut up, &mut ubuf, &x[..whole]),
            run_blocks(&mut nu, &mut nbuf, &x[..whole]),
            "uniform NUPOLS == UPOLS"
        );

        let plan = Partitioning::gardner(block, len, 1, 128);
        let make = || {
            let mut node = OwnedBlock::new(Nupols::<F8, _>::new(&plan, outputs, RealFft::new));
            let (conv, buf) = node.parts();
            for (c, hc) in h.iter().enumerate() {
                conv.set_ir(buf, c, hc);
            }
            node
        };
        let mut direct = make();
        let (conv, buf) = direct.parts();
        let reference = run_blocks(conv, buf, &x[..whole]);
        for chunk in [1, 5, 32, 100, 517] {
            let mut node = make();
            let mut y = vec![0.0f32; x.len() * outputs];
            for (xs, ys) in x.chunks(chunk).zip(y.chunks_mut(chunk * outputs)) {
                node.process(xs, ys);
            }
            assert!(y[..block * outputs].iter().all(|&v| v == 0.0), "first block is silent");
            assert_eq!(
                &y[block * outputs..],
                &reference[..y.len() - block * outputs],
                "chunk {chunk}: one block late"
            );
            if chunk == 517 {
                node.reset();
                let mut again = vec![0.0f32; x.len() * outputs];
                node.process(&x, &mut again);
                assert_eq!(again, y, "reset keeps the response, clears history");
            }
        }
    }
}

/// Sparse FIR against the dense f64 convolution: 2 inputs, 3 outputs, delays to 3000
/// (with repeats), blocks of 13 vectors (all three tiles), and enough blocks that the
/// 4096-row ring wraps twice. Each output sums `T` products: `|error| <= gamma_T sum |g
/// x|`.
#[test]
fn sparse_fir_matches_dense_convolution() {
    let mut rng = Rng(51);
    let (block, blocks) = (104, 80);
    let mut lists: Vec<Vec<Tap<f32>>> = (0..6)
        .map(|_| {
            (0..40)
                .map(|_| Tap {
                    delay: (rng.uniform() * 3000.0) as u32,
                    gain: rng.normal() as f32,
                })
                .collect()
        })
        .collect();
    let repeat = lists[0][0];
    lists[0].push(repeat);
    let taps: [[Vec<Tap<f32>>; 2]; 3] = std::array::from_fn(|c| std::array::from_fn(|i| lists[c * 2 + i].clone()));
    let mut fir = SparseFir::<F8, _, 2, 3>::new(taps, block);
    let mut buf = vec![0f32; fir.buffer_len()];
    let x: Vec<f32> = (0..2 * block * blocks).map(|_| rng.normal() as f32).collect();
    let mut y = vec![0f32; 3 * block * blocks];
    for (xs, ys) in x.chunks_exact(2 * block).zip(y.chunks_exact_mut(3 * block)) {
        fir.process(&mut buf, xs, ys);
    }
    let eps = f32::EPSILON as f64 / 2.0;
    for c in 0..3 {
        let count = (lists[2 * c].len() + lists[2 * c + 1].len()) as f64;
        let gamma = count * eps / (1.0 - count * eps);
        for n in 0..block * blocks {
            let (mut want, mut scale) = (0.0f64, 0.0f64);
            for i in 0..2 {
                for t in &lists[2 * c + i] {
                    if let Some(m) = n.checked_sub(t.delay as usize) {
                        let p = t.gain as f64 * x[2 * m + i] as f64;
                        want += p;
                        scale += p.abs();
                    }
                }
            }
            let err = (y[3 * n + c] as f64 - want).abs();
            assert!(
                err <= gamma * scale,
                "output {c} sample {n}: error {err:e} over {:e}",
                gamma * scale
            );
        }
    }
}

#[cfg(feature = "realfft")]
mod mimo {
    use super::*;
    use thermite_dsp::conv::MimoUpols;
    use thermite_dsp::node::BlockSliceNode;
    type P4 = thermite::backend::scalar::f64x4;

    /// `MimoUpols` against the f64 direct sum `y_c = sum_i h_{c,i} * x_i`. Per output block
    /// `m` the UPOLS bound (see `upols::check`) holds term by term: each
    /// (input, partition) product carries the transforms' relative error
    /// `3 log2(2B) eta` and the accumulation of all `I P` terms `(I P + 2) eps`, so
    /// `||e_m|| <= rel sum_i sum_p ||h_{c,i,p}||_1 ||x_{i, m-p}||_2` plus the reference's
    /// own summation error.
    #[test]
    fn mimo_matches_direct_convolution() {
        let (block, len, ins, outs, blocks) = (32usize, 100usize, 3usize, 2usize, 12usize);
        let h: Vec<Vec<f64>> = (0..ins * outs).map(|k| noise(len, 20 + k as u64)).collect();
        let x: Vec<Vec<f64>> = (0..ins).map(|i| noise(block * blocks, 40 + i as u64)).collect();
        let mut conv = MimoUpols::<P4, _>::with_real_fft(block, len, ins, outs);
        let p_n = conv.parts();
        let mut buf = vec![0.0; conv.buffer_len()];
        for c in 0..outs {
            for i in 0..ins {
                conv.set_ir(&mut buf, c, i, &h[c * ins + i]);
            }
        }
        let frames: Vec<f64> = (0..block * blocks)
            .flat_map(|t| (0..ins).map(move |i| (t, i)))
            .map(|(t, i)| x[i][t])
            .collect();
        let mut y = vec![0.0; block * blocks * outs];
        for (xs, ys) in frames.chunks_exact(block * ins).zip(y.chunks_exact_mut(block * outs)) {
            conv.process(&mut buf, xs, ys);
        }

        let eps = f64::EPSILON / 2.0;
        let rel = 3.0 * (2.0 * block as f64).log2() * 6.0 * eps + (ins * p_n + 2) as f64 * eps;
        let gamma = (len * ins) as f64 * 1.12e-16;
        let win = |i: usize, m: isize| -> f64 {
            let start = (m - 1) * block as isize;
            (start..start + 2 * block as isize)
                .filter(|&t| t >= 0)
                .map(|t| x[i][t as usize].powi(2))
                .sum::<f64>()
                .sqrt()
        };
        for c in 0..outs {
            let mut want = vec![0.0; block * blocks];
            let mut scale = vec![0.0; block * blocks];
            for i in 0..ins {
                for n in 0..block * blocks {
                    for k in 0..len.min(n + 1) {
                        want[n] += h[c * ins + i][k] * x[i][n - k];
                        scale[n] += (h[c * ins + i][k] * x[i][n - k]).abs();
                    }
                }
            }
            for m in 0..blocks {
                let span = m * block..(m + 1) * block;
                let err = span
                    .clone()
                    .map(|n| (y[n * outs + c] - want[n]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let reference = span.map(|n| (gamma * scale[n]).powi(2)).sum::<f64>().sqrt();
                let mut bound = reference;
                for i in 0..ins {
                    for p in 0..p_n {
                        let norm1: f64 = h[c * ins + i][p * block..((p + 1) * block).min(len)]
                            .iter()
                            .map(|v| v.abs())
                            .sum();
                        bound += rel * norm1 * win(i, m as isize - p as isize);
                    }
                }
                assert!(err <= bound, "output {c} block {m}: error {err:e} over bound {bound:e}");
            }
        }
    }

    #[cfg(feature = "thermite-fft")]
    mod lanes {
        use super::*;
        use thermite_dsp::conv::LaneUpols;
        use thermite_complex::RealFloatVector;
        use thermite_fft::FftReal;

        /// The lane element, from and to the f64 reference.
        trait El: Copy + Into<f64> {
            /// Unit roundoff.
            const U: f64;
            fn of(x: f64) -> Self;
        }

        impl El for f32 {
            const U: f64 = f32::EPSILON as f64 / 2.0;
            fn of(x: f64) -> Self {
                x as f32
            }
        }

        impl El for f64 {
            const U: f64 = f64::EPSILON / 2.0;
            fn of(x: f64) -> Self {
                x
            }
        }

        /// `LaneUpols` against the f64 direct sum and against `MimoUpols`, with only the
        /// pairs `mask(c, i)` loaded.
        ///
        /// Bound: as `mimo_matches_direct_convolution`, with the element's unit roundoff
        /// `u`. Its transform term `3 log2(2B) 6u` covers the lane-batched real FFT
        /// (`(4 log2(B) + 8) 2u` per transform, Higham Thm 24.2, as in thermite-fft's
        /// `real_tol`). The accumulation runs over the padded inputs `G L` and every
        /// partition, then a lane reduction of at most `L` roundings, so its term is
        /// `(G L P + L + 2) u`. Inputs and responses are rounded to the element first and
        /// the reference uses the rounded values. `MimoUpols` meets the same bound, so the
        /// two differ by at most twice it.
        ///
        /// Then a reset and a rerun of the first blocks must match the first run bit for
        /// bit, and only the (output, group) pairs with a loaded response are active.
        #[allow(clippy::too_many_arguments)]
        fn check<V: RealFloatVector>(block: usize, len: usize, ins: usize, outs: usize, blocks: usize, mask: fn(usize, usize) -> bool, seed: u64)
        where
            V::Element: FftReal + El + realfft::FftNum,
        {
            let l = V::LANES;
            let groups = ins.div_ceil(l);
            let h: Vec<Vec<f64>> = (0..ins * outs)
                .map(|k| {
                    if mask(k / ins, k % ins) {
                        noise(len, seed + k as u64).iter().map(|&v| V::Element::of(v).into()).collect()
                    } else {
                        vec![0.0; len]
                    }
                })
                .collect();
            let x: Vec<Vec<f64>> = (0..ins)
                .map(|i| noise(block * blocks, seed + 1000 + i as u64).iter().map(|&v| V::Element::of(v).into()).collect())
                .collect();

            let mut lane = LaneUpols::<V>::new(block, len, ins, outs);
            let mut mimo = MimoUpols::<V, _>::with_real_fft(block, len, ins, outs);
            let p_n = lane.parts();
            let mut lbuf = vec![V::Element::of(0.0); lane.buffer_len()];
            let mut mbuf = vec![V::Element::of(0.0); mimo.buffer_len()];
            let mut want_active = 0;
            for c in 0..outs {
                for g in 0..groups {
                    want_active += usize::from((g * l..((g + 1) * l).min(ins)).any(|i| mask(c, i)));
                }
                for i in 0..ins {
                    if mask(c, i) {
                        let ir: Vec<V::Element> = h[c * ins + i].iter().map(|&v| V::Element::of(v)).collect();
                        lane.set_ir(&mut lbuf, c, i, &ir);
                        mimo.set_ir(&mut mbuf, c, i, &ir);
                    }
                }
            }
            assert_eq!(lane.active_pairs(), want_active, "active pairs");

            let frames: Vec<V::Element> = (0..block * blocks)
                .flat_map(|t| (0..ins).map(move |i| (t, i)))
                .map(|(t, i)| V::Element::of(x[i][t]))
                .collect();
            #[allow(clippy::type_complexity)]
            let run = |conv: &mut dyn FnMut(&[V::Element], &mut [V::Element]), n: usize| -> Vec<f64> {
                let mut y = vec![V::Element::of(0.0); block * n * outs];
                for (xs, ys) in frames.chunks_exact(block * ins).zip(y.chunks_exact_mut(block * outs)) {
                    conv(xs, ys);
                }
                y.into_iter().map(Into::into).collect()
            };
            let y_lane = run(&mut |xs, ys| lane.process(&mut lbuf, xs, ys), blocks);
            let y_mimo = run(&mut |xs, ys| mimo.process(&mut mbuf, xs, ys), blocks);
            lane.reset(&mut lbuf);
            let again = run(&mut |xs, ys| lane.process(&mut lbuf, xs, ys), 3);
            assert!(
                again.iter().zip(&y_lane).all(|(a, b)| a.to_bits() == b.to_bits()),
                "reset then rerun differs from a fresh run"
            );

            let u = <V::Element as El>::U;
            let rel = 3.0 * (2.0 * block as f64).log2() * 6.0 * u + (groups * l * p_n + l + 2) as f64 * u;
            let gamma = (len * ins) as f64 * 1.12e-16;
            let win = |i: usize, m: isize| -> f64 {
                let start = (m - 1) * block as isize;
                (start..start + 2 * block as isize)
                    .filter(|&t| t >= 0)
                    .map(|t| x[i][t as usize].powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            for c in 0..outs {
                let mut want = vec![0.0; block * blocks];
                let mut scale = vec![0.0; block * blocks];
                for i in 0..ins {
                    for n in 0..block * blocks {
                        for k in 0..len.min(n + 1) {
                            want[n] += h[c * ins + i][k] * x[i][n - k];
                            scale[n] += (h[c * ins + i][k] * x[i][n - k]).abs();
                        }
                    }
                }
                for m in 0..blocks {
                    let span = m * block..(m + 1) * block;
                    let dist = |y: &[f64]| -> f64 { span.clone().map(|n| (y[n * outs + c] - want[n]).powi(2)).sum::<f64>().sqrt() };
                    let reference = span.clone().map(|n| (gamma * scale[n]).powi(2)).sum::<f64>().sqrt();
                    let mut bound = reference;
                    for i in 0..ins {
                        for p in 0..p_n {
                            let norm1: f64 = h[c * ins + i][p * block..((p + 1) * block).min(len)]
                                .iter()
                                .map(|v| v.abs())
                                .sum();
                            bound += rel * norm1 * win(i, m as isize - p as isize);
                        }
                    }
                    let (el, em) = (dist(&y_lane), dist(&y_mimo));
                    let between = span
                        .clone()
                        .map(|n| (y_lane[n * outs + c] - y_mimo[n * outs + c]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let tag = format!("I={ins} O={outs} L={l} output {c} block {m}");
                    assert!(el <= bound, "{tag}: LaneUpols error {el:e} over bound {bound:e}");
                    assert!(em <= bound, "{tag}: MimoUpols error {em:e} over bound {bound:e}");
                    assert!(between <= 2.0 * bound, "{tag}: LaneUpols vs MimoUpols {between:e} over {:e}", 2.0 * bound);
                }
            }
        }

        fn full(_: usize, _: usize) -> bool {
            true
        }

        /// Ear `c` reads channels `16 c..16 c + 16` only.
        fn bilateral(c: usize, i: usize) -> bool {
            i / 16 == c
        }

        #[test]
        fn lane_upols_matches_direct_and_mimo() {
            check::<P4>(32, 100, 16, 2, 12, full, 300);
            check::<P4>(32, 100, 32, 2, 8, full, 400);
            check::<P4>(32, 100, 32, 2, 8, bilateral, 500);
            check::<P4>(32, 100, 10, 3, 12, full, 600);
            // 7 partitions: a 4-partition pass, then 3 single ones, over a wrapping slot.
            check::<P4>(32, 200, 6, 2, 12, full, 650);
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn lane_upols_f32x8_matches_direct_and_mimo() {
            type F8 = thermite::simd::f32x8<thermite::backend::x86_v3::X86V3>;
            if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
                return;
            }
            check::<F8>(32, 100, 12, 2, 12, full, 700);
            check::<F8>(32, 100, 32, 2, 8, bilateral, 800);
            check::<F8>(32, 100, 16, 2, 8, full, 900);
            check::<F8>(32, 200, 12, 2, 12, full, 950);
        }
    }
}

#[cfg(feature = "thermite-fft")]
mod fft_backend {
    use thermite_dsp::conv::{FftBackend, ThermiteFft};

    /// A cosine on bin `k` with amplitude 1 has `X_k = n / 2`, and the inverse scales by `n`.
    #[test]
    fn thermite_fft_backend() {
        let n = 64;
        let k = 5;
        let x: Vec<f32> = (0..n)
            .map(|i| (std::f32::consts::TAU * (k * i) as f32 / n as f32).cos())
            .collect();
        let mut fft = ThermiteFft::<f32>::new(n);
        assert_eq!(fft.len(), n);
        let (mut re, mut im) = (vec![0.0f32; n / 2 + 1], vec![0.0f32; n / 2 + 1]);
        fft.forward(&x, &mut re, &mut im);
        for b in 0..=n / 2 {
            let want = if b == k { n as f32 / 2.0 } else { 0.0 };
            assert!((re[b] - want).abs() < 1e-4 && im[b].abs() < 1e-4, "bin {b}: {} {}", re[b], im[b]);
        }
        let mut y = vec![0.0f32; n];
        fft.inverse(&re, &im, &mut y);
        for i in 0..n {
            assert!((y[i] - n as f32 * x[i]).abs() < 1e-3, "sample {i}");
        }
    }

    /// The `try_` forms refuse every wrong length without writing, and otherwise give
    /// exactly what the panicking forms give.
    #[test]
    fn thermite_fft_backend_try_forms() {
        use thermite_dsp::conv::FftBackendError;

        for n in [8usize, 64, 1024] {
            let bins = n / 2 + 1;
            let x: Vec<f32> = (0..n).map(|i| ((i * 5 + 1) % 13) as f32 - 6.0).collect();
            let mut fft = ThermiteFft::<f32>::new(n);
            let (mut re, mut im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
            let mut y = vec![0.0f32; n];

            let bad = Err(FftBackendError::Length);
            assert_eq!(fft.try_forward(&x[..n - 1], &mut re, &mut im), bad, "n = {n}");
            assert_eq!(fft.try_forward(&x, &mut re[..bins - 1], &mut im), bad, "n = {n}");
            assert_eq!(fft.try_forward(&x, &mut re, &mut im[..bins - 1]), bad, "n = {n}");
            assert_eq!(fft.try_forward(&[], &mut re, &mut im), bad, "n = {n}");
            assert_eq!(fft.try_inverse(&re[..bins - 1], &im, &mut y), bad, "n = {n}");
            assert_eq!(fft.try_inverse(&re, &im[..bins - 1], &mut y), bad, "n = {n}");
            assert_eq!(fft.try_inverse(&re, &im, &mut y[..n - 1]), bad, "n = {n}");
            assert!(re.iter().chain(&im).chain(&y).all(|&v| v == 0.0), "n = {n}: a refused call wrote");

            let (mut want_re, mut want_im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
            fft.forward(&x, &mut want_re, &mut want_im);
            assert_eq!(fft.try_forward(&x, &mut re, &mut im), Ok(()));
            assert_eq!((&re, &im), (&want_re, &want_im), "n = {n}");

            let mut want_y = vec![0.0f32; n];
            fft.inverse(&want_re, &want_im, &mut want_y);
            assert_eq!(fft.try_inverse(&re, &im, &mut y), Ok(()));
            assert_eq!(y, want_y, "n = {n}");
        }
    }

    /// A longer output is fine: its first `n` samples are written.
    #[cfg(feature = "realfft")]
    #[test]
    fn realfft_try_inverse_takes_a_longer_output() {
        let mut fft = thermite_dsp::conv::RealFft::<f64>::new(8);
        let mut re = [0.0; 5];
        re[0] = 1.0;
        let mut y = [7.0; 16];
        assert_eq!(fft.try_inverse(&re, &[0.0; 5], &mut y), Ok(()));
        assert!(y[..8].iter().all(|v| (v - 1.0).abs() < 1e-15) && y[8..].iter().all(|&v| v == 7.0), "{y:?}");
    }

    /// The fixed-length backend gives the planner's spectra and signals (to rounding), boxed
    /// as a `dyn FftBackend` too, and its `try_` forms refuse every wrong length without
    /// writing.
    #[test]
    fn thermite_fixed_fft_backend() {
        use thermite_dsp::conv::{FftBackendError, ThermiteFixedFft};

        fn check(mut fixed: Box<dyn FftBackend<f32>>) {
            let n = fixed.len();
            let bins = n / 2 + 1;
            let x: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % 17) as f32 - 8.0).collect();
            let mut planner = ThermiteFft::<f32>::new(n);
            let (mut want_re, mut want_im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
            planner.forward(&x, &mut want_re, &mut want_im);
            let (mut re, mut im) = (vec![0.0f32; bins], vec![0.0f32; bins]);

            let bad = Err(FftBackendError::Length);
            let mut y = vec![0.0f32; n];
            assert_eq!(fixed.try_forward(&x[..n - 1], &mut re, &mut im), bad, "n = {n}");
            assert_eq!(fixed.try_forward(&x, &mut re[..bins - 1], &mut im), bad, "n = {n}");
            assert_eq!(fixed.try_inverse(&re, &im[..bins - 1], &mut y), bad, "n = {n}");
            assert_eq!(fixed.try_inverse(&re, &im, &mut y[..n - 1]), bad, "n = {n}");
            assert!(re.iter().chain(&im).chain(&y).all(|&v| v == 0.0), "n = {n}: a refused call wrote");

            assert_eq!(fixed.try_forward(&x, &mut re, &mut im), Ok(()));
            let scale = want_re.iter().chain(&want_im).fold(1.0f32, |m, v| m.max(v.abs()));
            for b in 0..bins {
                let d = (re[b] - want_re[b]).abs().max((im[b] - want_im[b]).abs());
                assert!(d <= 1e-5 * scale, "n = {n} bin {b}: off by {d}");
            }
            let mut want_y = vec![0.0f32; n];
            planner.inverse(&want_re, &want_im, &mut want_y);
            fixed.inverse(&want_re, &want_im, &mut y);
            let scale = want_y.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            for i in 0..n {
                assert!((y[i] - want_y[i]).abs() <= 1e-5 * scale, "n = {n} sample {i}");
            }
        }
        check(Box::new(ThermiteFixedFft::<f32, 4>::new()));
        check(Box::new(ThermiteFixedFft::<f32, 32>::new()));
        check(Box::new(ThermiteFixedFft::<f32, 512>::new()));
        check(Box::new(ThermiteFixedFft::<f32, 8192>::new()));
    }
}
