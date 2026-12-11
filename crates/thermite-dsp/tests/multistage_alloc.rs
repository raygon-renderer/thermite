//! Multi-stage resampler: the halfband stage designs, symmetric-tap
//! folding in the cost model, and allocation-free processing (own binary: it installs a
//! counting global allocator).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use thermite::prelude::*;
use thermite_dsp::resample::{MultiStageResampler, Quality, ResamplePlan, StageKind};

type S = Vector<f64>;
type V4 = thermite::backend::scalar::f64x4;

/// Counts allocations made on threads that opted in (the test harness's own threads
/// are not counted).
struct Counting;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(|c| c.get()).unwrap_or(false) {
            let _ = COUNT.try_with(|n| n.set(n.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new: usize) -> *mut u8 {
        if COUNTING.try_with(|c| c.get()).unwrap_or(false) {
            let _ = COUNT.try_with(|n| n.set(n.get() + 1));
        }
        unsafe { System.realloc(ptr, layout, new) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations made by `f` on this thread.
fn allocations(f: impl FnOnce()) -> usize {
    COUNT.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    f();
    COUNTING.with(|c| c.set(false));
    COUNT.with(|n| n.get())
}

#[test]
fn reserved_resampler_never_allocates_in_process() {
    // Oracle: the allocator itself. After `with_max_block(256)`, blocks of 1..=256
    // inputs (in uneven sizes) through cascades with 1, 2 and 3 stages, a halfband
    // decimator and an arbitrary stage allocate nothing.
    let x: Vec<V4> = (0..4000).map(|i| V4::splat((0.01 * i as f64).sin())).collect();
    let plans = [
        ResamplePlan::<f64>::new(1, 8, Quality::Fast.spec(), 4),
        ResamplePlan::<f64>::new(8, 1, Quality::Fast.spec(), 4),
        ResamplePlan::<f64>::new(147, 320, Quality::Medium.spec(), 3),
        ResamplePlan::<f64>::new(3, 2, Quality::Fast.spec(), 1),
    ];
    let mut cascades: Vec<MultiStageResampler<V4>> = plans.iter().map(|p| MultiStageResampler::<V4>::from_plan(p).with_max_block(256)).collect();
    let arb = thermite_dsp::resample::ArbitraryPlan::new(0.7071067811865476, Quality::Medium.spec(), 3, 3);
    cascades.push(MultiStageResampler::<V4>::from_arbitrary_plan(&arb).with_max_block(256));
    for r in &mut cascades {
        let mut y = vec![V4::ZERO; r.max_outputs(256)];
        let n = allocations(|| {
            let mut at = 0;
            for size in [1usize, 256, 7, 129, 64, 3, 256, 200].iter().cycle().take(40) {
                let size = (*size).min(x.len() - at);
                let k = r.process(&x[at..at + size], &mut y);
                assert!(k <= y.len());
                at += size;
            }
        });
        assert_eq!(n, 0, "process allocated");
    }
    // Control: without the reservation the first block allocates.
    let mut r = MultiStageResampler::<V4>::from_plan(&plans[0]);
    let mut y = vec![V4::ZERO; r.max_outputs(256)];
    assert!(allocations(|| {
        r.process(&x[..256], &mut y);
    }) > 0);
}

#[test]
fn planned_cost_counts_folded_multiplies() {
    // Oracle: count the multiplies by brute force from the tap indices. Branch p of a
    // polyphase u/d stage holds taps p, p + u, and so on. A branch is folded when it equals its
    // own mirror (tap i <-> N - 1 - i maps the branch onto itself), costing ceil(len / 2).
    // The cost is the average over the u branches. Halfbands: m + 1 per output by two.
    for (l, m, q) in [(1, 3, Quality::Fast), (3, 2, Quality::Fast), (5, 7, Quality::Medium), (4, 1, Quality::High), (2, 5, Quality::High)] {
        let plan = ResamplePlan::<f64>::new(l, m, q.spec(), 1);
        let st = &plan.stages[0];
        let n = st.taps;
        let mut total = 0usize;
        for p in 0..st.up {
            let idx: Vec<usize> = (p..n).step_by(st.up).collect();
            let mirrored = idx.iter().all(|&i| (n - 1 - i) % st.up == p);
            total += if mirrored { idx.len().div_ceil(2) } else { idx.len() };
        }
        // Single stage: outputs per final output 1.
        let want = total as f64 / st.up as f64;
        println!("{l}/{m}: N = {n}, {total} multiplies per {} outputs, planned {:.4}", st.up, plan.cost);
        assert!((plan.cost - want).abs() <= 1e-12 * want, "{l}/{m}");
    }
}

/// The amplitude `sum h_n cos(2 pi f (n - c) / r)` in f64, a direct sum.
fn amp(h: &[f64], f: f64, r: f64) -> f64 {
    let c = (h.len() - 1) as f64 / 2.0;
    h.iter().enumerate().map(|(n, &t)| t * (2.0 * core::f64::consts::PI * f * (n as f64 - c) / r).cos()).sum()
}

#[test]
fn halfbands_meet_their_share() {
    // Every halfband stage the planner picks must meet its deviation, by Remez or (where
    // Remez stalls, see the printout) the Kaiser fallback. Oracle: an independent
    // dense f64 evaluation (spacing at most r / (40 N), the extrema being about r / N
    // apart) of the designed taps, within the stage's share: a grid point can miss a
    // ripple peak by at most (pi / 20)^2 / 2 = 1.2 % of its height, and we allow 2 %.
    let cases: [(usize, usize, Quality); 7] = [
        (1, 8, Quality::Fast),
        (8, 1, Quality::Medium),
        (1, 12, Quality::High),
        (1, 64, Quality::Medium),
        (147, 320, Quality::High),
        (147, 320, Quality::VeryHigh),
        (16, 3, Quality::High),
    ];
    let mut seen = 0;
    for (l, m, q) in cases {
        let plan = ResamplePlan::<f64>::new(l, m, q.spec(), 4);
        let filters = plan.design::<S>();
        for (st, f) in plan.stages.iter().zip(&filters) {
            if st.kind != StageKind::Halfband {
                continue;
            }
            seen += 1;
            let n = f.taps.len();
            let r = st.filter_rate;
            let points = 20 * n;
            let mut worst = 0.0f64;
            for i in 0..=points {
                let fp = st.passband * i as f64 / points as f64;
                worst = worst.max((amp(&f.taps, fp, r) - 1.0).abs());
                let fs = st.stopband + (0.5 * r - st.stopband) * i as f64 / points as f64;
                worst = worst.max(amp(&f.taps, fs, r).abs());
            }
            println!("{l}/{m} {q:?}: halfband {n} taps, dense {worst:.3e}, design {:.3e}, target {:.3e}", f.deviation, st.deviation);
            assert!(worst <= st.deviation * 1.02, "{l}/{m} {q:?} f64");
        }
        if q == Quality::VeryHigh {
            continue;
        }
        // f32: the same plan in f32 designs its halfbands by Remez too.
        let plan32 = ResamplePlan::<f32>::new(l, m, q.spec(), 4);
        let filters32 = plan32.design::<Vector<f32>>();
        for (st, f) in plan32.stages.iter().zip(&filters32) {
            if st.kind != StageKind::Halfband {
                continue;
            }
            seen += 1;
            let h: Vec<f64> = f.taps.iter().map(|&t| t as f64).collect();
            let n = h.len();
            let r = st.filter_rate as f64;
            let points = 20 * n;
            let mut worst = 0.0f64;
            for i in 0..=points {
                let fp = st.passband as f64 * i as f64 / points as f64;
                worst = worst.max((amp(&h, fp, r) - 1.0).abs());
                let fs = st.stopband as f64 + (0.5 * r - st.stopband as f64) * i as f64 / points as f64;
                worst = worst.max(amp(&h, fs, r).abs());
            }
            println!("{l}/{m} {q:?} f32: halfband {n} taps, dense {worst:.3e}, target {:.3e}", st.deviation);
            assert!(worst <= st.deviation as f64 * 1.02, "{l}/{m} {q:?} f32");
        }
    }
    assert!(seen >= 8, "too few halfbands exercised: {seen}");
    // The measured reason for keeping the fallback: Remez alone in f32 on the 1/12 High
    // first stage (passband 1/24, rate 1, needs 9.99e-7).
    for taps in [19usize, 23, 27, 31, 35, 39, 43, 47] {
        match thermite_dsp::fir::halfband::<thermite::Vector<f32>>(taps, 1.0 / 24.0, 1.0) {
            Ok(d) | Err(thermite_dsp::fir::RemezError::NotConverged(d)) => {
                let h: Vec<f64> = d.taps.iter().map(|&t| t as f64).collect();
                let points = 20 * taps;
                let mut worst = 0.0f64;
                for i in 0..=points {
                    let f = i as f64 / points as f64;
                    worst = worst.max((amp(&h, f / 24.0, 1.0) - 1.0).abs());
                    worst = worst.max(amp(&h, 0.5 - f / 24.0, 1.0).abs());
                }
                println!("f32 Remez halfband {taps} taps: dense deviation {worst:.3e}");
            }
            Err(e) => println!("f32 Remez halfband {taps} taps: {e:?}"),
        }
    }
}

#[test]
fn cost_table() {
    // Planning only, printed for reference. Stricter presets cannot cost less.
    for (l, m, name) in [(160, 147, "44.1k -> 48k"), (147, 160, "48k -> 44.1k"), (1, 2, "96k -> 48k"), (2, 1, "48k -> 96k"), (147, 320, "96k -> 44.1k"), (320, 147, "44.1k -> 96k"), (1, 4, "192k -> 48k")] {
        let mut last = 0.0;
        for q in [Quality::Fast, Quality::Medium, Quality::High, Quality::VeryHigh] {
            let plan = ResamplePlan::<f64>::new(l, m, q.spec(), 4);
            let chain: Vec<_> = plan.stages.iter().map(|s| (s.up, s.down, s.kind, s.taps)).collect();
            println!("{name} {q:?}: {:.1} multiplies/output, {chain:?}", plan.cost);
            assert!(plan.cost >= last);
            last = plan.cost;
        }
    }
}
