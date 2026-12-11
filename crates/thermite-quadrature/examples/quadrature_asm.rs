//! Codegen probe for the quadrature integrators at native AVX2 widths (`x86_v3`), for
//! `--emit=asm` + llvm-mca. Each `probe_*` fn instantiates one integrator with one integrand.
//! The integrator bodies are outlined `#[dispatch(V, outline)]` fns, so the closures inline
//! into the AVX2 copy. Run for rough timings: `cargo run --release --example quadrature_asm`.

use std::hint::black_box;
use std::time::Instant;

use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite_quadrature::{
    Auto, DefaultQuadrature as Q, ExpSinh, GaussKronrod, Integral, Panel, Patterson, Quadrature, QuadratureLanes,
    QuadratureLanesIn, QuadraturePlanner, SinhSinh, TanhSinh,
};

type D4 = thermite::simd::f64x4<X86V3>;
type M4 = <D4 as GenericVector>::Mask;

/// Cheapest integrand: exposes the bookkeeping around each call.
#[inline(always)]
fn poly(x: D4) -> D4 {
    x.mul_add(x, D4::ONE)
}

#[inline(always)]
fn expf(x: D4) -> D4 {
    x.exp()
}

/// Interior kink: drives many adaptive refinements with a near-free integrand.
#[inline(always)]
fn kink(x: D4) -> D4 {
    (x - D4::splat(1.0 / 3.0)).abs()
}

#[inline(never)]
pub fn probe_auto_lanes_in_kink(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <Auto>::integrate_lanes_in::<Q, D4, _, _>(s, kink, a, b)
}

#[inline(never)]
pub fn probe_gk_lanes_in_kink(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <GaussKronrod>::integrate_lanes_in::<Q, D4, _, _>(s, kink, a, b)
}

/// Pole at `0.01 i`: tanh-sinh needs the runtime levels (7+).
#[inline(always)]
fn pole(x: D4) -> D4 {
    D4::ONE / x.mul_add(x, D4::splat(1e-4))
}

/// Endpoint singularity: drives adaptive Auto into tanh-sinh panels.
#[inline(always)]
fn rsqrt(x: D4) -> D4 {
    D4::ONE / x.sqrt()
}

#[inline(never)]
pub fn probe_ts_lanes_pole(a: f64, b: f64) -> Integral<f64, bool> {
    <TanhSinh>::integrate_lanes::<Q, D4, _>(pole, a, b)
}

#[inline(never)]
pub fn probe_auto_lanes_in_rsqrt(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <Auto>::integrate_lanes_in::<Q, D4, _, _>(s, rsqrt, a, b)
}

#[inline(never)]
pub fn probe_ts_lanes_poly(a: f64, b: f64) -> Integral<f64, bool> {
    <TanhSinh>::integrate_lanes::<Q, D4, _>(poly, a, b)
}

#[inline(never)]
pub fn probe_ts_lanes_exp(a: f64, b: f64) -> Integral<f64, bool> {
    <TanhSinh>::integrate_lanes::<Q, D4, _>(expf, a, b)
}

#[inline(never)]
pub fn probe_ts_lane_poly(a: D4, b: D4) -> Integral<D4, M4> {
    <TanhSinh>::integrate::<Q, D4, _>(poly, a, b)
}

#[inline(never)]
pub fn probe_pt_lane_poly(a: D4, b: D4) -> Integral<D4, M4> {
    <Patterson>::integrate::<Q, D4, _>(poly, a, b)
}

#[inline(never)]
pub fn probe_pt_lanes_poly(a: f64, b: f64) -> Integral<f64, bool> {
    <Patterson>::integrate_lanes::<Q, D4, _>(poly, a, b)
}

#[inline(never)]
pub fn probe_gk_lane_poly(a: D4, b: D4) -> Integral<D4, M4> {
    <GaussKronrod<15, 3>>::integrate::<Q, D4, _>(poly, a, b)
}

#[inline(never)]
pub fn probe_gk_lanes_in_poly(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <GaussKronrod>::integrate_lanes_in::<Q, D4, _, _>(s, poly, a, b)
}

#[inline(never)]
pub fn probe_auto_lanes_in_poly(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <Auto>::integrate_lanes_in::<Q, D4, _, _>(s, poly, a, b)
}

#[inline(never)]
pub fn probe_auto_lanes_in_exp(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <Auto>::integrate_lanes_in::<Q, D4, _, _>(s, expf, a, b)
}

/// Decays like `e^{-x}` on `[0, inf)`.
#[inline(always)]
fn decay(x: D4) -> D4 {
    (-x).exp()
}

/// Algebraic decay on the line.
#[inline(always)]
fn cauchy(x: D4) -> D4 {
    D4::ONE / x.mul_add(x, D4::ONE)
}

#[inline(never)]
pub fn probe_es_lanes_exp(a: f64, b: f64) -> Integral<f64, bool> {
    <ExpSinh>::integrate_lanes::<Q, D4, _>(decay, a, b)
}

#[inline(never)]
pub fn probe_es_lane_exp(a: D4, b: D4) -> Integral<D4, M4> {
    <ExpSinh>::integrate::<Q, D4, _>(decay, a, b)
}

#[inline(never)]
pub fn probe_ss_lanes_cauchy(a: f64, b: f64) -> Integral<f64, bool> {
    <SinhSinh>::integrate_lanes::<Q, D4, _>(cauchy, a, b)
}

#[inline(never)]
pub fn probe_ss_lane_cauchy(a: D4, b: D4) -> Integral<D4, M4> {
    <SinhSinh>::integrate::<Q, D4, _>(cauchy, a, b)
}

#[inline(never)]
pub fn probe_auto_lane_poly(a: D4, b: D4) -> Integral<D4, M4> {
    <Auto>::integrate::<Q, D4, _>(poly, a, b)
}

/// Per-lane infinite-end routing (`segment`): ExpSinh in every lane.
#[inline(never)]
pub fn probe_auto_lane_decay_inf(a: D4, b: D4) -> Integral<D4, M4> {
    <Auto>::integrate::<Q, D4, _>(decay, a, b)
}

/// Lanes-form infinite end (`planned_lanes` peeling an ExpSinh segment).
#[inline(never)]
pub fn probe_auto_lanes_in_decay_inf(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <Auto>::integrate_lanes_in::<Q, D4, _, _>(s, decay, a, b)
}

#[inline(never)]
pub fn probe_plan_lanes_in_kink(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    QuadraturePlanner::new(a, b)
        .breakpoint(1.0 / 3.0)
        .integrate_lanes_in::<Q, D4, _, _>(s, kink)
}

#[inline(never)]
pub fn probe_plan_lane_kink(a: D4, b: D4) -> Integral<D4, M4> {
    QuadraturePlanner::new(a, b)
        .breakpoint(D4::splat(1.0 / 3.0))
        .integrate::<Q, _>(kink)
}

#[inline(never)]
pub fn probe_learn_lanes_in_kink(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    QuadraturePlanner::new(a, b).learn_lanes_in::<Q, D4, _, _>(s, kink).0
}

/// `|x - 1/3|^{-1/2}` from the exact offset where the segment end is the singular point.
#[inline(always)]
fn isqrt_off(x: D4, end: D4, o: D4) -> D4 {
    let c = D4::splat(1.0 / 3.0);
    D4::ONE / end.cmp_eq(c).select(o, x - c).abs().sqrt()
}

/// Unhinted interior singularity: drives `locate`.
#[inline(never)]
pub fn probe_auto_lanes_in_isqrt_off(s: &mut [Panel<D4>], a: f64, b: f64) -> Integral<f64, bool> {
    <Auto>::integrate_lanes_in_with_offset::<Q, D4, _, _>(s, isqrt_off, a, b)
}

fn time<R>(name: &str, reps: u32, mut f: impl FnMut() -> R) {
    for _ in 0..reps / 10 + 1 {
        black_box(f());
    }
    // Best of 7 batches: the machine is shared, so the minimum is the stable statistic.
    let mut ns = f64::INFINITY;
    for _ in 0..7 {
        let t = Instant::now();
        for _ in 0..reps / 4 + 1 {
            black_box(f());
        }
        ns = ns.min(t.elapsed().as_nanos() as f64 / (reps / 4 + 1) as f64);
    }
    println!("{name:28} {ns:10.1} ns/call");
}

fn main() {
    let (a, b) = (black_box(0.0f64), black_box(1.0f64));
    let (av, bv) = (D4::splat(a), D4::splat(b));
    let mut s = vec![Panel::<D4>::default(); 512];
    let n = 20_000;
    time("ts_lanes poly", n, || probe_ts_lanes_poly(a, b).value);
    time("ts_lanes exp", n, || probe_ts_lanes_exp(a, b).value);
    time("ts_lane poly", n, || probe_ts_lane_poly(av, bv).value);
    time("pt_lane poly", n, || probe_pt_lane_poly(av, bv).value);
    time("pt_lanes poly", n, || probe_pt_lanes_poly(a, b).value);
    time("gk_lane<15,3> poly", n, || probe_gk_lane_poly(av, bv).value);
    time("gk_lanes_in poly", n, || probe_gk_lanes_in_poly(&mut s, a, b).value);
    time("auto_lanes_in poly", n, || probe_auto_lanes_in_poly(&mut s, a, b).value);
    time("auto_lanes_in exp", n, || probe_auto_lanes_in_exp(&mut s, a, b).value);
    time("auto_lanes_in kink", n / 10, || {
        probe_auto_lanes_in_kink(&mut s, a, b).value
    });
    time("gk_lanes_in kink", n / 10, || {
        probe_gk_lanes_in_kink(&mut s, a, b).value
    });
    time("ts_lanes pole", n / 20, || probe_ts_lanes_pole(-1.0, b).value);
    time("auto_lanes_in rsqrt", n / 10, || {
        probe_auto_lanes_in_rsqrt(&mut s, a, b).value
    });
    let inf = f64::INFINITY;
    let infv = D4::splat(inf);
    time("es_lanes exp", n, || probe_es_lanes_exp(a, inf).value);
    time("es_lane exp", n, || probe_es_lane_exp(av, infv).value);
    time("ss_lanes cauchy", n, || probe_ss_lanes_cauchy(-inf, inf).value);
    time("ss_lane cauchy", n, || probe_ss_lane_cauchy(-infv, infv).value);
    time("auto_lane poly", n, || probe_auto_lane_poly(av, bv).value);
    time("auto_lane decay inf", n, || probe_auto_lane_decay_inf(av, infv).value);
    time("auto_lanes_in decay inf", n, || {
        probe_auto_lanes_in_decay_inf(&mut s, a, inf).value
    });
    time("plan_lanes_in kink", n, || probe_plan_lanes_in_kink(&mut s, a, b).value);
    time("plan_lane kink", n, || probe_plan_lane_kink(av, bv).value);
    time("learn_lanes_in kink", n / 10, || {
        probe_learn_lanes_in_kink(&mut s, a, b).value
    });
    time("auto_lanes_in isqrt off", n / 10, || {
        probe_auto_lanes_in_isqrt_off(&mut s, a, b).value
    });
    let r = probe_ts_lanes_pole(-1.0, 1.0);
    let exact = 200.0 * 100f64.atan();
    println!(
        "ts_lanes pole levels {} rel err {:e} converged {}",
        r.levels,
        (r.value - exact) / exact,
        r.converged
    );
    let r = probe_auto_lanes_in_rsqrt(&mut s, a, b);
    println!(
        "auto_lanes_in rsqrt err {:e} levels {} converged {}",
        r.value - 2.0,
        r.levels,
        r.converged
    );
    for (name, rule) in [("auto_lanes_in kink", 1), ("gk_lanes_in kink", 0)] {
        let mut c = 0u32;
        let f = |x: D4| {
            c += 1;
            kink(x)
        };
        let r = if rule == 0 {
            <GaussKronrod>::integrate_lanes_in::<Q, D4, _, _>(&mut s[..], f, a, b)
        } else {
            <Auto>::integrate_lanes_in::<Q, D4, _, _>(&mut s[..], f, a, b)
        };
        println!("{name} calls {c} levels {} converged {}", r.levels, r.converged);
    }
    // Call counts, for normalizing the timings to per-call overhead.
    let mut c = 0u32;
    let r = <TanhSinh>::integrate_lanes::<Q, D4, _>(
        |x: D4| {
            c += 1;
            poly(x)
        },
        a,
        b,
    );
    println!("ts_lanes poly calls {c} levels {}", r.levels);
    let mut c = 0u32;
    let r = <TanhSinh>::integrate::<Q, D4, _>(
        |x: D4| {
            c += 1;
            poly(x)
        },
        av,
        bv,
    );
    println!("ts_lane poly calls {c} levels {}", r.levels);
    let mut c = 0u32;
    let r = <Patterson>::integrate::<Q, D4, _>(
        |x: D4| {
            c += 1;
            poly(x)
        },
        av,
        bv,
    );
    println!("pt_lane poly calls {c} levels {}", r.levels);
    let mut c = 0u32;
    let r = <Patterson>::integrate_lanes::<Q, D4, _>(
        |x: D4| {
            c += 1;
            poly(x)
        },
        a,
        b,
    );
    println!("pt_lanes poly calls {c} levels {}", r.levels);
    let mut c = 0u32;
    let r = <GaussKronrod<15, 3>>::integrate::<Q, D4, _>(
        |x: D4| {
            c += 1;
            poly(x)
        },
        av,
        bv,
    );
    println!("gk_lane poly calls {c} levels {}", r.levels);
    for (name, rule) in [("gk_lanes_in", 0), ("auto_lanes_in", 1)] {
        let mut c = 0u32;
        let f = |x: D4| {
            c += 1;
            poly(x)
        };
        let r = if rule == 0 {
            <GaussKronrod>::integrate_lanes_in::<Q, D4, _, _>(&mut s[..], f, a, b)
        } else {
            <Auto>::integrate_lanes_in::<Q, D4, _, _>(&mut s[..], f, a, b)
        };
        println!("{name} poly calls {c} levels {}", r.levels);
    }
    let mut c = 0u32;
    let r = <Auto>::integrate_lanes_in::<Q, D4, _, _>(
        &mut s[..],
        |x: D4| {
            c += 1;
            expf(x)
        },
        a,
        b,
    );
    println!("auto_lanes_in exp calls {c} levels {}", r.levels);
    let mut c = 0u32;
    let r = <TanhSinh>::integrate_lanes::<Q, D4, _>(
        |x: D4| {
            c += 1;
            expf(x)
        },
        a,
        b,
    );
    println!("ts_lanes exp calls {c} levels {}", r.levels);
}
