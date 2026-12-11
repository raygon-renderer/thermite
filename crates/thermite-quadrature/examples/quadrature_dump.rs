//! Dumps every quadrature rule's results as CSV
//! (`name,form,type,lane,value,error,l1,levels,converged,calls`) for
//! `scripts/quadrature_check.py`. `calls` counts integrand calls (vectors of points).

use thermite::prelude::*;
use thermite_quadrature::{
    Auto, DefaultQuadrature as Q, ExpSinh, GaussKronrod, Panel, Patterson, Quadrature, QuadratureLanes,
    QuadratureLanesIn, QuadraturePlanner, SinhSinh, TanhSinh,
};

/// The native backend, named at compile time (`dispatch_dyn!` would build the battery once per
/// backend). The x86 arm assumes an AVX2 machine.
#[cfg(target_arch = "x86_64")]
type Native = thermite::backend::x86_v3::X86V3;
#[cfg(target_arch = "aarch64")]
type Native = thermite::backend::neon::Neon;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
type Native = thermite::backend::scalar::Scalar;

/// Lane `i` from `vals[i % 4]`, at any lane count.
macro_rules! spread {
    ($E:ty, $vals:expr) => {{
        let vals: [$E; 4] = $vals;
        let v: Vec<$E> = (0..V::LANES).map(|i| vals[i % 4]).collect();
        V::from_slice(&v)
    }};
}

/// The one-integral form: plain, or adaptive with scratch on the stack (fine here: the
/// integrators are outlined per vector type, so the array never enters their code).
macro_rules! lanes {
    ($Rule:ty, plain, $f:expr, $a:expr, $b:expr) => {
        <$Rule as QuadratureLanes>::integrate_lanes::<Q, V, _>($f, $a, $b)
    };
    ($Rule:ty, scratch, $f:expr, $a:expr, $b:expr) => {{
        let mut scratch = [Panel::<V>::default(); 512];
        <$Rule as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(&mut scratch, $f, $a, $b)
    }};
}

macro_rules! run {
    ($Rule:ty, $lanes:ident, $form:expr, $tag:expr, $name:expr, $f:expr, $a:expr, $b:expr) => {{
        let mut calls = 0u32;
        let f = $f;
        let r = <$Rule as Quadrature>::integrate::<Q, V, _>(
            |x| {
                calls += 1;
                f(x)
            },
            V::splat($a),
            V::splat($b),
        );
        println!(
            "{},{}_per_lane,{},0,{:e},{:e},{:e},{},{},{calls}",
            $name,
            $form,
            $tag,
            r.value.extract::<0>(),
            r.error.extract::<0>(),
            r.l1.extract::<0>(),
            r.levels,
            r.converged.any()
        );
        let mut calls = 0u32;
        let counted = |x| {
            calls += 1;
            f(x)
        };
        let r = lanes!($Rule, $lanes, counted, $a, $b);
        println!(
            "{},{}_lanes,{},0,{:e},{:e},{:e},{},{},{calls}",
            $name, $form, $tag, r.value, r.error, r.l1, r.levels, r.converged
        );
    }};
}

/// Both forms through a [`QuadraturePlanner`] built by `$hint` (with `$at` promoting a point).
macro_rules! planned {
    ($E:ty, $tag:expr, $name:expr, $form:expr, $f:expr, $a:expr, $b:expr, |$p:ident, $at:ident| $hint:expr) => {{
        let g = $f;
        planned!(@offset $E, $tag, $name, $form, move |x: V, _: V, _: V| g(x), $a, $b, |$p, $at| $hint)
    }};
    (@offset $E:ty, $tag:expr, $name:expr, $form:expr, $f:expr, $a:expr, $b:expr, |$p:ident, $at:ident| $hint:expr) => {{
        let f = $f;
        let mut calls = 0u32;
        let plan = {
            let $p = QuadraturePlanner::new(V::splat($a as $E), V::splat($b as $E));
            let $at = |x: $E| V::splat(x);
            $hint
        };
        let r = plan.integrate_with_offset::<Q, _>(|x, e, o| {
            calls += 1;
            f(x, e, o)
        });
        println!(
            "{},{}_per_lane,{},0,{:e},{:e},{:e},{},{},{calls}",
            $name,
            $form,
            $tag,
            r.value.extract::<0>(),
            r.error.extract::<0>(),
            r.l1.extract::<0>(),
            r.levels,
            r.converged.any()
        );
        let mut calls = 0u32;
        let plan = {
            let $p = QuadraturePlanner::new($a as $E, $b as $E);
            let $at = |x: $E| x;
            $hint
        };
        let mut scratch = [Panel::<V>::default(); 512];
        let r = plan.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch, |x, e, o| {
            calls += 1;
            f(x, e, o)
        });
        println!(
            "{},{}_lanes,{},0,{:e},{:e},{:e},{},{},{calls}",
            $name, $form, $tag, r.value, r.error, r.l1, r.levels, r.converged
        );
    }};
}

macro_rules! battery {
    ($V:ty, $E:ty, $tag:expr) => {{
        type V = $V;
        let c = |x: f64| V::splat(x as $E);
        let cases: Vec<(&str, f64, f64, fn(V) -> V)> = vec![
            ("exp", 0.0, 1.0, |x| x.exp()),
            ("cos", 0.0, core::f64::consts::FRAC_PI_2, |x| x.cos()),
            ("runge", -1.0, 1.0, |x| {
                V::ONE / (V::splat(25.0 as $E) * x).mul_add(x, V::ONE)
            }),
            ("sqrt", 0.0, 1.0, |x| x.sqrt()),
            ("rsqrt", 0.0, 1.0, |x| V::ONE / x.sqrt()),
            ("log", 0.0, 1.0, |x| x.ln()),
            ("beta_like", 0.0, 1.0, |x| {
                (V::ONE - x).powi(5) * x.powf(V::splat(-1.0 as $E / 3.0))
            }),
            ("pow_m09", 0.0, 1.0, |x| x.powf(V::splat(-0.9 as $E))),
            ("exp_m1_over_x", 0.0, 1.0, |x| (-(V::ONE / x)).exp()),
            ("cos30", 0.0, 1.0, |x| (x * V::splat(30.0 as $E)).cos()),
            ("sin_period", 0.0, 2.0 * core::f64::consts::PI, |x| x.sin()),
            ("kink", 0.0, 1.0, |x| (x - V::splat(1.0 as $E / 3.0)).abs()),
        ];
        for (name, a, b, f) in cases {
            let (a, b) = (a as $E, b as $E);
            run!(TanhSinh, plain, "ts", $tag, name, f, a, b);
            run!(Patterson, plain, "pt", $tag, name, f, a, b);
            run!(GaussKronrod, scratch, "gk", $tag, name, f, a, b);
            run!(Auto, scratch, "auto", $tag, name, f, a, b);
        }
        // Planner hints. `$at` promotes a point into the planner's type: a vector per lane, an
        // element across lanes.
        let third = 1.0 as $E / 3.0;
        let kink = |x: V| (x - V::splat(third)).abs();
        let isqrt_mid = |x: V| V::ONE / (x - V::splat(third)).abs().sqrt();
        planned!($E, $tag, "kink", "plan_bp", kink, 0.0, 1.0, |p, at| p.breakpoint(at(third)));
        planned!($E, $tag, "isqrt_mid", "auto", isqrt_mid, 0.0, 1.0, |p, at| { let _ = at; p });
        planned!($E, $tag, "isqrt_mid", "plan_sing", isqrt_mid, 0.0, 1.0, |p, at| p.singular_point(at(third)));
        planned!($E, $tag, "isqrt_mid", "plan_bp", isqrt_mid, 0.0, 1.0, |p, at| p.breakpoint(at(third)));
        // The same from the exact offset where the nearer segment end is the singular point
        // (there `x - c` is the offset, rounded). Elsewhere `x - c` is exact enough.
        let isqrt_off = |x: V, end: V, o: V| {
            let c = V::splat(third);
            V::ONE / end.cmp_eq(c).select(o, x - c).abs().sqrt()
        };
        planned!(@offset $E, $tag, "isqrt_mid", "plan_sing_off", isqrt_off, 0.0, 1.0, |p, at| p.singular_point(at(third)));
        planned!(@offset $E, $tag, "isqrt_mid", "auto_off", isqrt_off, 0.0, 1.0, |p, at| { let _ = at; p });
        let pow09 = |x: V| x.powf(V::splat(-0.9 as $E));
        planned!($E, $tag, "pow_m09", "plan_sing", pow09, 0.0, 1.0, |p, at| { let _ = at; p.singular_start() });
        let log = |x: V| x.ln();
        planned!($E, $tag, "log", "plan_sing", log, 0.0, 1.0, |p, at| { let _ = at; p.singular_start() });
        // A different breakpoint in every lane.
        let cs = spread!($E, [0.2 as $E, 0.4 as $E, 0.6 as $E, 0.8 as $E]);
        let mut calls = 0u32;
        let r = QuadraturePlanner::new(c(0.0), c(1.0)).breakpoint(cs).integrate::<Q, _>(|x| {
            calls += 1;
            (x - cs).abs()
        });
        let (v, e, l) = (r.value.into_array(), r.error.into_array(), r.l1.into_array());
        for lane in 0..V::LANES {
            println!(
                "kink_lanes,plan_per_lane,{},{lane},{:e},{:e},{:e},{},{},{calls}",
                $tag,
                v[lane],
                e[lane],
                l[lane],
                r.levels,
                r.converged.all()
            );
        }
        // Per-lane parameters: Gamma(s) = int_0^60 x^{s-1} e^{-x}, s = 0.5, 1.5, 2.5, 3.5.
        let s = spread!($E, [0.5 as $E, 1.5 as $E, 2.5 as $E, 3.5 as $E]);
        let r = <Auto>::integrate::<Q, V, _>(|x| (s - V::ONE).mul_add(x.ln(), -x).exp(), c(0.0), c(60.0));
        let (v, e, l) = (r.value.into_array(), r.error.into_array(), r.l1.into_array());
        for lane in 0..V::LANES {
            println!(
                "gamma,auto_per_lane,{},{lane},{:e},{:e},{:e},{},{},0",
                $tag,
                v[lane],
                e[lane],
                l[lane],
                r.levels,
                r.converged.all()
            );
        }

        // ---- Infinite intervals: ExpSinh on [0, inf) (and one reflected), SinhSinh on the line.
        let inf = f64::INFINITY as $E;
        let half_line: Vec<(&str, $E, $E, fn(V) -> V)> = vec![
            ("inf_exp", 0.0, inf, |x| (-x).exp()),
            ("inf_x2exp", 0.0, inf, |x| x * x * (-x).exp()),
            ("inf_cauchy", 0.0, inf, |x| V::ONE / x.mul_add(x, V::ONE)),
            ("inf_rsqrt_exp", 0.0, inf, |x| (-x).exp() / x.sqrt()),
            ("inf_slow", 0.0, inf, |x| {
                let y = V::ONE + x;
                V::ONE / (y * y)
            }),
            ("inf_exp_left", -inf, 0.0, |x| x.exp()),
        ];
        for (name, a, b, f) in half_line {
            run!(ExpSinh, plain, "es", $tag, name, f, a, b);
        }
        // x^{-1/2} e^{-x} with the singular factor from the exact offset.
        let rsqrt_exp_off = |x: V, _: V, o: V| (-x).exp() / o.sqrt();
        let mut calls = 0u32;
        let r = <ExpSinh>::integrate_with_offset::<Q, V, _>(
            |x, e, o| {
                calls += 1;
                rsqrt_exp_off(x, e, o)
            },
            c(0.0),
            V::splat(inf),
        );
        println!(
            "inf_rsqrt_exp,es_off_per_lane,{},0,{:e},{:e},{:e},{},{},{calls}",
            $tag,
            r.value.extract::<0>(),
            r.error.extract::<0>(),
            r.l1.extract::<0>(),
            r.levels,
            r.converged.any()
        );
        let mut calls = 0u32;
        let r = <ExpSinh>::integrate_lanes_with_offset::<Q, V, _>(
            |x, e, o| {
                calls += 1;
                rsqrt_exp_off(x, e, o)
            },
            0.0,
            inf,
        );
        println!(
            "inf_rsqrt_exp,es_off_lanes,{},0,{:e},{:e},{:e},{},{},{calls}",
            $tag, r.value, r.error, r.l1, r.levels, r.converged
        );
        let line: Vec<(&str, fn(V) -> V)> = vec![
            ("line_gauss", |x| (-(x * x)).exp()),
            ("line_cauchy", |x| V::ONE / x.mul_add(x, V::ONE)),
            ("line_sech", |x| V::ONE / x.cosh()),
        ];
        for (name, f) in line {
            run!(SinhSinh, plain, "ss", $tag, name, f, -inf, inf);
        }
    }};
}

/// Auto across 16 lanes, where a bisection's two halves share one vector.
fn wide() {
    type V = thermite::simd::f64x16<Native>;
    type Case = (&'static str, f64, f64, fn(V) -> V);
    let cases: [Case; 4] = [
        ("exp", 0.0, 1.0, |x| x.exp()),
        ("runge", -1.0, 1.0, |x| V::ONE / (V::splat(25.0) * x).mul_add(x, V::ONE)),
        ("sqrt", 0.0, 1.0, |x| x.sqrt()),
        ("kink", 0.0, 1.0, |x| (x - V::splat(1.0 / 3.0)).abs()),
    ];
    for (name, a, b, f) in cases {
        let mut calls = 0u32;
        let mut scratch = [Panel::<V>::default(); 512];
        let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(
            &mut scratch,
            |x| {
                calls += 1;
                f(x)
            },
            a,
            b,
        );
        println!(
            "{name},auto16_lanes,f64,0,{:e},{:e},{:e},{},{},{calls}",
            r.value, r.error, r.l1, r.levels, r.converged
        );
    }
}

fn main() {
    println!("name,form,type,lane,value,error,l1,levels,converged,calls");
    // Portable (one lane), then the native width.
    battery!(Vector<f64>, f64, "f64");
    battery!(Vector<f32>, f32, "f32");
    battery!(thermite::simd::f64xN<Native>, f64, "f64N");
    battery!(thermite::simd::f32xN<Native>, f32, "f32N");
    wide();
}
