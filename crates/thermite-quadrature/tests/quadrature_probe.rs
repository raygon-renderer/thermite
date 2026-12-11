//! Temporary probe: Auto across lanes on the random families under policy variants, counting
//! false convergence and non-convergence. Run with `--nocapture`.

#[path = "quadrature/common.rs"]
#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;
use thermite_quadrature::QuadraturePolicyParameters;

mod gonnet {
    use super::*;
    include!("quadrature/tables/gonnet.rs");
    pub const F64: &[Case] = CASES_F64;
    pub const F32: &[Case] = CASES_F32;
}
mod lyness {
    use super::*;
    include!("quadrature/tables/lyness.rs");
    pub const F64: &[Case] = CASES_F64;
    pub const F32: &[Case] = CASES_F32;
}
mod oscillatory {
    use super::*;
    include!("quadrature/tables/oscillatory.rs");
    pub const F64: &[Case] = CASES_F64;
}
mod peaks {
    use super::*;
    include!("quadrature/tables/peaks.rs");
    pub const F64: &[Case] = CASES_F64;
    pub const F32: &[Case] = CASES_F32;
}
mod genz {
    use super::*;
    include!("quadrature/tables/genz.rs");
    pub const F64: &[Case] = CASES_F64;
    pub const F32: &[Case] = CASES_F32;
}

#[inline(always)]
fn peak<V: Problem>(x: V, w: V, l: V) -> V {
    let d = x - l;
    w / d.mul_add(d, w)
}

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "gonnet_d0" => |x, _, _, p| x.cmp_lt(p[0]).select(V::ZERO, V::ONE),
        "gonnet_d1" => |x, _, _, p| (x - p[0]).max(V::ZERO),
        "gonnet_d2" => |x, _, _, p| {
            let t = (x - p[0]).max(V::ZERO);
            t * t
        },
        "gonnet_s" => |x, e, o, p| V::ONE / dist(x, e, o, p[0]).sqrt(),
        "waldvogel" => |x, _, _, _| x.exp().floor(),
        "gonnet_pow" => |x, e, o, p| dist(x, e, o, p[1]).powf(p[0]),
        "lk23_abs_pow" => |x, e, o, p| dist(x, e, o, p[1]).powf(p[0]),
        "lk24_jump_exp" => |x, _, _, p| x.cmp_gt(p[1]).select((p[0] * x).exp(), V::ZERO),
        "lk25_cusp" => |x, e, o, p| (-(p[0] * dist(x, e, o, p[1]))).exp(),
        "lk26_peak" => |x, _, _, p| peak(x, p[0], p[1]),
        "lk27_peaks" => {
            |x, _, _, p| peak(x, p[0], p[1]) + peak(x, p[0], p[2]) + peak(x, p[0], p[3]) + peak(x, p[0], p[4])
        }
        "lk28_chirp" => |x, _, _, p| {
            let d = x - p[1];
            k::<V>(2.0) * p[0] * d * (p[0] * d * d).cos()
        },
        "genz_oscillatory" => |x, _, _, p| p[1].mul_add(x, p[0]).cos(),
        "genz_product_peak" => |x, _, _, p| {
            let d = x - p[1];
            V::ONE / d.mul_add(d, p[0])
        },
        "genz_corner_peak" => |x, _, _, p| {
            let t = p[0].mul_add(x, V::ONE);
            V::ONE / (t * t)
        },
        "genz_gaussian" => |x, _, _, p| {
            let t = p[0] * (x - p[1]);
            (-(t * t)).exp()
        },
        "genz_continuous" => |x, e, o, p| (-(p[0] * dist(x, e, o, p[1]))).exp(),
        "genz_discontinuous" => |x, _, _, p| x.cmp_le(p[1]).select((p[0] * x).exp(), V::ZERO),
        "k13_sinc" => |x, _, _, p| (p[0] * x).sin() / (p[1] * x),
        "k17_sinc_sq" => |x, _, _, p| {
            let t = p[0] * x;
            let s = t.sin() / t;
            k::<V>(50.0) * s * s
        },
        "k22_osc" => |x, _, _, p| p[0] * x * (p[1] * x).sin() * (p[2] * x).cos(),
        "k18_phase" => |x, _, _, _| {
            let (two, three) = (k::<V>(2.0), k::<V>(3.0));
            let (s1, c1) = (x.sin(), x.cos());
            let (s2, c2) = ((two * x).sin(), (two * x).cos());
            let c3 = (three * x).cos();
            (c1 + three * s1 + two * c2 + three * s2 + three * c3).cos()
        },
        "chirp_33" => |x, _, _, _| k::<V>(33.0).mul_add(x, k::<V>(5.0) * (k::<V>(20.0) * x).cos()).sin(),
        "cos_200" => |x, _, _, _| (k::<V>(200.0) * x).cos(),
        "cos30" => |x, _, _, _| (k::<V>(30.0) * x).cos(),
        "sin_recip" => |x, _, _, _| (V::ONE / x).sin() / x,
        "exp_sin50" => |x, _, _, _| (-x).exp() * (k::<V>(50.0) * x).sin(),
        "log_sin" => |x, _, _, p| x.ln() * (p[0] * x).sin(),
        "cos_8sin" => |x, _, _, _| (k::<V>(8.0) * x.sin()).cos(),
        "multi_cos" => |x, _, _, p| {
            x.cos() + k::<V>(5.0) * (p[0] * x).cos() - k::<V>(2.0) * (k::<V>(2.0) * x).cos()
                + k::<V>(5.0) * (p[1] * x).cos()
                + k::<V>(7.0) * (k::<V>(9.0) * x).cos()
        },
        "k23_peak" => |x, _, _, _| {
            let t = k::<V>(230.0).mul_add(x, -k::<V>(30.0));
            V::ONE / t.mul_add(t, V::ONE)
        },
        "k21_sech" => |x, _, _, p| {
            let s = |z: V| V::ONE / z.cosh();
            s(k::<V>(20.0) * (x - p[0])) + s(k::<V>(400.0) * (x - p[1])) + s(k::<V>(8000.0) * (x - p[2]))
        },
        "k21_sech_pow" => |x, _, _, p| {
            let s = |z: V| V::ONE / z.cosh();
            let s1 = s(k::<V>(10.0) * (x - p[0]));
            let s2 = s(k::<V>(100.0) * (x - p[1]));
            let s3 = s(k::<V>(1000.0) * (x - p[2]));
            let (s2, s3) = (s2 * s2, s3 * s3 * s3);
            s1 * s1 + s2 * s2 + s3 * s3
        },
        "lorentz" => |x, _, _, p| {
            let d = x - p[2];
            p[0] / d.mul_add(d, p[1])
        },
        "k16_lorentz_end" => |x, _, _, p| p[0] / (k::<V>(2500.0) * x).mul_add(x, V::ONE),
        "k14_gauss_end" => |x, _, _, p| p[0] * (-(p[1] * x * x)).exp(),
        "k15_exp_end" => |x, _, _, _| k::<V>(25.0) * (k::<V>(-25.0) * x).exp(),
        _ => panic!("no integrand {name}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Unscaled;
impl QuadraturePolicy for Unscaled {
    const PARAMS: QuadraturePolicyParameters = QuadraturePolicyParameters {
        scaled_error: false,
        ..QuadraturePolicyParameters::DEFAULT
    };
}

/// Per family: (false convergences, not converged, runs).
fn tally<V: Problem, Q: QuadraturePolicy>(cases: &[Case]) -> Vec<(&'static str, usize, usize, usize)> {
    tally_in::<V, Q>(cases, 512)
}

fn tally_in<V: Problem, Q: QuadraturePolicy>(
    cases: &[Case],
    panels: usize,
) -> Vec<(&'static str, usize, usize, usize)> {
    let mut out: Vec<(&'static str, usize, usize, usize)> = Vec::new();
    let fails = run_in::<V, Q>(Rule::Auto, Shape::Lanes, cases, integrand::<V>, panels);
    for c in cases {
        if !out.iter().any(|r| r.0 == c.name) {
            out.push((c.name, 0, 0, 0));
        }
        out.iter_mut().find(|r| r.0 == c.name).unwrap().3 += 1;
    }
    for f in &fails {
        let name = f.split_whitespace().nth(4).unwrap_or("");
        if let Some(r) = out.iter_mut().find(|r| r.0 == name) {
            if f.contains(": converged, estimate below") {
                r.1 += 1;
            } else if f.contains(": not converged") {
                r.2 += 1;
            }
        }
    }
    out
}

fn report<V: Problem, Q: QuadraturePolicy>(label: &str, tables: &[&[Case]]) {
    for t in tables {
        for (name, fc, nc, n) in tally::<V, Q>(t) {
            println!("{label:28} {name:20} false {fc:4} unconv {nc:4} of {n}");
        }
    }
}

/// Scratch needs: totals over the families at shrinking scratch.
#[test]
fn scratch_needs() {
    for panels in [16usize, 32, 64, 128, 512] {
        let (mut fc, mut nc, mut n) = (0, 0, 0);
        for t in [gonnet::F64, lyness::F64, genz::F64] {
            for (_, a, b, c) in tally_in::<N64, DefaultQuadrature>(t, panels) {
                (fc, nc, n) = (fc + a, nc + b, n + c);
            }
        }
        println!("panels {panels:4}: false {fc:4} unconverged {nc:4} of {n}");
    }
    for panels in [16usize, 32, 64, 128, 256, 512] {
        for t in [oscillatory::F64, peaks::F64] {
            for (name, a, b, c) in tally_in::<N64, DefaultQuadrature>(t, panels) {
                if a + b > 0 {
                    println!("panels {panels:4}: {name:16} false {a} unconverged {b} of {c}");
                }
            }
        }
    }
}

#[test]
fn lorentz_scratch() {
    type V = N64;
    let (w, w2, c) = (9.5367431640625e-7, 9.094947017729282e-13, 0.7853981633974483);
    let f = move |x: V, _: V, _: V| V::splat(w) / (x - V::splat(c)).mul_add(x - V::splat(c), V::splat(w2));
    for n in [512usize, 4096] {
        let mut scratch = vec![Panel::<V>::default(); n];
        let r = QuadraturePlanner::new(0.0, 1.0)
            .breakpoint(c)
            .integrate_lanes_in_with_offset::<DefaultQuadrature, V, _, _>(&mut scratch[..], f);
        println!("scratch {n}: {:?} err {:e}", r, (r.value - 3.141586995409641).abs());
    }
}

#[test]
fn probe() {
    report::<N64, DefaultQuadrature>("f64 default", &[gonnet::F64, lyness::F64, genz::F64]);
    report::<N64, Unscaled>("f64 unscaled", &[gonnet::F64, lyness::F64, genz::F64]);
    report::<N32, DefaultQuadrature>("f32 default", &[gonnet::F32, lyness::F32, genz::F32]);
    report::<N32, Unscaled>("f32 unscaled", &[gonnet::F32, lyness::F32, genz::F32]);
}

/// The final panels of Auto across lanes on one case, by position.
fn dump<V: Problem, Q: QuadraturePolicy>(name: &str, p: [f64; 3], a: f64, b: f64, want: f64) {
    let g = integrand::<V>(name);
    let pv = [p[0], p[1], p[2], 0.0, 0.0, 0.0].map(k::<V>);
    let f = move |x: V, e: V, o: V| g(x, e, o, &pv);
    let mut scratch = vec![Panel::<V>::default(); 512];
    let r = <Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<Q, V, _, _>(
        &mut scratch[..],
        f,
        El::of(a),
        El::of(b),
    );
    let value: f64 = r.value.into();
    println!("{name} {p:?}: {r:?} true err {:e}", (value - want).abs());
    let mut ps: Vec<String> = scratch
        .iter()
        .map(|p| format!("{p:?}"))
        .filter(|s| !s.contains("a: 0.0, b: 0.0"))
        .collect();
    ps.sort_by(|x, y| {
        let key = |s: &str| {
            s[s.find("a: ").unwrap() + 3..]
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        key(x).total_cmp(&key(y))
    });
    for s in ps {
        println!("  {s}");
    }
}

/// One parsed panel: a, b, kind, level, depth, value, err, raw, last, gap.
fn parse_panel(s: &str) -> (f64, f64, String, u32, u32, f64, f64, f64, f64, f64) {
    let field = |k: &str| -> String {
        let i = s.find(&format!(" {k}: ")).unwrap() + k.len() + 3;
        s[i..].split([',', ' ']).next().unwrap().to_string()
    };
    let n = |k: &str| field(k).parse::<f64>().unwrap();
    (
        n("a"),
        n("b"),
        field("kind"),
        n("level") as u32,
        n("depth") as u32,
        n("value"),
        n("err"),
        n("raw"),
        n("last"),
        n("gap"),
    )
}

/// The reference integral of `name` over `[a, b]`, f64 default policy.
fn reference(name: &str, p: [f64; 6], a: f64, b: f64) -> f64 {
    let g = integrand::<N64>(name);
    let pv = p.map(k::<N64>);
    let f = move |x: N64, e: N64, o: N64| g(x, e, o, &pv);
    let mut scratch = vec![Panel::<N64>::default(); 4096];
    let r = <Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<DefaultQuadrature, N64, _, _>(
        &mut scratch[..],
        f,
        a,
        b,
    );
    r.value
}

/// For each false convergence of Auto across lanes, the panel whose error exceeds its
/// estimate the most, classified.
fn blame<V: Problem, Q: QuadraturePolicy>(label: &str, tables: &[&[Case]]) {
    let eps = <V::Element as El>::EPS;
    let mut hist: std::collections::BTreeMap<String, usize> = Default::default();
    let mut examples: std::collections::BTreeMap<String, String> = Default::default();
    let mut total = 0;
    for t in tables {
        for c in t.iter() {
            let g = integrand::<V>(c.name);
            let pv = c.p.map(k::<V>);
            let f = move |x: V, e: V, o: V| g(x, e, o, &pv);
            let mut scratch = vec![Panel::<V>::default(); 512];
            let r = <Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<Q, V, _, _>(
                &mut scratch[..],
                f,
                El::of(c.a),
                El::of(c.b),
            );
            let (value, error): (f64, f64) = (r.value.into(), r.error.into());
            let err = (value - c.value).abs();
            if !r.converged || err <= error || err <= 4.0 * eps * (c.l1 + c.noise) || !c.l1.is_finite() {
                continue;
            }
            total += 1;
            let mut worst = (f64::NEG_INFINITY, String::new());
            for s in scratch.iter().map(|p| format!("{p:?}")) {
                if s.contains("a: 0.0, b: 0.0") {
                    continue;
                }
                let (a, b, kind, level, depth, v, e, raw, last, gap) = parse_panel(&s);
                let truth = reference(c.name, c.p, a, b);
                let excess = (v - truth).abs() - e;
                if excess > worst.0 {
                    let end = if a == c.a || b == c.b { "end" } else { "interior" };
                    let ratio = if last.is_finite() && raw > 0.0 {
                        (last / raw).log2().floor() as i32
                    } else {
                        99
                    };
                    let speed = match ratio {
                        99 => "root",
                        r if r < 3 => "slow",
                        r if r < 20 => "algebraic",
                        _ => "fast",
                    };
                    let _ = (level, depth, gap);
                    let key = format!("{kind:8} {end:8} {speed}");
                    worst = (excess, key);
                }
            }
            *hist.entry(worst.1.clone()).or_default() += 1;
            examples
                .entry(worst.1)
                .or_insert_with(|| format!("{} p={:?} [{}, {}]", c.name, &c.p[..3], c.a, c.b));
        }
    }
    println!("{label}: {total} false convergences; culprit panel kind, level, place, depth, log2(last/raw), end gap");
    let mut rows: Vec<_> = hist.into_iter().collect();
    rows.sort_by(|x, y| y.1.cmp(&x.1));
    for (k, n) in rows {
        println!("  {n:4} {k}   e.g. {}", examples[&k]);
    }
}

/// Integrand calls of Auto across lanes over every case of `tables`.
fn calls<V: Problem, Q: QuadraturePolicy>(tables: &[&[Case]]) -> usize {
    let n = std::cell::Cell::new(0usize);
    for t in tables {
        for c in t.iter() {
            let g = integrand::<V>(c.name);
            let pv = c.p.map(k::<V>);
            let n = &n;
            let f = move |x: V, e: V, o: V| {
                n.set(n.get() + 1);
                g(x, e, o, &pv)
            };
            let mut scratch = vec![Panel::<V>::default(); 512];
            let _ = <Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<Q, V, _, _>(
                &mut scratch[..],
                f,
                El::of(c.a),
                El::of(c.b),
            );
        }
    }
    n.get()
}

#[test]
fn cost() {
    let t64: &[&[Case]] = &[gonnet::F64, lyness::F64, genz::F64, oscillatory::F64, peaks::F64];
    let t32: &[&[Case]] = &[gonnet::F32, lyness::F32, genz::F32];
    println!("calls f64 default {}", calls::<N64, DefaultQuadrature>(t64));
    println!("calls f64 fast {}", calls::<N64, FastQuadrature>(t64));
    println!("calls f32 default {}", calls::<N32, DefaultQuadrature>(t32));
    println!("calls f32 fast {}", calls::<N32, FastQuadrature>(t32));
}

#[test]
fn dump_lk23() {
    dump::<N32, DefaultQuadrature>(
        "lk23_abs_pow",
        [-0.04454511031508446, 0.27313318848609924, 0.0],
        0.0,
        1.0,
        1.0745228547086112,
    );
}

#[test]
fn dump_waldvogel() {
    dump::<N32, DefaultQuadrature>("waldvogel", [0.0; 3], 0.0, 3.181715488433838, 21.57644232429979);
}

#[test]
fn dump_cos30() {
    dump::<N64, DefaultQuadrature>("cos30", [0.0; 3], 0.0, 1.0, (30.0f64).sin() / 30.0);
}

#[test]
fn blame_fast() {
    blame::<N64, FastQuadrature>("f64 fast", &[gonnet::F64, lyness::F64, genz::F64]);
    blame::<N32, FastQuadrature>("f32 fast", &[gonnet::F32, lyness::F32, genz::F32]);
}

#[test]
fn panels() {
    dump::<N32, DefaultQuadrature>(
        "lorentz",
        [2.3283064365386963e-10, 5.421010862427522e-20, 0.7853981852531433],
        0.0,
        1.0,
        f64::NAN,
    );
}

/// Tanh-sinh and Patterson level by level on one smooth case.
#[test]
fn levels_sin_rational() {
    type V = N32;
    let f = |x: V, _: V, _: V| x.powf(V::splat(-0.9));
    macro_rules! at {
        ($rule:ty) => {{
            let r = <$rule as Quadrature>::integrate_with_offset::<DefaultQuadrature, V, _>(f, V::ZERO, V::ONE);
            println!(
                "{:28} value {:.6} err {:.3e} levels {} outcome {:?}",
                stringify!($rule),
                r.value.extract::<0>(),
                r.error.extract::<0>(),
                r.levels,
                r.outcome
            );
        }};
    }
    at!(TanhSinh<1, 1>);
    at!(TanhSinh<1, 2>);
    at!(TanhSinh<1, 3>);
    at!(TanhSinh<1, 4>);
    at!(TanhSinh<1, 5>);
    at!(TanhSinh<1, 6>);
    at!(TanhSinh<1, 7>);
    at!(TanhSinh);
    at!(Patterson<1, 1>);
    at!(Patterson<1, 2>);
    at!(Patterson<1, 3>);
    at!(Patterson<1, 4>);
    at!(Patterson<1, 5>);
    at!(Patterson<1, 6>);
    at!(Patterson);
    println!("true 9.9999976");
}

#[test]
fn calls_per_case() {
    for c in peaks::F32 {
        println!(
            "{} {:?} {}",
            c.name,
            &c.p[..3],
            calls::<N32, DefaultQuadrature>(&[core::slice::from_ref(c)])
        );
    }
}
