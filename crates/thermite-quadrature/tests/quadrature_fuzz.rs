//! Adversarial real-world integrands for the automatic integrators: Auto across lanes, Auto
//! per lane, the planner and its learning. Each table row prints the result against an mpmath
//! reference and flags contract breaks. The
//! `repro_*` tests assert the contract on the failures found (red while they stand).
//! Run with `--no-capture`.
#![allow(dead_code)]

#[path = "quadrature/common.rs"]
#[macro_use]
#[allow(unused_macros)]
mod common;
use common::*;
use thermite::prelude::*;

std::thread_local! {
    static CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    /// When set, `bind` records lane 0 of every evaluation point (round 2 tracing).
    static TRACE: core::cell::RefCell<Option<Vec<f64>>> = const { core::cell::RefCell::new(None) };
}

#[inline(always)]
fn gauss_pdf<V: Problem>(x: V, mu: V, s: V) -> V {
    let t = (x - mu) / s;
    (-(V::HALF * t * t)).exp() / (s * k::<V>(2.506628274631000502))
}

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        // Heaviside times a smooth payoff (digital option, unit step response).
        "step_exp" => |x, _, _, p| x.cmp_ge(p[0]).select(x.exp(), V::ZERO),
        "step_gt" => |x, _, _, p| x.cmp_gt(p[0]).select(V::ONE, V::ZERO),
        // Digital call: 1{S >= K} times the lognormal density of S.
        "digital_call" => |x, _, _, p| {
            let z = (x.ln() - p[1]) / p[2];
            let pdf = (-(V::HALF * z * z)).exp() / (x * p[2] * k::<V>(2.506628274631000502));
            x.cmp_ge(p[0]).select(pdf, V::ZERO)
        },
        // The logistic CDF written the textbook way: inf/inf past the exp overflow.
        "logistic_naive" => |x, _, _, _| {
            let e = x.exp();
            e / (V::ONE + e)
        },
        "logistic_stable" => |x, _, _, _| V::ONE / (V::ONE + (-x).exp()),
        // FEM hat basis function centred at p0, half-width p1.
        "hat" => |x, _, _, p| (V::ONE - (x - p[0]).abs() / p[1]).max(V::ZERO),
        // Top-hat window on [p0, p1].
        "box" => |x, _, _, p| (x.cmp_ge(p[0]) & x.cmp_le(p[1])).select(V::ONE, V::ZERO),
        "gauss" => |x, _, _, p| gauss_pdf(x, p[0], p[1]),
        "exp" => |x, _, _, _| x.exp(),
        "big_const" => |_, _, _, p| p[0],
        "rsqrt" => |x, e, o, p| V::ONE / dist(x, e, o, p[0]).sqrt(),
        "damped_cos" => |x, _, _, p| (-(p[0] * x)).exp() * x.cos(),
        "sinc" => |x, _, _, _| x.sin() / x,
        "abs_sin" => |x, _, _, _| x.sin().abs(),
        "sawtooth" => |x, _, _, _| x - x.floor(),
        // sinc with the classic wrong value at 0.
        "sinc_bad0" => |x, _, _, _| x.cmp_eq(V::ZERO).select(V::ZERO, x.sin() / x),
        "sinc_at" => |x, _, _, p| {
            let d = x - p[0];
            d.sin() / d
        },
        "planck" => |x, _, _, p| x * x * x / (x / p[0]).exp_m1(),
        // Gamma density, shape p0, scale p1, p2 = ln Gamma(p0) + p0 ln p1.
        "gamma_pdf" => |x, _, _, p| ((p[0] - V::ONE) * x.ln() - x / p[1] - p[2]).exp(),
        "xlnx" => |x, _, _, _| x * x.ln(),
        "exp_inv" => |x, _, _, _| (-(V::ONE / x)).exp(),
        "two_rsqrt" => |x, e, o, p| V::ONE / dist(x, e, o, p[0]).sqrt() + V::ONE / dist(x, e, o, p[1]).sqrt(),
        "near_rsqrt" => |x, _, _, p| V::ONE / (x + p[0]).sqrt(),
        // Fermi-Dirac occupation at low temperature.
        "fermi" => |x, _, _, p| V::ONE / (V::ONE + ((x - p[0]) * p[1]).exp()),
        "exp_decay" => |x, _, _, p| (-(x / p[0])).exp(),
        "pow" => |x, _, _, p| x.powf(p[0]),
        "inv_xlog2" => |x, _, _, _| {
            let l = x.ln();
            V::ONE / (x * l * l)
        },
        "inv_xlog" => |x, _, _, _| V::ONE / (x * x.ln().abs()),
        "ln_sin" => |x, _, _, _| x.sin().ln(),
        // Bose-Einstein / Bernoulli generating function: 0/0 at x = 0.
        "bose" => |x, _, _, _| x / x.exp_m1(),
        "cos_rsqrt" => |x, _, _, _| x.cos() / x.sqrt(),
        // Gamma density the textbook way, x^(k-1) e^-x / Gamma(k): x^(k-1) overflows first.
        "gamma_naive" => |x, _, _, p| x.powf(p[0] - V::ONE) * (-x).exp() / p[1],
        // Epanechnikov kernel centred at p0, bandwidth p1.
        "epan" => |x, _, _, p| {
            let u = (x - p[0]) / p[1];
            (k::<V>(0.75) * (V::ONE - u * u) / p[1]).max(V::ZERO)
        },
        "cauchy" => |x, _, _, p| {
            let d = x - p[0];
            V::ONE / (k::<V>(core::f64::consts::PI) * d.mul_add(d, V::ONE))
        },
        // Call payoff max(S - K, 0) times the lognormal density.
        "call" => |x, _, _, p| {
            let z = (x.ln() - p[1]) / p[2];
            let pdf = (-(V::HALF * z * z)).exp() / (x * p[2] * k::<V>(2.506628274631000502));
            (x - p[0]).max(V::ZERO) * pdf
        },
        "abs_kink" => |x, _, _, p| (x - p[0]).abs(),
        // Square wave: the sign of a sine.
        "square" => |x, _, _, _| x.sin().cmp_ge(V::ZERO).select(V::ONE, -V::ONE),
        // Round 2.
        // Two-isotope decay rate (fast lifetime p0, fast fraction p1), normalised: integral 1
        // on [0, inf).
        "biexp" => |x, _, _, p| p[1] * (-(x / p[0])).exp() / p[0] + (V::ONE - p[1]) * (-x).exp(),
        // A flat rate with a surcharge p1 past p0 (tall narrow strip next to the end).
        "end_step" => |x, _, _, p| x.cmp_ge(p[0]).select(V::ONE + p[1], V::ONE),
        // Raised-cosine (Hann) pulse on [p0, p1].
        "hann" => |x, _, _, p| {
            let u = (x - p[0]) / (p[1] - p[0]);
            let inside = x.cmp_ge(p[0]) & x.cmp_le(p[1]);
            inside.select(
                V::HALF - V::HALF * (k::<V>(2.0 * core::f64::consts::PI) * u).cos(),
                V::ZERO,
            )
        },
        // Single-slit diffraction intensity, written sin^2 x / x^2.
        "sinc2" => |x, _, _, _| {
            let s = x.sin();
            s * s / (x * x)
        },
        // Einstein heat-capacity integrand x^2 e^x / (e^x - 1)^2 (even in x).
        "einstein" => |x, _, _, _| {
            let d = x.exp_m1();
            x * x * x.exp() / (d * d)
        },
        // Fourier transform of a Lorentzian: cos x / (1 + x^2).
        "cos_lorentz" => |x, _, _, _| x.cos() / x.mul_add(x, V::ONE),
        "sin_x2" => |x, _, _, _| x.sin() / (x * x),
        "sin_inv" => |x, _, _, _| (V::ONE / x).sin(),
        // Log-Cauchy density.
        "log_cauchy" => |x, _, _, _| {
            let l = x.ln();
            V::ONE / (k::<V>(core::f64::consts::PI) * x * l.mul_add(l, V::ONE))
        },
        // 1 / (x |ln x|^p0).
        "inv_xlogp" => |x, _, _, p| V::ONE / (x * x.ln().abs().powf(p[0])),
        // Survival function of a geometric count, P(N > x) = q^(floor(x) + 1), p0 = ln q.
        "geom_surv" => |x, _, _, p| ((x.floor() + V::ONE) * p[0]).exp(),
        // 1 / sqrt|x - p0|, written naively (no offsets).
        "rsqrt_naive" => |x, _, _, p| V::ONE / (x - p[0]).abs().sqrt(),
        "inv_x" => |x, _, _, _| V::ONE / x,
        // dk / k with a form-factor cutoff at p0: x f flat over decades, then falling.
        "log_cutoff" => |x, _, _, p| {
            let u = x / p[0];
            V::ONE / (x * u.mul_add(u, V::ONE))
        },
        // A softened 1/x (Coulomb logarithm with a minimum distance p0).
        "soft_inv" => |x, _, _, p| V::ONE / (x + p[0]),
        // x^p0 + p2 x^p1: a tail that is a sum of power laws.
        "two_pow" => |x, _, _, p| x.powf(p[0]) + p[2] * x.powf(p[1]),
        "ln_abs" => |x, _, _, p| (x - p[0]).abs().ln(),
        "inv_abs" => |x, _, _, p| V::ONE / (x - p[0]).abs(),
        "inv_x2" => |x, _, _, _| V::ONE / (x * x),
        // p0 e^(-x^2): a Gaussian near the top of the format.
        "big_gauss" => |x, _, _, p| p[0] * (-(x * x)).exp(),
        // Levy density, scale p0.
        "levy" => |x, _, _, p| {
            (p[0] / k::<V>(2.0 * core::f64::consts::PI)).sqrt() * (-(p[0] / (x + x))).exp() / (x * x.sqrt())
        },
        // Maxwell speed distribution, most probable speed p0 (m/s).
        "maxwell" => |x, _, _, p| {
            let u = x / p[0];
            k::<V>(4.0 / core::f64::consts::PI.sqrt()) * u * u * (-(u * u)).exp() / p[0]
        },
        // Cube root the way people write it: NaN for x < 0.
        "cbrt_powf" => |x, _, _, _| x.powf(k::<V>(1.0 / 3.0)),
        // Lognormal density, log-mean p0, log-sd p1.
        "lognormal" => |x, _, _, p| {
            let z = (x.ln() - p[0]) / p[1];
            (-(V::HALF * z * z)).exp() / (x * p[1] * k::<V>(2.506628274631000502))
        },
        _ => panic!("no integrand {name}"),
    }
}

/// One candidate: an integrand on `[a, b]` with parameters, its reference and `L1`, and the
/// planner's breakpoints.
#[derive(Clone, Copy, Debug)]
struct Fz {
    name: &'static str,
    a: f64,
    b: f64,
    p: [f64; 6],
    want: f64,
    l1: f64,
    pts: &'static [f64],
    /// Planner singular points (round 2).
    sing: &'static [f64],
}

const fn fz(name: &'static str, a: f64, b: f64, p: [f64; 6], want: f64, l1: f64) -> Fz {
    Fz {
        name,
        a,
        b,
        p,
        want,
        l1,
        pts: &[],
        sing: &[],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    /// Auto across lanes, 512 panels.
    Lanes,
    /// Auto per lane, every lane the same integral.
    PerLane,
    /// The planner across lanes with `pts` as breakpoints.
    Planner,
    /// Learn on a plain planner, then integrate with the learned one.
    Learn,
}

#[derive(Clone, Copy, Debug)]
struct Res {
    value: f64,
    error: f64,
    l1: f64,
    conv: bool,
    outcome: Outcome,
    calls: usize,
}

#[inline(always)]
fn bind<V: Problem>(g: Integrand<V>, p: [V; 6]) -> impl FnMut(V, V, V) -> V + Copy {
    move |x, e, o| {
        CALLS.with(|n| n.set(n.get() + 1));
        TRACE.with(|t| {
            if let Some(v) = t.borrow_mut().as_mut() {
                v.push(Into::<f64>::into(x.extract::<0>()));
            }
        });
        g(x, e, o, &p)
    }
}

fn of<E: Into<f64> + Copy>(r: Integral<E, bool>) -> Res {
    Res {
        value: r.value.into(),
        error: r.error.into(),
        l1: r.l1.into(),
        conv: r.converged,
        outcome: r.outcome,
        calls: 0,
    }
}

fn go<V: Problem, Q: QuadraturePolicy>(entry: Entry, c: &Fz) -> Res {
    let g = integrand::<V>(c.name);
    let p = c.p.map(k::<V>);
    let f = bind(g, p);
    let (a, b): (V::Element, V::Element) = (El::of(c.a), El::of(c.b));
    let mut scratch = vec![Panel::<V>::default(); 512];
    CALLS.with(|n| n.set(0));
    let mut r = match entry {
        Entry::Lanes => {
            of(<Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f, a, b))
        }
        Entry::PerLane => {
            let r = <Auto as Quadrature>::integrate_with_offset::<Q, V, _>(f, V::splat(a), V::splat(b));
            let conv = Into::<f64>::into(r.converged.select(V::ONE, V::ZERO).extract::<0>()) == 1.0;
            Res {
                value: r.value.extract::<0>().into(),
                error: r.error.extract::<0>().into(),
                l1: r.l1.extract::<0>().into(),
                conv,
                outcome: r.outcome,
                calls: 0,
            }
        }
        Entry::Planner => {
            let mut plan = QuadraturePlanner::new(a, b);
            for &x in c.pts {
                plan = plan.breakpoint(El::of(x));
            }
            for &x in c.sing {
                plan = plan.singular_point(El::of(x));
            }
            of(plan.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f))
        }
        Entry::Learn => {
            let (_, plan) = QuadraturePlanner::new(a, b).learn_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f);
            let pts: Vec<f64> = plan.breakpoints().iter().map(|q| Into::<f64>::into(q.x)).collect();
            println!(
                "    learned {pts:?} sa {} sb {}",
                plan.start().singular,
                plan.end().singular
            );
            CALLS.with(|n| n.set(0));
            of(plan.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f))
        }
    };
    r.calls = CALLS.with(|n| n.get());
    r
}

/// The contract breaks of `r` against `c`, empty if kept.
fn judge<V: Problem>(c: &Fz, r: &Res) -> String {
    let eps = <V::Element as El>::EPS;
    let err = (r.value - c.want).abs();
    let mut why = Vec::new();
    if c.want.is_infinite() {
        // Divergent: never converged, and flagged when unconverged (divergent, or beyond
        // the format).
        if r.conv {
            why.push("CONV-ON-DIVERGENT");
        } else if !matches!(r.outcome, Outcome::ProbablyDivergent | Outcome::Overflow) {
            why.push("divergence-unflagged");
        }
        return why.join(" ");
    }
    if r.outcome == Outcome::ProbablyDivergent {
        why.push("FALSE-ALARM");
    }
    if !r.value.is_finite() && c.want.is_finite() {
        why.push("NONFINITE");
    }
    if r.conv && !(err <= r.error || err <= 4.0 * eps * c.l1) {
        why.push("FALSE-CONV");
    }
    if r.conv && !((r.l1 - c.l1).abs() <= 0.1 * c.l1) {
        why.push("L1-OFF");
    }
    if r.conv != (r.outcome == Outcome::Converged) {
        why.push("OUTCOME");
    }
    if !r.conv && !(err <= r.error || err <= 4.0 * eps * c.l1) {
        why.push("dishonest-unconv");
    }
    why.join(" ")
}

fn row<V: Problem, Q: QuadraturePolicy>(entry: Entry, c: &Fz) -> (Res, String) {
    let r = go::<V, Q>(entry, c);
    let eps = <V::Element as El>::EPS;
    let err = (r.value - c.want).abs();
    let why = judge::<V>(c, &r);
    println!(
        "{:>5}x{} {:7} {:8} {:16} [{:e}, {:e}] p0={:e}: {:.15e} est {:.2e} true {:.2e} ({:.1} ulp L1) l1 {:.4e} {:?} calls {} {}",
        core::any::type_name::<V::Element>(),
        V::LANES,
        core::any::type_name::<Q>()
            .rsplit("::")
            .next()
            .unwrap_or("")
            .trim_end_matches("Quadrature"),
        format!("{entry:?}"),
        c.name,
        c.a,
        c.b,
        c.p[0],
        r.value,
        r.error,
        err,
        err / (eps * c.l1),
        r.l1,
        r.outcome,
        r.calls,
        why
    );
    (r, why)
}

/// Every entry in `entries` over `cases` at the common types and policies.
fn table(cases: &[Fz], entries: &[Entry]) {
    for c in cases {
        for &e in entries {
            if e == Entry::Planner && c.pts.is_empty() && c.sing.is_empty() {
                continue;
            }
            row::<N64, DefaultQuadrature>(e, c);
            row::<N64, FastQuadrature>(e, c);
            row::<N32, DefaultQuadrature>(e, c);
            row::<N32, FastQuadrature>(e, c);
            row::<P64, DefaultQuadrature>(e, c);
        }
    }
}

const ALL: &[Entry] = &[Entry::Lanes, Entry::PerLane, Entry::Planner, Entry::Learn];

const E: f64 = core::f64::consts::E;

#[test]
fn batch1() {
    let cases = [
        fz("step_exp", -1.0, 1.0, [0.0; 6], E - 1.0, E - 1.0),
        fz(
            "step_exp",
            0.0,
            1.0,
            [0.5, 0., 0., 0., 0., 0.],
            1.0695605577589171,
            1.0695605577589171,
        ),
        fz(
            "step_exp",
            -1.0,
            1.0,
            [0.3, 0., 0., 0., 0., 0.],
            1.3684230208830421,
            1.3684230208830421,
        ),
        fz("step_gt", -1.0, 1.0, [0.0; 6], 1.0, 1.0),
        fz("step_gt", 0.0, 8.0, [3.0, 0., 0., 0., 0., 0.], 5.0, 5.0),
        fz("hat", 0.0, 1.0, [0.45, 0.05, 0., 0., 0., 0.], 0.05, 0.05),
        fz("box", 0.0, 1.0, [0.41, 0.49, 0., 0., 0., 0.], 0.08, 0.08),
        fz("exp", 1.0, 0.0, [0.0; 6], -(E - 1.0), E - 1.0),
        fz("rsqrt", 1.0, 0.0, [0.0; 6], -2.0, 2.0),
        fz("sinc_bad0", -1.0, 1.0, [0.0; 6], 1.8921661407343660, 1.8921661407343660),
        fz("xlnx", 0.0, 1.0, [0.0; 6], -0.25, 0.25),
        fz("exp_inv", 0.0, 1.0, [0.0; 6], 0.14849550677592205, 0.14849550677592205),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

#[test]
fn batch3() {
    let cases = [
        fz("gauss", -INF, INF, [100.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("gauss", -INF, INF, [1e4, 100.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("gauss", 0.0, INF, [1000.0, 10.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("exp_decay", 0.0, INF, [1e-6, 0., 0., 0., 0., 0.], 1e-6, 1e-6),
        fz("exp_decay", 0.0, INF, [1e6, 0., 0., 0., 0., 0.], 1e6, 1e6),
        fz("exp_decay", 0.0, INF, [1e10, 0., 0., 0., 0., 0.], 1e10, 1e10),
        fz(
            "pow",
            1.0,
            INF,
            [-1.01, 0., 0., 0., 0., 0.],
            99.999999999999911,
            99.999999999999911,
        ),
        fz(
            "pow",
            1.0,
            INF,
            [-1.05, 0., 0., 0., 0., 0.],
            19.999999999999982,
            19.999999999999982,
        ),
        fz(
            "pow",
            1.0,
            INF,
            [-1.1, 0., 0., 0., 0., 0.],
            9.9999999999999911,
            9.9999999999999911,
        ),
        fz(
            "pow",
            0.0,
            1.0,
            [-0.99, 0., 0., 0., 0., 0.],
            99.999999999999911,
            99.999999999999911,
        ),
        fz(
            "pow",
            0.0,
            1.0,
            [-0.95, 0., 0., 0., 0., 0.],
            19.999999999999982,
            19.999999999999982,
        ),
        fz("inv_xlog2", 0.0, 0.5, [0.0; 6], 1.4426950408889634, 1.4426950408889634),
        fz("inv_xlog", 0.0, 0.5, [0.0; 6], INF, INF),
        fz("ln_sin", 0.0, PI, [0.0; 6], -2.1775860903035975, 2.1775860903035975),
        fz("bose", -1.0, 1.0, [0.0; 6], 2.0550092682244966, 2.0550092682244966),
        fz("cos_rsqrt", 0.0, INF, [0.0; 6], 1.2533141373155003, 1.0),
        fz("sawtooth", 0.0, 49.5, [0.0; 6], 24.625, 24.625),
        fz(
            "two_rsqrt",
            0.0,
            1.0,
            [0.3, 0.300001, 0., 0., 0., 0.],
            5.5375309666682673,
            5.5375309666682673,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

#[test]
fn batch4() {
    const H0: &[f64] = &[0.0];
    const BOX: &[f64] = &[0.41, 0.49];
    let cases = [
        fz("sinc", -1.0, 1.0, [0.0; 6], 1.8921661407343660, 1.8921661407343660),
        fz("sinc", -10.0, 10.0, [0.0; 6], 3.3166951884377481, 5.1174939108814478),
        fz("bose", -1.0, 1.0, [0.0; 6], 2.0550092682244966, 2.0550092682244966),
        Fz {
            pts: H0,
            ..fz("step_gt", -1.0, 1.0, [0.0; 6], 1.0, 1.0)
        },
        Fz {
            pts: BOX,
            ..fz("box", 0.0, 1.0, [0.41, 0.49, 0., 0., 0., 0.], 0.08, 0.08)
        },
    ];
    table(&cases, &[Entry::PerLane, Entry::Planner, Entry::Learn]);
}

#[test]
fn batch5() {
    const OFF: &[f64] = &[0.300000001];
    let cases = [
        fz(
            "gamma_naive",
            0.0,
            400.0,
            [150.0, 3.80892263763057e260, 0., 0., 0., 0.],
            1.0,
            1.0,
        ),
        fz(
            "gamma_naive",
            0.0,
            INF,
            [150.0, 3.80892263763057e260, 0., 0., 0., 0.],
            1.0,
            1.0,
        ),
        fz("epan", 0.0, 1.0, [0.45, 0.04, 0., 0., 0., 0.], 1.0, 1.0),
        fz("exp_decay", 0.0, INF, [1e-5, 0., 0., 0., 0., 0.], 1e-5, 1e-5),
        fz("exp", INF, 0.0, [0.0; 6], 0.0, 0.0),
        fz("exp_decay", INF, 0.0, [1.0, 0., 0., 0., 0., 0.], -1.0, 1.0),
        fz("exp", 0.5, 0.5, [0.0; 6], 0.0, 0.0),
        fz("cauchy", -INF, INF, [1e4, 0., 0., 0., 0., 0.], 1.0, 1.0),
        fz("cauchy", -1e8, 1e8, [0.0; 6], 0.99999999363380228, 0.99999999363380228),
        fz(
            "call",
            0.0,
            4.0,
            [1.0, 0.05, 0.2, 0., 0., 0.],
            0.12378321178059509,
            0.12378321178059509,
        ),
        Fz {
            pts: OFF,
            ..fz("abs_kink", 0.0, 1.0, [0.3, 0., 0., 0., 0., 0.], 0.29, 0.29)
        },
        fz("fermi", 0.0, 1.0, [0.3, 1e13, 0., 0., 0., 0.], 0.3, 0.3),
        fz("fermi", 0.0, 1.0, [0.3, 1e15, 0., 0., 0., 0.], 0.3, 0.3),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane, Entry::Planner]);
}

#[test]
fn batch6() {
    let cases = [
        fz("exp", 0.0, INF, [0.0; 6], INF, INF),
        fz("inv_xlog", 2.0, INF, [0.0; 6], INF, INF),
        fz("pow", 1.0, INF, [-0.5, 0., 0., 0., 0., 0.], INF, INF),
        // 2 pi - fl(2 pi): one period of a square wave.
        fz("square", 0.0, 2.0 * PI, [0.0; 6], 2.4492935982947064e-16, 2.0 * PI),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

/// Learns on a step at `x0`, then integrates steps moved by `d` with the learned planner (a
/// parameter sweep, as the learning docs suggest).
#[test]
fn learn_sweep() {
    type V = N64;
    type Q = DefaultQuadrature;
    let g = integrand::<V>("step_exp");
    let mut scratch = vec![Panel::<V>::default(); 512];
    let f = bind(g, [0.3, 0., 0., 0., 0., 0.].map(k::<V>));
    let (r, plan) = QuadraturePlanner::new(-1.0, 1.0).learn_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f);
    let pts: Vec<f64> = plan.breakpoints().iter().map(|q| q.x).collect();
    println!("learned {pts:?} from {r:?}");
    for d in [0.0, 1e-9, 1e-6, 1e-3, -1e-3, 0.01] {
        let x0: f64 = 0.3 + d;
        let want = E - x0.exp();
        let f = bind(g, [x0, 0., 0., 0., 0., 0.].map(k::<V>));
        CALLS.with(|n| n.set(0));
        let r = plan.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f);
        let err = (r.value - want).abs();
        println!(
            "  d {d:e}: {:?} err est {:.2e} true {:.2e} {:?} calls {} {}",
            r.value,
            r.error,
            err,
            r.outcome,
            CALLS.with(|n| n.get()),
            if r.converged && err > r.error.max(4.0 * f64::EPSILON * want) {
                "FALSE-CONV"
            } else {
                ""
            }
        );
    }
}

/// The final panels of Auto across lanes on `c`, by position.
fn dump<V: Problem, Q: QuadraturePolicy>(c: &Fz) {
    let g = integrand::<V>(c.name);
    let f = bind(g, c.p.map(k::<V>));
    let mut scratch = vec![Panel::<V>::default(); 512];
    let r = <Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<Q, V, _, _>(
        &mut scratch[..],
        f,
        El::of(c.a),
        El::of(c.b),
    );
    let value: f64 = r.value.into();
    println!(
        "{} {:?}: {r:?} true err {:e}",
        c.name,
        &c.p[..2],
        (value - c.want).abs()
    );
    let mut ps: Vec<(f64, String)> = scratch
        .iter()
        .map(|p| format!("{p:?}"))
        .filter(|s| !s.contains("a: 0.0, b: 0.0"))
        .map(|s| {
            let a = s[s.find("a: ").unwrap() + 3..]
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap();
            (a, s)
        })
        .collect();
    ps.sort_by(|x, y| x.0.total_cmp(&y.0));
    for (_, s) in ps {
        println!("  {s}");
    }
}

#[test]
fn dump_gamma_naive() {
    dump::<N64, DefaultQuadrature>(&fz(
        "gamma_naive",
        0.0,
        400.0,
        [150.0, 3.80892263763057e260, 0., 0., 0., 0.],
        1.0,
        1.0,
    ));
}

/// Runs one case and panics on a contract break (or on `extra`, a further requirement).
fn expect<V: Problem, Q: QuadraturePolicy>(entry: Entry, c: &Fz, extra: impl Fn(&Res) -> Option<String>) {
    let (r, why) = row::<V, Q>(entry, c);
    let more = extra(&r);
    assert!(
        why.is_empty() && more.is_none(),
        "{} {:?} {entry:?}: {why} {}",
        c.name,
        &c.p[..2],
        more.unwrap_or_default()
    );
}

fn none(_: &Res) -> Option<String> {
    None
}

/// Converged within `calls` vector calls.
fn converged_within(calls: usize) -> impl Fn(&Res) -> Option<String> {
    move |r: &Res| (!r.conv || r.calls > calls).then(|| format!("want converged within {calls} calls"))
}

fn flagged_divergent(r: &Res) -> Option<String> {
    // Overflow also tells the truth: the integral is beyond the format either way.
    (!matches!(r.outcome, Outcome::ProbablyDivergent | Outcome::Overflow))
        .then(|| "want ProbablyDivergent or Overflow".into())
}

// F1: a feature that misses every first-level node gives L1 = 0, error 0: "converged" at once.

#[test]
fn repro_zero_l1_box() {
    let c = fz(
        "box",
        0.0,
        1.0,
        [0.41, 0.49, 0., 0., 0., 0.],
        0.08000000000000002,
        0.08000000000000002,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_zero_l1_epanechnikov() {
    let c = fz("epan", 0.0, 1.0, [0.45, 0.04, 0., 0., 0., 0.], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_zero_l1_box_per_lane() {
    let c = fz(
        "box",
        0.0,
        1.0,
        [0.41, 0.49, 0., 0., 0., 0.],
        0.08000000000000002,
        0.08000000000000002,
    );
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, none);
}

// F2: the half-line map has a fixed unit scale, so features far from it are never sampled.

#[test]
fn repro_halfline_far_gaussian() {
    let c = fz("gauss", -INF, INF, [100.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_halfline_per_lane() {
    // Auto per lane runs exp-sinh / sinh-sinh with no subdivision: the scale must come from a
    // probe once the unit-scale pass saw only zeros.
    let half = fz("gauss", 0.0, INF, [1000.0, 10.0, 0., 0., 0., 0.], 1.0, 1.0);
    let decay = fz("exp_decay", 0.0, INF, [1e-5, 0., 0., 0., 0., 0.], 1e-5, 1e-5);
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &half, none);
    expect::<N32, DefaultQuadrature>(Entry::PerLane, &half, none);
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &decay, none);
    expect::<N32, DefaultQuadrature>(Entry::PerLane, &decay, none);
}

#[test]
fn repro_wholeline_per_lane() {
    let whole = fz("gauss", -INF, INF, [1000.0, 100.0, 0., 0., 0., 0.], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &whole, none);
    expect::<N32, DefaultQuadrature>(Entry::PerLane, &whole, none);
}

#[test]
fn repro_halfline_fast_decay() {
    let c = fz("exp_decay", 0.0, INF, [1e-6, 0., 0., 0., 0., 0.], 1e-6, 1e-6);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_halfline_fast_decay_f32() {
    let c = fz(
        "exp_decay",
        0.0,
        INF,
        [1e-5, 0., 0., 0., 0., 0.],
        9.999999747378752e-6,
        9.999999747378752e-6,
    );
    expect::<N32, DefaultQuadrature>(Entry::Lanes, &c, none);
}

// F3: a jump exactly on a bisection point keeps an end-gap term on the panel next to it at
// every depth: MaxDepth on a plain step (the same step off the dyadic points: 112 calls).

#[test]
fn repro_jump_at_bisection_point() {
    let c = fz("step_gt", -1.0, 1.0, [0.0; 6], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
}

#[test]
fn repro_digital_option_at_midpoint() {
    let c = fz(
        "digital_call",
        0.0,
        2.0,
        [1.0, 0.05, 0.2, 0., 0., 0.],
        0.5980557731395069,
        0.5980557731395069,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
}

#[test]
fn repro_square_wave_period() {
    let c = fz("square", 0.0, 2.0 * PI, [0.0; 6], 2.4492935982947064e-16, 2.0 * PI);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
}

#[test]
fn repro_wrong_value_at_midpoint() {
    let c = fz("sinc_bad0", -1.0, 1.0, [0.0; 6], 1.892166140734366, 1.892166140734366);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
}

// F4: non-finite values count as 0 with no error, so a region where f overflows is silently
// dropped.

#[test]
fn repro_nonfinite_region_logistic() {
    let c = fz("logistic_naive", -1000.0, 1000.0, [0.0; 6], 1000.0, 1000.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_nonfinite_region_logistic_f32_fast() {
    let c = fz("logistic_naive", -100.0, 100.0, [0.0; 6], 100.0, 100.0);
    expect::<N32, FastQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_nonfinite_region_gamma() {
    let c = fz(
        "gamma_naive",
        0.0,
        400.0,
        [150.0, 3.80892263763057e260, 0., 0., 0., 0.],
        1.0,
        1.0,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

// F5: per lane, every Patterson level and every tanh-sinh level samples the midpoint, so a
// removable 0/0 there (sin x / x, x / (e^x - 1)) is dropped at every level.

#[test]
fn repro_per_lane_midpoint_nan() {
    let c = fz("sinc", -1.0, 1.0, [0.0; 6], 1.892166140734366, 1.892166140734366);
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, converged_within(200));
}

// Lesser: divergence detection, per-lane exp-sinh honesty.

#[test]
fn repro_log_divergence_unflagged() {
    let c = fz("inv_xlog", 0.0, 0.5, [0.0; 6], INF, INF);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, flagged_divergent);
}

#[test]
fn repro_exp_growth_unflagged() {
    let c = fz("exp", 0.0, INF, [0.0; 6], INF, INF);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, flagged_divergent);
}

#[test]
fn repro_exp_sinh_slow_tail() {
    let c = fz(
        "pow",
        1.0,
        INF,
        [-1.05, 0., 0., 0., 0., 0.],
        19.999999999999982,
        19.999999999999982,
    );
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, none);
}

#[test]
fn dump_step_mid() {
    dump::<N64, DefaultQuadrature>(&fz("step_gt", -1.0, 1.0, [0.0; 6], 1.0, 1.0));
}

#[test]
fn dump_sinc_bad0() {
    dump::<N64, DefaultQuadrature>(&fz(
        "sinc_bad0",
        -1.0,
        1.0,
        [0.0; 6],
        1.892166140734366,
        1.892166140734366,
    ));
}

#[test]
fn dump_logistic() {
    dump::<N64, DefaultQuadrature>(&fz("logistic_naive", -1000.0, 1000.0, [0.0; 6], 1000.0, 1000.0));
}

const INF: f64 = f64::INFINITY;
const PI: f64 = core::f64::consts::PI;

#[test]
fn batch2() {
    let cases = [
        fz("logistic_naive", -100.0, 100.0, [0.0; 6], 100.0, 100.0),
        fz("logistic_naive", -1000.0, 1000.0, [0.0; 6], 1000.0, 1000.0),
        fz("logistic_stable", -1000.0, 1000.0, [0.0; 6], 1000.0, 1000.0),
        fz("gauss", -INF, INF, [30.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("gauss", -INF, INF, [1000.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("gauss", 0.0, INF, [50.0, 5.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz(
            "damped_cos",
            0.0,
            INF,
            [0.01, 0., 0., 0., 0., 0.],
            0.009999000099990001,
            63.662993018938765,
        ),
        fz("sinc", 0.0, INF, [0.0; 6], PI / 2.0, 1.0),
        fz("abs_sin", 0.0, 100.0, [0.0; 6], 63.862318872287684, 63.862318872287684),
        fz("sawtooth", 0.0, 50.0, [0.0; 6], 25.0, 25.0),
        fz(
            "planck",
            0.0,
            INF,
            [1e13, 0., 0., 0., 0., 0.],
            6.4939394022668291e52,
            6.4939394022668291e52,
        ),
        fz(
            "gamma_pdf",
            0.0,
            INF,
            [100.0, 10.0, 589.39271466897996718, 0., 0., 0.],
            1.0,
            1.0,
        ),
        fz(
            "near_rsqrt",
            0.0,
            1.0,
            [1e-12, 0., 0., 0., 0., 0.],
            1.999998000001,
            1.999998000001,
        ),
        fz(
            "two_rsqrt",
            0.0,
            1.0,
            [0.5, 0.500001, 0., 0., 0., 0.],
            5.6568542494909660,
            5.6568542494909660,
        ),
        fz("fermi", 0.0, 1.0, [0.3, 1e6, 0., 0., 0., 0.], 0.3, 0.3),
        fz(
            "digital_call",
            0.0,
            2.0,
            [1.0, 0.05, 0.2, 0., 0., 0.],
            0.59805577313950690,
            0.59805577313950690,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

// A removable 0/0 exactly at a non-centre node (the Kronrod/Patterson node 0.4058... of
// [-1, 1]): dropped at every level unless retried nearby.
#[test]
fn repro_removable_at_node() {
    let c = fz(
        "sinc_at",
        -1.0,
        1.0,
        [0.4058451513773972, 0., 0., 0., 0., 0.],
        1.8429593948387563,
        1.8429593948387563,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, converged_within(400));
}

// Overflow. A constant near the largest float on a narrow interval: the integral fits, but the
// weighted node sums (formed before the half-width scales them) need not.
#[test]
fn repro_intermediate_overflow() {
    let c = fz("big_const", 0.0, 1e-10, [1.5e308, 0., 0., 0., 0., 0.], 1.5e298, 1.5e298);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, converged_within(400));
    let c = fz("big_const", 0.0, 1e-5, [3e38, 0., 0., 0., 0., 0.], 3e33, 3e33);
    expect::<N32, DefaultQuadrature>(Entry::Lanes, &c, converged_within(400));
    expect::<N32, DefaultQuadrature>(Entry::PerLane, &c, converged_within(400));
}

/// The outcome is `Overflow`.
fn overflowed(r: &Res) -> Option<String> {
    (r.outcome != Outcome::Overflow).then(|| format!("want Overflow, got {:?}", r.outcome))
}

// An integral beyond the format (e^x on [0, 710]: e^710 > f64::MAX) and an integrand that
// overflows to inf/inf over a region (the naive logistic): reported as `Overflow`.
#[test]
fn repro_overflow_outcome() {
    for entry in [Entry::Lanes, Entry::PerLane] {
        let (r, _) = row::<N64, DefaultQuadrature>(entry, &fz("exp", 0.0, 710.0, [0.0; 6], 1.0, 1.0));
        assert!(
            overflowed(&r).is_none() && !r.conv,
            "exp [0, 710] {entry:?}: {:?}",
            r.outcome
        );
    }
    let logistic = fz("logistic_naive", -1000.0, 1000.0, [0.0; 6], 1000.0, 1000.0);
    let (r, _) = row::<N64, DefaultQuadrature>(Entry::Lanes, &logistic);
    assert!(overflowed(&r).is_none() && !r.conv, "logistic Lanes: {:?}", r.outcome);
}

// Per lane, the rules drop a value that is not finite as if it were an end singularity's, so
// a whole region where the naive logistic is inf/inf vanishes without a trace (open).
#[test]
fn repro_overflow_region_per_lane() {
    let logistic = fz("logistic_naive", -1000.0, 1000.0, [0.0; 6], 1000.0, 1000.0);
    let (r, _) = row::<N64, DefaultQuadrature>(Entry::PerLane, &logistic);
    assert!(overflowed(&r).is_none() && !r.conv, "logistic PerLane: {:?}", r.outcome);
}

// ---------------------------------------------------------------------------------------------
// Round 2 (mpmath references).

const TAU20: f64 = 9.5367431640625e-7;

/// Tall or narrow features next to a segment end, where the end sample is not "tame".
#[test]
fn r2_batch1() {
    let cases = [
        fz(
            "biexp",
            0.0,
            10.0,
            [TAU20, 0.5, 0., 0., 0., 0.],
            0.99997730003511875757,
            0.99997730003511875757,
        ),
        fz("biexp", 0.0, INF, [TAU20, 0.5, 0., 0., 0., 0.], 1.0, 1.0),
        fz(
            "biexp",
            0.0,
            10.0,
            [0.0009765625, 0.5, 0., 0., 0., 0.],
            0.99997730003511875757,
            0.99997730003511875757,
        ),
        fz("biexp", 0.0, INF, [0.0009765625, 0.5, 0., 0., 0., 0.], 1.0, 1.0),
        fz(
            "biexp",
            0.0,
            10.0,
            [TAU20, 0.01, 0., 0., 0., 0.],
            0.99995505406953514,
            0.99995505406953514,
        ),
        fz(
            "end_step",
            0.0,
            1.0,
            [1.0 - 1.0 / 1024.0, 99.0, 0., 0., 0., 0.],
            1.0966796875,
            1.0966796875,
        ),
        fz(
            "end_step",
            0.0,
            1.0,
            [1.0 - 1.0 / 1024.0, 40.0, 0., 0., 0., 0.],
            1.0390625,
            1.0390625,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

/// Compact or concentrated mass on a half line between the scale probes (powers of 4) and
/// beyond the support scan's reach.
#[test]
fn r2_batch2() {
    let cases = [
        fz("box", 0.0, INF, [100.0, 200.0, 0., 0., 0., 0.], 100.0, 100.0),
        fz("hann", 0.0, INF, [100.0, 200.0, 0., 0., 0., 0.], 50.0, 50.0),
        fz("box", -INF, INF, [100.0, 200.0, 0., 0., 0., 0.], 100.0, 100.0),
        fz(
            "gauss",
            0.0,
            INF,
            [1000.0, 0.125, 0., 0., 0., 0.],
            0.99999999999999992688,
            0.99999999999999992688,
        ),
        fz(
            "lognormal",
            0.0,
            INF,
            [6.907755278982137, 1e-4, 0., 0., 0., 0.],
            0.99999999999999992688,
            0.99999999999999992688,
        ),
        fz(
            "box",
            0.0,
            1.0,
            [103.0 / 256.0, 106.0 / 256.0, 0., 0., 0., 0.],
            0.01171875,
            0.01171875,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

/// Removable 0/0 at the centre where the off-centre retry point squares to 0.
#[test]
fn r2_batch3() {
    let cases = [
        fz(
            "sinc2",
            -1.0,
            1.0,
            [0.0; 6],
            1.7946791170582473102,
            1.7946791170582473102,
        ),
        fz(
            "einstein",
            -1.0,
            1.0,
            [0.0; 6],
            1.9460651227103402569,
            1.9460651227103402569,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

/// Absolutely convergent oscillatory tails, oscillation at a finite end.
#[test]
fn r2_batch4() {
    let cases = [
        fz("sinc2", 0.0, INF, [0.0; 6], PI / 2.0, PI / 2.0),
        fz(
            "cos_lorentz",
            0.0,
            INF,
            [0.0; 6],
            0.57786367489546085896,
            1.3427564609785147008,
        ),
        fz(
            "sin_x2",
            1.0,
            INF,
            [0.0; 6],
            0.50406706190692837199,
            0.77442990736840654,
        ),
        fz(
            "sin_inv",
            0.0,
            1.0,
            [0.0; 6],
            0.50406706190692837199,
            0.77442990736840654,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

/// Log-slow tails, a staircase survival function, divergent interior poles, the top of the
/// format, densities with real-world scales.
#[test]
fn r2_batch5() {
    let cases = [
        fz("log_cauchy", 0.0, INF, [0.0; 6], 1.0, 1.0),
        fz(
            "inv_xlogp",
            2.0,
            INF,
            [2.0, 0., 0., 0., 0., 0.],
            1.4426950408889634074,
            1.4426950408889634074,
        ),
        fz(
            "inv_xlogp",
            2.0,
            INF,
            [4.0, 0., 0., 0., 0., 0.],
            1.0009269023856351478,
            1.0009269023856351478,
        ),
        fz(
            "geom_surv",
            0.0,
            INF,
            [-0.5, 0., 0., 0., 0., 0.],
            1.5414940825367982841,
            1.5414940825367982841,
        ),
        fz(
            "geom_surv",
            0.0,
            10.0,
            [-0.5, 0., 0., 0., 0., 0.],
            1.5311075771092614588,
            1.5311075771092614588,
        ),
        fz("inv_x", -1.0, 2.0, [0.0; 6], INF, INF),
        fz("inv_abs", -1.0, 1.0, [0.0; 6], INF, INF),
        fz("inv_x2", -1.0, 1.0, [0.0; 6], INF, INF),
        fz(
            "big_gauss",
            -10.0,
            10.0,
            [1e308, 0., 0., 0., 0., 0.],
            1.7724538509055160468e308,
            1.7724538509055160468e308,
        ),
        fz("levy", 0.0, INF, [1.0, 0., 0., 0., 0., 0.], 1.0, 1.0),
        fz("levy", 0.0, INF, [TAU20, 0., 0., 0., 0., 0.], 1.0, 1.0),
        fz("maxwell", 0.0, INF, [400.0, 0., 0., 0., 0., 0.], 1.0, 1.0),
        fz("cbrt_powf", -1.0, 1.0, [0.0; 6], 0.0, 1.5),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

#[test]
fn dump_r2_inv_x() {
    dump::<N64, DefaultQuadrature>(&fz("inv_x", -1.0, 2.0, [0.0; 6], INF, INF));
}

/// Integrable and divergent poles at x = 0 inside a segment, off every bisection point.
#[test]
fn r2_batch6() {
    let cases = [
        fz(
            "rsqrt_naive",
            -1.0,
            2.0,
            [0.0; 6],
            4.8284271247461900976,
            4.8284271247461900976,
        ),
        fz(
            "ln_abs",
            -1.0,
            2.0,
            [0.0; 6],
            -1.6137056388801093812,
            2.3862943611198906188,
        ),
        // Controls: the same poles at 0.25 (exact, Sterbenz: |x - c| exact near c).
        fz(
            "rsqrt_naive",
            -1.0,
            2.0,
            [0.25, 0., 0., 0., 0., 0.],
            4.8818192885643802869,
            4.8818192885643802869,
        ),
        fz(
            "ln_abs",
            -1.0,
            2.0,
            [0.25, 0., 0., 0., 0., 0.],
            -1.7417429319702481043,
            2.2582570680297518957,
        ),
        Fz {
            sing: &[0.0],
            ..fz(
                "ln_abs",
                -1.0,
                2.0,
                [0.0; 6],
                -1.6137056388801093812,
                2.3862943611198906188,
            )
        },
        Fz {
            sing: &[0.0],
            ..fz("inv_x", -1.0, 2.0, [0.0; 6], INF, INF)
        },
    ];
    table(&cases, &[Entry::Lanes, Entry::Planner]);
}

#[test]
fn dump_r2_pole_at_zero() {
    dump::<N64, DefaultQuadrature>(&fz("inv_abs", -1.0, 1.0, [0.0; 6], INF, INF));
    dump::<N64, DefaultQuadrature>(&fz(
        "ln_abs",
        -1.0,
        2.0,
        [0.0; 6],
        -1.6137056388801093812,
        2.3862943611198906188,
    ));
}

/// Planner hints slightly off, more half-line scales, a two-power-law tail.
#[test]
fn r2_batch7() {
    let cases = [
        Fz {
            sing: &[0.3000001],
            ..fz(
                "rsqrt_naive",
                0.0,
                1.0,
                [0.3, 0., 0., 0., 0., 0.],
                2.7687651680784833159,
                2.7687651680784833159,
            )
        },
        Fz {
            sing: &[0.3],
            ..fz(
                "rsqrt_naive",
                0.0,
                1.0,
                [0.3, 0., 0., 0., 0., 0.],
                2.7687651680784833159,
                2.7687651680784833159,
            )
        },
        fz("gauss", 0.0, INF, [300.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("gauss", 0.0, INF, [100.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0),
        fz("two_pow", 1.0, INF, [-2.0, -1.1, 1e-3, 0., 0., 0.], 1.01, 1.01),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane, Entry::Planner]);
}

/// Learns on a pole at 0.3, then reuses the planner for the pole moved by `d`.
#[test]
fn r2_learn_sweep_pole() {
    type V = N64;
    type Q = DefaultQuadrature;
    let g = integrand::<V>("rsqrt_naive");
    let mut scratch = vec![Panel::<V>::default(); 512];
    let f = bind(g, [0.3, 0., 0., 0., 0., 0.].map(k::<V>));
    let (r, plan) = QuadraturePlanner::new(0.0, 1.0).learn_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f);
    let pts: Vec<(f64, bool)> = plan.breakpoints().iter().map(|q| (q.x, q.singular)).collect();
    println!("learned {pts:?} from {r:?}");
    for d in [0.0, 1e-12, 1e-9, 1e-6, 1e-3, -1e-3, 0.01] {
        let c: f64 = 0.3 + d;
        let want = 2.0 * c.sqrt() + 2.0 * (1.0 - c).sqrt();
        let f = bind(g, [c, 0., 0., 0., 0., 0.].map(k::<V>));
        CALLS.with(|n| n.set(0));
        let r = plan.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f);
        let err = (r.value - want).abs();
        println!(
            "  d {d:e}: {:?} err est {:.2e} true {:.2e} {:?} calls {} {}",
            r.value,
            r.error,
            err,
            r.outcome,
            CALLS.with(|n| n.get()),
            if r.converged && err > r.error.max(4.0 * f64::EPSILON * want) {
                "FALSE-CONV"
            } else if !r.converged && err > r.error {
                "dishonest-unconv"
            } else {
                ""
            }
        );
    }
}

/// The final panels of the planner with a singular point at `s` on `c`, by position.
fn dump_planned<V: Problem, Q: QuadraturePolicy>(c: &Fz, s: f64) {
    let g = integrand::<V>(c.name);
    let f = bind(g, c.p.map(k::<V>));
    let mut scratch = vec![Panel::<V>::default(); 512];
    let plan = QuadraturePlanner::new(El::of(c.a), El::of(c.b)).singular_point(El::of(s));
    let r = plan.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], f);
    println!("{} {:?} hint {s}: {r:?}", c.name, &c.p[..2]);
    let mut ps: Vec<(f64, String)> = scratch
        .iter()
        .map(|p| format!("{p:?}"))
        .filter(|s| !s.contains("a: 0.0, b: 0.0"))
        .map(|s| {
            let a = s[s.find("a: ").unwrap() + 3..]
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap();
            (a, s)
        })
        .collect();
    ps.sort_by(|x, y| x.0.total_cmp(&y.0));
    let n = ps.len();
    for (_, s) in ps.into_iter() {
        println!("  {s}");
    }
    println!("  ... {n} panels");
}

#[test]
fn dump_r2_moved_pole() {
    dump_planned::<N64, DefaultQuadrature>(
        &fz("rsqrt_naive", 0.0, 1.0, [0.300000001, 0., 0., 0., 0., 0.], 0.0, 0.0),
        0.3,
    );
}

/// Heuristic edges: `x f` flat over many decades before it falls (tail, diverges), and a
/// value near the top of the format (the rescaled retry).
#[test]
fn r2_batch8() {
    let cases = [
        fz(
            "log_cutoff",
            1.0,
            INF,
            [1e6, 0., 0., 0., 0., 0.],
            13.815510557964774104,
            13.815510557964774104,
        ),
        fz(
            "soft_inv",
            0.0,
            1.0,
            [1e-12, 0., 0., 0., 0., 0.],
            27.631021115929548228,
            27.631021115929548228,
        ),
        fz(
            "exp",
            0.0,
            709.5,
            [0.0; 6],
            1.3549863193146328309e308,
            1.3549863193146328309e308,
        ),
    ];
    table(&cases, &[Entry::Lanes, Entry::PerLane]);
}

/// e^x up to the top of the format: cost and outcome against the upper limit.
#[test]
fn r2_exp_top() {
    for b in [1.0, 100.0, 700.0, 708.0, 709.0, 709.5, 709.75] {
        let want = f64::exp_m1(b);
        let c = fz("exp", 0.0, b, [0.0; 6], want, want);
        row::<N64, DefaultQuadrature>(Entry::Lanes, &c);
        row::<N64, DefaultQuadrature>(Entry::PerLane, &c);
    }
}

/// Where the rescaled retry starts: the first evaluation point seen again from the start.
#[test]
fn r2_exp_top_trace() {
    let want = f64::exp_m1(709.5);
    let c = fz("exp", 0.0, 709.5, [0.0; 6], want, want);
    TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
    row::<N64, DefaultQuadrature>(Entry::Lanes, &c);
    let xs = TRACE.with(|t| t.borrow_mut().take().unwrap());
    let restart = (1..xs.len()).find(|&i| xs[i] == xs[0] && xs.get(i + 1) == xs.get(1));
    println!("calls {} restart at {restart:?}", xs.len());
}

/// F8 control: the same boundary layer with a fast fraction small enough that the end sample
/// is "tame" (within 64x the panel's mean), and the panels of the failing case.
#[test]
fn dump_r2_biexp() {
    row::<N64, DefaultQuadrature>(
        Entry::Lanes,
        &fz(
            "biexp",
            0.0,
            10.0,
            [TAU20, 1e-6, 0., 0., 0., 0.],
            0.99995460011563744491,
            0.99995460011563744491,
        ),
    );
    dump::<N64, DefaultQuadrature>(&fz(
        "biexp",
        0.0,
        10.0,
        [TAU20, 0.5, 0., 0., 0., 0.],
        0.99997730003511875757,
        0.99997730003511875757,
    ));
}

// R2-F8: a boundary layer at a segment end. `sample_ends` sees f just inside the end (here
// 5e5 against a panel mean of 0.05) but `end_gap` drops a sample above 64x the mean as an end
// singularity's, while the panel's rules agree: half the mass missed, Converged in 9 calls.

#[test]
fn repro_r2_end_boundary_layer() {
    let c = fz(
        "biexp",
        0.0,
        10.0,
        [TAU20, 0.5, 0., 0., 0., 0.],
        0.99997730003511875757,
        0.99997730003511875757,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_r2_end_boundary_layer_halfline() {
    let c = fz("biexp", 0.0, INF, [TAU20, 0.5, 0., 0., 0., 0.], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_r2_tall_strip_at_end() {
    let c = fz(
        "end_step",
        0.0,
        1.0,
        [1.0 - 1.0 / 1024.0, 99.0, 0., 0., 0., 0.],
        1.0966796875,
        1.0966796875,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

// R2-F9: half lines. `half_scale` probes only powers of 4 and the support scan of the virtual
// stretch reaches x = 64, so mass between probes far out (a pulse on [100, 200], N(300, 1))
// is never sampled: 0, Converged. Per lane, the rescale runs only when a lane saw exact zeros.
// One that saw a far tail value returns it as the estimate.

#[test]
fn repro_r2_halfline_pulse() {
    let c = fz("box", 0.0, INF, [100.0, 200.0, 0., 0., 0., 0.], 100.0, 100.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_r2_halfline_gauss_between_probes() {
    let c = fz("gauss", 0.0, INF, [300.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, none);
}

#[test]
fn repro_r2_halfline_per_lane_tail_seen() {
    let c = fz("gauss", 0.0, INF, [100.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0);
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, none);
}

// R2-F10: per lane, a removable 0/0 at the centre whose retry point (the smallest normal above
// it) still gives 0/0: sin^2 x / x^2 squares it to 0. The centre is `lost`, the lane given up
// as Overflow after 32 calls on an entire integrand.

#[test]
fn repro_r2_per_lane_centre_square_underflow() {
    let c = fz(
        "sinc2",
        -1.0,
        1.0,
        [0.0; 6],
        1.7946791170582473102,
        1.7946791170582473102,
    );
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, converged_within(400));
}

// R2-F11: a pole at x = 0 strictly inside a segment. `locate` narrows by 2/5 per grid for at
// most 200 grids, which reaches adjacent floats near 0 in binary32 but not in binary64 (they
// go down to 2^-1074): never located, so never on tanh-sinh, never flagged divergent.

#[test]
fn repro_r2_pole_at_zero_unflagged() {
    let c = fz("inv_abs", -1.0, 1.0, [0.0; 6], INF, INF);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, flagged_divergent);
    let c = fz("inv_x", -1.0, 2.0, [0.0; 6], INF, INF);
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, flagged_divergent);
}

// R2-F12: e^x on [0, 709.5] (the integral, 1.35e308, fits). Per lane, `Levels` gives the lane
// up as blown with a finite value, so the rescaled retry (gated on a non-finite value or L1)
// never runs: Overflow, value 1.27e307. Across lanes the unscaled run grinds 13927 calls
// before its Overflow, and the retry then converges in 877.

#[test]
fn repro_r2_top_of_format_per_lane() {
    let c = fz(
        "exp",
        0.0,
        709.5,
        [0.0; 6],
        1.3549863193146328309e308,
        1.3549863193146328309e308,
    );
    expect::<N64, DefaultQuadrature>(Entry::PerLane, &c, converged_within(1000));
}

#[test]
fn repro_r2_top_of_format_cost() {
    // Rounding allowance: node rounding moves e^x by x ulp (noise int |x f'| ~ 709 L1).
    let c = fz(
        "exp",
        0.0,
        709.5,
        [0.0; 6],
        1.3549863193146328309e308,
        1e3 * 1.3549863193146328309e308,
    );
    expect::<N64, DefaultQuadrature>(Entry::Lanes, &c, converged_within(2000));
}

#[test]
fn dump_r2_box_halfline() {
    dump::<N64, DefaultQuadrature>(&fz("box", 0.0, INF, [100.0, 200.0, 0., 0., 0., 0.], 100.0, 100.0));
}

#[test]
fn dump_r2_gauss300_halfline() {
    dump::<N64, DefaultQuadrature>(&fz("gauss", 0.0, INF, [300.0, 1.0, 0., 0., 0., 0.], 1.0, 1.0));
}

// R2-L1: per lane, a log-slow tail (x f ~ ln^-p x): a power-law tail estimate is low by
// (p - 1) / p. Honest results wanted (converged or not).
#[test]
fn repro_r2_log_tail_per_lane() {
    let cases = [
        fz(
            "inv_xlogp",
            2.0,
            INF,
            [4.0, 0., 0., 0., 0., 0.],
            1.0009269023856351478,
            1.0009269023856351478,
        ),
        fz(
            "inv_xlogp",
            2.0,
            INF,
            [2.0, 0., 0., 0., 0., 0.],
            1.4426950408889634074,
            1.4426950408889634074,
        ),
        fz("log_cauchy", 0.0, INF, [0.0; 6], 1.0, 1.0),
    ];
    for c in &cases {
        expect::<N64, DefaultQuadrature>(Entry::PerLane, c, none);
        expect::<N32, DefaultQuadrature>(Entry::PerLane, c, none);
        expect::<N64, FastQuadrature>(Entry::PerLane, c, none);
        expect::<N32, FastQuadrature>(Entry::PerLane, c, none);
    }
}

// R1 lesser / R2-L1 at a finite end: 1/(x ln^2 x) on [0, 1/2] (converges to 1/ln 2, but the
// area below the smallest node the format places is ~1/ln(1/d)), and the edge term misses it.
#[test]
fn repro_r2_log_singularity_end() {
    let c = fz("inv_xlog2", 0.0, 0.5, [0.0; 6], 1.4426950408889634, 1.4426950408889634);
    for entry in [Entry::Lanes, Entry::PerLane] {
        expect::<N64, DefaultQuadrature>(entry, &c, none);
        expect::<N32, DefaultQuadrature>(entry, &c, none);
        expect::<N64, FastQuadrature>(entry, &c, none);
        expect::<N32, FastQuadrature>(entry, &c, none);
    }
}

// R2-L4/L5 per lane: algebraic convergence (sin(1/x) at 0, a staircase): the last difference
// understates the error left by 1.4-1.6x. Honest results wanted.
#[test]
fn repro_r2_algebraic_per_lane() {
    let cases = [
        fz(
            "sin_inv",
            0.0,
            1.0,
            [0.0; 6],
            0.50406706190692837199,
            0.77442990736840654,
        ),
        fz(
            "geom_surv",
            0.0,
            10.0,
            [-0.5, 0., 0., 0., 0., 0.],
            1.5311075771092614588,
            1.5311075771092614588,
        ),
        fz(
            "geom_surv",
            0.0,
            INF,
            [-0.5, 0., 0., 0., 0., 0.],
            1.5414940825367982841,
            1.5414940825367982841,
        ),
    ];
    for c in &cases {
        expect::<N64, DefaultQuadrature>(Entry::PerLane, c, none);
        expect::<N32, DefaultQuadrature>(Entry::PerLane, c, none);
        expect::<N64, FastQuadrature>(Entry::PerLane, c, none);
        expect::<N32, FastQuadrature>(Entry::PerLane, c, none);
    }
}
