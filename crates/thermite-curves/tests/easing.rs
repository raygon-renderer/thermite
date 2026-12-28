//! Easing functions against Penner's (and Qt's, for out-in) formulas as those
//! sources write them, evaluated independently in f64.

use thermite::math::scalar::Unwrap as _;
use thermite::prelude::*;
use thermite_curves::easing::{Clamped, Cubic, Overshoot};
use thermite_dual::Dual;

type S64 = Vector<f64>;

fn grid() -> impl Iterator<Item = f64> {
    (0..=1000).map(|i| i as f64 / 1000.0)
}

fn close(got: f64, want: f64, what: &str) {
    // The reference forms round near 1 even where ours are exact, so compare
    // against an absolute ulp of 1.
    assert!(
        (got - want).abs() <= 8.0 * f64::EPSILON,
        "{what}: got {got}, want {want}"
    );
}

/// Penner's and Qt's cubic, written as those sources do.
fn cubic_ref(t: f64) -> [f64; 4] {
    let in_ = t * t * t;
    let out = (t - 1.0).powi(3) + 1.0;
    let in_out = if t < 0.5 {
        4.0 * t * t * t
    } else {
        0.5 * ((2.0 * t - 2.0).powi(3) + 2.0)
    };
    let out_in = if t < 0.5 {
        (1.0 - (1.0 - 2.0 * t).powi(3)) / 2.0
    } else {
        (2.0 * t - 1.0).powi(3) / 2.0 + 0.5
    };
    [in_, out, in_out, out_in]
}

/// Penner's back (in-out overshoot `1.525 s`) and Qt's out-in (plain `s`).
fn overshoot_ref(t: f64, s: f64) -> [f64; 4] {
    let in_ = t * t * ((s + 1.0) * t - s);
    let w = t - 1.0;
    let out = w * w * ((s + 1.0) * w + s) + 1.0;
    let si = s * 1.525;
    let in_out = if t < 0.5 {
        let u = 2.0 * t;
        0.5 * (u * u * ((si + 1.0) * u - si))
    } else {
        let u = 2.0 * t - 2.0;
        0.5 * (u * u * ((si + 1.0) * u + si) + 2.0)
    };
    let out_in = if t < 0.5 {
        let u = 2.0 * t;
        let w = u - 1.0;
        0.5 * (w * w * ((s + 1.0) * w + s) + 1.0)
    } else {
        let u = 2.0 * t - 1.0;
        0.5 * (u * u * ((s + 1.0) * u - s)) + 0.5
    };
    [in_, out, in_out, out_in]
}

fn variants<K, St>(t: S64, k: K) -> [f64; 4]
where
    K: thermite_curves::easing::Easing<f64, St>,
    St: IntoVector<S64>,
{
    [
        k.ease_in(t).extract::<0>(),
        k.ease_out(t).extract::<0>(),
        k.ease_in_out(t).extract::<0>(),
        k.ease_out_in(t).extract::<0>(),
    ]
}

const NAMES: [&str; 4] = ["in", "out", "in-out", "out-in"];

#[test]
fn cubic_matches_penner_and_qt() {
    for t in grid() {
        let (got, want) = (variants(S64::splat(t), Cubic), cubic_ref(t));
        for v in 0..4 {
            close(got[v], want[v], &format!("cubic {} at {t}", NAMES[v]));
        }
    }
}

#[test]
fn overshoot_matches_penner_and_qt() {
    for s in [1.70158, 0.0, 3.0] {
        let k = Overshoot::new(S64::splat(s));
        for t in grid() {
            let (got, want) = (variants(S64::splat(t), k), overshoot_ref(t, s));
            for v in 0..4 {
                close(got[v], want[v], &format!("overshoot s {s} {} at {t}", NAMES[v]));
            }
        }
    }
    // s = 0 is the cubic.
    for t in grid() {
        let (a, b) = (
            variants(S64::splat(t), Overshoot::new(S64::splat(0.0))),
            variants(S64::splat(t), Cubic),
        );
        for v in 0..4 {
            close(a[v], b[v], &format!("overshoot 0 vs cubic {} at {t}", NAMES[v]));
        }
    }
}

#[test]
fn endpoints_are_exact() {
    for got in [
        variants(S64::splat(0.0), Cubic),
        variants(S64::splat(0.0), Overshoot::<S64>::default()),
    ] {
        assert_eq!(got, [0.0; 4]);
    }
    for got in [
        variants(S64::splat(1.0), Cubic),
        variants(S64::splat(1.0), Overshoot::<S64>::default()),
    ] {
        assert_eq!(got, [1.0; 4]);
    }
    for got in [
        variants(S64::splat(0.5), Cubic),
        variants(S64::splat(0.5), Overshoot::<S64>::default()),
    ] {
        assert_eq!([got[2], got[3]], [0.5; 2]);
    }
}

#[test]
fn out_is_relatively_accurate_near_zero() {
    // 1 - (1 - t)^3 = 3t - 3t^2 + t^3, and for overshoot
    // (s + 3) t - (2s + 3) t^2 + (s + 1) t^3. At t = 1e-10 the mirror form
    // loses everything below 1e-16 absolute.
    let t = 1e-10;
    let s = 1.70158;
    let cubic = Cubic.ease_out(S64::splat(t)).extract::<0>();
    let over = Overshoot::new(S64::splat(s)).ease_out(S64::splat(t)).extract::<0>();
    let (wc, wo) = (3.0 * t - 3.0 * t * t, (s + 3.0) * t - (2.0 * s + 3.0) * t * t);
    assert!(((cubic - wc) / wc).abs() < 4.0 * f64::EPSILON, "cubic {cubic} vs {wc}");
    assert!(((over - wo) / wo).abs() < 4.0 * f64::EPSILON, "overshoot {over} vs {wo}");
}

#[test]
fn overshoot_dip_is_ten_percent() {
    // Minimum of t^2 ((s + 1) t - s) at t = 2s / (3 (s + 1)): -4 s^3 / (27 (s + 1)^2).
    let s: f64 = 1.70158;
    let t = 2.0 * s / (3.0 * (s + 1.0));
    let got = Overshoot::<S64>::default().ease_in(S64::splat(t)).extract::<0>();
    close(got, -4.0 * s.powi(3) / (27.0 * (s + 1.0).powi(2)), "dip");
    assert!((got + 0.1).abs() < 1e-5);
}

#[test]
fn clamped() {
    let k = Clamped(Cubic);
    assert_eq!(k.ease_out(S64::splat(-0.5)).extract::<0>(), 0.0);
    assert_eq!(k.ease_in_out(S64::splat(1.5)).extract::<0>(), 1.0);
    if thermite::features::STRICT_IEEE754 {
        assert!(k.ease_in(S64::splat(f64::NAN)).extract::<0>().is_nan());
    }
    // Unclamped, the cubic runs on past the ends.
    assert_eq!(Cubic.ease_in(S64::splat(2.0)).extract::<0>(), 8.0);
}

#[test]
fn scalar_parameters_match_vector_parameters() {
    // `Overshoot<f64>` (scalar parameters) evaluates at any width. At one lane it
    // must agree bitwise with the same easing stored as a 1-lane vector.
    let k = Overshoot::<S64>::default().unwrap();
    for t in grid() {
        let want = variants(S64::splat(t), Overshoot::<S64>::default());
        assert_eq!(variants(S64::splat(t), k), want);
        assert_eq!(Clamped(k).ease_out_in(S64::splat(t)).extract::<0>(), want[3]);
    }
}

#[test]
fn derivatives_through_dual() {
    // d/dt t^3 = 3t^2, d/dt of the cubic out = 3 (1 - t)^2.
    for t in grid() {
        let x = Dual::<S64, 1>::variable(S64::splat(t), 0);
        let (a, b) = (Cubic.ease_in(x), Cubic.ease_out(x));
        close(a.dual[0].extract::<0>(), 3.0 * t * t, "d in");
        close(b.dual[0].extract::<0>(), 3.0 * (1.0 - t) * (1.0 - t), "d out");
    }
}

// ---- power, sine, circ, expo, elastic, bounce, compat ----

use thermite_curves::easing::compat::{AndroidBounce, EasesBounce, ExpoPenner};
use thermite_curves::easing::{Bounce, Circ, Easing, Elastic, Expo, Pow, Quad, Quart, Quint, Sine};

fn check<K: thermite_curves::easing::Easing<f64, St>, St: IntoVector<S64>>(name: &str, k: K, tol: f64, reference: impl Fn(f64) -> [f64; 4]) {
    for t in grid() {
        let (got, want) = (variants(S64::splat(t), k), reference(t));
        for v in 0..4 {
            assert!(
                (got[v] - want[v]).abs() <= tol * f64::EPSILON,
                "{name} {} at {t}: got {}, want {}",
                NAMES[v],
                got[v],
                want[v]
            );
        }
    }
}

/// easings.net's power forms, and Qt's out-in.
fn power_ref(t: f64, n: f64) -> [f64; 4] {
    let in_out = if t < 0.5 {
        2f64.powf(n - 1.0) * t.powf(n)
    } else {
        1.0 - (-2.0 * t + 2.0).powf(n) / 2.0
    };
    let out_in = if t < 0.5 {
        (1.0 - (1.0 - 2.0 * t).powf(n)) / 2.0
    } else {
        (2.0 * t - 1.0).powf(n) / 2.0 + 0.5
    };
    [t.powf(n), 1.0 - (1.0 - t).powf(n), in_out, out_in]
}

#[test]
fn power_family() {
    check("quad", Quad, 8.0, |t| power_ref(t, 2.0));
    check("quart", Quart, 8.0, |t| power_ref(t, 4.0));
    check("quint", Quint, 8.0, |t| power_ref(t, 5.0));
    for p in [0.5, 1.5, 2.7] {
        check("pow", Pow::new(S64::splat(p)), 16.0, |t| power_ref(t, p));
    }
    // Out is relatively accurate near 0: 1 - (1 - t)^n ~ n t.
    let t = 1e-12;
    let q = Quint.ease_out(S64::splat(t)).extract::<0>();
    assert!((q / (5.0 * t) - 1.0).abs() < 1e-11, "quint out {q}");
    let p = Pow::new(S64::splat(2.7)).ease_out(S64::splat(t)).extract::<0>();
    assert!((p / (2.7 * t) - 1.0).abs() < 1e-11, "pow out {p}");
}

#[test]
fn sine_and_circ() {
    use std::f64::consts::PI;
    check("sine", Sine, 8.0, |t| {
        let out_in = if t < 0.5 {
            (PI * t).sin() / 2.0
        } else {
            1.0 - (PI * t).sin() / 2.0
        };
        [
            1.0 - (PI * t / 2.0).cos(),
            (PI * t / 2.0).sin(),
            -((PI * t).cos() - 1.0) / 2.0,
            out_in,
        ]
    });
    check("circ", Circ, 8.0, |t| {
        let in_out = if t < 0.5 {
            -0.5 * ((1.0 - (2.0 * t).powi(2)).sqrt() - 1.0)
        } else {
            0.5 * ((1.0 - (2.0 * t - 2.0).powi(2)).sqrt() + 1.0)
        };
        let s = (1.0 - (2.0 * t - 1.0).powi(2)).sqrt();
        let out_in = if t < 0.5 { 0.5 * s } else { 1.0 - 0.5 * s };
        [
            1.0 - (1.0 - t * t).sqrt(),
            (1.0 - (t - 1.0).powi(2)).sqrt(),
            in_out,
            out_in,
        ]
    });
    // Relatively accurate near 0: 1 - cos(pi t / 2) ~ pi^2 t^2 / 8, 1 - sqrt(1 - t^2) ~ t^2 / 2.
    let t = 1e-6;
    let s = Sine.ease_in(S64::splat(t)).extract::<0>();
    assert!((s / (PI * PI * t * t / 8.0) - 1.0).abs() < 1e-10, "sine in {s}");
    let c = Circ.ease_in(S64::splat(t)).extract::<0>();
    assert!((c / (t * t / 2.0) - 1.0).abs() < 1e-10, "circ in {c}");
}

fn expo_in(t: f64) -> f64 {
    (2f64.powf(10.0 * t) - 1.0) / 1023.0
}

/// Bevy's out, `(1024 / 1023) (1 - 2^(-10 t))`.
fn expo_out(t: f64) -> f64 {
    1024.0 / 1023.0 * (1.0 - 2f64.powf(-10.0 * t))
}

#[test]
fn expo_normalized() {
    check("expo", Expo::<S64>::default(), 16.0, |t| {
        let in_out = if t < 0.5 {
            expo_in(2.0 * t) / 2.0
        } else {
            (expo_out(2.0 * t - 1.0) + 1.0) / 2.0
        };
        let out_in = if t < 0.5 {
            expo_out(2.0 * t) / 2.0
        } else {
            expo_in(2.0 * t - 1.0) / 2.0 + 0.5
        };
        [expo_in(t), expo_out(t), in_out, out_in]
    });
    let t = 1e-12;
    let o = Expo::<S64>::default().ease_out(S64::splat(t)).extract::<0>();
    let want = 1024.0 / 1023.0 * 10.0 * std::f64::consts::LN_2 * t;
    assert!((o / want - 1.0).abs() < 1e-10, "expo out {o}");
}

#[test]
fn expo_penner_matches_v1_5() {
    // Penner v1.5 with b = 0, c = 1, d = 1, special cases included.
    let in_of = |x: f64| if x == 0.0 { 0.0 } else { 2f64.powf(10.0 * (x - 1.0)) };
    let out_of = |x: f64| if x == 1.0 { 1.0 } else { -(2f64.powf(-10.0 * x)) + 1.0 };
    check("expo penner", ExpoPenner, 16.0, |t| {
        let in_out = if t == 0.0 {
            0.0
        } else if t == 1.0 {
            1.0
        } else if 2.0 * t < 1.0 {
            0.5 * 2f64.powf(10.0 * (2.0 * t - 1.0))
        } else {
            0.5 * (-(2f64.powf(-10.0 * (2.0 * t - 1.0))) + 2.0)
        };
        let out_in = if t < 0.5 {
            out_of(2.0 * t) / 2.0
        } else {
            in_of(2.0 * t - 1.0) / 2.0 + 0.5
        };
        [in_of(t), out_of(t), in_out, out_in]
    });
}

/// Penner's elastic with d3's normalized envelope in place of `2^(10 (t - 1))`.
fn elastic_ref(t: f64, a: f64, p: f64, p_io: f64) -> [f64; 4] {
    use std::f64::consts::PI;
    let a = a.max(1.0);
    let s_of = |p: f64| p / (2.0 * PI) * (1.0 / a).asin();
    let env = |x: f64| (2f64.powf(10.0 * x) - 1.0) / 1023.0;
    let in_of = |t: f64| -(a * env(t) * (((t - 1.0) - s_of(p)) * 2.0 * PI / p).sin());
    let out_of = |t: f64| a * env(1.0 - t) * ((t - s_of(p)) * 2.0 * PI / p).sin() + 1.0;
    let u = 2.0 * t - 1.0;
    let si = s_of(p_io);
    let in_out = if u < 0.0 {
        -0.5 * a * env(1.0 + u) * ((u - si) * 2.0 * PI / p_io).sin()
    } else {
        0.5 * a * env(1.0 - u) * ((u - si) * 2.0 * PI / p_io).sin() + 1.0
    };
    let out_in = if t < 0.5 {
        out_of(2.0 * t) / 2.0
    } else {
        in_of(2.0 * t - 1.0) / 2.0 + 0.5
    };
    [in_of(t), out_of(t), in_out, out_in]
}

#[test]
fn elastic_family() {
    use std::f64::consts::PI;
    check("elastic", Elastic::<S64>::default(), 32.0, |t| elastic_ref(t, 1.0, 0.3, 0.45));
    let k = Elastic::new(S64::splat(1.5), S64::splat(0.4));
    check("elastic a 1.5", k, 32.0, |t| elastic_ref(t, 1.5, 0.4, 0.6));
    // a < 1 is raised to 1.
    let k = Elastic::new(S64::splat(0.5), S64::splat(0.3));
    check("elastic a 0.5", k, 32.0, |t| elastic_ref(t, 1.0, 0.3, 0.45));
    // Within the envelopes' 2^-10-sized difference of Penner's own curve.
    for t in grid().skip(1) {
        let penner = -(2f64.powf(10.0 * (t - 1.0)) * (((t - 1.0) - 0.075) * 2.0 * PI / 0.3).sin());
        let got = Elastic::<S64>::default().ease_in(S64::splat(t)).extract::<0>();
        assert!((got - penner).abs() <= 1.0 / 1023.0, "elastic vs penner at {t}");
    }
}

fn penner_bounce_out(t: f64) -> f64 {
    let (n1, d1) = (7.5625, 2.75);
    if t < 1.0 / d1 {
        n1 * t * t
    } else if t < 2.0 / d1 {
        let t = t - 1.5 / d1;
        n1 * t * t + 0.75
    } else if t < 2.5 / d1 {
        let t = t - 2.25 / d1;
        n1 * t * t + 0.9375
    } else {
        let t = t - 2.625 / d1;
        n1 * t * t + 0.984375
    }
}

#[test]
fn bounce_physical() {
    check("bounce", Bounce::<S64>::default(), 8.0, |t| {
        let in_out = if t < 0.5 {
            (1.0 - penner_bounce_out(1.0 - 2.0 * t)) / 2.0
        } else {
            (1.0 + penner_bounce_out(2.0 * t - 1.0)) / 2.0
        };
        let out_in = if t < 0.5 {
            penner_bounce_out(2.0 * t) / 2.0
        } else {
            1.0 - penner_bounce_out(2.0 - 2.0 * t) / 2.0
        };
        [1.0 - penner_bounce_out(1.0 - t), penner_bounce_out(t), in_out, out_in]
    });
    // A general ball: e = 0.6, 5 rebounds. Rebound j rises e^(2j) off 1 at its
    // midpoint, the arcs meet 1 at their ends, and in mirrors out.
    let (e, n) = (0.6f64, 5);
    let k = Bounce::<S64, 5>::new(S64::splat(e));
    let total = 1.0 + 2.0 * (1..=n).map(|j| e.powi(j)).sum::<f64>();
    let mut start = 1.0 / total;
    for j in 1..=n {
        let w = 2.0 * e.powi(j) / total;
        let mid = k.ease_out(S64::splat(start + w / 2.0)).extract::<0>();
        assert!((1.0 - mid - e.powi(2 * j)).abs() < 1e-13, "rebound {j}: {mid}");
        let end = k.ease_out(S64::splat(start + w)).extract::<0>();
        assert!((end - 1.0).abs() < 1e-13, "arc {j} end: {end}");
        start += w;
    }
    for t in grid() {
        let (i, o) = (
            k.ease_in(S64::splat(t)).extract::<0>(),
            k.ease_out(S64::splat(1.0 - t)).extract::<0>(),
        );
        assert!((i - (1.0 - o)).abs() < 1e-13, "mirror at {t}");
    }
}

fn eases_bounce_out(t: f64) -> f64 {
    let (a, b, c) = (4.0 / 11.0, 8.0 / 11.0, 9.0 / 10.0);
    let (ca, cb, cc) = (4356.0 / 361.0, 35442.0 / 1805.0, 16061.0 / 1805.0);
    let t2 = t * t;
    if t < a {
        7.5625 * t2
    } else if t < b {
        9.075 * t2 - 9.9 * t + 3.4
    } else if t < c {
        ca * t2 - cb * t + cc
    } else {
        10.8 * t * t - 20.52 * t + 10.72
    }
}

fn android_bounce_out(t: f64) -> f64 {
    let b = |t: f64| t * t * 8.0;
    let t = t * 1.1226;
    if t < 0.3535 {
        b(t)
    } else if t < 0.7408 {
        b(t - 0.54719) + 0.7
    } else if t < 0.9644 {
        b(t - 0.8526) + 0.9
    } else {
        b(t - 1.0435) + 0.95
    }
}

fn mirrored_ref(out: fn(f64) -> f64, t: f64) -> [f64; 4] {
    let in_out = if t < 0.5 {
        0.5 * (1.0 - out(1.0 - t * 2.0))
    } else {
        0.5 * out(t * 2.0 - 1.0) + 0.5
    };
    let out_in = if t < 0.5 {
        out(2.0 * t) / 2.0
    } else {
        1.0 - out(2.0 - 2.0 * t) / 2.0
    };
    [1.0 - out(1.0 - t), out(t), in_out, out_in]
}

#[test]
fn compat_bounces() {
    check("eases bounce", EasesBounce, 16.0, |t| {
        mirrored_ref(eases_bounce_out, t)
    });
    check("android bounce", AndroidBounce, 64.0, |t| {
        mirrored_ref(android_bounce_out, t)
    });
}

#[test]
fn endpoints_all_families() {
    fn exact<K: thermite_curves::easing::Easing<f64, St>, St: IntoVector<S64>>(name: &str, k: K) {
        assert_eq!(variants(S64::splat(0.0), k), [0.0; 4], "{name} at 0");
        assert_eq!(variants(S64::splat(1.0), k), [1.0; 4], "{name} at 1");
        let mid = variants(S64::splat(0.5), k);
        assert_eq!([mid[2], mid[3]], [0.5; 2], "{name} at 1/2");
    }
    exact("quad", Quad);
    exact("quint", Quint);
    exact("pow", Pow::new(S64::splat(2.7)));
    exact("circ", Circ);
    exact("expo", Expo::<S64>::default());
    exact("expo penner", ExpoPenner);
    exact("elastic", Elastic::<S64>::default());
    exact("bounce", Bounce::<S64>::default());
    exact("bounce e 0.6", Bounce::<S64, 5>::new(S64::splat(0.6)));
    exact("smoothstep 2", Smoothstep::<2>);
    exact("smoothstep 5", Smoothstep::<5>);
    exact(
        "bezier",
        CubicBezier::new(S64::splat(0.68), S64::splat(-0.55), S64::splat(0.265), S64::splat(1.55)),
    );
}

// ---- smoothstep, steps, cubic bezier, spring ----

use thermite_curves::easing::{CubicBezier, Jump, Smoothstep, Spring, Steps};

/// Bevy's half-curves, composed into in-out (the smoothstep itself) and out-in.
fn smooth_ref(t: f64, in_: fn(f64) -> f64, out: fn(f64) -> f64, s: fn(f64) -> f64) -> [f64; 4] {
    let out_in = if t < 0.5 {
        out(2.0 * t) / 2.0
    } else {
        in_(2.0 * t - 1.0) / 2.0 + 0.5
    };
    [in_(t), out(t), s(t), out_in]
}

#[test]
#[allow(clippy::excessive_precision, reason = "mpmath reference digits kept as computed")]
fn smoothstep_family() {
    check("smoothstep 2", Smoothstep::<2>, 8.0, |t| {
        smooth_ref(
            t,
            |t| 1.5 * t * t - 0.5 * t * t * t,
            |t| 1.5 * t - 0.5 * t * t * t,
            |t| 3.0 * t * t - 2.0 * t * t * t,
        )
    });
    // The expanded reference polynomials cancel near 1 (mpmath: at t = 0.814
    // they are 7 ulp off, ours 2), hence the looser bound.
    check("smoothstep 3", Smoothstep::<3>, 16.0, |t| {
        smooth_ref(
            t,
            |t| 2.5 * t.powi(3) - 1.875 * t.powi(4) + 0.375 * t.powi(5),
            |t| 1.875 * t - 1.25 * t.powi(3) + 0.375 * t.powi(5),
            |t| 6.0 * t.powi(5) - 15.0 * t.powi(4) + 10.0 * t.powi(3),
        )
    });
    // Order 6 out, 2 D(t/2), against mpmath (40 digits, D by quadrature of
    // c (1/4 - y^2)^5), then the start relatively: the slope at 0 is
    // S'(1/2) = 11! / (5!)^2 / 4^5 = 2772 / 1024.
    for (t, want) in [
        (0.004, 0.010827836255543936866),
        (0.15, 0.39123221723979450792),
        (0.5, 0.9313449859619140625),
        (0.9, 0.99998839730988281251),
    ] {
        let got = Smoothstep::<6>.ease_out(S64::splat(t)).extract::<0>();
        assert!(
            (got - want).abs() <= 2.0 * f64::EPSILON * want,
            "order 6 out at {t}: {got} vs {want}"
        );
    }
    let t = 1e-9;
    let got = Smoothstep::<6>.ease_out(S64::splat(t)).extract::<0>();
    assert!(
        (got / (2772.0 / 1024.0 * t) - 1.0).abs() < 1e-14,
        "order 6 out near 0: {got}"
    );
    // Linear at N = 1.
    check("smoothstep 1", Smoothstep::<1>, 2.0, |t| [t; 4]);
}

/// CSS Easing Level 1, step easing: the steps of the before-flag-free algorithm.
fn css_steps(t: f64, n: f64, jump: Jump) -> f64 {
    let mut step = (t * n).floor();
    if matches!(jump, Jump::Start | Jump::Both) {
        step += 1.0;
    }
    let jumps = match jump {
        Jump::Start | Jump::End => n,
        Jump::None => n - 1.0,
        Jump::Both => n + 1.0,
    };
    (step / jumps).clamp(0.0, 1.0)
}

#[test]
fn steps_match_css() {
    for jump in [Jump::Start, Jump::End, Jump::None, Jump::Both] {
        for n in [1.0, 4.0, 5.0] {
            if jump == Jump::None && n == 1.0 {
                continue;
            }
            let k = Steps::new(S64::splat(n), jump);
            check("steps", k, 0.0, |t| {
                let in_ = |t: f64| css_steps(t, n, jump);
                let out = |t: f64| 1.0 - in_(1.0 - t);
                let in_out = if t < 0.5 {
                    in_(2.0 * t) / 2.0
                } else {
                    1.0 - in_(2.0 - 2.0 * t) / 2.0
                };
                let out_in = if t < 0.5 {
                    out(2.0 * t) / 2.0
                } else {
                    1.0 - out(2.0 - 2.0 * t) / 2.0
                };
                [in_(t), out(t), in_out, out_in]
            });
        }
    }
    // The spec's examples: steps(4, jump-end) holds 0.25 on [0.25, 0.5).
    let k = Steps::new(S64::splat(4.0), Jump::End);
    assert_eq!(k.ease_in(S64::splat(0.3)).extract::<0>(), 0.25);
    assert_eq!(k.ease_in(S64::splat(1.0)).extract::<0>(), 1.0);
    let k = Steps::new(S64::splat(4.0), Jump::Start);
    assert_eq!(k.ease_in(S64::splat(0.0)).extract::<0>(), 0.25);
}

/// `y` at `x = t` on the Bezier, by 200 bisection steps on `x(s)`.
fn bezier_ref(t: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let b = |p1: f64, p2: f64, s: f64| 3.0 * p1 * (1.0 - s) * (1.0 - s) * s + 3.0 * p2 * (1.0 - s) * s * s + s * s * s;
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if b(x1, x2, mid) < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    b(y1, y2, 0.5 * (lo + hi))
}

#[test]
fn cubic_bezier_matches_bisection() {
    let cases = [
        (0.25, 0.1, 0.25, 1.0),
        (0.42, 0.0, 1.0, 1.0),
        (0.0, 0.0, 0.58, 1.0),
        (0.42, 0.0, 0.58, 1.0),
        (0.68, -0.55, 0.265, 1.55),
        (0.05, 0.7, 0.1, 1.0),
    ];
    for (x1, y1, x2, y2) in cases {
        let k = CubicBezier::new(S64::splat(x1), S64::splat(y1), S64::splat(x2), S64::splat(y2));
        for t in grid() {
            let got = variants(S64::splat(t), k);
            let in_ = |t: f64| bezier_ref(t, x1, y1, x2, y2);
            let out = |t: f64| bezier_ref(t, 1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1);
            let in_out = if t < 0.5 {
                in_(2.0 * t) / 2.0
            } else {
                1.0 - in_(2.0 - 2.0 * t) / 2.0
            };
            let out_in = if t < 0.5 {
                out(2.0 * t) / 2.0
            } else {
                1.0 - out(2.0 - 2.0 * t) / 2.0
            };
            let want = [in_(t), out(t), in_out, out_in];
            for v in 0..4 {
                // The solve stops at |x(s) - t| <= 2 eps, and y moves by dy/dx times that.
                assert!(
                    (got[v] - want[v]).abs() < 1e-12,
                    "bezier {x1} {y1} {x2} {y2} {} at {t}",
                    NAMES[v]
                );
            }
        }
    }
    // The CSS keywords.
    let ease = CubicBezier::<S64>::css_ease();
    for t in [0.1, 0.5, 0.9] {
        let got = ease.ease_in(S64::splat(t)).extract::<0>();
        assert!((got - bezier_ref(t, 0.25, 0.1, 0.25, 1.0)).abs() < 1e-12, "ease at {t}");
    }
    // Past the ends, along the end tangents: ease starts with slope 0.1 / 0.25.
    assert!((ease.ease_in(S64::splat(-0.5)).extract::<0>() + 0.2).abs() < 1e-15);
    assert_eq!(ease.ease_in(S64::splat(1.5)).extract::<0>(), 1.0);
}

/// The damped oscillator's unit step response in its three regimes.
fn spring_ref(t: f64, zeta: f64, omega: f64) -> f64 {
    if zeta < 1.0 {
        let wd = omega * (1.0 - zeta * zeta).sqrt();
        1.0 - (-zeta * omega * t).exp() * ((wd * t).cos() + zeta / (1.0 - zeta * zeta).sqrt() * (wd * t).sin())
    } else if zeta == 1.0 {
        1.0 - (-omega * t).exp() * (1.0 + omega * t)
    } else {
        let wd = omega * (zeta * zeta - 1.0).sqrt();
        1.0 - (-zeta * omega * t).exp() * ((wd * t).cosh() + zeta / (zeta * zeta - 1.0).sqrt() * (wd * t).sinh())
    }
}

#[test]
fn spring_regimes() {
    for (zeta, omega) in [(0.3, 20.0), (1.0, 12.0), (2.0, 10.0), (0.0, 7.0)] {
        let k = Spring::new(S64::splat(zeta), S64::splat(omega));
        check("spring", k, 64.0, |t| {
            let x = |t: f64| spring_ref(t, zeta, omega);
            let in_ = |t: f64| 1.0 - x(1.0 - t);
            let in_out = if t < 0.5 {
                in_(2.0 * t) / 2.0
            } else {
                1.0 - in_(2.0 - 2.0 * t) / 2.0
            };
            let out_in = if t < 0.5 {
                x(2.0 * t) / 2.0
            } else {
                1.0 - x(2.0 - 2.0 * t) / 2.0
            };
            [in_(t), x(t), in_out, out_in]
        });
    }
    // SwiftUI's example: duration 0.5, bounce 0.3 is stiffness (2 pi / 0.5)^2, zeta 0.7.
    let (a, b) = (
        Spring::from_duration_bounce(S64::splat(0.5), S64::splat(0.3)),
        Spring::new(S64::splat(0.7), S64::splat(4.0 * std::f64::consts::PI)),
    );
    for t in grid() {
        let (x, y) = (
            a.ease_out(S64::splat(t)).extract::<0>(),
            b.ease_out(S64::splat(t)).extract::<0>(),
        );
        assert!((x - y).abs() < 1e-14, "duration/bounce at {t}");
    }
    // A negative bounce is overdamped: 1 / (1 - 0.5) = 2.
    let (a, b) = (
        Spring::from_duration_bounce(S64::splat(0.5), S64::splat(-0.5)),
        Spring::new(S64::splat(2.0), S64::splat(4.0 * std::f64::consts::PI)),
    );
    for t in grid() {
        let (x, y) = (
            a.ease_out(S64::splat(t)).extract::<0>(),
            b.ease_out(S64::splat(t)).extract::<0>(),
        );
        assert!((x - y).abs() < 1e-14, "negative bounce at {t}");
    }
    // Overdamped far out does not overflow.
    let k = Spring::new(S64::splat(50.0), S64::splat(400.0));
    assert!(k.ease_out(S64::splat(1.0)).extract::<0>().is_finite());
}

// ---- wide vectors ----

/// Every family's four variants over `xs`, written family-major to `out`.
#[thermite::dispatch(V, outline)]
fn all_variants<V: thermite_curves::CurveVector<Element = f64> + thermite::math::FloatConsts>(
    xs: &[f64],
    out: &mut [f64],
) {
    #[inline(always)]
    fn put<V: thermite_curves::CurveVector<Element = f64> + thermite::math::FloatConsts, St: IntoVector<V>, K: Easing<f64, St>>(
        k: K,
        t: V,
        out: &mut [f64],
        f: usize,
        n: usize,
        i: usize,
    ) {
        let vs = [k.ease_in(t), k.ease_out(t), k.ease_in_out(t), k.ease_out_in(t)];
        for (v, y) in vs.iter().enumerate() {
            y.copy_to_slice(&mut out[(4 * f + v) * n + i..]);
        }
    }
    let n = xs.len();
    let mut i = 0;
    while i + V::LANES <= n {
        let t = V::from_slice(&xs[i..]);
        put(Cubic, t, out, 0, n, i);
        put(Overshoot::<V>::default(), t, out, 1, n, i);
        put(Pow::new(V::splat(2.7)), t, out, 2, n, i);
        put(Sine, t, out, 3, n, i);
        put(Circ, t, out, 4, n, i);
        put(Expo::<V>::default(), t, out, 5, n, i);
        put(Elastic::<V>::default(), t, out, 6, n, i);
        put(Bounce::<V>::default(), t, out, 7, n, i);
        put(Smoothstep::<3>, t, out, 8, n, i);
        put(Steps::new(V::splat(4.0), Jump::Both), t, out, 9, n, i);
        put(
            CubicBezier::new(V::splat(0.68), V::splat(-0.55), V::splat(0.265), V::splat(1.55)),
            t,
            out,
            10,
            n,
            i,
        );
        put(Spring::new(V::splat(0.3), V::splat(20.0)), t, out, 11, n, i);
        i += V::LANES;
    }
}

#[test]
fn wide_matches_one_lane() {
    const FAMILIES: usize = 12;
    let xs: Vec<f64> = (0..1024).map(|i| i as f64 / 1023.0).collect();
    let mut one = vec![0.0; 4 * FAMILIES * xs.len()];
    all_variants::<S64>(&xs, &mut one);
    let mut wide = vec![0.0; 4 * FAMILIES * xs.len()];
    thermite::dispatch_dyn!(for<S> |xs: &[f64], wide: &mut [f64]| {
        all_variants::<f64xN>(xs, wide);
    });
    // mul_adde fuses on wide backends and not on the 1-lane one, so compare to
    // rounding. Steps compare exactly.
    for (j, (a, b)) in one.iter().zip(&wide).enumerate() {
        let f = j / (4 * xs.len());
        let tol = if f == 9 { 0.0 } else { 64.0 * f64::EPSILON };
        assert!(
            (a - b).abs() <= tol,
            "family {f} variant {} at {}: {a} vs {b}",
            (j / xs.len()) % 4,
            xs[j % xs.len()]
        );
    }
}


#[test]
#[allow(clippy::excessive_precision, reason = "mpmath reference digits kept as computed")]
fn spring_relative_accuracy_near_zero() {
    // mpmath (60 digits) of the closed forms at the binary t, in each regime: tiny t,
    // either side of the series/closed-form switch at omega (1 + 2 zeta) t = 1, and
    // past it. Relative error, so the start (about omega^2 t^2 / 2) is held to ulp.
    type Case = (f64, f64, [(f64, f64); 6]);
    let cases: [Case; 3] = [
        (0.3, 20.0, [
            (1e-8, 1.999999919999995817e-14),
            (1e-4, 1.9991995735957379081e-6),
            (0.03125, 0.16760840034899959894),
            (0.031250003125, 0.16760843084818281638),
            (0.05, 0.38141653828792848973),
            (0.3, 0.88750359877168316785),
        ]),
        (1.0, 12.0, [
            (1e-8, 7.1999994240000262213e-15),
            (1e-4, 7.1942425911707680066e-7),
            (0.027777777777777776, 0.04462491923494766168),
            (0.027777780555555555, 0.044624927196406935876),
            (0.05, 0.12190138224955771876),
            (0.3, 0.87431087674245420721),
        ]),
        (2.0, 10.0, [
            (1e-8, 4.9999993333333960426e-15),
            (1e-4, 4.9933395786695683758e-7),
            (0.02, 0.015534100726789431463),
            (0.020000002000000003, 0.01553410346201798453),
            (0.05, 0.069705205901959343096),
            (0.3, 0.51777535599067646185),
        ]),
    ];
    for (zeta, omega, points) in cases {
        let k = Spring::new(S64::splat(zeta), S64::splat(omega));
        for (t, want) in points {
            let got = k.ease_out(S64::splat(t)).extract::<0>();
            let ulps = (got - want).abs() / (want * f64::EPSILON);
            assert!(ulps <= 8.0, "spring zeta {zeta} at {t}: {got} vs {want} ({ulps} ulp)");
        }
    }
}
