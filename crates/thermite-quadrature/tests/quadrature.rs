//! Quadrature: every rule in both forms on a battery of integrands, the planner's hints,
//! policies, `Dual`, and scratch exhaustion.
//!
//! References are exact integrals at the parameters each element type forms (endpoints and
//! constants rounded), from `tests/quadrature_ref.py` (mpmath, closed forms where they exist).
//! Errors are measured in ulp of the `L1` norm, the scale the tolerance is relative to.
//! Bounds are about twice the worst seen, so tuning the integrators does not trip them. The
//! contract checks (converged flag, the error estimate bounding the true error, the estimate
//! meeting the tolerance) carry the rest.
// Reference values are pasted from mpmath at full width.
#![allow(clippy::excessive_precision)]

use thermite::prelude::*;
use thermite_dual::Dual;
use thermite_quadrature::{
    Auto, DefaultQuadrature, ExpSinh, FastQuadrature, GaussKronrod, Integral, Outcome, Panel, Patterson, Quadrature,
    QuadratureLanes, QuadratureLanesIn, QuadraturePlanner, QuadraturePolicy, QuadraturePolicyParameters, SinhSinh,
    TanhSinh, Tolerance,
};

/// Portable: the scalar backend's one-lane vectors.
type P64 = Vector<f64>;
type P32 = Vector<f32>;

/// The native backend, named at compile time: `dispatch_dyn!` would build every test body
/// once per backend. The x86 arm assumes an AVX2 test machine.
#[cfg(target_arch = "x86_64")]
type Native = thermite::backend::x86_v3::X86V3;
#[cfg(target_arch = "aarch64")]
type Native = thermite::backend::neon::Neon;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
type Native = thermite::backend::scalar::Scalar;

/// Native width: 4 and 8 lanes on AVX2.
type N64 = thermite::simd::f64xN<Native>;
type N32 = thermite::simd::f32xN<Native>;

type Q = DefaultQuadrature;

/// Room for every adaptive run here.
const PANELS: usize = 512;

// ---------------------------------------------------------------------------------------------
// References: `tests/quadrature_ref.py`, (value, L1) in battery order.

const REF_F64: [(f64, f64); 12] = [
    (1.7182818284590453, 1.7182818284590453),   // exp
    (1.0, 1.0),                                 // cos
    (0.5493603067780063, 0.5493603067780063),   // runge
    (0.6666666666666666, 0.6666666666666666),   // sqrt
    (2.0, 2.0),                                 // rsqrt
    (-1.0, 1.0),                                // log
    (0.41768525592055, 0.41768525592055),       // beta_like
    (10.000000000000002, 10.000000000000002),   // pow_m09
    (0.14849550677592205, 0.14849550677592205), // exp_m1_over_x
    (-0.03293438746976206, 0.6337322791969046), // cos30
    (2.999519565323715e-32, 4.0),               // sin_period
    (0.2777777777777778, 0.2777777777777778),   // kink
];

const REF_F32: [(f64, f64); 12] = [
    (1.7182818284590453, 1.7182818284590453),   // exp
    (0.999999999999999, 1.0000000000000009),    // cos
    (0.5493603067780063, 0.5493603067780063),   // runge
    (0.6666666666666666, 0.6666666666666666),   // sqrt
    (2.0, 2.0),                                 // rsqrt
    (-1.0, 1.0),                                // log
    (0.41768526894315505, 0.41768526894315505), // beta_like
    (9.999997615814777, 9.999997615814777),     // pow_m09
    (0.14849550677592205, 0.14849550677592205), // exp_m1_over_x
    (-0.03293438746976206, 0.6337322791969046), // cos30
    (1.528548492715931e-14, 4.000000000000015), // sin_period
    (0.2777777744664087, 0.2777777744664087),   // kink
];

/// `|x - c|^{-1/2}` on `[0, 1]`, `c = 1/3` rounded: `2 sqrt(c) + 2 sqrt(1 - c)`.
const ISQRT_MID_F64: f64 = 2.7876937002347035;
const ISQRT_MID_F32: f64 = 2.787693705274335;

/// `|x - c|` on `[0, 1]` at `c = 0.2, 0.4, 0.6, 0.8` rounded: `c^2/2 + (1 - c)^2/2`.
const KINK_LANES_F64: [f64; 4] = [0.33999999999999997, 0.26, 0.26, 0.34];
const KINK_LANES_F32: [f64; 4] = [
    0.33999999821186067,
    0.25999999880790714,
    0.26000000476837215,
    0.3400000071525575,
];

/// `gammainc(s, 0, 60)`, s = 0.5, 1.5, 2.5, 3.5.
const GAMMA_60: [f64; 4] = [
    1.772453850905516,
    0.886226925452758,
    1.329340388179137,
    3.3233509704478426,
];

// ---------------------------------------------------------------------------------------------
// Checks.

/// What a battery row must show.
#[derive(Clone, Copy, Debug)]
enum Exp {
    /// Converged, within this many ulp of L1.
    Ulp(f64),
    /// Either flag, honest: converged within the tolerance, or not with an estimate bounding
    /// the error. Nested rules converging algebraically sit at the tolerance either side.
    Honest,
    /// Not converged, and the estimate bounds the true error.
    NoConv,
    /// Not converged, and the estimate need not bound the error (nested rules on `x^-0.9`).
    NoConvLoose,
    /// Not run here: f32 tanh-sinh on the kink has its own test, `kink_f32_tanh_sinh`.
    Skip,
}

const U: Exp = Exp::Ulp(4.0);
const U10: Exp = Exp::Ulp(10.0);
const H: Exp = Exp::Honest;
const N: Exp = Exp::NoConv;
const NL: Exp = Exp::NoConvLoose;
const S: Exp = Exp::Skip;

#[derive(Clone, Copy, Debug)]
struct Got {
    value: f64,
    error: f64,
    l1: f64,
    conv: bool,
}

/// Lane 0 of a per-lane result (all lanes ran the same integral).
fn lane<V>(r: Integral<V, V::Mask>) -> Got
where
    V: GenericVector<Element: Into<f64>>,
{
    Got {
        value: r.value.extract::<0>().into(),
        error: r.error.extract::<0>().into(),
        l1: r.l1.extract::<0>().into(),
        conv: r.converged.all(),
    }
}

/// Lane `i` of a per-lane result, `conv` that lane's flag.
fn lane_i<V>(r: &Integral<V, V::Mask>, i: usize) -> Got
where
    V: FloatVector<Element: Into<f64>>,
{
    Got {
        value: r.value.extractv(i).into(),
        error: r.error.extractv(i).into(),
        l1: r.l1.extractv(i).into(),
        conv: r.converged.select(V::ONE, V::ZERO).extractv(i) == V::ONE.extract::<0>(),
    }
}

fn whole<E: Into<f64>>(r: Integral<E, bool>) -> Got {
    Got {
        value: r.value.into(),
        error: r.error.into(),
        l1: r.l1.into(),
        conv: r.converged,
    }
}

/// `eps` and the default tolerance `sqrt(eps)` of an element type.
trait Eps {
    const EPS: f64;
}

impl Eps for f64 {
    const EPS: f64 = f64::EPSILON;
}

impl Eps for f32 {
    const EPS: f64 = f32::EPSILON as f64;
}

/// An `f64` constant rounded to the element type.
trait El: Copy {
    fn of(x: f64) -> Self;
}

impl El for f64 {
    fn of(x: f64) -> f64 {
        x
    }
}

impl El for f32 {
    fn of(x: f64) -> f32 {
        x as f32
    }
}

/// Lane `i` from `vals[i % vals.len()]`, at any lane count: per-lane cases repeat across a wide
/// vector and reduce to the first case on one lane.
fn spread<V: FloatVector<Element: El>>(vals: &[f64]) -> V {
    let v: Vec<V::Element> = (0..V::LANES).map(|i| El::of(vals[i % vals.len()])).collect();
    V::from_slice(&v)
}

/// Checks `got` against `(want, l1)` per `exp`, with `tau` the policy's tolerance.
fn check(what: &str, got: Got, want: (f64, f64), eps: f64, tau: f64, exp: Exp) {
    if let Err(e) = verdict(what, got, want, eps, tau, exp) {
        panic!("{e}");
    }
}

/// [`check`], returning the first failure.
fn verdict(what: &str, got: Got, (want, l1): (f64, f64), eps: f64, tau: f64, exp: Exp) -> Result<(), String> {
    let err = (got.value - want).abs();
    let ulp = err / (l1 * eps);
    // The estimate bounds the error, or the error is at rounding level anyway.
    let honest = err <= got.error || ulp < 2.0;
    let ctx = format!("{what}: {got:?} want {want:e}, err {ulp:.3} ulp of L1");
    let fail = |ok: bool, why: &str| if ok { Ok(()) } else { Err(format!("{ctx}: {why}")) };
    let converged = |got: Got| -> Result<(), String> {
        fail(honest, "estimate below the true error")?;
        fail(
            got.error <= 2.0 * tau * got.l1,
            "converged with the estimate above the tolerance",
        )?;
        // A sanity check: the rules do not refine on `|f|`.
        fail((got.l1 - l1).abs() <= 0.1 * l1, "L1 norm off")
    };
    match exp {
        Exp::Skip => Ok(()),
        Exp::Ulp(n) => {
            fail(got.conv, "not converged")?;
            converged(got)?;
            fail(ulp <= n, &format!("above {n} ulp"))
        }
        Exp::Honest if got.conv => converged(got),
        Exp::Honest | Exp::NoConv => {
            fail(!got.conv, "claims convergence")?;
            fail(honest, "estimate below the true error")
        }
        Exp::NoConvLoose => fail(!got.conv, "claims convergence"),
    }
}

// ---------------------------------------------------------------------------------------------
// The battery.

const NAMES: [&str; 12] = [
    "exp",
    "cos",
    "runge",
    "sqrt",
    "rsqrt",
    "log",
    "beta_like",
    "pow_m09",
    "exp_m1_over_x",
    "cos30",
    "sin_period",
    "kink",
];

/// `(a, b, f)` in battery order, constants formed in the element type.
macro_rules! cases {
    ($V:ty, $E:ty) => {{
        type V = $V;
        let cases: [($E, $E, fn(V) -> V); 12] = [
            (0.0, 1.0, |x| x.exp()),
            (0.0, core::f64::consts::FRAC_PI_2 as $E, |x| x.cos()),
            (-1.0, 1.0, |x| V::ONE / (V::splat(25.0) * x).mul_add(x, V::ONE)),
            (0.0, 1.0, |x| x.sqrt()),
            (0.0, 1.0, |x| V::ONE / x.sqrt()),
            (0.0, 1.0, |x| x.ln()),
            (0.0, 1.0, |x| (V::ONE - x).powi(5) * x.powf(V::splat(-1.0 as $E / 3.0))),
            (0.0, 1.0, |x| x.powf(V::splat(-0.9))),
            (0.0, 1.0, |x| (-(V::ONE / x)).exp()),
            (0.0, 1.0, |x| (x * V::splat(30.0)).cos()),
            (0.0, 2.0 * core::f64::consts::PI as $E, |x| x.sin()),
            (0.0, 1.0, |x| (x - V::splat(1.0 as $E / 3.0)).abs()),
        ];
        cases
    }};
}

/// One test per rule, form and type over the whole battery. `$run` sees `f`, `a`, `b`.
macro_rules! battery {
    ($name:ident, $V:ty, $E:ty, $refs:expr, $exp:expr, |$f:ident, $a:ident, $b:ident| $run:expr) => {
        #[test]
        fn $name() {
            #[allow(dead_code)]
            type V = $V;
            let tau = <$E as Eps>::EPS.sqrt();
            for (i, &(a, b, f)) in cases!($V, $E).iter().enumerate() {
                let ($f, $a, $b) = (f, a, b);
                let got: Got = $run;
                let what = format!("{} {}", stringify!($name), NAMES[i]);
                check(&what, got, $refs[i], <$E as Eps>::EPS, tau, $exp[i]);
            }
        }
    };
}

macro_rules! per_lane {
    ($Rule:ty, $f:expr, $a:expr, $b:expr) => {
        lane(<$Rule as Quadrature>::integrate::<Q, V, _>(
            $f,
            V::splat($a),
            V::splat($b),
        ))
    };
}

macro_rules! lanes {
    ($Rule:ty, $f:expr, $a:expr, $b:expr) => {
        whole(<$Rule as QuadratureLanes>::integrate_lanes::<Q, V, _>($f, $a, $b))
    };
}

macro_rules! lanes_in {
    ($Rule:ty, $f:expr, $a:expr, $b:expr) => {{
        let mut scratch = [Panel::<V>::default(); PANELS];
        whole(<$Rule as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(
            &mut scratch[..],
            $f,
            $a,
            $b,
        ))
    }};
}

// Expectations, from `scripts/quadrature_check.py` on `examples/quadrature_dump.rs`. Order:
// exp cos runge sqrt rsqrt log beta_like pow_m09 exp_m1_over_x cos30 sin_period kink.
const TS_F64: [Exp; 12] = [U, U, U, U, U, U, U, U, U, U, U, N];
const PT_F64: [Exp; 12] = [U, U, U, H, H, H, H, NL, U, U, U, H];
const GK_F64: [Exp; 12] = [U, U, U, H, H, H, H, NL, U, U, U, H];
const AUTO_PER_LANE_F64: [Exp; 12] = [U, U, U, U, U, U, U, U, U, U, U, N];
const AUTO_LANES_F64: [Exp; 12] = [U; 12];

const TS_F32: [Exp; 12] = [U, U, U, U, U, U, U, N, U, U, U, S];
const PT_PER_LANE_F32: [Exp; 12] = [U, U, U, H, H, H, H, NL, U10, U, U, H];
const PT_LANES_F32: [Exp; 12] = [U, U, U, H, H, H, H, NL, U10, U, U, H];
const GK_PER_LANE_F32: [Exp; 12] = [U, U, U, H, H, H, H, NL, U, U, U, H];
const GK_LANES_F32: [Exp; 12] = [U, U, U, H, H, H, H, NL, U, U, U, H];
const AUTO_PER_LANE_F32: [Exp; 12] = [U, U, U, U, U, U, U, N, U, U, U, S];
const AUTO_LANES_F32: [Exp; 12] = [U, U, U, U, U, U, U, N, U, U, U, U10];

battery!(tanh_sinh_per_lane_f64, P64, f64, REF_F64, TS_F64, |f, a, b| per_lane!(
    TanhSinh, f, a, b
));
battery!(tanh_sinh_lanes_f64, P64, f64, REF_F64, TS_F64, |f, a, b| lanes!(
    TanhSinh, f, a, b
));
battery!(patterson_per_lane_f64, P64, f64, REF_F64, PT_F64, |f, a, b| per_lane!(
    Patterson, f, a, b
));
battery!(patterson_lanes_f64, P64, f64, REF_F64, PT_F64, |f, a, b| lanes!(
    Patterson, f, a, b
));
battery!(
    gauss_kronrod_per_lane_f64,
    P64,
    f64,
    REF_F64,
    GK_F64,
    |f, a, b| per_lane!(GaussKronrod, f, a, b)
);
battery!(
    gauss_kronrod_lanes_in_f64,
    P64,
    f64,
    REF_F64,
    GK_F64,
    |f, a, b| lanes_in!(GaussKronrod, f, a, b)
);
battery!(
    auto_per_lane_f64,
    P64,
    f64,
    REF_F64,
    AUTO_PER_LANE_F64,
    |f, a, b| per_lane!(Auto, f, a, b)
);
battery!(
    auto_lanes_in_f64,
    P64,
    f64,
    REF_F64,
    AUTO_LANES_F64,
    |f, a, b| lanes_in!(Auto, f, a, b)
);

battery!(tanh_sinh_per_lane_f32, P32, f32, REF_F32, TS_F32, |f, a, b| per_lane!(
    TanhSinh, f, a, b
));
battery!(tanh_sinh_lanes_f32, P32, f32, REF_F32, TS_F32, |f, a, b| lanes!(
    TanhSinh, f, a, b
));
battery!(
    patterson_per_lane_f32,
    P32,
    f32,
    REF_F32,
    PT_PER_LANE_F32,
    |f, a, b| per_lane!(Patterson, f, a, b)
);
battery!(patterson_lanes_f32, P32, f32, REF_F32, PT_LANES_F32, |f, a, b| lanes!(
    Patterson, f, a, b
));
battery!(
    gauss_kronrod_per_lane_f32,
    P32,
    f32,
    REF_F32,
    GK_PER_LANE_F32,
    |f, a, b| per_lane!(GaussKronrod, f, a, b)
);
battery!(
    gauss_kronrod_lanes_in_f32,
    P32,
    f32,
    REF_F32,
    GK_LANES_F32,
    |f, a, b| lanes_in!(GaussKronrod, f, a, b)
);
battery!(
    auto_per_lane_f32,
    P32,
    f32,
    REF_F32,
    AUTO_PER_LANE_F32,
    |f, a, b| per_lane!(Auto, f, a, b)
);
battery!(
    auto_lanes_in_f32,
    P32,
    f32,
    REF_F32,
    AUTO_LANES_F32,
    |f, a, b| lanes_in!(Auto, f, a, b)
);

// The allocating forms and the free functions.
#[cfg(feature = "alloc")]
mod alloc_forms {
    use super::*;
    use thermite_quadrature::{integrate, integrate_lanes};

    battery!(gauss_kronrod_lanes_f64, P64, f64, REF_F64, GK_F64, |f, a, b| lanes!(
        GaussKronrod,
        f,
        a,
        b
    ));
    battery!(auto_lanes_f64, P64, f64, REF_F64, AUTO_LANES_F64, |f, a, b| lanes!(
        Auto, f, a, b
    ));
    battery!(
        free_integrate_lanes_f64,
        P64,
        f64,
        REF_F64,
        AUTO_LANES_F64,
        |f, a, b| { whole(integrate_lanes::<Q, V, _>(f, a, b)) }
    );
    battery!(
        free_integrate_f64,
        P64,
        f64,
        REF_F64,
        AUTO_PER_LANE_F64,
        |f, a, b| lane(integrate::<Q, V, _>(f, V::splat(a), V::splat(b)))
    );
    battery!(
        gauss_kronrod_lanes_f32,
        P32,
        f32,
        REF_F32,
        GK_LANES_F32,
        |f, a, b| lanes!(GaussKronrod, f, a, b)
    );
    battery!(auto_lanes_f32, P32, f32, REF_F32, AUTO_LANES_F32, |f, a, b| lanes!(
        Auto, f, a, b
    ));

    #[test]
    fn planner_lanes_alloc() {
        let third = 1.0 / 3.0;
        let kink = QuadraturePlanner::new(0.0, 1.0)
            .breakpoint(third)
            .integrate_lanes::<Q, P64, fn(P64) -> P64>(|x| (x - P64::splat(1.0 / 3.0)).abs());
        check(
            "planner alloc kink",
            whole(kink),
            (REF_F64[11].0, REF_F64[11].1),
            f64::EPSILON,
            1.49e-8,
            U,
        );
        let r = QuadraturePlanner::new(0.0, 1.0)
            .singular_point(third)
            .integrate_lanes_with_offset::<Q, P64, _>(isqrt_mid_offset::<P64>(third));
        check(
            "planner alloc isqrt_mid offset",
            whole(r),
            (ISQRT_MID_F64, ISQRT_MID_F64),
            f64::EPSILON,
            1.49e-8,
            U,
        );
    }
}

/// `|x - c|^{-1/2}` with `x - c` the exact offset where the nearer segment end is `c`.
fn isqrt_mid_offset<V: FloatVector>(c: V::Element) -> impl FnMut(V, V, V) -> V + Copy {
    move |x: V, end: V, o: V| {
        let c = V::splat(c);
        V::ONE / end.cmp_eq(c).select(o, x - c).abs().sqrt()
    }
}

/// Per-lane parameters: Gamma(s) truncated at 60, lane `i` at `s = 0.5, 1.5, 2.5, 3.5`
/// (`i mod 4`).
macro_rules! gamma_per_lane {
    ($name:ident, $V:ty, $E:ty) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let s = spread::<V>(&[0.5, 1.5, 2.5, 3.5]);
            let r = <Auto>::integrate::<Q, V, _>(
                |x| (s - V::ONE).mul_add(x.ln(), -x).exp(),
                V::ZERO,
                V::splat(60.0),
            );
            for i in 0..V::LANES {
                let g = GAMMA_60[i % 4];
                check(
                    &format!("gamma lane {i}"),
                    lane_i(&r, i),
                    (g, g),
                    eps,
                    eps.sqrt(),
                    U,
                );
            }
        }
    };
}

gamma_per_lane!(gamma_per_lane_f64, P64, f64);
gamma_per_lane!(gamma_per_lane_f32, P32, f32);
gamma_per_lane!(gamma_per_lane_native_f64, N64, f64);
gamma_per_lane!(gamma_per_lane_native_f32, N32, f32);

/// f32 tanh-sinh (and Auto per lane, which falls to it) on the interior kink: no breakpoint,
/// so tanh-sinh sees a kink it converges on only slowly. Either flag, but honest.
#[test]
fn kink_f32_tanh_sinh() {
    type V = P32;
    let f: fn(V) -> V = |x| (x - V::splat(1.0f32 / 3.0)).abs();
    let (eps, tau) = (f32::EPSILON as f64, 3.46e-4);
    let fails: Vec<String> = [
        ("tanh-sinh per lane", per_lane!(TanhSinh, f, 0.0, 1.0)),
        ("tanh-sinh lanes", lanes!(TanhSinh, f, 0.0, 1.0)),
        ("auto per lane", per_lane!(Auto, f, 0.0, 1.0)),
    ]
    .into_iter()
    .filter_map(|(what, got)| verdict(what, got, REF_F32[11], eps, tau, H).err())
    .collect();
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// QuadraturePlanner.

macro_rules! planner_kink {
    ($name:ident, $V:ty, $E:ty, $ref:expr) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let tau = eps.sqrt();
            let third = 1.0 as $E / 3.0;
            let f: fn(V) -> V = |x| (x - V::splat(1.0 as $E / 3.0)).abs();
            let r = QuadraturePlanner::new(V::ZERO, V::ONE)
                .breakpoint(V::splat(third))
                .integrate::<Q, _>(f);
            check("kink breakpoint per lane", lane(r), $ref, eps, tau, U);
            let mut scratch = [Panel::<V>::default(); PANELS];
            let r = QuadraturePlanner::new(0.0, 1.0)
                .breakpoint(third)
                .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f);
            check("kink breakpoint lanes", whole(r), $ref, eps, tau, U);
        }
    };
}

planner_kink!(planner_kink_f64, P64, f64, REF_F64[11]);
planner_kink!(planner_kink_f32, P32, f32, REF_F32[11]);
planner_kink!(planner_kink_native_f64, N64, f64, REF_F64[11]);
planner_kink!(planner_kink_native_f32, N32, f32, REF_F32[11]);

macro_rules! planner_kink_per_lane {
    ($name:ident, $V:ty, $E:ty, $ref:expr) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let cs = spread::<V>(&[0.2, 0.4, 0.6, 0.8]);
            let r = QuadraturePlanner::new(V::ZERO, V::ONE)
                .breakpoint(cs)
                .integrate::<Q, _>(|x| (x - cs).abs());
            for i in 0..V::LANES {
                let k = $ref[i % 4];
                check(
                    &format!("kink lane {i}"),
                    lane_i(&r, i),
                    (k, k),
                    eps,
                    eps.sqrt(),
                    U,
                );
            }
        }
    };
}

planner_kink_per_lane!(planner_kink_per_lane_f64, P64, f64, KINK_LANES_F64);
planner_kink_per_lane!(planner_kink_per_lane_f32, P32, f32, KINK_LANES_F32);
planner_kink_per_lane!(planner_kink_per_lane_native_f64, N64, f64, KINK_LANES_F64);
planner_kink_per_lane!(planner_kink_per_lane_native_f32, N32, f32, KINK_LANES_F32);

/// `|x - 1/3|^{-1/2}`: the offset form converges. The plain form loses the area within
/// `ulp(c)` of `c` and must say so, and Auto with no hint does not converge either.
macro_rules! planner_singular_point {
    ($name:ident, $V:ty, $E:ty, $ref:expr) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let tau = eps.sqrt();
            let third = 1.0 as $E / 3.0;
            let want = ($ref, $ref);
            let off = isqrt_mid_offset::<V>(third);
            let plain: fn(V) -> V = |x| V::ONE / (x - V::splat(1.0 as $E / 3.0)).abs().sqrt();

            let per = QuadraturePlanner::new(V::ZERO, V::ONE).singular_point(V::splat(third));
            check(
                "offset per lane",
                lane(per.integrate_with_offset::<Q, _>(off)),
                want,
                eps,
                tau,
                U,
            );
            check(
                "plain per lane",
                lane(per.integrate::<Q, _>(plain)),
                want,
                eps,
                tau,
                N,
            );

            let lanes = QuadraturePlanner::new(0.0, 1.0).singular_point(third);
            let mut scratch = [Panel::<V>::default(); PANELS];
            let r = lanes.integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], off);
            check("offset lanes", whole(r), want, eps, tau, U);
            let r = lanes.integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], plain);
            check("plain lanes", whole(r), want, eps, tau, N);

            // A plain breakpoint there, and no hint at all.
            let r = QuadraturePlanner::new(0.0, 1.0)
                .breakpoint(third)
                .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], plain);
            check("plain breakpoint lanes", whole(r), want, eps, tau, N);
            check(
                "auto per lane",
                per_lane!(Auto, plain, 0.0, 1.0),
                want,
                eps,
                tau,
                N,
            );
            check("auto lanes", lanes_in!(Auto, plain, 0.0, 1.0), want, eps, tau, NL);
            // No hint, offset form: the interior-singularity search finds `c` at any width.
            let r =
                QuadraturePlanner::new(0.0, 1.0).integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], off);
            check("auto offset lanes", whole(r), want, eps, tau, U);
        }
    };
}

/// Adaptive Gauss-Kronrod never bisects past `MAX`, whatever the width (at one lane a round's
/// halves take two calls).
#[test]
fn gauss_kronrod_depth_capped() {
    fn at<V: thermite_quadrature::QuadratureVector<Element = f64>>() {
        let f: fn(V) -> V = |x| (x - V::splat(1.0 / 3.0)).abs();
        let mut scratch = [Panel::<V>::default(); PANELS];
        let r =
            <GaussKronrod<15, 3> as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f, 0.0, 1.0);
        assert!(r.levels <= 3, "{} lanes: depth {} past 3", V::LANES, r.levels);
    }
    at::<P64>();
    at::<N64>();
}

planner_singular_point!(planner_singular_point_f64, P64, f64, ISQRT_MID_F64);
planner_singular_point!(planner_singular_point_f32, P32, f32, ISQRT_MID_F32);
planner_singular_point!(planner_singular_point_native_f64, N64, f64, ISQRT_MID_F64);
planner_singular_point!(planner_singular_point_native_f32, N32, f32, ISQRT_MID_F32);

/// `singular_start` on `x^-0.9` and `log x`, and `singular_end` on `log(1 - x)` (exact: -1) in the
/// offset form, `1 - x` taken as `-offset` from `b`.
macro_rules! planner_singular_ends {
    ($name:ident, $V:ty, $E:ty, $refs:expr, $pow_exp:expr) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let tau = eps.sqrt();
            let mut scratch = [Panel::<V>::default(); PANELS];
            let pow = |x: V| x.powf(V::splat(-0.9));
            let log = |x: V| x.ln();
            for (what, f, want, exp) in [
                ("pow_m09", pow as fn(V) -> V, $refs[7], $pow_exp),
                ("log", log as fn(V) -> V, $refs[5], U),
            ] {
                let r = QuadraturePlanner::new(V::ZERO, V::ONE)
                    .singular_start()
                    .integrate::<Q, _>(f);
                check(
                    &format!("{what} singular_start per lane"),
                    lane(r),
                    want,
                    eps,
                    tau,
                    exp,
                );
                let r = QuadraturePlanner::new(0.0, 1.0)
                    .singular_start()
                    .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f);
                check(
                    &format!("{what} singular_start lanes"),
                    whole(r),
                    want,
                    eps,
                    tau,
                    exp,
                );
            }
            let log1m: fn(V, V, V) -> V = |x, end, o| end.cmp_eq(V::ONE).select(-o, V::ONE - x).ln();
            let r = QuadraturePlanner::new(V::ZERO, V::ONE)
                .singular_end()
                .integrate_with_offset::<Q, _>(log1m);
            check("log1m singular_end per lane", lane(r), (-1.0, 1.0), eps, tau, U);
            let r = QuadraturePlanner::new(0.0, 1.0)
                .singular_end()
                .integrate_lanes_in_with_offset::<Q, V, _, _>(&mut scratch[..], log1m);
            check("log1m singular_end lanes", whole(r), (-1.0, 1.0), eps, tau, U);
        }
    };
}

planner_singular_ends!(planner_singular_ends_f64, P64, f64, REF_F64, U);
planner_singular_ends!(planner_singular_ends_f32, P32, f32, REF_F32, N);
planner_singular_ends!(planner_singular_ends_native_f64, N64, f64, REF_F64, U);
planner_singular_ends!(planner_singular_ends_native_f32, N32, f32, REF_F32, N);

/// Lanes-form breakpoints in any order: sorted, repeats merged, those outside `(a, b)`
/// dropped. Two kinks, `|x - 1/4| + |x - 3/4|` on `[0, 1]`: exactly `5/8`.
#[test]
fn planner_unsorted_breakpoints() {
    type V = P64;
    let f: fn(V) -> V = |x| (x - V::splat(0.25)).abs() + (x - V::splat(0.75)).abs();
    let mut scratch = [Panel::<V>::default(); PANELS];
    let r = QuadraturePlanner::new(0.0, 1.0)
        .breakpoint(0.75)
        .breakpoint(1.5)
        .breakpoint(0.25)
        .breakpoint(-0.2)
        .breakpoint(0.75)
        .breakpoint(0.0)
        .breakpoint(1.0)
        .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f);
    check("unsorted", whole(r), (0.625, 0.625), f64::EPSILON, 1.49e-8, U);
    // Seven breakpoints but three segments after sorting: scratch for exactly three panels
    // must be enough to start.
    let mut three = [Panel::<V>::default(); 3];
    let r = QuadraturePlanner::new(0.0, 1.0)
        .breakpoint(0.75)
        .breakpoint(1.5)
        .breakpoint(0.25)
        .breakpoint(-0.2)
        .breakpoint(0.75)
        .breakpoint(0.0)
        .breakpoint(1.0)
        .integrate_lanes_in::<Q, V, _, _>(&mut three[..], f);
    check(
        "unsorted, three panels",
        whole(r),
        (0.625, 0.625),
        f64::EPSILON,
        1.49e-8,
        U,
    );
}

/// `b < a` gives the negated integral.
#[test]
fn reversed_interval() {
    type V = P64;
    let (want, l1) = REF_F64[0];
    let rev = (-want, l1);
    let (eps, tau) = (f64::EPSILON, 1.49e-8);
    let f: fn(V) -> V = |x| x.exp();
    let mut fails = Vec::new();
    fails.extend(verdict("tanh-sinh per lane", per_lane!(TanhSinh, f, 1.0, 0.0), rev, eps, tau, U).err());
    fails.extend(verdict("tanh-sinh lanes", lanes!(TanhSinh, f, 1.0, 0.0), rev, eps, tau, U).err());
    fails.extend(
        verdict(
            "patterson per lane",
            per_lane!(Patterson, f, 1.0, 0.0),
            rev,
            eps,
            tau,
            U,
        )
        .err(),
    );
    fails.extend(verdict("patterson lanes", lanes!(Patterson, f, 1.0, 0.0), rev, eps, tau, U).err());
    fails.extend(
        verdict(
            "gauss-kronrod per lane",
            per_lane!(GaussKronrod, f, 1.0, 0.0),
            rev,
            eps,
            tau,
            U,
        )
        .err(),
    );
    fails.extend(
        verdict(
            "gauss-kronrod lanes",
            lanes_in!(GaussKronrod, f, 1.0, 0.0),
            rev,
            eps,
            tau,
            U,
        )
        .err(),
    );
    fails.extend(verdict("auto per lane", per_lane!(Auto, f, 1.0, 0.0), rev, eps, tau, U).err());
    fails.extend(verdict("auto lanes", lanes_in!(Auto, f, 1.0, 0.0), rev, eps, tau, U).err());

    // Through the planner, with the kink's breakpoint.
    let (want, l1) = REF_F64[11];
    let third = 1.0 / 3.0;
    let kink: fn(V) -> V = |x| (x - V::splat(1.0 / 3.0)).abs();
    let r = QuadraturePlanner::new(V::ONE, V::ZERO)
        .breakpoint(V::splat(third))
        .integrate::<Q, _>(kink);
    fails.extend(verdict("planner per lane", lane(r), (-want, l1), eps, tau, U).err());
    let mut scratch = [Panel::<V>::default(); PANELS];
    let r = QuadraturePlanner::new(1.0, 0.0)
        .breakpoint(third)
        .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], kink);
    fails.extend(verdict("planner lanes", whole(r), (-want, l1), eps, tau, U).err());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// Policies.

/// A custom policy: `1e-6` relative to L1, no squaring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
struct Micro;

impl QuadraturePolicy for Micro {
    const PARAMS: QuadraturePolicyParameters = QuadraturePolicyParameters {
        tolerance: Tolerance::Fraction(1, 1_000_000),
        squared: false,
        ..QuadraturePolicyParameters::DEFAULT
    };
}

/// The default policy bisecting at most three deep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
struct Shallow;

impl QuadraturePolicy for Shallow {
    const PARAMS: QuadraturePolicyParameters = QuadraturePolicyParameters {
        max_depth: 3,
        ..QuadraturePolicyParameters::DEFAULT
    };
}

/// Every rule that converges on the case, under `P` at tolerance `tau`: converged, the
/// estimate within `tau L1` and bounding the true error, which is itself within `tau L1`.
macro_rules! policy_rows {
    ($P:ty, $tau:expr, $what:expr) => {{
        type V = P64;
        let tau: f64 = $tau;
        let cases = cases!(P64, f64);
        let mut scratch = [Panel::<V>::default(); PANELS];
        // exp, runge, sqrt, log, pow_m09, cos30, kink
        for i in [0usize, 2, 3, 5, 7, 9, 11] {
            let (a, b, f) = cases[i];
            let (want, l1) = REF_F64[i];
            let mut rows = vec![
                (
                    "tanh-sinh lanes",
                    whole(<TanhSinh as QuadratureLanes>::integrate_lanes::<$P, V, _>(f, a, b)),
                ),
                (
                    "auto lanes",
                    whole(<Auto as QuadratureLanesIn>::integrate_lanes_in::<$P, V, _, _>(
                        &mut scratch[..],
                        f,
                        a,
                        b,
                    )),
                ),
            ];
            if i != 11 {
                rows.push((
                    "auto per lane",
                    lane(<Auto as Quadrature>::integrate::<$P, V, _>(f, V::splat(a), V::splat(b))),
                ));
            }
            if i != 11 && i != 7 && i != 5 {
                rows.push((
                    "patterson lanes",
                    whole(<Patterson as QuadratureLanes>::integrate_lanes::<$P, V, _>(f, a, b)),
                ));
            }
            for (rule, got) in rows {
                let ctx = format!("{} {rule} {}: {got:?}", $what, NAMES[i]);
                let err = (got.value - want).abs();
                assert!(got.conv, "{ctx}: not converged");
                assert!(got.error <= tau * got.l1 * 1.000001, "{ctx}: estimate above tolerance");
                assert!(
                    err <= got.error || err <= 2.0 * f64::EPSILON * l1,
                    "{ctx}: estimate below error {err:e}"
                );
                assert!(err <= tau * l1, "{ctx}: error {err:e} above tolerance");
            }
        }
    }};
}

#[test]
fn fast_policy() {
    // eps^(1/4) = 2^-13.
    policy_rows!(FastQuadrature, 2f64.powi(-13), "fast");
}

#[test]
fn custom_policy() {
    policy_rows!(Micro, 1e-6, "custom");
}

/// The default policy reaches far below what `FastQuadrature` asks for, on the same rows.
#[test]
fn default_tighter_than_fast() {
    type V = P64;
    let (a, b, f) = cases!(P64, f64)[2];
    let (want, _) = REF_F64[2];
    let fast = <Patterson as QuadratureLanes>::integrate_lanes::<FastQuadrature, V, _>(f, a, b);
    let default = <Patterson as QuadratureLanes>::integrate_lanes::<Q, V, _>(f, a, b);
    assert!(fast.converged && default.converged);
    assert!(default.error < fast.error, "{default:?} vs {fast:?}");
    assert!((default.value - want).abs() <= 4.0 * f64::EPSILON * want);
}

// ---------------------------------------------------------------------------------------------
// Dual: d/ds int_0^1 x^s dx = -1/(s + 1)^2.

/// Lane `i` at `s = 0.5, 1.0, 2.0, 3.5` (`i mod 4`).
macro_rules! dual_parametric_derivative {
    ($name:ident, $V:ty) => {
        #[test]
        fn $name() {
            type W = $V;
            type DD = Dual<W, 1>;
            let s = [0.5, 1.0, 2.0, 3.5];
            let sv = DD::variable(spread::<W>(&s), 0);
            let f = |x: DD| (sv * x.ln()).exp();
            let (a, b) = (DD::constant(W::ZERO), DD::constant(W::ONE));
            for (rule, r) in [
                (
                    "tanh-sinh",
                    <TanhSinh as Quadrature>::integrate::<Q, DD, _>(f, a, b),
                ),
                ("auto", <Auto as Quadrature>::integrate::<Q, DD, _>(f, a, b)),
            ] {
                let (v, d) = (r.value.value(), r.value.gradient()[0]);
                for i in 0..W::LANES {
                    let s = s[i % 4];
                    let (want, dwant) = (1.0 / (s + 1.0), -1.0 / ((s + 1.0) * (s + 1.0)));
                    let (got, dgot) = (v.extractv(i), d.extractv(i));
                    let ctx = format!("{rule} lane {i} s={s}: value {got} vs {want}, d/ds {dgot} vs {dwant}");
                    assert!(
                        r.converged.select(W::ONE, W::ZERO).extractv(i) == 1.0,
                        "{ctx}: not converged"
                    );
                    assert!((got - want).abs() <= 4.0 * f64::EPSILON * want, "{ctx}");
                    // The derivative integrand x^s ln x has the same L1 norm as the derivative.
                    assert!((dgot - dwant).abs() <= 16.0 * f64::EPSILON * dwant.abs(), "{ctx}");
                }
            }
        }
    };
}

dual_parametric_derivative!(dual_parametric_derivative, P64);
dual_parametric_derivative!(dual_parametric_derivative_native, N64);

/// The error measure the integrators use, nested: `Dual<Compensated<V>, N>` is a bag of
/// `2 (N + 1)` plain vectors, but judges its value and each derivative as one compensated
/// number each.
#[test]
fn error_norm_nesting_keeps_overrides() {
    use thermite::math::ErrorNorm;
    use thermite_compensated::Compensated;
    type C = Compensated<P64>;
    type DC = Dual<C, 2>;

    fn component_is_f4<T: ComponentVector<Component = P64>>() -> usize {
        T::COMPONENTS
    }
    assert_eq!(component_is_f4::<DC>(), 6);
    assert_eq!(<DC as ErrorNorm>::ERROR_TERMS, 3);

    let pair = |hi: f64, lo: f64| C {
        value: P64::splat(hi),
        error: P64::splat(lo),
    };
    // A struct literal: `Dual::new` over `Compensated` needs thermite-dual's `compensated`.
    let dc = |re: C, dual: [C; 2]| DC { re, dual };
    let scale = dc(pair(1.0, 0.0), [pair(2.0, 0.0), pair(4.0, 0.0)]);
    let err = dc(pair(1e-9, 1e-30), [pair(1e-9, 1e-30), pair(2e-9, 1e-30)]);
    // Flat, the low words fail against their zero scales, but per number all pass.
    assert!(
        !err.all_components_le(scale.component_mul(DC::splat_components(P64::splat(1e-8))))
            .any()
    );
    assert!(err.within(scale, P64::splat(1e-8)).all());
    assert_eq!(err.error_ratio(scale).extract::<0>(), 1e-9);
    let bad = dc(pair(1e-9, 0.0), [pair(1e-9, 0.0), pair(1.0, 0.0)]);
    assert!(!bad.within(scale, P64::splat(1e-8)).any() && bad.exceeds(scale, P64::splat(1e-8)).all());

    // `Dual<Complex<V>, 1>`: the value and the derivative are each one modulus.
    type Z = thermite_complex::Complex<P64>;
    type DZ = Dual<Z, 1>;
    assert_eq!(component_is_f4::<DZ>(), 4);
    assert_eq!(<DZ as ErrorNorm>::ERROR_TERMS, 2);
    let z = |re: f64, im: f64| Z {
        re: P64::splat(re),
        im: P64::splat(im),
    };
    let scale = DZ {
        re: z(1.0, 0.0),
        dual: [z(0.0, 2.0)],
    };
    let err = DZ {
        re: z(3e-9, 4e-9),
        dual: [z(6e-9, 8e-9)],
    };
    // Flat, each part fails against a zero part of its scale, but as moduli both pass.
    assert!(!err.all_components_le(scale).any());
    assert!(err.within(scale, P64::splat(1e-8)).all());
    assert!((err.error_ratio(scale).extract::<0>() - 5e-9).abs() <= 2.0 * f64::EPSILON * 5e-9);
}

// ---------------------------------------------------------------------------------------------
// Scratch.

/// No room for the first panels: NaN, not converged.
#[test]
fn scratch_too_small() {
    scratch_too_small_at::<P64>();
    scratch_too_small_at::<N64>();
}

fn scratch_too_small_at<V: thermite_quadrature::QuadratureVector<Element = f64>>() {
    let f: fn(V) -> V = |x| x.exp();
    let mut none: [Panel<V>; 0] = [];
    let r = <Auto as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(&mut none[..], f, 0.0, 1.0);
    assert!(r.value.is_nan() && !r.converged, "auto, no scratch: {r:?}");
    // Gauss-Kronrod starts from one panel per lane.
    let mut short = [Panel::<V>::default(); 16];
    let r =
        <GaussKronrod as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(&mut short[..V::LANES - 1], f, 0.0, 1.0);
    assert!(
        r.value.is_nan() && !r.converged,
        "gauss-kronrod, LANES - 1 panels: {r:?}"
    );
    // Three segments, two panels.
    let mut two = [Panel::<V>::default(); 2];
    let r = QuadraturePlanner::new(0.0, 1.0)
        .breakpoint(0.25)
        .breakpoint(0.5)
        .integrate_lanes_in::<Q, V, _, _>(&mut two[..], f);
    assert!(
        r.value.is_nan() && !r.converged,
        "planner, 2 panels for 3 segments: {r:?}"
    );
}

/// Ends a rule does not take: NaN, and the outcome says why.
#[test]
fn invalid_ends_are_reported() {
    type V = P64;
    let f: fn(V) -> V = |x| (-x * x).exp();
    let inf = f64::INFINITY;
    for (a, b) in [(0.0, 1.0), (-inf, inf), (inf, inf)] {
        let r = <ExpSinh>::integrate_lanes::<Q, V, _>(f, a, b);
        assert!(r.value.is_nan() && !r.converged, "exp-sinh [{a}, {b}]: {r:?}");
        assert_eq!(r.outcome, Outcome::InvalidInterval, "exp-sinh [{a}, {b}]");
    }
    for (a, b) in [(0.0, 1.0), (0.0, inf), (inf, inf)] {
        let r = <SinhSinh>::integrate_lanes::<Q, V, _>(f, a, b);
        assert!(r.value.is_nan() && !r.converged, "sinh-sinh [{a}, {b}]: {r:?}");
        assert_eq!(r.outcome, Outcome::InvalidInterval, "sinh-sinh [{a}, {b}]");
    }
    let r = <ExpSinh>::integrate_lanes::<Q, V, _>(f, 0.0, inf);
    assert_eq!(r.outcome, Outcome::Converged);
}

/// The `end` handed to a `_with_offset` integrand is always one of the caller's, also once the
/// run has split at a jump it found itself.
#[test]
fn offsets_are_from_the_callers_ends() {
    offsets_are_from_the_callers_ends_at::<P64>();
    offsets_are_from_the_callers_ends_at::<N64>();
}

fn offsets_are_from_the_callers_ends_at<V: thermite_quadrature::QuadratureVector<Element = f64>>() {
    let third = V::splat(1.0 / 3.0);
    for (a, b) in [(0.0, 1.0), (1.0, 0.0)] {
        let mut scratch = [Panel::<V>::default(); 256];
        let r = <Auto as QuadratureLanesIn>::integrate_lanes_in_with_offset::<Q, V, _, _>(
            &mut scratch[..],
            |x: V, end: V, offset: V| {
                assert!((end.cmp_eq(V::ZERO) | end.cmp_eq(V::ONE)).all(), "a found point reached f");
                assert!((end + offset - x).abs().cmp_le(V::splat(4.0 * f64::EPSILON)).all());
                x.cmp_lt(third).select(V::ONE, V::splat(3.0))
            },
            a,
            b,
        );
        // 1/3 + 3 * 2/3
        let want = (b - a) * 7.0 / 3.0;
        assert!((r.value - want).abs() < 1e-12, "[{a}, {b}]: {r:?}");
    }
}

/// Room to start but not to finish: whatever comes back is honest about it.
#[test]
fn scratch_runs_out() {
    type V = P64;
    let cases = cases!(P64, f64);
    for (i, panels) in [(11usize, 1usize), (11, 2), (11, 4), (7, 2), (3, 2)] {
        let (a, b, f) = cases[i];
        let (want, l1) = REF_F64[i];
        let mut scratch = [Panel::<V>::default(); 8];
        let got = whole(<Auto as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(
            &mut scratch[..panels],
            f,
            a,
            b,
        ));
        let err = (got.value - want).abs();
        let ctx = format!("{} in {panels} panels: {got:?}, err {err:e}", NAMES[i]);
        assert!(got.value.is_finite(), "{ctx}");
        assert!(
            err <= got.error || err <= 2.0 * f64::EPSILON * l1,
            "{ctx}: estimate below error"
        );
        if got.conv {
            assert!(got.error <= 1.49e-8 * got.l1, "{ctx}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The battery at the native width (`N64`, `N32`), through the integrators' own dispatch: the
// one-integral forms spread their nodes over every lane.

mod native {
    use super::*;

    battery!(tanh_sinh_per_lane_f64, N64, f64, REF_F64, TS_F64, |f, a, b| per_lane!(
        TanhSinh, f, a, b
    ));
    battery!(tanh_sinh_lanes_f64, N64, f64, REF_F64, TS_F64, |f, a, b| lanes!(
        TanhSinh, f, a, b
    ));
    battery!(patterson_per_lane_f64, N64, f64, REF_F64, PT_F64, |f, a, b| per_lane!(
        Patterson, f, a, b
    ));
    battery!(patterson_lanes_f64, N64, f64, REF_F64, PT_F64, |f, a, b| lanes!(
        Patterson, f, a, b
    ));
    battery!(
        gauss_kronrod_per_lane_f64,
        N64,
        f64,
        REF_F64,
        GK_F64,
        |f, a, b| per_lane!(GaussKronrod, f, a, b)
    );
    battery!(
        gauss_kronrod_lanes_in_f64,
        N64,
        f64,
        REF_F64,
        GK_F64,
        |f, a, b| lanes_in!(GaussKronrod, f, a, b)
    );
    battery!(
        auto_per_lane_f64,
        N64,
        f64,
        REF_F64,
        AUTO_PER_LANE_F64,
        |f, a, b| per_lane!(Auto, f, a, b)
    );
    battery!(
        auto_lanes_in_f64,
        N64,
        f64,
        REF_F64,
        AUTO_LANES_F64,
        |f, a, b| lanes_in!(Auto, f, a, b)
    );

    battery!(tanh_sinh_per_lane_f32, N32, f32, REF_F32, TS_F32, |f, a, b| per_lane!(
        TanhSinh, f, a, b
    ));
    battery!(tanh_sinh_lanes_f32, N32, f32, REF_F32, TS_F32, |f, a, b| lanes!(
        TanhSinh, f, a, b
    ));
    battery!(
        patterson_per_lane_f32,
        N32,
        f32,
        REF_F32,
        PT_PER_LANE_F32,
        |f, a, b| per_lane!(Patterson, f, a, b)
    );
    battery!(patterson_lanes_f32, N32, f32, REF_F32, PT_LANES_F32, |f, a, b| lanes!(
        Patterson, f, a, b
    ));
    battery!(
        gauss_kronrod_per_lane_f32,
        N32,
        f32,
        REF_F32,
        GK_PER_LANE_F32,
        |f, a, b| per_lane!(GaussKronrod, f, a, b)
    );
    battery!(
        gauss_kronrod_lanes_in_f32,
        N32,
        f32,
        REF_F32,
        GK_LANES_F32,
        |f, a, b| lanes_in!(GaussKronrod, f, a, b)
    );
    battery!(
        auto_per_lane_f32,
        N32,
        f32,
        REF_F32,
        AUTO_PER_LANE_F32,
        |f, a, b| per_lane!(Auto, f, a, b)
    );
    battery!(
        auto_lanes_in_f32,
        N32,
        f32,
        REF_F32,
        AUTO_LANES_F32,
        |f, a, b| lanes_in!(Auto, f, a, b)
    );
}

// ---------------------------------------------------------------------------------------------
// Infinite ends through `Auto` and the planner (closed forms, exact at these binary ends).

macro_rules! infinite_ends {
    ($name:ident, $V:ty, $E:ty) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let tau = eps.sqrt();
            let inf = <$E>::INFINITY;
            let (pi, e) = (core::f64::consts::PI, core::f64::consts::E);
            let mut scratch = [Panel::<V>::default(); PANELS];
            let mut fails = Vec::new();

            // e^{-x} on [0, inf): 1.
            let exp: fn(V) -> V = |x| (-x).exp();
            let r = <Auto>::integrate::<Q, V, _>(exp, V::ZERO, V::splat(inf));
            fails.extend(verdict("auto exp per lane", lane(r), (1.0, 1.0), eps, tau, U).err());
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], exp, 0.0, inf);
            fails.extend(verdict("auto exp lanes", whole(r), (1.0, 1.0), eps, tau, U).err());
            // Reversed: -1.
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], exp, inf, 0.0);
            fails.extend(verdict("auto exp reversed lanes", whole(r), (-1.0, 1.0), eps, tau, U).err());

            // 1/(1 + x^2) on the line: pi.
            let cauchy: fn(V) -> V = |x| V::ONE / x.mul_add(x, V::ONE);
            let r = <Auto>::integrate::<Q, V, _>(cauchy, V::splat(-inf), V::splat(inf));
            fails.extend(verdict("auto cauchy per lane", lane(r), (pi, pi), eps, tau, U).err());
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], cauchy, -inf, inf);
            fails.extend(verdict("auto cauchy lanes", whole(r), (pi, pi), eps, tau, U).err());

            // Mixed lanes: [0, 1], [0, inf), (-inf, inf), (-inf, 0] of 1/(1 + x^2), lane `i`
            // the `i mod 4`th.
            let (finf, want) = (f64::INFINITY, [pi / 4.0, pi / 2.0, pi, pi / 2.0]);
            let a = spread::<V>(&[0.0, 0.0, -finf, -finf]);
            let b = spread::<V>(&[1.0, finf, finf, 0.0]);
            let r = <Auto>::integrate::<Q, V, _>(cauchy, a, b);
            for i in 0..V::LANES {
                let w = want[i % 4];
                fails.extend(
                    verdict(
                        &format!("auto mixed lane {i}"),
                        lane_i(&r, i),
                        (w, w),
                        eps,
                        tau,
                        U,
                    )
                    .err(),
                );
            }

            // |x - 1| e^{-x} on [0, inf), breakpoint at 1: 2/e.
            let kink: fn(V) -> V = |x| (x - V::ONE).abs() * (-x).exp();
            let k = (2.0 / e, 2.0 / e);
            let r = QuadraturePlanner::new(V::ZERO, V::splat(inf))
                .breakpoint(V::ONE)
                .integrate::<Q, _>(kink);
            fails.extend(verdict("planner kink per lane", lane(r), k, eps, tau, U).err());
            let r = QuadraturePlanner::new(0.0, inf)
                .breakpoint(1.0)
                .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], kink);
            fails.extend(verdict("planner kink lanes", whole(r), k, eps, tau, U).err());
            // No hint: the half line is mapped and subdivided, so the kink is found.
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], kink, 0.0, inf);
            fails.extend(verdict("auto half-line kink lanes", whole(r), k, eps, tau, U).err());
            // And learned. |x - 3/2| e^{-x}: the kink maps to t = 3/5, off the bisection grid (a kink
            // at 1 maps to 1/2, a panel end at once, with nothing to learn). Integral 1/2 + 2 e^{-3/2}.
            let kink15: fn(V) -> V = |x| (x - V::splat(1.5)).abs() * (-x).exp();
            let k = (0.5 + 2.0 * (-1.5f64).exp(), 0.5 + 2.0 * (-1.5f64).exp());
            let (r, plan) = QuadraturePlanner::new(0.0, inf).learn_lanes_in::<Q, V, _, _>(&mut scratch[..], kink15);
            fails.extend(verdict("half-line kink learning run", whole(r), k, eps, tau, U).err());
            if !plan
                .breakpoints()
                .iter()
                .any(|p| ((p.x - 1.5) as f64).abs() < 1e-5)
            {
                fails.push(format!("half-line kink not learned: {plan:?}"));
            }
            let r = plan.integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], kink15);
            fails.extend(verdict("half-line kink learned run", whole(r), k, eps, tau, U).err());

            // |x| e^{-x^2} on the line, breakpoint at 0: 1.
            let abs_gauss: fn(V) -> V = |x| x.abs() * (-(x * x)).exp();
            let r = QuadraturePlanner::new(V::splat(-inf), V::splat(inf))
                .breakpoint(V::ZERO)
                .integrate::<Q, _>(abs_gauss);
            fails.extend(verdict("planner line per lane", lane(r), (1.0, 1.0), eps, tau, U).err());
            let r = QuadraturePlanner::new(-inf, inf)
                .breakpoint(0.0)
                .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], abs_gauss);
            fails.extend(verdict("planner line lanes", whole(r), (1.0, 1.0), eps, tau, U).err());

            // x^{-1/2} e^{-x} on [0, inf), singular start: sqrt(pi).
            let gamma_half: fn(V) -> V = |x| (-x).exp() / x.sqrt();
            let g = (pi.sqrt(), pi.sqrt());
            let r = QuadraturePlanner::new(V::ZERO, V::splat(inf))
                .singular_start()
                .integrate::<Q, _>(gamma_half);
            fails.extend(verdict("planner singular start per lane", lane(r), g, eps, tau, U).err());
            let r = QuadraturePlanner::new(0.0, inf)
                .singular_start()
                .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], gamma_half);
            fails.extend(verdict("planner singular start lanes", whole(r), g, eps, tau, U).err());

            assert!(fails.is_empty(), "{}", fails.join("\n"));
        }
    };
}

infinite_ends!(infinite_ends_f64, P64, f64);
infinite_ends!(infinite_ends_f32, P32, f32);
infinite_ends!(infinite_ends_native_f64, N64, f64);
infinite_ends!(infinite_ends_native_f32, N32, f32);

// ---------------------------------------------------------------------------------------------
// Learning: the planner a run returns knows the features the run found.

/// `f`, counting its calls into `calls`.
fn counted<'a, V: 'a>(calls: &'a mut u32, f: fn(V) -> V) -> impl FnMut(V) -> V + 'a {
    move |x| {
        *calls += 1;
        f(x)
    }
}

macro_rules! learning {
    ($name:ident, $V:ty, $E:ty) => {
        #[test]
        fn $name() {
            type V = $V;
            let eps = <$E as Eps>::EPS;
            let tau = eps.sqrt();
            let mut scratch = [Panel::<V>::default(); PANELS];
            let mut fails = Vec::new();

            // A kink at 1/3: learned as a breakpoint, after which the run is cheap.
            let third = 1.0 as $E / 3.0;
            let kink: fn(V) -> V = |x| (x - V::splat(1.0 as $E / 3.0)).abs();
            let want = (5.0 / 18.0, 5.0 / 18.0);
            let (mut first, mut second) = (0u32, 0u32);
            let (r, plan) = QuadraturePlanner::new(0.0, 1.0)
                .learn_lanes_in::<Q, V, _, _>(&mut scratch[..], counted(&mut first, kink));
            fails.extend(verdict("kink learning run", whole(r), want, eps, tau, U10).err());
            let near = plan
                .breakpoints()
                .iter()
                .any(|p| !p.singular && ((p.x - third) as f64).abs() < 1e-6);
            if !near {
                fails.push(format!("kink not learned: {plan:?}"));
            }
            let r = plan.integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], counted(&mut second, kink));
            fails.extend(verdict("kink learned run", whole(r), want, eps, tau, U).err());
            if second >= first {
                fails.push(format!("kink: learned run {second} calls, first {first}"));
            }

            // An endpoint singularity: learned as a singular start.
            let rsqrt: fn(V) -> V = |x| V::ONE / x.sqrt();
            let (mut first, mut second) = (0u32, 0u32);
            let (r, plan) = QuadraturePlanner::new(0.0, 1.0)
                .learn_lanes_in::<Q, V, _, _>(&mut scratch[..], counted(&mut first, rsqrt));
            fails.extend(verdict("rsqrt learning run", whole(r), (2.0, 2.0), eps, tau, U).err());
            if !plan.start().singular {
                fails.push(format!("singular start not learned: {plan:?}"));
            }
            let r = plan.integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], counted(&mut second, rsqrt));
            fails.extend(verdict("rsqrt learned run", whole(r), (2.0, 2.0), eps, tau, U).err());
            if second >= first {
                fails.push(format!("rsqrt: learned run {second} calls, first {first}"));
            }

            // Smooth: nothing to learn.
            let exp: fn(V) -> V = |x| x.exp();
            let (_, plan) = QuadraturePlanner::new(0.0, 1.0).learn_lanes_in::<Q, V, _, _>(&mut scratch[..], exp);
            if plan.segments() != 1 || plan.start().singular || plan.end().singular {
                fails.push(format!("exp learned something: {plan:?}"));
            }

            assert!(fails.is_empty(), "{}", fails.join("\n"));
        }
    };
}

learning!(learning_f64, P64, f64);
learning!(learning_f32, P32, f32);
learning!(learning_native_f64, N64, f64);
learning!(learning_native_f32, N32, f32);

// ---------------------------------------------------------------------------------------------
// Outcomes: each reason from a case that must end there.

macro_rules! outcomes {
    ($name:ident, $V:ty) => {
        #[test]
        fn $name() {
            type V = $V;
            let mut fails = Vec::new();
            let mut expect = |what: &str, got: Outcome, want: Outcome| {
                if got != want {
                    fails.push(format!("{what}: {got:?}, want {want:?}"));
                }
            };
            let exp: fn(V) -> V = |x| x.exp();
            let step: fn(V) -> V = |x| x.cmp_ge(V::splat(1.0 / 3.0)).select(V::ONE, V::ZERO);
            let mut scratch = [Panel::<V>::default(); PANELS];

            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], exp, 0.0, 1.0);
            expect("exp", r.outcome, Outcome::Converged);
            let r = <Auto>::integrate::<Q, V, _>(exp, V::ZERO, V::ONE);
            expect("exp per lane", r.outcome, Outcome::Converged);

            // A step: once bisection has closed in on it a few times, the jump is pinned to
            // adjacent floats and split off, and both sides converge exactly.
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], step, 0.0, 1.0);
            expect("step", r.outcome, Outcome::Converged);
            let s: f64 = V::splat(1.0 / 3.0).extract::<0>().into();
            let eps: f64 = <V as GenericVector>::Element::EPSILON.into();
            let step_value: f64 = r.value.into();
            // Three bisections deep at most: the search never starts, and the depth runs out.
            let r = <Auto>::integrate_lanes_in::<Shallow, V, _, _>(&mut scratch[..], step, 0.0, 1.0);
            expect("step, depth 3", r.outcome, Outcome::MaxDepth);
            // The same with room for 4 panels: the scratch runs out first.
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..4], step, 0.0, 1.0);
            expect("step, 4 panels", r.outcome, Outcome::OutOfScratch);
            // No room for even the first panel.
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..0], exp, 0.0, 1.0);
            expect("no scratch", r.outcome, Outcome::OutOfScratch);

            // 1/x on [0, 1] and [1, inf), |x - 1/3|^-1.5: divergent, so `x |f|` grows toward
            // the singularity (located across lanes) or out along the tail.
            let inv: fn(V) -> V = |x| V::ONE / x;
            let pole: fn(V) -> V = |x| (x - V::splat(1.0 / 3.0)).abs().powf(V::splat(-1.5));
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], inv, 0.0, 1.0);
            expect("1/x", r.outcome, Outcome::ProbablyDivergent);
            let r = <TanhSinh>::integrate::<Q, V, _>(inv, V::ZERO, V::ONE);
            expect("1/x tanh-sinh per lane", r.outcome, Outcome::ProbablyDivergent);
            let r = <ExpSinh>::integrate::<Q, V, _>(inv, V::ONE, V::INFINITY);
            expect("1/x on [1, inf)", r.outcome, Outcome::ProbablyDivergent);
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], pole, 0.0, 1.0);
            expect("|x - 1/3|^-1.5", r.outcome, Outcome::ProbablyDivergent);
            // x^-0.9 converges: whatever stops it, not divergence.
            let near: fn(V) -> V = |x| x.powf(V::splat(-0.9));
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], near, 0.0, 1.0);
            if r.outcome == Outcome::ProbablyDivergent {
                fails.push(format!("x^-0.9: {:?}", r.outcome));
            }
            // 1/(x |ln x|) diverges (as ln |ln x|), though `x |f|` falls toward 0. 1/(x ln^2 x)
            // converges (to 1/ln 2 on [0, 1/2]), however slowly.
            let log1: fn(V) -> V = |x| V::ONE / (x * x.ln().abs());
            let log2: fn(V) -> V = |x| V::ONE / (x * x.ln() * x.ln());
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], log1, 0.0, 0.5);
            if r.outcome != Outcome::ProbablyDivergent {
                fails.push(format!("1/(x |ln x|): {:?}", r.outcome));
            }
            let r = <Auto>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], log2, 0.0, 0.5);
            if r.outcome == Outcome::ProbablyDivergent {
                fails.push(format!("1/(x ln^2 x): {:?}", r.outcome));
            }
            if (step_value - (1.0 - s)).abs() > 8.0 * eps {
                fails.push(format!("step: {step_value}, want {}", 1.0 - s));
            }

            assert!(fails.is_empty(), "{}", fails.join("\n"));
        }
    };
}

outcomes!(outcomes_f64, P64);
outcomes!(outcomes_f32, P32);
outcomes!(outcomes_native_f64, N64);
outcomes!(outcomes_native_f32, N32);

/// An empty interval is 0, converged, whatever `f` does at the point.
#[test]
fn empty_interval() {
    type V = P64;
    let f: fn(V) -> V = |x| V::ONE / (V::ONE - x).sqrt();
    let mut scratch = [Panel::<V>::default(); 8];
    let r = <Auto as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f, 1.0, 1.0);
    assert!(r.converged && r.value == 0.0 && r.error == 0.0, "auto lanes: {r:?}");

    // An unused per-lane breakpoint on the singular end, and one on an infinite end.
    let plan = QuadraturePlanner::new(V::ZERO, V::ONE).breakpoint(V::ONE).singular_end();
    let r = lane(plan.integrate::<Q, _>(f));
    assert!(r.conv && (r.value - 2.0).abs() < 1e-7, "singular end: {r:?}");
    let decay: fn(V) -> V = |x| (-x).exp();
    let r = lane(QuadraturePlanner::new(V::ZERO, V::INFINITY).breakpoint(V::INFINITY).integrate::<Q, _>(decay));
    assert!(r.conv && (r.value - 1.0).abs() < 1e-12, "infinite end: {r:?}");
}

/// The searches run on descending ends too: a box between the first panel's nodes.
#[test]
fn reversed_box() {
    type V = P64;
    let f: fn(V) -> V = |x| (x.cmp_gt(V::splat(0.41)) & x.cmp_lt(V::splat(0.49))).select(V::ONE, V::ZERO);
    let mut scratch = [Panel::<V>::default(); PANELS];
    let r = <Auto as QuadratureLanesIn>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f, 1.0, 0.0);
    assert!((r.value + 0.08).abs() < 1e-7, "{r:?}");
}

/// An integrand that is not finite over a region is never reported as converged.
#[test]
fn undefined_region_is_overflow() {
    type V = P64;
    let f: fn(V) -> V = |x| (x - V::HALF).sqrt();
    let mut scratch = [Panel::<V>::default(); PANELS];
    let r = <GaussKronrod>::integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f, 0.0, 1.0);
    assert!(!r.converged && r.outcome == Outcome::Overflow, "gauss-kronrod lanes: {r:?}");
    let r = <GaussKronrod>::integrate::<Q, V, _>(f, V::ZERO, V::ONE);
    assert!(!r.converged.any() && r.outcome == Outcome::Overflow, "gauss-kronrod: {r:?}");
    let r = QuadraturePlanner::new(0.0, 1.0)
        .singular_start()
        .integrate_lanes_in::<Q, V, _, _>(&mut scratch[..], f);
    assert!(!r.converged && r.outcome == Outcome::Overflow, "tanh-sinh panel: {r:?}");
}

/// Tanh-sinh on `x^-0.9` in f32: the area below the smallest node it can place, `10 d^0.1`, is
/// above the tolerance, so the edge term stops it short: the format, not the level cap.
#[test]
fn outcome_roundoff_f32() {
    type V = P32;
    let f: fn(V) -> V = |x| x.powf(V::splat(-0.9));
    let r = <TanhSinh as QuadratureLanes>::integrate_lanes::<Q, V, _>(f, 0.0, 1.0);
    assert_eq!(r.outcome, Outcome::Roundoff, "{r:?}");
}
