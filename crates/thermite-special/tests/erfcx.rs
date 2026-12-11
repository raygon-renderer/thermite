//! `erfcx(x) = e^{x^2} erfc(x)`, the scaled complementary error function.
//!
//! References are mpmath at 40 digits. The point of the function is the range where
//! `erfc` has already underflowed to zero, so most of these probes are out past that
//! point, where any test written against `erfc` would be comparing zero to zero.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]
#![allow(clippy::excessive_precision)]

use thermite::Vector;
use thermite::math::policy::DefaultPolicy;
use thermite::math::policy::policies::{AveragePrecision, BestPrecision, MediumPrecision, WorstPrecision};
use thermite::prelude::*;
use thermite_special::{SpecialMath, SpecialMathWithPolicy};

include!("common/wide.rs");

type D = Vector<f64>;
type F = Vector<f32>;

#[track_caller]
fn close(name: &str, got: f64, want: f64, tol: f64) {
    let rel = if want == 0.0 {
        got.abs()
    } else {
        ((got - want) / want).abs()
    };
    assert!(
        rel <= tol,
        "{name}: got {got:?}, want {want:?} (rel {rel:e}, tol {tol:e})"
    );
}

/// `(x, erfcx(x))` from mpmath at 40 digits.
const REFS: &[(f64, f64)] = &[
    (0.0, 1.0),
    (0.5, 0.61569034419292587487),
    (1.0, 0.42758357615580700441),
    (2.0, 0.25539567631050574387),
    (3.0, 0.17900115118138995042),
    (5.0, 0.11070463773306862637),
    (10.0, 0.056140992743822585858),
    (26.5, 0.021275046685371105955),
    (27.0, 0.020881607990420940674),
    (50.0, 0.0112815362653237725),
    (100.0, 0.0056416137829894329036),
    (1000.0, 0.0005641893014533876542),
    (1e6, 5.6418958354747419216e-7),
    (1e15, 5.6418958354775628695e-16),
];

/// The negative side, where `erfcx` grows like `e^{x^2}`.
const NEG_REFS: &[(f64, f64)] = &[
    (-0.5, 1.9523604891825570933),
    (-1.0, 5.0089800807622834663),
    (-2.0, 108.94090438997797241),
    (-3.0, 16205.988853999586625),
    (-5.0, 144009798674.66104041),
];

#[test]
fn f64_matches_mpmath() {
    // Best takes N = 40, the top of the ladder (see the ulp tests at the bottom).
    for &(x, want) in REFS.iter().chain(NEG_REFS) {
        let v = D::splat(x);
        close(
            "f64 best",
            v.erfcx_p::<BestPrecision<DefaultPolicy>>().extract::<0>(),
            want,
            1e-12,
        );
        close("f64 default", v.erfcx().extract::<0>(), want, 1e-9);
    }
}

#[test]
fn f64_lower_tiers_stay_within_their_ladder_rung() {
    // The N ladder is 8/16/24/40/40 for Worst/Medium/Average/Best/Reference, with
    // measured normwise errors 3.1e-4, 4.3e-7, 4.2e-10, 8.7e-16, 8.7e-16.
    for &(x, want) in REFS.iter().chain(NEG_REFS) {
        let v = D::splat(x);
        close(
            "f64 worst",
            v.erfcx_p::<WorstPrecision<DefaultPolicy>>().extract::<0>(),
            want,
            1e-3,
        );
        close(
            "f64 medium",
            v.erfcx_p::<MediumPrecision<DefaultPolicy>>().extract::<0>(),
            want,
            2e-6,
        );
        close(
            "f64 average",
            v.erfcx_p::<AveragePrecision<DefaultPolicy>>().extract::<0>(),
            want,
            1e-8,
        );
    }
}

#[test]
fn f32_matches_mpmath() {
    // f32 clamps the ladder at N = 16 (4.3e-7), about 3.6 f32 ulp.
    for &(x, want) in REFS.iter().chain(NEG_REFS) {
        // Below about -9.3 the reflection's e^{x^2} overflows f32. The positive side
        // has no such limit (there is no exp on it), so 1e15 stays in.
        if x < -9.0 {
            continue;
        }
        let got = F::splat(x as f32).erfcx().extract::<0>();
        close("f32", got as f64, want, 1e-6);
    }
}

/// The whole reason the function exists.
#[test]
fn reaches_where_erfc_has_already_underflowed() {
    // f64: erfc underflows to exactly zero here, but erfcx is an ordinary number.
    let x = 30.0_f64;
    assert_eq!(
        D::splat(x).erfc().extract::<0>(),
        0.0,
        "precondition: erfc is expected to underflow"
    );

    let cx = D::splat(x).erfcx().extract::<0>();
    close("erfcx at 30", cx, 0.018795888861416751497, 1e-9);

    // And it is still the tail: erfc(x) = e^{-x^2} erfcx(x), recovered in the log domain.
    let ln_erfc = -x * x + cx.ln();
    close("ln erfc(30)", ln_erfc, -903.97411711064387808, 1e-12);

    // f32 underflows far earlier, at x ~ 9.3.
    let xf = 12.0_f32;
    assert_eq!(
        F::splat(xf).erfc().extract::<0>(),
        0.0,
        "precondition: f32 erfc underflows"
    );
    close(
        "f32 erfcx at 12",
        F::splat(xf).erfcx().extract::<0>() as f64,
        0.04685422101489376262,
        1e-6,
    );
}

#[test]
fn matches_the_defining_identity_where_both_are_representable() {
    // erfcx(x) == exp(x^2) * erfc(x) wherever the right side does not overflow or
    // underflow, which is the range the naive form would have covered.
    for &x in &[-3.0_f64, -1.0, -0.25, 0.0, 0.25, 1.0, 3.0, 5.0, 10.0, 20.0] {
        let v = D::splat(x);
        let naive = (x * x).exp() * v.erfc_p::<BestPrecision<DefaultPolicy>>().extract::<0>();
        close(
            "identity",
            v.erfcx_p::<BestPrecision<DefaultPolicy>>().extract::<0>(),
            naive,
            1e-12,
        );
    }
}

#[test]
fn asymptotic_tail_and_special_values() {
    // erfcx(x) -> 1/(x sqrt(pi)) as x -> +inf.
    const FRAC_1_SQRT_PI: f64 = 0.5641895835477562869;
    for &x in &[1e8_f64, 1e12, 1e15] {
        close(
            "asymptote",
            D::splat(x).erfcx().extract::<0>(),
            FRAC_1_SQRT_PI / x,
            1e-9,
        );
    }

    // erfcx(0) = 1, to the accuracy of the tier: the default is N = 24 (4.2e-10), so
    // this is not bit-exact there, only at the top of the ladder.
    close("erfcx(0)", D::splat(0.0).erfcx().extract::<0>(), 1.0, 1e-9);
    close(
        "erfcx(0) best",
        D::splat(0.0).erfcx_p::<BestPrecision<DefaultPolicy>>().extract::<0>(),
        1.0,
        1e-12,
    );

    assert_eq!(D::splat(f64::INFINITY).erfcx().extract::<0>(), 0.0);
    assert_eq!(D::splat(f64::NEG_INFINITY).erfcx().extract::<0>(), f64::INFINITY);
    assert!(D::splat(f64::NAN).erfcx().extract::<0>().is_nan());

    // Overflows to the left, which is the true behaviour: erfcx ~ 2 e^{x^2} there.
    assert_eq!(D::splat(-30.0).erfcx().extract::<0>(), f64::INFINITY);
}

/// `(x, erfcx(x))` from mpmath at 50 digits, across the whole negative side up to
/// the overflow point. Generic mantissas on purpose: a half-integer `x` has an exact
/// `x * x`, so a table of half-integers sees nothing. The positive side is a reciprocal and a Horner.
/// Every transcendental the function has lives here, in the reflection's `e^{x^2}`.
const NEG_ULP_REFS: &[(f64, f64)] = &[
    (-26.6, 3.8943377196055849981e+307),
    (-26.55, 2.7308385532150414788e+306),
    (-25.97076, 1.6754636130744702587e+293),
    (-25.214287, 2.5598033332015089919e+276),
    (-22.849414, 1.1074401870579357658e+227),
    (-22.011581, 5.2591834201010791585e+210),
    (-21.727349, 2.0978178482343178972e+205),
    (-21.151056, 3.8915559112702783231e+194),
    (-18.623352, 8.4538583562132181439e+150),
    (-18.130599, 1.1526907376173256164e+143),
    (-17.349764, 1.0712335704784228191e+131),
    (-17.031207, 1.8765544203515757175e+126),
    (-16.72698, 6.5026569094275752887e+121),
    (-15.617389, 1.6853386123712568874e+106),
    (-15.512404, 6.4171581786048076877e+104),
    (-15.393228, 1.6134114691149273136e+103),
    (-14.615228, 1.1707247764819206124e+93),
    (-14.300873, 1.3205422744556320256e+89),
    (-13.547047, 1.008861191201545394e+80),
    (-12.109386, 9.6553833405634375433e+63),
    (-11.591611, 4.5206571128479376114e+58),
    (-11.431196, 1.1252878508108623478e+57),
    (-11.349759, 1.760171646956373367e+56),
    (-10.612033, 1.6188597071738206889e+49),
    (-9.968535, 2.8681815653576667539e+43),
    (-9.790756, 8.5511127385488208811e+41),
    (-8.681568, 1.0805412255520429054e+33),
    (-8.4249, 1.3390351372075235473e+31),
    (-8.274768, 1.0913111295986814732e+30),
    (-8.043825, 2.5190584666211272874e+28),
    (-7.774646, 3.564611914421434671e+26),
    (-6.015833, 10429282446165705.324),
    (-5.557906, 52062512991695.253262),
    (-4.889249, 48165217292.196499298),
    (-4.097503, 39140880.355214068173),
    (-3.92276, 9637701.2988977817021),
    (-3.380752, 183988.84217398407527),
    (-3.221494, 64290.564926903786329),
    (-2.503895, 1056.2055097780682671),
    (-2.019562, 117.8757490303961777),
    (-1.951169, 89.775112876226386483),
    (-1.763908, 44.620467544570674943),
    (-1.679431, 33.275594943222075533),
    (-1.636972, 28.860253530342674811),
    (-1.334441, 11.517484495387137129),
    (-1.093635, 6.2106815125030175703),
    (-0.1234567, 1.1560884306429336108),
];

/// The negative side in ulps at `Best`. `erfcx` has no zero, so plain ulps of the
/// value are the right measure everywhere.
///
/// Contract: single digits. The Weideman table floors at ~1.2 ulp, `exp` at `Best`
/// is about an ulp, and the reflection `2e^{x^2} - erfcx(|x|)` does not cancel for
/// `x < -0.25`. What can break it is `x * x` rounding before the `exp`: a relative
/// `eps` on `x^2` becomes `x^2 * eps` on `e^{x^2}`, i.e. `x^2` ulps, up to 676 at the
/// overflow edge.
#[test]
fn f64_negative_side_in_ulps() {
    let mut worst = (0.0f64, 0.0f64);
    for &(x, want) in NEG_ULP_REFS {
        let got = D::splat(x).erfcx_p::<BestPrecision<DefaultPolicy>>().extract::<0>();
        let ulps = (got - want).abs() / (want * f64::EPSILON);
        println!("erfcx({x:>6}) = {got:.17e}  {ulps:8.2} ulp");
        if ulps > worst.0 {
            worst = (ulps, x);
        }
    }
    println!("erfcx f64 negative side, worst {:.2} ulp at x = {}", worst.0, worst.1);
    assert!(worst.0 < 8.0, "erfcx f64 (Best): {:.2} ulp at x = {}", worst.0, worst.1);
}

/// `(x, erfcx(x))` from mpmath at 50 digits on the positive side, log-spaced with
/// generic mantissas, plus the origin and the far tail.
const POS_ULP_REFS: &[(f64, f64)] = &[
    (0.0, 1.0),
    (0.001, 0.9988726200811514086),
    (0.011285, 0.98739251927223463979),
    (0.012744, 0.98578080154549987109),
    (0.014015, 0.98438013450355823654),
    (0.01616, 0.98202339743793037611),
    (0.020766, 0.97699266048721188403),
    (0.021352, 0.97635553569544504663),
    (0.035582, 0.96108298715126541595),
    (0.044291, 0.95192116532274650705),
    (0.046316, 0.94981066004686056589),
    (0.070275, 0.92539235240936112887),
    (0.094096, 0.90208845357773606384),
    (0.11532, 0.88210301798866553589),
    (0.348224, 0.70262974309126066639),
    (0.383114, 0.68090518781252258209),
    (0.398708, 0.67155305013320013868),
    (0.420504, 0.65883468721427754392),
    (0.426359, 0.65548645000644568396),
    (0.561314, 0.58555679586473183716),
    (0.599024, 0.56824128812294782212),
    (0.618985, 0.55942494286601109954),
    (0.656046, 0.54366203551639105944),
    (0.706862, 0.52325170199097568765),
    (0.910339, 0.45338068100489556877),
    (1.137226, 0.39280657757234344614),
    (1.427149, 0.33392278367455117401),
    (1.601731, 0.30569470343508107745),
    (1.741891, 0.28603800061563346405),
    (1.944146, 0.26149384457501460745),
    (2.082444, 0.24686666350842561174),
    (2.67322, 0.19863670946419326165),
    (3.001468, 0.17892136692073515444),
    (5.962372, 0.093346697811913613477),
    (6.819552, 0.081868969925611697171),
    (8.724779, 0.064248558953355616457),
    (8.881676, 0.063127663653678057931),
    (17.168685, 0.03280608811061570739),
    (23.804126, 0.023680476852512440486),
    (27.0, 0.020881607990420940674),
    (27.395358, 0.020580656741769606047),
    (30.543637, 0.018461707362631134063),
    (31.031066, 0.018172017783854360792),
    (100.0, 0.0056416137829894329036),
    (1000000.0, 5.6418958354747419216e-7),
];

fn worst_ulps(f: impl Fn(f64) -> f64, refs: &[(f64, f64)]) -> (f64, f64) {
    let mut worst = (0.0f64, 0.0f64);
    for &(x, want) in refs {
        let ulps = (f(x) - want).abs() / (want * f64::EPSILON);
        if ulps > worst.0 {
            worst = (ulps, x);
        }
    }
    worst
}

/// The positive side at the two top rungs of the ladder, in ulps.
///
/// The table doc says the `N = 40` rung floors at 1.22 ulp on the real axis, so the
/// contract at both `Best` and `Reference` is a few ulps. The `N = 32` rung measures
/// 138 ulp at the origin against this table: at these tiers the rung, not the fit, sets
/// the error.
#[test]
fn f64_positive_side_in_ulps_per_ladder_rung() {
    let best = worst_ulps(
        |x| D::splat(x).erfcx_p::<BestPrecision<DefaultPolicy>>().extract::<0>(),
        POS_ULP_REFS,
    );
    let reference = worst_ulps(
        |x| {
            D::splat(x)
                .erfcx_p::<thermite::math::policy::policies::Reference>()
                .extract::<0>()
        },
        POS_ULP_REFS,
    );
    println!(
        "erfcx f64 positive side: Best worst {:.2} ulp at x = {}; Reference worst {:.2} ulp at x = {}",
        best.0, best.1, reference.0, reference.1
    );
    assert!(best.0 < 4.0, "erfcx f64 (Best): {:.2} ulp at x = {}", best.0, best.1);
    assert!(
        reference.0 < 4.0,
        "erfcx f64 (Reference): {:.2} ulp at x = {}",
        reference.0,
        reference.1
    );
}

/// A wide backend, with lanes on both sides of the sign branch in one call.
#[test]
fn wide_backend_agrees_with_scalar() {
    use thermite::simd::Simd;
    type W = Vector<<Wide as Simd>::f64x4>;

    let xs = [-2.0, 0.5, 27.0, 1e6];
    let got = W::from_slice(&xs).erfcx().into_array();

    for (i, &x) in xs.iter().enumerate() {
        close("wide", got.as_slice()[i], D::splat(x).erfcx().extract::<0>(), 1e-15);
    }
}
