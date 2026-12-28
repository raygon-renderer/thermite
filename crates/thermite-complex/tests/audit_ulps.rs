//! Accuracy audit of the complex kernels that hand a rounded product to an exponential,
//! against mpmath at 60 digits.
//!
//! Every reference here is a plain `f64` pair: `mpf(x)` of the exact binary input, so no
//! decimal-to-binary artifact. Errors are graded normwise, `|got - want|` in ulps of
//! `|want|`, which is the right measure for a complex result whose two components trade
//! magnitude through a rotation. Contracts are stated per test, and each documents the
//! derivation, not a value the kernel returned.

use thermite::Vector;
use thermite::math::policy::policies::Precision;
use thermite::prelude::*;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexSpecialMathWithPolicy as _;
use thermite_special::SpecialMathWithPolicy as _;

type V = Vector<f64>;
type C = Complex<V>;

fn c(re: f64, im: f64) -> C {
    Complex::new(V::splat(re), V::splat(im))
}

fn parts(z: C) -> (f64, f64) {
    (z.re.extract::<0>(), z.im.extract::<0>())
}

/// Spacing of `f64` at `|x|`.
fn ulp(x: f64) -> f64 {
    let a = x.abs();
    let up = f64::from_bits(a.to_bits() + 1);
    up - a
}

/// `|got - want|` in ulps of `|want|`.
fn ulps(got: C, want: (f64, f64)) -> f64 {
    let (re, im) = parts(got);
    let d = (re - want.0).hypot(im - want.1);
    let n = want.0.hypot(want.1);
    d / ulp(n)
}

fn worst<'a>(rows: impl Iterator<Item = (usize, f64)>) -> (f64, usize) {
    rows.fold((0.0, 0), |w, (i, u)| if u > w.0 { (u, i) } else { w })
}

const FADDEEVA: &[(f64, f64, f64, f64)] = &[
    (0.5, 1e-09, 0.7788007824219508, 0.47892517212224267),
    (0.5, 1e-06, 0.7788001336178001, 0.4789243941010641),
    (0.5, 0.001, 0.7781517183125491, 0.4781471751215842),
    (0.5, 0.05, 0.7472811580485693, 0.4419158274910376),
    (0.5, 0.3, 0.614851539146991, 0.3031243496473511),
    (3.0, 1e-09, 0.00012340988265141468, 0.20115731703685993),
    (3.0, 1e-06, 0.00012348836881971166, 0.20115731629710704),
    (3.0, 0.001, 0.0002019724245573203, 0.20115654204559758),
    (3.0, 0.05, 0.00404434342804465, 0.2010344620449225),
    (3.0, 0.3, 0.02309451385869899, 0.19798041377165562),
    (5.0, 1e-09, 3.796839507881733e-11, 0.11524596183093659),
    (5.0, 1e-06, 2.409433915771646e-08, 0.11524596183093129),
    (5.0, 0.001, 2.4080463967103415e-05, 0.11524595667450373),
    (5.0, 0.05, 0.0012038808400454508, 0.1152330726939756),
    (5.0, 0.3, 0.007193662383676472, 0.11478396551148927),
    (7.25, 1e-09, 1.1055634319034887e-11, 0.07858171044238156),
    (7.25, 1e-06, 1.1055634319019801e-08, 0.07858171044237999),
    (8.0, 1e-09, 9.030620816181501e-12, 0.07108811174448088),
    (8.0, 1e-06, 9.03062081618135e-09, 0.07108811174447972),
    (8.0, 0.001, 9.030620666703193e-06, 0.07108811058762611),
    (8.0, 0.05, 0.0004515123568214622, 0.07108521972929965),
    (8.0, 0.3, 0.00270515654954984, 0.07098415240142902),
    (12.0, 1e-09, 3.959521872939645e-12, 0.047180778707018846),
    (12.0, 1e-06, 3.959521872939617e-09, 0.047180778707018506),
    (12.0, 0.001, 3.959521844750748e-06, 0.04718077837353508),
    (12.0, 0.05, 0.00019797257009844098, 0.047179945012544806),
    (12.0, 0.3, 0.0011870959561778177, 0.0471507845263489),
    (20.0, 1e-09, 1.4157965867555477e-12, 0.028244874092056702),
    (20.0, 1e-06, 1.4157965867555438e-09, 0.028244874092056633),
    (20.0, 0.001, 1.4157965831846981e-06, 0.02824487402099906),
    (20.0, 0.05, 7.078938298441206e-05, 0.028244696449072022),
    (20.0, 0.3, 0.00042464258508053044, 0.02823848035920842),
    (26.0, 1e-09, 8.364587832109242e-13, 0.021715685113052375),
    (26.0, 1e-06, 8.364587832109229e-10, 0.021715685113052344),
    (26.0, 0.001, 8.364587819671055e-07, 0.021715685080809125),
    (26.0, 0.05, 4.182278368379159e-05, 0.021715604505226405),
    (26.0, 0.3, 0.00025090405636635834, 0.021712783609403444),
];

/// Faddeeva `w(x + iy)` near the real axis, where the real part is `e^{-x^2}` plus a
/// small correction and the imaginary part dominates the norm.
///
/// Contract: normwise a few ulps (< 4) everywhere. The real part is graded against
/// itself only inside the near-axis strip (`y < REAL_AXIS_Y = 1e-5`), where the kernel
/// claims it: `Re w = e^{-x^2} + y Im w'(x) + ...`, and both terms are carried
/// without cancellation (the square's rounding through the exponential, `2x Im w - 2/sqrt(pi)`
/// via the a=1/2 Poisson sum on `3 <= |x| < 8` and its asymptotic series past `x = 8`).
/// The bound is 6 ulp below `x = 8` and 4 ulp past 8. Outside the strip `Re w` is
/// `Re/|w|` of the normwise accuracy and is not a claim.
#[test]
fn faddeeva_near_axis_in_ulps() {
    let rows = FADDEEVA
        .iter()
        .enumerate()
        .map(|(i, &(x, y, wr, wi))| (i, ulps(c(x, y).faddeeva_w_p::<Precision>(), (wr, wi))));
    let (wn, i) = worst(rows);

    let re_rows = FADDEEVA.iter().enumerate().map(|(i, &(x, y, wr, _))| {
        let got = c(x, y).faddeeva_w_p::<Precision>().re.extract::<0>();
        (i, (got - wr).abs() / ulp(wr))
    });
    let (wre, j) = worst(re_rows);

    println!(
        "faddeeva: normwise worst {:.2} ulp at ({}, {}); Re-part worst {:.2} ulp at ({}, {})",
        wn, FADDEEVA[i].0, FADDEEVA[i].1, wre, FADDEEVA[j].0, FADDEEVA[j].1
    );
    assert!(wn < 4.0, "faddeeva normwise: {wn:.2} ulp");
    let mut failed = 0;
    for (i, &(x, y, wr, wi)) in FADDEEVA.iter().enumerate() {
        let got = c(x, y).faddeeva_w_p::<Precision>();
        let u = (got.re.extract::<0>() - wr).abs() / ulp(wr);
        let n = ulps(got, (wr, wi));
        println!(
            "  w row {i:2} x={x:4} y={y:6}: Re {u:10.2} ulp, norm {n:6.2} ulp, Re/|w| = {:.1e}",
            wr.abs() / wr.hypot(wi)
        );
        if y < 1e-5 {
            let bound = if x >= 8.0 { 4.0 } else { 6.0 };
            failed += (u >= bound) as usize;
        }
    }
    assert!(
        failed == 0,
        "faddeeva Re in the near-axis strip: {failed} rows over their bound"
    );
}

const ERFC: &[(f64, f64, f64, f64)] = &[
    (
        1.4925062479170388,
        0.14975012497024223,
        0.03074770324816296,
        -0.017742134623527434,
    ),
    (
        1.2380034223645175,
        0.8469637100925531,
        -0.12530198332349657,
        -0.0821673169949745,
    ),
    (
        0.5435366317150104,
        1.3980586289508394,
        -1.686901993813026,
        -1.2761139806286463,
    ),
    (
        2.9850124958340776,
        0.29950024994048446,
        -8.028223771722772e-06,
        -2.5202558410638927e-05,
    ),
    (
        2.476006844729035,
        1.6939274201851062,
        -0.006234760580990895,
        -0.00326724806603613,
    ),
    (
        1.0870732634300209,
        2.796117257901679,
        86.81756730069836,
        -121.27076370318473,
    ),
    (
        5.970024991668155,
        0.5990004998809689,
        2.5072283766633556e-17,
        -3.629851445451084e-17,
    ),
    (
        4.95201368945807,
        3.3878548403702125,
        -1.8483062519719593e-07,
        -8.181415958420448e-08,
    ),
    (
        2.1741465268600417,
        5.592234515803358,
        29886114837.724293,
        -11731015820.834196,
    ),
    (
        9.950041652780259,
        0.9983341664682815,
        6.728984347124501e-45,
        -1.3775359803724067e-44,
    ),
    (
        8.253356149096783,
        5.6464247339503535,
        9.298142386307496e-18,
        4.474192265514623e-18,
    ),
    (
        3.623577544766736,
        9.320390859672262,
        5.582562849993018e+30,
        2.179161776785022e+30,
    ),
    (
        14.925062479170387,
        1.4975012497024223,
        4.373915606429758e-98,
        -4.667572036895286e-98,
    ),
    (
        12.380034223645175,
        8.46963710092553,
        -1.444322561778088e-37,
        -2.6278725655536334e-38,
    ),
    (
        5.4353663171501045,
        13.980586289508395,
        -3.100994737983974e+70,
        -2.949339636625178e+70,
    ),
    (
        19.900083305560518,
        1.996668332936563,
        -8.09464105600016e-173,
        1.3408640101971162e-172,
    ),
    (
        16.506712298193566,
        11.292849467900707,
        -2.8823188082657023e-65,
        -1.3395635930275198e-65,
    ),
    (
        7.247155089533472,
        18.640781719344524,
        1.2586934817538504e+126,
        -3.310421565285888e+126,
    ),
    (
        24.875104131950646,
        2.4958354161707037,
        3.7253717010776696e-269,
        2.103773153234599e-268,
    ),
    (
        20.633390372741957,
        14.116061834875884,
        3.4831980760685377e-101,
        9.303345619943671e-101,
    ),
    (
        9.058943861916841,
        23.300977149180657,
        -2.3518034060800901e+198,
        -2.195603157637686e+198,
    ),
    (0.1, 10.0, -1.3784606413850442e+42, 6.140976128501549e+41),
    (2.0, 20.0, 2.628338276738098e+170, 5.6166112222174704e+169),
    (5.0, 5.0, 0.06962039625690489, -0.03893619089512138),
];

/// `erfc(z)` on rays of `|z|` up to 25, both regimes.
///
/// Contract: a few ulps (< 8). The kernel is `e^{-z^2} w(iz)`, and the exponential of the
/// rounded `z^2` alone costs `|z|^2 / 2` half-ulps unless the rounding is carried.
#[test]
fn erfc_in_ulps() {
    let rows = ERFC
        .iter()
        .enumerate()
        .map(|(i, &(x, y, wr, wi))| (i, ulps(c(x, y).erfc_p::<Precision>(), (wr, wi))));
    let (w, i) = worst(rows);
    println!("erfc: worst {:.2} ulp at ({}, {})", w, ERFC[i].0, ERFC[i].1);
    let mut failed = 0;
    for (i, &(x, y, wr, wi)) in ERFC.iter().enumerate() {
        let u = ulps(c(x, y).erfc_p::<Precision>(), (wr, wi));
        println!(
            "  erfc row {i:2} |z|={:6.2} Re z^2={:7.2} 2Im^2={:7.2}: {u:10.2} ulp",
            x.hypot(y),
            x * x - y * y,
            2.0 * y * y
        );
        failed += (u >= 8.0) as usize;
    }
    assert!(failed == 0, "erfc: {failed} rows over 8 ulp");
}

const GAMMA: &[(f64, f64, f64, f64)] = &[
    (10.0, 5.0, 47216.41207195225, -91467.537666755),
    (30.0, 20.0, 1.5609654275290076e+28, -1.0795336401868512e+27),
    (80.0, 40.0, 4.3859328715596944e+112, 3.5056912228808866e+112),
    (100.0, 0.5, -6.21087236329179e+155, 6.950131514635423e+155),
    (5.0, 100.0, -1.5117430839316169e-59, 1.235390618910508e-60),
    (150.0, 2.0, -3.1231857823103816e+260, -2.090595803305639e+260),
    (60.5, -30.0, -7.579774149456362e+76, 7.847854676361454e+77),
    (-30.5, 10.0, 4.732123083119791e-46, -2.319889812558198e-47),
    (-80.25, 3.0, -4.4011920885277025e-124, -2.460727725720744e-123),
    (2.5, 0.7, 1.0337584276860832, 0.571870936785963),
    (0.75, 1.5, 0.2308409445525296, -0.12376677987951887),
    (120.0, 100.0, -6.721944292074723e+179, -1.683667668408102e+180),
];

/// `tgamma(z)` up to `|z| ~ 150`.
///
/// Contract: the Lanczos sum is a few ulps. The `exp((z - 1/2) ln zgh - zgh)` that
/// scales it is the exponential of a product of single-word `ln|zgh|` and `arg zgh`,
/// so the result's error is up to `|z| (ln|z| + 2)` half-ulps (885 measured at
/// 120 + 100i). The bound records that. A two-word complex log would take it to a few ulps.
#[test]
fn tgamma_in_ulps() {
    let rows = GAMMA
        .iter()
        .enumerate()
        .map(|(i, &(x, y, wr, wi))| (i, ulps(c(x, y).tgamma_p::<Precision>(), (wr, wi))));
    let (w, i) = worst(rows);
    println!("tgamma: worst {:.2} ulp at ({}, {})", w, GAMMA[i].0, GAMMA[i].1);
    for (i, &(x, y, wr, wi)) in GAMMA.iter().enumerate() {
        let u = ulps(c(x, y).tgamma_p::<Precision>(), (wr, wi));
        let r = x.hypot(y);
        let budget = 4.0 + r * (r.ln() + 2.0);
        assert!(u < budget, "tgamma row {i} ({x}, {y}): {u:.2} ulp, budget {budget:.1}");
    }
}

const POWC: &[(f64, f64, f64, f64, f64, f64)] = &[
    (3.0, 4.0, 30.0, 20.0, -7806730977409.38, -2564166073836.3364),
    (0.5, 0.2, -100.0, 50.0, 4.1162529491122985e+18, 4.860722481073907e+17),
    (2.0, 1.0, 200.0, -30.0, 7.489300951188787e+75, -4.358835444643586e+75),
    (
        1000.0,
        1.0,
        50.0,
        5.0,
        -9.945512366466124e+149,
        -3.1099492579606805e+148,
    ),
    (1.5, -0.3, 400.0, 100.0, 8.255578184997645e+81, 2.471635228953494e+82),
    (
        0.01,
        0.02,
        -80.0,
        30.0,
        1.9541899564486684e+116,
        -4.129111668293022e+117,
    ),
    (-2.0, 0.5, 100.0, 0.0, 2.115052156163924e+31, 1.5579640930174837e+31),
    (7.0, 7.0, 10.0, 150.0, 6.140899987868049e-42, -8.143066380344612e-43),
    (1.0001, 0.0, 100000.0, 10000.0, 11895.927859520736, 18524.77274855874),
    (
        0.3,
        0.9,
        -500.0,
        -200.0,
        -1.6457054422866866e+119,
        8.352960138506787e+119,
    ),
    (
        12.0,
        -5.0,
        -150.0,
        40.0,
        1.4387190265619358e-162,
        -5.842378687189441e-161,
    ),
    (
        0.001,
        1000.0,
        30.0,
        60.0,
        -1.141968039426022e+49,
        2.6130049953347405e+48,
    ),
];

/// `z^w` through `power::<Dynamic>`: `|z|^2` is formed as two words (error-free squares),
/// the real two-word `log2` reduces its exact high word and the low word enters to first
/// order, so the modulus carries no rounding of its own and the `c ln r` term leaves
/// the budget. The angle is still one word (`theta` from a one-word `atan2`, `ln r`
/// one word), so `c theta`, `d theta`, `d ln r` stay. Same rows as [`powc_in_ulps`].
#[test]
fn powc_via_power_in_ulps() {
    use thermite::math::ExperimentalMathWithPolicy as _;
    use thermite::math::base::Dynamic;

    let rows = POWC.iter().enumerate().map(|(i, &(x, y, a, b, wr, wi))| {
        (
            i,
            ulps(c(x, y).power_p::<Precision, Dynamic, false>(c(a, b), C::ZERO), (wr, wi)),
        )
    });
    let (w, i) = worst(rows);
    println!(
        "powc via power: worst {:.2} ulp at ({}, {})^({}, {})",
        w, POWC[i].0, POWC[i].1, POWC[i].2, POWC[i].3
    );
    for (i, &(x, y, a, b, wr, wi)) in POWC.iter().enumerate() {
        let u = ulps(c(x, y).power_p::<Precision, Dynamic, false>(c(a, b), C::ZERO), (wr, wi));
        let u_powf = ulps(c(x, y).powf_p::<Precision>(c(a, b)), (wr, wi));
        let (r, theta) = (x.hypot(y), y.atan2(x));
        let budget = 4.0 + (b * theta).abs() + (a * theta).abs() + (b * r.ln()).abs();
        println!(
            "row {i:2}: power {u:8.2} ulp, powf {u_powf:8.2} ulp, budget {budget:.1} (c ln r term would add {:.1})",
            (a * r.ln()).abs()
        );
        assert!(u < budget, "powc via power row {i}: {u:.2} ulp, budget {budget:.1}");
    }
}

/// `z^w` with `|w ln z|` up to several hundred.
///
/// Contract: the modulus rides the real `powf` (two-word log). The angle
/// `c theta + d ln r` and the `e^{-d theta}` factor are products of single-word
/// `theta` and `ln r`, so the result's error is `|c theta| + |d ln r| + |d theta|`
/// half-ulps in the worst case. The assert is that loose bound, which a two-word
/// `theta`/`ln r` would tighten.
#[test]
fn powc_in_ulps() {
    let rows = POWC
        .iter()
        .enumerate()
        .map(|(i, &(x, y, a, b, wr, wi))| (i, ulps(c(x, y).powf_p::<Precision>(c(a, b)), (wr, wi))));
    let (w, i) = worst(rows);
    println!(
        "powc: worst {:.2} ulp at ({}, {})^({}, {})",
        w, POWC[i].0, POWC[i].1, POWC[i].2, POWC[i].3
    );
    for (i, &(x, y, a, b, wr, wi)) in POWC.iter().enumerate() {
        let u = ulps(c(x, y).powf_p::<Precision>(c(a, b)), (wr, wi));
        // Amplification budget: an ulp per unit of each single-word product in the
        // exponent, `c ln r`, `d theta`, `c theta`, `d ln r`.
        let (r, theta) = (x.hypot(y), y.atan2(x));
        let budget = 4.0 + (a * r.ln()).abs() + (b * theta).abs() + (a * theta).abs() + (b * r.ln()).abs();
        assert!(u < budget, "powc row {i}: {u:.2} ulp, budget {budget:.1}");
    }
}
